# ovd-cascade

Proposal-conditioned multi-model detection cascade that decouples **localization** (high-recall proposers like Falcon-Perception) from **scoring/verification** (OWLv2 patch embeddings, DINOv2 2×2 RoIAlign features, FLAME RBF-SVMs, and lightweight meta-rerankers).

Instead of plain box fusion (`WBF`/`NMS`) — which fails catastrophically when Falcon emits `1/rank` scores — `ovd-cascade`:
1. Builds a class-wise **union pool** (`Falcon ∪ OWLv2`, IoU ≥ 0.55).
2. Matches **every** Falcon proposal to its best-IoU OWLv2 patch over *all* patches (not just top-k) and extracts **DINOv2-large 2×2 RoIAlign** features for both OWLv2 and Falcon boxes in a single pass.
3. Scores the union pool with **zero-shot OWL-patch rescoring**, **FLAME RBF-SVMs** (`owl+dino` and `dino`-only), or a **Meta-LogReg / Meta-GBDT** reranker over agreement flags, scores, patch IoU, box area, and FLAME margins.

## Verified Results (2026-12-20, RTX 5070 Ti)

5-fold image-grouped CV (pooled out-of-fold) across 3 distinct modalities:

| Dataset (Modality) | Oracle R@0.5 (Fal / OWL / Union) | OWLv2-L 0-shot | WBF raw | WBF rescored (0-shot) | FLAME-OWL (O+D) | Best Union + Meta | Gain vs FLAME-OWL |
|---|---|---|---|---|---|---|---|
| **DIOR200** (aerial RGB, 20 cls) | 0.548 / 0.556 / **0.723** | 0.114 / 0.299 F1 | 0.123 / 0.270 | **0.137 / 0.305** | 0.192 / 0.500 | **0.259 / 0.651** (FL-U / LogReg) | **+0.067 mAP / +0.151 F1** |
| **FLIR200** (thermal IR, 4 cls) | 0.851 / 0.925 / **0.950** | 0.347 / 0.539 F1 | 0.287 / 0.727 | **0.361 / 0.623** | 0.373 / 0.718 | **0.413 / 0.829** (GBDT) | **+0.040 mAP / +0.111 F1** |
| **COCO100** (natural RGB, 80 cls) | 0.746 / 0.908 / **0.937** | 0.531 / 0.552 F1 | 0.446 / 0.441 | **0.549 / 0.575** | 0.519 / 0.567 | **0.568 / 0.666** (LogReg; GBDT **0.688 F1**) | **+0.049 mAP / +0.099–0.121 F1** |

- **Never run raw WBF with Falcon:** its `1/rank` scores broke mAP on both FLIR (`0.347 → 0.287`) and COCO (`0.531 → 0.446`).
- **Low-shot scaling (DIOR200, 3 seeds):** `FLAME-Union (O+D)` beats `FLAME-OWL (O+D)` immediately at 5 shots (`+0.018` → `+0.028` @10 → `+0.037` @20 → `+0.049` @40 → `+0.062` @160-shot fold-avg). `Meta-GBDT (+FLAME O+D, D)` wins at ≥40 shots (`0.566` F1 @40-shot, `0.697` F1 @160-shot fold-avg).

## Runtime (RTX 5070 Ti)
- **Falcon-600M** (`paged`, `compile=True`, `cudagraph=True`, `prefix_sharing=True`, `max_new_tokens=256`):
  - **DIOR200 (20 cls):** `371 ms/img` steady state (**11.9× faster** than the earlier uncompiled `4,426 ms/img` run).
  - **FLIR200 (4 cls):** `~195 ms/img` steady state (`66.2 s` total incl. warmup).
- **OWLv2-L + DINOv2-L + 2×2 RoIAlign** (eager fp16): `~105–113 ms/img`.
- **Total 3-model pipeline:** **`~0.30 s/img` (FLIR200)** to **`~0.48 s/img` (DIOR200)**.

## Usage

### 1. Generate Falcon detections (uses `../evals/.venv`)
```bash
TRITON_CACHE_DIR=/tmp/triton_cache TORCHINDUCTOR_CACHE_DIR=/tmp/inductor_cache \
PYTHONPATH=src ../evals/.venv/bin/python scripts/run_falcon_dets.py \
  --ann-file /mnt/datasets/thermal/flir/val/thermal_annotations.json \
  --image-root /mnt/datasets/thermal/flir/val \
  --subset-file ../evals/runs/mllm-bench/subsets/flir200.json \
  --out runs/flir200_falcon_dets.json
```

### 2. Extract OWLv2 + DINOv2 features & run benchmark (uses `../owlv2-torch/.venv`)
```bash
TRITON_CACHE_DIR=/tmp/triton_cache HF_HUB_OFFLINE=1 \
PYTHONPATH=src ../owlv2-torch/.venv/bin/python scripts/run_cascade_bench.py \
  --ann-file /mnt/datasets/thermal/flir/val/thermal_annotations.json \
  --image-root /mnt/datasets/thermal/flir/val \
  --subset-file ../evals/runs/mllm-bench/subsets/flir200.json \
  --falcon-dets runs/flir200_falcon_dets.json \
  --cache runs/flir200_features.pt \
  --out runs/flir200_results.json
```

## Tests
```bash
PYTHONPATH=src ../owlv2-torch/.venv/bin/pytest -q
```
