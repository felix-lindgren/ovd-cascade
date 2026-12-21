# ovd-cascade

Proposal-conditioned multi-model detection cascade that decouples **localization** (high-recall proposers like Falcon-Perception) from **scoring/verification** (OWLv2 patch embeddings, DINOv2 2×2 RoIAlign features, FLAME RBF-SVMs, and lightweight meta-rerankers).

Instead of plain box fusion (`WBF`/`NMS`) — which fails catastrophically when Falcon emits `1/rank` scores — `ovd-cascade`:
1. Builds a class-wise **union pool** (`Falcon ∪ OWLv2`, IoU ≥ 0.55).
2. Matches **every** Falcon proposal to its best-IoU OWLv2 patch over *all* patches (not just top-k) and extracts **DINOv2-large 2×2 RoIAlign** features for both OWLv2 and Falcon boxes in a single pass.
3. Scores the union pool with **zero-shot OWL-patch rescoring**, **FLAME RBF-SVMs** (`owl+dino` and `dino`-only), **training-free instance-balanced prototypes + hard-negative decay** (`proto_score.py`, works from 1-shot and as a zero-SVM fast mode), **Semantic-IoS duplicate suppression** (`semantic_ios_suppress` for 0-shot / standalone FLAME), or a **Meta-LogReg / Meta-GBDT** reranker over agreement flags, scores, `pair_iou`, `owl_patch_iou`, box area, and nested-CV FLAME / Proto margins.

## Verified Results (2026-12-20, RTX 5070 Ti, leak-free nested 5-fold CV)

5-fold image-grouped CV (pooled out-of-fold, strictly leak-free inner-CV stacking) across 3 distinct modalities:

| Dataset (Modality) | Oracle R@0.5 (Fal / OWL / Union) | OWLv2-L 0-shot | WBF rescored (0-shot) | FLAME-OWL (O+D) | Meta (+Proto, 0-SVM) | Best Union + Meta | Gain vs FLAME-OWL |
|---|---|---|---|---|---|---|---|
| **DIOR200** (aerial RGB, 20 cls) | 0.548 / 0.556 / **0.723** | 0.114 / 0.299 F1 | **0.137 / 0.305** | 0.192 / 0.500 | **0.272 / 0.665** (GBDT) | **0.274 / 0.689** (LR +FL+Pr; GBDT **0.691 F1**) | **+0.082 mAP / +0.191 F1** |
| **FLIR200** (thermal IR, 4 cls) | 0.851 / 0.925 / **0.950** | 0.347 / 0.539 F1 | **0.361 / 0.623** | 0.373 / 0.718 | **0.398 / 0.827** (GBDT) | **0.425 / 0.836** (GBDT +FL) | **+0.052 mAP / +0.118 F1** |
| **COCO100** (natural RGB, 80 cls) | 0.746 / 0.908 / **0.937** | 0.531 / 0.552 F1 | **0.549 / 0.575** | 0.519 / 0.567 | **0.552 / 0.649** (LR) | **0.558 / 0.693** (LR +FL+Pr; +NMS **0.701 F1**) | **+0.039 mAP / +0.126–0.134 F1** |

- **Never run raw WBF with Falcon:** its `1/rank` scores broke mAP on both FLIR (`0.347 → 0.287`) and COCO (`0.531 → 0.446`).
- **Semantic-IoS suppression (`semantic_ios_suppress`, `power=0.5`):** boosts F1 on uncalibrated 0-shot and standalone FLAME heads (`+2.8` to `+5.2` pts F1 across DIOR/FLIR/COCO without hurting mAP, beating plain IoS 6/6 times). Do **not** post-multiply calibrated Meta-LogReg/GBDT probabilities (use light `nms_0.55` or none on Meta outputs).
- **Instance-balanced Proto-Neg (`proto_score.py`):** works from 1 positive box (`FLAME + Proto` fallback beats `FLAME-Union` at every DIOR shot `5→40`); as a zero-SVM meta mode (`Meta-GBDT +Proto`), reaches `0.272` DIOR / `0.398` FLIR / `0.552` COCO without fitting any SVMs; combined `+FLAME +Proto` wins DIOR 20/40-shot (`0.226` / `0.244` mAP), DIOR 5-fold (`0.274`), and sparse 80-class COCO100 (`0.558`).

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

## Python API (fit / save / detect)
`Cascade` wraps the benchmark's best pipelines behind one object. Fitting matches one outer fold of
`run_cascade_bench.py` exactly (FLAME SVMs + prototypes fitted on all support, meta-reranker trained on
leak-free inner-CV margins); fold-0 scores and mAP/F1 reproduce the bench bit-for-bit on DIOR200,
FLIR200 and COCO100 for every mode.

```python
from ovd_cascade import Cascade, CascadeConfig

cas = Cascade(CascadeConfig(["person", "bicycle", "car", "dog"], mode="meta",
                            meta_model="logreg", meta_features="flame+proto"))
records = cas.fit([(img_or_path, boxes_xyxy, labels), ...])   # labels: indices or class names
cas.save("runs/flir_cascade.pt")

cas = Cascade.load("runs/flir_cascade.pt")                     # GBDT meta: allow_pickle=True
boxes, scores, labels = cas.detect("frame.jpg", threshold=0.3)
```

- **Modes:** `zeroshot`, `flame`, `flame+proto` (prototype fallback for classes without an SVM), `meta`
  (`logreg`/`gbdt` over `base`, `proto` (0-SVM), `flame` or `flame+proto` features). `meta` needs >= 2 support images.
- **Cached features:** `fit_records(records, gt_by_img, image_ids)` / `detect_records(records)` take the
  per-image records `extract_dataset_features` caches, so no re-extraction is needed.
- **Post-processing:** `detect(..., threshold, top_k=100, nms=None, ios_power="auto")`; `auto` applies
  Semantic-IoS (0.5) to `zeroshot`/`flame*` and nothing to calibrated `meta` probabilities.
- **Checkpoints** hold config + SVMs + prototypes + meta model (not support features) and the extraction
  settings (`config.extractor`); scores are only valid on records extracted with those settings.
- **Environment:** in-process Falcon (`detect` on raw images) needs Falcon-Perception *and* current
  OWLv2torch (Triton >= 3.9) in one venv; neither `../evals/.venv` (old OWLv2torch pin, Triton 3.8) nor
  `../owlv2-torch/.venv` (no Falcon) has both yet. Until then pass `falcon_dets=` to `fit`/`detect`
  (with `cas.build_extractor(falcon=False)`), or use the cached-record path.

## Tests
```bash
PYTHONPATH=src ../owlv2-torch/.venv/bin/pytest -q
```
