# ovd-cascade

Proposal-conditioned multi-model detection cascade that decouples **localization** (high-recall proposers like Falcon-Perception) from **scoring/verification** (OWLv2 patch embeddings, DINOv2 2×2 RoIAlign features, FLAME RBF-SVMs, and lightweight meta-rerankers).

Instead of plain box fusion (`WBF`/`NMS`) — which fails catastrophically when Falcon emits `1/rank` scores — `ovd-cascade`:
1. Builds a class-wise **union pool** (`Falcon ∪ OWLv2`, IoU ≥ 0.55).
2. Matches **every** Falcon proposal to its best-IoU OWLv2 patch over *all* patches (not just top-k) and extracts **DINOv2-large 2×2 RoIAlign** features for both OWLv2 and Falcon boxes in a single pass.
3. Scores the union pool with **zero-shot OWL-patch rescoring**, **FLAME RBF-SVMs** (`owl+dino` and `dino`-only), **training-free instance-balanced prototypes + hard-negative decay** (`proto_score.py`, works from 1-shot and as a zero-SVM fast mode), **Semantic-IoS duplicate suppression** (`semantic_ios_suppress` for 0-shot / standalone FLAME), or a **Meta-LogReg / Meta-GBDT** reranker over agreement flags, scores, `pair_iou`, `owl_patch_iou`, box area, and nested-CV FLAME / Proto margins.

## Results with open labels (2026-12-21, leak-free nested 5-fold CV)

The cascade used to keep each OWLv2 box's zero-shot class, so adaptation could never fix a wrong name. Now FLAME
scores every class first and the label is chosen afterwards. Same images and outer folds for every row (mAP / best F1):

| | DIOR200 | FLIR200 | COCO100 |
|---|---|---|---|
| Zero-shot labels, LogReg +FLAME (OWL + Falcon) | 0.272 / 0.686 | 0.393 / 0.824 | 0.550 / 0.690 |
| Library FLAME, its best mAP setting per dataset | 0.345 / 0.629 | 0.400 / 0.799 | 0.548 / 0.651 |
| Open labels, LogReg +FLAME, no Falcon | 0.331 / 0.708 | 0.388 / 0.782 | 0.531 / 0.661 |
| **Open labels, LogReg +FLAME, OWL + Falcon (default)** | **0.356 / 0.729** | **0.400 / 0.825** | **0.561 / 0.686** |

Paired image bootstraps (difference +/- SE):

| | DIOR200 | FLIR200 | COCO100 |
|---|---|---|---|
| Default vs library FLAME, mAP | +0.011 +/- 0.012 | -0.001 +/- 0.038 | +0.014 +/- 0.010 |
| Default vs library FLAME, F1 | **+0.100 +/- 0.020** | **+0.026 +/- 0.006** | **+0.035 +/- 0.016** |
| Adding Falcon, mAP | **+0.025 +/- 0.008** | +0.012 +/- 0.027 | **+0.030 +/- 0.012** |
| Adding Falcon, F1 | **+0.021 +/- 0.007** | **+0.044 +/- 0.006** | +0.024 +/- 0.013 |

- **Against library FLAME the gain is F1, not mAP.** On DIOR the meta-reranker gets most of it without Falcon
  (+0.078 F1); on FLIR and COCO it takes both (without Falcon: -0.017 and +0.011 F1).
- **Opening the labels** (FLAME on OWLv2 boxes, alpha 8, nothing else changed): DIOR +0.110 +/- 0.015 mAP, FLIR
  +0.000, COCO **-0.057**. The COCO loss is the fixed alpha: tuned on the support images it lands at 0.5-2 there and 4-16 on DIOR.
- **The DINO weight never worked in `flame_score.py`:** it is applied before standardization, which cancels it (DINO
  gets 84% of the kernel, not 25%). `open_label.py` applies it afterwards: with open labels and alpha 8, COCO +0.104, DIOR
  +0.021, FLIR +0.003 mAP. The `open_labels=False` path keeps the old behaviour so earlier numbers reproduce.
- **Noise:** redrawing the random negatives moves mAP by 0.002-0.006 on average (up to 0.012). F1 uses the best threshold on the
  evaluated images for every row, and the default variant was picked after seeing these datasets.

## Few support images (2026-12-22)

With few images the meta-reranker has little to learn from, so by default it now also trains on candidates of other
datasets (`meta_prior`, see the Python API). LogReg +FLAME with Falcon, mean of 5 random splits, each scored on the held-out
half of the images; the scored dataset is always left out of the extra rows. **F1 at the threshold picked on the support images** / mAP:

| support images | | 5 | 10 | 20 | 40 |
|---|---|---|---|---|---|
| **DIOR200** | FLAME | 0.246 / 0.132 | 0.262 / 0.145 | 0.307 / 0.159 | 0.409 / 0.252 |
| | reranker, own images only | 0.239 / 0.106 | 0.342 / 0.194 | 0.488 / 0.221 | 0.590 / **0.277** |
| | **+ other datasets (default)** | **0.426 / 0.193** | **0.494 / 0.214** | **0.508 / 0.230** | **0.621** / 0.273 |
| **FLIR200** | FLAME | 0.592 / 0.376 | 0.681 / 0.375 | 0.728 / 0.380 | 0.767 / 0.389 |
| | reranker, own images only | 0.767 / 0.293 | 0.788 / 0.362 | **0.807** / 0.376 | **0.818** / 0.382 |
| | **+ other datasets (default)** | **0.786 / 0.388** | **0.801 / 0.389** | 0.803 / **0.393** | 0.811 / **0.395** |
| **COCO100** | FLAME | 0.500 / 0.566 | 0.522 / 0.571 | 0.553 / 0.563 | 0.571 / 0.575 |
| | reranker, own images only | 0.621 / 0.566 | 0.612 / 0.570 | 0.653 / 0.572 | 0.666 / 0.582 |
| | **+ other datasets (default)** | **0.653 / 0.574** | **0.661 / 0.579** | **0.687 / 0.575** | **0.675 / 0.584** |

- The gain over the target's own images is largest at 5-10 images (DIOR F1 +0.19 +/- 0.07 and +0.15 +/- 0.07) and mostly gone at 40,
  which is where the default stops using the extra rows. More than 40 images were not measured.
- The splits redraw the same 100-200 images per dataset, so the standard errors are too small, and each row learned from only two
  other datasets.

## Earlier results with zero-shot labels (2026-12-20, RTX 5070 Ti, leak-free nested 5-fold CV)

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

### 1. Generate Falcon detections (uses `.venv`)
```bash
TRITON_CACHE_DIR=/tmp/triton_cache TORCHINDUCTOR_CACHE_DIR=/tmp/inductor_cache \
.venv/bin/python scripts/run_falcon_dets.py \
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

### 3. Open-label benchmark and the library FLAME baseline
Both read the cache of step 2 and use the same outer folds:
```bash
python scripts/run_open_bench.py margins --cache runs/flir200_features.pt --margins runs/flir200_margins.pt   # GPU
python scripts/run_open_bench.py eval --cache runs/flir200_features.pt --margins runs/flir200_margins.pt \
  --save-dets runs/flir200_open_dets.pt --out runs/flir200_open.json                                          # CPU; --proto adds prototypes
for k in 0 1 2 3 4; do python scripts/run_flame_baseline.py --cache runs/flir200_features.pt \
  --image-root /mnt/datasets/thermal/flir/val --dets runs/flir200_lib --fold $k; done
python scripts/run_flame_baseline.py --cache runs/flir200_features.pt --dets runs/flir200_lib --merge \
  --open-dets runs/flir200_open_dets.pt --out runs/flir200_library.json
```

### 4. Low-shot curves and the shipped reranker rows
```bash
for d in dior200 flir200 coco100; do python scripts/run_lowshot_bench.py pools --cache runs/${d}_features.pt --pools runs/${d}_pools.pt; done   # GPU
P="dior200=runs/dior200_pools.pt flir200=runs/flir200_pools.pt coco100=runs/coco100_pools.pt"
python scripts/run_lowshot_bench.py prior --pools $P --out src/ovd_cascade/data/meta_prior.npz                                              # CPU
python scripts/run_lowshot_bench.py eval --pools $P --out runs/lowshot.json                                                                 # CPU
```

## Python API (fit / save / detect)
`Cascade` wraps the pipeline behind one object: FLAME SVMs fitted on all support images, and the
meta-reranker trained on leak-free inner-CV margins. With the default open labels, fitting mirrors one outer
fold of `run_open_bench.py` (FLIR200 fold 0: scores within 0.002, mAP 0.4020 vs 0.4019);
`open_labels=False` mirrors `run_cascade_bench.py`.

```python
from ovd_cascade import Cascade, CascadeConfig

cas = Cascade(CascadeConfig(["person", "bicycle", "car", "dog"], mode="meta",
                            meta_model="logreg"))
records = cas.fit([(img_or_path, boxes_xyxy, labels), ...])   # labels: indices or class names
cas.save("runs/flir_cascade.pt")

cas = Cascade.load("runs/flir_cascade.pt")                     # GBDT meta: allow_pickle=True
boxes, scores, labels = cas.detect("frame.jpg", threshold=0.3)
```

- **Modes:** `zeroshot`, `flame`, `flame+proto` (prototype fallback for classes without an SVM), `meta`
  (`logreg`/`gbdt` over `base`, `proto` (0-SVM), `flame` or `flame+proto` features). `meta` needs >= 2 support images.
- **Labels:** `open_labels=True` (default) scores every class on the top 1000 class-agnostic proposals and picks
  labels afterwards; `False` keeps OWLv2's zero-shot label. `alpha="auto"` picks the FLAME weight by out-of-fold
  mAP on the support images. `multi_label=True` lets a box carry several classes; `use_falcon=False` drops Falcon boxes.
- **Small supports:** with up to 40 support images the meta-reranker also trains on 4000 candidates from each of
  DIOR200, FLIR200 and COCO100 that ship with the package (`meta_prior="auto"`; scores and box statistics only, no
  images). It turns itself off when settings that shape the features differ from the defaults (extractor, `use_falcon`,
  `multi_label`, ...). `meta_prior=False` disables it; `True` forces it. **When benchmarking on one of those datasets, leave it
  out:** `prior_sets=["flir200", "coco100"]` for DIOR.
- **Cached features:** `fit_records(records, gt_by_img, image_ids)` / `detect_records(records)` take the
  per-image records `extract_dataset_features` caches, so no re-extraction is needed.
- **Post-processing:** `detect(..., threshold, top_k=100, nms=None, ios_power="auto")`; `auto` applies
  Semantic-IoS (0.5) to `zeroshot`/`flame*` and nothing to calibrated `meta` probabilities.
- **Checkpoints** hold config + SVMs + prototypes + meta model (not support features) and the extraction
  settings (`config.extractor`); scores are only valid on records extracted with those settings. Checkpoints from
  before open labels (format 1) still load and keep zero-shot labels; feature caches from before then need
  re-extraction, or `open_labels=False`.
- **Environment:** this project's own venv (`uv sync --all-extras`) has Falcon-Perception and OWLv2torch
  (Triton >= 3.9) together, so in-process Falcon (`detect` on raw images) runs there. Falcon comes in as
  `falcon_perception.box_detector.FalconBoxDetector`, not through openvocab-evals. Both packages are
  installed from their pushed GitHub commits (see `uv.lock`), not the sibling checkouts.

## Tests
```bash
.venv/bin/pytest -q
```
