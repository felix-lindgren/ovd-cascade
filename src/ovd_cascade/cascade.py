"""Fit / save / detect API over the proposal-conditioned cascade.

    cas = Cascade(CascadeConfig(class_names, mode="meta"))
    cas.fit(support)                      # [(image, boxes_xyxy, labels), ...]
    cas.save("cascade.pt")
    cas = Cascade.load("cascade.pt")
    boxes, scores, labels = cas.detect(image)

``fit_records`` / ``detect_records`` work on cached per-image records (the format
``extract_dataset_features`` writes), so existing feature caches need no re-extraction.

With ``open_labels`` (the default) FLAME scores every class on class-agnostic proposals and boxes get
their label afterwards (``open_label.py``); fitting mirrors one outer fold of
``scripts/run_open_bench.py``. ``open_labels=False`` keeps OWLv2's zero-shot labels and mirrors
``scripts/run_cascade_bench.py``. Either way SVMs and prototypes are fitted on all support images and
the meta-reranker is trained on leak-free inner-CV (OOF) margins.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torchvision.ops import batched_nms

from .boxes import build_union_pool, label_candidates, semantic_ios_suppress
from .flame_score import build_feature_block, fit_flame_svms, make_flame_scorer, nested_oof_flame, score_flame_svms
from .meta import (
    PRIOR_SETS,
    build_meta_base_features,
    build_meta_flame_proto_features,
    build_meta_full_features,
    build_meta_proto_features,
    fit_meta,
    load_meta_prior,
    meta_from_state_dict,
    meta_state_dict,
    predict_meta,
)
from .open_label import (
    ProposalTable,
    fit_bank,
    has_svm,
    oof_margins,
    open_record,
    pick,
    sample_support,
    score_bank,
    select_alpha,
)
from .proto_score import fit_proto_neg, nested_oof_proto_neg, score_proto_neg

MODES = ("zeroshot", "flame", "flame+proto", "meta")
META_FEATURES = ("base", "proto", "flame", "flame+proto")
FORMAT_VERSION = 2  # 1: zero-shot labels only
FROZEN_ALPHA = 8.0
PRIOR_MAX_IMAGES = 40  # the largest support meta_prior was measured on; little gain is left by then

DEFAULT_FALCON = {
    "model_id": "600m",
    "engine_type": "paged",
    "dtype": "bfloat16",
    "compile": True,
    "cudagraph": True,
    "prefix_sharing": True,
    "max_new_tokens": 256,
}


def _default_extractor() -> dict:
    return {
        "owl_size": "large",
        "dino_name": "dinov2_vitl14",
        "dino_long_side": 560,
        "owl_top_k": 300,
        "owl_nms_iou": 0.5,
        "prop_top_k": 1000,
        "falcon": dict(DEFAULT_FALCON),
    }


@dataclass
class CascadeConfig:
    """Everything that determines the cascade's scores.

    ``mode``:
      - ``zeroshot``: union pool scored by OWL patch score (no fitting).
      - ``flame``: FLAME RBF-SVM on the union pool (OWL+DINO), ``sigmoid(logit + alpha*margin) * sigmoid(obj)``.
      - ``flame+proto``: as ``flame``, with the prototype margin for classes without a fitted SVM.
      - ``meta``: ``meta_model`` (``logreg``/``gbdt``) over ``meta_features`` (base 10 + optional FLAME/Proto).

    ``open_labels`` lets adaptation choose each OWLv2 box's class; ``False`` fixes it at the zero-shot
    argmax. ``alpha="auto"`` picks the FLAME weight by out-of-fold mAP on the support images (8 with
    ``open_labels=False``). ``objectness_power``, ``multi_label`` (several classes per box; helps
    overlapping categories) and ``use_falcon`` only apply to open labels.

    ``meta_prior`` adds candidates of other datasets (``prior_sets``) to the meta-reranker's training
    rows, which a small support cannot teach alone. ``"auto"`` does so for up to 40 support images when
    the settings that shape the features are the ones the prior was made with; ``True`` whenever the
    features have the same columns; ``False`` never. Leave a dataset out of ``prior_sets`` to benchmark on it.

    ``extractor`` holds the extraction settings (OWLv2 size, DINO backbone and resolution, OWL top-k/NMS,
    Falcon kwargs). Scores are only valid on records extracted with the same settings.
    """

    class_names: list[str]
    mode: str = "meta"
    meta_model: str = "logreg"
    meta_features: str = "flame"
    open_labels: bool = True
    multi_label: bool = False
    use_falcon: bool = True
    meta_prior: bool | str = "auto"
    prior_sets: list[str] = field(default_factory=lambda: list(PRIOR_SETS))
    union_iou: float = 0.55
    dino_w: float = 0.25
    alpha: float | str = "auto"
    objectness_power: float = 0.5
    svm_c: float = 1.0
    max_per_class: int = 3500
    svm_max_iter: int = 120
    svm_tol: float = 1e-2
    sigma: float = 0.8
    max_neg_per_class: int = 256
    neg_agg: str = "max"
    top_k_neg: int = 5
    proto_iou: float = 0.5
    inner_folds: int = 4
    seed: int = 0
    extractor: dict = field(default_factory=_default_extractor)

    def __post_init__(self):
        self.class_names = list(self.class_names)
        if self.mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}, got {self.mode!r}")
        if self.meta_features not in META_FEATURES:
            raise ValueError(f"meta_features must be one of {META_FEATURES}, got {self.meta_features!r}")
        if self.meta_model not in ("logreg", "gbdt"):
            raise ValueError(f"meta_model must be 'logreg' or 'gbdt', got {self.meta_model!r}")
        if self.neg_agg not in ("max", "top5", "topk"):
            raise ValueError(f"neg_agg must be 'max', 'top5' or 'topk', got {self.neg_agg!r}")
        if isinstance(self.alpha, str) and self.alpha != "auto":
            raise ValueError(f"alpha must be a number or 'auto', got {self.alpha!r}")
        self.prior_sets = list(self.prior_sets)
        if self.meta_prior not in (True, False, "auto"):
            raise ValueError(f"meta_prior must be True, False or 'auto', got {self.meta_prior!r}")
        if set(self.prior_sets) - set(PRIOR_SETS):
            raise ValueError(f"prior_sets must be among {PRIOR_SETS}, got {self.prior_sets!r}")
        if self.meta_prior is True and not self._prior_columns_match:
            raise ValueError("meta_prior=True needs mode='meta', meta_features='flame' and open_labels=True")

    @property
    def _prior_columns_match(self) -> bool:
        return self.mode == "meta" and self.meta_features == "flame" and self.open_labels

    def uses_prior(self, n_images: int) -> bool:
        """Whether a fit on ``n_images`` support images adds the prior rows."""
        if self.meta_prior != "auto":
            return bool(self.meta_prior and self.prior_sets)
        made_with, ex = _default_extractor(), self.extractor
        return bool(
            self._prior_columns_match and self.prior_sets and n_images <= PRIOR_MAX_IMAGES
            and self.use_falcon and not self.multi_label
            and (self.union_iou, self.dino_w, self.objectness_power, self.svm_c) == (0.55, 0.25, 0.5, 1.0)
            and all(ex.get(k) == made_with[k] for k in made_with if k != "falcon")
        )

    # Which fitted components the mode needs.
    @property
    def needs_flame_od(self) -> bool:
        return self.mode in ("flame", "flame+proto") or (self.mode == "meta" and "flame" in self.meta_features)

    @property
    def needs_flame_dino(self) -> bool:
        return self.mode == "meta" and "flame" in self.meta_features

    @property
    def needs_proto_od(self) -> bool:
        return self.mode == "flame+proto" or (self.mode == "meta" and "proto" in self.meta_features)

    @property
    def needs_proto_dino(self) -> bool:
        return self.mode == "meta" and "proto" in self.meta_features


def _svm_state(svm: dict | None) -> dict | None:
    return None if svm is None else {k: v for k, v in svm.items() if k != "fit"}


def _empty_det() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return torch.zeros((0, 4)), torch.zeros((0,)), torch.zeros((0,), dtype=torch.long)


def _load_image(image) -> Image.Image:
    if isinstance(image, Image.Image):
        return image.convert("RGB")
    with Image.open(image) as im:
        return im.convert("RGB")


class Cascade:
    def __init__(self, config: CascadeConfig, *, device: str = "cuda", extractor=None):
        self.config = config
        self.device = device
        self.extractor = extractor
        self.svms_od: list[dict | None] | None = None
        self.svms_dino: list[dict | None] | None = None
        self.proto_od: tuple[list, list] | None = None
        self.proto_dino: tuple[list, list] | None = None
        self.meta: dict | None = None
        self.alpha: float = FROZEN_ALPHA if config.alpha == "auto" else float(config.alpha)
        self._scorer_od = None
        self._scorer_dino = None
        self.fit_info: dict = {}

    @property
    def num_classes(self) -> int:
        return len(self.config.class_names)

    @property
    def is_fitted(self) -> bool:
        cfg = self.config
        return (
            (not cfg.needs_flame_od or self.svms_od is not None)
            and (not cfg.needs_flame_dino or self.svms_dino is not None)
            and (not cfg.needs_proto_od or self.proto_od is not None)
            and (not cfg.needs_proto_dino or self.proto_dino is not None)
            and (cfg.mode != "meta" or self.meta is not None)
        )

    # ------------------------------------------------------------------ extraction

    def build_extractor(self, *, device: str | None = None, falcon_device: str | None = None, falcon: bool = True):
        """Load Falcon + OWLv2 + DINOv2 with the config's extraction settings (once)."""
        from .features import CascadeExtractor

        ex = dict(self.config.extractor)
        falcon_kwargs = ex.pop("falcon", None) if falcon else None
        ex.pop("falcon", None)
        self.extractor = CascadeExtractor(
            self.config.class_names,
            device=device or self.device,
            falcon=falcon_kwargs,
            falcon_device=falcon_device,
            **ex,
        )
        return self.extractor

    def extract(self, image, falcon_dets=None) -> dict:
        if self.extractor is None:
            self.build_extractor()
        return self.extractor(_load_image(image), falcon_dets)

    # ------------------------------------------------------------------ fitting

    def _pools(self, records: dict[int, dict], ids: list[int]) -> dict[int, dict]:
        return {i: {"size": records[i]["size"], "union": build_union_pool(records[i], iou_thr=self.config.union_iou)} for i in ids}

    def fit(self, support, *, falcon_dets: list | None = None) -> dict[int, dict]:
        """Extract and fit on ``support = [(image, boxes_xyxy, labels), ...]``.

        ``labels`` may be class indices or class names. ``falcon_dets`` optionally gives precomputed
        Falcon proposals per support image. Returns the extracted records (cache them to refit cheaply).
        """
        name_to_idx = {n: i for i, n in enumerate(self.config.class_names)}
        records: dict[int, dict] = {}
        gt_by_img: dict[int, list] = {}
        for i, (image, boxes, labels) in enumerate(support):
            records[i] = self.extract(image, None if falcon_dets is None else falcon_dets[i])
            boxes = boxes.tolist() if isinstance(boxes, torch.Tensor) else boxes
            labels = labels.tolist() if isinstance(labels, torch.Tensor) else labels
            gt_by_img[i] = [
                ([float(v) for v in b], name_to_idx[l] if isinstance(l, str) else int(l)) for b, l in zip(boxes, labels)
            ]
        self.fit_records(records, gt_by_img)
        return records

    def fit_records(self, records: dict[int, dict], gt_by_img: dict[int, list], image_ids: list[int] | None = None):
        """Fit on cached records. ``gt_by_img[i] = [(xyxy, class_idx), ...]``.

        ``image_ids`` order matters (inner-CV folds and SVM subsampling follow it); defaults to
        ``list(records)``.
        """
        cfg, C = self.config, self.num_classes
        ids = list(image_ids) if image_ids is not None else list(records)
        gt = {i: list(gt_by_img.get(i, [])) for i in ids}
        if cfg.mode == "meta" and len(ids) < 2:
            raise ValueError("meta mode needs >= 2 support images for inner-CV stacking; use mode='flame+proto'")
        self.svms_od = self.svms_dino = self.proto_od = self.proto_dino = self.meta = None
        if cfg.open_labels and cfg.mode != "zeroshot":
            return self._fit_open(records, gt, ids)
        pools = self._pools(records, ids)
        svm_kw = dict(
            dino_w=cfg.dino_w, svm_c=cfg.svm_c, max_per_class=cfg.max_per_class,
            max_iter=cfg.svm_max_iter, tol=cfg.svm_tol, device=self.device,
        )
        proto_kw = dict(dino_w=cfg.dino_w, max_neg_per_class=cfg.max_neg_per_class, iou_thr=cfg.proto_iou)
        od_cache = dino_cache = None
        if cfg.needs_proto_od:
            od_cache = {i: build_feature_block(pools[i]["union"], "owl+dino", dino_w=cfg.dino_w) for i in ids}
        if cfg.needs_proto_dino:
            dino_cache = {i: build_feature_block(pools[i]["union"], "dino", dino_w=cfg.dino_w) for i in ids}

        if cfg.needs_flame_od:
            self.svms_od = fit_flame_svms(ids, pools, gt, "union", "owl+dino", C, seed=cfg.seed, **svm_kw)
        if cfg.needs_flame_dino:
            self.svms_dino = fit_flame_svms(ids, pools, gt, "union", "dino", C, seed=cfg.seed + 50, **svm_kw)
        if cfg.needs_proto_od:
            self.proto_od = fit_proto_neg(ids, pools, gt, "union", "owl+dino", C, feat_cache=od_cache, **proto_kw)
        if cfg.needs_proto_dino:
            self.proto_dino = fit_proto_neg(ids, pools, gt, "union", "dino", C, feat_cache=dino_cache, **proto_kw)
        self._build_scorers()

        if cfg.mode == "meta":
            comps: dict[str, dict] = {}
            nest = dict(inner_folds=cfg.inner_folds, **svm_kw)
            pnest = dict(
                inner_folds=cfg.inner_folds, sigma=cfg.sigma, neg_agg=cfg.neg_agg, top_k_neg=cfg.top_k_neg, **proto_kw
            )
            if cfg.needs_flame_od:
                comps["m_od"], comps["h_od"] = nested_oof_flame(
                    ids, [], pools, gt, "union", "owl+dino", C, seed=cfg.seed, **nest
                )
            if cfg.needs_flame_dino:
                comps["m_d"], comps["h_d"] = nested_oof_flame(
                    ids, [], pools, gt, "union", "dino", C, seed=cfg.seed + 50, **nest
                )
            if cfg.needs_proto_od:
                comps["pd_od"], comps["pm_od"], comps["ph_od"] = nested_oof_proto_neg(
                    ids, [], pools, gt, "union", "owl+dino", C, seed=cfg.seed, feat_cache=od_cache, **pnest
                )
            if cfg.needs_proto_dino:
                comps["pd_d"], comps["pm_d"], _ = nested_oof_proto_neg(
                    ids, [], pools, gt, "union", "dino", C, seed=cfg.seed + 50, feat_cache=dino_cache, **pnest
                )
            self._fit_meta(pools, gt, ids, comps)
        self._record_fit(pools, gt, ids)
        return self

    def _fit_meta(self, pools, gt, ids, comps):
        X = np.concatenate([self._meta_features(pools[i], {k: v[i] for k, v in comps.items()}) for i in ids], axis=0)
        y = np.concatenate(
            [label_candidates(pools[i]["union"]["boxes"], pools[i]["union"]["labels"], gt[i]).numpy() for i in ids],
            axis=0,
        )
        prior = load_meta_prior(self.config.prior_sets) if self.config.uses_prior(len(ids)) else None
        if prior is None and len(np.unique(y)) < 2:
            raise ValueError("support pool has no positive (or no negative) union candidates; cannot fit meta")
        self.meta = fit_meta(X, y, model_type=self.config.meta_model, seed=self.config.seed, prior=prior)

    def _record_fit(self, pools, gt, ids):
        fitted = lambda svms: sum(s is not None for s in svms) if svms is not None else None  # noqa: E731
        self.fit_info = {
            "n_images": len(ids),
            "n_gt": sum(len(gt[i]) for i in ids),
            "n_candidates": sum(len(pools[i]["union"]["boxes"]) for i in ids),
            "svm_classes_od": fitted(self.svms_od),
            "svm_classes_dino": fitted(self.svms_dino),
            "proto_classes": sum(p is not None for p in self.proto_od[0]) if self.proto_od else None,
            "alpha": self.alpha,
            "meta_prior": list(self.config.prior_sets) if self.meta and self.config.uses_prior(len(ids)) else None,
        }

    def _open_pool(self, rec: dict, margins: torch.Tensor) -> dict:
        cfg = self.config
        r = open_record(rec, margins, alpha=self.alpha, obj_power=cfg.objectness_power, multi_label=cfg.multi_label,
                        use_falcon=cfg.use_falcon)
        return {"size": r["size"], "union": build_union_pool(r, iou_thr=cfg.union_iou)}

    def _fit_open(self, records: dict[int, dict], gt: dict[int, list], ids: list[int]):
        cfg, C = self.config, self.num_classes
        table = ProposalTable(records, ids, device=self.device)
        samples = sample_support(table, gt, C)
        kw = dict(dino_w=cfg.dino_w, svm_c=cfg.svm_c)
        self.svms_od = fit_bank(table, samples, ids, "owl+dino", C, **kw)
        if cfg.needs_flame_dino:
            self.svms_dino = fit_bank(table, samples, ids, "dino", C, **kw)
        self._build_scorers()

        # Pools of the support images come from SVMs that never saw them, like those of new images.
        if len(ids) >= 2:
            oof = dict(inner_folds=cfg.inner_folds, seed=cfg.seed, **kw)
            m_od, h_od = oof_margins(table, samples, ids, "owl+dino", C, **oof)
            if cfg.alpha == "auto":
                self.alpha, _ = select_alpha(records, m_od, gt, C, obj_power=cfg.objectness_power,
                                             multi_label=cfg.multi_label)
        else:
            m_od = score_bank(table, self.svms_od, ids, "owl+dino", scorer=self._scorer_od)
        pools = {i: self._open_pool(records[i], m_od[i]) for i in ids}

        proto_kw = dict(dino_w=cfg.dino_w, max_neg_per_class=cfg.max_neg_per_class, iou_thr=cfg.proto_iou)
        if cfg.needs_proto_od:
            self.proto_od = fit_proto_neg(ids, pools, gt, "union", "owl+dino", C, **proto_kw)
        if cfg.needs_proto_dino:
            self.proto_dino = fit_proto_neg(ids, pools, gt, "union", "dino", C, **proto_kw)
        if cfg.mode == "meta":
            comps: dict[str, dict] = {}
            if cfg.needs_flame_dino:
                m_d, h_d = oof_margins(table, samples, ids, "dino", C, **oof)
                for key, m, h in (("od", m_od, h_od), ("d", m_d, h_d)):
                    comps[f"m_{key}"] = {i: pick(m[i], pools[i]["union"]) for i in ids}
                    comps[f"h_{key}"] = {i: h[i][pools[i]["union"]["labels"]] for i in ids}
            if cfg.needs_proto_od:
                pkw = dict(inner_folds=cfg.inner_folds, sigma=cfg.sigma, neg_agg=cfg.neg_agg,
                           top_k_neg=cfg.top_k_neg, seed=cfg.seed, **proto_kw)
                comps["pd_od"], comps["pm_od"], comps["ph_od"] = nested_oof_proto_neg(
                    ids, [], pools, gt, "union", "owl+dino", C, **pkw)
                comps["pd_d"], comps["pm_d"], _ = nested_oof_proto_neg(ids, [], pools, gt, "union", "dino", C, **pkw)
            self._fit_meta(pools, gt, ids, comps)
        self._record_fit(pools, gt, ids)
        return self

    def _build_scorers(self):
        self._scorer_od = make_flame_scorer(self.svms_od, device=self.device) if self.svms_od is not None else None
        self._scorer_dino = make_flame_scorer(self.svms_dino, device=self.device) if self.svms_dino is not None else None

    # ------------------------------------------------------------------ scoring

    def _meta_features(self, pool_rec: dict, c: dict) -> np.ndarray:
        feats = self.config.meta_features
        if feats == "base":
            return build_meta_base_features(pool_rec)
        if feats == "proto":
            return build_meta_proto_features(pool_rec, c["pd_od"], c["pm_od"], c["pd_d"], c["pm_d"], has_proto=c["ph_od"])
        if feats == "flame":
            return build_meta_full_features(pool_rec, c["m_od"], c["m_d"], has_svm_od=c["h_od"], has_svm_dino=c["h_d"])
        return build_meta_flame_proto_features(
            pool_rec, c["m_od"], c["m_d"], c["pd_od"], c["pm_od"], c["pd_d"], c["pm_d"],
            has_svm_od=c["h_od"], has_svm_dino=c["h_d"], has_proto=c["ph_od"],
        )

    def _open_components(self, rec: dict) -> tuple[dict, dict[str, torch.Tensor]]:
        """Pool of one record labelled by adapted score, and its FLAME margins."""
        table = ProposalTable({0: rec}, [0], device=self.device)
        m = score_bank(table, self.svms_od, [0], "owl+dino", scorer=self._scorer_od)[0]
        pool_rec = self._open_pool(rec, m)
        u = pool_rec["union"]
        c = {"m_od": pick(m, u), "h_od": has_svm(self.svms_od)[u["labels"]]}
        if self.config.needs_flame_dino:
            m = score_bank(table, self.svms_dino, [0], "dino", scorer=self._scorer_dino)[0]
            c["m_d"], c["h_d"] = pick(m, u), has_svm(self.svms_dino)[u["labels"]]
        return pool_rec, c

    def _components(self, pool_rec: dict, c: dict[str, torch.Tensor] | None = None) -> dict[str, torch.Tensor]:
        """Score components of a pool; FLAME margins already in ``c`` are kept."""
        cfg = self.config
        one = {0: pool_rec}
        c = {} if c is None else c
        if cfg.needs_flame_od and "m_od" not in c:
            m, h = score_flame_svms(self.svms_od, [0], one, "union", "owl+dino", dino_w=cfg.dino_w,
                                    device=self.device, scorer=self._scorer_od)
            c["m_od"], c["h_od"] = m[0], h[0]
        if cfg.needs_flame_dino and "m_d" not in c:
            m, h = score_flame_svms(self.svms_dino, [0], one, "union", "dino", dino_w=cfg.dino_w,
                                    device=self.device, scorer=self._scorer_dino)
            c["m_d"], c["h_d"] = m[0], h[0]
        pkw = dict(dino_w=cfg.dino_w, sigma=cfg.sigma, neg_agg=cfg.neg_agg, top_k_neg=cfg.top_k_neg)
        if cfg.needs_proto_od:
            d, m, h = score_proto_neg(*self.proto_od, [0], one, "union", "owl+dino", **pkw)
            c["pd_od"], c["pm_od"], c["ph_od"] = d[0], m[0], h[0]
        if cfg.needs_proto_dino:
            d, m, _ = score_proto_neg(*self.proto_dino, [0], one, "union", "dino", **pkw)
            c["pd_d"], c["pm_d"] = d[0], m[0]
        return c

    def score_record(self, rec: dict) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict]:
        """Score every union candidate of one record (no thresholding). Returns ``(boxes, scores, labels, union)``."""
        cfg = self.config
        if not self.is_fitted:
            raise RuntimeError(f"Cascade(mode={cfg.mode!r}) is not fitted; call fit() / fit_records() or load()")
        c, power = None, 1.0
        if cfg.open_labels and cfg.mode != "zeroshot":
            pool_rec, c = self._open_components(rec)
            power = cfg.objectness_power
        else:
            pool_rec = {"size": rec["size"], "union": build_union_pool(rec, iou_thr=cfg.union_iou)}
        u = pool_rec["union"]
        if len(u["boxes"]) == 0:
            return (*_empty_det(), u)
        if cfg.mode == "zeroshot":
            return u["boxes"], u["owl_zs"].float(), u["labels"], u
        c = self._components(pool_rec, c)
        if cfg.mode == "meta":
            scores = predict_meta(self.meta, self._meta_features(pool_rec, c))
        else:
            margin = c["m_od"]
            if cfg.mode == "flame+proto":
                margin = torch.where(c["h_od"] > 0.5, margin, c["pm_od"])
            scores = (u["logits_c"] + self.alpha * margin).sigmoid() * u["obj"].sigmoid().pow(power)
        return u["boxes"], scores, u["labels"], u

    def detect_record(
        self,
        rec: dict,
        *,
        threshold: float = 0.0,
        top_k: int | None = 100,
        nms: float | None = None,
        ios_power: float | str | None = "auto",
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Score one cached record and post-process.

        ``ios_power='auto'`` applies Semantic-IoS (power 0.5, DINO embeddings) for the uncalibrated
        ``zeroshot`` / ``flame`` modes and nothing for ``meta`` (README: don't post-multiply calibrated
        meta probabilities; use a light ``nms=0.55`` there if anything). Output is sorted by score.
        """
        boxes, scores, labels, u = self.score_record(rec)
        if len(boxes) == 0:
            return _empty_det()
        if ios_power == "auto":
            ios_power = None if self.config.mode == "meta" else 0.5
        if ios_power:
            embeds = build_feature_block(u, "dino", dino_w=self.config.dino_w)
            boxes, scores, labels = semantic_ios_suppress(boxes, scores, labels, embeds, power=float(ios_power))
        if nms is not None:
            keep = batched_nms(boxes.float(), scores.float(), labels, nms)
            boxes, scores, labels = boxes[keep], scores[keep], labels[keep]
        order = torch.argsort(scores, descending=True, stable=True)  # ties keep union order (deterministic)
        order = order[scores[order] >= threshold]
        if top_k is not None:
            order = order[:top_k]
        return boxes[order], scores[order], labels[order]

    def detect_records(self, records: dict[int, dict], image_ids: list[int] | None = None, **kwargs) -> dict:
        ids = list(image_ids) if image_ids is not None else list(records)
        return {i: self.detect_record(records[i], **kwargs) for i in ids}

    def detect(self, images, *, falcon_dets=None, **kwargs):
        """Detect on one image (PIL or path) or a list; returns ``(boxes xyxy, scores, labels)`` per image.

        ``falcon_dets`` optionally supplies precomputed Falcon proposals (one list per image).
        Post-processing kwargs as in :meth:`detect_record`.
        """
        single = not isinstance(images, (list, tuple))
        images = [images] if single else list(images)
        if falcon_dets is not None and single:
            falcon_dets = [falcon_dets]
        out = [
            self.detect_record(self.extract(im, None if falcon_dets is None else falcon_dets[k]), **kwargs)
            for k, im in enumerate(images)
        ]
        return out[0] if single else out

    # ------------------------------------------------------------------ persistence

    def state_dict(self) -> dict:
        proto = lambda p: None if p is None else {"pos": list(p[0]), "neg": list(p[1])}  # noqa: E731
        svms = lambda s: None if s is None else [_svm_state(x) for x in s]  # noqa: E731
        return {
            "format": FORMAT_VERSION,
            "config": asdict(self.config),
            "svms_od": svms(self.svms_od),
            "svms_dino": svms(self.svms_dino),
            "proto_od": proto(self.proto_od),
            "proto_dino": proto(self.proto_dino),
            "meta": meta_state_dict(self.meta) if self.meta is not None else None,
            "alpha": self.alpha,
            "fit_info": self.fit_info,
        }

    def save(self, path: str | Path):
        """Save config + fitted SVMs, prototypes and meta model (not the support features)."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(self.state_dict(), path)

    @classmethod
    def load(cls, path: str | Path, *, device: str = "cuda", allow_pickle: bool = False, extractor=None) -> "Cascade":
        """Load a checkpoint. GBDT meta models are pickled: pass ``allow_pickle=True`` for trusted files only."""
        state = torch.load(path, weights_only=True, map_location="cpu")
        if state.get("format") not in (1, FORMAT_VERSION):
            raise ValueError(f"Unsupported cascade checkpoint format {state.get('format')!r} (expected {FORMAT_VERSION})")
        if state["format"] == 1:  # fitted on zero-shot labels, before there was a choice
            state["config"] = {**state["config"], "open_labels": False}
            state["alpha"] = state["config"]["alpha"]
        cas = cls(CascadeConfig(**state["config"]), device=device, extractor=extractor)
        cas.alpha = float(state["alpha"])
        cas.svms_od = state["svms_od"]
        cas.svms_dino = state["svms_dino"]
        cas.proto_od = (state["proto_od"]["pos"], state["proto_od"]["neg"]) if state["proto_od"] else None
        cas.proto_dino = (state["proto_dino"]["pos"], state["proto_dino"]["neg"]) if state["proto_dino"] else None
        cas.meta = meta_from_state_dict(state["meta"], allow_pickle=allow_pickle) if state["meta"] else None
        cas.fit_info = state.get("fit_info", {})
        cas._build_scorers()
        return cas
