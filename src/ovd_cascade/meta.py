"""Lightweight meta-rerankers (LogReg and GBDT) over union-pool signals and FLAME margins."""

from __future__ import annotations

import numpy as np
import torch
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from .boxes import label_candidates


def build_meta_base_features(rec: dict, union_key: str = "union") -> np.ndarray:
    """10 score/agreement/geometry features for every candidate in ``rec[union_key]``:
    ``[has_f, has_o, has_f*has_o, f_rank, o_zs, logits_c, obj, pair_iou, owl_patch_iou, log_rel_area]``.
    """
    u = rec[union_key]
    if len(u["boxes"]) == 0:
        return np.zeros((0, 10), dtype=np.float32)
    W, H = rec["size"]
    wh = (u["boxes"][:, 2:] - u["boxes"][:, :2]).clamp_min(1.0)
    area_log = torch.log(wh[:, 0] * wh[:, 1] / float(W * H))
    return torch.stack(
        [
            u["has_f"],
            u["has_o"],
            u["has_f"] * u["has_o"],
            u["f_rank"],
            u["o_zs"],
            u["logits_c"],
            u["obj"],
            u["pair_iou"],
            u["owl_patch_iou"],
            area_log,
        ],
        dim=-1,
    ).numpy().astype(np.float32)


def _to_f32_1d(arr: torch.Tensor | np.ndarray) -> np.ndarray:
    out = arr.detach().cpu().numpy() if isinstance(arr, torch.Tensor) else np.asarray(arr)
    return out.astype(np.float32, copy=False)


def build_meta_full_features(
    rec: dict,
    flame_od_margin: torch.Tensor | np.ndarray,
    flame_dino_margin: torch.Tensor | np.ndarray,
    *,
    has_svm_od: torch.Tensor | np.ndarray | None = None,
    has_svm_dino: torch.Tensor | np.ndarray | None = None,
    union_key: str = "union",
) -> np.ndarray:
    """Base 10 features plus ``[flame_od_margin, flame_dino_margin, has_svm_od, has_svm_dino]`` (14 total)."""
    xb = build_meta_base_features(rec, union_key=union_key)
    if len(xb) == 0:
        return np.zeros((0, 14), dtype=np.float32)
    od = _to_f32_1d(flame_od_margin)
    di = _to_f32_1d(flame_dino_margin)
    h_od = _to_f32_1d(has_svm_od) if has_svm_od is not None else np.ones_like(od, dtype=np.float32)
    h_di = _to_f32_1d(has_svm_dino) if has_svm_dino is not None else np.ones_like(di, dtype=np.float32)
    return np.concatenate([xb, od[:, None], di[:, None], h_od[:, None], h_di[:, None]], axis=1)


def _pack_proto_cols(
    proto_od_decay: torch.Tensor | np.ndarray,
    proto_od_margin: torch.Tensor | np.ndarray,
    proto_dino_decay: torch.Tensor | np.ndarray,
    proto_dino_margin: torch.Tensor | np.ndarray,
    has_proto: torch.Tensor | np.ndarray | None = None,
) -> np.ndarray:
    pd_od = _to_f32_1d(proto_od_decay)
    pm_od = _to_f32_1d(proto_od_margin)
    pd_di = _to_f32_1d(proto_dino_decay)
    pm_di = _to_f32_1d(proto_dino_margin)
    hp = _to_f32_1d(has_proto) if has_proto is not None else np.ones_like(pd_od, dtype=np.float32)
    return np.stack([pd_od, pm_od, pd_di, pm_di, hp], axis=1).astype(np.float32)


def build_meta_proto_features(
    rec: dict,
    proto_od_decay: torch.Tensor | np.ndarray,
    proto_od_margin: torch.Tensor | np.ndarray,
    proto_dino_decay: torch.Tensor | np.ndarray,
    proto_dino_margin: torch.Tensor | np.ndarray,
    *,
    has_proto: torch.Tensor | np.ndarray | None = None,
    union_key: str = "union",
) -> np.ndarray:
    """Zero-SVM meta features: base 10 + 5 prototype/hard-negative features (15 total)."""
    xb = build_meta_base_features(rec, union_key=union_key)
    if len(xb) == 0:
        return np.zeros((0, 15), dtype=np.float32)
    extra = _pack_proto_cols(proto_od_decay, proto_od_margin, proto_dino_decay, proto_dino_margin, has_proto)
    return np.concatenate([xb, extra], axis=1)


def build_meta_flame_proto_features(
    rec: dict,
    flame_od_margin: torch.Tensor | np.ndarray,
    flame_dino_margin: torch.Tensor | np.ndarray,
    proto_od_decay: torch.Tensor | np.ndarray,
    proto_od_margin: torch.Tensor | np.ndarray,
    proto_dino_decay: torch.Tensor | np.ndarray,
    proto_dino_margin: torch.Tensor | np.ndarray,
    *,
    has_svm_od: torch.Tensor | np.ndarray | None = None,
    has_svm_dino: torch.Tensor | np.ndarray | None = None,
    has_proto: torch.Tensor | np.ndarray | None = None,
    union_key: str = "union",
) -> np.ndarray:
    """Full 14 FLAME features + 5 prototype/hard-negative features (19 total)."""
    xf = build_meta_full_features(
        rec,
        flame_od_margin,
        flame_dino_margin,
        has_svm_od=has_svm_od,
        has_svm_dino=has_svm_dino,
        union_key=union_key,
    )
    if len(xf) == 0:
        return np.zeros((0, 19), dtype=np.float32)
    extra = _pack_proto_cols(proto_od_decay, proto_od_margin, proto_dino_decay, proto_dino_margin, has_proto)
    return np.concatenate([xf, extra], axis=1)


def fit_predict_meta(
    train_ids: list[int],
    val_ids: list[int],
    records: dict[int, dict],
    gt_by_img: dict[int, list],
    feature_fn,
    *,
    model_type: str = "logreg",
    union_key: str = "union",
    seed: int = 0,
) -> dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    """Fit a balanced ``logreg`` or ``gbdt`` meta-reranker on ``train_ids`` and score ``val_ids``."""
    X_tr = np.concatenate([feature_fn(i) for i in train_ids], axis=0)
    y_tr = np.concatenate(
        [
            label_candidates(records[i][union_key]["boxes"], records[i][union_key]["labels"], gt_by_img[i]).numpy()
            for i in train_ids
        ],
        axis=0,
    )
    out: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
    if model_type == "gbdt":
        clf = HistGradientBoostingClassifier(
            max_depth=4,
            max_iter=150,
            learning_rate=0.05,
            l2_regularization=1.0,
            class_weight="balanced",
            random_state=seed,
        )
        clf.fit(X_tr, y_tr)
        for i in val_ids:
            u = records[i][union_key]
            xv = feature_fn(i)
            prob = torch.from_numpy(clf.predict_proba(xv)[:, 1].astype(np.float32)) if len(xv) else torch.zeros((0,))
            out[i] = (u["boxes"], prob, u["labels"])
    elif model_type == "logreg":
        scaler = StandardScaler().fit(X_tr)
        clf = LogisticRegression(C=0.5, max_iter=500, class_weight="balanced")
        clf.fit(scaler.transform(X_tr), y_tr)
        for i in val_ids:
            u = records[i][union_key]
            xv = feature_fn(i)
            prob = (
                torch.from_numpy(clf.predict_proba(scaler.transform(xv))[:, 1].astype(np.float32))
                if len(xv)
                else torch.zeros((0,))
            )
            out[i] = (u["boxes"], prob, u["labels"])
    else:
        raise ValueError(f"Unknown model_type: {model_type!r}")
    return out
