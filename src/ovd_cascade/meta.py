"""Lightweight meta-rerankers (LogReg and GBDT) over union-pool signals and FLAME margins."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from .boxes import label_candidates

PRIOR_FILE = Path(__file__).parent / "data" / "meta_prior.npz"
PRIOR_SETS = ("dior200", "flir200", "coco100")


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


def load_meta_prior(sets=PRIOR_SETS) -> list[tuple[np.ndarray, np.ndarray]]:
    """Reranker training rows of other datasets, one ``(X, y)`` per name in ``sets``.

    The 14 columns of :func:`build_meta_full_features` never mention a class, so what they say about a
    good box carries over. Every set holds 4000 candidates (half of them correct) of images the FLAME
    SVMs had not seen, from supports of 5, 10, 20 and 40 images (``scripts/run_lowshot_bench.py prior``).
    """
    unknown = [n for n in sets if n not in PRIOR_SETS]
    if unknown:
        raise ValueError(f"unknown prior sets {unknown}; available: {PRIOR_SETS}")
    with np.load(PRIOR_FILE, allow_pickle=False) as z:
        return [(z[f"{n}_X"], z[f"{n}_y"].astype(np.float32)) for n in sets]


def _equal_weights(ys: list[np.ndarray]) -> np.ndarray:
    """Row weights that give every part the same total and balance the classes within each part; mean 1."""
    w = []
    for y in ys:
        pos = y > 0
        if pos.any() and not pos.all():
            w.append(np.where(pos, 0.5 / max(pos.sum(), 1), 0.5 / max((~pos).sum(), 1)))
        else:
            w.append(np.full(len(y), 1.0 / max(len(y), 1)))
    w = np.concatenate(w)
    return w * (len(w) / w.sum())


def fit_meta(X: np.ndarray, y: np.ndarray, *, model_type: str = "logreg", seed: int = 0,
             prior: list[tuple[np.ndarray, np.ndarray]] | None = None) -> dict:
    """Fit a balanced ``logreg`` (standardized) or ``gbdt`` meta-reranker; returns ``{"type", "clf", "scaler"}``.

    ``prior`` adds ``(X, y)`` rows of other datasets (see :func:`load_meta_prior`). The support and each
    prior dataset then weigh the same in total, whatever their number of rows.
    """
    if model_type not in ("logreg", "gbdt"):
        raise ValueError(f"Unknown model_type: {model_type!r}")
    weight, balance = None, "balanced"
    if prior:
        parts = [*prior, (X, y)]
        weight, balance = _equal_weights([t for _, t in parts]), None
        X, y = np.concatenate([x for x, _ in parts]), np.concatenate([t for _, t in parts])
    if model_type == "gbdt":
        clf = HistGradientBoostingClassifier(
            max_depth=4,
            max_iter=150,
            learning_rate=0.05,
            l2_regularization=1.0,
            class_weight=balance,
            random_state=seed,
        )
        clf.fit(X, y, sample_weight=weight)
        return {"type": "gbdt", "clf": clf, "scaler": None}
    scaler = StandardScaler().fit(X, sample_weight=weight)
    clf = LogisticRegression(C=0.5, max_iter=500, class_weight=balance)
    clf.fit(scaler.transform(X), y, sample_weight=weight)
    return {"type": "logreg", "clf": clf, "scaler": scaler}


def predict_meta(meta: dict, X: np.ndarray) -> torch.Tensor:
    """Positive-class probability for every row of ``X``."""
    if len(X) == 0:
        return torch.zeros((0,))
    if meta["scaler"] is not None:
        X = meta["scaler"].transform(X)
    return torch.from_numpy(meta["clf"].predict_proba(X)[:, 1].astype(np.float32))


def meta_state_dict(meta: dict) -> dict:
    """Serialize a fitted meta model. LogReg becomes plain tensors; GBDT is pickled into a uint8 tensor."""
    if meta["type"] == "logreg":
        clf, sc = meta["clf"], meta["scaler"]
        return {
            "type": "logreg",
            "coef": torch.from_numpy(clf.coef_.copy()),
            "intercept": torch.from_numpy(clf.intercept_.copy()),
            "classes": torch.from_numpy(np.asarray(clf.classes_, dtype=np.float64)),
            "scaler_mean": torch.from_numpy(sc.mean_.copy()),
            "scaler_scale": torch.from_numpy(sc.scale_.copy()),
            "scaler_var": torch.from_numpy(sc.var_.copy()),
            "n_samples_seen": int(sc.n_samples_seen_),
        }
    if meta["type"] == "gbdt":
        import pickle

        blob = pickle.dumps(meta["clf"], protocol=pickle.HIGHEST_PROTOCOL)
        return {"type": "gbdt", "pickle": torch.frombuffer(bytearray(blob), dtype=torch.uint8)}
    raise ValueError(f"Unknown meta type: {meta['type']!r}")


def meta_from_state_dict(state: dict, *, allow_pickle: bool = False) -> dict:
    """Inverse of :func:`meta_state_dict`. GBDT needs ``allow_pickle=True`` (only for trusted files)."""
    if state["type"] == "logreg":
        sc = StandardScaler()
        sc.mean_ = state["scaler_mean"].numpy()
        sc.scale_ = state["scaler_scale"].numpy()
        sc.var_ = state["scaler_var"].numpy()
        sc.n_samples_seen_ = state["n_samples_seen"]
        sc.n_features_in_ = len(sc.mean_)
        clf = LogisticRegression(C=0.5, max_iter=500, class_weight="balanced")
        clf.coef_ = state["coef"].numpy()
        clf.intercept_ = state["intercept"].numpy()
        clf.classes_ = state["classes"].numpy()
        clf.n_features_in_ = clf.coef_.shape[1]
        return {"type": "logreg", "clf": clf, "scaler": sc}
    if state["type"] == "gbdt":
        if not allow_pickle:
            raise ValueError("GBDT meta models are pickled; load with allow_pickle=True only if you trust the file")
        import pickle

        return {"type": "gbdt", "clf": pickle.loads(state["pickle"].numpy().tobytes()), "scaler": None}
    raise ValueError(f"Unknown meta type: {state['type']!r}")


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
    meta = fit_meta(X_tr, y_tr, model_type=model_type, seed=seed)
    out: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
    for i in val_ids:
        u = records[i][union_key]
        out[i] = (u["boxes"], predict_meta(meta, feature_fn(i)), u["labels"])
    return out
