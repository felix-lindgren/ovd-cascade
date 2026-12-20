"""ovd-cascade: Proposal-conditioned detection cascades combining high-recall proposers
(e.g. Falcon-Perception) with OWLv2, DINOv2, FLAME RBF-SVMs, and lightweight meta-rerankers.
"""

from .boxes import (
    build_union_pool,
    cxcywh_norm_to_xyxy,
    label_candidates,
    wbf_per_class,
    xywh_to_xyxy,
    xyxy_to_xywh,
)
from .eval import evaluate_coco, evaluate_subset, make_dets
from .flame_score import fit_and_score_flame, fit_flame_svms, nested_oof_flame, score_flame_svms
from .meta import build_meta_base_features, build_meta_full_features, fit_predict_meta

__all__ = [
    "build_meta_base_features",
    "build_meta_full_features",
    "build_union_pool",
    "cxcywh_norm_to_xyxy",
    "evaluate_coco",
    "evaluate_subset",
    "fit_and_score_flame",
    "fit_flame_svms",
    "fit_predict_meta",
    "label_candidates",
    "make_dets",
    "nested_oof_flame",
    "score_flame_svms",
    "wbf_per_class",
    "xywh_to_xyxy",
    "xyxy_to_xywh",
]
