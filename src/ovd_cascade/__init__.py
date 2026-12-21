"""ovd-cascade: Proposal-conditioned detection cascades combining high-recall proposers
(e.g. Falcon-Perception) with OWLv2, DINOv2, FLAME RBF-SVMs, and lightweight meta-rerankers.
"""

from .boxes import (
    box_ios_matrix,
    build_union_pool,
    compute_max_sem_ios,
    cxcywh_norm_to_xyxy,
    label_candidates,
    semantic_ios_suppress,
    wbf_per_class,
    xywh_to_xyxy,
    xyxy_to_xywh,
)
from .cascade import Cascade, CascadeConfig
from .eval import evaluate_coco, evaluate_subset, make_dets
from .flame_score import (
    fit_and_score_flame,
    fit_flame_svms,
    make_flame_scorer,
    nested_oof_flame,
    score_flame_svms,
)
from .meta import (
    build_meta_base_features,
    build_meta_flame_proto_features,
    build_meta_full_features,
    build_meta_proto_features,
    fit_meta,
    fit_predict_meta,
    predict_meta,
)
from .proto_score import (
    combine_flame_with_proto_fallback,
    fit_and_score_proto_neg,
    fit_proto_neg,
    nested_oof_proto_neg,
    score_proto_neg,
)

__all__ = [
    "Cascade",
    "CascadeConfig",
    "box_ios_matrix",
    "build_meta_base_features",
    "build_meta_flame_proto_features",
    "build_meta_full_features",
    "build_meta_proto_features",
    "build_union_pool",
    "combine_flame_with_proto_fallback",
    "compute_max_sem_ios",
    "cxcywh_norm_to_xyxy",
    "evaluate_coco",
    "evaluate_subset",
    "fit_and_score_flame",
    "fit_and_score_proto_neg",
    "fit_flame_svms",
    "fit_meta",
    "fit_predict_meta",
    "fit_proto_neg",
    "label_candidates",
    "make_dets",
    "make_flame_scorer",
    "nested_oof_flame",
    "nested_oof_proto_neg",
    "predict_meta",
    "score_flame_svms",
    "score_proto_neg",
    "semantic_ios_suppress",
    "wbf_per_class",
    "xywh_to_xyxy",
    "xyxy_to_xywh",
]
