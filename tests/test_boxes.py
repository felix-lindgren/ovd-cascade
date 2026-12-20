"""Unit tests for CPU box, union pooling, labeling, and meta-feature helpers."""

import torch

from ovd_cascade.boxes import build_union_pool, cxcywh_norm_to_xyxy, label_candidates, wbf_per_class
from ovd_cascade.meta import build_meta_base_features, build_meta_full_features


def _make_record():
    return {
        "size": (100, 100),
        "owl": {
            "boxes": torch.tensor([[10.0, 10.0, 30.0, 30.0], [60.0, 60.0, 80.0, 80.0]]),
            "scores": torch.tensor([0.8, 0.2]),
            "labels": torch.tensor([0, 1]),
            "logits_c": torch.tensor([2.0, -1.0]),
            "obj": torch.tensor([1.5, 0.1]),
            "owl_embeds": torch.randn(2, 8, dtype=torch.float16),
            "dino_2x2": torch.randn(2, 16, dtype=torch.float16),
        },
        "falcon": {
            "boxes": torch.tensor([[11.0, 11.0, 31.0, 31.0], [20.0, 60.0, 40.0, 80.0]]),
            "scores": torch.tensor([1.0, 0.5]),
            "labels": torch.tensor([0, 0]),
            "logits_c": torch.tensor([1.8, -0.5]),
            "obj": torch.tensor([1.4, 0.3]),
            "owl_zs": torch.tensor([0.65, 0.22]),
            "owl_patch_iou": torch.tensor([0.88, 0.72]),
            "owl_embeds": torch.randn(2, 8, dtype=torch.float16),
            "dino_2x2": torch.randn(2, 16, dtype=torch.float16),
        },
    }


def test_cxcywh_norm_to_xyxy_clamps():
    boxes = torch.tensor([[0.5, 0.5, 1.2, 0.5]])
    out = cxcywh_norm_to_xyxy(boxes, width=100, height=50)
    assert out.shape == (1, 4)
    assert out[0, 0].item() == 0.0
    assert out[0, 2].item() == 100.0
    assert out[0, 3].item() == 50.0


def test_wbf_model_avg():
    ba = torch.tensor([[10.0, 10.0, 30.0, 30.0]])
    sa = torch.tensor([0.8])
    la = torch.tensor([0])
    bb = torch.tensor([[10.0, 10.0, 30.0, 30.0], [50.0, 50.0, 70.0, 70.0]])
    sb = torch.tensor([0.4, 0.6])
    lb = torch.tensor([0, 0])
    boxes, scores, labels = wbf_per_class(ba, sa, la, bb, sb, lb, iou_thr=0.55, mode="model_avg")
    assert len(boxes) == 2
    assert torch.allclose(scores, torch.tensor([0.6, 0.3]), atol=1e-5)
    assert labels.tolist() == [0, 0]


def test_build_union_pool_and_meta_shapes():
    rec = _make_record()
    rec["union"] = build_union_pool(rec, iou_thr=0.55)
    u = rec["union"]
    # Class 0: 1 matched (OWL+Falcon) + 1 Falcon-only; Class 1: 1 OWL-only
    assert len(u["boxes"]) == 3
    assert int(((u["has_f"] == 1) & (u["has_o"] == 1)).sum()) == 1
    assert int(((u["has_f"] == 1) & (u["has_o"] == 0)).sum()) == 1
    assert int(((u["has_f"] == 0) & (u["has_o"] == 1)).sum()) == 1

    xb = build_meta_base_features(rec)
    xf = build_meta_full_features(rec, torch.zeros(3), torch.ones(3))
    assert xb.shape == (3, 9)
    assert xf.shape == (3, 11)


def test_label_candidates():
    boxes = torch.tensor([[10.0, 10.0, 30.0, 30.0], [10.0, 10.0, 30.0, 30.0]])
    labels = torch.tensor([0, 1])
    gts = [([10.0, 10.0, 30.0, 30.0], 0)]
    y = label_candidates(boxes, labels, gts, iou_thr=0.5)
    assert y.tolist() == [1.0, 0.0]
