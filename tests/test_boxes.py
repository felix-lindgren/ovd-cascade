"""Unit tests for CPU box, union pooling, labeling, nested CV, and meta-feature helpers."""

import pytest
import torch

from ovd_cascade.boxes import build_union_pool, cxcywh_norm_to_xyxy, label_candidates, wbf_per_class
from ovd_cascade.flame_score import nested_oof_flame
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
    matched_m = (u["has_f"] == 1) & (u["has_o"] == 1)
    fal_only_m = (u["has_f"] == 1) & (u["has_o"] == 0)
    owl_only_m = (u["has_f"] == 0) & (u["has_o"] == 1)
    assert int(matched_m.sum()) == 1
    assert int(fal_only_m.sum()) == 1
    assert int(owl_only_m.sum()) == 1

    # pair_iou is non-zero only for matched pairs; owl_patch_iou is 1.0 for OWL-sourced and f_piou for Falcon-only
    assert float(u["pair_iou"][matched_m]) > 0.55
    assert float(u["pair_iou"][fal_only_m]) == 0.0
    assert float(u["pair_iou"][owl_only_m]) == 0.0
    assert float(u["owl_patch_iou"][matched_m]) == 1.0
    assert float(u["owl_patch_iou"][owl_only_m]) == 1.0
    assert torch.isclose(u["owl_patch_iou"][fal_only_m], torch.tensor([0.72])).all()

    xb = build_meta_base_features(rec)
    xf_default = build_meta_full_features(rec, torch.zeros(3), torch.ones(3))
    xf_flags = build_meta_full_features(
        rec,
        torch.zeros(3),
        torch.ones(3),
        has_svm_od=torch.tensor([1.0, 0.0, 1.0]),
        has_svm_dino=torch.tensor([1.0, 1.0, 0.0]),
    )
    assert xb.shape == (3, 10)
    assert xf_default.shape == (3, 14)
    assert (xf_default[:, 12:] == 1.0).all()
    assert xf_flags[:, 12].tolist() == [1.0, 0.0, 1.0]
    assert xf_flags[:, 13].tolist() == [1.0, 1.0, 0.0]


def test_build_union_pool_greedy_falls_back_to_second_best_unmatched():
    # Two overlapping OWL boxes and two overlapping Falcon boxes of the same class.
    # Both OWL boxes have highest IoU with Falcon box 0, while OWL box 1 also overlaps
    # Falcon box 1 at IoU >= 0.55. Both OWL boxes should match instead of leaving OWL box 1 unmatched.
    rec = {
        "size": (100, 100),
        "owl": {
            "boxes": torch.tensor([[10.0, 10.0, 50.0, 50.0], [12.0, 10.0, 52.0, 50.0]]),
            "scores": torch.tensor([0.9, 0.8]),
            "labels": torch.tensor([0, 0]),
            "logits_c": torch.tensor([2.0, 1.5]),
            "obj": torch.tensor([1.5, 1.2]),
            "owl_embeds": torch.randn(2, 8, dtype=torch.float16),
            "dino_2x2": torch.randn(2, 16, dtype=torch.float16),
        },
        "falcon": {
            "boxes": torch.tensor([[11.0, 10.0, 51.0, 50.0], [16.0, 10.0, 56.0, 50.0]]),
            "scores": torch.tensor([1.0, 0.5]),
            "labels": torch.tensor([0, 0]),
            "logits_c": torch.tensor([1.8, 1.2]),
            "obj": torch.tensor([1.4, 1.0]),
            "owl_zs": torch.tensor([0.7, 0.6]),
            "owl_patch_iou": torch.tensor([0.9, 0.85]),
            "owl_embeds": torch.randn(2, 8, dtype=torch.float16),
            "dino_2x2": torch.randn(2, 16, dtype=torch.float16),
        },
    }
    u = build_union_pool(rec, iou_thr=0.55)
    assert len(u["boxes"]) == 2
    assert int(((u["has_f"] == 1) & (u["has_o"] == 1)).sum()) == 2


def test_nested_oof_flame_is_strictly_leak_free():
    records = {}
    for iid in range(10):
        rec = _make_record()
        rec["union"] = build_union_pool(rec, iou_thr=0.55)
        records[iid] = rec
    gt_by_img = {iid: [([10.0, 10.0, 30.0, 30.0], 0)] for iid in range(10)}
    train_ids = list(range(8))
    val_ids = [8, 9]
    val_set = set(val_ids)

    calls: list[tuple[set[int], set[int]]] = []

    def fake_fit_score(tr, va, recs, gt, src, mode, nc, **kwargs):
        tr_s, va_s = set(tr), set(va)
        assert tr_s.isdisjoint(va_s)
        # No inner training call may ever observe outer val_ids
        assert tr_s.isdisjoint(val_set)
        calls.append((tr_s, va_s))
        m = {i: torch.full((len(recs[i][src]["boxes"]),), float(len(tr))) for i in va}
        h = {i: torch.ones(len(recs[i][src]["boxes"])) for i in va}
        return m, h

    margins, has_svm = nested_oof_flame(
        train_ids, val_ids, records, gt_by_img, "union", "owl+dino", 2,
        inner_folds=4, seed=0, fit_score_fn=fake_fit_score,
    )
    assert set(margins.keys()) == set(range(10))
    assert set(has_svm.keys()) == set(range(10))
    # 4 inner folds + 1 outer train->val fit
    assert len(calls) == 5
    # Inner OOF scores came from 6 training images; outer val scores came from all 8 training images
    for i in train_ids:
        assert torch.allclose(margins[i], torch.full((3,), 6.0))
    for i in val_ids:
        assert torch.allclose(margins[i], torch.full((3,), 8.0))

    with pytest.raises(ValueError, match="disjoint"):
        nested_oof_flame([0, 1], [1, 2], records, gt_by_img, "union", "owl+dino", 2, fit_score_fn=fake_fit_score)


def test_label_candidates():
    boxes = torch.tensor([[10.0, 10.0, 30.0, 30.0], [10.0, 10.0, 30.0, 30.0]])
    labels = torch.tensor([0, 1])
    gts = [([10.0, 10.0, 30.0, 30.0], 0)]
    y = label_candidates(boxes, labels, gts, iou_thr=0.5)
    assert y.tolist() == [1.0, 0.0]
