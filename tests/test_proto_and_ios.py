"""Unit tests for Semantic-IoS duplicate suppression and instance-balanced Proto-Neg scoring."""

import pytest
import torch

from ovd_cascade.boxes import box_ios_matrix, build_union_pool, compute_max_sem_ios, semantic_ios_suppress
from ovd_cascade.meta import build_meta_flame_proto_features, build_meta_proto_features
from ovd_cascade.proto_score import (
    combine_flame_with_proto_fallback,
    fit_and_score_proto_neg,
    nested_oof_proto_neg,
)


def _make_record(owl_e=None, dino_e=None):
    return {
        "size": (100, 100),
        "owl": {
            "boxes": torch.tensor([[10.0, 10.0, 30.0, 30.0], [60.0, 60.0, 80.0, 80.0]]),
            "scores": torch.tensor([0.8, 0.2]),
            "labels": torch.tensor([0, 1]),
            "logits_c": torch.tensor([2.0, -1.0]),
            "obj": torch.tensor([1.5, 0.1]),
            "owl_embeds": owl_e if owl_e is not None else torch.randn(2, 8, dtype=torch.float16),
            "dino_2x2": dino_e if dino_e is not None else torch.randn(2, 16, dtype=torch.float16),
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


def test_box_ios_matrix_asymmetry():
    # Box 0: 40x40 (area 1600); Box 1: 20x20 nested completely inside Box 0 (area 400)
    boxes = torch.tensor([[0.0, 0.0, 40.0, 40.0], [10.0, 10.0, 30.0, 30.0]])
    ios = box_ios_matrix(boxes)
    assert torch.isclose(ios[0, 1], torch.tensor(0.25))
    assert torch.isclose(ios[1, 0], torch.tensor(1.0))


def test_semantic_ios_suppress_respects_embedding_similarity_and_class():
    # Box 0 (high score) encloses Box 1 (lower score, same class) and Box 2 (lower score, other class).
    boxes = torch.tensor([
        [0.0, 0.0, 40.0, 40.0],
        [10.0, 10.0, 30.0, 30.0],
        [10.0, 10.0, 30.0, 30.0],
    ])
    scores = torch.tensor([0.9, 0.6, 0.5])
    labels = torch.tensor([0, 0, 1])

    # Identical embeddings -> Box 1 fully suppressed, Box 0 & Box 2 untouched
    same_emb = torch.tensor([[1.0, 0.0], [1.0, 0.0], [1.0, 0.0]])
    _, out_same, _ = semantic_ios_suppress(boxes, scores, labels, same_emb, use_semantic=True, power=0.5)
    assert torch.isclose(out_same[0], torch.tensor(0.9))
    assert torch.isclose(out_same[1], torch.tensor(0.0))
    assert torch.isclose(out_same[2], torch.tensor(0.5))

    # Orthogonal embeddings -> Box 1 NOT suppressed with use_semantic=True, suppressed with use_semantic=False
    orth_emb = torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 0.0]])
    max_sem = compute_max_sem_ios(boxes, scores, labels, orth_emb, use_semantic=True)
    assert max_sem.tolist() == [0.0, 0.0, 0.0]
    _, out_orth, _ = semantic_ios_suppress(boxes, scores, labels, orth_emb, use_semantic=True, power=0.5)
    assert torch.allclose(out_orth, scores)

    _, out_plain, _ = semantic_ios_suppress(boxes, scores, labels, None, use_semantic=False, power=0.5)
    assert torch.isclose(out_plain[1], torch.tensor(0.0))


def test_proto_neg_1shot_instance_balancing_and_hard_neg_decay():
    # Train image has:
    # - GT 0 (class 0): 3 overlapping proposals all with embedding [1, 0, 0]
    # - GT 1 (class 0): 1 proposal with embedding [0, 1, 0]
    # Instance-balanced proto should weight GT 0 and GT 1 equally -> normalized([1, 1, 0]).
    # - Negative (class 0): 1 proposal with embedding [0, 0, 1]
    records = {
        0: {
            "union": {
                "boxes": torch.tensor([
                    [0.0, 0.0, 20.0, 20.0],
                    [1.0, 0.0, 21.0, 20.0],
                    [0.0, 1.0, 20.0, 21.0],
                    [50.0, 50.0, 70.0, 70.0],
                    [80.0, 80.0, 95.0, 95.0],
                ]),
                "labels": torch.tensor([0, 0, 0, 0, 0]),
                "owl_zs": torch.tensor([0.9, 0.8, 0.7, 0.85, 0.6]),
            }
        },
        1: {
            "union": {
                "boxes": torch.tensor([
                    [0.0, 0.0, 20.0, 20.0],
                    [40.0, 40.0, 60.0, 60.0],
                    [70.0, 70.0, 90.0, 90.0],
                ]),
                "labels": torch.tensor([0, 0, 1]),  # class 1 has no positives in train
                "owl_zs": torch.tensor([0.5, 0.5, 0.5]),
            }
        },
    }
    feat_cache = {
        0: torch.tensor([
            [1.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ]),
        1: torch.tensor([
            [0.7071, 0.7071, 0.0],  # aligns with positive proto
            [0.2, 0.2, 0.96],       # close to hard negative
            [1.0, 0.0, 0.0],        # unseen class 1
        ]),
    }
    gt_by_img = {
        0: [([0.0, 0.0, 20.0, 20.0], 0), ([50.0, 50.0, 70.0, 70.0], 0)],
        1: [],
    }

    for neg_agg in ("max", "top5"):
        dec, mrg, hp = fit_and_score_proto_neg(
            [0], [1], records, gt_by_img, "union", "owl", num_classes=2,
            neg_agg=neg_agg, feat_cache=feat_cache,
        )
        assert hp[1].tolist() == [1.0, 1.0, 0.0]
        # Positive-aligned candidate beats hard-negative-aligned candidate on both decay and margin
        assert float(dec[1][0]) > 0.99
        assert float(dec[1][0]) > float(dec[1][1])
        assert float(mrg[1][0]) > 0.99
        assert float(mrg[1][1]) < 0.0
        # Unseen class 1 stays 0
        assert float(dec[1][2]) == 0.0
        assert float(mrg[1][2]) == 0.0

    # Verify 1-shot (single GT box) works cleanly too
    gt_1shot = {0: [([50.0, 50.0, 70.0, 70.0], 0)], 1: []}
    dec1, mrg1, hp1 = fit_and_score_proto_neg(
        [0], [1], records, gt_1shot, "union", "owl", num_classes=2, feat_cache=feat_cache
    )
    assert hp1[1].tolist() == [1.0, 1.0, 0.0]
    assert float(dec1[1][0]) > float(dec1[1][1])


def test_combine_flame_with_proto_fallback():
    fl = {0: torch.tensor([2.5, 0.0, -1.0])}
    hs = {0: torch.tensor([1.0, 0.0, 1.0])}
    pr = {0: torch.tensor([0.1, 0.7, 0.2])}
    out = combine_flame_with_proto_fallback(fl, hs, pr)
    assert torch.allclose(out[0], torch.tensor([2.5, 0.7, -1.0]))


def test_nested_oof_proto_neg_is_leak_free():
    records = {}
    for iid in range(8):
        rec = _make_record()
        rec["union"] = build_union_pool(rec, iou_thr=0.55)
        records[iid] = rec
    gt_by_img = {iid: [([10.0, 10.0, 30.0, 30.0], 0)] for iid in range(8)}
    train_ids = list(range(6))
    val_ids = [6, 7]
    val_set = set(val_ids)
    calls = []

    def fake_fn(tr, va, recs, gt, src, mode, nc, **kwargs):
        assert set(tr).isdisjoint(set(va))
        assert set(tr).isdisjoint(val_set)
        calls.append((set(tr), set(va)))
        d = {i: torch.full((len(recs[i][src]["boxes"]),), float(len(tr))) for i in va}
        m = {i: torch.zeros(len(recs[i][src]["boxes"])) for i in va}
        h = {i: torch.ones(len(recs[i][src]["boxes"])) for i in va}
        return d, m, h

    dec, mrg, hp = nested_oof_proto_neg(
        train_ids, val_ids, records, gt_by_img, "union", "owl+dino", 2,
        inner_folds=3, seed=0, fit_score_fn=fake_fn,
    )
    assert len(calls) == 4  # 3 inner + 1 outer
    assert set(dec.keys()) == set(range(8))
    for i in train_ids:
        assert torch.allclose(dec[i], torch.full((3,), 4.0))
    for i in val_ids:
        assert torch.allclose(dec[i], torch.full((3,), 6.0))

    with pytest.raises(ValueError, match="disjoint"):
        nested_oof_proto_neg([0, 1], [1, 2], records, gt_by_img, "union", "owl+dino", 2, fit_score_fn=fake_fn)


def test_meta_proto_and_flame_proto_shapes():
    rec = _make_record()
    rec["union"] = build_union_pool(rec, iou_thr=0.55)
    z = torch.zeros(3)
    o = torch.ones(3)
    xp = build_meta_proto_features(rec, o, z, o, z, has_proto=o)
    xfp = build_meta_flame_proto_features(rec, z, o, o, z, o, z, has_svm_od=o, has_svm_dino=z, has_proto=o)
    assert xp.shape == (3, 15)
    assert xfp.shape == (3, 19)

    # Empty pool edge case
    empty_rec = {
        "size": (100, 100),
        "union": {k: v[:0] for k, v in rec["union"].items()},
    }
    assert build_meta_proto_features(empty_rec, z[:0], z[:0], z[:0], z[:0]).shape == (0, 15)
    assert build_meta_flame_proto_features(empty_rec, z[:0], z[:0], z[:0], z[:0], z[:0], z[:0]).shape == (0, 19)
