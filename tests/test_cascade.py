"""Fit / save / load / detect round trips for the Cascade API on synthetic records (CPU)."""

import pytest
import torch

pytest.importorskip("OWLv2torch")

from ovd_cascade.cascade import Cascade, CascadeConfig  # noqa: E402

D_OWL, D_DINO = 8, 16  # dino_2x2 width must be 4 * DINO dim for dino_block("d2", ...)


def _part(boxes, labels, pos, gen, *, falcon=False):
    n = len(boxes)
    # Positives share a class-specific direction in both embedding spaces, so FLAME/Proto can learn them.
    owl = torch.randn(n, D_OWL, generator=gen) * 0.3
    dino = torch.randn(n, D_DINO, generator=gen) * 0.3
    for k in range(n):
        if pos[k]:
            owl[k, labels[k]] += 2.0
            dino[k, labels[k]] += 2.0
    part = {
        "boxes": torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4),
        "scores": torch.rand(n, generator=gen),
        "labels": torch.tensor(labels, dtype=torch.long),
        "logits_c": torch.randn(n, generator=gen),
        "obj": torch.randn(n, generator=gen),
        "owl_embeds": owl.half(),
        "dino_2x2": dino.half(),
    }
    # Zero-shot logits of every class; row k's own class holds logits_c.
    part["logits"] = torch.randn(n, 2, generator=gen) - 3
    part["logits"][torch.arange(n), part["labels"]] = part["logits_c"]
    if falcon:
        part["owl_zs"] = torch.rand(n, generator=gen)
        part["owl_patch_iou"] = torch.rand(n, generator=gen)
    return part


def _dataset(n_images=12, seed=0):
    gen = torch.Generator().manual_seed(seed)
    records, gt = {}, {}
    for i in range(n_images):
        gts = []
        o_boxes, o_labels, o_pos = [], [], []
        f_boxes, f_labels, f_pos = [], [], []
        for c in (0, 1):
            x = float(torch.randint(0, 150, (1,), generator=gen)) + c * 200
            g = [x, 20.0, x + 40.0, 60.0]
            gts.append((g, c))
            o_boxes.append([g[0] + 1, g[1] + 1, g[2] + 1, g[3] + 1]); o_labels.append(c); o_pos.append(True)
            f_boxes.append([g[0] - 1, g[1], g[2], g[3] - 1]); f_labels.append(c); f_pos.append(True)
            for _ in range(3):  # background boxes for both classes
                y = float(torch.randint(100, 300, (1,), generator=gen))
                o_boxes.append([x, y, x + 30, y + 30]); o_labels.append(c); o_pos.append(False)
                f_boxes.append([x + 50, y, x + 80, y + 30]); f_labels.append(c); f_pos.append(False)
        records[i] = {
            "size": (400, 400),
            "owl": _part(o_boxes, o_labels, o_pos, gen),
            "falcon": _part(f_boxes, f_labels, f_pos, gen, falcon=True),
        }
        records[i]["props"] = {k: records[i]["owl"][k] for k in ("boxes", "logits", "obj", "owl_embeds", "dino_2x2")}
        gt[i] = gts
    return records, gt


def _extractor_cfg():
    return {"owl_size": "base", "dino_name": "dinov2_vits14", "dino_long_side": 224, "owl_top_k": 50,
            "owl_nms_iou": 0.5, "falcon": None}


@pytest.mark.parametrize("open_labels", [True, False])
@pytest.mark.parametrize(
    "mode,meta_model,meta_features",
    [
        ("zeroshot", "logreg", "base"),
        ("flame", "logreg", "base"),
        ("flame+proto", "logreg", "base"),
        ("meta", "logreg", "base"),
        ("meta", "logreg", "proto"),
        ("meta", "logreg", "flame"),
        ("meta", "logreg", "flame+proto"),
        ("meta", "gbdt", "flame+proto"),
    ],
)
def test_fit_save_load_detect_round_trip(tmp_path, mode, meta_model, meta_features, open_labels):
    records, gt = _dataset()
    train, test = list(range(9)), [9, 10, 11]
    cfg = CascadeConfig(["a", "b"], mode=mode, meta_model=meta_model, meta_features=meta_features,
                        open_labels=open_labels, inner_folds=3, extractor=_extractor_cfg())
    cas = Cascade(cfg, device="cpu").fit_records(records, gt, train)
    assert cas.is_fitted
    before = cas.detect_records(records, test, top_k=None, ios_power=None)

    path = tmp_path / "cascade.pt"
    cas.save(path)
    if meta_model == "gbdt" and mode == "meta":
        with pytest.raises(ValueError, match="allow_pickle"):
            Cascade.load(path, device="cpu")
    loaded = Cascade.load(path, device="cpu", allow_pickle=True)
    assert loaded.config == cfg
    assert loaded.alpha == cas.alpha
    after = loaded.detect_records(records, test, top_k=None, ios_power=None)

    for i in test:
        for a, b in zip(before[i], after[i]):
            torch.testing.assert_close(a, b)
        boxes, scores, labels = after[i]
        assert len(boxes) == len(scores) == len(labels) > 0
        assert bool((scores[:-1] >= scores[1:]).all())


def test_fitted_scorer_separates_positives():
    records, gt = _dataset(n_images=16)
    cfg = CascadeConfig(["a", "b"], mode="meta", inner_folds=3, extractor=_extractor_cfg())
    cas = Cascade(cfg, device="cpu").fit_records(records, gt, list(range(12)))
    for i in range(12, 16):
        boxes, scores, labels = cas.detect_record(records[i], top_k=2)
        # The two GT objects (one per class) should be the top-2.
        assert sorted(labels.tolist()) == [0, 1]


def test_postprocess_threshold_topk_nms():
    records, gt = _dataset()
    cas = Cascade(CascadeConfig(["a", "b"], mode="zeroshot", extractor=_extractor_cfg()), device="cpu")
    full = cas.detect_record(records[0], top_k=None, ios_power=None)
    assert len(cas.detect_record(records[0], top_k=3, ios_power=None)[0]) == 3
    thr = float(full[1].median())
    assert bool((cas.detect_record(records[0], threshold=thr, top_k=None, ios_power=None)[1] >= thr).all())
    assert len(cas.detect_record(records[0], nms=0.01, top_k=None, ios_power=None)[0]) <= len(full[0])
    # 'auto' applies Semantic-IoS (power 0.5) for non-meta modes: scores can only go down.
    ios = cas.detect_record(records[0], top_k=None)
    assert len(ios[0]) == len(full[0])
    assert float(ios[1].sum()) <= float(full[1].sum()) + 1e-6


def test_meta_requires_two_images_and_fit_before_detect():
    records, gt = _dataset(n_images=2)
    cas = Cascade(CascadeConfig(["a", "b"], mode="meta", extractor=_extractor_cfg()), device="cpu")
    with pytest.raises(RuntimeError, match="not fitted"):
        cas.detect_record(records[0])
    with pytest.raises(ValueError, match=">= 2 support images"):
        cas.fit_records(records, gt, [0])


def test_invalid_config_rejected():
    with pytest.raises(ValueError):
        CascadeConfig(["a"], mode="bogus")
    with pytest.raises(ValueError):
        CascadeConfig(["a"], meta_features="bogus")


def _misnamed(records):
    """Swap the zero-shot logits of the two classes, so zero-shot always names the wrong class."""
    out = {}
    for i, r in records.items():
        r = {**r, "falcon": {k: v[:0] for k, v in r["falcon"].items()}}
        n = len(r["owl"]["labels"])
        good = r["owl"]["labels"]
        logits = torch.full((n, 2), -2.0)
        logits[torch.arange(n), 1 - good] = 0.0
        r["props"] = {**r["props"], "logits": logits}
        r["owl"] = {**r["owl"], "labels": 1 - good, "logits": logits, "logits_c": torch.zeros(n)}
        out[i] = r
    return out


def test_open_labels_recover_objects_zero_shot_misnames():
    records, gt = _dataset(n_images=16)
    records = _misnamed(records)
    train, test = list(range(12)), list(range(12, 16))

    def recall(open_labels):
        cfg = CascadeConfig(["a", "b"], mode="flame", open_labels=open_labels, alpha=8.0, inner_folds=3,
                            extractor=_extractor_cfg())
        cas = Cascade(cfg, device="cpu").fit_records(records, gt, train)
        hits = 0
        for i in test:
            boxes, _, labels = cas.detect_record(records[i], top_k=None, ios_power=None)
            for g, c in gt[i]:
                hits += bool((((boxes - torch.tensor(g)).abs().max(1).values < 3) & (labels == c)).any())
        return hits / (2 * len(test))

    assert recall(open_labels=False) == 0.0  # no candidate ever carries the right class
    assert recall(open_labels=True) == 1.0


def test_open_labels_need_all_class_records_and_format_1_stays_frozen(tmp_path):
    records, gt = _dataset()
    old = {i: {k: v for k, v in r.items() if k != "props"} for i, r in records.items()}
    cfg = CascadeConfig(["a", "b"], mode="flame", extractor=_extractor_cfg())
    with pytest.raises(ValueError, match="re-extract"):
        Cascade(cfg, device="cpu").fit_records(old, gt)

    cas = Cascade(CascadeConfig(["a", "b"], mode="flame", open_labels=False, alpha=8.0, extractor=_extractor_cfg()),
                  device="cpu").fit_records(old, gt, list(range(9)))
    state = cas.state_dict()
    state["format"] = 1
    del state["alpha"]
    for key in ("open_labels", "multi_label", "use_falcon", "objectness_power"):
        del state["config"][key]
    torch.save(state, tmp_path / "v1.pt")
    loaded = Cascade.load(tmp_path / "v1.pt", device="cpu")
    assert not loaded.config.open_labels and loaded.alpha == 8.0
    for a, b in zip(cas.detect_record(old[10]), loaded.detect_record(old[10])):
        torch.testing.assert_close(a, b)


def test_dino_weight_survives_standardization():
    """Scaling features before standardizing cancels the weight; it must change the fitted kernel."""
    from ovd_cascade.open_label import ProposalTable, fit_bank, sample_support, score_bank

    records, gt = _dataset()
    ids = list(records)
    table = ProposalTable(records, ids, device="cpu")
    samples = sample_support(table, gt, 2)
    m = [score_bank(table, fit_bank(table, samples, ids, "owl+dino", 2, dino_w=w), ids[:1], "owl+dino")[0]
         for w in (0.1, 0.9)]
    assert float((m[0] - m[1]).abs().max()) > 1e-2
