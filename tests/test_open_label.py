import numpy as np
import pytest
import torch

from ovd_cascade.eval import coco_ap_eval, evaluate_coco, fast_map, make_dets, paired_bootstrap
from ovd_cascade.open_label import adapted_scores, open_record, pick, select_rows


def _detections(n_images=12, num_classes=3, seed=0):
    """Jittered, partly mislabelled detections with false positives, and their ground truth."""
    rng = np.random.default_rng(seed)
    dets, gt = {}, {}
    for i in range(n_images):
        xy = rng.uniform(0, 300, (6, 2))
        wh = rng.uniform(12, 120, (6, 2))
        boxes = np.concatenate([xy, xy + wh], 1)
        labels = rng.integers(0, num_classes, 6)
        gt[i] = [(b.tolist(), int(c)) for b, c in zip(boxes[:4], labels[:4])]  # two boxes stay false positives
        jitter = boxes + rng.normal(0, 4, boxes.shape)
        flip = rng.random(6) < 0.2
        dets[i] = (torch.tensor(jitter).float(), torch.tensor(rng.random(6)).float(),
                   torch.tensor(np.where(flip, (labels + 1) % num_classes, labels)))
    return dets, gt


def _coco(gt, num_classes=3):
    anns = [
        {"id": n + 1, "image_id": i, "category_id": c, "bbox": [b[0], b[1], b[2] - b[0], b[3] - b[1]],
         "area": (b[2] - b[0]) * (b[3] - b[1]), "iscrowd": 0}
        for n, (i, b, c) in enumerate((i, b, c) for i, v in gt.items() for b, c in v)
    ]
    return {"images": [{"id": i, "width": 640, "height": 640} for i in gt],
            "categories": [{"id": c, "name": str(c)} for c in range(num_classes)], "annotations": anns}


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_fast_map_matches_the_reported_map(seed):
    dets, gt = _detections(seed=seed)
    want = evaluate_coco(_coco(gt), make_dets(dets), gt, "x")["mAP"]
    assert 0.05 < want < 0.95
    assert fast_map(dets, gt, 3) == pytest.approx(want, abs=1e-6)


def test_paired_bootstrap_reports_the_map_difference():
    a, gt = _detections()
    b = {i: (x + 3.0, s, l) for i, (x, s, l) in a.items()}
    r = paired_bootstrap(coco_ap_eval(a, gt, 3), coco_ap_eval(b, gt, 3), draws=20)
    assert r["diff"] == pytest.approx(fast_map(b, gt, 3) - fast_map(a, gt, 3), abs=1e-6)
    same = paired_bootstrap(coco_ap_eval(a, gt, 3), coco_ap_eval(a, gt, 3), draws=20)
    assert same["diff"] == same["se"] == 0.0


def test_margin_moves_a_box_to_another_class():
    logits, obj = torch.tensor([[0.0, -2.0]]), torch.tensor([3.0])
    boxes = torch.tensor([[0.0, 0.0, 10.0, 10.0]])
    for margin, want in ((torch.zeros(1, 2), 0), (torch.tensor([[-1.0, 1.0]]), 1)):
        _, labels = select_rows(boxes, adapted_scores(logits, obj, margin, 3.0, 0.5))
        assert labels.tolist() == [want]


def test_multi_label_keeps_several_classes_per_box():
    boxes, scores = torch.tensor([[0.0, 0.0, 10.0, 10.0]]), torch.tensor([[0.9, 0.8]])
    assert select_rows(boxes, scores)[1].tolist() == [0]
    rows, labels = select_rows(boxes, scores, multi_label=True)
    assert rows.tolist() == [0, 0] and sorted(labels.tolist()) == [0, 1]


def test_open_record_without_falcon_and_margin_lookup():
    from test_cascade import _dataset

    records, _ = _dataset(n_images=1)
    rec = records[0]
    n, f = len(rec["props"]["boxes"]), len(rec["falcon"]["boxes"])
    margins = torch.randn(n + f, 2)
    r = open_record(rec, margins, alpha=2.0)
    assert len(r["falcon"]["boxes"]) == f
    assert torch.equal(r["falcon"]["labels"], rec["falcon"]["labels"])  # Falcon was asked for this class
    assert torch.equal(pick(margins, r["owl"]), margins[r["owl"]["row"], r["owl"]["labels"]])
    assert len(open_record(rec, margins, alpha=2.0, use_falcon=False)["falcon"]["boxes"]) == 0
