"""COCOeval metrics (mAP, mAP50, mAP75, mAR, per-class AP) and greedy best-F1 @ IoU 0.5."""

from __future__ import annotations

import contextlib
import copy
import io
import sys
from collections import defaultdict

import numpy as np
import torch
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from torchvision.ops import box_iou

from .boxes import xywh_to_xyxy, xyxy_to_xywh


def make_dets(boxes_by_img: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]]) -> list[dict]:
    dets = []
    for iid, (boxes, scores, labels) in boxes_by_img.items():
        for b, s, l in zip(boxes.tolist(), scores.tolist(), labels.tolist()):
            dets.append({"image_id": int(iid), "category_id": int(l), "bbox": xyxy_to_xywh(b), "score": float(s)})
    return dets


def evaluate_coco(
    coco_gt_dict: dict,
    dets: list[dict],
    gt_by_img: dict[int, list],
    name: str,
    *,
    max_dets: int = 100,
    include_per_class: bool = False,
) -> dict:
    coco_gt = COCO()
    coco_gt.dataset = coco_gt_dict
    coco_gt.createIndex()
    if not dets:
        out = {"name": name, "mAP": 0.0, "mAP50": 0.0, "mAP75": 0.0, "mAR": 0.0, "F1": 0.0, "P": 0.0, "R": 0.0}
        if include_per_class:
            out["per_class_ap"] = {}
        return out
    old_stdout = sys.stdout
    sys.stdout = io.StringIO()
    try:
        coco_dt = coco_gt.loadRes(dets)
        ev = COCOeval(coco_gt, coco_dt, "bbox")
        ev.params.maxDets = [1, 10, max_dets]
        ev.evaluate()
        ev.accumulate()
        ev.summarize()
    finally:
        sys.stdout = old_stdout
    stats = ev.stats

    dets_by_img: dict[int, list[dict]] = defaultdict(list)
    for d in dets:
        dets_by_img[int(d["image_id"])].append(d)
    scored_matches = []
    total_gt = sum(len(v) for v in gt_by_img.values())
    for iid, dlist in dets_by_img.items():
        dlist = sorted(dlist, key=lambda x: x["score"], reverse=True)[:max_dets]
        gts = gt_by_img.get(iid, [])
        if not gts:
            scored_matches.extend((d["score"], 0) for d in dlist)
            continue
        gt_boxes = torch.tensor([g[0] for g in gts], dtype=torch.float32)
        gt_cats = [g[1] for g in gts]
        matched: set[int] = set()
        for d in dlist:
            db = torch.tensor([xywh_to_xyxy(d["bbox"])], dtype=torch.float32)
            ious = box_iou(db, gt_boxes)[0]
            best_j, best_iou = -1, 0.5
            for j, cat in enumerate(gt_cats):
                if cat == d["category_id"] and j not in matched and float(ious[j]) >= best_iou:
                    best_iou = float(ious[j])
                    best_j = j
            if best_j >= 0:
                matched.add(best_j)
                scored_matches.append((d["score"], 1))
            else:
                scored_matches.append((d["score"], 0))
    scored_matches.sort(key=lambda x: x[0], reverse=True)
    tp_cum = np.cumsum([m[1] for m in scored_matches])
    fp_cum = np.cumsum([1 - m[1] for m in scored_matches])
    if len(tp_cum):
        rec = tp_cum / max(total_gt, 1)
        prec = tp_cum / np.maximum(tp_cum + fp_cum, 1)
        f1 = 2 * prec * rec / np.maximum(prec + rec, 1e-12)
        best_i = int(np.argmax(f1))
        best_f1, best_p, best_r = float(f1[best_i]), float(prec[best_i]), float(rec[best_i])
    else:
        best_f1 = best_p = best_r = 0.0

    result = {
        "name": name,
        "mAP": float(stats[0]),
        "mAP50": float(stats[1]),
        "mAP75": float(stats[2]),
        "mAR": float(stats[8]),
        "F1": best_f1,
        "P": best_p,
        "R": best_r,
    }
    if include_per_class:
        per_cls = {}
        precisions = ev.eval["precision"]
        for k, cat in enumerate(coco_gt_dict["categories"]):
            p = precisions[:, :, k, 0, 2]
            p = p[p > -1]
            per_cls[cat["name"]] = float(p.mean()) if p.size else 0.0
        result["per_class_ap"] = per_cls
    return result


def evaluate_subset(
    coco_gt_full: dict,
    gt_by_img_all: dict[int, list],
    eval_ids: list[int],
    boxes_by_img: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    name: str = "",
    *,
    max_dets: int = 100,
) -> dict:
    eval_set = set(eval_ids)
    gt_dict = {
        "info": coco_gt_full.get("info", {}),
        "licenses": [],
        "images": [im for im in coco_gt_full["images"] if int(im["id"]) in eval_set],
        "annotations": [a for a in coco_gt_full["annotations"] if int(a["image_id"]) in eval_set],
        "categories": coco_gt_full["categories"],
    }
    sub_gt = {i: gt_by_img_all[i] for i in eval_ids}
    sub_boxes = {i: boxes_by_img[i] for i in eval_ids}
    return evaluate_coco(gt_dict, make_dets(sub_boxes), sub_gt, name, max_dets=max_dets)


def coco_ap_eval(
    dets_by_img: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    gt_by_img: dict[int, list],
    num_classes: int,
    *,
    max_dets: int = 100,
) -> COCOeval:
    """Matched (not accumulated) all-area COCOeval over the images of ``dets_by_img``."""
    ids = sorted(dets_by_img)
    anns = []
    for i in ids:
        for box, c in gt_by_img.get(i, []):
            x, y, w, h = xyxy_to_xywh(box)
            anns.append({"id": len(anns) + 1, "image_id": i, "category_id": int(c), "bbox": [x, y, w, h],
                         "area": w * h, "iscrowd": 0})
    with contextlib.redirect_stdout(io.StringIO()):
        gt = COCO()
        gt.dataset = {"images": [{"id": i} for i in ids], "annotations": anns,
                      "categories": [{"id": c, "name": str(c)} for c in range(num_classes)]}
        gt.createIndex()
        dets = make_dets(dets_by_img)
        ev = COCOeval(gt, gt.loadRes(dets) if dets else COCO(), "bbox")
        ev.params.imgIds = ids
        ev.params.areaRng, ev.params.areaRngLbl = [[0, 1e10]], ["all"]
        ev.params.maxDets = [max_dets]
        ev.evaluate()
    return ev


def _accumulated_map(ev: COCOeval, image_rows=None) -> float:
    n_img = len(ev.params.imgIds)
    if image_rows is not None:
        ev = copy.copy(ev)
        per_class = [ev.evalImgs[k * n_img : (k + 1) * n_img] for k in range(len(ev.params.catIds))]
        ev.evalImgs = [cls[i] for cls in per_class for i in image_rows]
        ev.params = copy.deepcopy(ev.params)
        ev.params.imgIds = list(range(len(image_rows)))
        ev._paramsEval = copy.deepcopy(ev.params)
    with contextlib.redirect_stdout(io.StringIO()):
        ev.accumulate()
    p = ev.eval["precision"]
    p = p[p > -1]
    return float(p.mean()) if p.size else 0.0


def fast_map(dets_by_img, gt_by_img, num_classes: int, *, max_dets: int = 100) -> float:
    """COCO mAP@[.5:.95] over all areas, without the other metrics (for selection on support images)."""
    return _accumulated_map(coco_ap_eval(dets_by_img, gt_by_img, num_classes, max_dets=max_dets))


def paired_bootstrap(ev_a: COCOeval, ev_b: COCOeval, *, draws: int = 200, seed: int = 0) -> dict:
    """Image bootstrap of ``mAP(b) - mAP(a)``: difference, SE and 95% interval."""
    n = len(ev_a.params.imgIds)
    if ev_a.params.imgIds != ev_b.params.imgIds:
        raise ValueError("both evaluations must cover the same images")
    rng = np.random.default_rng(seed)
    d = []
    for _ in range(draws):
        rows = rng.integers(0, n, n)
        d.append(_accumulated_map(ev_b, rows) - _accumulated_map(ev_a, rows))
    lo, hi = np.percentile(d, [2.5, 97.5])
    return {"diff": _accumulated_map(ev_b) - _accumulated_map(ev_a), "se": float(np.std(d)), "lo": float(lo), "hi": float(hi)}
