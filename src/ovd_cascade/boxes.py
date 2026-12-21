"""Box conversion, Weighted Boxes Fusion (WBF), candidate union pooling, and GT labeling."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torchvision.ops import box_iou


def cxcywh_norm_to_xyxy(boxes: torch.Tensor, width: int, height: int) -> torch.Tensor:
    """Convert OWLv2 normalized ``[cx, cy, w, h]`` on a square-padded canvas to ``[x1, y1, x2, y2]``."""
    scale = float(max(width, height))
    cx, cy, w, h = boxes.unbind(-1)
    x1 = (cx - 0.5 * w) * scale
    y1 = (cy - 0.5 * h) * scale
    x2 = (cx + 0.5 * w) * scale
    y2 = (cy + 0.5 * h) * scale
    out = torch.stack([x1, y1, x2, y2], dim=-1)
    out[:, [0, 2]] = out[:, [0, 2]].clamp(0, width)
    out[:, [1, 3]] = out[:, [1, 3]].clamp(0, height)
    return out


def xywh_to_xyxy(box) -> list[float]:
    return [float(box[0]), float(box[1]), float(box[0] + box[2]), float(box[1] + box[3])]


def xyxy_to_xywh(box) -> list[float]:
    return [
        float(box[0]),
        float(box[1]),
        float(max(0.0, box[2] - box[0])),
        float(max(0.0, box[3] - box[1])),
    ]


def wbf_per_class(
    boxes_a: torch.Tensor,
    scores_a: torch.Tensor,
    labels_a: torch.Tensor,
    boxes_b: torch.Tensor,
    scores_b: torch.Tensor,
    labels_b: torch.Tensor,
    *,
    iou_thr: float = 0.55,
    w_a: float = 1.0,
    w_b: float = 1.0,
    mode: str = "model_avg",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Single-image per-class Weighted Boxes Fusion matching ``ovd-fuse`` defaults."""
    out_boxes, out_scores, out_labels = [], [], []
    all_labels = sorted(set(labels_a.tolist()) | set(labels_b.tolist()))
    for c in all_labels:
        ma = labels_a == c
        mb = labels_b == c
        items = [(b, float(s), 0, w_a) for b, s in zip(boxes_a[ma], scores_a[ma])]
        items += [(b, float(s), 1, w_b) for b, s in zip(boxes_b[mb], scores_b[mb])]
        items.sort(key=lambda t: t[1] * t[3], reverse=True)
        clusters = []
        for b, s, src, w in items:
            best_i = -1
            if clusters:
                cb = torch.stack([cl[0] / cl[1] for cl in clusters])
                ious = box_iou(b.unsqueeze(0), cb)[0]
                max_v, max_i = ious.max(0)
                if float(max_v) >= iou_thr:
                    best_i = int(max_i)
            sw = max(s * w, 1e-8)
            if best_i >= 0:
                cl = clusters[best_i]
                cl[0] = cl[0] + b * sw
                cl[1] += sw
                cl[2].append((s, src, w))
            else:
                clusters.append([b * sw, sw, [(s, src, w)]])
        total_w = w_a + w_b
        for wb, ws, members in clusters:
            fused_box = wb / ws
            if mode == "model_avg":
                best_per_src: dict[int, tuple[float, float]] = {}
                for s, src, w in members:
                    if src not in best_per_src or s > best_per_src[src][0]:
                        best_per_src[src] = (s, w)
                fused_score = sum(s * w for s, w in best_per_src.values()) / total_w
            elif mode == "max":
                fused_score = max(s for s, _, _ in members)
            elif mode == "avg":
                fused_score = sum(s * w for s, _, w in members) / total_w
            else:
                raise ValueError(f"Unknown WBF mode: {mode!r}")
            out_boxes.append(fused_box)
            out_scores.append(fused_score)
            out_labels.append(c)
    if not out_boxes:
        return torch.zeros((0, 4)), torch.zeros((0,)), torch.zeros((0,), dtype=torch.long)
    return torch.stack(out_boxes), torch.tensor(out_scores), torch.tensor(out_labels, dtype=torch.long)


def build_union_pool(rec: dict, iou_thr: float = 0.55) -> dict[str, torch.Tensor]:
    """Build a class-wise union/merged candidate pool from ``rec['owl']`` and ``rec['falcon']``.

    Matched same-class boxes (IoU >= ``iou_thr``) average coordinates 50/50 and retain OWL's
    embedding/logits along with agreement flags, Falcon's rank score, and ``pair_iou`` (box-to-box
    OWL/Falcon IoU). Unmatched Falcon boxes keep their own coordinates and carry their best-IoU
    matched OWLv2 patch embedding/logits, ``owl_patch_iou`` (Falcon-to-raw-OWL-patch IoU), and
    their DINO 2x2 RoI feature. When both parts carry ``row`` (see ``open_label.open_record``), each
    candidate keeps the row its features come from.
    """
    o, f = rec["owl"], rec["falcon"]
    rows_list = [] if "row" in o and "row" in f else None
    boxes_list, labels_list, embeds_list, dino_list = [], [], [], []
    logits_c_list, obj_list, zs_list = [], [], []
    has_f_list, has_o_list, f_rank_list, o_zs_list = [], [], [], []
    pair_iou_list, owl_patch_iou_list = [], []

    all_c = sorted(set(o["labels"].tolist()) | set(f["labels"].tolist()))
    for c in all_c:
        o_idx = (o["labels"] == c).nonzero()[:, 0]
        f_idx = (f["labels"] == c).nonzero()[:, 0]
        avail_f = torch.ones(len(f_idx), dtype=torch.bool)
        ious = box_iou(o["boxes"][o_idx], f["boxes"][f_idx]) if len(o_idx) and len(f_idx) else None

        for ii, oi in enumerate(o_idx.tolist()):
            ob = o["boxes"][oi]
            best_fi, best_iou = -1, 0.0
            if ious is not None and bool(avail_f.any()):
                row = ious[ii].masked_fill(~avail_f, -1.0)
                mv, mi = row.max(0)
                if float(mv) >= iou_thr:
                    best_fi = int(f_idx[int(mi)].item())
                    best_iou = float(mv)
                    avail_f[int(mi)] = False
            if best_fi >= 0:
                boxes_list.append(0.5 * (ob + f["boxes"][best_fi]))
                has_f_list.append(1.0)
                has_o_list.append(1.0)
                f_rank_list.append(float(f["scores"][best_fi]))
                o_zs_list.append(float(o["scores"][oi]))
                pair_iou_list.append(best_iou)
                owl_patch_iou_list.append(1.0)
            else:
                boxes_list.append(ob)
                has_f_list.append(0.0)
                has_o_list.append(1.0)
                f_rank_list.append(0.0)
                o_zs_list.append(float(o["scores"][oi]))
                pair_iou_list.append(0.0)
                owl_patch_iou_list.append(1.0)
            labels_list.append(c)
            embeds_list.append(o["owl_embeds"][oi])
            dino_list.append(o["dino_2x2"][oi])
            logits_c_list.append(float(o["logits_c"][oi]))
            obj_list.append(float(o["obj"][oi]))
            zs_list.append(float(o["scores"][oi]))
            if rows_list is not None:
                rows_list.append(int(o["row"][oi]))

        for jj, fi in enumerate(f_idx.tolist()):
            if not avail_f[jj]:
                continue
            boxes_list.append(f["boxes"][fi])
            labels_list.append(c)
            embeds_list.append(f["owl_embeds"][fi])
            dino_list.append(f["dino_2x2"][fi])
            logits_c_list.append(float(f["logits_c"][fi]))
            obj_list.append(float(f["obj"][fi]))
            zs_list.append(float(f["owl_zs"][fi]))
            has_f_list.append(1.0)
            has_o_list.append(0.0)
            f_rank_list.append(float(f["scores"][fi]))
            o_zs_list.append(0.0)
            pair_iou_list.append(0.0)
            owl_patch_iou_list.append(float(f["owl_patch_iou"][fi]))
            if rows_list is not None:
                rows_list.append(int(f["row"][fi]))

    extra = {} if rows_list is None else {"row": torch.tensor(rows_list, dtype=torch.long)}
    if not boxes_list:
        return {
            "boxes": torch.zeros((0, 4)),
            "labels": torch.zeros((0,), dtype=torch.long),
            "owl_embeds": torch.zeros((0, o["owl_embeds"].shape[-1]), dtype=torch.float16),
            "dino_2x2": torch.zeros((0, o["dino_2x2"].shape[-1]), dtype=torch.float16),
            "logits_c": torch.zeros((0,)),
            "obj": torch.zeros((0,)),
            "owl_zs": torch.zeros((0,)),
            "has_f": torch.zeros((0,)),
            "has_o": torch.zeros((0,)),
            "f_rank": torch.zeros((0,)),
            "o_zs": torch.zeros((0,)),
            "pair_iou": torch.zeros((0,)),
            "owl_patch_iou": torch.zeros((0,)),
            **extra,
        }
    return {
        "boxes": torch.stack(boxes_list),
        "labels": torch.tensor(labels_list, dtype=torch.long),
        "owl_embeds": torch.stack(embeds_list),
        "dino_2x2": torch.stack(dino_list),
        "logits_c": torch.tensor(logits_c_list),
        "obj": torch.tensor(obj_list),
        "owl_zs": torch.tensor(zs_list),
        "has_f": torch.tensor(has_f_list),
        "has_o": torch.tensor(has_o_list),
        "f_rank": torch.tensor(f_rank_list),
        "o_zs": torch.tensor(o_zs_list),
        "pair_iou": torch.tensor(pair_iou_list),
        "owl_patch_iou": torch.tensor(owl_patch_iou_list),
        **extra,
    }


def label_candidates(
    boxes: torch.Tensor,
    labels: torch.Tensor,
    gts: list[tuple[list[float], int]],
    iou_thr: float = 0.5,
) -> torch.Tensor:
    """Binary match label: 1.0 if a candidate overlaps a same-class GT box at IoU >= ``iou_thr``."""
    y = torch.zeros(len(boxes), dtype=torch.float32)
    if not gts or len(boxes) == 0:
        return y
    gt_boxes = torch.tensor([g[0] for g in gts], dtype=torch.float32)
    gt_cats = torch.tensor([g[1] for g in gts], dtype=torch.long)
    ious = box_iou(boxes, gt_boxes)
    same_cls = labels[:, None] == gt_cats[None, :]
    y[ious.masked_fill(~same_cls, -1.0).max(dim=1).values >= iou_thr] = 1.0
    return y


def box_ios_matrix(boxes: torch.Tensor) -> torch.Tensor:
    """Directed Intersection-over-Self matrix: ``ios[i, j] = area(b_i & b_j) / area(b_i)``."""
    if len(boxes) == 0:
        return torch.zeros((0, 0), dtype=boxes.dtype, device=boxes.device)
    lt = torch.maximum(boxes[:, None, :2], boxes[None, :, :2])
    rb = torch.minimum(boxes[:, None, 2:], boxes[None, :, 2:])
    wh = (rb - lt).clamp_min(0.0)
    inter = wh[:, :, 0] * wh[:, :, 1]
    area = (
        (boxes[:, 2] - boxes[:, 0]).clamp_min(0.0) * (boxes[:, 3] - boxes[:, 1]).clamp_min(0.0)
    ).clamp_min(1e-6)
    return inter / area[:, None]


def compute_max_sem_ios(
    boxes: torch.Tensor,
    scores: torch.Tensor,
    labels: torch.Tensor,
    embeds: torch.Tensor | None = None,
    *,
    use_semantic: bool = True,
) -> torch.Tensor:
    """Per-box max same-class (semantic-weighted) IoS against higher-scoring boxes.

    Within each class sorted by descending ``scores``, box ``i`` receives:
        ``max_{j < i} IoS(i, j) * max(0, cos(e_i, e_j))`` (or plain ``IoS(i, j)`` when
    ``use_semantic=False``).
    """
    n = len(boxes)
    if n == 0:
        return torch.zeros((0,), dtype=torch.float32, device=boxes.device)
    if use_semantic:
        if embeds is None:
            raise ValueError("embeds must be provided when use_semantic=True")
        norm_e = F.normalize(embeds.float(), dim=-1)
    out = torch.zeros((n,), dtype=torch.float32, device=boxes.device)
    for c in labels.unique().tolist():
        idx = (labels == c).nonzero()[:, 0]
        if len(idx) <= 1:
            continue
        order = torch.argsort(scores[idx].float(), descending=True)
        idx = idx[order]
        ios = torch.tril(box_ios_matrix(boxes[idx].float()), diagonal=-1)
        if use_semantic:
            ec = norm_e[idx]
            ios = ios * (ec @ ec.T).clamp_min(0.0)
        out[idx] = ios.max(dim=-1).values.clamp(0.0, 1.0)
    return out


def semantic_ios_suppress(
    boxes: torch.Tensor,
    scores: torch.Tensor,
    labels: torch.Tensor,
    embeds: torch.Tensor | None = None,
    *,
    use_semantic: bool = True,
    power: float = 0.5,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Soft duplicate suppression (adapted from ``no-time-to-train`` to bounding boxes).

    Decays each box score by ``(1 - max_sem_ios) ** power`` against higher-scoring same-class
    boxes. Recommended for uncalibrated 0-shot and standalone FLAME scores (boosts F1 without
    hurting mAP); avoid post-multiplying calibrated meta-reranker probabilities.
    """
    if len(boxes) == 0:
        return boxes, scores, labels
    max_ios = compute_max_sem_ios(boxes, scores, labels, embeds, use_semantic=use_semantic)
    new_scores = scores.float() * torch.pow((1.0 - max_ios).clamp_min(0.0), power)
    return boxes, new_scores, labels
