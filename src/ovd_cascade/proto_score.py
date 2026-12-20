"""Training-free instance-balanced prototype + hard-negative decay scoring.

Adapted from ``no-time-to-train`` (Apache-2.0) to proposal-conditioned detection pools:
1. Two-step positive averaging: average L2-normalized proposal features *per GT instance*
   first, then average across instances per class (prevents large objects with many proposals
   from dominating class prototypes, and works from 1 single positive box).
2. Hard-negative bank: store top-``max_neg_per_class`` highest-scoring same-class false
   positives per class from the support set.
3. Exponential hard-negative decay:
       ``decay = s_pos * exp(-clamp(s_neg - s_pos, min=0) / sigma)``
   alongside the signed cosine margin ``s_pos - s_neg``.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from torchvision.ops import box_iou

from .flame_score import build_feature_block


def fit_proto_neg(
    train_ids: list[int],
    records: dict[int, dict],
    gt_by_img: dict[int, list],
    source_key: str,
    feat_mode: str,
    num_classes: int,
    *,
    dino_w: float = 0.25,
    max_neg_per_class: int = 256,
    iou_thr: float = 0.5,
    feat_cache: dict[int, torch.Tensor] | None = None,
) -> tuple[list[torch.Tensor | None], list[torch.Tensor | None]]:
    """Build per-class instance-balanced positive prototypes and hard-negative banks on ``train_ids``."""
    inst_protos: list[list[torch.Tensor]] = [[] for _ in range(num_classes)]
    neg_feats: list[list[torch.Tensor]] = [[] for _ in range(num_classes)]
    neg_scores: list[list[torch.Tensor]] = [[] for _ in range(num_classes)]

    for iid in train_ids:
        part = records[iid][source_key]
        if len(part["boxes"]) == 0:
            continue
        x = feat_cache[iid] if feat_cache is not None else build_feature_block(part, feat_mode, dino_w=dino_w)
        x = F.normalize(x.float(), dim=-1)
        boxes = part["boxes"]
        labels = part["labels"]
        zs = part["owl_zs"] if "owl_zs" in part else part["scores"]
        gts = gt_by_img[iid]

        if gts:
            gt_b = torch.tensor([g[0] for g in gts], dtype=torch.float32)
            gt_c = torch.tensor([g[1] for g in gts], dtype=torch.long)
            ious = box_iou(boxes, gt_b)
            same_cls = labels[:, None] == gt_c[None, :]
            best_iou, best_gt = ious.masked_fill(~same_cls, -1.0).max(dim=1)
            pos_mask = best_iou >= iou_thr

            for g_idx in range(len(gts)):
                c = int(gt_c[g_idx].item())
                m = pos_mask & (best_gt == g_idx)
                if bool(m.any()):
                    inst_protos[c].append(F.normalize(x[m].mean(dim=0), dim=-1))

            neg_mask = ~pos_mask
        else:
            neg_mask = torch.ones(len(boxes), dtype=torch.bool)

        if bool(neg_mask.any()):
            neg_idx = neg_mask.nonzero()[:, 0]
            for c in labels[neg_idx].unique().tolist():
                mc = neg_idx[labels[neg_idx] == c]
                neg_feats[c].append(x[mc])
                neg_scores[c].append(zs[mc])

    pos_proto: list[torch.Tensor | None] = [None] * num_classes
    neg_bank: list[torch.Tensor | None] = [None] * num_classes
    for c in range(num_classes):
        if inst_protos[c]:
            pos_proto[c] = F.normalize(torch.stack(inst_protos[c], dim=0).mean(dim=0), dim=-1)
        if neg_feats[c]:
            nf = torch.cat(neg_feats[c], dim=0)
            ns = torch.cat(neg_scores[c], dim=0)
            if len(nf) > max_neg_per_class:
                top_i = torch.topk(ns, k=max_neg_per_class).indices
                nf = nf[top_i]
            neg_bank[c] = nf
    return pos_proto, neg_bank


def score_proto_neg(
    pos_proto: list[torch.Tensor | None],
    neg_bank: list[torch.Tensor | None],
    val_ids: list[int],
    records: dict[int, dict],
    source_key: str,
    feat_mode: str,
    *,
    dino_w: float = 0.25,
    sigma: float = 0.8,
    neg_agg: str = "max",
    top_k_neg: int = 5,
    feat_cache: dict[int, torch.Tensor] | None = None,
) -> tuple[dict[int, torch.Tensor], dict[int, torch.Tensor], dict[int, torch.Tensor]]:
    """Score ``val_ids`` against fitted prototypes and hard-negative banks.

    Returns ``(decay_by_img, margin_by_img, has_proto_by_img)``.
    ``neg_agg`` supports ``'max'`` (exact ``no-time-to-train``) or ``'top5'`` / ``'topk'``.
    """
    if neg_agg not in ("max", "top5", "topk"):
        raise ValueError(f"Unknown neg_agg: {neg_agg!r}; choose 'max', 'top5', or 'topk'")

    decay_out: dict[int, torch.Tensor] = {}
    margin_out: dict[int, torch.Tensor] = {}
    has_out: dict[int, torch.Tensor] = {}

    for iid in val_ids:
        part = records[iid][source_key]
        n = len(part["boxes"])
        if n == 0:
            decay_out[iid] = torch.zeros((0,), dtype=torch.float32)
            margin_out[iid] = torch.zeros((0,), dtype=torch.float32)
            has_out[iid] = torch.zeros((0,), dtype=torch.float32)
            continue

        x = feat_cache[iid] if feat_cache is not None else build_feature_block(part, feat_mode, dino_w=dino_w)
        x = F.normalize(x.float(), dim=-1)
        lbls = part["labels"]
        dec = torch.zeros((n,), dtype=torch.float32)
        mrg = torch.zeros((n,), dtype=torch.float32)
        hp = torch.zeros((n,), dtype=torch.float32)

        for c in lbls.unique().tolist():
            mc = (lbls == c).nonzero()[:, 0]
            if pos_proto[c] is None:
                continue
            hp[mc] = 1.0
            s_pos = (x[mc] @ pos_proto[c]).clamp_min(0.0)
            if neg_bank[c] is not None:
                sims = (x[mc] @ neg_bank[c].T).clamp_min(0.0)
                if neg_agg == "max":
                    s_neg = sims.max(dim=-1).values
                else:
                    k = min(top_k_neg, sims.shape[-1])
                    s_neg = sims.topk(k, dim=-1).values.mean(dim=-1)
                dec[mc] = s_pos * torch.exp(-((s_neg - s_pos).clamp_min(0.0)) / sigma)
                mrg[mc] = s_pos - s_neg
            else:
                dec[mc] = s_pos
                mrg[mc] = s_pos

        decay_out[iid] = dec
        margin_out[iid] = mrg
        has_out[iid] = hp

    return decay_out, margin_out, has_out


def fit_and_score_proto_neg(
    train_ids: list[int],
    val_ids: list[int],
    records: dict[int, dict],
    gt_by_img: dict[int, list],
    source_key: str,
    feat_mode: str,
    num_classes: int,
    *,
    dino_w: float = 0.25,
    sigma: float = 0.8,
    max_neg_per_class: int = 256,
    neg_agg: str = "max",
    top_k_neg: int = 5,
    iou_thr: float = 0.5,
    feat_cache: dict[int, torch.Tensor] | None = None,
) -> tuple[dict[int, torch.Tensor], dict[int, torch.Tensor], dict[int, torch.Tensor]]:
    """Fit prototypes + hard-negative banks on ``train_ids`` and score ``val_ids``."""
    pos_proto, neg_bank = fit_proto_neg(
        train_ids,
        records,
        gt_by_img,
        source_key,
        feat_mode,
        num_classes,
        dino_w=dino_w,
        max_neg_per_class=max_neg_per_class,
        iou_thr=iou_thr,
        feat_cache=feat_cache,
    )
    return score_proto_neg(
        pos_proto,
        neg_bank,
        val_ids,
        records,
        source_key,
        feat_mode,
        dino_w=dino_w,
        sigma=sigma,
        neg_agg=neg_agg,
        top_k_neg=top_k_neg,
        feat_cache=feat_cache,
    )


def nested_oof_proto_neg(
    train_ids: list[int],
    val_ids: list[int],
    records: dict[int, dict],
    gt_by_img: dict[int, list],
    source_key: str,
    feat_mode: str,
    num_classes: int,
    *,
    inner_folds: int = 4,
    seed: int = 0,
    dino_w: float = 0.25,
    sigma: float = 0.8,
    max_neg_per_class: int = 256,
    neg_agg: str = "max",
    top_k_neg: int = 5,
    iou_thr: float = 0.5,
    feat_cache: dict[int, torch.Tensor] | None = None,
    fit_score_fn=None,
) -> tuple[dict[int, torch.Tensor], dict[int, torch.Tensor], dict[int, torch.Tensor]]:
    """Compute strictly leak-free prototype + hard-negative OOF scores for stacking meta-rerankers."""
    if set(train_ids) & set(val_ids):
        raise ValueError("train_ids and val_ids must be disjoint")

    fn = fit_score_fn or fit_and_score_proto_neg
    dec_all: dict[int, torch.Tensor] = {}
    mrg_all: dict[int, torch.Tensor] = {}
    has_all: dict[int, torch.Tensor] = {}

    k_in = min(inner_folds, len(train_ids))
    if k_in >= 2:
        rng = np.random.default_rng(seed)
        perm = rng.permutation(train_ids).tolist()
        folds = [perm[j::k_in] for j in range(k_in)]
        for j in range(k_in):
            in_va = folds[j]
            in_tr = [i for f_idx in range(k_in) if f_idx != j for i in folds[f_idx]]
            d_j, m_j, h_j = fn(
                in_tr,
                in_va,
                records,
                gt_by_img,
                source_key,
                feat_mode,
                num_classes,
                dino_w=dino_w,
                sigma=sigma,
                max_neg_per_class=max_neg_per_class,
                neg_agg=neg_agg,
                top_k_neg=top_k_neg,
                iou_thr=iou_thr,
                feat_cache=feat_cache,
            )
            dec_all.update(d_j)
            mrg_all.update(m_j)
            has_all.update(h_j)
    else:
        for iid in train_ids:
            n = len(records[iid][source_key]["boxes"])
            dec_all[iid] = torch.zeros((n,), dtype=torch.float32)
            mrg_all[iid] = torch.zeros((n,), dtype=torch.float32)
            has_all[iid] = torch.zeros((n,), dtype=torch.float32)

    if val_ids:
        d_va, m_va, h_va = fn(
            train_ids,
            val_ids,
            records,
            gt_by_img,
            source_key,
            feat_mode,
            num_classes,
            dino_w=dino_w,
            sigma=sigma,
            max_neg_per_class=max_neg_per_class,
            neg_agg=neg_agg,
            top_k_neg=top_k_neg,
            iou_thr=iou_thr,
            feat_cache=feat_cache,
        )
        dec_all.update(d_va)
        mrg_all.update(m_va)
        has_all.update(h_va)

    return dec_all, mrg_all, has_all


def combine_flame_with_proto_fallback(
    flame_margins: dict[int, torch.Tensor],
    has_svm: dict[int, torch.Tensor],
    proto_margins: dict[int, torch.Tensor],
) -> dict[int, torch.Tensor]:
    """Use FLAME margin where a class SVM was fitted (``has_svm > 0.5``), else fall back to proto margin."""
    return {
        iid: torch.where(has_svm[iid] > 0.5, flame_margins[iid], proto_margins[iid])
        for iid in flame_margins
    }
