"""FLAME RBF-SVM scoring over OWLv2, DINOv2, or fused candidate pools (reusing OWLv2torch)."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from .boxes import label_candidates
from .features import _ensure_owlv2_path


def build_feature_block(rec_part: dict, mode: str, dino_w: float = 0.25) -> torch.Tensor:
    """Return L2-normalized feature matrix for ``mode`` in {'owl', 'dino', 'owl+dino'}."""
    if len(rec_part["boxes"]) == 0:
        return torch.zeros((0, 1), dtype=torch.float32)
    _ensure_owlv2_path()
    from OWLv2torch.torch_version.flame_dino import dino_block

    owl_e = F.normalize(rec_part["owl_embeds"].float(), dim=-1)
    if mode == "owl":
        return owl_e
    dino_e = dino_block("d2", rec_part["dino_2x2"])
    if mode == "dino":
        return dino_e
    if mode == "owl+dino":
        return torch.cat([owl_e * ((1.0 - dino_w) ** 0.5), dino_e * (dino_w ** 0.5)], dim=-1)
    raise ValueError(f"Unknown feature mode: {mode!r}")


def fit_and_score_flame(
    train_ids: list[int],
    val_ids: list[int],
    records: dict[int, dict],
    gt_by_img: dict[int, list],
    source_key: str,
    feat_mode: str,
    num_classes: int,
    *,
    dino_w: float = 0.25,
    svm_c: float = 1.0,
    max_per_class: int = 3500,
    max_iter: int = 120,
    tol: float = 1e-2,
    device: str = "cuda",
) -> dict[int, torch.Tensor]:
    """Fit per-class standardized RBF-SVMs on ``train_ids`` and return class margins on ``val_ids``."""
    _ensure_owlv2_path()
    from OWLv2torch.torch_version.flame_svm import RBFScorer, fit_rbf

    per_cls_x: list[list[torch.Tensor]] = [[] for _ in range(num_classes)]
    per_cls_y: list[list[torch.Tensor]] = [[] for _ in range(num_classes)]
    for iid in train_ids:
        part = records[iid][source_key]
        if len(part["boxes"]) == 0:
            continue
        x = build_feature_block(part, feat_mode, dino_w=dino_w)
        y = label_candidates(part["boxes"], part["labels"], gt_by_img[iid], iou_thr=0.5)
        for c in part["labels"].unique().tolist():
            m = part["labels"] == c
            per_cls_x[c].append(x[m])
            per_cls_y[c].append(y[m])

    svms = [None] * num_classes
    for c in range(num_classes):
        if not per_cls_x[c]:
            continue
        xc = torch.cat(per_cls_x[c], dim=0).to(device)
        yc = torch.cat(per_cls_y[c], dim=0).to(device)
        if int((yc > 0.5).sum()) < 2 or int((yc <= 0.5).sum()) < 2:
            continue
        if len(yc) > max_per_class:
            pos_i = (yc > 0.5).nonzero()[:, 0]
            neg_i = (yc <= 0.5).nonzero()[:, 0]
            perm = torch.randperm(len(neg_i), device=device)[: max(1000, max_per_class - len(pos_i))]
            keep = torch.cat([pos_i, neg_i[perm]])
            xc, yc = xc[keep], yc[keep]
        mean = xc.mean(dim=0)
        std = xc.std(dim=0, unbiased=False).clamp_min(1e-6)
        xn = (xc - mean) / std
        gamma = 1.0 / max(xn.shape[1], 1)
        svm = fit_rbf(xn, yc, gamma=gamma, c=svm_c, device=device, max_iter=max_iter, tol=tol)
        svm["mean"] = mean.cpu()
        svm["std"] = std.cpu()
        svms[c] = svm

    scorer = RBFScorer(svms, device=torch.device(device))
    out: dict[int, torch.Tensor] = {}
    with torch.no_grad():
        for iid in val_ids:
            part = records[iid][source_key]
            if len(part["boxes"]) == 0:
                out[iid] = torch.zeros((0,), dtype=torch.float32)
                continue
            x = build_feature_block(part, feat_mode, dino_w=dino_w).to(device)
            all_m = scorer(x)
            lbls = part["labels"].to(device)
            out[iid] = all_m[torch.arange(len(lbls), device=device), lbls].cpu()
    return out
