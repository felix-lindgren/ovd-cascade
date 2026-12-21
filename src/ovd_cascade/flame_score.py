"""FLAME RBF-SVM scoring over OWLv2, DINOv2, or fused candidate pools (reusing OWLv2torch)."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from .boxes import label_candidates


def build_feature_block(rec_part: dict, mode: str, dino_w: float = 0.25) -> torch.Tensor:
    """Return L2-normalized feature matrix for ``mode`` in {'owl', 'dino', 'owl+dino'}."""
    if len(rec_part["boxes"]) == 0:
        return torch.zeros((0, 1), dtype=torch.float32)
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


def fit_flame_svms(
    train_ids: list[int],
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
    seed: int = 0,
    device: str = "cuda",
) -> list[dict | None]:
    """Fit per-class standardized RBF-SVMs on ``train_ids`` and return the ``svms`` list."""
    from OWLv2torch.torch_version.flame_svm import fit_rbf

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

    svms: list[dict | None] = [None] * num_classes
    gen = torch.Generator(device="cpu").manual_seed(seed)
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
            keep_n = max(1000, max_per_class - len(pos_i))
            perm = torch.randperm(len(neg_i), generator=gen)[:keep_n].to(device)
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
    return svms


def make_flame_scorer(svms: list[dict | None], *, device: str = "cuda"):
    """Build an ``RBFScorer`` holding every fitted class SVM on ``device``."""
    from OWLv2torch.torch_version.flame_svm import RBFScorer

    return RBFScorer(svms, device=torch.device(device))


def score_flame_svms(
    svms: list[dict | None],
    val_ids: list[int],
    records: dict[int, dict],
    source_key: str,
    feat_mode: str,
    *,
    dino_w: float = 0.25,
    device: str = "cuda",
    scorer=None,
) -> tuple[dict[int, torch.Tensor], dict[int, torch.Tensor]]:
    """Score ``val_ids`` with fitted ``svms``, returning ``(margins_by_img, has_svm_by_img)``.

    Pass a prebuilt ``scorer`` (:func:`make_flame_scorer`) to avoid re-uploading SVMs per call.
    """
    fitted_mask = torch.tensor([1.0 if s is not None else 0.0 for s in svms], dtype=torch.float32)
    if scorer is None:
        scorer = make_flame_scorer(svms, device=device)
    margins: dict[int, torch.Tensor] = {}
    has_svm: dict[int, torch.Tensor] = {}
    with torch.no_grad():
        for iid in val_ids:
            part = records[iid][source_key]
            if len(part["boxes"]) == 0:
                margins[iid] = torch.zeros((0,), dtype=torch.float32)
                has_svm[iid] = torch.zeros((0,), dtype=torch.float32)
                continue
            x = build_feature_block(part, feat_mode, dino_w=dino_w).to(device)
            all_m = scorer(x)
            lbls = part["labels"].to(device)
            margins[iid] = all_m[torch.arange(len(lbls), device=device), lbls].cpu()
            has_svm[iid] = fitted_mask[part["labels"]]
    return margins, has_svm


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
    seed: int = 0,
    device: str = "cuda",
    return_has_svm: bool = False,
) -> dict[int, torch.Tensor] | tuple[dict[int, torch.Tensor], dict[int, torch.Tensor]]:
    """Fit per-class standardized RBF-SVMs on ``train_ids`` and return class margins on ``val_ids``.

    When ``return_has_svm=True``, returns ``(margins_by_img, has_svm_by_img)`` where ``has_svm`` is
    ``1.0`` for candidates whose class had a fitted SVM and ``0.0`` when skipped (<2 pos or neg).
    """
    svms = fit_flame_svms(
        train_ids,
        records,
        gt_by_img,
        source_key,
        feat_mode,
        num_classes,
        dino_w=dino_w,
        svm_c=svm_c,
        max_per_class=max_per_class,
        max_iter=max_iter,
        tol=tol,
        seed=seed,
        device=device,
    )
    margins, has_svm = score_flame_svms(
        svms, val_ids, records, source_key, feat_mode, dino_w=dino_w, device=device
    )
    if return_has_svm:
        return margins, has_svm
    return margins


def nested_oof_flame(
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
    svm_c: float = 1.0,
    max_per_class: int = 3500,
    max_iter: int = 120,
    tol: float = 1e-2,
    device: str = "cuda",
    fit_score_fn=None,
) -> tuple[dict[int, torch.Tensor], dict[int, torch.Tensor]]:
    """Compute strictly leak-free FLAME margins and ``has_svm`` flags for stacking meta-rerankers.

    - For ``train_ids``: runs ``inner_folds``-fold image-grouped CV strictly inside ``train_ids``
      (never touching ``val_ids``).
    - For ``val_ids``: fits once on all of ``train_ids`` and scores ``val_ids``.
    """
    if set(train_ids) & set(val_ids):
        raise ValueError("train_ids and val_ids must be disjoint")

    fn = fit_score_fn or fit_and_score_flame
    margins: dict[int, torch.Tensor] = {}
    has_svm: dict[int, torch.Tensor] = {}

    k_in = min(inner_folds, len(train_ids))
    if k_in >= 2:
        rng = np.random.default_rng(seed)
        perm = rng.permutation(train_ids).tolist()
        folds = [perm[j::k_in] for j in range(k_in)]
        for j in range(k_in):
            in_va = folds[j]
            in_tr = [i for f_idx in range(k_in) if f_idx != j for i in folds[f_idx]]
            m_j, h_j = fn(
                in_tr,
                in_va,
                records,
                gt_by_img,
                source_key,
                feat_mode,
                num_classes,
                dino_w=dino_w,
                svm_c=svm_c,
                max_per_class=max_per_class,
                max_iter=max_iter,
                tol=tol,
                seed=seed + j + 1,
                device=device,
                return_has_svm=True,
            )
            margins.update(m_j)
            has_svm.update(h_j)
    else:
        for iid in train_ids:
            n = len(records[iid][source_key]["boxes"])
            margins[iid] = torch.zeros((n,), dtype=torch.float32)
            has_svm[iid] = torch.zeros((n,), dtype=torch.float32)

    if val_ids:
        m_va, h_va = fn(
            train_ids,
            val_ids,
            records,
            gt_by_img,
            source_key,
            feat_mode,
            num_classes,
            dino_w=dino_w,
            svm_c=svm_c,
            max_per_class=max_per_class,
            max_iter=max_iter,
            tol=tol,
            seed=seed,
            device=device,
            return_has_svm=True,
        )
        margins.update(m_va)
        has_svm.update(h_va)

    return margins, has_svm
