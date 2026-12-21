"""Adapt first, label second: FLAME over class-agnostic proposals, scored for every class.

The zero-shot detection list fixes each OWLv2 box's class at the zero-shot argmax, so rescoring
that list can never recover an object zero-shot misnames. Here every proposal keeps the logits of
all classes. FLAME margins are added to them, and only then does a box get its label:

1. ``sample_support``: OWLv2torch's FLAME sampling per support image and class (IoU >= 0.7
   positives; hard and random negatives below IoU 0.3).
2. ``fit_bank`` / ``score_bank``: one RBF-SVM per class, evaluated on every proposal and every
   Falcon box. The DINO block weight is applied after standardization, which would cancel it.
3. ``open_record``: labels, per-class NMS and top-k from the adapted scores, returned in the
   ``{"owl", "falcon"}`` layout that ``build_union_pool`` and the meta features consume.

Falcon boxes keep their label: Falcon is asked for every class separately, so its label is an
answer to a query and not an argmax. SVMs are fitted on OWLv2 proposals only.
"""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F
from torchvision.ops import batched_nms

ALPHA_GRID = (0.0, 0.5, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0, 16.0)


class ProposalTable:
    """Rows of many records in one feature matrix: ``props`` rows first, then Falcon rows, per image.

    Features take about 10 MB per image and stay on ``device`` unless they would fill over half of
    its free memory; then they are kept on the CPU and moved per fit.
    """

    def __init__(self, records: dict[int, dict], ids: list[int], *, device: str = "cuda"):
        from OWLv2torch.torch_version.flame_dino import dino_block

        self.device = device
        self.ids = list(ids)
        self.span: dict[int, tuple[int, int, int]] = {}  # start, end of OWLv2 rows, end of Falcon rows
        self.meta: dict[int, dict] = {}
        feats, start = [], 0
        missing = [i for i in self.ids if "props" not in records[i] or "logits" not in records[i]["falcon"]]
        if missing:
            raise ValueError(f"records {missing[:3]} have no all-class proposals ('props'); re-extract them, "
                             "or use open_labels=False")
        store = device
        if str(device).startswith("cuda"):
            size = sum(2 * t.numel() for i in self.ids for part in ("props", "falcon")
                       for t in (records[i][part]["owl_embeds"], records[i][part]["dino_2x2"]))
            store = device if size < 0.5 * torch.cuda.mem_get_info(device)[0] else "cpu"
        for i in self.ids:
            p, f = records[i]["props"], records[i]["falcon"]
            owl = torch.cat([p["owl_embeds"], f["owl_embeds"]]).to(device).float()
            dino = torch.cat([p["dino_2x2"], f["dino_2x2"]]).to(device)
            self.owl_dim = owl.shape[1]
            feats.append(torch.cat([F.normalize(owl, dim=-1), dino_block("d2", dino)], dim=1).half().to(store))
            mid, end = start + len(p["boxes"]), start + len(owl)
            self.span[i] = (start, mid, end)
            self.meta[i] = {
                "boxes": torch.cat([p["boxes"], f["boxes"]]).float(),
                "logits": torch.cat([p["logits"], f["logits"]]).float(),
                "obj": torch.cat([p["obj"], f["obj"]]).float(),
            }
            start = end
        self.x = torch.cat(feats) if feats else torch.zeros((0, 1), device=device)

    def columns(self, mode: str) -> slice:
        if mode == "owl+dino":
            return slice(None)
        if mode == "dino":
            return slice(self.owl_dim, None)
        if mode == "owl":
            return slice(0, self.owl_dim)
        raise ValueError(f"Unknown feature mode: {mode!r}")


def sample_support(
    table: ProposalTable,
    gt_by_img: dict[int, list],
    num_classes: int,
    *,
    hard_negatives: int = 50,
    random_negatives: int = 50,
    seed: int = 0,
) -> dict[int, list[tuple[torch.Tensor, torch.Tensor]]]:
    """Per image and class: ``(global rows, 0/1 targets)``.

    Random negatives depend only on ``seed`` and the image id, so CV folds share one draw.
    """
    from OWLv2torch.torch_version.flame_sampling import sample_proposals

    out = {}
    for i in table.ids:
        s, mid, _ = table.span[i]
        n, m = mid - s, table.meta[i]
        gts = gt_by_img.get(i, [])
        boxes = torch.tensor([g[0] for g in gts], dtype=torch.float32).reshape(-1, 4)
        labels = torch.tensor([g[1] for g in gts], dtype=torch.long)
        rng = torch.Generator().manual_seed(seed * 1_000_003 + int(i))
        # The sampler only reads the features' width, and only in some OWLv2torch versions.
        states = sample_proposals(
            (m["boxes"][:n], m["logits"][:n], m["obj"][:n], m["boxes"][:n]), boxes, labels, num_classes, rng,
            hard_negatives=hard_negatives, random_negatives=random_negatives,
        )
        rows = []
        for st in states:
            neg = torch.cat([st["hard"], st["easy"]])
            idx = torch.cat([st["positive"], neg]) + s
            y = torch.zeros(len(idx), dtype=torch.int8)
            y[: len(st["positive"])] = 1
            rows.append((idx, y))
        out[i] = rows
    return out


def fit_bank(
    table: ProposalTable,
    samples: dict[int, list],
    ids: list[int],
    mode: str,
    num_classes: int,
    *,
    dino_w: float = 0.25,
    svm_c: float = 1.0,
    max_iter: int = 300,
    tol: float = 1e-3,
) -> list[dict | None]:
    """One standardized RBF-SVM per class, as ``Flame._fit_class_svm``; ``None`` without both targets."""
    from OWLv2torch.torch_version.flame_svm import fit_rbf

    cols = table.columns(mode)
    svms: list[dict | None] = []
    for c in range(num_classes):
        idx = torch.cat([samples[i][c][0] for i in ids]) if ids else torch.zeros(0, dtype=torch.long)
        y = torch.cat([samples[i][c][1] for i in ids]) if ids else torch.zeros(0, dtype=torch.int8)
        if len(y) < 2 or y.min() == y.max():
            svms.append(None)
            continue
        x = table.x[idx.to(table.x.device)][:, cols].to(table.device).float()
        mean, std = x.mean(0), x.std(0) + 1e-6
        if mode == "owl+dino":
            split, total = table.owl_dim, x.shape[1]
            std[:split] *= math.sqrt(split / ((1 - dino_w) * total))
            std[split:] *= math.sqrt((total - split) / (dino_w * total))
        z = (x - mean) / std
        var = float(z.double().var(correction=0))
        svm = fit_rbf(z, y.to(table.device), gamma=1.0 / (z.shape[1] * var) if var else 1.0, c=svm_c,
                      device=table.device, max_iter=max_iter, tol=tol)
        svms.append({"mean": mean.cpu(), "std": std.cpu(), **svm})
    return svms


@torch.no_grad()
def score_bank(
    table: ProposalTable, svms: list[dict | None], ids: list[int], mode: str, *, scorer=None, chunk: int = 8192
) -> dict[int, torch.Tensor]:
    """Margins ``[rows, C]`` of every row (OWLv2 and Falcon) of ``ids``; 0 for classes without an SVM."""
    from OWLv2torch.torch_version.flame_svm import RBFScorer

    if scorer is None:
        scorer = RBFScorer(svms, torch.device(table.device))
    cols = table.columns(mode)
    out = {}
    for i in ids:
        s, _, e = table.span[i]
        parts = [scorer(table.x[a : min(a + chunk, e)][:, cols].to(table.device).float()) for a in range(s, e, chunk)]
        out[i] = torch.cat(parts).cpu() if parts else torch.zeros((0, len(svms)))
    return out


def oof_margins(
    table: ProposalTable, samples: dict, ids: list[int], mode: str, num_classes: int,
    *, inner_folds: int = 4, seed: int = 0, **fit_kw,
) -> tuple[dict[int, torch.Tensor], dict[int, torch.Tensor]]:
    """Image-grouped out-of-fold ``(margins [rows, C], has_svm [C])`` of every support image."""
    k = min(inner_folds, len(ids))
    if k < 2:
        raise ValueError("out-of-fold margins need at least 2 support images")
    perm = np.random.default_rng(seed).permutation(ids).tolist()
    folds = [perm[j::k] for j in range(k)]
    margins, has = {}, {}
    for j in range(k):
        svms = fit_bank(table, samples, [i for f in range(k) if f != j for i in folds[f]], mode, num_classes, **fit_kw)
        margins.update(score_bank(table, svms, folds[j], mode))
        flag = has_svm(svms)
        has.update({i: flag for i in folds[j]})
    return margins, has


def has_svm(svms: list[dict | None]) -> torch.Tensor:
    return torch.tensor([float(s is not None) for s in svms])


def adapted_scores(logits, obj, margins, alpha: float, obj_power: float) -> torch.Tensor:
    """``sigmoid(logit + alpha * margin) * sigmoid(obj) ** obj_power`` for every row and class."""
    return (logits + alpha * margins).sigmoid() * obj.sigmoid().pow(obj_power)[:, None]


def select_rows(boxes, scores, *, top_k: int = 300, nms: float = 0.5, multi_label: bool = False):
    """``(rows, labels)`` kept by per-class NMS and a global cap, best first (``Flame.detect``'s rule)."""
    if len(boxes) == 0:
        return torch.zeros(0, dtype=torch.long), torch.zeros(0, dtype=torch.long)
    if multi_label:
        C = scores.shape[1]
        vals, flat = scores.reshape(-1).topk(min(max(top_k * 10, 1000), scores.numel()))
        rows, labels = flat // C, flat % C
    else:
        vals, labels = scores.max(1)
        rows = torch.arange(len(boxes))
    keep = batched_nms(boxes[rows], vals, labels, nms)[:top_k]
    return rows[keep], labels[keep]


def open_record(
    rec: dict,
    margins: torch.Tensor,
    *,
    alpha: float,
    obj_power: float = 0.5,
    multi_label: bool = False,
    top_k: int = 300,
    nms: float = 0.5,
    use_falcon: bool = True,
) -> dict:
    """Relabel ``rec``'s proposals by adapted score, in the layout ``build_union_pool`` reads.

    ``row`` indexes the image's margin matrix. ``scores`` / ``owl_zs`` stay the zero-shot score of
    the chosen class, so the meta features keep their meaning.
    """
    p, f = rec["props"], rec["falcon"]
    n = len(p["boxes"])
    scores = adapted_scores(p["logits"].float(), p["obj"].float(), margins[:n], alpha, obj_power)
    rows, labels = select_rows(p["boxes"].float(), scores, top_k=top_k, nms=nms, multi_label=multi_label)
    logits_c = p["logits"][rows, labels].float()
    obj = p["obj"][rows].float()
    owl = {
        "boxes": p["boxes"][rows], "labels": labels, "logits_c": logits_c, "obj": obj,
        "scores": logits_c.sigmoid() * obj.sigmoid(), "row": rows,
        "owl_embeds": p["owl_embeds"][rows], "dino_2x2": p["dino_2x2"][rows],
    }
    falcon = {**f, "row": torch.arange(len(f["boxes"])) + n}
    if not use_falcon:
        falcon = {k: v[:0] for k, v in falcon.items()}
    return {"size": rec["size"], "owl": owl, "falcon": falcon}


def pick(margins: torch.Tensor, pool: dict) -> torch.Tensor:
    """Margins of a pool's candidates for their own label."""
    return margins[pool["row"], pool["labels"]]


def select_alpha(
    records: dict[int, dict], margins: dict[int, torch.Tensor], gt_by_img: dict[int, list], num_classes: int,
    *, grid=ALPHA_GRID, obj_power: float = 0.5, multi_label: bool = False,
) -> tuple[float, dict[float, float]]:
    """Global alpha with the best out-of-fold OWLv2 mAP on the support images (ties: closest to 4)."""
    from .eval import fast_map

    maps = {}
    for a in grid:
        dets = {}
        for i, m in margins.items():
            p = records[i]["props"]
            s = adapted_scores(p["logits"].float(), p["obj"].float(), m[: len(p["boxes"])], a, obj_power)
            r, l = select_rows(p["boxes"].float(), s, top_k=100, multi_label=multi_label)
            dets[i] = (p["boxes"][r], s[r, l], l)
        maps[float(a)] = fast_map(dets, gt_by_img, num_classes)
    best = max(maps.values())
    return min((a for a, v in maps.items() if v >= best - 1e-6), key=lambda a: abs(a - 4.0)), maps
