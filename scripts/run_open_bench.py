"""Benchmark the open-label cascade (adapt first, label second) with image-grouped CV.

Uses the feature caches of ``run_cascade_bench.py`` (records with ``props``). Two stages:

    # GPU: per outer fold, out-of-fold FLAME margins on the support and full-fit margins on the rest
    python scripts/run_open_bench.py margins --cache CACHE.pt --margins MARGINS.pt
    # CPU: every method x pool, then paired image bootstraps
    python scripts/run_open_bench.py eval --cache CACHE.pt --margins MARGINS.pt --out results.json

Nothing is chosen on held-out images: alpha comes from the support's out-of-fold mAP, and the
meta-reranker is trained on support pools built from out-of-fold margins.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
import torch

from ovd_cascade.boxes import build_union_pool, label_candidates, xywh_to_xyxy
from ovd_cascade.eval import coco_ap_eval, evaluate_coco, make_dets, paired_bootstrap
from ovd_cascade.meta import build_meta_flame_proto_features, build_meta_full_features, fit_meta, predict_meta
from ovd_cascade.open_label import (
    ProposalTable, adapted_scores, fit_bank, has_svm, oof_margins, open_record, pick, sample_support, score_bank,
    select_alpha, select_rows,
)
from ovd_cascade.proto_score import nested_oof_proto_neg

MODES = {"od": "owl+dino", "d": "dino"}


def load(cache: Path):
    p = torch.load(cache, weights_only=False, mmap=True)
    gt = defaultdict(list)
    for a in p["coco_gt"]["annotations"]:
        gt[int(a["image_id"])].append((xywh_to_xyxy(a["bbox"]), int(a["category_id"])))
    return p, gt


def outer_folds(image_ids, n_folds):
    perm = np.random.default_rng(0).permutation(image_ids).tolist()  # the folds of run_cascade_bench.py
    folds = [perm[k::n_folds] for k in range(n_folds)]
    return [([i for j in range(n_folds) if j != k for i in folds[j]], folds[k]) for k in range(n_folds)]


def compute_margins(args):
    p, gt = load(args.cache)
    C = len(p["class_names"])
    t0 = time.time()
    table = ProposalTable(p["records"], p["image_ids"], device=args.device)
    samples = sample_support(table, gt, C)
    out = []
    for k, (tr, va) in enumerate(outer_folds(p["image_ids"], args.folds)):
        fold = {"train": tr, "val": va, "margins": {}, "has": {}}
        for key, mode in MODES.items():
            m, h = oof_margins(table, samples, tr, mode, C, inner_folds=args.inner_folds, seed=k * 100)
            svms = fit_bank(table, samples, tr, mode, C)
            m.update(score_bank(table, svms, va, mode))
            h.update({i: has_svm(svms) for i in va})
            fold["margins"][key], fold["has"][key] = m, h
        out.append(fold)
        print(f"fold {k}: {time.time() - t0:.1f}s", flush=True)
    torch.save(out, args.margins)


_STATE: dict = {}


def _init(cache, margins):
    torch.set_num_threads(1)
    _STATE["p"], _STATE["gt"] = load(cache)
    _STATE["folds"] = torch.load(margins, weights_only=False, mmap=True)


def _alpha_job(job):
    k, ml = job
    p, f = _STATE["p"], _STATE["folds"][k]
    m = {i: f["margins"]["od"][i] for i in f["train"]}
    a, maps = select_alpha(p["records"], m, _STATE["gt"], len(p["class_names"]), multi_label=ml)
    return job, a, maps


def _fold_job(job):
    """All methods of one (fold, multi_label, falcon) cell: ``{method: {image: dets}}`` on held-out images."""
    k, ml, falcon, alpha, use_proto = job
    p, gt, f = _STATE["p"], _STATE["gt"], _STATE["folds"][k]
    recs, C = p["records"], len(p["class_names"])
    tr, va, m, h = f["train"], f["val"], f["margins"], f["has"]
    pools = {}
    for i in tr + va:
        r = open_record(recs[i], m["od"][i], alpha=alpha, multi_label=ml, use_falcon=falcon)
        pools[i] = {"size": r["size"], "union": build_union_pool(r)}
    U = lambda i: pools[i]["union"]  # noqa: E731
    out = {"FLAME": {}}
    for i in va:
        u = U(i)
        s = (u["logits_c"] + alpha * pick(m["od"][i], u)).sigmoid() * u["obj"].sigmoid().sqrt()
        out["FLAME"][i] = (u["boxes"], s, u["labels"])
    proto = {}
    for key, mode in MODES.items() if use_proto else ():
        proto[key] = nested_oof_proto_neg(tr, va, pools, gt, "union", mode, C, inner_folds=4, seed=k * 100)

    def flame_x(i):
        u = U(i)
        return build_meta_full_features(pools[i], pick(m["od"][i], u), pick(m["d"][i], u),
                                        has_svm_od=h["od"][i][u["labels"]], has_svm_dino=h["d"][i][u["labels"]])

    def proto_x(i):
        u = U(i)
        (pd, pm, ph), (dd, dm, _) = proto["od"], proto["d"]
        return build_meta_flame_proto_features(pools[i], pick(m["od"][i], u), pick(m["d"][i], u), pd[i], pm[i], dd[i],
                                               dm[i], has_svm_od=h["od"][i][u["labels"]],
                                               has_svm_dino=h["d"][i][u["labels"]], has_proto=ph[i])

    y = np.concatenate([label_candidates(U(i)["boxes"].float(), U(i)["labels"], gt[i]).numpy() for i in tr])
    for name, fn in (("+FLAME", flame_x), ("+FLAME+Proto", proto_x))[: 1 + use_proto]:
        X = np.concatenate([fn(i) for i in tr])
        for kind in ("logreg", "gbdt"):
            meta = fit_meta(X, y, model_type=kind, seed=k * 100)
            out[f"Meta-{kind} {name}"] = {i: (U(i)["boxes"], predict_meta(meta, fn(i)), U(i)["labels"]) for i in va}
    pos = sum(int((label_candidates(U(i)["boxes"].float(), U(i)["labels"], gt[i]) > 0).sum()) for i in va)
    return job, out, {"candidates": sum(len(U(i)["boxes"]) for i in va), "positives": pos}


def _ladder_job(job):
    """FLAME on OWLv2 proposals only, alpha 8, objectness power 1: labels frozen at zero-shot vs open."""
    k, frozen = job
    p, f = _STATE["p"], _STATE["folds"][k]
    out = {}
    for i in f["val"]:
        r = p["records"][i]["props"]
        L, o, b = r["logits"].float(), r["obj"].float(), r["boxes"].float()
        s = adapted_scores(L, o, f["margins"]["od"][i][: len(b)], 8.0, 1.0)
        if frozen:
            s = torch.where(torch.nn.functional.one_hot(L.argmax(1), L.shape[1]).bool(), s, torch.zeros_like(s))
        rows, lab = select_rows(b, s)
        out[i] = (b[rows], s[rows, lab], lab)
    return job, out


def recall50(dets, gt):
    from torchvision.ops import box_iou

    hit = n = 0
    for i, (b, _, l) in dets.items():
        if not gt[i]:
            continue
        g, c = torch.tensor([x[0] for x in gt[i]]), torch.tensor([x[1] for x in gt[i]])
        n += len(g)
        if len(b):
            hit += int(((box_iou(g, b.float()) * (c[:, None] == l[None])).max(1).values >= 0.5).sum())
    return hit / max(n, 1)


def _score_job(item):
    name, dets = item
    p, gt = _STATE["p"], _STATE["gt"]
    r = evaluate_coco(p["coco_gt"], make_dets(dets), gt, name)
    r["recall50"] = recall50(dets, gt)
    return r


def _boot_job(item):
    name, a, b = item
    gt, C = _STATE["gt"], len(_STATE["p"]["class_names"])
    return {"name": name, **paired_bootstrap(coco_ap_eval(a, gt, C), coco_ap_eval(b, gt, C), draws=200)}


def run_eval(args):
    t0 = time.time()
    K = range(args.folds)
    with ProcessPoolExecutor(args.workers, initializer=_init, initargs=(args.cache, args.margins)) as ex:
        alphas = {job: a for job, a, _ in ex.map(_alpha_job, [(k, ml) for k in K for ml in (False, True)])}
        print("alpha per fold:", {("multi" if ml else "single"): [alphas[k, ml] for k in K] for ml in (False, True)}, flush=True)
        ladder = [ex.submit(_ladder_job, (k, fr)) for k in K for fr in (True, False)]
        cells = [ex.submit(_fold_job, (k, ml, fa, alphas[k, ml], args.proto)) for ml in (False, True) for fa in (False, True) for k in K]
        dets: dict[str, dict] = defaultdict(dict)
        for fut in ladder:
            (k, fr), d = fut.result()
            dets[f"FLAME OWL a8, {'zero-shot labels' if fr else 'open labels'}"].update(d)
        pool_stats: dict[str, dict] = defaultdict(lambda: defaultdict(int))
        for fut in cells:
            (k, ml, fa, *_), d, st = fut.result()
            tag = f"{'OWL+Falcon' if fa else 'OWL'}, {'multi' if ml else 'single'}"
            for name, v in d.items():
                dets[f"{name} [{tag}]"].update(v)
            for a, b in st.items():
                pool_stats[tag][a] += b
        print(f"scored in {time.time() - t0:.0f}s", flush=True)
        if args.save_dets:
            torch.save(dict(dets), args.save_dets)
        results = list(ex.map(_score_job, dets.items()))
        pairs = [("open vs zero-shot labels (FLAME a8)", "FLAME OWL a8, zero-shot labels", "FLAME OWL a8, open labels")]
        for ml in ("single", "multi"):
            for m in ("FLAME", "Meta-logreg +FLAME", "Meta-gbdt +FLAME"):
                pairs.append((f"adding Falcon: {m} ({ml})", f"{m} [OWL, {ml}]", f"{m} [OWL+Falcon, {ml}]"))
        boots = list(ex.map(_boot_job, [(n, dets[a], dets[b]) for n, a, b in pairs]))
    print(f"{'Method':<44} {'mAP':>7} {'mAP50':>7} {'mAP75':>7} {'F1':>7} {'P':>7} {'R':>7} {'R@.5':>7}")
    for r in results:
        print(f"{r['name']:<44} " + " ".join(f"{r[c]:7.4f}" for c in ("mAP", "mAP50", "mAP75", "F1", "P", "R", "recall50")))
    for b in boots:
        print(f"{b['name']:<44} {b['diff']:+.4f} +/- {b['se']:.4f}  [{b['lo']:+.4f}, {b['hi']:+.4f}]")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"alphas": {f"{k}|{'multi' if ml else 'single'}": a for (k, ml), a in alphas.items()},
                                    "pools": pool_stats, "results": results, "bootstrap": boots}, indent=2))
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["margins", "eval"])
    ap.add_argument("--cache", type=Path, required=True)
    ap.add_argument("--margins", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--save-dets", type=Path, default=None)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--inner-folds", type=int, default=4)
    ap.add_argument("--proto", action="store_true", help="Also run the prototype features (slow, ~1 GB per worker)")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    compute_margins(a) if a.stage == "margins" else run_eval(a)
