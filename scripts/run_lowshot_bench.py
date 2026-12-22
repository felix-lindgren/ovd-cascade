"""Low-shot curves of the open-label cascade, and a meta-reranker carried over from other datasets.

Every seed splits a dataset's images in half: the second half is always the held-out set, and the
supports of 5, 10, 20 and 40 images are nested in the first half, so shot counts are paired.

    # GPU, per dataset: adapted candidate pools of every (seed, shots) cell
    python scripts/run_lowshot_bench.py pools --cache CACHE.pt --pools POOLS.pt
    # CPU: all methods on all datasets
    python scripts/run_lowshot_bench.py eval --pools dior200=A.pt flir200=B.pt coco100=C.pt --out results.json

    # CPU: the rows shipped in src/ovd_cascade/data/meta_prior.npz
    python scripts/run_lowshot_bench.py prior --pools dior200=A.pt flir200=B.pt coco100=C.pt --out meta_prior.npz

The meta-reranker's inputs do not depend on the classes, so ``transfer`` trains it on the held-out
pools of the *other* datasets at the same seed and shot count and applies it unchanged; ``own``
trains on the target's support, with out-of-fold margins; ``both`` gives each dataset equal weight;
``shipped`` is ``both`` with the package's sampled rows, which is what ``Cascade`` does by default.
``F1`` uses the best threshold on the held-out images (an upper bound), ``F1cal`` the threshold
picked on the support images, which is what an annotation run would have.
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
from run_open_bench import load

from ovd_cascade.boxes import build_union_pool, label_candidates
from ovd_cascade.eval import _accumulated_map, coco_ap_eval
from ovd_cascade.meta import build_meta_full_features, fit_meta, load_meta_prior, predict_meta
from ovd_cascade.open_label import (
    ProposalTable, fit_bank, has_svm, oof_margins, open_record, pick, sample_support, score_bank, select_alpha,
)

SHOTS = (5, 10, 20, 40)
MODES = {"od": "owl+dino", "d": "dino"}


def split(image_ids, seed):
    perm = np.random.default_rng(1000 + seed).permutation(image_ids).tolist()
    half = len(perm) // 2
    return perm[:half], perm[half:]


def compute_pools(args):
    p, gt = load(args.cache)
    recs, C, t0 = p["records"], len(p["class_names"]), time.time()
    table = ProposalTable(recs, p["image_ids"], device=args.device)
    samples = sample_support(table, gt, C)
    cells = {}
    for seed in range(args.seeds):
        first, held = split(p["image_ids"], seed)
        for n in SHOTS:
            sup = first[:n]
            m, h = {}, {}
            for key, mode in MODES.items():
                m[key], h[key] = oof_margins(table, samples, sup, mode, C, seed=seed)
                svms = fit_bank(table, samples, sup, mode, C)
                m[key].update(score_bank(table, svms, held, mode))
                h[key].update({i: has_svm(svms) for i in held})
            alpha, _ = select_alpha(recs, {i: m["od"][i] for i in sup}, gt, C)
            images = {}
            for i in sup + held:
                images[i] = {}
                for name, a in (("adapted", alpha), ("zeroshot", 0.0)):
                    r = open_record(recs[i], m["od"][i], alpha=a)
                    u = build_union_pool(r)
                    lab = u["labels"]
                    out = {"boxes": u["boxes"].float(), "labels": lab,
                           "score": ((u["logits_c"] + a * pick(m["od"][i], u)).sigmoid() * u["obj"].sigmoid().sqrt()).float()}
                    if name == "adapted":
                        out["X"] = build_meta_full_features(
                            {"size": r["size"], "union": u}, pick(m["od"][i], u), pick(m["d"][i], u),
                            has_svm_od=h["od"][i][lab], has_svm_dino=h["d"][i][lab])
                        out["y"] = label_candidates(out["boxes"], lab, gt[i]).numpy()
                    images[i][name] = out
            cells[seed, n] = {"support": sup, "held": held, "alpha": alpha, "images": images,
                              "classes_with_svm": int(has_svm(svms).sum())}
            print(f"seed {seed} shots {n}: alpha {alpha}, {cells[seed, n]['classes_with_svm']}/{C} SVMs, {time.time() - t0:.0f}s", flush=True)
    torch.save({"cells": cells, "gt": dict(gt), "num_classes": C}, args.pools)


def write_prior(args, per_cell=500):
    """``per_cell`` correct and wrong held-out candidates per dataset and shot count, over all seeds."""
    out = {}
    for name, path in (x.split("=", 1) for x in args.pools_by_name):
        cells, X, y = torch.load(path, weights_only=False)["cells"], [], []
        for n in SHOTS:
            img = [c["images"][i]["adapted"] for (_, k), c in cells.items() if k == n for i in c["held"]]
            x, t, rng = np.concatenate([a["X"] for a in img]), np.concatenate([a["y"] for a in img]), np.random.default_rng(n)
            rows = np.concatenate([rng.choice(np.flatnonzero((t > 0) == v), per_cell, replace=False) for v in (True, False)])
            X.append(x[rows])
            y.append(t[rows])
        out[f"{name}_X"], out[f"{name}_y"] = np.concatenate(X).astype(np.float32), np.concatenate(y).astype(np.uint8)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, **out)
    print({k: v.shape for k, v in out.items()}, f"{args.out.stat().st_size / 1024:.0f} KiB")


def fit(parts, kind, seed):
    """``fit_meta`` on the last ``(X, y)`` part, with the others as its prior; ``None`` without both classes."""
    if len(np.unique(np.concatenate([y for _, y in parts]))) < 2:
        return None
    if len(parts) == 1:
        return fit_meta(*parts[0], model_type=kind, seed=seed)
    return fit_meta(*parts[-1], model_type=kind, seed=seed, prior=parts[:-1])


def matches(ev):
    """``(scores, true positive at IoU 0.5)`` of all detections, best first."""
    s, t = [], []
    for e in ev.evalImgs:
        if e is not None and len(e["dtScores"]):
            s.append(np.asarray(e["dtScores"]))
            t.append(np.asarray(e["dtMatches"])[0] > 0)
    if not s:
        return np.zeros(0), np.zeros(0, bool)
    s, t = np.concatenate(s), np.concatenate(t)
    order = np.argsort(-s, kind="stable")
    return s[order], t[order]


def best_f1(s, tp, n_gt):
    if not len(s):
        return 0.0, np.inf
    f1 = 2 * np.cumsum(tp) / (np.arange(1, len(tp) + 1) + n_gt)
    k = int(np.argmax(f1))
    # Halfway to the next score, so the cut does not sit exactly on a support box.
    return float(f1[k]), float((s[k] + s[k + 1]) / 2 if k + 1 < len(s) else s[k])


def measure(held, support, gt, C):
    """``held`` / ``support``: ``{image: (boxes, scores, labels)}``; the support only sets the threshold."""
    def run(dets):
        top = {}
        for i, (b, s, l) in dets.items():
            k = s.argsort(descending=True)[:100]
            top[i] = (b[k], s[k], l[k])
        ev = coco_ap_eval(top, gt, C)
        return ev, matches(ev), sum(len(gt.get(i, [])) for i in dets)

    ev, (s, tp), n = run(held)
    _, (ss, st), sn = run(support)
    cut = best_f1(ss, st, sn)[1]
    keep = s >= cut
    P, R = tp[keep].sum() / max(keep.sum(), 1), tp[keep].sum() / max(n, 1)
    return {"mAP": _accumulated_map(ev), "F1": best_f1(s, tp, n)[0], "F1cal": float(2 * P * R / max(P + R, 1e-9)),
            "Pcal": float(P), "Rcal": float(R)}


_DATA: dict = {}


def _init(paths):
    torch.set_num_threads(1)
    for name, path in paths.items():
        _DATA[name] = torch.load(path, weights_only=False)


def _cell(job):
    target, seed, n = job
    d = _DATA[target]
    cell, gt, C = d["cells"][seed, n], d["gt"], d["num_classes"]
    img, sup, held = cell["images"], cell["support"], cell["held"]
    out = {}
    for name, key in (("zero-shot", "zeroshot"), ("FLAME", "adapted")):
        dets = lambda ids: {i: (img[i][key]["boxes"], img[i][key]["score"], img[i][key]["labels"]) for i in ids}  # noqa: B023,E731
        out[name] = measure(dets(held), dets(sup), gt, C)

    rows = lambda im, ids: (np.concatenate([im[i]["adapted"]["X"] for i in ids]), np.concatenate([im[i]["adapted"]["y"] for i in ids]))  # noqa: E731
    sources = []
    for other in _DATA:
        if other != target:
            c = _DATA[other]["cells"][seed, n]
            sources.append(rows(c["images"], c["held"]))
    predict = lambda meta, ids: {i: (img[i]["adapted"]["boxes"], predict_meta(meta, img[i]["adapted"]["X"]), img[i]["adapted"]["labels"]) for i in ids}  # noqa: E731
    shipped = load_meta_prior([x for x in _DATA if x != target])
    k = min(4, len(sup))
    for kind in ("logreg", "gbdt"):
        for name, base, own in (("own", [], True), ("transfer", sources, False), ("both", sources, True),
                                ("shipped", shipped, True)):
            meta = fit(base + ([rows(img, sup)] if own else []), kind, seed)
            if meta is None:
                continue
            if own:  # cross-fit, so the threshold is not read off training scores
                cal = {}
                for j in range(k):
                    sub = fit(base + [rows(img, [i for q, i in enumerate(sup) if q % k != j])], kind, seed)
                    if sub is not None:
                        cal.update(predict(sub, sup[j::k]))
            else:
                cal = predict(meta, sup)
            out[f"{kind} {name}"] = measure(predict(meta, held), cal, gt, C)
    return job, out


def run_eval(args):
    t0, paths = time.time(), dict(x.split("=", 1) for x in args.pools_by_name)
    seeds = range(args.seeds)
    jobs = [(t, s, n) for t in paths for n in SHOTS for s in seeds]
    res = defaultdict(dict)
    with ProcessPoolExecutor(args.workers, initializer=_init, initargs=(paths,)) as ex:
        for (t, s, n), out in ex.map(_cell, jobs):
            for m, r in out.items():
                res[t, n, m][s] = r
    table = []
    for t in paths:
        for metric in ("mAP", "F1", "F1cal"):
            print(f"\n{t} {metric}: mean over seeds (paired difference to FLAME +/- its standard error)")
            print(f"{'':<18}" + "".join(f"{n:>24}" for n in SHOTS))
            for m in dict.fromkeys(k[2] for k in res if k[0] == t):
                line = f"{m:<18}"
                for n in SHOTS:
                    v, ref = res[t, n, m], res[t, n, "FLAME"]
                    diff = np.array([v[s][metric] - ref[s][metric] for s in v])
                    line += f"{np.mean([v[s][metric] for s in v]):.3f} ({diff.mean():+.3f}+/-{diff.std(ddof=1) / len(diff) ** 0.5:.3f})".rjust(24)
                print(line)
    for (t, n, m), v in res.items():
        table.append({"dataset": t, "shots": n, "method": m, "seeds": v})
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(table, indent=1))
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["pools", "prior", "eval"])
    ap.add_argument("--cache", type=Path)
    ap.add_argument("--pools", dest="pools_by_name", nargs="+", required=True, help="pools: one path; eval: name=path ...")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    if a.stage == "pools":
        a.pools = Path(a.pools_by_name[0])
        compute_pools(a)
    elif a.stage == "prior":
        write_prior(a)
    else:
        run_eval(a)
