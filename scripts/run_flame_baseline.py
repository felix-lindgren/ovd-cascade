"""OWLv2torch's own ``Flame`` on the folds of ``run_open_bench.py``: the baseline the cascade must beat.

Runs from images (full token grid, library sampling, box refinement), one outer fold per call so
folds can be spread over GPUs, then ``--merge`` scores them together:

    python scripts/run_flame_baseline.py --cache C.pt --image-root DIR --dets D --fold 0   # ... 4
    python scripts/run_flame_baseline.py --cache C.pt --dets D --merge --open-dets O.pt --out results.json

``--open-dets`` (from ``run_open_bench.py eval --save-dets``) adds paired image bootstraps of the
cascade against the baseline.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
from run_open_bench import load, outer_folds, recall50  # noqa: E402

from ovd_cascade.eval import coco_ap_eval, evaluate_coco, make_dets, paired_bootstrap  # noqa: E402

# name -> (alpha "auto" or fixed, objectness power, multi-label)
SETTINGS = {
    "a8, single": (8.0, 1.0, False),
    "auto, single": ("auto", 0.5, False),
    "auto, multi": ("auto", 0.5, True),
}
BASELINE = "Library FLAME (auto, multi)"
AGAINST = ["FLAME [OWL, multi]", "Meta-logreg +FLAME [OWL, multi]", "Meta-logreg +FLAME [OWL+Falcon, single]",
           "Meta-logreg +FLAME [OWL+Falcon, multi]", "Meta-gbdt +FLAME [OWL+Falcon, multi]"]


def run_fold(args):
    from OWLv2torch.torch_version.flame import Flame, select_detections
    from OWLv2torch.torch_version.flame_dino import DinoRegions
    from OWLv2torch.torch_version.owlv2 import OwlV2

    p, gt = load(args.cache)
    files = {int(im["id"]): args.image_root / im["file_name"] for im in p["coco_gt"]["images"]}
    tr, va = outer_folds(p["image_ids"], args.folds)[args.fold]
    model = OwlV2(args.owl_size).eval().to(args.device)
    dino = DinoRegions("dinov2_vitl14", 560, args.device, backend="torch", roi_backend="torchvision")
    flame = Flame(model, p["class_names"], alpha="auto", objectness_power=0.5, dino=dino, batch_size=1)
    t0 = time.time()
    for i in tr:
        g = gt[i]
        flame.add_example(files[i], [x[0] for x in g], [x[1] for x in g])
    print(f"support {time.time() - t0:.0f}s", flush=True)
    flame.fit()
    alphas = {False: flame.alpha}
    flame.multi_label = True
    flame.tune_alpha()
    alphas[True] = flame.alpha
    print(f"fit {time.time() - t0:.0f}s, alpha {alphas}", flush=True)
    out = {}
    with torch.inference_mode():
        for i in va:
            emb, vis, logits, obj, boxes = next(flame.proposal_features([Image.open(files[i]).convert("RGB")]))
            margins, refined = flame.margins(emb), flame.refine_boxes(vis, boxes)
            for name, (alpha, power, ml) in SETTINGS.items():
                a = alphas[ml] if alpha == "auto" else alpha
                s = (logits + a * margins).sigmoid() * obj.sigmoid().pow(power)[:, None]
                for suffix, b in (("", boxes), (", box head", refined)):
                    d = select_detections(b, s, 0.0, 300, 0.5, multi_label=ml)
                    out.setdefault(f"Library FLAME ({name}{suffix})", {})[i] = tuple(t.cpu() for t in d)
    torch.save({"dets": out, "alphas": alphas}, f"{args.dets}.fold{args.fold}.pt")
    print(f"fold {args.fold} done {time.time() - t0:.0f}s", flush=True)


def merge(args):
    p, gt = load(args.cache)
    dets, alphas = {}, []
    for k in range(args.folds):
        f = torch.load(f"{args.dets}.fold{k}.pt", weights_only=False)
        alphas.append(f["alphas"])
        for n, d in f["dets"].items():
            dets.setdefault(n, {}).update(d)
    torch.save(dets, f"{args.dets}.pt")
    res = []
    for n, d in dets.items():
        r = {**evaluate_coco(p["coco_gt"], make_dets(d), gt, n), "recall50": recall50(d, gt)}
        res.append(r)
        print(f"{n:<44} " + " ".join(f"{r[c]:7.4f}" for c in ("mAP", "mAP50", "mAP75", "F1", "P", "R", "recall50")))
    print("alphas", alphas)
    boots = []
    if args.open_dets:
        C, cascade = len(p["class_names"]), torch.load(args.open_dets, weights_only=False)
        base = coco_ap_eval(dets[BASELINE], gt, C)
        for n in AGAINST:
            b = {"name": f"{n} vs {BASELINE}", **paired_bootstrap(base, coco_ap_eval(cascade[n], gt, C), draws=200)}
            boots.append(b)
            print(f"{n:<44} {b['diff']:+.4f} +/- {b['se']:.4f}  [{b['lo']:+.4f}, {b['hi']:+.4f}]")
    if args.out:
        args.out.write_text(json.dumps({"alphas": [{str(k): v for k, v in a.items()} for a in alphas], "results": res,
                                        "bootstrap": boots}, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache", type=Path, required=True)
    ap.add_argument("--image-root", type=Path)
    ap.add_argument("--dets", required=True, help="Output prefix for per-fold detections")
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--merge", action="store_true")
    ap.add_argument("--open-dets", type=Path)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--owl-size", default="large")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    merge(a) if a.merge else run_fold(a)
