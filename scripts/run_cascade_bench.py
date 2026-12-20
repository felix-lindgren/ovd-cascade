"""Run the ovd-cascade benchmark (0-shot rescoring/WBF, 5-fold CV FLAME, and meta-rerankers).

Supports any COCO-format dataset (plus optional subset manifest) and a Falcon detections JSON
(either a bare list of COCO detections like ``falcon-bench/*.dets.json`` or the dict written by
``scripts/run_falcon_dets.py``).

Run with owlv2-torch/.venv:
    TRITON_CACHE_DIR=/tmp/triton_cache HF_HUB_OFFLINE=1 PYTHONPATH=src \
        ../owlv2-torch/.venv/bin/python scripts/run_cascade_bench.py \
        --cache runs/coco100_features.pt \
        --out runs/coco100_results.json \
        --eval-only
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torchvision.ops import box_iou

from ovd_cascade.boxes import build_union_pool, semantic_ios_suppress, wbf_per_class, xywh_to_xyxy
from ovd_cascade.eval import evaluate_coco, make_dets
from ovd_cascade.features import extract_dataset_features
from ovd_cascade.flame_score import build_feature_block, fit_and_score_flame, nested_oof_flame
from ovd_cascade.meta import (
    build_meta_base_features,
    build_meta_flame_proto_features,
    build_meta_full_features,
    build_meta_proto_features,
    fit_predict_meta,
)
from ovd_cascade.proto_score import combine_flame_with_proto_fallback, nested_oof_proto_neg


def _load_rgb(path: Path) -> Image.Image:
    with Image.open(path) as im:
        return im.convert("RGB")


def load_falcon_dets(path: Path, wanted: set[int]) -> dict[int, list]:
    raw = json.loads(path.read_text())
    dets = raw["detections"] if isinstance(raw, dict) and "detections" in raw else raw
    by_img: dict[int, list] = defaultdict(list)
    for d in dets:
        iid = int(d["image_id"])
        if iid in wanted:
            by_img[iid].append((xywh_to_xyxy(d["bbox"]), int(d["category_id"]), float(d["score"])))
    return by_img


def extract_from_coco(args) -> dict:
    ann = json.loads(args.ann_file.read_text())
    if args.subset_file is not None:
        subset = json.loads(args.subset_file.read_text())
        wanted = {int(i) for i in subset["image_ids"]}
        class_names = list(subset["classes"])
    else:
        wanted = {int(im["id"]) for im in ann["images"]}
        class_names = [c["name"] for c in sorted(ann["categories"], key=lambda c: int(c["id"]))]

    name_to_idx = {n: i for i, n in enumerate(class_names)}
    orig_to_idx = {int(c["id"]): name_to_idx[c["name"]] for c in ann["categories"] if c["name"] in name_to_idx}

    images_meta = [im for im in ann["images"] if int(im["id"]) in wanted]
    coco_gt = {
        "info": ann.get("info", {}),
        "licenses": [],
        "images": images_meta,
        "categories": [{"id": i, "name": n} for i, n in enumerate(class_names)],
        "annotations": [
            {**a, "category_id": orig_to_idx[int(a["category_id"])]}
            for a in ann["annotations"]
            if int(a["image_id"]) in wanted and int(a["category_id"]) in orig_to_idx
        ],
    }

    falcon_by_img = load_falcon_dets(args.falcon_dets, wanted)
    images = [
        (int(im["id"]), lambda p=(args.image_root / im["file_name"]): _load_rgb(p))
        for im in images_meta
    ]
    records = extract_dataset_features(
        images,
        class_names,
        falcon_by_img,
        owl_size=args.owl_size,
        dino_name=args.dino_name,
        dino_long_side=args.dino_long_side,
        device=args.device,
    )
    payload = {
        "class_names": class_names,
        "image_ids": sorted(records.keys()),
        "coco_gt": coco_gt,
        "records": records,
    }
    args.cache.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, args.cache)
    print(f"Saved feature cache to {args.cache}")
    return payload


def run_benchmark(
    payload: dict,
    *,
    device: str = "cuda",
    out_path: Path | None = None,
    n_folds: int = 5,
    inner_folds: int = 4,
    neg_agg: str = "max",
) -> list[dict]:
    class_names = payload["class_names"]
    image_ids = payload["image_ids"]
    coco_gt = payload["coco_gt"]
    records = payload["records"]
    num_classes = len(class_names)

    gt_by_img: dict[int, list] = defaultdict(list)
    for ann in coco_gt["annotations"]:
        gt_by_img[int(ann["image_id"])].append((xywh_to_xyxy(ann["bbox"]), int(ann["category_id"])))
    for iid in image_ids:
        records[iid]["union"] = build_union_pool(records[iid], iou_thr=0.55)

    n_gt = sum(len(gt_by_img[i]) for i in image_ids)
    n_fal = sum(len(records[i]["falcon"]["boxes"]) for i in image_ids)
    n_owl = sum(len(records[i]["owl"]["boxes"]) for i in image_ids)
    n_uni = sum(len(records[i]["union"]["boxes"]) for i in image_ids)
    print(f"Totals: GT={n_gt}, Falcon={n_fal}, OWL={n_owl}, Union={n_uni}")

    def recall_50(src_key: str, same_class: bool = True) -> float:
        hits = 0
        for iid in image_ids:
            p = records[iid][src_key]
            gts = gt_by_img[iid]
            if not gts or len(p["boxes"]) == 0:
                continue
            gt_b = torch.tensor([g[0] for g in gts])
            gt_c = torch.tensor([g[1] for g in gts])
            ious = box_iou(gt_b, p["boxes"])
            if same_class:
                ious = ious.masked_fill(~(gt_c[:, None] == p["labels"][None, :]), -1.0)
            hits += int((ious.max(dim=1).values >= 0.5).sum())
        return hits / max(n_gt, 1)

    print(
        f"Oracle recall@0.5 (same-class): "
        f"Falcon={recall_50('falcon'):.3f}, OWL={recall_50('owl'):.3f}, Union={recall_50('union'):.3f}"
    )

    results: list[dict] = []
    fal_raw = {i: (records[i]["falcon"]["boxes"], records[i]["falcon"]["scores"], records[i]["falcon"]["labels"]) for i in image_ids}
    owl_raw = {i: (records[i]["owl"]["boxes"], records[i]["owl"]["scores"], records[i]["owl"]["labels"]) for i in image_ids}
    results.append(evaluate_coco(coco_gt, make_dets(fal_raw), gt_by_img, "Falcon (raw 1/rank)"))
    results.append(evaluate_coco(coco_gt, make_dets(owl_raw), gt_by_img, "OWLv2 (zero-shot)"))

    wbf_raw = {
        i: wbf_per_class(
            records[i]["falcon"]["boxes"], records[i]["falcon"]["scores"], records[i]["falcon"]["labels"],
            records[i]["owl"]["boxes"], records[i]["owl"]["scores"], records[i]["owl"]["labels"],
        )
        for i in image_ids
    }
    results.append(evaluate_coco(coco_gt, make_dets(wbf_raw), gt_by_img, "WBF model_avg (raw Falcon+OWL)"))

    fal_zs = {i: (records[i]["falcon"]["boxes"], records[i]["falcon"]["owl_zs"], records[i]["falcon"]["labels"]) for i in image_ids}
    results.append(evaluate_coco(coco_gt, make_dets(fal_zs), gt_by_img, "Falcon rescored by OWL patch (0-shot)"))

    wbf_res = {
        i: wbf_per_class(
            records[i]["falcon"]["boxes"], records[i]["falcon"]["owl_zs"], records[i]["falcon"]["labels"],
            records[i]["owl"]["boxes"], records[i]["owl"]["scores"], records[i]["owl"]["labels"],
        )
        for i in image_ids
    }
    results.append(evaluate_coco(coco_gt, make_dets(wbf_res), gt_by_img, "WBF (OWL-rescored Falcon + OWL)"))

    uni_zs = {i: (records[i]["union"]["boxes"], records[i]["union"]["owl_zs"], records[i]["union"]["labels"]) for i in image_ids}
    results.append(evaluate_coco(coco_gt, make_dets(uni_zs), gt_by_img, "Union rescored by OWL patch (0-shot)"))

    dino_cache = {i: build_feature_block(records[i]["union"], "dino") for i in image_ids}
    od_cache = {i: build_feature_block(records[i]["union"], "owl+dino") for i in image_ids}
    uni_zs_ios = {
        i: semantic_ios_suppress(*uni_zs[i], dino_cache[i], use_semantic=True, power=0.5)
        for i in image_ids
    }
    results.append(evaluate_coco(coco_gt, make_dets(uni_zs_ios), gt_by_img, "Union 0-shot + Sem-IoS (0.5)"))

    rng = np.random.default_rng(0)
    perm = rng.permutation(image_ids).tolist()
    folds = [perm[k::n_folds] for k in range(n_folds)]

    def run_cv_flame(label: str, source_key: str, feat_mode: str, score_mode: str = "logit_add", alpha: float = 8.0):
        oof_m, oof_h = {}, {}
        for k in range(n_folds):
            va = folds[k]
            tr = [i for j in range(n_folds) if j != k for i in folds[j]]
            m_k, h_k = fit_and_score_flame(
                tr, va, records, gt_by_img, source_key, feat_mode, num_classes,
                device=device, return_has_svm=True,
            )
            oof_m.update(m_k)
            oof_h.update(h_k)
        out = {}
        for i in image_ids:
            p = records[i][source_key]
            mg = oof_m[i]
            sc = mg.sigmoid() if score_mode == "margin_only" else (p["logits_c"] + alpha * mg).sigmoid() * p["obj"].sigmoid()
            out[i] = (p["boxes"], sc, p["labels"])
        results.append(evaluate_coco(coco_gt, make_dets(out), gt_by_img, label))
        return oof_m, oof_h, out

    _, _, out_owl_fl = run_cv_flame(f"FLAME on OWLv2 (OWL+DINO, {n_folds}-fold)", "owl", "owl+dino")
    run_cv_flame(f"FLAME on Falcon (DINO only, {n_folds}-fold)", "falcon", "dino", "margin_only")
    _, _, out_fal_fl = run_cv_flame(f"FLAME on Falcon (OWL+DINO, {n_folds}-fold)", "falcon", "owl+dino")
    mg_uni_d, _, _ = run_cv_flame(f"FLAME on Union (DINO only, {n_folds}-fold)", "union", "dino", "margin_only")
    mg_uni_od, hs_uni_od, out_uni_od = run_cv_flame(f"FLAME on Union (OWL+DINO, {n_folds}-fold)", "union", "owl+dino")

    out_uni_od_ios = {
        i: semantic_ios_suppress(*out_uni_od[i], dino_cache[i], use_semantic=True, power=0.5)
        for i in image_ids
    }
    results.append(evaluate_coco(coco_gt, make_dets(out_uni_od_ios), gt_by_img, "FLAME-Union (O+D) + Sem-IoS (0.5)"))

    wbf_fl = {
        i: wbf_per_class(out_fal_fl[i][0], out_fal_fl[i][1], out_fal_fl[i][2], out_owl_fl[i][0], out_owl_fl[i][1], out_owl_fl[i][2])
        for i in image_ids
    }
    results.append(evaluate_coco(coco_gt, make_dets(wbf_fl), gt_by_img, "WBF (FLAME-Falcon + FLAME-OWL)"))

    base_fn = lambda i: build_meta_base_features(records[i])
    for label, mtype in [
        ("Meta-LogReg (no FLAME)", "logreg"),
        ("Meta-GBDT (no FLAME)", "gbdt"),
    ]:
        out = {}
        for k in range(n_folds):
            va = folds[k]
            tr = [i for j in range(n_folds) if j != k for i in folds[j]]
            out.update(fit_predict_meta(tr, va, records, gt_by_img, base_fn, model_type=mtype))
        results.append(evaluate_coco(coco_gt, make_dets(out), gt_by_img, label))

    # Leak-free nested CV: for each outer fold, compute internal OOF FLAME & Proto-Neg on `tr`
    # strictly without seeing `va`, and score `va` from models fitted on `tr`.
    fold_nested: list[tuple[dict, dict, dict, dict]] = []
    fold_proto: list[tuple[dict, dict, dict, dict, dict, dict]] = []
    oof_proto_mrg_od: dict[int, torch.Tensor] = {}
    for k in range(n_folds):
        va = folds[k]
        tr = [i for j in range(n_folds) if j != k for i in folds[j]]
        m_od, h_od = nested_oof_flame(
            tr, va, records, gt_by_img, "union", "owl+dino", num_classes,
            inner_folds=inner_folds, seed=k * 100, device=device,
        )
        m_d, h_d = nested_oof_flame(
            tr, va, records, gt_by_img, "union", "dino", num_classes,
            inner_folds=inner_folds, seed=k * 100 + 50, device=device,
        )
        fold_nested.append((m_od, h_od, m_d, h_d))

        pd_od, pm_od, ph_od = nested_oof_proto_neg(
            tr, va, records, gt_by_img, "union", "owl+dino", num_classes,
            inner_folds=inner_folds, seed=k * 100, neg_agg=neg_agg, feat_cache=od_cache,
        )
        pd_d, pm_d, ph_d = nested_oof_proto_neg(
            tr, va, records, gt_by_img, "union", "dino", num_classes,
            inner_folds=inner_folds, seed=k * 100 + 50, neg_agg=neg_agg, feat_cache=dino_cache,
        )
        fold_proto.append((pd_od, pm_od, ph_od, pd_d, pm_d, ph_d))
        for i in va:
            oof_proto_mrg_od[i] = pm_od[i]

    fb_mrg = combine_flame_with_proto_fallback(mg_uni_od, hs_uni_od, oof_proto_mrg_od)
    out_fb = {
        i: (
            records[i]["union"]["boxes"],
            (records[i]["union"]["logits_c"] + 8.0 * fb_mrg[i]).sigmoid() * records[i]["union"]["obj"].sigmoid(),
            records[i]["union"]["labels"],
        )
        for i in image_ids
    }
    results.append(evaluate_coco(coco_gt, make_dets(out_fb), gt_by_img, "FLAME + Proto fallback (O+D)"))

    for label, mtype in [
        ("Meta-LogReg (+Proto only, 0-SVM)", "logreg"),
        ("Meta-GBDT (+Proto only, 0-SVM)", "gbdt"),
    ]:
        out = {}
        for k in range(n_folds):
            va = folds[k]
            tr = [i for j in range(n_folds) if j != k for i in folds[j]]
            pd_od, pm_od, ph_od, pd_d, pm_d, _ = fold_proto[k]
            proto_fn = lambda i, pd_od=pd_od, pm_od=pm_od, pd_d=pd_d, pm_d=pm_d, ph_od=ph_od: build_meta_proto_features(
                records[i], pd_od[i], pm_od[i], pd_d[i], pm_d[i], has_proto=ph_od[i]
            )
            out.update(fit_predict_meta(tr, va, records, gt_by_img, proto_fn, model_type=mtype))
        results.append(evaluate_coco(coco_gt, make_dets(out), gt_by_img, label))

    for label, mtype in [
        ("Meta-LogReg (+FLAME O+D, D)", "logreg"),
        ("Meta-GBDT (+FLAME O+D, D)", "gbdt"),
    ]:
        out = {}
        for k in range(n_folds):
            va = folds[k]
            tr = [i for j in range(n_folds) if j != k for i in folds[j]]
            m_od, h_od, m_d, h_d = fold_nested[k]
            full_fn = lambda i, m_od=m_od, h_od=h_od, m_d=m_d, h_d=h_d: build_meta_full_features(
                records[i], m_od[i], m_d[i], has_svm_od=h_od[i], has_svm_dino=h_d[i]
            )
            out.update(fit_predict_meta(tr, va, records, gt_by_img, full_fn, model_type=mtype))
        results.append(evaluate_coco(coco_gt, make_dets(out), gt_by_img, label))

    for label, mtype in [
        ("Meta-LogReg (+FLAME +Proto)", "logreg"),
        ("Meta-GBDT (+FLAME +Proto)", "gbdt"),
    ]:
        out = {}
        for k in range(n_folds):
            va = folds[k]
            tr = [i for j in range(n_folds) if j != k for i in folds[j]]
            m_od, h_od, m_d, h_d = fold_nested[k]
            pd_od, pm_od, ph_od, pd_d, pm_d, _ = fold_proto[k]
            fp_fn = lambda i, m_od=m_od, h_od=h_od, m_d=m_d, h_d=h_d, pd_od=pd_od, pm_od=pm_od, pd_d=pd_d, pm_d=pm_d, ph_od=ph_od: build_meta_flame_proto_features(
                records[i], m_od[i], m_d[i], pd_od[i], pm_od[i], pd_d[i], pm_d[i],
                has_svm_od=h_od[i], has_svm_dino=h_d[i], has_proto=ph_od[i],
            )
            out.update(fit_predict_meta(tr, va, records, gt_by_img, fp_fn, model_type=mtype))
        results.append(evaluate_coco(coco_gt, make_dets(out), gt_by_img, label))

    print("\n" + "=" * 96)
    print(f"{'Method':<42} {'mAP':>7} {'mAP50':>7} {'mAP75':>7} {'mAR':>7} {'F1':>7} {'P':>7} {'R':>7}")
    print("-" * 96)
    for r in results:
        print(f"{r['name']:<42} {r['mAP']:7.4f} {r['mAP50']:7.4f} {r['mAP75']:7.4f} {r['mAR']:7.4f} {r['F1']:7.4f} {r['P']:7.4f} {r['R']:7.4f}")
    print("=" * 96)

    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(results, indent=2))
        print(f"Saved results to {out_path}")
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--eval-only", action="store_true")
    ap.add_argument("--ann-file", type=Path, default=None)
    ap.add_argument("--image-root", type=Path, default=None)
    ap.add_argument("--subset-file", type=Path, default=None)
    ap.add_argument("--falcon-dets", type=Path, default=None)
    ap.add_argument("--owl-size", default="large")
    ap.add_argument("--dino-name", default="dinov2_vitl14")
    ap.add_argument("--dino-long-side", type=int, default=560)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--inner-folds", type=int, default=4)
    ap.add_argument("--neg-agg", choices=["max", "top5"], default="max")
    args = ap.parse_args()

    if args.eval_only or args.cache.exists():
        payload = torch.load(args.cache, weights_only=False)
    else:
        if not (args.ann_file and args.image_root and args.falcon_dets):
            raise SystemExit("Extraction requires --ann-file, --image-root, and --falcon-dets")
        payload = extract_from_coco(args)
    run_benchmark(
        payload, device=args.device, out_path=args.out,
        n_folds=args.folds, inner_folds=args.inner_folds, neg_agg=args.neg_agg,
    )


if __name__ == "__main__":
    main()
