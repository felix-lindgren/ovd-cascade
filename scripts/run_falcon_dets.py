"""Run Falcon-Perception with speedups on a COCO-format annotation file (+ optional subset manifest).

Run in this project's venv (``uv sync --extra falcon``), which has Falcon-Perception:
    .venv/bin/python scripts/run_falcon_dets.py \
        --ann-file /mnt/datasets/thermal/flir/val/thermal_annotations.json \
        --image-root /mnt/datasets/thermal/flir/val \
        --subset-file ../evals/runs/mllm-bench/subsets/flir200.json \
        --out runs/flir200_falcon_dets.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from PIL import Image

from ovd_cascade.falcon import run_falcon_detections


def _load_rgb(path: Path) -> Image.Image:
    with Image.open(path) as im:
        return im.convert("RGB")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ann-file", type=Path, required=True)
    ap.add_argument("--image-root", type=Path, required=True)
    ap.add_argument("--subset-file", type=Path, default=None)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--model-id", default="600m")
    ap.add_argument("--max-new-tokens", type=int, default=256)
    ap.add_argument("--seq-batch-size", type=int, default=None)
    ap.add_argument("--batch-size", type=int, default=8, help="Images per detector call")
    ap.add_argument("--compile", action=argparse.BooleanOptionalAction, default=False)
    ap.add_argument("--no-prefix-sharing", action="store_true")
    args = ap.parse_args()

    ann = json.loads(args.ann_file.read_text())
    if args.subset_file is not None:
        subset = json.loads(args.subset_file.read_text())
        wanted = {int(i) for i in subset["image_ids"]}
        class_names = list(subset["classes"])
    else:
        wanted = {int(im["id"]) for im in ann["images"]}
        class_names = [c["name"] for c in sorted(ann["categories"], key=lambda c: int(c["id"]))]

    images_meta = [im for im in ann["images"] if int(im["id"]) in wanted]
    images = [
        (int(im["id"]), lambda p=(args.image_root / im["file_name"]): _load_rgb(p))
        for im in images_meta
    ]
    result = run_falcon_detections(
        images,
        class_names,
        model_id=args.model_id,
        compile=args.compile,
        batch_size=args.batch_size,
        prefix_sharing=not args.no_prefix_sharing,
        max_new_tokens=args.max_new_tokens,
        seq_batch_size=args.seq_batch_size,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result))
    print(f"Wrote {len(result['detections'])} detections to {args.out} ({result['ms_per_image']:.1f} ms/img incl warmup)")


if __name__ == "__main__":
    main()
