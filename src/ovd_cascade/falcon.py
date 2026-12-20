"""Thin wrapper for running Falcon-Perception with paged KV, compile, cudagraph, and prefix sharing."""

from __future__ import annotations

import time
from typing import Callable, Iterable

from PIL import Image


def run_falcon_detections(
    images: Iterable[tuple[int, Callable[[], Image.Image]]],
    class_names: list[str],
    *,
    model_id: str = "600m",
    engine_type: str = "paged",
    dtype: str = "bfloat16",
    compile: bool = True,
    cudagraph: bool = True,
    prefix_sharing: bool = True,
    max_new_tokens: int = 256,
    seq_batch_size: int | None = None,
    log_every: int = 40,
) -> dict:
    """Run Falcon-Perception across ``images`` and return COCO-format detections plus timing."""
    from openvocab_evals.detectors.falcon_perception import FalconPerceptionDetector

    items = list(images)
    sbs = seq_batch_size if seq_batch_size is not None else len(class_names)

    t_load = time.time()
    det = FalconPerceptionDetector(
        model_id=model_id,
        engine_type=engine_type,
        dtype=dtype,
        compile=compile,
        cudagraph=cudagraph,
        prefix_sharing=prefix_sharing,
        max_new_tokens=max_new_tokens,
        seq_batch_size=sbs,
    )
    det.set_classes(class_names, query_template="{name}")
    load_s = time.time() - t_load
    print(f"Loaded Falcon-{model_id} in {load_s:.1f}s (seq_batch_size={sbs}, compile={compile}, prefix_sharing={prefix_sharing})")

    dets = []
    t_inf = time.time()
    for idx, (iid, load_img) in enumerate(items):
        img = load_img().convert("RGB")
        W, H = img.size
        res = det.detect([img], [(H, W)])[0]
        for b, s, l in zip(res.boxes.tolist(), res.scores.tolist(), res.labels.tolist()):
            x1, y1, x2, y2 = b
            dets.append(
                {
                    "image_id": int(iid),
                    "category_id": int(l),
                    "bbox": [float(x1), float(y1), float(max(0.0, x2 - x1)), float(max(0.0, y2 - y1))],
                    "score": float(s),
                }
            )
        if log_every and ((idx + 1) % log_every == 0 or idx + 1 == len(items)):
            dt = time.time() - t_inf
            print(f"  processed {idx + 1}/{len(items)} images ({dt:.1f}s, {dt / (idx + 1) * 1000:.1f} ms/img incl warmup)")

    total_s = time.time() - t_inf
    return {
        "class_names": list(class_names),
        "load_s": load_s,
        "timing_s": total_s,
        "ms_per_image": total_s / max(len(items), 1) * 1000.0,
        "detections": dets,
    }
