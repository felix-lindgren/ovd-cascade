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
    compile: bool = False,
    cudagraph: bool = True,
    prefix_sharing: bool = True,
    max_new_tokens: int = 256,
    seq_batch_size: int | None = None,
    batch_size: int = 8,
    log_every: int = 40,
) -> dict:
    """Run Falcon-Perception across ``images`` and return COCO-format detections plus timing."""
    from falcon_perception.box_detector import FalconBoxDetector

    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    items = list(images)

    t_load = time.time()
    det = FalconBoxDetector(
        model_id=model_id,
        engine_type=engine_type,
        dtype=dtype,
        compile=compile,
        cudagraph=cudagraph,
        prefix_sharing=prefix_sharing,
        max_new_tokens=max_new_tokens,
        **({} if seq_batch_size is None else {"seq_batch_size": seq_batch_size}),  # else the detector's default
    )
    det.set_queries(class_names)
    load_s = time.time() - t_load
    print(f"Loaded Falcon-{model_id} in {load_s:.1f}s (seq_batch_size={det.seq_batch_size}, compile={compile}, prefix_sharing={prefix_sharing})")

    dets = []
    t_inf = time.time()
    for start in range(0, len(items), batch_size):
        batch = items[start:start + batch_size]
        images_rgb = [load_img().convert("RGB") for _, load_img in batch]
        results = det.detect(images_rgb, [(img.height, img.width) for img in images_rgb])
        for idx, ((iid, _), res) in enumerate(zip(batch, results, strict=True), start):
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
