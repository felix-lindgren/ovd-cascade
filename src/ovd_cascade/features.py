"""Feature extraction: one OWLv2 forward + one DINOv2 forward per image, matching every
Falcon proposal to its best-IoU OWLv2 patch over ALL patches (not just top-k) and pooling
2x2 DINOv2 RoIAlign features for both OWLv2 and Falcon boxes in a single call.
"""

from __future__ import annotations

import time
from typing import Callable, Iterable

import torch
from PIL import Image
from torchvision.ops import batched_nms, box_iou

from .boxes import cxcywh_norm_to_xyxy


class CascadeExtractor:
    """Loads OWLv2 + DINOv2 (and optionally Falcon-Perception) once and turns one image into one
    cascade record (the per-image format ``extract_dataset_features`` caches).

    ``falcon`` is a dict of ``FalconPerceptionDetector`` kwargs (e.g. ``{"model_id": "600m"}``) or
    ``None`` when Falcon proposals are always passed in explicitly. Falcon may live on a different
    GPU (``falcon_device``) from OWLv2/DINOv2 (``device``).
    """

    def __init__(
        self,
        class_names: list[str],
        *,
        owl_size: str = "large",
        dino_name: str = "dinov2_vitl14",
        dino_long_side: int = 560,
        owl_top_k: int = 300,
        owl_nms_iou: float = 0.5,
        device: str = "cuda",
        falcon: dict | None = None,
        falcon_device: str | None = None,
    ):
        from OWLv2torch.torch_version.flame_dino import DinoRegions
        from OWLv2torch.torch_version.owlv2 import OwlV2
        from OWLv2torch.utils.tokenizer import tokenize

        self.class_names = list(class_names)
        self.owl_top_k = owl_top_k
        self.owl_nms_iou = owl_nms_iou
        self.device = device

        print(f"Loading OWLv2-{owl_size}...")
        self.owl = OwlV2(owl_size).eval().to(device)
        tokens = tokenize(self.class_names, context_length=16, truncate=True).to(device)
        with torch.inference_mode():
            text_embeds, _ = self.owl.encode_detection_queries(tokens, tokens == 0)
            self.text_embeds = text_embeds.float()

        print(f"Loading {dino_name} ({dino_long_side}px)...")
        self.dino = DinoRegions(dino_name, dino_long_side, device, backend="torch", roi_backend="torchvision")

        self.falcon = None
        if falcon is not None:
            from openvocab_evals.detectors.falcon_perception import FalconPerceptionDetector

            opts = dict(falcon)
            opts.setdefault("seq_batch_size", len(self.class_names))
            self.falcon = FalconPerceptionDetector(device=falcon_device or device, **opts)
            self.falcon.set_classes(self.class_names, query_template="{name}")

    def falcon_detections(self, img: Image.Image) -> list[tuple[list[float], int, float]]:
        """Run Falcon on ``img`` and return ``[(xyxy, class_idx, score), ...]``."""
        if self.falcon is None:
            raise RuntimeError("CascadeExtractor was built without falcon=...; pass falcon_dets explicitly")
        W, H = img.size
        res = self.falcon.detect([img], [(H, W)])[0]
        out = []
        for (x1, y1, x2, y2), s, l in zip(res.boxes.tolist(), res.scores.tolist(), res.labels.tolist()):
            out.append(([float(x1), float(y1), float(max(x1, x2)), float(max(y1, y2))], int(l), float(s)))
        return out

    def __call__(
        self,
        img: Image.Image,
        falcon_dets: list[tuple[list[float], int, float]] | None = None,
    ) -> dict:
        """Extract one record. ``falcon_dets`` defaults to running the loaded Falcon on ``img``."""
        img = img.convert("RGB")
        if falcon_dets is None:
            falcon_dets = self.falcon_detections(img)
        return self._extract(img, falcon_dets)

    def _extract(self, img: Image.Image, flist: list) -> dict:
        owl, dino, device = self.owl, self.dino, self.device
        W, H = img.size

        pix = owl.preprocess_image(img, device=device)
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
            pred_logits, obj_logits, pred_boxes, class_embeds, _ = (
                owl.forward_object_detection_from_embeddings(pix, self.text_embeds)
            )
        logits = pred_logits[0].float()
        obj = obj_logits[0].float()
        pboxes = cxcywh_norm_to_xyxy(pred_boxes[0].float(), W, H)
        cembeds = class_embeds[0].float()

        max_scores, max_cls = (logits.sigmoid() * obj.sigmoid().unsqueeze(-1)).max(dim=-1)
        topk_n = min(self.owl_top_k, len(max_scores))
        top_vals, top_idx = max_scores.topk(topk_n)
        owl_boxes = pboxes[top_idx]
        owl_labels = max_cls[top_idx]
        owl_logits_c = logits[top_idx, owl_labels]
        owl_obj = obj[top_idx]
        owl_embeds = cembeds[top_idx]
        keep = batched_nms(owl_boxes, top_vals, owl_labels, self.owl_nms_iou)
        owl_boxes = owl_boxes[keep]
        owl_scores = top_vals[keep]
        owl_labels = owl_labels[keep]
        owl_logits_c = owl_logits_c[keep]
        owl_obj = owl_obj[keep]
        owl_embeds = owl_embeds[keep]

        if flist:
            f_boxes = torch.tensor([x[0] for x in flist], dtype=torch.float32, device=device)
            f_boxes[:, [0, 2]] = f_boxes[:, [0, 2]].clamp(0, W)
            f_boxes[:, [1, 3]] = f_boxes[:, [1, 3]].clamp(0, H)
            f_labels = torch.tensor([x[1] for x in flist], dtype=torch.long, device=device)
            f_scores = torch.tensor([x[2] for x in flist], dtype=torch.float32, device=device)
            ious_fp = box_iou(f_boxes, pboxes)
            best_iou, best_p = ious_fp.max(dim=1)
            f_owl_embeds = cembeds[best_p]
            f_owl_logits_c = logits[best_p, f_labels]
            f_owl_obj = obj[best_p]
            f_owl_zs = f_owl_logits_c.sigmoid() * f_owl_obj.sigmoid()
        else:
            f_boxes = torch.zeros((0, 4), device=device)
            f_labels = torch.zeros((0,), dtype=torch.long, device=device)
            f_scores = torch.zeros((0,), device=device)
            f_owl_embeds = torch.zeros((0, cembeds.shape[-1]), device=device)
            f_owl_logits_c = torch.zeros((0,), device=device)
            f_owl_obj = torch.zeros((0,), device=device)
            f_owl_zs = torch.zeros((0,), device=device)
            best_iou = torch.zeros((0,), device=device)

        n_owl, n_fal = len(owl_boxes), len(f_boxes)
        if n_owl + n_fal > 0:
            both_boxes = torch.cat([owl_boxes, f_boxes], dim=0)
            dino_pooled = dino(img, both_boxes).cpu().to(torch.float16)
            owl_dino = dino_pooled[:n_owl]
            fal_dino = dino_pooled[n_owl:]
        else:
            owl_dino = torch.zeros((0, dino.dim * 4), dtype=torch.float16)
            fal_dino = torch.zeros((0, dino.dim * 4), dtype=torch.float16)

        return {
            "size": (W, H),
            "owl": {
                "boxes": owl_boxes.cpu(),
                "scores": owl_scores.cpu(),
                "labels": owl_labels.cpu(),
                "logits_c": owl_logits_c.cpu(),
                "obj": owl_obj.cpu(),
                "owl_embeds": owl_embeds.cpu().to(torch.float16),
                "dino_2x2": owl_dino,
            },
            "falcon": {
                "boxes": f_boxes.cpu(),
                "scores": f_scores.cpu(),
                "labels": f_labels.cpu(),
                "logits_c": f_owl_logits_c.cpu(),
                "obj": f_owl_obj.cpu(),
                "owl_zs": f_owl_zs.cpu(),
                "owl_patch_iou": best_iou.cpu(),
                "owl_embeds": f_owl_embeds.cpu().to(torch.float16),
                "dino_2x2": fal_dino,
            },
        }


def extract_dataset_features(
    images: Iterable[tuple[int, Callable[[], Image.Image]]],
    class_names: list[str],
    falcon_by_img: dict[int, list[tuple[list[float], int, float]]],
    *,
    owl_size: str = "large",
    dino_name: str = "dinov2_vitl14",
    dino_long_side: int = 560,
    owl_top_k: int = 300,
    owl_nms_iou: float = 0.5,
    device: str = "cuda",
    log_every: int = 40,
) -> dict[int, dict]:
    """Extract OWLv2 detections/patch embeddings and DINOv2 2x2 RoI features for every image.

    Each item in ``falcon_by_img[image_id]`` is ``(xyxy_box, class_idx, score)``.
    """
    extractor = CascadeExtractor(
        class_names,
        owl_size=owl_size,
        dino_name=dino_name,
        dino_long_side=dino_long_side,
        owl_top_k=owl_top_k,
        owl_nms_iou=owl_nms_iou,
        device=device,
    )
    records: dict[int, dict] = {}
    t_inf = time.time()
    items = list(images)
    for idx, (iid, load_img) in enumerate(items):
        records[iid] = extractor(load_img(), falcon_by_img.get(iid, []))
        if log_every and ((idx + 1) % log_every == 0 or idx + 1 == len(items)):
            print(f"  processed {idx + 1}/{len(items)} images ({time.time() - t_inf:.1f}s)")
    return records
