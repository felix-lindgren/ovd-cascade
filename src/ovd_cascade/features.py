"""Feature extraction: one OWLv2 forward + one DINOv2 forward per image, matching every
Falcon proposal to its best-IoU OWLv2 patch over ALL patches (not just top-k) and pooling
2x2 DINOv2 RoIAlign features for both OWLv2 and Falcon boxes in a single call.

``rec["props"]`` holds class-agnostic OWLv2 proposals with the logits of *every* class, so the
class of a box can be decided after adaptation (see ``open_label.py``). ``rec["owl"]`` is the
zero-shot detection list, whose labels are fixed at the zero-shot argmax.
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
        prop_top_k: int = 1000,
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
        self.prop_top_k = prop_top_k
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
            from falcon_perception.box_detector import FalconBoxDetector

            opts = dict(falcon)
            opts.setdefault("seq_batch_size", len(self.class_names))
            self.falcon = FalconBoxDetector(device=falcon_device or device, **opts)
            self.falcon.set_queries(self.class_names)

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
        keep = top_idx[batched_nms(pboxes[top_idx], top_vals, max_cls[top_idx], self.owl_nms_iou)]
        # Class-agnostic proposals: best objectness, plus every zero-shot candidate.
        by_obj = obj.topk(min(self.prop_top_k, len(obj))).indices
        prop_idx = torch.cat([by_obj, top_idx[~torch.isin(top_idx, by_obj)]])
        row_of = torch.full((len(obj),), -1, dtype=torch.long, device=device)
        row_of[prop_idx] = torch.arange(len(prop_idx), device=device)
        owl_rows = row_of[keep]

        if flist:
            f_boxes = torch.tensor([x[0] for x in flist], dtype=torch.float32, device=device)
            f_boxes[:, [0, 2]] = f_boxes[:, [0, 2]].clamp(0, W)
            f_boxes[:, [1, 3]] = f_boxes[:, [1, 3]].clamp(0, H)
            f_labels = torch.tensor([x[1] for x in flist], dtype=torch.long, device=device)
            f_scores = torch.tensor([x[2] for x in flist], dtype=torch.float32, device=device)
            ious_fp = box_iou(f_boxes, pboxes)
            best_iou, best_p = ious_fp.max(dim=1)
            f_owl_embeds = cembeds[best_p]
            f_owl_logits = logits[best_p]
            f_owl_logits_c = logits[best_p, f_labels]
            f_owl_obj = obj[best_p]
            f_owl_zs = f_owl_logits_c.sigmoid() * f_owl_obj.sigmoid()
        else:
            f_boxes = torch.zeros((0, 4), device=device)
            f_labels = torch.zeros((0,), dtype=torch.long, device=device)
            f_scores = torch.zeros((0,), device=device)
            f_owl_embeds = torch.zeros((0, cembeds.shape[-1]), device=device)
            f_owl_logits = torch.zeros((0, logits.shape[-1]), device=device)
            f_owl_logits_c = torch.zeros((0,), device=device)
            f_owl_obj = torch.zeros((0,), device=device)
            f_owl_zs = torch.zeros((0,), device=device)
            best_iou = torch.zeros((0,), device=device)

        n_prop = len(prop_idx)
        dino_pooled = dino(img, torch.cat([pboxes[prop_idx], f_boxes], dim=0)).cpu().to(torch.float16)
        rows_cpu = owl_rows.cpu()

        return {
            "size": (W, H),
            "props": {
                "boxes": pboxes[prop_idx].cpu(),
                "logits": logits[prop_idx].cpu(),
                "obj": obj[prop_idx].cpu(),
                "owl_embeds": cembeds[prop_idx].cpu().to(torch.float16),
                "dino_2x2": dino_pooled[:n_prop],
            },
            "owl": {
                "boxes": pboxes[keep].cpu(),
                "scores": max_scores[keep].cpu(),
                "labels": max_cls[keep].cpu(),
                "logits_c": logits[keep, max_cls[keep]].cpu(),
                "obj": obj[keep].cpu(),
                "owl_embeds": cembeds[keep].cpu().to(torch.float16),
                "dino_2x2": dino_pooled[:n_prop][rows_cpu],
            },
            "falcon": {
                "boxes": f_boxes.cpu(),
                "scores": f_scores.cpu(),
                "labels": f_labels.cpu(),
                "logits": f_owl_logits.cpu(),
                "logits_c": f_owl_logits_c.cpu(),
                "obj": f_owl_obj.cpu(),
                "owl_zs": f_owl_zs.cpu(),
                "owl_patch_iou": best_iou.cpu(),
                "owl_embeds": f_owl_embeds.cpu().to(torch.float16),
                "dino_2x2": dino_pooled[n_prop:],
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
    prop_top_k: int = 1000,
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
        prop_top_k=prop_top_k,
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
