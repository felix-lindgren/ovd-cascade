import sys
from types import SimpleNamespace

import pytest
import torch
from PIL import Image

from ovd_cascade.falcon import run_falcon_detections


@pytest.fixture
def detector(monkeypatch):
    """A stand-in ``FalconBoxDetector`` that, like the pinned one, rejects ``seq_batch_size=None``."""
    seen = {"batches": []}

    class FalconBoxDetector:
        def __init__(self, *, seq_batch_size: int = 8, **kwargs):
            self.seq_batch_size = seen["seq_batch_size"] = int(seq_batch_size)

        def set_queries(self, names):
            pass

        def detect(self, images, sizes):
            seen["batches"].append(sizes)
            return [SimpleNamespace(boxes=torch.tensor([[0.0, 0.0, w, h]]), scores=torch.tensor([1.0]),
                                    labels=torch.tensor([0])) for h, w in sizes]

    monkeypatch.setitem(sys.modules, "falcon_perception", SimpleNamespace())
    monkeypatch.setitem(sys.modules, "falcon_perception.box_detector", SimpleNamespace(FalconBoxDetector=FalconBoxDetector))
    return seen


@pytest.mark.parametrize("given,used", [(None, 8), (4, 4)])
def test_seq_batch_size_falls_back_to_the_detector_default(detector, given, used):
    run_falcon_detections([], ["a"], seq_batch_size=given)
    assert detector["seq_batch_size"] == used


def test_batches_keep_image_ids_and_sizes(detector):
    images = [(100 + k, lambda k=k: Image.new("RGB", (20 + k, 10))) for k in range(5)]
    out = run_falcon_detections(images, ["a"], batch_size=2)
    assert [len(b) for b in detector["batches"]] == [2, 2, 1]
    dets = out["detections"] if "detections" in out else next(v for v in out.values() if isinstance(v, list) and v)
    assert [(d["image_id"], d["bbox"][2]) for d in dets] == [(100 + k, 20.0 + k) for k in range(5)]
