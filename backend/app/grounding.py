"""Grounding models behind one small interface: `predict(image, prompt) -> list[Candidate]`.

  GroundingDinoGrounder   IDEA-Research Grounding DINO via Hugging Face Transformers (main model)
  Owlv2Grounder           Google OWLv2 via Hugging Face Transformers (comparison model)
  DemoGrounder            fake, deterministic boxes for frontend work without downloading a model

Model loading and post-processing follow the usage shown in the Hugging Face Transformers documentation for
these models (Apache-2.0). torch/transformers are imported lazily so the rest of the app and its tests do not need
them.
"""

from __future__ import annotations

import hashlib
import inspect
import random
import time
from typing import Protocol

from PIL import Image

from .boxes import Candidate, clip

DEFAULT_MODEL_IDS = {
    "grounding-dino": "IDEA-Research/grounding-dino-tiny",
    "owlv2": "google/owlv2-base-patch16-ensemble",
}


class Grounder(Protocol):
    name: str
    model_id: str
    device: str

    def predict(self, image: Image.Image, prompt: str) -> list[Candidate]: ...


def resolve_device(requested: str) -> str:
    if requested != "auto":
        return requested
    import torch

    # MPS (Apple Silicon) is opt-in with DEVICE=mps: some Grounding DINO ops are not supported on it.
    return "cuda" if torch.cuda.is_available() else "cpu"


class GroundingDinoGrounder:
    name = "grounding-dino"

    def __init__(self, model_id: str, device: str, box_threshold: float, text_threshold: float):
        import torch
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

        self._torch = torch
        self.model_id = model_id
        self.device = resolve_device(device)
        self.box_threshold = box_threshold
        self.text_threshold = text_threshold
        self.processor = AutoProcessor.from_pretrained(model_id)
        self.model = AutoModelForZeroShotObjectDetection.from_pretrained(model_id).to(self.device).eval()
        # The threshold argument was renamed across Transformers versions (box_threshold -> threshold).
        params = inspect.signature(self.processor.post_process_grounded_object_detection).parameters
        self._threshold_kw = "threshold" if "threshold" in params else "box_threshold"

    def predict(self, image: Image.Image, prompt: str) -> list[Candidate]:
        inputs = self.processor(images=image, text=prompt, return_tensors="pt").to(self.device)
        with self._torch.no_grad():
            outputs = self.model(**inputs)
        result = self.processor.post_process_grounded_object_detection(
            outputs,
            inputs.input_ids,
            text_threshold=self.text_threshold,
            target_sizes=[image.size[::-1]],
            **{self._threshold_kw: self.box_threshold},
        )[0]
        labels = result.get("text_labels", result.get("labels", []))
        w, h = image.size
        return [
            Candidate(clip(tuple(float(v) for v in box.tolist()), w, h), float(score), str(label))
            for box, score, label in zip(result["boxes"], result["scores"], labels)
        ]


class Owlv2Grounder:
    name = "owlv2"

    def __init__(self, model_id: str, device: str, box_threshold: float):
        import torch
        from transformers import Owlv2ForObjectDetection, Owlv2Processor

        self._torch = torch
        self.model_id = model_id
        self.device = resolve_device(device)
        self.box_threshold = box_threshold
        self.processor = Owlv2Processor.from_pretrained(model_id)
        self.model = Owlv2ForObjectDetection.from_pretrained(model_id).to(self.device).eval()

    def predict(self, image: Image.Image, prompt: str) -> list[Candidate]:
        text = prompt.rstrip(".")
        inputs = self.processor(text=[[text]], images=image, return_tensors="pt").to(self.device)
        with self._torch.no_grad():
            outputs = self.model(**inputs)
        # OWLv2 pads the image to a square, so boxes are relative to the padded square, then clipped.
        w, h = image.size
        side = max(w, h)
        # Transformers 5 renamed post_process_object_detection to post_process_grounded_object_detection.
        post = getattr(self.processor, "post_process_object_detection", None) or \
            self.processor.post_process_grounded_object_detection
        result = post(outputs, threshold=self.box_threshold, target_sizes=[(side, side)])[0]
        return [
            Candidate(clip(tuple(float(v) for v in box.tolist()), w, h), float(score), text)
            for box, score in zip(result["boxes"], result["scores"])
        ]


class DemoGrounder:
    """Made-up boxes, the same for the same prompt. Only for building the interface without a model."""

    name = "demo"
    model_id = "demo"
    device = "cpu"

    def predict(self, image: Image.Image, prompt: str) -> list[Candidate]:
        seed = int(hashlib.sha256(prompt.encode()).hexdigest()[:8], 16)
        rng = random.Random(seed)
        w, h = image.size
        out = []
        for _ in range(rng.randint(1, 3)):
            bw, bh = rng.uniform(0.15, 0.4) * w, rng.uniform(0.15, 0.4) * h
            x, y = rng.uniform(0, w - bw), rng.uniform(0, h - bh)
            out.append(Candidate((x, y, x + bw, y + bh), rng.uniform(0.2, 0.9), prompt.rstrip(".")))
        time.sleep(0.2)
        return out


def load_grounder(name: str, model_id: str, device: str, box_threshold: float, text_threshold: float) -> Grounder:
    name = name.lower()
    if name == "demo":
        return DemoGrounder()
    if name not in DEFAULT_MODEL_IDS:
        raise ValueError(f"Unknown model {name!r}. Use one of: grounding-dino, owlv2, demo.")
    mid = model_id or DEFAULT_MODEL_IDS[name]
    if name == "grounding-dino":
        return GroundingDinoGrounder(mid, device, box_threshold, text_threshold)
    return Owlv2Grounder(mid, device, box_threshold)
