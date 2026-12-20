"""API response models."""

from __future__ import annotations

from typing import List, Literal, Optional

from pydantic import BaseModel


class BoxOut(BaseModel):
    x1: float
    y1: float
    x2: float
    y2: float


class CandidateOut(BaseModel):
    box: BoxOut
    score: float
    label: str


class GroundResponse(BaseModel):
    status: Literal["found", "ambiguous", "not_found"]
    message: str
    query: str
    prompt: str
    best: Optional[CandidateOut]
    alternatives: List[CandidateOut]
    image_width: int
    image_height: int
    inference_ms: float
    model: str
    accept_threshold: float


class Health(BaseModel):
    status: Literal["ok", "model_unavailable"]
    model: Optional[str]
    model_id: Optional[str]
    device: Optional[str]
    prompt_template: str
    contrastive: bool = False
    error: Optional[str] = None
