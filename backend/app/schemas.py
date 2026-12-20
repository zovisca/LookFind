"""API response models."""

from __future__ import annotations

from typing import Literal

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
    best: CandidateOut | None
    alternatives: list[CandidateOut]
    image_width: int
    image_height: int
    inference_ms: float
    model: str
    accept_threshold: float


class Health(BaseModel):
    status: Literal["ok", "model_unavailable"]
    model: str | None
    model_id: str | None
    device: str | None
    prompt_template: str
    error: str | None = None
