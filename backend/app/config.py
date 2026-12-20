"""Runtime settings, read from environment variables (see README, "Settings")."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def _env_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        return float(raw)
    except ValueError as exc:
        raise ValueError(f"{name} must be a number, got {raw!r}") from exc


def _env_int(name: str, default: int) -> int:
    return int(_env_float(name, default))


def _env_list(name: str, default: str) -> tuple[str, ...]:
    return tuple(s.strip() for s in os.getenv(name, default).split(",") if s.strip())


@dataclass(frozen=True)
class Settings:
    # Which grounding model to load: "grounding-dino", "owlv2" or "demo" (fake boxes, for UI work only).
    model_name: str = "grounding-dino"
    # Hugging Face model id; empty = the default for model_name (see grounding.DEFAULT_MODEL_IDS).
    model_id: str = ""
    device: str = "auto"  # "auto", "cpu", "cuda", "mps"

    # Raw candidate filter passed to the model.
    box_threshold: float = 0.20
    text_threshold: float = 0.20
    # A best candidate below this score is reported as "not found".
    accept_threshold: float = 0.35
    # Two candidates within this score margin that do not overlap -> "ambiguous".
    ambiguity_margin: float = 0.05
    ambiguity_iou: float = 0.50
    # Prompt template used by the app (chosen from the evaluation, see eval/README).
    prompt_template: str = "raw"
    # Add distractor garment names to the prompt and drop boxes that match them better (Grounding DINO only).
    contrastive: bool = False

    # Upload and image limits.
    max_upload_mb: float = 10.0
    min_side: int = 64
    max_side: int = 1333

    frontend_origins: tuple[str, ...] = field(default=("http://localhost:5173", "http://127.0.0.1:5173"))
    frontend_dist: Path = ROOT / "frontend" / "dist"

    @classmethod
    def from_env(cls) -> "Settings":
        return cls(
            model_name=os.getenv("MODEL_NAME", cls.model_name).strip().lower(),
            model_id=os.getenv("MODEL_ID", "").strip(),
            device=os.getenv("DEVICE", cls.device).strip().lower(),
            box_threshold=_env_float("BOX_THRESHOLD", cls.box_threshold),
            text_threshold=_env_float("TEXT_THRESHOLD", cls.text_threshold),
            accept_threshold=_env_float("ACCEPT_THRESHOLD", cls.accept_threshold),
            ambiguity_margin=_env_float("AMBIGUITY_MARGIN", cls.ambiguity_margin),
            ambiguity_iou=_env_float("AMBIGUITY_IOU", cls.ambiguity_iou),
            prompt_template=os.getenv("PROMPT_TEMPLATE", cls.prompt_template).strip(),
            contrastive=os.getenv("CONTRASTIVE", "0").strip().lower() in ("1", "true", "yes", "on"),
            max_upload_mb=_env_float("MAX_UPLOAD_MB", cls.max_upload_mb),
            min_side=_env_int("MIN_SIDE", cls.min_side),
            max_side=_env_int("MAX_SIDE", cls.max_side),
            frontend_origins=_env_list("FRONTEND_ORIGIN", "http://localhost:5173,http://127.0.0.1:5173"),
            frontend_dist=Path(os.getenv("FRONTEND_DIST", str(ROOT / "frontend" / "dist"))),
        )
