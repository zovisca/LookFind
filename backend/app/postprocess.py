"""Turn raw model candidates into one answer: found, ambiguous or not found.

Visual grounding should return ONE region for a referring expression, but open-vocabulary models return many
scored boxes. The rules below are where most of the application logic lives:

  1. clip boxes to the image, drop degenerate ones (near-zero area),
  2. drop boxes that cover almost the whole image (the model often answers "the whole person/photo"),
  3. merge duplicates with class-agnostic NMS,
  4. best box below accept_threshold            -> "not_found"
  5. a second box scores within ambiguity_margin
     of the best AND does not overlap it          -> "ambiguous" (both are shown, the user can refine the query)
  6. otherwise                                    -> "found"
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

from .boxes import Candidate, area, clip, iou

MIN_AREA_FRACTION = 0.0005   # smaller than ~0.05% of the image is noise
MAX_AREA_FRACTION = 0.90     # larger than 90% of the image is "everything", not an item
NMS_IOU = 0.70
MAX_ALTERNATIVES = 3


@dataclass
class Selection:
    status: str  # "found" | "ambiguous" | "not_found"
    best: Candidate | None
    alternatives: list[Candidate] = field(default_factory=list)


def clean(candidates: Sequence[Candidate], width: int, height: int) -> list[Candidate]:
    img_area = float(width * height)
    out = []
    for c in candidates:
        b = clip(c.box, width, height)
        frac = area(b) / img_area if img_area else 0.0
        if frac < MIN_AREA_FRACTION or frac > MAX_AREA_FRACTION:
            continue
        out.append(Candidate(b, float(c.score), c.label))
    return nms(out, NMS_IOU)


def nms(candidates: Sequence[Candidate], iou_thr: float) -> list[Candidate]:
    kept: list[Candidate] = []
    for c in sorted(candidates, key=lambda c: c.score, reverse=True):
        if all(iou(c.box, k.box) < iou_thr for k in kept):
            kept.append(c)
    return kept


def select(
    candidates: Sequence[Candidate],
    width: int,
    height: int,
    accept_threshold: float,
    ambiguity_margin: float,
    ambiguity_iou: float,
) -> Selection:
    ranked = clean(candidates, width, height)
    if not ranked or ranked[0].score < accept_threshold:
        # Still return the top boxes so the UI can show "closest guesses".
        return Selection("not_found", None, ranked[:MAX_ALTERNATIVES])
    best, rest = ranked[0], ranked[1:]
    rivals = [
        c for c in rest
        if c.score >= accept_threshold
        and best.score - c.score <= ambiguity_margin
        and iou(best.box, c.box) < ambiguity_iou
    ]
    status = "ambiguous" if rivals else "found"
    alternatives = (rivals + [c for c in rest if c not in rivals])[:MAX_ALTERNATIVES]
    return Selection(status, best, alternatives)


def filter_contrastive(
    candidates: Sequence[Candidate], query_words: Sequence[str], distractors: Sequence[str]
) -> list[Candidate]:
    """Keep only boxes whose label (the prompt words the model matched) leans to the query, not to a distractor.

    The label is the set of prompt tokens above the text threshold, e.g. 'mini skirt' or 'shirt'. A box is kept
    when its label contains at least as many query words as distractor words.
    """
    if not distractors:
        return list(candidates)
    q, d = set(query_words), set(distractors)
    kept = []
    for c in candidates:
        tokens = c.label.lower().replace(".", " ").split()
        q_hits = sum(t in q for t in tokens)
        d_hits = sum(t in d for t in tokens)
        if q_hits > 0 and q_hits >= d_hits:
            kept.append(c)
    return kept


def top1(candidates: Sequence[Candidate], width: int, height: int) -> Candidate | None:
    """The single answer used by the evaluation (no acceptance threshold, same cleaning as the app)."""
    ranked = clean(candidates, width, height)
    return ranked[0] if ranked else None
