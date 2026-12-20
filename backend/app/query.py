"""Query validation and prompt construction.

The user types a free-form description ("find the striped long-sleeve shirt"). Before it reaches the model we:
  1. normalize it (lowercase, single spaces, no trailing punctuation),
  2. strip command words that are not part of the description ("find", "show me", "where is"...),
  3. reject inputs that cannot be a description (empty, too long, no letters),
  4. wrap it in a prompt template. Templates are compared in eval/evaluate.py; the app uses the best one.
"""

from __future__ import annotations

import re

MAX_CHARS = 200
MAX_WORDS = 25

# Longest first, so "show me the" is removed before "show".
COMMAND_PREFIXES = (
    "can you find", "please find", "help me find", "where is", "where's", "show me", "look for",
    "highlight", "locate", "find", "show", "select",
)

TEMPLATES = {
    "raw": "{q}",
    "photo": "a photo of {q}",
    "clothing": "{q}, a clothing item",
}


class QueryError(ValueError):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code
        self.message = message


def normalize(text: str) -> str:
    q = " ".join(text.strip().lower().split())
    q = q.rstrip(" .!?,;:")
    changed = True
    while changed:
        changed = False
        for prefix in COMMAND_PREFIXES:
            if q == prefix:
                return ""
            if q.startswith(prefix + " "):
                q = q[len(prefix) + 1:].strip()
                changed = True
                break
    return q


def validate(text: str | None) -> str:
    """Return the normalized query, or raise QueryError with a code the frontend can explain."""
    if text is None or not text.strip():
        raise QueryError("empty_query", "Please describe the item you are looking for.")
    if len(text) > MAX_CHARS:
        raise QueryError("query_too_long", f"The description is too long. Keep it under {MAX_CHARS} characters.")
    q = normalize(text)
    if not q:
        raise QueryError("empty_query", "Please describe the item, for example 'the striped shirt'.")
    if not re.search(r"[a-z]", q):
        raise QueryError("invalid_query", "The description must contain words, for example 'the black skirt'.")
    if len(q.split()) > MAX_WORDS:
        raise QueryError("query_too_long", f"The description is too long. Keep it under {MAX_WORDS} words.")
    return q


def build_prompt(query: str, template: str = "raw") -> str:
    """Wrap a normalized query in a template. Grounding DINO expects lowercase text ending with a period."""
    if template not in TEMPLATES:
        raise ValueError(f"Unknown prompt template {template!r}. Choose from {sorted(TEMPLATES)}.")
    return TEMPLATES[template].format(q=query).strip() + "."


# Contrastive prompting -----------------------------------------------------------------------------------------
# Grounding DINO always returns its best guess, even when the described item is not in the photo ("the mini skirt"
# on a photo with only a shirt). To catch that, the prompt also names other garment types; each box is then labelled
# with the phrase it matches best, and a box that matches a distractor better than the query is dropped.
# Words in one group are near-synonyms, so a group that the query mentions is never used as a distractor.
GARMENT_GROUPS = {
    "shirt": ("shirt", "shirts", "blouse", "top", "tops", "t-shirt", "tee", "sweater", "sweatshirt", "tank", "hoodie"),
    "jacket": ("jacket", "jackets", "coat", "coats", "cardigan", "vest", "blazer", "cape", "parka"),
    "dress": ("dress", "dresses", "gown", "jumpsuit", "romper"),
    "skirt": ("skirt", "skirts"),
    "pants": ("pants", "trousers", "jeans", "leggings", "joggers"),
    "shorts": ("shorts", "jorts"),
    "shoes": ("shoe", "shoes", "sneakers", "sneaker", "boots", "boot", "heels", "sandals", "loafers"),
    "bag": ("bag", "bags", "purse", "handbag", "backpack", "wallet", "tote"),
    "hat": ("hat", "hats", "cap", "beanie", "headband", "beret"),
    "glasses": ("glasses", "sunglasses", "eyeglasses"),
}


def contrastive_parts(query: str) -> tuple[list[str], list[str]]:
    """Return (query words, distractor phrases). No distractors when the query names no known garment type."""
    words = [w for w in query.replace(",", " ").split() if w not in ("the", "a", "an", "my")]
    mentioned = {g for g, syn in GARMENT_GROUPS.items() if any(w in syn for w in words)}
    if not mentioned:
        return words, []
    return words, [g for g in GARMENT_GROUPS if g not in mentioned]


def build_contrastive_prompt(query: str, template: str = "raw") -> tuple[str, list[str], list[str]]:
    """The query prompt followed by distractor garment names, e.g. 'the mini skirt. shirt. jacket. ...'."""
    words, distractors = contrastive_parts(query)
    prompt = build_prompt(query, template)
    if distractors:
        prompt = prompt + " " + " ".join(d + "." for d in distractors)
    return prompt, words, distractors
