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
