import pytest

from app.query import QueryError, build_prompt, normalize, validate


@pytest.mark.parametrize(
    "raw, expected",
    [
        ("The Striped Shirt", "the striped shirt"),
        ("  find   the black skirt. ", "the black skirt"),
        ("Show me the long dress!", "the long dress"),
        ("can you find the jacket?", "the jacket"),
        ("where is my bag", "my bag"),
        ("findings shirt", "findings shirt"),  # prefix only removed as a whole word
    ],
)
def test_normalize(raw, expected):
    assert normalize(raw) == expected


@pytest.mark.parametrize(
    "raw, code",
    [
        ("", "empty_query"),
        ("   ", "empty_query"),
        (None, "empty_query"),
        ("find", "empty_query"),
        ("1234 !!", "invalid_query"),
        ("x" * 201, "query_too_long"),
        ("word " * 30, "query_too_long"),
    ],
)
def test_validate_rejects(raw, code):
    with pytest.raises(QueryError) as e:
        validate(raw)
    assert e.value.code == code


def test_build_prompt_templates():
    assert build_prompt("the red skirt") == "the red skirt."
    assert build_prompt("the red skirt", "photo") == "a photo of the red skirt."
    with pytest.raises(ValueError):
        build_prompt("x", "nope")


def test_contrastive_prompt_skips_the_query_group():
    from app.query import build_contrastive_prompt

    prompt, words, distractors = build_contrastive_prompt("the mini skirt")
    assert prompt.startswith("the mini skirt. ")
    assert "skirt" not in distractors and "shirt" in distractors
    assert words == ["mini", "skirt"]
    # Synonyms share a group: "jeans" removes "pants", "top" removes "shirt".
    assert "pants" not in build_contrastive_prompt("the blue jeans")[2]
    assert "shirt" not in build_contrastive_prompt("the top")[2]


def test_contrastive_prompt_off_for_unknown_garments():
    from app.query import build_contrastive_prompt

    prompt, _, distractors = build_contrastive_prompt("the leather belt")
    assert distractors == [] and prompt == "the leather belt."
