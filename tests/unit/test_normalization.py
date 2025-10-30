"""
Unit tests for text normalization helpers used in text-based verification.
"""

import pytest

from src.utils.core_utils import (
    build_text_candidate_map,
    clean_text_token,
    compute_token_char_spans,
    soft_match_token,
    text_token_identifier,
)


@pytest.mark.parametrize(
    ("token", "expected"),
    [
        (None, ""),
        ("", ""),
        ("Hello", "Hello"),
        ("Ġhello", " hello"),
        ("▁world", " world"),
        ("Ċ", "\n"),
        ("ĠLineĊbreak", " Line\nbreak"),
        ("▁multiĊline", " multi\nline"),
    ],
)
def test_clean_text_token_normalizes_markers(token, expected):
    """Markers from different tokenizers should normalize to their surface characters."""
    assert clean_text_token(token) == expected


@pytest.mark.parametrize(
    ("candidate", "gold"),
    [
        (" ", "▁"),
        ("▁", " "),
        ("Ċ", "\n"),
        ("\n", "Ċ"),
        ("!!", "!!"),
        (" #", "#"),
        ("Hello", "Hello"),
    ],
)
def test_soft_match_token_handles_equivalent_tokens(candidate, gold):
    """Soft matching treats whitespace, punctuation, and identical tokens as equivalent."""
    assert soft_match_token(candidate, gold)


def test_soft_match_token_rejects_different_tokens():
    """Soft matching should not equate unrelated tokens."""
    assert not soft_match_token("Hello", "World")


def test_build_text_candidate_map_prefers_highest_logprob():
    """Alias map should retain the highest probability variant for each alias key."""
    candidates = [
        ("Ġhello", -0.8),
        (" hello", -0.3),
        ("Hello", -1.0),
    ]
    alias_map = build_text_candidate_map(candidates)

    # lower::hello and strip::hello should use the highest logprob (closest to zero)
    assert alias_map["lower::hello"]["logprob"] == pytest.approx(-0.3, abs=1e-9)
    assert alias_map["strip::hello"]["logprob"] == pytest.approx(-0.3, abs=1e-9)

    # Primary key preserves leading whitespace variant
    primary_key = clean_text_token(" hello")
    assert alias_map[primary_key]["logprob"] == pytest.approx(-0.3, abs=1e-9)


def test_text_token_identifier_is_deterministic_and_negative():
    """Text token identifiers should be deterministic negative integers."""
    token = "Hello world"
    token_id_1 = text_token_identifier(token)
    token_id_2 = text_token_identifier(token)
    other_token_id = text_token_identifier("Different")

    assert token_id_1 == token_id_2
    assert token_id_1 != other_token_id
    assert token_id_1 < 0
    assert other_token_id < 0


def test_compute_token_char_spans_handles_duplicates():
    """Duplicate tokens should reuse the previous span and report mismatches."""
    tokens = ["Hello", " world", " world"]
    spans, mismatches = compute_token_char_spans(tokens, "Hello world")

    assert spans == [(0, 5), (5, 11), (5, 11)]
    assert mismatches == [2]
