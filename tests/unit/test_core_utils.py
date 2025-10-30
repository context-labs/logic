"""
Unit tests for core_utils module.

Tests extracted utility functions for text matching, token alignment,
and probability calculations.
"""

import pytest

from src.utils.core_utils import (
    build_text_candidate_map,
    calculate_same_model_probability,
    clean_text_token,
    compute_text_up_to_position,
    compute_token_char_spans,
    extract_token_id,
    get_nested,
    is_punctuation_only,
    is_whitespace_only,
    make_text_alias_keys,
    soft_match_token,
    text_token_identifier,
)


def test_extract_token_id():
    """Test token ID extraction from string format."""
    assert extract_token_id("token_id:123") == 123
    assert extract_token_id("token_id:0") == 0
    assert extract_token_id("token_id:999999") == 999999

    with pytest.raises(ValueError):
        extract_token_id("invalid")

    with pytest.raises(ValueError):
        extract_token_id("token_id:abc")

    with pytest.raises(ValueError):
        extract_token_id("123")


def test_get_nested():
    """Test nested dictionary/list access."""
    data = {
        "a": {
            "b": {
                "c": 42,
            }
        },
        "list": [1, 2, {"nested": "value"}],
    }

    # Valid paths
    assert get_nested(data, ["a", "b", "c"]) == 42
    assert get_nested(data, ["list", 2, "nested"]) == "value"
    assert get_nested(data, ["list", 0]) == 1

    # Invalid paths
    assert get_nested(data, ["a", "b", "d"]) is None
    assert get_nested(data, ["a", "b", "d"], default="default") == "default"
    assert get_nested(data, ["list", 10]) is None
    assert get_nested(data, ["nonexistent"]) is None

    # Type mismatches
    assert get_nested(data, ["a", "b", "c", "d"]) is None  # c is int, not dict
    assert get_nested(data, ["a", 0]) is None  # a is dict, not list


class TestCleanTextToken:
    """Tests for clean_text_token function."""

    def test_none_input(self):
        """Test that None returns empty string."""
        assert clean_text_token(None) == ""

    def test_non_string_input(self):
        """Test that non-strings are converted to strings."""
        assert clean_text_token(123) == "123"
        assert clean_text_token(True) == "True"

    def test_empty_string(self):
        """Test that empty string remains empty."""
        assert clean_text_token("") == ""

    def test_unicode_normalization(self):
        """Test Unicode NFC normalization."""
        # Composed vs decomposed é
        composed = "café"  # Single character é
        decomposed = "cafe\u0301"  # e + combining acute accent
        assert clean_text_token(composed) == clean_text_token(decomposed)

    def test_line_ending_normalization(self):
        """Test CRLF to LF normalization."""
        assert clean_text_token("hello\r\nworld") == "hello\nworld"
        assert clean_text_token("test\r\n\r\n") == "test\n\n"

    def test_sentencepiece_marker(self):
        """Test SentencePiece ▁ marker normalization."""
        assert clean_text_token("▁hello") == " hello"
        assert clean_text_token("hello▁world") == "hello world"

    def test_gpt2_markers(self):
        """Test GPT-2/GPT-3 Ġ and Ċ markers."""
        assert clean_text_token("ĠHello") == " Hello"
        assert clean_text_token("worldĊnext") == "world\nnext"

    def test_bert_wordpiece_marker(self):
        """Test BERT ## marker removal."""
        assert clean_text_token("##ing") == "ing"
        assert clean_text_token("walk##ing") == "walking"

    def test_bpe_markers(self):
        """Test BPE marker removal."""
        assert clean_text_token("word@@") == "word"
        assert clean_text_token("hello</w>") == "hello"

    def test_combined_normalizations(self):
        """Test multiple normalizations at once."""
        assert clean_text_token("▁café\r\n##ed") == " café\ned"


class TestIsWhitespaceOnly:
    """Tests for is_whitespace_only function."""

    def test_empty_string(self):
        """Test that empty string is whitespace-only."""
        assert is_whitespace_only("")

    def test_single_space(self):
        """Test single space."""
        assert is_whitespace_only(" ")

    def test_multiple_spaces(self):
        """Test multiple spaces."""
        assert is_whitespace_only("   ")

    def test_newline(self):
        """Test newline character."""
        assert is_whitespace_only("\n")

    def test_tab(self):
        """Test tab character."""
        assert is_whitespace_only("\t")

    def test_mixed_whitespace(self):
        """Test mixed whitespace."""
        assert is_whitespace_only(" \n\t  \n")

    def test_non_whitespace(self):
        """Test strings with non-whitespace characters."""
        assert not is_whitespace_only("a")
        assert not is_whitespace_only(" a ")
        assert not is_whitespace_only("hello")


class TestIsPunctuationOnly:
    """Tests for is_punctuation_only function."""

    def test_empty_string(self):
        """Test that empty string is not punctuation-only."""
        assert not is_punctuation_only("")

    def test_whitespace_only(self):
        """Test that whitespace-only is not punctuation-only."""
        assert not is_punctuation_only("   ")

    def test_single_punctuation(self):
        """Test single punctuation marks."""
        assert is_punctuation_only(".")
        assert is_punctuation_only("!")
        assert is_punctuation_only("?")
        assert is_punctuation_only(",")

    def test_multiple_punctuation(self):
        """Test multiple punctuation marks."""
        assert is_punctuation_only("...")
        assert is_punctuation_only("!?")
        assert is_punctuation_only(",;:")

    def test_punctuation_with_whitespace(self):
        """Test punctuation with surrounding whitespace."""
        assert is_punctuation_only(" . ")
        assert is_punctuation_only("  ...  ")

    def test_mixed_content(self):
        """Test strings with non-punctuation characters."""
        assert not is_punctuation_only("hello")
        assert not is_punctuation_only("a.")
        assert not is_punctuation_only(".a")
        assert not is_punctuation_only("hello.")


class TestSoftMatchToken:
    """Tests for soft_match_token function."""

    def test_exact_match(self):
        """Test exact string matches."""
        assert soft_match_token("hello", "hello")
        assert soft_match_token("world", "world")

    def test_empty_strings(self):
        """Test matching with empty strings."""
        assert soft_match_token("", "")
        assert not soft_match_token("hello", "")
        assert not soft_match_token("", "hello")

    def test_whitespace_only_match(self):
        """Test that any whitespace matches any whitespace."""
        assert soft_match_token(" ", "  ")
        assert soft_match_token("\n", "\t")
        assert soft_match_token("  ", "\n\n")

    def test_punctuation_only_match(self):
        """Test that punctuation-only tokens match."""
        assert soft_match_token(".", "!")
        assert soft_match_token("...", "!!!")
        assert soft_match_token(",", ";")

    def test_whitespace_stripping_match(self):
        """Test matching after stripping whitespace."""
        assert soft_match_token(" hello", "hello ")
        assert soft_match_token("  world  ", "world")

    def test_unicode_match(self):
        """Test Unicode normalization in matching."""
        # Composed vs decomposed characters
        assert soft_match_token("café", "cafe\u0301")

    def test_tokenizer_marker_match(self):
        """Test matching across different tokenizer markers."""
        assert soft_match_token("▁hello", " hello")
        assert soft_match_token("Ġworld", " world")

    def test_strict_mode_rejects_prefix_with_punctuation(self):
        """Test that strict mode rejects prefix matches with punctuation remainder."""
        # In strict mode, "hello" should NOT match "hello."
        assert not soft_match_token("hello", "hello.", strict=True)
        assert not soft_match_token("world", "world!", strict=True)

    def test_non_strict_mode_allows_prefix_with_punctuation(self):
        """Test that non-strict mode allows prefix matches with punctuation remainder."""
        # In non-strict mode, "hello" CAN match "hello."
        assert soft_match_token("hello", "hello.", strict=False)
        assert soft_match_token("world", "world!", strict=False)

    def test_strict_mode_allows_whitespace_stripping_match(self):
        """Test that strict mode still allows matches after whitespace stripping (rule #4)."""
        # Rule #4 (whitespace stripping) happens before strict mode check,
        # so "hello" matches "hello " after stripping in both modes
        assert soft_match_token("hello", "hello ", strict=True)

    def test_non_strict_mode_allows_prefix_with_whitespace(self):
        """Test that non-strict mode allows prefix matches with whitespace remainder."""
        assert soft_match_token("hello", "hello ", strict=False)
        assert soft_match_token("world ", "world  ", strict=False)

    def test_no_match_different_words(self):
        """Test that completely different words don't match."""
        assert not soft_match_token("hello", "world")
        assert not soft_match_token("foo", "bar")

    def test_case_sensitive(self):
        """Test that matching is case-sensitive by default."""
        # clean_text_token doesn't lowercase, so these shouldn't match directly
        assert not soft_match_token("Hello", "hello")
        assert not soft_match_token("WORLD", "world")


class TestMakeTextAliasKeys:
    """Tests for make_text_alias_keys function."""

    def test_empty_string(self):
        """Test empty string returns special empty key."""
        assert make_text_alias_keys("") == {"__empty__"}

    def test_simple_word(self):
        """Test simple word generates expected aliases."""
        keys = make_text_alias_keys("hello")
        assert "text::hello" in keys
        assert "strip::hello" in keys
        assert "lower::hello" in keys
        assert "compact::hello" in keys

    def test_word_with_spaces(self):
        """Test word with spaces generates correct aliases."""
        keys = make_text_alias_keys(" hello ")
        assert "text:: hello " in keys
        assert "strip::hello" in keys
        assert "lower::hello" in keys
        assert "compact::hello" in keys

    def test_word_with_internal_spaces(self):
        """Test multi-word string."""
        keys = make_text_alias_keys("hello world")
        assert "text::hello world" in keys
        assert "strip::hello world" in keys
        assert "lower::hello world" in keys
        assert "compact::helloworld" in keys

    def test_whitespace_only(self):
        """Test whitespace-only generates special key."""
        keys = make_text_alias_keys("  ")
        assert any(k.startswith("whitespace::") for k in keys)

    def test_punctuation_only(self):
        """Test punctuation-only generates special key."""
        keys = make_text_alias_keys("...")
        assert "punct::..." in keys


class TestTextTokenIdentifier:
    """Tests for text_token_identifier function."""

    def test_deterministic(self):
        """Test that same input always produces same output."""
        id1 = text_token_identifier("hello")
        id2 = text_token_identifier("hello")
        assert id1 == id2

    def test_negative_values(self):
        """Test that all identifiers are negative."""
        assert text_token_identifier("hello") < 0
        assert text_token_identifier("world") < 0
        assert text_token_identifier("") < 0

    def test_different_inputs_different_outputs(self):
        """Test that different inputs produce different outputs."""
        id1 = text_token_identifier("hello")
        id2 = text_token_identifier("world")
        assert id1 != id2

    def test_normalized_inputs_same_output(self):
        """Test that normalized equivalent inputs produce same output."""
        # These should normalize to the same thing
        id1 = text_token_identifier("▁hello")
        id2 = text_token_identifier(" hello")
        assert id1 == id2


class TestBuildTextCandidateMap:
    """Tests for build_text_candidate_map function."""

    def test_empty_list(self):
        """Test empty candidate list."""
        result = build_text_candidate_map([])
        assert result == {}

    def test_single_candidate(self):
        """Test single candidate."""
        candidates = [("hello", -2.5)]
        result = build_text_candidate_map(candidates)

        assert len(result) > 0
        # Should have the primary key at minimum
        assert "hello" in result or any("hello" in str(k) for k in result)

    def test_multiple_candidates(self):
        """Test multiple candidates."""
        candidates = [("hello", -2.5), ("world", -3.0)]
        result = build_text_candidate_map(candidates)

        assert len(result) > 0

    def test_none_token_skipped(self):
        """Test that None tokens are skipped."""
        candidates = [(None, -2.5), ("hello", -3.0)]
        result = build_text_candidate_map(candidates)

        # Should only have entries for "hello"
        assert all("hello" in str(v.get("token", "")) for v in result.values() if v.get("token"))

    def test_none_logprob_skipped(self):
        """Test that None logprobs are skipped."""
        candidates = [("hello", None), ("world", -3.0)]
        result = build_text_candidate_map(candidates)

        # Should only have entries for "world"
        assert all(v.get("logprob") is not None for v in result.values())

    def test_higher_logprob_wins(self):
        """Test that higher logprob overwrites lower for same key."""
        candidates = [("hello", -5.0), (" hello", -2.0)]  # Same after normalization
        result = build_text_candidate_map(candidates)

        # The entry with -2.0 should win
        # Find any entry that represents "hello"
        hello_entries = [v for v in result.values() if "hello" in v.get("clean", "")]
        if hello_entries:
            assert max(v["logprob"] for v in hello_entries) == -2.0


class TestComputeTokenCharSpans:
    """Tests for compute_token_char_spans function."""

    def test_simple_tokens(self):
        """Test simple token alignment."""
        tokens = ["Hello", " ", "world"]
        response_text = "Hello world"
        spans, mismatches = compute_token_char_spans(tokens, response_text)

        assert len(spans) == 3
        assert spans[0] == (0, 5)  # "Hello"
        assert spans[1] == (5, 6)  # " "
        assert spans[2] == (6, 11)  # "world"
        assert len(mismatches) == 0

    def test_empty_token(self):
        """Test handling of empty tokens."""
        tokens = ["Hello", "", "world"]
        response_text = "Helloworld"
        spans, mismatches = compute_token_char_spans(tokens, response_text)

        assert len(spans) == 3
        # Empty token should have zero-width span
        assert spans[1][0] == spans[1][1]

    def test_duplicate_tokens(self):
        """Test handling of duplicate consecutive tokens."""
        tokens = ["Hello", "Hello", "world"]
        response_text = "Hello world"
        spans, mismatches = compute_token_char_spans(tokens, response_text)

        assert len(spans) == 3
        # Second "Hello" should be treated as duplicate
        assert 1 in mismatches or 2 in mismatches

    def test_token_not_found(self):
        """Test handling when token not found in text."""
        tokens = ["Hello", "missing", "world"]
        response_text = "Hello world"
        spans, mismatches = compute_token_char_spans(tokens, response_text)

        assert len(spans) == 3
        assert 1 in mismatches  # "missing" should be in mismatches

    def test_tokens_with_whitespace(self):
        """Test tokens with leading/trailing whitespace."""
        tokens = ["Hello", " world"]
        response_text = "Hello world"
        spans, mismatches = compute_token_char_spans(tokens, response_text)

        assert len(spans) == 2
        assert spans[0] == (0, 5)
        assert spans[1] == (5, 11)

    def test_empty_response_text(self):
        """Test with empty response text."""
        tokens = ["Hello"]
        response_text = ""
        spans, mismatches = compute_token_char_spans(tokens, response_text)

        assert len(spans) == 1
        assert 0 in mismatches

    def test_response_text_shorter_than_tokens(self):
        """Test when response text is shorter than expected."""
        tokens = ["Hello", " ", "world", "!"]
        response_text = "Hello"
        spans, mismatches = compute_token_char_spans(tokens, response_text)

        assert len(spans) == 4
        # Later tokens should be in mismatches
        assert len(mismatches) > 0

    def test_special_characters(self):
        """Test with special characters."""
        tokens = ["Hello", "\n", "world"]
        response_text = "Hello\nworld"
        spans, mismatches = compute_token_char_spans(tokens, response_text)

        assert len(spans) == 3
        assert spans[1] == (5, 6)  # "\n"


class TestCalculateSameModelProbability:
    """Tests for calculate_same_model_probability function."""

    def test_high_p_value(self):
        """Test that high p-value gives high probability."""
        # p-value = 1.0 should give probability close to 1.0
        prob = calculate_same_model_probability(1.0)
        assert prob > 0.99
        assert prob <= 1.0

    def test_low_p_value(self):
        """Test that low p-value gives low probability."""
        # p-value = 0.0 should give probability close to 0.0
        prob = calculate_same_model_probability(0.0)
        assert prob < 0.01
        assert prob >= 0.0

    def test_threshold_p_value(self):
        """Test that threshold p-value gives ~0.5 probability."""
        # p-value = 0.5 should give probability close to 0.5
        prob = calculate_same_model_probability(0.5)
        assert 0.45 < prob < 0.55

    def test_monotonic_increase(self):
        """Test that probability increases with p-value."""
        prob1 = calculate_same_model_probability(0.2)
        prob2 = calculate_same_model_probability(0.5)
        prob3 = calculate_same_model_probability(0.8)

        assert prob1 < prob2 < prob3

    def test_boundary_values(self):
        """Test boundary p-values."""
        # Test at boundaries
        prob_0 = calculate_same_model_probability(0.0)
        prob_1 = calculate_same_model_probability(1.0)

        assert 0.0 <= prob_0 <= 1.0
        assert 0.0 <= prob_1 <= 1.0

    def test_typical_pass_value(self):
        """Test typical 'pass' p-value (> 0.7)."""
        prob = calculate_same_model_probability(0.8)
        assert prob > 0.9  # Should indicate high confidence

    def test_typical_fail_value(self):
        """Test typical 'fail' p-value (< 0.3)."""
        prob = calculate_same_model_probability(0.2)
        assert prob < 0.1  # Should indicate low confidence

    def test_uncertain_range(self):
        """Test uncertain p-value range (0.3 - 0.7)."""
        prob1 = calculate_same_model_probability(0.3)
        prob2 = calculate_same_model_probability(0.7)

        # Should be in uncertain range
        assert 0.1 < prob1 < 0.9
        assert 0.1 < prob2 < 0.9


class TestComputeTextUpToPosition:
    """Tests for compute_text_up_to_position function."""

    def test_with_response_content_and_char_spans(self):
        """Test normal case with both response_content and token_char_spans."""
        response_content = "Hello world! This is a test."
        assistant_tokens = ["Hello", " world"]
        token_char_spans = [(0, 5), (5, 11), (11, 12), (12, 13)]
        position = 2

        result = compute_text_up_to_position(
            position=position,
            assistant_message_tokens=assistant_tokens,
            response_content=response_content,
            token_char_spans=token_char_spans,
        )

        # Should extract up to position 2, which starts at char index 11
        assert result == "Hello world"

    def test_with_response_content_no_char_spans(self):
        """Test fallback when token_char_spans is not available."""
        response_content = "Hello world test"
        assistant_tokens = ["Hello", " world"]
        position = 2

        result = compute_text_up_to_position(
            position=position,
            assistant_message_tokens=assistant_tokens,
            response_content=response_content,
            token_char_spans=None,
        )

        # Should reconstruct text from tokens and use that length
        # "Hello" + " world" = 11 chars, so extract first 11 chars
        assert result == "Hello world"

    def test_char_position_exceeds_content_length(self, caplog):
        """Test fallback when char_position exceeds response_content length."""
        response_content = "Short"
        # assistant_message_tokens contains tokens up to (not including) position
        assistant_tokens = ["This", " is", " a", " very", " long"]
        # Char spans that go beyond content length
        token_char_spans = [(0, 4), (4, 7), (7, 10), (10, 20), (20, 30), (30, 40)]
        position = 5

        result = compute_text_up_to_position(
            position=position,
            assistant_message_tokens=assistant_tokens,
            response_content=response_content,
            token_char_spans=token_char_spans,
        )

        # Should fall back to joining tokens
        assert result == "This is a very long"
        # Should log a warning
        assert "exceeds content length" in caplog.text

    def test_without_response_content(self):
        """Test simple token joining when no response_content provided."""
        assistant_tokens = ["Hello", " ", "world", "!"]
        position = 2

        result = compute_text_up_to_position(
            position=position,
            assistant_message_tokens=assistant_tokens,
            response_content=None,
            token_char_spans=None,
        )

        # Should simply join the tokens
        assert result == "Hello world!"

    def test_empty_tokens(self):
        """Test with empty token list."""
        result = compute_text_up_to_position(
            position=0,
            assistant_message_tokens=[],
            response_content="Some content",
            token_char_spans=[],
        )

        # Should return empty string for position 0 with empty tokens
        assert result == ""

    def test_position_zero_with_content(self):
        """Test position 0 returns content up to first token."""
        response_content = "Hello world"
        assistant_tokens = []
        token_char_spans = [(0, 5), (5, 11)]
        position = 0

        result = compute_text_up_to_position(
            position=position,
            assistant_message_tokens=assistant_tokens,
            response_content=response_content,
            token_char_spans=token_char_spans,
        )

        # Position 0 should return empty string (nothing before first token)
        assert result == ""

    def test_position_out_of_span_range(self):
        """Test when position exceeds token_char_spans length."""
        response_content = "Hello world test"
        assistant_tokens = ["Hello", " world", " test"]
        token_char_spans = [(0, 5), (5, 11)]  # Only 2 spans for 3 tokens
        position = 3  # Beyond spans

        result = compute_text_up_to_position(
            position=position,
            assistant_message_tokens=assistant_tokens,
            response_content=response_content,
            token_char_spans=token_char_spans,
        )

        # Should fall back to reconstructed text
        assert result == "Hello world test"

    def test_with_whitespace_tokens(self):
        """Test handling of whitespace-only tokens."""
        response_content = "A  B  C"
        assistant_tokens = ["A", "  ", "B"]
        token_char_spans = [(0, 1), (1, 3), (3, 4), (4, 6), (6, 7)]
        position = 3

        result = compute_text_up_to_position(
            position=position,
            assistant_message_tokens=assistant_tokens,
            response_content=response_content,
            token_char_spans=token_char_spans,
        )

        # Should extract up to position 3
        assert result == "A  B"

    def test_with_unicode_content(self):
        """Test handling of unicode characters."""
        response_content = "Hello 世界! 🌍"
        assistant_tokens = ["Hello", " 世界"]
        token_char_spans = [(0, 5), (5, 8), (8, 9), (9, 10), (10, 11)]
        position = 2

        result = compute_text_up_to_position(
            position=position,
            assistant_message_tokens=assistant_tokens,
            response_content=response_content,
            token_char_spans=token_char_spans,
        )

        # Should correctly handle unicode
        assert result == "Hello 世界"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
