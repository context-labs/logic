"""
Unit tests for utility functions.
"""

import pytest

from verifier.utils import (
    InvalidLogprobsError,
    KSTestResult,
    LogProbPair,
    extract_token_id,
    get_nested,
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


def test_logprob_pair_creation():
    """Test LogProbPair dataclass."""
    pair = LogProbPair(
        position=5,
        token_id=123,
        token_str="hello",
        logprob1=-0.5,
        logprob2=-0.6,
        context="test context",
    )

    assert pair.position == 5
    assert pair.token_id == 123
    assert pair.token_str == "hello"
    assert pair.logprob1 == -0.5
    assert pair.logprob2 == -0.6
    assert pair.context == "test context"


def test_ks_test_result_creation():
    """Test KSTestResult dataclass."""
    result = KSTestResult(
        statistic=0.1,
        p_value=0.8,
        n_samples=20,
        mean_diff=0.01,
        std_diff=0.05,
        max_abs_diff=0.15,
        correlation=0.95,
        correlation_p_value=0.001,
        same_model_probability=0.92,
    )

    assert result.statistic == 0.1
    assert result.p_value == 0.8
    assert result.same_model_probability == 0.92


def test_ks_test_result_interpret():
    """Test interpretation of KS test results."""
    # High confidence pass
    result = KSTestResult(
        statistic=0.1,
        p_value=0.9,
        n_samples=20,
        mean_diff=0.01,
        std_diff=0.05,
        max_abs_diff=0.1,
        correlation=0.95,
        correlation_p_value=0.001,
        same_model_probability=0.95,
    )
    interpretation = result.interpret()
    assert "PASS" in interpretation
    assert "high" in interpretation.lower()

    # Uncertain
    result_uncertain = KSTestResult(
        statistic=0.3,
        p_value=0.5,
        n_samples=10,
        mean_diff=0.1,
        std_diff=0.2,
        max_abs_diff=0.5,
        correlation=0.5,
        correlation_p_value=0.1,
        same_model_probability=0.5,
    )
    interpretation = result_uncertain.interpret()
    assert "UNCERTAIN" in interpretation
    assert "Cannot determine" in interpretation

    # Fail
    result_fail = KSTestResult(
        statistic=0.8,
        p_value=0.01,
        n_samples=20,
        mean_diff=1.0,
        std_diff=0.5,
        max_abs_diff=2.0,
        correlation=0.1,
        correlation_p_value=0.8,
        same_model_probability=0.05,
    )
    interpretation = result_fail.interpret()
    assert "FAIL" in interpretation
    assert "different models" in interpretation.lower()


def test_invalid_logprobs_error():
    """Test InvalidLogprobsError exception."""
    with pytest.raises(InvalidLogprobsError):
        raise InvalidLogprobsError("Test error message")

    try:
        raise InvalidLogprobsError("Test error")
    except InvalidLogprobsError as e:
        assert str(e) == "Test error"
