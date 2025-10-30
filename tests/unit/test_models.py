"""
Unit tests for utility functions.
"""

import pytest

from src.utils.models import (
    InvalidLogprobsError,
    KSTestResult,
    LogProbPair,
)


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
