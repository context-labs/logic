"""
Unit tests for core verification functionality.
"""

from unittest.mock import Mock, patch

import numpy as np
import pytest

from verifier.core import ResponseVerifier
from verifier.utils import InvalidLogprobsError, LogProbPair


@pytest.fixture
def mock_verifier():
    """Create a mock verifier without initializing tokenizer."""
    with (
        patch("verifier.core.AutoTokenizer.from_pretrained"),
        patch("verifier.core.AsyncOpenAI"),
    ):
        verifier = ResponseVerifier(
            model_endpoint="http://localhost:8000/v1",
            model_name="test-model",
        )
        # Mock tokenizer methods
        verifier.tokenizer = Mock()
        verifier.tokenizer.unk_token_id = -1
        return verifier


def test_perform_ks_test_with_identical_distributions(mock_verifier):
    """Test KS test with identical distributions (should pass)."""
    verifier = mock_verifier

    # Create pairs with identical logprobs
    pairs = [
        LogProbPair(
            position=i,
            token_id=i,
            token_str=f"token{i}",
            logprob1=-0.5,
            logprob2=-0.5,
            context="test",
        )
        for i in range(20)
    ]

    result = verifier.perform_ks_test(pairs)

    # Identical distributions should have high p-value and low statistic
    assert result.p_value > 0.5
    assert result.statistic < 0.2
    assert result.same_model_probability > 0.7
    assert result.mean_diff == pytest.approx(0.0, abs=1e-6)
    # When all values are identical, correlation is 0 (no variance to correlate)
    assert result.correlation == 0.0 or result.correlation == pytest.approx(1.0, abs=0.01)


def test_perform_ks_test_with_different_distributions(mock_verifier):
    """Test KS test with different distributions (should fail)."""
    verifier = mock_verifier

    # Create pairs with very different logprobs
    pairs = [
        LogProbPair(
            position=i,
            token_id=i,
            token_str=f"token{i}",
            logprob1=-0.5,
            logprob2=-5.0,  # Very different
            context="test",
        )
        for i in range(20)
    ]

    result = verifier.perform_ks_test(pairs)

    # Different distributions should have low p-value
    assert result.p_value < 0.5
    assert result.same_model_probability < 0.7
    assert abs(result.mean_diff) > 4.0  # Should be close to -4.5


def test_perform_ks_test_with_similar_distributions(mock_verifier):
    """Test KS test with similar but not identical distributions."""
    verifier = mock_verifier

    # Create pairs with slightly different logprobs (realistic scenario)
    np.random.seed(42)
    pairs = []
    for i in range(50):
        base_logprob = np.random.uniform(-5, -0.1)
        noise = np.random.normal(0, 0.1)  # Small noise
        pairs.append(
            LogProbPair(
                position=i,
                token_id=i,
                token_str=f"token{i}",
                logprob1=base_logprob,
                logprob2=base_logprob + noise,
                context="test",
            )
        )

    result = verifier.perform_ks_test(pairs)

    # Similar distributions should pass
    assert result.same_model_probability > 0.5
    assert result.correlation > 0.9


def test_perform_ks_test_empty_pairs(mock_verifier):
    """Test KS test with empty pairs list."""
    verifier = mock_verifier

    with pytest.raises(InvalidLogprobsError):
        verifier.perform_ks_test([])


def test_perform_ks_test_single_pair(mock_verifier):
    """Test KS test with single pair (edge case)."""
    verifier = mock_verifier

    pairs = [
        LogProbPair(
            position=0,
            token_id=0,
            token_str="token",
            logprob1=-0.5,
            logprob2=-0.6,
            context="test",
        )
    ]

    result = verifier.perform_ks_test(pairs)
    assert result.n_samples == 1
    assert result.mean_diff == pytest.approx(0.1, abs=1e-6)


def test_perform_ks_test_calculates_all_statistics(mock_verifier):
    """Test that all statistics are calculated correctly."""
    verifier = mock_verifier

    pairs = [
        LogProbPair(
            position=i,
            token_id=i,
            token_str=f"token{i}",
            logprob1=-1.0 - i * 0.1,
            logprob2=-1.1 - i * 0.1,
            context="test",
        )
        for i in range(10)
    ]

    result = verifier.perform_ks_test(pairs)

    # Check all fields are present and valid
    assert isinstance(result.statistic, float)
    assert isinstance(result.p_value, float)
    assert result.n_samples == 10
    assert isinstance(result.mean_diff, float)
    assert isinstance(result.std_diff, float)
    assert isinstance(result.max_abs_diff, float)
    assert isinstance(result.correlation, float)
    assert isinstance(result.correlation_p_value, float)
    assert isinstance(result.same_model_probability, float)

    # Check ranges
    assert 0.0 <= result.p_value <= 1.0
    assert 0.0 <= result.same_model_probability <= 1.0
    assert result.statistic >= 0.0


def test_perform_ks_test_correlation_calculation(mock_verifier):
    """Test correlation calculation in KS test."""
    verifier = mock_verifier

    # Create perfectly correlated pairs
    pairs = [
        LogProbPair(
            position=i,
            token_id=i,
            token_str=f"token{i}",
            logprob1=-i,
            logprob2=-i - 0.1,  # Constant offset
            context="test",
        )
        for i in range(1, 21)
    ]

    result = verifier.perform_ks_test(pairs)

    # Should have very high correlation
    assert result.correlation > 0.99
    assert result.correlation_p_value < 0.01
