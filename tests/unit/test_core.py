"""
Unit tests for core verification functionality.
"""

from unittest.mock import AsyncMock, Mock, patch

import numpy as np
import pytest

from src.core import ResponseVerifier
from src.utils.models import InvalidLogprobsError, LogProbPair


@pytest.fixture
def mock_verifier():
    """Create a mock verifier without initializing tokenizer."""
    with (
        patch("src.core.AutoTokenizer.from_pretrained"),
        patch("src.core.AsyncOpenAI"),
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


@pytest.mark.asyncio
async def test_sample_logprobs_roundtrip_compression(mock_verifier):
    """Ensure verification uses compressed/decompressed logprobs."""
    verifier = mock_verifier
    verifier.tokenizer.convert_ids_to_tokens.side_effect = lambda ids: [f"tok{ids[0]}"]

    logprobs = {
        "content": [
            {
                "token": "token_id:101",
                "token_id": 101,
                "logprob": -0.123456,
                "top_logprobs": [
                    {"token": "token_id:101", "token_id": 101, "logprob": -0.123456},
                    {"token": "token_id:102", "token_id": 102, "logprob": -0.223456},
                ],
            },
            {
                "token": "token_id:104",
                "token_id": 104,
                "logprob": -0.456789,
                "top_logprobs": [
                    {"token": "token_id:104", "token_id": 104, "logprob": -0.456789},
                    {"token": "token_id:102", "token_id": 102, "logprob": -0.987654},
                ],
            },
        ]
    }

    request = {"messages": [{"role": "user", "content": "Hi"}]}

    verifier.extract_tokens_from_logprobs = AsyncMock(return_value=(["A", "B"], [101, 104]))

    async def fake_predict(
        messages,
        extracted_tokens,
        extracted_ids,
        pos,
        use_text,
        response_text,
        token_char_spans,
    ):
        assert pos == 1
        assert use_text is False
        assert response_text is None
        assert token_char_spans is None
        return [104, 102], [-0.222, -0.5], ["tok104", "tok102"]

    verifier.predict_next_token_logprobs = AsyncMock(side_effect=fake_predict)

    pairs = await verifier.sample_logprobs(
        request=request,
        logprobs=logprobs,
        n_samples=1,
        min_verifiable_positions=1,
    )

    assert len(pairs) >= 1
    target_pair = next((p for p in pairs if p.token_id == 104), None)
    assert target_pair is not None
    assert target_pair.token_str == "tok104"
    assert target_pair.logprob1 == pytest.approx(-0.457, abs=1e-3)
    assert target_pair.logprob2 == pytest.approx(-0.222, abs=1e-9)


@pytest.mark.asyncio
async def test_sample_logprobs_text_matching(mock_verifier):
    """Ensure text-only matching produces logprob pairs."""
    verifier = mock_verifier
    verifier.text_only_matching = True

    logprobs = {
        "content": [
            {
                "token": "Hello",
                "logprob": -0.1,
                "top_logprobs": [
                    {"token": "Hello", "logprob": -0.1},
                    {"token": "Hi", "logprob": -0.5},
                ],
            },
            {
                "token": " world",
                "logprob": -0.2,
                "top_logprobs": [
                    {"token": " world", "logprob": -0.2},
                    {"token": " there", "logprob": -0.7},
                ],
            },
        ]
    }

    request = {"messages": [{"role": "user", "content": "Hi"}]}

    verifier.extract_tokens_from_logprobs = AsyncMock(return_value=(["Hello", " world"], [-1, -1]))

    async def fake_predict(
        messages,
        extracted_tokens,
        extracted_ids,
        pos,
        use_text,
        response_text,
        token_char_spans,
    ):
        assert use_text is True
        assert pos == 1
        assert token_char_spans == [(0, 5), (5, 11)]
        return ([-1, -1], [-0.25, -0.8], [" world", " there"])

    verifier.predict_next_token_logprobs = AsyncMock(side_effect=fake_predict)

    pairs = await verifier.sample_logprobs(
        request=request,
        logprobs=logprobs,
        n_samples=1,
        min_verifiable_positions=1,
        response_content="Hello world",
    )

    assert len(pairs) >= 2

    world_pair = next((p for p in pairs if p.token_str == " world"), None)
    there_pair = next((p for p in pairs if p.token_str == " there"), None)

    assert world_pair is not None
    assert there_pair is not None

    assert world_pair.token_id < 0
    assert there_pair.token_id < 0

    assert world_pair.logprob1 == pytest.approx(-0.2, abs=1e-6)
    assert world_pair.logprob2 == pytest.approx(-0.25, abs=1e-9)

    assert there_pair.logprob1 == pytest.approx(-0.7, abs=1e-6)
    assert there_pair.logprob2 == pytest.approx(-0.8, abs=1e-9)
