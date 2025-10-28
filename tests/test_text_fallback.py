#!/usr/bin/env python3
"""
Unit test for text-based fallback verification.

This test verifies that the text-based fallback works when token IDs are not available.
"""

import asyncio
import json
from pathlib import Path

import pytest


def test_extract_tokens_text_fallback():
    """Test that extract_tokens_from_logprobs works with text-only data."""
    from src.core import ResponseVerifier

    # Mock logprobs data without token IDs (like OpenRouter)
    logprobs_without_ids = {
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
                    {"token": " there", "logprob": -0.6},
                ],
            },
        ]
    }

    # Create a verifier instance (it needs a model, but we won't use the client)
    # Use Qwen2 which is open and doesn't require authentication
    verifier = ResponseVerifier(
        model_endpoint="http://localhost:8000/v1",
        model_name="Qwen/Qwen2-1.5B-Instruct",
        api_key="dummy",
    )

    # Test without text fallback (should get empty results)
    tokens, token_ids = asyncio.run(
        verifier.extract_tokens_from_logprobs(logprobs_without_ids, text_only_fallback=False)
    )
    assert len(tokens) == 0, "Should get no tokens without text fallback"
    assert len(token_ids) == 0, "Should get no token IDs without text fallback"

    # Test with text fallback (should extract tokens)
    tokens, token_ids = asyncio.run(
        verifier.extract_tokens_from_logprobs(logprobs_without_ids, text_only_fallback=True)
    )
    assert len(tokens) == 2, "Should extract 2 tokens with text fallback"
    assert tokens[0] == "Hello", "First token should be 'Hello'"
    assert tokens[1] == " world", "Second token should be ' world'"
    assert all(tid == -1 for tid in token_ids), "All token IDs should be -1 (sentinel value)"


def test_extract_tokens_with_ids():
    """Test that extract_tokens_from_logprobs works with token IDs."""
    from src.core import ResponseVerifier

    # Mock logprobs data WITH token IDs
    logprobs_with_ids = {
        "content": [
            {
                "token": "Hello",
                "token_id": 9906,
                "logprob": -0.1,
                "top_logprobs": [
                    {"token": "Hello", "token_id": 9906, "logprob": -0.1},
                    {"token": "Hi", "token_id": 13347, "logprob": -0.5},
                ],
            },
            {
                "token": " world",
                "token_id": 1917,
                "logprob": -0.2,
                "top_logprobs": [
                    {"token": " world", "token_id": 1917, "logprob": -0.2},
                    {"token": " there", "token_id": 1070, "logprob": -0.6},
                ],
            },
        ]
    }

    # Create a verifier instance
    # Use Qwen2 which is open and doesn't require authentication
    verifier = ResponseVerifier(
        model_endpoint="http://localhost:8000/v1",
        model_name="Qwen/Qwen2-1.5B-Instruct",
        api_key="dummy",
    )

    # Test without text fallback (should work with token IDs)
    tokens, token_ids = asyncio.run(
        verifier.extract_tokens_from_logprobs(logprobs_with_ids, text_only_fallback=False)
    )
    assert len(tokens) == 2, "Should extract 2 tokens"
    assert len(token_ids) == 2, "Should extract 2 token IDs"
    assert token_ids[0] == 9906, "First token ID should be 9906"
    assert token_ids[1] == 1917, "Second token ID should be 1917"


def test_logprobs_structure():
    """Test that we can properly detect when token IDs are missing."""
    # Mock response without token IDs (OpenRouter-style)
    openrouter_style = {
        "content": [
            {
                "token": "The",
                "logprob": -0.05,
                "top_logprobs": [
                    {"token": "The", "logprob": -0.05},
                    {"token": "A", "logprob": -3.2},
                ],
            }
        ]
    }

    # Check that token_id field is missing
    assert "token_id" not in openrouter_style["content"][0]
    for top_lp in openrouter_style["content"][0]["top_logprobs"]:
        assert "token_id" not in top_lp

    # Mock response with token IDs (vLLM-style)
    vllm_style = {
        "content": [
            {
                "token": "The",
                "token_id": 791,
                "logprob": -0.05,
                "top_logprobs": [
                    {"token": "The", "token_id": 791, "logprob": -0.05},
                    {"token": "A", "token_id": 32, "logprob": -3.2},
                ],
            }
        ]
    }

    # Check that token_id field is present
    assert "token_id" in vllm_style["content"][0]
    assert vllm_style["content"][0]["token_id"] == 791


if __name__ == "__main__":
    print("Running text-based fallback tests...")
    test_extract_tokens_text_fallback()
    print("✓ Text fallback extraction test passed")

    test_extract_tokens_with_ids()
    print("✓ Token ID extraction test passed")

    test_logprobs_structure()
    print("✓ Logprobs structure test passed")

    print("\nAll tests passed!")
