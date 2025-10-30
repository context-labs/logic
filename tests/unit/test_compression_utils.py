"""
Unit tests for logprob compression utilities.
"""

from __future__ import annotations

import pytest

from src.utils.compression_utils import (
    LogprobsDict,
    LogprobsWithIdsDict,
    compress_logprobs,
    decompress_logprobs,
    decompress_logprobs_pairs,
    parse_token_id_from_logprobs_token_string,
)


def _assert_logprobs_with_precision(
    actual: LogprobsWithIdsDict,
    expected: LogprobsWithIdsDict,
    precision: int,
) -> None:
    tolerance = 0.5 * 10 ** (-precision)
    assert len(actual["content"]) == len(expected["content"])
    for actual_item, expected_item in zip(actual["content"], expected["content"], strict=False):
        assert actual_item["token_id"] == expected_item["token_id"]
        assert abs(actual_item["logprob"] - expected_item["logprob"]) <= tolerance
        assert len(actual_item["top_logprobs"]) == len(expected_item["top_logprobs"])
        for act_top, exp_top in zip(
            actual_item["top_logprobs"], expected_item["top_logprobs"], strict=False
        ):
            assert act_top["token_id"] == exp_top["token_id"]
            assert abs(act_top["logprob"] - exp_top["logprob"]) <= tolerance


def test_parse_token_id_from_logprobs_token_string() -> None:
    assert parse_token_id_from_logprobs_token_string("token_id:101") == 101
    assert parse_token_id_from_logprobs_token_string("token_id:-1") == -1
    assert parse_token_id_from_logprobs_token_string("invalid") == -1
    assert parse_token_id_from_logprobs_token_string(123) == -1  # type: ignore[arg-type]


def test_logprobs_round_trip_with_precision() -> None:
    logprobs: LogprobsDict = {
        "content": [
            {
                "token": "token_id:101",
                "logprob": -0.123456789123,
                "top_logprobs": [
                    {"token": "token_id:101", "logprob": -0.123456789123},
                    {"token": "token_id:102", "logprob": -0.345378912345},
                    {"token": "token_id:103", "logprob": -1.234367},
                ],
            },
            {
                "token": "token_id:104",
                "logprob": -0.456489123,
                "top_logprobs": [
                    {"token": "token_id:104", "logprob": -0.456489123},
                    {"token": "token_id:102", "logprob": -0.987454321},
                ],
            },
        ],
    }

    expected: LogprobsWithIdsDict = {
        "content": [
            {
                "token_id": 101,
                "logprob": -0.123456789123,
                "top_logprobs": [
                    {"token_id": 101, "logprob": -0.123456789123},
                    {"token_id": 102, "logprob": -0.345378912345},
                    {"token_id": 103, "logprob": -1.234367},
                ],
            },
            {
                "token_id": 104,
                "logprob": -0.456489123,
                "top_logprobs": [
                    {"token_id": 104, "logprob": -0.456489123},
                    {"token_id": 102, "logprob": -0.987454321},
                ],
            },
        ],
    }

    compressed = compress_logprobs(logprobs)
    assert isinstance(compressed, str)
    decompressed = decompress_logprobs(compressed)
    _assert_logprobs_with_precision(decompressed, expected, precision=3)


def test_primary_index_fallback_to_first_top_logprob() -> None:
    logprobs: LogprobsDict = {
        "content": [
            {
                "token": "token_id:primary-not-present",
                "logprob": -0.3333,
                "top_logprobs": [
                    {"token": "token_id:301", "logprob": -0.3333},
                    {"token": "token_id:302", "logprob": -0.7772},
                ],
            }
        ]
    }

    expected: LogprobsWithIdsDict = {
        "content": [
            {
                "token_id": 301,
                "logprob": -0.3333,
                "top_logprobs": [
                    {"token_id": 301, "logprob": -0.3333},
                    {"token_id": 302, "logprob": -0.7772},
                ],
            }
        ]
    }

    compressed = compress_logprobs(logprobs)
    decompressed = decompress_logprobs(compressed)
    _assert_logprobs_with_precision(decompressed, expected, precision=3)


def test_decompress_logprobs_pairs_structure() -> None:
    sample: LogprobsDict = {
        "content": [
            {
                "token": "token_id:1",
                "logprob": -0.1,
                "top_logprobs": [
                    {"token": "token_id:1", "logprob": -0.1},
                    {"token": "token_id:2", "logprob": -0.2},
                ],
            }
        ]
    }

    compressed = compress_logprobs(sample)
    pairs = decompress_logprobs_pairs(compressed)
    assert len(pairs) == 1
    token_ids, logprob_vals, primary_idx = pairs[0]
    assert token_ids == [1, 2]
    assert pytest.approx(logprob_vals[0], rel=0, abs=1e-3) == -0.1
    assert primary_idx in (-1, 0)
