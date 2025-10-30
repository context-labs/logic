"""
Log Probability Verifier

A tool for verifying LLM responses using log probability distribution comparison.
"""

from .core import ResponseVerifier
from .utils.compression_utils import (
    LogprobsDict,
    LogprobsWithIdsDict,
    compress_logprobs,
    decompress_logprobs,
    decompress_logprobs_pairs,
    parse_token_id_from_logprobs_token_string,
)
from .utils.models import InvalidLogprobsError, KSTestResult, LogProbPair

__version__ = "0.1.0"

__all__ = [
    "ResponseVerifier",
    "LogProbPair",
    "KSTestResult",
    "compress_logprobs",
    "decompress_logprobs",
    "decompress_logprobs_pairs",
    "parse_token_id_from_logprobs_token_string",
    "LogprobsDict",
    "LogprobsWithIdsDict",
    "InvalidLogprobsError",
]
