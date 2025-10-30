"""
Shared utility modules for the log probability verifier.

This subpackage groups helpers that were previously in the top-level `src`
namespace so they can be imported as `src.utils.*`.
"""

from .compression_utils import (
    LogprobsDict,
    LogprobsWithIdsDict,
    compress_logprobs,
    decompress_logprobs,
    decompress_logprobs_pairs,
    parse_token_id_from_logprobs_token_string,
)
from .core_utils import (
    build_text_candidate_map,
    calculate_same_model_probability,
    clean_text_token,
    compute_token_char_spans,
    decode_token_string,
    extract_token_id,
    extract_token_id_from_item,
    get_nested,
    is_punctuation_only,
    is_whitespace_only,
    make_text_alias_keys,
    soft_match_token,
    text_token_identifier,
)
from .log_utils import Logger
from .models import InvalidLogprobsError, KSTestResult, LogProbPair
from .vllm_utils import kill_vllm_server, start_vllm_server

__all__ = [
    "Logger",
    "LogProbPair",
    "KSTestResult",
    "InvalidLogprobsError",
    "compress_logprobs",
    "decompress_logprobs",
    "decompress_logprobs_pairs",
    "parse_token_id_from_logprobs_token_string",
    "LogprobsDict",
    "LogprobsWithIdsDict",
    "build_text_candidate_map",
    "calculate_same_model_probability",
    "clean_text_token",
    "compute_token_char_spans",
    "decode_token_string",
    "extract_token_id",
    "extract_token_id_from_item",
    "get_nested",
    "is_punctuation_only",
    "is_whitespace_only",
    "make_text_alias_keys",
    "soft_match_token",
    "text_token_identifier",
    "kill_vllm_server",
    "start_vllm_server",
]
