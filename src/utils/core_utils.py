"""
Utility functions for core verification logic.

This module contains helper functions extracted from core.py to improve
testability and maintainability.
"""

import hashlib
import logging
import string
import unicodedata
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)

# Sigmoid parameters for converting KS p-value to same_model_probability
# The sigmoid function: 1 / (1 + exp(-steepness * (p_value - threshold)))
# - Threshold 0.5: p-values above this favor "same model" hypothesis
# - Steepness 10.0: controls how sharply the sigmoid transitions around threshold
#   Higher values = more binary decision, lower values = more gradual transition
SIGMOID_THRESHOLD = 0.5
SIGMOID_STEEPNESS = 10.0


def calculate_same_model_probability(ks_pvalue: float) -> float:
    """
    Convert KS test p-value to a probability that two distributions are from the same model.

    Uses a sigmoid function to transform the p-value into an interpretable probability.
    Higher p-values (indicating similar distributions) result in higher probabilities.

    Args:
        ks_pvalue: P-value from Kolmogorov-Smirnov test (0.0 to 1.0)

    Returns:
        Probability that the models are the same (0.0 to 1.0)
    """
    return 1.0 / (1.0 + np.exp(-SIGMOID_STEEPNESS * (ks_pvalue - SIGMOID_THRESHOLD)))


def clean_text_token(token: Any) -> str:
    """
    Normalize a token string for text-based matching.

    Handles newline normalization and common tokenizer markers so that
    comparisons across providers are more robust.

    Normalization steps:
    1. Unicode NFC normalization (composed form) - ensures "é" matches "e + accent"
    2. Line ending normalization (CRLF → LF)
    3. Tokenizer marker normalization:
       - SentencePiece: ▁ → space
       - GPT-2/GPT-3: Ġ → space, Ċ → newline
       - BERT: ## → (removed)
       - BPE: @@, </w> → (removed)

    Args:
        token: Token string or value to normalize

    Returns:
        Normalized token string
    """
    if token is None:
        return ""
    if not isinstance(token, str):
        token = str(token)

    # Apply Unicode normalization (NFC form - composed characters)
    # This ensures "é" (composed) matches "é" (e + combining accent)
    normalized = unicodedata.normalize("NFC", token)

    # Normalize line endings
    normalized = normalized.replace("\r\n", "\n")

    # Normalize common tokenizer markers to their whitespace equivalents
    normalized = normalized.replace("▁", " ")  # SentencePiece
    normalized = normalized.replace("Ġ", " ")  # GPT-2/GPT-3
    normalized = normalized.replace("Ċ", "\n")  # GPT-2/GPT-3
    normalized = normalized.replace("##", "")  # BERT wordpiece continuation
    normalized = normalized.replace("@@", "")  # Byte-pair encoding marker
    normalized = normalized.replace("</w>", "")  # End-of-word marker

    return normalized


def is_whitespace_only(token: str) -> bool:
    """Return True if the token is entirely whitespace (or empty)."""
    return token == "" or token.isspace()


def is_punctuation_only(token: str) -> bool:
    """Return True if the token consists solely of punctuation."""
    stripped = token.strip()
    if stripped == "":
        return False
    return all(ch in string.punctuation for ch in stripped)


def soft_match_token(candidate: str, gold: str, strict: bool = True) -> bool:
    """
    Determine whether two token strings should be considered equivalent.

    Supports exact matches, prefix/suffix matches, and equivalence classes
    (whitespace-only tokens, punctuation blocks, etc.).

    Args:
        candidate: Candidate token string
        gold: Gold/target token string
        strict: If True, disable lenient matching for punctuation-only remainders

    Returns:
        True if tokens should be considered equivalent
    """
    cand = clean_text_token(candidate)
    gold_clean = clean_text_token(gold)

    # 1. Exact match
    if cand == gold_clean:
        return True

    # 2. Both whitespace-only (any whitespace matches any whitespace)
    if is_whitespace_only(cand) and is_whitespace_only(gold_clean):
        return True

    # 3. Both punctuation-only
    if is_punctuation_only(cand) and is_punctuation_only(gold_clean):
        return True

    # 4. Match after stripping whitespace
    cand_stripped = cand.strip()
    gold_stripped = gold_clean.strip()
    if cand_stripped and cand_stripped == gold_stripped:
        return True

    # In strict mode, don't allow prefix matches with punctuation remainders
    if strict:
        return False

    # 5-6. Lenient prefix matching (only in non-strict mode)
    # Allow matching if remainder is only whitespace or punctuation
    if gold_clean.startswith(cand):
        remainder = gold_clean[len(cand) :]
        if remainder == "" or is_whitespace_only(remainder) or is_punctuation_only(remainder):
            return True

    if cand.startswith(gold_clean):
        remainder = cand[len(gold_clean) :]
        if remainder == "" or is_whitespace_only(remainder) or is_punctuation_only(remainder):
            return True

    return False


def make_text_alias_keys(cleaned: str) -> set[str]:
    """
    Produce a set of alias keys for a cleaned token string so we can align tokens
    across providers that normalize whitespace or punctuation differently.

    Alias keys enable fuzzy matching across different tokenization schemes:
    - text::{cleaned}: Exact cleaned token
    - strip::{stripped}: Token with leading/trailing whitespace removed
    - lower::{lower}: Lowercase version for case-insensitive matching
    - compact::{compact}: Version with all spaces removed
    - whitespace::{repr}: Exact whitespace pattern (for whitespace-only tokens)
    - punct::{punct}: Punctuation pattern (for punctuation-only tokens)

    Args:
        cleaned: Normalized token string (from clean_text_token)

    Returns:
        Set of alias keys that can match this token

    Example:
        make_text_alias_keys(" Hello ") → {
            "text:: Hello ",
            "strip::Hello",
            "lower::hello",
            "compact::Hello"
        }
    """
    if cleaned == "":
        return {"__empty__"}

    keys: set[str] = {f"text::{cleaned}"}

    stripped = cleaned.strip()
    if stripped:
        keys.add(f"strip::{stripped}")
        keys.add(f"lower::{stripped.lower()}")
        compact = stripped.replace(" ", "")
        if compact:
            keys.add(f"compact::{compact}")

    if is_whitespace_only(cleaned):
        # Use repr() to preserve exact whitespace pattern and avoid false matches
        # between different whitespace sequences (e.g., "\n " vs " \n")
        keys.add(f"whitespace::{repr(cleaned)}")

    if is_punctuation_only(cleaned) and stripped:
        keys.add(f"punct::{stripped}")

    return keys


def text_token_identifier(token: str) -> int:
    """
    Generate a deterministic negative token identifier based on token text.

    Uses SHA256 hash (first 12 hex chars = 48 bits) to minimize collision risk
    while maintaining reasonable integer size.

    Args:
        token: Token string to generate identifier for

    Returns:
        Negative integer identifier (to distinguish from real token IDs)
    """
    cleaned = clean_text_token(token)
    digest = hashlib.sha256(cleaned.encode("utf-8")).hexdigest()[:12]
    return -int(digest, 16)


def build_text_candidate_map(candidates: list[tuple[str, float]]) -> dict[str, dict[str, Any]]:
    """
    Build a mapping from alias keys to candidate token data for matching.

    Each candidate token may be referenced by multiple alias keys so that tokens
    with equivalent surface forms (e.g., differing only by whitespace, casing,
    or tokenizer markers) still align during verification.

    Args:
        candidates: List of (token_string, logprob) tuples

    Returns:
        Dictionary mapping alias keys to token data dicts with keys:
        - token: Original token string
        - logprob: Log probability value
        - clean: Cleaned token string
        - primary: Primary key for this token
    """
    alias_map: dict[str, dict[str, Any]] = {}

    for token, logprob in candidates:
        if token is None or logprob is None:
            continue

        cleaned = clean_text_token(token)
        primary_key = cleaned if cleaned != "" else "__empty__"
        aliases = make_text_alias_keys(cleaned)
        aliases.add(primary_key)

        entry = {
            "token": token,
            "logprob": float(logprob),
            "clean": cleaned,
            "primary": primary_key,
        }

        for key in aliases:
            existing = alias_map.get(key)
            if existing is None or entry["logprob"] > existing["logprob"]:
                alias_map[key] = entry

    return alias_map


def compute_token_char_spans(
    tokens: list[str], response_text: str
) -> tuple[list[tuple[int, int]], list[int]]:
    """
    Align tokens to character spans within the original response text.

    This method attempts to find each token's position in the response text,
    handling cases where:
    - Tokens have leading/trailing whitespace that may not align exactly
    - Duplicate tokens appear (common with some API providers like OpenRouter)
    - Token boundaries don't match character boundaries perfectly

    The algorithm:
    1. For each token, search for it in the response starting from cursor position
    2. If not found exactly, try the stripped version and adjust for whitespace
    3. If still not found and it's a duplicate, reuse the previous token's span
    4. If all else fails, estimate the span based on cursor position
    5. Track mismatches for diagnostic purposes

    Args:
        tokens: List of token strings (should be normalized with clean_text_token)
        response_text: The actual response text to align against

    Returns:
        Tuple of:
        - spans: List of (start, end) character indices for each token
        - mismatches: List of token indices that couldn't be aligned cleanly

    Note:
        The cursor is bounds-checked to never exceed response_text length.
    """
    spans: list[tuple[int, int]] = []
    mismatches: list[int] = []
    cursor = 0
    text_len = len(response_text)
    last_successful_span = None
    last_token = None

    for idx, token in enumerate(tokens):
        cleaned = clean_text_token(token)

        if cleaned == "":
            spans.append((cursor, cursor))
            continue

        search_start = max(0, min(cursor, text_len))
        found_idx = response_text.find(cleaned, search_start)

        if found_idx == -1 and cleaned.strip():
            stripped = cleaned.strip()
            found_idx = response_text.find(stripped, search_start)
            if found_idx != -1:
                # Expand backwards to include leading whitespace if present
                # Calculate actual leading whitespace (not total whitespace)
                leading_ws_length = len(cleaned) - len(cleaned.lstrip())
                found_idx = max(0, found_idx - leading_ws_length)

        # Check if this token is found but seems misaligned
        if (
            found_idx != -1
            and idx > 0
            and token == last_token
            and last_successful_span is not None
            and found_idx > cursor + len(cleaned) * 2  # Found much later than expected
        ):
            # This looks like a duplicate - reuse previous span
            spans.append(last_successful_span)
            mismatches.append(idx)
            logger.debug(
                f"Token {idx} appears to be a duplicate of token {idx - 1}: {repr(token)}. "
                f"Expected near position {cursor}, found at {found_idx}. Reusing span {last_successful_span}."
            )
            # Don't advance cursor for duplicate tokens
            continue

        if found_idx == -1:
            # Check if this is a duplicate of the previous token (common API bug)
            if idx > 0 and token == last_token and last_successful_span is not None:
                # Reuse the previous token's span for this duplicate
                spans.append(last_successful_span)
                mismatches.append(idx)
                logger.debug(
                    f"Token {idx} appears to be a duplicate of token {idx - 1}: {repr(token)}. "
                    f"Not found in text. Reusing span {last_successful_span}."
                )
                # Don't advance cursor for duplicate tokens
                continue

            # Fallback: assume consecutive placement based on current cursor
            # Add bounds checking to ensure cursor doesn't exceed text length
            estimated_start = min(cursor, text_len)
            estimated_end = min(cursor + len(cleaned), text_len)
            spans.append((estimated_start, estimated_end))
            cursor = estimated_end
            mismatches.append(idx)
            last_token = token
            last_successful_span = None
            continue

        start = found_idx
        end = start + len(cleaned)
        spans.append((start, end))
        # Ensure cursor doesn't exceed text length
        cursor = min(end, text_len)
        last_successful_span = (start, end)
        last_token = token

    return spans, mismatches


def extract_token_id_from_item(item: dict[str, Any]) -> int | None:
    """
    Extract token ID from a logprobs item.

    Tries multiple extraction methods:
    1. Direct integer field "token_id"
    2. Extraction from token string format "token_id:12345"

    Args:
        item: Dictionary containing token information

    Returns:
        Token ID as integer, or None if not found
    """
    # Try to get token_id as integer field
    if "token_id" in item and isinstance(item["token_id"], int):
        return item["token_id"]

    # Try to extract from token string (format: "token_id:12345")
    token_str = item.get("token", "")
    if token_str and isinstance(token_str, str):
        try:
            return extract_token_id(token_str)
        except (ValueError, Exception):
            logger.debug(f"Could not extract token_id from: {token_str}")
            return None

    return None


def decode_token_string(
    token_id: int | None, token_str: str, tokenizer: Any, use_text_matching: bool
) -> str:
    """
    Decode a token string from token ID or use provided string.

    Args:
        token_id: Token ID to decode (or None in text-only mode)
        token_str: Original token string from API
        tokenizer: HuggingFace tokenizer instance
        use_text_matching: If True, prefer token_str over decoding

    Returns:
        Decoded or original token string
    """
    if token_id is not None and not use_text_matching:
        # Always decode from token ID to ensure consistency with verification
        # This matches verification-server behavior
        try:
            return tokenizer.decode([token_id])
        except Exception as e:
            logger.debug(f"Error decoding token ID {token_id}: {e}")
            return token_str
    else:
        # Text-only fallback: use the token string as-is
        return token_str


def get_nested(data: Any, path: list[Any], default: Any = None) -> Any:
    """
    Safely get a nested value from a dict/list structure.

    Path can include strings (for dict keys) and integers (for list indices).
    Returns default if any step is missing or of the wrong type.

    Args:
        data: The data structure to traverse
        path: List of keys/indices to follow
        default: Value to return if path is invalid

    Returns:
        The value at the path or default if not found
    """
    cur = data
    for key in path:
        if isinstance(key, int):
            if isinstance(cur, list) and 0 <= key < len(cur):
                cur = cur[key]
            else:
                return default
        else:
            if isinstance(cur, dict) and key in cur:
                cur = cur[key]
            else:
                return default
    return cur


def extract_token_id(token_id_str: str) -> int:
    """
    Extracts the integer token id from a string like 'token_id:1613'.

    Args:
        token_id_str: A string in the format 'token_id:<id>'.

    Returns:
        The integer token id.

    Raises:
        ValueError: If the string is not in the expected format or id is not an integer.
    """
    try:
        _prefix, id_str = token_id_str.split(":")
        return int(id_str)
    except Exception as e:
        raise ValueError(f"Invalid token_id string format: {token_id_str}") from e


def compute_text_up_to_position(
    position: int,
    assistant_message_tokens: list[str],
    response_content: str | None = None,
    token_char_spans: list[tuple[int, int]] | None = None,
) -> str:
    """
    Compute the assistant message text up to a given token position.

    In text-based matching mode, this function handles response content alignment
    by computing the character position and extracting the appropriate substring.

    Args:
        position: Current token position (0-indexed)
        assistant_message_tokens: List of assistant message tokens up to (but not including) position
        response_content: Optional full response content to extract from
        token_char_spans: Optional character spans for each token

    Returns:
        Text content up to the given position

    Note:
        - If response_content and token_char_spans are available, uses precise character positions
        - If only response_content is available, reconstructs position from tokens
        - If neither available, joins tokens directly
    """
    if response_content is not None:
        # Best approach: use actual response content up to this token position
        if token_char_spans and position < len(token_char_spans):
            # Use the precise character position from token_char_spans
            char_position = token_char_spans[position][0]
            logger.debug(
                f"Using token_char_spans for position {position}: char_position={char_position}"
            )
        else:
            # Fallback: Build cumulative text by joining tokens to find character position
            reconstructed_text = "".join(assistant_message_tokens)
            char_position = len(reconstructed_text)
            logger.debug(
                f"Using reconstructed text for position {position}: char_position={char_position}"
            )

        # Use actual content up to this character position
        if char_position <= len(response_content):
            return response_content[:char_position]
        else:
            # Fallback: use reconstructed if content seems too short
            logger.warning(
                f"Character position {char_position} exceeds content length {len(response_content)}, using reconstructed text"
            )
            return "".join(assistant_message_tokens)
    else:
        # No response_content: use raw token strings
        return "".join(assistant_message_tokens)
