"""
Core verification logic for comparing log probability distributions.
"""

import asyncio
import logging
import random
import re
import unicodedata
from dataclasses import dataclass
from typing import Any

import numpy as np
from openai import AsyncOpenAI
from scipy import stats
from transformers import AutoTokenizer

from .logprob_compression import compress_logprobs, decompress_logprobs
from .utils import (
    InvalidLogprobsError,
    KSTestResult,
    LogProbPair,
    extract_token_id,
    get_nested,
)

logger = logging.getLogger(__name__)

_SPECIAL_TOKEN_NORMALIZATION_MAP = {
    "Ġ": " ",
    "▁": " ",
    "Ċ": "\n",
    "Ń": "\t",
    "č": "\n",
    "ĉ": "\t",
}
_LATIN_EXTENDED_START = ord("\u0100")
_LATIN_EXTENDED_END = ord("\u024f")


@dataclass
class NormalizedTokenEntry:
    """Container for token metadata used in text-only matching."""

    raw: str
    normalized: str
    logprob: float
    rank: int | None = None
    token_id: int | None = None


def _normalize_token_for_match(token: str) -> str:
    """
    Normalize a token string for text-based matching.

    Handles tokenizer-specific whitespace markers, Unicode normalization, and
    collapses repeated whitespace before lowercasing the string.
    """
    if not token:
        return ""

    normalized_chars: list[str] = []
    for char in token:
        replacement = _SPECIAL_TOKEN_NORMALIZATION_MAP.get(char)
        if replacement is not None:
            normalized_chars.append(replacement)
            continue

        codepoint = ord(char)
        if _LATIN_EXTENDED_START <= codepoint <= _LATIN_EXTENDED_END:
            decomposed = unicodedata.normalize("NFKD", char)
            stripped = "".join(c for c in decomposed if not unicodedata.combining(c))
            if stripped and stripped.isprintable():
                normalized_chars.append(stripped)
            continue

        normalized_chars.append(char)

    normalized = "".join(normalized_chars)
    normalized = re.sub(r"\s+", " ", normalized)
    return normalized.strip().lower()


def _make_normalized_entry(
    token: str | None,
    logprob: float | None,
    *,
    rank: int | None = None,
    token_id: int | None = None,
) -> NormalizedTokenEntry | None:
    """Create a NormalizedTokenEntry if the token can be normalized."""
    if token is None or logprob is None:
        return None

    normalized = _normalize_token_for_match(token)
    return NormalizedTokenEntry(
        raw=token,
        normalized=normalized,
        logprob=logprob,
        rank=rank,
        token_id=token_id,
    )


def _select_best(
    current: NormalizedTokenEntry | None,
    candidate: NormalizedTokenEntry,
) -> NormalizedTokenEntry:
    """Pick the better candidate based on logprob and rank."""
    if current is None:
        return candidate

    if candidate.logprob > current.logprob:
        return candidate

    current_rank = current.rank if current.rank is not None else float("inf")
    candidate_rank = candidate.rank if candidate.rank is not None else float("inf")
    if candidate.logprob == current.logprob and candidate_rank < current_rank:
        return candidate

    return current


def _build_best_candidate_maps(
    candidates: list[NormalizedTokenEntry],
) -> tuple[dict[str, NormalizedTokenEntry], dict[int, NormalizedTokenEntry]]:
    """
    Produce maps keyed by normalized string and token ID (when available).
    """
    by_norm: dict[str, NormalizedTokenEntry] = {}
    by_id: dict[int, NormalizedTokenEntry] = {}

    for candidate in candidates:
        key = candidate.normalized or candidate.raw
        if key:
            by_norm[key] = _select_best(by_norm.get(key), candidate)

        if candidate.token_id is not None:
            by_id[candidate.token_id] = _select_best(by_id.get(candidate.token_id), candidate)

    return by_norm, by_id


def _unique_candidates_by_normalized(
    candidates: list[NormalizedTokenEntry],
) -> list[NormalizedTokenEntry]:
    """Return candidates with unique normalized strings, preserving order."""
    seen: set[str] = set()
    unique: list[NormalizedTokenEntry] = []
    for candidate in candidates:
        key = candidate.normalized or candidate.raw
        if key in seen:
            continue
        seen.add(key)
        unique.append(candidate)
    return unique


def _candidate_key(entry: NormalizedTokenEntry) -> str:
    """Return the canonical comparison key for a candidate."""
    return entry.normalized or entry.raw


def _find_rank(candidates: list[NormalizedTokenEntry], key: str) -> int:
    """Return the rank of the first candidate matching the provided key."""
    if not key:
        return -1

    for candidate in candidates:
        if _candidate_key(candidate) == key:
            return candidate.rank if candidate.rank is not None else -1
    return -1


def _find_rank_by_id(candidates: list[NormalizedTokenEntry], token_id: int) -> int:
    """Return the rank of the first candidate with the given token ID."""
    if token_id is None:
        return -1

    for candidate in candidates:
        if candidate.token_id == token_id:
            return candidate.rank if candidate.rank is not None else -1
    return -1


def _infer_token_id_from_text(tokenizer: AutoTokenizer, token_str: str) -> int | None:
    """
    Attempt to infer a token ID for a raw token string using the tokenizer.

    If the tokenizer splits the input into multiple pieces, return None because
    we cannot determine a unique token ID for the logprob entry.
    """
    if not token_str:
        return None

    try:
        token_pieces = tokenizer.tokenize(token_str)
    except Exception:
        return None

    if len(token_pieces) != 1:
        return None

    try:
        return tokenizer.convert_tokens_to_ids(token_pieces[0])
    except Exception:
        return None


class ResponseVerifier:
    """Verifies LLM responses by comparing log probability distributions."""

    def __init__(
        self,
        model_endpoint: str,
        model_name: str,
        api_key: str = "dummy",
        max_concurrent_predictions: int = 1,
        text_only_matching: bool = False,
    ):
        """
        Initialize the response verifier.

        Args:
            model_endpoint: Full URL to OpenAI-compatible API endpoint
                          (e.g., "http://localhost:8000/v1" or "https://api.openai.com/v1")
            model_name: Name of the model to query
            api_key: API key for authentication (use "dummy" for local vLLM)
            max_concurrent_predictions: Maximum number of concurrent prediction requests
            text_only_matching: If True, use text-only matching instead of token IDs
        """
        self.model_endpoint = model_endpoint
        self.model_name = model_name
        self.max_concurrent_predictions = max_concurrent_predictions
        self.text_only_matching = text_only_matching

        self.client = AsyncOpenAI(base_url=model_endpoint, api_key=api_key)

        # Determine if this is a special model that needs trust_remote_code
        is_schematron_model = "schematron" in model_name.lower()

        # Initialize tokenizer
        logger.info(f"Initializing tokenizer for {model_name}...")
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name,
            trust_remote_code=is_schematron_model,
            # Schematron can't handle use_fast=False, but otherwise use slow for accuracy
            use_fast=is_schematron_model,
        )

    async def extract_tokens_from_logprobs(
        self, logprobs: dict[str, Any], text_only_fallback: bool = False
    ) -> tuple[list[str], list[int]]:
        """
        Extract token strings and IDs from logprobs content.

        Args:
            logprobs: Logprobs data in OpenAI format with content array
            text_only_fallback: If True, extract token strings even without token IDs

        Returns:
            Tuple of (token_strings, token_ids)
        """
        token_strs: list[str] = []
        token_ids: list[int] = []

        if "content" not in logprobs:
            return token_strs, token_ids

        for item in logprobs["content"]:
            token_id_value = None
            token_str = item.get("token", "")

            # Try to get token_id as integer field
            if "token_id" in item and isinstance(item["token_id"], int):
                token_id_value = item["token_id"]
            # Try to extract from token string (format: "token_id:12345")
            elif token_str and isinstance(token_str, str):
                try:
                    token_id_value = extract_token_id(token_str)
                except (ValueError, Exception):
                    logger.debug(f"Could not extract token_id from: {token_str}")
                    if not text_only_fallback:
                        continue

            # In text-only fallback mode, allow tokens without IDs
            if token_id_value is None and not text_only_fallback:
                logger.debug(f"Skipping token with no ID: {token_str}")
                continue

            # Skip unknown tokens (only when we have token IDs)
            if token_id_value is not None and token_id_value == getattr(
                self.tokenizer, "unk_token_id", None
            ):
                logger.debug(f"Skipping unknown token ID: {token_id_value}")
                continue

            try:
                # Use the token string from the API if available, otherwise decode from ID
                if token_id_value is not None:
                    token_str_value = token_str or self.tokenizer.decode([token_id_value])
                else:
                    # Text-only fallback: use the token string as-is
                    token_str_value = token_str

                token_strs.append(token_str_value)
                # Use -1 as sentinel value for missing token IDs in text-only mode
                token_ids.append(token_id_value if token_id_value is not None else -1)
            except Exception as e:
                logger.error(f"Error processing token ID {token_id_value}: {e}")
                continue

        return token_strs, token_ids

    def _rehydrate_compressed_logprobs(
        self, logprobs: dict[str, Any], skip_compression: bool = False
    ) -> dict[str, Any]:
        """
        Compress and immediately decompress logprobs, returning a structure that
        preserves the original metadata but uses the canonical compressed values.

        Args:
            logprobs: The logprobs data to compress/decompress
            skip_compression: If True, return logprobs as-is without compression
                            (useful for text-only matching where token IDs may not match)
        """
        # Skip compression in text-only mode since it's designed for token ID matching
        if skip_compression:
            logger.debug("Skipping log probability compression (text-only mode)")
            return logprobs

        try:
            compressed_payload = compress_logprobs(logprobs)
            decompressed = decompress_logprobs(compressed_payload)
        except Exception as exc:
            raise InvalidLogprobsError(f"Failed to compress logprobs: {exc}") from exc

        original_content = logprobs.get("content", [])
        decompressed_iter = iter(decompressed.get("content", []))
        merged_content: list[dict[str, Any]] = []

        for original_item in original_content:
            top_logprobs = original_item.get("top_logprobs") or []
            if top_logprobs:
                try:
                    decompressed_item = next(decompressed_iter)
                except StopIteration as exc:
                    raise InvalidLogprobsError(
                        "Compressed payload missing entries during rehydration"
                    ) from exc

                decompressed_top = decompressed_item.get("top_logprobs", [])
                if len(decompressed_top) != len(top_logprobs):
                    raise InvalidLogprobsError(
                        "Mismatch between original and decompressed top_logprobs lengths"
                    )

                merged_top: list[dict[str, Any]] = []
                for original_top, decompressed_top_item in zip(
                    top_logprobs, decompressed_top, strict=True
                ):
                    token_id = decompressed_top_item["token_id"]
                    merged_entry: dict[str, Any] = {
                        "token": original_top.get("token") or f"token_id:{token_id}",
                        "token_id": token_id,
                        "logprob": decompressed_top_item["logprob"],
                    }
                    if "bytes" in original_top:
                        merged_entry["bytes"] = original_top["bytes"]
                    merged_top.append(merged_entry)

                merged_item = dict(original_item)
                merged_item["token_id"] = decompressed_item["token_id"]
                merged_item["logprob"] = decompressed_item["logprob"]
                merged_item["top_logprobs"] = merged_top
            else:
                merged_item = dict(original_item)

            merged_content.append(merged_item)

        try:
            next(decompressed_iter)
            raise InvalidLogprobsError("Compressed payload has extra entries not in original data")
        except StopIteration:
            pass

        merged = dict(logprobs)
        merged["content"] = merged_content
        return merged

    async def predict_next_token_logprobs(
        self,
        messages: list[dict],
        extracted_tokens: list[str],
        extracted_token_ids: list[int],
        position: int,
        use_text_matching: bool = False,
        response_content: str = None,
    ) -> tuple[list[int], list[float], list[str]]:
        """
        Predict the logprobs for the next token at a given position.

        Args:
            messages: Conversation messages
            extracted_tokens: Previously extracted token strings
            extracted_token_ids: Previously extracted token IDs
            position: Position to predict at
            use_text_matching: If True, return token strings for text-based matching
            response_content: The actual response text (used for accurate context)

        Returns:
            Tuple of (token_ids, logprobs, token_strings) for top predictions
        """
        messages = messages.copy()

        assistant_message_tokens = extracted_tokens[:position]
        assistant_message_token_ids = extracted_token_ids[:position]

        if len(assistant_message_tokens) != len(assistant_message_token_ids):
            raise ValueError(
                f"Mismatch in assistant message lengths: "
                f"{len(assistant_message_tokens)} != {len(assistant_message_token_ids)}"
            )

        target_token = extracted_tokens[position]
        target_token_id = extracted_token_ids[position]

        logger.debug(f"Target token: '{target_token}'")
        logger.debug(f"Context: {''.join(assistant_message_tokens)[-50:]}")

        # Create assistant message with context up to position
        if response_content is not None:
            # Best approach: use actual response content up to this token position
            # Build cumulative text by joining tokens to find character position
            reconstructed_text = "".join(assistant_message_tokens)
            char_position = len(reconstructed_text)

            # Use actual content up to this character position (with some tolerance)
            # In case of slight misalignment, use the reconstructed length as guide
            if char_position <= len(response_content):
                text_so_far = response_content[:char_position]
            else:
                # Fallback: use reconstructed if content seems too short
                logger.warning(
                    f"Character position {char_position} exceeds content length {len(response_content)}, using reconstructed text"
                )
                text_so_far = reconstructed_text
        elif use_text_matching or -1 in assistant_message_token_ids:
            # Text-based matching: use raw token strings
            text_so_far = "".join(assistant_message_tokens)
        else:
            # Token ID-based: decode token IDs to get the actual text
            text_so_far = self.tokenizer.decode(
                assistant_message_token_ids, skip_special_tokens=False
            )
        assistant_message_object = {"role": "assistant", "content": text_so_far}
        messages.append(assistant_message_object)

        try:
            # Get next token with logprobs
            response = await self.client.chat.completions.create(
                model=self.model_name,
                messages=messages,
                stream=True,
                temperature=0.0,
                max_tokens=1,
                logprobs=True,
                top_logprobs=20,
                extra_body={
                    "use_beam_search": False,
                    "continue_final_message": True,
                    "add_generation_prompt": False,
                    "return_tokens_as_token_ids": True,
                },
            )

            # Read stream response
            first_chunk = None
            async for chunk in response:
                try:
                    cd = chunk.model_dump()
                    top_lp = get_nested(
                        cd, ["choices", 0, "logprobs", "content", 0, "top_logprobs"], []
                    )
                    if isinstance(top_lp, list) and len(top_lp) > 0:
                        first_chunk = chunk
                        break
                except Exception as e:
                    logger.error(f"Error getting first chunk: {e}")
                    continue

            if not first_chunk:
                logger.warning("No first chunk found")
                return [], [], []

            chunk_dict = first_chunk.model_dump()

            # Extract token IDs and logprobs
            token_ids = []
            token_strs = []
            logprobs = []

            top_logprobs_list = get_nested(
                chunk_dict, ["choices", 0, "logprobs", "content", 0, "top_logprobs"], []
            )
            if not isinstance(top_logprobs_list, list):
                top_logprobs_list = []

            for top_item in top_logprobs_list:
                token_str = top_item["token"]
                logprob_for_token = top_item["logprob"]

                # Extract token ID (may fail in text-only mode)
                token_id = None
                try:
                    if isinstance(top_item.get("token_id"), int):
                        token_id = int(top_item["token_id"])
                    else:
                        token_id = extract_token_id(token_str)
                except Exception as e:
                    if not use_text_matching:
                        logger.warning(f"Failed to extract token_id: {e}")
                        continue
                    # In text matching mode, we can proceed without token IDs
                    token_id = -1

                if token_id != -1:
                    # Try to normalize token string using tokenizer
                    try:  # noqa: SIM105
                        token_str = self.tokenizer.convert_ids_to_tokens([token_id])[0]
                    except Exception:
                        pass  # Use the original token string if conversion fails

                    # Skip invalid tokens in token ID mode
                    if not isinstance(token_id, int) or token_id == self.tokenizer.unk_token_id:
                        logger.warning(f"Token ID {token_id} is invalid")
                        continue

                token_ids.append(token_id)
                token_strs.append(token_str)
                logprobs.append(logprob_for_token)

            logger.debug(f"Generated token strings: {token_strs[:5]}...")
            logger.debug(f"Generated token IDs: {token_ids[:5]}...")

            # Check if target token is in predictions
            if use_text_matching or target_token_id == -1:
                target_normalized = _normalize_token_for_match(target_token)
                token_strs_normalized = [_normalize_token_for_match(s) for s in token_strs]

                if target_normalized:
                    target_found = target_normalized in token_strs_normalized
                    target_idx = (
                        token_strs_normalized.index(target_normalized) if target_found else -1
                    )
                else:
                    target_found = False
                    target_idx = -1

                if not target_found:
                    logger.warning(
                        f"Target token '{target_token}' (normalized: '{target_normalized}') "
                        f"not in predictions at position {position}. "
                        f"Top 5 predictions (normalized): {token_strs_normalized[:5]}"
                    )
            else:
                # Token ID-based matching
                target_found = target_token_id in token_ids
                target_idx = token_ids.index(target_token_id) if target_found else -1

                if not target_found:
                    logger.warning(
                        f"Target token {target_token} (ID: {target_token_id}) "
                        f"not in predictions at position {position}"
                    )

            if target_found and target_idx > 10:
                logger.debug(f"Target token found at rank {target_idx + 1} at position {position}")

            return token_ids, logprobs, token_strs

        except Exception as e:
            logger.error(f"Error getting logprobs: {e}")
            return [], [], []

    async def sample_logprobs(
        self,
        request: dict[str, Any],
        logprobs: dict[str, Any],
        n_samples: int,
        min_verifiable_positions: int = None,
        response_content: str = None,
    ) -> list[LogProbPair]:
        """
        Sample logprobs from the provided data and compare with live model predictions.

        Args:
            request: The original request containing messages
            logprobs: The logprobs data in OpenAI format with content array
            n_samples: Target number of tokens to sample
            min_verifiable_positions: Minimum number of reliable positions required.
                                      Defaults to 75% of n_samples if None.
            response_content: The actual response text (optional, used for accurate context in text-only mode)

        Returns:
            List of LogProbPair objects
        """
        request_messages = request.get("messages", [])
        if not request_messages:
            raise ValueError("No messages found in request")

        # Validate logprobs data
        if "content" not in logprobs or not logprobs["content"]:
            raise InvalidLogprobsError("Invalid or missing logprobs content")

        # Determine matching mode
        use_text_matching = self.text_only_matching

        # Skip compression in text-only mode (compression designed for token ID matching)
        logprobs = self._rehydrate_compressed_logprobs(logprobs, skip_compression=use_text_matching)

        if use_text_matching:
            # Text-only mode: skip token ID extraction
            logger.info("Text-only matching mode enabled - using token strings for verification")
            extracted_tokens, extracted_token_ids = await self.extract_tokens_from_logprobs(
                logprobs, text_only_fallback=True
            )
            inferred_ids: list[int] = []
            for token_str in extracted_tokens:
                inferred_id = _infer_token_id_from_text(self.tokenizer, token_str)
                inferred_ids.append(inferred_id if inferred_id is not None else -1)
            extracted_token_ids = inferred_ids
        else:
            # Try token ID-based matching first
            extracted_tokens, extracted_token_ids = await self.extract_tokens_from_logprobs(
                logprobs, text_only_fallback=False
            )

            # Auto-fallback to text-only if token IDs not available
            if len(extracted_tokens) < 2 and len(logprobs.get("content", [])) > 0:
                logger.warning(
                    "Token IDs not available in verification data. Falling back to text-based matching."
                )
                extracted_tokens, extracted_token_ids = await self.extract_tokens_from_logprobs(
                    logprobs, text_only_fallback=True
                )
                use_text_matching = True

        logger.info(f"Number of tokens: {len(logprobs['content'])}")
        logger.info(f"Using text-based matching: {use_text_matching}")

        if len(extracted_tokens) < 2:
            error_msg = f"Response too short for verification: only {len(extracted_tokens)} tokens extracted. "
            if len(extracted_tokens) == 0 and len(logprobs.get("content", [])) > 0:
                error_msg += (
                    "The verification data appears to be missing token information. "
                    "This can happen if: (1) The API doesn't return token strings or IDs, "
                    "(2) The token data is malformed, or (3) All tokens were filtered out. "
                    "Please ensure the verification data contains valid token information."
                )
            raise ValueError(error_msg)

        # Set default minimum verifiable positions
        if min_verifiable_positions is None:
            min_verifiable_positions = int(n_samples * 0.75)

        # Classify positions as clean or whitespace-ending
        max_available = len(extracted_tokens)
        clean_positions = []
        whitespace_positions = []

        logger.info(
            f"Sampling positions for verification: target={n_samples}, "
            f"min_verifiable={min_verifiable_positions}, available={max_available}"
        )

        # Generate candidate positions (skip position 0)
        candidate_positions = list(range(1, max_available))

        for pos in candidate_positions:
            # Check if previous token ends with whitespace
            prev_token = extracted_tokens[pos - 1]
            if (
                isinstance(prev_token, str)
                and len(prev_token) > 0
                and prev_token[-1] in {"\n", " ", "\t"}
            ):
                whitespace_positions.append(pos)
            else:
                clean_positions.append(pos)

        # Sample positions intelligently

        if len(clean_positions) >= n_samples:
            # Sample exactly n_samples clean positions
            positions = random.sample(clean_positions, n_samples)
        elif len(clean_positions) >= min_verifiable_positions:
            # Use all clean positions
            positions = (
                random.sample(clean_positions, len(clean_positions))
                if len(clean_positions) > 0
                else []
            )
        else:
            # Add whitespace positions to reach minimum threshold
            need = max(0, min_verifiable_positions - len(clean_positions))
            addable = min(need, len(whitespace_positions))
            additional = random.sample(whitespace_positions, addable) if addable > 0 else []
            positions = clean_positions + additional

        positions.sort()  # Process in order for KV caching
        actual_samples = len(positions)

        # Enforce minimum threshold
        if actual_samples < min_verifiable_positions:
            raise ValueError(
                f"Insufficient verifiable positions: got {actual_samples}, "
                f"required {min_verifiable_positions}"
            )

        # Create semaphore to limit concurrent predictions
        semaphore = asyncio.Semaphore(self.max_concurrent_predictions)

        async def throttled_predict(pos):
            async with semaphore:
                return await self.predict_next_token_logprobs(
                    request_messages,
                    extracted_tokens,
                    extracted_token_ids,
                    pos,
                    use_text_matching,
                    response_content,
                )

        # Fetch fresh logprobs with throttling
        tasks = [throttled_predict(pos) for pos in positions]
        results = await asyncio.gather(*tasks)
        fresh_predictions = dict(zip(positions, results, strict=False))

        logger.info(f"Starting verification of {actual_samples} sampled positions")

        logprob_pairs = []
        valid_pairs = 0
        problematic_positions = []

        # Track target token statistics for better diagnostics
        target_token_stats = {
            "total_positions": 0,
            "target_found_count": 0,
            "target_ranks": [],  # Track ranks where target was found
            "target_missing_positions": [],  # Positions where target wasn't found
        }

        for i, pos in enumerate(positions):
            logger.debug(f"Position {i + 1}/{actual_samples} (token index {pos})")

            # Get original logprobs
            content_list = logprobs.get("content", [])
            if pos >= len(content_list):
                logger.warning(f"Position {pos} exceeds logprobs data length")
                continue

            # Build token ID and logprob lists from top_logprobs
            original_token_ids = []
            original_logprobs = []

            top_logprobs_at_pos = get_nested(logprobs, ["content", pos, "top_logprobs"], [])
            for top_logprob in top_logprobs_at_pos:
                top_logprob_token_id = None
                top_logprob_token_str = top_logprob.get("token", "")

                # Try to get token_id as integer field
                if "token_id" in top_logprob and isinstance(top_logprob["token_id"], int):
                    top_logprob_token_id = top_logprob["token_id"]
                # Try to extract from token string (format: "token_id:12345")
                elif top_logprob_token_str and isinstance(top_logprob_token_str, str):
                    try:
                        top_logprob_token_id = extract_token_id(top_logprob_token_str)
                    except (ValueError, Exception):
                        logger.debug(f"Could not extract token_id from: {top_logprob_token_str}")
                        continue

                top_logprob_logprob = top_logprob["logprob"]

                if (
                    top_logprob_token_id is None
                    or not isinstance(top_logprob_token_id, int)
                    or top_logprob_token_id == getattr(self.tokenizer, "unk_token_id", None)
                ):
                    continue

                original_token_ids.append(top_logprob_token_id)
                original_logprobs.append(top_logprob_logprob)

            # Get fresh logprobs from model
            fresh_token_ids, fresh_logprobs, fresh_token_strs = fresh_predictions.get(
                pos, ([], [], [])
            )

            if not fresh_logprobs:
                logger.warning(f"Failed to get fresh logprobs at position {pos}")
                continue

            if use_text_matching:
                content_item = content_list[pos]

                original_candidates: list[NormalizedTokenEntry] = []
                actual_entry = _make_normalized_entry(
                    content_item.get("token"),
                    content_item.get("logprob"),
                    rank=0,
                    token_id=content_item.get("token_id"),
                )
                if actual_entry:
                    if actual_entry.token_id is None:
                        inferred_id = _infer_token_id_from_text(self.tokenizer, actual_entry.raw)
                        actual_entry.token_id = inferred_id
                    original_candidates.append(actual_entry)

                for candidate_rank, top_logprob in enumerate(top_logprobs_at_pos, start=1):
                    entry = _make_normalized_entry(
                        top_logprob.get("token"),
                        top_logprob.get("logprob"),
                        rank=candidate_rank,
                        token_id=top_logprob.get("token_id"),
                    )
                    if entry:
                        if entry.token_id is None:
                            inferred_id = _infer_token_id_from_text(self.tokenizer, entry.raw)
                            entry.token_id = inferred_id
                        original_candidates.append(entry)

                fresh_candidates: list[NormalizedTokenEntry] = []
                for candidate_rank, (token_str, logprob) in enumerate(
                    zip(fresh_token_strs, fresh_logprobs, strict=False), start=1
                ):
                    token_id = None
                    if candidate_rank - 1 < len(fresh_token_ids):
                        maybe_id = fresh_token_ids[candidate_rank - 1]
                        if isinstance(maybe_id, int):
                            token_id = maybe_id

                    entry = _make_normalized_entry(
                        token_str,
                        logprob,
                        rank=candidate_rank,
                        token_id=token_id,
                    )
                    if entry:
                        if entry.token_id is None:
                            inferred_id = _infer_token_id_from_text(self.tokenizer, entry.raw)
                            entry.token_id = inferred_id
                        fresh_candidates.append(entry)

                original_norm_map, original_id_map = _build_best_candidate_maps(original_candidates)
                fresh_norm_map, fresh_id_map = _build_best_candidate_maps(fresh_candidates)

                target_token_text = extracted_tokens[pos]
                target_token_normalized = _normalize_token_for_match(target_token_text)
                target_token_id = extracted_token_ids[pos] if pos < len(extracted_token_ids) else -1
                target_key = target_token_normalized or target_token_text

                target_rank_in_fresh = -1
                target_in_fresh = False
                if isinstance(target_token_id, int) and target_token_id != -1:
                    target_rank_in_fresh = _find_rank_by_id(fresh_candidates, target_token_id)
                    target_in_fresh = target_rank_in_fresh != -1

                if not target_in_fresh and target_key:
                    target_rank_in_fresh = _find_rank(fresh_candidates, target_key)
                    target_in_fresh = target_rank_in_fresh != -1

                if target_key:
                    need_fallback = False
                    if target_token_id != -1:
                        need_fallback = target_token_id not in original_id_map
                    else:
                        need_fallback = target_key not in original_norm_map

                    if need_fallback:
                        fallback_entry = _make_normalized_entry(
                            target_token_text,
                            content_item.get("logprob"),
                            rank=0,
                            token_id=target_token_id if target_token_id != -1 else None,
                        )
                        if fallback_entry:
                            if fallback_entry.token_id is None:
                                inferred_id = _infer_token_id_from_text(
                                    self.tokenizer, fallback_entry.raw
                                )
                                fallback_entry.token_id = inferred_id
                            original_candidates.insert(0, fallback_entry)
                            key = _candidate_key(fallback_entry)
                            if key:
                                original_norm_map[key] = fallback_entry
                            if fallback_entry.token_id is not None:
                                original_id_map[fallback_entry.token_id] = fallback_entry

                common_ids = set(original_id_map.keys()) & set(fresh_id_map.keys())
                common_norms = set(original_norm_map.keys()) & set(fresh_norm_map.keys())

                track_target = bool(target_key)
                if track_target:
                    target_token_stats["total_positions"] += 1
                    if target_in_fresh:
                        target_token_stats["target_found_count"] += 1
                        target_token_stats["target_ranks"].append(target_rank_in_fresh)
                    else:
                        target_token_stats["target_missing_positions"].append(pos)
                else:
                    target_token_stats["total_positions"] += 1
                    target_token_stats["target_missing_positions"].append(pos)

                def _common_norm_sort_key(norm: str) -> tuple[int, float]:
                    fresh_entry = fresh_norm_map.get(norm)
                    fresh_rank = (
                        fresh_entry.rank
                        if fresh_entry and fresh_entry.rank is not None
                        else float("inf")
                    )
                    priority = 0 if norm == target_key else 1
                    return (priority, fresh_rank)

                def _common_id_sort_key(token_id: int) -> tuple[int, float]:
                    fresh_entry = fresh_id_map.get(token_id)
                    fresh_rank = (
                        fresh_entry.rank
                        if fresh_entry and fresh_entry.rank is not None
                        else float("inf")
                    )
                    priority = 0 if token_id == target_token_id else 1
                    return (priority, fresh_rank)

                sorted_common_norms = sorted(common_norms, key=_common_norm_sort_key)
                sorted_common_ids = sorted(common_ids, key=_common_id_sort_key)

                overlap_count = len(common_ids) + len(common_norms)
                overlap_denominator = max(len(original_candidates), len(fresh_candidates), 1)
                target_is_high_rank = (
                    track_target and target_in_fresh and 0 < target_rank_in_fresh <= 10
                )
                is_problematic = overlap_count < 3 and not target_is_high_rank

                if is_problematic:
                    problematic_positions.append((pos, overlap_count))

                    logger.warning(
                        f"\n{'=' * 60}\n"
                        f"Position {pos}: Low token overlap - {overlap_count}/{overlap_denominator} tokens matched\n"
                        f"Target token: '{target_token_text}' (normalized: '{target_token_normalized}')\n"
                        f"Target in fresh predictions: {'Yes (rank ' + str(target_rank_in_fresh) + ')' if target_in_fresh else 'NO'}\n"
                        f"{'=' * 60}"
                    )

                    logger.warning("Original top tokens (normalized):")
                    for idx, candidate in enumerate(
                        _unique_candidates_by_normalized(original_candidates)[:10], start=1
                    ):
                        marker = ""
                        key = _candidate_key(candidate)
                        if key == target_key or (
                            target_token_id != -1 and candidate.token_id == target_token_id
                        ):
                            marker = " <- TARGET"
                        logger.warning(
                            f"  {idx}. '{candidate.raw}' -> normalized: '{candidate.normalized}' "
                            f"(logprob: {candidate.logprob:.3f}, id={candidate.token_id}){marker}"
                        )

                    logger.warning("Fresh prediction top tokens (normalized):")
                    for idx, candidate in enumerate(
                        _unique_candidates_by_normalized(fresh_candidates)[:10], start=1
                    ):
                        marker = ""
                        key = _candidate_key(candidate)
                        if key == target_key or (
                            target_token_id != -1 and candidate.token_id == target_token_id
                        ):
                            marker = " <- TARGET"
                        logger.warning(
                            f"  {idx}. '{candidate.raw}' -> normalized: '{candidate.normalized}' "
                            f"(logprob: {candidate.logprob:.3f}, id={candidate.token_id}){marker}"
                        )

                    if sorted_common_ids or sorted_common_norms:
                        matches_preview: list[str] = []
                        for token_id in sorted_common_ids[:5]:
                            orig_entry = original_id_map[token_id]
                            fresh_entry = fresh_id_map[token_id]
                            matches_preview.append(
                                f"id={token_id} '{orig_entry.raw}' <-> '{fresh_entry.raw}'"
                            )
                        remaining = max(0, 10 - len(matches_preview))
                        for norm in sorted_common_norms[:remaining]:
                            orig_entry = original_norm_map[norm]
                            fresh_entry = fresh_norm_map[norm]
                            matches_preview.append(
                                f"'{orig_entry.raw}' <-> '{fresh_entry.raw}' -> '{norm}'"
                            )
                        logger.warning(f"Matched tokens: {matches_preview}")
                    else:
                        logger.warning("NO TOKENS MATCHED!")

                    context_text = "".join(extracted_tokens[:pos])[-100:]
                    logger.warning(f"Context (last 100 chars): ...{context_text}")
                    logger.warning(f"{'=' * 60}\n")

                for token_id in sorted_common_ids[:10]:
                    orig_entry = original_id_map[token_id]
                    fresh_entry = fresh_id_map[token_id]

                    context_text = "".join(extracted_tokens[:pos])[-50:]
                    pair = LogProbPair(
                        position=pos,
                        token_id=token_id,
                        token_str=_candidate_key(orig_entry),
                        logprob1=orig_entry.logprob,
                        logprob2=fresh_entry.logprob,
                        context=context_text,
                    )

                    logprob_pairs.append(pair)
                    valid_pairs += 1

                    diff = orig_entry.logprob - fresh_entry.logprob
                    logger.debug(
                        f"Token id={token_id} '{orig_entry.raw}' <-> '{fresh_entry.raw}' "
                        f"(normalized: '{_candidate_key(orig_entry)}'): "
                        f"orig={orig_entry.logprob:.3f}, fresh={fresh_entry.logprob:.3f}, diff={diff:.3f}"
                    )

                remaining_slots = max(0, 15 - len(sorted_common_ids))
                for norm_token_str in sorted_common_norms[:remaining_slots]:
                    orig_entry = original_norm_map[norm_token_str]
                    fresh_entry = fresh_norm_map[norm_token_str]

                    context_text = "".join(extracted_tokens[:pos])[-50:]
                    pair = LogProbPair(
                        position=pos,
                        token_id=orig_entry.token_id if orig_entry.token_id is not None else -1,
                        token_str=norm_token_str,
                        logprob1=orig_entry.logprob,
                        logprob2=fresh_entry.logprob,
                        context=context_text,
                    )

                    logprob_pairs.append(pair)
                    valid_pairs += 1

                    diff = orig_entry.logprob - fresh_entry.logprob
                    logger.debug(
                        f"Token '{orig_entry.raw}' <-> '{fresh_entry.raw}' (normalized: '{norm_token_str}'): "
                        f"orig={orig_entry.logprob:.3f}, fresh={fresh_entry.logprob:.3f}, diff={diff:.3f}"
                    )
            else:
                # Token ID-based matching (original behavior)
                # Align token IDs between original and fresh
                original_map = dict(zip(original_token_ids, original_logprobs, strict=False))
                fresh_map = dict(zip(fresh_token_ids, fresh_logprobs, strict=False))

                # Find common token IDs
                common_token_ids = set(original_token_ids) & set(fresh_token_ids)

                # Check if target token is in fresh predictions
                target_token_id = extracted_token_ids[pos]
                target_in_fresh = target_token_id in fresh_token_ids
                target_rank_in_fresh = (
                    fresh_token_ids.index(target_token_id) + 1 if target_in_fresh else -1
                )

                # Track target token statistics
                target_token_stats["total_positions"] += 1
                if target_in_fresh:
                    target_token_stats["target_found_count"] += 1
                    target_token_stats["target_ranks"].append(target_rank_in_fresh)
                else:
                    target_token_stats["target_missing_positions"].append(pos)

                # Log if overlap is low (relaxed from 15 to 10 for more lenient matching)
                # But consider it acceptable if target token is found at reasonable rank
                is_problematic = len(common_token_ids) < 10 and (
                    not target_in_fresh or target_rank_in_fresh > 10
                )

                if is_problematic:
                    problematic_positions.append((pos, len(common_token_ids)))
                    target_status = (
                        f"rank {target_rank_in_fresh}" if target_in_fresh else "NOT FOUND"
                    )
                    logger.warning(
                        f"Low token overlap at position {pos}: "
                        f"{len(common_token_ids)}/{len(original_token_ids)} tokens matched. "
                        f"Target token (ID {target_token_id}): {target_status}"
                    )

                # Create pairs for common tokens (limit to top 15 for better coverage)
                for token_id in list(common_token_ids)[:15]:
                    token_str = self.tokenizer.convert_ids_to_tokens([token_id])[0]

                    # Build compact context string
                    context_text = "".join(extracted_tokens[:pos])[-50:]

                    pair = LogProbPair(
                        position=pos,
                        token_id=token_id,
                        token_str=token_str,
                        logprob1=original_map[token_id],
                        logprob2=fresh_map[token_id],
                        context=context_text,
                    )

                    logprob_pairs.append(pair)
                    valid_pairs += 1

                    diff = original_map[token_id] - fresh_map[token_id]
                    logger.debug(
                        f"Token '{token_str}' (ID: {token_id}): "
                        f"orig={original_map[token_id]:.3f}, "
                        f"fresh={fresh_map[token_id]:.3f}, diff={diff:.3f}"
                    )

        logger.info(
            f"Verification complete: {valid_pairs} valid pairs from {actual_samples} positions"
        )

        # Log target token statistics
        if target_token_stats["total_positions"] > 0:
            target_coverage = (
                target_token_stats["target_found_count"] / target_token_stats["total_positions"]
            ) * 100
            avg_rank = (
                sum(target_token_stats["target_ranks"]) / len(target_token_stats["target_ranks"])
                if target_token_stats["target_ranks"]
                else 0
            )

            logger.info("\n--- Target Token Statistics ---")
            logger.info(
                f"Target token found in fresh predictions: "
                f"{target_token_stats['target_found_count']}/{target_token_stats['total_positions']} "
                f"({target_coverage:.1f}%)"
            )
            if target_token_stats["target_ranks"]:
                logger.info(f"Average rank when found: {avg_rank:.1f}")
                logger.info(
                    f"Rank distribution: min={min(target_token_stats['target_ranks'])}, "
                    f"max={max(target_token_stats['target_ranks'])}, "
                    f"median={sorted(target_token_stats['target_ranks'])[len(target_token_stats['target_ranks']) // 2]}"
                )
            if target_token_stats["target_missing_positions"]:
                logger.warning(
                    f"Target token missing at {len(target_token_stats['target_missing_positions'])} positions: "
                    f"{target_token_stats['target_missing_positions'][:5]}{'...' if len(target_token_stats['target_missing_positions']) > 5 else ''}"
                )
            logger.info("-------------------------------\n")

        if problematic_positions:
            logger.warning(f"Found {len(problematic_positions)} positions with low token overlap")

        return logprob_pairs

    def perform_ks_test(self, pairs: list[LogProbPair]) -> KSTestResult:
        """
        Perform Kolmogorov-Smirnov test on the log probability pairs.

        Args:
            pairs: List of LogProbPair objects

        Returns:
            KSTestResult object with test statistics
        """
        if not pairs:
            raise InvalidLogprobsError("No pairs provided for KS test")

        logprobs1 = np.array([p.logprob1 for p in pairs])
        logprobs2 = np.array([p.logprob2 for p in pairs])

        # Calculate differences
        differences = logprobs1 - logprobs2

        # Perform KS test
        ks_stat, ks_pvalue = stats.ks_2samp(logprobs1, logprobs2)

        # Calculate correlation
        correlation = 0.0
        correlation_p_value = 1.0
        if len(logprobs1) > 1 and np.std(logprobs1) > 0 and np.std(logprobs2) > 0:
            correlation, correlation_p_value = stats.pearsonr(logprobs1, logprobs2)

        # Calculate probability that models are the same
        # Higher p-value means more likely to be the same model
        # Use sigmoid function to convert p-value to probability
        same_model_probability = 1.0 / (1.0 + np.exp(-10 * (ks_pvalue - 0.5)))

        return KSTestResult(
            statistic=ks_stat,
            p_value=ks_pvalue,
            n_samples=len(pairs),
            mean_diff=float(np.mean(differences)) if len(differences) > 0 else 0.0,
            std_diff=float(np.std(differences)) if len(differences) > 0 else 0.0,
            max_abs_diff=(float(np.max(np.abs(differences))) if len(differences) > 0 else 0.0),
            correlation=correlation,
            correlation_p_value=correlation_p_value,
            same_model_probability=same_model_probability,
        )

    async def verify_response(
        self,
        request: dict[str, Any],
        logprobs: dict[str, Any],
        n_samples: int,
        min_verifiable_positions: int = None,
        response_content: str = None,
    ) -> KSTestResult:
        """
        Complete verification pipeline.

        Args:
            request: The original request containing messages
            logprobs: The logprobs data in OpenAI format with content array
            n_samples: Target number of tokens to sample
            min_verifiable_positions: Minimum number of verifiable positions
            response_content: The actual response text (optional, used for accurate context)

        Returns:
            KSTestResult object
        """
        # Sample logprobs
        pairs = await self.sample_logprobs(
            request, logprobs, n_samples, min_verifiable_positions, response_content
        )

        if not pairs:
            raise InvalidLogprobsError("No valid logprob pairs could be generated for comparison")

        # Perform KS test
        result = self.perform_ks_test(pairs)

        return result
