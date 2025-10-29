"""
Core verification logic for comparing log probability distributions.
"""

import asyncio
import hashlib
import logging
import random
import string
import unicodedata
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


class ResponseVerifier:
    """Verifies LLM responses by comparing log probability distributions."""

    def __init__(
        self,
        model_endpoint: str,
        model_name: str,
        api_key: str = "dummy",
        max_concurrent_predictions: int = 1,
        text_only_matching: bool = False,
        strict_text_matching: bool = True,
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
            strict_text_matching: If True, use strict matching rules (no punctuation-only remainders)
        """
        self.model_endpoint = model_endpoint
        self.model_name = model_name
        self.max_concurrent_predictions = max_concurrent_predictions
        self.text_only_matching = text_only_matching
        self.strict_text_matching = strict_text_matching

        self.client = AsyncOpenAI(base_url=model_endpoint, api_key=api_key)

        # Determine if this is a special model that needs trust_remote_code
        is_schematron_model = "schematron" in model_name.lower()

        # Initialize tokenizer
        logger.debug(f"Initializing tokenizer for {model_name}...")
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name,
            trust_remote_code=is_schematron_model,
            # Schematron can't handle use_fast=False, but otherwise use slow for accuracy
            use_fast=is_schematron_model,
        )

    @staticmethod
    def _clean_text_token(token: Any) -> str:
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
        normalized = unicodedata.normalize('NFC', token)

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

    @staticmethod
    def _is_whitespace_only(token: str) -> bool:
        """Return True if the token is entirely whitespace (or empty)."""
        return token == "" or token.isspace()

    @staticmethod
    def _is_punctuation_only(token: str) -> bool:
        """Return True if the token consists solely of punctuation."""
        stripped = token.strip()
        if stripped == "":
            return False
        return all(ch in string.punctuation for ch in stripped)

    @classmethod
    def _soft_match_token(cls, candidate: str, gold: str, strict: bool = True) -> bool:
        """
        Determine whether two token strings should be considered equivalent.

        Supports exact matches, prefix/suffix matches, and equivalence classes
        (whitespace-only tokens, punctuation blocks, etc.).

        Args:
            candidate: Candidate token string
            gold: Gold/target token string
            strict: If True, disable lenient matching for punctuation-only remainders
        """
        cand = cls._clean_text_token(candidate)
        gold_clean = cls._clean_text_token(gold)

        # 1. Exact match
        if cand == gold_clean:
            return True

        # 2. Both whitespace-only (any whitespace matches any whitespace)
        if cls._is_whitespace_only(cand) and cls._is_whitespace_only(gold_clean):
            return True

        # 3. Both punctuation-only
        if cls._is_punctuation_only(cand) and cls._is_punctuation_only(gold_clean):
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
            if (
                remainder == ""
                or cls._is_whitespace_only(remainder)
                or cls._is_punctuation_only(remainder)
            ):
                return True

        if cand.startswith(gold_clean):
            remainder = cand[len(gold_clean) :]
            if (
                remainder == ""
                or cls._is_whitespace_only(remainder)
                or cls._is_punctuation_only(remainder)
            ):
                return True

        return False

    @classmethod
    def _make_text_alias_keys(cls, cleaned: str) -> set[str]:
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
            cleaned: Normalized token string (from _clean_text_token)

        Returns:
            Set of alias keys that can match this token

        Example:
            _make_text_alias_keys(" Hello ") → {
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

        if cls._is_whitespace_only(cleaned):
            # Use repr() to preserve exact whitespace pattern and avoid false matches
            # between different whitespace sequences (e.g., "\n " vs " \n")
            keys.add(f"whitespace::{repr(cleaned)}")

        if cls._is_punctuation_only(cleaned) and stripped:
            keys.add(f"punct::{stripped}")

        return keys

    @classmethod
    def _build_text_candidate_map(
        cls, candidates: list[tuple[str, float]]
    ) -> dict[str, dict[str, Any]]:
        """
        Build a mapping from alias keys to candidate token data for matching.

        Each candidate token may be referenced by multiple alias keys so that tokens
        with equivalent surface forms (e.g., differing only by whitespace, casing,
        or tokenizer markers) still align during verification.
        """
        alias_map: dict[str, dict[str, Any]] = {}

        for token, logprob in candidates:
            if token is None or logprob is None:
                continue

            cleaned = cls._clean_text_token(token)
            primary_key = cleaned if cleaned != "" else "__empty__"
            aliases = cls._make_text_alias_keys(cleaned)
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

    @staticmethod
    def _text_token_identifier(token: str) -> int:
        """
        Generate a deterministic negative token identifier based on token text.
        """
        cleaned = ResponseVerifier._clean_text_token(token)
        digest = hashlib.md5(cleaned.encode("utf-8")).hexdigest()[:8]
        return -int(digest, 16)


    @classmethod
    def _compute_token_char_spans(
        cls, tokens: list[str], response_text: str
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
            tokens: List of token strings (should be normalized with _clean_text_token)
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
            cleaned = cls._clean_text_token(token)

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
                # In token ID mode: always decode from token ID for consistency
                # In text-only mode: use the token string as-is
                if token_id_value is not None:
                    # Always decode from token ID to ensure consistency with verification
                    # This matches verification-server behavior (line 137)
                    token_str_value = self.tokenizer.decode([token_id_value])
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
        token_char_spans: list[tuple[int, int]] | None = None,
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
            token_char_spans: Optional list of (start, end) character spans for each token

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
        # This logic must match verification-server/verify/verify_data_modules.py line 184
        if use_text_matching:
            # Text-based matching mode: special handling for response_content alignment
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
                    text_so_far = response_content[:char_position]
                else:
                    # Fallback: use reconstructed if content seems too short
                    logger.warning(
                        f"Character position {char_position} exceeds content length {len(response_content)}, using reconstructed text"
                    )
                    text_so_far = "".join(assistant_message_tokens)
            else:
                # No response_content: use raw token strings
                text_so_far = "".join(assistant_message_tokens)
        else:
            # Token ID-based mode: always use decoded tokens joined together
            # This matches verification-server behavior exactly (line 184)
            # Do NOT use response_content or token_char_spans in token ID mode
            text_so_far = "".join(assistant_message_tokens)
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

            if logger.isEnabledFor(logging.DEBUG):
                preview = [
                    (
                        top_logprobs_list[i].get("token"),
                        top_logprobs_list[i].get("token_id"),
                        float(logprobs[i]) if i < len(logprobs) else None,
                    )
                    for i in range(min(len(top_logprobs_list), 5))
                ]
                logger.debug("Raw fresh top logprobs preview: %s", preview)

            logger.debug(f"Generated token strings: {token_strs[:5]}...")
            logger.debug(f"Generated token IDs: {token_ids[:5]}...")

            if use_text_matching:
                token_strs = [self._clean_text_token(ts) for ts in token_strs]

            target_found = False
            target_idx = -1

            # Check if target token is in predictions
            if use_text_matching or target_token_id == -1:
                cleaned_target = self._clean_text_token(target_token)
                for idx, candidate in enumerate(token_strs):
                    if self._soft_match_token(candidate, cleaned_target, strict=self.strict_text_matching):
                        target_found = True
                        target_idx = idx
                        break

                if not target_found:
                    logger.debug(
                        f"Target token '{cleaned_target}' not in predictions at position {position} (text match)"
                    )

            else:
                # Token ID-based matching
                target_found = target_token_id in token_ids
                target_idx = token_ids.index(target_token_id) if target_found else -1

                if not target_found:
                    logger.debug(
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
            extracted_tokens, extracted_token_ids = await self.extract_tokens_from_logprobs(
                logprobs, text_only_fallback=True
            )
        else:
            # Token ID-based matching requires valid token IDs in the payload
            extracted_tokens, extracted_token_ids = await self.extract_tokens_from_logprobs(
                logprobs, text_only_fallback=False
            )

        logger.debug(f"Number of tokens: {len(logprobs['content'])}")
        logger.debug(f"Using text-based matching: {use_text_matching}")

        token_char_spans: list[tuple[int, int]] | None = None
        span_mismatches: list[int] = []
        span_mismatch_set: set[int] = set()
        if response_content and use_text_matching:
            token_char_spans, span_mismatches = self._compute_token_char_spans(
                extracted_tokens, response_content
            )
            if span_mismatches:
                logger.debug(
                    "Could not align %d token(s) to response text; positions: %s",
                    len(span_mismatches),
                    span_mismatches[:10],
                )
                span_mismatch_set = set(span_mismatches)
                mismatch_ratio = len(span_mismatches) / max(1, len(extracted_tokens))
                if mismatch_ratio > 0.2:
                    logger.warning(
                        "High token-text mismatch ratio (%.1f%%). Falling back to reconstructed token text for context.",
                        mismatch_ratio * 100,
                    )
                    token_char_spans = None
                    span_mismatch_set.clear()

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

        logger.debug(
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
                    token_char_spans,
                )

        # Fetch fresh logprobs with throttling
        tasks = [throttled_predict(pos) for pos in positions]
        results = await asyncio.gather(*tasks)
        fresh_predictions = dict(zip(positions, results, strict=False))

        logger.debug(f"Starting verification of {actual_samples} sampled positions")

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
                logger.debug(f"Position {pos} exceeds logprobs data length")
                continue

            top_logprobs_at_pos = get_nested(logprobs, ["content", pos, "top_logprobs"], [])

            # Get fresh logprobs from model
            fresh_token_ids, fresh_logprobs, fresh_token_strs = fresh_predictions.get(
                pos, ([], [], [])
            )

            if not fresh_logprobs:
                logger.debug(f"Failed to get fresh logprobs at position {pos}")
                continue

            if use_text_matching:
                target_token = extracted_tokens[pos]
                target_clean = self._clean_text_token(target_token)
                content_entry = content_list[pos] if pos < len(content_list) else {}
                target_original_logprob = content_entry.get("logprob")

                if (
                    token_char_spans
                    and pos < len(token_char_spans)
                    and pos not in span_mismatch_set
                ):
                    char_position = token_char_spans[pos][0]
                else:
                    char_position = len("".join(extracted_tokens[:pos]))

                if response_content is not None:
                    context_prefix = response_content[:char_position]
                    context_text = context_prefix[-50:]
                else:
                    context_text = "".join(extracted_tokens[:pos])[-50:]

                fresh_candidates: list[tuple[str, float]] = []
                for idx, token_str in enumerate(fresh_token_strs):
                    if idx >= len(fresh_logprobs):
                        break
                    logprob_val = fresh_logprobs[idx]
                    if token_str is None or logprob_val is None:
                        continue
                    fresh_candidates.append((token_str, logprob_val))

                if logger.isEnabledFor(logging.DEBUG):
                    fresh_preview = [
                        (self._clean_text_token(token), float(lp)) for token, lp in fresh_candidates
                    ]
                    fresh_preview.sort(key=lambda item: item[1], reverse=True)
                    logger.debug(
                        "Position %d fresh candidates (top %d): %s",
                        pos,
                        min(len(fresh_preview), 10),
                        fresh_preview[:10],
                    )

                original_candidates: list[tuple[str, float]] = []
                if target_token is not None and target_original_logprob is not None:
                    original_candidates.append((target_token, float(target_original_logprob)))
                for top_logprob in top_logprobs_at_pos:
                    token_text = top_logprob.get("token")
                    top_logprob_value = top_logprob.get("logprob")
                    if token_text is None or top_logprob_value is None:
                        continue
                    original_candidates.append((token_text, float(top_logprob_value)))

                if not original_candidates:
                    logger.debug(f"No original logprob candidates available at position {pos}")
                    problematic_positions.append((pos, 0))
                    continue

                original_map = self._build_text_candidate_map(original_candidates)
                fresh_map = self._build_text_candidate_map(fresh_candidates)

                if logger.isEnabledFor(logging.DEBUG):
                    original_preview = [
                        (entry["clean"], entry["logprob"]) for entry in original_map.values()
                    ]
                    original_preview.sort(key=lambda item: item[1], reverse=True)
                    logger.debug(
                        "Position %d original candidates (top %d): %s",
                        pos,
                        min(len(original_preview), 10),
                        original_preview[:10],
                    )

                matches = set(original_map.keys()) & set(fresh_map.keys())

                target_token_stats["total_positions"] += 1
                target_key = target_clean if target_clean != "" else "__empty__"
                target_rank_in_fresh = -1
                target_found = target_key in matches

                for idx, (candidate_token, _) in enumerate(fresh_candidates):
                    cleaned_candidate = self._clean_text_token(candidate_token)
                    candidate_key = cleaned_candidate if cleaned_candidate != "" else "__empty__"
                    if candidate_key == target_key:
                        target_found = True
                        target_rank_in_fresh = idx + 1
                        break

                if target_found:
                    target_token_stats["target_found_count"] += 1
                    if target_rank_in_fresh > 0:
                        target_token_stats["target_ranks"].append(target_rank_in_fresh)
                        logger.debug(
                            "Position %d target token '%s' matched at rank %d",
                            pos,
                            target_clean,
                            target_rank_in_fresh,
                        )
                    else:
                        logger.debug(
                            "Position %d target token '%s' matched outside ranked predictions",
                            pos,
                            target_clean,
                        )
                else:
                    target_token_stats["target_missing_positions"].append(pos)
                    logger.debug(
                        "Position %d target token '%s' missing from fresh candidates",
                        pos,
                        target_clean,
                    )
                    if logger.isEnabledFor(logging.INFO):
                        expected_slice = ""
                        if (
                            response_content is not None
                            and token_char_spans
                            and pos < len(token_char_spans)
                            and pos not in span_mismatch_set
                        ):
                            expected_slice = response_content[
                                char_position : min(char_position + 30, len(response_content))
                            ]
                        else:
                            preview_tokens = extracted_tokens[pos : pos + 3]
                            expected_slice = "".join(preview_tokens)[:30]
                        prior_tokens = extracted_tokens[max(0, pos - 3) : pos + 1]
                        logger.debug(
                            "Position %d expected next text '%s' (char_index=%d) prior_tokens=%s",
                            pos,
                            expected_slice.replace("\n", "\\n"),
                            char_position,
                            [repr(tok) for tok in prior_tokens],
                        )
                        fresh_top_preview = [
                            (self._clean_text_token(token), float(lp))
                            for token, lp in fresh_candidates[:5]
                        ]
                        logger.debug(
                            "Position %d target '%s' missing; fresh top tokens: %s",
                            pos,
                            target_clean,
                            fresh_top_preview,
                        )

                if not matches:
                    logger.debug(
                        f"No overlapping text tokens at position {pos}. "
                        f"Target token: {'found' if target_found else 'missing'}"
                    )
                    problematic_positions.append((pos, 0))
                    continue

                sorted_matches = sorted(
                    matches,
                    key=lambda key: fresh_map[key]["logprob"],
                    reverse=True,
                )

                processed_pair_keys: set[tuple[str, str]] = set()

                if target_found and target_original_logprob is not None:
                    original_target = original_map.get(target_key)
                    fresh_target = fresh_map.get(target_key)
                    if original_target and fresh_target:
                        display_token = (
                            original_target["clean"] or original_target["token"] or "<EMPTY>"
                        )
                        token_id_value = self._text_token_identifier(display_token)
                        pair_key = (original_target["primary"], fresh_target["primary"])
                        if pair_key not in processed_pair_keys:
                            processed_pair_keys.add(pair_key)
                            pair = LogProbPair(
                                position=pos,
                                token_id=token_id_value,
                                token_str=display_token,
                                logprob1=original_target["logprob"],
                                logprob2=fresh_target["logprob"],
                                context=context_text,
                            )
                            logprob_pairs.append(pair)
                            valid_pairs += 1
                            logger.debug(
                                "Position %d target pair matched: '%s' orig=%.3f fresh=%.3f",
                                pos,
                                display_token,
                                original_target["logprob"],
                                fresh_target["logprob"],
                            )

                # Limit to top 10 matches to be consistent with token ID mode and verification-server
                for key in sorted_matches[:10]:
                    original_entry = original_map.get(key)
                    fresh_entry = fresh_map.get(key)
                    if not original_entry or not fresh_entry:
                        continue

                    pair_key = (original_entry["primary"], fresh_entry["primary"])
                    if pair_key in processed_pair_keys:
                        continue
                    processed_pair_keys.add(pair_key)

                    raw_display = original_entry["token"]
                    display_token = original_entry["clean"] or raw_display or "<EMPTY>"
                    token_id_value = self._text_token_identifier(display_token)

                    pair = LogProbPair(
                        position=pos,
                        token_id=token_id_value,
                        token_str=display_token,
                        logprob1=original_entry["logprob"],
                        logprob2=fresh_entry["logprob"],
                        context=context_text,
                    )

                    logprob_pairs.append(pair)
                    valid_pairs += 1

                    logger.debug(
                        "Position %d matched token '%s': orig=%.3f fresh=%.3f",
                        pos,
                        display_token,
                        original_entry["logprob"],
                        fresh_entry["logprob"],
                    )

                    diff = original_entry["logprob"] - fresh_entry["logprob"]
                    logger.debug(
                        f"Token '{display_token}': "
                        f"orig={original_entry['logprob']:.3f}, "
                        f"fresh={fresh_entry['logprob']:.3f}, diff={diff:.3f}"
                    )

                overlap_count = len(matches)
                target_status = (
                    f"rank {target_rank_in_fresh}"
                    if target_found and target_rank_in_fresh > 0
                    else ("found" if target_found else "NOT FOUND")
                )

                if (
                    overlap_count < 3
                    or not target_found
                    or (target_rank_in_fresh > 10 and target_rank_in_fresh != -1)
                ):
                    problematic_positions.append((pos, overlap_count))
                    logger.debug(
                        f"Low text-token overlap at position {pos}: "
                        f"{overlap_count} matching strings. Target token: {target_status}"
                    )
                else:
                    logger.debug(
                        "Position %d text-match summary: %d overlaps, target %s",
                        pos,
                        overlap_count,
                        target_status,
                    )
            else:
                # Token ID-based matching (original behavior)
                original_token_ids = []
                original_logprobs = []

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
                            logger.debug(
                                f"Could not extract token_id from: {top_logprob_token_str}"
                            )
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

                # Log if overlap is low (matches verification-server threshold of 15)
                # But consider it acceptable if target token is found at reasonable rank
                is_problematic = len(common_token_ids) < 15 and (
                    not target_in_fresh or target_rank_in_fresh > 10
                )

                if is_problematic:
                    problematic_positions.append((pos, len(common_token_ids)))
                    target_status = (
                        f"rank {target_rank_in_fresh}" if target_in_fresh else "NOT FOUND"
                    )
                    logger.debug(
                        f"Low token overlap at position {pos}: "
                        f"{len(common_token_ids)}/{len(original_token_ids)} tokens matched. "
                        f"Target token (ID {target_token_id}): {target_status}"
                    )

                # Create pairs for common tokens (limit to top 10 to match verification-server line 513)
                for token_id in list(common_token_ids)[:10]:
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

        logger.debug(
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

            logger.debug("\n--- Target Token Statistics ---")
            logger.debug(
                f"Target token found in fresh predictions: "
                f"{target_token_stats['target_found_count']}/{target_token_stats['total_positions']} "
                f"({target_coverage:.1f}%)"
            )
            if target_token_stats["target_ranks"]:
                logger.debug(f"Average rank when found: {avg_rank:.1f}")
                logger.debug(
                    f"Rank distribution: min={min(target_token_stats['target_ranks'])}, "
                    f"max={max(target_token_stats['target_ranks'])}, "
                    f"median={sorted(target_token_stats['target_ranks'])[len(target_token_stats['target_ranks']) // 2]}"
                )
            if target_token_stats["target_missing_positions"]:
                logger.debug(
                    f"Target token missing at {len(target_token_stats['target_missing_positions'])} positions: "
                    f"{target_token_stats['target_missing_positions'][:5]}{'...' if len(target_token_stats['target_missing_positions']) > 5 else ''}"
                )
            logger.debug("-------------------------------\n")

        if problematic_positions:
            logger.debug(f"Found {len(problematic_positions)} positions with low token overlap")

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
