"""
Core verification logic for comparing log probability distributions.
"""

import asyncio
import logging
import random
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
    ):
        """
        Initialize the response verifier.

        Args:
            model_endpoint: Full URL to OpenAI-compatible API endpoint
                          (e.g., "http://localhost:8000/v1" or "https://api.openai.com/v1")
            model_name: Name of the model to query
            api_key: API key for authentication (use "dummy" for local vLLM)
            max_concurrent_predictions: Maximum number of concurrent prediction requests
        """
        self.model_endpoint = model_endpoint
        self.model_name = model_name
        self.max_concurrent_predictions = max_concurrent_predictions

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

    def _rehydrate_compressed_logprobs(self, logprobs: dict[str, Any]) -> dict[str, Any]:
        """
        Compress and immediately decompress logprobs, returning a structure that
        preserves the original metadata but uses the canonical compressed values.
        """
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
    ) -> tuple[list[int], list[float], list[str]]:
        """
        Predict the logprobs for the next token at a given position.

        Args:
            messages: Conversation messages
            extracted_tokens: Previously extracted token strings
            extracted_token_ids: Previously extracted token IDs
            position: Position to predict at
            use_text_matching: If True, return token strings for text-based matching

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
        if use_text_matching or -1 in assistant_message_token_ids:
            # Text-based matching: use raw token strings
            text_so_far = "".join(assistant_message_tokens)
        else:
            # Token ID-based: decode token IDs to get the actual text
            text_so_far = self.tokenizer.decode(assistant_message_token_ids, skip_special_tokens=False)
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
                # Text-based matching
                target_found = target_token in token_strs
                target_idx = token_strs.index(target_token) if target_found else -1
            else:
                # Token ID-based matching
                target_found = target_token_id in token_ids
                target_idx = token_ids.index(target_token_id) if target_found else -1

            if not target_found:
                logger.warning(
                    f"Target token {target_token} (ID: {target_token_id}) "
                    f"not in predictions at position {position}"
                )
            elif target_idx > 10:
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
    ) -> list[LogProbPair]:
        """
        Sample logprobs from the provided data and compare with live model predictions.

        Args:
            request: The original request containing messages
            logprobs: The logprobs data in OpenAI format with content array
            n_samples: Target number of tokens to sample
            min_verifiable_positions: Minimum number of reliable positions required.
                                      Defaults to 75% of n_samples if None.

        Returns:
            List of LogProbPair objects
        """
        request_messages = request.get("messages", [])
        if not request_messages:
            raise ValueError("No messages found in request")

        # Validate logprobs data
        if "content" not in logprobs or not logprobs["content"]:
            raise InvalidLogprobsError("Invalid or missing logprobs content")

        logprobs = self._rehydrate_compressed_logprobs(logprobs)

        # First try to extract with token IDs
        extracted_tokens, extracted_token_ids = await self.extract_tokens_from_logprobs(
            logprobs, text_only_fallback=False
        )

        # Check if we need text-only fallback
        use_text_matching = False
        if len(extracted_tokens) < 2 and len(logprobs.get("content", [])) > 0:
            logger.warning(
                "Token IDs not available in verification data. Falling back to text-based matching."
            )
            # Retry with text-only fallback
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
                    request_messages, extracted_tokens, extracted_token_ids, pos, use_text_matching
                )

        # Fetch fresh logprobs with throttling
        tasks = [throttled_predict(pos) for pos in positions]
        results = await asyncio.gather(*tasks)
        fresh_predictions = dict(zip(positions, results, strict=False))

        logger.info(f"Starting verification of {actual_samples} sampled positions")

        logprob_pairs = []
        valid_pairs = 0
        problematic_positions = []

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
                # Text-based matching: match by token strings
                original_token_strs = []
                original_token_ids_for_strs = []
                original_logprobs_for_strs = []

                for top_logprob in top_logprobs_at_pos:
                    token_str = top_logprob.get("token", "")
                    if token_str:
                        original_token_strs.append(token_str)
                        # Use -1 as sentinel for missing token ID
                        original_token_ids_for_strs.append(-1)
                        original_logprobs_for_strs.append(top_logprob["logprob"])

                # Align by token strings
                original_map = dict(zip(original_token_strs, original_logprobs_for_strs, strict=False))
                fresh_map = dict(zip(fresh_token_strs, fresh_logprobs, strict=False))

                # Find common token strings
                common_tokens = set(original_token_strs) & set(fresh_token_strs)

                # Log if overlap is low
                if len(common_tokens) < 15:
                    problematic_positions.append((pos, len(common_tokens)))
                    logger.warning(
                        f"Low token overlap at position {pos}: "
                        f"{len(common_tokens)}/{len(original_token_strs)} tokens"
                    )

                # Create pairs for common tokens (limit to top 10)
                for token_str in list(common_tokens)[:10]:
                    # Build compact context string
                    context_text = "".join(extracted_tokens[:pos])[-50:]

                    pair = LogProbPair(
                        position=pos,
                        token_id=-1,  # No token ID in text-only mode
                        token_str=token_str,
                        logprob1=original_map[token_str],
                        logprob2=fresh_map[token_str],
                        context=context_text,
                    )

                    logprob_pairs.append(pair)
                    valid_pairs += 1

                    diff = original_map[token_str] - fresh_map[token_str]
                    logger.debug(
                        f"Token '{token_str}': "
                        f"orig={original_map[token_str]:.3f}, "
                        f"fresh={fresh_map[token_str]:.3f}, diff={diff:.3f}"
                    )
            else:
                # Token ID-based matching (original behavior)
                # Align token IDs between original and fresh
                original_map = dict(zip(original_token_ids, original_logprobs, strict=False))
                fresh_map = dict(zip(fresh_token_ids, fresh_logprobs, strict=False))

                # Find common token IDs
                common_token_ids = set(original_token_ids) & set(fresh_token_ids)

                # Log if overlap is low
                if len(common_token_ids) < 15:
                    problematic_positions.append((pos, len(common_token_ids)))
                    logger.warning(
                        f"Low token overlap at position {pos}: "
                        f"{len(common_token_ids)}/{len(original_token_ids)} tokens"
                    )

                # Create pairs for common tokens (limit to top 10)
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

        logger.info(
            f"Verification complete: {valid_pairs} valid pairs from {actual_samples} positions"
        )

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
    ) -> KSTestResult:
        """
        Complete verification pipeline.

        Args:
            request: The original request containing messages
            logprobs: The logprobs data in OpenAI format with content array
            n_samples: Target number of tokens to sample
            min_verifiable_positions: Minimum number of verifiable positions

        Returns:
            KSTestResult object
        """
        # Sample logprobs
        pairs = await self.sample_logprobs(request, logprobs, n_samples, min_verifiable_positions)

        if not pairs:
            raise InvalidLogprobsError("No valid logprob pairs could be generated for comparison")

        # Perform KS test
        result = self.perform_ks_test(pairs)

        return result
