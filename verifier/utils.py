"""
Utility functions and data models for log probability verification.
"""

from dataclasses import dataclass
from typing import Any


@dataclass
class LogProbPair:
    """Stores a pair of log probabilities from two sources for comparison."""

    position: int
    token_id: int
    token_str: str
    logprob1: float  # From original data
    logprob2: float  # From verification query
    context: str


@dataclass
class KSTestResult:
    """Results from Kolmogorov-Smirnov statistical test."""

    statistic: float
    p_value: float
    n_samples: int
    mean_diff: float
    std_diff: float
    max_abs_diff: float
    correlation: float
    correlation_p_value: float
    same_model_probability: float

    def interpret(self) -> str:
        """Provide human-readable interpretation of results."""
        prob = self.same_model_probability

        if prob > 0.9:
            verdict = "PASS"
            confidence = "high"
            interpretation = "The responses are very likely from the same model."
        elif prob > 0.7:
            verdict = "LIKELY PASS"
            confidence = "medium"
            interpretation = "The responses are probably from the same model."
        elif prob > 0.3:
            verdict = "UNCERTAIN"
            confidence = "low"
            interpretation = "Cannot determine with confidence. Consider increasing n_samples."
        elif prob > 0.1:
            verdict = "LIKELY FAIL"
            confidence = "medium"
            interpretation = "The responses are probably from different models."
        else:
            verdict = "FAIL"
            confidence = "high"
            interpretation = "The responses are very likely from different models."

        return (
            f"Verdict: {verdict} (confidence: {confidence})\n"
            f"Interpretation: {interpretation}\n"
            f"Same Model Probability: {prob:.4f}\n"
            f"KS Test p-value: {self.p_value:.4f}\n"
            f"KS Statistic: {self.statistic:.4f}\n"
            f"Correlation: {self.correlation:.4f}\n"
            f"Mean Difference: {self.mean_diff:.6f}\n"
            f"Max Absolute Difference: {self.max_abs_diff:.6f}"
        )


class InvalidLogprobsError(Exception):
    """Raised when provided logprobs are invalid for verification."""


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
        prefix, id_str = token_id_str.split(":")
        return int(id_str)
    except Exception as e:
        raise ValueError(f"Invalid token_id string format: {token_id_str}") from e


def infer_token_id_from_string(
    token_str: str, tokenizer, previous_token_ids: list[int] = None
) -> int | None:
    """
    Infer token ID from a token string using the tokenizer.

    This is a fallback for APIs like OpenRouter that don't return token IDs.

    Args:
        token_str: The token string to convert
        tokenizer: The tokenizer to use for encoding
        previous_token_ids: Optional list of previous token IDs for context

    Returns:
        The inferred token ID, or None if it cannot be determined
    """
    try:
        # Try direct encoding of the token string
        encoded = tokenizer.encode(token_str, add_special_tokens=False)

        # If we get exactly one token, that's likely the right ID
        if len(encoded) == 1:
            return encoded[0]

        # If we get multiple tokens, it might be because the tokenizer needs context
        # or the token string needs special handling
        if len(encoded) > 1:
            # Sometimes the token needs to be encoded with context
            # Try encoding with previous context if available
            if previous_token_ids:
                context_str = tokenizer.decode(
                    previous_token_ids[-5:] if len(previous_token_ids) > 5 else previous_token_ids
                )
                full_str = context_str + token_str
                full_encoded = tokenizer.encode(full_str, add_special_tokens=False)

                # The new token should be at the end
                if len(full_encoded) > len(
                    previous_token_ids[-5:] if len(previous_token_ids) > 5 else previous_token_ids
                ):
                    # Get the last N tokens where N is the number we expect
                    expected_new_tokens = len(full_encoded) - len(
                        previous_token_ids[-5:]
                        if len(previous_token_ids) > 5
                        else previous_token_ids
                    )
                    if expected_new_tokens == 1:
                        return full_encoded[-1]

            # If context doesn't help, just return the first token
            # This is a best-effort fallback
            return encoded[0]

        # Empty encoding, cannot determine
        return None

    except Exception:
        return None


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
