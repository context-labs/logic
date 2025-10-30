"""
Data models for log probability verification.
"""

from dataclasses import dataclass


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
