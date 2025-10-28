"""
Log Probability Verifier

A tool for verifying LLM responses using log probability distribution comparison.
"""

from .core import ResponseVerifier
from .utils import InvalidLogprobsError, KSTestResult, LogProbPair

__version__ = "0.1.0"

__all__ = [
    "ResponseVerifier",
    "LogProbPair",
    "KSTestResult",
    "InvalidLogprobsError",
]
