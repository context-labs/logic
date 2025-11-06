#!/usr/bin/env python3
"""
Compare two logprobs files and display statistical verification results.

This script demonstrates the statistical verification without needing to run vLLM.
It loads pre-generated sample and verification response files and performs the
statistical comparison.
"""

import asyncio
import json
import sys
from pathlib import Path

import click

# Add src to path
REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.core import ResponseVerifier


@click.command()
@click.option(
    "--sample-file",
    "-s",
    required=True,
    type=click.Path(exists=True),
    help="Path to sample response JSON file (from logprob-sample)",
)
@click.option(
    "--verify-file",
    "-v",
    required=True,
    type=click.Path(exists=True),
    help="Path to verification results JSON file (from logprob-verify with --output)",
)
@click.option(
    "--color/--no-color",
    default=True,
    help="Enable colored output (default: True)",
)
def cli(sample_file: str, verify_file: str, color: bool):
    """
    Compare logprobs from sample and verification files.

    This demonstrates the statistical verification process using pre-generated data,
    without needing to run vLLM or make API calls.

    Examples:

        # Compare success case
        python scripts/compare_logprobs.py \\
            -s logprobs/success_sample.json \\
            -v logprobs/success_verify.json

        # Compare failure case
        python scripts/compare_logprobs.py \\
            -s logprobs/failure_sample.json \\
            -v logprobs/failure_verify.json
    """
    # Color codes
    if color:
        GREEN = "\033[92m"
        YELLOW = "\033[93m"
        RED = "\033[91m"
        BLUE = "\033[94m"
        BOLD = "\033[1m"
        RESET = "\033[0m"
    else:
        GREEN = YELLOW = RED = BLUE = BOLD = RESET = ""

    click.echo(f"{BOLD}=== Log Probability Verification Comparison ==={RESET}\n")

    # Load sample file
    click.echo(f"Loading sample data from: {sample_file}")
    try:
        with open(sample_file) as f:
            sample_data = json.load(f)
    except Exception as e:
        click.echo(f"{RED}Error loading sample file: {e}{RESET}", err=True)
        sys.exit(1)

    # Load verification file
    click.echo(f"Loading verification data from: {verify_file}")
    try:
        with open(verify_file) as f:
            verify_data = json.load(f)
    except Exception as e:
        click.echo(f"{RED}Error loading verification file: {e}{RESET}", err=True)
        sys.exit(1)

    # Display information
    click.echo()
    original_model = sample_data.get("request", {}).get("model") or sample_data.get(
        "metadata", {}
    ).get("model", "unknown")
    verifier_model = verify_data.get("verifier_model", "unknown")

    click.echo(f"{BLUE}Original model:{RESET} {original_model}")
    click.echo(f"{BLUE}Verifier model:{RESET} {verifier_model}")

    sample_response = sample_data.get("response", {})
    if "logprobs" in sample_response:
        click.echo(
            f"{BLUE}Tokens in response:{RESET} {len(sample_response.get('logprobs', {}).get('content', []))}"
        )

    result = verify_data.get("result", {})
    click.echo(f"{BLUE}Samples compared:{RESET} {result.get('n_samples', 'N/A')}")
    click.echo()

    # Display results
    click.echo(f"{BOLD}=== Verification Results ==={RESET}\n")

    prob = result.get("same_model_probability", 0)

    # Determine verdict and color
    if prob > 0.9:
        verdict = f"{GREEN}✓ PASS{RESET}"
        verdict_detail = "The responses are very likely from the same model."
    elif prob > 0.7:
        verdict = f"{GREEN}✓ LIKELY PASS{RESET}"
        verdict_detail = "The responses are probably from the same model."
    elif prob > 0.3:
        verdict = f"{YELLOW}? UNCERTAIN{RESET}"
        verdict_detail = "Cannot determine with confidence."
    elif prob > 0.1:
        verdict = f"{RED}✗ LIKELY FAIL{RESET}"
        verdict_detail = "The responses are probably from different models."
    else:
        verdict = f"{RED}✗ FAIL{RESET}"
        verdict_detail = "The responses are very likely from different models."

    click.echo(f"{BOLD}Verdict:{RESET} {verdict}")
    click.echo(f"{verdict_detail}\n")

    click.echo(f"{BOLD}Statistical Metrics:{RESET}")
    click.echo(f"  Same Model Probability: {prob:.4f}")
    click.echo(f"  KS Test p-value:        {result.get('p_value', 0):.4f}")
    click.echo(f"  KS Statistic:           {result.get('statistic', 0):.4f}")
    click.echo(f"  Correlation:            {result.get('correlation', 0):.4f}")
    click.echo(f"  Mean Difference:        {result.get('mean_diff', 0):.6f}")
    click.echo(f"  Std Difference:         {result.get('std_diff', 0):.6f}")
    click.echo(f"  Max Abs Difference:     {result.get('max_abs_diff', 0):.6f}")
    click.echo(f"  Samples Compared:       {result.get('n_samples', 0)}")

    click.echo(f"\n{BOLD}Interpretation Guide:{RESET}")
    click.echo("  • same_model_probability > 0.9:  Strong evidence of same model")
    click.echo("  • same_model_probability 0.7-0.9: Likely same model")
    click.echo("  • same_model_probability 0.3-0.7: Uncertain, need more samples")
    click.echo("  • same_model_probability < 0.3:  Likely different models")

    # Show response excerpt
    if "response" in verify_data:
        verify_response = verify_data["response"]
        if "content" in verify_response:
            click.echo(f"\n{BOLD}Response Excerpt:{RESET}")
            content = verify_response["content"]
            excerpt = content[:200] + "..." if len(content) > 200 else content
            click.echo(f"  {excerpt}")

    # Exit code based on result
    if prob > 0.7:
        sys.exit(0)  # Pass
    elif prob > 0.3:
        sys.exit(2)  # Uncertain
    else:
        sys.exit(1)  # Fail


if __name__ == "__main__":
    cli()
