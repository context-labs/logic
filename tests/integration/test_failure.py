#!/usr/bin/env python3
"""
Integration test for failed verification (different models).

This test:
1. Starts a vLLM server with model A
2. Generates verification data using logprob-sample
3. Stops the server and starts a new one with model B (different model)
4. Verifies the data using logprob-verify with model B
5. Asserts that verification fails (same_model_probability < 0.3)
"""

import argparse
import contextlib
import logging
import subprocess
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.utils.log_utils import Logger  # noqa: E402
from src.utils.vllm_utils import kill_vllm_server, start_vllm_server  # noqa: E402

# Default Model Configuration
DEFAULT_SAMPLING_MODEL = "Qwen/Qwen2-1.5B-Instruct"
DEFAULT_VERIFIER_MODEL = "meta-llama/Llama-3.1-8B-Instruct"
PORT = 8000
PROMPT = "Explain quantum computing in simple terms"
ENDPOINT = f"http://localhost:{PORT}/v1"

# Paths
DEBUG_DIR = Path(".debug")


def cleanup_old_results(logger: Logger):
    """Clean up old verification results."""
    if DEBUG_DIR.exists():
        for f in DEBUG_DIR.glob("verification_data_*.json"):
            f.unlink()
        for f in DEBUG_DIR.glob("log_*.txt"):
            f.unlink()
        logger.print_info("Cleaned up old verification results")


def start_vllm(model, port, logger: Logger):
    """Start vLLM server using shared utilities."""
    logger.print_step(f"Starting vLLM server with {model} on port {port}")
    logger.print_info("Waiting for server to start...")
    try:
        process = start_vllm_server(model, port, verbose=True)
    except SystemExit:
        logger.print_error("Server failed to start")
        return None

    logger.print_success("vLLM server started successfully")
    return process


def kill_vllm(process, logger: Logger):
    """Kill vLLM server process using shared utilities."""
    if not process:
        return

    logger.print_step("Stopping vLLM server")
    kill_vllm_server(process, verbose=False)

    # Also kill any lingering vLLM processes on this port
    with contextlib.suppress(BaseException):
        subprocess.run(
            ["pkill", "-f", f"vllm.entrypoints.openai.api_server.*--port {PORT}"],
            capture_output=True,
        )

    # Wait a bit for port to be released
    time.sleep(2)
    logger.print_success("vLLM server stopped")


def run_logprob_sample(
    endpoint, model, prompt, logger: Logger, log_file: Path, output_file: Path
):
    """Run logprob-sample command."""
    logger.print_step("Running logprob-sample")

    cmd = [
        "uv",
        "run",
        "logprob-sample",
        "--endpoint",
        endpoint,
        "--model",
        model,
        "--prompt",
        prompt,
        "--log-file",
        str(log_file),
        "--output",
        str(output_file),
    ]

    logger.print_info(f"Command: {' '.join(cmd)}")

    result = subprocess.run(cmd, capture_output=True, text=True)

    if result.returncode != 0:
        logger.print_error(f"logprob-sample failed with exit code {result.returncode}")
        logger.print_error(f"stderr: {result.stderr}")
        return None

    logger.print_success("Sample generated successfully")

    # Verify the output file was created
    if not output_file.exists():
        logger.print_error(f"Output file not found: {output_file}")
        return None

    logger.print_info(f"Generated file: {output_file}")
    return output_file


def run_logprob_verify(
    verification_file,
    verifier_endpoint,
    verifier_model,
    logger: Logger,
    log_file: Path,
    output_file: Path,
):
    """Run logprob-verify command."""
    logger.print_step("Running logprob-verify")

    cmd = [
        "uv",
        "run",
        "logprob-verify",
        "-f",
        str(verification_file),
        "--verifier-endpoint",
        verifier_endpoint,
        "--verifier-model",
        verifier_model,
        "--n-samples",
        "30",
        "--log-file",
        str(log_file),
        "--output",
        str(output_file),
    ]

    logger.print_info(f"Command: {' '.join(cmd)}")

    result = subprocess.run(cmd, capture_output=True, text=True)

    logger.print_info("Verification output:")
    print(result.stdout)

    if result.stderr:
        logger.print_info("stderr:")
        print(result.stderr)

    return result


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Integration test for failed verification (different models)"
    )
    parser.add_argument(
        "--sampling-model",
        default=DEFAULT_SAMPLING_MODEL,
        help=f"Model to use for sampling (default: {DEFAULT_SAMPLING_MODEL})",
    )
    parser.add_argument(
        "--verifier-model",
        default=DEFAULT_VERIFIER_MODEL,
        help=f"Model to use for verification (default: {DEFAULT_VERIFIER_MODEL})",
    )
    return parser.parse_args()


def main():
    """Main test function."""
    args = parse_args()

    sampling_model = args.sampling_model
    verifier_model = args.verifier_model

    # Create verification directory
    DEBUG_DIR.mkdir(exist_ok=True)

    # Create log files
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    test_log_file = DEBUG_DIR / f"log_test_{timestamp}.txt"
    sample_log_file = DEBUG_DIR / f"log_sample_{timestamp}.txt"
    verify_log_file = DEBUG_DIR / f"log_verify_{timestamp}.txt"
    output_file = DEBUG_DIR / f"verification_data_{timestamp}.json"
    verify_results_file = DEBUG_DIR / f"verification_results_{timestamp}.json"

    with Logger(enable_colors=True) as logger:
        logger.setup_file_logging(
            test_log_file,
            console_level=logging.INFO,
            capture_stdout=True,
            capture_stderr=True,
            truncate=True,
        )

        header = (
            f"\n{'=' * 60}\nIntegration Test: FAILED VERIFICATION (Different Models)\n{'=' * 60}"
        )
        logger.print(header)

        logger.print_info(f"Test log:             {test_log_file}")
        logger.print_info(f"Sample log:           {sample_log_file}")
        logger.print_info(f"Verify log:           {verify_log_file}")
        logger.print_info(f"Verification data:    {output_file}")
        logger.print_info(f"Verification results: {verify_results_file}")
        logger.print_info(f"Sampling Model:       {sampling_model}")
        logger.print_info(f"Verification Model:   {verifier_model}")

        vllm_process = None

        try:
            # Clean up old results
            cleanup_old_results(logger)

            # Start vLLM server with sampling model
            vllm_process = start_vllm(sampling_model, PORT, logger)
            if not vllm_process:
                logger.print_error("Failed to start vLLM server")
                return 1

            # Run logprob-sample with first model
            verification_file = run_logprob_sample(
                ENDPOINT, sampling_model, PROMPT, logger, sample_log_file, output_file
            )
            if not verification_file:
                logger.print_error("Failed to generate verification data")
                return 1

            # Stop the first vLLM server
            kill_vllm(vllm_process, logger)
            vllm_process = None

            # Start vLLM server with verification model (different model)
            vllm_process = start_vllm(verifier_model, PORT, logger)
            if not vllm_process:
                logger.print_error("Failed to start vLLM server with verifier model")
                return 1

            # Run logprob-verify with second model
            result = run_logprob_verify(
                verification_file,
                ENDPOINT,
                verifier_model,
                logger,
                verify_log_file,
                verify_results_file,
            )

            # Parse the verification result
            logger.print_step("Checking verification results")

            # The verify command returns exit code 0 for pass, 1 for fail, 2 for uncertain
            if result.returncode == 1:
                logger.print_success("Verification FAILED as expected (exit code 1)")
                logger.print_success("Test completed successfully!")
                return 0
            elif result.returncode == 2:
                logger.print_error("Verification UNCERTAIN (exit code 2)")
                logger.print_error("Expected a clear FAIL for different models.")
                logger.print_error(
                    "This might happen with very similar models. Consider using more distinct models."
                )
                return 1
            else:
                logger.print_error(f"Verification PASSED (exit code {result.returncode})")
                logger.print_error("Expected: FAIL (different models should NOT verify)")
                logger.print_error(f"Sampling model: {sampling_model}")
                logger.print_error(f"Verifier model: {verifier_model}")
                return 1

        except Exception as e:
            logger.print_error(f"Test failed with exception: {e}")
            traceback.print_exc()
            return 1

        finally:
            # Clean up
            if vllm_process:
                kill_vllm(vllm_process, logger)

            footer = f"\n{'=' * 60}\nTest completed\n{'=' * 60}\n"
            logger.print(footer)
            logger.print_step("Debug logs and data written to:")
            logger.print_info(f"Test log:             {test_log_file}")
            logger.print_info(f"Sample log:           {sample_log_file}")
            logger.print_info(f"Verify log:           {verify_log_file}")
            logger.print_info(f"Verification data:    {output_file}")
            logger.print_info(f"Verification results: {verify_results_file}")


if __name__ == "__main__":
    sys.exit(main())
