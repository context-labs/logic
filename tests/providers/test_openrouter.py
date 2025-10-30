#!/usr/bin/env python3
"""
Integration test for OpenRouter verification.

This test:
1. Generates verification data using logprob-sample with OpenRouter
2. Starts a local vLLM server with the same model
3. Verifies the data using logprob-verify with the local model
4. Asserts that verification passes (same_model_probability > 0.7)

Example Usage:

# Should pass
python tests/providers/test_openrouter.py \
  --openrouter-model "meta-llama/llama-3.1-8b-instruct" \
  --local-model "meta-llama/llama-3.1-8b-instruct" \
  --test-sample-size 15 \
  --provider "Fireworks"

# Should fail
python tests/providers/test_openrouter.py \
  --openrouter-model "meta-llama/llama-3.1-8b-instruct" \
  --local-model "mistralai/Mistral-7B-Instruct-v0.3" \
  --test-sample-size 15 \
  --provider "InferenceNet"
"""

import argparse
import json
import logging
import os
import re
import subprocess
import sys
import time
import traceback
from contextlib import ExitStack
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import urllib.request

from src.log_utils import Logger  # noqa: E402
from src.vllm_utils import kill_vllm_server, start_vllm_server  # noqa: E402

# Default Configuration
DEFAULT_OPENROUTER_MODEL = "meta-llama/llama-3.1-8b-instruct"  # OpenRouter naming
DEFAULT_LOCAL_MODEL = "meta-llama/Llama-3.1-8B-Instruct"  # vLLM naming
OPENROUTER_ENDPOINT = "https://openrouter.ai/api/v1"
LOCAL_PORT = 8000
LOCAL_ENDPOINT = f"http://localhost:{LOCAL_PORT}/v1"
PROMPT = "Explain quantum computing in simple terms"

# Paths
VERIFICATION_DIR = Path(".verification_results")


def cleanup_old_results(logger: Logger):
    """Clean up old verification results and log files."""
    if VERIFICATION_DIR.exists():
        for f in VERIFICATION_DIR.glob("verification_data_*.json"):
            f.unlink()
        for f in VERIFICATION_DIR.glob("test_log_*.txt"):
            f.unlink()
        logger.print_info("Cleaned up old verification results and log files")


def get_openrouter_api_key(logger: Logger):
    """Get OpenRouter API key from environment."""
    api_key = os.environ.get("OPENROUTER_API_KEY")
    if not api_key:
        logger.print_error("OPENROUTER_API_KEY environment variable not set")
        logger.print_info("Please set your OpenRouter API key in one of:")
        logger.print_info("  1. .env file: OPENROUTER_API_KEY='your-key-here'")
        logger.print_info("  2. Environment: export OPENROUTER_API_KEY='your-key-here'")
        return None
    logger.print_info(f"OpenRouter API key: {api_key[:20]}...")
    return api_key


def run_logprob_sample_openrouter(openrouter_model, prompt, api_key, provider, logger: Logger, log_file: Path):
    """Run logprob-sample with OpenRouter."""
    logger.print_step("Running logprob-sample with OpenRouter")

    cmd = [
        "uv",
        "run",
        "logprob-sample",
        "--endpoint",
        OPENROUTER_ENDPOINT,
        "--model",
        openrouter_model,
        "--api-key",
        api_key,
        "--prompt",
        prompt,
        "--no-stream",  # OpenRouter may not return logprobs in streaming mode
        "--skip-token-ids",  # OpenRouter doesn't support return_tokens_as_token_ids
        "--log-file",
        str(log_file),  # Pass log file to capture subprocess logs
    ]

    # Add provider if specified
    if provider:
        cmd.extend(["--provider", provider])

    logger.print_info(f"OpenRouter Model: {openrouter_model}")
    if provider:
        logger.print_info(f"Provider: {provider}")
    # cmd is: [uv, run, logprob-sample, --endpoint, URL, --model, MODEL, --api-key, KEY, --prompt, TEXT, --no-stream, (--provider, PROVIDER)]
    # Hide the API key in the command output
    api_key_idx = cmd.index("--api-key")
    cmd_display = cmd[: api_key_idx + 1] + ["<hidden>"] + cmd[api_key_idx + 2 :]
    logger.print_info(f"Command: {' '.join(cmd_display)}")

    result = subprocess.run(cmd, capture_output=True, text=True)

    if result.returncode != 0:
        logger.print_error(f"logprob-sample failed with exit code {result.returncode}")
        if result.stdout:
            logger.print_error(f"stdout: {result.stdout}")
            logger.log_to_file(f"stdout: {result.stdout}")
        if result.stderr:
            logger.print_error(f"stderr: {result.stderr}")
            logger.log_to_file(f"stderr: {result.stderr}")
        logger.print_info("This might be an OpenRouter API issue. Try testing the API directly:")
        logger.print_info(f"  curl -X POST {OPENROUTER_ENDPOINT}/chat/completions \\")
        logger.print_info("    -H 'Authorization: Bearer YOUR_KEY' \\")
        logger.print_info("    -H 'Content-Type: application/json' \\")
        logger.print_info(
            f'    -d \'{{"model":"{openrouter_model}","messages":[{{"role":"user","content":"test"}}],"logprobs":true}}\''
        )
        return None

    # Log successful sample output
    if result.stdout:
        logger.log_to_file(f"logprob-sample stdout:\n{result.stdout}")
    if result.stderr:
        logger.log_to_file(f"logprob-sample stderr:\n{result.stderr}")

    logger.print_success("Sample generated successfully via OpenRouter")

    # Find the generated file
    verification_files = sorted(VERIFICATION_DIR.glob("verification_data_*.json"))
    if verification_files:
        latest_file = verification_files[-1]
        logger.print_info(f"Generated file: {latest_file}")

        # Verify that logprobs were actually returned
        try:
            with open(latest_file) as f:
                data = json.load(f)
                logprobs = data.get("response", {}).get("logprobs", {})
                content = logprobs.get("content", [])

                if not content or len(content) == 0:
                    logger.print_error("OpenRouter did not return logprobs data!")
                    logger.print_info("Possible causes:")
                    logger.print_info("  - The model or provider doesn't support logprobs")
                    logger.print_info("  - The API key doesn't have access to logprobs")
                    logger.print_info("  - Try a different model that explicitly supports logprobs")
                    return None

                logger.print_success(f"Verified: {len(content)} tokens with logprobs")
        except Exception as e:
            logger.print_error(f"Failed to validate logprobs: {e}")
            return None

        return latest_file
    else:
        logger.print_error("No verification file found")
        return None


def start_vllm_process(model, port, logger: Logger):
    """Start vLLM server process without waiting for health check."""
    logger.print_step(f"Starting local vLLM server with {model} on port {port} (background)")
    logger.print_info("Server starting in background...")

    cmd = [
        "python",
        "-m",
        "vllm.entrypoints.openai.api_server",
        "--model",
        model,
        "--port",
        str(port),
    ]

    process = subprocess.Popen(
        cmd,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        text=True,
    )

    logger.print_info(f"vLLM process started (PID: {process.pid})")
    return process


def wait_for_vllm_health(process, port, logger: Logger, max_attempts=60):
    """Wait for vLLM server to become healthy."""
    logger.print_step(f"Waiting for vLLM server to be healthy on port {port}")
    logger.print_info("Checking health endpoint...")

    for attempt in range(max_attempts):
        try:
            urllib.request.urlopen(f"http://localhost:{port}/health", timeout=1)
            logger.print_success(f"vLLM server is healthy and ready (PID: {process.pid})")
            return True
        except Exception:
            if process.poll() is not None:
                logger.print_error("vLLM server process died during startup")
                return False

            if attempt < max_attempts - 1:
                if attempt == 0:
                    logger.print_info("Waiting for vLLM to be ready (downloading model if needed)...")
                elif attempt % 5 == 0:
                    logger.print_info(f"Still waiting... ({attempt}/{max_attempts} attempts)")
                time.sleep(2)
            else:
                logger.print_error("vLLM server failed to become healthy (timeout)")
                process.terminate()
                return False

    return False


def start_vllm(model, port, logger: Logger):
    """Start vLLM server using shared utilities."""
    logger.print_step(f"Starting local vLLM server with {model} on port {port}")
    logger.print_info("Waiting for server to start...")
    try:
        process = start_vllm_server(model, port, verbose=False)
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
    logger.print_success("vLLM server stopped")


def run_logprob_verify(verification_file, verifier_endpoint, verifier_model, logger: Logger, log_file: Path):
    """Run logprob-verify command."""
    logger.print_step("Running logprob-verify with local vLLM")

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
        "--text-only-matching",  # OpenRouter doesn't provide token IDs
        "--log-file",
        str(log_file),  # Pass log file to capture subprocess logs
    ]

    logger.print_info(f"Local Verifier Model: {verifier_model}")
    logger.print_info(f"Command: {' '.join(cmd)}")

    result = subprocess.run(cmd, capture_output=True, text=True)

    logger.print_info("Verification output:")
    logger.print(result.stdout)

    if result.stderr:
        logger.print_info("stderr:")
        logger.print(result.stderr)

    return result


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description="Integration test for OpenRouter verification")
    parser.add_argument(
        "--openrouter-model",
        default=DEFAULT_OPENROUTER_MODEL,
        help=f"Model name for OpenRouter (default: {DEFAULT_OPENROUTER_MODEL})",
    )
    parser.add_argument(
        "--local-model",
        default=DEFAULT_LOCAL_MODEL,
        help=f"Model name for local vLLM (default: {DEFAULT_LOCAL_MODEL})",
    )
    parser.add_argument(
        "--test-sample-size",
        type=int,
        default=1,
        help="Number of samples to generate and verify (default: 1)",
    )
    parser.add_argument(
        "--provider",
        help="Provider to use for OpenRouter (required if sample size > 1)",
    )
    return parser.parse_args()


def main():
    """Main test function."""
    # Load environment variables from .env file (override shell variables)
    load_dotenv(override=True)

    args = parse_args()

    openrouter_model = args.openrouter_model
    local_model = args.local_model
    test_sample_size = args.test_sample_size
    provider = args.provider

    # Create verification directory
    VERIFICATION_DIR.mkdir(exist_ok=True)

    # Create log file and set up logger
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_filename = VERIFICATION_DIR / f"test_log_{timestamp}.txt"

    with Logger(enable_colors=True) as logger:
        # Set up file logging to capture ALL logs at DEBUG level
        logger.setup_file_logging(log_filename)

        # Clean up old files
        cleanup_old_results(logger)

        # Validate that provider is provided if sample size > 1
        if test_sample_size > 1 and not provider:
            logger.print_error("--provider flag is required when --test-sample-size > 1")
            logger.print_info("This ensures all samples use the same provider for consistency")
            return 1

        header = f"\n{'=' * 60}\nIntegration Test: OpenRouter Verification\n{'=' * 60}"
        logger.print(header)

        logger.print_info(f"Log file: {log_filename}")
        logger.print_info(f"OpenRouter Model: {openrouter_model}")
        logger.print_info(f"Local Model:      {local_model}")
        logger.print_info(f"Test Sample Size: {test_sample_size}")
        if provider:
            logger.print_info(f"Provider:         {provider}")

        vllm_process = None

        try:
            # Get OpenRouter API key
            api_key = get_openrouter_api_key(logger)
            if not api_key:
                return 1

            # Step 1: Start local vLLM server process in background (non-blocking)
            # This allows it to start up in parallel while we generate OpenRouter samples
            vllm_process = start_vllm_process(local_model, LOCAL_PORT, logger)
            if not vllm_process:
                logger.print_error("Failed to start local vLLM server process")
                return 1

            # Step 2: Generate all samples from OpenRouter (while vLLM is starting in background)
            logger.print_step(f"Generating {test_sample_size} samples from OpenRouter")
            verification_files = []
            for i in range(test_sample_size):
                logger.print_info(f"Generating sample {i + 1}/{test_sample_size}...")
                verification_file = run_logprob_sample_openrouter(
                    openrouter_model, PROMPT, api_key, provider, logger, log_filename
                )
                if not verification_file:
                    logger.print_error(
                        f"Failed to generate verification data {i + 1}/{test_sample_size} from OpenRouter"
                    )
                    return 1
                verification_files.append(verification_file)

            logger.print_success(f"Generated all {test_sample_size} samples from OpenRouter")

            # Step 3: Ensure vLLM server is healthy before verification
            if not wait_for_vllm_health(vllm_process, LOCAL_PORT, logger):
                logger.print_error("vLLM server failed to become healthy")
                return 1

            # Step 4: Verify all samples through the vLLM instance
            logger.print_step(f"Verifying {len(verification_files)} samples")
            passed = 0
            failed = 0
            uncertain = 0

            for i, verification_file in enumerate(verification_files):
                logger.print_info(f"Verifying sample {i + 1}/{len(verification_files)}...")
                result = run_logprob_verify(verification_file, LOCAL_ENDPOINT, local_model, logger, log_filename)

                if result.returncode == 0:
                    passed += 1
                    logger.print_success(f"Sample {i + 1}: PASSED")
                elif result.returncode == 2:
                    uncertain += 1
                    logger.print_error(f"Sample {i + 1}: UNCERTAIN")
                else:
                    failed += 1
                    logger.print_error(f"Sample {i + 1}: FAILED")

            # Step 5: Report overall results
            logger.print_step("Overall Results for provider: " + provider)
            logger.print_info(f"Total samples:   {len(verification_files)}")
            logger.print_success(f"Passed:          {passed}")
            logger.print_error(f"Failed:          {failed}")
            logger.print_error(f"Uncertain:       {uncertain}")

            success_rate = (passed / len(verification_files)) * 100 if verification_files else 0
            logger.print_info(f"Success rate:    {success_rate:.1f}%")

            # Consider test successful if all samples passed
            if passed == len(verification_files):
                logger.print_success("\n✓ All samples verified successfully!")
                return 0
            elif passed > 0:
                logger.print_error(f"\n✗ Only {passed}/{len(verification_files)} samples passed")
                return 1
            else:
                logger.print_error("\n✗ No samples passed verification")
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
            logger.print(f"Full log saved to: {log_filename}")


if __name__ == "__main__":
    sys.exit(main())
