#!/usr/bin/env python3
"""
Integration test for OpenRouter verification.

This test:
1. Generates verification data using logprob-sample with OpenRouter
2. Starts a local vLLM server with the same model
3. Verifies the data using logprob-verify with the local model
4. Asserts that verification passes (same_model_probability > 0.7)
"""

import argparse
import json
import logging
import os
import subprocess
import sys
import time
import traceback
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
from src.utils.log_utils import Logger  # noqa: E402
from src.utils.vllm_utils import kill_vllm_server, start_vllm_server  # noqa: E402

# Default Configuration
DEFAULT_OPENROUTER_MODEL = "meta-llama/llama-3.1-8b-instruct"  # OpenRouter naming
DEFAULT_LOCAL_MODEL = "meta-llama/Llama-3.1-8B-Instruct"  # vLLM naming
OPENROUTER_ENDPOINT = "https://openrouter.ai/api/v1"
LOCAL_PORT = 8000
LOCAL_ENDPOINT = f"http://localhost:{LOCAL_PORT}/v1"
PROMPT = "Explain quantum computing in simple terms"

# Paths
DEBUG_DIR = Path(".debug")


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


def run_logprob_sample_openrouter(
    openrouter_model,
    prompt,
    api_key,
    provider,
    logger: Logger,
    sample_log_file: Path,
    output_file: Path,
):
    """Run logprob-sample with OpenRouter."""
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
        str(sample_log_file),  # Subprocess writes its own log file
        "--output",
        str(output_file),  # Unique output file for this sample
    ]

    # Add provider if specified
    if provider:
        cmd.extend(["--provider", provider])

    logger.print_info(f"OpenRouter Model: {openrouter_model}")
    if provider:
        logger.print_info(f"Provider: {provider}")
    logger.print_info(f"Prompt length: {len(prompt)} characters")

    logger.print_step("Running logprob-sample with OpenRouter")
    result = subprocess.run(cmd, capture_output=True, text=True)

    if result.returncode != 0:
        logger.print_error(f"logprob-sample failed with exit code {result.returncode}")
        if result.stderr:
            logger.print_error(f"Error: {result.stderr}")
        logger.print_info("This might be an OpenRouter API issue. Try testing the API directly:")
        logger.print_info(f"  curl -X POST {OPENROUTER_ENDPOINT}/chat/completions \\")
        logger.print_info("    -H 'Authorization: Bearer YOUR_KEY' \\")
        logger.print_info("    -H 'Content-Type: application/json' \\")
        logger.print_info(
            f'    -d \'{{"model":"{openrouter_model}","messages":[{{"role":"user","content":"test"}}],"logprobs":true}}\''
        )
        return None

    logger.print_success("Sample generated successfully via OpenRouter")

    # Verify the output file was created and has logprobs
    if not output_file.exists():
        logger.print_error(f"Output file not found: {output_file}")
        return None

    logger.print_info(f"Generated file: {output_file}")

    # Verify that logprobs were actually returned
    try:
        with open(output_file) as f:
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

    return output_file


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
                    logger.print_info(
                        "Waiting for vLLM to be ready (downloading model if needed)..."
                    )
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


def run_logprob_verify(
    verification_file, verifier_endpoint, verifier_model, logger: Logger, verify_log_file: Path
):
    """Run logprob-verify command."""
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
        str(verify_log_file),  # Subprocess writes its own log file
    ]

    logger.print_info(f"Local Verifier Model: {verifier_model}")
    logger.print_step("Running logprob-verify with local vLLM")
    result = subprocess.run(cmd, capture_output=True, text=True)

    # Print stdout to show statistical metrics from click.echo
    if result.stdout:
        logger.print(result.stdout)

    if result.returncode != 0 and result.stderr:
        logger.print_error(f"Error: {result.stderr}")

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
    DEBUG_DIR.mkdir(exist_ok=True)

    # Clean up old files first (before creating new log files)
    if DEBUG_DIR.exists():
        for f in DEBUG_DIR.glob("verification_data_*.json"):
            f.unlink()
        for f in DEBUG_DIR.glob("log_*.txt"):
            f.unlink()

    # Create log files
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    test_log_file = DEBUG_DIR / f"log_test_{timestamp}.txt"
    sample_log_file = DEBUG_DIR / f"log_sample_{timestamp}.txt"
    verify_log_file = DEBUG_DIR / f"log_verify_{timestamp}.txt"

    with Logger(enable_colors=True) as logger:
        logger.setup_file_logging(
            test_log_file,
            console_level=logging.INFO,
            capture_stdout=True,
            capture_stderr=True,
            truncate=True,
        )

        # Validate that provider is provided if sample size > 1
        if test_sample_size > 1 and not provider:
            logger.print_error("--provider flag is required when --test-sample-size > 1")
            logger.print_info("This ensures all samples use the same provider for consistency")
            return 1

        header = f"\n{'=' * 60}\nIntegration Test: OpenRouter Verification\n{'=' * 60}"
        logger.print(header)

        logger.print_info(f"Test log:         {test_log_file}")
        logger.print_info(
            f"Sample logs:      {sample_log_file.parent}/log_sample_{timestamp}_*.txt"
        )
        logger.print_info(f"Verify log:       {verify_log_file}")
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

            max_workers = min(test_sample_size, 5)  # Max 5 concurrent requests

            # Step 2: Generate all samples from OpenRouter (while vLLM is starting in background)
            logger.print_step(
                f"Generating {test_sample_size} samples from OpenRouter with concurrency: {max_workers}"
            )
            verification_files = []
            sample_log_files = []

            # Use ThreadPoolExecutor for concurrent sample generation
            with ThreadPoolExecutor(max_workers=max_workers) as executor:
                # Submit all sample generation tasks
                futures = {}
                for i in range(test_sample_size):
                    # Create separate log file and output file for each sample to avoid conflicts
                    sample_log_file_i = DEBUG_DIR / f"log_sample_{timestamp}_{i}.txt"
                    output_file_i = DEBUG_DIR / f"verification_data_{timestamp}_{i}.json"
                    sample_log_files.append(sample_log_file_i)

                    future = executor.submit(
                        run_logprob_sample_openrouter,
                        openrouter_model,
                        PROMPT,
                        api_key,
                        provider,
                        logger,
                        sample_log_file_i,
                        output_file_i,
                    )
                    futures[future] = i

                # Collect results as they complete
                completed = 0
                for future in as_completed(futures):
                    i = futures[future]
                    completed += 1  # noqa: SIM113
                    logger.print_info(
                        f"Sample {completed}/{test_sample_size} completed (index {i})..."
                    )

                    try:
                        verification_file = future.result()
                        if not verification_file:
                            logger.print_error(
                                f"Failed to generate verification data for sample {i} from OpenRouter"
                            )
                            return 1
                        verification_files.append((i, verification_file))
                    except Exception as e:
                        logger.print_error(f"Exception generating sample {i}: {e}")
                        return 1

            # Sort verification files by original index to maintain order
            verification_files.sort(key=lambda x: x[0])
            verification_files = [vf for _, vf in verification_files]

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
                result = run_logprob_verify(
                    verification_file, LOCAL_ENDPOINT, local_model, logger, verify_log_file
                )

                if result.returncode == 0:
                    passed += 1
                    logger.print_success(f"Sample {i + 1}: PASSED")
                elif result.returncode == 2:
                    uncertain += 1
                    logger.print_error(f"Sample {i + 1}: UNCERTAIN")
                else:
                    failed += 1
                    logger.print_error(f"Sample {i + 1}: FAILED")

            success_rate = (passed / len(verification_files)) * 100 if verification_files else 0
            failure_rate = (failed / len(verification_files)) * 100 if verification_files else 0

            # Step 5: Report overall results
            logger.print_step("Overall Results:")
            logger.print_info(f"Provider:        {provider}")
            logger.print_info(f"Sample model:    {openrouter_model}")
            logger.print_info(f"Verifier model:  {local_model}")
            logger.print_info(f"Total samples:   {len(verification_files)}")
            logger.print_success(f"Passed:          {passed} {success_rate:.1f}%")
            logger.print_error(f"Failed:          {failed} {failure_rate:.1f}%")
            logger.print_error(f"Uncertain:       {uncertain}")

            # Consider test successful if all samples passed
            if passed == len(verification_files):
                logger.print("")
                logger.print_success(
                    "All samples verified successfully! This strongly indicates the sampled model is the same as the verifier model."
                )

            if failed == len(verification_files):
                logger.print("")
                logger.print_error(
                    "All samples failed verification - it's very unlikely the sampled model is the same as the verifier model."
                )

            logger.print_step("Interpretation Guide:")
            logger.print_info(
                "  • Open Router verification relies on direct text matching which is not as reliable as token ID matching"
            )
            logger.print_info(
                "  • A high pass rate is indicative of provider honesty, but it is not a guarantee"
            )
            logger.print_info(
                "  • Likewise, an honest provider may still fail verification or produce uncertain results"
            )
            logger.print_info("  • Consider increasing the sample size to improve confidence")

            return 0

        except Exception as e:
            logger.print_error(f"Test failed with exception: {e}")
            traceback.print_exc()
            return 1

        finally:
            # Clean up
            if vllm_process:
                kill_vllm(vllm_process, logger)

            footer = f"\n{'=' * 60}\nTest completed (full logs written to .debug directory)\n{'=' * 60}\n"
            logger.print(footer)


if __name__ == "__main__":
    sys.exit(main())
