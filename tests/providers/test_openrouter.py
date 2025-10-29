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
import os
import subprocess
import sys
import time
from contextlib import ExitStack
from pathlib import Path

from dotenv import load_dotenv

# Default Configuration
DEFAULT_OPENROUTER_MODEL = "meta-llama/llama-3.1-8b-instruct"  # OpenRouter naming
DEFAULT_LOCAL_MODEL = "meta-llama/Llama-3.1-8B-Instruct"  # vLLM naming
OPENROUTER_ENDPOINT = "https://openrouter.ai/api/v1"
LOCAL_PORT = 8000
LOCAL_ENDPOINT = f"http://localhost:{LOCAL_PORT}/v1"
PROMPT = "Explain quantum computing in simple terms"

# Paths
VERIFICATION_DIR = Path(".verification_results")
LOG_FILE = None  # Global log file handle

# Colors for output
GREEN = "\033[92m"
RED = "\033[91m"
YELLOW = "\033[93m"
BLUE = "\033[94m"
RESET = "\033[0m"


def log_to_file(msg, prefix=""):
    """Write message to log file."""
    if LOG_FILE:
        # Strip ANSI color codes for log file
        import re

        clean_msg = re.sub(r"\033\[[0-9;]+m", "", msg)
        LOG_FILE.write(f"{prefix}{clean_msg}\n")
        LOG_FILE.flush()


def print_step(msg):
    """Print a step message."""
    print(f"\n{BLUE}>>> {msg}{RESET}")
    log_to_file(msg, "\n>>> ")


def print_success(msg):
    """Print a success message."""
    print(f"{GREEN}✓ {msg}{RESET}")
    log_to_file(msg, "✓ ")


def print_error(msg):
    """Print an error message."""
    print(f"{RED}✗ {msg}{RESET}")
    log_to_file(msg, "✗ ")


def print_info(msg):
    """Print an info message."""
    print(f"{YELLOW}  {msg}{RESET}")
    log_to_file(msg, "  ")


def cleanup_old_results():
    """Clean up old verification results."""
    if VERIFICATION_DIR.exists():
        for f in VERIFICATION_DIR.glob("verification_data_*.json"):
            f.unlink()
        print_info("Cleaned up old verification results")


def get_openrouter_api_key():
    """Get OpenRouter API key from environment."""
    api_key = os.environ.get("OPENROUTER_API_KEY")
    if not api_key:
        print_error("OPENROUTER_API_KEY environment variable not set")
        print_info("Please set your OpenRouter API key in one of:")
        print_info("  1. .env file: OPENROUTER_API_KEY='your-key-here'")
        print_info("  2. Environment: export OPENROUTER_API_KEY='your-key-here'")
        return None
    print_info(f"OpenRouter API key: {api_key[:20]}...")
    return api_key


def run_logprob_sample_openrouter(openrouter_model, prompt, api_key, provider=None):
    """Run logprob-sample with OpenRouter."""
    print_step("Running logprob-sample with OpenRouter")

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
    ]

    # Add provider if specified
    if provider:
        cmd.extend(["--provider", provider])

    print_info(f"OpenRouter Model: {openrouter_model}")
    if provider:
        print_info(f"Provider: {provider}")
    # cmd is: [uv, run, logprob-sample, --endpoint, URL, --model, MODEL, --api-key, KEY, --prompt, TEXT, --no-stream, (--provider, PROVIDER)]
    # Hide the API key in the command output
    api_key_idx = cmd.index("--api-key")
    cmd_display = cmd[: api_key_idx + 1] + ["<hidden>"] + cmd[api_key_idx + 2 :]
    print_info(f"Command: {' '.join(cmd_display)}")

    result = subprocess.run(cmd, capture_output=True, text=True)

    if result.returncode != 0:
        print_error(f"logprob-sample failed with exit code {result.returncode}")
        if result.stdout:
            print_error(f"stdout: {result.stdout}")
            log_to_file(f"stdout: {result.stdout}")
        if result.stderr:
            print_error(f"stderr: {result.stderr}")
            log_to_file(f"stderr: {result.stderr}")
        print_info("This might be an OpenRouter API issue. Try testing the API directly:")
        print_info(f"  curl -X POST {OPENROUTER_ENDPOINT}/chat/completions \\")
        print_info("    -H 'Authorization: Bearer YOUR_KEY' \\")
        print_info("    -H 'Content-Type: application/json' \\")
        print_info(
            f'    -d \'{{"model":"{openrouter_model}","messages":[{{"role":"user","content":"test"}}],"logprobs":true}}\''
        )
        return None

    # Log successful sample output
    if result.stdout:
        log_to_file(f"logprob-sample stdout:\n{result.stdout}")
    if result.stderr:
        log_to_file(f"logprob-sample stderr:\n{result.stderr}")

    print_success("Sample generated successfully via OpenRouter")

    # Find the generated file
    verification_files = sorted(VERIFICATION_DIR.glob("verification_data_*.json"))
    if verification_files:
        latest_file = verification_files[-1]
        print_info(f"Generated file: {latest_file}")

        # Verify that logprobs were actually returned
        try:
            with open(latest_file) as f:
                data = json.load(f)
                logprobs = data.get("response", {}).get("logprobs", {})
                content = logprobs.get("content", [])

                if not content or len(content) == 0:
                    print_error("OpenRouter did not return logprobs data!")
                    print_info("Possible causes:")
                    print_info("  - The model or provider doesn't support logprobs")
                    print_info("  - The API key doesn't have access to logprobs")
                    print_info("  - Try a different model that explicitly supports logprobs")
                    return None

                print_success(f"Verified: {len(content)} tokens with logprobs")
        except Exception as e:
            print_error(f"Failed to validate logprobs: {e}")
            return None

        return latest_file
    else:
        print_error("No verification file found")
        return None


def start_vllm(model, port):
    """Start vLLM server."""
    print_step(f"Starting local vLLM server with {model} on port {port}")

    cmd = [
        "python",
        "-m",
        "vllm.entrypoints.openai.api_server",
        "--model",
        model,
        "--port",
        str(port),
    ]

    process = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)

    # Wait for server to be ready
    print_info("Waiting for server to start...")
    max_attempts = 60
    for i in range(max_attempts):
        try:
            import urllib.request

            urllib.request.urlopen(f"http://localhost:{port}/health", timeout=1)
            print_success("vLLM server started successfully")
            return process
        except Exception:
            # Check if process has died
            if process.poll() is not None:
                print_error("Server process died")
                stdout, stderr = process.communicate()
                if stderr:
                    print_error(f"stderr: {stderr}")
                if stdout:
                    print_info(f"stdout: {stdout}")
                return None

            if i < max_attempts - 1:
                time.sleep(2)
            else:
                print_error("Server failed to start (timeout)")
                # Get any output before killing
                process.terminate()
                try:
                    stdout, stderr = process.communicate(timeout=5)
                    if stderr:
                        print_error(f"stderr: {stderr}")
                    if stdout:
                        print_info(f"stdout: {stdout}")
                except subprocess.TimeoutExpired:
                    process.kill()
                return None

    return process


def kill_vllm(process):
    """Kill vLLM server process."""
    if process:
        print_step("Stopping vLLM server")
        process.terminate()
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
        print_success("vLLM server stopped")


def run_logprob_verify(verification_file, verifier_endpoint, verifier_model):
    """Run logprob-verify command."""
    print_step("Running logprob-verify with local vLLM")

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
    ]

    print_info(f"Local Verifier Model: {verifier_model}")
    print_info(f"Command: {' '.join(cmd)}")

    result = subprocess.run(cmd, capture_output=True, text=True)

    print_info("Verification output:")
    print(result.stdout)
    log_to_file(result.stdout)

    if result.stderr:
        print_info("stderr:")
        print(result.stderr)
        log_to_file(result.stderr)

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
    global LOG_FILE

    # Load environment variables from .env file (override shell variables)
    load_dotenv(override=True)

    args = parse_args()

    openrouter_model = args.openrouter_model
    local_model = args.local_model
    test_sample_size = args.test_sample_size
    provider = args.provider

    # Create log file and set up logging to always capture DEBUG level
    import logging
    from datetime import datetime

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_filename = VERIFICATION_DIR / f"test_log_{timestamp}.txt"
    VERIFICATION_DIR.mkdir(exist_ok=True)

    with ExitStack() as stack:
        LOG_FILE = stack.enter_context(log_filename.open("w", encoding="utf-8"))

        # Set up file handler to capture ALL logs at DEBUG level
        file_handler = logging.FileHandler(log_filename, mode="a", encoding="utf-8")
        file_handler.setLevel(logging.DEBUG)
        file_formatter = logging.Formatter(
            "%(asctime)s - %(name)s - %(levelname)s - %(message)s", datefmt="%H:%M:%S"
        )
        file_handler.setFormatter(file_formatter)

        # Add file handler to root logger to capture everything
        root_logger = logging.getLogger()
        root_logger.setLevel(logging.DEBUG)
        root_logger.addHandler(file_handler)

        # Also add to specific loggers we care about
        for logger_name in [
            "src.core",
            "src.verify",
            "src.sample",
            "openai",
            "httpcore",
            "urllib3.connectionpool",
        ]:
            logger = logging.getLogger(logger_name)
            logger.setLevel(logging.DEBUG)

        # Validate that provider is provided if sample size > 1
        if test_sample_size > 1 and not provider:
            print_error("--provider flag is required when --test-sample-size > 1")
            print_info("This ensures all samples use the same provider for consistency")
            return 1

        header = f"\n{'=' * 60}\nIntegration Test: OpenRouter Verification\n{'=' * 60}"
        print(header)
        log_to_file(header.strip())

        print_info(f"Log file: {log_filename}")
        print_info(f"OpenRouter Model: {openrouter_model}")
        print_info(f"Local Model:      {local_model}")
        print_info(f"Test Sample Size: {test_sample_size}")
        if provider:
            print_info(f"Provider:         {provider}")

        vllm_process = None

        try:
            # Get OpenRouter API key
            api_key = get_openrouter_api_key()
            if not api_key:
                return 1

            # Clean up old results
            cleanup_old_results()

            # Step 1: Generate all samples from OpenRouter first
            print_step(f"Generating {test_sample_size} samples from OpenRouter")
            verification_files = []
            for i in range(test_sample_size):
                print_info(f"Generating sample {i + 1}/{test_sample_size}...")
                verification_file = run_logprob_sample_openrouter(
                    openrouter_model, PROMPT, api_key, provider
                )
                if not verification_file:
                    print_error(
                        f"Failed to generate verification data {i + 1}/{test_sample_size} from OpenRouter"
                    )
                    return 1
                verification_files.append(verification_file)

            print_success(f"Generated all {test_sample_size} samples from OpenRouter")

            # Step 2: Start local vLLM server once for all verifications
            vllm_process = start_vllm(local_model, LOCAL_PORT)
            if not vllm_process:
                print_error("Failed to start local vLLM server")
                return 1

            # Step 3: Verify all samples through the same vLLM instance
            print_step(f"Verifying {len(verification_files)} samples")
            passed = 0
            failed = 0
            uncertain = 0

            for i, verification_file in enumerate(verification_files):
                print_info(f"Verifying sample {i + 1}/{len(verification_files)}...")
                result = run_logprob_verify(verification_file, LOCAL_ENDPOINT, local_model)

                if result.returncode == 0:
                    passed += 1
                    print_success(f"Sample {i + 1}: PASSED")
                elif result.returncode == 2:
                    uncertain += 1
                    print_error(f"Sample {i + 1}: UNCERTAIN")
                else:
                    failed += 1
                    print_error(f"Sample {i + 1}: FAILED")

            # Step 4: Report overall results
            print_step("Overall Results for provider: " + provider)
            print_info(f"Total samples:   {len(verification_files)}")
            print_success(f"Passed:          {passed}")
            print_error(f"Failed:          {failed}")
            print_error(f"Uncertain:       {uncertain}")

            success_rate = (passed / len(verification_files)) * 100 if verification_files else 0
            print_info(f"Success rate:    {success_rate:.1f}%")

            # Consider test successful if all samples passed
            if passed == len(verification_files):
                print_success("\n✓ All samples verified successfully!")
                return 0
            elif passed > 0:
                print_error(f"\n✗ Only {passed}/{len(verification_files)} samples passed")
                return 1
            else:
                print_error("\n✗ No samples passed verification")
                return 1

        except Exception as e:
            print_error(f"Test failed with exception: {e}")
            import traceback

            traceback.print_exc()
            return 1

        finally:
            # Clean up
            if vllm_process:
                kill_vllm(vllm_process)

            footer = f"\n{'=' * 60}\nTest completed\n{'=' * 60}\n"
            print(footer)
            log_to_file(footer.strip())

            try:
                root_logger.removeHandler(file_handler)
            finally:
                file_handler.close()
            print(f"Full log saved to: {log_filename}")
            LOG_FILE = None


if __name__ == "__main__":
    sys.exit(main())
