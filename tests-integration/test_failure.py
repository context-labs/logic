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

import subprocess
import time
import json
import sys
import os
import signal
import argparse
from pathlib import Path

# Default Model Configuration
DEFAULT_SAMPLING_MODEL = "Qwen/Qwen2-1.5B-Instruct"
DEFAULT_VERIFIER_MODEL = "meta-llama/Llama-3.1-8B-Instruct"
PORT = 8000
PROMPT = "Explain quantum computing in simple terms"
ENDPOINT = f"http://localhost:{PORT}/v1"

# Paths
VERIFICATION_DIR = Path(".verification_results")

# Colors for output
GREEN = "\033[92m"
RED = "\033[91m"
YELLOW = "\033[93m"
BLUE = "\033[94m"
RESET = "\033[0m"


def print_step(msg):
    """Print a step message."""
    print(f"\n{BLUE}>>> {msg}{RESET}")


def print_success(msg):
    """Print a success message."""
    print(f"{GREEN}✓ {msg}{RESET}")


def print_error(msg):
    """Print an error message."""
    print(f"{RED}✗ {msg}{RESET}")


def print_info(msg):
    """Print an info message."""
    print(f"{YELLOW}  {msg}{RESET}")


def cleanup_old_results():
    """Clean up old verification results."""
    if VERIFICATION_DIR.exists():
        for f in VERIFICATION_DIR.glob("verification_data_*.json"):
            f.unlink()
        print_info(f"Cleaned up old verification results")


def start_vllm(model, port):
    """Start vLLM server."""
    print_step(f"Starting vLLM server with {model} on port {port}")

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
            print_success(f"vLLM server started successfully")
            return process
        except Exception:
            if i < max_attempts - 1:
                time.sleep(2)
            else:
                print_error("Server failed to start")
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

        # Also kill any lingering vllm processes on this port
        try:
            subprocess.run(
                ["pkill", "-f", f"vllm.entrypoints.openai.api_server.*--port {PORT}"],
                capture_output=True,
            )
        except:
            pass

        # Wait a bit for port to be released
        time.sleep(2)
        print_success("vLLM server stopped")


def run_logprob_sample(endpoint, model, prompt):
    """Run logprob-sample command."""
    print_step("Running logprob-sample")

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
    ]

    print_info(f"Command: {' '.join(cmd)}")

    result = subprocess.run(cmd, capture_output=True, text=True)

    if result.returncode != 0:
        print_error(f"logprob-sample failed with exit code {result.returncode}")
        print_error(f"stderr: {result.stderr}")
        return None

    print_success("Sample generated successfully")

    # Find the generated file
    verification_files = sorted(VERIFICATION_DIR.glob("verification_data_*.json"))
    if verification_files:
        latest_file = verification_files[-1]
        print_info(f"Generated file: {latest_file}")
        return latest_file
    else:
        print_error("No verification file found")
        return None


def run_logprob_verify(verification_file, verifier_endpoint, verifier_model):
    """Run logprob-verify command."""
    print_step("Running logprob-verify")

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
    ]

    print_info(f"Command: {' '.join(cmd)}")

    result = subprocess.run(cmd, capture_output=True, text=True)

    print_info("Verification output:")
    print(result.stdout)

    if result.stderr:
        print_info("stderr:")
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

    print(f"\n{'=' * 60}")
    print(f"Integration Test: FAILED VERIFICATION (Different Models)")
    print(f"{'=' * 60}")
    print_info(f"Sampling Model:     {sampling_model}")
    print_info(f"Verification Model: {verifier_model}")

    vllm_process = None

    try:
        # Clean up old results
        cleanup_old_results()

        # Start vLLM server with sampling model
        vllm_process = start_vllm(sampling_model, PORT)
        if not vllm_process:
            print_error("Failed to start vLLM server")
            return 1

        # Run logprob-sample with first model
        verification_file = run_logprob_sample(ENDPOINT, sampling_model, PROMPT)
        if not verification_file:
            print_error("Failed to generate verification data")
            return 1

        # Stop the first vLLM server
        kill_vllm(vllm_process)
        vllm_process = None

        # Start vLLM server with verification model (different model)
        vllm_process = start_vllm(verifier_model, PORT)
        if not vllm_process:
            print_error("Failed to start vLLM server with verifier model")
            return 1

        # Run logprob-verify with second model
        result = run_logprob_verify(verification_file, ENDPOINT, verifier_model)

        # Parse the verification result
        print_step("Checking verification results")

        # The verify command returns exit code 0 for pass, 1 for fail, 2 for uncertain
        if result.returncode == 1:
            print_success("Verification FAILED as expected (exit code 1)")
            print_success("Test completed successfully!")
            return 0
        elif result.returncode == 2:
            print_error("Verification UNCERTAIN (exit code 2)")
            print_error("Expected a clear FAIL for different models.")
            print_error(
                "This might happen with very similar models. Consider using more distinct models."
            )
            return 1
        else:
            print_error(f"Verification PASSED (exit code {result.returncode})")
            print_error("Expected: FAIL (different models should NOT verify)")
            print_error(f"Sampling model: {sampling_model}")
            print_error(f"Verifier model: {verifier_model}")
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

        print(f"\n{'=' * 60}")
        print(f"Test completed")
        print(f"{'=' * 60}\n")


if __name__ == "__main__":
    sys.exit(main())
