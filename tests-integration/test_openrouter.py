#!/usr/bin/env python3
"""
Integration test for OpenRouter verification.

This test:
1. Generates verification data using logprob-sample with OpenRouter
2. Starts a local vLLM server with the same model
3. Verifies the data using logprob-verify with the local model
4. Asserts that verification passes (same_model_probability > 0.7)
"""

import subprocess
import time
import json
import sys
import os
import argparse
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


def run_logprob_sample_openrouter(openrouter_model, prompt, api_key):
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
        # Try WITH token IDs - OpenRouter might support return_tokens_as_token_ids
    ]

    print_info(f"OpenRouter Model: {openrouter_model}")
    # cmd is: [uv, run, logprob-sample, --endpoint, URL, --model, MODEL, --api-key, KEY, --prompt, TEXT, --no-stream]
    print_info(f"Command: {' '.join(cmd[:7])} --api-key <hidden> {' '.join(cmd[9:])}")

    result = subprocess.run(cmd, capture_output=True, text=True)

    if result.returncode != 0:
        print_error(f"logprob-sample failed with exit code {result.returncode}")
        if result.stdout:
            print_error(f"stdout: {result.stdout}")
        if result.stderr:
            print_error(f"stderr: {result.stderr}")
        print_info("This might be an OpenRouter API issue. Try testing the API directly:")
        print_info(f"  curl -X POST {OPENROUTER_ENDPOINT}/chat/completions \\")
        print_info(f"    -H 'Authorization: Bearer YOUR_KEY' \\")
        print_info(f"    -H 'Content-Type: application/json' \\")
        print_info(
            f'    -d \'{{"model":"{openrouter_model}","messages":[{{"role":"user","content":"test"}}],"logprobs":true}}\''
        )
        return None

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
            print_success(f"vLLM server started successfully")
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
    ]

    print_info(f"Local Verifier Model: {verifier_model}")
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
    return parser.parse_args()


def main():
    """Main test function."""
    # Load environment variables from .env file (override shell variables)
    load_dotenv(override=True)

    args = parse_args()

    openrouter_model = args.openrouter_model
    local_model = args.local_model

    print(f"\n{'=' * 60}")
    print(f"Integration Test: OpenRouter Verification")
    print(f"{'=' * 60}")
    print_info(f"OpenRouter Model: {openrouter_model}")
    print_info(f"Local Model:      {local_model}")

    vllm_process = None

    try:
        # Get OpenRouter API key
        api_key = get_openrouter_api_key()
        if not api_key:
            return 1

        # Clean up old results
        cleanup_old_results()

        # Run logprob-sample with OpenRouter (no local vLLM needed yet)
        verification_file = run_logprob_sample_openrouter(openrouter_model, PROMPT, api_key)
        if not verification_file:
            print_error("Failed to generate verification data from OpenRouter")
            return 1

        # Now start local vLLM server for verification
        vllm_process = start_vllm(local_model, LOCAL_PORT)
        if not vllm_process:
            print_error("Failed to start local vLLM server")
            return 1

        # Run logprob-verify with local vLLM
        result = run_logprob_verify(verification_file, LOCAL_ENDPOINT, local_model)

        # Check verification results
        print_step("Checking verification results")

        # The verify command returns exit code 0 for pass, 1 for fail, 2 for uncertain
        if result.returncode == 0:
            print_success("Verification PASSED (exit code 0)")
            print_success("OpenRouter response verified successfully against local model!")
            print_success("Test completed successfully!")
            return 0
        elif result.returncode == 2:
            print_error("Verification UNCERTAIN (exit code 2)")
            print_error("The models might be slightly different or need more samples.")
            print_info("This could happen if OpenRouter uses a different variant of the model.")
            return 1
        else:
            print_error(f"Verification FAILED (exit code {result.returncode})")
            print_error("Expected: PASS (same model should verify successfully)")
            print_info("This could indicate:")
            print_info("  - Model versions differ between OpenRouter and local")
            print_info("  - Model naming mismatch")
            print_info("  - Model quantization differences")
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
