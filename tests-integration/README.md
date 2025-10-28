# Integration Tests

End-to-end integration tests for the log probability verifier. These tests start actual vLLM servers, run the CLI tools, and verify the expected behavior.

## Overview

The integration tests validate the complete workflow:

1. **test_success.py** - Verifies that the same model passes verification
2. **test_failure.py** - Verifies that different models fail verification

These are standalone scripts designed for simplicity and usability, not traditional pytest tests.

## Prerequisites

1. **vLLM installed**: You need vLLM to run the test servers

   ```bash
   pip install vllm
   ```

2. **Project installed**: Make sure the project is set up

   ```bash
   uv sync
   ```

3. **Models downloaded**: The tests will download models on first run if needed
   - Default success test: `Qwen/Qwen2-1.5B-Instruct` (~3GB)
   - Default failure test: `Qwen/Qwen2-1.5B-Instruct` and `meta-llama/Llama-3.1-8B-Instruct` (~19GB total)

## Running Tests

### Test 1: Successful Verification (Same Model)

This test verifies that using the same model for sampling and verification passes:

```bash
# Run with default model (Qwen/Qwen2-1.5B-Instruct)
python tests-integration/test_success.py

# Run with a custom model
python tests-integration/test_success.py --sampling-model "Qwen/Qwen2.5-3B-Instruct"

# Run with different sampling and verifier models (will likely fail!)
python tests-integration/test_success.py --sampling-model "Qwen/Qwen2-1.5B-Instruct" --verifier-model "meta-llama/Llama-3.1-8B-Instruct"
```

**What it does:**

1. Starts vLLM with the sampling model (default: `Qwen/Qwen2-1.5B-Instruct`)
2. Runs `logprob-sample` to generate verification data
3. Runs `logprob-verify` with the verifier model (default: same as sampling model)
4. Asserts verification passes (exit code 0)
5. Cleans up the vLLM server

**Expected output:**

```
>>> Running logprob-verify
✓ Verification PASSED (exit code 0)
✓ Test completed successfully!
```

### Test 2: Failed Verification (Different Models)

This test verifies that using different models for sampling and verification fails:

```bash
# Run with default models (Qwen2-1.5B for sampling, Llama-3.1-8B for verification)
python tests-integration/test_failure.py

# Run with custom models
python tests-integration/test_failure.py --sampling-model "Qwen/Qwen2-1.5B-Instruct" --verifier-model "Qwen/Qwen2.5-3B-Instruct"
```

**What it does:**

1. Starts vLLM with the sampling model (default: `Qwen/Qwen2-1.5B-Instruct`)
2. Runs `logprob-sample` to generate verification data
3. Stops vLLM and starts it with the verifier model (default: `meta-llama/Llama-3.1-8B-Instruct`)
4. Runs `logprob-verify` with the different model
5. Asserts verification fails (exit code 1)
6. Cleans up the vLLM server

**Expected output:**

```
>>> Running logprob-verify
✓ Verification FAILED as expected (exit code 1)
✓ Test completed successfully!
```

## Configuration

### Command Line Arguments

Both test scripts accept command line arguments for flexibility:

**test_success.py:**

```bash
# View all available options
python tests-integration/test_success.py --help

# Options:
#   --sampling-model MODEL    Model to use for sampling (default: Qwen/Qwen2-1.5B-Instruct)
#   --verifier-model MODEL    Model to use for verification (default: same as sampling model)
```

**test_failure.py:**

```bash
# View all available options
python tests-integration/test_failure.py --help

# Options:
#   --sampling-model MODEL    Model to use for sampling (default: Qwen/Qwen2-1.5B-Instruct)
#   --verifier-model MODEL    Model to use for verification (default: meta-llama/Llama-3.1-8B-Instruct)
```

### Examples with Different Models

```bash
# Test with a different model size
python tests-integration/test_success.py --sampling-model "Qwen/Qwen2.5-7B-Instruct"

# Test with two specific models
python tests-integration/test_failure.py \
  --sampling-model "Qwen/Qwen2-0.5B-Instruct" \
  --verifier-model "Qwen/Qwen2-1.5B-Instruct"

# Test with Llama models
python tests-integration/test_success.py --sampling-model "meta-llama/Llama-3.1-8B-Instruct"
```

### Editing Other Configuration

To change prompts, ports, or other settings, edit the constants in the test files:

**test_success.py / test_failure.py:**

```python
PORT = 8000  # Change if port is in use
PROMPT = "Explain quantum computing in simple terms"  # Customize the prompt
```

## Troubleshooting

### Port Already in Use

If you see "Address already in use", kill any existing vLLM processes:

```bash
pkill -f vllm.entrypoints.openai.api_server
```

### Server Fails to Start

The tests wait up to 2 minutes for the server to start. If it times out:

1. Check if you have enough GPU memory for the models
2. Try smaller models (e.g., `Qwen/Qwen2-0.5B-Instruct`)
3. Check vLLM logs for errors

### Test Gives Uncertain Result

If you get exit code 2 (UNCERTAIN), try:

1. Using larger models with more distinct characteristics
2. Increasing `--n-samples` in the verify command (edit the script)
3. Using a longer prompt to generate more tokens

### Models Not Found

The first run will download models from HuggingFace. Ensure you have:

1. Internet connection
2. Sufficient disk space (~3-6GB per model)
3. HuggingFace account (for some gated models)

## Exit Codes

Both tests use exit codes to indicate success/failure:

- **0**: Test passed (behavior matched expectations)
- **1**: Test failed (behavior did not match expectations)

## Test Duration

- **test_success.py**: ~2-5 minutes (one model startup)
- **test_failure.py**: ~4-10 minutes (two model startups)

Most time is spent loading models into memory. Subsequent runs with the same models are faster.

## Design Philosophy

These tests are designed as **standalone scripts** rather than pytest tests because:

1. **Simplicity**: Easy to understand and modify
2. **Visibility**: Clear output showing each step
3. **Usability**: Can be run directly without pytest
4. **Debugging**: Easy to add print statements and inspect state

## Advanced Usage

### Running with Custom Parameters

Edit the `run_logprob_verify` function to add custom parameters:

```python
cmd = [
    "uv", "run", "logprob-verify",
    "-f", str(verification_file),
    "--verifier-endpoint", verifier_endpoint,
    "--verifier-model", verifier_model,
    "--n-samples", "40",  # Add more samples for higher confidence
]
```

### Keeping Verification Files

Comment out the `cleanup_old_results()` call to keep verification files:

```python
# cleanup_old_results()  # Comment this out
```

### Testing with External APIs

Modify the scripts to use external APIs instead of local vLLM:

```python
# Skip vLLM startup
# vllm_process = start_vllm(MODEL, PORT)

# Use external endpoint
ENDPOINT = "https://openrouter.ai/api/v1"
API_KEY = os.environ.get("OPENROUTER_API_KEY")
```

## Contributing

When adding new integration tests:

1. Follow the same structure as existing tests
2. Use descriptive names (e.g., `test_multimodel_verification.py`)
3. Add clear comments explaining what the test does
4. Update this README with usage instructions
