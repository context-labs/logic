# Examples

This directory contains examples for using the logprob-verifier tool.

## Quick Start

### 1. Generate Verification Data

First, query an LLM API to generate a response with log probabilities:

```bash
# Using local vLLM instance
logprob-sample \
  --endpoint http://localhost:8000/v1 \
  --model meta-llama/Llama-3.2-3B-Instruct \
  --prompt "Explain quantum computing in simple terms" \
  --output quantum_response.json
```

### 2. Verify the Response

Then verify the response against the same model:

```bash
# Verify with the same model (should pass)
logprob-verify \
  -f quantum_response.json \
  --verifier-endpoint http://localhost:8000/v1 \
  --verifier-model meta-llama/Llama-3.2-3B-Instruct
```

### 3. Test with Different Model (Spoofing Detection)

Try verifying against a different model to test spoofing detection:

```bash
# First, start a different model on a different port
# Then verify (should fail)
logprob-verify \
  -f quantum_response.json \
  --verifier-endpoint http://localhost:8001/v1 \
  --verifier-model meta-llama/Llama-3.2-1B-Instruct
```

## Advanced Examples

### Using Messages File for Multi-turn Conversations

Create a messages file (`conversation.json`):

```json
{
  "messages": [
    {"role": "user", "content": "What is machine learning?"},
    {"role": "assistant", "content": "Machine learning is a subset of AI..."},
    {"role": "user", "content": "Can you give me an example?"}
  ]
}
```

Then use it:

```bash
logprob-sample \
  --endpoint http://localhost:8000/v1 \
  --model meta-llama/Llama-3.2-3B-Instruct \
  --messages-file conversation.json
```

### Using External APIs (OpenRouter)

```bash
# Sample from OpenRouter
logprob-sample \
  --endpoint https://openrouter.ai/api/v1 \
  --model meta-llama/llama-3.2-3b-instruct \
  --api-key $OPENROUTER_API_KEY \
  --prompt "Write a haiku about coding"

# Verify against local vLLM
logprob-verify \
  -f verification_data_*.json \
  --verifier-endpoint http://localhost:8000/v1 \
  --verifier-model meta-llama/Llama-3.2-3B-Instruct
```

### Adjusting Verification Sensitivity

Use more samples for higher confidence:

```bash
logprob-verify \
  -f quantum_response.json \
  --verifier-endpoint http://localhost:8000/v1 \
  --verifier-model meta-llama/Llama-3.2-3B-Instruct \
  --n-samples 40
```

### Saving Verification Results

```bash
logprob-verify \
  -f quantum_response.json \
  --verifier-endpoint http://localhost:8000/v1 \
  --verifier-model meta-llama/Llama-3.2-3B-Instruct \
  --output verification_results.json
```

## Running vLLM for Testing

### Basic Setup

```bash
# Install vLLM
pip install vllm

# Start vLLM server with a small model
python -m vllm.entrypoints.openai.api_server \
  --model meta-llama/Llama-3.2-3B-Instruct \
  --port 8000
```

### Testing Spoofing Detection with Two Models

Terminal 1:
```bash
# Start first model (claimed model)
python -m vllm.entrypoints.openai.api_server \
  --model meta-llama/Llama-3.2-3B-Instruct \
  --port 8000
```

Terminal 2:
```bash
# Start second model (spoofing model)
python -m vllm.entrypoints.openai.api_server \
  --model meta-llama/Llama-3.2-1B-Instruct \
  --port 8001
```

Terminal 3:
```bash
# Generate data from first model
logprob-sample \
  --endpoint http://localhost:8000/v1 \
  --model meta-llama/Llama-3.2-3B-Instruct \
  --prompt "Explain neural networks" \
  --output test_data.json

# Verify against same model (should PASS)
logprob-verify \
  -f test_data.json \
  --verifier-endpoint http://localhost:8000/v1 \
  --verifier-model meta-llama/Llama-3.2-3B-Instruct

# Verify against different model (should FAIL)
logprob-verify \
  -f test_data.json \
  --verifier-endpoint http://localhost:8001/v1 \
  --verifier-model meta-llama/Llama-3.2-1B-Instruct
```

## Understanding Results

### Interpretation

The verification produces a `same_model_probability` score:

- **> 0.9**: Strong evidence the responses are from the same model (PASS)
- **0.7-0.9**: Likely the same model (LIKELY PASS)
- **0.3-0.7**: Uncertain, consider increasing `--n-samples`
- **0.1-0.3**: Likely different models (LIKELY FAIL)
- **< 0.1**: Strong evidence of different models (FAIL)

### Key Statistics

- **KS Test p-value**: Higher values (>0.5) suggest same distribution
- **Correlation**: Higher correlation (>0.9) indicates similar patterns
- **Mean Difference**: Smaller values indicate closer match

### Exit Codes

- `0`: Verification passed (probability > 0.7)
- `1`: Verification failed (probability < 0.3)
- `2`: Uncertain result (probability 0.3-0.7)

## Programmatic Usage

You can also use the verifier as a Python library:

```python
import asyncio
from verifier import ResponseVerifier

async def verify():
    verifier = ResponseVerifier(
        model_endpoint="http://localhost:8000/v1",
        model_name="meta-llama/Llama-3.2-3B-Instruct",
        api_key="dummy"
    )

    # Your request and logprobs data
    request = {"messages": [...]}
    logprobs = {...}

    result = await verifier.verify_response(
        request=request,
        logprobs=logprobs,
        n_samples=20
    )

    print(f"Same model probability: {result.same_model_probability}")
    print(result.interpret())

asyncio.run(verify())
```

## Troubleshooting

### "Insufficient verifiable positions"

This means the response is too short. Either:
- Generate a longer response (increase `--max-tokens` in sample.py)
- Reduce `--n-samples` or `--min-verifiable` in verify.py

### "No logprobs found"

Ensure your API supports log probabilities. vLLM and OpenRouter support this, but not all APIs do.

### Low correlation even for same model

This can happen if:
- Response is very short (use more `--max-tokens`)
- Temperature is too high (reduces consistency)
- Not enough samples (increase `--n-samples`)
