# Inference.net LOGIC: Log Probability Verifier

A tool for verifying LLM responses by comparing log probability distributions using statistical analysis. This package helps detect model spoofing and ensures that responses actually come from the claimed model.

> Note: To run the verifier end-to-end you need a machine with GPUs that can run vLLM.

## Overview

When an LLM generates a response, it produces log probabilities for each token. These probabilities form a characteristic distribution unique to each model. By comparing the original log probabilities with fresh samples from a verification model, we can statistically determine if the responses came from the same model.

### Key Features

- 🔍 **Statistical Verification**: Uses Kolmogorov-Smirnov test to compare log probability distributions
- 🌐 **Universal Compatibility**: Works with any OpenAI-compatible API (vLLM, OpenRouter, OpenAI, etc.)
- 🎯 **High Accuracy**: Detects model spoofing with configurable confidence levels
- 🚀 **Easy to Use**: Simple CLI tools for sampling and verification
- 📦 **Production Ready**: Clean, tested, and well-documented codebase
- 🐍 **Python Library**: Can be used programmatically in your own code
- 🔤 **Text-Based Matching**: Supports providers without token IDs through intelligent text normalization

The core verification logic is implemented in the following files:

- `src/core.py`: Core verification logic/utils
- `src/sample.py`: Utils for generating verification data from an OpenAI-compatible API
- `src/verify.py`: Utils for verifying responses with a known vLLM instance

## Installation

### Prerequisites

- [Python](https://www.python.org) 3.11 or higher
- [uv](https://github.com/astral-sh/uv) package manager
- [Task](https://taskfile.dev) task runner
- [vLLM](https://github.com/vllm-project/vllm) inference engine

### Setup

```bash
# Clone and install
git clone https://github.com/context-labs/logic
cd logic

# Install VLLM
pip install vllm

# Install uv
curl -LsSf https://astral.sh/uv/install.sh | sh

# Install Task (optional but recommended)
brew install go-task  # macOS
# Or see https://taskfile.dev/installation/

# Setup environment
task setup

# Use the tools
uv run logprob-sample --help
uv run logprob-verify --help
```

## Quick Start

Run a full end-to-end test flow with successful and unsuccessful test cases:

```bash
# Download models for integration tests
task download:models

# Run end-to-end test with local vLLM server
task test:integration
```

## How It Works

1. **Sampling**: The tool randomly samples N positions from the response
2. **Re-querying**: For each position, it reconstructs the context and queries the verification model
3. **Comparison**: Compares the original log probabilities with fresh ones using either token IDs or text matching
4. **Statistical Test**: Runs a Kolmogorov-Smirnov test to determine if distributions match
5. **Verdict**: Produces a probability score indicating if models are the same

### Token Matching Modes

The verifier supports two matching strategies:

#### Token ID Matching (Default)

The standard approach uses token IDs to align tokens between the original and verification responses:

- Most accurate for providers that return token IDs (e.g., vLLM with `return_tokens_as_token_ids`)
- Ensures exact token-level correspondence
- Recommended when both sample and verification sources support token IDs

#### Text-Based Matching (Fallback)

For providers that don't return token IDs (e.g., OpenRouter, some OpenAI configurations), use the `--text-only-matching` flag:

```bash
uv run logprob-sample \
  --endpoint https://openrouter.ai/api/v1 \
  --model meta-llama/llama-3.1-8b-instruct \
  --api-key $OPENROUTER_API_KEY \
  --skip-token-ids  # Don't request token IDs

uv run logprob-verify \
  -f verification_data.json \
  --verifier-endpoint http://localhost:8000/v1 \
  --verifier-model meta-llama/Llama-3.1-8B-Instruct \
  --text-only-matching  # Enable text matching mode
```

**Text Matching Features:**

1. **Unicode Normalization** (src/core.py:102-104): Applies NFC normalization to handle composed vs. decomposed characters (e.g., "é" vs "e + accent")

2. **Tokenizer Marker Handling** (src/core.py:109-115): Normalizes common tokenizer markers:

   - SentencePiece: `▁` → space
   - GPT-2/GPT-3: `Ġ` → space, `Ċ` → newline
   - BERT: `##` → (removed)
   - BPE: `@@`, `</w>` → (removed)

3. **Soft Matching** (src/core.py:132-190): Flexible token alignment supporting:

   - Exact matches
   - Whitespace-only equivalence (any whitespace matches any whitespace)
   - Punctuation-only equivalence
   - Stripped equivalence (tokens that differ only by surrounding whitespace)
   - Optional prefix matching (disabled in strict mode via `--strict-text-matching`)

4. **Alias Keys** (src/core.py:192-241): Multiple lookup keys per token for fuzzy matching:

   - `text::` - Exact cleaned token
   - `strip::` - Leading/trailing whitespace removed
   - `lower::` - Lowercase for case-insensitive matching
   - `compact::` - All spaces removed
   - `whitespace::` - Exact whitespace pattern preservation
   - `punct::` - Punctuation pattern matching

5. **Character Span Alignment** (src/core.py:289-397): Maps tokens to response text positions, handling:

   - Duplicate tokens (common API bug with some providers)
   - Misaligned token boundaries
   - Missing tokens with fallback estimation

6. **Strict Mode** (src/core.py:40, 52, 167-168): Control matching strictness:
   - Enabled by default (`--strict-text-matching`)
   - Disables lenient prefix matching with punctuation remainders
   - Recommended for higher confidence verification

**When to Use Text Matching:**

- ✅ OpenRouter and other providers without token ID support
- ✅ Cross-provider verification (e.g., OpenRouter sample vs. local vLLM verification)
- ✅ Older API versions that don't expose token IDs
- ⚠️ Slightly lower accuracy than token ID matching due to tokenization differences
- ⚠️ May produce more "uncertain" results requiring higher `--n-samples`

### The KS Test

The Kolmogorov-Smirnov (KS) test is a non-parametric statistical test that compares two distributions:

- **High p-value (>0.5)**: Distributions are similar → same model
- **Low p-value (<0.05)**: Distributions are different → different models
- **Correlation**: Measures how similarly the models rank token probabilities

### Higher Confidence Verification

Use more samples for increased confidence:

```bash
uv run logprob-verify \
  -f verification_data.json \
  --verifier-endpoint http://localhost:8000/v1 \
  --verifier-model Qwen/Qwen2-1.5B-Instruct \
  --n-samples 40  # Default is 20
```

## Interpreting Results

### Same Model Probability

This is the main metric to look at:

| Probability | Verdict         | Interpretation                      |
| ----------- | --------------- | ----------------------------------- |
| > 0.9       | **PASS**        | Strong evidence of same model       |
| 0.7 - 0.9   | **LIKELY PASS** | Probably the same model             |
| 0.3 - 0.7   | **UNCERTAIN**   | Increase `--n-samples` for clarity  |
| 0.1 - 0.3   | **LIKELY FAIL** | Probably different models           |
| < 0.1       | **FAIL**        | Strong evidence of different models |

### Other Metrics

- **KS Statistic**: Distance between distributions (0 = identical, 1 = completely different)
- **p-value**: Probability distributions are from the same source
- **Correlation**: How similarly models rank tokens (1 = perfect agreement)
- **Mean Difference**: Average difference in log probabilities

## Development

```bash
task test                     # Run tests
task test:integration         # Run integration tests
task lint                     # Check code quality
task lint:fix                  # Auto-fix linting issues
task format                   # Format code
task clean                    # Clean generated files
task update:deps              # Update dependencies
```

Run `task --list` to see all available commands.

### Detailed Usage

### Setup a Local vLLM Server

```bash
# Start server with a small model
python -m vllm.entrypoints.openai.api_server \
  --model Qwen/Qwen2-1.5B-Instruct \
  --port 8000
```

**Successful Verification**

```bash
# Generate verification data
uv run logprob-sample \
  --endpoint http://localhost:8000/v1 \
  --model Qwen/Qwen2-1.5B-Instruct \
  --prompt "Explain quantum computing in simple terms"

# Verify the response (should pass with same model)
uv run logprob-verify \
  -f .verification_results/verification_data_*.json \
  --verifier-endpoint http://localhost:8000/v1 \
  --verifier-model Qwen/Qwen2-1.5B-Instruct
```

**Failed Verification**

```bash
# Generate data with one model
uv run logprob-sample \
  --endpoint http://localhost:8000/v1 \
  --model Qwen/Qwen2-1.5B-Instruct \
  --prompt "Explain quantum computing"

# Switch to different model
python -m vllm.entrypoints.openai.api_server \
  --model meta-llama/Llama-3.1-8B-Instruct \
  --port 8000

# Verify with different model (should fail)
uv run logprob-verify \
  -f .verification_results/verification_data_*.json \
  --verifier-endpoint http://localhost:8000/v1 \
  --verifier-model meta-llama/Llama-3.1-8B-Instruct
```

### OpenRouter Verification Example

Test verification with OpenRouter as the sample source and local vLLM as the verifier:

```bash
# Should pass - same model
python tests/providers/test_openrouter.py \
  --openrouter-model "meta-llama/llama-3.1-8b-instruct" \
  --local-model "meta-llama/Llama-3.1-8B-Instruct" \
  --test-sample-size 15 \
  --provider "Fireworks"

# Should fail - different models
python tests/providers/test_openrouter.py \
  --openrouter-model "meta-llama/llama-3.1-8b-instruct" \
  --local-model "mistralai/Mistral-7B-Instruct-v0.3" \
  --test-sample-size 15 \
  --provider "InferenceNet"
```

This test:

1. Generates verification data using OpenRouter (without token IDs)
2. Starts a local vLLM server with the specified model
3. Verifies using text-only matching mode
4. Reports pass/fail based on same_model_probability threshold

**Troubleshooting:**

- **Port in use**: `pkill -f vllm.entrypoints.openai.api_server`
- **Server timeout**: Try smaller models or check GPU memory, ensure you have access to download the model from Hugging Face
- **Uncertain results**: Use more samples for evaluation (increase `--n-samples` or `--test-sample-size`)
- **Text matching issues**: Enable strict mode with `--strict-text-matching` for higher confidence

## Contributing

Contributions welcome! Please:

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/your-feature`)
3. Write tests for new functionality
4. Run checks: `task ci`
5. Commit with clear messages (e.g., "Add support for streaming responses")
6. Submit a pull request

## License

MIT License - see [LICENSE](LICENSE) file for details.
