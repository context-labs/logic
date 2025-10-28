# Inference.net LOGIC: Log Probability Verifier

A tool for verifying LLM responses by comparing log probability distributions using statistical analysis. This package helps detect model spoofing and ensures that responses actually come from the claimed model.

## Overview

When an LLM generates a response, it produces log probabilities for each token. These probabilities form a characteristic distribution unique to each model. By comparing the original log probabilities with fresh samples from a verification model, we can statistically determine if the responses came from the same model.

### Key Features

- 🔍 **Statistical Verification**: Uses Kolmogorov-Smirnov test to compare log probability distributions
- 🌐 **Universal Compatibility**: Works with any OpenAI-compatible API (vLLM, OpenRouter, OpenAI, etc.)
- 🎯 **High Accuracy**: Detects model spoofing with configurable confidence levels
- 🚀 **Easy to Use**: Simple CLI tools for sampling and verification
- 📦 **Production Ready**: Clean, tested, and well-documented codebase
- 🐍 **Python Library**: Can be used programmatically in your own code

## Installation

### Prerequisites

- Python 3.11 or higher
- [uv](https://github.com/astral-sh/uv) package manager (recommended)
- [Task](https://taskfile.dev) task runner (optional, for development)

### For Users (Just Using the Tools)

```bash
# Clone and install
git clone https://github.com/context-labs/logic
cd logic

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

### Setup a Local vLLM Server

```bash
# Install vLLM
pip install vllm

# Start server with a small model
python -m vllm.entrypoints.openai.api_server \
  --model Qwen/Qwen2-1.5B-Instruct \
  --port 8000
```

### Example Workflow

```bash
# 1. Generate verification data
uv run logprob-sample \
  --endpoint http://localhost:8000/v1 \
  --model Qwen/Qwen2-1.5B-Instruct \
  --prompt "Explain quantum computing in simple terms"

# 2. Verify the response (should pass with same model)
uv run logprob-verify \
  -f .verification_results/verification_data_*.json \
  --verifier-endpoint http://localhost:8000/v1 \
  --verifier-model Qwen/Qwen2-1.5B-Instruct
```

**Expected output:**

```
=== Verification Results ===

Verdict: ✓ PASS
The responses are very likely from the same model.

Statistical Metrics:
  Same Model Probability: 0.9543
  KS Test p-value:        0.8234
  KS Statistic:           0.1245
  Correlation:            0.9812
```

### Testing Spoofing Detection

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

**Expected output:**

```
Verdict: ✗ FAIL
The responses are very likely from different models.

Statistical Metrics:
  Same Model Probability: 0.0234
```

## How It Works

1. **Sampling**: The tool randomly samples N positions from the response
2. **Re-querying**: For each position, it reconstructs the context and queries the verification model
3. **Comparison**: Compares the original log probabilities with fresh ones
4. **Statistical Test**: Runs a Kolmogorov-Smirnov test to determine if distributions match
5. **Verdict**: Produces a probability score indicating if models are the same

### The KS Test

The Kolmogorov-Smirnov (KS) test is a non-parametric statistical test that compares two distributions:

- **High p-value (>0.5)**: Distributions are similar → same model
- **Low p-value (<0.05)**: Distributions are different → different models
- **Correlation**: Measures how similarly the models rank token probabilities

## Advanced Usage

### Using External APIs (OpenRouter, OpenAI, etc.)

```bash
# Sample from OpenRouter
uv run logprob-sample \
  --endpoint https://openrouter.ai/api/v1 \
  --model meta-llama/llama-3.2-3b-instruct \
  --api-key $OPENROUTER_API_KEY \
  --prompt "Write a haiku about coding"

# Verify against local vLLM
uv run logprob-verify \
  -f .verification_results/verification_data_*.json \
  --verifier-endpoint http://localhost:8000/v1 \
  --verifier-model meta-llama/Llama-3.2-3B-Instruct
```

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

### Exit Codes

- `0`: Passed (probability > 0.7)
- `1`: Failed (probability < 0.3)
- `2`: Uncertain (probability 0.3-0.7)

## Development

```bash
task test                # Run tests
task test:v              # Verbose output
task test:cov            # With coverage report
task lint                # Check code quality
task lint:fix             # Auto-fix linting issues
task format              # Format code
task clean               # Clean generated files
task update              # Update dependencies
```

Run `task --list` to see all available commands.

### Integration Tests

End-to-end tests that start actual vLLM servers and verify the complete workflow.

**Prerequisites:**

```bash
pip install vllm         # Install vLLM
uv sync                  # Install project
```

**Test 1: Successful Verification (Same Model)**

```bash
# Default: Qwen/Qwen2-1.5B-Instruct (~3GB download)
python tests/integration/test_success.py

# Custom model
python tests/integration/test_success.py --sampling-model "Qwen/Qwen2.5-3B-Instruct"
```

**Test 2: Failed Verification (Different Models)**

```bash
# Default: Qwen2-1.5B vs Llama-3.1-8B (~19GB total)
python tests/integration/test_failure.py

# Custom models
python tests/integration/test_failure.py \
  --sampling-model "Qwen/Qwen2-1.5B-Instruct" \
  --verifier-model "Qwen/Qwen2.5-3B-Instruct"
```

**Troubleshooting:**

- **Port in use**: `pkill -f vllm.entrypoints.openai.api_server`
- **Server timeout**: Try smaller models or check GPU memory
- **Uncertain results**: Use larger, more distinct models

### Project Structure

```
logic/
├── src/                 # Main package
│   ├── __init__.py      # Package exports
│   ├── core.py          # Core verification logic
│   ├── utils.py         # Utility functions
│   ├── sample.py        # Sample CLI tool
│   └── verify.py        # Verify CLI tool
├── tests/               # All tests
│   ├── unit/            # Unit tests
│   │   ├── test_core.py
│   │   └── test_utils.py
│   ├── integration/     # End-to-end integration tests
│   │   ├── test_success.py
│   │   └── test_failure.py
│   └── providers/       # Provider-specific tests
│       └── test_openrouter.py
├── pyproject.toml       # Project metadata
├── uv.lock             # Locked dependencies
├── Taskfile.yml        # Task definitions
└── README.md           # This file
```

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

## Support

- 🐛 Issues: Open an issue on GitHub
- 💬 Discussions: GitHub Discussions
