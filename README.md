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

You can run the verifier locally end-to-end with vLLM:

### Setup a Local vLLM Server

```bash
# Start server with a small model
python -m vllm.entrypoints.openai.api_server \
  --model Qwen/Qwen2-1.5B-Instruct \
  --port 8000
```

### Successful Verification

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

### Failed Verification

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

### Diagram

```mermaid
sequenceDiagram
    participant Client
    participant Worker as Worker<br/>(Claimed Model)
    participant Verifier as Verifier<br/>(Known vLLM Instance)
    participant Analyzer as Statistical<br/>Analyzer

    Note over Client,Analyzer: Phase 1: Initial Sampling
    Client->>Worker: Generate response with logprobs
    Worker-->>Client: Response + log probs + token IDs

    Note over Client,Analyzer: Phase 2: Verification Sampling
    Client->>Client: Randomly sample N positions<br/>from response

    loop For each sampled position
        Client->>Client: Reconstruct context up to position
        Client->>Verifier: Query with context<br/>(request logprobs)
        Verifier-->>Client: Fresh log probs + token IDs<br/>for next token
    end

    Note over Client,Analyzer: Phase 3: Statistical Analysis
    Client->>Analyzer: Compare distributions:<br/>• Original log probs<br/>• Verification log probs

    Analyzer->>Analyzer: Compute metrics:<br/>• KS statistic<br/>• p-value<br/>• Correlation<br/>• Mean difference

    Analyzer->>Analyzer: Kolmogorov-Smirnov test:<br/>Are distributions from<br/>same source?

    Analyzer-->>Client: Verdict + confidence score

    alt High p-value (>0.9)
        Note over Client: ✅ PASS: Same model
    else Low p-value (<0.1)
        Note over Client: ❌ FAIL: Different models<br/>(Potential spoofing detected)
    else Uncertain (0.3-0.7)
        Note over Client: ⚠️ UNCERTAIN: Increase samples
    end
```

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

### Integration Tests

You can download the models used in the integration tests with the following command:

```bash
./scripts/download_models.sh
```

This will download the models to the `models` directory.

Run a full end-to-end test flow with successful and unsuccessful test cases:

```bash
tash test:integration
```

You can also run the integration tests manually:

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
