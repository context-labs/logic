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

### Recommended: Using uv (Fast and Reproducible)

[uv](https://github.com/astral-sh/uv) is a fast Python package installer and resolver.

```bash
# Install uv if you haven't already
curl -LsSf https://astral.sh/uv/install.sh | sh

# Clone/navigate to the repository
cd verification-open-source

# For users (just run the tools):
uv sync

# For developers (includes testing/linting tools):
uv sync --all-extras

# The package is now installed in .venv/
# Run commands with: uv run <command>
```

**Note:** Use `uv sync --all-extras` if you want to run tests or linting. Use `uv sync` alone if you just want to use the CLI tools.

**Shortcuts with Task:** We use [Task](https://taskfile.dev) for common workflows:

```bash
task setup        # Install with dev dependencies
task test         # Run tests
task lint         # Check code
task --list       # See all commands
```

[Install Task](https://taskfile.dev/installation/) if you don't have it yet.

### Alternative: Using Conda

```bash
cd verification-open-source
conda env create -f environment.yml
conda activate logprob-verifier
```

## Quick Start

### 1. Generate Verification Data

Query an LLM API to generate a response with log probabilities:

```bash
# If using uv
uv run logprob-sample \
  --endpoint http://localhost:8000/v1 \
  --model meta-llama/Llama-3.2-3B-Instruct \
  --prompt "Explain quantum computing in simple terms"

# Or if installed globally
logprob-sample \
  --endpoint http://localhost:8000/v1 \
  --model meta-llama/Llama-3.2-3B-Instruct \
  --prompt "Explain quantum computing in simple terms"
```

This creates a file like `verification_data_20250128_143022.json` containing the response and log probabilities.

### 2. Verify the Response

Verify that the response actually came from the claimed model:

```bash
# If using uv
uv run logprob-verify \
  -f verification_data_20250128_143022.json \
  --verifier-endpoint http://localhost:8000/v1 \
  --verifier-model meta-llama/Llama-3.2-3B-Instruct

# Or if installed globally
logprob-verify \
  -f verification_data_20250128_143022.json \
  --verifier-endpoint http://localhost:8000/v1 \
  --verifier-model meta-llama/Llama-3.2-3B-Instruct
```

The tool will output:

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

## Usage Examples

### Basic Verification

```bash
# Sample from local vLLM
logprob-sample \
  --endpoint http://localhost:8000/v1 \
  --model meta-llama/Llama-3.2-3B-Instruct \
  --prompt "What is machine learning?"

# Verify
logprob-verify \
  -f verification_data_*.json \
  --verifier-endpoint http://localhost:8000/v1 \
  --verifier-model meta-llama/Llama-3.2-3B-Instruct
```

### Testing Spoofing Detection

```bash
# Generate data from model A
logprob-sample \
  --endpoint http://localhost:8000/v1 \
  --model meta-llama/Llama-3.2-3B-Instruct \
  --prompt "Explain neural networks" \
  -o model_a_response.json

# Verify against model B (different model)
logprob-verify \
  -f model_a_response.json \
  --verifier-endpoint http://localhost:8001/v1 \
  --verifier-model meta-llama/Llama-3.2-1B-Instruct
```

Expected output:

```
Verdict: ✗ FAIL
The responses are very likely from different models.

Statistical Metrics:
  Same Model Probability: 0.0234
```

### Using External APIs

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

### Multi-turn Conversations

Create `conversation.json`:

```json
{
  "messages": [
    { "role": "user", "content": "What is Python?" },
    { "role": "assistant", "content": "Python is a programming language..." },
    { "role": "user", "content": "Give me an example" }
  ]
}
```

Then:

```bash
logprob-sample \
  --endpoint http://localhost:8000/v1 \
  --model meta-llama/Llama-3.2-3B-Instruct \
  --messages-file conversation.json
```

### Higher Confidence Verification

Use more samples for increased confidence:

```bash
logprob-verify \
  -f verification_data.json \
  --verifier-endpoint http://localhost:8000/v1 \
  --verifier-model meta-llama/Llama-3.2-3B-Instruct \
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

## Programmatic Usage

Use as a Python library in your own code:

```python
import asyncio
import json
from verifier import ResponseVerifier

async def verify_response():
    # Load verification data
    with open("verification_data.json") as f:
        data = json.load(f)

    # Initialize verifier
    verifier = ResponseVerifier(
        model_endpoint="http://localhost:8000/v1",
        model_name="meta-llama/Llama-3.2-3B-Instruct",
        api_key="dummy"
    )

    # Verify
    result = await verifier.verify_response(
        request=data["request"],
        logprobs=data["response"]["logprobs"],
        n_samples=20
    )

    # Check result
    print(f"Same model probability: {result.same_model_probability:.4f}")

    if result.same_model_probability > 0.9:
        print("✓ Verification passed!")
    else:
        print("✗ Verification failed!")

    # Full interpretation
    print(result.interpret())

# Run
asyncio.run(verify_response())
```

## Development

### Running Tests

```bash
# With Task (recommended)
task test                # Run tests
task test:v              # Verbose output
task test:cov            # With coverage

# Or directly with uv
uv run pytest
uv run pytest --cov=verifier --cov-report=html
```

### Linting and Formatting

```bash
# With Task (recommended)
task lint                # Check code
task lint:fix            # Auto-fix issues
task format              # Format code
task format:check        # Check formatting

# Or directly with uv
uv run ruff check .
uv run ruff check --fix .
uv run ruff format .
```

### Development Workflow

```bash
# 1. Setup development environment
task dev:setup           # Install deps + run checks

# 2. Make your changes

# 3. Check your work
task check               # Run lint + test
# or
task ci                  # Run format check + lint + test

# 4. Update dependencies if needed
task update              # Update all deps
```

### All Available Tasks

Run `task --list` to see all available commands:

```bash
task --list
```

Key tasks:

- `task setup` - Install with dev dependencies
- `task test` - Run tests
- `task lint` - Check code quality
- `task format` - Format code
- `task check` - Run linting + tests
- `task ci` - Run full CI checks
- `task clean` - Clean up generated files

### Project Structure

```
verification-open-source/
├── verifier/
│   ├── __init__.py       # Package exports
│   ├── core.py           # Core verification logic
│   ├── utils.py          # Utility functions and data models
│   ├── sample.py         # CLI tool for sampling
│   └── verify.py         # CLI tool for verification
├── tests/
│   ├── test_core.py      # Core functionality tests
│   └── test_utils.py     # Utility function tests
├── examples/
│   └── README.md         # Usage examples
├── pyproject.toml        # Python project configuration
├── environment.yml       # Conda environment
├── ruff.toml            # Linting configuration
└── README.md            # This file
```

## Requirements

- Python 3.11+
- OpenAI-compatible API with logprobs support (vLLM, OpenRouter, etc.)

### Python Dependencies

- `numpy>=1.24.0` - Numerical operations
- `scipy>=1.10.0` - Statistical tests
- `transformers>=4.30.0` - Tokenization
- `openai>=1.0.0` - API client
- `click>=8.0.0` - CLI interface
- `pydantic>=2.0.0` - Data validation

## Running vLLM

To test locally, you'll need a vLLM instance:

```bash
# Install vLLM
pip install vllm

# Start server with a small model
python -m vllm.entrypoints.openai.api_server \
  --model meta-llama/Llama-3.2-3B-Instruct \
  --port 8000
```

For testing spoofing detection, run a second model on a different port:

```bash
python -m vllm.entrypoints.openai.api_server \
  --model meta-llama/Llama-3.2-1B-Instruct \
  --port 8001
```

## Limitations

- Requires API to support log probabilities (most do)
- Needs sufficient response length (min ~20 tokens)
- Higher temperature reduces consistency and may affect results
- Very similar models (e.g., different quantizations) may not be distinguishable

## Contributing

This is an open source project. Contributions welcome!

1. Fork the repository
2. Create a feature branch
3. Add tests for new functionality
4. Ensure `ruff check` and `pytest` pass
5. Submit a pull request

## License

MIT License - see LICENSE file for details

## Citation

If you use this tool in research, please cite:

```bibtex
@software{logprob_verifier,
  title = {Log Probability Verifier},
  author = {Context Labs},
  year = {2025},
  url = {https://github.com/yourusername/verification-open-source}
}
```

## Support

- 📖 Documentation: See `examples/README.md`
- 🐛 Issues: Open an issue on GitHub
- 💬 Discussions: GitHub Discussions

## Acknowledgments

This tool is based on research into LLM verification using statistical analysis of log probability distributions. Special thanks to the vLLM team for their excellent inference server.
