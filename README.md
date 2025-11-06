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

For more details on the LOGIC methodology, see [METHODOLOGY.md](docs/METHODOLOGY.md).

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

# Install uv
curl -LsSf https://astral.sh/uv/install.sh | sh

# Install Task (optional but recommended)
brew install go-task  # macOS
# Or see https://taskfile.dev/installation/

# Setup environment
task setup
```

## Quick Start

Run a full end-to-end test flow with successful and unsuccessful test cases:

```bash
# Run verification statistics on pre-generated sample outputs:
task demo:verification-success
task demo:verification-failure

# Requires a machine with vLLM support (i.e. with GPUs):
task demo:test-success
task demo:test-failure

# Run the CLI tools directly:
uv run logprob-sample --help
uv run logprob-verify --help
```

## Development

```bash
task install                  # Install dependencies
task test                     # Run unit tests
task test:integration         # Run integration tests
task lint                     # Check code quality
task lint:fix                 # Auto-fix linting issues
task format                   # Format code
task check                    # Run linting and tests
task clean                    # Clean generated files
task update:deps              # Update dependencies
```

Run `task --list` to see all available commands.

## Testing

To run the streamlined end-to-end test flow, run:

```bash
# Download models for integration tests
task download:models

# Run end-to-end test with local vLLM server
task test:integration
```

For more details on testing, see [TESTING.md](docs/TESTING.md).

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
