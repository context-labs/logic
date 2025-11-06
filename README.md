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

- [uv](https://github.com/astral-sh/uv) package manager (manages Python automatically)
- [Task](https://taskfile.dev) task runner (optional but recommended)
- GPU-enabled machine for running vLLM verification (optional - see below)

**Note**: You don't need to install Python manually! The repository is configured as a self-contained workspace where `uv` automatically manages the Python version (3.11) and all dependencies.

**GPU Requirements**: Full verification requires [vLLM](https://github.com/vllm-project/vllm) with GPU support (NVIDIA CUDA or AMD ROCm). However, you can still:
- Use the package as a library without vLLM
- Run statistical comparisons on pre-generated samples (see Quick Start demos)
- Develop and test on any machine (vLLM is an optional dev dependency)

### Setup

```bash
# Clone the repository
git clone https://github.com/context-labs/logic
cd logic

# Install uv (if not already installed)
curl -LsSf https://astral.sh/uv/install.sh | sh

# Install Task (optional but recommended)
brew install go-task  # macOS
# Or see https://taskfile.dev/installation/

# Option 1: Full setup with dev dependencies (includes vLLM - may fail on non-GPU machines)
task setup              # or: uv sync --all-extras

# Option 2: Install only core dependencies (no vLLM, works on any machine)
uv sync                 # Installs just the runtime dependencies

# That's it! The environment is ready to use.
```

**Troubleshooting**: If vLLM installation fails on your Mac:
- Use Option 2 above to skip vLLM
- You can still use the library and run demos with pre-generated data
- For full verification, use a GPU-enabled Linux machine

### How It Works (Like Conda Environments)

This repository is configured as a complete workspace:
- **`.python-version`**: Specifies Python 3.11 (auto-installed by uv)
- **`pyproject.toml`**: Defines all dependencies and project metadata
- **`uv.lock`**: Locks exact versions for reproducibility
- **`[tool.uv]` config**: Tells uv to manage Python installations automatically

When you run `task setup` or `uv sync`, it:
1. Installs Python 3.11 if not present
2. Creates an isolated virtual environment
3. Installs all dependencies with exact versions from `uv.lock`

No need to manually manage Python versions or virtual environments!

### Environment Management Commands

Common tasks (similar to conda commands):

```bash
# Install/sync environment (like: conda env create/update)
task setup                   # or: uv sync --all-extras

# Run commands in the environment (like: conda run)
uv run python script.py      # Run any Python script
uv run pytest               # Run pytest
uv run logprob-sample --help # Run CLI tools

# Add a new dependency (like: conda install)
uv add package-name         # Adds to pyproject.toml and installs

# Update dependencies (like: conda update --all)
task update:deps            # or: uv lock --upgrade && uv sync

# Check which Python is being used
uv run which python         # Shows the virtual environment Python

# Clean environment (removes .venv)
rm -rf .venv && task setup  # Recreate from scratch
```

No need for `conda activate` - just prefix commands with `uv run`!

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
