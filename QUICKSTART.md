# Quick Start Guide

## For Users (Just Using the Tools)

```bash
# 1. Install uv
curl -LsSf https://astral.sh/uv/install.sh | sh

# 2. Install the package
cd verification-open-source
uv sync

# 3. Use the tools
uv run logprob-sample --help
uv run logprob-verify --help
```

## For Developers

```bash
# 1. Install Task and setup dev environment
brew install go-task    # Install Task (or see https://taskfile.dev/installation/)
task dev:setup          # Install deps + run checks

# 2. Make changes to code

# 3. Check your work
task check              # Run lint + test
# or: task ci           # Run format check + lint + test

# 4. Format code
task format
```

## Common Commands

```bash
task --list         # Show all available commands
task test           # Run tests
task lint           # Check code quality
task format         # Format code
task check          # Run linting + tests
task ci             # Run full CI checks
task clean          # Clean up generated files
```

## Example Workflow

```bash
# Start vLLM server
python -m vllm.entrypoints.openai.api_server --model Qwen/Qwen2-1.5B-Instruct --port 8000

python -m vllm.entrypoints.openai.api_server --model meta-llama/Llama-3.1-8B-Instruct --port 8000

# Generate verification data
uv run logprob-sample --endpoint http://localhost:8000/v1 --model Qwen/Qwen2-1.5B-Instruct --prompt "Explain quantum computing"

# Verify the response (should pass)
uv run logprob-verify -f .verification_results/verification_data_*.json --verifier-endpoint http://localhost:8000/v1 --verifier-model Qwen/Qwen2-1.5B-Instruct

# Verify the response (should fail)
python -m vllm.entrypoints.openai.api_server --model Qwen/Qwen2.5-3B-Instruct --port 8000
uv run logprob-verify -f .verification_results/verification_data_*.json --verifier-endpoint http://localhost:8000/v1 --verifier-model Qwen/Qwen2.5-3B-Instruct
```

## Troubleshooting

**"ruff: command not found"** or **"pytest: command not found"**
- Run `task setup` or `uv sync --all-extras`

**"task: command not found"**
- Install Task: `brew install go-task` or see https://taskfile.dev/installation/
- You can still use `uv run` commands directly without Task

**Import errors when running CLI**
- Make sure you're using `uv run` prefix: `uv run logprob-sample`
- Or use Task shortcuts: `task sample` / `task verify`

## Next Steps

- Read the full [README.md](README.md) for detailed documentation
- Check [examples/README.md](examples/README.md) for usage patterns
- See [CONTRIBUTING.md](CONTRIBUTING.md) for development guidelines
