# Contributing to LOGIC

Thank you for your interest in contributing! This document provides guidelines for developing and contributing to this project.

## Development Setup

### Prerequisites

- Python 3.11 or higher
- [uv](https://github.com/astral-sh/uv) package manager (recommended)
- [Task](https://taskfile.dev) task runner (recommended)

### Getting Started

1. **Clone the repository**

```bash
git clone <repository-url>
cd verification-open-source
```

2. **Install uv** (if not already installed)

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

3. **Install Task** (if not already installed)

```bash
# macOS/Linux
brew install go-task

# Or see https://taskfile.dev/installation/ for other methods
```

4. **Install dependencies**

```bash
# Using Task (recommended)
task setup
# or: task install:dev

# Or manually with uv
uv sync --all-extras
```

**Important:** Always use `--all-extras` (or `task setup`) for development to get testing and linting tools (pytest, ruff, etc.).

This creates a `.venv` directory with all dependencies installed and uses the `uv.lock` lockfile for reproducible builds.

## Development Workflow

### Making Changes

1. **Create a new branch**

```bash
git checkout -b feature/your-feature-name
```

2. **Make your changes**

Edit the code in the `verifier/` directory or add tests in `tests/`.

3. **Run linting and formatting**

```bash
# Using Task (recommended)
task format              # Format code
task lint                # Check linting
task lint:fix            # Auto-fix issues

# Or manually with uv
uv run ruff format .
uv run ruff check .
uv run ruff check --fix .
```

4. **Run tests**

```bash
# Using Task (recommended)
task test                # Run all tests
task test:v              # Verbose output
task test:cov            # With coverage

# Or manually with uv
uv run pytest
uv run pytest -v
uv run pytest --cov=verifier --cov-report=html
```

5. **Run all checks**

```bash
# Using Task (recommended)
task check               # Run lint + test
task ci                  # Run format check + lint + test

# Test the CLI commands
task sample              # Show sample help
task verify              # Show verify help
```

### Code Style

This project uses:

- **Ruff** for linting and formatting
- **pytest** for testing
- Type hints where appropriate (using modern Python 3.11+ syntax)

### Adding New Features

1. Add your feature code to the appropriate module in `verifier/`
2. Write unit tests in `tests/`
3. Update documentation in README.md if needed
4. Ensure all tests pass and linting is clean

### Adding Dependencies

If you need to add a new dependency:

```bash
# Add runtime dependency
# Edit pyproject.toml manually, then:
uv sync

# Add dev dependency
# Edit [project.optional-dependencies.dev] in pyproject.toml, then:
uv sync --all-extras
```

The `uv.lock` file will be automatically updated.

## Testing

### Running Tests

```bash
# Run all tests
uv run pytest

# Run specific test file
uv run pytest tests/test_utils.py

# Run specific test function
uv run pytest tests/test_utils.py::test_extract_token_id

# Run with coverage
uv run pytest --cov=verifier --cov-report=term-missing
```

### Writing Tests

- Put tests in the `tests/` directory
- Name test files `test_*.py`
- Name test functions `test_*`
- Use descriptive test names
- Use fixtures for common setup
- Mock external dependencies (API calls, file I/O, etc.)

Example:

```python
def test_feature_name():
    """Test that feature works correctly."""
    # Arrange
    input_data = ...

    # Act
    result = function_under_test(input_data)

    # Assert
    assert result == expected_output
```

## Project Structure

```
verification-open-source/
├── verifier/              # Main package
│   ├── __init__.py       # Package exports
│   ├── core.py           # Core verification logic
│   ├── utils.py          # Utility functions
│   ├── sample.py         # Sample CLI tool
│   └── verify.py         # Verify CLI tool
├── tests/                # Test suite
│   ├── test_core.py      # Core tests
│   └── test_utils.py     # Utils tests
├── examples/             # Usage examples
├── pyproject.toml        # Project metadata and dependencies
├── uv.lock              # Locked dependencies (reproducible builds)
├── ruff.toml            # Linting configuration
└── README.md            # Main documentation
```

## Updating Dependencies

### Updating All Dependencies

```bash
# Update all dependencies to latest compatible versions
uv lock --upgrade

# Sync the environment with updated lockfile
uv sync
```

### Updating Specific Package

```bash
# Update pyproject.toml with new version requirement
# Then regenerate lockfile
uv lock

# Sync environment
uv sync
```

## Pull Request Process

1. Ensure all tests pass: `uv run pytest`
2. Ensure linting passes: `uv run ruff check .`
3. Ensure code is formatted: `uv run ruff format .`
4. Update documentation if needed
5. Commit your changes with clear, descriptive messages
6. Push to your fork and create a pull request
7. Describe your changes in the PR description

### Commit Message Guidelines

- Use clear, concise commit messages
- Start with a verb (Add, Fix, Update, etc.)
- Reference issues when applicable

Examples:

- `Add support for OpenAI API endpoints`
- `Fix correlation calculation for identical distributions`
- `Update README with uv installation instructions`

## Questions or Issues?

- Open an issue on GitHub for bugs or feature requests
- Check existing issues before creating new ones
- Provide as much context as possible

## License

By contributing, you agree that your contributions will be licensed under the same license as the project (MIT License).
