#!/usr/bin/env bash
set -e

# Colors for output
GREEN='\033[92m'
BLUE='\033[94m'
YELLOW='\033[93m'
RESET='\033[0m'

echo -e "${BLUE}======================================${RESET}"
echo -e "${BLUE}Downloading Models for Integration Tests${RESET}"
echo -e "${BLUE}======================================${RESET}"

# List of models needed for tests
MODELS=(
    "Qwen/Qwen2-1.5B-Instruct"
    "Qwen/Qwen2.5-3B-Instruct"
    "meta-llama/Llama-3.1-8B-Instruct"
    "meta-llama/llama-3.2-3b-instruct"
    "meta-llama/llama-3.2-1b-instruct"
    "mistralai/Mistral-7B-Instruct-v0.3"
)

# Function to download a model
download_model() {
    local model="$1"
    echo -e "\n${BLUE}>>> Downloading: ${model}${RESET}"

    python -c "
from huggingface_hub import snapshot_download
import sys

try:
    snapshot_download(
        repo_id='${model}',
        local_files_only=False,
        resume_download=True
    )
    print('${GREEN}✓ Successfully downloaded ${model}${RESET}')
except Exception as e:
    print(f'${YELLOW}⚠ Error downloading ${model}: {e}${RESET}', file=sys.stderr)
    sys.exit(1)
"
}

# Download all models
for model in "${MODELS[@]}"; do
    download_model "$model"
done

echo -e "\n${BLUE}======================================${RESET}"
echo -e "${GREEN}All models downloaded successfully!${RESET}"
echo -e "${BLUE}======================================${RESET}"
