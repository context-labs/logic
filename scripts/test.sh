#!/usr/bin/env bash
set -e

# Colors for output
GREEN='\033[92m'
RED='\033[91m'
BLUE='\033[94m'
YELLOW='\033[93m'
RESET='\033[0m'

echo -e "${BLUE}======================================${RESET}"
echo -e "${BLUE}Running Integration Tests${RESET}"
echo -e "${BLUE}======================================${RESET}"

# Track test results
SUCCESS_COUNT=0
FAILURE_COUNT=0

# Function to run a test and track results
run_test() {
    local test_name="$1"
    local expected_exit="$2"
    shift 2

    echo -e "\n${BLUE}>>> Running: ${test_name}${RESET}"

    set +e
    "$@"
    local exit_code=$?
    set -e

    if [ "$exit_code" -eq "$expected_exit" ]; then
        echo -e "${GREEN}✓ ${test_name} PASSED${RESET}"
        ((SUCCESS_COUNT++))
        return 0
    fi

    echo -e "${RED}✗ ${test_name} FAILED (exit ${exit_code}, expected ${expected_exit})${RESET}"
    ((FAILURE_COUNT++))
    return 1
}

# Test 1: Success case (same model)
run_test "Success Test (Same Model: Qwen 1.5B)" 0 \
    python tests/integration/test_success.py || true

# Test 2: Success case (same model)
run_test "Success Test (Same Model: Llama 3.2 3B)" 0 \
    python tests/integration/test_success.py \
    --sampling-model "meta-llama/llama-3.2-3b-instruct" \
    --verifier-model "meta-llama/llama-3.2-3b-instruct" || true

# Test 3: Failure case - Qwen 1.5B vs Qwen 2.5 3B
run_test "Failure Test (Qwen 1.5B vs Qwen 2.5 3B)" 0 \
    python tests/integration/test_failure.py \
    --sampling-model "Qwen/Qwen2-1.5B-Instruct" \
    --verifier-model "Qwen/Qwen2.5-3B-Instruct" || true

# Test 4: Failure case - Qwen vs Llama
run_test "Failure Test (Qwen vs Llama)" 0 \
    python tests/integration/test_failure.py \
    --sampling-model "Qwen/Qwen2-1.5B-Instruct" \
    --verifier-model "meta-llama/Llama-3.1-8B-Instruct" || true

# Test 5: Failure case - Mistral vs Qwen
run_test "Failure Test (Mistral vs Qwen)" 0 \
    python tests/integration/test_failure.py \
    --sampling-model "mistralai/Mistral-7B-Instruct-v0.3" \
    --verifier-model "Qwen/Qwen2-1.5B-Instruct" || true

# Summary
echo -e "\n${BLUE}======================================${RESET}"
echo -e "${BLUE}Test Summary${RESET}"
echo -e "${BLUE}======================================${RESET}"
echo -e "${GREEN}Passed: ${SUCCESS_COUNT}${RESET}"
echo -e "${RED}Failed: ${FAILURE_COUNT}${RESET}"

if [ $FAILURE_COUNT -eq 0 ]; then
    echo -e "\n${GREEN}All tests passed!${RESET}"
    exit 0
else
    echo -e "\n${RED}Some tests failed!${RESET}"
    exit 1
fi
