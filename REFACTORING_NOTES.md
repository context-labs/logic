# Text-Based Matching Refactoring Notes

## Summary

Refactored the text-based token matching fallback logic in `src/core.py` to improve accuracy and reliability when token IDs are not available (e.g., OpenRouter API).

## Problem

The original text-based matching was failing with same-model verification (meta-llama/llama-3.1-8b-instruct on both sides) due to:

1. **Log probability compression was being applied inappropriately**: The compression logic is designed for token ID-based matching and assumes token IDs will align. In text-only mode with different tokenizers, this causes misalignment.

2. **Incomplete token normalization**: The normalization function wasn't properly handling:
   - Byte-level BPE tokens (Ġ, Ċ, Ń, etc. used by GPT-2/Llama tokenizers)
   - Multiple whitespace characters
   - Case sensitivity
   - Unicode normalization for special characters

3. **Poor matching with different tokenizations**: OpenRouter may use different tokenization than local vLLM, causing tokens like `' perform'` vs `'perform'` vs `'Ġperform'` to be treated as different.

## Changes Made

### 1. Skip Log Probability Compression in Text-Only Mode

**File**: `src/core.py`

**Change**: Modified `_rehydrate_compressed_logprobs()` to accept a `skip_compression` parameter and skip compression when `text_only_matching=True`.

```python
def _rehydrate_compressed_logprobs(self, logprobs: dict[str, Any], skip_compression: bool = False) -> dict[str, Any]:
    if skip_compression:
        logger.debug("Skipping log probability compression (text-only mode)")
        return logprobs
    # ... rest of compression logic
```

**Rationale**: Log probability compression assumes token IDs will match between original and fresh responses. In text-only mode, token IDs don't match (different tokenizers), so compression causes incorrect alignment of log probabilities.

### 2. Improved Token Normalization

**File**: `src/core.py`

**Change**: Enhanced the `normalize_token_str()` and `normalize_for_comparison()` functions to:

- Handle byte-level BPE tokens (Ġ → space, Ċ → newline, Ń → tab, etc.)
- Handle SentencePiece tokens (▁ → space)
- Normalize Unicode characters using NFKD decomposition
- Filter out combining diacritics
- Replace multiple whitespace with single space
- Strip leading/trailing whitespace
- Convert to lowercase for case-insensitive comparison

**Before**:
```python
def normalize_token_str(s: str) -> str:
    result = []
    for char in s:
        if char == 'Ġ':
            result.append(' ')
        # ... basic handling
    normalized = ''.join(result).strip().lower()
    return normalized
```

**After**:
```python
def normalize_token_str(s: str) -> str:
    if not s:
        return ""

    result = []
    for char in s:
        if char == 'Ġ':  # GPT-2/Llama space marker
            result.append(' ')
        elif char == '▁':  # SentencePiece space marker
            result.append(' ')
        elif char == 'Ċ':  # GPT-2/Llama newline marker
            result.append('\n')
        # ... comprehensive handling of tokenizer-specific characters
        elif '\u0100' <= char <= '\u024f':
            # Handle Latin Extended characters
            normalized_char = unicodedata.normalize('NFKD', char)
            normalized_char = ''.join(
                c for c in normalized_char
                if not unicodedata.combining(c)
            )
            if normalized_char and normalized_char.isprintable():
                result.append(normalized_char)
        else:
            result.append(char)

    normalized = ''.join(result)
    normalized = re.sub(r'\s+', ' ', normalized)  # Normalize whitespace
    normalized = normalized.strip().lower()
    return normalized
```

**Rationale**: Different tokenizers (OpenRouter vs local vLLM) may use different encodings for the same text. By normalizing to the actual text content, we can match tokens that represent the same semantic content even if they have different tokenizer-specific encodings.

### 3. Code Organization

**File**: `src/core.py`

**Change**: Moved `re` import to top-level module imports instead of importing within functions.

**Rationale**: Better code organization and avoids repeated imports.

## Testing

Created `test_normalization.py` to verify:

1. ✓ All tokenizer-specific characters are correctly normalized
2. ✓ Different representations of the same token normalize to the same value
3. ✓ Whitespace handling is correct
4. ✓ Case insensitivity works
5. ✓ Unicode normalization works

All tests pass successfully.

## Expected Impact

With these changes, text-based matching should now:

1. **Correctly match tokens across different tokenizations**: `' perform'`, `'perform'`, and `'Ġperform'` all normalize to `'perform'`
2. **Avoid log probability misalignment**: By skipping compression in text-only mode
3. **Handle edge cases better**: Better Unicode normalization, whitespace handling, etc.

This should significantly improve verification accuracy when using providers like OpenRouter that don't return token IDs.

## Files Modified

- `src/core.py`: Main changes to compression skipping and token normalization
- `test_normalization.py`: New test file to verify normalization logic

## Next Steps

1. Run the OpenRouter integration test to verify improvements
2. Monitor verification success rate with text-only matching
3. Consider adding more test cases based on real-world failures
