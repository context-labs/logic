#!/usr/bin/env python3
"""Test the improved token normalization logic."""

import re
import unicodedata


def normalize_token_str(s: str) -> str:
    """
    Normalize token string by handling tokenizer-specific encoding characters.

    This function handles:
    - Byte-level BPE tokens (GPT-2/Llama: Ġ, Ċ, Ń, etc.)
    - SentencePiece tokens (▁)
    - Unicode normalization for special characters
    - Whitespace normalization

    Returns lowercase, stripped token text for comparison.
    """
    if not s:
        return ""

    result = []
    for char in s:
        # Map common tokenizer-specific characters to their actual meaning
        if char == 'Ġ':  # GPT-2/Llama space marker (U+0120)
            result.append(' ')
        elif char == '▁':  # SentencePiece space marker (U+2581)
            result.append(' ')
        elif char == 'Ċ':  # GPT-2/Llama newline marker (U+010A)
            result.append('\n')
        elif char == 'Ń':  # GPT-2/Llama tab marker (U+0143)
            result.append('\t')
        elif char == 'č':  # Alternative newline representation (U+010D)
            result.append('\n')
        elif char == 'ĉ':  # Alternative tab representation (U+0109)
            result.append('\t')
        else:
            # For other characters in Latin Extended blocks (U+0100-U+024F)
            # that might be tokenizer symbols for control chars
            if '\u0100' <= char <= '\u024f':
                # Try Unicode normalization to get the base character
                normalized_char = unicodedata.normalize('NFKD', char)
                # Filter out combining diacritics
                normalized_char = ''.join(
                    c for c in normalized_char
                    if not unicodedata.combining(c)
                )
                # If it normalizes to printable ASCII, use it; otherwise skip
                if normalized_char and normalized_char.isprintable():
                    result.append(normalized_char)
                # Otherwise it's likely a control char encoding, so skip it
            else:
                # Keep the character as-is
                result.append(char)

    # Join the result
    normalized = ''.join(result)

    # Normalize whitespace: replace multiple spaces/newlines with single space
    normalized = re.sub(r'\s+', ' ', normalized)

    # Strip leading/trailing whitespace and lowercase
    normalized = normalized.strip().lower()

    return normalized


# Test cases from the logs
test_cases = [
    # Examples from position 279
    (' perform', 'perform'),  # Original token
    ('rocess', 'rocess'),  # Fresh prediction
    ('ove', 'ove'),
    ('Ġro', 'ro'),  # Should normalize 'Ġ' to space, then strip
    ('perform', 'perform'),

    # Examples from position 291
    (' this', 'this'),
    ('is', 'is'),
    ('his', 'his'),
    ('Ġhis', 'his'),
    ('this', 'this'),

    # Examples from position 328
    (' Computing', 'computing'),
    ('Ġom', 'om'),
    ('comput', 'comput'),
    ('Ġcomputing', 'computing'),
    ('ĠComputing', 'computing'),

    # Punctuation examples
    ('.', '.'),
    (',', ','),
    (':', ':'),

    # Whitespace examples
    (' and', 'and'),
    ('and', 'and'),
    ('Ġand', 'and'),

    # Newline examples
    ('.Ċ', '.'),  # Newline should be normalized to space then stripped
    ('Ċ', ''),  # Just newline should become empty after stripping
    ('.ĊĊ', '.'),  # Multiple newlines
]

print("Testing token normalization:")
print("=" * 60)

for original, expected in test_cases:
    normalized = normalize_token_str(original)
    status = "✓" if normalized == expected else "✗"
    print(f"{status} '{original}' -> '{normalized}' (expected: '{expected}')")
    if normalized != expected:
        print(f"  ERROR: Got '{normalized}' but expected '{expected}'")
        print(f"  Original bytes: {original.encode('unicode_escape')}")

print("=" * 60)

# Test that same tokens with different representations normalize to the same value
print("\nTesting equivalence:")
print("=" * 60)

equivalence_tests = [
    ([' perform', 'perform', 'Ġperform'], 'perform'),
    ([' this', 'this', 'Ġthis'], 'this'),
    ([' and', 'and', 'Ġand'], 'and'),
    (['computing', 'Computing', 'Ġcomputing', 'ĠComputing'], 'computing'),
]

for variants, expected in equivalence_tests:
    normalized_variants = [normalize_token_str(v) for v in variants]
    all_same = all(n == expected for n in normalized_variants)
    status = "✓" if all_same else "✗"
    print(f"{status} {variants} -> {normalized_variants} (all should be '{expected}')")

print("=" * 60)
print("\nDone!")
