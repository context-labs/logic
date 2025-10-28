# Text-Based Fallback Verification

## Overview

The verification system now includes a text-based fallback mode that allows verification of responses even when token IDs are not available in the log probabilities data. This is particularly useful for APIs like OpenRouter that return log probabilities but not token IDs.

## How It Works

### Normal (Token ID-Based) Verification

In the standard verification flow:

1. Extract token IDs from the original response's logprobs
2. Query the verifier model to get log probabilities at sampled positions
3. Match tokens between original and verifier responses using **token IDs**
4. Compare the log probability distributions for matched tokens

### Text-Based Fallback

When token IDs are not available:

1. Extract token **strings** from the original response's logprobs
2. Query the verifier model to get log probabilities at sampled positions
3. Match tokens between original and verifier responses using **token text** directly
4. Compare the log probability distributions for matched tokens

## When Is It Used?

The text-based fallback is automatically activated when:

- The verification data contains token strings but no token IDs
- The API provider doesn't support the `return_tokens_as_token_ids` parameter
- Token ID extraction fails for the majority of tokens

## Example: OpenRouter

OpenRouter returns log probabilities in this format:

```json
{
  "content": [
    {
      "token": "Hello",
      "logprob": -0.1,
      "top_logprobs": [
        {"token": "Hello", "logprob": -0.1},
        {"token": "Hi", "logprob": -0.5}
      ]
    }
  ]
}
```

Notice there's no `token_id` field. The text-based fallback will:

1. Extract the token strings: `["Hello", ...]`
2. Use these strings directly for matching
3. Compare log probabilities for tokens that appear in both distributions

## Differences from Token ID-Based Verification

| Aspect                | Token ID-Based              | Text-Based Fallback             |
| --------------------- | --------------------------- | ------------------------------- |
| **Matching**          | By token ID                 | By token string                 |
| **Precision**         | Exact (token IDs are unique)| High (but may have collisions)  |
| **Speed**             | Fast (integer comparison)   | Slightly slower (string compare)|
| **Compatibility**     | Requires token IDs          | Works with any text tokens      |
| **Tokenizer needed**  | For decoding only           | For generating predictions      |

## Limitations

1. **Token String Collisions**: Different token IDs might have the same string representation in rare cases
2. **Whitespace Sensitivity**: Token strings preserve exact whitespace, which must match
3. **Encoding Differences**: If the original and verifier use different tokenizers, matching may be less reliable

## Testing

Run the text-based fallback tests:

```bash
uv run python tests/test_text_fallback.py
```

## Integration Test with OpenRouter

To test the full flow with OpenRouter:

```bash
# Set your OpenRouter API key
export OPENROUTER_API_KEY='your-key-here'

# Run the OpenRouter integration test
python tests/providers/test_openrouter.py
```

This will:
1. Generate verification data from OpenRouter (without token IDs)
2. Start a local vLLM server
3. Verify the response using text-based matching
4. Report the verification results

## Implementation Details

The text-based fallback is implemented in `src/core.py`:

- `extract_tokens_from_logprobs()`: Accepts `text_only_fallback` parameter
- `predict_next_token_logprobs()`: Returns token strings alongside IDs
- `sample_logprobs()`: Automatically detects when to use text matching

The fallback is transparent to the user - no configuration needed!
