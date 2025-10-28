# Verification Flow with Text-Based Fallback

## Architecture Overview

```
┌─────────────────────────────────────────────────────────────────┐
│                     Verification Data Input                      │
│                   (from sample.py or API)                        │
└─────────────────┬───────────────────────────────────────────────┘
                  │
                  ▼
         ┌────────────────────┐
         │ Extract Tokens     │
         │ (with IDs?)        │
         └────────┬───────────┘
                  │
         ┌────────┴────────┐
         │                 │
    YES  │                 │  NO
         │                 │
         ▼                 ▼
┌─────────────────┐  ┌──────────────────────┐
│ Token ID Mode   │  │ Text Fallback Mode   │
│                 │  │                      │
│ • Extract IDs   │  │ • Extract strings    │
│ • Match by ID   │  │ • Match by text      │
│ • Fast & exact  │  │ • Works always       │
└────────┬────────┘  └──────────┬───────────┘
         │                      │
         └──────────┬───────────┘
                    │
                    ▼
         ┌────────────────────┐
         │ Sample Positions   │
         │ & Query Verifier   │
         └────────┬───────────┘
                  │
                  ▼
         ┌────────────────────┐
         │ Compare Logprobs   │
         │ (KS Test)          │
         └────────┬───────────┘
                  │
                  ▼
         ┌────────────────────┐
         │ Verification       │
         │ Result             │
         └────────────────────┘
```

## Decision Flow

```
Input: logprobs from API
│
├─ Has token_id field? ──YES──> Use Token ID Mode ──┐
│                                                     │
└─ NO ──> Retry with text_only_fallback=True        │
              │                                      │
              ├─ Extracted tokens? ──YES──> Use Text Mode ─┤
              │                                      │
              └─ NO ──> Error: No token data        │
                                                     │
                                             ┌───────┘
                                             │
                                             ▼
                                    Run Verification
```

## Token ID Mode (Default)

**When Used:**
- vLLM with `return_tokens_as_token_ids=True`
- OpenAI API
- Most local inference servers
- Any API that returns token IDs

**Matching Strategy:**
```python
# Original logprobs
{token_id: 9906, logprob: -0.1}  # "Hello"
{token_id: 1917, logprob: -0.2}  # " world"

# Verifier logprobs
{token_id: 9906, logprob: -0.11}  # "Hello"
{token_id: 1917, logprob: -0.19}  # " world"

# Match by ID: 9906 -> compare -0.1 vs -0.11
#              1917 -> compare -0.2 vs -0.19
```

**Advantages:**
- ✅ Exact matching (IDs are unique)
- ✅ Fast (integer comparison)
- ✅ No ambiguity

## Text Fallback Mode (Automatic)

**When Used:**
- OpenRouter API
- APIs without token ID support
- Custom proxies that strip IDs
- When token ID extraction fails

**Matching Strategy:**
```python
# Original logprobs
{token: "Hello", logprob: -0.1}
{token: " world", logprob: -0.2}

# Verifier logprobs
{token: "Hello", logprob: -0.11}
{token: " world", logprob: -0.19}

# Match by text: "Hello" -> compare -0.1 vs -0.11
#                " world" -> compare -0.2 vs -0.19
```

**Advantages:**
- ✅ Works with any API
- ✅ Transparent fallback
- ✅ High accuracy (text is distinctive)

**Considerations:**
- ⚠️ Slightly slower (string comparison)
- ⚠️ Rare collision risk (different tokens, same string)
- ⚠️ Whitespace sensitive

## Comparison Table

| Feature              | Token ID Mode       | Text Fallback Mode    |
|---------------------|---------------------|----------------------|
| **Matching key**    | Token ID (integer)  | Token text (string)  |
| **Precision**       | Exact               | Very high            |
| **Speed**           | Fastest             | Fast                 |
| **API requirements**| Must have token IDs | Only needs text      |
| **Collision risk**  | Zero                | Near zero            |
| **Use case**        | Local models        | Remote APIs          |

## Code Path Example

### Token ID Path
```python
# In sample_logprobs()
extracted_tokens, extracted_token_ids = await self.extract_tokens_from_logprobs(
    logprobs, text_only_fallback=False  # Try IDs first
)

if len(extracted_tokens) >= 2:
    use_text_matching = False  # We have IDs!
    # ... proceed with token ID matching
```

### Text Fallback Path
```python
# In sample_logprobs()
if len(extracted_tokens) < 2 and len(logprobs.get("content", [])) > 0:
    logger.warning("Token IDs not available. Falling back to text-based matching.")

    extracted_tokens, extracted_token_ids = await self.extract_tokens_from_logprobs(
        logprobs, text_only_fallback=True  # Extract text only
    )
    use_text_matching = True  # Use text matching!
    # ... proceed with text matching
```

## Real-World Example

### OpenRouter Response (No Token IDs)
```json
{
  "choices": [{
    "logprobs": {
      "content": [
        {"token": "Quantum", "logprob": -0.23},
        {"token": " computing", "logprob": -0.11},
        {"token": " is", "logprob": -0.05}
      ]
    }
  }]
}
```

### System Response
```
[INFO] Token IDs not available in verification data.
       Falling back to text-based matching.
[INFO] Using text-based matching: True
[INFO] Number of tokens: 3

Starting verification...

Position 1/1: token index 2
  Token ' is' (ID: -1): orig=-0.050, fresh=-0.052, diff=0.002

Verification complete: 10 valid pairs from 1 positions

=== Verification Results ===
Verdict: ✓ PASS
Same Model Probability: 0.9234
```

The fallback is completely transparent to the user!
