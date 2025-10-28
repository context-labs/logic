# LOGIC Sequence Diagram

```mermaid
sequenceDiagram
    participant Client
    participant Worker as Worker<br/>(Claimed Model)
    participant Verifier as Verifier<br/>(Known vLLM Instance)
    participant Analyzer as Statistical<br/>Analyzer

    Note over Client,Analyzer: Phase 1: Initial Sampling
    Client->>Worker: Generate response with logprobs
    Worker-->>Client: Response + log probs + token IDs

    Note over Client,Analyzer: Phase 2: Verification Sampling
    Client->>Client: Randomly sample N positions<br/>from response

    loop For each sampled position
        Client->>Client: Reconstruct context up to position
        Client->>Verifier: Query with context<br/>(request logprobs)
        Verifier-->>Client: Fresh log probs + token IDs<br/>for next token
    end

    Note over Client,Analyzer: Phase 3: Statistical Analysis
    Client->>Analyzer: Compare distributions:<br/>• Original log probs<br/>• Verification log probs

    Analyzer->>Analyzer: Compute metrics:<br/>• KS statistic<br/>• p-value<br/>• Correlation<br/>• Mean difference

    Analyzer->>Analyzer: Kolmogorov-Smirnov test:<br/>Are distributions from<br/>same source?

    Analyzer-->>Client: Verdict + confidence score

    alt High p-value (>0.9)
        Note over Client: ✅ PASS: Same model
    else Low p-value (<0.1)
        Note over Client: ❌ FAIL: Different models<br/>(Potential spoofing detected)
    else Uncertain (0.3-0.7)
        Note over Client: ⚠️ UNCERTAIN: Increase samples
    end
```
