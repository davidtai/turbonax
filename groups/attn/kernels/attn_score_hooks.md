# attn_score_hooks

Composable score-masking (`AttnCausalWindowScoreBf16Hook`, `AttnCausalWindowScoreF16Hook`, `AttnCausalWindowScoreI8Hook`) and speculative verify-tree key-slot resolution (`AttnTreePathResolverHook`) KGDAG epilogue hooks for `groups/attn/`.

```mermaid
flowchart LR
  ld["Attention Loader"] --> h1["AttnCausalWindowScore{Bf16,F16,I8}Hook"] --> c1["AttnDenseNaxCore / AttnDenseNax256Q8Core"]
  ld2["AttnLaneTailLoaderD256"] --> h2["AttnTreePathResolverHook"] --> c2["AttnLaneTailBf16Core"]
```
