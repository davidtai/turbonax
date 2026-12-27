# qsa_oq4e_attn_decode_core

Composable Metal 4.0 KGDAG core for oQ4e full-attention decode Q/K prep (`HQ = 16`, `KH = 2`, `GQA = 8`, `D = 256`, `ROT = 64`, `M = 1..16`):

- `AttnOq4ePrepQkCore` (`qsa_oq4e_prep_qk_bf16`): fused Q/K RMSNorm (F32 `1 + w` scale), MRoPE (`ROT = 64`), persistent KV-cache K/V append, and exact BF16 `sigmoid(gate)`.

Dense SDPA chains/combine and unrotated gate-mul are served by the unified cores in `qsa_dense_sdpa_unified_core.qkh.hpp` and `qsa_attn_gate_epilogue_unified_core.qkh.hpp`.

## Exactness

- Math mode: `.mlx_safe` (`-fmetal-math-mode=safe -DQS_REQUIRE_PRECISE=1 -DQS_FP_CONTRACT_ON=1`).
- Zero LLVM AIR stack allocas (`allocas = 0`) and zero outlined helper functions.
