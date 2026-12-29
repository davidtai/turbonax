# qsa_oq4e_attn_decode_core

Composable Metal 4.0 KGDAG core for oQ4e full-attention decode Q/K prep (`HQ = 16`, `KH = 2`, `GQA = 8`, `D = 256`, `ROT = 64`, `M = 1..16`):

- `AttnOq4ePrepQkCore` (`qsa_oq4e_prep_qk_bf16`): fused Q/K RMSNorm (F32 `1 + w` scale), MRoPE (`ROT = 64`), persistent KV-cache K/V append, and exact BF16 `sigmoid(gate)`.
  - `kv_pos` is the position of the rotation, `kv_write_pos` the first cache row that K and V are written to. They are equal in the trunk; an MTP head has two different ones. `encodeOq4ePrepQk` takes `kv_pos` when `kv_write_pos` is null.
  - The core takes the rotation position from the loader hook `rotation_pos(b, p)`. `AttnOq4ePrepQkLoader` returns `kv_pos`; a graph whose position is known only on the GPU binds a loader that reads it from a buffer.

Dense SDPA chains/combine and unrotated gate-mul are served by the unified cores in `qsa_dense_sdpa_unified_core.qkh.hpp` and `qsa_merge_gate_unified_core.qkh.hpp`.

## Dataflow

```mermaid
flowchart LR
    in["q_proj, k_proj, v_proj (BF16)<br/>q_scale, k_scale, inv_freq (F32)"] --> L["AttnOq4ePrepQkLoader"]
    L --> C["AttnOq4ePrepQkCore<br/>F32 (1 + w) Q/K RMSNorm + MRoPE (ROT=64)<br/>exact BF16 sigmoid(gate)"]
    C --> S["AttnOq4ePrepQkStore"]
    S --> q["queries BF16 [1, 16, M, 256]"]
    S --> kv["kv_k_cache / kv_v_cache [1, 2, kv_max_seq, 256]"]
    S --> g["gate_sig BF16 [M, 4096]"]
```

## Exactness

- Math mode: `.mlx_safe` (`-fmetal-math-mode=safe -DQS_REQUIRE_PRECISE=1 -DQS_FP_CONTRACT_ON=1`).
- Zero LLVM AIR stack allocas (`allocas = 0`) and zero outlined helper functions.
