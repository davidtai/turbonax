# qsa_oq4e_attn_decode_core

Composable Metal 4.0 KGDAG cores for oQ4e dense full-attention decode (`HQ = 16`, `KH = 2`, `GQA = 8`, `D = 256`, `ROT = 64`, `M = 1..16`):

1. `AttnOq4ePrepQkCore` (`qsa_oq4e_prep_qk_bf16`): fused Q/K RMSNorm (F32 `1 + w` scale), MRoPE (`ROT = 64`), persistent KV-cache K/V append, and exact BF16 `sigmoid(gate)`.
2. `AttnOq4eDenseSdpaChainsCore` (`qsa_oq4e_dense_sdpa_p1_chains_bf16`, `qsa_oq4e_dense_sdpa_p2_chains_bf16`): 4-key register-prefetched online-softmax key chains matching stock MLX `sdpa_vector` (`Plan 1`: `< 1024` keys, 32 chains, `HPT = 2`, `SG = 4`, coalesced `float4` `outs` layout `[row * HQ + head, chain=32, D=256]`; `Plan 2`: `1024..16383` keys, 128 partitions, `[row * HQ + head, block=128, D=256]`).
3. `AttnOq4eDenseSdpaCombineCore` (`qsa_oq4e_dense_sdpa_p1_combine_bf16`, `qsa_oq4e_dense_sdpa_p2_combine_bf16`): 4-way `D = 256` split closing reduction (`Grid = (16, 4, rows)` = `64 * rows` TGs, `TG = 256` = 8 SGs, 64 D-elements/TG, `8192 B` zero-bank-conflict SMEM, 1 barrier) fused with BF16 `* gate_sig` directly into `[rows, HQ * D]`.
4. `QsaOq4eAttnGateMulCore` (`qsa_oq4e_attn_gate_mul_bf16`): unrotated BF16 `[1, HQ, M, D] * gate_sig -> [M, HQ * D]` for sparse QSA / MTP.

## Graph

```mermaid
flowchart LR
  subgraph P1["Plan 1 (< 1024 keys)"]
    p1c_in["AttnDenseSdpaPlan1ChainsHook"] --> p1c["AttnOq4eDenseSdpaChainsCore<br/>Grid (32, 2, rows), TG 128"] --> p1c_st["AttnDenseSdpaPlan1ChainsStore<br/>coalesced float4 outs [R*HQ, 32, 256]"]
    p1m_in["AttnDenseSdpaPlan1CombineHook"] --> p1m["AttnOq4eDenseSdpaCombineCore<br/>Grid (16, 4, rows), TG 256, SMEM 8192 B"] --> p1m_st["AttnDenseSdpaCombineStore"]
    p1c_st --> p1m_in
  end
  subgraph P2["Plan 2 (1024..16383 keys)"]
    p2c_in["AttnDenseSdpaPlan2ChainsHook"] --> p2c["AttnOq4eDenseSdpaChainsCore<br/>Grid (2, 1, 128*rows), TG (32, 8, 1)"] --> p2c_st["AttnDenseSdpaPlan2ChainsStore<br/>bf16 partials [R*HQ, 128, 256]"]
    p2m_in["AttnDenseSdpaPlan2CombineHook"] --> p2m["AttnOq4eDenseSdpaCombineCore<br/>Grid (16, 4, rows), TG 256, SMEM 8192 B"] --> p2m_st["AttnDenseSdpaCombineStore"]
    p2c_st --> p2m_in
  end
```

## Dispatch & Memory Layout

- **Plan 1 chains (`qsa_oq4e_dense_sdpa_p1_chains_bf16`):** Grid `(32, 2, slice_rows)`, TG `(128, 1, 1)`, SMEM `0 B`. Stores `outs` in `[row * HQ + head, chain=32, D=256]` via two coalesced 16-byte `float4` stores per lane (`16B`-aligned `outs` required, enforced fail-closed in `validateChains` / `validateCombine` via `op_contract.isByteOffsetAligned` -> `error.InvalidShape`).
- **Plan 1 combine (`qsa_oq4e_dense_sdpa_p1_combine_bf16`):** Grid `(16, 4, slice_rows)`, TG `(256, 1, 1)`, SMEM `8192 B` (`64 * 32 * 4`). Each TG owns one 64-element D slice (`d_base = block_y * 64`), cooperatively loads `[chain=32, d_local=64]` with two coalesced `float4` loads per thread into XOR-swizzled bank-conflict-free SMEM (`ch ^ (d_local & 31) ^ ((d_local >> 5) << 1)`), runs 1 barrier, reduces across `chain = simd_lid` via exact `metal::simd_sum`, and uses `vec<bfloat, 4>` (`8B`-aligned `gate_sig` / `out` enforced in `validateCombine`).
- **Plan 2 chains (`qsa_oq4e_dense_sdpa_p2_chains_bf16`):** Grid `(2, 1, 128 * slice_rows)`, TG `(32, 8, 1)`, SMEM `0 B`. Stores BF16 `partials` in `[row * HQ + head, block=128, D=256]`.
- **Plan 2 combine (`qsa_oq4e_dense_sdpa_p2_combine_bf16`):** Grid `(16, 4, slice_rows)`, TG `(256, 1, 1)`, SMEM `8192 B`. Each TG owns one 64-element D slice; all 8 SGs each accumulate 4 of the 32 block-chains across the 4 strides (`bi = 0..3`, reusing `fast::exp` factors via `simd_shuffle`) with coalesced `bfloat2` loads (`128 B` per block across 32 lanes, `4B`-aligned buffer required), write into XOR-swizzled bank-conflict-free SMEM (`b0 ^ (d_local & 31) ^ (d_local >> 5)`), run 1 barrier, and reduce across `b0 = simd_lid` via exact `metal::simd_sum`.

## Exactness

- Math mode: `.mlx_safe` (`-fmetal-math-mode=safe -DQS_REQUIRE_PRECISE=1 -DQS_FP_CONTRACT_ON=1`).
- Preserves the exact FP32 accumulation order (`bi = 0..3`) and 32-lane `metal::simd_sum` butterfly reduction order of stock MLX 0.33.0 `sdpa_vector` and `sdpa_vector_2pass_2`, achieving 0-ULP bit-exact parity across Plan 1, Plan 2, and `1024`-key straddle splits (`M = 1..16`).
- Zero LLVM AIR stack allocas (`allocas = 0`) and zero outlined helper functions across all 6 graphs.

## Tests

- Comptime ABI, SMEM, and split-geometry tests in `groups/qsa/src/oq4e_attn_decode.zig`.
- Metal 4.0 AIR zero-overhead proofs (`dag == direct` + `+1.0f` mutant catch, `allocas = 0`) for `p1_combine` and `p2_combine` in `tools/turbonax_air_check.zig` (`zig build v2-test`).
- Live GPU 0-ULP parity vs stock MLX 0.33.0 (`short_p1`, `plan1`, `straddle`, `plan2`, `M = 1..16`), multi-split `D = 256` boundary & launch-geometry checks, mutant catch, and fail-closed negative contract/alignment tests in `tests/gpu_oq4e_gdn_attn_lm_gate.zig` (`zig build gpu-oq4e-gdn-attn-lm-parity`).
