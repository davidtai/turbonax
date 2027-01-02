# qsa_attn_prefill_qkv_prep_core

`QsaAttnPrefillQkvPrepQuantCore` prepares Q, K and V for prefill attention from strided Q/K/V projections. For each Q head row it applies RMSNorm (256), partial RoPE (first 64 of 256 dims) and INT8 row quantization; for each K row RMSNorm and partial RoPE; for each V row a 256-value copy. Q goes to `q_q` int8 with one scale per row `q_s`; K and V go to KV cache views `ok` and `ov` bf16. The file also holds the loader (`AttnQkvStridedLoader`), the hook (`AttnRmsNormRope64Hook`) and the store (`AttnQkvPrepStore`).

## Graph

Example graph: `qsa_attn_prefill_qkv_prep_quant_bf16` (`groups/qsa/src/graphs.zig:1369`). It is a `MapCore` with an `in` chain (loader, then one epilogue hook) and a `store` node.

```mermaid
flowchart LR
  subgraph G["graph qsa_attn_prefill_qkv_prep_quant_bf16"]
    in_s["in slot<br/>AttnQkvStridedLoader"]
    in_h["in epilogue<br/>AttnRmsNormRope64Hook"]
    core["QsaAttnPrefillQkvPrepQuantCore<br/>MapCore"]
    st["store slot<br/>AttnQkvPrepStore"]
    in_s --> in_h
    in_h --> core
    core --> st
  end
  qp["q_proj bf16 [S, q_s1]"] --> in_s
  kp["k_proj bf16 [S, k_s1]"] --> in_s
  vp["v_proj bf16 [S, v_s1]"] --> in_s
  qn["q_norm bf16 [256]"] --> in_h
  kn["k_norm bf16 [256]"] --> in_h
  st --> qq["q_q int8 [1, 16, S, 256]"]
  st --> qs["q_s f32 [16 * S]"]
  st --> ok["ok bf16 [1, 2, kv_cap, 256]"]
  st --> ov["ov bf16 [1, 2, kv_cap, 256]"]
```

The core calls the loader, hook and store helpers directly on `Bindings`; the slots' `apply()` functions are not used on the Metal path.

## Inputs and outputs

| Buffer | Type | Shape | Layout |
|---|---|---|---|
| `q_proj` | bf16 | `[S, q_s1]` | Row-contiguous, read-only, 16B aligned; `q_s1 >= 8192`, `q_s1 % 8 == 0`. |
| `k_proj` | bf16 | `[S, k_s1]` | Row-contiguous, read-only, 16B aligned; `k_s1 % 8 == 0`, `k_col_off % 8 == 0`, `k_col_off + 512 <= k_s1`. |
| `v_proj` | bf16 | `[S, v_s1]` | Row-contiguous, read-only, 16B aligned; `v_s1 % 8 == 0`, `v_col_off % 8 == 0`, `v_col_off + 512 <= v_s1`. |
| `q_norm`, `k_norm` | bf16 | `[256]` | Row-contiguous, read-only, 16B aligned. |
| `q_q` | int8 | `[1, 16, S, 256]` | Row-contiguous, written, 8B aligned; head-major `local_row = head * S + t`. |
| `q_s` | f32 | `[16 * S]` | Row-contiguous, written, 4B aligned. |
| `ok`, `ov` | bf16 | `[1, 2, kv_cap, 256]` | Row-contiguous, written, 16B aligned; row `hk_idx * kv_cap + kv_write_off + tok`. |

Joined `qkvi` is passed as all three projections with `k_col_off = 8192`, `v_col_off = 8704`.

## Parts that can be swapped

| Slot | What a part must provide | Owner of the list |
|---|---|---|
| `in` | Source loader over `q_proj`, `k_proj`, `v_proj`, then one epilogue hook (`q_norm`, `k_norm`). | `groups/qsa/src/graphs.zig` (`MAP_SLOTS_QSA`, `node_qsa_attn_qkv_strided_loader`, `node_qsa_attn_rms_norm_rope64_hook`) |
| `store` | Store hook with outputs `q_q` (i8), `q_s` (f32), `ok`, `ov` (bf16). | Same file (`node_qsa_attn_qkv_prep_store`) |

## Dispatch

- Grid: `2 * S + ceilDiv(S, 2)` threadgroups; first `2 * S` are Q threadgroups (`1` head group of 8 heads per token), the rest are KV threadgroups (2 tokens each). Threadgroup: `(256, 1, 1)`.
- Threadgroup memory: 512 bytes (`cs_s[2][32]`, `sn_s[2][32]` f32); one `threadgroup_barrier`.
- Template constant: `TNX_QSA_HEAD_DIM` must be 256 (`static_assert`). Every other setting is a kernel param: `seq_len`, `offset`, `rope_dims` (64), `rope_theta`, `eps`, `hq` (16), `hk` (2), `q_s1`, `q_s2`, `k_s1`, `k_s2`, `k_col_off`, `v_s1`, `v_s2`, `v_col_off`, `kv_cap`, `kv_write_off`; `q_s2 = k_s2 = v_s2 = 1`.
- Chips: Metal 4.0 (`__METAL_VERSION__ >= 400`). The dispatch refuses non-Metal devices and a PSO with SIMD width != 32 or fewer than 256 threads per threadgroup (`OccupancyFloorFailed`).
- Zig dispatch: `encodeAttnPrefillQkvPrepQuant` in `groups/qsa/src/attn_prefill_qkv_prep.zig` (`ATTN_PREFILL_QKV_PREP_CONTRACT`).

## Exactness

- Math mode: `mlx_safe` (served rows `tnx_attn_prefill_qkv_prep_quant_fast`).
- Q: sum of squares in `fma` order over 8 values per lane, then `simd_sum`; `inv = precise::rsqrt(sum / 256 + eps)`; weight product rounded as `bfloat((x * inv) * w)`. RoPE 64 pairs lanes with `simd_shuffle_xor(4)`: lanes 0..3 compute `bfloat(x * c - y * s)`, lanes 4..7 `bfloat(y * s + x * c)`, lanes 8..31 pass through. Quant: `amax` by `simd_max`; `qsc = max(amax, 1e-20) / 127`; `clamp(rint(r / qsc), -127, 127)` as char; `q_s` is written by lane 0.
- K: sum of squares as Q; weight product rounded as `bfloat(w * bfloat(x * inv))` (weight first converted to bf16); RoPE as Q, kept bf16.
- Trig: `inv_freq = precise::exp2(-d * (1 / (RD/2)) * precise::log2(rope_theta))`, `ang = (offset + pos) * inv_freq`, `precise::cos` / `precise::sin`.
- V: 16-byte `uint4` copy.
- The file header states 0-ULP equivalence with `tnx_attn_prefill_qkv_prep_quant_fast` (`src/attention/qsa.metal`, `QSA_KERNEL == 31`).

## Tests

- `qsa/attn_prefill_qkv_prep: contract accepts joined qkvi & direct KV cache write and refuses OOB/small S/bad stride/misalignment` in `groups/qsa/src/attn_prefill_qkv_prep.zig`.
- Row L267 of `gpu-prefill-shared-attn-parity: L129 dense_stage1 + L215/L729 attn_gate_mul_quant + L267 attn_prefill_qkv_prep_quant 0-ULP + mutant` and `gpu-prefill-shared-attn-abba: L129 + L215/L729 + L267 0-ULP + paired A/B/B/A` in `tests/gpu_prefill_shared_attn_gate.zig` (0-ULP against the verbatim kernel, mutants `L267_q_scale_perturb` and `L267_k_norm_scale_2x`, paired timing).
- Zero-overhead proof 37 in `tools/turbonax_air_check.zig` (`qsa_attn_prefill_qkv_prep_quant_bf16`, with a mutant).

- `qsa_attn_prefill_qkv_prep_quant_angles_bf16` and `qsa_attn_prefill_qkv_prep_kv_angles_bf16` swap `AttnRmsNormRope64Hook` for `AttnRmsNormRope64AnglesHook`, replacing scalar `offset`/`rope_dims`/`rope_theta` with a precomputed `angles` F32 `[S, 64]` (`[cos(32), sin(32)]`) table (`S = 1..65536`) for 3D mRoPE positions.

## Limits

- `S` must be 64..65536 for the 1D offset graphs and 1..65536 for the angle-table graphs; `H_Q = 16`, `H_K = 2`, head dim 256, `rope_dims = 64` are fixed.
- Refuses NaN or non-positive `rope_theta`, NaN or negative `eps`, a non-multiple-of-8 stride or column offset, and `kv_write_off + S > kv_cap`.
- Metal only; no fallback on other backends.
