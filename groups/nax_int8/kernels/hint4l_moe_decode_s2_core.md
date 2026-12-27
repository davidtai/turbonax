# hint4l_moe_decode_s2_core

`Hint4lMoeDecodeS2WsumInlineSharedCore` computes the HINT4L-G16 expert stage-2 projection for a small decode batch. For each token it multiplies the rotated BF16 activations by the 4-bit down weights of the token's top-8 experts, weights each expert result by the routing score, adds the weighted shared-expert INT8 result times the sigmoid of the shared gate, and writes one BF16 row of 2048 values per token. It is the v2 form of v1 `hint4l_moe_gemv_stage2_wsum_inline_shared` (`HINT4_MOE_MODE == 3`, `WITH_SHARED == 2`, `INLINE_ACT_ROT == 0`, `ROWS_SG == 1`, `GROUP_SIZE == 16`) for M = 1, 2 and 3. It is a KGDAG map core; the same file holds its loader constants, the M-policy hooks and the BF16 store. `Hint4lMoeDecodeS2RowsCore` in the same file runs its sums for M = 4 to 8.

## Graph

This is the graph `nax_int8_hint4l_moe_gemv_s2_wsum_inline_shared_m1_bf16` from `groups/nax_int8/src/graphs.zig` (`makeH4DecodeS2Graph`). The `m2` and `m3` graphs differ only in their `in` epilogue hook and tile M.

```mermaid
flowchart LR
  subgraph G["graph nax_int8_hint4l_moe_gemv_s2_wsum_inline_shared_m1_bf16"]
    inb["act_rot [M*9, 512] BF16, w_dn [E, 2048, 256] U8, ms_dn [E, 2048, 2] U64,<br/>ws_dn [E, 2048, 2] FP32, inds [M*8] U32, scores [M*8] BF16"]
    shb["w_sdn [2048, 512] INT8, ws_sdn [2, 2048] FP32, gate [M] BF16"]
    in["in slot<br/>Hint4lDecodeS2Loader<br/>(constants only)"]
    epi["in epilogue<br/>Stage2DecodeM1Hook<br/>(kMTok = 1)"]
    core["Hint4lMoeDecodeS2WsumInlineSharedCore<br/>map core, 256 threads, 1536 B SMEM"]
    st["store slot<br/>Hint4lDecodeS2Bf16Store<br/>(out_ptr)"]
    out["out<br/>BF16 [M, 2048]"]
    inb --> in --> core
    shb --> core
    in -.-> epi -.-> core
    core --> st --> out
  end
```

The core reads the buffers itself through the generated `Bindings`:

- `Hint4lDecodeS2Loader` (node `nax_int8_h4_decode_s2_m1_loader`) fills `in`. It is a `hook_prologue` node whose epilogue pointer is the M policy hook. Its constants are `kKOut = 2048`, `kInter = 512`, `kTopk = 8`.
- `Stage2DecodeM1Hook`, `Stage2DecodeM2Hook` and `Stage2DecodeM3Hook` (nodes `nax_int8_h4_decode_s2_m1_hook`, `_m2_hook`, `_m3_hook`) are the `in` epilogue. Each carries one constant, `kMTok = 1`, `2` or `3`; they have no operands and no context.
- `qs_h4_s2_unwrap_in` in the core takes `Mid` as the loader and `Epi` as the policy from a `QsChain`, or the loader alone with the M1 policy.
- `Hint4lDecodeS2Bf16Store` (node `nax_int8_h4_decode_s2_bf16_store`) fills `store`. Its `out_ptr(b)` returns `b.qs__op_out` as a `device bfloat*`. The core calls `out_ptr` and writes `out` directly.
- The file includes `nax_int8/hint4l_lut_g16.qkh.hpp`; the core copies `TNX_HINT4_LUT_G16_I8` into threadgroup memory at launch.

## Inputs and outputs

From `Hint4lDecodeS2Spec` and `HINT4L_DECODE_S2_CONTRACT` in `groups/nax_int8/src/hint4l_moe_decode.zig`. M is the token count, E the expert count, total pairs = `8 * M` and total rows = `9 * M`.

| Buffer | Role | Type | Shape | Layout |
|---|---|---|---|---|
| `act_rot` | read only | BF16 | `[M * 9, 512]` | Row-contiguous, 8-byte aligned offset. Rows `0..M*8` are routed pairs (`tok * 8 + t`); rows `M*8..M*9` are the shared expert rows |
| `w_dn` | read only | U8 | `[E, 2048, 256]` | Row-contiguous packed 4-bit HINT4L-G16 (512 nibbles per row), 8-byte aligned |
| `ms_dn` | read only | U64 | `[E, 2048, 2]` | Row-contiguous: two 64-bit selector bitmaps per output row, 8-byte aligned |
| `ws_dn` | read only | FP32 | `[E, 2048, 2]` | Row-contiguous block scales, 2 per output row |
| `inds` | read only | U32 | `[M * 8]` | Flat top-K expert indices, `inds[tok * 8 + t]` |
| `scores` | read only | BF16 | `[M * 8]` | Flat routing score per pair, `scores[tok * 8 + t]` |
| `w_sdn` | read only | INT8 | `[2048, 512]` | Row-contiguous shared expert down weights, 16-byte aligned offset |
| `ws_sdn` | read only | FP32 | `[2, 2048]` | Block-major `[NB, K_OUT]`: `ws_sdn[g * 2048 + n]` |
| `gate` | read only | BF16 | `[M]` | One shared-expert gate logit per token |
| `out` | write only | BF16 | `[M, 2048]` | Row-contiguous |

The three graphs declare no scalar operands and have no params binding (`assertZeroParams` in `src/hint4l_moe_decode.zig`). Buffer slots are read from the graph ABI with `bufSlot`; the `m1`, `m2` and `m3` graphs must give each name the same slot.

## Parts that can be swapped

| Slot | What it must provide | Owner of the list |
|---|---|---|
| `in` | A loader carrying `kKOut`, `kInter`, `kTopk` as `QS_STATIC_CONSTEXPR int` | Node declarations in `groups/nax_int8/src/graphs.zig` (`makeH4DecodeS2Loader`) |
| `in` epilogue | A policy struct with `kMTok` in 1 to 3 | Same file (`makeH4DecodeS2PolicyHook`) |
| `store` | A struct with `out_ptr(b)` returning a `device bfloat*` | Same file (`node_h4_decode_s2_store`) |

`MAP_SLOTS_H4_DECODE_S2` in `src/graphs.zig` gives the slot contracts: `in` and `store` are BF16 to BF16 at row-segment granularity, with tiles `m = 1, 2, 3`, `n = 8`, `k = 512` (`TILES_H4_DECODE_S2`). The source unit list is `v2_kernel_units` in `build.zig`.

## Dispatch

- Grid: `(256, 1, 1)` threadgroups (`S2_N_BLOCKS = 2048 / 8`). Threadgroup: `(256, 1, 1)` (`S2_NT`), eight simdgroups.
- Threadgroup memory: 1536 bytes (`TNX_H4_DECODE_S2_SMEM_BYTES`, `H4_DECODE_S2_SMEM_BYTES` in `graphs.zig`), 16-byte aligned: `lut_tg[256]` FP32 at offset 0, `ex_tg_s[64]` U32 at 1024, `sc_tg_s[64]` FP32 at 1280.
- Prologue: thread `tid` (0 to 255) writes `lut_tg[tid] = float(TNX_HINT4_LUT_G16_I8[tid])`; threads below `M * 8` copy `inds` and `scores` into `ex_tg_s` and `sc_tg_s`; then one `threadgroup_barrier(mem_threadgroup)`.
- Work mapping: output column group `n = tgid.x * 8 + simdgroup`; within the simdgroup, `half_sg = lane >> 4` picks block group `g` (0 or 1, each 256 values of K) and `sub = lane & 15` picks a 16-value slice (`k0 = g * 256 + sub * 16`). Each threadgroup computes 8 output columns of all M tokens.
- Routed path: per token, eight experts; each half-simdgroup decodes 16 weights from a `uint2` pack and one bit-map, using the threadgroup table row `m4`, then `metal::dot(w, x)` on four `float4` pairs, `metal::fma(dot_val, ws_row[g], expert_acc)`, then `metal::fma(expert_acc, w_score, tok_acc)`. The 32 lanes of the simdgroup reduce `tok_acc` with `metal::simd_sum`.
- Shared path: one 16-value slice per half-simdgroup from `w_sdn` (INT8, converted to `float4`) and `act_rot[M*8 + tok]`, folded with `metal::fma(dot_s, ws_s, sh_acc)`, then `metal::simd_sum`.
- Epilogue: lane 0 writes `bfloat(metal::fma(float(bfloat(sh_tot_val)), sg, total))` to `out`, where `sg = 1 / (1 + metal::exp(-gate[tok]))`.
- Defines from the build: `TNX_H4_DECODE_S2_K_OUT`, `TNX_H4_DECODE_S2_INTER`, `TNX_H4_DECODE_S2_TOPK`, `TNX_H4_DECODE_S2_SMEM_BYTES`, emitted by `turbonax-fusion-gen` from `graphs.H4_DECODE_S2_*`.
- Chips: Metal 4.0 only (`__METAL_VERSION__ >= 400`).
- Zig dispatcher: `encodeHint4lMoeDecodeS2WsumInlineShared` and `encodeHint4lMoeDecodeS2WsumInlineSharedWithPso` in `groups/nax_int8/src/hint4l_moe_decode.zig`. It validates `HINT4L_DECODE_S2_CONTRACT`, picks the bundle for M with `stage2BundleForM`, refuses a non-Metal device, refuses fewer than 256 threads per threadgroup, and refuses a PSO whose `kernel_id` is not the M bundle's (`UnvalidatedDispatch`).

## Exactness

- Math mode: `mlx_safe` for the three served rows (`hint4l_moe_gemv_stage2_wsum_inline_shared`), read from the served table by `resolveGraphMathMode`.
- The header states 0-ULP equivalence with v1 `src/hint4l/moe.metal` (`HINT4_MOE_MODE == 3`): `L80` (`M=1`), `L96` (`M=2`) and `L36` (`M=3`), with `T=bfloat16, AT=bfloat16, K_OUT=2048, INTER=512, TOPK=8, ROWS_SG=1, GROUP_SIZE=16, TG=(256,1,1), SMEM=1536 B`.
- Accumulation order: experts are visited `t = 0..7`; each expert gives `expert_acc = fma(dot, ws, expert_acc)` and `tok_acc = fma(expert_acc, score, tok_acc)`. The shared result is folded once: `fma(float(bfloat(sh_tot)), sg, total)`. `sh_tot` is the `metal::simd_sum` over both halves of the simdgroup (32 lanes).
- `sg` is `1.0f / (1.0f + metal::exp(-g_val))`; the core states 0 stack allocas.
- Output rounding: `bfloat(...)` on write.
- The all-shader AIR lint in `tools/turbonax_air_check.zig` checks these shaders with the default budget of 0 allocas.

## Tests

- `gpu-hint4l-decode-parity: served-dispatch PR11 HINT4L decode MoE S1(M=1..3)+S2(M=1..3) 6-row bit-exact + GPU mutants` and `gpu-hint4l-decode-abba: served-dispatch PR11 HINT4L decode MoE S1(M=1..3)+S2(M=1..3) 6-row bit-exact + paired A/B/B/A` in `tests/gpu_served_dispatch_gate.zig`, through `tests/gpu_hint4l_moe_decode_gate.zig`. The gate compares the three S2 graphs bit for bit against verbatim v1 with guarded outputs. Its Stage-2 mutants are `h4_s2_m1_lut_shift` (XOR one LUT selector), `h4_s2_m2_sigmoid_denom` (denominator constant 2) and `h4_s2_m3_score_weight` (negate the routing score).
- `host: HINT4L_DECODE_S2_CONTRACT accepts min/max Domain and refuses one-past & misalignments` and `host: WithPso refuses mismatched M-specialization PSO kernel_id before binding` in `groups/nax_int8/src/hint4l_moe_decode.zig`.
- `host: generated served-dispatch table invariants and coverage accounting` in `tests/gpu_served_dispatch_gate.zig`.
- The all-shader AIR lint in `tools/turbonax_air_check.zig` compiles the three generated shaders.

## Drafted check steps: `Hint4lMoeDecodeS2RowsCore`, M = 4 to 8

The graphs `nax_int8_hint4l_moe_gemv_s2_wsum_inline_shared_m4_bf16` to `_m8_bf16` run the same sums for the 4 to 8 rows of a drafted check step in one launch, so that every row has the bits of the M=1 graph.

- The policy hooks are `Stage2DecodeM4Hook` to `Stage2DecodeM8Hook`. Buffers, grid, threadgroup and dispatcher are those of M = 1 to 3; `stage2BundleForM` picks the graph.
- The arithmetic of the routed and the shared path is that of the M = 1 to 3 core. The weights of the shared expert are read once and used for all rows.
- Rows 0-3 and rows 4-7 are one group each. The weights of a routed expert are unpacked once per group. The first row that has the expert also computes the products of the later rows of the group and parks them in threadgroup memory. Each row adds its 8 products in the order of its own list, as M = 1 does. Adding expert by expert would change the bits.
- Threadgroup memory: 26112 bytes (`H4_DECODE_S2_ROWS_SMEM_BYTES`) for a threadgroup of 256 threads, against 1536 bytes for M = 1 to 3. `lut_tg` and `sc_tg` are as for M = 1 to 3. `pair_tg[64]` U32 at 1024 holds the expert, the next pair of the group with the same expert, and whether the product is parked. `parked[24][256]` FP32 at 1536 has one value per waiting pair and thread. A thread reads only its own values, so no barrier is needed. A group of 8 rows would need 58880 bytes, more than the 32 KiB limit.
- The pair and score tables have 64 entries, which is the limit of `M * 8`. The header checks it at compile time.
- `act_rot` must hold the routed pairs in rows `0..M*8` and the shared expert in rows `M*8..M*9`, as `Hint4lMoeGroupedS1Core` and `Hint4lMoeDecodeS1SharedRowsCore` write them after the activation.
- Test: `gpu-hint4l-check-rows: all stages have plain decode's bits, and repeat them` in `tests/gpu_hint4l_check_rows_test.zig`, for 4 to 8 rows, 0 to 8 experts in common at different places of the rows' lists, and random lists of 20 and 12 experts, 20 runs each. `gpu-hint4l-check-rows: a parked product of another expert is seen` patches the kernel to take the neighbour's parked product, which must differ.

## Limits

- `M` must be 1 to 8. M = 0 or M = 9 or more is refused. The exact kernels (`stage2ExactBundleForM`) still take 1 to 3.
- `E` must be 1 to 256 (`SUPPORTED_EXPERTS`). Every other shape is fixed: `INTER = 512`, `K_OUT = 2048`, top-K = 8.
- The kernels do not check `inds`: every id must be below `E`. `MoeRouterDecodeCore` limits its ids to `E - 1` for every input, NaN included.
- Byte offsets: `act_rot`, `w_dn` and `ms_dn` 8-byte aligned; `w_sdn` 16-byte aligned.
- `stage2BundleForM` reads M from `out.shape[0]`; the contract checks `out.shape[0]` against `M` derived there, and `act_rot.shape[0]` must be `9 * M`.
- No scalar parameters; the caller must order the dispatch after any earlier write in the same encoder itself.
- Metal only.
