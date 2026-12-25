# gdn_wy_prep_v6_core

`GdnWyPrepV6Core` is fusion stage 1 of the GDN prefill. For each sequence chunk of 64 tokens it runs the depthwise conv1d (k=4) + SiLU + L2-RMSNorm on Q and K, computes the NAX `K @ K^T` and `Q @ K^T` score tiles, builds the decay/beta prefix sums, forms the causal `A` tile and the Neumann inverse factors (`4x4 -> 8x8 -> 16x16 -> 32x32`, then a NAX 32x32 cross block), and writes `w`, `u`, `a`, `g_cum`, `q_out`, `k_out` and trailing `conv_out`. It is the KGDAG replacement for `tnx_gdn_wy_prep_prework_fused_v6` (`WY_KERNEL == 1, PREWORK == 1, WY_PREP_NAX == 1, WY_FAST == 1, WY_V6 == 1`). The same file holds four loader variants and one store hook.

## Graph

This is the graph `gdn_wy_prep_v6_bf16` in `GRAPHS` in `groups/gdn/src/graphs.zig` (`graph_gdn_wy_prep_v6_bf16`). The other three graphs have the same core and store and differ only in the loader: `gdn_wy_prep_v6_bf16_init` (adds `conv_state`), `gdn_wy_prep_v6_f32_alog` and `gdn_wy_prep_v6_f32_alog_init` read `a_log` as FP32.

```mermaid
flowchart LR
  subgraph G["graph gdn_wy_prep_v6_bf16"]
    qkv["qkv<br/>BF16 [B, S, 12288]"]
    cw["conv_w<br/>BF16 [8192, 4]"]
    ab["a_in, b_in<br/>BF16 [B, S, 64]"]
    p["a_log [32], dt_bias [32]<br/>q_scale [1], k_scale [1]"]
    in["in slot<br/>GdnWyPrepBf16NoInitLoader"]
    core["GdnWyPrepV6Core<br/>MapCore, BT=64, DK=128"]
    st["store slot<br/>GdnWyPrepStore"]
    outs["w, u, a, g_cum<br/>q_out, k_out, conv_out"]
    qkv --> in
    cw --> in
    ab --> in
    p --> in
    in --> core --> st --> outs
  end
```

The `*_init` graphs also feed `conv_state` `[B, 3, 8192]` into the loader (buffer slot 1, before `conv_w`). The core reads device buffers in three places: through the loader's `loadConvW4`, `loadConvW2`, `loadQkvRow4`, `loadQkvRow2`, `loadALog`, `loadDtBias`, `loadAIn`, `loadBIn`; through the store's pointer accessors (`qOutPtr`, `kOutPtr`, `convOutPtr`, `gCumPtr`, `aOutPtr`, `wOutPtr`, `uOutPtr`); and through parameters obtained from the loader (`kEpsBits`, `kQkvStride`, etc.). The map core declares the scalar `seq_len` (`WyPrepParams`), read as `p.qs__op_seq_len`.

## Inputs and outputs

| Buffer | Slot (no-init / init) | Role | Type | Shape | Layout |
|---|---|---|---|---|---|
| `qkv` | 0 / 0 | read only | BF16 | `[B, S, 12288]` | Row-contiguous. `Q`, `K`, `V` sit at columns 0..8191 (joined conv layout), `Z` at 8192..12287; `QKV_OFF = 0`. |
| `conv_state` | - / 1 | read only | BF16 | `[B, 3, 8192]` | Row-contiguous. Only in the two `*_init` graphs. |
| `conv_w` | 1 / 2 | read only | BF16 | `[8192, 4]` | Row-contiguous. Channel `ch` has taps `ch * 4 .. +4`. |
| `a_in` | 2 / 3 | read only | BF16 | `[B, S, 64]` | Row-contiguous. Column `A_OFF = 0`, head `hv`. |
| `b_in` | 3 / 4 | read only | BF16 | `[B, S, 64]` | Row-contiguous. Column `B_OFF = 32`, head `hv`. May alias `a_in`. |
| `a_log` | 4 / 5 | read only | BF16 (or FP32) | `[32]` | Row-contiguous. |
| `dt_bias` | 5 / 6 | read only | BF16 | `[32]` | Row-contiguous. |
| `q_scale` | 6 / 7 | read only | BF16 | `[1]` | Row-contiguous. |
| `k_scale` | 7 / 8 | read only | BF16 | `[1]` | Row-contiguous. |
| `w` | 8 / 9 | write only | BF16 | `[B, 32, n_chunks, 64, 128]` | Row-contiguous. |
| `u` | 9 / 10 | write only | BF16 | `[B, 32, n_chunks, 64, 128]` | Row-contiguous. |
| `a` | 10 / 11 | write only | BF16 | `[B, 32, n_chunks, 64, 64]` | Row-contiguous. Causal, `row >= col`. |
| `g_cum` | 11 / 12 | write only | FP32 | `[B, 32, n_chunks, 64]` | Row-contiguous. |
| `q_out` | 12 / 13 | write only | BF16 | `[B, n_chunks * 64, 16, 128]` | Row-contiguous. |
| `k_out` | 13 / 14 | write only | BF16 | `[B, n_chunks * 64, 16, 128]` | Row-contiguous. |
| `conv_out` | 14 / 15 | write only | BF16 | `[B, 3, 8192]` | Row-contiguous. Last 3 rows of the sequence. |
| Params | 15 / 16 | inline | `WyPrepParams` | one `u32`, `seq_len` | Inline parameter buffer. |

The compile-time check in `groups/gdn/src/graphs.zig` checks that the generated `Params` has the size of `WyPrepParams`.

## Parts that can be swapped

| Slot | What it must provide | Owner of the list |
|---|---|---|
| `in` | A source loader with an `Impl` typedef and `kHk`, `kHv`, `kQkvStride`, `kQkvOff`, `kAStride`, `kAOff`, `kBStride`, `kBOff`, `kEpsBits`, `kHasConvInit`, plus `loadQScale`, `loadKScale`, `loadALog`, `loadDtBias`, `loadAIn`, `loadBIn`, `loadConvW4`, `loadConvW2`, `loadQkvRow4`, `loadQkvRow2` | `node_gdn_wy_prep_*_loader` in `groups/gdn/src/graphs.zig`; `GdnWyPrepLoader<ALogIsF32, HasConvInit>` in `gdn_wy_prep_v6_core.qkh.hpp` |
| `store` | A store hook with the seven output pointer accessors | `node_gdn_wy_prep_store` in `groups/gdn/src/graphs.zig`; `GdnWyPrepStore` in `gdn_wy_prep_v6_core.qkh.hpp` |

`makeMapSlots` accepts only `row_segment` granularity, tile `{m = 64, n = 128, k = 128}`, BF16 to FP32 and back to BF16, width ratio 1:1, and no transform.

## Dispatch

| Item | Value |
|---|---|
| Grid | `(HK, n_chunks, B)` = `(16, ceilDiv(S, 64), B)` threadgroups; `B` is 1 in the served domain. |
| Threadgroup | `(256, 1, 1)` = 256 threads; 8 simdgroups. |
| Threadgroup memory | `WY_PREP_SMEM_BYTES` = 16384 bytes. `PrepSmem` is a union of three layouts; `static_assert(sizeof(PrepSmem) <= TNX_GDN_WY_PREP_SMEM_BYTES)`. |
| Template arguments | None. Build-time defines `TNX_GDN_{HK,HV,DK,DV,CHUNK_BT,CONV_DIM,CONV_TAPS,CONV_STATE_ROWS,QKV_STRIDE,QKV_OFF,AB_STRIDE,A_OFF,B_OFF,EPS_BITS,WY_PREP_SMEM_BYTES}`; needs `qs_kernel.h` and `mpp.metal` (NAX `matmul2d`). |
| Chips | Metal 4.0 only; uses NAX matrix units through `mpp::tensor_ops::matmul2d` with `execution_simdgroups<8>`. |
| Zig dispatcher | `encodeWyPrepV6` in `groups/gdn/src/wy_prep.zig` with `WY_PREP_CONTRACT`. It picks the graph by `a_log` dtype and the presence of `conv_state`. |

Block `x` is `hk`, `y` is chunk `c`, `z` is batch `b`. Simdgroup `sg`, lane `lane`. Per chunk the core runs: `qk_pass` 0 (Q) and 1 (K) through conv1d + SiLU + L2-RMSNorm into `q_out`/`k_out`; two 64x64x128 NAX multiplies `K @ K^T` and `Q @ K^T`; the decay prefix sums and `g_cum` per `hv` head (heads 0 and 1 compute concurrently in simdgroups 0 and 1, later heads reuse `meta[0]`); the `A` tile store (row `>=` col kept, `bfloat(c_qkt[i] * dec)`); the inverse steps and the `W` (64x128x64 NAX), `U` (64x64x64 NAX) stores with fused V-conv+SiLU. The dispatcher checks SIMD width 32 and at least 256 threads per threadgroup.

## Exactness

- Conv + SiLU (`eval_conv_silu1`, used for both the Q/K and V paths): `acc = fma(t0, cw0, fma(t1, cw1, fma(t2, cw2, t3 * cw3)))`; `cv_f = float(bfloat(acc))`; SiLU uses `em = metal::fast::exp(-metal::abs(cv_f))`, `sy = metal::fast::divide(em, 1 + em)`, `sg = cv_f < 0 ? sy : 1 - sy`; `bfloat(cv_f * sg)`. L2-RMSNorm: `sumsq` is `fma(a0^2, ...)` across 4 values then `metal::simd_sum`; `inv = metal::rsqrt(sumsq * 0.0078125f + qk_eps)`; each element `bfloat(scale_val * bfloat(float(a) * inv))`.
- Q/K trailing rows: `bfloat(0)` pads past `S`; the last `S - 3 <= gr < S` rows of `qkv` are also copied to `conv_out`.
- `g_cum`/`beta`: `apd = float(bfloat(a_in + dt_bias))`; softplus follows three branches: `apd > 20` -> `apd`; `apd < -20` -> `metal::fast::exp(apd)`; else `metal::fast::log(1 + metal::fast::exp(apd))`. `lg = -(exp(a_log) * sp)`. Prefix sum by `metal::simd_prefix_inclusive_sum` over 32 lanes; the second half starts at lane 31's total. `beta` from `b_in` with the same sigmoid form as SiLU.
- Factored decay: when all `g_cum` are within `(-75, 75)` (`ok_flag != 0`), the powers `exp_pos = exp2(p * log2(e))`, `exp_neg = exp2(-p * log2(e))` and `exp_lb = beta * exp_pos` are used; otherwise the unfactored `metal::exp(g_cum[row] - g_cum[col])` path runs, and `exp_lb` falls back to `beta * exp2(p * log2(e))`.
- Inverse: `4x4 -> 8x8` in simdgroup shuffles with `metal::fma`; `8x8 -> 16x16` and `16x16 -> 32x32` in FP32 SMEM; step 3 packs `T00`/`T11` to BF16 and calls NAX `multiply` 32x32x32 (`op32.run(tT11, tS32, c_b)` then `op32.run(tS32b, tT00, c_t10)`), storing `bfloat(-c_t10 * weight)`; `W` is NAX 64x128x64 (`op_wy128`), `U` is NAX 64x64x64 (`op_wy64`).
- Store hook `apply` writes `bfloat(v)` RNE to `w[row * 128 + col]`.
- The header states exact 0-ULP equivalence with verbatim `src/qwen4/gdn_chunk.metal` (`WY_KERNEL==1, PREWORK==1, WY_PREP_NAX==1, WY_FAST==1, WY_V6==1`).
- Math mode: `mlx_safe`. The served table maps the three `tnx_gdn_wy_prep_prework_fused_v6` rows to `mlx_safe`; the generator falls back to `mlx_safe` for unlisted graphs.

## Tests

- `gdn/wy_prep: comptime ABI slots and fail-closed contract` in `groups/gdn/src/wy_prep.zig`: slot indices for all four graphs, `n_chunks = 20`, BF16 `a_log` with and without `conv_state`, refusal of `S < 64`, `B = 2`, `float16` `a_log` and wrong `qkv` stride.
- `host: generated served-dispatch table invariants and coverage accounting` in `tests/gpu_served_dispatch_gate.zig` via `runGdnHostContractTests` in `tests/gpu_gdn_gate.zig`.
- `gpu-gdn-parity: ...` and `gpu-gdn-abba: ...` in `tests/gpu_served_dispatch_gate.zig`; body `runGdnPerRowVerification` in `tests/gpu_gdn_gate.zig` calls `verifyWyPrepRow` for the three served rows and `verifyAllBf16WyStateOutAndPrepInit` for `wy_prep_v6_bf16_init`, compared against verbatim v1 and an f64 oracle with GPU mutants.
- Zero-overhead AIR proof 18, `gdn_wy_prep_v6_bf16`, in `tools/turbonax_air_check.zig`; the all-shader AIR lint also covers it.

## Limits

- `B == 1` and `S >= 64` (`MIN_SEQ_LEN`, matching v1 `validatePreworkArgsMode`). `n_chunks = ceilDiv(S, 64)` must be `<= maxInt(i32) / 64`.
- Fixed geometry `HK = 16`, `HV = 32`, `DK = DV = 128`, `CHUNK_BT = 64`, `QKV_STRIDE = 12288`, `AB_STRIDE = 64`, conv dimension 8192, 4 taps, 3 conv state rows. The `static_assert`s reject other values.
- `a_log` must be BF16 or FP32 (`DT_BF16_OR_F32`); `q_scale` and `k_scale` must be `[1]`; `a_in` and `b_in` must be `[B, S, 64]`.
- Metal only; a non-Metal device returns `error.UnsupportedOperation`. No CUDA, HIP or RDNA 4 implementation.
