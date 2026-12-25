# gdn_decode_1disp_core

`GdnDecode1DispCore` runs the whole linear GDN decode step for a short token window `TL` in one dispatch: conv1d (k=4) + SiLU + Q/K L2-RMSNorm on `qkv`, `a`/`b` softplus/exp/sigmoid decay and beta, the linear state recurrence, per-head RMSNorm(128) * `norm_w` * sigmoid(z) + SplitMix64 + 256-point FWHT, and writes `x_rot`, `conv_out` and `state_out`. It is the KGDAG replacement for `tnx_gdn_decode_1disp_strided` (`EPI_MODE == 11, FUSE_AB == 0, STATE_OUT == 1, OUT_I8 == 0, LINEAR == 1, LAZY_COMMIT == 0`). The same file holds two loaders (`TL = 1` and `TL = 8`) and one store hook.

## Graph

This is the graph `gdn_decode_1disp_strided_tl1_bf16` in `GRAPHS` in `groups/gdn/src/graphs.zig`. `gdn_decode_1disp_strided_tl8_bf16` uses the same core and store and differs in the loader (`kTl = 8`) and in the threadgroup memory (`8 * 1040 = 8320` bytes).

```mermaid
flowchart LR
  subgraph G["graph gdn_decode_1disp_strided_tl1_bf16"]
    qkv["qkv<br/>BF16 [T, QS]"]
    ab["a_in, b_in<br/>BF16 [T, AB]"]
    s["conv_state, state_in, conv_w<br/>a_log, dt_bias, q_scale, k_scale"]
    zn["z_buf, norm_w<br/>BF16"]
    in["in slot<br/>GdnDecode1DispBf16Tl1Loader"]
    core["GdnDecode1DispCore<br/>MapCore, TL=1, JOBS_PER_T=4"]
    st["store slot<br/>GdnDecode1DispBf16Store"]
    xr["x_rot<br/>BF16 [T, 4096]"]
    co["conv_out<br/>BF16 [1, 3, 8192]"]
    so["state_out<br/>BF16 [1, 32, 128, 128]"]
    qkv --> in
    ab --> in
    s --> in
    zn --> in
    in --> core --> st
    st --> xr
    st --> co
    st --> so
  end
```

The core loads device data through the loader (`loadConvTap4`, `loadConvW4`, `loadQScale`, `loadKScale`, `loadAIn`, `loadBIn`, `loadALog`, `loadDtBias`, `loadState4`, `loadZNorm8`) and writes through the store (`storeConvOut4`, `storeState4`, `storeXRot8`, `roundState4`). The map core declares seven scalars (`Decode1DispParams`): `qs_stride`, `ab_stride`, `a_off`, `b_off`, `z_off`, `z_stride`, `eps_bits`.

## Inputs and outputs

| Buffer | Slot | Role | Type | Shape | Layout |
|---|---|---|---|---|---|
| `qkv` | 0 | read only | BF16 | `[T, QS]` or `[1, T, QS]` | Row-contiguous. Served `QS`: 8192 (standalone) or 12288 (joined QKVZ). |
| `a_in` | 1 | read only | BF16 | `[T, AB]` or `[1, T, AB]` | Row-contiguous. `a_off` is 0 in both served layouts. |
| `b_in` | 2 | read only | BF16 | `[T, AB]` or `[1, T, AB]` | Row-contiguous. `b_off` 0 (separate `AB = 32`) or 32 (joined `AB = 64`). May alias `a_in`. |
| `conv_state` | 3 | read only | BF16 | `[1, 3, 8192]` or `[3, 8192]` | Row-contiguous. |
| `state_in` | 4 | read only | BF16 | `[1, 32, 128, 128]` | Row-contiguous. |
| `conv_w` | 5 | read only | BF16 | `[8192, 4]` | Row-contiguous. |
| `a_log` | 6 | read only | BF16 | `[32]` | Row-contiguous. |
| `dt_bias` | 7 | read only | BF16 | `[32]` | Row-contiguous. |
| `q_scale` | 8 | read only | BF16 | `[1]` or `[]` | Row-contiguous. |
| `k_scale` | 9 | read only | BF16 | `[1]` or `[]` | Row-contiguous. |
| `z_buf` | 10 | read only | BF16 | `[T, Z_STRIDE]` or `[1, T, Z_STRIDE]` | Row-contiguous. Served `(z_stride, z_off)`: `(4096, 0)` or `(12288, 8192)`. May alias `qkv`. |
| `norm_w` | 11 | read only | BF16 | `[128]` | Row-contiguous. |
| `x_rot` | 12 | write only | BF16 | `[T, 4096]` | Row-contiguous, non-aliasing. |
| `conv_out` | 13 | write only | BF16 | `[1, 3, 8192]` or `[3, 8192]` | Row-contiguous, non-aliasing. |
| `state_out` | 14 | write only | BF16 | `[1, 32, 128, 128]` | Row-contiguous, non-aliasing. |
| Params | 15 | inline | `Decode1DispParams` | seven `u32`: `qs_stride`, `ab_stride`, `a_off`, `b_off`, `z_off`, `z_stride`, `eps_bits` | Inline parameter buffer. |

## Parts that can be swapped

| Slot | What it must provide | Owner of the list |
|---|---|---|
| `in` | A source loader with an `Impl` typedef (core loader) and `kHk`, `kHv`, `kConvDim`, `kTl`, plus `loadConvTap4`, `loadConvW4`, `loadQScale`, `loadKScale`, `loadAIn`, `loadBIn`, `loadALog`, `loadDtBias`, `loadState4`, `loadZNorm8` | `node_gdn_d1d_bf16_tl1_loader` and `node_gdn_d1d_bf16_tl8_loader` in `groups/gdn/src/graphs.zig`; `GdnDecode1DispLoader<StateIsF32, ALogIsF32, kTlVal>` in `gdn_decode_1disp_core.qkh.hpp` |
| `store` | A store hook with an `Impl` typedef and `roundState4`, `storeConvOut4`, `storeState4`, `storeXRot8` | `node_gdn_d1d_bf16_store` in `groups/gdn/src/graphs.zig`; `GdnDecode1DispStore<StateIsF32>` in `gdn_decode_1disp_core.qkh.hpp` |

`makeMapSlots` accepts only `row_segment` granularity, tiles `{1, 128, 128}` and `{8, 128, 128}`, BF16 to FP32 and back to BF16, width ratio 1:1, and no transform. `TILES_D1D` in `graphs.zig` lists the two tiles; the two dispatch roots must have identical buffer slots (checked at comptime in `decode_1disp.zig`).

## Dispatch

| Item | Value |
|---|---|
| Grid | `(1, HV / 2, B)` = `(1, 16, B)` threadgroups. |
| Threadgroup | `(32, 32, 1)` = 1024 threads; 32 simdgroups. |
| Threadgroup memory | `TL * 1040` bytes: 1040 for `TL = 1`, 8320 for `TL = 8` (`Decode1DispSmem`: `q_smem[TL][128]`, `k_smem[TL][128]`, `v_smem[TL][256]`, `g_smem[TL][2]`, `b_smem[TL][2]`). |
| Template arguments | None; `TL` is a compile-time constant in the loader (`kTl`). Build-time defines `TNX_GDN_{HK,HV,DK,DV,CONV_DIM,CONV_TAPS,CONV_STATE_ROWS,DECODE_1DISP_ROW_SMEM_BYTES}`; needs `qs_kernel.h` and `SIGN_LUT_HEADER` (`tnx_sign_mask8`). |
| Chips | Metal 4.0 only. |
| Zig dispatcher | `encodeDecode1DispStrided` / `encodeDecode1DispStridedWithPso` in `groups/gdn/src/decode_1disp.zig` with `DECODE_1DISP_CONTRACT`. `bundleForTl` maps `TL = 1` to `gdn_decode_1disp_strided_tl1_bf16` and `TL = 8` to `..._tl8_bf16`; `smemBytesForTl` returns the matching threadgroup memory. |

Block `y` is the head pair (`hv0 = blk * 2`), block `z` is batch, `warp_id >> 4` selects the head within the pair and `warp_id & 15` selects 8 DV rows (`dv_base = (sgid & 15) * 8`). Stage 1 spreads `TL * 4` jobs (Q, K, V0, V1 per token) across 32 simdgroups; stage 2 computes `g` and `beta` for `2 * TL` head-tokens on lane 0; stage 3 prefetches 8 state rows into `float4` registers, barriers, and steps the recurrence `TL` times; stage 4 has one simdgroup per token apply norm + gate + FWHT. The dispatcher checks the PSO's `kernel_id` matches the `TL` bundle (`error.UnvalidatedDispatch`), SIMD width 32 and at least 1024 threads per threadgroup.

## Exactness

- Stage 1: 4 taps (`t..t+3`) from `conv_state` (rows 0..2) or `qkv`; `acc += float(tap[i]) * float(cw[j])` unfused in order `tap0..tap3`; `conv = bfloat(acc)`; SiLU as `bfloat(1) / (bfloat(1) + bfloat(metal::exp(float(fabs(conv)))))` with the `conv < 0 ? sy : 1 - sy` sign branch; Q/K: `sumsq` in FP32, `metal::simd_sum`, `inv = metal::precise::rsqrt(sumsq / 128.0f + 1e-6f)`, `scale * bfloat(1) * bfloat(float(act) * inv)`. For `TL = 1`, `conv_out` rows 0..2 reuse taps 1..3; for `TL = 8`, rows are loaded at `TL + 0..2`.
- Stage 2: `bv` sigmoid is the same BF16 form; `apd = float(av) + dt_bias`; softplus: `apd > 20` -> `apd`; else `ex = metal::precise::exp(apd)`, `xp1 = 1 + ex`, if `xp1 == 1` -> `ex` else `ex * (metal::log(xp1) / (xp1 - 1))`; `g = metal::precise::exp(-(metal::precise::exp(a_log) * sp))`; `b = float(bsig)`.
- Stage 3: for each token, `st = st * g`, `kv_mem = simd_sum(st * kk)`, `delta = (v - kv_mem) * beta`, `st = st + kk * delta`, `out = simd_sum(st * qq)` stored to `v_smem` as `bfloat(out)` by lane 0, then `st = Store::roundState4(st)` rounds to BF16 each token.
- Stage 4: same RMSNorm, gate, SplitMix64 sign flip `tnx_sign_mask8(k_blk)` and FWHT256 (`0.0625f` via `as_type<float>(0x3D800000)`) as `GdnNormGateQuantCore`; writes `x_rot` as `bfloat(v)`.
- The header states exact 0-ULP equivalence with verbatim `src/qwen4/epilogue.metal` (`EPI_MODE == 11, FUSE_AB == 0, STATE_OUT == 1, LINEAR == 1`).
- Math mode: `mlx_safe` (the two served rows `tnx_gdn_decode_1disp_strided`, `TL=1` at L93 and `TL=8` at L203, are `mlx_safe`; generator default is `mlx_safe`).

## Tests

- `gdn/decode_1disp: comptime ABI slots, TL domain, and fail-closed PSO guard` in `groups/gdn/src/decode_1disp.zig`: slot indices, both `TL` in `{1, 8}`, refusal of `TL` in `{0, 2, 7, 9, 12, 13}`, FP32 state/`a_log` dtypes, non-served `QS`, `z_off`, misaligned `qkv`, aliasing, and mismatched `TL` PSO (`error.UnvalidatedDispatch`).
- `host: generated served-dispatch table invariants and coverage accounting` in `tests/gpu_served_dispatch_gate.zig` via `runGdnHostContractTests` in `tests/gpu_gdn_gate.zig`.
- `gpu-gdn-parity: ...` and `gpu-gdn-abba: ...` in `tests/gpu_served_dispatch_gate.zig` (body `verifyDecode1DispCase` in `tests/gpu_gdn_gate.zig`), plus `gpu-pr12-l35-d1d-parity: served-dispatch PR12 L35 (M=3 S1) + GDN decode_1disp (L93 TL=1, L203 TL=8) bit-exact + oracles + 3 GPU mutants` and `gpu-pr12-l35-d1d-abba: ...` in the same file.
- `runGdnPerRowVerification` also runs `gdn_decode_1disp_strided_tl{1,8}_bf16` with standalone `qkv`/`z`, joined `ab`, and `verifyDecode1DispZeroTapNegWeightEdge` (zero taps and negative weights), in `tests/gpu_gdn_gate.zig`.
- The all-shader Metal 4.0 AIR lint in `tools/turbonax_air_check.zig` covers both generated shaders. No named zero-overhead proof entry exists for either graph.

## Limits

- Served domain only: `TL` in `{1, 8}`, `B <= 1`, `QS` in `{8192, 12288}`, `(ab_stride, a_off, b_off)` in `{(32, 0, 0), (64, 0, 32)}`, `(z_stride, z_off)` in `{(4096, 0), (12288, 8192)}`.
- Only BF16 state and BF16 `a_log` are accepted (`StateIsF32 = false`, `ALogIsF32 = false` in both loaders); FP32 state or `a_log` fails closed with `error.InvalidDType`.
- Contract refuses `eps` that is non-finite or negative, misaligned buffers (16/8/2-byte rules), and any output aliasing an input or state.
- The `static_assert`s require `HK = 16, HV = 32, DK = 128, DV = 128, C = 8192, CONV_TAPS = 4, CONV_STATE_ROWS = 3` and `ROW_SMEM_BYTES == 1040`.
- Metal only; a non-Metal device returns `error.UnsupportedOperation`.
