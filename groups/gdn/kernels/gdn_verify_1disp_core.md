# gdn_verify_1disp_core

`GdnVerify1DispCore` is the single-dispatch read-only GDN verify core. In one launch it runs the fused `a`/`b` dot product from `(x_in, w_ab)`, conv1d (k=4) + SiLU + Q/K L2-RMSNorm on `qkv`, the `a`/`b` softplus/exp/sigmoid decay and beta, the state recurrence, and per-head RMSNorm(128) * `norm_w` * sigmoid(z) + SplitMix64 + 256-point FWHT to `x_rot`. It also writes the replay prework (`pk`, `pv`, `pg`, `conv_in`) and, in linear mode only, the full-accept `conv_out` and `state_out`. It is the KGDAG replacement for `tnx_gdn_verify_1disp_fused_ab_final` (linear) and `tnx_gdn_verify_1disp_fused_ab` (branching tree), both `EPI_MODE == 11, FUSE_AB == 1, OUT_I8 == 0, LAZY_COMMIT == 0`. The same file holds 13 loader structs and one store hook.

## Graph

This is the graph `gdn_verify_1disp_fused_ab_final_tl2_bf16` in `GRAPHS` in `groups/gdn/src/graphs.zig` (`makeV1dGraphWithStore`). The linear graphs run `TL = 2..8` with loaders `GdnVerify1DispBf16Tl{2..8}Loader` and the linear store `node_gdn_v1d_bf16_store`. The tree graphs run `TL = 3..8` with the loader `GdnVerify1DispTreeBf16Tl{3..8}Loader`, which adds the read-only `parents` input (`[6 * TL]` i32), and the tree store `node_gdn_v1d_tree_bf16_store`, which declares `conv_out` and `state_out` for the core but does not write them (the core takes the tree branch instead).

```mermaid
flowchart LR
  subgraph G["graph gdn_verify_1disp_fused_ab_final_tl2_bf16"]
    rd["qkv, x_in, w_ab<br/>conv_state, state_in, conv_w<br/>a_log, dt_bias, q_scale, k_scale<br/>z_buf, norm_w"]
    in["in slot<br/>GdnVerify1DispBf16Tl2Loader"]
    core["GdnVerify1DispCore<br/>MapCore, TL=2, N_K_SG=8, IS_TREE=false"]
    st["store slot<br/>GdnVerify1DispBf16Store"]
    xr["x_rot"]
    dout["pk, pv, pg, conv_in<br/>conv_out, state_out"]
    rd --> core
    in -.-> core
    core --> st --> xr
    core --> dout
  end
```

The core reads device buffers directly through the `Bindings` fields (`b.qs__op_qkv`, `b.qs__op_state_in`, and so on), and writes directly to `x_rot`, `pk`, `pv`, `pg`, `conv_in`, `conv_out` and `state_out`. The loader supplies only compile-time constants (`kHk`, `kHv`, `kConvDim`, `kTl`, `kIsTree`, `kNKSg`) and the context `apply`. The store hook supplies the context `apply`, which writes `x_rot`. The map core declares five scalars (`Verify1DispParams`): `qs_stride`, `k_dim`, `z_off`, `z_stride`, `eps_bits`.

## Inputs and outputs

Linear mode (19 buffers); the tree mode has the same buffers except that it has no `conv_out` and no `state_out` and adds `parents`.

| Buffer | Linear slot | Role | Type | Shape | Layout |
|---|---|---|---|---|---|
| `qkv` | 0 | read only | BF16 | `[T, QS]` or `[1, T, QS]` | Row-contiguous. Served `QS`: 8192 or 12288. |
| `x_in` | 1 | read only | BF16 | `[T, 2048]` or `[1, T, 2048]` | Row-contiguous, 16-byte aligned. |
| `w_ab` | 2 | read only | BF16 | `[2048, 64]` | Row-contiguous, 4-byte aligned. |
| `conv_state` | 3 | read only | BF16 | `[1, 3, 8192]` or `[3, 8192]` | Row-contiguous. Never written. |
| `state_in` | 4 | read only | BF16 | `[1, 32, 128, 128]` | Row-contiguous. Never written. |
| `conv_w` | 5 | read only | BF16 | `[8192, 4]` | Row-contiguous. |
| `a_log` | 6 | read only | BF16 | `[32]` | Row-contiguous. |
| `dt_bias` | 7 | read only | BF16 | `[32]` | Row-contiguous. |
| `q_scale` | 8 | read only | BF16 | `[1]` or `[]` | Row-contiguous. |
| `k_scale` | 9 | read only | BF16 | `[1]` or `[]` | Row-contiguous. |
| `z_buf` | 10 | read only | BF16 | `[T, z_stride]` or `[1, T, z_stride]` | Row-contiguous. Served `(z_stride, z_off)`: `(4096, 0)` or `(12288, 8192)`. May alias `qkv`. |
| `norm_w` | 11 | read only | BF16 | `[128]` | Row-contiguous. |
| `x_rot` | 12 | write only | BF16 | `[T, 4096]` | Row-contiguous, non-aliasing. |
| `pk` | 13 | write only | FP32 | `[T, 16, 128]` or `[1, T, 16, 128]` | Row-contiguous, 16-byte aligned. Replay prework keys. |
| `pv` | 14 | write only | FP32 | `[T, 32, 128]` or `[1, T, 32, 128]` | Row-contiguous, 16-byte aligned. Replay prework values. |
| `pg` | 15 | write only | FP32 | `[T, 32, 2]` or `[1, T, 32, 2]` | Row-contiguous, 4-byte aligned. Replay prework `(g, beta)`. |
| `conv_in` | 16 | write only | BF16 | `[1, 3 + T, 8192]` or `[3 + T, 8192]` | Row-contiguous. Replay staging: 3 live conv rows plus `T` qkv rows. |
| `conv_out` | 17 | write only (linear only) | BF16 | `[1, 3, 8192]` or `[3, 8192]` | Row-contiguous. Full-accept trailing conv state. |
| `state_out` | 18 | write only (linear only) | BF16 | `[1, 32, 128, 128]` | Row-contiguous. Full-accept final SSM state. |
| `parents` | tree only | read only | I32 | `[6 * TL]` | Row-contiguous, 4-byte aligned. `[0..TL)` parent indices, `[TL..5*TL)` conv1d tap rows, `[5*TL..6*TL)` keep flags. |
| Params | 19 (linear) / 18 (tree) | inline | `Verify1DispParams` | five `u32`: `qs_stride`, `k_dim`, `z_off`, `z_stride`, `eps_bits` | Inline parameter buffer. |

## Parts that can be swapped

| Slot | What it must provide | Owner of the list |
|---|---|---|
| `in` | A source loader with an `Impl` typedef (struct with `kHk`, `kHv`, `kConvDim`, `kTl`, `kIsTree`, `kNKSg`, `apply`) | `node_gdn_v1d_bf16_tl{2..8}_loader`, `node_gdn_v1d_tree_bf16_tl{3..8}_loader` in `groups/gdn/src/graphs.zig`; `GdnVerify1DispLoader<kTlVal, kIsTreeVal>` in `gdn_verify_1disp_core.qkh.hpp` |
| `store` | A store hook with context `apply` | `node_gdn_v1d_bf16_store` and `node_gdn_v1d_tree_bf16_store` in `groups/gdn/src/graphs.zig`; `GdnVerify1DispBf16Store` in `gdn_verify_1disp_core.qkh.hpp` |

`makeMapSlots` accepts only `row_segment` granularity, tiles `{m, 128, 128}` for `m = 2..8` (`TILES_V1D`), BF16 to FP32 and back to BF16, width ratio 1:1, and no transform. The core body reads the `k*` constants from the loader's `Impl`.

## Dispatch

| Item | Value |
|---|---|
| Grid | `(1, HV / 2, B)` = `(1, 16, B)` threadgroups. |
| Threadgroup | `(32, 32, 1)` = 1024 threads; 32 simdgroups. |
| Threadgroup memory | `TL * 1040 + 512` bytes (`Verify1DispSmem`: same layout as `Decode1DispSmem` plus `red_ab[32][4]` floats). `TL = 2`: 2592 bytes; `TL = 8`: 8832 bytes (`VERIFY_1DISP_TL*_SMEM_BYTES` in `graphs.zig`). |
| Template arguments | None; `TL` and `IS_TREE` are compile-time constants in the loader. Build-time defines `TNX_GDN_{HK,HV,DK,DV,CONV_DIM,CONV_TAPS,CONV_STATE_ROWS,DECODE_1DISP_ROW_SMEM_BYTES,VERIFY_AB_SMEM_BYTES}`; needs `qs_kernel.h` and `SIGN_LUT_HEADER` (`tnx_sign_mask8`). |
| Chips | Metal 4.0 only. |
| Zig dispatcher | `encodeVerify1Disp` / `encodeVerify1DispWithPso` and `encodeVerify1DispTree` / `encodeVerify1DispTreeWithPso` in `groups/gdn/src/verify_1disp.zig`, with `VERIFY_1DISP_CONTRACT` and `VERIFY_1DISP_TREE_CONTRACT`. `bundleForTl` and `treeBundleForTl` pick the graph; `smemBytesForTl` returns the matching memory. |

The launch has four stages. Stage 0 runs the fused `a`/`b` dot product over `TL * N_K_SG` simdgroups (`N_K_SG = 8` for `TL <= 4`, `4` for `TL >= 5`), reducing per-lane accumulators with `simd_sum` into `red_ab[sgid][0..3]`. Stage 1 runs `TL * 4` conv + norm + prework jobs (Q, K, V0, V1) and writes `q_out`/`k_out` into SMEM, `pk`, `pv`, `conv_in` (and `conv_out` in linear mode). Stage 2 computes `g` and `beta` on lane 0 of `2 * TL` simdgroups and writes `pg`. Stage 3 runs the recurrence, with 8 `float4` state rows per lane in registers (linear) or `st[8][4]` plus saved `kept[TL][8]` (tree). Stage 4 runs one simdgroup per token for the RMSNorm + gate + SplitMix64 + FWHT256. The dispatcher checks the PSO `kernel_id` against the `TL` bundle (`error.UnvalidatedDispatch`), SIMD width 32 and at least 1024 threads per threadgroup.

## Exactness

- Stage 0: `acc_a0 = fma(xv, wa[0], acc_a0)` and the matching `acc_b0`, `acc_a1`, `acc_b1`, over `k = (k_sg * 32 + lane) * 8` stepping by `N_K_SG * 256`; `x_in` is read as two `vec<bfloat, 4>` per 8; `w_ab` as two `vec<bfloat, 2>` per `k + r` row. Per simdgroup `simd_sum(acc_a0)`, `simd_sum(acc_b0)`, `simd_sum(acc_a1)`, `simd_sum(acc_b1)` are stored to `red_ab`.
- Stage 1: conv + SiLU uses `conv = bfloat(acc)`, `sy = bfloat(1) / (bfloat(1) + bfloat(exp(float(fabs(conv)))))`, sign branch, `act_v = conv * sig`; Q/K norm `inv = precise::rsqrt(sumsq / 128.0f + 1e-6f)`; `qkv_v = scale * bfloat(1) * bfloat(float(act) * inv)`. `pk` receives the FP32 widening of `qkv_v`, `pv` the FP32 widening of `act0..3`.
- Stage 2: `av = bfloat(tot_a)`, `bv = bfloat(tot_b)`; sigmoid and softplus are the same BF16/precise forms as `GdnDecode1DispCore` (`apd > 20` -> `apd`, `xp1 == 1` -> `ex`, else `ex * (log(xp1) / (xp1 - 1))`); `g = precise::exp(-(precise::exp(a_log) * sp))`. In tree mode the conv taps and `conv_in` rows come from `parents[TL + t * 4 + 0..3]` and `parents[0..TL)`.
- Stage 3: same recurrence and BF16 round per token as `GdnDecode1DispCore`. Tree mode restores `st` from `kept[par]` when `t > 0 && parents[t] != t - 1`, and saves the next state into `kept[t]` when the keep flag `parents[5 * TL + t] != 0`. Linear mode stores `conv_out` (when `t == 0` for rows `TL + 0..2`) and `state_out` after the loop; the live `conv_state` and `state_in` are never written.
- Stage 4: same RMSNorm + gate + SplitMix64 sign mask + FWHT256 (`0.0625f`) as `GdnDecode1DispCore`; writes `x_rot`.
- The header states exact 0-ULP equivalence with verbatim `src/qwen4/epilogue.metal` (`EPI_MODE == 11, FUSE_AB == 1, LINEAR == 1, STATE_OUT == 2` for linear; `LINEAR == 0, STATE_OUT == 0` for tree).
- Math mode: `mlx_safe`. Every served `qs_ck_tnx_gdn_verify_1disp_fused_ab_*` pipeline row in the served table is `mlx_safe`; the generator's default is `mlx_safe`.

## Tests

- `gdn/verify_1disp: comptime ABI slots, TL={2,3,4} domain, read-only aliasing, and PSO guard` in `groups/gdn/src/verify_1disp.zig`: slot indices, linear `TL` in `{2..8}` and tree `TL` in `{3..8}` accepted, `{0, 1, 9..12}` refused (and `TL = 2` on tree), refusal of output aliasing `state_in`, `conv_state`, `conv_in`, `pk`, `pv`, `pg`, `x_rot` (including partial overlap by non-zero byte offset), 16-byte alignment refusal on `x_in`, and mismatched `TL` PSO.
- The GDN host-contract test `runGdnHostContractTests` in `tests/gpu_gdn_gate.zig` (called from `host: generated served-dispatch table invariants and coverage accounting` in `tests/gpu_served_dispatch_gate.zig`) does not cover `verify_1disp`: the verify rows in `tests/generated_served_dispatch_table.zig` carry `family = .builtin` and no `v2_graph` field.
- `gpu-pr14-mtp-verify-parity: 8 MTP verify kernels 0-ULP + oracles + 8 GPU mutants` and `gpu-pr14-mtp-verify-abba: 8 MTP verify kernels 0-ULP + 1-process A/B/B/A speed gate` in `tests/gpu_pr14_mtp_verify_gate.zig`; body `verifyGdnVerify1Disp`: linear `TL` in `{2, 3, 4}` (joined and standalone layouts), 0-ULP against v1 plus a replay check through `encodeDecodeReplay` and a GPU mutant `gdn_verify_1disp_delta_sign`.
- `gpu-pr15-dflash2-verify-parity: 0-ULP + oracles + 21 sentinel GPU mutants across all 4 families` and `gpu-pr15-dflash2-verify-abba: ...` in `tests/gpu_pr15_dflash2_verify_gate.zig`; body `runFamilyB` calls `runOneGdnVerify` for linear `TL` 5..8 and tree `TL` 3..8, with sentinel mutants for linear TL5 and tree TL4 and checks that the live `conv_state` and `state_in` are unchanged.
- The all-shader Metal 4.0 AIR lint in `tools/turbonax_air_check.zig` covers all generated shaders. The stack-alloca table in the same tool allows 3 allocas for the six tree graphs; the linear graphs have a budget of 0. No named zero-overhead proof entry exists for `gdn_verify_1disp_*`.

## Limits

- Linear `TL` in `{2..8}`; tree `TL` in `{3..8}`; `TL` 0, 1 and 9..12 refused. `B <= 1`.
- `qs_stride` in `{8192, 12288}`; `(z_stride, z_off)` in `{(4096, 0), (12288, 8192)}`; `k_dim` must be 2048; `w_ab` must be `[2048, 64]`; `parents` must be `[6 * TL]` in tree mode.
- Only BF16 state, `qkv`, `conv_*`, `x_in`, `w_ab`, `z_buf`, `norm_w` and `x_rot`; `pk`, `pv`, `pg` are FP32. The tree contract refuses `eps <= 0`; the linear contract refuses `eps < 0` or non-finite.
- Alignment: `x_in`, `pk`, `pv` 16-byte; `qkv`, `conv_state`, `state_in`, `conv_w`, `z_buf`, `norm_w`, `x_rot`, `conv_in`, `conv_out`, `state_out` 8-byte; `w_ab`, `pg`, `parents` 4-byte; `a_log`, `dt_bias`, `q_scale`, `k_scale` 2-byte.
- The store hook `GdnVerify1DispBf16Store` only writes `x_rot` via `apply`; all other outputs (`pk`, `pv`, `pg`, `conv_in`, `conv_out`, `state_out`) are written directly by the core through its `Bindings`.
- Outputs may alias no input, and may not overlap `conv_state` or `state_in`. `z_buf` may alias `qkv`.
- Tree mode keeps `float st[8][4]` and `vec<bfloat,4> kept[TL][8]` in private memory (`gdn_verify_1disp_core.qkh.hpp:431, 441`); the AIR lint allows 3 allocas for the six tree graphs (`tools/turbonax_air_check.zig:197-202`).
- Metal only; no CUDA, HIP or RDNA 4 implementation.
