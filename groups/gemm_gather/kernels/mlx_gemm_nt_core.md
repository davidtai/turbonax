# mlx_gemm_nt_core

`MlxGemmNtCore` is the MLX-exact NAX NT matrix multiply core ported from `src/mlx_gemm/mlx_gemm_{loop,nt}.metal`. It computes `y [M, N] (f32) = a [M, K] (TA) . b [N, K]^T (TB)` with MMA dtype `T` (`bf16`, `f16`, or `f32`), optional BK-block accumulation (`KBLK`), and post-loop accumulator rounding to `out_round_mode` (`f32`, `bf16`, or `f16`) widened back to `f32`. It targets DeepSeek-V4.1's router GEMM (`N = 384, K = 5120`) and `wo_a` group GEMM (`N = 1024, K = 4096`).

## Graph

Built from the KGDAG as a `MapCore` root (`tree.MapCore.initMinimalMetal`) with swappable `(TA, TB, MMA, KBLK)` loaders and `MlxGemmNtF32Store` from `groups/gemm_gather/kernels/mlx_gemm_nt_core.qkh.hpp` (using `gemm_gather_nax_common.qkh.hpp`). The 26 graphs cover all same-dtype and mixed-dtype `(TA, TB)` combinations across single and BK-blocked accumulation.

```mermaid
flowchart LR
  subgraph G["graph gemm_gather_mlx_nt_bf16_bf16_mma_bf16_single"]
    ldr["in slot<br/>MlxGemmBf16Bf16MmaBf16SingleLoader"]
    core["MapCore kind<br/>MlxGemmNtCore"]
    st["store slot<br/>MlxGemmNtF32Store"]
    ldr --> core
    core --> st
  end
  a["a bf16|f16|f32 [M, K]"] --> ldr
  b["b bf16|f16|f32 [N, K]"] --> ldr
  st --> y["y f32 [M, N]"]
```

## Inputs and outputs

| Buffer | Type | Shape | Layout |
|---|---|---|---|
| `a` | bfloat16 / float16 / float32 | `[M, K]` | Row-contiguous. |
| `b` | bfloat16 / float16 / float32 | `[N, K]` | Row-contiguous. |
| `y` | float32 | `[M, N]` | Row-contiguous, must not alias `a` or `b`. |

`Params` is `MlxGemmNtParams` (`m_rows`, `n_cols`, `k_dim` u32); `align_m`, `align_n`, `align_k`, and `out_round_mode` (`0=f32`, `1=bf16`, `2=f16`) are required `[[function_constant(0..3)]]`.

## Parts that can be swapped

| Slot | What a part must provide | Owner of the list |
|---|---|---|
| `in` | `Impl` exporting `TaType`, `TbType`, `MmaType`, `kBlocked` | `groups/gemm_gather/src/graphs.zig`, `mlx_gemm_nt_core.qkh.hpp` |
| `store` | `MlxGemmNtF32Store::round_and_store` | `groups/gemm_gather/kernels/mlx_gemm_nt_core.qkh.hpp` |

## Dispatch

- Tile: `BM = 64, BN = 128, BK = 256, WM = 2, WN = 4, SWZ = 1`.
- Grid: `(ceil(N / 128) * 2, ceil(ceil(M / 64) / 2), 1)`, Threadgroup: `(256, 1, 1)` (8 simdgroups).
- Threadgroup memory: `0 B`.
- Zig dispatch: `encodeMlxGemmNt` in `groups/gemm_gather/src/mlx_gemm.zig`.

## Exactness

- Math mode: `mlx_safe`.
- Matches MLX v0.32.3 `steel_gemm_fused_nax.h` `nt` tile order (`SK = 32`, `16x32x16` NAX MMA), with optional BK-256 blocked accumulation (`KBLK = true`) and post-loop `static_cast<OUT_R>` widened to `f32` — bit-identical to `src/mlx_gemm/mlx_gemm_{loop,nt}.metal`.

## Limits

- `M, N, K >= 1`, 2D row-contiguous tensors, `y` must be `float32`; Metal 4.0 NAX only (SIMD width 32, `max_tg_threads >= 256`).
