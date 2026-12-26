# narrow_gemm_n32_core

`NarrowGemmN32Core` is the 32-column BF16 NAX matrix multiply core ported from `src/narrow/gemm_n32.metal`. It multiplies row-contiguous BF16 activations `x [L, K]` by row-contiguous BF16 weights `w [32, K]^T` (`K % 256 == 0`, any `L >= 1`) in FP32 with an explicit 8-way binary-tree reduction, rounding once to `y [L, 32]` (`bf16`, `f16`, or `f32`). It targets DeepSeek-V4.1's 32-head indexer head-weight projection (`N = 32, K = 5120`).

## Graph

Built from the KGDAG as a `MapCore` root (`tree.MapCore.initMinimalMetal`) with `in` and `store` slots from `groups/gemm_gather/kernels/narrow_gemm_n32_core.qkh.hpp`. The three sibling graphs (`gemm_gather_narrow_n32_{bf16,f16,f32}`) share the core and loader and swap only the store hook.

```mermaid
flowchart LR
  subgraph G["graph gemm_gather_narrow_n32_f32"]
    ldr["in slot<br/>NarrowGemmN32Bf16Loader"]
    core["MapCore kind<br/>NarrowGemmN32Core"]
    st["store slot<br/>NarrowGemmN32F32Store"]
    ldr --> core
    core --> st
  end
  x["x bf16 [L, K]"] --> ldr
  w["w bf16 [32, K]"] --> ldr
  st --> y["y bf16|f16|f32 [L, 32]"]
```

## Inputs and outputs

| Buffer | Type | Shape | Layout |
|---|---|---|---|
| `x` | bfloat16 | `[L, K]` | Row-contiguous, 16-byte aligned, `K % 256 == 0`. |
| `w` | bfloat16 | `[32, K]` | Row-contiguous, 16-byte aligned. |
| `y` | bfloat16 / float16 / float32 | `[L, 32]` | Row-contiguous, must not alias `x` or `w`. |

`Params` is `NarrowGemmN32Params` (`l_rows` u32); `k_dim` is required `[[function_constant(0)]]`.

## Parts that can be swapped

| Slot | What a part must provide | Owner of the list |
|---|---|---|
| `in` | `NarrowGemmN32Bf16Loader` declaring `x`, `w` | `groups/gemm_gather/src/graphs.zig` |
| `store` | `Store::Impl::store_pair(b, row, h0, v0, v1)` (`bf16`, `f16`, or `f32`) | `groups/gemm_gather/src/graphs.zig`, `narrow_gemm_n32_core.qkh.hpp` |

## Dispatch

- Grid: `(1, ceil(L / 16), 1)`, Threadgroup: `(256, 1, 1)` (8 simdgroups).
- Threadgroup memory: `16,384 B` (`part[8][16][32]` f32).
- Zig dispatch: `encodeNarrowGemmN32` in `groups/gemm_gather/src/narrow.zig`.

## Exactness

- Math mode: `mlx_safe`.
- Each simdgroup splits `K` into an eighth (`KQ = K / 8`, step 32), feeds two 16x32x16 NAX `matmul2d` accumulators (`ca`, `cb`), stores `ca + cb` to threadgroup memory, and reduces across the 8 simdgroups in fixed binary-tree order `((s0+s1)+(s2+s3))+((s4+s5)+(s6+s7))`, rounding once on store — bit-identical to `src/narrow/gemm_n32.metal`.

## Limits

- `N == 32`, `K % 256 == 0`, `L >= 1`; `x` and `w` must be `bfloat16`; Metal 4.0 NAX only (SIMD width 32, `max_tg_threads >= 256`).
