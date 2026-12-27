# nax_bf16_matmul_core

`NaxBf16MatmulCore` is the BM = 64 Metal 4.0 NAX GEMM core of `quickgroup-nax-bf16`. It computes `y_out [M, N] = x_in [M, K] @ W^T` with BF16 inputs, F32 accumulation in a `matmul2d` cooperative tensor, and a BF16 store. It has two weight paths, selected at compile time by the weight hook. The direct-tensor path reads a dense BF16 weight straight from device memory and uses no threadgroup memory. The staged path double-buffers a quantized weight tile through threadgroup memory; the MLX affine Q4-G64 loader uses it. The file also defines the dense hooks `NaxBf16ActLoader`, `Bf16DenseWeightLoader` and `NaxBf16StoreBf16`, which other graphs reuse.

## Graph

Both graphs of this core are in `groups/nax_bf16/src/oq4e_graphs.zig`. Example, `nax_bf16_gemm_nt_bf16`:

```mermaid
flowchart LR
  subgraph G["graph nax_bf16_gemm_nt_bf16"]
    act["act slot<br/>NaxBf16ActLoader"]
    w["weight slot<br/>Bf16DenseWeightLoader"]
    core["MatmulCore kind<br/>NaxBf16MatmulCore<br/>(k_fold = null)"]
    st["store slot<br/>NaxBf16StoreBf16"]
    act --> core
    w --> core
    core --> st
  end
  x["x_in bf16 [M, K]"] --> act
  wi["w_in bf16 [N, K]"] --> w
  st --> y["y_out bf16 [M, N]"]
```

`nax_bf16_gemm_q4_g64_bf16` (built by `makeNaxBf16QuantGraph`) uses the same act and store hooks with `MlxAffineQ4G64WeightLoader` (node `mlx_affine_q4_g64_weight_loader`, from `nax_bf16_mlx_affine_loaders.qkh.hpp`) in the `weight` slot. The three hooks in this file also fill the slots of `nax_bf16_narrow_nt_bf16` (`NaxBf16NarrowDecodeCore`). In the four MoE graphs `nax_bf16_moe_*` (`NaxBf16MoeCore`), `NaxBf16ActLoader` is in all four, `Bf16DenseWeightLoader` only in `nax_bf16_moe_nt_bf16` and `nax_bf16_moe_nt_scatter_det_i32`, and `NaxBf16StoreBf16` only in `nax_bf16_moe_nt_bf16` and `nax_bf16_moe_q4_g64_bf16`.

## Inputs and outputs

| Graph | Buffer | Type | Shape | Notes |
|---|---|---|---|---|
| both | `x_in` | bfloat16 | `[M, K]` | Row-contiguous. |
| `gemm_nt` | `w_in` | bfloat16 | `[N, K]` | NT layout. The hook also supports NN (`TRANSPOSE_B == false`), but every graph layout sets `transpose_b = true`. |
| `gemm_q4_g64` | `w_q` | uint32 | `[N, K / 8]` | Q4, 8 values per word. |
| `gemm_q4_g64` | `w_scales`, `w_biases` | bfloat16 | `[N, K / 64]` | One per group of 64. |
| both | `y_out` | bfloat16 | `[M, N]` | Declared `buffer_rw` in the store node. |

`Params` is `NaxBf16GemmParams` with `m_dim`, `n_dim`, `k_dim` (u32). Buffer and params slots come from `deriveRootAbiLayout` through `bufSlot` and `paramsSlot` in `groups/nax_bf16/src/dispatch.zig`.

## Parts that can be swapped

| Slot | What a part must provide | Owner of the list |
|---|---|---|
| `act` | `make_tensor(b, m0, k0, m_len, k_len, K)` returning a BF16 `metal::tensor` | `NAX_BF16_MATMUL_SLOT_CONTRACTS` in `groups/nax_bf16/src/oq4e_graphs.zig` |
| `weight` | Direct path: `is_direct_tensor = true` and `make_tensor<TRANSPOSE_B>(b, n0, k0, n_len, k_len, N, K)`. Staged path: `uses_tgp_staging = true`, `k_quantum`, `tgp_stride(bk)`, `init`, `fetch` and `store_tgp` | Same file; the type pairs list BF16 and seven quant formats |
| `k_fold` | Must be null (`::QsIdentityHook`); the core has a `QS_STATIC_ASSERT` | Same file |
| `store` | `store_coop_tile<BM, BN, ALIGN_M, ALIGN_N>(op, ...)`; a `QsChain` is unwrapped to its epilogue | Same file |
| `act_prepass` | Null in both graphs | Same file |

The table of supported compositions is `SUPPORTED_COMPOSITIONS` in `groups/nax_bf16/src/dispatch.zig` (3 entries, one per `GraphId`). The graph list is `GRAPHS` in `groups/nax_bf16/src/oq4e_graphs.zig`.

## Dispatch

- Tile: `bm = 64`, `bn = 64`, `fg = 32`, `nsg = 4`, `split_k = 1`, `swz = 0`. Layout `LAYOUT_DENSE_NT`: `transpose_b = true`, `wm = 2`, `wn = 2`, no `align_*` flags.
- Grid: `(ceil(N / 64), ceil(M / 64), 1)`. Threadgroup: `(32, 4, 1)`, 128 threads (`planDispatchForCore`).
- Threadgroup memory (`smem_bytes`): 16 bytes on the direct path (no SMEM is used). On the staged path `2 * BN * tgp_stride(FG) * 2` bytes, rounded up to 16; for `MlxAffineQ4G64WeightLoader` (`tgp_stride(bk) = bk + 8`) this is 10240 bytes. The core asserts at compile time that it is at most 16384 bytes.
- Staged path: each simdgroup computes a 32 x 32 sub-tile (`SM = BM / WM`, `SN = BN / WN`). The next K step is fetched and stored into the other buffer before the current step's `matmul2d` runs.
- Chips: Metal 4.0 with `MetalPerformancePrimitives`. `encodeForCore` refuses devices without NAX (`dev.info.supportsNax()`) with `error.UnsupportedOperation`.
- Zig dispatchers in `groups/nax_bf16/src/dispatch.zig`: `encode` (calls `encodeForCore(.dense_bm64, ...)`), `encodeForCore`, `selectGraph`, `selectGraphForCore`, `planDispatch`, `planDispatchForCore`, `kernelBundle`, `compileAndValidatePipeline`, `graphContract`. `planDispatchForCore` refuses `K % k_quantum != 0` (`k_quantum` is 1 for dense BF16 and 64 for Q4-G64).
- `compileAndValidatePipeline` runs `validatePsoOccupancy`, but `psoMetrics` sets `static_tg_memory_bytes = 0`. The live check therefore never refuses on threadgroup memory; only the core's static assert enforces the 16384-byte limit.

## Callers

- turbonax production: none. No turbonax code calls `encode` or `encodeForCore`; the host tests in `groups/nax_bf16/src/dispatch.zig` call only the selection, planning and validation functions. `groups/nax_bf16/src/root.zig:84` and `:85` list both bundles in `OQ4E_BUNDLES` for AOT capture.
- qwen4 production: `src/shared/linear_dispatch.zig:286` calls `turbonax_nax_bf16.dispatch.encode` with `.mlx_q4_g64` in the `.q4_g64` arm of `encodeLinear` when `M > 16`. This runs `nax_bf16_gemm_q4_g64_bf16`.
- `nax_bf16_gemm_nt_bf16` has no production caller. qwen4 calls it at `src/routes/gpu_step.zig:670` and `:685` (`.dense_bf16_nt`, MoE stage 1 and stage 2) inside `executeOq4eSingleCmdBufStep`, and that function is called only by `tests/gpu_qwen4_model_parity_test.zig:1009`.
- qwen4 `src/routes/oq4e/plan.zig:80` to `:82` names both graphs as strings in `layerPlan`; it does not dispatch them.

## Exactness

- Math mode: `fast`. The `GraphEntry` default `math_mode = "fast"` in `groups/nax_bf16/src/oq4e_graphs.zig` is passed to the generator as `unserved_math_mode`; no served TSV row names these graphs.
- Accumulation: F32 in the `matmul2d` destination cooperative tensor (`mode::multiply_accumulate`), in ascending K steps of 32. The store converts each element with `bfloat(cT[i])`: a cooperative `dT.store` on full tiles, a per-element predicated store on edge tiles.
- Q4-G64 weights: the loader decodes nibbles with the `0x6400` half trick, computes `fma(q, ws, wb)` in F32 and rounds to BF16 before it writes the tile to threadgroup memory. The matrix units then see BF16 weights.
- The header makes no bit-exactness claim against MLX for this core.

## Tests

- In `groups/nax_bf16/src/dispatch.zig`: `nax_bf16 dispatch: zero defaults on all public descriptor and contract structs`, `nax_bf16 dispatch: selectGraph covers all 3 supported compositions`, `nax_bf16 dispatch: unsupported (CoreKind, WeightFormat, EpilogueKind) pairs fail closed`, `nax_bf16 dispatch: planDispatch grid math edge cases and dimension refusals`, `nax_bf16 dispatch: validatePsoOccupancy positive and negative boundary cases`, `nax_bf16 dispatch: op_contract validates shapes, dtypes, contiguity, and aliasing headlessly`.
- Comptime graph checks: `tree.assertValidGraph` over `GRAPHS` in `groups/nax_bf16/src/oq4e_graphs.zig`; `op_contract.assertValidDecl` over every `graphContract` in `groups/nax_bf16/src/dispatch.zig`.
- The all-shader AIR lint in `tools/turbonax_air_check.zig` compiles both generated shaders. `nax_bf16_gemm_q4_g64_bf16` has an allowlisted budget of 4 stack allocas; `nax_bf16_gemm_nt_bf16` has the default budget of 0.
- No GPU parity test in turbonax `tests/` dispatches these graphs. qwen4 runs the dense graph through `tests/gpu_qwen4_model_parity_test.zig:1009`.

## Limits

- `k_fold` must be null; `WM * WN == NSG`; `BM % WM == 0` and `BN % WN == 0`.
- The staged path requires `TRANSPOSE_B`. If `K % k_quantum != 0` the kernel returns without writing; the host refuses this case first.
- Only two `(CoreKind, WeightFormat)` pairs have a graph for this core: `(.dense_bm64, .dense_bf16_nt)` and `(.dense_bm64, .mlx_q4_g64)`. The other `WeightFormat` values (`dense_bf16_nn`, `mlx_q8_g64`, `mlx_q2_g64`, `fp8_e4m3`, `fp8_block128`, `gguf_q4_0`, `gguf_q8_0`, `mxfp4`) and every `EpilogueKind` except `.none` fail with `error.UnsupportedComposition`.
- Q4-G64 requires `K % 64 == 0`.
- Metal 4.0 with NAX only.
