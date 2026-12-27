# nax_bf16_narrow_core

`NaxBf16NarrowDecodeCore` is the small-M Metal 4.0 NAX GEMM core of `quickgroup-nax-bf16`. It computes `y_out [M, N] = x_in [M, K] @ W^T` with a BM = 16 tile and `WM = 1`, so all four simdgroups stay active down to `M = 1`. With `SPLIT_K = 2` it splits K inside the threadgroup: two simdgroup pairs read alternate K steps and one pair adds the other pair's partial sums from threadgroup memory before the store. It uses the slot hooks of `nax_bf16_matmul_core.qkh.hpp`.

## Graph

The only graph is `nax_bf16_narrow_nt_bf16`, built by `makeNaxBf16NarrowGraph` in `groups/nax_bf16/src/oq4e_graphs.zig`:

```mermaid
flowchart LR
  subgraph G["graph nax_bf16_narrow_nt_bf16"]
    act["act slot<br/>NaxBf16ActLoader"]
    w["weight slot<br/>Bf16DenseWeightLoader"]
    core["MatmulCore kind<br/>NaxBf16NarrowDecodeCore<br/>(k_fold = null, split_k = 2)"]
    st["store slot<br/>NaxBf16StoreBf16"]
    act --> core
    w --> core
    core --> st
  end
  x["x_in bf16 [M, K]"] --> act
  wi["w_in bf16 [N, K]"] --> w
  st --> y["y_out bf16 [M, N]"]
```

No other graph uses this core. The hooks are defined in `groups/nax_bf16/kernels/nax_bf16_matmul_core.qkh.hpp`.

## Inputs and outputs

| Buffer | Type | Shape | Notes |
|---|---|---|---|
| `x_in` | bfloat16 | `[M, K]` | Row-contiguous. |
| `w_in` | bfloat16 | `[N, K]` | NT layout (`transpose_b = true` in `LAYOUT_NARROW_NT`). |
| `y_out` | bfloat16 | `[M, N]` | Declared `buffer_rw` in the store node. |

`Params` is `NaxBf16GemmParams` with `m_dim`, `n_dim`, `k_dim` (u32), the same struct as `NaxBf16MatmulCore`.

## Parts that can be swapped

| Slot | What a part must provide | Owner of the list |
|---|---|---|
| `act` | `make_tensor(b, m0, k0, m_len, k_len, K)` | `NAX_BF16_MATMUL_SLOT_CONTRACTS` in `groups/nax_bf16/src/oq4e_graphs.zig` |
| `weight` | Direct path: `is_direct_tensor` and `make_tensor<TRANSPOSE_B>(...)`. Staged path: `uses_tgp_staging`, `k_quantum`, `tgp_stride`, `init`, `fetch`, `store_tgp` | Same file |
| `k_fold` | Must be null (`QS_STATIC_ASSERT`) | Same file |
| `store` | `store_coop_tile<SM, SN, ALIGN_M, ALIGN_N>(...)`; a `QsChain` is unwrapped to its epilogue | Same file |

The composition table is `SUPPORTED_COMPOSITIONS` in `groups/nax_bf16/src/dispatch.zig`; the narrow core has one entry, `(.narrow_bm16, .dense_bf16_nt, .none)`.

## Dispatch

- Tile (`NAX_BF16_NARROW_TILE_CONFIG`): `bm = 16`, `bn = 64`, `fg = 32`, `nsg = 4`, `split_k = 2`. Layout `LAYOUT_NARROW_NT`: `wm = 1`, `wn = 2`. Each simdgroup owns `16 x 32` outputs (`SN = BN / WN`). Simdgroup `sg` reads K slice `sg_k = sg / WN`: steps start at `k0 = sg_k * 32` and advance by 64.
- Grid: `(ceil(N / 64), ceil(M / 16), 1)`. Threadgroup: `(32, 4, 1)`, 128 threads (`planDispatchForCore`). The split runs inside the threadgroup, so grid z stays 1.
- Threadgroup memory (`smem_bytes`): on the direct path `(SPLIT_K - 1) * BM * BN * 4` bytes rounded up to 16, which is 4096 bytes for this graph. On the staged path the larger of the weight double buffer and the reduction buffer. A static assert keeps it at most 16384 bytes.
- Chips: Metal 4.0 with `MetalPerformancePrimitives`; `encodeForCore` requires NAX.
- Zig dispatchers in `groups/nax_bf16/src/dispatch.zig`: `encodeForCore(.narrow_bm16, ...)`, `selectGraphForCore`, `planDispatchForCore`, `kernelBundle(.narrow_nt_bf16)`, `compileAndValidatePipeline`, `graphContract(.narrow_nt_bf16)`. The plain `encode`, `selectGraph` and `planDispatch` always use `.dense_bm64` and never reach this core.

## Callers

No caller outside tests in turbonax main 7ce97898 or qwen4 e7d3741f.

- turbonax: nothing calls `encodeForCore(.narrow_bm16, ...)`. The host tests in `groups/nax_bf16/src/dispatch.zig` call `selectGraphForCore` and `planDispatchForCore` with `.narrow_bm16`; they do not encode. `groups/nax_bf16/src/root.zig:86` lists the bundle in `OQ4E_BUNDLES` for AOT capture.
- qwen4: `src/routes/oq4e/plan.zig:80` names `"nax_bf16_narrow_nt_bf16"` as a string in `layerPlan`; nothing dispatches it.

## Exactness

- Math mode: `fast` (the `GraphEntry` default in `groups/nax_bf16/src/oq4e_graphs.zig`; no served TSV row).
- Each simdgroup accumulates its K steps in F32 in a `matmul2d` cooperative tensor (`mode::multiply_accumulate`). With `SPLIT_K = 2`, slice 1 writes its partials to threadgroup memory, and after a barrier slice 0 computes `cT[i] + red[...]` and stores. The order is fixed, so the result is deterministic.
- The two-partial sum rounds differently from a single ascending K loop, so results are not expected to match `NaxBf16MatmulCore` bit for bit. The header makes no bit-exactness claim against MLX.
- The store converts each F32 value with `bfloat(cT[i])`.

## Tests

- The host tests in `groups/nax_bf16/src/dispatch.zig` cover the narrow entry: `nax_bf16 dispatch: selectGraph covers all 3 supported compositions`, `nax_bf16 dispatch: unsupported (CoreKind, WeightFormat, EpilogueKind) pairs fail closed`, and `nax_bf16 dispatch: planDispatch grid math edge cases and dimension refusals` (M = 33, N = 129, K = 128 gives grid `(3, 3, 1)`).
- The all-shader AIR lint in `tools/turbonax_air_check.zig` compiles the shader with the default budget of 0 stack allocas.
- No GPU test in turbonax `tests/` or in qwen4 dispatches this graph.

## Limits

- `WM == 1`; `SPLIT_K` is 1 or 2; `WM * WN * SPLIT_K == NSG`; `BN % WN == 0`; `k_fold` must be null.
- Only dense BF16 NT weights have a graph (`.narrow_bm16` with any other `WeightFormat` or epilogue fails with `error.UnsupportedComposition`).
- The staged weight path compiles but no graph uses it. It requires `TRANSPOSE_B` and returns without writing if `K % k_quantum != 0`. Its step count is `K / BK` rounded down, so a K that is a multiple of `k_quantum` but not of 32 would skip the last partial step. The staged loaders (`MlxAffineQ2G64WeightLoader`, `MlxAffineQ4G64WeightLoader`, `MlxAffineQ8G64WeightLoader`, all built on `MlxAffineG64LoaderImpl`) have `k_quantum = 64`, so this case cannot occur today.
- Metal 4.0 with NAX only.
