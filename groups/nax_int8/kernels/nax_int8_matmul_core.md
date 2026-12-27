# nax_int8_matmul_core

This file holds two KGDAG matmul cores in namespace `qs_cores`. `NaxMatmulCore` multiplies INT8 activations by INT8 (or decoded 4-bit) weights on the Metal 4.0 matrix units (`matmul2d`), folds per-256-block FP32 scales into an FP32 accumulator, and hands the tile to a store hook. It picks one of three bodies at compile time through `NaxMatmulDispatch<PairedN, NarrowM16>`: the single-weight body (`<false, false>`), the paired gate/up body (`<true, false>`), and the narrow 16-row body (`<false, true>`, chosen when `BM == 16`). `NaxW8a16Core` is a BF16-activation x INT8-weight core in the same file. Only the single-weight and narrow bodies of `NaxMatmulCore` have graphs; see Limits.

## Graph

All three graphs come from `makeDenseGraph` in `groups/nax_int8/src/generic_graphs.zig` and are added to `GRAPHS` in `groups/nax_int8/src/graphs.zig`. Example, `nax_int8_gemm_i8_b256f_bf16`:

```mermaid
flowchart LR
  subgraph G["graph nax_int8_gemm_i8_b256f_bf16"]
    xin["x_in<br/>INT8 [M, K]"]
    act["act slot<br/>Int8DenseActLoader"]
    wq["w_q<br/>INT8 [N, K]"]
    w["weight slot<br/>Int8TileWeightLoader"]
    sc["x_s FP32 [K/256, M]<br/>w_s FP32 [K/256, N]"]
    kf["k_fold slot<br/>B256fScaleFold"]
    core["NaxMatmulCore<br/>NaxMatmulDispatch&lt;false, false&gt;<br/>BM=64, BN=64, FG=256, NSG=4, SG_B=8, SWZ=2"]
    st["store slot<br/>NaxStoreBf16"]
    yout["y_out<br/>BF16 [M, N]"]
    xin --> act --> core
    wq --> w --> core
    sc --> kf --> core
    core --> st --> yout
  end
```

`nax_int8_gemm_hint4l_g16_bf16` uses `Hint4lG16TgpWeightLoader` (inputs `w_packed`, `mscales`) in `weight`, the tile `TILE_TGP_64x64_FG256` (`SG_B = 4`), and the threadgroup-staged branch of the same body. `nax_int8_narrow_m16_bn64_bf16` uses `Int8TileWeightLoader` and the tile `TILE_NARROW_16x64` (`BM = 16, BN = 64, SWZ = 0`), so it runs `NaxMatmulDispatch<false, true>`. All three use `Int8DenseActLoader`, `B256fScaleFold` and `NaxStoreBf16`. The loaders and the fold live in `nax_int8_k_fold_hooks.qkh.hpp` and `nax_int8_hint_loaders.qkh.hpp`; the store lives in `nax_int8_epilogues.qkh.hpp`.

## Inputs and outputs

| Buffer | Type | Shape | Notes |
|---|---|---|---|
| `x_in` | INT8 | `[M, K]` | Row-contiguous. Read through `Int8DenseActLoader` (`make_tensor`, `stage_tgp` or `data_ptr`). |
| `x_s` | FP32 | `[K/256, M]` | Block-major activation scales, read by `B256fScaleFold`. |
| `w_q` | INT8 | `[N, K]` | INT8 graphs only. Row-contiguous. |
| `w_packed` | U8 | `[N, K/2]` | HINT4L graph only. Two 4-bit codes per byte, low nibble first. |
| `mscales` | U64 | `[N, K/256]` | HINT4L graph only. Sixteen 4-bit table selectors per 256-block. |
| `w_s` | FP32 | `[K/256, N]` | Block-major weight scales, read by `B256fScaleFold`. |
| `y_out` | BF16 | `[M, N]` | Row-contiguous, written by `NaxStoreBf16`. |

Params: `NaxInt8GemmParams { m_dim, n_dim, k_dim }` (`params.HostParamsType` of `graph_nax_int8_gemm_i8_b256f_bf16` in `generic_graphs.zig`). For `nax_int8_narrow_m16_bn64_bf16` the test `gpu-generic-dense-n-tail` records the slots as `x_in = 0`, `w_q = 1`, `x_s = 2`, `w_s = 3`, `y_out = 4`, params `5`. The dispatcher binds every slot by name through `bufSlot` and `optBufSlot`.

## Parts that can be swapped

| Slot | What it must provide | Owner of the list |
|---|---|---|
| `act` | `is_direct_tensor == true`, `uses_tgp_staging == false`; `make_tensor`, plus `stage_tgp` for staged weights and `data_ptr` for the narrow body | `node_*` declarations in `groups/nax_int8/src/generic_graphs.zig` |
| `weight` | `k_quantum == FG`; either `is_direct_tensor` with `make_tensor` (and `make_fixed_tensor` for the narrow body), or `uses_tgp_staging` with `tgp_bk` and `stage_tgp`; `has_inline_w_scales` | Same file |
| `k_fold` | `uses_smem`, `uses_w_scales`; `stage_scales` (or `stage_scales_inline`), `fold_elem`, `load_scale_prod` | Same file |
| `store` | `store_tile<BM, BN, CAP>(...)` for the single-weight body, `store_tile<CAP>(...)` for the narrow body | Same file |

The core unwraps a `QsChain` store to its epilogue type (`qs_unwrap_store`). `NAX_INT8_SLOT_CONTRACTS` checks each slot at compile time, and `tree.assertValidGraph` runs on every entry of `generic_graphs.GRAPHS`. The tile configs are `TILE_DIRECT_64x64`, `TILE_TGP_64x64_FG256` and `TILE_NARROW_16x64` in `generic_graphs.zig`.

## Dispatch

- Single-weight body, `SWZ = 2` (both dense graphs): grid `(ceil(M / 64) * ceil(N / 64), 1, 1)`, threadgroup `(128, 1, 1)`. The kernel maps the flat threadgroup id to a tile through a swizzle of `1 << SWZ` rows and columns.
- Narrow body: grid `(ceil(M / 16) * ceil(N / 64), 1, 1)`, threadgroup `(128, 1, 1)`. Each of the 4 simdgroups runs `matmul2d` on one 16 x 64 tile with `execution_simdgroup` over its share of the K-blocks.
- Threadgroup memory, from `smem_bytes<Binding>()`: 4096 bytes for `nax_int8_gemm_i8_b256f_bf16` (`SG_B * (BM + BN) * 4` scale staging); 14336 bytes for `nax_int8_gemm_hint4l_g16_bf16` (2048 bytes of scales plus `2 * (BM + BN) * (tgp_bk + 16)` = 12288 bytes of double-buffered INT8 tiles); 12288 bytes for `nax_int8_narrow_m16_bn64_bf16` (`(NSG - 1) * 16 * BN * 4` for the cross-simdgroup sum). The staged body asserts at most 16384 bytes.
- Zig dispatcher: `encodeDense` in `groups/nax_int8/src/generic_dispatch.zig` (via `encodeMatmulCommon`). It selects the graph from `CoreKind` (`dense_bm64`, `narrow_m16_bn64`) and the weight format. `ownedEntry` and `assertGraphOwnsBundle` prove at compile time that the bundle comes from the `graphs.GRAPHS` entry. `validateDenseDims` checks dtypes, element counts and `K % 256 == 0`. `compileAndValidate` refuses a device that is not Metal with NAX, and `validatePsoOccupancy` checks SIMD width 32, at least `NSG * 32` threads and at most 16384 bytes of static threadgroup memory. The memory check cannot fail today, because `psoMetrics` in `generic_dispatch.zig` sets `static_tg_memory_bytes = 0`; the `QS_STATIC_ASSERT` in the staged body enforces the limit.
- Chips: Metal 4.0 with matrix units (`MetalPerformancePrimitives`, `matmul2d`).

## Callers

Dispatcher: `encodeDense` (`groups/nax_int8/src/generic_dispatch.zig:622`).

- turbonax production: none in `groups/`, `src/` or `plugins/` (no `plugins/` folder exists).
- turbonax tests: `tests/gpu_generic_gemv_parity.zig:394` (`.dense_bm64`, N = 80), `:453` (`.narrow_m16_bn64`, refusal at N = 80), `:483` (`.narrow_m16_bn64`, N = 128).
- qwen4 production:
  - `src/shared/linear_dispatch.zig:431` in `encodeLinear`. This is the fallback after `encodeDenseNarrow` and `encodeDenseFold` refuse the shape. The core comes from `denseCoreFor` (`src/shared/linear_dispatch.zig:73`): `narrow_m16_bn64` when `M <= 16` and `N % 64 == 0`, else `dense_bm64`.
  - `src/routes/forward_dataflow.zig:6683` in `encodeForwardStepIntoEncoder`, `.dense_bm64` for the HINT8 `g.out_proj` weights when `encodeDenseFold` does not take the shape.
  - `src/routes/forward_dataflow.zig:6879` in the same function, core from `linear_dispatch.denseCoreFor`.
- qwen4 tests: `tests/gpu_qwen4_model_parity_test.zig:3646`.

Every caller passes `.i8_b256f` weights. No caller in either repository dispatches `nax_int8_gemm_hint4l_g16_bf16`.

## Exactness

- Math mode: `fast`. `GraphEntry.math_mode` in `generic_graphs.zig` defaults to `"fast"`, `graphs.zig` passes it as `unserved_math_mode`, and `resolveGraphMathMode` in `tools/turbonax_fusion_gen.zig` returns `.fast` and adds `#define QS_FAST_MATH 1`.
- Each 256-block gives an exact INT32 product from `matmul2d` (INT8 x INT8 -> INT32). The staged HINT4L path runs eight `BK = 32` steps per block (`multiply`, then `multiply_accumulate`) into the same INT32 tile.
- Fold, single-weight body: `acc = fma(float(c), sx[r] * sw[n], acc)` per block in ascending block order. The scale product is rounded to FP32 before the FMA.
- Fold, narrow body: the same per-block FMA (`load_scale_prod` returns `xsv * wsv`), but each simdgroup covers its own contiguous range of `ceil(nb / 4)` blocks. Simdgroup 0 then adds the partials of simdgroups 1, 2 and 3 in that order. The two bodies give the same bits only when `K = 256`; qwen4 states this in `denseCoreFor` and in the `qwen4#174` test.
- The store rounds to BF16 with `bfloat(acc)`. If a cooperative tensor holds more elements than `CAP` (`qs_mpp_held_mask` sets `over`), `NaxStoreBf16` writes qNaN (`0x7fc00000`) to the whole tile instead of partial results.
- `gpu-generic-dense-n-tail` compares both INT8 graphs bit for bit with a CPU reference that uses the same per-block `@mulAdd` and RNE rounding (`computeCpuDenseRef`), at `M = 4`, `K = 256`.

## Tests

- `gpu-generic-dense-n-tail: narrow_m16_bn64 refuses N%64!=0 while dense_bm64 writes partial tail (#145)` in `tests/gpu_generic_gemv_parity.zig` (build step `gpu-generic-gemv-parity`). It checks the dense partial tail at N = 80, the refusal of the narrow graph at N = 80, the raw narrow kernel skipping the tail, and the narrow graph at N = 128, with guard sentinels.
- `turbonax-nax-int8 generic_dispatch: narrow_m16_bn64 refuses N % 64 != 0 with message naming N and 64 (#145)`, `turbonax-nax-int8 generic_dispatch: every fusion_gen symbol comes from its single-owner graphs.GRAPHS entry` and `turbonax-nax-int8 dispatch: validatePsoOccupancy positive and negative cases` in `groups/nax_int8/src/generic_dispatch.zig`.
- The all-shader AIR lint in `tools/turbonax_air_check.zig` compiles all three shaders. `STACK_ALLOCA_BUDGETS` allows 2 stack allocas for `nax_int8_gemm_i8_b256f_bf16` and `nax_int8_gemm_hint4l_g16_bf16` and 1 for `nax_int8_narrow_m16_bn64_bf16`.
- qwen4: `qwen4#174: a HINT8 linear with a partial column tile writes every column, M=13 and 16` in `tests/gpu_qwen4_model_parity_test.zig` and `linear_dispatch: denseCoreFor takes the narrow core only for few rows and whole column tiles` in `src/shared/linear_dispatch.zig`.
- No GPU test runs `nax_int8_gemm_hint4l_g16_bf16`.

## Limits

- `K % 256 == 0`; `M`, `N`, `K` at least 1.
- `narrow_m16_bn64` needs `N % 64 == 0`: the narrow body returns when `n0 + BN > N`, so `encodeMatmulCommon` sets `n_multiple = 64` and `validateDenseDims` refuses other `N` with a message.
- `encodeDense` accepts `.i8_b256f` for both cores and `.hint4l_g16` only for `dense_bm64`. It refuses `.narrow_m16_bn32`, every other weight format and every epilogue other than `.none` with `error.UnsupportedComposition`.
- `y_out` must be BF16. The op contract checks row-contiguity and exact extents; it does not check byte-offset alignment. `Int8DenseActLoader::stage_tgp` (HINT4L graph) reads `x_in` with `uint4` loads, the narrow body reads `x_in` with 4-byte `uint` loads, `w_q` is read through `metal::tensor`, and `w_packed` with `uint2` loads.
- No graph uses `NaxMatmulDispatch<true, false>` (paired gate/up), `MODE2_PIPE`, `SPLIT_K > 1`, `COMPTIME_N` or `COMPTIME_K`, and no graph names `NaxW8a16Core`.
- Metal 4.0 with NAX only. CUDA, HIP and RDNA 4 have no implementation.
