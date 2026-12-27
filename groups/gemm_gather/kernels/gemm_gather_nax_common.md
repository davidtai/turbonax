# gemm_gather_nax_common

`gemm_gather_nax_common.qkh.hpp` is a shared helper header, not a kernel launch. It holds the NAX matrix-unit primitives that three cores of `groups/gemm_gather/` use (`MlxGemmNtCore`, `GatherQmmSegDbCore`, `GatherQmmStagedCore`). The header adapts them from MLX `steel/gemm/nax.h`, `fp_quantized_nax.h`, `fp8.h` and `fp4.h`. It defines four structs in namespace `qs_hooks`:

- `GemmGatherFp4` decodes FP4 values (`e2m1`) and FP4 group scales (`e4m3` for NVFP4, `e8m0` for MXFP4) with bit operations.
- `GemmGatherBaseNaxFrag` gives the lane layout of one 16 x 16 fragment and one `16 x 32 x 16` `matmul2d` multiply-accumulate.
- `GemmGatherNaxTile<T, R, C>` is a register tile of `R x C` fragments with clear, load and store methods.
- `GemmGatherNaxOps` multiplies whole tiles (`tile_matmad`, NT layout only).

All code is inside `#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400`.

## Graphs that include it

Two kernel headers include this file: `mlx_gemm_nt_core.qkh.hpp` and `gather_qmm_nax_core.qkh.hpp`. Through them it is part of these graphs in `groups/gemm_gather/src/graphs.zig`:

- The 26 `MlxGemmNtCore` graphs from `makeMlxGemmGraph`, for example `gemm_gather_mlx_nt_bf16_bf16_mma_bf16_single`.
- The 60 `GatherQmmSegDbCore` graphs from `segDbGraph` (`gemm_gather_qmm_<fmt>_<plan>_{plain,paired}`).
- The 64 `GatherQmmStagedCore` graphs from `stagedGraph` (`gemm_gather_staged_<fmt>_<tile>_{plain,paired}`).

`gemm_gather_qmm_tile_scan` (`GatherQmmTileScanCore`) is built from the same header file as the seg/db and staged cores, but its core uses none of these primitives.

```mermaid
flowchart LR
  subgraph G1["graph gemm_gather_mlx_nt_bf16_bf16_mma_bf16_single"]
    a["a, b"] --> l1["in slot<br/>MlxGemmBf16Bf16MmaBf16SingleLoader"]
    l1 --> c1["MlxGemmNtCore"]
    c1 --> s1["store slot<br/>MlxGemmNtF32Store"] --> y1["y f32"]
    h1["GemmGatherNaxTile load_dev / load_dev_safe<br/>GemmGatherNaxOps::tile_matmad<br/>store_dev / store_dev_safe"] -.-> c1
  end
  subgraph G2["graph gemm_gather_qmm_mxfp4_db64_plain"]
    x["x, w, scales, tiles, tile_count, rmap"] --> l2["in slot<br/>GatherQmmMxfp4Db64Loader"]
    l2 --> c2["GatherQmmSegDbCore"]
    c2 --> s2["store slot<br/>GatherQmmPlainStore"] --> y2["y bf16"]
    h2["GemmGatherFp4::scale_of / e2m1_value<br/>(via GatherQmmFp4Q)<br/>GemmGatherBaseNaxFrag::mma<br/>GemmGatherNaxTile load_tgp / load_dev / load_dev_safe<br/>store_dev / store_dev_safe / store_dev_vec4<br/>GemmGatherNaxOps::tile_matmad"] -.-> c2
  end
```

The dotted edges show where the core calls the helpers. The helpers have no slot of their own; the graph does not name them.

## Inputs and outputs

The header binds no buffers and declares no params struct. Its interface is the following set of functions.

| Function | Arguments | Result | Notes |
|---|---|---|---|
| `GemmGatherFp4::e4m3_to_float(b)` | `uint` byte | `float` | Builds a half from the 7 low bits and the sign bit, then multiplies by `256.0f`. |
| `GemmGatherFp4::e8m0_to_float(b)` | `uint` byte | `float` | `b << 23` as float bits; `0` gives `0x00400000`, `0xFF` gives `0x7FC00000` (NaN). |
| `GemmGatherFp4::scale_of<GS>(b)` | `uint` byte | `float` | `GS == 16`: `e4m3_to_float`; any other `GS`: `e8m0_to_float`. |
| `GemmGatherFp4::e2m1_value(c)` | `uint` 4-bit code | `float` | `(c & 0x7) << 9` as half bits times `16384.0f`; bit 3 sets the sign. |
| `GemmGatherBaseNaxFrag::get_coord()` | none | `short2(x, y)` | `qid = lane >> 2`; `x = ((qid & 2) \| (lane & 1)) * 4`; `y = (qid & 4) \| ((lane >> 1) & 3)`. |
| `GemmGatherBaseNaxFrag::mma(Cn0, Cn1, A, ta, Bn0, Bn1, tb)` | `vec<CType, 8>` x2 in/out, `vec<AType, 8>`, `vec<BType, 8>` x2 | updates `Cn0`, `Cn1` | One `matmul2d_descriptor(16, 32, 16, ta, tb, true, multiply_accumulate)` on `execution_simdgroup`. |
| `GemmGatherNaxTile<T, R, C>::clear()` | none | | Sets all `R * C` fragments to 0. |
| `load_tgp<U, LD, STRIDE>(p)` | `threadgroup U*` | | Compile-time `LD`; uses `vec<U, 4>` loads when `STRIDE == 1` and `T == U`. |
| `load_dev(p, ld)` | `device U*`, `int` | | Scalar loads, `static_cast<T>`. |
| `load_dev_safe(p, ld, dims)` | `device U*`, `int`, `short2` | | `dims.x` columns, `dims.y` rows; elements outside are 0. |
| `store_dev(p, ld)`, `store_dev_vec4(p, ld)` | `device U*`, `int` | | Scalar or `vec<U, 4>` stores, `static_cast<U>`. |
| `store_dev_safe(p, ld, dims)`, `store_dev_safe_vec4(p, ld, dims)` | `device U*`, `int`, `short2` | | Skip elements outside `dims`; the vec4 form uses a vector store only when the lane's 4 columns are all inside. |
| `GemmGatherNaxOps::tile_matmad(d, a, ta, b, tb)` | tiles `C`, `A`, `B` | updates `d` | Requires `!ta && tb` and an even `C::kTileCols` (`static_assert`). |

Fragment layout: a fragment is 16 x 16 values over 32 lanes, 8 values a lane. A lane holds row `y`, columns `x .. x + 3` in elements 0 to 3, and row `y + 8`, the same columns, in elements 4 to 7. Fragment `(RR, CC)` of a tile is `data[RR * C + CC]` and covers rows `RR * 16 ..` and columns `CC * 16 ..`.

## Parts that can be swapped

None. The header has no slots. A core picks the tile shape (`R`, `C`), the element type `T` and the source type `U` through template arguments:

| Core | Tiles it builds | Owner |
|---|---|---|
| `MlxGemmNtCore` | `GemmGatherNaxTile<float, TM, TN>` (accumulator), `GemmGatherNaxTile<T, TM, TK>` and `<T, TN, TK>` (operands; `T` is the MMA type) | `mlx_gemm_nt_core.qkh.hpp` |
| `GatherQmmSegDbCore` | `GemmGatherNaxTile<float, 2, 2>` (accumulator), `<bfloat, 2, 2>` and `<bfloat, 1, 2>` (operands) | `gather_qmm_nax_core.qkh.hpp` |
| `GatherQmmStagedCore` | `GemmGatherNaxTile<float, TM, TN>` (accumulator); operands go straight into `GemmGatherBaseNaxFrag::mma` | `gather_qmm_nax_core.qkh.hpp` |

The FP4 decode reaches the cores through `GatherQmmFp4Q<GS>` in `gather_qmm_nax_core.qkh.hpp`. That struct calls `GemmGatherFp4::scale_of<GS>` and `GemmGatherFp4::e2m1_value`. `GatherQmmTileLoader` selects it when `IS_FP4` is true. The `Mxfp4` loaders pass `GS = 32` and the `Nvfp4` loaders pass `GS = 16`.

## Used by

The helpers inline into the calling core. Grid, threadgroup and SMEM come from the calling graph and dispatcher:

| Core | Zig dispatcher | Threadgroup |
|---|---|---|
| `MlxGemmNtCore` | `encodeMlxGemmNt` in `groups/gemm_gather/src/mlx_gemm.zig` | `TG_THREADS` = 256; SMEM 0 (`makeMlxGemmGraph`) |
| `GatherQmmSegDbCore` | `encodeGatherQmm`, `encodeGatherQmmPaired` in `groups/gemm_gather/src/gather_qmm.zig` | `Plan.tgThreads()` = `bm * 2`; SMEM `segDbSmemBytes` |
| `GatherQmmStagedCore` | `encodeGatherQmmStaged`, `encodeGatherQmmStagedPaired` in the same file | `StagedTile.tgThreads()` = `wm * wn * 32`; SMEM `stagedSmemBytes` |

`groups/gemm_gather/src/root.zig` re-exports all five dispatchers. The seg/db and staged dispatchers read tile descriptors that `encodeTileScan` writes first.

## Callers

No caller outside tests in turbonax main 7ce97898 or qwen4 e7d3741f. qwen4 has no reference to `encodeMlxGemmNt`, `encodeGatherQmm*`, `encodeTileScan` or the `turbonax_gemm_gather` module.

Test callers, all in `tests/gpu_pkg_c_gemm_gather_gate.zig`:

- `encodeMlxGemmNt`: lines 533, 2703, 2798, 3829.
- `encodeGatherQmm`: lines 1207, 1266, 2271, 4162.
- `encodeGatherQmmPaired`: lines 1287, 3002, 3154, 3176, 4260.
- `encodeGatherQmmStaged`: lines 1603, 1966, 2075, 2327, 3534, 4577.
- `encodeGatherQmmStagedPaired`: lines 1689, 1819, 1891, 2179, 3322, 4380.

## Exactness

- Math mode: `mlx_safe`. The group's `GraphEntry` sets `unserved_math_mode = "mlx_safe"` (`groups/gemm_gather/src/graphs.zig`), and `resolveGraphMathMode` in `tools/turbonax_fusion_gen.zig` takes it.
- `e4m3_to_float`: code `0x7F` or `0xFF` sets all half exponent bits with a nonzero mantissa, so it decodes to NaN. Exponent field 0 decodes as a half subnormal, then scales by 256.
- `e8m0_to_float`: code `0` decodes to the float subnormal `2^-127` (`0x00400000`), not to 0. Code `0xFF` decodes to a quiet NaN.
- `e2m1_value`: codes 0 to 7 give `0, 0.5, 1, 1.5, 2, 3, 4, 6`. Code 8 gives `-0.0`.
- The FP4 dequant in `GatherQmmFp4Q::dq` multiplies the scale by the `e2m1` value in FP32 and rounds once to BF16.
- `mma` runs `matmul2d` with FP32 accumulators in the callers (`CType = float`). Per output fragment pair, `tile_matmad` adds the K fragments in ascending order (`MatmadRec`: rows, then column pairs, then K).
- The loads convert with `static_cast<T>` (for example FP32 to BF16 in `MlxGemmNtCore` when the MMA type is BF16). The stores convert with `static_cast<U>`.
- The tests below check the three calling cores for 0-ULP agreement with v1 (`mlx_gemm_{loop,nt}.metal` and `gather_qmm_nax*.metal`).

## Tests

This header has no test of its own. It is tested through its calling cores, in `tests/gpu_pkg_c_gemm_gather_gate.zig` (build steps `gpu-pkg-c-parity`, `gpu-pkg-c-gate`, `gpu-pkg-c-staged-mxfp4-gate`):

- `gpu-pkg-c-parity: 2/5 mlx_gemm NT 0-ULP vs v1 + f64 oracle across DeepSeek-V4.1 router, wo_a, mixed & unaligned`.
- `gpu-pkg-c-parity: 4/5 gather_qmm TileScan + SegDb (all formats/plans/epilogues) + Staged (all 16 tiles + scatter) 0-ULP vs v1`.
- `gpu-pkg-c-parity: 5/5 compiled GPU mutants killed across all 4 Package C sub-families (dual-sentinel positive controls)`.
- `gpu-pkg-c-gate: standard per-row speed gate vs verbatim v1 across all 4 Package C sub-families`.
- `gpu-pkg-c-staged-mxfp4-gate: DeepSeek served MXFP4 stagedPlan (k64) and wide_down (k32) vs verbatim v1`.
- `gemm_gather/graphs: all 158 graphs validate comptime ABI layout` in `groups/gemm_gather/src/graphs.zig`.
- The AIR lint in `tools/turbonax_air_check.zig` applies its default stack `alloca` budget of 0 to the generated shaders. No `gemm_gather` shader is on its alloca allowlist.

## Limits

- Metal 4.0 only. On other targets the header defines nothing.
- `tile_matmad` supports only the NT case (`ta == false`, `tb == true`) and needs an even number of accumulator column fragments.
- `mma` always computes a `16 x 32 x 16` step, so the accumulator column count is a multiple of 32.
- Offsets inside a tile use `int` math (`r0 * ld`, `xy.y * ld`). The callers move the base pointer with `size_t` math first.
- The vector paths (`load_tgp` with `STRIDE == 1`, `store_dev_vec4`, `store_dev_safe_vec4`) cast to `vec<U, 4>` pointers. The pointer and `ld` (or `LD`) must keep 4-element alignment.
- `frag_at(r, c)` takes run-time indices. No code in turbonax calls it.
