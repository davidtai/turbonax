# `DenseInt8NarrowExtCore` & `DenseInt8NarrowFusedCore` (`groups/dense_int8/kernels/dense_int8_narrow_ext_core.qkh.hpp`)

Extended Apple Metal 4.0 narrow INT8 NAX GEMM cores covering all 14 live-caller narrow graphs:

- **`DenseInt8NarrowExtCore` (12 graphs: 9 single-input + 3 Multi3, `bf16` output, `NSG in {2, 4}`):**
  - `BM == 16` B256F & RF: shares `run_mma_32_dev<BN>`, fully unrolls cross-SG reduction and `apply_rf_scales<CAP>`.
  - `BM in {32, 64}` B256F: calls `DenseInt8FoldCore::run_fold_tile` directly via `DirectNarrowScaleSrc` (zero SMEM, zero duplicate MMA/fold loop).
  - `BM in {32, 64}` RF: calls `DenseInt8RfGemmCore::run_whole_k` directly via `NarrowRfXsLoader` with `kCheckOver = true` (zero duplicate scale+cast epilogue).
  - Mode selection (`is_block`, `ws_bm`) uses Metal function constants `107` and `109`; zero-caller `xs_blk_major` is dropped.
- **`DenseInt8NarrowFusedCore` (2 graphs: `MAX_M = 8` [12,288 B SMEM] & `MAX_M = 16` [17,664 B SMEM], `16x64_sg4`, `bf16 -> bf16`):**
  - Scalar-SSA `qs_di8_rot_quant_b256_u2` using `tnx_sign_mask8` (0 stack arrays) + `run_mma_32_tg` + cross-SG reduction + `DenseNarrowFusedBf16Store`.
- Standalone header: none of the 33 served `dense_int8` or 30 F4-A shaders include it.
