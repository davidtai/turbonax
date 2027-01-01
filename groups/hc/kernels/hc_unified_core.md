# hc_unified_core

`HcL1UnifiedCore` and `HcL2UnifiedCore` are the unified Metal 4.0 Hyper-Connection (HC) decode/verify cores (`HC = 4, HIDDEN = 2048, K = 8192, N_DOWN = 256`, `M = 1..16` via `<= 8`-row chunks). They serve both HINT8 (`b256f` + `HcUnifiedFwht256`) and oQ4e (`Q8-G64` affine) packs across optional previous-output residual write (`NoWrite` / `Write`) and optional hyper-connection branch inject (`NoInj` / `WithInj`), preserving 0-ULP row invariance (`M = 2..8 == M = 1`).

## Graphs

Fourteen graphs in `groups/hc/src/unified_graphs.zig` (re-exported in `groups/hc/src/graphs.zig` `GRAPHS`):

- **8x L1 (`HcL1UnifiedCore`, SMEM `4160 B`):** `hc_unified_l1_{hint8,q8g64}{,_write}_{noinj,inj}`
  - `.in`: `HcHint8L1{NoWrite,Write}{NoInj,WithInj}Decoder` or `HcAffineQ8G64L1{NoWrite,Write}{NoInj,WithInj}Decoder`
  - `.store`: `HcUnifiedHintL1{NoWrite,Write}{NoInj,WithInj}Store` or `HcUnifiedAffineL1{NoWrite,Write}Store`
- **4x L2 (`HcL2UnifiedCore`, `M = 1..8`):** `hc_unified_l2_hint8_{noinj,inj}` (SMEM `4096 B`, TG `256`, `128` TGs), `hc_unified_l2_q8g64_{noinj,inj}` (SMEM `4736 B`, `M = 1, 2, 4, 5, 7, 8`)
  - `.in`: `HcHint8L2{NoInj,WithInj}Decoder` or `HcAffineQ8G64L2{NoInj,WithInj}Decoder`
  - `.store`: `HcUnifiedL2{NoInj,WithInj}IdStore`
- **8x L2 native 9..16 (not served, see #384; `HcL2Unified16Core` = `HcL2UnifiedCoreImpl<16, 4>`, SMEM `4096 B`, TG `(128, 1, 1)` / `NSG = 4`, `256` TGs):** `hc_unified_l2_16_{hint8,hint4v2,hint5v2,hint6v2}_{noinj,inj}` (kept unserved in source; slower than two 8-row launches at 16 rows)
- **2x L2 pre-#243 restore (`HcL2UnifiedPre243Core`, SMEM `17408 B`, TG `(320, 1, 1)`):** `hc_unified_l2_q8g64_pre243_{noinj,inj}` (`M = 3` `NO = 64`, `M = 6` `NO = 128`, plus tail slices of chunked `M = 11` and `M = 14`)
  - `.in`: `HcAffineQ8G64L2{NoInj,WithInj}Decoder`
  - `.store`: `HcUnifiedL2{NoInj,WithInj}IdStore`

```mermaid
flowchart LR
  subgraph L1["HcL1UnifiedCore (8 graphs, SMEM 4160 B)"]
    h1["h_in, norm_w, down weights<br/>[+ inj weights, prev_out, prev_inj]"]
    d1["in slot<br/>Hc{Hint8,AffineQ8G64}L1*Decoder"]
    c1["HcL1UnifiedCore<br/>TG (256, 1, 1)"]
    s1["store slot<br/>HcUnified{Hint,Affine}L1*Store"]
    o1["[h_next,] n4/xn, down_part/parts<br/>(HINT8 also writes inj_part; Q8-G64 omits it)"]
    h1 --> d1 --> c1 --> s1 --> o1
  end
  subgraph L2["HcL2UnifiedCore (4 graphs)"]
    h2["n4/xn, down_part/parts, up weights<br/>[+ inj_part]"]
    d2["in slot<br/>Hc{Hint8,AffineQ8G64}L2*Decoder"]
    c2["HcL2UnifiedCore<br/>TG (256, 1, 1)"]
    s2["store slot<br/>HcUnifiedL2{NoInj,WithInj}IdStore"]
    o2["mixed BF16 [, inj BF16]"]
    h2 --> d2 --> c2 --> s2 --> o2
  end
```

## Inputs and outputs

- **L1 HINT8:** RO `h_in (bf16)`, `norm_w (bf16)`, `down_q (i8)`, `down_s (f32)`, `[inj_w (bf16)]`, `[prev_out (bf16), prev_inj (bf16)]`; WO `[h_next (bf16)]`, `n4 (bf16)`, `down_part (f32)`, `inj_part (f32)`. Params `HcUnifiedL1HintParams { m_rows }`.
- **L1 Q8G64:** RO `h_in (bf16)`, `norm_w (bf16)`, `down_w (u32)`, `down_s (bf16)`, `down_b (bf16)`, `[inject_w (u32), inject_s (bf16), inject_b (bf16)]`, `[prev_out (bf16), prev_inj (bf16)]`; WO `[h_next (bf16)]`, `xn (bf16)`, `parts (f32 [M, 4, 260])`. Params `HcUnifiedL1AffineParams { m_rows, eps, norm_add }`.
- **L2 HINT8:** RO `down_part (f32)`, `up_q (i8)`, `up_s (f32)`, `n4 (bf16)`, `[inj_part (f32)]`; WO `mixed (bf16)`, `[inj (bf16)]`. Params `HcUnifiedL2HintParams { m_rows }`.
- **L2 Q8G64:** RO `xn (bf16)`, `parts (f32)`, `up_w (u32)`, `up_s (bf16)`, `up_b (bf16)`; WO `mixed (bf16)`, `[inj (bf16)]`. Params `HcUnifiedL2AffineParams { m_rows, inv_hc }`.

Static Metal function constants (`fc_pipeline`):
- Slot 0 `tnx_fc_hc_unified_rows` (L1 `rows_per_tg` or L2 HINT8 `m_rows` in `1..8`)
- Slot 1 `tnx_fc_hc_unified_row_par` (L1 HINT8: `0` -> `(132,1,1)` for `M <= 4`, `1` -> `(M,132,1)` for `M = 5..8`)
- Slot 2 `tnx_fc_hc_unified_rps` (L1 Q8G64: `1` for `M <= 2`, `2` for `M = 3`, `4` for `M = 4..8`)
- Slot 3 `tnx_fc_hc_unified_no` (L2 Q8G64 pre-#243 restore: `64` for `M = 3`, `128` for `M = 6`; all other Q8G64 L2 rows use an unspecialized single pipeline `FnConstants.none`)

## Dispatch

- Dispatcher (`groups/hc/src/hc_unified.zig`): `encodeHcL1Unified{,WithPso}` (`HC_L1_UNIFIED_CONTRACT`), `encodeHcL2Unified{,WithPso}` (`HC_L2_UNIFIED_CONTRACT`), `l1Schedule`, `l2Policy`, `l2Schedule`, `l2Q8G64Pre243No`, `prewarmHcL{1,2}UnifiedFc`, `prewarmHcUnifiedAll`.
- L1 HINT8: TG `(256,1,1)`, grid `(132,1,1)` (`M <= 4`) or `(M,132,1)` (`M = 5..8`), SMEM `4160 B`. For `M = 9..16`, `encodeHcL1Unified` chunks into `<= 8`-row slices.
- L1 Q8G64: TG `(256,1,1)`, grid `(128 or 132, 1, 1)` (`M <= 2`) or `(1, 4 * (256 / (8 * rps) + inj), M)` (`M = 3..8`), SMEM `4160 B`.
- L2 HINT (`M = 1..8`): TG `(256,1,1)`, grid `(128,1,1)`, SMEM `4096 B` (zero `qw` SMEM via `u2v` shuffle).
- L2 HINT (`M = 9..16`): runs side-by-side `<= 8`-row slices on `HcL2UnifiedCore` (`l2MaxKernelRows == 8`, zero inter-slice barrier); `HcL2Unified16Core` is not served, see #384.
- L2 Q8G64 (`M = 1, 2, 4, 5, 7, 8`): TG `(256,1,1)`, grid `(1, 256, M)`, SMEM `4736 B` (right-sized `q[32 * 33]`, 1 hidden col / warp, 4-way parallel stream loads). For `M = 9..16`, Q8G64 keeps 8-row chunking (`M = 11` runs `8 + 3 pre243`, `M = 14` runs `8 + 6 pre243`).
- L2 Q8G64 (`M = 3, 6`): TG `(320,1,1)`, grid `(1, 8192 / NO, M)` (`NO = 64` for `M = 3`, `NO = 128` for `M = 6`), SMEM `17408 B` (verbatim pre-#243 NO-tiled `q[NO * 33]`).

## Exactness and limits

- Math mode: `mlx_safe`. Zero LLVM AIR stack allocas (`allocas = 0`), zero runtime `sdiv`/`srem`.
- Rule 1 `QsReductionOrder` (`kHcHintL1B256Simd32`, `kHcAffineL1G64Simd32`, `kHcHintL2U2vXor12Xor48`, `kHcAffineL2U2vSeq32Xor48`).
- HINT8 L1 write performs no intermediate BF16 round on `prev_out * prev_inj`; Q8G64 L1 write rounds `bq * g_s` to BF16 (matching Stock MLX). HINT4L checkpoints store all 81 HC blocks as INT8 on disk and dispatch through `.hint8`.
- Metal 4.0 only.

## Tests

- Host: `groups/hc/src/hc_unified.zig` (contract + TG-floor unit tests) and `tools/turbonax_air_check.zig`.
- GPU: `tests/gpu_hc_unified_parity_gate.zig` (`zig build gpu-hc-unified-parity`).
