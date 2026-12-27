# nax_int8_f5b_q2_ext

Extended DeepSeek Q2-G64 LM-head loaders and single-owner SIMT Pass-1 implementation (`tnx_q2_gemv_ext_run`) plugging into `Q2G64GemvTop32Core` (STEP 15) and `Q2Top32RerankBlkCore` (STEP 17) from `q2_lm_head_core.qkh.hpp` via `kIsExt = true`, leaving the 9 served Qwen4 Q2 shaders in `groups/nax_int8/src/graphs.zig` byte-identical.

## Graphs

Ten graphs in `groups/nax_int8/src/f5b_graphs.zig`:

- **STEP 15 (`LMH_S15_TABLE`, 9 graphs, core `Q2G64GemvTop32Core`, `.store = Q2G64Pass1Store`):**
  - `nax_int8_f5b_s15_gemv_bm{1..8}_nolse` (`.in = Q2GemvExtBm{1..8}NoLseLoader`, SMEM `bm * 384 B`)
  - `nax_int8_f5b_s15_gemv_wide_nolse` (`.in = Q2GemvExtWideNoLseLoader`, `kBm = 8, kMultiChunk = true`, SMEM `3072 B`)
- **STEP 17 (`LMH_S17_TABLE`, 1 graph, core `Q2Top32RerankBlkCore`, `.store = Q2Top32RerankStore`):**
  - `nax_int8_f5b_s17_rerank_f16_greedy_k32` (`.in = Q2RerankExtF16GreedyK32Loader`, SMEM `2304 B`)

```mermaid
flowchart LR
  subgraph S15["STEP 15: Q2G64GemvTop32Core (9 graphs)"]
    i15["x_rot F16 [M, K], wq_q2 U8, ws_q2 F16, wb_q2 F16, mask U8"]
    l15["in slot<br/>Q2GemvExt{Bm1..Bm8,Wide}NoLseLoader"]
    c15["Q2G64GemvTop32Core<br/>(kIsExt = true)"]
    s15["store slot<br/>Q2G64Pass1Store"]
    o15["out_v F32, out_i I32"]
    i15 --> l15 --> c15 --> s15 --> o15
  end
  subgraph S17["STEP 17: Q2Top32RerankBlkCore (1 graph)"]
    i17["x_rot F16, wq I8, ws F32, out_v F32, out_i I32"]
    l17["in slot<br/>Q2RerankExtF16GreedyK32Loader"]
    c17["Q2Top32RerankBlkCore<br/>(kIsExt = true)"]
    s17["store slot<br/>Q2Top32RerankStore"]
    o17["top_ids I32 [M]"]
    i17 --> l17 --> c17 --> s17 --> o17
  end
  o15 --> i17
```

## Inputs, outputs, and function constants

- **STEP 15:** RO slots `0..4` (`x_rot f16 [M, K]`, `wq_q2 u8 [N_tot, K/4]`, `ws_q2 f16 [N_tot, K/64]`, `wb_q2 f16 [N_tot, K/64]`, `mask u8 [>= vocab]`); WO slots `5..6` (`out_v f32`, `out_i i32`); slot 7 params `F5bMRowsSoftcapParams { m_rows, softcap_bits, inv_softcap_bits }` (`12 B`). Metal FCs: `206 (K), 216 (sum64_tg), 217 (vocab), 218 (num_tgs), 220 (has_mask), 221 (out_dt), 223 (topk_p1), 224 (topk1), 226 (has_softcap)`.
- **STEP 17:** RO slots `0..4` (`x_rot f16 [M, K]`, `wq i8 [N_tot, K]`, `ws f32 [N_tot]` or `[K/256, N_tot]`, `out_v f32`, `out_i i32`); WO slot 5 `top_ids (i32 [M])`; slot 6 params `F5bSoftcapParams { softcap_bits, inv_softcap_bits }` (`8 B`). Metal FCs: `205 (n_tot), 206 (K), 209 (is_row), 217 (vocab), 218 (num_tgs), 221 (out_dt), 223 (topk_p1), 226 (has_softcap)`.

## Dispatch

- Dispatcher (`groups/nax_int8/src/f5b_dispatch.zig`):
  - STEP 15: `encodeLmhS15{,WithPso}` (`LMH_S15_CONTRACT`), grid `(num_tgs, 1, 1)` (`num_tgs <= 65535`), TG `(256, 1, 1)` (via `f5a_rules.resolveQ2Pass1Plan`), SMEM `bm * 384 B` (`384..3072 B`). Routes `M = 1..8 -> bm1..bm8`, `M > 8 -> wide`.
  - STEP 17: `encodeLmhS17{,WithPso}` (`LMH_S17_CONTRACT`), grid `(1, M, 1)` (`M <= 65535`), TG `(256, 1, 1)`, SMEM `2304 B`.

## Exactness and limits

- Math mode: `mlx_safe`.
- `#131` non-finite propagation: any NaN/Inf score on a row produces Pass-1 `NAN`/`VOCAB` and Pass-2 `top_ids = VOCAB`; lowest index wins ties.
- AIR alloca budgets (`tools/turbonax_air_check.zig`): `bm1_nolse = 0`, `bm2..bm8_nolse = 5` (rolled `[BM x float]` promoted to registers), `wide_nolse = 6`, `s17_rerank_f16_greedy_k32 = 0`.
- Metal 4.0 only.

## Tests

- Host: `tests/f5b_lmhead_refusal_test.zig` (`turbonax-f5b-refusal-test`) and `tools/turbonax_air_check.zig`.
- GPU: `tests/gpu_f5b_lmhead_gate.zig` (`zig build gpu-f5b-lmhead-parity`, `zig build gpu-f5b-lmhead-gate`).
