# nax_int8_gemv_core

`NaxInt8GemvCore` multiplies 1 to 12 rows of pre-rotated BF16 activations by INT8 weights (`I8-H256-B256F`) and by per-256-block FP32 scales, and writes BF16 or FP32 output. It is the Fast 8-bit decode and verify GEMV (`hint8_gemv`), built as a KGDAG GEMV core. The same file also holds the five hooks that fill its slots.

## Graph

This is the graph `nax_int8_gemv_i8_b256f_m4_bf16` from `GRAPHS` in `groups/nax_int8/src/graphs.zig` (`makeGemvGraph`). The other 23 GEMV graphs fill the same slots with the same hooks; only the store hook, the tile and the Mcount change.

```mermaid
flowchart LR
  subgraph G["graph nax_int8_gemv_i8_b256f_m4_bf16"]
    xin["x_in<br/>BF16 [M, K]"]
    pre["act_prepass slot<br/>(empty)"]
    act["act slot<br/>Bf16DenseActLoader"]
    wq["w_q<br/>INT8 [N, K]"]
    w["weight slot<br/>Int8TileWeightLoader"]
    ws["w_s<br/>FP32 [K/256, N]"]
    kf["k_fold slot<br/>W8a16B256fScaleFold"]
    core["NaxInt8GemvCore<br/>GEMV core, BM=4, BN=8, RPT=1, PAIR=false"]
    st["store slot<br/>NaxStoreBf16"]
    yout["y_out<br/>BF16 [M, N]"]
    xin --> act --> core
    pre -.-> core
    wq --> w --> core
    ws --> kf --> core
    core --> st --> yout
  end
```

The core reads no buffer directly. Each hook is a struct in this file in namespace `qs_hooks`:

- `Bf16DenseActLoader` fills `act` (node `nax_int8_bf16_act_loader`). It reads 16 BF16 activations per lane per block.
- `Int8TileWeightLoader` fills `weight` (node `nax_int8_tile_weight_loader`). It reads 16 INT8 weights as one `uint4` and the block scale.
- `W8a16B256fScaleFold` fills `k_fold` (node `nax_int8_w8a16_b256f_scale_fold`). `fold_gemv(acc, d, ws)` returns `metal::fma(d, ws, acc)`.
- `NaxStoreBf16` (node `nax_int8_store_bf16`) and `NaxStoreF32` (node `nax_int8_store_f32`) fill `store`. `NaxStoreBf16` writes `bfloat(val)` per element; `NaxStoreF32` writes `val`.

## Inputs and outputs

| Buffer | Role | Type | Shape | Layout |
|---|---|---|---|---|
| `x_in` | `qs__op_x_in`, read only | BF16 | `[M, K]` | Row-contiguous. Pre-rotated by the caller. |
| `w_q` | `qs__op_w_q`, read only | INT8 | `[N, K]` | Row-contiguous. |
| `w_s` | `qs__op_w_s`, read only | FP32 | `[K / 256, N]` | Block-major: one row per 256-block of K. |
| `y_out` | `qs__op_y_out`, write only | BF16 or FP32 | `[M, N]` | Row-contiguous. |
| Params | `GemvParams` | three `u32` | `m_dim`, `n_dim`, `k_dim` | Inline parameter buffer at slot 4. |

Buffer slots are 0 `x_in`, 1 `w_q`, 2 `w_s`, 3 `y_out`. They are the same for all 24 GEMV graphs (`bufSlot` in `src/dispatch.zig`).

## Parts that can be swapped

| Slot | What it must provide | Owner of the list |
|---|---|---|
| `act_prepass` | Empty in every graph of this core; the slot exists on the GEMV kind | `GEMV_SLOTS_BF16` in `groups/nax_int8/src/graphs.zig` |
| `act` | A source loader of BF16 with `load_x_block16`, `x_base_at_k` and `load_x_block16_from_base` | `node_*` declarations in `groups/nax_int8/src/graphs.zig` |
| `weight` | A source loader of INT8 with `k_quantum == FG`, `load_gemv_16` and `load_gemv_scale` | Same file |
| `k_fold` | A fold with `fold_gemv(acc, d, ws)` | Same file |
| `store` | A store hook with `store_gemv_elem(b, m, n_row, N, val)`, output BF16 or FP32 | Same file |

The six rules check each slot at compile time. `makeGemvGraph` builds each of the 24 graphs in `GRAPHS`: 12 BF16 `m1..m12` (`BN=8`, `RPT=1`, `PAIR` only when `BM=1`), 4 large-N `fast1_m{1,4,5,6}_bf16` (`BN=16`, `RPT=2`), 6 large-N `fast1_m1..m6_f32` (`BN=16`, `RPT=2`) and 2 large-N `m7..m8_f32` (`BN=8`, `RPT=1`). `build.zig` passes every `.qkh.hpp` file under `groups/` to the generator.

## Dispatch

- Grid: `(ceil(N / BN), 1, 1)`. Threadgroup: `(32, 4, 1)`. Threadgroup memory: 0 bytes; no barrier.
- Template arguments: the generated `Binding` carries `struct Tile` with `BM`, `BN`, `FG = 256`, `NSG = 4`, `RPT` and `PAIR`. The generator injects `Tile` from the graph's `GemvTileSpec` (`injectGemvTile` in `tools/turbonax_fusion_gen.zig`).
- Chips: Metal 4.0 (`__METAL_VERSION__ >= 400`); SIMD dot products and shuffles, not NAX matrix units. `encodeGemv` refuses a non-Metal device and checks SIMD width 32 and at least 128 threads per threadgroup.
- Zig dispatcher: `encodeGemv` in `groups/nax_int8/src/dispatch.zig`. `selectGemv` picks the graph from `M`, `N` and output dtype, and `GEMV_CONTRACT` validates shapes and alignment first.
- Layout inside a threadgroup: `NSG = 4` simdgroups of 32 lanes; `FG = 256`, so `LPR = FG / 16 = 16` lanes per row and `BASE_ROWS_SG = 2`. With `RPT = 1`, `BN = 8`; with `RPT = 2`, `BN = 16`. The one-row BF16 graphs (`m1_bf16`, INT8 and packed) run `NSG = 1`, so `BN = 2` and the threadgroup is `(32, 1, 1)` (`gemvNsg` in `src/graphs.zig`). Each lane holds 16 K elements and the lanes of a row add with `simd_shuffle_xor`; lane 0 checks `n_row < N` before it stores.

## Exactness

- Math mode: `mlx_safe` for every GEMV graph. `resolveGraphMathMode` in `tools/turbonax_fusion_gen.zig` reads it from the served dispatch table and defaults unlisted graphs to `mlx_safe`.
- Each 256-block gives `d = dot(x0,w0) + dot(x1,w1) + dot(x2,w2) + dot(x3,w3)` in FP32, then `fma(d, ws, acc)` in ascending block order. The row lanes reduce with `simd_shuffle_xor`.
- The header states 0-ULP equivalence with `src/w8a8/hint8_gemv.metal`: `BM=1, PAIR=true` matches `tnx_hint8_gemv_blk_fast3`; `RPT=2` matches `tnx_hint8_gemv_blk_fast1`; `RPT=1, PAIR=false` matches `tnx_hint8_gemv_blk_nsg4`.
- BF16 output rounds to nearest even (`bfloat(val)`). The gates compare the output bit for bit against v1.

## Tests

- `gpu-bf16-lmhead-parity: 9 served lm_head rows 0-ULP parity + f64 oracles + GPU mutants`, `gpu-bf16-lmhead-parity: LM-head N=248320 BM in {1,4..8} BF16 matches f32ToBf16(F32) 0-ULP + prewarmGemvFc rt_jit == 0`, and `gpu-bf16-lmhead-abba: 9 served lm_head rows 0-ULP + standard speed gate` in `tests/gpu_bf16_lmhead_gate.zig`.
- `gpu-parity: served-dispatch PR1 per-row bit-exact (distinct sentinels + guard) + derived f64 oracle` and `gpu-abba: served-dispatch PR1 per-row bit-exact + count-weighted A/B/B/A` in `tests/gpu_served_dispatch_gate.zig`.
- `host: GEMV_CONTRACT and SWIGLU_ROT_CONTRACT accept every covered row and refuse every uncovered row in table.ROWS` in `tests/gpu_served_dispatch_gate.zig`.
- `nax_int8/dispatch: comptime ABI slots and fail-closed single-owner domain bounds` in `groups/nax_int8/src/dispatch.zig`.
- Zero-overhead AIR proofs `nax_int8_gemv_i8_b256f_m1_bf16`, `m4_bf16` and `m12_bf16`, and the all-shader AIR lint, in `tools/turbonax_air_check.zig`.

## Limits

- `M` in 1 to 12. `K` in 256 to 4096 and a multiple of 256.
- BF16 output: `N` in 1 to 65535 (`M` in 1 to 12), or the large-N shape `N = 248320, K = 2048` at `M` in `{1, 4, 5, 6, 7, 8}` (`fast1` `BN=16` for `M` in `{1, 4, 5, 6}`, `nsg4` `BN=8` for `M` in `{7, 8}`; `M = 2, 3` keep FP32). FP32 output is accepted only for `N = 248320, K = 2048` at `M` in 1 to 8 (`isServedLmHeadPair` in `src/dispatch.zig`).
- `x_in` and `w_q` byte offsets must be 16-byte aligned; `w_s` 4-byte aligned; `y_out` aligned to its element size, 2 or 4 bytes (`dispatch.zig:134-138`).
- The core asserts `NSG == 4` (or `NSG == 1` at `BM == 1`, `RPT == 1`), `FG == 256`, `RPT` in {1, 2}, `BM <= 12`, `BM <= 6` when `RPT == 2`, and `BM == 1 && RPT == 1` when `PAIR`.
- Metal only. CUDA, HIP and RDNA 4 have no implementation.
- The core reads `x_in` only as BF16; an FP32 or FP16 activation is not accepted.
