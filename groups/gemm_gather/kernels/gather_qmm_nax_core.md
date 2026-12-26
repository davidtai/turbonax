# gather_qmm_nax_core

`GatherQmmTileScanCore`, `GatherQmmSegDbCore`, and `GatherQmmStagedCore` are the gathered MoE quantized matmul NAX cores ported from `src/gather/gather_qmm_nax*.metal`. They support all six v1 quantization formats — affine `2/3/4/8-bit` (`G in {32, 64, 128}`), `MXFP4` (`G = 32`, e8m0), and `NVFP4` (`G = 16`, e4m3) — across plain, row-mapped, paired gate+up (separate or fused bank, SwiGLU / clamped / per-expert scales / per-row weighted / routed `moe_act`), and token-order scatter (`k in 1..8`) paths.

## Graph

Built from the KGDAG as `MapCore` roots (`tree.MapCore.initMinimalMetal`) in `groups/gemm_gather/src/graphs.zig`:
- 1 tile-scan graph (`gemm_gather_qmm_tile_scan`, runtime `BM`).
- 60 seg/db graphs (`6 formats x (4 plain + 6 paired)` schedules).
- 64 staged FP4 graphs (`2 FP4 formats x 16 register-staged/wide tile configs x (plain/scatter + paired)`).

```mermaid
flowchart LR
  subgraph S["Stage 1: gemm_gather_qmm_tile_scan"]
    sl["in: GatherQmmTileScanLoader"] --> sc["MapCore: GatherQmmTileScanCore"] --> ss["store: GatherQmmTileScanStore"]
  end
  idx["idx u32 [M]"] --> sl
  ss --> tiles["tiles u32 [max_tiles*4], tile_count [1]"]

  subgraph M["Stage 2: GatherQmmSegDbCore / GatherQmmStagedCore"]
    ml["in: Format x Tile Loader<br/>(Affine2/3/4/8, Mxfp4, Nvfp4)"]
    mc["MapCore:<br/>GatherQmmSegDbCore / GatherQmmStagedCore"]
    ms["store:<br/>GatherQmmPlainStore / GatherQmmPairedActStore"]
    ml --> mc --> ms
  end
  x["x bf16 [M_in, 1, K]"] --> ml
  w["w u32 [E, N, K*bits/32] + scales (+ biases)"] --> ml
  tiles --> ml
  ms --> y["y bf16 [M, 1, N]"]
```

## Inputs and outputs

| Buffer | Type | Shape | Layout |
|---|---|---|---|
| `idx` (scan) | uint32 | `[M]` | Sorted expert IDs (`0 <= e < E <= 2048`). |
| `tiles`, `tile_count` | uint32 | `[max_tiles * 4]`, `[1]` | Tile descriptors `uint4(row_start, expert, rows, 0)` and count. |
| `x` | bfloat16 | `[M_in, 1, K]` | Row-contiguous (`M_in == M` unmapped, or token count with `rmap`). |
| `w` (and `up_w`) | uint32 | `[E, N_bank, K*bits/32]` | Packed weights (`N_bank = 2*N` for fused gate+up bank). |
| `scales` (and `up_scales`) | bfloat16 / uint8 | `[E, N_bank, K/G]` | `bf16` for affine; `u8` e8m0 (MXFP4) or e4m3 (NVFP4) for FP4. |
| `biases` (affine only) | bfloat16 | `[E, N_bank, K/G]` | Affine zero-point biases. |
| `rmap` (optional) | uint32 | `[M]` | Row-to-token index map (or token IDs for staged scatter). |
| `ridx` (staged scatter) | uint32 | `[M]` | Flat expert picks (`k in 1..8` distinct experts per token). |
| `sigtab`, `gsc`, `usc`, `rw`, `row_wt` | bf16 / f32 | `[65536]`, `[E]`, `[M]` | Paired epilogue tables, per-expert scales, and routing weights. |
| `y` | bfloat16 | `[M, 1, N]` | Row-contiguous output (sorted order, or token order under scatter). |

## Parts that can be swapped

| Slot | What a part must provide | Owner of the list |
|---|---|---|
| `in` (seg/db) | `Impl` exporting `kSched`, `kBM`, `kBK`, `kPad`, `kIsFp4`, `kBits`, `kFp4Gs`, `kThreads`, `kLT` | `groups/gemm_gather/src/graphs.zig`, `gather_qmm_nax_core.qkh.hpp` |
| `in` (staged) | `Impl` exporting `kBM`, `kWM`, `kWN`, `kBN`, `kBK`, `kFp4Gs` | Same files |
| `store` | `kPair` trait (`GatherQmmPlainStore` vs `GatherQmmPairedActStore`) | Same files |

## Dispatch

- Tile scan: grid `(1, 1, 1)`, TG `(1024, 1, 1)`, SMEM `16,512 B`.
- Seg/db: grid `(gx ? gx : cols, gx ? ceil(max_tiles/gx)*cols : max_tiles, 1)`, TG `(2 * BM, 1, 1)`, SMEM `9,216 B` (`seg64`) to `25,600 B` (`seg128_k128` with `PAD=8192`).
- Staged: grid `(gx ? gx : cols, gx ? ceil(max_tiles/gx)*cols : max_tiles, 1)`, TG `(WM * WN * 32, 1, 1)`, SMEM `10,240 B` to `24,576 B` (`<= 32,768 B`).
- Zig dispatch: `encodeTileScan`, `encodeGatherQmm`, `encodeGatherQmmPaired`, `encodeGatherQmmStaged`, `encodeGatherQmmStagedPaired` in `groups/gemm_gather/src/gather_qmm.zig`.

## Exactness

- Math mode: `mlx_safe`.
- Uses `GemmGatherBaseNaxFrag::mma` (`16x32x16` NAX MMA) and exact MLX FP4 `e2m1`/`e4m3`/`e8m0` decode (preserving all NaN and subnormal codes) and exact NaN-preserving clamp + `precise::exp` routed `moe_act` — bit-identical to `src/gather/gather_qmm_nax*.metal`.

## Limits

- `E <= 2048`, `K % 32 == 0`, `K % G == 0`, `N % 32 == 0` (seg) or `K % 64 == 0 && N % 64 == 0` (db/staged); Metal 4.0 NAX only (SIMD width 32).
