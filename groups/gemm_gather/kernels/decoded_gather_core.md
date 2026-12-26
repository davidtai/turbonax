# decoded_gather_core

`DecodedGatherCore` and `DecodedGatherGuCore` are the pluggable-decoder gathered MoE NAX cores ported from `src/decoded_gather/gather_nax.metal` and `gather_nax_gu.metal`. Both multiply expert-sorted activations `x [pairs >= 64, K]` against encoded expert banks decoded on the fly into threadgroup SRAM by a swappable `RowDecoder` hook:
- `DecodedGatherCore`: plain single-bank 64 x 128 tile gather (`x @ w[e]^T -> out`).
- `DecodedGatherGuCore`: paired gate+up 64 x 64 tile gather with clipped weighted SwiGLU epilogue (`silu(min(g, lim)) * clamp(u, -lim, lim) * wts[row]`).

## Graph

Built from the KGDAG as `MapCore` roots (`tree.MapCore.initMinimalMetal`) in `groups/gemm_gather/src/graphs.zig`. New quantized / GGUF block decoders plug into the `in` slot via `Decoder::decode_unit(bank, row, rowb, blk, u, dst_row)` without modifying either core.

```mermaid
flowchart LR
  subgraph G1["graph gemm_gather_decoded_f16u32_bf16"]
    l1["in slot<br/>DecodedF16Unit32Bf16Loader"]
    c1["MapCore kind<br/>DecodedGatherCore"]
    s1["store slot<br/>DecodedGatherBf16Store"]
    l1 --> c1 --> s1
  end
  subgraph G2["graph gemm_gather_decoded_gu_f16u32_bf16"]
    l2["in slot<br/>DecodedF16Unit32GuBf16Loader"]
    c2["MapCore kind<br/>DecodedGatherGuCore"]
    s2["store slot<br/>DecodedGatherBf16Store"]
    l2 --> c2 --> s2
  end
  x["x bf16|f16 [pairs, K]"] --> l1
  w["w u8 [E, N, ROWB]"] --> l1
  s1 --> out1["out bf16|f16 [pairs, N]"]
  x --> l2
  wg["wg, wu u8 [E, N, ROWB]"] --> l2
  wts["wts f32 [pairs], lim f32 [1]"] --> l2
  s2 --> out2["out bf16|f16 [pairs, N]"]
```

## Inputs and outputs

| Buffer | Type | Shape | Layout |
|---|---|---|---|
| `x` | bfloat16 / float16 | `[pairs, K]` | Row-contiguous, `pairs >= 64`, `K % (2 * UNIT) == 0`. |
| `w` (or `wg`, `wu`) | uint8 | `[E, N, ROWB]` | Row-contiguous encoded bank (`ROWB = 2 * K` for `DecodedF16Unit32`). |
| `offs`, `tiles` | int32 | `[E + 1]` | Expert run starts and 64-row tile starts. |
| `wts`, `lim` (GU only) | float32 | `[pairs]`, `[1]` | Per-pair weights and clip limit (`<= 0` disables clipping). |
| `out` | bfloat16 / float16 | `[pairs, N]` | Same dtype as `x`, row-contiguous. |

`Params` is `DecodedGatherParams` (`n_pairs`, `n_cols`, `k_dim`, `n_experts`, `row_bytes` u32).

## Parts that can be swapped

| Slot | What a part must provide | Owner of the list |
|---|---|---|
| `in` | `Impl` exporting `kUnit`, `kUpb`, `ElemT`, and `decode_unit(bank, row, rowb, blk, u, dst_row)` | `groups/gemm_gather/src/graphs.zig`, `decoded_gather_core.qkh.hpp` |
| `store` | Output buffer binding matching `ElemT` (`DecodedGatherBf16Store` / `DecodedGatherF16Store`) | Same files |

## Dispatch

- Grid: `(N / 128, groups, 1)` (plain) or `(N / 64, groups, 1)` (GU), where `groups >= tiles[E]` (defaults to `ceil(pairs / 64) + E`).
- Threadgroup: `(128, 1, 1)` (4 simdgroups).
- Threadgroup memory: `18,432 B` for `UNIT = 32` (`max(128 * (2*UNIT + 8) * 2, 4 * 1024 * 4)`).
- Zig dispatch: `encodeDecodedGather` and `encodeDecodedGatherGu` in `groups/gemm_gather/src/decoded_gather.zig`.

## Exactness

- Math mode: `mlx_safe`.
- Uses MPP `matmul2d_descriptor(32, 32, 2 * UNIT, false, true, true, multiply_accumulate)` with exact 64-row window shift (`a0 = min(m0, pairs - 64)`) and identical `precise::exp` sigmoid SwiGLU epilogue — bit-identical to `src/decoded_gather/gather_nax{,_gu}.metal`.

## Limits

- `pairs >= 64`, `K % (2 * UNIT) == 0`, `N % 128 == 0` (plain) or `N % 64 == 0` (GU); Metal 4.0 NAX only (SIMD width 32, `max_tg_threads >= 128`).
