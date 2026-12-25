# nax_w8a16_core

`NaxW8A16Core` is the composable Apple Metal 4.0 hardware NAX W8A16 (`bfloat16` activations x `int8` weights -> `float` accumulate) GEMV core in `groups/nax_int8/`. It covers both block-256 scale folding (`src/w8a8/hint8_w8a16_b256.metal`, including pre-rotated single, `MULTI3`, inline `ROT_X` FWHT256, and served row `tnx_hint8_w8a16_b256_bn32_ks4`) and per-column RF row-scale weights (`src/w8a8/hint8_w8a16_hw.metal`, single and `MULTI3`).

## Graph

Built from the KGDAG as a `MapCore` root (`tree.MapCore.initMinimalMetal`) with swappable `in` loader/scale-fold hooks and `store` output-dtype hooks from `groups/nax_int8/kernels/nax_w8a16_core.qkh.hpp`.

```mermaid
flowchart LR
  subgraph G["graph nax_int8_w8a16_b256_bm16_bn32_ks4_bf16"]
    in["in slot<br/>W8A16B256Bm16Bn32Ks4Loader"]
    core["MapCore kind<br/>NaxW8A16Core"]
    st["store slot<br/>W8A16Bf16Store"]
    in --> core
    core --> st
  end
  xr["x_rot bf16 [M, K]"] --> in
  wq["wq i8 [N, K]"] --> in
  ws["ws f32 [K/256, N]"] --> in
  st --> y["y bf16 [M, N]"]
```

## Inputs and outputs

| Buffer | Type | Shape | Mode |
|---|---|---|---|
| `x_rot` | bfloat16 | `[M, K]` | Pre-rotated single (B256F `M=1..32`, HW RF `M=1..16`). |
| `x0`, `x1`, `x2` | bfloat16 | `[M, K]` | `MULTI3` pre-rotated with runtime `n_split0`, `n_split1`. |
| `x` | bfloat16, float16, or float32 | `[M, K]` | Inline `ROT_X` (`M=1..8`, 16-byte aligned). |
| `wq` | int8 | `[N, K]` | Row-contiguous quantized weights. |
| `ws` | float32 | `[K/256, N]` (B256F) or `[N]` (HW RF) | Block-major or row-scale float32 scales. |
| `y` | bfloat16, float16, or float32 | `[M, N]` | Row-contiguous output, non-aliasing. |

## Dispatch

- Grid: `(ceil(N / (32 * CB)), ceil(M / BM), 1)` for pre-rotated B256F, `(ceil(N / (32 * CB)), 1, 1)` for `ROT_X` and HW RF.
- Threadgroup: `(CB * KS * 32, 1, 1)` (`64` or `128` threads).
- Threadgroup memory: cross-SG reduction (`2,048` / `4,096` / `6,144` B), or `max(NSG * MAX_M * 528, red)` for `ROT_X` (`4,224`..`16,896` B).
- Zig dispatch: `encodeW8A16B256PreRotated`, `encodeW8A16B256PreRotatedMulti3`, `encodeW8A16B256RotX`, `encodeW8A16HwPreRotated`, `encodeW8A16HwPreRotatedMulti3` in `groups/nax_int8/src/w8a16.zig`.

## Exactness

- Math mode: `mlx_safe` (matches served TSV row `L248` `tnx_hint8_w8a16_b256_bn32_ks4`).
- 0-ULP identical arithmetic and reduction order to `src/w8a8/hint8_w8a16_b256.metal` and `src/w8a8/hint8_w8a16_hw.metal`.

## Limits

- B256F pre-rotated: `M in 1..32`, `K % 256 == 0`, `256 <= K <= 65536`.
- B256F `ROT_X`: `M in 1..8`, `K % 256 == 0`, `x` 16-byte aligned.
- HW RF: `M in 1..16`, `K % 64 == 0`, `64 <= K <= 65536`.
- `MULTI3`: `0 < n_split0 <= n_split1 <= N`, both multiples of `32`.
