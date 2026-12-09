# HINT8 and HINT8-RF: the int8 GEMM formats

This document specifies TurboNAX's int8 GEMM formats and their exact numerics on Apple's M5 matrix units (NAX).
It is the normative specification. It was `docs/int8-formats.md` until 2026-12-08, and that path now points here.
"We" are the TurboNAX maintainers. Source: TurboNAX `main` at 563004a. The index of all formats and kernels is
[docs/README.md](../README.md), and [integer-math.md](../integer-math.md) explains why each rule exists.

## Summary

We name an int8 GEMM format with three terms: `<element>-<rotation>-<scale>`.

- **`HINT8`** is 256-block symmetric int8 quantization with a signed Hadamard rotation:
  - **`I8-H256-B256F`** when K > 256 and 256 divides K (each 256-value K-block rotated by `H256` and quantized with its
    own f32 scale);
  - **`I8-H<K>-RF`** when the layer width K ≤ 256 is a power of two (a single block covers the whole row, so there is
    no K-loop fold);
  - **`I8-H<b>-B<b>F`** with the largest power of two b ≤ 256 dividing K when 256 does not divide K (for example
    `I8-H128-B128F` at K = 1,152).
- **`HINT8-RF`** is the full-row-scaled counterpart: `I8-H<h>-RF` with h the largest power of two ≤ 256 dividing K
  (`I8-H256-RF` when 256 divides K). The `H<h>` rotation runs in h-value blocks, followed by one f32 scale across the
  entire row, accumulating in exact int32 over all of K (`gemmI8`).

Two formats with the same name compute the same math, differing at most in the f32 block summation order of `B` (for
example under split-K).

## Names

```
<element>-<rotation>-<scale>
```

All three terms are required, in uppercase, separated by hyphens. When activations and weights use different scale
granularities, the third term is `<activation>/<weight>` (for example `I8-H256-B256F/RF`).

| Term | Values | Meaning |
|---|---|---|
| element | `I8` | Symmetric int8 values in [−127, 127]. |
| rotation | `R0` | No rotation. |
| | `H<h>` | Block-diagonal signed Walsh-Hadamard transform of block size h along K on both operands (h a power of two dividing K, h ≤ 256). |
| scale | `RF` | One f32 scale per row over all of K (`gemmI8`). |
| | `B<b>F` | One f32 scale per row per K-block of b values, b ∈ {32, 64, 128, 256} (`gemmI8Block`). |
| | `B<b>F/RF` | Activations per b-block (f32), weights per row (f32) (`gemmI8Block` with `wrow`). |

In code identifiers and switch values, names are lowercase with underscores (`i8_h256_b256f`, `i8_h256_b256f_rf`).

### Short names

| Short name | Canonical format | Meaning |
|---|---|---|
| `HINT8` | `I8-H256-B256F` (or `I8-H<K>-RF` for K ≤ 256; `I8-H<b>-B<b>F` at largest b \| K when 256 ∤ K) | 256-block (or layer-width) Hadamard int8 (`Format.hint8(K)`). |
| `HINT8-RF` | `I8-H256-RF` (`I8-H<h>-RF` at the largest h \| K, h ≤ 256, when 256 ∤ K) | Hadamard rotation with one f32 scale per row across K (`Format.hint8Row(K)`). |

## Numerics

The GEMM computes y = x · wᵀ for activations x `[M, K]` and weights w `[N, K]`.

- **Block index.** K-block g of size b holds columns `g·b .. g·b + b − 1`.
- **Scale layout.** Codes are row-major `[rows, K]`. Row scales (`RF`) are `[rows]`. Block scales (`B<b>F`) are
  block-major `[K / b, rows]` so each K-block's tile scales are contiguous in memory.
- **Arithmetic.** Rotation, quantization, and block folds run in IEEE 754 binary32 (round to nearest, ties to even).
  Quantizer divisions use correctly rounded f32 division (`precise::divide`). The scale floor is `1e-20f`
  (`0x1E3CE508`). NaN or Inf inputs are outside the format.

### Rotation (`H<h>`)

For a power of two h ≤ 256 dividing K, `H<h>` applies three steps to each row of both operands:

1. Multiply column k by σ[k] ∈ {+1, −1}, where σ[k] = +1 if `splitmix64(k)` is even and −1 if odd (k counts 0 .. K − 1):
   ```
   splitmix64(k): z = k + 0x9E3779B97F4A7C15
                  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9
                  z = (z ^ (z >> 27)) * 0x94D049BB133111EB
                  return z ^ (z >> 31)          (unsigned 64-bit, wrapping)
   ```
2. Transform each h-value block with radix-2 butterflies on index bits `0, 1, …, log₂h − 1` in ascending order: for bit
   j and index i with bit j clear, write `p + r` at i and `p − r` at `i + 2^j`.
3. Multiply every value once after the last butterfly stage by the f32 nearest `1/√h` (`0x3E3504F3`, `0x3E000000`,
   `0x3DB504F3`, `0x3D800000` for h = 32, 64, 128, 256).

The transform is orthogonal, so `(x H)(w H)ᵀ = x wᵀ` in exact arithmetic. `R0` skips all three steps.

### Quantization (`F`)

For each group (a whole row for `RF`, or a K-block of b values for `B<b>F`), let `a = max |v|` over the group after
rotation:

- `s = max(a / 127.0f, 1e-20f)`
- `inv = 1.0f / s`
- `q = clamp(rint(v * inv), -127, 127)` (`rint` rounds half to even).

### Accumulation and fold

Let `C_g` be the exact int32 dot product over K-block g (at b ≤ 256, `|C_g| ≤ 256 × 127² = 4,129,024 < 2^24`, so
`float(C_g)` is exact in f32), and `C` the exact int32 dot product over all of K (exact for K ≤ 133,144; TurboNAX bounds
K ≤ 65,536). T ∈ {bf16, f16, f32}.

| Scale | Accumulator | Output |
|---|---|---|
| `RF` (`gemmI8`) | `C` in int32 over all K | `y = T((float(C) * xs[m]) * ws[n])` |
| `B<b>F` (`gemmI8Block`) | `acc = fma(float(C_g), xs[g, m] * ws[g, n], acc)` in f32 for g = 0 .. K/b − 1 | `y = T(acc)` |
| `B<b>F/RF` (`gemmI8Block`, `wrow`) | `acc = fma(float(C_g), xs[g, m], acc)` in f32 for g = 0 .. K/b − 1 | `y = T(acc * ws[n])` |

Under split-K (`split > 1`), each K-slice folds its blocks from `+0.0f` in order, and the reduce pass sums the slice
partials in slice order.

## Kernels with their own layout or order

The two kernel families below read these formats with a layout or a sum order that differs from `gemmI8` and
`gemmI8Block`. Other kernels on `main` also have their own layout or sum order, for example `gemmI8NarrowFused`, the
HINT8 MoE kernels and the HINT4L kernels; their pages under [docs/kernels/](../kernels/) give it.

| Kernel | Operands | Scale layout | Accumulation |
|---|---|---|---|
| `gemvHint8*` (`M = 1..16`) | x rotated by `H<h>` but not quantized (bf16 or f32 `x_rot`); w in `HINT8` or `HINT8-RF` | `ws` `[K / b, N]` (block-major) or `[N]` | f32: an output row's K is split over B/16 lanes, each lane taking 16 consecutive values of every block. A lane's partial for a block is the f32 sum of its 16 products `x_rot · float(q_w)` (four 4-wide dots, added in order). `B<b>F`: the lane folds its partials over the blocks in order, `acc = fma(partial, ws[g, n], acc)` from `+0.0f`, so no block sum is formed. `RF`: the lane adds its partials, and `ws[n]` multiplies once after the lanes are added. The lanes then add by `simd_shuffle_xor` (offsets 1, 2, ..., B/32). B is the format's block, except 128 for row-scaled weights with a 256 block at M ≥ 4 |
| `quantizeActSmallM` + `gemmI8Narrow*` (`M = 1..64`, K a multiple of 256) | x and w as `I8-H256-RF` or `I8-H256-B256F` | `xs` `[M]` and `ws` `[N]`, or `xs` `[M, K / 256]` and `ws` `[N, K / 256]` (row-major; the shape check cannot tell it from block-major when M or N equals K / 256) | `RF` as in the table above, at every tile. `B256F` at `BM = 16` (M 1 to 16) splits the blocks into NSG contiguous slices, folds each slice from `+0.0f` in order, then adds the slices in order; at `BM = 32` (M 17 to 32) and `BM = 64` (M 33 to 64) it folds every block in order from `+0.0f` (one slice) |

`gemvHint8` is a W8A16 product: its output is not the output of an int8 × int8 format, because the activation keeps its
rotated bf16 or f32 values. `w8a8_block_f64.quantizeActSmallMOracle` and `foldNarrowRowMajor` give the bits of the
narrow kernels.

## Retrofit sources

The retrofit converters (`hint8_convert.convertBank` and `convertLinear`) quantize a weight that is already packed in
another format. Each converter first makes the row's f32 values by one of the formulas below. Then it applies the steps
of "Numerics" (the `H<h>` rotation and the `F` quantizer, side w). Its codes and scales are therefore the oracle's codes
and scales of those f32 values (`pack/retrofit.zig` `reference`).

| Source | Packed row | x[k] in f32 |
|---|---|---|
| NVFP4 | u32 words of 8 e2m1 codes (code k mod 8 at bits 4(k mod 8)), u8 e4m3 scales, one per 16 values | `e4m3(s[k / 16]) * e2m1(c[k])`, exact |
| MXFP8 | u32 words of 4 e4m3 bytes (byte k mod 4 at bits 8(k mod 4)), u8 ue8m0 scales, one per 32 values | `2^(e[k / 32] - 127) * e4m3(b[k])`, exact; e = 0 gives 2^-127 |
| 8-bit affine | u32 words of 4 u8 codes, 16-bit scales s and biases b, one of each per G values | `float(q[k]) * s + b`, one rounding, because `q * s` is exact |

- The converters do not apply a per-tensor or per-expert global scale of the source. That scale stays the source's
  multiplier.
- The e4m3 NaN codes (0x7F and 0xFF) are outside the definition.
- With f32 affine scales, `q * s` can round, so the result can depend on whether the compiler fuses the multiply and
  the add. The definition covers only 16-bit scales, and the converters refuse f32 scales.

## The `hint8-rf` pack

A `hint8-rf` pack is a model release whose converted tensors are stored as `I8-H<h>-RF` (`turbonax.pack`, MLX-free).

- **Marker.** The pack's `config.json` is the source's `config.json` with a top-level `hint8_quant` object added after
  its last member. It has `format` `"hint8-rf"`, `hadamard` (the default h), and `hadamard_by_suffix` (an object from
  name suffix to h, for the tensors whose h differs). It also has the count of converted tensors and the source
  release. A tensor's h is the value of the longest `hadamard_by_suffix` key that ends its base name at a `.` boundary,
  else `hadamard`. Every h is 256 or 64. A marker with a `block_size` is refused. The source's `quantization_config`
  is not changed.
- **Recognition.** A converted tensor `<base>` is an I8 `<base>.weight` of shape [N, K] or [E, N, K] with an F32
  `<base>.scales` of shape [N] or [E, N], and no other sibling. h divides K, and K is at most 133,144. The reader
  decides this from dtypes and shapes alone. Every other tensor keeps its source form and is read by its source
  format.
- **Rows.** A converted tensor holds the source's N rows, unpadded. The loader pads where its kernels tile.
- **Files.** Converted tensors go in shards of their own. Each source shard is rewritten without the tensors that the
  converted tensors replace, and every other tensor is copied byte for byte, with the shard's `__metadata__`. The
  index maps every tensor to its shard. `config.json` is written last, so a pack is whole only when it exists.
- **Test vectors.** `pack/retrofit.zig` holds `I8-H256-RF` and `I8-H64-RF` rows with their codes, scales and digest.
  `zig build test` checks them against the retrofit reference ("Retrofit sources").

## Conformance notes for existing consumers

| Consumer path | Current difference | Conforming step |
|---|---|---|
| `mlx-serve` `w8a8.zig` `quantizeRowsHost` | Computes `s = a * f32(1/127)` and `v / s`. | `s = a / 127` and `rint(v * (1 / s))` (`quantizeI8`). |
| `mlx-serve` `inkling2` `w8a8_grouped.zig` / `i8_rows.metal` | Uses `rint(v * (127 / a))` and stores `0` on zero blocks. | `s = max(a / 127, 1e-20)` and `rint(v * (1 / s))`. |
