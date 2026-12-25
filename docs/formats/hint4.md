# HINT4: the 4-bit lookup-table weight formats

[Documentation](../README.md) · [HINT8](hint8.md) · [Expert kernels](../kernels/hint4-moe.md) · [Quantizer](../../tools/quantize/README.md)

Date: 2026-12-08. Source: TurboNAX `main` at 563004a for the format and the kernels, and this repository's
[`tools/quantize/`](../../tools/quantize/README.md) for the quantizer. "We" are the TurboNAX maintainers.

## Summary

HINT4 stands for Hadamard int4 with a lookup table. It is a family of three weight formats, HINT4M, HINT4L and HINT4XL
([Names](#names)). Every layout stores a weight in 4 bits per value, and a lookup table turns each 4-bit code into a
signed int8 value in [−127, 127]. Each 4-bit code picks one of the 16 levels in a table row. All the int8 values of one
256-value block share one f32 scale. So a decoded HINT4 block has the form of a HINT8 block, with the same `H256`
rotation, the same int8 range and the same one scale per 256-block (`B256F`, see [hint8.md](hint8.md)). Because of this,
a HINT4 weight multiplies the same quantized activations as a HINT8 weight on the int8 × int8 matrix units, and its
per-block sums are exact int32 values. A small selector stored beside the codes picks the table row that decodes each
group of 16 or 32 codes. The selector does the work of a per-group scale. It changes only which int8 values the codes
decode to, so no extra float multiply enters the sum. `main` has kernels for the mixture-of-experts (MoE) banks of three
variants. The quantizer that makes the packs is in [`tools/quantize/`](../../tools/quantize/README.md).

## Why a lookup table

A 4-bit format with a float scale per 16 values, such as NVFP4, needs a float multiply every 16 values. TurboNAX's int8
kernels want one scale per 256 values, because they fold one exact int32 block sum at a time
([integer-math.md](../integer-math.md)). HINT4 moves the per-group scale into the table. Each table row is a 16-level
codebook at a different width, and every level is an integer in the units of the block scale. A group picks the row that
fits its size. The decoded values are plain int8, so the sum of a block stays an exact int32
(`|C_g| ≤ 256 × 127² < 2^24`).

## Names

The names follow the HINT8 pattern `<element>-<rotation>-<scale>`. `L4G<g>` is a 4-bit lookup element with one
selector per g values. `M8` marks an 8-bit selector into a 256-row table. The bits per weight include the selectors
and the f32 block scale.

| Name | Layout | Names in the code | Selector | Table | Bits per weight |
|---|---|---|---|---|---:|
| HINT4M | `L4G32-H256-B256F` | `L4G32`, `hint4l-g32` | 4 bits per 32 values | `HINT4_LUT_G32`, 16 rows × 16 levels | 4.250 |
| HINT4L | `L4G16-H256-B256F` | `L4G16`, `hint4l-g16` | 4 bits per 16 values | `HINT4_LUT_G16`, 16 rows × 16 levels | 4.375 |
| HINT4XL | `L4G16M8-H256-B256F` | `L4G16-M8`, `hint4l-g16-m8`, `hint4l-m8` | 8 bits per 16 values | `HINT4_LUT_G16_M8`, 256 rows × 16 levels | 4.625 |

HINT4XL spends the extra quarter bit per weight on an 8-bit selector, so each group of 16 values picks one of 256 table
rows instead of one of 16. HINT4M spends an eighth of a bit less than HINT4L, because each selector serves 32 values
instead of 16.

The code keeps its own names, and it uses `hint4l` for the whole HINT4 family, for example in `src/hint4l/` and
`quantize_hint4l.py`. The kernels name the layouts `L4G16`, `L4G16-M8` and `L4G32` (`src/hint4l/hint4l.zig:1`,
`src/root.zig:67`). The quantizer's `--expert-format` takes `hint4l-g16`, `hint4l-g16-m8` and `hint4l-g32`
(`build_parser` in `tools/quantize/quantize_hint4l.py`). The quantizer's spec module calls HINT4XL `hint4l-m8` and
gives its full layout name `L4G16M8-H256-B256F` (`FORMATS` and `layout_hint4l` in `tools/quantize/hint_spec.py`).

## Decoding

For weight row n and column k, let g = k / 256 be the block, c the 4-bit code and m the selector of the group that
holds k. The decoded weight is

```
w[n, k] = s[g, n] × LUT[m][c]        (LUT[m][c] an int8 in [−127, 127], s an f32)
```

The kernels never form this product. They multiply the int8 values `LUT[m][c]` and apply `s[g, n]` once per block, in
the `B256F` fold of [hint8.md](hint8.md#accumulation-and-fold).

The codes pack two to a byte, the even column in the low nibble (`src/hint4l/lut.metal:330`). The selectors pack in
block order. For HINT4L, nibble s of a u64 is sub-block s of the 256-block; for HINT4M, nibble s of a u32 is sub-block s
(`lut.metal:383`). For HINT4XL, one u8 holds the selector of each 16 values (`lut.metal:686`). All three take a block of
256 values, so K must be a multiple of 256 (`src/hint4l/moe.metal:105`).

The MoE kernels on `main` read expert banks in this layout (the doc comments in `src/hint4l/moe.zig`, for example
`moe.zig:1520`). The selectors and block scales of a bank are row-major, with the K-blocks last. Scale indices are
written [block, row] whatever the memory layout, as in `s[g, n]`. `validateGroupAndMs` (`moe.zig:863`) checks the
selector dtype, and for HINT4XL the selector's last dimension; it does not check the other dimensions.

| Tensor | HINT4L | HINT4M | HINT4XL |
|---|---|---|---|
| codes | u8 [E, N, K/2] | u8 [E, N, K/2] | u8 [E, N, K/2] |
| selectors (`mscales`) | u64 [E, N, K/256] | u32 [E, N, K/256] | u8 [E, N, K/16] |
| block scales (`scales`) | f32 [E, N, K/256] | f32 [E, N, K/256] | f32 [E, N, K/256] |

## The lookup tables

`src/hint4l/lut.metal` holds the tables as Metal constants, and `src/hint4l/moe.zig:24` holds the same values for the
host tests. The HINT4L and HINT4M tables have 16 rows. Each row is sorted and odd-symmetric
(`LUT[m][15 − i] = −LUT[m][i]`), so a row has no bias. Row 0 is the narrowest, ±36 for HINT4L and ±56 for HINT4M, and
row 15 spans ±127. The rows mostly grow wider with the row index, but not always. In HINT4L, row 10 spans ±100 and row
11 ±94, and row 12 spans ±110 and row 13 ±104. In HINT4M, row 13 spans ±127 and row 14 ±116. The HINT4XL table has 256
rows of 16 sorted levels, and most HINT4XL rows are not symmetric. The sha256 of its 4,096 bytes is
`5cce5a5b38e18face23b78ce6d3c4cdc6789b6e736924a7b72293bfc9fdccafc`.

`HINT4_LUT_G16_BF16` is the HINT4L table as bf16 (`lut.metal:52`). Every integer in [−127, 127] is exact in bf16, so a
kernel that multiplies in bf16 gets the same values with no cast.

## How the kernels use the format

Three kinds of kernel read HINT4 banks. [kernels/hint4-moe.md](../kernels/hint4-moe.md) describes each one.

1. The prefill grouped GEMM decodes 32 codes at a time into int8 in threadgroup memory. It multiplies them by the
   `HINT8` activation codes on the int8 matrix units, and folds each 256-block with
   `acc = fma(float(C_g), xs[g, m] × ws[g, n], acc)` (`src/hint4l/moe.metal:1101`).
2. The W4A16 decode GEMV reads rotated activations in f32, bf16 or f16. It decodes each group of 16 codes to f32,
   forms four 4-wide dot products, and folds each block with `fma(dot, ws, acc)` (`src/hint4l/moe.metal:304`).
3. The W8A8 decode GEMV reads int8 activations with block scales and sums int32 products per 256-block
   (`src/hint4l/moe.zig:1521`).

A HINT4 block and a HINT8 block use the same rotation and the same scale unit, so one model can hold both.
`moeGemvHint4lB256WithShared` runs the HINT8 shared expert and the HINT4 routed experts in one launch over the same
rotated activation (`moe.zig:1003`).

## The quantizer

The quantizer [`tools/quantize/quantize_hint4l.py`](../../tools/quantize/quantize_hint4l.py) makes the Qwen4 packs. This
section cites the quantizer's files by their path inside `tools/quantize/`. It writes the trunk linears as `HINT8` and
the MoE experts as HINT4L by default (`build_parser`), and it rounds with GPTQ on the Hessians that `collect_h1.py`
collects (`--hessians`). It refuses to round without them unless `--no-hessians` asks for RTN (`convert_settings`).
The tool's defaults are the standard HINT4L recipe ([tools/quantize/README.md](../../tools/quantize/README.md#standard-recipe)).
The Qwen4 pack Qwen4-35B-A3B-HINT4L is such a pack. Its `hint4l_quant` marker has
`"trunk_format": "hint8"`, `"expert_format": "hint4l-g16"`, `"hadamard": 256` and `"block_size": 256`, and its experts
were rounded with GPTQ. These values come from the pack's `config.json`, and the pack is not in this repository.

<details>
<summary>Quantizer details</summary>

The trunk linears that `quantize_hint4l.py` writes as `HINT8` are attention, the dense MLP, the shared expert,
hyper-connections, the per-layer embedding and the LM head (`TRUNK_2D_SUFFIXES` in `quantize_hint4l.py`).

The quantizer rotates each weight row with `H256`, exactly as [hint8.md](hint8.md#rotation-hh) defines it
(`rotated_f32` in `quantize_hint4l.py`; `rotate_h256_f32` in `formats/block_lut.py`). Then it picks the codes, the
selectors and the block scales. It can round in three ways, which are GPTQ, round to nearest (RTN) and YAQA. GPTQ is the
default. RTN (`--no-hessians`) is experimental, and YAQA is an opt-in research option.

`--expert-format` picks another HINT4 variant, and `--mixed-hint8-layers` keeps the experts of named layers in HINT8.
The pack's `config.json` gains a `hint4l_quant` object (`convert`). It records the trunk and expert formats, `hadamard`
256, `block_size` 256, the rounding settings and the tool's commit. Each converted tensor `<base>` is stored as
`<base>.weight` (U8 codes), `<base>.mscales` (the selectors) and `<base>.scales` (F32) (`_convert_one_shard`). The
quantizer writes 2-D (linear) HINT4 tensors with block-major selectors and scales, [K/256, N]
(`_quantize_2d_hint4l_chunked`). No kernel on `main` reads a 2-D HINT4 tensor. The quantizer requires the HINT4XL
table's sha256 above for the table it calls `g16-m8-v1` (`load_m8_lut`).

RTN needs no calibration data, and the tool runs it only when `--no-hessians` asks for it. For each 256-block it sets
a start scale from the largest sub-block RMS. For each group it tries every table row, takes the nearest level for each
value, and keeps the row with the smallest squared error. Then it refits the block scale by least squares,
`s = Σ b·q / Σ q²`, with the floor `1e-20` (`pack_lut_b256f` in `formats/block_lut.py`). The default settings try the
start scales 0.90, 1.0 and 1.10 and run two passes; `--fast` runs one pass at 1.0 (`round_settings`).

`--rounding gptq` is the default. It runs GPTQ when `--hessians <dir>` gives collected Hessians, or when a YAQA sketch
gives them with `--sketch <dir>`. Without either, the tool refuses to round unless `--no-hessians` asks for RTN
(`convert_settings`). It also refuses a `--hessians` directory without the collector's `meta.json` (`hessian_source`),
a tensor whose Hessian is not in it, and a Hessian block that has no Cholesky factor at any damping. The MTP head's
tensors, which have no Hessian because the collector's forward has no MTP head, round RTN, and the report names them
(`--rtn-without-hessian mtp`, the default; `tensor_hessian`). GPTQ feeds each column's rounding error forward through
the Cholesky factor of the inverse Hessian. With `--hessians`, it uses the 256 × 256 diagonal blocks of the rotated
Hessian by default (`pack_lut_gptq_b256f`). It also accepts a full K × K Hessian, which it rounds on the CPU
(`pack_lut_gptq_full_k`). With `--sketch`, it rounds each expert on the sketch's own H1, which the sketch keeps as a
full K × K matrix by default. It picks each block scale from a few multiples of the start scale
(`_init_scales_h_weighted`). It runs two coordinate-descent passes with a closed-form scale refit after the sweep
(`_cd_refine_lut`). These functions are in `formats/block_lut.py`. With `--gpu`, which is on by default, the rotation
and the HINT4 rounding run on MLX Metal (`formats/gpu_lut.py`); `--no-gpu` runs them on the CPU.

Each routed expert is rounded on its own Hessian by default. An expert with too few routed tokens takes the bank
Hessian, and the report counts each such fallback. A Hessian shared by all experts needs `--shared-bank-hessian`
(`resolve_bank_hessian` in `quantize_hint4l.py`).

YAQA (`--rounding yaqa --sketch <dir>`) rounds each expert against a Kronecker-factored sketch of the model's KL Hessian
(Tseng, Sun and De Sa, "Model-Preserving Adaptive Rounding", arXiv 2505.22988; `pack_lut_yaqa` in `formats/yaqa.py`).

</details>

## Gaps

| Gap | What closes it |
|---|---|
| The quantizer's spec module gives HINT4XL a 128-value block when 256 does not divide K (`L4G16M8-H128-B128F`, `hint4l_block` in `tools/quantize/hint_spec.py`). The kernels on `main` take only 256-value blocks. | A kernel for the 128-value block, or a spec rule that refuses it. |
| `main` has no kernel for 2-D (linear) HINT4 tensors. | Linear HINT4 kernels, or a statement that HINT4 is for expert banks only. |

## Packed Streaming Format (HINT v2)

All HINT4 formats share the unified **`hint-packed-streaming-v2`** container format defined normatively in
[hint8.md, "HINT v2: Packed Streaming Format"](hint8.md#hint-v2-packed-streaming-format). Numerics, LUTs, codes,
selectors, and scales are bit-identical to v1.

For every routed MoE layer `L`, `model-layer-LL.safetensors` packs each expert's heavy HINT4 components contiguously
inside `<prefix>.layers.{L}.mlp.switch_mlp[.g<G>].packed_experts` (`U8 [E, record_bytes]`, 16 KiB-aligned by default
for single-read zero-copy `F_NOCACHE` and `O_DIRECT` + `io_uring`), while keeping the compact `F32` `.scales` tensors
separate and 16 KiB-aligned after `packed_experts` so engines can keep all layers' scales resident in VRAM/Unified RAM:

| Variant | Layout | Streamed inside `packed_experts` (64 B aligned per segment) | Separate resident `.scales` |
|---|---|---|---|
| HINT4M | `L4G32-H256-B256F` (`hint4l-g32`) | `codes` `U8 [N, K/2]`, `mscales` `U32 [N, K/256]` | `F32 [E, N, K/256]` |
| HINT4L | `L4G16-H256-B256F` (`hint4l-g16`) | `codes` `U8 [N, K/2]`, `mscales` `U64 [N, K/256]` | `F32 [E, N, K/256]` |
| HINT4-G8 | `L4G8-H256-B256F` (`hint4l-g8`) | `codes` `U8 [N, K/2]`, `mscales` `U64 [N, K/128]` | `F32 [E, N, K/256]` |
| HINT4-G16B | `L4G16B-H256-B256F` (`hint4l-g16b`) | `codes` `U8 [N, K/2]`, `mscales` `U64 [N, K/256]`, `mbiases` `U32 [N, K/256]` | `F32 [E, N, K/256]` |
| HINT4XL | `L4G16M8-H256-B256F` (`hint4l-g16-m8` / `hint4l-m8`) | `codes` `U8 [N, K/2]`, `mscales` `U8 [N, K/16]` | `F32 [E, N, K/256]` |

Mixed packs (for example HINT8 trunk + HINT4L/HINT4XL experts, per-layer mixed HINT8/HINT4 formats, or rate-grouped
layers) use the same shard layout and self-describing `__metadata__["packed_record_schema"]`. Convert any v1 pack with
`tools/quantize/repack_hint_v2.py --in <v1> --out <v2> --verify`, or emit v2 directly with
`tools/quantize/quantize_hint4l.py --format-version 2`.
