# HINT8 and HINT8-RF: the int8 GEMM formats

[Documentation](../README.md) · [HINT4](hint4.md) · [Scale layouts](../README.md#scale-layouts) · [Dense kernels](../kernels/dense-gemm.md)

This document specifies TurboNAX's int8 GEMM formats and their exact numerics on Apple's M5 matrix units (NAX).
It is the normative specification. It was `docs/int8-formats.md` until 2026-12-08, and that path now points here.
"We" are the TurboNAX maintainers. Source: TurboNAX `main` at 563004a. The [kernel catalog](../kernels/README.md) maps operations to source, and [integer-math.md](../integer-math.md) explains why each rule exists.

## Summary

We name an int8 GEMM format with three terms, `<element>-<rotation>-<scale>`. `HINT8` stands for Hadamard int8. It is
symmetric int8 quantization with a signed Hadamard rotation and, where K allows, one f32 scale per 256-value block. Its
full name depends on the reduction width K:

| K | `HINT8` |
|---|---|
| K > 256 and 256 divides K | `I8-H256-B256F`: each 256-value K-block is rotated by `H256` and has its own f32 scale. |
| K is a power of two from 32 to 256 | `I8-H<K>-RF`: one block covers the whole row, so there is no fold over K-blocks. |
| 32 divides K, and neither row above applies | `I8-H<b>-B<b>F`, with b the largest power of two up to 256 that divides K, for example `I8-H128-B128F` at K = 1,152. |
| 32 does not divide K | No `HINT8` format; `Format.hint8(K)` returns null. |

`HINT8-RF` is the row-scaled form, `I8-H<h>-RF`. Here h is the largest power of two from 32 to 256 that divides K, so
it is `I8-H256-RF` when 256 divides K. The `H<h>` rotation runs on blocks of h values. Then one f32 scale covers the
whole row, and `gemmI8` sums all of K in exact int32. `HINT8-RF` has no format either when 32 does not divide K.

Two kernels that implement the same format name compute the same math. They can differ only in the f32 order in
which a `B` fold adds its blocks, for example under split-K.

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
| | `H<h>` | Block-diagonal signed Walsh-Hadamard transform of block size h along K on both operands. A name may use any power of two h from 2 to 256 that divides K; `HINT8` picks h from 32 to 256. |
| scale | `RF` | One f32 scale per row over all of K (`gemmI8`). |
| | `B<b>F` | One f32 scale per row per K-block of b values, b ∈ {32, 64, 128, 256} (`gemmI8Block`). |
| | `B<b>F/RF` | Activations per b-block (f32), weights per row (f32) (`gemmI8Block` with `wrow`). |

In code identifiers and switch values, names are lowercase with underscores (`i8_h256_b256f`, `i8_h256_b256f_rf`).

### Short names

| Short name | Canonical format | Meaning |
|---|---|---|
| `HINT8` | `I8-H256-B256F` when K > 256 and 256 divides K; other K as the [Summary](#summary) gives | 256-block (or layer-width) Hadamard int8 (`Format.hint8(K)`). |
| `HINT8-RF` | `I8-H256-RF` when 256 divides K; other K as the [Summary](#summary) gives | Hadamard rotation with one f32 scale per row across K (`Format.hint8Row(K)`). |

## Numerics

The GEMM computes y = x · wᵀ for activations x `[M, K]` and weights w `[N, K]`. K-block g of size b holds columns
`g·b .. g·b + b − 1`. Rotation, quantization and block folds run in IEEE 754 binary32, with rounding to nearest and
ties to even. Quantizer divisions use correctly rounded f32 division (`precise::divide`). The scale floor is `1e-20f`
(`0x1E3CE508`). NaN or Inf inputs are outside the format.

The format fixes the codes and the value of each scale, but not where a scale lies in memory. Codes are row-major
`[rows, K]`, and row scales (`RF`) are `[rows]`. Block scales (`B<b>F`) are block-major `[K / b, rows]` in the host
oracle, `gemmI8Block`, `quantizeI8`, the GEMV and the weight scales of `gemmI8NarrowB256F`, so that the scales of one
K-block of a tile are contiguous. Other kernels read row-major block scales `[rows, K / b]`, for example `gemmI8Narrow`,
`gemmI8NarrowMulti3` and the MoE expert banks. Scale indices are written [block, row] whatever the memory layout, for
example `ws[g, n]`. The table "Scale layouts" in [docs/README.md](../README.md#scale-layouts) lists the layout that each
kernel family reads.

### Rotation (`H<h>`)

For a power of two h ≤ 256 dividing K, `H<h>` applies three steps to each row of both operands:

1. Multiply column k by σ[k] ∈ {+1, −1}, where σ[k] = +1 if `splitmix64(k)` is even and −1 if odd (k counts 0 .. K − 1):
   ```
   splitmix64(k): z = k + 0x9E3779B97F4A7C15
                  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9
                  z = (z ^ (z >> 27)) * 0x94D049BB133111EB
                  return z ^ (z >> 31)          (unsigned 64-bit, wrapping)
   ```
2. Transform each h-value block with radix-2 butterflies on index bits `0, 1, …, log₂h − 1` in ascending order. For bit
   j and each index i with bit j clear, let p be the value at i and r the value at `i + 2^j`. Write `p + r` at i and
   `p − r` at `i + 2^j`.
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

Let `C_g` be the exact int32 dot product over K-block g. At b ≤ 256, `|C_g| ≤ 256 × 127² = 4,129,024 < 2^24`, so
`float(C_g)` is exact in f32. Let `C` be the exact int32 dot product over all of K. It is exact for K ≤ 133,144, and the
GEMMs, the quantizers and `convertBank` take K up to 65,536. T ∈ {bf16, f16, f32}. In the `B<b>F` fold, the product
`p_g = xs[g, m] * ws[g, n]` is rounded to f32 before the fused multiply-add. The cast to T rounds to nearest, ties to even.

| Scale | Accumulator | Output |
|---|---|---|
| `RF` (`gemmI8`) | `C` in int32 over all K | `y = T((float(C) * xs[m]) * ws[n])` |
| `B<b>F` (`gemmI8Block`) | `acc = fma(float(C_g), p_g, acc)` in f32 for g = 0 .. K/b − 1 | `y = T(acc)` |
| `B<b>F/RF` (`gemmI8Block`, `wrow`) | `acc = fma(float(C_g), xs[g, m], acc)` in f32 for g = 0 .. K/b − 1 | `y = T(acc * ws[n])` |

Under split-K (`split > 1`), each K-slice folds its blocks from `+0.0f` in order, and the reduce pass sums the slice
partials in slice order.

The GPU kernels take a subset of these names. `gemmI8`, `gemmI8Block` and `quantizeI8` need K to be a multiple of 64
from 64 to 65,536. `quantizeI8` writes an h = 32 or b = 32 format only when the caller names it, for example
`I8-H32-B32F` at K = 1,024. `gemmI8Block` takes b = 32, and `gemmI8` does not read the rotation, so it takes `I8-H32-RF`
codes. `Format.hint8(K)` picks h = 32 only when K is an odd multiple of 32, and no GPU kernel takes that K. The decode
GEMVs, the rotation and `convertLinear` take h of 64 to 256, and `convertBank` takes h of 64 or 256. The narrow kernels
and the MoE kernels take h = 256 only.

## Kernels with their own layout or order

The two kernel families below read these formats with a layout or a sum order that differs from `gemmI8` and
`gemmI8Block`. Other kernels on `main` also have their own layout or sum order, for example `gemmI8NarrowFused`, the
HINT8 MoE kernels and the HINT4 kernels; their pages under [docs/kernels/](../kernels/) give it.

`gemvHint8*` (M = 1 to 16) is a W8A16 product. Its activation is `x_rot`, rotated by `H<h>` but not quantized, in
bf16 or f32, so its output is not the output of an int8 × int8 format. The GEMV splits each output row's K over
B_BLK / 16 lanes. B_BLK is the GEMV's inner block, the rotation size h of `HINT8` at K. For row-scaled weights with
h = 256 at M ≥ 4, B_BLK is 128 instead (`resolveRowBBlk`, `src/w8a8/hint8_gemv.zig:415`).

Each lane takes 16 consecutive values of every block. A lane's partial for a block is the f32 sum of its 16 products
`x_rot · float(q_w)`, formed as four 4-wide dots added in order. For `B<b>F` weights the lane folds its partials over
the blocks in order, `acc = fma(partial, ws[g, n], acc)` from `+0.0f`, so no block sum is formed. For `RF` weights
the lane adds its partials, and `ws[n]` multiplies once after the lanes are added. The lanes add by
`simd_shuffle_xor` with offsets 1, 2, ..., B_BLK / 32.

`quantizeActSmallM`, `gemmI8Narrow` and `gemmI8NarrowMulti3` (M = 1 to 64, K a multiple of 256) use `I8-H256-RF` or
`I8-H256-B256F` on both operands. Their block scales are row-major, and the shape check cannot tell them from
block-major scales when M or N equals K / 256. A tile covers BM rows, and NSG is the number of SIMD groups in a
threadgroup. `RF` gives the bits of the table above at every tile. For `B256F`, the `BM = 16` tile (M 1 to 16) splits
the blocks into NSG contiguous slices, folds each slice from `+0.0f` in order, then adds the slices in order. The
`BM = 32` tile (M 17 to 32) and the `BM = 64` tile (M 33 to 64) fold every block in order from `+0.0f`.
`w8a8_block_f64.quantizeActSmallMOracle` and `foldNarrowRowMajor` give the bits of the narrow kernels.

| Kernel | Operands | Scale layout | Accumulation |
|---|---|---|---|
| `gemvHint8*` | bf16 or f32 `x_rot`; w in `HINT8` or `HINT8-RF` | `ws` `[K / B_BLK, N]` (block-major) or `[N]` | f32 lane partials, folded per block or summed, then added across lanes |
| `quantizeActSmallM` + `gemmI8Narrow`, `gemmI8NarrowMulti3` | x and w as `I8-H256-RF` or `I8-H256-B256F` | `xs` `[M]` and `ws` `[N]`, or row-major `xs` `[M, K / 256]` and `ws` `[N, K / 256]` | int32 per block; `B256F` in NSG slices at `BM = 16`, in one order at `BM = 32` and `64` |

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

The pack's `config.json` is the source's `config.json` with a top-level `hint8_quant` object, the marker, added after
its last member. The marker has `format` `"hint8-rf"`, `hadamard` (the default h), and `hadamard_by_suffix` (an object
from name suffix to h, for the tensors whose h differs). It also has the count of converted tensors and the source
release. A tensor's h is the value of the longest `hadamard_by_suffix` key that ends its base name at a `.` boundary,
else `hadamard`. Every h is 256 or 64. The reader refuses a marker with a `block_size`. The writer does not change the
source's `quantization_config`.

A converted tensor `<base>` is an I8 `<base>.weight` of shape [N, K] or [E, N, K] with an F32 `<base>.scales` of shape
[N] or [E, N], and no other sibling. h divides K. The reader decides this from dtypes and shapes alone. It takes K up to
133,144, the bound of the `RF` sum, but the GEMMs and `convertBank` take K up to 65,536 only, and `convertLinear` checks
no K bound of its own. Every other tensor keeps its source form and is read by its source format. A converted
tensor holds the source's N rows, unpadded, and the loader pads where its kernels tile.

The writer puts converted tensors in shards of their own. It rewrites each source shard without the tensors that the
converted tensors replace, and copies every other tensor byte for byte, with the shard's `__metadata__`. The index
maps every tensor to its shard. The writer writes `config.json` last, so a pack is whole only when that file exists.
`pack/retrofit.zig` holds `I8-H256-RF` and `I8-H64-RF` test vectors with their codes, scales and digest, and
`zig build test` checks them against the retrofit reference ("Retrofit sources").

<a id="hint-v2-packed-streaming-format"></a>
## HINT v2: Packed Streaming Format (`hint-packed-streaming-v2`)

HINT v2 extends the HINT container format so large MoE checkpoints across the **entire HINT family** — `HINT8`,
`HINT8-RF`, `HINT4M` (`L4G32`), `HINT4L` (`L4G16`, `L4G8`, `L4G16B`), `HINT4XL` (`L4G16-M8`), and mixed-format packs —
stream natively from SSD with **100% zero-copy `F_NOCACHE` (macOS 16 KiB pages) and `O_DIRECT` + `io_uring` (Linux
4 KiB blocks)**, with zero load-time repacking and zero sidecar files.

### Numerics

All quantization math (`I8-H<h>-B<b>F`, `I8-H<h>-RF`, `L4G32-H256-B256F`, `L4G16-H256-B256F`, `L4G8-H256-B256F`,
`L4G16B-H256-B256F`, `L4G16M8-H<b>-B<b>F`, `splitmix64-fwht`, and the `F` quantizer `s = max(a / 127, 1e-20)`) is
unchanged from v1. Unpacking any expert `e` from a v2 pack recovers the exact v1 `codes`, `mscales`, `mbiases`, and
`scales` **bit for bit**.

### Per-layer shard separation and the experts-only repack rule

A v2 pack separates resident tensors from streamed routed experts at the shard boundary while enforcing the
**experts-only repack rule**:

- **Pure non-expert shards are preserved untouched:** Any source shard containing **zero routed expert tensors** (for
  example dedicated `embed`, `vision`, `trunk`, or `engram` shards, or a `model-00001-of-0000N.safetensors` shard with
  only embeddings/trunk) is hard-linked when on the same filesystem (else copied byte-for-byte) with its exact original
  filename, original tensor names, and original bytes — never rewritten or re-sharded. Preserved non-expert shards do
  not carry a `"hint_version": "2"` stamp and keep their original safetensors header alignment.
- **Only shards containing routed experts are split/repacked:** Routed experts move into 16 KiB-aligned per-layer
  `model-[mtp-]layer-LL.safetensors` shards; any non-routed tensors that happened to be mixed into a routed source shard
  move into 16 KiB-aligned resident shard(s) (`model-globals.safetensors` / `model-trunk[-LL].safetensors`) with their
  exact original tensor names and bytes.

| Shard | `__metadata__.hint_layout` | Contents |
|---|---|---|
| Preserved pure non-expert shard (original filename) | _(untouched; no v2 stamp required)_ | Dedicated non-routed source shards (`embed`, `vision`, `trunk`, `engram`, etc.) preserved byte-for-byte / hard-linked. **Zero routed experts.** |
| `model-globals.safetensors` | `"resident"` | Non-layer resident tensors split from mixed shards (embeddings, final norm, `lm_head`, vision tower). **Zero routed experts.** |
| `model-trunk.safetensors` (or `model-trunk-LL.safetensors` with `--trunk-per-layer`) | `"resident"` | Per-layer resident trunk tensors split from mixed shards (attention, linear attention, norms, routers, shared experts, hyper-connections, dense MLPs, PLE). **Zero routed experts.** |
| `model-layer-LL.safetensors` (`model-mtp-layer-LL.safetensors` for MTP layers) | `"packed_streaming"` | **Only routed experts** for MoE layer `L`: `packed_experts` first, then separate resident `.scales`, plus `__pad__.` alignment tensors. |

Every repacked v2 shard carries `"hint_version": "2"`, `"hint_layout": "resident" | "packed_streaming"`, and
`"page_bytes": "16384"` in its safetensors `__metadata__`. Routed shards strictly require `"hint_version": "2"`,
`"hint_layout": "packed_streaming"`, `"page_bytes": "16384"`, `"record_align"`, and `"packed_record_schema"`.

### 16 KiB alignment and `__pad__.` tensors

- **Header space-padding:** Every repacked v2 shard (all routed shards and all emitted `"resident"` shards) pads its
  JSON header with trailing ASCII spaces (`0x20`) so that `data_start = 8 + header_len` is an exact multiple of
  `PAGE_BYTES = 16384` (16 KiB). Preserved untouched non-expert shards keep their original header alignment.
- **Zero-gap `__pad__.` tensors:** In routed streaming shards, every `packed_experts` tensor and every separate `.scales`
  tensor starts on a 16 KiB boundary of the file. Whenever the previous tensor does not end on a 16 KiB boundary, a
  zero-filled `__pad__.<shard_stem>.<i>` (`U8`, 1-D, `1 <= len < 16384`, all bytes `0x00`) fills the gap so the
  safetensors data section has zero gaps.
- **Index rule:** `__pad__.` keys are listed in `model.safetensors.index.json` `weight_map` (standard safetensors
  compatibility), strictly **excluded** from `metadata.total_size`, and skipped by v2 loaders.

### Packed per-expert tensor (`packed_experts`) and separate resident `.scales`

Inside `model-layer-LL.safetensors`, each routed expert bank (or rate group `.g<G>`) stores one contiguous packed tensor:

```
<prefix>.layers.{L}.mlp.switch_mlp[.g<G>].packed_experts    dtype = U8, shape = [E, record_bytes]
```

Each expert `e ∈ [0, E)` occupies one self-contained, zero-padded record of `record_bytes` bytes at file offset
`data_start + tensor_offset + e * record_bytes`:

1. **Canonical projection order:** split MoE uses `[gate_proj, up_proj, down_proj]` (or `[w1, w3, w2]`); fused MoE
   (e.g. Qwen4) uses `[gate_up_proj, down_proj]` (or `[w13, w2]`); any additional projections follow lexicographically.
2. **Canonical per-projection streamed components:** within each projection, heavy streamed tensors are packed in order
   `codes` → optional `mscales` → optional `mbiases`, each starting on a `64`-byte boundary (`segment_align = 64`) with
   zero bytes in any alignment gap:
   - `HINT8` / `HINT8-RF`: `codes` (`I8 [N, K]`).
   - `HINT4M` (`L4G32`): `codes` (`U8 [N, K/2]`), `mscales` (`U32 [N, K/256]`).
   - `HINT4L` (`L4G16`): `codes` (`U8 [N, K/2]`), `mscales` (`U64 [N, K/256]`).
   - `HINT4-G8` (`L4G8`): `codes` (`U8 [N, K/2]`), `mscales` (`U64 [N, K/128]`).
   - `HINT4-G16B` (`L4G16B`): `codes` (`U8 [N, K/2]`), `mscales` (`U64 [N, K/256]`), `mbiases` (`U32 [N, K/256]`).
   - `HINT4XL` (`L4G16-M8`): `codes` (`U8 [N, K/2]`), `mscales` (`U8 [N, K/16]`).
3. **Record alignment:** `logical_bytes` is the end of the last segment; `record_bytes = align_up(logical_bytes,
   record_align)` where `record_align` defaults to `16384` (configurable down to `4096`, must be a positive multiple of
   `4096`). Tail bytes `[logical_bytes, record_bytes)` are strictly `0x00`. Because `data_start`, `tensor_offset`, and
   `record_bytes` are aligned, **every `(layer, expert)` record loads in one single zero-copy `F_NOCACHE` or `O_DIRECT`
   `io_uring` read**.
4. **Separate resident `.scales`:** Compact `F32` scales (`<prefix>.layers.{L}.mlp.switch_mlp.<proj>[.g<G>].scales`,
   `[E, N, K/b]` or `[E, N]` for `HINT8-RF`) are stored as separate 16 KiB-aligned tensors **after** `packed_experts` in
   `model-layer-LL.safetensors`. Engines upload all layers' `.scales` once at startup into resident VRAM/Unified RAM
   while streaming only `packed_experts`.
5. **Self-describing schema (`packed_record_schema`):** Each routed shard's `__metadata__["packed_record_schema"]` JSON
   names `version` (`2`), `format` (`"hint-packed-streaming-v2"`), `layer`, `tensor`, `num_experts`, `record_align`,
   `segment_align`, `logical_bytes`, `record_bytes`, `scales_separate`, `segments` (each with `projection`, `component`,
   `format`, `hint_format`, `dtype`, `shape`, `offset`, `length`), and `scales` (multi-group layers wrap per-group
   objects in `"groups": [...]`). Zero-libc C/Zig/ASM loaders parse and stream any model with no hard-coded shapes.

### `config.json` v2 marker (backward compatible)

A v2 pack stamps `"version": 2` and a `"streaming"` object inside its existing HINT marker (`quantization_config` when
`quant_method == "hint"`, `hint8_quant`, or `hint4l_quant`), written last so the pack is complete only once `config.json`
exists:

```json
"version": 2,
"streaming": {
  "format": "hint-packed-streaming-v2",
  "page_bytes": 16384,
  "record_align": 16384,
  "segment_align": 64,
  "shard_layout": "per_layer",
  "scales_separate": true,
  "pad_prefix": "__pad__.",
  "packed_record_schema": {
    "uniform": true,
    "layouts": [ ... ]
  }
}
```

v1 packs (`version: 1` or absent `version` and no `streaming` block) remain 100% unchanged.

### Refusal rules

A v2 validator (`tools/quantize/tests/v2_check.py`) and the MLX-free Zig pack reader (`src/pack/streaming_v2.zig`
`StreamingPack.open`) refuse by name:

- Missing or non-`2` `version`, missing or malformed `streaming` block, or invalid `record_align` (`< 4096` or not a
  multiple of `4096`).
- Any repacked v2 shard (routed or emitted `"resident"`) whose `data_start` is not a multiple of `16384`, or any
  `packed_experts` / `.scales` tensor or expert record whose file offset is not aligned to `page_bytes` / `record_align`.
- Missing or invalid `__metadata__["packed_record_schema"]` on a routed shard, or tensor/schema mismatch.
- Mixed v1/v2 shards: any shard stamped with `hint_version != "2"`, any routed shard (`model-[mtp-]layer-LL.safetensors`)
  missing `"hint_version": "2"` / `"hint_layout": "packed_streaming"`, or any unstamped/resident shard containing a
  routed expert tensor. (Preserved pure non-expert shards with zero routed experts and no `hint_version` stamp are valid.)
- Non-zero bytes in any `__pad__.` tensor or in intra-record / tail padding `[logical_bytes, record_bytes)`.
- Any data gap in any shard, any `__pad__.` tensor included in `metadata.total_size`, or any routed expert tensor
  present in a resident or preserved non-expert shard.

### Tooling and Zig API

- **Repack v1 → v2:** `tools/quantize/repack_hint_v2.py --in <v1_pack> --out <v2_pack> [--record-align 16384] [--trunk-per-layer] [--verify]` (and `--check` for read-only validation).
- **Direct quantization to v2:** `tools/quantize/quantize_hint4l.py --format-version 2 [--record-align 16384] ...` (default `--format-version 1`).
- **MLX-free Zig reader/writer (`src/pack/streaming_v2.zig`):** `parseStreaming`, `parsePackedRecordSchemas`,
  `StreamingPack.open` / `.deinit` / `.expertSpan(layer, expert)` / `.expertSpanGroup(layer, group, expert)`,
  `writeShardAligned`, `writeStreamingLayerShard`, and `writeStreamingResidentShard`.
