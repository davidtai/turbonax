# HINT v2: one table-free format family for 2, 3, 4, 5 and 6 bits

[Documentation](../README.md) · [HINT8](hint8.md) · [HINT4](hint4.md) · [HINT4 v2](hint4-v2.md) · [Quantizer](../../tools/quantize/README.md)

Status: `HINT4 v2` is locked, and [its own page](hint4-v2.md) holds its specification and measurements. `HINT2 v2`,
`HINT3 v2`, `HINT5 v2` and `HINT6 v2` are candidates ([#292](https://github.com/davidtai/turbonax/issues/292)): the
quantizer writes them, no serving kernel reads them yet, and their parameters can still change before Gate 2.

## Summary

All five widths use the same three parts:

- A code of 2, 3, 4, 5 or 6 bits per weight. A formula turns the code into a signed `int8` level. There is no lookup table.
- A per-group selector byte/field: `HINT3–HINT6 v2` use one `U8` selector per group of 16 weights (`16s × 16d`,
  `16 B` per 256 weights); `HINT2 v2` uses a 5-bit split-plane selector per group of 8 weights (`4s × 8d`, `20 B` per
  256 weights: `16 B` low nibbles + `4 B` `u32` top shift bit).
- One `f32` scale per block of 256 weights, after the `H256` rotation (`B256F`, see [hint8.md](hint8.md)).

Every decoded level is an integer in `[−127, 127]`. So a weight of any width decodes without loss to a `HINT8` weight
with the same block scales, and packs of different widths (including mixed-width packs such as `HINT4/2`, `HINT5+HINT3`,
and `HINT6+HINT4`) can be compared on the existing `HINT8` kernels. PLE n-gram tables stay at `HINT4 v2` (`76 B/row`)
across all widths because they are disk-streamed.

| Format | Group / Selector | Bits per weight | Bytes per 256 weights: codes + selectors + scale | Status |
|---|---|---:|---:|---|
| `HINT2 v2` | `G8` `4s × 8d` (`5b`/8w) | 2.750 | 64 + 20 + 4 = 88 | Candidate |
| `HINT3 v2` | `G16` `16s × 16d` (`8b`/16w) | 3.625 | 96 + 16 + 4 = 116 | Candidate |
| `HINT4 v2` | `G16` `16s × 16d` (`8b`/16w) | 4.625 | 128 + 16 + 4 = 148 | Locked |
| `HINT5 v2` | `G16` `16s × 16d` (`8b`/16w) | 5.625 | 160 + 16 + 4 = 180 | Candidate |
| `HINT6 v2` | `G16` `16s × 16d` (`8b`/16w) | 6.625 | 192 + 16 + 4 = 212 | Candidate |

## Names

| Format | `format` | `layout` | Table name |
|---|---|---|---|
| `HINT2 v2` | `hint2v2-g8-m5` | `L2G8M5-H256-B256F-V2` | `halfbits-w2-s1792-o1536-ns4-nd8-b3-d44-abs` |
| `HINT3 v2` | `hint3v2-g16-m8` | `L3G16M8-H256-B256F-V2` | `halfbits-w3-s672-o320-ns16-nd16-b10-d26-abs` |
| `HINT4 v2` | `hint4v2-g16-m8` | `L4G16M8-H256-B256F-V2` | `halfbits-s384-o192-ns16-nd16-b13-d18-abs` |
| `HINT5 v2` | `hint5v2-g16-m8` | `L5G16M8-H256-B256F-V2` | `halfbits-w5-s212-o80-ns16-nd16-b17-d12-abs` |
| `HINT6 v2` | `hint6v2-g16-m8` | `L6G16M8-H256-B256F-V2` | `halfbits-w6-s104-o40-ns16-nd16-b18-d08-abs` |

The table name holds every parameter of the formula. The 4-bit name has no `-w4`, because it is older than the family.
`parse` in `tools/quantize/formats/formula_lut.py` refuses `-w4` and every other name that is not in this exact form.

## Decoding

A code `c` of `B` bits holds a sign in its top bit (1 is negative) and a magnitude `t` in the other `B − 1` bits. The
formula builds the bit pattern of an IEEE half-precision number from them:

```
t      = c & ((1 << (B - 1)) - 1)
bits16 = (t * step + off) | ((c >> (B - 1)) << 15)
h      = float(half_from_bits(uint16(bits16)))
```

For `HINT3–HINT6 v2` (`G16`, `ns = 16`, `nd = 16`), each selector byte `sel` holds `m = sel & 15` and `k = sel >> 4`.
For `HINT2 v2` (`G8`, `ns = 4`, `nd = 8`), each 5-bit selector `sel` holds `m = sel & 3` and `k = sel >> 2`:

```
s = float(m + b) * k_scale
d = fma(float(k), 2.0f * k_shift, -float(nd - 1) * k_shift)
q = int8(rint(fma(h, s, d)))
```

The weight in the rotated basis is `q` times the f32 scale of its 256-weight block.

| Format | `ns × nd` | `step` | `off` | `b` | `k_scale` | `k_shift` |
|---|---|---:|---:|---:|---|---|
| `HINT2 v2` | `4 × 8` (`G8`) | 1792 | 1536 | 3 | `0x1.77b426p+15f` | `0x1.623c24p+2f` |
| `HINT3 v2` | `16 × 16` (`G16`) | 672 | 320 | 10 | `0x1.9225a0p+14f` | `0x1.be8cfap+0f` |
| `HINT4 v2` | `16 × 16` (`G16`) | 384 | 192 | 13 | `0x1.0f06b0p+14f` | `0x1.4a1c1ep+0f` |
| `HINT5 v2` | `16 × 16` (`G16`) | 212 | 80 | 17 | `0x1.7e9caap+13f` | `0x1.cfb9c8p-1f` |
| `HINT6 v2` | `16 × 16` (`G16`) | 104 | 40 | 18 | `0x1.7f7e50p+13f` | `0x1.4099bap-1f` |

`HINT2 v2`'s magnitudes (`0x0600` = `1.5 × 2^-14`, `0x0D00` = `5.0 × 2^-14`) are both normal IEEE `half` values
(`exp ∈ {1, 3}`, ratio `0.3000` exact, matching 4-level Gaussian Lloyd-Max `0.2998`), so `HINT2` is immune to
denormal flush-to-zero (`FTZ`) modes on any GPU.

A decoder must use these hex constants as they are. Computing them again at run time can give a different last bit.

Four properties hold for all selectors and all codes of each width:

- **No clamp.** The value before `rint` stays within ±126.8.
- **No duplicate levels.** Each selector gives `2^B` different int8 levels.
- **The same level in f64 and f32.** The quantizer computes levels in f64 and a kernel computes them in f32. No value lies
  close enough to a half-integer for the two to round apart. The table below gives the smallest distance.
- **Negative zero.** `rint` returns −0.0 for a few pairs at 3–6 bits (0 pairs for `HINT2`). A path that keeps the level
  as a float must convert it through `int` (or add `+0.0f` under `-fno-fast-math`) so that zero is `+0.0`. A path that
  stores `int8` needs nothing.

| Format | Pairs | Smallest distance from a half-integer | Pairs that round to −0.0 |
|---|---:|---:|---:|
| `HINT2 v2` | 128 | 7.14e-3 | 0 |
| `HINT3 v2` | 2,048 | 7.30e-4 | 9 |
| `HINT4 v2` | 4,096 | 2.59e-4 | 16 |
| `HINT5 v2` | 8,192 | 3.52e-4 | 36 |
| `HINT6 v2` | 16,384 | 2.47e-4 | 75 |

There is no 7-bit member. 128 levels do not fit in `[−127, 127]` at the smaller scales without duplicates.

## Code packing (`b256-plane`) and selector packing

Each block of 256 weights takes `32 × B` bytes of codes. The low bits of all codes come first (the low plane), then the
other bits (the high plane). There is no padding, and no field crosses a byte.

| Format | Low plane | High plane | Selectors (`mscales` / 256 weights) |
|---|---|---|---|
| `HINT2 v2` | bytes 0–63: whole 2-bit code, 2-bit fields | none | `20 B`: bytes 0–15 (`32 × 4b` low nibbles, even low / odd high) + bytes 16–19 (`32 × 1b` top shift bit, `u32` LE) |
| `HINT3 v2` | bytes 0–63: code bits 0–1, 2-bit fields | bytes 64–95: code bit 2 (the sign), 1-bit fields | `16 B`: `16 × u8` |
| `HINT4 v2` | bytes 0–127: whole 4-bit code, 4-bit fields | none | `16 B`: `16 × u8` |
| `HINT5 v2` | bytes 0–127: code bits 0–3, 4-bit fields | bytes 128–159: code bit 4 (the sign), 1-bit fields | `16 B`: `16 × u8` |
| `HINT6 v2` | bytes 0–127: code bits 0–3, 4-bit fields | bytes 128–191: code bits 4–5 (bit 5 is the sign), 2-bit fields | `16 B`: `16 × u8` |

The order inside a plane depends only on the size of the field. `g` is the group (0–15) and `w0`–`w15` are its weights.
The first weight named is in the lowest bits of the byte.

| Field | Bytes per group | Byte offsets in the plane and the weights in each byte |
|---|---:|---|
| 4 bits | 8 | `8g + i`: `w(2i)`, `w(2i+1)`, for `i` = 0–7 |
| 2 bits | 4 | `4g`: `w0`–`w3`; `4g + 1`: `w8`–`w11`; `4g + 2`: `w4`–`w7`; `4g + 3`: `w12`–`w15` |
| 1 bit | 2 | `2g`: `w0`–`w7`; `2g + 1`: `w8`–`w15` |

In the 2-bit field the two middle bytes are swapped on purpose. Read as a little-endian 32-bit word, the bits of `w0`–`w7`
and of `w8`–`w15` then lie in alternating bytes, so a kernel that decodes 8 weights at a time needs no extra step.

For 4 bits this is the packing of the locked `HINT4 v2` format, byte for byte.

## Tensors and SSD-streaming compatibility

Let `M_B = 20` for `HINT2 v2` (`G8`, 5-bit split-plane selectors) and `M_B = 16` for `HINT3–HINT6 v2` (`G16`, 8-bit
selectors):

| Tensor | Expert bank `[E, N, K]` | Trunk linear `[N, K]` |
|---|---|---|
| `weight` | `U8 [E, N, K × B / 8]` | `U8 [N, K × B / 8]` |
| `mscales` | `U8 [E, N, (K / 256) × M_B]` | `U8 [N, (K / 256) × M_B]` |
| `scales` | `F32 [E, N, K / 256]` | `F32 [K / 256, N]` |

`K` is a multiple of 256. Every `mscales` tensor in the model — both 3-D routed experts and 2-D trunk/shared-expert
linears — is stored **row-major per output row** (`[..., N, (K / 256) × M_B]`), eliminating load-time transposes and
allowing one `UnpackG16` and `SharedDecoder` layout across all scopes. Trunk `scales` remain block-major
`F32 [K / 256, N]`, matching `HINT8`.

**SSD-streaming invariants (zero load-time transpose, exact page-multiple expert strides):**

- Every routed expert tensor keeps expert index `E` on axis 0, uses a single code tensor (`b256-plane`) and a single
  selector tensor (`mscales`), and requires zero host-side transposing or repacking on load (`identity` disk-to-memory
  mapping).
- For Qwen4-35B-A3B (`H = 2048`, `I_moe = 512`), every single routed expert's `weight`, `mscales`, and `scales` slice
  is an exact multiple of both 4 KiB NVMe sectors and 16 KiB Apple Silicon pages:

| Format | `down_proj` (`[2048, 512]`) per expert: `weight` / `mscales` / `scales` | `gate_up_proj` (`[1024, 2048]`) per expert: `weight` / `mscales` / `scales` | PLE n-gram table |
|---|---|---|---|
| `HINT2 v2` | `256 KiB` / `80 KiB` / `16 KiB` (`16` / `5` / `1` × 16 KiB) | `512 KiB` / `160 KiB` / `32 KiB` (`32` / `10` / `2` × 16 KiB) | `HINT4 v2` (`76 B/row`, `mmap`/`pread`) |
| `HINT3 v2` | `384 KiB` / `64 KiB` / `16 KiB` (`24` / `4` / `1` × 16 KiB) | `768 KiB` / `128 KiB` / `32 KiB` (`48` / `8` / `2` × 16 KiB) | `HINT4 v2` (`76 B/row`) |
| `HINT4 v2` | `512 KiB` / `64 KiB` / `16 KiB` (`32` / `4` / `1` × 16 KiB) | `1,024 KiB` / `128 KiB` / `32 KiB` (`64` / `8` / `2` × 16 KiB) | `HINT4 v2` (`76 B/row`) |
| `HINT5 v2` | `640 KiB` / `64 KiB` / `16 KiB` (`40` / `4` / `1` × 16 KiB) | `1,280 KiB` / `128 KiB` / `32 KiB` (`80` / `8` / `2` × 16 KiB) | `HINT4 v2` (`76 B/row`) |
| `HINT6 v2` | `768 KiB` / `64 KiB` / `16 KiB` (`48` / `4` / `1` × 16 KiB) | `1,536 KiB` / `128 KiB` / `32 KiB` (`96` / `8` / `2` × 16 KiB) | `HINT4 v2` (`76 B/row`) |

## Pack metadata

**A record names a format if and only if the weights are stored in it.** One function writes the format records of
`config.json` for every tool: `write_format_records` in `tools/quantize/format_records.py`. It is told the formats and
checks them against the names, dtypes and shapes in the finished files. A mismatch stops the tool.

The scopes are `experts` (the routed experts), `trunk` and the MTP head. Tensors under `mtp.` count for the MTP head only;
their record is `hint4l_quant.mtp_splice`.

- `hint_v2.<scope>`: `bits`, `format`, `layout`, `packing` (`b256-plane`), `table`, `k_scale_hex`,
  `k_shift_hex`, `levels` (the `ns × nd` by `2^B` int8 levels), `tensors`, `tool_commit`, `rounding`, `hessians`,
  `relative_h_error`, and `kept`.
- **Uniform scopes:** `hint4l_quant.expert_format` / `expert_layout` match `hint_v2.experts.format` and `layout`
  (`L{B}G16M8-H256-B256F-V2` for `3..6`-bit, `L2G8M5-H256-B256F-V2` for `2`-bit). `hint4l_quant.trunk_format` /
  `trunk_layout` match `hint_v2.trunk.format` and `layout` (**`L{B}G16M8-H256-B256F-RM-V2`** for `3..6`-bit,
  **`L2G8M5-H256-B256F-RM-V2`** for `2`-bit, denoting row-major `[N, (K / 256) × M_B]` trunk `mscales`). Readers
  refuse any 2-D trunk pack carrying the legacy block-major layout ID (`L{B}G16M8-H256-B256F-V2` /
  `L2G8M5-H256-B256F-V2`) by name instead of reading selectors transposed.
- **Mixed expert projections (`--down-bits != --bits`, `3..6`-bit `G16M8` widths only):** `hint_v2.experts` records the
  primary (`gate_up_proj`) width plus a `down_proj` sub-record (`bits`, `format`, `layout`, `packing`, `table`,
  `k_scale_hex`, `k_shift_hex`, `levels`, `tensors` matching all and only `*.down_proj` expert banks). Packed mixed
  expert packs set `hint4l_quant.expert_format = "hint{B}+down{D}v2-g16-m8"` and
  `expert_layout = "L{B}+D{D}G16M8-H256-B256F-V2"` so readers that only support uniform experts fail closed. Mixing
  2-bit (`G8M5`) with `3..6`-bit (`G16M8`) via `--down-bits` is refused.
- **`hint4_v2`:** present if and only if all routed experts are stored as `hint4v2-g16-m8` (see the
  [HINT4 v2 page](hint4-v2.md#pack-metadata-and-fail-closed-dispatch)). New packs have it beside `hint_v2.experts`. In
  older packs it can stand alone, and it is enough.
- **Expert layers in different formats:** `hint4l_quant.mixed_layers` maps each format that is not `expert_format` to its
  list of layers, for example `{"hint8": [0, 1]}`. A pack with such layers and no list, or with a wrong list, is refused.
- **`hint4l_quant.counts`:** `expert_packed`, `expert_hint8`, `trunk_packed`, `trunk_hint8` and `skipped`, counted from the
  files.

**Weights unpacked to HINT8** (`expand`, `build --emit-as-hint8`) are HINT8, and their `hint4l_quant` format says so. The
record of their packed form moves to `decoded_from.<scope>`, with its table, Hessians and errors. `pack` names the pack
that was expanded. No engine reads `decoded_from`. `decoded_from.ple_ngram` is the same for an expanded n-gram table.

**Older packs.** Tools before `format_records.py` kept `hint_v2.<scope>` or `hint4_v2` beside HINT8 weights and marked them
with `emit_as_hint8: true`, `expanded_from`, `expanded_scopes` or `ple_ngram_expanded_from`. `hint_v2.py restate` writes
such a `config.json` again and leaves the weights alone; `restate --check` only says what is not true. A record beside HINT8
weights without one of these marks is refused: nothing says where the weights came from.

**What the files cannot show.** `hint4v2-g16-m8`, `hint4l-g16-m8` (HINT4XL) and `hint4l-g16-m6` store an expert bank with
the same dtypes and shapes, and so do the n-gram rows of HINT4 v2 and HINT4XL. Every code is valid in each of their tables.
So their format comes only from the tool that built them or from the record, and a wrong one cannot be found or repaired.

A reader must refuse an unknown table name, any scope record (or `down_proj` sub-record) whose `bits`, `format`,
`layout`, `packing`, `table`, `levels`, and `tensors` disagree, any `down_proj` sub-record outside `experts` or with
`down_bits == bits` or mismatched `*.down_proj` tensor membership, or a `hint4l_quant` format that disagrees with the
scope's expected uniform or mixed (`hint{B}+down{D}v2-*`) marker. That includes a `hint_v2` or `hint4_v2` record beside
`hint8`.

## Accuracy so far

### 1. Synthetic `H256`-rotated Gaussian shootout (`HINT2–HINT6`, `HINT8`, and alternatives)

All numbers below are reproduced directly by `python3 -I tools/quantize/hint_v2_shootout.py` on `N = 512` blocks of 256
`N(0, 1)` weights (seed 292) rotated by exact orthonormal `H256`, using RTN `B256F` outer-scale refit before GPTQ
(starred values are the 2,048-block `block_max`-scaled-with-refinement numbers from
[#292](https://github.com/davidtai/turbonax/issues/292)). `I8-MUL1` trellis is a separate integer-only trellis prototype
in `tools/quantize/formats/trellis.py` (`L = 10`, storage `bpw = rate + 0.1875` with `u16` seeds and `f32` scales; not
part of `hint_v2.py`). They compare the formats cleanly on rotated weights; real model quality is measured via 3-text
KLD and GPQA Diamond.

![HINT v2 Family H256-Rotated Synthetic SQNR Shootout](assets/hint-v2-family-sqnr-shootout.png)

| Format | Group / Selector | Bits / weight | `H256` SQNR (dB) | Zero LUT? | Notes |
|---|---|---:|---:|---|---|
| `HINT2` *(G16 alt)* | `G16` `16s × 16d` | `2.625` | `11.87` | Yes | Evaluated only; not canonical |
| `HINT2` *(G8 4b alt)* | `G8` `4s × 4d` (`u4`/8w) | `2.625` | `12.63` | Yes | `+0.76 dB` over `G16` at equal `2.625 bpw` |
| **`HINT2 v2`** *(canonical)* | **`G8` `4s × 8d` (`5b`/8w)** | **`2.750`** | **`13.29`** | **Yes** | **`+1.42 dB` over `G16`; subnormal-free (`exp ∈ {1,3}`), 0 `-0.0` pairs** |
| `I8-MUL1` Trellis *(prototype, `L=10`, `K=2.500`)* | `B256F` integer `MUL1` | `2.6875` | **`14.07`** | Yes | Separate prototype (`trellis.py`), `u16` seed + `f32` scale |
| `I8-MUL1` Trellis *(prototype, `L=10`, `K=2.625`)* | `B256F` integer `MUL1` | `2.8125` | **`14.75`** | Yes | Separate prototype (`trellis.py`), Viterbi encode |
| **`HINT3 v2`** *(candidate)* | `G16` `16s × 16d` | `3.625` | **`18.62`** (`18.69`*) | Yes | `b256-plane` (2+1), `8/8` unique levels |
| **`HINT4 v2`** *(locked, #268)* | `G16` `16s × 16d` | `4.625` | **`25.05`** (`25.19`*) | Yes | Beats `HINT4XL` 4 KB LUT (`24.86 dB`) with `0` LUT |
| **`HINT5 v2`** *(candidate)* | `G16` `16s × 16d` | `5.625` | **`31.22`** (`31.46`*) | Yes | `b256-plane` (4+1), `32/32` unique levels |
| **`HINT6 v2`** *(candidate)* | `G16` `16s × 16d` | `6.625` | **`37.14`** (`37.41`*) | Yes | `b256-plane` (4+2), `64/64` unique levels |
| `HINT8` *(reference)* | `B256F` `int8` | `8.125` | `43.16` (`43.24`*) | Yes | Ceiling for all `int8` NAX prefill formats |
| `Affine-2` (`G16`, `fp16` `s+z`) | `G16` affine | `4.000` | `9.72` | Yes | Reference |
| `Affine-3` (`G64`, `fp16` `s+z`) | `G64` affine | `3.500` | `14.34` | Yes | `-4.28 dB` behind `HINT3 v2` |
| `MXFP4` (`E2M1`, `G32`) | `G32` `E8M0` | `4.250` | `18.78` | Yes | `-6.27 dB` behind `HINT4 v2` |
| `Affine-4` (`G64` / `G32`) | `G64` / `G32` affine | `4.500` / `5.000` | `20.96` / `22.15` | Yes | `-4.09` / `-2.90 dB` behind `HINT4 v2` |
| `HINT4L` *(reference)* | `G16` `1 KB` SMEM LUT | `4.375` | `23.26` | No (LUT) | `-1.79 dB` behind `HINT4 v2` |
| `HINT4XL` *(reference)* | `G16` `4 KB` LUT | `4.625` | `24.86` | No (LUT) | `-0.19 dB` behind `HINT4 v2` |

*\*2,048-block `block_max`-scaled-with-refinement SQNR reported in [#292](https://github.com/davidtai/turbonax/issues/292) (including `HINT8`).*

### 2. Why `HINT3–HINT6` stay on `G16 16s × 16d` while `HINT2` uses `G8 4s × 8d`

At the exact same `+0.500 bpw` selector budget (`16 B` selectors per 256 weights), comparing `G16 16s × 16d` (`u8`/16w)
against `G8 4s × 4d` (`u4`/8w) on `H256`-rotated blocks with `B256F` refit (`tools/quantize/hint_v2_shootout.py`) shows a
clean crossover:

| Width | Effective `bpw` | `G16 16s × 16d` | `G8 4s × 4d` (same `bpw`) | Δ (`G8 − G16`) | Winner |
|---|---:|---:|---:|---:|---|
| **`HINT2`** | `2.625` | `11.87 dB` | **`12.63 dB`** | **`+0.76 dB`** | **`G8`** (`13.29 dB` canonical `4s×8d` at `2.750b`) |
| **`HINT3`** | `3.625` | **`18.62 dB`** | `18.57 dB` | `-0.05 dB` | **`G16 16s × 16d`** (also beats `32s×8d` `18.41` & `8s×32d` `18.57`) |
| **`HINT4`** | `4.625` | **`25.05 dB`** | `24.59 dB` | `-0.46 dB` | **`G16 16s × 16d`** (locked) |
| **`HINT5`** | `5.625` | **`31.22 dB`** | `30.29 dB` | `-0.93 dB` | **`G16 16s × 16d`** |
| **`HINT6`** | `6.625` | **`37.14 dB`** | `36.57 dB` | `-0.57 dB` | **`G16 16s × 16d`** |

At 3–6 bits, code quantization is fine enough that `16s × 16d`'s finer scale/shift resolution beats shrinking groups to
`G8` — while keeping byte-aligned `u8` selectors and half the selector ALU (`1` setup per 16 weights). At 2 bits
(`HINT2`), 4-level code noise dominates, so canonical `G8 4s × 8d` (`2.750 bpw`, `13.29 dB`) outperforms `G16`,
`5-level` (`5^8` `13.18 dB`, `3-in-7` `13.23 dB`), `6-level` (`6^8` `11.40 dB`), 2D 32-point optimal k-means LUT
(`12.51–12.85 dB`), and `D4` lattice (`12.23–13.21 dB`) while keeping single 2-bit-plane codes (`64 B/256w`), zero LUT,
and exact 16 KiB SSD page alignment. Only the separate `I8-MUL1` trellis
prototype (`trellis.py`, `14.07 dB` at `2.6875 bpw`, `14.75 dB` at `2.8125 bpw`) scores higher below 3 bits, trading
Viterbi encoding + trellis decoding.

## Measured M5 Ultra cold-DRAM decode & verify speed (`HINT3–HINT6`)

Measured on Apple M5 Ultra with the 12-arm balanced `PairedGate` microbenchmark (`480` cold-DRAM banks × `[1024, 2048]`,
`n = 12` balanced build-order processes, disjoint `HINT4 v2` control within `±0.02%`, `36/36` Metal 4.0 AIR checks clean
with `alloca = 0`, `sfu = 0`, `outl = 0`, `0-ULP` bit-exact across all `30,720` `(selector, code)` pairs; `vs HINT4 v2`
percentages are exact `PairedGate` ratios before rounding `µs` to one decimal):

![HINT3–HINT6 v2 Apple M5 Ultra Cold-DRAM Decode & Verify Speed](assets/hint-v2-family-m5ultra-speed.png)

| Format (`b256-plane`) | `bpw` | `M = 1` Latency | `M = 1` DRAM BW | `M = 1` vs `HINT4 v2` | `M = 4` vs `HINT4 v2` | `M = 8` vs `HINT4 v2` | `M = 1 / 4 / 8` vs `HINT4L` |
|---|---:|---:|---:|---:|---:|---:|---|
| **`HINT3 v2`** (2+1) | `3.625` | **`507.6 µs`** | `898.6 GB/s` | **`-17.96%`** | **`-2.21%`** | **`-0.23%`** | **`-41.1%` / `-32.6%` / `-19.4%`** |
| **`HINT4 v2`** *(locked)* | `4.625` | **`618.8 µs`** | `940.5 GB/s` | `0.00%` (ctrl `+0.00%`) | `0.00%` (ctrl `-0.01%`) | `0.00%` (ctrl `+0.02%`) | **`-28.2%` / `-31.1%` / `-19.2%`** |
| **`HINT5 v2`** (4+1) | `5.625` | **`768.0 µs`** | `921.6 GB/s` | `+24.11%` | **`-0.35%`** | **`+0.88%`** | **`-10.8%` / `-31.3%` / `-18.5%`** |
| **`HINT6 v2`** (4+2) | `6.625` | **`882.4 µs`** | `944.7 GB/s` | `+42.61%` | **`-0.27%`** | **`+1.01%`** | `+2.4%` / **`-31.2%` / `-18.4%`** |
| `HINT8` *(ref)* | `8.125` | `1,089.8 µs` | `938.1 GB/s` | `+76.13%` | `-1.15%` | `+0.13%` | `+26.5%` / `-31.8%` / `-19.1%` |
| `HINT4L` *(ref, SMEM LUT)* | `4.375` | `861.4 µs` | `639.1 GB/s` | `+39.21%` | `+45.03%` | `+23.72%` | `0.0%` / `0.0%` / `0.0%` |

Head-to-head layout pairs (`0-ULP` same-buffer, negative = `b256-plane` faster):

| Layout Pair | `M = 1` | `M = 4` | `M = 8` | Verdict |
|---|---:|---:|---:|---|
| `HINT3`: `b256-plane` vs contiguous 48b (`3×u16`) | `-0.05%` | **`-1.05%`** | **`-0.62%`** | **`b256-plane` wins** |
| `HINT5`: `b256-plane` vs contiguous 80b (`5×u16`) | `-0.17%` | **`-4.46%`** | **`-2.44%`** | **`b256-plane` wins** |
| `HINT6`: `b256-plane` vs contiguous 96b (`3×u32`) | `-0.00%` | **`-1.47%`** | **`-0.32%`** | **`b256-plane` wins** |
| `HINT5`: `b256-plane` vs 2-tensor (`w_lo + w_hi`) | `+0.10%` | `+1.03%` | `+0.27%` | Single-tensor ties within noise |
| `HINT5`: `u4bcast` vs `b256-plane` | `+16.34%` | `+2.57%` | `+4.55%` | `u4bcast` eliminated |

Model-level KLD and GPQA Diamond are measured for `HINT4 v2` ([results](hint4-v2.md#measured-quality--m5-ultra-benchmarks)).
Full 3-text KLD runs for `HINT2`, `HINT3`, `HINT5`, `HINT6`, and mixed-width `HINT4/2`, `HINT5+HINT3`, and
`HINT6+HINT4` arms against `oQ4e` are tracked in [#292](https://github.com/davidtai/turbonax/issues/292) and decide
which widths advance to serving kernels.

## Quantizer and tests

`tools/quantize/hint_v2.py` has four commands. All take `--bits 2|3|4|5|6` and `--scope experts|trunk|all`. `build` also
takes optional `--trunk-bits 2|3|4|5|6` (independent width for 2D trunk linears when `--scope` includes `trunk`) and
`--down-bits 2|3|4|5|6` (independent width for routed expert `*.down_proj` banks when `--scope` includes `experts`),
enabling one-pass mixed-width packs such as:

- `HINT4-E2-P4` (`HINT4 v2` trunk + `HINT2 v2` routed experts, keeping `HINT4 v2` engrams): `--scope all --bits 2 --trunk-bits 4`
- `HINT5-E3-P4` (`HINT5` trunk + `HINT3` routed experts): `--scope all --bits 3 --trunk-bits 5`
- `HINT6-E4-P4` (`HINT6` trunk + `HINT4 v2` routed experts): `--scope all --bits 4 --trunk-bits 6`
- `HINT5` `down_proj` + `HINT3` `gate_up_proj`: `--scope experts --bits 3 --down-bits 5` (`hint3+down5v2-g16-m8`)
- `HINT6` `down_proj` + `HINT4 v2` `gate_up_proj`: `--scope experts --bits 4 --down-bits 6` (`hint4+down6v2-g16-m8`)

`expand` and `check` accept the same optional `--trunk-bits` and `--down-bits` flags to verify the recorded widths
(failing closed if passed when `--scope` excludes that part).

| Command | What it does |
|---|---|
| `probe` | Rounds a sample of the tensors and reports their Hessian-weighted error against `HINT4L` |
| `build` | Rounds the scope with GPTQ and writes a pack; every other tensor keeps the bytes of the base pack. With `--emit-as-hint8` it writes the decoded HINT8 weights instead of the packed ones |
| `expand` | Decodes a pack to HINT8 without loss, to measure its quality on the HINT8 kernels |
| `check` | Compares a pack with its base, and an expanded pack with its source; refuses a pack whose records are not true |
| `restate` | Writes the format records of `config.json` again from the files, for a pack of an older tool or after an edit by hand |

| Test | What it checks |
|---|---|
| `tools/quantize/tests/hint36_format_test.py` | No GPU: this page's names, constants, levels, bit positions and record checks; `expand` and `check` on hand-made packs |
| `tools/quantize/tests/hint36_v2_test.py` | On the GPU: the rounding at each width, GPU packing against CPU packing, and the four commands end to end |
