# HINT v2: one table-free format family for 3, 4, 5 and 6 bits

[Documentation](../README.md) · [HINT8](hint8.md) · [HINT4](hint4.md) · [HINT4 v2](hint4-v2.md) · [Quantizer](../../tools/quantize/README.md)

Status: `HINT4 v2` is locked, and [its own page](hint4-v2.md) holds its specification and measurements. `HINT3 v2`,
`HINT5 v2` and `HINT6 v2` are candidates ([#292](https://github.com/davidtai/turbonax/issues/292)): the quantizer writes
them, no serving kernel reads them, and their parameters can still change.

## Summary

All four widths use the same three parts:

- A code of 3, 4, 5 or 6 bits per weight. A formula turns the code into a level. There is no lookup table.
- One selector byte per group of 16 weights. It picks one of 16 scales and one of 16 shifts (`16s × 16d`).
- One f32 scale per block of 256 weights, after the H256 rotation (`B256F`, see [hint8.md](hint8.md)).

Every decoded level is an integer in [−127, 127]. So a weight of any width decodes without loss to a HINT8 weight with the
same block scales, and packs of different widths can be compared on the existing HINT8 kernels.

| Format | Bits per weight | Bytes per 256 weights: codes + selectors + scale | Status |
|---|---:|---:|---|
| `HINT3 v2` | 3.625 | 96 + 16 + 4 = 116 | Candidate |
| `HINT4 v2` | 4.625 | 128 + 16 + 4 = 148 | Locked |
| `HINT5 v2` | 5.625 | 160 + 16 + 4 = 180 | Candidate |
| `HINT6 v2` | 6.625 | 192 + 16 + 4 = 212 | Candidate |

## Names

| Format | `format` | `layout` | Table name |
|---|---|---|---|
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

The selector byte `sel` holds the scale index `m` in its low half and the shift index `k` in its high half:

```
m = sel & 15
k = sel >> 4

s = float(m + b) * k_scale
d = fma(float(k), 2.0f * k_shift, -15.0f * k_shift)
q = int8(rint(fma(h, s, d)))
```

The weight in the rotated basis is `q` times the f32 scale of its 256-weight block.

| Format | `step` | `off` | `b` | `k_scale` | `k_shift` |
|---|---:|---:|---:|---|---|
| `HINT3 v2` | 672 | 320 | 10 | `0x1.9225a0p+14f` | `0x1.be8cfap+0f` |
| `HINT4 v2` | 384 | 192 | 13 | `0x1.0f06b0p+14f` | `0x1.4a1c1ep+0f` |
| `HINT5 v2` | 212 | 80 | 17 | `0x1.7e9caap+13f` | `0x1.cfb9c8p-1f` |
| `HINT6 v2` | 104 | 40 | 18 | `0x1.7f7e50p+13f` | `0x1.4099bap-1f` |

A decoder must use these hex constants as they are. Computing them again at run time can give a different last bit.

Four properties hold for all 256 selectors and all codes of each width:

- **No clamp.** The value before `rint` stays within ±126.8.
- **No duplicate levels.** Each selector gives 2^B different int8 levels.
- **The same level in f64 and f32.** The quantizer computes levels in f64 and a kernel computes them in f32. No value lies
  close enough to a half-integer for the two to round apart. The table below gives the smallest distance.
- **Negative zero.** `rint` returns −0.0 for a few pairs. A path that keeps the level as a float must convert it through
  `int` first, so that zero is +0.0. A path that stores int8 needs nothing.

| Format | Pairs | Smallest distance from a half-integer | Pairs that round to −0.0 |
|---|---:|---:|---:|
| `HINT3 v2` | 2,048 | 7.30e-4 | 9 |
| `HINT4 v2` | 4,096 | 2.59e-4 | 16 |
| `HINT5 v2` | 8,192 | 3.52e-4 | 36 |
| `HINT6 v2` | 16,384 | 2.47e-4 | 75 |

There is no 7-bit member. 128 levels do not fit in [−127, 127] at the smaller scales without duplicates.

## Code packing (`b256-plane`)

Each block of 256 weights takes `32 × B` bytes. The low bits of all codes come first (the low plane), then the other bits
(the high plane). There is no padding, and no field crosses a byte.

| Format | Low plane | High plane |
|---|---|---|
| `HINT3 v2` | bytes 0–63: code bits 0–1, 2-bit fields | bytes 64–95: code bit 2 (the sign), 1-bit fields |
| `HINT4 v2` | bytes 0–127: the whole code, 4-bit fields | none |
| `HINT5 v2` | bytes 0–127: code bits 0–3, 4-bit fields | bytes 128–159: code bit 4 (the sign), 1-bit fields |
| `HINT6 v2` | bytes 0–127: code bits 0–3, 4-bit fields | bytes 128–191: code bits 4–5 (bit 5 is the sign), 2-bit fields |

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

## Tensors

| Tensor | Expert bank `[E, N, K]` | Trunk linear `[N, K]` |
|---|---|---|
| `weight` | `U8 [E, N, K × B / 8]` | `U8 [N, K × B / 8]` |
| `mscales` | `U8 [E, N, K / 16]` | `U8 [K / 16, N]` |
| `scales` | `F32 [E, N, K / 256]` | `F32 [K / 256, N]` |

`K` is a multiple of 256 on disk (served unified routed Stage-1 / fused-router decode & verify in `groups/nax_int8/src/moe_unified.zig` additionally require `K % 1024 == 0`). In a trunk linear the selectors and scales are stored group first, not row first, as the scales
of a HINT8 trunk are.

## Pack metadata

`tools/quantize/hint_v2.py` records each scope that it rounded, `experts` or `trunk`, in `config.json`:

- `hint_v2.<scope>`: `bits`, `format`, `layout`, `packing` (`b256-plane`), `table`, `k_scale_hex`, `k_shift_hex`, `levels` (the
  256 × 2^B int8 levels), the list of tensors, and how they were rounded.
- `hint4l_quant.expert_format` and `expert_layout`, or `trunk_format` and `trunk_layout`: the `format` and `layout` above.
- A pack with 4-bit experts also has the `hint4_v2` record of the [HINT4 v2 page](hint4-v2.md#pack-metadata-and-fail-closed-dispatch).

A pack that was decoded to HINT8, by `expand` or by `build --emit-as-hint8`, keeps the `hint_v2` record to show where its
weights come from. Its `emit_as_hint8` is then `true`, and the `hint4l_quant` formats say `hint8`. The weights are HINT8.

A reader must refuse a table name that it does not know, and a record whose `bits`, `format`, `layout`, `packing`, `table`
and `levels` do not agree with each other or with `hint4l_quant`.

## Accuracy so far

This table shows the signal-to-noise ratio on synthetic data: 2,048 blocks of Gaussian weights after the H256 rotation,
from [#292](https://github.com/davidtai/turbonax/issues/292). It compares the formulas. It does not show the quality of a model.

| Format | Bits per weight | Signal-to-noise ratio (dB) |
|---|---:|---:|
| `HINT3 v2` | 3.625 | 18.69 |
| `HINT4 v2` | 4.625 | 25.19 |
| `HINT5 v2` | 5.625 | 31.46 |
| `HINT6 v2` | 6.625 | 37.41 |
| `HINT8` | 8.125 | 43.24 |

Model quality is measured for `HINT4 v2` only ([results](hint4-v2.md#measured-quality--m5-ultra-benchmarks)). The runs for the
other widths, and the speed of their decoders, are open in #292. They decide which widths get serving kernels.

## Quantizer and tests

`tools/quantize/hint_v2.py` has four commands. All take `--bits 3|4|5|6` and `--scope experts|trunk|all`.

| Command | What it does |
|---|---|
| `probe` | Rounds a sample of the tensors and reports their Hessian-weighted error against `HINT4L` |
| `build` | Rounds the scope with GPTQ and writes a pack; every other tensor keeps the bytes of the base pack. With `--emit-as-hint8` it writes the decoded HINT8 weights instead of the packed ones |
| `expand` | Decodes a pack to HINT8 without loss, to measure its quality on the HINT8 kernels |
| `check` | Compares a pack with its base, and an expanded pack with its source |

| Test | What it checks |
|---|---|
| `tools/quantize/tests/hint36_format_test.py` | No GPU: this page's names, constants, levels, bit positions and record checks; `expand` and `check` on hand-made packs |
| `tools/quantize/tests/hint36_v2_test.py` | On the GPU: the rounding at each width, GPU packing against CPU packing, and the four commands end to end |
