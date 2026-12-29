# HINT4 v2: table-free 4-bit formula weight formats

[Documentation](../README.md) · [HINT8](hint8.md) · [HINT4](hint4.md) · [Expert kernels](../kernels/hint4-moe.md) · [Quantizer](../../tools/quantize/README.md)

Date: 2026-12-28. Status: **Draft (`#268`)** — two unified candidates (`4s x 4d` and `16s x 16d`) are evaluated below until full end-to-end server timing locks the final variant.

## Summary

HINT4 v2 replaces [HINT4](hint4.md)'s lookup tables (`HINT4_LUT_G16`, `HINT4_LUT_G16_M8`) with a small register-only formula built from the bit pattern of an IEEE-754 half-precision float plus a per-group scale and additive shift.

Like HINT4, every 4-bit code decodes to a signed `int8` level in `[−127, 127]` inside a 256-value `H256`-rotated block that shares one `f32` block scale (`B256F`, see [hint8.md](hint8.md)). Decoded blocks therefore match `HINT8` exactly: prefill keeps `int8 × int8 -> int32` NAX matrix math, decode/verify matches prefill bit for bit, and a single model mixes a `HINT8` trunk with HINT4 v2 routed experts and HINT4 v2 PLE n-gram tables using the same formula.

## Why a formula instead of a lookup table

In HINT4L and HINT4XL, decoding each weight requires an indexed gather from a 256-byte or 4,096-byte lookup table in threadgroup memory or constant cache. At decode and speculative-verify widths (`M = 1..16`), those table gathers and threadgroup memory footprints limit occupancy and stall the inner loop.

HINT4 v2 eliminates the lookup table completely:

- **Zero lookup table and zero Stage-1 threadgroup memory:** every 4-bit code maps directly to a non-uniform magnitude via one integer multiply-add reinterpreted as an IEEE `half`.
- **Per-group scale and shift in one FMA:** each 16-weight group carries a compact selector encoding a scale `m` and shift `k`, evaluated as `rint(fma(float(h), s, d))`.
- **Exact `int8` levels:** `rint` rounds every decoded level to an integer in `[−127, 127]`, keeping exact parity between the `f64` quantizer, `f32` decode/verify kernels, and `int8` NAX prefill kernels.

## Unified candidates and names

Both candidates use the same formula for routed expert banks and PLE n-gram tables:

| Candidate | Bits / weight (experts) | Selector | `expert_format` | `hint4_v2.table` / `ple_ngram_quant.lut` | Scale `s(m)` | Shift `d(k)` | PLE row format (bytes) |
|---|---:|---|---|---|---|---|---|
| `4s x 4d` | `4.375` | 4-bit (`u64` / 16 groups) | `hint4v2-g16` | `halfbits-s384-o192-ns4-nd4-b3-d08-rel` | `(m + 3) / 6` | `s(m) * 0.08 * (2k - 3) / 3` | `L4G16-B128F-V2` (`72 B`) |
| `16s x 16d` | `4.625` | 8-bit (`u8` / group) | `hint4v2-g16-m8` | `halfbits-s384-o192-ns16-nd16-b13-d18-abs` | `(m + 13) / 28` | `0.18 * (2k - 15) / 15` | `L4G16M8-B128F-V2` (`76 B`) |

## Decoding formula

### 1. Base non-uniform magnitudes from half-float bits

Each 4-bit code `c` in `0..15` carries a sign bit (`bit 3`: `0` positive, `1` negative) and a 3-bit magnitude `t = c & 7`:

```
bits = ((c & 7) * 384 + 192) | ((c & 8) << 12)
h    = float(half_from_bits(uint16(bits)))
```

Reinterpreting `t * 384 + 192` as an IEEE-754 `half` exploits gradual underflow (`exp = 0` subnormals at `t = 0..2` and `exp = 1` lowest normals at `t = 3..4` share the exact same `2^-24` ULP, giving a tight linear core) followed by the slope-doubling transition into `exp = 2` (`t = 5..7`, ULP `2^-23`) to produce eight uneven magnitudes dense near zero:

![HINT4 v2 IEEE-754 half-float bit trick vs. true Gaussian](assets/hint4-v2-halfbits-gaussian.png)

| `t` | `t * 384 + 192` | IEEE `half` band | `u = h(t) / h(7)` (exact fraction) | `u` (decimal) |
|---:|---:|---|---:|---:|
| `0` | `192` (`0x00C0`) | `exp = 0` (subnormal) | `3 / 58` | `0.05172` |
| `1` | `576` (`0x0240`) | `exp = 0` (subnormal) | `9 / 58` | `0.15517` |
| `2` | `960` (`0x03C0`) | `exp = 0` (subnormal) | `15 / 58` | `0.25862` |
| `3` | `1344` (`0x0540`) | `exp = 1` (normal, same ULP) | `21 / 58` | `0.36207` |
| `4` | `1728` (`0x06C0`) | `exp = 1` (normal, same ULP) | `27 / 58` | `0.46552` |
| `5` | `2112` (`0x0840`) | `exp = 2` (normal, 2× ULP) | `34 / 58` | `0.58621` |
| `6` | `2496` (`0x09C0`) | `exp = 2` (normal, 2× ULP) | `46 / 58` | `0.79310` |
| `7` | `2880` (`0x0B40`) | `exp = 2` (normal, 2× ULP) | `58 / 58` | `1.00000` |

Here `h_max = h(7) = 29 / 131072` (`0x1.d000000000000p-13`, `0.00022125244140625`). Codes `0..7` are positive and `8..15` are negative.

### 2. Per-group scale and shift

Each 16-weight group stores a selector `sel` split into a low scale index `m` and a high shift index `k` (`row = k * n_scale + m`), with overall amplitude `A = 126.8 / (1 + dm)`:

- **`4s x 4d` (`rel`, `n_scale = 4`, `n_shift = 4`, `b = 3`, `dm = 0.08`):**
  - `m = sel & 3`, `k = sel >> 2`
  - `s_scaled = (m + 3) * (A / (6 * h_max))`
  - `d_scaled = (m + 3) * (2k - 3) * (A * 0.08 / (6 * 3))`
- **`16s x 16d` (`abs`, `n_scale = 16`, `n_shift = 16`, `b = 13`, `dm = 0.18`):**
  - `m = sel & 15`, `k = sel >> 4`
  - `s_scaled = (m + 13) * (A / (28 * h_max))`
  - `d_scaled = (2k - 15) * (A * 0.18 / 15)`

The decoded `int8` level is:

```
q = int8(rint(fma(h, s_scaled, d_scaled)))
```

Because `A = 126.8 / (1 + dm)` bounds `|fma(h, s_scaled, d_scaled)| <= 126.8`, every rounded level stays within `[−127, 127]` without clamping. `HalfBitsShiftLut.table` refuses any parameter set where an `f64` level lies within `1e-4` of a half-integer tie; the smallest distance from a tie is `4.38e-3` for `4s x 4d` and `2.59e-4` for `16s x 16d`, guaranteeing zero rounding mismatches between `f64` table generation and `f32` GPU FMA evaluation across all `256` and `4,096` `(selector, code)` pairs.

### 3. Block fold

For routed expert banks, block folding is identical to [HINT4](hint4.md#decoding) and [HINT8](hint8.md#accumulation-and-fold):

```
w[n, k] = s[g, n] * q        (g = k / 256, q in [-127, 127], s an f32)
```

Prefill multiplies `q` against `HINT8` activations on int8 matrix units and folds exact `int32` block sums per 256-block. Decode/verify accumulates in `f32` and folds `s[g, n]` once per 256-block.

## Tensor and on-disk layouts

### Routed expert banks (`[E, N, K]`, `K` multiple of 256)

Codes pack two to a byte with the even column in the low nibble (`c_even = byte & 0xF`, `c_odd = byte >> 4`).

| Tensor | `4s x 4d` (`hint4v2-g16`) | `16s x 16d` (`hint4v2-g16-m8`) | Alignment |
|---|---|---|---|
| `weight` (codes) | `U8 [E, N, K/2]` | `U8 [E, N, K/2]` | 16 B |
| `mscales` (selectors) | `U64 [E, N, K/256]` (nibble `g` = group `g` of 256-block) | `U8 [E, N, K/16]` (byte `blk*16 + g` = group `g`) | `8 B` (`U64`) / `16 B` (`U8`) |
| `scales` (block scales) | `F32 [E, N, K/256]` | `F32 [E, N, K/256]` | 4 B |

### PLE n-gram table (unrotated 128-value rows)

Each table row holds 128 values (8 groups of 16, no Hadamard rotation) packed as `U8 [rows_in_shard, row_bytes]`:

| Format | `row_bytes` | `[0..64)` codes | `[64..64+sel)` selectors | `[64+sel..row_bytes)` scale |
|---|---:|---|---|---|
| `L4G16-B128F-V2` (`4s x 4d`) | `72` | 128 × 4-bit (low nibble even) | LE `u32` (nibble `g` = group `g`) | LE `f32` row scale `s_row` |
| `L4G16M8-B128F-V2` (`16s x 16d`) | `76` | 128 × 4-bit (low nibble even) | 8 × `u8` (byte `64 + g` = group `g`) | LE `f32` row scale `s_row` |

Decoded element `j` in `0..127` (`g = j >> 4`) is `bf16_rne(f32(s_row) * f32(q(sel[g], code[j])))`.

## Pack metadata and fail-closed dispatch

A HINT4 v2 pack records both the container format and the exact canonical formula name in `config.json`:

- Experts:
  - `hint4l_quant.expert_format`: `"hint4v2-g16"` (`4s x 4d`) or `"hint4v2-g16-m8"` (`16s x 16d`)
  - `hint4_v2.table`: canonical table name (`"halfbits-s384-o192-ns4-nd4-b3-d08-rel"` or `"halfbits-s384-o192-ns16-nd16-b13-d18-abs"`)
  - `hint4_v2.levels`: the materialised `int8` table (`16 × 16` or `256 × 16`) for offline verification
- PLE n-gram table:
  - `ple_ngram_quant.format`: `"L4G16-B128F-V2"` or `"L4G16M8-B128F-V2"`
  - `ple_ngram_quant.lut`: canonical table name (matching `hint4_v2.table`)
  - `ple_ngram_quant.lut_sha256`: SHA-256 of the contiguous `int8` level table

**Fail-closed rule:** because `"hint4v2-g16"` and `"hint4v2-g16-m8"` describe the container layout rather than one fixed table, every engine loader must dispatch on the pair `(expert_format, hint4_v2.table)` (and `(ple_ngram_quant.format, ple_ngram_quant.lut)`) and refuse any unknown, non-canonical, missing, or mismatched table name by name. `parse` in `tools/quantize/formats/formula_lut.py` enforces canonical names (`parse(name).name == name`).

## Measured quality (Qwen4-35B-A3B complete packs)

Measured against the BF16 reference across 294,876 positions on complete packs (routed experts + PLE n-gram table quantized in the named format; `HINT8` trunk, shared experts, and MTP unchanged from published `HINT4L`):

| Pack | Total size | `sel-rp` KLD (top-1) | `sel-code` KLD (top-1) | `wikitext-2` KLD (top-1) |
|---|---:|---:|---:|---:|
| Published `HINT4L` (`4.375` experts + `4.625` HINT4XL engrams) | `32.3 GiB` | `0.033528` (`92.70%`) | `0.047800` (`95.37%`) | `0.040220` (`92.15%`) |
| `4s x 4d` (`4.375` + `4.375`) | `31.7 GiB` | `0.033832` (`92.66%`) | `0.049531` (`95.29%`) | `0.039876` (`92.08%`) |
| **`16s x 16d` (`4.625` + `4.625`)** | **`33.3 GiB`** | **`0.029105` (`93.09%`, -13.2%)** | **`0.040650` (`95.73%`, -15.0%)** | **`0.035070` (`92.60%`, -12.8%)** |

On Apple Silicon M5 Ultra, `16s x 16d` (`u8` selectors + `abs` shift) also avoids 64-bit selector bit-unpacking and the extra relative-shift multiply, enabling coalesced `ushort`/`uchar` loads and independent `s`/`d` evaluation that outperform both `HINT4L` and `4s x 4d` at decode width (`M = 1`) despite the extra `0.25` bits per weight.

## Quantizer and verification

All quantizer code lives in [`tools/quantize/`](../../tools/quantize/README.md):

- `tools/quantize/formats/formula_lut.py`: `HalfBitsShiftLut`, tie-margin enforcement, and canonical-only `parse`.
- `tools/quantize/hint4_v2.py`: `probe` (GPTQ sweep on real expert Hessians), `build` (`U64` and `U8` selector banks), `expand` (lossless decode to `HINT8` for offline parity/KLD checks), and `check` (verifies untouched tensors match the base pack and expanded banks match the packed codes).
- `tools/quantize/quantize_ple_ngram.py`: `Fmt`, `fmt_of`, `convert`, `table`, and `assemble` for the `L4G16-B128F-V2` and `L4G16M8-B128F-V2` PLE n-gram formats.
- `tools/quantize/tests/hint4_v2_test.py`: f32-vs-f64 exactness over every `(row, code)` pair, canonical `parse` refusal tests, 4-bit round-trip, hand-built non-circular 8-bit single-selector layout verification, and planted-fault checks.

## Open items

| Item | What closes it |
|---|---|
| Two candidates (`4s x 4d` and `16s x 16d`) are currently kept in parallel. | Full end-to-end server timing (`16K/1024`, plain and speculative) on both packs, followed by pruning the non-chosen variant before merge. |
| Like HINT4, HINT4 v2 covers routed expert banks (`B256F`, `K` multiple of 256) and 128-value PLE n-gram rows, not 2-D dense trunk tensors. | Trunk tensors stay `HINT8`. |
