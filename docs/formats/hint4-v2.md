# HINT4 v2: table-free 4-bit formula weight format

[Documentation](../README.md) · [HINT8](hint8.md) · [HINT4](hint4.md) · [HINT v2 family](hint-v2.md) · [Expert kernels](../kernels/hint4-moe.md) · [Quantizer](../../tools/quantize/README.md)

Date: 2026-12-28. Status: **Locked (`#268`)** — single unified **`16s × 16d`** (`halfbits-s384-o192-ns16-nd16-b13-d18-abs`) formula: `4.625` bits/weight for routed experts and `4.750` bits/weight for PLE n-gram rows.

## Summary

HINT4 v2 replaces [HINT4](hint4.md)'s lookup tables (`HINT4_LUT_G16`, `HINT4_LUT_G16_M8`) with a small register-only formula built from the bit pattern of an IEEE-754 half-precision float plus a per-group scale and additive shift.

For routed experts, every 4-bit code decodes to a signed `int8` level in `[−127, 127]` inside a 256-value `H256`-rotated block that shares one `f32` block scale (`B256F`, see [hint8.md](hint8.md)), so decoded expert blocks match `HINT8` exactly: prefill keeps `int8 × int8 -> int32` NAX matrix math and decode/verify matches prefill bit for bit. PLE n-gram tables apply the exact same level formula to unrotated 128-value rows sharing one `f32` row scale (`L4G16M8-B128F-V2`, `76 B`/row), allowing a single model to mix a `HINT8` trunk with HINT4 v2 routed experts and HINT4 v2 PLE n-gram tables under one formula.

## Why a formula instead of a lookup table

In HINT4L and HINT4XL, decoding each weight requires an indexed gather from a 256-byte or 4,096-byte lookup table in threadgroup memory or constant cache. On Apple Silicon M5 Ultra, even a 16-entry constant Lloyd-Max LUT is `+7.5%` slower at `M = 1`, `+28.0%` slower at `M = 4`, and `+17.5%` slower at `M = 8` than HINT4 v2's register-only decoder, while HINT4L's SMEM LUT is `+22%` to `+42%` slower and HINT4XL's 4 KB LUT is `+41%` to `+135%` slower (see the full comparison table below).

HINT4 v2 eliminates the lookup table completely:

- **Zero lookup table and zero Stage-1 threadgroup memory:** every 4-bit code maps directly to a non-uniform magnitude via one integer multiply-add reinterpreted as an IEEE `half`.
- **Byte-aligned 8-bit selector (`16s × 16d`):** each 16-weight group carries one `u8` byte encoding a 4-bit scale `m` and a 4-bit independent additive shift `k`, evaluated as `rint(fma(float(h), s, d))` with zero 64-bit nibble unpacking.
- **Exact `int8` levels:** `rint` rounds every decoded level to an integer in `[−127, 127]`, keeping exact parity between the `f64` quantizer, `f32` decode/verify kernels, `bf16` PLE/prompt staging, and `int8` NAX prefill kernels.

## Locked format identifiers

| Component | Bits / weight | Selector | Container format | Canonical table name | Row / block layout |
|---|---:|---|---|---|---|
| Routed experts | `4.625` | 8-bit (`u8` / 16-wt group) | `hint4v2-g16-m8` | `halfbits-s384-o192-ns16-nd16-b13-d18-abs` | `H256` rotated, `B256F` (`F32` scale / 256 wts) |
| PLE n-gram table | `4.750` | 8-bit (`u8` / 16-wt group) | `L4G16M8-B128F-V2` | `halfbits-s384-o192-ns16-nd16-b13-d18-abs` | Unrotated, `76 B` / 128-value row |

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

### 2. Per-group scale and shift (`16s × 16d`)

Each 16-weight group stores one `u8` selector `sel` split into a low scale nibble `m = sel & 15` (`0..15`) and a high shift nibble `k = sel >> 4` (`0..15`), indexing `row = k * 16 + m` (`0..255`), with overall amplitude `A = 126.8 / 1.18`:

```
k_scale = float32(126.8 / 1.18 / 28 / h(7)) = 0x1.0f06b0p+14f
k_shift = float32(126.8 / 1.18 * 0.18 / 15) = 0x1.4a1c1ep+0f

s_scaled = float(m + 13) * k_scale
d_scaled = fma(float(k), 2.0f * k_shift, -15.0f * k_shift)

q = int8(rint(fma(h, s_scaled, d_scaled)))
```

All runtime decoders (Metal and Zig) must use the literal `f64`-rounded-once hex-float constants `0x1.0f06b0p+14f` and `0x1.4a1c1ep+0f`.

- **No clamping needed:** `A = 126.8 / 1.18` bounds `|fma(h, s_scaled, d_scaled)| <= 126.8`, so every rounded level stays within `[−127, 127]`.
- **Zero f64-vs-f32 rounding drift:** `HalfBitsShiftLut.table` refuses any parameter set where an `f64` level lies within `1e-4` of a half-integer tie; for `16s × 16d`, the smallest distance from a tie across all `4,096` `(selector, code)` pairs is `2.59e-4`, giving `0` rounding mismatches between `f64` table generation and `f32` GPU FMA evaluation.
- **Integer zero sign for `bf16` staging:** 16 of the 4,096 `(selector, code)` pairs lie in `(-0.5, 0.0)`, where `metal::rint` returns `-0.0f`. Any path that casts decoded levels directly to `bfloat` (PLE gather or BF16 prompt staging) must pass through `int` (`float(int(metal::rint(...)))`) so zero carries `+0.0` (`0x0000`), matching the `int8` table bit for bit.

### 3. Block fold

For routed expert banks, block folding is identical to [HINT4](hint4.md#decoding) and [HINT8](hint8.md#accumulation-and-fold):

```
w[n, k] = s[g, n] * q        (g = k / 256, q in [-127, 127], s an f32)
```

Prefill multiplies `q` against `HINT8` activations on int8 matrix units and folds exact `int32` block sums per 256-block. Decode/verify accumulates in `f32` and folds `s[g, n]` once per 256-block.

## Tensor and on-disk layouts

### Routed expert banks (`[E, N, K]`, `K` multiple of 256; served unified S1/S1Router requires `K % 1024 == 0`)

Codes pack two to a byte with the even column in the low nibble (`c_even = byte & 0xF`, `c_odd = byte >> 4`).

| Tensor | Dtype & Shape | Meaning | Required buffer alignment |
|---|---|---|---|
| `weight` | `U8 [E, N, K/2]` | Packed 4-bit codes (low nibble even, high nibble odd) | 16 B |
| `mscales` | `U8 [E, N, K/16]` | One selector byte per 16-weight group (`low = m`, `high = k`) | 16 B |
| `scales` | `F32 [E, N, K/256]` | Outer block scale per 256-weight `H256` block | 4 B |

### PLE n-gram table (unrotated 128-value rows)

Each table row holds 128 values (8 groups of 16, no Hadamard rotation) packed as `U8 [rows_in_shard, 76]`:

| Byte range | Size | Contents |
|---|---:|---|
| `[0..64)` | `64 B` | 128 × 4-bit codes (even column in low nibble) |
| `[64..72)` | `8 B` | 8 × `u8` selectors (`byte 64 + g` for group `g`, `low = m`, `high = k`) |
| `[72..76)` | `4 B` | Little-endian `f32` row scale `s_row` |

Decoded element `j` in `0..127` (`g = j >> 4`) is `bf16_rne(f32(s_row) * f32(q(sel[g], code[j])))`.

## Pack metadata and fail-closed dispatch

A HINT4 v2 pack records both the container format and the canonical formula name in `config.json`:

- Experts:
  - `hint4l_quant.expert_format`: `"hint4v2-g16-m8"`
  - `hint4_v2.table`: `"halfbits-s384-o192-ns16-nd16-b13-d18-abs"`
  - `hint4_v2.levels`: the materialised `256 × 16` `int8` level table for offline verification
- PLE n-gram table:
  - `ple_ngram_quant.format`: `"L4G16M8-B128F-V2"`
  - `ple_ngram_quant.lut`: `"halfbits-s384-o192-ns16-nd16-b13-d18-abs"`
  - `ple_ngram_quant.lut_sha256`: SHA-256 of the contiguous `int8` level table

**Fail-closed rule:** every engine loader must dispatch on the exact pair `(expert_format, hint4_v2.table)` and `(ple_ngram_quant.format, ple_ngram_quant.lut)`, and refuse any unknown, non-canonical, missing, or mismatched table name by name. `parse` in `tools/quantize/formats/formula_lut.py` enforces canonical names (`parse(name).name == name`).

## Measured quality & M5 Ultra benchmarks

![HINT4 v2 Apple M5 Ultra performance benchmarks](assets/hint4-v2-m5ultra-perf.png)

### 1. Complete-pack accuracy (Qwen4-35B-A3B, `H256` + GPTQ, BF16 reference)

Measured across 294,876 positions on complete packs (`HINT8` trunk, shared experts, and MTP unchanged from published `HINT4L`):

| Pack | Total size | `sel-rp` KLD (top-1) | `sel-code` KLD (top-1) | `wikitext-2` KLD (top-1) |
|---|---:|---:|---:|---:|
| `HINT8` (with BF16 engrams) | `78.8 GB` | — | — | `0.024627` (`93.70%`) |
| **`HINT4 v2 16s × 16d` (locked)** | **`33.3 GiB`** | **`0.029105`** (`93.09%`, **`-13.2%`**) | **`0.040650`** (`95.73%`, **`-15.0%`**) | **`0.035070`** (`92.60%`, **`-12.8%`**) |
| `HINT4 v2 4s × 4d` *(evaluated, not shipped)* | `31.7 GiB` | `0.033832` (`92.66%`) | `0.049531` (`95.29%`) | `0.039876` (`92.08%`) |
| Published `HINT4L` (`4.375` experts + `4.625` HINT4XL engrams) | `32.3 GiB` | `0.033528` (`92.70%`) | `0.047800` (`95.37%`) | `0.040220` (`92.15%`) |

#### GPQA Diamond (complete pack: routed experts + PLE n-gram table)

Standard GPQA Diamond (`198` examples, card sampling, `n_repeats = 1`, `max_tokens = 32,768`, DFlash2):

| Format | `0–99` | `100–197` | Together | Cut at 32,768 tokens |
|---|---:|---:|---:|---:|
| **`HINT4 v2 16s × 16d`** | `87` | `81` | **`168 / 198` (`84.8%`)** | `12` |
| `oQ4e` | `83` | `84` | `167 / 198` (`84.3%`) | `15` |
| `HINT4L` | `84` | `82` | `166 / 198` (`83.8%`) | `15` |

*Limits:* One sampling repeat per arm — all three scores agree within statistical chance (1 SD is ~5 questions on 198 examples). The `HINT4 v2` run evaluated the losslessly expanded `int8` representation of the `HINT4 v2` weights on the reference `HINT8` kernels, checking the quantization format rather than the new runtime kernels.

### 2. End-to-end `16K/1024` server benchmarks (Apple M5 Ultra, cold prefill, 3 coding prompts)

| Run / Mode | Arm | Prefill tok/s | Decode tok/s | TTFT (s) | Wall time (s) | Spec-decode hit rate (%) | Peak memory (GiB) | Tok/round |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `chunk 18432` + DFlash2 | `HINT4L` | `19,794.2` | `263.32` | `0.90` | `4.79` | `58.3%` | `36.38` | `3.06` |
| `chunk 18432` + DFlash2 | **`HINT4 v2 16s×16d`** | `19,559.6` (`-1.2%`) | **`267.37`** (`+1.5%`, `+5.1%`/rnd) | `0.91` | **`4.74`** (`-1.2%`) | `56.3%` | `37.32` (`+0.94`) | `2.96` |
| `chunk 18432` Plain | `HINT4L` | `19,786.4` | `152.08` | `0.90` | `7.62` | `-` | `35.93` | `1.00` |
| `chunk 18432` Plain | **`HINT4 v2 16s×16d`** | `19,616.6` (`-0.9%`) | **`158.94`** (`+4.5%`, 3/3) | `0.91` | **`7.35`** (`-3.6%`) | `-` | `36.87` (`+0.94`) | `1.00` |
| `chunk 4096` + DFlash2 | `HINT4L` | `15,220.5` | `274.63` | `1.17` | `4.91` | `60.5%` | `35.40` | `3.25` |
| `chunk 4096` + DFlash2 | **`HINT4 v2 16s×16d`** | `15,118.5` (`-0.7%`) | **`290.87`** (`+5.9%`) | `1.17` | **`4.69`** (`-4.3%`) | **`61.2%`** | `35.76` | **`3.28`** |
| `chunk 4096` Plain | `HINT4L` | `15,220.6` | `151.36` | `1.17` | `7.93` | `-` | `34.94` | `1.00` |
| `chunk 4096` Plain | **`HINT4 v2 16s×16d`** | `15,130.4` (`-0.6%`) | **`158.99`** (`+5.0%`, 3/3) | `1.17` | **`7.61`** (`-4.0%`) | `-` | `35.31` | `1.00` |

### 3. Paired M5 Ultra MoE kernel timings (`M = 1..16`, 40 cold-DRAM layers, `n = 10`, controls `≤ 0.03%`)

Widths: `16s × 16d` uses `c2` at `M = 1` and `c4` at `M = 2..16`; beats `HINT4L` across all 12/12 cases and beats `4s × 4d` on 10/12 cases:

| Case | `HINT4L` (µs / GB/s) | `4s×4d` vs `HINT4L` (GB/s) | **`16s×16d` vs `HINT4L` (GB/s)** | **`16s×16d` vs `4s×4d`** |
|---|---:|---:|---:|---:|
| `plain_m1` | `1,217.3` (`557.2`) | `-7.31%` (`601.2`) | **`-9.65%`** (`645.4`) | **`-2.53%`** |
| `router_m1` | `1,264.4` (`536.4`) | `-4.12%` (`559.5`) | **`-5.04%`** (`591.1`) | **`-0.96%`** |
| `router_m2` | `1,807.3` (`476.2`) | `-17.15%` (`574.8`) | **`-16.20%`** (`595.9`) | `+1.15%` |
| `router_m3` | `2,370.7` (`389.9`) | `-18.45%` (`478.1`) | **`-18.43%`** (`501.5`) | `+0.06%` |
| `router_m4` | `2,999.0` (`313.4`) | `-19.01%` (`386.9`) | **`-19.46%`** (`408.3`) | **`-0.55%`** |
| `router_m5` | `3,643.0` (`261.7`) | `-18.54%` (`321.3`) | **`-19.38%`** (`340.7`) | **`-1.02%`** |
| `router_m6` | `4,205.0` (`226.8`) | `-19.79%` (`282.7`) | **`-20.85%`** (`300.7`) | **`-1.31%`** |
| `router_m7` | `4,781.8` (`199.4`) | `-19.83%` (`248.7`) | **`-21.26%`** (`265.8`) | **`-1.78%`** |
| `router_m8` | `5,386.6` (`177.0`) | `-20.16%` (`221.7`) | **`-21.16%`** (`235.6`) | **`-1.25%`** |
| `router_m9` | `5,985.4` (`159.3`) | `-20.38%` (`200.1`) | **`-21.76%`** (`213.7`) | **`-1.72%`** |
| `router_m12` | `7,823.4` (`121.9`) | `-20.65%` (`153.6`) | **`-22.12%`** (`164.2`) | **`-1.86%`** |
| `router_m16` | `10,268.7` (`92.9`) | `-20.93%` (`117.4`) | **`-22.41%`** (`125.6`) | **`-1.90%`** |

### 4. Alternatives evaluated: LUTs vs. scalar pseudo-Gaussians

Post-`H256` Hadamard SQNR (RTN on `Student-t(5)` and `2%@8×` channel-outlier blocks; MXFP4 `g=32` scores `18.62 / 18.75 dB` and Affine-4 `g=64` scores `20.95 / 21.93 dB`), Metal 4.0 LLVM AIR op counts (`M = 1`, `alloca = 0`, `outl = 0`), and M5 Ultra microbenchmarks (`480` cold-DRAM banks × `[1024, 2048]`, ~600 MB, `n = 16` rotating rounds, controls `≤ 0.08%`):

| Arm | Kind / SMEM | `H256` SQNR (`t5`/`Out` dB) | AIR (`M=1`: ops/ld/i2f/h2f/fma/sfu) | `M=1` µs (`GB/s`, vs `H4L`) | `M=4` µs (vs `H4L`) | `M=8` µs (vs `H4L`) |
|---|---|---:|---|---:|---:|---:|
| `lut_hint4l_smem` | LUT `1KB` f32 SMEM | `23.24 / 23.43` | `194 / 26 / 1 / 0 / 1 / 0` | `752.1` (`732`, `+0.0%`) | `1,562.4` (`+0.0%`) | `2,356.3` (`+0.0%`) |
| `lut_hint4l_dev` | LUT `256B` dev i8 | `23.24 / 23.43` | `197 / 25 / 16 / 0 / 1 / 0` | `664.4` (`829`, `-11.7%`) | `1,476.0` (`-5.5%`) | `2,336.5` (`-0.8%`) |
| `lut_hint4xl_smem` | LUT `16KB` f32 SMEM | `24.86 / 24.98` | `189 / 26 / 1 / 0 / 1 / 0` | `1,323.6` (`440`, `+76.0%`) | `2,043.4` (`+30.8%`) | `2,931.4` (`+24.4%`) |
| `lut_hint4xl_smem_i8` | LUT `4KB` i8 SMEM | `24.86 / 24.98` | `204 / 26 / 16 / 0 / 1 / 0` | `1,131.3` (`514`, `+50.4%`) | `1,989.9` (`+27.4%`) | `2,789.4` (`+18.4%`) |
| `lut_hint4xl_dev` | LUT `4KB` dev i8 | `24.86 / 24.98` | `192 / 25 / 16 / 0 / 1 / 0` | `1,049.1` (`555`, `+39.5%`) | `1,843.5` (`+18.0%`) | `2,734.7` (`+16.1%`) |
| `lut_lloydmax_16` | LUT `16`-entry const | `25.12 / 25.42` | `178 / 25 / 2 / 0 / 6 / 0` | `606.9` (`959`, `-19.3%`) | `1,409.7` (`-9.8%`) | `2,271.8` (`-3.6%`) |
| `pg_halfbits_s4d4` | `half`-bits `4s×4d` | `23.44 / 23.63` | `121 / 9 / 2 / 4 / 6 / 0` | `532.4` (`1034`, `-29.2%`) | `1,073.8` (`-31.3%`) | `1,850.5` (`-21.5%`) |
| **`pg_halfbits_s16d16`** | **`half`-bits `16s×16d`** | **`25.05 / 25.39`** | **`114 / 9 / 2 / 4 / 6 / 0`** | **`564.4` (`1031`, `-25.0%`)** | **`1,101.2` (`-29.5%`)** | **`1,933.6` (`-17.9%`)** |
| `pg_halfbits_s16d16_ctrl` | Control (copy) | `25.05 / 25.39` | `114 / 9 / 2 / 4 / 6 / 0` | `564.8` (`+0.07%` ctrl) | `1,101.3` (`+0.02%` ctrl) | `1,935.2` (`+0.08%` ctrl) |
| `pg_halfbits_2shape` | `2-shape 8s×16d` | `25.09 / 25.38` | `123 / 9 / 2 / 4 / 6 / 0` | `565.2` (`1030`, `-24.8%`) | `1,011.3` (`-35.3%`)* | `1,933.9` (`-17.9%`) |
| `pg_halfbits_4shape` | `4-shape 8s×8d` | `25.05 / 25.42` | `127 / 12 / 2 / 4 / 6 / 0` | `564.8` (`1030`, `-24.9%`) | `1,007.1` (`-35.5%`)* | `1,934.8` (`-17.9%`) |
| `pg_quad_s16d16` | Quadratic | `~24.9 / ~25.2` | `126 / 9 / 6 / 0 / 14 / 0` | `568.8` (`1023`, `-24.4%`) | `1,085.3` (`-30.5%`) | `1,899.7` (`-19.4%`) |
| `pg_pwl2_s16d16` | 2-piece PWL | `25.05 / 25.35` | `130 / 9 / 6 / 0 / 14 / 0` | `573.0` (`1016`, `-23.8%`) | `1,109.4` (`-29.0%`) | `1,927.4` (`-18.2%`) |
| `pg_cubic_s16d16` | Cubic (`2`-FMA) | `25.02 / 25.39` | `130 / 9 / 6 / 0 / 14 / 0` | `578.9` (`1005`, `-23.0%`) | `1,112.5` (`-28.8%`) | `1,928.7` (`-18.1%`) |
| `pg_rcp_s16d16` | Reciprocal (SFU) | `25.05 / 25.36` | `130 / 9 / 6 / 0 / 14 / 4` | `592.7` (`982`, `-21.2%`) | `1,102.4` (`-29.4%`) | `1,943.1` (`-17.5%`) |
| `pg_rsqrt_s16d16` | Inv-sqrt (SFU) | `25.09 / 25.38` | `134 / 9 / 6 / 0 / 14 / 4` | `594.2` (`979`, `-21.0%`) | `1,102.6` (`-29.4%`) | `1,942.4` (`-17.6%`) |

*\*At `M = 4` only, `2-shape`/`4-shape` lower their runtime `step`/`off` operands to register-operand `imad` rather than constant `* 384`, shifting AGX `M = 4` scheduling (`0.60–0.72%` spread vs `0.07–0.12%` for other arms); at `M = 1` and `M = 8` they match `s16d16` within `0.14%`.*

After `H256` Hadamard rotation, all `16s × 16d`-class formulas (`2-shape`, `4-shape`, 2-piece PWL, cubic, reciprocal, and inv-sqrt) sit within `±0.04 dB` of `pg_halfbits_s16d16`, quadratic sits `~0.15–0.19 dB` below, and an ideal 16-entry Lloyd-Max LUT adds only `+0.07 / +0.03 dB` (while running `+7.5%` to `+28.0%` slower). Meanwhile `pg_halfbits_s16d16` has the lowest AIR instruction count (`114` ops, `0 B` SMEM, `0` SFU) and beats every LUT and every non-`half` formula at `M = 1` (`1,031 GB/s`).

## Quantizer and verification

All quantizer code lives in [`tools/quantize/`](../../tools/quantize/README.md):

- `tools/quantize/formats/formula_lut.py`: `HalfBitsShiftLut`, locked `HINT4V2_TABLE` (`16s × 16d`), hex-float constants (`0x1.0f06b0p+14`, `0x1.4a1c1ep+0`), tie-margin enforcement, and canonical-only `parse`.
- `tools/quantize/hint4_v2.py`: `probe` (GPTQ sweep on real expert Hessians), `build` (`U8` selector banks), `expand` (lossless decode to `HINT8` for offline parity/KLD checks), and `check` (verifies untouched tensors match the base pack and expanded banks match the packed codes).
- `tools/quantize/quantize_ple_ngram.py`: `Fmt`, `fmt_of("hint4v2")`, `convert`, `table`, `expand`, and `assemble` for `L4G16M8-B128F-V2`.
- `tools/quantize/tests/hint4_v2_test.py`: f32-vs-f64 exactness over all `4,096` `(row, code)` pairs using the literal hex-float constants, canonical `parse` refusal tests, `HINT4L` baseline round-trip, hand-built non-circular 8-bit single-selector layout verification, and planted-fault checks.

## Scope and HINT v2 family extension

Like HINT4, locked `HINT4 v2` covers routed expert banks (`B256F`, `K` multiple of 256 on disk; served unified Stage-1
/ fused-router decode & verify in `groups/nax_int8/src/moe_unified.zig` require `K % 1024 == 0`) and 128-value PLE
n-gram rows with a `HINT8` dense trunk.

The same table-free half-bits formula and single-tensor `b256-plane` layout extend across **`HINT2–HINT6 v2`** (`HINT2`
at `G8 4s × 8d`, `2.750 bpw`; `HINT3–HINT6` at `G16 16s × 16d`, `3.625–6.625 bpw`, plus one-pass mixed-width packs such
as `HINT4/2`, `HINT5+HINT3`, and `HINT6+HINT4` across both experts and 2D trunk linears, keeping PLE n-gram tables at
`HINT4 v2`). See [HINT v2 family (`hint-v2.md`)](hint-v2.md) for the complete family specification, SSD-streaming
alignment table, post-`H256` synthetic SQNR shootouts, `G8` vs. `G16` crossover analysis, and Apple M5 Ultra 12-arm
cold-DRAM speed charts.
