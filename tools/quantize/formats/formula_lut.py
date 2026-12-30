"""HINT2–HINT6 v2 formula tables (turbonax #268, #292): int8 levels computed in registers with zero LUT.

Locked HINT4 v2 format (`HINT4V2_TABLE`, `16s x 16d`, 4.625 bpw):
    name = "halfbits-s384-o192-ns16-nd16-b13-d18-abs"

Canonical HINT2–HINT6 v2 family:
    HINT2V2_TABLE = "halfbits-w2-s1792-o1536-ns4-nd8-b3-d44-abs"   (2.750 bpw, G8, 4 levels, 32 rows, subnormal-free)
    HINT3V2_TABLE = "halfbits-w3-s672-o320-ns16-nd16-b10-d26-abs"  (3.625 bpw, G16, 8 levels, 256 rows)
    HINT4V2_TABLE = "halfbits-s384-o192-ns16-nd16-b13-d18-abs"     (4.625 bpw, G16, 16 levels, 256 rows, locked)
    HINT5V2_TABLE = "halfbits-w5-s212-o80-ns16-nd16-b17-d12-abs"   (5.625 bpw, G16, 32 levels, 256 rows)
    HINT6V2_TABLE = "halfbits-w6-s104-o40-ns16-nd16-b18-d08-abs"   (6.625 bpw, G16, 64 levels, 256 rows)

Each B-bit code `c` in `0..(2^B - 1)` carries a sign bit (bit B-1: 0 positive, 1 negative) and a (B-1)-bit
magnitude `t = c & ((1 << (B - 1)) - 1)`:
    bits = (t * step + off) | (((c >> (B - 1)) & 1) << 15)
    h    = float(half_from_bits(uint16(bits)))

Each 16-weight group carries an 8-bit selector `sel` split into low nibble `m = sel & 15` (16 scales) and high nibble
`k = sel >> 4` (16 additive shifts, `row = k * 16 + m`):
    level(row, c) = rint(fma(h, (m + b) * k_scale, (2*k - 15) * k_shift))
    k_scale = float32(126.8 / (1 + dm) / (n_scale - 1 + b) / h(n_mag - 1))
    k_shift = float32(126.8 / (1 + dm) * dm / (n_shift - 1))

126.8 / (1 + dm) bounds |fma(...)| <= 126.8 so every rounded level stays in [-127, 127] without clamping, and every
(row, code) pair stays at least 1e-4 clear of any half-integer rounding tie (zero f64 vs GPU f32 FMA drift).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np


@dataclass(frozen=True)
class HalfBitsShiftLut:
    """Half-bits levels with a split scale + additive shift selector (row = k * n_scale + m):
    low bits select scale m in 0..n_scale-1, high bits select shift k in 0..n_shift-1 evenly in [-dm, +dm].
      - rel=False (abs): level = rint(A * ((m + b) / (n_scale - 1 + b) * u + d)),  A = 126.8 / (1 + dm)
      - rel=True  (rel): level = rint(A * ((m + b) / (n_scale - 1 + b) * (u + d))), A = 126.8 / (1 + dm)
    Evaluates in one FMA + rint per weight in Metal/Zig with zero lookup table."""
    step: int
    off: int
    n_scale: int
    n_shift: int
    b: int
    dm_bp: int  # shift half-range in hundredths (e.g. 18 -> 0.18)
    rel: bool = False
    bits: int = 4

    @property
    def n_levels(self) -> int:
        return 1 << self.bits

    @property
    def n_mag(self) -> int:
        return 1 << (self.bits - 1)

    @property
    def rows(self) -> int:
        return self.n_scale * self.n_shift

    @property
    def dm(self) -> float:
        return self.dm_bp / 100.0

    @property
    def group_size(self) -> int:
        return 8 if self.bits == 2 else 16

    @property
    def name(self) -> str:
        mode = "rel" if self.rel else "abs"
        w = "" if self.bits == 4 else f"-w{self.bits}"
        return f"halfbits{w}-s{self.step}-o{self.off}-ns{self.n_scale}-nd{self.n_shift}-b{self.b}-d{self.dm_bp:02d}-{mode}"

    def __post_init__(self) -> None:
        if not (self.bits in (2, 3, 4, 5, 6)
                and 1 <= self.off and self.off + (self.n_mag - 1) * self.step < 0x7C00
                and 1 <= self.b <= 256
                and self.n_scale >= 2 and self.n_shift >= 2 and self.rows in (16, 32, 256)
                and 1 <= self.dm_bp <= 50):
            raise ValueError(f"{self.name}: invalid HalfBitsShiftLut parameters")

    def f32_constants(self) -> Tuple[np.float32, np.float32]:
        """Exact f64-rounded-once float32 (k_scale, k_shift) constants for Metal/Zig formula decoders."""
        h_max = float(np.uint16((self.n_mag - 1) * self.step + self.off).view(np.float16))
        scale_all = 126.8 / (1.0 + self.dm)
        k_scale = np.float32(scale_all / ((self.n_scale - 1 + self.b) * h_max))
        k_shift = np.float32(scale_all * self.dm / (self.n_shift - 1))
        return k_scale, k_shift

    def table(self) -> np.ndarray:
        """int8 [n_scale * n_shift, 2**bits] indexed by row = (k * n_scale + m) and stored code."""
        h = (np.arange(self.n_mag) * self.step + self.off).astype(np.uint16).view(np.float16).astype(np.float64)
        u = np.concatenate([h, -h]) / h[-1]
        m = np.arange(self.n_scale, dtype=np.float64)
        k = np.arange(self.n_shift, dtype=np.float64)
        s = (m + self.b) / (self.n_scale - 1 + self.b)
        d = self.dm * (2.0 * k - (self.n_shift - 1)) / (self.n_shift - 1)
        raw = s[None, :, None] * (u[None, None, :] + d[:, None, None]) if self.rel else (
            s[None, :, None] * u[None, None, :] + d[:, None, None]
        )
        x = (raw * (126.8 / (1.0 + self.dm))).reshape(self.rows, self.n_levels)
        if np.min(np.abs(np.abs(x - np.floor(x)) - 0.5)) < 1e-4:
            raise ValueError(f"{self.name}: a level lies within 1e-4 of a rounding tie")
        return np.rint(x).astype(np.int8)

    def verify_f32_fma(self) -> Tuple[int, int, int]:
        """Exhaustive f64-vs-f32 parity across all (row, code) pairs for abs tables.

        Returns `(fma_mismatches, fma_mulshift_mismatches, muladd_mismatches)`:
          1. Full f32 FMA (`fma(h, s32, fma(k, 2*k_shift, -(n_shift-1)*k_shift))`) vs f64 `table()`
          2. f32 FMA with non-FMA shift (`fma(h, s32, (2*k - (n_shift-1))*k_shift)`) vs f64 `table()`
          3. Pure f32 mul+add (`s32 * h + (2*k - (n_shift-1))*k_shift`) vs f64 `table()`
        """
        if self.rel:
            raise ValueError(f"{self.name}: verify_f32_fma is defined for abs tables only")
        t = self.table()
        code = np.arange(self.n_levels)
        hbits = ((code & (self.n_mag - 1)) * self.step + self.off) | (((code >> (self.bits - 1)) & 1) << 15)
        h32 = hbits.astype(np.uint16).view(np.float16).astype(np.float32)
        m32 = np.arange(self.n_scale, dtype=np.float32)
        k32 = np.arange(self.n_shift, dtype=np.float32)
        k_scale, k_shift = self.f32_constants()
        s32 = (m32 + np.float32(self.b)) * k_scale
        d_fma = (k32.astype(np.float64) * np.float64(np.float32(2.0) * k_shift)
                 + np.float64(np.float32(-(self.n_shift - 1)) * k_shift)).astype(np.float32)
        d_mul = (np.float32(2.0) * k32 - np.float32(self.n_shift - 1)) * k_shift

        # f64 product of two f32 values is exact (48-bit mantissa < 53 bits).
        val_fma = (h32[None, None, :].astype(np.float64) * s32[None, :, None].astype(np.float64)
                   + d_fma[:, None, None].astype(np.float64)).astype(np.float32).reshape(self.rows, self.n_levels)
        val_fma_sh = (h32[None, None, :].astype(np.float64) * s32[None, :, None].astype(np.float64)
                      + d_mul[:, None, None].astype(np.float64)).astype(np.float32).reshape(self.rows, self.n_levels)
        val_muladd = (s32[None, :, None] * h32[None, None, :] + d_mul[:, None, None]).reshape(self.rows, self.n_levels)
        return (
            int(np.sum(np.rint(val_fma).astype(np.int64) != t)),
            int(np.sum(np.rint(val_fma_sh).astype(np.int64) != t)),
            int(np.sum(np.rint(val_muladd).astype(np.int64) != t)),
        )


# Canonical HINT2 (G8, 4s x 8d, 2.750 bpw, subnormal-free exp in {1,3}, ratio 0.3000 exact, 0 -0.0 pairs).
HINT2V2_TABLE = HalfBitsShiftLut(1792, 1536, 4, 8, 3, 44, rel=False, bits=2)
HINT2V2_K_SCALE_HEX = "0x1.77b426p+15"
HINT2V2_K_SHIFT_HEX = "0x1.623c24p+2"

# Candidate HINT3 / HINT5 / HINT6 and locked HINT4 v2 formats (G16, 16s x 16d).
HINT3V2_TABLE = HalfBitsShiftLut(672, 320, 16, 16, 10, 26, rel=False, bits=3)
HINT3V2_K_SCALE_HEX = "0x1.9225a0p+14"
HINT3V2_K_SHIFT_HEX = "0x1.be8cfap+0"

# Locked HINT4 v2 format (16s x 16d, 4.625 bpw, unified across routed experts and PLE n-gram tables).
HINT4V2_TABLE = HalfBitsShiftLut(384, 192, 16, 16, 13, 18, rel=False, bits=4)
HINT4V2_K_SCALE_HEX = "0x1.0f06b0p+14"
HINT4V2_K_SHIFT_HEX = "0x1.4a1c1ep+0"

HINT5V2_TABLE = HalfBitsShiftLut(212, 80, 16, 16, 17, 12, rel=False, bits=5)
HINT5V2_K_SCALE_HEX = "0x1.7e9caap+13"
HINT5V2_K_SHIFT_HEX = "0x1.cfb9c8p-1"

HINT6V2_TABLE = HalfBitsShiftLut(104, 40, 16, 16, 18, 8, rel=False, bits=6)
HINT6V2_K_SCALE_HEX = "0x1.7f7e50p+13"
HINT6V2_K_SHIFT_HEX = "0x1.4099bap-1"

HINT_V2_TABLES: Dict[int, HalfBitsShiftLut] = {
    2: HINT2V2_TABLE,
    3: HINT3V2_TABLE,
    4: HINT4V2_TABLE,
    5: HINT5V2_TABLE,
    6: HINT6V2_TABLE,
}

HINT_V2_CONSTANTS_HEX: Dict[int, Tuple[str, str]] = {
    2: (HINT2V2_K_SCALE_HEX, HINT2V2_K_SHIFT_HEX),
    3: (HINT3V2_K_SCALE_HEX, HINT3V2_K_SHIFT_HEX),
    4: (HINT4V2_K_SCALE_HEX, HINT4V2_K_SHIFT_HEX),
    5: (HINT5V2_K_SCALE_HEX, HINT5V2_K_SHIFT_HEX),
    6: (HINT6V2_K_SCALE_HEX, HINT6V2_K_SHIFT_HEX),
}


def parse(name: str) -> HalfBitsShiftLut:
    """Parse a canonical HalfBitsShiftLut name (non-canonical or unknown names raise ValueError)."""
    ms = re.fullmatch(r"halfbits(?:-w(\d+))?-s(\d+)-o(\d+)-ns(\d+)-nd(\d+)-b(\d+)-d(\d+)-(abs|rel)", name)
    if not ms:
        raise ValueError(f"{name!r} is not a known canonical formula LUT name")
    bits = int(ms[1]) if ms[1] is not None else 4
    lut = HalfBitsShiftLut(*map(int, ms.groups()[1:7]), rel=(ms[8] == "rel"), bits=bits)
    if lut.name != name:
        raise ValueError(f"{name!r} is not a known canonical formula LUT name")
    return lut
