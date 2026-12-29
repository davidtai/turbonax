"""HINT4 v2 formula tables (turbonax #268): 256 rows of 16 int8 levels that a decoder computes instead of loading.

Locked HINT4 v2 format (`HINT4V2_TABLE`, `16s x 16d`, 4.625 bpw):
    name = "halfbits-s384-o192-ns16-nd16-b13-d18-abs"

Each 4-bit code `c` in `0..15` carries a sign bit (bit 3: 0 positive, 1 negative) and a 3-bit magnitude `t = c & 7`:
    bits = ((c & 7) * 384 + 192) | ((c & 8) << 12)
    h    = float(half_from_bits(uint16(bits)))

Each 16-weight group carries an 8-bit selector `sel` split into low nibble `m = sel & 15` (16 scales) and high nibble
`k = sel >> 4` (16 additive shifts, `row = k * 16 + m`):
    level(row, c) = rint(fma(h, (m + 13) * k_scale, (2*k - 15) * k_shift))
    k_scale = float32(126.8 / 1.18 / 28 / h(7))  = 0x1.0f06b0p+14f
    k_shift = float32(126.8 / 1.18 * 0.18 / 15)  = 0x1.4a1c1ep+0f

126.8 / (1 + dm) bounds |fma(...)| <= 126.8 so every rounded level stays in [-127, 127] without clamping, and every
(row, code) pair stays at least 2.59e-4 clear of any half-integer rounding tie (zero f64 vs GPU f32 FMA drift).
"""

from __future__ import annotations

import re
from dataclasses import dataclass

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

    @property
    def rows(self) -> int:
        return self.n_scale * self.n_shift

    @property
    def dm(self) -> float:
        return self.dm_bp / 100.0

    @property
    def name(self) -> str:
        mode = "rel" if self.rel else "abs"
        return f"halfbits-s{self.step}-o{self.off}-ns{self.n_scale}-nd{self.n_shift}-b{self.b}-d{self.dm_bp:02d}-{mode}"

    def __post_init__(self) -> None:
        if not (1 <= self.off and self.off + 7 * self.step < 0x7C00 and 1 <= self.b <= 256
                and self.n_scale >= 2 and self.n_shift >= 2 and self.rows in (16, 256)
                and 1 <= self.dm_bp <= 50):
            raise ValueError(f"{self.name}: invalid HalfBitsShiftLut parameters")

    def table(self) -> np.ndarray:
        """int8 [n_scale * n_shift, 16] indexed by row = (k * n_scale + m) and stored 4-bit code."""
        h = (np.arange(8) * self.step + self.off).astype(np.uint16).view(np.float16).astype(np.float64)
        u = np.concatenate([h, -h]) / h[-1]
        m = np.arange(self.n_scale, dtype=np.float64)
        k = np.arange(self.n_shift, dtype=np.float64)
        s = (m + self.b) / (self.n_scale - 1 + self.b)
        d = self.dm * (2.0 * k - (self.n_shift - 1)) / (self.n_shift - 1)
        raw = s[None, :, None] * (u[None, None, :] + d[:, None, None]) if self.rel else (
            s[None, :, None] * u[None, None, :] + d[:, None, None]
        )
        x = (raw * (126.8 / (1.0 + self.dm))).reshape(self.rows, 16)
        if np.min(np.abs(np.abs(x - np.floor(x)) - 0.5)) < 1e-4:
            raise ValueError(f"{self.name}: a level lies within 1e-4 of a rounding tie")
        return np.rint(x).astype(np.int8)


# Locked HINT4 v2 format (16s x 16d, 4.625 bpw, unified across routed experts and PLE n-gram tables).
HINT4V2_TABLE = HalfBitsShiftLut(384, 192, 16, 16, 13, 18, rel=False)
HINT4V2_K_SCALE_HEX = "0x1.0f06b0p+14"
HINT4V2_K_SHIFT_HEX = "0x1.4a1c1ep+0"


def parse(name: str) -> HalfBitsShiftLut:
    """Parse a canonical HalfBitsShiftLut name (non-canonical or unknown names raise ValueError)."""
    ms = re.fullmatch(r"halfbits-s(\d+)-o(\d+)-ns(\d+)-nd(\d+)-b(\d+)-d(\d+)-(abs|rel)", name)
    lut = HalfBitsShiftLut(*map(int, ms.groups()[:6]), rel=(ms[7] == "rel")) if ms else None
    if lut is None or lut.name != name:
        raise ValueError(f"{name!r} is not a known canonical formula LUT name")
    return lut
