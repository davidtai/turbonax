"""HINT4 v2 tables from a formula (turbonax #268): 16 rows of 16 int8 levels that a decoder computes instead of loading.

    level(m, n) = rint(A * (m + b) * u * (1 + c * u^2)),   u = n - 7.5,   A = 126.8 / ((15 + b) * 7.5 * (1 + c * 7.5^2))

126.8 and not 127: the outermost level still rounds to 127, and row (15 - b) / 2 stays clear of the tie at 63.5.

m is the 4-bit selector of a 16-weight group and n the 4-bit code. c > 0 is HINT4-cubic (levels denser near zero, as
Gaussian weights want them), c = 0 is HINT4-affine (evenly spaced levels). The pack layout is HINT4L's own
(L4G16-H256-B256F: codes, 4-bit selectors, one f32 scale per 256 weights); only the 256 int8 values differ. So every
rounder and checker that takes a table takes these.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class FormulaLut:
    c: float  # the cubic coefficient; 0 is affine
    b: int  # the offset of the selector's linear scale: row 0 is b / (b + 15) as wide as row 15

    @property
    def name(self) -> str:
        return f"cubic-c{self.c:g}-b{self.b}" if self.c else f"affine-b{self.b}"

    @property
    def amp(self) -> float:
        return 126.8 / ((15 + self.b) * 7.5 * (1.0 + self.c * 56.25))

    def levels(self) -> np.ndarray:
        """The levels before rounding, float64 [16, 16]."""
        if not (0.0 <= self.c <= 0.05 and 1 <= self.b <= 64):
            raise ValueError(f"FormulaLut(c={self.c}, b={self.b}): c in [0, 0.05], b in [1, 64]")
        u = np.arange(16, dtype=np.float64) - 7.5
        return self.amp * (np.arange(16)[:, None] + self.b) * (u * (1.0 + self.c * u * u))

    def table(self) -> np.ndarray:
        """int8 [16, 16]. Refused when a level is so near a rounding tie that an f32 decoder could round it the other way."""
        x = self.levels()
        if np.min(np.abs(np.abs(x - np.floor(x)) - 0.5)) < 1e-4:
            raise ValueError(f"{self.name}: a level lies within 1e-4 of a rounding tie")
        return np.rint(x).astype(np.int8)


@dataclass(frozen=True)
class HalfBitsLut:
    """The levels an IEEE half gives for free: a code is a sign bit (bit 3) and a 3-bit magnitude t, and
    level(m, n) = rint(A * (m + b) * +-half_from_bits(t * step + off)). The half's exponent spaces the levels unevenly, so
    the decoder needs one integer multiply-add and no int-to-float conversion. Codes 0..7 are positive, 8..15 negative."""
    step: int
    off: int
    b: int
    rows: int = 16  # 16 scales (a 4-bit selector), or 256 (an 8-bit one, HINT4XL's layout)

    @property
    def name(self) -> str:
        return f"halfbits-s{self.step}-o{self.off}-b{self.b}" + ("-m8" if self.rows == 256 else "")

    def table(self) -> np.ndarray:
        """int8 [rows, 16] indexed by the stored code (not sorted: the rounders take any row order)."""
        if not (1 <= self.off and self.off + 7 * self.step < 0x7C00 and 1 <= self.b <= 256 and self.rows in (16, 256)):
            raise ValueError(f"{self.name}: the bits must stay finite and positive")
        h = (np.arange(8) * self.step + self.off).astype(np.uint16).view(np.float16).astype(np.float64)
        x = 126.8 * ((np.arange(self.rows) + self.b) / (self.rows - 1 + self.b))[:, None] * (np.concatenate([h, -h]) / h[-1])
        if np.min(np.abs(np.abs(x - np.floor(x)) - 0.5)) < 1e-4:
            raise ValueError(f"{self.name}: a level lies within 1e-4 of a rounding tie")
        return np.rint(x).astype(np.int8)


@dataclass(frozen=True)
class HalfBitsShiftLut:
    """Half-bits levels with a split scale + additive shift selector (row = k * n_scale + m):
    low bits select scale m in 0..n_scale-1, high bits select shift k in 0..n_shift-1 evenly in [-dm, +dm].
      - rel=False (abs): level = rint(A * ((m + b) / (n_scale - 1 + b) * u + d)),  A = 126.8 / (1 + dm)
      - rel=True  (rel): level = rint(A * ((m + b) / (n_scale - 1 + b) * (u + d))), A = 126.8 / (1 + dm)
    Both evaluate in one FMA + rint per weight in Metal/Zig (level = rint(fma(half, s, shift))) with zero table."""
    step: int
    off: int
    n_scale: int
    n_shift: int
    b: int
    dm_bp: int  # shift half-range in hundredths (e.g. 8 -> 0.08, 16 -> 0.16, 18 -> 0.18)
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


def parse(name: str):
    """The inverse of FormulaLut.name, HalfBitsLut.name, and HalfBitsShiftLut.name (canonical names only)."""
    lut = None
    ms = re.fullmatch(r"halfbits-s(\d+)-o(\d+)-ns(\d+)-nd(\d+)-b(\d+)-d(\d+)-(abs|rel)", name)
    if ms:
        lut = HalfBitsShiftLut(*map(int, ms.groups()[:6]), rel=(ms[7] == "rel"))
    else:
        m = re.fullmatch(r"halfbits-s(\d+)-o(\d+)-b(\d+)(-m8)?", name)
        if m:
            lut = HalfBitsLut(*map(int, m.groups()[:3]), rows=256 if m[4] else 16)
        else:
            kind, *rest = name.split("-")
            if kind == "cubic" and len(rest) == 2 and rest[0].startswith("c") and rest[1].startswith("b"):
                lut = FormulaLut(float(rest[0][1:]), int(rest[1][1:]))
            elif kind == "affine" and len(rest) == 1 and rest[0].startswith("b"):
                lut = FormulaLut(0.0, int(rest[0][1:]))
    if lut is None or lut.name != name:
        raise ValueError(f"{name!r} is not a known canonical formula LUT name")
    return lut
