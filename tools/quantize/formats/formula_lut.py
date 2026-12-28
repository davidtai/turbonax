"""HINT4 v2 tables from a formula (turbonax #268): 16 rows of 16 int8 levels that a decoder computes instead of loading.

    level(m, n) = rint(A * (m + b) * u * (1 + c * u^2)),   u = n - 7.5,   A = 126.8 / ((15 + b) * 7.5 * (1 + c * 7.5^2))

126.8 and not 127: the outermost level still rounds to 127, and row (15 - b) / 2 stays clear of the tie at 63.5.

m is the 4-bit selector of a 16-weight group and n the 4-bit code. c > 0 is HINT4-cubic (levels denser near zero, as
Gaussian weights want them), c = 0 is HINT4-affine (evenly spaced levels). The pack layout is HINT4L's own
(L4G16-H256-B256F: codes, 4-bit selectors, one f32 scale per 256 weights); only the 256 int8 values differ. So every
rounder and checker that takes a table takes these.
"""

from __future__ import annotations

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


def parse(name: str) -> FormulaLut:
    """The inverse of FormulaLut.name."""
    kind, *rest = name.split("-")
    if kind == "cubic" and len(rest) == 2 and rest[0][0] == "c" and rest[1][0] == "b":
        return FormulaLut(float(rest[0][1:]), int(rest[1][1:]))
    if kind == "affine" and len(rest) == 1 and rest[0][0] == "b":
        return FormulaLut(0.0, int(rest[0][1:]))
    raise ValueError(f"{name!r} is not cubic-c<c>-b<b> or affine-b<b>")
