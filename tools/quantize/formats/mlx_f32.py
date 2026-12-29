"""MLX for tools/quantize, with full-f32 matmuls: the one place that imports mlx for the f32 statistics and rounders.

MLX (0.33 dev, 266a9bd01) runs float32 matmul, addmm, gather_mm and segmented_mm as TF32 on NAX GPUs (M5) unless
MLX_ENABLE_TF32=0 (mlx/utils.h env::enable_tf32, default 1; mlx/backend/metal/matmul.cpp). TF32 keeps 10 of the 23
mantissa bits of each input, so a sum of x x^T over a few tokens is off by ~1e-3 relative (a sketch self-test
measured 8e-4 to 2e-3). The Hessian sketches, GPTQ/YAQA error propagation and the CPU-vs-GPU gates need f32.

The switch is MLX's config "MLX_ENABLE_TF32" (mlx/config.cpp): the environment is read once, at the first matmul of the
process, into the process-wide config; so this module sets it before anything imports mlx through it, and
check_f32_matmul() proves at run time that the three matmul paths are full f32 (it fails if some earlier code ran a
matmul first, or a config hook overrides it). Only float32 matmuls change: bf16/f16 work (the model's forward) is
unaffected.

nax_f32_scope() turns the switch on for the calling thread only (mx.config.scoped_update), and MLX reads it when a
matmul is evaluated (gpu::eval runs on the calling thread), not when it is built. Sketch B's split-precision path
(formats/yaqa_gram.py) evaluates only its own matmuls inside the scope, each operand exactly bf16 or split into
hi = bf16(x) + lo, so the matrix units run them; check_split_matmul() measures that path before it is used.
"""
from __future__ import annotations

import contextlib
import os

os.environ["MLX_ENABLE_TF32"] = "0"

try:
    import mlx.core as mx
except Exception:  # pragma: no cover  (no MLX installed)
    mx = None  # type: ignore

_CHECKED = False


def check_f32_matmul(force: bool = False) -> None:
    """Raise unless f32 matmul, gather_mm and segmented_mm keep full f32 inputs here (once per process).

    Every input is 1 + 2^-12 (exact in f32; TF32, 10 mantissa bits, rounds or cuts it to 1), times ones, over 128
    terms: f32 gives 128 + 2^-5 exactly, in any summation order (every partial sum j (1 + 2^-12), j <= 128, needs at
    most 20 significant bits), TF32 gives 128.
    The shapes are tile-sized, so a NAX path is the one exercised wherever MLX would pick it.
    """
    global _CHECKED
    if _CHECKED and not force:
        return
    if mx is None:
        raise RuntimeError(
            "MLX is not installed or unavailable. GPU quantization and Hessian collection require "
            "Apple Silicon macOS with MLX installed (pip install -r tools/quantize/requirements.txt)."
        )
    n = 128
    want = n * (1.0 + 2.0**-12)
    a = mx.full((n, n), 1.0 + 2.0**-12, dtype=mx.float32)
    b = mx.ones((n, n), dtype=mx.float32)
    inds = mx.array([0] * (n // 2) + [1] * (n // 2), dtype=mx.uint32)
    seg = mx.array([[0, n // 2], [n // 2, n]], dtype=mx.int32)
    got = {
        "matmul": a @ b,
        "gather_mm": mx.gather_mm(a[:, None, :], mx.stack([b, b]), rhs_indices=inds, sorted_indices=True),
    }
    if hasattr(mx, "segmented_mm"):
        # [2, n, n]: each half of the n rows summed over, so each entry is (n / 2) (1 + 2^-12); doubled to compare
        got["segmented_mm"] = 2 * mx.segmented_mm(a.T, b, seg)
    wants = {k: want for k in got}
    # A production shape too (a build could pick NAX/TF32 by shape): yaqa_gpu's batched
    # [256, 64, 2048] @ [256, 2048, 512]. Over 2,048 terms every partial sum j (1 + 2^-12) needs at most 24
    # significant bits, so f32 is still exact (2048 + 0.5); TF32 gives 2048.
    kb = 2048
    got["batched [256,64,2048]@[256,2048,512]"] = mx.matmul(
        mx.full((256, 64, kb), 1.0 + 2.0**-12, dtype=mx.float32), mx.ones((256, kb, 512), dtype=mx.float32))
    wants["batched [256,64,2048]@[256,2048,512]"] = kb * (1.0 + 2.0**-12)
    bad = []
    for name, v in got.items():
        v = mx.array(v, dtype=mx.float32)
        lo, hi = float(mx.min(v).item()), float(mx.max(v).item())
        if lo != wants[name] or hi != wants[name]:
            bad.append(f"{name} gives {lo!r}..{hi!r}, want {wants[name]!r}")
    if bad:
        raise RuntimeError(
            "MLX f32 matmuls are not full f32 (TF32?): " + "; ".join(bad)
            + f". MLX_ENABLE_TF32={os.environ.get('MLX_ENABLE_TF32')!r}; import mlx through formats/mlx_f32.py before any matmul runs"
        )
    _CHECKED = True


@contextlib.contextmanager
def nax_f32_scope():
    """Float32 matmuls evaluated in this block, on this thread, run on the matrix units (NAX, reduced-precision
    operands, f32 accumulation). Evaluate only split-aware work inside (formats/yaqa_gram.py)."""
    if mx is None:
        raise RuntimeError(
            "MLX is not installed or unavailable. Install Apple Silicon MLX "
            "(pip install -r tools/quantize/requirements.txt)."
        )
    if not hasattr(mx, "config"):
        raise RuntimeError("this MLX version lacks mx.config.scoped_update (upgrade MLX, e.g. mlx>=0.30)")
    with mx.config.scoped_update(MLX_ENABLE_TF32=1):
        yield


def check_split_matmul() -> dict:
    """Measure the matrix units' float32 path inside nax_f32_scope() before sketch B's split path uses it; raise
    unless it is fit. Returns the measured numbers (the caller logs them).

    1. engaged: plain f32 operands lose mantissa bits in the scope (1 + 2^-12 times ones over 128 terms gives 128,
       not 128 + 2^-5), so the scope really reaches the matrix units, for matmul, batched matmul and segmented_mm.
    2. exact on bf16 operands, accumulated in f32, over f32's exponent range: (1 + 2^-7) times ones over 2,048 terms
       is 2,064 exactly (partial sums need 18 bits), also scaled by 2^-60 and 2^+60 (a narrow-exponent format fails).
    3. the split product (hi.hi + hi.lo + lo.hi, hi = bf16(x)) of random f32 operands against float64: error at most
       2e-5 relative to the largest entry; the unsplit product's error is logged beside it.
    After the scope, check_f32_matmul(force=True) proves the process is back to full f32.
    """
    import numpy as np

    if mx is None:
        raise RuntimeError(
            "MLX is not installed or unavailable. GPU quantization and Hessian collection require "
            "Apple Silicon macOS with MLX installed (pip install -r tools/quantize/requirements.txt)."
        )
    out = {}
    n, kb = 128, 2048
    seg = mx.array([[0, n // 2], [n // 2, n]], dtype=mx.int32)
    rng = np.random.default_rng(11)
    A = rng.standard_normal((256, 2048)).astype(np.float32)
    B = rng.standard_normal((2048, 256)).astype(np.float32)
    ref = A.astype(np.float64) @ B.astype(np.float64)
    with nax_f32_scope():
        a = mx.full((n, n), 1.0 + 2.0**-12, dtype=mx.float32)
        b = mx.ones((n, n), dtype=mx.float32)
        eng = {"matmul": a @ b, "batched": mx.matmul(mx.stack([a, a]), mx.stack([b, b])),
               "segmented_mm": 2 * mx.segmented_mm(a.T, b, seg)}
        a7 = mx.full((n, kb), 1.0 + 2.0**-7, dtype=mx.float32)
        o7 = mx.ones((kb, n), dtype=mx.float32)
        segk = mx.array([[0, kb // 2], [kb // 2, kb]], dtype=mx.int32)
        exact = {"matmul": a7 @ o7, "batched": mx.matmul(mx.stack([a7, a7]), mx.stack([o7, o7])),
                 "segmented_mm": 2 * mx.segmented_mm(a7, o7, segk),
                 "matmul x 2^-60": (a7 * 2.0**-60) @ o7 * 2.0**60, "matmul x 2^60": (a7 * 2.0**60) @ o7 * 2.0**-60}
        Am, Bm = mx.array(A), mx.array(B)
        Ah, Bh = Am.astype(mx.bfloat16).astype(mx.float32), Bm.astype(mx.bfloat16).astype(mx.float32)
        split = mx.concatenate([Ah, Ah, Am - Ah], 1) @ mx.concatenate([Bh, Bm - Bh, Bh], 0)
        plain = Am @ Bm
        mx.eval(list(eng.values()) + list(exact.values()) + [split, plain])
    bad = []
    for k, v in eng.items():
        got = float(mx.max(v).item())
        out[f"engaged {k}"] = got
        if got != 128.0:
            bad.append(f"{k}: plain f32 operands give {got!r} in the scope, want 128 (the matrix units' reduced inputs): "
                       "the scope does not reach the matrix units here")
    want = kb * (1.0 + 2.0**-7)
    for k, v in exact.items():
        lo, hi = float(mx.min(v).item()), float(mx.max(v).item())
        if lo != want or hi != want:
            bad.append(f"{k}: bf16 operands give {lo!r}..{hi!r}, want {want!r} (exact products, f32 sums)")
    scale = float(np.max(np.abs(ref)))
    out["split err"] = float(np.max(np.abs(np.array(split).astype(np.float64) - ref)) / scale)
    out["unsplit err"] = float(np.max(np.abs(np.array(plain).astype(np.float64) - ref)) / scale)
    if not out["split err"] <= 2e-5:
        bad.append(f"split product error {out['split err']:.2e} > 2e-5")
    check_f32_matmul(force=True)
    if bad:
        raise RuntimeError("the matrix units' f32 path is not fit for the split sums: " + "; ".join(bad))
    return out
