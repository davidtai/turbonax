#!/usr/bin/env python3
"""hint8_gptq_gpu_test.py [case ...]: behaviour tests of HINT8 GPTQ on the GPU (formats/gpu_lut.py gptq_hint8_rows_gpu)
against the CPU rounder (formats/block_lut.py gptq_hint8_rows), on the real code paths. Needs MLX Metal: run on a box,
through its GPU queue, never on the laptop.

  identity   H = I (full and 256-block form): GPTQ has no feedback, so the GPU codes equal the RTN codes
             (quantize_hint8_2d_from_rot) byte for byte, and the scales are the RTN scales (a / 127) bit for bit
  full       a planted W [96, 1024] and a correlated full H [1024, 1024]: the same scales bit for bit; codes match the
             CPU's on >= 99% of entries; the GPU's Hessian-weighted output error tr(E H E^T) is within 1% of the CPU's
             (the GPU sweep is float32, the CPU's float64: op order only)
  blocks     the same on a 256-block-diagonal H [4, 256, 256]
  marker     hint8_rounding_summary names where the sweep ran (gptq_sweep), cpu and gpu apart
  factor     the GPU factor (hint8_gptq_plan_gpu, f32 blocked Cholesky + triangular inverse) against the CPU's
             (hint8_gptq_plan, float64): the same act-order columns, R within 1e-4 relative (Frobenius); an indefinite
             H is refused by name (GptqFactorError), never factored
  gram       finish_gram_gpu (pairwise f32 sum of the parts, then B (S H S) B^T as GPU matmuls) against collect_h1.py
             rotate_gram_full on the float64 sum: max |difference| / max |H| <= 1e-5

The full and blocks cases run the default GPU path: factor and sweep both on the GPU.

Exit 0: every case passed; 1: a case failed."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.dont_write_bytecode = True

import numpy as np  # noqa: E402

from formats.block_lut import GptqFactorError, gptq_hint8_rows, hint8_gptq_plan  # noqa: E402
from formats.gpu_lut import finish_gram_gpu, gptq_hint8_rows_gpu, hint8_gptq_plan_gpu  # noqa: E402
import quantize_hint4l as qh  # noqa: E402


def _planted(rows: int, k: int, seed: int):
    rng = np.random.default_rng(seed)
    w = (rng.standard_t(4, size=(rows, k)) * 0.02).astype(np.float32)
    x = rng.standard_normal((4 * k, k)) @ (np.eye(k) + 0.3 * rng.standard_normal((k, k)) / np.sqrt(k))
    x[:, : k // 8] *= 5.0  # a few strong input channels, as real activations have
    return w, x.T @ x / x.shape[0]


def _proxy(w, q, s_rows, h):
    """tr(E H E^T), E = W - dequant(q), s_rows [rows, K // 256] (gptq_hint8_rows's scale layout)."""
    e = w.astype(np.float64) - qh.dequantize_hint8(q, np.ascontiguousarray(s_rows.T))
    return float(np.einsum("ij,jk,ik->", e, h, e))


def _blocks(h, k):
    nb = k // 256
    return np.stack([h[b * 256:(b + 1) * 256, b * 256:(b + 1) * 256] for b in range(nb)])


def case_identity() -> bool:
    w, _ = _planted(64, 1024, 1)
    q_rtn, s_rtn = qh.quantize_hint8_2d_from_rot(w)
    ok = True
    for name, h in (("full", np.eye(1024)), ("blocks", np.stack([np.eye(256)] * 4))):
        q, s = gptq_hint8_rows_gpu(w, h, damp=0.01, actorder=True)
        same_q = bool(np.array_equal(q, q_rtn))
        same_s = bool(np.array_equal(np.ascontiguousarray(s.T), s_rtn))
        print(f"identity {name}: codes equal RTN {same_q}, scales equal RTN {same_s}")
        ok &= same_q and same_s
    return ok


def _compare(name: str, w, h_arg, h_full) -> bool:
    q_c, s_c = gptq_hint8_rows(w, h_arg, damp=0.01, actorder=True)
    q_g, s_g = gptq_hint8_rows_gpu(w, h_arg, damp=0.01, actorder=True)
    match = float(np.mean(q_c == q_g))
    p_c, p_g = _proxy(w, q_c, s_c, h_full), _proxy(w, q_g, s_g, h_full)
    q_r, s_r = qh.quantize_hint8_2d_from_rot(w)
    p_r = _proxy(w, q_r, s_r.T, h_full)
    ok = bool(np.array_equal(s_c, s_g)) and match >= 0.99 and p_g <= p_c * 1.01 and p_g < p_r
    print(f"{name}: scales equal {np.array_equal(s_c, s_g)}, codes match {match:.5f}, proxy cpu {p_c:.6e} gpu {p_g:.6e} "
          f"(gpu/cpu {p_g / p_c:.5f}), rtn {p_r:.6e}: {'ok' if ok else 'FAIL'}")
    return ok


def case_full() -> bool:
    w, h = _planted(96, 1024, 2)
    return _compare("full", w, h, h)


def case_blocks() -> bool:
    w, h = _planted(96, 1024, 3)
    hb = _blocks(h, 1024)
    hfull_blockdiag = np.zeros_like(h)
    for b in range(4):
        hfull_blockdiag[b * 256:(b + 1) * 256, b * 256:(b + 1) * 256] = hb[b]
    return _compare("blocks", w, hb, hfull_blockdiag)


def case_marker() -> bool:
    t = [{"name": "a.weight", "format": "hint8", "rounding": "gptq"}]
    cpu = qh.hint8_rounding_summary(t, None, "gptq")["gptq_sweep"]
    gpu = qh.hint8_rounding_summary(t, None, "gptq", gpu=True)["gptq_sweep"]
    ok = cpu.startswith("cpu") and gpu.startswith("gpu")
    print(f"marker: cpu {cpu!r}, gpu {gpu!r}: {'ok' if ok else 'FAIL'}")
    return ok


def case_factor() -> bool:
    _w, h = _planted(8, 1024, 4)
    (c_cpu, r_cpu), = hint8_gptq_plan(h, 1024, 0.01, True)
    (c_gpu, r_gpu), = hint8_gptq_plan_gpu(h, 1024, 0.01, True)
    r_gpu = np.array(r_gpu, dtype=np.float64)
    rel = float(np.linalg.norm(r_gpu - r_cpu) / np.linalg.norm(r_cpu))
    same_cols = bool(np.array_equal(c_cpu, c_gpu))
    upper = bool(np.all(np.tril(r_gpu, -1) == 0.0))
    try:
        hint8_gptq_plan_gpu(-np.eye(256) - 0.5, 256, 0.01, True)
        refused = False
    except GptqFactorError:
        refused = True
    ok = same_cols and rel <= 1e-4 and upper and refused
    print(f"factor: same columns {same_cols}, R rel err {rel:.3e}, upper {upper}, indefinite refused {refused}: "
          f"{'ok' if ok else 'FAIL'}")
    return ok


def case_gram() -> bool:
    import collect_h1

    rng = np.random.default_rng(5)
    k = 1024
    parts = []
    for _ in range(6):
        x = rng.standard_normal((512, k)).astype(np.float32)
        x[:, :16] *= 30.0
        parts.append((x.T @ x).astype(np.float32))
    ref = collect_h1.rotate_gram_full(sum(p.astype(np.float64) for p in parts) / 3072.0)
    got = np.array(finish_gram_gpu(parts, 3072, k), dtype=np.float64)
    err = float(np.max(np.abs(got - ref)) / np.max(np.abs(ref)))
    ok = err <= 1e-5
    print(f"gram: max |gpu - cpu f64| / max |H| {err:.3e}: {'ok' if ok else 'FAIL'}")
    return ok


CASES = {"identity": case_identity, "full": case_full, "blocks": case_blocks, "marker": case_marker,
         "factor": case_factor, "gram": case_gram}

if __name__ == "__main__":
    names = sys.argv[1:] or list(CASES)
    bad = [n for n in names if not CASES[n]()]
    print("hint8_gptq_gpu_test:", "FAIL " + " ".join(bad) if bad else "ok")
    sys.exit(1 if bad else 0)
