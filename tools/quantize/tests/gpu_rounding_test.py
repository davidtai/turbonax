#!/usr/bin/env python3
"""The GPU rounding path's own checks (box only: MLX Metal). Planted inputs, seconds each:

  factor      gpu_gptq_prepare against the reference's float64 step (_gptq_prepare_full): the same act-order, and R close
  ties        act-order with tied group means keeps numpy's mergesort order, for 16-column groups and single columns
  pad         gpu_chol_inv on an n that is not a multiple of 32 (the identity padding) against numpy
  refuse      a matrix with no Cholesky factor at any damping raises GptqFactorError by name
  identity    H = I: the full-K chunked path and the 256-block path give the same codes and selectors (the chunk
              plumbing, the processing order and the trailing feedback, exercised with nothing to feed)
  planted     a correlated full H: the GPU's proxy is within 1% of the float64 reference's and below RTN's
Exit 0 when every check passes.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from formats import block_lut as bl  # noqa: E402
from tests.reference import rounders as ref  # noqa: E402
from formats import gpu_lut as gl  # noqa: E402
from formats.mlx_f32 import mx  # noqa: E402

RESULTS = []


def case(name: str, ok: bool, msg: str) -> None:
    RESULTS.append(ok)
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: {msg}", flush=True)


def planted_h(K: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((2 * K, K)) @ (np.eye(K) + 0.3 * rng.standard_normal((K, K)) / np.sqrt(K))
    X *= np.exp(rng.standard_normal(K))[None, :]  # uneven column scales: a real act-order
    return X.T @ X / (2 * K)


def proxy(W, q, sc_bm, H):
    D = W.astype(np.float64) - (q.astype(np.float64).reshape(W.shape[0], -1, 256) * sc_bm.T[:, :, None]).reshape(W.shape)
    return float(np.sum((D @ H) * D) / np.sum((W @ H) * W))


def factor() -> None:
    H = planted_h(512)
    _Hd, _sbo, perm_c, R_c, obs_c, hd_c = ref._gptq_prepare_full(H, 0.01, True, 16)
    p = gl.gpu_gptq_prepare(mx.array(H.astype(np.float32))[None], 0.01, True, 16)
    perm_g = np.array(p["perm"][0])
    R_g = np.array(p["r"][0]).astype(np.float64)
    rel = float(np.max(np.abs(R_g - R_c)) / np.max(np.abs(R_c)))
    ok = np.array_equal(perm_g, perm_c) and rel < 1e-4
    case("factor", ok, f"act-order equal {np.array_equal(perm_g, perm_c)}; max |R_gpu - R_f64| / max |R| = {rel:.2e}")


def ties() -> None:
    rng = np.random.default_rng(5)
    ok_all, msgs = True, []
    for g in (16, 1):
        d = rng.choice([1.0, 2.0, 3.0], size=512)  # few distinct values: many exact ties
        H = np.diag(np.repeat(d[: 512 // g], g) if g > 1 else d)
        _Hd, _sbo, perm_c, _R, _o, _h = ref._gptq_prepare_full(H, 0.01, True, g)
        p = gl.gpu_gptq_prepare(mx.array(H.astype(np.float32))[None], 0.01, True, g)
        same = np.array_equal(np.array(p["perm"][0]), perm_c)
        ok_all = ok_all and same
        msgs.append(f"group {g}: {'equal' if same else 'DIFFERS'}")
    case("ties", ok_all, "; ".join(msgs))


def pad() -> None:
    rng = np.random.default_rng(1)
    A = rng.standard_normal((300, 300))
    A = A @ A.T / 300 + np.eye(300)
    X, ok = gl.gpu_chol_inv(mx.array(A.astype(np.float32))[None])
    want = np.linalg.inv(np.linalg.cholesky(A))
    rel = float(np.max(np.abs(np.array(X[0]) - want)) / np.max(np.abs(want)))
    case("pad", bool(ok[0].item()) and rel < 1e-4, f"n=300: max rel {rel:.2e}, ok {bool(ok[0].item())}")


def refuse() -> None:
    H = -np.eye(512)
    try:
        gl.gpu_gptq_factors(H, 16, 256, 0.01, True, 2, where="planted bad H")
        case("refuse", False, "no error")
    except bl.GptqFactorError as e:
        case("refuse", "planted bad H" in str(e), str(e)[:120])


def identity() -> None:
    rng = np.random.default_rng(2)
    W = rng.standard_normal((96, 1024)).astype(np.float32) * 0.02
    lut = bl.default_lut_for_group(16)
    al = (0.9, 1.0, 1.1)
    full = gl.pack_lut_gptq_b256f_gpu(W, np.eye(1024), 16, lut, alphas=al, cd_iters=2)
    blk = gl.pack_lut_gptq_b256f_gpu(W, np.stack([np.eye(256)] * 4), 16, lut, alphas=al, cd_iters=2)
    same_codes = np.array_equal(full[0], blk[0]) and np.array_equal(full[1], blk[1])
    srel = float(np.max(np.abs(full[2] - blk[2]) / blk[2]))
    case("identity", same_codes and srel < 1e-6, f"codes and selectors equal {same_codes}; scales max rel {srel:.1e}")


def planted() -> None:
    K = 1024
    H = planted_h(K, 3)
    rng = np.random.default_rng(4)
    W = (rng.standard_normal((256, K)) * 0.02).astype(np.float32)
    lut = bl.default_lut_for_group(16)
    al = (0.82, 0.88, 0.94, 1.00, 1.06, 1.12)
    c_c, m_c, s_c, q_c = ref.pack_lut_gptq_full_k(W, H, 16, lut, 0.01, False, True, al, 2)
    c_g, m_g, s_g, q_g = gl.pack_lut_gptq_b256f_gpu(W, H, 16, lut, 0.01, False, True, al, 2)
    _c, _m, s_r, q_r = ref.pack_lut_b256f(W, 16, lut, passes=2, alphas=(0.9, 1.0, 1.1))
    pc, pg, pr = proxy(W, q_c, s_c, H), proxy(W, q_g, s_g, H), proxy(W, q_r, s_r, H)
    ok = pg <= pc * 1.01 and pg < pr
    case("planted", ok, f"proxy f64 {pc:.5e}, gpu {pg:.5e} (x{pg / pc:.4f}), rtn {pr:.5e}; codes match "
                        f"{np.mean(q_c == q_g):.4f}")


def main() -> int:
    if not gl.is_gpu_available():
        print("no MLX Metal GPU")
        return 1
    for f in (factor, ties, pad, refuse, identity, planted):
        f()
    print(f"{sum(RESULTS)}/{len(RESULTS)} passed")
    return 0 if all(RESULTS) else 1


if __name__ == "__main__":
    sys.exit(main())
