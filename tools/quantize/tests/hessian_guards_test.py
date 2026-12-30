#!/usr/bin/env python3
"""hessian_guards_test.py [case ...]: behaviour tests for the Hessian audit's fixes (2026-12-13), each on the real code
path at its boundary. Every case was red on 3d2c6fd (the audited tree) and is green after its fix.

  factor-cpu     a Hessian block with no Cholesky factor at any damping is refused by name on the CPU path
                 (_gptq_prepare_blocks), never rounded with an identity factor; a positive definite block still factors
  factor-gpu     the same on the GPU path's factor preparation (gpu_lut.gpu_gptq_factors; needs MLX)
  missing-h      with --hessians given, a trunk or expert tensor whose Hessian is not there is refused by name (HINT4L
                 and HINT8 alike, through tensor_hessian, the one owner); an MTP head tensor is rounded RTN only under
                 --rtn-without-hessian mtp, and recorded; without --hessians (an RTN build) nothing is refused
  expert-dtype   collect_h1's per-expert blocks are exact for inputs that are not exactly bf16 (f32 activations are
                 summed outside the matrix units' scope); needs MLX
  forward        collect_h1.py collect resolves to omlx (oMLX's forward, the one every shipped pack's H1 came from),
                 and refuses the removed --forward e2e option.
  hint8-actorder HINT8 GPTQ orders columns one at a time by descending Hessian diagonal (GPTQ's act-order; HINT8 has
                 no selector groups): its codes equal a textbook per-column GPTQ (Frantar et al. 2023, Algorithm 1,
                 act-order, no lazy batch) on a planted W and H, full and block form
  sweep-only     GPTAQ's switch (--sweep-only, cd_iters None): the rounders' output equals the GPTQ sweep's own output
                 (scale search + sweep, no coordinate descent, no refit) byte for byte, on the CPU (block and full-K
                 form) and on the GPU (sweep-only-cpu, sweep-only-gpu); the refit-only setting (cd_iters 0) differs from
                 it in every form; round_settings refuses --sweep-only with --cd-iters, and the marker's post_sweep names
                 the switch. sweep-only-sketch: round_settings refuses --sweep-only by name with any sketch rounding
                 (--rounding gptq --sketch, an in-memory sketch store, --rounding yaqa), whose rounder has no such form
  records        a Hessian dir without the collector's meta.json is refused (the pack could not name its source); a
                 calibration record whose sha256 is not its tokens file's is refused; the collector records every H1
                 file's sha256 (links by target). The layers splice's pack_name is covered by the oracle (case 12)

The alloc-step case (alloc_sens.py layers' proxy ratios) is not here: this branch leaves out alloc_sens.py, the
experimental per-layer allocation tool, and the case tests only that tool. It lives with alloc_sens.py on
quantize/per-layer.

Run on a box (CPU; factor-gpu needs MLX), never on the laptop. Exit 0: every case passed; 1: a case failed."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.dont_write_bytecode = True

import numpy as np  # noqa: E402

FAILS = []


def case(name, ok, detail):
    print(f"{'PASS' if ok else 'FAIL'} {name}: {detail}", flush=True)
    if not ok:
        FAILS.append(name)


def refused(fn):
    """(refused by a named error, its message) for fn()."""
    try:
        fn()
    except Exception as e:  # noqa: BLE001 (the case reads the message)
        return "Refused" in str(e) and "Hessian" in str(e), f"{type(e).__name__}: {str(e)[:160]}"
    return False, "no error: the block was rounded with an identity factor"


def bad_blocks():
    """Two 256 x 256 blocks: the first positive definite, the second negative definite (no factor at any damping)."""
    rng = np.random.default_rng(0)
    x = rng.standard_normal((512, 256))
    return np.stack([x.T @ x / 512, -np.eye(256)])


def factor_cpu():
    from tests.reference.rounders import _gptq_prepare_blocks

    ok, msg = refused(lambda: _gptq_prepare_blocks(bad_blocks(), 0.01, True, 16))
    good = _gptq_prepare_blocks(bad_blocks()[:1], 0.01, True, 16)
    case("factor-cpu", ok and np.all(np.isfinite(good[2][0][2])), msg)


def factor_gpu():
    from formats.gpu_lut import gpu_gptq_factors

    ok, msg = refused(lambda: gpu_gptq_factors(bad_blocks(), 16, 256, 0.01, True, 2))
    good = gpu_gptq_factors(bad_blocks()[:1], 16, 256, 0.01, True, 1)
    case("factor-gpu", ok and bool(np.all(np.isfinite(np.array(good["r"])))), msg)


def missing_h():
    import tempfile

    import quantize_hint4l as qh

    with tempfile.TemporaryDirectory() as td:
        hd = Path(td)
        np.save(hd / "layers.0.self_attn.o_proj.npy", np.eye(4096, dtype=np.float32))
        kw = dict(shared_bank_hessian=False, min_expert_tokens=None, expert_h_shrink=False)
        trunk = "model.language_model.layers.0.linear_attn.out_proj.weight"
        bank = "model.language_model.layers.0.mlp.experts.gate_up_proj"
        mtp = "mtp.layers.0.mlp.experts.gate_up_proj"
        r1, m1 = refused_any(lambda: qh.tensor_hessian(hd, None, trunk, "trunk_2d", [2048, 4096], **kw))
        r2, m2 = refused_any(lambda: qh.tensor_hessian(hd, None, bank, "expert_3d", [256, 1024, 2048], **kw))
        r3, _ = refused_any(lambda: qh.tensor_hessian(hd, None, mtp, "expert_3d", [256, 1024, 2048], **kw))
        h4, rec4 = qh.tensor_hessian(hd, None, mtp, "expert_3d", [256, 1024, 2048], rtn_without_hessian="mtp", **kw)
        h5, _ = qh.tensor_hessian(hd, None, "model.language_model.layers.0.self_attn.o_proj.weight", "trunk_2d",
                                  [2048, 4096], **kw)
        h6, _ = qh.tensor_hessian(None, None, trunk, "trunk_2d", [2048, 4096], **kw)
        r7, _ = refused_any(lambda: qh.tensor_hessian(hd, None, trunk, "trunk_2d", [2048, 4096],
                                                      rtn_without_hessian="mtp", **kw))
    case("missing-h", r1 and r2 and r3 and h4 is None and rec4.get("rtn") and h5 is not None and h6 is None and r7,
         f"trunk refused {r1} ({m1}); bank refused {r2}; MTP refused without the opt-in {r3}, trunk refused under mtp {r7}, RTN recorded with it "
         f"{bool(rec4.get('rtn'))}; a present H loads {h5 is not None}; an RTN build refuses nothing {h6 is None}")


def refused_any(fn):
    try:
        fn()
    except Exception as e:  # noqa: BLE001
        return "Refused" in str(e), f"{type(e).__name__}: {str(e)[:120]}"
    return False, "no error"


def expert_dtype():
    import collect_h1 as ch
    from formats.mlx_f32 import mx

    rng = np.random.default_rng(1)
    x = rng.standard_normal((96, 512)).astype(np.float32) * 3.0  # f32 values, not exactly bf16
    inds = np.repeat(np.arange(3), 32)
    sums = ch.Sums([], nax=True)
    sums.n_experts = 3
    sums.tap_experts("L", mx.array(x), mx.array(x[:, :256]), mx.array(inds.astype(np.uint32)))
    sums.flush()
    got = np.array(sums.experts["L.mlp.experts.gate_up_proj"]["sum"]).astype(np.float64)
    worst = 0.0
    for e in range(3):
        xe = x[inds == e].astype(np.float64)
        for b in range(2):
            w = xe[:, b * 256:(b + 1) * 256].T @ xe[:, b * 256:(b + 1) * 256]
            worst = max(worst, float(np.max(np.abs(got[e, b] - w)) / np.max(np.abs(w))))
    case("expert-dtype", worst < 2e-6, f"worst relative block error {worst:.2e} for f32 inputs (want < 2e-6)")


def forward():
    import collect_h1 as ch

    base = ["collect", "--model", "/nonexistent", "--tokens", "/nonexistent.npy", "--out", "/nonexistent-out"]
    bare = ch.build_parser().parse_args(base).forward
    refused_e2e = False
    try:
        ch.build_parser().parse_args(base + ["--forward", "e2e"])
    except SystemExit:
        refused_e2e = True
    case("forward", bare == "omlx" and refused_e2e,
         f"a bare collect resolves to {bare!r} (want 'omlx'); --forward e2e refused={refused_e2e}")


def ref_gptq_int8(W, H, damp):
    """Textbook GPTQ onto the HINT8 grid: symmetrize, damp, per-column act-order, R = chol(H^-1)^T, one column at a
    time with the full update (no lazy batch)."""
    from tests.reference.rounders import hint8_scales

    s, inv = hint8_scales(W.astype(np.float32))
    H = 0.5 * (H + H.T)
    H = H + np.eye(H.shape[0]) * damp * np.mean(np.diag(H))
    perm = np.argsort(-np.diag(H), kind="mergesort")
    R = np.linalg.cholesky(np.linalg.inv(H[np.ix_(perm, perm)])).T
    Wp = W.astype(np.float64)[:, perm].copy()
    q = np.empty(W.shape, dtype=np.int8)
    for p in range(len(perm)):
        c = int(perm[p])
        b = c // 256
        qf = np.clip(np.rint(Wp[:, p].astype(np.float32) * inv[:, b]), -127, 127)
        q[:, c] = qf.astype(np.int8)
        e = (Wp[:, p] - qf.astype(np.float64) * s[:, b].astype(np.float64)) / R[p, p]
        Wp[:, p + 1:] -= np.outer(e, R[p, p + 1:])
    return q


def hint8_actorder():
    from tests.reference.rounders import gptq_hint8_rows

    rng = np.random.default_rng(5)
    W = rng.standard_normal((12, 512)).astype(np.float32)
    X = rng.standard_normal((2048, 512)) * rng.uniform(0.2, 3.0, 512)[None, :]  # distinct column energies
    X[:, 1::2] += 0.7 * X[:, 0::2]  # coupled columns, so the order changes the codes
    H = X.T @ X / X.shape[0]
    q_full, _ = gptq_hint8_rows(W, H, 0.01, True)
    want_full = ref_gptq_int8(W, H, 0.01)
    Hb = np.stack([H[b * 256:(b + 1) * 256, b * 256:(b + 1) * 256] for b in range(2)])
    q_blk, _ = gptq_hint8_rows(W, Hb, 0.01, True)
    want_blk = np.concatenate([ref_gptq_int8(W[:, b * 256:(b + 1) * 256], Hb[b], 0.01) for b in range(2)], axis=1)
    f1 = float(np.mean(q_full == want_full))
    f2 = float(np.mean(q_blk == want_blk))
    case("hint8-actorder", f1 == 1.0 and f2 == 1.0, f"codes equal to per-column act-order GPTQ: full {f1:.4f}, blocks {f2:.4f}")


def planted_wh(seed=11, rows=24, K=512):
    rng = np.random.default_rng(seed)
    W = rng.standard_normal((rows, K)).astype(np.float32)
    X = rng.standard_normal((2048, K)) * rng.uniform(0.3, 2.0, K)[None, :]
    X[:, 1::2] += 0.5 * X[:, 0::2]
    H = X.T @ X / X.shape[0]
    Hb = np.stack([H[b * 256:(b + 1) * 256, b * 256:(b + 1) * 256] for b in range(K // 256)])
    return W, H, Hb


def same_bytes(a, b):
    return len(a) == len(b) and all(np.asarray(x).tobytes() == np.asarray(y).tobytes() for x, y in zip(a, b))


def sweep_only_cpu():
    import argparse

    import quantize_hint4l as qh
    from tests.reference import rounders as bl

    W, H, Hb = planted_wh()
    al = (0.90, 1.0, 1.10)
    lut = bl.default_lut_for_group(16)
    rows, K = W.shape
    nb, ns = K // 256, 16
    # the sweep alone, block form
    Hw, hd, fac = bl._gptq_prepare_blocks(Hb, 0.01, True, 16)
    sc = bl._init_scales_h_weighted(W, hd, group_size=16, lut_i8=lut, alphas=al)
    idx, m, q = (np.empty((rows, nb, ns, 16), np.uint8), np.empty((rows, nb, ns), np.uint8),
                 np.empty((rows, nb, ns, 16), np.int8))
    bl._ldlq_sweep_blocks(W, fac, sc, lut, lut.astype(np.float64), 16, idx, m, q)
    want_b = bl._pack_tensors_from_assignments(idx, m, sc, q, rows, K, 16, bf16_outer=False, n_lut=lut.shape[0])
    got_b = bl.pack_lut_gptq_b256f(W, Hb, 16, alphas=al, cd_iters=None)
    refit_b = bl.pack_lut_gptq_b256f(W, Hb, 16, alphas=al, cd_iters=0)
    # the sweep alone, full-K form
    _H, sbo, cp, L, ow, hdo = bl._gptq_prepare_full(H, 0.01, True, 16)
    W64 = np.asarray(W, dtype=np.float64)
    scf = bl._init_scales_h_weighted(W64, hdo, group_size=16, lut_i8=lut, alphas=al)
    Wg = np.array(W64[:, cp], dtype=np.float64, copy=True)
    idx2, m2, q2 = (np.empty((rows, nb, ns, 16), np.uint8), np.empty((rows, nb, ns), np.uint8),
                    np.empty((rows, nb, ns, 16), np.int8))
    bl._ldlq_lut_sweep(Wg, L, ow, sbo, scf, lut, lut.astype(np.float64), 16, idx2, m2, q2)
    want_f = bl._pack_tensors_from_assignments(idx2, m2, scf, q2, rows, K, 16, bf16_outer=False, n_lut=lut.shape[0])
    got_f = bl.pack_lut_gptq_full_k(W, H, 16, alphas=al, cd_iters=None)
    refit_f = bl.pack_lut_gptq_full_k(W, H, 16, alphas=al, cd_iters=0)
    ns_ = argparse.Namespace(fast=False, sweep_only=True)
    cd_none = qh.round_settings(ns_)[4] is None
    try:
        qh.round_settings(argparse.Namespace(fast=False, sweep_only=True, cd_iters=3))
        refused = False
    except ValueError:
        refused = True
    rec = qh.post_sweep_record(None)
    ok = (same_bytes(got_b, want_b) and same_bytes(got_f, want_f) and not same_bytes(refit_b, want_b)
          and not same_bytes(refit_f, want_f) and cd_none and refused and "--sweep-only" in rec)
    case("sweep-only-cpu", ok, f"block form equal {same_bytes(got_b, want_b)}, full-K equal {same_bytes(got_f, want_f)}, "
         f"refit-only differs: block {not same_bytes(refit_b, want_b)}, full-K {not same_bytes(refit_f, want_f)}; "
         f"round_settings None {cd_none}, --cd-iters refused {refused}, marker '{rec}'")


def sweep_only_sketch():
    import argparse

    import quantize_hint4l as qh

    def refusal(ns, mem=False):
        try:
            qh.round_settings(ns, in_memory_sketch=mem)
        except ValueError as e:
            return "--sweep-only" in str(e)
        return False

    base = dict(fast=False, sweep_only=True, cd_iters=None)
    by_dir = refusal(argparse.Namespace(**base, rounding="gptq", sketch=Path("sketch-dir")))
    by_mem = refusal(argparse.Namespace(**base, rounding="gptq", sketch=None), mem=True)
    by_yaqa = refusal(argparse.Namespace(**base, rounding="yaqa", sketch=None))
    by_no_h = refusal(argparse.Namespace(**base, no_hessians=True))
    by_exp_g16b = refusal(argparse.Namespace(**base, expert_format="hint4l-g16b"))
    by_trk_g16b = refusal(argparse.Namespace(**base, trunk_format="hint4l-g16b"))
    plain = qh.round_settings(argparse.Namespace(**base, rounding="gptq", sketch=None))[4] is None
    sketched_default = qh.round_settings(argparse.Namespace(fast=False, cd_iters=None, rounding="gptq",
                                                            sketch=Path("sketch-dir")), in_memory_sketch=True)[4] == 2
    ok = (by_dir and by_mem and by_yaqa and by_no_h and by_exp_g16b and by_trk_g16b
          and plain and sketched_default)
    case("sweep-only-sketch", ok,
         f"refused by name: --sketch {by_dir}, in-memory {by_mem}, yaqa {by_yaqa}, --no-hessians {by_no_h}, "
         f"expert=hint4l-g16b {by_exp_g16b}, trunk=hint4l-g16b {by_trk_g16b}; plain {plain}; default {sketched_default}")


def options_guards():
    import argparse

    import quantize_hint4l as qh

    # F1: hint4l-g16-m6 removed from argparse choices.
    m6_refused = False
    try:
        qh.build_parser().parse_args(["--expert-format", "hint4l-g16-m6"])
    except SystemExit as e:
        m6_refused = e.code != 0

    # F1/F5: --lut-npy refused unless expert_format == hint4l-g16-m8, before any file is read.
    lut_non_m8_refused = False
    try:
        qh.convert_settings(argparse.Namespace(
            expert_format="hint4l-g16", lut_npy=Path("/nonexistent/lut.npy"), no_hessians=True,
        ))
    except ValueError as e:
        lut_non_m8_refused = "--lut-npy" in str(e)

    # Positive control: --lut-npy accepted with hint4l-g16-m8 (no file read inside convert_settings).
    m8_ok = qh.convert_settings(argparse.Namespace(
        expert_format="hint4l-g16-m8", lut_npy=Path("/nonexistent/lut.npy"), no_hessians=True,
    ))["lut_npy"] == Path("/nonexistent/lut.npy")

    ok = m6_refused and lut_non_m8_refused and m8_ok
    case("options-guards", ok,
         f"m6 refused {m6_refused}, --lut-npy with hint4l-g16 refused {lut_non_m8_refused}, m8 accepted {m8_ok}")


def sweep_only_gpu():
    from formats import block_lut as bl
    from formats import gpu_lut as gl
    from formats.mlx_f32 import mx

    W, H, Hb = planted_wh()
    al = (0.90, 1.0, 1.10)
    lut = bl.default_lut_for_group(16)
    rows, K = W.shape
    fac = gl.gpu_gptq_factors(Hb, 16, 256, 0.01, True, K // 256)
    s_, i_, m_, q_ = gl.gpu_gptq_sweep(mx.array(np.ascontiguousarray(W, dtype=np.float32)), fac, lut, 16, 256, al, False)
    want = gl._pack_outputs_on_gpu(i_, m_, q_, s_, rows, K, 16, 256, False, n_lut=lut.shape[0])
    got = gl.pack_lut_gptq_b256f_gpu(W, Hb, 16, alphas=al, cd_iters=None)
    refit = gl.pack_lut_gptq_b256f_gpu(W, Hb, 16, alphas=al, cd_iters=0)
    ok = same_bytes(got, want) and not same_bytes(refit, want)
    case("sweep-only-gpu", ok, f"equal to the GPU sweep alone {same_bytes(got, want)}, refit-only differs {not same_bytes(refit, want)}")


def records():
    import json
    import tempfile

    import collect_h1 as ch
    import quantize_hint4l as qh

    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        (td / "run" / "h1").mkdir(parents=True)
        (td / "run" / "sites").mkdir()
        np.save(td / "run" / "sites" / "a.in.npy", np.eye(4, dtype=np.float32))
        (td / "run" / "h1" / "a.npy").symlink_to("../sites/a.in.npy")
        r1, m1 = refused_any(lambda: qh.hessian_source(td / "run" / "h1"))
        (td / "run" / "meta.json").write_text(json.dumps({"forward": "omlx-0.8.5", "tool_commit": "x",
                                                          "sequence_range": [0, 8], "files": {}}))
        src = qh.hessian_source(td / "run" / "h1")
        files = ch.h1_files_record(td / "run")
        tok = td / "calib.npy"
        np.save(tok, np.zeros((2, 4), dtype=np.int32))
        Path(str(tok) + ".json").write_text(json.dumps({"id": "x", "sha256": "0" * 64}))
        try:
            ch.calib_record(tok)
            r2 = False
        except SystemExit as e:
            r2 = "refused" in str(e)
        Path(str(tok) + ".json").write_text(json.dumps({"id": "x", "sha256": ch.file_sha256(tok)}))
        ok3 = ch.calib_record(tok)[0]["id"] == "x"
    ok = (r1 and src["forward"] == "omlx-0.8.5" and src["sequence_range"] == [0, 8] and r2 and ok3
          and files.get("sites/a.in.npy", {}).get("sha256") and files.get("h1/a.npy") == {"link": "../sites/a.in.npy"})
    case("records", bool(ok), f"no meta refused {r1} ({m1}); a wrong calibration sha refused {r2}; files {files}")


CASES = {"factor-cpu": factor_cpu, "factor-gpu": factor_gpu, "missing-h": missing_h, "expert-dtype": expert_dtype,
         "forward": forward, "records": records, "options-guards": options_guards,
         "hint8-actorder": hint8_actorder, "sweep-only-cpu": sweep_only_cpu, "sweep-only-gpu": sweep_only_gpu,
         "sweep-only-sketch": sweep_only_sketch}


def main(a):
    for name in a or list(CASES):
        try:
            CASES[name]()
        except Exception as e:  # noqa: BLE001 (a case that cannot run is a failed case)
            case(name, False, f"{type(e).__name__}: {str(e)[:200]}")
    print(f"hessian_guards_test: {'ALL PASS' if not FAILS else 'FAILED: ' + ', '.join(FAILS)}")
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
