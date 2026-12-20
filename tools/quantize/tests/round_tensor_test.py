#!/usr/bin/env python3
"""round_tensor_test.py [case ...]: every rounding that writes a pack runs on the GPU through formats/gpu_lut.round_tensor
(DESIGN, "Proof"). Behaviour tests on the real code paths; box only (MLX Metal), never on the laptop.

  convert          quantize_hint4l.py's real main on a tiny checkpoint, twice (the standard recipe: HINT8 trunk with a
                   full K x K and a 256-block H, HINT4L experts per-expert, an MTP head at RTN; then a HINT4L trunk):
                   every quantized tensor went through round_tensor (one call each), no reference rounder
                   (tests.reference) is loaded afterwards, and the parser refuses --no-gpu, --gpu, --workers,
                   --no-actorder and --yaqa-mode by name
  splice           splice_trunk.py build on an RTN pack of that checkpoint: each HINT8 linear's RTN re-derivation and
                   its GPTQ through round_tensor, no reference rounder loaded; build's parser refuses --workers and
                   --no-actorder
  ngram            quantize_ple_ngram.py convert on a tiny two-head table: every row through round_tensor (rows summed
                   over the calls), the artifact verified, no reference rounder loaded; convert's and proxy's parsers
                   refuse --workers
  refusals         round_tensor refuses by name: act-order off; L4G16B with a full K x K H; a Hessian whose shape fits no
                   form; YAQA factors for a 2-D tensor; a form that is not a RoundForm
  scales           HINT8's scale rule on the GPU (gpu_lut.hint8_scale_of_amax) equals the reference (float64 quotients
                   rounded to f32, tests/reference) bit for bit for every finite f32 a >= 0 (zero and the floor
                   included), and hint8_scales_gpu on a tensor with zero and extreme blocks equals the reference's
  ancestry         require_round_tensor.sh (a box job's preflight) refuses a TurboNAX checkout without round_tensor's
                   commit (origin/main 25b193e) and accepts this one

The builder cases each run in their own process (sys.modules starts clean). Exit 0: every case passed."""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
QDIR = HERE.parent
sys.path.insert(0, str(QDIR))
sys.dont_write_bytecode = True

import numpy as np  # noqa: E402

PRE_ROUND_TENSOR = "25b193e5863c649cbf7e06e5a864d45358641579"  # origin/main before round_tensor
FAILS = []


def case(name, ok, detail):
    print(f"{'PASS' if ok else 'FAIL'} {name}: {detail}", flush=True)
    if not ok:
        FAILS.append(name)


def spy_round_tensor():
    """Replace gpu_lut.round_tensor with a recorder before any builder imports it; returns the call list."""
    import formats.gpu_lut as gl

    calls = []
    real = gl.round_tensor

    def spy(rot, h, form):
        hf = "none" if h is None else (type(h).__name__ if not isinstance(h, np.ndarray) else f"H{list(h.shape)}")
        calls.append({"shape": list(np.shape(rot)), "fmt": form.fmt, "h": hf})
        return real(rot, h, form)

    gl.round_tensor = spy
    return calls


def reference_loaded():
    return sorted(m for m in sys.modules if m == "tests.reference" or m.startswith("tests.reference."))


def parser_refuses(parse, flags):
    """{flag argv: refused with SystemExit} for each argv."""
    import contextlib
    import io

    out = {}
    for argv in flags:
        try:
            with contextlib.redirect_stderr(io.StringIO()):
                parse(argv)
            out[" ".join(argv[-2:])] = False
        except SystemExit:
            out[" ".join(argv[-2:])] = True
    return out


# ---- builders (each in its own process)

def builder_convert():
    calls = spy_round_tensor()
    import quantize_hint4l as qh
    from tests import standard_recipe_test as srt

    bad, n_tensors = [], 0
    with tempfile.TemporaryDirectory(prefix="rt_convert_") as td:
        root = Path(td)
        src, h1 = srt.recipe_inputs(root)
        # the trunk q_proj takes a full K x K H (collect_h1's trunk form); lm_head keeps its 256-blocks
        rng = np.random.default_rng(7)
        x = rng.standard_normal((2048, 512))
        np.save(h1 / "layers.0.self_attn.q_proj.npy", (x.T @ x / 2048).astype(np.float32))
        for i, extra in enumerate(([], ["--trunk-format", "hint4l-g16"])):
            dst = root / f"pack{i}"
            before = len(calls)
            rc = qh.main(["--src", str(src), "--dst", str(dst), "--hessians", str(h1)] + extra)
            rep = json.loads((dst / "hint4l_report.json").read_text())
            n = len(rep["tensors"])
            n_tensors += n
            got = len(calls) - before
            if rc != 0 or got != n:
                bad.append(f"run {i}: rc {rc}, {got} round_tensor calls for {n} quantized tensors")
    refused = parser_refuses(lambda a: qh.build_parser().parse_args(a), [
        ["--src", "s", "--no-gpu"], ["--src", "s", "--gpu"], ["--src", "s", "--workers", "4"],
        ["--src", "s", "--no-actorder"], ["--src", "s", "--yaqa-mode", "paper"]])
    loaded = reference_loaded()
    forms = sorted({(c["fmt"], len(c["shape"]), c["h"]) for c in calls})
    ok = not bad and not loaded and all(refused.values()) and n_tensors > 0
    case("convert", ok, f"{n_tensors} tensors, {len(calls)} round_tensor calls {bad or '(one each)'}; forms {forms}; "
                        f"reference loaded {loaded or 'none'}; parser refuses {refused}")


def builder_splice():
    calls = spy_round_tensor()
    import quantize_hint4l as qh
    import splice_trunk as sp
    from tests import standard_recipe_test as srt

    with tempfile.TemporaryDirectory(prefix="rt_splice_") as td:
        root = Path(td)
        src, h1 = srt.recipe_inputs(root)
        base = root / "base"
        rc0 = qh.main(["--src", str(src), "--dst", str(base), "--no-hessians", "--expert-format", "raw"])
        n0 = len(calls)
        dst = root / "spliced"
        rc = sp.main(["build", "--base", str(base), "--src", str(src), "--hessians", str(h1), "--dst", str(dst)])
        hr = json.loads((dst / "config.json").read_text())["hint4l_quant"]["hint8_rounding"]
        rc_check = sp.main(["check", "--base", str(base), "--dst", str(dst)])
    want = 2 * hr["gptq"] + hr["rtn"]  # each linear's RTN re-derivation, and GPTQ where it has an H
    got = len(calls) - n0
    refused = parser_refuses(lambda a: sp.build_parser().parse_args(a), [
        ["build", "--base", "b", "--src", "s", "--hessians", "h", "--dst", "d", "--workers", "4"],
        ["build", "--base", "b", "--src", "s", "--hessians", "h", "--dst", "d", "--no-actorder"]])
    loaded = reference_loaded()
    ok = rc0 == 0 and rc == 0 and rc_check == 0 and got == want and hr["gptq"] > 0 and not loaded and all(refused.values())
    case("splice", ok, f"build rc {rc}, check rc {rc_check}; {hr['gptq']} GPTQ + {hr['rtn']} RTN linears, "
                       f"{got} round_tensor calls (want {want}); reference loaded {loaded or 'none'}; parser refuses {refused}")


def ngram_source(root: Path, rows: int = 96, heads: int = 2):
    """A tiny Qwen4-form source: two n-gram shards of `rows` BF16 rows each, one head per shard, and the PLE tensors."""
    import quantize_hint4l as qh

    rng = np.random.default_rng(11)
    pre = "model.language_model.layers.1.ple."
    k = heads * 128

    def bf(a):
        return qh._f32_to_bf16_bytes(np.asarray(a, dtype=np.float32))

    ents = [(f"{pre}ple_embedding.ngram_embedding.shard_{i}.weight", "BF16", [rows, 128],
             bf(rng.laplace(size=(rows, 128)) * 0.02)) for i in range(heads)]
    ents += [(pre + "key_proj.weight", "BF16", [64, k], bf(rng.standard_normal((64, k)) * 0.05)),
             (pre + "value_proj.weight", "BF16", [32, k], bf(rng.standard_normal((32, k)) * 0.05)),
             (pre + "norm_key.weight", "BF16", [32], bf(np.zeros(32))),
             (pre + "ple_embedding.layer_multipliers", "I64", [3], np.array([3, 5, 7], dtype=np.int64).tobytes()),
             (pre + "ple_embedding.ngram_heads_offsets", "I64", [heads],
              (np.arange(heads, dtype=np.int64) * rows).tobytes()),
             (pre + "ple_embedding.ngram_heads_vocab_sizes", "I64", [heads], np.full(heads, rows, np.int64).tobytes())]
    src = root / "src"
    src.mkdir()
    qh.write_safetensors(src / "model.safetensors", ents)
    (src / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {e[0]: "model.safetensors" for e in ents}}))
    (src / "config.json").write_text(json.dumps({"text_config": {"ngram_size": heads + 1, "heads_per_ngram": 1,
                                                                  "eos_token_id": 0}}))
    return src, heads * rows


def builder_ngram():
    calls = spy_round_tensor()
    import quantize_ple_ngram as qp

    with tempfile.TemporaryDirectory(prefix="rt_ngram_") as td:
        root = Path(td)
        src, n_rows = ngram_source(root)
        rc = qp.main(["convert", "--src", str(src), "--out", str(root / "art"), "--format", "hint4l"])
    rows = sum(c["shape"][0] for c in calls)
    forms = sorted({c["fmt"] for c in calls})
    refused = parser_refuses(lambda a: qp.build_parser().parse_args(a), [
        ["convert", "--src", "s", "--out", "o", "--workers", "4"],
        ["proxy", "--src", "s", "--calib", "c", "--out", "o", "--workers", "4"]])
    loaded = reference_loaded()
    ok = rc == 0 and rows == n_rows and forms == ["hint4-b128f"] and not loaded and all(refused.values())
    case("ngram", ok, f"convert rc {rc} (artifact verified); {rows} of {n_rows} rows through round_tensor in "
                      f"{len(calls)} calls, forms {forms}; reference loaded {loaded or 'none'}; parser refuses {refused}")


# ---- refusals, scales, ancestry

def refusals():
    from formats.gpu_lut import RoundForm, YaqaFactors, round_tensor

    w2 = np.zeros((32, 512), np.float32)
    w3 = np.zeros((2, 32, 512), np.float32)
    tries = {
        "act-order off": (lambda: round_tensor(w2, None, RoundForm("hint4", actorder=False)), "act-order"),
        "L4G16B full K x K": (lambda: round_tensor(w2, np.eye(512), RoundForm("hint4-g16b")), "hint4-g16b"),
        "L4G16B bank full per expert": (lambda: round_tensor(w3, np.stack([np.eye(512)] * 2),
                                                             RoundForm("hint4-g16b", stacked=True)), "hint4-g16b"),
        "H shape fits no form": (lambda: round_tensor(w2, np.eye(256), RoundForm("hint8")), "fits no form"),
        "YAQA on a 2-D tensor": (lambda: round_tensor(w2, YaqaFactors(np.eye(512)[None]), RoundForm("hint4")), "YAQA"),
        "YAQA sweep-only": (lambda: round_tensor(w3, YaqaFactors(np.stack([np.eye(512)] * 2), np.stack([np.eye(32)] * 2)),
                                                 RoundForm("hint4", stacked=True, cd_iters=None)), "sweep-only"),
        "not a RoundForm": (lambda: round_tensor(w2, None, {"fmt": "hint8"}), "RoundForm"),
    }
    res = {}
    for name, (fn, word) in tries.items():
        try:
            fn()
            res[name] = "no error"
        except (NotImplementedError, ValueError, TypeError) as e:
            res[name] = "ok" if (word in str(e) and ("Refused" in str(e) or "refused" in str(e) or "RoundForm" in str(e))) \
                else f"{type(e).__name__}: {str(e)[:100]}"
    case("refusals", all(v == "ok" for v in res.values()), str(res))


def scales():
    from formats.gpu_lut import hint8_scale_of_amax, hint8_scales_gpu
    from formats.mlx_f32 import mx
    from tests.reference.rounders import hint8_scale_of_amax_f64, hint8_scales

    end = 0x7F800000  # every finite f32 >= 0: bit patterns 0 .. 0x7F7FFFFF
    step = 1 << 26
    bad_s = bad_inv = 0
    first_bad = None
    for b0 in range(0, end, step):
        bits = np.arange(b0, min(end, b0 + step), dtype=np.uint32)
        a = bits.view(np.float32)
        s_g, inv_g = hint8_scale_of_amax(mx.array(a))
        mx.eval(s_g, inv_g)
        s_r, inv_r = hint8_scale_of_amax_f64(a)
        ds = np.array(s_g).view(np.uint32) != s_r.view(np.uint32)
        di = np.array(inv_g).view(np.uint32) != inv_r.view(np.uint32)
        bad_s += int(ds.sum())
        bad_inv += int(di.sum())
        if first_bad is None and (ds.any() or di.any()):
            j = int(np.argmax(ds | di))
            first_bad = (float(a[j]), float(np.array(s_g)[j]), float(s_r[j]), float(np.array(inv_g)[j]), float(inv_r[j]))
        del s_g, inv_g
    # the edges by name: zero, the floor's neighbourhood, the largest finite value
    edge = np.array([0.0, np.float32(1e-20) * 127, np.nextafter(np.float32(1e-20) * 127, np.float32(0)),
                     np.finfo(np.float32).tiny, np.finfo(np.float32).max], dtype=np.float32)
    se, ie = hint8_scale_of_amax(mx.array(edge))
    se_r, ie_r = hint8_scale_of_amax_f64(edge)
    edge_ok = np.array_equal(np.array(se).view(np.uint32), se_r.view(np.uint32)) and \
        np.array_equal(np.array(ie).view(np.uint32), ie_r.view(np.uint32))
    floor_ok = float(np.array(se)[0]) == float(np.float32(1e-20))
    # the whole path on a tensor: block maxima on the GPU, zero and extreme blocks included
    rng = np.random.default_rng(3)
    t = (rng.standard_normal((64, 2048)) * 0.05).astype(np.float32)
    t[0, :256] = 0.0
    t[1, 256:512] = 1e-30
    t[2, 512:768] *= 1e30
    s_t, i_t = hint8_scales_gpu(t)
    s_tr, i_tr = hint8_scales(t)
    t_ok = np.array_equal(s_t.view(np.uint32), s_tr.view(np.uint32)) and np.array_equal(i_t.view(np.uint32), i_tr.view(np.uint32))
    ok = bad_s == 0 and bad_inv == 0 and edge_ok and floor_ok and t_ok
    case("scales", ok, f"{end} finite a >= 0: s differs on {bad_s}, inv on {bad_inv}"
                       + (f" (first: a, s gpu/ref, inv gpu/ref = {first_bad})" if first_bad else "")
                       + f"; edges (0, the floor, tiny, max) equal {edge_ok}, a = 0 gives the floor {floor_ok}; "
                       f"hint8_scales_gpu on a tensor equals the reference {t_ok}")


def ancestry():
    script = QDIR / "require_round_tensor.sh"
    repo = subprocess.run(["git", "-C", str(QDIR), "rev-parse", "--show-toplevel"], capture_output=True, text=True,
                          check=True).stdout.strip()
    head = subprocess.run(["git", "-C", repo, "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    res = {}
    with tempfile.TemporaryDirectory(prefix="rt_ancestry_") as td:
        for name, sha in (("origin/main 25b193e", PRE_ROUND_TENSOR), ("this commit", head)):
            c = Path(td) / name.split()[0].replace("/", "_")
            subprocess.run(["git", "clone", "-q", "--shared", "--no-checkout", repo, str(c)], check=True)
            subprocess.run(["git", "-C", str(c), "checkout", "-q", "--detach", sha], check=True)
            r = subprocess.run(["/bin/sh", str(script), str(c)], capture_output=True, text=True)
            res[name] = (r.returncode, (r.stdout + r.stderr).strip())
    old_rc, old_msg = res["origin/main 25b193e"]
    new_rc, new_msg = res["this commit"]
    ok = old_rc != 0 and old_msg.startswith("REFUSED") and "round_tensor" in old_msg and new_rc == 0 and \
        new_msg.startswith("ROUND_TENSOR_OK")
    case("ancestry", ok, str(res))


BUILDERS = {"convert": builder_convert, "splice": builder_splice, "ngram": builder_ngram}
CASES = {**BUILDERS, "refusals": refusals, "scales": scales, "ancestry": ancestry}


def main(argv):
    if argv[:1] == ["--in-process"]:
        name = argv[1]
        try:
            CASES[name]()
        except BaseException as e:  # noqa: BLE001 (a case that cannot run is a failed case)
            case(name, False, f"{type(e).__name__}: {str(e)[:300]}")
        return 1 if FAILS else 0
    names = argv or list(CASES)
    for name in names:
        if name not in CASES:
            raise SystemExit(f"unknown case {name}; cases: {', '.join(CASES)}")
        r = subprocess.run([sys.executable, "-I", "-B", str(Path(__file__).resolve()), "--in-process", name])
        if r.returncode != 0:
            FAILS.append(name)
    print(f"round_tensor_test: {'ALL PASS' if not FAILS else 'FAILED: ' + ', '.join(FAILS)}", flush=True)
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
