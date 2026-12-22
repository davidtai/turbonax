#!/usr/bin/env python3
"""GPU rounding against the numpy float64 reference rounders, on real tensors with their real Hessians (one Hessian per
case, the same for both sides). Box only.

    gpu_rounding_parity.py cpu --data D --out O [--cases a,b,..]   the numpy references -> O/cpu/<case>.npz (CPU only)
    gpu_rounding_parity.py gpu --data D --out O [--cases a,b,..]   the GPU rounders, compared with O/cpu -> O/gpu/report.json
    gpu_rounding_parity.py time --data D --out O [--cases a,b,..]  the GPU rounders only: their seconds, no comparison

D holds nemochonk/tensors.safetensors + nemochonk/h1/<site>.npy (H256-rotated input Hessians, f32) and
qwen4/ple.safetensors (the PLE projections and n-gram table rows). Both sides round the same rotated weights
(block_lut.rotate_h256_f32). Per case: the fraction of decoded codes (int8 levels) that match, the selectors that match,
the Hessian-weighted proxy of each side (tr(E H E^T) / tr(W H W^T), E = W - dequant, the undamped H, float64; YAQA:
the two-sided tr(D^T H_O D H_I) / tr(W^T H_O W H_I)), SQNR, and the seconds of each side (GPU: the factor alone, and
the whole call). The verdict fails a case whose GPU proxy exceeds its CPU proxy by more than 1% (rounding noise of the
float32 path: the bound the HINT8 GPU check uses).
"""
from __future__ import annotations

import argparse
import json
import struct
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from formats.block_lut import default_lut_for_group  # noqa: E402
from tests.reference.rounders import (  # noqa: E402
    pack_lut_gptq_b256f,
    pack_lut_gptq_full_k,
    pack_lut_moe,
    rotate_h256_f32,
)

ALPHAS = (0.82, 0.88, 0.94, 1.00, 1.06, 1.12)
CD_ITERS = 2
NC = "nemochonk"
PROXY_BOUND = 1.01

# name -> (kind, spec)
CASES = {
    "full-k2560": ("full", "layers.0.attention.wo"),
    "full-k5632": ("full", "layers.0.attention.wq"),
    "full-k7168": ("full", "layers.12.shared_experts.w2"),
    "full-k8192": ("full", "layers.12.attention.wo"),
    "full-k22528": ("full", "layers.1.ffn.ffn.w2"),
    "blocks-k8192": ("blocks", "layers.12.attention.wo"),
    "hint8-full-k5632": ("hint8", "layers.0.attention.wq"),
    "hint8-full-k8192": ("hint8", "layers.12.attention.wo"),
    "bank-full-k5632": ("bank", ["layers.0.attention.wq", "layers.0.attention.wk", "layers.0.attention.wv",
                                 "layers.0.attention.wo_gate"]),
    "yaqa-full-k1536": ("yaqa", ("layers.12.routed_expert_up_proj", "layers.12.routed_expert_up_proj",
                                 "layers.12.attention.wq", "full")),
    "yaqa-full-k5632": ("yaqa", ("layers.12.routed_expert_down_proj", "layers.12.routed_expert_down_proj",
                                 "layers.12.routed_expert_up_proj", "full")),
    "yaqa-blocks-k5632": ("yaqa", ("layers.12.routed_expert_down_proj", "layers.12.routed_expert_down_proj",
                                   "layers.12.routed_expert_up_proj", "blocks256")),
    "ngram-hint4l-h0": ("ngram", ("hint4l", "shard_0")),
    "ngram-hint4l-h15": ("ngram", ("hint4l", "shard_120")),
    "ngram-hint4xl-h0": ("ngram", ("hint4xl", "shard_0")),
    "ngram-hint4xl-h8": ("ngram", ("hint4xl", "shard_64")),
}


def read_st(path: Path) -> dict:
    with path.open("rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(n))
        base = 8 + n
        out = {}
        for k, v in hdr.items():
            if k == "__metadata__":
                continue
            o0, o1 = v["data_offsets"]
            f.seek(base + o0)
            raw = f.read(o1 - o0)
            if v["dtype"] == "BF16":
                a = (np.frombuffer(raw, dtype=np.uint16).astype(np.uint32) << 16).view(np.float32)
            else:
                a = np.frombuffer(raw, dtype={"F32": np.float32, "I64": np.int64}[v["dtype"]]).copy()
            out[k] = a.reshape(v["shape"])
    return out


class Data:
    def __init__(self, root: Path):
        self.root = root
        self._nc = None
        self._ple = None

    def nc(self, name: str) -> np.ndarray:
        if self._nc is None:
            self._nc = read_st(self.root / NC / "tensors.safetensors")
        return self._nc[name]

    def h(self, site: str) -> np.ndarray:
        return np.load(self.root / NC / "h1" / f"{site}.npy")

    def ple(self) -> dict:
        if self._ple is None:
            self._ple = read_st(self.root / "qwen4" / "ple.safetensors")
        return self._ple


def blocks_of(H: np.ndarray) -> np.ndarray:
    nb = H.shape[-1] // 256
    return np.stack([H[b * 256:(b + 1) * 256, b * 256:(b + 1) * 256] for b in range(nb)])


def case_inputs(data: Data, name: str):
    kind, spec = CASES[name]
    if kind in ("full", "blocks", "hint8"):
        W = rotate_h256_f32(data.nc(spec + ".weight"))
        H = data.h(spec)
        return {"W": W, "H": H if kind == "full" else blocks_of(H), "H_proxy": H}
    if kind == "bank":
        Ws = [rotate_h256_f32(data.nc(f"{s}.weight:0:1024")) for s in spec]
        Hs = [data.h(s) for s in spec]
        return {"W": np.stack(Ws), "H": np.stack(Hs), "H_proxy": np.stack(Hs)}
    if kind == "yaqa":
        wname, hin, hout, form = spec
        W = rotate_h256_f32(data.nc(wname + ".weight"))
        N = W.shape[0] // 2
        Hi = data.h(hin)
        Ho = data.h(hout)
        Hin = np.stack([Hi, Hi]) if form == "full" else np.stack([blocks_of(Hi)] * 2)
        Hout = np.stack([Ho[:N, :N], Ho[N:2 * N, N:2 * N]])
        return {"W": np.stack([W[:N], W[N:2 * N]]), "H": Hin, "H_out": Hout, "H_in_proxy": np.stack([Hi, Hi])}
    if kind == "ngram":
        import quantize_ple_ngram as qp

        key, shard = spec
        p = data.ple()
        pre = "model.language_model.layers.1.ple."
        wk = p[pre + "key_proj.weight"].astype(np.float64)
        wv = p[pre + "value_proj.weight"].astype(np.float64)
        offs = p[pre + "ple_embedding.ngram_heads_offsets"].astype(np.int64).reshape(-1)
        grams = qp.head_grams(wk, wv, 16, "balanced")
        s_idx = int(shard.split("_")[1])
        w = p[f"{pre}ple_embedding.ngram_embedding.{shard}.weight:0:262144"]
        first = s_idx * 1250028
        rows = first + np.arange(w.shape[0])
        head = np.searchsorted(offs, rows, side="right") - 1
        keep = head == head[0]
        return {"W": np.ascontiguousarray(w[keep]), "gram": grams[int(head[0])], "fmt": key, "head": int(head[0])}
    raise ValueError(kind)


def deq(q: np.ndarray, sc_rows: np.ndarray) -> np.ndarray:
    """q int8 [..., N, K], sc [..., N, K // 256] -> float64."""
    K = q.shape[-1]
    return (q.astype(np.float64).reshape(*q.shape[:-1], K // 256, 256) * sc_rows[..., None]).reshape(q.shape)


def run_cpu(data: Data, name: str) -> dict:
    kind, _ = CASES[name]
    x = case_inputs(data, name)
    lut = default_lut_for_group(16)
    t0 = time.time()
    if kind == "hint8":
        from tests.reference.rounders import quantize_hint8_gptq_from_rot

        q, sc = quantize_hint8_gptq_from_rot(x["W"], x["H"].astype(np.float64), False, 0.01, True)
        out = {"q": q, "sc": sc.T}
    elif kind == "full":
        c, m, s, q = pack_lut_gptq_full_k(x["W"], x["H"].astype(np.float64), 16, lut, 0.01, False, True, ALPHAS, CD_ITERS)
        out = {"q": q, "sc": s.T, "m": m}
    elif kind == "blocks":
        c, m, s, q = pack_lut_gptq_b256f(x["W"], x["H"].astype(np.float64), 16, lut, 0.01, False, True, ALPHAS, CD_ITERS)
        out = {"q": q, "sc": s.T, "m": m}
    elif kind == "bank":
        c, m, s, q = pack_lut_moe(x["W"], 16, lut, alphas=ALPHAS, H_blocks=x["H"].astype(np.float64), cd_iters=CD_ITERS)
        out = {"q": q, "sc": s, "m": m}
    elif kind == "yaqa":
        from tests.reference.yaqa_ref import pack_lut_moe_yaqa

        Hin, Hout = x["H"].astype(np.float64), x["H_out"].astype(np.float64)
        c, m, s, q = pack_lut_moe_yaqa(x["W"], lambda e: (Hin[e], Hout[e]), group_size=16, lut=lut, alphas=ALPHAS,
                                       cd_iters=CD_ITERS, row_block=64)
        out = {"q": q, "sc": s, "m": m}
    else:
        import quantize_ple_ngram as qp

        fmt = qp.fmt_of(x["fmt"])
        from tests.reference.ngram_ref import HeadFactor, gptq_rows

        packed = gptq_rows(x["W"], HeadFactor(x["gram"]), fmt)
        out = {"packed": packed}
    out["seconds"] = time.time() - t0
    return out


def run_gpu(data: Data, name: str) -> dict:
    from formats import gpu_lut as gl
    from formats.mlx_f32 import mx

    kind, _ = CASES[name]
    x = case_inputs(data, name)
    lut = default_lut_for_group(16)
    W = x["W"]
    # the factor alone, timed (the rounders below make their own)
    t0 = time.time()
    if kind == "ngram":
        fac = gl.gpu_gptq_factors(np.asarray(x["gram"])[None], 16, 128, 0.01, True, 1)
    elif kind == "hint8":
        fac = {"r": gl.hint8_gptq_plan_gpu(x["H"], W.shape[-1], 0.01, True)[0][1]}
    else:
        fac = gl.gpu_gptq_factors(x["H"], 16, 256, 0.01, True, W.shape[-1] // 256)
    mx.eval(fac["r"])
    t_factor = time.time() - t0
    del fac
    mx.clear_cache()
    t0 = time.time()
    if kind == "hint8":
        q, sc = gl.round_tensor(W, x["H"], gl.RoundForm("hint8", damp=0.01))
        out = {"q": q, "sc": sc.T}
    elif kind in ("full", "blocks"):
        c, m, s, q = gl.pack_lut_gptq_b256f_gpu(W, x["H"], 16, lut, 0.01, False, True, ALPHAS, CD_ITERS)
        out = {"q": q, "sc": s.T, "m": m}
    elif kind == "bank":
        c, m, s, q = gl.pack_lut_moe_gpu(W, 16, lut, alphas=ALPHAS, H_blocks=x["H"], cd_iters=CD_ITERS)
        out = {"q": q, "sc": s, "m": m}
    elif kind == "yaqa":
        from formats.yaqa_gpu import pack_lut_moe_yaqa_gpu

        c, m, s, q = pack_lut_moe_yaqa_gpu(W, x["H"], x["H_out"], group_size=16, lut=lut, alphas=ALPHAS,
                                           cd_iters=CD_ITERS, row_block=64)
        out = {"q": q, "sc": s, "m": m}
    else:
        import quantize_ple_ngram as qp

        fmt = qp.fmt_of(x["fmt"])
        idx, sel, sc = gl.gptq_rows_b128f_gpu(W, x["gram"], fmt.lut, fmt.alphas, qp.DAMP)
        out = {"packed": fmt.pack(idx, sel, sc)}
    out["seconds"] = time.time() - t0
    out["factor_seconds"] = t_factor
    return out


def metrics(data: Data, name: str, r: dict) -> dict:
    kind, _ = CASES[name]
    x = case_inputs(data, name)
    W = x["W"].astype(np.float64)
    if kind == "ngram":
        import quantize_ple_ngram as qp

        fmt = qp.fmt_of(x["fmt"])
        v = qp.bf16_bits_to_f32(fmt.decode_bf16(r["packed"])).astype(np.float64)
        G = np.asarray(x["gram"], dtype=np.float64)
        E = W - v
        return {"proxy": float(np.einsum("rk,rk->", E @ G, E) / np.einsum("rk,rk->", W @ G, W)),
                "sqnr_db": float(10 * np.log10(np.sum(W * W) / max(np.sum(E * E), 1e-300))), "levels": v}
    D = W - deq(r["q"], r["sc"])
    if kind == "yaqa":
        Hi = x["H_in_proxy"].astype(np.float64)
        Ho = x["H_out"].astype(np.float64)
        num = sum(float(np.sum((Ho[e] @ D[e] @ Hi[e]) * D[e])) for e in range(W.shape[0]))
        den = sum(float(np.sum((Ho[e] @ W[e] @ Hi[e]) * W[e])) for e in range(W.shape[0]))
        num_i = sum(float(np.sum((D[e] @ Hi[e]) * D[e])) for e in range(W.shape[0]))
        den_i = sum(float(np.sum((W[e] @ Hi[e]) * W[e])) for e in range(W.shape[0]))
        prox, prox_in = num / den, num_i / den_i
    else:
        H = x["H_proxy"].astype(np.float64)
        if H.ndim == 2:
            prox = float(np.sum((D @ H) * D) / np.sum((W @ H) * W))
        else:
            prox = sum(float(np.sum((D[e] @ H[e]) * D[e])) for e in range(W.shape[0])) / \
                sum(float(np.sum((W[e] @ H[e]) * W[e])) for e in range(W.shape[0]))
        prox_in = None
    out = {"proxy": prox, "sqnr_db": float(10 * np.log10(np.sum(W * W) / max(np.sum(D * D), 1e-300)))}
    if prox_in is not None:
        out["proxy_input_side"] = prox_in
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("cpu", "gpu", "time"))
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--cases", default=",".join(CASES))
    a = ap.parse_args()
    names = [n for n in a.cases.split(",") if n]
    for n in names:
        if n not in CASES:
            raise SystemExit(f"unknown case {n}; cases: {', '.join(CASES)}")
    data = Data(a.data)
    if a.mode == "cpu":
        (a.out / "cpu").mkdir(parents=True, exist_ok=True)
        for n in names:
            f = a.out / "cpu" / f"{n}.npz"
            if f.exists():
                print(f"cpu {n}: have {f}", flush=True)
                continue
            r = run_cpu(data, n)
            np.savez(f, **r)
            print(f"cpu {n}: {r['seconds']:.1f} s", flush=True)
        return 0

    from formats.gpu_lut import is_gpu_available

    if not is_gpu_available():
        raise SystemExit("no MLX Metal GPU")
    if a.mode == "time":
        for n in names:
            g = run_gpu(data, n)
            print(f"time {n}: gpu {g['seconds']:.2f} s (factor alone {g['factor_seconds']:.2f} s)", flush=True)
        return 0
    (a.out / "gpu").mkdir(parents=True, exist_ok=True)
    rows, bad = [], []
    for n in names:
        ref = dict(np.load(a.out / "cpu" / f"{n}.npz"))
        g = run_gpu(data, n)
        np.savez(a.out / "gpu" / f"{n}.npz", **g)
        mc, mg = metrics(data, n, ref), metrics(data, n, g)
        if "packed" in g:
            match = float(np.mean(mc.pop("levels") == mg.pop("levels")))
            sel_match = None
        else:
            match = float(np.mean(ref["q"] == g["q"]))
            sel_match = float(np.mean(ref["m"] == g["m"])) if "m" in ref else None
        ratio = mg["proxy"] / mc["proxy"]
        ok = bool(ratio <= PROXY_BOUND)
        if not ok:
            bad.append(n)
        r = {"case": n, "kind": CASES[n][0], "codes_match": match, "selectors_match": sel_match,
             "proxy_cpu": mc["proxy"], "proxy_gpu": mg["proxy"], "proxy_gpu_over_cpu": ratio,
             "sqnr_cpu_db": mc["sqnr_db"], "sqnr_gpu_db": mg["sqnr_db"],
             "cpu_seconds": float(ref["seconds"]), "gpu_seconds": float(g["seconds"]),
             "gpu_factor_seconds": float(g["factor_seconds"]), "ok": ok}
        for k in ("proxy_input_side",):
            if k in mc:
                r[k + "_cpu"], r[k + "_gpu"] = mc[k], mg[k]
        rows.append(r)
        print(f"{n}: codes match {match:.5f}"
              + (f", selectors {sel_match:.5f}" if sel_match is not None else "")
              + f"; proxy cpu {mc['proxy']:.6e} gpu {mg['proxy']:.6e} (x{ratio:.5f}); SQNR cpu {mc['sqnr_db']:.3f} gpu "
              f"{mg['sqnr_db']:.3f} dB; cpu {r['cpu_seconds']:.1f} s, gpu {r['gpu_seconds']:.2f} s (factor alone "
              f"{r['gpu_factor_seconds']:.2f} s); {'ok' if ok else 'FAIL'}", flush=True)
        (a.out / "gpu" / "report.json").write_text(json.dumps(rows, indent=1) + "\n")
    print("gpu_rounding_parity:", ("FAIL " + " ".join(bad)) if bad else "ok", flush=True)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
