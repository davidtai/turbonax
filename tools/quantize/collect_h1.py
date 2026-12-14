#!/usr/bin/env python3
"""GPTQ's Hessians H1 = mean x^T x for every linear that a Qwen4-35B-A3B pack quantizes, from the BF16 source, in MLX.

    collect_h1.py selftest
    collect_h1.py collect --model <bf16 dir> --tokens <calib.npy> --out <dir> [--split-at 1536 --split-layers 0,20,39]

The forward is e2e_kld_scale_ft.py's Qwen4 with BF16 routed experts (the model yaqa_sketch.py ran when it summed the
per-expert H1 of the HINT4L-GPTQ-RP pack, on the same calibration file), forward only, one layer at a time. The model
calls a tap with each quantized linear's input (Qwen4TrainableModel.tap), and this tool sums x^T x per input:

  - trunk inputs, the full K x K: the attention input (q, k, v, the QSA indexer's index_qk_proj; GDN in_proj_qkv and
    in_proj_z), o_proj's and out_proj's inputs, the shared expert's two inputs, each hyper-connection's down and up
    inputs (the layers' and the final mixer's), the PLE key/value input, and lm_head's input;
  - each routed expert's inputs (gate_up and down), as the 256 x 256 diagonal blocks per expert (yaqa_sketch.py's
    "blocks256" form, the form the GPTQ-RP pack was rounded with), with each expert's routed-token count.

The sums are f32. A sum whose input is exactly bf16 runs on the matrix units with f32 accumulation (exact products;
formats/mlx_f32.py check_split_matmul measures it first); any other input runs as plain f32 matmul (check_f32_matmul).
At the end each sum is divided by its token count and rotated into the H256 basis in float64 (the basis the quantizer
rounds in), then written:

  <out>/sites/<site>.npy            f32 [K, K], one per input, every calibration sequence
  <out>/h1/<weight>.npy             a link to its input's file, one per quantized weight (quantize_hint4l.py --hessians)
  <out>/h1/<bank>.npy               f32 [E, K/256, 256, 256] per-expert, with <bank>.tokens.npy and <bank>.bank.npy
  <out>/split/<site>.fit.npy        float64, sequences [0, split-at) (the --split-layers' inputs only: the proxy's
  <out>/split/<site>.held.npy       fit and held-out halves; sites/ holds their token-weighted sum)
  <out>/meta.json                   the run's record: data, model, sites, consumers, counts, the weights left without H1

The MTP head is not in this forward: its tensors get no H1 (the quantizer rounds them RTN and logs each one).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from formats.mlx_f32 import check_f32_matmul, check_split_matmul, mx, nax_f32_scope  # noqa: E402  (first: MLX_ENABLE_TF32=0)
from formats.common import H256_MAT, splitmix64_signs  # noqa: E402

PFX = "model.language_model"


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def tool_commit() -> str:
    try:
        sha = subprocess.run(["git", "-C", str(HERE), "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "-C", str(HERE), "status", "--porcelain", "--", "."], capture_output=True, text=True, check=True).stdout.strip()
        return sha + ("-dirty" if dirty else "")
    except Exception:
        p = HERE / "TOOL_COMMIT"
        return p.read_text().strip() if p.exists() else "unknown"


def file_sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_layers(spec: str) -> List[int]:
    out: List[int] = []
    for part in (spec or "").split(","):
        part = part.strip()
        if "-" in part:
            a, b = part.split("-")
            out += list(range(int(a), int(b) + 1))
        elif part:
            out.append(int(part))
    return out


# ── the H256 basis, float64 ──


def rotate_gram_full(H: np.ndarray) -> np.ndarray:
    """The Gram of rotated inputs from the Gram of raw inputs: if x_rot = rotate_h256(x) (per 256-block: x * signs, then
    x @ H256_MAT.T), sum x_rot^T x_rot = B (S H S) B^T with B = blockdiag(H256_MAT), S = diag(signs)."""
    K = H.shape[0]
    nb = K // 256
    s = splitmix64_signs(K)
    Hs = np.asarray(H, dtype=np.float64) * s[:, None] * s[None, :]
    R = (Hs.reshape(K, nb, 256) @ H256_MAT.T).reshape(K, K)  # right: Hs B^T
    R = (R.T.reshape(K, nb, 256) @ H256_MAT.T).reshape(K, K).T  # left: B (.)
    return 0.5 * (R + R.T)


def rotate_gram_blocks(Hb: np.ndarray, K: int) -> np.ndarray:
    """rotate_gram_full on the 256 x 256 diagonal blocks only: Hb [..., K/256, 256, 256] (block b takes signs[b*256:])."""
    nb = K // 256
    s = splitmix64_signs(K).reshape(nb, 256)
    Hs = np.asarray(Hb, dtype=np.float64) * s[:, :, None] * s[:, None, :]
    R = H256_MAT @ Hs @ H256_MAT.T
    return 0.5 * (R + np.swapaxes(R, -1, -2))


# ── the sums ──


class Sums:
    """Every tapped input's sum x^T x (f32, lazy until the caller evaluates), keyed (site, part), part "all", or "fit" /
    "held" for a split layer's inputs; and the routed experts' per-expert diagonal blocks with their token counts."""

    def __init__(self, split_layers: List[int], nax: bool):
        self.split_layers = set(split_layers)
        self.nax = nax
        self.cur_split = "fit"
        self.sums: Dict[Tuple[str, str], "mx.array"] = {}
        self.tokens: Dict[Tuple[str, str], int] = {}
        self.K: Dict[str, int] = {}
        self.consumers: Dict[str, Tuple[str, ...]] = {}
        self.pend_nax: List[Tuple[str, str]] = []
        self.pend_f32: List[Tuple[str, str]] = []
        self.dtypes: Dict[str, str] = {}
        self.experts: Dict[str, Dict] = {}
        self.pend_experts: List[Tuple[str, "mx.array", "mx.array", "mx.array"]] = []

    def part_of(self, site: str) -> str:
        m = re.search(r"\.layers\.(\d+)\.", site)
        return self.cur_split if (m and int(m.group(1)) in self.split_layers and not site.startswith("mtp.")) else "all"

    def tap(self, site: str, x: "mx.array", consumers: Tuple[str, ...]) -> None:
        K = int(x.shape[-1])
        if site in self.K and (self.K[site] != K or self.consumers[site] != tuple(consumers)):
            raise RuntimeError(f"{site}: tapped with K {K} / {consumers}, earlier {self.K[site]} / {self.consumers[site]}")
        self.K[site], self.consumers[site] = K, tuple(consumers)
        x2 = x.reshape(-1, K)
        xf = x2.astype(mx.float32)
        upd = mx.matmul(xf.T, xf)
        key = (site, self.part_of(site))
        self.sums[key] = upd if key not in self.sums else self.sums[key] + upd
        self.tokens[key] = self.tokens.get(key, 0) + int(x2.shape[0])
        exact_bf16 = x.dtype == mx.bfloat16
        self.dtypes[site] = str(x.dtype)
        (self.pend_nax if (self.nax and exact_bf16) else self.pend_f32).append(key)

    def tap_experts(self, lb: str, xs: "mx.array", act: "mx.array", inds_sorted: "mx.array") -> None:
        self.pend_experts.append((lb, xs, act, inds_sorted))

    def flush(self) -> None:
        """Evaluate the pending sums: the plain f32 ones, then the exactly-bf16 ones on the matrix units (in scope)."""
        if self.pend_f32:
            mx.eval([self.sums[k] for k in self.pend_f32])
        ex_out = []
        for lb, xs, act, inds in self.pend_experts:
            inds_np = np.array(inds).astype(np.int64)
            for proj, X in (("gate_up_proj", xs), ("down_proj", act)):
                bank = f"{lb}.mlp.experts.{proj}"
                K = int(X.shape[-1])
                rec = self.experts.get(bank)
                E = rec["E"] if rec else None
                if rec is None:
                    E = int(self.n_experts)
                    rec = self.experts[bank] = {"E": E, "K": K, "count": np.zeros(E, dtype=np.int64), "sum": None}
                cnt = np.bincount(inds_np, minlength=E)
                offs = np.concatenate([[0], np.cumsum(cnt)]).astype(np.int64)
                seg = mx.array(np.stack([offs[:-1], offs[1:]], axis=1).astype(np.int32))
                Xf = X.astype(mx.float32)
                blocks = mx.stack([mx.segmented_mm(Xf[:, b * 256:(b + 1) * 256].T, Xf[:, b * 256:(b + 1) * 256], seg)
                                   for b in range(K // 256)], axis=1)  # [E, nb, 256, 256]
                rec["sum"] = blocks if rec["sum"] is None else rec["sum"] + blocks
                rec["count"] += cnt
                ex_out.append(rec["sum"])
        self.pend_experts = []
        if self.pend_nax or ex_out:
            # every operand here is exactly bf16 (the model's activations), so the matrix units' products are exact
            with nax_f32_scope():
                mx.eval([self.sums[k] for k in self.pend_nax] + ex_out)
        self.pend_nax, self.pend_f32 = [], []


# ── the model ──


def make_model_class(e2e):
    class Qwen4H1Model(e2e.Qwen4TrainableModel):
        """e2e's Qwen4 with BF16 routed experts (yaqa_sketch.py's Qwen4SketchModel forward), unwrapped layers, taps on."""

        checkpoint_layers = False
        sums: Optional[Sums] = None

        def _load_experts(self, st, lb: str) -> dict:
            out = {}
            for proj, key in (("gate_up_proj", "gu_w"), ("down_proj", "dn_w")):
                name = f"{lb}.mlp.experts.{proj}"
                if not st.has(name):
                    raise KeyError(f"{name}: not in the source; H1 needs the BF16 checkpoint's expert banks")
                if st.get_dtype(name) not in ("BF16", "F16", "F32"):
                    raise ValueError(f"{name} is {st.get_dtype(name)}: collect from the 16-bit source only")
                w = st.read_mx(name).astype(mx.bfloat16)
                mx.eval(w)
                out[key] = w  # [E, N, K]
            return out

        def _routed_experts(self, moe_w, x2d, inds_sorted, tok_idx_sorted, inv_order, scores, a_gu, a_dn):
            n_slots = inds_sorted.shape[0]
            xs = x2d[tok_idx_sorted]
            y1 = mx.gather_mm(xs[:, None, :], moe_w["gu_w"].swapaxes(-1, -2), rhs_indices=inds_sorted, sorted_indices=True)
            y1 = y1.reshape(n_slots, 2 * self.inter)
            g1, u1 = mx.split(y1, 2, axis=-1)
            act = (g1 * mx.sigmoid(g1)) * u1
            y2 = mx.gather_mm(act[:, None, :], moe_w["dn_w"].swapaxes(-1, -2), rhs_indices=inds_sorted, sorted_indices=True)
            y2 = y2.reshape(n_slots, self.hidden)[inv_order].reshape(x2d.shape[0], self.topk, self.hidden)
            if self.sums is not None:
                self.sums.tap_experts(moe_w["name"], xs, act, inds_sorted)
            return mx.sum(y2 * scores[..., None], axis=1), ()

    return Qwen4H1Model


def forward_batch(model, toks: np.ndarray, ple_u16: np.ndarray, sums: Sums, want_logits: bool):
    """One forward of b sequences, evaluating and summing layer by layer; returns the logits [b * s, vocab] or None."""
    tokens = mx.array(np.asarray(toks, dtype=np.int32))
    b, s = tokens.shape
    ple = mx.array(ple_u16).view(mx.bfloat16).reshape(b, s, -1)
    h = mx.tile(model.embed_w[tokens].reshape(b, s, model.hidden), (1, 1, model.hc))
    for li, fn in enumerate(model.ckpt_fns):
        h = fn(h, ple if li == model.ple_idx else None, None, None)
        mx.eval(h)
        sums.flush()
    mixed, _ = model._hc_read(h, model.mixer)
    sums.tap("lm_head.in", mixed, ("lm_head",))
    logits = mx.matmul(mixed.reshape(b * s, model.hidden), model.lm_head_t) if want_logits else None
    mx.eval(mixed)
    sums.flush()
    if logits is not None:
        mx.eval(logits)
    return logits


def mem_guard(limit_gib: Optional[float], cache_gib: Optional[float]) -> None:
    """MLX's cache and memory limits and a 1 s thread that ends the process past limit_gib (yaqa_sketch.py's guard)."""
    if cache_gib is not None:
        mx.set_cache_limit(int(cache_gib * 2 ** 30))
    if limit_gib is None:
        return
    mx.set_memory_limit(int(limit_gib * 2 ** 30))
    import resource
    import threading

    def watch() -> None:
        while True:
            used = max((mx.get_active_memory() + mx.get_cache_memory()) / 2 ** 30,
                       resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 30)
            if used > limit_gib:
                log(f"MEMORY GUARD: MLX active + cache or peak RSS {used:.1f} GiB > {limit_gib:g} GiB: the process ends now")
                sys.stdout.flush()
                os._exit(3)
            time.sleep(1.0)

    threading.Thread(target=watch, name="mem-guard", daemon=True).start()
    log(f"memory guard: MLX cache limit {cache_gib} GiB, process ceiling {limit_gib:g} GiB")


def collect(args: argparse.Namespace) -> int:
    check_f32_matmul()
    split_info = check_split_matmul() if not args.no_nax else None
    if split_info is not None:
        log(f"matrix-unit f32 path measured: {split_info}")
    mem_guard(args.mem_limit_gib, args.cache_limit_gib)
    import e2e_kld_scale_ft as e2e
    import quantize_hint4l as qh

    out = args.out
    part = out.with_name(out.name + ".partial")
    if out.exists() or part.exists():
        raise SystemExit(f"{out} or {part} exists: never overwritten (move leftovers to ~/hold/)")
    cfg = json.loads((args.model / "config.json").read_text())
    tc = cfg.get("text_config", cfg)
    tok_all = np.load(args.tokens, mmap_mode="r")
    if tok_all.ndim != 2:
        raise SystemExit(f"{args.tokens}: want int [sequences, ctx], got {tok_all.shape}")
    n_seq = tok_all.shape[0] if args.max_seqs is None else min(tok_all.shape[0], args.max_seqs)
    ctx = int(tok_all.shape[1])
    B = int(args.batch)
    split_layers = parse_layers(args.split_layers)
    split_at = int(args.split_at)
    if split_layers and (split_at % B or not 0 < split_at < n_seq):
        raise SystemExit(f"--split-at {split_at}: a multiple of --batch {B} inside (0, {n_seq})")
    calib_meta_p = Path(str(args.tokens) + ".json")
    calib_meta = json.loads(calib_meta_p.read_text()) if calib_meta_p.exists() else {}
    tok_sha = file_sha256(Path(args.tokens))
    log(f"calibration {args.tokens} sha256 {tok_sha} ({calib_meta.get('id', '?')}); {n_seq} x {ctx} tokens, batch {B}; "
        f"split layers {split_layers} at sequence {split_at}")

    sums = Sums(split_layers, nax=not args.no_nax)
    sums.n_experts = int(tc["num_experts"])
    Model = make_model_class(e2e)
    log(f"loading the BF16 model {args.model}")
    model = Model(args.model, cfg)
    model.tap = sums.tap
    model.sums = sums
    t_start = time.perf_counter()
    nll0 = None
    for b0 in range(0, n_seq, B):
        b1 = min(n_seq, b0 + B)
        sums.cur_split = "fit" if b0 < split_at else "held"
        toks = np.asarray(tok_all[b0:b1])
        ple = e2e.precompute_ple_embeddings(args.model, tc, model.ple_idx, [np.ascontiguousarray(toks, dtype=np.int64)])[0]
        logits = forward_batch(model, toks, ple, sums, want_logits=(b0 == 0))
        if b0 == 0:
            lg = logits[: ctx - 1].astype(mx.float32)
            t0 = mx.array(np.asarray(toks[0, 1:], dtype=np.int32))
            nll = mx.mean(mx.logsumexp(lg, axis=-1) - mx.take_along_axis(lg, t0[:, None], axis=-1)[:, 0])
            nll0 = float(nll.item())
            log(f"sanity: next-token NLL on sequence 0 = {nll0:.3f} nats (ln vocab = {math.log(lg.shape[-1]):.2f})")
            if not math.isfinite(nll0) or nll0 > args.max_nll:
                raise SystemExit(f"STOP: sequence 0's NLL {nll0:.3f} > --max-nll {args.max_nll}: the BF16 model does not load right")
            del logits, lg
        if b1 == B or b1 % (16 * B) == 0 or b1 == n_seq:
            el = time.perf_counter() - t_start
            log(f"{b1}/{n_seq} sequences, {el:.0f} s ({el / b1:.2f} s a sequence; ETA {el / b1 * (n_seq - b1):.0f} s); "
                f"MLX active {mx.get_active_memory() / 2 ** 30:.1f} GiB")

    # ── write ──
    part.mkdir(parents=True)
    (part / "sites").mkdir()
    (part / "h1").mkdir()
    if split_layers:
        (part / "split").mkdir()
    site_rec: Dict[str, dict] = {}
    for site in sorted(sums.K):
        K = sums.K[site]
        parts = {p: k for k in [(site, "all"), (site, "fit"), (site, "held")] for p in [k[1]] if k in sums.sums}
        total = np.zeros((K, K), dtype=np.float64)
        ntok = 0
        for p_, key in parts.items():
            raw = np.array(sums.sums[key]).astype(np.float64)
            total += raw
            ntok += sums.tokens[key]
            if p_ in ("fit", "held"):
                np.save(part / "split" / f"{site}.{p_}.npy", rotate_gram_full(raw / sums.tokens[key]))
            del sums.sums[key]
        Hr = rotate_gram_full(total / ntok)
        if not np.all(np.isfinite(Hr)):
            raise SystemExit(f"{site}: non-finite H1")
        np.save(part / "sites" / f"{site}.npy", Hr.astype(np.float32))
        for c in sums.consumers[site]:
            os.symlink(f"../sites/{site}.npy", part / "h1" / f"{c}.npy")
        site_rec[site] = {"K": K, "consumers": list(sums.consumers[site]), "tokens": ntok, "input_dtype": sums.dtypes[site],
                          "parts": {p_: sums.tokens[k] for p_, k in parts.items()}, "mean_diag": float(np.mean(np.diag(Hr)))}
        log(f"  {site}: K {K}, {ntok} tokens, mean diag {site_rec[site]['mean_diag']:.4e} -> {', '.join(sums.consumers[site])}")
    bank_rec: Dict[str, dict] = {}
    for bank in sorted(sums.experts):
        rec = sums.experts[bank]
        raw = np.array(rec["sum"]).astype(np.float64)  # [E, nb, 256, 256]
        cnt = rec["count"]
        per = rotate_gram_blocks(raw / np.maximum(cnt, 1)[:, None, None, None], rec["K"])
        bank_h = rotate_gram_blocks(raw.sum(axis=0) / max(int(cnt.sum()), 1), rec["K"])
        np.save(part / "h1" / f"{bank}.npy", per.astype(np.float32))
        np.save(part / "h1" / f"{bank}.tokens.npy", cnt.astype(np.int64))
        np.save(part / "h1" / f"{bank}.bank.npy", bank_h.astype(np.float32))
        bank_rec[bank] = {"E": rec["E"], "K": rec["K"], "tokens_total": int(cnt.sum()), "tokens_min": int(cnt.min()),
                          "tokens_median": float(np.median(cnt)), "tokens_max": int(cnt.max()),
                          "experts_below_K": int(np.sum(cnt < rec["K"]))}
        log(f"  {bank}: E {rec['E']}, K {rec['K']}, routed tokens min {cnt.min()} median {np.median(cnt):.0f} max {cnt.max()}")
        del sums.experts[bank]["sum"]

    # every tensor convert quantizes: has it an H1 of the right K?
    src_root, shards, wm, _ = qh.discover_shards(args.model)
    covered, missing = [], []
    for fname in shards:
        hdr, _ = qh.read_safetensors_header(src_root / fname)
        for k, meta in hdr.items():
            if k == "__metadata__":
                continue
            kind = qh.classify_tensor(k, meta["shape"])
            if kind is None:
                continue
            found = None
            for key in qh._hessian_keys(k):
                p = part / "h1" / f"{key}.npy"
                if p.exists():
                    found = np.load(p, mmap_mode="r").shape
                    break
            want_k = meta["shape"][-1]
            if found is None:
                missing.append(k)
            elif found[-1] != want_k and not (len(found) == 4 and found[-3] * 256 == want_k):
                raise SystemExit(f"{k}: H1 shape {found} does not match K {want_k}")
            else:
                covered.append(k)
    log(f"H1 covers {len(covered)} of {len(covered) + len(missing)} tensors convert quantizes; without H1: {missing}")
    meta = {
        "tool": "collect_h1.py", "tool_commit": tool_commit(), "model": str(args.model),
        "model_config_sha256": file_sha256(args.model / "config.json"),
        "calib": calib_meta.get("id"), "tokens_file": str(args.tokens), "tokens_sha256": tok_sha,
        "sequences": n_seq, "ctx": ctx, "batch": B, "nll_seq0": nll0,
        "split": {"layers": split_layers, "fit": [0, split_at], "held": [split_at, n_seq]} if split_layers else None,
        "basis": "H256-rotated (rotate_h256_f32's basis), mean over tokens, float64 rotation, stored f32",
        "trunk_form": "full K x K", "expert_form": "per-expert 256 x 256 diagonal blocks + tokens + token-weighted bank H",
        "sum_path": {"bf16 inputs": "matrix units, exact products, f32 accumulation" if not args.no_nax else "f32 matmul",
                     "other inputs": "f32 matmul (MLX_ENABLE_TF32=0)", "split_check": split_info},
        "sites": site_rec, "banks": bank_rec, "covered": len(covered), "without_h1": missing,
        "seconds": round(time.perf_counter() - t_start, 1),
    }
    (part / "meta.json").write_text(json.dumps(meta, indent=1) + "\n")
    part.rename(out)
    log(f"wrote {out} ({meta['seconds']} s)")
    return 0


def selftest(args: argparse.Namespace) -> int:
    """The rotation of a Gram against the Gram of rotated inputs (float64), and Sums against NumPy, on random data."""
    from formats.block_lut import rotate_h256_f32

    rng = np.random.default_rng(7)
    for K in (256, 512, 2048):
        X = rng.standard_normal((700, K)).astype(np.float32)
        Xr = rotate_h256_f32(X).astype(np.float64)
        ref = Xr.T @ Xr
        got = rotate_gram_full(X.astype(np.float64).T @ X.astype(np.float64))
        err = float(np.max(np.abs(got - ref)) / np.max(np.abs(ref)))
        nb = K // 256
        gb = rotate_gram_blocks(np.stack([(X[:, b * 256:(b + 1) * 256].astype(np.float64).T @ X[:, b * 256:(b + 1) * 256].astype(np.float64))
                                          for b in range(nb)]), K)
        refb = np.stack([ref[b * 256:(b + 1) * 256, b * 256:(b + 1) * 256] for b in range(nb)])
        errb = float(np.max(np.abs(gb - refb)) / np.max(np.abs(refb)))
        assert err < 1e-6 and errb < 1e-6, (K, err, errb)
        print(f"[selftest] K {K}: rotated Gram vs Gram of rotated inputs: full {err:.1e}, blocks {errb:.1e}")
    check_f32_matmul()
    info = check_split_matmul()
    print(f"[selftest] f32 matmul full f32; matrix-unit path {info}")
    for nax in (False, True):
        sums = Sums([0], nax=nax)
        sums.n_experts = 4
        xs = [rng.standard_normal((2, 64, 512)).astype(np.float32) for _ in range(3)]
        for i, x in enumerate(xs):
            sums.cur_split = "fit" if i < 2 else "held"
            sums.tap("model.language_model.layers.0.self_attn.in", mx.array(x).astype(mx.bfloat16), ("a", "b"))
            sums.tap("model.language_model.layers.1.self_attn.in", mx.array(x).astype(mx.bfloat16), ("c",))
            sums.tap("lm_head.in", mx.array(x), ("lm_head",))
            inds = np.sort(rng.integers(0, 4, 128))
            xe = rng.standard_normal((128, 512)).astype(np.float32)
            sums.tap_experts("model.language_model.layers.0", mx.array(xe).astype(mx.bfloat16),
                             mx.array(xe[:, :256]).astype(mx.bfloat16), mx.array(inds.astype(np.uint32)))
            sums.flush()
            if i == 0:
                xe0, inds0 = xe, inds
        xb = [np.array(mx.array(x).astype(mx.bfloat16).astype(mx.float32)).astype(np.float64).reshape(-1, 512) for x in xs]
        want = {("model.language_model.layers.0.self_attn.in", "fit"): xb[0].T @ xb[0] + xb[1].T @ xb[1],
                ("model.language_model.layers.0.self_attn.in", "held"): xb[2].T @ xb[2],
                ("model.language_model.layers.1.self_attn.in", "all"): sum(x_.T @ x_ for x_ in xb),
                ("lm_head.in", "all"): sum(x.reshape(-1, 512).astype(np.float64).T @ x.reshape(-1, 512).astype(np.float64) for x in xs)}
        for key, w in want.items():
            e = float(np.max(np.abs(np.array(sums.sums[key]).astype(np.float64) - w)) / np.max(np.abs(w)))
            assert e < 2e-6, (nax, key, e)
        rec = sums.experts["model.language_model.layers.0.mlp.experts.gate_up_proj"]
        assert int(rec["count"].sum()) == 3 * 128
        print(f"[selftest] Sums (matrix units {nax}): trunk sums and parts match float64; expert counts OK")
    # one expert's blocks, one batch, against NumPy
    sums = Sums([], nax=True)
    sums.n_experts = 4
    sums.tap_experts("L", mx.array(xe0).astype(mx.bfloat16), mx.array(xe0[:, :256]).astype(mx.bfloat16), mx.array(inds0.astype(np.uint32)))
    sums.flush()
    xq = np.array(mx.array(xe0).astype(mx.bfloat16).astype(mx.float32)).astype(np.float64)
    got = np.array(sums.experts["L.mlp.experts.gate_up_proj"]["sum"]).astype(np.float64)
    for e in range(4):
        xe_ = xq[inds0 == e]
        for b in range(2):
            w = xe_[:, b * 256:(b + 1) * 256].T @ xe_[:, b * 256:(b + 1) * 256]
            assert np.max(np.abs(got[e, b] - w)) <= 2e-6 * max(1.0, np.max(np.abs(w))), (e, b)
    print("[selftest] per-expert diagonal blocks match float64")
    print("SELFTEST PASSED")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="GPTQ H1 for every quantized linear of Qwen4-35B-A3B (MLX, a box)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("selftest")
    c = sub.add_parser("collect")
    c.add_argument("--model", type=Path, required=True, help="the BF16 source checkpoint")
    c.add_argument("--tokens", type=Path, required=True, help="int [sequences, ctx] .npy (yaqa_calib*.py)")
    c.add_argument("--out", type=Path, required=True, help="written as <out>.partial, renamed at the end")
    c.add_argument("--max-seqs", type=int, default=None)
    c.add_argument("--batch", type=int, default=4, help="sequences a forward")
    c.add_argument("--split-layers", type=str, default="", help="these layers' inputs also keep fit / held-out sums")
    c.add_argument("--split-at", type=int, default=1536, help="the first held-out sequence")
    c.add_argument("--max-nll", type=float, default=6.0)
    c.add_argument("--no-nax", action="store_true", help="every sum as plain f32 matmul (slower)")
    c.add_argument("--mem-limit-gib", type=float, default=None)
    c.add_argument("--cache-limit-gib", type=float, default=None)
    args = ap.parse_args()
    if args.cmd == "selftest":
        return selftest(args)
    return collect(args)


if __name__ == "__main__":
    raise SystemExit(main())
