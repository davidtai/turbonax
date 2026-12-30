#!/usr/bin/env python3
"""Quantize, package, assemble, and expand Qwen4 PLE n-gram tables ("engrams") as HINT4L, HINT4XL, or HINT4 v2 rows.

The row formats (--format), each one table row of 128 values in one block, no rotation:

  hint4l   L4G16-B128F, 72 bytes (4.5 bits per value), the 16-row HINT4_LUT_G16:
    bytes  0..63  codes: value k in byte k // 2, even k in the low nibble (HINT4L's code order)
    bytes 64..67  selectors, u32 little-endian: nibble g (bits 4g..4g+3) is the table row of values 16g..16g+15
    bytes 68..71  scale s, f32 little-endian
  hint4xl  L4G16M8-B128F, 76 bytes (4.75 bits per value), the 256-row HINT4_LUT_G16_M8 (g16-m8-v1, the HINT4XL
           experts' table, tools/quantize/data/lut_g16_m8_v1.npy):
    bytes  0..63  codes, as above
    bytes 64..71  selectors, one u8 per group: byte 64 + g is the table row of values 16g..16g+15
    bytes 72..75  scale s, f32 little-endian
  hint4v2  L4G16M8-B128F-V2, 76 bytes (4.75 bits per value), locked 16s x 16d half-bits formula
           (formats/formula_lut.py HINT4V2_TABLE, identical to the experts' HINT4 v2 levels, zero lookup table)
  value k = bf16_rne(f32(s) * f32(TABLE[selector of k // 16][code k]))

Objective. Qwen4's per-layer embedding (PLE) reads the gathered embedding e (16 heads x 128 values) only through
key = Wk e and value = Wv e (the joined [key; value] projection). The rounding error d of a row of head h moves
[key; value] by W_h d, W_h = [Wk; Wv][:, 128h : 128h + 128]. Each row owns its scale, selectors and codes, so the
objective separates by row:

    minimise  d^T G_h d,   G_h = W_h^T W_h  (+ 0.01 x mean diagonal, GPTQ's damping)

over the row's 8 selectors, 128 codes and scale. Per-row usage counts weight whole rows, so they cannot change any
row's argmin; the held-out proxy below weights rows by real use instead.

Two Grams (--gram): `raw` is W_h^T W_h of the joined [key; value] projection, so the 8,192 key outputs dominate;
`balanced` is Wk_h^T Wk_h / |Wk|_F^2 + Wv_h^T Wv_h / |Wv|_F^2, the key's and the value's relative output errors counted
alike (for isotropic rows E|W e|^2 is proportional to |W|_F^2). The key is RMS-normed before the gate and the value
is used as it is, so neither output's raw scale is the right weight; the proxy picks between the two.

Subcommands (GPU rounding requires Apple Silicon MLX via formats/gpu_lut.round_tensor; `table` and `assemble` run on CPU):
    selftest                                       round trip of each row format; GPTQ beats RTN on its objective (GPU/MLX)
    proxy    --src BF16 --calib X.npy --seqs a:b   held-out output error of RTN vs GPTQ on calibration n-grams, per
             [--gram G] [--formats hint4l,hint4xl] format (GPU/MLX)
    convert  --src BF16 --out ARTIFACT [--gram G] [--format F]   quantize the full table -> ARTIFACT (8 files + marker +
             report); defaults --gram balanced --format hint4xl (use --format hint4v2 for table-free HINT4 v2) (GPU/MLX)
    expand   --artifact A --pack PACK --dst NEW    NEW = PACK with the table decoded to BF16 inside it (GPU/MLX)
    assemble --pack PACK --artifact A --dst NEW    NEW = PACK with the table replaced (hard links, CPU)
    table    --artifact A --dst TABLEDIR --repo ID package the table as its own directory with ple_ngram_table.json (CPU)
    assemble --pack PACK --table TABLEDIR --dst NEW  attach TABLEDIR beside NEW and record its manifest sha256 in
             [--expect-sha256 SHA]                   config.json; refuses mismatched --expect-sha256 before writing (CPU)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import struct
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

try:
    import numpy as np
except ModuleNotFoundError as exc:
    raise SystemExit(
        f"Missing required dependency ({exc}). Install requirements first:\n"
        f"  pip install -r {Path(__file__).resolve().parent / 'requirements.txt'}"
    ) from None

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from format_records import NGRAM_SHARD_MARK as SHARD_MARK  # noqa: E402
from format_records import NGRAM_TABLE_MANIFEST as TABLE_MANIFEST  # noqa: E402
from formats.block_lut import HINT4_LUT_G16, _get_sym_pos_tables, nearest_level_tables  # noqa: E402
from formats.common import bf16_round  # noqa: E402
from formats.gpu_lut import RoundForm, is_gpu_available, round_tensor  # noqa: E402
from formats.job_memory import admit, read_range, read_safetensors_header, sha256_file, tensor_bill  # noqa: E402
from formats.staging import atomic_write_text, begin_pack_dir, check_pack_dir, commit_pack_dir, publish_pack  # noqa: E402
from formats.mlx_f32 import mx as _mx  # noqa: E402

ROW = 128
GROUP = 16
NGRP = ROW // GROUP
DAMP = 0.01
ALPHAS = (0.82, 0.88, 0.94, 1.00, 1.06, 1.12)  # pack_lut_gptq_b256f's start-scale search
M8_ALPHAS = (0.94, 1.00, 1.06)  # the 256-row table: each assign tries 16x the rows; the sweep and the refit still run
RTN_ALPHAS = (0.90, 1.00, 1.10)  # quantize_hint4l.py's RTN default (round_settings), two passes
ART_FILES = 8
CHUNK = 16384


class Fmt:
    """One n-gram row format: the one owner of its table, its row layout, its pack and its decode."""

    def __init__(self, key: str, name: str, lut_name: str, lut: np.ndarray, sel_bytes: int, alphas):
        self.key, self.name, self.lut_name, self.alphas = key, name, lut_name, alphas
        self.lut = np.ascontiguousarray(lut, dtype=np.int8)
        self.lut_f = self.lut.astype(np.float64)
        self.lut_sha256 = hashlib.sha256(self.lut.tobytes()).hexdigest()
        self.sel_bytes = sel_bytes  # 4: a u32 of 8 nibble selectors (16-row table); 8: one u8 per group (256 rows)
        self.row_bytes = ROW // 2 + sel_bytes + 4
        l8 = self.lut.astype(np.int16)
        # The G16 table: sorted and odd-symmetric, so _assign keeps its positive-half fast path (what HINT4L shipped with).
        self.sym = bool(np.all(l8[:, 8:] > 0) and np.all(l8[:, :8] == -l8[:, 15:7:-1]) and np.all(np.diff(l8[:, 8:], axis=1) > 0))
        if self.sym:
            self.pos_idx, self.pos_q = _get_sym_pos_tables(self.lut)
        _ni, nq = nearest_level_tables(self.lut)
        self.near_q = nq  # f64 [n, 512]
        self.near_q32 = nq.astype(np.float32)

    def pack(self, idx: np.ndarray, sel: np.ndarray, scale: np.ndarray) -> np.ndarray:
        """idx [R, 128] code indices 0..15, sel [R, 8] table rows, scale [R] f32 -> [R, row_bytes] u8."""
        r = idx.shape[0]
        idx = idx.astype(np.uint8)
        out = np.empty((r, self.row_bytes), dtype=np.uint8)
        out[:, :64] = idx[:, 0::2] | (idx[:, 1::2] << 4)
        if self.sel_bytes == 4:
            word = np.zeros(r, dtype=np.uint32)
            for g in range(NGRP):
                word |= sel[:, g].astype(np.uint32) << np.uint32(4 * g)
            out[:, 64:68] = word.astype("<u4").view(np.uint8).reshape(r, 4)
        else:
            out[:, 64:72] = sel.astype(np.uint8)
        o = 64 + self.sel_bytes
        out[:, o:o + 4] = np.asarray(scale, dtype="<f4").view(np.uint8).reshape(r, 4)
        return out

    def decode_bf16(self, packed: np.ndarray) -> np.ndarray:
        """[R, row_bytes] u8 -> [R, 128] u16 bf16 bits: bf16_rne(f32(s) * f32(TABLE[sel][code]))."""
        r = packed.shape[0]
        codes = packed[:, :64]
        idx = np.empty((r, ROW), dtype=np.uint8)
        idx[:, 0::2] = codes & 15
        idx[:, 1::2] = codes >> 4
        if self.sel_bytes == 4:
            word = np.ascontiguousarray(packed[:, 64:68]).view("<u4").reshape(r)
            sel = ((word[:, None] >> (np.arange(NGRP, dtype=np.uint32) * 4)) & 15).astype(np.intp)
        else:
            sel = packed[:, 64:72].astype(np.intp)
        o = 64 + self.sel_bytes
        s = np.ascontiguousarray(packed[:, o:o + 4]).view("<f4").reshape(r).astype(np.float32)
        lev = self.lut[np.repeat(sel, GROUP, axis=1), idx].astype(np.float32)
        v = (s[:, None] * lev).astype(np.float32)
        return (bf16_round(v).astype(np.float32).view(np.uint32) >> 16).astype(np.uint16)

    def marker(self) -> Dict:
        return {"format": self.name, "row_width": ROW, "row_bytes": self.row_bytes, "lut": self.lut_name,
                "lut_sha256": self.lut_sha256, "rotation": "none"}


_FMTS: Dict[str, Fmt] = {}
FORMAT_KEYS = ("hint4l", "hint4xl", "hint4v2")


def load_hint4xl_lut() -> np.ndarray:
    import hint_spec  # the g16-m8-v1 table's id and sha256 (docs/formats/hint4.md)

    path = Path(__file__).resolve().parent / "data" / "lut_g16_m8_v1.npy"
    lut = np.load(path)
    if lut.dtype != np.int8 or lut.shape != (256, 16):
        raise SystemExit(f"STOP {path}: the M8 table must be int8 [256, 16], got {lut.dtype} {lut.shape}")
    if hashlib.sha256(np.ascontiguousarray(lut).tobytes()).hexdigest() != hint_spec.LUT_TABLE_SHA256:
        raise SystemExit(f"STOP {path} is not {hint_spec.LUT_ID}")
    return lut


def fmt_of(key: str) -> Fmt:
    if key not in _FMTS:
        if key == "hint4l":
            _FMTS[key] = Fmt("hint4l", "L4G16-B128F", "HINT4_LUT_G16", HINT4_LUT_G16, 4, ALPHAS)
        elif key == "hint4xl":
            _FMTS[key] = Fmt("hint4xl", "L4G16M8-B128F", "HINT4_LUT_G16_M8", load_hint4xl_lut(), 8, M8_ALPHAS)
        elif key == "hint4v2":
            from formats.formula_lut import HINT4V2_TABLE

            _FMTS[key] = Fmt("hint4v2", "L4G16M8-B128F-V2", HINT4V2_TABLE.name, HINT4V2_TABLE.table(), 8, M8_ALPHAS)
        else:
            raise SystemExit(f"STOP format {key}: want one of {FORMAT_KEYS}")
    return _FMTS[key]


def write_safetensors(path: Path, entries: List[Tuple[str, str, List[int], bytes]]) -> None:
    hdr: Dict = {}
    off = 0
    for name, dtype, shape, buf in entries:
        hdr[name] = {"dtype": dtype, "shape": shape, "data_offsets": [off, off + len(buf)]}
        off += len(buf)
    hb = json.dumps(hdr, separators=(",", ":")).encode()
    hb += b" " * ((8 - len(hb) % 8) % 8)
    tmp = path.with_name(path.name + ".partial")
    with tmp.open("wb") as f:
        f.write(struct.pack("<Q", len(hb)))
        f.write(hb)
        for _, _, _, buf in entries:
            f.write(buf)
    tmp.rename(path)


def tool_commit() -> str:
    import subprocess

    here = str(Path(__file__).resolve().parent)
    try:
        sha = subprocess.run(["git", "-C", here, "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "-C", here, "status", "--porcelain", "--untracked-files=no", "--", "."],
                               capture_output=True, text=True, check=True).stdout.strip()
        return sha + ("-dirty" if dirty else "")
    except Exception:
        p = Path(here) / "TOOL_COMMIT"
        return p.read_text().strip() if p.exists() else "unknown"


# ---------------------------------------------------------------------------------------------------------------
# The row format


def bf16_bits_to_f32(u16: np.ndarray) -> np.ndarray:
    return (np.asarray(u16, dtype=np.uint16).astype(np.uint32) << 16).view(np.float32)


# ---------------------------------------------------------------------------------------------------------------
# Rounding


def gptq_rows_gpu(w: np.ndarray, gram: np.ndarray, fmt: Fmt) -> np.ndarray:
    """GPTQ/LDLQ on one head's rows w [R, 128] under its Gram, on the GPU (round_tensor, form hint4-b128f) -> packed rows
    [R, row_bytes] u8. Start scale: the diag(H)-weighted search (2 passes per alpha of fmt.alphas); sweep: act-order
    LDLQ with one 128-value block per row; then the closed-form scale s = q^T H w / q^T H q, kept where it lowers
    d^T H d (H damped by DAMP x mean diagonal). The numpy reference: tests/reference/ngram_ref.py gptq_rows."""
    idx, sel, sc = round_tensor(np.ascontiguousarray(w, dtype=np.float32), np.asarray(gram),
                                RoundForm("hint4-b128f", lut=fmt.lut, alphas=tuple(fmt.alphas), damp=DAMP))
    return fmt.pack(idx, sel, sc)


_DEFAULT_GPTQ_ROWS_GPU = gptq_rows_gpu


def row_objective(w: np.ndarray, v: np.ndarray, gram: np.ndarray) -> np.ndarray:
    d = np.asarray(v, dtype=np.float64) - np.asarray(w, dtype=np.float64)
    return np.einsum("rk,rk->r", d @ gram, d)


# ---------------------------------------------------------------------------------------------------------------
# The source table and the PLE tensors


class Source:
    def __init__(self, src: Path):
        self.src = src
        idx_path = src / "model.safetensors.index.json"
        if not idx_path.is_file():
            raise SystemExit(f"STOP {src}: missing model.safetensors.index.json")
        self.wm = json.loads(idx_path.read_text())["weight_map"]
        shards = {}
        for k, fname in self.wm.items():
            if SHARD_MARK in k and k.endswith(".weight"):
                shards[int(k.split(SHARD_MARK)[1][: -len(".weight")])] = (k, fname)
        if not shards or sorted(shards) != list(range(len(shards))):
            raise SystemExit(f"STOP {src}: n-gram shards are not 0..n-1")
        self.prefix = shards[0][0].split(SHARD_MARK)[0]
        self.names, self.files, self.offs, rows = [], [], [], []
        hdrs: Dict[str, Tuple[Dict, int]] = {}
        for i in range(len(shards)):
            k, fname = shards[i]
            if fname not in hdrs:
                hdrs[fname] = read_safetensors_header(src / fname)
            hdr, base = hdrs[fname]
            t = hdr[k]
            if t["dtype"] != "BF16" or len(t["shape"]) != 2 or t["shape"][1] != ROW:
                raise SystemExit(f"STOP {k}: {t['dtype']} {t['shape']}, want BF16 [rows, {ROW}]")
            self.names.append(k)
            self.files.append(fname)
            self.offs.append(base + t["data_offsets"][0])
            rows.append(t["shape"][0])
        self.shard_rows = np.array(rows, dtype=np.int64)
        self.first = np.concatenate([[0], np.cumsum(self.shard_rows)]).astype(np.int64)
        self.rows = int(self.first[-1])
    def shard(self, i: int) -> np.ndarray:
        """Shard i's BF16 bits [rows, 128], read whole with no page cache (formats/job_memory); not kept."""
        n = int(self.shard_rows[i])
        return np.frombuffer(read_range(self.src / self.files[i], self.offs[i], n * ROW * 2), dtype=np.uint16).reshape(n, ROW)

    def gather(self, row_ids: np.ndarray) -> np.ndarray:
        """BF16 bits [N, 128] of the given global row ids."""
        sid = np.searchsorted(self.first, row_ids, side="right") - 1
        out = np.empty((len(row_ids), ROW), dtype=np.uint16)
        for s in np.unique(sid):
            m = sid == s
            out[m] = self.shard(int(s))[row_ids[m] - self.first[s]]
        return out

    def tensor(self, name: str) -> np.ndarray:
        fname = self.wm[name]
        hdr, base = read_safetensors_header(self.src / fname)
        t = hdr[name]
        o0, o1 = t["data_offsets"]
        raw = read_range(self.src / fname, base + o0, o1 - o0)
        dt = {"BF16": np.uint16, "F32": np.float32, "I64": np.int64, "I32": np.int32}[t["dtype"]]
        a = np.frombuffer(raw, dtype=dt).reshape(t["shape"])
        return bf16_bits_to_f32(a) if t["dtype"] == "BF16" else a.copy()

    def ple(self):
        p = self.prefix + ".ple."
        wk = self.tensor(p + "key_proj.weight").astype(np.float64)
        wv = self.tensor(p + "value_proj.weight").astype(np.float64)
        hash_ = dict(
            mult=self.tensor(p + "ple_embedding.layer_multipliers").astype(np.int64).reshape(-1),
            offsets=self.tensor(p + "ple_embedding.ngram_heads_offsets").astype(np.int64).reshape(-1),
            vocab=self.tensor(p + "ple_embedding.ngram_heads_vocab_sizes").astype(np.int64).reshape(-1),
        )
        norm_key = self.tensor(p + "norm_key.weight").astype(np.float64).reshape(-1)
        return wk, wv, hash_, norm_key


GRAMS = ("raw", "balanced")


def head_grams(wk: np.ndarray, wv: np.ndarray, n_heads: int, mode: str) -> List[np.ndarray]:
    if wk.shape[1] != n_heads * ROW or wv.shape[1] != n_heads * ROW:
        raise SystemExit(f"STOP projection K {wk.shape[1]} != {n_heads} heads x {ROW}")
    if mode == "raw":
        ak = av = 1.0
    elif mode == "balanced":
        ak, av = 1.0 / float(np.sum(wk * wk)), 1.0 / float(np.sum(wv * wv))
    else:
        raise SystemExit(f"STOP --gram {mode}")
    out = []
    for h in range(n_heads):
        k, v = wk[:, h * ROW:(h + 1) * ROW], wv[:, h * ROW:(h + 1) * ROW]
        out.append(ak * (k.T @ k) + av * (v.T @ v))
    return out


def ngram_rows(tokens: np.ndarray, mult: np.ndarray, vocab: np.ndarray, offs: np.ndarray, eos: int,
               ngram: int, per: int) -> np.ndarray:
    """The plugin's NgramHash.rowIds (ple_table.zig) for one sequence from a fresh context: [T, heads] row ids."""
    ctx = ngram - 1
    full = np.concatenate([np.full(ctx, eos, np.int64), np.asarray(tokens, np.int64)])
    t = np.arange(full.size, dtype=np.int64)
    incl = np.maximum.accumulate(np.where(full == eos, t, -1))
    excl = np.concatenate([[-1], incl[:-1]])
    seg = (t - (excl + 1))[ctx:]
    tt = t[ctx:]
    out = np.empty((tt.size, ctx * per), dtype=np.int64)
    with np.errstate(over="ignore"):
        mixed = full[ctx:] * mult[0]
        pos = 1
        for n in range(2, ngram + 1):
            while pos < n:
                valid = (seg >= pos) & (tt >= pos)
                mixed = mixed ^ (np.where(valid, full[tt - pos], eos) * mult[pos])
                pos += 1
            for hh in range((n - 2) * per, (n - 1) * per):
                out[:, hh] = np.mod(mixed, vocab[hh]) + offs[hh]
    return out


# ---------------------------------------------------------------------------------------------------------------
# selftest


def cmd_selftest(_args) -> int:
    if not is_gpu_available():
        raise SystemExit(
            "selftest requires an Apple Silicon Metal GPU with MLX installed "
            "(pip install -r tools/quantize/requirements.txt)."
        )
    from tests.reference.ngram_ref import rtn_rows  # RTN, the comparison arm (a check, not the table's rounder)

    ok = True
    for key in FORMAT_KEYS:
        fmt = fmt_of(key)
        rng = np.random.default_rng(1207)
        r = 4096
        idx = rng.integers(0, 16, (r, ROW)).astype(np.uint8)
        sel = rng.integers(0, fmt.lut.shape[0], (r, NGRP)).astype(np.uint8)
        s = (rng.random(r).astype(np.float32) * np.float32(0.01)) + np.float32(1e-4)
        packed = fmt.pack(idx, sel, s)
        rows_checked = np.arange(0, r, 97)
        ref = np.empty((len(rows_checked), ROW), dtype=np.uint16)
        for j, i in enumerate(rows_checked):  # a reference decode by hand, value by value
            for k in range(ROW):
                v = np.float32(s[i]) * np.float32(fmt.lut[sel[i, k // GROUP], idx[i, k]])
                ref[j, k] = int(bf16_round(np.array([v], np.float32))[0].astype(np.float32).view(np.uint32)) >> 16
        ok_rt = np.array_equal(fmt.decode_bf16(packed)[rows_checked], ref)
        o = 64 + fmt.sel_bytes
        sel0 = (struct.unpack("<I", packed[0, 64:68].tobytes())[0] & 15) if fmt.sel_bytes == 4 else int(packed[0, 64 + 3])
        want0 = sel[0, 0] if fmt.sel_bytes == 4 else sel[0, 3]
        ok_layout = bool(packed[0, 0] & 15 == idx[0, 0] and packed[0, 0] >> 4 == idx[0, 1] and sel0 == want0
                         and struct.unpack("<f", packed[0, o:o + 4].tobytes())[0] == s[0] and packed.shape[1] == fmt.row_bytes)
        print(f"[selftest] {key} ({fmt.name}, {fmt.row_bytes} B): round trip {'PASS' if ok_rt else 'FAIL'}; "
              f"byte layout {'PASS' if ok_layout else 'FAIL'}")
        # GPTQ vs RTN on the GPTQ objective, a correlated projection and heavy-tailed rows
        wproj = rng.standard_normal((640, ROW)) @ (np.eye(ROW) + 0.6 * rng.standard_normal((ROW, ROW)) / np.sqrt(ROW))
        gram = wproj.T @ wproj
        rows = rng.laplace(size=(2048, ROW)) * 0.02
        v_g = bf16_bits_to_f32(fmt.decode_bf16(gptq_rows_gpu(rows, gram, fmt)))
        v_r = bf16_bits_to_f32(rtn_rows(rows, fmt))
        o_g = row_objective(rows, v_g, gram).mean()
        o_r = row_objective(rows, v_r, gram).mean()
        ok_gain = o_g < 0.9 * o_r
        print(f"[selftest] {key} GPTQ objective {o_g:.6e} vs RTN {o_r:.6e} (ratio {o_g / o_r:.3f}, want < 0.9): "
              f"{'PASS' if ok_gain else 'FAIL'}")
        ok = ok and ok_rt and ok_layout and ok_gain
    print("SELFTEST " + ("PASSED" if ok else "FAILED"))
    return 0 if ok else 1


# ---------------------------------------------------------------------------------------------------------------
# proxy


def _proxy_head(args):
    """One head's rows: RTN (the reference, tests/reference/ngram_ref.py) and GPTQ (the GPU, as convert rounds) for each
    format on one Gram. Returns ({arm: bf16 bits}, {fmt: (obj gptq, obj rtn, w^T G w)}, {fmt: GPTQ seconds})."""
    from tests.reference.ngram_ref import rtn_rows

    w_bits, gram, keys = args
    w = bf16_bits_to_f32(w_bits)
    bits, obj, secs = {}, {}, {}
    wgw = np.einsum("rk,rk->r", w.astype(np.float64) @ gram, w.astype(np.float64)).sum()
    for key in keys:
        fmt = fmt_of(key)
        bits["rtn-" + key] = rtn_rows(w, fmt)
        t0 = time.time()
        bits["gptq-" + key] = fmt.decode_bf16(gptq_rows_gpu(w, gram, fmt))
        secs[key] = time.time() - t0
        obj[key] = (row_objective(w, bf16_bits_to_f32(bits["gptq-" + key]), gram).sum(),
                    row_objective(w, bf16_bits_to_f32(bits["rtn-" + key]), gram).sum(), wgw)
    return bits, obj, secs


def cmd_proxy(args) -> int:
    if not is_gpu_available():
        raise SystemExit(
            "proxy requires an Apple Silicon Metal GPU with MLX installed "
            "(pip install -r tools/quantize/requirements.txt)."
        )
    keys = tuple(args.formats.split(","))
    for k in keys:
        fmt_of(k)
    src = Source(args.src)
    cfg = json.loads((args.src / "config.json").read_text())
    tc = cfg.get("text_config", cfg)
    eos = int(tc["eos_token_id"][0] if isinstance(tc["eos_token_id"], list) else tc["eos_token_id"])
    ngram, per = int(tc["ngram_size"]), int(tc["heads_per_ngram"])
    wk, wv, hp, norm_key = src.ple()
    n_heads = (ngram - 1) * per
    grams = head_grams(wk, wv, n_heads, args.gram)
    a, b = (int(x) for x in args.seqs.split(":"))
    toks = np.load(args.calib)[a:b]
    rows = np.stack([ngram_rows(s, hp["mult"], hp["vocab"], hp["offsets"], eos, ngram, per) for s in toks])
    rows = rows.reshape(-1, n_heads)
    for hh in range(n_heads):
        lo, hi = hp["offsets"][hh], hp["offsets"][hh] + hp["vocab"][hh]
        if rows[:, hh].min() < lo or rows[:, hh].max() >= hi:
            raise SystemExit(f"STOP head {hh} row ids outside its range")
    print(f"[proxy] {toks.shape[0]} held-out sequences x {toks.shape[1]} tokens = {rows.shape[0]} tokens, "
          f"{rows.size} lookups; gram {args.gram}; formats {', '.join(keys)}", flush=True)
    inv_per_head, jobs = [], []
    for hh in range(n_heads):
        u, inv = np.unique(rows[:, hh], return_inverse=True)
        inv_per_head.append(inv)
        jobs.append((src.gather(u), grams[hh], keys))
    n_u = sum(j[0].shape[0] for j in jobs)
    print(f"[proxy] unique rows {n_u}", flush=True)
    res = [_proxy_head(j) for j in jobs]
    arms = [p + k for k in keys for p in ("rtn-", "gptq-")]
    n_tok = rows.shape[0]
    emb = {k: np.empty((n_tok, n_heads * ROW), dtype=np.float32) for k in ["bf16"] + arms}
    objs = {k: [0.0, 0.0, 0.0] for k in keys}
    secs = dict.fromkeys(keys, 0.0)
    for hh in range(n_heads):
        bits, obj, sc = res[hh]
        inv = inv_per_head[hh]
        sl = slice(hh * ROW, (hh + 1) * ROW)
        emb["bf16"][:, sl] = bf16_bits_to_f32(jobs[hh][0])[inv]
        for k in arms:
            emb[k][:, sl] = bf16_bits_to_f32(bits[k])[inv]
        for k in keys:
            for i in range(3):
                objs[k][i] += float(obj[k][i])
            secs[k] += sc[k]
    wk32, wv32 = wk.astype(np.float32), wv.astype(np.float32)
    hidden = wv.shape[0]
    hc = wk.shape[0] // hidden
    gamma = (1.0 + norm_key.reshape(hc, hidden)).astype(np.float32)
    metrics = ("emb", "key", "value", "keynorm")
    acc = {k: dict.fromkeys(metrics, 0.0) for k in arms}
    ref = dict.fromkeys(metrics, 0.0)

    def knorm(k):
        k4 = k.reshape(k.shape[0], hc, hidden)
        return k4 / np.sqrt(np.mean(k4 * k4, axis=-1, keepdims=True) + 1e-6) * gamma

    for c0 in range(0, n_tok, 8192):
        c1 = min(n_tok, c0 + 8192)
        e0 = emb["bf16"][c0:c1]
        k0, v0 = e0 @ wk32.T, e0 @ wv32.T
        n0 = knorm(k0)
        ref["emb"] += float(np.sum(e0.astype(np.float64) ** 2))
        ref["key"] += float(np.sum(k0.astype(np.float64) ** 2))
        ref["value"] += float(np.sum(v0.astype(np.float64) ** 2))
        ref["keynorm"] += float(np.sum(n0.astype(np.float64) ** 2))
        for arm in arms:
            e1 = emb[arm][c0:c1]
            k1, v1 = e1 @ wk32.T, e1 @ wv32.T
            acc[arm]["emb"] += float(np.sum((e1 - e0).astype(np.float64) ** 2))
            acc[arm]["key"] += float(np.sum((k1 - k0).astype(np.float64) ** 2))
            acc[arm]["value"] += float(np.sum((v1 - v0).astype(np.float64) ** 2))
            acc[arm]["keynorm"] += float(np.sum((knorm(k1) - n0).astype(np.float64) ** 2))
    rel = {arm: {m: acc[arm][m] / ref[m] for m in metrics} for arm in arms}
    out = {"calib": str(args.calib), "seqs": args.seqs, "tokens": int(n_tok), "unique_rows": int(n_u), "gram": args.gram,
           "formats": {k: fmt_of(k).marker() for k in keys}, "held_out_rel_sq_error": rel,
           "row_objective_rel": {k: {"gptq": objs[k][0] / objs[k][2], "rtn": objs[k][1] / objs[k][2]} for k in keys},
           "gptq_rows_per_s": {k: n_u / max(secs[k], 1e-9) for k in keys}, "tool_commit": tool_commit()}
    print("[proxy] relative squared error on held-out lookups (sum |err|^2 / sum |ref|^2):")
    print(f"  {'metric':<20}" + "".join(f"{arm:>16}" for arm in arms))
    for m in metrics:
        print(f"  {m + ' (held-out)':<20}" + "".join(f"{rel[arm][m]:>16.4e}" for arm in arms))
    for k in keys:
        o = out["row_objective_rel"][k]
        print(f"  {k}: GPTQ/RTN key {rel['gptq-' + k]['key'] / rel['rtn-' + k]['key']:.3f} value "
              f"{rel['gptq-' + k]['value'] / rel['rtn-' + k]['value']:.3f} keynorm "
              f"{rel['gptq-' + k]['keynorm'] / rel['rtn-' + k]['keynorm']:.3f} emb {rel['gptq-' + k]['emb'] / rel['rtn-' + k]['emb']:.3f}; "
              f"row dGd GPTQ {o['gptq']:.4e} RTN {o['rtn']:.4e}; GPTQ {out['gptq_rows_per_s'][k]:.0f} rows/s "
              f"on the GPU, full table {src.rows} rows ~ {src.rows / out['gptq_rows_per_s'][k] / 3600:.2f} hours")
    if set(keys) >= {"hint4l", "hint4xl"}:
        # HINT4XL against HINT4L (both GPTQ on this Gram): require <= 0.95 relative error on key, value, and keynorm.
        xl = {m: rel["gptq-hint4xl"][m] / rel["gptq-hint4l"][m] for m in metrics}
        clear = all(xl[m] <= 0.95 for m in ("key", "value", "keynorm"))
        out["hint4xl_over_hint4l"] = xl
        out["hint4xl_clearly_lower"] = clear
        print("  HINT4XL / HINT4L (GPTQ): " + " ".join(f"{m} {xl[m]:.3f}" for m in metrics))
        print("PROXY_XL " + ("CLEARLY_LOWER" if clear else "NOT_CLEARLY_LOWER"))
    v2 = [k for k in keys if k.startswith("hint4v2")]
    if v2 and "hint4xl" in keys:
        worst = {k: max(rel["gptq-" + k][m] / rel["gptq-hint4xl"][m] for m in ("key", "value", "keynorm")) for k in v2}
        out["hint4v2_over_hint4xl_worst"] = worst
        print("  HINT4v2 / HINT4XL (GPTQ), worst of key, value, keynorm: " + " ".join(f"{k} {x:.3f}" for k, x in worst.items()))
    args.out.mkdir(parents=True, exist_ok=True)
    atomic_write_text(args.out / "proxy.json", json.dumps(out, indent=1) + "\n")
    return 0


# ---------------------------------------------------------------------------------------------------------------
# convert


def _shard_slice_sha256(dst_file: Path, data_off: int, nbytes: int) -> str:
    h = hashlib.sha256()
    rem = nbytes
    pos = data_off
    while rem > 0:
        c = min(rem, 16 * 1024 * 1024)
        h.update(read_range(dst_file, pos, c))
        pos += c
        rem -= c
    return h.hexdigest()


def _done_matches_disk(done: Path, dst_file: Path, data_off: int, nbytes: int, file_size: int) -> bool:
    """Return True iff `done` exists and its recorded shard_sha256 matches the exact slice currently on disk."""
    if not done.is_file() or not dst_file.is_file():
        return False
    try:
        if dst_file.stat().st_size != file_size:
            return False
        rec = json.loads(done.read_text())
    except (OSError, ValueError):
        return False
    if not isinstance(rec, dict):
        return False
    if (
        rec.get("file") != dst_file.name
        or rec.get("data_off") != data_off
        or rec.get("nbytes") != nbytes
        or not isinstance(rec.get("shard_sha256"), str)
    ):
        return False
    return _shard_slice_sha256(dst_file, data_off, nbytes) == rec["shard_sha256"]


def _convert_shard(i: int, dst_file: str, data_off: int, file_size: int, work: str, src: "Source",
                   grams: List[np.ndarray], offsets: np.ndarray, fmt: Fmt):
    """Round shard i on the GPU and write its rows in place into its staged (preallocated) artifact file; a .done file
    records the slice SHA-256 so a restart inside .partial skips shard i iff the bytes on disk still match."""
    done = Path(work) / f"shard_{i:04d}.done"
    n = int(src.shard_rows[i])
    nbytes = n * fmt.row_bytes
    dst_p = Path(dst_file)
    if done.exists():
        if _done_matches_disk(done, dst_p, data_off, nbytes, file_size):
            return i, None
        done.unlink()
    first = int(src.first[i])
    t0 = time.time()
    out = np.memmap(dst_file, dtype=np.uint8, mode="r+", offset=data_off, shape=(n, fmt.row_bytes))
    obj_q = obj_w = 0.0
    sh = src.shard(i)
    for c0 in range(0, n, CHUNK):
        c1 = min(n, c0 + CHUNK)
        ids = np.arange(first + c0, first + c1, dtype=np.int64)
        head = np.clip(np.searchsorted(offsets, ids, side="right") - 1, 0, len(grams) - 1)
        for hh in np.unique(head):
            m = np.nonzero(head == hh)[0]
            r0, r1 = c0 + int(m[0]), c0 + int(m[-1]) + 1
            w = bf16_bits_to_f32(np.asarray(sh[r0:r1]))
            packed = gptq_rows_gpu(w, grams[hh], fmt)
            out[r0:r1] = packed
            v = bf16_bits_to_f32(fmt.decode_bf16(packed))
            obj_q += float(row_objective(w, v, grams[hh]).sum())
            obj_w += float(np.einsum("rk,rk->r", w.astype(np.float64) @ grams[hh], w.astype(np.float64)).sum())
    out.flush()
    del out
    st = dict(
        seconds=time.time() - t0,
        obj_q=obj_q,
        obj_w=obj_w,
        file=dst_p.name,
        data_off=data_off,
        nbytes=nbytes,
        shard_sha256=_shard_slice_sha256(dst_p, data_off, nbytes),
    )
    atomic_write_text(done, json.dumps(st))
    return i, st


def _layout(src: Source, fmt: Fmt) -> Tuple[Dict[str, str], Dict[str, List[Tuple[int, str, int]]]]:
    """The artifact's files: ART_FILES safetensors files of consecutive shards. Returns (tensor -> file,
    file -> [(shard, tensor, data offset in the file)])."""
    n_sh = len(src.names)
    per_file = (n_sh + ART_FILES - 1) // ART_FILES
    idx: Dict[str, str] = {}
    files: Dict[str, List[Tuple[int, str, int]]] = {}
    for fi in range(ART_FILES):
        fname = f"model-ple-ngram-{fmt.key}-{fi + 1:05d}-of-{ART_FILES:05d}.safetensors"
        hdr: Dict = {}
        off = 0
        shards = list(range(fi * per_file, min(n_sh, (fi + 1) * per_file)))
        for i in shards:
            nb = int(src.shard_rows[i]) * fmt.row_bytes
            hdr[src.names[i]] = {"dtype": "U8", "shape": [int(src.shard_rows[i]), fmt.row_bytes], "data_offsets": [off, off + nb]}
            off += nb
        hb = json.dumps(hdr, separators=(",", ":")).encode()
        hb += b" " * ((8 - len(hb) % 8) % 8)
        files[fname] = [(i, src.names[i], 8 + len(hb) + hdr[src.names[i]]["data_offsets"][0]) for i in shards]
        files[fname].append((-1, hb.decode(), 8 + len(hb) + off))  # (-1, header json, file size)
        for i in shards:
            idx[src.names[i]] = fname
    return idx, files


def _convert_spec(args, src: Source, fmt: Fmt, n_heads: int, grams: List[np.ndarray]) -> Dict:
    """Canonical settings + source digest written into work/convert_spec.json so a resume with different
    settings or a different source checkpoint fails closed before touching any shard or marker."""
    g_h = hashlib.sha256()
    for g in grams:
        g_h.update(np.ascontiguousarray(g, dtype=np.float64).tobytes())
    idx_path = args.src / "model.safetensors.index.json"
    spec = {
        "format": fmt.key,
        "format_name": fmt.name,
        "row_bytes": fmt.row_bytes,
        "lut_sha256": fmt.marker()["lut_sha256"],
        "gram": args.gram,
        "damp": DAMP,
        "alphas": list(fmt.alphas),
        "rows": src.rows,
        "shards": len(src.names),
        "n_heads": n_heads,
        "source_config_sha256": sha256_file(args.src / "config.json"),
        "source_index_sha256": sha256_file(idx_path) if idx_path.exists() else None,
        "grams_sha256": g_h.hexdigest(),
    }
    spec["digest"] = hashlib.sha256(json.dumps(spec, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    return spec


def cmd_convert(args) -> int:
    if gptq_rows_gpu is _DEFAULT_GPTQ_ROWS_GPU and not is_gpu_available():
        raise SystemExit(
            "convert requires an Apple Silicon Metal GPU with MLX installed "
            "(pip install -r tools/quantize/requirements.txt). "
            "Use `table`, `assemble`, or `verify` on CPU-only machines."
        )
    out = args.out
    if out.resolve() == args.src.resolve():
        raise SystemExit(f"STOP: --out ({out}) must not be the same directory as --src ({args.src})")
    if out.exists() or out.is_symlink():
        raise SystemExit(f"STOP {out} exists: finished artifacts are never overwritten or resumed in place")
    src = Source(args.src)
    admit(tensor_bill((CHUNK, ROW), ROW) + 3 * int(src.shard_rows.max()) * ROW * 2, f"ple n-gram convert {args.out}")
    cfg = json.loads((args.src / "config.json").read_text())
    tc = cfg.get("text_config", cfg)
    n_heads = (int(tc["ngram_size"]) - 1) * int(tc["heads_per_ngram"])
    wk, wv, hp, _nk = src.ple()
    grams = head_grams(wk, wv, n_heads, args.gram)
    fmt = fmt_of(args.format)
    part = out.with_name(out.name + ".partial")
    if part.is_symlink():
        raise SystemExit(f"STOP {part} is a symlink: refused")
    work = part / "work"
    spec = _convert_spec(args, src, fmt, n_heads, grams)
    spec_path = work / "convert_spec.json"
    if spec_path.exists():
        try:
            prev = json.loads(spec_path.read_text())
        except (OSError, ValueError) as e:
            raise SystemExit(f"STOP {part}: unreadable {spec_path} ({e}); remove {part} or use a fresh --out") from None
        if not isinstance(prev, dict) or prev.get("digest") != spec["digest"]:
            diffs = [
                f"{k}: existing={prev.get(k) if isinstance(prev, dict) else None!r} != requested={spec[k]!r}"
                for k in sorted(spec)
                if k != "digest" and (not isinstance(prev, dict) or prev.get(k) != spec[k])
            ]
            raise SystemExit(
                f"STOP {part}: resume settings mismatch ({'; '.join(diffs) or 'digest mismatch'}); use a fresh --out"
            )
    else:
        has_prior = part.exists() and (
            (work.exists() and any(work.glob("shard_*.done")))
            or any(part.glob("model-ple-ngram-*.safetensors"))
            or (part / "ple_ngram_quant.json").exists()
        )
        if has_prior:
            raise SystemExit(
                f"STOP {part}: existing unlabelled conversion files without work/convert_spec.json; use a fresh --out"
            )
        work.mkdir(parents=True, exist_ok=True)
        atomic_write_text(spec_path, json.dumps(spec, indent=1, sort_keys=True) + "\n")
    # Never leave stale finish markers inside .partial while shards are being written or verified.
    for mf in ("ple_ngram_quant.json", "ple_ngram.index.json", "ple_ngram_report.json"):
        mp = part / mf
        if mp.exists():
            mp.unlink()
    art_index, files = _layout(src, fmt)
    tasks = []
    for fname, items in files.items():
        hb, size = items[-1][1].encode(), items[-1][2]
        path = part / fname
        if not path.exists():
            with path.open("wb") as f:
                f.write(struct.pack("<Q", len(hb)))
                f.write(hb)
                f.truncate(size)
        if path.stat().st_size != size:
            raise SystemExit(f"STOP {path} size {path.stat().st_size} != {size}")
        tasks += [(i, str(path), off, size, str(work)) for i, _name, off in items[:-1]]
    tasks.sort()
    n_sh = len(src.names)
    print(f"[convert] {src.rows} rows in {n_sh} shards, {n_heads} heads, format {fmt.key} ({fmt.name}, {fmt.row_bytes} B), "
          f"gram {args.gram}, on the GPU -> {part}", flush=True)
    stats: Dict[int, Dict] = {}
    t0 = time.time()
    for task in tasks:
        i, st = _convert_shard(*task, src, grams, hp["offsets"], fmt)
        if st is not None:
            stats[i] = st
            print(f"[convert] shard {i} {st['seconds']:.0f} s, objective rel {st['obj_q'] / max(st['obj_w'], 1e-30):.4e}"
                  f" ({len(stats)} done, {time.time() - t0:.0f} s)", flush=True)
    verify_artifact(part, src, fmt, art_index=art_index)
    all_stats = {i: json.loads((work / f"shard_{i:04d}.done").read_text()) for i in range(n_sh)}
    file_sha: Dict[str, str] = {}
    for fname in files:
        file_sha[fname] = sha256_file(part / fname)
        print(f"[convert] {fname} sha256 {file_sha[fname][:16]}", flush=True)
    obj_q = sum(s["obj_q"] for s in all_stats.values())
    obj_w = sum(s["obj_w"] for s in all_stats.values())
    marker = dict(fmt.marker())
    marker.update({
        "rounding": "gptq",
        "objective": "per row d^T G_h d (+ 0.01 mean diag damping) over head h's 128 columns of the BF16 source's "
                     "key_proj Wk and value_proj Wv: " + ("G_h = Wk_h^T Wk_h + Wv_h^T Wv_h" if args.gram == "raw" else
                     "G_h = Wk_h^T Wk_h / |Wk|_F^2 + Wv_h^T Wv_h / |Wv|_F^2"),
        "gram": args.gram, "damp": DAMP, "actorder": True, "start_scale_alphas": list(fmt.alphas),
        "source": args.source_name or str(args.src), "rows": src.rows, "shards": n_sh, "tool_commit": tool_commit(),
        "verified": True, "files_sha256": file_sha,
    })
    report = {"marker": marker, "objective_rel_all_rows": obj_q / max(obj_w, 1e-30), "files_sha256": file_sha,
              "shards_converted_this_run": len(stats), "seconds_this_run": time.time() - t0,
              "per_shard": {str(i): s for i, s in sorted(all_stats.items())}}
    atomic_write_text(part / "ple_ngram_report.json", json.dumps(report, indent=1) + "\n")
    atomic_write_text(part / "ple_ngram.index.json", json.dumps(art_index, indent=1, sort_keys=True) + "\n")
    atomic_write_text(part / "ple_ngram_quant.json", json.dumps(marker, indent=1) + "\n")
    commit_pack_dir(part, out)
    print(f"CONVERT DONE objective rel {report['objective_rel_all_rows']:.4e}")
    return 0


def verify_artifact(out: Path, src: Source, fmt: Fmt, sample: int = 2048,
                    art_index: Optional[Dict[str, str]] = None) -> None:
    """Every shard tensor present as U8 [rows, row_bytes]; a sample of rows per shard decodes close to the source row."""
    idx = art_index if art_index is not None else json.loads((out / "ple_ngram.index.json").read_text())
    rng = np.random.default_rng(7)
    worst = 0.0
    for i, name in enumerate(src.names):
        hdr, base = read_safetensors_header(out / idx[name])
        t = hdr[name]
        if t["dtype"] != "U8" or t["shape"] != [int(src.shard_rows[i]), fmt.row_bytes]:
            raise SystemExit(f"STOP artifact {name}: {t['dtype']} {t['shape']}")
        mm = np.memmap(out / idx[name], dtype=np.uint8, mode="r", offset=base + t["data_offsets"][0],
                       shape=(int(src.shard_rows[i]), fmt.row_bytes))
        r = np.sort(rng.choice(int(src.shard_rows[i]), size=min(sample, int(src.shard_rows[i])), replace=False))
        v = bf16_bits_to_f32(fmt.decode_bf16(np.asarray(mm[r])))
        w = bf16_bits_to_f32(np.asarray(src.shard(i)[r]))
        rel = float(np.sum((v - w).astype(np.float64) ** 2) / max(np.sum(w.astype(np.float64) ** 2), 1e-30))
        worst = max(worst, rel)
    print(f"[verify] {len(src.names)} shard tensors U8 [rows, {fmt.row_bytes}]; worst sampled plain rel sq error {worst:.4e}")
    if not worst < 0.05:
        raise SystemExit("STOP sampled decode error above 0.05")


def _read_json_dict(path: Path) -> Dict:
    try:
        obj = json.loads(path.read_text())
    except (OSError, ValueError) as exc:
        raise SystemExit(f"STOP {path}: unreadable or invalid JSON ({exc})") from None
    if not isinstance(obj, dict):
        raise SystemExit(f"STOP {path}: expected a JSON object")
    return obj


def _require_row_bytes(obj: Dict, path: Path) -> int:
    rb = obj.get("row_bytes")
    if not isinstance(rb, int) or isinstance(rb, bool) or rb <= 0:
        raise SystemExit(f"STOP {path}: missing or invalid integer row_bytes ({rb!r})")
    return rb


def verify_ple_artifact(art: Path) -> Tuple[Dict, Dict[str, str], Dict]:
    """Single verification owner for a converted PLE artifact directory (called by table, assemble, expand, verify).

    Checks that ple_ngram_quant.json has `verified: true` and `files_sha256`, that index/report/marker agree on the
    file set, that every shard file's live SHA-256 matches `files_sha256`, and that every tensor passes strict
    `read_safetensors_header` as `U8 [rows, row_bytes]`.
    """
    for req in ("ple_ngram_quant.json", "ple_ngram.index.json", "ple_ngram_report.json"):
        if not (art / req).is_file():
            raise SystemExit(f"STOP {art}: missing {req} (incomplete or unverified PLE artifact)")
    marker = _read_json_dict(art / "ple_ngram_quant.json")
    art_idx = _read_json_dict(art / "ple_ngram.index.json")
    report = _read_json_dict(art / "ple_ngram_report.json")
    if marker.get("verified") is not True:
        raise SystemExit(f"STOP {art}: ple_ngram_quant.json is not marked verified=true")
    files_sha = marker.get("files_sha256")
    if not isinstance(files_sha, dict) or not files_sha:
        raise SystemExit(f"STOP {art}: ple_ngram_quant.json missing files_sha256")
    files = sorted(set(art_idx.values()))
    if sorted(files_sha) != files or sorted(report.get("files_sha256") or {}) != files:
        raise SystemExit(f"STOP {art}: artifact marker, report, and index name different files")
    if report.get("files_sha256") != files_sha:
        raise SystemExit(f"STOP {art}: artifact marker and report files_sha256 disagree")
    row_bytes = _require_row_bytes(marker, art / "ple_ngram_quant.json")
    hdrs: Dict[str, Dict] = {}
    for fname in files:
        p = art / fname
        if not p.is_file():
            raise SystemExit(f"STOP {art}: missing shard file {fname}")
        got = sha256_file(p)
        if got != files_sha[fname]:
            raise SystemExit(f"STOP {art}/{fname}: sha256 {got} != recorded {files_sha[fname]}")
        hdrs[fname] = read_safetensors_header(p)[0]
    for tname, fname in art_idx.items():
        t = hdrs[fname].get(tname)
        if t is None or t["dtype"] != "U8" or len(t["shape"]) != 2 or int(t["shape"][1]) != row_bytes:
            raise SystemExit(f"STOP {art}: tensor {tname} in {fname} does not match U8 [rows, {row_bytes}]")
    return marker, art_idx, report


def verify_ple_table(table_dir: Path, expect_sha256: Optional[str] = None) -> Tuple[Dict, Dict[str, str], str]:
    """Single verification owner for a standalone publishable PLE table directory (called by assemble, verify)."""
    manifest_path = table_dir / TABLE_MANIFEST
    index_path = table_dir / "model.safetensors.index.json"
    if not manifest_path.is_file():
        raise SystemExit(f"STOP {table_dir}: missing {TABLE_MANIFEST}")
    if not index_path.is_file():
        raise SystemExit(f"STOP {table_dir}: missing model.safetensors.index.json")
    try:
        raw = manifest_path.read_bytes()
    except OSError as exc:
        raise SystemExit(f"STOP {manifest_path}: unreadable ({exc})") from None
    got_manifest = hashlib.sha256(raw).hexdigest()
    if expect_sha256 is not None and got_manifest != expect_sha256.strip().lower():
        raise SystemExit(
            f"STOP {manifest_path} sha256 {got_manifest}, --expect-sha256 {expect_sha256}: refused "
            "(not the expected table); nothing written"
        )
    try:
        manifest = json.loads(raw)
    except ValueError as exc:
        raise SystemExit(f"STOP {manifest_path}: invalid JSON ({exc})") from None
    if not isinstance(manifest, dict):
        raise SystemExit(f"STOP {manifest_path}: expected a JSON object")
    files_sha = manifest.get("files_sha256")
    if not isinstance(files_sha, dict) or not files_sha:
        raise SystemExit(f"STOP {table_dir}: {TABLE_MANIFEST} missing files_sha256")
    fmt_obj = manifest.get("format")
    if not isinstance(fmt_obj, dict):
        raise SystemExit(f"STOP {manifest_path}: missing or invalid 'format' object")
    row_bytes = _require_row_bytes(fmt_obj, manifest_path)
    idx_obj = _read_json_dict(index_path)
    wm = idx_obj.get("weight_map")
    if not isinstance(wm, dict) or not wm:
        raise SystemExit(f"STOP {index_path}: missing or empty weight_map")
    files = sorted(set(wm.values()))
    if sorted(files_sha) != files:
        raise SystemExit(f"STOP {table_dir}: {TABLE_MANIFEST} and index name different files")
    hdrs: Dict[str, Dict] = {}
    for fname in files:
        p = table_dir / fname
        if not p.is_file():
            raise SystemExit(f"STOP {table_dir}: missing shard file {fname}")
        got = sha256_file(p)
        if got != files_sha[fname]:
            raise SystemExit(f"STOP {table_dir}/{fname}: sha256 {got} != manifest {files_sha[fname]}")
        hdrs[fname] = read_safetensors_header(p)[0]
    for tname, fname in wm.items():
        t = hdrs[fname].get(tname)
        if t is None or t["dtype"] != "U8" or len(t["shape"]) != 2 or int(t["shape"][1]) != row_bytes:
            raise SystemExit(f"STOP {table_dir}: tensor {tname} in {fname} does not match U8 [rows, {row_bytes}]")
    return manifest, wm, got_manifest


def cmd_verify(args) -> int:
    if (args.artifact is None) == (args.table is None):
        raise SystemExit("STOP verify takes exactly one of --table or --artifact")
    if args.table is not None:
        manifest, wm, sha = verify_ple_table(args.table, expect_sha256=args.expect_sha256)
        print(f"VERIFY PASS table {args.table}: {len(manifest['files_sha256'])} files, {len(wm)} shards, "
              f"{TABLE_MANIFEST} sha256 {sha}")
    else:
        if args.expect_sha256 is not None:
            raise SystemExit(f"STOP --expect-sha256 applies to --table ({TABLE_MANIFEST}), not --artifact")
        marker, art_idx, _report = verify_ple_artifact(args.artifact)
        print(f"VERIFY PASS artifact {args.artifact}: {len(marker['files_sha256'])} files, {len(art_idx)} shards, "
              f"{marker['format']}")
    return 0


# ---------------------------------------------------------------------------------------------------------------
# assemble


def cmd_table(args) -> int:
    art, dst = args.artifact, args.dst
    check_pack_dir(dst, src=art)
    marker, art_idx, _report = verify_ple_artifact(art)
    files = sorted(set(art_idx.values()))
    part = begin_pack_dir(dst, src=art)
    total = 0
    for fname in files:
        os.link(art / fname, part / fname)
        hdr, _base = read_safetensors_header(part / fname)
        total += sum(t["data_offsets"][1] - t["data_offsets"][0] for k, t in hdr.items() if k != "__metadata__")
    os.link(art / "ple_ngram_report.json", part / "ple_ngram_report.json")
    atomic_write_text(
        part / "model.safetensors.index.json",
        json.dumps({"metadata": {"total_size": total}, "weight_map": dict(sorted(art_idx.items()))}, indent=2) + "\n",
    )
    manifest = {"repo": args.repo, "format": marker, "rows": marker["rows"], "shards": marker["shards"],
                "files_sha256": marker["files_sha256"], "total_size": total}
    raw = json.dumps(manifest, indent=1).encode()
    atomic_write_text(part / TABLE_MANIFEST, raw.decode("utf-8"))
    commit_pack_dir(part, dst)
    print(f"TABLE {dst}: {len(files)} files, {total / 1e9:.2f} GB, {marker['format']}; {TABLE_MANIFEST} sha256 "
          f"{hashlib.sha256(raw).hexdigest()}")
    return 0


def cmd_assemble(args) -> int:
    pack, dst = args.pack, args.dst
    check_pack_dir(dst, src=pack)
    if (args.artifact is None) == (args.table is None):
        raise SystemExit("STOP assemble takes one of --artifact (the table in the pack) and --table (the table beside it)")
    expect = args.expect_sha256
    if expect is not None and args.table is None:
        raise SystemExit(f"STOP --expect-sha256 checks the {TABLE_MANIFEST} of --table; --artifact has no manifest")
    if args.table is not None:
        check_pack_dir(dst, src=args.table)
        manifest, art_idx, got = verify_ple_table(args.table, expect_sha256=expect)
        marker = manifest["format"]
        ext = {"repo": manifest["repo"], "dir": args.table.name, "sha256": got}
        art = None
    else:
        art = args.artifact
        check_pack_dir(dst, src=art)
        marker, art_idx, _report = verify_ple_artifact(art)
        ext = None
    src_index = json.loads((pack / "model.safetensors.index.json").read_text())
    wm = src_index["weight_map"]
    ng = {k for k in wm if SHARD_MARK in k}
    beside = not ng and "ple_ngram_table" in json.loads((pack / "config.json").read_text())
    if ng != set(art_idx) and not (beside and args.table is not None):  # a pack whose table lies beside it takes another one
        raise SystemExit("STOP the pack's n-gram tensor names differ from the artifact's")
    ng_files = {wm[k] for k in ng}
    other_files = {wm[k] for k in wm if k not in ng}
    part = begin_pack_dir(dst, src=pack)
    rewritten = []
    for entry in sorted(set(wm.values())):
        p = pack / entry
        if entry in ng_files and entry not in other_files:
            continue
        if entry in ng_files:
            hdr, base = read_safetensors_header(p)
            keep = sorted((k for k in hdr if k != "__metadata__" and k not in ng), key=lambda k: hdr[k]["data_offsets"][0])
            entries = []
            with p.open("rb") as f:
                for k in keep:
                    o0, o1 = hdr[k]["data_offsets"]
                    f.seek(base + o0)
                    entries.append((k, hdr[k]["dtype"], hdr[k]["shape"], f.read(o1 - o0)))
            write_safetensors(part / entry, entries)
            rewritten.append(entry)
        else:
            os.link(p, part / entry)
    new_wm = {k: v for k, v in wm.items() if k not in ng}
    if art is not None:
        for fname in sorted(set(art_idx.values())):
            os.link(art / fname, part / fname)
        new_wm.update(art_idx)
    total = 0
    hdrs: Dict[str, Tuple[Dict, int]] = {}
    for k, fname in new_wm.items():
        if fname not in hdrs:
            hdrs[fname] = read_safetensors_header(part / fname)
        t = hdrs[fname][0].get(k)
        if t is None:
            raise SystemExit(f"STOP {k} missing from {fname}")
        if k in ng and (t["dtype"] != "U8" or t["shape"][1] != int(marker["row_bytes"])):
            raise SystemExit(f"STOP {k} is {t['dtype']} {t['shape']}")
        if k not in ng:
            s_hdr = read_safetensors_header(pack / wm[k])[0][k] if wm[k] in rewritten or wm[k] != fname else t
            if s_hdr["dtype"] != t["dtype"] or s_hdr["shape"] != t["shape"]:
                raise SystemExit(f"STOP {k} changed")
        total += t["data_offsets"][1] - t["data_offsets"][0]
    for entry in rewritten:  # every kept tensor byte-identical to the pack's
        a_hdr, a_base = read_safetensors_header(pack / entry)
        b_hdr, b_base = read_safetensors_header(part / entry)
        with (pack / entry).open("rb") as fa, (part / entry).open("rb") as fb:
            for k, t in b_hdr.items():
                if k == "__metadata__":
                    continue
                ta = a_hdr[k]
                fa.seek(a_base + ta["data_offsets"][0])
                fb.seek(b_base + t["data_offsets"][0])
                n = t["data_offsets"][1] - t["data_offsets"][0]
                if hashlib.sha256(fa.read(n)).digest() != hashlib.sha256(fb.read(n)).digest():
                    raise SystemExit(f"STOP {k} bytes differ in {entry}")
    cfg = json.loads((pack / "config.json").read_text())
    publish_pack(pack, part, dst, new_wm, cfg, {"ple_ngram": {"record": marker, "table": ext}}, table=args.table)
    where = (f"table beside it: {ext['dir']} ({ext['repo']}, {TABLE_MANIFEST} sha256 {ext['sha256'][:16]})" if ext
             else f"table files {sorted(set(art_idx.values()))[0]}..")
    print(f"ASSEMBLED {dst}: {len(new_wm)} tensors, {total / 1e9:.2f} GB, rewritten {rewritten}, {where}")
    return 0


def cmd_expand(args) -> int:
    mx = _mx
    if mx is None or not is_gpu_available():
        raise SystemExit(
            "expand requires an Apple Silicon Metal GPU with MLX installed "
            "(pip install -r tools/quantize/requirements.txt)."
        )

    art, pack, dst = args.artifact, args.pack, args.dst
    check_pack_dir(dst, src=pack)
    check_pack_dir(dst, src=art)
    marker, art_idx, _report = verify_ple_artifact(art)
    fmt = next((f for f in map(fmt_of, FORMAT_KEYS) if f.lut_name == marker["lut"] and f.name == marker["format"]), None)
    if fmt is None or fmt.lut_sha256 != marker["lut_sha256"]:
        raise SystemExit(f"STOP the artifact's row format {marker['format']} / {marker['lut']} is not known here")
    wm = json.loads((pack / "model.safetensors.index.json").read_text())
    cfg = json.loads((pack / "config.json").read_text())
    if any(SHARD_MARK in k for k in wm["weight_map"]) or "ple_ngram_table" not in cfg:
        raise SystemExit("STOP --pack must be a pack whose table lies beside it")
    part = begin_pack_dir(dst, src=pack)
    for fname in sorted(set(wm["weight_map"].values())):
        os.link(pack / fname, part / fname)
    lut = mx.array(fmt.lut.astype(np.float32).reshape(-1))
    for fname in sorted(set(art_idx.values())):
        hdr, base = read_safetensors_header(art / fname)
        names = sorted((k for k in hdr if k != "__metadata__"), key=lambda k: hdr[k]["data_offsets"][0])
        out_name, off, new = "bf16-" + fname, 0, {}
        for k in names:
            n = hdr[k]["shape"][0] * ROW * 2
            new[k] = {"dtype": "BF16", "shape": [hdr[k]["shape"][0], ROW], "data_offsets": [off, off + n]}
            off += n
        hb = json.dumps(new, separators=(",", ":")).encode()
        hb += b" " * ((8 - len(hb) % 8) % 8)
        with (part / out_name).open("xb") as f:
            f.write(struct.pack("<Q", len(hb)) + hb)
            for k in names:
                rows = hdr[k]["shape"][0]
                pk = np.frombuffer(read_range(art / fname, base + hdr[k]["data_offsets"][0], rows * fmt.row_bytes),
                                   dtype=np.uint8).reshape(rows, fmt.row_bytes)
                a = mx.array(pk)
                c = a[:, :64]
                idx = mx.stack([c & 15, c >> 4], axis=2).reshape(rows, ROW).astype(mx.uint32)
                g = mx.arange(4, dtype=mx.uint32)
                sel = (a[:, 64:72] if fmt.sel_bytes == 8 else
                       mx.stack([a[:, 64:68] & 15, a[:, 64:68] >> 4], axis=2).reshape(rows, 8)).astype(mx.uint32)
                o = 64 + fmt.sel_bytes
                s_ = mx.sum(a[:, o:o + 4].astype(mx.uint32) << (g * 8), axis=1).view(mx.float32)
                v = mx.take(lut, mx.repeat(sel, GROUP, axis=1) * 16 + idx) * s_[:, None]
                b = np.array(v.astype(mx.bfloat16).view(mx.uint16))
                chk = np.linspace(0, rows - 1, 2048).astype(np.int64)
                if not np.array_equal(b[chk], fmt.decode_bf16(pk[chk])):
                    raise SystemExit(f"STOP {k}: the GPU's decode differs from the format's own")
                f.write(b.tobytes())
                wm["weight_map"][k] = out_name
        mx.clear_cache()
        print(f"[expand] {out_name} {off / 1e9:.2f} GB", flush=True)
    publish_pack(pack, part, dst, wm["weight_map"], cfg, {"ple_ngram": {"record": None, "origin": marker}})
    print(f"EXPANDED {dst}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    """The command line: the one owner of the subcommands' defaults (tests/standard_recipe_test.py parses through it).
    convert's defaults are the published table's settings: --gram balanced, --format hint4xl."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("selftest", help="Verify round-trip decode and GPTQ vs RTN objective on all row formats (GPU/MLX)")
    p = sub.add_parser("proxy", help="Evaluate held-out PLE output error across candidate row formats (GPU/MLX)")
    p.add_argument("--src", type=Path, required=True, help="16-bit BF16 Qwen4 source checkpoint directory")
    p.add_argument("--calib", type=Path, required=True, help="2D int32/int64 .npy calibration token-ID file")
    p.add_argument("--seqs", default="2016:2048", help="Held-out sequence slice start:end (default: 2016:2048)")
    p.add_argument("--out", type=Path, required=True, help="Output directory for proxy.json")
    p.add_argument("--gram", choices=GRAMS, default="balanced", help="Projection Gram weighting (default: balanced)")
    p.add_argument("--formats", default="hint4l,hint4xl", help="Comma-separated formats to evaluate (default: hint4l,hint4xl)")
    p = sub.add_parser("convert", help="Quantize the full PLE n-gram table into an 8-file artifact (GPU/MLX)")
    p.add_argument("--src", type=Path, required=True, help="16-bit BF16 Qwen4 source checkpoint directory")
    p.add_argument("--source-name", help="Public checkpoint name recorded in the marker (default: --src path)")
    p.add_argument("--out", type=Path, required=True, help="Output artifact directory (supports resumable shards)")
    p.add_argument("--gram", choices=GRAMS, default="balanced",
                   help="Projection Gram weighting (default: balanced)")
    p.add_argument("--format", choices=FORMAT_KEYS, default="hint4xl",
                   help="Row format: hint4l (72 B/row), hint4xl (76 B/row, default), or hint4v2 (76 B/row, table-free)")
    p = sub.add_parser("assemble", help="Attach a quantized PLE table directory or artifact to a pack (CPU)")
    p.add_argument("--pack", type=Path, required=True, help="Input quantized pack directory")
    p.add_argument("--artifact", type=Path, help="Converted artifact directory (embeds table files inside --dst)")
    p.add_argument("--table", type=Path, help="Standalone table directory from `table` (placed beside --dst)")
    p.add_argument("--expect-sha256", default=None,
                   help=f"With --table: required sha256 of {TABLE_MANIFEST}; mismatches are refused before writing")
    p.add_argument("--dst", type=Path, required=True, help="Destination pack directory (must not exist)")
    p = sub.add_parser("expand", help="Decode a quantized PLE n-gram artifact back to BF16 inside a pack (GPU/MLX)")
    p.add_argument("--artifact", type=Path, required=True, help="Converted PLE n-gram artifact directory")
    p.add_argument("--pack", type=Path, required=True, help="Pack directory whose table lies beside it")
    p.add_argument("--dst", type=Path, required=True, help="Destination pack directory with BF16 PLE shards (must not exist)")
    p = sub.add_parser("table", help="Package a converted artifact into a publishable table directory + manifest (CPU)")
    p.add_argument("--artifact", type=Path, required=True, help="Converted PLE n-gram artifact directory")
    p.add_argument("--dst", type=Path, required=True, help="Destination standalone table directory (must not exist)")
    p.add_argument("--repo", required=True, help="HuggingFace repo ID recorded in ple_ngram_table.json")
    p = sub.add_parser("verify", help="Verify a standalone PLE table or converted artifact SHA-256s and headers (CPU)")
    p.add_argument("--table", type=Path, help="Standalone PLE table directory (checks ple_ngram_table.json + shard hashes)")
    p.add_argument("--artifact", type=Path, help="Converted PLE artifact directory (checks verified marker + shard hashes)")
    p.add_argument("--expect-sha256", default=None, help=f"With --table: required sha256 of {TABLE_MANIFEST}")
    return ap


def main(argv: Optional[List[str]] = None) -> int:
    a = build_parser().parse_args(argv)
    return {"selftest": cmd_selftest, "proxy": cmd_proxy, "convert": cmd_convert, "assemble": cmd_assemble,
            "expand": cmd_expand, "table": cmd_table, "verify": cmd_verify}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
