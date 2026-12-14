#!/usr/bin/env python3
"""End-to-End KLD Outer-Scale (`s_g`) Fine-Tuning for Qwen4-35B-A3B HINT4L-G16 in Python MLX.

Starts from V1 HINT4L-GPTQ (`~/models/Qwen4-35B-A3B-HINT4L-GPTQ`), freezes all trunk weights,
expert `q_i8` nibbles, and micro-scales, and optimizes only the 80 MoE outer scale tensors
`layers.{0..39}.mlp.experts.{gate_up,down}_proj.scales` against full-vocab top-64 BF16 teacher KL
divergence using `wiki.train.raw` for training and `wiki.valid.raw` for validation/early-stopping.
"""
from __future__ import annotations

import argparse
import json
import math
import mmap
import os
import shutil
import struct
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import mlx.core as mx
import mlx.optimizers as optim
import numpy as np

from formats.block_lut import HINT4_LUT_G16
from formats.common import H256_MAT, splitmix64_signs


_MASK64 = (1 << 64) - 1
_SIGN63 = 1 << 63
_FULL64 = 1 << 64


def _i64(x: int) -> int:
    x &= _MASK64
    return x - _FULL64 if x >= _SIGN63 else x


# ---------------------------------------------------------------------------
# Safetensors low-level reader & writer (no external dependencies required)
# ---------------------------------------------------------------------------

def read_safetensors_header(path: Path) -> Tuple[dict, int]:
    with path.open("rb") as f:
        hlen = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hlen).decode("utf-8"))
        return hdr, 8 + hlen


class SafetensorsIndex:
    def __init__(self, model_dir: Path):
        self.model_dir = model_dir
        idx_path = model_dir / "model.safetensors.index.json"
        self.weight_map: Dict[str, str] = json.loads(idx_path.read_text())["weight_map"]
        self._headers: Dict[str, Tuple[dict, int]] = {}
        self._mmaps: Dict[str, Tuple[object, mmap.mmap]] = {}

    def _get_shard(self, shard_name: str) -> Tuple[dict, int, mmap.mmap]:
        if shard_name not in self._headers:
            p = self.model_dir / shard_name
            hdr, doff = read_safetensors_header(p)
            f = p.open("rb")
            mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
            self._headers[shard_name] = (hdr, doff)
            self._mmaps[shard_name] = (f, mm)
        hdr, doff = self._headers[shard_name]
        return hdr, doff, self._mmaps[shard_name][1]

    def has(self, name: str) -> bool:
        return name in self.weight_map

    def read_numpy(self, name: str) -> np.ndarray:
        shard_name = self.weight_map[name]
        hdr, doff, mm = self._get_shard(shard_name)
        info = hdr[name]
        o0, o1 = info["data_offsets"]
        dt = info["dtype"]
        shape = tuple(info["shape"])
        buf = memoryview(mm)[doff + o0 : doff + o1]
        try:
            if dt == "BF16":
                return np.frombuffer(buf, dtype=np.uint16).reshape(shape).copy()
            dtype_map = {
                "F32": np.float32,
                "I8": np.int8,
                "U8": np.uint8,
                "I32": np.int32,
                "U32": np.uint32,
                "I64": np.int64,
                "U64": np.uint64,
                "F16": np.float16,
            }
            return np.frombuffer(buf, dtype=dtype_map[dt]).reshape(shape).copy()
        finally:
            buf.release()

    def read_mx(self, name: str) -> mx.array:
        arr = self.read_numpy(name)
        if self.get_dtype(name) == "BF16":
            return mx.array(arr).view(mx.bfloat16)
        return mx.array(arr)

    def get_dtype(self, name: str) -> str:
        shard_name = self.weight_map[name]
        hdr, _, _ = self._get_shard(shard_name)
        return hdr[name]["dtype"]

    def close(self) -> None:
        import gc
        gc.collect()
        for f, mm in self._mmaps.values():
            mm.close()
            f.close()
        self._mmaps.clear()
        self._headers.clear()


# ---------------------------------------------------------------------------
# PLE n-gram hashing & offline table gather (mirrors ple_table.zig exact)
# ---------------------------------------------------------------------------

def ple_row_ids_sequence(
    multipliers: List[int],
    offsets: List[int],
    vocab: List[int],
    eos: int,
    ids: List[int],
    ngram_size: int = 3,
    heads_per_ngram: int = 8,
) -> np.ndarray:
    """Bit-exact replica of NgramHash.rowIds in ple_table.zig."""
    ctx = ngram_size - 1
    n_heads = ctx * heads_per_ngram
    prev = [eos] * ctx
    out = np.empty((len(ids), n_heads), dtype=np.int64)
    last_eos = -1
    total = ctx + len(ids)
    for t in range(total):
        tok = prev[t] if t < ctx else ids[t - ctx]
        if t >= ctx:
            seg_pos = t - (last_eos + 1)
            mixed = _i64(tok * multipliers[0])
            pos = 1
            for n in range(2, ngram_size + 1):
                while pos < n:
                    if seg_pos >= pos and t >= pos:
                        idx_p = t - pos
                        shifted = prev[idx_p] if idx_p < ctx else ids[idx_p - ctx]
                    else:
                        shifted = eos
                    mixed = _i64(mixed ^ _i64(shifted * multipliers[pos]))
                    pos += 1
                h0 = (n - 2) * heads_per_ngram
                for hh in range(h0, h0 + heads_per_ngram):
                    # Zig @mod(mixed, vocab[hh]) for positive vocab returns [0, vocab[hh])
                    out[t - ctx, hh] = (mixed % vocab[hh]) + offsets[hh]
        if tok == eos:
            last_eos = t
    return out


def precompute_ple_embeddings(
    model_dir: Path,
    tc: dict,
    ple_idx: int,
    token_batches: List[np.ndarray],
) -> List[np.ndarray]:
    """Gather uint16 (raw BF16) PLE embeddings [N, S, 1024] for each split, then close the 38 GB mmap table."""
    st = SafetensorsIndex(model_dir)
    base = f"model.language_model.layers.{ple_idx}.ple.ple_embedding"
    multipliers = [int(x) for x in st.read_numpy(f"{base}.layer_multipliers").tolist()]
    offsets = [int(x) for x in st.read_numpy(f"{base}.ngram_heads_offsets").tolist()]
    vocab = [int(x) for x in st.read_numpy(f"{base}.ngram_heads_vocab_sizes").tolist()]
    num_shards = int(tc["split_ngram_parts"])
    ngram_size = int(tc["ngram_size"])
    heads_per_ngram = int(tc["heads_per_ngram"])
    eos_v = tc["eos_token_id"]
    eos = int(eos_v[0] if isinstance(eos_v, list) else eos_v)

    # Locate each shard slice's row span in memory-mapped files
    slices = []
    first_row = 0
    dim = 0
    for si in range(num_shards):
        tname = f"{base}.ngram_embedding.shard_{si}.weight"
        sname = st.weight_map[tname]
        hdr, doff, mm = st._get_shard(sname)
        info = hdr[tname]
        r_u, d_u = int(info["shape"][0]), int(info["shape"][1])
        o0, _ = info["data_offsets"]
        if si == 0:
            dim = d_u
        slices.append((first_row, first_row + r_u, np.frombuffer(mm, dtype=np.uint16, offset=doff + o0, count=r_u * d_u).reshape(r_u, d_u)))
        first_row += r_u

    n_heads = len(vocab)
    emb_dim = n_heads * dim
    starts = np.array([s[0] for s in slices], dtype=np.int64)

    results: List[np.ndarray] = []
    for split_toks in token_batches:
        n_c, seq_len = split_toks.shape
        out_u16 = np.empty((n_c, seq_len, emb_dim), dtype=np.uint16)
        for ci in range(n_c):
            rows = ple_row_ids_sequence(
                multipliers,
                offsets,
                vocab,
                eos,
                split_toks[ci].tolist(),
                ngram_size=ngram_size,
                heads_per_ngram=heads_per_ngram,
            ).reshape(-1)
            sidx = np.searchsorted(starts, rows, side="right") - 1
            gathered = np.empty((rows.shape[0], dim), dtype=np.uint16)
            for si in np.unique(sidx):
                mask = sidx == si
                r0, _, arr = slices[int(si)]
                gathered[mask] = arr[rows[mask] - r0]
                del arr
            out_u16[ci] = gathered.reshape(seq_len, emb_dim)
        results.append(out_u16)

    del slices
    st.close()
    return results


# ---------------------------------------------------------------------------
# Fast Hadamard & HINT8 / HINT4L Unpack in MLX
# ---------------------------------------------------------------------------

_H256_MX = mx.array(H256_MAT.astype(np.float32))
_SIGNS_MX: Dict[int, mx.array] = {}
_LUT_G16_I8 = HINT4_LUT_G16  # [16, 16] int8


def get_signs_mx(k: int) -> mx.array:
    if k not in _SIGNS_MX:
        _SIGNS_MX[k] = mx.array(splitmix64_signs(k).astype(np.float32))
    return _SIGNS_MX[k]


def rotate_h256_mlx(x: mx.array) -> mx.array:
    """Apply block-diagonal H256 * splitmix64 signs along last axis of `x [..., K]`."""
    orig_dt = x.dtype
    k = x.shape[-1]
    lead = x.shape[:-1]
    signs = get_signs_mx(k).astype(mx.float32)
    h256 = _H256_MX.astype(mx.float32)
    xf = x.astype(mx.float32) * signs
    nb = k // 256
    xb = xf.reshape(*lead, nb, 256)
    yr = mx.matmul(xb, h256.T)
    return yr.reshape(*lead, k).astype(orig_dt)


def dequantize_hint8_linear_to_bf16_t(q_i8: mx.array, s_f32: mx.array) -> mx.array:
    """Reconstruct [K, N] BF16 linear weight from HINT8 (rotated int8 + f32 scales)."""
    n, k = q_i8.shape
    qf = q_i8.astype(mx.float32)
    if k == 256:
        # rowwise scale [N]
        w_rot = qf * s_f32[:, None]
    else:
        # blockwise scale [K // 256, N]
        s_nk = s_f32.T[:, :, None]  # [N, K//256, 1]
        w_rot = (qf.reshape(n, k // 256, 256) * s_nk).reshape(n, k)
    # Inverse rotation: H256 is symmetric orthogonal, so multiply H256^T=H256 then signs_K
    w_unrot = (mx.matmul(w_rot.reshape(n, k // 256, 256), _H256_MX).reshape(n, k)) * get_signs_mx(k)
    return mx.contiguous(w_unrot.astype(mx.bfloat16).T)


_LUT_G16_FLAT_MX = mx.array(HINT4_LUT_G16.reshape(256), dtype=mx.int8)
_SHIFTS_U64_MX = mx.array(np.arange(16, dtype=np.uint64) * np.uint64(4))


def unpack_hint4l_codes_to_i8_mx(codes_u8: mx.array, mscales_u64: mx.array) -> mx.array:
    """Fast GPU MLX unpack of [E, N, K//2] u8 + [E, N, K//256] u64 -> [E, N, K] int8."""
    E, N, half_K = codes_u8.shape
    K = half_K * 2
    lo = (codes_u8 & mx.array(0x0F, dtype=mx.uint8)).astype(mx.uint16)
    hi = ((codes_u8 >> mx.array(4, dtype=mx.uint8)) & mx.array(0x0F, dtype=mx.uint8)).astype(mx.uint16)
    w_sub = mx.stack([lo, hi], axis=-1).reshape(E, N, K // 16, 16)
    m_nibs = ((mscales_u64[..., None] >> _SHIFTS_U64_MX) & mx.array(0x0F, dtype=mx.uint64)).astype(mx.uint16).reshape(E, N, K // 16, 1)
    idx = (m_nibs << mx.array(4, dtype=mx.uint16)) | w_sub
    return _LUT_G16_FLAT_MX[idx].reshape(E, N, K)


# ---------------------------------------------------------------------------
# Exact GDN Chunkwise WY Recurrence (C = 64) + Sequential Reference Check
# ---------------------------------------------------------------------------

def gdn_recurrence_sequential(
    q: mx.array,     # [B, S, Hv, Dk] bf16
    k: mx.array,     # [B, S, Hv, Dk] bf16
    v: mx.array,     # [B, S, Hv, Dv] bf16
    g: mx.array,     # [B, S, Hv] f32
    beta: mx.array,  # [B, S, Hv] f32
) -> mx.array:
    """Reference step-by-step GDN recurrence for parity & unit testing ([B, S, Hv, Dv] bf16)."""
    B, S, Hv, Dk = k.shape
    Dv = v.shape[-1]
    st = mx.zeros((B, Hv, Dv, Dk), dtype=mx.float32)
    ys = []
    qf = q.astype(mx.float32)
    kf = k.astype(mx.float32)
    vf = v.astype(mx.float32)
    for t in range(S):
        gt = g[:, t, :, None, None]
        bt = beta[:, t, :, None]
        kt = kf[:, t, :, :]  # [B, Hv, Dk]
        vt = vf[:, t, :, :]  # [B, Hv, Dv]
        qt = qf[:, t, :, :]  # [B, Hv, Dk]
        st = st * gt
        v_hat = mx.matmul(st, kt[..., None])[..., 0]
        delta = bt * (vt - v_hat)
        st = st + delta[..., None] * kt[..., None, :]
        yt = mx.matmul(st, qt[..., None])[..., 0]
        ys.append(yt)
    return mx.stack(ys, axis=1).astype(mx.bfloat16)


def _tril_masks(c: int) -> Tuple[mx.array, mx.array]:
    idx = mx.arange(c)
    strict = (idx[:, None] > idx[None, :])
    incl = (idx[:, None] >= idx[None, :])
    return strict, incl


_TRIL_STRICT_64, _TRIL_INCL_64 = _tril_masks(64)
_EYE_4 = mx.eye(4, dtype=mx.float32)


def _invert_unitri_64(A: mx.array) -> mx.array:
    """Invert (I + A) where A is strictly lower triangular [..., 64, 64] via 4->8->16->32->64 Schur recursion.

    Caps matrix powers at A^2 inside 4x4 diagonal blocks, eliminating float32 error accumulation.
    """
    lead = A.shape[:-2]
    A16 = mx.stack([A[..., i * 4 : (i + 1) * 4, i * 4 : (i + 1) * 4] for i in range(16)], axis=-3)
    inv_blk = mx.matmul(_EYE_4 - A16, _EYE_4 + mx.matmul(A16, A16))
    for sz in (4, 8, 16, 32):
        n_b = inv_blk.shape[-3] // 2
        z = mx.zeros((*lead, sz, sz), dtype=mx.float32)
        merged = []
        for j in range(n_b):
            D0 = inv_blk[..., 2 * j, :, :]
            D1 = inv_blk[..., 2 * j + 1, :, :]
            r0 = (2 * j + 1) * sz
            c0 = (2 * j) * sz
            L = A[..., r0 : r0 + sz, c0 : c0 + sz]
            S = -mx.matmul(mx.matmul(D1, L), D0)
            row0 = mx.concatenate([D0, z], axis=-1)
            row1 = mx.concatenate([S, D1], axis=-1)
            merged.append(mx.concatenate([row0, row1], axis=-2))
        inv_blk = mx.stack(merged, axis=-3) if len(merged) > 1 else merged[0]
    return inv_blk


# Opt-in (yaqa_sketch.py --gdn-compile): run the scan's per-chunk step through mx.compile. The step's ops and their
# order are the same; only kernel fusion of its elementwise ops changes (measured against the plain step there).
GDN_STEP_COMPILE = False


def _gdn_step(st, q_c, k_c, v_c, b_c, gam_c, inv_c, qkd_c, edv_c, cd_c):
    """One chunk of the scan below (the same expressions, in the same order)."""
    k_st = mx.matmul(k_c, st.swapaxes(-1, -2))
    rhs = b_c * (v_c - gam_c * k_st)
    delta_c = mx.matmul(inv_c, rhs)
    y_inter = gam_c * mx.matmul(q_c, st.swapaxes(-1, -2))
    y_intra = mx.matmul(qkd_c, delta_c)
    delta_dec = delta_c * edv_c
    st = cd_c * st + mx.matmul(delta_dec.swapaxes(-1, -2), k_c)
    return st, y_inter + y_intra


_gdn_step_compiled = mx.compile(_gdn_step)


# Opt-in (yaqa_sketch.py --gdn-vjp): the scan's backward from formats/gdn_bwd.py (a hand-written reverse scan, the
# same math in another order) instead of autodiff through the chunk loop. The forward is unchanged, bit for bit.
GDN_CUSTOM_VJP = False
# A planted control (yaqa_sketch.py --gdn-perturb-control): autodiff's backward with g's gradient scaled by
# (1 + GDN_PERTURB_G), to measure how far a tiny change in the scan's backward moves the sketch's factors.
GDN_PERTURB_G = 0.0
# Opt-in (yaqa_sketch.py --hc-compile): the hyper-connection read and write through mx.compile (the same ops in the
# same order, fused; yaqa_sketch.py's profile checks that the outputs and the input gradients stay bit-identical).
HC_COMPILE = False
_HC_FNS: dict = {}


def _hc_fns(hc: int, hidden: int, eps: float, inj: bool):
    key = (hc, hidden, eps, inj)
    if key not in _HC_FNS:
        def read(h, norm_w, down_t, up_t, ones_hidden, *inj_t):
            b, s, _ = h.shape
            x4 = h.reshape(b, s, hc, hidden)
            n4 = mx.fast.rms_norm(x4, ones_hidden, eps) * norm_w
            n_flat = n4.reshape(b, s, hc * hidden)
            down = mx.matmul(n_flat, down_t)
            act = down * mx.sigmoid(down)
            up = mx.matmul(act, up_t).reshape(b, s, hc, hidden)
            mix = mx.sigmoid(up)
            mixed = mx.mean(mix * n4, axis=2)
            if not inj:
                return (mixed,)
            raw = mx.matmul(n_flat, inj_t[0])
            return (mixed, (mx.sigmoid(raw) * mx.array(2.0, dtype=raw.dtype)).reshape(b, s, hc, 1))

        def write(h, out_blk, inj_):
            b, s, _ = h.shape
            return h + (out_blk[:, :, None, :] * inj_).reshape(b, s, hc * hidden)

        _HC_FNS[key] = (mx.compile(read), mx.compile(write))
    return _HC_FNS[key]


def gdn_recurrence_chunked_64(q: mx.array, k: mx.array, v: mx.array, g: mx.array, beta: mx.array) -> mx.array:
    """Exact differentiable chunkwise WY GDN recurrence (C=64): _gdn_chunked_64_plain, with the hand-written
    backward when GDN_CUSTOM_VJP is set."""
    if GDN_PERTURB_G:
        return _gdn_perturbed({"q": q, "k": k, "v": v, "g": g, "beta": beta})
    if GDN_CUSTOM_VJP:
        return _gdn_custom({"q": q, "k": k, "v": v, "g": g, "beta": beta})
    return _gdn_chunked_64_plain(q, k, v, g, beta)


@mx.custom_function
def _gdn_perturbed(d):
    return _gdn_chunked_64_plain(d["q"], d["k"], d["v"], d["g"], d["beta"])


@_gdn_perturbed.vjp
def _gdn_perturbed_vjp(primals, cotangent, output):
    d = primals
    _, (dq, dk, dv, dg, db) = mx.vjp(_gdn_chunked_64_plain, [d["q"], d["k"], d["v"], d["g"], d["beta"]], [cotangent])
    return {"q": dq, "k": dk, "v": dv, "g": dg * (1.0 + GDN_PERTURB_G), "beta": db}


@mx.custom_function
def _gdn_custom(d):
    return _gdn_chunked_64_plain(d["q"], d["k"], d["v"], d["g"], d["beta"])


@_gdn_custom.vjp
def _gdn_custom_vjp(primals, cotangent, output):
    from formats import gdn_bwd as GB

    d = primals
    dq, dk, dv, dg, db = GB.backward(GB.Ops(mx), d["q"], d["k"], d["v"], d["g"], d["beta"], cotangent, _invert_unitri_64)
    return {"q": dq, "k": dk, "v": dv, "g": dg, "beta": db}


def _gdn_chunked_64_plain(
    q: mx.array,     # [B, S, Hv, Dk] bf16
    k: mx.array,     # [B, S, Hv, Dk] bf16
    v: mx.array,     # [B, S, Hv, Dv] bf16
    g: mx.array,     # [B, S, Hv] f32
    beta: mx.array,  # [B, S, Hv] f32
) -> mx.array:
    """Exact differentiable chunkwise WY GDN recurrence (C=64). S must be divisible by 64."""
    B, S, Hv, Dk = k.shape
    Dv = v.shape[-1]
    C = 64
    assert S % C == 0, f"S={S} must be multiple of {C}"
    N_c = S // C

    # Transpose to [B, Hv, N_c, C, D] for clean batched matmuls in f32
    qf = q.astype(mx.float32).transpose(0, 2, 1, 3).reshape(B, Hv, N_c, C, Dk)
    kf = k.astype(mx.float32).transpose(0, 2, 1, 3).reshape(B, Hv, N_c, C, Dk)
    vf = v.astype(mx.float32).transpose(0, 2, 1, 3).reshape(B, Hv, N_c, C, Dv)
    gf = mx.clip(g.astype(mx.float32), 1e-35, 1.0).transpose(0, 2, 1).reshape(B, Hv, N_c, C)
    bf = beta.astype(mx.float32).transpose(0, 2, 1).reshape(B, Hv, N_c, C)

    log_g = mx.log(gf)
    cum_lg = mx.cumsum(log_g, axis=-1)  # [B, Hv, N_c, C]
    gamma = mx.exp(cum_lg)  # prod_{r=0}^i g_r
    # exp(cum_lg[i] - cum_lg[j]): mask BEFORE exp so upper triangle never overflows!
    diff_lg = cum_lg[..., :, None] - cum_lg[..., None, :]  # [B, Hv, N_c, C, C]
    decay_strict = mx.where(_TRIL_STRICT_64, mx.exp(mx.where(_TRIL_STRICT_64, diff_lg, -1e9)), 0.0)
    decay_incl = mx.where(_TRIL_INCL_64, mx.exp(mx.where(_TRIL_INCL_64, diff_lg, -1e9)), 0.0)

    kk = mx.matmul(kf, kf.swapaxes(-1, -2))  # [B, Hv, N_c, C, C]
    qk = mx.matmul(qf, kf.swapaxes(-1, -2))  # [B, Hv, N_c, C, C]

    A = bf[..., None] * decay_strict * kk  # [B, Hv, N_c, C, C], strictly lower triangular
    inv = _invert_unitri_64(A)  # [B, Hv, N_c, C, C]

    qk_dec = qk * decay_incl  # [B, Hv, N_c, C, C]
    end_decay_v = mx.exp(cum_lg[..., -1:] - cum_lg)[..., None]  # [B, Hv, N_c, C, 1]
    chunk_decay = mx.exp(cum_lg[..., -1])[..., None, None]  # [B, Hv, N_c, 1, 1]

    # Inter-chunk sequential scan across ONLY N_c = S // 64 (e.g. 8) steps!
    st = mx.zeros((B, Hv, Dv, Dk), dtype=mx.float32)
    y_chunks = []
    if GDN_STEP_COMPILE:
        for ci in range(N_c):
            st, y_c = _gdn_step_compiled(st, qf[:, :, ci], kf[:, :, ci], vf[:, :, ci], bf[:, :, ci, :, None],
                                         gamma[:, :, ci, :, None], inv[:, :, ci], qk_dec[:, :, ci],
                                         end_decay_v[:, :, ci], chunk_decay[:, :, ci])
            y_chunks.append(y_c)
        y_all = mx.stack(y_chunks, axis=2).reshape(B, Hv, S, Dv).transpose(0, 2, 1, 3)
        return y_all.astype(mx.bfloat16)
    for ci in range(N_c):
        q_c = qf[:, :, ci]          # [B, Hv, C, Dk]
        k_c = kf[:, :, ci]          # [B, Hv, C, Dk]
        v_c = vf[:, :, ci]          # [B, Hv, C, Dv]
        b_c = bf[:, :, ci, :, None] # [B, Hv, C, 1]
        gam_c = gamma[:, :, ci, :, None]  # [B, Hv, C, 1]

        k_st = mx.matmul(k_c, st.swapaxes(-1, -2))  # [B, Hv, C, Dv]
        rhs = b_c * (v_c - gam_c * k_st)            # [B, Hv, C, Dv]
        delta_c = mx.matmul(inv[:, :, ci], rhs)     # [B, Hv, C, Dv]

        y_inter = gam_c * mx.matmul(q_c, st.swapaxes(-1, -2))
        y_intra = mx.matmul(qk_dec[:, :, ci], delta_c)
        y_chunks.append(y_inter + y_intra)

        delta_dec = delta_c * end_decay_v[:, :, ci]
        st = chunk_decay[:, :, ci] * st + mx.matmul(delta_dec.swapaxes(-1, -2), k_c)

    y_all = mx.stack(y_chunks, axis=2).reshape(B, Hv, S, Dv).transpose(0, 2, 1, 3)
    return y_all.astype(mx.bfloat16)


# ---------------------------------------------------------------------------
# Model Definition in MLX
# ---------------------------------------------------------------------------

def load_linear_bf16_t(st: SafetensorsIndex, base: str, scale_mul: Optional[float] = None) -> mx.array:
    w = st.read_mx(f"{base}.weight")
    if w.dtype == mx.int8:
        sc = st.read_mx(f"{base}.scales").astype(mx.float32)
        if scale_mul is not None:
            sc = sc * np.float32(scale_mul)
        wt = dequantize_hint8_linear_to_bf16_t(w, sc)
        mx.eval(wt)
        return wt
    if w.dtype != mx.bfloat16:
        w = w.astype(mx.bfloat16)
    if scale_mul is not None:
        w = (w.astype(mx.float32) * np.float32(scale_mul)).astype(mx.bfloat16)
    wt = mx.contiguous(w.T)
    mx.eval(wt)
    return wt


def load_norm(st: SafetensorsIndex, name: str, delta: bool, reshape_2d: Optional[Tuple[int, int]] = None) -> mx.array:
    raw = st.read_mx(name)
    if delta:
        w = (raw.astype(mx.float32) + np.float32(1.0)).astype(mx.bfloat16)
    else:
        w = raw if raw.dtype == mx.bfloat16 else raw.astype(mx.bfloat16)
    if reshape_2d is not None:
        w = w.reshape(*reshape_2d)
    mx.eval(w)
    return w


def load_conv1d_w(st: SafetensorsIndex, name: str) -> mx.array:
    w = st.read_mx(name)
    if w.dtype != mx.bfloat16:
        w = w.astype(mx.bfloat16)
    if w.ndim == 3 and w.shape[1] == 1 and w.shape[2] > 1:
        w = mx.contiguous(w.transpose(0, 2, 1))
    mx.eval(w)
    return w


class Qwen4TrainableModel:
    # The linear-input taps (collect_h1.py): tap(site, x, consumers) is called with every quantized linear's input x
    # (site: a name for that input; consumers: the weights, without ".weight", that read it). None: no taps.
    tap = None
    # collect_h1.py runs forward only and evaluates layer by layer: the layers unwrapped (no mx.checkpoint).
    checkpoint_layers = True

    def _tap(self, site: str, x: mx.array, consumers: Tuple[str, ...]) -> None:
        if self.tap is not None:
            self.tap(site, x, consumers)

    def __init__(self, model_dir: Path, cfg: dict):
        self.model_dir = model_dir
        tc = cfg.get("text_config", cfg)
        self.tc = tc
        self.n_layers = int(tc["num_hidden_layers"])
        self.hidden = int(tc["hidden_size"])
        self.hc = int(tc["hc_count"])
        self.n_heads = int(tc["num_attention_heads"])
        self.n_kv = int(tc["num_key_value_heads"])
        self.head_dim = int(tc["head_dim"])
        self.rotary_dims = int(round(self.head_dim * float(tc.get("partial_rotary_factor", 0.25))))
        self.rope_theta = float(tc.get("rope_parameters", {}).get("rope_theta", tc.get("rope_theta", 1e7)))
        self.eps = float(tc.get("rms_norm_eps", 1e-6))
        self.attn_scale = 1.0 / math.sqrt(float(tc.get("query_pre_attn_scalar", self.head_dim)))
        self.hk = int(tc["linear_num_key_heads"])
        self.hv = int(tc["linear_num_value_heads"])
        self.dk = int(tc["linear_key_head_dim"])
        self.dv = int(tc["linear_value_head_dim"])
        self.gdn_k = int(tc["linear_conv_kernel_dim"])
        self.ple_idx = int(tc.get("ple_layer_ids", [2])[0]) - 1
        self.ple_dil = int(tc["ngram_size"])
        self.ple_pad = (int(tc.get("ple_conv_kernel_size", 4)) - 1) * self.ple_dil
        self.topk = int(tc["num_experts_per_tok"])
        self.inter = int(tc["moe_intermediate_size"])
        self.layer_types = list(tc["layer_types"])
        delta = cfg.get("qwen4_norm_convention", "delta") == "delta"
        inv_hc = 1.0 / float(self.hc)

        st = SafetensorsIndex(model_dir)
        pfx = "model.language_model"
        self.embed_w = st.read_mx(f"{pfx}.embed_tokens.weight").astype(mx.bfloat16)
        mx.eval(self.embed_w)
        lm_base = "lm_head" if st.has("lm_head.weight") else f"{pfx}.lm_head"
        self.lm_head_t = load_linear_bf16_t(st, lm_base)

        def load_hc(base: str, with_inj: bool) -> dict:
            d = {
                "name": base,
                "norm_w": load_norm(st, f"{base}.hc_norm.weight", delta, (self.hc, self.hidden)),
                "down_t": load_linear_bf16_t(st, f"{base}.input_mix_weight_down", inv_hc),
                "up_t": load_linear_bf16_t(st, f"{base}.input_mix_weight_up"),
            }
            if with_inj:
                d["inj_t"] = load_linear_bf16_t(st, f"{base}.block_inject_weight", inv_hc)
            return d

        self.mixer = load_hc(f"{pfx}.hyper_connection_mixer", False)
        self.ones_hidden = mx.ones((self.hidden,), dtype=mx.bfloat16)
        self.ones_dk = mx.ones((self.dk,), dtype=mx.bfloat16)
        self.q_scale_gdn = mx.array(1.0 / float(self.dk), dtype=mx.bfloat16)
        self.k_scale_gdn = mx.array(1.0 / math.sqrt(float(self.dk)), dtype=mx.bfloat16)
        mx.eval(self.ones_hidden, self.ones_dk, self.q_scale_gdn, self.k_scale_gdn)

        self.layers = []
        self.scale_names: List[str] = []
        self.init_scales: List[mx.array] = []
        t0 = time.perf_counter()

        for li in range(self.n_layers):
            lb = f"{pfx}.layers.{li}"
            ld: dict = {
                "is_full": self.layer_types[li] == "full_attention",
                "hc_attn": load_hc(f"{lb}.attn_hyper_connection", True),
                "hc_mlp": load_hc(f"{lb}.mlp_hyper_connection", True),
            }
            if li == self.ple_idx:
                ld["ple"] = {
                    "name": f"{lb}.ple",
                    "key_t": load_linear_bf16_t(st, f"{lb}.ple.key_proj"),
                    "val_t": load_linear_bf16_t(st, f"{lb}.ple.value_proj"),
                    "norm_k": load_norm(st, f"{lb}.ple.norm_key.weight", delta, (self.hc, self.hidden)),
                    "norm_q": load_norm(st, f"{lb}.ple.norm_query.weight", delta, (self.hc, self.hidden)),
                    "norm_c": load_norm(st, f"{lb}.ple.norm_conv.weight", delta, (self.hc, self.hidden)),
                    "conv_w": load_conv1d_w(st, f"{lb}.ple.conv1d.weight"),
                }
            if ld["is_full"]:
                ld["attn"] = {
                    "q_t": load_linear_bf16_t(st, f"{lb}.self_attn.q_proj"),
                    "k_t": load_linear_bf16_t(st, f"{lb}.self_attn.k_proj"),
                    "v_t": load_linear_bf16_t(st, f"{lb}.self_attn.v_proj"),
                    "o_t": load_linear_bf16_t(st, f"{lb}.self_attn.o_proj"),
                    "q_norm": load_norm(st, f"{lb}.self_attn.q_norm.weight", delta),
                    "k_norm": load_norm(st, f"{lb}.self_attn.k_norm.weight", delta),
                }
            else:
                ld["attn"] = {
                    "qkv_t": load_linear_bf16_t(st, f"{lb}.linear_attn.in_proj_qkv"),
                    "z_t": load_linear_bf16_t(st, f"{lb}.linear_attn.in_proj_z"),
                    "a_t": load_linear_bf16_t(st, f"{lb}.linear_attn.in_proj_a"),
                    "b_t": load_linear_bf16_t(st, f"{lb}.linear_attn.in_proj_b"),
                    "out_t": load_linear_bf16_t(st, f"{lb}.linear_attn.out_proj"),
                    "conv_w": load_conv1d_w(st, f"{lb}.linear_attn.conv1d.weight"),
                    "a_log": st.read_mx(f"{lb}.linear_attn.A_log").astype(mx.float32),
                    "dt_bias": st.read_mx(f"{lb}.linear_attn.dt_bias").astype(mx.float32),
                    # plain 1.0 convention on linear_attn.norm.weight
                    "norm_w": load_norm(st, f"{lb}.linear_attn.norm.weight", False),
                }
                mx.eval(ld["attn"]["a_log"], ld["attn"]["dt_bias"])

            ld["moe"] = {
                "name": lb,
                "router_t": load_linear_bf16_t(st, f"{lb}.mlp.gate"),
                "sg_t": load_linear_bf16_t(st, f"{lb}.mlp.shared_expert.gate_proj"),
                "su_t": load_linear_bf16_t(st, f"{lb}.mlp.shared_expert.up_proj"),
                "sd_t": load_linear_bf16_t(st, f"{lb}.mlp.shared_expert.down_proj"),
                "seg_t": load_linear_bf16_t(st, f"{lb}.mlp.shared_expert_gate"),
                **self._load_experts(st, lb),
            }
            self.layers.append(ld)
            if (li + 1) % 10 == 0 or li + 1 == self.n_layers:
                print(
                    f"  loaded layer {li + 1}/{self.n_layers} ({time.perf_counter() - t0:.1f}s) | "
                    f"active_mem={mx.get_active_memory() / 1e9:.2f} GB",
                    flush=True,
                )

        st.close()
        self._build_layer_fns()

    def _load_experts(self, st: SafetensorsIndex, lb: str) -> dict:
        """The routed experts of layer `lb`: HINT4L unpacked experts -> pre-transposed frozen per-256-block bf16 tensors,
        their outer scales registered as the trainable parameters. A subclass loads other forms (yaqa_sketch.py: BF16)."""
        gu_q = unpack_hint4l_codes_to_i8_mx(
            st.read_mx(f"{lb}.mlp.experts.gate_up_proj.weight"),
            st.read_mx(f"{lb}.mlp.experts.gate_up_proj.mscales"),
        )
        dn_q = unpack_hint4l_codes_to_i8_mx(
            st.read_mx(f"{lb}.mlp.experts.down_proj.weight"),
            st.read_mx(f"{lb}.mlp.experts.down_proj.mscales"),
        )
        gu_s = st.read_mx(f"{lb}.mlp.experts.gate_up_proj.scales").astype(mx.float32)
        dn_s = st.read_mx(f"{lb}.mlp.experts.down_proj.scales").astype(mx.float32)
        n_gu_blk = self.hidden // 256  # 8
        n_dn_blk = self.inter // 256   # 2
        gu_t = gu_q.astype(mx.bfloat16).reshape(256, 2 * self.inter, n_gu_blk, 256).transpose(2, 0, 3, 1)
        gu_q_blocks = [mx.stop_gradient(gu_t[g]) for g in range(n_gu_blk)]
        dn_t = dn_q.astype(mx.bfloat16).reshape(256, self.hidden, n_dn_blk, 256).transpose(2, 0, 3, 1)
        dn_q_blocks = [mx.stop_gradient(dn_t[g]) for g in range(n_dn_blk)]
        mx.eval(*gu_q_blocks, *dn_q_blocks, gu_s, dn_s)
        del gu_q, dn_q, gu_t, dn_t
        self.scale_names.append(f"{lb}.mlp.experts.gate_up_proj.scales")
        self.init_scales.append(gu_s)
        self.scale_names.append(f"{lb}.mlp.experts.down_proj.scales")
        self.init_scales.append(dn_s)
        return {"gu_q_blocks": gu_q_blocks, "gu_s_init": gu_s, "dn_q_blocks": dn_q_blocks, "dn_s_init": dn_s}

    def _routed_experts(
        self,
        moe_w: dict,
        x2d: mx.array,
        inds_sorted: mx.array,
        tok_idx_sorted: mx.array,
        inv_order: mx.array,
        scores: mx.array,
        a_gu: mx.array,
        a_dn: mx.array,
    ) -> Tuple[mx.array, tuple]:
        """The routed experts' output [tokens, hidden] and extra outputs (none here). a_gu / a_dn are the layer's two
        differentiable arguments: the outer scales' log multipliers here, the output probes in yaqa_sketch.py."""
        n_slots = inds_sorted.shape[0]
        # Trainable float32 outer scales; frozen per-256-block Q avoids full dL/dW & bf16 snapping
        gu_sc = moe_w["gu_s_init"] * mx.exp(mx.clip(a_gu, -0.35, 0.35))  # [256, 2*inter, 8] f32
        dn_sc = moe_w["dn_s_init"] * mx.exp(mx.clip(a_dn, -0.35, 0.35))  # [256, hidden, 2] f32

        x_rot_s = rotate_h256_mlx(x2d)[tok_idx_sorted].reshape(n_slots, self.hidden // 256, 256)
        y1_acc = mx.zeros((n_slots, 2 * self.inter), dtype=mx.float32)
        for g, qb in enumerate(moe_w["gu_q_blocks"]):
            xg = x_rot_s[:, g, :][:, None, :]  # [n_slots, 1, 256] bf16
            pg = mx.gather_mm(xg, qb, rhs_indices=inds_sorted, sorted_indices=True).reshape(n_slots, 2 * self.inter)
            y1_acc = y1_acc + pg.astype(mx.float32) * gu_sc[:, :, g][inds_sorted]
        y1 = y1_acc.astype(mx.bfloat16)

        g1, u1 = mx.split(y1, 2, axis=-1)
        act = (g1 * mx.sigmoid(g1)) * u1
        act_rot_s = rotate_h256_mlx(act).reshape(n_slots, self.inter // 256, 256)
        y2_acc = mx.zeros((n_slots, self.hidden), dtype=mx.float32)
        for g, qb in enumerate(moe_w["dn_q_blocks"]):
            ag = act_rot_s[:, g, :][:, None, :]  # [n_slots, 1, 256] bf16
            pg = mx.gather_mm(ag, qb, rhs_indices=inds_sorted, sorted_indices=True).reshape(n_slots, self.hidden)
            y2_acc = y2_acc + pg.astype(mx.float32) * dn_sc[:, :, g][inds_sorted]

        y2 = y2_acc.astype(mx.bfloat16)[inv_order].reshape(x2d.shape[0], self.topk, self.hidden)
        return mx.sum(y2 * scores[..., None], axis=1), ()

    def _layer_output(self, h: mx.array, aux: tuple):
        """What a checkpointed layer returns: the stream only here; yaqa_sketch.py adds the experts' inputs."""
        return h

    def _hc_group_norm(self, x: mx.array, norm_w: mx.array) -> mx.array:
        b, s, _ = x.shape
        x4 = x.reshape(b, s, self.hc, self.hidden)
        n4 = mx.fast.rms_norm(x4, self.ones_hidden, self.eps)
        return n4 * norm_w

    def _hc_read(self, h: mx.array, hc_w: dict) -> Tuple[mx.array, Optional[mx.array]]:
        if HC_COMPILE and self.tap is not None:
            raise RuntimeError("the linear-input taps need the plain hyper-connection read (HC_COMPILE off)")
        if HC_COMPILE:
            inj = "inj_t" in hc_w
            rd, _ = _hc_fns(self.hc, self.hidden, self.eps, inj)
            outs = rd(h, hc_w["norm_w"], hc_w["down_t"], hc_w["up_t"], self.ones_hidden, *([hc_w["inj_t"]] if inj else []))
            return outs[0], (outs[1] if inj else None)
        b, s, _ = h.shape
        n4 = self._hc_group_norm(h, hc_w["norm_w"])
        n_flat = n4.reshape(b, s, self.hc * self.hidden)
        self._tap(f"{hc_w['name']}.down_in", n_flat, (f"{hc_w['name']}.input_mix_weight_down",))
        down = mx.matmul(n_flat, hc_w["down_t"])
        act = down * mx.sigmoid(down)
        self._tap(f"{hc_w['name']}.up_in", act, (f"{hc_w['name']}.input_mix_weight_up",))
        up = mx.matmul(act, hc_w["up_t"]).reshape(b, s, self.hc, self.hidden)
        mix = mx.sigmoid(up)
        mixed = mx.mean(mix * n4, axis=2)
        if "inj_t" not in hc_w:
            return mixed, None
        raw = mx.matmul(n_flat, hc_w["inj_t"])
        inj = (mx.sigmoid(raw) * mx.array(2.0, dtype=raw.dtype)).reshape(b, s, self.hc, 1)
        return mixed, inj

    def _hc_write(self, h: mx.array, out_blk: mx.array, inj: mx.array) -> mx.array:
        if HC_COMPILE:
            return _hc_fns(self.hc, self.hidden, self.eps, True)[1](h, out_blk, inj)
        b, s, _ = h.shape
        return h + (out_blk[:, :, None, :] * inj).reshape(b, s, self.hc * self.hidden)

    def _forward_ple(self, h: mx.array, ple_emb: mx.array, pw: dict) -> mx.array:
        b, s, _ = h.shape
        self._tap(f"{pw['name']}.in", ple_emb, (f"{pw['name']}.key_proj", f"{pw['name']}.value_proj"))
        key_raw = mx.matmul(ple_emb, pw["key_t"])
        val = mx.matmul(ple_emb, pw["val_t"])
        key4 = self._hc_group_norm(key_raw, pw["norm_k"])
        query4 = self._hc_group_norm(h, pw["norm_q"])
        gate = mx.sum(key4 * query4, axis=-1, keepdims=True)
        gate_sc = gate * mx.array(1.0 / math.sqrt(float(self.hidden)), dtype=gate.dtype)
        g_sqrt = mx.sqrt(mx.maximum(mx.abs(gate_sc), mx.array(1e-6, dtype=gate.dtype)))
        g_sig = mx.sigmoid(g_sqrt * mx.sign(gate_sc))
        gv = (g_sig * val[:, :, None, :]).reshape(b, s, self.hc * self.hidden)
        gvn = self._hc_group_norm(gv, pw["norm_c"]).reshape(b, s, self.hc * self.hidden)
        cat = mx.pad(gvn, [(0, 0), (self.ple_pad, 0), (0, 0)])
        conv = mx.conv1d(cat, pw["conv_w"], stride=1, padding=0, dilation=self.ple_dil, groups=self.hc * self.hidden)
        conv_act = conv * mx.sigmoid(conv)
        return h + gv + conv_act

    def _build_layer_fns(self) -> None:
        self.ckpt_fns = []
        for li, ld in enumerate(self.layers):
            def make_fn(layer_idx: int, layer_d: dict):
                is_full = layer_d["is_full"]
                hc_a = layer_d["hc_attn"]
                hc_m = layer_d["hc_mlp"]
                attn_w = layer_d["attn"]
                moe_w = layer_d["moe"]
                pw = layer_d.get("ple")

                def forward_layer(h: mx.array, ple_emb: Optional[mx.array], lm_gu: mx.array, lm_dn: mx.array) -> mx.array:
                    b, s, _ = h.shape
                    if pw is not None and ple_emb is not None:
                        h = self._forward_ple(h, ple_emb, pw)

                    mixed_a, inj_a = self._hc_read(h, hc_a)
                    lb = moe_w["name"]
                    if is_full:
                        self._tap(f"{lb}.self_attn.in", mixed_a, tuple(f"{lb}.self_attn.{n}" for n in (
                            "q_proj", "k_proj", "v_proj", "indexer.index_qk_proj")))
                        q_proj = mx.matmul(mixed_a, attn_w["q_t"]).reshape(b, s, self.n_heads, self.head_dim * 2)
                        queries, gate = mx.split(q_proj, 2, axis=-1)
                        k_proj = mx.matmul(mixed_a, attn_w["k_t"]).reshape(b, s, self.n_kv, self.head_dim)
                        v_proj = mx.matmul(mixed_a, attn_w["v_t"]).reshape(b, s, self.n_kv, self.head_dim)
                        qn = mx.fast.rms_norm(queries, attn_w["q_norm"], self.eps).transpose(0, 2, 1, 3)
                        kn = mx.fast.rms_norm(k_proj, attn_w["k_norm"], self.eps).transpose(0, 2, 1, 3)
                        vt = v_proj.transpose(0, 2, 1, 3)
                        qr = mx.fast.rope(qn, dims=self.rotary_dims, traditional=False, base=self.rope_theta, scale=1.0, offset=0)
                        kr = mx.fast.rope(kn, dims=self.rotary_dims, traditional=False, base=self.rope_theta, scale=1.0, offset=0)
                        att = mx.fast.scaled_dot_product_attention(qr, kr, vt, scale=self.attn_scale, mask="causal")
                        att_t = att.transpose(0, 2, 1, 3)
                        gated = (att_t * mx.sigmoid(gate)).reshape(b, s, self.n_heads * self.head_dim)
                        self._tap(f"{lb}.self_attn.o_in", gated, (f"{lb}.self_attn.o_proj",))
                        attn_out = mx.matmul(gated, attn_w["o_t"])
                    else:
                        self._tap(f"{lb}.linear_attn.in", mixed_a, (f"{lb}.linear_attn.in_proj_qkv", f"{lb}.linear_attn.in_proj_z"))
                        qkv = mx.matmul(mixed_a, attn_w["qkv_t"])
                        z = mx.matmul(mixed_a, attn_w["z_t"]).reshape(b, s, self.hv, self.dv)
                        a_p = mx.matmul(mixed_a, attn_w["a_t"])
                        b_p = mx.matmul(mixed_a, attn_w["b_t"])

                        qkv_cat = mx.pad(qkv, [(0, 0), (self.gdn_k - 1, 0), (0, 0)])
                        conv_raw = mx.conv1d(
                            qkv_cat,
                            attn_w["conv_w"],
                            stride=1,
                            padding=0,
                            dilation=1,
                            groups=2 * self.hk * self.dk + self.hv * self.dv,
                        )
                        conv_out = conv_raw * mx.sigmoid(conv_raw)
                        kdim = self.hk * self.dk
                        q_f = conv_out[:, :, :kdim].reshape(b, s, self.hk, self.dk)
                        k_f = conv_out[:, :, kdim : 2 * kdim].reshape(b, s, self.hk, self.dk)
                        v_f = conv_out[:, :, 2 * kdim :].reshape(b, s, self.hv, self.dv)

                        qn = mx.fast.rms_norm(q_f, self.ones_dk, self.eps) * self.q_scale_gdn
                        kn = mx.fast.rms_norm(k_f, self.ones_dk, self.eps) * self.k_scale_gdn
                        if self.hv != self.hk:
                            rep = self.hv // self.hk
                            qn = mx.repeat(qn, rep, axis=2)
                            kn = mx.repeat(kn, rep, axis=2)

                        sum_a = a_p.astype(mx.float32) + attn_w["dt_bias"]
                        sp = mx.logaddexp(mx.array(0.0, dtype=mx.float32), sum_a)
                        g = mx.exp(-mx.exp(attn_w["a_log"]) * sp)
                        beta = mx.sigmoid(b_p.astype(mx.float32))

                        y_bthd = gdn_recurrence_chunked_64(qn, kn, v_f, g, beta)
                        y_norm = mx.fast.rms_norm(y_bthd, attn_w["norm_w"], self.eps)
                        out_gated = (y_norm * mx.sigmoid(z)).reshape(b, s, self.hv * self.dv)
                        self._tap(f"{lb}.linear_attn.out_in", out_gated, (f"{lb}.linear_attn.out_proj",))
                        attn_out = mx.matmul(out_gated, attn_w["out_t"])

                    h = self._hc_write(h, attn_out, inj_a)

                    # MoE block
                    mixed_m, inj_m = self._hc_read(h, hc_m)
                    x2d = mixed_m.reshape(b * s, self.hidden)

                    # Shared expert
                    self._tap(f"{lb}.mlp.shared_expert.in", x2d, (f"{lb}.mlp.shared_expert.gate_proj", f"{lb}.mlp.shared_expert.up_proj"))
                    sg = mx.matmul(x2d, moe_w["sg_t"])
                    su = mx.matmul(x2d, moe_w["su_t"])
                    sact = (sg * mx.sigmoid(sg)) * su
                    self._tap(f"{lb}.mlp.shared_expert.down_in", sact, (f"{lb}.mlp.shared_expert.down_proj",))
                    sdown = mx.matmul(sact, moe_w["sd_t"])
                    sg_l = mx.matmul(x2d, moe_w["seg_t"])
                    s_out = sdown * mx.sigmoid(sg_l)

                    # Router (exact softmax f32 + top-k + renormalize)
                    r_log = mx.matmul(x2d, moe_w["router_t"]).astype(mx.float32)
                    probs = mx.softmax(r_log, axis=-1)
                    # argpartition(-probs, topk - 1) on topk=8
                    inds = mx.stop_gradient(mx.argpartition(-probs, kth=self.topk - 1, axis=-1)[:, : self.topk].astype(mx.uint32))
                    top_vals = mx.take_along_axis(probs, inds, axis=-1)
                    scores = (top_vals / mx.sum(top_vals, axis=-1, keepdims=True)).astype(mx.bfloat16)

                    # Sort token-expert slots once per layer for fast sorted_indices=True gather_mm
                    n_slots = b * s * self.topk
                    inds_flat = inds.reshape(n_slots)
                    order = mx.stop_gradient(mx.argsort(inds_flat).astype(mx.uint32))
                    inv_order = mx.stop_gradient(mx.argsort(order).astype(mx.uint32))
                    inds_sorted = mx.stop_gradient(inds_flat[order])
                    tok_idx_sorted = mx.stop_gradient(order // self.topk)

                    routed_out, aux = self._routed_experts(
                        moe_w, x2d, inds_sorted, tok_idx_sorted, inv_order, scores, lm_gu, lm_dn
                    )

                    tot = (routed_out + s_out).reshape(b, s, self.hidden)
                    return self._layer_output(self._hc_write(h, tot, inj_m), aux)

                return mx.checkpoint(forward_layer) if self.checkpoint_layers else forward_layer

            self.ckpt_fns.append(make_fn(li, ld))

    def init_log_mults(self) -> List[mx.array]:
        return [mx.zeros_like(s) for s in self.init_scales]

    def forward_logits(self, tokens_1d: mx.array, ple_emb: mx.array, log_mults: List[mx.array]) -> mx.array:
        """Forward 1 chunk [1, S] -> logits [S, vocab] (bfloat16 -> float32 cast at loss)."""
        s = tokens_1d.shape[0]
        emb = self.embed_w[mx.stop_gradient(tokens_1d)].reshape(1, s, self.hidden)
        h = mx.tile(emb, (1, 1, self.hc))
        ple_b = ple_emb.reshape(1, s, ple_emb.shape[-1])
        for li, fn in enumerate(self.ckpt_fns):
            p_arg = ple_b if li == self.ple_idx else None
            h = fn(h, p_arg, log_mults[2 * li], log_mults[2 * li + 1])
        mixed, _ = self._hc_read(h, self.mixer)
        return mx.matmul(mixed[0], self.lm_head_t)


# ---------------------------------------------------------------------------
# GDN Self-Test, Parity Gate, Training, Export
# ---------------------------------------------------------------------------

def run_gdn_self_test() -> None:
    print("[self-test-gdn] Comparing chunkwise WY (C=64) vs sequential 512-step recurrence...", flush=True)
    mx.random.seed(42)
    B, S, Hv, Dk, Dv = 1, 512, 32, 128, 128
    q = (mx.random.normal((B, S, Hv, Dk)) * 0.05).astype(mx.bfloat16)
    k = (mx.random.normal((B, S, Hv, Dk)) * 0.08).astype(mx.bfloat16)
    v = (mx.random.normal((B, S, Hv, Dv)) * 0.5).astype(mx.bfloat16)
    a_log = mx.random.normal((Hv,)) * 0.5
    dt_bias = mx.random.normal((Hv,)) * 0.2
    a_p = mx.random.normal((B, S, Hv))
    b_p = mx.random.normal((B, S, Hv))
    sp = mx.logaddexp(mx.array(0.0), a_p + dt_bias)
    g = mx.exp(-mx.exp(a_log) * sp)
    beta = mx.sigmoid(b_p)

    y_seq = gdn_recurrence_sequential(q, k, v, g, beta).astype(mx.float32)
    y_wy = gdn_recurrence_chunked_64(q, k, v, g, beta).astype(mx.float32)
    mx.eval(y_seq, y_wy)
    diff = mx.abs(y_seq - y_wy)
    max_d = float(mx.max(diff))
    mean_d = float(mx.mean(diff))
    print(f"  forward max_abs_diff={max_d:.6e}, mean_abs_diff={mean_d:.6e}", flush=True)
    assert max_d < 1e-2 and mean_d < 1e-4, f"GDN chunked mismatch: max={max_d}, mean={mean_d}"

    # Check gradient flow through chunked GDN matches sequential GDN
    w_proj = mx.random.normal((Hv, Dv)) * 0.01
    def l_seq(v_in):
        return mx.sum(gdn_recurrence_sequential(q, k, v_in, g, beta).astype(mx.float32) * w_proj)
    def l_wy(v_in):
        return mx.sum(gdn_recurrence_chunked_64(q, k, v_in, g, beta).astype(mx.float32) * w_proj)
    gs = mx.grad(l_seq)(v).astype(mx.float32)
    gw = mx.grad(l_wy)(v).astype(mx.float32)
    mx.eval(gs, gw)
    gd_max = float(mx.max(mx.abs(gs - gw)))
    gd_cos = float(mx.sum(gs * gw) / (mx.sqrt(mx.sum(gs * gs)) * mx.sqrt(mx.sum(gw * gw))))
    print(f"  backward grad cos={gd_cos:.6f}, max_abs_diff={gd_max:.6e}", flush=True)
    assert gd_cos > 0.9999, f"GDN grad cos too low: {gd_cos}"
    print("[self-test-gdn] PASSED.", flush=True)


def run_parity_gate(
    model: Qwen4TrainableModel,
    parity_npz: Path,
    ple_va0_u16: np.ndarray,
    teacher_va_npz: Optional[Path] = None,
) -> None:
    d = np.load(parity_npz)
    toks = d["tokens"]
    ref_top_idx = d["top_idx"]         # [511, 64]
    ref_top_logits = d["top_logits"]   # [511, 64]
    ref_lse = d["lse"]                 # [511]
    fixed_ids = d["fixed_ids"]         # [64]
    ref_fixed = d["fixed_logits"]      # [511, 64]

    lm0 = model.init_log_mults()
    ple_mx = mx.array(ple_va0_u16).view(mx.bfloat16)
    logits = model.forward_logits(mx.array(toks), ple_mx, lm0)[:-1].astype(mx.float32)
    mx.eval(logits)
    logits_np = np.array(logits)

    max_l = np.max(logits_np, axis=-1, keepdims=True)
    lse = np.squeeze(max_l, axis=-1) + np.log(np.sum(np.exp(logits_np - max_l), axis=-1))
    lse_diff = np.abs(lse - ref_lse)

    my_at_ref_top = np.take_along_axis(logits_np, ref_top_idx, axis=1)
    top_diff = np.abs(my_at_ref_top - ref_top_logits)
    cos_top = float(np.sum(my_at_ref_top * ref_top_logits) / (np.linalg.norm(my_at_ref_top) * np.linalg.norm(ref_top_logits)))

    my_top1 = np.argmax(logits_np, axis=1)
    same_top1 = float(np.mean(my_top1 == ref_top_idx[:, 0]))

    p_ref = np.exp(ref_top_logits - ref_lse[:, None])
    log_p_ref = ref_top_logits - ref_lse[:, None]
    log_p_my = my_at_ref_top - lse[:, None]
    kl_top64 = float(np.mean(np.sum(p_ref * (log_p_ref - log_p_my), axis=1)))

    fixed_diff = np.abs(logits_np[:, fixed_ids] - ref_fixed)

    print("=== PARITY GATE (Python MLX V1 vs mlx-serve V1, wiki.valid chunk 0) ===", flush=True)
    print(f"  LSE diff      : mean={lse_diff.mean():.6f}, max={lse_diff.max():.6f}", flush=True)
    print(f"  Top64 logits  : cos={cos_top:.6f}, mean_diff={top_diff.mean():.6f}, max_diff={top_diff.max():.6f}", flush=True)
    print(f"  Fixed64 logits: mean_diff={fixed_diff.mean():.6f}, max_diff={fixed_diff.max():.6f}", flush=True)
    print(f"  Same top-1    : {same_top1 * 100:.2f}% ({int(same_top1 * len(my_top1))}/{len(my_top1)})", flush=True)
    print(f"  KL(srv || py) : {kl_top64:.6f}", flush=True)
    if teacher_va_npz is not None and teacher_va_npz.exists():
        td = np.load(teacher_va_npz)
        t_idx0 = td["top_idx"][0]
        t_prob0 = td["top_prob"][0]
        my_t1_256 = np.mean(my_top1[256:] == t_idx0[256:, 0])
        my_t1_all = np.mean(my_top1 == t_idx0[:, 0])
        stud_at_t = np.take_along_axis(logits_np[256:], t_idx0[256:], axis=1) - lse[256:, None]
        t_lp = np.log(np.maximum(t_prob0[256:], 1e-30))
        kl_bf16 = float(np.mean(np.sum(t_prob0[256:] * (t_lp - stud_at_t), axis=1)))
        print(f"  vs BF16 chunk0: Same_top1(256..510)={my_t1_256 * 100:.2f}%, all={my_t1_all * 100:.2f}%, KL(256..510)={kl_bf16:.6f}", flush=True)
    if cos_top < 0.999 or same_top1 < 0.92 or kl_top64 >= 0.030:
        raise RuntimeError(f"PARITY GATE FAILED: cos={cos_top:.6f}, same_top1={same_top1:.4f}, kl={kl_top64:.6f}")
    print("PARITY GATE PASSED.", flush=True)


def chunk_kld_loss(logits_full: mx.array, top_idx: mx.array, top_prob: mx.array, start_pos: int) -> mx.array:
    """Exact full-vocab top-K KL divergence on positions [start_pos : S-1]."""
    lg = logits_full[start_pos:-1].astype(mx.float32)  # [T, V]
    ti = mx.stop_gradient(top_idx[start_pos:])         # [T, K]
    tp = top_prob[start_pos:]                          # [T, K]
    lse = mx.logsumexp(lg, axis=-1, keepdims=True)     # [T, 1]
    stud_l = mx.take_along_axis(lg, ti, axis=-1)       # [T, K]
    stud_lp = stud_l - lse
    # Teacher entropy constant offset omits `-sum(tp * log(tp))` or include it so printed KLD matches exact value!
    t_lp = mx.log(mx.maximum(tp, mx.array(1e-30, dtype=mx.float32)))
    kl_tok = mx.sum(tp * (t_lp - stud_lp), axis=-1)
    return mx.mean(kl_tok)


def evaluate_validation(
    model: Qwen4TrainableModel,
    va_tokens: np.ndarray,
    va_top_idx: np.ndarray,
    va_top_prob: np.ndarray,
    va_ple_u16: np.ndarray,
    log_mults: List[mx.array],
    val_start: int = 256,
) -> Tuple[float, float]:
    """Evaluate exact Mean KLD & Same top p across all validation chunks."""
    tot_kl = 0.0
    tot_same = 0.0
    n_tok = 0
    for ci in range(va_tokens.shape[0]):
        logits = model.forward_logits(
            mx.array(va_tokens[ci]),
            mx.array(va_ple_u16[ci]).view(mx.bfloat16),
            log_mults,
        )
        kl_c = chunk_kld_loss(logits, mx.array(va_top_idx[ci]), mx.array(va_top_prob[ci]), val_start)
        top1_s = mx.argmax(logits[val_start:-1], axis=-1)
        same_c = mx.sum(top1_s == mx.array(va_top_idx[ci, val_start:, 0]))
        mx.eval(kl_c, same_c)
        cnt = va_tokens.shape[1] - 1 - val_start
        tot_kl += float(kl_c) * cnt
        tot_same += float(same_c)
        n_tok += cnt
    return tot_kl / n_tok, tot_same / n_tok


def export_updated_model(src_dir: Path, dst_dir: Path, scale_names: List[str], new_scales: List[np.ndarray]) -> None:
    """Hardlink unchanged files from `src_dir` and rewrite only safetensors shards containing MoE outer scales."""
    dst_dir.mkdir(parents=True, exist_ok=True)
    idx_data = json.loads((src_dir / "model.safetensors.index.json").read_text())
    wmap = idx_data["weight_map"]
    by_shard: Dict[str, Dict[str, np.ndarray]] = {}
    for sname, arr in zip(scale_names, new_scales):
        sh = wmap[sname]
        by_shard.setdefault(sh, {})[sname] = np.ascontiguousarray(arr, dtype=np.float32)

    for item in src_dir.iterdir():
        target = dst_dir / item.name
        if item.name in by_shard:
            continue
        if item.is_symlink():
            if target.exists() or target.is_symlink():
                target.unlink()
            target.symlink_to(os.readlink(item))
        elif item.is_dir():
            if target.exists():
                shutil.rmtree(target)
            shutil.copytree(item, target)
        elif item.suffix == ".safetensors":
            if target.exists() or target.is_symlink():
                target.unlink()
            os.link(item, target)
        else:
            shutil.copy2(item, target)

    # Rewrite only the ~23 shards containing updated `.scales`
    for shard_name, repl in by_shard.items():
        src_p = src_dir / shard_name
        dst_p = dst_dir / shard_name
        if dst_p.exists():
            dst_p.unlink()
        hdr, doff = read_safetensors_header(src_p)
        hdr_bytes = json.dumps(hdr, separators=(",", ":")).encode("utf-8")
        # Keep exact byte-for-byte layout/header length so offsets remain unchanged!
        with src_p.open("rb") as sf, dst_p.open("wb") as df:
            shutil.copyfileobj(sf, df, length=16 * 1024 * 1024)
        with dst_p.open("r+b") as df:
            for tname, new_arr in repl.items():
                info = hdr[tname]
                assert info["dtype"] == "F32", f"{tname} dtype {info['dtype']} != F32"
                assert tuple(info["shape"]) == new_arr.shape, f"{tname} shape {info['shape']} != {new_arr.shape}"
                o0, o1 = info["data_offsets"]
                raw = new_arr.tobytes()
                assert len(raw) == (o1 - o0), f"{tname} bytes {len(raw)} != {o1 - o0}"
                df.seek(doff + o0)
                df.write(raw)
    print(f"Exported updated E2E model to {dst_dir} (rewrote {len(by_shard)} shards in place).", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--v1-model", type=Path, default=Path.home() / "models" / "Qwen4-35B-A3B-HINT4L-GPTQ")
    ap.add_argument("--train-teacher", type=Path, default=Path.home() / "qwen4-work" / "kld" / "e2e_teacher_wikitrain_64x512.npz")
    ap.add_argument("--valid-teacher", type=Path, default=Path.home() / "qwen4-work" / "kld" / "e2e_teacher_wikivalid_10x512.npz")
    ap.add_argument("--parity-ref", type=Path, default=Path.home() / "qwen4-work" / "kld" / "v1_parity_chunk0.npz")
    ap.add_argument("--ple-cache", type=Path, default=Path.home() / "qwen4-work" / "kld" / "e2e_ple_cache_64tr_10va.npz")
    ap.add_argument("--best-ckpt", type=Path, default=Path.home() / "qwen4-work" / "kld" / "e2e_scale_ft_best.npz")
    ap.add_argument("--export-dir", type=Path, default=Path.home() / "models" / "Qwen4-35B-A3B-HINT4L-GPTQ-E2E")
    ap.add_argument("--self-test-gdn", action="store_true")
    ap.add_argument("--parity-only", action="store_true")
    ap.add_argument("--export-only", action="store_true")
    ap.add_argument("--steps", type=int, default=48)
    ap.add_argument("--accum-chunks", type=int, default=4)
    ap.add_argument("--train-start-pos", type=int, default=64)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--min-lr", type=float, default=2e-4)
    ap.add_argument("--warmup-steps", type=int, default=3)
    ap.add_argument("--wd", type=float, default=5e-3)
    ap.add_argument("--eps", type=float, default=1e-5)
    ap.add_argument("--val-every", type=int, default=8)
    args = ap.parse_args()

    if args.self_test_gdn:
        run_gdn_self_test()
        if not args.parity_only and args.steps == 0:
            return 0

    if args.export_only:
        ckpt = np.load(args.best_ckpt)
        cfg = json.loads((args.v1_model / "config.json").read_text())
        tc = cfg.get("text_config", cfg)
        n_layers = int(tc["num_hidden_layers"])
        snames = []
        svals = []
        st = SafetensorsIndex(args.v1_model)
        for li in range(n_layers):
            for proj in ("gate_up_proj", "down_proj"):
                tn = f"model.language_model.layers.{li}.mlp.experts.{proj}.scales"
                snames.append(tn)
                s_init = st.read_numpy(tn).astype(np.float32)
                lm = np.clip(ckpt[f"lm_{len(svals)}"], -0.35, 0.35)
                svals.append(s_init * np.exp(lm).astype(np.float32))
        st.close()
        export_updated_model(args.v1_model, args.export_dir, snames, svals)
        return 0

    tr_d = np.load(args.train_teacher)
    va_d = np.load(args.valid_teacher)
    tr_tokens, tr_idx, tr_prob = tr_d["tokens"], tr_d["top_idx"], tr_d["top_prob"]
    va_tokens, va_idx, va_prob = va_d["tokens"], va_d["top_idx"], va_d["top_prob"]

    cfg = json.loads((args.v1_model / "config.json").read_text())
    tc = cfg.get("text_config", cfg)

    if args.ple_cache.exists():
        pc = np.load(args.ple_cache)
        tr_ple_u16, va_ple_u16 = pc["tr_ple"], pc["va_ple"]
        print(f"Loaded cached PLE embeddings from {args.ple_cache}", flush=True)
    else:
        print("Precomputing PLE embeddings from checkpoint mmaps (one-time)...", flush=True)
        ple_idx = int(tc.get("ple_layer_ids", [2])[0]) - 1
        tr_ple_u16, va_ple_u16 = precompute_ple_embeddings(args.v1_model, tc, ple_idx, [tr_tokens, va_tokens])
        np.savez(args.ple_cache, tr_ple=tr_ple_u16, va_ple=va_ple_u16)
        print(f"Saved PLE cache -> {args.ple_cache}", flush=True)

    print(f"Loading V1 HINT4L-GPTQ weights into MLX ({args.v1_model})...", flush=True)
    model = Qwen4TrainableModel(args.v1_model, cfg)
    run_parity_gate(model, args.parity_ref, va_ple_u16[0], args.valid_teacher)
    if args.parity_only:
        return 0

    log_mults = model.init_log_mults()
    opt = optim.Adam(learning_rate=args.lr, betas=[0.9, 0.95], eps=args.eps)

    def loss_fn(lms: List[mx.array], tok_c: mx.array, ple_c: mx.array, ti_c: mx.array, tp_c: mx.array) -> mx.array:
        logits = model.forward_logits(tok_c, ple_c, lms)
        kl = chunk_kld_loss(logits, ti_c, tp_c, args.train_start_pos)
        reg = args.wd * sum(mx.mean(m * m) for m in lms) / float(len(lms))
        return kl + reg, kl

    val_and_grad = mx.value_and_grad(loss_fn, argnums=0)

    # Step 0 baseline validation
    v_kld0, v_top0 = evaluate_validation(model, va_tokens, va_idx, va_prob, va_ple_u16, log_mults)
    print(f"[step 0] valid Mean_KLD={v_kld0:.6f}, Same_top1={v_top0 * 100:.3f}% | peak_mem={mx.get_peak_memory() / 1e9:.2f} GB", flush=True)
    best_kld = v_kld0
    best_top = v_top0
    np.savez(args.best_ckpt, **{f"lm_{i}": np.array(m) for i, m in enumerate(log_mults)})

    n_train = tr_tokens.shape[0]
    perm = np.random.default_rng(1234).permutation(n_train)
    cursor = 0

    for step in range(1, args.steps + 1):
        t_st = time.perf_counter()
        if step <= args.warmup_steps:
            lr_now = args.lr * float(step) / float(max(1, args.warmup_steps))
        else:
            prog = float(step - args.warmup_steps) / float(max(1, args.steps - args.warmup_steps))
            lr_now = args.min_lr + 0.5 * (args.lr - args.min_lr) * (1.0 + math.cos(math.pi * prog))
        opt.learning_rate = lr_now

        acc_grads = [mx.zeros_like(m) for m in log_mults]
        tot_kl_tr = 0.0
        for ac_i in range(args.accum_chunks):
            ci = int(perm[cursor % n_train])
            cursor += 1
            if cursor % n_train == 0:
                perm = np.random.default_rng(1234 + cursor).permutation(n_train)
            tok_c = mx.array(tr_tokens[ci])
            ple_c = mx.array(tr_ple_u16[ci]).view(mx.bfloat16)
            ti_c = mx.array(tr_idx[ci])
            tp_c = mx.array(tr_prob[ci])
            (loss_v, kl_v), g_list = val_and_grad(log_mults, tok_c, ple_c, ti_c, tp_c)
            acc_grads = [a + g / float(args.accum_chunks) for a, g in zip(acc_grads, g_list)]
            mx.eval(kl_v, *acc_grads)
            tot_kl_tr += float(kl_v)

        # Global grad norm clip <= 1.0
        sq_norm = sum(mx.sum(g * g) for g in acc_grads)
        mx.eval(sq_norm)
        gnorm = math.sqrt(float(sq_norm))
        if gnorm > 1.0:
            clip_s = np.float32(1.0 / (gnorm + 1e-6))
            acc_grads = [g * clip_s for g in acc_grads]

        grad_d = {str(i): g for i, g in enumerate(acc_grads)}
        param_d = {str(i): m for i, m in enumerate(log_mults)}
        upd_d = opt.apply_gradients(grad_d, param_d)
        log_mults = [mx.clip(upd_d[str(i)], -0.35, 0.35) for i in range(len(log_mults))]

        sq_means = mx.stack([mx.mean(m * m) for m in log_mults])
        max_vals = mx.stack([mx.max(mx.abs(m)) for m in log_mults])
        rms_t = mx.sqrt(mx.mean(sq_means))
        max_t = mx.max(max_vals)
        mx.eval(*log_mults, rms_t, max_t)

        rms_m = float(rms_t)
        max_m = float(max_t)
        dt_s = time.perf_counter() - t_st
        print(
            f"[step {step:3d}/{args.steps}] lr={lr_now:.2e} train_kld={tot_kl_tr / args.accum_chunks:.6f} "
            f"gnorm={gnorm:.4f} rms_lm={rms_m:.5f} max_lm={max_m:.4f} time={dt_s:.1f}s peak={mx.get_peak_memory() / 1e9:.2f}GB",
            flush=True,
        )

        if step % args.val_every == 0 or step == args.steps:
            v_kld, v_top = evaluate_validation(model, va_tokens, va_idx, va_prob, va_ple_u16, log_mults)
            improved = v_kld < best_kld
            if improved:
                best_kld = v_kld
                best_top = v_top
                np.savez(args.best_ckpt, **{f"lm_{i}": np.array(m) for i, m in enumerate(log_mults)})
            print(
                f"  >>> [VAL step {step}] Mean_KLD={v_kld:.6f} (best={best_kld:.6f}) | "
                f"Same_top1={v_top * 100:.3f}% (best={best_top * 100:.3f}%) {'*BEST*' if improved else ''}",
                flush=True,
            )

    # Export best checkpoint scales
    ckpt = np.load(args.best_ckpt)
    new_scales = [
        np.array(s0) * np.exp(np.clip(ckpt[f"lm_{i}"], -0.35, 0.35)).astype(np.float32)
        for i, s0 in enumerate(model.init_scales)
    ]
    export_updated_model(args.v1_model, args.export_dir, model.scale_names, new_scales)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
