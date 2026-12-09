"""EXL3-style trellis prototypes decoding directly into signed int8 on HINT8 H256+B256F.

Preserves two integer-only codebooks (zero floats, zero clamps needed):
  - I8-MUL1: 4 signed bytes of (cw * 0x83DCD12D) averaged: [-113, +112] at L=12
  - I8-NIB8: 8 nibbles of (cw * 0x83DCD12D) summed - 60: [-60, +60] (4.60 sigma crest)

Supports:
  - K=4 bpw (`rate_bits=4.0`) with LSB-first nibble packing (128B codes + 1B seed / 256w = 4.156 bpw)
    for zero-byte-swap Metal `uint4` extraction (`open256` and `tb256` tail-biting).
  - Arbitrary rates `K = n / 16` (e.g. 3.0, 3.5, 4.5 bpw) via general EXL3-style bitEnd(t) packing.
"""

from __future__ import annotations

from typing import Literal, Tuple

import numpy as np

MUL1_MULT = np.uint32(0x83DCD12D)
CodebookName = Literal["mul1", "nib8"]


def decode_i8_mul1(cw: np.ndarray | int) -> np.ndarray:
    """Integer-only MUL1 -> int8 in [-122, +122] ([-113, +112] for L<=12)."""
    arr = np.asarray(cw, dtype=np.uint32)
    m = (arr * MUL1_MULT).astype(np.uint32)
    bs = [((m >> np.uint32(sh)) & np.uint32(0xFF)).astype(np.int32) for sh in (0, 8, 16, 24)]
    bs = [np.where(b >= 128, b - 256, b) for b in bs]
    return ((bs[0] + bs[1] + bs[2] + bs[3] + 2) >> 2).astype(np.int8)


def decode_i8_nib8(cw: np.ndarray | int) -> np.ndarray:
    """Integer-only NIB8 -> int8 in [-60, +60] (8-nibble Irwin-Hall sum - 60)."""
    arr = np.asarray(cw, dtype=np.uint32)
    m = (arr * MUL1_MULT).astype(np.uint32)
    p = (m & np.uint32(0x0F0F0F0F)) + ((m >> np.uint32(4)) & np.uint32(0x0F0F0F0F))
    s = ((p * np.uint32(0x01010101)) >> np.uint32(24)).astype(np.int32) - 60
    return s.astype(np.int8)


def build_trellis_table(codebook: CodebookName, L: int) -> np.ndarray:
    """Return int8 table of length 2^L for the chosen integer codebook."""
    cw = np.arange(1 << L, dtype=np.uint32)
    if codebook == "mul1":
        return decode_i8_mul1(cw)
    if codebook == "nib8":
        return decode_i8_nib8(cw)
    raise ValueError(f"Unknown codebook: {codebook}")


def _viterbi_lsb_4bit(
    W_rot: np.ndarray, tbl_i8: np.ndarray, L: int, tail_biting: bool
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Viterbi encoder for K=4 bpw, L in [8..12], matching LSB-first Metal nibble stream.

    State s has (L - 4) bits (low nibbles); fresh f has 4 bits (placed in bits [L-4 .. L-1]).
    cw = (f << (L - 4)) | s, next_state = cw >> 4.
    """
    if L < 8 or L > 12:
        raise ValueError(f"L={L} must be in [8, 12] for 1-byte seed 4-bit trellis")
    rows, K = W_rot.shape
    if K % 256 != 0:
        raise ValueError(f"K={K} must be a multiple of 256")

    tbl = tbl_i8.astype(np.float64)
    scale_sigma = float(np.std(tbl))
    state_bits = L - 4
    n_states = 1 << state_bits
    n_fresh = 16

    # Build predecessor transition tables keyed by next_state `ns`:
    # Since ns = ((f << state_bits) | s) >> 4 = (f << (state_bits - 4)) | (s >> 4),
    # for a given ns:
    #   f = ns >> (state_bits - 4)  (the top 4 bits of ns!)
    #   s = ((ns & ((1 << (state_bits - 4)) - 1)) << 4) | lo4  (for lo4 in 0..15)
    ns_arr = np.arange(n_states, dtype=np.int32)
    shift_keep = state_bits - 4
    lo4 = np.arange(n_fresh, dtype=np.int32)[None, :]  # [1, 16]
    keep_mask = (1 << shift_keep) - 1
    pred_states = ((ns_arr[:, None] & keep_mask) << 4) | lo4  # [n_states, 16]
    fresh_of_ns = ns_arr >> shift_keep  # [n_states]
    pred_cw = (fresh_of_ns[:, None] << state_bits) | pred_states  # [n_states, 16]
    pred_vals = tbl[pred_cw]  # [n_states, 16]

    b256 = np.asarray(W_rot, dtype=np.float64).reshape(rows, K // 256, 256)
    rms = np.maximum(np.sqrt(np.mean(b256 * b256, axis=2, keepdims=True)), 1e-20)
    Xn = (b256 / (rms / scale_sigma)).reshape(-1, 256)
    B = Xn.shape[0]
    b_idx = np.arange(B)

    if tail_biting:
        # 2-pass WAVA + 1 constrained pass for guaranteed exact circularity
        cost = np.zeros((B, n_states), dtype=np.float64)
        for _ in range(2):
            bp = np.empty((256, B, n_states), dtype=np.uint8)
            for t in range(256):
                tot = cost[:, pred_states] + (Xn[:, t : t + 1, None] - pred_vals[None]) ** 2
                bk = np.argmin(tot, axis=2)
                bp[t] = bk
                cost = np.take_along_axis(tot, bk[:, :, None], axis=2)[:, :, 0]
            cost -= np.min(cost, axis=1, keepdims=True)
        s0 = np.argmin(cost, axis=1)
        cost = np.full((B, n_states), 1e30, dtype=np.float64)
        cost[b_idx, s0] = 0.0
        bp = np.empty((256, B, n_states), dtype=np.uint8)
        for t in range(256):
            tot = cost[:, pred_states] + (Xn[:, t : t + 1, None] - pred_vals[None]) ** 2
            bk = np.argmin(tot, axis=2)
            bp[t] = bk
            cost = np.take_along_axis(tot, bk[:, :, None], axis=2)[:, :, 0]
        st = s0.copy()
    else:
        cost = np.zeros((B, n_states), dtype=np.float64)
        bp = np.empty((256, B, n_states), dtype=np.uint8)
        for t in range(256):
            tot = cost[:, pred_states] + (Xn[:, t : t + 1, None] - pred_vals[None]) ** 2
            bk = np.argmin(tot, axis=2)
            bp[t] = bk
            cost = np.take_along_axis(tot, bk[:, :, None], axis=2)[:, :, 0]
        st = np.argmin(cost, axis=1)

    fresh_seq = np.empty((B, 256), dtype=np.uint8)
    qs_i8 = np.empty((B, 256), dtype=np.int8)
    for t in range(255, -1, -1):
        k = bp[t, b_idx, st]
        fresh_seq[:, t] = fresh_of_ns[st].astype(np.uint8)
        qs_i8[:, t] = tbl_i8[pred_cw[st, k]]
        st = pred_states[st, k]
    seeds = st.astype(np.uint8)  # state before t=0!

    # Pack 256 nibbles LSB-first into 128 bytes per block -> [rows, K // 2]
    nib_pairs = fresh_seq.reshape(rows, K // 2, 2)
    codes = (nib_pairs[:, :, 0] | (nib_pairs[:, :, 1] << 4)).astype(np.uint8)
    seeds_bm = np.ascontiguousarray(seeds.reshape(rows, K // 256).T, dtype=np.uint8)

    q_blk = qs_i8.astype(np.float64).reshape(rows, K // 256, 256)
    num = np.sum(b256 * q_blk, axis=2, keepdims=True)
    den = np.maximum(np.sum(q_blk * q_blk, axis=2, keepdims=True), 1e-20)
    scales = np.maximum(num / den, 1e-20).astype(np.float32)
    scales_bm = np.ascontiguousarray(scales[:, :, 0].T, dtype=np.float32)
    return codes, seeds_bm, scales_bm, qs_i8.reshape(rows, K)


def _unpack_lsb_4bit(
    codes: np.ndarray,
    seeds_bm: np.ndarray | None,
    tbl_i8: np.ndarray,
    L: int,
    tail_biting: bool,
) -> np.ndarray:
    """Bit-exact decode of 4-bit LSB nibble stream -> int8 [rows, K]."""
    rows, half_K = codes.shape
    K = half_K * 2
    n_blk = K // 256
    state_bits = L - 4
    state_mask = (1 << state_bits) - 1
    b_codes = codes.reshape(rows, n_blk, 128)
    # Extract 256 nibbles per block
    nibs = np.empty((rows, n_blk, 256), dtype=np.uint32)
    nibs[:, :, 0::2] = b_codes & 0x0F
    nibs[:, :, 1::2] = (b_codes >> 4) & 0x0F

    if tail_biting:
        # Initial state before t=0 comes from the last 2 nibbles (t=254, 255)
        st = nibs[:, :, 254] | (nibs[:, :, 255] << 4)
        st = st & state_mask
    else:
        assert seeds_bm is not None
        st = seeds_bm.T.astype(np.uint32) & state_mask

    out = np.empty((rows, n_blk, 256), dtype=np.int8)
    for t in range(256):
        f = nibs[:, :, t]
        cw = (f << state_bits) | st
        out[:, :, t] = tbl_i8[cw]
        st = (cw >> 4) & state_mask
    return out.reshape(rows, K)


def _pack_general_rate_open256(
    W_rot: np.ndarray, tbl_i8: np.ndarray, L: int, rate_bits: float
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """General multi-rate EXL3-style open256 trellis (e.g. 3.0, 3.5, 4.5 bpw)."""
    n_hw = int(round(rate_bits * 16))
    if abs(n_hw / 16.0 - rate_bits) > 1e-6 or n_hw < 16 or n_hw > 128:
        raise ValueError(f"rate_bits={rate_bits} must be n/16 in [1.0, 8.0]")
    rows, K = W_rot.shape
    if K % 256 != 0:
        raise ValueError(f"K={K} must be a multiple of 256")

    # EXL3 bitEnd(t) = ((t + 1) * n_hw) >> 4
    bit_ends = [((t + 1) * n_hw) >> 4 for t in range(256)]
    fresh_list = [bit_ends[0]] + [bit_ends[t] - bit_ends[t - 1] for t in range(1, 256)]
    min_fresh = min(fresh_list)
    state_bits = L - min_fresh
    if state_bits > 16:
        raise ValueError(f"state_bits={state_bits} exceeds uint16 seed")
    n_states = 1 << state_bits
    state_mask = n_states - 1
    cw_mask = (1 << L) - 1

    tbl = tbl_i8.astype(np.float64)
    scale_sigma = float(np.std(tbl))
    b256 = np.asarray(W_rot, dtype=np.float64).reshape(rows, K // 256, 256)
    rms = np.maximum(np.sqrt(np.mean(b256 * b256, axis=2, keepdims=True)), 1e-20)
    Xn = (b256 / (rms / scale_sigma)).reshape(-1, 256)
    B = Xn.shape[0]
    b_idx = np.arange(B)

    cost = np.zeros((B, n_states), dtype=np.float64)
    bp_prev = np.empty((256, B, n_states), dtype=np.uint16)
    bp_fresh = np.empty((256, B, n_states), dtype=np.uint8)
    st_arr = np.arange(n_states, dtype=np.int32)[:, None]

    for t in range(256):
        fb = fresh_list[t]
        nf = 1 << fb
        fr = np.arange(nf, dtype=np.int32)[None, :]
        # Forward transition from st with fresh fr -> cw, nxt
        cw_mat = ((st_arr << fb) | fr) & cw_mask
        nxt_mat = cw_mat & state_mask
        vals = tbl[cw_mat]  # [n_states, nf]
        # Accumulate into next states (note multiple st can map to same nxt when fb > min_fresh)
        new_cost = np.full((B, n_states), 1e30, dtype=np.float64)
        xt = Xn[:, t : t + 1]  # [B, 1]
        for f_val in range(nf):
            cands = cost + (xt - vals[:, f_val][None, :]) ** 2  # [B, n_states]
            nxts = nxt_mat[:, f_val]
            # Vectorized scatter-min per unique nxt
            for st_i in range(n_states):
                nx = int(nxts[st_i])
                cand_col = cands[:, st_i]
                better = cand_col < new_cost[:, nx]
                new_cost[:, nx] = np.where(better, cand_col, new_cost[:, nx])
                bp_prev[t, :, nx] = np.where(better, st_i, bp_prev[t, :, nx])
                bp_fresh[t, :, nx] = np.where(better, f_val, bp_fresh[t, :, nx])
        cost = new_cost

    st = np.argmin(cost, axis=1)
    fresh_seq = np.empty((B, 256), dtype=np.uint8)
    qs_i8 = np.empty((B, 256), dtype=np.int8)
    for t in range(255, -1, -1):
        fb = fresh_list[t]
        f_val = bp_fresh[t, b_idx, st].astype(np.int32)
        pst = bp_prev[t, b_idx, st].astype(np.int32)
        cw = ((pst << fb) | f_val) & cw_mask
        fresh_seq[:, t] = f_val.astype(np.uint8)
        qs_i8[:, t] = tbl_i8[cw]
        st = pst
    seeds = st.astype(np.uint16)

    # Pack variable fresh_list[t] bits MSB-first into total_bytes = 2 * n_hw per block
    total_bytes = 2 * n_hw
    packed = np.zeros((B, total_bytes), dtype=np.uint8)
    bit_pos = 0
    for t in range(256):
        fb = fresh_list[t]
        val = fresh_seq[:, t].astype(np.uint32)
        for bi in range(fb - 1, -1, -1):
            byte_i = bit_pos >> 3
            bit_in_byte = 7 - (bit_pos & 7)
            packed[:, byte_i] |= (((val >> bi) & 1) << bit_in_byte).astype(np.uint8)
            bit_pos += 1
    assert bit_pos == total_bytes * 8

    codes = packed.reshape(rows, (K // 256) * total_bytes)
    seeds_bm = np.ascontiguousarray(seeds.reshape(rows, K // 256).T, dtype=np.uint16)

    q_blk = qs_i8.astype(np.float64).reshape(rows, K // 256, 256)
    num = np.sum(b256 * q_blk, axis=2, keepdims=True)
    den = np.maximum(np.sum(q_blk * q_blk, axis=2, keepdims=True), 1e-20)
    scales = np.maximum(num / den, 1e-20).astype(np.float32)
    scales_bm = np.ascontiguousarray(scales[:, :, 0].T, dtype=np.float32)
    return codes, seeds_bm, scales_bm, qs_i8.reshape(rows, K)


def _unpack_general_rate_open256(
    codes: np.ndarray,
    seeds_bm: np.ndarray,
    tbl_i8: np.ndarray,
    L: int,
    rate_bits: float,
    K: int,
) -> np.ndarray:
    n_hw = int(round(rate_bits * 16))
    total_bytes = 2 * n_hw
    rows = codes.shape[0]
    n_blk = K // 256
    packed = codes.reshape(rows * n_blk, total_bytes)
    B = packed.shape[0]

    bit_ends = [((t + 1) * n_hw) >> 4 for t in range(256)]
    fresh_list = [bit_ends[0]] + [bit_ends[t] - bit_ends[t - 1] for t in range(1, 256)]
    min_fresh = min(fresh_list)
    state_bits = L - min_fresh
    state_mask = (1 << state_bits) - 1
    cw_mask = (1 << L) - 1

    st = seeds_bm.T.reshape(B).astype(np.int32) & state_mask
    out = np.empty((B, 256), dtype=np.int8)
    bit_pos = 0
    for t in range(256):
        fb = fresh_list[t]
        val = np.zeros(B, dtype=np.int32)
        for _ in range(fb):
            byte_i = bit_pos >> 3
            bit_in_byte = 7 - (bit_pos & 7)
            bit = (packed[:, byte_i] >> bit_in_byte) & 1
            val = (val << 1) | bit.astype(np.int32)
            bit_pos += 1
        cw = ((st << fb) | val) & cw_mask
        out[:, t] = tbl_i8[cw]
        st = cw & state_mask
    return out.reshape(rows, K)


def pack_trellis_open256(
    W_rot: np.ndarray,
    codebook: CodebookName = "mul1",
    L: int = 12,
    rate_bits: float = 4.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Encode H256-rotated weights into open256 trellis (codes, seeds, scales_f32, q_i8)."""
    tbl_i8 = build_trellis_table(codebook, L)
    if abs(rate_bits - 4.0) < 1e-9:
        return _viterbi_lsb_4bit(W_rot, tbl_i8, L, tail_biting=False)
    return _pack_general_rate_open256(W_rot, tbl_i8, L, rate_bits)


def unpack_trellis_open256(
    codes: np.ndarray,
    seeds: np.ndarray,
    scales: np.ndarray,
    codebook: CodebookName = "mul1",
    L: int = 12,
    rate_bits: float = 4.0,
    K: int | None = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Decode open256 trellis -> (q_i8 [N, K], deq_f64 [N, K])."""
    tbl_i8 = build_trellis_table(codebook, L)
    if abs(rate_bits - 4.0) < 1e-9:
        q_i8 = _unpack_lsb_4bit(codes, seeds, tbl_i8, L, tail_biting=False)
    else:
        if K is None:
            K = scales.shape[0] * 256
        q_i8 = _unpack_general_rate_open256(codes, seeds, tbl_i8, L, rate_bits, K)
    rows, K_out = q_i8.shape
    sc = scales.T[:, :, None].astype(np.float64)
    deq = (q_i8.astype(np.float64).reshape(rows, K_out // 256, 256) * sc).reshape(rows, K_out)
    return q_i8, deq


def pack_trellis_tb256(
    W_rot: np.ndarray, codebook: CodebookName = "mul1", L: int = 12
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Encode 4-bit tail-biting 256-weight trellis -> (codes, scales_f32, q_i8)."""
    tbl_i8 = build_trellis_table(codebook, L)
    codes, _, scales, q_i8 = _viterbi_lsb_4bit(W_rot, tbl_i8, L, tail_biting=True)
    return codes, scales, q_i8


def unpack_trellis_tb256(
    codes: np.ndarray, scales: np.ndarray, codebook: CodebookName = "mul1", L: int = 12
) -> Tuple[np.ndarray, np.ndarray]:
    """Decode 4-bit tail-biting 256-weight trellis -> (q_i8 [N, K], deq_f64 [N, K])."""
    tbl_i8 = build_trellis_table(codebook, L)
    q_i8 = _unpack_lsb_4bit(codes, None, tbl_i8, L, tail_biting=True)
    rows, K_out = q_i8.shape
    sc = scales.T[:, :, None].astype(np.float64)
    deq = (q_i8.astype(np.float64).reshape(rows, K_out // 256, 256) * sc).reshape(rows, K_out)
    return q_i8, deq
