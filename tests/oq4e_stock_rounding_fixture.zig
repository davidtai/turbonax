// SPDX-License-Identifier: Apache-2.0
//! Inputs and stock MLX 0.33.0 / oMLX `5c302a1f` reference values for `qwen4#146` stock-rounding
//! bit-exact parity tests across rows `{1, 2, 8, 16, 17, 64, 65, 512}`:
//!   - Exhaustive 65,536-entry GPU BF16 sigmoid tables (`hc_fused`, MLX F32->BF16, MLX BF16 steps)
//!   - PLE gate + 3 norms (`Qwen4ExpPLELayer`)
//!   - Full-attention Q/K norm + MRoPE + gate sigmoid (`pos` starts `65`, `18431`, `2^20 - 8`)
//!   - Index Q (`QsaPrepIdxQ`) and Index K (`QsaPoolKPrepWithTail`, `QsaPoolKPrep`, `QsaScoreDecode`)
//!   - HC prefill norm (`HcAffineQ8G64PrefillNorm`, `no_write` & `write`)
//!   - GDN output gate (`GdnNormGateUnified` BF16 / `Qwen4ExpRMSNormGated`)
//!
//! All inputs are generated deterministically via SplitMix64 mirrored identically in
//! `tools/gen_oq4e_stock_rounding_reference.py`, verified by the trailing u64 checksum.
//! Pure `std`, so `qwen4` can reuse it verbatim.

const std = @import("std");

pub const ROW_COUNTS = [_]usize{ 1, 2, 8, 16, 17, 64, 65, 512 };
pub const ROWS: usize = 512;
pub const SAMPLE_ROWS = [_]usize{ 0, 1, 16, 64, 511 };

pub const EPS: f32 = 1e-6;
pub const ROPE_THETA: f32 = 10_000_000.0;

pub const HC: usize = 4;
pub const H: usize = 2048;
pub const K: usize = HC * H; // 8192

pub const ATTN_HQ: usize = 16;
pub const ATTN_HKV: usize = 2;
pub const ATTN_HD: usize = 256;
pub const ATTN_ROT: usize = 64;
pub const POS_STARTS = [_]u32{ 65, 18431, (1 << 20) - 8 };

pub const IDX_NH: usize = 4;
pub const IDX_KVH: usize = 1;
pub const IDX_HD: usize = 128;
pub const IDX_C: usize = (IDX_NH + IDX_KVH) * IDX_HD; // 640
pub const IDX_ROT: usize = 64;
pub const IDX_RATIO: usize = 4;
pub const IDX_TAIL_LEN: usize = 3;
pub const IDX_TAIL_BLOCKS: usize = (IDX_TAIL_LEN + ROWS) / IDX_RATIO; // 128
pub const IDX_BLK_COUNT: usize = 512;

pub const GDN_HV: usize = 32;
pub const GDN_DV: usize = 128;

pub const SIGTAB_LEN: usize = 65536;

const data align(4) = @embedFile("data/oq4e_stock_rounding.bin").*;

const SIGTAB_OFF: usize = 0;
const SIGTAB_BYTES: usize = 3 * SIGTAB_LEN * 2;

const PLE_OFF: usize = SIGTAB_OFF + SIGTAB_BYTES;
const PLE_INV_ELEMS: usize = ROWS * HC;
const PLE_HASH_OFF: usize = PLE_OFF + 3 * PLE_INV_ELEMS * 4;
const PLE_SAMPLE_OFF: usize = PLE_HASH_OFF + ROW_COUNTS.len * 64;
const PLE_BYTES: usize = 3 * PLE_INV_ELEMS * 4 + ROW_COUNTS.len * 64 + SAMPLE_ROWS.len * 2 * K * 2;

const ATTN_OFF: usize = PLE_OFF + PLE_BYTES;
const ATTN_INVFREQ_ELEMS: usize = ATTN_ROT / 2;
const ATTN_INVQ_ELEMS: usize = ROWS * ATTN_HQ;
const ATTN_INVK_ELEMS: usize = ROWS * ATTN_HKV;
const ATTN_INVQ_OFF: usize = ATTN_OFF + ATTN_INVFREQ_ELEMS * 4;
const ATTN_INVK_OFF: usize = ATTN_INVQ_OFF + ATTN_INVQ_ELEMS * 4;
const ATTN_GATE_HASH_OFF: usize = ATTN_INVK_OFF + ATTN_INVK_ELEMS * 4;
const ATTN_QK_HASH_OFF: usize = ATTN_GATE_HASH_OFF + ROW_COUNTS.len * 32;
const ATTN_SAMPLE_OFF: usize = ATTN_QK_HASH_OFF + POS_STARTS.len * ROW_COUNTS.len * 64;
const ATTN_SAMPLE_STRIDE: usize = (ATTN_HQ + ATTN_HKV) * ATTN_HD * 2;
const ATTN_BYTES: usize =
    (ATTN_INVFREQ_ELEMS + ATTN_INVQ_ELEMS + ATTN_INVK_ELEMS) * 4 +
    ROW_COUNTS.len * 32 +
    POS_STARTS.len * ROW_COUNTS.len * 64 +
    POS_STARTS.len * 2 * ATTN_SAMPLE_STRIDE;

const IDX_OFF: usize = ATTN_OFF + ATTN_BYTES;
const IDX_IQ_INV_ELEMS: usize = ROWS * IDX_NH;
const IDX_IQ_HASH_OFF: usize = IDX_OFF + IDX_IQ_INV_ELEMS * 4;
const IDX_IQ_SAMPLE_N_OFF: usize = IDX_IQ_HASH_OFF + ROW_COUNTS.len * 96;
const IDX_IQ_SAMPLE_ELEMS: usize = IDX_NH * 17 * IDX_HD;
const IDX_IQ_SAMPLE_R0_OFF: usize = IDX_IQ_SAMPLE_N_OFF + IDX_IQ_SAMPLE_ELEMS * 2;
const IDX_IK_TAIL_INV_OFF: usize = IDX_IQ_SAMPLE_R0_OFF + IDX_IQ_SAMPLE_ELEMS * 2;
const IDX_IK_TAIL_N_OFF: usize = IDX_IK_TAIL_INV_OFF + IDX_TAIL_BLOCKS * 4;
const IDX_IK_TAIL_ELEMS: usize = IDX_TAIL_BLOCKS * IDX_HD;
const IDX_IK_TAIL_R0_OFF: usize = IDX_IK_TAIL_N_OFF + IDX_IK_TAIL_ELEMS * 2;
const IDX_IK_TAIL_R2048_OFF: usize = IDX_IK_TAIL_R0_OFF + IDX_IK_TAIL_ELEMS * 2;
const IDX_IK_BLK_INV_OFF: usize = IDX_IK_TAIL_R2048_OFF + IDX_IK_TAIL_ELEMS * 2;
const IDX_IK_BLK_HASH_OFF: usize = IDX_IK_BLK_INV_OFF + IDX_BLK_COUNT * 4;
const IDX_IK_BLK_SAMPLE_OFF: usize = IDX_IK_BLK_HASH_OFF + ROW_COUNTS.len * 64;
const IDX_IK_BLK_SAMPLE_ELEMS: usize = 17 * IDX_HD;
const IDX_BYTES: usize = (IDX_IK_BLK_SAMPLE_OFF + IDX_IK_BLK_SAMPLE_ELEMS * 2) - IDX_OFF;

const HC_OFF: usize = IDX_OFF + IDX_BYTES;
const HC_INV_ELEMS: usize = ROWS * HC;
const HC_HASH_OFF: usize = HC_OFF + 4 * HC_INV_ELEMS * 4;
const HC_SAMPLE_OFF: usize = HC_HASH_OFF + ROW_COUNTS.len * 160;
const HC_BYTES: usize = 4 * HC_INV_ELEMS * 4 + ROW_COUNTS.len * 160 + SAMPLE_ROWS.len * 2 * K * 2;

const GDN_OFF: usize = HC_OFF + HC_BYTES;
const GDN_INV_ELEMS: usize = ROWS * GDN_HV;
const GDN_HASH_OFF: usize = GDN_OFF + GDN_INV_ELEMS * 4;
const GDN_SAMPLE_OFF: usize = GDN_HASH_OFF + ROW_COUNTS.len * 32;
const GDN_ROW_ELEMS: usize = GDN_HV * GDN_DV;
const GDN_BYTES: usize = GDN_INV_ELEMS * 4 + ROW_COUNTS.len * 32 + SAMPLE_ROWS.len * GDN_ROW_ELEMS * 2;

comptime {
    std.debug.assert(data.len == GDN_OFF + GDN_BYTES + 8);
}

pub const inputs_sum: u64 = std.mem.readInt(u64, data[data.len - 8 ..], .little);

pub const sigtab = struct {
    /// GPU-recorded `bfloat(1.0f / (1.0f + metal::exp(-float(x))))` (stock HC prefill).
    pub const f32_once: *const [SIGTAB_LEN]u16 = sliceU16(SIGTAB_OFF, SIGTAB_LEN);
    /// GPU-recorded `mx.sigmoid(x.astype(f32)).astype(bf16)` (stock MLX F32 sigmoid rounded once).
    pub const f32_mlx: *const [SIGTAB_LEN]u16 = sliceU16(SIGTAB_OFF + SIGTAB_LEN * 2, SIGTAB_LEN);
    /// GPU-recorded `mx.sigmoid(x)` (stock MLX `Sigmoid<bfloat>` step-by-step).
    pub const bf16_steps: *const [SIGTAB_LEN]u16 = sliceU16(SIGTAB_OFF + 2 * SIGTAB_LEN * 2, SIGTAB_LEN);
};

pub const ple = struct {
    pub fn key(out: *[ROWS * K]u16) void {
        signed(1001, 4096, 0x1p-10, 0.0, out);
    }
    pub fn value(out: *[ROWS * H]u16) void {
        signed(1002, 4096, 0x1p-10, 0.0, out);
    }
    pub fn streamIn(out: *[ROWS * K]u16) void {
        signed(1003, 4096, 0x1p-10, 0.0, out);
    }
    pub fn normKeyDelta(out: *[K]u16) void {
        signed(1004, 1024, 0x1p-11, 0.0, out);
    }
    pub fn normQueryDelta(out: *[K]u16) void {
        signed(1005, 1024, 0x1p-11, 0.0, out);
    }
    pub fn normConvDelta(out: *[K]u16) void {
        signed(1006, 1024, 0x1p-11, 0.0, out);
    }

    pub const inv_key: *const [PLE_INV_ELEMS]f32 = sliceF32(PLE_OFF, PLE_INV_ELEMS);
    pub const inv_query: *const [PLE_INV_ELEMS]f32 = sliceF32(PLE_OFF + PLE_INV_ELEMS * 4, PLE_INV_ELEMS);
    pub const inv_conv: *const [PLE_INV_ELEMS]f32 = sliceF32(PLE_OFF + 2 * PLE_INV_ELEMS * 4, PLE_INV_ELEMS);

    pub fn gvSha256(row_idx: usize) *const [32]u8 {
        return data[PLE_HASH_OFF + row_idx * 64 ..][0..32];
    }
    pub fn gvnSha256(row_idx: usize) *const [32]u8 {
        return data[PLE_HASH_OFF + row_idx * 64 + 32 ..][0..32];
    }
    pub fn gvSample(sample_idx: usize) *const [K]u16 {
        return runtimeU16(PLE_SAMPLE_OFF + sample_idx * 2 * K * 2, K);
    }
    pub fn gvnSample(sample_idx: usize) *const [K]u16 {
        return runtimeU16(PLE_SAMPLE_OFF + (sample_idx * 2 + 1) * K * 2, K);
    }
};

pub const attn = struct {
    pub fn qProj(out: *[ROWS * ATTN_HQ * 2 * ATTN_HD]u16) void {
        signed(2001, 4096, 0x1p-10, 0.0, out);
    }
    pub fn kProj(out: *[ROWS * ATTN_HKV * ATTN_HD]u16) void {
        signed(2002, 4096, 0x1p-10, 0.0, out);
    }
    pub fn vProj(out: *[ROWS * ATTN_HKV * ATTN_HD]u16) void {
        signed(2003, 4096, 0x1p-10, 0.0, out);
    }
    pub fn qNormDelta(out: *[ATTN_HD]u16) void {
        signed(2004, 1024, 0x1p-11, 0.0, out);
    }
    pub fn kNormDelta(out: *[ATTN_HD]u16) void {
        signed(2005, 1024, 0x1p-11, 0.0, out);
    }
    pub fn qScaleF32(out: *[ATTN_HD]f32) void {
        var delta: [ATTN_HD]u16 = undefined;
        qNormDelta(&delta);
        for (delta, 0..) |v, i| out[i] = 1.0 + toF32(v);
    }
    pub fn kScaleF32(out: *[ATTN_HD]f32) void {
        var delta: [ATTN_HD]u16 = undefined;
        kNormDelta(&delta);
        for (delta, 0..) |v, i| out[i] = 1.0 + toF32(v);
    }
    /// Stock `attn.rotary_emb.inv_freq` recorded directly from MLX 0.33.0 / oMLX `5c302a1f`.
    pub const inv_freq: *const [ATTN_INVFREQ_ELEMS]f32 = sliceF32(ATTN_OFF, ATTN_INVFREQ_ELEMS);
    pub fn invFreq(out: *[ATTN_ROT / 2]f32) void {
        @memcpy(out, inv_freq);
    }

    pub const inv_q: *const [ATTN_INVQ_ELEMS]f32 = sliceF32(ATTN_INVQ_OFF, ATTN_INVQ_ELEMS);
    pub const inv_k: *const [ATTN_INVK_ELEMS]f32 = sliceF32(ATTN_INVK_OFF, ATTN_INVK_ELEMS);

    pub fn gateSigSha256(row_idx: usize) *const [32]u8 {
        return data[ATTN_GATE_HASH_OFF + row_idx * 32 ..][0..32];
    }
    pub fn queriesSha256(pos_idx: usize, row_idx: usize) *const [32]u8 {
        const off = ATTN_QK_HASH_OFF + (pos_idx * ROW_COUNTS.len + row_idx) * 64;
        return data[off..][0..32];
    }
    pub fn keysSha256(pos_idx: usize, row_idx: usize) *const [32]u8 {
        const off = ATTN_QK_HASH_OFF + (pos_idx * ROW_COUNTS.len + row_idx) * 64 + 32;
        return data[off..][0..32];
    }
    /// Sample row `sample_idx in {0 (row 0), 1 (row 16)}` for regime `pos_idx`.
    pub fn queriesSample(pos_idx: usize, sample_idx: usize) *const [ATTN_HQ * ATTN_HD]u16 {
        const off = ATTN_SAMPLE_OFF + (pos_idx * 2 + sample_idx) * ATTN_SAMPLE_STRIDE;
        return runtimeU16(off, ATTN_HQ * ATTN_HD);
    }
    pub fn keysSample(pos_idx: usize, sample_idx: usize) *const [ATTN_HKV * ATTN_HD]u16 {
        const off = ATTN_SAMPLE_OFF + (pos_idx * 2 + sample_idx) * ATTN_SAMPLE_STRIDE + ATTN_HQ * ATTN_HD * 2;
        return runtimeU16(off, ATTN_HKV * ATTN_HD);
    }
};

pub const indexer = struct {
    pub fn qk(out: *[ROWS * IDX_C]u16) void {
        signed(3001, 4096, 0x1p-10, 0.0, out);
    }
    pub fn idxQNormDelta(out: *[IDX_HD]u16) void {
        signed(3002, 1024, 0x1p-11, 0.0, out);
    }
    pub fn rawTail(out: *[IDX_TAIL_LEN * IDX_HD]u16) void {
        signed(3010, 4096, 0x1p-10, 0.0, out);
    }
    pub fn kRaw(out: *[ROWS * IDX_HD]u16) void {
        signed(3011, 4096, 0x1p-10, 0.0, out);
    }
    pub fn idxKNormDelta(out: *[IDX_HD]u16) void {
        signed(3012, 1024, 0x1p-11, 0.0, out);
    }
    pub fn kBlksRaw(out: *[IDX_BLK_COUNT * IDX_RATIO * IDX_HD]u16) void {
        signed(3013, 4096, 0x1p-10, 0.0, out);
    }

    pub const inv_iq: *const [IDX_IQ_INV_ELEMS]f32 = sliceF32(IDX_OFF, IDX_IQ_INV_ELEMS);
    pub fn iqNormedSha256(row_idx: usize) *const [32]u8 {
        return data[IDX_IQ_HASH_OFF + row_idx * 96 ..][0..32];
    }
    pub fn iqRot0Sha256(row_idx: usize) *const [32]u8 {
        return data[IDX_IQ_HASH_OFF + row_idx * 96 + 32 ..][0..32];
    }
    pub fn iqRot2048Sha256(row_idx: usize) *const [32]u8 {
        return data[IDX_IQ_HASH_OFF + row_idx * 96 + 64 ..][0..32];
    }
    pub const iq_normed_head17: *const [IDX_IQ_SAMPLE_ELEMS]u16 = sliceU16(IDX_IQ_SAMPLE_N_OFF, IDX_IQ_SAMPLE_ELEMS);
    pub const iq_rot0_head17: *const [IDX_IQ_SAMPLE_ELEMS]u16 = sliceU16(IDX_IQ_SAMPLE_R0_OFF, IDX_IQ_SAMPLE_ELEMS);

    pub const inv_ik_tail: *const [IDX_TAIL_BLOCKS]f32 = sliceF32(IDX_IK_TAIL_INV_OFF, IDX_TAIL_BLOCKS);
    pub const ik_tail_normed: *const [IDX_IK_TAIL_ELEMS]u16 = sliceU16(IDX_IK_TAIL_N_OFF, IDX_IK_TAIL_ELEMS);
    pub const ik_tail_rot0: *const [IDX_IK_TAIL_ELEMS]u16 = sliceU16(IDX_IK_TAIL_R0_OFF, IDX_IK_TAIL_ELEMS);
    pub const ik_tail_rot2048: *const [IDX_IK_TAIL_ELEMS]u16 = sliceU16(IDX_IK_TAIL_R2048_OFF, IDX_IK_TAIL_ELEMS);

    pub const inv_ik_blks: *const [IDX_BLK_COUNT]f32 = sliceF32(IDX_IK_BLK_INV_OFF, IDX_BLK_COUNT);
    pub fn ikBlksNormedSha256(row_idx: usize) *const [32]u8 {
        return data[IDX_IK_BLK_HASH_OFF + row_idx * 64 ..][0..32];
    }
    pub fn ikBlksRot0Sha256(row_idx: usize) *const [32]u8 {
        return data[IDX_IK_BLK_HASH_OFF + row_idx * 64 + 32 ..][0..32];
    }
    pub const ik_blks_normed_head17: *const [IDX_IK_BLK_SAMPLE_ELEMS]u16 = sliceU16(IDX_IK_BLK_SAMPLE_OFF, IDX_IK_BLK_SAMPLE_ELEMS);
};

pub const hc = struct {
    pub fn hIn(out: *[ROWS * K]u16) void {
        signed(4001, 4096, 0x1p-10, 0.0, out);
    }
    pub fn normWDelta(out: *[K]u16) void {
        signed(4002, 1024, 0x1p-11, 0.0, out);
    }
    pub fn prevOut(out: *[ROWS * H]u16) void {
        signed(4003, 4096, 0x1p-10, 0.0, out);
    }
    pub fn prevInj(out: *[ROWS * HC]u16) void {
        signed(4004, 2048, 0x1p-10, 0.0, out);
    }

    /// Stock `Qwen4ExpRMSNorm` (`mx.fast.rms_norm`, 512x4).
    pub const inv_canon_nw: *const [HC_INV_ELEMS]f32 = sliceF32(HC_OFF, HC_INV_ELEMS);
    pub const inv_canon_w: *const [HC_INV_ELEMS]f32 = sliceF32(HC_OFF + HC_INV_ELEMS * 4, HC_INV_ELEMS);
    /// Stock oMLX `hc_fused._kernel_norm(..., precise=True)` (256x8 strided).
    pub const inv_fused_nw: *const [HC_INV_ELEMS]f32 = sliceF32(HC_OFF + 2 * HC_INV_ELEMS * 4, HC_INV_ELEMS);
    pub const inv_fused_w: *const [HC_INV_ELEMS]f32 = sliceF32(HC_OFF + 3 * HC_INV_ELEMS * 4, HC_INV_ELEMS);

    pub fn hNextSha256(row_idx: usize) *const [32]u8 {
        return data[HC_HASH_OFF + row_idx * 160 ..][0..32];
    }
    pub fn canonNwSha256(row_idx: usize) *const [32]u8 {
        return data[HC_HASH_OFF + row_idx * 160 + 32 ..][0..32];
    }
    pub fn canonWSha256(row_idx: usize) *const [32]u8 {
        return data[HC_HASH_OFF + row_idx * 160 + 64 ..][0..32];
    }
    pub fn fusedNwSha256(row_idx: usize) *const [32]u8 {
        return data[HC_HASH_OFF + row_idx * 160 + 96 ..][0..32];
    }
    pub fn fusedWSha256(row_idx: usize) *const [32]u8 {
        return data[HC_HASH_OFF + row_idx * 160 + 128 ..][0..32];
    }
    pub fn canonNwSample(sample_idx: usize) *const [K]u16 {
        return runtimeU16(HC_SAMPLE_OFF + sample_idx * 2 * K * 2, K);
    }
    pub fn fusedNwSample(sample_idx: usize) *const [K]u16 {
        return runtimeU16(HC_SAMPLE_OFF + (sample_idx * 2 + 1) * K * 2, K);
    }
};

pub const gdn = struct {
    pub fn yIn(out: *[ROWS * GDN_ROW_ELEMS]u16) void {
        signed(5001, 4096, 0x1p-10, 0.0, out);
    }
    pub fn zIn(out: *[ROWS * GDN_ROW_ELEMS]u16) void {
        signed(5002, 4096, 0x1p-8, 0.0, out);
    }
    pub fn normW(out: *[GDN_DV]u16) void {
        signed(5003, 1024, 0x1p-10, 1.0, out);
    }

    pub const inv: *const [GDN_INV_ELEMS]f32 = sliceF32(GDN_OFF, GDN_INV_ELEMS);
    pub fn outSha256(row_idx: usize) *const [32]u8 {
        return data[GDN_HASH_OFF + row_idx * 32 ..][0..32];
    }
    pub fn outSample(sample_idx: usize) *const [GDN_ROW_ELEMS]u16 {
        return runtimeU16(GDN_SAMPLE_OFF + sample_idx * GDN_ROW_ELEMS * 2, GDN_ROW_ELEMS);
    }
};

pub fn differing(got: []const u16, want: []const u16) usize {
    std.debug.assert(got.len == want.len);
    var n: usize = 0;
    for (got, want) |a, b| n += @intFromBool(a != b);
    return n;
}

pub fn sha256U16(slice: []const u16) [32]u8 {
    var out: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(std.mem.sliceAsBytes(slice), &out, .{});
    return out;
}

pub fn roundedPlusOne(delta: []const u16, out: []u16) void {
    std.debug.assert(delta.len == out.len);
    for (delta, out) |d, *o| o.* = bf16(1.0 + toF32(d));
}

pub fn toF32(v: u16) f32 {
    return @bitCast(@as(u32, v) << 16);
}

pub fn bf16(v: f32) u16 {
    const b: u32 = @bitCast(v);
    return @truncate((b + 0x7FFF + ((b >> 16) & 1)) >> 16);
}

fn sliceU16(comptime byte_off: usize, comptime n: usize) *const [n]u16 {
    return @ptrCast(@alignCast(data[byte_off..][0 .. n * 2]));
}

fn runtimeU16(byte_off: usize, comptime n: usize) *const [n]u16 {
    return @ptrCast(@alignCast(data[byte_off..][0 .. n * 2]));
}

fn sliceF32(comptime byte_off: usize, comptime n: usize) *const [n]f32 {
    return @ptrCast(@alignCast(data[byte_off..][0 .. n * 4]));
}

fn rand(seed: u64, i: usize) u64 {
    var z = ((seed << 32) + i) +% 0x9E3779B97F4A7C15;
    z = (z ^ (z >> 30)) *% 0xBF58476D1CE4E5B9;
    z = (z ^ (z >> 27)) *% 0x94D049BB133111EB;
    return z ^ (z >> 31);
}

fn signed(seed: u64, comptime span: i64, unit: f32, bias: f32, out: []u16) void {
    for (out, 0..) |*v, i| {
        const r: i64 = @intCast(rand(seed, i) % @as(u64, span));
        v.* = bf16(@as(f32, @floatFromInt(r - span / 2)) * unit + bias);
    }
}
