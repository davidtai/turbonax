// SPDX-License-Identifier: Apache-2.0
//! Shared `#301` (`35d5dd3dabb5dcc3001371d6df5c957e33297681`) HINT4v2/5v2/6v2 level oracle,
//! independent `f64` `HalfBitsShiftLut.table()` cross-check, and `b256-plane` packer/decoder
//! for GPU parity gates.
//!
//! Regenerable verbatim on `main` (`35d5dd3dabb5dcc3001371d6df5c957e33297681`) via:
//!   python3 -c 'import numpy as np; from tools.quantize.formats.formula_lut import HINT_V2_TABLES;
//!   from tools.quantize.formats.block_lut import pack_codes_b256_plane, unpack_lut_moe;
//!   for b in (3,4,5,6):
//!     nc=1<<b; c=np.zeros((1,256,256),np.uint8); c[0,:,:nc]=np.arange(nc);
//!     q,_=unpack_lut_moe(pack_codes_b256_plane(c,b),np.repeat(np.arange(256,dtype=np.uint8)[:,None],16,1)[None],np.ones((1,256,1),np.float32),16,HINT_V2_TABLES[b].table(),b);
//!     open(f"tests/testdata/hint{b}v2_301_decode_packed.bin","wb").write(q[0,:,:nc].astype(np.int8).tobytes())'

const std = @import("std");
const nax_int8 = @import("turbonax_nax_int8");
pub const HintPromptFormat = nax_int8.HintPromptFormat;

pub const DECODER_301_HINT4_BYTES = @embedFile("testdata/hint4v2_301_decode_packed.bin");
pub const DECODER_301_HINT5_BYTES = @embedFile("testdata/hint5v2_301_decode_packed.bin");
pub const DECODER_301_HINT6_BYTES = @embedFile("testdata/hint6v2_301_decode_packed.bin");

pub const DECODER_301_HINT4_SHA256 = "0e7a84528fea7ce9a4a66a2f9001367d61b5b54fcf74aed8bb216321232f629e";
pub const DECODER_301_HINT5_SHA256 = "a50643c4eff5a3370f5ec71e71a6bb5d84c75056feb6d39565285c9edb389c49";
pub const DECODER_301_HINT6_SHA256 = "f1d4fe8d38b5f297f87ab8d6604bcb7e40060e5a5776946ec65fb16e0a86b8b5";

pub const DECODER_301_HINT4_I8: *const [4096]i8 = @ptrCast(DECODER_301_HINT4_BYTES);
pub const DECODER_301_HINT5_I8: *const [8192]i8 = @ptrCast(DECODER_301_HINT5_BYTES);
pub const DECODER_301_HINT6_I8: *const [16384]i8 = @ptrCast(DECODER_301_HINT6_BYTES);

pub const ALL_TRUNK_FMTS = [_]HintPromptFormat{
    .hint4v2_s16d16,
    .hint5v2_s16d16,
    .hint6v2_s16d16,
};

pub const WidthSpec = struct {
    fmt: HintPromptFormat,
    bits: u32,
    step: u16,
    off: u16,
    b_off: usize,
    dm_bp: usize,
    k_scale: f32,
    k_shift: f32,
    expected_neg_zeros: usize,
};

pub const WIDTH_SPECS = [3]WidthSpec{
    .{ .fmt = .hint4v2_s16d16, .bits = 4, .step = 384, .off = 192, .b_off = 13, .dm_bp = 18, .k_scale = 0x1.0f06b0p+14, .k_shift = 0x1.4a1c1ep+0, .expected_neg_zeros = 16 },
    .{ .fmt = .hint5v2_s16d16, .bits = 5, .step = 212, .off = 80, .b_off = 17, .dm_bp = 12, .k_scale = 0x1.7e9caap+13, .k_shift = 0x1.cfb9c8p-1, .expected_neg_zeros = 36 },
    .{ .fmt = .hint6v2_s16d16, .bits = 6, .step = 104, .off = 40, .b_off = 18, .dm_bp = 8, .k_scale = 0x1.7f7e50p+13, .k_shift = 0x1.4099bap-1, .expected_neg_zeros = 75 },
};

pub fn widthSpec(fmt: HintPromptFormat) WidthSpec {
    return switch (fmt) {
        .hint4v2_s16d16 => WIDTH_SPECS[0],
        .hint5v2_s16d16 => WIDTH_SPECS[1],
        .hint6v2_s16d16 => WIDTH_SPECS[2],
        .hint4l, .hint2v2_g8m5 => unreachable, // no trunk format
    };
}

pub fn numCodes(fmt: HintPromptFormat) usize {
    return @as(usize, 1) << @intCast(fmt.bits());
}

pub fn cpuHintLevelI8(fmt: HintPromptFormat, sel: usize, code: usize) i8 {
    return switch (fmt) {
        .hint4v2_s16d16 => DECODER_301_HINT4_I8[(sel & 0xFF) * 16 + (code & 0xF)],
        .hint5v2_s16d16 => DECODER_301_HINT5_I8[(sel & 0xFF) * 32 + (code & 0x1F)],
        .hint6v2_s16d16 => DECODER_301_HINT6_I8[(sel & 0xFF) * 64 + (code & 0x3F)],
        .hint4l, .hint2v2_g8m5 => unreachable, // no trunk format
    };
}

pub fn verifySha256Hex(bytes: []const u8, expected: []const u8) !void {
    var hasher = std.crypto.hash.sha2.Sha256.init(.{});
    hasher.update(bytes);
    var digest: [32]u8 = undefined;
    hasher.final(&digest);
    const got = std.fmt.bytesToHex(digest, .lower);
    try std.testing.expectEqualStrings(expected, &got);
}

/// Independent f64 port of `HalfBitsShiftLut.table()` (`tools/quantize/formats/formula_lut.py:90-104`
/// at `35d5dd3dabb5dcc3001371d6df5c957e33297681`), re-exported from the single shared oracle helper.
pub const cpuHalfBitsShiftTableF64 = @import("hint_v2_oracle_f64.zig").cpuHalfBitsShiftTableF64;

/// Write a single `B`-bit code at index `k` inside one row of `b256-plane` packed weights
/// (matching `#301` `tools/quantize/formats/block_lut.py::pack_codes_b256_plane`).
pub fn writePackedCode(fmt: HintPromptFormat, w_row: []u8, k: usize, code: u8) void {
    const blk = k / 256;
    const j = k % 256;
    const blk_bytes = fmt.facts().block_bytes;
    const blk_off = blk * blk_bytes;
    const lo_idx = blk_off + (j >> 1);
    const lo_nib: u8 = code & 0xF;
    if ((j & 1) == 0) {
        w_row[lo_idx] = (w_row[lo_idx] & 0xF0) | lo_nib;
    } else {
        w_row[lo_idx] = (w_row[lo_idx] & 0x0F) | (lo_nib << 4);
    }
    switch (fmt) {
        .hint4l, .hint2v2_g8m5 => unreachable, // no trunk format
        .hint4v2_s16d16 => {},
        .hint5v2_s16d16 => {
            const hi_idx = blk_off + 128 + (j >> 3);
            const bit_mask: u8 = @as(u8, 1) << @intCast(j & 7);
            if (((code >> 4) & 1) != 0) {
                w_row[hi_idx] |= bit_mask;
            } else {
                w_row[hi_idx] &= ~bit_mask;
            }
        },
        .hint6v2_s16d16 => {
            const sub = j >> 4;
            const l = j & 15;
            const byte_off = ((l >> 3) & 1) | (((l >> 2) & 1) << 1);
            const sh: u3 = @intCast((l & 3) * 2);
            const hi_idx = blk_off + 128 + sub * 4 + byte_off;
            w_row[hi_idx] = (w_row[hi_idx] & ~(@as(u8, 3) << sh)) | (((code >> 4) & 3) << sh);
        },
    }
}

/// Read a single `B`-bit code at index `k` inside one row of `b256-plane` packed weights.
pub fn readPackedCode(fmt: HintPromptFormat, w_row: []const u8, k: usize) u8 {
    const blk = k / 256;
    const j = k % 256;
    const blk_bytes = fmt.facts().block_bytes;
    const blk_off = blk * blk_bytes;
    const lo_byte = w_row[blk_off + (j >> 1)];
    const lo_nib: u8 = if ((j & 1) == 0) (lo_byte & 0xF) else (lo_byte >> 4);
    return switch (fmt) {
        .hint4l, .hint2v2_g8m5 => unreachable, // no trunk format
        .hint4v2_s16d16 => lo_nib,
        .hint5v2_s16d16 => lo_nib | (((w_row[blk_off + 128 + (j >> 3)] >> @intCast(j & 7)) & 1) << 4),
        .hint6v2_s16d16 => blk6: {
            const sub = j >> 4;
            const l = j & 15;
            const byte_off = ((l >> 3) & 1) | (((l >> 2) & 1) << 1);
            const sh: u3 = @intCast((l & 3) * 2);
            const hi2 = (w_row[blk_off + 128 + sub * 4 + byte_off] >> sh) & 3;
            break :blk6 lo_nib | (hi2 << 4);
        },
    };
}

/// Independent `#301` decode of row-major `[rows, K/16]` `m_scales` + `b256-plane` weights into `[rows, K] i8`.
pub fn decodePackedRowMajorToI8(
    fmt: HintPromptFormat,
    w_pack: []const u8,
    ms_rm: []const u8,
    rows: usize,
    k_dim: usize,
    dst_i8: []i8,
) void {
    const row_bytes: usize = fmt.weightBytesPerRow(@intCast(k_dim));
    const chunks16: usize = k_dim / 16;
    for (0..rows) |r| {
        const w_row = w_pack[r * row_bytes ..][0..row_bytes];
        const m_row = ms_rm[r * chunks16 ..][0..chunks16];
        const out_row = dst_i8[r * k_dim ..][0..k_dim];
        for (0..chunks16) |c| {
            const sel: usize = m_row[c];
            const k0 = c * 16;
            for (0..16) |j| {
                const code = readPackedCode(fmt, w_row, k0 + j);
                out_row[k0 + j] = cpuHintLevelI8(fmt, sel, code);
            }
        }
    }
}

/// Deterministically fill `w_pack` (`[rows, K*B/8]`) and `ms_rm` (`[rows, K/16]`), then
/// independently decode into `dst_i8` (`[rows, K]`).
pub fn fillAndDecodeRowMajor(
    fmt: HintPromptFormat,
    w_pack: []u8,
    ms_rm: []u8,
    rows: usize,
    k_dim: usize,
    dst_i8: []i8,
    seed: u64,
) void {
    var prng = std.Random.DefaultPrng.init(seed);
    const rnd = prng.random();
    rnd.bytes(w_pack);
    rnd.bytes(ms_rm);
    decodePackedRowMajorToI8(fmt, w_pack, ms_rm, rows, k_dim, dst_i8);
}

/// Fill every element of a row-major `[rows, k_dim]` matrix with one exact positive `#301`
/// constant level (`>= 16`) so `±2^20` cancelling-sum tests truly cancel to exact `0` before
/// adding small residuals.
pub fn fillUniformNonZeroRowMajor(
    fmt: HintPromptFormat,
    w_pack: []u8,
    ms_rm: []u8,
    rows: usize,
    k_dim: usize,
    dst_i8: []i8,
) i8 {
    const nc = numCodes(fmt);
    var pick_code: u8 = 0;
    var pick_val: i8 = 0;
    for (0..nc) |c| {
        const v = cpuHintLevelI8(fmt, 0, c);
        if (v >= 16) {
            pick_code = @intCast(c);
            pick_val = v;
            break;
        }
    }
    std.debug.assert(pick_val >= 16);
    @memset(w_pack, 0);
    @memset(ms_rm, 0);
    const row_bytes: usize = fmt.weightBytesPerRow(@intCast(k_dim));
    for (0..rows) |r| {
        const w_row = w_pack[r * row_bytes ..][0..row_bytes];
        for (0..k_dim) |k| writePackedCode(fmt, w_row, k, pick_code);
    }
    decodePackedRowMajorToI8(fmt, w_pack, ms_rm, rows, k_dim, dst_i8);
    return pick_val;
}
