// SPDX-License-Identifier: Apache-2.0
//! GPU 0-ULP Parity, Exact Level Pin, One-Level Mutant, Reduction-Order, and Prewarm Gate
//! for HINT4v2 / HINT5v2 / HINT6v2 Scale+Shift Prompt Expert Kernels (`M = 17..63488`):
//!   - `hint4v2_s16d16` (`halfbits-s384-o192-ns16-nd16-b13-d18-abs`, 4.625 bpw, `u8` `[E, N, K/16]`)
//!   - `hint5v2_s16d16` (`b256-plane` 4+1, 5.625 bpw, `u8` `[E, N, K*5/8]` + `[E, N, K/16]`)
//!   - `hint6v2_s16d16` (`b256-plane` 4+2, 6.625 bpw, `u8` `[E, N, K*6/8]` + `[E, N, K/16]`)
//!
//! All level tables are pinned directly against the quantizer's packed decoder (`#301`
//! `tools/quantize/hint_v2.py::decode_packed`, embedded in `tests/testdata/hint{4,5,6}v2_301_decode_packed.bin`).
//!
//! Covers all 9 served prompt expert graphs per width:
//!   1. Hybrid W{4,5,6}A16 BF16 (`M = 17..511`, `E = 256, K = 2048, INTER = 512, TOPK = 8`):
//!        Cold S1, Hot S1, Cold S2, Hot S2 -> 0-ULP vs independent direct-`int8` Metal reference
//!        consuming `#301`-decoded `w_ref_i8`, PLUS independent CPU `f64` matmul oracle.
//!   2. Inline Coop B256 NAX INT8 (`M = 512..7168`, `K = 2048, INTER = 512, TOPK = 8`):
//!        Stage-1 (`ko32_f2` `512..2048`, `ko64_f1` `2049..5120`) -> 0-ULP vs `encodeMoeCoopStage1DirectB256`
//!        Stage-2 DET5 (`bm32` `512..1004`, `bm64` `1005..7168`) -> 0-ULP vs `encodeMoeCoopStage2Det5B256`
//!   3. Large-Prefill UnpackG16 -> INT8 (`S1: 5121..63488`, `S2: 7169..63488`, `cosched40` persistent stride + tail).
//!   4. GPU exact level pin across ALL 4096 / 8192 / 16384 `(sel, code)` pairs on all 7 prompt cores,
//!      shown red with a single-level mutant (`sel=255, code={7,15,31}` `-1`) and a selector-bit swap mutant.
//!   5. Cancelling-sum inputs (`second half = -first half`) + all-`-0.0` signed-zero canonicalization
//!      (`+0.0` `0x0000`) + S2 reduction-order parity matching HINT4L across every prompt stage.
//!   6. Zero-late-compile prewarm (`prewarmHintPrompt`: 9 distinct PSOs per width, `rt_jit == 0`).

const std = @import("std");
const qs = @import("quicksilver");
const qmlx = @import("quickmlx");
const nax_int8 = @import("turbonax_nax_int8");
const hyb = nax_int8.hint4l_moe_hybrid;
const coop = nax_int8.moe_coop_b256;
const route = nax_int8.moe_route_gate;
const harness = @import("gpu_gate_harness.zig");

const v1_mpp_src = @embedFile("v1_mpp_metal");

const f32ToBf16Bits = harness.f32ToBf16Bits;
const bf16BitsToF32 = harness.bf16BitsToF32;
const splitmix64 = harness.splitmix64;

const E_FULL: usize = 256;
const K_DIM: usize = coop.K_DIM; // 2048
const INTER: usize = coop.INTER_DIM; // 512
const S1_N: usize = hyb.S1_N; // 1024
const S2_N: usize = hyb.S2_N; // 2048
const TOPK: usize = coop.TOPK; // 8
const S1_NB: usize = hyb.S1_NB; // 8
const S2_NB: usize = hyb.S2_NB; // 2
const S2_MAX_OVF: usize = coop.S2_MAX_OVF; // 262144

fn isNaxMetal(ctx: *qs.Context) bool {
    return ctx.dev.vt.kind == .metal and ctx.dev.info.supportsNax();
}

// ── Quantizer `#301` (`35d5dd3dabb5dcc3001371d6df5c957e33297681` / `101c56a3` HINT2) Golden Level Tables ──
// Regenerable verbatim on `main` (`35d5dd3dabb5dcc3001371d6df5c957e33297681`) for b in (3,4,5,6) via:
//   python3 -c 'import numpy as np; from tools.quantize.formats.formula_lut import HINT_V2_TABLES;
//   from tools.quantize.formats.block_lut import pack_codes_b256_plane, unpack_lut_moe;
//   for b in (3,4,5,6):
//     nc=1<<b; c=np.zeros((1,256,256),np.uint8); c[0,:,:nc]=np.arange(nc);
//     q,_=unpack_lut_moe(pack_codes_b256_plane(c,b),np.repeat(np.arange(256,dtype=np.uint8)[:,None],16,1)[None],np.ones((1,256,1),np.float32),16,HINT_V2_TABLES[b].table(),b);
//     open(f"tests/testdata/hint{b}v2_301_decode_packed.bin","wb").write(q[0,:,:nc].astype(np.int8).tobytes())'
// and for HINT2 (`b=2, G8, 4s x 8d`, `101c56a3`) via `HINT2V2_TABLE.table().astype(np.int8).tobytes()`.

const DECODER_301_HINT2_BYTES = @embedFile("testdata/hint2v2_301_decode_packed.bin");
const DECODER_301_HINT3_BYTES = @embedFile("testdata/hint3v2_301_decode_packed.bin");
const DECODER_301_HINT4_BYTES = @embedFile("testdata/hint4v2_301_decode_packed.bin");
const DECODER_301_HINT5_BYTES = @embedFile("testdata/hint5v2_301_decode_packed.bin");
const DECODER_301_HINT6_BYTES = @embedFile("testdata/hint6v2_301_decode_packed.bin");

// Real `#301` (`101c56a3`, merged in `main e0f2f941`) packed bytes golden for HINT2 (`E=1, N=2, K=512`,
// 4 blocks = 128 G8 groups, all 128 `(sel, code)` pairs, odd 20B block & 40B row strides):
//   `[0..256)` = `pack_codes_b256_plane`, `[256..336)` = `pack_mscales_g8_m5`, `[336..1360)` = `decode_packed` int8.
// Fed raw to GPU `UnpackG16` without using the test packer. Regenerable verbatim at `101c56a3` / `main` via:
//   python3 -c 'import numpy as np; from tools.quantize.formats.formula_lut import HINT_V2_TABLES;
//   from tools.quantize.formats.block_lut import pack_codes_b256_plane, pack_mscales_g8_m5;
//   from tools.quantize.hint_v2 import decode_packed;
//   g=np.arange(64,dtype=np.uint8); r=np.arange(2,dtype=np.uint8)[:,None]; s=((r*19+g*7+3)&31)[None];
//   c=(((np.arange(8,dtype=np.uint8)+g[:,None]+r[:,None,0:1]*3)&3).reshape(2,512))[None];
//   w=pack_codes_b256_plane(c,2); m=pack_mscales_g8_m5(s);
//   q=decode_packed(w,m,HINT_V2_TABLES[2].table(),2,stacked=True);
//   open("tests/testdata/hint2v2_301_packed_golden.bin","wb").write(w.tobytes()+m.tobytes()+q.astype(np.int8).tobytes())'
const PACKED_301_HINT2_BYTES = @embedFile("testdata/hint2v2_301_packed_golden.bin");
const PACKED_301_HINT2_SHA256 = "e945d5985989ac1e873aed97edcf3a9f7968a003e1bbfaeafc091343bc3cd7e3";

const DECODER_301_HINT2_SHA256 = "e69cecb6748a8ff712b2b0082796c9d27fe0e279f5e1baf8e787066a50cac90f";
const DECODER_301_HINT3_SHA256 = "3f50b2d71d453c717425d89ba359994a26c35f06d37eb0a9af24d373fd011cd5";
const DECODER_301_HINT4_SHA256 = "0e7a84528fea7ce9a4a66a2f9001367d61b5b54fcf74aed8bb216321232f629e";
const DECODER_301_HINT5_SHA256 = "a50643c4eff5a3370f5ec71e71a6bb5d84c75056feb6d39565285c9edb389c49";
const DECODER_301_HINT6_SHA256 = "f1d4fe8d38b5f297f87ab8d6604bcb7e40060e5a5776946ec65fb16e0a86b8b5";

const DECODER_301_HINT2_I8: *const [128]i8 = @ptrCast(DECODER_301_HINT2_BYTES);
const DECODER_301_HINT3_I8: *const [2048]i8 = @ptrCast(DECODER_301_HINT3_BYTES);
const DECODER_301_HINT4_I8: *const [4096]i8 = @ptrCast(DECODER_301_HINT4_BYTES);
const DECODER_301_HINT5_I8: *const [8192]i8 = @ptrCast(DECODER_301_HINT5_BYTES);
const DECODER_301_HINT6_I8: *const [16384]i8 = @ptrCast(DECODER_301_HINT6_BYTES);

const ALL_V2_PROMPT_FMTS = [_]hyb.HintPromptFormat{
    .hint2v2_g8m5,
    .hint4v2_s16d16,
    .hint5v2_s16d16,
    .hint6v2_s16d16,
    .hint3v2_s16d16,
};

const H4L_LUT_G16 = [256]f64{
    -36,  -27, -21, -16, -12, -9,  -5,  -2, 2, 5,  9,  12, 16, 21, 27, 36,
    -42,  -32, -25, -19, -14, -10, -6,  -2, 2, 6,  10, 14, 19, 25, 32, 42,
    -48,  -36, -28, -22, -16, -11, -7,  -2, 2, 7,  11, 16, 22, 28, 36, 48,
    -54,  -41, -32, -25, -19, -13, -8,  -3, 3, 8,  13, 19, 25, 32, 41, 54,
    -60,  -45, -35, -28, -21, -14, -9,  -3, 3, 9,  14, 21, 28, 35, 45, 60,
    -66,  -50, -39, -30, -23, -16, -9,  -3, 3, 9,  16, 23, 30, 39, 50, 66,
    -72,  -55, -43, -33, -25, -17, -10, -3, 3, 10, 17, 25, 33, 43, 55, 72,
    -78,  -59, -46, -36, -27, -19, -11, -4, 4, 11, 19, 27, 36, 46, 59, 78,
    -83,  -64, -50, -39, -29, -20, -12, -4, 4, 12, 20, 29, 39, 50, 64, 83,
    -90,  -68, -54, -42, -31, -22, -13, -4, 4, 13, 22, 31, 42, 54, 68, 90,
    -100, -71, -57, -44, -33, -23, -14, -5, 5, 14, 23, 33, 44, 57, 71, 100,
    -94,  -78, -61, -47, -35, -25, -15, -5, 5, 15, 25, 35, 47, 61, 78, 94,
    -110, -76, -64, -50, -37, -26, -15, -5, 5, 15, 26, 37, 50, 64, 76, 110,
    -104, -84, -68, -53, -40, -28, -16, -5, 5, 16, 28, 40, 53, 68, 84, 104,
    -117, -88, -73, -56, -42, -29, -17, -6, 6, 17, 29, 42, 56, 73, 88, 117,
    -127, -91, -75, -58, -44, -31, -18, -6, 6, 18, 31, 44, 58, 75, 91, 127,
};

fn numCodes(fmt: hyb.HintPromptFormat) usize {
    return @as(usize, 1) << @intCast(fmt.bits());
}

fn numSels(fmt: hyb.HintPromptFormat) usize {
    return switch (fmt) {
        .hint2v2_g8m5 => 32,
        .hint4l => 16,
        .hint3v2_s16d16, .hint4v2_s16d16, .hint5v2_s16d16, .hint6v2_s16d16 => 256,
    };
}

fn numPairs(fmt: hyb.HintPromptFormat) usize {
    return numSels(fmt) * numCodes(fmt);
}

fn msLastDim(fmt: hyb.HintPromptFormat, k_dim: usize) usize {
    return fmt.msLastDim(@intCast(k_dim));
}

fn cpuHintLevelI8(fmt: hyb.HintPromptFormat, sel: usize, code: usize) i8 {
    return switch (fmt) {
        .hint4l => @intFromFloat(H4L_LUT_G16[(sel & 0xF) * 16 + (code & 0xF)]),
        .hint2v2_g8m5 => DECODER_301_HINT2_I8[(sel & 0x1F) * 4 + (code & 0x3)],
        .hint4v2_s16d16 => DECODER_301_HINT4_I8[(sel & 0xFF) * 16 + (code & 0xF)],
        .hint5v2_s16d16 => DECODER_301_HINT5_I8[(sel & 0xFF) * 32 + (code & 0x1F)],
        .hint6v2_s16d16 => DECODER_301_HINT6_I8[(sel & 0xFF) * 64 + (code & 0x3F)],
        .hint3v2_s16d16 => DECODER_301_HINT3_I8[(sel & 0xFF) * 8 + (code & 0x7)],
    };
}

/// Byte and shift of weight `j` (0..255) in a pair-interleaved 2-bit plane
/// (`tools/quantize/formats/block_lut.py:250-273`): the HINT3 low plane and the HINT6 high plane.
fn pairInterleaved2b(j: usize) struct { byte: usize, sh: u3 } {
    const l = j & 15;
    return .{ .byte = (j >> 4) * 4 + (((l >> 3) & 1) | (((l >> 2) & 1) << 1)), .sh = @intCast((l & 3) * 2) };
}

fn cpuHintLevelF64(fmt: hyb.HintPromptFormat, sel: usize, code: usize) f64 {
    return @floatFromInt(cpuHintLevelI8(fmt, sel, code));
}

fn writePackedMScale(fmt: hyb.HintPromptFormat, ms_row: []u8, k: usize, sel: u8) void {
    switch (fmt) {
        .hint2v2_g8m5 => {
            const blk = k / 256;
            const g8 = (k % 256) / 8;
            const blk_off = blk * 20;
            const sub = g8 >> 1;
            const lo_nib: u8 = sel & 0xF;
            if ((g8 & 1) == 0) {
                ms_row[blk_off + sub] = (ms_row[blk_off + sub] & 0xF0) | lo_nib;
            } else {
                ms_row[blk_off + sub] = (ms_row[blk_off + sub] & 0x0F) | (lo_nib << 4);
            }
            const hi_idx = blk_off + 16 + (g8 >> 3);
            const bit_mask: u8 = @as(u8, 1) << @intCast(g8 & 7);
            if (((sel >> 4) & 1) != 0) {
                ms_row[hi_idx] |= bit_mask;
            } else {
                ms_row[hi_idx] &= ~bit_mask;
            }
        },
        .hint3v2_s16d16, .hint4v2_s16d16, .hint5v2_s16d16, .hint6v2_s16d16 => {
            ms_row[k / 16] = sel;
        },
        .hint4l => unreachable,
    }
}

fn readPackedMScale(fmt: hyb.HintPromptFormat, ms_row: []const u8, k: usize) usize {
    return switch (fmt) {
        .hint2v2_g8m5 => blk2: {
            const blk = k / 256;
            const g8 = (k % 256) / 8;
            const blk_off = blk * 20;
            const sub = g8 >> 1;
            const lo_byte = ms_row[blk_off + sub];
            const lo_nib: u8 = if ((g8 & 1) == 0) (lo_byte & 0xF) else (lo_byte >> 4);
            const hi_bit: u8 = (ms_row[blk_off + 16 + (g8 >> 3)] >> @intCast(g8 & 7)) & 1;
            break :blk2 @as(usize, lo_nib | (hi_bit << 4));
        },
        .hint3v2_s16d16, .hint4v2_s16d16, .hint5v2_s16d16, .hint6v2_s16d16 => ms_row[k / 16],
        .hint4l => unreachable,
    };
}

/// Write a single `B`-bit code at index `k` inside one row of `b256-plane` packed weights
/// (matching `#301` `tools/quantize/formats/block_lut.py::pack_codes_b256_plane`).
fn writePackedCode(fmt: hyb.HintPromptFormat, w_row: []u8, k: usize, code: u8) void {
    const blk = k / 256;
    const j = k % 256;
    const blk_bytes = hyb.hintFormatFacts(fmt).block_bytes;
    const blk_off = blk * blk_bytes;
    if (fmt == .hint2v2_g8m5) {
        const sub = j >> 4;
        const l = j & 15;
        const byte_off = ((l >> 3) & 1) | (((l >> 2) & 1) << 1);
        const sh: u3 = @intCast((l & 3) * 2);
        const idx = blk_off + sub * 4 + byte_off;
        w_row[idx] = (w_row[idx] & ~(@as(u8, 3) << sh)) | ((code & 3) << sh);
        return;
    }
    if (fmt == .hint3v2_s16d16) {
        const lo = pairInterleaved2b(j);
        const lo2_idx = blk_off + lo.byte;
        w_row[lo2_idx] = (w_row[lo2_idx] & ~(@as(u8, 3) << lo.sh)) | ((code & 3) << lo.sh);
        const sign_idx = blk_off + 64 + (j >> 3);
        const sign_sh: u3 = @intCast(j & 7);
        w_row[sign_idx] = (w_row[sign_idx] & ~(@as(u8, 1) << sign_sh)) | (((code >> 2) & 1) << sign_sh);
        return;
    }
    const lo_idx = blk_off + (j >> 1);
    const lo_nib: u8 = code & 0xF;
    if ((j & 1) == 0) {
        w_row[lo_idx] = (w_row[lo_idx] & 0xF0) | lo_nib;
    } else {
        w_row[lo_idx] = (w_row[lo_idx] & 0x0F) | (lo_nib << 4);
    }
    switch (fmt) {
        .hint4l, .hint4v2_s16d16 => {},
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
            const hi = pairInterleaved2b(j);
            const hi_idx = blk_off + 128 + hi.byte;
            w_row[hi_idx] = (w_row[hi_idx] & ~(@as(u8, 3) << hi.sh)) | (((code >> 4) & 3) << hi.sh);
        },
        .hint2v2_g8m5, .hint3v2_s16d16 => unreachable,
    }
}

/// Read a single `B`-bit code at index `k` inside one row of `b256-plane` packed weights.
fn readPackedCode(fmt: hyb.HintPromptFormat, w_row: []const u8, k: usize) u8 {
    const blk = k / 256;
    const j = k % 256;
    const blk_bytes = hyb.hintFormatFacts(fmt).block_bytes;
    const blk_off = blk * blk_bytes;
    if (fmt == .hint2v2_g8m5) {
        const sub = j >> 4;
        const l = j & 15;
        const byte_off = ((l >> 3) & 1) | (((l >> 2) & 1) << 1);
        const sh: u3 = @intCast((l & 3) * 2);
        return (w_row[blk_off + sub * 4 + byte_off] >> sh) & 3;
    }
    if (fmt == .hint3v2_s16d16) {
        const lo = pairInterleaved2b(j);
        const sign = (w_row[blk_off + 64 + (j >> 3)] >> @intCast(j & 7)) & 1;
        return ((w_row[blk_off + lo.byte] >> lo.sh) & 3) | (sign << 2);
    }
    const lo_byte = w_row[blk_off + (j >> 1)];
    const lo_nib: u8 = if ((j & 1) == 0) (lo_byte & 0xF) else (lo_byte >> 4);
    return switch (fmt) {
        .hint4l, .hint4v2_s16d16 => lo_nib,
        .hint5v2_s16d16 => lo_nib | (((w_row[blk_off + 128 + (j >> 3)] >> @intCast(j & 7)) & 1) << 4),
        .hint6v2_s16d16 => blk6: {
            const hi = pairInterleaved2b(j);
            const hi2 = (w_row[blk_off + 128 + hi.byte] >> hi.sh) & 3;
            break :blk6 lo_nib | (hi2 << 4);
        },
        .hint2v2_g8m5, .hint3v2_s16d16 => unreachable,
    };
}

fn rowBytes(fmt: hyb.HintPromptFormat, k_dim: usize) usize {
    return fmt.weightBytesPerRow(@intCast(k_dim));
}

/// Independent `#301` decode of packed `b256-plane` weights into `[rows, k_dim] i8`.
fn decodePackedWeightsToI8(
    fmt: hyb.HintPromptFormat,
    w_pack: []const u8,
    ms_u64: ?[]const u64,
    ms_u8: ?[]const u8,
    rows: usize,
    k_dim: usize,
    dst_i8: []i8,
) void {
    const row_bytes = rowBytes(fmt, k_dim);
    const nb = k_dim / 256;
    const ms_d = msLastDim(fmt, k_dim);
    const chunks16 = k_dim / 16;

    for (0..rows) |r| {
        const w_row = w_pack[r * row_bytes ..][0..row_bytes];
        const out_row = dst_i8[r * k_dim ..][0..k_dim];
        if (fmt == .hint2v2_g8m5) {
            const m_row = ms_u8.?[r * ms_d ..][0..ms_d];
            for (0..nb) |blk| {
                for (0..32) |g8| {
                    const k0 = blk * 256 + g8 * 8;
                    const sel = readPackedMScale(.hint2v2_g8m5, m_row, k0);
                    for (0..8) |j| {
                        const code = readPackedCode(fmt, w_row, k0 + j);
                        out_row[k0 + j] = cpuHintLevelI8(fmt, sel, code);
                    }
                }
            }
        } else if (fmt.isMs8Bit()) {
            const m_row = ms_u8.?[r * chunks16 ..][0..chunks16];
            for (0..chunks16) |c| {
                const sel: usize = m_row[c];
                const k0 = c * 16;
                for (0..16) |j| {
                    const code = readPackedCode(fmt, w_row, k0 + j);
                    out_row[k0 + j] = cpuHintLevelI8(fmt, sel, code);
                }
            }
        } else {
            const m_row = ms_u64.?[r * nb ..][0..nb];
            for (0..nb) |g| {
                const m64 = m_row[g];
                for (0..16) |sub| {
                    const sel: usize = @intCast((m64 >> @as(u6, @intCast(sub * 4))) & 0xF);
                    const k0 = g * 256 + sub * 16;
                    for (0..16) |j| {
                        const code = readPackedCode(fmt, w_row, k0 + j);
                        out_row[k0 + j] = cpuHintLevelI8(fmt, sel, code);
                    }
                }
            }
        }
    }
}

fn verifySha256Hex(bytes: []const u8, expected: []const u8) !void {
    var hasher = std.crypto.hash.sha2.Sha256.init(.{});
    hasher.update(bytes);
    var digest: [32]u8 = undefined;
    hasher.final(&digest);
    const got = std.fmt.bytesToHex(digest, .lower);
    try std.testing.expectEqualStrings(expected, &got);
}

const cpuHalfBitsShiftTableF64 = @import("hint_v2_oracle_f64.zig").cpuHalfBitsShiftTableGridF64;

// ── Host Exact-Level Expression Tests (Pinned vs `#301` `decode_packed` + f64 `table()`) ──

test "hint4v2 prompt parity: HINT2/3/4/5/6 f64 table() + f32 FMA == #301 decode_packed int8 levels + signed-zero counts" {
    try verifySha256Hex(DECODER_301_HINT2_BYTES, DECODER_301_HINT2_SHA256);
    try verifySha256Hex(PACKED_301_HINT2_BYTES, PACKED_301_HINT2_SHA256);
    try verifySha256Hex(DECODER_301_HINT3_BYTES, DECODER_301_HINT3_SHA256);
    try verifySha256Hex(DECODER_301_HINT4_BYTES, DECODER_301_HINT4_SHA256);
    try verifySha256Hex(DECODER_301_HINT5_BYTES, DECODER_301_HINT5_SHA256);
    try verifySha256Hex(DECODER_301_HINT6_BYTES, DECODER_301_HINT6_SHA256);

    const WidthSpec = struct {
        fmt: hyb.HintPromptFormat,
        bits: u32,
        step: u16,
        off: u16,
        n_scale: usize,
        n_shift: usize,
        b_off: usize,
        dm_bp: usize,
        k_scale: f32,
        k_shift: f32,
        expected_neg_zeros: usize,
    };
    const specs = [_]WidthSpec{
        .{ .fmt = .hint2v2_g8m5, .bits = 2, .step = 1792, .off = 1536, .n_scale = 4, .n_shift = 8, .b_off = 3, .dm_bp = 44, .k_scale = 0x1.77b426p+15, .k_shift = 0x1.623c24p+2, .expected_neg_zeros = 0 },
        .{ .fmt = .hint3v2_s16d16, .bits = 3, .step = 672, .off = 320, .n_scale = 16, .n_shift = 16, .b_off = 10, .dm_bp = 26, .k_scale = 0x1.9225a0p+14, .k_shift = 0x1.be8cfap+0, .expected_neg_zeros = 9 },
        .{ .fmt = .hint4v2_s16d16, .bits = 4, .step = 384, .off = 192, .n_scale = 16, .n_shift = 16, .b_off = 13, .dm_bp = 18, .k_scale = 0x1.0f06b0p+14, .k_shift = 0x1.4a1c1ep+0, .expected_neg_zeros = 16 },
        .{ .fmt = .hint5v2_s16d16, .bits = 5, .step = 212, .off = 80, .n_scale = 16, .n_shift = 16, .b_off = 17, .dm_bp = 12, .k_scale = 0x1.7e9caap+13, .k_shift = 0x1.cfb9c8p-1, .expected_neg_zeros = 36 },
        .{ .fmt = .hint6v2_s16d16, .bits = 6, .step = 104, .off = 40, .n_scale = 16, .n_shift = 16, .b_off = 18, .dm_bp = 8, .k_scale = 0x1.7f7e50p+13, .k_shift = 0x1.4099bap-1, .expected_neg_zeros = 75 },
    };

    for (specs) |sp| {
        const nc = numCodes(sp.fmt);
        const half_nc = nc / 2;
        const n_sel = sp.n_scale * sp.n_shift;
        const nd_m1_f: f32 = @floatFromInt(sp.n_shift - 1);
        var neg_zero_cnt: usize = 0;
        for (0..n_sel) |sel| {
            const s: f32 = @as(f32, @floatFromInt((sel % sp.n_scale) + sp.b_off)) * sp.k_scale;
            const d: f32 = @mulAdd(f32, @floatFromInt(sel / sp.n_scale), 2.0 * sp.k_shift, -nd_m1_f * sp.k_shift);
            for (0..nc) |code| {
                const f64_lvl = try cpuHalfBitsShiftTableF64(sp.bits, sp.step, sp.off, sp.n_scale, sp.n_shift, sp.b_off, sp.dm_bp, sel, code);
                const want_i8: i8 = cpuHintLevelI8(sp.fmt, sel, code);
                try std.testing.expectEqual(f64_lvl, want_i8);

                const mag: u16 = @intCast(code & (half_nc - 1));
                const sign_bit: u16 = if ((code & half_nc) != 0) 0x8000 else 0;
                const hbits: u16 = (mag * sp.step + sp.off) | sign_bit;
                const h: f32 = @floatCast(@as(f16, @bitCast(hbits)));
                const raw: f32 = @round(@mulAdd(f32, h, s, d));
                if (@as(u32, @bitCast(raw)) == 0x8000_0000) neg_zero_cnt += 1;
                const canon: f32 = raw + 0.0;
                const want_f32: f32 = @floatFromInt(want_i8);
                try std.testing.expectEqual(@as(u32, @bitCast(want_f32)), @as(u32, @bitCast(canon)));
                if (sp.expected_neg_zeros == 0) {
                    try std.testing.expectEqual(@as(u32, @bitCast(want_f32)), @as(u32, @bitCast(raw)));
                }
                try std.testing.expect(want_i8 >= -127 and want_i8 <= 127);
            }
        }
        try std.testing.expectEqual(sp.expected_neg_zeros, neg_zero_cnt);
    }
}

// ── Test-Only Unserved-Width GPU Shim (Production Encoders Fail Closed on B1) ─

const TestPromptShim = struct {
    const oc = qs.op_contract;
    const Route = enum(u8) { metal };
    const Arg = enum(u8) { out };
    const Meta = struct {};
    const Dims = struct {};

    fn validate(_: *const oc.Facts(Arg), _: Meta) oc.Error!oc.Need(Arg, Dims) {
        return .{ .dims = .{}, .elems = .init(.{ .out = 1 }) };
    }

    fn makeContract(comptime kernels: []const [:0]const u8) oc.OpContract(Arg, Route, Meta, Dims) {
        return .{
            .args = .init(.{
                .out = .{
                    .role = .buffer_wo,
                    .required = true,
                    .rank = oc.Rank.range(1, 3),
                    .dtypes = oc.DTypeSet.fromSlice(&.{ .bfloat16, .int8, .int32 }),
                    .dtype_as = null,
                    .layout = .init(.{ .metal = .row_contiguous }),
                    .extent = .at_least,
                    .in_place_with = null,
                },
            }),
            .kernels = .init(.{ .metal = kernels }),
            .dims = validate,
        };
    }

    const COLD_S1_C = makeContract(&.{
        hyb.COLD_S1_HINT2_G8M5_BUNDLE.fn_name_z,
        hyb.COLD_S1_HINT5_S16D16_BUNDLE.fn_name_z,
        hyb.COLD_S1_HINT6_S16D16_BUNDLE.fn_name_z,
        hyb.COLD_S1_HINT3_S16D16_BUNDLE.fn_name_z,
    });
    const HOT_S1_C = makeContract(&.{
        hyb.HOT_S1_HINT2_G8M5_BUNDLE.fn_name_z,
        hyb.HOT_S1_HINT5_S16D16_BUNDLE.fn_name_z,
        hyb.HOT_S1_HINT6_S16D16_BUNDLE.fn_name_z,
        hyb.HOT_S1_HINT3_S16D16_BUNDLE.fn_name_z,
    });
    const COLD_S2_C = makeContract(&.{
        hyb.COLD_S2_HINT2_G8M5_BUNDLE.fn_name_z,
        hyb.COLD_S2_HINT5_S16D16_BUNDLE.fn_name_z,
        hyb.COLD_S2_HINT6_S16D16_BUNDLE.fn_name_z,
        hyb.COLD_S2_HINT3_S16D16_BUNDLE.fn_name_z,
    });
    const HOT_S2_C = makeContract(&.{
        hyb.HOT_S2_HINT2_G8M5_BUNDLE.fn_name_z,
        hyb.HOT_S2_HINT5_S16D16_BUNDLE.fn_name_z,
        hyb.HOT_S2_HINT6_S16D16_BUNDLE.fn_name_z,
        hyb.HOT_S2_HINT3_S16D16_BUNDLE.fn_name_z,
    });
    const COOP_S1_C = makeContract(&.{
        coop.COOP_STAGE1_HINT2V2_G8M5_KO32_BUNDLE.fn_name_z,
        coop.COOP_STAGE1_HINT2V2_G8M5_KO64_BUNDLE.fn_name_z,
        coop.COOP_STAGE1_HINT5V2_S16D16_KO32_BUNDLE.fn_name_z,
        coop.COOP_STAGE1_HINT5V2_S16D16_KO64_BUNDLE.fn_name_z,
        coop.COOP_STAGE1_HINT6V2_S16D16_KO32_BUNDLE.fn_name_z,
        coop.COOP_STAGE1_HINT6V2_S16D16_KO64_BUNDLE.fn_name_z,
        coop.COOP_STAGE1_HINT3V2_S16D16_KO32_BUNDLE.fn_name_z,
        coop.COOP_STAGE1_HINT3V2_S16D16_KO64_BUNDLE.fn_name_z,
    });
    const COOP_S2_C = makeContract(&.{
        coop.COOP_STAGE2_HINT2V2_G8M5_BM32_BUNDLE.fn_name_z,
        coop.COOP_STAGE2_HINT2V2_G8M5_BM64_BUNDLE.fn_name_z,
        coop.COOP_STAGE2_HINT5V2_S16D16_BM32_BUNDLE.fn_name_z,
        coop.COOP_STAGE2_HINT5V2_S16D16_BM64_BUNDLE.fn_name_z,
        coop.COOP_STAGE2_HINT6V2_S16D16_BM32_BUNDLE.fn_name_z,
        coop.COOP_STAGE2_HINT6V2_S16D16_BM64_BUNDLE.fn_name_z,
        coop.COOP_STAGE2_HINT3V2_S16D16_BM32_BUNDLE.fn_name_z,
        coop.COOP_STAGE2_HINT3V2_S16D16_BM64_BUNDLE.fn_name_z,
    });
    const UNPACK_C = makeContract(&.{
        nax_int8.hint4v2_unpack.UNPACK_HINT2_G8M5_BUNDLE.fn_name_z,
        nax_int8.hint4v2_unpack.UNPACK_HINT5_S16D16_BUNDLE.fn_name_z,
        nax_int8.hint4v2_unpack.UNPACK_HINT6_S16D16_BUNDLE.fn_name_z,
        nax_int8.hint4v2_unpack.UNPACK_HINT3_S16D16_BUNDLE.fn_name_z,
    });

    fn ticketFor(comptime contract: *const oc.OpContract(Arg, Route, Meta, Dims), out: qs.Tensor) !oc.DispatchTicket {
        const f: oc.Facts(Arg) = .init(.{ .out = out.facts() });
        const v = try oc.validate(contract, .metal, &f, .{});
        return v.ticket();
    }

    fn coldS1WithPso(enc: *qs.Encoder, pso: qs.Pipeline, spec: hyb.Hint4lColdS1Spec) !void {
        if (spec.format.facts().served_expert_prompt) {
            _ = try hyb.encodeHint4lMoeColdS1WithPso(enc, pso, spec);
            return;
        }
        try std.testing.expectError(error.UnservedPromptWidth, hyb.encodeHint4lMoeColdS1WithPso(enc, pso, spec));
        const tk = try ticketFor(&COLD_S1_C, spec.y);
        try enc.bindPipeline(tk, pso);
        try enc.setTensorReadOnly(spec.x_rot, 0);
        try enc.setTensorReadOnly(spec.w, 1);
        try enc.setTensorReadOnly(spec.ms, 2);
        try enc.setTensorReadOnly(spec.ws, 3);
        try enc.setTensorReadOnly(spec.active_exp, 4);
        try enc.setTensorReadOnly(spec.exp_off, 5);
        try enc.setTensorReadOnly(spec.num_active, 6);
        try enc.setTensorReadOnly(spec.sorted_pair, 7);
        try enc.setTensorReadOnly(spec.hot_meta, 8);
        try enc.setTensor(spec.y, 9);
        const max_u: u32 = @intCast(spec.active_exp.facts().shape[0]);
        try enc.launchThreadgroups(tk, .{ 1, hyb.S1_COLD_N_BLOCKS, max_u }, .{ 32, hyb.S1_COLD_SGS, 1 });
    }

    fn coldS1(dev: qs.Device, cache: *qs.PipelineCache, enc: *qs.Encoder, spec: hyb.Hint4lColdS1Spec) !void {
        if (spec.format.facts().served_expert_prompt) {
            _ = try hyb.encodeHint4lMoeColdS1(dev, cache, enc, spec);
            return;
        }
        try std.testing.expectError(error.UnservedPromptWidth, hyb.encodeHint4lMoeColdS1(dev, cache, enc, spec));
        const pso = try cache.getOrCompileBundle(dev, hyb.coldS1Bundle(spec.format));
        try coldS1WithPso(enc, pso, spec);
    }

    fn hotS1WithPso(enc: *qs.Encoder, pso: qs.Pipeline, spec: hyb.Hint4lHotS1Spec) !void {
        if (spec.format.facts().served_expert_prompt) {
            _ = try hyb.encodeHint4lMoeHotS1WithPso(enc, pso, spec);
            return;
        }
        try std.testing.expectError(error.UnservedPromptWidth, hyb.encodeHint4lMoeHotS1WithPso(enc, pso, spec));
        const tk = try ticketFor(&HOT_S1_C, spec.y);
        try enc.bindPipeline(tk, pso);
        try enc.setTensorReadOnly(spec.x_rot, 0);
        try enc.setTensorReadOnly(spec.w, 1);
        try enc.setTensorReadOnly(spec.ms, 2);
        try enc.setTensorReadOnly(spec.ws, 3);
        try enc.setTensorReadOnly(spec.hot_tiles, 4);
        try enc.setTensorReadOnly(spec.hot_meta, 5);
        try enc.setTensorReadOnly(spec.sorted_pair, 6);
        try enc.setTensor(spec.y, 7);
        const max_ht: u32 = @intCast(spec.hot_tiles.facts().shape[0]);
        try enc.launchThreadgroups(tk, .{ hyb.S1_HOT_N_TILES, max_ht, 1 }, .{ hyb.HOT_TG_THREADS, 1, 1 });
    }

    fn hotS1(dev: qs.Device, cache: *qs.PipelineCache, enc: *qs.Encoder, spec: hyb.Hint4lHotS1Spec) !void {
        if (spec.format.facts().served_expert_prompt) {
            _ = try hyb.encodeHint4lMoeHotS1(dev, cache, enc, spec);
            return;
        }
        try std.testing.expectError(error.UnservedPromptWidth, hyb.encodeHint4lMoeHotS1(dev, cache, enc, spec));
        const pso = try cache.getOrCompileBundle(dev, hyb.hotS1Bundle(spec.format));
        try hotS1WithPso(enc, pso, spec);
    }

    fn coldS2WithPso(enc: *qs.Encoder, pso: qs.Pipeline, spec: hyb.Hint4lColdS2Spec) !void {
        if (spec.format.facts().served_expert_prompt) {
            _ = try hyb.encodeHint4lMoeColdS2WithPso(enc, pso, spec);
            return;
        }
        try std.testing.expectError(error.UnservedPromptWidth, hyb.encodeHint4lMoeColdS2WithPso(enc, pso, spec));
        const tk = try ticketFor(&COLD_S2_C, spec.y);
        try enc.bindPipeline(tk, pso);
        try enc.setTensorReadOnly(spec.x_rot, 0);
        try enc.setTensorReadOnly(spec.w, 1);
        try enc.setTensorReadOnly(spec.ms, 2);
        try enc.setTensorReadOnly(spec.ws, 3);
        try enc.setTensorReadOnly(spec.active_exp, 4);
        try enc.setTensorReadOnly(spec.exp_off, 5);
        try enc.setTensorReadOnly(spec.num_active, 6);
        try enc.setTensorReadOnly(spec.sorted_pair, 7);
        try enc.setTensorReadOnly(spec.scores, 8);
        try enc.setTensorReadOnly(spec.hot_meta, 9);
        try enc.setTensor(spec.y, 10);
        const max_u: u32 = @intCast(spec.active_exp.facts().shape[0]);
        try enc.launchThreadgroups(tk, .{ 1, hyb.S2_COLD_N_BLOCKS, max_u }, .{ 32, hyb.S2_COLD_SGS, 1 });
    }

    fn coldS2(dev: qs.Device, cache: *qs.PipelineCache, enc: *qs.Encoder, spec: hyb.Hint4lColdS2Spec) !void {
        if (spec.format.facts().served_expert_prompt) {
            _ = try hyb.encodeHint4lMoeColdS2(dev, cache, enc, spec);
            return;
        }
        try std.testing.expectError(error.UnservedPromptWidth, hyb.encodeHint4lMoeColdS2(dev, cache, enc, spec));
        const pso = try cache.getOrCompileBundle(dev, hyb.coldS2Bundle(spec.format));
        try coldS2WithPso(enc, pso, spec);
    }

    fn hotS2WithPso(enc: *qs.Encoder, pso: qs.Pipeline, spec: hyb.Hint4lHotS2Spec) !void {
        if (spec.format.facts().served_expert_prompt) {
            _ = try hyb.encodeHint4lMoeHotS2WithPso(enc, pso, spec);
            return;
        }
        try std.testing.expectError(error.UnservedPromptWidth, hyb.encodeHint4lMoeHotS2WithPso(enc, pso, spec));
        const tk = try ticketFor(&HOT_S2_C, spec.y);
        try enc.bindPipeline(tk, pso);
        try enc.setTensorReadOnly(spec.act_rot, 0);
        try enc.setTensorReadOnly(spec.w, 1);
        try enc.setTensorReadOnly(spec.ms, 2);
        try enc.setTensorReadOnly(spec.ws, 3);
        try enc.setTensorReadOnly(spec.hot_tiles, 4);
        try enc.setTensorReadOnly(spec.hot_meta, 5);
        try enc.setTensorReadOnly(spec.sorted_pair, 6);
        try enc.setTensorReadOnly(spec.scores, 7);
        try enc.setTensor(spec.y, 8);
        const max_ht: u32 = @intCast(spec.hot_tiles.facts().shape[0]);
        try enc.launchThreadgroups(tk, .{ hyb.S2_HOT_N_TILES, max_ht, 1 }, .{ hyb.HOT_TG_THREADS, 1, 1 });
    }

    fn hotS2(dev: qs.Device, cache: *qs.PipelineCache, enc: *qs.Encoder, spec: hyb.Hint4lHotS2Spec) !void {
        if (spec.format.facts().served_expert_prompt) {
            _ = try hyb.encodeHint4lMoeHotS2(dev, cache, enc, spec);
            return;
        }
        try std.testing.expectError(error.UnservedPromptWidth, hyb.encodeHint4lMoeHotS2(dev, cache, enc, spec));
        const pso = try cache.getOrCompileBundle(dev, hyb.hotS2Bundle(spec.format));
        try hotS2WithPso(enc, pso, spec);
    }

    fn coopS1VariantWithPso(enc: *qs.Encoder, pso: qs.Pipeline, spec: coop.CoopStage1Hint4lSpec, variant: coop.Stage1Hint4lVariant) !void {
        if (spec.format.facts().served_expert_prompt) {
            _ = try coop.encodeMoeCoopStage1Hint4lB256VariantWithPso(enc, pso, spec, variant);
            return;
        }
        try std.testing.expectError(error.UnservedPromptWidth, coop.encodeMoeCoopStage1Hint4lB256VariantWithPso(enc, pso, spec, variant));
        try std.testing.expectError(error.UnservedPromptWidth, coop.encodeMoeCoopStage1Hint4lB256WithPso(enc, pso, spec));
        const tk = try ticketFor(&COOP_S1_C, spec.act_sw);
        const m_rows: u32 = @intCast(spec.xq.facts().shape[0]);
        const max_tiles: u32 = @intCast(spec.tiles.facts().shape[0]);
        const p: nax_int8.graphs.MoeRotRouterGateParams = .{ .m_rows = m_rows };
        try enc.bindPipeline(tk, pso);
        try enc.setTensorReadOnly(spec.xq, 0);
        try enc.setTensorReadOnly(spec.w_gu_pack, 1);
        try enc.setTensorReadOnly(spec.ms_gu, 2);
        try enc.setTensorReadOnly(spec.xs, 3);
        try enc.setTensorReadOnly(spec.ws_gu, 4);
        try enc.setTensorReadOnly(spec.tiles, 5);
        try enc.setTensorReadOnly(spec.tcount, 6);
        try enc.setTensorReadOnly(spec.rmap, 7);
        try enc.setTensor(spec.act_sw, 8);
        try enc.setValue(nax_int8.graphs.MoeRotRouterGateParams, &p, 9);
        try enc.launchThreadgroups(tk, .{ coop.S1_KOUTER_N_TILES, max_tiles, 1 }, .{ coop.S1_KOUTER_NT, 1, 1 });
    }

    fn coopS1Variant(dev: qs.Device, cache: *qs.PipelineCache, enc: *qs.Encoder, spec: coop.CoopStage1Hint4lSpec, variant: coop.Stage1Hint4lVariant) ![]const u8 {
        if (spec.format.facts().served_expert_prompt) {
            const res = try coop.encodeMoeCoopStage1Hint4lB256Variant(dev, cache, enc, spec, variant);
            return res.graph_name;
        }
        try std.testing.expectError(error.UnservedPromptWidth, coop.encodeMoeCoopStage1Hint4lB256Variant(dev, cache, enc, spec, variant));
        try std.testing.expectError(error.UnservedPromptWidth, coop.encodeMoeCoopStage1Hint4lB256(dev, cache, enc, spec));
        const b = coop.stage1Hint4Bundle(spec.format, variant);
        const pso = try cache.getOrCompileBundle(dev, b);
        try coopS1VariantWithPso(enc, pso, spec, variant);
        const raw: []const u8 = b.fn_name_z;
        return if (std.mem.startsWith(u8, raw, "qs_fus__")) raw[8..] else raw;
    }

    fn coopS2WithPso(enc: *qs.Encoder, pso: qs.Pipeline, spec: coop.CoopStage2Det5Hint4lSpec) !void {
        if (spec.format.facts().served_expert_prompt) {
            _ = try coop.encodeMoeCoopStage2Det5Hint4lB256WithPso(enc, pso, spec);
            return;
        }
        try std.testing.expectError(error.UnservedPromptWidth, coop.encodeMoeCoopStage2Det5Hint4lB256WithPso(enc, pso, spec));
        const tk = try ticketFor(&COOP_S2_C, spec.y);
        const max_tiles: u32 = @intCast(spec.tiles.facts().shape[0]);
        const sub_n: u32 = if (spec.variant == .bm32) 2 else 1;
        const p: nax_int8.graphs.MoeGroupSmallMParams = .{ .total_pairs = @intCast(spec.order.facts().shape[0]) };
        try enc.bindPipeline(tk, pso);
        try enc.setTensorReadOnly(spec.act_q, 0);
        try enc.setTensorReadOnly(spec.w_dn_pack, 1);
        try enc.setTensorReadOnly(spec.ms_dn, 2);
        try enc.setTensorReadOnly(spec.act_s, 3);
        try enc.setTensorReadOnly(spec.ws_dn, 4);
        try enc.setTensorReadOnly(spec.tiles, 5);
        try enc.setTensorReadOnly(spec.tcount, 6);
        try enc.setTensorReadOnly(spec.order, 7);
        try enc.setTensorReadOnly(spec.scores, 8);
        try enc.setTensor(spec.y, 9);
        try enc.setTensor(spec.ovf_idx, 10);
        try enc.setTensor(spec.ovf_val, 11);
        try enc.setTensor(spec.ovf_cnt, 12);
        try enc.setValue(nax_int8.graphs.MoeGroupSmallMParams, &p, 13);
        try enc.launchThreadgroups(tk, .{ max_tiles * sub_n, coop.S2_N_BLOCKS, 1 }, .{ coop.S2_NT, 1, 1 });
    }

    fn coopS2(dev: qs.Device, cache: *qs.PipelineCache, enc: *qs.Encoder, spec: coop.CoopStage2Det5Hint4lSpec) !void {
        if (spec.format.facts().served_expert_prompt) {
            _ = try coop.encodeMoeCoopStage2Det5Hint4lB256(dev, cache, enc, spec);
            return;
        }
        try std.testing.expectError(error.UnservedPromptWidth, coop.encodeMoeCoopStage2Det5Hint4lB256(dev, cache, enc, spec));
        const pso = try cache.getOrCompileBundle(dev, coop.stage2Hint4Bundle(spec.format, spec.variant));
        try coopS2WithPso(enc, pso, spec);
    }

    fn unpackWithPso(enc: *qs.Encoder, pso: qs.Pipeline, spec: nax_int8.Hint4v2UnpackSpec) !void {
        if (spec.format.facts().served_expert_prompt) {
            _ = try nax_int8.encodeHint4v2UnpackWithPso(enc, pso, spec);
            return;
        }
        try std.testing.expectError(error.UnservedPromptWidth, nax_int8.encodeHint4v2UnpackWithPso(enc, pso, spec));
        const tk = try ticketFor(&UNPACK_C, spec.q_out);
        const total_chunks16: u64 = @as(u64, spec.total_rows) * (@as(u64, spec.k_dim) / 16);
        const total_blocks: u32 = @intCast((total_chunks16 + nax_int8.hint4v2_unpack.UNPACK_CHUNKS16_PER_TG - 1) / nax_int8.hint4v2_unpack.UNPACK_CHUNKS16_PER_TG);
        const launch_blocks: u32 = if (spec.grid_blocks > 0) @min(spec.grid_blocks, total_blocks) else total_blocks;
        const p: nax_int8.graphs.Hint4v2UnpackParams = .{ .total_rows = spec.total_rows, .k_dim = spec.k_dim, .grid_blocks = launch_blocks };
        try enc.bindPipeline(tk, pso);
        try enc.setTensorReadOnly(spec.w_pack, 0);
        try enc.setTensorReadOnly(spec.m_scales, 1);
        try enc.setTensor(spec.q_out, 2);
        try enc.setValue(nax_int8.graphs.Hint4v2UnpackParams, &p, 3);
        try enc.launchThreadgroups(tk, .{ launch_blocks, 1, 1 }, .{ nax_int8.hint4v2_unpack.UNPACK_TG_THREADS, 1, 1 });
    }

    fn unpack(dev: qs.Device, cache: *qs.PipelineCache, enc: *qs.Encoder, spec: nax_int8.Hint4v2UnpackSpec) !void {
        if (spec.format.facts().served_expert_prompt) {
            _ = try nax_int8.encodeHint4v2Unpack(dev, cache, enc, spec);
            return;
        }
        try std.testing.expectError(error.UnservedPromptWidth, nax_int8.encodeHint4v2Unpack(dev, cache, enc, spec));
        const pso = try cache.getOrCompileBundle(dev, try nax_int8.hint4v2UnpackBundle(spec.format));
        try unpackWithPso(enc, pso, spec);
    }
};

// ── Guarded Buffers & Deterministic Generators ──────────────────────────────

const OwnedGuarded = struct {
    buf: qs.Buffer,
    gt: harness.GuardedTensor,
    t: qs.Tensor,

    fn slice(self: OwnedGuarded, comptime T: type) []T {
        return self.buf.sliceAs(T, self.gt.elems).?;
    }

    fn deinit(self: *OwnedGuarded) void {
        self.buf.deinit();
    }
};

fn allocGuarded(ctx: *qs.Context, shape: []const i32, dt: qs.DType, is_v2: bool) !OwnedGuarded {
    var elems: usize = 1;
    for (shape) |d| {
        if (d < 0) return error.InvalidShape;
        elems *= @intCast(d);
    }
    const total = elems + harness.GUARD_ELEMS;
    const total_bytes = @max(@as(usize, 16), total * dt.byteSize());
    var buf = try ctx.allocBuffer(total_bytes);
    errdefer buf.deinit();
    const raw = try buf.asTensor(&.{@intCast(total)}, dt);
    var view = try qs.Tensor.initContiguous(raw.mtlBuf(), raw.byteOffset(), raw.hostPtr(), shape, dt);
    view.owner = raw.owner;
    const gt: harness.GuardedTensor = .{
        .raw = raw,
        .view = view,
        .elems = elems,
        .dtype = dt,
        .is_v2 = is_v2,
    };
    if (dt != .bool_ and dt != .uint64) {
        try gt.resetSentinel();
    } else if (buf.sliceAs(u8, total_bytes)) |b| {
        @memset(b, 0);
    }
    return .{ .buf = buf, .gt = gt, .t = view };
}

fn fillU8(dst: []u8, seed: u64) void {
    var s = seed;
    for (dst) |*v| {
        s = splitmix64(s +% 0x9E3779B97F4A7C15);
        v.* = @truncate(s);
    }
}

fn fillI8(dst: []i8, seed: u64) void {
    var s = seed;
    for (dst) |*v| {
        s = splitmix64(s +% 0x9E3779B97F4A7C15);
        const r: i32 = @intCast(s & 0xFF);
        v.* = @intCast(if (r == 0) @as(i32, -127) else r - 128);
    }
}

fn fillU64(dst: []u64, seed: u64) void {
    var s = seed;
    for (dst) |*v| {
        s = splitmix64(s +% 0x9E3779B97F4A7C15);
        v.* = s;
    }
}

fn fillF32(dst: []f32, seed: u64, mag: f32) void {
    var s = seed;
    for (dst) |*v| {
        s = splitmix64(s +% 0x9E3779B97F4A7C15);
        const u: f32 = @as(f32, @floatFromInt(s & 0xFFFF)) / 65535.0;
        v.* = (u * 2.0 - 1.0) * mag;
    }
}

fn fillBf16(dst: []u16, seed: u64, mag: f32) void {
    var s = seed;
    for (dst) |*v| {
        s = splitmix64(s +% 0x9E3779B97F4A7C15);
        const u: f32 = @as(f32, @floatFromInt(s & 0xFFFF)) / 65535.0;
        v.* = f32ToBf16Bits((u * 2.0 - 1.0) * mag);
    }
}

const HybridDist = enum { all_cold, all_hot, zipf, exact_64, multi_tile_tail };

fn fillHybridInds(inds: []u32, mode: HybridDist, e_cnt: u32, seed: u64) void {
    var s = seed;
    switch (mode) {
        .all_cold => {
            for (inds, 0..) |*dst, i| dst.* = @intCast((i / 3) % e_cnt);
        },
        .all_hot => {
            for (inds) |*dst| {
                s = splitmix64(s +% 0x9E3779B97F4A7C15);
                dst.* = @intCast(s % 16);
            }
        },
        .exact_64 => {
            for (inds, 0..) |*dst, i| {
                if (i < 64) {
                    dst.* = 0;
                } else if (i < 192) {
                    dst.* = 255;
                } else {
                    dst.* = @intCast(1 + ((i - 192) / 2) % (e_cnt - 2));
                }
            }
        },
        .multi_tile_tail => {
            for (inds, 0..) |*dst, i| {
                if (i < 193) {
                    dst.* = 0;
                } else if (i < 260) {
                    dst.* = 255;
                } else {
                    s = splitmix64(s +% 0x9E3779B97F4A7C15);
                    dst.* = @intCast(1 + (s % (e_cnt - 2)));
                }
            }
        },
        .zipf => {
            for (inds, 0..) |*dst, i| {
                if (i < 8) {
                    dst.* = 0;
                } else if (i < 16) {
                    dst.* = 255;
                } else {
                    s = splitmix64(s +% 0x9E3779B97F4A7C15);
                    if ((s & 15) < 7) {
                        dst.* = @intCast((s >> 8) % 24);
                    } else {
                        dst.* = @intCast((s >> 8) % e_cnt);
                    }
                }
            }
        },
    }
}

const CoopDist = enum { zipf, all_hot, edge_counts };

fn fillCoopInds(inds: []u32, e_cnt: usize, dist: CoopDist, seed: u64) void {
    var rng = seed;
    switch (dist) {
        .all_hot => {
            for (inds, 0..) |*dst, p| dst.* = @intCast((p * 7) % @min(e_cnt, 8));
        },
        .edge_counts => {
            const pinned = [_]struct { ex: u32, cnt: usize }{
                .{ .ex = 0, .cnt = 0 },
                .{ .ex = 1, .cnt = 1 },
                .{ .ex = 2, .cnt = 31 },
                .{ .ex = 3, .cnt = 32 },
                .{ .ex = 4, .cnt = 33 },
                .{ .ex = 5, .cnt = 64 },
            };
            var p: usize = 0;
            for (pinned) |pin| {
                for (0..pin.cnt) |_| {
                    if (p < inds.len) {
                        inds[p] = pin.ex;
                        p += 1;
                    }
                }
            }
            const rem_e = e_cnt - 6;
            while (p < inds.len) : (p += 1) {
                rng = splitmix64(rng +% 0x9E3779B97F4A7C15);
                if ((rng >> 32) % 100 < 45 and rem_e >= 24) {
                    inds[p] = @intCast(6 + ((rng >> 48) % 24));
                } else {
                    inds[p] = @intCast(6 + ((rng >> 48) % rem_e));
                }
            }
        },
        .zipf => {
            const m_rows = (inds.len + TOPK - 1) / TOPK;
            for (0..m_rows) |tok| {
                var used: [TOPK]u32 = undefined;
                const k_lim = @min(TOPK, inds.len - tok * TOPK);
                for (0..k_lim) |k| {
                    var ex: u32 = 0;
                    while (true) {
                        rng = splitmix64(rng +% 0x9E3779B97F4A7C15);
                        if (tok == 0 and k == 0) {
                            ex = 0;
                        } else if (tok == 0 and k == 1) {
                            ex = @intCast(e_cnt - 1);
                        } else if ((rng >> 32) % 100 < 45 and e_cnt >= 24) {
                            ex = @intCast((rng >> 48) % 24);
                        } else {
                            ex = @intCast((rng >> 48) % e_cnt);
                        }
                        var dup = false;
                        for (0..k) |j| if (used[j] == ex) {
                            dup = true;
                            break;
                        };
                        if (!dup) break;
                    }
                    used[k] = ex;
                    inds[tok * TOPK + k] = ex;
                }
            }
        },
    }
}

fn buildCoopTiles(
    alloc: std.mem.Allocator,
    inds: []const u32,
    e_cnt: usize,
    tile_bm: u32,
    tiles_out: []u32,
    tcount_out: []u32,
    rmap_out: ?[]u32,
    order_out: ?[]u32,
) !u32 {
    var counts = try alloc.alloc(u32, e_cnt);
    defer alloc.free(counts);
    @memset(counts, 0);
    for (inds) |ex| if (ex < e_cnt) {
        counts[ex] += 1;
    };

    var offs = try alloc.alloc(u32, e_cnt + 1);
    defer alloc.free(offs);
    var cur: u32 = 0;
    for (0..e_cnt) |e| {
        offs[e] = cur;
        cur += counts[e];
    }
    offs[e_cnt] = cur;

    var curs = try alloc.alloc(u32, e_cnt);
    defer alloc.free(curs);
    @memcpy(curs, offs[0..e_cnt]);

    for (inds, 0..) |ex, p| {
        if (ex >= e_cnt) continue;
        const pos = curs[ex];
        curs[ex] += 1;
        if (rmap_out) |rm| rm[pos] = @intCast(p / TOPK);
        if (order_out) |ord| ord[pos] = @intCast(p);
    }

    var n_tiles: u32 = 0;
    for (0..e_cnt) |e| {
        const cnt = counts[e];
        if (cnt == 0) continue;
        var st: u32 = 0;
        while (st < cnt) : (st += tile_bm) {
            const len = @min(tile_bm, cnt - st);
            const base = @as(usize, n_tiles) * 4;
            if (base + 4 > tiles_out.len) return error.TileOverflow;
            tiles_out[base + 0] = offs[e] + st;
            tiles_out[base + 1] = @intCast(e);
            tiles_out[base + 2] = len;
            tiles_out[base + 3] = 0;
            n_tiles += 1;
        }
    }
    tcount_out[0] = n_tiles;
    return n_tiles;
}

// ── Independent Direct-Int8 Metal Reference Shaders for Hybrid W4A16 BF16 ───
// Consume CPU f64-decoded `W_I8` (`[E, N, K]` int8) directly — zero 4-bit unpacking,
// zero `HalfBitsDecode`, zero `Hint4v2*Params` — matching exact Hybrid arithmetic order.

const REF_COLD_S1_I8_SRC =
    \\const uint lane = thread_position_in_threadgroup.x;
    \\const uint sgid = thread_position_in_threadgroup.y;
    \\const uint n_blk = threadgroup_position_in_grid.y;
    \\const uint u_idx = threadgroup_position_in_grid.z;
    \\const uint u_eff = u_idx + HOT_META[0];
    \\if (u_eff >= NUM_ACTIVE[0]) return;
    \\const uint ex = ACTIVE_EXP[u_eff];
    \\const uint start = EXP_OFF[u_eff];
    \\const uint cnt = EXP_OFF[u_eff + 1] - start;
    \\if (cnt == 0u) return;
    \\const uint row0 = n_blk * 16u + sgid * 2u;
    \\const uint row1 = row0 + 1u;
    \\const uint chunk32 = lane & 7u;
    \\const uint blk4 = lane >> 3u;
    \\const size_t w0_base = (size_t(ex) * 1024u + size_t(row0)) * 2048u;
    \\const size_t w1_base = (size_t(ex) * 1024u + size_t(row1)) * 2048u;
    \\const size_t ws0_base = (size_t(ex) * 1024u + size_t(row0)) * 8u;
    \\const size_t ws1_base = (size_t(ex) * 1024u + size_t(row1)) * 8u;
    \\for (uint r = 0u; r < cnt; ++r) {
    \\    const uint pair_id = SORTED_PAIR[start + r];
    \\    const uint tok = pair_id / 8u;
    \\    const device bfloat* xr = X_ROT + size_t(tok) * 2048u;
    \\    float acc0 = 0.0f;
    \\    float acc1 = 0.0f;
    \\    for (uint g_hi = 0u; g_hi < 8u; g_hi += 4u) {
    \\        const uint g = g_hi + blk4;
    \\        const uint k_off = g * 256u + chunk32 * 32u;
    \\        const device uint4* xu0 = reinterpret_cast<const device uint4*>(xr + k_off);
    \\        const device uint4* xu1 = reinterpret_cast<const device uint4*>(xr + k_off + 16u);
    \\        float4 x00 = float4(as_type<metal::vec<bfloat, 4>>(xu0[0].xy));
    \\        float4 x01 = float4(as_type<metal::vec<bfloat, 4>>(xu0[0].zw));
    \\        float4 x02 = float4(as_type<metal::vec<bfloat, 4>>(xu0[1].xy));
    \\        float4 x03 = float4(as_type<metal::vec<bfloat, 4>>(xu0[1].zw));
    \\        float4 x10 = float4(as_type<metal::vec<bfloat, 4>>(xu1[0].xy));
    \\        float4 x11 = float4(as_type<metal::vec<bfloat, 4>>(xu1[0].zw));
    \\        float4 x12 = float4(as_type<metal::vec<bfloat, 4>>(xu1[1].xy));
    \\        float4 x13 = float4(as_type<metal::vec<bfloat, 4>>(xu1[1].zw));
    \\        const device int8_t* wp0 = W_I8 + w0_base + k_off;
    \\        const device int8_t* wp1 = W_I8 + w1_base + k_off;
    \\        float d0a = (metal::dot(float4(wp0[0],wp0[1],wp0[2],wp0[3]), x00) + metal::dot(float4(wp0[4],wp0[5],wp0[6],wp0[7]), x01))
    \\                  + (metal::dot(float4(wp0[8],wp0[9],wp0[10],wp0[11]), x02) + metal::dot(float4(wp0[12],wp0[13],wp0[14],wp0[15]), x03));
    \\        float d0b = (metal::dot(float4(wp0[16],wp0[17],wp0[18],wp0[19]), x10) + metal::dot(float4(wp0[20],wp0[21],wp0[22],wp0[23]), x11))
    \\                  + (metal::dot(float4(wp0[24],wp0[25],wp0[26],wp0[27]), x12) + metal::dot(float4(wp0[28],wp0[29],wp0[30],wp0[31]), x13));
    \\        float d1a = (metal::dot(float4(wp1[0],wp1[1],wp1[2],wp1[3]), x00) + metal::dot(float4(wp1[4],wp1[5],wp1[6],wp1[7]), x01))
    \\                  + (metal::dot(float4(wp1[8],wp1[9],wp1[10],wp1[11]), x02) + metal::dot(float4(wp1[12],wp1[13],wp1[14],wp1[15]), x03));
    \\        float d1b = (metal::dot(float4(wp1[16],wp1[17],wp1[18],wp1[19]), x10) + metal::dot(float4(wp1[20],wp1[21],wp1[22],wp1[23]), x11))
    \\                  + (metal::dot(float4(wp1[24],wp1[25],wp1[26],wp1[27]), x12) + metal::dot(float4(wp1[28],wp1[29],wp1[30],wp1[31]), x13));
    \\        acc0 = metal::fma(d0a + d0b, WS[ws0_base + g], acc0);
    \\        acc1 = metal::fma(d1a + d1b, WS[ws1_base + g], acc1);
    \\    }
    \\    acc0 = metal::simd_sum(acc0);
    \\    acc1 = metal::simd_sum(acc1);
    \\    if (lane == 0u) {
    \\        const size_t y_base = size_t(start + r) * 1024u;
    \\        Y[y_base + row0] = bfloat(acc0);
    \\        Y[y_base + row1] = bfloat(acc1);
    \\    }
    \\}
;

const REF_COLD_S2_I8_SRC =
    \\const uint lane = thread_position_in_threadgroup.x;
    \\const uint sgid = thread_position_in_threadgroup.y;
    \\const uint n_blk = threadgroup_position_in_grid.y;
    \\const uint u_idx = threadgroup_position_in_grid.z;
    \\const uint u_eff = u_idx + HOT_META[0];
    \\if (u_eff >= NUM_ACTIVE[0]) return;
    \\const uint ex = ACTIVE_EXP[u_eff];
    \\const uint start = EXP_OFF[u_eff];
    \\const uint cnt = EXP_OFF[u_eff + 1] - start;
    \\if (cnt == 0u) return;
    \\const uint half_sg = lane >> 4u;
    \\const uint sub16 = lane & 15u;
    \\const uint g = sub16 >> 3u;
    \\const uint x_off = sub16 * 32u;
    \\for (uint it = 0u; it < 2u; ++it) {
    \\    const uint n0 = n_blk * 32u + (sgid * 2u + it) * 2u;
    \\    const size_t row_my = size_t(ex) * 2048u + size_t(n0) + size_t(half_sg);
    \\    const device int8_t* wp = W_I8 + row_my * 512u + x_off;
    \\    const float ws = WS[row_my * 2u + g];
    \\    const float4 a = float4(wp[0],wp[1],wp[2],wp[3]);
    \\    const float4 b4 = float4(wp[4],wp[5],wp[6],wp[7]);
    \\    const float4 c4 = float4(wp[8],wp[9],wp[10],wp[11]);
    \\    const float4 d4 = float4(wp[12],wp[13],wp[14],wp[15]);
    \\    const float4 e4 = float4(wp[16],wp[17],wp[18],wp[19]);
    \\    const float4 f4 = float4(wp[20],wp[21],wp[22],wp[23]);
    \\    const float4 g1 = float4(wp[24],wp[25],wp[26],wp[27]);
    \\    const float4 h4 = float4(wp[28],wp[29],wp[30],wp[31]);
    \\    for (uint r = 0u; r < cnt; ++r) {
    \\        const uint sorted_idx = start + r;
    \\        const device uint4* xu0 = reinterpret_cast<const device uint4*>(X_ROT + size_t(sorted_idx) * 512u + x_off);
    \\        const device uint4* xu1 = xu0 + 2u;
    \\        const float lo = (metal::dot(a, float4(as_type<metal::vec<bfloat, 4>>(xu0[0].xy))) + metal::dot(b4, float4(as_type<metal::vec<bfloat, 4>>(xu0[0].zw))))
    \\                       + (metal::dot(c4, float4(as_type<metal::vec<bfloat, 4>>(xu0[1].xy))) + metal::dot(d4, float4(as_type<metal::vec<bfloat, 4>>(xu0[1].zw))));
    \\        const float hi = (metal::dot(e4, float4(as_type<metal::vec<bfloat, 4>>(xu1[0].xy))) + metal::dot(f4, float4(as_type<metal::vec<bfloat, 4>>(xu1[0].zw))))
    \\                       + (metal::dot(g1, float4(as_type<metal::vec<bfloat, 4>>(xu1[1].xy))) + metal::dot(h4, float4(as_type<metal::vec<bfloat, 4>>(xu1[1].zw))));
    \\        float v = (lo + hi) * ws;
    \\        v += metal::simd_shuffle_xor(v, ushort(8));
    \\        v += metal::simd_shuffle_xor(v, ushort(4));
    \\        v += metal::simd_shuffle_xor(v, ushort(2));
    \\        v += metal::simd_shuffle_xor(v, ushort(1));
    \\        const float v1 = metal::simd_shuffle(v, ushort(16));
    \\        if (lane == 0u) {
    \\            const float sc = float(SCORES[SORTED_PAIR[sorted_idx]]);
    \\            const size_t y_base = size_t(sorted_idx) * 2048u;
    \\            Y[y_base + n0] = bfloat(v * sc);
    \\            Y[y_base + n0 + 1u] = bfloat(v1 * sc);
    \\        }
    \\    }
    \\}
;

const REF_HOT_S1_I8_SRC =
    \\const uint tid = thread_position_in_threadgroup.x;
    \\const uint n_tile = threadgroup_position_in_grid.x;
    \\const uint tile_idx = threadgroup_position_in_grid.y;
    \\if (tile_idx >= HOT_META[1]) return;
    \\const uint4 meta = reinterpret_cast<const device uint4*>(HOT_TILES)[tile_idx];
    \\const uint ex = meta.x;
    \\const uint st = meta.y;
    \\const uint cnt = meta.z;
    \\if (cnt == 0u) return;
    \\const uint n_base = n_tile * 64u;
    \\const uint n_msteps = (cnt + 15u) >> 4u;
    \\threadgroup bfloat x_tg[64 * 64];
    \\threadgroup bfloat w_tg[64 * 64];
    \\threadgroup uint s_tok[64];
    \\if (tid < 64u) {
    \\    const uint r = (tid < cnt) ? tid : (cnt - 1u);
    \\    s_tok[tid] = SORTED_PAIR[st + r] / 8u;
    \\}
    \\threadgroup_barrier(mem_flags::mem_threadgroup);
    \\const uint x_r0 = tid >> 3u;
    \\const uint x_c0 = (tid & 7u) * 8u;
    \\const uint tok_r0 = s_tok[x_r0];
    \\const uint tok_r1 = s_tok[16u + x_r0];
    \\const uint tok_r2 = s_tok[32u + x_r0];
    \\const uint tok_r3 = s_tok[48u + x_r0];
    \\const uint r_w = tid >> 1u;
    \\const uint h_w = tid & 1u;
    \\const device int8_t* w_row = W_I8 + (size_t(ex) * 1024u + size_t(n_base + r_w)) * 2048u;
    \\auto tX = tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline>(x_tg, dextents<int, 2>(64, 64));
    \\auto tW = tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline>(w_tg, dextents<int, 2>(64, 64));
    \\auto sX0 = tX.template slice<64, 16>(0, 0);
    \\auto sX1 = tX.template slice<64, 16>(0, 16);
    \\auto sX2 = tX.template slice<64, 16>(0, 32);
    \\auto sX3 = tX.template slice<64, 16>(0, 48);
    \\auto sW  = tW.template slice<64, 64>(0, 0);
    \\constexpr auto desc_m = matmul2d_descriptor(16, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply);
    \\constexpr auto desc_a = matmul2d_descriptor(16, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    \\matmul2d<desc_m, execution_simdgroups<4>> op_m;
    \\matmul2d<desc_a, execution_simdgroups<4>> op_a;
    \\auto cT0 = op_m.template get_destination_cooperative_tensor<decltype(sX0), decltype(sW), float>();
    \\auto cT1 = op_m.template get_destination_cooperative_tensor<decltype(sX0), decltype(sW), float>();
    \\auto cT2 = op_m.template get_destination_cooperative_tensor<decltype(sX0), decltype(sW), float>();
    \\auto cT3 = op_m.template get_destination_cooperative_tensor<decltype(sX0), decltype(sW), float>();
    \\constexpr int CAP = 16;
    \\bool over = false;
    \\const uint hm = tnx_held_mask<CAP>(cT0, over);
    \\float acc0[CAP], acc1[CAP], acc2[CAP], acc3[CAP];
    \\for (uint sl = 0u; sl < 32u; ++sl) {
    \\    const uint g = sl >> 2u;
    \\    const uint hk = sl & 3u;
    \\    const device int8_t* wp = w_row + size_t(sl) * 64u + size_t(h_w) * 32u;
    \\    threadgroup bfloat* wd = w_tg + size_t(r_w) * 64u + size_t(h_w) * 32u;
    \\    for (uint j = 0u; j < 32u; ++j) wd[j] = bfloat(float(wp[j]));
    \\    const size_t k_off = size_t(sl) * 64u + size_t(x_c0);
    \\    *reinterpret_cast<threadgroup uint4*>(x_tg + size_t(x_r0) * 64u + size_t(x_c0)) =
    \\        *reinterpret_cast<const device uint4*>(X_ROT + size_t(tok_r0) * 2048u + k_off);
    \\    if (n_msteps > 1u) *reinterpret_cast<threadgroup uint4*>(x_tg + size_t(16u + x_r0) * 64u + size_t(x_c0)) =
    \\        *reinterpret_cast<const device uint4*>(X_ROT + size_t(tok_r1) * 2048u + k_off);
    \\    if (n_msteps > 2u) *reinterpret_cast<threadgroup uint4*>(x_tg + size_t(32u + x_r0) * 64u + size_t(x_c0)) =
    \\        *reinterpret_cast<const device uint4*>(X_ROT + size_t(tok_r2) * 2048u + k_off);
    \\    if (n_msteps > 3u) *reinterpret_cast<threadgroup uint4*>(x_tg + size_t(48u + x_r0) * 64u + size_t(x_c0)) =
    \\        *reinterpret_cast<const device uint4*>(X_ROT + size_t(tok_r3) * 2048u + k_off);
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    if (hk == 0u) {
    \\        op_m.run(sX0, sW, cT0);
    \\        if (n_msteps > 1u) op_m.run(sX1, sW, cT1);
    \\        if (n_msteps > 2u) op_m.run(sX2, sW, cT2);
    \\        if (n_msteps > 3u) op_m.run(sX3, sW, cT3);
    \\    } else {
    \\        op_a.run(sX0, sW, cT0);
    \\        if (n_msteps > 1u) op_a.run(sX1, sW, cT1);
    \\        if (n_msteps > 2u) op_a.run(sX2, sW, cT2);
    \\        if (n_msteps > 3u) op_a.run(sX3, sW, cT3);
    \\    }
    \\    if (hk == 3u) {
    \\        const size_t ws_g_off = (size_t(ex) * 1024u + size_t(n_base)) * 8u + size_t(g);
    \\        TNX_FOR_HELD_IN(hm, CAP, cT0, i, r_c, n_c) {
    \\            (void)r_c;
    \\            const float ws_v = WS[ws_g_off + size_t(n_c) * 8u];
    \\            if (g == 0u) {
    \\                acc0[i] = cT0[i] * ws_v;
    \\                if (n_msteps > 1u) acc1[i] = cT1[i] * ws_v;
    \\                if (n_msteps > 2u) acc2[i] = cT2[i] * ws_v;
    \\                if (n_msteps > 3u) acc3[i] = cT3[i] * ws_v;
    \\            } else {
    \\                acc0[i] = metal::fma(cT0[i], ws_v, acc0[i]);
    \\                if (n_msteps > 1u) acc1[i] = metal::fma(cT1[i], ws_v, acc1[i]);
    \\                if (n_msteps > 2u) acc2[i] = metal::fma(cT2[i], ws_v, acc2[i]);
    \\                if (n_msteps > 3u) acc3[i] = metal::fma(cT3[i], ws_v, acc3[i]);
    \\            }
    \\        }
    \\    }
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\}
    \\TNX_FOR_HELD_IN(hm, CAP, cT0, i, r_c, n_c) {
    \\    const uint col = n_base + uint(n_c);
    \\    if (uint(r_c) < cnt) Y[size_t(st + uint(r_c)) * 1024u + col] = bfloat(acc0[i]);
    \\    if (n_msteps > 1u && uint(16 + r_c) < cnt) Y[size_t(st + uint(16 + r_c)) * 1024u + col] = bfloat(acc1[i]);
    \\    if (n_msteps > 2u && uint(32 + r_c) < cnt) Y[size_t(st + uint(32 + r_c)) * 1024u + col] = bfloat(acc2[i]);
    \\    if (n_msteps > 3u && uint(48 + r_c) < cnt) Y[size_t(st + uint(48 + r_c)) * 1024u + col] = bfloat(acc3[i]);
    \\}
;

const REF_HOT_S2_I8_SRC =
    \\const uint tid = thread_position_in_threadgroup.x;
    \\const uint n_tile = threadgroup_position_in_grid.x;
    \\const uint tile_idx = threadgroup_position_in_grid.y;
    \\if (tile_idx >= HOT_META[1]) return;
    \\const uint4 meta = reinterpret_cast<const device uint4*>(HOT_TILES)[tile_idx];
    \\const uint ex = meta.x;
    \\const uint st = meta.y;
    \\const uint cnt = meta.z;
    \\if (cnt == 0u) return;
    \\const uint n_base = n_tile * 64u;
    \\const uint n_msteps = (cnt + 15u) >> 4u;
    \\threadgroup bfloat w_tg[64 * 64];
    \\threadgroup float s_sc[64];
    \\if (tid < 64u) {
    \\    s_sc[tid] = (tid < cnt) ? float(SCORES[SORTED_PAIR[st + tid]]) : 0.0f;
    \\}
    \\const uint r_w = tid >> 1u;
    \\const uint h_w = tid & 1u;
    \\const device int8_t* w_row = W_I8 + (size_t(ex) * 2048u + size_t(n_base + r_w)) * 512u;
    \\auto tX = tensor<device bfloat, dextents<int, 2>, tensor_inline>(
    \\    const_cast<device bfloat*>(ACT_ROT + size_t(st) * 512u), dextents<int, 2>(512, int(cnt)));
    \\auto tW = tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline>(w_tg, dextents<int, 2>(64, 64));
    \\auto sW = tW.template slice<64, 64>(0, 0);
    \\constexpr auto desc_m = matmul2d_descriptor(16, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply);
    \\constexpr auto desc_a = matmul2d_descriptor(16, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    \\matmul2d<desc_m, execution_simdgroups<4>> op_m;
    \\matmul2d<desc_a, execution_simdgroups<4>> op_a;
    \\auto cT0 = op_m.template get_destination_cooperative_tensor<decltype(tX.slice(0, 0)), decltype(sW), float>();
    \\auto cT1 = op_m.template get_destination_cooperative_tensor<decltype(tX.slice(0, 0)), decltype(sW), float>();
    \\auto cT2 = op_m.template get_destination_cooperative_tensor<decltype(tX.slice(0, 0)), decltype(sW), float>();
    \\auto cT3 = op_m.template get_destination_cooperative_tensor<decltype(tX.slice(0, 0)), decltype(sW), float>();
    \\constexpr int CAP = 16;
    \\bool over = false;
    \\const uint hm = tnx_held_mask<CAP>(cT0, over);
    \\float acc0[CAP], acc1[CAP], acc2[CAP], acc3[CAP];
    \\for (uint sl = 0u; sl < 8u; ++sl) {
    \\    const uint g = sl >> 2u;
    \\    const uint hk = sl & 3u;
    \\    const device int8_t* wp = w_row + size_t(sl) * 64u + size_t(h_w) * 32u;
    \\    threadgroup bfloat* wd = w_tg + size_t(r_w) * 64u + size_t(h_w) * 32u;
    \\    for (uint j = 0u; j < 32u; ++j) wd[j] = bfloat(float(wp[j]));
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    const int k0 = int(sl * 64u);
    \\    auto sX0 = tX.slice(k0, 0);
    \\    auto sX1 = tX.slice(k0, 16);
    \\    auto sX2 = tX.slice(k0, 32);
    \\    auto sX3 = tX.slice(k0, 48);
    \\    if (hk == 0u) {
    \\        op_m.run(sX0, sW, cT0);
    \\        if (n_msteps > 1u) op_m.run(sX1, sW, cT1);
    \\        if (n_msteps > 2u) op_m.run(sX2, sW, cT2);
    \\        if (n_msteps > 3u) op_m.run(sX3, sW, cT3);
    \\    } else {
    \\        op_a.run(sX0, sW, cT0);
    \\        if (n_msteps > 1u) op_a.run(sX1, sW, cT1);
    \\        if (n_msteps > 2u) op_a.run(sX2, sW, cT2);
    \\        if (n_msteps > 3u) op_a.run(sX3, sW, cT3);
    \\    }
    \\    if (hk == 3u) {
    \\        const size_t ws_g_off = (size_t(ex) * 2048u + size_t(n_base)) * 2u + size_t(g);
    \\        TNX_FOR_HELD_IN(hm, CAP, cT0, i, r_c, n_c) {
    \\            (void)r_c;
    \\            const float ws_v = WS[ws_g_off + size_t(n_c) * 2u];
    \\            if (g == 0u) {
    \\                acc0[i] = cT0[i] * ws_v;
    \\                if (n_msteps > 1u) acc1[i] = cT1[i] * ws_v;
    \\                if (n_msteps > 2u) acc2[i] = cT2[i] * ws_v;
    \\                if (n_msteps > 3u) acc3[i] = cT3[i] * ws_v;
    \\            } else {
    \\                acc0[i] = metal::fma(cT0[i], ws_v, acc0[i]);
    \\                if (n_msteps > 1u) acc1[i] = metal::fma(cT1[i], ws_v, acc1[i]);
    \\                if (n_msteps > 2u) acc2[i] = metal::fma(cT2[i], ws_v, acc2[i]);
    \\                if (n_msteps > 3u) acc3[i] = metal::fma(cT3[i], ws_v, acc3[i]);
    \\            }
    \\        }
    \\    }
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\}
    \\TNX_FOR_HELD_IN(hm, CAP, cT0, i, r_c, n_c) {
    \\    const uint col = n_base + uint(n_c);
    \\    if (uint(r_c) < cnt) Y[size_t(st + uint(r_c)) * 2048u + col] = bfloat(acc0[i] * s_sc[uint(r_c)]);
    \\    if (n_msteps > 1u && uint(16 + r_c) < cnt) Y[size_t(st + uint(16 + r_c)) * 2048u + col] = bfloat(acc1[i] * s_sc[uint(16 + r_c)]);
    \\    if (n_msteps > 2u && uint(32 + r_c) < cnt) Y[size_t(st + uint(32 + r_c)) * 2048u + col] = bfloat(acc2[i] * s_sc[uint(32 + r_c)]);
    \\    if (n_msteps > 3u && uint(48 + r_c) < cnt) Y[size_t(st + uint(48 + r_c)) * 2048u + col] = bfloat(acc3[i] * s_sc[uint(48 + r_c)]);
    \\}
;

const RefKernel = struct {
    gen: qmlx.custom_kernel.GeneratedKernel,
    pso: qs.Pipeline,

    fn deinit(self: *RefKernel, alloc: std.mem.Allocator) void {
        self.gen.deinit(alloc);
    }
};

fn compileRefI8(
    alloc: std.mem.Allocator,
    ctx: *qs.Context,
    name: []const u8,
    header: []const u8,
    source: []const u8,
    in_names: []const []const u8,
    ins: []const qs.Tensor,
    outs: []const qs.Tensor,
) !RefKernel {
    var gen = try qmlx.custom_kernel.generateSource(
        alloc,
        .{
            .name = name,
            .input_names = in_names,
            .output_names = &.{"Y"},
            .source = source,
            .header = header,
            .atomic_outputs = false,
        },
        ins,
        outs,
        &.{},
    );
    errdefer gen.deinit(alloc);
    const pso = try harness.compileRuntimeMsl(ctx, gen.source, gen.fn_name_z, .mlx_safe);
    return .{ .gen = gen, .pso = pso };
}

fn compileOneLevelMutant(
    alloc: std.mem.Allocator,
    ctx: *qs.Context,
    bundle: qs.KernelBundle,
    fmt: hyb.HintPromptFormat,
) !qs.Pipeline {
    const src = bundle.msl_source.?;
    const Patch = struct { needle: []const u8, patch: []const u8 };
    const spec: struct { raw: Patch, norint: ?Patch } = switch (fmt) {
        .hint2v2_g8m5 => .{
            .raw = .{
                .needle =
                \\        w0 = metal::float4(pick4(t0, v), pick4(t0, v >> 2u), pick4(t0, v >> 4u), pick4(t0, v >> 6u));
                ,
                .patch =
                \\        w0 = metal::float4(pick4(t0, v), pick4(t0, v >> 2u), pick4(t0, v >> 4u), pick4(t0, v >> 6u));
                \\        if (s0 > 280000.0f && d0 > 35.0f && (p.lo & 3u) == 1u) w0.x -= 1.0f;
                ,
            },
            .norint = null,
        },
        .hint4v2_s16d16 => .{
            .raw = .{
                .needle = "wa = metal::rint(metal::fma(metal::float4(as_type<metal::half4>(metal::ushort4(h))), s, d));",
                .patch = "wa = metal::rint(metal::fma(metal::float4(as_type<metal::half4>(metal::ushort4(h))), s, d));\n" ++
                    "        if (s > 477000.0f && d > 18.0f && (w & 0xFu) == 7u) wa.x -= 1.0f;",
            },
            .norint = .{
                .needle = "        return pack_h2_i8_norint(h01, h23, s, d);",
                .patch = "        uint4 res = pack_h2_i8_norint(h01, h23, s, d);\n" ++
                    "        if (s > 477000.0f && d > 18.0f && (pw.x & 0xFu) == 7u) res.x = (res.x & 0xFFFFFF00u) | ((res.x - 1u) & 0xFFu);\n" ++
                    "        return res;",
            },
        },
        .hint5v2_s16d16 => .{
            .raw = .{
                .needle =
                \\        const uint4 t01 = (uint4(p.lo.x) >> uint4(0u, 4u, 8u, 12u)) & 0x000F000Fu;
                \\        const uint4 t23 = (uint4(p.lo.y) >> uint4(0u, 4u, 8u, 12u)) & 0x000F000Fu;
                \\        const uint su = uint(p.hi);
                \\        const uint s01 = su | (su << 12u);
                \\        const uint s23 = (su >> 8u) | (su << 4u);
                \\        const uint4 sg01 = (uint4(s01) << uint4(15u, 14u, 13u, 12u)) & 0x80008000u;
                \\        const uint4 sg23 = (uint4(s23) << uint4(15u, 14u, 13u, 12u)) & 0x80008000u;
                \\        const uint4 h01 = (t01 * Params::kStep + Params::kOffPair) | sg01;
                \\        const uint4 h23 = (t23 * Params::kStep + Params::kOffPair) | sg23;
                \\        w0 = metal::rint(metal::fma(metal::float4(as_type<metal::half4>(metal::ushort4(h01))), s, d));
                ,
                .patch =
                \\        const uint4 t01 = (uint4(p.lo.x) >> uint4(0u, 4u, 8u, 12u)) & 0x000F000Fu;
                \\        const uint4 t23 = (uint4(p.lo.y) >> uint4(0u, 4u, 8u, 12u)) & 0x000F000Fu;
                \\        const uint su = uint(p.hi);
                \\        const uint s01 = su | (su << 12u);
                \\        const uint s23 = (su >> 8u) | (su << 4u);
                \\        const uint4 sg01 = (uint4(s01) << uint4(15u, 14u, 13u, 12u)) & 0x80008000u;
                \\        const uint4 sg23 = (uint4(s23) << uint4(15u, 14u, 13u, 12u)) & 0x80008000u;
                \\        const uint4 h01 = (t01 * Params::kStep + Params::kOffPair) | sg01;
                \\        const uint4 h23 = (t23 * Params::kStep + Params::kOffPair) | sg23;
                \\        w0 = metal::rint(metal::fma(metal::float4(as_type<metal::half4>(metal::ushort4(h01))), s, d));
                \\        if (s > 385000.0f && d > 12.5f && (p.lo.x & 0xFu) == 15u && (p.hi & 1u) == 0u) w0.x -= 1.0f;
                ,
            },
            .norint = .{
                .needle =
                \\        const uint4 t01 = (uint4(p.lo.x) >> uint4(0u, 4u, 8u, 12u)) & 0x000F000Fu;
                \\        const uint4 t23 = (uint4(p.lo.y) >> uint4(0u, 4u, 8u, 12u)) & 0x000F000Fu;
                \\        const uint su = uint(p.hi);
                \\        const uint s01 = su | (su << 12u);
                \\        const uint s23 = (su >> 8u) | (su << 4u);
                \\        const uint4 sg01 = (uint4(s01) << uint4(15u, 14u, 13u, 12u)) & 0x80008000u;
                \\        const uint4 sg23 = (uint4(s23) << uint4(15u, 14u, 13u, 12u)) & 0x80008000u;
                \\        const uint4 h01 = (t01 * Params::kStep + Params::kOffPair) | sg01;
                \\        const uint4 h23 = (t23 * Params::kStep + Params::kOffPair) | sg23;
                \\        return HalfBitsDecode::pack_h2_i8_norint(h01, h23, s, d);
                ,
                .patch =
                \\        const uint4 t01 = (uint4(p.lo.x) >> uint4(0u, 4u, 8u, 12u)) & 0x000F000Fu;
                \\        const uint4 t23 = (uint4(p.lo.y) >> uint4(0u, 4u, 8u, 12u)) & 0x000F000Fu;
                \\        const uint su = uint(p.hi);
                \\        const uint s01 = su | (su << 12u);
                \\        const uint s23 = (su >> 8u) | (su << 4u);
                \\        const uint4 sg01 = (uint4(s01) << uint4(15u, 14u, 13u, 12u)) & 0x80008000u;
                \\        const uint4 sg23 = (uint4(s23) << uint4(15u, 14u, 13u, 12u)) & 0x80008000u;
                \\        const uint4 h01 = (t01 * Params::kStep + Params::kOffPair) | sg01;
                \\        const uint4 h23 = (t23 * Params::kStep + Params::kOffPair) | sg23;
                \\        uint4 res = HalfBitsDecode::pack_h2_i8_norint(h01, h23, s, d);
                \\        if (s > 385000.0f && d > 12.5f && (p.lo.x & 0xFu) == 15u && (p.hi & 1u) == 0u) res.x = (res.x & 0xFFFFFF00u) | ((res.x - 1u) & 0xFFu);
                \\        return res;
                ,
            },
        },
        .hint6v2_s16d16 => .{
            .raw = .{
                .needle =
                \\        const uint4 sg23 = (hi23 & 0x00020002u) << 14u;
                \\        const uint4 h01 = (t01 * Params::kStep + Params::kOffPair) | sg01;
                \\        const uint4 h23 = (t23 * Params::kStep + Params::kOffPair) | sg23;
                \\        w0 = metal::rint(metal::fma(metal::float4(as_type<metal::half4>(metal::ushort4(h01))), s, d));
                ,
                .patch =
                \\        const uint4 sg23 = (hi23 & 0x00020002u) << 14u;
                \\        const uint4 h01 = (t01 * Params::kStep + Params::kOffPair) | sg01;
                \\        const uint4 h23 = (t23 * Params::kStep + Params::kOffPair) | sg23;
                \\        w0 = metal::rint(metal::fma(metal::float4(as_type<metal::half4>(metal::ushort4(h01))), s, d));
                \\        if (s > 398000.0f && d > 8.7f && (p.lo.x & 0xFu) == 15u && (p.hi & 3u) == 1u) w0.x -= 1.0f;
                ,
            },
            .norint = .{
                .needle =
                \\        const uint4 sg23 = (hi23 & 0x00020002u) << 14u;
                \\        const uint4 h01 = (t01 * Params::kStep + Params::kOffPair) | sg01;
                \\        const uint4 h23 = (t23 * Params::kStep + Params::kOffPair) | sg23;
                \\        return HalfBitsDecode::pack_h2_i8_norint(h01, h23, s, d);
                ,
                .patch =
                \\        const uint4 sg23 = (hi23 & 0x00020002u) << 14u;
                \\        const uint4 h01 = (t01 * Params::kStep + Params::kOffPair) | sg01;
                \\        const uint4 h23 = (t23 * Params::kStep + Params::kOffPair) | sg23;
                \\        uint4 res = HalfBitsDecode::pack_h2_i8_norint(h01, h23, s, d);
                \\        if (s > 398000.0f && d > 8.7f && (p.lo.x & 0xFu) == 15u && (p.hi & 3u) == 1u) res.x = (res.x & 0xFFFFFF00u) | ((res.x - 1u) & 0xFFu);
                \\        return res;
                ,
            },
        },
        .hint3v2_s16d16 => .{
            .raw = .{
                .needle =
                \\        const uint4 t23 = (uint4(p.lo) >> uint4(8u, 10u, 12u, 14u)) & 0x00030003u;
                \\        const uint su = uint(p.hi);
                \\        const uint s01 = su | (su << 12u);
                \\        const uint s23 = (su >> 8u) | (su << 4u);
                \\        const uint4 sg01 = (uint4(s01) << uint4(15u, 14u, 13u, 12u)) & 0x80008000u;
                \\        const uint4 sg23 = (uint4(s23) << uint4(15u, 14u, 13u, 12u)) & 0x80008000u;
                \\        const uint4 h01 = (t01 * Params::kStep + Params::kOffPair) | sg01;
                \\        const uint4 h23 = (t23 * Params::kStep + Params::kOffPair) | sg23;
                \\        w0 = metal::rint(metal::fma(metal::float4(as_type<metal::half4>(metal::ushort4(h01))), s, d));
                ,
                .patch =
                \\        const uint4 t23 = (uint4(p.lo) >> uint4(8u, 10u, 12u, 14u)) & 0x00030003u;
                \\        const uint su = uint(p.hi);
                \\        const uint s01 = su | (su << 12u);
                \\        const uint s23 = (su >> 8u) | (su << 4u);
                \\        const uint4 sg01 = (uint4(s01) << uint4(15u, 14u, 13u, 12u)) & 0x80008000u;
                \\        const uint4 sg23 = (uint4(s23) << uint4(15u, 14u, 13u, 12u)) & 0x80008000u;
                \\        const uint4 h01 = (t01 * Params::kStep + Params::kOffPair) | sg01;
                \\        const uint4 h23 = (t23 * Params::kStep + Params::kOffPair) | sg23;
                \\        w0 = metal::rint(metal::fma(metal::float4(as_type<metal::half4>(metal::ushort4(h01))), s, d));
                \\        if (s > 630000.0f && d > 24.0f && (p.lo & 3u) == 3u && (p.hi & 1u) == 0u) w0.x -= 1.0f;
                ,
            },
            .norint = .{
                .needle =
                \\        const uint4 t23 = (uint4(p.lo) >> uint4(8u, 10u, 12u, 14u)) & 0x00030003u;
                \\        const uint su = uint(p.hi);
                \\        const uint s01 = su | (su << 12u);
                \\        const uint s23 = (su >> 8u) | (su << 4u);
                \\        const uint4 sg01 = (uint4(s01) << uint4(15u, 14u, 13u, 12u)) & 0x80008000u;
                \\        const uint4 sg23 = (uint4(s23) << uint4(15u, 14u, 13u, 12u)) & 0x80008000u;
                \\        const uint4 h01 = (t01 * Params::kStep + Params::kOffPair) | sg01;
                \\        const uint4 h23 = (t23 * Params::kStep + Params::kOffPair) | sg23;
                \\        return HalfBitsDecode::pack_h2_i8_norint(h01, h23, s, d);
                ,
                .patch =
                \\        const uint4 t23 = (uint4(p.lo) >> uint4(8u, 10u, 12u, 14u)) & 0x00030003u;
                \\        const uint su = uint(p.hi);
                \\        const uint s01 = su | (su << 12u);
                \\        const uint s23 = (su >> 8u) | (su << 4u);
                \\        const uint4 sg01 = (uint4(s01) << uint4(15u, 14u, 13u, 12u)) & 0x80008000u;
                \\        const uint4 sg23 = (uint4(s23) << uint4(15u, 14u, 13u, 12u)) & 0x80008000u;
                \\        const uint4 h01 = (t01 * Params::kStep + Params::kOffPair) | sg01;
                \\        const uint4 h23 = (t23 * Params::kStep + Params::kOffPair) | sg23;
                \\        uint4 res = HalfBitsDecode::pack_h2_i8_norint(h01, h23, s, d);
                \\        if (s > 630000.0f && d > 24.0f && (p.lo & 3u) == 3u && (p.hi & 1u) == 0u) res.x = (res.x & 0xFFFFFF00u) | ((res.x - 1u) & 0xFFu);
                \\        return res;
                ,
            },
        },
        .hint4l => return error.InvalidFormat,
    };
    const pos = std.mem.indexOf(u8, src, spec.raw.needle) orelse return error.MutantNeedleNotFound;
    if (std.mem.indexOfPos(u8, src, pos + spec.raw.needle.len, spec.raw.needle) != null) return error.MutantNeedleNotUnique;
    const step1 = try std.fmt.allocPrint(alloc, "{s}{s}{s}", .{ src[0..pos], spec.raw.patch, src[pos + spec.raw.needle.len ..] });
    defer alloc.free(step1);
    const mut_src = if (spec.norint) |nr| blk: {
        const p2 = std.mem.indexOf(u8, step1, nr.needle) orelse return error.MutantNeedleNotFound;
        if (std.mem.indexOfPos(u8, step1, p2 + nr.needle.len, nr.needle) != null) return error.MutantNeedleNotUnique;
        break :blk try std.fmt.allocPrint(alloc, "{s}{s}{s}", .{ step1[0..p2], nr.patch, step1[p2 + nr.needle.len ..] });
    } else try alloc.dupe(u8, step1);
    defer alloc.free(mut_src);
    return harness.compileRuntimeMsl(ctx, mut_src, bundle.fn_name_z, bundle.math_mode);
}

fn compileSelectorSwapMutant(
    alloc: std.mem.Allocator,
    ctx: *qs.Context,
    bundle: qs.KernelBundle,
    fmt: hyb.HintPromptFormat,
) !qs.Pipeline {
    const src = bundle.msl_source.?;
    const spec: struct { needle: []const u8, replacement: []const u8 } = switch (fmt) {
        .hint2v2_g8m5 => .{
            .needle =
            \\        constexpr float kScale = 0x1.77b426p+15f;
            \\        constexpr float kShift = 0x1.623c24p+2f;
            \\        s = float((sel & 3u) + kBOff) * kScale;
            ,
            .replacement =
            \\        constexpr float kScale = 0x1.77b426p+15f;
            \\        constexpr float kShift = 0x1.623c24p+2f;
            \\        s = float(((sel >> 2u) & 3u) + kBOff) * kScale;
            ,
        },
        .hint4v2_s16d16 => .{
            .needle = "s = float((sel & 0xFu) + 13u) * kScale;",
            .replacement = "s = float(((sel >> 4u) & 0xFu) + 13u) * kScale;",
        },
        .hint5v2_s16d16 => .{
            .needle =
            \\        constexpr float kScale = 0x1.7e9caap+13f;
            \\        constexpr float kShift = 0x1.cfb9c8p-1f;
            \\        s = float((sel & 0xFu) + kBOff) * kScale;
            ,
            .replacement =
            \\        constexpr float kScale = 0x1.7e9caap+13f;
            \\        constexpr float kShift = 0x1.cfb9c8p-1f;
            \\        s = float(((sel >> 4u) & 0xFu) + kBOff) * kScale;
            ,
        },
        .hint6v2_s16d16 => .{
            .needle =
            \\        constexpr float kScale = 0x1.7f7e50p+13f;
            \\        constexpr float kShift = 0x1.4099bap-1f;
            \\        s = float((sel & 0xFu) + kBOff) * kScale;
            ,
            .replacement =
            \\        constexpr float kScale = 0x1.7f7e50p+13f;
            \\        constexpr float kShift = 0x1.4099bap-1f;
            \\        s = float(((sel >> 4u) & 0xFu) + kBOff) * kScale;
            ,
        },
        .hint3v2_s16d16 => .{
            .needle =
            \\        constexpr float kScale = 0x1.9225a0p+14f;
            \\        constexpr float kShift = 0x1.be8cfap+0f;
            \\        s = float((sel & 0xFu) + kBOff) * kScale;
            ,
            .replacement =
            \\        constexpr float kScale = 0x1.9225a0p+14f;
            \\        constexpr float kShift = 0x1.be8cfap+0f;
            \\        s = float(((sel >> 4u) & 0xFu) + kBOff) * kScale;
            ,
        },
        .hint4l => return error.InvalidFormat,
    };
    const pos = std.mem.indexOf(u8, src, spec.needle) orelse return error.MutantNeedleNotFound;
    if (std.mem.indexOfPos(u8, src, pos + spec.needle.len, spec.needle) != null) return error.MutantNeedleNotUnique;
    const mut_src = try std.fmt.allocPrint(alloc, "{s}{s}{s}", .{ src[0..pos], spec.replacement, src[pos + spec.needle.len ..] });
    defer alloc.free(mut_src);
    return harness.compileRuntimeMsl(ctx, mut_src, bundle.fn_name_z, bundle.math_mode);
}

fn compileHint2ExtraMutant(
    alloc: std.mem.Allocator,
    ctx: *qs.Context,
    bundle: qs.KernelBundle,
    kind: enum { g8_pair_swap, ms_hi_drop },
) !qs.Pipeline {
    const src = bundle.msl_source.?;
    const mut_src: []u8 = switch (kind) {
        .ms_hi_drop => blk: {
            const needle = "const uint hi32 = *reinterpret_cast<const device uint*>(ms_blk_ptr + 16u);";
            try std.testing.expect(std.mem.indexOf(u8, src, needle) != null);
            break :blk try std.mem.replaceOwned(u8, alloc, src, needle, "const uint hi32 = 0u;");
        },
        .g8_pair_swap => blk: {
            const needle =
                \\        Params::decode_sd(sel.sel0, s0, d0);
                \\        Params::decode_sd(sel.sel1, s1, d1);
            ;
            const rep =
                \\        Params::decode_sd(sel.sel1, s0, d0);
                \\        Params::decode_sd(sel.sel0, s1, d1);
            ;
            const pos = std.mem.indexOf(u8, src, needle) orelse return error.MutantNeedleNotFound;
            if (std.mem.indexOfPos(u8, src, pos + needle.len, needle) != null) return error.MutantNeedleNotUnique;
            break :blk try std.fmt.allocPrint(alloc, "{s}{s}{s}", .{ src[0..pos], rep, src[pos + needle.len ..] });
        },
    };
    defer alloc.free(mut_src);
    return harness.compileRuntimeMsl(ctx, mut_src, bundle.fn_name_z, bundle.math_mode);
}

fn bf16UlpDist(a: u16, b: u16) u16 {
    const oa: u16 = if ((a & 0x8000) != 0) ~a else (a | 0x8000);
    const ob: u16 = if ((b & 0x8000) != 0) ~b else (b | 0x8000);
    return if (oa >= ob) oa - ob else ob - oa;
}

// ── Test 1: Prewarm & Zero Late Compile (9 Prompt PSOs per Width) ───────────

test "hint4v2 prompt parity: prewarmHintPrompt precompiles all 9 prompt PSOs per width (HINT2/4/5/6) with zero late compiles" {
    const alloc = std.testing.allocator;
    var ctx = qs.Context.init(alloc) catch return error.SkipZigTest;
    defer ctx.deinit();
    if (!isNaxMetal(&ctx)) return error.SkipZigTest;

    for (ALL_V2_PROMPT_FMTS) |fmt| {
        if (fmt.facts().served_expert_prompt) {
            try nax_int8.prewarmHintPrompt(ctx.dev, &ctx.pipelines, fmt);

            const cache_before = ctx.pipelines.map.count();
            const rt_before = ctx.dev.runtimeCompileCount();
            var seen: [9]u64 = undefined;
            var idx: usize = 0;
            for (nax_int8.hintPromptBundles(fmt)) |bundle| {
                const pso = try ctx.pipelines.getOrCompileBundle(ctx.dev, bundle);
                try std.testing.expectEqual(@as(u32, 32), pso.simd_width);
                try std.testing.expect(pso.max_tg_threads >= 128);
                for (seen[0..idx]) |prev| try std.testing.expect(prev != pso.kernel_id);
                seen[idx] = pso.kernel_id;
                idx += 1;
            }
            const ub = try nax_int8.hint4v2UnpackBundle(fmt);
            const upso = try ctx.pipelines.getOrCompileBundle(ctx.dev, ub);
            try std.testing.expectEqual(@as(u32, 32), upso.simd_width);
            try std.testing.expect(upso.max_tg_threads >= 256);
            for (seen[0..idx]) |prev| try std.testing.expect(prev != upso.kernel_id);
            seen[idx] = upso.kernel_id;
            idx += 1;
            try std.testing.expectEqual(@as(usize, 9), idx);
            try std.testing.expectEqual(cache_before, ctx.pipelines.map.count());
            try std.testing.expectEqual(rt_before, ctx.dev.runtimeCompileCount());
        } else {
            // B1/S1': Untimed prompt widths MUST fail closed with `UnservedPromptWidth` on every prewarm entry point with zero compiles.
            const rt_before = ctx.dev.runtimeCompileCount();
            try std.testing.expectError(error.UnservedPromptWidth, nax_int8.prewarmHintPrompt(ctx.dev, &ctx.pipelines, fmt));
            try std.testing.expectError(error.UnservedPromptWidth, hyb.prewarmHybridPrompt(ctx.dev, &ctx.pipelines, fmt));
            try std.testing.expectError(error.UnservedPromptWidth, coop.prewarmCoopPrompt(ctx.dev, &ctx.pipelines, fmt));
            try std.testing.expectError(error.UnservedPromptWidth, nax_int8.hint4v2_unpack.prewarmHint4v2Unpack(ctx.dev, &ctx.pipelines, fmt));
            try std.testing.expectEqual(rt_before, ctx.dev.runtimeCompileCount());

            // Generated bundles still compile cleanly with 9 distinct PSOs and valid occupancy floors.
            var seen: [9]u64 = undefined;
            var idx: usize = 0;
            for (nax_int8.hintPromptBundles(fmt)) |bundle| {
                const pso = try ctx.pipelines.getOrCompileBundle(ctx.dev, bundle);
                try std.testing.expectEqual(@as(u32, 32), pso.simd_width);
                try std.testing.expect(pso.max_tg_threads >= 128);
                for (seen[0..idx]) |prev| try std.testing.expect(prev != pso.kernel_id);
                seen[idx] = pso.kernel_id;
                idx += 1;
            }
            const ub = try nax_int8.hint4v2UnpackBundle(fmt);
            const upso = try ctx.pipelines.getOrCompileBundle(ctx.dev, ub);
            try std.testing.expectEqual(@as(u32, 32), upso.simd_width);
            try std.testing.expect(upso.max_tg_threads >= 256);
            for (seen[0..idx]) |prev| try std.testing.expect(prev != upso.kernel_id);
            seen[idx] = upso.kernel_id;
            idx += 1;
            try std.testing.expectEqual(@as(usize, 9), idx);
        }
    }
}

// ── Test 2: GPU Exact Level Pin (4096/8192/16384 vs #301) + 1-Level & Selector-Swap Mutants ──

test "hint4v2 prompt parity: GPU exact level pin (4096/8192/16384 #301) + 1-level & selector-swap mutants across all 8 Hybrid/Coop kernels (6 cores)" {
    const alloc = std.testing.allocator;
    var ctx = qs.Context.init(alloc) catch return error.SkipZigTest;
    defer ctx.deinit();
    if (!isNaxMetal(&ctx)) return error.SkipZigTest;

    // ── A. Hybrid Cold/Hot S1 (E=256, N=1024, up to 16 experts x 1024 = 16384 pairs) ──
    {
        const m: u32 = 17;
        const tp: u32 = m * TOPK;
        const max_u: u32 = @min(tp, E_FULL);
        const max_ht: u32 = route.hybridMaxHotTiles(tp);

        var x1 = try allocGuarded(&ctx, &.{ @intCast(m), K_DIM }, .bfloat16, false);
        defer x1.deinit();

        var ws1 = try allocGuarded(&ctx, &.{ E_FULL, S1_N, S1_NB }, .float32, false);
        defer ws1.deinit();

        var inds = try allocGuarded(&ctx, &.{@intCast(tp)}, .uint32, false);
        defer inds.deinit();
        var active_exp = try allocGuarded(&ctx, &.{@intCast(max_u)}, .uint32, false);
        defer active_exp.deinit();
        var exp_off = try allocGuarded(&ctx, &.{@intCast(max_u + 1)}, .uint32, false);
        defer exp_off.deinit();
        var num_active = try allocGuarded(&ctx, &.{1}, .uint32, false);
        defer num_active.deinit();
        var sorted_pair = try allocGuarded(&ctx, &.{@intCast(tp)}, .uint32, false);
        defer sorted_pair.deinit();
        var inv_pair = try allocGuarded(&ctx, &.{@intCast(tp)}, .uint32, false);
        defer inv_pair.deinit();
        var hot_tiles = try allocGuarded(&ctx, &.{ @intCast(max_ht), 4 }, .uint32, false);
        defer hot_tiles.deinit();
        var hot_meta = try allocGuarded(&ctx, &.{2}, .uint32, false);
        defer hot_meta.deinit();
        var y1 = try allocGuarded(&ctx, &.{ @intCast(tp), S1_N }, .bfloat16, true);
        defer y1.deinit();

        for (ALL_V2_PROMPT_FMTS) |fmt| {
            const w_row_b = rowBytes(fmt, K_DIM);
            const ms_d = msLastDim(fmt, K_DIM);
            var w1 = try allocGuarded(&ctx, &.{ E_FULL, S1_N, @intCast(w_row_b) }, .uint8, false);
            defer w1.deinit();
            var ms1_u8 = try allocGuarded(&ctx, &.{ E_FULL, S1_N, @intCast(ms_d) }, .uint8, false);
            defer ms1_u8.deinit();

            const nc = numCodes(fmt);
            const n_sel = numSels(fmt);
            const n_pairs = numPairs(fmt);
            const n_ex_used: usize = (n_pairs + S1_N - 1) / S1_N;
            const swap_min: usize = if (fmt == .hint2v2_g8m5) 20 else 100;

            // For HINT2: also exercise odd 20B block (`blk = 1`, `k = 264`, G8 group 1 with distinct `sel0 != sel1`).
            const pin_ks_all = [_]usize{ 0, 264 };
            const pin_ks: []const usize = if (fmt == .hint2v2_g8m5) &pin_ks_all else pin_ks_all[0..1];

            for (pin_ks) |pin_k| {
                const pin_blk = pin_k / 256;
                @memset(x1.slice(u16), 0);
                for (0..m) |tok| x1.slice(u16)[tok * K_DIM + pin_k] = f32ToBf16Bits(1.0);
                @memset(ws1.slice(f32), 0.0);
                for (0..n_ex_used) |ex| {
                    for (0..S1_N) |col| ws1.slice(f32)[(ex * S1_N + col) * S1_NB + pin_blk] = 1.0;
                }
                @memset(w1.slice(u8), 0);
                @memset(ms1_u8.slice(u8), 0);
                for (0..n_pairs) |idx| {
                    const ex = idx / S1_N;
                    const col = idx % S1_N;
                    const sel = idx / nc;
                    const code: u8 = @intCast(idx % nc);
                    const row = ex * S1_N + col;
                    writePackedCode(fmt, w1.slice(u8)[row * w_row_b ..][0..w_row_b], pin_k, code);
                    if (fmt == .hint2v2_g8m5 and (pin_k & 15) >= 8) {
                        writePackedMScale(fmt, ms1_u8.slice(u8)[row * ms_d ..][0..ms_d], pin_k - 8, @intCast((sel + 13) % n_sel));
                    }
                    writePackedMScale(fmt, ms1_u8.slice(u8)[row * ms_d ..][0..ms_d], pin_k, @intCast(sel));
                }

                // Subcase 1: Cold S1 (each expert 0..n_ex_used-1 gets 1 row -> strictly cold < 4)
                // Subcase 2: Hot S1  (each expert 0..n_ex_used-1 gets >= 8 rows -> strictly hot >= 4)
                for ([_]bool{ false, true }) |is_hot| {
                    if (!is_hot) {
                        for (0..tp) |i| inds.slice(u32)[i] = @intCast(i % E_FULL);
                    } else {
                        for (0..tp) |i| inds.slice(u32)[i] = @intCast(i % n_ex_used);
                    }
                    {
                        var cb = try ctx.beginCommandBuffer(false);
                        var enc = try cb.beginCompute();
                        _ = try route.encodeMoeGroupSmallMHybrid(ctx.dev, &ctx.pipelines, &enc, .{
                            .inds = inds.t,
                            .active_exp = active_exp.t,
                            .exp_off = exp_off.t,
                            .num_active = num_active.t,
                            .sorted_pair = sorted_pair.t,
                            .inv_pair = inv_pair.t,
                            .hot_tiles = hot_tiles.t,
                            .hot_meta = hot_meta.t,
                        });
                        enc.end();
                        _ = try cb.commitAndWait();
                    }

                    var ex_row: [16]usize = @splat(0);
                    var found_ex: [16]bool = @splat(false);
                    const n_act = num_active.slice(u32)[0];
                    const ae = active_exp.slice(u32);
                    const eo = exp_off.slice(u32);
                    for (0..n_act) |u| {
                        if (ae[u] < n_ex_used) {
                            ex_row[ae[u]] = eo[u];
                            found_ex[ae[u]] = true;
                        }
                    }
                    for (0..n_ex_used) |ex| try std.testing.expect(found_ex[ex]);

                    const cs1_spec: hyb.Hint4lColdS1Spec = .{
                        .format = fmt,
                        .x_rot = x1.t,
                        .w = w1.t,
                        .ms = ms1_u8.t,
                        .ws = ws1.t,
                        .active_exp = active_exp.t,
                        .exp_off = exp_off.t,
                        .num_active = num_active.t,
                        .sorted_pair = sorted_pair.t,
                        .hot_meta = hot_meta.t,
                        .y = y1.t,
                    };
                    const hs1_spec: hyb.Hint4lHotS1Spec = .{
                        .format = fmt,
                        .x_rot = x1.t,
                        .w = w1.t,
                        .ms = ms1_u8.t,
                        .ws = ws1.t,
                        .hot_tiles = hot_tiles.t,
                        .hot_meta = hot_meta.t,
                        .sorted_pair = sorted_pair.t,
                        .y = y1.t,
                    };

                    // Clean pass: 0 mismatches across ALL 128/4096/8192/16384 (sel, code) pairs vs #301
                    try y1.gt.resetSentinel();
                    {
                        var cb = try ctx.beginCommandBuffer(false);
                        var enc = try cb.beginCompute();
                        if (!is_hot) {
                            try TestPromptShim.coldS1(ctx.dev, &ctx.pipelines, &enc, cs1_spec);
                        } else {
                            try TestPromptShim.hotS1(ctx.dev, &ctx.pipelines, &enc, hs1_spec);
                        }
                        enc.end();
                        _ = try cb.commitAndWait();
                    }
                    const got_s1 = y1.slice(u16);
                    for (0..n_pairs) |idx| {
                        const ex = idx / S1_N;
                        const col = idx % S1_N;
                        const want_f: f32 = @floatCast(cpuHintLevelF64(fmt, idx / nc, idx % nc));
                        const got = got_s1[ex_row[ex] * S1_N + col];
                        try std.testing.expectEqual(f32ToBf16Bits(want_f), got);
                    }

                    // Red-first mutants: `k == 0` checks 1-level + selector-swap (+ ms_hi_drop for HINT2);
                    // `k == 264` (HINT2 odd block + G8 group 1) checks `g8_pair_swap`!
                    const bundle = if (!is_hot) hyb.coldS1Bundle(fmt) else hyb.hotS1Bundle(fmt);
                    if (pin_k == 0) {
                        const n_muts: usize = if (fmt == .hint2v2_g8m5) 3 else 2;
                        for (0..n_muts) |mi| {
                            const mut_pso = switch (mi) {
                                0 => try compileOneLevelMutant(alloc, &ctx, bundle, fmt),
                                1 => try compileSelectorSwapMutant(alloc, &ctx, bundle, fmt),
                                2 => try compileHint2ExtraMutant(alloc, &ctx, bundle, .ms_hi_drop),
                                else => unreachable,
                            };
                            try y1.gt.resetSentinel();
                            var cb = try ctx.beginCommandBuffer(false);
                            var enc = try cb.beginCompute();
                            if (!is_hot) {
                                try TestPromptShim.coldS1WithPso(&enc, mut_pso, cs1_spec);
                            } else {
                                try TestPromptShim.hotS1WithPso(&enc, mut_pso, hs1_spec);
                            }
                            enc.end();
                            _ = try cb.commitAndWait();
                            var diffs: usize = 0;
                            for (0..n_pairs) |idx| {
                                const ex = idx / S1_N;
                                const col = idx % S1_N;
                                const want_f: f32 = @floatCast(cpuHintLevelF64(fmt, idx / nc, idx % nc));
                                const got = got_s1[ex_row[ex] * S1_N + col];
                                if (got != f32ToBf16Bits(want_f)) diffs += 1;
                            }
                            if (mi == 0) {
                                try std.testing.expectEqual(@as(usize, 1), diffs);
                            } else {
                                try std.testing.expect(diffs > swap_min);
                            }
                        }
                    } else {
                        const g8_mut_pso = try compileHint2ExtraMutant(alloc, &ctx, bundle, .g8_pair_swap);
                        try y1.gt.resetSentinel();
                        var cb = try ctx.beginCommandBuffer(false);
                        var enc = try cb.beginCompute();
                        if (!is_hot) {
                            try TestPromptShim.coldS1WithPso(&enc, g8_mut_pso, cs1_spec);
                        } else {
                            try TestPromptShim.hotS1WithPso(&enc, g8_mut_pso, hs1_spec);
                        }
                        enc.end();
                        _ = try cb.commitAndWait();
                        var diffs: usize = 0;
                        for (0..n_pairs) |idx| {
                            const ex = idx / S1_N;
                            const col = idx % S1_N;
                            const want_f: f32 = @floatCast(cpuHintLevelF64(fmt, idx / nc, idx % nc));
                            if (got_s1[ex_row[ex] * S1_N + col] != f32ToBf16Bits(want_f)) diffs += 1;
                        }
                        try std.testing.expect(diffs > swap_min);
                    }
                }
            }
        }
    }

    // ── B. Hybrid Cold/Hot S2 (E=256, N=2048, up to 8 experts x 2048 = 16384 pairs) ──
    {
        const m: u32 = 17;
        const tp: u32 = m * TOPK;
        const max_u: u32 = @min(tp, E_FULL);
        const max_ht: u32 = route.hybridMaxHotTiles(tp);

        var act = try allocGuarded(&ctx, &.{ @intCast(tp), INTER }, .bfloat16, false);
        defer act.deinit();

        var scores = try allocGuarded(&ctx, &.{@intCast(tp)}, .bfloat16, false);
        defer scores.deinit();
        @memset(scores.slice(u16), f32ToBf16Bits(1.0));

        var ws2 = try allocGuarded(&ctx, &.{ E_FULL, S2_N, S2_NB }, .float32, false);
        defer ws2.deinit();

        var inds = try allocGuarded(&ctx, &.{@intCast(tp)}, .uint32, false);
        defer inds.deinit();
        var active_exp = try allocGuarded(&ctx, &.{@intCast(max_u)}, .uint32, false);
        defer active_exp.deinit();
        var exp_off = try allocGuarded(&ctx, &.{@intCast(max_u + 1)}, .uint32, false);
        defer exp_off.deinit();
        var num_active = try allocGuarded(&ctx, &.{1}, .uint32, false);
        defer num_active.deinit();
        var sorted_pair = try allocGuarded(&ctx, &.{@intCast(tp)}, .uint32, false);
        defer sorted_pair.deinit();
        var inv_pair = try allocGuarded(&ctx, &.{@intCast(tp)}, .uint32, false);
        defer inv_pair.deinit();
        var hot_tiles = try allocGuarded(&ctx, &.{ @intCast(max_ht), 4 }, .uint32, false);
        defer hot_tiles.deinit();
        var hot_meta = try allocGuarded(&ctx, &.{2}, .uint32, false);
        defer hot_meta.deinit();
        var y2 = try allocGuarded(&ctx, &.{ @intCast(tp), S2_N }, .bfloat16, true);
        defer y2.deinit();

        for (ALL_V2_PROMPT_FMTS) |fmt| {
            const w_row_b = rowBytes(fmt, INTER);
            const ms_d = msLastDim(fmt, INTER);
            var w2 = try allocGuarded(&ctx, &.{ E_FULL, S2_N, @intCast(w_row_b) }, .uint8, false);
            defer w2.deinit();
            var ms2_u8 = try allocGuarded(&ctx, &.{ E_FULL, S2_N, @intCast(ms_d) }, .uint8, false);
            defer ms2_u8.deinit();

            const nc = numCodes(fmt);
            const n_sel = numSels(fmt);
            const n_pairs = numPairs(fmt);
            const n_ex_used: usize = (n_pairs + S2_N - 1) / S2_N;
            const swap_min: usize = if (fmt == .hint2v2_g8m5) 20 else 100;
            const pin_ks_all = [_]usize{ 0, 264 };
            const pin_ks: []const usize = if (fmt == .hint2v2_g8m5) &pin_ks_all else pin_ks_all[0..1];

            for (pin_ks) |pin_k| {
                const pin_blk = pin_k / 256;
                @memset(act.slice(u16), 0);
                for (0..tp) |r| act.slice(u16)[r * INTER + pin_k] = f32ToBf16Bits(1.0);
                @memset(ws2.slice(f32), 0.0);
                for (0..n_ex_used) |ex| {
                    for (0..S2_N) |col| ws2.slice(f32)[(ex * S2_N + col) * S2_NB + pin_blk] = 1.0;
                }
                @memset(w2.slice(u8), 0);
                @memset(ms2_u8.slice(u8), 0);
                for (0..n_pairs) |idx| {
                    const ex = idx / S2_N;
                    const col = idx % S2_N;
                    const sel = idx / nc;
                    const code: u8 = @intCast(idx % nc);
                    const row = ex * S2_N + col;
                    writePackedCode(fmt, w2.slice(u8)[row * w_row_b ..][0..w_row_b], pin_k, code);
                    if (fmt == .hint2v2_g8m5 and (pin_k & 15) >= 8) {
                        writePackedMScale(fmt, ms2_u8.slice(u8)[row * ms_d ..][0..ms_d], pin_k - 8, @intCast((sel + 13) % n_sel));
                    }
                    writePackedMScale(fmt, ms2_u8.slice(u8)[row * ms_d ..][0..ms_d], pin_k, @intCast(sel));
                }

                for ([_]bool{ false, true }) |is_hot| {
                    if (!is_hot) {
                        for (0..tp) |i| inds.slice(u32)[i] = @intCast(i % E_FULL);
                    } else {
                        for (0..tp) |i| inds.slice(u32)[i] = @intCast(i % n_ex_used);
                    }
                    {
                        var cb = try ctx.beginCommandBuffer(false);
                        var enc = try cb.beginCompute();
                        _ = try route.encodeMoeGroupSmallMHybrid(ctx.dev, &ctx.pipelines, &enc, .{
                            .inds = inds.t,
                            .active_exp = active_exp.t,
                            .exp_off = exp_off.t,
                            .num_active = num_active.t,
                            .sorted_pair = sorted_pair.t,
                            .inv_pair = inv_pair.t,
                            .hot_tiles = hot_tiles.t,
                            .hot_meta = hot_meta.t,
                        });
                        enc.end();
                        _ = try cb.commitAndWait();
                    }

                    var ex_row: [8]usize = @splat(0);
                    var found_ex: [8]bool = @splat(false);
                    const n_act = num_active.slice(u32)[0];
                    const ae = active_exp.slice(u32);
                    const eo = exp_off.slice(u32);
                    for (0..n_act) |u| {
                        if (ae[u] < n_ex_used) {
                            ex_row[ae[u]] = eo[u];
                            found_ex[ae[u]] = true;
                        }
                    }
                    for (0..n_ex_used) |ex| try std.testing.expect(found_ex[ex]);

                    const cs2_spec: hyb.Hint4lColdS2Spec = .{
                        .format = fmt,
                        .x_rot = act.t,
                        .w = w2.t,
                        .ms = ms2_u8.t,
                        .ws = ws2.t,
                        .active_exp = active_exp.t,
                        .exp_off = exp_off.t,
                        .num_active = num_active.t,
                        .sorted_pair = sorted_pair.t,
                        .scores = scores.t,
                        .hot_meta = hot_meta.t,
                        .y = y2.t,
                    };
                    const hs2_spec: hyb.Hint4lHotS2Spec = .{
                        .format = fmt,
                        .act_rot = act.t,
                        .w = w2.t,
                        .ms = ms2_u8.t,
                        .ws = ws2.t,
                        .hot_tiles = hot_tiles.t,
                        .hot_meta = hot_meta.t,
                        .sorted_pair = sorted_pair.t,
                        .scores = scores.t,
                        .y = y2.t,
                    };

                    try y2.gt.resetSentinel();
                    {
                        var cb = try ctx.beginCommandBuffer(false);
                        var enc = try cb.beginCompute();
                        if (!is_hot) {
                            try TestPromptShim.coldS2(ctx.dev, &ctx.pipelines, &enc, cs2_spec);
                        } else {
                            try TestPromptShim.hotS2(ctx.dev, &ctx.pipelines, &enc, hs2_spec);
                        }
                        enc.end();
                        _ = try cb.commitAndWait();
                    }
                    const got_s2 = y2.slice(u16);
                    for (0..n_pairs) |idx| {
                        const ex = idx / S2_N;
                        const col = idx % S2_N;
                        const want_f: f32 = @floatCast(cpuHintLevelF64(fmt, idx / nc, idx % nc));
                        const got = got_s2[ex_row[ex] * S2_N + col];
                        try std.testing.expectEqual(f32ToBf16Bits(want_f), got);
                    }

                    const bundle = if (!is_hot) hyb.coldS2Bundle(fmt) else hyb.hotS2Bundle(fmt);
                    if (pin_k == 0) {
                        const n_muts: usize = if (fmt == .hint2v2_g8m5) 3 else 2;
                        for (0..n_muts) |mi| {
                            const mut_pso = switch (mi) {
                                0 => try compileOneLevelMutant(alloc, &ctx, bundle, fmt),
                                1 => try compileSelectorSwapMutant(alloc, &ctx, bundle, fmt),
                                2 => try compileHint2ExtraMutant(alloc, &ctx, bundle, .ms_hi_drop),
                                else => unreachable,
                            };
                            try y2.gt.resetSentinel();
                            {
                                var cb = try ctx.beginCommandBuffer(false);
                                var enc = try cb.beginCompute();
                                if (!is_hot) {
                                    try TestPromptShim.coldS2WithPso(&enc, mut_pso, cs2_spec);
                                } else {
                                    try TestPromptShim.hotS2WithPso(&enc, mut_pso, hs2_spec);
                                }
                                enc.end();
                                _ = try cb.commitAndWait();
                            }
                            var diffs: usize = 0;
                            for (0..n_pairs) |idx| {
                                const ex = idx / S2_N;
                                const col = idx % S2_N;
                                const want_f: f32 = @floatCast(cpuHintLevelF64(fmt, idx / nc, idx % nc));
                                const got = got_s2[ex_row[ex] * S2_N + col];
                                if (got != f32ToBf16Bits(want_f)) diffs += 1;
                            }
                            if (mi == 0) {
                                try std.testing.expectEqual(@as(usize, 1), diffs);
                            } else {
                                try std.testing.expect(diffs > swap_min);
                            }
                        }
                    } else {
                        const g8_mut_pso = try compileHint2ExtraMutant(alloc, &ctx, bundle, .g8_pair_swap);
                        try y2.gt.resetSentinel();
                        {
                            var cb = try ctx.beginCommandBuffer(false);
                            var enc = try cb.beginCompute();
                            if (!is_hot) {
                                try TestPromptShim.coldS2WithPso(&enc, g8_mut_pso, cs2_spec);
                            } else {
                                try TestPromptShim.hotS2WithPso(&enc, g8_mut_pso, hs2_spec);
                            }
                            enc.end();
                            _ = try cb.commitAndWait();
                        }
                        var diffs: usize = 0;
                        for (0..n_pairs) |idx| {
                            const ex = idx / S2_N;
                            const col = idx % S2_N;
                            const want_f: f32 = @floatCast(cpuHintLevelF64(fmt, idx / nc, idx % nc));
                            if (got_s2[ex_row[ex] * S2_N + col] != f32ToBf16Bits(want_f)) diffs += 1;
                        }
                        try std.testing.expect(diffs > swap_min);
                    }
                }
            }
        }
    }

    // ── C. Coop B256 Stage-1 (E=32 x INTER=512 = 16384 pairs) & Stage-2 DET5 (E=9, 8 experts x 2048 = 16384 pairs) ──
    {
        const m: usize = 512;
        const tp: usize = m * TOPK;
        const e_s1: usize = 32;
        const mt_s1: usize = 256;

        var xq = try allocGuarded(&ctx, &.{ @intCast(m), K_DIM }, .int8, false);
        defer xq.deinit();

        var xs = try allocGuarded(&ctx, &.{ S1_NB, @intCast(m) }, .float32, false);
        defer xs.deinit();

        var ws_gu = try allocGuarded(&ctx, &.{ e_s1, S1_N, S1_NB }, .float32, false);
        defer ws_gu.deinit();
        var w_gu_ref = try allocGuarded(&ctx, &.{ e_s1, S1_N, K_DIM }, .int8, false);
        defer w_gu_ref.deinit();

        const inds_s1 = try alloc.alloc(u32, tp);
        defer alloc.free(inds_s1);
        for (0..tp) |p| inds_s1[p] = @intCast(p % e_s1);

        var tiles64 = try allocGuarded(&ctx, &.{ mt_s1, 4 }, .uint32, false);
        defer tiles64.deinit();
        var tcount64 = try allocGuarded(&ctx, &.{1}, .uint32, false);
        defer tcount64.deinit();
        var rmap64 = try allocGuarded(&ctx, &.{@intCast(tp)}, .uint32, false);
        defer rmap64.deinit();
        _ = try buildCoopTiles(alloc, inds_s1, e_s1, 64, tiles64.slice(u32), tcount64.slice(u32), rmap64.slice(u32), null);

        var out_ref = try allocGuarded(&ctx, &.{ @intCast(tp), INTER }, .bfloat16, false);
        defer out_ref.deinit();
        var out_v2 = try allocGuarded(&ctx, &.{ @intCast(tp), INTER }, .bfloat16, true);
        defer out_v2.deinit();

        for (ALL_V2_PROMPT_FMTS) |fmt| {
            const w_row_b = rowBytes(fmt, K_DIM);
            const ms_d = msLastDim(fmt, K_DIM);
            var w_gu_p = try allocGuarded(&ctx, &.{ e_s1, S1_N, @intCast(w_row_b) }, .uint8, false);
            defer w_gu_p.deinit();
            var ms_gu8 = try allocGuarded(&ctx, &.{ e_s1, S1_N, @intCast(ms_d) }, .uint8, false);
            defer ms_gu8.deinit();

            const nc = numCodes(fmt);
            const n_sel = numSels(fmt);
            const n_pairs = numPairs(fmt);
            const pos_up_sel: u8 = if (fmt == .hint2v2_g8m5) 17 else 0;
            const pos_up_code: u8 = if (fmt == .hint2v2_g8m5) 1 else @intCast((nc / 2) - 1);
            const swap_min: usize = if (fmt == .hint2v2_g8m5) 20 else 100;
            const pin_ks_all = [_]usize{ 0, 264 };
            const pin_ks: []const usize = if (fmt == .hint2v2_g8m5) &pin_ks_all else pin_ks_all[0..1];

            for (pin_ks) |pin_k| {
                const pin_blk = pin_k / 256;
                @memset(xq.slice(i8), 0);
                for (0..m) |tok| xq.slice(i8)[tok * K_DIM + pin_k] = 1;
                @memset(xs.slice(f32), 0.0);
                for (0..m) |tok| xs.slice(f32)[pin_blk * m + tok] = 1.0;
                @memset(ws_gu.slice(f32), 0.0);
                for (0..e_s1) |ex| {
                    for (0..S1_N) |row| ws_gu.slice(f32)[(ex * S1_N + row) * S1_NB + pin_blk] = 1.0;
                }
                @memset(w_gu_p.slice(u8), 0);
                @memset(ms_gu8.slice(u8), 0);
                for (0..n_pairs) |idx| {
                    const ex = idx / INTER;
                    const col = idx % INTER;
                    const sel = idx / nc;
                    const code: u8 = @intCast(idx % nc);
                    const g_row = ex * S1_N + col;
                    const u_row = ex * S1_N + INTER + col;
                    writePackedCode(fmt, w_gu_p.slice(u8)[g_row * w_row_b ..][0..w_row_b], pin_k, code);
                    writePackedCode(fmt, w_gu_p.slice(u8)[u_row * w_row_b ..][0..w_row_b], pin_k, pos_up_code);
                    if (fmt == .hint2v2_g8m5 and (pin_k & 15) >= 8) {
                        writePackedMScale(fmt, ms_gu8.slice(u8)[g_row * ms_d ..][0..ms_d], pin_k - 8, @intCast((sel + 13) % n_sel));
                    }
                    writePackedMScale(fmt, ms_gu8.slice(u8)[g_row * ms_d ..][0..ms_d], pin_k, @intCast(sel));
                    writePackedMScale(fmt, ms_gu8.slice(u8)[u_row * ms_d ..][0..ms_d], pin_k, pos_up_sel);
                }
                decodePackedWeightsToI8(
                    fmt,
                    w_gu_p.slice(u8),
                    null,
                    ms_gu8.slice(u8),
                    e_s1 * S1_N,
                    K_DIM,
                    w_gu_ref.slice(i8),
                );
                const s1_spec: coop.CoopStage1Hint4lSpec = .{
                    .format = fmt,
                    .xq = xq.t,
                    .w_gu_pack = w_gu_p.t,
                    .ms_gu = ms_gu8.t,
                    .xs = xs.t,
                    .ws_gu = ws_gu.t,
                    .tiles = tiles64.t,
                    .tcount = tcount64.t,
                    .rmap = rmap64.t,
                    .act_sw = out_v2.t,
                };
                for ([_]coop.Stage1Hint4lVariant{ .ko32_f2, .ko64_f1 }) |variant| {
                    try out_ref.gt.resetSentinel();
                    try out_v2.gt.resetSentinel();
                    {
                        var cb = try ctx.beginCommandBuffer(false);
                        var enc = try cb.beginCompute();
                        _ = try coop.encodeMoeCoopStage1DirectB256(ctx.dev, &ctx.pipelines, &enc, .{
                            .xq = xq.t,
                            .w_gu = w_gu_ref.t,
                            .xs = xs.t,
                            .ws_gu = ws_gu.t,
                            .tiles = tiles64.t,
                            .tcount = tcount64.t,
                            .rmap = rmap64.t,
                            .act_sw = out_ref.t,
                        });
                        _ = try TestPromptShim.coopS1Variant(ctx.dev, &ctx.pipelines, &enc, s1_spec, variant);
                        enc.end();
                        _ = try cb.commitAndWait();
                    }
                    try harness.verifyAllOutputsExact(&.{.{ .name = "coop_s1_level_pin", .v1 = out_ref.gt, .v2 = out_v2.gt }}, @tagName(fmt));

                    const s1_bundle = coop.stage1Hint4Bundle(fmt, variant);
                    if (pin_k == 0) {
                        const n_muts: usize = if (fmt == .hint2v2_g8m5) 3 else 2;
                        for (0..n_muts) |mi| {
                            const mut_pso = switch (mi) {
                                0 => try compileOneLevelMutant(alloc, &ctx, s1_bundle, fmt),
                                1 => try compileSelectorSwapMutant(alloc, &ctx, s1_bundle, fmt),
                                2 => try compileHint2ExtraMutant(alloc, &ctx, s1_bundle, .ms_hi_drop),
                                else => unreachable,
                            };
                            try out_v2.gt.resetSentinel();
                            {
                                var cb = try ctx.beginCommandBuffer(false);
                                var enc = try cb.beginCompute();
                                try TestPromptShim.coopS1VariantWithPso(&enc, mut_pso, s1_spec, variant);
                                enc.end();
                                _ = try cb.commitAndWait();
                            }
                            var diffs: usize = 0;
                            const r_s = out_ref.slice(u16);
                            const v_s = out_v2.slice(u16);
                            for (r_s, v_s) |a, b| if (a != b) {
                                diffs += 1;
                            };
                            if (mi == 0) {
                                try std.testing.expect(diffs > 0);
                            } else {
                                try std.testing.expect(diffs > swap_min);
                            }
                        }
                    } else {
                        const g8_mut_pso = try compileHint2ExtraMutant(alloc, &ctx, s1_bundle, .g8_pair_swap);
                        try out_v2.gt.resetSentinel();
                        {
                            var cb = try ctx.beginCommandBuffer(false);
                            var enc = try cb.beginCompute();
                            try TestPromptShim.coopS1VariantWithPso(&enc, g8_mut_pso, s1_spec, variant);
                            enc.end();
                            _ = try cb.commitAndWait();
                        }
                        var diffs: usize = 0;
                        const r_s = out_ref.slice(u16);
                        const v_s = out_v2.slice(u16);
                        for (r_s, v_s) |a, b| if (a != b) {
                            diffs += 1;
                        };
                        try std.testing.expect(diffs > swap_min);
                    }
                }
            }
        }

        // Coop S2 DET5 exact level pin: E=9 (experts 0..7 hold up to 16384 pairs; expert 8 has ws=0)
        // `act_q[pair, pin_k] = 1`, `act_s[pin_blk, pair] = 0.0625`, `score = 1.0`, `ws = 1.0` ->
        // `y_i32[tok, col] == level * 262144` EXACT!
        const e_s2: usize = 9;
        var act_q = try allocGuarded(&ctx, &.{ @intCast(tp), INTER }, .int8, false);
        defer act_q.deinit();

        var act_s = try allocGuarded(&ctx, &.{ S2_NB, @intCast(tp) }, .float32, false);
        defer act_s.deinit();

        var scores_s2 = try allocGuarded(&ctx, &.{@intCast(tp)}, .bfloat16, false);
        defer scores_s2.deinit();
        @memset(scores_s2.slice(u16), f32ToBf16Bits(1.0));

        var ws_dn = try allocGuarded(&ctx, &.{ e_s2, S2_N, S2_NB }, .float32, false);
        defer ws_dn.deinit();

        const inds_s2 = try alloc.alloc(u32, tp);
        defer alloc.free(inds_s2);
        for (0..m) |tok| {
            inds_s2[tok * TOPK + 0] = @intCast(tok & 7);
            for (1..TOPK) |k| inds_s2[tok * TOPK + k] = 8; // expert 8 has ws = 0
        }
        var tiles_s2 = try allocGuarded(&ctx, &.{ 256, 4 }, .uint32, false);
        defer tiles_s2.deinit();
        var tcount_s2 = try allocGuarded(&ctx, &.{1}, .uint32, false);
        defer tcount_s2.deinit();
        var order_s2 = try allocGuarded(&ctx, &.{@intCast(tp)}, .uint32, false);
        defer order_s2.deinit();
        _ = try buildCoopTiles(alloc, inds_s2, e_s2, 64, tiles_s2.slice(u32), tcount_s2.slice(u32), null, order_s2.slice(u32));

        var y_s2 = try allocGuarded(&ctx, &.{ @intCast(m), S2_N }, .int32, true);
        defer y_s2.deinit();
        var ovf_idx = try allocGuarded(&ctx, &.{S2_MAX_OVF}, .uint32, true);
        defer ovf_idx.deinit();
        var ovf_val = try allocGuarded(&ctx, &.{S2_MAX_OVF}, .int32, true);
        defer ovf_val.deinit();
        var ovf_cnt = try allocGuarded(&ctx, &.{1}, .uint32, true);
        defer ovf_cnt.deinit();

        for (ALL_V2_PROMPT_FMTS) |fmt| {
            const w_row_b = rowBytes(fmt, INTER);
            const ms_d = msLastDim(fmt, INTER);
            var w_dn_p = try allocGuarded(&ctx, &.{ e_s2, S2_N, @intCast(w_row_b) }, .uint8, false);
            defer w_dn_p.deinit();
            var ms_dn8 = try allocGuarded(&ctx, &.{ e_s2, S2_N, @intCast(ms_d) }, .uint8, false);
            defer ms_dn8.deinit();

            const nc = numCodes(fmt);
            const n_sel = numSels(fmt);
            const n_pairs = numPairs(fmt);
            const swap_min: usize = if (fmt == .hint2v2_g8m5) 20 else 100;
            const pin_ks_all = [_]usize{ 0, 264 };
            const pin_ks: []const usize = if (fmt == .hint2v2_g8m5) &pin_ks_all else pin_ks_all[0..1];

            for (pin_ks) |pin_k| {
                const pin_blk = pin_k / 256;
                @memset(act_q.slice(i8), 0);
                for (0..tp) |p| act_q.slice(i8)[p * INTER + pin_k] = 1;
                @memset(act_s.slice(f32), 0.0);
                for (0..tp) |p| act_s.slice(f32)[pin_blk * tp + p] = 0.0625;
                @memset(ws_dn.slice(f32), 0.0);
                for (0..8) |ex| {
                    for (0..S2_N) |col| ws_dn.slice(f32)[(ex * S2_N + col) * S2_NB + pin_blk] = 1.0;
                }
                @memset(w_dn_p.slice(u8), 0);
                @memset(ms_dn8.slice(u8), 0);
                for (0..n_pairs) |idx| {
                    const ex = idx / S2_N;
                    const col = idx % S2_N;
                    const sel = idx / nc;
                    const code: u8 = @intCast(idx % nc);
                    const row = ex * S2_N + col;
                    writePackedCode(fmt, w_dn_p.slice(u8)[row * w_row_b ..][0..w_row_b], pin_k, code);
                    if (fmt == .hint2v2_g8m5 and (pin_k & 15) >= 8) {
                        writePackedMScale(fmt, ms_dn8.slice(u8)[row * ms_d ..][0..ms_d], pin_k - 8, @intCast((sel + 13) % n_sel));
                    }
                    writePackedMScale(fmt, ms_dn8.slice(u8)[row * ms_d ..][0..ms_d], pin_k, @intCast(sel));
                }
                for ([_]coop.Stage2BmVariant{ .bm32, .bm64 }) |variant| {
                    const s2_spec: coop.CoopStage2Det5Hint4lSpec = .{
                        .format = fmt,
                        .variant = variant,
                        .act_q = act_q.t,
                        .w_dn_pack = w_dn_p.t,
                        .ms_dn = ms_dn8.t,
                        .act_s = act_s.t,
                        .ws_dn = ws_dn.t,
                        .tiles = tiles_s2.t,
                        .tcount = tcount_s2.t,
                        .order = order_s2.t,
                        .scores = scores_s2.t,
                        .y = y_s2.t,
                        .ovf_idx = ovf_idx.t,
                        .ovf_val = ovf_val.t,
                        .ovf_cnt = ovf_cnt.t,
                    };

                    @memset(y_s2.slice(i32), 0);
                    ovf_cnt.slice(u32)[0] = 0;
                    {
                        var cb = try ctx.beginCommandBuffer(false);
                        var enc = try cb.beginCompute();
                        try TestPromptShim.coopS2(ctx.dev, &ctx.pipelines, &enc, s2_spec);
                        enc.end();
                        _ = try cb.commitAndWait();
                    }
                    try std.testing.expectEqual(@as(u32, 0), ovf_cnt.slice(u32)[0]);
                    const got_y = y_s2.slice(i32);
                    for (0..n_pairs) |idx| {
                        const ex = idx / S2_N;
                        const col = idx % S2_N;
                        const lvl: i32 = cpuHintLevelI8(fmt, idx / nc, idx % nc);
                        try std.testing.expectEqual(lvl * 262144, got_y[ex * S2_N + col]);
                    }

                    const s2_bundle = coop.stage2Hint4Bundle(fmt, variant);
                    if (pin_k == 0) {
                        const n_muts: usize = if (fmt == .hint2v2_g8m5) 3 else 2;
                        for (0..n_muts) |mi| {
                            const mut_pso = switch (mi) {
                                0 => try compileOneLevelMutant(alloc, &ctx, s2_bundle, fmt),
                                1 => try compileSelectorSwapMutant(alloc, &ctx, s2_bundle, fmt),
                                2 => try compileHint2ExtraMutant(alloc, &ctx, s2_bundle, .ms_hi_drop),
                                else => unreachable,
                            };
                            @memset(y_s2.slice(i32), 0);
                            ovf_cnt.slice(u32)[0] = 0;
                            {
                                var cb = try ctx.beginCommandBuffer(false);
                                var enc = try cb.beginCompute();
                                try TestPromptShim.coopS2WithPso(&enc, mut_pso, s2_spec);
                                enc.end();
                                _ = try cb.commitAndWait();
                            }
                            var diffs: usize = 0;
                            for (0..n_pairs) |idx| {
                                const ex = idx / S2_N;
                                const col = idx % S2_N;
                                const lvl: i32 = cpuHintLevelI8(fmt, idx / nc, idx % nc);
                                if (got_y[ex * S2_N + col] != lvl * 262144) diffs += 1;
                            }
                            if (mi == 0) {
                                try std.testing.expectEqual(@as(usize, 1), diffs);
                            } else {
                                try std.testing.expect(diffs > swap_min);
                            }
                        }
                    } else {
                        const g8_mut_pso = try compileHint2ExtraMutant(alloc, &ctx, s2_bundle, .g8_pair_swap);
                        @memset(y_s2.slice(i32), 0);
                        ovf_cnt.slice(u32)[0] = 0;
                        {
                            var cb = try ctx.beginCommandBuffer(false);
                            var enc = try cb.beginCompute();
                            try TestPromptShim.coopS2WithPso(&enc, g8_mut_pso, s2_spec);
                            enc.end();
                            _ = try cb.commitAndWait();
                        }
                        var diffs: usize = 0;
                        for (0..n_pairs) |idx| {
                            const ex = idx / S2_N;
                            const col = idx % S2_N;
                            const lvl: i32 = cpuHintLevelI8(fmt, idx / nc, idx % nc);
                            if (got_y[ex * S2_N + col] != lvl * 262144) diffs += 1;
                        }
                        try std.testing.expect(diffs > swap_min);
                    }
                }
            }

            // Nit 3: Lanes k = 1..15 hi-plane & lo-nibble extraction pin on Coop S2 DET5 (`bm32` & `bm64`),
            // verifying every sub-group lane 1..15 across all nc codes (and odd blk 1 + distinct G8 halves for HINT2).
            @memset(w_dn_p.slice(u8), 0);
            @memset(ms_dn8.slice(u8), 0);
            @memset(ws_dn.slice(f32), 0.0);
            const lane_blks_all = [_]usize{ 0, 1 };
            const lane_blks: []const usize = if (fmt == .hint2v2_g8m5) &lane_blks_all else lane_blks_all[0..1];
            const n_lane_cols: usize = if (fmt == .hint2v2_g8m5) 32 else nc;
            for (lane_blks) |blk_idx| {
                const k_base = blk_idx * 256;
                for (0..n_lane_cols) |col| {
                    const sel0: u8 = @intCast((col * 17 + 5 + blk_idx * 3) % n_sel);
                    const sel1: u8 = if (fmt == .hint2v2_g8m5) @intCast((sel0 + 13) % n_sel) else sel0;
                    writePackedMScale(fmt, ms_dn8.slice(u8)[col * ms_d ..][0..ms_d], k_base + 0, sel0);
                    writePackedMScale(fmt, ms_dn8.slice(u8)[col * ms_d ..][0..ms_d], k_base + 8, sel1);
                    ws_dn.slice(f32)[col * S2_NB + blk_idx] = 1.0;
                    for (1..16) |lane| {
                        const code: u8 = @intCast((col + lane * 3 + blk_idx) % nc);
                        writePackedCode(fmt, w_dn_p.slice(u8)[col * w_row_b ..][0..w_row_b], k_base + lane, code);
                    }
                }
            }
            for ([_]coop.Stage2BmVariant{ .bm32, .bm64 }) |variant| {
                for (lane_blks) |blk_idx| {
                    const k_base = blk_idx * 256;
                    @memset(act_s.slice(f32), 0.0);
                    for (0..tp) |p| act_s.slice(f32)[blk_idx * tp + p] = 0.0625;
                    for (1..16) |lane| {
                        @memset(act_q.slice(i8), 0);
                        for (0..tp) |r| act_q.slice(i8)[r * INTER + k_base + lane] = 1;
                        @memset(y_s2.slice(i32), 0);
                        ovf_cnt.slice(u32)[0] = 0;
                        {
                            var cb = try ctx.beginCommandBuffer(false);
                            var enc = try cb.beginCompute();
                            try TestPromptShim.coopS2(ctx.dev, &ctx.pipelines, &enc, .{
                                .format = fmt,
                                .variant = variant,
                                .act_q = act_q.t,
                                .w_dn_pack = w_dn_p.t,
                                .ms_dn = ms_dn8.t,
                                .act_s = act_s.t,
                                .ws_dn = ws_dn.t,
                                .tiles = tiles_s2.t,
                                .tcount = tcount_s2.t,
                                .order = order_s2.t,
                                .scores = scores_s2.t,
                                .y = y_s2.t,
                                .ovf_idx = ovf_idx.t,
                                .ovf_val = ovf_val.t,
                                .ovf_cnt = ovf_cnt.t,
                            });
                            enc.end();
                            _ = try cb.commitAndWait();
                        }
                        try std.testing.expectEqual(@as(u32, 0), ovf_cnt.slice(u32)[0]);
                        for (0..n_lane_cols) |col| {
                            const sel0: usize = (col * 17 + 5 + blk_idx * 3) % n_sel;
                            const sel1: usize = if (fmt == .hint2v2_g8m5) (sel0 + 13) % n_sel else sel0;
                            const sel = if (lane < 8) sel0 else sel1;
                            const code: usize = (col + lane * 3 + blk_idx) % nc;
                            const lvl: i32 = cpuHintLevelI8(fmt, sel, code);
                            try std.testing.expectEqual(lvl * 262144, y_s2.slice(i32)[col]);
                        }
                    }
                }
            }
        }
    }
}

// ── Test 3: S2 Cancelling-Sum Reduction Order + All -0.0 Row + Half-Cancel Across Stages ──

test "hint4v2 prompt parity: S2 cancelling-sum order + all -0.0 row + half-cancel across Hybrid & Coop stages (HINT2/4/5/6)" {
    const alloc = std.testing.allocator;
    var ctx = qs.Context.init(alloc) catch return error.SkipZigTest;
    defer ctx.deinit();
    if (!isNaxMetal(&ctx)) return error.SkipZigTest;

    // Part A: Cold S2 sub-group 0 cancelling sum across HINT4L, HINT2v2, HINT4v2, HINT5v2, HINT6v2:
    //   d0 = +2^24, d1 = +1.0, d2 = +1.0, d3 = -2^24
    //   Paired ((d0 + d1) + (d2 + d3)) == +1.0 (0x3F80), matching HINT4L Cold S2.
    const m: u32 = 17;
    const tp: u32 = m * TOPK;
    const max_u: u32 = @min(tp, E_FULL);
    const max_ht: u32 = route.hybridMaxHotTiles(tp);

    var act = try allocGuarded(&ctx, &.{ @intCast(tp), INTER }, .bfloat16, false);
    defer act.deinit();
    @memset(act.slice(u16), 0);
    var scores = try allocGuarded(&ctx, &.{@intCast(tp)}, .bfloat16, false);
    defer scores.deinit();
    @memset(scores.slice(u16), f32ToBf16Bits(1.0));
    var ms2_u64 = try allocGuarded(&ctx, &.{ E_FULL, S2_N, S2_NB }, .uint64, false);
    defer ms2_u64.deinit();
    var ws2 = try allocGuarded(&ctx, &.{ E_FULL, S2_N, S2_NB }, .float32, false);
    defer ws2.deinit();
    var inds = try allocGuarded(&ctx, &.{@intCast(tp)}, .uint32, false);
    defer inds.deinit();
    for (0..tp) |i| inds.slice(u32)[i] = @intCast(i % E_FULL); // 1 row per expert -> strictly cold

    var active_exp = try allocGuarded(&ctx, &.{@intCast(max_u)}, .uint32, false);
    defer active_exp.deinit();
    var exp_off = try allocGuarded(&ctx, &.{@intCast(max_u + 1)}, .uint32, false);
    defer exp_off.deinit();
    var num_active = try allocGuarded(&ctx, &.{1}, .uint32, false);
    defer num_active.deinit();
    var sorted_pair = try allocGuarded(&ctx, &.{@intCast(tp)}, .uint32, false);
    defer sorted_pair.deinit();
    var inv_pair = try allocGuarded(&ctx, &.{@intCast(tp)}, .uint32, false);
    defer inv_pair.deinit();
    var hot_tiles = try allocGuarded(&ctx, &.{ @intCast(max_ht), 4 }, .uint32, false);
    defer hot_tiles.deinit();
    var hot_meta = try allocGuarded(&ctx, &.{2}, .uint32, false);
    defer hot_meta.deinit();
    var y2 = try allocGuarded(&ctx, &.{ @intCast(tp), S2_N }, .bfloat16, true);
    defer y2.deinit();

    {
        var cb = try ctx.beginCommandBuffer(false);
        var enc = try cb.beginCompute();
        _ = try route.encodeMoeGroupSmallMHybrid(ctx.dev, &ctx.pipelines, &enc, .{
            .inds = inds.t,
            .active_exp = active_exp.t,
            .exp_off = exp_off.t,
            .num_active = num_active.t,
            .sorted_pair = sorted_pair.t,
            .inv_pair = inv_pair.t,
            .hot_tiles = hot_tiles.t,
            .hot_meta = hot_meta.t,
        });
        enc.end();
        _ = try cb.commitAndWait();
    }
    var ex0_row: usize = 0;
    var found_ex0 = false;
    for (0..num_active.slice(u32)[0]) |u| {
        if (active_exp.slice(u32)[u] == 0) {
            ex0_row = exp_off.slice(u32)[u];
            found_ex0 = true;
            break;
        }
    }
    try std.testing.expect(found_ex0);

    const act_row = act.slice(u16)[ex0_row * INTER ..][0..INTER];

    for ([_]hyb.HintPromptFormat{ .hint4l, .hint2v2_g8m5, .hint3v2_s16d16, .hint4v2_s16d16, .hint5v2_s16d16, .hint6v2_s16d16 }) |fmt| {
        const w_row_b = rowBytes(fmt, INTER);
        var w2 = try allocGuarded(&ctx, &.{ E_FULL, S2_N, @intCast(w_row_b) }, .uint8, false);
        defer w2.deinit();
        const ms2_d: usize = if (fmt.isMs8Bit()) msLastDim(fmt, INTER) else 1;
        var ms2_u8 = try allocGuarded(&ctx, &.{ E_FULL, S2_N, @intCast(ms2_d) }, .uint8, false);
        defer ms2_u8.deinit();

        const sel: usize = switch (fmt) {
            .hint4l => 7,
            .hint2v2_g8m5 => 14,
            .hint4v2_s16d16 => 24,
            .hint5v2_s16d16 => 1,
            .hint6v2_s16d16 => 46,
            .hint3v2_s16d16 => 130,
        };
        const pos_w: u8 = switch (fmt) {
            .hint4l => 8,
            .hint2v2_g8m5 => 0,
            .hint4v2_s16d16 => 2,
            .hint5v2_s16d16 => 6,
            .hint6v2_s16d16 => 4,
            .hint3v2_s16d16 => 0, // +8
        };
        const neg_c: u8 = switch (fmt) {
            .hint4l => 7, // -4
            .hint2v2_g8m5 => 0, // +16, negated via x[12] = -2^20
            .hint4v2_s16d16 => 1, // -4
            .hint5v2_s16d16 => 3, // -4
            .hint6v2_s16d16 => 1, // -4
            .hint3v2_s16d16 => 4, // -4
        };
        // HINT2 has no negative code matching +16 on sel=14 (negated via x[12]);
        // HINT3 has no selector with both +4 and -4, so its positive level is +8 with half the input.
        const pos_val: f32 = switch (fmt) {
            .hint2v2_g8m5 => 16.0,
            .hint3v2_s16d16 => 8.0,
            else => 4.0,
        };
        const x_big: f32 = 16777216.0 / pos_val;
        const x_unit: f32 = 1.0 / pos_val;
        act_row[0] = f32ToBf16Bits(x_big);
        act_row[4] = f32ToBf16Bits(x_unit);
        act_row[8] = f32ToBf16Bits(x_unit);
        act_row[12] = f32ToBf16Bits(if (fmt == .hint2v2_g8m5) -x_big else 4194304.0);
        try std.testing.expectEqual(@as(f64, pos_val), cpuHintLevelF64(fmt, sel, pos_w));
        if (fmt != .hint2v2_g8m5) {
            try std.testing.expectEqual(@as(f64, -4.0), cpuHintLevelF64(fmt, sel, neg_c));
        }

        @memset(w2.slice(u8), 0);
        @memset(ms2_u64.slice(u64), 0);
        @memset(ms2_u8.slice(u8), 0);
        @memset(ws2.slice(f32), 0.0);

        const d0: f32 = @as(f32, @floatCast(cpuHintLevelF64(fmt, sel, pos_w))) * bf16BitsToF32(act_row[0]);
        const d1: f32 = @as(f32, @floatCast(cpuHintLevelF64(fmt, sel, pos_w))) * bf16BitsToF32(act_row[4]);
        const d2: f32 = @as(f32, @floatCast(cpuHintLevelF64(fmt, sel, pos_w))) * bf16BitsToF32(act_row[8]);
        const d3: f32 = @as(f32, @floatCast(cpuHintLevelF64(fmt, sel, neg_c))) * bf16BitsToF32(act_row[12]);
        const paired: f32 = (d0 + d1) + (d2 + d3);
        const ltr: f32 = ((d0 + d1) + d2) + d3;
        try std.testing.expect(f32ToBf16Bits(paired) != f32ToBf16Bits(ltr));

        for (0..32) |col| {
            const w_row = w2.slice(u8)[col * w_row_b ..][0..w_row_b];
            writePackedCode(fmt, w_row, 0, pos_w);
            writePackedCode(fmt, w_row, 4, pos_w);
            writePackedCode(fmt, w_row, 8, pos_w);
            writePackedCode(fmt, w_row, 12, neg_c);
            ws2.slice(f32)[col * S2_NB + 0] = 1.0;
            if (fmt.isMs8Bit()) {
                writePackedMScale(fmt, ms2_u8.slice(u8)[col * ms2_d ..][0..ms2_d], 0, @intCast(sel));
                writePackedMScale(fmt, ms2_u8.slice(u8)[col * ms2_d ..][0..ms2_d], 8, @intCast(sel));
            } else {
                ms2_u64.slice(u64)[col * S2_NB + 0] = @intCast(sel);
            }
        }

        try y2.gt.resetSentinel();
        {
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            try TestPromptShim.coldS2(ctx.dev, &ctx.pipelines, &enc, .{
                .format = fmt,
                .x_rot = act.t,
                .w = w2.t,
                .ms = if (fmt.isMs8Bit()) ms2_u8.t else ms2_u64.t,
                .ws = ws2.t,
                .active_exp = active_exp.t,
                .exp_off = exp_off.t,
                .num_active = num_active.t,
                .sorted_pair = sorted_pair.t,
                .scores = scores.t,
                .hot_meta = hot_meta.t,
                .y = y2.t,
            });
            enc.end();
            _ = try cb.commitAndWait();
        }
        const got = y2.slice(u16)[ex0_row * S2_N ..][0..32];
        for (got) |g| try std.testing.expectEqual(f32ToBf16Bits(paired), g);
    }

    // Part B: All-`-0.0` signed-zero canonicalization (`+0.0` `0x0000`, never `0x8000`) AND
    // cancelling-sum (`second half = -first half`) across Hybrid Cold/Hot S1, Hybrid Cold/Hot S2,
    // and Coop S1 / Coop S2 for HINT2v2, HINT4v2, HINT5v2, HINT6v2.
    {
        var x1 = try allocGuarded(&ctx, &.{ @intCast(m), K_DIM }, .bfloat16, false);
        defer x1.deinit();
        var ws1 = try allocGuarded(&ctx, &.{ E_FULL, S1_N, S1_NB }, .float32, false);
        defer ws1.deinit();
        var y1 = try allocGuarded(&ctx, &.{ @intCast(tp), S1_N }, .bfloat16, true);
        defer y1.deinit();

        const ZeroSpec = struct { fmt: hyb.HintPromptFormat, has_neg0: bool, neg0_sel: u8, neg0_code: u8, nz_sel: u8, nz_code: u8 };
        // Exact IEEE-754 `-0.0`-rounding `(sel, code)` pairs (where `rint(fma(h,s,d)) == -0.0f` 0x8000_0000
        // before `+ 0.0f` canonicalization) AND non-zero (`+64`) pairs verified against `#301`'s tables.
        const zspecs = [_]ZeroSpec{
            .{ .fmt = .hint2v2_g8m5, .has_neg0 = false, .neg0_sel = 0, .neg0_code = 0, .nz_sel = 17, .nz_code = 1 },
            .{ .fmt = .hint3v2_s16d16, .has_neg0 = true, .neg0_sel = 96, .neg0_code = 0, .nz_sel = 157, .nz_code = 2 },
            .{ .fmt = .hint4v2_s16d16, .has_neg0 = true, .neg0_sel = 6, .neg0_code = 2, .nz_sel = 24, .nz_code = 7 },
            .{ .fmt = .hint5v2_s16d16, .has_neg0 = true, .neg0_sel = 3, .neg0_code = 4, .nz_sel = 5, .nz_code = 15 },
            .{ .fmt = .hint6v2_s16d16, .has_neg0 = true, .neg0_sel = 1, .neg0_code = 6, .nz_sel = 46, .nz_code = 24 },
        };

        for (zspecs) |zs| {
            if (zs.has_neg0) {
                try std.testing.expectEqual(@as(i8, 0), cpuHintLevelI8(zs.fmt, zs.neg0_sel, zs.neg0_code));
            }
            try std.testing.expectEqual(@as(i8, 64), cpuHintLevelI8(zs.fmt, zs.nz_sel, zs.nz_code));

            const w1_rb = rowBytes(zs.fmt, K_DIM);
            const ms1_d = msLastDim(zs.fmt, K_DIM);
            var w1 = try allocGuarded(&ctx, &.{ E_FULL, S1_N, @intCast(w1_rb) }, .uint8, false);
            defer w1.deinit();
            var ms1_u8 = try allocGuarded(&ctx, &.{ E_FULL, S1_N, @intCast(ms1_d) }, .uint8, false);
            defer ms1_u8.deinit();
            const w2_rb = rowBytes(zs.fmt, INTER);
            const ms2_d = msLastDim(zs.fmt, INTER);
            var w2 = try allocGuarded(&ctx, &.{ E_FULL, S2_N, @intCast(w2_rb) }, .uint8, false);
            defer w2.deinit();
            var ms2_u8 = try allocGuarded(&ctx, &.{ E_FULL, S2_N, @intCast(ms2_d) }, .uint8, false);
            defer ms2_u8.deinit();

            // Row 0..63: all `-0.0` weights (for formats with `-0.0`) -> MUST produce exact `+0.0` (`0x0000`)
            // Row 64..127: symmetric non-zero weights (`+64`) with `x[K/2..K] = -x[0..K/2]` -> exact f32 order check
            @memset(w1.slice(u8), 0);
            @memset(ms1_u8.slice(u8), 0);
            @memset(ws1.slice(f32), 1.0);
            @memset(w2.slice(u8), 0);
            @memset(ms2_u8.slice(u8), 0);
            @memset(ws2.slice(f32), 1.0);

            if (zs.has_neg0) {
                for (0..64) |col| {
                    const r1 = w1.slice(u8)[col * w1_rb ..][0..w1_rb];
                    for (0..K_DIM) |k| writePackedCode(zs.fmt, r1, k, zs.neg0_code);
                    @memset(ms1_u8.slice(u8)[col * ms1_d ..][0..ms1_d], zs.neg0_sel);

                    const r1_u = w1.slice(u8)[(INTER + col) * w1_rb ..][0..w1_rb];
                    for (0..K_DIM) |k| writePackedCode(zs.fmt, r1_u, k, zs.neg0_code);
                    @memset(ms1_u8.slice(u8)[(INTER + col) * ms1_d ..][0..ms1_d], zs.neg0_sel);

                    const r2 = w2.slice(u8)[col * w2_rb ..][0..w2_rb];
                    for (0..INTER) |k| writePackedCode(zs.fmt, r2, k, zs.neg0_code);
                    @memset(ms2_u8.slice(u8)[col * ms2_d ..][0..ms2_d], zs.neg0_sel);
                }
            }
            for (64..128) |col| {
                const r1 = w1.slice(u8)[col * w1_rb ..][0..w1_rb];
                const m1 = ms1_u8.slice(u8)[col * ms1_d ..][0..ms1_d];
                for (0..K_DIM) |k| {
                    writePackedCode(zs.fmt, r1, k, zs.nz_code);
                    if ((k & 7) == 0) writePackedMScale(zs.fmt, m1, k, zs.nz_sel);
                }

                // Also populate the matching `up` rows (`INTER + 64..INTER + 127`) so Coop S1
                // `silu(gate) * up` is genuinely non-zero on order-sensitive cancelling sums.
                const r1_u = w1.slice(u8)[(INTER + col) * w1_rb ..][0..w1_rb];
                const m1_u = ms1_u8.slice(u8)[(INTER + col) * ms1_d ..][0..ms1_d];
                for (0..K_DIM) |k| {
                    writePackedCode(zs.fmt, r1_u, k, zs.nz_code);
                    if ((k & 7) == 0) writePackedMScale(zs.fmt, m1_u, k, zs.nz_sel);
                }

                const r2 = w2.slice(u8)[col * w2_rb ..][0..w2_rb];
                const m2 = ms2_u8.slice(u8)[col * ms2_d ..][0..ms2_d];
                for (0..INTER) |k| {
                    writePackedCode(zs.fmt, r2, k, zs.nz_code);
                    if ((k & 7) == 0) writePackedMScale(zs.fmt, m2, k, zs.nz_sel);
                }
            }

            const neg0_passes = [_]bool{ true, false };
            const neg0_slice: []const bool = if (zs.has_neg0) &neg0_passes else neg0_passes[1..];
            for (neg0_slice) |is_neg0_pass| {
                // Test BOTH Cold (1 row/ex) and Hot (all rows -> ex 0) Hybrid S1 & S2!
                for ([_]bool{ false, true }) |is_hot| {
                    if (is_neg0_pass) {
                        @memset(x1.slice(u16), f32ToBf16Bits(1.0));
                        @memset(act.slice(u16), f32ToBf16Bits(1.0));
                    } else {
                        const big: f32 = 1048576.0; // 2^20 (exact bf16)
                        const tiny: f32 = 1.0 / 64.0; // 0.015625 (exact bf16, 64 * tiny = 1.0 < 0.5*ulp(2^26))
                        @memset(x1.slice(u16), 0);
                        @memset(act.slice(u16), 0);
                        if (!is_hot) {
                            for (0..m) |tok| {
                                const xr = x1.slice(u16)[tok * K_DIM ..][0..K_DIM];
                                for ([_]usize{ 0, 1024 }) |base| {
                                    xr[base + 0] = f32ToBf16Bits(-big);
                                    xr[base + 4] = f32ToBf16Bits(-tiny);
                                    xr[base + 8] = f32ToBf16Bits(big);
                                    xr[base + 16] = f32ToBf16Bits(tiny);
                                }
                                xr[256] = f32ToBf16Bits(-big);
                                xr[1280] = f32ToBf16Bits(big);
                            }
                            for (0..tp) |r| {
                                const ar = act.slice(u16)[r * INTER ..][0..INTER];
                                for ([_]usize{ 0, 256 }) |base| {
                                    ar[base + 0] = f32ToBf16Bits(-big);
                                    ar[base + 4] = f32ToBf16Bits(-tiny);
                                    ar[base + 8] = f32ToBf16Bits(big);
                                    ar[base + 16] = f32ToBf16Bits(tiny);
                                }
                            }
                        } else {
                            for (0..m) |tok| {
                                const xr = x1.slice(u16)[tok * K_DIM ..][0..K_DIM];
                                xr[0] = f32ToBf16Bits(-big);
                                xr[256] = f32ToBf16Bits(-tiny);
                                xr[512] = f32ToBf16Bits(-tiny);
                                xr[768] = f32ToBf16Bits(-tiny);
                                xr[1024] = f32ToBf16Bits(big);
                                xr[1280] = f32ToBf16Bits(tiny);
                                xr[1536] = f32ToBf16Bits(tiny);
                                xr[1792] = f32ToBf16Bits(tiny);
                            }
                            for (0..tp) |r| {
                                const ar = act.slice(u16)[r * INTER ..][0..INTER];
                                ar[0] = f32ToBf16Bits(-big);
                                ar[64] = f32ToBf16Bits(-tiny);
                                ar[128] = f32ToBf16Bits(-tiny);
                                ar[192] = f32ToBf16Bits(big);
                                ar[256] = f32ToBf16Bits(tiny);
                                ar[320] = f32ToBf16Bits(tiny);
                            }
                        }
                    }
                    if (!is_hot) {
                        for (0..tp) |i| inds.slice(u32)[i] = @intCast(i % E_FULL);
                    } else {
                        @memset(inds.slice(u32), 0);
                    }
                    {
                        var cb = try ctx.beginCommandBuffer(false);
                        var enc = try cb.beginCompute();
                        _ = try route.encodeMoeGroupSmallMHybrid(ctx.dev, &ctx.pipelines, &enc, .{
                            .inds = inds.t,
                            .active_exp = active_exp.t,
                            .exp_off = exp_off.t,
                            .num_active = num_active.t,
                            .sorted_pair = sorted_pair.t,
                            .inv_pair = inv_pair.t,
                            .hot_tiles = hot_tiles.t,
                            .hot_meta = hot_meta.t,
                        });
                        enc.end();
                        _ = try cb.commitAndWait();
                    }
                    var r0: usize = 0;
                    for (0..num_active.slice(u32)[0]) |u| {
                        if (active_exp.slice(u32)[u] == 0) {
                            r0 = exp_off.slice(u32)[u];
                            break;
                        }
                    }
                    try y1.gt.resetSentinel();
                    try y2.gt.resetSentinel();
                    {
                        var cb = try ctx.beginCommandBuffer(false);
                        var enc = try cb.beginCompute();
                        if (!is_hot) {
                            try TestPromptShim.coldS1(ctx.dev, &ctx.pipelines, &enc, .{
                                .format = zs.fmt,
                                .x_rot = x1.t,
                                .w = w1.t,
                                .ms = ms1_u8.t,
                                .ws = ws1.t,
                                .active_exp = active_exp.t,
                                .exp_off = exp_off.t,
                                .num_active = num_active.t,
                                .sorted_pair = sorted_pair.t,
                                .hot_meta = hot_meta.t,
                                .y = y1.t,
                            });
                            try TestPromptShim.coldS2(ctx.dev, &ctx.pipelines, &enc, .{
                                .format = zs.fmt,
                                .x_rot = act.t,
                                .w = w2.t,
                                .ms = ms2_u8.t,
                                .ws = ws2.t,
                                .active_exp = active_exp.t,
                                .exp_off = exp_off.t,
                                .num_active = num_active.t,
                                .sorted_pair = sorted_pair.t,
                                .scores = scores.t,
                                .hot_meta = hot_meta.t,
                                .y = y2.t,
                            });
                        } else {
                            try TestPromptShim.hotS1(ctx.dev, &ctx.pipelines, &enc, .{
                                .format = zs.fmt,
                                .x_rot = x1.t,
                                .w = w1.t,
                                .ms = ms1_u8.t,
                                .ws = ws1.t,
                                .hot_tiles = hot_tiles.t,
                                .hot_meta = hot_meta.t,
                                .sorted_pair = sorted_pair.t,
                                .y = y1.t,
                            });
                            try TestPromptShim.hotS2(ctx.dev, &ctx.pipelines, &enc, .{
                                .format = zs.fmt,
                                .act_rot = act.t,
                                .w = w2.t,
                                .ms = ms2_u8.t,
                                .ws = ws2.t,
                                .hot_tiles = hot_tiles.t,
                                .hot_meta = hot_meta.t,
                                .sorted_pair = sorted_pair.t,
                                .scores = scores.t,
                                .y = y2.t,
                            });
                        }
                        enc.end();
                        _ = try cb.commitAndWait();
                    }
                    const col_lo: usize = if (is_neg0_pass) 0 else 64;
                    const col_hi: usize = if (is_neg0_pass) 64 else 128;
                    const want_y1: u16 = if (is_neg0_pass) 0x0000 else f32ToBf16Bits(if (is_hot) 3.0 else 2.0);
                    const want_y2: u16 = if (is_neg0_pass) 0x0000 else f32ToBf16Bits(2.0);
                    if (!is_neg0_pass) {
                        try std.testing.expect(want_y1 != 0x0000);
                        try std.testing.expect(want_y2 != 0x0000);
                    }
                    for (col_lo..col_hi) |col| {
                        try std.testing.expectEqual(want_y1, y1.slice(u16)[r0 * S1_N + col]);
                        try std.testing.expectEqual(want_y2, y2.slice(u16)[r0 * S2_N + col]);
                    }
                }
            }

            // Coop S1 (`ko32_f2`/`ko64_f1`) & Coop S2 (`bm32`/`bm64`) large-magnitude `2^20` cancelling-sum
            // (`xs[4+b] = -xs[b]`, exact f64 == 0, sequential g=0..7 fma gives `+768.0` -> `silu(768)*768 = 589824` != 0)
            // + all-`-0.0` row check (`0x0000` on cols 0..63).
            {
                const cm: usize = 512;
                const ctp: usize = cm * TOPK;
                var xq = try allocGuarded(&ctx, &.{ @intCast(cm), K_DIM }, .int8, false);
                defer xq.deinit();
                var xs = try allocGuarded(&ctx, &.{ S1_NB, @intCast(cm) }, .float32, false);
                defer xs.deinit();
                @memset(xq.slice(i8), 1);
                const big: f32 = 1048576.0; // 2^20
                const tiny: f32 = 1.0 / 64.0;
                const blk_scales = [S1_NB]f32{ -big, -tiny, -tiny, -tiny, big, tiny, tiny, tiny };
                for (0..S1_NB) |blk| {
                    @memset(xs.slice(f32)[blk * cm ..][0..cm], blk_scales[blk]);
                }
                const c_inds = try alloc.alloc(u32, ctp);
                defer alloc.free(c_inds);
                @memset(c_inds, 0);
                var c_tiles = try allocGuarded(&ctx, &.{ 128, 4 }, .uint32, false);
                defer c_tiles.deinit();
                var c_tcount = try allocGuarded(&ctx, &.{1}, .uint32, false);
                defer c_tcount.deinit();
                var c_rmap = try allocGuarded(&ctx, &.{@intCast(ctp)}, .uint32, false);
                defer c_rmap.deinit();
                var c_order = try allocGuarded(&ctx, &.{@intCast(ctp)}, .uint32, false);
                defer c_order.deinit();
                _ = try buildCoopTiles(alloc, c_inds, 1, 64, c_tiles.slice(u32), c_tcount.slice(u32), c_rmap.slice(u32), c_order.slice(u32));

                var c_act_sw = try allocGuarded(&ctx, &.{ @intCast(ctp), INTER }, .bfloat16, true);
                defer c_act_sw.deinit();
                // Exact g=0..7 fma order: g=0 -> -2^34, g=1..3 -> +(-256) swallowed (< 0.5*ulp(2^34)=512),
                // g=4 -> +2^34 cancels to 0, g=5..7 -> +256 survive -> gate=up=+768.0 -> silu(768)*768 = 589824.0!
                const want_coop_s1 = f32ToBf16Bits(768.0 * 768.0);
                try std.testing.expect(want_coop_s1 != 0x0000);
                for ([_]coop.Stage1Hint4lVariant{ .ko32_f2, .ko64_f1 }) |variant| {
                    try c_act_sw.gt.resetSentinel();
                    var cb = try ctx.beginCommandBuffer(false);
                    var enc = try cb.beginCompute();
                    _ = try TestPromptShim.coopS1Variant(ctx.dev, &ctx.pipelines, &enc, .{
                        .format = zs.fmt,
                        .xq = xq.t,
                        .w_gu_pack = w1.t,
                        .ms_gu = ms1_u8.t,
                        .xs = xs.t,
                        .ws_gu = ws1.t,
                        .tiles = c_tiles.t,
                        .tcount = c_tcount.t,
                        .rmap = c_rmap.t,
                        .act_sw = c_act_sw.t,
                    }, variant);
                    enc.end();
                    _ = try cb.commitAndWait();
                    if (zs.has_neg0) {
                        for (0..64) |col| {
                            try std.testing.expectEqual(@as(u16, 0x0000), c_act_sw.slice(u16)[col]);
                        }
                    }
                    for (64..128) |col| {
                        try std.testing.expectEqual(want_coop_s1, c_act_sw.slice(u16)[col]);
                    }
                }

                var c_act_q = try allocGuarded(&ctx, &.{ @intCast(ctp), INTER }, .int8, false);
                defer c_act_q.deinit();
                var c_act_s = try allocGuarded(&ctx, &.{ S2_NB, @intCast(ctp) }, .float32, false);
                defer c_act_s.deinit();
                // Large-magnitude 2^20 block-0 vs block-1 cancellation (`act_s[0] = -2^20`, `act_s[1] = +2^20`).
                @memset(c_act_q.slice(i8), 1);
                @memset(c_act_s.slice(f32)[0..ctp], -big);
                @memset(c_act_s.slice(f32)[ctp .. 2 * ctp], big);
                var c_scores = try allocGuarded(&ctx, &.{@intCast(ctp)}, .bfloat16, false);
                defer c_scores.deinit();
                @memset(c_scores.slice(u16), f32ToBf16Bits(1.0));
                var c_y = try allocGuarded(&ctx, &.{ @intCast(cm), S2_N }, .int32, true);
                defer c_y.deinit();
                var c_ovf_idx = try allocGuarded(&ctx, &.{S2_MAX_OVF}, .uint32, true);
                defer c_ovf_idx.deinit();
                var c_ovf_val = try allocGuarded(&ctx, &.{S2_MAX_OVF}, .int32, true);
                defer c_ovf_val.deinit();
                var c_ovf_cnt = try allocGuarded(&ctx, &.{1}, .uint32, true);
                defer c_ovf_cnt.deinit();
                for ([_]coop.Stage2BmVariant{ .bm32, .bm64 }) |variant| {
                    @memset(c_y.slice(i32), 0);
                    c_ovf_cnt.slice(u32)[0] = 0;
                    var cb = try ctx.beginCommandBuffer(false);
                    var enc = try cb.beginCompute();
                    try TestPromptShim.coopS2(ctx.dev, &ctx.pipelines, &enc, .{
                        .format = zs.fmt,
                        .variant = variant,
                        .act_q = c_act_q.t,
                        .w_dn_pack = w2.t,
                        .ms_dn = ms2_u8.t,
                        .act_s = c_act_s.t,
                        .ws_dn = ws2.t,
                        .tiles = c_tiles.t,
                        .tcount = c_tcount.t,
                        .order = c_order.t,
                        .scores = c_scores.t,
                        .y = c_y.t,
                        .ovf_idx = c_ovf_idx.t,
                        .ovf_val = c_ovf_val.t,
                        .ovf_cnt = c_ovf_cnt.t,
                    });
                    enc.end();
                    _ = try cb.commitAndWait();
                    try std.testing.expectEqual(@as(u32, 0), c_ovf_cnt.slice(u32)[0]);
                    for (0..128) |col| {
                        try std.testing.expectEqual(@as(i32, 0), c_y.slice(i32)[col]);
                    }
                }
            }
        }
    }
}

// ── Test 4 & 5: Hybrid M = 17..511 0-ULP Parity + f64 Oracle + NaN/Inf ──────

fn runHybridFormatParity(alloc: std.mem.Allocator, fmt: hyb.HintPromptFormat) !void {
    var ctx = qs.Context.init(alloc) catch return error.SkipZigTest;
    defer ctx.deinit();
    if (!isNaxMetal(&ctx)) return error.SkipZigTest;

    const fmt_tag = @tagName(fmt);
    if (fmt.facts().served_expert_prompt) try nax_int8.prewarmHintPrompt(ctx.dev, &ctx.pipelines, fmt);

    // Stage-1 weights: E=256, N=1024, K=2048 (`w1_ref_i8` = 512 MiB, freed before Stage-2)
    {
        const w1_rb = rowBytes(fmt, K_DIM);
        var w1 = try allocGuarded(&ctx, &.{ E_FULL, S1_N, @intCast(w1_rb) }, .uint8, false);
        defer w1.deinit();
        var ms1_u64 = try allocGuarded(&ctx, &.{ E_FULL, S1_N, S1_NB }, .uint64, false);
        defer ms1_u64.deinit();
        const ms1_d: usize = if (fmt.isMs8Bit()) msLastDim(fmt, K_DIM) else 1;
        var ms1_u8 = try allocGuarded(&ctx, &.{ E_FULL, S1_N, @intCast(ms1_d) }, .uint8, false);
        defer ms1_u8.deinit();
        var ws1 = try allocGuarded(&ctx, &.{ E_FULL, S1_N, S1_NB }, .float32, false);
        defer ws1.deinit();
        var w1_ref = try allocGuarded(&ctx, &.{ E_FULL, S1_N, K_DIM }, .int8, false);
        defer w1_ref.deinit();

        fillU8(w1.slice(u8), 0x4101 ^ @as(u64, @backingInt(fmt)));
        fillU64(ms1_u64.slice(u64), 0x4102 ^ @as(u64, @backingInt(fmt)));
        fillU8(ms1_u8.slice(u8), 0x4103 ^ @as(u64, @backingInt(fmt)));
        fillF32(ws1.slice(f32), 0x4104 ^ @as(u64, @backingInt(fmt)), 0.008);
        decodePackedWeightsToI8(
            fmt,
            w1.slice(u8),
            if (fmt.isMs8Bit()) null else ms1_u64.slice(u64),
            if (fmt.isMs8Bit()) ms1_u8.slice(u8) else null,
            E_FULL * S1_N,
            K_DIM,
            w1_ref.slice(i8),
        );
        const ms1_t = if (fmt.isMs8Bit()) ms1_u8.t else ms1_u64.t;

        const Cases = [_]struct { m: u32, mode: HybridDist, oracle: bool }{
            .{ .m = 17, .mode = .all_cold, .oracle = true },
            .{ .m = 17, .mode = .all_hot, .oracle = true },
            .{ .m = 32, .mode = .zipf, .oracle = true },
            .{ .m = 64, .mode = .exact_64, .oracle = false },
            .{ .m = 187, .mode = .multi_tile_tail, .oracle = false },
            .{ .m = 511, .mode = .zipf, .oracle = false },
        };

        for (Cases) |c| {
            const tp: u32 = c.m * @as(u32, TOPK);
            const max_u: u32 = @min(tp, @as(u32, E_FULL));
            const max_ht: u32 = route.hybridMaxHotTiles(tp);

            var x1 = try allocGuarded(&ctx, &.{ @intCast(c.m), K_DIM }, .bfloat16, false);
            defer x1.deinit();
            var inds = try allocGuarded(&ctx, &.{@intCast(tp)}, .uint32, false);
            defer inds.deinit();
            fillBf16(x1.slice(u16), 0x5100 +% c.m, 0.35);
            if (c.m == 32) {
                // Inject NaN and +Inf on token 31 to verify non-finite parity too
                x1.slice(u16)[31 * K_DIM + 0] = 0x7FC0;
                x1.slice(u16)[31 * K_DIM + 16] = 0x7F80;
            }
            fillHybridInds(inds.slice(u32), c.mode, E_FULL, 0x6100 +% c.m);

            var active_exp = try allocGuarded(&ctx, &.{@intCast(max_u)}, .uint32, false);
            defer active_exp.deinit();
            var exp_off = try allocGuarded(&ctx, &.{@intCast(max_u + 1)}, .uint32, false);
            defer exp_off.deinit();
            var num_active = try allocGuarded(&ctx, &.{1}, .uint32, false);
            defer num_active.deinit();
            var sorted_pair = try allocGuarded(&ctx, &.{@intCast(tp)}, .uint32, false);
            defer sorted_pair.deinit();
            var inv_pair = try allocGuarded(&ctx, &.{@intCast(tp)}, .uint32, false);
            defer inv_pair.deinit();
            var hot_tiles = try allocGuarded(&ctx, &.{ @intCast(max_ht), 4 }, .uint32, false);
            defer hot_tiles.deinit();
            var hot_meta = try allocGuarded(&ctx, &.{2}, .uint32, false);
            defer hot_meta.deinit();
            var y1_ref = try allocGuarded(&ctx, &.{ @intCast(tp), S1_N }, .bfloat16, false);
            defer y1_ref.deinit();
            var y1_v2 = try allocGuarded(&ctx, &.{ @intCast(tp), S1_N }, .bfloat16, true);
            defer y1_v2.deinit();

            {
                var cb = try ctx.beginCommandBuffer(false);
                var enc = try cb.beginCompute();
                _ = try route.encodeMoeGroupSmallMHybrid(ctx.dev, &ctx.pipelines, &enc, .{
                    .inds = inds.t,
                    .active_exp = active_exp.t,
                    .exp_off = exp_off.t,
                    .num_active = num_active.t,
                    .sorted_pair = sorted_pair.t,
                    .inv_pair = inv_pair.t,
                    .hot_tiles = hot_tiles.t,
                    .hot_meta = hot_meta.t,
                });
                enc.end();
                _ = try cb.commitAndWait();
            }

            const cs1_ins = [_]qs.Tensor{ x1.t, w1_ref.t, ws1.t, active_exp.t, exp_off.t, num_active.t, sorted_pair.t, hot_meta.t };
            const hs1_ins = [_]qs.Tensor{ x1.t, w1_ref.t, ws1.t, hot_tiles.t, hot_meta.t, sorted_pair.t };
            const y1_outs = [_]qs.Tensor{y1_ref.t};
            var ref_cs1 = try compileRefI8(alloc, &ctx, "ref_cold_s1_i8", "", REF_COLD_S1_I8_SRC, &.{ "X_ROT", "W_I8", "WS", "ACTIVE_EXP", "EXP_OFF", "NUM_ACTIVE", "SORTED_PAIR", "HOT_META" }, &cs1_ins, &y1_outs);
            defer ref_cs1.deinit(alloc);
            var ref_hs1 = try compileRefI8(alloc, &ctx, "ref_hot_s1_i8", v1_mpp_src, REF_HOT_S1_I8_SRC, &.{ "X_ROT", "W_I8", "WS", "HOT_TILES", "HOT_META", "SORTED_PAIR" }, &hs1_ins, &y1_outs);
            defer ref_hs1.deinit(alloc);

            {
                var cb = try ctx.beginCommandBuffer(false);
                var enc = try cb.beginCompute();
                try qmlx.custom_kernel.dispatchPsoRw(ctx.dev, &ctx.pipelines, &enc, ref_cs1.pso, ref_cs1.gen.shape_infos, &cs1_ins, &y1_outs, .{ 32, S1_N / 2, max_u }, .{ 32, 8, 1 }, null);
                try qmlx.custom_kernel.dispatchPsoRw(ctx.dev, &ctx.pipelines, &enc, ref_hs1.pso, ref_hs1.gen.shape_infos, &hs1_ins, &y1_outs, .{ (S1_N / 64) * 128, max_ht, 1 }, .{ 128, 1, 1 }, null);
                enc.end();
                _ = try cb.commitAndWait();
            }
            {
                const rt_before = ctx.dev.runtimeCompileCount();
                var cb = try ctx.beginCommandBuffer(false);
                var enc = try cb.beginCompute();
                try TestPromptShim.coldS1(ctx.dev, &ctx.pipelines, &enc, .{
                    .format = fmt,
                    .x_rot = x1.t,
                    .w = w1.t,
                    .ms = ms1_t,
                    .ws = ws1.t,
                    .active_exp = active_exp.t,
                    .exp_off = exp_off.t,
                    .num_active = num_active.t,
                    .sorted_pair = sorted_pair.t,
                    .hot_meta = hot_meta.t,
                    .y = y1_v2.t,
                });
                try TestPromptShim.hotS1(ctx.dev, &ctx.pipelines, &enc, .{
                    .format = fmt,
                    .x_rot = x1.t,
                    .w = w1.t,
                    .ms = ms1_t,
                    .ws = ws1.t,
                    .hot_tiles = hot_tiles.t,
                    .hot_meta = hot_meta.t,
                    .sorted_pair = sorted_pair.t,
                    .y = y1_v2.t,
                });
                if (fmt.facts().served_expert_prompt) try std.testing.expectEqual(rt_before, ctx.dev.runtimeCompileCount());
                enc.end();
                _ = try cb.commitAndWait();
            }
            try harness.verifyAllOutputsExact(&.{.{ .name = "hybrid_s1", .v1 = y1_ref.gt, .v2 = y1_v2.gt }}, fmt_tag);

            // Independent CPU f64 matmul oracle on sampled hot + cold rows (finite tokens only)
            if (c.oracle) {
                const n_act = num_active.slice(u32)[0];
                const ae = active_exp.slice(u32);
                const eo = exp_off.slice(u32);
                const sp = sorted_pair.slice(u32);
                const xs_h = x1.slice(u16);
                const wi8 = w1_ref.slice(i8);
                const wsh = ws1.slice(f32);
                const got_h = y1_v2.slice(u16);
                const u_sample = @min(n_act, 6);
                for (0..u_sample) |u| {
                    const ex = ae[u];
                    const row_idx = eo[u];
                    const tok = sp[row_idx] / TOPK;
                    if (tok == 31 and c.m == 32) continue;
                    for ([_]usize{ 0, 17, 511, 1023 }) |col| {
                        var sum: f64 = 0.0;
                        const w_base = (@as(usize, ex) * S1_N + col) * K_DIM;
                        const ws_base = (@as(usize, ex) * S1_N + col) * S1_NB;
                        for (0..S1_NB) |g| {
                            var blk: f64 = 0.0;
                            for (0..256) |j| {
                                const k = g * 256 + j;
                                blk += @as(f64, @floatFromInt(wi8[w_base + k])) * @as(f64, bf16BitsToF32(xs_h[tok * K_DIM + k]));
                            }
                            sum += blk * @as(f64, wsh[ws_base + g]);
                        }
                        const want = f32ToBf16Bits(@floatCast(sum));
                        try std.testing.expect(bf16UlpDist(want, got_h[row_idx * S1_N + col]) <= 1);
                    }
                }
            }
        }
    }

    // Stage-2 weights: E=256, N=2048, K=512 (`w2_ref_i8` = 256 MiB)
    {
        const w2_rb = rowBytes(fmt, INTER);
        var w2 = try allocGuarded(&ctx, &.{ E_FULL, S2_N, @intCast(w2_rb) }, .uint8, false);
        defer w2.deinit();
        var ms2_u64 = try allocGuarded(&ctx, &.{ E_FULL, S2_N, S2_NB }, .uint64, false);
        defer ms2_u64.deinit();
        const ms2_d: usize = if (fmt.isMs8Bit()) msLastDim(fmt, INTER) else 1;
        var ms2_u8 = try allocGuarded(&ctx, &.{ E_FULL, S2_N, @intCast(ms2_d) }, .uint8, false);
        defer ms2_u8.deinit();
        var ws2 = try allocGuarded(&ctx, &.{ E_FULL, S2_N, S2_NB }, .float32, false);
        defer ws2.deinit();
        var w2_ref = try allocGuarded(&ctx, &.{ E_FULL, S2_N, INTER }, .int8, false);
        defer w2_ref.deinit();

        fillU8(w2.slice(u8), 0x4201 ^ @as(u64, @backingInt(fmt)));
        fillU64(ms2_u64.slice(u64), 0x4202 ^ @as(u64, @backingInt(fmt)));
        fillU8(ms2_u8.slice(u8), 0x4203 ^ @as(u64, @backingInt(fmt)));
        fillF32(ws2.slice(f32), 0x4204 ^ @as(u64, @backingInt(fmt)), 0.008);
        decodePackedWeightsToI8(
            fmt,
            w2.slice(u8),
            if (fmt.isMs8Bit()) null else ms2_u64.slice(u64),
            if (fmt.isMs8Bit()) ms2_u8.slice(u8) else null,
            E_FULL * S2_N,
            INTER,
            w2_ref.slice(i8),
        );
        const ms2_t = if (fmt.isMs8Bit()) ms2_u8.t else ms2_u64.t;

        const Cases = [_]struct { m: u32, mode: HybridDist, oracle: bool }{
            .{ .m = 17, .mode = .all_cold, .oracle = true },
            .{ .m = 17, .mode = .all_hot, .oracle = true },
            .{ .m = 32, .mode = .zipf, .oracle = true },
            .{ .m = 64, .mode = .exact_64, .oracle = false },
            .{ .m = 187, .mode = .multi_tile_tail, .oracle = false },
            .{ .m = 511, .mode = .zipf, .oracle = false },
        };

        for (Cases) |c| {
            const tp: u32 = c.m * @as(u32, TOPK);
            const max_u: u32 = @min(tp, @as(u32, E_FULL));
            const max_ht: u32 = route.hybridMaxHotTiles(tp);

            var act = try allocGuarded(&ctx, &.{ @intCast(tp), INTER }, .bfloat16, false);
            defer act.deinit();
            var scores = try allocGuarded(&ctx, &.{@intCast(tp)}, .bfloat16, false);
            defer scores.deinit();
            var inds = try allocGuarded(&ctx, &.{@intCast(tp)}, .uint32, false);
            defer inds.deinit();
            fillBf16(act.slice(u16), 0x5200 +% c.m, 0.35);
            fillBf16(scores.slice(u16), 0x5300 +% c.m, 0.5);
            if (c.m == 32) {
                act.slice(u16)[(tp - 1) * INTER + 0] = 0x7FC0;
                act.slice(u16)[(tp - 2) * INTER + 0] = 0xFF80;
            }
            fillHybridInds(inds.slice(u32), c.mode, E_FULL, 0x6200 +% c.m);

            var active_exp = try allocGuarded(&ctx, &.{@intCast(max_u)}, .uint32, false);
            defer active_exp.deinit();
            var exp_off = try allocGuarded(&ctx, &.{@intCast(max_u + 1)}, .uint32, false);
            defer exp_off.deinit();
            var num_active = try allocGuarded(&ctx, &.{1}, .uint32, false);
            defer num_active.deinit();
            var sorted_pair = try allocGuarded(&ctx, &.{@intCast(tp)}, .uint32, false);
            defer sorted_pair.deinit();
            var inv_pair = try allocGuarded(&ctx, &.{@intCast(tp)}, .uint32, false);
            defer inv_pair.deinit();
            var hot_tiles = try allocGuarded(&ctx, &.{ @intCast(max_ht), 4 }, .uint32, false);
            defer hot_tiles.deinit();
            var hot_meta = try allocGuarded(&ctx, &.{2}, .uint32, false);
            defer hot_meta.deinit();
            var y2_ref = try allocGuarded(&ctx, &.{ @intCast(tp), S2_N }, .bfloat16, false);
            defer y2_ref.deinit();
            var y2_v2 = try allocGuarded(&ctx, &.{ @intCast(tp), S2_N }, .bfloat16, true);
            defer y2_v2.deinit();

            {
                var cb = try ctx.beginCommandBuffer(false);
                var enc = try cb.beginCompute();
                _ = try route.encodeMoeGroupSmallMHybrid(ctx.dev, &ctx.pipelines, &enc, .{
                    .inds = inds.t,
                    .active_exp = active_exp.t,
                    .exp_off = exp_off.t,
                    .num_active = num_active.t,
                    .sorted_pair = sorted_pair.t,
                    .inv_pair = inv_pair.t,
                    .hot_tiles = hot_tiles.t,
                    .hot_meta = hot_meta.t,
                });
                enc.end();
                _ = try cb.commitAndWait();
            }

            const cs2_ins = [_]qs.Tensor{ act.t, w2_ref.t, ws2.t, active_exp.t, exp_off.t, num_active.t, sorted_pair.t, scores.t, hot_meta.t };
            const hs2_ins = [_]qs.Tensor{ act.t, w2_ref.t, ws2.t, hot_tiles.t, hot_meta.t, sorted_pair.t, scores.t };
            const y2_outs = [_]qs.Tensor{y2_ref.t};
            var ref_cs2 = try compileRefI8(alloc, &ctx, "ref_cold_s2_i8", "", REF_COLD_S2_I8_SRC, &.{ "X_ROT", "W_I8", "WS", "ACTIVE_EXP", "EXP_OFF", "NUM_ACTIVE", "SORTED_PAIR", "SCORES", "HOT_META" }, &cs2_ins, &y2_outs);
            defer ref_cs2.deinit(alloc);
            var ref_hs2 = try compileRefI8(alloc, &ctx, "ref_hot_s2_i8", v1_mpp_src, REF_HOT_S2_I8_SRC, &.{ "ACT_ROT", "W_I8", "WS", "HOT_TILES", "HOT_META", "SORTED_PAIR", "SCORES" }, &hs2_ins, &y2_outs);
            defer ref_hs2.deinit(alloc);

            {
                var cb = try ctx.beginCommandBuffer(false);
                var enc = try cb.beginCompute();
                try qmlx.custom_kernel.dispatchPsoRw(ctx.dev, &ctx.pipelines, &enc, ref_cs2.pso, ref_cs2.gen.shape_infos, &cs2_ins, &y2_outs, .{ 32, S2_N / 4, max_u }, .{ 32, 8, 1 }, null);
                try qmlx.custom_kernel.dispatchPsoRw(ctx.dev, &ctx.pipelines, &enc, ref_hs2.pso, ref_hs2.gen.shape_infos, &hs2_ins, &y2_outs, .{ (S2_N / 64) * 128, max_ht, 1 }, .{ 128, 1, 1 }, null);
                enc.end();
                _ = try cb.commitAndWait();
            }
            {
                const rt_before = ctx.dev.runtimeCompileCount();
                var cb = try ctx.beginCommandBuffer(false);
                var enc = try cb.beginCompute();
                try TestPromptShim.coldS2(ctx.dev, &ctx.pipelines, &enc, .{
                    .format = fmt,
                    .x_rot = act.t,
                    .w = w2.t,
                    .ms = ms2_t,
                    .ws = ws2.t,
                    .active_exp = active_exp.t,
                    .exp_off = exp_off.t,
                    .num_active = num_active.t,
                    .sorted_pair = sorted_pair.t,
                    .scores = scores.t,
                    .hot_meta = hot_meta.t,
                    .y = y2_v2.t,
                });
                try TestPromptShim.hotS2(ctx.dev, &ctx.pipelines, &enc, .{
                    .format = fmt,
                    .act_rot = act.t,
                    .w = w2.t,
                    .ms = ms2_t,
                    .ws = ws2.t,
                    .hot_tiles = hot_tiles.t,
                    .hot_meta = hot_meta.t,
                    .sorted_pair = sorted_pair.t,
                    .scores = scores.t,
                    .y = y2_v2.t,
                });
                if (fmt.facts().served_expert_prompt) try std.testing.expectEqual(rt_before, ctx.dev.runtimeCompileCount());
                enc.end();
                _ = try cb.commitAndWait();
            }
            try harness.verifyAllOutputsExact(&.{.{ .name = "hybrid_s2", .v1 = y2_ref.gt, .v2 = y2_v2.gt }}, fmt_tag);

            if (c.oracle) {
                const n_act = num_active.slice(u32)[0];
                const ae = active_exp.slice(u32);
                const eo = exp_off.slice(u32);
                const sp = sorted_pair.slice(u32);
                const ah = act.slice(u16);
                const sh = scores.slice(u16);
                const wi8 = w2_ref.slice(i8);
                const wsh = ws2.slice(f32);
                const got_h = y2_v2.slice(u16);
                const u_sample = @min(n_act, 6);
                for (0..u_sample) |u| {
                    const ex = ae[u];
                    const row_idx = eo[u];
                    if (c.m == 32 and row_idx >= tp - 2) continue;
                    const sc: f64 = bf16BitsToF32(sh[sp[row_idx]]);
                    for ([_]usize{ 0, 19, 1023, 2047 }) |col| {
                        var sum: f64 = 0.0;
                        const w_base = (@as(usize, ex) * S2_N + col) * INTER;
                        const ws_base = (@as(usize, ex) * S2_N + col) * S2_NB;
                        for (0..S2_NB) |g| {
                            var blk: f64 = 0.0;
                            for (0..256) |j| {
                                const k = g * 256 + j;
                                blk += @as(f64, @floatFromInt(wi8[w_base + k])) * @as(f64, bf16BitsToF32(ah[row_idx * INTER + k]));
                            }
                            sum += blk * @as(f64, wsh[ws_base + g]);
                        }
                        const want = f32ToBf16Bits(@floatCast(sum * sc));
                        try std.testing.expect(bf16UlpDist(want, got_h[row_idx * S2_N + col]) <= 1);
                    }
                }
            }
        }
    }
}

test "hint4v2 prompt parity: Hybrid M=17..511 HINT4/5/6 s16d16 Cold/Hot S1 & S2 0-ULP vs direct int8 + f64 oracle" {
    for (ALL_V2_PROMPT_FMTS) |fmt| {
        try runHybridFormatParity(std.testing.allocator, fmt);
    }
}

// ── Test 6 & 7: Coop B256 M = 512..7168 Stage-1 & Stage-2 DET5 0-ULP Parity ─

fn runCoopFormatParity(alloc: std.mem.Allocator, fmt: hyb.HintPromptFormat) !void {
    var ctx = qs.Context.init(alloc) catch return error.SkipZigTest;
    defer ctx.deinit();
    if (!isNaxMetal(&ctx)) return error.SkipZigTest;

    const fmt_tag = @tagName(fmt);
    if (fmt.facts().served_expert_prompt) try nax_int8.prewarmHintPrompt(ctx.dev, &ctx.pipelines, fmt);

    // Stage 1: ko32_f2 (512..2048) & ko64_f1 (2049..5120), full E=256
    {
        const w1_rb = rowBytes(fmt, K_DIM);
        var w_gu_p = try allocGuarded(&ctx, &.{ E_FULL, S1_N, @intCast(w1_rb) }, .uint8, false);
        defer w_gu_p.deinit();
        var ms_gu64 = try allocGuarded(&ctx, &.{ E_FULL, S1_N, S1_NB }, .uint64, false);
        defer ms_gu64.deinit();
        const ms1_d: usize = if (fmt.isMs8Bit()) msLastDim(fmt, K_DIM) else 1;
        var ms_gu8 = try allocGuarded(&ctx, &.{ E_FULL, S1_N, @intCast(ms1_d) }, .uint8, false);
        defer ms_gu8.deinit();
        var ws_gu = try allocGuarded(&ctx, &.{ E_FULL, S1_N, S1_NB }, .float32, false);
        defer ws_gu.deinit();
        var w_gu_ref = try allocGuarded(&ctx, &.{ E_FULL, S1_N, K_DIM }, .int8, false);
        defer w_gu_ref.deinit();

        fillU8(w_gu_p.slice(u8), 0x7101 ^ @as(u64, @backingInt(fmt)));
        fillU64(ms_gu64.slice(u64), 0x7102 ^ @as(u64, @backingInt(fmt)));
        fillU8(ms_gu8.slice(u8), 0x7103 ^ @as(u64, @backingInt(fmt)));
        fillF32(ws_gu.slice(f32), 0x7104 ^ @as(u64, @backingInt(fmt)), 0.008);
        decodePackedWeightsToI8(
            fmt,
            w_gu_p.slice(u8),
            if (fmt.isMs8Bit()) null else ms_gu64.slice(u64),
            if (fmt.isMs8Bit()) ms_gu8.slice(u8) else null,
            E_FULL * S1_N,
            K_DIM,
            w_gu_ref.slice(i8),
        );
        const ms_t = if (fmt.isMs8Bit()) ms_gu8.t else ms_gu64.t;

        const S1Cases = [_]struct { m: usize, dist: CoopDist, variant: coop.Stage1Hint4lVariant }{
            .{ .m = 512, .dist = .zipf, .variant = .ko32_f2 },
            .{ .m = 1004, .dist = .all_hot, .variant = .ko32_f2 },
            .{ .m = 2048, .dist = .zipf, .variant = .ko32_f2 },
            .{ .m = 2049, .dist = .zipf, .variant = .ko64_f1 },
            .{ .m = 4096, .dist = .zipf, .variant = .ko64_f1 },
            .{ .m = 5120, .dist = .zipf, .variant = .ko64_f1 }, // domain top (S5)
        };

        for (S1Cases) |c| {
            const tp: usize = c.m * TOPK;
            const mt_ref: usize = (tp + 63) / 64 + E_FULL;

            var xq = try allocGuarded(&ctx, &.{ @intCast(c.m), K_DIM }, .int8, false);
            defer xq.deinit();
            var xs = try allocGuarded(&ctx, &.{ S1_NB, @intCast(c.m) }, .float32, false);
            defer xs.deinit();
            fillI8(xq.slice(i8), 0x8100 +% c.m);
            fillF32(xs.slice(f32), 0x8200 +% c.m, 0.05);
            if (c.m == 512) {
                xs.slice(f32)[0] = std.math.nan(f32);
                xs.slice(f32)[1] = std.math.inf(f32);
            }

            const inds = try alloc.alloc(u32, tp);
            defer alloc.free(inds);
            fillCoopInds(inds, E_FULL, c.dist, 0x8300 +% c.m);

            var tiles_ref = try allocGuarded(&ctx, &.{ @intCast(mt_ref), 4 }, .uint32, false);
            defer tiles_ref.deinit();
            var tcount_ref = try allocGuarded(&ctx, &.{1}, .uint32, false);
            defer tcount_ref.deinit();
            var rmap_ref = try allocGuarded(&ctx, &.{@intCast(tp)}, .uint32, false);
            defer rmap_ref.deinit();
            _ = try buildCoopTiles(alloc, inds, E_FULL, 64, tiles_ref.slice(u32), tcount_ref.slice(u32), rmap_ref.slice(u32), null);

            var act_ref = try allocGuarded(&ctx, &.{ @intCast(tp), INTER }, .bfloat16, false);
            defer act_ref.deinit();
            var act_v2 = try allocGuarded(&ctx, &.{ @intCast(tp), INTER }, .bfloat16, true);
            defer act_v2.deinit();

            {
                var cb = try ctx.beginCommandBuffer(false);
                var enc = try cb.beginCompute();
                _ = try coop.encodeMoeCoopStage1DirectB256(ctx.dev, &ctx.pipelines, &enc, .{
                    .xq = xq.t,
                    .w_gu = w_gu_ref.t,
                    .xs = xs.t,
                    .ws_gu = ws_gu.t,
                    .tiles = tiles_ref.t,
                    .tcount = tcount_ref.t,
                    .rmap = rmap_ref.t,
                    .act_sw = act_ref.t,
                });
                const rt_before = ctx.dev.runtimeCompileCount();
                const s1_name = try TestPromptShim.coopS1Variant(ctx.dev, &ctx.pipelines, &enc, .{
                    .format = fmt,
                    .xq = xq.t,
                    .w_gu_pack = w_gu_p.t,
                    .ms_gu = ms_t,
                    .xs = xs.t,
                    .ws_gu = ws_gu.t,
                    .tiles = tiles_ref.t,
                    .tcount = tcount_ref.t,
                    .rmap = rmap_ref.t,
                    .act_sw = act_v2.t,
                }, c.variant);
                if (fmt.facts().served_expert_prompt) try std.testing.expectEqual(rt_before, ctx.dev.runtimeCompileCount());
                const want_substr: []const u8 = if (c.variant == .ko32_f2) "ko32_f2" else "ko64_f1";
                try std.testing.expect(std.mem.indexOf(u8, s1_name, want_substr) != null);
                enc.end();
                _ = try cb.commitAndWait();
            }
            try harness.verifyAllOutputsExact(&.{.{ .name = "coop_s1", .v1 = act_ref.gt, .v2 = act_v2.gt }}, fmt_tag);
        }
    }

    // Stage 2 DET5: bm32 (512..1004) & bm64 (1005..7168), full E=256, edge counts + overflow + NaN/Inf
    {
        const w2_rb = rowBytes(fmt, INTER);
        var w_dn_p = try allocGuarded(&ctx, &.{ E_FULL, S2_N, @intCast(w2_rb) }, .uint8, false);
        defer w_dn_p.deinit();
        var ms_dn64 = try allocGuarded(&ctx, &.{ E_FULL, S2_N, S2_NB }, .uint64, false);
        defer ms_dn64.deinit();
        const ms2_d: usize = if (fmt.isMs8Bit()) msLastDim(fmt, INTER) else 1;
        var ms_dn8 = try allocGuarded(&ctx, &.{ E_FULL, S2_N, @intCast(ms2_d) }, .uint8, false);
        defer ms_dn8.deinit();
        var ws_dn = try allocGuarded(&ctx, &.{ E_FULL, S2_N, S2_NB }, .float32, false);
        defer ws_dn.deinit();
        var w_dn_ref = try allocGuarded(&ctx, &.{ E_FULL, S2_N, INTER }, .int8, false);
        defer w_dn_ref.deinit();

        fillU8(w_dn_p.slice(u8), 0x7201 ^ @as(u64, @backingInt(fmt)));
        fillU64(ms_dn64.slice(u64), 0x7202 ^ @as(u64, @backingInt(fmt)));
        fillU8(ms_dn8.slice(u8), 0x7203 ^ @as(u64, @backingInt(fmt)));
        fillF32(ws_dn.slice(f32), 0x7204 ^ @as(u64, @backingInt(fmt)), 0.008);
        decodePackedWeightsToI8(
            fmt,
            w_dn_p.slice(u8),
            if (fmt.isMs8Bit()) null else ms_dn64.slice(u64),
            if (fmt.isMs8Bit()) ms_dn8.slice(u8) else null,
            E_FULL * S2_N,
            INTER,
            w_dn_ref.slice(i8),
        );
        const ms_t = if (fmt.isMs8Bit()) ms_dn8.t else ms_dn64.t;

        const S2Cases = [_]struct { m: usize, dist: CoopDist, variant: coop.Stage2BmVariant, scale_mul: f32 }{
            .{ .m = 512, .dist = .edge_counts, .variant = .bm32, .scale_mul = 1.0 },
            .{ .m = 512, .dist = .all_hot, .variant = .bm32, .scale_mul = 30.0 }, // deliberate DET5 overflow
            .{ .m = 1004, .dist = .zipf, .variant = .bm32, .scale_mul = 1.0 },
            .{ .m = 1005, .dist = .edge_counts, .variant = .bm64, .scale_mul = 1.0 },
            .{ .m = 4096, .dist = .zipf, .variant = .bm64, .scale_mul = 1.0 },
            .{ .m = 7168, .dist = .zipf, .variant = .bm64, .scale_mul = 1.0 }, // domain top (S5)
        };

        for (S2Cases) |c| {
            try std.testing.expectEqual(c.variant, coop.selectStage2Hint4lVariant(@intCast(c.m)));
            const tp: usize = c.m * TOPK;
            const mt: usize = (tp + 63) / 64 + E_FULL;

            var act_q = try allocGuarded(&ctx, &.{ @intCast(tp), INTER }, .int8, false);
            defer act_q.deinit();
            var act_s = try allocGuarded(&ctx, &.{ S2_NB, @intCast(tp) }, .float32, false);
            defer act_s.deinit();
            var scores = try allocGuarded(&ctx, &.{@intCast(tp)}, .bfloat16, false);
            defer scores.deinit();
            fillI8(act_q.slice(i8), 0x9100 +% c.m);
            fillF32(act_s.slice(f32), 0x9200 +% c.m, 0.02);
            if (c.scale_mul > 1.0) {
                // Spike the first 16 token-expert rows so DET5 overflow fires
                // heavily while staying strictly below S2_MAX_OVF (no atomic truncation).
                const as_sl = act_s.slice(f32);
                const spike_rows: usize = @min(tp, 16);
                for (0..S2_NB) |blk| {
                    for (0..spike_rows) |r| {
                        as_sl[blk * tp + r] *= c.scale_mul;
                    }
                }
            }
            fillBf16(scores.slice(u16), 0x9300 +% c.m, 0.25);

            const inds = try alloc.alloc(u32, tp);
            defer alloc.free(inds);
            fillCoopInds(inds, E_FULL, c.dist, 0x9400 +% c.m);

            var tiles = try allocGuarded(&ctx, &.{ @intCast(mt), 4 }, .uint32, false);
            defer tiles.deinit();
            var tcount = try allocGuarded(&ctx, &.{1}, .uint32, false);
            defer tcount.deinit();
            var order = try allocGuarded(&ctx, &.{@intCast(tp)}, .uint32, false);
            defer order.deinit();
            _ = try buildCoopTiles(alloc, inds, E_FULL, 64, tiles.slice(u32), tcount.slice(u32), null, order.slice(u32));

            var y_ref = try allocGuarded(&ctx, &.{ @intCast(c.m), S2_N }, .int32, false);
            defer y_ref.deinit();
            var ovf_idx_ref = try allocGuarded(&ctx, &.{S2_MAX_OVF}, .uint32, false);
            defer ovf_idx_ref.deinit();
            var ovf_val_ref = try allocGuarded(&ctx, &.{S2_MAX_OVF}, .int32, false);
            defer ovf_val_ref.deinit();
            var ovf_cnt_ref = try allocGuarded(&ctx, &.{1}, .uint32, false);
            defer ovf_cnt_ref.deinit();

            var y_v2 = try allocGuarded(&ctx, &.{ @intCast(c.m), S2_N }, .int32, true);
            defer y_v2.deinit();
            var ovf_idx_v2 = try allocGuarded(&ctx, &.{S2_MAX_OVF}, .uint32, true);
            defer ovf_idx_v2.deinit();
            var ovf_val_v2 = try allocGuarded(&ctx, &.{S2_MAX_OVF}, .int32, true);
            defer ovf_val_v2.deinit();
            var ovf_cnt_v2 = try allocGuarded(&ctx, &.{1}, .uint32, true);
            defer ovf_cnt_v2.deinit();

            @memset(y_ref.slice(i32), 0);
            @memset(y_v2.slice(i32), 0);
            ovf_cnt_ref.slice(u32)[0] = 0;
            ovf_cnt_v2.slice(u32)[0] = 0;

            {
                var cb = try ctx.beginCommandBuffer(false);
                var enc = try cb.beginCompute();
                _ = try coop.encodeMoeCoopStage2Det5B256(ctx.dev, &ctx.pipelines, &enc, .{
                    .variant = c.variant,
                    .act_q = act_q.t,
                    .w_dn = w_dn_ref.t,
                    .act_s = act_s.t,
                    .ws_dn = ws_dn.t,
                    .tiles = tiles.t,
                    .tcount = tcount.t,
                    .order = order.t,
                    .scores = scores.t,
                    .y = y_ref.t,
                    .ovf_idx = ovf_idx_ref.t,
                    .ovf_val = ovf_val_ref.t,
                    .ovf_cnt = ovf_cnt_ref.t,
                });
                const rt_before = ctx.dev.runtimeCompileCount();
                try TestPromptShim.coopS2(ctx.dev, &ctx.pipelines, &enc, .{
                    .format = fmt,
                    .variant = c.variant,
                    .act_q = act_q.t,
                    .w_dn_pack = w_dn_p.t,
                    .ms_dn = ms_t,
                    .act_s = act_s.t,
                    .ws_dn = ws_dn.t,
                    .tiles = tiles.t,
                    .tcount = tcount.t,
                    .order = order.t,
                    .scores = scores.t,
                    .y = y_v2.t,
                    .ovf_idx = ovf_idx_v2.t,
                    .ovf_val = ovf_val_v2.t,
                    .ovf_cnt = ovf_cnt_v2.t,
                });
                if (fmt.facts().served_expert_prompt) try std.testing.expectEqual(rt_before, ctx.dev.runtimeCompileCount());
                enc.end();
                _ = try cb.commitAndWait();
            }

            try harness.verifyAllOutputsExact(&.{
                .{ .name = "coop_s2_y", .v1 = y_ref.gt, .v2 = y_v2.gt },
                .{ .name = "coop_s2_ovf_cnt", .v1 = ovf_cnt_ref.gt, .v2 = ovf_cnt_v2.gt },
            }, fmt_tag);

            // DET5 overflow entries can arrive in threadgroup atomic order; sort by idx and compare exact pairs!
            const n_ovf = ovf_cnt_ref.slice(u32)[0];
            if (c.scale_mul > 1.0) {
                try std.testing.expect(n_ovf > 0);
                try std.testing.expect(n_ovf < S2_MAX_OVF);
            }
            if (n_ovf > 0) {
                const Entry = struct { idx: u32, val: i32 };
                const cnt = @min(@as(usize, n_ovf), S2_MAX_OVF);
                const a = try alloc.alloc(Entry, cnt);
                defer alloc.free(a);
                const b = try alloc.alloc(Entry, cnt);
                defer alloc.free(b);
                for (0..cnt) |i| {
                    a[i] = .{ .idx = ovf_idx_ref.slice(u32)[i], .val = ovf_val_ref.slice(i32)[i] };
                    b[i] = .{ .idx = ovf_idx_v2.slice(u32)[i], .val = ovf_val_v2.slice(i32)[i] };
                }
                const cmp = struct {
                    fn less(_: void, x: Entry, y: Entry) bool {
                        return if (x.idx != y.idx) x.idx < y.idx else x.val < y.val;
                    }
                }.less;
                std.mem.sort(Entry, a, {}, cmp);
                std.mem.sort(Entry, b, {}, cmp);
                try std.testing.expectEqualSlices(Entry, a, b);
            }
        }
    }
}

test "hint4v2 prompt parity: Coop B256 M=512..7168 HINT4/5/6 s16d16 Stage-1 (top 5120) & Stage-2 DET5 (top 7168) 0-ULP vs direct int8" {
    for (ALL_V2_PROMPT_FMTS) |fmt| {
        try runCoopFormatParity(std.testing.allocator, fmt);
    }
}

// ── Test 8: Large-Prefill UnpackG16 -> INT8 (S1: 5121..63488, S2: 7169..63488, cosched40 + tail + level pin + mutant) ─

test "hint4v2 prompt parity: UnpackG16 HINT4/5/6 s16d16 0-ULP + 4096/8192/16384 #301 level pin + mutants + cosched40 + partial block 16383" {
    const alloc = std.testing.allocator;
    var ctx = qs.Context.init(alloc) catch return error.SkipZigTest;
    defer ctx.deinit();
    if (!isNaxMetal(&ctx)) return error.SkipZigTest;

    // Cover both fast_full (> 8192 chunks16) and tail (!fast_full) + cosched40 persistent stride
    // + served 16K partial last block (`16383 * 32 = 524,256` chunks16 = 63 full blocks + 8,160-chunk partial block).
    const Shapes = [_]struct { rows: u32, k: u32, grid_cap: u32 }{
        .{ .rows = 32, .k = 512, .grid_cap = 0 }, // tail path (!fast_full, 1024 chunks16 = 16384 elements -> fits all 4096/8192/16384 pairs)
        .{ .rows = 2048, .k = 2048, .grid_cap = 0 }, // full grid (262,144 chunks16 = 32 blocks)
        .{ .rows = 4096, .k = 2048, .grid_cap = 40 }, // cosched40 persistent grid-stride (64 blocks over 40 TGs)
        .{ .rows = 16383, .k = 512, .grid_cap = 40 }, // partial last block (63 full + 8,160 tail over 40 TGs)
    };

    for (ALL_V2_PROMPT_FMTS) |fmt| {
        if (fmt.facts().served_expert_prompt) try nax_int8.prewarmHintPrompt(ctx.dev, &ctx.pipelines, fmt);
        const bundle = try nax_int8.hint4v2UnpackBundle(fmt);
        const mut_pso = try compileOneLevelMutant(alloc, &ctx, bundle, fmt);
        const swap_pso = try compileSelectorSwapMutant(alloc, &ctx, bundle, fmt);
        const g8_swap_pso: ?qs.Pipeline = if (fmt == .hint2v2_g8m5) try compileHint2ExtraMutant(alloc, &ctx, bundle, .g8_pair_swap) else null;
        const ms_hi_pso: ?qs.Pipeline = if (fmt == .hint2v2_g8m5) try compileHint2ExtraMutant(alloc, &ctx, bundle, .ms_hi_drop) else null;
        const nc = numCodes(fmt);
        const n_sel = numSels(fmt);
        const swap_min: usize = if (fmt == .hint2v2_g8m5) 20 else 100;
        const chunks_per_sel = @max(1, nc / 16); // 1 for HINT3 (each code twice) and HINT4, 2 for HINT5, 4 for HINT6
        const max_code: usize = (nc / 2) - 1; // 1 / 3 / 7 / 15 / 31 (+127 at sel={31,255})

        for (Shapes, 0..) |sh, s_idx| {
            const rows: usize = sh.rows;
            const k: usize = sh.k;
            const w_rb = rowBytes(fmt, k);
            const ms_d = msLastDim(fmt, k);
            var w_p = try allocGuarded(&ctx, &.{ @intCast(rows), @intCast(w_rb) }, .uint8, false);
            defer w_p.deinit();
            var ms8 = try allocGuarded(&ctx, &.{ @intCast(rows), @intCast(ms_d) }, .uint8, false);
            defer ms8.deinit();
            var q_ref = try allocGuarded(&ctx, &.{ @intCast(rows), @intCast(k) }, .int8, false);
            defer q_ref.deinit();
            var q_v2 = try allocGuarded(&ctx, &.{ @intCast(rows), @intCast(k) }, .int8, true);
            defer q_v2.deinit();

            if (s_idx == 0) {
                @memset(w_p.slice(u8), 0);
                @memset(ms8.slice(u8), 0);
                if (fmt == .hint2v2_g8m5) {
                    // Plant ALL 128 (sel, code) pairs across BOTH blk=0 (k=0..255) and odd blk=1 (k=256..511, +20B)
                    // with distinct `sel0 != sel1` per 16-weight chunk so `g8_pair_swap` and `ms_hi_drop` fail loudly,
                    // and place `(sel=31, code=1)` at element 0 of row 0 blk 0 ONLY so `one_level` hits exactly 1 diff!
                    for (0..n_sel) |sel| {
                        const sel_g0: u8 = @intCast((n_sel - 1) - sel); // row 0 gets sel=31 at k=0!
                        const sel_g1: u8 = @intCast((sel_g0 + 13) % n_sel);
                        const w_row = w_p.slice(u8)[sel * w_rb ..][0..w_rb];
                        const m_row = ms8.slice(u8)[sel * ms_d ..][0..ms_d];
                        for ([_]usize{ 0, 256 }) |k_blk| {
                            writePackedMScale(fmt, m_row, k_blk + 0, sel_g0);
                            writePackedMScale(fmt, m_row, k_blk + 8, sel_g1);
                            for (0..8) |e| {
                                const c0: u8 = if (k_blk == 0 and e == 0) 1 else @intCast((e + 2) % nc);
                                const c1: u8 = @intCast((e + 1) % nc);
                                writePackedCode(fmt, w_row, k_blk + e, c0);
                                writePackedCode(fmt, w_row, k_blk + 8 + e, c1);
                            }
                        }
                    }
                } else {
                    // Plant ALL 2048 / 4096 / 8192 / 16384 (sel, code) pairs across `256 * chunks_per_sel` chunks16,
                    // with `max_code` (3/7/15/31) explicitly at element 0 of `sel=255`'s first chunk for the 1-level mutant!
                    const max_chunks = rows * (k / 16);
                    try std.testing.expect(max_chunks >= 256 * chunks_per_sel);
                    for (0..256) |sel| {
                        for (0..chunks_per_sel) |ci| {
                            const global_chunk = sel * chunks_per_sel + ci;
                            const row = global_chunk / (k / 16);
                            const col_chunk = global_chunk % (k / 16);
                            ms8.slice(u8)[global_chunk] = @intCast(sel);
                            const w_row = w_p.slice(u8)[row * w_rb ..][0..w_rb];
                            for (0..16) |elem| {
                                const code: u8 = @intCast((ci * 16 + elem + max_code) % nc);
                                writePackedCode(fmt, w_row, col_chunk * 16 + elem, code);
                            }
                        }
                    }
                }
            } else {
                fillU8(w_p.slice(u8), 0xA100 +% @as(u64, sh.rows) ^ @as(u64, @backingInt(fmt)));
                fillU8(ms8.slice(u8), 0xA300 +% @as(u64, sh.rows) ^ @as(u64, @backingInt(fmt)));
            }

            decodePackedWeightsToI8(
                fmt,
                w_p.slice(u8),
                null,
                ms8.slice(u8),
                rows,
                k,
                q_ref.slice(i8),
            );

            const spec: nax_int8.Hint4v2UnpackSpec = .{
                .format = fmt,
                .w_pack = w_p.t,
                .m_scales = ms8.t,
                .q_out = q_v2.t,
                .total_rows = sh.rows,
                .k_dim = sh.k,
                .grid_blocks = sh.grid_cap,
            };

            try q_v2.gt.resetSentinel();
            {
                const rt_before = ctx.dev.runtimeCompileCount();
                var cb = try ctx.beginCommandBuffer(false);
                var enc = try cb.beginCompute();
                try TestPromptShim.unpack(ctx.dev, &ctx.pipelines, &enc, spec);
                if (fmt.facts().served_expert_prompt) try std.testing.expectEqual(rt_before, ctx.dev.runtimeCompileCount());
                enc.end();
                _ = try cb.commitAndWait();
            }
            try harness.verifyAllOutputsExact(&.{.{ .name = "unpack_q_out", .v1 = q_ref.gt, .v2 = q_v2.gt }}, @tagName(fmt));

            if (s_idx == 0) {
                const all_m = [_]struct { pso: ?qs.Pipeline, exact_one: bool }{
                    .{ .pso = mut_pso, .exact_one = true },
                    .{ .pso = swap_pso, .exact_one = false },
                    .{ .pso = g8_swap_pso, .exact_one = false },
                    .{ .pso = ms_hi_pso, .exact_one = false },
                };
                for (all_m) |m_case| {
                    const pso = m_case.pso orelse continue;
                    try q_v2.gt.resetSentinel();
                    {
                        var cb = try ctx.beginCommandBuffer(false);
                        var enc = try cb.beginCompute();
                        try TestPromptShim.unpackWithPso(&enc, pso, spec);
                        enc.end();
                        _ = try cb.commitAndWait();
                    }
                    var diffs: usize = 0;
                    const ref_s = q_ref.slice(i8);
                    const got_s = q_v2.slice(i8);
                    for (ref_s, got_s) |a, b| if (a != b) {
                        diffs += 1;
                    };
                    if (m_case.exact_one) {
                        try std.testing.expectEqual(@as(usize, 1), diffs);
                    } else {
                        try std.testing.expect(diffs > swap_min);
                    }
                }
            }
            if (s_idx == 0 and fmt == .hint2v2_g8m5) {
                // Direct raw `#301` (`101c56a3`) packed-bytes check: feed `pack_codes_b256_plane` +
                // `pack_mscales_g8_m5` bytes directly to GPU UnpackG16 (bypassing test packers) and assert
                // 0-ULP match across all 1,024 weights (2 rows x 2 blocks = 128 G8 groups, odd 20B/40B strides)
                // against `#301` `decode_packed`.
                var gw = try allocGuarded(&ctx, &.{ 2, 128 }, .uint8, false);
                defer gw.deinit();
                var gm = try allocGuarded(&ctx, &.{ 2, 40 }, .uint8, false);
                defer gm.deinit();
                var gq_ref = try allocGuarded(&ctx, &.{ 2, 512 }, .int8, false);
                defer gq_ref.deinit();
                var gq_gpu = try allocGuarded(&ctx, &.{ 2, 512 }, .int8, true);
                defer gq_gpu.deinit();
                @memcpy(gw.slice(u8), PACKED_301_HINT2_BYTES[0..256]);
                @memcpy(gm.slice(u8), PACKED_301_HINT2_BYTES[256..336]);
                @memcpy(std.mem.sliceAsBytes(gq_ref.slice(i8)), PACKED_301_HINT2_BYTES[336..1360]);
                try gq_gpu.gt.resetSentinel();
                {
                    var cb = try ctx.beginCommandBuffer(false);
                    var enc = try cb.beginCompute();
                    try TestPromptShim.unpack(ctx.dev, &ctx.pipelines, &enc, .{
                        .format = .hint2v2_g8m5,
                        .w_pack = gw.t,
                        .m_scales = gm.t,
                        .q_out = gq_gpu.t,
                        .total_rows = 2,
                        .k_dim = 512,
                        .grid_blocks = 0,
                    });
                    enc.end();
                    _ = try cb.commitAndWait();
                }
                try harness.verifyAllOutputsExact(&.{.{ .name = "hint2_301_packed_golden", .v1 = gq_ref.gt, .v2 = gq_gpu.gt }}, "hint2v2_301_packed_golden");
            }
        }
    }
}

// ── Test 9: Large-Prefill Served M=16383 (partial last block) UnpackG16 -> DirectB256 S1 & S2 (S5) ─

test "hint4v2 prompt parity: UnpackG16 -> DirectB256 S1 & S2 end-to-end 0-ULP at served M=16383 (HINT4/5/6)" {
    const alloc = std.testing.allocator;
    var ctx = qs.Context.init(alloc) catch return error.SkipZigTest;
    defer ctx.deinit();
    if (!isNaxMetal(&ctx)) return error.SkipZigTest;

    const m: usize = 16383; // 16K prompt at chunk 18432 (16383 % 64 == 63 -> partial last tile block)
    const tp: usize = m * TOPK;
    const mt: usize = (tp + 63) / 64 + E_FULL;

    const inds = try alloc.alloc(u32, tp);
    defer alloc.free(inds);
    fillCoopInds(inds, E_FULL, .zipf, 0x1638_3001);

    for (ALL_V2_PROMPT_FMTS) |fmt| {
        // Stage 1: UnpackG16 (cosched40) -> barrier -> DirectB256 vs #301-decoded w_ref_i8 -> DirectB256
        {
            const w1_rb = rowBytes(fmt, K_DIM);
            var w_gu_p = try allocGuarded(&ctx, &.{ E_FULL, S1_N, @intCast(w1_rb) }, .uint8, false);
            defer w_gu_p.deinit();
            var ms_gu8 = try allocGuarded(&ctx, &.{ E_FULL, S1_N, @intCast(msLastDim(fmt, K_DIM)) }, .uint8, false);
            defer ms_gu8.deinit();
            var ws_gu = try allocGuarded(&ctx, &.{ E_FULL, S1_N, S1_NB }, .float32, false);
            defer ws_gu.deinit();
            var w_gu_unp = try allocGuarded(&ctx, &.{ E_FULL, S1_N, K_DIM }, .int8, true);
            defer w_gu_unp.deinit();
            var w_gu_ref = try allocGuarded(&ctx, &.{ E_FULL, S1_N, K_DIM }, .int8, false);
            defer w_gu_ref.deinit();

            fillU8(w_gu_p.slice(u8), 0x1638_3101 ^ @as(u64, @backingInt(fmt)));
            fillU8(ms_gu8.slice(u8), 0x1638_3102 ^ @as(u64, @backingInt(fmt)));
            fillF32(ws_gu.slice(f32), 0x1638_3103 ^ @as(u64, @backingInt(fmt)), 0.008);
            decodePackedWeightsToI8(fmt, w_gu_p.slice(u8), null, ms_gu8.slice(u8), E_FULL * S1_N, K_DIM, w_gu_ref.slice(i8));

            var xq = try allocGuarded(&ctx, &.{ @intCast(m), K_DIM }, .int8, false);
            defer xq.deinit();
            var xs = try allocGuarded(&ctx, &.{ S1_NB, @intCast(m) }, .float32, false);
            defer xs.deinit();
            fillI8(xq.slice(i8), 0x1638_3104);
            fillF32(xs.slice(f32), 0x1638_3105, 0.05);

            var tiles = try allocGuarded(&ctx, &.{ @intCast(mt), 4 }, .uint32, false);
            defer tiles.deinit();
            var tcount = try allocGuarded(&ctx, &.{1}, .uint32, false);
            defer tcount.deinit();
            var rmap = try allocGuarded(&ctx, &.{@intCast(tp)}, .uint32, false);
            defer rmap.deinit();
            _ = try buildCoopTiles(alloc, inds, E_FULL, 64, tiles.slice(u32), tcount.slice(u32), rmap.slice(u32), null);

            var act_ref = try allocGuarded(&ctx, &.{ @intCast(tp), INTER }, .bfloat16, false);
            defer act_ref.deinit();
            var act_v2 = try allocGuarded(&ctx, &.{ @intCast(tp), INTER }, .bfloat16, true);
            defer act_v2.deinit();

            try w_gu_unp.gt.resetSentinel();
            try act_v2.gt.resetSentinel();
            {
                var cb = try ctx.beginCommandBuffer(false);
                var enc = try cb.beginCompute();
                _ = try coop.encodeMoeCoopStage1DirectB256(ctx.dev, &ctx.pipelines, &enc, .{
                    .xq = xq.t,
                    .w_gu = w_gu_ref.t,
                    .xs = xs.t,
                    .ws_gu = ws_gu.t,
                    .tiles = tiles.t,
                    .tcount = tcount.t,
                    .rmap = rmap.t,
                    .act_sw = act_ref.t,
                });
                try TestPromptShim.unpack(ctx.dev, &ctx.pipelines, &enc, .{
                    .format = fmt,
                    .w_pack = w_gu_p.t,
                    .m_scales = ms_gu8.t,
                    .q_out = w_gu_unp.t,
                    .total_rows = @intCast(E_FULL * S1_N),
                    .k_dim = K_DIM,
                    .grid_blocks = 40,
                });
                enc.memoryBarrierBuffers();
                _ = try coop.encodeMoeCoopStage1DirectB256(ctx.dev, &ctx.pipelines, &enc, .{
                    .xq = xq.t,
                    .w_gu = w_gu_unp.t,
                    .xs = xs.t,
                    .ws_gu = ws_gu.t,
                    .tiles = tiles.t,
                    .tcount = tcount.t,
                    .rmap = rmap.t,
                    .act_sw = act_v2.t,
                });
                enc.end();
                _ = try cb.commitAndWait();
            }
            try harness.verifyAllOutputsExact(&.{
                .{ .name = "unpack_s1_m16383_w", .v1 = w_gu_ref.gt, .v2 = w_gu_unp.gt },
                .{ .name = "unpack_s1_m16383_act", .v1 = act_ref.gt, .v2 = act_v2.gt },
            }, @tagName(fmt));
        }

        // Stage 2: UnpackG16 (cosched40) -> barrier -> DirectB256 DET5 (bm64) vs #301-decoded w_ref_i8
        {
            const w2_rb = rowBytes(fmt, INTER);
            var w_dn_p = try allocGuarded(&ctx, &.{ E_FULL, S2_N, @intCast(w2_rb) }, .uint8, false);
            defer w_dn_p.deinit();
            var ms_dn8 = try allocGuarded(&ctx, &.{ E_FULL, S2_N, @intCast(msLastDim(fmt, INTER)) }, .uint8, false);
            defer ms_dn8.deinit();
            var ws_dn = try allocGuarded(&ctx, &.{ E_FULL, S2_N, S2_NB }, .float32, false);
            defer ws_dn.deinit();
            var w_dn_unp = try allocGuarded(&ctx, &.{ E_FULL, S2_N, INTER }, .int8, true);
            defer w_dn_unp.deinit();
            var w_dn_ref = try allocGuarded(&ctx, &.{ E_FULL, S2_N, INTER }, .int8, false);
            defer w_dn_ref.deinit();

            fillU8(w_dn_p.slice(u8), 0x1638_3201 ^ @as(u64, @backingInt(fmt)));
            fillU8(ms_dn8.slice(u8), 0x1638_3202 ^ @as(u64, @backingInt(fmt)));
            fillF32(ws_dn.slice(f32), 0x1638_3203 ^ @as(u64, @backingInt(fmt)), 0.008);
            decodePackedWeightsToI8(fmt, w_dn_p.slice(u8), null, ms_dn8.slice(u8), E_FULL * S2_N, INTER, w_dn_ref.slice(i8));

            var act_q = try allocGuarded(&ctx, &.{ @intCast(tp), INTER }, .int8, false);
            defer act_q.deinit();
            var act_s = try allocGuarded(&ctx, &.{ S2_NB, @intCast(tp) }, .float32, false);
            defer act_s.deinit();
            var scores = try allocGuarded(&ctx, &.{@intCast(tp)}, .bfloat16, false);
            defer scores.deinit();
            fillI8(act_q.slice(i8), 0x1638_3204);
            fillF32(act_s.slice(f32), 0x1638_3205, 0.02);
            fillBf16(scores.slice(u16), 0x1638_3206, 0.25);

            var tiles = try allocGuarded(&ctx, &.{ @intCast(mt), 4 }, .uint32, false);
            defer tiles.deinit();
            var tcount = try allocGuarded(&ctx, &.{1}, .uint32, false);
            defer tcount.deinit();
            var order = try allocGuarded(&ctx, &.{@intCast(tp)}, .uint32, false);
            defer order.deinit();
            _ = try buildCoopTiles(alloc, inds, E_FULL, 64, tiles.slice(u32), tcount.slice(u32), null, order.slice(u32));

            var y_ref = try allocGuarded(&ctx, &.{ @intCast(m), S2_N }, .int32, false);
            defer y_ref.deinit();
            var ovf_idx_ref = try allocGuarded(&ctx, &.{S2_MAX_OVF}, .uint32, false);
            defer ovf_idx_ref.deinit();
            var ovf_val_ref = try allocGuarded(&ctx, &.{S2_MAX_OVF}, .int32, false);
            defer ovf_val_ref.deinit();
            var ovf_cnt_ref = try allocGuarded(&ctx, &.{1}, .uint32, false);
            defer ovf_cnt_ref.deinit();

            var y_v2 = try allocGuarded(&ctx, &.{ @intCast(m), S2_N }, .int32, true);
            defer y_v2.deinit();
            var ovf_idx_v2 = try allocGuarded(&ctx, &.{S2_MAX_OVF}, .uint32, true);
            defer ovf_idx_v2.deinit();
            var ovf_val_v2 = try allocGuarded(&ctx, &.{S2_MAX_OVF}, .int32, true);
            defer ovf_val_v2.deinit();
            var ovf_cnt_v2 = try allocGuarded(&ctx, &.{1}, .uint32, true);
            defer ovf_cnt_v2.deinit();

            @memset(y_ref.slice(i32), 0);
            @memset(y_v2.slice(i32), 0);
            ovf_cnt_ref.slice(u32)[0] = 0;
            ovf_cnt_v2.slice(u32)[0] = 0;
            try w_dn_unp.gt.resetSentinel();
            {
                var cb = try ctx.beginCommandBuffer(false);
                var enc = try cb.beginCompute();
                _ = try coop.encodeMoeCoopStage2Det5B256(ctx.dev, &ctx.pipelines, &enc, .{
                    .variant = .bm64,
                    .act_q = act_q.t,
                    .w_dn = w_dn_ref.t,
                    .act_s = act_s.t,
                    .ws_dn = ws_dn.t,
                    .tiles = tiles.t,
                    .tcount = tcount.t,
                    .order = order.t,
                    .scores = scores.t,
                    .y = y_ref.t,
                    .ovf_idx = ovf_idx_ref.t,
                    .ovf_val = ovf_val_ref.t,
                    .ovf_cnt = ovf_cnt_ref.t,
                });
                try TestPromptShim.unpack(ctx.dev, &ctx.pipelines, &enc, .{
                    .format = fmt,
                    .w_pack = w_dn_p.t,
                    .m_scales = ms_dn8.t,
                    .q_out = w_dn_unp.t,
                    .total_rows = @intCast(E_FULL * S2_N),
                    .k_dim = INTER,
                    .grid_blocks = 40,
                });
                enc.memoryBarrierBuffers();
                _ = try coop.encodeMoeCoopStage2Det5B256(ctx.dev, &ctx.pipelines, &enc, .{
                    .variant = .bm64,
                    .act_q = act_q.t,
                    .w_dn = w_dn_unp.t,
                    .act_s = act_s.t,
                    .ws_dn = ws_dn.t,
                    .tiles = tiles.t,
                    .tcount = tcount.t,
                    .order = order.t,
                    .scores = scores.t,
                    .y = y_v2.t,
                    .ovf_idx = ovf_idx_v2.t,
                    .ovf_val = ovf_val_v2.t,
                    .ovf_cnt = ovf_cnt_v2.t,
                });
                enc.end();
                _ = try cb.commitAndWait();
            }
            try harness.verifyAllOutputsExact(&.{
                .{ .name = "unpack_s2_m16383_w", .v1 = w_dn_ref.gt, .v2 = w_dn_unp.gt },
                .{ .name = "unpack_s2_m16383_y", .v1 = y_ref.gt, .v2 = y_v2.gt },
                .{ .name = "unpack_s2_m16383_ovf_cnt", .v1 = ovf_cnt_ref.gt, .v2 = ovf_cnt_v2.gt },
            }, @tagName(fmt));
        }
    }
}

// ── Test 10: Prompt Regime Borders & Unserved-Width Refusals (S4) ───────────

fn fakeContractFacts(shape: []const usize, dtype: qs.op_contract.DType, buf_id: usize) qs.op_contract.ArgFacts {
    var sh: [qs.op_contract.MAX_DIMS]i32 = @splat(0);
    var st: [qs.op_contract.MAX_DIMS]i64 = @splat(0);
    var stride: i64 = 1;
    var i: usize = shape.len;
    while (i > 0) {
        i -= 1;
        sh[i] = @intCast(shape[i]);
        st[i] = stride;
        stride *= @as(i64, @intCast(shape[i]));
    }
    return .{
        .dtype = dtype,
        .ndim = @intCast(shape.len),
        .shape = sh,
        .strides = st,
        .buffer_id = buf_id,
        .byte_offset = 0,
    };
}

test "hint4v2 prompt parity: regime borders 511/512, 2048/2049, 5120/5121, 7168/7169 + HINT4/5/6 served picker + unserved refusal + contract pins" {
    const oc = qs.op_contract;
    const fmt = hyb.HintPromptFormat.hint4v2_s16d16;

    // 0. Single-owner prompt picker (`selectHintPromptPath`) across all served HINT2/3/4/5/6v2 borders
    //    (HINT2/3/5/6 use HINT4v2's borders as starting values, borders not measured yet) and out-of-domain bounds,
    //    PLUS fail-closed `error.UnservedPromptWidth` when `served_expert_prompt = false`.
    for (ALL_V2_PROMPT_FMTS) |f_v2| {
        for ([_]hyb.HintPromptStage{ .stage1, .stage2 }) |st| {
            try std.testing.expectError(error.InvalidShape, hyb.selectHintPromptPath(f_v2, st, 16));
            try std.testing.expectEqual(hyb.HintPromptPath.hybrid, try hyb.selectHintPromptPath(f_v2, st, 17));
            try std.testing.expectEqual(hyb.HintPromptPath.hybrid, try hyb.selectHintPromptPath(f_v2, st, 511));
            try std.testing.expectEqual(hyb.HintPromptPath.unpack_direct, try hyb.selectHintPromptPath(f_v2, st, 16383));
            try std.testing.expectEqual(hyb.HintPromptPath.unpack_direct, try hyb.selectHintPromptPath(f_v2, st, 63488));
            try std.testing.expectError(error.InvalidShape, hyb.selectHintPromptPath(f_v2, st, 63489));
            try std.testing.expectError(error.InvalidShape, hyb.selectHintPromptPath(f_v2, st, 65536));
        }
        try std.testing.expectEqual(hyb.HintPromptPath.coop_s1_ko32_f2, try hyb.selectHintPromptPath(f_v2, .stage1, 512));
        try std.testing.expectEqual(hyb.HintPromptPath.coop_s1_ko32_f2, try hyb.selectHintPromptPath(f_v2, .stage1, 2048));
        try std.testing.expectEqual(hyb.HintPromptPath.coop_s1_ko64_f1, try hyb.selectHintPromptPath(f_v2, .stage1, 2049));
        try std.testing.expectEqual(hyb.HintPromptPath.coop_s1_ko64_f1, try hyb.selectHintPromptPath(f_v2, .stage1, 5120));
        try std.testing.expectEqual(hyb.HintPromptPath.unpack_direct, try hyb.selectHintPromptPath(f_v2, .stage1, 5121));
        try std.testing.expectEqual(hyb.HintPromptPath.coop_s2_bm32, try hyb.selectHintPromptPath(f_v2, .stage2, 512));
        try std.testing.expectEqual(hyb.HintPromptPath.coop_s2_bm32, try hyb.selectHintPromptPath(f_v2, .stage2, 1004));
        try std.testing.expectEqual(hyb.HintPromptPath.coop_s2_bm64, try hyb.selectHintPromptPath(f_v2, .stage2, 1005));
        try std.testing.expectEqual(hyb.HintPromptPath.coop_s2_bm64, try hyb.selectHintPromptPath(f_v2, .stage2, 7168));
        try std.testing.expectEqual(hyb.HintPromptPath.unpack_direct, try hyb.selectHintPromptPath(f_v2, .stage2, 7169));
    }
    for (ALL_V2_PROMPT_FMTS) |f_v2| {
        var unserved = f_v2.facts();
        unserved.served_expert_prompt = false;
        for ([_]hyb.HintPromptStage{ .stage1, .stage2 }) |st| {
            for ([_]u32{ 17, 511, 512, 2048, 5121, 7168, 16383, 63488 }) |m| {
                try std.testing.expectError(error.UnservedPromptWidth, hyb.selectHintPromptPathForFacts(unserved, st, m));
            }
        }
    }

    // 1. Border 511 / 512: Hybrid Cold/Hot S1 & S2 accept 511 and fail-closed on 512.
    for ([_]usize{ 511, 512 }) |m| {
        const tp: usize = m * TOPK;
        const max_u: usize = @min(tp, E_FULL);
        const max_ht: usize = route.hybridMaxHotTiles(@intCast(tp));

        const cs1_f = oc.Facts(hyb.Hint4lColdS1Arg).init(.{
            .x_rot = fakeContractFacts(&.{ m, K_DIM }, .bfloat16, 1),
            .w = fakeContractFacts(&.{ E_FULL, S1_N, K_DIM / 2 }, .uint8, 2),
            .ms = fakeContractFacts(&.{ E_FULL, S1_N, K_DIM / 16 }, .uint8, 3),
            .ws = fakeContractFacts(&.{ E_FULL, S1_N, S1_NB }, .float32, 4),
            .active_exp = fakeContractFacts(&.{max_u}, .uint32, 5),
            .exp_off = fakeContractFacts(&.{max_u + 1}, .uint32, 6),
            .num_active = fakeContractFacts(&.{1}, .uint32, 7),
            .sorted_pair = fakeContractFacts(&.{tp}, .uint32, 8),
            .hot_meta = fakeContractFacts(&.{2}, .uint32, 9),
            .y = fakeContractFacts(&.{ tp, S1_N }, .bfloat16, 10),
        });
        const hs1_f = oc.Facts(hyb.Hint4lHotS1Arg).init(.{
            .x_rot = fakeContractFacts(&.{ m, K_DIM }, .bfloat16, 1),
            .w = fakeContractFacts(&.{ E_FULL, S1_N, K_DIM / 2 }, .uint8, 2),
            .ms = fakeContractFacts(&.{ E_FULL, S1_N, K_DIM / 16 }, .uint8, 3),
            .ws = fakeContractFacts(&.{ E_FULL, S1_N, S1_NB }, .float32, 4),
            .hot_tiles = fakeContractFacts(&.{ max_ht, 4 }, .uint32, 5),
            .hot_meta = fakeContractFacts(&.{2}, .uint32, 6),
            .sorted_pair = fakeContractFacts(&.{tp}, .uint32, 7),
            .y = fakeContractFacts(&.{ tp, S1_N }, .bfloat16, 8),
        });
        const cs2_f = oc.Facts(hyb.Hint4lColdS2Arg).init(.{
            .x_rot = fakeContractFacts(&.{ tp, INTER }, .bfloat16, 1),
            .w = fakeContractFacts(&.{ E_FULL, S2_N, INTER / 2 }, .uint8, 2),
            .ms = fakeContractFacts(&.{ E_FULL, S2_N, INTER / 16 }, .uint8, 3),
            .ws = fakeContractFacts(&.{ E_FULL, S2_N, S2_NB }, .float32, 4),
            .active_exp = fakeContractFacts(&.{max_u}, .uint32, 5),
            .exp_off = fakeContractFacts(&.{max_u + 1}, .uint32, 6),
            .num_active = fakeContractFacts(&.{1}, .uint32, 7),
            .sorted_pair = fakeContractFacts(&.{tp}, .uint32, 8),
            .scores = fakeContractFacts(&.{tp}, .bfloat16, 9),
            .hot_meta = fakeContractFacts(&.{2}, .uint32, 10),
            .y = fakeContractFacts(&.{ tp, S2_N }, .bfloat16, 11),
        });
        const hs2_f = oc.Facts(hyb.Hint4lHotS2Arg).init(.{
            .act_rot = fakeContractFacts(&.{ tp, INTER }, .bfloat16, 1),
            .w = fakeContractFacts(&.{ E_FULL, S2_N, INTER / 2 }, .uint8, 2),
            .ms = fakeContractFacts(&.{ E_FULL, S2_N, INTER / 16 }, .uint8, 3),
            .ws = fakeContractFacts(&.{ E_FULL, S2_N, S2_NB }, .float32, 4),
            .hot_tiles = fakeContractFacts(&.{ max_ht, 4 }, .uint32, 5),
            .hot_meta = fakeContractFacts(&.{2}, .uint32, 6),
            .sorted_pair = fakeContractFacts(&.{tp}, .uint32, 7),
            .scores = fakeContractFacts(&.{tp}, .bfloat16, 8),
            .y = fakeContractFacts(&.{ tp, S2_N }, .bfloat16, 9),
        });
        if (m == 511) {
            _ = try oc.validate(&hyb.HINT4L_COLD_S1_CONTRACT, .metal, &cs1_f, fmt);
            _ = try oc.validate(&hyb.HINT4L_HOT_S1_CONTRACT, .metal, &hs1_f, fmt);
            _ = try oc.validate(&hyb.HINT4L_COLD_S2_CONTRACT, .metal, &cs2_f, fmt);
            _ = try oc.validate(&hyb.HINT4L_HOT_S2_CONTRACT, .metal, &hs2_f, fmt);
        } else {
            try std.testing.expectError(error.InvalidShape, oc.validate(&hyb.HINT4L_COLD_S1_CONTRACT, .metal, &cs1_f, fmt));
            try std.testing.expectError(error.InvalidShape, oc.validate(&hyb.HINT4L_HOT_S1_CONTRACT, .metal, &hs1_f, fmt));
            try std.testing.expectError(error.InvalidShape, oc.validate(&hyb.HINT4L_COLD_S2_CONTRACT, .metal, &cs2_f, fmt));
            try std.testing.expectError(error.InvalidShape, oc.validate(&hyb.HINT4L_HOT_S2_CONTRACT, .metal, &hs2_f, fmt));
        }
    }

    // 2. Borders 511/512, 2048/2049, 5120/5121 for Coop Stage 1 (ko32_f2 / ko64_f1) & DirectB256 S1.
    try std.testing.expectEqual(coop.Stage1Hint4lVariant.ko32_f2, coop.selectStage1Hint4lVariant(512));
    try std.testing.expectEqual(coop.Stage1Hint4lVariant.ko32_f2, coop.selectStage1Hint4lVariant(2048));
    try std.testing.expectEqual(coop.Stage1Hint4lVariant.ko64_f1, coop.selectStage1Hint4lVariant(2049));
    try std.testing.expectEqual(coop.Stage1Hint4lVariant.ko64_f1, coop.selectStage1Hint4lVariant(5120));

    for ([_]struct { m: usize, ok_coop: bool }{
        .{ .m = 511, .ok_coop = false },
        .{ .m = 512, .ok_coop = true },
        .{ .m = 2048, .ok_coop = true },
        .{ .m = 2049, .ok_coop = true },
        .{ .m = 5120, .ok_coop = true },
        .{ .m = 5121, .ok_coop = false },
    }) |tc| {
        const tp: usize = tc.m * TOPK;
        const mt: usize = (tp + 63) / 64 + E_FULL;
        const s1_h4_f = oc.Facts(coop.CoopStage1Hint4lArg).init(.{
            .xq = fakeContractFacts(&.{ tc.m, K_DIM }, .int8, 1),
            .w_gu_pack = fakeContractFacts(&.{ E_FULL, S1_N, K_DIM / 2 }, .uint8, 2),
            .ms_gu = fakeContractFacts(&.{ E_FULL, S1_N, K_DIM / 16 }, .uint8, 3),
            .xs = fakeContractFacts(&.{ S1_NB, tc.m }, .float32, 4),
            .ws_gu = fakeContractFacts(&.{ E_FULL, S1_N, S1_NB }, .float32, 5),
            .tiles = fakeContractFacts(&.{ mt, 4 }, .uint32, 6),
            .tcount = fakeContractFacts(&.{1}, .uint32, 7),
            .rmap = fakeContractFacts(&.{tp}, .uint32, 8),
            .act_sw = fakeContractFacts(&.{ tp, INTER }, .bfloat16, 9),
        });
        if (coop.selectStage1Hint4lVariant(@intCast(tc.m)) == .ko32_f2) {
            if (tc.ok_coop) {
                _ = try oc.validate(&coop.COOP_STAGE1_HINT4L_KO32_CONTRACT, .metal, &s1_h4_f, fmt);
            } else {
                try std.testing.expectError(error.InvalidShape, oc.validate(&coop.COOP_STAGE1_HINT4L_KO32_CONTRACT, .metal, &s1_h4_f, fmt));
            }
        } else {
            if (tc.ok_coop) {
                _ = try oc.validate(&coop.COOP_STAGE1_HINT4L_KO64_CONTRACT, .metal, &s1_h4_f, fmt);
            } else {
                try std.testing.expectError(error.InvalidShape, oc.validate(&coop.COOP_STAGE1_HINT4L_KO64_CONTRACT, .metal, &s1_h4_f, fmt));
            }
        }
        if (tc.m == 5121) {
            // Unpack + DirectB256 S1 accepts M = 5121 right above the Coop S1 border.
            const s1_dir_f = oc.Facts(coop.CoopStage1Arg).init(.{
                .xq = fakeContractFacts(&.{ tc.m, K_DIM }, .int8, 1),
                .w_gu = fakeContractFacts(&.{ E_FULL, S1_N, K_DIM }, .int8, 2),
                .xs = fakeContractFacts(&.{ S1_NB, tc.m }, .float32, 3),
                .ws_gu = fakeContractFacts(&.{ E_FULL, S1_N, S1_NB }, .float32, 4),
                .tiles = fakeContractFacts(&.{ mt, 4 }, .uint32, 5),
                .tcount = fakeContractFacts(&.{1}, .uint32, 6),
                .rmap = fakeContractFacts(&.{tp}, .uint32, 7),
                .act_sw = fakeContractFacts(&.{ tp, INTER }, .bfloat16, 8),
            });
            _ = try oc.validate(&coop.COOP_STAGE1_CONTRACT, .metal, &s1_dir_f, {});
        }
    }

    // 3. Borders 511/512 and 7168/7169 for Coop Stage 2 (bm32/bm64) & DirectB256 S2.
    for ([_]struct { m: usize, variant: coop.Stage2BmVariant, ok_coop: bool }{
        .{ .m = 511, .variant = .bm32, .ok_coop = false },
        .{ .m = 512, .variant = .bm32, .ok_coop = true },
        .{ .m = 7168, .variant = .bm64, .ok_coop = true },
        .{ .m = 7169, .variant = .bm64, .ok_coop = false },
    }) |tc| {
        const tp: usize = tc.m * TOPK;
        const mt: usize = (tp + 63) / 64 + E_FULL;
        const s2_h4_f = oc.Facts(coop.CoopStage2Det5Hint4lArg).init(.{
            .act_q = fakeContractFacts(&.{ tp, INTER }, .int8, 1),
            .w_dn_pack = fakeContractFacts(&.{ E_FULL, S2_N, INTER / 2 }, .uint8, 2),
            .ms_dn = fakeContractFacts(&.{ E_FULL, S2_N, INTER / 16 }, .uint8, 3),
            .act_s = fakeContractFacts(&.{ S2_NB, tp }, .float32, 4),
            .ws_dn = fakeContractFacts(&.{ E_FULL, S2_N, S2_NB }, .float32, 5),
            .tiles = fakeContractFacts(&.{ mt, 4 }, .uint32, 6),
            .tcount = fakeContractFacts(&.{1}, .uint32, 7),
            .order = fakeContractFacts(&.{tp}, .uint32, 8),
            .scores = fakeContractFacts(&.{tp}, .bfloat16, 9),
            .y = fakeContractFacts(&.{ tc.m, S2_N }, .int32, 10),
            .ovf_idx = fakeContractFacts(&.{S2_MAX_OVF}, .uint32, 11),
            .ovf_val = fakeContractFacts(&.{S2_MAX_OVF}, .int32, 12),
            .ovf_cnt = fakeContractFacts(&.{1}, .uint32, 13),
        });
        const meta: coop.Stage2Hint4Meta = .{ .variant = tc.variant, .format = fmt };
        if (tc.ok_coop) {
            _ = try oc.validate(&coop.COOP_STAGE2_DET5_HINT4L_CONTRACT, .metal, &s2_h4_f, meta);
        } else {
            try std.testing.expectError(error.InvalidShape, oc.validate(&coop.COOP_STAGE2_DET5_HINT4L_CONTRACT, .metal, &s2_h4_f, meta));
        }
        if (tc.m == 7169) {
            // Unpack + DirectB256 S2 accepts M = 7169 right above the Coop S2 border.
            const s2_dir_f = oc.Facts(coop.CoopStage2Det5Arg).init(.{
                .act_q = fakeContractFacts(&.{ tp, INTER }, .int8, 1),
                .w_dn = fakeContractFacts(&.{ E_FULL, S2_N, INTER }, .int8, 2),
                .act_s = fakeContractFacts(&.{ S2_NB, tp }, .float32, 3),
                .ws_dn = fakeContractFacts(&.{ E_FULL, S2_N, S2_NB }, .float32, 4),
                .tiles = fakeContractFacts(&.{ mt, 4 }, .uint32, 5),
                .tcount = fakeContractFacts(&.{1}, .uint32, 6),
                .order = fakeContractFacts(&.{tp}, .uint32, 7),
                .scores = fakeContractFacts(&.{tp}, .bfloat16, 8),
                .y = fakeContractFacts(&.{ tc.m, S2_N }, .int32, 9),
                .ovf_idx = fakeContractFacts(&.{S2_MAX_OVF}, .uint32, 10),
                .ovf_val = fakeContractFacts(&.{S2_MAX_OVF}, .int32, 11),
                .ovf_cnt = fakeContractFacts(&.{1}, .uint32, 12),
            });
            _ = try oc.validate(&coop.COOP_STAGE2_DET5_CONTRACT, .metal, &s2_dir_f, .bm64);
        }
    }

    // 4. Direct B256 tile-cap top border (63488 accepted, 63489 refused via b256MaxTiles > 8192).
    for ([_]struct { m: usize, ok: bool }{
        .{ .m = 63488, .ok = true },
        .{ .m = 63489, .ok = false },
    }) |tc| {
        const tp: usize = tc.m * TOPK;
        const mt: usize = nax_int8.prefill_route_sort.b256MaxTiles(@intCast(tp));
        const s1_dir_f = oc.Facts(coop.CoopStage1Arg).init(.{
            .xq = fakeContractFacts(&.{ tc.m, K_DIM }, .int8, 1),
            .w_gu = fakeContractFacts(&.{ E_FULL, S1_N, K_DIM }, .int8, 2),
            .xs = fakeContractFacts(&.{ S1_NB, tc.m }, .float32, 3),
            .ws_gu = fakeContractFacts(&.{ E_FULL, S1_N, S1_NB }, .float32, 4),
            .tiles = fakeContractFacts(&.{ mt, 4 }, .uint32, 5),
            .tcount = fakeContractFacts(&.{1}, .uint32, 6),
            .rmap = fakeContractFacts(&.{tp}, .uint32, 7),
            .act_sw = fakeContractFacts(&.{ tp, INTER }, .bfloat16, 8),
        });
        const s2_dir_f = oc.Facts(coop.CoopStage2Det5Arg).init(.{
            .act_q = fakeContractFacts(&.{ tp, INTER }, .int8, 1),
            .w_dn = fakeContractFacts(&.{ E_FULL, S2_N, INTER }, .int8, 2),
            .act_s = fakeContractFacts(&.{ S2_NB, tp }, .float32, 3),
            .ws_dn = fakeContractFacts(&.{ E_FULL, S2_N, S2_NB }, .float32, 4),
            .tiles = fakeContractFacts(&.{ mt, 4 }, .uint32, 5),
            .tcount = fakeContractFacts(&.{1}, .uint32, 6),
            .order = fakeContractFacts(&.{tp}, .uint32, 7),
            .scores = fakeContractFacts(&.{tp}, .bfloat16, 8),
            .y = fakeContractFacts(&.{ tc.m, S2_N }, .int32, 9),
            .ovf_idx = fakeContractFacts(&.{S2_MAX_OVF}, .uint32, 10),
            .ovf_val = fakeContractFacts(&.{S2_MAX_OVF}, .int32, 11),
            .ovf_cnt = fakeContractFacts(&.{1}, .uint32, 12),
        });
        if (tc.ok) {
            _ = try oc.validate(&coop.COOP_STAGE1_CONTRACT, .metal, &s1_dir_f, {});
            _ = try oc.validate(&coop.COOP_STAGE2_DET5_CONTRACT, .metal, &s2_dir_f, .bm64);
        } else {
            try std.testing.expectError(error.InvalidShape, oc.validate(&coop.COOP_STAGE1_CONTRACT, .metal, &s1_dir_f, {}));
            try std.testing.expectError(error.InvalidShape, oc.validate(&coop.COOP_STAGE2_DET5_CONTRACT, .metal, &s2_dir_f, .bm64));
        }
    }
}
