// SPDX-License-Identifier: Apache-2.0
//! Epic `quicksilver-ai/qwen4#208` Slice 4: GPU 0-ULP Parity & Row-Invariance Gate
//! (`M = 1` Decode AND `M = 2..16` Single-Owner `encodeMoeUnifiedVerify` == Sequential `M = 1`)
//! for ALL THREE packs:
//!   1. HINT8  (`MoeHint8Decoder` + `MoeHint8SharedDecoder` + `Fwht256RotEpilogue`)
//!      — proves 0-ULP `M = 2..16` == `M = 1`, AND 0-ULP shared expert S1/S2 directly
//!        against `turbonax_nax_int8.encodeGemv` even under canceling sums (B1)!
//!   2. HINT4L (`MoeHint4lDecoder` + `MoeHint4lSharedI8Decoder` + `Fwht256RotEpilogue`)
//!      — proves 0-ULP vs served `encodeHint4lMoeDecodeS1SharedFast` + `encodeSwigluRot` +
//!        `encodeHint4lMoeDecodeS2WsumInlineShared` at `M = 1`, AND 0-ULP `M = 2..16` == `M = 1`!
//!   3. oQ4e   (`MoeAffineQ4G64Decoder` + `MoeAffineQ8G128SharedDecoder` + `Bf16IdentityEpilogue`)
//!      — proves 0-ULP vs served `nax_bf16.moe_decode` (`encodeGateUp` + `encodeDownCombine`)
//!        at `M = 1`, AND 0-ULP `M = 2..16` == `M = 1`!
//!   4. Edge-case & safety gates (N5, N8):
//!      - `ns != inter` (`inter = 512, ns = 256`) across all 3 packs
//!      - Out-of-range expert IDs (`id >= E`, including `+Inf` / `NaN` scores and duplicate IDs)
//!      - Leading + trailing guard canaries around `sw_ver`, `act_ver`, `out_ver`
//!      - Form-1 oQ4e dense BF16 gate (`g_w_bf16`) 0-ULP parity and fail-closed mutual-exclusion checks
//!      - Fail-closed refusal of `M = 0, 1, 17` on `encodeMoeUnifiedVerify` before any launch.

const std = @import("std");
const qs = @import("quicksilver");
const nax_int8 = @import("turbonax_nax_int8");
const nax_bf16 = @import("turbonax_nax_bf16");
const n4 = @import("n4_sha256_fixture.zig");

const moe_u = nax_int8.moe_unified;
const moe_u_g = nax_int8.moe_unified_graphs;
const bf16_md = nax_bf16.moe_decode;

const K_DIM: usize = 2048;
const INTER: usize = 512;
const NS_DIM: usize = 512;
const H_DIM: usize = 2048;
const TOPK: usize = 8;
const E_TEST: usize = 32;
const MAX_SLICE_M: usize = 8;
const MAX_VERIFY_M: usize = 16;
const NB_K: usize = K_DIM / 256;
const NB_I: usize = INTER / 256;

const GUARD_U16: usize = 64; // 128 bytes (16B aligned)
const GUARD_F32: usize = 64; // 256 bytes (16B aligned)
const CANARY_U16: u16 = 0xDEAD;
const CANARY_F32_BITS: u32 = 0x7E5A_A5E7;

fn isNaxMetal(ctx: *qs.Context) bool {
    return ctx.dev.vt.kind == .metal and ctx.dev.info.supportsNax();
}

fn splitmix64(state: *u64) u64 {
    state.* +%= 0x9e3779b97f4a7c15;
    var z = state.*;
    z = (z ^ (z >> 30)) *% 0xbf58476d1ce4e5b9;
    z = (z ^ (z >> 27)) *% 0x94d049bb133111eb;
    return z ^ (z >> 31);
}

fn fillBf16(dst: []u16, seed: u64, scale: f32) void {
    var st = seed;
    for (dst) |*v| {
        const r = splitmix64(&st);
        const s: i32 = @as(i32, @intCast(r & 0xFFFF)) - 32768;
        v.* = qs.f32ToBf16((@as(f32, @floatFromInt(s)) / 32768.0) * scale);
    }
}

fn fillI8(dst: []i8, seed: u64) void {
    var st = seed;
    for (dst) |*v| {
        const r = splitmix64(&st);
        const b: i8 = @bitCast(@as(u8, @truncate(r)));
        v.* = if (b == -128) -127 else b;
    }
}

fn fillU8(dst: []u8, seed: u64) void {
    var st = seed;
    for (dst) |*v| v.* = @truncate(splitmix64(&st));
}

fn fillU32(dst: []u32, seed: u64) void {
    var st = seed;
    for (dst) |*v| v.* = @truncate(splitmix64(&st));
}

fn fillU64(dst: []u64, seed: u64) void {
    var st = seed;
    for (dst) |*v| v.* = splitmix64(&st);
}

fn fillF32(dst: []f32, seed: u64, scale: f32) void {
    var st = seed;
    for (dst) |*v| {
        const r = splitmix64(&st);
        const s: i32 = @as(i32, @intCast(r & 0xFFFF)) - 32768;
        v.* = (@as(f32, @floatFromInt(s)) / 32768.0) * scale;
    }
}

/// Generates deliberate colliding top-8 expert routing across `m_max` verify tokens:
///   - Heavy collisions across tokens (shared expert reuse across Form-2/Form-1 verify rows)
///   - Includes boundary expert `E_TEST - 1` and distinct experts for single-pair fast paths.
fn fillCollidingRoutes(inds: []u32, scores: []u16, gate: []u16, m_max: usize, seed: u64) void {
    var st = seed;
    const hot = [_]u32{ 0, 3, 7, 15, @intCast(E_TEST - 1) };
    for (0..m_max) |m| {
        for (0..TOPK) |s| {
            const idx = m * TOPK + s;
            inds[idx] = if (s < 4)
                hot[(m + s) % hot.len]
            else if (s == 4)
                3 // collides across ALL tokens
            else
                @intCast((m * 3 + s * 5 + 1) % E_TEST);
            const r = splitmix64(&st);
            const w: f32 = 0.05 + (@as(f32, @floatFromInt(r & 0x3FF)) / 1024.0) * 0.25;
            scores[idx] = qs.f32ToBf16(w);
        }
        const rg = splitmix64(&st);
        const gl: f32 = (@as(f32, @floatFromInt(@as(i32, @intCast(rg & 0xFFFF)) - 32768)) / 32768.0) * 2.0;
        gate[m] = qs.f32ToBf16(gl);
    }
}

/// Independent host CPU reference constants & helpers for HINT4L MoE `M = 1` (N26).
const HINT4_LUT_G16_CPU = [256]i8{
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

fn splitmixSignF64(k: usize) f64 {
    var z: u64 = @as(u64, @intCast(k)) +% 0x9E3779B97F4A7C15;
    z = (z ^ (z >> 30)) *% 0xBF58476D1CE4E5B9;
    z = (z ^ (z >> 27)) *% 0x94D049BB133111EB;
    z = z ^ (z >> 31);
    return if ((z & 1) != 0) -1.0 else 1.0;
}

fn cpuFwht256BlockF64(v: *[256]f64) void {
    var bit: usize = 1;
    while (bit < 256) : (bit <<= 1) {
        var i: usize = 0;
        while (i < 256) : (i += 1) {
            if ((i & bit) == 0) {
                const a = v[i];
                const b = v[i + bit];
                v[i] = a + b;
                v[i + bit] = a - b;
            }
        }
    }
    for (v) |*e| e.* *= 0.0625; // 1 / sqrt(256) = 1/16
}

// Embedded `#301` (`35d5dd3dabb5dcc3001371d6df5c957e33297681` / `101c56a3` HINT2) `unpack_lut_moe` golden level tables.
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
// Feeds raw `#301` bytes to the GPU without using the test packer. Regenerable verbatim at `101c56a3` / `main` via:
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

const ALL_HINTV2_PACKS = [_]moe_u.Pack{
    .hint2v2_g8m5,
    .hint4v2_s16d16,
    .hint5v2_s16d16,
    .hint6v2_s16d16,
    .hint3v2_s16d16,
};

fn isHint4(pack: moe_u.Pack) bool {
    return pack == .hint4l or isHint4M8(pack);
}

fn isHint4M8(pack: moe_u.Pack) bool {
    return std.mem.indexOfScalar(moe_u.Pack, &ALL_HINTV2_PACKS, pack) != null;
}

fn packBits(pack: moe_u.Pack) usize {
    return switch (pack) {
        .hint2v2_g8m5 => 2,
        .hint3v2_s16d16 => 3,
        .hint4l, .hint4v2_s16d16 => 4,
        .hint5v2_s16d16 => 5,
        .hint6v2_s16d16 => 6,
        .hint8, .oq4e => unreachable,
    };
}

/// Byte and shift of weight `j` (0..255) in a pair-interleaved 2-bit plane
/// (`tools/quantize/formats/block_lut.py:250-273`): the HINT3 low plane and the HINT6 high plane.
fn pairInterleaved2b(j: usize) struct { byte: usize, sh: u3 } {
    const l = j & 15;
    return .{ .byte = (j >> 4) * 4 + (((l >> 3) & 1) | (((l >> 2) & 1) << 1)), .sh = @intCast((l & 3) * 2) };
}

fn packNumCodes(pack: moe_u.Pack) usize {
    return @as(usize, 1) << @intCast(packBits(pack));
}

fn packNumSels(pack: moe_u.Pack) usize {
    return switch (pack) {
        .hint2v2_g8m5 => 32,
        .hint4l => 16,
        .hint3v2_s16d16, .hint4v2_s16d16, .hint5v2_s16d16, .hint6v2_s16d16 => 256,
        .hint8, .oq4e => unreachable,
    };
}

fn packBlockBytes(pack: moe_u.Pack) usize {
    return 32 * packBits(pack);
}

fn packWeightBytesPerRow(pack: moe_u.Pack, dim: usize) usize {
    return (dim * packBits(pack)) / 8;
}

fn packMsLastDim(pack: moe_u.Pack, dim: usize) usize {
    return switch (pack) {
        .hint2v2_g8m5 => (dim / 256) * 20,
        .hint4l => dim / 256,
        .hint3v2_s16d16, .hint4v2_s16d16, .hint5v2_s16d16, .hint6v2_s16d16 => dim / 16,
        .hint8, .oq4e => unreachable,
    };
}

fn writePackedMScale(pack: moe_u.Pack, ms_row: []u8, k: usize, sel: u8) void {
    switch (pack) {
        .hint2v2_g8m5 => {
            const blk = k / 256;
            const g8 = (k % 256) / 8; // 0..31
            const blk_off = blk * 20;
            const sub = g8 >> 1; // 0..15
            const lo_nib: u8 = sel & 0xF;
            if ((g8 & 1) == 0) {
                ms_row[blk_off + sub] = (ms_row[blk_off + sub] & 0xF0) | lo_nib;
            } else {
                ms_row[blk_off + sub] = (ms_row[blk_off + sub] & 0x0F) | (lo_nib << 4);
            }
            const hi_byte_idx = blk_off + 16 + (g8 >> 3);
            const bit_mask: u8 = @as(u8, 1) << @intCast(g8 & 7);
            if (((sel >> 4) & 1) != 0) {
                ms_row[hi_byte_idx] |= bit_mask;
            } else {
                ms_row[hi_byte_idx] &= ~bit_mask;
            }
        },
        .hint3v2_s16d16, .hint4v2_s16d16, .hint5v2_s16d16, .hint6v2_s16d16 => {
            ms_row[k / 16] = sel;
        },
        .hint4l, .hint8, .oq4e => unreachable,
    }
}

fn readPackedMScale(pack: moe_u.Pack, ms_row: []const u8, k: usize) usize {
    return switch (pack) {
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
        .hint4l, .hint8, .oq4e => unreachable,
    };
}

fn writePackedCode(pack: moe_u.Pack, w_row: []u8, k: usize, code: u8) void {
    const blk = k / 256;
    const j = k % 256;
    const blk_off = blk * packBlockBytes(pack);
    if (pack == .hint2v2_g8m5) {
        const sub = j >> 4;
        const l = j & 15;
        const byte_off = ((l >> 3) & 1) | (((l >> 2) & 1) << 1);
        const sh: u3 = @intCast((l & 3) * 2);
        const idx = blk_off + sub * 4 + byte_off;
        w_row[idx] = (w_row[idx] & ~(@as(u8, 3) << sh)) | ((code & 3) << sh);
        return;
    }
    if (pack == .hint3v2_s16d16) {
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
    switch (pack) {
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
        .hint2v2_g8m5, .hint3v2_s16d16, .hint8, .oq4e => unreachable,
    }
}

fn readPackedCode(pack: moe_u.Pack, w_row: []const u8, k: usize) u8 {
    const blk = k / 256;
    const j = k % 256;
    const blk_off = blk * packBlockBytes(pack);
    if (pack == .hint2v2_g8m5) {
        const sub = j >> 4;
        const l = j & 15;
        const byte_off = ((l >> 3) & 1) | (((l >> 2) & 1) << 1);
        const sh: u3 = @intCast((l & 3) * 2);
        return (w_row[blk_off + sub * 4 + byte_off] >> sh) & 3;
    }
    if (pack == .hint3v2_s16d16) {
        const lo = pairInterleaved2b(j);
        const sign = (w_row[blk_off + 64 + (j >> 3)] >> @intCast(j & 7)) & 1;
        return ((w_row[blk_off + lo.byte] >> lo.sh) & 3) | (sign << 2);
    }
    const lo_byte = w_row[blk_off + (j >> 1)];
    const lo_nib: u8 = if ((j & 1) == 0) (lo_byte & 0xF) else (lo_byte >> 4);
    return switch (pack) {
        .hint4l, .hint4v2_s16d16 => lo_nib,
        .hint5v2_s16d16 => lo_nib | (((w_row[blk_off + 128 + (j >> 3)] >> @intCast(j & 7)) & 1) << 4),
        .hint6v2_s16d16 => blk6: {
            const hi = pairInterleaved2b(j);
            const hi2 = (w_row[blk_off + 128 + hi.byte] >> hi.sh) & 3;
            break :blk6 lo_nib | (hi2 << 4);
        },
        .hint2v2_g8m5, .hint3v2_s16d16, .hint8, .oq4e => unreachable,
    };
}

fn cpuHint4Level(pack: moe_u.Pack, sel: usize, code: usize) f64 {
    return switch (pack) {
        .hint4l => @floatFromInt(HINT4_LUT_G16_CPU[(sel & 0xF) * 16 + (code & 0xF)]),
        .hint2v2_g8m5 => @floatFromInt(DECODER_301_HINT2_I8[(sel & 0x1F) * 4 + (code & 0x3)]),
        .hint4v2_s16d16 => @floatFromInt(DECODER_301_HINT4_I8[(sel & 0xFF) * 16 + (code & 0xF)]),
        .hint5v2_s16d16 => @floatFromInt(DECODER_301_HINT5_I8[(sel & 0xFF) * 32 + (code & 0x1F)]),
        .hint6v2_s16d16 => @floatFromInt(DECODER_301_HINT6_I8[(sel & 0xFF) * 64 + (code & 0x3F)]),
        .hint3v2_s16d16 => @floatFromInt(DECODER_301_HINT3_I8[(sel & 0xFF) * 8 + (code & 0x7)]),
        .hint8, .oq4e => unreachable,
    };
}

/// Selector and codes that negate both levels of a (`pos`, `neg`) pair. Widths with `+v` and `-v` on one
/// selector swap the codes. HINT3 has no such pair: it takes the mirrored shift `15 - k` and flips the sign bit.
fn flippedLevels(pack: moe_u.Pack, sel: u8, pos: u8, neg: u8) struct { sel: u8, pos: u8, neg: u8 } {
    if (pack != .hint3v2_s16d16) return .{ .sel = sel, .pos = neg, .neg = pos };
    return .{ .sel = ((15 - (sel >> 4)) << 4) | (sel & 0xF), .pos = pos ^ 4, .neg = neg ^ 4 };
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

test "moe unified parity: HINT2/3/4/5/6 f64 table() + f32 FMA == #301 decode_packed int8 levels + signed-zero counts" {
    try verifySha256Hex(DECODER_301_HINT2_BYTES, DECODER_301_HINT2_SHA256);
    try verifySha256Hex(PACKED_301_HINT2_BYTES, PACKED_301_HINT2_SHA256);
    try verifySha256Hex(DECODER_301_HINT3_BYTES, DECODER_301_HINT3_SHA256);
    try verifySha256Hex(DECODER_301_HINT4_BYTES, DECODER_301_HINT4_SHA256);
    try verifySha256Hex(DECODER_301_HINT5_BYTES, DECODER_301_HINT5_SHA256);
    try verifySha256Hex(DECODER_301_HINT6_BYTES, DECODER_301_HINT6_SHA256);

    const WidthSpec = struct {
        pack: moe_u.Pack,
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
        .{ .pack = .hint2v2_g8m5, .bits = 2, .step = 1792, .off = 1536, .n_scale = 4, .n_shift = 8, .b_off = 3, .dm_bp = 44, .k_scale = 0x1.77b426p+15, .k_shift = 0x1.623c24p+2, .expected_neg_zeros = 0 },
        .{ .pack = .hint3v2_s16d16, .bits = 3, .step = 672, .off = 320, .n_scale = 16, .n_shift = 16, .b_off = 10, .dm_bp = 26, .k_scale = 0x1.9225a0p+14, .k_shift = 0x1.be8cfap+0, .expected_neg_zeros = 9 },
        .{ .pack = .hint4v2_s16d16, .bits = 4, .step = 384, .off = 192, .n_scale = 16, .n_shift = 16, .b_off = 13, .dm_bp = 18, .k_scale = 0x1.0f06b0p+14, .k_shift = 0x1.4a1c1ep+0, .expected_neg_zeros = 16 },
        .{ .pack = .hint5v2_s16d16, .bits = 5, .step = 212, .off = 80, .n_scale = 16, .n_shift = 16, .b_off = 17, .dm_bp = 12, .k_scale = 0x1.7e9caap+13, .k_shift = 0x1.cfb9c8p-1, .expected_neg_zeros = 36 },
        .{ .pack = .hint6v2_s16d16, .bits = 6, .step = 104, .off = 40, .n_scale = 16, .n_shift = 16, .b_off = 18, .dm_bp = 8, .k_scale = 0x1.7f7e50p+13, .k_shift = 0x1.4099bap-1, .expected_neg_zeros = 75 },
    };
    for (specs) |sp| {
        const nc = packNumCodes(sp.pack);
        const hnc = nc / 2;
        const n_sel = sp.n_scale * sp.n_shift;
        const nd_m1_f: f32 = @floatFromInt(sp.n_shift - 1);
        var neg_zero_cnt: usize = 0;
        for (0..n_sel) |sel| for (0..nc) |code| {
            const f64_lvl = try cpuHalfBitsShiftTableF64(sp.bits, sp.step, sp.off, sp.n_scale, sp.n_shift, sp.b_off, sp.dm_bp, sel, code);
            const golden_f64 = cpuHint4Level(sp.pack, sel, code);
            try std.testing.expectEqual(@as(f64, @floatFromInt(f64_lvl)), golden_f64);

            const bits: u16 = @intCast(((code & (hnc - 1)) * sp.step + sp.off) | (if ((code & hnc) != 0) @as(usize, 0x8000) else 0));
            const h: f32 = @as(f16, @bitCast(bits));
            const s: f32 = @as(f32, @floatFromInt((sel % sp.n_scale) + sp.b_off)) * sp.k_scale;
            const d: f32 = @mulAdd(f32, @floatFromInt(sel / sp.n_scale), 2.0 * sp.k_shift, -nd_m1_f * sp.k_shift);
            const v: f32 = @mulAdd(f32, h, s, d);
            const raw: f32 = @round(v);
            if (@as(u32, @bitCast(raw)) == 0x8000_0000) neg_zero_cnt += 1;
            const canon: f32 = raw + 0.0;
            const want: f32 = @floatCast(golden_f64);
            try std.testing.expectEqual(@as(u32, @bitCast(want)), @as(u32, @bitCast(canon)));
            if (sp.expected_neg_zeros == 0) {
                try std.testing.expectEqual(@as(u32, @bitCast(want)), @as(u32, @bitCast(raw)));
            }
        };
        try std.testing.expectEqual(sp.expected_neg_zeros, neg_zero_cnt);
    }

    // Cross-check `#301` (`101c56a3`) real packed bytes (`E=1, N=2, K=512`, 4 blocks = 128 G8 groups,
    // odd 20B block & 40B row strides) against our host reader so test packers cannot drift from `#301`.
    const g_w = PACKED_301_HINT2_BYTES[0..256];
    const g_m = PACKED_301_HINT2_BYTES[256..336];
    const g_q: *const [1024]i8 = @ptrCast(PACKED_301_HINT2_BYTES[336..1360]);
    for (0..2) |n| {
        const w_row = g_w[n * 128 ..][0..128];
        const m_row = g_m[n * 40 ..][0..40];
        for (0..512) |k| {
            const sel = readPackedMScale(.hint2v2_g8m5, m_row, k);
            const code = readPackedCode(.hint2v2_g8m5, w_row, k);
            const got: i8 = DECODER_301_HINT2_I8[sel * 4 + code];
            try std.testing.expectEqual(g_q[n * 512 + k], got);
        }
    }
}

const Hint4MsSlice = union(enum) {
    u64_packed: []const u64,
    u8_bytes: []const u8,
};

fn cpuDotHint4lG16F64(
    pack: moe_u.Pack,
    x_bf16: []const u16,
    w_row: []const u8,
    ms_row: Hint4MsSlice,
    ws_row: []const f32,
    dim: usize,
) f64 {
    const nb = dim / 256;
    var total: f64 = 0.0;
    for (0..nb) |blk| {
        const scale: f64 = @floatCast(ws_row[blk]);
        var blk_sum: f64 = 0.0;
        if (pack == .hint2v2_g8m5) {
            const ms_b = ms_row.u8_bytes;
            for (0..32) |g8| {
                const k0 = blk * 256 + g8 * 8;
                const sel = readPackedMScale(.hint2v2_g8m5, ms_b, k0);
                for (0..8) |j| {
                    const k = k0 + j;
                    const code: usize = readPackedCode(pack, w_row, k);
                    const w_val = cpuHint4Level(pack, sel, code);
                    const x_val: f64 = @floatCast(qs.bf16ToF32(x_bf16[k]));
                    blk_sum += w_val * x_val;
                }
            }
        } else {
            for (0..16) |sub| {
                const sel: usize = switch (ms_row) {
                    .u64_packed => |s| @intCast((s[blk] >> @as(u6, @intCast(sub * 4))) & 0xF),
                    .u8_bytes => |s| s[blk * 16 + sub],
                };
                const k0 = blk * 256 + sub * 16;
                for (0..16) |j| {
                    const k = k0 + j;
                    const code: usize = readPackedCode(pack, w_row, k);
                    const w_val = cpuHint4Level(pack, sel, code);
                    const x_val: f64 = @floatCast(qs.bf16ToF32(x_bf16[k]));
                    blk_sum += w_val * x_val;
                }
            }
        }
        total += blk_sum * scale;
    }
    return total;
}

fn cpuDotI8B256F64(
    x_bf16: []const u16,
    w_row: []const i8,
    ws_all: []const f32,
    row_col: usize,
    n_tot: usize,
    dim: usize,
) f64 {
    const nb = dim / 256;
    var total: f64 = 0.0;
    for (0..nb) |blk| {
        const scale: f64 = @floatCast(ws_all[blk * n_tot + row_col]);
        var blk_sum: f64 = 0.0;
        const k0 = blk * 256;
        for (0..256) |j| {
            const w_val: f64 = @floatFromInt(w_row[k0 + j]);
            const x_val: f64 = @floatCast(qs.bf16ToF32(x_bf16[k0 + j]));
            blk_sum += w_val * x_val;
        }
        total += blk_sum * scale;
    }
    return total;
}

fn cpuSwigluHintF64(gate_f64: f64, up_f64: f64) f64 {
    const g: f64 = @floatCast(qs.bf16ToF32(qs.f32ToBf16(@floatCast(gate_f64))));
    const u: f64 = @floatCast(qs.bf16ToF32(qs.f32ToBf16(@floatCast(up_f64))));
    return (g / (1.0 + @exp(-g))) * u;
}

fn bf16OrderedU16(bits: u16) u16 {
    return if ((bits & 0x8000) != 0) ~bits else (bits ^ 0x8000);
}

fn bf16UlpDist(a: u16, b: u16) u16 {
    const oa = bf16OrderedU16(a);
    const ob = bf16OrderedU16(b);
    return if (oa >= ob) oa - ob else ob - oa;
}

fn bf16HalfUlpF64(v: f64) f64 {
    const a = @abs(v);
    if (a == 0.0) return 0.0;
    const f: f32 = @floatCast(a);
    const bits: u32 = @bitCast(f);
    const exp_u: i32 = @as(i32, @intCast((bits >> 23) & 0xFF)) - 127;
    return std.math.ldexp(@as(f64, 1.0), exp_u - 8);
}

fn cpuHint4lMoeS2RowRef(
    pack: moe_u.Pack,
    inter: usize,
    ns: usize,
    act_routed_bf16: []const u16,
    act_shared_bf16: []const u16,
    inds: []const u32,
    scores: []const u16,
    gate_bf16: u16,
    w_dn: []const u8,
    ms_dn: Hint4MsSlice,
    ws_dn: []const f32,
    w_sdn: []const i8,
    ws_sdn: []const f32,
    out_y_f64: []f64,
) void {
    const nb_i = inter / 256;
    const dn_row_stride_w = packWeightBytesPerRow(pack, inter);
    const gate_f64: f64 = @floatCast(qs.bf16ToF32(gate_bf16));
    const sg_w: f64 = 1.0 / (1.0 + @exp(-gate_f64));
    for (0..H_DIM) |col| {
        var acc: f64 = 0.0;
        for (0..TOPK) |t| {
            const exp_id = inds[t];
            if (exp_id >= E_TEST) continue;
            const sc: f64 = @floatCast(qs.bf16ToF32(scores[t]));
            const row = @as(usize, exp_id) * H_DIM + col;
            const ms_d_stride = packMsLastDim(pack, inter);
            const ms_d: Hint4MsSlice = switch (ms_dn) {
                .u64_packed => |sl| .{ .u64_packed = sl[row * nb_i ..][0..nb_i] },
                .u8_bytes => |sl| .{ .u8_bytes = sl[row * ms_d_stride ..][0..ms_d_stride] },
            };
            const d = cpuDotHint4lG16F64(
                pack,
                act_routed_bf16[t * inter ..][0..inter],
                w_dn[row * dn_row_stride_w ..][0..dn_row_stride_w],
                ms_d,
                ws_dn[row * nb_i ..][0..nb_i],
                inter,
            );
            acc += d * sc;
        }
        const sh_tot = cpuDotI8B256F64(act_shared_bf16[0..ns], w_sdn[col * ns ..][0..ns], ws_sdn, col, H_DIM, ns);
        const sh_bf: f64 = @floatCast(qs.bf16ToF32(qs.f32ToBf16(@floatCast(sh_tot))));
        out_y_f64[col] = acc + sh_bf * sg_w;
    }
}

/// Independent host f64 CPU reference for 1-row HINT4L / HINT4v2 MoE (S1 G16 + SiLU*mul + FWHT-256 +
/// S2 G16 weighted sum + inline INT8 shared expert) for arbitrary 256-multiple `inter, ns <= 1024`.
fn cpuHint4lMoe1RowRef(
    pack: moe_u.Pack,
    inter: usize,
    ns: usize,
    x_row: []const u16,
    inds: []const u32,
    scores: []const u16,
    gate_bf16: u16,
    w_gu: []const u8,
    ms_gu: Hint4MsSlice,
    ws_gu: []const f32,
    w_sgu: []const i8,
    ws_sgu: []const f32,
    w_dn: []const u8,
    ms_dn: Hint4MsSlice,
    ws_dn: []const f32,
    w_sdn: []const i8,
    ws_sdn: []const f32,
    out_routed_act_f64: []f64,
    out_shared_act_f64: []f64,
    out_y_f64: []f64,
) void {
    const MAX_CPU_INTER: usize = 1024;
    std.debug.assert(inter <= MAX_CPU_INTER and ns <= MAX_CPU_INTER);
    var act_routed_bf16: [TOPK * MAX_CPU_INTER]u16 = undefined;
    var act_shared_bf16: [MAX_CPU_INTER]u16 = undefined;
    var sw_row: [MAX_CPU_INTER]f64 = undefined;

    // 1. S1 Routed (G16) + SiLU*mul + SplitMix64 sign flip + FWHT-256.
    const gu_row_stride_w = packWeightBytesPerRow(pack, K_DIM);
    const gu_n_tot = 2 * inter;
    for (0..TOPK) |s| {
        const exp_id = inds[s];
        if (exp_id >= E_TEST) {
            @memset(out_routed_act_f64[s * inter ..][0..inter], 0.0);
            @memset(act_routed_bf16[s * inter ..][0..inter], 0);
            continue;
        }
        for (0..inter) |col| {
            const row_g = @as(usize, exp_id) * gu_n_tot + col;
            const row_u = row_g + inter;
            const ms_g_stride = packMsLastDim(pack, K_DIM);
            const ms_g: Hint4MsSlice = switch (ms_gu) {
                .u64_packed => |sl| .{ .u64_packed = sl[row_g * NB_K ..][0..NB_K] },
                .u8_bytes => |sl| .{ .u8_bytes = sl[row_g * ms_g_stride ..][0..ms_g_stride] },
            };
            const ms_u: Hint4MsSlice = switch (ms_gu) {
                .u64_packed => |sl| .{ .u64_packed = sl[row_u * NB_K ..][0..NB_K] },
                .u8_bytes => |sl| .{ .u8_bytes = sl[row_u * ms_g_stride ..][0..ms_g_stride] },
            };
            const g_val = cpuDotHint4lG16F64(
                pack,
                x_row,
                w_gu[row_g * gu_row_stride_w ..][0..gu_row_stride_w],
                ms_g,
                ws_gu[row_g * NB_K ..][0..NB_K],
                K_DIM,
            );
            const u_val = cpuDotHint4lG16F64(
                pack,
                x_row,
                w_gu[row_u * gu_row_stride_w ..][0..gu_row_stride_w],
                ms_u,
                ws_gu[row_u * NB_K ..][0..NB_K],
                K_DIM,
            );
            sw_row[col] = cpuSwigluHintF64(g_val, u_val);
        }
        for (0..inter / 256) |blk| {
            var v: [256]f64 = undefined;
            for (0..256) |j| {
                const k = blk * 256 + j;
                v[j] = sw_row[k] * splitmixSignF64(k);
            }
            cpuFwht256BlockF64(&v);
            for (0..256) |j| {
                const k = blk * 256 + j;
                out_routed_act_f64[s * inter + k] = v[j];
                act_routed_bf16[s * inter + k] = qs.f32ToBf16(@floatCast(v[j]));
            }
        }
    }

    // 2. S1 Shared (INT8 B256F) + SiLU*mul + SplitMix64 sign flip + FWHT-256.
    const sgu_n_tot = 2 * ns;
    var sw_sh: [MAX_CPU_INTER]f64 = undefined;
    for (0..ns) |col| {
        const g_val = cpuDotI8B256F64(x_row, w_sgu[col * K_DIM ..][0..K_DIM], ws_sgu, col, sgu_n_tot, K_DIM);
        const u_val = cpuDotI8B256F64(x_row, w_sgu[(ns + col) * K_DIM ..][0..K_DIM], ws_sgu, ns + col, sgu_n_tot, K_DIM);
        sw_sh[col] = cpuSwigluHintF64(g_val, u_val);
    }
    for (0..ns / 256) |blk| {
        var v: [256]f64 = undefined;
        for (0..256) |j| {
            const k = blk * 256 + j;
            v[j] = sw_sh[k] * splitmixSignF64(k);
        }
        cpuFwht256BlockF64(&v);
        for (0..256) |j| {
            const k = blk * 256 + j;
            out_shared_act_f64[k] = v[j];
            act_shared_bf16[k] = qs.f32ToBf16(@floatCast(v[j]));
        }
    }

    // 3. S2 Routed weighted sum (G16) + Shared (INT8 B256F) * sigmoid(gate).
    cpuHint4lMoeS2RowRef(
        pack,
        inter,
        ns,
        act_routed_bf16[0 .. TOPK * inter],
        act_shared_bf16[0..ns],
        inds,
        scores,
        gate_bf16,
        w_dn,
        ms_dn,
        ws_dn,
        w_sdn,
        ws_sdn,
        out_y_f64,
    );
}

fn verifyBf16AgainstF64Oracle(
    got: []const u16,
    ref_f64: []const f64,
    max_ulp: u16,
    rel_tol: f64,
    abs_floor: f64,
    label: []const u8,
) !void {
    try std.testing.expectEqual(got.len, ref_f64.len);
    for (got, ref_f64, 0..) |g_bits, r_val, i| {
        const g_f32 = qs.bf16ToF32(g_bits);
        if (!std.math.isFinite(g_f32)) {
            std.debug.print("  [CPU ORACLE NON-FINITE {s}] idx={d} got=0x{x:0>4} ref={d:.6}\n", .{ label, i, g_bits, r_val });
            return error.CpuOracleMismatch;
        }
        const r_bf16 = qs.f32ToBf16(@floatCast(r_val));
        const ulp = bf16UlpDist(g_bits, r_bf16);
        const err = @abs(@as(f64, g_f32) - r_val);
        const bound = bf16HalfUlpF64(r_val) + rel_tol * @abs(r_val) + abs_floor;
        if (err > bound or (ulp > max_ulp and @abs(r_val) > abs_floor * 16.0)) {
            std.debug.print(
                "  [CPU ORACLE MISMATCH {s}] idx={d} got=0x{x:0>4}({d:.6}) ref_bf16=0x{x:0>4}({d:.6}) ulp={d} err={e:.3} bound={e:.3}\n",
                .{ label, i, g_bits, g_f32, r_bf16, r_val, ulp, err, bound },
            );
            return error.CpuOracleMismatch;
        }
    }
}

fn countDiffsU16(a: []const u16, b: []const u16, label: []const u8) usize {
    var diffs: usize = 0;
    for (a, b, 0..) |va, vb, i| {
        if (va != vb) {
            if (diffs < 4) {
                std.debug.print("  [MISMATCH {s}] idx={d} ref=0x{x:0>4} got=0x{x:0>4}\n", .{ label, i, va, vb });
            }
            diffs += 1;
        }
    }
    return diffs;
}

/// Guarded Form-2 SwiGLU F32 scratch with leading AND trailing canaries around `sw_ver`
/// (sized for full native `M = 1..16` verify windows).
const GuardedVerifyScratch = struct {
    sw_backing: qs.Tensor,
    sw_ver: qs.Tensor,
    sw_len: usize,

    fn init(arena: *qs.Arena, inter: usize, ns: usize) !GuardedVerifyScratch {
        const sw_len = MAX_VERIFY_M * (TOPK * inter + ns);
        const sw_backing = try arena.allocTensor(&.{@intCast(GUARD_F32 + sw_len + GUARD_F32)}, .float32);

        return .{
            .sw_backing = sw_backing,
            .sw_ver = try sw_backing.sliceDim0(GUARD_F32, @intCast(sw_len)),
            .sw_len = sw_len,
        };
    }

    fn poison(self: GuardedVerifyScratch) void {
        const sw_u32: []u32 = @alignCast(std.mem.bytesAsSlice(u32, std.mem.sliceAsBytes(self.sw_backing.hostSlice(f32).?)));
        @memset(sw_u32, CANARY_F32_BITS);
    }

    fn assertHeadTail(self: GuardedVerifyScratch, used_elems: usize, label: []const u8) !void {
        const sw_u32: []const u32 = @alignCast(std.mem.bytesAsSlice(u32, std.mem.sliceAsBytes(self.sw_backing.hostSlice(f32).?)));
        try expectGuardUntouchedU32(sw_u32[0..GUARD_F32], CANARY_F32_BITS, label);
        try expectGuardUntouchedU32(sw_u32[GUARD_F32 + used_elems ..], CANARY_F32_BITS, label);
    }
};

/// Leading + trailing guarded 1D BF16 buffer (`act_scratch`, `gate_ver`, etc.) with 16B-aligned payload.
const Guarded1dBf16 = struct {
    backing: qs.Tensor,
    cap: usize,

    fn init(arena: *qs.Arena, cap: usize) !Guarded1dBf16 {
        return .{
            .backing = try arena.allocTensor(&.{@intCast(GUARD_U16 + cap + GUARD_U16)}, .bfloat16),
            .cap = cap,
        };
    }

    fn slice(self: Guarded1dBf16, len: usize) !qs.Tensor {
        return self.backing.sliceDim0(GUARD_U16, len);
    }

    fn payload(self: Guarded1dBf16) []u16 {
        return self.backing.hostSlice(u16).?[GUARD_U16..][0..self.cap];
    }

    fn poison(self: Guarded1dBf16, sentinel: u16) void {
        @memset(self.backing.hostSlice(u16).?, sentinel);
    }

    fn assertHeadTail(self: Guarded1dBf16, used_len: usize, sentinel: u16, label: []const u8) !void {
        const s = self.backing.hostSlice(u16).?;
        try expectGuardUntouchedU16(s[0..GUARD_U16], sentinel, label);
        try expectGuardUntouchedU16(s[GUARD_U16 + used_len ..], sentinel, label);
    }
};

/// Leading + trailing guarded 2D BF16 `[rows, H_DIM]` output buffer (1 full head guard row + trailing rows).
const GuardedOutBf16 = struct {
    backing: qs.Tensor,
    max_rows: usize,
    cols: usize,

    fn init(arena: *qs.Arena, max_rows: usize, cols: usize) !GuardedOutBf16 {
        return .{
            .backing = try arena.allocTensor(&.{ @intCast(1 + max_rows + 1), @intCast(cols) }, .bfloat16),
            .max_rows = max_rows,
            .cols = cols,
        };
    }

    fn slice(self: GuardedOutBf16, rows: usize) !qs.Tensor {
        return self.backing.sliceDim0(1, rows);
    }

    fn payload(self: GuardedOutBf16) []u16 {
        return self.backing.hostSlice(u16).?[self.cols..][0 .. self.max_rows * self.cols];
    }

    fn poison(self: GuardedOutBf16, sentinel: u16) void {
        @memset(self.backing.hostSlice(u16).?, sentinel);
    }

    fn assertHeadTail(self: GuardedOutBf16, used_rows: usize, sentinel: u16, label: []const u8) !void {
        const s = self.backing.hostSlice(u16).?;
        try expectGuardUntouchedU16(s[0..self.cols], sentinel, label);
        try expectGuardUntouchedU16(s[(1 + used_rows) * self.cols ..], sentinel, label);
    }
};

fn expectGuardUntouchedU16(slice: []const u16, sentinel: u16, label: []const u8) !void {
    for (slice, 0..) |v, i| {
        if (v != sentinel) {
            std.debug.print("  [GUARD CORRUPT u16 {s}] idx={d} got=0x{x:0>4} expected=0x{x:0>4}\n", .{ label, i, v, sentinel });
            return error.TestExpectedEqual;
        }
    }
}

fn expectGuardUntouchedU32(slice: []const u32, sentinel: u32, label: []const u8) !void {
    for (slice, 0..) |v, i| {
        if (v != sentinel) {
            std.debug.print("  [GUARD CORRUPT u32 {s}] idx={d} got=0x{x:0>8} expected=0x{x:0>8}\n", .{ label, i, v, sentinel });
            return error.TestExpectedEqual;
        }
    }
}

/// N13: Head + tail guarded scratch/output buffers for `M = 1` unified decode launches
/// (`sw_one`, `act_one`, `gate_one`, `out_one`).
const GuardedDecodeBufs = struct {
    sw_backing: qs.Tensor,
    sw_view: qs.Tensor,
    sw_len: usize,
    act: Guarded1dBf16,
    act_view: qs.Tensor,
    act_len: usize,
    gate: Guarded1dBf16,
    gate_view: qs.Tensor,
    out: GuardedOutBf16,
    out_view: qs.Tensor,

    fn init(arena: *qs.Arena, inter: usize, ns: usize, h_dim: usize) !GuardedDecodeBufs {
        const act_len = TOPK * inter + ns;
        const sw_backing = try arena.allocTensor(&.{@intCast(GUARD_F32 + act_len + GUARD_F32)}, .float32);
        const act = try Guarded1dBf16.init(arena, act_len);
        const gate = try Guarded1dBf16.init(arena, 1);
        const out = try GuardedOutBf16.init(arena, 1, h_dim);
        return .{
            .sw_backing = sw_backing,
            .sw_view = try sw_backing.sliceDim0(GUARD_F32, @intCast(act_len)),
            .sw_len = act_len,
            .act = act,
            .act_view = try act.slice(act_len),
            .act_len = act_len,
            .gate = gate,
            .gate_view = try gate.slice(1),
            .out = out,
            .out_view = try out.slice(1),
        };
    }

    fn poison(self: GuardedDecodeBufs, sentinel: u16) void {
        const sw_u32: []u32 = @alignCast(std.mem.bytesAsSlice(u32, std.mem.sliceAsBytes(self.sw_backing.hostSlice(f32).?)));
        @memset(sw_u32, CANARY_F32_BITS);
        self.act.poison(sentinel);
        self.gate.poison(sentinel);
        self.out.poison(sentinel);
    }

    fn assertUntouched(self: GuardedDecodeBufs, sentinel: u16, label: []const u8) !void {
        const sw_u32: []const u32 = @alignCast(std.mem.bytesAsSlice(u32, std.mem.sliceAsBytes(self.sw_backing.hostSlice(f32).?)));
        try expectGuardUntouchedU32(sw_u32[0..GUARD_F32], CANARY_F32_BITS, label);
        try expectGuardUntouchedU32(sw_u32[GUARD_F32 + self.sw_len ..], CANARY_F32_BITS, label);
        try self.act.assertHeadTail(self.act_len, sentinel, label);
        try self.gate.assertHeadTail(1, sentinel, label);
        try self.out.assertHeadTail(1, sentinel, label);
    }
};

/// N14: Compare every in-range routed S1 slot (`inds[tok*TOPK + s] < e_dim`) bit-for-bit,
/// skipping only out-of-range expert slots (`>= e_dim`). Supports BOTH Form-2 contiguous layout
/// (`row_stride == TOPK * inter`) and Form-1 oQ4e interleaved layout (`row_stride == TOPK * inter + ns + 1`).
fn expectInRangeRoutedActEqual(
    inds: []const u32,
    ref_act: []const u16,
    got_act: []const u16,
    m: usize,
    inter: usize,
    got_row_stride: usize,
    e_dim: u32,
    label: []const u8,
) !void {
    for (0..m) |tok| {
        for (0..TOPK) |s| {
            const pair = tok * TOPK + s;
            if (inds[pair] < e_dim) {
                const ref_off = pair * inter;
                const got_off = tok * got_row_stride + s * inter;
                try std.testing.expectEqual(@as(usize, 0), countDiffsU16(
                    ref_act[ref_off..][0..inter],
                    got_act[got_off..][0..inter],
                    label,
                ));
            }
        }
    }
}

/// N14: Verify ALL `m` rows' S1 routed & shared activations left in `act_ver` (native `M = 2..16`,
/// single-launch layout: Form-2 layout for HINT8/HINT4L, Form-1 `[m, TOPK*inter + ns + 1]` layout for oQ4e).
fn expectAllRowsActEqual(
    pack: moe_u.Pack,
    m: usize,
    ref_routed_act: []const u16,
    ref_shared_act: []const u16,
    ref_gate: ?[]const u16,
    act_payload: []const u16,
    inter: usize,
    ns: usize,
    routed_label: []const u8,
    shared_label: []const u8,
) !void {
    if (pack == .oq4e) {
        const row_stride = TOPK * inter + ns + 1;
        for (0..m) |r| {
            try std.testing.expectEqual(@as(usize, 0), countDiffsU16(
                ref_routed_act[r * TOPK * inter ..][0 .. TOPK * inter],
                act_payload[r * row_stride ..][0 .. TOPK * inter],
                routed_label,
            ));
            try std.testing.expectEqual(@as(usize, 0), countDiffsU16(
                ref_shared_act[r * ns ..][0..ns],
                act_payload[r * row_stride + TOPK * inter ..][0..ns],
                shared_label,
            ));
            if (ref_gate) |rg| {
                try std.testing.expectEqual(rg[r], act_payload[r * row_stride + TOPK * inter + ns]);
            }
        }
    } else {
        try std.testing.expectEqual(@as(usize, 0), countDiffsU16(
            ref_routed_act[0 .. m * TOPK * inter],
            act_payload[0 .. m * TOPK * inter],
            routed_label,
        ));
        try std.testing.expectEqual(@as(usize, 0), countDiffsU16(
            ref_shared_act[0 .. m * ns],
            act_payload[m * TOPK * inter ..][0 .. m * ns],
            shared_label,
        ));
    }
}

test "moe unified parity: HINT8 M=1 decode + M=2..16 verify Form-2 0-ULP + prewarm + fail-closed M" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    if (!isNaxMetal(&ctx)) return error.SkipZigTest;

    // N6: Prewarm every HINT8 Form-2 unified MoE pipeline (49 total: 1 MidFwht + 16 S1 + 16 S1-router + 16 S2) before execution.
    const warmed = try moe_u.prewarmMoeUnifiedPack(ctx.dev, &ctx.pipelines, .hint8, .{
        .k_dim = K_DIM,
        .h_dim = H_DIM,
        .inter = INTER,
        .ns = NS_DIM,
        .e_dim = E_TEST,
    });
    try std.testing.expectEqual(@as(u32, 49), warmed);

    var arena = try ctx.createArena(192 * 1024 * 1024);
    defer arena.deinit();

    const x_all = try arena.allocTensor(&.{ MAX_VERIFY_M, K_DIM }, .bfloat16);
    const inds_all = try arena.allocTensor(&.{MAX_VERIFY_M * TOPK}, .uint32);
    const scores_all = try arena.allocTensor(&.{MAX_VERIFY_M * TOPK}, .bfloat16);
    const gate_all = try arena.allocTensor(&.{MAX_VERIFY_M}, .bfloat16);

    const w_gu = try arena.allocTensor(&.{ E_TEST, 2 * INTER, K_DIM }, .int8);
    const ws_gu = try arena.allocTensor(&.{ E_TEST, NB_K, 2 * INTER }, .float32);
    const w_sgu = try arena.allocTensor(&.{ 2 * NS_DIM, K_DIM }, .int8);
    const ws_sgu = try arena.allocTensor(&.{ NB_K, 2 * NS_DIM }, .float32);

    const w_dn = try arena.allocTensor(&.{ E_TEST, H_DIM, INTER }, .int8);
    const ws_dn = try arena.allocTensor(&.{ E_TEST, NB_I, H_DIM }, .float32);
    const w_sdn = try arena.allocTensor(&.{ H_DIM, NS_DIM }, .int8);
    const ws_sdn = try arena.allocTensor(&.{ NB_I, H_DIM }, .float32);

    fillBf16(x_all.hostSlice(u16).?, 0xA101, 0.5);
    fillCollidingRoutes(inds_all.hostSlice(u32).?, scores_all.hostSlice(u16).?, gate_all.hostSlice(u16).?, MAX_VERIFY_M, 0xA102);
    fillI8(w_gu.hostSlice(i8).?, 0xA103);
    fillF32(ws_gu.hostSlice(f32).?, 0xA104, 0.01);
    fillI8(w_sgu.hostSlice(i8).?, 0xA105);
    fillF32(ws_sgu.hostSlice(f32).?, 0xA106, 0.01);
    fillI8(w_dn.hostSlice(i8).?, 0xA107);
    fillF32(ws_dn.hostSlice(f32).?, 0xA108, 0.01);
    fillI8(w_sdn.hostSlice(i8).?, 0xA109);
    fillF32(ws_sdn.hostSlice(f32).?, 0xA10A, 0.01);

    // Scratch buffers for M=1 sequential ground truth (0..15), with N13 head/tail canaries.
    const x_one = try arena.allocTensor(&.{ 1, K_DIM }, .bfloat16);
    const inds_one = try arena.allocTensor(&.{TOPK}, .uint32);
    const scores_one = try arena.allocTensor(&.{TOPK}, .bfloat16);
    const dec = try GuardedDecodeBufs.init(&arena, INTER, NS_DIM, H_DIM);

    const ref_routed_act = try std.testing.allocator.alloc(u16, MAX_VERIFY_M * TOPK * INTER);
    defer std.testing.allocator.free(ref_routed_act);
    const ref_shared_act = try std.testing.allocator.alloc(u16, MAX_VERIFY_M * NS_DIM);
    defer std.testing.allocator.free(ref_shared_act);
    const ref_out = try std.testing.allocator.alloc(u16, MAX_VERIFY_M * H_DIM);
    defer std.testing.allocator.free(ref_out);

    for (0..MAX_VERIFY_M) |r| {
        @memcpy(x_one.hostSlice(u16).?, x_all.hostSlice(u16).?[r * K_DIM ..][0..K_DIM]);
        @memcpy(inds_one.hostSlice(u32).?, inds_all.hostSlice(u32).?[r * TOPK ..][0..TOPK]);
        @memcpy(scores_one.hostSlice(u16).?, scores_all.hostSlice(u16).?[r * TOPK ..][0..TOPK]);
        dec.poison(CANARY_U16);
        dec.gate.payload()[0] = gate_all.hostSlice(u16).?[r];

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        _ = try moe_u.encodeMoeUnifiedDecodeS1(ctx.dev, &ctx.pipelines, &enc, .{
            .pack = .hint8,
            .k_dim = K_DIM,
            .inter = INTER,
            .ns = NS_DIM,
            .e_dim = E_TEST,
            .x_in = x_one,
            .inds = inds_one,
            .w_q = w_gu,
            .w_s = ws_gu,
            .w_sgu = w_sgu,
            .ws_sgu = ws_sgu,
            .sw_scratch_f32 = dec.sw_view,
            .act_out = dec.act_view,
        });
        enc.memoryBarrierBuffers();
        _ = try moe_u.encodeMoeUnifiedDecodeS2(ctx.dev, &ctx.pipelines, &enc, .{
            .pack = .hint8,
            .h_dim = H_DIM,
            .inter = INTER,
            .ns = NS_DIM,
            .e_dim = E_TEST,
            .act_in = dec.act_view,
            .inds = inds_one,
            .scores = scores_one,
            .gate = dec.gate_view,
            .w_q = w_dn,
            .w_s = ws_dn,
            .w_sdn = w_sdn,
            .ws_sdn = ws_sdn,
            .out = dec.out_view,
        });
        enc.end();
        _ = try cb.commitAndWait();

        try dec.assertUntouched(CANARY_U16, "hint8_m1_decode_guard");
        const act_s = dec.act.payload();
        @memcpy(ref_routed_act[r * TOPK * INTER ..][0 .. TOPK * INTER], act_s[0 .. TOPK * INTER]);
        @memcpy(ref_shared_act[r * NS_DIM ..][0..NS_DIM], act_s[TOPK * INTER ..][0..NS_DIM]);
        @memcpy(ref_out[r * H_DIM ..][0..H_DIM], dec.out.payload());
    }
    // The routed HINT8 path has no second kernel to compare with, so its M = 1 bits are pinned here.
    try n4.expectSliceKey(u16, "moe_h8_main_routed_act", ref_routed_act);
    try n4.expectSliceKey(u16, "moe_h8_main_shared_act", ref_shared_act);
    try n4.expectSliceKey(u16, "moe_h8_main_out", ref_out);

    // Verify M = 2..8, 9, 12, 16 natively in ONE Form-2 launch per stage (head + tail canaries on sw, act, out)!
    const scratch = try GuardedVerifyScratch.init(&arena, INTER, NS_DIM);
    const act_cap = MAX_VERIFY_M * (TOPK * INTER + NS_DIM);
    const act_ver = try Guarded1dBf16.init(&arena, act_cap);
    const out_ver = try GuardedOutBf16.init(&arena, MAX_VERIFY_M, H_DIM);

    // Fail-closed M checks: M = 0, 1, 17 refused before any dispatch (zero writes).
    for ([_]u32{ 0, 1, 17 }) |bad_m| {
        scratch.poison();
        act_ver.poison(CANARY_U16);
        out_ver.poison(CANARY_U16);
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try std.testing.expectError(error.InvalidShape, moe_u.encodeMoeUnifiedVerify(ctx.dev, &ctx.pipelines, &enc, .{
            .pack = .hint8,
            .m_rows = bad_m,
            .k_dim = K_DIM,
            .h_dim = H_DIM,
            .inter = INTER,
            .ns = NS_DIM,
            .e_dim = E_TEST,
            .x_in = x_all,
            .inds = inds_all,
            .scores = scores_all,
            .gate = gate_all,
            .w_gu_q = w_gu,
            .w_gu_s = ws_gu,
            .w_sgu = w_sgu,
            .ws_sgu = ws_sgu,
            .w_dn_q = w_dn,
            .w_dn_s = ws_dn,
            .w_sdn = w_sdn,
            .ws_sdn = ws_sdn,
            .sw_scratch_f32 = scratch.sw_ver,
            .act_scratch = try act_ver.slice(act_cap),
            .out = try out_ver.slice(MAX_VERIFY_M),
        }));
        enc.end();
        _ = try cb.commitAndWait();
        try scratch.assertHeadTail(0, "hint8_bad_m_scratch");
        try act_ver.assertHeadTail(0, CANARY_U16, "hint8_bad_m_act");
        try out_ver.assertHeadTail(0, CANARY_U16, "hint8_bad_m_out");
    }

    for ([_]usize{ 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16 }) |m| {
        scratch.poison();
        act_ver.poison(CANARY_U16);
        out_ver.poison(CANARY_U16);

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        _ = try moe_u.encodeMoeUnifiedVerify(ctx.dev, &ctx.pipelines, &enc, .{
            .pack = .hint8,
            .m_rows = @intCast(m),
            .k_dim = K_DIM,
            .h_dim = H_DIM,
            .inter = INTER,
            .ns = NS_DIM,
            .e_dim = E_TEST,
            .x_in = try x_all.sliceDim0(0, m),
            .inds = try inds_all.sliceDim0(0, m * TOPK),
            .scores = try scores_all.sliceDim0(0, m * TOPK),
            .gate = try gate_all.sliceDim0(0, m),
            .w_gu_q = w_gu,
            .w_gu_s = ws_gu,
            .w_sgu = w_sgu,
            .ws_sgu = ws_sgu,
            .w_dn_q = w_dn,
            .w_dn_s = ws_dn,
            .w_sdn = w_sdn,
            .ws_sdn = ws_sdn,
            .sw_scratch_f32 = scratch.sw_ver,
            .act_scratch = try act_ver.slice(act_cap),
            .out = try out_ver.slice(m),
        });
        enc.end();
        _ = try cb.commitAndWait();

        const used_elems = m * (TOPK * INTER + NS_DIM);
        try scratch.assertHeadTail(used_elems, "hint8_verify_scratch");
        try expectAllRowsActEqual(.hint8, m, ref_routed_act, ref_shared_act, null, act_ver.payload(), INTER, NS_DIM, "hint8_s1_routed", "hint8_s1_shared");
        try act_ver.assertHeadTail(used_elems, CANARY_U16, "hint8_act_guard");
        try std.testing.expectEqual(@as(usize, 0), countDiffsU16(ref_out[0 .. m * H_DIM], out_ver.payload()[0 .. m * H_DIM], "hint8_s2_out"));
        try out_ver.assertHeadTail(m, CANARY_U16, "hint8_out_guard");
    }
}

test "moe unified parity: HINT8 shared expert 0-ULP vs encodeGemv under canceling sums (B1)" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    if (!isNaxMetal(&ctx)) return error.SkipZigTest;

    var arena = try ctx.createArena(128 * 1024 * 1024);
    defer arena.deinit();

    const M_CANC: usize = 9;
    const x_all = try arena.allocTensor(&.{ M_CANC, K_DIM }, .bfloat16);
    const inds_oor = try arena.allocTensor(&.{M_CANC * TOPK}, .uint32);
    const scores_zero = try arena.allocTensor(&.{M_CANC * TOPK}, .bfloat16);
    const gate_zero = try arena.allocTensor(&.{M_CANC}, .bfloat16);

    const w_gu = try arena.allocTensor(&.{ E_TEST, 2 * INTER, K_DIM }, .int8);
    const ws_gu = try arena.allocTensor(&.{ E_TEST, NB_K, 2 * INTER }, .float32);
    const w_sgu = try arena.allocTensor(&.{ 2 * NS_DIM, K_DIM }, .int8);
    const ws_sgu = try arena.allocTensor(&.{ NB_K, 2 * NS_DIM }, .float32);
    const w_dn = try arena.allocTensor(&.{ E_TEST, H_DIM, INTER }, .int8);
    const ws_dn = try arena.allocTensor(&.{ E_TEST, NB_I, H_DIM }, .float32);
    const w_sdn = try arena.allocTensor(&.{ H_DIM, NS_DIM }, .int8);
    const ws_sdn = try arena.allocTensor(&.{ NB_I, H_DIM }, .float32);

    // Construct deliberate canceling-sum activations & weights: large +/- magnitudes that nearly
    // cancel across the 16 lanes / blocks so ANY reduction-order discrepancy produces non-zero ULPs!
    {
        var st: u64 = 0xB1_C41C_0001;
        const xs = x_all.hostSlice(u16).?;
        for (0..M_CANC) |m| {
            for (0..K_DIM) |k| {
                const base: f32 = if (((k >> 4) & 1) == 0) 64.0 else -64.0;
                const eps: f32 = (@as(f32, @floatFromInt(@as(i32, @intCast(splitmix64(&st) & 0xFF)) - 128)) / 128.0) * 0.25;
                xs[m * K_DIM + k] = qs.f32ToBf16(base + eps);
            }
        }
        const ws1 = w_sgu.hostSlice(i8).?;
        for (0..2 * NS_DIM) |r| {
            for (0..K_DIM) |k| {
                const sgn: i8 = if (((k >> 3) & 1) == 0) 120 else -120;
                const d: i8 = @as(i8, @intCast(@as(i32, @intCast(splitmix64(&st) & 7)) - 3));
                ws1[r * K_DIM + k] = sgn + d;
            }
        }
        const ws2 = w_sdn.hostSlice(i8).?;
        for (0..H_DIM) |r| {
            for (0..NS_DIM) |k| {
                const sgn: i8 = if (((k >> 3) & 1) == 0) 115 else -115;
                const d: i8 = @as(i8, @intCast(@as(i32, @intCast(splitmix64(&st) & 7)) - 3));
                ws2[r * NS_DIM + k] = sgn + d;
            }
        }
    }
    fillF32(ws_sgu.hostSlice(f32).?, 0xB1_0002, 0.02);
    fillF32(ws_sdn.hostSlice(f32).?, 0xB1_0003, 0.02);
    fillI8(w_gu.hostSlice(i8).?, 0xB1_0004);
    fillF32(ws_gu.hostSlice(f32).?, 0xB1_0005, 0.01);
    fillI8(w_dn.hostSlice(i8).?, 0xB1_0006);
    fillF32(ws_dn.hostSlice(f32).?, 0xB1_0007, 0.01);

    // Out-of-range routed IDs isolate the shared expert cleanly in S2 (`sigmoid(0.0) == 0.5` exact).
    @memset(inds_oor.hostSlice(u32).?, @intCast(E_TEST));
    @memset(scores_zero.hostSlice(u16).?, 0);
    @memset(gate_zero.hostSlice(u16).?, 0);

    // Reference: served `encodeGemv` (S1 gate+up) -> `encodeSwigluRot` -> `encodeGemv` (S2 down).
    const y1_ref = try arena.allocTensor(&.{ M_CANC, 2 * NS_DIM }, .bfloat16);
    const act_sh_ref = try arena.allocTensor(&.{ M_CANC, NS_DIM }, .bfloat16);
    const out_sh_ref = try arena.allocTensor(&.{ M_CANC, H_DIM }, .bfloat16);
    {
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        _ = try nax_int8.encodeGemv(ctx.dev, &ctx.pipelines, &enc, .{
            .x_in = x_all,
            .w_q = w_sgu,
            .w_s = ws_sgu,
            .y_out = y1_ref,
        });
        enc.memoryBarrierBuffers();
        _ = try nax_int8.encodeSwigluRot(ctx.dev, &ctx.pipelines, &enc, .{
            .y1 = y1_ref,
            .act_rot = act_sh_ref,
        });
        enc.memoryBarrierBuffers();
        _ = try nax_int8.encodeGemv(ctx.dev, &ctx.pipelines, &enc, .{
            .x_in = act_sh_ref,
            .w_q = w_sdn,
            .w_s = ws_sdn,
            .y_out = out_sh_ref,
        });
        enc.end();
        _ = try cb.commitAndWait();
    }

    const expected_out = try std.testing.allocator.alloc(u16, M_CANC * H_DIM);
    defer std.testing.allocator.free(expected_out);
    for (out_sh_ref.hostSlice(u16).?, 0..) |bval, i| {
        expected_out[i] = qs.f32ToBf16(0.5 * qs.bf16ToF32(bval));
    }

    // Check M = 1 Decode S1 & S2 against `encodeGemv` at 0 ULP (with N13 head/tail canaries)!
    const dec = try GuardedDecodeBufs.init(&arena, INTER, NS_DIM, H_DIM);
    for (0..M_CANC) |r| {
        dec.poison(CANARY_U16);
        dec.gate.payload()[0] = gate_zero.hostSlice(u16).?[r];
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        _ = try moe_u.encodeMoeUnifiedDecodeS1(ctx.dev, &ctx.pipelines, &enc, .{
            .pack = .hint8,
            .k_dim = K_DIM,
            .inter = INTER,
            .ns = NS_DIM,
            .e_dim = E_TEST,
            .x_in = try x_all.sliceDim0(r, 1),
            .inds = try inds_oor.sliceDim0(r * TOPK, TOPK),
            .w_q = w_gu,
            .w_s = ws_gu,
            .w_sgu = w_sgu,
            .ws_sgu = ws_sgu,
            .sw_scratch_f32 = dec.sw_view,
            .act_out = dec.act_view,
        });
        enc.memoryBarrierBuffers();
        _ = try moe_u.encodeMoeUnifiedDecodeS2(ctx.dev, &ctx.pipelines, &enc, .{
            .pack = .hint8,
            .h_dim = H_DIM,
            .inter = INTER,
            .ns = NS_DIM,
            .e_dim = E_TEST,
            .act_in = dec.act_view,
            .inds = try inds_oor.sliceDim0(r * TOPK, TOPK),
            .scores = try scores_zero.sliceDim0(r * TOPK, TOPK),
            .gate = dec.gate_view,
            .w_q = w_dn,
            .w_s = ws_dn,
            .w_sdn = w_sdn,
            .ws_sdn = ws_sdn,
            .out = dec.out_view,
        });
        enc.end();
        _ = try cb.commitAndWait();

        try dec.assertUntouched(CANARY_U16, "b1_hint8_m1_decode_guard");
        try std.testing.expectEqual(@as(usize, 0), countDiffsU16(
            act_sh_ref.hostSlice(u16).?[r * NS_DIM ..][0..NS_DIM],
            dec.act.payload()[TOPK * INTER ..][0..NS_DIM],
            "b1_hint8_m1_shared_s1_vs_gemv",
        ));
        try std.testing.expectEqual(@as(usize, 0), countDiffsU16(
            expected_out[r * H_DIM ..][0..H_DIM],
            dec.out.payload(),
            "b1_hint8_m1_shared_s2_vs_gemv",
        ));
    }

    // Check M = 2..9 Form-2 Verify S1 & S2 against `encodeGemv` at 0 ULP!
    const scratch = try GuardedVerifyScratch.init(&arena, INTER, NS_DIM);
    const act_cap = MAX_VERIFY_M * (TOPK * INTER + NS_DIM);
    const act_ver = try Guarded1dBf16.init(&arena, act_cap);
    const out_ver = try GuardedOutBf16.init(&arena, M_CANC, H_DIM);
    for ([_]usize{ 2, 3, 4, 5, 6, 7, 8, 9 }) |m| {
        scratch.poison();
        act_ver.poison(CANARY_U16);
        out_ver.poison(CANARY_U16);
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        _ = try moe_u.encodeMoeUnifiedVerify(ctx.dev, &ctx.pipelines, &enc, .{
            .pack = .hint8,
            .m_rows = @intCast(m),
            .k_dim = K_DIM,
            .h_dim = H_DIM,
            .inter = INTER,
            .ns = NS_DIM,
            .e_dim = E_TEST,
            .x_in = try x_all.sliceDim0(0, m),
            .inds = try inds_oor.sliceDim0(0, m * TOPK),
            .scores = try scores_zero.sliceDim0(0, m * TOPK),
            .gate = try gate_zero.sliceDim0(0, m),
            .w_gu_q = w_gu,
            .w_gu_s = ws_gu,
            .w_sgu = w_sgu,
            .ws_sgu = ws_sgu,
            .w_dn_q = w_dn,
            .w_dn_s = ws_dn,
            .w_sdn = w_sdn,
            .ws_sdn = ws_sdn,
            .sw_scratch_f32 = scratch.sw_ver,
            .act_scratch = try act_ver.slice(act_cap),
            .out = try out_ver.slice(m),
        });
        enc.end();
        _ = try cb.commitAndWait();

        const used_elems = m * (TOPK * INTER + NS_DIM);
        try scratch.assertHeadTail(used_elems, "b1_hint8_shared_scratch");
        try std.testing.expectEqual(@as(usize, 0), countDiffsU16(
            act_sh_ref.hostSlice(u16).?[0 .. m * NS_DIM],
            act_ver.payload()[m * TOPK * INTER ..][0 .. m * NS_DIM],
            "b1_hint8_ver_shared_s1_vs_gemv",
        ));
        try act_ver.assertHeadTail(used_elems, CANARY_U16, "b1_hint8_shared_act_guard");
        try std.testing.expectEqual(@as(usize, 0), countDiffsU16(
            expected_out[0 .. m * H_DIM],
            out_ver.payload()[0 .. m * H_DIM],
            "b1_hint8_ver_shared_s2_vs_gemv",
        ));
        try out_ver.assertHeadTail(m, CANARY_U16, "b1_hint8_shared_out_guard");
    }
}

test "moe unified parity: HINT2v2 g8m5 M=1 == #301 CPU decode + M=2..16 verify Form-2 0-ULP + fail-closed M" {
    try expectHint4PackParity(.hint2v2_g8m5);
}

test "moe unified parity: HINT4L M=1 == served Hint4lDecode + M=2..16 verify Form-2 0-ULP + fail-closed M" {
    try expectHint4PackParity(.hint4l);
}

test "moe unified parity: HINT4v2 s16d16 M=1 == #301 CPU decode + M=2..16 verify Form-2 0-ULP + fail-closed M" {
    try expectHint4PackParity(.hint4v2_s16d16);
}

test "moe unified parity: HINT5v2 s16d16 M=1 == #301 CPU decode + M=2..16 verify Form-2 0-ULP + fail-closed M" {
    try expectHint4PackParity(.hint5v2_s16d16);
}

test "moe unified parity: HINT6v2 s16d16 M=1 == #301 CPU decode + M=2..16 verify Form-2 0-ULP + fail-closed M" {
    try expectHint4PackParity(.hint6v2_s16d16);
}

test "moe unified parity: HINT3v2 s16d16 M=1 == #301 CPU decode + M=2..16 verify Form-2 0-ULP + fail-closed M" {
    try expectHint4PackParity(.hint3v2_s16d16);
}

fn expectHint4PackParity(pack: moe_u.Pack) !void {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    if (!isNaxMetal(&ctx)) return error.SkipZigTest;

    const warmed = try moe_u.prewarmMoeUnifiedPack(ctx.dev, &ctx.pipelines, pack, .{
        .k_dim = K_DIM,
        .h_dim = H_DIM,
        .inter = INTER,
        .ns = NS_DIM,
        .e_dim = E_TEST,
    });
    const expected_warmed: u32 = if (moe_u.useFusedMidS2(pack, null, 1, INTER, NS_DIM)) 49 + moe_u.FUSED_MID_S2_MAX_M else 49;
    try std.testing.expectEqual(expected_warmed, warmed);

    var arena = try ctx.createArena(256 * 1024 * 1024);
    defer arena.deinit();

    const x_all = try arena.allocTensor(&.{ MAX_VERIFY_M, K_DIM }, .bfloat16);
    const inds_all = try arena.allocTensor(&.{MAX_VERIFY_M * TOPK}, .uint32);
    const scores_all = try arena.allocTensor(&.{MAX_VERIFY_M * TOPK}, .bfloat16);
    const gate_all = try arena.allocTensor(&.{MAX_VERIFY_M}, .bfloat16);

    const w_gu_rb = packWeightBytesPerRow(pack, K_DIM);
    const w_gu = try arena.allocTensor(&.{ E_TEST, 2 * INTER, @intCast(w_gu_rb) }, .uint8);
    const ms_gu_d = packMsLastDim(pack, K_DIM);
    const ms_gu = if (isHint4M8(pack))
        try arena.allocTensor(&.{ E_TEST, 2 * INTER, @intCast(ms_gu_d) }, .uint8)
    else
        try arena.allocTensor(&.{ E_TEST, 2 * INTER, NB_K }, .uint64);
    const ws_gu = try arena.allocTensor(&.{ E_TEST, 2 * INTER, NB_K }, .float32);
    const w_sgu = try arena.allocTensor(&.{ 2 * NS_DIM, K_DIM }, .int8);
    const ws_sgu = try arena.allocTensor(&.{ NB_K, 2 * NS_DIM }, .float32);

    const w_dn_rb = packWeightBytesPerRow(pack, INTER);
    const w_dn = try arena.allocTensor(&.{ E_TEST, H_DIM, @intCast(w_dn_rb) }, .uint8);
    const ms_dn_d = packMsLastDim(pack, INTER);
    const ms_dn = if (isHint4M8(pack))
        try arena.allocTensor(&.{ E_TEST, H_DIM, @intCast(ms_dn_d) }, .uint8)
    else
        try arena.allocTensor(&.{ E_TEST, H_DIM, NB_I }, .uint64);
    const ws_dn = try arena.allocTensor(&.{ E_TEST, H_DIM, NB_I }, .float32);
    const w_sdn = try arena.allocTensor(&.{ H_DIM, NS_DIM }, .int8);
    const ws_sdn = try arena.allocTensor(&.{ NB_I, H_DIM }, .float32);

    fillBf16(x_all.hostSlice(u16).?, 0xB201, 0.5);
    fillCollidingRoutes(inds_all.hostSlice(u32).?, scores_all.hostSlice(u16).?, gate_all.hostSlice(u16).?, MAX_VERIFY_M, 0xB202);
    fillU8(w_gu.hostSlice(u8).?, 0xB203);
    if (isHint4M8(pack)) fillU8(ms_gu.hostSlice(u8).?, 0xB204) else fillU64(ms_gu.hostSlice(u64).?, 0xB204);
    fillF32(ws_gu.hostSlice(f32).?, 0xB205, 0.01);
    fillI8(w_sgu.hostSlice(i8).?, 0xB206);
    fillF32(ws_sgu.hostSlice(f32).?, 0xB207, 0.01);
    fillU8(w_dn.hostSlice(u8).?, 0xB208);
    if (isHint4M8(pack)) fillU8(ms_dn.hostSlice(u8).?, 0xB209) else fillU64(ms_dn.hostSlice(u64).?, 0xB209);
    fillF32(ws_dn.hostSlice(f32).?, 0xB20A, 0.01);
    fillI8(w_sdn.hostSlice(i8).?, 0xB20B);
    fillF32(ws_sdn.hostSlice(f32).?, 0xB20C, 0.01);

    const x_one = try arena.allocTensor(&.{ 1, K_DIM }, .bfloat16);
    const inds_one = try arena.allocTensor(&.{TOPK}, .uint32);
    const scores_one = try arena.allocTensor(&.{TOPK}, .bfloat16);

    const dec = try GuardedDecodeBufs.init(&arena, INTER, NS_DIM, H_DIM);

    const ref_routed_act = try std.testing.allocator.alloc(u16, MAX_VERIFY_M * TOPK * INTER);
    defer std.testing.allocator.free(ref_routed_act);
    const ref_shared_act = try std.testing.allocator.alloc(u16, MAX_VERIFY_M * NS_DIM);
    defer std.testing.allocator.free(ref_shared_act);
    const ref_out = try std.testing.allocator.alloc(u16, MAX_VERIFY_M * H_DIM);
    defer std.testing.allocator.free(ref_out);

    for (0..MAX_VERIFY_M) |r| {
        @memcpy(x_one.hostSlice(u16).?, x_all.hostSlice(u16).?[r * K_DIM ..][0..K_DIM]);
        @memcpy(inds_one.hostSlice(u32).?, inds_all.hostSlice(u32).?[r * TOPK ..][0..TOPK]);
        @memcpy(scores_one.hostSlice(u16).?, scores_all.hostSlice(u16).?[r * TOPK ..][0..TOPK]);
        dec.poison(CANARY_U16);
        dec.gate.payload()[0] = gate_all.hostSlice(u16).?[r];

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        _ = try moe_u.encodeMoeUnifiedDecodeS1(ctx.dev, &ctx.pipelines, &enc, .{
            .pack = pack,
            .k_dim = K_DIM,
            .inter = INTER,
            .ns = NS_DIM,
            .e_dim = E_TEST,
            .x_in = x_one,
            .inds = inds_one,
            .w_q = w_gu,
            .w_ms = ms_gu,
            .w_s = ws_gu,
            .w_sgu = w_sgu,
            .ws_sgu = ws_sgu,
            .sw_scratch_f32 = dec.sw_view,
            .act_out = dec.act_view,
        });
        enc.memoryBarrierBuffers();
        _ = try moe_u.encodeMoeUnifiedDecodeS2(ctx.dev, &ctx.pipelines, &enc, .{
            .pack = pack,
            .h_dim = H_DIM,
            .inter = INTER,
            .ns = NS_DIM,
            .e_dim = E_TEST,
            .act_in = dec.act_view,
            .inds = inds_one,
            .scores = scores_one,
            .gate = dec.gate_view,
            .w_q = w_dn,
            .w_ms = ms_dn,
            .w_s = ws_dn,
            .w_sdn = w_sdn,
            .ws_sdn = ws_sdn,
            .out = dec.out_view,
        });
        enc.end();
        _ = try cb.commitAndWait();

        try dec.assertUntouched(CANARY_U16, "hint4l_m1_decode_guard");

        const act_s = dec.act.payload();
        @memcpy(ref_routed_act[r * TOPK * INTER ..][0 .. TOPK * INTER], act_s[0 .. TOPK * INTER]);
        @memcpy(ref_shared_act[r * NS_DIM ..][0..NS_DIM], act_s[TOPK * INTER ..][0..NS_DIM]);
        @memcpy(ref_out[r * H_DIM ..][0..H_DIM], dec.out.payload());

        if (isHint4M8(pack) and r < 2) {
            var row: HintV2M1Row = .{
                .pack = pack,
                .inter = INTER,
                .ns = NS_DIM,
                .x = x_one.hostSlice(u16).?,
                .inds = inds_one.hostSlice(u32).?,
                .scores = scores_one.hostSlice(u16).?,
                .gate = gate_all.hostSlice(u16).?[r],
                .w_gu = w_gu.hostSlice(u8).?,
                .ms_gu = ms_gu.hostSlice(u8).?,
                .ws_gu = ws_gu.hostSlice(f32).?,
                .w_sgu = w_sgu.hostSlice(i8).?,
                .ws_sgu = ws_sgu.hostSlice(f32).?,
                .w_dn = w_dn.hostSlice(u8).?,
                .ms_dn = ms_dn.hostSlice(u8).?,
                .ws_dn = ws_dn.hostSlice(f32).?,
                .w_sdn = w_sdn.hostSlice(i8).?,
                .ws_sdn = ws_sdn.hostSlice(f32).?,
                .sw = dec.sw_view.hostSlice(f32).?,
                .act = act_s,
                .out = dec.out.payload(),
            };
            try expectHintV2M1Exact(row, "decode");
            if (r == 0) {
                // Each step must see one wrong value.
                const bad_sw = try std.testing.allocator.dupe(f32, row.sw);
                defer std.testing.allocator.free(bad_sw);
                bad_sw[std.sort.argMax(f32, bad_sw[0 .. TOPK * INTER], {}, std.sort.asc(f32)).?] *= 1.0 + 1.0 / 256.0;
                row.sw = bad_sw;
                try std.testing.expectError(error.HintV2SwigluMismatch, expectHintV2M1Exact(row, "planted SwiGLU error"));
                row.sw = dec.sw_view.hostSlice(f32).?;
                const bad_act = try std.testing.allocator.dupe(u16, act_s);
                defer std.testing.allocator.free(bad_act);
                bad_act[7] ^= 1;
                row.act = bad_act;
                try std.testing.expectError(error.HintV2RotationMismatch, expectHintV2M1Exact(row, "planted rotation error"));
                row.act = act_s;
                const bad_out = try std.testing.allocator.dupe(u16, dec.out.payload());
                defer std.testing.allocator.free(bad_out);
                bad_out[7] ^= 1;
                row.out = bad_out;
                try std.testing.expectError(error.HintV2Stage2Mismatch, expectHintV2M1Exact(row, "planted output error"));
            }
        }
    }
    if (pack == .hint4l) { // the recorded hashes of the served HINT4L outputs
        try n4.expectSliceKey(u16, "moe_h4_main_routed_act", ref_routed_act);
        try n4.expectSliceKey(u16, "moe_h4_main_shared_act", ref_shared_act);
        try n4.expectSliceKey(u16, "moe_h4_main_out", ref_out);
    }

    // N26: Verify unified HINT4L M=1 against an independent host f64 CPU reference
    // (S1 LUT-G16 decode + SiLU*mul + FWHT-256 + S2 LUT-G16 weighted sum + inline INT8 shared)
    // AND prove 1-bit mutant rejection (both 1-bit live GPU weight flip and 1-bit output flip).
    {
        const cpu_routed = try std.testing.allocator.alloc(f64, TOPK * INTER);
        defer std.testing.allocator.free(cpu_routed);
        const cpu_shared = try std.testing.allocator.alloc(f64, NS_DIM);
        defer std.testing.allocator.free(cpu_shared);
        const cpu_out = try std.testing.allocator.alloc(f64, H_DIM);
        defer std.testing.allocator.free(cpu_out);

        for ([_]usize{ 0, 1 }) |r| {
            const ms_gu_ref: Hint4MsSlice = if (isHint4M8(pack))
                .{ .u8_bytes = ms_gu.hostSlice(u8).? }
            else
                .{ .u64_packed = ms_gu.hostSlice(u64).? };
            const ms_dn_ref: Hint4MsSlice = if (isHint4M8(pack))
                .{ .u8_bytes = ms_dn.hostSlice(u8).? }
            else
                .{ .u64_packed = ms_dn.hostSlice(u64).? };
            cpuHint4lMoe1RowRef(
                pack,
                INTER,
                NS_DIM,
                x_all.hostSlice(u16).?[r * K_DIM ..][0..K_DIM],
                inds_all.hostSlice(u32).?[r * TOPK ..][0..TOPK],
                scores_all.hostSlice(u16).?[r * TOPK ..][0..TOPK],
                gate_all.hostSlice(u16).?[r],
                w_gu.hostSlice(u8).?,
                ms_gu_ref,
                ws_gu.hostSlice(f32).?,
                w_sgu.hostSlice(i8).?,
                ws_sgu.hostSlice(f32).?,
                w_dn.hostSlice(u8).?,
                ms_dn_ref,
                ws_dn.hostSlice(f32).?,
                w_sdn.hostSlice(i8).?,
                ws_sdn.hostSlice(f32).?,
                cpu_routed,
                cpu_shared,
                cpu_out,
            );
            // The HINTv2 formats are checked step by step in the loop above (`expectHintV2M1Exact`).
            if (!isHint4M8(pack)) {
                try verifyBf16AgainstF64Oracle(
                    ref_routed_act[r * TOPK * INTER ..][0 .. TOPK * INTER],
                    cpu_routed,
                    1,
                    1e-3,
                    1e-4,
                    "hint4l_m1_cpu_s1_routed",
                );
                try verifyBf16AgainstF64Oracle(
                    ref_shared_act[r * NS_DIM ..][0..NS_DIM],
                    cpu_shared,
                    1,
                    1e-3,
                    1e-4,
                    "hint4l_m1_cpu_s1_shared",
                );
                try verifyBf16AgainstF64Oracle(
                    ref_out[r * H_DIM ..][0..H_DIM],
                    cpu_out,
                    2,
                    5e-3,
                    5e-4,
                    "hint4l_m1_cpu_s2_out",
                );
            }

            if (r == 0) {
                // 1-bit output mutant rejection (flip 1 bit in a single non-trivial output element).
                var mut_out: [H_DIM]u16 = undefined;
                @memcpy(&mut_out, ref_out[0..H_DIM]);
                var mut_idx: usize = 0;
                for (cpu_out, 0..) |v, idx| {
                    if (@abs(v) > 0.1) {
                        mut_idx = idx;
                        break;
                    }
                }
                mut_out[mut_idx] ^= 0x0010; // single-bit flip (16 ULPs)
                try std.testing.expectError(
                    error.CpuOracleMismatch,
                    verifyBf16AgainstF64Oracle(&mut_out, cpu_out, 2, 5e-3, 5e-4, "hint4l_m1_1bit_out_mutant"),
                );

                // Live GPU 1-bit weight mutant: 1-bit nibble change (`^= 0x08` / `0x80`) in a single
                // packed HINT4L nibble of `w_dn` for active expert `inds[0]` at row `mut_idx`, re-run
                // GPU S1+S2, assert independent CPU oracle catches it, then restore the byte cleanly.
                const e0: usize = inds_all.hostSlice(u32).?[0];
                try std.testing.expect(e0 < E_TEST);
                const w_dn_slice = w_dn.hostSlice(u8).?;
                // Pick the k in 0..INTER with largest |act_routed[0, k]| so a 1-bit nibble change moves output clearly.
                var best_k: usize = 0;
                var best_abs: f64 = -1.0;
                for (0..INTER) |k| {
                    const a = @abs(cpu_routed[k]);
                    if (a > best_abs) {
                        best_abs = a;
                        best_k = k;
                    }
                }
                const w_dn_row = w_dn_slice[(e0 * H_DIM + mut_idx) * w_dn_rb ..][0..w_dn_rb];
                const orig_code = readPackedCode(pack, w_dn_row, best_k);
                const sign_bit_mask: u8 = @intCast(packNumCodes(pack) / 2);
                writePackedCode(pack, w_dn_row, best_k, orig_code ^ sign_bit_mask);
                defer writePackedCode(pack, w_dn_row, best_k, orig_code);

                @memcpy(x_one.hostSlice(u16).?, x_all.hostSlice(u16).?[0..K_DIM]);
                @memcpy(inds_one.hostSlice(u32).?, inds_all.hostSlice(u32).?[0..TOPK]);
                @memcpy(scores_one.hostSlice(u16).?, scores_all.hostSlice(u16).?[0..TOPK]);
                dec.poison(CANARY_U16);
                dec.gate.payload()[0] = gate_all.hostSlice(u16).?[0];

                var cb_m = try ctx.beginCommandBuffer(true);
                var enc_m = try cb_m.beginCompute();
                _ = try moe_u.encodeMoeUnifiedDecodeS1(ctx.dev, &ctx.pipelines, &enc_m, .{
                    .pack = pack,
                    .k_dim = K_DIM,
                    .inter = INTER,
                    .ns = NS_DIM,
                    .e_dim = E_TEST,
                    .x_in = x_one,
                    .inds = inds_one,
                    .w_q = w_gu,
                    .w_ms = ms_gu,
                    .w_s = ws_gu,
                    .w_sgu = w_sgu,
                    .ws_sgu = ws_sgu,
                    .sw_scratch_f32 = dec.sw_view,
                    .act_out = dec.act_view,
                });
                enc_m.memoryBarrierBuffers();
                _ = try moe_u.encodeMoeUnifiedDecodeS2(ctx.dev, &ctx.pipelines, &enc_m, .{
                    .pack = pack,
                    .h_dim = H_DIM,
                    .inter = INTER,
                    .ns = NS_DIM,
                    .e_dim = E_TEST,
                    .act_in = dec.act_view,
                    .inds = inds_one,
                    .scores = scores_one,
                    .gate = dec.gate_view,
                    .w_q = w_dn,
                    .w_ms = ms_dn,
                    .w_s = ws_dn,
                    .w_sdn = w_sdn,
                    .ws_sdn = ws_sdn,
                    .out = dec.out_view,
                });
                enc_m.end();
                _ = try cb_m.commitAndWait();

                try std.testing.expectError(
                    error.CpuOracleMismatch,
                    verifyBf16AgainstF64Oracle(dec.out.payload(), cpu_out, 2, 5e-3, 5e-4, "hint4l_m1_1bit_gpu_weight_mutant"),
                );
            }
        }
    }

    const scratch = try GuardedVerifyScratch.init(&arena, INTER, NS_DIM);
    const act_cap = MAX_VERIFY_M * (TOPK * INTER + NS_DIM);
    const act_ver = try Guarded1dBf16.init(&arena, act_cap);
    const out_ver = try GuardedOutBf16.init(&arena, MAX_VERIFY_M, H_DIM);

    // Fail-closed M checks: M = 0, 1, 17 refused before any dispatch (zero writes).
    for ([_]u32{ 0, 1, 17 }) |bad_m| {
        scratch.poison();
        act_ver.poison(CANARY_U16);
        out_ver.poison(CANARY_U16);
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try std.testing.expectError(error.InvalidShape, moe_u.encodeMoeUnifiedVerify(ctx.dev, &ctx.pipelines, &enc, .{
            .pack = pack,
            .m_rows = bad_m,
            .k_dim = K_DIM,
            .h_dim = H_DIM,
            .inter = INTER,
            .ns = NS_DIM,
            .e_dim = E_TEST,
            .x_in = x_all,
            .inds = inds_all,
            .scores = scores_all,
            .gate = gate_all,
            .w_gu_q = w_gu,
            .w_gu_ms = ms_gu,
            .w_gu_s = ws_gu,
            .w_sgu = w_sgu,
            .ws_sgu = ws_sgu,
            .w_dn_q = w_dn,
            .w_dn_ms = ms_dn,
            .w_dn_s = ws_dn,
            .w_sdn = w_sdn,
            .ws_sdn = ws_sdn,
            .sw_scratch_f32 = scratch.sw_ver,
            .act_scratch = try act_ver.slice(act_cap),
            .out = try out_ver.slice(MAX_VERIFY_M),
        }));
        enc.end();
        _ = try cb.commitAndWait();
        try scratch.assertHeadTail(0, "hint4l_bad_m_scratch");
        try act_ver.assertHeadTail(0, CANARY_U16, "hint4l_bad_m_act");
        try out_ver.assertHeadTail(0, CANARY_U16, "hint4l_bad_m_out");
    }

    for ([_]usize{ 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16 }) |m| {
        scratch.poison();
        act_ver.poison(CANARY_U16);
        out_ver.poison(CANARY_U16);

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        _ = try moe_u.encodeMoeUnifiedVerify(ctx.dev, &ctx.pipelines, &enc, .{
            .pack = pack,
            .m_rows = @intCast(m),
            .k_dim = K_DIM,
            .h_dim = H_DIM,
            .inter = INTER,
            .ns = NS_DIM,
            .e_dim = E_TEST,
            .x_in = try x_all.sliceDim0(0, m),
            .inds = try inds_all.sliceDim0(0, m * TOPK),
            .scores = try scores_all.sliceDim0(0, m * TOPK),
            .gate = try gate_all.sliceDim0(0, m),
            .w_gu_q = w_gu,
            .w_gu_ms = ms_gu,
            .w_gu_s = ws_gu,
            .w_sgu = w_sgu,
            .ws_sgu = ws_sgu,
            .w_dn_q = w_dn,
            .w_dn_ms = ms_dn,
            .w_dn_s = ws_dn,
            .w_sdn = w_sdn,
            .ws_sdn = ws_sdn,
            .sw_scratch_f32 = scratch.sw_ver,
            .act_scratch = try act_ver.slice(act_cap),
            .out = try out_ver.slice(m),
        });
        enc.end();
        _ = try cb.commitAndWait();

        const used_elems = m * (TOPK * INTER + NS_DIM);
        try scratch.assertHeadTail(used_elems, "hint4l_verify_scratch");
        if (moe_u.useFusedMidS2(pack, null, @intCast(m), INTER, NS_DIM)) {
            try act_ver.assertHeadTail(0, CANARY_U16, "hint4l_fused_act_untouched");
        } else {
            try expectAllRowsActEqual(pack, m, ref_routed_act, ref_shared_act, null, act_ver.payload(), INTER, NS_DIM, "hint4l_ver_s1_routed", "hint4l_ver_s1_shared");
            try act_ver.assertHeadTail(used_elems, CANARY_U16, "hint4l_act_guard");
        }
        try std.testing.expectEqual(@as(usize, 0), countDiffsU16(ref_out[0 .. m * H_DIM], out_ver.payload()[0 .. m * H_DIM], "hint4l_ver_s2_out"));
        try out_ver.assertHeadTail(m, CANARY_U16, "hint4l_out_guard");
    }

    // `encodeMoeUnifiedVerifyHalves`: rows 16..31 are rows 15..0, so every row has its M = 1 reference and a row of the
    // wrong half differs.
    const max_m = moe_u.VERIFY_HALVES_MAX_M;
    const row_elems = TOPK * INTER + NS_DIM;
    const x_two = try arena.allocTensor(&.{ max_m, K_DIM }, .bfloat16);
    const inds_two = try arena.allocTensor(&.{max_m * TOPK}, .uint32);
    const scores_two = try arena.allocTensor(&.{max_m * TOPK}, .bfloat16);
    const gate_two = try arena.allocTensor(&.{max_m}, .bfloat16);
    const sw_two = try arena.allocTensor(&.{max_m * row_elems}, .float32);
    const act_two = try Guarded1dBf16.init(&arena, max_m * row_elems);
    const out_two = try GuardedOutBf16.init(&arena, max_m, H_DIM);
    for (0..max_m) |r| {
        const src = if (r < MAX_VERIFY_M) r else max_m - 1 - r;
        @memcpy(x_two.hostSlice(u16).?[r * K_DIM ..][0..K_DIM], x_all.hostSlice(u16).?[src * K_DIM ..][0..K_DIM]);
        @memcpy(inds_two.hostSlice(u32).?[r * TOPK ..][0..TOPK], inds_all.hostSlice(u32).?[src * TOPK ..][0..TOPK]);
        @memcpy(scores_two.hostSlice(u16).?[r * TOPK ..][0..TOPK], scores_all.hostSlice(u16).?[src * TOPK ..][0..TOPK]);
        gate_two.hostSlice(u16).?[r] = gate_all.hostSlice(u16).?[src];
    }
    for ([_]usize{ 16, 17, 18, 24, 31, 32, 33 }) |m| {
        act_two.poison(CANARY_U16);
        out_two.poison(CANARY_U16);
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        const res = moe_u.encodeMoeUnifiedVerifyHalves(ctx.dev, &ctx.pipelines, &enc, .{
            .pack = pack,
            .m_rows = @intCast(m),
            .k_dim = K_DIM,
            .h_dim = H_DIM,
            .inter = INTER,
            .ns = NS_DIM,
            .e_dim = E_TEST,
            .x_in = x_two,
            .inds = inds_two,
            .scores = scores_two,
            .gate = gate_two,
            .w_gu_q = w_gu,
            .w_gu_ms = ms_gu,
            .w_gu_s = ws_gu,
            .w_sgu = w_sgu,
            .ws_sgu = ws_sgu,
            .w_dn_q = w_dn,
            .w_dn_ms = ms_dn,
            .w_dn_s = ws_dn,
            .w_sdn = w_sdn,
            .ws_sdn = ws_sdn,
            .sw_scratch_f32 = sw_two,
            .act_scratch = try act_two.slice(max_m * row_elems),
            .out = try out_two.slice(max_m),
        });
        enc.end();
        _ = try cb.commitAndWait();
        if (m <= MAX_VERIFY_M or m > max_m) {
            try std.testing.expectError(error.InvalidShape, res);
            try out_two.assertHeadTail(0, CANARY_U16, "halves_refused_out");
            continue;
        }
        _ = try res;
        for (0..m) |r| {
            const src = if (r < MAX_VERIFY_M) r else max_m - 1 - r;
            try std.testing.expectEqual(@as(usize, 0), countDiffsU16(ref_out[src * H_DIM ..][0..H_DIM], out_two.payload()[r * H_DIM ..][0..H_DIM], "halves_out"));
        }
        try act_two.assertHeadTail(m * row_elems, CANARY_U16, "halves_act_guard");
        try out_two.assertHeadTail(m, CANARY_U16, "halves_out_guard");
    }
}

test "moe unified parity: oQ4e M=1 == served MlxAffineMoeDecode + M=2..16 verify Form-1 0-ULP + fail-closed M" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    if (!isNaxMetal(&ctx)) return error.SkipZigTest;

    const warmed = try moe_u.prewarmMoeUnifiedPack(ctx.dev, &ctx.pipelines, .oq4e, .{
        .k_dim = K_DIM,
        .h_dim = H_DIM,
        .inter = INTER,
        .ns = NS_DIM,
        .e_dim = E_TEST,
    });
    try std.testing.expectEqual(@as(u32, 9), warmed);

    var arena = try ctx.createArena(192 * 1024 * 1024);
    defer arena.deinit();

    const x_all = try arena.allocTensor(&.{ MAX_VERIFY_M, K_DIM }, .bfloat16);
    const inds_all = try arena.allocTensor(&.{MAX_VERIFY_M * TOPK}, .uint32);
    const scores_all = try arena.allocTensor(&.{MAX_VERIFY_M * TOPK}, .bfloat16);
    const gate_all = try arena.allocTensor(&.{MAX_VERIFY_M}, .bfloat16);

    const w_gu_q = try arena.allocTensor(&.{ E_TEST, 2 * INTER, K_DIM / 8 }, .uint32);
    const w_gu_s = try arena.allocTensor(&.{ E_TEST, 2 * INTER, K_DIM / 64 }, .bfloat16);
    const w_gu_b = try arena.allocTensor(&.{ E_TEST, 2 * INTER, K_DIM / 64 }, .bfloat16);

    const sg_w_q = try arena.allocTensor(&.{ NS_DIM, K_DIM / 4 }, .uint32);
    const sg_w_s = try arena.allocTensor(&.{ NS_DIM, K_DIM / 128 }, .bfloat16);
    const sg_w_b = try arena.allocTensor(&.{ NS_DIM, K_DIM / 128 }, .bfloat16);
    const su_w_q = try arena.allocTensor(&.{ NS_DIM, K_DIM / 4 }, .uint32);
    const su_w_s = try arena.allocTensor(&.{ NS_DIM, K_DIM / 128 }, .bfloat16);
    const su_w_b = try arena.allocTensor(&.{ NS_DIM, K_DIM / 128 }, .bfloat16);

    const w_dn_q = try arena.allocTensor(&.{ E_TEST, H_DIM, INTER / 8 }, .uint32);
    const w_dn_s = try arena.allocTensor(&.{ E_TEST, H_DIM, INTER / 64 }, .bfloat16);
    const w_dn_b = try arena.allocTensor(&.{ E_TEST, H_DIM, INTER / 64 }, .bfloat16);

    const sd_w_q = try arena.allocTensor(&.{ H_DIM, NS_DIM / 4 }, .uint32);
    const sd_w_s = try arena.allocTensor(&.{ H_DIM, NS_DIM / 128 }, .bfloat16);
    const sd_w_b = try arena.allocTensor(&.{ H_DIM, NS_DIM / 128 }, .bfloat16);

    const g_w_q = try arena.allocTensor(&.{ 1, K_DIM / 4 }, .uint32);
    const g_w_s = try arena.allocTensor(&.{ 1, K_DIM / 64 }, .bfloat16);
    const g_w_b = try arena.allocTensor(&.{ 1, K_DIM / 64 }, .bfloat16);

    fillBf16(x_all.hostSlice(u16).?, 0xC301, 0.5);
    fillCollidingRoutes(inds_all.hostSlice(u32).?, scores_all.hostSlice(u16).?, gate_all.hostSlice(u16).?, MAX_VERIFY_M, 0xC302);
    fillU32(w_gu_q.hostSlice(u32).?, 0xC303);
    fillBf16(w_gu_s.hostSlice(u16).?, 0xC304, 0.02);
    fillBf16(w_gu_b.hostSlice(u16).?, 0xC305, 0.02);
    fillU32(sg_w_q.hostSlice(u32).?, 0xC306);
    fillBf16(sg_w_s.hostSlice(u16).?, 0xC307, 0.01);
    fillBf16(sg_w_b.hostSlice(u16).?, 0xC308, 0.01);
    fillU32(su_w_q.hostSlice(u32).?, 0xC309);
    fillBf16(su_w_s.hostSlice(u16).?, 0xC30A, 0.01);
    fillBf16(su_w_b.hostSlice(u16).?, 0xC30B, 0.01);
    fillU32(w_dn_q.hostSlice(u32).?, 0xC30C);
    fillBf16(w_dn_s.hostSlice(u16).?, 0xC30D, 0.02);
    fillBf16(w_dn_b.hostSlice(u16).?, 0xC30E, 0.02);
    fillU32(sd_w_q.hostSlice(u32).?, 0xC30F);
    fillBf16(sd_w_s.hostSlice(u16).?, 0xC310, 0.01);
    fillBf16(sd_w_b.hostSlice(u16).?, 0xC311, 0.01);
    fillU32(g_w_q.hostSlice(u32).?, 0xC312);
    fillBf16(g_w_s.hostSlice(u16).?, 0xC313, 0.01);
    fillBf16(g_w_b.hostSlice(u16).?, 0xC314, 0.01);

    const x_one = try arena.allocTensor(&.{ 1, K_DIM }, .bfloat16);
    const inds_one = try arena.allocTensor(&.{TOPK}, .uint32);
    const scores_one = try arena.allocTensor(&.{TOPK}, .bfloat16);

    const scratch_ref_one = try arena.allocTensor(&.{ 1, TOPK * INTER + NS_DIM + 1 }, .bfloat16);
    const out_ref_one = try arena.allocTensor(&.{ 1, H_DIM }, .bfloat16);
    const dec = try GuardedDecodeBufs.init(&arena, INTER, NS_DIM, H_DIM);

    const ref_routed_act = try std.testing.allocator.alloc(u16, MAX_VERIFY_M * TOPK * INTER);
    defer std.testing.allocator.free(ref_routed_act);
    const ref_shared_act = try std.testing.allocator.alloc(u16, MAX_VERIFY_M * NS_DIM);
    defer std.testing.allocator.free(ref_shared_act);
    const ref_out = try std.testing.allocator.alloc(u16, MAX_VERIFY_M * H_DIM);
    defer std.testing.allocator.free(ref_out);

    for (0..MAX_VERIFY_M) |r| {
        @memcpy(x_one.hostSlice(u16).?, x_all.hostSlice(u16).?[r * K_DIM ..][0..K_DIM]);
        @memcpy(inds_one.hostSlice(u32).?, inds_all.hostSlice(u32).?[r * TOPK ..][0..TOPK]);
        @memcpy(scores_one.hostSlice(u16).?, scores_all.hostSlice(u16).?[r * TOPK ..][0..TOPK]);

        {
            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            _ = try bf16_md.encodeGateUp(ctx.dev, &ctx.pipelines, &enc, .{
                .x_in = x_one,
                .rhs = inds_one,
                .routed_gu = .{ .w_q = w_gu_q, .scales = w_gu_s, .biases = w_gu_b },
                .shared = .{ .folded_q8g128_gate_q8g64 = .{
                    .shared_gate = .{ .w_q = sg_w_q, .scales = sg_w_s, .biases = sg_w_b },
                    .shared_up = .{ .w_q = su_w_q, .scales = su_w_s, .biases = su_w_b },
                    .shared_expert_gate = .{ .w_q = g_w_q, .scales = g_w_s, .biases = g_w_b },
                } },
                .y_out = scratch_ref_one,
                .num_experts = E_TEST,
                .ni_dim = INTER,
                .ns_dim = NS_DIM,
                .topk = TOPK,
            });
            enc.memoryBarrierBuffers();
            _ = try bf16_md.encodeDownCombine(ctx.dev, &ctx.pipelines, &enc, .{
                .x_in = scratch_ref_one,
                .rhs = inds_one,
                .scores = scores_one,
                .routed_dn = .{ .w_q = w_dn_q, .scales = w_dn_s, .biases = w_dn_b },
                .shared = .{ .folded_q8g128 = .{ .w_q = sd_w_q, .scales = sd_w_s, .biases = sd_w_b } },
                .y_out = out_ref_one,
                .num_experts = E_TEST,
                .ni_dim = INTER,
                .ns_dim = NS_DIM,
                .topk = TOPK,
            });
            enc.end();
            _ = try cb.commitAndWait();
        }

        dec.poison(CANARY_U16);
        {
            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            _ = try moe_u.encodeMoeUnifiedDecodeS1(ctx.dev, &ctx.pipelines, &enc, .{
                .pack = .oq4e,
                .k_dim = K_DIM,
                .inter = INTER,
                .ns = NS_DIM,
                .e_dim = E_TEST,
                .x_in = x_one,
                .inds = inds_one,
                .w_q = w_gu_q,
                .w_scales = w_gu_s,
                .w_biases = w_gu_b,
                .sg_w_q = sg_w_q,
                .sg_w_scales = sg_w_s,
                .sg_w_biases = sg_w_b,
                .su_w_q = su_w_q,
                .su_w_scales = su_w_s,
                .su_w_biases = su_w_b,
                .g_w_q = g_w_q,
                .g_w_scales = g_w_s,
                .g_w_biases = g_w_b,
                .gate_out = dec.gate_view,
                .act_out = dec.act_view,
            });
            enc.memoryBarrierBuffers();
            _ = try moe_u.encodeMoeUnifiedDecodeS2(ctx.dev, &ctx.pipelines, &enc, .{
                .pack = .oq4e,
                .h_dim = H_DIM,
                .inter = INTER,
                .ns = NS_DIM,
                .e_dim = E_TEST,
                .act_in = dec.act_view,
                .inds = inds_one,
                .scores = scores_one,
                .gate = dec.gate_view,
                .w_q = w_dn_q,
                .w_scales = w_dn_s,
                .w_biases = w_dn_b,
                .sd_w_q = sd_w_q,
                .sd_w_scales = sd_w_s,
                .sd_w_biases = sd_w_b,
                .out = dec.out_view,
            });
            enc.end();
            _ = try cb.commitAndWait();
        }

        try dec.assertUntouched(CANARY_U16, "oq4e_m1_decode_guard");
        try std.testing.expectEqual(scratch_ref_one.hostSlice(u16).?[TOPK * INTER + NS_DIM], dec.gate.payload()[0]);
        gate_all.hostSlice(u16).?[r] = dec.gate.payload()[0];
        try std.testing.expectEqual(@as(usize, 0), countDiffsU16(scratch_ref_one.hostSlice(u16).?[0 .. TOPK * INTER + NS_DIM], dec.act.payload(), "oq4e_m1_act_vs_served"));
        try std.testing.expectEqual(@as(usize, 0), countDiffsU16(out_ref_one.hostSlice(u16).?, dec.out.payload(), "oq4e_m1_out_vs_served"));

        const act_s = dec.act.payload();
        @memcpy(ref_routed_act[r * TOPK * INTER ..][0 .. TOPK * INTER], act_s[0 .. TOPK * INTER]);
        @memcpy(ref_shared_act[r * NS_DIM ..][0..NS_DIM], act_s[TOPK * INTER ..][0..NS_DIM]);
        @memcpy(ref_out[r * H_DIM ..][0..H_DIM], dec.out.payload());
    }

    const oq_stride = TOPK * INTER + NS_DIM + 1;
    const act_cap = MAX_VERIFY_M * oq_stride;
    const act_ver = try Guarded1dBf16.init(&arena, act_cap);
    const out_ver = try GuardedOutBf16.init(&arena, MAX_VERIFY_M, H_DIM);

    // Fail-closed M checks: M = 0, 1, 17 refused before any dispatch (zero writes).
    for ([_]u32{ 0, 1, 17 }) |bad_m| {
        act_ver.poison(CANARY_U16);
        out_ver.poison(CANARY_U16);
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try std.testing.expectError(error.InvalidShape, moe_u.encodeMoeUnifiedVerify(ctx.dev, &ctx.pipelines, &enc, .{
            .pack = .oq4e,
            .m_rows = bad_m,
            .k_dim = K_DIM,
            .h_dim = H_DIM,
            .inter = INTER,
            .ns = NS_DIM,
            .e_dim = E_TEST,
            .x_in = x_all,
            .inds = inds_all,
            .scores = scores_all,
            .w_gu_q = w_gu_q,
            .w_gu_scales = w_gu_s,
            .w_gu_biases = w_gu_b,
            .sg_w_q = sg_w_q,
            .sg_w_scales = sg_w_s,
            .sg_w_biases = sg_w_b,
            .su_w_q = su_w_q,
            .su_w_scales = su_w_s,
            .su_w_biases = su_w_b,
            .g_w_q = g_w_q,
            .g_w_scales = g_w_s,
            .g_w_biases = g_w_b,
            .w_dn_q = w_dn_q,
            .w_dn_scales = w_dn_s,
            .w_dn_biases = w_dn_b,
            .sd_w_q = sd_w_q,
            .sd_w_scales = sd_w_s,
            .sd_w_biases = sd_w_b,
            .act_scratch = try act_ver.slice(act_cap),
            .out = try out_ver.slice(MAX_VERIFY_M),
        }));
        enc.end();
        _ = try cb.commitAndWait();
        try act_ver.assertHeadTail(0, CANARY_U16, "oq4e_bad_m_act");
        try out_ver.assertHeadTail(0, CANARY_U16, "oq4e_bad_m_out");
    }

    const cache_cnt_before_verify = ctx.pipelines.map.count();
    const rt_before_verify = ctx.dev.runtimeCompileCount();
    for ([_]usize{ 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16 }) |m| {
        act_ver.poison(CANARY_U16);
        out_ver.poison(CANARY_U16);

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        _ = try moe_u.encodeMoeUnifiedVerify(ctx.dev, &ctx.pipelines, &enc, .{
            .pack = .oq4e,
            .m_rows = @intCast(m),
            .k_dim = K_DIM,
            .h_dim = H_DIM,
            .inter = INTER,
            .ns = NS_DIM,
            .e_dim = E_TEST,
            .x_in = try x_all.sliceDim0(0, m),
            .inds = try inds_all.sliceDim0(0, m * TOPK),
            .scores = try scores_all.sliceDim0(0, m * TOPK),
            .w_gu_q = w_gu_q,
            .w_gu_scales = w_gu_s,
            .w_gu_biases = w_gu_b,
            .sg_w_q = sg_w_q,
            .sg_w_scales = sg_w_s,
            .sg_w_biases = sg_w_b,
            .su_w_q = su_w_q,
            .su_w_scales = su_w_s,
            .su_w_biases = su_w_b,
            .g_w_q = g_w_q,
            .g_w_scales = g_w_s,
            .g_w_biases = g_w_b,
            .w_dn_q = w_dn_q,
            .w_dn_scales = w_dn_s,
            .w_dn_biases = w_dn_b,
            .sd_w_q = sd_w_q,
            .sd_w_scales = sd_w_s,
            .sd_w_biases = sd_w_b,
            .act_scratch = try act_ver.slice(act_cap),
            .out = try out_ver.slice(m),
        });
        enc.end();
        _ = try cb.commitAndWait();

        try expectAllRowsActEqual(.oq4e, m, ref_routed_act, ref_shared_act, gate_all.hostSlice(u16).?[0..m], act_ver.payload(), INTER, NS_DIM, "oq4e_ver_s1_routed", "oq4e_ver_s1_shared");
        try act_ver.assertHeadTail(m * oq_stride, CANARY_U16, "oq4e_act_guard");
        try std.testing.expectEqual(@as(usize, 0), countDiffsU16(ref_out[0 .. m * H_DIM], out_ver.payload()[0 .. m * H_DIM], "oq4e_ver_s2_out"));
        try out_ver.assertHeadTail(m, CANARY_U16, "oq4e_out_guard");
    }
    try std.testing.expectEqual(cache_cnt_before_verify, ctx.pipelines.map.count());
    try std.testing.expectEqual(rt_before_verify, ctx.dev.runtimeCompileCount());
}

const RoutePattern = enum {
    zero_shared,
    four_shared,
    eight_shared,
    all_equal_7,
    oor_with_inf_nan,
    oor_finite_scores,
};

fn fillRoutePattern(pattern: RoutePattern, inds: []u32, scores: []u16, gate: []u16, seed: u64) void {
    var st = seed;
    for (0..MAX_SLICE_M) |m| {
        for (0..TOPK) |s| {
            const idx = m * TOPK + s;
            inds[idx] = switch (pattern) {
                .zero_shared => @intCast((m * TOPK + s) % E_TEST),
                .four_shared => if (s < 4) @intCast(s * 3 + 1) else @intCast((16 + m * 4 + (s - 4)) % E_TEST),
                .eight_shared => @intCast(s * 3 + 2),
                .all_equal_7 => 7,
                // N5 / B6: Out-of-range expert IDs (both unique & colliding across tokens, including parked followers!)
                // paired with Inf/NaN scores (`oor_with_inf_nan`) OR finite scores (`oor_finite_scores`, testing
                // oQ4e S2 with finite outputs rather than NaN==NaN).
                .oor_with_inf_nan, .oor_finite_scores => if (s == 1)
                    @intCast(E_TEST) // colliding OOR ID across all tokens -> parked follower!
                else if (s == 5)
                    @intCast(E_TEST + 10 + m) // distinct OOR ID per token
                else
                    @intCast((m + s * 3) % E_TEST),
            };
            if (pattern == .oor_with_inf_nan and (s == 1 or s == 5)) {
                scores[idx] = switch ((m + s) % 3) {
                    0 => 0x7F80, // +Inf bf16
                    1 => 0x7FC0, // qNaN bf16
                    else => 0xFF80, // -Inf bf16
                };
            } else {
                const r = splitmix64(&st);
                const w: f32 = 0.05 + (@as(f32, @floatFromInt(r & 0x3FF)) / 1024.0) * 0.25;
                scores[idx] = qs.f32ToBf16(w);
            }
        }
        const rg = splitmix64(&st);
        const gl: f32 = (@as(f32, @floatFromInt(@as(i32, @intCast(rg & 0xFFFF)) - 32768)) / 32768.0) * 2.0;
        gate[m] = qs.f32ToBf16(gl);
    }
}

test "moe unified parity: 0/4/8-shared, overflow, OOR+Inf/NaN (N5), and guard canaries across HINT4L, HINT8, oQ4e" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    if (!isNaxMetal(&ctx)) return error.SkipZigTest;

    var arena = try ctx.createArena(256 * 1024 * 1024);
    defer arena.deinit();

    const x_all = try arena.allocTensor(&.{ MAX_SLICE_M, K_DIM }, .bfloat16);
    const inds_all = try arena.allocTensor(&.{MAX_SLICE_M * TOPK}, .uint32);
    const scores_all = try arena.allocTensor(&.{MAX_SLICE_M * TOPK}, .bfloat16);
    const gate_all = try arena.allocTensor(&.{MAX_SLICE_M}, .bfloat16);

    const h4_w_gu = try arena.allocTensor(&.{ E_TEST, 2 * INTER, K_DIM / 2 }, .uint8);
    const h4_ms_gu = try arena.allocTensor(&.{ E_TEST, 2 * INTER, NB_K }, .uint64);
    const h4_m8_ms_gu = try arena.allocTensor(&.{ E_TEST, 2 * INTER, K_DIM / 16 }, .uint8);
    const h4_ws_gu = try arena.allocTensor(&.{ E_TEST, 2 * INTER, NB_K }, .float32);
    const h4_w_dn = try arena.allocTensor(&.{ E_TEST, H_DIM, INTER / 2 }, .uint8);
    const h4_ms_dn = try arena.allocTensor(&.{ E_TEST, H_DIM, NB_I }, .uint64);
    const h4_m8_ms_dn = try arena.allocTensor(&.{ E_TEST, H_DIM, INTER / 16 }, .uint8);
    const h4_ws_dn = try arena.allocTensor(&.{ E_TEST, H_DIM, NB_I }, .float32);

    const h8_w_gu = try arena.allocTensor(&.{ E_TEST, 2 * INTER, K_DIM }, .int8);
    const h8_ws_gu = try arena.allocTensor(&.{ E_TEST, NB_K, 2 * INTER }, .float32);
    const h8_w_dn = try arena.allocTensor(&.{ E_TEST, H_DIM, INTER }, .int8);
    const h8_ws_dn = try arena.allocTensor(&.{ E_TEST, NB_I, H_DIM }, .float32);
    const w_sgu = try arena.allocTensor(&.{ 2 * NS_DIM, K_DIM }, .int8);
    const ws_sgu = try arena.allocTensor(&.{ NB_K, 2 * NS_DIM }, .float32);
    const w_sdn = try arena.allocTensor(&.{ H_DIM, NS_DIM }, .int8);
    const ws_sdn = try arena.allocTensor(&.{ NB_I, H_DIM }, .float32);

    const oq_w_gu_q = try arena.allocTensor(&.{ E_TEST, 2 * INTER, K_DIM / 8 }, .uint32);
    const oq_w_gu_s = try arena.allocTensor(&.{ E_TEST, 2 * INTER, K_DIM / 64 }, .bfloat16);
    const oq_w_gu_b = try arena.allocTensor(&.{ E_TEST, 2 * INTER, K_DIM / 64 }, .bfloat16);
    const oq_sg_q = try arena.allocTensor(&.{ NS_DIM, K_DIM / 4 }, .uint32);
    const oq_sg_s = try arena.allocTensor(&.{ NS_DIM, K_DIM / 128 }, .bfloat16);
    const oq_sg_b = try arena.allocTensor(&.{ NS_DIM, K_DIM / 128 }, .bfloat16);
    const oq_su_q = try arena.allocTensor(&.{ NS_DIM, K_DIM / 4 }, .uint32);
    const oq_su_s = try arena.allocTensor(&.{ NS_DIM, K_DIM / 128 }, .bfloat16);
    const oq_su_b = try arena.allocTensor(&.{ NS_DIM, K_DIM / 128 }, .bfloat16);
    const oq_w_dn_q = try arena.allocTensor(&.{ E_TEST, H_DIM, INTER / 8 }, .uint32);
    const oq_w_dn_s = try arena.allocTensor(&.{ E_TEST, H_DIM, INTER / 64 }, .bfloat16);
    const oq_w_dn_b = try arena.allocTensor(&.{ E_TEST, H_DIM, INTER / 64 }, .bfloat16);
    const oq_sd_q = try arena.allocTensor(&.{ H_DIM, NS_DIM / 4 }, .uint32);
    const oq_sd_s = try arena.allocTensor(&.{ H_DIM, NS_DIM / 128 }, .bfloat16);
    const oq_sd_b = try arena.allocTensor(&.{ H_DIM, NS_DIM / 128 }, .bfloat16);
    const oq_g_q = try arena.allocTensor(&.{ 1, K_DIM / 4 }, .uint32);
    const oq_g_s = try arena.allocTensor(&.{ 1, K_DIM / 64 }, .bfloat16);
    const oq_g_b = try arena.allocTensor(&.{ 1, K_DIM / 64 }, .bfloat16);

    fillBf16(x_all.hostSlice(u16).?, 0xD401, 0.5);
    fillU8(h4_w_gu.hostSlice(u8).?, 0xD402);
    fillU64(h4_ms_gu.hostSlice(u64).?, 0xD403);
    fillU8(h4_m8_ms_gu.hostSlice(u8).?, 0xD422);
    fillF32(h4_ws_gu.hostSlice(f32).?, 0xD404, 0.01);
    fillU8(h4_w_dn.hostSlice(u8).?, 0xD405);
    fillU64(h4_ms_dn.hostSlice(u64).?, 0xD406);
    fillU8(h4_m8_ms_dn.hostSlice(u8).?, 0xD423);
    fillF32(h4_ws_dn.hostSlice(f32).?, 0xD407, 0.01);
    fillI8(h8_w_gu.hostSlice(i8).?, 0xD408);
    fillF32(h8_ws_gu.hostSlice(f32).?, 0xD409, 0.01);
    fillI8(h8_w_dn.hostSlice(i8).?, 0xD40A);
    fillF32(h8_ws_dn.hostSlice(f32).?, 0xD40B, 0.01);
    fillI8(w_sgu.hostSlice(i8).?, 0xD40C);
    fillF32(ws_sgu.hostSlice(f32).?, 0xD40D, 0.01);
    fillI8(w_sdn.hostSlice(i8).?, 0xD40E);
    fillF32(ws_sdn.hostSlice(f32).?, 0xD40F, 0.01);
    fillU32(oq_w_gu_q.hostSlice(u32).?, 0xD410);
    fillBf16(oq_w_gu_s.hostSlice(u16).?, 0xD411, 0.02);
    fillBf16(oq_w_gu_b.hostSlice(u16).?, 0xD412, 0.02);
    fillU32(oq_sg_q.hostSlice(u32).?, 0xD413);
    fillBf16(oq_sg_s.hostSlice(u16).?, 0xD414, 0.01);
    fillBf16(oq_sg_b.hostSlice(u16).?, 0xD415, 0.01);
    fillU32(oq_su_q.hostSlice(u32).?, 0xD416);
    fillBf16(oq_su_s.hostSlice(u16).?, 0xD417, 0.01);
    fillBf16(oq_su_b.hostSlice(u16).?, 0xD418, 0.01);
    fillU32(oq_w_dn_q.hostSlice(u32).?, 0xD419);
    fillBf16(oq_w_dn_s.hostSlice(u16).?, 0xD41A, 0.02);
    fillBf16(oq_w_dn_b.hostSlice(u16).?, 0xD41B, 0.02);
    fillU32(oq_sd_q.hostSlice(u32).?, 0xD41C);
    fillBf16(oq_sd_s.hostSlice(u16).?, 0xD41D, 0.01);
    fillBf16(oq_sd_b.hostSlice(u16).?, 0xD41E, 0.01);
    fillU32(oq_g_q.hostSlice(u32).?, 0xD41F);
    fillBf16(oq_g_s.hostSlice(u16).?, 0xD420, 0.01);
    fillBf16(oq_g_b.hostSlice(u16).?, 0xD421, 0.01);

    const x_one = try arena.allocTensor(&.{ 1, K_DIM }, .bfloat16);
    const inds_one = try arena.allocTensor(&.{TOPK}, .uint32);
    const scores_one = try arena.allocTensor(&.{TOPK}, .bfloat16);
    const dec = try GuardedDecodeBufs.init(&arena, INTER, NS_DIM, H_DIM);
    // B5 served reference scratch buffers for oQ4e (HINT4L verified via N4 SHA-256 fixtures).
    const scratch_oq_ref = try arena.allocTensor(&.{ 1, TOPK * INTER + NS_DIM + 1 }, .bfloat16);
    const out_oq_ref = try arena.allocTensor(&.{ 1, H_DIM }, .bfloat16);

    const scratch = try GuardedVerifyScratch.init(&arena, INTER, NS_DIM);
    const act_cap = MAX_SLICE_M * (TOPK * INTER + NS_DIM + 1);
    const act_ver = try Guarded1dBf16.init(&arena, act_cap);
    const out_ver = try GuardedOutBf16.init(&arena, MAX_SLICE_M, H_DIM);

    const ref_routed_act = try std.testing.allocator.alloc(u16, MAX_SLICE_M * TOPK * INTER);
    defer std.testing.allocator.free(ref_routed_act);
    const ref_shared_act = try std.testing.allocator.alloc(u16, MAX_SLICE_M * NS_DIM);
    defer std.testing.allocator.free(ref_shared_act);
    const ref_gate = try std.testing.allocator.alloc(u16, MAX_SLICE_M);
    defer std.testing.allocator.free(ref_gate);
    const ref_out = try std.testing.allocator.alloc(u16, MAX_SLICE_M * H_DIM);
    defer std.testing.allocator.free(ref_out);

    const patterns = [_]RoutePattern{ .all_equal_7, .zero_shared, .four_shared, .eight_shared, .oor_with_inf_nan, .oor_finite_scores };
    const packs = [_]moe_u.Pack{ .hint4l, .hint4v2_s16d16, .hint8, .oq4e };

    for (patterns, 0..) |pat, pi| {
        fillRoutePattern(pat, inds_all.hostSlice(u32).?, scores_all.hostSlice(u16).?, gate_all.hostSlice(u16).?, 0xE500 + @as(u64, pi));
        const is_oor_pat = (pat == .oor_with_inf_nan or pat == .oor_finite_scores);

        for (packs) |pk| {
            var h4_pat_stream: n4.Stream = .{};
            for (0..MAX_SLICE_M) |r| {
                @memcpy(x_one.hostSlice(u16).?, x_all.hostSlice(u16).?[r * K_DIM ..][0..K_DIM]);
                @memcpy(inds_one.hostSlice(u32).?, inds_all.hostSlice(u32).?[r * TOPK ..][0..TOPK]);
                @memcpy(scores_one.hostSlice(u16).?, scores_all.hostSlice(u16).?[r * TOPK ..][0..TOPK]);
                dec.poison(CANARY_U16);
                dec.gate.payload()[0] = gate_all.hostSlice(u16).?[r];

                // B5: Run live served oQ4e M=1 reference per row (HINT4L verified via N4 SHA-256 fixtures).
                if (pk == .oq4e) {
                    @memset(scratch_oq_ref.hostSlice(u16).?, 0);
                    var cb_ref = try ctx.beginCommandBuffer(true);
                    var enc_ref = try cb_ref.beginCompute();
                    _ = try bf16_md.encodeGateUp(ctx.dev, &ctx.pipelines, &enc_ref, .{
                        .x_in = x_one,
                        .rhs = inds_one,
                        .routed_gu = .{ .w_q = oq_w_gu_q, .scales = oq_w_gu_s, .biases = oq_w_gu_b },
                        .shared = .{ .folded_q8g128_gate_q8g64 = .{
                            .shared_gate = .{ .w_q = oq_sg_q, .scales = oq_sg_s, .biases = oq_sg_b },
                            .shared_up = .{ .w_q = oq_su_q, .scales = oq_su_s, .biases = oq_su_b },
                            .shared_expert_gate = .{ .w_q = oq_g_q, .scales = oq_g_s, .biases = oq_g_b },
                        } },
                        .y_out = scratch_oq_ref,
                        .num_experts = E_TEST,
                        .ni_dim = INTER,
                        .ns_dim = NS_DIM,
                        .topk = TOPK,
                    });
                    enc_ref.memoryBarrierBuffers();
                    _ = try bf16_md.encodeDownCombine(ctx.dev, &ctx.pipelines, &enc_ref, .{
                        .x_in = scratch_oq_ref,
                        .rhs = inds_one,
                        .scores = scores_one,
                        .routed_dn = .{ .w_q = oq_w_dn_q, .scales = oq_w_dn_s, .biases = oq_w_dn_b },
                        .shared = .{ .folded_q8g128 = .{ .w_q = oq_sd_q, .scales = oq_sd_s, .biases = oq_sd_b } },
                        .y_out = out_oq_ref,
                        .num_experts = E_TEST,
                        .ni_dim = INTER,
                        .ns_dim = NS_DIM,
                        .topk = TOPK,
                    });
                    enc_ref.end();
                    _ = try cb_ref.commitAndWait();
                }

                // Unified M=1 Decode (note: HINT8 routed reference is the external qwen4 gate).
                @memset(dec.act.payload(), 0);
                var cb = try ctx.beginCommandBuffer(true);
                var enc = try cb.beginCompute();
                switch (pk) {
                    .hint4l, .hint4v2_s16d16 => {
                        _ = try moe_u.encodeMoeUnifiedDecodeS1(ctx.dev, &ctx.pipelines, &enc, .{
                            .pack = pk,
                            .k_dim = K_DIM,
                            .inter = INTER,
                            .ns = NS_DIM,
                            .e_dim = E_TEST,
                            .x_in = x_one,
                            .inds = inds_one,
                            .w_q = h4_w_gu,
                            .w_ms = if (isHint4M8(pk)) h4_m8_ms_gu else h4_ms_gu,
                            .w_s = h4_ws_gu,
                            .w_sgu = w_sgu,
                            .ws_sgu = ws_sgu,
                            .sw_scratch_f32 = dec.sw_view,
                            .act_out = dec.act_view,
                        });
                        enc.memoryBarrierBuffers();
                        _ = try moe_u.encodeMoeUnifiedDecodeS2(ctx.dev, &ctx.pipelines, &enc, .{
                            .pack = pk,
                            .h_dim = H_DIM,
                            .inter = INTER,
                            .ns = NS_DIM,
                            .e_dim = E_TEST,
                            .act_in = dec.act_view,
                            .inds = inds_one,
                            .scores = scores_one,
                            .gate = dec.gate_view,
                            .w_q = h4_w_dn,
                            .w_ms = if (isHint4M8(pk)) h4_m8_ms_dn else h4_ms_dn,
                            .w_s = h4_ws_dn,
                            .w_sdn = w_sdn,
                            .ws_sdn = ws_sdn,
                            .out = dec.out_view,
                        });
                    },
                    .hint8 => {
                        _ = try moe_u.encodeMoeUnifiedDecodeS1(ctx.dev, &ctx.pipelines, &enc, .{
                            .pack = .hint8,
                            .k_dim = K_DIM,
                            .inter = INTER,
                            .ns = NS_DIM,
                            .e_dim = E_TEST,
                            .x_in = x_one,
                            .inds = inds_one,
                            .w_q = h8_w_gu,
                            .w_s = h8_ws_gu,
                            .w_sgu = w_sgu,
                            .ws_sgu = ws_sgu,
                            .sw_scratch_f32 = dec.sw_view,
                            .act_out = dec.act_view,
                        });
                        enc.memoryBarrierBuffers();
                        _ = try moe_u.encodeMoeUnifiedDecodeS2(ctx.dev, &ctx.pipelines, &enc, .{
                            .pack = .hint8,
                            .h_dim = H_DIM,
                            .inter = INTER,
                            .ns = NS_DIM,
                            .e_dim = E_TEST,
                            .act_in = dec.act_view,
                            .inds = inds_one,
                            .scores = scores_one,
                            .gate = dec.gate_view,
                            .w_q = h8_w_dn,
                            .w_s = h8_ws_dn,
                            .w_sdn = w_sdn,
                            .ws_sdn = ws_sdn,
                            .out = dec.out_view,
                        });
                    },
                    .oq4e => {
                        _ = try moe_u.encodeMoeUnifiedDecodeS1(ctx.dev, &ctx.pipelines, &enc, .{
                            .pack = .oq4e,
                            .k_dim = K_DIM,
                            .inter = INTER,
                            .ns = NS_DIM,
                            .e_dim = E_TEST,
                            .x_in = x_one,
                            .inds = inds_one,
                            .w_q = oq_w_gu_q,
                            .w_scales = oq_w_gu_s,
                            .w_biases = oq_w_gu_b,
                            .sg_w_q = oq_sg_q,
                            .sg_w_scales = oq_sg_s,
                            .sg_w_biases = oq_sg_b,
                            .su_w_q = oq_su_q,
                            .su_w_scales = oq_su_s,
                            .su_w_biases = oq_su_b,
                            .g_w_q = oq_g_q,
                            .g_w_scales = oq_g_s,
                            .g_w_biases = oq_g_b,
                            .gate_out = dec.gate_view,
                            .act_out = dec.act_view,
                        });
                        enc.memoryBarrierBuffers();
                        _ = try moe_u.encodeMoeUnifiedDecodeS2(ctx.dev, &ctx.pipelines, &enc, .{
                            .pack = .oq4e,
                            .h_dim = H_DIM,
                            .inter = INTER,
                            .ns = NS_DIM,
                            .e_dim = E_TEST,
                            .act_in = dec.act_view,
                            .inds = inds_one,
                            .scores = scores_one,
                            .gate = dec.gate_view,
                            .w_q = oq_w_dn_q,
                            .w_scales = oq_w_dn_s,
                            .w_biases = oq_w_dn_b,
                            .sd_w_q = oq_sd_q,
                            .sd_w_scales = oq_sd_s,
                            .sd_w_biases = oq_sd_b,
                            .out = dec.out_view,
                        });
                    },
                    .hint2v2_g8m5, .hint3v2_s16d16, .hint5v2_s16d16, .hint6v2_s16d16 => unreachable,
                }
                enc.end();
                _ = try cb.commitAndWait();

                try dec.assertUntouched(CANARY_U16, "matrix_m1_decode_guard");

                // B5 + N14: Assert Unified M=1 matches served HINT4L / oQ4e M=1 (including in-range routed S1
                // slots on OOR patterns), and store served as Verify reference!
                const act_s = dec.act.payload();
                const out_s = dec.out.payload();
                if (pk == .hint4l) {
                    if (!is_oor_pat) {
                        h4_pat_stream.updateSlice(u16, act_s[0 .. TOPK * INTER]);
                    } else {
                        for (0..TOPK) |s| {
                            if (inds_one.hostSlice(u32).?[s] < E_TEST) {
                                h4_pat_stream.updateSlice(u16, act_s[s * INTER ..][0..INTER]);
                            }
                        }
                    }
                    h4_pat_stream.updateSlice(u16, act_s[TOPK * INTER ..][0..NS_DIM]);
                    h4_pat_stream.updateSlice(u16, out_s);
                    @memcpy(ref_routed_act[r * TOPK * INTER ..][0 .. TOPK * INTER], act_s[0 .. TOPK * INTER]);
                    @memcpy(ref_shared_act[r * NS_DIM ..][0..NS_DIM], act_s[TOPK * INTER ..][0..NS_DIM]);
                    ref_gate[r] = dec.gate.payload()[0];
                    @memcpy(ref_out[r * H_DIM ..][0..H_DIM], out_s);
                } else if (pk == .oq4e) {
                    const oq_as = scratch_oq_ref.hostSlice(u16).?;
                    try std.testing.expectEqual(oq_as[TOPK * INTER + NS_DIM], dec.gate.payload()[0]);
                    if (!is_oor_pat) {
                        try std.testing.expectEqual(@as(usize, 0), countDiffsU16(oq_as[0 .. TOPK * INTER], act_s[0 .. TOPK * INTER], "b5_matrix_oq4e_m1_s1_routed_vs_served"));
                    } else {
                        try expectInRangeRoutedActEqual(inds_one.hostSlice(u32).?, oq_as[0 .. TOPK * INTER], act_s[0 .. TOPK * INTER], 1, INTER, TOPK * INTER, E_TEST, "n14_matrix_oq4e_m1_oor_inrange_s1");
                    }
                    try std.testing.expectEqual(@as(usize, 0), countDiffsU16(oq_as[TOPK * INTER ..][0..NS_DIM], act_s[TOPK * INTER ..][0..NS_DIM], "b5_matrix_oq4e_m1_s1_shared_vs_served"));
                    try std.testing.expectEqual(@as(usize, 0), countDiffsU16(out_oq_ref.hostSlice(u16).?, out_s, "b5_matrix_oq4e_m1_out_vs_served"));
                    @memcpy(ref_routed_act[r * TOPK * INTER ..][0 .. TOPK * INTER], act_s[0 .. TOPK * INTER]);
                    @memcpy(ref_shared_act[r * NS_DIM ..][0..NS_DIM], oq_as[TOPK * INTER ..][0..NS_DIM]);
                    ref_gate[r] = oq_as[TOPK * INTER + NS_DIM];
                    @memcpy(ref_out[r * H_DIM ..][0..H_DIM], out_oq_ref.hostSlice(u16).?);
                } else {
                    @memcpy(ref_routed_act[r * TOPK * INTER ..][0 .. TOPK * INTER], act_s[0 .. TOPK * INTER]);
                    @memcpy(ref_shared_act[r * NS_DIM ..][0..NS_DIM], act_s[TOPK * INTER ..][0..NS_DIM]);
                    ref_gate[r] = dec.gate.payload()[0];
                    @memcpy(ref_out[r * H_DIM ..][0..H_DIM], out_s);
                }
            }
            if (pk == .hint4l) {
                try n4.expectHexKeyFmt("moe_h4_matrix_{s}", .{@tagName(pat)}, h4_pat_stream.finalHex());
            }

            const ms: []const usize = if (is_oor_pat) &[_]usize{ 2, 4, 8 } else &[_]usize{ 2, 3, 4, 5, 6, 7, 8 };
            for (ms) |m| {
                const SENTINEL: u16 = 0xBEEF;
                const row_stride: usize = TOPK * INTER + NS_DIM + @as(usize, if (pk == .oq4e) 1 else 0);
                scratch.poison();
                act_ver.poison(SENTINEL);
                out_ver.poison(SENTINEL);

                var cb = try ctx.beginCommandBuffer(true);
                var enc = try cb.beginCompute();
                _ = try moe_u.encodeMoeUnifiedVerify(ctx.dev, &ctx.pipelines, &enc, .{
                    .pack = pk,
                    .m_rows = @intCast(m),
                    .k_dim = K_DIM,
                    .h_dim = H_DIM,
                    .inter = INTER,
                    .ns = NS_DIM,
                    .e_dim = E_TEST,
                    .x_in = try x_all.sliceDim0(0, m),
                    .inds = try inds_all.sliceDim0(0, m * TOPK),
                    .scores = try scores_all.sliceDim0(0, m * TOPK),
                    .gate = if (pk == .oq4e) null else try gate_all.sliceDim0(0, m),
                    .w_gu_q = switch (pk) {
                        .hint4l, .hint4v2_s16d16 => h4_w_gu,
                        .hint8 => h8_w_gu,
                        .oq4e => oq_w_gu_q,
                        .hint2v2_g8m5, .hint3v2_s16d16, .hint5v2_s16d16, .hint6v2_s16d16 => unreachable,
                    },
                    .w_gu_ms = if (isHint4(pk)) (if (isHint4M8(pk)) h4_m8_ms_gu else h4_ms_gu) else null,
                    .w_gu_s = switch (pk) {
                        .hint4l, .hint4v2_s16d16 => h4_ws_gu,
                        .hint8 => h8_ws_gu,
                        .oq4e => null,
                        .hint2v2_g8m5, .hint3v2_s16d16, .hint5v2_s16d16, .hint6v2_s16d16 => unreachable,
                    },
                    .w_gu_scales = if (pk == .oq4e) oq_w_gu_s else null,
                    .w_gu_biases = if (pk == .oq4e) oq_w_gu_b else null,
                    .w_sgu = if (pk != .oq4e) w_sgu else null,
                    .ws_sgu = if (pk != .oq4e) ws_sgu else null,
                    .sg_w_q = if (pk == .oq4e) oq_sg_q else null,
                    .sg_w_scales = if (pk == .oq4e) oq_sg_s else null,
                    .sg_w_biases = if (pk == .oq4e) oq_sg_b else null,
                    .su_w_q = if (pk == .oq4e) oq_su_q else null,
                    .su_w_scales = if (pk == .oq4e) oq_su_s else null,
                    .su_w_biases = if (pk == .oq4e) oq_su_b else null,
                    .g_w_q = if (pk == .oq4e) oq_g_q else null,
                    .g_w_scales = if (pk == .oq4e) oq_g_s else null,
                    .g_w_biases = if (pk == .oq4e) oq_g_b else null,
                    .w_dn_q = switch (pk) {
                        .hint4l, .hint4v2_s16d16 => h4_w_dn,
                        .hint8 => h8_w_dn,
                        .oq4e => oq_w_dn_q,
                        .hint2v2_g8m5, .hint3v2_s16d16, .hint5v2_s16d16, .hint6v2_s16d16 => unreachable,
                    },
                    .w_dn_ms = if (isHint4(pk)) (if (isHint4M8(pk)) h4_m8_ms_dn else h4_ms_dn) else null,
                    .w_dn_s = switch (pk) {
                        .hint4l, .hint4v2_s16d16 => h4_ws_dn,
                        .hint8 => h8_ws_dn,
                        .oq4e => null,
                        .hint2v2_g8m5, .hint3v2_s16d16, .hint5v2_s16d16, .hint6v2_s16d16 => unreachable,
                    },
                    .w_dn_scales = if (pk == .oq4e) oq_w_dn_s else null,
                    .w_dn_biases = if (pk == .oq4e) oq_w_dn_b else null,
                    .w_sdn = if (pk != .oq4e) w_sdn else null,
                    .ws_sdn = if (pk != .oq4e) ws_sdn else null,
                    .sd_w_q = if (pk == .oq4e) oq_sd_q else null,
                    .sd_w_scales = if (pk == .oq4e) oq_sd_s else null,
                    .sd_w_biases = if (pk == .oq4e) oq_sd_b else null,
                    .sw_scratch_f32 = if (pk != .oq4e) scratch.sw_ver else null,
                    .act_scratch = try act_ver.slice(m * row_stride),
                    .out = try out_ver.slice(m),
                });
                enc.end();
                _ = try cb.commitAndWait();

                try scratch.assertHeadTail(if (pk == .oq4e) 0 else m * (TOPK * INTER + NS_DIM), "matrix_verify_scratch");

                const av = act_ver.payload();
                const ov = out_ver.payload();
                const fused_mid = moe_u.useFusedMidS2(pk, null, @intCast(m), INTER, NS_DIM);
                if (fused_mid) {
                    try act_ver.assertHeadTail(0, SENTINEL, "matrix_fused_act_untouched");
                } else if (!is_oor_pat) {
                    try expectAllRowsActEqual(pk, m, ref_routed_act, ref_shared_act, if (pk == .oq4e) ref_gate[0..m] else null, av, INTER, NS_DIM, "matrix_s1_routed", "matrix_s1_shared");
                } else {
                    // N14: Even with OOR slots, every in-range routed slot's S1 act MUST match bit-for-bit!
                    const got_row_stride: usize = if (pk == .oq4e) row_stride else TOPK * INTER;
                    try expectInRangeRoutedActEqual(inds_all.hostSlice(u32).?[0 .. m * TOPK], ref_routed_act[0 .. m * TOPK * INTER], av, m, INTER, got_row_stride, E_TEST, "n14_matrix_oor_inrange_s1");
                    if (pk == .oq4e) {
                        for (0..m) |r| {
                            try std.testing.expectEqual(@as(usize, 0), countDiffsU16(ref_shared_act[r * NS_DIM ..][0..NS_DIM], av[r * row_stride + TOPK * INTER ..][0..NS_DIM], "matrix_s1_shared"));
                            try std.testing.expectEqual(ref_gate[r], av[r * row_stride + TOPK * INTER + NS_DIM]);
                        }
                    } else {
                        try std.testing.expectEqual(@as(usize, 0), countDiffsU16(ref_shared_act[0 .. m * NS_DIM], av[m * TOPK * INTER ..][0 .. m * NS_DIM], "matrix_s1_shared"));
                    }
                }
                try std.testing.expectEqual(@as(usize, 0), countDiffsU16(ref_out[0 .. m * H_DIM], ov[0 .. m * H_DIM], "matrix_s2_out"));
                // N5 / B6:
                // - `oor_with_inf_nan`: HINT8/HINT4L skip fma on OOR+Inf/NaN and stay finite.
                // - `oor_finite_scores`: ALL 3 packs INCLUDING oQ4e produce finite, non-trivial outputs
                //   (proving oQ4e S2 with `part=0 * finite_score` matches served on real values, not NaN==NaN!).
                if ((pat == .oor_with_inf_nan and pk != .oq4e) or pat == .oor_finite_scores) {
                    var nonzero: usize = 0;
                    for (ov[0 .. m * H_DIM]) |bval| {
                        const fv = qs.bf16ToF32(bval);
                        try std.testing.expect(std.math.isFinite(fv));
                        if (fv != 0.0) nonzero += 1;
                    }
                    if (pat == .oor_finite_scores) {
                        try std.testing.expect(nonzero > (m * H_DIM) / 2);
                    }
                }
                if (!fused_mid) try act_ver.assertHeadTail(m * row_stride, SENTINEL, "matrix_act_guard");
                try out_ver.assertHeadTail(m, SENTINEL, "matrix_out_guard");
            }
        }
    }
}

fn wholeStepTestArenaBytes(packs: []const moe_u.Pack, e_dim: usize, inter: usize, h_dim: usize, k_dim: usize) usize {
    var total: usize = 64 * 1024 * 1024;
    for (packs) |pk| {
        const gu_row: usize = if (moe_u.packHintFormat(pk)) |fmt|
            fmt.weightBytesPerRow(@intCast(k_dim))
        else switch (pk) {
            .hint8 => k_dim,
            .oq4e => k_dim / 2,
            .hint4l, .hint2v2_g8m5, .hint3v2_s16d16, .hint4v2_s16d16, .hint5v2_s16d16, .hint6v2_s16d16 => unreachable,
        };
        const dn_row: usize = if (moe_u.packHintFormat(pk)) |fmt|
            fmt.weightBytesPerRow(@intCast(inter))
        else switch (pk) {
            .hint8 => inter,
            .oq4e => inter / 2,
            .hint4l, .hint2v2_g8m5, .hint3v2_s16d16, .hint4v2_s16d16, .hint5v2_s16d16, .hint6v2_s16d16 => unreachable,
        };
        const meta: usize = e_dim * (2 * inter * (k_dim / 256) + h_dim * (inter / 256)) * 32;
        total += e_dim * (2 * inter * gu_row + h_dim * dn_row) + meta;
    }
    return std.mem.alignForward(usize, total, 16 * 1024 * 1024);
}

test "moe unified parity: ns != inter (inter=512, ns=256) 0-ULP across HINT8, HINT4L, HINT2v2, HINT3v2, HINT4v2, HINT5v2, HINT6v2, oQ4e (N8)" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    if (!isNaxMetal(&ctx)) return error.SkipZigTest;

    const INTER_T: usize = 512;
    const NS_T: usize = 256;
    const NB_S_T: usize = NS_T / 256;
    const M_MAX_T: usize = 12;
    const packs = [_]moe_u.Pack{ .hint8, .hint4l, .hint2v2_g8m5, .hint3v2_s16d16, .hint4v2_s16d16, .hint5v2_s16d16, .hint6v2_s16d16, .oq4e };

    var arena = try ctx.createArena(wholeStepTestArenaBytes(&packs, E_TEST, INTER_T, H_DIM, K_DIM));
    defer arena.deinit();

    const x_all = try arena.allocTensor(&.{ M_MAX_T, K_DIM }, .bfloat16);
    const inds_all = try arena.allocTensor(&.{M_MAX_T * TOPK}, .uint32);
    const scores_all = try arena.allocTensor(&.{M_MAX_T * TOPK}, .bfloat16);
    const gate_all = try arena.allocTensor(&.{M_MAX_T}, .bfloat16);

    const h3_w_gu = try arena.allocTensor(&.{ E_TEST, 2 * INTER_T, @intCast(nax_int8.HintPromptFormat.hint3v2_s16d16.weightBytesPerRow(K_DIM)) }, .uint8);
    const h3_w_dn = try arena.allocTensor(&.{ E_TEST, H_DIM, @intCast(nax_int8.HintPromptFormat.hint3v2_s16d16.weightBytesPerRow(INTER_T)) }, .uint8);
    const h4_w_gu = try arena.allocTensor(&.{ E_TEST, 2 * INTER_T, @intCast(nax_int8.HintPromptFormat.hint4v2_s16d16.weightBytesPerRow(K_DIM)) }, .uint8);
    const h5_w_gu = try arena.allocTensor(&.{ E_TEST, 2 * INTER_T, @intCast(nax_int8.HintPromptFormat.hint5v2_s16d16.weightBytesPerRow(K_DIM)) }, .uint8);
    const h6_w_gu = try arena.allocTensor(&.{ E_TEST, 2 * INTER_T, @intCast(nax_int8.HintPromptFormat.hint6v2_s16d16.weightBytesPerRow(K_DIM)) }, .uint8);
    const h4_ms_gu = try arena.allocTensor(&.{ E_TEST, 2 * INTER_T, NB_K }, .uint64);
    const h4_m8_ms_gu = try arena.allocTensor(&.{ E_TEST, 2 * INTER_T, K_DIM / 16 }, .uint8);
    const h4_ws_gu = try arena.allocTensor(&.{ E_TEST, 2 * INTER_T, NB_K }, .float32);
    const h4_w_dn = try arena.allocTensor(&.{ E_TEST, H_DIM, @intCast(nax_int8.HintPromptFormat.hint4v2_s16d16.weightBytesPerRow(INTER_T)) }, .uint8);
    const h5_w_dn = try arena.allocTensor(&.{ E_TEST, H_DIM, @intCast(nax_int8.HintPromptFormat.hint5v2_s16d16.weightBytesPerRow(INTER_T)) }, .uint8);
    const h6_w_dn = try arena.allocTensor(&.{ E_TEST, H_DIM, @intCast(nax_int8.HintPromptFormat.hint6v2_s16d16.weightBytesPerRow(INTER_T)) }, .uint8);
    const h4_ms_dn = try arena.allocTensor(&.{ E_TEST, H_DIM, NB_I }, .uint64);
    const h4_m8_ms_dn = try arena.allocTensor(&.{ E_TEST, H_DIM, INTER_T / 16 }, .uint8);
    const h4_ws_dn = try arena.allocTensor(&.{ E_TEST, H_DIM, NB_I }, .float32);
    const h2_w_gu = try arena.allocTensor(&.{ E_TEST, 2 * INTER_T, K_DIM / 4 }, .uint8);
    const h2_ms_gu = try arena.allocTensor(&.{ E_TEST, 2 * INTER_T, NB_K * 20 }, .uint8);
    const h2_w_dn = try arena.allocTensor(&.{ E_TEST, H_DIM, INTER_T / 4 }, .uint8);
    const h2_ms_dn = try arena.allocTensor(&.{ E_TEST, H_DIM, NB_I * 20 }, .uint8);

    const h8_w_gu = try arena.allocTensor(&.{ E_TEST, 2 * INTER_T, K_DIM }, .int8);
    const h8_ws_gu = try arena.allocTensor(&.{ E_TEST, NB_K, 2 * INTER_T }, .float32);
    const h8_w_dn = try arena.allocTensor(&.{ E_TEST, H_DIM, INTER_T }, .int8);
    const h8_ws_dn = try arena.allocTensor(&.{ E_TEST, NB_I, H_DIM }, .float32);
    const w_sgu = try arena.allocTensor(&.{ 2 * NS_T, K_DIM }, .int8);
    const ws_sgu = try arena.allocTensor(&.{ NB_K, 2 * NS_T }, .float32);
    const w_sdn = try arena.allocTensor(&.{ H_DIM, NS_T }, .int8);
    const ws_sdn = try arena.allocTensor(&.{ NB_S_T, H_DIM }, .float32);

    const oq_w_gu_q = try arena.allocTensor(&.{ E_TEST, 2 * INTER_T, K_DIM / 8 }, .uint32);
    const oq_w_gu_s = try arena.allocTensor(&.{ E_TEST, 2 * INTER_T, K_DIM / 64 }, .bfloat16);
    const oq_w_gu_b = try arena.allocTensor(&.{ E_TEST, 2 * INTER_T, K_DIM / 64 }, .bfloat16);
    const oq_sg_q = try arena.allocTensor(&.{ NS_T, K_DIM / 4 }, .uint32);
    const oq_sg_s = try arena.allocTensor(&.{ NS_T, K_DIM / 128 }, .bfloat16);
    const oq_sg_b = try arena.allocTensor(&.{ NS_T, K_DIM / 128 }, .bfloat16);
    const oq_su_q = try arena.allocTensor(&.{ NS_T, K_DIM / 4 }, .uint32);
    const oq_su_s = try arena.allocTensor(&.{ NS_T, K_DIM / 128 }, .bfloat16);
    const oq_su_b = try arena.allocTensor(&.{ NS_T, K_DIM / 128 }, .bfloat16);
    const oq_w_dn_q = try arena.allocTensor(&.{ E_TEST, H_DIM, INTER_T / 8 }, .uint32);
    const oq_w_dn_s = try arena.allocTensor(&.{ E_TEST, H_DIM, INTER_T / 64 }, .bfloat16);
    const oq_w_dn_b = try arena.allocTensor(&.{ E_TEST, H_DIM, INTER_T / 64 }, .bfloat16);
    const oq_sd_q = try arena.allocTensor(&.{ H_DIM, NS_T / 4 }, .uint32);
    const oq_sd_s = try arena.allocTensor(&.{ H_DIM, NS_T / 128 }, .bfloat16);
    const oq_sd_b = try arena.allocTensor(&.{ H_DIM, NS_T / 128 }, .bfloat16);
    const oq_g_q = try arena.allocTensor(&.{ 1, K_DIM / 4 }, .uint32);
    const oq_g_s = try arena.allocTensor(&.{ 1, K_DIM / 64 }, .bfloat16);
    const oq_g_b = try arena.allocTensor(&.{ 1, K_DIM / 64 }, .bfloat16);

    fillBf16(x_all.hostSlice(u16).?, 0xF101, 0.5);
    fillCollidingRoutes(inds_all.hostSlice(u32).?, scores_all.hostSlice(u16).?, gate_all.hostSlice(u16).?, M_MAX_T, 0xF102);
    fillU8(h4_w_gu.hostSlice(u8).?, 0xF103);
    fillU8(h5_w_gu.hostSlice(u8).?, 0xF153);
    fillU8(h6_w_gu.hostSlice(u8).?, 0xF163);
    fillU8(h3_w_gu.hostSlice(u8).?, 0xF133);
    fillU64(h4_ms_gu.hostSlice(u64).?, 0xF104);
    fillU8(h4_m8_ms_gu.hostSlice(u8).?, 0xF123);
    fillF32(h4_ws_gu.hostSlice(f32).?, 0xF105, 0.01);
    fillU8(h4_w_dn.hostSlice(u8).?, 0xF106);
    fillU8(h5_w_dn.hostSlice(u8).?, 0xF156);
    fillU8(h6_w_dn.hostSlice(u8).?, 0xF166);
    fillU8(h3_w_dn.hostSlice(u8).?, 0xF136);
    fillU64(h4_ms_dn.hostSlice(u64).?, 0xF107);
    fillU8(h4_m8_ms_dn.hostSlice(u8).?, 0xF124);
    fillF32(h4_ws_dn.hostSlice(f32).?, 0xF108, 0.01);
    fillU8(h2_w_gu.hostSlice(u8).?, 0xF125);
    fillU8(h2_ms_gu.hostSlice(u8).?, 0xF126);
    fillU8(h2_w_dn.hostSlice(u8).?, 0xF127);
    fillU8(h2_ms_dn.hostSlice(u8).?, 0xF128);
    fillI8(h8_w_gu.hostSlice(i8).?, 0xF109);
    fillF32(h8_ws_gu.hostSlice(f32).?, 0xF10A, 0.01);
    fillI8(h8_w_dn.hostSlice(i8).?, 0xF10B);
    fillF32(h8_ws_dn.hostSlice(f32).?, 0xF10C, 0.01);
    fillI8(w_sgu.hostSlice(i8).?, 0xF10D);
    fillF32(ws_sgu.hostSlice(f32).?, 0xF10E, 0.01);
    fillI8(w_sdn.hostSlice(i8).?, 0xF10F);
    fillF32(ws_sdn.hostSlice(f32).?, 0xF110, 0.01);
    fillU32(oq_w_gu_q.hostSlice(u32).?, 0xF111);
    fillBf16(oq_w_gu_s.hostSlice(u16).?, 0xF112, 0.02);
    fillBf16(oq_w_gu_b.hostSlice(u16).?, 0xF113, 0.02);
    fillU32(oq_sg_q.hostSlice(u32).?, 0xF114);
    fillBf16(oq_sg_s.hostSlice(u16).?, 0xF115, 0.01);
    fillBf16(oq_sg_b.hostSlice(u16).?, 0xF116, 0.01);
    fillU32(oq_su_q.hostSlice(u32).?, 0xF117);
    fillBf16(oq_su_s.hostSlice(u16).?, 0xF118, 0.01);
    fillBf16(oq_su_b.hostSlice(u16).?, 0xF119, 0.01);
    fillU32(oq_w_dn_q.hostSlice(u32).?, 0xF11A);
    fillBf16(oq_w_dn_s.hostSlice(u16).?, 0xF11B, 0.02);
    fillBf16(oq_w_dn_b.hostSlice(u16).?, 0xF11C, 0.02);
    fillU32(oq_sd_q.hostSlice(u32).?, 0xF11D);
    fillBf16(oq_sd_s.hostSlice(u16).?, 0xF11E, 0.01);
    fillBf16(oq_sd_b.hostSlice(u16).?, 0xF11F, 0.01);
    fillU32(oq_g_q.hostSlice(u32).?, 0xF120);
    fillBf16(oq_g_s.hostSlice(u16).?, 0xF121, 0.01);
    fillBf16(oq_g_b.hostSlice(u16).?, 0xF122, 0.01);

    const scratch_oq_ref = try arena.allocTensor(&.{ 1, TOPK * INTER_T + NS_T + 1 }, .bfloat16);
    const out_oq_ref = try arena.allocTensor(&.{ 1, H_DIM }, .bfloat16);

    const dec = try GuardedDecodeBufs.init(&arena, INTER_T, NS_T, H_DIM);

    // N12: Head + tail canaries on `sw_ver`, `act_ver`, and `out_ver`!
    const scratch = try GuardedVerifyScratch.init(&arena, INTER_T, NS_T);
    const act_cap = M_MAX_T * (TOPK * INTER_T + NS_T + 1);
    const act_ver = try Guarded1dBf16.init(&arena, act_cap);
    const out_ver = try GuardedOutBf16.init(&arena, M_MAX_T, H_DIM);

    const ref_out = try std.testing.allocator.alloc(u16, M_MAX_T * H_DIM);
    defer std.testing.allocator.free(ref_out);
    const ref_sw_r01 = try std.testing.allocator.alloc(f32, 2 * (TOPK * INTER_T + NS_T));
    defer std.testing.allocator.free(ref_sw_r01);
    const ref_act_r01 = try std.testing.allocator.alloc(u16, 2 * (TOPK * INTER_T + NS_T));
    defer std.testing.allocator.free(ref_act_r01);
    const ref_gate = try std.testing.allocator.alloc(u16, M_MAX_T);
    defer std.testing.allocator.free(ref_gate);

    for (packs) |pk| {
        var h4_ns_stream: n4.Stream = .{};
        for (0..M_MAX_T) |r| {
            dec.poison(CANARY_U16);
            dec.gate.payload()[0] = gate_all.hostSlice(u16).?[r];
            // B5: Live served M=1 reference for oQ4e at ns != inter (HINT4L verified via N4 SHA-256 fixture).
            if (pk == .oq4e) {
                var cb_ref = try ctx.beginCommandBuffer(true);
                var enc_ref = try cb_ref.beginCompute();
                _ = try bf16_md.encodeGateUp(ctx.dev, &ctx.pipelines, &enc_ref, .{
                    .x_in = try x_all.sliceDim0(r, 1),
                    .rhs = try inds_all.sliceDim0(r * TOPK, TOPK),
                    .routed_gu = .{ .w_q = oq_w_gu_q, .scales = oq_w_gu_s, .biases = oq_w_gu_b },
                    .shared = .{ .folded_q8g128_gate_q8g64 = .{
                        .shared_gate = .{ .w_q = oq_sg_q, .scales = oq_sg_s, .biases = oq_sg_b },
                        .shared_up = .{ .w_q = oq_su_q, .scales = oq_su_s, .biases = oq_su_b },
                        .shared_expert_gate = .{ .w_q = oq_g_q, .scales = oq_g_s, .biases = oq_g_b },
                    } },
                    .y_out = scratch_oq_ref,
                    .num_experts = E_TEST,
                    .ni_dim = INTER_T,
                    .ns_dim = NS_T,
                    .topk = TOPK,
                });
                enc_ref.memoryBarrierBuffers();
                _ = try bf16_md.encodeDownCombine(ctx.dev, &ctx.pipelines, &enc_ref, .{
                    .x_in = scratch_oq_ref,
                    .rhs = try inds_all.sliceDim0(r * TOPK, TOPK),
                    .scores = try scores_all.sliceDim0(r * TOPK, TOPK),
                    .routed_dn = .{ .w_q = oq_w_dn_q, .scales = oq_w_dn_s, .biases = oq_w_dn_b },
                    .shared = .{ .folded_q8g128 = .{ .w_q = oq_sd_q, .scales = oq_sd_s, .biases = oq_sd_b } },
                    .y_out = out_oq_ref,
                    .num_experts = E_TEST,
                    .ni_dim = INTER_T,
                    .ns_dim = NS_T,
                    .topk = TOPK,
                });
                enc_ref.end();
                _ = try cb_ref.commitAndWait();
            }

            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            _ = try moe_u.encodeMoeUnifiedDecodeS1(ctx.dev, &ctx.pipelines, &enc, .{
                .pack = pk,
                .k_dim = K_DIM,
                .inter = INTER_T,
                .ns = NS_T,
                .e_dim = E_TEST,
                .x_in = try x_all.sliceDim0(r, 1),
                .inds = try inds_all.sliceDim0(r * TOPK, TOPK),
                .w_q = switch (pk) {
                    .hint4l, .hint4v2_s16d16 => h4_w_gu,
                    .hint2v2_g8m5 => h2_w_gu,
                    .hint5v2_s16d16 => h5_w_gu,
                    .hint6v2_s16d16 => h6_w_gu,
                    .hint3v2_s16d16 => h3_w_gu,
                    .hint8 => h8_w_gu,
                    .oq4e => oq_w_gu_q,
                },
                .w_ms = switch (pk) {
                    .hint4l => h4_ms_gu,
                    .hint3v2_s16d16, .hint4v2_s16d16, .hint5v2_s16d16, .hint6v2_s16d16 => h4_m8_ms_gu,
                    .hint2v2_g8m5 => h2_ms_gu,
                    .hint8, .oq4e => null,
                },
                .w_s = switch (pk) {
                    .hint4l, .hint2v2_g8m5, .hint3v2_s16d16, .hint4v2_s16d16, .hint5v2_s16d16, .hint6v2_s16d16 => h4_ws_gu,
                    .hint8 => h8_ws_gu,
                    .oq4e => null,
                },
                .w_scales = if (pk == .oq4e) oq_w_gu_s else null,
                .w_biases = if (pk == .oq4e) oq_w_gu_b else null,
                .w_sgu = if (pk != .oq4e) w_sgu else null,
                .ws_sgu = if (pk != .oq4e) ws_sgu else null,
                .sg_w_q = if (pk == .oq4e) oq_sg_q else null,
                .sg_w_scales = if (pk == .oq4e) oq_sg_s else null,
                .sg_w_biases = if (pk == .oq4e) oq_sg_b else null,
                .su_w_q = if (pk == .oq4e) oq_su_q else null,
                .su_w_scales = if (pk == .oq4e) oq_su_s else null,
                .su_w_biases = if (pk == .oq4e) oq_su_b else null,
                .g_w_q = if (pk == .oq4e) oq_g_q else null,
                .g_w_scales = if (pk == .oq4e) oq_g_s else null,
                .g_w_biases = if (pk == .oq4e) oq_g_b else null,
                .gate_out = if (pk == .oq4e) dec.gate_view else null,
                .sw_scratch_f32 = if (pk != .oq4e) dec.sw_view else null,
                .act_out = dec.act_view,
            });
            enc.memoryBarrierBuffers();
            _ = try moe_u.encodeMoeUnifiedDecodeS2(ctx.dev, &ctx.pipelines, &enc, .{
                .pack = pk,
                .h_dim = H_DIM,
                .inter = INTER_T,
                .ns = NS_T,
                .e_dim = E_TEST,
                .act_in = dec.act_view,
                .inds = try inds_all.sliceDim0(r * TOPK, TOPK),
                .scores = try scores_all.sliceDim0(r * TOPK, TOPK),
                .gate = dec.gate_view,
                .w_q = switch (pk) {
                    .hint4l, .hint4v2_s16d16 => h4_w_dn,
                    .hint2v2_g8m5 => h2_w_dn,
                    .hint5v2_s16d16 => h5_w_dn,
                    .hint6v2_s16d16 => h6_w_dn,
                    .hint3v2_s16d16 => h3_w_dn,
                    .hint8 => h8_w_dn,
                    .oq4e => oq_w_dn_q,
                },
                .w_ms = switch (pk) {
                    .hint4l => h4_ms_dn,
                    .hint3v2_s16d16, .hint4v2_s16d16, .hint5v2_s16d16, .hint6v2_s16d16 => h4_m8_ms_dn,
                    .hint2v2_g8m5 => h2_ms_dn,
                    .hint8, .oq4e => null,
                },
                .w_s = switch (pk) {
                    .hint4l, .hint2v2_g8m5, .hint3v2_s16d16, .hint4v2_s16d16, .hint5v2_s16d16, .hint6v2_s16d16 => h4_ws_dn,
                    .hint8 => h8_ws_dn,
                    .oq4e => null,
                },
                .w_scales = if (pk == .oq4e) oq_w_dn_s else null,
                .w_biases = if (pk == .oq4e) oq_w_dn_b else null,
                .w_sdn = if (pk != .oq4e) w_sdn else null,
                .ws_sdn = if (pk != .oq4e) ws_sdn else null,
                .sd_w_q = if (pk == .oq4e) oq_sd_q else null,
                .sd_w_scales = if (pk == .oq4e) oq_sd_s else null,
                .sd_w_biases = if (pk == .oq4e) oq_sd_b else null,
                .out = dec.out_view,
            });
            enc.end();
            _ = try cb.commitAndWait();

            try dec.assertUntouched(CANARY_U16, "ns_ne_inter_m1_decode_guard");
            if (pk == .hint4l) {
                h4_ns_stream.updateSlice(u16, dec.act.payload()[0 .. TOPK * INTER_T]);
                h4_ns_stream.updateSlice(u16, dec.act.payload()[TOPK * INTER_T ..][0..NS_T]);
                h4_ns_stream.updateSlice(u16, dec.out.payload());
                @memcpy(ref_out[r * H_DIM ..][0..H_DIM], dec.out.payload());
            } else if (pk == .oq4e) {
                const oq_as = scratch_oq_ref.hostSlice(u16).?;
                try std.testing.expectEqual(oq_as[TOPK * INTER_T + NS_T], dec.gate.payload()[0]);
                try std.testing.expectEqual(@as(usize, 0), countDiffsU16(oq_as[0 .. TOPK * INTER_T + NS_T], dec.act.payload(), "b5_ns256_oq4e_m1_act"));
                try std.testing.expectEqual(@as(usize, 0), countDiffsU16(out_oq_ref.hostSlice(u16).?, dec.out.payload(), "b5_ns256_oq4e_m1_out"));
                ref_gate[r] = oq_as[TOPK * INTER_T + NS_T];
                @memcpy(ref_out[r * H_DIM ..][0..H_DIM], out_oq_ref.hostSlice(u16).?);
            } else {
                if (r < 2 and isHint4M8(pk)) {
                    @memcpy(ref_sw_r01[r * (TOPK * INTER_T + NS_T) ..][0 .. TOPK * INTER_T + NS_T], dec.sw_view.hostSlice(f32).?[0 .. TOPK * INTER_T + NS_T]);
                    @memcpy(ref_act_r01[r * (TOPK * INTER_T + NS_T) ..][0 .. TOPK * INTER_T + NS_T], dec.act.payload()[0 .. TOPK * INTER_T + NS_T]);
                }
                @memcpy(ref_out[r * H_DIM ..][0..H_DIM], dec.out.payload());
            }
        }
        if (pk == .hint4l) {
            try n4.expectHexKey("moe_h4_ns256", h4_ns_stream.finalHex());
        } else if (isHint4M8(pk)) {
            const w_gu_ref = switch (pk) {
                .hint2v2_g8m5 => h2_w_gu.hostSlice(u8).?,
                .hint4v2_s16d16 => h4_w_gu.hostSlice(u8).?,
                .hint5v2_s16d16 => h5_w_gu.hostSlice(u8).?,
                .hint6v2_s16d16 => h6_w_gu.hostSlice(u8).?,
                .hint3v2_s16d16 => h3_w_gu.hostSlice(u8).?,
                .hint4l, .hint8, .oq4e => unreachable,
            };
            const ms_gu_ref = if (pk == .hint2v2_g8m5) h2_ms_gu.hostSlice(u8).? else h4_m8_ms_gu.hostSlice(u8).?;
            const w_dn_ref = switch (pk) {
                .hint2v2_g8m5 => h2_w_dn.hostSlice(u8).?,
                .hint4v2_s16d16 => h4_w_dn.hostSlice(u8).?,
                .hint5v2_s16d16 => h5_w_dn.hostSlice(u8).?,
                .hint6v2_s16d16 => h6_w_dn.hostSlice(u8).?,
                .hint3v2_s16d16 => h3_w_dn.hostSlice(u8).?,
                .hint4l, .hint8, .oq4e => unreachable,
            };
            const ms_dn_ref = if (pk == .hint2v2_g8m5) h2_ms_dn.hostSlice(u8).? else h4_m8_ms_dn.hostSlice(u8).?;
            for ([_]usize{ 0, 1 }) |r| {
                try expectHintV2M1Exact(.{
                    .pack = pk,
                    .inter = INTER_T,
                    .ns = NS_T,
                    .x = x_all.hostSlice(u16).?[r * K_DIM ..][0..K_DIM],
                    .inds = inds_all.hostSlice(u32).?[r * TOPK ..][0..TOPK],
                    .scores = scores_all.hostSlice(u16).?[r * TOPK ..][0..TOPK],
                    .gate = gate_all.hostSlice(u16).?[r],
                    .w_gu = w_gu_ref,
                    .ms_gu = ms_gu_ref,
                    .ws_gu = h4_ws_gu.hostSlice(f32).?,
                    .w_sgu = w_sgu.hostSlice(i8).?,
                    .ws_sgu = ws_sgu.hostSlice(f32).?,
                    .w_dn = w_dn_ref,
                    .ms_dn = ms_dn_ref,
                    .ws_dn = h4_ws_dn.hostSlice(f32).?,
                    .w_sdn = w_sdn.hostSlice(i8).?,
                    .ws_sdn = ws_sdn.hostSlice(f32).?,
                    .sw = ref_sw_r01[r * (TOPK * INTER_T + NS_T) ..][0 .. TOPK * INTER_T + NS_T],
                    .act = ref_act_r01[r * (TOPK * INTER_T + NS_T) ..][0 .. TOPK * INTER_T + NS_T],
                    .out = ref_out[r * H_DIM ..][0..H_DIM],
                }, "ns_ne_inter");
            }
        }

        for ([_]usize{ 2, 4, 8, 12 }) |m| {
            const row_stride: usize = TOPK * INTER_T + NS_T + @as(usize, if (pk == .oq4e) 1 else 0);
            scratch.poison();
            act_ver.poison(CANARY_U16);
            out_ver.poison(CANARY_U16);

            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            _ = try moe_u.encodeMoeUnifiedVerify(ctx.dev, &ctx.pipelines, &enc, .{
                .pack = pk,
                .m_rows = @intCast(m),
                .k_dim = K_DIM,
                .h_dim = H_DIM,
                .inter = INTER_T,
                .ns = NS_T,
                .e_dim = E_TEST,
                .x_in = try x_all.sliceDim0(0, m),
                .inds = try inds_all.sliceDim0(0, m * TOPK),
                .scores = try scores_all.sliceDim0(0, m * TOPK),
                .gate = if (pk == .oq4e) null else try gate_all.sliceDim0(0, m),
                .w_gu_q = switch (pk) {
                    .hint4l, .hint4v2_s16d16 => h4_w_gu,
                    .hint2v2_g8m5 => h2_w_gu,
                    .hint5v2_s16d16 => h5_w_gu,
                    .hint6v2_s16d16 => h6_w_gu,
                    .hint3v2_s16d16 => h3_w_gu,
                    .hint8 => h8_w_gu,
                    .oq4e => oq_w_gu_q,
                },
                .w_gu_ms = switch (pk) {
                    .hint4l => h4_ms_gu,
                    .hint3v2_s16d16, .hint4v2_s16d16, .hint5v2_s16d16, .hint6v2_s16d16 => h4_m8_ms_gu,
                    .hint2v2_g8m5 => h2_ms_gu,
                    .hint8, .oq4e => null,
                },
                .w_gu_s = switch (pk) {
                    .hint4l, .hint2v2_g8m5, .hint3v2_s16d16, .hint4v2_s16d16, .hint5v2_s16d16, .hint6v2_s16d16 => h4_ws_gu,
                    .hint8 => h8_ws_gu,
                    .oq4e => null,
                },
                .w_gu_scales = if (pk == .oq4e) oq_w_gu_s else null,
                .w_gu_biases = if (pk == .oq4e) oq_w_gu_b else null,
                .w_sgu = if (pk != .oq4e) w_sgu else null,
                .ws_sgu = if (pk != .oq4e) ws_sgu else null,
                .sg_w_q = if (pk == .oq4e) oq_sg_q else null,
                .sg_w_scales = if (pk == .oq4e) oq_sg_s else null,
                .sg_w_biases = if (pk == .oq4e) oq_sg_b else null,
                .su_w_q = if (pk == .oq4e) oq_su_q else null,
                .su_w_scales = if (pk == .oq4e) oq_su_s else null,
                .su_w_biases = if (pk == .oq4e) oq_su_b else null,
                .g_w_q = if (pk == .oq4e) oq_g_q else null,
                .g_w_scales = if (pk == .oq4e) oq_g_s else null,
                .g_w_biases = if (pk == .oq4e) oq_g_b else null,
                .w_dn_q = switch (pk) {
                    .hint4l, .hint4v2_s16d16 => h4_w_dn,
                    .hint2v2_g8m5 => h2_w_dn,
                    .hint5v2_s16d16 => h5_w_dn,
                    .hint6v2_s16d16 => h6_w_dn,
                    .hint3v2_s16d16 => h3_w_dn,
                    .hint8 => h8_w_dn,
                    .oq4e => oq_w_dn_q,
                },
                .w_dn_ms = switch (pk) {
                    .hint4l => h4_ms_dn,
                    .hint3v2_s16d16, .hint4v2_s16d16, .hint5v2_s16d16, .hint6v2_s16d16 => h4_m8_ms_dn,
                    .hint2v2_g8m5 => h2_ms_dn,
                    .hint8, .oq4e => null,
                },
                .w_dn_s = switch (pk) {
                    .hint4l, .hint2v2_g8m5, .hint3v2_s16d16, .hint4v2_s16d16, .hint5v2_s16d16, .hint6v2_s16d16 => h4_ws_dn,
                    .hint8 => h8_ws_dn,
                    .oq4e => null,
                },
                .w_dn_scales = if (pk == .oq4e) oq_w_dn_s else null,
                .w_dn_biases = if (pk == .oq4e) oq_w_dn_b else null,
                .w_sdn = if (pk != .oq4e) w_sdn else null,
                .ws_sdn = if (pk != .oq4e) ws_sdn else null,
                .sd_w_q = if (pk == .oq4e) oq_sd_q else null,
                .sd_w_scales = if (pk == .oq4e) oq_sd_s else null,
                .sd_w_biases = if (pk == .oq4e) oq_sd_b else null,
                .sw_scratch_f32 = if (pk != .oq4e) scratch.sw_ver else null,
                .act_scratch = try act_ver.slice(act_cap),
                .out = try out_ver.slice(m),
            });
            enc.end();
            _ = try cb.commitAndWait();

            try scratch.assertHeadTail(if (pk == .oq4e) 0 else m * (TOPK * INTER_T + NS_T), "ns_ne_inter_scratch");
            try std.testing.expectEqual(@as(usize, 0), countDiffsU16(ref_out[0 .. m * H_DIM], out_ver.payload()[0 .. m * H_DIM], "ns_ne_inter_s2_out"));
            if (pk == .oq4e) {
                const av = act_ver.payload();
                for (0..m) |r| {
                    try std.testing.expectEqual(ref_gate[r], av[r * row_stride + TOPK * INTER_T + NS_T]);
                }
            }
            try act_ver.assertHeadTail(m * row_stride, CANARY_U16, "ns_ne_inter_act_guard");
            try out_ver.assertHeadTail(m, CANARY_U16, "ns_ne_inter_out_guard");
        }
    }
}

/// Fills canceling-sum Stage-1 and Stage-2 tensors for all 3 packs so large opposite-sign terms
/// cancel across lanes, 256-blocks, and TOPK=8 experts, making any S1 or S2 reduction-order bug
/// produce hundreds/thousands of ULP mismatches.
fn fillCancelingSumData(
    x_all: []u16,
    inds_all: []u32,
    scores_all: []u16,
    gate_all: []u16,
    h4_w_gu: []u8,
    h4_ms_gu: []u64,
    h4_ws_gu: []f32,
    h4_w_dn: []u8,
    h4_ms_dn: []u64,
    h4_ws_dn: []f32,
    h8_w_gu: []i8,
    h8_ws_gu: []f32,
    h8_w_dn: []i8,
    h8_ws_dn: []f32,
    w_sgu: []i8,
    ws_sgu: []f32,
    w_sdn: []i8,
    ws_sdn: []f32,
    oq_w_gu_q: []u32,
    oq_w_gu_s: []u16,
    oq_w_gu_b: []u16,
    oq_sg_q: []u32,
    oq_sg_s: []u16,
    oq_sg_b: []u16,
    oq_su_q: []u32,
    oq_su_s: []u16,
    oq_su_b: []u16,
    oq_w_dn_q: []u32,
    oq_w_dn_s: []u16,
    oq_w_dn_b: []u16,
    oq_sd_q: []u32,
    oq_sd_s: []u16,
    oq_sd_b: []u16,
    oq_g_q: []u32,
    oq_g_s: []u16,
    oq_g_b: []u16,
) void {
    var st: u64 = 0xB4_C41C_5522;

    // 1. Activations: alternating large +64/-64 per 64-element group (cancels across 16-lane, 64-group,
    //    128-group, and 256-block S1 reductions) with jitter so S1 outputs remain large enough to drive S2.
    for (0..MAX_VERIFY_M) |m| {
        for (0..K_DIM) |k| {
            const base: f32 = if (((k >> 6) & 1) == 0) 64.0 else -64.0;
            const eps: f32 = (@as(f32, @floatFromInt(@as(i32, @intCast(splitmix64(&st) & 0xFF)) - 128)) / 128.0) * 1.0;
            x_all[m * K_DIM + k] = qs.f32ToBf16(base + eps);
        }
        // Two complementary cancellation patterns across verify rows:
        // - Even rows (incl. M=1): `(e0, e1, e0, e2, e0, e1, e0, e2)` with `(+64, +1, -64, +1, +64, +1, -64, +1)`
        //   so `e0` cancels `+64/-64` in col_reduce while `e1 + e2` leave large non-zero per-lane accumulators
        //   whose two 256-blocks (`+sc/-sc`, high micro-scale on sub 0..7 vs low on sub 8..15) cancel in simd_sum!
        // - Odd rows (M >= 2): twin-expert `(e0, e1, e2, e3, e0, e1, e2, e3)` with `(+64, +1, +64, +1, -64, -1, -64, -1)`
        //   so Stage 2 sums cancel completely to float32 rounding residue across experts and lanes.
        const base_e: u32 = @intCast((m % 4) * 2);
        if ((m & 1) == 0) {
            const e0: u32 = base_e % @as(u32, E_TEST);
            const e1: u32 = (base_e + 1) % @as(u32, E_TEST);
            const e2: u32 = (base_e + 2) % @as(u32, E_TEST);
            const row_e = [TOPK]u32{ e0, e1, e0, e2, e0, e1, e0, e2 };
            const row_s = [TOPK]f32{ 64.0, 1.0, -64.0, 1.0, 64.0, 1.0, -64.0, 1.0 };
            for (0..TOPK) |t| {
                inds_all[m * TOPK + t] = row_e[t];
                scores_all[m * TOPK + t] = qs.f32ToBf16(row_s[t]);
            }
        } else {
            for (0..4) |p| {
                const e: u32 = (base_e + @as(u32, @intCast(p))) % @as(u32, E_TEST);
                inds_all[m * TOPK + p] = e;
                inds_all[m * TOPK + 4 + p] = e;
                const mag: f32 = if ((p & 1) == 0) 64.0 else 1.0;
                scores_all[m * TOPK + p] = qs.f32ToBf16(mag);
                scores_all[m * TOPK + 4 + p] = qs.f32ToBf16(-mag);
            }
        }
        // Near-zero shared gate (-20.0 -> sigmoid ~2e-9) on m=0,1 (exposing both routed patterns unmasked),
        // and moderate gate (0.0 -> sigmoid = 0.5) on every 3rd row thereafter so shared S2 cancellation is tested too.
        gate_all[m] = qs.f32ToBf16(if (m >= 2 and (m % 3) == 2) 0.0 else -20.0);
    }

    // 2. Shared i8 weights (HINT8 + HINT4L): mirror across 64-chunks in S1 and mirror blk0->blk1 with
    //    negated scale in S2 so both shared S1 and shared S2 experience strong cancellation.
    for (0..NS_DIM) |n| {
        const is_mirror = (n >= 256);
        for (0..2) |half| {
            const r = half * NS_DIM + n;
            const src_r = half * NS_DIM + (if (is_mirror) n - 256 else n);
            if (is_mirror) {
                @memcpy(w_sgu[r * K_DIM ..][0..K_DIM], w_sgu[src_r * K_DIM ..][0..K_DIM]);
            } else {
                for (0..K_DIM) |k| {
                    const sgn: i8 = if (((k >> 3) & 1) == 0) 118 else -118;
                    const d: i8 = @as(i8, @intCast(@as(i32, @intCast(splitmix64(&st) & 7)) - 3));
                    w_sgu[r * K_DIM + k] = sgn + d;
                }
            }
        }
    }
    for (0..NB_K) |b| {
        for (0..2) |half| {
            for (0..256) |n| {
                const sc: f32 = 0.015 + (@as(f32, @floatFromInt(splitmix64(&st) & 0xFF)) / 256.0) * 0.002;
                const d: f32 = (@as(f32, @floatFromInt(@as(i32, @intCast(splitmix64(&st) & 0x3F)) - 32)) / 32.0) * 0.0004;
                ws_sgu[b * 2 * NS_DIM + half * NS_DIM + n] = sc;
                ws_sgu[b * 2 * NS_DIM + half * NS_DIM + 256 + n] = sc + d;
            }
        }
    }
    for (0..H_DIM) |r| {
        for (0..256) |k| {
            const sgn: i8 = if (((k >> 3) & 1) == 0) 115 else -115;
            const d: i8 = @as(i8, @intCast(@as(i32, @intCast(splitmix64(&st) & 7)) - 3));
            w_sdn[r * NS_DIM + k] = sgn + d;
            w_sdn[r * NS_DIM + 256 + k] = sgn + d;
        }
        const sc: f32 = 0.03 + (@as(f32, @floatFromInt(splitmix64(&st) & 0xFF)) / 256.0) * 0.005;
        ws_sdn[0 * H_DIM + r] = sc;
        ws_sdn[1 * H_DIM + r] = -sc;
    }

    // 3. HINT8 routed weights: S1 mirrors n=0..255 -> 256..511 (+ tiny scale delta) so FWHT-256 blk0 ≈ blk1;
    //    S2 copies blk0 -> blk1 with opposite scales (+sc / -sc) so blk0 and blk1 cancel in S2 as well as twins!
    for (0..E_TEST) |e| {
        for (0..2) |half| {
            for (0..256) |n| {
                const r0 = (e * 2 * INTER + half * INTER + n) * K_DIM;
                const r1 = (e * 2 * INTER + half * INTER + 256 + n) * K_DIM;
                for (0..K_DIM) |k| {
                    const sgn: i8 = if (((k >> 3) & 1) == 0) 120 else -120;
                    const d: i8 = @as(i8, @intCast(@as(i32, @intCast(splitmix64(&st) & 7)) - 3));
                    h8_w_gu[r0 + k] = sgn + d;
                    h8_w_gu[r1 + k] = sgn + d;
                }
            }
        }
        for (0..NB_K) |b| {
            for (0..2) |half| {
                for (0..256) |n| {
                    const sc: f32 = 0.015 + (@as(f32, @floatFromInt(splitmix64(&st) & 0xFF)) / 256.0) * 0.002;
                    const d: f32 = (@as(f32, @floatFromInt(@as(i32, @intCast(splitmix64(&st) & 0x3F)) - 32)) / 32.0) * 0.0005;
                    h8_ws_gu[(e * NB_K + b) * 2 * INTER + half * INTER + n] = sc;
                    h8_ws_gu[(e * NB_K + b) * 2 * INTER + half * INTER + 256 + n] = sc + d;
                }
            }
        }
        for (0..H_DIM) |r| {
            const row_base = (e * H_DIM + r) * INTER;
            for (0..256) |k| {
                // Opposite signs across lanes 0..3 vs lanes 4..7 (`(k >> 7) & 1`) so per-lane accumulators
                // stay large and cancel across `reduce_xor8` as well as across the twin experts (`+64/-64`).
                const sgn: i8 = if (((k >> 7) & 1) == 0) 115 else -115;
                const d: i8 = @as(i8, @intCast(@as(i32, @intCast(splitmix64(&st) & 7)) - 3));
                h8_w_dn[row_base + k] = sgn + d;
                h8_w_dn[row_base + 256 + k] = sgn + d;
            }
            const sc: f32 = 0.05 + (@as(f32, @floatFromInt(splitmix64(&st) & 0xFF)) / 256.0) * 0.01;
            h8_ws_dn[(e * NB_I + 0) * H_DIM + r] = sc;
            h8_ws_dn[(e * NB_I + 1) * H_DIM + r] = sc;
        }
    }

    // 4. HINT4L routed weights: S1 mirrors 64-chunks AND mirrors n=0..255 -> 256..511 (+ tiny scale delta)
    //    so FWHT-256 blk0 ≈ blk1; S2 copies blk0 weights+micro-scales to blk1 with +sc/-sc so the two 256-blocks
    //    in S2 cancel from large +/- terms down to O(eps) (exposing any block-order or lane-order change!).
    for (0..E_TEST) |e| {
        for (0..2) |half| {
            for (0..256) |n| {
                const idx0 = e * 2 * INTER + half * INTER + n;
                const idx1 = e * 2 * INTER + half * INTER + 256 + n;
                const row_base0 = idx0 * (K_DIM / 2);
                const row_base1 = idx1 * (K_DIM / 2);
                for (0..NB_K) |b| {
                    const pat_ms = splitmix64(&st) & 0xFFFF;
                    const ms_v = pat_ms | (pat_ms << 16) | (pat_ms << 32) | (pat_ms << 48);
                    h4_ms_gu[idx0 * NB_K + b] = ms_v;
                    h4_ms_gu[idx1 * NB_K + b] = ms_v;
                    const sc: f32 = 0.02 + (@as(f32, @floatFromInt(splitmix64(&st) & 0xFF)) / 256.0) * 0.004;
                    h4_ws_gu[idx0 * NB_K + b] = sc;
                    h4_ws_gu[idx1 * NB_K + b] = sc;
                    const blk0 = row_base0 + b * 128;
                    const blk1 = row_base1 + b * 128;
                    for (0..32) |j| {
                        const byte_v: u8 = @truncate(splitmix64(&st));
                        h4_w_gu[blk0 + j] = byte_v;
                        h4_w_gu[blk0 + 32 + j] = byte_v;
                        h4_w_gu[blk0 + 64 + j] = byte_v;
                        h4_w_gu[blk0 + 96 + j] = byte_v;
                        h4_w_gu[blk1 + j] = byte_v;
                        h4_w_gu[blk1 + 32 + j] = byte_v;
                        h4_w_gu[blk1 + 64 + j] = byte_v;
                        h4_w_gu[blk1 + 96 + j] = byte_v;
                    }
                }
            }
        }
        for (0..H_DIM) |r| {
            const idx = e * H_DIM + r;
            const row_base = idx * (INTER / 2);
            // Max micro-scale (0xF) on sub-lanes 0..7 (canceling +H/-H across blk0/blk1) and min micro-scale
            // (0x0) on sub-lanes 8..15 (small non-canceling residue) so adding the two 256-blocks before vs
            // after intra-block reduction produces completely different rounding bits!
            const ms_v: u64 = 0x0000_0000_FFFF_FFFF;
            h4_ms_dn[idx * NB_I + 0] = ms_v;
            h4_ms_dn[idx * NB_I + 1] = ms_v;
            const sc: f32 = 0.08 + (@as(f32, @floatFromInt(splitmix64(&st) & 0xFF)) / 256.0) * 0.02;
            h4_ws_dn[idx * NB_I + 0] = sc;
            h4_ws_dn[idx * NB_I + 1] = -sc;
            for (0..128) |j| {
                const byte_v: u8 = @truncate(splitmix64(&st));
                h4_w_dn[row_base + j] = byte_v;
                // Mirror sub-lanes 0..7 (j < 64) for exact +/- cancellation; keep sub-lanes 8..15 distinct.
                h4_w_dn[row_base + 128 + j] = if (j < 64) byte_v else @truncate(splitmix64(&st));
            }
        }
    }

    // 5. oQ4e routed (Q4-G64), shared (Q8-G128), and gate (Q8-G64): mirror packed codes across paired
    //    64-element groups with centered biases for S1 cancellation; pair with twin-expert opposite scores
    //    and a canceling folded gate near 0.0 (sigmoid ~0.5) so both routed col_reduce and shared S2 are live!
    for (0..E_TEST) |e| {
        for (0..2 * INTER) |r| {
            const q_row = (e * 2 * INTER + r) * (K_DIM / 8);
            const sb_row = (e * 2 * INTER + r) * (K_DIM / 64);
            var g: usize = 0;
            while (g < K_DIM / 64) : (g += 2) {
                const sc: f32 = 0.03 + (@as(f32, @floatFromInt(splitmix64(&st) & 0x3F)) / 64.0) * 0.004;
                const sc_bf = qs.f32ToBf16(sc);
                const bi_bf = qs.f32ToBf16(-7.5 * sc);
                oq_w_gu_s[sb_row + g] = sc_bf;
                oq_w_gu_s[sb_row + g + 1] = sc_bf;
                oq_w_gu_b[sb_row + g] = bi_bf;
                oq_w_gu_b[sb_row + g + 1] = bi_bf;
                for (0..8) |w| {
                    const word: u32 = @truncate(splitmix64(&st));
                    oq_w_gu_q[q_row + g * 8 + w] = word;
                    oq_w_gu_q[q_row + (g + 1) * 8 + w] = word;
                }
            }
        }
        for (0..H_DIM) |r| {
            const q_row = (e * H_DIM + r) * (INTER / 8);
            const sb_row = (e * H_DIM + r) * (INTER / 64);
            var g: usize = 0;
            while (g < INTER / 64) : (g += 2) {
                const sc: f32 = 0.04 + (@as(f32, @floatFromInt(splitmix64(&st) & 0x3F)) / 64.0) * 0.008;
                const sc_bf = qs.f32ToBf16(sc);
                const bi_bf = qs.f32ToBf16(-7.5 * sc);
                oq_w_dn_s[sb_row + g] = sc_bf;
                oq_w_dn_s[sb_row + g + 1] = sc_bf;
                oq_w_dn_b[sb_row + g] = bi_bf;
                oq_w_dn_b[sb_row + g + 1] = bi_bf;
                for (0..8) |w| {
                    const word: u32 = @truncate(splitmix64(&st));
                    oq_w_dn_q[q_row + g * 8 + w] = word;
                    oq_w_dn_q[q_row + (g + 1) * 8 + w] = word;
                }
            }
        }
    }
    for ([_]struct { q: []u32, s: []u16, b: []u16 }{
        .{ .q = oq_sg_q, .s = oq_sg_s, .b = oq_sg_b },
        .{ .q = oq_su_q, .s = oq_su_s, .b = oq_su_b },
    }) |sh| {
        for (0..NS_DIM) |r| {
            const q_row = r * (K_DIM / 4);
            const sb_row = r * (K_DIM / 128);
            for (0..K_DIM / 128) |g| {
                const sc: f32 = 0.008 + (@as(f32, @floatFromInt(splitmix64(&st) & 0x3F)) / 64.0) * 0.001;
                sh.s[sb_row + g] = qs.f32ToBf16(sc);
                sh.b[sb_row + g] = qs.f32ToBf16(-127.5 * sc);
                for (0..16) |w| {
                    const word: u32 = @truncate(splitmix64(&st));
                    sh.q[q_row + g * 32 + w] = word;
                    sh.q[q_row + g * 32 + 16 + w] = word;
                }
            }
        }
    }
    for (0..H_DIM) |r| {
        const q_row = r * (NS_DIM / 4);
        const sb_row = r * (NS_DIM / 128);
        for (0..NS_DIM / 128) |g| {
            const sc: f32 = 0.008 + (@as(f32, @floatFromInt(splitmix64(&st) & 0x3F)) / 64.0) * 0.001;
            oq_sd_s[sb_row + g] = qs.f32ToBf16(sc);
            oq_sd_b[sb_row + g] = qs.f32ToBf16(-127.5 * sc);
            for (0..16) |w| {
                const word: u32 = @truncate(splitmix64(&st));
                oq_sd_q[q_row + g * 32 + w] = word;
                oq_sd_q[q_row + g * 32 + 16 + w] = word;
            }
        }
    }
    // B7: Keep folded oQ4e shared_expert_gate near 0.0 (constant positive weight +0.00025 cancels
    // +64/-64 across even/odd 64-element groups in `x_all`) so `sigmoid_bf16(gate) ~ 0.5 != 0` and
    // the oQ4e shared Stage-2 down projection is live and verified in the B4 canceling round!
    {
        for (0..K_DIM / 64) |g| {
            const sc: f32 = 0.0005;
            oq_g_s[g] = qs.f32ToBf16(sc);
            oq_g_b[g] = qs.f32ToBf16(-127.5 * sc);
            for (0..16) |w| {
                oq_g_q[g * 16 + w] = 0x8080_8080;
            }
        }
    }
}

fn fillCancelingSumHint4M8Ms(h4_m8_ms_gu: []u8, h4_m8_ms_dn: []u8) void {
    var st: u64 = 0xB4_C41C_5522 ^ 0x16D16;
    for (0..E_TEST) |e| {
        for (0..2) |half| {
            for (0..256) |n| {
                const idx0 = e * 2 * INTER + half * INTER + n;
                const idx1 = e * 2 * INTER + half * INTER + 256 + n;
                for (0..NB_K) |b| {
                    var pat: [4]u8 = undefined;
                    for (&pat) |*p| p.* = @truncate(splitmix64(&st));
                    const off0 = (idx0 * NB_K + b) * 16;
                    const off1 = (idx1 * NB_K + b) * 16;
                    for (0..4) |rep| {
                        @memcpy(h4_m8_ms_gu[off0 + rep * 4 ..][0..4], &pat);
                        @memcpy(h4_m8_ms_gu[off1 + rep * 4 ..][0..4], &pat);
                    }
                }
            }
        }
        for (0..H_DIM) |r| {
            const base = (e * H_DIM + r) * (INTER / 16);
            for (0..NB_I) |b| {
                @memset(h4_m8_ms_dn[base + b * 16 ..][0..8], 0xFF);
                @memset(h4_m8_ms_dn[base + b * 16 + 8 ..][0..8], 0x70);
            }
        }
    }
}

fn fillCancelingSumHint2(h2_w_gu: []u8, h2_ms_gu: []u8, h2_w_dn: []u8, h2_ms_dn: []u8) void {
    var st: u64 = 0xB4_C41C_5522 ^ 0x2085;
    for (0..E_TEST) |e| {
        for (0..2) |half| {
            for (0..256) |n| {
                const idx0 = e * 2 * INTER + half * INTER + n;
                const idx1 = e * 2 * INTER + half * INTER + 256 + n;
                for (0..NB_K) |b| {
                    var wpat: [16]u8 = undefined;
                    for (&wpat) |*p| p.* = @truncate(splitmix64(&st));
                    const w0 = (idx0 * NB_K + b) * 64;
                    const w1 = (idx1 * NB_K + b) * 64;
                    for (0..4) |rep| {
                        @memcpy(h2_w_gu[w0 + rep * 16 ..][0..16], &wpat);
                        @memcpy(h2_w_gu[w1 + rep * 16 ..][0..16], &wpat);
                    }
                    var sel8: [8]u8 = undefined;
                    for (&sel8) |*p| p.* = @truncate(splitmix64(&st) & 0x1F);
                    const m0 = (idx0 * NB_K + b) * 20;
                    const m1 = (idx1 * NB_K + b) * 20;
                    for (0..32) |g| {
                        const sel: u8 = sel8[g & 7];
                        const bidx = g >> 1;
                        if ((g & 1) == 0) {
                            h2_ms_gu[m0 + bidx] = sel & 0xF;
                            h2_ms_gu[m1 + bidx] = sel & 0xF;
                        } else {
                            h2_ms_gu[m0 + bidx] |= (sel & 0xF) << 4;
                            h2_ms_gu[m1 + bidx] |= (sel & 0xF) << 4;
                        }
                    }
                    var hi: u32 = 0;
                    for (0..32) |g| {
                        if ((sel8[g & 7] & 0x10) != 0) hi |= (@as(u32, 1) << @intCast(g));
                    }
                    std.mem.writeInt(u32, h2_ms_gu[m0 + 16 ..][0..4], hi, .little);
                    std.mem.writeInt(u32, h2_ms_gu[m1 + 16 ..][0..4], hi, .little);
                }
            }
        }
        for (0..H_DIM) |r| {
            const wbase = (e * H_DIM + r) * (INTER / 4);
            const mbase = (e * H_DIM + r) * (NB_I * 20);
            for (0..64) |bi| {
                const byte_v: u8 = @truncate(splitmix64(&st));
                h2_w_dn[wbase + bi] = byte_v;
                // Mirror sub-lanes 0..7 (first 32 B of each 64 B block) across blk0/blk1 so +sc/-sc
                // cancels strongly while sub-lanes 8..15 stay distinct (matches HINT4's S2 canceling fill).
                h2_w_dn[wbase + 64 + bi] = if (bi < 32) byte_v else @truncate(splitmix64(&st));
            }
            for (0..NB_I) |b| {
                // High selector (31) on g=0..15 vs low selector (0) on g=16..31 so S2 lanes cancel strongly.
                @memset(h2_ms_dn[mbase + b * 20 ..][0..8], 0xFF);
                @memset(h2_ms_dn[mbase + b * 20 + 8 ..][0..8], 0x00);
                std.mem.writeInt(u32, h2_ms_dn[mbase + b * 20 + 16 ..][0..4], 0x0000_FFFF, .little);
            }
        }
    }
}

/// The cancelling weights of `fillCancelingSumData`, written code by code for any packing: stage 1 repeats 64 codes
/// over each block and over the twin rows, stage 2 gives columns 0..127 of both blocks the same codes (their scales
/// are +sc and -sc).
fn fillCancelingSumCodes(pack: moe_u.Pack, w_gu: []u8, w_dn: []u8, seed: u64) void {
    var st: u64 = seed;
    fillU8(w_gu, seed);
    fillU8(w_dn, seed ^ 1);
    const gu_rb = packWeightBytesPerRow(pack, K_DIM);
    for (0..E_TEST * 2) |half| {
        for (0..256) |n| {
            const row = half * INTER + n;
            for (0..NB_K) |b| {
                for (0..64) |j| {
                    const code: u8 = @intCast(splitmix64(&st) % packNumCodes(pack));
                    for (0..4) |q| writePackedCode(pack, w_gu[row * gu_rb ..][0..gu_rb], b * 256 + q * 64 + j, code);
                }
            }
            @memcpy(w_gu[(row + 256) * gu_rb ..][0..gu_rb], w_gu[row * gu_rb ..][0..gu_rb]);
        }
    }
    const dn_rb = packWeightBytesPerRow(pack, INTER);
    for (0..E_TEST * H_DIM) |row| {
        const w_row = w_dn[row * dn_rb ..][0..dn_rb];
        for (0..128) |k| writePackedCode(pack, w_row, 256 + k, readPackedCode(pack, w_row, k));
    }
}

test "moe unified parity: canceling sums S1+S2 across HINT8, HINT4L, HINT2v2, HINT3v2, HINT4v2, HINT5v2, HINT6v2, oQ4e (M=1, 2..8, 9, 16) (B4)" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    if (!isNaxMetal(&ctx)) return error.SkipZigTest;

    const packs = [_]moe_u.Pack{ .hint8, .hint4l, .hint2v2_g8m5, .hint3v2_s16d16, .hint4v2_s16d16, .hint5v2_s16d16, .hint6v2_s16d16, .oq4e };
    var arena = try ctx.createArena(wholeStepTestArenaBytes(&packs, E_TEST, INTER, H_DIM, K_DIM));
    defer arena.deinit();

    const x_all = try arena.allocTensor(&.{ MAX_VERIFY_M, K_DIM }, .bfloat16);
    const inds_all = try arena.allocTensor(&.{MAX_VERIFY_M * TOPK}, .uint32);
    const scores_all = try arena.allocTensor(&.{MAX_VERIFY_M * TOPK}, .bfloat16);
    const gate_all = try arena.allocTensor(&.{MAX_VERIFY_M}, .bfloat16);

    const h3_w_gu = try arena.allocTensor(&.{ E_TEST, 2 * INTER, @intCast(nax_int8.HintPromptFormat.hint3v2_s16d16.weightBytesPerRow(K_DIM)) }, .uint8);
    const h3_w_dn = try arena.allocTensor(&.{ E_TEST, H_DIM, @intCast(nax_int8.HintPromptFormat.hint3v2_s16d16.weightBytesPerRow(INTER)) }, .uint8);
    const h4_w_gu = try arena.allocTensor(&.{ E_TEST, 2 * INTER, @intCast(nax_int8.HintPromptFormat.hint4v2_s16d16.weightBytesPerRow(K_DIM)) }, .uint8);
    const h5_w_gu = try arena.allocTensor(&.{ E_TEST, 2 * INTER, @intCast(nax_int8.HintPromptFormat.hint5v2_s16d16.weightBytesPerRow(K_DIM)) }, .uint8);
    const h6_w_gu = try arena.allocTensor(&.{ E_TEST, 2 * INTER, @intCast(nax_int8.HintPromptFormat.hint6v2_s16d16.weightBytesPerRow(K_DIM)) }, .uint8);
    const h4_ms_gu = try arena.allocTensor(&.{ E_TEST, 2 * INTER, NB_K }, .uint64);
    const h4_m8_ms_gu = try arena.allocTensor(&.{ E_TEST, 2 * INTER, K_DIM / 16 }, .uint8);
    const h4_ws_gu = try arena.allocTensor(&.{ E_TEST, 2 * INTER, NB_K }, .float32);
    const h4_w_dn = try arena.allocTensor(&.{ E_TEST, H_DIM, @intCast(nax_int8.HintPromptFormat.hint4v2_s16d16.weightBytesPerRow(INTER)) }, .uint8);
    const h5_w_dn = try arena.allocTensor(&.{ E_TEST, H_DIM, @intCast(nax_int8.HintPromptFormat.hint5v2_s16d16.weightBytesPerRow(INTER)) }, .uint8);
    const h6_w_dn = try arena.allocTensor(&.{ E_TEST, H_DIM, @intCast(nax_int8.HintPromptFormat.hint6v2_s16d16.weightBytesPerRow(INTER)) }, .uint8);
    const h4_ms_dn = try arena.allocTensor(&.{ E_TEST, H_DIM, NB_I }, .uint64);
    const h4_m8_ms_dn = try arena.allocTensor(&.{ E_TEST, H_DIM, INTER / 16 }, .uint8);
    const h4_ws_dn = try arena.allocTensor(&.{ E_TEST, H_DIM, NB_I }, .float32);
    const h2_w_gu = try arena.allocTensor(&.{ E_TEST, 2 * INTER, K_DIM / 4 }, .uint8);
    const h2_ms_gu = try arena.allocTensor(&.{ E_TEST, 2 * INTER, NB_K * 20 }, .uint8);
    const h2_w_dn = try arena.allocTensor(&.{ E_TEST, H_DIM, INTER / 4 }, .uint8);
    const h2_ms_dn = try arena.allocTensor(&.{ E_TEST, H_DIM, NB_I * 20 }, .uint8);

    const h8_w_gu = try arena.allocTensor(&.{ E_TEST, 2 * INTER, K_DIM }, .int8);
    const h8_ws_gu = try arena.allocTensor(&.{ E_TEST, NB_K, 2 * INTER }, .float32);
    const h8_w_dn = try arena.allocTensor(&.{ E_TEST, H_DIM, INTER }, .int8);
    const h8_ws_dn = try arena.allocTensor(&.{ E_TEST, NB_I, H_DIM }, .float32);
    const w_sgu = try arena.allocTensor(&.{ 2 * NS_DIM, K_DIM }, .int8);
    const ws_sgu = try arena.allocTensor(&.{ NB_K, 2 * NS_DIM }, .float32);
    const w_sdn = try arena.allocTensor(&.{ H_DIM, NS_DIM }, .int8);
    const ws_sdn = try arena.allocTensor(&.{ NB_I, H_DIM }, .float32);

    const oq_w_gu_q = try arena.allocTensor(&.{ E_TEST, 2 * INTER, K_DIM / 8 }, .uint32);
    const oq_w_gu_s = try arena.allocTensor(&.{ E_TEST, 2 * INTER, K_DIM / 64 }, .bfloat16);
    const oq_w_gu_b = try arena.allocTensor(&.{ E_TEST, 2 * INTER, K_DIM / 64 }, .bfloat16);
    const oq_sg_q = try arena.allocTensor(&.{ NS_DIM, K_DIM / 4 }, .uint32);
    const oq_sg_s = try arena.allocTensor(&.{ NS_DIM, K_DIM / 128 }, .bfloat16);
    const oq_sg_b = try arena.allocTensor(&.{ NS_DIM, K_DIM / 128 }, .bfloat16);
    const oq_su_q = try arena.allocTensor(&.{ NS_DIM, K_DIM / 4 }, .uint32);
    const oq_su_s = try arena.allocTensor(&.{ NS_DIM, K_DIM / 128 }, .bfloat16);
    const oq_su_b = try arena.allocTensor(&.{ NS_DIM, K_DIM / 128 }, .bfloat16);
    const oq_w_dn_q = try arena.allocTensor(&.{ E_TEST, H_DIM, INTER / 8 }, .uint32);
    const oq_w_dn_s = try arena.allocTensor(&.{ E_TEST, H_DIM, INTER / 64 }, .bfloat16);
    const oq_w_dn_b = try arena.allocTensor(&.{ E_TEST, H_DIM, INTER / 64 }, .bfloat16);
    const oq_sd_q = try arena.allocTensor(&.{ H_DIM, NS_DIM / 4 }, .uint32);
    const oq_sd_s = try arena.allocTensor(&.{ H_DIM, NS_DIM / 128 }, .bfloat16);
    const oq_sd_b = try arena.allocTensor(&.{ H_DIM, NS_DIM / 128 }, .bfloat16);
    const oq_g_q = try arena.allocTensor(&.{ 1, K_DIM / 4 }, .uint32);
    const oq_g_s = try arena.allocTensor(&.{ 1, K_DIM / 64 }, .bfloat16);
    const oq_g_b = try arena.allocTensor(&.{ 1, K_DIM / 64 }, .bfloat16);

    fillCancelingSumData(
        x_all.hostSlice(u16).?,
        inds_all.hostSlice(u32).?,
        scores_all.hostSlice(u16).?,
        gate_all.hostSlice(u16).?,
        h4_w_gu.hostSlice(u8).?,
        h4_ms_gu.hostSlice(u64).?,
        h4_ws_gu.hostSlice(f32).?,
        h4_w_dn.hostSlice(u8).?,
        h4_ms_dn.hostSlice(u64).?,
        h4_ws_dn.hostSlice(f32).?,
        h8_w_gu.hostSlice(i8).?,
        h8_ws_gu.hostSlice(f32).?,
        h8_w_dn.hostSlice(i8).?,
        h8_ws_dn.hostSlice(f32).?,
        w_sgu.hostSlice(i8).?,
        ws_sgu.hostSlice(f32).?,
        w_sdn.hostSlice(i8).?,
        ws_sdn.hostSlice(f32).?,
        oq_w_gu_q.hostSlice(u32).?,
        oq_w_gu_s.hostSlice(u16).?,
        oq_w_gu_b.hostSlice(u16).?,
        oq_sg_q.hostSlice(u32).?,
        oq_sg_s.hostSlice(u16).?,
        oq_sg_b.hostSlice(u16).?,
        oq_su_q.hostSlice(u32).?,
        oq_su_s.hostSlice(u16).?,
        oq_su_b.hostSlice(u16).?,
        oq_w_dn_q.hostSlice(u32).?,
        oq_w_dn_s.hostSlice(u16).?,
        oq_w_dn_b.hostSlice(u16).?,
        oq_sd_q.hostSlice(u32).?,
        oq_sd_s.hostSlice(u16).?,
        oq_sd_b.hostSlice(u16).?,
        oq_g_q.hostSlice(u32).?,
        oq_g_s.hostSlice(u16).?,
        oq_g_b.hostSlice(u16).?,
    );
    fillCancelingSumHint4M8Ms(h4_m8_ms_gu.hostSlice(u8).?, h4_m8_ms_dn.hostSlice(u8).?);
    fillCancelingSumCodes(.hint5v2_s16d16, h5_w_gu.hostSlice(u8).?, h5_w_dn.hostSlice(u8).?, 0xB451);
    fillCancelingSumCodes(.hint6v2_s16d16, h6_w_gu.hostSlice(u8).?, h6_w_dn.hostSlice(u8).?, 0xB461);
    fillCancelingSumHint2(
        h2_w_gu.hostSlice(u8).?,
        h2_ms_gu.hostSlice(u8).?,
        h2_w_dn.hostSlice(u8).?,
        h2_ms_dn.hostSlice(u8).?,
    );
    fillCancelingSumCodes(.hint3v2_s16d16, h3_w_gu.hostSlice(u8).?, h3_w_dn.hostSlice(u8).?, 0xB431);

    const x_one = try arena.allocTensor(&.{ 1, K_DIM }, .bfloat16);
    const inds_one = try arena.allocTensor(&.{TOPK}, .uint32);
    const scores_one = try arena.allocTensor(&.{TOPK}, .bfloat16);
    const dec = try GuardedDecodeBufs.init(&arena, INTER, NS_DIM, H_DIM);

    const scratch_oq_ref = try arena.allocTensor(&.{ 1, TOPK * INTER + NS_DIM + 1 }, .bfloat16);
    const out_oq_ref = try arena.allocTensor(&.{ 1, H_DIM }, .bfloat16);

    const scratch = try GuardedVerifyScratch.init(&arena, INTER, NS_DIM);
    const act_cap = MAX_VERIFY_M * (TOPK * INTER + NS_DIM + 1);
    const act_ver = try Guarded1dBf16.init(&arena, act_cap);
    const out_ver = try GuardedOutBf16.init(&arena, MAX_VERIFY_M, H_DIM);

    const ref_routed_act = try std.testing.allocator.alloc(u16, MAX_VERIFY_M * TOPK * INTER);
    defer std.testing.allocator.free(ref_routed_act);
    const ref_shared_act = try std.testing.allocator.alloc(u16, MAX_VERIFY_M * NS_DIM);
    defer std.testing.allocator.free(ref_shared_act);
    const ref_gate = try std.testing.allocator.alloc(u16, MAX_VERIFY_M);
    defer std.testing.allocator.free(ref_gate);
    const ref_out = try std.testing.allocator.alloc(u16, MAX_VERIFY_M * H_DIM);
    defer std.testing.allocator.free(ref_out);

    for (packs) |pk| {
        var cancel_stream: n4.Stream = .{};
        var s2_differ: [2]usize = @splat(0);
        for (0..MAX_VERIFY_M) |r| {
            @memcpy(x_one.hostSlice(u16).?, x_all.hostSlice(u16).?[r * K_DIM ..][0..K_DIM]);
            @memcpy(inds_one.hostSlice(u32).?, inds_all.hostSlice(u32).?[r * TOPK ..][0..TOPK]);
            @memcpy(scores_one.hostSlice(u16).?, scores_all.hostSlice(u16).?[r * TOPK ..][0..TOPK]);
            dec.poison(CANARY_U16);
            dec.gate.payload()[0] = gate_all.hostSlice(u16).?[r];

            if (pk == .oq4e) {
                var cb_ref = try ctx.beginCommandBuffer(true);
                var enc_ref = try cb_ref.beginCompute();
                _ = try bf16_md.encodeGateUp(ctx.dev, &ctx.pipelines, &enc_ref, .{
                    .x_in = x_one,
                    .rhs = inds_one,
                    .routed_gu = .{ .w_q = oq_w_gu_q, .scales = oq_w_gu_s, .biases = oq_w_gu_b },
                    .shared = .{ .folded_q8g128_gate_q8g64 = .{
                        .shared_gate = .{ .w_q = oq_sg_q, .scales = oq_sg_s, .biases = oq_sg_b },
                        .shared_up = .{ .w_q = oq_su_q, .scales = oq_su_s, .biases = oq_su_b },
                        .shared_expert_gate = .{ .w_q = oq_g_q, .scales = oq_g_s, .biases = oq_g_b },
                    } },
                    .y_out = scratch_oq_ref,
                    .num_experts = E_TEST,
                    .ni_dim = INTER,
                    .ns_dim = NS_DIM,
                    .topk = TOPK,
                });
                enc_ref.memoryBarrierBuffers();
                _ = try bf16_md.encodeDownCombine(ctx.dev, &ctx.pipelines, &enc_ref, .{
                    .x_in = scratch_oq_ref,
                    .rhs = inds_one,
                    .scores = scores_one,
                    .routed_dn = .{ .w_q = oq_w_dn_q, .scales = oq_w_dn_s, .biases = oq_w_dn_b },
                    .shared = .{ .folded_q8g128 = .{ .w_q = oq_sd_q, .scales = oq_sd_s, .biases = oq_sd_b } },
                    .y_out = out_oq_ref,
                    .num_experts = E_TEST,
                    .ni_dim = INTER,
                    .ns_dim = NS_DIM,
                    .topk = TOPK,
                });
                enc_ref.end();
                _ = try cb_ref.commitAndWait();
            }

            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            _ = try moe_u.encodeMoeUnifiedDecodeS1(ctx.dev, &ctx.pipelines, &enc, .{
                .pack = pk,
                .k_dim = K_DIM,
                .inter = INTER,
                .ns = NS_DIM,
                .e_dim = E_TEST,
                .x_in = x_one,
                .inds = inds_one,
                .w_q = switch (pk) {
                    .hint4l, .hint4v2_s16d16 => h4_w_gu,
                    .hint2v2_g8m5 => h2_w_gu,
                    .hint5v2_s16d16 => h5_w_gu,
                    .hint6v2_s16d16 => h6_w_gu,
                    .hint3v2_s16d16 => h3_w_gu,
                    .hint8 => h8_w_gu,
                    .oq4e => oq_w_gu_q,
                },
                .w_ms = switch (pk) {
                    .hint4l => h4_ms_gu,
                    .hint3v2_s16d16, .hint4v2_s16d16, .hint5v2_s16d16, .hint6v2_s16d16 => h4_m8_ms_gu,
                    .hint2v2_g8m5 => h2_ms_gu,
                    .hint8, .oq4e => null,
                },
                .w_s = switch (pk) {
                    .hint4l, .hint2v2_g8m5, .hint3v2_s16d16, .hint4v2_s16d16, .hint5v2_s16d16, .hint6v2_s16d16 => h4_ws_gu,
                    .hint8 => h8_ws_gu,
                    .oq4e => null,
                },
                .w_scales = if (pk == .oq4e) oq_w_gu_s else null,
                .w_biases = if (pk == .oq4e) oq_w_gu_b else null,
                .w_sgu = if (pk != .oq4e) w_sgu else null,
                .ws_sgu = if (pk != .oq4e) ws_sgu else null,
                .sg_w_q = if (pk == .oq4e) oq_sg_q else null,
                .sg_w_scales = if (pk == .oq4e) oq_sg_s else null,
                .sg_w_biases = if (pk == .oq4e) oq_sg_b else null,
                .su_w_q = if (pk == .oq4e) oq_su_q else null,
                .su_w_scales = if (pk == .oq4e) oq_su_s else null,
                .su_w_biases = if (pk == .oq4e) oq_su_b else null,
                .g_w_q = if (pk == .oq4e) oq_g_q else null,
                .g_w_scales = if (pk == .oq4e) oq_g_s else null,
                .g_w_biases = if (pk == .oq4e) oq_g_b else null,
                .gate_out = if (pk == .oq4e) dec.gate_view else null,
                .sw_scratch_f32 = if (pk != .oq4e) dec.sw_view else null,
                .act_out = dec.act_view,
            });
            enc.memoryBarrierBuffers();
            _ = try moe_u.encodeMoeUnifiedDecodeS2(ctx.dev, &ctx.pipelines, &enc, .{
                .pack = pk,
                .h_dim = H_DIM,
                .inter = INTER,
                .ns = NS_DIM,
                .e_dim = E_TEST,
                .act_in = dec.act_view,
                .inds = inds_one,
                .scores = scores_one,
                .gate = dec.gate_view,
                .w_q = switch (pk) {
                    .hint4l, .hint4v2_s16d16 => h4_w_dn,
                    .hint2v2_g8m5 => h2_w_dn,
                    .hint5v2_s16d16 => h5_w_dn,
                    .hint6v2_s16d16 => h6_w_dn,
                    .hint3v2_s16d16 => h3_w_dn,
                    .hint8 => h8_w_dn,
                    .oq4e => oq_w_dn_q,
                },
                .w_ms = switch (pk) {
                    .hint4l => h4_ms_dn,
                    .hint3v2_s16d16, .hint4v2_s16d16, .hint5v2_s16d16, .hint6v2_s16d16 => h4_m8_ms_dn,
                    .hint2v2_g8m5 => h2_ms_dn,
                    .hint8, .oq4e => null,
                },
                .w_s = switch (pk) {
                    .hint4l, .hint2v2_g8m5, .hint3v2_s16d16, .hint4v2_s16d16, .hint5v2_s16d16, .hint6v2_s16d16 => h4_ws_dn,
                    .hint8 => h8_ws_dn,
                    .oq4e => null,
                },
                .w_scales = if (pk == .oq4e) oq_w_dn_s else null,
                .w_biases = if (pk == .oq4e) oq_w_dn_b else null,
                .w_sdn = if (pk != .oq4e) w_sdn else null,
                .ws_sdn = if (pk != .oq4e) ws_sdn else null,
                .sd_w_q = if (pk == .oq4e) oq_sd_q else null,
                .sd_w_scales = if (pk == .oq4e) oq_sd_s else null,
                .sd_w_biases = if (pk == .oq4e) oq_sd_b else null,
                .out = dec.out_view,
            });
            enc.end();
            _ = try cb.commitAndWait();

            try dec.assertUntouched(CANARY_U16, "b4_cancel_m1_decode_guard");
            const act_s = dec.act.payload();
            const out_s = dec.out.payload();
            if (pk == .oq4e) {
                const oq_as = scratch_oq_ref.hostSlice(u16).?;
                try std.testing.expectEqual(oq_as[TOPK * INTER + NS_DIM], dec.gate.payload()[0]);
                // B7: Assert folded gate lands near 0 so sigmoid_bf16(gate) != 0 and shared S2 is never hidden!
                const g_f32 = qs.bf16ToF32(dec.gate.payload()[0]);
                try std.testing.expect(std.math.isFinite(g_f32));
                const sig_bf = qs.bf16ToF32(qs.f32ToBf16(1.0 / (1.0 + @exp(-g_f32))));
                try std.testing.expect(sig_bf > 0.05);
                try std.testing.expectEqual(@as(usize, 0), countDiffsU16(oq_as[0 .. TOPK * INTER + NS_DIM], act_s, "b4_cancel_oq4e_m1_act_vs_served"));
                try std.testing.expectEqual(@as(usize, 0), countDiffsU16(out_oq_ref.hostSlice(u16).?, out_s, "b4_cancel_oq4e_m1_out_vs_served"));
                @memcpy(ref_routed_act[r * TOPK * INTER ..][0 .. TOPK * INTER], oq_as[0 .. TOPK * INTER]);
                @memcpy(ref_shared_act[r * NS_DIM ..][0..NS_DIM], oq_as[TOPK * INTER ..][0..NS_DIM]);
                ref_gate[r] = oq_as[TOPK * INTER + NS_DIM];
                @memcpy(ref_out[r * H_DIM ..][0..H_DIM], out_oq_ref.hostSlice(u16).?);
            } else {
                cancel_stream.updateSlice(u16, act_s);
                cancel_stream.updateSlice(u16, out_s);
                @memcpy(ref_routed_act[r * TOPK * INTER ..][0 .. TOPK * INTER], act_s[0 .. TOPK * INTER]);
                @memcpy(ref_shared_act[r * NS_DIM ..][0..NS_DIM], act_s[TOPK * INTER ..][0..NS_DIM]);
                @memcpy(ref_out[r * H_DIM ..][0..H_DIM], out_s);
            }
            // Confirm non-trivial finite outputs (neither saturated nor all-zero).
            var nonzero: usize = 0;
            for (out_s) |bv| {
                const fv = qs.bf16ToF32(bv);
                try std.testing.expect(std.math.isFinite(fv));
                if (fv != 0.0) nonzero += 1;
            }
            try std.testing.expect(nonzero > H_DIM / 2);

            if (isHint4M8(pk) and r < 2) {
                // Exact integer-level S1 sum-order check on the canceling-sum fixture:
                // verify raw f32 SwiGLU output (`dec.sw_view`) against independent host f32 S1 emulation
                // matching `h4_s1_dot16_wregs_f32` paired order + `dg0 + dg1` + `fma(..., ws[g], acc)` +
                // 32-lane butterfly sum + `swiglu_f32_hint`, plus direct S2 exact-order CPU oracle on `out_s`.
                const sw_got = dec.sw_view.hostSlice(f32).?;
                const x_row = x_one.hostSlice(u16).?;
                const inds_row = inds_one.hostSlice(u32).?;
                const w_gu_s = switch (pk) {
                    .hint2v2_g8m5 => h2_w_gu.hostSlice(u8).?,
                    .hint4v2_s16d16 => h4_w_gu.hostSlice(u8).?,
                    .hint5v2_s16d16 => h5_w_gu.hostSlice(u8).?,
                    .hint6v2_s16d16 => h6_w_gu.hostSlice(u8).?,
                    .hint3v2_s16d16 => h3_w_gu.hostSlice(u8).?,
                    .hint4l, .hint8, .oq4e => unreachable,
                };
                const ms_gu_s = if (pk == .hint2v2_g8m5) h2_ms_gu.hostSlice(u8).? else h4_m8_ms_gu.hostSlice(u8).?;
                const ws_gu_s = h4_ws_gu.hostSlice(f32).?;
                const w_dn_s = switch (pk) {
                    .hint2v2_g8m5 => h2_w_dn.hostSlice(u8).?,
                    .hint4v2_s16d16 => h4_w_dn.hostSlice(u8).?,
                    .hint5v2_s16d16 => h5_w_dn.hostSlice(u8).?,
                    .hint6v2_s16d16 => h6_w_dn.hostSlice(u8).?,
                    .hint3v2_s16d16 => h3_w_dn.hostSlice(u8).?,
                    .hint4l, .hint8, .oq4e => unreachable,
                };
                const ms_dn_s = if (pk == .hint2v2_g8m5) h2_ms_dn.hostSlice(u8).? else h4_m8_ms_dn.hostSlice(u8).?;
                for (0..TOPK) |slot| {
                    const ex: usize = inds_row[slot];
                    for (0..INTER) |col| {
                        const got_v = sw_got[slot * INTER + col];
                        const want_v = cpuHint4v2S1SwigluExactOrderF32(
                            pk,
                            x_row,
                            w_gu_s,
                            ms_gu_s,
                            ws_gu_s,
                            ex,
                            col,
                            INTER,
                            K_DIM,
                        );
                        try std.testing.expect(std.math.isFinite(got_v));
                        // Host @exp vs metal::exp can differ by <= 1..2 f32 ULPs on sigmoid;
                        // canceling sums are ~O(1), so a wrong dot/reduction order shifts by >= 1e-2.
                        try std.testing.expect(@abs(got_v - want_v) <= @max(@as(f32, 1e-4), @abs(want_v) * 1e-5));
                    }
                }
                for ([_]S2SumOrder{ .kernel, .reversed }) |order| {
                    for (0..H_DIM) |col| {
                        const want_bf = cpuHint4v2S2ExactOrderBf16(
                            pk,
                            INTER,
                            NS_DIM,
                            act_s[0 .. TOPK * INTER],
                            act_s[TOPK * INTER ..][0..NS_DIM],
                            inds_row,
                            scores_one.hostSlice(u16).?,
                            gate_all.hostSlice(u16).?[r],
                            w_dn_s,
                            ms_dn_s,
                            h4_ws_dn.hostSlice(f32).?,
                            w_sdn.hostSlice(i8).?,
                            ws_sdn.hostSlice(f32).?,
                            col,
                            order,
                        );
                        s2_differ[@backingInt(order)] += @intFromBool(want_bf != out_s[col]);
                    }
                }
            }
        }
        if (isHint4M8(pk)) {
            std.debug.print("  [S2 EXACT {t}] canceling sums: {d} values differ, {d} with the order reversed\n", .{ pk, s2_differ[0], s2_differ[1] });
            try std.testing.expectEqual(@as(usize, 0), s2_differ[@backingInt(S2SumOrder.kernel)]);
            try std.testing.expect(s2_differ[@backingInt(S2SumOrder.reversed)] > 0);
        }
        switch (pk) {
            .hint4l => try n4.expectHexKey("moe_h4_cancel", cancel_stream.finalHex()),
            .hint2v2_g8m5, .hint3v2_s16d16, .hint4v2_s16d16, .hint5v2_s16d16, .hint6v2_s16d16 => {}, // verified per-row against exact host S1 sum-order + S2 exact-order CPU oracle above
            .hint8 => try n4.expectHexKey("moe_h8_cancel", cancel_stream.finalHex()),
            .oq4e => {},
        }

        // B4: Check every verify width M = 2..8, 9, 16 natively (Form 2 HINT8/HINT4L & Form 1 oQ4e)!
        for ([_]usize{ 2, 3, 4, 5, 6, 7, 8, 9, 16 }) |m| {
            const row_stride: usize = TOPK * INTER + NS_DIM + @as(usize, if (pk == .oq4e) 1 else 0);
            scratch.poison();
            act_ver.poison(CANARY_U16);
            out_ver.poison(CANARY_U16);

            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            _ = try moe_u.encodeMoeUnifiedVerify(ctx.dev, &ctx.pipelines, &enc, .{
                .pack = pk,
                .m_rows = @intCast(m),
                .k_dim = K_DIM,
                .h_dim = H_DIM,
                .inter = INTER,
                .ns = NS_DIM,
                .e_dim = E_TEST,
                .x_in = try x_all.sliceDim0(0, m),
                .inds = try inds_all.sliceDim0(0, m * TOPK),
                .scores = try scores_all.sliceDim0(0, m * TOPK),
                .gate = if (pk == .oq4e) null else try gate_all.sliceDim0(0, m),
                .w_gu_q = switch (pk) {
                    .hint4l, .hint4v2_s16d16 => h4_w_gu,
                    .hint2v2_g8m5 => h2_w_gu,
                    .hint5v2_s16d16 => h5_w_gu,
                    .hint6v2_s16d16 => h6_w_gu,
                    .hint3v2_s16d16 => h3_w_gu,
                    .hint8 => h8_w_gu,
                    .oq4e => oq_w_gu_q,
                },
                .w_gu_ms = switch (pk) {
                    .hint4l => h4_ms_gu,
                    .hint3v2_s16d16, .hint4v2_s16d16, .hint5v2_s16d16, .hint6v2_s16d16 => h4_m8_ms_gu,
                    .hint2v2_g8m5 => h2_ms_gu,
                    .hint8, .oq4e => null,
                },
                .w_gu_s = switch (pk) {
                    .hint4l, .hint2v2_g8m5, .hint3v2_s16d16, .hint4v2_s16d16, .hint5v2_s16d16, .hint6v2_s16d16 => h4_ws_gu,
                    .hint8 => h8_ws_gu,
                    .oq4e => null,
                },
                .w_gu_scales = if (pk == .oq4e) oq_w_gu_s else null,
                .w_gu_biases = if (pk == .oq4e) oq_w_gu_b else null,
                .w_sgu = if (pk != .oq4e) w_sgu else null,
                .ws_sgu = if (pk != .oq4e) ws_sgu else null,
                .sg_w_q = if (pk == .oq4e) oq_sg_q else null,
                .sg_w_scales = if (pk == .oq4e) oq_sg_s else null,
                .sg_w_biases = if (pk == .oq4e) oq_sg_b else null,
                .su_w_q = if (pk == .oq4e) oq_su_q else null,
                .su_w_scales = if (pk == .oq4e) oq_su_s else null,
                .su_w_biases = if (pk == .oq4e) oq_su_b else null,
                .g_w_q = if (pk == .oq4e) oq_g_q else null,
                .g_w_scales = if (pk == .oq4e) oq_g_s else null,
                .g_w_biases = if (pk == .oq4e) oq_g_b else null,
                .w_dn_q = switch (pk) {
                    .hint4l, .hint4v2_s16d16 => h4_w_dn,
                    .hint2v2_g8m5 => h2_w_dn,
                    .hint5v2_s16d16 => h5_w_dn,
                    .hint6v2_s16d16 => h6_w_dn,
                    .hint3v2_s16d16 => h3_w_dn,
                    .hint8 => h8_w_dn,
                    .oq4e => oq_w_dn_q,
                },
                .w_dn_ms = switch (pk) {
                    .hint4l => h4_ms_dn,
                    .hint3v2_s16d16, .hint4v2_s16d16, .hint5v2_s16d16, .hint6v2_s16d16 => h4_m8_ms_dn,
                    .hint2v2_g8m5 => h2_ms_dn,
                    .hint8, .oq4e => null,
                },
                .w_dn_s = switch (pk) {
                    .hint4l, .hint2v2_g8m5, .hint3v2_s16d16, .hint4v2_s16d16, .hint5v2_s16d16, .hint6v2_s16d16 => h4_ws_dn,
                    .hint8 => h8_ws_dn,
                    .oq4e => null,
                },
                .w_dn_scales = if (pk == .oq4e) oq_w_dn_s else null,
                .w_dn_biases = if (pk == .oq4e) oq_w_dn_b else null,
                .w_sdn = if (pk != .oq4e) w_sdn else null,
                .ws_sdn = if (pk != .oq4e) ws_sdn else null,
                .sd_w_q = if (pk == .oq4e) oq_sd_q else null,
                .sd_w_scales = if (pk == .oq4e) oq_sd_s else null,
                .sd_w_biases = if (pk == .oq4e) oq_sd_b else null,
                .sw_scratch_f32 = if (pk != .oq4e) scratch.sw_ver else null,
                .act_scratch = try act_ver.slice(act_cap),
                .out = try out_ver.slice(m),
            });
            enc.end();
            _ = try cb.commitAndWait();

            try scratch.assertHeadTail(if (pk == .oq4e) 0 else m * (TOPK * INTER + NS_DIM), "b4_cancel_scratch");
            if (moe_u.useFusedMidS2(pk, null, @intCast(m), INTER, NS_DIM)) {
                try act_ver.assertHeadTail(0, CANARY_U16, "b4_cancel_fused_act_untouched");
            } else {
                try expectAllRowsActEqual(pk, m, ref_routed_act, ref_shared_act, if (pk == .oq4e) ref_gate[0..m] else null, act_ver.payload(), INTER, NS_DIM, "b4_cancel_s1_routed", "b4_cancel_s1_shared");
                try act_ver.assertHeadTail(m * row_stride, CANARY_U16, "b4_cancel_act_guard");
            }
            try std.testing.expectEqual(@as(usize, 0), countDiffsU16(ref_out[0 .. m * H_DIM], out_ver.payload()[0 .. m * H_DIM], "b4_cancel_s2_out"));
            try out_ver.assertHeadTail(m, CANARY_U16, "b4_cancel_out_guard");
        }
    }
}

test "moe unified parity: oQ4e prewarm completeness (max_m=1 warms all 8 Form-1 PSOs -> 0 late compiles across M=2..16)" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    if (!isNaxMetal(&ctx)) return error.SkipZigTest;

    var arena = try ctx.createArena(192 * 1024 * 1024);
    defer arena.deinit();

    const x_all = try arena.allocTensor(&.{ MAX_VERIFY_M, K_DIM }, .bfloat16);
    const inds_all = try arena.allocTensor(&.{MAX_VERIFY_M * TOPK}, .uint32);
    const scores_all = try arena.allocTensor(&.{MAX_VERIFY_M * TOPK}, .bfloat16);
    const gate_dummy = try arena.allocTensor(&.{MAX_VERIFY_M}, .bfloat16);
    const w_gu_q = try arena.allocTensor(&.{ E_TEST, 2 * INTER, K_DIM / 8 }, .uint32);
    const w_gu_s = try arena.allocTensor(&.{ E_TEST, 2 * INTER, K_DIM / 64 }, .bfloat16);
    const w_gu_b = try arena.allocTensor(&.{ E_TEST, 2 * INTER, K_DIM / 64 }, .bfloat16);
    const sg_w_q = try arena.allocTensor(&.{ NS_DIM, K_DIM / 4 }, .uint32);
    const sg_w_s = try arena.allocTensor(&.{ NS_DIM, K_DIM / 128 }, .bfloat16);
    const sg_w_b = try arena.allocTensor(&.{ NS_DIM, K_DIM / 128 }, .bfloat16);
    const su_w_q = try arena.allocTensor(&.{ NS_DIM, K_DIM / 4 }, .uint32);
    const su_w_s = try arena.allocTensor(&.{ NS_DIM, K_DIM / 128 }, .bfloat16);
    const su_w_b = try arena.allocTensor(&.{ NS_DIM, K_DIM / 128 }, .bfloat16);
    const g_w_q = try arena.allocTensor(&.{ 1, K_DIM / 4 }, .uint32);
    const g_w_s = try arena.allocTensor(&.{ 1, K_DIM / 64 }, .bfloat16);
    const g_w_b = try arena.allocTensor(&.{ 1, K_DIM / 64 }, .bfloat16);
    const g_w_bf16 = try arena.allocTensor(&.{ 1, K_DIM }, .bfloat16);
    const w_dn_q = try arena.allocTensor(&.{ E_TEST, H_DIM, INTER / 8 }, .uint32);
    const w_dn_s = try arena.allocTensor(&.{ E_TEST, H_DIM, INTER / 64 }, .bfloat16);
    const w_dn_b = try arena.allocTensor(&.{ E_TEST, H_DIM, INTER / 64 }, .bfloat16);
    const sd_w_q = try arena.allocTensor(&.{ H_DIM, NS_DIM / 4 }, .uint32);
    const sd_w_s = try arena.allocTensor(&.{ H_DIM, NS_DIM / 128 }, .bfloat16);
    const sd_w_b = try arena.allocTensor(&.{ H_DIM, NS_DIM / 128 }, .bfloat16);
    const oq_stride = TOPK * INTER + NS_DIM + 1;
    const act_buf = try arena.allocTensor(&.{MAX_VERIFY_M * oq_stride}, .bfloat16);
    const out_buf = try arena.allocTensor(&.{ MAX_VERIFY_M, H_DIM }, .bfloat16);

    fillBf16(x_all.hostSlice(u16).?, 0xD101, 0.5);
    fillCollidingRoutes(inds_all.hostSlice(u32).?, scores_all.hostSlice(u16).?, gate_dummy.hostSlice(u16).?, MAX_VERIFY_M, 0xD102);

    // 1. max_m = 1 (matching qwen4's maxUnifiedM(.oq4e) == 1) warms all 9 oQ4e pipelines (including
    //    fused-router S1 and both _m4 GateUp PSOs); running M = 2, 3, 4, 5, 8, 16 (both Q8-G64 and BF16 gates) must
    //    compile ZERO late pipelines in a dedicated cache.
    {
        var pc16: qs.PipelineCache = .init(std.testing.allocator);
        defer pc16.deinit();
        const warmed16 = try moe_u.prewarmMoeUnifiedPack(ctx.dev, &pc16, .oq4e, .{
            .k_dim = K_DIM,
            .h_dim = H_DIM,
            .inter = INTER,
            .ns = NS_DIM,
            .e_dim = E_TEST,
            .max_m = 1,
        });
        try std.testing.expectEqual(@as(u32, 9), warmed16);
        try std.testing.expectEqual(@as(usize, 9), pc16.map.count());
        const rt_after_prewarm = ctx.dev.runtimeCompileCount();

        for ([_]usize{ 2, 3, 4, 5, 8, 16 }) |m| {
            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            _ = try moe_u.encodeMoeUnifiedVerify(ctx.dev, &pc16, &enc, .{
                .pack = .oq4e,
                .m_rows = @intCast(m),
                .k_dim = K_DIM,
                .h_dim = H_DIM,
                .inter = INTER,
                .ns = NS_DIM,
                .e_dim = E_TEST,
                .x_in = try x_all.sliceDim0(0, m),
                .inds = try inds_all.sliceDim0(0, m * TOPK),
                .scores = try scores_all.sliceDim0(0, m * TOPK),
                .w_gu_q = w_gu_q,
                .w_gu_scales = w_gu_s,
                .w_gu_biases = w_gu_b,
                .sg_w_q = sg_w_q,
                .sg_w_scales = sg_w_s,
                .sg_w_biases = sg_w_b,
                .su_w_q = su_w_q,
                .su_w_scales = su_w_s,
                .su_w_biases = su_w_b,
                .g_w_q = g_w_q,
                .g_w_scales = g_w_s,
                .g_w_biases = g_w_b,
                .w_dn_q = w_dn_q,
                .w_dn_scales = w_dn_s,
                .w_dn_biases = w_dn_b,
                .sd_w_q = sd_w_q,
                .sd_w_scales = sd_w_s,
                .sd_w_biases = sd_w_b,
                .act_scratch = act_buf,
                .out = try out_buf.sliceDim0(0, m),
            });
            enc.memoryBarrierBuffers();
            _ = try moe_u.encodeMoeUnifiedVerify(ctx.dev, &pc16, &enc, .{
                .pack = .oq4e,
                .m_rows = @intCast(m),
                .k_dim = K_DIM,
                .h_dim = H_DIM,
                .inter = INTER,
                .ns = NS_DIM,
                .e_dim = E_TEST,
                .x_in = try x_all.sliceDim0(0, m),
                .inds = try inds_all.sliceDim0(0, m * TOPK),
                .scores = try scores_all.sliceDim0(0, m * TOPK),
                .w_gu_q = w_gu_q,
                .w_gu_scales = w_gu_s,
                .w_gu_biases = w_gu_b,
                .sg_w_q = sg_w_q,
                .sg_w_scales = sg_w_s,
                .sg_w_biases = sg_w_b,
                .su_w_q = su_w_q,
                .su_w_scales = su_w_s,
                .su_w_biases = su_w_b,
                .g_w_bf16 = g_w_bf16,
                .w_dn_q = w_dn_q,
                .w_dn_scales = w_dn_s,
                .w_dn_biases = w_dn_b,
                .sd_w_q = sd_w_q,
                .sd_w_scales = sd_w_s,
                .sd_w_biases = sd_w_b,
                .act_scratch = act_buf,
                .out = try out_buf.sliceDim0(0, m),
            });
            enc.end();
            _ = try cb.commitAndWait();
        }
        try std.testing.expectEqual(@as(usize, 9), pc16.map.count());
        try std.testing.expectEqual(rt_after_prewarm, ctx.dev.runtimeCompileCount());
    }

    // 2. max_m = 16 also warms exactly the same 9 Form-1 oQ4e pipelines (including both _m4 bundles).
    {
        var pc_full: qs.PipelineCache = .init(std.testing.allocator);
        defer pc_full.deinit();
        const warmed_full = try moe_u.prewarmMoeUnifiedPack(ctx.dev, &pc_full, .oq4e, .{
            .k_dim = K_DIM,
            .h_dim = H_DIM,
            .inter = INTER,
            .ns = NS_DIM,
            .e_dim = E_TEST,
            .max_m = 16,
        });
        try std.testing.expectEqual(@as(u32, 9), warmed_full);
        try std.testing.expectEqual(@as(usize, 9), pc_full.map.count());
        _ = try pc_full.getOrCompileBundle(ctx.dev, bf16_md.bundle_gu_q8g128_g_q8g64_m4);
        _ = try pc_full.getOrCompileBundle(ctx.dev, bf16_md.bundle_gu_q8g128_g_bf16_m4);
        try std.testing.expectEqual(@as(usize, 9), pc_full.map.count());
    }
}

test "moe unified parity: oQ4e Form-1 dense BF16 gate (g_w_bf16) M=2,3,4,5,8,9,16 0-ULP + fail-closed contract" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    if (!isNaxMetal(&ctx)) return error.SkipZigTest;

    const warmed = try moe_u.prewarmMoeUnifiedPack(ctx.dev, &ctx.pipelines, .oq4e, .{
        .k_dim = K_DIM,
        .h_dim = H_DIM,
        .inter = INTER,
        .ns = NS_DIM,
        .e_dim = E_TEST,
    });
    try std.testing.expectEqual(@as(u32, 9), warmed);

    var arena = try ctx.createArena(192 * 1024 * 1024);
    defer arena.deinit();

    const x_all = try arena.allocTensor(&.{ MAX_VERIFY_M, K_DIM }, .bfloat16);
    const inds_all = try arena.allocTensor(&.{MAX_VERIFY_M * TOPK}, .uint32);
    const scores_all = try arena.allocTensor(&.{MAX_VERIFY_M * TOPK}, .bfloat16);
    const gate_dummy = try arena.allocTensor(&.{MAX_VERIFY_M}, .bfloat16);

    const w_gu_q = try arena.allocTensor(&.{ E_TEST, 2 * INTER, K_DIM / 8 }, .uint32);
    const w_gu_s = try arena.allocTensor(&.{ E_TEST, 2 * INTER, K_DIM / 64 }, .bfloat16);
    const w_gu_b = try arena.allocTensor(&.{ E_TEST, 2 * INTER, K_DIM / 64 }, .bfloat16);
    const sg_w_q = try arena.allocTensor(&.{ NS_DIM, K_DIM / 4 }, .uint32);
    const sg_w_s = try arena.allocTensor(&.{ NS_DIM, K_DIM / 128 }, .bfloat16);
    const sg_w_b = try arena.allocTensor(&.{ NS_DIM, K_DIM / 128 }, .bfloat16);
    const su_w_q = try arena.allocTensor(&.{ NS_DIM, K_DIM / 4 }, .uint32);
    const su_w_s = try arena.allocTensor(&.{ NS_DIM, K_DIM / 128 }, .bfloat16);
    const su_w_b = try arena.allocTensor(&.{ NS_DIM, K_DIM / 128 }, .bfloat16);
    const g_w_bf16 = try arena.allocTensor(&.{ 1, K_DIM }, .bfloat16);
    const g_w_bf16_bad_shape = try arena.allocTensor(&.{ 1, K_DIM / 2 }, .bfloat16);
    const g_w_f32_bad_dtype = try arena.allocTensor(&.{ 1, K_DIM }, .float32);
    const g_w_q = try arena.allocTensor(&.{ 1, K_DIM / 4 }, .uint32);
    const g_w_s = try arena.allocTensor(&.{ 1, K_DIM / 64 }, .bfloat16);
    const g_w_b = try arena.allocTensor(&.{ 1, K_DIM / 64 }, .bfloat16);

    const w_dn_q = try arena.allocTensor(&.{ E_TEST, H_DIM, INTER / 8 }, .uint32);
    const w_dn_s = try arena.allocTensor(&.{ E_TEST, H_DIM, INTER / 64 }, .bfloat16);
    const w_dn_b = try arena.allocTensor(&.{ E_TEST, H_DIM, INTER / 64 }, .bfloat16);
    const sd_w_q = try arena.allocTensor(&.{ H_DIM, NS_DIM / 4 }, .uint32);
    const sd_w_s = try arena.allocTensor(&.{ H_DIM, NS_DIM / 128 }, .bfloat16);
    const sd_w_b = try arena.allocTensor(&.{ H_DIM, NS_DIM / 128 }, .bfloat16);

    fillBf16(x_all.hostSlice(u16).?, 0x6B01, 0.5);
    fillCollidingRoutes(inds_all.hostSlice(u32).?, scores_all.hostSlice(u16).?, gate_dummy.hostSlice(u16).?, MAX_VERIFY_M, 0x6B02);
    fillU32(w_gu_q.hostSlice(u32).?, 0x6B03);
    fillBf16(w_gu_s.hostSlice(u16).?, 0x6B04, 0.02);
    fillBf16(w_gu_b.hostSlice(u16).?, 0x6B05, 0.02);
    fillU32(sg_w_q.hostSlice(u32).?, 0x6B06);
    fillBf16(sg_w_s.hostSlice(u16).?, 0x6B07, 0.01);
    fillBf16(sg_w_b.hostSlice(u16).?, 0x6B08, 0.01);
    fillU32(su_w_q.hostSlice(u32).?, 0x6B09);
    fillBf16(su_w_s.hostSlice(u16).?, 0x6B0A, 0.01);
    fillBf16(su_w_b.hostSlice(u16).?, 0x6B0B, 0.01);
    // Keep dense BF16 gate weights small so dot(x, g_w_bf16) stays near 0.0 -> sigmoid(gate) ~ 0.5 > 0.05.
    fillBf16(g_w_bf16.hostSlice(u16).?, 0x6B0C, 0.02);
    fillU32(g_w_q.hostSlice(u32).?, 0x6B0D);
    fillBf16(g_w_s.hostSlice(u16).?, 0x6B0E, 0.01);
    fillBf16(g_w_b.hostSlice(u16).?, 0x6B0F, 0.01);
    fillU32(w_dn_q.hostSlice(u32).?, 0x6B10);
    fillBf16(w_dn_s.hostSlice(u16).?, 0x6B11, 0.02);
    fillBf16(w_dn_b.hostSlice(u16).?, 0x6B12, 0.02);
    fillU32(sd_w_q.hostSlice(u32).?, 0x6B13);
    fillBf16(sd_w_s.hostSlice(u16).?, 0x6B14, 0.01);
    fillBf16(sd_w_b.hostSlice(u16).?, 0x6B15, 0.01);

    const oq_stride = TOPK * INTER + NS_DIM + 1;
    const act_cap = MAX_VERIFY_M * oq_stride;
    const ref_scratch = try arena.allocTensor(&.{ MAX_VERIFY_M, oq_stride }, .bfloat16);
    const ref_out = try arena.allocTensor(&.{ MAX_VERIFY_M, H_DIM }, .bfloat16);
    const act_ver = try Guarded1dBf16.init(&arena, act_cap);
    const out_ver = try GuardedOutBf16.init(&arena, MAX_VERIFY_M, H_DIM);

    // 1. Fail-closed contract refusal checks BEFORE launch (neither gate, both gates, partial Q8 gate, bad shape/dtype).
    {
        const base_spec: moe_u.MoeUnifiedVerifySpec = .{
            .pack = .oq4e,
            .m_rows = 4,
            .k_dim = K_DIM,
            .h_dim = H_DIM,
            .inter = INTER,
            .ns = NS_DIM,
            .e_dim = E_TEST,
            .x_in = try x_all.sliceDim0(0, 4),
            .inds = try inds_all.sliceDim0(0, 4 * TOPK),
            .scores = try scores_all.sliceDim0(0, 4 * TOPK),
            .w_gu_q = w_gu_q,
            .w_gu_scales = w_gu_s,
            .w_gu_biases = w_gu_b,
            .sg_w_q = sg_w_q,
            .sg_w_scales = sg_w_s,
            .sg_w_biases = sg_w_b,
            .su_w_q = su_w_q,
            .su_w_scales = su_w_s,
            .su_w_biases = su_w_b,
            .w_dn_q = w_dn_q,
            .w_dn_scales = w_dn_s,
            .w_dn_biases = w_dn_b,
            .sd_w_q = sd_w_q,
            .sd_w_scales = sd_w_s,
            .sd_w_biases = sd_w_b,
            .act_scratch = try act_ver.slice(4 * oq_stride),
            .out = try out_ver.slice(4),
        };

        act_ver.poison(CANARY_U16);
        out_ver.poison(CANARY_U16);

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        // Neither g_w_bf16 nor g_w_q supplied -> fail-closed InvalidShape.
        try std.testing.expectError(error.InvalidShape, moe_u.encodeMoeUnifiedVerify(ctx.dev, &ctx.pipelines, &enc, base_spec));
        // Both g_w_bf16 and g_w_q supplied -> fail-closed InvalidShape.
        var both_spec = base_spec;
        both_spec.g_w_bf16 = g_w_bf16;
        both_spec.g_w_q = g_w_q;
        both_spec.g_w_scales = g_w_s;
        both_spec.g_w_biases = g_w_b;
        try std.testing.expectError(error.InvalidShape, moe_u.encodeMoeUnifiedVerify(ctx.dev, &ctx.pipelines, &enc, both_spec));
        // Partial Q8-G64 gate (missing scales/biases) -> fail-closed InvalidShape.
        var partial_spec = base_spec;
        partial_spec.g_w_q = g_w_q;
        try std.testing.expectError(error.InvalidShape, moe_u.encodeMoeUnifiedVerify(ctx.dev, &ctx.pipelines, &enc, partial_spec));
        // Wrong g_w_bf16 shape -> fail-closed InvalidShape.
        var bad_shape_spec = base_spec;
        bad_shape_spec.g_w_bf16 = g_w_bf16_bad_shape;
        try std.testing.expectError(error.InvalidShape, moe_u.encodeMoeUnifiedVerify(ctx.dev, &ctx.pipelines, &enc, bad_shape_spec));
        // Wrong g_w_bf16 dtype -> fail-closed InvalidDType.
        var bad_dtype_spec = base_spec;
        bad_dtype_spec.g_w_bf16 = g_w_f32_bad_dtype;
        try std.testing.expectError(error.InvalidDType, moe_u.encodeMoeUnifiedVerify(ctx.dev, &ctx.pipelines, &enc, bad_dtype_spec));
        enc.end();
        _ = try cb.commitAndWait();

        // Confirm zero GPU writes occurred on any refused call.
        try act_ver.assertHeadTail(0, CANARY_U16, "oq4e_bf16_gate_refused_act");
        try out_ver.assertHeadTail(0, CANARY_U16, "oq4e_bf16_gate_refused_out");
    }

    // 2. 0-ULP parity across M = 2, 3, 4, 5, 8, 9, 16 against served `nax_bf16.moe_decode` with `g_w_bf16`.
    const bf16_cache_cnt_before = ctx.pipelines.map.count();
    const bf16_rt_before = ctx.dev.runtimeCompileCount();
    for ([_]usize{ 2, 3, 4, 5, 8, 9, 16 }) |m| {
        const x_m = try x_all.sliceDim0(0, m);
        const inds_m = try inds_all.sliceDim0(0, m * TOPK);
        const scores_m = try scores_all.sliceDim0(0, m * TOPK);
        const ref_h_m = try ref_scratch.sliceDim0(0, m);
        const ref_out_m = try ref_out.sliceDim0(0, m);

        @memset(ref_scratch.hostSlice(u16).?, 0);
        @memset(ref_out.hostSlice(u16).?, 0);
        {
            var cb_ref = try ctx.beginCommandBuffer(true);
            var enc_ref = try cb_ref.beginCompute();
            _ = try bf16_md.encodeGateUp(ctx.dev, &ctx.pipelines, &enc_ref, .{
                .x_in = x_m,
                .rhs = inds_m,
                .routed_gu = .{ .w_q = w_gu_q, .scales = w_gu_s, .biases = w_gu_b },
                .shared = .{ .folded_q8g128_gate_bf16 = .{
                    .shared_gate = .{ .w_q = sg_w_q, .scales = sg_w_s, .biases = sg_w_b },
                    .shared_up = .{ .w_q = su_w_q, .scales = su_w_s, .biases = su_w_b },
                    .shared_expert_gate_bf16 = g_w_bf16,
                } },
                .y_out = ref_h_m,
                .num_experts = E_TEST,
                .ni_dim = INTER,
                .ns_dim = NS_DIM,
                .topk = TOPK,
            });
            enc_ref.memoryBarrierBuffers();
            _ = try bf16_md.encodeDownCombine(ctx.dev, &ctx.pipelines, &enc_ref, .{
                .x_in = ref_h_m,
                .rhs = inds_m,
                .scores = scores_m,
                .routed_dn = .{ .w_q = w_dn_q, .scales = w_dn_s, .biases = w_dn_b },
                .shared = .{ .folded_q8g128 = .{ .w_q = sd_w_q, .scales = sd_w_s, .biases = sd_w_b } },
                .y_out = ref_out_m,
                .num_experts = E_TEST,
                .ni_dim = INTER,
                .ns_dim = NS_DIM,
                .topk = TOPK,
            });
            enc_ref.end();
            _ = try cb_ref.commitAndWait();
        }

        act_ver.poison(CANARY_U16);
        out_ver.poison(CANARY_U16);
        {
            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            _ = try moe_u.encodeMoeUnifiedVerify(ctx.dev, &ctx.pipelines, &enc, .{
                .pack = .oq4e,
                .m_rows = @intCast(m),
                .k_dim = K_DIM,
                .h_dim = H_DIM,
                .inter = INTER,
                .ns = NS_DIM,
                .e_dim = E_TEST,
                .x_in = x_m,
                .inds = inds_m,
                .scores = scores_m,
                .w_gu_q = w_gu_q,
                .w_gu_scales = w_gu_s,
                .w_gu_biases = w_gu_b,
                .sg_w_q = sg_w_q,
                .sg_w_scales = sg_w_s,
                .sg_w_biases = sg_w_b,
                .su_w_q = su_w_q,
                .su_w_scales = su_w_s,
                .su_w_biases = su_w_b,
                .g_w_bf16 = g_w_bf16,
                .w_dn_q = w_dn_q,
                .w_dn_scales = w_dn_s,
                .w_dn_biases = w_dn_b,
                .sd_w_q = sd_w_q,
                .sd_w_scales = sd_w_s,
                .sd_w_biases = sd_w_b,
                .act_scratch = try act_ver.slice(act_cap),
                .out = try out_ver.slice(m),
            });
            enc.end();
            _ = try cb.commitAndWait();
        }

        const av = act_ver.payload();
        const ov = out_ver.payload();
        try std.testing.expectEqual(@as(usize, 0), countDiffsU16(ref_scratch.hostSlice(u16).?[0 .. m * oq_stride], av[0 .. m * oq_stride], "oq4e_bf16_gate_act"));
        try std.testing.expectEqual(@as(usize, 0), countDiffsU16(ref_out.hostSlice(u16).?[0 .. m * H_DIM], ov[0 .. m * H_DIM], "oq4e_bf16_gate_out"));

        // Verify non-trivial shared gate contribution on every row: finite gate AND sigmoid_bf16(gate) > 0.05.
        for (0..m) |r| {
            const g_f32 = qs.bf16ToF32(av[r * oq_stride + TOPK * INTER + NS_DIM]);
            try std.testing.expect(std.math.isFinite(g_f32));
            const sig = 1.0 / (1.0 + @exp(-g_f32));
            try std.testing.expect(sig > 0.05);
        }
        var nonzero: usize = 0;
        for (ov[0 .. m * H_DIM]) |bv| {
            const fv = qs.bf16ToF32(bv);
            try std.testing.expect(std.math.isFinite(fv));
            if (fv != 0.0) nonzero += 1;
        }
        try std.testing.expect(nonzero > (m * H_DIM) / 2);

        try act_ver.assertHeadTail(m * oq_stride, CANARY_U16, "oq4e_bf16_gate_act_guard");
        try out_ver.assertHeadTail(m, CANARY_U16, "oq4e_bf16_gate_out_guard");
    }
    try std.testing.expectEqual(bf16_cache_cnt_before, ctx.pipelines.map.count());
    try std.testing.expectEqual(bf16_rt_before, ctx.dev.runtimeCompileCount());
}

// =============================================================================
// Fused-Router S1 Prologue: 0-ULP Whole-MoE-Step + Adversarial Edge-Case Gates
// =============================================================================

/// Exact verbatim reference of `qwen4_moe_router_topk_mlx_bf16` (`MoeRouterTopkMlxCore`),
/// compiled in `.mlx_safe` to prove 0-ULP bit-exact parity for oQ4e fused-router S1.
const OQ4E_ROUTER_REF_MSL: []const u8 =
    \\#include <metal_stdlib>
    \\#include <metal_simdgroup>
    \\using namespace metal;
    \\static inline uint4 ref_keys(float4 p, uint e, uint num_e) {
    \\    const uint4 idx = uint4(e, e + 1u, e + 2u, e + 3u);
    \\    const uint4 bits = uint4(
    \\        as_type<ushort>(static_cast<bfloat>(p.x)), as_type<ushort>(static_cast<bfloat>(p.y)),
    \\        as_type<ushort>(static_cast<bfloat>(p.z)), as_type<ushort>(static_cast<bfloat>(p.w)));
    \\    return select(uint4(0u), ((bits + 1u) << 8u) | idx, idx < num_e);
    \\}
    \\static inline float4 ref_load4(const device bfloat* l, uint e, uint num_e) {
    \\    float4 v = float4(-INFINITY);
    \\    if (e + 4u <= num_e) return float4(float(l[e]), float(l[e + 1u]), float(l[e + 2u]), float(l[e + 3u]));
    \\    if (e < num_e) v.x = float(l[e]);
    \\    if (e + 1u < num_e) v.y = float(l[e + 1u]);
    \\    if (e + 2u < num_e) v.z = float(l[e + 2u]);
    \\    return v;
    \\}
    \\kernel void ref_moe_router_topk_mlx_bf16(
    \\    const device bfloat* logits [[buffer(0)]],
    \\    device bfloat* scores [[buffer(1)]],
    \\    device uint* inds [[buffer(2)]],
    \\    uint3 tgid [[threadgroup_position_in_grid]],
    \\    uint lane [[thread_index_in_simdgroup]]
    \\) {
    \\    constexpr uint num_e = 256u;
    \\    constexpr uint topk = 8u;
    \\    const uint row = tgid.y;
    \\    const device bfloat* lrow = logits + size_t(row) * size_t(num_e);
    \\    const uint e0 = lane * 4u;
    \\    const uint e1 = 128u + e0;
    \\    const float4 l0 = ref_load4(lrow, e0, num_e);
    \\    const float4 l1 = ref_load4(lrow, e1, num_e);
    \\    const float m0 = simd_max(max(max(l0.x, l0.y), max(l0.z, l0.w)));
    \\    const float m1 = simd_max(max(max(l1.x, l1.y), max(l1.z, l1.w)));
    \\    const float top = max(m0, m1);
    \\    const float4 x0 = fast::exp(l0 - top);
    \\    const float4 x1 = fast::exp(l1 - top);
    \\    const float s0 = simd_sum(((x0.x + x0.y) + x0.z) + x0.w);
    \\    const float s1 = simd_sum(((x1.x + x1.y) + x1.z) + x1.w);
    \\    const float norm = 1.0f / (s0 + s1);
    \\    uint4 k0 = ref_keys(x0 * norm, e0, num_e);
    \\    uint4 k1 = ref_keys(x1 * norm, e1, num_e);
    \\    uint mine = 0u;
    \\    for (uint r = 0u; r < topk; ++r) {
    \\        const uint4 m = max(k0, k1);
    \\        const uint best = simd_max(max(max(m.x, m.y), max(m.z, m.w)));
    \\        k0 = select(k0, uint4(0u), k0 == best);
    \\        k1 = select(k1, uint4(0u), k1 == best);
    \\        if (lane == topk - 1u - r) mine = best;
    \\    }
    \\    const float prob = float(as_type<bfloat>(ushort((mine >> 8u) - 1u)));
    \\    float total = 0.0f;
    \\    for (uint j = 0u; j < topk; ++j) {
    \\        total = float(static_cast<bfloat>(simd_shuffle(prob, ushort(j)) + total));
    \\    }
    \\    if (lane < topk) {
    \\        const size_t at = size_t(row) * size_t(topk) + size_t(lane);
    \\        inds[at] = mine & 255u;
    \\        scores[at] = static_cast<bfloat>(prob / total);
    \\    }
    \\}
;

const OQ4E_ROUTER_REF_BUNDLE: qs.KernelBundle = .{
    .fn_name_z = "ref_moe_router_topk_mlx_bf16",
    .msl_source = OQ4E_ROUTER_REF_MSL,
    .math_mode = .mlx_safe,
};

const RefRouterArg = enum { logits, scores, inds };

const REF_ROUTER_CONTRACT: qs.op_contract.OpContract(RefRouterArg, nax_int8.moe_unified.Route, u32, u32) = .{
    .args = .init(.{
        .logits = .{ .role = .buffer_ro, .required = true, .rank = qs.op_contract.Rank.exact(2), .dtypes = qs.op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .at_least, .in_place_with = null },
        .scores = .{ .role = .buffer_wo, .required = true, .rank = qs.op_contract.Rank.range(1, 2), .dtypes = qs.op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .at_least, .in_place_with = null },
        .inds = .{ .role = .buffer_wo, .required = true, .rank = qs.op_contract.Rank.range(1, 2), .dtypes = qs.op_contract.DTypeSet.only(.uint32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .at_least, .in_place_with = null },
    }),
    .kernels = .init(.{ .metal = &.{OQ4E_ROUTER_REF_BUNDLE.fn_name_z} }),
    .dims = struct {
        fn check(facts: *const qs.op_contract.Facts(RefRouterArg), e_dim: u32) qs.op_contract.Error!qs.op_contract.Need(RefRouterArg, u32) {
            const lf = facts.get(.logits) orelse return error.InvalidShape;
            const m = try qs.op_contract.checkedPosDimU32(lf.shape[0]);
            return .{
                .dims = m,
                .elems = .init(.{
                    .logits = try qs.op_contract.checkedMulU64(m, e_dim),
                    .scores = try qs.op_contract.checkedMulU64(m, TOPK),
                    .inds = try qs.op_contract.checkedMulU64(m, TOPK),
                }),
            };
        }
    }.check,
};

fn encodeOq4eRouterRef(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    logits: qs.Tensor,
    scores: qs.Tensor,
    inds: qs.Tensor,
    m_rows: u32,
    e_dim: u32,
) !void {
    const facts: qs.op_contract.Facts(RefRouterArg) = .init(.{
        .logits = logits.facts(),
        .scores = scores.facts(),
        .inds = inds.facts(),
    });
    const v = try qs.op_contract.validate(&REF_ROUTER_CONTRACT, .metal, &facts, e_dim);
    const pso = try cache.getOrCompileBundle(dev, OQ4E_ROUTER_REF_BUNDLE);
    try enc.bindPipeline(v.ticket(), pso);
    try enc.setTensorReadOnly(logits, 0);
    try enc.setTensor(scores, 1);
    try enc.setTensor(inds, 2);
    try enc.launchThreadgroups(v.ticket(), .{ 1, m_rows, 1 }, .{ 32, 1, 1 });
}

fn countDiffsU32(a: []const u32, b: []const u32, label: []const u8) usize {
    var diffs: usize = 0;
    for (a, b, 0..) |va, vb, i| {
        if (va != vb) {
            if (diffs < 4) {
                std.debug.print("  [MISMATCH {s}] idx={d} ref={d} got={d}\n", .{ label, i, va, vb });
            }
            diffs += 1;
        }
    }
    return diffs;
}

test "moe unified parity: fused-router S1 prologue 0-ULP whole MoE step across HINT8 (M=1..4), HINT4L and HINT4v2 (M=1..16), oQ4e (M=1)" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    if (!isNaxMetal(&ctx)) return error.SkipZigTest;

    const E_FULL: usize = 256;

    // 1. HINT8 whole MoE step (`E = 256`, `M in {1, 2, 4}`):
    //    `encodeMoeRouterSoftmax -> barrier -> S1 -> MidFwht -> S2`
    //    vs `Fused-Router S1 -> MidFwht -> S2` (0-ULP on r_inds, r_scores, y_out + mutation check).
    {
        var arena = try ctx.createArena(1024 * 1024 * 1024);
        defer arena.deinit();

        const x_all = try arena.allocTensor(&.{ 4, K_DIM }, .bfloat16);
        const r_logits_all = try arena.allocTensor(&.{ 4, E_FULL }, .bfloat16);
        const gate_all = try arena.allocTensor(&.{4}, .bfloat16);
        const w_gu = try arena.allocTensor(&.{ E_FULL, 2 * INTER, K_DIM }, .int8);
        const ws_gu = try arena.allocTensor(&.{ E_FULL, NB_K, 2 * INTER }, .float32);
        const w_sgu = try arena.allocTensor(&.{ 2 * NS_DIM, K_DIM }, .int8);
        const ws_sgu = try arena.allocTensor(&.{ NB_K, 2 * NS_DIM }, .float32);
        const w_dn = try arena.allocTensor(&.{ E_FULL, H_DIM, INTER }, .int8);
        const ws_dn = try arena.allocTensor(&.{ E_FULL, NB_I, H_DIM }, .float32);
        const w_sdn = try arena.allocTensor(&.{ H_DIM, NS_DIM }, .int8);
        const ws_sdn = try arena.allocTensor(&.{ NB_I, H_DIM }, .float32);

        const ref_inds = try arena.allocTensor(&.{ 4, TOPK }, .uint32);
        const ref_scores = try arena.allocTensor(&.{ 4, TOPK }, .bfloat16);
        const ref_sw = try arena.allocTensor(&.{4 * (TOPK * INTER + NS_DIM)}, .float32);
        const ref_act = try arena.allocTensor(&.{4 * (TOPK * INTER + NS_DIM)}, .bfloat16);
        const ref_out = try arena.allocTensor(&.{ 4, H_DIM }, .bfloat16);

        const fus_inds = try arena.allocTensor(&.{4 * TOPK}, .uint32);
        const fus_scores = try arena.allocTensor(&.{4 * TOPK}, .bfloat16);
        const fus_sw = try arena.allocTensor(&.{4 * (TOPK * INTER + NS_DIM)}, .float32);
        const fus_act = try arena.allocTensor(&.{4 * (TOPK * INTER + NS_DIM)}, .bfloat16);
        const fus_out = try arena.allocTensor(&.{ 4, H_DIM }, .bfloat16);

        fillBf16(x_all.hostSlice(u16).?, 0xF001_0001, 0.7);
        fillBf16(r_logits_all.hostSlice(u16).?, 0xF001_0002, 3.0);
        fillBf16(gate_all.hostSlice(u16).?, 0xF001_0003, 1.5);
        fillI8(w_gu.hostSlice(i8).?, 0xF001_0004);
        fillF32(ws_gu.hostSlice(f32).?, 0xF001_0005, 0.01);
        fillI8(w_sgu.hostSlice(i8).?, 0xF001_0006);
        fillF32(ws_sgu.hostSlice(f32).?, 0xF001_0007, 0.01);
        fillI8(w_dn.hostSlice(i8).?, 0xF001_0008);
        fillF32(ws_dn.hostSlice(f32).?, 0xF001_0009, 0.01);
        fillI8(w_sdn.hostSlice(i8).?, 0xF001_000A);
        fillF32(ws_sdn.hostSlice(f32).?, 0xF001_000B, 0.01);

        for ([_]usize{ 1, 2, 4 }) |m| {
            const x_m = try x_all.sliceDim0(0, m);
            const rl_m = try r_logits_all.sliceDim0(0, m);
            const gate_m = try gate_all.sliceDim0(0, m);
            const ref_inds_2d = try ref_inds.sliceDim0(0, m);
            const ref_scores_2d = try ref_scores.sliceDim0(0, m);
            const ref_inds_1d = try qs.Tensor.initContiguous(ref_inds.mtlBuf(), ref_inds.byteOffset(), ref_inds.hostPtr(), &.{@intCast(m * TOPK)}, .uint32);
            const ref_scores_1d = try qs.Tensor.initContiguous(ref_scores.mtlBuf(), ref_scores.byteOffset(), ref_scores.hostPtr(), &.{@intCast(m * TOPK)}, .bfloat16);
            const ref_out_m = try ref_out.sliceDim0(0, m);

            const fus_inds_m = try fus_inds.sliceDim0(0, m * TOPK);
            const fus_scores_m = try fus_scores.sliceDim0(0, m * TOPK);
            const fus_out_m = try fus_out.sliceDim0(0, m);

            @memset(fus_inds.hostSlice(u32).?, 0xCAFE_BABE);
            @memset(fus_scores.hostSlice(u16).?, CANARY_U16);
            @memset(fus_out.hostSlice(u16).?, CANARY_U16);

            // Reference: RouterSoftmax -> barrier -> S1 -> MidFwht -> S2
            {
                var cb = try ctx.beginCommandBuffer(true);
                var enc = try cb.beginCompute();
                _ = try nax_int8.encodeMoeRouterSoftmax(ctx.dev, &ctx.pipelines, &enc, .{
                    .logits = rl_m,
                    .inds = ref_inds_2d,
                    .scores = ref_scores_2d,
                });
                enc.memoryBarrierBuffers();
                if (m == 1) {
                    _ = try moe_u.encodeMoeUnifiedDecodeS1(ctx.dev, &ctx.pipelines, &enc, .{
                        .pack = .hint8,
                        .k_dim = K_DIM,
                        .inter = INTER,
                        .ns = NS_DIM,
                        .e_dim = E_FULL,
                        .x_in = x_m,
                        .inds = ref_inds_1d,
                        .w_q = w_gu,
                        .w_s = ws_gu,
                        .w_sgu = w_sgu,
                        .ws_sgu = ws_sgu,
                        .sw_scratch_f32 = ref_sw,
                        .act_out = ref_act,
                    });
                    enc.memoryBarrierBuffers();
                    _ = try moe_u.encodeMoeUnifiedDecodeS2(ctx.dev, &ctx.pipelines, &enc, .{
                        .pack = .hint8,
                        .h_dim = H_DIM,
                        .inter = INTER,
                        .ns = NS_DIM,
                        .e_dim = E_FULL,
                        .act_in = ref_act,
                        .inds = ref_inds_1d,
                        .scores = ref_scores_1d,
                        .gate = gate_m,
                        .w_q = w_dn,
                        .w_s = ws_dn,
                        .w_sdn = w_sdn,
                        .ws_sdn = ws_sdn,
                        .out = ref_out_m,
                    });
                } else {
                    _ = try moe_u.encodeMoeUnifiedVerify(ctx.dev, &ctx.pipelines, &enc, .{
                        .pack = .hint8,
                        .m_rows = @intCast(m),
                        .k_dim = K_DIM,
                        .h_dim = H_DIM,
                        .inter = INTER,
                        .ns = NS_DIM,
                        .e_dim = E_FULL,
                        .x_in = x_m,
                        .inds = ref_inds_1d,
                        .scores = ref_scores_1d,
                        .gate = gate_m,
                        .w_gu_q = w_gu,
                        .w_gu_s = ws_gu,
                        .w_sgu = w_sgu,
                        .ws_sgu = ws_sgu,
                        .w_dn_q = w_dn,
                        .w_dn_s = ws_dn,
                        .w_sdn = w_sdn,
                        .ws_sdn = ws_sdn,
                        .sw_scratch_f32 = ref_sw,
                        .act_scratch = ref_act,
                        .out = ref_out_m,
                    });
                }
                enc.end();
                _ = try cb.commitAndWait();
            }

            // Fused-Router S1 -> MidFwht -> S2 (no standalone router dispatch!)
            {
                var cb = try ctx.beginCommandBuffer(true);
                var enc = try cb.beginCompute();
                if (m == 1) {
                    const s1_res = try moe_u.encodeMoeUnifiedDecodeS1FusedRouter(ctx.dev, &ctx.pipelines, &enc, .{
                        .pack = .hint8,
                        .k_dim = K_DIM,
                        .inter = INTER,
                        .ns = NS_DIM,
                        .e_dim = E_FULL,
                        .x_in = x_m,
                        .r_logits = rl_m,
                        .inds = fus_inds_m,
                        .scores = fus_scores_m,
                        .w_q = w_gu,
                        .w_s = ws_gu,
                        .w_sgu = w_sgu,
                        .ws_sgu = ws_sgu,
                        .sw_scratch_f32 = fus_sw,
                        .act_out = fus_act,
                    });
                    try std.testing.expect(s1_res.metrics.max_total_threads_per_threadgroup >= 512);
                    enc.memoryBarrierBuffers();
                    _ = try moe_u.encodeMoeUnifiedDecodeS2(ctx.dev, &ctx.pipelines, &enc, .{
                        .pack = .hint8,
                        .h_dim = H_DIM,
                        .inter = INTER,
                        .ns = NS_DIM,
                        .e_dim = E_FULL,
                        .act_in = fus_act,
                        .inds = fus_inds_m,
                        .scores = fus_scores_m,
                        .gate = gate_m,
                        .w_q = w_dn,
                        .w_s = ws_dn,
                        .w_sdn = w_sdn,
                        .ws_sdn = ws_sdn,
                        .out = fus_out_m,
                    });
                } else {
                    _ = try moe_u.encodeMoeUnifiedVerify(ctx.dev, &ctx.pipelines, &enc, .{
                        .pack = .hint8,
                        .m_rows = @intCast(m),
                        .k_dim = K_DIM,
                        .h_dim = H_DIM,
                        .inter = INTER,
                        .ns = NS_DIM,
                        .e_dim = E_FULL,
                        .x_in = x_m,
                        .r_logits = rl_m,
                        .inds = fus_inds_m,
                        .scores = fus_scores_m,
                        .gate = gate_m,
                        .w_gu_q = w_gu,
                        .w_gu_s = ws_gu,
                        .w_sgu = w_sgu,
                        .ws_sgu = ws_sgu,
                        .w_dn_q = w_dn,
                        .w_dn_s = ws_dn,
                        .w_sdn = w_sdn,
                        .ws_sdn = ws_sdn,
                        .sw_scratch_f32 = fus_sw,
                        .act_scratch = fus_act,
                        .out = fus_out_m,
                    });
                }
                enc.end();
                _ = try cb.commitAndWait();
            }

            try std.testing.expectEqual(@as(usize, 0), countDiffsU32(ref_inds.hostSlice(u32).?[0 .. m * TOPK], fus_inds.hostSlice(u32).?[0 .. m * TOPK], "hint8_fused_r_inds"));
            try std.testing.expectEqual(@as(usize, 0), countDiffsU16(ref_scores.hostSlice(u16).?[0 .. m * TOPK], fus_scores.hostSlice(u16).?[0 .. m * TOPK], "hint8_fused_r_scores"));
            try std.testing.expectEqual(@as(usize, 0), countDiffsU16(ref_out.hostSlice(u16).?[0 .. m * H_DIM], fus_out.hostSlice(u16).?[0 .. m * H_DIM], "hint8_fused_y_out"));
        }

        // Non-vacuous 1-bit mutation check on `r_logits`: flip MSB of the #1 selected expert's logit -> outputs MUST change!
        const saved_ind0 = fus_inds.hostSlice(u32).?[0];
        const saved_out0 = try std.testing.allocator.dupe(u16, fus_out.hostSlice(u16).?[0..H_DIM]);
        defer std.testing.allocator.free(saved_out0);
        r_logits_all.hostSlice(u16).?[saved_ind0] ^= 0x8000;
        {
            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            _ = try moe_u.encodeMoeUnifiedDecodeS1FusedRouter(ctx.dev, &ctx.pipelines, &enc, .{
                .pack = .hint8,
                .k_dim = K_DIM,
                .inter = INTER,
                .ns = NS_DIM,
                .e_dim = E_FULL,
                .x_in = try x_all.sliceDim0(0, 1),
                .r_logits = try r_logits_all.sliceDim0(0, 1),
                .inds = try fus_inds.sliceDim0(0, TOPK),
                .scores = try fus_scores.sliceDim0(0, TOPK),
                .w_q = w_gu,
                .w_s = ws_gu,
                .w_sgu = w_sgu,
                .ws_sgu = ws_sgu,
                .sw_scratch_f32 = fus_sw,
                .act_out = fus_act,
            });
            enc.memoryBarrierBuffers();
            _ = try moe_u.encodeMoeUnifiedDecodeS2(ctx.dev, &ctx.pipelines, &enc, .{
                .pack = .hint8,
                .h_dim = H_DIM,
                .inter = INTER,
                .ns = NS_DIM,
                .e_dim = E_FULL,
                .act_in = fus_act,
                .inds = try fus_inds.sliceDim0(0, TOPK),
                .scores = try fus_scores.sliceDim0(0, TOPK),
                .gate = try gate_all.sliceDim0(0, 1),
                .w_q = w_dn,
                .w_s = ws_dn,
                .w_sdn = w_sdn,
                .ws_sdn = ws_sdn,
                .out = try fus_out.sliceDim0(0, 1),
            });
            enc.end();
            _ = try cb.commitAndWait();
        }
        try std.testing.expect(fus_inds.hostSlice(u32).?[0] != saved_ind0);
        var mut_diffs_h8: usize = 0;
        for (saved_out0, fus_out.hostSlice(u16).?[0..H_DIM]) |a, b| mut_diffs_h8 += @intFromBool(a != b);
        try std.testing.expect(mut_diffs_h8 > 0);
    }

    // 2. HINT4L and HINT4/5/6v2 variants whole MoE step (`E = 256`, `M = 1..16`):
    for ([_]moe_u.Pack{ .hint4l, .hint4v2_s16d16, .hint5v2_s16d16, .hint6v2_s16d16, .hint3v2_s16d16 }) |pack| {
        var arena = try ctx.createArena(768 * 1024 * 1024);
        defer arena.deinit();

        const x_all = try arena.allocTensor(&.{ 16, K_DIM }, .bfloat16);
        const r_logits_all = try arena.allocTensor(&.{ 16, E_FULL }, .bfloat16);
        const gate_all = try arena.allocTensor(&.{16}, .bfloat16);
        const w_gu_rb = packWeightBytesPerRow(pack, K_DIM);
        const w_gu = try arena.allocTensor(&.{ E_FULL, 2 * INTER, @intCast(w_gu_rb) }, .uint8);
        const ms_gu = if (isHint4M8(pack))
            try arena.allocTensor(&.{ E_FULL, 2 * INTER, K_DIM / 16 }, .uint8)
        else
            try arena.allocTensor(&.{ E_FULL, 2 * INTER, NB_K }, .uint64);
        const ws_gu = try arena.allocTensor(&.{ E_FULL, 2 * INTER, NB_K }, .float32);
        const w_sgu = try arena.allocTensor(&.{ 2 * NS_DIM, K_DIM }, .int8);
        const ws_sgu = try arena.allocTensor(&.{ NB_K, 2 * NS_DIM }, .float32);
        const w_dn_rb = packWeightBytesPerRow(pack, INTER);
        const w_dn = try arena.allocTensor(&.{ E_FULL, H_DIM, @intCast(w_dn_rb) }, .uint8);
        const ms_dn = if (isHint4M8(pack))
            try arena.allocTensor(&.{ E_FULL, H_DIM, INTER / 16 }, .uint8)
        else
            try arena.allocTensor(&.{ E_FULL, H_DIM, NB_I }, .uint64);
        const ws_dn = try arena.allocTensor(&.{ E_FULL, H_DIM, NB_I }, .float32);
        const w_sdn = try arena.allocTensor(&.{ H_DIM, NS_DIM }, .int8);
        const ws_sdn = try arena.allocTensor(&.{ NB_I, H_DIM }, .float32);

        const ref_inds = try arena.allocTensor(&.{ 16, TOPK }, .uint32);
        const ref_scores = try arena.allocTensor(&.{ 16, TOPK }, .bfloat16);
        const ref_sw = try arena.allocTensor(&.{16 * (TOPK * INTER + NS_DIM)}, .float32);
        const ref_act = try arena.allocTensor(&.{16 * (TOPK * INTER + NS_DIM)}, .bfloat16);
        const ref_out = try arena.allocTensor(&.{ 16, H_DIM }, .bfloat16);

        const fus_inds = try arena.allocTensor(&.{16 * TOPK}, .uint32);
        const fus_scores = try arena.allocTensor(&.{16 * TOPK}, .bfloat16);
        const fus_sw = try arena.allocTensor(&.{16 * (TOPK * INTER + NS_DIM)}, .float32);
        const fus_act = try arena.allocTensor(&.{16 * (TOPK * INTER + NS_DIM)}, .bfloat16);
        const fus_out = try arena.allocTensor(&.{ 16, H_DIM }, .bfloat16);

        fillBf16(x_all.hostSlice(u16).?, 0xF002_0001, 0.7);
        fillBf16(r_logits_all.hostSlice(u16).?, 0xF002_0002, 3.0);
        fillBf16(gate_all.hostSlice(u16).?, 0xF002_0003, 1.5);
        fillU8(w_gu.hostSlice(u8).?, 0xF002_0004);
        if (isHint4M8(pack)) fillU8(ms_gu.hostSlice(u8).?, 0xF002_0005) else fillU64(ms_gu.hostSlice(u64).?, 0xF002_0005);
        fillF32(ws_gu.hostSlice(f32).?, 0xF002_0006, 0.01);
        fillI8(w_sgu.hostSlice(i8).?, 0xF002_0007);
        fillF32(ws_sgu.hostSlice(f32).?, 0xF002_0008, 0.01);
        fillU8(w_dn.hostSlice(u8).?, 0xF002_0009);
        if (isHint4M8(pack)) fillU8(ms_dn.hostSlice(u8).?, 0xF002_000A) else fillU64(ms_dn.hostSlice(u64).?, 0xF002_000A);
        fillF32(ws_dn.hostSlice(f32).?, 0xF002_000B, 0.01);
        fillI8(w_sdn.hostSlice(i8).?, 0xF002_000C);
        fillF32(ws_sdn.hostSlice(f32).?, 0xF002_000D, 0.01);

        for (1..17) |m| {
            const x_m = try x_all.sliceDim0(0, m);
            const rl_m = try r_logits_all.sliceDim0(0, m);
            const gate_m = try gate_all.sliceDim0(0, m);
            const ref_inds_2d = try ref_inds.sliceDim0(0, m);
            const ref_scores_2d = try ref_scores.sliceDim0(0, m);
            const ref_inds_1d = try qs.Tensor.initContiguous(ref_inds.mtlBuf(), ref_inds.byteOffset(), ref_inds.hostPtr(), &.{@intCast(m * TOPK)}, .uint32);
            const ref_scores_1d = try qs.Tensor.initContiguous(ref_scores.mtlBuf(), ref_scores.byteOffset(), ref_scores.hostPtr(), &.{@intCast(m * TOPK)}, .bfloat16);
            const ref_out_m = try ref_out.sliceDim0(0, m);

            const fus_inds_m = try fus_inds.sliceDim0(0, m * TOPK);
            const fus_scores_m = try fus_scores.sliceDim0(0, m * TOPK);
            const fus_out_m = try fus_out.sliceDim0(0, m);

            @memset(fus_inds.hostSlice(u32).?, 0xCAFE_BABE);
            @memset(fus_scores.hostSlice(u16).?, CANARY_U16);
            @memset(fus_out.hostSlice(u16).?, CANARY_U16);

            {
                var cb = try ctx.beginCommandBuffer(true);
                var enc = try cb.beginCompute();
                _ = try nax_int8.encodeMoeRouterSoftmax(ctx.dev, &ctx.pipelines, &enc, .{
                    .logits = rl_m,
                    .inds = ref_inds_2d,
                    .scores = ref_scores_2d,
                });
                enc.memoryBarrierBuffers();
                if (m == 1) {
                    _ = try moe_u.encodeMoeUnifiedDecodeS1(ctx.dev, &ctx.pipelines, &enc, .{
                        .pack = pack,
                        .k_dim = K_DIM,
                        .inter = INTER,
                        .ns = NS_DIM,
                        .e_dim = E_FULL,
                        .x_in = x_m,
                        .inds = ref_inds_1d,
                        .w_q = w_gu,
                        .w_ms = ms_gu,
                        .w_s = ws_gu,
                        .w_sgu = w_sgu,
                        .ws_sgu = ws_sgu,
                        .sw_scratch_f32 = ref_sw,
                        .act_out = ref_act,
                    });
                    enc.memoryBarrierBuffers();
                    _ = try moe_u.encodeMoeUnifiedDecodeS2(ctx.dev, &ctx.pipelines, &enc, .{
                        .pack = pack,
                        .h_dim = H_DIM,
                        .inter = INTER,
                        .ns = NS_DIM,
                        .e_dim = E_FULL,
                        .act_in = ref_act,
                        .inds = ref_inds_1d,
                        .scores = ref_scores_1d,
                        .gate = gate_m,
                        .w_q = w_dn,
                        .w_ms = ms_dn,
                        .w_s = ws_dn,
                        .w_sdn = w_sdn,
                        .ws_sdn = ws_sdn,
                        .out = ref_out_m,
                    });
                } else {
                    _ = try moe_u.encodeMoeUnifiedVerify(ctx.dev, &ctx.pipelines, &enc, .{
                        .pack = pack,
                        .m_rows = @intCast(m),
                        .k_dim = K_DIM,
                        .h_dim = H_DIM,
                        .inter = INTER,
                        .ns = NS_DIM,
                        .e_dim = E_FULL,
                        .x_in = x_m,
                        .inds = ref_inds_1d,
                        .scores = ref_scores_1d,
                        .gate = gate_m,
                        .w_gu_q = w_gu,
                        .w_gu_ms = ms_gu,
                        .w_gu_s = ws_gu,
                        .w_sgu = w_sgu,
                        .ws_sgu = ws_sgu,
                        .w_dn_q = w_dn,
                        .w_dn_ms = ms_dn,
                        .w_dn_s = ws_dn,
                        .w_sdn = w_sdn,
                        .ws_sdn = ws_sdn,
                        .sw_scratch_f32 = ref_sw,
                        .act_scratch = ref_act,
                        .out = ref_out_m,
                    });
                }
                enc.end();
                _ = try cb.commitAndWait();
            }

            {
                var cb = try ctx.beginCommandBuffer(true);
                var enc = try cb.beginCompute();
                if (m == 1) {
                    const s1_res = try moe_u.encodeMoeUnifiedDecodeS1FusedRouter(ctx.dev, &ctx.pipelines, &enc, .{
                        .pack = pack,
                        .k_dim = K_DIM,
                        .inter = INTER,
                        .ns = NS_DIM,
                        .e_dim = E_FULL,
                        .x_in = x_m,
                        .r_logits = rl_m,
                        .inds = fus_inds_m,
                        .scores = fus_scores_m,
                        .w_q = w_gu,
                        .w_ms = ms_gu,
                        .w_s = ws_gu,
                        .w_sgu = w_sgu,
                        .ws_sgu = ws_sgu,
                        .sw_scratch_f32 = fus_sw,
                        .act_out = fus_act,
                    });
                    try std.testing.expect(s1_res.metrics.max_total_threads_per_threadgroup >= 512);
                    enc.memoryBarrierBuffers();
                    _ = try moe_u.encodeMoeUnifiedDecodeS2(ctx.dev, &ctx.pipelines, &enc, .{
                        .pack = pack,
                        .h_dim = H_DIM,
                        .inter = INTER,
                        .ns = NS_DIM,
                        .e_dim = E_FULL,
                        .act_in = fus_act,
                        .inds = fus_inds_m,
                        .scores = fus_scores_m,
                        .gate = gate_m,
                        .w_q = w_dn,
                        .w_ms = ms_dn,
                        .w_s = ws_dn,
                        .w_sdn = w_sdn,
                        .ws_sdn = ws_sdn,
                        .out = fus_out_m,
                    });
                } else {
                    _ = try moe_u.encodeMoeUnifiedVerify(ctx.dev, &ctx.pipelines, &enc, .{
                        .pack = pack,
                        .m_rows = @intCast(m),
                        .k_dim = K_DIM,
                        .h_dim = H_DIM,
                        .inter = INTER,
                        .ns = NS_DIM,
                        .e_dim = E_FULL,
                        .x_in = x_m,
                        .r_logits = rl_m,
                        .inds = fus_inds_m,
                        .scores = fus_scores_m,
                        .gate = gate_m,
                        .w_gu_q = w_gu,
                        .w_gu_ms = ms_gu,
                        .w_gu_s = ws_gu,
                        .w_sgu = w_sgu,
                        .ws_sgu = ws_sgu,
                        .w_dn_q = w_dn,
                        .w_dn_ms = ms_dn,
                        .w_dn_s = ws_dn,
                        .w_sdn = w_sdn,
                        .ws_sdn = ws_sdn,
                        .sw_scratch_f32 = fus_sw,
                        .act_scratch = fus_act,
                        .out = fus_out_m,
                    });
                }
                enc.end();
                _ = try cb.commitAndWait();
            }

            try std.testing.expectEqual(@as(usize, 0), countDiffsU32(ref_inds.hostSlice(u32).?[0 .. m * TOPK], fus_inds.hostSlice(u32).?[0 .. m * TOPK], "hint4_fused_r_inds"));
            try std.testing.expectEqual(@as(usize, 0), countDiffsU16(ref_scores.hostSlice(u16).?[0 .. m * TOPK], fus_scores.hostSlice(u16).?[0 .. m * TOPK], "hint4_fused_r_scores"));
            try std.testing.expectEqual(@as(usize, 0), countDiffsU16(ref_out.hostSlice(u16).?[0 .. m * H_DIM], fus_out.hostSlice(u16).?[0 .. m * H_DIM], "hint4_fused_y_out"));
            for (fus_inds.hostSlice(u32).?[m * TOPK ..]) |v| try std.testing.expectEqual(@as(u32, 0xCAFE_BABE), v);
            for (fus_scores.hostSlice(u16).?[m * TOPK ..]) |v| try std.testing.expectEqual(CANARY_U16, v);
            for (fus_out.hostSlice(u16).?[m * H_DIM ..]) |v| try std.testing.expectEqual(CANARY_U16, v);
        }
    }

    // 3. oQ4e whole MoE step (`E = 256`, `M = 1`):
    //    `ref_moe_router_topk_mlx_bf16 -> barrier -> S1 -> barrier -> S2`
    //    vs `Fused-Router S1 -> barrier -> S2` (0-ULP on r_inds, r_scores, gate_out, act_out, y_out + mutation check).
    {
        var arena = try ctx.createArena(640 * 1024 * 1024);
        defer arena.deinit();

        const x_m = try arena.allocTensor(&.{ 1, K_DIM }, .bfloat16);
        const rl_m = try arena.allocTensor(&.{ 1, E_FULL }, .bfloat16);
        const w_gu_q = try arena.allocTensor(&.{ E_FULL, 2 * INTER, K_DIM / 8 }, .uint32);
        const w_gu_s = try arena.allocTensor(&.{ E_FULL, 2 * INTER, K_DIM / 64 }, .bfloat16);
        const w_gu_b = try arena.allocTensor(&.{ E_FULL, 2 * INTER, K_DIM / 64 }, .bfloat16);
        const sg_w_q = try arena.allocTensor(&.{ NS_DIM, K_DIM / 4 }, .uint32);
        const sg_w_s = try arena.allocTensor(&.{ NS_DIM, K_DIM / 128 }, .bfloat16);
        const sg_w_b = try arena.allocTensor(&.{ NS_DIM, K_DIM / 128 }, .bfloat16);
        const su_w_q = try arena.allocTensor(&.{ NS_DIM, K_DIM / 4 }, .uint32);
        const su_w_s = try arena.allocTensor(&.{ NS_DIM, K_DIM / 128 }, .bfloat16);
        const su_w_b = try arena.allocTensor(&.{ NS_DIM, K_DIM / 128 }, .bfloat16);
        const g_w_q = try arena.allocTensor(&.{ 1, K_DIM / 4 }, .uint32);
        const g_w_s = try arena.allocTensor(&.{ 1, K_DIM / 64 }, .bfloat16);
        const g_w_b = try arena.allocTensor(&.{ 1, K_DIM / 64 }, .bfloat16);
        const w_dn_q = try arena.allocTensor(&.{ E_FULL, H_DIM, INTER / 8 }, .uint32);
        const w_dn_s = try arena.allocTensor(&.{ E_FULL, H_DIM, INTER / 64 }, .bfloat16);
        const w_dn_b = try arena.allocTensor(&.{ E_FULL, H_DIM, INTER / 64 }, .bfloat16);
        const sd_w_q = try arena.allocTensor(&.{ H_DIM, NS_DIM / 4 }, .uint32);
        const sd_w_s = try arena.allocTensor(&.{ H_DIM, NS_DIM / 128 }, .bfloat16);
        const sd_w_b = try arena.allocTensor(&.{ H_DIM, NS_DIM / 128 }, .bfloat16);

        const ref_inds = try arena.allocTensor(&.{TOPK}, .uint32);
        const ref_scores = try arena.allocTensor(&.{TOPK}, .bfloat16);
        const ref_gate = try arena.allocTensor(&.{1}, .bfloat16);
        const ref_act = try arena.allocTensor(&.{TOPK * INTER + NS_DIM}, .bfloat16);
        const ref_out = try arena.allocTensor(&.{ 1, H_DIM }, .bfloat16);

        const fus_inds = try arena.allocTensor(&.{TOPK}, .uint32);
        const fus_scores = try arena.allocTensor(&.{TOPK}, .bfloat16);
        const fus_gate = try arena.allocTensor(&.{1}, .bfloat16);
        const fus_act = try arena.allocTensor(&.{TOPK * INTER + NS_DIM}, .bfloat16);
        const fus_out = try arena.allocTensor(&.{ 1, H_DIM }, .bfloat16);

        fillBf16(x_m.hostSlice(u16).?, 0xF003_0001, 0.5);
        fillBf16(rl_m.hostSlice(u16).?, 0xF003_0002, 3.0);
        fillU32(w_gu_q.hostSlice(u32).?, 0xF003_0003);
        fillBf16(w_gu_s.hostSlice(u16).?, 0xF003_0004, 0.01);
        fillBf16(w_gu_b.hostSlice(u16).?, 0xF003_0005, 0.05);
        fillU32(sg_w_q.hostSlice(u32).?, 0xF003_0006);
        fillBf16(sg_w_s.hostSlice(u16).?, 0xF003_0007, 0.002);
        fillBf16(sg_w_b.hostSlice(u16).?, 0xF003_0008, 0.05);
        fillU32(su_w_q.hostSlice(u32).?, 0xF003_0009);
        fillBf16(su_w_s.hostSlice(u16).?, 0xF003_000A, 0.002);
        fillBf16(su_w_b.hostSlice(u16).?, 0xF003_000B, 0.05);
        fillU32(g_w_q.hostSlice(u32).?, 0xF003_000C);
        fillBf16(g_w_s.hostSlice(u16).?, 0xF003_000D, 0.002);
        fillBf16(g_w_b.hostSlice(u16).?, 0xF003_000E, 0.05);
        fillU32(w_dn_q.hostSlice(u32).?, 0xF003_000F);
        fillBf16(w_dn_s.hostSlice(u16).?, 0xF003_0010, 0.01);
        fillBf16(w_dn_b.hostSlice(u16).?, 0xF003_0011, 0.05);
        fillU32(sd_w_q.hostSlice(u32).?, 0xF003_0012);
        fillBf16(sd_w_s.hostSlice(u16).?, 0xF003_0013, 0.002);
        fillBf16(sd_w_b.hostSlice(u16).?, 0xF003_0014, 0.05);

        @memset(fus_inds.hostSlice(u32).?, 0xCAFE_BABE);
        @memset(fus_scores.hostSlice(u16).?, CANARY_U16);
        @memset(fus_gate.hostSlice(u16).?, CANARY_U16);
        @memset(fus_act.hostSlice(u16).?, CANARY_U16);
        @memset(fus_out.hostSlice(u16).?, CANARY_U16);

        {
            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            try encodeOq4eRouterRef(ctx.dev, &ctx.pipelines, &enc, rl_m, ref_scores, ref_inds, 1, E_FULL);
            enc.memoryBarrierBuffers();
            _ = try moe_u.encodeMoeUnifiedDecodeS1(ctx.dev, &ctx.pipelines, &enc, .{
                .pack = .oq4e,
                .k_dim = K_DIM,
                .inter = INTER,
                .ns = NS_DIM,
                .e_dim = E_FULL,
                .x_in = x_m,
                .inds = ref_inds,
                .w_q = w_gu_q,
                .w_scales = w_gu_s,
                .w_biases = w_gu_b,
                .sg_w_q = sg_w_q,
                .sg_w_scales = sg_w_s,
                .sg_w_biases = sg_w_b,
                .su_w_q = su_w_q,
                .su_w_scales = su_w_s,
                .su_w_biases = su_w_b,
                .g_w_q = g_w_q,
                .g_w_scales = g_w_s,
                .g_w_biases = g_w_b,
                .gate_out = ref_gate,
                .act_out = ref_act,
            });
            enc.memoryBarrierBuffers();
            _ = try moe_u.encodeMoeUnifiedDecodeS2(ctx.dev, &ctx.pipelines, &enc, .{
                .pack = .oq4e,
                .h_dim = H_DIM,
                .inter = INTER,
                .ns = NS_DIM,
                .e_dim = E_FULL,
                .act_in = ref_act,
                .inds = ref_inds,
                .scores = ref_scores,
                .gate = ref_gate,
                .w_q = w_dn_q,
                .w_scales = w_dn_s,
                .w_biases = w_dn_b,
                .sd_w_q = sd_w_q,
                .sd_w_scales = sd_w_s,
                .sd_w_biases = sd_w_b,
                .out = ref_out,
            });
            enc.end();
            _ = try cb.commitAndWait();
        }

        {
            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            const s1_res = try moe_u.encodeMoeUnifiedDecodeS1FusedRouter(ctx.dev, &ctx.pipelines, &enc, .{
                .pack = .oq4e,
                .k_dim = K_DIM,
                .inter = INTER,
                .ns = NS_DIM,
                .e_dim = E_FULL,
                .x_in = x_m,
                .r_logits = rl_m,
                .inds = fus_inds,
                .scores = fus_scores,
                .w_q = w_gu_q,
                .w_scales = w_gu_s,
                .w_biases = w_gu_b,
                .sg_w_q = sg_w_q,
                .sg_w_scales = sg_w_s,
                .sg_w_biases = sg_w_b,
                .su_w_q = su_w_q,
                .su_w_scales = su_w_s,
                .su_w_biases = su_w_b,
                .g_w_q = g_w_q,
                .g_w_scales = g_w_s,
                .g_w_biases = g_w_b,
                .gate_out = fus_gate,
                .act_out = fus_act,
            });
            try std.testing.expect(s1_res.metrics.max_total_threads_per_threadgroup >= 512);
            enc.memoryBarrierBuffers();
            _ = try moe_u.encodeMoeUnifiedDecodeS2(ctx.dev, &ctx.pipelines, &enc, .{
                .pack = .oq4e,
                .h_dim = H_DIM,
                .inter = INTER,
                .ns = NS_DIM,
                .e_dim = E_FULL,
                .act_in = fus_act,
                .inds = fus_inds,
                .scores = fus_scores,
                .gate = fus_gate,
                .w_q = w_dn_q,
                .w_scales = w_dn_s,
                .w_biases = w_dn_b,
                .sd_w_q = sd_w_q,
                .sd_w_scales = sd_w_s,
                .sd_w_biases = sd_w_b,
                .out = fus_out,
            });
            enc.end();
            _ = try cb.commitAndWait();
        }

        try std.testing.expectEqual(@as(usize, 0), countDiffsU32(ref_inds.hostSlice(u32).?, fus_inds.hostSlice(u32).?, "oq4e_fused_r_inds"));
        try std.testing.expectEqual(@as(usize, 0), countDiffsU16(ref_scores.hostSlice(u16).?, fus_scores.hostSlice(u16).?, "oq4e_fused_r_scores"));
        try std.testing.expectEqual(@as(usize, 0), countDiffsU16(ref_gate.hostSlice(u16).?, fus_gate.hostSlice(u16).?, "oq4e_fused_gate_out"));
        try std.testing.expectEqual(@as(usize, 0), countDiffsU16(ref_act.hostSlice(u16).?, fus_act.hostSlice(u16).?, "oq4e_fused_act_out"));
        try std.testing.expectEqual(@as(usize, 0), countDiffsU16(ref_out.hostSlice(u16).?, fus_out.hostSlice(u16).?, "oq4e_fused_y_out"));

        // Non-vacuous 1-bit mutation on oQ4e `r_logits`: flip sign bit of top expert (slot 7 in ascending order).
        const saved_top = fus_inds.hostSlice(u32).?[7];
        const saved_y = try std.testing.allocator.dupe(u16, fus_out.hostSlice(u16).?);
        defer std.testing.allocator.free(saved_y);
        rl_m.hostSlice(u16).?[saved_top] ^= 0x8000;
        {
            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            _ = try moe_u.encodeMoeUnifiedDecodeS1FusedRouter(ctx.dev, &ctx.pipelines, &enc, .{
                .pack = .oq4e,
                .k_dim = K_DIM,
                .inter = INTER,
                .ns = NS_DIM,
                .e_dim = E_FULL,
                .x_in = x_m,
                .r_logits = rl_m,
                .inds = fus_inds,
                .scores = fus_scores,
                .w_q = w_gu_q,
                .w_scales = w_gu_s,
                .w_biases = w_gu_b,
                .sg_w_q = sg_w_q,
                .sg_w_scales = sg_w_s,
                .sg_w_biases = sg_w_b,
                .su_w_q = su_w_q,
                .su_w_scales = su_w_s,
                .su_w_biases = su_w_b,
                .g_w_q = g_w_q,
                .g_w_scales = g_w_s,
                .g_w_biases = g_w_b,
                .gate_out = fus_gate,
                .act_out = fus_act,
            });
            enc.memoryBarrierBuffers();
            _ = try moe_u.encodeMoeUnifiedDecodeS2(ctx.dev, &ctx.pipelines, &enc, .{
                .pack = .oq4e,
                .h_dim = H_DIM,
                .inter = INTER,
                .ns = NS_DIM,
                .e_dim = E_FULL,
                .act_in = fus_act,
                .inds = fus_inds,
                .scores = fus_scores,
                .gate = fus_gate,
                .w_q = w_dn_q,
                .w_scales = w_dn_s,
                .w_biases = w_dn_b,
                .sd_w_q = sd_w_q,
                .sd_w_scales = sd_w_s,
                .sd_w_biases = sd_w_b,
                .out = fus_out,
            });
            enc.end();
            _ = try cb.commitAndWait();
        }
        try std.testing.expect(fus_inds.hostSlice(u32).?[7] != saved_top);
        var mut_diffs_oq: usize = 0;
        for (saved_y, fus_out.hostSlice(u16).?) |a, b| mut_diffs_oq += @intFromBool(a != b);
        try std.testing.expect(mut_diffs_oq > 0);
    }
}

test "moe unified parity: fused-router S1 adversarial ties, stock MLX ties, and NaN/+Inf/-Inf exact 0-ULP parity" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    if (!isNaxMetal(&ctx)) return error.SkipZigTest;

    const E_FULL: usize = 256;
    const N_ADV: usize = 10;
    const BF16_QNAN: u16 = 0x7FC0;
    const BF16_POS_INF: u16 = 0x7F80;
    const BF16_NEG_INF: u16 = 0xFF80;

    // Build 10 adversarial logit rows:
    //  0: exact 16-way duplicate maxima at indices 0..15
    //  1: 6 distinct high logits + 16-way tie right at the top-8 boundary (indices 100..115)
    //  2: all 256 logits identical (0.0f) -> tie-break selects top 8 highest indices [255..248] / [248..255]
    //  3: single +qNaN at index 5, all others finite
    //  4: all +qNaN
    //  5: single +Inf at index 42, all others finite
    //  6: multiple +Inf at indices 10, 200, 250
    //  7: all -Inf
    //  8: extreme negative finite logits (-1000.0f) where exp -> 0, snorm = +Inf (!fin_norm)
    //  9: real stock MLX 0.33.0 BF16-rounded-probability tie row from `tests/data/router_ties_mlx_0_33_0.bin`
    const ties_bin = @embedFile("data/router_ties_mlx_0_33_0.bin");
    var adv_rows: [N_ADV][E_FULL]u16 = undefined;
    for (0..N_ADV) |r| {
        for (0..E_FULL) |e| adv_rows[r][e] = qs.f32ToBf16(-5.0);
    }
    // Row 0: 16-way duplicate maxima
    for (0..16) |e| adv_rows[0][e] = qs.f32ToBf16(3.5);
    // Row 1: 6 distinct top logits + 16-way tie at slots 6..7
    adv_rows[1][2] = qs.f32ToBf16(9.0);
    adv_rows[1][19] = qs.f32ToBf16(8.0);
    adv_rows[1][77] = qs.f32ToBf16(7.0);
    adv_rows[1][140] = qs.f32ToBf16(6.0);
    adv_rows[1][201] = qs.f32ToBf16(5.0);
    adv_rows[1][250] = qs.f32ToBf16(4.0);
    for (100..116) |e| adv_rows[1][e] = qs.f32ToBf16(3.0);
    // Row 2: all 256 equal (0.0f)
    for (0..E_FULL) |e| adv_rows[2][e] = qs.f32ToBf16(0.0);
    // Row 3: single +qNaN at index 5
    fillBf16(&adv_rows[3], 0xAD03, 2.0);
    adv_rows[3][5] = BF16_QNAN;
    // Row 4: all +qNaN
    for (0..E_FULL) |e| adv_rows[4][e] = BF16_QNAN;
    // Row 5: single +Inf at index 42
    fillBf16(&adv_rows[5], 0xAD05, 2.0);
    adv_rows[5][42] = BF16_POS_INF;
    // Row 6: multiple +Inf
    fillBf16(&adv_rows[6], 0xAD06, 2.0);
    adv_rows[6][10] = BF16_POS_INF;
    adv_rows[6][200] = BF16_POS_INF;
    adv_rows[6][250] = BF16_POS_INF;
    // Row 7: all -Inf
    for (0..E_FULL) |e| adv_rows[7][e] = BF16_NEG_INF;
    // Row 8: extreme negative finite logits (-1000.0f)
    for (0..E_FULL) |e| adv_rows[8][e] = qs.f32ToBf16(-1000.0);
    // Row 9: stock MLX 0.33.0 tie row 0
    for (0..E_FULL) |e| {
        const off = e * 2;
        adv_rows[9][e] = std.mem.readInt(u16, ties_bin[off..][0..2], .little);
    }

    // Check HINT mode (via HINT8 fused-router S1 vs `encodeMoeRouterSoftmax`) across ALL 10 adversarial rows at once (`M = 10` Form 2)!
    {
        var arena = try ctx.createArena(1024 * 1024 * 1024);
        defer arena.deinit();

        const x_m = try arena.allocTensor(&.{ N_ADV, K_DIM }, .bfloat16);
        const rl_m = try arena.allocTensor(&.{ N_ADV, E_FULL }, .bfloat16);
        const gate_m = try arena.allocTensor(&.{N_ADV}, .bfloat16);
        const w_gu = try arena.allocTensor(&.{ E_FULL, 2 * INTER, K_DIM }, .int8);
        const ws_gu = try arena.allocTensor(&.{ E_FULL, NB_K, 2 * INTER }, .float32);
        const w_sgu = try arena.allocTensor(&.{ 2 * NS_DIM, K_DIM }, .int8);
        const ws_sgu = try arena.allocTensor(&.{ NB_K, 2 * NS_DIM }, .float32);
        const w_dn = try arena.allocTensor(&.{ E_FULL, H_DIM, INTER }, .int8);
        const ws_dn = try arena.allocTensor(&.{ E_FULL, NB_I, H_DIM }, .float32);
        const w_sdn = try arena.allocTensor(&.{ H_DIM, NS_DIM }, .int8);
        const ws_sdn = try arena.allocTensor(&.{ NB_I, H_DIM }, .float32);

        const ref_inds = try arena.allocTensor(&.{ N_ADV, TOPK }, .uint32);
        const ref_scores = try arena.allocTensor(&.{ N_ADV, TOPK }, .bfloat16);
        const fus_inds = try arena.allocTensor(&.{N_ADV * TOPK}, .uint32);
        const fus_scores = try arena.allocTensor(&.{N_ADV * TOPK}, .bfloat16);
        const fus_sw = try arena.allocTensor(&.{N_ADV * (TOPK * INTER + NS_DIM)}, .float32);
        const fus_act = try arena.allocTensor(&.{N_ADV * (TOPK * INTER + NS_DIM)}, .bfloat16);
        const fus_out = try arena.allocTensor(&.{ N_ADV, H_DIM }, .bfloat16);

        fillBf16(x_m.hostSlice(u16).?, 0xAD10, 0.5);
        fillBf16(gate_m.hostSlice(u16).?, 0xAD11, 1.0);
        for (0..N_ADV) |r| {
            @memcpy(rl_m.hostSlice(u16).?[r * E_FULL ..][0..E_FULL], &adv_rows[r]);
        }
        fillI8(w_gu.hostSlice(i8).?, 0xAD12);
        fillF32(ws_gu.hostSlice(f32).?, 0xAD13, 0.01);
        fillI8(w_sgu.hostSlice(i8).?, 0xAD14);
        fillF32(ws_sgu.hostSlice(f32).?, 0xAD15, 0.01);
        fillI8(w_dn.hostSlice(i8).?, 0xAD16);
        fillF32(ws_dn.hostSlice(f32).?, 0xAD17, 0.01);
        fillI8(w_sdn.hostSlice(i8).?, 0xAD18);
        fillF32(ws_sdn.hostSlice(f32).?, 0xAD19, 0.01);

        {
            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            _ = try nax_int8.encodeMoeRouterSoftmax(ctx.dev, &ctx.pipelines, &enc, .{
                .logits = rl_m,
                .inds = ref_inds,
                .scores = ref_scores,
            });
            enc.end();
            _ = try cb.commitAndWait();
        }
        {
            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            _ = try moe_u.encodeMoeUnifiedVerify(ctx.dev, &ctx.pipelines, &enc, .{
                .pack = .hint8,
                .m_rows = N_ADV,
                .k_dim = K_DIM,
                .h_dim = H_DIM,
                .inter = INTER,
                .ns = NS_DIM,
                .e_dim = E_FULL,
                .x_in = x_m,
                .r_logits = rl_m,
                .inds = fus_inds,
                .scores = fus_scores,
                .gate = gate_m,
                .w_gu_q = w_gu,
                .w_gu_s = ws_gu,
                .w_sgu = w_sgu,
                .ws_sgu = ws_sgu,
                .w_dn_q = w_dn,
                .w_dn_s = ws_dn,
                .w_sdn = w_sdn,
                .ws_sdn = ws_sdn,
                .sw_scratch_f32 = fus_sw,
                .act_scratch = fus_act,
                .out = fus_out,
            });
            enc.end();
            _ = try cb.commitAndWait();
        }

        try std.testing.expectEqual(@as(usize, 0), countDiffsU32(ref_inds.hostSlice(u32).?, fus_inds.hostSlice(u32).?, "adv_hint_inds"));
        try std.testing.expectEqual(@as(usize, 0), countDiffsU16(ref_scores.hostSlice(u16).?, fus_scores.hostSlice(u16).?, "adv_hint_scores"));
        // Verify exact highest-index tie-break on Row 0 ([15, 14, ..., 8]) and Row 1 (slots 6..7 = [115, 114]).
        for (0..TOPK) |k| {
            try std.testing.expectEqual(@as(u32, @intCast(15 - k)), fus_inds.hostSlice(u32).?[k]);
        }
        try std.testing.expectEqual(@as(u32, 115), fus_inds.hostSlice(u32).?[TOPK + 6]);
        try std.testing.expectEqual(@as(u32, 114), fus_inds.hostSlice(u32).?[TOPK + 7]);
        // Verify NaN row (row 3) propagates NaN into scores (never silently finite!).
        for (0..TOPK) |k| {
            try std.testing.expect(std.math.isNan(qs.bf16ToF32(fus_scores.hostSlice(u16).?[3 * TOPK + k])));
        }
    }

    // Check oQ4e mode (via oQ4e fused-router S1 vs verbatim `ref_moe_router_topk_mlx_bf16`) across ALL 10 adversarial rows!
    {
        var arena = try ctx.createArena(640 * 1024 * 1024);
        defer arena.deinit();

        const x_1 = try arena.allocTensor(&.{ 1, K_DIM }, .bfloat16);
        const rl_1 = try arena.allocTensor(&.{ 1, E_FULL }, .bfloat16);
        const w_gu_q = try arena.allocTensor(&.{ E_FULL, 2 * INTER, K_DIM / 8 }, .uint32);
        const w_gu_s = try arena.allocTensor(&.{ E_FULL, 2 * INTER, K_DIM / 64 }, .bfloat16);
        const w_gu_b = try arena.allocTensor(&.{ E_FULL, 2 * INTER, K_DIM / 64 }, .bfloat16);
        const sg_w_q = try arena.allocTensor(&.{ NS_DIM, K_DIM / 4 }, .uint32);
        const sg_w_s = try arena.allocTensor(&.{ NS_DIM, K_DIM / 128 }, .bfloat16);
        const sg_w_b = try arena.allocTensor(&.{ NS_DIM, K_DIM / 128 }, .bfloat16);
        const su_w_q = try arena.allocTensor(&.{ NS_DIM, K_DIM / 4 }, .uint32);
        const su_w_s = try arena.allocTensor(&.{ NS_DIM, K_DIM / 128 }, .bfloat16);
        const su_w_b = try arena.allocTensor(&.{ NS_DIM, K_DIM / 128 }, .bfloat16);
        const g_w_q = try arena.allocTensor(&.{ 1, K_DIM / 4 }, .uint32);
        const g_w_s = try arena.allocTensor(&.{ 1, K_DIM / 64 }, .bfloat16);
        const g_w_b = try arena.allocTensor(&.{ 1, K_DIM / 64 }, .bfloat16);

        const ref_inds = try arena.allocTensor(&.{TOPK}, .uint32);
        const ref_scores = try arena.allocTensor(&.{TOPK}, .bfloat16);
        const fus_inds = try arena.allocTensor(&.{TOPK}, .uint32);
        const fus_scores = try arena.allocTensor(&.{TOPK}, .bfloat16);
        const fus_gate = try arena.allocTensor(&.{1}, .bfloat16);
        const fus_act = try arena.allocTensor(&.{TOPK * INTER + NS_DIM}, .bfloat16);

        fillBf16(x_1.hostSlice(u16).?, 0xAD20, 0.5);
        fillU32(w_gu_q.hostSlice(u32).?, 0xAD21);
        fillBf16(w_gu_s.hostSlice(u16).?, 0xAD22, 0.01);
        fillBf16(w_gu_b.hostSlice(u16).?, 0xAD23, 0.05);
        fillU32(sg_w_q.hostSlice(u32).?, 0xAD24);
        fillBf16(sg_w_s.hostSlice(u16).?, 0xAD25, 0.002);
        fillBf16(sg_w_b.hostSlice(u16).?, 0xAD26, 0.05);
        fillU32(su_w_q.hostSlice(u32).?, 0xAD27);
        fillBf16(su_w_s.hostSlice(u16).?, 0xAD28, 0.002);
        fillBf16(su_w_b.hostSlice(u16).?, 0xAD29, 0.05);
        fillU32(g_w_q.hostSlice(u32).?, 0xAD2A);
        fillBf16(g_w_s.hostSlice(u16).?, 0xAD2B, 0.002);
        fillBf16(g_w_b.hostSlice(u16).?, 0xAD2C, 0.05);

        for (0..N_ADV) |r| {
            @memcpy(rl_1.hostSlice(u16).?, &adv_rows[r]);
            @memset(fus_inds.hostSlice(u32).?, 0xCAFE_BABE);
            @memset(fus_scores.hostSlice(u16).?, CANARY_U16);
            {
                var cb = try ctx.beginCommandBuffer(true);
                var enc = try cb.beginCompute();
                try encodeOq4eRouterRef(ctx.dev, &ctx.pipelines, &enc, rl_1, ref_scores, ref_inds, 1, E_FULL);
                enc.end();
                _ = try cb.commitAndWait();
            }
            {
                var cb = try ctx.beginCommandBuffer(true);
                var enc = try cb.beginCompute();
                _ = try moe_u.encodeMoeUnifiedDecodeS1FusedRouter(ctx.dev, &ctx.pipelines, &enc, .{
                    .pack = .oq4e,
                    .k_dim = K_DIM,
                    .inter = INTER,
                    .ns = NS_DIM,
                    .e_dim = E_FULL,
                    .x_in = x_1,
                    .r_logits = rl_1,
                    .inds = fus_inds,
                    .scores = fus_scores,
                    .w_q = w_gu_q,
                    .w_scales = w_gu_s,
                    .w_biases = w_gu_b,
                    .sg_w_q = sg_w_q,
                    .sg_w_scales = sg_w_s,
                    .sg_w_biases = sg_w_b,
                    .su_w_q = su_w_q,
                    .su_w_scales = su_w_s,
                    .su_w_biases = su_w_b,
                    .g_w_q = g_w_q,
                    .g_w_scales = g_w_s,
                    .g_w_biases = g_w_b,
                    .gate_out = fus_gate,
                    .act_out = fus_act,
                });
                enc.end();
                _ = try cb.commitAndWait();
            }

            try std.testing.expectEqual(@as(usize, 0), countDiffsU32(ref_inds.hostSlice(u32).?, fus_inds.hostSlice(u32).?, "adv_oq4e_inds"));
            try std.testing.expectEqual(@as(usize, 0), countDiffsU16(ref_scores.hostSlice(u16).?, fus_scores.hostSlice(u16).?, "adv_oq4e_scores"));
            if (r == 0) {
                // Ascending order + highest-index tie-break: [8, 9, ..., 15]
                for (0..TOPK) |k| {
                    try std.testing.expectEqual(@as(u32, @intCast(8 + k)), fus_inds.hostSlice(u32).?[k]);
                }
            } else if (r == 1) {
                // Ascending order: slots 0..1 = [114, 115]
                try std.testing.expectEqual(@as(u32, 114), fus_inds.hostSlice(u32).?[0]);
                try std.testing.expectEqual(@as(u32, 115), fus_inds.hostSlice(u32).?[1]);
            } else if (r == 3) {
                // NaN row must propagate NaN into scores
                for (0..TOPK) |k| {
                    try std.testing.expect(std.math.isNan(qs.bf16ToF32(fus_scores.hostSlice(u16).?[k])));
                }
            }
        }
    }
}

test "moe unified parity: #250 HINT8 & HINT4L non-finite router logits (!fin_norm path, e_dim=256, M=1..8) 0-ULP parity" {
    var ctx = qs.Context.init(std.testing.allocator) catch return error.SkipZigTest;
    defer ctx.deinit();
    if (!isNaxMetal(&ctx)) return error.SkipZigTest;

    const E_FULL: usize = 256;
    const MAX_M: usize = 8;

    const BF16_QNAN: u16 = 0x7FC0;
    const BF16_POS_INF: u16 = 0x7F80;
    const BF16_NEG_INF: u16 = 0xFF80;

    // 8 rows hitting every non-finite !fin_norm case on e_dim == 256 (NaN, +Inf, -Inf, +Inf with
    // distinct finite value at index 255, plus finite control rows interleaved):
    var nf_rows: [MAX_M][E_FULL]u16 = undefined;
    for (0..MAX_M) |r| {
        fillBf16(&nf_rows[r], 0xF100 + @as(u64, r), 2.0);
    }
    // Row 0: single +qNaN at index 5, finite at 255
    nf_rows[0][5] = BF16_QNAN;
    nf_rows[0][E_FULL - 1] = qs.f32ToBf16(1.25);
    // Row 1: single +Inf at index 0, finite -5.0 at 255
    nf_rows[1][0] = BF16_POS_INF;
    nf_rows[1][E_FULL - 1] = qs.f32ToBf16(-5.0);
    // Row 2: all -Inf
    @memset(&nf_rows[2], BF16_NEG_INF);
    // Row 3: all +qNaN
    @memset(&nf_rows[3], BF16_QNAN);
    // Row 4: multiple +Inf (indices 10, 200, 255)
    nf_rows[4][10] = BF16_POS_INF;
    nf_rows[4][200] = BF16_POS_INF;
    nf_rows[4][E_FULL - 1] = BF16_POS_INF;
    // Row 5: finite control row
    // Row 6: single +qNaN at index 255 (lane 31 v1.w)
    nf_rows[6][E_FULL - 1] = BF16_QNAN;
    // Row 7: all -Inf except +Inf at index 255
    @memset(&nf_rows[7], BF16_NEG_INF);
    nf_rows[7][E_FULL - 1] = BF16_POS_INF;

    // 1. HINT8 across served M = 1, 2, 4
    {
        var arena = try ctx.createArena(1024 * 1024 * 1024);
        defer arena.deinit();

        const w_gu = try arena.allocTensor(&.{ E_FULL, 2 * INTER, K_DIM }, .int8);
        const ws_gu = try arena.allocTensor(&.{ E_FULL, NB_K, 2 * INTER }, .float32);
        const w_sgu = try arena.allocTensor(&.{ 2 * NS_DIM, K_DIM }, .int8);
        const ws_sgu = try arena.allocTensor(&.{ NB_K, 2 * NS_DIM }, .float32);
        const w_dn = try arena.allocTensor(&.{ E_FULL, H_DIM, INTER }, .int8);
        const ws_dn = try arena.allocTensor(&.{ E_FULL, NB_I, H_DIM }, .float32);
        const w_sdn = try arena.allocTensor(&.{ H_DIM, NS_DIM }, .int8);
        const ws_sdn = try arena.allocTensor(&.{ NB_I, H_DIM }, .float32);
        fillI8(w_gu.hostSlice(i8).?, 0xF201);
        fillF32(ws_gu.hostSlice(f32).?, 0xF202, 0.01);
        fillI8(w_sgu.hostSlice(i8).?, 0xF203);
        fillF32(ws_sgu.hostSlice(f32).?, 0xF204, 0.01);
        fillI8(w_dn.hostSlice(i8).?, 0xF205);
        fillF32(ws_dn.hostSlice(f32).?, 0xF206, 0.01);
        fillI8(w_sdn.hostSlice(i8).?, 0xF207);
        fillF32(ws_sdn.hostSlice(f32).?, 0xF208, 0.01);

        for ([_]usize{ 1, 2, 4 }) |m| {
            const m_i: i32 = @intCast(m);
            const x_m = try arena.allocTensor(&.{ m_i, K_DIM }, .bfloat16);
            const rl_m = try arena.allocTensor(&.{ m_i, E_FULL }, .bfloat16);
            const gate_m = try arena.allocTensor(&.{m_i}, .bfloat16);
            const ref_inds = try arena.allocTensor(&.{ m_i, TOPK }, .uint32);
            const ref_scores = try arena.allocTensor(&.{ m_i, TOPK }, .bfloat16);
            const fus_inds = try arena.allocTensor(&.{m_i * @as(i32, TOPK)}, .uint32);
            const fus_scores = try arena.allocTensor(&.{m_i * @as(i32, TOPK)}, .bfloat16);
            const fus_sw = try arena.allocTensor(&.{m_i * @as(i32, TOPK * INTER + NS_DIM)}, .float32);
            const fus_act = try arena.allocTensor(&.{m_i * @as(i32, TOPK * INTER + NS_DIM)}, .bfloat16);
            const fus_out = try arena.allocTensor(&.{ m_i, H_DIM }, .bfloat16);
            fillBf16(x_m.hostSlice(u16).?, 0xF210 + @as(u64, m), 0.5);
            fillBf16(gate_m.hostSlice(u16).?, 0xF220 + @as(u64, m), 1.0);
            for (0..m) |r| @memcpy(rl_m.hostSlice(u16).?[r * E_FULL ..][0..E_FULL], &nf_rows[r]);

            {
                var cb = try ctx.beginCommandBuffer(true);
                var enc = try cb.beginCompute();
                _ = try nax_int8.encodeMoeRouterSoftmax(ctx.dev, &ctx.pipelines, &enc, .{
                    .logits = rl_m,
                    .inds = ref_inds,
                    .scores = ref_scores,
                });
                enc.end();
                _ = try cb.commitAndWait();
            }
            {
                var cb = try ctx.beginCommandBuffer(true);
                var enc = try cb.beginCompute();
                if (m == 1) {
                    const res = try moe_u.encodeMoeUnifiedDecodeS1FusedRouter(ctx.dev, &ctx.pipelines, &enc, .{
                        .pack = .hint8,
                        .k_dim = K_DIM,
                        .inter = INTER,
                        .ns = NS_DIM,
                        .e_dim = E_FULL,
                        .x_in = x_m,
                        .r_logits = rl_m,
                        .inds = fus_inds,
                        .scores = fus_scores,
                        .w_q = w_gu,
                        .w_s = ws_gu,
                        .w_sgu = w_sgu,
                        .ws_sgu = ws_sgu,
                        .sw_scratch_f32 = fus_sw,
                        .act_out = fus_act,
                    });
                    try std.testing.expect(res.metrics.max_total_threads_per_threadgroup >= 512);
                } else {
                    _ = try moe_u.encodeMoeUnifiedVerify(ctx.dev, &ctx.pipelines, &enc, .{
                        .pack = .hint8,
                        .m_rows = @intCast(m),
                        .k_dim = K_DIM,
                        .h_dim = H_DIM,
                        .inter = INTER,
                        .ns = NS_DIM,
                        .e_dim = E_FULL,
                        .x_in = x_m,
                        .r_logits = rl_m,
                        .inds = fus_inds,
                        .scores = fus_scores,
                        .gate = gate_m,
                        .w_gu_q = w_gu,
                        .w_gu_s = ws_gu,
                        .w_sgu = w_sgu,
                        .ws_sgu = ws_sgu,
                        .w_dn_q = w_dn,
                        .w_dn_s = ws_dn,
                        .w_sdn = w_sdn,
                        .ws_sdn = ws_sdn,
                        .sw_scratch_f32 = fus_sw,
                        .act_scratch = fus_act,
                        .out = fus_out,
                    });
                }
                enc.end();
                _ = try cb.commitAndWait();
            }

            try std.testing.expectEqual(@as(usize, 0), countDiffsU32(ref_inds.hostSlice(u32).?, fus_inds.hostSlice(u32).?, "nf_hint8_inds"));
            try std.testing.expectEqual(@as(usize, 0), countDiffsU16(ref_scores.hostSlice(u16).?, fus_scores.hostSlice(u16).?, "nf_hint8_scores"));
            // All rows 0..min(m,4) are non-finite -> every top-8 index must be e_dim-1 (255) and score NaN.
            for (0..m) |r| {
                for (0..TOPK) |k| {
                    try std.testing.expectEqual(@as(u32, E_FULL - 1), fus_inds.hostSlice(u32).?[r * TOPK + k]);
                    try std.testing.expect(std.math.isNan(qs.bf16ToF32(fus_scores.hostSlice(u16).?[r * TOPK + k])));
                }
            }
        }
    }

    // 2. HINT4L across served M = 1, 2, 4, 8
    {
        var arena = try ctx.createArena(1024 * 1024 * 1024);
        defer arena.deinit();

        const w_gu = try arena.allocTensor(&.{ E_FULL, 2 * INTER, K_DIM / 2 }, .uint8);
        const ms_gu = try arena.allocTensor(&.{ E_FULL, 2 * INTER, NB_K }, .uint64);
        const ws_gu = try arena.allocTensor(&.{ E_FULL, 2 * INTER, NB_K }, .float32);
        const w_sgu = try arena.allocTensor(&.{ 2 * NS_DIM, K_DIM }, .int8);
        const ws_sgu = try arena.allocTensor(&.{ NB_K, 2 * NS_DIM }, .float32);
        const w_dn = try arena.allocTensor(&.{ E_FULL, H_DIM, INTER / 2 }, .uint8);
        const ms_dn = try arena.allocTensor(&.{ E_FULL, H_DIM, NB_I }, .uint64);
        const ws_dn = try arena.allocTensor(&.{ E_FULL, H_DIM, NB_I }, .float32);
        const w_sdn = try arena.allocTensor(&.{ H_DIM, NS_DIM }, .int8);
        const ws_sdn = try arena.allocTensor(&.{ NB_I, H_DIM }, .float32);
        fillU8(w_gu.hostSlice(u8).?, 0xF301);
        fillU64(ms_gu.hostSlice(u64).?, 0xF302);
        fillF32(ws_gu.hostSlice(f32).?, 0xF303, 0.01);
        fillI8(w_sgu.hostSlice(i8).?, 0xF304);
        fillF32(ws_sgu.hostSlice(f32).?, 0xF305, 0.01);
        fillU8(w_dn.hostSlice(u8).?, 0xF306);
        fillU64(ms_dn.hostSlice(u64).?, 0xF307);
        fillF32(ws_dn.hostSlice(f32).?, 0xF308, 0.01);
        fillI8(w_sdn.hostSlice(i8).?, 0xF309);
        fillF32(ws_sdn.hostSlice(f32).?, 0xF30A, 0.01);

        for ([_]usize{ 1, 2, 4, 8 }) |m| {
            const m_i: i32 = @intCast(m);
            const x_m = try arena.allocTensor(&.{ m_i, K_DIM }, .bfloat16);
            const rl_m = try arena.allocTensor(&.{ m_i, E_FULL }, .bfloat16);
            const gate_m = try arena.allocTensor(&.{m_i}, .bfloat16);
            const ref_inds = try arena.allocTensor(&.{ m_i, TOPK }, .uint32);
            const ref_scores = try arena.allocTensor(&.{ m_i, TOPK }, .bfloat16);
            const fus_inds = try arena.allocTensor(&.{m_i * @as(i32, TOPK)}, .uint32);
            const fus_scores = try arena.allocTensor(&.{m_i * @as(i32, TOPK)}, .bfloat16);
            const fus_sw = try arena.allocTensor(&.{m_i * @as(i32, TOPK * INTER + NS_DIM)}, .float32);
            const fus_act = try arena.allocTensor(&.{m_i * @as(i32, TOPK * INTER + NS_DIM)}, .bfloat16);
            const fus_out = try arena.allocTensor(&.{ m_i, H_DIM }, .bfloat16);
            fillBf16(x_m.hostSlice(u16).?, 0xF310 + @as(u64, m), 0.5);
            fillBf16(gate_m.hostSlice(u16).?, 0xF320 + @as(u64, m), 1.0);
            for (0..m) |r| @memcpy(rl_m.hostSlice(u16).?[r * E_FULL ..][0..E_FULL], &nf_rows[r]);

            {
                var cb = try ctx.beginCommandBuffer(true);
                var enc = try cb.beginCompute();
                _ = try nax_int8.encodeMoeRouterSoftmax(ctx.dev, &ctx.pipelines, &enc, .{
                    .logits = rl_m,
                    .inds = ref_inds,
                    .scores = ref_scores,
                });
                enc.end();
                _ = try cb.commitAndWait();
            }
            {
                var cb = try ctx.beginCommandBuffer(true);
                var enc = try cb.beginCompute();
                if (m == 1) {
                    const res = try moe_u.encodeMoeUnifiedDecodeS1FusedRouter(ctx.dev, &ctx.pipelines, &enc, .{
                        .pack = .hint4l,
                        .k_dim = K_DIM,
                        .inter = INTER,
                        .ns = NS_DIM,
                        .e_dim = E_FULL,
                        .x_in = x_m,
                        .r_logits = rl_m,
                        .inds = fus_inds,
                        .scores = fus_scores,
                        .w_q = w_gu,
                        .w_ms = ms_gu,
                        .w_s = ws_gu,
                        .w_sgu = w_sgu,
                        .ws_sgu = ws_sgu,
                        .sw_scratch_f32 = fus_sw,
                        .act_out = fus_act,
                    });
                    try std.testing.expect(res.metrics.max_total_threads_per_threadgroup >= 512);
                } else {
                    _ = try moe_u.encodeMoeUnifiedVerify(ctx.dev, &ctx.pipelines, &enc, .{
                        .pack = .hint4l,
                        .m_rows = @intCast(m),
                        .k_dim = K_DIM,
                        .h_dim = H_DIM,
                        .inter = INTER,
                        .ns = NS_DIM,
                        .e_dim = E_FULL,
                        .x_in = x_m,
                        .r_logits = rl_m,
                        .inds = fus_inds,
                        .scores = fus_scores,
                        .gate = gate_m,
                        .w_gu_q = w_gu,
                        .w_gu_ms = ms_gu,
                        .w_gu_s = ws_gu,
                        .w_sgu = w_sgu,
                        .ws_sgu = ws_sgu,
                        .w_dn_q = w_dn,
                        .w_dn_ms = ms_dn,
                        .w_dn_s = ws_dn,
                        .w_sdn = w_sdn,
                        .ws_sdn = ws_sdn,
                        .sw_scratch_f32 = fus_sw,
                        .act_scratch = fus_act,
                        .out = fus_out,
                    });
                }
                enc.end();
                _ = try cb.commitAndWait();
            }

            try std.testing.expectEqual(@as(usize, 0), countDiffsU32(ref_inds.hostSlice(u32).?, fus_inds.hostSlice(u32).?, "nf_hint4l_inds"));
            try std.testing.expectEqual(@as(usize, 0), countDiffsU16(ref_scores.hostSlice(u16).?, fus_scores.hostSlice(u16).?, "nf_hint4l_scores"));
            for (0..m) |r| {
                if (r == 5) continue; // finite control row
                for (0..TOPK) |k| {
                    try std.testing.expectEqual(@as(u32, E_FULL - 1), fus_inds.hostSlice(u32).?[r * TOPK + k]);
                    try std.testing.expect(std.math.isNan(qs.bf16ToF32(fus_scores.hostSlice(u16).?[r * TOPK + k])));
                }
            }
        }
    }
}

test "moe unified parity: HINT4L and HINT4v2 stage-2 exact left-to-right f32 reduction order ((d0+d1)+d2)+d3" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    if (!isNaxMetal(&ctx)) return error.SkipZigTest;

    var arena = try ctx.createArena(128 * 1024 * 1024);
    defer arena.deinit();

    const act_in = try arena.allocTensor(&.{TOPK * INTER + NS_DIM}, .bfloat16);
    const inds = try arena.allocTensor(&.{TOPK}, .uint32);
    const scores = try arena.allocTensor(&.{TOPK}, .bfloat16);
    const gate = try arena.allocTensor(&.{1}, .bfloat16);
    const ms_dn_u64 = try arena.allocTensor(&.{ E_TEST, H_DIM, NB_I }, .uint64);
    const ms_dn_u8 = try arena.allocTensor(&.{ E_TEST, H_DIM, INTER / 16 }, .uint8);
    const ws_dn = try arena.allocTensor(&.{ E_TEST, H_DIM, NB_I }, .float32);
    const w_sdn = try arena.allocTensor(&.{ H_DIM, NS_DIM }, .int8);
    const ws_sdn = try arena.allocTensor(&.{ NB_I, H_DIM }, .float32);
    const out = try arena.allocTensor(&.{ 1, H_DIM }, .bfloat16);

    @memset(act_in.hostSlice(u16).?, 0);
    @memset(inds.hostSlice(u32).?, 0);
    @memset(scores.hostSlice(u16).?, 0);
    @memset(gate.hostSlice(u16).?, 0);
    @memset(w_sdn.hostSlice(i8).?, 0);
    @memset(ws_sdn.hostSlice(f32).?, 0.0);

    // Only routed slot 0 (expert 0) contributes, with unit score and unit block scale.
    inds.hostSlice(u32).?[0] = 0;
    scores.hostSlice(u16).?[0] = qs.f32ToBf16(1.0);

    // Craft sub-group 0 (k = 0..15) so the four float4 dot products are:
    //   d0 = +/-2^24, d1 = +/-1, d2 = +/-1, d3 = -/+2^24
    // Under left-to-right ((d0 + d1) + d2) + d3, both +/-1 terms are absorbed into +/-2^24 -> 0.0 (0x0000).
    // Under paired (d0 + d1) + (d2 + d3), d2 + d3 = -/+2^24 +/- 1 is exact in f32 -> +/-1.0 (0x3F80 / 0xBF80).
    const act_s = act_in.hostSlice(u16).?;
    act_s[256] = qs.f32ToBf16(1.0); // block 1 control: the positive level * 1.0 when ws[1] != 0

    for ([_]moe_u.Pack{ .hint4l, .hint4v2_s16d16, .hint5v2_s16d16, .hint6v2_s16d16, .hint3v2_s16d16 }) |pack| {
        const w_dn_rb = packWeightBytesPerRow(pack, INTER);
        const w_dn = try arena.allocTensor(&.{ E_TEST, H_DIM, @intCast(w_dn_rb) }, .uint8);
        const sel: usize = switch (pack) {
            .hint4l => 7,
            .hint4v2_s16d16 => 24,
            .hint5v2_s16d16 => 1,
            .hint6v2_s16d16 => 46,
            .hint3v2_s16d16 => 130,
            .hint2v2_g8m5, .hint8, .oq4e => unreachable,
        };
        const pos4: u8 = switch (pack) {
            .hint4l => 8,
            .hint4v2_s16d16 => 2,
            .hint5v2_s16d16 => 6,
            .hint6v2_s16d16 => 4,
            .hint3v2_s16d16 => 0, // +8
            .hint2v2_g8m5, .hint8, .oq4e => unreachable,
        };
        const neg_c: u8 = switch (pack) {
            .hint4l => 7, // -4
            .hint4v2_s16d16 => 1, // -4
            .hint5v2_s16d16 => 3, // -4
            .hint6v2_s16d16 => 1, // -4
            .hint3v2_s16d16 => 4, // -4
            .hint2v2_g8m5, .hint8, .oq4e => unreachable,
        };
        // No HINT3 selector holds both +4 and -4, so its positive level is +8 with half the input.
        const pos_val: f32 = if (pack == .hint3v2_s16d16) 8.0 else 4.0;
        act_s[0] = qs.f32ToBf16(16777216.0 / pos_val);
        act_s[4] = qs.f32ToBf16(1.0 / pos_val);
        act_s[8] = qs.f32ToBf16(1.0 / pos_val);
        act_s[12] = qs.f32ToBf16(4194304.0);
        try std.testing.expectEqual(@as(f64, pos_val), cpuHint4Level(pack, sel, pos4));
        try std.testing.expectEqual(@as(f64, -4.0), cpuHint4Level(pack, sel, neg_c));

        const w_s = w_dn.hostSlice(u8).?;
        const ms_s64 = ms_dn_u64.hostSlice(u64).?;
        const ms_s8 = ms_dn_u8.hostSlice(u8).?;
        const ws_s = ws_dn.hostSlice(f32).?;
        @memset(w_s, 0);
        @memset(ms_s64, 0);
        @memset(ms_s8, 0);
        @memset(ws_s, 0.0);

        const n_check: usize = 16;
        var expected: [n_check]u16 = undefined;
        for (0..n_check) |col| {
            const flip = (col & 4) != 0;
            const add_blk1 = col >= 8;
            const fl = flippedLevels(pack, @intCast(sel), pos4, neg_c);
            const c_pos = if (flip) fl.pos else pos4;
            const c_neg = if (flip) fl.neg else neg_c;
            const sel0: usize = if (flip) fl.sel else sel;

            if (isHint4M8(pack)) {
                ms_s8[col * (INTER / 16) + 0] = @intCast(sel0);
                ms_s8[col * (INTER / 16) + 16] = @intCast(sel);
            } else {
                ms_s64[col * NB_I + 0] = @intCast(sel0);
                ms_s64[col * NB_I + 1] = @intCast(sel);
            }
            ws_s[col * NB_I + 0] = 1.0;
            ws_s[col * NB_I + 1] = if (add_blk1) 1.0 else 0.0;

            const w_row = w_s[col * w_dn_rb ..][0..w_dn_rb];
            writePackedCode(pack, w_row, 0, c_pos);
            writePackedCode(pack, w_row, 4, c_pos);
            writePackedCode(pack, w_row, 8, c_pos);
            writePackedCode(pack, w_row, 12, c_neg);
            writePackedCode(pack, w_row, 256, pos4);

            // Exact host f32 emulation of stage-2 h4_s2_dot16: ((d0 + d1) + d2) + d3.
            const d0: f32 = @as(f32, @floatCast(cpuHint4Level(pack, sel0, c_pos))) * qs.bf16ToF32(act_s[0]);
            const d1: f32 = @as(f32, @floatCast(cpuHint4Level(pack, sel0, c_pos))) * qs.bf16ToF32(act_s[4]);
            const d2: f32 = @as(f32, @floatCast(cpuHint4Level(pack, sel0, c_pos))) * qs.bf16ToF32(act_s[8]);
            const d3: f32 = @as(f32, @floatCast(cpuHint4Level(pack, sel0, c_neg))) * qs.bf16ToF32(act_s[12]);
            const ltr: f32 = ((d0 + d1) + d2) + d3;
            const paired: f32 = (d0 + d1) + (d2 + d3);
            // Prove the input distinguishes left-to-right from paired reduction before launching GPU.
            try std.testing.expect(qs.f32ToBf16(ltr) != qs.f32ToBf16(paired));
            const blk1: f32 = if (add_blk1) @as(f32, @floatCast(cpuHint4Level(pack, sel, pos4))) * qs.bf16ToF32(act_s[256]) else 0.0;
            expected[col] = qs.f32ToBf16(ltr + blk1);
        }

        @memset(out.hostSlice(u16).?, 0xDEAD);
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        _ = try moe_u.encodeMoeUnifiedDecodeS2(ctx.dev, &ctx.pipelines, &enc, .{
            .pack = pack,
            .h_dim = H_DIM,
            .inter = INTER,
            .ns = NS_DIM,
            .e_dim = E_TEST,
            .act_in = act_in,
            .inds = inds,
            .scores = scores,
            .gate = gate,
            .w_q = w_dn,
            .w_ms = if (isHint4M8(pack)) ms_dn_u8 else ms_dn_u64,
            .w_s = ws_dn,
            .w_sdn = w_sdn,
            .ws_sdn = ws_sdn,
            .out = out,
        });
        enc.end();
        _ = try cb.commitAndWait();

        const got = out.hostSlice(u16).?;
        for (0..n_check) |col| {
            try std.testing.expectEqual(expected[col], got[col]);
        }
    }
}

test "moe unified parity: HINT4/5/6v2 s16d16 INTER=768 general stage-2 loop (M=1 CPU oracle + block-2 mutant + M=2,4,8 verify)" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    if (!isNaxMetal(&ctx)) return error.SkipZigTest;

    const INTER_G: usize = 768;
    const NB_IG: usize = INTER_G / 256; // 3 != 2 -> executes general `g += 2` loop in S2
    const NS_G: usize = 512;
    const M_MAX_G: usize = 8;

    const ref_routed_act = try std.testing.allocator.alloc(u16, M_MAX_G * TOPK * INTER_G);
    defer std.testing.allocator.free(ref_routed_act);
    const ref_shared_act = try std.testing.allocator.alloc(u16, M_MAX_G * NS_G);
    defer std.testing.allocator.free(ref_shared_act);
    const ref_out = try std.testing.allocator.alloc(u16, M_MAX_G * H_DIM);
    defer std.testing.allocator.free(ref_out);
    const cpu_routed = try std.testing.allocator.alloc(f64, TOPK * INTER_G);
    defer std.testing.allocator.free(cpu_routed);
    const cpu_shared = try std.testing.allocator.alloc(f64, NS_G);
    defer std.testing.allocator.free(cpu_shared);
    const cpu_out = try std.testing.allocator.alloc(f64, H_DIM);
    defer std.testing.allocator.free(cpu_out);

    for (ALL_HINTV2_PACKS) |pack| {
        var arena = try ctx.createArena(320 * 1024 * 1024);
        defer arena.deinit();

        const x_all = try arena.allocTensor(&.{ M_MAX_G, K_DIM }, .bfloat16);
        const inds_all = try arena.allocTensor(&.{M_MAX_G * TOPK}, .uint32);
        const scores_all = try arena.allocTensor(&.{M_MAX_G * TOPK}, .bfloat16);
        const gate_all = try arena.allocTensor(&.{M_MAX_G}, .bfloat16);

        const w_gu_rb = packWeightBytesPerRow(pack, K_DIM);
        const w_gu = try arena.allocTensor(&.{ E_TEST, 2 * INTER_G, @intCast(w_gu_rb) }, .uint8);
        const ms_gu = try arena.allocTensor(&.{ E_TEST, 2 * INTER_G, @intCast(packMsLastDim(pack, K_DIM)) }, .uint8);
        const ws_gu = try arena.allocTensor(&.{ E_TEST, 2 * INTER_G, NB_K }, .float32);
        const w_sgu = try arena.allocTensor(&.{ 2 * NS_G, K_DIM }, .int8);
        const ws_sgu = try arena.allocTensor(&.{ NB_K, 2 * NS_G }, .float32);

        const w_dn_rb = packWeightBytesPerRow(pack, INTER_G);
        const w_dn = try arena.allocTensor(&.{ E_TEST, H_DIM, @intCast(w_dn_rb) }, .uint8);
        const ms_dn = try arena.allocTensor(&.{ E_TEST, H_DIM, @intCast(packMsLastDim(pack, INTER_G)) }, .uint8);
        const ws_dn = try arena.allocTensor(&.{ E_TEST, H_DIM, NB_IG }, .float32);
        const w_sdn = try arena.allocTensor(&.{ H_DIM, NS_G }, .int8);
        const ws_sdn = try arena.allocTensor(&.{ NS_G / 256, H_DIM }, .float32);

        fillBf16(x_all.hostSlice(u16).?, 0x7691, 0.5);
        fillCollidingRoutes(inds_all.hostSlice(u32).?, scores_all.hostSlice(u16).?, gate_all.hostSlice(u16).?, M_MAX_G, 0x7692);
        fillU8(w_gu.hostSlice(u8).?, 0x7693);
        fillU8(ms_gu.hostSlice(u8).?, 0x7695);
        fillF32(ws_gu.hostSlice(f32).?, 0x7696, 0.01);
        fillI8(w_sgu.hostSlice(i8).?, 0x7697);
        fillF32(ws_sgu.hostSlice(f32).?, 0x7698, 0.01);
        fillU8(w_dn.hostSlice(u8).?, 0x7699);
        fillU8(ms_dn.hostSlice(u8).?, 0x769B);
        fillF32(ws_dn.hostSlice(f32).?, 0x769C, 0.01);
        fillI8(w_sdn.hostSlice(i8).?, 0x769D);
        fillF32(ws_sdn.hostSlice(f32).?, 0x769E, 0.01);

        const dec = try GuardedDecodeBufs.init(&arena, INTER_G, NS_G, H_DIM);
        const scratch = try GuardedVerifyScratch.init(&arena, INTER_G, NS_G);
        const act_cap = M_MAX_G * (TOPK * INTER_G + NS_G);
        const act_ver = try Guarded1dBf16.init(&arena, act_cap);
        const out_ver = try GuardedOutBf16.init(&arena, M_MAX_G, H_DIM);

        for (0..M_MAX_G) |r| {
            dec.poison(CANARY_U16);
            dec.gate.payload()[0] = gate_all.hostSlice(u16).?[r];

            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            _ = try moe_u.encodeMoeUnifiedDecodeS1(ctx.dev, &ctx.pipelines, &enc, .{
                .pack = pack,
                .k_dim = K_DIM,
                .inter = INTER_G,
                .ns = NS_G,
                .e_dim = E_TEST,
                .x_in = try x_all.sliceDim0(r, 1),
                .inds = try inds_all.sliceDim0(r * TOPK, TOPK),
                .w_q = w_gu,
                .w_ms = ms_gu,
                .w_s = ws_gu,
                .w_sgu = w_sgu,
                .ws_sgu = ws_sgu,
                .sw_scratch_f32 = dec.sw_view,
                .act_out = dec.act_view,
            });
            enc.memoryBarrierBuffers();
            _ = try moe_u.encodeMoeUnifiedDecodeS2(ctx.dev, &ctx.pipelines, &enc, .{
                .pack = pack,
                .h_dim = H_DIM,
                .inter = INTER_G,
                .ns = NS_G,
                .e_dim = E_TEST,
                .act_in = dec.act_view,
                .inds = try inds_all.sliceDim0(r * TOPK, TOPK),
                .scores = try scores_all.sliceDim0(r * TOPK, TOPK),
                .gate = dec.gate_view,
                .w_q = w_dn,
                .w_ms = ms_dn,
                .w_s = ws_dn,
                .w_sdn = w_sdn,
                .ws_sdn = ws_sdn,
                .out = dec.out_view,
            });
            enc.end();
            _ = try cb.commitAndWait();

            try dec.assertUntouched(CANARY_U16, "inter768_m1_decode_guard");
            const act_s = dec.act.payload();
            @memcpy(ref_routed_act[r * TOPK * INTER_G ..][0 .. TOPK * INTER_G], act_s[0 .. TOPK * INTER_G]);
            @memcpy(ref_shared_act[r * NS_G ..][0..NS_G], act_s[TOPK * INTER_G ..][0..NS_G]);
            @memcpy(ref_out[r * H_DIM ..][0..H_DIM], dec.out.payload());
        }

        const ms_gu_ref: Hint4MsSlice = .{ .u8_bytes = ms_gu.hostSlice(u8).? };
        const ms_dn_ref: Hint4MsSlice = .{ .u8_bytes = ms_dn.hostSlice(u8).? };

        for ([_]usize{ 0, 1 }) |r| {
            cpuHint4lMoe1RowRef(
                pack,
                INTER_G,
                NS_G,
                x_all.hostSlice(u16).?[r * K_DIM ..][0..K_DIM],
                inds_all.hostSlice(u32).?[r * TOPK ..][0..TOPK],
                scores_all.hostSlice(u16).?[r * TOPK ..][0..TOPK],
                gate_all.hostSlice(u16).?[r],
                w_gu.hostSlice(u8).?,
                ms_gu_ref,
                ws_gu.hostSlice(f32).?,
                w_sgu.hostSlice(i8).?,
                ws_sgu.hostSlice(f32).?,
                w_dn.hostSlice(u8).?,
                ms_dn_ref,
                ws_dn.hostSlice(f32).?,
                w_sdn.hostSlice(i8).?,
                ws_sdn.hostSlice(f32).?,
                cpu_routed,
                cpu_shared,
                cpu_out,
            );
            try verifyBf16AgainstF64Oracle(ref_routed_act[r * TOPK * INTER_G ..][0 .. TOPK * INTER_G], cpu_routed, 2, 2e-3, 5e-4, "inter768_cpu_s1_routed");
            try verifyBf16AgainstF64Oracle(ref_shared_act[r * NS_G ..][0..NS_G], cpu_shared, 1, 1e-3, 1e-4, "inter768_cpu_s1_shared");
            cpuHint4lMoeS2RowRef(
                pack,
                INTER_G,
                NS_G,
                ref_routed_act[r * TOPK * INTER_G ..][0 .. TOPK * INTER_G],
                ref_shared_act[r * NS_G ..][0..NS_G],
                inds_all.hostSlice(u32).?[r * TOPK ..][0..TOPK],
                scores_all.hostSlice(u16).?[r * TOPK ..][0..TOPK],
                gate_all.hostSlice(u16).?[r],
                w_dn.hostSlice(u8).?,
                ms_dn_ref,
                ws_dn.hostSlice(f32).?,
                w_sdn.hostSlice(i8).?,
                ws_sdn.hostSlice(f32).?,
                cpu_out,
            );
            try verifyBf16AgainstF64Oracle(ref_out[r * H_DIM ..][0..H_DIM], cpu_out, 1, 1e-3, 1e-4, "inter768_cpu_s2_out");

            if (r == 0) {
                var mut_col: usize = 0;
                for (cpu_out, 0..) |v, idx| {
                    if (@abs(v) > 0.1) {
                        mut_col = idx;
                        break;
                    }
                }
                var best_k: usize = 512;
                var best_abs: f64 = -1.0;
                for (512..INTER_G) |k| {
                    const a = @abs(cpu_routed[k]);
                    if (a > best_abs) {
                        best_abs = a;
                        best_k = k;
                    }
                }
                const e0: usize = inds_all.hostSlice(u32).?[0];
                const w_dn_slice = w_dn.hostSlice(u8).?;
                const w_dn_row = w_dn_slice[(e0 * H_DIM + mut_col) * w_dn_rb ..][0..w_dn_rb];
                const orig_code = readPackedCode(pack, w_dn_row, best_k);
                const sign_bit_mask: u8 = @intCast(packNumCodes(pack) / 2);
                writePackedCode(pack, w_dn_row, best_k, orig_code ^ sign_bit_mask);
                defer writePackedCode(pack, w_dn_row, best_k, orig_code);

                dec.poison(CANARY_U16);
                dec.gate.payload()[0] = gate_all.hostSlice(u16).?[0];
                var cb_m = try ctx.beginCommandBuffer(true);
                var enc_m = try cb_m.beginCompute();
                _ = try moe_u.encodeMoeUnifiedDecodeS1(ctx.dev, &ctx.pipelines, &enc_m, .{
                    .pack = pack,
                    .k_dim = K_DIM,
                    .inter = INTER_G,
                    .ns = NS_G,
                    .e_dim = E_TEST,
                    .x_in = try x_all.sliceDim0(0, 1),
                    .inds = try inds_all.sliceDim0(0, TOPK),
                    .w_q = w_gu,
                    .w_ms = ms_gu,
                    .w_s = ws_gu,
                    .w_sgu = w_sgu,
                    .ws_sgu = ws_sgu,
                    .sw_scratch_f32 = dec.sw_view,
                    .act_out = dec.act_view,
                });
                enc_m.memoryBarrierBuffers();
                _ = try moe_u.encodeMoeUnifiedDecodeS2(ctx.dev, &ctx.pipelines, &enc_m, .{
                    .pack = pack,
                    .h_dim = H_DIM,
                    .inter = INTER_G,
                    .ns = NS_G,
                    .e_dim = E_TEST,
                    .act_in = dec.act_view,
                    .inds = try inds_all.sliceDim0(0, TOPK),
                    .scores = try scores_all.sliceDim0(0, TOPK),
                    .gate = dec.gate_view,
                    .w_q = w_dn,
                    .w_ms = ms_dn,
                    .w_s = ws_dn,
                    .w_sdn = w_sdn,
                    .ws_sdn = ws_sdn,
                    .out = dec.out_view,
                });
                enc_m.end();
                _ = try cb_m.commitAndWait();

                try std.testing.expectError(
                    error.CpuOracleMismatch,
                    verifyBf16AgainstF64Oracle(dec.out.payload(), cpu_out, 2, 5e-3, 5e-4, "inter768_blk2_gpu_mutant"),
                );
            }
        }

        for ([_]usize{ 2, 4, 8 }) |m| {
            scratch.poison();
            act_ver.poison(CANARY_U16);
            out_ver.poison(CANARY_U16);

            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            _ = try moe_u.encodeMoeUnifiedVerify(ctx.dev, &ctx.pipelines, &enc, .{
                .pack = pack,
                .m_rows = @intCast(m),
                .k_dim = K_DIM,
                .h_dim = H_DIM,
                .inter = INTER_G,
                .ns = NS_G,
                .e_dim = E_TEST,
                .x_in = try x_all.sliceDim0(0, m),
                .inds = try inds_all.sliceDim0(0, m * TOPK),
                .scores = try scores_all.sliceDim0(0, m * TOPK),
                .gate = try gate_all.sliceDim0(0, m),
                .w_gu_q = w_gu,
                .w_gu_ms = ms_gu,
                .w_gu_s = ws_gu,
                .w_sgu = w_sgu,
                .ws_sgu = ws_sgu,
                .w_dn_q = w_dn,
                .w_dn_ms = ms_dn,
                .w_dn_s = ws_dn,
                .w_sdn = w_sdn,
                .ws_sdn = ws_sdn,
                .sw_scratch_f32 = scratch.sw_ver,
                .act_scratch = try act_ver.slice(act_cap),
                .out = try out_ver.slice(m),
            });
            enc.end();
            _ = try cb.commitAndWait();

            const used_elems = m * (TOPK * INTER_G + NS_G);
            try scratch.assertHeadTail(used_elems, "inter768_verify_scratch");
            try expectAllRowsActEqual(pack, m, ref_routed_act, ref_shared_act, null, act_ver.payload(), INTER_G, NS_G, "inter768_ver_s1_routed", "inter768_ver_s1_shared");
            try act_ver.assertHeadTail(used_elems, CANARY_U16, "inter768_act_guard");
            try std.testing.expectEqual(@as(usize, 0), countDiffsU16(ref_out[0 .. m * H_DIM], out_ver.payload()[0 .. m * H_DIM], "inter768_ver_s2_out"));
            try out_ver.assertHeadTail(m, CANARY_U16, "inter768_out_guard");
        }
    }
}

// ── Exact Integer-Level S1 Sum-Order Reference & 4096/8192/16384-Pair GPU Level Pin + Live Mutants (B1) ──

fn cpuHint4v2Dot16PairedF32(
    pack: moe_u.Pack,
    x_bf16: []const u16,
    w_row: []const u8,
    ms_row: []const u8,
    k0: usize,
) f32 {
    var d4: [4]f32 = undefined;
    for (0..4) |q| {
        const base = k0 + q * 4;
        const sel = readPackedMScale(pack, ms_row, base);
        var sum: f32 = 0.0;
        for (0..4) |j| {
            const k = base + j;
            const code: usize = readPackedCode(pack, w_row, k);
            const wv: f32 = @floatCast(cpuHint4Level(pack, sel, code));
            const xv: f32 = qs.bf16ToF32(x_bf16[k]);
            sum = @mulAdd(f32, wv, xv, sum);
        }
        d4[q] = sum;
    }
    return (d4[0] + d4[1]) + (d4[2] + d4[3]);
}

fn cpuHint4v2S1DotExactOrderF32(
    pack: moe_u.Pack,
    x_bf16: []const u16,
    w_row: []const u8,
    ms_row: []const u8,
    ws_row: []const f32,
    k_dim: usize,
) f32 {
    const nb = k_dim / 256;
    var lane_acc: [32]f32 = @splat(0.0);
    for (0..32) |lane| {
        const blk4 = lane >> 3;
        const chunk32 = lane & 7;
        var acc: f32 = 0.0;
        var g0: usize = 0;
        while (g0 < nb) : (g0 += 4) {
            const g = g0 + blk4;
            const k_base = g * 256 + chunk32 * 32;
            const d0 = cpuHint4v2Dot16PairedF32(pack, x_bf16, w_row, ms_row, k_base);
            const d1 = cpuHint4v2Dot16PairedF32(pack, x_bf16, w_row, ms_row, k_base + 16);
            acc = @mulAdd(f32, d0 + d1, ws_row[g], acc);
        }
        lane_acc[lane] = acc;
    }
    var step: usize = 1;
    while (step < 32) : (step <<= 1) {
        var next: [32]f32 = undefined;
        for (0..32) |l| next[l] = lane_acc[l] + lane_acc[l ^ step];
        lane_acc = next;
    }
    return lane_acc[0];
}

fn cpuHint4v2S1SwigluExactOrderF32(
    pack: moe_u.Pack,
    x_bf16: []const u16,
    w_gu: []const u8,
    ms_gu: []const u8,
    ws_gu: []const f32,
    ex: usize,
    col: usize,
    inter: usize,
    k_dim: usize,
) f32 {
    const nb = k_dim / 256;
    const rb = packWeightBytesPerRow(pack, k_dim);
    const ms_d = packMsLastDim(pack, k_dim);
    const row_g = ex * (2 * inter) + col;
    const row_u = row_g + inter;
    const g_f32 = cpuHint4v2S1DotExactOrderF32(
        pack,
        x_bf16,
        w_gu[row_g * rb ..][0..rb],
        ms_gu[row_g * ms_d ..][0..ms_d],
        ws_gu[row_g * nb ..][0..nb],
        k_dim,
    );
    const u_f32 = cpuHint4v2S1DotExactOrderF32(
        pack,
        x_bf16,
        w_gu[row_u * rb ..][0..rb],
        ms_gu[row_u * ms_d ..][0..ms_d],
        ws_gu[row_u * nb ..][0..nb],
        k_dim,
    );
    const gv: f32 = qs.bf16ToF32(qs.f32ToBf16(g_f32));
    const uv: f32 = qs.bf16ToF32(qs.f32ToBf16(u_f32));
    return (gv / (1.0 + @exp(-gv))) * uv;
}

fn cpuHint4SharedS1SwigluExactOrderF32(
    x_bf16: []const u16,
    w_sgu: []const i8,
    ws_sgu: []const f32,
    col: usize,
    ns: usize,
    k_dim: usize,
) f32 {
    const nb = k_dim / 256;
    const n_tot = 2 * ns;
    var lane_g: [32]f32 = @splat(0.0);
    var lane_u: [32]f32 = @splat(0.0);
    for (0..32) |lane| {
        const half_sg = lane >> 4;
        const sub = lane & 15;
        var acc_g: f32 = 0.0;
        var acc_u: f32 = 0.0;
        var g = half_sg;
        while (g < nb) : (g += 2) {
            const k0 = g * 256 + sub * 16;
            var dg4: [4]f32 = undefined;
            var du4: [4]f32 = undefined;
            for (0..4) |q| {
                var sg: f32 = 0.0;
                var su: f32 = 0.0;
                for (0..4) |j| {
                    const k = k0 + q * 4 + j;
                    const xv = qs.bf16ToF32(x_bf16[k]);
                    const wg: f32 = @floatFromInt(w_sgu[col * k_dim + k]);
                    const wu: f32 = @floatFromInt(w_sgu[(ns + col) * k_dim + k]);
                    sg = @mulAdd(f32, wg, xv, sg);
                    su = @mulAdd(f32, wu, xv, su);
                }
                dg4[q] = sg;
                du4[q] = su;
            }
            const dg = (dg4[0] + dg4[1]) + (dg4[2] + dg4[3]);
            const du = (du4[0] + du4[1]) + (du4[2] + du4[3]);
            acc_g = @mulAdd(f32, dg, ws_sgu[g * n_tot + col], acc_g);
            acc_u = @mulAdd(f32, du, ws_sgu[g * n_tot + ns + col], acc_u);
        }
        lane_g[lane] = acc_g;
        lane_u[lane] = acc_u;
    }
    var step: usize = 1;
    while (step < 32) : (step <<= 1) {
        var ng: [32]f32 = undefined;
        var nu: [32]f32 = undefined;
        for (0..32) |l| {
            ng[l] = lane_g[l] + lane_g[l ^ step];
            nu[l] = lane_u[l] + lane_u[l ^ step];
        }
        lane_g = ng;
        lane_u = nu;
    }
    const gv: f32 = qs.bf16ToF32(qs.f32ToBf16(lane_g[0]));
    const uv: f32 = qs.bf16ToF32(qs.f32ToBf16(lane_u[0]));
    return (gv / (1.0 + @exp(-gv))) * uv;
}

/// Exact f32 butterfly matching `MoeUnifiedMidFwht256Core` (`apply_sign_mask8` + `butterfly_unscaled<8, 256>` + `* 0.0625f` + `f32ToBf16`).
fn cpuFwht256RowExactBf16(sw_row: []const f32, out_bf16: []u16) void {
    std.debug.assert(sw_row.len == out_bf16.len and (sw_row.len % 256) == 0);
    for (0..sw_row.len / 256) |blk| {
        const base = blk * 256;
        var v: [256]f32 = undefined;
        for (0..256) |j| {
            const bits: u32 = @bitCast(sw_row[base + j]);
            const flip: u32 = if (splitmixSignF64(base + j) < 0.0) 0x8000_0000 else 0;
            v[j] = @bitCast(bits ^ flip);
        }
        var step: usize = 1;
        while (step < 256) : (step <<= 1) {
            var i: usize = 0;
            while (i < 256) : (i += step * 2) {
                for (0..step) |j| {
                    const a = v[i + j];
                    const b = v[i + j + step];
                    v[i + j] = a + b;
                    v[i + j + step] = a - b;
                }
            }
        }
        for (0..256) |j| out_bf16[base + j] = qs.f32ToBf16(v[j] * 0.0625);
    }
}

/// `.reversed` is the mutant that proves the stage 2 check sees a wrong order of the sum.
const S2SumOrder = enum { kernel, reversed };

fn cpuHint4v2S2Dot16LtrF32(
    pack: moe_u.Pack,
    act_row: []const u16,
    w_row: []const u8,
    ms_row: []const u8,
    k0: usize,
    order: S2SumOrder,
) f32 {
    var d4: [4]f32 = undefined;
    for (0..4) |q| {
        const base = k0 + q * 4;
        var sum: f32 = 0.0;
        for (0..4) |j| {
            const k = base + j;
            const sel: usize = readPackedMScale(pack, ms_row, k);
            const code: usize = readPackedCode(pack, w_row, k);
            const wv: f32 = @floatCast(cpuHint4Level(pack, sel, code));
            const xv: f32 = qs.bf16ToF32(act_row[k]);
            sum = @mulAdd(f32, wv, xv, sum);
        }
        d4[q] = sum;
    }
    return switch (order) {
        .kernel => ((d4[0] + d4[1]) + d4[2]) + d4[3],
        .reversed => ((d4[3] + d4[2]) + d4[1]) + d4[0],
    };
}

fn cpuHint4v2S2ExactOrderBf16(
    pack: moe_u.Pack,
    inter: usize,
    ns: usize,
    act_routed: []const u16,
    act_shared: []const u16,
    inds_row: []const u32,
    scores_row: []const u16,
    gate_bf16: u16,
    w_dn: []const u8,
    ms_dn: []const u8,
    ws_dn: []const f32,
    w_sdn: []const i8,
    ws_sdn: []const f32,
    col: usize,
    order: S2SumOrder,
) u16 {
    const nb_i = inter / 256;
    const nb_s = ns / 256;
    const rb = packWeightBytesPerRow(pack, inter);
    const ms_d = packMsLastDim(pack, inter);
    var lane_acc: [32]f32 = @splat(0.0);
    var sh_lane: [32]f32 = @splat(0.0);
    for (0..32) |lane| {
        const half_sg = lane >> 4;
        const sub = lane & 15;
        var sh_acc: f32 = 0.0;
        var g_s = half_sg;
        while (g_s < nb_s) : (g_s += 2) {
            const k0_s = g_s * 256 + sub * 16;
            var sd4: [4]f32 = undefined;
            for (0..4) |q| {
                var s: f32 = 0.0;
                for (0..4) |j| {
                    const k = k0_s + q * 4 + j;
                    const wv: f32 = @floatFromInt(w_sdn[col * ns + k]);
                    const xv: f32 = qs.bf16ToF32(act_shared[k]);
                    s = @mulAdd(f32, wv, xv, s);
                }
                sd4[q] = s;
            }
            sh_acc = @mulAdd(f32, ((sd4[0] + sd4[1]) + sd4[2]) + sd4[3], ws_sdn[g_s * H_DIM + col], sh_acc);
        }
        sh_lane[lane] = sh_acc;

        var tok_acc: f32 = 0.0;
        for (0..TOPK) |t| {
            const ex: usize = inds_row[t];
            if (ex >= E_TEST) continue;
            const row = ex * H_DIM + col;
            var expert_acc: f32 = 0.0;
            var g_i = half_sg;
            while (g_i < nb_i) : (g_i += 2) {
                const k0_i = g_i * 256 + sub * 16;
                const d16 = cpuHint4v2S2Dot16LtrF32(
                    pack,
                    act_routed[t * inter ..][0..inter],
                    w_dn[row * rb ..][0..rb],
                    ms_dn[row * ms_d ..][0..ms_d],
                    k0_i,
                    order,
                );
                expert_acc = @mulAdd(f32, d16, ws_dn[row * nb_i + g_i], expert_acc);
            }
            tok_acc = @mulAdd(f32, expert_acc, qs.bf16ToF32(scores_row[t]), tok_acc);
        }
        lane_acc[lane] = tok_acc;
    }
    var step: usize = 1;
    while (step < 32) : (step <<= 1) {
        var next_r: [32]f32 = undefined;
        var next_s: [32]f32 = undefined;
        for (0..32) |l| {
            next_r[l] = lane_acc[l] + lane_acc[l ^ step];
            next_s[l] = sh_lane[l] + sh_lane[l ^ step];
        }
        lane_acc = next_r;
        sh_lane = next_s;
    }
    const sg_w: f32 = 1.0 / (1.0 + @exp(-qs.bf16ToF32(gate_bf16)));
    const sh_bf: f32 = qs.bf16ToF32(qs.f32ToBf16(sh_lane[0]));
    return qs.f32ToBf16(@mulAdd(f32, sh_bf, sg_w, lane_acc[0]));
}

/// One M=1 row of a HINTv2 format with its INT8 shared expert: inputs and GPU results.
const HintV2M1Row = struct {
    pack: moe_u.Pack,
    inter: usize,
    ns: usize,
    x: []const u16,
    inds: []const u32,
    scores: []const u16,
    gate: u16,
    w_gu: []const u8,
    ms_gu: []const u8,
    ws_gu: []const f32,
    w_sgu: []const i8,
    ws_sgu: []const f32,
    w_dn: []const u8,
    ms_dn: []const u8,
    ws_dn: []const f32,
    w_sdn: []const i8,
    ws_sdn: []const f32,
    /// SwiGLU, its rotation (both routed `[TOPK, inter]`, then shared `[ns]`) and the output.
    sw: []const f32,
    act: []const u16,
    out: []const u16,
};

/// Checks every step of the row against the CPU in the kernel's own f32 order, each step fed with the GPU's bits of the
/// step before: an f64 reference that runs through all steps turns 1 ULP of one step into several in a sum that nearly
/// cancels. SwiGLU may differ by a few f32 ULP, because `metal::exp` is not the host's; the rotation and stage 2 must
/// match bit for bit.
fn expectHintV2M1Exact(row: HintV2M1Row, label: []const u8) !void {
    const routed = TOPK * row.inter;
    for (row.sw[0 .. routed + row.ns], 0..) |got, i| {
        const want: f32 = if (i >= routed)
            cpuHint4SharedS1SwigluExactOrderF32(row.x, row.w_sgu, row.ws_sgu, i - routed, row.ns, K_DIM)
        else if (row.inds[i / row.inter] >= E_TEST)
            0.0
        else
            cpuHint4v2S1SwigluExactOrderF32(row.pack, row.x, row.w_gu, row.ms_gu, row.ws_gu, row.inds[i / row.inter], i % row.inter, row.inter, K_DIM);
        // 1e-6 is 8 to 16 f32 ULP; one bf16 step of gate or up is at least 3.9e-3. The GPU flushes subnormals to 0.
        if (!(@abs(got - want) <= @max(std.math.floatMin(f32), @abs(want) * 1e-6))) {
            std.debug.print("  [S1 SWIGLU {t} {s}] {s} idx={d}: got {e}, want {e}\n", .{ row.pack, label, if (i < routed) "routed" else "shared", i, got, want });
            return error.HintV2SwigluMismatch;
        }
    }

    const want_act = try std.testing.allocator.alloc(u16, routed + row.ns);
    defer std.testing.allocator.free(want_act);
    for (0..TOPK) |t| cpuFwht256RowExactBf16(row.sw[t * row.inter ..][0..row.inter], want_act[t * row.inter ..][0..row.inter]);
    cpuFwht256RowExactBf16(row.sw[routed..][0..row.ns], want_act[routed..][0..row.ns]);
    var differ: usize = 0;
    for (want_act, row.act[0 .. routed + row.ns]) |want, got| differ += @intFromBool(want != got);
    if (differ > 0) {
        std.debug.print("  [MID EXACT {t} {s}] {d} of {d} values differ\n", .{ row.pack, label, differ, want_act.len });
        return error.HintV2RotationMismatch;
    }

    for (row.out[0..H_DIM], 0..) |got, col| {
        const want = cpuHint4v2S2ExactOrderBf16(row.pack, row.inter, row.ns, row.act[0..routed], row.act[routed..][0..row.ns], row.inds, row.scores, row.gate, row.w_dn, row.ms_dn, row.ws_dn, row.w_sdn, row.ws_sdn, col, .kernel);
        differ += @intFromBool(got != want);
    }
    if (differ > 0) {
        std.debug.print("  [S2 EXACT {t} {s}] {d} of {d} values differ\n", .{ row.pack, label, differ, H_DIM });
        return error.HintV2Stage2Mismatch;
    }
}

fn findServedUnifiedBundle(fn_name: []const u8) !qs.KernelBundle {
    var found: ?qs.KernelBundle = null;
    for (moe_u.allServedBundles()) |b| {
        if (std.mem.endsWith(u8, b.fn_name_z, fn_name)) {
            if (found != null) return error.AmbiguousBundle;
            found = b;
        }
    }
    return found orelse error.BundleNotFound;
}

const UnifiedMutantKind = enum { one_level, selector_swap, g8_pair_swap, ms_hi_drop };

/// Replaces the single cached PSO matching `bundle.fn_name_z` inside a private `PipelineCache`
/// with either a 1-level mutant (`sel={31,255}, code={1,7,15,31}: +127 -> +126`), a selector-swap
/// mutant, or (for HINT2 G8M5) a G8 pair-swap / `ms_hi` drop mutant, preserving exact `FnConstants`.
fn injectHintV2MutantInCache(
    alloc: std.mem.Allocator,
    dev: qs.Device,
    cache: *qs.PipelineCache,
    bundle: qs.KernelBundle,
    pack: moe_u.Pack,
    kind: UnifiedMutantKind,
) !void {
    const src = bundle.msl_source orelse return error.MissingMslSource;
    const mut_src: []u8 = blk_mut: {
        if (kind == .ms_hi_drop) {
            try std.testing.expectEqual(moe_u.Pack.hint2v2_g8m5, pack);
            const needle = "const uint hi32 = *reinterpret_cast<const device uint*>(ms_blk_ptr + 16u);";
            const rep = "const uint hi32 = 0u;";
            try std.testing.expect(std.mem.indexOf(u8, src, needle) != null);
            break :blk_mut try std.mem.replaceOwned(u8, alloc, src, needle, rep);
        }
        const spec: struct { needle: []const u8, replacement: []const u8 } = switch (kind) {
            .one_level => switch (pack) {
                .hint2v2_g8m5 => .{
                    .needle =
                    \\        w0 = metal::float4(pick4(t0, v), pick4(t0, v >> 2u), pick4(t0, v >> 4u), pick4(t0, v >> 6u));
                    ,
                    .replacement =
                    \\        w0 = metal::float4(pick4(t0, v), pick4(t0, v >> 2u), pick4(t0, v >> 4u), pick4(t0, v >> 6u));
                    \\        if (s0 > 280000.0f && d0 > 35.0f && (p.lo & 3u) == 1u) w0.x -= 1.0f;
                    ,
                },
                .hint4v2_s16d16 => .{
                    .needle = "wa = metal::rint(metal::fma(metal::float4(as_type<metal::half4>(metal::ushort4(h))), s, d));",
                    .replacement = "wa = metal::rint(metal::fma(metal::float4(as_type<metal::half4>(metal::ushort4(h))), s, d));\n" ++
                        "        if (s > 477000.0f && d > 18.0f && (w & 0xFu) == 7u) wa.x -= 1.0f;",
                },
                .hint5v2_s16d16 => .{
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
                    .replacement =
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
                .hint6v2_s16d16 => .{
                    .needle =
                    \\        const uint4 sg23 = (hi23 & 0x00020002u) << 14u;
                    \\        const uint4 h01 = (t01 * Params::kStep + Params::kOffPair) | sg01;
                    \\        const uint4 h23 = (t23 * Params::kStep + Params::kOffPair) | sg23;
                    \\        w0 = metal::rint(metal::fma(metal::float4(as_type<metal::half4>(metal::ushort4(h01))), s, d));
                    ,
                    .replacement =
                    \\        const uint4 sg23 = (hi23 & 0x00020002u) << 14u;
                    \\        const uint4 h01 = (t01 * Params::kStep + Params::kOffPair) | sg01;
                    \\        const uint4 h23 = (t23 * Params::kStep + Params::kOffPair) | sg23;
                    \\        w0 = metal::rint(metal::fma(metal::float4(as_type<metal::half4>(metal::ushort4(h01))), s, d));
                    \\        if (s > 398000.0f && d > 8.7f && (p.lo.x & 0xFu) == 15u && (p.hi & 3u) == 1u) w0.x -= 1.0f;
                    ,
                },
                .hint3v2_s16d16 => .{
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
                    .replacement =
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
                .hint4l, .hint8, .oq4e => unreachable,
            },
            .selector_swap => switch (pack) {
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
                .hint4l, .hint8, .oq4e => unreachable,
            },
            .g8_pair_swap => .{
                .needle =
                \\        Params::decode_sd(sel.sel0, s0, d0);
                \\        Params::decode_sd(sel.sel1, s1, d1);
                ,
                .replacement =
                \\        Params::decode_sd(sel.sel1, s0, d0);
                \\        Params::decode_sd(sel.sel0, s1, d1);
                ,
            },
            .ms_hi_drop => unreachable,
        };
        const pos = std.mem.indexOf(u8, src, spec.needle) orelse return error.MutantNeedleNotFound;
        if (std.mem.indexOfPos(u8, src, pos + spec.needle.len, spec.needle) != null) return error.MutantNeedleNotUnique;
        break :blk_mut try std.fmt.allocPrint(alloc, "{s}{s}{s}", .{ src[0..pos], spec.replacement, src[pos + spec.needle.len ..] });
    };
    defer alloc.free(mut_src);

    const target_kid = qs.op_contract.kernelId(bundle.fn_name_z);
    var mutated: usize = 0;
    var it = cache.map.valueIterator();
    while (it.next()) |entry_ptr| {
        const entry = entry_ptr.*;
        if (entry.pipe.kernel_id != target_kid) continue;
        var mut_pso = try dev.compileKernelFc(.msl, mut_src, bundle.fn_name_z, bundle.math_mode, &entry.fn_consts_owned);
        if (entry.fn_consts_owned.len > 0) mut_pso.fn_consts = &entry.fn_consts_owned;
        if (entry.verify_name_owned) |nm| mut_pso.verify_name = nm;
        entry.pipe.deinit();
        entry.pipe = mut_pso;
        mutated += 1;
    }
    try std.testing.expectEqual(@as(usize, 1), mutated);
}

test "moe unified parity: HINT2/4/5/6v2 GPU exact 128/4096/8192/16384-pair #301 level pin + live mutants (s1, s1_router, s2)" {
    const alloc = std.testing.allocator;
    var ctx = try qs.Context.init(alloc);
    defer ctx.deinit();
    if (!isNaxMetal(&ctx)) return error.SkipZigTest;

    const E_PIN: usize = 256; // required by fused-router S1 contract
    const M_PIN: usize = 2;

    const PinCfg = struct {
        pack: moe_u.Pack,
        sel64: u8,
        code64: u8,
        sel_up: u8,
        code_up: u8,
        up_val: f64,
        s1_name: []const u8,
        s1r_name: []const u8,
        s2_name: []const u8,
    };
    const cfgs = [_]PinCfg{
        .{
            .pack = .hint2v2_g8m5,
            .sel64 = 17,
            .code64 = 1,
            .sel_up = 12,
            .code_up = 0,
            .up_val = 8.0,
            .s1_name = "nax_int8_moe_unified_decode_s1_hint2v2_g8m5_bf16",
            .s1r_name = "nax_int8_moe_unified_decode_s1_router_hint2v2_g8m5_bf16",
            .s2_name = "nax_int8_moe_unified_decode_s2_hint2v2_g8m5_bf16",
        },
        .{
            .pack = .hint4v2_s16d16,
            .sel64 = 24,
            .code64 = 7,
            .sel_up = 24,
            .code_up = 2,
            .up_val = 4.0,
            .s1_name = "nax_int8_moe_unified_decode_s1_hint4v2_s16d16_bf16",
            .s1r_name = "nax_int8_moe_unified_decode_s1_router_hint4v2_s16d16_bf16",
            .s2_name = "nax_int8_moe_unified_decode_s2_hint4v2_s16d16_bf16",
        },
        .{
            .pack = .hint5v2_s16d16,
            .sel64 = 5,
            .code64 = 15,
            .sel_up = 1,
            .code_up = 6,
            .up_val = 4.0,
            .s1_name = "nax_int8_moe_unified_decode_s1_hint5v2_s16d16_bf16",
            .s1r_name = "nax_int8_moe_unified_decode_s1_router_hint5v2_s16d16_bf16",
            .s2_name = "nax_int8_moe_unified_decode_s2_hint5v2_s16d16_bf16",
        },
        .{
            .pack = .hint6v2_s16d16,
            .sel64 = 46,
            .code64 = 24,
            .sel_up = 46,
            .code_up = 4,
            .up_val = 4.0,
            .s1_name = "nax_int8_moe_unified_decode_s1_hint6v2_s16d16_bf16",
            .s1r_name = "nax_int8_moe_unified_decode_s1_router_hint6v2_s16d16_bf16",
            .s2_name = "nax_int8_moe_unified_decode_s2_hint6v2_s16d16_bf16",
        },
        .{
            .pack = .hint3v2_s16d16,
            .sel64 = 157,
            .code64 = 2,
            .sel_up = 114,
            .code_up = 0,
            .up_val = 4.0,
            .s1_name = "nax_int8_moe_unified_decode_s1_hint3v2_s16d16_bf16",
            .s1r_name = "nax_int8_moe_unified_decode_s1_router_hint3v2_s16d16_bf16",
            .s2_name = "nax_int8_moe_unified_decode_s2_hint3v2_s16d16_bf16",
        },
    };

    for (cfgs) |cfg| {
        const pack = cfg.pack;
        const nc = packNumCodes(pack);
        const n_sel = packNumSels(pack);
        // One S1 batch reads 4096 rows, so the 2048 HINT3 pairs are planted twice.
        const reps: usize = if (pack == .hint3v2_s16d16) 2 else 1;
        const n_pairs = n_sel * nc * reps; // 128 / 4096 / 4096 / 8192 / 16384
        const n_ex_s1 = @max(n_pairs / INTER, 1); // 1 / 8 / 8 / 16 / 32
        const n_ex_s2 = @max(n_pairs / H_DIM, 1); // 1 / 2 / 2 / 4 / 8
        const s1_batches = @max(n_ex_s1 / TOPK, 1); // 1 / 1 / 1 / 2 / 4
        const ms_gu_d = packMsLastDim(pack, K_DIM);
        const ms_dn_d = packMsLastDim(pack, INTER);
        const swap_min_diffs: usize = if (pack == .hint2v2_g8m5) 20 else 100;

        try std.testing.expectEqual(@as(f64, 64.0), cpuHint4Level(pack, cfg.sel64, cfg.code64));
        try std.testing.expectEqual(cfg.up_val, cpuHint4Level(pack, cfg.sel_up, cfg.code_up));

        const b_s1 = try findServedUnifiedBundle(cfg.s1_name);
        const b_s1r = try findServedUnifiedBundle(cfg.s1r_name);
        const b_s2 = try findServedUnifiedBundle(cfg.s2_name);

        var arena = try ctx.createArena(768 * 1024 * 1024);
        defer arena.deinit();

        const x_all = try arena.allocTensor(&.{ M_PIN, K_DIM }, .bfloat16);
        const r_logits = try arena.allocTensor(&.{ M_PIN, E_PIN }, .bfloat16);
        const inds_in = try arena.allocTensor(&.{M_PIN * TOPK}, .uint32);
        const inds_out = try arena.allocTensor(&.{M_PIN * TOPK}, .uint32);
        const scores_in = try arena.allocTensor(&.{M_PIN * TOPK}, .bfloat16);
        const scores_out = try arena.allocTensor(&.{M_PIN * TOPK}, .bfloat16);
        const gate_all = try arena.allocTensor(&.{M_PIN}, .bfloat16);

        const w_gu_rb = packWeightBytesPerRow(pack, K_DIM);
        const w_gu = try arena.allocTensor(&.{ E_PIN, 2 * INTER, @intCast(w_gu_rb) }, .uint8);
        const ms_gu = try arena.allocTensor(&.{ E_PIN, 2 * INTER, @intCast(ms_gu_d) }, .uint8);
        const ws_gu = try arena.allocTensor(&.{ E_PIN, 2 * INTER, NB_K }, .float32);
        const w_sgu = try arena.allocTensor(&.{ 2 * NS_DIM, K_DIM }, .int8);
        const ws_sgu = try arena.allocTensor(&.{ NB_K, 2 * NS_DIM }, .float32);

        const w_dn_rb = packWeightBytesPerRow(pack, INTER);
        const w_dn = try arena.allocTensor(&.{ E_PIN, H_DIM, @intCast(w_dn_rb) }, .uint8);
        const ms_dn = try arena.allocTensor(&.{ E_PIN, H_DIM, @intCast(ms_dn_d) }, .uint8);
        const ws_dn = try arena.allocTensor(&.{ E_PIN, H_DIM, NB_I }, .float32);
        const w_sdn = try arena.allocTensor(&.{ H_DIM, NS_DIM }, .int8);
        const ws_sdn = try arena.allocTensor(&.{ NB_I, H_DIM }, .float32);

        const sw_buf = try arena.allocTensor(&.{M_PIN * (TOPK * INTER + NS_DIM)}, .float32);
        const act_buf = try arena.allocTensor(&.{M_PIN * (TOPK * INTER + NS_DIM)}, .bfloat16);
        const out_buf = try arena.allocTensor(&.{ M_PIN, H_DIM }, .bfloat16);

        @memset(x_all.hostSlice(u16).?, 0);
        for (0..M_PIN) |t| x_all.hostSlice(u16).?[t * K_DIM + 0] = qs.f32ToBf16(1.0);
        @memset(gate_all.hostSlice(u16).?, 0);
        @memset(w_sgu.hostSlice(i8).?, 0);
        @memset(ws_sgu.hostSlice(f32).?, 0.0);
        @memset(w_sdn.hostSlice(i8).?, 0);
        @memset(ws_sdn.hostSlice(f32).?, 0.0);

        // ── A. S1 & S1_router all-128/4096/8192/16384 (sel, code) pin (M=1 c2 and M=2 c4) ──
        @memset(w_gu.hostSlice(u8).?, 0);
        @memset(ms_gu.hostSlice(u8).?, 0);
        @memset(ws_gu.hostSlice(f32).?, 0.0);
        @memset(w_dn.hostSlice(u8).?, 0);
        @memset(ms_dn.hostSlice(u8).?, 0);
        @memset(ws_dn.hostSlice(f32).?, 0.0);
        for (0..n_pairs) |idx| {
            const ex = idx / INTER;
            const col = idx % INTER;
            const sel: u8 = @truncate(idx / nc);
            const code: u8 = @intCast(idx % nc);
            const row_g = ex * (2 * INTER) + col;
            const row_u = row_g + INTER;
            writePackedCode(pack, w_gu.hostSlice(u8).?[row_g * w_gu_rb ..][0..w_gu_rb], 0, cfg.code64);
            writePackedMScale(pack, ms_gu.hostSlice(u8).?[row_g * ms_gu_d ..][0..ms_gu_d], 0, cfg.sel64);
            ws_gu.hostSlice(f32).?[row_g * NB_K + 0] = 1.0;

            writePackedCode(pack, w_gu.hostSlice(u8).?[row_u * w_gu_rb ..][0..w_gu_rb], 0, code);
            writePackedMScale(pack, ms_gu.hostSlice(u8).?[row_u * ms_gu_d ..][0..ms_gu_d], 0, sel);
            ws_gu.hostSlice(f32).?[row_u * NB_K + 0] = 1.0;
        }

        const s1_muts_v2 = [_]?UnifiedMutantKind{ null, .one_level, .selector_swap, .ms_hi_drop };
        const s1_muts_slice: []const ?UnifiedMutantKind = if (pack == .hint2v2_g8m5) &s1_muts_v2 else s1_muts_v2[0..3];

        for ([_]bool{ false, true }) |use_router| {
            const target_bundle = if (use_router) b_s1r else b_s1;
            for ([_]usize{ 1, 2 }) |m| {
                const x_m = try x_all.sliceDim0(0, m);
                const rl_m = try r_logits.sliceDim0(0, m);
                const inds_m = try inds_in.sliceDim0(0, m * TOPK);
                const inds_out_m = try inds_out.sliceDim0(0, m * TOPK);
                const scores_m = try scores_in.sliceDim0(0, m * TOPK);
                const scores_out_m = try scores_out.sliceDim0(0, m * TOPK);
                const gate_m = try gate_all.sliceDim0(0, m);
                const sw_m = try sw_buf.sliceDim0(0, m * (TOPK * INTER + NS_DIM));
                const act_m = try act_buf.sliceDim0(0, m * (TOPK * INTER + NS_DIM));
                const out_m = try out_buf.sliceDim0(0, m);

                // Clean pass + 1-level mutant + selector-swap (+ ms_hi_drop for HINT2)
                for (s1_muts_slice) |mut_opt| {
                    var priv_cache = qs.PipelineCache.init(alloc);
                    defer priv_cache.deinit();
                    var total_diffs: usize = 0;

                    for (0..s1_batches) |batch| {
                        const ex_base = batch * TOPK;
                        const rl_s = r_logits.hostSlice(u16).?;
                        @memset(rl_s, qs.f32ToBf16(-10.0));
                        for (0..TOPK) |slot| {
                            const ex0: u32 = @intCast(ex_base + slot);
                            const ex1: u32 = @intCast(ex_base + (TOPK - 1 - slot));
                            inds_in.hostSlice(u32).?[slot] = ex0;
                            inds_in.hostSlice(u32).?[TOPK + slot] = ex1;
                            rl_s[ex0] = qs.f32ToBf16(@floatFromInt(10 - slot));
                            rl_s[E_PIN + ex1] = qs.f32ToBf16(@floatFromInt(10 - slot));
                            scores_in.hostSlice(u16).?[slot] = qs.f32ToBf16(if (slot == 0) 1.0 else 0.0);
                            scores_in.hostSlice(u16).?[TOPK + slot] = qs.f32ToBf16(if (slot == 0) 1.0 else 0.0);
                        }

                        if (mut_opt) |mk| {
                            if (batch == 0) {
                                // Prime cache with a dummy compile, then replace the target PSO with the mutant!
                                var cb0 = try ctx.beginCommandBuffer(true);
                                var enc0 = try cb0.beginCompute();
                                if (m == 1) {
                                    if (use_router) {
                                        _ = try moe_u.encodeMoeUnifiedDecodeS1FusedRouter(ctx.dev, &priv_cache, &enc0, .{
                                            .pack = pack,
                                            .k_dim = K_DIM,
                                            .inter = INTER,
                                            .ns = NS_DIM,
                                            .e_dim = E_PIN,
                                            .x_in = x_m,
                                            .r_logits = rl_m,
                                            .inds = inds_out_m,
                                            .scores = scores_out_m,
                                            .w_q = w_gu,
                                            .w_ms = ms_gu,
                                            .w_s = ws_gu,
                                            .w_sgu = w_sgu,
                                            .ws_sgu = ws_sgu,
                                            .sw_scratch_f32 = sw_m,
                                            .act_out = act_m,
                                        });
                                    } else {
                                        _ = try moe_u.encodeMoeUnifiedDecodeS1(ctx.dev, &priv_cache, &enc0, .{
                                            .pack = pack,
                                            .k_dim = K_DIM,
                                            .inter = INTER,
                                            .ns = NS_DIM,
                                            .e_dim = E_PIN,
                                            .x_in = x_m,
                                            .inds = inds_m,
                                            .w_q = w_gu,
                                            .w_ms = ms_gu,
                                            .w_s = ws_gu,
                                            .w_sgu = w_sgu,
                                            .ws_sgu = ws_sgu,
                                            .sw_scratch_f32 = sw_m,
                                            .act_out = act_m,
                                        });
                                    }
                                } else {
                                    _ = try moe_u.encodeMoeUnifiedVerify(ctx.dev, &priv_cache, &enc0, .{
                                        .pack = pack,
                                        .m_rows = @intCast(m),
                                        .k_dim = K_DIM,
                                        .h_dim = H_DIM,
                                        .inter = INTER,
                                        .ns = NS_DIM,
                                        .e_dim = E_PIN,
                                        .x_in = x_m,
                                        .r_logits = if (use_router) rl_m else null,
                                        .inds = if (use_router) inds_out_m else inds_m,
                                        .scores = if (use_router) scores_out_m else scores_m,
                                        .gate = gate_m,
                                        .w_gu_q = w_gu,
                                        .w_gu_ms = ms_gu,
                                        .w_gu_s = ws_gu,
                                        .w_sgu = w_sgu,
                                        .ws_sgu = ws_sgu,
                                        .w_dn_q = w_dn,
                                        .w_dn_ms = ms_dn,
                                        .w_dn_s = ws_dn,
                                        .w_sdn = w_sdn,
                                        .ws_sdn = ws_sdn,
                                        .sw_scratch_f32 = sw_m,
                                        .act_scratch = act_m,
                                        .out = out_m,
                                    });
                                }
                                enc0.end();
                                _ = try cb0.commitAndWait();
                                try injectHintV2MutantInCache(alloc, ctx.dev, &priv_cache, target_bundle, pack, mk);
                            }
                        }

                        @memset(sw_buf.hostSlice(f32).?, -999.0);
                        var cb = try ctx.beginCommandBuffer(true);
                        var enc = try cb.beginCompute();
                        if (m == 1) {
                            if (use_router) {
                                _ = try moe_u.encodeMoeUnifiedDecodeS1FusedRouter(ctx.dev, &priv_cache, &enc, .{
                                    .pack = pack,
                                    .k_dim = K_DIM,
                                    .inter = INTER,
                                    .ns = NS_DIM,
                                    .e_dim = E_PIN,
                                    .x_in = x_m,
                                    .r_logits = rl_m,
                                    .inds = inds_out_m,
                                    .scores = scores_out_m,
                                    .w_q = w_gu,
                                    .w_ms = ms_gu,
                                    .w_s = ws_gu,
                                    .w_sgu = w_sgu,
                                    .ws_sgu = ws_sgu,
                                    .sw_scratch_f32 = sw_m,
                                    .act_out = act_m,
                                });
                            } else {
                                _ = try moe_u.encodeMoeUnifiedDecodeS1(ctx.dev, &priv_cache, &enc, .{
                                    .pack = pack,
                                    .k_dim = K_DIM,
                                    .inter = INTER,
                                    .ns = NS_DIM,
                                    .e_dim = E_PIN,
                                    .x_in = x_m,
                                    .inds = inds_m,
                                    .w_q = w_gu,
                                    .w_ms = ms_gu,
                                    .w_s = ws_gu,
                                    .w_sgu = w_sgu,
                                    .ws_sgu = ws_sgu,
                                    .sw_scratch_f32 = sw_m,
                                    .act_out = act_m,
                                });
                            }
                        } else {
                            _ = try moe_u.encodeMoeUnifiedVerify(ctx.dev, &priv_cache, &enc, .{
                                .pack = pack,
                                .m_rows = @intCast(m),
                                .k_dim = K_DIM,
                                .h_dim = H_DIM,
                                .inter = INTER,
                                .ns = NS_DIM,
                                .e_dim = E_PIN,
                                .x_in = x_m,
                                .r_logits = if (use_router) rl_m else null,
                                .inds = if (use_router) inds_out_m else inds_m,
                                .scores = if (use_router) scores_out_m else scores_m,
                                .gate = gate_m,
                                .w_gu_q = w_gu,
                                .w_gu_ms = ms_gu,
                                .w_gu_s = ws_gu,
                                .w_sgu = w_sgu,
                                .ws_sgu = ws_sgu,
                                .w_dn_q = w_dn,
                                .w_dn_ms = ms_dn,
                                .w_dn_s = ws_dn,
                                .w_sdn = w_sdn,
                                .ws_sdn = ws_sdn,
                                .sw_scratch_f32 = sw_m,
                                .act_scratch = act_m,
                                .out = out_m,
                            });
                        }
                        enc.end();
                        _ = try cb.commitAndWait();

                        if (use_router) {
                            const got_inds = inds_out.hostSlice(u32).?;
                            for (0..m * TOPK) |i| try std.testing.expectEqual(inds_in.hostSlice(u32).?[i], got_inds[i]);
                        }

                        const sw_s = sw_buf.hostSlice(f32).?;
                        for (0..m) |tok| {
                            for (0..TOPK) |slot| {
                                const ex: usize = if (tok == 0) (ex_base + slot) else (ex_base + TOPK - 1 - slot);
                                if (ex >= n_ex_s1) continue;
                                const col_lim = @min(INTER, n_pairs - ex * INTER);
                                for (0..col_lim) |col| {
                                    const idx = ex * INTER + col;
                                    const want_f: f32 = 64.0 * @as(f32, @floatCast(cpuHint4Level(pack, idx / nc, idx % nc)));
                                    const got_f = sw_s[(tok * TOPK + slot) * INTER + col];
                                    if (@as(u32, @bitCast(got_f)) != @as(u32, @bitCast(want_f))) total_diffs += 1;
                                }
                            }
                        }
                    }

                    if (mut_opt == null) {
                        try std.testing.expectEqual(@as(usize, 0), total_diffs);
                    } else if (mut_opt.? == .one_level) {
                        try std.testing.expectEqual(m * reps, total_diffs);
                    } else {
                        try std.testing.expect(total_diffs > swap_min_diffs);
                    }
                }
            }
        }

        // ── B. S2 all-128/4096/8192/16384 (sel, code) pin across n_ex_s2 experts x 2048 cols (M=1 and M=2) ──
        @memset(w_dn.hostSlice(u8).?, 0);
        @memset(ms_dn.hostSlice(u8).?, 0);
        @memset(ws_dn.hostSlice(f32).?, 0.0);
        for (0..n_pairs) |idx| {
            const ex = idx / H_DIM;
            const col = idx % H_DIM;
            const sel: u8 = @truncate(idx / nc);
            const code: u8 = @intCast(idx % nc);
            const row = ex * H_DIM + col;
            writePackedCode(pack, w_dn.hostSlice(u8).?[row * w_dn_rb ..][0..w_dn_rb], 0, code);
            writePackedMScale(pack, ms_dn.hostSlice(u8).?[row * ms_dn_d ..][0..ms_dn_d], 0, sel);
            ws_dn.hostSlice(f32).?[row * NB_I + 0] = 1.0;
        }

        // B1. S2 M=1 decode + 1-level & selector-swap (+ ms_hi_drop for HINT2) mutants
        {
            @memset(act_buf.hostSlice(u16).?, 0);
            act_buf.hostSlice(u16).?[0] = qs.f32ToBf16(1.0);
            const act_1 = try act_buf.sliceDim0(0, TOPK * INTER + NS_DIM);
            const inds_1 = try inds_in.sliceDim0(0, TOPK);
            const scores_1 = try scores_in.sliceDim0(0, TOPK);
            const gate_1 = try gate_all.sliceDim0(0, 1);
            const out_1 = try out_buf.sliceDim0(0, 1);
            for (0..TOPK) |slot| scores_in.hostSlice(u16).?[slot] = qs.f32ToBf16(if (slot == 0) 1.0 else 0.0);

            for (s1_muts_slice) |mut_opt| {
                var priv_cache = qs.PipelineCache.init(alloc);
                defer priv_cache.deinit();
                var diffs: usize = 0;

                for (0..n_ex_s2) |ex| {
                    inds_in.hostSlice(u32).?[0] = @intCast(ex);
                    if (mut_opt) |mk| {
                        if (ex == 0) {
                            var cb0 = try ctx.beginCommandBuffer(true);
                            var enc0 = try cb0.beginCompute();
                            _ = try moe_u.encodeMoeUnifiedDecodeS2(ctx.dev, &priv_cache, &enc0, .{
                                .pack = pack,
                                .h_dim = H_DIM,
                                .inter = INTER,
                                .ns = NS_DIM,
                                .e_dim = E_PIN,
                                .act_in = act_1,
                                .inds = inds_1,
                                .scores = scores_1,
                                .gate = gate_1,
                                .w_q = w_dn,
                                .w_ms = ms_dn,
                                .w_s = ws_dn,
                                .w_sdn = w_sdn,
                                .ws_sdn = ws_sdn,
                                .out = out_1,
                            });
                            enc0.end();
                            _ = try cb0.commitAndWait();
                            try injectHintV2MutantInCache(alloc, ctx.dev, &priv_cache, b_s2, pack, mk);
                        }
                    }
                    @memset(out_buf.hostSlice(u16).?[0..H_DIM], CANARY_U16);
                    var cb = try ctx.beginCommandBuffer(true);
                    var enc = try cb.beginCompute();
                    _ = try moe_u.encodeMoeUnifiedDecodeS2(ctx.dev, &priv_cache, &enc, .{
                        .pack = pack,
                        .h_dim = H_DIM,
                        .inter = INTER,
                        .ns = NS_DIM,
                        .e_dim = E_PIN,
                        .act_in = act_1,
                        .inds = inds_1,
                        .scores = scores_1,
                        .gate = gate_1,
                        .w_q = w_dn,
                        .w_ms = ms_dn,
                        .w_s = ws_dn,
                        .w_sdn = w_sdn,
                        .ws_sdn = ws_sdn,
                        .out = out_1,
                    });
                    enc.end();
                    _ = try cb.commitAndWait();

                    const got = out_buf.hostSlice(u16).?[0..H_DIM];
                    const col_lim = @min(H_DIM, n_pairs - ex * H_DIM);
                    for (0..col_lim) |col| {
                        const idx = ex * H_DIM + col;
                        const want = qs.f32ToBf16(@floatCast(cpuHint4Level(pack, idx / nc, idx % nc)));
                        if (got[col] != want) diffs += 1;
                    }
                }
                if (mut_opt == null) {
                    try std.testing.expectEqual(@as(usize, 0), diffs);
                } else if (mut_opt.? == .one_level) {
                    try std.testing.expectEqual(reps, diffs);
                } else {
                    try std.testing.expect(diffs > swap_min_diffs);
                }
            }
        }

        // B2. S2 M=2 verify (pairs of experts) + 1-level mutant in S2 ONLY!
        {
            @memset(w_gu.hostSlice(u8).?, 0);
            @memset(ms_gu.hostSlice(u8).?, 0);
            @memset(ws_gu.hostSlice(f32).?, 0.0);
            const fwht_denom: f64 = 64.0 * cfg.up_val * 16.0; // 64*4*16 = 4096 (HINT4/5/6), 64*8*16 = 8192 (HINT2)
            for (0..n_ex_s2) |ex| {
                for (0..256) |col| {
                    const row_g = ex * (2 * INTER) + col;
                    const row_u = row_g + INTER;
                    writePackedCode(pack, w_gu.hostSlice(u8).?[row_g * w_gu_rb ..][0..w_gu_rb], 0, cfg.code64);
                    writePackedMScale(pack, ms_gu.hostSlice(u8).?[row_g * ms_gu_d ..][0..ms_gu_d], 0, cfg.sel64);
                    ws_gu.hostSlice(f32).?[row_g * NB_K + 0] = 1.0;

                    writePackedCode(pack, w_gu.hostSlice(u8).?[row_u * w_gu_rb ..][0..w_gu_rb], 0, cfg.code_up);
                    writePackedMScale(pack, ms_gu.hostSlice(u8).?[row_u * ms_gu_d ..][0..ms_gu_d], 0, cfg.sel_up);
                    ws_gu.hostSlice(f32).?[row_u * NB_K + 0] = @as(f32, @floatCast(splitmixSignF64(col) / fwht_denom));
                }
            }

            const n_b2_iters = @max(n_ex_s2 / 2, 1);
            for (s1_muts_slice) |mut_opt| {
                var priv_cache = qs.PipelineCache.init(alloc);
                defer priv_cache.deinit();
                var diffs: usize = 0;

                for (0..n_b2_iters) |pair_b| {
                    const ex0: u32 = @intCast(if (n_ex_s2 >= 2) pair_b * 2 else 0);
                    const ex1: u32 = @intCast(if (n_ex_s2 >= 2) pair_b * 2 + 1 else 0);
                    const ex_zero: u32 = @intCast(n_ex_s2);
                    for (0..TOPK) |slot| {
                        inds_in.hostSlice(u32).?[slot] = if (slot == 0) ex0 else ex_zero;
                        inds_in.hostSlice(u32).?[TOPK + slot] = if (slot == 0) ex1 else ex_zero;
                        scores_in.hostSlice(u16).?[slot] = qs.f32ToBf16(if (slot == 0) 1.0 else 0.0);
                        scores_in.hostSlice(u16).?[TOPK + slot] = qs.f32ToBf16(if (slot == 0) 1.0 else 0.0);
                    }
                    if (mut_opt) |mk| {
                        if (pair_b == 0) {
                            var cb0 = try ctx.beginCommandBuffer(true);
                            var enc0 = try cb0.beginCompute();
                            _ = try moe_u.encodeMoeUnifiedVerify(ctx.dev, &priv_cache, &enc0, .{
                                .pack = pack,
                                .m_rows = 2,
                                .k_dim = K_DIM,
                                .h_dim = H_DIM,
                                .inter = INTER,
                                .ns = NS_DIM,
                                .e_dim = E_PIN,
                                .x_in = x_all,
                                .inds = inds_in,
                                .scores = scores_in,
                                .gate = gate_all,
                                .w_gu_q = w_gu,
                                .w_gu_ms = ms_gu,
                                .w_gu_s = ws_gu,
                                .w_sgu = w_sgu,
                                .ws_sgu = ws_sgu,
                                .w_dn_q = w_dn,
                                .w_dn_ms = ms_dn,
                                .w_dn_s = ws_dn,
                                .w_sdn = w_sdn,
                                .ws_sdn = ws_sdn,
                                .sw_scratch_f32 = sw_buf,
                                .act_scratch = act_buf,
                                .out = out_buf,
                            });
                            enc0.end();
                            _ = try cb0.commitAndWait();
                            const b_s2_ver = if (moe_u.useFusedMidS2(pack, null, 2, INTER, NS_DIM))
                                try findServedUnifiedBundle("nax_int8_moe_unified_decode_s2_mid_hint4v2_s16d16_bf16")
                            else
                                b_s2;
                            try injectHintV2MutantInCache(alloc, ctx.dev, &priv_cache, b_s2_ver, pack, mk);
                        }
                    }

                    @memset(out_buf.hostSlice(u16).?, CANARY_U16);
                    var cb = try ctx.beginCommandBuffer(true);
                    var enc = try cb.beginCompute();
                    _ = try moe_u.encodeMoeUnifiedVerify(ctx.dev, &priv_cache, &enc, .{
                        .pack = pack,
                        .m_rows = 2,
                        .k_dim = K_DIM,
                        .h_dim = H_DIM,
                        .inter = INTER,
                        .ns = NS_DIM,
                        .e_dim = E_PIN,
                        .x_in = x_all,
                        .inds = inds_in,
                        .scores = scores_in,
                        .gate = gate_all,
                        .w_gu_q = w_gu,
                        .w_gu_ms = ms_gu,
                        .w_gu_s = ws_gu,
                        .w_sgu = w_sgu,
                        .ws_sgu = ws_sgu,
                        .w_dn_q = w_dn,
                        .w_dn_ms = ms_dn,
                        .w_dn_s = ws_dn,
                        .w_sdn = w_sdn,
                        .ws_sdn = ws_sdn,
                        .sw_scratch_f32 = sw_buf,
                        .act_scratch = act_buf,
                        .out = out_buf,
                    });
                    enc.end();
                    _ = try cb.commitAndWait();

                    const got = out_buf.hostSlice(u16).?;
                    if (n_ex_s2 >= 2) {
                        for (0..2 * H_DIM) |off| {
                            const idx = pair_b * 2 * H_DIM + off;
                            const want = qs.f32ToBf16(@floatCast(cpuHint4Level(pack, idx / nc, idx % nc)));
                            if (got[off] != want) diffs += 1;
                        }
                    } else {
                        for (0..2) |tok| {
                            for (0..n_pairs) |idx| {
                                const want = qs.f32ToBf16(@floatCast(cpuHint4Level(pack, idx / nc, idx % nc)));
                                if (got[tok * H_DIM + idx] != want) diffs += 1;
                            }
                        }
                    }
                }
                if (mut_opt == null) {
                    try std.testing.expectEqual(@as(usize, 0), diffs);
                } else if (mut_opt.? == .one_level) {
                    const want_1l: usize = if (n_ex_s2 >= 2) reps else 2;
                    try std.testing.expectEqual(want_1l, diffs);
                } else {
                    try std.testing.expect(diffs > swap_min_diffs);
                }
            }
        }

        // C. Lanes k = 1..15 hi-plane & lo-nibble extraction pin on S1 & S2 (every sub-group lane 1..15 across all nc codes),
        //    plus for HINT2 G8M5: odd 20B block (`blk = 1`, `k = 256..271`) with distinct `sel0 != sel1` across G8 halves
        //    AND live `g8_pair_swap` mutant proof!
        {
            @memset(w_gu.hostSlice(u8).?, 0);
            @memset(ms_gu.hostSlice(u8).?, 0);
            @memset(ws_gu.hostSlice(f32).?, 0.0);
            @memset(w_dn.hostSlice(u8).?, 0);
            @memset(ms_dn.hostSlice(u8).?, 0);
            @memset(ws_dn.hostSlice(f32).?, 0.0);
            const k_bases_all = [_]usize{ 0, 256 };
            const k_bases: []const usize = if (pack == .hint2v2_g8m5) &k_bases_all else k_bases_all[0..1];
            const n_cols_lane: usize = if (pack == .hint2v2_g8m5) 32 else nc;
            for (k_bases) |k_blk_base| {
                const blk_idx = k_blk_base / 256;
                for (0..n_cols_lane) |col| {
                    const sel0: u8 = @intCast((col * 17 + 5 + blk_idx * 3) % n_sel);
                    const sel1: u8 = if (pack == .hint2v2_g8m5) @intCast((sel0 + 13) % n_sel) else sel0;
                    const row_g = col;
                    const row_u = INTER + col;
                    writePackedMScale(pack, ms_gu.hostSlice(u8).?[row_g * ms_gu_d ..][0..ms_gu_d], k_blk_base + 0, cfg.sel64);
                    writePackedMScale(pack, ms_gu.hostSlice(u8).?[row_g * ms_gu_d ..][0..ms_gu_d], k_blk_base + 8, cfg.sel64);
                    ws_gu.hostSlice(f32).?[row_g * NB_K + blk_idx] = 1.0;
                    writePackedMScale(pack, ms_gu.hostSlice(u8).?[row_u * ms_gu_d ..][0..ms_gu_d], k_blk_base + 0, sel0);
                    writePackedMScale(pack, ms_gu.hostSlice(u8).?[row_u * ms_gu_d ..][0..ms_gu_d], k_blk_base + 8, sel1);
                    ws_gu.hostSlice(f32).?[row_u * NB_K + blk_idx] = 1.0;
                    writePackedMScale(pack, ms_dn.hostSlice(u8).?[col * ms_dn_d ..][0..ms_dn_d], k_blk_base + 0, sel0);
                    writePackedMScale(pack, ms_dn.hostSlice(u8).?[col * ms_dn_d ..][0..ms_dn_d], k_blk_base + 8, sel1);
                    ws_dn.hostSlice(f32).?[col * NB_I + blk_idx] = 1.0;
                    for (1..16) |lane| {
                        const code: u8 = @intCast((col + lane * 3 + blk_idx) % nc);
                        writePackedCode(pack, w_gu.hostSlice(u8).?[row_g * w_gu_rb ..][0..w_gu_rb], k_blk_base + lane, cfg.code64);
                        writePackedCode(pack, w_gu.hostSlice(u8).?[row_u * w_gu_rb ..][0..w_gu_rb], k_blk_base + lane, code);
                        writePackedCode(pack, w_dn.hostSlice(u8).?[col * w_dn_rb ..][0..w_dn_rb], k_blk_base + lane, code);
                    }
                }
            }
            const x1 = try x_all.sliceDim0(0, 1);
            const inds1 = try inds_in.sliceDim0(0, TOPK);
            const scores1 = try scores_in.sliceDim0(0, TOPK);
            const gate1 = try gate_all.sliceDim0(0, 1);
            const sw1 = try sw_buf.sliceDim0(0, TOPK * INTER + NS_DIM);
            const act1 = try act_buf.sliceDim0(0, TOPK * INTER + NS_DIM);
            const out1 = try out_buf.sliceDim0(0, 1);
            for (0..TOPK) |slot| {
                inds_in.hostSlice(u32).?[slot] = 0;
                scores_in.hostSlice(u16).?[slot] = qs.f32ToBf16(if (slot == 0) 1.0 else 0.0);
            }
            for (k_bases) |k_blk_base| {
                const blk_idx = k_blk_base / 256;
                for (1..16) |lane| {
                    @memset(x_all.hostSlice(u16).?[0..K_DIM], 0);
                    x_all.hostSlice(u16).?[k_blk_base + lane] = qs.f32ToBf16(1.0);
                    {
                        var cb = try ctx.beginCommandBuffer(true);
                        var enc = try cb.beginCompute();
                        _ = try moe_u.encodeMoeUnifiedDecodeS1(ctx.dev, &ctx.pipelines, &enc, .{
                            .pack = pack,
                            .k_dim = K_DIM,
                            .inter = INTER,
                            .ns = NS_DIM,
                            .e_dim = E_PIN,
                            .x_in = x1,
                            .inds = inds1,
                            .w_q = w_gu,
                            .w_ms = ms_gu,
                            .w_s = ws_gu,
                            .w_sgu = w_sgu,
                            .ws_sgu = ws_sgu,
                            .sw_scratch_f32 = sw1,
                            .act_out = act1,
                        });
                        enc.end();
                        _ = try cb.commitAndWait();
                    }
                    for (0..n_cols_lane) |col| {
                        const sel0: usize = (col * 17 + 5 + blk_idx * 3) % n_sel;
                        const sel1: usize = if (pack == .hint2v2_g8m5) (sel0 + 13) % n_sel else sel0;
                        const sel = if (lane < 8) sel0 else sel1;
                        const code: usize = (col + lane * 3 + blk_idx) % nc;
                        const want_f: f32 = 64.0 * @as(f32, @floatCast(cpuHint4Level(pack, sel, code)));
                        try std.testing.expectEqual(@as(u32, @bitCast(want_f)), @as(u32, @bitCast(sw_buf.hostSlice(f32).?[col])));
                    }

                    @memset(act_buf.hostSlice(u16).?, 0);
                    act_buf.hostSlice(u16).?[k_blk_base + lane] = qs.f32ToBf16(1.0);
                    {
                        var cb = try ctx.beginCommandBuffer(true);
                        var enc = try cb.beginCompute();
                        _ = try moe_u.encodeMoeUnifiedDecodeS2(ctx.dev, &ctx.pipelines, &enc, .{
                            .pack = pack,
                            .h_dim = H_DIM,
                            .inter = INTER,
                            .ns = NS_DIM,
                            .e_dim = E_PIN,
                            .act_in = act1,
                            .inds = inds1,
                            .scores = scores1,
                            .gate = gate1,
                            .w_q = w_dn,
                            .w_ms = ms_dn,
                            .w_s = ws_dn,
                            .w_sdn = w_sdn,
                            .ws_sdn = ws_sdn,
                            .out = out1,
                        });
                        enc.end();
                        _ = try cb.commitAndWait();
                    }
                    for (0..n_cols_lane) |col| {
                        const sel0: usize = (col * 17 + 5 + blk_idx * 3) % n_sel;
                        const sel1: usize = if (pack == .hint2v2_g8m5) (sel0 + 13) % n_sel else sel0;
                        const sel = if (lane < 8) sel0 else sel1;
                        const code: usize = (col + lane * 3 + blk_idx) % nc;
                        const want = qs.f32ToBf16(@floatCast(cpuHint4Level(pack, sel, code)));
                        try std.testing.expectEqual(want, out_buf.hostSlice(u16).?[col]);
                    }
                }
            }

            // Live G8-pair-swap mutant check on odd block (`k = 264`, lane 8 of blk 1) for HINT2 S1 & S2.
            if (pack == .hint2v2_g8m5) {
                var priv_cache = qs.PipelineCache.init(alloc);
                defer priv_cache.deinit();
                @memset(x_all.hostSlice(u16).?[0..K_DIM], 0);
                x_all.hostSlice(u16).?[264] = qs.f32ToBf16(1.0);
                @memset(act_buf.hostSlice(u16).?, 0);
                act_buf.hostSlice(u16).?[264] = qs.f32ToBf16(1.0);
                // Prime + inject `g8_pair_swap` on S1 and S2.
                {
                    var cb0 = try ctx.beginCommandBuffer(true);
                    var enc0 = try cb0.beginCompute();
                    _ = try moe_u.encodeMoeUnifiedDecodeS1(ctx.dev, &priv_cache, &enc0, .{
                        .pack = pack,
                        .k_dim = K_DIM,
                        .inter = INTER,
                        .ns = NS_DIM,
                        .e_dim = E_PIN,
                        .x_in = x1,
                        .inds = inds1,
                        .w_q = w_gu,
                        .w_ms = ms_gu,
                        .w_s = ws_gu,
                        .w_sgu = w_sgu,
                        .ws_sgu = ws_sgu,
                        .sw_scratch_f32 = sw1,
                        .act_out = act1,
                    });
                    _ = try moe_u.encodeMoeUnifiedDecodeS2(ctx.dev, &priv_cache, &enc0, .{
                        .pack = pack,
                        .h_dim = H_DIM,
                        .inter = INTER,
                        .ns = NS_DIM,
                        .e_dim = E_PIN,
                        .act_in = act1,
                        .inds = inds1,
                        .scores = scores1,
                        .gate = gate1,
                        .w_q = w_dn,
                        .w_ms = ms_dn,
                        .w_s = ws_dn,
                        .w_sdn = w_sdn,
                        .ws_sdn = ws_sdn,
                        .out = out1,
                    });
                    enc0.end();
                    _ = try cb0.commitAndWait();
                    try injectHintV2MutantInCache(alloc, ctx.dev, &priv_cache, b_s1, pack, .g8_pair_swap);
                    try injectHintV2MutantInCache(alloc, ctx.dev, &priv_cache, b_s2, pack, .g8_pair_swap);
                }
                {
                    var cb = try ctx.beginCommandBuffer(true);
                    var enc = try cb.beginCompute();
                    _ = try moe_u.encodeMoeUnifiedDecodeS1(ctx.dev, &priv_cache, &enc, .{
                        .pack = pack,
                        .k_dim = K_DIM,
                        .inter = INTER,
                        .ns = NS_DIM,
                        .e_dim = E_PIN,
                        .x_in = x1,
                        .inds = inds1,
                        .w_q = w_gu,
                        .w_ms = ms_gu,
                        .w_s = ws_gu,
                        .w_sgu = w_sgu,
                        .ws_sgu = ws_sgu,
                        .sw_scratch_f32 = sw1,
                        .act_out = act1,
                    });
                    enc.end();
                    _ = try cb.commitAndWait();
                }
                var s1_swap_diffs: usize = 0;
                for (0..n_cols_lane) |col| {
                    const sel0: usize = (col * 17 + 8) % n_sel;
                    const sel1: usize = (sel0 + 13) % n_sel;
                    const code: usize = (col + 8 * 3 + 1) % nc;
                    const want_f: f32 = 64.0 * @as(f32, @floatCast(cpuHint4Level(pack, sel1, code)));
                    if (@as(u32, @bitCast(sw_buf.hostSlice(f32).?[col])) != @as(u32, @bitCast(want_f))) s1_swap_diffs += 1;
                }
                try std.testing.expect(s1_swap_diffs > 16);

                @memset(act_buf.hostSlice(u16).?, 0);
                act_buf.hostSlice(u16).?[264] = qs.f32ToBf16(1.0);
                {
                    var cb = try ctx.beginCommandBuffer(true);
                    var enc = try cb.beginCompute();
                    _ = try moe_u.encodeMoeUnifiedDecodeS2(ctx.dev, &priv_cache, &enc, .{
                        .pack = pack,
                        .h_dim = H_DIM,
                        .inter = INTER,
                        .ns = NS_DIM,
                        .e_dim = E_PIN,
                        .act_in = act1,
                        .inds = inds1,
                        .scores = scores1,
                        .gate = gate1,
                        .w_q = w_dn,
                        .w_ms = ms_dn,
                        .w_s = ws_dn,
                        .w_sdn = w_sdn,
                        .ws_sdn = ws_sdn,
                        .out = out1,
                    });
                    enc.end();
                    _ = try cb.commitAndWait();
                }
                var s2_swap_diffs: usize = 0;
                for (0..n_cols_lane) |col| {
                    const sel0: usize = (col * 17 + 8) % n_sel;
                    const sel1: usize = (sel0 + 13) % n_sel;
                    const code: usize = (col + 8 * 3 + 1) % nc;
                    const want = qs.f32ToBf16(@floatCast(cpuHint4Level(pack, sel1, code)));
                    if (out_buf.hostSlice(u16).?[col] != want) s2_swap_diffs += 1;
                }
                try std.testing.expect(s2_swap_diffs > 16);
            }
        }
    }
}

test "moe unified parity: HINT2/4/5/6v2 stage-1 exact paired dot16 + all -0.0 row + half-cancel (M=1 c2 and M=2 c4, s1, s1_router, s2)" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    if (!isNaxMetal(&ctx)) return error.SkipZigTest;

    const E_ORD: usize = 256;
    const M_ORD: usize = 2;
    const OrdCfg = struct {
        pack: moe_u.Pack,
        sel: u8,
        pos_w: u8,
        neg_w: u8,
        w_mag: f32,
        neg_via_x: bool,
        sel64: u8,
        pos64: u8,
        has_neg0: bool,
        neg0_sel: u8,
        neg0_code: u8,
    };
    const ord_cfgs = [_]OrdCfg{
        .{ .pack = .hint2v2_g8m5, .sel = 14, .pos_w = 0, .neg_w = 0, .w_mag = 16.0, .neg_via_x = true, .sel64 = 17, .pos64 = 1, .has_neg0 = false, .neg0_sel = 0, .neg0_code = 0 },
        .{ .pack = .hint4v2_s16d16, .sel = 24, .pos_w = 2, .neg_w = 1, .w_mag = 4.0, .neg_via_x = false, .sel64 = 24, .pos64 = 7, .has_neg0 = true, .neg0_sel = 6, .neg0_code = 2 },
        .{ .pack = .hint5v2_s16d16, .sel = 1, .pos_w = 6, .neg_w = 3, .w_mag = 4.0, .neg_via_x = false, .sel64 = 5, .pos64 = 15, .has_neg0 = true, .neg0_sel = 3, .neg0_code = 4 },
        .{ .pack = .hint6v2_s16d16, .sel = 46, .pos_w = 4, .neg_w = 1, .w_mag = 4.0, .neg_via_x = false, .sel64 = 46, .pos64 = 24, .has_neg0 = true, .neg0_sel = 1, .neg0_code = 6 },
        // No HINT3 selector holds both +4 and -4, so its positive level is +8 with half the input.
        .{ .pack = .hint3v2_s16d16, .sel = 130, .pos_w = 0, .neg_w = 4, .w_mag = 8.0, .neg_via_x = false, .sel64 = 157, .pos64 = 2, .has_neg0 = true, .neg0_sel = 96, .neg0_code = 0 },
    };

    for (ord_cfgs) |ocfg| {
        const pack = ocfg.pack;
        const ms_gu_d = packMsLastDim(pack, K_DIM);
        const ms_dn_d = packMsLastDim(pack, INTER);
        try std.testing.expectEqual(@as(f64, ocfg.w_mag), cpuHint4Level(pack, ocfg.sel, ocfg.pos_w));
        if (!ocfg.neg_via_x) {
            try std.testing.expectEqual(@as(f64, -4.0), cpuHint4Level(pack, ocfg.sel, ocfg.neg_w));
        }
        try std.testing.expectEqual(@as(f64, 64.0), cpuHint4Level(pack, ocfg.sel64, ocfg.pos64));
        if (ocfg.has_neg0) {
            try std.testing.expectEqual(@as(f64, 0.0), cpuHint4Level(pack, ocfg.neg0_sel, ocfg.neg0_code));
        }

        var arena = try ctx.createArena(768 * 1024 * 1024);
        defer arena.deinit();

        const x_all = try arena.allocTensor(&.{ M_ORD, K_DIM }, .bfloat16);
        const r_logits = try arena.allocTensor(&.{ M_ORD, E_ORD }, .bfloat16);
        const inds_in = try arena.allocTensor(&.{M_ORD * TOPK}, .uint32);
        const inds_out = try arena.allocTensor(&.{M_ORD * TOPK}, .uint32);
        const scores_in = try arena.allocTensor(&.{M_ORD * TOPK}, .bfloat16);
        const scores_out = try arena.allocTensor(&.{M_ORD * TOPK}, .bfloat16);
        const gate_all = try arena.allocTensor(&.{M_ORD}, .bfloat16);

        const w_gu_rb = packWeightBytesPerRow(pack, K_DIM);
        const w_gu = try arena.allocTensor(&.{ E_ORD, 2 * INTER, @intCast(w_gu_rb) }, .uint8);
        const ms_gu = try arena.allocTensor(&.{ E_ORD, 2 * INTER, @intCast(ms_gu_d) }, .uint8);
        const ws_gu = try arena.allocTensor(&.{ E_ORD, 2 * INTER, NB_K }, .float32);
        const w_sgu = try arena.allocTensor(&.{ 2 * NS_DIM, K_DIM }, .int8);
        const ws_sgu = try arena.allocTensor(&.{ NB_K, 2 * NS_DIM }, .float32);
        const w_dn_rb = packWeightBytesPerRow(pack, INTER);
        const w_dn = try arena.allocTensor(&.{ E_ORD, H_DIM, @intCast(w_dn_rb) }, .uint8);
        const ms_dn = try arena.allocTensor(&.{ E_ORD, H_DIM, @intCast(ms_dn_d) }, .uint8);
        const ws_dn = try arena.allocTensor(&.{ E_ORD, H_DIM, NB_I }, .float32);
        const w_sdn = try arena.allocTensor(&.{ H_DIM, NS_DIM }, .int8);
        const ws_sdn = try arena.allocTensor(&.{ NB_I, H_DIM }, .float32);
        const sw_buf = try arena.allocTensor(&.{M_ORD * (TOPK * INTER + NS_DIM)}, .float32);
        const act_buf = try arena.allocTensor(&.{M_ORD * (TOPK * INTER + NS_DIM)}, .bfloat16);
        const out_buf = try arena.allocTensor(&.{ M_ORD, H_DIM }, .bfloat16);

        @memset(x_all.hostSlice(u16).?, 0);
        @memset(w_gu.hostSlice(u8).?, 0);
        @memset(ms_gu.hostSlice(u8).?, 0);
        @memset(ws_gu.hostSlice(f32).?, 0.0);
        @memset(w_sgu.hostSlice(i8).?, 0);
        @memset(ws_sgu.hostSlice(f32).?, 0.0);
        @memset(w_dn.hostSlice(u8).?, 0);
        @memset(ms_dn.hostSlice(u8).?, 0);
        @memset(ws_dn.hostSlice(f32).?, 0.0);
        @memset(w_sdn.hostSlice(i8).?, 0);
        @memset(ws_sdn.hostSlice(f32).?, 0.0);
        @memset(gate_all.hostSlice(u16).?, 0);

        const rl_s = r_logits.hostSlice(u16).?;
        @memset(rl_s, qs.f32ToBf16(-10.0));
        for (0..M_ORD) |t| {
            for (0..TOPK) |slot| {
                inds_in.hostSlice(u32).?[t * TOPK + slot] = @intCast(slot);
                scores_in.hostSlice(u16).?[t * TOPK + slot] = qs.f32ToBf16(if (slot == 0) 1.0 else 0.0);
                rl_s[t * E_ORD + slot] = qs.f32ToBf16(@floatFromInt(10 - slot));
            }
        }

        const x_big: f32 = 16777216.0 / ocfg.w_mag; // w_mag * x_big == 2^24
        const x_unit: f32 = 1.0 / ocfg.w_mag; // w_mag * x_unit == 1.0
        const x_neg_big: f32 = if (ocfg.neg_via_x) -x_big else 4194304.0; // -4 * 2^22 == -2^24 (or +16 * -2^20)
        {
            const xr0 = x_all.hostSlice(u16).?[0..K_DIM];
            xr0[0] = qs.f32ToBf16(x_big);
            xr0[4] = qs.f32ToBf16(x_unit);
            xr0[8] = qs.f32ToBf16(x_unit);
            xr0[12] = qs.f32ToBf16(x_neg_big);
            xr0[1024] = qs.f32ToBf16(x_unit);
            xr0[256] = qs.f32ToBf16(1.0);

            const xr1 = x_all.hostSlice(u16).?[K_DIM .. 2 * K_DIM];
            xr1[0] = qs.f32ToBf16(x_big);
            xr1[16] = qs.f32ToBf16(x_neg_big);
            xr1[1024] = qs.f32ToBf16(x_unit);
            xr1[256] = qs.f32ToBf16(1.0);
        }

        const n_check: usize = 16;
        var expected_sw: [M_ORD][n_check]f32 = undefined;
        for (0..n_check) |col| {
            const flip = (!ocfg.neg_via_x) and ((col & 4) != 0);
            const add_blk4 = (col & 8) != 0;
            const fl = flippedLevels(pack, ocfg.sel, ocfg.pos_w, ocfg.neg_w);
            const c_pos = if (flip) fl.pos else ocfg.pos_w;
            const c_neg = if (flip) fl.neg else ocfg.neg_w;
            const sel0 = if (flip) fl.sel else ocfg.sel;

            const row_g = col;
            writePackedCode(pack, w_gu.hostSlice(u8).?[row_g * w_gu_rb ..][0..w_gu_rb], 256, ocfg.pos64);
            writePackedMScale(pack, ms_gu.hostSlice(u8).?[row_g * ms_gu_d ..][0..ms_gu_d], 256, ocfg.sel64);
            ws_gu.hostSlice(f32).?[row_g * NB_K + 1] = 1.0;

            const row_u = INTER + col;
            const w_row = w_gu.hostSlice(u8).?[row_u * w_gu_rb ..][0..w_gu_rb];
            const ms_row = ms_gu.hostSlice(u8).?[row_u * ms_gu_d ..][0..ms_gu_d];
            const ws_row = ws_gu.hostSlice(f32).?[row_u * NB_K ..][0..NB_K];
            writePackedMScale(pack, ms_row, 0, sel0);
            writePackedMScale(pack, ms_row, 8, sel0);
            writePackedMScale(pack, ms_row, 16, sel0);
            writePackedMScale(pack, ms_row, 1024, ocfg.sel);
            ws_row[0] = 1.0;
            ws_row[4] = if (add_blk4) 1.0 else 0.0;

            writePackedCode(pack, w_row, 0, c_pos);
            writePackedCode(pack, w_row, 4, c_pos);
            writePackedCode(pack, w_row, 8, c_pos);
            writePackedCode(pack, w_row, 12, c_neg);
            writePackedCode(pack, w_row, 16, c_neg);
            writePackedCode(pack, w_row, 1024, ocfg.pos_w);

            const d0: f32 = @as(f32, @floatCast(cpuHint4Level(pack, sel0, c_pos))) * x_big;
            const d1: f32 = @as(f32, @floatCast(cpuHint4Level(pack, sel0, c_pos))) * x_unit;
            const d2: f32 = @as(f32, @floatCast(cpuHint4Level(pack, sel0, c_pos))) * x_unit;
            const d3: f32 = @as(f32, @floatCast(cpuHint4Level(pack, sel0, c_neg))) * x_neg_big;
            const paired: f32 = (d0 + d1) + (d2 + d3);
            const ltr: f32 = ((d0 + d1) + d2) + d3;
            try std.testing.expect(paired != ltr);
            const blk4: f32 = if (add_blk4) 1.0 else 0.0;
            expected_sw[0][col] = 64.0 * (paired + blk4);
            expected_sw[1][col] = 64.0 * blk4;

            for (0..M_ORD) |t| {
                const ref_sw = cpuHint4v2S1SwigluExactOrderF32(
                    pack,
                    x_all.hostSlice(u16).?[t * K_DIM ..][0..K_DIM],
                    w_gu.hostSlice(u8).?,
                    ms_gu.hostSlice(u8).?,
                    ws_gu.hostSlice(f32).?,
                    0,
                    col,
                    INTER,
                    K_DIM,
                );
                try std.testing.expectEqual(@as(u32, @bitCast(expected_sw[t][col])), @as(u32, @bitCast(ref_sw)));
            }
        }

        for ([_]bool{ false, true }) |use_router| {
            for ([_]struct { m: usize, tok_off: usize }{
                .{ .m = 1, .tok_off = 0 },
                .{ .m = 1, .tok_off = 1 },
                .{ .m = 2, .tok_off = 0 },
            }) |case| {
                const m = case.m;
                const x_m = try x_all.sliceDim0(case.tok_off, m);
                const rl_m = try r_logits.sliceDim0(case.tok_off, m);
                const inds_m = try inds_in.sliceDim0(case.tok_off * TOPK, m * TOPK);
                const inds_out_m = try inds_out.sliceDim0(0, m * TOPK);
                const scores_m = try scores_in.sliceDim0(case.tok_off * TOPK, m * TOPK);
                const scores_out_m = try scores_out.sliceDim0(0, m * TOPK);
                const gate_m = try gate_all.sliceDim0(case.tok_off, m);
                const sw_m = try sw_buf.sliceDim0(0, m * (TOPK * INTER + NS_DIM));
                const act_m = try act_buf.sliceDim0(0, m * (TOPK * INTER + NS_DIM));
                const out_m = try out_buf.sliceDim0(0, m);

                @memset(sw_buf.hostSlice(f32).?, -999.0);
                var cb = try ctx.beginCommandBuffer(true);
                var enc = try cb.beginCompute();
                if (m == 1) {
                    if (use_router) {
                        _ = try moe_u.encodeMoeUnifiedDecodeS1FusedRouter(ctx.dev, &ctx.pipelines, &enc, .{
                            .pack = pack,
                            .k_dim = K_DIM,
                            .inter = INTER,
                            .ns = NS_DIM,
                            .e_dim = E_ORD,
                            .x_in = x_m,
                            .r_logits = rl_m,
                            .inds = inds_out_m,
                            .scores = scores_out_m,
                            .w_q = w_gu,
                            .w_ms = ms_gu,
                            .w_s = ws_gu,
                            .w_sgu = w_sgu,
                            .ws_sgu = ws_sgu,
                            .sw_scratch_f32 = sw_m,
                            .act_out = act_m,
                        });
                    } else {
                        _ = try moe_u.encodeMoeUnifiedDecodeS1(ctx.dev, &ctx.pipelines, &enc, .{
                            .pack = pack,
                            .k_dim = K_DIM,
                            .inter = INTER,
                            .ns = NS_DIM,
                            .e_dim = E_ORD,
                            .x_in = x_m,
                            .inds = inds_m,
                            .w_q = w_gu,
                            .w_ms = ms_gu,
                            .w_s = ws_gu,
                            .w_sgu = w_sgu,
                            .ws_sgu = ws_sgu,
                            .sw_scratch_f32 = sw_m,
                            .act_out = act_m,
                        });
                    }
                } else {
                    _ = try moe_u.encodeMoeUnifiedVerify(ctx.dev, &ctx.pipelines, &enc, .{
                        .pack = pack,
                        .m_rows = @intCast(m),
                        .k_dim = K_DIM,
                        .h_dim = H_DIM,
                        .inter = INTER,
                        .ns = NS_DIM,
                        .e_dim = E_ORD,
                        .x_in = x_m,
                        .r_logits = if (use_router) rl_m else null,
                        .inds = if (use_router) inds_out_m else inds_m,
                        .scores = if (use_router) scores_out_m else scores_m,
                        .gate = gate_m,
                        .w_gu_q = w_gu,
                        .w_gu_ms = ms_gu,
                        .w_gu_s = ws_gu,
                        .w_sgu = w_sgu,
                        .ws_sgu = ws_sgu,
                        .w_dn_q = w_dn,
                        .w_dn_ms = ms_dn,
                        .w_dn_s = ws_dn,
                        .w_sdn = w_sdn,
                        .ws_sdn = ws_sdn,
                        .sw_scratch_f32 = sw_m,
                        .act_scratch = act_m,
                        .out = out_m,
                    });
                }
                enc.end();
                _ = try cb.commitAndWait();

                const sw_s = sw_buf.hostSlice(f32).?;
                for (0..m) |tok| {
                    for (0..n_check) |col| {
                        const got = sw_s[(tok * TOPK + 0) * INTER + col];
                        try std.testing.expectEqual(@as(u32, @bitCast(expected_sw[case.tok_off + tok][col])), @as(u32, @bitCast(got)));
                    }
                }
            }
        }

        // All-`-0.0` row check (`x = +1.0` -> exact `+0.0` 0x0000_0000 / 0x0000, skipped for HINT2 which has 0 zero levels)
        // + large-magnitude `2^20` cancelling-sum across S1 and S2!
        {
            @memset(w_gu.hostSlice(u8).?, 0);
            @memset(ms_gu.hostSlice(u8).?, 0);
            @memset(ws_gu.hostSlice(f32).?, 1.0);
            @memset(w_dn.hostSlice(u8).?, 0);
            @memset(ms_dn.hostSlice(u8).?, 0);
            @memset(ws_dn.hostSlice(f32).?, 1.0);

            if (ocfg.has_neg0) {
                for (0..16) |col| {
                    const rg = w_gu.hostSlice(u8).?[col * w_gu_rb ..][0..w_gu_rb];
                    const ru = w_gu.hostSlice(u8).?[(INTER + col) * w_gu_rb ..][0..w_gu_rb];
                    for (0..K_DIM) |k| {
                        writePackedCode(pack, rg, k, ocfg.neg0_code);
                        writePackedCode(pack, ru, k, ocfg.neg0_code);
                    }
                    @memset(ms_gu.hostSlice(u8).?[col * ms_gu_d ..][0..ms_gu_d], ocfg.neg0_sel);
                    @memset(ms_gu.hostSlice(u8).?[(INTER + col) * ms_gu_d ..][0..ms_gu_d], ocfg.neg0_sel);

                    const rd = w_dn.hostSlice(u8).?[col * w_dn_rb ..][0..w_dn_rb];
                    for (0..INTER) |k| writePackedCode(pack, rd, k, ocfg.neg0_code);
                    @memset(ms_dn.hostSlice(u8).?[col * ms_dn_d ..][0..ms_dn_d], ocfg.neg0_sel);
                }
            }
            for (16..32) |col| {
                // Expert 0 cols 16..31: symmetric `+64` weights for `2^20` cancelling-sum
                const rg = w_gu.hostSlice(u8).?[col * w_gu_rb ..][0..w_gu_rb];
                const ru = w_gu.hostSlice(u8).?[(INTER + col) * w_gu_rb ..][0..w_gu_rb];
                const mg = ms_gu.hostSlice(u8).?[col * ms_gu_d ..][0..ms_gu_d];
                const mu = ms_gu.hostSlice(u8).?[(INTER + col) * ms_gu_d ..][0..ms_gu_d];
                for (0..K_DIM) |k| {
                    writePackedCode(pack, rg, k, ocfg.pos64);
                    writePackedCode(pack, ru, k, ocfg.pos64);
                    if ((k & 7) == 0) {
                        writePackedMScale(pack, mg, k, ocfg.sel64);
                        writePackedMScale(pack, mu, k, ocfg.sel64);
                    }
                }

                const rd = w_dn.hostSlice(u8).?[col * w_dn_rb ..][0..w_dn_rb];
                const md = ms_dn.hostSlice(u8).?[col * ms_dn_d ..][0..ms_dn_d];
                for (0..INTER) |k| {
                    writePackedCode(pack, rd, k, ocfg.pos64);
                    if ((k & 7) == 0) writePackedMScale(pack, md, k, ocfg.sel64);
                }
            }

            const passes = [_]bool{ true, false };
            const pass_slice: []const bool = if (ocfg.has_neg0) &passes else passes[1..];
            for (pass_slice) |is_neg0| {
                const xr = x_all.hostSlice(u16).?[0..K_DIM];
                @memset(xr, 0);
                @memset(act_buf.hostSlice(u16).?, 0);
                if (is_neg0) {
                    @memset(xr, qs.f32ToBf16(1.0));
                } else {
                    const big: f32 = 1048576.0; // 2^20 (exact bf16)
                    const tiny: f32 = 1.0 / 64.0; // 0.015625 (exact bf16, 64 * tiny = 1.0 < 0.5*ulp(2^26))
                    for ([_]usize{ 0, 1024 }) |base| {
                        xr[base + 0] = qs.f32ToBf16(big);
                        xr[base + 4] = qs.f32ToBf16(tiny);
                        xr[base + 8] = qs.f32ToBf16(-big);
                        xr[base + 16] = qs.f32ToBf16(-tiny);
                    }
                    xr[256] = qs.f32ToBf16(big);
                    xr[1280] = qs.f32ToBf16(-big);
                }
                const x1 = try x_all.sliceDim0(0, 1);
                const inds1 = try inds_in.sliceDim0(0, TOPK);
                const scores1 = try scores_in.sliceDim0(0, TOPK);
                const gate1 = try gate_all.sliceDim0(0, 1);
                const sw1 = try sw_buf.sliceDim0(0, TOPK * INTER + NS_DIM);
                const act1 = try act_buf.sliceDim0(0, TOPK * INTER + NS_DIM);
                const out1 = try out_buf.sliceDim0(0, 1);
                for (0..TOPK) |slot| {
                    inds_in.hostSlice(u32).?[slot] = 0;
                    scores_in.hostSlice(u16).?[slot] = qs.f32ToBf16(if (slot == 0) 1.0 else 0.0);
                }

                {
                    var cb = try ctx.beginCommandBuffer(true);
                    var enc = try cb.beginCompute();
                    _ = try moe_u.encodeMoeUnifiedDecodeS1(ctx.dev, &ctx.pipelines, &enc, .{
                        .pack = pack,
                        .k_dim = K_DIM,
                        .inter = INTER,
                        .ns = NS_DIM,
                        .e_dim = E_ORD,
                        .x_in = x1,
                        .inds = inds1,
                        .w_q = w_gu,
                        .w_ms = ms_gu,
                        .w_s = ws_gu,
                        .w_sgu = w_sgu,
                        .ws_sgu = ws_sgu,
                        .sw_scratch_f32 = sw1,
                        .act_out = act1,
                    });
                    enc.end();
                    _ = try cb.commitAndWait();
                }
                const lo: usize = if (is_neg0) 0 else 16;
                const hi: usize = if (is_neg0) 16 else 32;
                if (is_neg0) {
                    for (lo..hi) |col| {
                        try std.testing.expectEqual(@as(u32, 0x0000_0000), @as(u32, @bitCast(sw_buf.hostSlice(f32).?[col])));
                    }
                } else {
                    // Exact `d0 + d1` + `dg0 + dg1` + `g0=0,4` order gives dot = -2.0f -> silu(-2.0f) * (-2.0f) != 0.0f (naive f64 gives 0.0f!).
                    const g_val: f32 = -2.0;
                    const want_s1: f32 = (g_val / (1.0 + @exp(-g_val))) * g_val;
                    try std.testing.expect(want_s1 != 0.0);
                    for (lo..hi) |col| {
                        const got = sw_buf.hostSlice(f32).?[col];
                        try std.testing.expect(@abs(got - want_s1) <= 1e-5);
                    }
                }

                // Re-fill act1 and test S2 independently (all -0.0 row in pass 1; 2^20 top-8 slot cancelling sum in pass 2).
                @memset(act_buf.hostSlice(u16).?, 0);
                if (is_neg0) {
                    @memset(act_buf.hostSlice(u16).?[0..INTER], qs.f32ToBf16(1.0));
                } else {
                    const big: f32 = 1048576.0;
                    const tiny: f32 = 1.0 / 64.0;
                    for (0..TOPK) |slot| {
                        scores_in.hostSlice(u16).?[slot] = qs.f32ToBf16(1.0);
                        const v: f32 = switch (slot) {
                            0 => big,
                            1, 2, 3 => tiny,
                            4 => -big,
                            5, 6, 7 => -tiny,
                            else => unreachable,
                        };
                        act_buf.hostSlice(u16).?[slot * INTER + 0] = qs.f32ToBf16(v);
                    }
                }
                {
                    var cb = try ctx.beginCommandBuffer(true);
                    var enc = try cb.beginCompute();
                    _ = try moe_u.encodeMoeUnifiedDecodeS2(ctx.dev, &ctx.pipelines, &enc, .{
                        .pack = pack,
                        .h_dim = H_DIM,
                        .inter = INTER,
                        .ns = NS_DIM,
                        .e_dim = E_ORD,
                        .act_in = act1,
                        .inds = inds1,
                        .scores = scores1,
                        .gate = gate1,
                        .w_q = w_dn,
                        .w_ms = ms_dn,
                        .w_s = ws_dn,
                        .w_sdn = w_sdn,
                        .ws_sdn = ws_sdn,
                        .out = out1,
                    });
                    enc.end();
                    _ = try cb.commitAndWait();
                }
                if (is_neg0) {
                    for (lo..hi) |col| {
                        try std.testing.expectEqual(@as(u16, 0x0000), out_buf.hostSlice(u16).?[col]);
                    }
                } else {
                    // Exact LTR top-8 slot order yields `-3.0` (`0xC040`), while naive f64 / paired order gives `0.0`!
                    const want_s2 = qs.f32ToBf16(-3.0);
                    try std.testing.expect(want_s2 != 0x0000);
                    for (lo..hi) |col| {
                        try std.testing.expectEqual(want_s2, out_buf.hostSlice(u16).?[col]);
                    }
                }
            }
        }
    }
}

test "moe unified parity: M=1 S2-fused MidFwht256 (HINT8-E4-P4) 0-ULP vs unfused, prewarm rt_jit=0, negative contracts, and live mutants" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    if (!isNaxMetal(&ctx)) return error.SkipZigTest;

    const alloc = std.testing.allocator;
    const shapes = [_]struct { inter: i32, ns: i32 }{
        .{ .inter = 512, .ns = 512 },
        .{ .inter = 256, .ns = 256 },
        .{ .inter = 512, .ns = 256 },
        .{ .inter = 256, .ns = 512 },
    };

    // 1. Prewarm completeness (max_m=1 warms 5 PSOs incl. decode_s2_mid_fused) + 0-ULP parity across all 4 (inter, ns) shapes
    //    and 3 input regimes (normal, wide +-2^20 canceling sums, -0/NaN/Inf).
    for (shapes, 0..) |sh, si| {
        const inter = sh.inter;
        const ns = sh.ns;
        const inter_u32: u32 = @intCast(inter);
        const ns_u32: u32 = @intCast(ns);
        const act_len: i32 = @as(i32, TOPK) * inter + ns;

        var pc: qs.PipelineCache = .init(alloc);
        defer pc.deinit();

        var sub = try ctx.createArena(96 * 1024 * 1024);
        defer sub.deinit();

        const x_in = try sub.allocTensor(&.{ 1, K_DIM }, .bfloat16);
        const r_logits = try sub.allocTensor(&.{ 1, E_TEST }, .bfloat16);
        const inds_ref = try sub.allocTensor(&.{TOPK}, .uint32);
        const scores_ref = try sub.allocTensor(&.{TOPK}, .bfloat16);
        const inds_fus = try sub.allocTensor(&.{TOPK}, .uint32);
        const scores_fus = try sub.allocTensor(&.{TOPK}, .bfloat16);
        const gate_in = try sub.allocTensor(&.{1}, .bfloat16);
        const w_gu = try sub.allocTensor(&.{ E_TEST, 2 * inter, K_DIM / 2 }, .uint8);
        const ms_gu = try sub.allocTensor(&.{ E_TEST, 2 * inter, K_DIM / 16 }, .uint8);
        const ws_gu = try sub.allocTensor(&.{ E_TEST, 2 * inter, K_DIM / 256 }, .float32);
        const w_sgu = try sub.allocTensor(&.{ 2 * ns, K_DIM }, .int8);
        const ws_sgu = try sub.allocTensor(&.{ K_DIM / 256, 2 * ns }, .float32);
        const w_dn = try sub.allocTensor(&.{ E_TEST, H_DIM, @divExact(inter, 2) }, .uint8);
        const ms_dn = try sub.allocTensor(&.{ E_TEST, H_DIM, @divExact(inter, 16) }, .uint8);
        const ws_dn = try sub.allocTensor(&.{ E_TEST, H_DIM, @divExact(inter, 256) }, .float32);
        const w_sdn = try sub.allocTensor(&.{ H_DIM, ns }, .int8);
        const ws_sdn = try sub.allocTensor(&.{ @divExact(ns, 256), H_DIM }, .float32);
        const sw_ref = try sub.allocTensor(&.{act_len}, .float32);
        const sw_fus = try sub.allocTensor(&.{act_len}, .float32);
        const act_ref = try sub.allocTensor(&.{act_len}, .bfloat16);
        const out_ref = try sub.allocTensor(&.{ 1, H_DIM }, .bfloat16);
        const out_fus = try sub.allocTensor(&.{ 1, H_DIM }, .bfloat16);

        // Fail-closed C1 check: encodeMoeUnifiedDecodeS2MidFused MUST refuse before prewarm with 0 compiles.
        if (si == 0) {
            const rt_before = ctx.dev.runtimeCompileCount();
            var cb_unprewarmed = try ctx.beginCommandBuffer(true);
            var enc_unprewarmed = try cb_unprewarmed.beginCompute();
            try std.testing.expectError(error.PipelineNotPrepared, moe_u.encodeMoeUnifiedDecodeS2MidFused(ctx.dev, &pc, &enc_unprewarmed, .{
                .pack = .hint4v2_s16d16,
                .h_dim = H_DIM,
                .inter = inter_u32,
                .ns = ns_u32,
                .e_dim = E_TEST,
                .sw_in = sw_fus,
                .inds = inds_fus,
                .scores = scores_fus,
                .gate = gate_in,
                .w_q = w_dn,
                .w_ms = ms_dn,
                .w_s = ws_dn,
                .w_sdn = w_sdn,
                .ws_sdn = ws_sdn,
                .out = out_fus,
            }));
            enc_unprewarmed.end();
            _ = try cb_unprewarmed.commitAndWait();
            try std.testing.expectEqual(rt_before, ctx.dev.runtimeCompileCount());
        }

        const warmed = try moe_u.prewarmMoeUnifiedPack(ctx.dev, &pc, .hint4v2_s16d16, .{
            .k_dim = K_DIM,
            .h_dim = H_DIM,
            .inter = inter_u32,
            .ns = ns_u32,
            .e_dim = E_TEST,
            .max_m = 1,
        });
        try std.testing.expectEqual(@as(u32, 5), warmed);
        const rt_after_prewarm = ctx.dev.runtimeCompileCount();

        fillU8(w_gu.hostSlice(u8).?, 0xF100 + si * 19);
        fillU8(ms_gu.hostSlice(u8).?, 0xF101 + si * 19);
        fillF32(ws_gu.hostSlice(f32).?, 0xF102 + si * 19, 0.02);
        fillI8(w_sgu.hostSlice(i8).?, 0xF103 + si * 19);
        fillF32(ws_sgu.hostSlice(f32).?, 0xF104 + si * 19, 0.02);
        fillU8(w_dn.hostSlice(u8).?, 0xF105 + si * 19);
        fillU8(ms_dn.hostSlice(u8).?, 0xF106 + si * 19);
        fillF32(ws_dn.hostSlice(f32).?, 0xF107 + si * 19, 0.02);
        fillI8(w_sdn.hostSlice(i8).?, 0xF108 + si * 19);
        fillF32(ws_sdn.hostSlice(f32).?, 0xF109 + si * 19, 0.02);
        fillBf16(r_logits.hostSlice(u16).?, 0xF10A + si * 19, 2.5);
        gate_in.hostSlice(u16).?[0] = qs.f32ToBf16(0.375);

        for (0..3) |regime| {
            const xs = x_in.hostSlice(u16).?;
            if (regime == 0) {
                fillBf16(xs, 0xF200 + si * 11, 0.75);
            } else if (regime == 1) {
                // Wide +-2^20 dynamic range + canceling pairs.
                for (0..K_DIM) |k| {
                    const v: f32 = if ((k & 3) == 0) 1048576.0 else if ((k & 3) == 1) -1048576.0 else if ((k & 3) == 2) 0.125 else -0.0625;
                    xs[k] = qs.f32ToBf16(v);
                }
            } else {
                // Edge values: -0.0, finite, and NaN/Inf in distinct blocks.
                fillBf16(xs, 0xF202 + si * 11, 0.5);
                xs[0] = 0x8000; // -0.0
                xs[1] = 0x7FC0; // qNaN
                xs[256] = 0x7F80; // +Inf
                xs[512] = 0xFF80; // -Inf
            }

            @memset(out_ref.hostSlice(u16).?, 0xA5A5);
            @memset(out_fus.hostSlice(u16).?, 0x5A5A);

            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            _ = try moe_u.encodeMoeUnifiedDecodeS1FusedRouter(ctx.dev, &pc, &enc, .{
                .pack = .hint4v2_s16d16,
                .k_dim = K_DIM,
                .inter = inter_u32,
                .ns = ns_u32,
                .e_dim = E_TEST,
                .x_in = x_in,
                .r_logits = r_logits,
                .inds = inds_ref,
                .scores = scores_ref,
                .w_q = w_gu,
                .w_ms = ms_gu,
                .w_s = ws_gu,
                .w_sgu = w_sgu,
                .ws_sgu = ws_sgu,
                .sw_scratch_f32 = sw_ref,
                .act_out = act_ref,
            });
            enc.memoryBarrierBuffers();
            _ = try moe_u.encodeMoeUnifiedDecodeS2(ctx.dev, &pc, &enc, .{
                .pack = .hint4v2_s16d16,
                .h_dim = H_DIM,
                .inter = inter_u32,
                .ns = ns_u32,
                .e_dim = E_TEST,
                .act_in = act_ref,
                .inds = inds_ref,
                .scores = scores_ref,
                .gate = gate_in,
                .w_q = w_dn,
                .w_ms = ms_dn,
                .w_s = ws_dn,
                .w_sdn = w_sdn,
                .ws_sdn = ws_sdn,
                .out = out_ref,
            });
            enc.memoryBarrierBuffers();
            _ = try moe_u.encodeMoeUnifiedDecodeS1FusedRouterNoMid(ctx.dev, &pc, &enc, .{
                .pack = .hint4v2_s16d16,
                .k_dim = K_DIM,
                .inter = inter_u32,
                .ns = ns_u32,
                .e_dim = E_TEST,
                .x_in = x_in,
                .r_logits = r_logits,
                .inds = inds_fus,
                .scores = scores_fus,
                .w_q = w_gu,
                .w_ms = ms_gu,
                .w_s = ws_gu,
                .w_sgu = w_sgu,
                .ws_sgu = ws_sgu,
                .sw_scratch_f32 = sw_fus,
                .act_out = null,
            });
            enc.memoryBarrierBuffers();
            const res = try moe_u.encodeMoeUnifiedDecodeS2MidFused(ctx.dev, &pc, &enc, .{
                .pack = .hint4v2_s16d16,
                .h_dim = H_DIM,
                .inter = inter_u32,
                .ns = ns_u32,
                .e_dim = E_TEST,
                .sw_in = sw_fus,
                .inds = inds_fus,
                .scores = scores_fus,
                .gate = gate_in,
                .w_q = w_dn,
                .w_ms = ms_dn,
                .w_s = ws_dn,
                .w_sdn = w_sdn,
                .ws_sdn = ws_sdn,
                .out = out_fus,
            });
            enc.end();
            _ = try cb.commitAndWait();

            try std.testing.expectEqual(moe_u_g.SMEM_DECODE_S2_MID_FUSED, res.metrics.static_tg_memory_bytes);
            try std.testing.expectEqualSlices(u32, inds_ref.hostSlice(u32).?, inds_fus.hostSlice(u32).?);
            try std.testing.expectEqualSlices(u16, scores_ref.hostSlice(u16).?, scores_fus.hostSlice(u16).?);
            try std.testing.expectEqual(@as(usize, 0), countDiffsU16(out_ref.hostSlice(u16).?, out_fus.hostSlice(u16).?, "s2_mid_fused"));
        }

        try std.testing.expectEqual(rt_after_prewarm, ctx.dev.runtimeCompileCount());

        // 2. Negative contract checks + 2 live GPU mutants on served (512, 512) shape.
        if (si == 0) {
            var cb_neg = try ctx.beginCommandBuffer(true);
            var enc_neg = try cb_neg.beginCompute();
            try std.testing.expectError(error.InvalidDType, moe_u.encodeMoeUnifiedDecodeS2MidFused(ctx.dev, &pc, &enc_neg, .{
                .pack = .hint5v2_s16d16,
                .h_dim = H_DIM,
                .inter = 512,
                .ns = 512,
                .e_dim = E_TEST,
                .sw_in = sw_fus,
                .inds = inds_fus,
                .scores = scores_fus,
                .gate = gate_in,
                .w_q = w_dn,
                .w_ms = ms_dn,
                .w_s = ws_dn,
                .w_sdn = w_sdn,
                .ws_sdn = ws_sdn,
                .out = out_fus,
            }));
            try std.testing.expectError(error.InvalidDType, moe_u.encodeMoeUnifiedDecodeS2MidFused(ctx.dev, &pc, &enc_neg, .{
                .pack = .hint4v2_s16d16,
                .shared_format = .hint6v2_s16d16,
                .h_dim = H_DIM,
                .inter = 512,
                .ns = 512,
                .e_dim = E_TEST,
                .sw_in = sw_fus,
                .inds = inds_fus,
                .scores = scores_fus,
                .gate = gate_in,
                .w_q = w_dn,
                .w_ms = ms_dn,
                .w_s = ws_dn,
                .w_sdn = w_sdn,
                .ws_sdn = ws_sdn,
                .out = out_fus,
            }));
            try std.testing.expectError(error.InvalidShape, moe_u.encodeMoeUnifiedDecodeS2MidFused(ctx.dev, &pc, &enc_neg, .{
                .pack = .hint4v2_s16d16,
                .h_dim = H_DIM,
                .inter = 1024,
                .ns = 512,
                .e_dim = E_TEST,
                .sw_in = sw_fus,
                .inds = inds_fus,
                .scores = scores_fus,
                .gate = gate_in,
                .w_q = w_dn,
                .w_ms = ms_dn,
                .w_s = ws_dn,
                .w_sdn = w_sdn,
                .ws_sdn = ws_sdn,
                .out = out_fus,
            }));
            try std.testing.expectError(error.InvalidDType, moe_u.encodeMoeUnifiedDecodeS2MidFused(ctx.dev, &pc, &enc_neg, .{
                .pack = .hint4v2_s16d16,
                .h_dim = H_DIM,
                .inter = 512,
                .ns = 512,
                .e_dim = E_TEST,
                .sw_in = act_ref, // BF16 instead of F32 -> must refuse!
                .inds = inds_fus,
                .scores = scores_fus,
                .gate = gate_in,
                .w_q = w_dn,
                .w_ms = ms_dn,
                .w_s = ws_dn,
                .w_sdn = w_sdn,
                .ws_sdn = ws_sdn,
                .out = out_fus,
            }));
            try std.testing.expectError(error.InvalidDType, moe_u.encodeMoeUnifiedDecodeS1FusedRouterNoMid(ctx.dev, &pc, &enc_neg, .{
                .pack = .hint8,
                .k_dim = K_DIM,
                .inter = 512,
                .ns = 512,
                .e_dim = E_TEST,
                .x_in = x_in,
                .r_logits = r_logits,
                .inds = inds_fus,
                .scores = scores_fus,
                .w_q = w_gu,
                .w_s = ws_gu,
                .w_sgu = w_sgu,
                .ws_sgu = ws_sgu,
                .sw_scratch_f32 = sw_fus,
                .act_out = null,
            }));
            enc_neg.end();

            // Set identical expert + sw_fus across all 8 slots with canceling +-2^25 scores so
            // forward top-8 order yields `1.5 * expert_acc` while reversed order swamps `1.5` into `+-2^25` -> `0.0`.
            {
                const sws = sw_fus.hostSlice(f32).?;
                const score_vals = [_]f32{ 33554432.0, 0.0, 0.0, 0.0, -33554432.0, 0.5, 0.5, 0.5 };
                for (0..TOPK) |slot| {
                    inds_fus.hostSlice(u32).?[slot] = 0;
                    scores_fus.hostSlice(u16).?[slot] = qs.f32ToBf16(score_vals[slot]);
                    for (0..512) |k| sws[slot * 512 + k] = if ((k & 1) == 0) 1.0 else -0.5;
                }
                for (0..512) |k| sws[TOPK * 512 + k] = 0.5;
                gate_in.hostSlice(u16).?[0] = qs.f32ToBf16(-80.0);
            }
            {
                var cb_ref = try ctx.beginCommandBuffer(true);
                var enc_ref = try cb_ref.beginCompute();
                _ = try moe_u.encodeMoeUnifiedDecodeS2MidFused(ctx.dev, &pc, &enc_ref, .{
                    .pack = .hint4v2_s16d16,
                    .h_dim = H_DIM,
                    .inter = 512,
                    .ns = 512,
                    .e_dim = E_TEST,
                    .sw_in = sw_fus,
                    .inds = inds_fus,
                    .scores = scores_fus,
                    .gate = gate_in,
                    .w_q = w_dn,
                    .w_ms = ms_dn,
                    .w_s = ws_dn,
                    .w_sdn = w_sdn,
                    .ws_sdn = ws_sdn,
                    .out = out_ref,
                });
                enc_ref.end();
                _ = try cb_ref.commitAndWait();
            }

            // Locate the fused bundle MSL and compile 2 live mutants (reversed top-8 order + zeroed sign mask).
            const orig_b = blk: {
                for (moe_u.allServedBundles()) |b| {
                    if (std.mem.indexOf(u8, b.fn_name_z, "decode_s2_mid_hint4v2_s16d16_bf16") != null) break :blk b;
                }
                return error.TestUnexpectedResult;
            };
            const orig_msl = orig_b.msl_source.?;
            const MutSpec = struct { tag: []const u8, needle: []const u8, repl: []const u8 };
            const muts = [_]MutSpec{
                .{
                    .tag = "reversed_topk_order",
                    .needle = "                sh_tot = SharedDecoder::s2_shared_tot(\n                    b, col, h_dim, ns, act_tg + size_t(TOPK) * size_t(inter), half_sg, sub\n                );\n                for (uint t = 0u; t < TOPK; ++t) {\n                    const uint exp_id = ex_tg[t];",
                    .repl = "                sh_tot = SharedDecoder::s2_shared_tot(\n                    b, col, h_dim, ns, act_tg + size_t(TOPK) * size_t(inter), half_sg, sub\n                );\n                for (uint t_r = 0u; t_r < TOPK; ++t_r) {\n                    const uint t = (TOPK - 1u) - t_r;\n                    const uint exp_id = ex_tg[t];",
                },
                .{
                    .tag = "zeroed_fwht_sign_mask",
                    .needle = "return (TNX_SIGN_BITS[k_aligned8 >> 5] >> uint(k_aligned8 & 31u)) & 0xFFu;",
                    .repl = "return 0u;",
                },
            };
            for (muts) |m| {
                const pos = std.mem.indexOf(u8, orig_msl, m.needle) orelse return error.TestUnexpectedResult;
                try std.testing.expect(std.mem.indexOfPos(u8, orig_msl, pos + m.needle.len, m.needle) == null);
                const patched = try std.fmt.allocPrint(alloc, "{s}{s}{s}", .{ orig_msl[0..pos], m.repl, orig_msl[pos + m.needle.len ..] });
                defer alloc.free(patched);

                var mut_pc: qs.PipelineCache = .init(alloc);
                defer mut_pc.deinit();
                _ = try moe_u.prewarmMoeUnifiedPack(ctx.dev, &mut_pc, .hint4v2_s16d16, .{
                    .k_dim = K_DIM,
                    .h_dim = H_DIM,
                    .inter = 512,
                    .ns = 512,
                    .e_dim = E_TEST,
                    .max_m = 1,
                });
                const target_kid = qs.op_contract.kernelId(orig_b.fn_name_z);
                var mutated: usize = 0;
                var it = mut_pc.map.valueIterator();
                while (it.next()) |entry_ptr| {
                    const entry = entry_ptr.*;
                    if (entry.pipe.kernel_id != target_kid) continue;
                    var mut_pso = try ctx.dev.compileKernelFc(.msl, patched, orig_b.fn_name_z, orig_b.math_mode, &entry.fn_consts_owned);
                    if (entry.fn_consts_owned.len > 0) mut_pso.fn_consts = &entry.fn_consts_owned;
                    if (entry.verify_name_owned) |nm| mut_pso.verify_name = nm;
                    entry.pipe.deinit();
                    entry.pipe = mut_pso;
                    mutated += 1;
                }
                try std.testing.expectEqual(@as(usize, 1), mutated);

                @memset(out_fus.hostSlice(u16).?, 0x5A5A);
                var cb_m = try ctx.beginCommandBuffer(true);
                var enc_m = try cb_m.beginCompute();
                _ = try moe_u.encodeMoeUnifiedDecodeS2MidFused(ctx.dev, &mut_pc, &enc_m, .{
                    .pack = .hint4v2_s16d16,
                    .h_dim = H_DIM,
                    .inter = 512,
                    .ns = 512,
                    .e_dim = E_TEST,
                    .sw_in = sw_fus,
                    .inds = inds_fus,
                    .scores = scores_fus,
                    .gate = gate_in,
                    .w_q = w_dn,
                    .w_ms = ms_dn,
                    .w_s = ws_dn,
                    .w_sdn = w_sdn,
                    .ws_sdn = ws_sdn,
                    .out = out_fus,
                });
                enc_m.end();
                _ = try cb_m.commitAndWait();

                const diffs = countDiffsU16(out_ref.hostSlice(u16).?, out_fus.hostSlice(u16).?, m.tag);
                try std.testing.expect(diffs > 0);
            }
        }
    }

    // 3. Multi-row verify (`M = 2..4` fused via `encodeMoeUnifiedVerify`, `M = 5, 8` unfused) on served (512, 512):
    //    - Verifies `prewarmMoeUnifiedPack(..., max_m = 8)` warms 29 PSOs with `rt_jit == 0`.
    //    - Verifies `M = 2, 3, 4` dispatch `decode_s2_mid_hint4v2_s16d16_bf16` without touching `act_scratch`,
    //      and match an explicit 3-launch unfused `M = 1` row-by-row reference at 0-ULP (both `r_logits != null` and `null`).
    //    - Verifies `M = 5, 8` stay on unfused `decode_s2_hint4v2_s16d16_bf16`.
    {
        const V_INTER: i32 = 512;
        const V_NS: i32 = 512;
        const MAX_M: i32 = 8;
        const ACT_PER_ROW: i32 = @as(i32, TOPK) * V_INTER + V_NS;

        var pc: qs.PipelineCache = .init(alloc);
        defer pc.deinit();
        var sub = try ctx.createArena(96 * 1024 * 1024);
        defer sub.deinit();

        const warmed = try moe_u.prewarmMoeUnifiedPack(ctx.dev, &pc, .hint4v2_s16d16, .{
            .k_dim = K_DIM,
            .h_dim = H_DIM,
            .inter = @intCast(V_INTER),
            .ns = @intCast(V_NS),
            .e_dim = E_TEST,
            .max_m = @intCast(MAX_M),
        });
        try std.testing.expectEqual(@as(u32, 1 + @as(u32, @intCast(MAX_M)) * 3 + moe_u.FUSED_MID_S2_MAX_M), warmed);
        const rt_after_prewarm = ctx.dev.runtimeCompileCount();

        const x_in = try sub.allocTensor(&.{ MAX_M, K_DIM }, .bfloat16);
        const r_logits = try sub.allocTensor(&.{ MAX_M, E_TEST }, .bfloat16);
        const inds_ref = try sub.allocTensor(&.{MAX_M * @as(i32, TOPK)}, .uint32);
        const scores_ref = try sub.allocTensor(&.{MAX_M * @as(i32, TOPK)}, .bfloat16);
        const inds_ver = try sub.allocTensor(&.{MAX_M * @as(i32, TOPK)}, .uint32);
        const scores_ver = try sub.allocTensor(&.{MAX_M * @as(i32, TOPK)}, .bfloat16);
        const gate_in = try sub.allocTensor(&.{MAX_M}, .bfloat16);
        const w_gu = try sub.allocTensor(&.{ E_TEST, 2 * V_INTER, K_DIM / 2 }, .uint8);
        const ms_gu = try sub.allocTensor(&.{ E_TEST, 2 * V_INTER, K_DIM / 16 }, .uint8);
        const ws_gu = try sub.allocTensor(&.{ E_TEST, 2 * V_INTER, K_DIM / 256 }, .float32);
        const w_sgu = try sub.allocTensor(&.{ 2 * V_NS, K_DIM }, .int8);
        const ws_sgu = try sub.allocTensor(&.{ K_DIM / 256, 2 * V_NS }, .float32);
        const w_dn = try sub.allocTensor(&.{ E_TEST, H_DIM, @divExact(V_INTER, 2) }, .uint8);
        const ms_dn = try sub.allocTensor(&.{ E_TEST, H_DIM, @divExact(V_INTER, 16) }, .uint8);
        const ws_dn = try sub.allocTensor(&.{ E_TEST, H_DIM, @divExact(V_INTER, 256) }, .float32);
        const w_sdn = try sub.allocTensor(&.{ H_DIM, V_NS }, .int8);
        const ws_sdn = try sub.allocTensor(&.{ @divExact(V_NS, 256), H_DIM }, .float32);
        const sw_ref = try sub.allocTensor(&.{ACT_PER_ROW}, .float32);
        const act_ref = try sub.allocTensor(&.{ACT_PER_ROW}, .bfloat16);
        const out_ref = try sub.allocTensor(&.{ MAX_M, H_DIM }, .bfloat16);
        const sw_ver = try sub.allocTensor(&.{MAX_M * ACT_PER_ROW}, .float32);
        const act_ver = try sub.allocTensor(&.{MAX_M * ACT_PER_ROW}, .bfloat16);
        const out_ver = try sub.allocTensor(&.{ MAX_M, H_DIM }, .bfloat16);

        fillU8(w_gu.hostSlice(u8).?, 0xF910);
        fillU8(ms_gu.hostSlice(u8).?, 0xF911);
        fillF32(ws_gu.hostSlice(f32).?, 0xF912, 0.02);
        fillI8(w_sgu.hostSlice(i8).?, 0xF913);
        fillF32(ws_sgu.hostSlice(f32).?, 0xF914, 0.02);
        fillU8(w_dn.hostSlice(u8).?, 0xF915);
        fillU8(ms_dn.hostSlice(u8).?, 0xF916);
        fillF32(ws_dn.hostSlice(f32).?, 0xF917, 0.02);
        fillI8(w_sdn.hostSlice(i8).?, 0xF918);
        fillF32(ws_sdn.hostSlice(f32).?, 0xF919, 0.02);
        fillBf16(x_in.hostSlice(u16).?, 0xF920, 0.5);
        fillBf16(r_logits.hostSlice(u16).?, 0xF921, 2.0);
        fillBf16(gate_in.hostSlice(u16).?, 0xF922, 1.0);

        // Build exact M=1 unfused reference across all MAX_M rows.
        for (0..@as(usize, @intCast(MAX_M))) |row| {
            const r_u32: u32 = @intCast(row);
            const x_row = try x_in.sliceDim0(r_u32, 1);
            const rl_row = try r_logits.sliceDim0(r_u32, 1);
            const ind_row = try inds_ref.sliceDim0(r_u32 * TOPK, TOPK);
            const sc_row = try scores_ref.sliceDim0(r_u32 * TOPK, TOPK);
            const g_row = try gate_in.sliceDim0(r_u32, 1);
            const o_row = try out_ref.sliceDim0(r_u32, 1);
            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            _ = try moe_u.encodeMoeUnifiedDecodeS1FusedRouter(ctx.dev, &pc, &enc, .{
                .pack = .hint4v2_s16d16,
                .k_dim = K_DIM,
                .inter = @intCast(V_INTER),
                .ns = @intCast(V_NS),
                .e_dim = E_TEST,
                .x_in = x_row,
                .r_logits = rl_row,
                .inds = ind_row,
                .scores = sc_row,
                .w_q = w_gu,
                .w_ms = ms_gu,
                .w_s = ws_gu,
                .w_sgu = w_sgu,
                .ws_sgu = ws_sgu,
                .sw_scratch_f32 = sw_ref,
                .act_out = act_ref,
            });
            enc.memoryBarrierBuffers();
            _ = try moe_u.encodeMoeUnifiedDecodeS2(ctx.dev, &pc, &enc, .{
                .pack = .hint4v2_s16d16,
                .h_dim = H_DIM,
                .inter = @intCast(V_INTER),
                .ns = @intCast(V_NS),
                .e_dim = E_TEST,
                .act_in = act_ref,
                .inds = ind_row,
                .scores = sc_row,
                .gate = g_row,
                .w_q = w_dn,
                .w_ms = ms_dn,
                .w_s = ws_dn,
                .w_sdn = w_sdn,
                .ws_sdn = ws_sdn,
                .out = o_row,
            });
            enc.end();
            _ = try cb.commitAndWait();
        }

        for ([_]u32{ 2, 3, 4, 5, 8 }) |m_rows| {
            const want_fused = (m_rows <= moe_u.FUSED_MID_S2_MAX_M);
            for ([_]bool{ true, false }) |use_router| {
                @memset(act_ver.hostSlice(u16).?, 0xDEDE);
                @memset(out_ver.hostSlice(u16).?, 0x5A5A);
                if (!use_router) {
                    @memcpy(inds_ver.hostSlice(u32).?[0 .. m_rows * TOPK], inds_ref.hostSlice(u32).?[0 .. m_rows * TOPK]);
                    @memcpy(scores_ver.hostSlice(u16).?[0 .. m_rows * TOPK], scores_ref.hostSlice(u16).?[0 .. m_rows * TOPK]);
                }
                var cb = try ctx.beginCommandBuffer(true);
                var enc = try cb.beginCompute();
                const res = try moe_u.encodeMoeUnifiedVerify(ctx.dev, &pc, &enc, .{
                    .pack = .hint4v2_s16d16,
                    .m_rows = m_rows,
                    .k_dim = K_DIM,
                    .h_dim = H_DIM,
                    .inter = @intCast(V_INTER),
                    .ns = @intCast(V_NS),
                    .e_dim = E_TEST,
                    .x_in = x_in,
                    .r_logits = if (use_router) r_logits else null,
                    .inds = inds_ver,
                    .scores = scores_ver,
                    .gate = gate_in,
                    .w_gu_q = w_gu,
                    .w_gu_ms = ms_gu,
                    .w_gu_s = ws_gu,
                    .w_sgu = w_sgu,
                    .ws_sgu = ws_sgu,
                    .w_dn_q = w_dn,
                    .w_dn_ms = ms_dn,
                    .w_dn_s = ws_dn,
                    .w_sdn = w_sdn,
                    .ws_sdn = ws_sdn,
                    .sw_scratch_f32 = sw_ver,
                    .act_scratch = act_ver,
                    .out = out_ver,
                });
                enc.end();
                _ = try cb.commitAndWait();

                if (want_fused) {
                    try std.testing.expect(std.mem.indexOf(u8, res.graph_name, "decode_s2_mid_hint4v2_s16d16_bf16") != null);
                    try std.testing.expectEqual(moe_u_g.SMEM_DECODE_S2_MID_FUSED, res.metrics.static_tg_memory_bytes);
                    // Verify act_scratch was completely untouched on fused verify.
                    for (act_ver.hostSlice(u16).?[0 .. m_rows * @as(usize, @intCast(ACT_PER_ROW))]) |v| {
                        try std.testing.expectEqual(@as(u16, 0xDEDE), v);
                    }
                } else {
                    try std.testing.expect(std.mem.indexOf(u8, res.graph_name, "decode_s2_hint4v2_s16d16_bf16") != null);
                    try std.testing.expectEqual(moe_u_g.SMEM_DECODE_S2_HINT4V2, res.metrics.static_tg_memory_bytes);
                }
                try std.testing.expectEqualSlices(u32, inds_ref.hostSlice(u32).?[0 .. m_rows * TOPK], inds_ver.hostSlice(u32).?[0 .. m_rows * TOPK]);
                try std.testing.expectEqualSlices(u16, scores_ref.hostSlice(u16).?[0 .. m_rows * TOPK], scores_ver.hostSlice(u16).?[0 .. m_rows * TOPK]);
                try std.testing.expectEqual(
                    @as(usize, 0),
                    countDiffsU16(out_ref.hostSlice(u16).?[0 .. m_rows * H_DIM], out_ver.hostSlice(u16).?[0 .. m_rows * H_DIM], "s2_mid_fused_verify"),
                );
            }
        }

        // Single-owner scratch check (`verifyActScratchElemsForPack == 0` at M = 2..4):
        // both router and non-router branches accept `act_scratch = null` at M = 2 (0-ULP parity, rt_jit = 0),
        // and refuse `act_scratch = null` fail-closed at M = 5 (unfused) with InvalidShape.
        try std.testing.expectEqual(@as(u64, 0), moe_u.verifyActScratchElemsForPack(.hint4v2_s16d16, null, 2, @intCast(V_INTER), @intCast(V_NS)));
        for ([_]bool{ true, false }) |use_router| {
            @memset(out_ver.hostSlice(u16).?, 0x5A5A);
            if (!use_router) {
                @memcpy(inds_ver.hostSlice(u32).?[0 .. 2 * TOPK], inds_ref.hostSlice(u32).?[0 .. 2 * TOPK]);
                @memcpy(scores_ver.hostSlice(u16).?[0 .. 2 * TOPK], scores_ref.hostSlice(u16).?[0 .. 2 * TOPK]);
            }
            var cb_null = try ctx.beginCommandBuffer(true);
            var enc_null = try cb_null.beginCompute();
            const res_null = try moe_u.encodeMoeUnifiedVerify(ctx.dev, &pc, &enc_null, .{
                .pack = .hint4v2_s16d16,
                .m_rows = 2,
                .k_dim = K_DIM,
                .h_dim = H_DIM,
                .inter = @intCast(V_INTER),
                .ns = @intCast(V_NS),
                .e_dim = E_TEST,
                .x_in = x_in,
                .r_logits = if (use_router) r_logits else null,
                .inds = inds_ver,
                .scores = scores_ver,
                .gate = gate_in,
                .w_gu_q = w_gu,
                .w_gu_ms = ms_gu,
                .w_gu_s = ws_gu,
                .w_sgu = w_sgu,
                .ws_sgu = ws_sgu,
                .w_dn_q = w_dn,
                .w_dn_ms = ms_dn,
                .w_dn_s = ws_dn,
                .w_sdn = w_sdn,
                .ws_sdn = ws_sdn,
                .sw_scratch_f32 = sw_ver,
                .act_scratch = null,
                .out = out_ver,
            });
            enc_null.end();
            _ = try cb_null.commitAndWait();
            try std.testing.expect(std.mem.indexOf(u8, res_null.graph_name, "decode_s2_mid_hint4v2_s16d16_bf16") != null);
            try std.testing.expectEqual(
                @as(usize, 0),
                countDiffsU16(out_ref.hostSlice(u16).?[0 .. 2 * H_DIM], out_ver.hostSlice(u16).?[0 .. 2 * H_DIM], "s2_mid_fused_verify_null_act"),
            );

            var cb_m5 = try ctx.beginCommandBuffer(true);
            var enc_m5 = try cb_m5.beginCompute();
            try std.testing.expectError(error.InvalidShape, moe_u.encodeMoeUnifiedVerify(ctx.dev, &pc, &enc_m5, .{
                .pack = .hint4v2_s16d16,
                .m_rows = 5,
                .k_dim = K_DIM,
                .h_dim = H_DIM,
                .inter = @intCast(V_INTER),
                .ns = @intCast(V_NS),
                .e_dim = E_TEST,
                .x_in = x_in,
                .r_logits = if (use_router) r_logits else null,
                .inds = inds_ver,
                .scores = scores_ver,
                .gate = gate_in,
                .w_gu_q = w_gu,
                .w_gu_ms = ms_gu,
                .w_gu_s = ws_gu,
                .w_sgu = w_sgu,
                .ws_sgu = ws_sgu,
                .w_dn_q = w_dn,
                .w_dn_ms = ms_dn,
                .w_dn_s = ws_dn,
                .w_sdn = w_sdn,
                .ws_sdn = ws_sdn,
                .sw_scratch_f32 = sw_ver,
                .act_scratch = null,
                .out = out_ver,
            }));
            enc_m5.end();
            _ = try cb_m5.commitAndWait();
        }

        // INT8 shared weights have no selectors: a stray `ms_sdn` is refused at every row count, with Mid
        // inside S2 (`M = 2, 4`) and without (`M = 5`).
        const stray_ms_sdn = try sub.allocTensor(&.{ H_DIM, @divExact(V_NS, 16) }, .uint8);
        for ([_]u32{ 2, 4, 5 }) |m_rows| {
            for ([_]bool{ true, false }) |use_router| {
                var cb_ms = try ctx.beginCommandBuffer(true);
                var enc_ms = try cb_ms.beginCompute();
                try std.testing.expectError(error.InvalidShape, moe_u.encodeMoeUnifiedVerify(ctx.dev, &pc, &enc_ms, .{
                    .pack = .hint4v2_s16d16,
                    .m_rows = m_rows,
                    .k_dim = K_DIM,
                    .h_dim = H_DIM,
                    .inter = @intCast(V_INTER),
                    .ns = @intCast(V_NS),
                    .e_dim = E_TEST,
                    .x_in = x_in,
                    .r_logits = if (use_router) r_logits else null,
                    .inds = inds_ver,
                    .scores = scores_ver,
                    .gate = gate_in,
                    .w_gu_q = w_gu,
                    .w_gu_ms = ms_gu,
                    .w_gu_s = ws_gu,
                    .w_sgu = w_sgu,
                    .ws_sgu = ws_sgu,
                    .w_dn_q = w_dn,
                    .w_dn_ms = ms_dn,
                    .w_dn_s = ws_dn,
                    .w_sdn = w_sdn,
                    .ms_sdn = stray_ms_sdn,
                    .ws_sdn = ws_sdn,
                    .sw_scratch_f32 = sw_ver,
                    .act_scratch = act_ver,
                    .out = out_ver,
                }));
                enc_ms.end();
                _ = try cb_ms.commitAndWait();
            }
        }
        try std.testing.expectEqual(rt_after_prewarm, ctx.dev.runtimeCompileCount());
    }
}
