// SPDX-License-Identifier: Apache-2.0
//! GPU 0-ULP parity, Stock MLX 0.33.0 mRoPE (11/11/10) image-position, chunk-cut, and
//! `rt_jit == 0` prewarm gate for the 4 QSA prompt angle-table kernels (qwen4 #504 PR C):
//!   1. `qsa_attn_prefill_qkv_prep_quant_angles_bf16` (`encodeAttnPrefillQkvPrepQuantAngles`)
//!   2. `qsa_attn_prefill_qkv_prep_kv_angles_bf16`    (`encodeAttnPrefillQkvPrepKvBf16Angles`)
//!   3. `qsa_prep_idx_q_angles_bf16`                  (`encodePrepIdxQAngles`, `encodePrepIdxQAnglesFc`)
//!   4. `qsa_pool_k_prep_with_tail_angles_bf16`       (`encodePoolKPrepWithTailAngles`)

const std = @import("std");
const qs = @import("quicksilver");
const catalog = @import("quickgroup_catalog");
const turbonax_qsa = @import("turbonax_qsa");

const HQ: u32 = 16;
const HK: u32 = 2;
const HD: u32 = 256;
const IDX_HEADS: u32 = 4;
const IDX_DIM: u32 = 128;
const ROPE_DIM: u32 = 64;
const JOINED_STRIDE: u32 = 9856;
const ROPE_THETA: f32 = 10_000_000.0;
const EPS: f32 = 1e-6;

// Independent upstream PyPI `mlx==0.33.0` (`mx.fast.rope`, dims=64, traditional=False, base=1e7,
// scale=1.0, interleaved `mrope_section=[11, 11, 10]` -> `d % 3 == 0: T, 1: H, 2: W`) SHA-256
// goldens for the S=80 multimodal prompt (10 text + 6x8 image @ start=10 + 22 text @ saved=40).
const STOCK_MLX_0330_MROPE_S80_SHA256 =
    "29fd69e48a1f6226679eda40cad62d3d38f06eefd462f62cdf4c1af7d12926d8";
const STOCK_MLX_0330_MROPE_POOLK_20BLK_SHA256 =
    "6333bcaa6243acf205b0e8adf3180a6fbfbc9869372eaaad3591edb21a875072";

fn f32ToBf16Bits(x: f32) u16 {
    const u: u32 = @bitCast(x);
    if ((u & 0x7FFFFFFF) > 0x7F800000) return @truncate((u >> 16) | 0x0040);
    const lsb: u32 = (u >> 16) & 1;
    return @truncate((u +% (0x7fff +% lsb)) >> 16);
}

fn bf16BitsToF32(b: u16) f32 {
    return @bitCast(@as(u32, b) << 16);
}

fn fillBf16Prng(slice: []u16, seed: u64, scale: f32) void {
    var prng = std.Random.DefaultPrng.init(seed);
    const rand = prng.random();
    for (slice) |*v| {
        v.* = f32ToBf16Bits((rand.float(f32) * 2.0 - 1.0) * scale);
    }
}

fn expectBitsExactU16(label: []const u8, expected: []const u16, actual: []const u16) !void {
    try std.testing.expectEqual(expected.len, actual.len);
    var diffs: usize = 0;
    for (expected, actual, 0..) |e, a, i| {
        if (e != a) {
            if (diffs < 4) {
                std.debug.print("[{s}] u16 mismatch @{d}: exp=0x{x:0>4} ({d:.5}) got=0x{x:0>4} ({d:.5})\n", .{
                    label, i, e, bf16BitsToF32(e), a, bf16BitsToF32(a),
                });
            }
            diffs += 1;
        }
    }
    try std.testing.expectEqual(@as(usize, 0), diffs);
}

fn expectBitsExactI8(label: []const u8, expected: []const i8, actual: []const i8) !void {
    try std.testing.expectEqual(expected.len, actual.len);
    var diffs: usize = 0;
    for (expected, actual, 0..) |e, a, i| {
        if (e != a) {
            if (diffs < 4) {
                std.debug.print("[{s}] i8 mismatch @{d}: exp={d} got={d}\n", .{ label, i, e, a });
            }
            diffs += 1;
        }
    }
    try std.testing.expectEqual(@as(usize, 0), diffs);
}

fn expectBitsExactF32(label: []const u8, expected: []const f32, actual: []const f32) !void {
    try std.testing.expectEqual(expected.len, actual.len);
    var diffs: usize = 0;
    for (expected, actual, 0..) |e, a, i| {
        const eb: u32 = @bitCast(e);
        const ab: u32 = @bitCast(a);
        if (eb != ab) {
            if (diffs < 4) {
                std.debug.print("[{s}] f32 mismatch @{d}: exp=0x{x:0>8} ({d:.6}) got=0x{x:0>8} ({d:.6})\n", .{
                    label, i, eb, e, ab, a,
                });
            }
            diffs += 1;
        }
    }
    try std.testing.expectEqual(@as(usize, 0), diffs);
}

fn expectSha256Hex(label: []const u8, bytes: []const u8, want_hex: []const u8) !void {
    var digest: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(bytes, &digest, .{});
    const got_hex = std.fmt.bytesToHex(digest, .lower);
    if (!std.mem.eql(u8, &got_hex, want_hex)) {
        std.debug.print("[{s}] SHA-256 mismatch: want={s} got={s}\n", .{ label, want_hex, got_hex });
        return error.TestExpectedEqual;
    }
}

const PRECISE_TEXT_ANGLES_MSL =
    \\#include <metal_stdlib>
    \\using namespace metal;
    \\kernel void qs_test_precise_text_angles(
    \\    device float* out [[buffer(0)]],
    \\    const device uint* meta [[buffer(1)]],
    \\    uint2 gid [[thread_position_in_grid]]
    \\) {
    \\    const uint d = gid.x;
    \\    const uint t = gid.y;
    \\    const uint s = meta[0];
    \\    if (d >= 32u || t >= s) return;
    \\    const int offset = as_type<int>(meta[1]);
    \\    const float rope_theta = as_type<float>(meta[2]);
    \\    const float pos = float(offset + int(t));
    \\    const float log2_theta = metal::precise::log2(rope_theta);
    \\    const float inv_freq = metal::precise::exp2(-float(d) * (1.0f / 32.0f) * log2_theta);
    \\    const float ang = pos * inv_freq;
    \\    out[(size_t)t * 64ul + d] = metal::precise::cos(ang);
    \\    out[(size_t)t * 64ul + 32u + d] = metal::precise::sin(ang);
    \\}
;

fn compilePreciseAnglesPso(ctx: *qs.Context) !qs.Pipeline {
    return ctx.pipelines.getOrCompileBundle(ctx.dev, .{
        .fn_name_z = "qs_test_precise_text_angles",
        .msl_source = PRECISE_TEXT_ANGLES_MSL,
        .math_mode = .mlx_safe,
    });
}

/// Fills `[s, 64]` f32 `[cos(32), sin(32)]` on GPU using the exact `metal::precise::{log2,exp2,cos,sin}`
/// formula of 1D `QsaAttnPrefillQkvPrepQuantCore` and `QsaPrepIdxQCore`.
fn fillPreciseTextAnglesGpu(
    ctx: *qs.Context,
    arena: *qs.Arena,
    pso: qs.Pipeline,
    angles: qs.Tensor,
    s: u32,
    offset: i32,
    theta: f32,
) !void {
    const meta = try arena.allocTensor(&.{3}, .uint32);
    const ms = meta.hostSlice(u32).?;
    ms[0] = s;
    ms[1] = @bitCast(offset);
    ms[2] = @bitCast(theta);
    const tt = qs.op_contract.mintTestTicket();
    var cb = try ctx.beginCommandBuffer(true);
    var enc = try cb.beginCompute();
    try enc.bindPipeline(tt, pso);
    try enc.setTensor(angles, 0);
    try enc.setTensorReadOnly(meta, 1);
    const tg_y: u32 = @min(s, 8);
    try enc.launchThreads(tt, .{ 32, s, 1 }, .{ 32, tg_y, 1 });
    enc.end();
    _ = try cb.commitAndWait();
}

/// Computes `[n_pos, 64]` f32 `[cos(32), sin(32)]` on GPU using `qs_fus__ops_rope_mlx_f32`
/// (exact `metal::exp2` + `metal::fast::cos`/`sin` match with Stock MLX 0.33.0 `mx.fast.rope` and
/// 1D `QsaPoolKPrepWithTailCore`).
fn generateMlxRopeAnglesGpu(
    ctx: *qs.Context,
    arena: *qs.Arena,
    rope_f32_pso: qs.Pipeline,
    n_pos: u32,
    static_offset: u32,
    scale: f32,
) !qs.Tensor {
    const probe = try arena.allocTensor(&.{ 1, 1, @intCast(n_pos), @intCast(ROPE_DIM) }, .float32);
    const out = try arena.allocTensor(&.{ 1, 1, @intCast(n_pos), @intCast(ROPE_DIM) }, .float32);
    const ps = probe.hostSlice(f32).?;
    for (0..n_pos) |r| {
        @memset(ps[r * ROPE_DIM .. r * ROPE_DIM + 32], 1.0);
        @memset(ps[r * ROPE_DIM + 32 .. (r + 1) * ROPE_DIM], 0.0);
    }

    const inv_freq_scale_f64: f64 = -2.0 * std.math.log2(@as(f64, ROPE_THETA)) / @as(f64, @floatFromInt(ROPE_DIM));
    const inv_freq_scale: f32 = @floatCast(inv_freq_scale_f64);
    const inv_freq_scale_lo: f32 = @floatCast(inv_freq_scale_f64 - @as(f64, inv_freq_scale));
    const rope_p: catalog.metal_units.OpsRopeStaticParams = .{
        .b_dim = 1,
        .h_dim = 1,
        .s_dim = n_pos,
        .d_dim = ROPE_DIM,
        .dims = ROPE_DIM,
        .traditional = 0,
        .scale = scale,
        .inv_freq_scale = inv_freq_scale,
        .log2_base = std.math.log2(ROPE_THETA),
        .inv_freq_scale_lo = inv_freq_scale_lo,
        .x_sb_lo = n_pos * ROPE_DIM,
        .x_sb_hi = 0,
        .x_sh_lo = n_pos * ROPE_DIM,
        .x_sh_hi = 0,
        .x_ss_lo = ROPE_DIM,
        .x_ss_hi = 0,
        .static_offset = @intCast(static_offset),
    };
    const tt = qs.op_contract.mintTestTicket();
    var cb = try ctx.beginCommandBuffer(true);
    var enc = try cb.beginCompute();
    try enc.bindPipeline(tt, rope_f32_pso);
    try enc.setTensorReadOnly(probe, 0);
    try enc.setTensor(out, 1);
    try enc.setValue(catalog.metal_units.OpsRopeStaticParams, &rope_p, 2);
    const n_quads: u32 = ROPE_DIM / 4; // 16
    const tg_y: u32 = @min(n_pos, 256 / n_quads);
    try enc.launchThreads(tt, .{ n_quads, n_pos, 1 }, .{ n_quads, tg_y, 1 });
    enc.end();
    _ = try cb.commitAndWait();
    return try out.reshape(&.{ @intCast(n_pos), @intCast(ROPE_DIM) });
}

fn compileRopeF32Pso(ctx: *qs.Context) !qs.Pipeline {
    const rope_u = catalog.metal_units.getFusion("qs_fus__ops_rope_mlx_f32");
    return catalog.precompiled_catalog.compileUnit(
        &ctx.pipelines,
        ctx.dev,
        .msl,
        rope_u.source,
        "qs_fus__ops_rope_mlx_f32",
        rope_u.modes[0],
    );
}

fn compileRopeBf16Pso(ctx: *qs.Context) !qs.Pipeline {
    const rope_u = catalog.metal_units.getFusion("qs_fus__ops_rope_mlx_bf16");
    return catalog.precompiled_catalog.compileUnit(
        &ctx.pipelines,
        ctx.dev,
        .msl,
        rope_u.source,
        "qs_fus__ops_rope_mlx_bf16",
        rope_u.modes[0],
    );
}

/// Applies Stock MLX `qs_fus__ops_rope_mlx_bf16` to one `[1, n_heads, 1, head_dim]` BF16 slice
/// at scalar `offset = pos` (`dims = 64, traditional = 0, base = 1e7, scale = 1.0`).
fn encodeStockMlxRopeRowBf16(
    enc: *qs.Encoder,
    rope_bf16_pso: qs.Pipeline,
    x_row: qs.Tensor,
    y_row: qs.Tensor,
    n_heads: u32,
    head_dim: u32,
    pos: u32,
) !void {
    const inv_freq_scale_f64: f64 = -2.0 * std.math.log2(@as(f64, ROPE_THETA)) / @as(f64, @floatFromInt(ROPE_DIM));
    const inv_freq_scale: f32 = @floatCast(inv_freq_scale_f64);
    const inv_freq_scale_lo: f32 = @floatCast(inv_freq_scale_f64 - @as(f64, inv_freq_scale));
    const rope_p: catalog.metal_units.OpsRopeStaticParams = .{
        .b_dim = 1,
        .h_dim = n_heads,
        .s_dim = 1,
        .d_dim = head_dim,
        .dims = ROPE_DIM,
        .traditional = 0,
        .scale = 1.0,
        .inv_freq_scale = inv_freq_scale,
        .log2_base = std.math.log2(ROPE_THETA),
        .inv_freq_scale_lo = inv_freq_scale_lo,
        .x_sb_lo = n_heads * head_dim,
        .x_sb_hi = 0,
        .x_sh_lo = head_dim,
        .x_sh_hi = 0,
        .x_ss_lo = head_dim,
        .x_ss_hi = 0,
        .static_offset = @intCast(pos),
    };
    const tt = qs.op_contract.mintTestTicket();
    try enc.bindPipeline(tt, rope_bf16_pso);
    try enc.setTensorReadOnly(x_row, 0);
    try enc.setTensor(y_row, 1);
    try enc.setValue(catalog.metal_units.OpsRopeStaticParams, &rope_p, 2);
    const n_quads: u32 = head_dim / 4;
    const tg_z: u32 = @min(n_heads, 256 / n_quads);
    try enc.launchThreads(tt, .{ n_quads, 1, n_heads }, .{ n_quads, 1, tg_z });
}

fn countDiffsU16(a: []const u16, b: []const u16) usize {
    var n: usize = 0;
    for (a, b) |x, y| {
        if (x != y) n += 1;
    }
    return n;
}

fn countDiffsI8(a: []const i8, b: []const i8) usize {
    var n: usize = 0;
    for (a, b) |x, y| {
        if (x != y) n += 1;
    }
    return n;
}

// ── Test 1: Text positions 0-ULP bit-exact vs today's 4 kernels ──────────────

test "gpu-qsa-angles-parity: text positions 0-ULP vs 1D offset kernels" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();

    const rope_f32_pso = try compileRopeF32Pso(&ctx);
    const precise_ang_pso = try compilePreciseAnglesPso(&ctx);

    // 1A & 1B: QsaAttnPrefillQkvPrepQuantAngles & QsaAttnPrefillQkvPrepKvBf16Angles vs 1D kernels
    // Cover S >= 64 (direct 1:1 vs 1D) AND S < 64 (1, 17, 33, 63 verified against first S rows of S=64 1D).
    const qkv_cases = [_]struct { s: u32, joined: bool, offset: i32, kv_write_off: u32 }{
        .{ .s = 64, .joined = true, .offset = 0, .kv_write_off = 19 },
        .{ .s = 65, .joined = true, .offset = 17, .kv_write_off = 7 },
        .{ .s = 128, .joined = false, .offset = 17724, .kv_write_off = 0 },
        .{ .s = 257, .joined = true, .offset = 513, .kv_write_off = 31 },
        .{ .s = 1, .joined = true, .offset = 17, .kv_write_off = 5 },
        .{ .s = 17, .joined = false, .offset = 0, .kv_write_off = 3 },
        .{ .s = 33, .joined = true, .offset = 1024, .kv_write_off = 11 },
        .{ .s = 63, .joined = true, .offset = 17724, .kv_write_off = 0 },
    };

    for (qkv_cases, 0..) |tc, ci| {
        var arena = try ctx.createArena(64 * 1024 * 1024);
        defer arena.deinit();

        const s_ref: u32 = @max(tc.s, turbonax_qsa.attn_prefill_qkv_prep.MIN_SEQ_LEN);
        const kv_cap: u32 = tc.kv_write_off + s_ref + 16;
        const q_s1: u32 = if (tc.joined) JOINED_STRIDE else HQ * 512;
        const k_s1: u32 = if (tc.joined) JOINED_STRIDE else HK * HD;
        const v_s1: u32 = if (tc.joined) JOINED_STRIDE else HK * HD;
        const k_col_off: u32 = if (tc.joined) 8192 else 0;
        const v_col_off: u32 = if (tc.joined) 8704 else 0;

        const q_proj_ref = try arena.allocTensor(&.{ @intCast(s_ref), @intCast(q_s1) }, .bfloat16);
        const k_proj_ref = if (tc.joined) q_proj_ref else try arena.allocTensor(&.{ @intCast(s_ref), @intCast(k_s1) }, .bfloat16);
        const v_proj_ref = if (tc.joined) q_proj_ref else try arena.allocTensor(&.{ @intCast(s_ref), @intCast(v_s1) }, .bfloat16);
        fillBf16Prng(q_proj_ref.hostSlice(u16).?, 0x1001 + ci * 97, 2.0);
        if (!tc.joined) {
            fillBf16Prng(k_proj_ref.hostSlice(u16).?, 0x2002 + ci * 97, 2.0);
            fillBf16Prng(v_proj_ref.hostSlice(u16).?, 0x3003 + ci * 97, 2.0);
        }

        const q_proj = try arena.allocTensor(&.{ @intCast(tc.s), @intCast(q_s1) }, .bfloat16);
        const k_proj = if (tc.joined) q_proj else try arena.allocTensor(&.{ @intCast(tc.s), @intCast(k_s1) }, .bfloat16);
        const v_proj = if (tc.joined) q_proj else try arena.allocTensor(&.{ @intCast(tc.s), @intCast(v_s1) }, .bfloat16);
        @memcpy(q_proj.hostSlice(u16).?, q_proj_ref.hostSlice(u16).?[0 .. tc.s * q_s1]);
        if (!tc.joined) {
            @memcpy(k_proj.hostSlice(u16).?, k_proj_ref.hostSlice(u16).?[0 .. tc.s * k_s1]);
            @memcpy(v_proj.hostSlice(u16).?, v_proj_ref.hostSlice(u16).?[0 .. tc.s * v_s1]);
        }

        const q_norm = try arena.allocTensor(&.{@intCast(HD)}, .bfloat16);
        const k_norm = try arena.allocTensor(&.{@intCast(HD)}, .bfloat16);
        fillBf16Prng(q_norm.hostSlice(u16).?, 0x4004 + ci, 1.0);
        fillBf16Prng(k_norm.hostSlice(u16).?, 0x5005 + ci, 1.0);

        const angles = try arena.allocTensor(&.{ @intCast(tc.s), @intCast(ROPE_DIM) }, .float32);
        try fillPreciseTextAnglesGpu(&ctx, &arena, precise_ang_pso, angles, tc.s, tc.offset, ROPE_THETA);

        // Outputs for Quant 1D vs Angles
        const q_q_ref = try arena.allocTensor(&.{ 1, @intCast(HQ), @intCast(s_ref), @intCast(HD) }, .int8);
        const q_s_ref = try arena.allocTensor(&.{@intCast(HQ * s_ref)}, .float32);
        const ok_q_ref = try arena.allocTensor(&.{ 1, @intCast(HK), @intCast(kv_cap), @intCast(HD) }, .bfloat16);
        const ov_q_ref = try arena.allocTensor(&.{ 1, @intCast(HK), @intCast(kv_cap), @intCast(HD) }, .bfloat16);
        @memset(ok_q_ref.hostSlice(u16).?, 0xCAFE);
        @memset(ov_q_ref.hostSlice(u16).?, 0xCAFE);

        const q_q_ang = try arena.allocTensor(&.{ 1, @intCast(HQ), @intCast(tc.s), @intCast(HD) }, .int8);
        const q_s_ang = try arena.allocTensor(&.{@intCast(HQ * tc.s)}, .float32);
        const ok_q_ang = try arena.allocTensor(&.{ 1, @intCast(HK), @intCast(kv_cap), @intCast(HD) }, .bfloat16);
        const ov_q_ang = try arena.allocTensor(&.{ 1, @intCast(HK), @intCast(kv_cap), @intCast(HD) }, .bfloat16);
        @memset(ok_q_ang.hostSlice(u16).?, 0xCAFE);
        @memset(ov_q_ang.hostSlice(u16).?, 0xCAFE);

        // Outputs for BF16 1D vs Angles
        const oq_ref = try arena.allocTensor(&.{ 1, @intCast(HQ), @intCast(s_ref), @intCast(HD) }, .bfloat16);
        const ok_b_ref = try arena.allocTensor(&.{ 1, @intCast(HK), @intCast(kv_cap), @intCast(HD) }, .bfloat16);
        const ov_b_ref = try arena.allocTensor(&.{ 1, @intCast(HK), @intCast(kv_cap), @intCast(HD) }, .bfloat16);
        @memset(ok_b_ref.hostSlice(u16).?, 0xCAFE);
        @memset(ov_b_ref.hostSlice(u16).?, 0xCAFE);

        const oq_ang = try arena.allocTensor(&.{ 1, @intCast(HQ), @intCast(tc.s), @intCast(HD) }, .bfloat16);
        const ok_b_ang = try arena.allocTensor(&.{ 1, @intCast(HK), @intCast(kv_cap), @intCast(HD) }, .bfloat16);
        const ov_b_ang = try arena.allocTensor(&.{ 1, @intCast(HK), @intCast(kv_cap), @intCast(HD) }, .bfloat16);
        @memset(ok_b_ang.hostSlice(u16).?, 0xCAFE);
        @memset(ov_b_ang.hostSlice(u16).?, 0xCAFE);

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        _ = try turbonax_qsa.encodeAttnPrefillQkvPrepQuant(ctx.dev, &ctx.pipelines, &enc, .{
            .q_proj = q_proj_ref,
            .k_proj = k_proj_ref,
            .v_proj = v_proj_ref,
            .q_norm = q_norm,
            .k_norm = k_norm,
            .q_q = q_q_ref,
            .q_s = q_s_ref,
            .ok = ok_q_ref,
            .ov = ov_q_ref,
            .offset = tc.offset,
            .rope_theta = ROPE_THETA,
            .eps = EPS,
            .k_col_off = k_col_off,
            .v_col_off = v_col_off,
            .kv_write_off = tc.kv_write_off,
        });
        _ = try turbonax_qsa.encodeAttnPrefillQkvPrepQuantAngles(ctx.dev, &ctx.pipelines, &enc, .{
            .q_proj = q_proj,
            .k_proj = k_proj,
            .v_proj = v_proj,
            .q_norm = q_norm,
            .k_norm = k_norm,
            .angles = angles,
            .q_q = q_q_ang,
            .q_s = q_s_ang,
            .ok = ok_q_ang,
            .ov = ov_q_ang,
            .eps = EPS,
            .k_col_off = k_col_off,
            .v_col_off = v_col_off,
            .kv_write_off = tc.kv_write_off,
        });
        _ = try turbonax_qsa.encodeAttnPrefillQkvPrepKvBf16(ctx.dev, &ctx.pipelines, &enc, .{
            .q_proj = q_proj_ref,
            .k_proj = k_proj_ref,
            .v_proj = v_proj_ref,
            .q_norm = q_norm,
            .k_norm = k_norm,
            .oq = oq_ref,
            .ok = ok_b_ref,
            .ov = ov_b_ref,
            .offset = tc.offset,
            .rope_theta = ROPE_THETA,
            .eps = EPS,
            .k_col_off = k_col_off,
            .v_col_off = v_col_off,
            .kv_write_off = tc.kv_write_off,
        });
        _ = try turbonax_qsa.encodeAttnPrefillQkvPrepKvBf16Angles(ctx.dev, &ctx.pipelines, &enc, .{
            .q_proj = q_proj,
            .k_proj = k_proj,
            .v_proj = v_proj,
            .q_norm = q_norm,
            .k_norm = k_norm,
            .angles = angles,
            .oq = oq_ang,
            .ok = ok_b_ang,
            .ov = ov_b_ang,
            .eps = EPS,
            .k_col_off = k_col_off,
            .v_col_off = v_col_off,
            .kv_write_off = tc.kv_write_off,
        });
        enc.end();
        _ = try cb.commitAndWait();

        // Verify per-head slices `[0..tc.s)` match 0-ULP!
        for (0..HQ) |h| {
            const ref_row0 = h * s_ref;
            const ang_row0 = h * tc.s;
            try expectBitsExactI8(
                "qkv_quant_angles.q_q",
                q_q_ref.hostSlice(i8).?[ref_row0 * HD .. (ref_row0 + tc.s) * HD],
                q_q_ang.hostSlice(i8).?[ang_row0 * HD .. (ang_row0 + tc.s) * HD],
            );
            try expectBitsExactF32(
                "qkv_quant_angles.q_s",
                q_s_ref.hostSlice(f32).?[ref_row0 .. ref_row0 + tc.s],
                q_s_ang.hostSlice(f32).?[ang_row0 .. ang_row0 + tc.s],
            );
            try expectBitsExactU16(
                "qkv_bf16_angles.oq",
                oq_ref.hostSlice(u16).?[ref_row0 * HD .. (ref_row0 + tc.s) * HD],
                oq_ang.hostSlice(u16).?[ang_row0 * HD .. (ang_row0 + tc.s) * HD],
            );
        }
        // Verify written KV slice matches 0-ULP and untouched canary outside `[kv_write_off .. kv_write_off + S)` stays 0xCAFE!
        for (0..HK) |hk| {
            const base_hk = hk * kv_cap;
            const w0 = base_hk + tc.kv_write_off;
            const w1 = w0 + tc.s;
            try expectBitsExactU16("qkv_quant_angles.ok", ok_q_ref.hostSlice(u16).?[w0 * HD .. w1 * HD], ok_q_ang.hostSlice(u16).?[w0 * HD .. w1 * HD]);
            try expectBitsExactU16("qkv_quant_angles.ov", ov_q_ref.hostSlice(u16).?[w0 * HD .. w1 * HD], ov_q_ang.hostSlice(u16).?[w0 * HD .. w1 * HD]);
            try expectBitsExactU16("qkv_bf16_angles.ok", ok_b_ref.hostSlice(u16).?[w0 * HD .. w1 * HD], ok_b_ang.hostSlice(u16).?[w0 * HD .. w1 * HD]);
            try expectBitsExactU16("qkv_bf16_angles.ov", ov_b_ref.hostSlice(u16).?[w0 * HD .. w1 * HD], ov_b_ang.hostSlice(u16).?[w0 * HD .. w1 * HD]);
            for (ok_q_ang.hostSlice(u16).?[base_hk * HD .. w0 * HD]) |v| try std.testing.expectEqual(@as(u16, 0xCAFE), v);
            for (ok_q_ang.hostSlice(u16).?[w1 * HD .. (base_hk + kv_cap) * HD]) |v| try std.testing.expectEqual(@as(u16, 0xCAFE), v);
            for (ok_b_ang.hostSlice(u16).?[base_hk * HD .. w0 * HD]) |v| try std.testing.expectEqual(@as(u16, 0xCAFE), v);
            for (ok_b_ang.hostSlice(u16).?[w1 * HD .. (base_hk + kv_cap) * HD]) |v| try std.testing.expectEqual(@as(u16, 0xCAFE), v);
        }
    }

    // 1C: QsaPrepIdxQAngles & QsaPrepIdxQAnglesFc vs encodePrepIdxQ
    for ([_]struct { n_q: u32, c: u32, offset: i32 }{
        .{ .n_q = 1, .c = 640, .offset = 0 },
        .{ .n_q = 17, .c = 640, .offset = 17 },
        .{ .n_q = 64, .c = JOINED_STRIDE, .offset = 17724 },
        .{ .n_q = 129, .c = JOINED_STRIDE, .offset = 513 },
    }, 0..) |tc, ci| {
        var arena = try ctx.createArena(16 * 1024 * 1024);
        defer arena.deinit();

        const qk = try arena.allocTensor(&.{ 1, @intCast(tc.n_q), @intCast(tc.c) }, .bfloat16);
        const q_norm = try arena.allocTensor(&.{@intCast(IDX_DIM)}, .bfloat16);
        const pos = try arena.allocTensor(&.{1}, .int32);
        const angles = try arena.allocTensor(&.{ @intCast(tc.n_q), @intCast(ROPE_DIM) }, .float32);
        const out_ref = try arena.allocTensor(&.{ 1, @intCast(IDX_HEADS), @intCast(tc.n_q), @intCast(IDX_DIM) }, .bfloat16);
        const out_ang = try arena.allocTensor(&.{ 1, @intCast(IDX_HEADS), @intCast(tc.n_q), @intCast(IDX_DIM) }, .bfloat16);
        const out_fc = try arena.allocTensor(&.{ 1, @intCast(IDX_HEADS), @intCast(tc.n_q), @intCast(IDX_DIM) }, .bfloat16);

        fillBf16Prng(qk.hostSlice(u16).?, 0x6006 + ci * 31, 2.0);
        fillBf16Prng(q_norm.hostSlice(u16).?, 0x7007 + ci, 1.0);
        pos.hostSlice(i32).?[0] = 0;
        try fillPreciseTextAnglesGpu(&ctx, &arena, precise_ang_pso, angles, tc.n_q, tc.offset, ROPE_THETA);

        _ = try turbonax_qsa.prewarmPrepIdxQAnglesFc(ctx.dev, &ctx.pipelines, tc.c, 1);

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        _ = try turbonax_qsa.encodePrepIdxQ(ctx.dev, &ctx.pipelines, &enc, .{
            .qk = qk,
            .q_norm = q_norm,
            .pos = pos,
            .out = out_ref,
            .rope_dims = ROPE_DIM,
            .rope_theta = ROPE_THETA,
            .eps = EPS,
            .use_offset = true,
            .offset = tc.offset,
        });
        _ = try turbonax_qsa.encodePrepIdxQAngles(ctx.dev, &ctx.pipelines, &enc, .{
            .qk = qk,
            .q_norm = q_norm,
            .angles = angles,
            .out = out_ang,
            .eps = EPS,
        });
        _ = try turbonax_qsa.encodePrepIdxQAnglesFc(ctx.dev, &ctx.pipelines, &enc, .{
            .qk = qk,
            .q_norm = q_norm,
            .angles = angles,
            .out = out_fc,
            .eps = EPS,
        });
        enc.end();
        _ = try cb.commitAndWait();

        try expectBitsExactU16("prep_idx_q_angles", out_ref.hostSlice(u16).?, out_ang.hostSlice(u16).?);
        try expectBitsExactU16("prep_idx_q_angles_fc", out_ref.hostSlice(u16).?, out_fc.hostSlice(u16).?);
    }

    // 1D: QsaPoolKPrepWithTailAngles vs encodePoolKPrepWithTail
    const ratio: u32 = 4;
    for ([_]struct { t_len: u32, k_commit: u32, nb_cached: u32, rope_dims: u32 }{
        .{ .t_len = 0, .k_commit = 1, .nb_cached = 3, .rope_dims = 64 },
        .{ .t_len = 2, .k_commit = 1, .nb_cached = 3, .rope_dims = 64 },
        .{ .t_len = 3, .k_commit = 1, .nb_cached = 3, .rope_dims = 64 },
        .{ .t_len = 1, .k_commit = 65, .nb_cached = 0, .rope_dims = 64 },
        .{ .t_len = 2, .k_commit = 129, .nb_cached = 513, .rope_dims = 64 },
        .{ .t_len = 3, .k_commit = 131, .nb_cached = 17, .rope_dims = 64 },
        .{ .t_len = 0, .k_commit = 64, .nb_cached = 3, .rope_dims = 0 },
    }, 0..) |tc, ci| {
        var arena = try ctx.createArena(16 * 1024 * 1024);
        defer arena.deinit();

        const n_blocks: u32 = (tc.t_len + tc.k_commit) / ratio;
        const pool_cap: u32 = tc.nb_cached + n_blocks + 8;

        const raw_tail_ref = try arena.allocTensor(&.{ @intCast(ratio), @intCast(IDX_DIM) }, .bfloat16);
        const raw_tail_ang = try arena.allocTensor(&.{ @intCast(ratio), @intCast(IDX_DIM) }, .bfloat16);
        const k_raw = try arena.allocTensor(&.{ @intCast(tc.k_commit), @intCast(IDX_DIM) }, .bfloat16);
        const norm_w = try arena.allocTensor(&.{@intCast(IDX_DIM)}, .bfloat16);
        const k_pool_ref = try arena.allocTensor(&.{ @intCast(pool_cap), @intCast(IDX_DIM) }, .bfloat16);
        const k_pool_ang = try arena.allocTensor(&.{ @intCast(pool_cap), @intCast(IDX_DIM) }, .bfloat16);

        fillBf16Prng(raw_tail_ref.hostSlice(u16).?, 0x8008 + ci * 19, 1.5);
        @memcpy(raw_tail_ang.hostSlice(u16).?, raw_tail_ref.hostSlice(u16).?);
        fillBf16Prng(k_raw.hostSlice(u16).?, 0x9009 + ci * 29, 1.5);
        fillBf16Prng(norm_w.hostSlice(u16).?, 0xA00A + ci, 1.0);
        @memset(k_pool_ref.hostSlice(u16).?, 0xCAFE);
        @memset(k_pool_ang.hostSlice(u16).?, 0xCAFE);

        const ang_rows: u32 = @max(n_blocks, 1);
        const blk_angles = try generateMlxRopeAnglesGpu(&ctx, &arena, rope_f32_pso, ang_rows, tc.nb_cached, @floatFromInt(ratio));

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        _ = try turbonax_qsa.encodePoolKPrepWithTail(ctx.dev, &ctx.pipelines, &enc, .{
            .raw_tail = raw_tail_ref,
            .k_raw = k_raw,
            .norm_w = norm_w,
            .k_pool = k_pool_ref,
            .t_len = tc.t_len,
            .k_commit = tc.k_commit,
            .ratio = ratio,
            .nb_cached = tc.nb_cached,
            .rope_dims = tc.rope_dims,
            .pos_base = 0,
            .eps = EPS,
            .rope_theta = ROPE_THETA,
        });
        _ = try turbonax_qsa.encodePoolKPrepWithTailAngles(ctx.dev, &ctx.pipelines, &enc, .{
            .raw_tail = raw_tail_ang,
            .k_raw = k_raw,
            .norm_w = norm_w,
            .angles = blk_angles,
            .k_pool = k_pool_ang,
            .t_len = tc.t_len,
            .k_commit = tc.k_commit,
            .ratio = ratio,
            .nb_cached = tc.nb_cached,
            .rope_dims = tc.rope_dims,
            .eps = EPS,
        });
        enc.end();
        _ = try cb.commitAndWait();

        try expectBitsExactU16("pool_k_angles.k_pool", k_pool_ref.hostSlice(u16).?, k_pool_ang.hostSlice(u16).?);
        try expectBitsExactU16("pool_k_angles.raw_tail", raw_tail_ref.hostSlice(u16).?, raw_tail_ang.hostSlice(u16).?);
    }
}

// ── Test 2: Image positions (Stock MLX 0.33.0 mRoPE 11/11/10) + chunk cut ───

test "gpu-qsa-angles-parity: image mRoPE (11/11/10) 0-ULP vs Stock MLX 0.33.0 and chunk cut inside image" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();

    var arena = try ctx.createArena(64 * 1024 * 1024);
    defer arena.deinit();

    const rope_f32_pso = try compileRopeF32Pso(&ctx);
    const rope_bf16_pso = try compileRopeBf16Pso(&ctx);

    // Multimodal prompt S = 80 (>= 64):
    //   rows  0..9 : 10 text tokens  (T=H=W = 0..9)
    //   rows 10..57: 6x8 image       (start=10, T=10, H=10 + n/8, W=10 + n%8)
    //   rows 58..79: 22 text tokens  (saved = 48 - 8 = 40 -> T=H=W = row - 40 = 18..39)
    const S: u32 = 80;
    const RATIO: u32 = 4;
    const N_BLOCKS: u32 = S / RATIO; // 20
    var pos_thw: [S][3]u32 = undefined;
    for (0..S) |r| {
        const ru: u32 = @intCast(r);
        if (ru < 10) {
            pos_thw[r] = .{ ru, ru, ru };
        } else if (ru < 58) {
            const n = ru - 10;
            pos_thw[r] = .{ 10, 10 + n / 8, 10 + n % 8 };
        } else {
            const p = ru - 40;
            pos_thw[r] = .{ p, p, p };
        }
    }

    // Generate Stock MLX 0.33.0 1D angles for positions 0..39 on GPU, then assemble:
    //   - `mrope_angles [80, 64]`: interleaved `mrope_section = [11, 11, 10]` (`d % 3 == 0: T, 1: H, 2: W`)
    //   - `axis_angles[0..3]`    : pure T, pure H, pure W angle tables (each `[80, 64]`)
    //   - `text_angles [80, 64]` : 1D text positions `0..79` (for positive-control diff check)
    const base_ang_t = try generateMlxRopeAnglesGpu(&ctx, &arena, rope_f32_pso, 80, 0, 1.0);
    const base_sl = base_ang_t.hostSlice(f32).?;

    const mrope_angles = try arena.allocTensor(&.{ @intCast(S), @intCast(ROPE_DIM) }, .float32);
    const axis_angles = [3]qs.Tensor{
        try arena.allocTensor(&.{ @intCast(S), @intCast(ROPE_DIM) }, .float32),
        try arena.allocTensor(&.{ @intCast(S), @intCast(ROPE_DIM) }, .float32),
        try arena.allocTensor(&.{ @intCast(S), @intCast(ROPE_DIM) }, .float32),
    };
    const mrope_sl = mrope_angles.hostSlice(f32).?;
    for (0..S) |r| {
        for (0..3) |ax| {
            const p = pos_thw[r][ax];
            @memcpy(axis_angles[ax].hostSlice(f32).?[r * ROPE_DIM .. (r + 1) * ROPE_DIM], base_sl[p * ROPE_DIM .. (p + 1) * ROPE_DIM]);
        }
        for (0..32) |d| {
            const p = pos_thw[r][d % 3];
            mrope_sl[r * ROPE_DIM + d] = base_sl[p * ROPE_DIM + d];
            mrope_sl[r * ROPE_DIM + 32 + d] = base_sl[p * ROPE_DIM + 32 + d];
        }
    }
    try expectSha256Hex("stock_mlx_0330_mrope_s80_angles", std.mem.sliceAsBytes(mrope_sl), STOCK_MLX_0330_MROPE_S80_SHA256);

    // Per-block angles for QSA pool-K (first row of each 4-row block: 0, 4, 8, ..., 76)
    const blk_mrope_angles = try arena.allocTensor(&.{ @intCast(N_BLOCKS), @intCast(ROPE_DIM) }, .float32);
    const blk_axis_angles = [3]qs.Tensor{
        try arena.allocTensor(&.{ @intCast(N_BLOCKS), @intCast(ROPE_DIM) }, .float32),
        try arena.allocTensor(&.{ @intCast(N_BLOCKS), @intCast(ROPE_DIM) }, .float32),
        try arena.allocTensor(&.{ @intCast(N_BLOCKS), @intCast(ROPE_DIM) }, .float32),
    };
    const blk_mrope_sl = blk_mrope_angles.hostSlice(f32).?;
    for (0..N_BLOCKS) |b| {
        const first_row = b * RATIO;
        @memcpy(blk_mrope_sl[b * ROPE_DIM .. (b + 1) * ROPE_DIM], mrope_sl[first_row * ROPE_DIM .. (first_row + 1) * ROPE_DIM]);
        for (0..3) |ax| {
            @memcpy(
                blk_axis_angles[ax].hostSlice(f32).?[b * ROPE_DIM .. (b + 1) * ROPE_DIM],
                axis_angles[ax].hostSlice(f32).?[first_row * ROPE_DIM .. (first_row + 1) * ROPE_DIM],
            );
        }
    }
    try expectSha256Hex("stock_mlx_0330_mrope_poolk_20blk", std.mem.sliceAsBytes(blk_mrope_sl), STOCK_MLX_0330_MROPE_POOLK_20BLK_SHA256);

    // Allocate shared joined `qkvi [S, 9856]`, `q_norm`, `k_norm`, `idx_q_norm`, `idx_k_norm`.
    const qkvi = try arena.allocTensor(&.{ @intCast(S), @intCast(JOINED_STRIDE) }, .bfloat16);
    const q_norm = try arena.allocTensor(&.{@intCast(HD)}, .bfloat16);
    const k_norm = try arena.allocTensor(&.{@intCast(HD)}, .bfloat16);
    const idx_q_norm = try arena.allocTensor(&.{@intCast(IDX_DIM)}, .bfloat16);
    const idx_k_norm = try arena.allocTensor(&.{@intCast(IDX_DIM)}, .bfloat16);
    const k_raw = try arena.allocTensor(&.{ @intCast(S), @intCast(IDX_DIM) }, .bfloat16);
    fillBf16Prng(qkvi.hostSlice(u16).?, 0x50401, 2.0);
    fillBf16Prng(q_norm.hostSlice(u16).?, 0x50402, 1.0);
    fillBf16Prng(k_norm.hostSlice(u16).?, 0x50403, 1.0);
    fillBf16Prng(idx_q_norm.hostSlice(u16).?, 0x50404, 1.0);
    fillBf16Prng(idx_k_norm.hostSlice(u16).?, 0x50405, 1.0);
    fillBf16Prng(k_raw.hostSlice(u16).?, 0x50406, 1.5);

    // 1. Run QKV BF16 + QKV Quant + IdxQ + PoolK with `mrope_angles`, plus 3 pure-axis runs (T, H, W)
    //    and 1D text run (positive control).
    const oq_mrope = try arena.allocTensor(&.{ 1, @intCast(HQ), @intCast(S), @intCast(HD) }, .bfloat16);
    const ok_mrope = try arena.allocTensor(&.{ 1, @intCast(HK), @intCast(S), @intCast(HD) }, .bfloat16);
    const ov_mrope = try arena.allocTensor(&.{ 1, @intCast(HK), @intCast(S), @intCast(HD) }, .bfloat16);
    const qq_mrope = try arena.allocTensor(&.{ 1, @intCast(HQ), @intCast(S), @intCast(HD) }, .int8);
    const qs_mrope = try arena.allocTensor(&.{@intCast(HQ * S)}, .float32);
    const okq_mrope = try arena.allocTensor(&.{ 1, @intCast(HK), @intCast(S), @intCast(HD) }, .bfloat16);
    const ovq_mrope = try arena.allocTensor(&.{ 1, @intCast(HK), @intCast(S), @intCast(HD) }, .bfloat16);
    const idxq_mrope = try arena.allocTensor(&.{ 1, @intCast(IDX_HEADS), @intCast(S), @intCast(IDX_DIM) }, .bfloat16);
    const kpool_mrope = try arena.allocTensor(&.{ @intCast(N_BLOCKS), @intCast(IDX_DIM) }, .bfloat16);
    const tail_mrope = try arena.allocTensor(&.{ @intCast(RATIO), @intCast(IDX_DIM) }, .bfloat16);

    const oq_text = try arena.allocTensor(&.{ 1, @intCast(HQ), @intCast(S), @intCast(HD) }, .bfloat16);
    const ok_text = try arena.allocTensor(&.{ 1, @intCast(HK), @intCast(S), @intCast(HD) }, .bfloat16);
    const ov_text = try arena.allocTensor(&.{ 1, @intCast(HK), @intCast(S), @intCast(HD) }, .bfloat16);
    const qq_text = try arena.allocTensor(&.{ 1, @intCast(HQ), @intCast(S), @intCast(HD) }, .int8);
    const qs_text = try arena.allocTensor(&.{@intCast(HQ * S)}, .float32);
    const idxq_text = try arena.allocTensor(&.{ 1, @intCast(IDX_HEADS), @intCast(S), @intCast(IDX_DIM) }, .bfloat16);
    const kpool_text = try arena.allocTensor(&.{ @intCast(N_BLOCKS), @intCast(IDX_DIM) }, .bfloat16);
    const tail_text = try arena.allocTensor(&.{ @intCast(RATIO), @intCast(IDX_DIM) }, .bfloat16);

    var oq_ax: [3]qs.Tensor = undefined;
    var ok_ax: [3]qs.Tensor = undefined;
    var idxq_ax: [3]qs.Tensor = undefined;
    var kpool_ax: [3]qs.Tensor = undefined;
    for (0..3) |ax| {
        oq_ax[ax] = try arena.allocTensor(&.{ 1, @intCast(HQ), @intCast(S), @intCast(HD) }, .bfloat16);
        ok_ax[ax] = try arena.allocTensor(&.{ 1, @intCast(HK), @intCast(S), @intCast(HD) }, .bfloat16);
        idxq_ax[ax] = try arena.allocTensor(&.{ 1, @intCast(IDX_HEADS), @intCast(S), @intCast(IDX_DIM) }, .bfloat16);
        kpool_ax[ax] = try arena.allocTensor(&.{ @intCast(N_BLOCKS), @intCast(IDX_DIM) }, .bfloat16);
    }

    // Also run chunk-cut Pool-K inside the image:
    //   Chunk 1: rows 0..25 (k_commit=26, t_len=0 -> 6 blocks + 2 tail rows [24, 25] inside the image!)
    //   Chunk 2: rows 26..79 (k_commit=54, t_len=2 -> 14 blocks, block 0 uses row 24's [T, H, W] angle!)
    const kpool_cut = try arena.allocTensor(&.{ @intCast(N_BLOCKS), @intCast(IDX_DIM) }, .bfloat16);
    const tail_cut = try arena.allocTensor(&.{ @intCast(RATIO), @intCast(IDX_DIM) }, .bfloat16);
    @memset(kpool_cut.hostSlice(u16).?, 0xCAFE);
    const k_raw_c1 = try arena.allocTensor(&.{ 26, @intCast(IDX_DIM) }, .bfloat16);
    const k_raw_c2 = try arena.allocTensor(&.{ 54, @intCast(IDX_DIM) }, .bfloat16);
    @memcpy(k_raw_c1.hostSlice(u16).?, k_raw.hostSlice(u16).?[0 .. 26 * IDX_DIM]);
    @memcpy(k_raw_c2.hostSlice(u16).?, k_raw.hostSlice(u16).?[26 * IDX_DIM .. 80 * IDX_DIM]);
    const blk_ang_c1 = try arena.allocTensor(&.{ 6, @intCast(ROPE_DIM) }, .float32);
    const blk_ang_c2 = try arena.allocTensor(&.{ 14, @intCast(ROPE_DIM) }, .float32);
    @memcpy(blk_ang_c1.hostSlice(f32).?, blk_mrope_sl[0 .. 6 * ROPE_DIM]);
    @memcpy(blk_ang_c2.hostSlice(f32).?, blk_mrope_sl[6 * ROPE_DIM .. 20 * ROPE_DIM]);

    const qk_3d = try qkvi.reshape(&.{ 1, @intCast(S), @intCast(JOINED_STRIDE) });
    _ = try turbonax_qsa.prewarmPrepIdxQAnglesFc(ctx.dev, &ctx.pipelines, JOINED_STRIDE, 1);

    var cb = try ctx.beginCommandBuffer(true);
    var enc = try cb.beginCompute();

    // Multimodal mRoPE(11/11/10) runs for all 4 kernels:
    _ = try turbonax_qsa.encodeAttnPrefillQkvPrepKvBf16Angles(ctx.dev, &ctx.pipelines, &enc, .{
        .q_proj = qkvi,
        .k_proj = qkvi,
        .v_proj = qkvi,
        .q_norm = q_norm,
        .k_norm = k_norm,
        .angles = mrope_angles,
        .oq = oq_mrope,
        .ok = ok_mrope,
        .ov = ov_mrope,
        .eps = EPS,
        .k_col_off = 8192,
        .v_col_off = 8704,
    });
    _ = try turbonax_qsa.encodeAttnPrefillQkvPrepQuantAngles(ctx.dev, &ctx.pipelines, &enc, .{
        .q_proj = qkvi,
        .k_proj = qkvi,
        .v_proj = qkvi,
        .q_norm = q_norm,
        .k_norm = k_norm,
        .angles = mrope_angles,
        .q_q = qq_mrope,
        .q_s = qs_mrope,
        .ok = okq_mrope,
        .ov = ovq_mrope,
        .eps = EPS,
        .k_col_off = 8192,
        .v_col_off = 8704,
    });
    _ = try turbonax_qsa.encodePrepIdxQAnglesFc(ctx.dev, &ctx.pipelines, &enc, .{
        .qk = qk_3d,
        .q_norm = idx_q_norm,
        .angles = mrope_angles,
        .out = idxq_mrope,
        .eps = EPS,
    });
    _ = try turbonax_qsa.encodePoolKPrepWithTailAngles(ctx.dev, &ctx.pipelines, &enc, .{
        .raw_tail = tail_mrope,
        .k_raw = k_raw,
        .norm_w = idx_k_norm,
        .angles = blk_mrope_angles,
        .k_pool = kpool_mrope,
        .t_len = 0,
        .k_commit = S,
        .ratio = RATIO,
        .nb_cached = 0,
        .rope_dims = ROPE_DIM,
        .eps = EPS,
    });

    // Chunk-cut Pool-K inside the image (Chunk 1 -> barrier -> Chunk 2):
    _ = try turbonax_qsa.encodePoolKPrepWithTailAngles(ctx.dev, &ctx.pipelines, &enc, .{
        .raw_tail = tail_cut,
        .k_raw = k_raw_c1,
        .norm_w = idx_k_norm,
        .angles = blk_ang_c1,
        .k_pool = kpool_cut,
        .t_len = 0,
        .k_commit = 26,
        .ratio = RATIO,
        .nb_cached = 0,
        .rope_dims = ROPE_DIM,
        .eps = EPS,
    });
    enc.memoryBarrierBuffers();
    _ = try turbonax_qsa.encodePoolKPrepWithTailAngles(ctx.dev, &ctx.pipelines, &enc, .{
        .raw_tail = tail_cut,
        .k_raw = k_raw_c2,
        .norm_w = idx_k_norm,
        .angles = blk_ang_c2,
        .k_pool = kpool_cut,
        .t_len = 2,
        .k_commit = 54,
        .ratio = RATIO,
        .nb_cached = 6,
        .rope_dims = ROPE_DIM,
        .eps = EPS,
    });

    // 3 pure-axis runs (T, H, W) to verify every interleaved channel `d % 3` at 0 ULP:
    for (0..3) |ax| {
        const ov_tmp = try arena.allocTensor(&.{ 1, @intCast(HK), @intCast(S), @intCast(HD) }, .bfloat16);
        const tail_tmp = try arena.allocTensor(&.{ @intCast(RATIO), @intCast(IDX_DIM) }, .bfloat16);
        _ = try turbonax_qsa.encodeAttnPrefillQkvPrepKvBf16Angles(ctx.dev, &ctx.pipelines, &enc, .{
            .q_proj = qkvi,
            .k_proj = qkvi,
            .v_proj = qkvi,
            .q_norm = q_norm,
            .k_norm = k_norm,
            .angles = axis_angles[ax],
            .oq = oq_ax[ax],
            .ok = ok_ax[ax],
            .ov = ov_tmp,
            .eps = EPS,
            .k_col_off = 8192,
            .v_col_off = 8704,
        });
        _ = try turbonax_qsa.encodePrepIdxQAnglesFc(ctx.dev, &ctx.pipelines, &enc, .{
            .qk = qk_3d,
            .q_norm = idx_q_norm,
            .angles = axis_angles[ax],
            .out = idxq_ax[ax],
            .eps = EPS,
        });
        _ = try turbonax_qsa.encodePoolKPrepWithTailAngles(ctx.dev, &ctx.pipelines, &enc, .{
            .raw_tail = tail_tmp,
            .k_raw = k_raw,
            .norm_w = idx_k_norm,
            .angles = blk_axis_angles[ax],
            .k_pool = kpool_ax[ax],
            .t_len = 0,
            .k_commit = S,
            .ratio = RATIO,
            .nb_cached = 0,
            .rope_dims = ROPE_DIM,
            .eps = EPS,
        });
    }

    // 1D text-position positive control (using `base_ang_t` for 0..79):
    const blk_text_angles = try generateMlxRopeAnglesGpu(&ctx, &arena, rope_f32_pso, N_BLOCKS, 0, @floatFromInt(RATIO));
    _ = try turbonax_qsa.encodeAttnPrefillQkvPrepKvBf16Angles(ctx.dev, &ctx.pipelines, &enc, .{
        .q_proj = qkvi,
        .k_proj = qkvi,
        .v_proj = qkvi,
        .q_norm = q_norm,
        .k_norm = k_norm,
        .angles = base_ang_t,
        .oq = oq_text,
        .ok = ok_text,
        .ov = ov_text,
        .eps = EPS,
        .k_col_off = 8192,
        .v_col_off = 8704,
    });
    _ = try turbonax_qsa.encodeAttnPrefillQkvPrepQuantAngles(ctx.dev, &ctx.pipelines, &enc, .{
        .q_proj = qkvi,
        .k_proj = qkvi,
        .v_proj = qkvi,
        .q_norm = q_norm,
        .k_norm = k_norm,
        .angles = base_ang_t,
        .q_q = qq_text,
        .q_s = qs_text,
        .ok = try arena.allocTensor(&.{ 1, @intCast(HK), @intCast(S), @intCast(HD) }, .bfloat16),
        .ov = try arena.allocTensor(&.{ 1, @intCast(HK), @intCast(S), @intCast(HD) }, .bfloat16),
        .eps = EPS,
        .k_col_off = 8192,
        .v_col_off = 8704,
    });
    _ = try turbonax_qsa.encodePrepIdxQAnglesFc(ctx.dev, &ctx.pipelines, &enc, .{
        .qk = qk_3d,
        .q_norm = idx_q_norm,
        .angles = base_ang_t,
        .out = idxq_text,
        .eps = EPS,
    });
    _ = try turbonax_qsa.encodePoolKPrepWithTailAngles(ctx.dev, &ctx.pipelines, &enc, .{
        .raw_tail = tail_text,
        .k_raw = k_raw,
        .norm_w = idx_k_norm,
        .angles = blk_text_angles,
        .k_pool = kpool_text,
        .t_len = 0,
        .k_commit = S,
        .ratio = RATIO,
        .nb_cached = 0,
        .rope_dims = ROPE_DIM,
        .eps = EPS,
    });

    enc.end();
    _ = try cb.commitAndWait();

    // Verify 0-ULP exact interleaved mRoPE(11/11/10) across every channel of oq, ok, idx_q, k_pool:
    //   - `d in 0..31` and `d + 32`: must equal axis `d % 3` (T/H/W) bit-for-bit!
    //   - `d >= 64`: unrotated pass-through, must equal axis 0 bit-for-bit!
    const oq_m = oq_mrope.hostSlice(u16).?;
    for (0..HQ) |h| {
        for (0..S) |r| {
            const row_off = (h * S + r) * HD;
            for (0..HD) |d| {
                const ax: usize = if (d < 64) (d % 32) % 3 else 0;
                const want = oq_ax[ax].hostSlice(u16).?[row_off + d];
                const got = oq_m[row_off + d];
                try std.testing.expectEqual(want, got);
            }
        }
    }
    const ok_m = ok_mrope.hostSlice(u16).?;
    for (0..HK) |hk| {
        for (0..S) |r| {
            const row_off = (hk * S + r) * HD;
            for (0..HD) |d| {
                const ax: usize = if (d < 64) (d % 32) % 3 else 0;
                try std.testing.expectEqual(ok_ax[ax].hostSlice(u16).?[row_off + d], ok_m[row_off + d]);
            }
        }
    }
    // Quant kernel's ok/ov must match BF16 kernel's ok/ov 0-ULP, and q_q/q_s must match exact INT8 quant of oq_mrope!
    try expectBitsExactU16("mrope_quant.ok_vs_bf16", ok_m, okq_mrope.hostSlice(u16).?);
    try expectBitsExactU16("mrope_quant.ov_vs_bf16", ov_mrope.hostSlice(u16).?, ovq_mrope.hostSlice(u16).?);
    const qq_m = qq_mrope.hostSlice(i8).?;
    const qs_m = qs_mrope.hostSlice(f32).?;
    for (0..HQ * S) |row| {
        var amax: f32 = 0.0;
        for (0..HD) |d| {
            const v = @abs(bf16BitsToF32(oq_m[row * HD + d]));
            if (v > amax) amax = v;
        }
        const qsc: f32 = @max(amax, 1e-20) / 127.0;
        try std.testing.expectEqual(@as(u32, @bitCast(qsc)), @as(u32, @bitCast(qs_m[row])));
        for (0..HD) |d| {
            const v = bf16BitsToF32(oq_m[row * HD + d]);
            // Match Metal rint (round-to-nearest-even):
            const rne = blk: {
                const x = v / qsc;
                const fl = @floor(x);
                const frac = x - fl;
                if (frac > 0.5) break :blk fl + 1.0;
                if (frac < 0.5) break :blk fl;
                const fl_i: i64 = @intFromFloat(fl);
                break :blk if ((fl_i & 1) != 0) fl + 1.0 else fl;
            };
            const clamped: i8 = @intFromFloat(std.math.clamp(rne, -127.0, 127.0));
            try std.testing.expectEqual(clamped, qq_m[row * HD + d]);
        }
    }

    const idxq_m = idxq_mrope.hostSlice(u16).?;
    for (0..IDX_HEADS) |h| {
        for (0..S) |r| {
            const row_off = (h * S + r) * IDX_DIM;
            for (0..IDX_DIM) |d| {
                const ax: usize = if (d < 64) (d % 32) % 3 else 0;
                try std.testing.expectEqual(idxq_ax[ax].hostSlice(u16).?[row_off + d], idxq_m[row_off + d]);
            }
        }
    }

    const kpool_m = kpool_mrope.hostSlice(u16).?;
    for (0..N_BLOCKS) |b| {
        const row_off = b * IDX_DIM;
        for (0..IDX_DIM) |d| {
            const ax: usize = if (d < 64) (d % 32) % 3 else 0;
            try std.testing.expectEqual(kpool_ax[ax].hostSlice(u16).?[row_off + d], kpool_m[row_off + d]);
        }
    }

    // Verify chunk cut inside the image is 0-ULP bit-identical to single-pass 80-row Pool-K!
    try expectBitsExactU16("pool_k_mrope_chunk_cut", kpool_m, kpool_cut.hostSlice(u16).?);

    // Independent Stock MLX `qs_fus__ops_rope_mlx_bf16` cross-check (breaks any self-comparison):
    // Obtain unrotated post-norm vectors (identity angles: cos=1, sin=0 for Q/K/idxQ; rope_dims=0 for PoolK),
    // rotate representative image & post-image rows independently with Stock MLX `ops_rope_mlx_bf16` at
    // (T, H, W), merge channels by `d % 3` (`mrope_section = [11, 11, 10]`), and require 0-ULP exact match!
    const id_angles = try arena.allocTensor(&.{ @intCast(S), @intCast(ROPE_DIM) }, .float32);
    const id_sl = id_angles.hostSlice(f32).?;
    for (0..S) |r| {
        @memset(id_sl[r * ROPE_DIM .. r * ROPE_DIM + 32], 1.0);
        @memset(id_sl[r * ROPE_DIM + 32 .. (r + 1) * ROPE_DIM], 0.0);
    }
    const oq_norm = try arena.allocTensor(&.{ 1, @intCast(HQ), @intCast(S), @intCast(HD) }, .bfloat16);
    const ok_norm = try arena.allocTensor(&.{ 1, @intCast(HK), @intCast(S), @intCast(HD) }, .bfloat16);
    const ov_norm = try arena.allocTensor(&.{ 1, @intCast(HK), @intCast(S), @intCast(HD) }, .bfloat16);
    const idxq_norm = try arena.allocTensor(&.{ 1, @intCast(IDX_HEADS), @intCast(S), @intCast(IDX_DIM) }, .bfloat16);
    const kpool_norm = try arena.allocTensor(&.{ @intCast(N_BLOCKS), @intCast(IDX_DIM) }, .bfloat16);
    const tail_norm = try arena.allocTensor(&.{ @intCast(RATIO), @intCast(IDX_DIM) }, .bfloat16);
    {
        var cb_id = try ctx.beginCommandBuffer(true);
        var enc_id = try cb_id.beginCompute();
        _ = try turbonax_qsa.encodeAttnPrefillQkvPrepKvBf16Angles(ctx.dev, &ctx.pipelines, &enc_id, .{
            .q_proj = qkvi,
            .k_proj = qkvi,
            .v_proj = qkvi,
            .q_norm = q_norm,
            .k_norm = k_norm,
            .angles = id_angles,
            .oq = oq_norm,
            .ok = ok_norm,
            .ov = ov_norm,
            .eps = EPS,
            .k_col_off = 8192,
            .v_col_off = 8704,
        });
        _ = try turbonax_qsa.encodePrepIdxQAnglesFc(ctx.dev, &ctx.pipelines, &enc_id, .{
            .qk = qk_3d,
            .q_norm = idx_q_norm,
            .angles = id_angles,
            .out = idxq_norm,
            .eps = EPS,
        });
        _ = try turbonax_qsa.encodePoolKPrepWithTailAngles(ctx.dev, &ctx.pipelines, &enc_id, .{
            .raw_tail = tail_norm,
            .k_raw = k_raw,
            .norm_w = idx_k_norm,
            .angles = blk_mrope_angles,
            .k_pool = kpool_norm,
            .t_len = 0,
            .k_commit = S,
            .ratio = RATIO,
            .nb_cached = 0,
            .rope_dims = 0,
            .eps = EPS,
        });
        enc_id.end();
        _ = try cb_id.commitAndWait();
    }

    // Check 4 representative rows spanning pre-image text (row 4), distinct-(T,H,W) image rows (row 20: T=10,H=11,W=12;
    // row 56: T=10,H=15,W=16), and post-image text (row 76: T=H=W=36); all multiples of 4 so Pool-K block r/4 matches too!
    for ([_]u32{ 4, 20, 56, 76 }) |row| {
        const thw = pos_thw[row];
        const q_in = try arena.allocTensor(&.{ 1, @intCast(HQ), 1, @intCast(HD) }, .bfloat16);
        const k_in = try arena.allocTensor(&.{ 1, @intCast(HK), 1, @intCast(HD) }, .bfloat16);
        const iq_in = try arena.allocTensor(&.{ 1, @intCast(IDX_HEADS), 1, @intCast(IDX_DIM) }, .bfloat16);
        const pk_in = try arena.allocTensor(&.{ 1, 1, 1, @intCast(IDX_DIM) }, .bfloat16);
        for (0..HQ) |h| @memcpy(q_in.hostSlice(u16).?[h * HD .. (h + 1) * HD], oq_norm.hostSlice(u16).?[(h * S + row) * HD .. (h * S + row + 1) * HD]);
        for (0..HK) |hk| @memcpy(k_in.hostSlice(u16).?[hk * HD .. (hk + 1) * HD], ok_norm.hostSlice(u16).?[(hk * S + row) * HD .. (hk * S + row + 1) * HD]);
        for (0..IDX_HEADS) |h| @memcpy(iq_in.hostSlice(u16).?[h * IDX_DIM .. (h + 1) * IDX_DIM], idxq_norm.hostSlice(u16).?[(h * S + row) * IDX_DIM .. (h * S + row + 1) * IDX_DIM]);
        @memcpy(pk_in.hostSlice(u16).?, kpool_norm.hostSlice(u16).?[(row / RATIO) * IDX_DIM .. (row / RATIO + 1) * IDX_DIM]);

        var q_mlx: [3]qs.Tensor = undefined;
        var k_mlx: [3]qs.Tensor = undefined;
        var iq_mlx: [3]qs.Tensor = undefined;
        var pk_mlx: [3]qs.Tensor = undefined;
        var cb_r = try ctx.beginCommandBuffer(true);
        var enc_r = try cb_r.beginCompute();
        for (0..3) |ax| {
            q_mlx[ax] = try arena.allocTensor(&.{ 1, @intCast(HQ), 1, @intCast(HD) }, .bfloat16);
            k_mlx[ax] = try arena.allocTensor(&.{ 1, @intCast(HK), 1, @intCast(HD) }, .bfloat16);
            iq_mlx[ax] = try arena.allocTensor(&.{ 1, @intCast(IDX_HEADS), 1, @intCast(IDX_DIM) }, .bfloat16);
            pk_mlx[ax] = try arena.allocTensor(&.{ 1, 1, 1, @intCast(IDX_DIM) }, .bfloat16);
            try encodeStockMlxRopeRowBf16(&enc_r, rope_bf16_pso, q_in, q_mlx[ax], HQ, HD, thw[ax]);
            try encodeStockMlxRopeRowBf16(&enc_r, rope_bf16_pso, k_in, k_mlx[ax], HK, HD, thw[ax]);
            try encodeStockMlxRopeRowBf16(&enc_r, rope_bf16_pso, iq_in, iq_mlx[ax], IDX_HEADS, IDX_DIM, thw[ax]);
            try encodeStockMlxRopeRowBf16(&enc_r, rope_bf16_pso, pk_in, pk_mlx[ax], 1, IDX_DIM, thw[ax]);
        }
        enc_r.end();
        _ = try cb_r.commitAndWait();

        for (0..HQ) |h| {
            for (0..HD) |d| {
                const ax: usize = if (d < 64) (d % 32) % 3 else 0;
                try std.testing.expectEqual(q_mlx[ax].hostSlice(u16).?[h * HD + d], oq_m[(h * S + row) * HD + d]);
            }
        }
        for (0..HK) |hk| {
            for (0..HD) |d| {
                const ax: usize = if (d < 64) (d % 32) % 3 else 0;
                try std.testing.expectEqual(k_mlx[ax].hostSlice(u16).?[hk * HD + d], ok_m[(hk * S + row) * HD + d]);
            }
        }
        for (0..IDX_HEADS) |h| {
            for (0..IDX_DIM) |d| {
                const ax: usize = if (d < 64) (d % 32) % 3 else 0;
                try std.testing.expectEqual(iq_mlx[ax].hostSlice(u16).?[h * IDX_DIM + d], idxq_m[(h * S + row) * IDX_DIM + d]);
            }
        }
        for (0..IDX_DIM) |d| {
            const ax: usize = if (d < 64) (d % 32) % 3 else 0;
            try std.testing.expectEqual(pk_mlx[ax].hostSlice(u16).?[d], kpool_m[(row / RATIO) * IDX_DIM + d]);
        }
    }

    // Positive controls: pre-image rows 0..9 match 1D text 0-ULP, while image/post-image rows differ!
    for (0..HQ) |h| {
        const pre0 = (h * S) * HD;
        const pre1 = (h * S + 10) * HD;
        try expectBitsExactU16("mrope_pre_image_oq", oq_text.hostSlice(u16).?[pre0..pre1], oq_m[pre0..pre1]);
    }
    try std.testing.expect(countDiffsU16(oq_text.hostSlice(u16).?, oq_m) > 10_000);
    try std.testing.expect(countDiffsU16(ok_text.hostSlice(u16).?, ok_m) > 1_000);
    try std.testing.expect(countDiffsI8(qq_text.hostSlice(i8).?, qq_m) > 10_000);
    try std.testing.expect(countDiffsU16(idxq_text.hostSlice(u16).?, idxq_m) > 1_000);
    try std.testing.expect(countDiffsU16(kpool_text.hostSlice(u16).?, kpool_m) > 200);
}

// ── Test 3: FC prewarm rt_jit == 0 and unprewarmed fail-closed refusal ──────

test "gpu-qsa-angles-parity: FC prewarm rt_jit == 0 and unprewarmed refusal" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();

    var arena = try ctx.createArena(8 * 1024 * 1024);
    defer arena.deinit();

    _ = try turbonax_qsa.prewarmPrepIdxQAnglesFc(ctx.dev, &ctx.pipelines, JOINED_STRIDE, 1);
    const pso_pk64 = try turbonax_qsa.prewarmPoolKPrepWithTailAngles(ctx.dev, &ctx.pipelines, 4, 64);
    const pso_pk0 = try turbonax_qsa.prewarmPoolKPrepWithTailAngles(ctx.dev, &ctx.pipelines, 4, 0);
    _ = try ctx.pipelines.getOrCompileBundle(ctx.dev, turbonax_qsa.ATTN_PREFILL_QKV_PREP_ANGLES_BUNDLE);
    _ = try ctx.pipelines.getOrCompileBundle(ctx.dev, turbonax_qsa.ATTN_PREFILL_QKV_PREP_BF16_ANGLES_BUNDLE);
    const count_after_prewarm = ctx.pipelines.count();

    const qk = try arena.allocTensor(&.{ 1, 8, @intCast(JOINED_STRIDE) }, .bfloat16);
    const q_norm = try arena.allocTensor(&.{@intCast(IDX_DIM)}, .bfloat16);
    const ang8 = try arena.allocTensor(&.{ 8, @intCast(ROPE_DIM) }, .float32);
    const out_idx = try arena.allocTensor(&.{ 1, @intCast(IDX_HEADS), 8, @intCast(IDX_DIM) }, .bfloat16);
    const raw_tail = try arena.allocTensor(&.{ 4, @intCast(IDX_DIM) }, .bfloat16);
    const k_raw = try arena.allocTensor(&.{ 8, @intCast(IDX_DIM) }, .bfloat16);
    const k_pool = try arena.allocTensor(&.{ 4, @intCast(IDX_DIM) }, .bfloat16);
    const ang2 = try arena.allocTensor(&.{ 2, @intCast(ROPE_DIM) }, .float32);
    @memset(ang8.hostSlice(f32).?, 0.0);
    @memset(ang2.hostSlice(f32).?, 0.0);

    var cb = try ctx.beginCommandBuffer(true);
    var enc = try cb.beginCompute();
    _ = try turbonax_qsa.encodePrepIdxQAnglesFc(ctx.dev, &ctx.pipelines, &enc, .{
        .qk = qk,
        .q_norm = q_norm,
        .angles = ang8,
        .out = out_idx,
        .eps = EPS,
    });
    _ = try turbonax_qsa.encodePoolKPrepWithTailAnglesWithPso(&enc, pso_pk64, .{
        .raw_tail = raw_tail,
        .k_raw = k_raw,
        .norm_w = q_norm,
        .angles = ang2,
        .k_pool = k_pool,
        .t_len = 0,
        .k_commit = 8,
        .ratio = 4,
        .nb_cached = 0,
        .rope_dims = 64,
        .eps = EPS,
    });
    _ = try turbonax_qsa.encodePoolKPrepWithTailAnglesWithPso(&enc, pso_pk0, .{
        .raw_tail = raw_tail,
        .k_raw = k_raw,
        .norm_w = q_norm,
        .angles = ang2,
        .k_pool = k_pool,
        .t_len = 0,
        .k_commit = 8,
        .ratio = 4,
        .nb_cached = 0,
        .rope_dims = 0,
        .eps = EPS,
    });
    // Fail-closed: unprewarmed qk_s1 = 768 must refuse without compiling.
    const qk_unwarm = try arena.allocTensor(&.{ 1, 8, 768 }, .bfloat16);
    try std.testing.expectError(error.PipelineNotPrepared, turbonax_qsa.encodePrepIdxQAnglesFc(ctx.dev, &ctx.pipelines, &enc, .{
        .qk = qk_unwarm,
        .q_norm = q_norm,
        .angles = ang8,
        .out = out_idx,
        .eps = EPS,
    }));
    enc.end();
    _ = try cb.commitAndWait();

    try std.testing.expectEqual(count_after_prewarm, ctx.pipelines.count());
}
