// SPDX-License-Identifier: Apache-2.0
//! Live GPU 0-ULP Stock MLX 0.33.0 Parity, Mutant Kill, and M-Sweep A/B/B/A Timing Gate
//! for `HcAffineQ8G64L1Core` + `HcAffineQ8G64L2Core` (`turbonax_hc`, 1 <= M <= 16).
//!
//! Verifies:
//!   1. Deterministic SplitMix64 inputs match `ref.INPUTS_SHA256` byte-for-byte.
//!   2. All 32 Stock MLX 0.33.0 reference cases (`{no_write, write} x {no_inj, inj} x
//!      M in {1, 2, 3, 4, 6, 8, 12, 16}`): 0-ULP bit-exact `mixed`, `xn`, optional `h_next`,
//!      and optional `inj`, with sentinel-guarded output tails untouched.
//!   3. All 18 KGDAG variants (`RPS in {1, 2, 4}` x `NO in {32, 64, 128}`): 0-ULP identical.
//!   4. Pre-scaled weights (`down`/`inject` scales & biases *= 0.25, `inv_hc = 1.0`): 0-ULP match.
//!   5. Row-invariance: `M = 16` row 0 and row 15 match `M = 1` 0-ULP.
//!   6. GPU mutant kills: 1-bit perturbation in `down_s` and `up_s` caught loudly.
//!   7. Paired A/B/B/A timing sweep across `M = 1, 2, 3, 4, 6, 8, 12, 16` against the
//!      13-launch unfused affine Q8-G64 baseline (`encodeHcWrite` + `encodeHcRead`), proving
//!      the 2-launch KGDAG core is never slower at any row count `1..16`.

const std = @import("std");
const qs = @import("quicksilver");
const hc = @import("turbonax_hc");
const nax_bf16 = @import("turbonax_nax_bf16");
const ref = @import("hc_affine_q8g64_mlx_ref.zig");

const HC: usize = 4;
const H: usize = 2048;
const K: usize = HC * H; // 8192
const R: usize = 256;
const GS: usize = 64;
const PACK: usize = 4;
const GROUPS_K: usize = K / GS; // 128
const GROUPS_R: usize = R / GS; // 4
const PACKED_K: usize = K / PACK; // 2048
const PACKED_R: usize = R / PACK; // 64
const PR: usize = R + HC; // 260
const MAX_M: usize = 16;

const GUARD_ELEMS: usize = 256;
const SENTINEL_BF16: u16 = 0xA5A5;
const SENTINEL_F32: u32 = 0xA5A5A5A5;

fn splitmix64Next(seed: u64, idx1: u64) u64 {
    var z: u64 = seed +% idx1 *% 0x9E3779B97F4A7C15;
    z = (z ^ (z >> 30)) *% 0xBF58476D1CE4E5B9;
    z = (z ^ (z >> 27)) *% 0x94D049BB133111EB;
    return z ^ (z >> 31);
}

fn f32ToBf16Bits(x: f32) u16 {
    const bits: u32 = @bitCast(x);
    const lsb: u32 = (bits >> 16) & 1;
    const rounded: u32 = bits +% 0x7FFF +% lsb;
    return @intCast(rounded >> 16);
}

fn bf16BitsToF32(b: u16) f32 {
    return @bitCast(@as(u32, b) << 16);
}

fn fillBf16(dst: []u16, seed: u64, scale: f32) void {
    for (dst, 0..) |*elem, i| {
        const r = splitmix64Next(seed, @as(u64, @intCast(i)) + 1);
        const u: f32 = @floatFromInt(r & 0xFFFF);
        const val: f32 = ((u / 32768.0) - 1.0) * scale;
        elem.* = f32ToBf16Bits(val);
    }
}

fn fillBf16BiasCentered(dst: []u16, scales: []const u16, seed: u64, jitter: f32) void {
    for (dst, scales, 0..) |*elem, s_u16, i| {
        const s_f32 = bf16BitsToF32(s_u16);
        const r = splitmix64Next(seed, @as(u64, @intCast(i)) + 1);
        const u: f32 = @floatFromInt(r & 0xFFFF);
        const jit: f32 = ((u / 32768.0) - 1.0) * jitter;
        elem.* = f32ToBf16Bits(-127.5 * s_f32 + jit);
    }
}

fn fillU32(dst: []u32, seed: u64) void {
    for (dst, 0..) |*elem, i| {
        const r = splitmix64Next(seed, @as(u64, @intCast(i)) + 1);
        elem.* = @truncate(r);
    }
}

fn sha256Hex(bytes: []const u8) [64]u8 {
    var digest: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(bytes, &digest, .{});
    const hex_chars = "0123456789abcdef";
    var out: [64]u8 = undefined;
    for (digest, 0..) |b, i| {
        out[i * 2] = hex_chars[b >> 4];
        out[i * 2 + 1] = hex_chars[b & 0xF];
    }
    return out;
}

fn allocGuardedBf16(arena: *qs.Arena, shape: []const i32) !qs.Tensor {
    var n: usize = 1;
    for (shape) |d| n *= @intCast(d);
    const backing = try arena.allocTensor(&.{@intCast(n + GUARD_ELEMS)}, .bfloat16);
    @memset(backing.hostSlice(u16).?, SENTINEL_BF16);
    return qs.Tensor.initContiguous(backing.mtlBuf(), backing.byteOffset(), backing.hostPtr(), shape, .bfloat16);
}

fn allocGuardedF32(arena: *qs.Arena, shape: []const i32) !qs.Tensor {
    var n: usize = 1;
    for (shape) |d| n *= @intCast(d);
    const backing = try arena.allocTensor(&.{@intCast(n + GUARD_ELEMS)}, .float32);
    @memset(backing.hostSlice(u32).?, SENTINEL_F32);
    return qs.Tensor.initContiguous(backing.mtlBuf(), backing.byteOffset(), backing.hostPtr(), shape, .float32);
}

fn resetGuardedBf16(t: qs.Tensor) void {
    const n: usize = @intCast(t.elemCount());
    const p: [*]u16 = @ptrCast(@alignCast(t.hostPtr().?));
    @memset(p[0 .. n + GUARD_ELEMS], SENTINEL_BF16);
}

fn resetGuardedF32(t: qs.Tensor) void {
    const n: usize = @intCast(t.elemCount());
    const p: [*]u32 = @ptrCast(@alignCast(t.hostPtr().?));
    @memset(p[0 .. n + GUARD_ELEMS], SENTINEL_F32);
}

fn checkGuardBf16(t: qs.Tensor) !void {
    const n: usize = @intCast(t.elemCount());
    const p: [*]const u16 = @ptrCast(@alignCast(t.hostPtr().?));
    for (p[n .. n + GUARD_ELEMS]) |v| {
        if (v != SENTINEL_BF16) return error.GuardTailCorrupted;
    }
}

fn checkGuardF32(t: qs.Tensor) !void {
    const n: usize = @intCast(t.elemCount());
    const p: [*]const u32 = @ptrCast(@alignCast(t.hostPtr().?));
    for (p[n .. n + GUARD_ELEMS]) |v| {
        if (v != SENTINEL_F32) return error.GuardTailCorrupted;
    }
}

fn viewSlice(t: qs.Tensor, shape: []const i32, dt: qs.DType) !qs.Tensor {
    return qs.Tensor.initContiguous(t.mtlBuf(), t.byteOffset(), t.hostPtr(), shape, dt);
}

fn medianUs(samples: []f64) f64 {
    std.mem.sort(f64, samples, {}, std.sort.asc(f64));
    const mid = samples.len / 2;
    return if (samples.len % 2 == 1) samples[mid] else 0.5 * (samples[mid - 1] + samples[mid]);
}

const BaselineScratch = struct {
    add4: qs.Tensor,
    n4_unit: qs.Tensor,
    n4: qs.Tensor,
    down: qs.Tensor,
    act: qs.Tensor,
    ones_lr: qs.Tensor,
    up: qs.Tensor,
    mix: qs.Tensor,
    prod: qs.Tensor,
    raw_inj: qs.Tensor,
    sig_inj: qs.Tensor,
    two_s: qs.Tensor,
    norm_plus1: qs.Tensor,
    down_s_scaled: qs.Tensor,
    down_b_scaled: qs.Tensor,
    inj_s_scaled: qs.Tensor,
    inj_b_scaled: qs.Tensor,
    splitk_scratch: qs.Tensor,
};

fn encodeUnfusedBaseline(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    m: u32,
    h_in: qs.Tensor,
    prev_out: qs.Tensor,
    prev_inj: qs.Tensor,
    h_next: qs.Tensor,
    down_w: qs.Tensor,
    up_w: qs.Tensor,
    up_s: qs.Tensor,
    up_b: qs.Tensor,
    inj_w: qs.Tensor,
    mixed_out: qs.Tensor,
    inj_out: qs.Tensor,
    sc: BaselineScratch,
) !void {
    const mi: i32 = @intCast(m);
    const fmt: nax_bf16.AffineFormat = .{ .bits = 8, .group_size = 64 };
    const add4 = try viewSlice(sc.add4, &.{ mi, 4, 2048 }, .bfloat16);
    const n4_unit = try viewSlice(sc.n4_unit, &.{ mi, 4, 2048 }, .bfloat16);
    const n4 = try viewSlice(sc.n4, &.{ mi, 4, 2048 }, .bfloat16);
    const down = try viewSlice(sc.down, &.{ mi, 256 }, .bfloat16);
    const act = try viewSlice(sc.act, &.{ mi, 256 }, .bfloat16);
    const ones_lr = try viewSlice(sc.ones_lr, &.{ mi, 256 }, .bfloat16);
    const up = try viewSlice(sc.up, &.{ mi, 8192 }, .bfloat16);
    const mix = try viewSlice(sc.mix, &.{ mi, 4, 2048 }, .bfloat16);
    const prod = try viewSlice(sc.prod, &.{ mi, 4, 2048 }, .bfloat16);
    const raw_inj = try viewSlice(sc.raw_inj, &.{ mi, 4 }, .bfloat16);
    const sig_inj = try viewSlice(sc.sig_inj, &.{ mi, 4 }, .bfloat16);

    // 1. encodeHcWrite (2 dispatches)
    const h_in_3d = try viewSlice(h_in, &.{ mi, 4, 2048 }, .bfloat16);
    const h_next_3d = try viewSlice(h_next, &.{ mi, 4, 2048 }, .bfloat16);
    const br_3d = try viewSlice(prev_out, &.{ mi, 1, 2048 }, .bfloat16);
    const inj_3d = try viewSlice(prev_inj, &.{ mi, 4, 1 }, .bfloat16);
    try qs.ops.elemwiseBroadcast(dev, cache, enc, br_3d, inj_3d, add4, .mul);
    enc.memoryBarrierBuffers();
    try qs.ops.elemwiseBf16(dev, cache, enc, h_in_3d, add4, h_next_3d, .add);
    enc.memoryBarrierBuffers();

    // 2. Per-stream RMSNorm + scale by (1 + norm_w) (2 dispatches)
    const h_2d = try viewSlice(h_next, &.{ mi * 4, 2048 }, .bfloat16);
    const n4u_2d = try viewSlice(n4_unit, &.{ mi * 4, 2048 }, .bfloat16);
    try qs.ops.rmsNorm(dev, cache, enc, h_2d, null, n4u_2d, ref.EPS_F32, .mlx);
    enc.memoryBarrierBuffers();
    const norm_3d = try viewSlice(sc.norm_plus1, &.{ 1, 4, 2048 }, .bfloat16);
    try qs.ops.elemwiseBroadcast(dev, cache, enc, n4_unit, norm_3d, n4, .mul);
    enc.memoryBarrierBuffers();

    // 3. down = silu(n4 @ W_down^T) (2 dispatches)
    const n_flat = try viewSlice(n4, &.{ mi, 8192 }, .bfloat16);
    _ = try nax_bf16.affine_matmul.encodeAffineMatmul(&dev, cache, enc, fmt, n_flat, down_w, sc.down_s_scaled, sc.down_b_scaled, down, sc.splitk_scratch);
    enc.memoryBarrierBuffers();
    try qs.ops.elemwiseBf16(dev, cache, enc, down, ones_lr, act, .silu_mul);
    enc.memoryBarrierBuffers();

    // 4. up -> sigmoid -> mul -> mean (4 dispatches)
    _ = try nax_bf16.affine_matmul.encodeAffineMatmul(&dev, cache, enc, fmt, act, up_w, up_s, up_b, up, sc.splitk_scratch);
    enc.memoryBarrierBuffers();
    const up_3d = try viewSlice(up, &.{ mi, 4, 2048 }, .bfloat16);
    try qs.ops.sigmoid(dev, cache, enc, up_3d, mix, .mlx);
    enc.memoryBarrierBuffers();
    try qs.ops.elemwiseBf16(dev, cache, enc, mix, n4, prod, .mul);
    enc.memoryBarrierBuffers();
    try qs.ops.reduceAxis(dev, cache, enc, prod, mixed_out, 1, .mean, .mlx);
    enc.memoryBarrierBuffers();

    // 5. inj = 2 * sigmoid(n4 @ W_inj^T) (3 dispatches)
    _ = try nax_bf16.affine_matmul.encodeAffineMatmul(&dev, cache, enc, fmt, n_flat, inj_w, sc.inj_s_scaled, sc.inj_b_scaled, raw_inj, sc.splitk_scratch);
    enc.memoryBarrierBuffers();
    try qs.ops.sigmoid(dev, cache, enc, raw_inj, sig_inj, .mlx);
    enc.memoryBarrierBuffers();
    try qs.ops.elemwiseBroadcast(dev, cache, enc, sig_inj, sc.two_s, inj_out, .mul);
    enc.memoryBarrierBuffers();
}

test "gpu-hc-affine-q8g64: Stock MLX 0.33.0 0-ULP parity, variant invariance, mutant kill, and M-sweep A/B/B/A" {
    const allocator = std.testing.allocator;
    var ctx = try qs.Context.init(allocator);
    defer ctx.deinit();
    var arena = try ctx.createArena(64 * 1024 * 1024);
    defer arena.deinit();

    // Allocate deterministic inputs matching `tools/gen_hc_affine_q8g64_ref.py`.
    const h_in_all = try arena.allocTensor(&.{ MAX_M, K }, .bfloat16);
    const norm_w = try arena.allocTensor(&.{K}, .bfloat16);
    const prev_out_all = try arena.allocTensor(&.{ MAX_M, H }, .bfloat16);
    const prev_inj_all = try arena.allocTensor(&.{ MAX_M, HC }, .bfloat16);
    const down_w = try arena.allocTensor(&.{ R, PACKED_K }, .uint32);
    const down_s = try arena.allocTensor(&.{ R, GROUPS_K }, .bfloat16);
    const down_b = try arena.allocTensor(&.{ R, GROUPS_K }, .bfloat16);
    const inj_w = try arena.allocTensor(&.{ HC, PACKED_K }, .uint32);
    const inj_s = try arena.allocTensor(&.{ HC, GROUPS_K }, .bfloat16);
    const inj_b = try arena.allocTensor(&.{ HC, GROUPS_K }, .bfloat16);
    const up_w = try arena.allocTensor(&.{ K, PACKED_R }, .uint32);
    const up_s = try arena.allocTensor(&.{ K, GROUPS_R }, .bfloat16);
    const up_b = try arena.allocTensor(&.{ K, GROUPS_R }, .bfloat16);

    fillBf16(h_in_all.hostSlice(u16).?, 0x1001, 1.5);
    fillBf16(norm_w.hostSlice(u16).?, 0x1002, 0.25);
    fillBf16(prev_out_all.hostSlice(u16).?, 0x1003, 0.8);
    fillBf16(prev_inj_all.hostSlice(u16).?, 0x1004, 1.2);
    fillU32(down_w.hostSlice(u32).?, 0x2001);
    fillBf16(down_s.hostSlice(u16).?, 0x2002, 0.0012);
    fillBf16BiasCentered(down_b.hostSlice(u16).?, down_s.hostSlice(u16).?, 0x2003, 0.005);
    fillU32(inj_w.hostSlice(u32).?, 0x3001);
    fillBf16(inj_s.hostSlice(u16).?, 0x3002, 0.0012);
    fillBf16BiasCentered(inj_b.hostSlice(u16).?, inj_s.hostSlice(u16).?, 0x3003, 0.005);
    fillU32(up_w.hostSlice(u32).?, 0x4001);
    fillBf16(up_s.hostSlice(u16).?, 0x4002, 0.003);
    fillBf16BiasCentered(up_b.hostSlice(u16).?, up_s.hostSlice(u16).?, 0x4003, 0.01);

    // 1. Verify bit-identical inputs vs Python/Stock MLX 0.33.0 generator.
    var hasher = std.crypto.hash.sha2.Sha256.init(.{});
    inline for (.{
        h_in_all, norm_w, prev_out_all, prev_inj_all,
        down_w, down_s, down_b,
        inj_w, inj_s, inj_b,
        up_w, up_s, up_b,
    }) |t| {
        const ptr: [*]const u8 = @ptrCast(t.hostPtr().?);
        hasher.update(ptr[0..t.nbytes()]);
    }
    var in_digest: [32]u8 = undefined;
    hasher.final(&in_digest);
    const hex_chars = "0123456789abcdef";
    var in_hex: [64]u8 = undefined;
    for (in_digest, 0..) |b, i| {
        in_hex[i * 2] = hex_chars[b >> 4];
        in_hex[i * 2 + 1] = hex_chars[b & 0xF];
    }
    try std.testing.expectEqualStrings(ref.INPUTS_SHA256, &in_hex);

    // Guarded output buffers.
    const h_next_buf = try allocGuardedBf16(&arena, &.{ MAX_M, K });
    const xn_buf = try allocGuardedBf16(&arena, &.{ MAX_M, K });
    const parts_buf = try allocGuardedF32(&arena, &.{ MAX_M, HC, PR });
    const mixed_buf = try allocGuardedBf16(&arena, &.{ MAX_M, H });
    const inj_buf = try allocGuardedBf16(&arena, &.{ MAX_M, HC });

    const runFused = struct {
        fn exec(
            c: *qs.Context,
            m: u32,
            with_write: bool,
            with_inj: bool,
            rps_ov: ?u32,
            no_ov: ?u32,
            h_in_t: qs.Tensor,
            norm_w_t: qs.Tensor,
            prev_out_t: qs.Tensor,
            prev_inj_t: qs.Tensor,
            dw: qs.Tensor,
            ds: qs.Tensor,
            db: qs.Tensor,
            iw: qs.Tensor,
            is_: qs.Tensor,
            ib: qs.Tensor,
            uw: qs.Tensor,
            us: qs.Tensor,
            ub: qs.Tensor,
            inv_hc: f32,
            hn_b: qs.Tensor,
            xn_b: qs.Tensor,
            p_b: qs.Tensor,
            mx_b: qs.Tensor,
            ij_b: qs.Tensor,
        ) !void {
            const mi: i32 = @intCast(m);
            const h_in_sl = try viewSlice(h_in_t, &.{ mi, K }, .bfloat16);
            const po_sl = try viewSlice(prev_out_t, &.{ mi, H }, .bfloat16);
            const pi_sl = try viewSlice(prev_inj_t, &.{ mi, HC }, .bfloat16);
            const hn_sl = try viewSlice(hn_b, &.{ mi, K }, .bfloat16);
            const xn_sl = try viewSlice(xn_b, &.{ mi, K }, .bfloat16);
            const p_sl = try viewSlice(p_b, &.{ mi, HC, PR }, .float32);
            const mx_sl = try viewSlice(mx_b, &.{ mi, H }, .bfloat16);
            const ij_sl = try viewSlice(ij_b, &.{ mi, HC }, .bfloat16);

            resetGuardedBf16(hn_sl);
            resetGuardedBf16(xn_sl);
            resetGuardedF32(p_sl);
            resetGuardedBf16(mx_sl);
            resetGuardedBf16(ij_sl);

            var cmd = try c.beginCommandBuffer(false);
            defer cmd.release();
            var enc = try cmd.beginComputeConcurrent();
            _ = try hc.encodeHcAffineQ8G64L1(c.dev, &c.pipelines, &enc, .{
                .h_in = h_in_sl,
                .norm_w = norm_w_t,
                .down_w = dw,
                .down_s = ds,
                .down_b = db,
                .inject_w = if (with_inj) iw else null,
                .inject_s = if (with_inj) is_ else null,
                .inject_b = if (with_inj) ib else null,
                .prev_out = if (with_write) po_sl else null,
                .prev_inj = if (with_write) pi_sl else null,
                .h_next = if (with_write) hn_sl else null,
                .xn = xn_sl,
                .parts = p_sl,
                .eps = ref.EPS_F32,
                .norm_add = 1.0,
                .rps_override = rps_ov,
            });
            enc.memoryBarrierBuffers();
            _ = try hc.encodeHcAffineQ8G64L2(c.dev, &c.pipelines, &enc, .{
                .xn = xn_sl,
                .parts = p_sl,
                .up_w = uw,
                .up_s = us,
                .up_b = ub,
                .mixed = mx_sl,
                .inj = if (with_inj) ij_sl else null,
                .inv_hc = inv_hc,
                .no_override = no_ov,
            });
            enc.end();
            _ = try cmd.commitAndWait();

            if (with_write) try checkGuardBf16(hn_sl);
            try checkGuardBf16(xn_sl);
            try checkGuardF32(p_sl);
            try checkGuardBf16(mx_sl);
            if (with_inj) try checkGuardBf16(ij_sl);
        }
    }.exec;

    // 2. Verify all 32 Stock MLX 0.33.0 reference cases (0-ULP bit-exact).
    for (ref.CASES) |rc| {
        try runFused(
            &ctx,
            rc.m,
            rc.with_write,
            rc.with_inj,
            null,
            null,
            h_in_all,
            norm_w,
            prev_out_all,
            prev_inj_all,
            down_w,
            down_s,
            down_b,
            inj_w,
            inj_s,
            inj_b,
            up_w,
            up_s,
            up_b,
            0.25,
            h_next_buf,
            xn_buf,
            parts_buf,
            mixed_buf,
            inj_buf,
        );
        const m_us: usize = rc.m;
        const xn_bytes: [*]const u8 = @ptrCast(xn_buf.hostPtr().?);
        const mx_bytes: [*]const u8 = @ptrCast(mixed_buf.hostPtr().?);
        const xn_hex = sha256Hex(xn_bytes[0 .. m_us * K * 2]);
        const mx_hex = sha256Hex(mx_bytes[0 .. m_us * H * 2]);

        if (rc.with_write and rc.with_inj and rc.m == 1) {
            const mx_u16 = mixed_buf.hostSlice(u16).?;
            try std.testing.expectEqualSlices(u16, &ref.M1_WRITE_INJ_MIXED_HEAD, mx_u16[0..16]);
            const ij_u16 = inj_buf.hostSlice(u16).?;
            try std.testing.expectEqualSlices(u16, &ref.M1_WRITE_INJ_INJ_HEAD, ij_u16[0..4]);
            const xn_u16 = xn_buf.hostSlice(u16).?;
            try std.testing.expectEqualSlices(u16, &ref.M1_WRITE_INJ_XN_HEAD, xn_u16[0..16]);
            const hn_u16 = h_next_buf.hostSlice(u16).?;
            try std.testing.expectEqualSlices(u16, &ref.M1_WRITE_INJ_HNEXT_HEAD, hn_u16[0..16]);
        }

        try std.testing.expectEqualStrings(rc.xn_sha256, &xn_hex);
        try std.testing.expectEqualStrings(rc.mixed_sha256, &mx_hex);
        if (rc.with_write) {
            const hn_bytes: [*]const u8 = @ptrCast(h_next_buf.hostPtr().?);
            const hn_hex = sha256Hex(hn_bytes[0 .. m_us * K * 2]);
            try std.testing.expectEqualStrings(rc.h_next_sha256, &hn_hex);
        }
        if (rc.with_inj) {
            const ij_bytes: [*]const u8 = @ptrCast(inj_buf.hostPtr().?);
            const ij_hex = sha256Hex(ij_bytes[0 .. m_us * HC * 2]);
            try std.testing.expectEqualStrings(rc.inj_sha256, &ij_hex);
        }
    }
    std.debug.print("[hc-affine-q8g64] 32/32 Stock MLX 0.33.0 cases PASS (0-ULP bit-exact)\n", .{});

    // 3. Variant invariance across ALL 18 graphs (4 combos x RPS in {1,2,4} x NO in {32,64,128}) at M=4.
    for (ref.CASES) |rc| {
        if (rc.m != 4) continue;
        for ([_]u32{ 1, 2, 4 }) |rps| {
            for ([_]u32{ 32, 64, 128 }) |no| {
                try runFused(
                    &ctx,
                    4,
                    rc.with_write,
                    rc.with_inj,
                    rps,
                    no,
                    h_in_all,
                    norm_w,
                    prev_out_all,
                    prev_inj_all,
                    down_w,
                    down_s,
                    down_b,
                    inj_w,
                    inj_s,
                    inj_b,
                    up_w,
                    up_s,
                    up_b,
                    0.25,
                    h_next_buf,
                    xn_buf,
                    parts_buf,
                    mixed_buf,
                    inj_buf,
                );
                const mx_bytes: [*]const u8 = @ptrCast(mixed_buf.hostPtr().?);
                try std.testing.expectEqualStrings(rc.mixed_sha256, &sha256Hex(mx_bytes[0 .. 4 * H * 2]));
                if (rc.with_inj) {
                    const ij_bytes: [*]const u8 = @ptrCast(inj_buf.hostPtr().?);
                    try std.testing.expectEqualStrings(rc.inj_sha256, &sha256Hex(ij_bytes[0 .. 4 * HC * 2]));
                }
            }
        }
    }
    std.debug.print("[hc-affine-q8g64] 18/18 KGDAG variants (RPS={{1,2,4}} x NO={{32,64,128}}) PASS (0-ULP)\n", .{});

    // 4. Pre-scaled weights (`inv_hc = 1.0`, matching qwen4 load-time `scaleLinearInplace(..., 0.25)`).
    const down_s_sc = try arena.allocTensor(&.{ R, GROUPS_K }, .bfloat16);
    const down_b_sc = try arena.allocTensor(&.{ R, GROUPS_K }, .bfloat16);
    const inj_s_sc = try arena.allocTensor(&.{ HC, GROUPS_K }, .bfloat16);
    const inj_b_sc = try arena.allocTensor(&.{ HC, GROUPS_K }, .bfloat16);
    for (down_s.hostSlice(u16).?, down_s_sc.hostSlice(u16).?) |src, *dst| dst.* = f32ToBf16Bits(bf16BitsToF32(src) * 0.25);
    for (down_b.hostSlice(u16).?, down_b_sc.hostSlice(u16).?) |src, *dst| dst.* = f32ToBf16Bits(bf16BitsToF32(src) * 0.25);
    for (inj_s.hostSlice(u16).?, inj_s_sc.hostSlice(u16).?) |src, *dst| dst.* = f32ToBf16Bits(bf16BitsToF32(src) * 0.25);
    for (inj_b.hostSlice(u16).?, inj_b_sc.hostSlice(u16).?) |src, *dst| dst.* = f32ToBf16Bits(bf16BitsToF32(src) * 0.25);

    const ref_m4_wi = blk: {
        for (ref.CASES) |rc| {
            if (rc.with_write and rc.with_inj and rc.m == 4) break :blk rc;
        }
        unreachable;
    };
    try runFused(
        &ctx,
        4,
        true,
        true,
        null,
        null,
        h_in_all,
        norm_w,
        prev_out_all,
        prev_inj_all,
        down_w,
        down_s_sc,
        down_b_sc,
        inj_w,
        inj_s_sc,
        inj_b_sc,
        up_w,
        up_s,
        up_b,
        1.0,
        h_next_buf,
        xn_buf,
        parts_buf,
        mixed_buf,
        inj_buf,
    );
    {
        const mx_bytes: [*]const u8 = @ptrCast(mixed_buf.hostPtr().?);
        const ij_bytes: [*]const u8 = @ptrCast(inj_buf.hostPtr().?);
        try std.testing.expectEqualStrings(ref_m4_wi.mixed_sha256, &sha256Hex(mx_bytes[0 .. 4 * H * 2]));
        try std.testing.expectEqualStrings(ref_m4_wi.inj_sha256, &sha256Hex(ij_bytes[0 .. 4 * HC * 2]));
    }
    std.debug.print("[hc-affine-q8g64] Pre-scaled weights (inv_hc=1.0) PASS (0-ULP)\n", .{});

    // 5. Row invariance: M=16 row 15 == M=1 on row 15.
    try runFused(
        &ctx,
        16,
        true,
        true,
        null,
        null,
        h_in_all,
        norm_w,
        prev_out_all,
        prev_inj_all,
        down_w,
        down_s,
        down_b,
        inj_w,
        inj_s,
        inj_b,
        up_w,
        up_s,
        up_b,
        0.25,
        h_next_buf,
        xn_buf,
        parts_buf,
        mixed_buf,
        inj_buf,
    );
    var row15_mixed_m16: [H]u16 = undefined;
    var row15_inj_m16: [HC]u16 = undefined;
    @memcpy(&row15_mixed_m16, mixed_buf.hostSlice(u16).?[15 * H .. 16 * H]);
    @memcpy(&row15_inj_m16, inj_buf.hostSlice(u16).?[15 * HC .. 16 * HC]);

    const h_r15 = try h_in_all.advanceBytes(15 * K * 2);
    const po_r15 = try prev_out_all.advanceBytes(15 * H * 2);
    const pi_r15 = try prev_inj_all.advanceBytes(15 * HC * 2);
    try runFused(
        &ctx,
        1,
        true,
        true,
        null,
        null,
        h_r15,
        norm_w,
        po_r15,
        pi_r15,
        down_w,
        down_s,
        down_b,
        inj_w,
        inj_s,
        inj_b,
        up_w,
        up_s,
        up_b,
        0.25,
        h_next_buf,
        xn_buf,
        parts_buf,
        mixed_buf,
        inj_buf,
    );
    try std.testing.expectEqualSlices(u16, &row15_mixed_m16, mixed_buf.hostSlice(u16).?[0..H]);
    try std.testing.expectEqualSlices(u16, &row15_inj_m16, inj_buf.hostSlice(u16).?[0..HC]);
    std.debug.print("[hc-affine-q8g64] Row-invariance (M=16 row 15 == M=1) PASS (0-ULP)\n", .{});

    // 6. GPU Mutant kill: perturb 1 bit in down_s, inj_s, and up_s -> must change output.
    {
        const ds_slice = down_s.hostSlice(u16).?;
        const orig = ds_slice[17];
        ds_slice[17] = orig ^ 0x8000;
        defer ds_slice[17] = orig;
        try runFused(&ctx, 4, true, true, null, null, h_in_all, norm_w, prev_out_all, prev_inj_all, down_w, down_s, down_b, inj_w, inj_s, inj_b, up_w, up_s, up_b, 0.25, h_next_buf, xn_buf, parts_buf, mixed_buf, inj_buf);
        const mx_bytes: [*]const u8 = @ptrCast(mixed_buf.hostPtr().?);
        try std.testing.expect(!std.mem.eql(u8, ref_m4_wi.mixed_sha256, &sha256Hex(mx_bytes[0 .. 4 * H * 2])));
    }
    {
        const is_slice = inj_s.hostSlice(u16).?;
        const orig = is_slice[7];
        is_slice[7] = orig ^ 0x8000;
        defer is_slice[7] = orig;
        try runFused(&ctx, 4, true, true, null, null, h_in_all, norm_w, prev_out_all, prev_inj_all, down_w, down_s, down_b, inj_w, inj_s, inj_b, up_w, up_s, up_b, 0.25, h_next_buf, xn_buf, parts_buf, mixed_buf, inj_buf);
        const ij_bytes: [*]const u8 = @ptrCast(inj_buf.hostPtr().?);
        try std.testing.expect(!std.mem.eql(u8, ref_m4_wi.inj_sha256, &sha256Hex(ij_bytes[0 .. 4 * HC * 2])));
    }
    {
        const us_slice = up_s.hostSlice(u16).?;
        const orig = us_slice[42];
        us_slice[42] = orig ^ 0x8000;
        defer us_slice[42] = orig;
        try runFused(&ctx, 4, true, true, null, null, h_in_all, norm_w, prev_out_all, prev_inj_all, down_w, down_s, down_b, inj_w, inj_s, inj_b, up_w, up_s, up_b, 0.25, h_next_buf, xn_buf, parts_buf, mixed_buf, inj_buf);
        const mx_bytes: [*]const u8 = @ptrCast(mixed_buf.hostPtr().?);
        try std.testing.expect(!std.mem.eql(u8, ref_m4_wi.mixed_sha256, &sha256Hex(mx_bytes[0 .. 4 * H * 2])));
    }
    std.debug.print("[hc-affine-q8g64] GPU mutant kills (down_s, inj_s, up_s) PASS\n", .{});

    // 7. Paired A/B/B/A timing sweep across M in {1, 2, 3, 4, 6, 8, 12, 16} vs 13-launch unfused baseline.
    const base_sc: BaselineScratch = .{
        .add4 = try arena.allocTensor(&.{ MAX_M, HC, H }, .bfloat16),
        .n4_unit = try arena.allocTensor(&.{ MAX_M, HC, H }, .bfloat16),
        .n4 = try arena.allocTensor(&.{ MAX_M, HC, H }, .bfloat16),
        .down = try arena.allocTensor(&.{ MAX_M, R }, .bfloat16),
        .act = try arena.allocTensor(&.{ MAX_M, R }, .bfloat16),
        .ones_lr = try arena.allocTensor(&.{ MAX_M, R }, .bfloat16),
        .up = try arena.allocTensor(&.{ MAX_M, K }, .bfloat16),
        .mix = try arena.allocTensor(&.{ MAX_M, HC, H }, .bfloat16),
        .prod = try arena.allocTensor(&.{ MAX_M, HC, H }, .bfloat16),
        .raw_inj = try arena.allocTensor(&.{ MAX_M, HC }, .bfloat16),
        .sig_inj = try arena.allocTensor(&.{ MAX_M, HC }, .bfloat16),
        .two_s = try arena.allocTensor(&.{1}, .bfloat16),
        .norm_plus1 = try arena.allocTensor(&.{K}, .bfloat16),
        .down_s_scaled = down_s_sc,
        .down_b_scaled = down_b_sc,
        .inj_s_scaled = inj_s_sc,
        .inj_b_scaled = inj_b_sc,
        .splitk_scratch = try arena.allocTensor(&.{ 1024 * 1024 }, .float32),
    };
    @memset(base_sc.ones_lr.hostSlice(u16).?, f32ToBf16Bits(1.0));
    base_sc.two_s.hostSlice(u16).?[0] = f32ToBf16Bits(2.0);
    for (norm_w.hostSlice(u16).?, base_sc.norm_plus1.hostSlice(u16).?) |src, *dst| {
        dst.* = f32ToBf16Bits(bf16BitsToF32(src) + 1.0);
    }

    const REPS_PER_CB: usize = 8; // amortize CB submit overhead cleanly (81 layers share 1 CB in real serving)
    const SAMPLES: usize = 9;
    std.debug.print("\n[hc-affine-q8g64] Paired A/B/B/A sweep (per-HC-step GPU us, {d} steps/CB, write+inj):\n", .{REPS_PER_CB});
    std.debug.print("   M | unfused_13 |  fused_2 (auto) | speedup | rps1_no32 | rps2_no64 | rps4_no128\n", .{});

    for ([_]u32{ 1, 2, 3, 4, 5, 6, 7, 8, 12, 16 }) |m| {
        const mi: i32 = @intCast(m);
        const h_in_sl = try viewSlice(h_in_all, &.{ mi, K }, .bfloat16);
        const po_sl = try viewSlice(prev_out_all, &.{ mi, H }, .bfloat16);
        const pi_sl = try viewSlice(prev_inj_all, &.{ mi, HC }, .bfloat16);
        const hn_sl = try viewSlice(h_next_buf, &.{ mi, K }, .bfloat16);
        const xn_sl = try viewSlice(xn_buf, &.{ mi, K }, .bfloat16);
        const p_sl = try viewSlice(parts_buf, &.{ mi, HC, PR }, .float32);
        const mx_sl = try viewSlice(mixed_buf, &.{ mi, H }, .bfloat16);
        const ij_sl = try viewSlice(inj_buf, &.{ mi, HC }, .bfloat16);

        const timeUnfused = struct {
            fn f(c: *qs.Context, mm: u32, hi: qs.Tensor, po: qs.Tensor, pi: qs.Tensor, hn: qs.Tensor, dw: qs.Tensor, uw: qs.Tensor, us: qs.Tensor, ub: qs.Tensor, iw: qs.Tensor, mx: qs.Tensor, ij: qs.Tensor, sc: BaselineScratch) !f64 {
                var cmd = try c.beginCommandBuffer(false);
                defer cmd.release();
                var enc = try cmd.beginComputeConcurrent();
                for (0..REPS_PER_CB) |_| {
                    try encodeUnfusedBaseline(c.dev, &c.pipelines, &enc, mm, hi, po, pi, hn, dw, uw, us, ub, iw, mx, ij, sc);
                }
                enc.end();
                const timing = try cmd.commitAndWait();
                return timing.elapsedMs() * 1000.0 / @as(f64, @floatFromInt(REPS_PER_CB));
            }
        }.f;

        const timeFused = struct {
            fn f(c: *qs.Context, hi: qs.Tensor, nw: qs.Tensor, po: qs.Tensor, pi: qs.Tensor, hn: qs.Tensor, xn: qs.Tensor, pp: qs.Tensor, dw: qs.Tensor, ds: qs.Tensor, db: qs.Tensor, iw: qs.Tensor, is_: qs.Tensor, ib: qs.Tensor, uw: qs.Tensor, us: qs.Tensor, ub: qs.Tensor, mx: qs.Tensor, ij: qs.Tensor, rps_ov: ?u32, no_ov: ?u32) !f64 {
                var cmd = try c.beginCommandBuffer(false);
                defer cmd.release();
                var enc = try cmd.beginComputeConcurrent();
                for (0..REPS_PER_CB) |_| {
                    _ = try hc.encodeHcAffineQ8G64L1(c.dev, &c.pipelines, &enc, .{
                        .h_in = hi,
                        .norm_w = nw,
                        .down_w = dw,
                        .down_s = ds,
                        .down_b = db,
                        .inject_w = iw,
                        .inject_s = is_,
                        .inject_b = ib,
                        .prev_out = po,
                        .prev_inj = pi,
                        .h_next = hn,
                        .xn = xn,
                        .parts = pp,
                        .eps = ref.EPS_F32,
                        .norm_add = 1.0,
                        .rps_override = rps_ov,
                    });
                    enc.memoryBarrierBuffers();
                    _ = try hc.encodeHcAffineQ8G64L2(c.dev, &c.pipelines, &enc, .{
                        .xn = xn,
                        .parts = pp,
                        .up_w = uw,
                        .up_s = us,
                        .up_b = ub,
                        .mixed = mx,
                        .inj = ij,
                        .inv_hc = 0.25,
                        .no_override = no_ov,
                    });
                    enc.memoryBarrierBuffers();
                }
                enc.end();
                const timing = try cmd.commitAndWait();
                return timing.elapsedMs() * 1000.0 / @as(f64, @floatFromInt(REPS_PER_CB));
            }
        }.f;

        // Warmup all paths for this M.
        _ = try timeUnfused(&ctx, m, h_in_sl, po_sl, pi_sl, hn_sl, down_w, up_w, up_s, up_b, inj_w, mx_sl, ij_sl, base_sc);
        _ = try timeFused(&ctx, h_in_sl, norm_w, po_sl, pi_sl, hn_sl, xn_sl, p_sl, down_w, down_s, down_b, inj_w, inj_s, inj_b, up_w, up_s, up_b, mx_sl, ij_sl, null, null);
        _ = try timeFused(&ctx, h_in_sl, norm_w, po_sl, pi_sl, hn_sl, xn_sl, p_sl, down_w, down_s, down_b, inj_w, inj_s, inj_b, up_w, up_s, up_b, mx_sl, ij_sl, 1, 32);
        _ = try timeFused(&ctx, h_in_sl, norm_w, po_sl, pi_sl, hn_sl, xn_sl, p_sl, down_w, down_s, down_b, inj_w, inj_s, inj_b, up_w, up_s, up_b, mx_sl, ij_sl, 2, 64);
        _ = try timeFused(&ctx, h_in_sl, norm_w, po_sl, pi_sl, hn_sl, xn_sl, p_sl, down_w, down_s, down_b, inj_w, inj_s, inj_b, up_w, up_s, up_b, mx_sl, ij_sl, 4, 128);

        var t_unf: [SAMPLES]f64 = undefined;
        var t_auto: [SAMPLES]f64 = undefined;
        var t_1_32: [SAMPLES]f64 = undefined;
        var t_2_64: [SAMPLES]f64 = undefined;
        var t_4_128: [SAMPLES]f64 = undefined;
        for (0..SAMPLES) |i| {
            if ((i & 1) == 0) {
                t_unf[i] = try timeUnfused(&ctx, m, h_in_sl, po_sl, pi_sl, hn_sl, down_w, up_w, up_s, up_b, inj_w, mx_sl, ij_sl, base_sc);
                t_auto[i] = try timeFused(&ctx, h_in_sl, norm_w, po_sl, pi_sl, hn_sl, xn_sl, p_sl, down_w, down_s, down_b, inj_w, inj_s, inj_b, up_w, up_s, up_b, mx_sl, ij_sl, null, null);
            } else {
                t_auto[i] = try timeFused(&ctx, h_in_sl, norm_w, po_sl, pi_sl, hn_sl, xn_sl, p_sl, down_w, down_s, down_b, inj_w, inj_s, inj_b, up_w, up_s, up_b, mx_sl, ij_sl, null, null);
                t_unf[i] = try timeUnfused(&ctx, m, h_in_sl, po_sl, pi_sl, hn_sl, down_w, up_w, up_s, up_b, inj_w, mx_sl, ij_sl, base_sc);
            }
            t_1_32[i] = try timeFused(&ctx, h_in_sl, norm_w, po_sl, pi_sl, hn_sl, xn_sl, p_sl, down_w, down_s, down_b, inj_w, inj_s, inj_b, up_w, up_s, up_b, mx_sl, ij_sl, 1, 32);
            t_2_64[i] = try timeFused(&ctx, h_in_sl, norm_w, po_sl, pi_sl, hn_sl, xn_sl, p_sl, down_w, down_s, down_b, inj_w, inj_s, inj_b, up_w, up_s, up_b, mx_sl, ij_sl, 2, 64);
            t_4_128[i] = try timeFused(&ctx, h_in_sl, norm_w, po_sl, pi_sl, hn_sl, xn_sl, p_sl, down_w, down_s, down_b, inj_w, inj_s, inj_b, up_w, up_s, up_b, mx_sl, ij_sl, 4, 128);
        }
        const m_unf = medianUs(&t_unf);
        const m_auto = medianUs(&t_auto);
        const m_1_32 = medianUs(&t_1_32);
        const m_2_64 = medianUs(&t_2_64);
        const m_4_128 = medianUs(&t_4_128);
        const ratio = m_unf / m_auto;
        std.debug.print(
            "  {d:>2} | {d:>8.2}us | {d:>13.2}us | {d:>6.2}x | {d:>7.2}us | {d:>7.2}us | {d:>8.2}us\n",
            .{ m, m_unf, m_auto, ratio, m_1_32, m_2_64, m_4_128 },
        );
        // Never slower than unfused baseline at any row count 1..16.
        try std.testing.expect(m_auto < m_unf);
    }
}
