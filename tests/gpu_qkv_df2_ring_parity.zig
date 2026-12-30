// SPDX-License-Identifier: Apache-2.0
//! Dedicated GPU 0-ULP parity + live core-math shader mutant gate for:
//!   - Part A (`#128` item 5): `turbonax_qsa.encodeAttnPrefillQkvPrepKvBf16`
//!     (`QsaAttnPrefillQkvPrepQuantCore` + `AttnQkvPrepBf16Store`) vs
//!     `turbonax_qsa.encodeAttnPrefillQkvPrepQuant` (0-ULP on `ok`/`ov` + 0-ULP row-quant of `oq`
//!     against `q_q`/`q_s`) and independent CPU `f64` oracle across `S = 64, 65, 127, 2048`
//!     (joined `qkvi` and separate `q/k/v` projections, compact and direct KV cache writes with
//!     unwritten sentinel verification) + 3 live GPU mutants (`oq`, `ok`, `ov`).
//!     `ok` and `ov` are also compared bit for bit with the kernels of MLX 0.33.0: `rms_norm.metal` with a bf16
//!     weight, and `rope.metal`. `oq` is not: it keeps `x * inv` in f32 where that norm rounds it to bf16, so about
//!     26 % of its values differ by 1 ULP. The stock model computes neither: it gives the norm its scale `1 + w`
//!     in f32 and rounds once, at the end.
//!   - Part B (`#70` item 2a): `turbonax_dflash2.encodeKvNormRopeRingWithPso`
//!     (`Dflash2KvNormRopeCore` + `Dflash2KvNormRopeRingStore`) vs untouched contiguous sibling
//!     `turbonax_dflash2.encodeKvNormRopeWithPso` + circular ring scatter (0-ULP across non-wrap,
//!     wrap-boundary, last-slot-start, full-ring, production `ring_cap = 2048`, and dynamic
//!     `pos_arr[1] < spec.b_len` clamping, with unwritten ring sentinel verification) + 2 live GPU
//!     mutants (ring row-wrap indexing + K RoPE sign).

const std = @import("std");
const qs = @import("quicksilver");
const qsa = @import("turbonax_qsa");
const dflash2 = @import("turbonax_dflash2");
const fusion_gen = @import("turbonax_fusion_generated");
const harness = @import("gpu_gate_harness.zig");
const catalog = @import("quickgroup_catalog");

const GuardedTensor = harness.GuardedTensor;
const allocGuardedTensor = harness.allocGuardedTensor;

fn f32ToBf16(x: f32) u16 {
    const u: u32 = @bitCast(x);
    const lsb: u32 = (u >> 16) & 1;
    return @truncate((u +% (0x7fff +% lsb)) >> 16);
}

fn bf16ToF32(b: u16) f32 {
    return @bitCast(@as(u32, b) << 16);
}

fn bf16UlpDiff(a: u16, b: u16) u32 {
    if (a == b) return 0;
    const sa: i32 = if ((a & 0x8000) != 0) -@as(i32, @intCast(a & 0x7fff)) else @as(i32, @intCast(a & 0x7fff));
    const sb: i32 = if ((b & 0x8000) != 0) -@as(i32, @intCast(b & 0x7fff)) else @as(i32, @intCast(b & 0x7fff));
    return @abs(sa - sb);
}

/// IEEE-754 round-half-to-even matching Metal `metal::rint(float)`.
fn rintF32(x: f32) f32 {
    const f = @floor(x);
    const diff = x - f;
    if (diff < 0.5) return f;
    if (diff > 0.5) return f + 1.0;
    const fi: i64 = @intFromFloat(f);
    return if ((fi & 1) == 0) f else f + 1.0;
}

fn fillDeterministicBf16(slice: []u16, seed: u64, scale: f32) void {
    var prng = std.Random.DefaultPrng.init(seed);
    const rand = prng.random();
    for (slice) |*v| {
        v.* = f32ToBf16((rand.float(f32) * 2.0 - 1.0) * scale);
    }
}

fn verifyQkvPrepOracleCpuF64(
    q_proj: []const u16,
    k_proj: []const u16,
    v_proj: []const u16,
    q_norm: []const u16,
    k_norm: []const u16,
    oq: []const u16,
    ok: []const u16,
    ov: []const u16,
    seq_len: u32,
    q_s1: u32,
    k_s1: u32,
    k_col_off: u32,
    v_s1: u32,
    v_col_off: u32,
    kv_cap: u32,
    kv_write_off: u32,
    offset: i32,
    rope_theta: f32,
    eps: f32,
) !void {
    const hq: usize = 16;
    const hk: usize = 2;
    const hd: usize = 256;
    const half_rd: usize = 32;
    // Match `QsaAttnPrefillQkvPrepQuantCore` / `v1_attn_qkv_prep31` exact f32 `exp2/log2` RoPE angle arithmetic.
    const inv_half_dim_f32: f32 = 1.0 / @as(f32, @floatFromInt(half_rd));
    const log2_theta_f32: f32 = @log2(rope_theta);

    for (0..seq_len) |t| {
        const pos_f32: f32 = @floatFromInt(offset + @as(i32, @intCast(t)));
        var cs: [half_rd]f64 = undefined;
        var sn: [half_rd]f64 = undefined;
        for (0..half_rd) |d| {
            const inv_freq_f32: f32 = @exp2(-@as(f32, @floatFromInt(d)) * inv_half_dim_f32 * log2_theta_f32);
            const ang_f32: f32 = pos_f32 * inv_freq_f32;
            cs[d] = @as(f64, @cos(ang_f32));
            sn[d] = @as(f64, @sin(ang_f32));
        }

        // Verify Q heads: RMSNorm + partial RoPE(64)
        for (0..hq) |h| {
            const src_base = t * @as(usize, q_s1) + h * 512;
            var ss: f64 = 0.0;
            for (0..hd) |d| {
                const xv: f64 = @as(f64, bf16ToF32(q_proj[src_base + d]));
                ss += xv * xv;
            }
            const inv: f64 = 1.0 / @sqrt(ss / 256.0 + @as(f64, eps));
            var normed: [hd]f64 = undefined;
            for (0..hd) |d| {
                const xv: f64 = @as(f64, bf16ToF32(q_proj[src_base + d]));
                const wv: f64 = @as(f64, bf16ToF32(q_norm[d]));
                normed[d] = @as(f64, bf16ToF32(f32ToBf16(@floatCast((xv * inv) * wv))));
            }
            const dst_base = (h * @as(usize, seq_len) + t) * hd;
            for (0..hd) |d| {
                const ref_f64: f64 = if (d < half_rd)
                    normed[d] * cs[d] - normed[d + half_rd] * sn[d]
                else if (d < 2 * half_rd)
                    normed[d - half_rd] * sn[d - half_rd] + normed[d] * cs[d - half_rd]
                else
                    normed[d];
                const ref_bf = f32ToBf16(@floatCast(ref_f64));
                const got_bf = oq[dst_base + d];
                // Orthogonal RoPE rotation can cancel O(1) terms near 0 where 1 f32 trig ULP (~1e-5)
                // spans >1 BF16 ULP of the tiny residual; bound rotated dims by exact input scale.
                const pair_scale: f64 = if (d < half_rd)
                    @abs(normed[d]) + @abs(normed[d + half_rd])
                else if (d < 2 * half_rd)
                    @abs(normed[d - half_rd]) + @abs(normed[d])
                else
                    0.0;
                const got_f64: f64 = @as(f64, bf16ToF32(got_bf));
                const trig_eps: f64 = 1e-4 * pair_scale;
                if (bf16UlpDiff(got_bf, ref_bf) > 1 and @abs(got_f64 - ref_f64) > trig_eps) {
                    std.debug.print(
                        "[qkv-prep-bf16 oracle Q] S={d} t={d} h={d} d={d} got=0x{x:0>4} ({d}) ref=0x{x:0>4} ({d})\n",
                        .{ seq_len, t, h, d, got_bf, bf16ToF32(got_bf), ref_bf, bf16ToF32(ref_bf) },
                    );
                    return error.OracleMismatch;
                }
            }
        }

        // Verify K heads (RMSNorm + partial RoPE(64)) and V heads (exact copy)
        for (0..hk) |h| {
            const k_src = t * @as(usize, k_s1) + @as(usize, k_col_off) + h * hd;
            const v_src = t * @as(usize, v_s1) + @as(usize, v_col_off) + h * hd;
            const kv_dst = (h * @as(usize, kv_cap) + @as(usize, kv_write_off) + t) * hd;

            var ss: f64 = 0.0;
            for (0..hd) |d| {
                const xv: f64 = @as(f64, bf16ToF32(k_proj[k_src + d]));
                ss += xv * xv;
            }
            const inv: f64 = 1.0 / @sqrt(ss / 256.0 + @as(f64, eps));
            var normed: [hd]f64 = undefined;
            for (0..hd) |d| {
                const xv: f64 = @as(f64, bf16ToF32(k_proj[k_src + d]));
                const wv: f64 = @as(f64, bf16ToF32(k_norm[d]));
                const x_inv_bf: f64 = @as(f64, bf16ToF32(f32ToBf16(@floatCast(xv * inv))));
                normed[d] = @as(f64, bf16ToF32(f32ToBf16(@floatCast(wv * x_inv_bf))));
            }
            for (0..hd) |d| {
                const ref_f64: f64 = if (d < half_rd)
                    normed[d] * cs[d] - normed[d + half_rd] * sn[d]
                else if (d < 2 * half_rd)
                    normed[d - half_rd] * sn[d - half_rd] + normed[d] * cs[d - half_rd]
                else
                    normed[d];
                const ref_bf = f32ToBf16(@floatCast(ref_f64));
                const got_bf = ok[kv_dst + d];
                const pair_scale: f64 = if (d < half_rd)
                    @abs(normed[d]) + @abs(normed[d + half_rd])
                else if (d < 2 * half_rd)
                    @abs(normed[d - half_rd]) + @abs(normed[d])
                else
                    0.0;
                const got_f64: f64 = @as(f64, bf16ToF32(got_bf));
                const trig_eps: f64 = 1e-4 * pair_scale;
                if (bf16UlpDiff(got_bf, ref_bf) > 1 and @abs(got_f64 - ref_f64) > trig_eps) {
                    std.debug.print(
                        "[qkv-prep-bf16 oracle K] S={d} t={d} hk={d} d={d} got=0x{x:0>4} ref=0x{x:0>4}\n",
                        .{ seq_len, t, h, d, got_bf, ref_bf },
                    );
                    return error.OracleMismatch;
                }
                if (ov[kv_dst + d] != v_proj[v_src + d]) {
                    std.debug.print(
                        "[qkv-prep-bf16 oracle V] S={d} t={d} hk={d} d={d} got=0x{x:0>4} ref=0x{x:0>4}\n",
                        .{ seq_len, t, h, d, ov[kv_dst + d], v_proj[v_src + d] },
                    );
                    return error.OracleMismatch;
                }
            }
        }
    }
}

test "gpu-qkv-df2-ring-parity: AttnPrefillQkvPrepKvBf16 K and V == MLX 0.33.0 kernels with a bf16 norm weight" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    var arena = try ctx.createArena(256 * 1024 * 1024);
    defer arena.deinit();

    const rms_pso = try harness.compileRuntimeMsl(&ctx, catalog.metal_units.get(.kg_ops_rms_norm_mlx).source, "rmsbfloat16", .mlx_stock);
    var rope_fc: qs.FnConstants = .none;
    try rope_fc.putBool(1, true); // forward
    try rope_fc.putBool(2, false); // traditional
    try rope_fc.putBool(3, false); // hs_transpose
    const rope_pso = try harness.compileRuntimeMslFc(&ctx, catalog.metal_units.get(.kg_ops_rope_mlx).source, "rope_bfloat16", .mlx_stock, &rope_fc);

    const cols: usize = 9856;
    const k_off: usize = 8192;
    const v_off: usize = 8704;
    const heads: usize = 2;
    const rope_theta: f32 = 10_000_000.0;
    const log2_theta: f32 = @floatCast(@log2(@as(f64, rope_theta)));
    const scale: f32 = 1.0;
    const eps: f32 = 1e-6;

    for ([_]struct { s: u32, offset: u32 }{
        .{ .s = 64, .offset = 0 },
        .{ .s = 65, .offset = 123 },
        .{ .s = 1279, .offset = 0 },
        .{ .s = 1024, .offset = 1027 },
        .{ .s = 2051, .offset = 0 },
    }) |tc| {
        try arena.reset();
        const s: usize = tc.s;
        const rows: u32 = @intCast(heads * s);
        const cap: usize = tc.offset + s;

        const qkvi = try arena.allocTensor(&.{ @intCast(s), cols }, .bfloat16);
        const q_norm = try arena.allocTensor(&.{256}, .bfloat16);
        const k_norm = try arena.allocTensor(&.{256}, .bfloat16);
        fillDeterministicBf16(qkvi.hostSlice(u16).?, 0x57_0C10 + s, 1.5);
        fillDeterministicBf16(q_norm.hostSlice(u16).?, 0x57_0C20 + s, 1.2);
        fillDeterministicBf16(k_norm.hostSlice(u16).?, 0x57_0C30 + s, 1.2);

        const k_raw = try arena.allocTensor(&.{ @intCast(rows), 256 }, .bfloat16);
        const normed = try arena.allocTensor(&.{ @intCast(rows), 256 }, .bfloat16);
        const rotated = try arena.allocTensor(&.{ @intCast(rows), 256 }, .bfloat16);
        const src = qkvi.hostSlice(u16).?;
        for (0..heads) |h| for (0..s) |t| {
            @memcpy(k_raw.hostSlice(u16).?[(h * s + t) * 256 ..][0..256], src[t * cols + k_off + h * 256 ..][0..256]);
        };

        const oq = try allocGuardedTensor(&arena, &.{ 1, 16, @intCast(s), 256 }, .bfloat16, true);
        const ok = try allocGuardedTensor(&arena, &.{ 1, heads, @intCast(cap), 256 }, .bfloat16, true);
        const ov = try allocGuardedTensor(&arena, &.{ 1, heads, @intCast(cap), 256 }, .bfloat16, true);

        const ticket = qs.op_contract.mintTestTicket();
        var cb = try ctx.beginCommandBuffer(false);
        var enc = try cb.beginCompute();
        try enc.bindPipeline(ticket, rms_pso);
        try enc.setTensorReadOnly(k_raw, 0);
        try enc.setTensorReadOnly(k_norm, 1);
        try enc.setTensor(normed, 2);
        try enc.setValue(f32, &eps, 3);
        try enc.setValue(u32, &@as(u32, 256), 4);
        try enc.setValue(u32, &@as(u32, 1), 5);
        try enc.launchThreadgroups(ticket, .{ rows, 1, 1 }, .{ 64, 1, 1 });
        enc.memoryBarrierBuffers();

        const strides = [3]i64{ @intCast(s * 256), 256, 1 };
        try enc.bindSpecializedPipeline(ticket, rope_pso, &rope_fc);
        try enc.setTensorReadOnly(normed, 0);
        try enc.setTensor(rotated, 1);
        try enc.setValue(i32, &@as(i32, @intCast(tc.offset)), 2);
        try enc.setValue(f32, &scale, 3);
        try enc.setValue([3]i64, &strides, 4);
        try enc.setValue([3]i64, &strides, 5);
        try enc.setValue(i64, &@as(i64, 0), 6);
        try enc.setValue(i32, &@as(i32, heads), 7);
        try enc.setValue(f32, &log2_theta, 10);
        try enc.launchThreads(ticket, .{ 32, tc.s, 1 }, .{ 32, 8, 1 });

        _ = try qsa.encodeAttnPrefillQkvPrepKvBf16(ctx.dev, &ctx.pipelines, &enc, .{
            .q_proj = qkvi,
            .k_proj = qkvi,
            .v_proj = qkvi,
            .q_norm = q_norm,
            .k_norm = k_norm,
            .oq = oq.view,
            .ok = ok.view,
            .ov = ov.view,
            .offset = @intCast(tc.offset),
            .rope_theta = rope_theta,
            .eps = eps,
            .k_col_off = k_off,
            .v_col_off = v_off,
            .kv_write_off = tc.offset,
        });
        enc.end();
        _ = try cb.commitAndWait();

        // MLX rotates dims 0..64 and copies the rest of the normed row.
        const want_rot = rotated.hostSlice(u16).?;
        const want_norm = normed.hostSlice(u16).?;
        const got_k = ok.view.hostSlice(u16).?;
        const got_v = ov.view.hostSlice(u16).?;
        for (0..heads) |h| for (0..s) |t| {
            const ref = (h * s + t) * 256;
            const got = (h * cap + tc.offset + t) * 256;
            try std.testing.expectEqualSlices(u16, want_norm[ref + 64 ..][0..192], got_k[got + 64 ..][0..192]);
            try std.testing.expectEqualSlices(u16, want_rot[ref..][0..64], got_k[got..][0..64]);
            try std.testing.expectEqualSlices(u16, src[t * cols + v_off + h * 256 ..][0..256], got_v[got..][0..256]);
        };
        try harness.assertGuardTailUntouched(ok);
        try harness.assertGuardTailUntouched(ov);
    }
}

test "gpu-qkv-df2-ring-parity: Part A AttnPrefillQkvPrepKvBf16 0-ULP + f64 oracle + 3 live GPU mutants" {
    const allocator = std.testing.allocator;
    var ctx = try qs.Context.init(allocator);
    defer ctx.deinit();
    if (ctx.dev.vt.kind != .metal) return error.SkipZigTest;

    var arena = try ctx.createArena(512 * 1024 * 1024);
    defer arena.deinit();

    const rope_theta: f32 = 10_000_000.0;
    const eps: f32 = 1e-6;

    const ShapeCase = struct {
        s: u32,
        joined: bool,
        offset: i32,
        kv_cap: u32,
        kv_write_off: u32,
        check_oracle: bool,
    };
    const cases = [_]ShapeCase{
        .{ .s = 64, .joined = true, .offset = 0, .kv_cap = 64, .kv_write_off = 0, .check_oracle = true },
        .{ .s = 65, .joined = true, .offset = 128, .kv_cap = 512, .kv_write_off = 128, .check_oracle = true },
        .{ .s = 127, .joined = false, .offset = 513, .kv_cap = 1024, .kv_write_off = 513, .check_oracle = true },
        .{ .s = 2048, .joined = true, .offset = 0, .kv_cap = 2048, .kv_write_off = 0, .check_oracle = false },
    };

    for (cases, 0..) |tc, ci| {
        try arena.reset();
        const s_i32: i32 = @intCast(tc.s);
        const cap_i32: i32 = @intCast(tc.kv_cap);

        const q_s1: u32 = if (tc.joined) 9856 else 8192;
        const k_s1: u32 = if (tc.joined) 9856 else 512;
        const v_s1: u32 = if (tc.joined) 9856 else 512;
        const k_col_off: u32 = if (tc.joined) 8192 else 0;
        const v_col_off: u32 = if (tc.joined) 8704 else 0;

        const q_proj = try arena.allocTensor(&.{ s_i32, @intCast(q_s1) }, .bfloat16);
        const k_proj = if (tc.joined) q_proj else try arena.allocTensor(&.{ s_i32, @intCast(k_s1) }, .bfloat16);
        const v_proj = if (tc.joined) q_proj else try arena.allocTensor(&.{ s_i32, @intCast(v_s1) }, .bfloat16);
        const q_norm = try arena.allocTensor(&.{256}, .bfloat16);
        const k_norm = try arena.allocTensor(&.{256}, .bfloat16);

        fillDeterministicBf16(q_proj.hostSlice(u16).?, 0xA100_0001 +% @as(u64, ci) * 17, 1.5);
        if (!tc.joined) {
            fillDeterministicBf16(k_proj.hostSlice(u16).?, 0xA100_0002 +% @as(u64, ci) * 17, 1.5);
            fillDeterministicBf16(v_proj.hostSlice(u16).?, 0xA100_0003 +% @as(u64, ci) * 17, 1.5);
        }
        fillDeterministicBf16(q_norm.hostSlice(u16).?, 0xA100_0004 +% @as(u64, ci) * 17, 0.75);
        fillDeterministicBf16(k_norm.hostSlice(u16).?, 0xA100_0005 +% @as(u64, ci) * 17, 0.75);

        // Sibling INT8-quant outputs (untouched reference kernel)
        const qq_ref = try allocGuardedTensor(&arena, &.{ 1, 16, s_i32, 256 }, .int8, false);
        const qs_ref = try allocGuardedTensor(&arena, &.{16 * s_i32}, .float32, false);
        const ok_ref = try allocGuardedTensor(&arena, &.{ 1, 2, cap_i32, 256 }, .bfloat16, false);
        const ov_ref = try allocGuardedTensor(&arena, &.{ 1, 2, cap_i32, 256 }, .bfloat16, false);

        // New BF16-store outputs
        const oq_bf16 = try allocGuardedTensor(&arena, &.{ 1, 16, s_i32, 256 }, .bfloat16, true);
        const ok_bf16 = try allocGuardedTensor(&arena, &.{ 1, 2, cap_i32, 256 }, .bfloat16, true);
        const ov_bf16 = try allocGuardedTensor(&arena, &.{ 1, 2, cap_i32, 256 }, .bfloat16, true);

        {
            var cb = try ctx.beginCommandBuffer(false);
            defer cb.release();
            var enc = try cb.beginComputeConcurrent();
            _ = try qsa.encodeAttnPrefillQkvPrepQuant(ctx.dev, &ctx.pipelines, &enc, .{
                .q_proj = q_proj,
                .k_proj = k_proj,
                .v_proj = v_proj,
                .q_norm = q_norm,
                .k_norm = k_norm,
                .q_q = qq_ref.view,
                .q_s = qs_ref.view,
                .ok = ok_ref.view,
                .ov = ov_ref.view,
                .offset = tc.offset,
                .rope_theta = rope_theta,
                .eps = eps,
                .k_col_off = k_col_off,
                .v_col_off = v_col_off,
                .kv_write_off = tc.kv_write_off,
            });
            _ = try qsa.encodeAttnPrefillQkvPrepKvBf16(ctx.dev, &ctx.pipelines, &enc, .{
                .q_proj = q_proj,
                .k_proj = k_proj,
                .v_proj = v_proj,
                .q_norm = q_norm,
                .k_norm = k_norm,
                .oq = oq_bf16.view,
                .ok = ok_bf16.view,
                .ov = ov_bf16.view,
                .offset = tc.offset,
                .rope_theta = rope_theta,
                .eps = eps,
                .k_col_off = k_col_off,
                .v_col_off = v_col_off,
                .kv_write_off = tc.kv_write_off,
            });
            enc.end();
            _ = try cb.commitAndWait();
        }

        // 1. 0-ULP check on ok/ov vs untouched INT8 sibling + unwritten KV slots untouched + guard tails untouched.
        try harness.assertGuardTailUntouched(oq_bf16);
        try harness.assertGuardTailUntouched(ok_bf16);
        try harness.assertGuardTailUntouched(ov_bf16);
        try harness.assertGuardTailUntouched(ok_ref);
        try harness.assertGuardTailUntouched(ov_ref);

        const ok_r = ok_ref.view.hostSlice(u16).?;
        const ok_b = ok_bf16.view.hostSlice(u16).?;
        const ov_r = ov_ref.view.hostSlice(u16).?;
        const ov_b = ov_bf16.view.hostSlice(u16).?;
        for (0..2) |hk| {
            for (0..tc.kv_cap) |pos| {
                const row = (hk * @as(usize, tc.kv_cap) + pos) * 256;
                if (pos >= tc.kv_write_off and pos < tc.kv_write_off + tc.s) {
                    try std.testing.expectEqualSlices(u16, ok_r[row .. row + 256], ok_b[row .. row + 256]);
                    try std.testing.expectEqualSlices(u16, ov_r[row .. row + 256], ov_b[row .. row + 256]);
                } else {
                    for (ok_b[row .. row + 256], ov_b[row .. row + 256]) |kv_val, vv_val| {
                        try std.testing.expectEqual(harness.SENTINEL_BF16_V2, kv_val);
                        try std.testing.expectEqual(harness.SENTINEL_BF16_V2, vv_val);
                    }
                }
            }
        }

        // 2. 0-ULP check on Q: quantizing every row of `oq_bf16` must reproduce `qq_ref` and `qs_ref` bit-for-bit!
        const oq_s = oq_bf16.view.hostSlice(u16).?;
        const qq_s = qq_ref.view.hostSlice(i8).?;
        const qs_s = qs_ref.view.hostSlice(f32).?;
        const n_q_rows: usize = 16 * @as(usize, tc.s);
        for (0..n_q_rows) |r| {
            const base = r * 256;
            var amax: f32 = 0.0;
            for (0..256) |d| {
                const vf = @abs(bf16ToF32(oq_s[base + d]));
                if (vf > amax) amax = vf;
            }
            const qsc: f32 = @max(amax, 1e-20) / 127.0;
            try std.testing.expectEqual(@as(u32, @bitCast(qs_s[r])), @as(u32, @bitCast(qsc)));
            for (0..256) |d| {
                const vf = bf16ToF32(oq_s[base + d]);
                const q_i32: i32 = @intFromFloat(rintF32(vf / qsc));
                const q_clamped: i8 = @intCast(std.math.clamp(q_i32, -127, 127));
                try std.testing.expectEqual(qq_s[base + d], q_clamped);
            }
        }

        // 3. Independent CPU f64 oracle check on Q, K, V
        if (tc.check_oracle) {
            try verifyQkvPrepOracleCpuF64(
                q_proj.hostSlice(u16).?,
                k_proj.hostSlice(u16).?,
                v_proj.hostSlice(u16).?,
                q_norm.hostSlice(u16).?,
                k_norm.hostSlice(u16).?,
                oq_s,
                ok_b,
                ov_b,
                tc.s,
                q_s1,
                k_s1,
                k_col_off,
                v_s1,
                v_col_off,
                tc.kv_cap,
                tc.kv_write_off,
                tc.offset,
                rope_theta,
                eps,
            );
        }
        std.debug.print(
            "[qkv-prep-bf16] PASS S={d} joined={} off={d} kv_cap={d} kv_off={d}\n",
            .{ tc.s, tc.joined, tc.offset, tc.kv_cap, tc.kv_write_off },
        );
    }

    // 4. Live GPU core-math mutant suite covering oq, ok, ov + direct KV cache written_mask!
    {
        try arena.reset();
        const s_u32: u32 = 64;
        const kv_cap: u32 = 160;
        const kv_off: u32 = 32;
        const offset: i32 = 32;

        const qkvi = try arena.allocTensor(&.{ @intCast(s_u32), 9856 }, .bfloat16);
        const qn = try arena.allocTensor(&.{256}, .bfloat16);
        const kn = try arena.allocTensor(&.{256}, .bfloat16);
        fillDeterministicBf16(qkvi.hostSlice(u16).?, 0xBEEF_1280, 1.5);
        fillDeterministicBf16(qn.hostSlice(u16).?, 0xBEEF_1281, 0.75);
        fillDeterministicBf16(kn.hostSlice(u16).?, 0xBEEF_1282, 0.75);

        const oq_v1 = try allocGuardedTensor(&arena, &.{ 1, 16, @intCast(s_u32), 256 }, .bfloat16, false);
        const ok_v1 = try allocGuardedTensor(&arena, &.{ 1, 2, @intCast(kv_cap), 256 }, .bfloat16, false);
        const ov_v1 = try allocGuardedTensor(&arena, &.{ 1, 2, @intCast(kv_cap), 256 }, .bfloat16, false);
        const oq_v2 = try allocGuardedTensor(&arena, &.{ 1, 16, @intCast(s_u32), 256 }, .bfloat16, true);
        const ok_v2 = try allocGuardedTensor(&arena, &.{ 1, 2, @intCast(kv_cap), 256 }, .bfloat16, true);
        const ov_v2 = try allocGuardedTensor(&arena, &.{ 1, 2, @intCast(kv_cap), 256 }, .bfloat16, true);

        // Populate v1 reference outputs via clean production dispatch (already cross-checked above).
        {
            var cb = try ctx.beginCommandBuffer(false);
            defer cb.release();
            var enc = try cb.beginComputeConcurrent();
            _ = try qsa.encodeAttnPrefillQkvPrepKvBf16(ctx.dev, &ctx.pipelines, &enc, .{
                .q_proj = qkvi,
                .k_proj = qkvi,
                .v_proj = qkvi,
                .q_norm = qn,
                .k_norm = kn,
                .oq = oq_v1.view,
                .ok = ok_v1.view,
                .ov = ov_v1.view,
                .offset = offset,
                .rope_theta = rope_theta,
                .eps = eps,
                .k_col_off = 8192,
                .v_col_off = 8704,
                .kv_write_off = kv_off,
            });
            enc.end();
            _ = try cb.commitAndWait();
        }
        try verifyQkvPrepOracleCpuF64(
            qkvi.hostSlice(u16).?,
            qkvi.hostSlice(u16).?,
            qkvi.hostSlice(u16).?,
            qn.hostSlice(u16).?,
            kn.hostSlice(u16).?,
            oq_v1.view.hostSlice(u16).?,
            ok_v1.view.hostSlice(u16).?,
            ov_v1.view.hostSlice(u16).?,
            s_u32,
            9856,
            9856,
            8192,
            9856,
            8704,
            kv_cap,
            kv_off,
            offset,
            rope_theta,
            eps,
        );

        const kv_mask = try allocator.alloc(bool, 2 * @as(usize, kv_cap) * 256);
        defer allocator.free(kv_mask);
        @memset(kv_mask, false);
        for (0..2) |hk| {
            for (kv_off .. kv_off + s_u32) |pos| {
                const row = (hk * @as(usize, kv_cap) + pos) * 256;
                @memset(kv_mask[row .. row + 256], true);
            }
        }

        const MutCtx = struct {
            qkvi: qs.Tensor,
            qn: qs.Tensor,
            kn: qs.Tensor,
            oq: qs.Tensor,
            ok: qs.Tensor,
            ov: qs.Tensor,
        };
        const dispatchMut = struct {
            fn f(c: *qs.Context, pso: qs.Pipeline, mc: MutCtx) !void {
                var cb = try c.beginCommandBuffer(false);
                defer cb.release();
                var enc = try cb.beginComputeConcurrent();
                _ = try qsa.attn_prefill_qkv_prep.encodeAttnPrefillQkvPrepKvBf16WithPso(&enc, pso, .{
                    .q_proj = mc.qkvi,
                    .k_proj = mc.qkvi,
                    .v_proj = mc.qkvi,
                    .q_norm = mc.qn,
                    .k_norm = mc.kn,
                    .oq = mc.oq,
                    .ok = mc.ok,
                    .ov = mc.ov,
                    .offset = offset,
                    .rope_theta = rope_theta,
                    .eps = eps,
                    .k_col_off = 8192,
                    .v_col_off = 8704,
                    .kv_write_off = kv_off,
                });
                enc.end();
                _ = try cb.commitAndWait();
            }
        }.f;

        const out_pairs = [_]harness.OutputPair{
            .{ .name = "qkv_prep_bf16.oq", .v1 = oq_v1, .v2 = oq_v2 },
            .{ .name = "qkv_prep_bf16.ok", .v1 = ok_v1, .v2 = ok_v2, .written_mask = kv_mask },
            .{ .name = "qkv_prep_bf16.ov", .v1 = ov_v1, .v2 = ov_v2, .written_mask = kv_mask },
        };
        const muts = [_]harness.MutantExpectation{
            .{
                .patch = .{
                    .name = "qkv_prep_bf16_q_rope_sign_flip",
                    .site_class = .sign_or_scale,
                    .needle = "q0_bf = bfloat4(\n                bfloat(nlo.x * c0.x - plo.x * s0.x),",
                    .replacement = "q0_bf = bfloat4(\n                bfloat(nlo.x * c0.x + plo.x * s0.x),",
                },
                .killed_outputs = &.{.{ .output_idx = 0, .min_kills = 1 }},
                .unchanged_outputs = &.{ 1, 2 },
            },
            .{
                .patch = .{
                    .name = "qkv_prep_bf16_k_norm_scale_2x",
                    .site_class = .reduction,
                    .needle = "float(bfloat(wv0[0] * bfloat(xlo.x * inv))),",
                    .replacement = "float(bfloat(wv0[0] * bfloat(xlo.x * inv * 2.0f))),",
                },
                .killed_outputs = &.{.{ .output_idx = 1, .min_kills = 1 }},
                .unchanged_outputs = &.{ 0, 2 },
            },
            .{
                .patch = .{
                    .name = "qkv_prep_bf16_v_col_shift",
                    .site_class = .indexing,
                    .needle = "v_proj + (size_t)tok_abs * (size_t)v_s1 + ((size_t)v_col_off + (size_t)hk_idx * 256ul);",
                    .replacement = "v_proj + (size_t)tok_abs * (size_t)v_s1 + ((size_t)v_col_off + (size_t)hk_idx * 256ul + 8ul);",
                },
                .killed_outputs = &.{.{ .output_idx = 2, .min_kills = 1 }},
                .unchanged_outputs = &.{ 0, 1 },
            },
        };
        try harness.runGpuMutantSuite(
            MutCtx,
            allocator,
            &ctx,
            "qsa_attn_prefill_qkv_prep_kv_bf16",
            fusion_gen.qsa_attn_prefill_qkv_prep_kv_bf16_metal_fn,
            fusion_gen.qsa_attn_prefill_qkv_prep_kv_bf16_metal_msl,
            fusion_gen.qsa_attn_prefill_qkv_prep_kv_bf16_metal_math_mode,
            &out_pairs,
            &muts,
            .{ .qkvi = qkvi, .qn = qn, .kn = kn, .oq = oq_v2.view, .ok = ok_v2.view, .ov = ov_v2.view },
            dispatchMut,
        );
    }
}

test "gpu-qkv-df2-ring-parity: Part B DFlash2 kv_norm_rope circular-ring Store 0-ULP + 2 live GPU mutants" {
    const allocator = std.testing.allocator;
    var ctx = try qs.Context.init(allocator);
    defer ctx.deinit();
    if (ctx.dev.vt.kind != .metal) return error.SkipZigTest;

    var arena = try ctx.createArena(128 * 1024 * 1024);
    defer arena.deinit();

    const contig_pso = try ctx.pipelines.getOrCompileBundle(ctx.dev, dflash2.kv_norm_rope_bundle);
    const ring_pso = try ctx.pipelines.getOrCompileBundle(ctx.dev, dflash2.kv_norm_rope_ring_bundle);

    const eps: f32 = 1e-6;
    const rope_theta: f32 = 10_000_000.0;
    const hkv: usize = dflash2.graphs.SUPPORTED_HKV;
    const head_dim: usize = dflash2.graphs.SUPPORTED_HEAD_DIM;

    const RingCase = struct {
        ring_cap: u32,
        write_start: u32,
        b_len: u32,
        pos_arr_b_len: u32,
        base_pos: i32,
    };
    const cases = [_]RingCase{
        // Single-row decode (non-wrap)
        .{ .ring_cap = 64, .write_start = 0, .b_len = 1, .pos_arr_b_len = 1, .base_pos = 42 },
        // Mid-ring non-wrap
        .{ .ring_cap = 64, .write_start = 17, .b_len = 7, .pos_arr_b_len = 7, .base_pos = 1024 },
        // Wrap across ring_cap boundary
        .{ .ring_cap = 64, .write_start = 61, .b_len = 8, .pos_arr_b_len = 8, .base_pos = 2045 },
        // Start at exact last slot (ring_cap - 1)
        .{ .ring_cap = 64, .write_start = 63, .b_len = 5, .pos_arr_b_len = 5, .base_pos = 511 },
        // Full-ring wrap (b_len == ring_cap)
        .{ .ring_cap = 64, .write_start = 37, .b_len = 64, .pos_arr_b_len = 64, .base_pos = 100 },
        // Production DFlash2 window size (2048) wrapping across end
        .{ .ring_cap = 2048, .write_start = 2043, .b_len = 12, .pos_arr_b_len = 12, .base_pos = 17720 },
        // Dynamic GPU b_len < grid.y (trailing rows must not be written!)
        .{ .ring_cap = 64, .write_start = 62, .b_len = 8, .pos_arr_b_len = 3, .base_pos = 777 },
    };

    for (cases, 0..) |tc, ci| {
        try arena.reset();
        const b_i32: i32 = @intCast(tc.b_len);
        const cap_i32: i32 = @intCast(tc.ring_cap);

        const kv = try arena.allocTensor(&.{ b_i32, @intCast(2 * hkv * head_dim) }, .bfloat16);
        const k_norm = try arena.allocTensor(&.{@intCast(head_dim)}, .bfloat16);
        const pos_arr = try arena.allocTensor(&.{2}, .int32);
        fillDeterministicBf16(kv.hostSlice(u16).?, 0xDF20_0001 +% @as(u64, ci) * 31, 1.5);
        fillDeterministicBf16(k_norm.hostSlice(u16).?, 0xDF20_0002 +% @as(u64, ci) * 31, 0.75);
        const ps = pos_arr.hostSlice(i32).?;
        ps[0] = tc.base_pos;
        ps[1] = @intCast(tc.pos_arr_b_len);

        // Reference contiguous outputs (using untouched `dflash2_kv_norm_rope_bf16`)
        const k_contig = try arena.allocTensor(&.{ @intCast(hkv), b_i32, @intCast(head_dim) }, .bfloat16);
        const v_contig = try arena.allocTensor(&.{ @intCast(hkv), b_i32, @intCast(head_dim) }, .bfloat16);
        @memset(k_contig.hostSlice(u16).?, harness.SENTINEL_BF16_V1);
        @memset(v_contig.hostSlice(u16).?, harness.SENTINEL_BF16_V1);

        // Guarded circular-ring outputs
        const k_ring = try allocGuardedTensor(&arena, &.{ @intCast(hkv), cap_i32, @intCast(head_dim) }, .bfloat16, true);
        const v_ring = try allocGuardedTensor(&arena, &.{ @intCast(hkv), cap_i32, @intCast(head_dim) }, .bfloat16, true);

        {
            var cb = try ctx.beginCommandBuffer(false);
            defer cb.release();
            var enc = try cb.beginComputeConcurrent();
            try dflash2.encodeKvNormRopeWithPso(
                &enc,
                contig_pso,
                .{ .b_len = tc.b_len, .eps = eps, .rope_theta = rope_theta },
                kv,
                k_norm,
                pos_arr,
                k_contig,
                v_contig,
            );
            try dflash2.encodeKvNormRopeRingWithPso(
                &enc,
                ring_pso,
                .{
                    .b_len = tc.b_len,
                    .write_start = tc.write_start,
                    .ring_cap = tc.ring_cap,
                    .eps = eps,
                    .rope_theta = rope_theta,
                },
                kv,
                k_norm,
                pos_arr,
                k_ring.view,
                v_ring.view,
            );
            enc.end();
            _ = try cb.commitAndWait();
        }

        try harness.assertGuardTailUntouched(k_ring);
        try harness.assertGuardTailUntouched(v_ring);

        // Build written-slot lookup and verify 0-ULP match on every written slot + sentinel on every unwritten slot.
        const slot_src = try allocator.alloc(?u32, tc.ring_cap);
        defer allocator.free(slot_src);
        @memset(slot_src, null);
        for (0..tc.pos_arr_b_len) |t| {
            const dst_row = (tc.write_start + @as(u32, @intCast(t))) % tc.ring_cap;
            slot_src[dst_row] = @intCast(t);
        }

        const kc = k_contig.hostSlice(u16).?;
        const vc = v_contig.hostSlice(u16).?;
        const kr = k_ring.view.hostSlice(u16).?;
        const vr = v_ring.view.hostSlice(u16).?;
        for (0..hkv) |hi| {
            for (0..tc.ring_cap) |r| {
                const dst_off = (hi * @as(usize, tc.ring_cap) + r) * head_dim;
                if (slot_src[r]) |t_src| {
                    // Contiguous kernel indexes by `pos_arr[1]` as its inner row stride!
                    const src_off = (hi * @as(usize, tc.pos_arr_b_len) + @as(usize, t_src)) * head_dim;
                    try std.testing.expectEqualSlices(u16, kc[src_off .. src_off + head_dim], kr[dst_off .. dst_off + head_dim]);
                    try std.testing.expectEqualSlices(u16, vc[src_off .. src_off + head_dim], vr[dst_off .. dst_off + head_dim]);
                } else {
                    for (kr[dst_off .. dst_off + head_dim], vr[dst_off .. dst_off + head_dim]) |kv_val, vv_val| {
                        try std.testing.expectEqual(harness.SENTINEL_BF16_V2, kv_val);
                        try std.testing.expectEqual(harness.SENTINEL_BF16_V2, vv_val);
                    }
                }
            }
        }
        std.debug.print(
            "[df2-kv-ring] PASS cap={d} write_start={d} b_len={d} pos_b={d} base_pos={d}\n",
            .{ tc.ring_cap, tc.write_start, tc.b_len, tc.pos_arr_b_len, tc.base_pos },
        );
    }

    // Live GPU core-math mutant suite on wrapping write (`ring_cap=64, write_start=60, b_len=8`)
    // against untouched contiguous sibling + CPU circular scatter!
    {
        try arena.reset();
        const ring_cap: u32 = 64;
        const write_start: u32 = 60;
        const b_len: u32 = 8;
        const base_pos: i32 = 1234;

        const kv = try arena.allocTensor(&.{ @intCast(b_len), @intCast(2 * hkv * head_dim) }, .bfloat16);
        const k_norm = try arena.allocTensor(&.{@intCast(head_dim)}, .bfloat16);
        const pos_arr = try arena.allocTensor(&.{2}, .int32);
        fillDeterministicBf16(kv.hostSlice(u16).?, 0xDF20_CAFE, 1.5);
        fillDeterministicBf16(k_norm.hostSlice(u16).?, 0xDF20_BABE, 0.75);
        const ps = pos_arr.hostSlice(i32).?;
        ps[0] = base_pos;
        ps[1] = @intCast(b_len);

        const k_contig = try arena.allocTensor(&.{ @intCast(hkv), @intCast(b_len), @intCast(head_dim) }, .bfloat16);
        const v_contig = try arena.allocTensor(&.{ @intCast(hkv), @intCast(b_len), @intCast(head_dim) }, .bfloat16);
        {
            var cb = try ctx.beginCommandBuffer(false);
            defer cb.release();
            var enc = try cb.beginComputeConcurrent();
            try dflash2.encodeKvNormRopeWithPso(
                &enc,
                contig_pso,
                .{ .b_len = b_len, .eps = eps, .rope_theta = rope_theta },
                kv,
                k_norm,
                pos_arr,
                k_contig,
                v_contig,
            );
            enc.end();
            _ = try cb.commitAndWait();
        }

        const k_ring_v1 = try allocGuardedTensor(&arena, &.{ @intCast(hkv), @intCast(ring_cap), @intCast(head_dim) }, .bfloat16, false);
        const v_ring_v1 = try allocGuardedTensor(&arena, &.{ @intCast(hkv), @intCast(ring_cap), @intCast(head_dim) }, .bfloat16, false);
        const k_ring_v2 = try allocGuardedTensor(&arena, &.{ @intCast(hkv), @intCast(ring_cap), @intCast(head_dim) }, .bfloat16, true);
        const v_ring_v2 = try allocGuardedTensor(&arena, &.{ @intCast(hkv), @intCast(ring_cap), @intCast(head_dim) }, .bfloat16, true);

        const mask = try allocator.alloc(bool, hkv * @as(usize, ring_cap) * head_dim);
        defer allocator.free(mask);
        @memset(mask, false);

        const kc = k_contig.hostSlice(u16).?;
        const vc = v_contig.hostSlice(u16).?;
        const kr1 = k_ring_v1.view.hostSlice(u16).?;
        const vr1 = v_ring_v1.view.hostSlice(u16).?;
        for (0..hkv) |hi| {
            for (0..b_len) |t| {
                const dst_row = (write_start + @as(u32, @intCast(t))) % ring_cap;
                const src_off = (hi * @as(usize, b_len) + t) * head_dim;
                const dst_off = (hi * @as(usize, ring_cap) + @as(usize, dst_row)) * head_dim;
                @memcpy(kr1[dst_off .. dst_off + head_dim], kc[src_off .. src_off + head_dim]);
                @memcpy(vr1[dst_off .. dst_off + head_dim], vc[src_off .. src_off + head_dim]);
                @memset(mask[dst_off .. dst_off + head_dim], true);
            }
        }

        const MutCtx = struct {
            kv: qs.Tensor,
            k_norm: qs.Tensor,
            pos_arr: qs.Tensor,
            k_ring: qs.Tensor,
            v_ring: qs.Tensor,
        };
        const dispatchMut = struct {
            fn f(c: *qs.Context, pso: qs.Pipeline, mc: MutCtx) !void {
                var cb = try c.beginCommandBuffer(false);
                defer cb.release();
                var enc = try cb.beginComputeConcurrent();
                try dflash2.encodeKvNormRopeRingWithPso(
                    &enc,
                    pso,
                    .{
                        .b_len = b_len,
                        .write_start = write_start,
                        .ring_cap = ring_cap,
                        .eps = eps,
                        .rope_theta = rope_theta,
                    },
                    mc.kv,
                    mc.k_norm,
                    mc.pos_arr,
                    mc.k_ring,
                    mc.v_ring,
                );
                enc.end();
                _ = try cb.commitAndWait();
            }
        }.f;

        const out_pairs = [_]harness.OutputPair{
            .{ .name = "df2_kv_ring.k_ring", .v1 = k_ring_v1, .v2 = k_ring_v2, .written_mask = mask },
            .{ .name = "df2_kv_ring.v_ring", .v1 = v_ring_v1, .v2 = v_ring_v2, .written_mask = mask },
        };
        const muts = [_]harness.MutantExpectation{
            .{
                .patch = .{
                    .name = "df2_kv_ring_wrap_xor1",
                    .site_class = .indexing,
                    .needle = "const uint dst_row = (raw >= ring_cap) ? (raw - ring_cap) : raw;",
                    .replacement = "const uint dst_row = ((raw >= ring_cap) ? (raw - ring_cap) : raw) ^ 1u;",
                },
                .killed_outputs = &.{ .{ .output_idx = 0, .min_kills = 1 }, .{ .output_idx = 1, .min_kills = 1 } },
            },
            .{
                .patch = .{
                    .name = "df2_kv_ring_k_rope_sign_flip",
                    .site_class = .sign_or_scale,
                    .needle = "dst[i] = bfloat(a * ca - bv * sa);",
                    .replacement = "dst[i] = bfloat(a * ca + bv * sa);",
                },
                .killed_outputs = &.{.{ .output_idx = 0, .min_kills = 1 }},
                .unchanged_outputs = &.{1},
            },
        };
        try harness.runGpuMutantSuite(
            MutCtx,
            allocator,
            &ctx,
            "dflash2_kv_norm_rope_ring_bf16",
            fusion_gen.dflash2_kv_norm_rope_ring_bf16_metal_fn,
            fusion_gen.dflash2_kv_norm_rope_ring_bf16_metal_msl,
            fusion_gen.dflash2_kv_norm_rope_ring_bf16_metal_math_mode,
            &out_pairs,
            &muts,
            .{ .kv = kv, .k_norm = k_norm, .pos_arr = pos_arr, .k_ring = k_ring_v2.view, .v_ring = v_ring_v2.view },
            dispatchMut,
        );
    }
}
