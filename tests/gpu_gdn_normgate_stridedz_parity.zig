// SPDX-License-Identifier: Apache-2.0
//! Live GPU parity, repeatability, and compiled shader-mutant gate for
//! `gdn_bf16_norm_gate_strided_z_bf16` (`encodeBf16GdnNormGateStridedZ` on
//! `GdnBf16NormGateCore` + `GdnBf16NormGateStridedZLoader`, TG=32, 1 head/TG, `mlx_safe`):
//!
//! 1. Joined `qkvz` strided-Z prefill shapes (`HV=32, D=128, z_stride=12288, z_off=8192`)
//!    across `M in {1, 4, 16, 64, 257}` (rank-2/3 `z_buf`, rank-3/4 `y_in`/`y_out`) with
//!    poisoned `[0..8192)` non-Z prefix vs `f64` oracle AND vs `encodeBf16GdnNormGate` on
//!    extracted `z`, plus back-to-back 0-ULP repeatability and guard-tail verification.
//! 2. Standalone contiguous `z` (`z_off=0`), non-multiple-of-4 `HV in {1, 3, 5}`, generic
//!    arbitrary `head_dim in {64, 193, 256}` fallback, and unaligned `z_off`/`z_stride` at
//!    `head_dim=128` fallback — verifying `<= 1 BF16 ULP` vs `f64` oracle and exact 0-ULP vs
//!    `encodeBf16GdnNormGate` on the scalar fallback.
//! 3. Three live compiled GPU shader mutants killed:
//!    - Fast path (`D=128`): sigmoid sign flip (`metal::precise::exp(-zv4.x)` -> `exp(zv4.x)`).
//!    - Fast path (`D=128`): dropped `z_off` (`return p.qs__op_z_off;` -> `return 0u;`).
//!    - Generic fallback (`D=64`): sigmoid sign flip (`metal::precise::exp(-z_val)` -> `exp(z_val)`).

const std = @import("std");
const qs = @import("quicksilver");
const gdn = @import("turbonax_gdn");
const fusion_gen = @import("turbonax_fusion_generated");
const harness = @import("gpu_gate_harness.zig");

fn bf16Ordered(bits: u16) i32 {
    if ((bits & 0x8000) != 0) {
        return -@as(i32, @intCast(bits & 0x7FFF));
    }
    return @intCast(bits & 0x7FFF);
}

fn bf16UlpDiff(a: u16, b: u16) u32 {
    if (a == b) return 0;
    const fa = harness.bf16BitsToF32(a);
    const fb = harness.bf16BitsToF32(b);
    if (!std.math.isFinite(fa) or !std.math.isFinite(fb)) return std.math.maxInt(u32);
    return @intCast(@abs(bf16Ordered(a) - bf16Ordered(b)));
}

fn runUniquePatch(
    allocator: std.mem.Allocator,
    src: []const u8,
    needle: []const u8,
    repl: []const u8,
) ![]u8 {
    const first = std.mem.indexOf(u8, src, needle) orelse return error.MutantNeedleNotFound;
    if (std.mem.indexOfPos(u8, src, first + 1, needle) != null) return error.MutantNeedleNotUnique;
    return std.mem.replaceOwned(u8, allocator, src, needle, repl);
}

fn verifyAgainstF64Oracle(
    m_rows: u32,
    hv: u32,
    head_dim: u32,
    z_stride: u32,
    z_off: u32,
    eps: f32,
    y_b: []const u16,
    z_buf_b: []const u16,
    nw_b: []const u16,
    got_b: []const u16,
) !u32 {
    var max_ulp: u32 = 0;
    for (0..m_rows) |row| {
        for (0..hv) |h| {
            const y_base = (row * hv + h) * head_dim;
            const z_base = row * z_stride + z_off + h * head_dim;
            var ssq: f64 = 0.0;
            for (0..head_dim) |d| {
                const yf: f64 = harness.bf16BitsToF32(y_b[y_base + d]);
                ssq += yf * yf;
            }
            const inv_rms = 1.0 / @sqrt(ssq / @as(f64, @floatFromInt(head_dim)) + @as(f64, eps));
            for (0..head_dim) |d| {
                const yf: f64 = harness.bf16BitsToF32(y_b[y_base + d]);
                const zf: f64 = harness.bf16BitsToF32(z_buf_b[z_base + d]);
                const wf: f64 = harness.bf16BitsToF32(nw_b[d]);
                const sig = 1.0 / (1.0 + @exp(-zf));
                const ref_u16 = harness.f32ToBf16Bits(@floatCast((yf * inv_rms * wf) * sig));
                const ulp = bf16UlpDiff(ref_u16, got_b[y_base + d]);
                if (ulp > max_ulp) max_ulp = ulp;
                try std.testing.expect(ulp <= 1);
            }
        }
    }
    return max_ulp;
}

test "gpu-gdn-normgate-stridedz-parity: joined qkvz (z_stride=12288, z_off=8192) vs f64 oracle & contiguous reference" {
    const allocator = std.testing.allocator;
    var ctx = try qs.Context.init(allocator);
    defer ctx.deinit();

    const hv: u32 = 32;
    const head_dim: u32 = 128;
    const z_stride: u32 = 12288;
    const z_off: u32 = 8192;
    const eps: f32 = 1e-6;

    const cases = [_]struct { m: u32, rank4_y: bool, rank3_z: bool }{
        .{ .m = 1, .rank4_y = false, .rank3_z = false },
        .{ .m = 1, .rank4_y = true, .rank3_z = true },
        .{ .m = 4, .rank4_y = false, .rank3_z = false },
        .{ .m = 16, .rank4_y = true, .rank3_z = true },
        .{ .m = 64, .rank4_y = false, .rank3_z = false },
        .{ .m = 257, .rank4_y = false, .rank3_z = false },
    };

    for (cases) |tc| {
        var arena = try ctx.createArena(64 * 1024 * 1024);
        defer arena.deinit();

        const y_shape_3 = [_]i32{ @intCast(tc.m), @intCast(hv), @intCast(head_dim) };
        const y_shape_4 = [_]i32{ 1, @intCast(tc.m), @intCast(hv), @intCast(head_dim) };
        const z_shape_2 = [_]i32{ @intCast(tc.m), @intCast(z_stride) };
        const z_shape_3 = [_]i32{ 1, @intCast(tc.m), @intCast(z_stride) };

        const y_in = try arena.allocTensor(if (tc.rank4_y) &y_shape_4 else &y_shape_3, .bfloat16);
        const y_in_r3 = try arena.allocTensor(&y_shape_3, .bfloat16);
        const qkvz = try arena.allocTensor(if (tc.rank3_z) &z_shape_3 else &z_shape_2, .bfloat16);
        const z_contig = try arena.allocTensor(&y_shape_3, .bfloat16);
        const nw = try arena.allocTensor(&.{@intCast(head_dim)}, .bfloat16);

        harness.fillDeterministicBf16(y_in.hostSlice(u16).?, 0x1280_0001 +% tc.m, 1.3);
        @memcpy(y_in_r3.hostSlice(u16).?, y_in.hostSlice(u16).?);
        harness.fillDeterministicBf16(nw.hostSlice(u16).?, 0x1280_0002 +% tc.m, 0.9);

        // Poison [0..z_off) in every row with NaN/large values so any z_off/z_stride bug explodes.
        const qkvz_u16 = qkvz.hostSlice(u16).?;
        const z_contig_u16 = z_contig.hostSlice(u16).?;
        const z_row_elems: usize = @as(usize, hv) * @as(usize, head_dim);
        harness.fillDeterministicBf16(z_contig_u16, 0x1280_0003 +% tc.m, 1.8);
        for (0..tc.m) |row| {
            const row_base = row * z_stride;
            for (0..z_off) |col| {
                qkvz_u16[row_base + col] = if ((col & 1) == 0) 0x7FC1 else 0x461C; // qNaN / ~10000
            }
            @memcpy(
                qkvz_u16[row_base + z_off .. row_base + z_off + z_row_elems],
                z_contig_u16[row * z_row_elems .. (row + 1) * z_row_elems],
            );
        }

        const out_strided = try harness.allocGuardedTensor(
            &arena,
            if (tc.rank4_y) &y_shape_4 else &y_shape_3,
            .bfloat16,
            true,
        );
        const out_strided_rep = try harness.allocGuardedTensor(
            &arena,
            if (tc.rank4_y) &y_shape_4 else &y_shape_3,
            .bfloat16,
            true,
        );
        const out_ref = try harness.allocGuardedTensor(&arena, &y_shape_3, .bfloat16, true);
        const out_fb = try harness.allocGuardedTensor(&arena, &y_shape_3, .bfloat16, true);

        // Unaligned copy of identical `z` (`z_stride_u = z_stride + 2`, `z_off_u = z_off + 1`)
        // forces the `.mlx_safe` scalar strided loop (identical to contiguous loader's reduction)
        // so we prove strict 0-ULP O1 reduction parity between fast path and scalar path at ALL M.
        const z_stride_u: u32 = z_stride + 2;
        const z_off_u: u32 = z_off + 1;
        const qkvz_unaligned = try arena.allocTensor(&.{ @intCast(tc.m), @intCast(z_stride_u) }, .bfloat16);
        const qkvz_u_u16 = qkvz_unaligned.hostSlice(u16).?;
        @memset(qkvz_u_u16, 0x7FC1);
        for (0..tc.m) |row| {
            const row_base_u = row * z_stride_u;
            @memcpy(
                qkvz_u_u16[row_base_u + z_off_u .. row_base_u + z_off_u + z_row_elems],
                z_contig_u16[row * z_row_elems .. (row + 1) * z_row_elems],
            );
        }

        // Run strided-Z fast path twice (repeatability) + `.mlx_safe` scalar fallback + legacy `.fast` contiguous baseline
        var cb = try ctx.beginCommandBuffer(false);
        var enc = try cb.beginCompute();
        const res1 = try gdn.encodeBf16GdnNormGateStridedZ(ctx.dev, &ctx.pipelines, &enc, .{
            .y_in = y_in,
            .z_buf = qkvz,
            .norm_w = nw,
            .y_out = out_strided.view,
            .z_off = z_off,
            .eps = eps,
        });
        try std.testing.expectEqual([3]u32{ 32, 1, 1 }, res1.tg);
        try std.testing.expectEqual([3]u32{ hv, tc.m, 1 }, res1.grid);

        _ = try gdn.encodeBf16GdnNormGateStridedZ(ctx.dev, &ctx.pipelines, &enc, .{
            .y_in = y_in,
            .z_buf = qkvz,
            .norm_w = nw,
            .y_out = out_strided_rep.view,
            .z_off = z_off,
            .eps = eps,
        });

        _ = try gdn.encodeBf16GdnNormGateStridedZ(ctx.dev, &ctx.pipelines, &enc, .{
            .y_in = y_in_r3,
            .z_buf = qkvz_unaligned,
            .norm_w = nw,
            .y_out = out_fb.view,
            .z_off = z_off_u,
            .eps = eps,
        });

        const res_ref = try gdn.encodeBf16GdnNormGate(ctx.dev, &ctx.pipelines, &enc, .{
            .y_in = y_in_r3,
            .z_in = z_contig,
            .norm_w = nw,
            .y_out = out_ref.view,
            .eps = eps,
        });
        try std.testing.expectEqual([3]u32{ 32, 1, 1 }, res_ref.tg);
        enc.end();
        _ = try cb.commitAndWait();

        try harness.assertGuardTailUntouched(out_strided);
        try harness.assertGuardTailUntouched(out_strided_rep);
        try harness.assertGuardTailUntouched(out_fb);
        try harness.assertGuardTailUntouched(out_ref);

        const got_s = out_strided.view.hostSlice(u16).?;
        const got_rep = out_strided_rep.view.hostSlice(u16).?;
        const got_fb = out_fb.view.hostSlice(u16).?;
        const got_ref = out_ref.view.hostSlice(u16).?;

        // 0-ULP repeatability
        try std.testing.expectEqualSlices(u16, got_s, got_rep);

        // <= 1 BF16 ULP vs f64 oracle
        _ = try verifyAgainstF64Oracle(tc.m, hv, head_dim, z_stride, z_off, eps, y_in.hostSlice(u16).?, qkvz_u16, nw.hostSlice(u16).?, got_s);

        // Exact 0-ULP between fast path (float4 + shuffle) and `.mlx_safe` scalar strided loop across ALL M (proves O1)
        try std.testing.expectEqualSlices(u16, got_fb, got_s);

        // <= 1 BF16 ULP vs legacy `.fast` contiguous reference (fast-math fdiv folding difference only)
        var max_vs_fast: u32 = 0;
        for (got_s, got_ref) |a, b| {
            const d = bf16UlpDiff(a, b);
            if (d > max_vs_fast) max_vs_fast = d;
            try std.testing.expect(d <= 1);
        }
        std.debug.print(
            "[GDN-NORMGATE-STRIDEDZ] qkvz M={d} r4={any}: PASS (max_ulp_vs_scalar_mlx_safe=0, max_ulp_vs_contig_fast={d}, max_tg={d})\n",
            .{ tc.m, tc.rank4_y, max_vs_fast, res1.metrics.max_total_threads_per_threadgroup },
        );
    }
}

test "gpu-gdn-normgate-stridedz-parity: standalone z, non-mult-4 HV, arbitrary head_dim & unaligned z_off fallbacks" {
    const allocator = std.testing.allocator;
    var ctx = try qs.Context.init(allocator);
    defer ctx.deinit();

    const eps: f32 = 1e-6;

    // A. Standalone [M, HV, D] z_buf (z_off = 0), including M=1 and non-multiple-of-4 HV
    const standalone_cases = [_]struct { m: u32, hv: u32, d: u32 }{
        .{ .m = 1, .hv = 32, .d = 128 },
        .{ .m = 3, .hv = 1, .d = 128 },
        .{ .m = 5, .hv = 3, .d = 128 },
        .{ .m = 7, .hv = 5, .d = 128 },
    };
    for (standalone_cases) |tc| {
        var arena = try ctx.createArena(8 * 1024 * 1024);
        defer arena.deinit();

        const y_in = try arena.allocTensor(&.{ @intCast(tc.m), @intCast(tc.hv), @intCast(tc.d) }, .bfloat16);
        const z_in = try arena.allocTensor(&.{ @intCast(tc.m), @intCast(tc.hv), @intCast(tc.d) }, .bfloat16);
        const nw = try arena.allocTensor(&.{@intCast(tc.d)}, .bfloat16);
        harness.fillDeterministicBf16(y_in.hostSlice(u16).?, 0x2280_0001 +% tc.hv, 1.1);
        harness.fillDeterministicBf16(z_in.hostSlice(u16).?, 0x2280_0002 +% tc.hv, 1.6);
        harness.fillDeterministicBf16(nw.hostSlice(u16).?, 0x2280_0003 +% tc.hv, 0.85);

        const out_g = try harness.allocGuardedTensor(&arena, &.{ @intCast(tc.m), @intCast(tc.hv), @intCast(tc.d) }, .bfloat16, true);
        var cb = try ctx.beginCommandBuffer(false);
        var enc = try cb.beginCompute();
        const res = try gdn.encodeBf16GdnNormGateStridedZ(ctx.dev, &ctx.pipelines, &enc, .{
            .y_in = y_in,
            .z_buf = z_in,
            .norm_w = nw,
            .y_out = out_g.view,
            .z_off = 0,
            .eps = eps,
        });
        try std.testing.expectEqual([3]u32{ 32, 1, 1 }, res.tg);
        try std.testing.expectEqual([3]u32{ tc.hv, tc.m, 1 }, res.grid);
        enc.end();
        _ = try cb.commitAndWait();

        try harness.assertGuardTailUntouched(out_g);
        _ = try verifyAgainstF64Oracle(tc.m, tc.hv, tc.d, tc.hv * tc.d, 0, eps, y_in.hostSlice(u16).?, z_in.hostSlice(u16).?, nw.hostSlice(u16).?, out_g.view.hostSlice(u16).?);
    }

    // B. Generic scalar fallback: arbitrary head_dim (64, 193, 256) + unaligned z_off at head_dim=128
    const fallback_cases = [_]struct { m: u32, hv: u32, d: u32, z_stride: u32, z_off: u32 }{
        .{ .m = 4, .hv = 6, .d = 64, .z_stride = 1024, .z_off = 256 },
        .{ .m = 3, .hv = 5, .d = 193, .z_stride = 1500, .z_off = 117 },
        .{ .m = 2, .hv = 8, .d = 256, .z_stride = 4096, .z_off = 1024 },
        .{ .m = 3, .hv = 4, .d = 128, .z_stride = 602, .z_off = 30 },
    };
    for (fallback_cases) |tc| {
        var arena = try ctx.createArena(16 * 1024 * 1024);
        defer arena.deinit();

        const y_in = try arena.allocTensor(&.{ @intCast(tc.m), @intCast(tc.hv), @intCast(tc.d) }, .bfloat16);
        const z_buf = try arena.allocTensor(&.{ @intCast(tc.m), @intCast(tc.z_stride) }, .bfloat16);
        const z_contig = try arena.allocTensor(&.{ @intCast(tc.m), @intCast(tc.hv), @intCast(tc.d) }, .bfloat16);
        const nw = try arena.allocTensor(&.{@intCast(tc.d)}, .bfloat16);
        harness.fillDeterministicBf16(y_in.hostSlice(u16).?, 0x3280_0001 +% tc.d, 1.2);
        harness.fillDeterministicBf16(z_contig.hostSlice(u16).?, 0x3280_0002 +% tc.d, 1.7);
        harness.fillDeterministicBf16(nw.hostSlice(u16).?, 0x3280_0003 +% tc.d, 0.95);

        const z_buf_u16 = z_buf.hostSlice(u16).?;
        const z_contig_u16 = z_contig.hostSlice(u16).?;
        const z_row_elems: usize = @as(usize, tc.hv) * @as(usize, tc.d);
        @memset(z_buf_u16, 0x7FC1); // poison prefix and suffix with qNaN
        for (0..tc.m) |row| {
            const row_base = row * tc.z_stride;
            @memcpy(
                z_buf_u16[row_base + tc.z_off .. row_base + tc.z_off + z_row_elems],
                z_contig_u16[row * z_row_elems .. (row + 1) * z_row_elems],
            );
        }

        const out_strided = try harness.allocGuardedTensor(&arena, &.{ @intCast(tc.m), @intCast(tc.hv), @intCast(tc.d) }, .bfloat16, true);
        const out_ref = try harness.allocGuardedTensor(&arena, &.{ @intCast(tc.m), @intCast(tc.hv), @intCast(tc.d) }, .bfloat16, true);

        var cb = try ctx.beginCommandBuffer(false);
        var enc = try cb.beginCompute();
        _ = try gdn.encodeBf16GdnNormGateStridedZ(ctx.dev, &ctx.pipelines, &enc, .{
            .y_in = y_in,
            .z_buf = z_buf,
            .norm_w = nw,
            .y_out = out_strided.view,
            .z_off = tc.z_off,
            .eps = eps,
        });
        _ = try gdn.encodeBf16GdnNormGate(ctx.dev, &ctx.pipelines, &enc, .{
            .y_in = y_in,
            .z_in = z_contig,
            .norm_w = nw,
            .y_out = out_ref.view,
            .eps = eps,
        });
        enc.end();
        _ = try cb.commitAndWait();

        try harness.assertGuardTailUntouched(out_strided);
        try harness.assertGuardTailUntouched(out_ref);

        // Generic scalar fallback matches contiguous kernel 0-ULP bit-for-bit!
        try std.testing.expectEqualSlices(u16, out_ref.view.hostSlice(u16).?, out_strided.view.hostSlice(u16).?);
        _ = try verifyAgainstF64Oracle(tc.m, tc.hv, tc.d, tc.z_stride, tc.z_off, eps, y_in.hostSlice(u16).?, z_buf_u16, nw.hostSlice(u16).?, out_strided.view.hostSlice(u16).?);
    }
    std.debug.print("[GDN-NORMGATE-STRIDEDZ] standalone + arbitrary head_dim/HV + unaligned z_off fallbacks: PASS\n", .{});
}

test "gpu-gdn-normgate-stridedz-parity: 3 live compiled GPU shader mutants killed" {
    const allocator = std.testing.allocator;
    var ctx = try qs.Context.init(allocator);
    defer ctx.deinit();

    var arena = try ctx.createArena(16 * 1024 * 1024);
    defer arena.deinit();

    const root = gdn.graphs.graph_gdn_bf16_norm_gate_strided_z_bf16.single;

    // Fast path (D=128, joined qkvz z_stride=12288, z_off=8192):
    // Mutant 1: flip sigmoid sign on lane-0 component (`exp(-zv4.x)` -> `exp(zv4.x)`)
    // Mutant 2: drop `z_off` in loader (`return p.qs__op_z_off;` -> `return 0u;`)
    {
        const m: u32 = 4;
        const hv: u32 = 32;
        const d: u32 = 128;
        const z_stride: u32 = 12288;
        const z_off: u32 = 8192;

        const y = try arena.allocTensor(&.{ @intCast(m), @intCast(hv), @intCast(d) }, .bfloat16);
        const qkvz = try arena.allocTensor(&.{ @intCast(m), @intCast(z_stride) }, .bfloat16);
        const nw = try arena.allocTensor(&.{@intCast(d)}, .bfloat16);
        harness.fillDeterministicBf16(y.hostSlice(u16).?, 0x4280_0001, 1.2);
        harness.fillDeterministicBf16(qkvz.hostSlice(u16).?, 0x4280_0002, 1.7);
        harness.fillDeterministicBf16(nw.hostSlice(u16).?, 0x4280_0003, 0.9);

        const out_ok = try arena.allocTensor(&.{ @intCast(m), @intCast(hv), @intCast(d) }, .bfloat16);
        const out_mut = try arena.allocTensor(&.{ @intCast(m), @intCast(hv), @intCast(d) }, .bfloat16);

        var cb = try ctx.beginCommandBuffer(false);
        var enc = try cb.beginCompute();
        _ = try gdn.encodeBf16GdnNormGateStridedZ(ctx.dev, &ctx.pipelines, &enc, .{
            .y_in = y,
            .z_buf = qkvz,
            .norm_w = nw,
            .y_out = out_ok,
            .z_off = z_off,
            .eps = 1e-6,
        });
        enc.end();
        _ = try cb.commitAndWait();

        const fast_mutants = [_]struct { name: []const u8, needle: []const u8, repl: []const u8 }{
            .{ .name = "fast_sigmoid_sign", .needle = "metal::precise::exp(-zv4.x)", .repl = "metal::precise::exp(zv4.x)" },
            .{ .name = "fast_drop_z_off", .needle = "return p.qs__op_z_off;", .repl = "return 0u;" },
        };

        for (fast_mutants) |mut| {
            const mut_msl = try runUniquePatch(allocator, fusion_gen.gdn_bf16_norm_gate_strided_z_bf16_metal_msl, mut.needle, mut.repl);
            defer allocator.free(mut_msl);
            // Use `getOrCompile` (full content hash), never `getOrCompileBundle` (static pointer+len hash),
            // because `mut_msl` is heap-allocated and freed per iteration.
            const pso = try ctx.pipelines.getOrCompile(
                ctx.dev,
                mut_msl,
                fusion_gen.gdn_bf16_norm_gate_strided_z_bf16_metal_fn,
                fusion_gen.gdn_bf16_norm_gate_strided_z_bf16_metal_math_mode,
            );
            const facts: qs.op_contract.Facts(gdn.bf16_norm_gate.Bf16GdnNormGateStridedZArg) = .init(.{
                .y_in = y.facts(),
                .z_buf = qkvz.facts(),
                .norm_w = nw.facts(),
                .y_out = out_mut.facts(),
            });
            const v = try qs.op_contract.validate(&gdn.bf16_norm_gate.BF16_GDN_NORM_GATE_STRIDED_Z_CONTRACT, .metal, &facts, .{ .z_off = z_off, .eps = 1e-6 });
            const p: gdn.graphs.Bf16GdnNormGateStridedZParams = .{
                .m_rows = m,
                .hv = hv,
                .head_dim = d,
                .eps = 1e-6,
                .z_stride = z_stride,
                .z_off = z_off,
            };
            var cb_m = try ctx.beginCommandBuffer(false);
            var enc_m = try cb_m.beginCompute();
            try enc_m.bindPipeline(v.ticket(), pso);
            try enc_m.setTensorReadOnly(y, comptime gdn.common.bufSlot(root, "y_in"));
            try enc_m.setTensorReadOnly(qkvz, comptime gdn.common.bufSlot(root, "z_buf"));
            try enc_m.setTensorReadOnly(nw, comptime gdn.common.bufSlot(root, "norm_w"));
            try enc_m.setTensor(out_mut, comptime gdn.common.bufSlot(root, "y_out"));
            try enc_m.setValue(gdn.graphs.Bf16GdnNormGateStridedZParams, &p, comptime gdn.common.paramsSlot(root));
            try enc_m.launchThreadgroups(v.ticket(), .{ hv, m, 1 }, .{ 32, 1, 1 });
            enc_m.end();
            _ = try cb_m.commitAndWait();

            var diffs: usize = 0;
            for (out_ok.hostSlice(u16).?, out_mut.hostSlice(u16).?) |a, b| {
                if (a != b) diffs += 1;
            }
            if (diffs == 0) return error.MutantSurvived;
            std.debug.print("[GDN-NORMGATE-STRIDEDZ] mutant {s}: KILLED ({d} diffs)\n", .{ mut.name, diffs });
        }
    }

    // Generic fallback (D=64): Mutant 3 flips sigmoid sign (`exp(-z_val)` -> `exp(z_val)`)
    {
        const m: u32 = 3;
        const hv: u32 = 6;
        const d: u32 = 64;
        const z_stride: u32 = 1024;
        const z_off: u32 = 256;

        const y = try arena.allocTensor(&.{ @intCast(m), @intCast(hv), @intCast(d) }, .bfloat16);
        const z_buf = try arena.allocTensor(&.{ @intCast(m), @intCast(z_stride) }, .bfloat16);
        const nw = try arena.allocTensor(&.{@intCast(d)}, .bfloat16);
        harness.fillDeterministicBf16(y.hostSlice(u16).?, 0x4280_0101, 1.2);
        harness.fillDeterministicBf16(z_buf.hostSlice(u16).?, 0x4280_0102, 1.7);
        harness.fillDeterministicBf16(nw.hostSlice(u16).?, 0x4280_0103, 0.9);

        const out_ok = try arena.allocTensor(&.{ @intCast(m), @intCast(hv), @intCast(d) }, .bfloat16);
        const out_mut = try arena.allocTensor(&.{ @intCast(m), @intCast(hv), @intCast(d) }, .bfloat16);

        var cb = try ctx.beginCommandBuffer(false);
        var enc = try cb.beginCompute();
        _ = try gdn.encodeBf16GdnNormGateStridedZ(ctx.dev, &ctx.pipelines, &enc, .{
            .y_in = y,
            .z_buf = z_buf,
            .norm_w = nw,
            .y_out = out_ok,
            .z_off = z_off,
            .eps = 1e-6,
        });
        enc.end();
        _ = try cb.commitAndWait();

        const mut_msl = try runUniquePatch(allocator, fusion_gen.gdn_bf16_norm_gate_strided_z_bf16_metal_msl, "metal::precise::exp(-z_val)", "metal::precise::exp(z_val)");
        defer allocator.free(mut_msl);
        const pso = try ctx.pipelines.getOrCompile(
            ctx.dev,
            mut_msl,
            fusion_gen.gdn_bf16_norm_gate_strided_z_bf16_metal_fn,
            fusion_gen.gdn_bf16_norm_gate_strided_z_bf16_metal_math_mode,
        );
        const facts: qs.op_contract.Facts(gdn.bf16_norm_gate.Bf16GdnNormGateStridedZArg) = .init(.{
            .y_in = y.facts(),
            .z_buf = z_buf.facts(),
            .norm_w = nw.facts(),
            .y_out = out_mut.facts(),
        });
        const v = try qs.op_contract.validate(&gdn.bf16_norm_gate.BF16_GDN_NORM_GATE_STRIDED_Z_CONTRACT, .metal, &facts, .{ .z_off = z_off, .eps = 1e-6 });
        const p: gdn.graphs.Bf16GdnNormGateStridedZParams = .{
            .m_rows = m,
            .hv = hv,
            .head_dim = d,
            .eps = 1e-6,
            .z_stride = z_stride,
            .z_off = z_off,
        };
        var cb_m = try ctx.beginCommandBuffer(false);
        var enc_m = try cb_m.beginCompute();
        try enc_m.bindPipeline(v.ticket(), pso);
        try enc_m.setTensorReadOnly(y, comptime gdn.common.bufSlot(root, "y_in"));
        try enc_m.setTensorReadOnly(z_buf, comptime gdn.common.bufSlot(root, "z_buf"));
        try enc_m.setTensorReadOnly(nw, comptime gdn.common.bufSlot(root, "norm_w"));
        try enc_m.setTensor(out_mut, comptime gdn.common.bufSlot(root, "y_out"));
        try enc_m.setValue(gdn.graphs.Bf16GdnNormGateStridedZParams, &p, comptime gdn.common.paramsSlot(root));
        try enc_m.launchThreadgroups(v.ticket(), .{ hv, m, 1 }, .{ 32, 1, 1 });
        enc_m.end();
        _ = try cb_m.commitAndWait();

        var diffs: usize = 0;
        for (out_ok.hostSlice(u16).?, out_mut.hostSlice(u16).?) |a, b| {
            if (a != b) diffs += 1;
        }
        if (diffs == 0) return error.MutantSurvived;
        std.debug.print("[GDN-NORMGATE-STRIDEDZ] mutant fallback_sigmoid_sign: KILLED ({d} diffs)\n", .{diffs});
    }
}

test "gpu-gdn-normgate-stridedz-parity: O3/O5 |z| > 90 saturation & NaN propagation (mlx_safe)" {
    const allocator = std.testing.allocator;
    var ctx = try qs.Context.init(allocator);
    defer ctx.deinit();

    var arena = try ctx.createArena(8 * 1024 * 1024);
    defer arena.deinit();

    // Test both fast path (D=128, aligned) and generic fallback (D=64) with |z| > 90 and NaN.
    const cases = [_]struct { d: u32, z_stride: u32, z_off: u32 }{
        .{ .d = 128, .z_stride = 512, .z_off = 128 },
        .{ .d = 64, .z_stride = 256, .z_off = 64 },
    };

    for (cases) |tc| {
        try arena.reset();
        const m: u32 = 1;
        const hv: u32 = 2;
        const y_in = try arena.allocTensor(&.{ @intCast(m), @intCast(hv), @intCast(tc.d) }, .bfloat16);
        const z_buf = try arena.allocTensor(&.{ @intCast(m), @intCast(tc.z_stride) }, .bfloat16);
        const nw = try arena.allocTensor(&.{@intCast(tc.d)}, .bfloat16);
        const out_g = try harness.allocGuardedTensor(&arena, &.{ @intCast(m), @intCast(hv), @intCast(tc.d) }, .bfloat16, true);

        const y_u16 = y_in.hostSlice(u16).?;
        const z_u16 = z_buf.hostSlice(u16).?;
        const nw_u16 = nw.hostSlice(u16).?;
        const one_bf16 = harness.f32ToBf16Bits(1.0);
        @memset(y_u16, one_bf16);
        @memset(nw_u16, one_bf16);
        @memset(z_u16, 0x7FC1); // poison outside [z_off .. z_off + hv*d)

        // Head 0: all finite extreme |z| > 90 (+100, -100, +1000, -1000)
        // Head 1: lane 0..3 contain qNaN, +100, -100, 0.0
        const z_pos100 = harness.f32ToBf16Bits(100.0);
        const z_neg100 = harness.f32ToBf16Bits(-100.0);
        const z_pos1000 = harness.f32ToBf16Bits(1000.0);
        const z_neg1000 = harness.f32ToBf16Bits(-1000.0);
        const z_nan: u16 = 0x7FC0;
        const z_zero: u16 = 0x0000;

        for (0..tc.d) |d| {
            const h0_val: u16 = switch (d & 3) {
                0 => z_pos100,
                1 => z_neg100,
                2 => z_pos1000,
                else => z_neg1000,
            };
            z_u16[tc.z_off + d] = h0_val;

            const h1_val: u16 = switch (d & 3) {
                0 => z_nan,
                1 => z_pos100,
                2 => z_neg100,
                else => z_zero,
            };
            z_u16[tc.z_off + tc.d + d] = h1_val;
        }

        var cb = try ctx.beginCommandBuffer(false);
        var enc = try cb.beginCompute();
        _ = try gdn.encodeBf16GdnNormGateStridedZ(ctx.dev, &ctx.pipelines, &enc, .{
            .y_in = y_in,
            .z_buf = z_buf,
            .norm_w = nw,
            .y_out = out_g.view,
            .z_off = tc.z_off,
            .eps = 1e-6,
        });
        enc.end();
        _ = try cb.commitAndWait();
        try harness.assertGuardTailUntouched(out_g);

        const got = out_g.view.hostSlice(u16).?;
        // For y_in = 1.0, nw = 1.0, eps = 1e-6: inv_rms = 1/sqrt(1 + 1e-6) ~= 0.9999995 -> bf16(1.0)
        for (0..tc.d) |d| {
            const g0 = harness.bf16BitsToF32(got[d]);
            switch (d & 3) {
                0, 2 => {
                    // z = +100 / +1000 -> sigmoid(z) = 1.0
                    try std.testing.expect(std.math.isFinite(g0));
                    try std.testing.expectEqual(one_bf16, got[d]);
                },
                1, 3 => {
                    // z = -100 / -1000 -> exp(-z) = +inf -> 1 / (1 + inf) = 0.0 (NOT NaN!)
                    try std.testing.expect(std.math.isFinite(g0));
                    try std.testing.expectEqual(@as(f32, 0.0), g0);
                },
                else => unreachable,
            }

            const g1 = harness.bf16BitsToF32(got[tc.d + d]);
            switch (d & 3) {
                0 => {
                    // z = qNaN -> must propagate NaN (never swallowed!)
                    try std.testing.expect(std.math.isNan(g1));
                },
                1 => {
                    try std.testing.expect(std.math.isFinite(g1));
                    try std.testing.expectEqual(one_bf16, got[tc.d + d]);
                },
                2 => {
                    try std.testing.expect(std.math.isFinite(g1));
                    try std.testing.expectEqual(@as(f32, 0.0), g1);
                },
                3 => {
                    // z = 0.0 -> sigmoid(0) = 0.5
                    try std.testing.expectEqual(harness.f32ToBf16Bits(0.5), got[tc.d + d]);
                },
                else => unreachable,
            }
        }
    }
    std.debug.print("[GDN-NORMGATE-STRIDEDZ] O3/O5 |z|>90 saturation & NaN propagation (mlx_safe): PASS\n", .{});
}
