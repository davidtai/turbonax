// SPDX-License-Identifier: Apache-2.0
//! Single-Owner Served-Dispatch Per-Row Verification & Count-Weighted A/B/B/A Gate (PR 1).
//!
//! Reads ONLY `tests/generated_served_dispatch_table.zig` (generated directly from
//! `tests/data/qwen4-served-dispatches.tsv`). Zero hand-kept lists, zero compile-time row counts.
//!
//! For every covered row (`row.v2_graph != null`):
//!   1. Compiles the v1 arm directly from this repository's verbatim `src/w8a8/hint8_gemv.metal`
//!      with the exact `row.gemv.?.v1_defines` string from the generated table under `.mlx_safe`.
//!   2. Pre-fills v1 output with sentinel `0x5A5A` and v2 output with distinct sentinel `0xA5A5`
//!      before every launch so any unwritten output element guarantees a mismatch.
//!   3. Checks EVERY output element `0 .. M * N - 1` bit-for-bit (0-ULP, 0 mismatches).
//!   4. Times EVERY recorded `(grid, tg, count)` shape at its served `qwen4_moe` `K` dims using
//!      paired interleaved `A/B/B/A` (42 timed calls/arm) and reports both per-shape results and
//!      the count-weighted aggregate per row.
//!   5. Reports exact per-row coverage across all recorded rows and across the `hint8_gemv` family.

const std = @import("std");
const qs = @import("quicksilver");
const nax_int8 = @import("turbonax_nax_int8");
const table = @import("generated_served_dispatch_table.zig");
const v1_hint8_gemv_src = @embedFile("v1_hint8_gemv_metal");

const SENTINEL_V1: u16 = 0x5A5A;
const SENTINEL_V2: u16 = 0xA5A5;

const ABBA_WARMUP: usize = 2;
const ABBA_ROUNDS: usize = 3;
const ABBA_ITERS_PER_ROUND: usize = 7;
const ABBA_CALLS_PER_ARM: usize = ABBA_ROUNDS * ABBA_ITERS_PER_ROUND * 2; // 42 timed calls/arm

fn f32ToBf16Bits(x: f32) u16 {
    const bits: u32 = @bitCast(x);
    const lsb: u32 = (bits >> 16) & 1;
    const rounded: u32 = bits +% 0x7fff +% lsb;
    return @intCast(rounded >> 16);
}

fn bf16BitsToF32(b: u16) f32 {
    return @bitCast(@as(u32, b) << 16);
}

fn fillDeterministicBf16(dst: []u16, seed: u64) void {
    var st = seed +% 0x9E3779B97F4A7C15;
    for (dst) |*elem| {
        st ^= st >> 12;
        st ^= st << 25;
        st ^= st >> 27;
        const r = st *% 0x2545F4914F6CDD1D;
        const u: f32 = @floatFromInt(r & 0xFFFF);
        const val: f32 = (u / 32768.0) - 1.0;
        elem.* = f32ToBf16Bits(val * 0.75);
    }
}

fn fillDeterministicI8(dst: []i8, seed: u64) void {
    var st = seed +% 0xBF58476D1CE4E5B9;
    for (dst) |*elem| {
        st ^= st >> 12;
        st ^= st << 25;
        st ^= st >> 27;
        const r = st *% 0x94D049BB133111EB;
        const raw: i16 = @intCast((r >> 56) & 0xFF);
        // Range [-127, 127]
        elem.* = @intCast(@mod(raw, 255) - 127);
    }
}

fn fillDeterministicScales(dst: []f32, seed: u64) void {
    var st = seed +% 0x94D049BB133111EB;
    for (dst) |*elem| {
        st ^= st >> 12;
        st ^= st << 25;
        st ^= st >> 27;
        const r = st *% 0x2545F4914F6CDD1D;
        const u: f32 = @floatFromInt(r & 0xFFFF);
        elem.* = 0.002 + (u / 65535.0) * 0.018;
    }
}

/// Builds the verbatim MLX-equivalent Metal kernel source wrapping `src/w8a8/hint8_gemv.metal`
/// with the exact `row.gemv.?.v1_defines` string from the generated dispatch table.
fn buildVerbatimV1Source(
    allocator: std.mem.Allocator,
    fn_name: []const u8,
    gemv: table.GemvSpec,
) ![]u8 {
    var aw: std.Io.Writer.Allocating = .init(allocator);
    errdefer aw.deinit();
    const w = &aw.writer;
    try w.writeAll(
        "#include <metal_stdlib>\n" ++
            "#include <metal_simdgroup>\n" ++
            "using namespace metal;\n",
    );
    try w.writeAll(gemv.v1_defines);
    try w.print(
        "struct V1GemvShape {{ int n_dim; int k_dim; }};\n" ++
            "template <int BM, int B_BLK, typename XT, typename TY>\n" ++
            "kernel void v1_hint8_gemv_tmpl(\n" ++
            "    const device XT* x_rot [[buffer(0)]],\n" ++
            "    const device int8_t* wq [[buffer(1)]],\n" ++
            "    const device float* ws [[buffer(2)]],\n" ++
            "    device TY* y [[buffer(3)]],\n" ++
            "    constant V1GemvShape& sh [[buffer(4)]],\n" ++
            "    uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]],\n" ++
            "    uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]],\n" ++
            "    uint thread_index_in_simdgroup [[thread_index_in_simdgroup]]\n" ++
            ") {{\n" ++
            "    const int wq_shape[2] = {{ sh.n_dim, sh.k_dim }};\n",
        .{},
    );
    try w.writeAll(v1_hint8_gemv_src);
    try w.print(
        "\n}}\n" ++
            "template [[host_name(\"{s}\")]] kernel void v1_hint8_gemv_tmpl<{d}, {d}, bfloat, bfloat>(\n" ++
            "    const device bfloat*, const device int8_t*, const device float*, device bfloat*,\n" ++
            "    constant V1GemvShape&, uint3, uint, uint);\n",
        .{ fn_name, gemv.bm, gemv.b_blk },
    );
    return aw.toOwnedSlice();
}

const V1GemvShape = extern struct {
    n_dim: i32,
    k_dim: i32,
};

fn dispatchV1(
    enc: *qs.Encoder,
    pso: qs.Pipeline,
    x_rot: qs.Tensor,
    wq: qs.Tensor,
    ws: qs.Tensor,
    y_v1: qs.Tensor,
    n_dim: u32,
    k_dim: u32,
    grid: [3]u32,
    tg: [3]u32,
) !void {
    const sh: V1GemvShape = .{
        .n_dim = @intCast(n_dim),
        .k_dim = @intCast(k_dim),
    };
    enc.setPipeline(pso);
    try enc.setTensorReadOnly(x_rot, 0);
    try enc.setTensorReadOnly(wq, 1);
    try enc.setTensorReadOnly(ws, 2);
    try enc.setTensor(y_v1, 3);
    try enc.setValue(V1GemvShape, &sh, 4);
    try enc.dispatchThreadgroups(grid, tg);
}

fn medianUs(samples: []f64) f64 {
    std.mem.sort(f64, samples, {}, std.sort.asc(f64));
    const mid = samples.len / 2;
    return if (samples.len % 2 == 1) samples[mid] else 0.5 * (samples[mid - 1] + samples[mid]);
}

fn runOneTimedUs(
    ctx: *qs.Context,
    comptime is_v2: bool,
    v1_pso: qs.Pipeline,
    x_rot: qs.Tensor,
    wq: qs.Tensor,
    ws: qs.Tensor,
    y_buf: qs.Tensor,
    n_dim: u32,
    k_dim: u32,
    v1_grid: [3]u32,
    v1_tg: [3]u32,
) !f64 {
    var cb = try ctx.beginCommandBuffer(true);
    var enc = try cb.beginCompute();
    if (is_v2) {
        _ = try nax_int8.encodeGemv(ctx.dev, &ctx.pipelines, &enc, .{
            .x_in = x_rot,
            .w_q = wq,
            .w_s = ws,
            .y_out = y_buf,
        });
    } else {
        try dispatchV1(&enc, v1_pso, x_rot, wq, ws, y_buf, n_dim, k_dim, v1_grid, v1_tg);
    }
    enc.end();
    return (try cb.commitAndWait()).elapsedMs() * 1000.0;
}

test "host: generated served-dispatch table invariants and coverage accounting" {
    var total_rows: usize = 0;
    var covered_rows: usize = 0;
    var gemv_rows: usize = 0;
    var covered_gemv_rows: usize = 0;

    for (table.ROWS) |row| {
        total_rows += 1;
        if (row.v2_graph != null) covered_rows += 1;
        if (row.family == .hint8_gemv) {
            gemv_rows += 1;
            const g = row.gemv orelse return error.MissingGemvSpec;
            try std.testing.expectEqualStrings("src/w8a8/hint8_gemv.metal", g.v1_source);
            try std.testing.expect(row.shapes.len > 0);
            if (std.mem.startsWith(u8, row.base_name, "tnx_hint8_gemv_blk_nsg")) {
                // nsg4 must NOT define GEMV_SMEM_X
                try std.testing.expect(std.mem.indexOf(u8, g.v1_defines, "GEMV_SMEM_X") == null);
                try std.testing.expectEqual(@as(u32, 0), g.gemv_smem_x);
            }
            if (row.v2_graph != null) {
                covered_gemv_rows += 1;
                try std.testing.expect(g.bm >= 1 and g.bm <= 4);
                try std.testing.expectEqualStrings("bfloat16", g.xt);
                try std.testing.expectEqualStrings("bfloat16", g.ty);
            }
        }
    }

    try std.testing.expect(total_rows > 0);
    try std.testing.expect(gemv_rows > covered_gemv_rows);
    try std.testing.expectEqual(covered_rows, covered_gemv_rows);
}

fn runPerRowVerification(comptime run_timing: bool) !void {
    const allocator = std.testing.allocator;
    var ctx = try qs.Context.init(allocator);
    defer ctx.deinit();
    if (ctx.dev.vt.kind != .metal) return error.SkipZigTest;
    var arena = try ctx.createArena(128 * 1024 * 1024);
    defer arena.deinit();

    const mode_label: []const u8 = if (run_timing) "0-ULP + Count-Weighted A/B/B/A" else "0-ULP Parity Only";
    std.debug.print("\n=== TurboNAX PR 1 Served-Dispatch Per-Row Verification ({s}; verbatim src/w8a8/hint8_gemv.metal, .mlx_safe) ===\n", .{mode_label});
    if (run_timing) {
        std.debug.print(
            "{s:<6} | {s:<26} | {s:<3} | {s:<6} | {s:<5} | {s:>8} | {s:>8} | {s:>8} | {s:>6} | {s:>4}\n",
            .{ "line", "v1_base", "BM", "N", "K", "count", "v1 (us)", "v2 (us)", "v1/v2", "mis" },
        );
        std.debug.print("------------------------------------------------------------------------------------------------------------\n", .{});
    }

    var total_rows: usize = 0;
    var covered_rows: usize = 0;
    var gemv_rows: usize = 0;
    var covered_gemv_rows: usize = 0;
    var overall_weighted_v1: f64 = 0.0;
    var overall_weighted_v2: f64 = 0.0;
    var overall_weight_sum: f64 = 0.0;

    for (table.ROWS) |row| {
        total_rows += 1;
        if (row.family == .hint8_gemv) gemv_rows += 1;
        const v2_id = row.v2_graph orelse continue;
        covered_rows += 1;
        if (row.family == .hint8_gemv) covered_gemv_rows += 1;

        const g = row.gemv orelse return error.MissingGemvSpec;
        const fn_name = try std.fmt.allocPrintSentinel(allocator, "v1_hint8_gemv_row_{d}", .{row.record_line}, 0);
        defer allocator.free(fn_name);
        const v1_src = try buildVerbatimV1Source(allocator, fn_name, g);
        defer allocator.free(v1_src);

        const v1_pso = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{
            .fn_name_z = fn_name,
            .msl_source = v1_src,
            .math_mode = .mlx_safe,
        });

        var row_weighted_v1: f64 = 0.0;
        var row_weighted_v2: f64 = 0.0;
        var row_weight_sum: f64 = 0.0;

        for (row.shapes) |shape| {
            const n_dim = shape.derived_n;
            const tgs_x = shape.grid[0] / shape.tg[0];
            const v1_grid: [3]u32 = .{ tgs_x, shape.grid[1], shape.grid[2] };
            const v1_tg: [3]u32 = .{ 32, g.gemv_nsg, 1 };
            try std.testing.expectEqual(shape.tg[0], v1_tg[0] * v1_tg[1] * v1_tg[2]);

            const per_k_weight: f64 = @as(f64, @floatFromInt(shape.count)) / @as(f64, @floatFromInt(shape.k_dims.len));

            for (shape.k_dims) |k_dim| {
                try arena.reset();
                const m_dim = g.bm;
                const nb = k_dim / g.b_blk;

                const m_i: i32 = @intCast(m_dim);
                const n_i: i32 = @intCast(n_dim);
                const k_i: i32 = @intCast(k_dim);
                const nb_i: i32 = @intCast(nb);

                const x_rot = try arena.allocTensor(&.{ m_i, k_i }, .bfloat16);
                const wq = try arena.allocTensor(&.{ n_i, k_i }, .int8);
                const ws = try arena.allocTensor(&.{ nb_i, n_i }, .float32);
                const y_v1 = try arena.allocTensor(&.{ m_i, n_i }, .bfloat16);
                const y_v2 = try arena.allocTensor(&.{ m_i, n_i }, .bfloat16);

                fillDeterministicBf16(x_rot.hostSlice(u16).?, @as(u64, row.record_line) * 1009 + n_dim + k_dim);
                fillDeterministicI8(wq.hostSlice(i8).?, @as(u64, row.record_line) * 2017 + n_dim * 3 + k_dim);
                fillDeterministicScales(ws.hostSlice(f32).?, @as(u64, row.record_line) * 4099 + n_dim + k_dim * 5);

                // Distinct sentinel fills on both output buffers before launch!
                @memset(y_v1.hostSlice(u16).?, SENTINEL_V1);
                @memset(y_v2.hostSlice(u16).?, SENTINEL_V2);

                {
                    var cb = try ctx.beginCommandBuffer(false);
                    var enc = try cb.beginCompute();
                    try dispatchV1(&enc, v1_pso, x_rot, wq, ws, y_v1, n_dim, k_dim, v1_grid, v1_tg);
                    const res = try nax_int8.encodeGemv(ctx.dev, &ctx.pipelines, &enc, .{
                        .x_in = x_rot,
                        .w_q = wq,
                        .w_s = ws,
                        .y_out = y_v2,
                    });
                    // Verify v2 launches the EXACT recorded grid and threadgroup size!
                    try std.testing.expectEqual(v1_grid, res.grid);
                    try std.testing.expectEqual(v1_tg, res.tg);
                    enc.end();
                    _ = try cb.commitAndWait();
                }

                // Exact 0-ULP bit-for-bit verification over EVERY output element.
                const out_v1 = y_v1.hostSlice(u16).?;
                const out_v2 = y_v2.hostSlice(u16).?;
                var mismatches: usize = 0;
                for (out_v1, out_v2) |a, b| {
                    if (a != b) mismatches += 1;
                }
                try std.testing.expectEqual(@as(usize, 0), mismatches);

                if (run_timing) {
                    // Warmup + Paired Interleaved A/B/B/A GPU-timestamp timing (42 calls/arm).
                    for (0..ABBA_WARMUP) |_| {
                        _ = try runOneTimedUs(&ctx, false, v1_pso, x_rot, wq, ws, y_v1, n_dim, k_dim, v1_grid, v1_tg);
                        _ = try runOneTimedUs(&ctx, true, v1_pso, x_rot, wq, ws, y_v2, n_dim, k_dim, v1_grid, v1_tg);
                    }
                    var s_v1: [ABBA_CALLS_PER_ARM]f64 = @splat(0.0);
                    var s_v2: [ABBA_CALLS_PER_ARM]f64 = @splat(0.0);
                    var si: usize = 0;
                    for (0..ABBA_ROUNDS) |_| {
                        for (0..ABBA_ITERS_PER_ROUND) |_| {
                            s_v1[si] = try runOneTimedUs(&ctx, false, v1_pso, x_rot, wq, ws, y_v1, n_dim, k_dim, v1_grid, v1_tg);
                            s_v2[si] = try runOneTimedUs(&ctx, true, v1_pso, x_rot, wq, ws, y_v2, n_dim, k_dim, v1_grid, v1_tg);
                            s_v2[si + 1] = try runOneTimedUs(&ctx, true, v1_pso, x_rot, wq, ws, y_v2, n_dim, k_dim, v1_grid, v1_tg);
                            s_v1[si + 1] = try runOneTimedUs(&ctx, false, v1_pso, x_rot, wq, ws, y_v1, n_dim, k_dim, v1_grid, v1_tg);
                            si += 2;
                        }
                    }

                    const v1_us: f64 = medianUs(&s_v1);
                    const v2_us: f64 = medianUs(&s_v2);
                    const ratio: f64 = v1_us / v2_us;

                    row_weighted_v1 += v1_us * per_k_weight;
                    row_weighted_v2 += v2_us * per_k_weight;
                    row_weight_sum += per_k_weight;

                    std.debug.print(
                        "L{d:<5} | {s:<26} | {d:<3} | {d:<6} | {d:<5} | {d:>8.0} | {d:>8.2} | {d:>8.2} | {d:>5.2}x | {d:>4}\n",
                        .{ row.record_line, row.base_name, m_dim, n_dim, k_dim, per_k_weight, v1_us, v2_us, ratio, mismatches },
                    );
                } else {
                    std.debug.print(
                        "  [0-ULP] L{d:<4} {s:<26} BM={d} N={d:<6} K={d:<5} elems={d:<6} mismatches=0 PASS\n",
                        .{ row.record_line, row.base_name, m_dim, n_dim, k_dim, out_v1.len },
                    );
                }
            }
        }

        if (run_timing) {
            const row_v1_avg = row_weighted_v1 / row_weight_sum;
            const row_v2_avg = row_weighted_v2 / row_weight_sum;
            const row_ratio = row_v1_avg / row_v2_avg;
            overall_weighted_v1 += row_weighted_v1;
            overall_weighted_v2 += row_weighted_v2;
            overall_weight_sum += row_weight_sum;

            std.debug.print(
                "  [ROW-WEIGHTED] L{d} {s} ({s}) calls={d:.0} | v1={d:.2}us v2={d:.2}us ratio={d:.3}x | PASS (0-ULP)\n",
                .{ row.record_line, row.base_name, v2_id, row_weight_sum, row_v1_avg, row_v2_avg, row_ratio },
            );
            try std.testing.expect(row_ratio >= 0.95);
        }
    }

    if (run_timing) {
        const tot_v1 = overall_weighted_v1 / overall_weight_sum;
        const tot_v2 = overall_weighted_v2 / overall_weight_sum;
        std.debug.print(
            "\n[PR1-WEIGHTED-TOTAL] covered_calls={d:.0} | v1={d:.2}us v2={d:.2}us ratio={d:.3}x\n",
            .{ overall_weight_sum, tot_v1, tot_v2, tot_v1 / tot_v2 },
        );
        try std.testing.expect((tot_v1 / tot_v2) >= 0.95);
    }

    // f64 oracle parity for all 4 compiled BM in {1, 2, 3, 4} (including non-multiple-of-8 tail N=37).
    for ([_]u32{ 1, 2, 3, 4 }) |m_dim| {
        try arena.reset();
        const n_dim: u32 = 37;
        const k_dim: u32 = 512;
        const nb: u32 = k_dim / 256;

        const m_i: i32 = @intCast(m_dim);
        const n_i: i32 = @intCast(n_dim);
        const k_i: i32 = @intCast(k_dim);
        const nb_i: i32 = @intCast(nb);

        const x_rot = try arena.allocTensor(&.{ m_i, k_i }, .bfloat16);
        const wq = try arena.allocTensor(&.{ n_i, k_i }, .int8);
        const ws = try arena.allocTensor(&.{ nb_i, n_i }, .float32);
        const y_v2 = try arena.allocTensor(&.{ m_i, n_i }, .bfloat16);

        fillDeterministicBf16(x_rot.hostSlice(u16).?, 9001 + m_dim);
        fillDeterministicI8(wq.hostSlice(i8).?, 9101 + m_dim);
        fillDeterministicScales(ws.hostSlice(f32).?, 9201 + m_dim);
        @memset(y_v2.hostSlice(u16).?, SENTINEL_V2);

        {
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            _ = try nax_int8.encodeGemv(ctx.dev, &ctx.pipelines, &enc, .{
                .x_in = x_rot,
                .w_q = wq,
                .w_s = ws,
                .y_out = y_v2,
            });
            enc.end();
            _ = try cb.commitAndWait();
        }

        const x_f64 = try allocator.alloc(f64, m_dim * k_dim);
        defer allocator.free(x_f64);
        for (x_rot.hostSlice(u16).?, x_f64) |b, *d| d.* = @floatCast(bf16BitsToF32(b));

        const ws_f64 = try allocator.alloc(f64, nb * n_dim);
        defer allocator.free(ws_f64);
        for (ws.hostSlice(f32).?, ws_f64) |s, *d| d.* = @floatCast(s);

        const ref_out = try allocator.alloc(f64, m_dim * n_dim);
        defer allocator.free(ref_out);
        const wq_s = wq.hostSlice(i8).?;
        for (0..m_dim) |mi| {
            for (0..n_dim) |ni| {
                var acc: f64 = 0.0;
                for (0..nb) |bi| {
                    var bsum: f64 = 0.0;
                    const k_base = bi * 256;
                    for (0..256) |kk| {
                        const xv = x_f64[mi * k_dim + k_base + kk];
                        const wv: f64 = @floatFromInt(wq_s[ni * k_dim + k_base + kk]);
                        bsum += xv * wv;
                    }
                    acc += bsum * ws_f64[bi * n_dim + ni];
                }
                ref_out[mi * n_dim + ni] = acc;
            }
        }

        var max_abs_err: f64 = 0.0;
        for (y_v2.hostSlice(u16).?, ref_out) |got_b, want| {
            const got: f64 = @floatCast(bf16BitsToF32(got_b));
            max_abs_err = @max(max_abs_err, @abs(got - want));
        }
        try std.testing.expect(max_abs_err < 0.05);
        std.debug.print("[PR1-F64-ORACLE] BM={d} N={d} K={d} max_err={e:.3} PASS\n", .{ m_dim, n_dim, k_dim, max_abs_err });
    }

    // Complete per-row coverage accounting directly from table.ROWS.
    std.debug.print(
        "\n[COVERAGE] total_recorded_rows={d} covered={d} uncovered={d} | hint8_gemv_rows={d} covered={d} uncovered={d}\n",
        .{ total_rows, covered_rows, total_rows - covered_rows, gemv_rows, covered_gemv_rows, gemv_rows - covered_gemv_rows },
    );
    std.debug.print("[UNCOVERED hint8_gemv rows ({d})]:\n", .{gemv_rows - covered_gemv_rows});
    for (table.ROWS) |row| {
        if (row.family == .hint8_gemv and row.v2_graph == null) {
            const g = row.gemv.?;
            std.debug.print(
                "  L{d:<3} p01={d:<5} sh={d:<4} {s:<26} BM={d:<2} TY={s:<8} v2=none\n",
                .{ row.record_line, row.p01_cnt, row.short_cnt, row.base_name, g.bm, g.ty },
            );
        }
    }
}

test "gpu-parity: served-dispatch PR1 per-row bit-exact (distinct sentinels) + f64 oracle" {
    try runPerRowVerification(false);
}

test "gpu-abba: served-dispatch PR1 per-row bit-exact + count-weighted A/B/B/A" {
    try runPerRowVerification(true);
}
