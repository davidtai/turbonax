// SPDX-License-Identifier: Apache-2.0
//! DFlash2 Q and K after norm and rotation against MLX 0.33.0 (`rms_norm.metal`, then `rope.metal`).
//! Covers all 5 served DFlash2 norm+RoPE bundles (contiguous KV, ring KV, pooled ring KV, solo QKV,
//! ragged QKV), hard numeric rows (-0.0, extreme scales, alternating cancellation), and live GPU
//! mutants verifying each of the MLX steps (qwen4 #388).

const std = @import("std");
const qs = @import("quicksilver");
const dflash2 = @import("turbonax_dflash2");
const harness = @import("gpu_gate_harness.zig");
const catalog = @import("quickgroup_catalog");

const D = dflash2.graphs.SUPPORTED_HEAD_DIM;
const HQ = dflash2.graphs.SUPPORTED_HQ;
const HKV = dflash2.graphs.SUPPORTED_HKV;
const eps: f32 = 1e-6;
const rope_theta: f32 = 10_000_000.0;
const log2_theta: f32 = std.math.log2(rope_theta);

const positions = [_]i32{ 0, 1, 1023, 17_720, 131_072, 262_000 };

fn fillBf16(slice: []u16, seed: u64, lo: f32, hi: f32) void {
    var prng = std.Random.DefaultPrng.init(seed);
    for (slice) |*v| v.* = qs.f32ToBf16(lo + (hi - lo) * prng.random().float(f32));
}

/// Injects hard numeric edge cases into the first rows when `rows >= 4`:
///   row 0: all `-0.0` (signed-zero preservation)
///   row 1: extreme tiny (`1e-4`) and large (`1e3`) values
///   row 2: alternating magnitudes that distinguish 4-contiguous vs strided sum order
fn stampHardRows(slice: []u16, rows: usize, heads: usize) void {
    if (rows < 4) return;
    const row_stride = heads * D;
    @memset(slice[0..row_stride], 0x8000); // -0.0 bf16
    for (0..heads) |h| {
        const r1 = slice[row_stride + h * D ..][0..D];
        const r2 = slice[2 * row_stride + h * D ..][0..D];
        for (0..D) |i| {
            r1[i] = qs.f32ToBf16(if ((i & 1) == 0) 1.0e-4 else -1.0e3);
            r2[i] = if (i < 16)
                0x44c2 // 1552.0
            else if (i < 32)
                0x44dd // 1768.0
            else if (i < D - 1)
                0x3eb5 // 0.353515625 (swallowed per-lane by big^2 in strided order)
            else
                0x3954; // probe crossing a BF16 half-ULP boundary between contiguous and strided inv
        }
    }
}

fn ordered(b: u16) i32 {
    const mag: i32 = b & 0x7fff;
    return if (b & 0x8000 != 0) -mag else mag;
}

const Count = struct {
    values: usize = 0,
    differ: usize = 0,
    over_1_ulp: usize = 0,
    max_abs: f32 = 0,

    fn add(self: *Count, got: []const u16, want: []const u16) void {
        std.debug.assert(got.len == want.len);
        self.values += got.len;
        for (got, want) |g, w| {
            if (g == w) continue;
            self.differ += 1;
            if (@abs(ordered(g) - ordered(w)) > 1) self.over_1_ulp += 1;
            self.max_abs = @max(self.max_abs, @abs(qs.bf16ToF32(g) - qs.bf16ToF32(w)));
        }
    }

    fn print(self: Count, name: []const u8) void {
        std.debug.print("[df2-rope] {s}: {d} of {d} differ ({d:.2} %), {d} by more than 1 ULP, largest difference {d:.6}\n", .{
            name,
            self.differ,
            self.values,
            100.0 * @as(f64, @floatFromInt(self.differ)) / @as(f64, @floatFromInt(@max(self.values, 1))),
            self.over_1_ulp,
            self.max_abs,
        });
    }
};

/// Verbatim MLX 0.33.0 `rmsbfloat16` + `rope_bfloat16` kernels.
const Stock = struct {
    rms: qs.Pipeline,
    rope: qs.Pipeline,
    rope_fc: qs.FnConstants,

    fn init(ctx: *qs.Context) !Stock {
        var fc: qs.FnConstants = .none;
        try fc.putBool(1, true); // forward
        try fc.putBool(2, false); // traditional
        try fc.putBool(3, false); // hs_transpose
        return .{
            .rms = try harness.compileRuntimeMsl(ctx, catalog.metal_units.get(.kg_ops_rms_norm_mlx).source, "rmsbfloat16", .mlx_stock),
            .rope = try harness.compileRuntimeMslFc(ctx, catalog.metal_units.get(.kg_ops_rope_mlx).source, "rope_bfloat16", .mlx_stock, &fc),
            .rope_fc = fc,
        };
    }

    /// `raw`, `normed`, and `rotated` are `[heads, rows, D]`.
    fn encode(self: *const Stock, enc: *qs.Encoder, raw: qs.Tensor, weight: qs.Tensor, normed: qs.Tensor, rotated: qs.Tensor, heads: u32, rows: u32, offset: i32) !void {
        const ticket = qs.op_contract.mintTestTicket();
        try enc.bindPipeline(ticket, self.rms);
        try enc.setTensorReadOnly(raw, 0);
        try enc.setTensorReadOnly(weight, 1);
        try enc.setTensor(normed, 2);
        try enc.setValue(f32, &eps, 3);
        try enc.setValue(u32, &@as(u32, D), 4);
        try enc.setValue(u32, &@as(u32, 1), 5);
        try enc.launchThreadgroups(ticket, .{ heads * rows, 1, 1 }, .{ 32, 1, 1 });
        enc.memoryBarrierBuffers();

        const strides = [3]i64{ @as(i64, rows) * D, D, 1 };
        try enc.bindSpecializedPipeline(ticket, self.rope, &self.rope_fc);
        try enc.setTensorReadOnly(normed, 0);
        try enc.setTensor(rotated, 1);
        try enc.setValue(i32, &offset, 2);
        try enc.setValue(f32, &@as(f32, 1.0), 3);
        try enc.setValue([3]i64, &strides, 4);
        try enc.setValue([3]i64, &strides, 5);
        try enc.setValue(i64, &@as(i64, 0), 6);
        try enc.setValue(i32, &@as(i32, @intCast(heads)), 7);
        try enc.setValue(f32, &log2_theta, 10);
        try enc.launchThreads(ticket, .{ D / 2, rows, (heads + 3) / 4 }, .{ 32, 8, 1 });
    }
};

fn splitHeads(dst: []u16, packed_rows: []const u16, rows: usize, total: usize, first: usize, heads: usize) void {
    for (0..heads) |h| for (0..rows) |t| {
        @memcpy(dst[(h * rows + t) * D ..][0..D], packed_rows[(t * total + first + h) * D ..][0..D]);
    };
}

fn compileMutant(ctx: *qs.Context, bundle: qs.KernelBundle, edits: []const [2][]const u8) !qs.Pipeline {
    const gpa = std.testing.allocator;
    var msl: []u8 = try gpa.dupe(u8, bundle.msl_source.?);
    defer gpa.free(msl);
    for (edits) |edit| {
        try std.testing.expectEqual(@as(usize, 1), std.mem.count(u8, msl, edit[0]));
        const next = try std.mem.replaceOwned(u8, gpa, msl, edit[0], edit[1]);
        gpa.free(msl);
        msl = next;
    }
    return harness.compileRuntimeMsl(ctx, msl, bundle.fn_name_z, bundle.math_mode);
}

fn countKvRing(ctx: *qs.Context, arena: *qs.Arena, stock: *const Stock, pso: qs.Pipeline) !Count {
    var count: Count = .{};
    for ([_]u32{ 1, 3, 8, 1279 }) |rows| for (positions) |pos| {
        try arena.reset();
        const kv = try arena.allocTensor(&.{ @intCast(rows), 2 * HKV * D }, .bfloat16);
        const k_norm = try arena.allocTensor(&.{D}, .bfloat16);
        const pos_arr = try arena.allocTensor(&.{2}, .int32);
        fillBf16(kv.hostSlice(u16).?, 0xDF2_388 + rows, -4.0, 4.0);
        stampHardRows(kv.hostSlice(u16).?, rows, 2 * HKV);
        fillBf16(k_norm.hostSlice(u16).?, 0xDF2_389, 0.25, 2.0);
        pos_arr.hostSlice(i32).?[0..2].* = .{ pos, @intCast(rows) };

        const shape = [_]i32{ HKV, @intCast(rows), D };
        const raw = try arena.allocTensor(&shape, .bfloat16);
        const normed = try arena.allocTensor(&shape, .bfloat16);
        const want_k = try arena.allocTensor(&shape, .bfloat16);
        const want_v = try arena.allocTensor(&shape, .bfloat16);
        const k_out = try arena.allocTensor(&shape, .bfloat16);
        const v_out = try arena.allocTensor(&shape, .bfloat16);
        splitHeads(raw.hostSlice(u16).?, kv.hostSlice(u16).?, rows, 2 * HKV, 0, HKV);
        splitHeads(want_v.hostSlice(u16).?, kv.hostSlice(u16).?, rows, 2 * HKV, HKV, HKV);

        const write_start: u32 = if (rows > 1) rows / 2 else 0;
        var cb = try ctx.beginCommandBuffer(false);
        defer cb.release();
        var enc = try cb.beginCompute();
        try stock.encode(&enc, raw, k_norm, normed, want_k, HKV, rows, pos);
        try dflash2.encodeKvNormRopeRingWithPso(&enc, pso, .{
            .b_len = rows,
            .write_start = write_start,
            .ring_cap = rows,
            .eps = eps,
            .rope_theta = rope_theta,
        }, kv, k_norm, pos_arr, k_out, v_out);
        enc.end();
        _ = try cb.commitAndWait();

        const k_got = k_out.hostSlice(u16).?;
        const v_got = v_out.hostSlice(u16).?;
        const k_ref = want_k.hostSlice(u16).?;
        const v_ref = want_v.hostSlice(u16).?;
        const rows_u: usize = rows;
        const ws_u: usize = write_start;
        for (0..HKV) |h| for (0..rows_u) |t| {
            const dst_row = (ws_u + t) % rows_u;
            count.add(k_got[(h * rows_u + dst_row) * D ..][0..D], k_ref[(h * rows_u + t) * D ..][0..D]);
            count.add(v_got[(h * rows_u + dst_row) * D ..][0..D], v_ref[(h * rows_u + t) * D ..][0..D]);
        };
    };
    return count;
}

test "gpu-df2-rope-reference: context K (contiguous, ring, ring_pool) == MLX 0.33.0" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    var arena = try ctx.createArena(64 * 1024 * 1024);
    defer arena.deinit();
    const stock = try Stock.init(&ctx);

    // 1. Ring store (wrap-around write_start)
    const ring_pso = try ctx.pipelines.getOrCompileBundle(ctx.dev, dflash2.kv_norm_rope_ring_bundle);
    const ring_cnt = try countKvRing(&ctx, &arena, &stock, ring_pso);
    ring_cnt.print("context KV ring");
    try std.testing.expectEqual(@as(usize, 0), ring_cnt.differ);

    // 2. Contiguous store
    const contig_pso = try ctx.pipelines.getOrCompileBundle(ctx.dev, dflash2.kv_norm_rope_bundle);
    var contig_cnt: Count = .{};
    for ([_]u32{ 1, 8, 33 }) |rows| for (positions) |pos| {
        try arena.reset();
        const kv = try arena.allocTensor(&.{ @intCast(rows), 2 * HKV * D }, .bfloat16);
        const k_norm = try arena.allocTensor(&.{D}, .bfloat16);
        const pos_arr = try arena.allocTensor(&.{2}, .int32);
        fillBf16(kv.hostSlice(u16).?, 0xDF2_390 + rows, -4.0, 4.0);
        stampHardRows(kv.hostSlice(u16).?, rows, 2 * HKV);
        fillBf16(k_norm.hostSlice(u16).?, 0xDF2_391, 0.25, 2.0);
        pos_arr.hostSlice(i32).?[0..2].* = .{ pos, @intCast(rows) };

        const shape = [_]i32{ HKV, @intCast(rows), D };
        const raw = try arena.allocTensor(&shape, .bfloat16);
        const normed = try arena.allocTensor(&shape, .bfloat16);
        const want_k = try arena.allocTensor(&shape, .bfloat16);
        const want_v = try arena.allocTensor(&shape, .bfloat16);
        const k_out = try arena.allocTensor(&shape, .bfloat16);
        const v_out = try arena.allocTensor(&shape, .bfloat16);
        splitHeads(raw.hostSlice(u16).?, kv.hostSlice(u16).?, rows, 2 * HKV, 0, HKV);
        splitHeads(want_v.hostSlice(u16).?, kv.hostSlice(u16).?, rows, 2 * HKV, HKV, HKV);

        var cb = try ctx.beginCommandBuffer(false);
        defer cb.release();
        var enc = try cb.beginCompute();
        try stock.encode(&enc, raw, k_norm, normed, want_k, HKV, rows, pos);
        try dflash2.encodeKvNormRopeWithPso(&enc, contig_pso, .{
            .b_len = rows,
            .eps = eps,
            .rope_theta = rope_theta,
        }, kv, k_norm, pos_arr, k_out, v_out);
        enc.end();
        _ = try cb.commitAndWait();
        contig_cnt.add(k_out.hostSlice(u16).?, want_k.hostSlice(u16).?);
        contig_cnt.add(v_out.hostSlice(u16).?, want_v.hostSlice(u16).?);
    };
    contig_cnt.print("context KV contiguous");
    try std.testing.expectEqual(@as(usize, 0), contig_cnt.differ);

    // 3. Pooled ring store across mixed positions and places
    const pool_pso = try ctx.pipelines.getOrCompileBundle(ctx.dev, dflash2.kv_norm_rope_ring_pool_bundle);
    var pool_cnt: Count = .{};
    {
        try arena.reset();
        const places: u32 = 3;
        const ring_cap: u32 = 8;
        const total_rows: u32 = 6;
        const pool_rows = [_]dflash2.KvNormRopeRingPoolRow{
            .{ .src_row = 0, .place = 0, .dst_row = 0, .pos = 0 },
            .{ .src_row = 1, .place = 0, .dst_row = 1, .pos = 1 },
            .{ .src_row = 2, .place = 1, .dst_row = 7, .pos = 17_720 },
            .{ .src_row = 3, .place = 1, .dst_row = 0, .pos = 17_721 },
            .{ .src_row = 4, .place = 2, .dst_row = 3, .pos = 262_000 },
            .{ .src_row = 5, .place = 2, .dst_row = 4, .pos = 262_001 },
        };
        const kv = try arena.allocTensor(&.{ @intCast(total_rows), 2 * HKV * D }, .bfloat16);
        const k_norm = try arena.allocTensor(&.{D}, .bfloat16);
        const row_meta = try arena.allocTensor(&.{ @intCast(pool_rows.len), 4 }, .uint32);
        const k_ring = try arena.allocTensor(&.{ @intCast(places), HKV, @intCast(ring_cap), D }, .bfloat16);
        const v_ring = try arena.allocTensor(&.{ @intCast(places), HKV, @intCast(ring_cap), D }, .bfloat16);
        fillBf16(kv.hostSlice(u16).?, 0xDF2_392, -4.0, 4.0);
        stampHardRows(kv.hostSlice(u16).?, total_rows, 2 * HKV);
        fillBf16(k_norm.hostSlice(u16).?, 0xDF2_393, 0.25, 2.0);
        @memset(k_ring.hostSlice(u16).?, 0);
        @memset(v_ring.hostSlice(u16).?, 0);

        {
            var cb = try ctx.beginCommandBuffer(false);
            defer cb.release();
            var enc = try cb.beginCompute();
            try dflash2.encodeKvNormRopeRingPoolWithPso(&enc, pool_pso, .{
                .rows = &pool_rows,
                .total_kv_rows = total_rows,
                .places = places,
                .ring_cap = ring_cap,
                .eps = eps,
                .rope_theta = rope_theta,
            }, kv, k_norm, row_meta, k_ring, v_ring);
            enc.end();
            _ = try cb.commitAndWait();
        }

        const shape1 = [_]i32{ HKV, 1, D };
        const raw1 = try arena.allocTensor(&shape1, .bfloat16);
        const normed1 = try arena.allocTensor(&shape1, .bfloat16);
        const want1 = try arena.allocTensor(&shape1, .bfloat16);
        const kv_s = kv.hostSlice(u16).?;
        const kr_s = k_ring.hostSlice(u16).?;
        const vr_s = v_ring.hostSlice(u16).?;
        const cap_u: usize = ring_cap;
        for (pool_rows) |r| {
            const src_u: usize = r.src_row;
            const place_u: usize = r.place;
            const dst_u: usize = r.dst_row;
            splitHeads(raw1.hostSlice(u16).?, kv_s[src_u * 2 * HKV * D ..], 1, 2 * HKV, 0, HKV);
            var cb = try ctx.beginCommandBuffer(false);
            defer cb.release();
            var enc = try cb.beginCompute();
            try stock.encode(&enc, raw1, k_norm, normed1, want1, HKV, 1, @intCast(r.pos));
            enc.end();
            _ = try cb.commitAndWait();
            const w_s = want1.hostSlice(u16).?;
            for (0..HKV) |h| {
                const off = ((place_u * HKV + h) * cap_u + dst_u) * D;
                pool_cnt.add(kr_s[off..][0..D], w_s[h * D ..][0..D]);
                pool_cnt.add(vr_s[off..][0..D], kv_s[(src_u * 2 * HKV + HKV + h) * D ..][0..D]);
            }
        }
    }
    pool_cnt.print("context KV ring_pool");
    try std.testing.expectEqual(@as(usize, 0), pool_cnt.differ);

    // 4. Live GPU mutants on kv_norm_rope_ring_bundle: each broken MLX step MUST turn red.
    const kv_mutants = [_]struct { name: []const u8, edits: []const [2][]const u8 }{
        .{ .name = "drop BF16 norm round", .edits = &.{
            .{ "const float a = float(k_norm[i] * bfloat(float(in_row[i]) * inv));", "const float a = float(in_row[i]) * inv * float(k_norm[i]);" },
            .{ "const float bv = float(k_norm[i + HALF] * bfloat(float(in_row[i + HALF]) * inv));", "const float bv = float(in_row[i + HALF]) * inv * float(k_norm[i + HALF]);" },
        } },
        .{ .name = "strided sum order", .edits = &.{
            .{ "for (int i = 4 * lane; i < 4 * lane + 4; ++i)", "for (int i = lane; i < D; i += 32)" },
        } },
        .{ .name = "exp instead of exp2", .edits = &.{
            .{ "const float freq = exp2(-(float(i) / float(HALF)) * log2_theta);", "const float freq = exp(-(float(i) / float(HALF)) * (log2_theta * 0.69314718f));" },
        } },
        .{ .name = "flipped product order", .edits = &.{
            .{ "dst[i + HALF] = bfloat(a * sa + bv * ca);", "dst[i + HALF] = bfloat(bv * ca + a * sa);" },
        } },
    };
    for (kv_mutants) |m| {
        const mut_pso = try compileMutant(&ctx, dflash2.kv_norm_rope_ring_bundle, m.edits);
        const mut_cnt = try countKvRing(&ctx, &arena, &stock, mut_pso);
        mut_cnt.print(m.name);
        try std.testing.expect(mut_cnt.differ > 0);
    }
}

fn countQkvSolo(ctx: *qs.Context, arena: *qs.Arena, stock: *const Stock, pso: qs.Pipeline) !struct { q: Count, k: Count, v: Count } {
    var q_count: Count = .{};
    var k_count: Count = .{};
    var v_count: Count = .{};
    for ([_]u32{ 1, 2, 3, 4, 8, 256 }) |rows| for (positions) |pos| {
        try arena.reset();
        const heads = HQ + 2 * HKV;
        const qkv = try arena.allocTensor(&.{ @intCast(rows), heads * D }, .bfloat16);
        const q_norm = try arena.allocTensor(&.{D}, .bfloat16);
        const k_norm = try arena.allocTensor(&.{D}, .bfloat16);
        const pos_arr = try arena.allocTensor(&.{1}, .int32);
        fillBf16(qkv.hostSlice(u16).?, 0xDF2_38A + rows, -4.0, 4.0);
        stampHardRows(qkv.hostSlice(u16).?, rows, heads);
        fillBf16(q_norm.hostSlice(u16).?, 0xDF2_38B, 0.25, 2.0);
        fillBf16(k_norm.hostSlice(u16).?, 0xDF2_38C, 0.25, 2.0);
        pos_arr.hostSlice(i32).?[0] = pos;

        const q_shape = [_]i32{ HQ, @intCast(rows), D };
        const k_shape = [_]i32{ HKV, @intCast(rows), D };
        const q_raw = try arena.allocTensor(&q_shape, .bfloat16);
        const q_normed = try arena.allocTensor(&q_shape, .bfloat16);
        const q_want = try arena.allocTensor(&q_shape, .bfloat16);
        const q_out = try arena.allocTensor(&q_shape, .bfloat16);
        const k_raw = try arena.allocTensor(&k_shape, .bfloat16);
        const k_normed = try arena.allocTensor(&k_shape, .bfloat16);
        const k_want = try arena.allocTensor(&k_shape, .bfloat16);
        const v_want = try arena.allocTensor(&k_shape, .bfloat16);
        const k_out = try arena.allocTensor(&k_shape, .bfloat16);
        const v_out = try arena.allocTensor(&k_shape, .bfloat16);
        splitHeads(q_raw.hostSlice(u16).?, qkv.hostSlice(u16).?, rows, heads, 0, HQ);
        splitHeads(k_raw.hostSlice(u16).?, qkv.hostSlice(u16).?, rows, heads, HQ, HKV);
        splitHeads(v_want.hostSlice(u16).?, qkv.hostSlice(u16).?, rows, heads, HQ + HKV, HKV);

        var cb = try ctx.beginCommandBuffer(false);
        defer cb.release();
        var enc = try cb.beginCompute();
        try stock.encode(&enc, q_raw, q_norm, q_normed, q_want, HQ, rows, pos);
        try stock.encode(&enc, k_raw, k_norm, k_normed, k_want, HKV, rows, pos);
        try dflash2.encodeQkvNormRopeWithPso(&enc, pso, .{ .q_len = rows, .eps = eps, .rope_theta = rope_theta }, qkv, q_norm, k_norm, pos_arr, q_out, k_out, v_out);
        enc.end();
        _ = try cb.commitAndWait();
        q_count.add(q_out.hostSlice(u16).?, q_want.hostSlice(u16).?);
        k_count.add(k_out.hostSlice(u16).?, k_want.hostSlice(u16).?);
        v_count.add(v_out.hostSlice(u16).?, v_want.hostSlice(u16).?);
    };
    return .{ .q = q_count, .k = k_count, .v = v_count };
}

test "gpu-df2-rope-reference: draft Q and K (solo, ragged) == MLX 0.33.0" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    var arena = try ctx.createArena(64 * 1024 * 1024);
    defer arena.deinit();
    const stock = try Stock.init(&ctx);

    // 1. Solo QKV bundle
    const solo_pso = try ctx.pipelines.getOrCompileBundle(ctx.dev, dflash2.qkv_norm_rope_bundle);
    const solo = try countQkvSolo(&ctx, &arena, &stock, solo_pso);
    solo.q.print("draft Q solo");
    solo.k.print("draft K solo");
    solo.v.print("draft V solo");
    try std.testing.expectEqual(@as(usize, 0), solo.q.differ + solo.k.differ + solo.v.differ);

    // 2. Ragged multi-request QKV bundle across distinct per-request positions
    const ragged_pso = try ctx.pipelines.getOrCompileBundle(ctx.dev, dflash2.qkv_norm_rope_ragged_bundle);
    var rag_q: Count = .{};
    var rag_k: Count = .{};
    var rag_v: Count = .{};
    {
        try arena.reset();
        const heads = HQ + 2 * HKV;
        const reqs = [_]dflash2.request_table.Request{
            .{ .place = 0, .row0 = 0, .rows = 3, .pos = 0 },
            .{ .place = 2, .row0 = 3, .rows = 4, .pos = 17_720 },
            .{ .place = 1, .row0 = 7, .rows = 2, .pos = 262_000 },
        };
        const total_rows: u32 = 9;
        const qkv = try arena.allocTensor(&.{ @intCast(total_rows), heads * D }, .bfloat16);
        const q_norm = try arena.allocTensor(&.{D}, .bfloat16);
        const k_norm = try arena.allocTensor(&.{D}, .bfloat16);
        const pos_arr = try arena.allocTensor(&.{@intCast(total_rows)}, .int32);
        const q_out = try arena.allocTensor(&.{ HQ, @intCast(total_rows), D }, .bfloat16);
        const k_out = try arena.allocTensor(&.{ HKV, @intCast(total_rows), D }, .bfloat16);
        const v_out = try arena.allocTensor(&.{ HKV, @intCast(total_rows), D }, .bfloat16);
        fillBf16(qkv.hostSlice(u16).?, 0xDF2_394, -4.0, 4.0);
        stampHardRows(qkv.hostSlice(u16).?, total_rows, heads);
        fillBf16(q_norm.hostSlice(u16).?, 0xDF2_395, 0.25, 2.0);
        fillBf16(k_norm.hostSlice(u16).?, 0xDF2_396, 0.25, 2.0);

        {
            var cb = try ctx.beginCommandBuffer(false);
            defer cb.release();
            var enc = try cb.beginCompute();
            try dflash2.encodeQkvNormRopeRaggedWithPso(&enc, ragged_pso, .{
                .requests = &reqs,
                .places = 3,
                .total_rows = total_rows,
                .eps = eps,
                .rope_theta = rope_theta,
            }, qkv, q_norm, k_norm, pos_arr, q_out, k_out, v_out);
            enc.end();
            _ = try cb.commitAndWait();
        }

        const qkv_s = qkv.hostSlice(u16).?;
        const qo_s = q_out.hostSlice(u16).?;
        const ko_s = k_out.hostSlice(u16).?;
        const vo_s = v_out.hostSlice(u16).?;
        const total_u: usize = total_rows;
        for (reqs) |r| {
            const r_row0: usize = r.row0;
            const r_rows: usize = r.rows;
            const q_shape = [_]i32{ HQ, @intCast(r.rows), D };
            const k_shape = [_]i32{ HKV, @intCast(r.rows), D };
            const q_raw = try arena.allocTensor(&q_shape, .bfloat16);
            const q_normed = try arena.allocTensor(&q_shape, .bfloat16);
            const q_want = try arena.allocTensor(&q_shape, .bfloat16);
            const k_raw = try arena.allocTensor(&k_shape, .bfloat16);
            const k_normed = try arena.allocTensor(&k_shape, .bfloat16);
            const k_want = try arena.allocTensor(&k_shape, .bfloat16);
            splitHeads(q_raw.hostSlice(u16).?, qkv_s[r_row0 * heads * D ..], r_rows, heads, 0, HQ);
            splitHeads(k_raw.hostSlice(u16).?, qkv_s[r_row0 * heads * D ..], r_rows, heads, HQ, HKV);

            var cb = try ctx.beginCommandBuffer(false);
            defer cb.release();
            var enc = try cb.beginCompute();
            try stock.encode(&enc, q_raw, q_norm, q_normed, q_want, HQ, r.rows, @intCast(r.pos));
            try stock.encode(&enc, k_raw, k_norm, k_normed, k_want, HKV, r.rows, @intCast(r.pos));
            enc.end();
            _ = try cb.commitAndWait();

            const qw_s = q_want.hostSlice(u16).?;
            const kw_s = k_want.hostSlice(u16).?;
            for (0..HQ) |h| for (0..r_rows) |t| {
                rag_q.add(qo_s[(h * total_u + r_row0 + t) * D ..][0..D], qw_s[(h * r_rows + t) * D ..][0..D]);
            };
            for (0..HKV) |h| for (0..r_rows) |t| {
                rag_k.add(ko_s[(h * total_u + r_row0 + t) * D ..][0..D], kw_s[(h * r_rows + t) * D ..][0..D]);
                rag_v.add(vo_s[(h * total_u + r_row0 + t) * D ..][0..D], qkv_s[((r_row0 + t) * heads + HQ + HKV + h) * D ..][0..D]);
            };
        }
    }
    rag_q.print("draft Q ragged");
    rag_k.print("draft K ragged");
    rag_v.print("draft V ragged");
    try std.testing.expectEqual(@as(usize, 0), rag_q.differ + rag_k.differ + rag_v.differ);

    // 3. Live GPU mutants on qkv_norm_rope_bundle: each broken MLX step MUST turn red.
    const qkv_mutants = [_]struct { name: []const u8, edits: []const [2][]const u8 }{
        .{ .name = "qkv drop BF16 norm round", .edits = &.{
            .{ "const float n0 = qs_f32_from_bf16_hw(qs_bf16_from_f32_hw(Binding::eval_in(b, p, c0) * inv));", "const float n0 = Binding::eval_in(b, p, c0) * inv;" },
            .{ "const float a = qs_f32_from_bf16_hw(qs_bf16_from_f32_hw(qs_f32_from_bf16_hw(w0) * n0));", "const float a = qs_f32_from_bf16_hw(w0) * n0;" },
        } },
        .{ .name = "qkv strided sum order", .edits = &.{
            .{ "const qs_u32 base = lane * 4u;\n        for (qs_u32 k = 0u; k < 4u; ++k) {\n            const Coord coord = qs_make_head_coord<Coord>(t, base + k, seq_len, bi, hq, lane, hkv, head_dim, gh);", "for (qs_u32 i = lane; i < head_dim; i += 32u) {\n            const Coord coord = qs_make_head_coord<Coord>(t, i, seq_len, bi, hq, lane, hkv, head_dim, gh);" },
        } },
        .{ .name = "qkv exp instead of exp2", .edits = &.{
            .{ "const float freq = qs_exp2_f32(-d_ratio * log2_theta);", "const float freq = qs_exp_f32(-d_ratio * (log2_theta * 0.69314718f));" },
        } },
        .{ .name = "qkv flipped product order", .edits = &.{
            .{ "(void)Binding::eval_store(a * sa + bv * ca, b, p, c1);", "(void)Binding::eval_store(bv * ca + a * sa, b, p, c1);" },
        } },
    };
    for (qkv_mutants) |m| {
        const mut_pso = try compileMutant(&ctx, dflash2.qkv_norm_rope_bundle, m.edits);
        const mut_res = try countQkvSolo(&ctx, &arena, &stock, mut_pso);
        mut_res.q.print(m.name);
        try std.testing.expect(mut_res.q.differ + mut_res.k.differ > 0);
    }
}
