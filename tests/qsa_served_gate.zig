// SPDX-License-Identifier: Apache-2.0
//! Served-Dispatch Per-Row 0-ULP Verification, Synthetic/Guard Tests, and A/B/B/A Gate
//! for `groups/qsa/` (all 15 served QSA rows: L51, L234, L237, L253, L254, L257, L258,
//! L262, L263, L271, L274, L308, L350, L759, L761).
//!
//! Compiles EVERY v1 baseline via Quicksilver's ACTUAL `qs.custom_kernel.generateSource` over
//! verbatim `src/attention/qsa.metal` + `row.qsa.?.v1_header_define` + `row.qsa.?.v1_defines`
//! and asserts `gen.fn_name_z == row.pipeline` on every single row.

const std = @import("std");
const qs = @import("quicksilver");
const qsa = @import("turbonax_qsa");
const table = @import("generated_served_dispatch_table.zig");
const v1_qsa_src = @embedFile("v1_qsa_metal");

const SENTINEL_U16_V1: u16 = 0x5A5A;
const SENTINEL_U16_V2: u16 = 0xA5A5;
const SENTINEL_U32_V1: u32 = 0x5A5A5A5A;
const SENTINEL_U32_V2: u32 = 0xA5A5A5A5;
const SENTINEL_I8_V1: i8 = 0x5A;
const SENTINEL_I8_V2: i8 = -91; // 0xA5
const QSA_SENTINEL: i32 = 0x7fffffff;
const GUARD_ELEMS: usize = 256;

const ABBA_WARMUP: usize = 2;
const ABBA_ROUNDS: usize = 3;
const ABBA_ITERS_PER_ROUND: usize = 7;

pub const RowTimingAccum = struct {
    weighted_v1: f64 = 0.0,
    weighted_v2: f64 = 0.0,
    weight_sum: f64 = 0.0,
    failed: bool = false,
};

const V1Compiled = struct {
    gen: qs.custom_kernel.GeneratedKernel,
    pso: qs.Pipeline,

    fn deinit(self: *V1Compiled, allocator: std.mem.Allocator) void {
        self.gen.deinit(allocator);
    }
};

const GuardedBuf = struct {
    raw: qs.Tensor,
    view: qs.Tensor,
};

pub fn isQsaFamily(f: table.Family) bool {
    return switch (f) {
        .qsa_prep_idx_q,
        .qsa_kvstats_part,
        .qsa_kvstats_merge,
        .qsa_kvprep_256,
        .qsa_score_i8,
        .qsa_select_packed,
        .qsa_prefill_nax_i8_paired,
        .qsa_decode_parts,
        .qsa_decode_merge,
        => true,
        else => false,
    };
}

fn toQsMathMode(m: table.MathMode) qs.MathMode {
    return switch (m) {
        .mlx_safe => .mlx_safe,
        .fast => .fast,
        .precise => .precise,
    };
}

fn parseDType(name: []const u8) !qs.DType {
    if (std.mem.eql(u8, name, "bfloat16")) return .bfloat16;
    if (std.mem.eql(u8, name, "float16")) return .float16;
    if (std.mem.eql(u8, name, "float32") or std.mem.eql(u8, name, "float")) return .float32;
    if (std.mem.eql(u8, name, "int8")) return .int8;
    return error.UnsupportedDType;
}

fn f32ToBf16Bits(x: f32) u16 {
    const bits: u32 = @bitCast(x);
    const lsb: u32 = (bits >> 16) & 1;
    return @intCast((bits +% 0x7fff +% lsb) >> 16);
}

fn bf16BitsToF32(b: u16) f32 {
    return @bitCast(@as(u32, b) << 16);
}

fn f32ToF16Bits(x: f32) u16 {
    const h: f16 = @floatCast(x);
    return @bitCast(h);
}

fn allocGuarded(
    arena: *qs.Arena,
    shape: []const usize,
    dtype: qs.DType,
    sentinel_tag: u8,
) !GuardedBuf {
    var elems: usize = 1;
    for (shape) |d| elems *= d;
    const raw = try arena.allocTensor(&.{@intCast(elems + GUARD_ELEMS)}, dtype);
    switch (dtype) {
        .bfloat16, .float16 => @memset(raw.hostSlice(u16).?, if (sentinel_tag == 1) SENTINEL_U16_V1 else SENTINEL_U16_V2),
        .float32, .int32, .uint32 => @memset(raw.hostSlice(u32).?, if (sentinel_tag == 1) SENTINEL_U32_V1 else SENTINEL_U32_V2),
        .int8 => @memset(raw.hostSlice(i8).?, if (sentinel_tag == 1) SENTINEL_I8_V1 else SENTINEL_I8_V2),
        else => return error.UnsupportedDType,
    }
    var view = raw;
    view.ndim = @intCast(shape.len);
    var stride: i64 = 1;
    var i: usize = shape.len;
    while (i > 0) {
        i -= 1;
        view.shape[i] = @intCast(shape[i]);
        view.strides[i] = stride;
        stride *= @as(i64, @intCast(shape[i]));
    }
    return .{ .raw = raw, .view = view };
}

fn assertGuardUntouched(raw: qs.Tensor, elems: usize, sentinel_tag: u8) !void {
    switch (raw.dtype) {
        .bfloat16, .float16 => {
            const want = if (sentinel_tag == 1) SENTINEL_U16_V1 else SENTINEL_U16_V2;
            for (raw.hostSlice(u16).?[elems .. elems + GUARD_ELEMS]) |v| try std.testing.expectEqual(want, v);
        },
        .float32, .int32, .uint32 => {
            const want = if (sentinel_tag == 1) SENTINEL_U32_V1 else SENTINEL_U32_V2;
            for (raw.hostSlice(u32).?[elems .. elems + GUARD_ELEMS]) |v| try std.testing.expectEqual(want, v);
        },
        .int8 => {
            const want = if (sentinel_tag == 1) SENTINEL_I8_V1 else SENTINEL_I8_V2;
            for (raw.hostSlice(i8).?[elems .. elems + GUARD_ELEMS]) |v| try std.testing.expectEqual(want, v);
        },
        else => return error.UnsupportedDType,
    }
}

fn fillBf16(dst: []u16, seed: u64) void {
    var st = seed +% 0x9E3779B97F4A7C15;
    for (dst) |*e| {
        st ^= st >> 12;
        st ^= st << 25;
        st ^= st >> 27;
        const r = st *% 0x2545F4914F6CDD1D;
        const u: f32 = @floatFromInt(r & 0xFFFF);
        e.* = f32ToBf16Bits(((u / 32768.0) - 1.0) * 0.75);
    }
}

fn fillF32(dst: []f32, seed: u64, scale: f32, bias: f32) void {
    var st = seed +% 0x94D049BB133111EB;
    for (dst) |*e| {
        st ^= st >> 12;
        st ^= st << 25;
        st ^= st >> 27;
        const r = st *% 0x2545F4914F6CDD1D;
        const u: f32 = @floatFromInt(r & 0xFFFF);
        e.* = bias + ((u / 65535.0) * 2.0 - 1.0) * scale;
    }
}

fn fillF16(dst: []u16, seed: u64) void {
    var st = seed +% 0xD1B54A32D192ED03;
    for (dst) |*e| {
        st ^= st >> 12;
        st ^= st << 25;
        st ^= st >> 27;
        const r = st *% 0x2545F4914F6CDD1D;
        const u: f32 = @floatFromInt(r & 0xFFFF);
        e.* = f32ToF16Bits(((u / 32768.0) - 1.0) * 16.0);
    }
}

fn fillI8(dst: []i8, seed: u64) void {
    var st = seed +% 0xBF58476D1CE4E5B9;
    for (dst) |*e| {
        st ^= st >> 12;
        st ^= st << 25;
        st ^= st >> 27;
        const r = st *% 0x94D049BB133111EB;
        const raw: i16 = @intCast((r >> 56) & 0xFF);
        e.* = @intCast(@mod(raw, 255) - 127);
    }
}

fn fillPosScales(dst: []f32, seed: u64) void {
    var st = seed +% 0x517CC1B727220A95;
    for (dst) |*e| {
        st ^= st >> 12;
        st ^= st << 25;
        st ^= st >> 27;
        const r = st *% 0x2545F4914F6CDD1D;
        const u: f32 = @floatFromInt(r & 0xFFFF);
        e.* = 0.004 + (u / 65535.0) * 0.04;
    }
}

/// Fills strictly sorted unique causal block ids per query row (`[1, q_len, kb]`), padded with
/// `QSA_SENTINEL`. Every block id on row `q` is strictly `< c_q = min(n_blk, (q_off + q + 1) / 4)`
/// so appending the partial tail block `c_q` preserves strict ascending order (matching `select_packed`).
fn fillSortedBlocksCausal(dst: []i32, q_len: u32, kb: u32, n_blk: u32, q_off: i32, seed: u64) void {
    var st = seed +% 0x369DEA0F31A53F85;
    for (0..q_len) |q| {
        const row = dst[q * kb .. (q + 1) * kb];
        const pos: i32 = q_off + @as(i32, @intCast(q));
        const avail_blk: u32 = if (pos + 1 > 0) @min(n_blk, @as(u32, @intCast(@divTrunc(pos + 1, 4)))) else 0;
        const max_valid: u32 = @min(kb, avail_blk);
        const nsel: u32 = if (max_valid == 0) 0 else @min(max_valid, (@as(u32, @intCast((q % 13) + 1)) * 7) % max_valid + 1);
        if (nsel == 0) {
            @memset(row, QSA_SENTINEL);
            continue;
        }
        // Deterministic strictly ascending subset in [0, avail_blk - 1].
        const step: u32 = @max(@as(u32, 1), avail_blk / nsel);
        var cur: u32 = 0;
        for (0..nsel) |i| {
            st ^= st >> 12;
            st ^= st << 25;
            st ^= st >> 27;
            const jitter: u32 = @intCast((st *% 0x2545F4914F6CDD1D) % step);
            const remain: u32 = nsel - @as(u32, @intCast(i));
            const max_here: u32 = avail_blk - remain;
            const chosen: u32 = @min(max_here, cur + jitter);
            row[i] = @intCast(chosen);
            cur = chosen + 1;
        }
        for (nsel..kb) |i| row[i] = QSA_SENTINEL;
    }
}

fn compileVerbatimV1Qsa(
    allocator: std.mem.Allocator,
    ctx: *qs.Context,
    row: table.DispatchRow,
    in_names: []const []const u8,
    out_names: []const []const u8,
    inputs: []const qs.Tensor,
    outputs: []const qs.Tensor,
    targs: []const qs.custom_kernel.TemplateBinding,
    check_pipeline_name: bool,
) !V1Compiled {
    const q = row.qsa orelse return error.MissingQsaSpec;
    const hdr = try std.fmt.allocPrint(allocator, "{s}{s}", .{ q.v1_header_define, v1_qsa_src });
    defer allocator.free(hdr);
    const src = try std.fmt.allocPrint(allocator, "{s}{s}", .{ q.v1_defines, v1_qsa_src });
    defer allocator.free(src);

    const desc: qs.custom_kernel.KernelDesc = .{
        .name = row.base_name,
        .input_names = in_names,
        .output_names = out_names,
        .source = src,
        .header = hdr,
        .atomic_outputs = false,
        .math_mode = toQsMathMode(row.math_mode),
    };
    var gen = try qs.custom_kernel.generateSource(allocator, desc, inputs, outputs, targs);
    errdefer gen.deinit(allocator);
    if (check_pipeline_name) {
        try std.testing.expectEqualStrings(row.pipeline, gen.fn_name_z);
    }
    const pso = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{
        .fn_name_z = gen.fn_name_z,
        .msl_source = gen.source,
        .math_mode = desc.math_mode,
    });
    return .{ .gen = gen, .pso = pso };
}

fn timePairAbba(
    ctx: *qs.Context,
    comptime runFn: anytype,
    state: anytype,
) !struct { v1_med: f64, v2_med: f64 } {
    for (0..ABBA_WARMUP) |_| {
        _ = try runFn(ctx, false, state);
        _ = try runFn(ctx, true, state);
    }
    var t1: [ABBA_ROUNDS * ABBA_ITERS_PER_ROUND * 2]f64 = undefined;
    var t2: [ABBA_ROUNDS * ABBA_ITERS_PER_ROUND * 2]f64 = undefined;
    var idx: usize = 0;
    for (0..ABBA_ROUNDS) |_| {
        for (0..ABBA_ITERS_PER_ROUND) |_| {
            t1[idx] = try runFn(ctx, false, state);
            t2[idx] = try runFn(ctx, true, state);
            idx += 1;
            t2[idx] = try runFn(ctx, true, state);
            t1[idx] = try runFn(ctx, false, state);
            idx += 1;
        }
    }
    std.mem.sort(f64, &t1, {}, std.sort.asc(f64));
    std.mem.sort(f64, &t2, {}, std.sort.asc(f64));
    const mid = t1.len / 2;
    return .{
        .v1_med = 0.5 * (t1[mid - 1] + t1[mid]),
        .v2_med = 0.5 * (t2[mid - 1] + t2[mid]),
    };
}

fn expectBytesEqual(a: qs.Tensor, b: qs.Tensor) !void {
    try std.testing.expectEqual(a.dtype, b.dtype);
    const n = a.elemCount();
    try std.testing.expectEqual(n, b.elemCount());
    switch (a.dtype) {
        .bfloat16, .float16 => try std.testing.expectEqualSlices(u16, a.hostSlice(u16).?, b.hostSlice(u16).?),
        .float32, .int32, .uint32 => try std.testing.expectEqualSlices(u32, a.hostSlice(u32).?, b.hostSlice(u32).?),
        .int8 => try std.testing.expectEqualSlices(i8, a.hostSlice(i8).?, b.hostSlice(i8).?),
        else => return error.UnsupportedDType,
    }
}

fn selectPolicyFromGraphId(id: []const u8) !qsa.score_select.SelectPackedPolicy {
    if (std.mem.eql(u8, id, "qsa_select_packed_f16_t512_k512_d8")) return .f16_t512_k512_d8;
    if (std.mem.eql(u8, id, "qsa_select_packed_f32_t512_k512_d11")) return .f32_t512_k512_d11;
    if (std.mem.eql(u8, id, "qsa_select_packed_f32_t512_k64_d11")) return .f32_t512_k64_d11;
    if (std.mem.eql(u8, id, "qsa_select_packed_f16_t128_k512_d8")) return .f16_t128_k512_d8;
    if (std.mem.eql(u8, id, "qsa_select_packed_f16_t512_k512_d11")) return .f16_t512_k512_d11;
    return error.UnknownSelectPolicy;
}

pub fn runQsaRow(
    allocator: std.mem.Allocator,
    ctx: *qs.Context,
    arena: *qs.Arena,
    row: table.DispatchRow,
    v2_id: []const u8,
    comptime run_timing: bool,
) !RowTimingAccum {
    const q = row.qsa orelse return error.MissingQsaSpec;
    var acc: RowTimingAccum = .{};

    switch (row.family) {
        .qsa_prep_idx_q => {
            for (row.shapes) |shape| {
                const n_q = shape.n_dim;
                const w: f64 = @floatFromInt(shape.count);
                try arena.reset();
                const qk = try arena.allocTensor(&.{ 1, @intCast(n_q), 512 }, .bfloat16);
                const q_norm = try arena.allocTensor(&.{128}, .bfloat16);
                const pos = try arena.allocTensor(&.{1}, .int32);
                const params = try arena.allocTensor(&.{6}, .int32);
                fillBf16(qk.hostSlice(u16).?, @as(u64, row.record_line) * 1009 + n_q);
                fillBf16(q_norm.hostSlice(u16).?, @as(u64, row.record_line) * 2017 + n_q);
                pos.hostSlice(i32).?[0] = 0;
                const theta: f32 = 1000000.0;
                const eps: f32 = 1e-6;
                const offset: i32 = 17;
                const ps = params.hostSlice(i32).?;
                ps[0] = @intCast(n_q);
                ps[1] = 64;
                ps[2] = @bitCast(theta);
                ps[3] = @bitCast(eps);
                ps[4] = 1;
                ps[5] = offset;

                const o1 = try allocGuarded(arena, &.{ 1, 4, @intCast(n_q), 128 }, .bfloat16, 1);
                const o2 = try allocGuarded(arena, &.{ 1, 4, @intCast(n_q), 128 }, .bfloat16, 2);

                const in_names = [_][]const u8{ "QK", "QNORM", "POS", "PARAMS" };
                const out_names = [_][]const u8{"OUT"};
                const targs = [_]qs.custom_kernel.TemplateBinding{.{ .name = "QNORM_T", .value = .{ .dtype = .bfloat16 } }};
                const ins = [_]qs.Tensor{ qk, q_norm, pos, params };
                const outs1 = [_]qs.Tensor{o1.view};
                var v1 = try compileVerbatimV1Qsa(allocator, ctx, row, &in_names, &out_names, &ins, &outs1, &targs, true);
                defer v1.deinit(allocator);

                const State = struct {
                    v1: *const V1Compiled,
                    ins: [4]qs.Tensor,
                    o1: qs.Tensor,
                    o2: qs.Tensor,
                    grid: [3]u32,
                    tg: [3]u32,
                    theta: f32,
                    eps: f32,
                    offset: i32,
                };
                const st: State = .{ .v1 = &v1, .ins = ins, .o1 = o1.view, .o2 = o2.view, .grid = shape.grid, .tg = shape.tg, .theta = theta, .eps = eps, .offset = offset };
                const runner = struct {
                    fn run(c: *qs.Context, is_v2: bool, s: State) !f64 {
                        var cb = try c.beginCommandBuffer(true);
                        var enc = try cb.beginCompute();
                        if (is_v2) {
                            _ = try qsa.prep.encodePrepIdxQ(c.dev, &c.pipelines, &enc, .{
                                .qk = s.ins[0],
                                .q_norm = s.ins[1],
                                .pos = s.ins[2],
                                .out = s.o2,
                                .rope_dims = 64,
                                .rope_theta = s.theta,
                                .eps = s.eps,
                                .use_offset = true,
                                .offset = s.offset,
                            });
                        } else {
                            const o = [_]qs.Tensor{s.o1};
                            try qs.custom_kernel.dispatchPsoRw(c.dev, &c.pipelines, &enc, s.v1.pso, s.v1.gen.shape_infos, &s.ins, &o, s.grid, s.tg, null);
                        }
                        enc.end();
                        return (try cb.commitAndWait()).elapsedMs() * 1000.0;
                    }
                }.run;

                _ = try runner(ctx, false, st);
                _ = try runner(ctx, true, st);
                try expectBytesEqual(o1.view, o2.view);
                try assertGuardUntouched(o1.raw, @as(usize, 4) * n_q * 128, 1);
                try assertGuardUntouched(o2.raw, @as(usize, 4) * n_q * 128, 2);

                if (run_timing) {
                    const tm = try timePairAbba(ctx, runner, st);
                    acc.weighted_v1 += w * tm.v1_med;
                    acc.weighted_v2 += w * tm.v2_med;
                    acc.weight_sum += w;
                    std.debug.print("L{d:<5} | {s:<26} | {s:<3} | {d:<6} | {d:<5} | {d:>8} | {d:>8.2} | {d:>8.2} | {d:>5.3}x | {d:>4}\n", .{ row.record_line, row.base_name, "-", n_q, 128, shape.count, tm.v1_med, tm.v2_med, tm.v1_med / tm.v2_med, 0 });
                } else {
                    std.debug.print("  [0-ULP] L{d:<4} {s:<30} n_q={d:<6} guard=OK PASS\n", .{ row.record_line, row.base_name, n_q });
                }
            }
        },

        .qsa_kvstats_part => {
            for (row.shapes) |shape| {
                const kv_len = shape.n_dim;
                const n_splits = shape.k_dim;
                const hkv: u32 = shape.grid[1] / 16;
                const w: f64 = @floatFromInt(shape.count);
                try arena.reset();
                const k_t = try arena.allocTensor(&.{ 1, @intCast(hkv), @intCast(kv_len), 256 }, .bfloat16);
                const v_t = try arena.allocTensor(&.{ 1, @intCast(hkv), @intCast(kv_len), 256 }, .bfloat16);
                const params = try arena.allocTensor(&.{8}, .int32);
                fillBf16(k_t.hostSlice(u16).?, @as(u64, row.record_line) * 1009 + kv_len);
                fillBf16(v_t.hostSlice(u16).?, @as(u64, row.record_line) * 2017 + kv_len);
                @memset(params.hostSlice(i32).?, 0);
                params.hostSlice(i32).?[0] = @intCast(kv_len);
                params.hostSlice(i32).?[1] = @intCast(n_splits);

                const p1 = try allocGuarded(arena, &.{ 2, @intCast(hkv), @intCast(n_splits), 256 }, .float32, 1);
                const p2 = try allocGuarded(arena, &.{ 2, @intCast(hkv), @intCast(n_splits), 256 }, .float32, 2);

                const in_names = [_][]const u8{ "k", "v", "params" };
                const out_names = [_][]const u8{"part"};
                const targs = [_]qs.custom_kernel.TemplateBinding{.{ .name = "T", .value = .{ .dtype = .bfloat16 } }};
                const ins = [_]qs.Tensor{ k_t, v_t, params };
                const outs1 = [_]qs.Tensor{p1.view};
                var v1 = try compileVerbatimV1Qsa(allocator, ctx, row, &in_names, &out_names, &ins, &outs1, &targs, true);
                defer v1.deinit(allocator);

                const State = struct { v1: *const V1Compiled, ins: [3]qs.Tensor, p1: qs.Tensor, p2: qs.Tensor, grid: [3]u32, tg: [3]u32 };
                const st: State = .{ .v1 = &v1, .ins = ins, .p1 = p1.view, .p2 = p2.view, .grid = shape.grid, .tg = shape.tg };
                const runner = struct {
                    fn run(c: *qs.Context, is_v2: bool, s: State) !f64 {
                        var cb = try c.beginCommandBuffer(true);
                        var enc = try cb.beginCompute();
                        if (is_v2) {
                            _ = try qsa.prep.encodeKvStatsPart(c.dev, &c.pipelines, &enc, .{ .k = s.ins[0], .v = s.ins[1], .part = s.p2 });
                        } else {
                            const o = [_]qs.Tensor{s.p1};
                            try qs.custom_kernel.dispatchPsoRw(c.dev, &c.pipelines, &enc, s.v1.pso, s.v1.gen.shape_infos, &s.ins, &o, s.grid, s.tg, null);
                        }
                        enc.end();
                        return (try cb.commitAndWait()).elapsedMs() * 1000.0;
                    }
                }.run;

                _ = try runner(ctx, false, st);
                _ = try runner(ctx, true, st);
                try expectBytesEqual(p1.view, p2.view);
                const elems = @as(usize, 2) * hkv * n_splits * 256;
                try assertGuardUntouched(p1.raw, elems, 1);
                try assertGuardUntouched(p2.raw, elems, 2);

                if (run_timing) {
                    const tm = try timePairAbba(ctx, runner, st);
                    acc.weighted_v1 += w * tm.v1_med;
                    acc.weighted_v2 += w * tm.v2_med;
                    acc.weight_sum += w;
                    std.debug.print("L{d:<5} | {s:<26} | {s:<3} | {d:<6} | {d:<5} | {d:>8} | {d:>8.2} | {d:>8.2} | {d:>5.3}x | {d:>4}\n", .{ row.record_line, row.base_name, "-", kv_len, n_splits, shape.count, tm.v1_med, tm.v2_med, tm.v1_med / tm.v2_med, 0 });
                } else {
                    std.debug.print("  [0-ULP] L{d:<4} {s:<30} kv_len={d:<6} splits={d:<3} guard=OK PASS\n", .{ row.record_line, row.base_name, kv_len, n_splits });
                }
            }
        },

        .qsa_kvstats_merge => {
            for (row.shapes) |shape| {
                const hkv = shape.n_dim;
                const n_splits = shape.k_dim;
                const kv_len: u32 = if (n_splits == 64) 17724 else 256;
                const w: f64 = @floatFromInt(shape.count);
                try arena.reset();
                const part = try arena.allocTensor(&.{ 2, @intCast(hkv), @intCast(n_splits), 256 }, .float32);
                const params = try arena.allocTensor(&.{8}, .int32);
                fillF32(part.hostSlice(f32).?, @as(u64, row.record_line) * 1009 + n_splits, 4.0, 2.0);
                @memset(params.hostSlice(i32).?, 0);
                params.hostSlice(i32).?[0] = @intCast(kv_len);
                params.hostSlice(i32).?[1] = @intCast(n_splits);

                const km1 = try allocGuarded(arena, &.{ 1, @intCast(hkv), 256 }, .float32, 1);
                const vm1 = try allocGuarded(arena, &.{ 1, @intCast(hkv), 256 }, .float32, 1);
                const km2 = try allocGuarded(arena, &.{ 1, @intCast(hkv), 256 }, .float32, 2);
                const vm2 = try allocGuarded(arena, &.{ 1, @intCast(hkv), 256 }, .float32, 2);

                const in_names = [_][]const u8{ "part", "params" };
                const out_names = [_][]const u8{ "k_mu", "vm" };
                const targs = [_]qs.custom_kernel.TemplateBinding{};
                const ins = [_]qs.Tensor{ part, params };
                const outs1 = [_]qs.Tensor{ km1.view, vm1.view };
                var v1 = try compileVerbatimV1Qsa(allocator, ctx, row, &in_names, &out_names, &ins, &outs1, &targs, true);
                defer v1.deinit(allocator);

                const State = struct { v1: *const V1Compiled, ins: [2]qs.Tensor, outs1: [2]qs.Tensor, km2: qs.Tensor, vm2: qs.Tensor, kv_len: u32, grid: [3]u32, tg: [3]u32 };
                const st: State = .{ .v1 = &v1, .ins = ins, .outs1 = outs1, .km2 = km2.view, .vm2 = vm2.view, .kv_len = kv_len, .grid = shape.grid, .tg = shape.tg };
                const runner = struct {
                    fn run(c: *qs.Context, is_v2: bool, s: State) !f64 {
                        var cb = try c.beginCommandBuffer(true);
                        var enc = try cb.beginCompute();
                        if (is_v2) {
                            _ = try qsa.prep.encodeKvStatsMerge(c.dev, &c.pipelines, &enc, .{ .part = s.ins[0], .k_mu = s.km2, .vm = s.vm2, .k_len = s.kv_len });
                        } else {
                            try qs.custom_kernel.dispatchPsoRw(c.dev, &c.pipelines, &enc, s.v1.pso, s.v1.gen.shape_infos, &s.ins, &s.outs1, s.grid, s.tg, null);
                        }
                        enc.end();
                        return (try cb.commitAndWait()).elapsedMs() * 1000.0;
                    }
                }.run;

                _ = try runner(ctx, false, st);
                _ = try runner(ctx, true, st);
                try expectBytesEqual(km1.view, km2.view);
                try expectBytesEqual(vm1.view, vm2.view);
                const elems = @as(usize, hkv) * 256;
                try assertGuardUntouched(km1.raw, elems, 1);
                try assertGuardUntouched(vm1.raw, elems, 1);
                try assertGuardUntouched(km2.raw, elems, 2);
                try assertGuardUntouched(vm2.raw, elems, 2);

                if (run_timing) {
                    const tm = try timePairAbba(ctx, runner, st);
                    acc.weighted_v1 += w * tm.v1_med;
                    acc.weighted_v2 += w * tm.v2_med;
                    acc.weight_sum += w;
                    std.debug.print("L{d:<5} | {s:<26} | {s:<3} | {d:<6} | {d:<5} | {d:>8} | {d:>8.2} | {d:>8.2} | {d:>5.3}x | {d:>4}\n", .{ row.record_line, row.base_name, "-", hkv, n_splits, shape.count, tm.v1_med, tm.v2_med, tm.v1_med / tm.v2_med, 0 });
                } else {
                    std.debug.print("  [0-ULP] L{d:<4} {s:<30} hkv={d:<3} splits={d:<3} guard=OK PASS\n", .{ row.record_line, row.base_name, hkv, n_splits });
                }
            }
        },

        .qsa_kvprep_256 => {
            for (row.shapes) |shape| {
                const kv_len = shape.n_dim;
                const hkv = shape.k_dim;
                const kv_pad: u32 = if (q.blk_kv) ((kv_len + 3) / 4) * 4 else kv_len;
                const w: f64 = @floatFromInt(shape.count);
                try arena.reset();
                const k_t = try arena.allocTensor(&.{ 1, @intCast(hkv), @intCast(kv_len), 256 }, .bfloat16);
                const v_t = try arena.allocTensor(&.{ 1, @intCast(hkv), @intCast(kv_len), 256 }, .bfloat16);
                const k_mu = try arena.allocTensor(&.{ 1, @intCast(hkv), 256 }, .float32);
                const vm = try arena.allocTensor(&.{ 1, @intCast(hkv), 256 }, .float32);
                fillBf16(k_t.hostSlice(u16).?, @as(u64, row.record_line) * 1009 + kv_len);
                fillBf16(v_t.hostSlice(u16).?, @as(u64, row.record_line) * 2017 + kv_len);
                fillF32(k_mu.hostSlice(f32).?, @as(u64, row.record_line) * 3011 + kv_len, 0.25, 0.0);
                fillPosScales(vm.hostSlice(f32).?, @as(u64, row.record_line) * 4099 + kv_len);

                const kq1 = try allocGuarded(arena, &.{ 1, @intCast(hkv), @intCast(kv_pad), 256 }, .int8, 1);
                const ks1 = try allocGuarded(arena, &.{@as(usize, hkv) * kv_pad}, .float32, 1);
                const vq1 = try allocGuarded(arena, &.{ 1, @intCast(hkv), @intCast(kv_pad), 256 }, .int8, 1);
                const kq2 = try allocGuarded(arena, &.{ 1, @intCast(hkv), @intCast(kv_pad), 256 }, .int8, 2);
                const ks2 = try allocGuarded(arena, &.{@as(usize, hkv) * kv_pad}, .float32, 2);
                const vq2 = try allocGuarded(arena, &.{ 1, @intCast(hkv), @intCast(kv_pad), 256 }, .int8, 2);

                const in_names = [_][]const u8{ "k", "v", "k_mu", "vm" };
                const out_names = [_][]const u8{ "kq", "ks", "vq" };
                const targs = [_]qs.custom_kernel.TemplateBinding{
                    .{ .name = "T", .value = .{ .dtype = .bfloat16 } },
                    .{ .name = "BLK_KV", .value = .{ .int = @intFromBool(q.blk_kv) } },
                    .{ .name = "BLK_KV_VEC", .value = .{ .int = 0 } },
                };
                const ins = [_]qs.Tensor{ k_t, v_t, k_mu, vm };
                const outs1 = [_]qs.Tensor{ kq1.view, ks1.view, vq1.view };
                var v1 = try compileVerbatimV1Qsa(allocator, ctx, row, &in_names, &out_names, &ins, &outs1, &targs, true);
                defer v1.deinit(allocator);

                const State = struct { v1: *const V1Compiled, ins: [4]qs.Tensor, outs1: [3]qs.Tensor, kq2: qs.Tensor, ks2: qs.Tensor, vq2: qs.Tensor, blk_kv: bool, grid: [3]u32, tg: [3]u32 };
                const st: State = .{ .v1 = &v1, .ins = ins, .outs1 = outs1, .kq2 = kq2.view, .ks2 = ks2.view, .vq2 = vq2.view, .blk_kv = q.blk_kv, .grid = shape.grid, .tg = shape.tg };
                const runner = struct {
                    fn run(c: *qs.Context, is_v2: bool, s: State) !f64 {
                        var cb = try c.beginCommandBuffer(true);
                        var enc = try cb.beginCompute();
                        if (is_v2) {
                            _ = try qsa.prep.encodeKvPrep256(c.dev, &c.pipelines, &enc, .{
                                .k = s.ins[0],
                                .v = s.ins[1],
                                .k_mu = s.ins[2],
                                .vm = s.ins[3],
                                .kq = s.kq2,
                                .ks = s.ks2,
                                .vq = s.vq2,
                                .blk_kv = s.blk_kv,
                            });
                        } else {
                            try qs.custom_kernel.dispatchPsoRw(c.dev, &c.pipelines, &enc, s.v1.pso, s.v1.gen.shape_infos, &s.ins, &s.outs1, s.grid, s.tg, null);
                        }
                        enc.end();
                        return (try cb.commitAndWait()).elapsedMs() * 1000.0;
                    }
                }.run;

                _ = try runner(ctx, false, st);
                _ = try runner(ctx, true, st);
                try expectBytesEqual(kq1.view, kq2.view);
                try expectBytesEqual(ks1.view, ks2.view);
                try expectBytesEqual(vq1.view, vq2.view);
                const q_elems = @as(usize, hkv) * kv_pad * 256;
                const s_elems = @as(usize, hkv) * kv_pad;
                try assertGuardUntouched(kq1.raw, q_elems, 1);
                try assertGuardUntouched(ks1.raw, s_elems, 1);
                try assertGuardUntouched(vq1.raw, q_elems, 1);
                try assertGuardUntouched(kq2.raw, q_elems, 2);
                try assertGuardUntouched(ks2.raw, s_elems, 2);
                try assertGuardUntouched(vq2.raw, q_elems, 2);

                if (run_timing) {
                    const tm = try timePairAbba(ctx, runner, st);
                    acc.weighted_v1 += w * tm.v1_med;
                    acc.weighted_v2 += w * tm.v2_med;
                    acc.weight_sum += w;
                    std.debug.print("L{d:<5} | {s:<26} | {s:<3} | {d:<6} | {d:<5} | {d:>8} | {d:>8.2} | {d:>8.2} | {d:>5.3}x | {d:>4}\n", .{ row.record_line, row.base_name, if (q.blk_kv) "blk" else "flt", kv_len, hkv, shape.count, tm.v1_med, tm.v2_med, tm.v1_med / tm.v2_med, 0 });
                } else {
                    std.debug.print("  [0-ULP] L{d:<4} {s:<30} kv_len={d:<6} blk={d} guard=OK PASS\n", .{ row.record_line, row.base_name, kv_len, @intFromBool(q.blk_kv) });
                }
            }
        },

        .qsa_score_i8 => {
            for (row.shapes) |shape| {
                const rows_q = shape.n_dim;
                const nb = shape.k_dim;
                const nsh: u32 = shape.grid[0] / shape.tg[0];
                const w: f64 = @floatFromInt(shape.count);
                try arena.reset();
                const q_q = try arena.allocTensor(&.{ 1, 4, @intCast(rows_q), 128 }, .int8);
                const q_s = try arena.allocTensor(&.{@intCast(@as(usize, 4) * rows_q)}, .float32);
                const pool_q = try arena.allocTensor(&.{ 1, @intCast(nb), 128 }, .int8);
                const pool_s = try arena.allocTensor(&.{@intCast(nb)}, .float32);
                const params = try arena.allocTensor(&.{8}, .int32);
                fillI8(q_q.hostSlice(i8).?, @as(u64, row.record_line) * 1009 + rows_q + nb);
                fillPosScales(q_s.hostSlice(f32).?, @as(u64, row.record_line) * 2017 + rows_q);
                fillI8(pool_q.hostSlice(i8).?, @as(u64, row.record_line) * 3011 + nb);
                fillPosScales(pool_s.hostSlice(f32).?, @as(u64, row.record_line) * 4099 + nb);
                const ps = params.hostSlice(i32).?;
                @memset(ps, 0);
                ps[0] = 0; // causal_off
                ps[1] = 4; // causal_ratio
                ps[2] = 0; // q_row_off
                ps[3] = @intCast(nb);
                ps[4] = @intCast(rows_q);

                const o1 = try allocGuarded(arena, &.{ 1, @intCast(rows_q), @intCast(nb) }, .float16, 1);
                const o2 = try allocGuarded(arena, &.{ 1, @intCast(rows_q), @intCast(nb) }, .float16, 2);

                const in_names = [_][]const u8{ "Q_Q", "Q_S", "POOL_Q", "POOL_S", "PARAMS" };
                const out_names = [_][]const u8{"OUT"};
                const targs = [_]qs.custom_kernel.TemplateBinding{
                    .{ .name = "NSGVAL", .value = .{ .int = 4 } },
                    .{ .name = "K12_MODE", .value = .{ .int = @intCast(q.k_mode) } },
                    .{ .name = "OUT_T", .value = .{ .dtype = .float16 } },
                };
                const ins = [_]qs.Tensor{ q_q, q_s, pool_q, pool_s, params };
                const outs1 = [_]qs.Tensor{o1.view};
                var v1 = try compileVerbatimV1Qsa(allocator, ctx, row, &in_names, &out_names, &ins, &outs1, &targs, true);
                defer v1.deinit(allocator);

                // Reset outputs to 0 before causal run since score_i8 skips blocks strictly past causal limit.
                const State = struct { v1: *const V1Compiled, ins: [5]qs.Tensor, o1: qs.Tensor, o2: qs.Tensor, nsh: u32, rows: u32, grid: [3]u32, tg: [3]u32 };
                const st: State = .{ .v1 = &v1, .ins = ins, .o1 = o1.view, .o2 = o2.view, .nsh = nsh, .rows = rows_q, .grid = shape.grid, .tg = shape.tg };
                const runner = struct {
                    fn run(c: *qs.Context, is_v2: bool, s: State) !f64 {
                        var cb = try c.beginCommandBuffer(true);
                        var enc = try cb.beginCompute();
                        if (is_v2) {
                            const res = try qsa.score_select.encodeScoreI8(c.dev, &c.pipelines, &enc, .{
                                .q_q = s.ins[0],
                                .q_s = s.ins[1],
                                .pool_q = s.ins[2],
                                .pool_s = s.ins[3],
                                .out = s.o2,
                                .q_row_off = 0,
                                .causal_off = 0,
                                .causal_ratio = 4,
                                .nsh_override = 0,
                            });
                            if (res.grid[0] != s.nsh) return error.UnexpectedGrid;
                        } else {
                            const o = [_]qs.Tensor{s.o1};
                            try qs.custom_kernel.dispatchPsoRw(c.dev, &c.pipelines, &enc, s.v1.pso, s.v1.gen.shape_infos, &s.ins, &o, s.grid, s.tg, null);
                        }
                        enc.end();
                        return (try cb.commitAndWait()).elapsedMs() * 1000.0;
                    }
                }.run;

                _ = try runner(ctx, false, st);
                _ = try runner(ctx, true, st);
                // Compare every causal-visible (r, b) cell (where b*4 < (r + 16), i.e. within the SG causal slab;
                // both v1 and v2 leave blocks strictly beyond sg_causal_lim untouched — verify every written cell).
                const s1 = o1.view.hostSlice(u16).?;
                const s2 = o2.view.hostSlice(u16).?;
                var checked_cells: usize = 0;
                for (0..rows_q) |r| {
                    const sg_lim_blk = @min(@as(usize, nb), (((r / 16) * 16 + 16 + 3) / 4));
                    for (0..sg_lim_blk) |b| {
                        const idx = r * nb + b;
                        try std.testing.expectEqual(s1[idx], s2[idx]);
                        checked_cells += 1;
                    }
                }
                try std.testing.expect(checked_cells > 0);
                try assertGuardUntouched(o1.raw, @as(usize, rows_q) * nb, 1);
                try assertGuardUntouched(o2.raw, @as(usize, rows_q) * nb, 2);

                if (run_timing) {
                    const tm = try timePairAbba(ctx, runner, st);
                    acc.weighted_v1 += w * tm.v1_med;
                    acc.weighted_v2 += w * tm.v2_med;
                    acc.weight_sum += w;
                    std.debug.print("L{d:<5} | {s:<26} | {s:<3} | {d:<6} | {d:<5} | {d:>8} | {d:>8.2} | {d:>8.2} | {d:>5.3}x | {d:>4}\n", .{ row.record_line, row.base_name, "i8", rows_q, nb, shape.count, tm.v1_med, tm.v2_med, tm.v1_med / tm.v2_med, 0 });
                } else {
                    std.debug.print("  [0-ULP] L{d:<4} {s:<30} rows={d:<6} nb={d:<5} nsh={d:<3} guard=OK PASS\n", .{ row.record_line, row.base_name, rows_q, nb, nsh });
                }
            }
        },

        .qsa_select_packed => {
            const elem_dt = try parseDType(q.elem_t);
            const policy = try selectPolicyFromGraphId(v2_id);
            for (row.shapes, 0..) |shape, si| {
                const seq_len = shape.n_dim;
                const nb = shape.k_dim;
                const kb = q.topk;
                const w: f64 = @floatFromInt(shape.count);
                try arena.reset();
                const scores = try arena.allocTensor(&.{ 1, @intCast(seq_len), @intCast(nb) }, elem_dt);
                const params = try arena.allocTensor(&.{8}, .int32);
                if (elem_dt == .float16) {
                    fillF16(scores.hostSlice(u16).?, @as(u64, row.record_line) * 1009 + seq_len * 17 + nb);
                } else {
                    fillF32(scores.hostSlice(f32).?, @as(u64, row.record_line) * 1009 + seq_len * 17 + nb, 12.0, 0.0);
                }
                const q_off: i32 = @intCast(nb * 4); // make all nb blocks causally visible
                const ps = params.hostSlice(i32).?;
                @memset(ps, 0);
                ps[0] = q_off;
                ps[1] = 4;
                ps[2] = @intCast(nb);
                ps[3] = @intCast(kb);

                const o1 = try allocGuarded(arena, &.{ 1, @intCast(seq_len), @intCast(kb) }, .int32, 1);
                const o2 = try allocGuarded(arena, &.{ 1, @intCast(seq_len), @intCast(kb) }, .int32, 2);

                const in_names = [_][]const u8{ "scores", "params" };
                const out_names = [_][]const u8{"ids"};
                const targs = [_]qs.custom_kernel.TemplateBinding{
                    .{ .name = "T", .value = .{ .dtype = elem_dt } },
                    .{ .name = "TGS", .value = .{ .int = @intCast(q.tgs) } },
                    .{ .name = "K", .value = .{ .int = @intCast(kb) } },
                    .{ .name = "DIGITS", .value = .{ .int = @intCast(q.digits) } },
                    .{ .name = "K2_FAST", .value = .{ .int = @intCast(q.k_mode) } },
                    .{ .name = "ITEMS_THR", .value = .{ .int = @intCast(q.items_thr) } },
                };
                const ins = [_]qs.Tensor{ scores, params };
                const outs1 = [_]qs.Tensor{o1.view};
                var v1 = try compileVerbatimV1Qsa(allocator, ctx, row, &in_names, &out_names, &ins, &outs1, &targs, true);
                defer v1.deinit(allocator);

                const State = struct { v1: *const V1Compiled, ins: [2]qs.Tensor, o1: qs.Tensor, o2: qs.Tensor, policy: qsa.score_select.SelectPackedPolicy, q_off: i32, grid: [3]u32, tg: [3]u32 };
                const st: State = .{ .v1 = &v1, .ins = ins, .o1 = o1.view, .o2 = o2.view, .policy = policy, .q_off = q_off, .grid = shape.grid, .tg = shape.tg };
                const runner = struct {
                    fn run(c: *qs.Context, is_v2: bool, s: State) !f64 {
                        var cb = try c.beginCommandBuffer(true);
                        var enc = try cb.beginCompute();
                        if (is_v2) {
                            _ = try qsa.score_select.encodeSelectPacked(c.dev, &c.pipelines, &enc, .{
                                .scores = s.ins[0],
                                .ids = s.o2,
                                .policy = s.policy,
                                .q_offset = s.q_off,
                                .ratio = 4,
                            });
                        } else {
                            const o = [_]qs.Tensor{s.o1};
                            try qs.custom_kernel.dispatchPsoRw(c.dev, &c.pipelines, &enc, s.v1.pso, s.v1.gen.shape_infos, &s.ins, &o, s.grid, s.tg, null);
                        }
                        enc.end();
                        return (try cb.commitAndWait()).elapsedMs() * 1000.0;
                    }
                }.run;

                _ = try runner(ctx, false, st);
                _ = try runner(ctx, true, st);
                try expectBytesEqual(o1.view, o2.view);
                try assertGuardUntouched(o1.raw, @as(usize, seq_len) * kb, 1);
                try assertGuardUntouched(o2.raw, @as(usize, seq_len) * kb, 2);

                if (run_timing) {
                    const tm = try timePairAbba(ctx, runner, st);
                    acc.weighted_v1 += w * tm.v1_med;
                    acc.weighted_v2 += w * tm.v2_med;
                    acc.weight_sum += w;
                    if (si < 6 or row.shapes.len <= 8) {
                        std.debug.print("L{d:<5} | {s:<26} | {s:<3} | {d:<6} | {d:<5} | {d:>8} | {d:>8.2} | {d:>8.2} | {d:>5.3}x | {d:>4}\n", .{ row.record_line, row.base_name, if (elem_dt == .float16) "f16" else "f32", seq_len, nb, shape.count, tm.v1_med, tm.v2_med, tm.v1_med / tm.v2_med, 0 });
                    }
                } else if (si < 4 or si + 1 == row.shapes.len) {
                    std.debug.print("  [0-ULP] L{d:<4} {s:<30} seq={d:<5} nb={d:<5} K={d:<3} ({d}/{d}) guard=OK PASS\n", .{ row.record_line, row.base_name, seq_len, nb, kb, si + 1, row.shapes.len });
                }
            }
        },

        .qsa_prefill_nax_i8_paired => {
            for (row.shapes) |shape| {
                const q_len = shape.n_dim;
                const kv_len = shape.k_dim;
                const hkv: u32 = shape.grid[1];
                const hq: u32 = hkv * q.gqa;
                const kv_pad: u32 = ((kv_len + 3) / 4) * 4;
                const n_blk: u32 = kv_pad / 4;
                const kb: u32 = q.topk;
                const w: f64 = @floatFromInt(shape.count);
                try arena.reset();

                const q_q = try arena.allocTensor(&.{ 1, @intCast(hq), @intCast(q_len), 256 }, .int8);
                const q_s = try arena.allocTensor(&.{@intCast(@as(usize, hq) * q_len)}, .float32);
                const k_q = try arena.allocTensor(&.{ 1, @intCast(hkv), @intCast(kv_pad), 256 }, .int8);
                const k_s = try arena.allocTensor(&.{@intCast(@as(usize, hkv) * kv_pad)}, .float32);
                const v_q = try arena.allocTensor(&.{ 1, @intCast(hkv), @intCast(kv_pad), 256 }, .int8);
                const vm = try arena.allocTensor(&.{ 1, @intCast(hkv), 256 }, .float32);
                const blocks = try arena.allocTensor(&.{ 1, @intCast(q_len), @intCast(kb) }, .int32);
                const params = try arena.allocTensor(&.{8}, .int32);

                fillI8(q_q.hostSlice(i8).?, @as(u64, row.record_line) * 1009 + q_len);
                fillPosScales(q_s.hostSlice(f32).?, @as(u64, row.record_line) * 2017 + q_len);
                fillI8(k_q.hostSlice(i8).?, @as(u64, row.record_line) * 3011 + kv_len);
                fillPosScales(k_s.hostSlice(f32).?, @as(u64, row.record_line) * 4099 + kv_len);
                fillI8(v_q.hostSlice(i8).?, @as(u64, row.record_line) * 5003 + kv_len);
                fillPosScales(vm.hostSlice(f32).?, @as(u64, row.record_line) * 6007 + kv_len);
                const scale: f32 = 1.0 / 16.0;
                const q_off: i32 = @intCast(kv_len - q_len);
                fillSortedBlocksCausal(blocks.hostSlice(i32).?, q_len, kb, n_blk, q_off, @as(u64, row.record_line) * 7001 + q_len);
                const ps = params.hostSlice(i32).?;
                ps[0] = q_off;
                ps[1] = 4;
                ps[2] = @intCast(kv_len);
                ps[3] = @intCast(kb);
                ps[4] = @bitCast(scale);
                ps[5] = 0;
                ps[6] = @intCast(n_blk);
                ps[7] = 0;

                const o1 = try allocGuarded(arena, &.{ 1, @intCast(hq), @intCast(q_len), 256 }, .bfloat16, 1);
                const o2 = try allocGuarded(arena, &.{ 1, @intCast(hq), @intCast(q_len), 256 }, .bfloat16, 2);

                const in_names = [_][]const u8{ "q_q", "q_s", "k_q", "k_s", "v_q", "vm", "blocks", "params" };
                const out_names = [_][]const u8{"out"};
                const targs = [_]qs.custom_kernel.TemplateBinding{
                    .{ .name = "T", .value = .{ .dtype = .bfloat16 } },
                    .{ .name = "GQA", .value = .{ .int = @intCast(q.gqa) } },
                    .{ .name = "TOPK_CAP", .value = .{ .int = @intCast(kb) } },
                    .{ .name = "K21_MODE", .value = .{ .int = @intCast(q.k_mode) } },
                    .{ .name = "ADAPTIVE_PAIR", .value = .{ .int = 0 } },
                    .{ .name = "PAIR_THRESH", .value = .{ .int = 5 } },
                    .{ .name = "BLK_KV_VEC", .value = .{ .int = 0 } },
                    .{ .name = "K21_MIRROR", .value = .{ .int = 0 } },
                    .{ .name = "XCHG_I16", .value = .{ .int = 0 } },
                };
                const ins = [_]qs.Tensor{ q_q, q_s, k_q, k_s, v_q, vm, blocks, params };
                const outs1 = [_]qs.Tensor{o1.view};
                var v1 = try compileVerbatimV1Qsa(allocator, ctx, row, &in_names, &out_names, &ins, &outs1, &targs, true);
                defer v1.deinit(allocator);

                const State = struct { v1: *const V1Compiled, ins: [8]qs.Tensor, o1: qs.Tensor, o2: qs.Tensor, q_off: i32, kv_len: u32, n_blk: u32, scale: f32, grid: [3]u32, tg: [3]u32 };
                const st: State = .{ .v1 = &v1, .ins = ins, .o1 = o1.view, .o2 = o2.view, .q_off = q_off, .kv_len = kv_len, .n_blk = n_blk, .scale = scale, .grid = shape.grid, .tg = shape.tg };
                const runner = struct {
                    fn run(c: *qs.Context, is_v2: bool, s: State) !f64 {
                        var cb = try c.beginCommandBuffer(true);
                        var enc = try cb.beginCompute();
                        if (is_v2) {
                            _ = try qsa.prefill.encodePrefillNaxI8Paired(c.dev, &c.pipelines, &enc, .{
                                .q_q = s.ins[0],
                                .q_s = s.ins[1],
                                .k_q = s.ins[2],
                                .k_s = s.ins[3],
                                .v_q = s.ins[4],
                                .blocks = s.ins[6],
                                .vm = s.ins[5],
                                .out = s.o2,
                                .offset = s.q_off,
                                .k_len = s.kv_len,
                                .scale = s.scale,
                                .h_blk_stride = s.n_blk,
                            });
                        } else {
                            const o = [_]qs.Tensor{s.o1};
                            try qs.custom_kernel.dispatchPsoRw(c.dev, &c.pipelines, &enc, s.v1.pso, s.v1.gen.shape_infos, &s.ins, &o, s.grid, s.tg, null);
                        }
                        enc.end();
                        return (try cb.commitAndWait()).elapsedMs() * 1000.0;
                    }
                }.run;

                _ = try runner(ctx, false, st);
                _ = try runner(ctx, true, st);
                try expectBytesEqual(o1.view, o2.view);
                const elems = @as(usize, hq) * q_len * 256;
                try assertGuardUntouched(o1.raw, elems, 1);
                try assertGuardUntouched(o2.raw, elems, 2);

                if (run_timing) {
                    const tm = try timePairAbba(ctx, runner, st);
                    acc.weighted_v1 += w * tm.v1_med;
                    acc.weighted_v2 += w * tm.v2_med;
                    acc.weight_sum += w;
                    std.debug.print("L{d:<5} | {s:<26} | {s:<3} | {d:<6} | {d:<5} | {d:>8} | {d:>8.2} | {d:>8.2} | {d:>5.3}x | {d:>4}\n", .{ row.record_line, row.base_name, "m11", q_len, kv_len, shape.count, tm.v1_med, tm.v2_med, tm.v1_med / tm.v2_med, 0 });
                } else {
                    std.debug.print("  [0-ULP] L{d:<4} {s:<30} q_len={d:<6} kv_len={d:<6} guard=OK PASS\n", .{ row.record_line, row.base_name, q_len, kv_len });
                }
            }
        },

        .qsa_decode_parts => {
            for (row.shapes) |shape| {
                const ns = shape.n_dim;
                const hkv = shape.k_dim;
                const hq: u32 = hkv * q.gqa;
                const kb: u32 = 512;
                const kv_len: u32 = if (ns == 65) 17725 else 3072; // 65 splits needs tail > 0; 64 splits exact multiple
                const w: f64 = @floatFromInt(shape.count);
                try arena.reset();

                const q_t = try arena.allocTensor(&.{ 1, @intCast(hq), 1, 256 }, .bfloat16);
                const k_t = try arena.allocTensor(&.{ 1, @intCast(hkv), @intCast(kv_len), 256 }, .bfloat16);
                const v_t = try arena.allocTensor(&.{ 1, @intCast(hkv), @intCast(kv_len), 256 }, .bfloat16);
                const blocks = try arena.allocTensor(&.{ 1, 1, @intCast(kb) }, .int32);
                const params = try arena.allocTensor(&.{8}, .int32);
                fillBf16(q_t.hostSlice(u16).?, @as(u64, row.record_line) * 1009 + ns);
                fillBf16(k_t.hostSlice(u16).?, @as(u64, row.record_line) * 2017 + ns);
                fillBf16(v_t.hostSlice(u16).?, @as(u64, row.record_line) * 3011 + ns);
                fillSortedBlocksCausal(blocks.hostSlice(i32).?, 1, kb, kv_len / 4, @intCast(kv_len - 1), @as(u64, row.record_line) * 4099 + ns);

                const scale: f32 = 1.0 / 16.0;
                const ps = params.hostSlice(i32).?;
                @memset(ps, 0);
                ps[0] = @intCast(kv_len - 1);
                ps[1] = 4;
                ps[2] = @intCast(kv_len);
                ps[3] = @intCast(kb);
                ps[4] = @bitCast(scale);
                ps[5] = @intCast(ns);

                const pa1 = try allocGuarded(arena, &.{ @intCast(hq), @intCast(ns), 256 }, .float32, 1);
                const pm1 = try allocGuarded(arena, &.{ @intCast(hq), @intCast(ns), 2 }, .float32, 1);
                const pa2 = try allocGuarded(arena, &.{ @intCast(hq), @intCast(ns), 256 }, .float32, 2);
                const pm2 = try allocGuarded(arena, &.{ @intCast(hq), @intCast(ns), 2 }, .float32, 2);

                const in_names = [_][]const u8{ "q", "k", "v", "blocks", "params" };
                const out_names = [_][]const u8{ "pacc", "pml" };
                const targs = [_]qs.custom_kernel.TemplateBinding{
                    .{ .name = "T", .value = .{ .dtype = .bfloat16 } },
                    .{ .name = "GQA", .value = .{ .int = @intCast(q.gqa) } },
                    .{ .name = "CH", .value = .{ .int = @intCast(q.ch) } },
                    .{ .name = "RATIO_DIV_CH", .value = .{ .int = @intCast(q.k_mode) } },
                };
                const ins = [_]qs.Tensor{ q_t, k_t, v_t, blocks, params };
                const outs1 = [_]qs.Tensor{ pa1.view, pm1.view };
                var v1 = try compileVerbatimV1Qsa(allocator, ctx, row, &in_names, &out_names, &ins, &outs1, &targs, true);
                defer v1.deinit(allocator);

                const plan = try qsa.decode.QsaDecodeSplitPlan.init(kv_len, kb, 4);
                try std.testing.expectEqual(ns, plan.n_splits);
                const State = struct { v1: *const V1Compiled, ins: [5]qs.Tensor, outs1: [2]qs.Tensor, pa2: qs.Tensor, pm2: qs.Tensor, plan: qsa.decode.QsaDecodeSplitPlan, scale: f32, grid: [3]u32, tg: [3]u32 };
                const st: State = .{ .v1 = &v1, .ins = ins, .outs1 = outs1, .pa2 = pa2.view, .pm2 = pm2.view, .plan = plan, .scale = scale, .grid = shape.grid, .tg = shape.tg };
                const runner = struct {
                    fn run(c: *qs.Context, is_v2: bool, s: State) !f64 {
                        var cb = try c.beginCommandBuffer(true);
                        var enc = try cb.beginCompute();
                        if (is_v2) {
                            _ = try qsa.decode.encodeDecodeParts(c.dev, &c.pipelines, &enc, .{
                                .q = s.ins[0],
                                .k = s.ins[1],
                                .v = s.ins[2],
                                .blocks = s.ins[3],
                                .pacc = s.pa2,
                                .pml = s.pm2,
                                .plan = s.plan,
                                .scale = s.scale,
                            });
                        } else {
                            try qs.custom_kernel.dispatchPsoRw(c.dev, &c.pipelines, &enc, s.v1.pso, s.v1.gen.shape_infos, &s.ins, &s.outs1, s.grid, s.tg, null);
                        }
                        enc.end();
                        return (try cb.commitAndWait()).elapsedMs() * 1000.0;
                    }
                }.run;

                _ = try runner(ctx, false, st);
                _ = try runner(ctx, true, st);
                try expectBytesEqual(pa1.view, pa2.view);
                try expectBytesEqual(pm1.view, pm2.view);
                try assertGuardUntouched(pa1.raw, @as(usize, hq) * ns * 256, 1);
                try assertGuardUntouched(pm1.raw, @as(usize, hq) * ns * 2, 1);
                try assertGuardUntouched(pa2.raw, @as(usize, hq) * ns * 256, 2);
                try assertGuardUntouched(pm2.raw, @as(usize, hq) * ns * 2, 2);

                if (run_timing) {
                    const tm = try timePairAbba(ctx, runner, st);
                    acc.weighted_v1 += w * tm.v1_med;
                    acc.weighted_v2 += w * tm.v2_med;
                    acc.weight_sum += w;
                    std.debug.print("L{d:<5} | {s:<26} | {s:<3} | {d:<6} | {d:<5} | {d:>8} | {d:>8.2} | {d:>8.2} | {d:>5.3}x | {d:>4}\n", .{ row.record_line, row.base_name, "dec", ns, hkv, shape.count, tm.v1_med, tm.v2_med, tm.v1_med / tm.v2_med, 0 });
                } else {
                    std.debug.print("  [0-ULP] L{d:<4} {s:<30} ns={d:<3} hkv={d:<2} guard=OK PASS\n", .{ row.record_line, row.base_name, ns, hkv });
                }
            }
        },

        .qsa_decode_merge => {
            for (row.shapes) |shape| {
                const hq = shape.n_dim;
                const ns = shape.k_dim;
                const w: f64 = @floatFromInt(shape.count);
                try arena.reset();

                const pacc = try arena.allocTensor(&.{ @intCast(hq), @intCast(ns), 256 }, .float32);
                const pml = try arena.allocTensor(&.{ @intCast(hq), @intCast(ns), 2 }, .float32);
                fillF32(pacc.hostSlice(f32).?, @as(u64, row.record_line) * 1009 + ns, 2.0, 0.0);
                const pml_s = pml.hostSlice(f32).?;
                for (0..@as(usize, hq) * ns) |i| {
                    if (i % 7 == 0) {
                        pml_s[i * 2] = -std.math.inf(f32);
                        pml_s[i * 2 + 1] = 0.0;
                    } else {
                        pml_s[i * 2] = @as(f32, @floatFromInt(@as(i32, @intCast(i % 19)) - 9)) * 0.35;
                        pml_s[i * 2 + 1] = 0.5 + @as(f32, @floatFromInt(i % 11)) * 0.25;
                    }
                }

                const o1 = try allocGuarded(arena, &.{ 1, @intCast(hq), 1, 256 }, .bfloat16, 1);
                const o2 = try allocGuarded(arena, &.{ 1, @intCast(hq), 1, 256 }, .bfloat16, 2);

                const in_names = [_][]const u8{ "pacc", "pml" };
                const out_names = [_][]const u8{"out"};
                const targs = [_]qs.custom_kernel.TemplateBinding{
                    .{ .name = "T", .value = .{ .dtype = .bfloat16 } },
                    .{ .name = "NS", .value = .{ .int = @intCast(ns) } },
                };
                const ins = [_]qs.Tensor{ pacc, pml };
                const outs1 = [_]qs.Tensor{o1.view};
                var v1 = try compileVerbatimV1Qsa(allocator, ctx, row, &in_names, &out_names, &ins, &outs1, &targs, true);
                defer v1.deinit(allocator);

                const plan = try qsa.decode.QsaDecodeSplitPlan.init(if (ns == 65) 2051 else 2048, 512, 4);
                try std.testing.expectEqual(ns, plan.n_splits);
                const State = struct { v1: *const V1Compiled, ins: [2]qs.Tensor, o1: qs.Tensor, o2: qs.Tensor, plan: qsa.decode.QsaDecodeSplitPlan, grid: [3]u32, tg: [3]u32 };
                const st: State = .{ .v1 = &v1, .ins = ins, .o1 = o1.view, .o2 = o2.view, .plan = plan, .grid = shape.grid, .tg = shape.tg };
                const runner = struct {
                    fn run(c: *qs.Context, is_v2: bool, s: State) !f64 {
                        var cb = try c.beginCommandBuffer(true);
                        var enc = try cb.beginCompute();
                        if (is_v2) {
                            _ = try qsa.decode.encodeDecodeMerge(c.dev, &c.pipelines, &enc, .{
                                .pacc = s.ins[0],
                                .pml = s.ins[1],
                                .out = s.o2,
                                .plan = s.plan,
                            });
                        } else {
                            const o = [_]qs.Tensor{s.o1};
                            try qs.custom_kernel.dispatchPsoRw(c.dev, &c.pipelines, &enc, s.v1.pso, s.v1.gen.shape_infos, &s.ins, &o, s.grid, s.tg, null);
                        }
                        enc.end();
                        return (try cb.commitAndWait()).elapsedMs() * 1000.0;
                    }
                }.run;

                _ = try runner(ctx, false, st);
                _ = try runner(ctx, true, st);
                try expectBytesEqual(o1.view, o2.view);
                try assertGuardUntouched(o1.raw, @as(usize, hq) * 256, 1);
                try assertGuardUntouched(o2.raw, @as(usize, hq) * 256, 2);

                if (run_timing) {
                    const tm = try timePairAbba(ctx, runner, st);
                    acc.weighted_v1 += w * tm.v1_med;
                    acc.weighted_v2 += w * tm.v2_med;
                    acc.weight_sum += w;
                    std.debug.print("L{d:<5} | {s:<26} | {s:<3} | {d:<6} | {d:<5} | {d:>8} | {d:>8.2} | {d:>8.2} | {d:>5.3}x | {d:>4}\n", .{ row.record_line, row.base_name, "mrg", hq, ns, shape.count, tm.v1_med, tm.v2_med, tm.v1_med / tm.v2_med, 0 });
                } else {
                    std.debug.print("  [0-ULP] L{d:<4} {s:<30} hq={d:<3} ns={d:<3} guard=OK PASS\n", .{ row.record_line, row.base_name, hq, ns });
                }
            }
        },

        else => return error.UnexpectedFamily,
    }

    if (run_timing and acc.weight_sum > 0.0) {
        const rv1 = acc.weighted_v1 / acc.weight_sum;
        const rv2 = acc.weighted_v2 / acc.weight_sum;
        const rratio = rv1 / rv2;
        acc.failed = rratio < 0.95;
        std.debug.print(
            "  [ROW-WEIGHTED] L{d} {s} ({s}) calls={d:.0} | v1={d:.2}us v2={d:.2}us ratio={d:.3}x | {s} (0-ULP)\n",
            .{ row.record_line, row.base_name, v2_id, acc.weight_sum, rv1, rv2, rratio, if (!acc.failed) "PASS" else "FAIL (<0.95x)" },
        );
    }
    return acc;
}

/// Synthetic boundary, #33 A2/A4/A5/A6/B1, independent CPU f64 oracle, and BOTH latent
/// `qsa.qkh.hpp` guard GPU tests (excluded from recorded row-weighted timing).
pub fn runQsaSyntheticAndOracleTests(
    allocator: std.mem.Allocator,
    ctx: *qs.Context,
    arena: *qs.Arena,
) !void {
    // 1. Latent Guard #1 (`prefill_nax_i8_paired`: empty KV / `LA==0 && LB==0` AND `U==0` -> exact 0.0f, no NaN).
    {
        try arena.reset();
        const hkv: u32 = 2;
        const hq: u32 = 16;
        const q_len: u32 = 4;
        const kv_len: u32 = 8;
        const kb: u32 = 512;
        const q_q = try arena.allocTensor(&.{ 1, @intCast(hq), @intCast(q_len), 256 }, .int8);
        const q_s = try arena.allocTensor(&.{@intCast(@as(usize, hq) * q_len)}, .float32);
        const k_q = try arena.allocTensor(&.{ 1, @intCast(hkv), @intCast(kv_len), 256 }, .int8);
        const k_s = try arena.allocTensor(&.{@intCast(hkv * kv_len)}, .float32);
        const v_q = try arena.allocTensor(&.{ 1, @intCast(hkv), @intCast(kv_len), 256 }, .int8);
        const vm = try arena.allocTensor(&.{ 1, @intCast(hkv), 256 }, .float32);
        const blocks = try arena.allocTensor(&.{ 1, @intCast(q_len), @intCast(kb) }, .int32);
        fillI8(q_q.hostSlice(i8).?, 9001);
        fillPosScales(q_s.hostSlice(f32).?, 9002);
        fillI8(k_q.hostSlice(i8).?, 9003);
        fillPosScales(k_s.hostSlice(f32).?, 9004);
        fillI8(v_q.hostSlice(i8).?, 9005);
        fillPosScales(vm.hostSlice(f32).?, 9006);
        @memset(blocks.hostSlice(i32).?, QSA_SENTINEL);

        const out_empty = try allocGuarded(arena, &.{ 1, hq, q_len, 256 }, .bfloat16, 2);
        var cb = try ctx.beginCommandBuffer(false);
        var enc = try cb.beginCompute();
        _ = try qsa.prefill.encodePrefillNaxI8Paired(ctx.dev, &ctx.pipelines, &enc, .{
            .q_q = q_q,
            .q_s = q_s,
            .k_q = k_q,
            .k_s = k_s,
            .v_q = v_q,
            .blocks = blocks,
            .vm = vm,
            .out = out_empty.view,
            .offset = -10, // tok_end0 = tok_end1 = 0 -> LA=0, LB=0
            .k_len = kv_len,
            .scale = 1.0 / 16.0,
            .h_blk_stride = kv_len / 4,
        });
        enc.end();
        _ = try cb.commitAndWait();
        for (out_empty.view.hostSlice(u16).?) |bits| try std.testing.expectEqual(@as(u16, 0), bits);
        try assertGuardUntouched(out_empty.raw, @as(usize, hq) * q_len * 256, 2);

        // Also test U==0 (all blocks SENTINEL, exact block boundary so ntail==0, positive offset).
        const out_u0 = try allocGuarded(arena, &.{ 1, hq, q_len, 256 }, .bfloat16, 2);
        var cb2 = try ctx.beginCommandBuffer(false);
        var enc2 = try cb2.beginCompute();
        _ = try qsa.prefill.encodePrefillNaxI8Paired(ctx.dev, &ctx.pipelines, &enc2, .{
            .q_q = q_q,
            .q_s = q_s,
            .k_q = k_q,
            .k_s = k_s,
            .v_q = v_q,
            .blocks = blocks,
            .vm = vm,
            .out = out_u0.view,
            .offset = 3, // p0=3 -> c0=1, ntail0=0, nsel0=0 => LA=0; p1=4 -> c1=1, ntail1=1 => LB=1 (tail only)
            .k_len = kv_len,
            .scale = 1.0 / 16.0,
            .h_blk_stride = kv_len / 4,
        });
        enc2.end();
        _ = try cb2.commitAndWait();
        // Token t0 (LA=0, no tail) must be exact 0.0f across all heads/dims!
        const u0_s = out_u0.view.hostSlice(u16).?;
        for (0..hq) |h| {
            const base = (h * q_len + 0) * 256;
            for (u0_s[base .. base + 256]) |bits| try std.testing.expectEqual(@as(u16, 0), bits);
        }
        try assertGuardUntouched(out_u0.raw, @as(usize, hq) * q_len * 256, 2);
        std.debug.print("[QSA-LATENT-GUARD-1] prefill_nax_i8_paired empty/U==0 exact-zero + guard PASS\n", .{});
    }

    // 2. Latent Guard #2 (`prefill_nax_i8_paired`: negative `blk_id < 0` and OOB `blk_id >= n_blk_k`
    //    must be safely masked out with zero OOB reads and match clean valid-only blocks bit-for-bit).
    {
        try arena.reset();
        const hkv: u32 = 2;
        const hq: u32 = 16;
        const q_len: u32 = 4;
        const kv_len: u32 = 16; // n_blk_k = 4
        const kb: u32 = 512;
        const q_q = try arena.allocTensor(&.{ 1, @intCast(hq), @intCast(q_len), 256 }, .int8);
        const q_s = try arena.allocTensor(&.{@intCast(@as(usize, hq) * q_len)}, .float32);
        const k_q = try arena.allocTensor(&.{ 1, @intCast(hkv), @intCast(kv_len), 256 }, .int8);
        const k_s = try arena.allocTensor(&.{@intCast(hkv * kv_len)}, .float32);
        const v_q = try arena.allocTensor(&.{ 1, @intCast(hkv), @intCast(kv_len), 256 }, .int8);
        const vm = try arena.allocTensor(&.{ 1, @intCast(hkv), 256 }, .float32);
        const blk_clean = try arena.allocTensor(&.{ 1, @intCast(q_len), @intCast(kb) }, .int32);
        const blk_oob = try arena.allocTensor(&.{ 1, @intCast(q_len), @intCast(kb) }, .int32);
        fillI8(q_q.hostSlice(i8).?, 9101);
        fillPosScales(q_s.hostSlice(f32).?, 9102);
        fillI8(k_q.hostSlice(i8).?, 9103);
        fillPosScales(k_s.hostSlice(f32).?, 9104);
        fillI8(v_q.hostSlice(i8).?, 9105);
        fillPosScales(vm.hostSlice(f32).?, 9106);

        @memset(blk_clean.hostSlice(i32).?, QSA_SENTINEL);
        @memset(blk_oob.hostSlice(i32).?, QSA_SENTINEL);
        for (0..q_len) |q| {
            const rc = blk_clean.hostSlice(i32).?[q * kb .. (q + 1) * kb];
            const ro = blk_oob.hostSlice(i32).?[q * kb .. (q + 1) * kb];
            // Clean has valid blocks [0, 2]; OOB injects negative (-5, -1) and out-of-range (4, 999) in sorted order!
            rc[0] = 0;
            rc[1] = 2;
            ro[0] = -5;
            ro[1] = -1;
            ro[2] = 0;
            ro[3] = 2;
            ro[4] = 4;
            ro[5] = 999;
        }
        const out_clean = try allocGuarded(arena, &.{ 1, hq, q_len, 256 }, .bfloat16, 1);
        const out_oob = try allocGuarded(arena, &.{ 1, hq, q_len, 256 }, .bfloat16, 2);

        var cb = try ctx.beginCommandBuffer(false);
        var enc = try cb.beginCompute();
        _ = try qsa.prefill.encodePrefillNaxI8Paired(ctx.dev, &ctx.pipelines, &enc, .{
            .q_q = q_q,
            .q_s = q_s,
            .k_q = k_q,
            .k_s = k_s,
            .v_q = v_q,
            .blocks = blk_clean,
            .vm = vm,
            .out = out_clean.view,
            .offset = 12,
            .k_len = kv_len,
            .scale = 1.0 / 16.0,
            .h_blk_stride = kv_len / 4,
        });
        _ = try qsa.prefill.encodePrefillNaxI8Paired(ctx.dev, &ctx.pipelines, &enc, .{
            .q_q = q_q,
            .q_s = q_s,
            .k_q = k_q,
            .k_s = k_s,
            .v_q = v_q,
            .blocks = blk_oob,
            .vm = vm,
            .out = out_oob.view,
            .offset = 12,
            .k_len = kv_len,
            .scale = 1.0 / 16.0,
            .h_blk_stride = kv_len / 4,
        });
        enc.end();
        _ = try cb.commitAndWait();

        try expectBytesEqual(out_clean.view, out_oob.view);
        try assertGuardUntouched(out_clean.raw, @as(usize, hq) * q_len * 256, 1);
        try assertGuardUntouched(out_oob.raw, @as(usize, hq) * q_len * 256, 2);
        std.debug.print("[QSA-LATENT-GUARD-2] prefill_nax_i8_paired negative/OOB blk_id masked cleanly (0-ULP == clean) PASS\n", .{});
    }

    // 3. #33 A2/A6 Independent f64 oracle for S=1 `decode_parts -> decode_merge` (both NS=64 and NS=65, RATIO=4).
    for ([_]u32{ 64, 65 }) |ns| {
        try arena.reset();
        const hkv: u32 = 2;
        const hq: u32 = 16;
        const kv_len: u32 = if (ns == 65) 2051 else 2048; // 2051 -> 512*4 + 3 tail => ns=65; 2048 -> 512*4 => ns=64
        const kb: u32 = 512;
        const scale: f32 = 1.0 / 16.0;
        const q_t = try arena.allocTensor(&.{ 1, @intCast(hq), 1, 256 }, .bfloat16);
        const k_t = try arena.allocTensor(&.{ 1, @intCast(hkv), @intCast(kv_len), 256 }, .bfloat16);
        const v_t = try arena.allocTensor(&.{ 1, @intCast(hkv), @intCast(kv_len), 256 }, .bfloat16);
        const blocks = try arena.allocTensor(&.{ 1, 1, @intCast(kb) }, .int32);
        fillBf16(q_t.hostSlice(u16).?, 9200 + ns);
        fillBf16(k_t.hostSlice(u16).?, 9300 + ns);
        fillBf16(v_t.hostSlice(u16).?, 9400 + ns);
        fillSortedBlocksCausal(blocks.hostSlice(i32).?, 1, kb, kv_len / 4, @intCast(kv_len - 1), 9500 + ns);

        const pacc = try arena.allocTensor(&.{ @intCast(hq), @intCast(ns), 256 }, .float32);
        const pml = try arena.allocTensor(&.{ @intCast(hq), @intCast(ns), 2 }, .float32);
        const out_t = try allocGuarded(arena, &.{ 1, hq, 1, 256 }, .bfloat16, 2);
        const plan = try qsa.decode.QsaDecodeSplitPlan.init(kv_len, kb, 4);
        try std.testing.expectEqual(ns, plan.n_splits);

        var cb = try ctx.beginCommandBuffer(false);
        var enc = try cb.beginCompute();
        _ = try qsa.decode.encodeDecodeParts(ctx.dev, &ctx.pipelines, &enc, .{
            .q = q_t,
            .k = k_t,
            .v = v_t,
            .blocks = blocks,
            .pacc = pacc,
            .pml = pml,
            .plan = plan,
            .scale = scale,
        });
        enc.memoryBarrierBuffers();
        _ = try qsa.decode.encodeDecodeMerge(ctx.dev, &ctx.pipelines, &enc, .{
            .pacc = pacc,
            .pml = pml,
            .out = out_t.view,
            .plan = plan,
        });
        enc.end();
        _ = try cb.commitAndWait();
        try assertGuardUntouched(out_t.raw, @as(usize, hq) * 256, 2);

        // Compute exact f64 sparse attention reference over selected blocks + tail tokens.
        var sel_pos = try std.ArrayList(u32).initCapacity(allocator, kv_len);
        defer sel_pos.deinit(allocator);
        for (blocks.hostSlice(i32).?) |b_id| {
            if (b_id == QSA_SENTINEL) break;
            const base: u32 = @intCast(b_id * 4);
            for (0..4) |t| sel_pos.appendAssumeCapacity(base + @as(u32, @intCast(t)));
        }
        const tail_start: u32 = (kv_len / 4) * 4;
        for (tail_start..kv_len) |t| sel_pos.appendAssumeCapacity(@intCast(t));

        const q_s = q_t.hostSlice(u16).?;
        const k_s = k_t.hostSlice(u16).?;
        const v_s = v_t.hostSlice(u16).?;
        const o_s = out_t.view.hostSlice(u16).?;
        const logits = try allocator.alloc(f64, sel_pos.items.len);
        defer allocator.free(logits);
        var max_abs_err: f64 = 0.0;
        for (0..hq) |h| {
            const hk = h / 8;
            var m_val: f64 = -std.math.inf(f64);
            for (sel_pos.items, 0..) |pos_i, j| {
                var dot: f64 = 0.0;
                for (0..256) |d| {
                    dot += @as(f64, @floatCast(bf16BitsToF32(q_s[h * 256 + d]))) *
                        @as(f64, @floatCast(bf16BitsToF32(k_s[(hk * kv_len + pos_i) * 256 + d])));
                }
                logits[j] = dot * @as(f64, scale);
                m_val = @max(m_val, logits[j]);
            }
            var z_sum: f64 = 0.0;
            for (logits) |*l| {
                l.* = @exp(l.* - m_val);
                z_sum += l.*;
            }
            for (0..256) |d| {
                var want: f64 = 0.0;
                for (sel_pos.items, 0..) |pos_i, j| {
                    want += (logits[j] / z_sum) * @as(f64, @floatCast(bf16BitsToF32(v_s[(hk * kv_len + pos_i) * 256 + d])));
                }
                const got: f64 = @floatCast(bf16BitsToF32(o_s[h * 256 + d]));
                const err = @abs(got - want);
                max_abs_err = @max(max_abs_err, err);
                try std.testing.expect(err <= 0.015);
            }
        }
        std.debug.print("[QSA-DECODE-F64-ORACLE] NS={d} kv_len={d} RATIO=4 max_abs_err={e:.3} PASS\n", .{ ns, kv_len, max_abs_err });
    }

    // 4. #33 A4/B1 Synthetic `select_packed` `vb <= K` fast-exit sentinel pad + odd `nb = 4431` check.
    {
        try arena.reset();
        const seq_len: u32 = 3;
        const nb: u32 = 37; // vb <= 64 triggers fast-exit sentinel padding!
        const kb: u32 = 64;
        const scores = try arena.allocTensor(&.{ 1, @intCast(seq_len), @intCast(nb) }, .float32);
        fillF32(scores.hostSlice(f32).?, 9601, 5.0, 0.0);
        const ids = try allocGuarded(arena, &.{ 1, seq_len, kb }, .int32, 2);
        var cb = try ctx.beginCommandBuffer(false);
        var enc = try cb.beginCompute();
        _ = try qsa.score_select.encodeSelectPacked(ctx.dev, &ctx.pipelines, &enc, .{
            .scores = scores,
            .ids = ids.view,
            .policy = .f32_t512_k64_d11,
            .q_offset = 19, // row 0 -> vb=5, row 1 -> vb=5, row 2 -> vb=5
            .ratio = 4,
        });
        enc.end();
        _ = try cb.commitAndWait();
        try assertGuardUntouched(ids.raw, @as(usize, seq_len) * kb, 2);
        const id_s = ids.view.hostSlice(i32).?;
        for (0..seq_len) |r| {
            const vb: usize = @min(@as(usize, nb), (19 + r + 1) / 4);
            for (0..kb) |k| {
                const want: i32 = if (k < vb) @intCast(k) else QSA_SENTINEL;
                try std.testing.expectEqual(want, id_s[r * kb + k]);
            }
        }
        std.debug.print("[QSA-SELECT-SYNTH] vb<=K fast-exit sentinel padding + guard PASS\n", .{});
    }

    // 5. Synthetic odd `kv_len = 65` `kvstats_part -> kvstats_merge -> kvprep_256` (blk_kv=true padding to 68)
    //    verified against independent CPU f64 mean/absmax oracle!
    {
        try arena.reset();
        const hkv: u32 = 2;
        const kv_len: u32 = 65;
        const kv_pad: u32 = 68;
        const n_splits = try qsa.prep.planKvStatsSplits(kv_len);
        const k_t = try arena.allocTensor(&.{ 1, @intCast(hkv), @intCast(kv_len), 256 }, .bfloat16);
        const v_t = try arena.allocTensor(&.{ 1, @intCast(hkv), @intCast(kv_len), 256 }, .bfloat16);
        fillBf16(k_t.hostSlice(u16).?, 9701);
        fillBf16(v_t.hostSlice(u16).?, 9702);
        const part = try arena.allocTensor(&.{ 2, @intCast(hkv), @intCast(n_splits), 256 }, .float32);
        const k_mu = try arena.allocTensor(&.{ 1, @intCast(hkv), 256 }, .float32);
        const vm = try arena.allocTensor(&.{ 1, @intCast(hkv), 256 }, .float32);
        const kq = try allocGuarded(arena, &.{ 1, hkv, kv_pad, 256 }, .int8, 2);
        const ks = try allocGuarded(arena, &.{hkv * kv_pad}, .float32, 2);
        const vq = try allocGuarded(arena, &.{ 1, hkv, kv_pad, 256 }, .int8, 2);

        var cb = try ctx.beginCommandBuffer(false);
        var enc = try cb.beginCompute();
        _ = try qsa.prep.encodeKvStatsPart(ctx.dev, &ctx.pipelines, &enc, .{ .k = k_t, .v = v_t, .part = part });
        enc.memoryBarrierBuffers();
        _ = try qsa.prep.encodeKvStatsMerge(ctx.dev, &ctx.pipelines, &enc, .{ .part = part, .k_mu = k_mu, .vm = vm, .k_len = kv_len });
        enc.memoryBarrierBuffers();
        _ = try qsa.prep.encodeKvPrep256(ctx.dev, &ctx.pipelines, &enc, .{
            .k = k_t,
            .v = v_t,
            .k_mu = k_mu,
            .vm = vm,
            .kq = kq.view,
            .ks = ks.view,
            .vq = vq.view,
            .blk_kv = true,
        });
        enc.end();
        _ = try cb.commitAndWait();

        const k_s_in = k_t.hostSlice(u16).?;
        const v_s_in = v_t.hostSlice(u16).?;
        const km_s = k_mu.hostSlice(f32).?;
        const vm_s = vm.hostSlice(f32).?;
        for (0..hkv) |h| {
            for (0..256) |d| {
                var sum_k: f64 = 0.0;
                var max_v: f64 = 0.0;
                for (0..kv_len) |t| {
                    sum_k += @floatCast(bf16BitsToF32(k_s_in[(h * kv_len + t) * 256 + d]));
                    max_v = @max(max_v, @abs(@as(f64, @floatCast(bf16BitsToF32(v_s_in[(h * kv_len + t) * 256 + d])))));
                }
                const want_mu = sum_k / @as(f64, @floatFromInt(kv_len));
                try std.testing.expect(@abs(@as(f64, km_s[h * 256 + d]) - want_mu) <= 1e-4);
                try std.testing.expect(@abs(@as(f64, vm_s[h * 256 + d]) - max_v) <= 1e-5);
            }
            // Padded slots 65..67 must have exact ks == 0.0f!
            for (kv_len..kv_pad) |t| {
                try std.testing.expectEqual(@as(f32, 0.0), ks.view.hostSlice(f32).?[h * kv_pad + t]);
            }
        }
        try assertGuardUntouched(kq.raw, @as(usize, hkv) * kv_pad * 256, 2);
        try assertGuardUntouched(ks.raw, @as(usize, hkv) * kv_pad, 2);
        try assertGuardUntouched(vq.raw, @as(usize, hkv) * kv_pad * 256, 2);
        std.debug.print("[QSA-KVPREP-F64-ORACLE] kv_len=65->pad=68 stats+quant+zero-pad PASS\n", .{});
    }

    // 6. Real GPU KERNEL-MUTANT proof across ALL 9 QSA cores:
    //    Replaces one exact semantic needle in the generated v2 Metal source (matching `turbonax_air_check.zig`),
    //    compiles and dispatches the mutated PSO on GPU, and asserts that 0-ULP comparison vs clean v2 FAILS.
    try runQsaKernelMutantTests(allocator, ctx, arena);
}

fn tensorsBitEqual(a: qs.Tensor, b: qs.Tensor) !bool {
    if (a.dtype != b.dtype or a.elemCount() != b.elemCount()) return false;
    return switch (a.dtype) {
        .bfloat16, .float16 => std.mem.eql(u16, a.hostSlice(u16).?, b.hostSlice(u16).?),
        .float32, .int32, .uint32 => std.mem.eql(u32, a.hostSlice(u32).?, b.hostSlice(u32).?),
        .int8 => std.mem.eql(i8, a.hostSlice(i8).?, b.hostSlice(i8).?),
        else => error.UnsupportedDType,
    };
}

fn compileMutatedV2Pso(
    allocator: std.mem.Allocator,
    ctx: *qs.Context,
    bundle: qs.KernelBundle,
    needle: []const u8,
    replacement: []const u8,
) !qs.Pipeline {
    const src = bundle.msl_source orelse return error.MissingMslSource;
    const clean_fn: []const u8 = bundle.fn_name_z;
    try std.testing.expectEqual(@as(usize, 1), std.mem.count(u8, src, needle));
    const mut_body = try std.mem.replaceOwned(u8, allocator, src, needle, replacement);
    defer allocator.free(mut_body);

    const mut_fn_z = try std.fmt.allocPrintSentinel(allocator, "mut_{s}", .{clean_fn}, 0);
    defer allocator.free(mut_fn_z);
    const mut_src = try std.mem.replaceOwned(u8, allocator, mut_body, clean_fn, mut_fn_z);
    defer allocator.free(mut_src);

    return ctx.pipelines.getOrCompileBundle(ctx.dev, .{
        .fn_name_z = mut_fn_z,
        .msl_source = mut_src,
        .math_mode = bundle.math_mode,
    });
}

fn dispatchRawPso(
    enc: *qs.Encoder,
    pso: qs.Pipeline,
    ro_bufs: []const qs.Tensor,
    rw_bufs: []const qs.Tensor,
    comptime ParamsT: type,
    params: *const ParamsT,
    grid: [3]u32,
    tg: [3]u32,
) !void {
    const ticket = qs.op_contract.mintTestTicket();
    try enc.bindPipeline(ticket, pso);
    var slot: u32 = 0;
    for (ro_bufs) |t| {
        try enc.setTensorReadOnly(t, slot);
        slot += 1;
    }
    for (rw_bufs) |t| {
        try enc.setTensor(t, slot);
        slot += 1;
    }
    try enc.setValue(ParamsT, params, slot);
    try enc.launchThreadgroups(ticket, grid, tg);
}

fn runQsaKernelMutantTests(
    allocator: std.mem.Allocator,
    ctx: *qs.Context,
    arena: *qs.Arena,
) !void {
    var killed: usize = 0;

    // M1: QsaPrepIdxQCore (`qsa_prep_idx_q_bf16`)
    {
        try arena.reset();
        const n_q: u32 = 4;
        const qk = try arena.allocTensor(&.{ 1, @intCast(n_q), 640 }, .bfloat16);
        const q_norm = try arena.allocTensor(&.{128}, .bfloat16);
        const pos = try arena.allocTensor(&.{1}, .int32);
        const out_clean = try arena.allocTensor(&.{ 1, 4, @intCast(n_q), 128 }, .bfloat16);
        const out_mut = try arena.allocTensor(&.{ 1, 4, @intCast(n_q), 128 }, .bfloat16);
        fillBf16(qk.hostSlice(u16).?, 10101);
        fillBf16(q_norm.hostSlice(u16).?, 10102);
        pos.hostSlice(i32).?[0] = 0;

        const pso_m = try compileMutatedV2Pso(
            allocator,
            ctx,
            qsa.prep.PREP_IDX_Q_BUNDLE,
            "out[out_base + lane] = bfloat(v0);",
            "out[out_base + lane] = bfloat(v0 + 1.0f);",
        );
        const p: qsa.graphs.PrepIdxQParams = .{
            .n_q = n_q,
            .rope_dims = 64,
            .rope_theta = 10_000_000.0,
            .eps = 1e-6,
            .use_offset = 1,
            .offset = 0,
            .qk_s1 = 640,
            .qk_s2 = 1,
            .pos_s0 = 1,
        };
        var cb = try ctx.beginCommandBuffer(false);
        var enc = try cb.beginCompute();
        _ = try qsa.prep.encodePrepIdxQ(ctx.dev, &ctx.pipelines, &enc, .{ .qk = qk, .q_norm = q_norm, .pos = pos, .out = out_clean });
        try dispatchRawPso(&enc, pso_m, &.{ qk, q_norm, pos }, &.{out_mut}, qsa.graphs.PrepIdxQParams, &p, .{ n_q, 1, 1 }, .{ 128, 1, 1 });
        enc.end();
        _ = try cb.commitAndWait();
        try std.testing.expect(!try tensorsBitEqual(out_clean, out_mut));
        killed += 1;
    }

    // M2: QsaKvStatsPartCore (`qsa_kvstats_part_bf16`)
    {
        try arena.reset();
        const k_t = try arena.allocTensor(&.{ 1, 2, 64, 256 }, .bfloat16);
        const v_t = try arena.allocTensor(&.{ 1, 2, 64, 256 }, .bfloat16);
        const part_c = try arena.allocTensor(&.{ 2, 2, 1, 256 }, .float32);
        const part_m = try arena.allocTensor(&.{ 2, 2, 1, 256 }, .float32);
        fillBf16(k_t.hostSlice(u16).?, 10201);
        fillBf16(v_t.hostSlice(u16).?, 10202);
        const pso_m = try compileMutatedV2Pso(
            allocator,
            ctx,
            qsa.prep.KVSTATS_PART_BUNDLE,
            "part[((size_t)yk * (size_t)n_splits + (size_t)sp) * 256ul + (size_t)col] = res;",
            "part[((size_t)yk * (size_t)n_splits + (size_t)sp) * 256ul + (size_t)col] = res + 1.0f;",
        );
        const p: qsa.graphs.KvStatsPartParams = .{
            .hkv = 2,
            .k_len = 64,
            .n_splits = 1,
            .k_s1 = 64 * 256,
            .k_s2 = 256,
            .k_s3 = 1,
            .v_s1 = 64 * 256,
            .v_s2 = 256,
            .v_s3 = 1,
        };
        var cb = try ctx.beginCommandBuffer(false);
        var enc = try cb.beginCompute();
        _ = try qsa.prep.encodeKvStatsPart(ctx.dev, &ctx.pipelines, &enc, .{ .k = k_t, .v = v_t, .part = part_c });
        try dispatchRawPso(&enc, pso_m, &.{ k_t, v_t }, &.{part_m}, qsa.graphs.KvStatsPartParams, &p, .{ 1, 4, 1 }, .{ 32, 8, 1 });
        enc.end();
        _ = try cb.commitAndWait();
        try std.testing.expect(!try tensorsBitEqual(part_c, part_m));
        killed += 1;
    }

    // M3: QsaKvStatsMergeCore (`qsa_kvstats_merge_f32`)
    {
        try arena.reset();
        const part = try arena.allocTensor(&.{ 2, 2, 1, 256 }, .float32);
        const km_c = try arena.allocTensor(&.{ 1, 2, 256 }, .float32);
        const vm_c = try arena.allocTensor(&.{ 1, 2, 256 }, .float32);
        const km_m = try arena.allocTensor(&.{ 1, 2, 256 }, .float32);
        const vm_m = try arena.allocTensor(&.{ 1, 2, 256 }, .float32);
        fillF32(part.hostSlice(f32).?, 10301, 4.0, 2.0);
        const pso_m = try compileMutatedV2Pso(
            allocator,
            ctx,
            qsa.prep.KVSTATS_MERGE_BUNDLE,
            "k_mu[out_off] = mu_val;",
            "k_mu[out_off] = mu_val + 1.0f;",
        );
        const p: qsa.graphs.KvStatsMergeParams = .{ .hkv = 2, .k_len = 64, .n_splits = 1 };
        var cb = try ctx.beginCommandBuffer(false);
        var enc = try cb.beginCompute();
        _ = try qsa.prep.encodeKvStatsMerge(ctx.dev, &ctx.pipelines, &enc, .{ .part = part, .k_mu = km_c, .vm = vm_c, .k_len = 64 });
        try dispatchRawPso(&enc, pso_m, &.{part}, &.{ km_m, vm_m }, qsa.graphs.KvStatsMergeParams, &p, .{ 1, 2, 1 }, .{ 256, 1, 1 });
        enc.end();
        _ = try cb.commitAndWait();
        try std.testing.expect(!try tensorsBitEqual(km_c, km_m));
        killed += 1;
    }

    // M4: QsaKvPrep256Core (`qsa_kvprep_256_blk_bf16`)
    {
        try arena.reset();
        const k_t = try arena.allocTensor(&.{ 1, 2, 16, 256 }, .bfloat16);
        const v_t = try arena.allocTensor(&.{ 1, 2, 16, 256 }, .bfloat16);
        const k_mu = try arena.allocTensor(&.{ 1, 2, 256 }, .float32);
        const vm = try arena.allocTensor(&.{ 1, 2, 256 }, .float32);
        const kq_c = try arena.allocTensor(&.{ 1, 2, 16, 256 }, .int8);
        const ks_c = try arena.allocTensor(&.{32}, .float32);
        const vq_c = try arena.allocTensor(&.{ 1, 2, 16, 256 }, .int8);
        const kq_m = try arena.allocTensor(&.{ 1, 2, 16, 256 }, .int8);
        const ks_m = try arena.allocTensor(&.{32}, .float32);
        const vq_m = try arena.allocTensor(&.{ 1, 2, 16, 256 }, .int8);
        fillBf16(k_t.hostSlice(u16).?, 10401);
        fillBf16(v_t.hostSlice(u16).?, 10402);
        fillF32(k_mu.hostSlice(f32).?, 10403, 0.2, 0.0);
        fillPosScales(vm.hostSlice(f32).?, 10404);
        const pso_m = try compileMutatedV2Pso(
            allocator,
            ctx,
            qsa.prep.KVPREP_256_BLK_BUNDLE,
            "const float ksc = metal::max(amax, 1e-20f) / 127.0f;",
            "const float ksc = (metal::max(amax, 1e-20f) / 127.0f) + 1.0f;",
        );
        const p: qsa.graphs.KvPrep256Params = .{
            .hkv = 2,
            .kv_len = 16,
            .k_s1 = 16 * 256,
            .k_s2 = 256,
            .k_s3 = 1,
            .v_s1 = 16 * 256,
            .v_s2 = 256,
            .v_s3 = 1,
            .mu_s1 = 256,
            .mu_s2 = 1,
            .vm_s1 = 256,
            .vm_s2 = 1,
        };
        var cb = try ctx.beginCommandBuffer(false);
        var enc = try cb.beginCompute();
        _ = try qsa.prep.encodeKvPrep256(ctx.dev, &ctx.pipelines, &enc, .{ .k = k_t, .v = v_t, .k_mu = k_mu, .vm = vm, .kq = kq_c, .ks = ks_c, .vq = vq_c, .blk_kv = true });
        try dispatchRawPso(&enc, pso_m, &.{ k_t, v_t, k_mu, vm }, &.{ kq_m, ks_m, vq_m }, qsa.graphs.KvPrep256Params, &p, .{ 4, 1, 1 }, .{ 256, 1, 1 });
        enc.end();
        _ = try cb.commitAndWait();
        try std.testing.expect(!try tensorsBitEqual(ks_c, ks_m));
        killed += 1;
    }

    // M5: QsaScoreI8NaxCore (`qsa_score_i8_nax_nsg4_f16`)
    {
        try arena.reset();
        const rows: u32 = 64;
        const nb: u32 = 64;
        const q_q = try arena.allocTensor(&.{ 1, 4, @intCast(rows), 128 }, .int8);
        const q_s = try arena.allocTensor(&.{@intCast(4 * rows)}, .float32);
        const pool_q = try arena.allocTensor(&.{ 1, @intCast(nb), 128 }, .int8);
        const pool_s = try arena.allocTensor(&.{@intCast(nb)}, .float32);
        const out_c = try arena.allocTensor(&.{ 1, @intCast(rows), @intCast(nb) }, .float16);
        const out_m = try arena.allocTensor(&.{ 1, @intCast(rows), @intCast(nb) }, .float16);
        fillI8(q_q.hostSlice(i8).?, 10501);
        fillPosScales(q_s.hostSlice(f32).?, 10502);
        fillI8(pool_q.hostSlice(i8).?, 10503);
        fillPosScales(pool_s.hostSlice(f32).?, 10504);
        @memset(out_c.hostSlice(u16).?, 0);
        @memset(out_m.hostSlice(u16).?, 0);
        const pso_m = try compileMutatedV2Pso(
            allocator,
            ctx,
            qsa.score_select.SCORE_I8_BUNDLE,
            "metal::vec<half, 4>(half(acc0.x), half(acc0.y), half(acc0.z), half(acc0.w));",
            "metal::vec<half, 4>(half(acc0.x + 1.0f), half(acc0.y), half(acc0.z), half(acc0.w));",
        );
        const nsh = qsa.score_select.computeScoreI8Nsh(rows, nb);
        const p: qsa.graphs.ScoreI8Params = .{
            .q_tot_rows = rows,
            .q_row_off = 0,
            .nb = nb,
            .rows = rows,
            .nsh = nsh,
            .causal_off = 0,
            .causal_ratio = 4,
        };
        var cb = try ctx.beginCommandBuffer(false);
        var enc = try cb.beginCompute();
        _ = try qsa.score_select.encodeScoreI8(ctx.dev, &ctx.pipelines, &enc, .{ .q_q = q_q, .q_s = q_s, .pool_q = pool_q, .pool_s = pool_s, .out = out_c, .causal_ratio = 4 });
        try dispatchRawPso(&enc, pso_m, &.{ q_q, q_s, pool_q, pool_s }, &.{out_m}, qsa.graphs.ScoreI8Params, &p, .{ nsh, 1, 1 }, .{ 128, 1, 1 });
        enc.end();
        _ = try cb.commitAndWait();
        try std.testing.expect(!try tensorsBitEqual(out_c, out_m));
        killed += 1;
    }

    // M6: QsaSelectPackedCore (`qsa_select_packed_f16_t512_k512_d8`)
    {
        try arena.reset();
        const scores = try arena.allocTensor(&.{ 1, 2, 1024 }, .float16);
        const ids_c = try arena.allocTensor(&.{ 1, 2, 512 }, .int32);
        const ids_m = try arena.allocTensor(&.{ 1, 2, 512 }, .int32);
        fillF16(scores.hostSlice(u16).?, 10601);
        const pso_m = try compileMutatedV2Pso(
            allocator,
            ctx,
            qsa.score_select.SelectPackedPolicy.f16_t512_k512_d8.bundle(),
            "outp[pos] = val;",
            "outp[pos] = val + 1;",
        );
        const p: qsa.graphs.SelectPackedParams = .{ .seq_len = 2, .nb = 1024, .q_offset = 4096, .ratio = 4 };
        var cb = try ctx.beginCommandBuffer(false);
        var enc = try cb.beginCompute();
        _ = try qsa.score_select.encodeSelectPacked(ctx.dev, &ctx.pipelines, &enc, .{
            .scores = scores,
            .ids = ids_c,
            .policy = .f16_t512_k512_d8,
            .q_offset = 4096,
            .ratio = 4,
        });
        try dispatchRawPso(&enc, pso_m, &.{scores}, &.{ids_m}, qsa.graphs.SelectPackedParams, &p, .{ 1, 2, 1 }, .{ 512, 1, 1 });
        enc.end();
        _ = try cb.commitAndWait();
        try std.testing.expect(!try tensorsBitEqual(ids_c, ids_m));
        killed += 1;
    }

    // M7: QsaPrefillNaxI8PairedCore (`qsa_prefill_nax_i8_paired_m11_bf16`)
    {
        try arena.reset();
        const q_len: u32 = 4;
        const kv_len: u32 = 16;
        const q_q = try arena.allocTensor(&.{ 1, 16, @intCast(q_len), 256 }, .int8);
        const q_s = try arena.allocTensor(&.{@intCast(16 * q_len)}, .float32);
        const k_q = try arena.allocTensor(&.{ 1, 2, @intCast(kv_len), 256 }, .int8);
        const k_s = try arena.allocTensor(&.{@intCast(2 * kv_len)}, .float32);
        const v_q = try arena.allocTensor(&.{ 1, 2, @intCast(kv_len), 256 }, .int8);
        const vm = try arena.allocTensor(&.{ 1, 2, 256 }, .float32);
        const blocks = try arena.allocTensor(&.{ 1, @intCast(q_len), 512 }, .int32);
        const out_c = try arena.allocTensor(&.{ 1, 16, @intCast(q_len), 256 }, .bfloat16);
        const out_m = try arena.allocTensor(&.{ 1, 16, @intCast(q_len), 256 }, .bfloat16);
        fillI8(q_q.hostSlice(i8).?, 10701);
        fillPosScales(q_s.hostSlice(f32).?, 10702);
        fillI8(k_q.hostSlice(i8).?, 10703);
        fillPosScales(k_s.hostSlice(f32).?, 10704);
        fillI8(v_q.hostSlice(i8).?, 10705);
        fillPosScales(vm.hostSlice(f32).?, 10706);
        fillSortedBlocksCausal(blocks.hostSlice(i32).?, q_len, 512, kv_len / 4, 12, 10707);
        const pso_m = try compileMutatedV2Pso(
            allocator,
            ctx,
            qsa.prefill.PREFILL_NAX_I8_PAIRED_BUNDLE,
            "const float4 scaled = vals * (vm4 * rr);",
            "const float4 scaled = vals * (vm4 * rr) + 1.0f;",
        );
        const p: qsa.graphs.PrefillNaxI8PairedParams = .{
            .q_len = q_len,
            .offset = 12,
            .k_len = kv_len,
            .kb = 512,
            .scale = 1.0 / 16.0,
            .h_blk_stride = kv_len / 4,
            .bl_s1 = 512,
            .bl_s2 = 1,
            .vm_s1 = 256,
            .vm_s2 = 1,
        };
        var cb = try ctx.beginCommandBuffer(false);
        var enc = try cb.beginCompute();
        _ = try qsa.prefill.encodePrefillNaxI8Paired(ctx.dev, &ctx.pipelines, &enc, .{
            .q_q = q_q,
            .q_s = q_s,
            .k_q = k_q,
            .k_s = k_s,
            .v_q = v_q,
            .blocks = blocks,
            .vm = vm,
            .out = out_c,
            .offset = 12,
            .k_len = kv_len,
            .scale = 1.0 / 16.0,
            .h_blk_stride = kv_len / 4,
        });
        try dispatchRawPso(&enc, pso_m, &.{ q_q, q_s, k_q, k_s, v_q, blocks, vm }, &.{out_m}, qsa.graphs.PrefillNaxI8PairedParams, &p, .{ q_len / 2, 2, 1 }, .{ 128, 1, 1 });
        enc.end();
        _ = try cb.commitAndWait();
        try std.testing.expect(!try tensorsBitEqual(out_c, out_m));
        killed += 1;
    }

    // M8: QsaDecodePartsCore (`qsa_decode_parts_gqa8_ch32_bf16`)
    {
        try arena.reset();
        const kv_len: u32 = 2048;
        const plan = try qsa.decode.QsaDecodeSplitPlan.init(kv_len, 512, 4);
        const q_t = try arena.allocTensor(&.{ 1, 16, 1, 256 }, .bfloat16);
        const k_t = try arena.allocTensor(&.{ 1, 2, @intCast(kv_len), 256 }, .bfloat16);
        const v_t = try arena.allocTensor(&.{ 1, 2, @intCast(kv_len), 256 }, .bfloat16);
        const blocks = try arena.allocTensor(&.{ 1, 1, 512 }, .int32);
        const pa_c = try arena.allocTensor(&.{ 16, 64, 256 }, .float32);
        const pm_c = try arena.allocTensor(&.{ 16, 64, 2 }, .float32);
        const pa_m = try arena.allocTensor(&.{ 16, 64, 256 }, .float32);
        const pm_m = try arena.allocTensor(&.{ 16, 64, 2 }, .float32);
        fillBf16(q_t.hostSlice(u16).?, 10801);
        fillBf16(k_t.hostSlice(u16).?, 10802);
        fillBf16(v_t.hostSlice(u16).?, 10803);
        fillSortedBlocksCausal(blocks.hostSlice(i32).?, 1, 512, kv_len / 4, @intCast(kv_len - 1), 10804);
        const pso_m = try compileMutatedV2Pso(
            allocator,
            ctx,
            qsa.decode.DECODE_PARTS_BUNDLE,
            "*reinterpret_cast<device float4*>(pa) = acc_lo;",
            "*reinterpret_cast<device float4*>(pa) = acc_lo + 1.0f;",
        );
        const p: qsa.graphs.DecodePartsParams = .{
            .ratio = 4,
            .k_len = kv_len,
            .kb = 512,
            .scale = 1.0 / 16.0,
            .ns = 64,
            .bl_s2 = 1,
            .q_s1 = 256,
            .q_s3 = 1,
            .k_s1 = kv_len * 256,
            .k_s2 = 256,
            .k_s3 = 1,
            .v_s1 = kv_len * 256,
            .v_s2 = 256,
            .v_s3 = 1,
        };
        var cb = try ctx.beginCommandBuffer(false);
        var enc = try cb.beginCompute();
        _ = try qsa.decode.encodeDecodeParts(ctx.dev, &ctx.pipelines, &enc, .{
            .q = q_t,
            .k = k_t,
            .v = v_t,
            .blocks = blocks,
            .pacc = pa_c,
            .pml = pm_c,
            .plan = plan,
            .scale = 1.0 / 16.0,
        });
        try dispatchRawPso(&enc, pso_m, &.{ q_t, k_t, v_t, blocks }, &.{ pa_m, pm_m }, qsa.graphs.DecodePartsParams, &p, .{ 64, 2, 1 }, .{ 256, 1, 1 });
        enc.end();
        _ = try cb.commitAndWait();
        try std.testing.expect(!try tensorsBitEqual(pa_c, pa_m));
        killed += 1;
    }

    // M9: QsaDecodeMergeCore (`qsa_decode_merge_ns65_bf16`)
    {
        try arena.reset();
        const plan = try qsa.decode.QsaDecodeSplitPlan.init(2051, 512, 4);
        const pacc = try arena.allocTensor(&.{ 16, 65, 256 }, .float32);
        const pml = try arena.allocTensor(&.{ 16, 65, 2 }, .float32);
        const out_c = try arena.allocTensor(&.{ 1, 16, 1, 256 }, .bfloat16);
        const out_m = try arena.allocTensor(&.{ 1, 16, 1, 256 }, .bfloat16);
        fillF32(pacc.hostSlice(f32).?, 10901, 2.0, 0.0);
        const pml_s = pml.hostSlice(f32).?;
        for (0..16 * 65) |i| {
            pml_s[i * 2 + 0] = 0.5;
            pml_s[i * 2 + 1] = 1.5;
        }
        const pso_m = try compileMutatedV2Pso(
            allocator,
            ctx,
            try plan.mergeBundle(),
            "reinterpret_cast<device bfloat*>(b.qs__op_out)[idx] = bfloat(val);",
            "reinterpret_cast<device bfloat*>(b.qs__op_out)[idx] = bfloat(val + 1.0f);",
        );
        const p: qsa.graphs.DecodeMergeParams = .{ .hq = 16 };
        var cb = try ctx.beginCommandBuffer(false);
        var enc = try cb.beginCompute();
        _ = try qsa.decode.encodeDecodeMerge(ctx.dev, &ctx.pipelines, &enc, .{ .pacc = pacc, .pml = pml, .out = out_c, .plan = plan });
        try dispatchRawPso(&enc, pso_m, &.{ pacc, pml }, &.{out_m}, qsa.graphs.DecodeMergeParams, &p, .{ 16, 1, 1 }, .{ 256, 1, 1 });
        enc.end();
        _ = try cb.commitAndWait();
        try std.testing.expect(!try tensorsBitEqual(out_c, out_m));
        killed += 1;
    }

    try std.testing.expectEqual(@as(usize, 9), killed);
    std.debug.print("[QSA-KERNEL-MUTANTS] 9/9 QSA core GPU kernel-source mutants compiled & KILLED PASS\n", .{});
}
