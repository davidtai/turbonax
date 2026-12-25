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
const harness = @import("gpu_gate_harness.zig");
const v1_qsa_src = @embedFile("v1_qsa_metal");

const QSA_SENTINEL: i32 = 0x7fffffff;
const ABBA_WARMUP = harness.ABBA_WARMUP;
const ABBA_ROUNDS = harness.ABBA_ROUNDS;
const ABBA_ITERS_PER_ROUND = harness.ABBA_ITERS_PER_ROUND;
const toQsMathMode = harness.toQsMathMode;
const f32ToBf16Bits = harness.f32ToBf16Bits;
const bf16BitsToF32 = harness.bf16BitsToF32;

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

fn parseDType(name: []const u8) !qs.DType {
    if (std.mem.eql(u8, name, "bfloat16")) return .bfloat16;
    if (std.mem.eql(u8, name, "float16")) return .float16;
    if (std.mem.eql(u8, name, "float32") or std.mem.eql(u8, name, "float")) return .float32;
    if (std.mem.eql(u8, name, "int8")) return .int8;
    return error.UnsupportedDType;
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
) !harness.GuardedTensor {
    var shape_i32: [qs.op_contract.MAX_DIMS]i32 = @splat(0);
    if (shape.len > shape_i32.len) return error.InvalidShape;
    for (shape, 0..) |d, i| shape_i32[i] = @intCast(d);
    return harness.allocGuardedTensor(arena, shape_i32[0..shape.len], dtype, sentinel_tag == 2);
}

fn assertGuardUntouched(raw: qs.Tensor, elems: usize, sentinel_tag: u8) !void {
    const is_v2 = (sentinel_tag == 2);
    switch (raw.dtype) {
        .bfloat16, .float16 => {
            const want = if (is_v2) harness.SENTINEL_BF16_V2 else harness.SENTINEL_BF16_V1;
            for (raw.hostSlice(u16).?[elems .. elems + harness.GUARD_ELEMS]) |v| try std.testing.expectEqual(want, v);
        },
        .float32 => {
            const want = if (is_v2) harness.SENTINEL_F32_BITS_V2 else harness.SENTINEL_F32_BITS_V1;
            for (raw.hostSlice(u32).?[elems .. elems + harness.GUARD_ELEMS]) |v| try std.testing.expectEqual(want, v);
        },
        .int32 => {
            const want = if (is_v2) harness.SENTINEL_I32_V2 else harness.SENTINEL_I32_V1;
            for (raw.hostSlice(i32).?[elems .. elems + harness.GUARD_ELEMS]) |v| try std.testing.expectEqual(want, v);
        },
        .uint32 => {
            const want = if (is_v2) harness.SENTINEL_U32_V2 else harness.SENTINEL_U32_V1;
            for (raw.hostSlice(u32).?[elems .. elems + harness.GUARD_ELEMS]) |v| try std.testing.expectEqual(want, v);
        },
        .int8 => {
            const want = if (is_v2) harness.SENTINEL_I8_V2 else harness.SENTINEL_I8_V1;
            for (raw.hostSlice(i8).?[elems .. elems + harness.GUARD_ELEMS]) |v| try std.testing.expectEqual(want, v);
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

fn makeStridedView(
    raw: qs.Tensor,
    shape: []const usize,
    strides: []const i64,
    byte_offset_add: usize,
) !qs.Tensor {
    var view = raw;
    view.ndim = @intCast(shape.len);
    for (0..shape.len) |i| {
        view.shape[i] = @intCast(shape[i]);
        view.strides[i] = strides[i];
    }
    if (byte_offset_add > 0) {
        view.tensor_loc = try view.tensor_loc.advanceBytes(byte_offset_add);
    }
    return view;
}

fn assertServedDispatchMeta(
    res: qsa.prep.DispatchResult,
    v2_id: []const u8,
    shape: table.RecordedShape,
) !void {
    try std.testing.expectEqualStrings(v2_id, res.graph_name);
    try std.testing.expectEqual(shape.tg, res.tg);
    for (0..3) |d| {
        try std.testing.expectEqual(shape.grid[d], res.grid[d] * res.tg[d]);
    }
}

/// Production-density strictly sorted unique causal block ids (`nsel = min(kb, avail_blk)`).
/// Populates all 512 slots whenever `avail_blk >= 512`, driving all 64/65 decode splits and
/// full `LA = 513, U <= 1026` multi-pass merge loops in prefill.
fn fillSortedBlocksDense(dst: []i32, q_len: u32, kb: u32, n_blk: u32, q_off: i32, seed: u64) void {
    var st = seed +% 0x9E3779B97F4A7C15;
    for (0..q_len) |q| {
        const row = dst[q * kb .. (q + 1) * kb];
        const pos: i32 = q_off + @as(i32, @intCast(q));
        const avail_blk: u32 = if (pos + 1 > 0) @min(n_blk, @as(u32, @intCast(@divTrunc(pos + 1, 4)))) else 0;
        const nsel: u32 = @min(kb, avail_blk);
        if (nsel == 0) {
            @memset(row, QSA_SENTINEL);
            continue;
        }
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
    return .{
        .v1_med = harness.medianUs(&t1),
        .v2_med = harness.medianUs(&t2),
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
                // Production recorded p01 shapes (`n_q in {1, 17724}`) pass wide projection views `C ~ 10240`;
                // short-run shapes (`n_q in {64, 3}`) fit `C = 512`.
                const c_dim: u32 = if (n_q == 1 or n_q == 17724) 10240 else 512;
                const w: f64 = @floatFromInt(shape.count);
                try arena.reset();
                const qk = try arena.allocTensor(&.{ 1, @intCast(n_q), @intCast(c_dim) }, .bfloat16);
                const q_norm = try arena.allocTensor(&.{128}, .bfloat16);
                const pos = try arena.allocTensor(&.{1}, .int32);
                const params = try arena.allocTensor(&.{6}, .int32);
                fillBf16(qk.hostSlice(u16).?, @as(u64, row.record_line) * 1009 + n_q);
                fillBf16(q_norm.hostSlice(u16).?, @as(u64, row.record_line) * 2017 + n_q);
                pos.hostSlice(i32).?[0] = 0;
                const theta: f32 = if (c_dim > 512) 10_000_000.0 else 1_000_000.0;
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
                    shape: table.RecordedShape,
                    v2_id: []const u8,
                    theta: f32,
                    eps: f32,
                    offset: i32,
                };
                const st: State = .{ .v1 = &v1, .ins = ins, .o1 = o1.view, .o2 = o2.view, .shape = shape, .v2_id = v2_id, .theta = theta, .eps = eps, .offset = offset };
                const runner = struct {
                    fn run(c: *qs.Context, is_v2: bool, s: State) !f64 {
                        var cb = try c.beginCommandBuffer(true);
                        var enc = try cb.beginCompute();
                        if (is_v2) {
                            const res = try qsa.prep.encodePrepIdxQ(c.dev, &c.pipelines, &enc, .{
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
                            try assertServedDispatchMeta(res, s.v2_id, s.shape);
                        } else {
                            const o = [_]qs.Tensor{s.o1};
                            try qs.custom_kernel.dispatchPsoRw(c.dev, &c.pipelines, &enc, s.v1.pso, s.v1.gen.shape_infos, &s.ins, &o, s.shape.grid, s.shape.tg, null);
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
                    std.debug.print("L{d:<5} | {s:<26} | {s:<3} | {d:<6} | {d:<5} | {d:>8} | {d:>8.2} | {d:>8.2} | {d:>5.3}x | {d:>4}\n", .{ row.record_line, row.base_name, "-", n_q, c_dim, shape.count, tm.v1_med, tm.v2_med, tm.v1_med / tm.v2_med, 0 });
                } else {
                    std.debug.print("  [0-ULP] L{d:<4} {s:<30} n_q={d:<6} C={d:<5} guard=OK PASS\n", .{ row.record_line, row.base_name, n_q, c_dim });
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

                const State = struct { v1: *const V1Compiled, ins: [3]qs.Tensor, p1: qs.Tensor, p2: qs.Tensor, shape: table.RecordedShape, v2_id: []const u8 };
                const st: State = .{ .v1 = &v1, .ins = ins, .p1 = p1.view, .p2 = p2.view, .shape = shape, .v2_id = v2_id };
                const runner = struct {
                    fn run(c: *qs.Context, is_v2: bool, s: State) !f64 {
                        var cb = try c.beginCommandBuffer(true);
                        var enc = try cb.beginCompute();
                        if (is_v2) {
                            const res = try qsa.prep.encodeKvStatsPart(c.dev, &c.pipelines, &enc, .{ .k = s.ins[0], .v = s.ins[1], .part = s.p2 });
                            try assertServedDispatchMeta(res, s.v2_id, s.shape);
                        } else {
                            const o = [_]qs.Tensor{s.p1};
                            try qs.custom_kernel.dispatchPsoRw(c.dev, &c.pipelines, &enc, s.v1.pso, s.v1.gen.shape_infos, &s.ins, &o, s.shape.grid, s.shape.tg, null);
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
            const part_row = try findRowByLine(254);
            for (row.shapes) |shape| {
                const hkv = shape.n_dim;
                const n_splits = shape.k_dim;
                // Derive `kv_len` divisors directly from the paired `kvstats_part` (`L254`) table rows
                // matching `n_splits` so the list never drifts when the table is regenerated.
                var kv_lens_buf: [16]u32 = undefined;
                var kv_lens_len: usize = 0;
                for (part_row.shapes) |ps| {
                    if (ps.k_dim == n_splits) {
                        var dup = false;
                        for (kv_lens_buf[0..kv_lens_len]) |prev| {
                            if (prev == ps.n_dim) dup = true;
                        }
                        if (!dup) {
                            kv_lens_buf[kv_lens_len] = ps.n_dim;
                            kv_lens_len += 1;
                        }
                    }
                }
                try std.testing.expect(kv_lens_len > 0);
                const kv_lens = kv_lens_buf[0..kv_lens_len];
                const w: f64 = @floatFromInt(shape.count);
                for (kv_lens, 0..) |kv_len, ki| {
                    try arena.reset();
                    const part = try arena.allocTensor(&.{ 2, @intCast(hkv), @intCast(n_splits), 256 }, .float32);
                    const params = try arena.allocTensor(&.{8}, .int32);
                    fillF32(part.hostSlice(f32).?, @as(u64, row.record_line) * 1009 + n_splits + kv_len, 4.0, 2.0);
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

                    const State = struct { v1: *const V1Compiled, ins: [2]qs.Tensor, outs1: [2]qs.Tensor, km2: qs.Tensor, vm2: qs.Tensor, kv_len: u32, shape: table.RecordedShape, v2_id: []const u8 };
                    const st: State = .{ .v1 = &v1, .ins = ins, .outs1 = outs1, .km2 = km2.view, .vm2 = vm2.view, .kv_len = kv_len, .shape = shape, .v2_id = v2_id };
                    const runner = struct {
                        fn run(c: *qs.Context, is_v2: bool, s: State) !f64 {
                            var cb = try c.beginCommandBuffer(true);
                            var enc = try cb.beginCompute();
                            if (is_v2) {
                                const res = try qsa.prep.encodeKvStatsMerge(c.dev, &c.pipelines, &enc, .{ .part = s.ins[0], .k_mu = s.km2, .vm = s.vm2, .k_len = s.kv_len });
                                try assertServedDispatchMeta(res, s.v2_id, s.shape);
                            } else {
                                try qs.custom_kernel.dispatchPsoRw(c.dev, &c.pipelines, &enc, s.v1.pso, s.v1.gen.shape_infos, &s.ins, &s.outs1, s.shape.grid, s.shape.tg, null);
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

                    if (run_timing and ki == 0) {
                        const tm = try timePairAbba(ctx, runner, st);
                        acc.weighted_v1 += w * tm.v1_med;
                        acc.weighted_v2 += w * tm.v2_med;
                        acc.weight_sum += w;
                        std.debug.print("L{d:<5} | {s:<26} | {s:<3} | {d:<6} | {d:<5} | {d:>8} | {d:>8.2} | {d:>8.2} | {d:>5.3}x | {d:>4}\n", .{ row.record_line, row.base_name, "-", hkv, n_splits, shape.count, tm.v1_med, tm.v2_med, tm.v1_med / tm.v2_med, 0 });
                    } else if (!run_timing) {
                        std.debug.print("  [0-ULP] L{d:<4} {s:<30} hkv={d:<3} splits={d:<3} kv_len={d:<5} guard=OK PASS\n", .{ row.record_line, row.base_name, hkv, n_splits, kv_len });
                    }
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

                const State = struct { v1: *const V1Compiled, ins: [4]qs.Tensor, outs1: [3]qs.Tensor, kq2: qs.Tensor, ks2: qs.Tensor, vq2: qs.Tensor, blk_kv: bool, shape: table.RecordedShape, v2_id: []const u8 };
                const st: State = .{ .v1 = &v1, .ins = ins, .outs1 = outs1, .kq2 = kq2.view, .ks2 = ks2.view, .vq2 = vq2.view, .blk_kv = q.blk_kv, .shape = shape, .v2_id = v2_id };
                const runner = struct {
                    fn run(c: *qs.Context, is_v2: bool, s: State) !f64 {
                        var cb = try c.beginCommandBuffer(true);
                        var enc = try cb.beginCompute();
                        if (is_v2) {
                            const res = try qsa.prep.encodeKvPrep256(c.dev, &c.pipelines, &enc, .{
                                .k = s.ins[0],
                                .v = s.ins[1],
                                .k_mu = s.ins[2],
                                .vm = s.ins[3],
                                .kq = s.kq2,
                                .ks = s.ks2,
                                .vq = s.vq2,
                                .blk_kv = s.blk_kv,
                            });
                            try assertServedDispatchMeta(res, s.v2_id, s.shape);
                        } else {
                            try qs.custom_kernel.dispatchPsoRw(c.dev, &c.pipelines, &enc, s.v1.pso, s.v1.gen.shape_infos, &s.ins, &s.outs1, s.shape.grid, s.shape.tg, null);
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
                // Fresh prefill `(17724, 4431)` runs at `causal_off = 0`; chunked 128-row shapes run at
                // served `causal_off = nb * 4 - rows_q` so all slabs and `half4` vec stores at `n0 >= 32` execute.
                const causal_off: i32 = if (rows_q == 128 and nb * 4 >= rows_q)
                    @intCast(nb * 4 - rows_q)
                else
                    0;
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
                ps[0] = causal_off; // causal_off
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

                const State = struct { v1: *const V1Compiled, ins: [5]qs.Tensor, o1: qs.Tensor, o2: qs.Tensor, causal_off: i32, shape: table.RecordedShape, v2_id: []const u8 };
                const st: State = .{ .v1 = &v1, .ins = ins, .o1 = o1.view, .o2 = o2.view, .causal_off = causal_off, .shape = shape, .v2_id = v2_id };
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
                                .causal_off = s.causal_off,
                                .causal_ratio = 4,
                                .nsh_override = 0,
                            });
                            try assertServedDispatchMeta(res, s.v2_id, s.shape);
                        } else {
                            const o = [_]qs.Tensor{s.o1};
                            try qs.custom_kernel.dispatchPsoRw(c.dev, &c.pipelines, &enc, s.v1.pso, s.v1.gen.shape_infos, &s.ins, &o, s.shape.grid, s.shape.tg, null);
                        }
                        enc.end();
                        return (try cb.commitAndWait()).elapsedMs() * 1000.0;
                    }
                }.run;

                _ = try runner(ctx, false, st);
                _ = try runner(ctx, true, st);
                // Exact 32-column slab-level verification of EVERY cell in [0..rows_q, 0..nb):
                // both v1 and v2 write whole 32-block slabs where `n0 * 4 < causal_off + qrow0 + 16`,
                // and MUST leave all slabs past that frontier strictly untouched (`0x5A5A` / `0xA5A5`).
                const s1 = o1.view.hostSlice(u16).?;
                const s2 = o2.view.hostSlice(u16).?;
                var checked_cells: usize = 0;
                for (0..rows_q) |r| {
                    const sg_causal_lim: i64 = @as(i64, causal_off) + @as(i64, @intCast((r / 16) * 16 + 16));
                    const written_blk: usize = if (sg_causal_lim <= 0)
                        0
                    else
                        @min(@as(usize, nb), @as(usize, @intCast((((@as(u64, @intCast(sg_causal_lim)) - 1) / 4) / 32 + 1) * 32)));
                    for (0..written_blk) |b| {
                        const idx = r * nb + b;
                        try std.testing.expectEqual(s1[idx], s2[idx]);
                        checked_cells += 1;
                    }
                    for (written_blk..nb) |b| {
                        const idx = r * nb + b;
                        try std.testing.expectEqual(harness.SENTINEL_BF16_V1, s1[idx]);
                        try std.testing.expectEqual(harness.SENTINEL_BF16_V2, s2[idx]);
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
                    std.debug.print("  [0-ULP] L{d:<4} {s:<30} rows={d:<6} nb={d:<5} off={d:<5} nsh={d:<3} guard=OK PASS\n", .{ row.record_line, row.base_name, rows_q, nb, causal_off, nsh });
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
                // Realistic served offsets:
                // - Fresh prefill (`seq_len == 17724` L274, or `si == 0` on `k64` L237): `q_off = 0` so both
                //   the `vb <= K` fast-exit with SENTINEL padding AND causal clipping `vb < nb` compare vs v1!
                // - Decode / chunked shapes: `q_off = max(0, nb*4 - seq_len)` so causal clipping runs on every shape.
                const q_off: i32 = if (seq_len == 17724 or (policy == .f32_t512_k64_d11 and si == 0))
                    0
                else if (nb * 4 >= seq_len)
                    @intCast(nb * 4 - seq_len)
                else
                    0;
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

                const State = struct { v1: *const V1Compiled, ins: [2]qs.Tensor, o1: qs.Tensor, o2: qs.Tensor, policy: qsa.score_select.SelectPackedPolicy, q_off: i32, shape: table.RecordedShape, v2_id: []const u8 };
                const st: State = .{ .v1 = &v1, .ins = ins, .o1 = o1.view, .o2 = o2.view, .policy = policy, .q_off = q_off, .shape = shape, .v2_id = v2_id };
                const runner = struct {
                    fn run(c: *qs.Context, is_v2: bool, s: State) !f64 {
                        var cb = try c.beginCommandBuffer(true);
                        var enc = try cb.beginCompute();
                        if (is_v2) {
                            const res = try qsa.score_select.encodeSelectPacked(c.dev, &c.pipelines, &enc, .{
                                .scores = s.ins[0],
                                .ids = s.o2,
                                .policy = s.policy,
                                .q_offset = s.q_off,
                                .ratio = 4,
                            });
                            try assertServedDispatchMeta(res, s.v2_id, s.shape);
                        } else {
                            const o = [_]qs.Tensor{s.o1};
                            try qs.custom_kernel.dispatchPsoRw(c.dev, &c.pipelines, &enc, s.v1.pso, s.v1.gen.shape_infos, &s.ins, &o, s.shape.grid, s.shape.tg, null);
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
                // Production-density fill (`nsel = min(512, avail_blk)` -> full `LA=513, U<=1026` merge on long rows!).
                fillSortedBlocksDense(blocks.hostSlice(i32).?, q_len, kb, n_blk, q_off, @as(u64, row.record_line) * 7001 + q_len);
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

                const State = struct { v1: *const V1Compiled, ins: [8]qs.Tensor, o1: qs.Tensor, o2: qs.Tensor, q_off: i32, kv_len: u32, n_blk: u32, scale: f32, shape: table.RecordedShape, v2_id: []const u8 };
                const st: State = .{ .v1 = &v1, .ins = ins, .o1 = o1.view, .o2 = o2.view, .q_off = q_off, .kv_len = kv_len, .n_blk = n_blk, .scale = scale, .shape = shape, .v2_id = v2_id };
                const runner = struct {
                    fn run(c: *qs.Context, is_v2: bool, s: State) !f64 {
                        var cb = try c.beginCommandBuffer(true);
                        var enc = try cb.beginCompute();
                        if (is_v2) {
                            const res = try qsa.prefill.encodePrefillNaxI8Paired(c.dev, &c.pipelines, &enc, .{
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
                            try assertServedDispatchMeta(res, s.v2_id, s.shape);
                        } else {
                            const o = [_]qs.Tensor{s.o1};
                            try qs.custom_kernel.dispatchPsoRw(c.dev, &c.pipelines, &enc, s.v1.pso, s.v1.gen.shape_infos, &s.ins, &o, s.shape.grid, s.shape.tg, null);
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
                // Production-density fill (`nsel = 512`): populates ALL 64 splits 0..63 plus tail in split 64!
                fillSortedBlocksDense(blocks.hostSlice(i32).?, 1, kb, kv_len / 4, @intCast(kv_len - 1), @as(u64, row.record_line) * 4099 + ns);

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
                const State = struct { v1: *const V1Compiled, ins: [5]qs.Tensor, outs1: [2]qs.Tensor, pa2: qs.Tensor, pm2: qs.Tensor, plan: qsa.decode.QsaDecodeSplitPlan, scale: f32, shape: table.RecordedShape, v2_id: []const u8 };
                const st: State = .{ .v1 = &v1, .ins = ins, .outs1 = outs1, .pa2 = pa2.view, .pm2 = pm2.view, .plan = plan, .scale = scale, .shape = shape, .v2_id = v2_id };
                const runner = struct {
                    fn run(c: *qs.Context, is_v2: bool, s: State) !f64 {
                        var cb = try c.beginCommandBuffer(true);
                        var enc = try cb.beginCompute();
                        if (is_v2) {
                            const res = try qsa.decode.encodeDecodeParts(c.dev, &c.pipelines, &enc, .{
                                .q = s.ins[0],
                                .k = s.ins[1],
                                .v = s.ins[2],
                                .blocks = s.ins[3],
                                .pacc = s.pa2,
                                .pml = s.pm2,
                                .plan = s.plan,
                                .scale = s.scale,
                            });
                            try assertServedDispatchMeta(res, s.v2_id, s.shape);
                        } else {
                            try qs.custom_kernel.dispatchPsoRw(c.dev, &c.pipelines, &enc, s.v1.pso, s.v1.gen.shape_infos, &s.ins, &s.outs1, s.shape.grid, s.shape.tg, null);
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
                const State = struct { v1: *const V1Compiled, ins: [2]qs.Tensor, o1: qs.Tensor, o2: qs.Tensor, plan: qsa.decode.QsaDecodeSplitPlan, shape: table.RecordedShape, v2_id: []const u8 };
                const st: State = .{ .v1 = &v1, .ins = ins, .o1 = o1.view, .o2 = o2.view, .plan = plan, .shape = shape, .v2_id = v2_id };
                const runner = struct {
                    fn run(c: *qs.Context, is_v2: bool, s: State) !f64 {
                        var cb = try c.beginCommandBuffer(true);
                        var enc = try cb.beginCompute();
                        if (is_v2) {
                            const res = try qsa.decode.encodeDecodeMerge(c.dev, &c.pipelines, &enc, .{
                                .pacc = s.ins[0],
                                .pml = s.ins[1],
                                .out = s.o2,
                                .plan = s.plan,
                            });
                            try assertServedDispatchMeta(res, s.v2_id, s.shape);
                        } else {
                            const o = [_]qs.Tensor{s.o1};
                            try qs.custom_kernel.dispatchPsoRw(c.dev, &c.pipelines, &enc, s.v1.pso, s.v1.gen.shape_infos, &s.ins, &o, s.shape.grid, s.shape.tg, null);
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
        const rratio = harness.computeSpeedRatio(rv1, rv2);
        const cls = harness.classifyRowSpeed(rv1, rv2, acc.weight_sum);
        acc.failed = (cls == .fail_row_loss_over_1ms or cls == .fail_invalid_timing);
        std.debug.print(
            "  [ROW-WEIGHTED] L{d} {s} ({s}) calls={d:.0} | v1={d:.2}us v2={d:.2}us ratio={d:.3}x | {s} (0-ULP)\n",
            .{ row.record_line, row.base_name, v2_id, acc.weight_sum, rv1, rv2, rratio, harness.speedClassTag(cls) },
        );
    }
    return acc;
}

/// Standalone 15-row QSA served-dispatch verification, f64/domain/mutant suite, and
/// shared-harness `SpeedGateTracker` summary (`gpu-qsa-parity:` / `gpu-qsa-abba:`).
pub fn runQsaPerRowVerification(comptime run_timing: bool) !void {
    const allocator = std.testing.allocator;
    var ctx = try qs.Context.init(allocator);
    defer ctx.deinit();
    if (ctx.dev.vt.kind != .metal) return error.UnsupportedDevice;
    var arena = try ctx.createArena(768 * 1024 * 1024);
    defer arena.deinit();

    const mode_label: []const u8 = if (run_timing) "0-ULP + Count-Weighted A/B/B/A" else "0-ULP Parity Only";
    std.debug.print(
        "\n=== TurboNAX QSA Served-Dispatch 15-Row Verification ({s}; qs.custom_kernel.generateSource over verbatim src/attention/qsa.metal) ===\n",
        .{mode_label},
    );

    var gate: harness.SpeedGateTracker = .{};
    var qsa_rows: usize = 0;
    for (table.ROWS) |row| {
        if (!isQsaFamily(row.family)) continue;
        const v2_id = row.v2_graph orelse return error.MissingQsaV2Graph;
        const qres = try runQsaRow(allocator, &ctx, &arena, row, v2_id, run_timing);
        qsa_rows += 1;
        if (run_timing) {
            const rv1 = if (qres.weight_sum > 0.0) qres.weighted_v1 / qres.weight_sum else std.math.nan(f64);
            const rv2 = if (qres.weight_sum > 0.0) qres.weighted_v2 / qres.weight_sum else std.math.nan(f64);
            _ = gate.recordRow(row.record_line, row.base_name, v2_id, rv1, rv2, qres.weight_sum);
        }
    }
    try std.testing.expectEqual(@as(usize, 15), qsa_rows);
    try runQsaSyntheticAndOracleTests(allocator, &ctx, &arena);
    if (run_timing) {
        try gate.finish(15, "QSA-15ROW");
    }
    std.debug.print("[QSA-SERVED-COMPLETE] qsa_rows_verified={d}/15 PASS\n", .{qsa_rows});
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

    // 2. Latent Guard #2 (`prefill_nax_i8_paired`: negative `blk_id < 0` strictly ascending below
    //    the tail block `c` must be safely masked out with zero OOB reads and match clean valid-only
    //    blocks bit-for-bit; caller precondition: strictly ascending block IDs `< tail_block`).
    {
        try arena.reset();
        const hkv: u32 = 2;
        const hq: u32 = 16;
        const q_len: u32 = 4;
        const kv_len: u32 = 16; // n_blk_k = 4; at offset=12, t0=0 -> p0=12, c0=3 (tail block 3)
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
            // Clean has valid blocks [0, 2]; OOB prepends negative (-5, -1) in strict ascending order
            // below the appended tail block c=3, so merged A/B lists remain strictly sorted with no
            // collision or unwritten uni slot.
            rc[0] = 0;
            rc[1] = 2;
            ro[0] = -5;
            ro[1] = -1;
            ro[2] = 0;
            ro[3] = 2;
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
        std.debug.print("[QSA-LATENT-GUARD-2] prefill_nax_i8_paired negative blk_id (<tail) masked cleanly (0-ULP == clean) PASS\n", .{});
    }

    // 3. #33 A2/A6 Independent f64 oracle for S=1 `decode_parts -> decode_merge` (both NS=64 and NS=65, RATIO=4)
    //    using production-density `nsel=512` blocks (all 64/65 splits populated) and guarded intermediates!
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
        fillSortedBlocksDense(blocks.hostSlice(i32).?, 1, kb, kv_len / 4, @intCast(kv_len - 1), 9500 + ns);

        const pacc = try allocGuarded(arena, &.{ hq, ns, 256 }, .float32, 2);
        const pml = try allocGuarded(arena, &.{ hq, ns, 2 }, .float32, 2);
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
            .pacc = pacc.view,
            .pml = pml.view,
            .plan = plan,
            .scale = scale,
        });
        enc.memoryBarrierBuffers();
        _ = try qsa.decode.encodeDecodeMerge(ctx.dev, &ctx.pipelines, &enc, .{
            .pacc = pacc.view,
            .pml = pml.view,
            .out = out_t.view,
            .plan = plan,
        });
        enc.end();
        _ = try cb.commitAndWait();
        try assertGuardUntouched(pacc.raw, @as(usize, hq) * ns * 256, 2);
        try assertGuardUntouched(pml.raw, @as(usize, hq) * ns * 2, 2);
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
                // Derived bound: bf16 rounding half-ulp (|want|/256) + f32 exp2/merge accumulation slack (2e-3).
                const bound = @max(@abs(want), 0.25) * (1.0 / 128.0) + 2e-3;
                try std.testing.expect(err <= bound);
            }
        }
        std.debug.print("[QSA-DECODE-F64-ORACLE] NS={d} kv_len={d} nsel=512 RATIO=4 max_abs_err={e:.3} PASS\n", .{ ns, kv_len, max_abs_err });
    }

    // 4. #33 A4/B1 Synthetic `select_packed` `vb <= K` fast-exit sentinel pad on valid v1 domain (`nb=64, K=64`).
    {
        try arena.reset();
        const seq_len: u32 = 3;
        const nb: u32 = 64;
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
            .q_offset = 19, // row 0..2 -> vb=5 < 64 => fast-exit sentinel padding!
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
        std.debug.print("[QSA-SELECT-SYNTH] vb<=K fast-exit sentinel padding (nb=64, K=64) + guard PASS\n", .{});
    }

    // 5. Synthetic odd `kv_len = 65` `kvstats_part -> kvstats_merge -> kvprep_256` (blk_kv=true padding to 68)
    //    verified against independent CPU f64/f32 oracle on ALL outputs (`k_mu`, exact `vm`, `kq`, `ks`, `vq`, pad zeros)!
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
        const part = try allocGuarded(arena, &.{ 2, hkv, n_splits, 256 }, .float32, 2);
        const k_mu = try allocGuarded(arena, &.{ 1, hkv, 256 }, .float32, 2);
        const vm = try allocGuarded(arena, &.{ 1, hkv, 256 }, .float32, 2);
        const kq = try allocGuarded(arena, &.{ 1, hkv, kv_pad, 256 }, .int8, 2);
        const ks = try allocGuarded(arena, &.{hkv * kv_pad}, .float32, 2);
        const vq = try allocGuarded(arena, &.{ 1, hkv, kv_pad, 256 }, .int8, 2);

        var cb = try ctx.beginCommandBuffer(false);
        var enc = try cb.beginCompute();
        _ = try qsa.prep.encodeKvStatsPart(ctx.dev, &ctx.pipelines, &enc, .{ .k = k_t, .v = v_t, .part = part.view });
        enc.memoryBarrierBuffers();
        _ = try qsa.prep.encodeKvStatsMerge(ctx.dev, &ctx.pipelines, &enc, .{ .part = part.view, .k_mu = k_mu.view, .vm = vm.view, .k_len = kv_len });
        enc.memoryBarrierBuffers();
        _ = try qsa.prep.encodeKvPrep256(ctx.dev, &ctx.pipelines, &enc, .{
            .k = k_t,
            .v = v_t,
            .k_mu = k_mu.view,
            .vm = vm.view,
            .kq = kq.view,
            .ks = ks.view,
            .vq = vq.view,
            .blk_kv = true,
        });
        enc.end();
        _ = try cb.commitAndWait();

        const k_s_in = k_t.hostSlice(u16).?;
        const v_s_in = v_t.hostSlice(u16).?;
        const km_s = k_mu.view.hostSlice(f32).?;
        const vm_s = vm.view.hostSlice(f32).?;
        const kq_s = kq.view.hostSlice(i8).?;
        const ks_s = ks.view.hostSlice(f32).?;
        const vq_s = vq.view.hostSlice(i8).?;
        const n_blk: usize = kv_pad / 4;
        for (0..hkv) |h| {
            for (0..256) |d| {
                var sum_k: f64 = 0.0;
                var max_v: f32 = 0.0;
                for (0..kv_len) |t| {
                    sum_k += @floatCast(bf16BitsToF32(k_s_in[(h * kv_len + t) * 256 + d]));
                    max_v = @max(max_v, @abs(bf16BitsToF32(v_s_in[(h * kv_len + t) * 256 + d])));
                }
                const want_mu = sum_k / @as(f64, @floatFromInt(kv_len));
                // Derived f32 sum bound: 65 * 2^-23 * max|k| (~1e-5); vm is exact max of bf16 magnitudes.
                try std.testing.expect(@abs(@as(f64, km_s[h * 256 + d]) - want_mu) <= 1e-5);
                try std.testing.expectEqual(max_v, vm_s[h * 256 + d]);
            }
            // Verify non-pad rows (kq, ks, vq) AND padded slots 65..67 (exact 0 in kq, ks, vq!).
            for (0..kv_pad) |t| {
                const blk = t >> 2;
                const pos_in_blk = t & 3;
                if (t >= kv_len) {
                    try std.testing.expectEqual(@as(f32, 0.0), ks_s[h * kv_pad + t]);
                    for (0..32) |lane| {
                        const off = (h * n_blk + blk) * 1024 + (lane / 4) * 128 + pos_in_blk * 32 + (lane & 3) * 8;
                        for (0..8) |j| {
                            try std.testing.expectEqual(@as(i8, 0), kq_s[off + j]);
                            try std.testing.expectEqual(@as(i8, 0), vq_s[off + j]);
                        }
                    }
                } else {
                    var amax: f32 = 0.0;
                    for (0..256) |d| {
                        amax = @max(amax, @abs(bf16BitsToF32(k_s_in[(h * kv_len + t) * 256 + d]) - km_s[h * 256 + d]));
                    }
                    const want_ksc = @max(amax, 1e-20) / 127.0;
                    try std.testing.expect(@abs(ks_s[h * kv_pad + t] - want_ksc) <= 1e-6);
                }
            }
        }
        try assertGuardUntouched(part.raw, @as(usize, 2) * hkv * n_splits * 256, 2);
        try assertGuardUntouched(k_mu.raw, @as(usize, hkv) * 256, 2);
        try assertGuardUntouched(vm.raw, @as(usize, hkv) * 256, 2);
        try assertGuardUntouched(kq.raw, @as(usize, hkv) * kv_pad * 256, 2);
        try assertGuardUntouched(ks.raw, @as(usize, hkv) * kv_pad, 2);
        try assertGuardUntouched(vq.raw, @as(usize, hkv) * kv_pad * 256, 2);
        std.debug.print("[QSA-KVPREP-F64-ORACLE] kv_len=65->pad=68 exact-vm+k_mu+ks+zero-pad(kq/vq) PASS\n", .{});
    }

    // 6. Full Class A / Item 3 / Item 7 domain-coverage 0-ULP compares vs verbatim v1 across all
    //    production-reachable & contract-accepted axes (strided/capacity views, kvprep pad rows,
    //    score rows < q_tot_rows, select streaming nb=9000, prefill odd q_len / k_len%4!=0 / padded l_pad,
    //    decode sparse nsel=19 / capacity-strided / tails 0..3).
    try runQsaDomainCoverageVsV1(allocator, ctx, arena);

    // 7. Real GPU KERNEL-MUTANT proof across ALL 9 QSA cores:
    //    Core-math needle per core + positive control + v1 0-ULP kill on sentinel-initialized guarded outputs.
    try runQsaKernelMutantTests(allocator, ctx, arena);
}

fn findRowByLine(record_line: u32) !table.DispatchRow {
    for (table.ROWS) |r| {
        if (r.record_line == record_line) return r;
    }
    return error.RowNotFound;
}

fn runQsaDomainCoverageVsV1(
    allocator: std.mem.Allocator,
    ctx: *qs.Context,
    arena: *qs.Arena,
) !void {
    // D1: prep_idx_q — strided row view (qk_s1=1024 > C=640, nonzero byte offset), offset=0 & theta=1e7.
    {
        try arena.reset();
        const row = try findRowByLine(234);
        const n_q: u32 = 5;
        const c_dim: u32 = 640;
        const stride_r: u32 = 1024;
        const qk_raw = try arena.allocTensor(&.{@intCast(@as(usize, n_q + 2) * stride_r)}, .bfloat16);
        fillBf16(qk_raw.hostSlice(u16).?, 20101);
        const qk = try makeStridedView(qk_raw, &.{ 1, n_q, c_dim }, &.{ @intCast(n_q * stride_r), stride_r, 1 }, 1280 * 2);
        const q_norm = try arena.allocTensor(&.{128}, .bfloat16);
        const pos = try arena.allocTensor(&.{1}, .int32);
        const params = try arena.allocTensor(&.{6}, .int32);
        fillBf16(q_norm.hostSlice(u16).?, 20102);
        pos.hostSlice(i32).?[0] = 0;
        const theta: f32 = 10_000_000.0;
        const eps: f32 = 1e-6;
        const ps = params.hostSlice(i32).?;
        ps[0] = @intCast(n_q);
        ps[1] = 64;
        ps[2] = @bitCast(theta);
        ps[3] = @bitCast(eps);
        ps[4] = 1;
        ps[5] = 0;
        const o1 = try allocGuarded(arena, &.{ 1, 4, n_q, 128 }, .bfloat16, 1);
        const o2 = try allocGuarded(arena, &.{ 1, 4, n_q, 128 }, .bfloat16, 2);
        const ins = [_]qs.Tensor{ qk, q_norm, pos, params };
        const outs1 = [_]qs.Tensor{o1.view};
        var v1 = try compileVerbatimV1Qsa(allocator, ctx, row, &.{ "QK", "QNORM", "POS", "PARAMS" }, &.{"OUT"}, &ins, &outs1, &.{.{ .name = "QNORM_T", .value = .{ .dtype = .bfloat16 } }}, false);
        defer v1.deinit(allocator);
        var cb = try ctx.beginCommandBuffer(false);
        var enc = try cb.beginCompute();
        try qs.custom_kernel.dispatchPsoRw(ctx.dev, &ctx.pipelines, &enc, v1.pso, v1.gen.shape_infos, &ins, &outs1, .{ n_q * 128, 1, 1 }, .{ 128, 1, 1 }, null);
        _ = try qsa.prep.encodePrepIdxQ(ctx.dev, &ctx.pipelines, &enc, .{ .qk = qk, .q_norm = q_norm, .pos = pos, .out = o2.view, .rope_theta = theta, .eps = eps, .offset = 0 });
        enc.end();
        _ = try cb.commitAndWait();
        try expectBytesEqual(o1.view, o2.view);
        try assertGuardUntouched(o1.raw, @as(usize, 4) * n_q * 128, 1);
        try assertGuardUntouched(o2.raw, @as(usize, 4) * n_q * 128, 2);
    }

    // D2: kvstats_part & kvstats_merge — mid n_splits=4 (k_len=1000) + capacity-strided KV cache slice with nonzero offset!
    {
        try arena.reset();
        const r_part = try findRowByLine(254);
        const r_mrg = try findRowByLine(253);
        const hkv: u32 = 2;
        const k_cap: u32 = 1280;
        const start_tok: u32 = 16;
        const k_len: u32 = 1000;
        const n_splits: u32 = try qsa.prep.planKvStatsSplits(k_len); // 4
        try std.testing.expectEqual(@as(u32, 4), n_splits);
        const k_raw = try arena.allocTensor(&.{ 1, @intCast(hkv), @intCast(k_cap), 256 }, .bfloat16);
        const v_raw = try arena.allocTensor(&.{ 1, @intCast(hkv), @intCast(k_cap), 256 }, .bfloat16);
        fillBf16(k_raw.hostSlice(u16).?, 20201);
        fillBf16(v_raw.hostSlice(u16).?, 20202);
        const off_b: usize = @as(usize, start_tok) * 256 * 2; // 16B aligned token slice
        const s1: i64 = @intCast(@as(usize, k_cap) * 256);
        const k_view = try makeStridedView(k_raw, &.{ 1, hkv, k_len, 256 }, &.{ s1 * hkv, s1, 256, 1 }, off_b);
        const v_view = try makeStridedView(v_raw, &.{ 1, hkv, k_len, 256 }, &.{ s1 * hkv, s1, 256, 1 }, off_b);
        const params = try arena.allocTensor(&.{8}, .int32);
        @memset(params.hostSlice(i32).?, 0);
        params.hostSlice(i32).?[0] = @intCast(k_len);
        params.hostSlice(i32).?[1] = @intCast(n_splits);
        const p1 = try allocGuarded(arena, &.{ 2, hkv, n_splits, 256 }, .float32, 1);
        const p2 = try allocGuarded(arena, &.{ 2, hkv, n_splits, 256 }, .float32, 2);
        const ins_p = [_]qs.Tensor{ k_view, v_view, params };
        const outs_p1 = [_]qs.Tensor{p1.view};
        var v1_p = try compileVerbatimV1Qsa(allocator, ctx, r_part, &.{ "k", "v", "params" }, &.{"part"}, &ins_p, &outs_p1, &.{.{ .name = "T", .value = .{ .dtype = .bfloat16 } }}, false);
        defer v1_p.deinit(allocator);
        var cb = try ctx.beginCommandBuffer(false);
        var enc = try cb.beginCompute();
        try qs.custom_kernel.dispatchPsoRw(ctx.dev, &ctx.pipelines, &enc, v1_p.pso, v1_p.gen.shape_infos, &ins_p, &outs_p1, .{ n_splits * 32, 2 * hkv * 8, 1 }, .{ 32, 8, 1 }, null);
        _ = try qsa.prep.encodeKvStatsPart(ctx.dev, &ctx.pipelines, &enc, .{ .k = k_view, .v = v_view, .part = p2.view });
        enc.end();
        _ = try cb.commitAndWait();
        try expectBytesEqual(p1.view, p2.view);
        try assertGuardUntouched(p1.raw, @as(usize, 2) * hkv * n_splits * 256, 1);
        try assertGuardUntouched(p2.raw, @as(usize, 2) * hkv * n_splits * 256, 2);

        const km1 = try allocGuarded(arena, &.{ 1, hkv, 256 }, .float32, 1);
        const vm1 = try allocGuarded(arena, &.{ 1, hkv, 256 }, .float32, 1);
        const km2 = try allocGuarded(arena, &.{ 1, hkv, 256 }, .float32, 2);
        const vm2 = try allocGuarded(arena, &.{ 1, hkv, 256 }, .float32, 2);
        const ins_m = [_]qs.Tensor{ p1.view, params };
        const outs_m1 = [_]qs.Tensor{ km1.view, vm1.view };
        var v1_m = try compileVerbatimV1Qsa(allocator, ctx, r_mrg, &.{ "part", "params" }, &.{ "k_mu", "vm" }, &ins_m, &outs_m1, &.{}, false);
        defer v1_m.deinit(allocator);
        var cb2 = try ctx.beginCommandBuffer(false);
        var enc2 = try cb2.beginCompute();
        try qs.custom_kernel.dispatchPsoRw(ctx.dev, &ctx.pipelines, &enc2, v1_m.pso, v1_m.gen.shape_infos, &ins_m, &outs_m1, .{ 256, hkv, 1 }, .{ 256, 1, 1 }, null);
        _ = try qsa.prep.encodeKvStatsMerge(ctx.dev, &ctx.pipelines, &enc2, .{ .part = p2.view, .k_mu = km2.view, .vm = vm2.view, .k_len = k_len });
        enc2.end();
        _ = try cb2.commitAndWait();
        try expectBytesEqual(km1.view, km2.view);
        try expectBytesEqual(vm1.view, vm2.view);
    }

    // D3: kvprep_256 — BLK_KV=1 pad path (`kv_len % 4 in {1, 2, 3}`: 65, 66, 67) AND capacity-strided views (blk & flat) vs v1!
    for ([_]struct { kv_len: u32, blk_kv: bool, line: u32 }{
        .{ .kv_len = 65, .blk_kv = true, .line = 257 },
        .{ .kv_len = 66, .blk_kv = true, .line = 257 },
        .{ .kv_len = 67, .blk_kv = true, .line = 257 },
        .{ .kv_len = 64, .blk_kv = false, .line = 761 },
    }) |tc| {
        try arena.reset();
        const row = try findRowByLine(tc.line);
        const hkv: u32 = 2;
        const k_cap: u32 = 128;
        const start_tok: u32 = 8;
        const kv_pad: u32 = if (tc.blk_kv) ((tc.kv_len + 3) / 4) * 4 else tc.kv_len;
        const k_raw = try arena.allocTensor(&.{ 1, @intCast(hkv), @intCast(k_cap), 256 }, .bfloat16);
        const v_raw = try arena.allocTensor(&.{ 1, @intCast(hkv), @intCast(k_cap), 256 }, .bfloat16);
        const k_mu = try arena.allocTensor(&.{ 1, @intCast(hkv), 256 }, .float32);
        const vm = try arena.allocTensor(&.{ 1, @intCast(hkv), 256 }, .float32);
        fillBf16(k_raw.hostSlice(u16).?, 20300 + tc.kv_len);
        fillBf16(v_raw.hostSlice(u16).?, 20400 + tc.kv_len);
        fillF32(k_mu.hostSlice(f32).?, 20500 + tc.kv_len, 0.25, 0.0);
        fillPosScales(vm.hostSlice(f32).?, 20600 + tc.kv_len);
        const s1: i64 = @intCast(@as(usize, k_cap) * 256);
        const off_b: usize = @as(usize, start_tok) * 256 * 2;
        const k_view = try makeStridedView(k_raw, &.{ 1, hkv, tc.kv_len, 256 }, &.{ s1 * hkv, s1, 256, 1 }, off_b);
        const v_view = try makeStridedView(v_raw, &.{ 1, hkv, tc.kv_len, 256 }, &.{ s1 * hkv, s1, 256, 1 }, off_b);
        const kq1 = try allocGuarded(arena, &.{ 1, hkv, kv_pad, 256 }, .int8, 1);
        const ks1 = try allocGuarded(arena, &.{hkv * kv_pad}, .float32, 1);
        const vq1 = try allocGuarded(arena, &.{ 1, hkv, kv_pad, 256 }, .int8, 1);
        const kq2 = try allocGuarded(arena, &.{ 1, hkv, kv_pad, 256 }, .int8, 2);
        const ks2 = try allocGuarded(arena, &.{hkv * kv_pad}, .float32, 2);
        const vq2 = try allocGuarded(arena, &.{ 1, hkv, kv_pad, 256 }, .int8, 2);
        const ins = [_]qs.Tensor{ k_view, v_view, k_mu, vm };
        const outs1 = [_]qs.Tensor{ kq1.view, ks1.view, vq1.view };
        const targs = [_]qs.custom_kernel.TemplateBinding{
            .{ .name = "T", .value = .{ .dtype = .bfloat16 } },
            .{ .name = "BLK_KV", .value = .{ .int = @intFromBool(tc.blk_kv) } },
            .{ .name = "BLK_KV_VEC", .value = .{ .int = 0 } },
        };
        var v1 = try compileVerbatimV1Qsa(allocator, ctx, row, &.{ "k", "v", "k_mu", "vm" }, &.{ "kq", "ks", "vq" }, &ins, &outs1, &targs, false);
        defer v1.deinit(allocator);
        const gx: u32 = ((hkv * kv_pad + 7) / 8) * 256;
        var cb = try ctx.beginCommandBuffer(false);
        var enc = try cb.beginCompute();
        try qs.custom_kernel.dispatchPsoRw(ctx.dev, &ctx.pipelines, &enc, v1.pso, v1.gen.shape_infos, &ins, &outs1, .{ gx, 1, 1 }, .{ 256, 1, 1 }, null);
        _ = try qsa.prep.encodeKvPrep256(ctx.dev, &ctx.pipelines, &enc, .{ .k = k_view, .v = v_view, .k_mu = k_mu, .vm = vm, .kq = kq2.view, .ks = ks2.view, .vq = vq2.view, .blk_kv = tc.blk_kv });
        enc.end();
        _ = try cb.commitAndWait();
        try expectBytesEqual(kq1.view, kq2.view);
        try expectBytesEqual(ks1.view, ks2.view);
        try expectBytesEqual(vq1.view, vq2.view);
        try assertGuardUntouched(kq1.raw, @as(usize, hkv) * kv_pad * 256, 1);
        try assertGuardUntouched(ks1.raw, @as(usize, hkv) * kv_pad, 1);
        try assertGuardUntouched(vq1.raw, @as(usize, hkv) * kv_pad * 256, 1);
        try assertGuardUntouched(kq2.raw, @as(usize, hkv) * kv_pad * 256, 2);
        try assertGuardUntouched(ks2.raw, @as(usize, hkv) * kv_pad, 2);
        try assertGuardUntouched(vq2.raw, @as(usize, hkv) * kv_pad * 256, 2);
    }

    // D4: score_i8 — `rows < q_tot_rows` (q_tot_rows=256, rows=128, nb=256, causal_off=512) vs v1!
    {
        try arena.reset();
        const row = try findRowByLine(263);
        const q_tot_rows: u32 = 256;
        const rows_q: u32 = 128;
        const nb: u32 = 256;
        const causal_off: i32 = 512;
        const q_q = try arena.allocTensor(&.{ 1, 4, @intCast(q_tot_rows), 128 }, .int8);
        const q_s = try arena.allocTensor(&.{@intCast(4 * q_tot_rows)}, .float32);
        const pool_q = try arena.allocTensor(&.{ 1, @intCast(nb), 128 }, .int8);
        const pool_s = try arena.allocTensor(&.{@intCast(nb)}, .float32);
        const params = try arena.allocTensor(&.{8}, .int32);
        fillI8(q_q.hostSlice(i8).?, 20701);
        fillPosScales(q_s.hostSlice(f32).?, 20702);
        fillI8(pool_q.hostSlice(i8).?, 20703);
        fillPosScales(pool_s.hostSlice(f32).?, 20704);
        const ps = params.hostSlice(i32).?;
        @memset(ps, 0);
        ps[0] = causal_off;
        ps[1] = 4;
        ps[2] = 0;
        ps[3] = @intCast(nb);
        ps[4] = @intCast(rows_q);
        const o1 = try allocGuarded(arena, &.{ 1, rows_q, nb }, .float16, 1);
        const o2 = try allocGuarded(arena, &.{ 1, rows_q, nb }, .float16, 2);
        const ins = [_]qs.Tensor{ q_q, q_s, pool_q, pool_s, params };
        const outs1 = [_]qs.Tensor{o1.view};
        const targs = [_]qs.custom_kernel.TemplateBinding{
            .{ .name = "NSGVAL", .value = .{ .int = 4 } },
            .{ .name = "K12_MODE", .value = .{ .int = 3 } },
            .{ .name = "OUT_T", .value = .{ .dtype = .float16 } },
        };
        var v1 = try compileVerbatimV1Qsa(allocator, ctx, row, &.{ "Q_Q", "Q_S", "POOL_Q", "POOL_S", "PARAMS" }, &.{"OUT"}, &ins, &outs1, &targs, false);
        defer v1.deinit(allocator);
        const nsh = qsa.score_select.computeScoreI8Nsh(rows_q, nb);
        var cb = try ctx.beginCommandBuffer(false);
        var enc = try cb.beginCompute();
        try qs.custom_kernel.dispatchPsoRw(ctx.dev, &ctx.pipelines, &enc, v1.pso, v1.gen.shape_infos, &ins, &outs1, .{ nsh * 128, (rows_q + 63) / 64, 1 }, .{ 128, 1, 1 }, null);
        _ = try qsa.score_select.encodeScoreI8(ctx.dev, &ctx.pipelines, &enc, .{ .q_q = q_q, .q_s = q_s, .pool_q = pool_q, .pool_s = pool_s, .out = o2.view, .causal_off = causal_off, .causal_ratio = 4 });
        enc.end();
        _ = try cb.commitAndWait();
        const s1 = o1.view.hostSlice(u16).?;
        const s2 = o2.view.hostSlice(u16).?;
        for (0..rows_q) |r| {
            const sg_lim: i64 = @as(i64, causal_off) + @as(i64, @intCast((r / 16) * 16 + 16));
            const written_blk: usize = @min(@as(usize, nb), @as(usize, @intCast((((@as(u64, @intCast(sg_lim)) - 1) / 4) / 32 + 1) * 32)));
            for (0..written_blk) |b| try std.testing.expectEqual(s1[r * nb + b], s2[r * nb + b]);
            for (written_blk..nb) |b| {
                try std.testing.expectEqual(harness.SENTINEL_BF16_V1, s1[r * nb + b]);
                try std.testing.expectEqual(harness.SENTINEL_BF16_V2, s2[r * nb + b]);
            }
        }
        try assertGuardUntouched(o1.raw, @as(usize, rows_q) * nb, 1);
        try assertGuardUntouched(o2.raw, @as(usize, rows_q) * nb, 2);
    }

    // D5: select_packed — streaming fallback (`nb = 9000 > TGS*ITEMS_THR = 8192`) on BOTH d11 policies
    //     plus `q_off = 0` fast-exit + SENTINEL on `t128_k512_d8` AND both K=512 d11 policies vs v1!
    for ([_]struct { line: u32, policy: qsa.score_select.SelectPackedPolicy, dt: qs.DType, seq: u32, nb: u32, q_off: i32 }{
        .{ .line = 51, .policy = .f32_t512_k512_d11, .dt = .float32, .seq = 8, .nb = 9000, .q_off = 36000 },
        .{ .line = 350, .policy = .f16_t512_k512_d11, .dt = .float16, .seq = 8, .nb = 9000, .q_off = 35990 },
        .{ .line = 51, .policy = .f32_t512_k512_d11, .dt = .float32, .seq = 16, .nb = 1024, .q_off = 0 },
        .{ .line = 350, .policy = .f16_t512_k512_d11, .dt = .float16, .seq = 16, .nb = 1024, .q_off = 0 },
        .{ .line = 308, .policy = .f16_t128_k512_d8, .dt = .float16, .seq = 16, .nb = 1024, .q_off = 0 },
    }) |tc| {
        try arena.reset();
        const row = try findRowByLine(tc.line);
        const q_s = row.qsa.?;
        const scores = try arena.allocTensor(&.{ 1, @intCast(tc.seq), @intCast(tc.nb) }, tc.dt);
        const params = try arena.allocTensor(&.{8}, .int32);
        if (tc.dt == .float16) {
            fillF16(scores.hostSlice(u16).?, 20800 + tc.line + tc.nb);
        } else {
            fillF32(scores.hostSlice(f32).?, 20800 + tc.line + tc.nb, 12.0, 0.0);
        }
        const ps = params.hostSlice(i32).?;
        @memset(ps, 0);
        ps[0] = tc.q_off;
        ps[1] = 4;
        ps[2] = @intCast(tc.nb);
        ps[3] = 512;
        const o1 = try allocGuarded(arena, &.{ 1, tc.seq, 512 }, .int32, 1);
        const o2 = try allocGuarded(arena, &.{ 1, tc.seq, 512 }, .int32, 2);
        const ins = [_]qs.Tensor{ scores, params };
        const outs1 = [_]qs.Tensor{o1.view};
        const targs = [_]qs.custom_kernel.TemplateBinding{
            .{ .name = "T", .value = .{ .dtype = tc.dt } },
            .{ .name = "TGS", .value = .{ .int = @intCast(q_s.tgs) } },
            .{ .name = "K", .value = .{ .int = 512 } },
            .{ .name = "DIGITS", .value = .{ .int = @intCast(q_s.digits) } },
            .{ .name = "K2_FAST", .value = .{ .int = @intCast(q_s.k_mode) } },
            .{ .name = "ITEMS_THR", .value = .{ .int = @intCast(q_s.items_thr) } },
        };
        var v1 = try compileVerbatimV1Qsa(allocator, ctx, row, &.{ "scores", "params" }, &.{"ids"}, &ins, &outs1, &targs, false);
        defer v1.deinit(allocator);
        var cb = try ctx.beginCommandBuffer(false);
        var enc = try cb.beginCompute();
        try qs.custom_kernel.dispatchPsoRw(ctx.dev, &ctx.pipelines, &enc, v1.pso, v1.gen.shape_infos, &ins, &outs1, .{ q_s.tgs, tc.seq, 1 }, .{ q_s.tgs, 1, 1 }, null);
        _ = try qsa.score_select.encodeSelectPacked(ctx.dev, &ctx.pipelines, &enc, .{ .scores = scores, .ids = o2.view, .policy = tc.policy, .q_offset = tc.q_off, .ratio = 4 });
        enc.end();
        _ = try cb.commitAndWait();
        try expectBytesEqual(o1.view, o2.view);
        try assertGuardUntouched(o1.raw, @as(usize, tc.seq) * 512, 1);
        try assertGuardUntouched(o2.raw, @as(usize, tc.seq) * 512, 2);
    }

    // D6: prefill_nax_i8_paired — odd q_len=65 (has1=false), k_len%4!=0 (259) with h_blk_stride=0,
    //     padded l_pad=256 > ceil(250/4)*4 with explicit h_blk_stride=64, offset=0 < k_len-q_len,
    //     negative offset=-10 (guard #1 vs v1), sparse blocks, and non-default scale!
    for ([_]struct { q_len: u32, k_len: u32, l_pad: u32, h_blk_stride: u32, offset: i32, scale: f32, sparse: bool }{
        .{ .q_len = 65, .k_len = 259, .l_pad = 260, .h_blk_stride = 0, .offset = 194, .scale = 1.0 / 16.0, .sparse = false },
        .{ .q_len = 64, .k_len = 250, .l_pad = 256, .h_blk_stride = 64, .offset = 0, .scale = 0.08838835, .sparse = true },
        .{ .q_len = 4, .k_len = 8, .l_pad = 8, .h_blk_stride = 2, .offset = -10, .scale = 1.0 / 16.0, .sparse = true },
    }) |tc| {
        try arena.reset();
        const row = try findRowByLine(258);
        const hkv: u32 = 2;
        const hq: u32 = 16;
        const kb: u32 = 512;
        const n_blk: u32 = (tc.k_len + 3) / 4;
        const q_q = try arena.allocTensor(&.{ 1, @intCast(hq), @intCast(tc.q_len), 256 }, .int8);
        const q_s = try arena.allocTensor(&.{@intCast(hq * tc.q_len)}, .float32);
        const k_q = try arena.allocTensor(&.{ 1, @intCast(hkv), @intCast(tc.l_pad), 256 }, .int8);
        const k_s = try arena.allocTensor(&.{@intCast(hkv * tc.l_pad)}, .float32);
        const v_q = try arena.allocTensor(&.{ 1, @intCast(hkv), @intCast(tc.l_pad), 256 }, .int8);
        const vm = try arena.allocTensor(&.{ 1, @intCast(hkv), 256 }, .float32);
        const blocks = try arena.allocTensor(&.{ 1, @intCast(tc.q_len), @intCast(kb) }, .int32);
        const params = try arena.allocTensor(&.{8}, .int32);
        fillI8(q_q.hostSlice(i8).?, 20901 + tc.q_len);
        fillPosScales(q_s.hostSlice(f32).?, 20902 + tc.q_len);
        fillI8(k_q.hostSlice(i8).?, 20903 + tc.k_len);
        fillPosScales(k_s.hostSlice(f32).?, 20904 + tc.k_len);
        fillI8(v_q.hostSlice(i8).?, 20905 + tc.k_len);
        fillPosScales(vm.hostSlice(f32).?, 20906 + tc.k_len);
        if (tc.sparse) {
            fillSortedBlocksCausal(blocks.hostSlice(i32).?, tc.q_len, kb, n_blk, tc.offset, 20907 + tc.k_len);
        } else {
            fillSortedBlocksDense(blocks.hostSlice(i32).?, tc.q_len, kb, n_blk, tc.offset, 20907 + tc.k_len);
        }
        const ps = params.hostSlice(i32).?;
        ps[0] = tc.offset;
        ps[1] = 4;
        ps[2] = @intCast(tc.k_len);
        ps[3] = @intCast(kb);
        ps[4] = @bitCast(tc.scale);
        ps[5] = 0;
        ps[6] = @intCast(tc.h_blk_stride);
        ps[7] = 0;
        const o1 = try allocGuarded(arena, &.{ 1, hq, tc.q_len, 256 }, .bfloat16, 1);
        const o2 = try allocGuarded(arena, &.{ 1, hq, tc.q_len, 256 }, .bfloat16, 2);
        const ins = [_]qs.Tensor{ q_q, q_s, k_q, k_s, v_q, vm, blocks, params };
        const outs1 = [_]qs.Tensor{o1.view};
        const targs = [_]qs.custom_kernel.TemplateBinding{
            .{ .name = "T", .value = .{ .dtype = .bfloat16 } },
            .{ .name = "GQA", .value = .{ .int = 8 } },
            .{ .name = "TOPK_CAP", .value = .{ .int = 512 } },
            .{ .name = "K21_MODE", .value = .{ .int = 11 } },
            .{ .name = "ADAPTIVE_PAIR", .value = .{ .int = 0 } },
            .{ .name = "PAIR_THRESH", .value = .{ .int = 5 } },
            .{ .name = "BLK_KV_VEC", .value = .{ .int = 0 } },
            .{ .name = "K21_MIRROR", .value = .{ .int = 0 } },
            .{ .name = "XCHG_I16", .value = .{ .int = 0 } },
        };
        var v1 = try compileVerbatimV1Qsa(allocator, ctx, row, &.{ "q_q", "q_s", "k_q", "k_s", "v_q", "vm", "blocks", "params" }, &.{"out"}, &ins, &outs1, &targs, false);
        defer v1.deinit(allocator);
        var cb = try ctx.beginCommandBuffer(false);
        var enc = try cb.beginCompute();
        try qs.custom_kernel.dispatchPsoRw(ctx.dev, &ctx.pipelines, &enc, v1.pso, v1.gen.shape_infos, &ins, &outs1, .{ ((tc.q_len + 1) / 2) * 128, hkv, 1 }, .{ 128, 1, 1 }, null);
        _ = try qsa.prefill.encodePrefillNaxI8Paired(ctx.dev, &ctx.pipelines, &enc, .{
            .q_q = q_q,
            .q_s = q_s,
            .k_q = k_q,
            .k_s = k_s,
            .v_q = v_q,
            .blocks = blocks,
            .vm = vm,
            .out = o2.view,
            .offset = tc.offset,
            .k_len = tc.k_len,
            .scale = tc.scale,
            .h_blk_stride = tc.h_blk_stride,
        });
        enc.end();
        _ = try cb.commitAndWait();
        try expectBytesEqual(o1.view, o2.view);
        try assertGuardUntouched(o1.raw, @as(usize, hq) * tc.q_len * 256, 1);
        try assertGuardUntouched(o2.raw, @as(usize, hq) * tc.q_len * 256, 2);
    }

    // D7: decode_parts — capacity-strided KV cache (k_cap=3500 > kv_len, nonzero token offset),
    //     ALL 4 tails `kv_len % 4 in {0, 1, 2, 3}` (`3072, 3073, 3074, 3075`), sparse non-mult-of-8 `nsel=19`,
    //     AND a full-512 non-identity strided block list (`b[i] = i + i/2` in `[0, 766]`) so slot != block id!
    for ([_]struct { kv_len: u32, mode: enum { partial19, non_identity_512, dense } }{
        .{ .kv_len = 3072, .mode = .partial19 },
        .{ .kv_len = 3072, .mode = .non_identity_512 },
        .{ .kv_len = 3073, .mode = .dense },
        .{ .kv_len = 3074, .mode = .dense },
        .{ .kv_len = 3075, .mode = .dense },
    }) |tc| {
        try arena.reset();
        const row = try findRowByLine(262);
        const hkv: u32 = 2;
        const hq: u32 = 16;
        const kb: u32 = 512;
        const k_cap: u32 = 3500;
        const start_tok: u32 = 16;
        const plan = try qsa.decode.QsaDecodeSplitPlan.init(tc.kv_len, kb, 4);
        const q_t = try arena.allocTensor(&.{ 1, @intCast(hq), 1, 256 }, .bfloat16);
        const k_raw = try arena.allocTensor(&.{ 1, @intCast(hkv), @intCast(k_cap + start_tok), 256 }, .bfloat16);
        const v_raw = try arena.allocTensor(&.{ 1, @intCast(hkv), @intCast(k_cap + start_tok), 256 }, .bfloat16);
        const blocks = try arena.allocTensor(&.{ 1, 1, @intCast(kb) }, .int32);
        const params = try arena.allocTensor(&.{8}, .int32);
        fillBf16(q_t.hostSlice(u16).?, 21000 + tc.kv_len);
        fillBf16(k_raw.hostSlice(u16).?, 21100 + tc.kv_len);
        fillBf16(v_raw.hostSlice(u16).?, 21200 + tc.kv_len);
        switch (tc.mode) {
            .partial19 => {
                const b_s = blocks.hostSlice(i32).?;
                @memset(b_s, QSA_SENTINEL);
                for (0..19) |i| b_s[i] = @intCast(i * 3 + 1);
            },
            .non_identity_512 => {
                const b_s = blocks.hostSlice(i32).?;
                for (0..kb) |i| b_s[i] = @intCast(i + (i / 2));
            },
            .dense => {
                fillSortedBlocksDense(blocks.hostSlice(i32).?, 1, kb, tc.kv_len / 4, @intCast(tc.kv_len - 1), 21300 + tc.kv_len);
            },
        }
        const s1: i64 = @intCast(@as(usize, k_cap + start_tok) * 256);
        const off_b: usize = @as(usize, start_tok) * 256 * 2;
        const k_view = try makeStridedView(k_raw, &.{ 1, hkv, k_cap, 256 }, &.{ s1 * hkv, s1, 256, 1 }, off_b);
        const v_view = try makeStridedView(v_raw, &.{ 1, hkv, k_cap, 256 }, &.{ s1 * hkv, s1, 256, 1 }, off_b);
        const scale: f32 = 1.0 / 16.0;
        const ps = params.hostSlice(i32).?;
        @memset(ps, 0);
        ps[0] = @intCast(tc.kv_len - 1);
        ps[1] = 4;
        ps[2] = @intCast(tc.kv_len);
        ps[3] = @intCast(kb);
        ps[4] = @bitCast(scale);
        ps[5] = @intCast(plan.n_splits);
        const pa1 = try allocGuarded(arena, &.{ hq, plan.n_splits, 256 }, .float32, 1);
        const pm1 = try allocGuarded(arena, &.{ hq, plan.n_splits, 2 }, .float32, 1);
        const pa2 = try allocGuarded(arena, &.{ hq, plan.n_splits, 256 }, .float32, 2);
        const pm2 = try allocGuarded(arena, &.{ hq, plan.n_splits, 2 }, .float32, 2);
        const ins = [_]qs.Tensor{ q_t, k_view, v_view, blocks, params };
        const outs1 = [_]qs.Tensor{ pa1.view, pm1.view };
        const targs = [_]qs.custom_kernel.TemplateBinding{
            .{ .name = "T", .value = .{ .dtype = .bfloat16 } },
            .{ .name = "GQA", .value = .{ .int = 8 } },
            .{ .name = "CH", .value = .{ .int = 32 } },
            .{ .name = "RATIO_DIV_CH", .value = .{ .int = 1 } },
        };
        var v1 = try compileVerbatimV1Qsa(allocator, ctx, row, &.{ "q", "k", "v", "blocks", "params" }, &.{ "pacc", "pml" }, &ins, &outs1, &targs, false);
        defer v1.deinit(allocator);
        var cb = try ctx.beginCommandBuffer(false);
        var enc = try cb.beginCompute();
        try qs.custom_kernel.dispatchPsoRw(ctx.dev, &ctx.pipelines, &enc, v1.pso, v1.gen.shape_infos, &ins, &outs1, .{ plan.n_splits * 256, hkv, 1 }, .{ 256, 1, 1 }, null);
        _ = try qsa.decode.encodeDecodeParts(ctx.dev, &ctx.pipelines, &enc, .{ .q = q_t, .k = k_view, .v = v_view, .blocks = blocks, .pacc = pa2.view, .pml = pm2.view, .plan = plan, .scale = scale });
        enc.end();
        _ = try cb.commitAndWait();
        try expectBytesEqual(pa1.view, pa2.view);
        try expectBytesEqual(pm1.view, pm2.view);
        try assertGuardUntouched(pa1.raw, @as(usize, hq) * plan.n_splits * 256, 1);
        try assertGuardUntouched(pm1.raw, @as(usize, hq) * plan.n_splits * 2, 1);
        try assertGuardUntouched(pa2.raw, @as(usize, hq) * plan.n_splits * 256, 2);
        try assertGuardUntouched(pm2.raw, @as(usize, hq) * plan.n_splits * 2, 2);
    }

    std.debug.print("[QSA-DOMAIN-COVERAGE-VS-V1] strided/capacity views, kvprep pad 65..67, score R<Q, select stream nb=9000, prefill odd/padded, decode tails 0..3+sparse 0-ULP PASS\n", .{});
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

fn runQsaHarnessMutant(
    comptime ParamsT: type,
    allocator: std.mem.Allocator,
    ctx: *qs.Context,
    label: []const u8,
    bundle: qs.KernelBundle,
    patch: harness.MutantPatch,
    outputs: []const harness.OutputPair,
    killed_outputs: []const harness.OutputKillReq,
    ro_bufs: []const qs.Tensor,
    rw_bufs: []const qs.Tensor,
    params: ParamsT,
    grid: [3]u32,
    tg: [3]u32,
) !void {
    const RawMutCtx = struct {
        ro: []const qs.Tensor,
        rw: []const qs.Tensor,
        p: ParamsT,
        g: [3]u32,
        t: [3]u32,
    };
    const msl_src = bundle.msl_source orelse return error.MissingMslSource;
    try harness.runGpuMutantSuite(
        RawMutCtx,
        allocator,
        ctx,
        label,
        bundle.fn_name_z,
        msl_src,
        bundle.math_mode,
        outputs,
        &.{.{
            .patch = patch,
            .killed_outputs = killed_outputs,
        }},
        .{ .ro = ro_bufs, .rw = rw_bufs, .p = params, .g = grid, .t = tg },
        struct {
            fn run(c: *qs.Context, pso: qs.Pipeline, u: RawMutCtx) !void {
                var cb = try c.beginCommandBuffer(false);
                var enc = try cb.beginCompute();
                try dispatchRawPso(&enc, pso, u.ro, u.rw, ParamsT, &u.p, u.g, u.t);
                enc.end();
                _ = try cb.commitAndWait();
            }
        }.run,
    );
}

fn runQsaKernelMutantTests(
    allocator: std.mem.Allocator,
    ctx: *qs.Context,
    arena: *qs.Arena,
) !void {
    var killed: usize = 0;

    // M1: QsaPrepIdxQCore (`qsa_prep_idx_q_bf16`) — core-math RMS rsqrt divisor mutation via shared harness.
    {
        try arena.reset();
        const row = try findRowByLine(234);
        const n_q: u32 = 4;
        const qk = try arena.allocTensor(&.{ 1, @intCast(n_q), 640 }, .bfloat16);
        const q_norm = try arena.allocTensor(&.{128}, .bfloat16);
        const pos = try arena.allocTensor(&.{1}, .int32);
        const v1_params = try arena.allocTensor(&.{6}, .int32);
        fillBf16(qk.hostSlice(u16).?, 10101);
        fillBf16(q_norm.hostSlice(u16).?, 10102);
        pos.hostSlice(i32).?[0] = 0;
        const theta: f32 = 10_000_000.0;
        const eps: f32 = 1e-6;
        const ps = v1_params.hostSlice(i32).?;
        ps[0] = @intCast(n_q);
        ps[1] = 64;
        ps[2] = @bitCast(theta);
        ps[3] = @bitCast(eps);
        ps[4] = 1;
        ps[5] = 0;
        const out_v1 = try allocGuarded(arena, &.{ 1, 4, n_q, 128 }, .bfloat16, 1);
        const out_v2 = try allocGuarded(arena, &.{ 1, 4, n_q, 128 }, .bfloat16, 2);
        const ins_v1 = [_]qs.Tensor{ qk, q_norm, pos, v1_params };
        const outs_v1 = [_]qs.Tensor{out_v1.view};
        var v1 = try compileVerbatimV1Qsa(allocator, ctx, row, &.{ "QK", "QNORM", "POS", "PARAMS" }, &.{"OUT"}, &ins_v1, &outs_v1, &.{.{ .name = "QNORM_T", .value = .{ .dtype = .bfloat16 } }}, false);
        defer v1.deinit(allocator);
        {
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            try qs.custom_kernel.dispatchPsoRw(ctx.dev, &ctx.pipelines, &enc, v1.pso, v1.gen.shape_infos, &ins_v1, &outs_v1, .{ n_q * 128, 1, 1 }, .{ 128, 1, 1 }, null);
            enc.end();
            _ = try cb.commitAndWait();
        }
        try runQsaHarnessMutant(
            qsa.graphs.PrepIdxQParams,
            allocator,
            ctx,
            "qsa_prep_idx_q",
            qsa.prep.PREP_IDX_Q_BUNDLE,
            .{
                .name = "prep_idx_q_rms_div",
                .site_class = .sign_or_scale,
                .needle = "const float inv_rms = metal::precise::rsqrt(ss * (1.0f / 128.0f) + eps);",
                .replacement = "const float inv_rms = metal::precise::rsqrt(ss * (1.0f / 64.0f) + eps);",
            },
            &.{.{ .name = "out", .v1 = out_v1, .v2 = out_v2 }},
            &.{.{ .output_idx = 0, .min_kills = 1 }},
            &.{ qk, q_norm, pos },
            &.{out_v2.view},
            .{ .n_q = n_q, .rope_dims = 64, .rope_theta = theta, .eps = eps, .use_offset = 1, .offset = 0, .qk_s1 = 640, .qk_s2 = 1, .pos_s0 = 1 },
            .{ n_q, 1, 1 },
            .{ 128, 1, 1 },
        );
        killed += 1;
    }

    // M2: QsaKvStatsPartCore (`qsa_kvstats_part_bf16`) — core-math warp-row reduction truncation via shared harness.
    {
        try arena.reset();
        const row = try findRowByLine(254);
        const k_t = try arena.allocTensor(&.{ 1, 2, 64, 256 }, .bfloat16);
        const v_t = try arena.allocTensor(&.{ 1, 2, 64, 256 }, .bfloat16);
        const v1_params = try arena.allocTensor(&.{8}, .int32);
        fillBf16(k_t.hostSlice(u16).?, 10201);
        fillBf16(v_t.hostSlice(u16).?, 10202);
        @memset(v1_params.hostSlice(i32).?, 0);
        v1_params.hostSlice(i32).?[0] = 64;
        v1_params.hostSlice(i32).?[1] = 1;
        const part_v1 = try allocGuarded(arena, &.{ 2, 2, 1, 256 }, .float32, 1);
        const part_v2 = try allocGuarded(arena, &.{ 2, 2, 1, 256 }, .float32, 2);
        const ins_v1 = [_]qs.Tensor{ k_t, v_t, v1_params };
        const outs_v1 = [_]qs.Tensor{part_v1.view};
        var v1 = try compileVerbatimV1Qsa(allocator, ctx, row, &.{ "k", "v", "params" }, &.{"part"}, &ins_v1, &outs_v1, &.{.{ .name = "T", .value = .{ .dtype = .bfloat16 } }}, false);
        defer v1.deinit(allocator);
        {
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            try qs.custom_kernel.dispatchPsoRw(ctx.dev, &ctx.pipelines, &enc, v1.pso, v1.gen.shape_infos, &ins_v1, &outs_v1, .{ 32, 32, 1 }, .{ 32, 8, 1 }, null);
            enc.end();
            _ = try cb.commitAndWait();
        }
        try runQsaHarnessMutant(
            qsa.graphs.KvStatsPartParams,
            allocator,
            ctx,
            "qsa_kvstats_part",
            qsa.prep.KVSTATS_PART_BUNDLE,
            .{
                .name = "kvstats_part_red_trunc",
                .site_class = .reduction,
                .needle = "for (uint r = 1u; r < 8u; ++r) res += sm[r * 256u + col];",
                .replacement = "for (uint r = 1u; r < 4u; ++r) res += sm[r * 256u + col];",
            },
            &.{.{ .name = "part", .v1 = part_v1, .v2 = part_v2 }},
            &.{.{ .output_idx = 0, .min_kills = 1 }},
            &.{ k_t, v_t },
            &.{part_v2.view},
            .{ .hkv = 2, .k_len = 64, .n_splits = 1, .k_s1 = 64 * 256, .k_s2 = 256, .k_s3 = 1, .v_s1 = 64 * 256, .v_s2 = 256, .v_s3 = 1 },
            .{ 1, 4, 1 },
            .{ 32, 8, 1 },
        );
        killed += 1;
    }

    // M3: QsaKvStatsMergeCore (`qsa_kvstats_merge_f32`) — core-math mean divisor mutation via shared harness.
    {
        try arena.reset();
        const row = try findRowByLine(253);
        const part = try arena.allocTensor(&.{ 2, 2, 1, 256 }, .float32);
        const v1_params = try arena.allocTensor(&.{8}, .int32);
        fillF32(part.hostSlice(f32).?, 10301, 4.0, 2.0);
        @memset(v1_params.hostSlice(i32).?, 0);
        v1_params.hostSlice(i32).?[0] = 64;
        v1_params.hostSlice(i32).?[1] = 1;
        const km_v1 = try allocGuarded(arena, &.{ 1, 2, 256 }, .float32, 1);
        const vm_v1 = try allocGuarded(arena, &.{ 1, 2, 256 }, .float32, 1);
        const km_v2 = try allocGuarded(arena, &.{ 1, 2, 256 }, .float32, 2);
        const vm_v2 = try allocGuarded(arena, &.{ 1, 2, 256 }, .float32, 2);
        const ins_v1 = [_]qs.Tensor{ part, v1_params };
        const outs_v1 = [_]qs.Tensor{ km_v1.view, vm_v1.view };
        var v1 = try compileVerbatimV1Qsa(allocator, ctx, row, &.{ "part", "params" }, &.{ "k_mu", "vm" }, &ins_v1, &outs_v1, &.{}, false);
        defer v1.deinit(allocator);
        {
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            try qs.custom_kernel.dispatchPsoRw(ctx.dev, &ctx.pipelines, &enc, v1.pso, v1.gen.shape_infos, &ins_v1, &outs_v1, .{ 256, 2, 1 }, .{ 256, 1, 1 }, null);
            enc.end();
            _ = try cb.commitAndWait();
        }
        try runQsaHarnessMutant(
            qsa.graphs.KvStatsMergeParams,
            allocator,
            ctx,
            "qsa_kvstats_merge",
            qsa.prep.KVSTATS_MERGE_BUNDLE,
            .{
                .name = "kvstats_merge_denom_2x",
                .site_class = .sign_or_scale,
                .needle = "const float denom = float(metal::max(k_len, 1u));",
                .replacement = "const float denom = float(metal::max(k_len, 1u)) * 2.0f;",
            },
            &.{ .{ .name = "k_mu", .v1 = km_v1, .v2 = km_v2 }, .{ .name = "vm", .v1 = vm_v1, .v2 = vm_v2 } },
            &.{.{ .output_idx = 0, .min_kills = 1 }},
            &.{part},
            &.{ km_v2.view, vm_v2.view },
            .{ .hkv = 2, .k_len = 64, .n_splits = 1 },
            .{ 1, 2, 1 },
            .{ 256, 1, 1 },
        );
        killed += 1;
    }

    // M4: QsaKvPrep256Core (`qsa_kvprep_256_blk_bf16`) — core-math quant scale mutation via shared harness.
    {
        try arena.reset();
        const row = try findRowByLine(257);
        const kv_len: u32 = 17;
        const kv_pad: u32 = 20;
        const k_t = try arena.allocTensor(&.{ 1, 2, @intCast(kv_len), 256 }, .bfloat16);
        const v_t = try arena.allocTensor(&.{ 1, 2, @intCast(kv_len), 256 }, .bfloat16);
        const k_mu = try arena.allocTensor(&.{ 1, 2, 256 }, .float32);
        const vm = try arena.allocTensor(&.{ 1, 2, 256 }, .float32);
        fillBf16(k_t.hostSlice(u16).?, 10401);
        fillBf16(v_t.hostSlice(u16).?, 10402);
        fillF32(k_mu.hostSlice(f32).?, 10403, 0.2, 0.0);
        fillPosScales(vm.hostSlice(f32).?, 10404);
        const kq_v1 = try allocGuarded(arena, &.{ 1, 2, kv_pad, 256 }, .int8, 1);
        const ks_v1 = try allocGuarded(arena, &.{2 * kv_pad}, .float32, 1);
        const vq_v1 = try allocGuarded(arena, &.{ 1, 2, kv_pad, 256 }, .int8, 1);
        const kq_v2 = try allocGuarded(arena, &.{ 1, 2, kv_pad, 256 }, .int8, 2);
        const ks_v2 = try allocGuarded(arena, &.{2 * kv_pad}, .float32, 2);
        const vq_v2 = try allocGuarded(arena, &.{ 1, 2, kv_pad, 256 }, .int8, 2);
        const ins_v1 = [_]qs.Tensor{ k_t, v_t, k_mu, vm };
        const outs_v1 = [_]qs.Tensor{ kq_v1.view, ks_v1.view, vq_v1.view };
        const targs = [_]qs.custom_kernel.TemplateBinding{
            .{ .name = "T", .value = .{ .dtype = .bfloat16 } },
            .{ .name = "BLK_KV", .value = .{ .int = 1 } },
            .{ .name = "BLK_KV_VEC", .value = .{ .int = 0 } },
        };
        var v1 = try compileVerbatimV1Qsa(allocator, ctx, row, &.{ "k", "v", "k_mu", "vm" }, &.{ "kq", "ks", "vq" }, &ins_v1, &outs_v1, &targs, false);
        defer v1.deinit(allocator);
        const tgs: u32 = (2 * kv_pad + 7) / 8;
        {
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            try qs.custom_kernel.dispatchPsoRw(ctx.dev, &ctx.pipelines, &enc, v1.pso, v1.gen.shape_infos, &ins_v1, &outs_v1, .{ tgs * 256, 1, 1 }, .{ 256, 1, 1 }, null);
            enc.end();
            _ = try cb.commitAndWait();
        }
        try runQsaHarnessMutant(
            qsa.graphs.KvPrep256Params,
            allocator,
            ctx,
            "qsa_kvprep_256_blk",
            qsa.prep.KVPREP_256_BLK_BUNDLE,
            .{
                .name = "kvprep_ksc_div63",
                .site_class = .quantization,
                .needle = "const float ksc = metal::max(amax, 1e-20f) / 127.0f;",
                .replacement = "const float ksc = metal::max(amax, 1e-20f) / 63.0f;",
            },
            &.{ .{ .name = "kq", .v1 = kq_v1, .v2 = kq_v2 }, .{ .name = "ks", .v1 = ks_v1, .v2 = ks_v2 }, .{ .name = "vq", .v1 = vq_v1, .v2 = vq_v2 } },
            &.{ .{ .output_idx = 0, .min_kills = 1 }, .{ .output_idx = 1, .min_kills = 1 } },
            &.{ k_t, v_t, k_mu, vm },
            &.{ kq_v2.view, ks_v2.view, vq_v2.view },
            .{ .hkv = 2, .kv_len = kv_len, .k_s1 = kv_len * 256, .k_s2 = 256, .k_s3 = 1, .v_s1 = kv_len * 256, .v_s2 = 256, .v_s3 = 1, .mu_s1 = 256, .mu_s2 = 1, .vm_s1 = 256, .vm_s2 = 1 },
            .{ tgs, 1, 1 },
            .{ 256, 1, 1 },
        );
        killed += 1;
    }

    // M5: QsaScoreI8NaxCore (`qsa_score_i8_nax_nsg4_f16`) — core-math NAX FMA scale mutation via shared harness.
    {
        try arena.reset();
        const row = try findRowByLine(263);
        const rows: u32 = 64;
        const nb: u32 = 64;
        const q_q = try arena.allocTensor(&.{ 1, 4, @intCast(rows), 128 }, .int8);
        const q_s = try arena.allocTensor(&.{@intCast(4 * rows)}, .float32);
        const pool_q = try arena.allocTensor(&.{ 1, @intCast(nb), 128 }, .int8);
        const pool_s = try arena.allocTensor(&.{@intCast(nb)}, .float32);
        const v1_params = try arena.allocTensor(&.{8}, .int32);
        fillI8(q_q.hostSlice(i8).?, 10501);
        fillPosScales(q_s.hostSlice(f32).?, 10502);
        fillI8(pool_q.hostSlice(i8).?, 10503);
        fillPosScales(pool_s.hostSlice(f32).?, 10504);
        const ps = v1_params.hostSlice(i32).?;
        @memset(ps, 0);
        ps[0] = 192;
        ps[1] = 4;
        ps[2] = 0;
        ps[3] = @intCast(nb);
        ps[4] = @intCast(rows);
        const out_v1 = try allocGuarded(arena, &.{ 1, rows, nb }, .float16, 1);
        const out_v2 = try allocGuarded(arena, &.{ 1, rows, nb }, .float16, 2);
        const ins_v1 = [_]qs.Tensor{ q_q, q_s, pool_q, pool_s, v1_params };
        const outs_v1 = [_]qs.Tensor{out_v1.view};
        const targs = [_]qs.custom_kernel.TemplateBinding{
            .{ .name = "NSGVAL", .value = .{ .int = 4 } },
            .{ .name = "K12_MODE", .value = .{ .int = 3 } },
            .{ .name = "OUT_T", .value = .{ .dtype = .float16 } },
        };
        var v1 = try compileVerbatimV1Qsa(allocator, ctx, row, &.{ "Q_Q", "Q_S", "POOL_Q", "POOL_S", "PARAMS" }, &.{"OUT"}, &ins_v1, &outs_v1, &targs, false);
        defer v1.deinit(allocator);
        const nsh = qsa.score_select.computeScoreI8Nsh(rows, nb);
        {
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            try qs.custom_kernel.dispatchPsoRw(ctx.dev, &ctx.pipelines, &enc, v1.pso, v1.gen.shape_infos, &ins_v1, &outs_v1, .{ nsh * 128, 1, 1 }, .{ 128, 1, 1 }, null);
            enc.end();
            _ = try cb.commitAndWait();
        }
        try runQsaHarnessMutant(
            qsa.graphs.ScoreI8Params,
            allocator,
            ctx,
            "qsa_score_i8_nax",
            qsa.score_select.SCORE_I8_BUNDLE,
            .{
                .name = "score_i8_fma_scale2x",
                .site_class = .sign_or_scale,
                .needle = "acc0[j] = metal::fma(float(metal::max(ct_c[j], 0)), qsh0 * ps0[j], acc0[j]);",
                .replacement = "acc0[j] = metal::fma(float(metal::max(ct_c[j], 0)), qsh0 * ps0[j] * 2.0f, acc0[j]);",
            },
            &.{.{ .name = "out", .v1 = out_v1, .v2 = out_v2 }},
            &.{.{ .output_idx = 0, .min_kills = 1 }},
            &.{ q_q, q_s, pool_q, pool_s },
            &.{out_v2.view},
            .{ .q_tot_rows = rows, .q_row_off = 0, .nb = nb, .rows = rows, .nsh = nsh, .causal_off = 192, .causal_ratio = 4 },
            .{ nsh, 1, 1 },
            .{ 128, 1, 1 },
        );
        killed += 1;
    }

    // M6: QsaSelectPackedCore (`qsa_select_packed_f16_t512_k512_d8`) — core-math radix digit shift mutation via shared harness.
    {
        try arena.reset();
        const row = try findRowByLine(274);
        const scores = try arena.allocTensor(&.{ 1, 2, 1024 }, .float16);
        const v1_params = try arena.allocTensor(&.{8}, .int32);
        fillF16(scores.hostSlice(u16).?, 10601);
        @memset(v1_params.hostSlice(i32).?, 0);
        v1_params.hostSlice(i32).?[0] = 4096;
        v1_params.hostSlice(i32).?[1] = 4;
        v1_params.hostSlice(i32).?[2] = 1024;
        v1_params.hostSlice(i32).?[3] = 512;
        const ids_v1 = try allocGuarded(arena, &.{ 1, 2, 512 }, .int32, 1);
        const ids_v2 = try allocGuarded(arena, &.{ 1, 2, 512 }, .int32, 2);
        const ins_v1 = [_]qs.Tensor{ scores, v1_params };
        const outs_v1 = [_]qs.Tensor{ids_v1.view};
        const targs = [_]qs.custom_kernel.TemplateBinding{
            .{ .name = "T", .value = .{ .dtype = .float16 } },
            .{ .name = "TGS", .value = .{ .int = 512 } },
            .{ .name = "K", .value = .{ .int = 512 } },
            .{ .name = "DIGITS", .value = .{ .int = 8 } },
            .{ .name = "K2_FAST", .value = .{ .int = 1 } },
            .{ .name = "ITEMS_THR", .value = .{ .int = 16 } },
        };
        var v1 = try compileVerbatimV1Qsa(allocator, ctx, row, &.{ "scores", "params" }, &.{"ids"}, &ins_v1, &outs_v1, &targs, false);
        defer v1.deinit(allocator);
        {
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            try qs.custom_kernel.dispatchPsoRw(ctx.dev, &ctx.pipelines, &enc, v1.pso, v1.gen.shape_infos, &ins_v1, &outs_v1, .{ 512, 2, 1 }, .{ 512, 1, 1 }, null);
            enc.end();
            _ = try cb.commitAndWait();
        }
        try runQsaHarnessMutant(
            qsa.graphs.SelectPackedParams,
            allocator,
            ctx,
            "qsa_select_packed",
            qsa.score_select.SelectPackedPolicy.f16_t512_k512_d8.bundle(),
            .{
                .name = "select_packed_radix_shift",
                .site_class = .indexing,
                .needle = "const uint shift = MAX_BITS - fixed - width;",
                .replacement = "const uint shift = (MAX_BITS - fixed - width) ^ 1u;",
            },
            &.{.{ .name = "ids", .v1 = ids_v1, .v2 = ids_v2 }},
            &.{.{ .output_idx = 0, .min_kills = 1 }},
            &.{scores},
            &.{ids_v2.view},
            .{ .seq_len = 2, .nb = 1024, .q_offset = 4096, .ratio = 4 },
            .{ 1, 2, 1 },
            .{ 512, 1, 1 },
        );
        killed += 1;
    }

    // M7: QsaPrefillNaxI8PairedCore (`qsa_prefill_nax_i8_paired_m11_bf16`) — core-math LOG127 softmax quant shift via shared harness.
    {
        try arena.reset();
        const row = try findRowByLine(258);
        const q_len: u32 = 4;
        const kv_len: u32 = 16;
        const q_q = try arena.allocTensor(&.{ 1, 16, @intCast(q_len), 256 }, .int8);
        const q_s = try arena.allocTensor(&.{@intCast(16 * q_len)}, .float32);
        const k_q = try arena.allocTensor(&.{ 1, 2, @intCast(kv_len), 256 }, .int8);
        const k_s = try arena.allocTensor(&.{@intCast(2 * kv_len)}, .float32);
        const v_q = try arena.allocTensor(&.{ 1, 2, @intCast(kv_len), 256 }, .int8);
        const vm = try arena.allocTensor(&.{ 1, 2, 256 }, .float32);
        const blocks = try arena.allocTensor(&.{ 1, @intCast(q_len), 512 }, .int32);
        const v1_params = try arena.allocTensor(&.{8}, .int32);
        fillI8(q_q.hostSlice(i8).?, 10701);
        fillPosScales(q_s.hostSlice(f32).?, 10702);
        fillI8(k_q.hostSlice(i8).?, 10703);
        fillPosScales(k_s.hostSlice(f32).?, 10704);
        fillI8(v_q.hostSlice(i8).?, 10705);
        fillPosScales(vm.hostSlice(f32).?, 10706);
        fillSortedBlocksDense(blocks.hostSlice(i32).?, q_len, 512, kv_len / 4, 12, 10707);
        const scale: f32 = 1.0 / 16.0;
        const ps = v1_params.hostSlice(i32).?;
        ps[0] = 12;
        ps[1] = 4;
        ps[2] = @intCast(kv_len);
        ps[3] = 512;
        ps[4] = @bitCast(scale);
        ps[5] = 0;
        ps[6] = @intCast(kv_len / 4);
        ps[7] = 0;
        const out_v1 = try allocGuarded(arena, &.{ 1, 16, q_len, 256 }, .bfloat16, 1);
        const out_v2 = try allocGuarded(arena, &.{ 1, 16, q_len, 256 }, .bfloat16, 2);
        const ins_v1 = [_]qs.Tensor{ q_q, q_s, k_q, k_s, v_q, vm, blocks, v1_params };
        const outs_v1 = [_]qs.Tensor{out_v1.view};
        const targs = [_]qs.custom_kernel.TemplateBinding{
            .{ .name = "T", .value = .{ .dtype = .bfloat16 } },
            .{ .name = "GQA", .value = .{ .int = 8 } },
            .{ .name = "TOPK_CAP", .value = .{ .int = 512 } },
            .{ .name = "K21_MODE", .value = .{ .int = 11 } },
            .{ .name = "ADAPTIVE_PAIR", .value = .{ .int = 0 } },
            .{ .name = "PAIR_THRESH", .value = .{ .int = 5 } },
            .{ .name = "BLK_KV_VEC", .value = .{ .int = 0 } },
            .{ .name = "K21_MIRROR", .value = .{ .int = 0 } },
            .{ .name = "XCHG_I16", .value = .{ .int = 0 } },
        };
        var v1 = try compileVerbatimV1Qsa(allocator, ctx, row, &.{ "q_q", "q_s", "k_q", "k_s", "v_q", "vm", "blocks", "params" }, &.{"out"}, &ins_v1, &outs_v1, &targs, false);
        defer v1.deinit(allocator);
        {
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            try qs.custom_kernel.dispatchPsoRw(ctx.dev, &ctx.pipelines, &enc, v1.pso, v1.gen.shape_infos, &ins_v1, &outs_v1, .{ (q_len / 2) * 128, 2, 1 }, .{ 128, 1, 1 }, null);
            enc.end();
            _ = try cb.commitAndWait();
        }
        try runQsaHarnessMutant(
            qsa.graphs.PrefillNaxI8PairedParams,
            allocator,
            ctx,
            "qsa_prefill_nax_i8_paired",
            qsa.prefill.PREFILL_NAX_I8_PAIRED_BUNDLE,
            .{
                .name = "prefill_log127_shift",
                .site_class = .quantization,
                .needle = "const float off = mb_ok ? (LOG127 - mb) : -100.0f;",
                .replacement = "const float off = mb_ok ? (LOG127 - mb - 1.0f) : -100.0f;",
            },
            &.{.{ .name = "out", .v1 = out_v1, .v2 = out_v2 }},
            &.{.{ .output_idx = 0, .min_kills = 1 }},
            &.{ q_q, q_s, k_q, k_s, v_q, blocks, vm },
            &.{out_v2.view},
            .{ .q_len = q_len, .offset = 12, .k_len = kv_len, .kb = 512, .scale = scale, .h_blk_stride = kv_len / 4, .bl_s1 = 512, .bl_s2 = 1, .vm_s1 = 256, .vm_s2 = 1 },
            .{ q_len / 2, 2, 1 },
            .{ 128, 1, 1 },
        );
        killed += 1;
    }

    // M8: QsaDecodePartsCore (`qsa_decode_parts_gqa8_ch32_bf16`) — core-math split-offset `blk_base = 0` via shared harness.
    {
        try arena.reset();
        const row = try findRowByLine(262);
        const kv_len: u32 = 2048;
        const q_t = try arena.allocTensor(&.{ 1, 16, 1, 256 }, .bfloat16);
        const k_t = try arena.allocTensor(&.{ 1, 2, @intCast(kv_len), 256 }, .bfloat16);
        const v_t = try arena.allocTensor(&.{ 1, 2, @intCast(kv_len), 256 }, .bfloat16);
        const blocks = try arena.allocTensor(&.{ 1, 1, 512 }, .int32);
        const v1_params = try arena.allocTensor(&.{8}, .int32);
        fillBf16(q_t.hostSlice(u16).?, 10801);
        fillBf16(k_t.hostSlice(u16).?, 10802);
        fillBf16(v_t.hostSlice(u16).?, 10803);
        fillSortedBlocksDense(blocks.hostSlice(i32).?, 1, 512, kv_len / 4, @intCast(kv_len - 1), 10804);
        const scale: f32 = 1.0 / 16.0;
        const ps = v1_params.hostSlice(i32).?;
        @memset(ps, 0);
        ps[0] = @intCast(kv_len - 1);
        ps[1] = 4;
        ps[2] = @intCast(kv_len);
        ps[3] = 512;
        ps[4] = @bitCast(scale);
        ps[5] = 64;
        const pa_v1 = try allocGuarded(arena, &.{ 16, 64, 256 }, .float32, 1);
        const pm_v1 = try allocGuarded(arena, &.{ 16, 64, 2 }, .float32, 1);
        const pa_v2 = try allocGuarded(arena, &.{ 16, 64, 256 }, .float32, 2);
        const pm_v2 = try allocGuarded(arena, &.{ 16, 64, 2 }, .float32, 2);
        const ins_v1 = [_]qs.Tensor{ q_t, k_t, v_t, blocks, v1_params };
        const outs_v1 = [_]qs.Tensor{ pa_v1.view, pm_v1.view };
        const targs = [_]qs.custom_kernel.TemplateBinding{
            .{ .name = "T", .value = .{ .dtype = .bfloat16 } },
            .{ .name = "GQA", .value = .{ .int = 8 } },
            .{ .name = "CH", .value = .{ .int = 32 } },
            .{ .name = "RATIO_DIV_CH", .value = .{ .int = 1 } },
        };
        var v1 = try compileVerbatimV1Qsa(allocator, ctx, row, &.{ "q", "k", "v", "blocks", "params" }, &.{ "pacc", "pml" }, &ins_v1, &outs_v1, &targs, false);
        defer v1.deinit(allocator);
        {
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            try qs.custom_kernel.dispatchPsoRw(ctx.dev, &ctx.pipelines, &enc, v1.pso, v1.gen.shape_infos, &ins_v1, &outs_v1, .{ 64 * 256, 2, 1 }, .{ 256, 1, 1 }, null);
            enc.end();
            _ = try cb.commitAndWait();
        }
        try runQsaHarnessMutant(
            qsa.graphs.DecodePartsParams,
            allocator,
            ctx,
            "qsa_decode_parts",
            qsa.decode.DECODE_PARTS_BUNDLE,
            .{
                .name = "decode_parts_blk_base_zero",
                .site_class = .indexing,
                .needle = "if (RATIO_DIV_CH != 0 && ratio_v == 4 && k_vec && v_vec) {\n                const int blk_base = j_lo >> 2;",
                .replacement = "if (RATIO_DIV_CH != 0 && ratio_v == 4 && k_vec && v_vec) {\n                const int blk_base = 0;",
            },
            &.{ .{ .name = "pacc", .v1 = pa_v1, .v2 = pa_v2 }, .{ .name = "pml", .v1 = pm_v1, .v2 = pm_v2 } },
            &.{.{ .output_idx = 0, .min_kills = 1 }},
            &.{ q_t, k_t, v_t, blocks },
            &.{ pa_v2.view, pm_v2.view },
            .{ .ratio = 4, .k_len = kv_len, .kb = 512, .scale = scale, .ns = 64, .bl_s2 = 1, .q_s1 = 256, .q_s3 = 1, .k_s1 = kv_len * 256, .k_s2 = 256, .k_s3 = 1, .v_s1 = kv_len * 256, .v_s2 = 256, .v_s3 = 1 },
            .{ 64, 2, 1 },
            .{ 256, 1, 1 },
        );
        killed += 1;
    }

    // M9: QsaDecodeMergeCore (`qsa_decode_merge_ns65_bf16`) — core-math split softmax weight exp2 mutation via shared harness.
    {
        try arena.reset();
        const row = try findRowByLine(271);
        const plan = try qsa.decode.QsaDecodeSplitPlan.init(2051, 512, 4);
        const pacc = try arena.allocTensor(&.{ 16, 65, 256 }, .float32);
        const pml = try arena.allocTensor(&.{ 16, 65, 2 }, .float32);
        fillF32(pacc.hostSlice(f32).?, 10901, 2.0, 0.0);
        const pml_s = pml.hostSlice(f32).?;
        for (0..16 * 65) |i| {
            pml_s[i * 2 + 0] = @as(f32, @floatFromInt(@as(i32, @intCast(i % 13)) - 6)) * 0.4;
            pml_s[i * 2 + 1] = 1.5;
        }
        const out_v1 = try allocGuarded(arena, &.{ 1, 16, 1, 256 }, .bfloat16, 1);
        const out_v2 = try allocGuarded(arena, &.{ 1, 16, 1, 256 }, .bfloat16, 2);
        const ins_v1 = [_]qs.Tensor{ pacc, pml };
        const outs_v1 = [_]qs.Tensor{out_v1.view};
        const targs = [_]qs.custom_kernel.TemplateBinding{
            .{ .name = "T", .value = .{ .dtype = .bfloat16 } },
            .{ .name = "NS", .value = .{ .int = 65 } },
        };
        var v1 = try compileVerbatimV1Qsa(allocator, ctx, row, &.{ "pacc", "pml" }, &.{"out"}, &ins_v1, &outs_v1, &targs, false);
        defer v1.deinit(allocator);
        {
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            try qs.custom_kernel.dispatchPsoRw(ctx.dev, &ctx.pipelines, &enc, v1.pso, v1.gen.shape_infos, &ins_v1, &outs_v1, .{ 16 * 256, 1, 1 }, .{ 256, 1, 1 }, null);
            enc.end();
            _ = try cb.commitAndWait();
        }
        try runQsaHarnessMutant(
            qsa.graphs.DecodeMergeParams,
            allocator,
            ctx,
            "qsa_decode_merge",
            try plan.mergeBundle(),
            .{
                .name = "decode_merge_exp2_half",
                .site_class = .sign_or_scale,
                .needle = "const float w = (lv > 0.0f) ? metal::exp2(ms[s_i] - M) : 0.0f;",
                .replacement = "const float w = (lv > 0.0f) ? metal::exp2((ms[s_i] - M) * 0.5f) : 0.0f;",
            },
            &.{.{ .name = "out", .v1 = out_v1, .v2 = out_v2 }},
            &.{.{ .output_idx = 0, .min_kills = 1 }},
            &.{ pacc, pml },
            &.{out_v2.view},
            .{ .hq = 16 },
            .{ 16, 1, 1 },
            .{ 256, 1, 1 },
        );
        killed += 1;
    }

    // M10: QsaDecodePartsCore tree path (`qsa_decode_parts_tree_gqa8_ch32_bf16`) — core-math split-offset `blk_base = 0` via shared harness.
    {
        try arena.reset();
        const row = try findRowByLine(262);
        const p0: u32 = 2052; // hist_complete = 513, n_htail = 0
        const m_rows: u32 = 3;
        const max_k_len: u32 = p0 + 2; // max ancestor depth = 2 (rows 1 & 2)
        const q_t = try arena.allocTensor(&.{ 1, 16, @intCast(m_rows), 256 }, .bfloat16);
        const k_t = try arena.allocTensor(&.{ 1, 2, @intCast(p0), 256 }, .bfloat16);
        const v_t = try arena.allocTensor(&.{ 1, 2, @intCast(p0), 256 }, .bfloat16);
        const nk_t = try arena.allocTensor(&.{ 1, 2, @intCast(m_rows), 256 }, .bfloat16);
        const nv_t = try arena.allocTensor(&.{ 1, 2, @intCast(m_rows), 256 }, .bfloat16);
        const blocks = try arena.allocTensor(&.{ 1, @intCast(m_rows), 512 }, .int32);
        const ancb = try arena.allocTensor(&.{@intCast(m_rows)}, .uint32);
        fillBf16(q_t.hostSlice(u16).?, 11001);
        fillBf16(k_t.hostSlice(u16).?, 11002);
        fillBf16(v_t.hostSlice(u16).?, 11003);
        fillBf16(nk_t.hostSlice(u16).?, 11004);
        fillBf16(nv_t.hostSlice(u16).?, 11005);
        fillSortedBlocksDense(blocks.hostSlice(i32).?, m_rows, 512, p0 / 4, @intCast(p0 - 1), 11006);
        const ancs = [_]u32{ 0b001, 0b011, 0b101 }; // 0 -> 1, 0 -> 2
        @memcpy(ancb.hostSlice(u32).?, &ancs);
        const scale: f32 = 1.0 / 16.0;

        // Materialized per-row v1 (`tnx_qsa_decode_parts`, NS=65) reference for every tree node.
        const pa_v1 = try allocGuarded(arena, &.{ @intCast(m_rows), 16, 65, 256 }, .float32, 1);
        const pm_v1 = try allocGuarded(arena, &.{ @intCast(m_rows), 16, 65, 2 }, .float32, 1);
        const pa_v2 = try allocGuarded(arena, &.{ @intCast(m_rows), 16, 65, 256 }, .float32, 2);
        const pm_v2 = try allocGuarded(arena, &.{ @intCast(m_rows), 16, 65, 2 }, .float32, 2);

        const q_row = try arena.allocTensor(&.{ 1, 16, 1, 256 }, .bfloat16);
        const k_row = try arena.allocTensor(&.{ 1, 2, @intCast(max_k_len), 256 }, .bfloat16);
        const v_row = try arena.allocTensor(&.{ 1, 2, @intCast(max_k_len), 256 }, .bfloat16);
        const bl_row = try arena.allocTensor(&.{ 1, 1, 512 }, .int32);
        const v1_params = try arena.allocTensor(&.{8}, .int32);
        const pa_row = try arena.allocTensor(&.{ 16, 65, 256 }, .float32);
        const pm_row = try arena.allocTensor(&.{ 16, 65, 2 }, .float32);

        const ins_v1 = [_]qs.Tensor{ q_row, k_row, v_row, bl_row, v1_params };
        const outs_v1 = [_]qs.Tensor{ pa_row, pm_row };
        const targs = [_]qs.custom_kernel.TemplateBinding{
            .{ .name = "T", .value = .{ .dtype = .bfloat16 } },
            .{ .name = "GQA", .value = .{ .int = 8 } },
            .{ .name = "CH", .value = .{ .int = 32 } },
            .{ .name = "RATIO_DIV_CH", .value = .{ .int = 1 } },
        };
        var v1 = try compileVerbatimV1Qsa(allocator, ctx, row, &.{ "q", "k", "v", "blocks", "params" }, &.{ "pacc", "pml" }, &ins_v1, &outs_v1, &targs, false);
        defer v1.deinit(allocator);

        const q_src = q_t.hostSlice(u16).?;
        const k_src = k_t.hostSlice(u16).?;
        const v_src = v_t.hostSlice(u16).?;
        const nk_src = nk_t.hostSlice(u16).?;
        const nv_src = nv_t.hostSlice(u16).?;
        const bl_src = blocks.hostSlice(i32).?;
        const pa_dst = pa_v1.view.hostSlice(f32).?;
        const pm_dst = pm_v1.view.hostSlice(f32).?;

        for (0..m_rows) |r| {
            for (0..16) |h| {
                const s_off = (h * m_rows + r) * 256;
                @memcpy(q_row.hostSlice(u16).?[h * 256 .. (h + 1) * 256], q_src[s_off .. s_off + 256]);
            }
            var depth: u32 = 0;
            for (0..2) |hkv| {
                const dst_base = hkv * max_k_len * 256;
                const hist_base = hkv * p0 * 256;
                @memcpy(k_row.hostSlice(u16).?[dst_base .. dst_base + p0 * 256], k_src[hist_base .. hist_base + p0 * 256]);
                @memcpy(v_row.hostSlice(u16).?[dst_base .. dst_base + p0 * 256], v_src[hist_base .. hist_base + p0 * 256]);
                var c_pos: u32 = 0;
                for (0..m_rows) |bit| {
                    if (((ancs[r] >> @intCast(bit)) & 1) != 0) {
                        const c_src_off = (hkv * m_rows + bit) * 256;
                        const c_dst_off = dst_base + (p0 + c_pos) * 256;
                        @memcpy(k_row.hostSlice(u16).?[c_dst_off .. c_dst_off + 256], nk_src[c_src_off .. c_src_off + 256]);
                        @memcpy(v_row.hostSlice(u16).?[c_dst_off .. c_dst_off + 256], nv_src[c_src_off .. c_src_off + 256]);
                        c_pos += 1;
                    }
                }
                depth = c_pos;
            }
            @memcpy(bl_row.hostSlice(i32).?, bl_src[r * 512 .. (r + 1) * 512]);
            const k_len_r: u32 = p0 + depth;
            const ps = v1_params.hostSlice(i32).?;
            @memset(ps, 0);
            ps[0] = @intCast(k_len_r - 1);
            ps[1] = 4;
            ps[2] = @intCast(k_len_r);
            ps[3] = 512;
            ps[4] = @bitCast(scale);
            ps[5] = 65;
            {
                var cb = try ctx.beginCommandBuffer(false);
                var enc = try cb.beginCompute();
                try qs.custom_kernel.dispatchPsoRw(ctx.dev, &ctx.pipelines, &enc, v1.pso, v1.gen.shape_infos, &ins_v1, &outs_v1, .{ 65 * 256, 2, 1 }, .{ 256, 1, 1 }, null);
                enc.end();
                _ = try cb.commitAndWait();
            }
            @memcpy(pa_dst[r * 16 * 65 * 256 .. (r + 1) * 16 * 65 * 256], pa_row.hostSlice(f32).?);
            @memcpy(pm_dst[r * 16 * 65 * 2 .. (r + 1) * 16 * 65 * 2], pm_row.hostSlice(f32).?);
        }

        try runQsaHarnessMutant(
            qsa.graphs.DecodePartsTreeParams,
            allocator,
            ctx,
            "qsa_decode_parts_tree",
            qsa.decode.DECODE_PARTS_TREE_BUNDLE,
            .{
                .name = "decode_parts_tree_blk_base_zero",
                .site_class = .indexing,
                .needle = "if (RATIO_DIV_CH != 0 && ratio_v == 4 && k_vec && v_vec && nk_vec && nv_vec) {\n                    const int blk_base = j_lo >> 2;",
                .replacement = "if (RATIO_DIV_CH != 0 && ratio_v == 4 && k_vec && v_vec && nk_vec && nv_vec) {\n                    const int blk_base = 0;",
            },
            &.{ .{ .name = "pacc", .v1 = pa_v1, .v2 = pa_v2 }, .{ .name = "pml", .v1 = pm_v1, .v2 = pm_v2 } },
            &.{.{ .output_idx = 0, .min_kills = 1 }},
            &.{ q_t, k_t, v_t, nk_t, nv_t, blocks, ancb },
            &.{ pa_v2.view, pm_v2.view },
            .{
                .ratio = 4,
                .p0 = p0,
                .nk_len = m_rows,
                .nb_blk_limit = p0 / 4,
                .tree_mode = 1,
                .kb = 512,
                .scale = scale,
                .ns = 65,
                .m_rows = m_rows,
                .hq = 16,
                .bl_s1 = 512,
                .bl_s2 = 1,
                .q_s1 = m_rows * 256,
                .q_s2 = 256,
                .q_s3 = 1,
                .k_s1 = p0 * 256,
                .k_s2 = 256,
                .k_s3 = 1,
                .v_s1 = p0 * 256,
                .v_s2 = 256,
                .v_s3 = 1,
                .nk_s1 = m_rows * 256,
                .nk_s2 = 256,
                .nk_s3 = 1,
                .nv_s1 = m_rows * 256,
                .nv_s2 = 256,
                .nv_s3 = 1,
            },
            .{ 65, 2, m_rows },
            .{ 256, 1, 1 },
        );
        killed += 1;
    }

    try std.testing.expectEqual(@as(usize, 10), killed);
    std.debug.print("[QSA-KERNEL-MUTANTS] 10/10 QSA core-math GPU kernel-source mutants (dual-sentinel positive control + strict non-sentinel v1 kill + guards via gpu_gate_harness) PASS\n", .{});
}
