// SPDX-License-Identifier: Apache-2.0
//! Served-Dispatch Per-Row Verification & 1-Process A/B/B/A Gate for Decode HINT4L-G16 MoE:
//!   - Stage-1 + Inline Shared (`HINT4_MOE_MODE == 15, WITH_SHARED_S1 == 1, FAST_ROWS_SG == 2`):
//!     `L79` (`M=1`) -> `nax_int8_hint4l_moe_gemv_s1_shared_fast_sgs2_r2_m1_bf16`
//!     `L95` (`M=2`) -> `nax_int8_hint4l_moe_gemv_s1_shared_fast_sgs2_r2_m2_bf16`
//!     `L35` (`M=3`) -> `nax_int8_hint4l_moe_gemv_s1_shared_fast_sgs2_r2_m3_bf16`
//!   - Stage-2 WSum + Inline Shared (`HINT4_MOE_MODE == 3, WITH_SHARED == 2, INLINE_ACT_ROT == 0`):
//!     `L80` (`M=1`) -> `nax_int8_hint4l_moe_gemv_s2_wsum_inline_shared_m1_bf16`
//!     `L96` (`M=2`) -> `nax_int8_hint4l_moe_gemv_s2_wsum_inline_shared_m2_bf16`
//!     `L36` (`M=3`) -> `nax_int8_hint4l_moe_gemv_s2_wsum_inline_shared_m3_bf16`

const std = @import("std");
const qs = @import("quicksilver");
const nax_int8 = @import("turbonax_nax_int8");
const table = @import("generated_served_dispatch_table.zig");
const harness = @import("gpu_gate_harness.zig");
const v1_sign_lut = @import("v1_sign_lut");

const h4dec = nax_int8.hint4l_moe_decode;
const allocGuardedTensor = harness.allocGuardedTensor;
const f32ToBf16Bits = harness.f32ToBf16Bits;
const splitmix64 = harness.splitmix64;
const medianUs = harness.medianUs;

const ABBA_WARMUP = harness.ABBA_WARMUP;
const ABBA_ROUNDS = harness.ABBA_ROUNDS;
const ABBA_ITERS_PER_ROUND = harness.ABBA_ITERS_PER_ROUND;
const ABBA_CALLS_PER_ARM = harness.ABBA_CALLS_PER_ARM;

const v1_hint4l_moe_src = @embedFile("v1_hint4l_moe_metal");
const v1_hint4l_lut_src = @embedFile("v1_hint4l_lut_metal");
const v1_hint4l_moe_zig_src = @embedFile("v1_hint4l_moe_zig");

const S1_K: usize = h4dec.S1_K; // 2048
const S1_N: usize = h4dec.S1_N; // 1024
const S1_TOPK: usize = h4dec.S1_TOPK; // 8
const S1_NB: usize = h4dec.S1_NB; // 8

const S2_K_OUT: usize = h4dec.S2_K_OUT; // 2048
const S2_INTER: usize = h4dec.S2_INTER; // 512
const S2_TOPK: usize = h4dec.S2_TOPK; // 8
const S2_NB: usize = h4dec.S2_NB; // 2

fn toQsMathMode(m: table.MathMode) qs.MathMode {
    return switch (m) {
        .mlx_safe => .mlx_safe,
        .fast => .fast,
        .precise => .precise,
    };
}

fn makeFakeFacts(shape: []const usize, dtype: qs.op_contract.DType, buf_id: usize, byte_offset: usize) qs.op_contract.ArgFacts {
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
        .byte_offset = byte_offset,
    };
}

/// Extracts `const H4L_FAST_HEADER = ...;` verbatim from in-tree `src/hint4l/moe.zig`
/// (zero copied tables, non-circular).
fn extractV1H4lFastHeader(allocator: std.mem.Allocator) ![]u8 {
    const marker = "const H4L_FAST_HEADER =\n";
    const start = std.mem.indexOf(u8, v1_hint4l_moe_zig_src, marker) orelse return error.MissingV1H4lFastHeader;
    var pos = start + marker.len;
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(allocator);
    while (pos < v1_hint4l_moe_zig_src.len) {
        const nl = std.mem.indexOfScalarPos(u8, v1_hint4l_moe_zig_src, pos, '\n') orelse v1_hint4l_moe_zig_src.len;
        const line = v1_hint4l_moe_zig_src[pos..nl];
        const trimmed = std.mem.trimStart(u8, line, " \t");
        if (std.mem.startsWith(u8, trimmed, ";")) break;
        if (!std.mem.startsWith(u8, trimmed, "\\\\")) return error.MalformedV1H4lFastHeader;
        try out.appendSlice(allocator, trimmed[2..]);
        try out.append(allocator, '\n');
        pos = if (nl < v1_hint4l_moe_zig_src.len) nl + 1 else nl;
    }
    if (out.items.len == 0) return error.EmptyV1H4lFastHeader;
    return out.toOwnedSlice(allocator);
}

/// Host contract verification driven directly from single-owner Domains (`HINT4L_DECODE_S1_DOMAIN`,
/// `HINT4L_DECODE_S2_DOMAIN`) and `table.ROWS`.
pub fn runHint4lDecodeHostContractTests() !void {
    const op_contract = qs.op_contract;
    var found: usize = 0;

    for (table.ROWS) |row| {
        if (row.family != .hint4l_moe_decode) continue;
        const hd = row.hint4l_decode orelse return error.MissingHint4lDecodeSpec;
        try std.testing.expect(row.v2_graph != null);
        found += 1;

        const m: usize = hd.m_tok;
        const e: usize = 256;
        switch (hd.kind) {
            .s1_shared_fast => {
                const dom = h4dec.HINT4L_DECODE_S1_DOMAIN;
                try std.testing.expect(m >= dom.min_m and m <= dom.max_m);
                const tp = m * S1_TOPK;
                const tr = tp + m;
                const facts: op_contract.Facts(h4dec.Hint4lDecodeS1Arg) = .init(.{
                    .x_rot = makeFakeFacts(&.{ m, S1_K }, .bfloat16, 1, 0),
                    .w = makeFakeFacts(&.{ e, S1_N, S1_K / 2 }, .uint8, 2, 0),
                    .ms = makeFakeFacts(&.{ e, S1_N, S1_NB }, .uint64, 3, 0),
                    .ws = makeFakeFacts(&.{ e, S1_N, S1_NB }, .float32, 4, 0),
                    .inds = makeFakeFacts(&.{tp}, .uint32, 5, 0),
                    .w_sgu = makeFakeFacts(&.{ S1_N, S1_K }, .int8, 6, 0),
                    .ws_sgu = makeFakeFacts(&.{ S1_NB, S1_N }, .float32, 7, 0),
                    .y = makeFakeFacts(&.{ tr, S1_N }, .bfloat16, 8, 0),
                });
                const v = try op_contract.validate(&h4dec.HINT4L_DECODE_S1_CONTRACT, .metal, &facts, {});
                try std.testing.expectEqual(@as(u32, @intCast(m)), v.dims.m_tok);
            },
            .s2_wsum_inline_shared => {
                const dom = h4dec.HINT4L_DECODE_S2_DOMAIN;
                try std.testing.expect(m >= dom.min_m and m <= dom.max_m);
                const tp = m * S2_TOPK;
                const tr = tp + m;
                const facts: op_contract.Facts(h4dec.Hint4lDecodeS2Arg) = .init(.{
                    .act_rot = makeFakeFacts(&.{ tr, S2_INTER }, .bfloat16, 1, 0),
                    .w_dn = makeFakeFacts(&.{ e, S2_K_OUT, S2_INTER / 2 }, .uint8, 2, 0),
                    .ms_dn = makeFakeFacts(&.{ e, S2_K_OUT, S2_NB }, .uint64, 3, 0),
                    .ws_dn = makeFakeFacts(&.{ e, S2_K_OUT, S2_NB }, .float32, 4, 0),
                    .inds = makeFakeFacts(&.{tp}, .uint32, 5, 0),
                    .scores = makeFakeFacts(&.{tp}, .bfloat16, 6, 0),
                    .w_sdn = makeFakeFacts(&.{ S2_K_OUT, S2_INTER }, .int8, 7, 0),
                    .ws_sdn = makeFakeFacts(&.{ S2_NB, S2_K_OUT }, .float32, 8, 0),
                    .gate = makeFakeFacts(&.{m}, .bfloat16, 9, 0),
                    .out = makeFakeFacts(&.{ m, S2_K_OUT }, .bfloat16, 10, 0),
                });
                const v = try op_contract.validate(&h4dec.HINT4L_DECODE_S2_CONTRACT, .metal, &facts, {});
                try std.testing.expectEqual(@as(u32, @intCast(m)), v.dims.m_tok);
            },
        }
    }
    try std.testing.expectEqual(@as(usize, 6), found);
}

// ── Deterministic Input Generators ──────────────────────────────────────────

fn fillBf16(dst: []u16, seed: u64, mag: f32) void {
    var s = seed;
    for (dst) |*v| {
        s = splitmix64(s +% 0x9E3779B97F4A7C15);
        const u: f32 = @as(f32, @floatFromInt(s & 0xFFFF)) / 65535.0;
        v.* = f32ToBf16Bits((u * 2.0 - 1.0) * mag);
    }
}

fn fillU8(dst: []u8, seed: u64) void {
    var s = seed;
    var i: usize = 0;
    while (i + 8 <= dst.len) : (i += 8) {
        s = splitmix64(s +% 0xBF58476D1CE4E5B9);
        const bytes: [8]u8 = @bitCast(s);
        @memcpy(dst[i .. i + 8], &bytes);
    }
    while (i < dst.len) : (i += 1) {
        s = splitmix64(s +% 0xBF58476D1CE4E5B9);
        dst[i] = @truncate(s);
    }
}

fn fillI8(dst: []i8, seed: u64) void {
    var s = seed;
    var i: usize = 0;
    while (i + 8 <= dst.len) : (i += 8) {
        s = splitmix64(s +% 0x94D049BB133111EB);
        const bytes: [8]i8 = @bitCast(s);
        @memcpy(dst[i .. i + 8], &bytes);
    }
    while (i < dst.len) : (i += 1) {
        s = splitmix64(s +% 0x94D049BB133111EB);
        dst[i] = @bitCast(@as(u8, @truncate(s)));
    }
}

fn fillU64(dst: []u64, seed: u64) void {
    var s = seed;
    for (dst) |*v| {
        s = splitmix64(s +% 0x517CC1B727220A95);
        v.* = s;
    }
}

fn fillF32(dst: []f32, seed: u64, mag: f32) void {
    var s = seed;
    for (dst) |*v| {
        s = splitmix64(s +% 0x2545F4914F6CDD1D);
        const u: f32 = @as(f32, @floatFromInt(s & 0xFFFF)) / 65535.0;
        v.* = (u * 2.0 - 1.0) * mag;
    }
}

fn fillRoutingInds(dst: []u32, e_cnt: u32, seed: u64) void {
    var s = seed;
    for (dst, 0..) |*v, i| {
        if (i == 0) {
            v.* = 0; // boundary expert 0
        } else if (i == 1) {
            v.* = e_cnt - 1; // boundary expert E-1
        } else if (i == 2) {
            v.* = 0; // duplicate expert across top-k slots
        } else {
            s = splitmix64(s +% 0x9E3779B97F4A7C15);
            v.* = @intCast(s % e_cnt);
        }
    }
}

// ── Verbatim v1 Metal Compilation Helpers ───────────────────────────────────

const CompiledV1 = struct {
    gen: qs.custom_kernel.GeneratedKernel,
    pso: qs.Pipeline,

    fn deinit(self: *CompiledV1, allocator: std.mem.Allocator) void {
        self.gen.deinit(allocator);
    }
};

fn compileV1Stage1(
    allocator: std.mem.Allocator,
    ctx: *qs.Context,
    row: table.DispatchRow,
    fast_hdr: []const u8,
    m_tok: u32,
    x_rot: qs.Tensor,
    w: qs.Tensor,
    ms: qs.Tensor,
    ws: qs.Tensor,
    inds: qs.Tensor,
    w_sgu: qs.Tensor,
    ws_sgu: qs.Tensor,
    y: qs.Tensor,
) !CompiledV1 {
    const hd = row.hint4l_decode.?;
    const hdr = try std.fmt.allocPrint(allocator, "{s}{s}", .{ hd.v1_defines, fast_hdr });
    defer allocator.free(hdr);

    const in_names = [_][]const u8{ "X_ROT", "W", "MS", "WS", "INDS", "W_SGU", "WS_SGU" };
    const out_names = [_][]const u8{"Y"};
    const tmpls = [_]qs.custom_kernel.TemplateBinding{
        .{ .name = "T", .value = .{ .dtype = .bfloat16 } },
        .{ .name = "XT", .value = .{ .dtype = .bfloat16 } },
        .{ .name = "K", .value = .{ .int = S1_K } },
        .{ .name = "N", .value = .{ .int = S1_N } },
        .{ .name = "K_TOP", .value = .{ .int = S1_TOPK } },
        .{ .name = "IS_STAGE1", .value = .{ .int = 1 } },
        .{ .name = "TOTAL_PAIRS", .value = .{ .int = @intCast(m_tok * S1_TOPK) } },
        .{ .name = "M_TOK", .value = .{ .int = @intCast(m_tok) } },
    };
    const ins = [_]qs.Tensor{ x_rot, w, ms, ws, inds, w_sgu, ws_sgu };
    const outs = [_]qs.Tensor{y};
    var gen = try qs.custom_kernel.generateSource(
        allocator,
        .{
            .name = row.base_name,
            .input_names = &in_names,
            .output_names = &out_names,
            .source = v1_hint4l_moe_src,
            .header = hdr,
            .atomic_outputs = false,
        },
        &ins,
        &outs,
        &tmpls,
    );
    errdefer gen.deinit(allocator);
    try std.testing.expectEqualStrings(row.pipeline, gen.fn_name_z);
    const pso = try ctx.pipelines.getOrCompile(ctx.dev, gen.source, gen.fn_name_z, toQsMathMode(row.math_mode));
    return .{ .gen = gen, .pso = pso };
}

fn compileV1Stage2(
    allocator: std.mem.Allocator,
    ctx: *qs.Context,
    row: table.DispatchRow,
    m_tok: u32,
    act_rot: qs.Tensor,
    w_dn: qs.Tensor,
    ms_dn: qs.Tensor,
    ws_dn: qs.Tensor,
    inds: qs.Tensor,
    scores: qs.Tensor,
    w_sdn: qs.Tensor,
    ws_sdn: qs.Tensor,
    gate: qs.Tensor,
    out: qs.Tensor,
) !CompiledV1 {
    const hd = row.hint4l_decode.?;
    const hdr = try std.fmt.allocPrint(allocator, "{s}{s}\n{s}", .{ hd.v1_defines, v1_sign_lut.SIGN_LUT_HEADER, v1_hint4l_lut_src });
    defer allocator.free(hdr);

    const in_names = [_][]const u8{ "ACT_ROT", "W_DN", "MS_DN", "WS_DN", "INDS", "SCORES", "W_SDN", "WS_SDN", "GATE" };
    const out_names = [_][]const u8{"OUT"};
    const tmpls = [_]qs.custom_kernel.TemplateBinding{
        .{ .name = "T", .value = .{ .dtype = .bfloat16 } },
        .{ .name = "AT", .value = .{ .dtype = .bfloat16 } },
        .{ .name = "K_OUT", .value = .{ .int = S2_K_OUT } },
        .{ .name = "INTER", .value = .{ .int = S2_INTER } },
        .{ .name = "TOPK", .value = .{ .int = S2_TOPK } },
        .{ .name = "ROWS_SG", .value = .{ .int = 1 } },
        .{ .name = "GROUP_SIZE", .value = .{ .int = 16 } },
        .{ .name = "M_TOK", .value = .{ .int = @intCast(m_tok) } },
    };
    const ins = [_]qs.Tensor{ act_rot, w_dn, ms_dn, ws_dn, inds, scores, w_sdn, ws_sdn, gate };
    const outs = [_]qs.Tensor{out};
    var gen = try qs.custom_kernel.generateSource(
        allocator,
        .{
            .name = row.base_name,
            .input_names = &in_names,
            .output_names = &out_names,
            .source = v1_hint4l_moe_src,
            .header = hdr,
            .atomic_outputs = false,
        },
        &ins,
        &outs,
        &tmpls,
    );
    errdefer gen.deinit(allocator);
    try std.testing.expectEqualStrings(row.pipeline, gen.fn_name_z);
    const pso = try ctx.pipelines.getOrCompile(ctx.dev, gen.source, gen.fn_name_z, toQsMathMode(row.math_mode));
    return .{ .gen = gen, .pso = pso };
}

fn dispatchS1V1(
    ctx: *qs.Context,
    v1: *const CompiledV1,
    m_tok: u32,
    x_rot: qs.Tensor,
    w: qs.Tensor,
    ms: qs.Tensor,
    ws: qs.Tensor,
    inds: qs.Tensor,
    w_sgu: qs.Tensor,
    ws_sgu: qs.Tensor,
    y: qs.Tensor,
    timed: bool,
) !f64 {
    var cb = try ctx.beginCommandBuffer(timed);
    var enc = try cb.beginCompute();
    const ins = [_]qs.Tensor{ x_rot, w, ms, ws, inds, w_sgu, ws_sgu };
    const outs = [_]qs.Tensor{y};
    try qs.custom_kernel.dispatchPsoRw(
        ctx.dev,
        &ctx.pipelines,
        &enc,
        v1.pso,
        v1.gen.shape_infos,
        &ins,
        &outs,
        .{ 32, h4dec.S1_N_BLOCKS * h4dec.S1_SGS, m_tok * (h4dec.S1_TOPK + 1) },
        .{ 32, h4dec.S1_SGS, 1 },
        null,
    );
    enc.end();
    return (try cb.commitAndWait()).elapsedMs() * 1000.0;
}

fn dispatchS1V2(
    ctx: *qs.Context,
    x_rot: qs.Tensor,
    w: qs.Tensor,
    ms: qs.Tensor,
    ws: qs.Tensor,
    inds: qs.Tensor,
    w_sgu: qs.Tensor,
    ws_sgu: qs.Tensor,
    y: qs.Tensor,
    timed: bool,
) !struct { us: f64, res: nax_int8.DispatchResult } {
    var cb = try ctx.beginCommandBuffer(timed);
    var enc = try cb.beginCompute();
    const res = try h4dec.encodeHint4lMoeDecodeS1SharedFast(ctx.dev, &ctx.pipelines, &enc, .{
        .x_rot = x_rot,
        .w = w,
        .ms = ms,
        .ws = ws,
        .inds = inds,
        .w_sgu = w_sgu,
        .ws_sgu = ws_sgu,
        .y = y,
    });
    enc.end();
    const us = (try cb.commitAndWait()).elapsedMs() * 1000.0;
    return .{ .us = us, .res = res };
}

fn dispatchS2V1(
    ctx: *qs.Context,
    v1: *const CompiledV1,
    act_rot: qs.Tensor,
    w_dn: qs.Tensor,
    ms_dn: qs.Tensor,
    ws_dn: qs.Tensor,
    inds: qs.Tensor,
    scores: qs.Tensor,
    w_sdn: qs.Tensor,
    ws_sdn: qs.Tensor,
    gate: qs.Tensor,
    out: qs.Tensor,
    timed: bool,
) !f64 {
    var cb = try ctx.beginCommandBuffer(timed);
    var enc = try cb.beginCompute();
    const ins = [_]qs.Tensor{ act_rot, w_dn, ms_dn, ws_dn, inds, scores, w_sdn, ws_sdn, gate };
    const outs = [_]qs.Tensor{out};
    try qs.custom_kernel.dispatchPsoRw(
        ctx.dev,
        &ctx.pipelines,
        &enc,
        v1.pso,
        v1.gen.shape_infos,
        &ins,
        &outs,
        .{ h4dec.S2_N_BLOCKS * h4dec.S2_NT, 1, 1 },
        .{ h4dec.S2_NT, 1, 1 },
        null,
    );
    enc.end();
    return (try cb.commitAndWait()).elapsedMs() * 1000.0;
}

fn dispatchS2V2(
    ctx: *qs.Context,
    act_rot: qs.Tensor,
    w_dn: qs.Tensor,
    ms_dn: qs.Tensor,
    ws_dn: qs.Tensor,
    inds: qs.Tensor,
    scores: qs.Tensor,
    w_sdn: qs.Tensor,
    ws_sdn: qs.Tensor,
    gate: qs.Tensor,
    out: qs.Tensor,
    timed: bool,
) !struct { us: f64, res: nax_int8.DispatchResult } {
    var cb = try ctx.beginCommandBuffer(timed);
    var enc = try cb.beginCompute();
    const res = try h4dec.encodeHint4lMoeDecodeS2WsumInlineShared(ctx.dev, &ctx.pipelines, &enc, .{
        .act_rot = act_rot,
        .w_dn = w_dn,
        .ms_dn = ms_dn,
        .ws_dn = ws_dn,
        .inds = inds,
        .scores = scores,
        .w_sdn = w_sdn,
        .ws_sdn = ws_sdn,
        .gate = gate,
        .out = out,
    });
    enc.end();
    const us = (try cb.commitAndWait()).elapsedMs() * 1000.0;
    return .{ .us = us, .res = res };
}

// ── GPU Core-Math Mutant Suite (6 mutants covering all 6 graphs + shared/routed) ─

fn runS1MutantForM(
    allocator: std.mem.Allocator,
    ctx: *qs.Context,
    arena: *qs.Arena,
    fast_hdr: []const u8,
    row: table.DispatchRow,
    m: u32,
    label: []const u8,
    mut_case: harness.MutantExpectation,
) !void {
    const e: usize = 8;
    const m_i: i32 = @intCast(m);
    const tp_i: i32 = @intCast(m * S1_TOPK);
    const tr_i: i32 = @intCast(m * (S1_TOPK + 1));
    try arena.reset();
    const x_rot = try arena.allocTensor(&.{ m_i, S1_K }, .bfloat16);
    const w = try arena.allocTensor(&.{ e, S1_N, S1_K / 2 }, .uint8);
    const ms = try arena.allocTensor(&.{ e, S1_N, S1_NB }, .uint64);
    const ws = try arena.allocTensor(&.{ e, S1_N, S1_NB }, .float32);
    const inds = try arena.allocTensor(&.{tp_i}, .uint32);
    const w_sgu = try arena.allocTensor(&.{ S1_N, S1_K }, .int8);
    const ws_sgu = try arena.allocTensor(&.{ S1_NB, S1_N }, .float32);
    const y1 = try allocGuardedTensor(arena, &.{ tr_i, S1_N }, .bfloat16, false);
    const y2 = try allocGuardedTensor(arena, &.{ tr_i, S1_N }, .bfloat16, true);

    fillBf16(x_rot.hostSlice(u16).?, 0x1100 + m, 0.25);
    fillU8(w.hostSlice(u8).?, 0x1200 + m);
    fillU64(ms.hostSlice(u64).?, 0x1300 + m);
    fillF32(ws.hostSlice(f32).?, 0x1400 + m, 0.01);
    fillRoutingInds(inds.hostSlice(u32).?, @intCast(e), 0x1500 + m);
    fillI8(w_sgu.hostSlice(i8).?, 0x1600 + m);
    fillF32(ws_sgu.hostSlice(f32).?, 0x1700 + m, 0.01);

    var v1 = try compileV1Stage1(allocator, ctx, row, fast_hdr, m, x_rot, w, ms, ws, inds, w_sgu, ws_sgu, y1.view);
    defer v1.deinit(allocator);
    _ = try dispatchS1V1(ctx, &v1, m, x_rot, w, ms, ws, inds, w_sgu, ws_sgu, y1.view, false);

    const S1MutCtx = struct {
        x_rot: qs.Tensor,
        w: qs.Tensor,
        ms: qs.Tensor,
        ws: qs.Tensor,
        inds: qs.Tensor,
        w_sgu: qs.Tensor,
        ws_sgu: qs.Tensor,
        y: qs.Tensor,
        fn dispatch(c_ctx: *qs.Context, pso: qs.Pipeline, self: @This()) anyerror!void {
            var cb = try c_ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            _ = try h4dec.encodeHint4lMoeDecodeS1SharedFastWithPso(&enc, pso, .{
                .x_rot = self.x_rot,
                .w = self.w,
                .ms = self.ms,
                .ws = self.ws,
                .inds = self.inds,
                .w_sgu = self.w_sgu,
                .ws_sgu = self.ws_sgu,
                .y = self.y,
            });
            enc.end();
            _ = try cb.commitAndWait();
        }
    };

    const outs = [_]harness.OutputPair{.{ .name = "y", .v1 = y1, .v2 = y2 }};
    const one_case = [_]harness.MutantExpectation{mut_case};
    const bundle = try h4dec.stage1BundleForM(m);
    try harness.runGpuMutantSuite(
        S1MutCtx,
        allocator,
        ctx,
        label,
        bundle.fn_name_z,
        bundle.msl_source.?,
        bundle.math_mode,
        &outs,
        &one_case,
        S1MutCtx{
            .x_rot = x_rot,
            .w = w,
            .ms = ms,
            .ws = ws,
            .inds = inds,
            .w_sgu = w_sgu,
            .ws_sgu = ws_sgu,
            .y = y2.view,
        },
        S1MutCtx.dispatch,
    );
}

const S1_MUTANT_M3: harness.MutantExpectation = .{
    .patch = .{
        .name = "h4_s1_m3_routed_fma_scale",
        .site_class = .sign_or_scale,
        .needle = "acc0 = metal::fma(d0_0 + d1_0, ws0_cur, acc0);",
        .replacement = "acc0 = metal::fma(d0_0 + d1_0, -ws0_cur, acc0);",
    },
    .killed_outputs = &.{.{ .output_idx = 0, .min_kills = 64 }},
};

fn runHint4lDecodeGpuMutants(
    allocator: std.mem.Allocator,
    ctx: *qs.Context,
    arena: *qs.Arena,
    fast_hdr: []const u8,
    s1_rows: [3]table.DispatchRow,
    s2_rows: [3]table.DispatchRow,
) !void {
    const e: usize = 8;

    // 1. Stage-1 (`L79` M=1, `L95` M=2, `L35` M=3): 1 core-math mutant per compiled M-specialization
    const s1_cases = [_]harness.MutantExpectation{
        .{
            .patch = .{
                .name = "h4_s1_m1_routed_lut_shift",
                .site_class = .indexing,
                .needle = "constant float* row = TNX_HINT4_LUT_G16_F32 + (m4 << 4);",
                .replacement = "constant float* row = TNX_HINT4_LUT_G16_F32 + ((m4 ^ 1u) << 4);",
            },
            .killed_outputs = &.{.{ .output_idx = 0, .min_kills = 64 }},
        },
        .{
            .patch = .{
                .name = "h4_s1_m2_shared_fma_scale",
                .site_class = .sign_or_scale,
                .needle = "s_acc0 = metal::fma(d0, ws_s0, s_acc0);",
                .replacement = "s_acc0 = metal::fma(d0, -ws_s0, s_acc0);",
            },
            .killed_outputs = &.{.{ .output_idx = 0, .min_kills = 64 }},
        },
        S1_MUTANT_M3,
    };
    const s1_labels = [_][]const u8{ "L79_s1_m1", "L95_s1_m2", "L35_s1_m3" };

    for (0..3) |mi| {
        try runS1MutantForM(allocator, ctx, arena, fast_hdr, s1_rows[mi], @intCast(mi + 1), s1_labels[mi], s1_cases[mi]);
    }

    // 2. Stage-2 (`L80` M=1, `L96` M=2, `L36` M=3): 1 mutant per compiled M-specialization
    const s2_cases = [_]harness.MutantExpectation{
        .{
            .patch = .{
                .name = "h4_s2_m1_lut_shift",
                .site_class = .indexing,
                .needle = "const threadgroup float* row = lut_tg + (m4 << 4);",
                .replacement = "const threadgroup float* row = lut_tg + ((m4 ^ 1u) << 4);",
            },
            .killed_outputs = &.{.{ .output_idx = 0, .min_kills = 64 }},
        },
        .{
            .patch = .{
                .name = "h4_s2_m2_sigmoid_denom",
                .site_class = .rounding,
                .needle = "return 1.0f / (1.0f + metal::exp(-g_val));",
                .replacement = "return 1.0f / (2.0f + metal::exp(-g_val));",
            },
            .killed_outputs = &.{.{ .output_idx = 0, .min_kills = 64 }},
        },
        .{
            .patch = .{
                .name = "h4_s2_m3_score_weight",
                .site_class = .reduction,
                .needle = "tok_acc = metal::fma(expert_acc, w_score, tok_acc);",
                .replacement = "tok_acc = metal::fma(expert_acc, -w_score, tok_acc);",
            },
            .killed_outputs = &.{.{ .output_idx = 0, .min_kills = 64 }},
        },
    };
    const s2_labels = [_][]const u8{ "L80_s2_m1", "L96_s2_m2", "L36_s2_m3" };

    for (0..3) |mi| {
        const m: u32 = @intCast(mi + 1);
        const m_i: i32 = @intCast(m);
        const tp_i: i32 = @intCast(m * S2_TOPK);
        const tr_i: i32 = @intCast(m * (S2_TOPK + 1));
        try arena.reset();
        const act_rot = try arena.allocTensor(&.{ tr_i, S2_INTER }, .bfloat16);
        const w_dn = try arena.allocTensor(&.{ e, S2_K_OUT, S2_INTER / 2 }, .uint8);
        const ms_dn = try arena.allocTensor(&.{ e, S2_K_OUT, S2_NB }, .uint64);
        const ws_dn = try arena.allocTensor(&.{ e, S2_K_OUT, S2_NB }, .float32);
        const inds = try arena.allocTensor(&.{tp_i}, .uint32);
        const scores = try arena.allocTensor(&.{tp_i}, .bfloat16);
        const w_sdn = try arena.allocTensor(&.{ S2_K_OUT, S2_INTER }, .int8);
        const ws_sdn = try arena.allocTensor(&.{ S2_NB, S2_K_OUT }, .float32);
        const gate = try arena.allocTensor(&.{m_i}, .bfloat16);
        const out1 = try allocGuardedTensor(arena, &.{ m_i, S2_K_OUT }, .bfloat16, false);
        const out2 = try allocGuardedTensor(arena, &.{ m_i, S2_K_OUT }, .bfloat16, true);

        fillBf16(act_rot.hostSlice(u16).?, 0x2100 + m, 0.25);
        fillU8(w_dn.hostSlice(u8).?, 0x2200 + m);
        fillU64(ms_dn.hostSlice(u64).?, 0x2300 + m);
        fillF32(ws_dn.hostSlice(f32).?, 0x2400 + m, 0.01);
        fillRoutingInds(inds.hostSlice(u32).?, @intCast(e), 0x2500 + m);
        fillBf16(scores.hostSlice(u16).?, 0x2600 + m, 0.25);
        fillI8(w_sdn.hostSlice(i8).?, 0x2700 + m);
        fillF32(ws_sdn.hostSlice(f32).?, 0x2800 + m, 0.01);
        fillBf16(gate.hostSlice(u16).?, 0x2900 + m, 1.5);

        var v1 = try compileV1Stage2(allocator, ctx, s2_rows[mi], m, act_rot, w_dn, ms_dn, ws_dn, inds, scores, w_sdn, ws_sdn, gate, out1.view);
        defer v1.deinit(allocator);
        _ = try dispatchS2V1(ctx, &v1, act_rot, w_dn, ms_dn, ws_dn, inds, scores, w_sdn, ws_sdn, gate, out1.view, false);

        const S2MutCtx = struct {
            act_rot: qs.Tensor,
            w_dn: qs.Tensor,
            ms_dn: qs.Tensor,
            ws_dn: qs.Tensor,
            inds: qs.Tensor,
            scores: qs.Tensor,
            w_sdn: qs.Tensor,
            ws_sdn: qs.Tensor,
            gate: qs.Tensor,
            out: qs.Tensor,
            fn dispatch(c_ctx: *qs.Context, pso: qs.Pipeline, self: @This()) anyerror!void {
                var cb = try c_ctx.beginCommandBuffer(false);
                var enc = try cb.beginCompute();
                _ = try h4dec.encodeHint4lMoeDecodeS2WsumInlineSharedWithPso(&enc, pso, .{
                    .act_rot = self.act_rot,
                    .w_dn = self.w_dn,
                    .ms_dn = self.ms_dn,
                    .ws_dn = self.ws_dn,
                    .inds = self.inds,
                    .scores = self.scores,
                    .w_sdn = self.w_sdn,
                    .ws_sdn = self.ws_sdn,
                    .gate = self.gate,
                    .out = self.out,
                });
                enc.end();
                _ = try cb.commitAndWait();
            }
        };

        const outs = [_]harness.OutputPair{.{ .name = "out", .v1 = out1, .v2 = out2 }};
        const one_case = [_]harness.MutantExpectation{s2_cases[mi]};
        const bundle = try h4dec.stage2BundleForM(m);
        try harness.runGpuMutantSuite(
            S2MutCtx,
            allocator,
            ctx,
            s2_labels[mi],
            bundle.fn_name_z,
            bundle.msl_source.?,
            bundle.math_mode,
            &outs,
            &one_case,
            S2MutCtx{
                .act_rot = act_rot,
                .w_dn = w_dn,
                .ms_dn = ms_dn,
                .ws_dn = ws_dn,
                .inds = inds,
                .scores = scores,
                .w_sdn = w_sdn,
                .ws_sdn = ws_sdn,
                .gate = gate,
                .out = out2.view,
            },
            S2MutCtx.dispatch,
        );
    }
    std.debug.print("[HINT4L-DECODE-MUTANTS] PASS 6/6 core-math GPU mutants killed across L79/L95/L35/L80/L96/L36\n", .{});
}

fn verifySingleS1Row(
    allocator: std.mem.Allocator,
    ctx: *qs.Context,
    arena: *qs.Arena,
    fast_hdr: []const u8,
    row: table.DispatchRow,
    m: u32,
    run_timing: bool,
    speed_gate: *harness.SpeedGateTracker,
) !void {
    const m_i: i32 = @intCast(m);
    const tp_i: i32 = @intCast(m * S1_TOPK);
    const tr_i: i32 = @intCast(m * (S1_TOPK + 1));

    // Synthetic E=1 boundary check
    {
        try arena.reset();
        const e_min: i32 = @intCast(h4dec.HINT4L_DECODE_S1_DOMAIN.min_e);
        const x_rot = try arena.allocTensor(&.{ m_i, S1_K }, .bfloat16);
        const w = try arena.allocTensor(&.{ e_min, S1_N, S1_K / 2 }, .uint8);
        const ms = try arena.allocTensor(&.{ e_min, S1_N, S1_NB }, .uint64);
        const ws = try arena.allocTensor(&.{ e_min, S1_N, S1_NB }, .float32);
        const inds = try arena.allocTensor(&.{tp_i}, .uint32);
        const w_sgu = try arena.allocTensor(&.{ S1_N, S1_K }, .int8);
        const ws_sgu = try arena.allocTensor(&.{ S1_NB, S1_N }, .float32);
        const y1 = try allocGuardedTensor(arena, &.{ tr_i, S1_N }, .bfloat16, false);
        const y2 = try allocGuardedTensor(arena, &.{ tr_i, S1_N }, .bfloat16, true);

        fillBf16(x_rot.hostSlice(u16).?, 0x3100 + m, 0.25);
        fillU8(w.hostSlice(u8).?, 0x3200 + m);
        fillU64(ms.hostSlice(u64).?, 0x3300 + m);
        fillF32(ws.hostSlice(f32).?, 0x3400 + m, 0.01);
        @memset(inds.hostSlice(u32).?, 0);
        fillI8(w_sgu.hostSlice(i8).?, 0x3600 + m);
        fillF32(ws_sgu.hostSlice(f32).?, 0x3700 + m, 0.01);

        var v1 = try compileV1Stage1(allocator, ctx, row, fast_hdr, m, x_rot, w, ms, ws, inds, w_sgu, ws_sgu, y1.view);
        defer v1.deinit(allocator);
        _ = try dispatchS1V1(ctx, &v1, m, x_rot, w, ms, ws, inds, w_sgu, ws_sgu, y1.view, false);
        _ = try dispatchS1V2(ctx, x_rot, w, ms, ws, inds, w_sgu, ws_sgu, y2.view, false);
        const outs = [_]harness.OutputPair{.{ .name = "y_s1_syn", .v1 = y1, .v2 = y2 }};
        try harness.verifyAllOutputsExact(&outs, "h4_s1_syn");
    }

    // Full served E=256 parity + optional A/B/B/A (>= 60 ms warmup to lock GPU boost clocks after CPU fills)
    try arena.reset();
    const e_full: i32 = @intCast(h4dec.HINT4L_DECODE_S1_DOMAIN.max_e);
    const x_rot = try arena.allocTensor(&.{ m_i, S1_K }, .bfloat16);
    const w = try arena.allocTensor(&.{ e_full, S1_N, S1_K / 2 }, .uint8);
    const ms = try arena.allocTensor(&.{ e_full, S1_N, S1_NB }, .uint64);
    const ws = try arena.allocTensor(&.{ e_full, S1_N, S1_NB }, .float32);
    const inds = try arena.allocTensor(&.{tp_i}, .uint32);
    const w_sgu = try arena.allocTensor(&.{ S1_N, S1_K }, .int8);
    const ws_sgu = try arena.allocTensor(&.{ S1_NB, S1_N }, .float32);
    const y1 = try allocGuardedTensor(arena, &.{ tr_i, S1_N }, .bfloat16, false);
    const y2 = try allocGuardedTensor(arena, &.{ tr_i, S1_N }, .bfloat16, true);

    fillBf16(x_rot.hostSlice(u16).?, 0x4100 + m, 0.25);
    fillU8(w.hostSlice(u8).?, 0x4200 + m);
    fillU64(ms.hostSlice(u64).?, 0x4300 + m);
    fillF32(ws.hostSlice(f32).?, 0x4400 + m, 0.01);
    fillRoutingInds(inds.hostSlice(u32).?, @intCast(e_full), 0x4500 + m);
    fillI8(w_sgu.hostSlice(i8).?, 0x4600 + m);
    fillF32(ws_sgu.hostSlice(f32).?, 0x4700 + m, 0.01);

    var v1 = try compileV1Stage1(allocator, ctx, row, fast_hdr, m, x_rot, w, ms, ws, inds, w_sgu, ws_sgu, y1.view);
    defer v1.deinit(allocator);
    _ = try dispatchS1V1(ctx, &v1, m, x_rot, w, ms, ws, inds, w_sgu, ws_sgu, y1.view, false);
    const r2 = try dispatchS1V2(ctx, x_rot, w, ms, ws, inds, w_sgu, ws_sgu, y2.view, false);
    try std.testing.expectEqualStrings(row.v2_graph.?, r2.res.graph_name);

    const outs = [_]harness.OutputPair{.{ .name = "y_s1_rec", .v1 = y1, .v2 = y2 }};
    try harness.verifyAllOutputsExact(&outs, "h4_s1_rec");

    if (run_timing) {
        var warm_us: f64 = 0.0;
        var warm_n: usize = 0;
        while (warm_us < 60_000.0 or warm_n < ABBA_WARMUP) : (warm_n += 1) {
            warm_us += try dispatchS1V1(ctx, &v1, m, x_rot, w, ms, ws, inds, w_sgu, ws_sgu, y1.view, true);
            warm_us += (try dispatchS1V2(ctx, x_rot, w, ms, ws, inds, w_sgu, ws_sgu, y2.view, true)).us;
        }
        var t_v1: [ABBA_CALLS_PER_ARM]f64 = undefined;
        var t_v2: [ABBA_CALLS_PER_ARM]f64 = undefined;
        var idx_s: usize = 0;
        for (0..ABBA_ROUNDS) |_| {
            for (0..ABBA_ITERS_PER_ROUND) |_| {
                t_v1[idx_s] = try dispatchS1V1(ctx, &v1, m, x_rot, w, ms, ws, inds, w_sgu, ws_sgu, y1.view, true);
                t_v2[idx_s] = (try dispatchS1V2(ctx, x_rot, w, ms, ws, inds, w_sgu, ws_sgu, y2.view, true)).us;
                idx_s += 1;
            }
            for (0..ABBA_ITERS_PER_ROUND) |_| {
                t_v2[idx_s] = (try dispatchS1V2(ctx, x_rot, w, ms, ws, inds, w_sgu, ws_sgu, y2.view, true)).us;
                t_v1[idx_s] = try dispatchS1V1(ctx, &v1, m, x_rot, w, ms, ws, inds, w_sgu, ws_sgu, y1.view, true);
                idx_s += 1;
            }
        }
        const med1 = medianUs(&t_v1);
        const med2 = medianUs(&t_v2);
        const calls: f64 = @floatFromInt(row.p01_cnt + row.short_cnt);
        std.debug.print(
            "    [H4DEC-SHAPE] L{d} M={d} E={d} calls={d} | v1={d:.2}us v2={d:.2}us ratio={d:.3}x (0-ULP)\n",
            .{ row.record_line, m, e_full, row.p01_cnt + row.short_cnt, med1, med2, med1 / med2 },
        );
        _ = speed_gate.recordRow(row.record_line, row.base_name, row.v2_graph.?, med1, med2, calls);
    }
}

/// Focused L35 (`M=3` Stage-1) parity + mutant + optional A/B/B/A entry for PR #12 combined gate.
pub fn runL35OnlyVerification(run_timing: bool, external_speed_gate: ?*harness.SpeedGateTracker) !void {
    const allocator = std.testing.allocator;
    var ctx = try qs.Context.init(allocator);
    defer ctx.deinit();
    var arena = try ctx.createArena(512 * 1024 * 1024);
    defer arena.deinit();

    const fast_hdr = try extractV1H4lFastHeader(allocator);
    defer allocator.free(fast_hdr);

    var l35_opt: ?table.DispatchRow = null;
    for (table.ROWS) |r| {
        if (r.family != .hint4l_moe_decode) continue;
        const hd = r.hint4l_decode orelse continue;
        if (hd.kind == .s1_shared_fast and hd.m_tok == 3) {
            l35_opt = r;
            break;
        }
    }
    const l35 = l35_opt orelse return error.MissingS1M3Row;
    var local_gate: harness.SpeedGateTracker = .{};
    const gate = external_speed_gate orelse &local_gate;
    try verifySingleS1Row(allocator, &ctx, &arena, fast_hdr, l35, 3, run_timing, gate);
    try runS1MutantForM(allocator, &ctx, &arena, fast_hdr, l35, 3, "L35_s1_m3", S1_MUTANT_M3);
    if (run_timing and external_speed_gate == null) {
        try local_gate.finish(1, "PR12-L35");
    }
}

// ── Main Per-Row Verification & 1-Process A/B/B/A Entry ─────────────────────

pub fn runHint4lDecodePerRowVerification(run_timing: bool) !void {
    const allocator = std.testing.allocator;
    var ctx = try qs.Context.init(allocator);
    defer ctx.deinit();
    // 512 MiB arena covers full E=256 HINT4L-G16 Stage-1 (~283 MiB) and Stage-2 (~142 MiB) with headroom.
    var arena = try ctx.createArena(512 * 1024 * 1024);
    defer arena.deinit();

    const fast_hdr = try extractV1H4lFastHeader(allocator);
    defer allocator.free(fast_hdr);

    var s1_rows_opt: [3]?table.DispatchRow = .{ null, null, null };
    var s2_rows_opt: [3]?table.DispatchRow = .{ null, null, null };
    for (table.ROWS) |r| {
        if (r.family != .hint4l_moe_decode) continue;
        if (r.v2_graph == null) continue;
        const hd = r.hint4l_decode orelse return error.MissingHint4lDecodeSpec;
        const idx: usize = hd.m_tok - 1;
        switch (hd.kind) {
            .s1_shared_fast => s1_rows_opt[idx] = r,
            .s2_wsum_inline_shared => s2_rows_opt[idx] = r,
        }
    }
    const s1_rows: [3]table.DispatchRow = .{
        s1_rows_opt[0] orelse return error.MissingS1M1Row,
        s1_rows_opt[1] orelse return error.MissingS1M2Row,
        s1_rows_opt[2] orelse return error.MissingS1M3Row,
    };
    const s2_rows: [3]table.DispatchRow = .{
        s2_rows_opt[0] orelse return error.MissingS2M1Row,
        s2_rows_opt[1] orelse return error.MissingS2M2Row,
        s2_rows_opt[2] orelse return error.MissingS2M3Row,
    };

    var speed_gate: harness.SpeedGateTracker = .{};

    // ── A. Stage-1 Rows: L79 (M=1), L95 (M=2), L35 (M=3) at full E=256 + min E=1 ─
    for (s1_rows, 0..) |row, mi| {
        try verifySingleS1Row(allocator, &ctx, &arena, fast_hdr, row, @intCast(mi + 1), run_timing, &speed_gate);
    }

    // ── B. Stage-2 Rows: L80 (M=1), L96 (M=2), L36 (M=3) at full E=256 + edge gates ─
    for (s2_rows, 0..) |row, mi| {
        const m: u32 = @intCast(mi + 1);
        const m_i: i32 = @intCast(m);
        const tp_i: i32 = @intCast(m * S2_TOPK);
        const tr_i: i32 = @intCast(m * (S2_TOPK + 1));

        // Synthetic E=1 + extreme gate logits & negative/zero scores
        {
            try arena.reset();
            const e_min: i32 = @intCast(h4dec.HINT4L_DECODE_S2_DOMAIN.min_e);
            const act_rot = try arena.allocTensor(&.{ tr_i, S2_INTER }, .bfloat16);
            const w_dn = try arena.allocTensor(&.{ e_min, S2_K_OUT, S2_INTER / 2 }, .uint8);
            const ms_dn = try arena.allocTensor(&.{ e_min, S2_K_OUT, S2_NB }, .uint64);
            const ws_dn = try arena.allocTensor(&.{ e_min, S2_K_OUT, S2_NB }, .float32);
            const inds = try arena.allocTensor(&.{tp_i}, .uint32);
            const scores = try arena.allocTensor(&.{tp_i}, .bfloat16);
            const w_sdn = try arena.allocTensor(&.{ S2_K_OUT, S2_INTER }, .int8);
            const ws_sdn = try arena.allocTensor(&.{ S2_NB, S2_K_OUT }, .float32);
            const gate = try arena.allocTensor(&.{m_i}, .bfloat16);
            const out1 = try allocGuardedTensor(&arena, &.{ m_i, S2_K_OUT }, .bfloat16, false);
            const out2 = try allocGuardedTensor(&arena, &.{ m_i, S2_K_OUT }, .bfloat16, true);

            fillBf16(act_rot.hostSlice(u16).?, 0x5100 + m, 0.25);
            fillU8(w_dn.hostSlice(u8).?, 0x5200 + m);
            fillU64(ms_dn.hostSlice(u64).?, 0x5300 + m);
            fillF32(ws_dn.hostSlice(f32).?, 0x5400 + m, 0.01);
            @memset(inds.hostSlice(u32).?, 0);
            fillBf16(scores.hostSlice(u16).?, 0x5600 + m, 0.5);
            scores.hostSlice(u16).?[0] = 0; // zero score edge case
            fillI8(w_sdn.hostSlice(i8).?, 0x5700 + m);
            fillF32(ws_sdn.hostSlice(f32).?, 0x5800 + m, 0.01);
            for (gate.hostSlice(u16).?, 0..) |*g, gi| {
                const gv: f32 = switch (gi % 3) {
                    0 => -12.0,
                    1 => 0.0,
                    else => 12.0,
                };
                g.* = f32ToBf16Bits(gv);
            }

            var v1 = try compileV1Stage2(allocator, &ctx, row, m, act_rot, w_dn, ms_dn, ws_dn, inds, scores, w_sdn, ws_sdn, gate, out1.view);
            defer v1.deinit(allocator);
            _ = try dispatchS2V1(&ctx, &v1, act_rot, w_dn, ms_dn, ws_dn, inds, scores, w_sdn, ws_sdn, gate, out1.view, false);
            _ = try dispatchS2V2(&ctx, act_rot, w_dn, ms_dn, ws_dn, inds, scores, w_sdn, ws_sdn, gate, out2.view, false);
            const outs = [_]harness.OutputPair{.{ .name = "out_s2_syn", .v1 = out1, .v2 = out2 }};
            try harness.verifyAllOutputsExact(&outs, "h4_s2_syn");
        }

        // Full served E=256 parity + optional A/B/B/A
        try arena.reset();
        const e_full: i32 = @intCast(h4dec.HINT4L_DECODE_S2_DOMAIN.max_e);
        const act_rot = try arena.allocTensor(&.{ tr_i, S2_INTER }, .bfloat16);
        const w_dn = try arena.allocTensor(&.{ e_full, S2_K_OUT, S2_INTER / 2 }, .uint8);
        const ms_dn = try arena.allocTensor(&.{ e_full, S2_K_OUT, S2_NB }, .uint64);
        const ws_dn = try arena.allocTensor(&.{ e_full, S2_K_OUT, S2_NB }, .float32);
        const inds = try arena.allocTensor(&.{tp_i}, .uint32);
        const scores = try arena.allocTensor(&.{tp_i}, .bfloat16);
        const w_sdn = try arena.allocTensor(&.{ S2_K_OUT, S2_INTER }, .int8);
        const ws_sdn = try arena.allocTensor(&.{ S2_NB, S2_K_OUT }, .float32);
        const gate = try arena.allocTensor(&.{m_i}, .bfloat16);
        const out1 = try allocGuardedTensor(&arena, &.{ m_i, S2_K_OUT }, .bfloat16, false);
        const out2 = try allocGuardedTensor(&arena, &.{ m_i, S2_K_OUT }, .bfloat16, true);

        fillBf16(act_rot.hostSlice(u16).?, 0x6100 + m, 0.25);
        fillU8(w_dn.hostSlice(u8).?, 0x6200 + m);
        fillU64(ms_dn.hostSlice(u64).?, 0x6300 + m);
        fillF32(ws_dn.hostSlice(f32).?, 0x6400 + m, 0.01);
        fillRoutingInds(inds.hostSlice(u32).?, @intCast(e_full), 0x6500 + m);
        fillBf16(scores.hostSlice(u16).?, 0x6600 + m, 0.25);
        fillI8(w_sdn.hostSlice(i8).?, 0x6700 + m);
        fillF32(ws_sdn.hostSlice(f32).?, 0x6800 + m, 0.01);
        fillBf16(gate.hostSlice(u16).?, 0x6900 + m, 1.5);

        var v1 = try compileV1Stage2(allocator, &ctx, row, m, act_rot, w_dn, ms_dn, ws_dn, inds, scores, w_sdn, ws_sdn, gate, out1.view);
        defer v1.deinit(allocator);
        _ = try dispatchS2V1(&ctx, &v1, act_rot, w_dn, ms_dn, ws_dn, inds, scores, w_sdn, ws_sdn, gate, out1.view, false);
        const r2 = try dispatchS2V2(&ctx, act_rot, w_dn, ms_dn, ws_dn, inds, scores, w_sdn, ws_sdn, gate, out2.view, false);
        try std.testing.expectEqualStrings(row.v2_graph.?, r2.res.graph_name);

        const outs = [_]harness.OutputPair{.{ .name = "out_s2_rec", .v1 = out1, .v2 = out2 }};
        try harness.verifyAllOutputsExact(&outs, "h4_s2_rec");

        if (run_timing) {
            var warm_us: f64 = 0.0;
            var warm_n: usize = 0;
            while (warm_us < 60_000.0 or warm_n < ABBA_WARMUP) : (warm_n += 1) {
                warm_us += try dispatchS2V1(&ctx, &v1, act_rot, w_dn, ms_dn, ws_dn, inds, scores, w_sdn, ws_sdn, gate, out1.view, true);
                warm_us += (try dispatchS2V2(&ctx, act_rot, w_dn, ms_dn, ws_dn, inds, scores, w_sdn, ws_sdn, gate, out2.view, true)).us;
            }
            var t_v1: [ABBA_CALLS_PER_ARM]f64 = undefined;
            var t_v2: [ABBA_CALLS_PER_ARM]f64 = undefined;
            var idx_s: usize = 0;
            for (0..ABBA_ROUNDS) |_| {
                for (0..ABBA_ITERS_PER_ROUND) |_| {
                    t_v1[idx_s] = try dispatchS2V1(&ctx, &v1, act_rot, w_dn, ms_dn, ws_dn, inds, scores, w_sdn, ws_sdn, gate, out1.view, true);
                    t_v2[idx_s] = (try dispatchS2V2(&ctx, act_rot, w_dn, ms_dn, ws_dn, inds, scores, w_sdn, ws_sdn, gate, out2.view, true)).us;
                    idx_s += 1;
                }
                for (0..ABBA_ITERS_PER_ROUND) |_| {
                    t_v2[idx_s] = (try dispatchS2V2(&ctx, act_rot, w_dn, ms_dn, ws_dn, inds, scores, w_sdn, ws_sdn, gate, out2.view, true)).us;
                    t_v1[idx_s] = try dispatchS2V1(&ctx, &v1, act_rot, w_dn, ms_dn, ws_dn, inds, scores, w_sdn, ws_sdn, gate, out1.view, true);
                    idx_s += 1;
                }
            }
            const med1 = medianUs(&t_v1);
            const med2 = medianUs(&t_v2);
            const calls: f64 = @floatFromInt(row.p01_cnt + row.short_cnt);
            std.debug.print(
                "    [H4DEC-SHAPE] L{d} M={d} E={d} calls={d} | v1={d:.2}us v2={d:.2}us ratio={d:.3}x (0-ULP)\n",
                .{ row.record_line, m, e_full, row.p01_cnt + row.short_cnt, med1, med2, med1 / med2 },
            );
            _ = speed_gate.recordRow(row.record_line, row.base_name, row.v2_graph.?, med1, med2, calls);
        }
    }

    // Core-math GPU mutants across all 6 graphs (6 mutants total).
    try runHint4lDecodeGpuMutants(allocator, &ctx, &arena, fast_hdr, s1_rows, s2_rows);

    if (run_timing) {
        try speed_gate.finish(6, "PR11-HINT4L-DECODE");
    } else {
        std.debug.print("[HINT4L-DECODE-PARITY] PASS 6/6 served rows (L79, L95, L35, L80, L96, L36), full E=256 + synthetic edges + 6/6 GPU mutants (0-ULP)\n", .{});
    }
}
