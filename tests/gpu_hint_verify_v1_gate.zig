// SPDX-License-Identifier: Apache-2.0
//! Served HINT8/HINT4L verify kernels against the frozen v1 texts in `tests/ref/v1` (0 ULP, every output):
//!   1. GDN verify, linear `TL = 2..8` and tree `TL = 3..8`, against `qwen4/epilogue.metal` `EPI_MODE 11`.
//!   2. QSA merge + gate, `M = 1..16`, against `attention/qsa.metal` `QSA_KERNEL 8` then
//!      `qwen4/epilogue.metal` `EPI_MODE 2` (rotated output), or stock MLX's BF16 multiply (oQ4e output).
//!   3. Attention prep, `S = 1..8` and 32, against `qwen4/epilogue.metal` `EPI_MODE 8`.
//!
//! The v1 arm gets no header from `groups/`: `epilogue.metal` brings its own SplitMix64 sign.
//!
//! One sum has no v1 reference. v1 added the GDN gate inputs `a` and `b` in a different order for each row
//! count. qwen4#161 replaced that by one order for all row counts, a balanced tree over 128 parts of 16
//! products, so that drafting cannot change the text. `hostGateInputs` computes that sum on the CPU, and v1
//! runs in its `FUSE_AB 0` form, which takes `a` and `b` as inputs.

const std = @import("std");
const qs = @import("quicksilver");
const qmlx = @import("quickmlx");
const catalog = @import("quickgroup_catalog");
const gdn = @import("turbonax_gdn");
const qsa = @import("turbonax_qsa");
const harness = @import("gpu_gate_harness.zig");

const v1_epilogue_src = @embedFile("ref/v1/qwen4/epilogue.metal");
const v1_qsa_src = @embedFile("ref/v1/attention/qsa.metal");

const f32ToBf16Bits = harness.f32ToBf16Bits;
const bf16BitsToF32 = harness.bf16BitsToF32;
const Template = qmlx.custom_kernel.TemplateBinding;

const EPS: f32 = 1e-6;
const EPS_BITS: i32 = @bitCast(EPS);

/// `canceling` inputs make each long sum nearly zero, so its rounding errors, and with them its order,
/// decide the result. With `random` inputs the rounding to BF16 hides almost every wrong order.
const Fill = enum { random, canceling };

fn fillBf16(dst: []u16, seed: u64, mag: f32) void {
    var prng = std.Random.DefaultPrng.init(seed);
    const rand = prng.random();
    for (dst) |*v| v.* = f32ToBf16Bits((rand.float(f32) * 2.0 - 1.0) * mag);
}

/// Makes the second half of each `len`-element block the mirror image of the first half.
fn mirrorBlocks(data: []u16, len: usize, negate: bool) void {
    var start: usize = 0;
    while (start < data.len) : (start += len) {
        const block = data[start..][0..len];
        for (0..len / 2) |i| block[len - 1 - i] = if (negate) block[i] ^ 0x8000 else block[i];
    }
}

fn view(base: qs.Tensor, byte_off: usize, shape: []const i32) !qs.Tensor {
    const host: ?[*]u8 = if (base.hostPtr()) |p| @as([*]u8, @ptrCast(p)) + byte_off else null;
    var v = try qs.Tensor.initContiguous(base.mtlBuf(), base.byteOffset() + byte_off, host, shape, base.dtype);
    v.owner = base.owner;
    return v;
}

const V1Kernel = struct {
    gen: qmlx.custom_kernel.GeneratedKernel,
    pso: qs.Pipeline,

    fn init(
        allocator: std.mem.Allocator,
        ctx: *qs.Context,
        desc: qmlx.custom_kernel.KernelDesc,
        ins: []const qs.Tensor,
        outs: []const qs.Tensor,
        templates: []const Template,
    ) !V1Kernel {
        var gen = try qmlx.custom_kernel.generateSource(allocator, desc, ins, outs, templates);
        errdefer gen.deinit(allocator);
        return .{ .gen = gen, .pso = try harness.compileRuntimeMsl(ctx, gen.source, gen.fn_name_z, desc.math_mode) };
    }

    fn deinit(self: *V1Kernel, allocator: std.mem.Allocator) void {
        self.gen.deinit(allocator);
    }

    fn encode(
        self: *const V1Kernel,
        ctx: *qs.Context,
        enc: *qs.Encoder,
        ins: []const qs.Tensor,
        outs: []const qs.Tensor,
        grid_threads: [3]u32,
        tg: [3]u32,
    ) !void {
        try qmlx.custom_kernel.dispatchPsoRw(ctx.dev, &ctx.pipelines, enc, self.pso, self.gen.shape_infos, ins, outs, grid_threads, tg, null);
    }
};

// ── 1. GDN verify ───────────────────────────────────────────────────────────

const HEADS_KV = 16;
const HEADS_V = 32;
const HEAD = 128;
const CONV_DIM = 8192;
const QKVZ = 12288;
const X_DIM = 2048;
const ROW = HEADS_V * HEAD;

const Topology = enum { linear, wide, deep, star };

/// `parents[6 * TL]`: the parent of each row, its 4 conv taps, and a flag on each row a later branch returns to.
fn fillParents(dst: []i32, tl: usize, topology: Topology) void {
    @memset(dst, 0);
    const wide = [8]i32{ -1, 0, 0, 1, 1, 2, 3, 2 };
    for (0..tl) |t| {
        const prev = @as(i32, @intCast(t)) - 1;
        dst[t] = switch (topology) {
            .linear => prev,
            .wide => wide[t],
            // The last two rows branch, so the state bank is read up to its last slot, `TL - 3`.
            .deep => if (t >= 2 and t + 2 >= tl) prev - 1 else prev,
            .star => @min(prev, 0),
        };
    }
    for (0..tl) |t| {
        var cur: i32 = @intCast(t);
        var history: i32 = 2;
        for (0..4) |back| {
            const tap = &dst[tl + t * 4 + 3 - back];
            if (cur >= 0) {
                tap.* = 3 + cur;
                cur = dst[@intCast(cur)];
            } else {
                tap.* = history;
                history -= 1;
            }
        }
        if (t > 0 and dst[t] != @as(i32, @intCast(t)) - 1) dst[5 * tl + @as(usize, @intCast(dst[t]))] = 1;
    }
}

/// `x [TL, 2048] @ w_ab [2048, 64]`, rounded to BF16: columns 0..31 are `a`, 32..63 are `b`.
fn hostGateInputs(x: []const u16, w_ab: []const u16, a: []u16, b: []u16) void {
    for (0..x.len / X_DIM) |t| {
        for (0..2 * HEADS_V) |col| {
            var parts: [128]f32 = undefined;
            for (&parts, 0..) |*part, p| {
                part.* = 0.0;
                for (p * 16..(p + 1) * 16) |k| {
                    part.* = @mulAdd(f32, bf16BitsToF32(x[t * X_DIM + k]), bf16BitsToF32(w_ab[k * 2 * HEADS_V + col]), part.*);
                }
            }
            var n: usize = parts.len;
            while (n > 1) {
                n /= 2;
                for (0..n) |i| parts[i] = parts[2 * i] + parts[2 * i + 1];
            }
            const out = if (col < HEADS_V) a else b;
            out[t * HEADS_V + col % HEADS_V] = f32ToBf16Bits(parts[0]);
        }
    }
}

const GdnServed = struct {
    step: union(enum) {
        linear: gdn.StepSplit4VerifyLinearSpec,
        tree: gdn.StepSplit4VerifyTreeSpec,
    },
    gate: gdn.NormGateUnifiedRotSpec,

    /// qwen4's launch after prewarm: the step, then the norm gate with function constants.
    fn runPrewarmed(ctx: *qs.Context, step_pso: qs.Pipeline, s: GdnServed) anyerror!void {
        var cb = try ctx.beginCommandBuffer(false);
        var enc = try cb.beginCompute();
        _ = switch (s.step) {
            .linear => |spec| try gdn.encodeStepSplit4VerifyLinearWithPso(&enc, step_pso, spec),
            .tree => |spec| try gdn.encodeStepSplit4VerifyTreeWithPso(&enc, step_pso, spec),
        };
        enc.memoryBarrierBuffers();
        _ = try gdn.encodeNormGateUnifiedRotFc(ctx.dev, &ctx.pipelines, &enc, s.gate);
        enc.end();
        _ = try cb.commitAndWait();
    }

    /// qwen4's launch before prewarm.
    fn runCold(ctx: *qs.Context, s: GdnServed) !void {
        var cb = try ctx.beginCommandBuffer(false);
        var enc = try cb.beginCompute();
        _ = switch (s.step) {
            .linear => |spec| try gdn.encodeStepSplit4VerifyLinear2Disp(ctx.dev, &ctx.pipelines, &enc, .{
                .step = spec,
                .z_buf = s.gate.z_buf,
                .norm_w = s.gate.norm_w,
                .x_rot = s.gate.x_rot_out,
                .z_off = s.gate.z_off,
                .eps = s.gate.eps,
            }),
            .tree => |spec| try gdn.encodeStepSplit4VerifyTree2Disp(ctx.dev, &ctx.pipelines, &enc, .{
                .step = spec,
                .z_buf = s.gate.z_buf,
                .norm_w = s.gate.norm_w,
                .x_rot = s.gate.x_rot_out,
                .z_off = s.gate.z_off,
                .eps = s.gate.eps,
            }),
        };
        enc.end();
        _ = try cb.commitAndWait();
    }
};

const STATE_TRUNCATED: harness.MutantPatch = .{
    .name = "gdn_state_truncated_to_bf16",
    .site_class = .rounding,
    .needle = "const metal::vec<bfloat, 4> sr = metal::vec<bfloat, 4>(bfloat(st.x),",
    .replacement = "const metal::vec<bfloat, 4> sr = metal::vec<bfloat, 4>(bfloat(as_type<float>(as_type<uint>(st.x) & 0xFFFF0000u)),",
};

fn verifyGdn(allocator: std.mem.Allocator, ctx: *qs.Context, arena: *qs.Arena, tl: u32, topology: Topology, fill: Fill, with_mutants: bool) !void {
    try arena.reset();
    const tl_i: i32 = @intCast(tl);
    const seed = @as(u64, tl) * 1000 + @as(u64, @backingInt(topology)) * 100 + @as(u64, @backingInt(fill)) * 50;

    const qkvz = try arena.allocTensor(&.{ 1, tl_i, QKVZ }, .bfloat16);
    const x_in = try arena.allocTensor(&.{ 1, tl_i, X_DIM }, .bfloat16);
    const w_ab = try arena.allocTensor(&.{ X_DIM, 2 * HEADS_V }, .bfloat16);
    const a_in = try arena.allocTensor(&.{ 1, tl_i, HEADS_V }, .bfloat16);
    const b_in = try arena.allocTensor(&.{ 1, tl_i, HEADS_V }, .bfloat16);
    const conv_state = try arena.allocTensor(&.{ 1, 3, CONV_DIM }, .bfloat16);
    const state_in = try arena.allocTensor(&.{ 1, HEADS_V, HEAD, HEAD }, .bfloat16);
    const conv_w = try arena.allocTensor(&.{ CONV_DIM, 4 }, .bfloat16);
    const a_log = try arena.allocTensor(&.{HEADS_V}, .bfloat16);
    const dt_bias = try arena.allocTensor(&.{HEADS_V}, .bfloat16);
    const q_scale = try arena.allocTensor(&.{1}, .bfloat16);
    const k_scale = try arena.allocTensor(&.{1}, .bfloat16);
    const parents = try arena.allocTensor(&.{6 * tl_i}, .int32);
    const norm_w = try arena.allocTensor(&.{HEAD}, .bfloat16);

    const qkvz_s = qkvz.hostSlice(u16).?;
    const conv_state_s = conv_state.hostSlice(u16).?;
    const conv_w_s = conv_w.hostSlice(u16).?;
    fillBf16(qkvz_s, seed + 1, 0.7);
    fillBf16(x_in.hostSlice(u16).?, seed + 2, 0.5);
    fillBf16(w_ab.hostSlice(u16).?, seed + 3, 0.08);
    fillBf16(conv_state_s, seed + 4, 0.6);
    fillBf16(state_in.hostSlice(u16).?, seed + 5, 0.4);
    fillBf16(conv_w_s, seed + 6, 0.3);
    fillBf16(a_log.hostSlice(u16).?, seed + 7, 0.5);
    fillBf16(dt_bias.hostSlice(u16).?, seed + 8, 0.5);
    fillBf16(norm_w.hostSlice(u16).?, seed + 9, 1.0);
    // One head on each side of the softplus: `a + dt_bias > 20`, and `exp` too small to change 1.0.
    dt_bias.hostSlice(u16).?[3] = f32ToBf16Bits(25.0);
    dt_bias.hostSlice(u16).?[5] = f32ToBf16Bits(-40.0);
    q_scale.hostSlice(u16).?[0] = f32ToBf16Bits(1.0 / 128.0);
    k_scale.hostSlice(u16).?[0] = f32ToBf16Bits(0.08838835);
    fillParents(parents.hostSlice(i32).?, tl, topology);

    if (fill == .canceling) {
        mirrorBlocks(x_in.hostSlice(u16).?, X_DIM, true);
        const w = w_ab.hostSlice(u16).?;
        for (0..X_DIM / 2) |k| @memcpy(w[(X_DIM - 1 - k) * 2 * HEADS_V ..][0 .. 2 * HEADS_V], w[k * 2 * HEADS_V ..][0 .. 2 * HEADS_V]);
        // Mirrored Q and K against a negated mirror in the state; V is zero, so only rounding errors reach `y`.
        const v_off = 2 * HEADS_KV * HEAD;
        for (0..tl) |t| {
            const row = qkvz_s[t * QKVZ ..][0..CONV_DIM];
            mirrorBlocks(row, HEAD, false);
            @memset(row[v_off..], 0);
        }
        for (0..3) |r| {
            const row = conv_state_s[r * CONV_DIM ..][0..CONV_DIM];
            mirrorBlocks(row, HEAD, false);
            @memset(row[v_off..], 0);
        }
        for (0..CONV_DIM / HEAD) |h| {
            for (0..HEAD / 2) |d| {
                @memcpy(conv_w_s[(h * HEAD + HEAD - 1 - d) * 4 ..][0..4], conv_w_s[(h * HEAD + d) * 4 ..][0..4]);
            }
        }
        mirrorBlocks(state_in.hostSlice(u16).?, HEAD, true);
    }
    hostGateInputs(x_in.hostSlice(u16).?, w_ab.hostSlice(u16).?, a_in.hostSlice(u16).?, b_in.hostSlice(u16).?);

    const conv_before = try allocator.dupe(u16, conv_state_s);
    defer allocator.free(conv_before);
    const state_before = try allocator.dupe(u16, state_in.hostSlice(u16).?);
    defer allocator.free(state_before);

    const names = [_][]const u8{ "x_rot", "pk", "pv", "pg", "conv_in", "conv_out", "state_out" };
    const shapes = [_][]const i32{
        &.{ tl_i, ROW },             &.{ tl_i, HEADS_KV, HEAD }, &.{ tl_i, HEADS_V, HEAD },    &.{ tl_i, HEADS_V, 2 },
        &.{ 1, 3 + tl_i, CONV_DIM }, &.{ 1, 3, CONV_DIM },       &.{ 1, HEADS_V, HEAD, HEAD },
    };
    const dtypes = [_]qs.DType{ .bfloat16, .float32, .float32, .float32, .bfloat16, .bfloat16, .bfloat16 };
    const is_linear = topology == .linear;
    // A tree step commits nothing: v1 and the served kernel both leave out `conv_out` and `state_out`.
    const n_outs: usize = if (is_linear) 7 else 5;
    var pair_buf: [7]harness.OutputPair = undefined;
    var v1_out_buf: [7]qs.Tensor = undefined;
    for (0..n_outs) |i| {
        pair_buf[i] = .{
            .name = names[i],
            .v1 = try harness.allocGuardedTensor(arena, shapes[i], dtypes[i], false),
            .v2 = try harness.allocGuardedTensor(arena, shapes[i], dtypes[i], true),
        };
        v1_out_buf[i] = pair_buf[i].v1.view;
    }
    const pairs = pair_buf[0..n_outs];

    const v1_ins = [_]qs.Tensor{
        qkvz,    a_in,                       b_in,                       conv_state, state_in, conv_w, a_log,
        dt_bias, try view(q_scale, 0, &.{}), try view(k_scale, 0, &.{}), parents,    qkvz,     norm_w,
    };
    var v1 = try V1Kernel.init(allocator, ctx, .{
        .name = if (is_linear) "tnx_gdn_verify_1disp_strided_final" else "tnx_gdn_verify_1disp_strided",
        .input_names = &.{ "qkv", "a_in", "b_in", "conv_state", "state_in", "conv_w", "A_log", "dt_bias", "q_scale", "k_scale", "parents", "z_buf", "norm_w" },
        .output_names = names[0..n_outs],
        .source = v1_epilogue_src,
        .header = if (is_linear)
            "#define EPI_MODE 11\n#define FUSE_AB 0\n#define STATE_OUT 2\n"
        else
            "#define EPI_MODE 11\n#define FUSE_AB 0\n#define STATE_OUT 0\n",
        .atomic_outputs = false,
        // The recording ran the `FUSE_AB 1` form of the same text.
        .math_mode = try harness.servedMathModeForKernelName("tnx_gdn_verify_1disp_fused_ab"),
    }, &v1_ins, v1_out_buf[0..n_outs], &.{
        .{ .name = "T", .value = .{ .dtype = .bfloat16 } },
        .{ .name = "StT", .value = .{ .dtype = .bfloat16 } },
        .{ .name = "GT", .value = .{ .dtype = .float32 } },
        .{ .name = "NT", .value = .{ .dtype = .bfloat16 } },
        .{ .name = "ROT_T", .value = .{ .dtype = .bfloat16 } },
        .{ .name = "HK", .value = .{ .int = HEADS_KV } },
        .{ .name = "HV", .value = .{ .int = HEADS_V } },
        .{ .name = "DK", .value = .{ .int = HEAD } },
        .{ .name = "DV", .value = .{ .int = HEAD } },
        .{ .name = "C", .value = .{ .int = CONV_DIM } },
        .{ .name = "TL", .value = .{ .int = tl_i } },
        .{ .name = "QS", .value = .{ .int = QKVZ } },
        .{ .name = "LINEAR", .value = .{ .int = @intFromBool(is_linear) } },
        .{ .name = "Z_OFF", .value = .{ .int = CONV_DIM } },
        .{ .name = "Z_STRIDE", .value = .{ .int = QKVZ } },
        .{ .name = "EPS_BITS", .value = .{ .int = EPS_BITS } },
        .{ .name = "ABS", .value = .{ .int = HEADS_V } },
        .{ .name = "AOFF", .value = .{ .int = 0 } },
        .{ .name = "BOFF", .value = .{ .int = 0 } },
    });
    defer v1.deinit(allocator);
    {
        var cb = try ctx.beginCommandBuffer(false);
        var enc = try cb.beginCompute();
        try v1.encode(ctx, &enc, &v1_ins, v1_out_buf[0..n_outs], .{ 32, 32 * HEADS_V / 2, 1 }, .{ 32, 32, 1 });
        enc.end();
        _ = try cb.commitAndWait();
    }

    const y_out = try arena.allocTensor(&.{ tl_i, HEADS_V, HEAD }, .bfloat16);
    const served: GdnServed = .{
        .step = if (is_linear) .{ .linear = .{
            .qkv = qkvz,
            .x_in = x_in,
            .w_ab = w_ab,
            .conv_state = conv_state,
            .state_in = state_in,
            .conv_w = conv_w,
            .a_log = a_log,
            .dt_bias = dt_bias,
            .q_scale = q_scale,
            .k_scale = k_scale,
            .y_out = y_out,
            .pk = pairs[1].v2.view,
            .pv = pairs[2].v2.view,
            .pg = pairs[3].v2.view,
            .conv_in = pairs[4].v2.view,
            .conv_out = pairs[5].v2.view,
            .state_out = pairs[6].v2.view,
        } } else .{ .tree = .{
            .qkv = qkvz,
            .x_in = x_in,
            .w_ab = w_ab,
            .conv_state = conv_state,
            .state_in = state_in,
            .conv_w = conv_w,
            .a_log = a_log,
            .dt_bias = dt_bias,
            .q_scale = q_scale,
            .k_scale = k_scale,
            .parents = parents,
            .y_out = y_out,
            .pk = pairs[1].v2.view,
            .pv = pairs[2].v2.view,
            .pg = pairs[3].v2.view,
            .conv_in = pairs[4].v2.view,
        } },
        .gate = .{ .y_in = y_out, .z_buf = qkvz, .norm_w = norm_w, .x_rot_out = pairs[0].v2.view, .z_off = CONV_DIM, .eps = EPS },
    };
    const bundle = if (is_linear) try gdn.gdn_unified.stepVerLinBundle(tl) else try gdn.gdn_unified.stepVerTreeBundle(tl);

    var label_buf: [64]u8 = undefined;
    const label = try std.fmt.bufPrint(&label_buf, "gdn_verify {t} tl{d} {t}", .{ topology, tl, fill });
    try GdnServed.runCold(ctx, served);
    try harness.verifyAllOutputsExact(pairs, label);
    for (pairs) |p| try p.v2.resetSentinel();
    try GdnServed.runPrewarmed(ctx, try ctx.pipelines.getOrCompileBundle(ctx.dev, bundle), served);
    try harness.verifyAllOutputsExact(pairs, label);
    try std.testing.expectEqualSlices(u16, conv_before, conv_state_s);
    try std.testing.expectEqualSlices(u16, state_before, state_in.hostSlice(u16).?);

    if (!with_mutants) return;
    const linear_mutants = [_]harness.MutantExpectation{
        .{ .patch = STATE_TRUNCATED, .killed_outputs = &.{ .{ .output_idx = 0 }, .{ .output_idx = 6 } }, .unchanged_outputs = &.{ 1, 2, 3, 4, 5 } },
        .{
            .patch = .{
                .name = "gdn_gate_inputs_added_in_line",
                .site_class = .reduction,
                .needle = "acc = (p0 + p1) + (p2 + p3);",
                .replacement = "acc = ((p0 + p1) + p2) + p3;",
            },
            .killed_outputs = &.{.{ .output_idx = 3 }},
            .unchanged_outputs = &.{ 1, 2, 4, 5 },
        },
    };
    const tree_mutants = [_]harness.MutantExpectation{
        .{ .patch = STATE_TRUNCATED, .killed_outputs = &.{.{ .output_idx = 0 }}, .unchanged_outputs = &.{ 1, 2, 3, 4 } },
        .{
            .patch = .{
                .name = "gdn_tree_parent_zero",
                .site_class = .indexing,
                .needle = "const int par = parents[t];",
                .replacement = "const int par = 0;",
            },
            .killed_outputs = &.{.{ .output_idx = 0 }},
            .unchanged_outputs = &.{ 1, 2, 3, 4 },
        },
    };
    try harness.runGpuMutantSuite(
        GdnServed,
        allocator,
        ctx,
        label,
        bundle.fn_name_z,
        bundle.msl_source.?,
        bundle.math_mode,
        pairs,
        if (is_linear) &linear_mutants else &tree_mutants,
        served,
        GdnServed.runPrewarmed,
    );
}

test "gpu-hint-verify-v1-parity: GDN verify linear TL=2..8 and tree TL=3..8 0-ULP vs v1 epilogue.metal" {
    const allocator = std.testing.allocator;
    var ctx = try qs.Context.init(allocator);
    defer ctx.deinit();
    var arena = try ctx.createArena(64 * 1024 * 1024);
    defer arena.deinit();

    for ([_]Fill{ .random, .canceling }) |fill| {
        for (2..9) |tl| try verifyGdn(allocator, &ctx, &arena, @intCast(tl), .linear, fill, tl == 4 and fill == .canceling);
        for (3..9) |tl| {
            for ([_]Topology{ .wide, .deep, .star }) |topology| {
                try verifyGdn(allocator, &ctx, &arena, @intCast(tl), topology, fill, tl == 8 and topology == .deep and fill == .random);
            }
        }
    }
}

// ── 2. QSA merge + gate ─────────────────────────────────────────────────────

const HQ = 16;
const HEAD_Q = 256;
const ATTN_ROW = HQ * HEAD_Q;

const StockMulArg = enum { a, b, out };
const STOCK_MUL_FN = "mlx_stock_mul_bf16";
const STOCK_MUL_MSL = catalog.metal_units.COMPILED_JIT_PREAMBLE_MSL ++
    \\[[kernel]] void mlx_stock_mul_bf16(
    \\    const device bfloat16_t* a [[buffer(0)]],
    \\    const device bfloat16_t* b [[buffer(1)]],
    \\    device bfloat16_t* out [[buffer(2)]],
    \\    uint i [[thread_position_in_grid]]) {
    \\    out[i] = Multiply()(a[i], b[i]);
    \\}
;
const StockMul = harness.RefLauncher(StockMulArg, void, &.{STOCK_MUL_FN}, .init(.{
    .a = .{ .slot = 0, .ro = true, .rank = 2, .dtype = .bfloat16, .metal_type = "bfloat16_t" },
    .b = .{ .slot = 1, .ro = true, .rank = 2, .dtype = .bfloat16, .metal_type = "bfloat16_t" },
    .out = .{ .slot = 2, .ro = false, .rank = 2, .dtype = .bfloat16, .metal_type = "bfloat16_t" },
}), harness.refShapeElems(StockMulArg));

const MergeServed = struct {
    spec: qsa.DecodeMergeGateSpec,

    fn run(ctx: *qs.Context, pso: qs.Pipeline, s: MergeServed) anyerror!void {
        var cb = try ctx.beginCommandBuffer(false);
        var enc = try cb.beginCompute();
        _ = try qsa.encodeDecodeMergeGateWithPso(&enc, pso, s.spec);
        enc.end();
        _ = try cb.commitAndWait();
    }
};

fn fillPartials(pacc: []f32, pml: []f32, ns: usize, fill: Fill, seed: u64) void {
    var prng = std.Random.DefaultPrng.init(seed);
    const rand = prng.random();
    const slots = pml.len / (ns * 2);
    for (0..slots) |slot| {
        const row = slot / HQ;
        const vals = pacc[slot * ns * HEAD_Q ..][0 .. ns * HEAD_Q];
        const max_len = pml[slot * ns * 2 ..][0 .. ns * 2];
        for (0..ns) |j| {
            // Empty parts: some in the middle, the 65th in every second row, and all of one head.
            const empty = (j % 7 == 3 and j < 32) or (j == 64 and (row % 2 == 1 or fill == .canceling)) or slot == slots - 3;
            max_len[j * 2] = if (empty) -std.math.inf(f32) else (rand.float(f32) * 2.0 - 1.0) * 3.0;
            max_len[j * 2 + 1] = if (empty) 0.0 else 0.25 + rand.float(f32) * 4.0;
            for (vals[j * HEAD_Q ..][0..HEAD_Q]) |*v| v.* = if (empty) 0.0 else (rand.float(f32) * 2.0 - 1.0) * 2.0;
        }
        if (fill == .canceling) {
            for (0..32) |j| {
                @memcpy(max_len[(63 - j) * 2 ..][0..2], max_len[j * 2 ..][0..2]);
                for (vals[(63 - j) * HEAD_Q ..][0..HEAD_Q], vals[j * HEAD_Q ..][0..HEAD_Q]) |*dst, src| dst.* = -src;
            }
        }
    }
}

fn verifyMergeGate(allocator: std.mem.Allocator, ctx: *qs.Context, arena: *qs.Arena, m: u32, ns: u32, fill: Fill, with_mutants: bool) !void {
    try arena.reset();
    const m_i: i32 = @intCast(m);
    const ns_i: i32 = @intCast(ns);
    const seed = @as(u64, m) * 1000 + ns * 10 + @backingInt(fill);
    // qwen4 reads the gate from the joined projection, or from Q's own when the pack has no joined one.
    const q_stride: u32 = if (m % 2 == 1) qsa.qsa_unified.JOINED_Q_STRIDE else qsa.qsa_unified.STANDALONE_Q_STRIDE;

    const pacc = try arena.allocTensor(&.{ m_i, HQ, ns_i, HEAD_Q }, .float32);
    const pml = try arena.allocTensor(&.{ m_i, HQ, ns_i, 2 }, .float32);
    const q_proj = try arena.allocTensor(&.{ m_i, @intCast(q_stride) }, .bfloat16);
    const gate_sig = try arena.allocTensor(&.{ m_i, ATTN_ROW }, .bfloat16);
    fillPartials(pacc.hostSlice(f32).?, pml.hostSlice(f32).?, ns, fill, seed);
    fillBf16(q_proj.hostSlice(u16).?, seed + 1, 2.5);
    for ([_]f32{ 0.0, 30.0, -30.0, 90.0, -90.0 }, 0..) |g, i| q_proj.hostSlice(u16).?[HEAD_Q + i] = f32ToBf16Bits(g);
    fillBf16(gate_sig.hostSlice(u16).?, seed + 2, 1.0);
    for (gate_sig.hostSlice(u16).?) |*g| g.* &= 0x7FFF;
    gate_sig.hostSlice(u16).?[0] = 0;
    gate_sig.hostSlice(u16).?[1] = f32ToBf16Bits(1.0);

    const merged = try arena.allocTensor(&.{ m_i, ATTN_ROW }, .bfloat16);
    const rot: harness.OutputPair = .{
        .name = "x_rot",
        .v1 = try harness.allocGuardedTensor(arena, &.{ m_i, ATTN_ROW }, .bfloat16, false),
        .v2 = try harness.allocGuardedTensor(arena, &.{ m_i, ATTN_ROW }, .bfloat16, true),
    };
    const plain: harness.OutputPair = .{
        .name = "out",
        .v1 = try harness.allocGuardedTensor(arena, &.{ m_i, ATTN_ROW }, .bfloat16, false),
        .v2 = try harness.allocGuardedTensor(arena, &.{ m_i, ATTN_ROW }, .bfloat16, true),
    };

    // v1 merged one row per launch.
    const RowRef = struct { merge_ins: [2]qs.Tensor, merged: [1]qs.Tensor, gate_ins: [2]qs.Tensor, rot: [1]qs.Tensor };
    var rows: [16]RowRef = undefined;
    for (rows[0..m], 0..) |*r, i| {
        const merged_row = try view(merged, i * ATTN_ROW * 2, &.{ 1, HQ, 1, HEAD_Q });
        r.* = .{
            .merge_ins = .{
                try view(pacc, i * HQ * ns * HEAD_Q * 4, &.{ HQ, ns_i, HEAD_Q }),
                try view(pml, i * HQ * ns * 2 * 4, &.{ HQ, ns_i, 2 }),
            },
            .merged = .{merged_row},
            .gate_ins = .{ merged_row, try view(q_proj, i * q_stride * 2, &.{ 1, @intCast(q_stride) }) },
            .rot = .{try view(rot.v1.view, i * ATTN_ROW * 2, &.{ 1, ATTN_ROW })},
        };
    }
    var merge = try V1Kernel.init(allocator, ctx, .{
        .name = "tnx_qsa_decode_merge",
        .input_names = &.{ "pacc", "pml" },
        .output_names = &.{"out"},
        .source = "#define QSA_KERNEL 8\n" ++ v1_qsa_src,
        .header = "#define QSA_HEADER_STD\n" ++ v1_qsa_src,
        .atomic_outputs = false,
        .math_mode = try harness.servedMathModeForBaseName("tnx_qsa_decode_merge"),
    }, &rows[0].merge_ins, &rows[0].merged, &.{
        .{ .name = "T", .value = .{ .dtype = .bfloat16 } },
        .{ .name = "NS", .value = .{ .int = ns_i } },
    });
    defer merge.deinit(allocator);
    var gate = try V1Kernel.init(allocator, ctx, .{
        .name = "tnx_attn_gate_mul_rot",
        .input_names = &.{ "attn_out", "q_proj" },
        .output_names = &.{"x_rot"},
        .source = v1_epilogue_src,
        .header = "#define EPI_MODE 2\n",
        .atomic_outputs = false,
        .math_mode = try harness.servedMathModeForBaseName("tnx_attn_gate_mul_rot"),
    }, &rows[0].gate_ins, &rows[0].rot, &.{
        .{ .name = "AT", .value = .{ .dtype = .bfloat16 } },
        .{ .name = "QT", .value = .{ .dtype = .bfloat16 } },
        .{ .name = "ROT_T", .value = .{ .dtype = .bfloat16 } },
        .{ .name = "H_COUNT", .value = .{ .int = HQ } },
        .{ .name = "Q_STRIDE", .value = .{ .int = @intCast(q_stride) } },
    });
    defer gate.deinit(allocator);
    const mul_pso = try harness.compileRuntimeMsl(ctx, STOCK_MUL_MSL, STOCK_MUL_FN, .mlx_stock);
    const mul_tensors: StockMul.Tensors = .init(.{ .a = merged, .b = gate_sig, .out = plain.v1.view });

    const rot_spec: qsa.DecodeMergeGateSpec = .{ .pacc = pacc, .pml = pml, .gate_in = q_proj, .x_rot = rot.v2.view, .epilogue = .fwht256_rot, .gate_mode = .raw_exact_exp };
    const plain_spec: qsa.DecodeMergeGateSpec = .{ .pacc = pacc, .pml = pml, .gate_in = gate_sig, .out = plain.v2.view, .epilogue = .bf16, .gate_mode = .pre_sigmoid_bf16 };
    {
        var cb = try ctx.beginCommandBuffer(false);
        var enc = try cb.beginCompute();
        for (rows[0..m]) |*r| {
            try merge.encode(ctx, &enc, &r.merge_ins, &r.merged, .{ HQ * 256, 1, 1 }, .{ 256, 1, 1 });
            enc.memoryBarrierBuffers();
            try gate.encode(ctx, &enc, &r.gate_ins, &r.rot, .{ HQ * 32, 1, 1 }, .{ 32, 1, 1 });
        }
        const ticket = try StockMul.ticketForTensors(mul_tensors, {});
        try enc.bindPipeline(ticket, mul_pso);
        try StockMul.bindTensors(&enc, mul_tensors);
        try enc.launchThreadgroups(ticket, .{ m * ATTN_ROW / 256, 1, 1 }, .{ 256, 1, 1 });

        _ = try qsa.encodeDecodeMergeGate(ctx.dev, &ctx.pipelines, &enc, rot_spec);
        _ = try qsa.encodeDecodeMergeGate(ctx.dev, &ctx.pipelines, &enc, plain_spec);
        enc.end();
        _ = try cb.commitAndWait();
    }
    var label_buf: [64]u8 = undefined;
    const label = try std.fmt.bufPrint(&label_buf, "merge_gate m{d} ns{d} {t}", .{ m, ns, fill });
    try harness.verifyAllOutputsExact(&.{ rot, plain }, label);

    if (!with_mutants) return;
    const order: harness.MutantExpectation = .{
        .patch = .{
            .name = "merge_parts_added_in_line",
            .site_class = .reduction,
            .needle = "QsSplitAttnRule::finish((a0 + a1) + (a2 + a3), denom)",
            .replacement = "QsSplitAttnRule::finish(((a0 + a1) + a2) + a3, denom)",
        },
        .killed_outputs = &.{.{ .output_idx = 0 }},
    };
    const truncated: harness.MutantExpectation = .{
        .patch = .{
            .name = "merge_truncated_to_bf16",
            .site_class = .rounding,
            .needle = "const bfloat attn_bf = bfloat(out_f32);",
            .replacement = "const bfloat attn_bf = bfloat(as_type<float>(as_type<uint>(out_f32) & 0xFFFF0000u));",
        },
        .killed_outputs = &.{.{ .output_idx = 0 }},
    };
    const gate_rounded: harness.MutantExpectation = .{
        .patch = .{
            .name = "gate_sigmoid_rounded_to_bf16",
            .site_class = .quantization,
            .needle = "const float sig = 1.0f / (1.0f + metal::exp(-float(gv)));",
            .replacement = "const float sig = float(bfloat(1.0f / (1.0f + metal::exp(-float(gv)))));",
        },
        .killed_outputs = &.{.{ .output_idx = 0 }},
    };
    const gate_ignored: harness.MutantExpectation = .{
        .patch = .{
            .name = "gate_ignored",
            .site_class = .sign_or_scale,
            .needle = "            return av * gv;",
            .replacement = "            return av;",
        },
        .killed_outputs = &.{.{ .output_idx = 0 }},
    };
    for (
        [_]harness.OutputPair{ rot, plain },
        [_]qsa.DecodeMergeGateSpec{ rot_spec, plain_spec },
        [_]u32{ q_stride, ATTN_ROW },
        [_][]const harness.MutantExpectation{ &.{ order, truncated, gate_rounded }, &.{ order, truncated, gate_ignored } },
    ) |pair, spec, stride, mutants| {
        const bundle = qsa.qsa_unified.MERGE_GATE_BUNDLES[@backingInt(spec.epilogue)];
        const fc = try qsa.qsa_unified.makeDecodeMergeGateFnConstants(stride, spec.gate_mode, ns);
        try harness.runGpuMutantSuiteWithFc(
            MergeServed,
            allocator,
            ctx,
            label,
            bundle.fn_name_z,
            bundle.msl_source.?,
            bundle.math_mode,
            &fc,
            &.{pair},
            mutants,
            .{ .spec = spec },
            MergeServed.run,
        );
    }
}

test "gpu-hint-verify-v1-parity: QSA merge + gate M=1..16 0-ULP vs v1 qsa.metal and epilogue.metal, stock MLX multiply" {
    const allocator = std.testing.allocator;
    var ctx = try qs.Context.init(allocator);
    defer ctx.deinit();
    var arena = try ctx.createArena(64 * 1024 * 1024);
    defer arena.deinit();

    for ([_]Fill{ .random, .canceling }) |fill| {
        for ([_]u32{ 64, 65 }) |ns| {
            for (1..17) |m| try verifyMergeGate(allocator, &ctx, &arena, @intCast(m), ns, fill, m == 3 and ns == 64 and fill == .canceling);
        }
    }
}

// ── 3. Attention prep ───────────────────────────────────────────────────────

fn verifyAttnPrep(allocator: std.mem.Allocator, ctx: *qs.Context, arena: *qs.Arena, s: u32, round: u64) !void {
    try arena.reset();
    const s_i: i32 = @intCast(s);
    const seed = @as(u64, s) * 1000 + round * 10;
    const kv_rows = 48;
    const kv_off = 9;

    const j_all = try arena.allocTensor(&.{ s_i, 9856 }, .bfloat16);
    const qw = try arena.allocTensor(&.{HEAD_Q}, .bfloat16);
    const kw = try arena.allocTensor(&.{HEAD_Q}, .bfloat16);
    const iqw = try arena.allocTensor(&.{128}, .bfloat16);
    const angles = try arena.allocTensor(&.{ s_i, 64 }, .float32);
    fillBf16(j_all.hostSlice(u16).?, seed + 1, 1.2);
    fillBf16(qw.hostSlice(u16).?, seed + 2, 1.0);
    fillBf16(kw.hostSlice(u16).?, seed + 3, 1.0);
    fillBf16(iqw.hostSlice(u16).?, seed + 4, 1.0);
    for (0..s) |r| {
        const pos: f64 = @floatFromInt(1024 + round * 7 + r);
        for (0..32) |i| {
            const angle = pos * std.math.pow(f64, 1_000_000.0, -@as(f64, @floatFromInt(2 * i)) / 64.0);
            angles.hostSlice(f32).?[r * 64 + i] = @floatCast(@cos(angle));
            angles.hostSlice(f32).?[r * 64 + 32 + i] = @floatCast(@sin(angle));
        }
    }

    const kv_shape = [_]i32{ 1, 2, kv_rows, HEAD_Q };
    const names = [_][]const u8{ "oq", "ok_raw", "oq_idx", "kv_k", "kv_v" };
    const shapes = [_][]const i32{ &.{ 1, HQ, s_i, HEAD_Q }, &.{ 1, s_i, 128 }, &.{ 1, 4, s_i, 128 }, &kv_shape, &kv_shape };
    var pairs: [5]harness.OutputPair = undefined;
    for (&pairs, names, shapes) |*p, name, shape| p.* = .{
        .name = name,
        .v1 = try harness.allocGuardedTensor(arena, shape, .bfloat16, false),
        .v2 = try harness.allocGuardedTensor(arena, shape, .bfloat16, true),
    };
    const v1_k = try arena.allocTensor(&.{ 1, 2, s_i, HEAD_Q }, .bfloat16);
    const v1_v = try arena.allocTensor(&.{ 1, 2, s_i, HEAD_Q }, .bfloat16);

    const v1_ins = [_]qs.Tensor{ j_all, qw, kw, angles, iqw };
    const v1_outs = [_]qs.Tensor{ pairs[0].v1.view, v1_k, v1_v, pairs[1].v1.view, pairs[2].v1.view };
    var v1 = try V1Kernel.init(allocator, ctx, .{
        .name = "tnx_attn_prep_from_joined_kraw_idxq",
        .input_names = &.{ "j_all", "qw", "kw", "angles", "iqw" },
        .output_names = &.{ "oq", "ok", "ov", "ok_raw", "oq_idx" },
        .source = v1_epilogue_src,
        .header = "#define EPI_MODE 8\n#define TNX_WITH_KRAW 1\n#define TNX_WITH_IDX_Q 1\n",
        .atomic_outputs = false,
        .math_mode = try harness.servedMathModeForBaseName("tnx_attn_prep_from_joined_kraw_idxq"),
    }, &v1_ins, &v1_outs, &.{
        .{ .name = "T", .value = .{ .dtype = .bfloat16 } },
        .{ .name = "QT", .value = .{ .dtype = .bfloat16 } },
        .{ .name = "KT", .value = .{ .dtype = .bfloat16 } },
        .{ .name = "IQT", .value = .{ .dtype = .bfloat16 } },
        .{ .name = "HQ", .value = .{ .int = HQ } },
        .{ .name = "HK", .value = .{ .int = 2 } },
        .{ .name = "RD", .value = .{ .int = 64 } },
        .{ .name = "J_STRIDE", .value = .{ .int = 9856 } },
        .{ .name = "V_OFF", .value = .{ .int = 8704 } },
        .{ .name = "KRAW_OFF", .value = .{ .int = 9728 } },
        .{ .name = "IDX_HD", .value = .{ .int = 128 } },
        .{ .name = "EPS_BITS", .value = .{ .int = EPS_BITS } },
        .{ .name = "IDXQ_OFF", .value = .{ .int = 9216 } },
        .{ .name = "N_IDX", .value = .{ .int = 4 } },
    });
    defer v1.deinit(allocator);
    {
        var cb = try ctx.beginCommandBuffer(false);
        var enc = try cb.beginCompute();
        try v1.encode(ctx, &enc, &v1_ins, &v1_outs, .{ 25 * s * 64, 1, 1 }, .{ 64, 1, 1 });
        enc.end();
        _ = try cb.commitAndWait();
    }

    // v1 wrote K and V to their own tensors and copied them into the cache; the served kernel writes the cache.
    var written: [2 * kv_rows * HEAD_Q]bool = @splat(false);
    for (0..2) |h| {
        const at = (h * kv_rows + kv_off) * HEAD_Q;
        const n = s * HEAD_Q;
        @memset(written[at..][0..n], true);
        @memcpy(pairs[3].v1.view.hostSlice(u16).?[at..][0..n], v1_k.hostSlice(u16).?[h * n ..][0..n]);
        @memcpy(pairs[4].v1.view.hostSlice(u16).?[at..][0..n], v1_v.hostSlice(u16).?[h * n ..][0..n]);
    }
    pairs[3].written_mask = &written;
    pairs[4].written_mask = &written;

    {
        var cb = try ctx.beginCommandBuffer(false);
        var enc = try cb.beginCompute();
        _ = try qsa.encodeAttnPrepJoinedDirectKv(ctx.dev, &ctx.pipelines, &enc, .{
            .j_all = j_all,
            .qw = qw,
            .kw = kw,
            .iqw = iqw,
            .angles = angles,
            .oq = pairs[0].v2.view,
            .kv_k_cache = pairs[3].v2.view,
            .kv_v_cache = pairs[4].v2.view,
            .ok_raw = pairs[1].v2.view,
            .oq_idx = pairs[2].v2.view,
            .kv_write_off = kv_off,
            .eps = EPS,
        });
        enc.end();
        _ = try cb.commitAndWait();
    }
    var label_buf: [32]u8 = undefined;
    try harness.verifyAllOutputsExact(&pairs, try std.fmt.bufPrint(&label_buf, "attn_prep s{d} round{d}", .{ s, round }));
}

test "gpu-hint-verify-v1-parity: attention prep S=1..8 and 32 0-ULP vs v1 epilogue.metal" {
    const allocator = std.testing.allocator;
    var ctx = try qs.Context.init(allocator);
    defer ctx.deinit();
    var arena = try ctx.createArena(16 * 1024 * 1024);
    defer arena.deinit();

    for (0..4) |round| {
        for ([_]u32{ 1, 2, 3, 4, 5, 6, 7, 8, 32 }) |s| try verifyAttnPrep(allocator, &ctx, &arena, s, round);
    }
}
