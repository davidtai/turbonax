// SPDX-License-Identifier: Apache-2.0
//! Served-Dispatch Verification & 1-Process M5 Ultra Speed Gate for PR #14 (MTP Verify Kernels):
//!   1. `tnx_gdn_verify_1disp_fused_ab_final` (`gdn_verify_1disp_fused_ab_final_tl{2,3,4}_bf16`):
//!      L107 (TL=2) & L59 (TL=3) — read-only live state + replay consistency + mutant.
//!   2. `tnx_attn_gate_mul_rot` (`qsa_attn_gate_mul_rot_bf16`): L33 — M=1..8, Q_STRIDE={8192,9856}.
//!   3. `tnx_attn_prep_from_joined_kraw` & `_idxq` (`qsa_attn_prep_joined_kraw{_idxq}_bf16`):
//!      L60 & L50 — S=1..8, all 4/5 outputs + 2 mutants.
//!   4. `tnx_qsa_score_decode` & `_extra` (`qsa_score_decode{_extra}_bf16`):
//!      L113+ & L89+ — n_q=1..12, partial TG tail, n_htail={0,1,3}, rope={0,64}, vflags 0/1, 2 mutants.
//!   5. `tnx_qsa_tree_dec_solo_multiq` (`qsa_tree_dec_solo_multiq_w{2,3,4,5,6,8}_bf16`):
//!      L83+ — q_len=2..8 across all 6 MAX_W graphs, identical/distinct blocks, linear/tree, KB=0/KB>0.
//!   6. `tnx_qsa_small_s_merge` (`qsa_small_s_merge_bf16`):
//!      L49 — chained with L83+ & standalone NS=40/130, f64 SDPA oracle + mutant.
//!
//! 100% of v1 reference sources come verbatim from in-tree `src/qwen4/epilogue.metal` and
//! `src/attention/qsa.metal` (zero external kit dependency).

const std = @import("std");
const qs = @import("quicksilver");
const qs_ops = @import("quickgroup_ops_host");
const qmlx = @import("quickmlx");
const gdn = @import("turbonax_gdn");
const qsa = @import("turbonax_qsa");
const sign_lut = @import("v1_sign_lut");
const harness = @import("gpu_gate_harness.zig");

const v1_epilogue_src = @embedFile("v1_epilogue_metal");
const v1_qsa_src = @embedFile("v1_qsa_metal");
const qsa_146_positive_control_src = @embedFile("qs_kernel_h") ++ "\n" ++ @embedFile("qsa_146_positive_control_metal");

const allocGuardedTensor = harness.allocGuardedTensor;
const f32ToBf16Bits = harness.f32ToBf16Bits;
const bf16BitsToF32 = harness.bf16BitsToF32;
const splitmix64 = harness.splitmix64;

fn fillBf16(dst: []u16, seed: u64, mag: f32) void {
    var s = seed;
    for (dst) |*v| {
        s = splitmix64(s +% 0x9E3779B97F4A7C15);
        const u: f32 = @as(f32, @floatFromInt(s & 0xFFFF)) / 65535.0;
        v.* = f32ToBf16Bits((u * 2.0 - 1.0) * mag);
    }
}

fn fillAngles(dst: []f32, seq_len: usize, offset: usize, theta: f64) void {
    const half_rd: usize = 32;
    for (0..seq_len) |s| {
        const pos: f64 = @floatFromInt(offset + s);
        const row = dst[s * 64 .. (s + 1) * 64];
        for (0..half_rd) |j| {
            const exp_arg = (-@as(f64, @floatFromInt(2 * j)) / 64.0) * @log2(theta);
            const ang = pos * std.math.exp2(exp_arg);
            row[j] = @floatCast(@cos(ang));
            row[half_rd + j] = @floatCast(@sin(ang));
        }
    }
}

fn scalarView(base: qs.Tensor) !qs.Tensor {
    var v = try qs.Tensor.initContiguous(base.mtlBuf(), base.byteOffset(), base.hostPtr(), &.{}, base.dtype);
    v.owner = base.owner;
    return v;
}

fn expectGuardedExact(a: harness.GuardedTensor, b: harness.GuardedTensor, label: []const u8) !void {
    const mis = try harness.assertGuardedEqualAndUntouched(a, b, label);
    if (mis != 0) return error.PositiveControlMismatch;
}

const CompiledV1 = struct {
    gen: qmlx.custom_kernel.GeneratedKernel,
    pso: qs.Pipeline,

    fn deinit(self: *CompiledV1, allocator: std.mem.Allocator) void {
        self.gen.deinit(allocator);
    }
};

fn encodeV1Custom(
    ctx: *qs.Context,
    enc: *qs.Encoder,
    v1: *const CompiledV1,
    ins: []const qs.Tensor,
    outs: []const qs.Tensor,
    grid_threads: [3]u32,
    tg: [3]u32,
) !void {
    try qmlx.custom_kernel.dispatchPsoRw(
        ctx.dev,
        &ctx.pipelines,
        enc,
        v1.pso,
        v1.gen.shape_infos,
        ins,
        outs,
        grid_threads,
        tg,
        null,
    );
}

fn dispatchV1Custom(
    ctx: *qs.Context,
    v1: *const CompiledV1,
    ins: []const qs.Tensor,
    outs: []const qs.Tensor,
    grid_threads: [3]u32,
    tg: [3]u32,
) !void {
    var cb = try ctx.beginCommandBuffer(false);
    var enc = try cb.beginCompute();
    try encodeV1Custom(ctx, &enc, v1, ins, outs, grid_threads, tg);
    enc.end();
    _ = try cb.commitAndWait();
}

fn checkExactU16(name: []const u8, v1: []const u16, v2: []const u16) !void {
    try std.testing.expectEqual(v1.len, v2.len);
    for (v1, v2, 0..) |a, b, i| {
        if (a != b) {
            std.debug.print("[PR14 MISMATCH {s}] idx={d} v1=0x{x:0>4} ({d:.6}) v2=0x{x:0>4} ({d:.6})\n", .{
                name, i, a, bf16BitsToF32(a), b, bf16BitsToF32(b),
            });
            return error.BitMismatch;
        }
    }
}

fn splitmixSignBit(k: usize) f64 {
    var z: u64 = (@as(u64, @intCast(k)) +% 0x9E3779B97F4A7C15);
    z = (z ^ (z >> 30)) *% 0xBF58476D1CE4E5B9;
    z = (z ^ (z >> 27)) *% 0x94D049BB133111EB;
    z = z ^ (z >> 31);
    return if ((z & 1) != 0) -1.0 else 1.0;
}

fn fwht256F64(buf: *[256]f64) void {
    var len: usize = 1;
    while (len < 256) : (len <<= 1) {
        var i: usize = 0;
        while (i < 256) : (i += len << 1) {
            for (0..len) |j| {
                const u = buf[i + j];
                const v = buf[i + j + len];
                buf[i + j] = u + v;
                buf[i + j + len] = u - v;
            }
        }
    }
    for (buf) |*x| x.* *= 0.0625;
}

// =============================================================================
// 1. GDN Verify 1-Disp (`L107` TL=2, `L59` TL=3)
// =============================================================================

fn compileV1GdnVerify1Disp(
    allocator: std.mem.Allocator,
    ctx: *qs.Context,
    tl: u32,
    qs_stride: u32,
    z_off: u32,
    z_stride: u32,
    eps: f32,
    ins: []const qs.Tensor,
    outs: []const qs.Tensor,
) !CompiledV1 {
    const in_names = [_][]const u8{
        "qkv", "x_in", "w_ab", "conv_state", "state_in", "conv_w",
        "A_log", "dt_bias", "q_scale", "k_scale", "parents", "z_buf", "norm_w",
    };
    const out_names = [_][]const u8{
        "x_rot", "pk", "pv", "pg", "conv_in", "conv_out", "state_out",
    };
    const eps_bits_i32: i32 = @bitCast(eps);
    const tmpls = [_]qmlx.custom_kernel.TemplateBinding{
        .{ .name = "T", .value = .{ .dtype = .bfloat16 } },
        .{ .name = "StT", .value = .{ .dtype = .bfloat16 } },
        .{ .name = "GT", .value = .{ .dtype = .float32 } },
        .{ .name = "NT", .value = .{ .dtype = .bfloat16 } },
        .{ .name = "ROT_T", .value = .{ .dtype = .bfloat16 } },
        .{ .name = "HK", .value = .{ .int = 16 } },
        .{ .name = "HV", .value = .{ .int = 32 } },
        .{ .name = "DK", .value = .{ .int = 128 } },
        .{ .name = "DV", .value = .{ .int = 128 } },
        .{ .name = "C", .value = .{ .int = 8192 } },
        .{ .name = "TL", .value = .{ .int = @intCast(tl) } },
        .{ .name = "QS", .value = .{ .int = @intCast(qs_stride) } },
        .{ .name = "LINEAR", .value = .{ .int = 1 } },
        .{ .name = "Z_OFF", .value = .{ .int = @intCast(z_off) } },
        .{ .name = "Z_STRIDE", .value = .{ .int = @intCast(z_stride) } },
        .{ .name = "EPS_BITS", .value = .{ .int = eps_bits_i32 } },
        .{ .name = "K", .value = .{ .int = 2048 } },
    };
    const hdr = sign_lut.SIGN_LUT_HEADER ++ "#define EPI_MODE 11\n#define FUSE_AB 1\n#define STATE_OUT 2\n";
    var gen = try qmlx.custom_kernel.generateSource(
        allocator,
        .{
            .name = "tnx_gdn_verify_1disp_fused_ab_final",
            .input_names = &in_names,
            .output_names = &out_names,
            .source = v1_epilogue_src,
            .header = hdr,
            .atomic_outputs = false,
        },
        ins,
        outs,
        &tmpls,
    );
    errdefer gen.deinit(allocator);
    const pso = try ctx.pipelines.getOrCompile(ctx.dev, gen.source, gen.fn_name_z, try harness.servedMathModeForKernelName("tnx_gdn_verify_1disp_fused_ab_final"));
    return .{ .gen = gen, .pso = pso };
}

fn verifyGdnVerify1Disp(
    allocator: std.mem.Allocator,
    ctx: *qs.Context,
    arena: *qs.Arena,
    run_timing: bool,
    speed_gate: *harness.SpeedGate,
) !void {
    const v1d = gdn.verify_1disp;
    const eps: f32 = 1e-6;

    const Case = struct {
        tl: u32,
        qs_stride: u32,
        z_off: u32,
        z_stride: u32,
        joined: bool,
        row_line: ?u32,
        calls: f64,
    };
    const cases = [_]Case{
        .{ .tl = 4, .qs_stride = 12288, .z_off = 8192, .z_stride = 12288, .joined = true, .row_line = 37, .calls = 5012.0 },
        .{ .tl = 3, .qs_stride = 12288, .z_off = 8192, .z_stride = 12288, .joined = true, .row_line = 59, .calls = 2882.0 },
        .{ .tl = 2, .qs_stride = 12288, .z_off = 8192, .z_stride = 12288, .joined = true, .row_line = 107, .calls = 602.0 },
        .{ .tl = 3, .qs_stride = 8192, .z_off = 0, .z_stride = 4096, .joined = false, .row_line = null, .calls = 0.0 },
    };

    for (cases, 0..) |tc, ci| {
        try arena.reset();
        const tl: usize = tc.tl;

        const qkv = try arena.allocTensor(&.{ 1, @intCast(tl), @intCast(tc.qs_stride) }, .bfloat16);
        const x_in = try arena.allocTensor(&.{ 1, @intCast(tl), 2048 }, .bfloat16);
        const w_ab = try arena.allocTensor(&.{ 2048, 64 }, .bfloat16);
        const conv_st = try arena.allocTensor(&.{ 1, 3, 8192 }, .bfloat16);
        const state_in = try arena.allocTensor(&.{ 1, 32, 128, 128 }, .bfloat16);
        const conv_w = try arena.allocTensor(&.{ 8192, 4 }, .bfloat16);
        const a_log = try arena.allocTensor(&.{32}, .bfloat16);
        const dt_bias = try arena.allocTensor(&.{32}, .bfloat16);
        const q_scale = try arena.allocTensor(&.{1}, .bfloat16);
        const k_scale = try arena.allocTensor(&.{1}, .bfloat16);
        const parents = try arena.allocTensor(&.{1}, .int32);
        const z_sep = try arena.allocTensor(&.{ 1, @intCast(tl), 4096 }, .bfloat16);
        const norm_w = try arena.allocTensor(&.{128}, .bfloat16);

        fillBf16(qkv.hostSlice(u16).?, 0xA001 + ci, 0.7);
        fillBf16(x_in.hostSlice(u16).?, 0xA002 + ci, 0.5);
        fillBf16(w_ab.hostSlice(u16).?, 0xA003 + ci, 0.08);
        fillBf16(conv_st.hostSlice(u16).?, 0xA004 + ci, 0.6);
        fillBf16(state_in.hostSlice(u16).?, 0xA005 + ci, 0.4);
        fillBf16(conv_w.hostSlice(u16).?, 0xA006 + ci, 0.3);
        fillBf16(a_log.hostSlice(u16).?, 0xA007 + ci, 0.5);
        fillBf16(dt_bias.hostSlice(u16).?, 0xA008 + ci, 0.5);
        q_scale.hostSlice(u16).?[0] = f32ToBf16Bits(0.08838835);
        k_scale.hostSlice(u16).?[0] = f32ToBf16Bits(1.0);
        parents.hostSlice(i32).?[0] = -1;
        fillBf16(z_sep.hostSlice(u16).?, 0xA009 + ci, 1.2);
        fillBf16(norm_w.hostSlice(u16).?, 0xA00A + ci, 1.0);

        const conv_st_snap = try allocator.dupe(u16, conv_st.hostSlice(u16).?);
        defer allocator.free(conv_st_snap);
        const state_in_snap = try allocator.dupe(u16, state_in.hostSlice(u16).?);
        defer allocator.free(state_in_snap);

        const z_tensor = if (tc.joined) qkv else z_sep;
        const qs_0d = try scalarView(q_scale);
        const ks_0d = try scalarView(k_scale);

        const v1_xrot = try allocGuardedTensor(arena, &.{ @intCast(tl), 4096 }, .bfloat16, false);
        const v1_pk = try allocGuardedTensor(arena, &.{ @intCast(tl), 16, 128 }, .float32, false);
        const v1_pv = try allocGuardedTensor(arena, &.{ @intCast(tl), 32, 128 }, .float32, false);
        const v1_pg = try allocGuardedTensor(arena, &.{ @intCast(tl), 32, 2 }, .float32, false);
        const v1_cin = try allocGuardedTensor(arena, &.{ 1, @intCast(3 + tl), 8192 }, .bfloat16, false);
        const v1_cout = try allocGuardedTensor(arena, &.{ 1, 3, 8192 }, .bfloat16, false);
        const v1_sout = try allocGuardedTensor(arena, &.{ 1, 32, 128, 128 }, .bfloat16, false);

        const v2_xrot = try allocGuardedTensor(arena, &.{ @intCast(tl), 4096 }, .bfloat16, true);
        const v2_pk = try allocGuardedTensor(arena, &.{ @intCast(tl), 16, 128 }, .float32, true);
        const v2_pv = try allocGuardedTensor(arena, &.{ @intCast(tl), 32, 128 }, .float32, true);
        const v2_pg = try allocGuardedTensor(arena, &.{ @intCast(tl), 32, 2 }, .float32, true);
        const v2_cin = try allocGuardedTensor(arena, &.{ 1, @intCast(3 + tl), 8192 }, .bfloat16, true);
        const v2_cout = try allocGuardedTensor(arena, &.{ 1, 3, 8192 }, .bfloat16, true);
        const v2_sout = try allocGuardedTensor(arena, &.{ 1, 32, 128, 128 }, .bfloat16, true);

        const v1_ins = [_]qs.Tensor{
            qkv, x_in, w_ab, conv_st, state_in,
            conv_w, a_log, dt_bias, qs_0d, ks_0d,
            parents, z_tensor, norm_w,
        };
        const v1_outs = [_]qs.Tensor{
            v1_xrot.view, v1_pk.view, v1_pv.view, v1_pg.view,
            v1_cin.view, v1_cout.view, v1_sout.view,
        };

        var v1_comp = try compileV1GdnVerify1Disp(allocator, ctx, tc.tl, tc.qs_stride, tc.z_off, tc.z_stride, eps, &v1_ins, &v1_outs);
        defer v1_comp.deinit(allocator);
        try dispatchV1Custom(ctx, &v1_comp, &v1_ins, &v1_outs, .{ 32, 32 * 16, 1 }, .{ 32, 32, 1 });

        const v2_bundle = try v1d.bundleForTl(tc.tl);
        const v2_pso = try ctx.pipelines.getOrCompileBundle(ctx.dev, v2_bundle);
        const v2_spec: v1d.Verify1DispSpec = .{
            .qkv = qkv,
            .x_in = x_in,
            .w_ab = w_ab,
            .conv_state = conv_st,
            .state_in = state_in,
            .conv_w = conv_w,
            .a_log = a_log,
            .dt_bias = dt_bias,
            .q_scale = qs_0d,
            .k_scale = ks_0d,
            .z_buf = z_tensor,
            .norm_w = norm_w,
            .x_rot = v2_xrot.view,
            .pk = v2_pk.view,
            .pv = v2_pv.view,
            .pg = v2_pg.view,
            .conv_in = v2_cin.view,
            .conv_out = v2_cout.view,
            .state_out = v2_sout.view,
            .z_off = tc.z_off,
            .eps = eps,
        };
        {
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            _ = try v1d.encodeVerify1DispWithPso(&enc, v2_pso, v2_spec);
            enc.end();
            _ = try cb.commitAndWait();
        }

        try expectGuardedExact(v1_xrot, v2_xrot, "gdn_v1d.x_rot");
        try expectGuardedExact(v1_pk, v2_pk, "gdn_v1d.pk");
        try expectGuardedExact(v1_pv, v2_pv, "gdn_v1d.pv");
        try expectGuardedExact(v1_pg, v2_pg, "gdn_v1d.pg");
        try expectGuardedExact(v1_cin, v2_cin, "gdn_v1d.conv_in");
        try expectGuardedExact(v1_cout, v2_cout, "gdn_v1d.conv_out");
        try expectGuardedExact(v1_sout, v2_sout, "gdn_v1d.state_out");
        try checkExactU16("gdn_v1d.readonly_conv_state", conv_st_snap, conv_st.hostSlice(u16).?);
        try checkExactU16("gdn_v1d.readonly_state_in", state_in_snap, state_in.hostSlice(u16).?);

        // End-to-end replay consistency: decode_replay over full path [0..TL-1] == (conv_out, state_out) 0-ULP!
        if (tc.joined) {
            const path = try arena.allocTensor(&.{@intCast(tl)}, .int32);
            const npath = try arena.allocTensor(&.{1}, .int32);
            const crows = try arena.allocTensor(&.{3}, .int32);
            const rep_sout = try arena.allocTensor(&.{ 1, 32, 128, 128 }, .bfloat16);
            const rep_cout = try arena.allocTensor(&.{ 1, 3, 8192 }, .bfloat16);
            for (0..tl) |ti| path.hostSlice(i32).?[ti] = @intCast(ti);
            npath.hostSlice(i32).?[0] = @intCast(tl);
            crows.hostSlice(i32).?[0] = @intCast(tl);
            crows.hostSlice(i32).?[1] = @intCast(tl + 1);
            crows.hostSlice(i32).?[2] = @intCast(tl + 2);
            {
                var cb = try ctx.beginCommandBuffer(false);
                var enc = try cb.beginCompute();
                _ = try gdn.encodeDecodeReplay(ctx.dev, &ctx.pipelines, &enc, .{
                    .state_in = state_in,
                    .pk = v2_pk.view,
                    .pv = v2_pv.view,
                    .pg = v2_pg.view,
                    .path = path,
                    .n_path = npath,
                    .conv_in = v2_cin.view,
                    .conv_rows = crows,
                    .state_out = rep_sout,
                    .conv_out = rep_cout,
                });
                enc.end();
                _ = try cb.commitAndWait();
            }
            try checkExactU16("gdn_v1d.replay_state_out", v2_sout.view.hostSlice(u16).?, rep_sout.hostSlice(u16).?);
            try checkExactU16("gdn_v1d.replay_conv_out", v2_cout.view.hostSlice(u16).?, rep_cout.hostSlice(u16).?);
        }

        // Core-math GPU mutant on L37 (TL=4 joined).
        if (ci == 0) {
            const MutCtx = struct { spec: v1d.Verify1DispSpec };
            const mctx = MutCtx{ .spec = v2_spec };
            const dispFn = struct {
                fn run(c_ptr: *qs.Context, pso: qs.Pipeline, m: MutCtx) anyerror!void {
                    var cb = try c_ptr.beginCommandBuffer(false);
                    var enc = try cb.beginCompute();
                    _ = try v1d.encodeVerify1DispWithPso(&enc, pso, m.spec);
                    enc.end();
                    _ = try cb.commitAndWait();
                }
            }.run;
            const outs = [_]harness.OutputPair{
                .{ .name = "x_rot", .v1 = v1_xrot, .v2 = v2_xrot },
                .{ .name = "state_out", .v1 = v1_sout, .v2 = v2_sout },
            };
            const muts = [_]harness.MutantExpectation{.{
                .patch = .{
                    .name = "gdn_verify_1disp_delta_sign",
                    .site_class = .sign_or_scale,
                    .needle = "kv_mem = simd_sum(kv_mem);\n                    const float delta = (vt_r - kv_mem) * beta;",
                    .replacement = "kv_mem = simd_sum(kv_mem);\n                    const float delta = (vt_r + kv_mem) * beta;",
                },
                .killed_outputs = &.{
                    .{ .output_idx = 0, .min_kills = 64 },
                    .{ .output_idx = 1, .min_kills = 64 },
                },
            }};
            try harness.runGpuMutantSuite(
                MutCtx,
                allocator,
                ctx,
                "PR14-GDN-V1D",
                v2_bundle.fn_name_z,
                v2_bundle.msl_source.?,
                v2_bundle.math_mode,
                &outs,
                &muts,
                mctx,
                dispFn,
            );
        }

        if (run_timing) {
            if (tc.row_line) |rline| {
                const Ctx = struct {
                    ctx: *qs.Context,
                    v1: *const CompiledV1,
                    ins: []const qs.Tensor,
                    outs: []const qs.Tensor,
                    pso: qs.Pipeline,
                    spec: v1d.Verify1DispSpec,
                };
                var rc: Ctx = .{ .ctx = ctx, .v1 = &v1_comp, .ins = &v1_ins, .outs = &v1_outs, .pso = v2_pso, .spec = v2_spec };
                const encOld = struct {
                    fn f(c: *Ctx, enc: *qs.Encoder) anyerror!void {
                        return encodeV1Custom(c.ctx, enc, c.v1, c.ins, c.outs, .{ 32, 32 * 16, 1 }, .{ 32, 32, 1 });
                    }
                }.f;
                const encNew = struct {
                    fn f(c: *Ctx, enc: *qs.Encoder) anyerror!void {
                        _ = try v1d.encodeVerify1DispWithPso(enc, c.pso, c.spec);
                    }
                }.f;
                var label_buf: [96]u8 = undefined;
                const label = std.fmt.bufPrint(&label_buf, "L{d} gdn_verify_1disp_tl{d}", .{ rline, tc.tl }) catch "gdn_verify_1disp";
                _ = try harness.runStandardSpeedRow(allocator, speed_gate, ctx, label, &rc, encOld, encNew, &.{}, .{});
            }
        }
    }
    std.debug.print("[PR14] PASS GDN verify_1disp (TL=2,3,4 joined+standalone, 0-ULP + readonly + replay + mutant)\n", .{});
}

// =============================================================================
// 2. Attention Gate-Mul-Rot (`L33`)
// =============================================================================

fn verifyAttnGateMulRot(
    allocator: std.mem.Allocator,
    ctx: *qs.Context,
    arena: *qs.Arena,
    run_timing: bool,
    speed_gate: *harness.SpeedGate,
) !void {
    const epi = qsa.verify_attn_epi;
    const v2_pso = try ctx.pipelines.getOrCompileBundle(ctx.dev, epi.ATTN_GATE_MUL_ROT_BUNDLE);

    const Case = struct { m: u32, q_stride: u32, time_row: bool };
    const cases = [_]Case{
        .{ .m = 3, .q_stride = 9856, .time_row = true },
        .{ .m = 1, .q_stride = 9856, .time_row = false },
        .{ .m = 2, .q_stride = 8192, .time_row = false },
        .{ .m = 8, .q_stride = 9856, .time_row = false },
        .{ .m = epi.MAX_M, .q_stride = 9856, .time_row = false },
    };

    for (cases, 0..) |tc, ci| {
        try arena.reset();
        const m: usize = tc.m;

        const a_t = try arena.allocTensor(&.{ 1, 16, @intCast(m), 256 }, .bfloat16);
        const q_t = try arena.allocTensor(&.{ @intCast(m), @intCast(tc.q_stride) }, .bfloat16);
        const v1_o = try allocGuardedTensor(arena, &.{ @intCast(m), 4096 }, .bfloat16, false);
        const v2_o = try allocGuardedTensor(arena, &.{ @intCast(m), 4096 }, .bfloat16, true);

        fillBf16(a_t.hostSlice(u16).?, 0xB101 + ci, 1.0);
        fillBf16(q_t.hostSlice(u16).?, 0xB102 + ci, 1.5);

        const v1_ins = [_]qs.Tensor{ a_t, q_t };
        const v1_outs = [_]qs.Tensor{v1_o.view};
        const tmpls = [_]qmlx.custom_kernel.TemplateBinding{
            .{ .name = "AT", .value = .{ .dtype = .bfloat16 } },
            .{ .name = "QT", .value = .{ .dtype = .bfloat16 } },
            .{ .name = "ROT_T", .value = .{ .dtype = .bfloat16 } },
            .{ .name = "H_COUNT", .value = .{ .int = 16 } },
            .{ .name = "Q_STRIDE", .value = .{ .int = @intCast(tc.q_stride) } },
        };
        var gen = try qmlx.custom_kernel.generateSource(
            allocator,
            .{
                .name = "tnx_attn_gate_mul_rot",
                .input_names = &.{ "attn_out", "q_proj" },
                .output_names = &.{"x_rot"},
                .source = v1_epilogue_src,
                .header = sign_lut.SIGN_LUT_HEADER ++ "#define EPI_MODE 2\n",
                .atomic_outputs = false,
            },
            &v1_ins,
            &v1_outs,
            &tmpls,
        );
        defer gen.deinit(allocator);
        const v1_pso = try ctx.pipelines.getOrCompile(ctx.dev, gen.source, gen.fn_name_z, try harness.servedMathModeForBaseName("tnx_attn_gate_mul_rot"));
        const v1_comp: CompiledV1 = .{ .gen = gen, .pso = v1_pso };
        try dispatchV1Custom(ctx, &v1_comp, &v1_ins, &v1_outs, .{ 16 * 32, tc.m, 1 }, .{ 32, 1, 1 });

        const v2_spec: epi.AttnGateMulRotSpec = .{ .attn_out = a_t, .q_proj = q_t, .x_rot = v2_o.view };
        {
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            _ = try epi.encodeAttnGateMulRotWithPso(&enc, v2_pso, v2_spec);
            enc.end();
            _ = try cb.commitAndWait();
        }
        try expectGuardedExact(v1_o, v2_o, "attn_gate_mul_rot.x_rot");

        // Independent f64 oracle on row 0, heads 0..15.
        for (0..16) |h| {
            var block: [256]f64 = undefined;
            for (0..256) |d| {
                const av: f64 = @floatCast(bf16BitsToF32(a_t.hostSlice(u16).?[(h * m + 0) * 256 + d]));
                const gv: f64 = @floatCast(bf16BitsToF32(q_t.hostSlice(u16).?[0 * tc.q_stride + h * 512 + 256 + d]));
                const sig = 1.0 / (1.0 + @exp(-gv));
                block[d] = av * sig * splitmixSignBit(h * 256 + d);
            }
            fwht256F64(&block);
            for (0..256) |d| {
                const got: f64 = @floatCast(bf16BitsToF32(v2_o.view.hostSlice(u16).?[h * 256 + d]));
                const tol = @max(1e-2, 0.02 * @abs(block[d]));
                if (@abs(got - block[d]) > tol) return error.OracleBoundExceeded;
            }
        }

        if (ci == 0) {
            const MutCtx = struct { spec: epi.AttnGateMulRotSpec };
            const mctx = MutCtx{ .spec = v2_spec };
            const dispFn = struct {
                fn run(c_ptr: *qs.Context, pso: qs.Pipeline, mc: MutCtx) anyerror!void {
                    var cb = try c_ptr.beginCommandBuffer(false);
                    var enc = try cb.beginCompute();
                    _ = try epi.encodeAttnGateMulRotWithPso(&enc, pso, mc.spec);
                    enc.end();
                    _ = try cb.commitAndWait();
                }
            }.run;
            const outs = [_]harness.OutputPair{.{ .name = "x_rot", .v1 = v1_o, .v2 = v2_o }};
            const muts = [_]harness.MutantExpectation{.{
                .patch = .{
                    .name = "attn_gate_mul_rot_sig_sign",
                    .site_class = .sign_or_scale,
                    .needle = "const float sig = 1.0f / (1.0f + exp(-float(gv)));",
                    .replacement = "const float sig = 1.0f / (1.0f + exp(float(gv)));",
                },
                .killed_outputs = &.{.{ .output_idx = 0, .min_kills = 64 }},
            }};
            try harness.runGpuMutantSuite(
                MutCtx,
                allocator,
                ctx,
                "PR14-L33",
                epi.ATTN_GATE_MUL_ROT_BUNDLE.fn_name_z,
                epi.ATTN_GATE_MUL_ROT_BUNDLE.msl_source.?,
                epi.ATTN_GATE_MUL_ROT_BUNDLE.math_mode,
                &outs,
                &muts,
                mctx,
                dispFn,
            );
        }

        if (run_timing and tc.time_row) {
            const Ctx = struct { ctx: *qs.Context, v1: *const CompiledV1, ins: []const qs.Tensor, outs: []const qs.Tensor, m: u32, pso: qs.Pipeline, spec: epi.AttnGateMulRotSpec };
            var rc: Ctx = .{ .ctx = ctx, .v1 = &v1_comp, .ins = &v1_ins, .outs = &v1_outs, .m = tc.m, .pso = v2_pso, .spec = v2_spec };
            const encOld = struct {
                fn f(c: *Ctx, enc: *qs.Encoder) anyerror!void {
                    return encodeV1Custom(c.ctx, enc, c.v1, c.ins, c.outs, .{ 16 * 32, c.m, 1 }, .{ 32, 1, 1 });
                }
            }.f;
            const encNew = struct {
                fn f(c: *Ctx, enc: *qs.Encoder) anyerror!void {
                    _ = try epi.encodeAttnGateMulRotWithPso(enc, c.pso, c.spec);
                }
            }.f;
            _ = try harness.runStandardSpeedRow(allocator, speed_gate, ctx, "L33 attn_gate_mul_rot", &rc, encOld, encNew, &.{}, .{});
        }
    }
    std.debug.print("[PR14] PASS L33 attn_gate_mul_rot (M=1,2,3,8, 0-ULP + f64 oracle + mutant)\n", .{});
}

// =============================================================================
// 3. Joined Attention Prep (`L60` kraw, `L50` kraw+idxq)
// =============================================================================

fn verifyAttnPrepJoined(
    allocator: std.mem.Allocator,
    ctx: *qs.Context,
    arena: *qs.Arena,
    run_timing: bool,
    speed_gate: *harness.SpeedGate,
) !void {
    const epi = qsa.verify_attn_epi;
    const pso60 = try ctx.pipelines.getOrCompileBundle(ctx.dev, epi.ATTN_PREP_JOINED_KRAW_BUNDLE);
    const pso50 = try ctx.pipelines.getOrCompileBundle(ctx.dev, epi.ATTN_PREP_JOINED_KRAW_IDXQ_BUNDLE);
    const eps: f32 = 1e-6;
    const eps_bits_i32: i32 = @bitCast(eps);

    for ([_]u32{ 3, 1, 2, 8, epi.MAX_S }, 0..) |s_u32, si| {
        try arena.reset();
        const s: usize = s_u32;

        const j_t = try arena.allocTensor(&.{ @intCast(s), 9856 }, .bfloat16);
        const qw_t = try arena.allocTensor(&.{256}, .bfloat16);
        const kw_t = try arena.allocTensor(&.{256}, .bfloat16);
        const ang_t = try arena.allocTensor(&.{ @intCast(s), 64 }, .float32);
        const iqw_t = try arena.allocTensor(&.{128}, .bfloat16);

        fillBf16(j_t.hostSlice(u16).?, 0xC101 + si, 1.2);
        fillBf16(qw_t.hostSlice(u16).?, 0xC102 + si, 1.0);
        fillBf16(kw_t.hostSlice(u16).?, 0xC103 + si, 1.0);
        fillBf16(iqw_t.hostSlice(u16).?, 0xC104 + si, 1.0);
        fillAngles(ang_t.hostSlice(f32).?, s, 1024 + si * 7, 1_000_000.0);

        // L60 (kraw only)
        {
            const v1_oq = try allocGuardedTensor(arena, &.{ 1, 16, @intCast(s), 256 }, .bfloat16, false);
            const v1_ok = try allocGuardedTensor(arena, &.{ 1, 2, @intCast(s), 256 }, .bfloat16, false);
            const v1_ov = try allocGuardedTensor(arena, &.{ 1, 2, @intCast(s), 256 }, .bfloat16, false);
            const v1_kr = try allocGuardedTensor(arena, &.{ 1, @intCast(s), 128 }, .bfloat16, false);

            const v2_oq = try allocGuardedTensor(arena, &.{ 1, 16, @intCast(s), 256 }, .bfloat16, true);
            const v2_ok = try allocGuardedTensor(arena, &.{ 1, 2, @intCast(s), 256 }, .bfloat16, true);
            const v2_ov = try allocGuardedTensor(arena, &.{ 1, 2, @intCast(s), 256 }, .bfloat16, true);
            const v2_kr = try allocGuardedTensor(arena, &.{ 1, @intCast(s), 128 }, .bfloat16, true);

            const v1_ins = [_]qs.Tensor{ j_t, qw_t, kw_t, ang_t };
            const v1_outs = [_]qs.Tensor{ v1_oq.view, v1_ok.view, v1_ov.view, v1_kr.view };
            const tmpls = [_]qmlx.custom_kernel.TemplateBinding{
                .{ .name = "T", .value = .{ .dtype = .bfloat16 } },
                .{ .name = "QT", .value = .{ .dtype = .bfloat16 } },
                .{ .name = "KT", .value = .{ .dtype = .bfloat16 } },
                .{ .name = "HQ", .value = .{ .int = 16 } },
                .{ .name = "HK", .value = .{ .int = 2 } },
                .{ .name = "RD", .value = .{ .int = 64 } },
                .{ .name = "J_STRIDE", .value = .{ .int = 9856 } },
                .{ .name = "V_OFF", .value = .{ .int = 8704 } },
                .{ .name = "KRAW_OFF", .value = .{ .int = 9728 } },
                .{ .name = "IDX_HD", .value = .{ .int = 128 } },
                .{ .name = "EPS_BITS", .value = .{ .int = eps_bits_i32 } },
            };
            var gen = try qmlx.custom_kernel.generateSource(
                allocator,
                .{
                    .name = "tnx_attn_prep_from_joined_kraw",
                    .input_names = &.{ "j_all", "qw", "kw", "angles" },
                    .output_names = &.{ "oq", "ok", "ov", "ok_raw" },
                    .source = v1_epilogue_src,
                    .header = "#define EPI_MODE 8\n#define TNX_WITH_KRAW 1\n#define TNX_WITH_IDX_Q 0\n",
                    .atomic_outputs = false,
                },
                &v1_ins,
                &v1_outs,
                &tmpls,
            );
            defer gen.deinit(allocator);
            const v1_pso = try ctx.pipelines.getOrCompile(ctx.dev, gen.source, gen.fn_name_z, try harness.servedMathModeForBaseName("tnx_attn_prep_from_joined_kraw"));
            const v1_comp: CompiledV1 = .{ .gen = gen, .pso = v1_pso };
            try dispatchV1Custom(ctx, &v1_comp, &v1_ins, &v1_outs, .{ 21 * s_u32 * 64, 1, 1 }, .{ 64, 1, 1 });

            const v2_spec: epi.AttnPrepJoinedKrawSpec = .{
                .j_all = j_t,
                .qw = qw_t,
                .kw = kw_t,
                .angles = ang_t,
                .oq = v2_oq.view,
                .ok = v2_ok.view,
                .ov = v2_ov.view,
                .ok_raw = v2_kr.view,
                .eps = eps,
            };
            {
                var cb = try ctx.beginCommandBuffer(false);
                var enc = try cb.beginCompute();
                _ = try epi.encodeAttnPrepJoinedKrawWithPso(&enc, pso60, v2_spec);
                enc.end();
                _ = try cb.commitAndWait();
            }
            try expectGuardedExact(v1_oq, v2_oq, "L60.oq");
            try expectGuardedExact(v1_ok, v2_ok, "L60.ok");
            try expectGuardedExact(v1_ov, v2_ov, "L60.ov");
            try expectGuardedExact(v1_kr, v2_kr, "L60.ok_raw");

            if (si == 0) {
                const MutCtx = struct { spec: epi.AttnPrepJoinedKrawSpec };
                const mctx = MutCtx{ .spec = v2_spec };
                const dispFn = struct {
                    fn run(c_ptr: *qs.Context, pso: qs.Pipeline, mc: MutCtx) anyerror!void {
                        var cb = try c_ptr.beginCommandBuffer(false);
                        var enc = try cb.beginCompute();
                        _ = try epi.encodeAttnPrepJoinedKrawWithPso(&enc, pso, mc.spec);
                        enc.end();
                        _ = try cb.commitAndWait();
                    }
                }.run;
                const outs = [_]harness.OutputPair{
                    .{ .name = "oq", .v1 = v1_oq, .v2 = v2_oq },
                    .{ .name = "ok", .v1 = v1_ok, .v2 = v2_ok },
                };
                const muts = [_]harness.MutantExpectation{.{
                    .patch = .{
                        .name = "attn_prep_joined_rope_sign",
                        .site_class = .sign_or_scale,
                        .needle = "const bfloat r0 = bfloat(f0 * arow[base + 0u] - p0 * arow[HALF_RD + base + 0u]);",
                        .replacement = "const bfloat r0 = bfloat(f0 * arow[base + 0u] + p0 * arow[HALF_RD + base + 0u]);",
                    },
                    .killed_outputs = &.{
                        .{ .output_idx = 0, .min_kills = 64 },
                        .{ .output_idx = 1, .min_kills = 16 },
                    },
                }};
                try harness.runGpuMutantSuite(
                    MutCtx,
                    allocator,
                    ctx,
                    "PR14-L60",
                    epi.ATTN_PREP_JOINED_KRAW_BUNDLE.fn_name_z,
                    epi.ATTN_PREP_JOINED_KRAW_BUNDLE.msl_source.?,
                    epi.ATTN_PREP_JOINED_KRAW_BUNDLE.math_mode,
                    &outs,
                    &muts,
                    mctx,
                    dispFn,
                );

                if (run_timing) {
                    const Ctx = struct { ctx: *qs.Context, v1: *const CompiledV1, ins: []const qs.Tensor, outs: []const qs.Tensor, s: u32, pso: qs.Pipeline, spec: epi.AttnPrepJoinedKrawSpec };
                    var rc: Ctx = .{ .ctx = ctx, .v1 = &v1_comp, .ins = &v1_ins, .outs = &v1_outs, .s = s_u32, .pso = pso60, .spec = v2_spec };
                    const encOld = struct {
                        fn f(c: *Ctx, enc: *qs.Encoder) anyerror!void {
                            return encodeV1Custom(c.ctx, enc, c.v1, c.ins, c.outs, .{ 21 * c.s * 64, 1, 1 }, .{ 64, 1, 1 });
                        }
                    }.f;
                    const encNew = struct {
                        fn f(c: *Ctx, enc: *qs.Encoder) anyerror!void {
                            _ = try epi.encodeAttnPrepJoinedKrawWithPso(enc, c.pso, c.spec);
                        }
                    }.f;
                    _ = try harness.runStandardSpeedRow(allocator, speed_gate, ctx, "L60 attn_prep_joined_kraw", &rc, encOld, encNew, &.{}, .{});
                }
            }
        }

        // L50 (kraw + idxq)
        {
            const v1_oq = try allocGuardedTensor(arena, &.{ 1, 16, @intCast(s), 256 }, .bfloat16, false);
            const v1_ok = try allocGuardedTensor(arena, &.{ 1, 2, @intCast(s), 256 }, .bfloat16, false);
            const v1_ov = try allocGuardedTensor(arena, &.{ 1, 2, @intCast(s), 256 }, .bfloat16, false);
            const v1_kr = try allocGuardedTensor(arena, &.{ 1, @intCast(s), 128 }, .bfloat16, false);
            const v1_iq = try allocGuardedTensor(arena, &.{ 1, 4, @intCast(s), 128 }, .bfloat16, false);

            const v2_oq = try allocGuardedTensor(arena, &.{ 1, 16, @intCast(s), 256 }, .bfloat16, true);
            const v2_ok = try allocGuardedTensor(arena, &.{ 1, 2, @intCast(s), 256 }, .bfloat16, true);
            const v2_ov = try allocGuardedTensor(arena, &.{ 1, 2, @intCast(s), 256 }, .bfloat16, true);
            const v2_kr = try allocGuardedTensor(arena, &.{ 1, @intCast(s), 128 }, .bfloat16, true);
            const v2_iq = try allocGuardedTensor(arena, &.{ 1, 4, @intCast(s), 128 }, .bfloat16, true);

            const v1_ins = [_]qs.Tensor{ j_t, qw_t, kw_t, ang_t, iqw_t };
            const v1_outs = [_]qs.Tensor{ v1_oq.view, v1_ok.view, v1_ov.view, v1_kr.view, v1_iq.view };
            const tmpls = [_]qmlx.custom_kernel.TemplateBinding{
                .{ .name = "T", .value = .{ .dtype = .bfloat16 } },
                .{ .name = "QT", .value = .{ .dtype = .bfloat16 } },
                .{ .name = "KT", .value = .{ .dtype = .bfloat16 } },
                .{ .name = "IQT", .value = .{ .dtype = .bfloat16 } },
                .{ .name = "HQ", .value = .{ .int = 16 } },
                .{ .name = "HK", .value = .{ .int = 2 } },
                .{ .name = "RD", .value = .{ .int = 64 } },
                .{ .name = "J_STRIDE", .value = .{ .int = 9856 } },
                .{ .name = "V_OFF", .value = .{ .int = 8704 } },
                .{ .name = "KRAW_OFF", .value = .{ .int = 9728 } },
                .{ .name = "IDX_HD", .value = .{ .int = 128 } },
                .{ .name = "EPS_BITS", .value = .{ .int = eps_bits_i32 } },
                .{ .name = "IDXQ_OFF", .value = .{ .int = 9216 } },
                .{ .name = "N_IDX", .value = .{ .int = 4 } },
            };
            var gen = try qmlx.custom_kernel.generateSource(
                allocator,
                .{
                    .name = "tnx_attn_prep_from_joined_kraw_idxq",
                    .input_names = &.{ "j_all", "qw", "kw", "angles", "iqw" },
                    .output_names = &.{ "oq", "ok", "ov", "ok_raw", "oq_idx" },
                    .source = v1_epilogue_src,
                    .header = "#define EPI_MODE 8\n#define TNX_WITH_KRAW 1\n#define TNX_WITH_IDX_Q 1\n",
                    .atomic_outputs = false,
                },
                &v1_ins,
                &v1_outs,
                &tmpls,
            );
            defer gen.deinit(allocator);
            const v1_pso = try ctx.pipelines.getOrCompile(ctx.dev, gen.source, gen.fn_name_z, try harness.servedMathModeForBaseName("tnx_attn_prep_from_joined_kraw_idxq"));
            const v1_comp: CompiledV1 = .{ .gen = gen, .pso = v1_pso };
            try dispatchV1Custom(ctx, &v1_comp, &v1_ins, &v1_outs, .{ 25 * s_u32 * 64, 1, 1 }, .{ 64, 1, 1 });

            const v2_spec: epi.AttnPrepJoinedKrawIdxQSpec = .{
                .j_all = j_t,
                .qw = qw_t,
                .kw = kw_t,
                .angles = ang_t,
                .iqw = iqw_t,
                .oq = v2_oq.view,
                .ok = v2_ok.view,
                .ov = v2_ov.view,
                .ok_raw = v2_kr.view,
                .oq_idx = v2_iq.view,
                .eps = eps,
            };
            {
                var cb = try ctx.beginCommandBuffer(false);
                var enc = try cb.beginCompute();
                _ = try epi.encodeAttnPrepJoinedKrawIdxQWithPso(&enc, pso50, v2_spec);
                enc.end();
                _ = try cb.commitAndWait();
            }
            try expectGuardedExact(v1_oq, v2_oq, "L50.oq");
            try expectGuardedExact(v1_ok, v2_ok, "L50.ok");
            try expectGuardedExact(v1_ov, v2_ov, "L50.ov");
            try expectGuardedExact(v1_kr, v2_kr, "L50.ok_raw");
            try expectGuardedExact(v1_iq, v2_iq, "L50.oq_idx");

            // Independent f64 oracle on L50 (Q head 0, K head 0, V head 0, K_RAW, IDX_Q head 0) for seq 0.
            {
                const j0 = j_t.hostSlice(u16).?;
                const arow = ang_t.hostSlice(f32).?[0..64];
                // K_RAW copy exact
                try checkExactU16("L50.oracle.ok_raw", j0[9728 .. 9728 + 128], v2_kr.view.hostSlice(u16).?[0..128]);
                // V head 0 seq 0 exact
                try checkExactU16("L50.oracle.ov", j0[8704 .. 8704 + 256], v2_ov.view.hostSlice(u16).?[0..256]);
                // Q head 0 RMSNorm(256) + RoPE(64)
                var sq_q: f64 = 0.0;
                var nrm_q: [256]f64 = undefined;
                for (0..256) |d| {
                    const x: f64 = @floatCast(bf16BitsToF32(j0[d]));
                    sq_q += x * x;
                }
                const inv_q = 1.0 / @sqrt(sq_q / 256.0 + @as(f64, eps));
                for (0..256) |d| {
                    const x: f64 = @floatCast(bf16BitsToF32(j0[d]));
                    const w: f64 = @floatCast(bf16BitsToF32(qw_t.hostSlice(u16).?[d]));
                    nrm_q[d] = w * (x * inv_q);
                }
                for (0..256) |d| {
                    const want: f64 = if (d >= 64)
                        nrm_q[d]
                    else if (d < 32)
                        nrm_q[d] * @as(f64, arow[d]) - nrm_q[d + 32] * @as(f64, arow[d + 32])
                    else
                        nrm_q[d - 32] * @as(f64, arow[d]) + nrm_q[d] * @as(f64, arow[d - 32]);
                    const got: f64 = @floatCast(bf16BitsToF32(v2_oq.view.hostSlice(u16).?[d]));
                    if (@abs(got - want) > @max(1.5e-2, 0.025 * @abs(want))) return error.OracleBoundExceeded;
                }
                // IDX_Q head 0 RMSNorm(128) + RoPE(64)
                var sq_i: f64 = 0.0;
                var nrm_i: [128]f64 = undefined;
                for (0..128) |d| {
                    const x: f64 = @floatCast(bf16BitsToF32(j0[9216 + d]));
                    sq_i += x * x;
                }
                const inv_i = 1.0 / @sqrt(sq_i / 128.0 + @as(f64, eps));
                for (0..128) |d| {
                    const x: f64 = @floatCast(bf16BitsToF32(j0[9216 + d]));
                    const w: f64 = @floatCast(bf16BitsToF32(iqw_t.hostSlice(u16).?[d]));
                    nrm_i[d] = (x * inv_i) * w;
                }
                for (0..128) |d| {
                    const want: f64 = if (d >= 64)
                        nrm_i[d]
                    else if (d < 32)
                        nrm_i[d] * @as(f64, arow[d]) - nrm_i[d + 32] * @as(f64, arow[d + 32])
                    else
                        nrm_i[d - 32] * @as(f64, arow[d]) + nrm_i[d] * @as(f64, arow[d - 32]);
                    const got: f64 = @floatCast(bf16BitsToF32(v2_iq.view.hostSlice(u16).?[d]));
                    if (@abs(got - want) > @max(1.5e-2, 0.025 * @abs(want))) return error.OracleBoundExceeded;
                }
            }

            if (si == 0) {
                const MutCtx = struct { spec: epi.AttnPrepJoinedKrawIdxQSpec };
                const mctx = MutCtx{ .spec = v2_spec };
                const dispFn = struct {
                    fn run(c_ptr: *qs.Context, pso: qs.Pipeline, mc: MutCtx) anyerror!void {
                        var cb = try c_ptr.beginCommandBuffer(false);
                        var enc = try cb.beginCompute();
                        _ = try epi.encodeAttnPrepJoinedKrawIdxQWithPso(&enc, pso, mc.spec);
                        enc.end();
                        _ = try cb.commitAndWait();
                    }
                }.run;
                const outs = [_]harness.OutputPair{.{ .name = "oq_idx", .v1 = v1_iq, .v2 = v2_iq }};
                const muts = [_]harness.MutantExpectation{.{
                    .patch = .{
                        .name = "attn_prep_joined_idxq_rope_sign",
                        .site_class = .sign_or_scale,
                        .needle = "const float r0 = v0 * cs - v1 * sn;",
                        .replacement = "const float r0 = v0 * cs + v1 * sn;",
                    },
                    .killed_outputs = &.{.{ .output_idx = 0, .min_kills = 32 }},
                }};
                try harness.runGpuMutantSuite(
                    MutCtx,
                    allocator,
                    ctx,
                    "PR14-L50",
                    epi.ATTN_PREP_JOINED_KRAW_IDXQ_BUNDLE.fn_name_z,
                    epi.ATTN_PREP_JOINED_KRAW_IDXQ_BUNDLE.msl_source.?,
                    epi.ATTN_PREP_JOINED_KRAW_IDXQ_BUNDLE.math_mode,
                    &outs,
                    &muts,
                    mctx,
                    dispFn,
                );

                if (run_timing) {
                    const Ctx = struct { ctx: *qs.Context, v1: *const CompiledV1, ins: []const qs.Tensor, outs: []const qs.Tensor, s: u32, pso: qs.Pipeline, spec: epi.AttnPrepJoinedKrawIdxQSpec };
                    var rc: Ctx = .{ .ctx = ctx, .v1 = &v1_comp, .ins = &v1_ins, .outs = &v1_outs, .s = s_u32, .pso = pso50, .spec = v2_spec };
                    const encOld = struct {
                        fn f(c: *Ctx, enc: *qs.Encoder) anyerror!void {
                            return encodeV1Custom(c.ctx, enc, c.v1, c.ins, c.outs, .{ 25 * c.s * 64, 1, 1 }, .{ 64, 1, 1 });
                        }
                    }.f;
                    const encNew = struct {
                        fn f(c: *Ctx, enc: *qs.Encoder) anyerror!void {
                            _ = try epi.encodeAttnPrepJoinedKrawIdxQWithPso(enc, c.pso, c.spec);
                        }
                    }.f;
                    _ = try harness.runStandardSpeedRow(allocator, speed_gate, ctx, "L50 attn_prep_joined_kraw_idxq", &rc, encOld, encNew, &.{}, .{});
                }
            }
        }
    }
    std.debug.print("[PR14] PASS L60/L50 attn_prep_joined (S=1,2,3,8, 0-ULP + 2 mutants)\n", .{});
}

// =============================================================================
// 4. QSA Score Decode (`L113`+ base & `L89`+ extra)
// =============================================================================

fn verifyScoreDecode(
    allocator: std.mem.Allocator,
    ctx: *qs.Context,
    arena: *qs.Arena,
    run_timing: bool,
    speed_gate: *harness.SpeedGate,
) !void {
    const sd = qsa.verify_score_decode;
    const pso_base = try ctx.pipelines.getOrCompileBundle(ctx.dev, sd.SCORE_DECODE_BUNDLE);
    const pso_extra = try ctx.pipelines.getOrCompileBundle(ctx.dev, sd.SCORE_DECODE_EXTRA_BUNDLE);

    const qsa_hdr_std = "#define QSA_HEADER_STD\n" ++ v1_qsa_src;
    const qsa_src_base = "#define QSA_KERNEL 18\n" ++ v1_qsa_src;
    const qsa_src_extra = "#define QSA_KERNEL 18\n#define QSA_SCORE_DEC_EXTRA 1\n" ++ v1_qsa_src;

    const BaseCase = struct { n_q: u32, nb: u32, time_row: bool };
    const base_cases = [_]BaseCase{
        .{ .n_q = 3, .nb = 1024, .time_row = true },
        .{ .n_q = 1, .nb = 17, .time_row = false },
        .{ .n_q = 8, .nb = 513, .time_row = false },
        .{ .n_q = 12, .nb = 65, .time_row = false },
    };
    for (base_cases, 0..) |tc, ci| {
        try arena.reset();

        const q_t = try arena.allocTensor(&.{ 1, 4, @intCast(tc.n_q), 128 }, .bfloat16);
        const pool_t = try arena.allocTensor(&.{ 1, @intCast(tc.nb), 128 }, .bfloat16);
        const v1_o = try allocGuardedTensor(arena, &.{ 1, @intCast(tc.n_q), @intCast(tc.nb) }, .float32, false);
        const v2_o = try allocGuardedTensor(arena, &.{ 1, @intCast(tc.n_q), @intCast(tc.nb) }, .float32, true);

        fillBf16(q_t.hostSlice(u16).?, 0xD101 + ci, 0.9);
        fillBf16(pool_t.hostSlice(u16).?, 0xD102 + ci, 0.9);

        const v1_ins = [_]qs.Tensor{ q_t, pool_t };
        const v1_outs = [_]qs.Tensor{v1_o.view};
        const tmpls = [_]qmlx.custom_kernel.TemplateBinding{
            .{ .name = "ROWS", .value = .{ .int = @intCast(tc.n_q) } },
        };
        var gen = try qmlx.custom_kernel.generateSource(
            allocator,
            .{
                .name = "tnx_qsa_score_decode",
                .input_names = &.{ "Q", "POOL" },
                .output_names = &.{"OUT"},
                .source = qsa_src_base,
                .header = qsa_hdr_std,
                .atomic_outputs = false,
            },
            &v1_ins,
            &v1_outs,
            &tmpls,
        );
        defer gen.deinit(allocator);
        const v1_pso = try ctx.pipelines.getOrCompile(ctx.dev, gen.source, gen.fn_name_z, try harness.servedMathModeForBaseName("tnx_qsa_score_decode"));
        const v1_comp: CompiledV1 = .{ .gen = gen, .pso = v1_pso };
        const n_tg = (tc.nb + 15) / 16;
        try dispatchV1Custom(ctx, &v1_comp, &v1_ins, &v1_outs, .{ n_tg * 256, 1, 1 }, .{ 256, 1, 1 });

        const v2_spec: sd.ScoreDecodeSpec = .{ .q = q_t, .pool = pool_t, .out = v2_o.view };
        {
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            _ = try sd.encodeScoreDecodeWithPso(&enc, pso_base, v2_spec);
            enc.end();
            _ = try cb.commitAndWait();
        }
        try expectGuardedExact(v1_o, v2_o, "score_decode.out");

        // Independent f64 oracle on first 16 blocks.
        const check_nb = @min(@as(usize, tc.nb), 16);
        for (0..tc.n_q) |r| {
            for (0..check_nb) |blk| {
                var want: f64 = 0.0;
                for (0..4) |h| {
                    var dot: f64 = 0.0;
                    for (0..128) |d| {
                        const qv: f64 = @floatCast(bf16BitsToF32(q_t.hostSlice(u16).?[(h * tc.n_q + r) * 128 + d]));
                        const pv: f64 = @floatCast(bf16BitsToF32(pool_t.hostSlice(u16).?[blk * 128 + d]));
                        dot += qv * pv;
                    }
                    if (dot > 0.0) want += dot;
                }
                const got: f64 = v2_o.view.hostSlice(f32).?[r * tc.nb + blk];
                if (@abs(got - want) > @max(1e-4, 1e-4 * @abs(want))) return error.OracleBoundExceeded;
            }
        }

        if (ci == 0) {
            const MutCtx = struct { spec: sd.ScoreDecodeSpec };
            const mctx = MutCtx{ .spec = v2_spec };
            const dispFn = struct {
                fn run(c_ptr: *qs.Context, pso: qs.Pipeline, mc: MutCtx) anyerror!void {
                    var cb = try c_ptr.beginCommandBuffer(false);
                    var enc = try cb.beginCompute();
                    _ = try sd.encodeScoreDecodeWithPso(&enc, pso, mc.spec);
                    enc.end();
                    _ = try cb.commitAndWait();
                }
            }.run;
            const outs = [_]harness.OutputPair{.{ .name = "out", .v1 = v1_o, .v2 = v2_o }};
            const muts = [_]harness.MutantExpectation{.{
                .patch = .{
                    .name = "score_decode_relu_sign",
                    .site_class = .sign_or_scale,
                    .needle = "return qs_relu_nan_f32(d);",
                    .replacement = "return -qs_relu_nan_f32(d);",
                },
                .killed_outputs = &.{.{ .output_idx = 0, .min_kills = 64 }},
            }};
            try harness.runGpuMutantSuite(
                MutCtx,
                allocator,
                ctx,
                "PR14-L113",
                sd.SCORE_DECODE_BUNDLE.fn_name_z,
                sd.SCORE_DECODE_BUNDLE.msl_source.?,
                sd.SCORE_DECODE_BUNDLE.math_mode,
                &outs,
                &muts,
                mctx,
                dispFn,
            );

            if (run_timing and tc.time_row) {
                const Ctx = struct { ctx: *qs.Context, v1: *const CompiledV1, ins: []const qs.Tensor, outs: []const qs.Tensor, n_tg: u32, pso: qs.Pipeline, spec: sd.ScoreDecodeSpec };
                var rc: Ctx = .{ .ctx = ctx, .v1 = &v1_comp, .ins = &v1_ins, .outs = &v1_outs, .n_tg = n_tg, .pso = pso_base, .spec = v2_spec };
                const encOld = struct {
                    fn f(c: *Ctx, enc: *qs.Encoder) anyerror!void {
                        return encodeV1Custom(c.ctx, enc, c.v1, c.ins, c.outs, .{ c.n_tg * 256, 1, 1 }, .{ 256, 1, 1 });
                    }
                }.f;
                const encNew = struct {
                    fn f(c: *Ctx, enc: *qs.Encoder) anyerror!void {
                        _ = try sd.encodeScoreDecodeWithPso(enc, c.pso, c.spec);
                    }
                }.f;
                _ = try harness.runStandardSpeedRow(allocator, speed_gate, ctx, "L113 qsa_score_decode", &rc, encOld, encNew, &.{}, .{});
            }
        }
    }

    const ExtraCase = struct { n_q: u32, nb: u32, n_extra: u32, n_htail: u32, rope_dims: u32, row_line: ?u32, calls: f64 };
    const extra_cases = [_]ExtraCase{
        .{ .n_q = 4, .nb = 1024, .n_extra = 2, .n_htail = 3, .rope_dims = 64, .row_line = 89, .calls = 922.0 },
        .{ .n_q = 3, .nb = 1024, .n_extra = 2, .n_htail = 3, .rope_dims = 64, .row_line = 101, .calls = 704.0 },
        .{ .n_q = 1, .nb = 64, .n_extra = 1, .n_htail = 0, .rope_dims = 64, .row_line = null, .calls = 0.0 },
        .{ .n_q = 8, .nb = 65, .n_extra = 3, .n_htail = 1, .rope_dims = 0, .row_line = null, .calls = 0.0 },
        .{ .n_q = 12, .nb = 33, .n_extra = sd.MAX_N_EXTRA, .n_htail = 2, .rope_dims = 64, .row_line = null, .calls = 0.0 },
    };
    for (extra_cases, 0..) |tc, ci| {
        try arena.reset();
        const nb_tot = tc.nb + tc.n_extra;
        const tail_rows = @max(@as(u32, 1), tc.n_htail);
        const kraw_rows = @max(@as(u32, 8), tc.n_q + 4);

        const q_t = try arena.allocTensor(&.{ 1, 4, @intCast(tc.n_q), 128 }, .bfloat16);
        const pool_t = try arena.allocTensor(&.{ 1, @intCast(tc.nb), 128 }, .bfloat16);
        const tail_t = try arena.allocTensor(&.{ 1, @intCast(tail_rows), 128 }, .bfloat16);
        const kraw_t = try arena.allocTensor(&.{ 1, @intCast(kraw_rows), 128 }, .bfloat16);
        const knorm_t = try arena.allocTensor(&.{128}, .bfloat16);
        const gids_t = try arena.allocTensor(&.{@intCast(tc.n_extra * tc.n_q * 4)}, .int32);
        const vflags_t = try arena.allocTensor(&.{@intCast(tc.n_extra * tc.n_q)}, .int32);
        const params_t = try arena.allocTensor(&.{9}, .int32);
        const v1_o = try allocGuardedTensor(arena, &.{ 1, @intCast(tc.n_q), @intCast(nb_tot) }, .float32, false);
        const v2_o = try allocGuardedTensor(arena, &.{ 1, @intCast(tc.n_q), @intCast(nb_tot) }, .float32, true);

        fillBf16(q_t.hostSlice(u16).?, 0xD201 + ci, 0.9);
        fillBf16(pool_t.hostSlice(u16).?, 0xD202 + ci, 0.9);
        fillBf16(tail_t.hostSlice(u16).?, 0xD203 + ci, 0.8);
        fillBf16(kraw_t.hostSlice(u16).?, 0xD204 + ci, 0.8);
        fillBf16(knorm_t.hostSlice(u16).?, 0xD205 + ci, 1.0);

        const max_rid = tc.n_htail + kraw_rows;
        for (0..tc.n_extra) |bi| {
            for (0..tc.n_q) |r| {
                const vi = bi * tc.n_q + r;
                vflags_t.hostSlice(i32).?[vi] = if ((bi + r) % 3 == 2) 0 else 1;
                for (0..4) |j| {
                    gids_t.hostSlice(i32).?[vi * 4 + j] = @intCast((bi * 3 + r + j) % max_rid);
                }
            }
        }
        const rope_theta: f32 = 1_000_000.0;
        const eps: f32 = 1e-6;
        const abs_blk0: i32 = @intCast(tc.nb * 4);
        const pv = params_t.hostSlice(i32).?;
        pv[0] = @intCast(tc.n_q);
        pv[1] = @intCast(tc.nb);
        pv[2] = @intCast(tc.n_extra);
        pv[3] = 4;
        pv[4] = @intCast(tc.n_htail);
        pv[5] = @intCast(tc.rope_dims);
        pv[6] = abs_blk0;
        pv[7] = @bitCast(rope_theta);
        pv[8] = @bitCast(eps);

        const v1_ins = [_]qs.Tensor{ q_t, pool_t, tail_t, kraw_t, knorm_t, gids_t, vflags_t, params_t };
        const v1_outs = [_]qs.Tensor{v1_o.view};
        const tmpls = [_]qmlx.custom_kernel.TemplateBinding{
            .{ .name = "ROWS", .value = .{ .int = @intCast(tc.n_q) } },
            .{ .name = "KNORM_T", .value = .{ .dtype = .bfloat16 } },
        };
        var gen = try qmlx.custom_kernel.generateSource(
            allocator,
            .{
                .name = "tnx_qsa_score_decode_extra",
                .input_names = &.{ "Q", "POOL", "TAIL", "KRAW", "KNORM", "GIDS", "VFLAGS", "PARAMS" },
                .output_names = &.{"OUT"},
                .source = qsa_src_extra,
                .header = qsa_hdr_std,
                .atomic_outputs = false,
            },
            &v1_ins,
            &v1_outs,
            &tmpls,
        );
        defer gen.deinit(allocator);
        const v1_pso = try ctx.pipelines.getOrCompile(ctx.dev, gen.source, gen.fn_name_z, try harness.servedMathModeForBaseName("tnx_qsa_score_decode_extra"));
        const v1_comp: CompiledV1 = .{ .gen = gen, .pso = v1_pso };
        const tot_tgs = (tc.nb + 15) / 16 + tc.n_extra;
        try dispatchV1Custom(ctx, &v1_comp, &v1_ins, &v1_outs, .{ tot_tgs * 256, 1, 1 }, .{ 256, 1, 1 });

        // Commit 130698cc aligned v2 `QsaScoreDecodeCore`'s extra-block path 0-ULP with the served
        // M=1 chain (`cast -> mean -> bf16 -> rmsNorm(.fast_lossless) -> rope(.mlx) -> encodeScoreDecode`,
        // see `gpu-issue38-parity`), intentionally diverging from v1 `src/attention/qsa.metal` on extra
        // columns (v1 lacks post-RoPE BF16 rounding and uses `pow`/`cos`/`sin` + 32-lane `simd_sum`).
        // Build the combined 0-ULP reference: history columns `0..nb-1` verbatim from v1, and extra
        // columns `nb..nb+n_extra-1` verbatim from the served M=1 Metal chain (`-Inf` where `vflags==0`).
        const n_pairs = tc.n_q * tc.n_extra;
        const blk_raw = try arena.allocTensor(&.{ @intCast(n_pairs), 4, 128 }, .bfloat16);
        const blk_f32 = try arena.allocTensor(&.{ @intCast(n_pairs), 4, 128 }, .float32);
        const blk_mean_f32 = try arena.allocTensor(&.{ @intCast(n_pairs), 128 }, .float32);
        const blk_mean_bf16 = try arena.allocTensor(&.{ @intCast(n_pairs), 128 }, .bfloat16);
        const blk_norm_bf16 = try arena.allocTensor(&.{ @intCast(n_pairs), 128 }, .bfloat16);
        const blk_rot_bf16 = try arena.allocTensor(&.{ 1, @intCast(tc.n_q), @intCast(tc.n_extra), 128 }, .bfloat16);
        const out_extra_m1 = try arena.allocTensor(&.{ 1, @intCast(tc.n_q), @intCast(n_pairs) }, .float32);
        {
            const raw_dst = blk_raw.hostSlice(u16).?;
            const tail_s = tail_t.hostSlice(u16).?;
            const kraw_s = kraw_t.hostSlice(u16).?;
            const gids_s = gids_t.hostSlice(i32).?;
            const vflags_s = vflags_t.hostSlice(i32).?;
            for (0..tc.n_q) |r| {
                for (0..tc.n_extra) |bi| {
                    const pair_idx = r * tc.n_extra + bi;
                    const vi = bi * tc.n_q + r;
                    for (0..4) |j| {
                        const dst_row = raw_dst[(pair_idx * 4 + j) * 128 ..][0..128];
                        if (vflags_s[vi] == 0) {
                            @memset(dst_row, 0);
                        } else {
                            const rid: usize = @intCast(gids_s[vi * 4 + j]);
                            const src_row = if (rid < tc.n_htail)
                                tail_s[rid * 128 ..][0..128]
                            else
                                kraw_s[(rid - tc.n_htail) * 128 ..][0..128];
                            @memcpy(dst_row, src_row);
                        }
                    }
                }
            }
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginComputeConcurrent();
            try qs_ops.ops.cast(ctx.dev, &ctx.pipelines, &enc, blk_raw, blk_f32);
            enc.memoryBarrierBuffers();
            try qs_ops.ops.reduceAxis(ctx.dev, &ctx.pipelines, &enc, blk_f32, blk_mean_f32, 1, .mean, .mlx);
            enc.memoryBarrierBuffers();
            try qs_ops.ops.cast(ctx.dev, &ctx.pipelines, &enc, blk_mean_f32, blk_mean_bf16);
            enc.memoryBarrierBuffers();
            try qs_ops.ops.rmsNorm(ctx.dev, &ctx.pipelines, &enc, blk_mean_bf16, knorm_t, blk_norm_bf16, eps, .fast_lossless);
            enc.memoryBarrierBuffers();
            if (tc.rope_dims > 0) {
                var norm_4d = try qs.Tensor.initContiguous(blk_norm_bf16.mtlBuf(), blk_norm_bf16.byteOffset(), blk_norm_bf16.hostPtr(), &.{ 1, @intCast(tc.n_q), @intCast(tc.n_extra), 128 }, .bfloat16);
                norm_4d.owner = blk_norm_bf16.owner;
                try qs_ops.ops.rope(ctx.dev, &ctx.pipelines, &enc, norm_4d, blk_rot_bf16, tc.rope_dims, false, rope_theta, 4.0, @intCast(tc.nb), .mlx);
            } else {
                var rot_2d = try qs.Tensor.initContiguous(blk_rot_bf16.mtlBuf(), blk_rot_bf16.byteOffset(), blk_rot_bf16.hostPtr(), &.{ @intCast(n_pairs), 128 }, .bfloat16);
                rot_2d.owner = blk_rot_bf16.owner;
                try qs_ops.ops.copyStrided(ctx.dev, &ctx.pipelines, &enc, blk_norm_bf16, rot_2d);
            }
            enc.memoryBarrierBuffers();
            var pool_extra = try qs.Tensor.initContiguous(blk_rot_bf16.mtlBuf(), blk_rot_bf16.byteOffset(), blk_rot_bf16.hostPtr(), &.{ 1, @intCast(n_pairs), 128 }, .bfloat16);
            pool_extra.owner = blk_rot_bf16.owner;
            _ = try sd.encodeScoreDecode(ctx.dev, &ctx.pipelines, &enc, .{
                .q = q_t,
                .pool = pool_extra,
                .out = out_extra_m1,
            });
            enc.end();
            _ = try cb.commitAndWait();
        }
        const ref_o = try allocGuardedTensor(arena, &.{ 1, @intCast(tc.n_q), @intCast(nb_tot) }, .float32, false);
        {
            const ref_s = ref_o.view.hostSlice(f32).?;
            const v1_s = v1_o.view.hostSlice(f32).?;
            const m1_s = out_extra_m1.hostSlice(f32).?;
            const vflags_s = vflags_t.hostSlice(i32).?;
            for (0..tc.n_q) |r| {
                @memcpy(ref_s[r * nb_tot ..][0..tc.nb], v1_s[r * nb_tot ..][0..tc.nb]);
                for (0..tc.n_extra) |bi| {
                    const vi = bi * tc.n_q + r;
                    ref_s[r * nb_tot + tc.nb + bi] = if (vflags_s[vi] == 0)
                        -std.math.inf(f32)
                    else
                        m1_s[r * n_pairs + (r * tc.n_extra + bi)];
                }
            }
        }

        const v2_spec: sd.ScoreDecodeExtraSpec = .{
            .q = q_t,
            .pool = pool_t,
            .tail = tail_t,
            .kraw = kraw_t,
            .knorm = knorm_t,
            .gids = gids_t,
            .vflags = vflags_t,
            .out = v2_o.view,
            .nb_hist = tc.nb,
            .n_extra = tc.n_extra,
            .ratio = 4,
            .n_htail = tc.n_htail,
            .rope_dims = tc.rope_dims,
            .abs_blk0 = abs_blk0,
            .rope_theta = rope_theta,
            .eps = eps,
        };
        {
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            _ = try sd.encodeScoreDecodeExtraWithPso(&enc, pso_extra, v2_spec);
            enc.end();
            _ = try cb.commitAndWait();
        }
        try expectGuardedExact(ref_o, v2_o, "score_decode_extra.out");

        // Independent f64 oracle on extra columns (both vflags==0 -> -INF and vflags==1 -> pool+norm+rope+dot).
        for (0..tc.n_extra) |bi| {
            for (0..tc.n_q) |r| {
                const vi = bi * tc.n_q + r;
                const got = v2_o.view.hostSlice(f32).?[r * nb_tot + tc.nb + bi];
                if (vflags_t.hostSlice(i32).?[vi] == 0) {
                    try std.testing.expect(std.math.isNegativeInf(got));
                    continue;
                }
                var kvec: [128]f64 = @splat(0.0);
                for (0..4) |j| {
                    const rid: usize = @intCast(gids_t.hostSlice(i32).?[vi * 4 + j]);
                    const src = if (rid < tc.n_htail)
                        tail_t.hostSlice(u16).?[rid * 128 ..][0..128]
                    else
                        kraw_t.hostSlice(u16).?[(rid - tc.n_htail) * 128 ..][0..128];
                    for (0..128) |d| kvec[d] += @floatCast(bf16BitsToF32(src[d]));
                }
                var sq: f64 = 0.0;
                for (0..128) |d| {
                    kvec[d] *= 0.25;
                    sq += kvec[d] * kvec[d];
                }
                const inv_r = 1.0 / @sqrt(sq / 128.0 + @as(f64, eps));
                for (0..128) |d| {
                    const w: f64 = @floatCast(bf16BitsToF32(knorm_t.hostSlice(u16).?[d]));
                    kvec[d] = (kvec[d] * inv_r) * w;
                }
                if (tc.rope_dims == 64) {
                    const pos: f64 = @floatFromInt(@as(i64, abs_blk0) + @as(i64, @intCast(bi * 4)));
                    for (0..32) |j| {
                        const inv_f = std.math.pow(f64, @as(f64, rope_theta), -@as(f64, @floatFromInt(2 * j)) / 64.0);
                        const ang = pos * inv_f;
                        const cs = @cos(ang);
                        const sn = @sin(ang);
                        const r0 = kvec[j] * cs - kvec[j + 32] * sn;
                        const r1 = kvec[j] * sn + kvec[j + 32] * cs;
                        kvec[j] = r0;
                        kvec[j + 32] = r1;
                    }
                }
                var want: f64 = 0.0;
                for (0..4) |h| {
                    var dot: f64 = 0.0;
                    for (0..128) |d| {
                        const qv: f64 = @floatCast(bf16BitsToF32(q_t.hostSlice(u16).?[(h * tc.n_q + r) * 128 + d]));
                        dot += qv * kvec[d];
                    }
                    if (dot > 0.0) want += dot;
                }
                if (@abs(@as(f64, got) - want) > @max(0.15, 0.04 * @abs(want))) return error.OracleBoundExceeded;
            }
        }

        if (ci == 0) {
            const MutCtx = struct { spec: sd.ScoreDecodeExtraSpec };
            const mctx = MutCtx{ .spec = v2_spec };
            const dispFn = struct {
                fn run(c_ptr: *qs.Context, pso: qs.Pipeline, mc: MutCtx) anyerror!void {
                    var cb = try c_ptr.beginCommandBuffer(false);
                    var enc = try cb.beginCompute();
                    _ = try sd.encodeScoreDecodeExtraWithPso(&enc, pso, mc.spec);
                    enc.end();
                    _ = try cb.commitAndWait();
                }
            }.run;
            const outs = [_]harness.OutputPair{.{ .name = "out", .v1 = ref_o, .v2 = v2_o }};
            const muts = [_]harness.MutantExpectation{.{
                .patch = .{
                    .name = "score_decode_extra_relu_sign",
                    .site_class = .sign_or_scale,
                    .needle = "total += qs_relu_nan_f32(dh);",
                    .replacement = "total -= qs_relu_nan_f32(dh);",
                },
                .killed_outputs = &.{.{ .output_idx = 0, .min_kills = 1 }},
            }};
            try harness.runGpuMutantSuite(
                MutCtx,
                allocator,
                ctx,
                "PR14-L89",
                sd.SCORE_DECODE_EXTRA_BUNDLE.fn_name_z,
                sd.SCORE_DECODE_EXTRA_BUNDLE.msl_source.?,
                sd.SCORE_DECODE_EXTRA_BUNDLE.math_mode,
                &outs,
                &muts,
                mctx,
                dispFn,
            );
        }

        if (run_timing) {
            if (tc.row_line) |rline| {
                const Ctx = struct { ctx: *qs.Context, v1: *const CompiledV1, ins: []const qs.Tensor, outs: []const qs.Tensor, tot_tgs: u32, pso: qs.Pipeline, spec: sd.ScoreDecodeExtraSpec };
                var rc: Ctx = .{ .ctx = ctx, .v1 = &v1_comp, .ins = &v1_ins, .outs = &v1_outs, .tot_tgs = tot_tgs, .pso = pso_extra, .spec = v2_spec };
                const encOld = struct {
                    fn f(c: *Ctx, enc: *qs.Encoder) anyerror!void {
                        return encodeV1Custom(c.ctx, enc, c.v1, c.ins, c.outs, .{ c.tot_tgs * 256, 1, 1 }, .{ 256, 1, 1 });
                    }
                }.f;
                const encNew = struct {
                    fn f(c: *Ctx, enc: *qs.Encoder) anyerror!void {
                        _ = try sd.encodeScoreDecodeExtraWithPso(enc, c.pso, c.spec);
                    }
                }.f;
                var label_buf: [96]u8 = undefined;
                const label = std.fmt.bufPrint(&label_buf, "L{d} qsa_score_decode_extra nq={d}", .{ rline, tc.n_q }) catch "qsa_score_decode_extra";
                _ = try harness.runStandardSpeedRow(allocator, speed_gate, ctx, label, &rc, encOld, encNew, &.{}, .{});
            }
        }
    }
    std.debug.print("[PR14] PASS L113+/L89+ score_decode & score_decode_extra (n_q=1..12, 0-ULP + oracle + 2 mutants)\n", .{});
}

// =============================================================================
// 5. QSA Solo Multi-Q Tree/Chain SDPA (`L83`+) + Small-S Merge (`L49`)
// =============================================================================

fn verifyTreeSdpaAndMerge(
    allocator: std.mem.Allocator,
    ctx: *qs.Context,
    arena: *qs.Arena,
    run_timing: bool,
    speed_gate: *harness.SpeedGate,
) !void {
    const ts = qsa.verify_tree_sdpa;
    const pso_merge = try ctx.pipelines.getOrCompileBundle(ctx.dev, ts.SMALL_S_MERGE_BUNDLE);

    const qsa_hdr_std = "#define QSA_HEADER_STD\n" ++ v1_qsa_src;
    const qsa_src_tree = "#define QSA_KERNEL 37\n#define QSA_TREE_BATCH_NO_STRIDES 0\n#define QSA_TREE_BATCH_SOLO 1\n#define K37_ALLOW_W8 1\n" ++ v1_qsa_src;
    const qsa_src_merge = "#define QSA_KERNEL 10\n" ++ v1_qsa_src;

    const Case = struct {
        q_len: u32,
        p0: u32,
        kb: u32,
        distinct_blks: bool,
        tree_mode: bool,
        nb_blk_limit: u32,
        row_line: ?u32,
        v2_name: []const u8,
        calls: f64,
        run_oracle: bool = false,
    };
    const cases = [_]Case{
        // Served large-p0 (kb=512, NS=40) across EVERY width 2..8, chain + tree as served:
        .{ .q_len = 3, .p0 = 4099, .kb = 512, .distinct_blks = true, .tree_mode = false, .nb_blk_limit = 0, .row_line = 83, .v2_name = "qsa_tree_dec_solo_multiq_w3_bf16", .calls = 1092.0 },
        .{ .q_len = 4, .p0 = 4099, .kb = 512, .distinct_blks = true, .tree_mode = false, .nb_blk_limit = 0, .row_line = 86, .v2_name = "qsa_tree_dec_solo_multiq_w4_bf16", .calls = 1002.0 },
        .{ .q_len = 5, .p0 = 4099, .kb = 512, .distinct_blks = true, .tree_mode = false, .nb_blk_limit = 0, .row_line = null, .v2_name = "qsa_tree_dec_solo_multiq_w5_bf16", .calls = 0.0 },
        .{ .q_len = 6, .p0 = 4099, .kb = 512, .distinct_blks = true, .tree_mode = false, .nb_blk_limit = 0, .row_line = null, .v2_name = "qsa_tree_dec_solo_multiq_w6_bf16", .calls = 0.0 },
        .{ .q_len = 8, .p0 = 4099, .kb = 512, .distinct_blks = true, .tree_mode = false, .nb_blk_limit = 0, .row_line = null, .v2_name = "qsa_tree_dec_solo_multiq_w8_bf16", .calls = 0.0 },
        .{ .q_len = 2, .p0 = 4099, .kb = 512, .distinct_blks = false, .tree_mode = true, .nb_blk_limit = 0, .row_line = null, .v2_name = "qsa_tree_dec_solo_multiq_w2_bf16", .calls = 0.0 },
        .{ .q_len = 3, .p0 = 4099, .kb = 512, .distinct_blks = true, .tree_mode = true, .nb_blk_limit = 1026, .row_line = null, .v2_name = "qsa_tree_dec_solo_multiq_w3_bf16", .calls = 0.0 },
        .{ .q_len = 6, .p0 = 4099, .kb = 512, .distinct_blks = true, .tree_mode = true, .nb_blk_limit = 1026, .row_line = null, .v2_name = "qsa_tree_dec_solo_multiq_w6_bf16", .calls = 0.0 },
        .{ .q_len = 7, .p0 = 4099, .kb = 512, .distinct_blks = true, .tree_mode = true, .nb_blk_limit = 1026, .row_line = null, .v2_name = "qsa_tree_dec_solo_multiq_w8_bf16", .calls = 0.0 },
        .{ .q_len = 8, .p0 = 4099, .kb = 512, .distinct_blks = true, .tree_mode = true, .nb_blk_limit = 1026, .row_line = null, .v2_name = "qsa_tree_dec_solo_multiq_w8_bf16", .calls = 0.0 },
        // Small-p0 request-start cases (v1 NS < 40 via planTreeDecSoloSplits):
        .{ .q_len = 3, .p0 = 123, .kb = 32, .distinct_blks = true, .tree_mode = false, .nb_blk_limit = 0, .row_line = null, .v2_name = "qsa_tree_dec_solo_multiq_w3_bf16", .calls = 0.0 },
        .{ .q_len = 4, .p0 = 514, .kb = 128, .distinct_blks = true, .tree_mode = true, .nb_blk_limit = 130, .row_line = null, .v2_name = "qsa_tree_dec_solo_multiq_w4_bf16", .calls = 0.0, .run_oracle = true },
    };

    const scale: f32 = 0.0625;
    const scale_bits_i32: i32 = @bitCast(scale);

    for (cases, 0..) |tc, ci| {
        try arena.reset();
        const ql: usize = tc.q_len;
        const p0: usize = tc.p0;
        const kb_alloc: usize = tc.kb;
        const max_w = try ts.maxWForQLen(tc.q_len);
        const ns = try ts.planTreeDecSoloSplits(tc.p0, tc.q_len, tc.q_len, tc.kb, 4, tc.nb_blk_limit);

        const q_t = try arena.allocTensor(&.{ 1, 16, @intCast(ql), 256 }, .bfloat16);
        const nk_t = try arena.allocTensor(&.{ 1, 2, @intCast(ql), 256 }, .bfloat16);
        const nv_t = try arena.allocTensor(&.{ 1, 2, @intCast(ql), 256 }, .bfloat16);
        const blk_t = try arena.allocTensor(&.{ 1, @intCast(ql), @intCast(kb_alloc) }, .int32);
        const anc_t = try arena.allocTensor(&.{@intCast(ql)}, .uint32);
        const meta_t = try arena.allocTensor(&.{20}, .int32);
        const hk_t = try arena.allocTensor(&.{ 1, 2, @intCast(p0), 256 }, .bfloat16);
        const hv_t = try arena.allocTensor(&.{ 1, 2, @intCast(p0), 256 }, .bfloat16);

        fillBf16(q_t.hostSlice(u16).?, 0xE101 + ci, 0.8);
        fillBf16(nk_t.hostSlice(u16).?, 0xE102 + ci, 0.8);
        fillBf16(nv_t.hostSlice(u16).?, 0xE103 + ci, 0.8);
        fillBf16(hk_t.hostSlice(u16).?, 0xE104 + ci, 0.8);
        fillBf16(hv_t.hostSlice(u16).?, 0xE105 + ci, 0.8);

        const hist_complete: i32 = @intCast(p0 / 4);
        for (0..ql) |w| {
            const row = blk_t.hostSlice(i32).?[w * tc.kb .. (w + 1) * tc.kb];
            const stride_b: usize = @max(@as(usize, 1), @as(usize, @intCast(hist_complete)) / tc.kb);
            const shift: usize = if (tc.distinct_blks) (w % 3) else 0;
            const fill_n: usize = if (tc.distinct_blks and w == ql - 1) tc.kb - 2 else tc.kb - 1;
            var prev: i32 = -1;
            for (0..tc.kb) |j| {
                if (j < fill_n) {
                    var bid: i32 = @intCast(j * stride_b + shift);
                    if (bid <= prev) bid = prev + 1;
                    if (bid < hist_complete) {
                        row[j] = bid;
                        prev = bid;
                    } else if (tc.nb_blk_limit > 0 and bid == hist_complete) {
                        row[j] = hist_complete;
                        prev = bid;
                    } else {
                        row[j] = 0x7fffffff;
                    }
                } else if (j == fill_n and tc.nb_blk_limit > 0) {
                    row[j] = hist_complete;
                } else {
                    row[j] = 0x7fffffff;
                }
            }
        }

        for (0..ql) |w| {
            if (!tc.tree_mode) {
                anc_t.hostSlice(u32).?[w] = (@as(u32, 1) << @intCast(w + 1)) - 1;
            } else if (w == 0) {
                anc_t.hostSlice(u32).?[w] = 1;
            } else if ((w & 1) == 1) {
                anc_t.hostSlice(u32).?[w] = 1 | (@as(u32, 1) << @intCast(w));
            } else {
                anc_t.hostSlice(u32).?[w] = 1 | (@as(u32, 1) << @intCast(w - 1)) | (@as(u32, 1) << @intCast(w));
            }
        }

        const mv = meta_t.hostSlice(i32).?;
        @memset(mv, 0);
        mv[0] = 4;
        mv[1] = scale_bits_i32;
        mv[2] = @intCast(tc.q_len);
        mv[3] = @intCast(tc.kb);
        mv[4] = 1;
        mv[5] = 0;
        mv[6] = @intCast(tc.q_len);
        mv[7] = 0;
        mv[8 + 0] = 0;
        mv[8 + 1] = @intCast(tc.q_len);
        mv[8 + 2] = @intCast(tc.p0);
        mv[8 + 3] = @intCast(tc.nb_blk_limit);
        mv[8 + 8] = @intCast(tc.q_len);
        mv[8 + 9] = if (tc.tree_mode) 1 else 0;
        mv[8 + 10] = @intCast(tc.kb);

        const ns_i: i32 = @intCast(ns);
        const v1_pacc = try allocGuardedTensor(arena, &.{ 16, @intCast(ql), ns_i, 256 }, .float32, false);
        const v1_pml = try allocGuardedTensor(arena, &.{ 16, @intCast(ql), ns_i, 2 }, .float32, false);
        const v1_out = try allocGuardedTensor(arena, &.{ 1, 16, @intCast(ql), 256 }, .bfloat16, false);

        const v2_pacc = try allocGuardedTensor(arena, &.{ 16, @intCast(ql), ns_i, 256 }, .float32, true);
        const v2_pml = try allocGuardedTensor(arena, &.{ 16, @intCast(ql), ns_i, 2 }, .float32, true);
        const v2_out = try allocGuardedTensor(arena, &.{ 1, 16, @intCast(ql), 256 }, .bfloat16, true);

        const v1_p_ins = [_]qs.Tensor{ q_t, nk_t, nv_t, blk_t, anc_t, meta_t, hk_t, hv_t };
        const v1_p_outs = [_]qs.Tensor{ v1_pacc.view, v1_pml.view };
        const p_tmpls = [_]qmlx.custom_kernel.TemplateBinding{
            .{ .name = "T", .value = .{ .dtype = .bfloat16 } },
            .{ .name = "GQA", .value = .{ .int = 8 } },
            .{ .name = "NS", .value = .{ .int = @intCast(ns) } },
            .{ .name = "MAX_W", .value = .{ .int = @intCast(max_w) } },
        };
        var gen_p = try qmlx.custom_kernel.generateSource(
            allocator,
            .{
                .name = "tnx_qsa_tree_dec_solo_multiq",
                .input_names = &.{ "qb", "nkb", "nvb", "blkb", "ancb", "metab", "hk0", "hv0" },
                .output_names = &.{ "pacc", "pml" },
                .source = qsa_src_tree,
                .header = qsa_hdr_std,
                .atomic_outputs = false,
            },
            &v1_p_ins,
            &v1_p_outs,
            &p_tmpls,
        );
        defer gen_p.deinit(allocator);
        const v1_p_pso = try ctx.pipelines.getOrCompile(ctx.dev, gen_p.source, gen_p.fn_name_z, try harness.servedMathModeForBaseName("tnx_qsa_tree_dec_solo_multiq"));
        const v1_p_comp: CompiledV1 = .{ .gen = gen_p, .pso = v1_p_pso };
        try dispatchV1Custom(ctx, &v1_p_comp, &v1_p_ins, &v1_p_outs, .{ ns * 256, 2, 1 }, .{ 256, 1, 1 });

        const v1_m_ins = [_]qs.Tensor{ v1_pacc.view, v1_pml.view };
        const v1_m_outs = [_]qs.Tensor{v1_out.view};
        const m_tmpls = [_]qmlx.custom_kernel.TemplateBinding{
            .{ .name = "T", .value = .{ .dtype = .bfloat16 } },
        };
        var gen_m = try qmlx.custom_kernel.generateSource(
            allocator,
            .{
                .name = "tnx_qsa_small_s_merge",
                .input_names = &.{ "pacc", "pml" },
                .output_names = &.{"out"},
                .source = qsa_src_merge,
                .header = qsa_hdr_std,
                .atomic_outputs = false,
            },
            &v1_m_ins,
            &v1_m_outs,
            &m_tmpls,
        );
        defer gen_m.deinit(allocator);
        const v1_m_pso = try ctx.pipelines.getOrCompile(ctx.dev, gen_m.source, gen_m.fn_name_z, try harness.servedMathModeForBaseName("tnx_qsa_small_s_merge"));
        const v1_m_comp: CompiledV1 = .{ .gen = gen_m, .pso = v1_m_pso };
        try dispatchV1Custom(ctx, &v1_m_comp, &v1_m_ins, &v1_m_outs, .{ 256, tc.q_len, 16 }, .{ 256, 1, 1 });

        const v2_p_bundle = try ts.treeSoloBundleForQLen(tc.q_len);
        const v2_p_pso = try ctx.pipelines.getOrCompileBundle(ctx.dev, v2_p_bundle);
        const v2_p_spec: ts.TreeDecSoloSpec = .{
            .qb = q_t,
            .nkb = nk_t,
            .nvb = nv_t,
            .blkb = blk_t,
            .ancb = anc_t,
            .hk0 = hk_t,
            .hv0 = hv_t,
            .pacc = v2_pacc.view,
            .pml = v2_pml.view,
            .ratio = 4,
            .scale = scale,
            .m_chunk = tc.q_len,
            .chunk_row0 = 0,
            .row_off = 0,
            .q_len = tc.q_len,
            .p0 = tc.p0,
            .nb_blk_limit = tc.nb_blk_limit,
            .nk_len = tc.q_len,
            .tree_mode = tc.tree_mode,
            .kb = tc.kb,
        };
        const v2_m_spec: ts.SmallSMergeSpec = .{
            .pacc = v2_pacc.view,
            .pml = v2_pml.view,
            .out = v2_out.view,
        };
        {
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            _ = try ts.encodeTreeDecSoloMultiqWithPso(&enc, v2_p_pso, v2_p_spec);
            enc.memoryBarrierBuffers();
            _ = try ts.encodeSmallSMergeWithPso(&enc, pso_merge, v2_m_spec);
            enc.end();
            _ = try cb.commitAndWait();
        }

        try expectGuardedExact(v1_pacc, v2_pacc, "tree_dec_solo.pacc");
        try expectGuardedExact(v1_pml, v2_pml, "tree_dec_solo.pml");
        try expectGuardedExact(v1_out, v2_out, "small_s_merge.out");

        // Independent f64 sparse-block + tail + branching-tree SDPA oracle on small-p0 tree case!
        if (tc.run_oracle) {
            const h: usize = 0;
            const hk: usize = 0;
            const tail_start: usize = (p0 / 4) * 4;
            for (0..ql) |w| {
                const mask = anc_t.hostSlice(u32).?[w];
                const blks_w = blk_t.hostSlice(i32).?[w * tc.kb .. (w + 1) * tc.kb];
                var scores = try allocator.alloc(f64, p0 + ql);
                defer allocator.free(scores);
                var valid = try allocator.alloc(bool, p0 + ql);
                defer allocator.free(valid);
                @memset(valid, false);
                for (blks_w) |b_id| {
                    if (b_id >= 0 and b_id < hist_complete) {
                        const base: usize = @as(usize, @intCast(b_id)) * 4;
                        for (0..4) |j| valid[base + j] = true;
                    }
                }
                for (tail_start..p0) |pos| valid[pos] = true;
                for (0..ql) |j| {
                    if (((mask >> @intCast(j)) & 1) != 0) valid[p0 + j] = true;
                }
                var max_s: f64 = -std.math.inf(f64);
                for (0..p0 + ql) |pos| {
                    if (!valid[pos]) {
                        scores[pos] = -std.math.inf(f64);
                        continue;
                    }
                    var dot: f64 = 0.0;
                    for (0..256) |d| {
                        const qv: f64 = @floatCast(bf16BitsToF32(q_t.hostSlice(u16).?[(h * ql + w) * 256 + d]));
                        const kv: f64 = if (pos < p0)
                            @floatCast(bf16BitsToF32(hk_t.hostSlice(u16).?[(hk * p0 + pos) * 256 + d]))
                        else
                            @floatCast(bf16BitsToF32(nk_t.hostSlice(u16).?[(hk * ql + (pos - p0)) * 256 + d]));
                        dot += qv * kv;
                    }
                    scores[pos] = dot * @as(f64, scale);
                    if (scores[pos] > max_s) max_s = scores[pos];
                }
                var sum_w: f64 = 0.0;
                for (0..p0 + ql) |pos| {
                    if (valid[pos]) sum_w += @exp(scores[pos] - max_s);
                }
                for (0..256) |d| {
                    var acc_v: f64 = 0.0;
                    for (0..p0 + ql) |pos| {
                        if (!valid[pos]) continue;
                        const wgt = @exp(scores[pos] - max_s) / sum_w;
                        const vv: f64 = if (pos < p0)
                            @floatCast(bf16BitsToF32(hv_t.hostSlice(u16).?[(hk * p0 + pos) * 256 + d]))
                        else
                            @floatCast(bf16BitsToF32(nv_t.hostSlice(u16).?[(hk * ql + (pos - p0)) * 256 + d]));
                        acc_v += wgt * vv;
                    }
                    const got: f64 = @floatCast(bf16BitsToF32(v2_out.view.hostSlice(u16).?[(h * ql + w) * 256 + d]));
                    const tol = @max(1.5e-2, 0.02 * @abs(acc_v));
                    if (@abs(got - acc_v) > tol) return error.OracleBoundExceeded;
                }
            }
        }

        if (ci == 0) {
            {
                const MutCtx = struct { spec: ts.TreeDecSoloSpec };
                const mctx = MutCtx{ .spec = v2_p_spec };
                const dispFn = struct {
                    fn run(c_ptr: *qs.Context, pso: qs.Pipeline, mc: MutCtx) anyerror!void {
                        var cb = try c_ptr.beginCommandBuffer(false);
                        var enc = try cb.beginCompute();
                        _ = try ts.encodeTreeDecSoloMultiqWithPso(&enc, pso, mc.spec);
                        enc.end();
                        _ = try cb.commitAndWait();
                    }
                }.run;
                const outs = [_]harness.OutputPair{
                    .{ .name = "pacc", .v1 = v1_pacc, .v2 = v2_pacc },
                    .{ .name = "pml", .v1 = v1_pml, .v2 = v2_pml },
                };
                const muts = [_]harness.MutantExpectation{.{
                    .patch = .{
                        .name = "tree_dec_solo_pwt_scale",
                        .site_class = .sign_or_scale,
                        .needle = "const float p_wt = (m_new == -INFINITY) ? 0.0f : exp2(y - m_new);",
                        .replacement = "const float p_wt = (m_new == -INFINITY) ? 0.0f : exp2(0.5f * (y - m_new));",
                    },
                    .killed_outputs = &.{
                        .{ .output_idx = 0, .min_kills = 64 },
                        .{ .output_idx = 1, .min_kills = 16 },
                    },
                }};
                try harness.runGpuMutantSuite(
                    MutCtx,
                    allocator,
                    ctx,
                    "PR14-L83",
                    v2_p_bundle.fn_name_z,
                    v2_p_bundle.msl_source.?,
                    v2_p_bundle.math_mode,
                    &outs,
                    &muts,
                    mctx,
                    dispFn,
                );
            }
            {
                const MutCtx = struct { spec: ts.SmallSMergeSpec };
                const mctx = MutCtx{ .spec = .{ .pacc = v1_pacc.view, .pml = v1_pml.view, .out = v2_out.view } };
                const dispFn = struct {
                    fn run(c_ptr: *qs.Context, pso: qs.Pipeline, mc: MutCtx) anyerror!void {
                        var cb = try c_ptr.beginCommandBuffer(false);
                        var enc = try cb.beginCompute();
                        _ = try ts.encodeSmallSMergeWithPso(&enc, pso, mc.spec);
                        enc.end();
                        _ = try cb.commitAndWait();
                    }
                }.run;
                const outs = [_]harness.OutputPair{.{ .name = "out", .v1 = v1_out, .v2 = v2_out }};
                const muts = [_]harness.MutantExpectation{.{
                    .patch = .{
                        .name = "small_s_merge_w0_scale",
                        .site_class = .sign_or_scale,
                        .needle = "const float w0 = (l0 > 0.0f) ? exp2(m0 - M) : 0.0f;",
                        .replacement = "const float w0 = (l0 > 0.0f) ? exp2(0.5f * (m0 - M)) : 0.0f;",
                    },
                    .killed_outputs = &.{.{ .output_idx = 0, .min_kills = 64 }},
                }};
                try harness.runGpuMutantSuite(
                    MutCtx,
                    allocator,
                    ctx,
                    "PR14-L49",
                    ts.SMALL_S_MERGE_BUNDLE.fn_name_z,
                    ts.SMALL_S_MERGE_BUNDLE.msl_source.?,
                    ts.SMALL_S_MERGE_BUNDLE.math_mode,
                    &outs,
                    &muts,
                    mctx,
                    dispFn,
                );
            }
        }

        if (run_timing) {
            if (tc.row_line) |rline| {
                const CtxP = struct { ctx: *qs.Context, v1: *const CompiledV1, ins: []const qs.Tensor, outs: []const qs.Tensor, ns: u32, pso: qs.Pipeline, spec: ts.TreeDecSoloSpec };
                var rc_p: CtxP = .{ .ctx = ctx, .v1 = &v1_p_comp, .ins = &v1_p_ins, .outs = &v1_p_outs, .ns = ns, .pso = v2_p_pso, .spec = v2_p_spec };
                const encOldP = struct {
                    fn f(c: *CtxP, enc: *qs.Encoder) anyerror!void {
                        return encodeV1Custom(c.ctx, enc, c.v1, c.ins, c.outs, .{ c.ns * 256, 2, 1 }, .{ 256, 1, 1 });
                    }
                }.f;
                const encNewP = struct {
                    fn f(c: *CtxP, enc: *qs.Encoder) anyerror!void {
                        _ = try ts.encodeTreeDecSoloMultiqWithPso(enc, c.pso, c.spec);
                    }
                }.f;
                var label_buf: [96]u8 = undefined;
                const label = std.fmt.bufPrint(&label_buf, "L{d} {s}", .{ rline, tc.v2_name }) catch tc.v2_name;
                _ = try harness.runStandardSpeedRow(allocator, speed_gate, ctx, label, &rc_p, encOldP, encNewP, &.{}, .{});

                if (ci == 0) {
                    const CtxM = struct { ctx: *qs.Context, v1: *const CompiledV1, ins: []const qs.Tensor, outs: []const qs.Tensor, ql: u32, pso: qs.Pipeline, spec: ts.SmallSMergeSpec };
                    var rc_m: CtxM = .{ .ctx = ctx, .v1 = &v1_m_comp, .ins = &v1_m_ins, .outs = &v1_m_outs, .ql = tc.q_len, .pso = pso_merge, .spec = .{ .pacc = v1_pacc.view, .pml = v1_pml.view, .out = v2_out.view } };
                    const encOldM = struct {
                        fn f(c: *CtxM, enc: *qs.Encoder) anyerror!void {
                            return encodeV1Custom(c.ctx, enc, c.v1, c.ins, c.outs, .{ 256, c.ql, 16 }, .{ 256, 1, 1 });
                        }
                    }.f;
                    const encNewM = struct {
                        fn f(c: *CtxM, enc: *qs.Encoder) anyerror!void {
                            _ = try ts.encodeSmallSMergeWithPso(enc, c.pso, c.spec);
                        }
                    }.f;
                    _ = try harness.runStandardSpeedRow(allocator, speed_gate, ctx, "L49 qsa_small_s_merge", &rc_m, encOldM, encNewM, &.{}, .{});
                }
            }
        }
    }

    // Standalone L49 served shapes (NS=65 q=1 exercising NS%4==1 tail; NS=16 q=3) + fallback (>128) & max (q=32, NS=256).
    for ([_]struct { ql: u32, ns: u32 }{
        .{ .ql = 1, .ns = 65 },
        .{ .ql = 3, .ns = 16 },
        .{ .ql = 3, .ns = 130 },
        .{ .ql = ts.MAX_MERGE_Q_LEN, .ns = ts.MAX_MERGE_NS },
    }) |mc| {
        try arena.reset();
        const ql: u32 = mc.ql;
        const ns: u32 = mc.ns;
        const ql_i: i32 = @intCast(ql);
        const ns_i: i32 = @intCast(ns);
        const pacc_t = try arena.allocTensor(&.{ 16, ql_i, ns_i, 256 }, .float32);
        const pml_t = try arena.allocTensor(&.{ 16, ql_i, ns_i, 2 }, .float32);
        const v1_o = try allocGuardedTensor(arena, &.{ 1, 16, ql_i, 256 }, .bfloat16, false);
        const v2_o = try allocGuardedTensor(arena, &.{ 1, 16, ql_i, 256 }, .bfloat16, true);
        var s_rng: u64 = 0xF00D130 ^ (@as(u64, ql) << 16) ^ ns;
        for (pacc_t.hostSlice(f32).?) |*v| {
            s_rng = splitmix64(s_rng +% 0x9E3779B97F4A7C15);
            v.* = (@as(f32, @floatFromInt(s_rng & 0xFFFF)) / 65535.0 - 0.5) * 2.0;
        }
        const pm = pml_t.hostSlice(f32).?;
        for (0..16 * ql * ns) |idx| {
            s_rng = splitmix64(s_rng +% 0x9E3779B97F4A7C15);
            pm[idx * 2] = (@as(f32, @floatFromInt(s_rng & 0xFFFF)) / 65535.0) * 6.0 - 3.0;
            pm[idx * 2 + 1] = if (idx % 7 == 0) 0.0 else 0.5 + @as(f32, @floatFromInt((s_rng >> 16) & 0xFF)) / 255.0;
        }
        const v1_ins = [_]qs.Tensor{ pacc_t, pml_t };
        const v1_outs = [_]qs.Tensor{v1_o.view};
        const m_tmpls = [_]qmlx.custom_kernel.TemplateBinding{.{ .name = "T", .value = .{ .dtype = .bfloat16 } }};
        var gen_m = try qmlx.custom_kernel.generateSource(
            allocator,
            .{
                .name = "tnx_qsa_small_s_merge",
                .input_names = &.{ "pacc", "pml" },
                .output_names = &.{"out"},
                .source = qsa_src_merge,
                .header = qsa_hdr_std,
                .atomic_outputs = false,
            },
            &v1_ins,
            &v1_outs,
            &m_tmpls,
        );
        defer gen_m.deinit(allocator);
        const v1_pso = try ctx.pipelines.getOrCompile(ctx.dev, gen_m.source, gen_m.fn_name_z, try harness.servedMathModeForBaseName("tnx_qsa_small_s_merge"));
        const v1_comp: CompiledV1 = .{ .gen = gen_m, .pso = v1_pso };
        try dispatchV1Custom(ctx, &v1_comp, &v1_ins, &v1_outs, .{ 256, ql, 16 }, .{ 256, 1, 1 });
        {
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            _ = try ts.encodeSmallSMergeWithPso(&enc, pso_merge, .{ .pacc = pacc_t, .pml = pml_t, .out = v2_o.view });
            enc.end();
            _ = try cb.commitAndWait();
        }
        try expectGuardedExact(v1_o, v2_o, "small_s_merge.fallback.out");
    }
    std.debug.print("[PR14] PASS L83+/L49 tree_dec_solo_multiq (W=2..8, linear+tree, NS=3/9/40) + small_s_merge (NS=16,40,65,130,256, 0-ULP + f64 oracle + 2 mutants)\n", .{});
}

const NsStressCfg = struct { ns: u32, m_chunk: u32, q_len: u32, p0: u32, kb: u32 };
const NsStressDims = struct { bl_s2: u32 };

fn validateNsStress(
    facts: *const qs.op_contract.Facts(qsa.verify_tree_sdpa.TreeDecSoloArg),
    cfg: NsStressCfg,
) qs.op_contract.Error!qs.op_contract.Need(qsa.verify_tree_sdpa.TreeDecSoloArg, NsStressDims) {
    const ts = qsa.verify_tree_sdpa;
    const op_contract = qs.op_contract;
    const blf = facts.get(.blkb) orelse return error.InvalidShape;
    const bl_s2 = try op_contract.checkedPosDimU32(blf.shape[2]);
    const paf = facts.get(.pacc) orelse return error.InvalidShape;
    const pmf = facts.get(.pml) orelse return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(paf.shape[2]) != cfg.ns) return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(pmf.shape[2]) != cfg.ns) return error.InvalidShape;
    const pm_base = try op_contract.checkedMulU64(try op_contract.checkedMulU64(ts.H_COUNT, cfg.m_chunk), cfg.ns);
    return .{
        .dims = .{ .bl_s2 = bl_s2 },
        .elems = .init(.{
            .qb = @as(u64, ts.H_COUNT) * cfg.q_len * ts.HEAD_DIM,
            .nkb = @as(u64, ts.HK_COUNT) * cfg.q_len * ts.HEAD_DIM,
            .nvb = @as(u64, ts.HK_COUNT) * cfg.q_len * ts.HEAD_DIM,
            .blkb = @as(u64, cfg.q_len) * bl_s2,
            .ancb = cfg.q_len,
            .hk0 = @as(u64, ts.HK_COUNT) * cfg.p0 * ts.HEAD_DIM,
            .hv0 = @as(u64, ts.HK_COUNT) * cfg.p0 * ts.HEAD_DIM,
            .pacc = try op_contract.checkedMulU64(pm_base, ts.HEAD_DIM),
            .pml = try op_contract.checkedMulU64(pm_base, 2),
        }),
    };
}

const NS_STRESS_CONTRACT: qs.op_contract.OpContract(
    qsa.verify_tree_sdpa.TreeDecSoloArg,
    qsa.prep.Route,
    NsStressCfg,
    NsStressDims,
) = .{
    .args = .init(.{
        .qb = .{ .role = .buffer_ro, .required = true, .rank = qs.op_contract.Rank.exact(4), .dtypes = qs.op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .strided }), .extent = .at_least, .in_place_with = null },
        .nkb = .{ .role = .buffer_ro, .required = true, .rank = qs.op_contract.Rank.exact(4), .dtypes = qs.op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .strided }), .extent = .at_least, .in_place_with = null },
        .nvb = .{ .role = .buffer_ro, .required = true, .rank = qs.op_contract.Rank.exact(4), .dtypes = qs.op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .strided }), .extent = .at_least, .in_place_with = null },
        .blkb = .{ .role = .buffer_ro, .required = true, .rank = qs.op_contract.Rank.exact(3), .dtypes = qs.op_contract.DTypeSet.only(.int32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .ancb = .{ .role = .buffer_ro, .required = true, .rank = qs.op_contract.Rank.exact(1), .dtypes = qs.op_contract.DTypeSet.only(.uint32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .hk0 = .{ .role = .buffer_ro, .required = true, .rank = qs.op_contract.Rank.exact(4), .dtypes = qs.op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .strided }), .extent = .at_least, .in_place_with = null },
        .hv0 = .{ .role = .buffer_ro, .required = true, .rank = qs.op_contract.Rank.exact(4), .dtypes = qs.op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .strided }), .extent = .at_least, .in_place_with = null },
        .pacc = .{ .role = .buffer_wo, .required = true, .rank = qs.op_contract.Rank.exact(4), .dtypes = qs.op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .pml = .{ .role = .buffer_wo, .required = true, .rank = qs.op_contract.Rank.exact(4), .dtypes = qs.op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
    }),
    .kernels = .init(.{ .metal = &.{
        (qsa.verify_tree_sdpa.treeSoloBundleForQLen(6) catch unreachable).fn_name_z,
        (qsa.verify_tree_sdpa.treeSoloBundleForQLen(8) catch unreachable).fn_name_z,
    } }),
    .dims = validateNsStress,
};

fn encodeTreeDecSoloNsStress(
    enc: *qs.Encoder,
    pso: qs.Pipeline,
    spec: qsa.verify_tree_sdpa.TreeDecSoloSpec,
    n_splits_override: u32,
) !void {
    const ts = qsa.verify_tree_sdpa;
    const op_contract = qs.op_contract;
    const root = qsa.graphs.graph_qsa_tree_dec_solo_multiq_w8_bf16.single;
    const facts: op_contract.Facts(ts.TreeDecSoloArg) = .init(.{
        .qb = spec.qb.facts(),
        .nkb = spec.nkb.facts(),
        .nvb = spec.nvb.facts(),
        .blkb = spec.blkb.facts(),
        .ancb = spec.ancb.facts(),
        .hk0 = spec.hk0.facts(),
        .hv0 = spec.hv0.facts(),
        .pacc = spec.pacc.facts(),
        .pml = spec.pml.facts(),
    });
    const v = try op_contract.validate(&NS_STRESS_CONTRACT, .metal, &facts, .{
        .ns = n_splits_override,
        .m_chunk = spec.m_chunk,
        .q_len = spec.q_len,
        .p0 = spec.p0,
        .kb = spec.kb,
    });
    const p: qsa.graphs.TreeDecSoloMultiqParams = .{
        .ratio = spec.ratio,
        .scale_bits = @bitCast(spec.scale),
        .m_chunk = spec.m_chunk,
        .bl_s2 = v.dims.bl_s2,
        .chunk_row0 = spec.chunk_row0,
        .row_off = spec.row_off,
        .q_len = spec.q_len,
        .p0 = spec.p0,
        .nb_blk_limit = spec.nb_blk_limit,
        .nk_len = spec.nk_len,
        .tree_mode = if (spec.tree_mode) 1 else 0,
        .kb = spec.kb,
        .q_st1 = @intCast(spec.qb.strides[1]),
        .q_st2 = @intCast(spec.qb.strides[2]),
        .nk_st1 = @intCast(spec.nkb.strides[1]),
        .nk_st2 = @intCast(spec.nkb.strides[2]),
        .nv_st1 = @intCast(spec.nvb.strides[1]),
        .nv_st2 = @intCast(spec.nvb.strides[2]),
        .hk_st1 = @intCast(spec.hk0.strides[1]),
        .hk_st2 = @intCast(spec.hk0.strides[2]),
        .hv_st1 = @intCast(spec.hv0.strides[1]),
        .hv_st2 = @intCast(spec.hv0.strides[2]),
        .n_splits = n_splits_override,
    };
    try enc.bindPipeline(v.ticket(), pso);
    try enc.setTensorReadOnly(spec.qb, comptime qsa.prep.bufSlot(root, "qb"));
    try enc.setTensorReadOnly(spec.nkb, comptime qsa.prep.bufSlot(root, "nkb"));
    try enc.setTensorReadOnly(spec.nvb, comptime qsa.prep.bufSlot(root, "nvb"));
    try enc.setTensorReadOnly(spec.blkb, comptime qsa.prep.bufSlot(root, "blkb"));
    try enc.setTensorReadOnly(spec.ancb, comptime qsa.prep.bufSlot(root, "ancb"));
    try enc.setTensorReadOnly(spec.hk0, comptime qsa.prep.bufSlot(root, "hk0"));
    try enc.setTensorReadOnly(spec.hv0, comptime qsa.prep.bufSlot(root, "hv0"));
    try enc.setTensor(spec.pacc, comptime qsa.prep.bufSlot(root, "pacc"));
    try enc.setTensor(spec.pml, comptime qsa.prep.bufSlot(root, "pml"));
    try enc.setValue(qsa.graphs.TreeDecSoloMultiqParams, &p, comptime qsa.prep.paramsSlot(root));
    try enc.launchThreadgroups(v.ticket(), .{ n_splits_override, ts.HK_COUNT, 1 }, .{ ts.TG_THREADS, 1, 1 });
}

extern "c" fn memcmp(a: *const anyopaque, b: *const anyopaque, n: usize) c_int;
extern "c" fn memset(dst: *anyopaque, c: c_int, n: usize) *anyopaque;

fn eqlSliceFast(comptime T: type, a: []const T, b: []const T) bool {
    if (a.len != b.len) return false;
    if (a.len == 0) return true;
    return memcmp(a.ptr, b.ptr, a.len * @sizeOf(T)) == 0;
}

fn memsetBytesFast(dst: []u8, val: u8) void {
    if (dst.len == 0) return;
    _ = memset(dst.ptr, @intCast(val), dst.len);
}

fn verifyQsa146PositiveControl(
    allocator: std.mem.Allocator,
    ctx: *qs.Context,
    arena: *qs.Arena,
    repeats: usize,
) !void {
    const ts = qsa.verify_tree_sdpa;
    const pos_repeats: usize = @min(repeats, 499);
    const fn_name_z = (try ts.treeSoloBundleForQLen(8)).fn_name_z;
    // Compile verbatim d2_rawml positive control with MTLMathModeSafe + precise FP + QS_FP_CONTRACT_ON=1.
    const pso_pos = try ctx.pipelines.getOrCompile(ctx.dev, qsa_146_positive_control_src, fn_name_z, .mlx_stock);

    try arena.reset();
    const ql: u32 = 8;
    const p0: u32 = 4096;
    const kb: u32 = 128;
    const ns: u32 = 80; // 80x2 = 160 TGs
    const scale: f32 = 0.0625;

    const q_t = try arena.allocTensor(&.{ 1, 16, @intCast(ql), 256 }, .bfloat16);
    const nk_t = try arena.allocTensor(&.{ 1, 2, @intCast(ql), 256 }, .bfloat16);
    const nv_t = try arena.allocTensor(&.{ 1, 2, @intCast(ql), 256 }, .bfloat16);
    const blk_t = try arena.allocTensor(&.{ 1, @intCast(ql), @intCast(kb) }, .int32);
    const anc_t = try arena.allocTensor(&.{@intCast(ql)}, .uint32);
    const hk_t = try arena.allocTensor(&.{ 1, 2, @intCast(p0), 256 }, .bfloat16);
    const hv_t = try arena.allocTensor(&.{ 1, 2, @intCast(p0), 256 }, .bfloat16);
    const pacc_t = try arena.allocTensor(&.{ 16, @intCast(ql), @intCast(ns), 256 }, .float32);
    const pml_t = try arena.allocTensor(&.{ 16, @intCast(ql), @intCast(ns), 2 }, .float32);

    fillBf16(q_t.hostSlice(u16).?, 0x1460001, 2.0);
    fillBf16(nk_t.hostSlice(u16).?, 0x1460002, 0.3);
    fillBf16(nv_t.hostSlice(u16).?, 0x1460003, 0.3);
    fillBf16(hk_t.hostSlice(u16).?, 0x1460004, 0.3);
    fillBf16(hv_t.hostSlice(u16).?, 0x1460005, 0.3);
    @memset(blk_t.hostSlice(i32).?, 0);
    @memset(anc_t.hostSlice(u32).?, 0);

    const spec: ts.TreeDecSoloSpec = .{
        .qb = q_t,
        .nkb = nk_t,
        .nvb = nv_t,
        .blkb = blk_t,
        .ancb = anc_t,
        .hk0 = hk_t,
        .hv0 = hv_t,
        .pacc = pacc_t,
        .pml = pml_t,
        .ratio = 4,
        .scale = scale,
        .m_chunk = ql,
        .chunk_row0 = 0,
        .row_off = 0,
        .q_len = ql,
        .p0 = p0,
        .nb_blk_limit = 0,
        .nk_len = ql,
        .tree_mode = false,
        .kb = kb,
    };

    const pacc_ref = try allocator.alloc(u32, pacc_t.hostSlice(u32).?.len);
    defer allocator.free(pacc_ref);
    const pml_ref = try allocator.alloc(u32, pml_t.hostSlice(u32).?.len);
    defer allocator.free(pml_ref);

    var bad_runs: usize = 0;
    var pacc_bad: usize = 0;
    var row7_pml_diffs: usize = 0;
    for (0..pos_repeats + 1) |rep| {
        memsetBytesFast(pacc_t.hostSlice(u8).?, 0xA5);
        memsetBytesFast(pml_t.hostSlice(u8).?, 0x5A);
        var cb = try ctx.beginCommandBuffer(false);
        var enc = try cb.beginCompute();
        try encodeTreeDecSoloNsStress(&enc, pso_pos, spec, ns);
        enc.end();
        _ = try cb.commitAndWait();

        const pa = pacc_t.hostSlice(u32).?;
        const pm = pml_t.hostSlice(u32).?;
        if (rep == 0) {
            @memcpy(pacc_ref, pa);
            @memcpy(pml_ref, pm);
        } else {
            if (!eqlSliceFast(u32, pacc_ref, pa)) pacc_bad += 1;
            if (!eqlSliceFast(u32, pml_ref, pm)) {
                bad_runs += 1;
                for (0..16) |h| {
                    for (0..8) |s| {
                        for (0..ns) |sp| {
                            const pidx = (h * 8 + s) * ns + sp;
                            if (pml_ref[pidx * 2] != pm[pidx * 2] or pml_ref[pidx * 2 + 1] != pm[pidx * 2 + 1]) {
                                if (s == 7) row7_pml_diffs += 1;
                            }
                        }
                    }
                }
            }
        }
    }

    if (bad_runs == 0) {
        std.debug.print(
            "[REPEATABILITY] POSITIVE CONTROL FAIL d2_rawml (160 TGs) on {s}: bad_runs=0/{d} (pacc_bad={d}) — fault did not reproduce on this GPU/driver\n",
            .{ ctx.dev.info.name(), pos_repeats, pacc_bad },
        );
        return error.PositiveControlDidNotTrigger;
    }
    std.debug.print(
        "[REPEATABILITY] POSITIVE CONTROL PASS d2_rawml (160 TGs): {d}/{d} corrupted runs ({d} row-7 pml diffs, pacc_bad={d}) — fault active on this GPU/driver ({s})\n",
        .{ bad_runs, pos_repeats, row7_pml_diffs, pacc_bad, ctx.dev.info.name() },
    );
}

fn verifyHead0TreeSdpaOracle(
    allocator: std.mem.Allocator,
    label: []const u8,
    q_t: qs.Tensor,
    hk_t: qs.Tensor,
    hv_t: qs.Tensor,
    nk_t: qs.Tensor,
    nv_t: qs.Tensor,
    blk_t: qs.Tensor,
    anc_t: qs.Tensor,
    out_head0: []const u16,
    ql: usize,
    p0: usize,
    kb: usize,
    tree_mode: bool,
    scale: f32,
) !void {
    const hist_complete: i32 = @intCast(p0 / 4);
    const tail_start: usize = (p0 / 4) * 4;
    var scores = try allocator.alloc(f64, p0 + ql);
    defer allocator.free(scores);
    var valid = try allocator.alloc(bool, p0 + ql);
    defer allocator.free(valid);
    for (0..ql) |w| {
        @memset(valid, false);
        const blks_w = blk_t.hostSlice(i32).?[w * kb .. (w + 1) * kb];
        for (blks_w) |b_id| {
            if (b_id >= 0 and b_id < hist_complete) {
                const base: usize = @as(usize, @intCast(b_id)) * 4;
                for (0..4) |j| valid[base + j] = true;
            }
        }
        for (tail_start..p0) |pos| valid[pos] = true;
        const mask = anc_t.hostSlice(u32).?[w];
        for (0..ql) |j| {
            if (tree_mode) {
                if (((mask >> @intCast(j)) & 1) != 0) valid[p0 + j] = true;
            } else if (j <= w) {
                valid[p0 + j] = true;
            }
        }
        var max_s: f64 = -std.math.inf(f64);
        for (0..p0 + ql) |pos| {
            if (!valid[pos]) {
                scores[pos] = -std.math.inf(f64);
                continue;
            }
            var dot: f64 = 0.0;
            for (0..256) |d| {
                const qv: f64 = @floatCast(bf16BitsToF32(q_t.hostSlice(u16).?[w * 256 + d]));
                const kv: f64 = if (pos < p0)
                    @floatCast(bf16BitsToF32(hk_t.hostSlice(u16).?[pos * 256 + d]))
                else
                    @floatCast(bf16BitsToF32(nk_t.hostSlice(u16).?[(pos - p0) * 256 + d]));
                dot += qv * kv;
            }
            scores[pos] = dot * @as(f64, scale);
            if (scores[pos] > max_s) max_s = scores[pos];
        }
        var sum_w: f64 = 0.0;
        for (0..p0 + ql) |pos| {
            if (valid[pos]) sum_w += @exp(scores[pos] - max_s);
        }
        for (0..256) |d| {
            var acc_v: f64 = 0.0;
            for (0..p0 + ql) |pos| {
                if (!valid[pos]) continue;
                const wgt = @exp(scores[pos] - max_s) / sum_w;
                const vv: f64 = if (pos < p0)
                    @floatCast(bf16BitsToF32(hv_t.hostSlice(u16).?[pos * 256 + d]))
                else
                    @floatCast(bf16BitsToF32(nv_t.hostSlice(u16).?[(pos - p0) * 256 + d]));
                acc_v += wgt * vv;
            }
            const got: f64 = @floatCast(bf16BitsToF32(out_head0[w * 256 + d]));
            const tol = @max(1.5e-2, 0.02 * @abs(acc_v));
            if (@abs(got - acc_v) > tol) {
                std.debug.print("[REPEATABILITY ORACLE FAIL {s}] w={d} d={d} got={d:.6} want={d:.6}\n", .{ label, w, d, got, acc_v });
                return error.OracleBoundExceeded;
            }
        }
    }
}

fn verifyTreeSdpaRepeatability(
    allocator: std.mem.Allocator,
    ctx: *qs.Context,
    arena: *qs.Arena,
    repeats: usize,
) !void {
    const ts = qsa.verify_tree_sdpa;
    const pso_merge = try ctx.pipelines.getOrCompileBundle(ctx.dev, ts.SMALL_S_MERGE_BUNDLE);
    const scale: f32 = 0.0625;

    // 0. Positive control: d2_rawml at 160 TGs (80x2) must fail in the same run.
    try verifyQsa146PositiveControl(allocator, ctx, arena, repeats);

    // 1. QsaTreeDecSoloMultiqCore (w8 & w6 at served 80 TGs, 160 TGs, and 512 TGs) + encodeSmallSMerge
    const SoloCase = struct {
        label: []const u8,
        q_len: u32,
        p0: u32,
        kb: u32,
        ns: u32,
        tree_mode: bool,
        nb_blk_limit: u32,
        override_ns: bool,
    };
    const solo_cases = [_]SoloCase{
        .{ .label = "tree_dec_solo_w8_ns40", .q_len = 8, .p0 = 4099, .kb = 512, .ns = 40, .tree_mode = true, .nb_blk_limit = 1026, .override_ns = false },
        .{ .label = "tree_dec_solo_w8_ns80", .q_len = 8, .p0 = 4099, .kb = 512, .ns = 80, .tree_mode = true, .nb_blk_limit = 1026, .override_ns = true },
        .{ .label = "tree_dec_solo_w8_ns256", .q_len = 8, .p0 = 4099, .kb = 512, .ns = 256, .tree_mode = true, .nb_blk_limit = 1026, .override_ns = true },
        .{ .label = "tree_dec_solo_w6_ns40", .q_len = 6, .p0 = 4099, .kb = 512, .ns = 40, .tree_mode = true, .nb_blk_limit = 1026, .override_ns = false },
        .{ .label = "tree_dec_solo_w6_ns80", .q_len = 6, .p0 = 4099, .kb = 512, .ns = 80, .tree_mode = true, .nb_blk_limit = 1026, .override_ns = true },
        .{ .label = "tree_dec_solo_w6_ns256", .q_len = 6, .p0 = 4099, .kb = 512, .ns = 256, .tree_mode = true, .nb_blk_limit = 1026, .override_ns = true },
    };

    for (solo_cases, 0..) |rc, ci| {
        try arena.reset();
        const ql: usize = rc.q_len;
        const p0: usize = rc.p0;
        const ns: u32 = rc.ns;
        if (!rc.override_ns) {
            const planned = try ts.planTreeDecSoloSplits(rc.p0, rc.q_len, rc.q_len, rc.kb, 4, rc.nb_blk_limit);
            try std.testing.expectEqual(ns, planned);
        }

        const q_t = try arena.allocTensor(&.{ 1, 16, @intCast(ql), 256 }, .bfloat16);
        const nk_t = try arena.allocTensor(&.{ 1, 2, @intCast(ql), 256 }, .bfloat16);
        const nv_t = try arena.allocTensor(&.{ 1, 2, @intCast(ql), 256 }, .bfloat16);
        const blk_t = try arena.allocTensor(&.{ 1, @intCast(ql), @intCast(rc.kb) }, .int32);
        const anc_t = try arena.allocTensor(&.{@intCast(ql)}, .uint32);
        const hk_t = try arena.allocTensor(&.{ 1, 2, @intCast(p0), 256 }, .bfloat16);
        const hv_t = try arena.allocTensor(&.{ 1, 2, @intCast(p0), 256 }, .bfloat16);

        fillBf16(q_t.hostSlice(u16).?, 0xF401 + ci, 0.8);
        fillBf16(nk_t.hostSlice(u16).?, 0xF402 + ci, 0.8);
        fillBf16(nv_t.hostSlice(u16).?, 0xF403 + ci, 0.8);
        fillBf16(hk_t.hostSlice(u16).?, 0xF404 + ci, 0.8);
        fillBf16(hv_t.hostSlice(u16).?, 0xF405 + ci, 0.8);

        const hist_complete: i32 = @intCast(p0 / 4);
        for (0..ql) |w| {
            const row = blk_t.hostSlice(i32).?[w * rc.kb .. (w + 1) * rc.kb];
            const stride_b: usize = @max(@as(usize, 1), @as(usize, @intCast(hist_complete)) / rc.kb);
            const shift: usize = w % 3;
            const fill_n: usize = if (w == ql - 1) rc.kb - 2 else rc.kb - 1;
            var prev: i32 = -1;
            for (0..rc.kb) |j| {
                if (j < fill_n) {
                    var bid: i32 = @intCast(j * stride_b + shift);
                    if (bid <= prev) bid = prev + 1;
                    if (bid < hist_complete) {
                        row[j] = bid;
                        prev = bid;
                    } else if (rc.nb_blk_limit > 0 and bid == hist_complete) {
                        row[j] = hist_complete;
                        prev = bid;
                    } else {
                        row[j] = 0x7fffffff;
                    }
                } else if (j == fill_n and rc.nb_blk_limit > 0) {
                    row[j] = hist_complete;
                } else {
                    row[j] = 0x7fffffff;
                }
            }
        }
        for (0..ql) |w| {
            if (!rc.tree_mode) {
                anc_t.hostSlice(u32).?[w] = (@as(u32, 1) << @intCast(w + 1)) - 1;
            } else if (w == 0) {
                anc_t.hostSlice(u32).?[w] = 1;
            } else if ((w & 1) == 1) {
                anc_t.hostSlice(u32).?[w] = 1 | (@as(u32, 1) << @intCast(w));
            } else {
                anc_t.hostSlice(u32).?[w] = 1 | (@as(u32, 1) << @intCast(w - 1)) | (@as(u32, 1) << @intCast(w));
            }
        }

        const ns_i: i32 = @intCast(ns);
        const pacc_t = try arena.allocTensor(&.{ 16, @intCast(ql), ns_i, 256 }, .float32);
        const pml_t = try arena.allocTensor(&.{ 16, @intCast(ql), ns_i, 2 }, .float32);
        const out_t = try arena.allocTensor(&.{ 1, 16, @intCast(ql), 256 }, .bfloat16);

        const bundle = try ts.treeSoloBundleForQLen(rc.q_len);
        const pso_tree = try ctx.pipelines.getOrCompileBundle(ctx.dev, bundle);

        const spec: ts.TreeDecSoloSpec = .{
            .qb = q_t,
            .nkb = nk_t,
            .nvb = nv_t,
            .blkb = blk_t,
            .ancb = anc_t,
            .hk0 = hk_t,
            .hv0 = hv_t,
            .pacc = pacc_t,
            .pml = pml_t,
            .ratio = 4,
            .scale = scale,
            .m_chunk = rc.q_len,
            .chunk_row0 = 0,
            .row_off = 0,
            .q_len = rc.q_len,
            .p0 = rc.p0,
            .nb_blk_limit = rc.nb_blk_limit,
            .nk_len = rc.q_len,
            .tree_mode = rc.tree_mode,
            .kb = rc.kb,
        };

        @memset(pacc_t.hostSlice(u32).?, 0xDEADBEEF);
        @memset(pml_t.hostSlice(u32).?, 0xDEADBEEF);
        @memset(out_t.hostSlice(u16).?, 0xBEEF);

        const pacc_ref = try allocator.alloc(u32, pacc_t.hostSlice(u32).?.len);
        defer allocator.free(pacc_ref);
        const pml_ref = try allocator.alloc(u32, pml_t.hostSlice(u32).?.len);
        defer allocator.free(pml_ref);
        const out_ref = try allocator.alloc(u16, out_t.hostSlice(u16).?.len);
        defer allocator.free(out_ref);

        for (0..repeats) |rep| {
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            if (rc.override_ns) {
                try encodeTreeDecSoloNsStress(&enc, pso_tree, spec, ns);
            } else {
                _ = try ts.encodeTreeDecSoloMultiqWithPso(&enc, pso_tree, spec);
            }
            enc.memoryBarrierBuffers();
            _ = try ts.encodeSmallSMergeWithPso(&enc, pso_merge, .{ .pacc = pacc_t, .pml = pml_t, .out = out_t });
            enc.end();
            _ = try cb.commitAndWait();

            const pa = pacc_t.hostSlice(u32).?;
            const pm = pml_t.hostSlice(u32).?;
            const oa = out_t.hostSlice(u16).?;
            if (rep == 0) {
                @memcpy(pacc_ref, pa);
                @memcpy(pml_ref, pm);
                @memcpy(out_ref, oa);
                try verifyHead0TreeSdpaOracle(allocator, rc.label, q_t, hk_t, hv_t, nk_t, nv_t, blk_t, anc_t, oa, ql, p0, rc.kb, rc.tree_mode, scale);
            } else {
                if (!eqlSliceFast(u32, pacc_ref, pa)) {
                    for (pacc_ref, pa, 0..) |r0, rv, idx| {
                        if (r0 != rv) {
                            std.debug.print("[REPEATABILITY FAIL {s}] rep={d}/{d} pacc[{d}] ref=0x{x:0>8} got=0x{x:0>8}\n", .{ rc.label, rep, repeats, idx, r0, rv });
                            return error.RepeatabilityMismatch;
                        }
                    }
                }
                if (!eqlSliceFast(u32, pml_ref, pm)) {
                    for (pml_ref, pm, 0..) |r0, rv, idx| {
                        if (r0 != rv) {
                            std.debug.print("[REPEATABILITY FAIL {s}] rep={d}/{d} pml[{d}] ref=0x{x:0>8} got=0x{x:0>8}\n", .{ rc.label, rep, repeats, idx, r0, rv });
                            return error.RepeatabilityMismatch;
                        }
                    }
                }
                if (!eqlSliceFast(u16, out_ref, oa)) {
                    for (out_ref, oa, 0..) |r0, rv, idx| {
                        if (r0 != rv) {
                            std.debug.print("[REPEATABILITY FAIL {s}] rep={d}/{d} out[{d}] ref=0x{x:0>4} got=0x{x:0>4}\n", .{ rc.label, rep, repeats, idx, r0, rv });
                            return error.RepeatabilityMismatch;
                        }
                    }
                }
            }
        }
        std.debug.print("[REPEATABILITY] PASS {s}: 0 diffs across {d} repeats (NS={d}, {d} TGs; pacc + pml + merged out + f64 oracle)\n", .{ rc.label, repeats, ns, ns * 2 });
    }

    // 2. encodeDecodePartsTree (M=7 and M=8, NS=65) + encodeDecodeMergeTree repeatability (999 repeats).
    const masks8 = [8]u32{
        0b0000_0001, // 0: {0}
        0b0000_0011, // 1: {0, 1}
        0b0000_0101, // 2: {0, 2}
        0b0000_1011, // 3: {0, 1, 3}
        0b0001_0101, // 4: {0, 2, 4}
        0b0010_0001, // 5: {0, 5}
        0b0100_1011, // 6: {0, 1, 3, 6}
        0b1100_1011, // 7: {0, 1, 3, 6, 7}
    };
    const pso_parts_tree = try ctx.pipelines.getOrCompileBundle(ctx.dev, qsa.DECODE_PARTS_TREE_BUNDLE);

    for ([_]u32{ 7, 8 }, 0..) |m_rows, mi| {
        try arena.reset();
        const ql: usize = m_rows;
        const p0: u32 = 4099;
        const kb: u32 = 512;
        const nb_blk_limit: u32 = 1026;
        const ns_tree: u32 = 65;
        const hist_complete: u32 = p0 / 4;
        const n_htail: u32 = p0 % 4;
        var label_buf: [64]u8 = undefined;
        const label = std.fmt.bufPrint(&label_buf, "decode_parts_tree_m{d}", .{m_rows}) catch "decode_parts_tree";

        const q_t = try arena.allocTensor(&.{ 1, 16, @intCast(ql), 256 }, .bfloat16);
        const hk_t = try arena.allocTensor(&.{ 1, 2, @intCast(p0), 256 }, .bfloat16);
        const hv_t = try arena.allocTensor(&.{ 1, 2, @intCast(p0), 256 }, .bfloat16);
        const nk_t = try arena.allocTensor(&.{ 1, 2, @intCast(ql), 256 }, .bfloat16);
        const nv_t = try arena.allocTensor(&.{ 1, 2, @intCast(ql), 256 }, .bfloat16);
        const blk_t = try arena.allocTensor(&.{ 1, @intCast(ql), @intCast(kb) }, .int32);
        const anc_t = try arena.allocTensor(&.{@intCast(ql)}, .uint32);
        const pacc_t = try arena.allocTensor(&.{ @intCast(ql), 16, @intCast(ns_tree), 256 }, .float32);
        const pml_t = try arena.allocTensor(&.{ @intCast(ql), 16, @intCast(ns_tree), 2 }, .float32);
        const out_t = try arena.allocTensor(&.{ 1, 16, @intCast(ql), 256 }, .bfloat16);

        fillBf16(q_t.hostSlice(u16).?, 0xF601 + mi, 0.8);
        fillBf16(nk_t.hostSlice(u16).?, 0xF602 + mi, 0.8);
        fillBf16(nv_t.hostSlice(u16).?, 0xF603 + mi, 0.8);
        fillBf16(hk_t.hostSlice(u16).?, 0xF604 + mi, 0.8);
        fillBf16(hv_t.hostSlice(u16).?, 0xF605 + mi, 0.8);

        for (0..ql) |w| anc_t.hostSlice(u32).?[w] = masks8[w];
        for (0..ql) |w| {
            const row = blk_t.hostSlice(i32).?[w * kb .. (w + 1) * kb];
            const n_anc_w: u32 = @popCount(masks8[w]);
            const n_extra_w: u32 = (n_htail + n_anc_w) / 4;
            const max_nb_w: u32 = @min(nb_blk_limit, hist_complete + n_extra_w);
            const use_extra: u32 = if (max_nb_w > hist_complete) (max_nb_w - hist_complete) else 0;
            const active_kb: usize = if (w == ql - 1) 300 else kb;
            const hist_slots: usize = @min(active_kb - @as(usize, use_extra), hist_complete);
            const stride_b: usize = @max(@as(usize, 1), @as(usize, hist_complete) / hist_slots);
            const shift: usize = w % 3;
            var prev: i32 = -1;
            for (0..hist_slots) |j| {
                var bid: i32 = @intCast(@min(hist_complete - 1, j * stride_b + shift));
                if (bid <= prev and prev + 1 < @as(i32, @intCast(hist_complete))) bid = prev + 1;
                row[j] = bid;
                prev = bid;
            }
            for (0..use_extra) |e| row[hist_slots + e] = @intCast(hist_complete + @as(u32, @intCast(e)));
            for (hist_slots + use_extra .. kb) |j| row[j] = 0x7fffffff;
        }

        const plan = try qsa.QsaDecodeTreeSplitPlan.init(p0, m_rows, m_rows, nb_blk_limit, true, kb, 4);

        @memset(pacc_t.hostSlice(u32).?, 0xDEADBEEF);
        @memset(pml_t.hostSlice(u32).?, 0xDEADBEEF);
        @memset(out_t.hostSlice(u16).?, 0xBEEF);

        const pacc_ref = try allocator.alloc(u32, pacc_t.hostSlice(u32).?.len);
        defer allocator.free(pacc_ref);
        const pml_ref = try allocator.alloc(u32, pml_t.hostSlice(u32).?.len);
        defer allocator.free(pml_ref);
        const out_ref = try allocator.alloc(u16, out_t.hostSlice(u16).?.len);
        defer allocator.free(out_ref);

        for (0..repeats) |rep| {
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            _ = try qsa.encodeDecodePartsTreeWithPso(ctx.dev, pso_parts_tree, &enc, .{
                .q = q_t,
                .k = hk_t,
                .v = hv_t,
                .nk = nk_t,
                .nv = nv_t,
                .blocks = blk_t,
                .ancb = anc_t,
                .pacc = pacc_t,
                .pml = pml_t,
                .scale = scale,
                .plan = plan,
            });
            enc.memoryBarrierBuffers();
            _ = try qsa.encodeDecodeMergeTree(ctx.dev, &ctx.pipelines, &enc, .{
                .pacc = pacc_t,
                .pml = pml_t,
                .out = out_t,
                .plan = plan,
            });
            enc.end();
            _ = try cb.commitAndWait();

            const pa = pacc_t.hostSlice(u32).?;
            const pm = pml_t.hostSlice(u32).?;
            const oa = out_t.hostSlice(u16).?;
            if (rep == 0) {
                @memcpy(pacc_ref, pa);
                @memcpy(pml_ref, pm);
                @memcpy(out_ref, oa);
                try verifyHead0TreeSdpaOracle(allocator, label, q_t, hk_t, hv_t, nk_t, nv_t, blk_t, anc_t, oa, ql, p0, kb, true, scale);
            } else {
                if (!eqlSliceFast(u32, pacc_ref, pa)) {
                    for (pacc_ref, pa, 0..) |r0, rv, idx| {
                        if (r0 != rv) {
                            std.debug.print("[REPEATABILITY FAIL {s}] rep={d}/{d} pacc[{d}] ref=0x{x:0>8} got=0x{x:0>8}\n", .{ label, rep, repeats, idx, r0, rv });
                            return error.RepeatabilityMismatch;
                        }
                    }
                }
                if (!eqlSliceFast(u32, pml_ref, pm)) {
                    for (pml_ref, pm, 0..) |r0, rv, idx| {
                        if (r0 != rv) {
                            std.debug.print("[REPEATABILITY FAIL {s}] rep={d}/{d} pml[{d}] ref=0x{x:0>8} got=0x{x:0>8}\n", .{ label, rep, repeats, idx, r0, rv });
                            return error.RepeatabilityMismatch;
                        }
                    }
                }
                if (!eqlSliceFast(u16, out_ref, oa)) {
                    for (out_ref, oa, 0..) |r0, rv, idx| {
                        if (r0 != rv) {
                            std.debug.print("[REPEATABILITY FAIL {s}] rep={d}/{d} out[{d}] ref=0x{x:0>4} got=0x{x:0>4}\n", .{ label, rep, repeats, idx, r0, rv });
                            return error.RepeatabilityMismatch;
                        }
                    }
                }
            }
        }
        std.debug.print("[REPEATABILITY] PASS {s}: 0 diffs across {d} repeats (NS={d}, {d} TGs; pacc + pml + merged out + f64 oracle)\n", .{ label, repeats, ns_tree, ns_tree * 2 * m_rows });
    }
}

fn runTreeSdpaRepeatabilityGate() !void {
    const allocator = std.testing.allocator;
    var ctx = try qs.Context.init(allocator);
    defer ctx.deinit();
    var arena = try ctx.createArena(256 * 1024 * 1024);
    defer arena.deinit();
    try verifyTreeSdpaRepeatability(allocator, &ctx, &arena, 999);
}

fn runTreeSdpaParityOnlyGate() !void {
    const allocator = std.testing.allocator;
    var ctx = try qs.Context.init(allocator);
    defer ctx.deinit();
    var arena = try ctx.createArena(256 * 1024 * 1024);
    defer arena.deinit();
    var speed_gate: harness.SpeedGate = .{};
    try verifyTreeSdpaAndMerge(allocator, &ctx, &arena, false, &speed_gate);
}

fn runPr14Gate(run_timing: bool) !void {
    if (run_timing) try harness.initSpeedGate();
    var speed_done = !run_timing;
    defer if (!speed_done) harness.unwindSpeedGate();

    const allocator = std.testing.allocator;
    var ctx = try qs.Context.init(allocator);
    defer ctx.deinit();
    var arena = try ctx.createArena(256 * 1024 * 1024);
    defer arena.deinit();

    var speed_gate: harness.SpeedGate = .{};
    try verifyGdnVerify1Disp(allocator, &ctx, &arena, run_timing, &speed_gate);
    try verifyAttnGateMulRot(allocator, &ctx, &arena, run_timing, &speed_gate);
    try verifyAttnPrepJoined(allocator, &ctx, &arena, run_timing, &speed_gate);
    try verifyScoreDecode(allocator, &ctx, &arena, run_timing, &speed_gate);
    try verifyTreeSdpaAndMerge(allocator, &ctx, &arena, run_timing, &speed_gate);
    if (!run_timing) {
        try verifyTreeSdpaRepeatability(allocator, &ctx, &arena, 250);
    }

    if (run_timing) {
        try speed_gate.finish(12, "PR14-MTP-VERIFY");
        try harness.doneSpeedGate();
        speed_done = true;
    }
}

test "gpu-pr14-mtp-verify-parity: 8 MTP verify kernels 0-ULP + oracles + 8 GPU mutants" {
    try runPr14Gate(false);
}

test "gpu-pr14-mtp-verify-abba: 8 MTP verify kernels 0-ULP + 1-process A/B/B/A speed gate" {
    try runPr14Gate(true);
}

test "gpu-qsa-tree-dec-solo-parity: W=2..8 0-ULP vs v1 + f64 oracle + 2 GPU mutants" {
    try runTreeSdpaParityOnlyGate();
}

test "gpu-qsa-tree-dec-solo-repeatability: d2_rawml positive control (160 TGs) + w8/w6 (80/160/512 TGs) & decode_parts_tree (M=7,8) 999x" {
    try runTreeSdpaRepeatabilityGate();
}
