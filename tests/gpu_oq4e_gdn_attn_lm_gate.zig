// SPDX-License-Identifier: Apache-2.0
//! Stock MLX 0.33.0 0-ULP parity + negative contract + standard speed gate for the
//! oQ4e decode KGDAG kernels (`groups/nax_bf16`, `groups/gdn`, `groups/qsa`):
//!   - `RowExactAffineQmvCore` (Q8-G64 single & group4, Q6-G64 BF16 & F32-direct)
//!   - `GdnOq4eDecodeStepCore` (single-dispatch conv+L2+decay/beta+F32-state+norm-gate)
//!   - `AttnOq4ePrepQkCore` + `AttnOq4eDenseSdpa{Chains,Combine}Core` (Plan 1 & Plan 2)

const std = @import("std");
const qs = @import("quicksilver");
const qs_ops = @import("quickgroup_ops_host");
const nax_bf16 = @import("turbonax_nax_bf16");
const gdn = @import("turbonax_gdn");
const qsa = @import("turbonax_qsa");
const fx = @import("oq4e_gdn_attn_lm_fixture.zig");
const harness = @import("gpu_gate_harness.zig");

const rq = nax_bf16.row_exact_qmv;

fn nax(ctx: *qs.Context) bool {
    return ctx.dev.vt.kind == .metal and ctx.dev.info.supportsNax();
}

const AffineTensors = struct {
    w_q: qs.Tensor,
    scales: qs.Tensor,
    biases: qs.Tensor,

    fn asWeights(self: AffineTensors) rq.MatrixWeights {
        return .{ .w_q = self.w_q, .scales = self.scales, .biases = self.biases };
    }
};

fn allocAffine(arena: *qs.Arena, a: fx.Affine) !AffineTensors {
    const n: i32 = @intCast(a.n);
    const k: i32 = @intCast(a.k);
    const w = try arena.allocTensor(&.{ n, @divExact(k * @as(i32, @intCast(a.bits)), 32) }, .uint32);
    const s = try arena.allocTensor(&.{ n, @divExact(k, @as(i32, @intCast(a.group))) }, .bfloat16);
    const b = try arena.allocTensor(&.{ n, @divExact(k, @as(i32, @intCast(a.group))) }, .bfloat16);
    a.fill(w.hostSlice(u32).?, s.hostSlice(u16).?, b.hostSlice(u16).?);
    return .{ .w_q = w, .scales = s, .biases = b };
}

fn firstRows(t: qs.Tensor, count: usize) qs.Tensor {
    var v = t;
    v.shape[0] = @intCast(count);
    return v;
}

fn checkDiff(label: []const u8, rows: usize, got: qs.Tensor, want: []const u16) usize {
    const n = fx.differing(got.hostSlice(u16).?[0..want.len], want);
    if (n > 0) {
        std.debug.print("[oq4e-gdn-attn-lm] FAIL {s} (M={d}): {d}/{d} bits differ from stock MLX 0.33.0\n", .{ label, rows, n, want.len });
    }
    return n;
}

test "gpu-oq4e-gdn-attn-lm-parity: fixture checksums match generator inputs" {
    const alloc = std.testing.allocator;
    const Sum = struct {
        fn of(comptime T: type, values: []const T) u64 {
            var s: u64 = 0;
            for (values, 1..) |v, i| s +%= @as(u64, v) *% i;
            return s;
        }
        fn ofF32(values: []const f32) u64 {
            const u = std.mem.sliceAsBytes(values);
            const u32s: []const u32 = @ptrCast(@alignCast(u));
            return of(u32, u32s);
        }
        fn weights(a: fx.Affine) !u64 {
            const w = try alloc.alloc(u32, a.words());
            defer alloc.free(w);
            const s = try alloc.alloc(u16, a.groups());
            defer alloc.free(s);
            const b = try alloc.alloc(u16, a.groups());
            defer alloc.free(b);
            a.fill(w, s, b);
            return of(u32, w) +% of(u16, s) +% of(u16, b);
        }
    };

    // GDN inputs checksum
    {
        var got: u64 = 0;
        for ([_]fx.Affine{ fx.gdn.in_qkv, fx.gdn.in_z, fx.gdn.in_b, fx.gdn.in_a, fx.gdn.out_proj }) |a| got +%= try Sum.weights(a);
        const cw = try alloc.alloc(u16, fx.GDN_C * 4);
        defer alloc.free(cw);
        fx.gdn.convW(cw[0 .. fx.GDN_C * 4]);
        got +%= Sum.of(u16, cw);
        var al: [fx.GDN_HV]u16 = undefined;
        fx.gdn.aLog(&al);
        got +%= Sum.of(u16, &al);
        var dt: [fx.GDN_HV]u16 = undefined;
        fx.gdn.dtBias(&dt);
        got +%= Sum.of(u16, &dt);
        var nw: [fx.GDN_DV]u16 = undefined;
        fx.gdn.normW(&nw);
        got +%= Sum.of(u16, &nw);
        const cs0 = try alloc.alloc(u16, 3 * fx.GDN_C);
        defer alloc.free(cs0);
        fx.gdn.convState0(cs0[0 .. 3 * fx.GDN_C]);
        got +%= Sum.of(u16, cs0);
        const st0 = try alloc.alloc(f32, fx.GDN_HV * fx.GDN_DV * fx.GDN_DK);
        defer alloc.free(st0);
        fx.gdn.state0(st0[0 .. fx.GDN_HV * fx.GDN_DV * fx.GDN_DK]);
        got +%= Sum.ofF32(st0);
        const x = try alloc.alloc(u16, fx.ROWS * fx.H);
        defer alloc.free(x);
        fx.gdn.input(x[0 .. fx.ROWS * fx.H]);
        got +%= Sum.of(u16, x);
        try std.testing.expectEqual(fx.gdn.inputs_sum, got);
    }

    // Attention inputs checksum
    {
        var got: u64 = 0;
        for ([_]fx.Affine{ fx.attn.q_proj, fx.attn.k_proj, fx.attn.v_proj, fx.attn.idx_qk, fx.attn.o_proj }) |a| got +%= try Sum.weights(a);
        var qd: [fx.ATTN_HD]u16 = undefined;
        var kd: [fx.ATTN_HD]u16 = undefined;
        fx.attn.qNormDelta(&qd);
        fx.attn.kNormDelta(&kd);
        got +%= Sum.of(u16, &qd) +% Sum.of(u16, &kd);
        const x = try alloc.alloc(u16, fx.ROWS * fx.H);
        defer alloc.free(x);
        fx.attn.input(x[0 .. fx.ROWS * fx.H]);
        got +%= Sum.of(u16, x);
        const pk = try alloc.alloc(u16, fx.ATTN_HKV * fx.ATTN_PAST_P2 * fx.ATTN_HD);
        defer alloc.free(pk);
        fx.attn.pastK(pk[0 .. fx.ATTN_HKV * fx.ATTN_PAST_P2 * fx.ATTN_HD]);
        got +%= Sum.of(u16, pk);
        const pv = try alloc.alloc(u16, fx.ATTN_HKV * fx.ATTN_PAST_P2 * fx.ATTN_HD);
        defer alloc.free(pv);
        fx.attn.pastV(pv[0 .. fx.ATTN_HKV * fx.ATTN_PAST_P2 * fx.ATTN_HD]);
        got +%= Sum.of(u16, pv);
        try std.testing.expectEqual(fx.attn.inputs_sum, got);
    }

    // LM head inputs checksum
    {
        var got: u64 = try Sum.weights(fx.lm_head.proj);
        const x = try alloc.alloc(u16, fx.ROWS * fx.H);
        defer alloc.free(x);
        fx.lm_head.input(x[0 .. fx.ROWS * fx.H]);
        got +%= Sum.of(u16, x);
        try std.testing.expectEqual(fx.lm_head.inputs_sum, got);
    }
}

test "gpu-oq4e-gdn-attn-lm-parity: GDN recurrent block 0-ULP vs stock MLX 0.33.0 (1..16 rows)" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    if (!nax(&ctx)) return error.SkipZigTest;

    var arena = try ctx.createArena(128 * 1024 * 1024);
    defer arena.deinit();

    const w_qkv = try allocAffine(&arena, fx.gdn.in_qkv);
    const w_z = try allocAffine(&arena, fx.gdn.in_z);
    const w_b = try allocAffine(&arena, fx.gdn.in_b);
    const w_a = try allocAffine(&arena, fx.gdn.in_a);
    const w_out = try allocAffine(&arena, fx.gdn.out_proj);

    const conv_w = try arena.allocTensor(&.{ fx.GDN_C, 4 }, .bfloat16);
    fx.gdn.convW(conv_w.hostSlice(u16).?[0 .. fx.GDN_C * 4]);
    const a_log = try arena.allocTensor(&.{fx.GDN_HV}, .bfloat16);
    fx.gdn.aLog(a_log.hostSlice(u16).?[0..fx.GDN_HV]);
    const dt_bias = try arena.allocTensor(&.{fx.GDN_HV}, .bfloat16);
    fx.gdn.dtBias(dt_bias.hostSlice(u16).?[0..fx.GDN_HV]);
    const norm_w = try arena.allocTensor(&.{fx.GDN_DV}, .bfloat16);
    fx.gdn.normW(norm_w.hostSlice(u16).?[0..fx.GDN_DV]);

    const x_all = try arena.allocTensor(&.{ fx.ROWS, fx.H }, .bfloat16);
    fx.gdn.input(x_all.hostSlice(u16).?[0 .. fx.ROWS * fx.H]);

    const conv_state_init = try arena.allocTensor(&.{ 3, fx.GDN_C }, .bfloat16);
    fx.gdn.convState0(conv_state_init.hostSlice(u16).?[0 .. 3 * fx.GDN_C]);
    const state_init = try arena.allocTensor(&.{ fx.GDN_HV, fx.GDN_DV, fx.GDN_DK }, .float32);
    fx.gdn.state0(state_init.hostSlice(f32).?[0 .. fx.GDN_HV * fx.GDN_DV * fx.GDN_DK]);

    const conv_in = try arena.allocTensor(&.{ 3, fx.GDN_C }, .bfloat16);
    const conv_out = try arena.allocTensor(&.{ 3, fx.GDN_C }, .bfloat16);
    const state_io = try arena.allocTensor(&.{ fx.GDN_HV, fx.GDN_DV, fx.GDN_DK }, .float32);
    const state_out_oop = try arena.allocTensor(&.{ fx.GDN_HV, fx.GDN_DV, fx.GDN_DK }, .float32);
    const y_qkv = try arena.allocTensor(&.{ fx.ROWS, fx.GDN_C }, .bfloat16);
    const y_z = try arena.allocTensor(&.{ fx.ROWS, fx.GDN_HV * fx.GDN_DV }, .bfloat16);
    const y_b = try arena.allocTensor(&.{ fx.ROWS, fx.GDN_HV }, .bfloat16);
    const y_a = try arena.allocTensor(&.{ fx.ROWS, fx.GDN_HV }, .bfloat16);
    const y_gated = try arena.allocTensor(&.{ fx.ROWS, fx.GDN_HV * fx.GDN_DV }, .bfloat16);
    const y_out = try arena.allocTensor(&.{ fx.ROWS, fx.H }, .bfloat16);

    // Red-first check: existing multi-row affine_matmul at M=8 produces non-1-row bits vs stock.
    {
        const y_old = try arena.allocTensor(&.{ 8, fx.GDN_C }, .bfloat16);
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        _ = try nax_bf16.affine_matmul.encodeAffineMatmul(
            &ctx.dev,
            &ctx.pipelines,
            &enc,
            .{ .bits = 8, .group_size = 64 },
            firstRows(x_all, 8),
            w_qkv.w_q,
            w_qkv.scales,
            w_qkv.biases,
            y_old,
            null,
        );
        enc.end();
        _ = try cb.commitAndWait();
        const old_diff = fx.differing(y_old.hostSlice(u16).?, fx.gdn.qkv[0 .. 8 * fx.GDN_C]);
        try std.testing.expect(old_diff > 0);
    }

    var total_wrong: usize = 0;
    for (fx.ROW_COUNTS, 0..) |m, step_idx| {
        // Test disjoint conv_out (required race-free) with BOTH in-place state_out == state_in
        // and out-of-place state_out != state_in.
        for ([_]bool{ true, false }) |state_inplace| {
            @memcpy(conv_in.hostSlice(u16).?, conv_state_init.hostSlice(u16).?);
            @memset(conv_out.hostSlice(u16).?, 0);
            @memcpy(state_io.hostSlice(f32).?, state_init.hostSlice(f32).?);
            if (!state_inplace) @memset(state_out_oop.hostSlice(f32).?, 0);
            const st_dst = if (state_inplace) state_io else state_out_oop;

            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            _ = try rq.encodeGroup4Q8G64(ctx.dev, &ctx.pipelines, &enc, .{
                .x_in = firstRows(x_all, m),
                .m0 = w_qkv.asWeights(),
                .m1 = w_z.asWeights(),
                .m2 = w_b.asWeights(),
                .m3 = w_a.asWeights(),
                .y0 = firstRows(y_qkv, m),
                .y1 = firstRows(y_z, m),
                .y2 = firstRows(y_b, m),
                .y3 = firstRows(y_a, m),
            });
            enc.memoryBarrierBuffers();
            _ = try gdn.encodeOq4eDecodeStep(ctx.dev, &ctx.pipelines, &enc, .{
                .qkv = firstRows(y_qkv, m),
                .z_in = firstRows(y_z, m),
                .b_in = firstRows(y_b, m),
                .a_in = firstRows(y_a, m),
                .conv_state = conv_in,
                .conv_w = conv_w,
                .a_log = a_log,
                .dt_bias = dt_bias,
                .state_in = state_io,
                .norm_w = norm_w,
                .conv_out = conv_out,
                .state_out = st_dst,
                .out = firstRows(y_gated, m),
                .eps = fx.EPS,
            });
            enc.memoryBarrierBuffers();
            _ = try rq.encodeQ8G64(ctx.dev, &ctx.pipelines, &enc, .{
                .x_in = firstRows(y_gated, m),
                .w_q = w_out.w_q,
                .scales = w_out.scales,
                .biases = w_out.biases,
                .y_out = firstRows(y_out, m),
            });
            enc.end();
            _ = try cb.commitAndWait();

            total_wrong += checkDiff("gdn.qkv", m, firstRows(y_qkv, m), fx.gdn.qkv[0 .. m * fx.GDN_C]);
            total_wrong += checkDiff("gdn.z", m, firstRows(y_z, m), fx.gdn.z[0 .. m * fx.GDN_HV * fx.GDN_DV]);
            total_wrong += checkDiff("gdn.b", m, firstRows(y_b, m), fx.gdn.b[0 .. m * fx.GDN_HV]);
            total_wrong += checkDiff("gdn.a", m, firstRows(y_a, m), fx.gdn.a[0 .. m * fx.GDN_HV]);
            total_wrong += checkDiff("gdn.gated", m, firstRows(y_gated, m), fx.gdn.gated[0 .. m * fx.GDN_HV * fx.GDN_DV]);
            total_wrong += checkDiff("gdn.output", m, firstRows(y_out, m), fx.gdn.output[0 .. m * fx.H]);

            const got_conv_sha = fx.sha256Bytes(std.mem.sliceAsBytes(conv_out.hostSlice(u16).?));
            const got_state_sha = fx.sha256Bytes(std.mem.sliceAsBytes(st_dst.hostSlice(f32).?));
            try std.testing.expectEqualSlices(u8, fx.gdn.convSha256(step_idx), &got_conv_sha);
            try std.testing.expectEqualSlices(u8, fx.gdn.stateSha256(step_idx), &got_state_sha);
        }
    }
    try std.testing.expectEqual(@as(usize, 0), total_wrong);
}

test "gpu-oq4e-gdn-attn-lm-parity: full attention dense block 0-ULP vs stock MLX 0.33.0 (Plan 1 & Plan 2, 1..16 rows)" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    if (!nax(&ctx)) return error.SkipZigTest;

    var arena = try ctx.createArena(160 * 1024 * 1024);
    defer arena.deinit();

    const w_q = try allocAffine(&arena, fx.attn.q_proj);
    const w_k = try allocAffine(&arena, fx.attn.k_proj);
    const w_v = try allocAffine(&arena, fx.attn.v_proj);
    const w_i = try allocAffine(&arena, fx.attn.idx_qk);
    const w_o = try allocAffine(&arena, fx.attn.o_proj);

    const q_scale = try arena.allocTensor(&.{fx.ATTN_HD}, .float32);
    fx.attn.qScaleF32(q_scale.hostSlice(f32).?[0..fx.ATTN_HD]);
    const k_scale = try arena.allocTensor(&.{fx.ATTN_HD}, .float32);
    fx.attn.kScaleF32(k_scale.hostSlice(f32).?[0..fx.ATTN_HD]);
    const inv_freq = try arena.allocTensor(&.{fx.ATTN_ROT / 2}, .float32);
    fx.attn.invFreq(inv_freq.hostSlice(f32).?[0 .. fx.ATTN_ROT / 2]);

    const x_all = try arena.allocTensor(&.{ fx.ROWS, fx.H }, .bfloat16);
    fx.attn.input(x_all.hostSlice(u16).?[0 .. fx.ROWS * fx.H]);

    const past_k_src = try std.testing.allocator.alloc(u16, fx.ATTN_HKV * fx.ATTN_PAST_P2 * fx.ATTN_HD);
    defer std.testing.allocator.free(past_k_src);
    fx.attn.pastK(past_k_src[0 .. fx.ATTN_HKV * fx.ATTN_PAST_P2 * fx.ATTN_HD]);
    const past_v_src = try std.testing.allocator.alloc(u16, fx.ATTN_HKV * fx.ATTN_PAST_P2 * fx.ATTN_HD);
    defer std.testing.allocator.free(past_v_src);
    fx.attn.pastV(past_v_src[0 .. fx.ATTN_HKV * fx.ATTN_PAST_P2 * fx.ATTN_HD]);

    const kv_max_seq: usize = fx.ATTN_PAST_P2 + fx.ROWS;
    const kv_k_cache = try arena.allocTensor(&.{ 1, fx.ATTN_HKV, @intCast(kv_max_seq), fx.ATTN_HD }, .bfloat16);
    const kv_v_cache = try arena.allocTensor(&.{ 1, fx.ATTN_HKV, @intCast(kv_max_seq), fx.ATTN_HD }, .bfloat16);

    const y_q = try arena.allocTensor(&.{ fx.ROWS, fx.ATTN_HQ * 2 * fx.ATTN_HD }, .bfloat16);
    const y_k = try arena.allocTensor(&.{ fx.ROWS, fx.ATTN_HKV * fx.ATTN_HD }, .bfloat16);
    const y_v = try arena.allocTensor(&.{ fx.ROWS, fx.ATTN_HKV * fx.ATTN_HD }, .bfloat16);
    const y_i = try arena.allocTensor(&.{ fx.ROWS, (fx.IDX_NH + fx.IDX_KVH) * fx.IDX_HD }, .bfloat16);
    const gate_sig = try arena.allocTensor(&.{ fx.ROWS, fx.ATTN_HQ * fx.ATTN_HD }, .bfloat16);
    const sdpa_out = try arena.allocTensor(&.{ fx.ROWS, fx.ATTN_HQ * fx.ATTN_HD }, .bfloat16);
    const br_out = try arena.allocTensor(&.{ fx.ROWS, fx.H }, .bfloat16);

    const sc_maxs = try arena.allocTensor(&.{fx.ROWS * fx.ATTN_HQ * qsa.qsa_unified.DENSE_SDPA_P2_BLOCKS}, .float32);
    const sc_sums = try arena.allocTensor(&.{fx.ROWS * fx.ATTN_HQ * qsa.qsa_unified.DENSE_SDPA_P2_BLOCKS}, .float32);
    const sc_p1_outs = try arena.allocTensor(&.{fx.ROWS * fx.ATTN_HQ * fx.ATTN_HD * 32}, .float32);
    const sc_p2_parts = try arena.allocTensor(&.{fx.ROWS * fx.ATTN_HQ * qsa.qsa_unified.DENSE_SDPA_P2_BLOCKS * fx.ATTN_HD}, .bfloat16);

    const sdpa_scale: f32 = @floatCast(1.0 / @sqrt(@as(f64, fx.ATTN_HD)));
    var total_wrong: usize = 0;

    // Red-first check: rounding (1 + q_norm_delta) to BF16 fails stock parity!
    {
        const bad_q_scale = try arena.allocTensor(&.{fx.ATTN_HD}, .float32);
        var qd: [fx.ATTN_HD]u16 = undefined;
        fx.attn.qNormDelta(&qd);
        for (qd, 0..) |v, i| {
            const sum_bf16 = qs.f32ToBf16(1.0 + fx.toF32(v));
            bad_q_scale.hostSlice(f32).?[i] = fx.toF32(sum_bf16);
        }
        const q_rot1 = try arena.allocTensor(&.{ 1, fx.ATTN_HQ, 1, fx.ATTN_HD }, .bfloat16);
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        _ = try rq.encodeGroup4Q8G64(ctx.dev, &ctx.pipelines, &enc, .{
            .x_in = firstRows(x_all, 1),
            .m0 = w_q.asWeights(),
            .m1 = w_k.asWeights(),
            .m2 = w_v.asWeights(),
            .m3 = w_i.asWeights(),
            .y0 = firstRows(y_q, 1),
            .y1 = firstRows(y_k, 1),
            .y2 = firstRows(y_v, 1),
            .y3 = firstRows(y_i, 1),
        });
        enc.memoryBarrierBuffers();
        _ = try qsa.encodeOq4ePrepQk(ctx.dev, &ctx.pipelines, &enc, .{
            .q_proj = firstRows(y_q, 1),
            .k_proj = firstRows(y_k, 1),
            .v_proj = firstRows(y_v, 1),
            .q_scale = bad_q_scale,
            .k_scale = k_scale,
            .inv_freq = inv_freq,
            .queries = q_rot1,
            .kv_k_cache = kv_k_cache,
            .kv_v_cache = kv_v_cache,
            .gate_sig = firstRows(gate_sig, 1),
            .kv_pos = fx.ATTN_PAST_P1,
            .eps = fx.EPS,
        });
        enc.end();
        _ = try cb.commitAndWait();
        var bad_diffs: usize = 0;
        const got_q1 = q_rot1.hostSlice(u16).?;
        for (0..fx.ATTN_HQ) |h| {
            const want_off = (h * fx.ROWS + 0) * fx.ATTN_HD;
            bad_diffs += fx.differing(got_q1[h * fx.ATTN_HD ..][0..fx.ATTN_HD], fx.attn.plan1.queries[want_off..][0..fx.ATTN_HD]);
        }
        try std.testing.expect(bad_diffs > 0);
    }

    const plans = [_]struct {
        past: usize,
        ref_rows: usize,
        ms: []const usize,
        queries: []const u16,
        keys: []const u16,
        gated: []const u16,
        output: []const u16,
        sdpa_label: []const u8,
        out_label: []const u8,
    }{
        .{ .past = fx.ATTN_PAST_SHORT, .ref_rows = fx.ROWS, .ms = &fx.ROW_COUNTS, .queries = fx.attn.short_p1.queries, .keys = fx.attn.short_p1.keys, .gated = fx.attn.short_p1.gated, .output = fx.attn.short_p1.output, .sdpa_label = "short_p1.sdpa_out", .out_label = "short_p1.br_out" },
        .{ .past = fx.ATTN_PAST_P1, .ref_rows = fx.ROWS, .ms = &fx.ROW_COUNTS, .queries = fx.attn.plan1.queries, .keys = fx.attn.plan1.keys, .gated = fx.attn.plan1.gated, .output = fx.attn.plan1.output, .sdpa_label = "plan1.sdpa_out", .out_label = "plan1.br_out" },
        .{ .past = fx.ATTN_PAST_STRADDLE, .ref_rows = fx.ATTN_STRADDLE_ROWS, .ms = &.{fx.ATTN_STRADDLE_ROWS}, .queries = fx.attn.straddle.queries, .keys = fx.attn.straddle.keys, .gated = fx.attn.straddle.gated, .output = fx.attn.straddle.output, .sdpa_label = "straddle.sdpa_out", .out_label = "straddle.br_out" },
        .{ .past = fx.ATTN_PAST_P2, .ref_rows = fx.ROWS, .ms = &fx.ROW_COUNTS, .queries = fx.attn.plan2.queries, .keys = fx.attn.plan2.keys, .gated = fx.attn.plan2.gated, .output = fx.attn.plan2.output, .sdpa_label = "plan2.sdpa_out", .out_label = "plan2.br_out" },
    };

    for (plans) |pl| {
        for (pl.ms) |m| {
            // Reset past KV cache
            const kk = kv_k_cache.hostSlice(u16).?;
            const vv = kv_v_cache.hostSlice(u16).?;
            for (0..fx.ATTN_HKV) |kvh| {
                const src_off = kvh * fx.ATTN_PAST_P2 * fx.ATTN_HD;
                const dst_off = kvh * kv_max_seq * fx.ATTN_HD;
                @memcpy(kk[dst_off..][0 .. pl.past * fx.ATTN_HD], past_k_src[src_off..][0 .. pl.past * fx.ATTN_HD]);
                @memcpy(vv[dst_off..][0 .. pl.past * fx.ATTN_HD], past_v_src[src_off..][0 .. pl.past * fx.ATTN_HD]);
            }

            const q_rot = try arena.allocTensor(&.{ 1, fx.ATTN_HQ, @intCast(m), fx.ATTN_HD }, .bfloat16);

            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            _ = try rq.encodeGroup4Q8G64(ctx.dev, &ctx.pipelines, &enc, .{
                .x_in = firstRows(x_all, m),
                .m0 = w_q.asWeights(),
                .m1 = w_k.asWeights(),
                .m2 = w_v.asWeights(),
                .m3 = w_i.asWeights(),
                .y0 = firstRows(y_q, m),
                .y1 = firstRows(y_k, m),
                .y2 = firstRows(y_v, m),
                .y3 = firstRows(y_i, m),
            });
            enc.memoryBarrierBuffers();
            _ = try qsa.encodeOq4ePrepQk(ctx.dev, &ctx.pipelines, &enc, .{
                .q_proj = firstRows(y_q, m),
                .k_proj = firstRows(y_k, m),
                .v_proj = firstRows(y_v, m),
                .q_scale = q_scale,
                .k_scale = k_scale,
                .inv_freq = inv_freq,
                .queries = q_rot,
                .kv_k_cache = kv_k_cache,
                .kv_v_cache = kv_v_cache,
                .gate_sig = firstRows(gate_sig, m),
                .kv_pos = @intCast(pl.past),
                .eps = fx.EPS,
            });
            enc.memoryBarrierBuffers();
            _ = try qsa.encodeDenseSdpaUnified(ctx.dev, &ctx.pipelines, &enc, .{
                .queries = q_rot,
                .kv_k_cache = kv_k_cache,
                .kv_v_cache = kv_v_cache,
                .gate_in = firstRows(gate_sig, m),
                .out = firstRows(sdpa_out, m),
                .n_keys = @intCast(pl.past + m),
                .scale = sdpa_scale,
                .epilogue = .bf16,
                .gate_mode = .pre_sigmoid_bf16,
                .scratch = .{
                    .maxs = sc_maxs,
                    .sums = sc_sums,
                    .p1_outs = sc_p1_outs,
                    .p2_partials = sc_p2_parts,
                },
            });
            enc.memoryBarrierBuffers();
            _ = try rq.encodeQ8G64(ctx.dev, &ctx.pipelines, &enc, .{
                .x_in = firstRows(sdpa_out, m),
                .w_q = w_o.w_q,
                .scales = w_o.scales,
                .biases = w_o.biases,
                .y_out = firstRows(br_out, m),
            });
            enc.end();
            _ = try cb.commitAndWait();

            total_wrong += checkDiff("attn.q_out", m, firstRows(y_q, m), fx.attn.q_out[0 .. m * fx.ATTN_HQ * 2 * fx.ATTN_HD]);
            total_wrong += checkDiff("attn.k_out", m, firstRows(y_k, m), fx.attn.k_out[0 .. m * fx.ATTN_HKV * fx.ATTN_HD]);
            total_wrong += checkDiff("attn.v_out", m, firstRows(y_v, m), fx.attn.v_out[0 .. m * fx.ATTN_HKV * fx.ATTN_HD]);
            total_wrong += checkDiff("attn.idx_out", m, firstRows(y_i, m), fx.attn.idx_out[0 .. m * (fx.IDX_NH + fx.IDX_KVH) * fx.IDX_HD]);
            total_wrong += checkDiff("attn.gate_sig", m, firstRows(gate_sig, m), fx.attn.gate_sig[0 .. m * fx.ATTN_HQ * fx.ATTN_HD]);

            // Check queries [1, HQ, m, D] and appended keys in kv_k_cache
            const got_q = q_rot.hostSlice(u16).?;
            for (0..fx.ATTN_HQ) |h| {
                for (0..m) |r| {
                    const got_off = (h * m + r) * fx.ATTN_HD;
                    const want_off = (h * pl.ref_rows + r) * fx.ATTN_HD;
                    total_wrong += fx.differing(got_q[got_off..][0..fx.ATTN_HD], pl.queries[want_off..][0..fx.ATTN_HD]);
                }
            }
            for (0..fx.ATTN_HKV) |kvh| {
                for (0..m) |r| {
                    const got_off = (kvh * kv_max_seq + pl.past + r) * fx.ATTN_HD;
                    const want_off = (kvh * pl.ref_rows + r) * fx.ATTN_HD;
                    total_wrong += fx.differing(kk[got_off..][0..fx.ATTN_HD], pl.keys[want_off..][0..fx.ATTN_HD]);
                }
            }

            total_wrong += checkDiff(pl.sdpa_label, m, firstRows(sdpa_out, m), pl.gated[0 .. m * fx.ATTN_HQ * fx.ATTN_HD]);
            total_wrong += checkDiff(pl.out_label, m, firstRows(br_out, m), pl.output[0 .. m * fx.H]);
        }
    }
    try std.testing.expectEqual(@as(usize, 0), total_wrong);
}

test "gpu-oq4e-gdn-attn-lm-parity: LM head Q6-G64 0-ULP vs stock MLX 0.33.0 (BF16 & direct F32, 1..16 rows)" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    if (!nax(&ctx)) return error.SkipZigTest;

    var arena = try ctx.createArena(64 * 1024 * 1024);
    defer arena.deinit();

    const w_lm = try allocAffine(&arena, fx.lm_head.proj);
    const x_all = try arena.allocTensor(&.{ fx.ROWS, fx.H }, .bfloat16);
    fx.lm_head.input(x_all.hostSlice(u16).?[0 .. fx.ROWS * fx.H]);
    const y_bf16 = try arena.allocTensor(&.{ fx.ROWS, fx.LM_VOCAB }, .bfloat16);
    const y_f32 = try arena.allocTensor(&.{ fx.ROWS, fx.LM_VOCAB }, .float32);

    var total_wrong: usize = 0;
    for (fx.ROW_COUNTS) |m| {
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        _ = try rq.encodeQ6G64(ctx.dev, &ctx.pipelines, &enc, .{
            .x_in = firstRows(x_all, m),
            .w_q = w_lm.w_q,
            .scales = w_lm.scales,
            .biases = w_lm.biases,
            .y_out = firstRows(y_bf16, m),
        });
        _ = try rq.encodeQ6G64(ctx.dev, &ctx.pipelines, &enc, .{
            .x_in = firstRows(x_all, m),
            .w_q = w_lm.w_q,
            .scales = w_lm.scales,
            .biases = w_lm.biases,
            .y_out = firstRows(y_f32, m),
        });
        enc.end();
        _ = try cb.commitAndWait();

        const want = fx.lm_head.logits[0 .. m * fx.LM_VOCAB];
        total_wrong += checkDiff("lm_head.bf16", m, firstRows(y_bf16, m), want);
        // Direct F32 store must be bit-identical to widening BF16->F32
        const f32s = y_f32.hostSlice(f32).?[0 .. m * fx.LM_VOCAB];
        for (f32s, want) |got_f, want_bf16| {
            const want_bits: u32 = @as(u32, want_bf16) << 16;
            const got_bits: u32 = @bitCast(got_f);
            if (got_bits != want_bits) total_wrong += 1;
        }
    }
    try std.testing.expectEqual(@as(usize, 0), total_wrong);
}

fn tailSplitMix64(state: *u64) u64 {
    state.* +%= 0x9e3779b97f4a7c15;
    var z = state.*;
    z = (z ^ (z >> 30)) *% 0xbf58476d1ce4e5b9;
    z = (z ^ (z >> 27)) *% 0x94d049bb133111eb;
    return z ^ (z >> 31);
}

fn fillExactDyadicX(dst: []u16, seed: u64) void {
    var st = seed;
    for (dst) |*v| {
        const idx: i32 = @as(i32, @intCast(tailSplitMix64(&st) % 9)) - 4; // [-4..4] exact integer
        v.* = qs.f32ToBf16(@floatFromInt(idx));
    }
}

fn fillExactDyadicAffine(arena: *qs.Arena, comptime bits: u32, n: usize, k: usize, seed: u64) !AffineTensors {
    const w_cols: usize = (k * bits) / 32;
    const g_cols: usize = k / 64;
    const w = try arena.allocTensor(&.{ @intCast(n), @intCast(w_cols) }, .uint32);
    const s = try arena.allocTensor(&.{ @intCast(n), @intCast(g_cols) }, .bfloat16);
    const b = try arena.allocTensor(&.{ @intCast(n), @intCast(g_cols) }, .bfloat16);
    var st = seed;
    for (w.hostSlice(u32).?) |*v| v.* = @truncate(tailSplitMix64(&st));
    const scale_lut = [_]f32{ 0.0625, 0.125, 0.25, 0.5 };
    const bias_lut = [_]f32{ -1.0, -0.5, -0.25, 0.0, 0.25, 0.5 };
    for (s.hostSlice(u16).?) |*v| v.* = qs.f32ToBf16(scale_lut[tailSplitMix64(&st) % scale_lut.len]);
    for (b.hostSlice(u16).?) |*v| v.* = qs.f32ToBf16(bias_lut[tailSplitMix64(&st) % bias_lut.len]);
    return .{ .w_q = w, .scales = s, .biases = b };
}

fn cpuRefAffineQmv(
    comptime bits: u32,
    m: usize,
    n: usize,
    k: usize,
    x_bf16: []const u16,
    w_u32: []const u32,
    scales_bf16: []const u16,
    biases_bf16: []const u16,
    out_bf16: []u16,
) void {
    const w_row_bytes: usize = (k * bits) / 8;
    const g_cols: usize = k / 64;
    const w_bytes = std.mem.sliceAsBytes(w_u32);
    for (0..m) |r| {
        for (0..n) |c| {
            var acc: f32 = 0.0;
            const row_w = w_bytes[c * w_row_bytes ..][0..w_row_bytes];
            for (0..g_cols) |g| {
                const sv = fx.toF32(scales_bf16[c * g_cols + g]);
                const bv = fx.toF32(biases_bf16[c * g_cols + g]);
                var gdot: f32 = 0.0;
                var gsum: f32 = 0.0;
                for (0..64) |gi| {
                    const ki = g * 64 + gi;
                    const xv = fx.toF32(x_bf16[r * k + ki]);
                    const q_val: u32 = if (bits == 8)
                        row_w[ki]
                    else blk: {
                        const bit_off = ki * 6;
                        const bo = bit_off >> 3;
                        const sh: u4 = @intCast(bit_off & 7);
                        const lo_byte: u16 = row_w[bo];
                        const hi_byte: u16 = if (bo + 1 < w_row_bytes) row_w[bo + 1] else 0;
                        const word: u16 = lo_byte | (hi_byte << 8);
                        break :blk (word >> sh) & 0x3f;
                    };
                    gdot += xv * @as(f32, @floatFromInt(q_val));
                    gsum += xv;
                }
                acc += sv * gdot + gsum * bv;
            }
            out_bf16[r * n + c] = qs.f32ToBf16(acc);
        }
    }
}

test "gpu-oq4e-gdn-attn-lm-parity: RowExact scalar-tail (n_out % RPS != 0) 0-ULP vs exact CPU & stock MLX M=1" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    if (!nax(&ctx)) return error.SkipZigTest;

    var arena = try ctx.createArena(64 * 1024 * 1024);
    defer arena.deinit();

    const K: usize = 512;
    const MAX_M: usize = 6; // rows 0..m-1 active; rows m..MAX_M-1 canary sentinel
    const MS = [_]usize{ 1, 2, 3, 4, 5 };
    const CANARY_U16: u16 = 0xDEAD;
    const CANARY_F32_BITS: u32 = 0xDEAD0000;
    const CANARY_F32: f32 = @bitCast(CANARY_F32_BITS);

    const x_exact = try arena.allocTensor(&.{ MAX_M, K }, .bfloat16);
    fillExactDyadicX(x_exact.hostSlice(u16).?, 0xC001);

    const x_rand = try arena.allocTensor(&.{ MAX_M, K }, .bfloat16);
    {
        var st: u64 = 0xC002;
        for (x_rand.hostSlice(u16).?) |*v| {
            const signed_v: i32 = @as(i32, @intCast(tailSplitMix64(&st) % 4096)) - 2048;
            v.* = qs.f32ToBf16(@as(f32, @floatFromInt(signed_v)) * 0x1p-10);
        }
    }
    const x_one = try arena.allocTensor(&.{ 1, K }, .bfloat16);

    var total_wrong: usize = 0;

    // 1. Single Q8-G64 (`RPS=1` at M=1, `RPS=2` at M=2..5): odd `n_out in {5, 13}` hits `store_row_tail`.
    for ([_]usize{ 5, 13 }) |n_out| {
        const w_ex = try fillExactDyadicAffine(&arena, 8, n_out, K, 0xD100 + n_out);
        const a_rnd: fx.Affine = .{ .seed = 0xE100 + n_out, .bits = 8, .group = 64, .unit = 0x1p-10, .n = n_out, .k = K };
        const w_rnd = try allocAffine(&arena, a_rnd);

        const cpu_ref = try std.testing.allocator.alloc(u16, MAX_M * n_out);
        defer std.testing.allocator.free(cpu_ref);
        cpuRefAffineQmv(8, MAX_M, n_out, K, x_exact.hostSlice(u16).?, w_ex.w_q.hostSlice(u32).?, w_ex.scales.hostSlice(u16).?, w_ex.biases.hostSlice(u16).?, cpu_ref);

        const stock_ref = try std.testing.allocator.alloc(u16, MAX_M * n_out);
        defer std.testing.allocator.free(stock_ref);
        const y_one = try arena.allocTensor(&.{ 1, @intCast(n_out) }, .bfloat16);
        for (0..MAX_M) |r| {
            @memcpy(x_one.hostSlice(u16).?, x_rand.hostSlice(u16).?[r * K ..][0..K]);
            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            _ = try nax_bf16.affine_matmul.encodeAffineMatmul(&ctx.dev, &ctx.pipelines, &enc, .{ .bits = 8, .group_size = 64 }, x_one, w_rnd.w_q, w_rnd.scales, w_rnd.biases, y_one, null);
            enc.end();
            _ = try cb.commitAndWait();
            @memcpy(stock_ref[r * n_out ..][0..n_out], y_one.hostSlice(u16).?);
        }

        const y_ex = try arena.allocTensor(&.{ MAX_M, @intCast(n_out) }, .bfloat16);
        const y_rnd = try arena.allocTensor(&.{ MAX_M, @intCast(n_out) }, .bfloat16);
        for (MS) |m| {
            @memset(y_ex.hostSlice(u16).?, CANARY_U16);
            @memset(y_rnd.hostSlice(u16).?, CANARY_U16);
            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            _ = try rq.encodeQ8G64(ctx.dev, &ctx.pipelines, &enc, .{
                .x_in = firstRows(x_exact, m),
                .w_q = w_ex.w_q,
                .scales = w_ex.scales,
                .biases = w_ex.biases,
                .y_out = firstRows(y_ex, m),
            });
            _ = try rq.encodeQ8G64(ctx.dev, &ctx.pipelines, &enc, .{
                .x_in = firstRows(x_rand, m),
                .w_q = w_rnd.w_q,
                .scales = w_rnd.scales,
                .biases = w_rnd.biases,
                .y_out = firstRows(y_rnd, m),
            });
            enc.end();
            _ = try cb.commitAndWait();

            total_wrong += checkDiff("tail.q8_single.cpu_exact", m, firstRows(y_ex, m), cpu_ref[0 .. m * n_out]);
            total_wrong += checkDiff("tail.q8_single.stock_m1", m, firstRows(y_rnd, m), stock_ref[0 .. m * n_out]);
            for (y_ex.hostSlice(u16).?[m * n_out ..]) |c| try std.testing.expectEqual(CANARY_U16, c);
            for (y_rnd.hostSlice(u16).?[m * n_out ..]) |c| try std.testing.expectEqual(CANARY_U16, c);
        }
    }

    // 2. Single Q6-G64 (`RPS=4` across M=1..5, both BF16 & direct F32): `n_out in {5, 6, 7, 15}` hits every `store_row_tail` branch.
    //    `affine_matmul` retired Q6-G64 unaligned `qmv_fast[1]` (served Q6-G64 `lm_head` has N=248320 % 64 == 0),
    //    so compute the stock M=1 reference on an 8-aligned padded weight matrix (`n_pad`) and slice rows `0..n_out-1`.
    for ([_]usize{ 5, 6, 7, 15 }) |n_out| {
        const n_pad: usize = (n_out + 7) & ~@as(usize, 7);
        const w_ex = try fillExactDyadicAffine(&arena, 6, n_out, K, 0xD200 + n_out);
        const a_rnd: fx.Affine = .{ .seed = 0xE200 + n_out, .bits = 6, .group = 64, .unit = 0x1p-10, .n = n_pad, .k = K };
        const w_rnd_pad = try allocAffine(&arena, a_rnd);
        const w_rnd: AffineTensors = .{
            .w_q = firstRows(w_rnd_pad.w_q, n_out),
            .scales = firstRows(w_rnd_pad.scales, n_out),
            .biases = firstRows(w_rnd_pad.biases, n_out),
        };

        try std.testing.expectError(
            error.UnsupportedFormat,
            nax_bf16.affine_matmul.planAffineMatmul(
                nax_bf16.affine_matmul.DeviceProfile.fromDevice(&ctx.dev),
                .{ .bits = 6, .group_size = 64 },
                1,
                @intCast(n_out),
                K,
                0,
                0,
            ),
        );

        const cpu_ref = try std.testing.allocator.alloc(u16, MAX_M * n_out);
        defer std.testing.allocator.free(cpu_ref);
        cpuRefAffineQmv(6, MAX_M, n_out, K, x_exact.hostSlice(u16).?, w_ex.w_q.hostSlice(u32).?, w_ex.scales.hostSlice(u16).?, w_ex.biases.hostSlice(u16).?, cpu_ref);

        const stock_ref = try std.testing.allocator.alloc(u16, MAX_M * n_out);
        defer std.testing.allocator.free(stock_ref);
        const y_one = try arena.allocTensor(&.{ 1, @intCast(n_pad) }, .bfloat16);
        for (0..MAX_M) |r| {
            @memcpy(x_one.hostSlice(u16).?, x_rand.hostSlice(u16).?[r * K ..][0..K]);
            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            _ = try nax_bf16.affine_matmul.encodeAffineMatmul(&ctx.dev, &ctx.pipelines, &enc, .{ .bits = 6, .group_size = 64 }, x_one, w_rnd_pad.w_q, w_rnd_pad.scales, w_rnd_pad.biases, y_one, null);
            enc.end();
            _ = try cb.commitAndWait();
            @memcpy(stock_ref[r * n_out ..][0..n_out], y_one.hostSlice(u16).?[0..n_out]);
        }

        const y_ex_bf16 = try arena.allocTensor(&.{ MAX_M, @intCast(n_out) }, .bfloat16);
        const y_ex_f32 = try arena.allocTensor(&.{ MAX_M, @intCast(n_out) }, .float32);
        const y_rnd_bf16 = try arena.allocTensor(&.{ MAX_M, @intCast(n_out) }, .bfloat16);
        const y_rnd_f32 = try arena.allocTensor(&.{ MAX_M, @intCast(n_out) }, .float32);
        for (MS) |m| {
            @memset(y_ex_bf16.hostSlice(u16).?, CANARY_U16);
            @memset(y_ex_f32.hostSlice(f32).?, CANARY_F32);
            @memset(y_rnd_bf16.hostSlice(u16).?, CANARY_U16);
            @memset(y_rnd_f32.hostSlice(f32).?, CANARY_F32);
            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            _ = try rq.encodeQ6G64(ctx.dev, &ctx.pipelines, &enc, .{
                .x_in = firstRows(x_exact, m),
                .w_q = w_ex.w_q,
                .scales = w_ex.scales,
                .biases = w_ex.biases,
                .y_out = firstRows(y_ex_bf16, m),
            });
            _ = try rq.encodeQ6G64(ctx.dev, &ctx.pipelines, &enc, .{
                .x_in = firstRows(x_exact, m),
                .w_q = w_ex.w_q,
                .scales = w_ex.scales,
                .biases = w_ex.biases,
                .y_out = firstRows(y_ex_f32, m),
            });
            _ = try rq.encodeQ6G64(ctx.dev, &ctx.pipelines, &enc, .{
                .x_in = firstRows(x_rand, m),
                .w_q = w_rnd.w_q,
                .scales = w_rnd.scales,
                .biases = w_rnd.biases,
                .y_out = firstRows(y_rnd_bf16, m),
            });
            _ = try rq.encodeQ6G64(ctx.dev, &ctx.pipelines, &enc, .{
                .x_in = firstRows(x_rand, m),
                .w_q = w_rnd.w_q,
                .scales = w_rnd.scales,
                .biases = w_rnd.biases,
                .y_out = firstRows(y_rnd_f32, m),
            });
            enc.end();
            _ = try cb.commitAndWait();

            total_wrong += checkDiff("tail.q6_single.bf16.cpu_exact", m, firstRows(y_ex_bf16, m), cpu_ref[0 .. m * n_out]);
            total_wrong += checkDiff("tail.q6_single.bf16.stock_m1", m, firstRows(y_rnd_bf16, m), stock_ref[0 .. m * n_out]);
            for (y_ex_f32.hostSlice(f32).?[0 .. m * n_out], cpu_ref[0 .. m * n_out]) |got_f, want_bf16| {
                if (@as(u32, @bitCast(got_f)) != (@as(u32, want_bf16) << 16)) total_wrong += 1;
            }
            for (y_rnd_f32.hostSlice(f32).?[0 .. m * n_out], stock_ref[0 .. m * n_out]) |got_f, want_bf16| {
                if (@as(u32, @bitCast(got_f)) != (@as(u32, want_bf16) << 16)) total_wrong += 1;
            }
            for (y_ex_bf16.hostSlice(u16).?[m * n_out ..]) |c| try std.testing.expectEqual(CANARY_U16, c);
            for (y_rnd_bf16.hostSlice(u16).?[m * n_out ..]) |c| try std.testing.expectEqual(CANARY_U16, c);
            for (y_ex_f32.hostSlice(f32).?[m * n_out ..]) |c| try std.testing.expectEqual(CANARY_F32_BITS, @as(u32, @bitCast(c)));
            for (y_rnd_f32.hostSlice(f32).?[m * n_out ..]) |c| try std.testing.expectEqual(CANARY_F32_BITS, @as(u32, @bitCast(c)));
        }
    }

    // 3. Group4 Q8-G64 (`r1_rps2` RPS=2 at M=1; `r2_rps4`/`r4_rps4` RPS=4 at M=2..5):
    //    `n = (5, 6, 7, 15)` mixes rem 1/2/3 mod 4 + odd/even + multi-tile in one launch.
    {
        const G4_NS = [_]usize{ 5, 6, 7, 15 };
        var w_ex: [4]AffineTensors = undefined;
        var w_rnd: [4]AffineTensors = undefined;
        var y_ex: [4]qs.Tensor = undefined;
        var y_rnd: [4]qs.Tensor = undefined;
        var cpu_refs: [4][]u16 = undefined;
        var stock_refs: [4][]u16 = undefined;
        for (G4_NS, 0..) |n_out, idx| {
            w_ex[idx] = try fillExactDyadicAffine(&arena, 8, n_out, K, 0xD300 + idx * 17 + n_out);
            const a_rnd: fx.Affine = .{ .seed = 0xE300 + idx * 17 + n_out, .bits = 8, .group = 64, .unit = 0x1p-10, .n = n_out, .k = K };
            w_rnd[idx] = try allocAffine(&arena, a_rnd);
            y_ex[idx] = try arena.allocTensor(&.{ MAX_M, @intCast(n_out) }, .bfloat16);
            y_rnd[idx] = try arena.allocTensor(&.{ MAX_M, @intCast(n_out) }, .bfloat16);
            cpu_refs[idx] = try std.testing.allocator.alloc(u16, MAX_M * n_out);
            stock_refs[idx] = try std.testing.allocator.alloc(u16, MAX_M * n_out);
            cpuRefAffineQmv(8, MAX_M, n_out, K, x_exact.hostSlice(u16).?, w_ex[idx].w_q.hostSlice(u32).?, w_ex[idx].scales.hostSlice(u16).?, w_ex[idx].biases.hostSlice(u16).?, cpu_refs[idx]);

            const y_one = try arena.allocTensor(&.{ 1, @intCast(n_out) }, .bfloat16);
            for (0..MAX_M) |r| {
                @memcpy(x_one.hostSlice(u16).?, x_rand.hostSlice(u16).?[r * K ..][0..K]);
                var cb = try ctx.beginCommandBuffer(true);
                var enc = try cb.beginCompute();
                _ = try nax_bf16.affine_matmul.encodeAffineMatmul(&ctx.dev, &ctx.pipelines, &enc, .{ .bits = 8, .group_size = 64 }, x_one, w_rnd[idx].w_q, w_rnd[idx].scales, w_rnd[idx].biases, y_one, null);
                enc.end();
                _ = try cb.commitAndWait();
                @memcpy(stock_refs[idx][r * n_out ..][0..n_out], y_one.hostSlice(u16).?);
            }
        }
        defer for (0..4) |idx| {
            std.testing.allocator.free(cpu_refs[idx]);
            std.testing.allocator.free(stock_refs[idx]);
        };

        for (MS) |m| {
            for (0..4) |idx| {
                @memset(y_ex[idx].hostSlice(u16).?, CANARY_U16);
                @memset(y_rnd[idx].hostSlice(u16).?, CANARY_U16);
            }
            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            _ = try rq.encodeGroup4Q8G64(ctx.dev, &ctx.pipelines, &enc, .{
                .x_in = firstRows(x_exact, m),
                .m0 = w_ex[0].asWeights(),
                .m1 = w_ex[1].asWeights(),
                .m2 = w_ex[2].asWeights(),
                .m3 = w_ex[3].asWeights(),
                .y0 = firstRows(y_ex[0], m),
                .y1 = firstRows(y_ex[1], m),
                .y2 = firstRows(y_ex[2], m),
                .y3 = firstRows(y_ex[3], m),
            });
            _ = try rq.encodeGroup4Q8G64(ctx.dev, &ctx.pipelines, &enc, .{
                .x_in = firstRows(x_rand, m),
                .m0 = w_rnd[0].asWeights(),
                .m1 = w_rnd[1].asWeights(),
                .m2 = w_rnd[2].asWeights(),
                .m3 = w_rnd[3].asWeights(),
                .y0 = firstRows(y_rnd[0], m),
                .y1 = firstRows(y_rnd[1], m),
                .y2 = firstRows(y_rnd[2], m),
                .y3 = firstRows(y_rnd[3], m),
            });
            enc.end();
            _ = try cb.commitAndWait();

            for (G4_NS, 0..) |n_out, idx| {
                total_wrong += checkDiff("tail.group4.cpu_exact", m, firstRows(y_ex[idx], m), cpu_refs[idx][0 .. m * n_out]);
                total_wrong += checkDiff("tail.group4.stock_m1", m, firstRows(y_rnd[idx], m), stock_refs[idx][0 .. m * n_out]);
                for (y_ex[idx].hostSlice(u16).?[m * n_out ..]) |c| try std.testing.expectEqual(CANARY_U16, c);
                for (y_rnd[idx].hostSlice(u16).?[m * n_out ..]) |c| try std.testing.expectEqual(CANARY_U16, c);
            }
        }
    }

    try std.testing.expectEqual(@as(usize, 0), total_wrong);
}

test "gpu-oq4e-gdn-attn-lm-parity: negative OpContract guards fail closed" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    if (!nax(&ctx)) return error.SkipZigTest;

    // Boundary checks on dense SDPA plan selection (incl. 1024 straddle & >= 16384 refusal).
    try std.testing.expectEqual(@as(?qsa.DenseSdpaUnifiedPlan, .plan1), qsa.selectDenseSdpaUnifiedPlan(1, 1023, .bf16));
    try std.testing.expectEqual(@as(?qsa.DenseSdpaUnifiedPlan, .split_p1_p2), qsa.selectDenseSdpaUnifiedPlan(1020, 1025, .bf16));
    try std.testing.expectEqual(@as(?qsa.DenseSdpaUnifiedPlan, .plan2), qsa.selectDenseSdpaUnifiedPlan(1024, 16383, .bf16));
    try std.testing.expectEqual(@as(?qsa.DenseSdpaUnifiedPlan, null), qsa.selectDenseSdpaUnifiedPlan(16380, 16385, .bf16));

    var arena = try ctx.createArena(64 * 1024 * 1024);
    defer arena.deinit();
    const x_bad_m = try arena.allocTensor(&.{ 17, 256 }, .bfloat16);
    const x_bad_k = try arena.allocTensor(&.{ 1, 192 }, .bfloat16);
    const x_ok = try arena.allocTensor(&.{ 1, 256 }, .bfloat16);
    const w_q = try arena.allocTensor(&.{ 64, 64 }, .uint32);
    const w_q6 = try arena.allocTensor(&.{ 64, 48 }, .uint32);
    const s = try arena.allocTensor(&.{ 64, 4 }, .bfloat16);
    const b = try arena.allocTensor(&.{ 64, 4 }, .bfloat16);
    const y_bad = try arena.allocTensor(&.{ 17, 64 }, .bfloat16);
    const y_ok = try arena.allocTensor(&.{ 1, 64 }, .bfloat16);

    var cb = try ctx.beginCommandBuffer(true);
    var enc = try cb.beginCompute();

    // 1. encodeQ8G64: M=17, K not multiple of 256, and unaligned byte_offset
    try std.testing.expectError(error.InvalidShape, rq.encodeQ8G64(ctx.dev, &ctx.pipelines, &enc, .{
        .x_in = x_bad_m,
        .w_q = w_q,
        .scales = s,
        .biases = b,
        .y_out = y_bad,
    }));
    try std.testing.expectError(error.InvalidShape, rq.encodeQ8G64(ctx.dev, &ctx.pipelines, &enc, .{
        .x_in = x_bad_k,
        .w_q = w_q,
        .scales = s,
        .biases = b,
        .y_out = y_ok,
    }));
    {
        const x_unaligned = try x_ok.advanceBytes(8);
        try std.testing.expectError(error.InvalidShape, rq.encodeQ8G64(ctx.dev, &ctx.pipelines, &enc, .{
            .x_in = x_unaligned,
            .w_q = w_q,
            .scales = s,
            .biases = b,
            .y_out = y_ok,
        }));
        const w_unaligned = try w_q.advanceBytes(4);
        try std.testing.expectError(error.InvalidShape, rq.encodeQ8G64(ctx.dev, &ctx.pipelines, &enc, .{
            .x_in = x_ok,
            .w_q = w_unaligned,
            .scales = s,
            .biases = b,
            .y_out = y_ok,
        }));
        const y_unaligned = try y_ok.advanceBytes(4);
        try std.testing.expectError(error.InvalidShape, rq.encodeQ8G64(ctx.dev, &ctx.pipelines, &enc, .{
            .x_in = x_ok,
            .w_q = w_q,
            .scales = s,
            .biases = b,
            .y_out = y_unaligned,
        }));
    }

    // 2. encodeGroup4Q8G64: M=17, mismatched K, and unaligned byte_offset
    const mw: rq.MatrixWeights = .{ .w_q = w_q, .scales = s, .biases = b };
    try std.testing.expectError(error.InvalidShape, rq.encodeGroup4Q8G64(ctx.dev, &ctx.pipelines, &enc, .{
        .x_in = x_bad_m,
        .m0 = mw,
        .m1 = mw,
        .m2 = mw,
        .m3 = mw,
        .y0 = y_bad,
        .y1 = y_bad,
        .y2 = y_bad,
        .y3 = y_bad,
    }));
    try std.testing.expectError(error.InvalidShape, rq.encodeGroup4Q8G64(ctx.dev, &ctx.pipelines, &enc, .{
        .x_in = x_bad_k,
        .m0 = mw,
        .m1 = mw,
        .m2 = mw,
        .m3 = mw,
        .y0 = y_ok,
        .y1 = y_ok,
        .y2 = y_ok,
        .y3 = y_ok,
    }));
    {
        const w_unaligned = try w_q.advanceBytes(4);
        const mw_bad: rq.MatrixWeights = .{ .w_q = w_unaligned, .scales = s, .biases = b };
        try std.testing.expectError(error.InvalidShape, rq.encodeGroup4Q8G64(ctx.dev, &ctx.pipelines, &enc, .{
            .x_in = x_ok,
            .m0 = mw,
            .m1 = mw,
            .m2 = mw_bad,
            .m3 = mw,
            .y0 = y_ok,
            .y1 = y_ok,
            .y2 = y_ok,
            .y3 = y_ok,
        }));
        const y_unaligned = try y_ok.advanceBytes(4);
        try std.testing.expectError(error.InvalidShape, rq.encodeGroup4Q8G64(ctx.dev, &ctx.pipelines, &enc, .{
            .x_in = x_ok,
            .m0 = mw,
            .m1 = mw,
            .m2 = mw,
            .m3 = mw,
            .y0 = y_ok,
            .y1 = y_ok,
            .y2 = y_ok,
            .y3 = y_unaligned,
        }));
    }

    // 3. encodeQ6G64: M=17, wrong w_q cols (Q8 w_q passed to Q6), and unaligned byte_offset
    try std.testing.expectError(error.InvalidShape, rq.encodeQ6G64(ctx.dev, &ctx.pipelines, &enc, .{
        .x_in = x_bad_m,
        .w_q = w_q6,
        .scales = s,
        .biases = b,
        .y_out = y_bad,
    }));
    try std.testing.expectError(error.InvalidShape, rq.encodeQ6G64(ctx.dev, &ctx.pipelines, &enc, .{
        .x_in = x_ok,
        .w_q = w_q,
        .scales = s,
        .biases = b,
        .y_out = y_ok,
    }));
    {
        const w6_unaligned = try w_q6.advanceBytes(1);
        try std.testing.expectError(error.InvalidShape, rq.encodeQ6G64(ctx.dev, &ctx.pipelines, &enc, .{
            .x_in = x_ok,
            .w_q = w6_unaligned,
            .scales = s,
            .biases = b,
            .y_out = y_ok,
        }));
        const y_f32_unaligned = try (try arena.allocTensor(&.{ 1, 64 }, .float32)).advanceBytes(8);
        try std.testing.expectError(error.InvalidShape, rq.encodeQ6G64(ctx.dev, &ctx.pipelines, &enc, .{
            .x_in = x_ok,
            .w_q = w_q6,
            .scales = s,
            .biases = b,
            .y_out = y_f32_unaligned,
        }));
    }

    // 4. encodeOq4eDecodeStep: conv_out == conv_state aliasing MUST be refused (cross-TG race!),
    //    plus wrong state dtype (.bfloat16)
    const g_qkv = try arena.allocTensor(&.{ 1, fx.GDN_C }, .bfloat16);
    const g_z = try arena.allocTensor(&.{ 1, fx.GDN_HV * fx.GDN_DV }, .bfloat16);
    const g_b = try arena.allocTensor(&.{ 1, fx.GDN_HV }, .bfloat16);
    const g_a = try arena.allocTensor(&.{ 1, fx.GDN_HV }, .bfloat16);
    const g_cs = try arena.allocTensor(&.{ 3, fx.GDN_C }, .bfloat16);
    const g_co = try arena.allocTensor(&.{ 3, fx.GDN_C }, .bfloat16);
    const g_cw = try arena.allocTensor(&.{ fx.GDN_C, 4 }, .bfloat16);
    const g_al = try arena.allocTensor(&.{fx.GDN_HV}, .bfloat16);
    const g_dt = try arena.allocTensor(&.{fx.GDN_HV}, .bfloat16);
    const g_st = try arena.allocTensor(&.{ fx.GDN_HV, fx.GDN_DV, fx.GDN_DK }, .float32);
    const g_st_bf16 = try arena.allocTensor(&.{ fx.GDN_HV, fx.GDN_DV, fx.GDN_DK }, .bfloat16);
    const g_nw = try arena.allocTensor(&.{fx.GDN_DV}, .bfloat16);
    const g_out = try arena.allocTensor(&.{ 1, fx.GDN_HV * fx.GDN_DV }, .bfloat16);
    try std.testing.expectError(error.InvalidShape, gdn.encodeOq4eDecodeStep(ctx.dev, &ctx.pipelines, &enc, .{
        .qkv = g_qkv,
        .z_in = g_z,
        .b_in = g_b,
        .a_in = g_a,
        .conv_state = g_cs,
        .conv_w = g_cw,
        .a_log = g_al,
        .dt_bias = g_dt,
        .state_in = g_st,
        .norm_w = g_nw,
        .conv_out = g_cs,
        .state_out = g_st,
        .out = g_out,
    }));
    try std.testing.expectError(error.InvalidDType, gdn.encodeOq4eDecodeStep(ctx.dev, &ctx.pipelines, &enc, .{
        .qkv = g_qkv,
        .z_in = g_z,
        .b_in = g_b,
        .a_in = g_a,
        .conv_state = g_cs,
        .conv_w = g_cw,
        .a_log = g_al,
        .dt_bias = g_dt,
        .state_in = g_st_bf16,
        .norm_w = g_nw,
        .conv_out = g_co,
        .state_out = g_st,
        .out = g_out,
    }));

    // 5. encodeOq4ePrepQk: kv_pos + rows > kv_max_seq and wrong q_scale dtype (.bfloat16)
    const p_qp = try arena.allocTensor(&.{ 2, fx.ATTN_HQ * 2 * fx.ATTN_HD }, .bfloat16);
    const p_kp = try arena.allocTensor(&.{ 2, fx.ATTN_HKV * fx.ATTN_HD }, .bfloat16);
    const p_vp = try arena.allocTensor(&.{ 2, fx.ATTN_HKV * fx.ATTN_HD }, .bfloat16);
    const p_sc_f32 = try arena.allocTensor(&.{fx.ATTN_HD}, .float32);
    const p_sc_bf16 = try arena.allocTensor(&.{fx.ATTN_HD}, .bfloat16);
    const p_inv = try arena.allocTensor(&.{fx.ATTN_ROT / 2}, .float32);
    const p_q = try arena.allocTensor(&.{ 1, fx.ATTN_HQ, 2, fx.ATTN_HD }, .bfloat16);
    const p_kvk = try arena.allocTensor(&.{ 1, fx.ATTN_HKV, 8, fx.ATTN_HD }, .bfloat16);
    const p_kvv = try arena.allocTensor(&.{ 1, fx.ATTN_HKV, 8, fx.ATTN_HD }, .bfloat16);
    const p_gs = try arena.allocTensor(&.{ 2, fx.ATTN_HQ * fx.ATTN_HD }, .bfloat16);
    const p_out = try arena.allocTensor(&.{ 2, fx.ATTN_HQ * fx.ATTN_HD }, .bfloat16);
    try std.testing.expectError(error.InvalidShape, qsa.encodeOq4ePrepQk(ctx.dev, &ctx.pipelines, &enc, .{
        .q_proj = p_qp,
        .k_proj = p_kp,
        .v_proj = p_vp,
        .q_scale = p_sc_f32,
        .k_scale = p_sc_f32,
        .inv_freq = p_inv,
        .queries = p_q,
        .kv_k_cache = p_kvk,
        .kv_v_cache = p_kvv,
        .gate_sig = p_gs,
        .kv_pos = 7,
    }));
    try std.testing.expectError(error.InvalidDType, qsa.encodeOq4ePrepQk(ctx.dev, &ctx.pipelines, &enc, .{
        .q_proj = p_qp,
        .k_proj = p_kp,
        .v_proj = p_vp,
        .q_scale = p_sc_bf16,
        .k_scale = p_sc_f32,
        .inv_freq = p_inv,
        .queries = p_q,
        .kv_k_cache = p_kvk,
        .kv_v_cache = p_kvv,
        .gate_sig = p_gs,
        .kv_pos = 0,
    }));

    // 6. encodeDenseSdpaUnified: n_keys < rows (InvalidShape), n_keys >= 16384 (InvalidShape/UnsupportedPlan),
    //    and unaligned p1_outs (not 16B) / p2_partials (not 4B) / gate_sig (not 8B) / out (not 8B) -> InvalidShape.
    const p_maxs = try arena.allocTensor(&.{2 * fx.ATTN_HQ * 128}, .float32);
    const p_sums = try arena.allocTensor(&.{2 * fx.ATTN_HQ * 128}, .float32);
    const p_p1 = try arena.allocTensor(&.{2 * fx.ATTN_HQ * 32 * fx.ATTN_HD + 4}, .float32);
    const p_p2 = try arena.allocTensor(&.{2 * fx.ATTN_HQ * 128 * fx.ATTN_HD + 4}, .bfloat16);
    const p_kvk2 = try arena.allocTensor(&.{ 1, fx.ATTN_HKV, 1025, fx.ATTN_HD }, .bfloat16);
    const p_kvv2 = try arena.allocTensor(&.{ 1, fx.ATTN_HKV, 1025, fx.ATTN_HD }, .bfloat16);
    try std.testing.expectError(error.InvalidShape, qsa.encodeDenseSdpaUnified(ctx.dev, &ctx.pipelines, &enc, .{
        .queries = p_q,
        .kv_k_cache = p_kvk,
        .kv_v_cache = p_kvv,
        .gate_in = p_gs,
        .out = p_out,
        .n_keys = 1,
        .scale = 0.0625,
        .epilogue = .bf16,
        .gate_mode = .pre_sigmoid_bf16,
        .scratch = .{ .maxs = p_maxs, .sums = p_sums, .p1_outs = p_p1, .p2_partials = p_p2 },
    }));
    try std.testing.expectError(error.InvalidShape, qsa.encodeDenseSdpaUnified(ctx.dev, &ctx.pipelines, &enc, .{
        .queries = p_q,
        .kv_k_cache = p_kvk,
        .kv_v_cache = p_kvv,
        .gate_in = p_gs,
        .out = p_out,
        .n_keys = 16384,
        .scale = 0.0625,
        .epilogue = .bf16,
        .gate_mode = .pre_sigmoid_bf16,
        .scratch = .{ .maxs = p_maxs, .sums = p_sums, .p1_outs = p_p1, .p2_partials = p_p2 },
    }));
    var p_p1_unaligned = try qs.Tensor.initContiguous(
        p_p1.mtlBuf(),
        p_p1.byteOffset() + 4,
        null,
        &.{2 * fx.ATTN_HQ * 32 * fx.ATTN_HD},
        .float32,
    );
    p_p1_unaligned.owner = p_p1.owner;
    try std.testing.expectError(error.InvalidShape, qsa.encodeDenseSdpaUnified(ctx.dev, &ctx.pipelines, &enc, .{
        .queries = p_q,
        .kv_k_cache = p_kvk,
        .kv_v_cache = p_kvv,
        .gate_in = p_gs,
        .out = p_out,
        .n_keys = 8,
        .scale = 0.0625,
        .epilogue = .bf16,
        .gate_mode = .pre_sigmoid_bf16,
        .scratch = .{ .maxs = p_maxs, .sums = p_sums, .p1_outs = p_p1_unaligned, .p2_partials = p_p2 },
    }));
    var p_p2_unaligned = try qs.Tensor.initContiguous(
        p_p2.mtlBuf(),
        p_p2.byteOffset() + 2,
        null,
        &.{2 * fx.ATTN_HQ * 128 * fx.ATTN_HD},
        .bfloat16,
    );
    p_p2_unaligned.owner = p_p2.owner;
    try std.testing.expectError(error.InvalidShape, qsa.encodeDenseSdpaUnified(ctx.dev, &ctx.pipelines, &enc, .{
        .queries = p_q,
        .kv_k_cache = p_kvk2,
        .kv_v_cache = p_kvv2,
        .gate_in = p_gs,
        .out = p_out,
        .n_keys = 1025,
        .scale = 0.0625,
        .epilogue = .bf16,
        .gate_mode = .pre_sigmoid_bf16,
        .scratch = .{ .maxs = p_maxs, .sums = p_sums, .p1_outs = p_p1, .p2_partials = p_p2_unaligned },
    }));
    var p_gs_unaligned = try qs.Tensor.initContiguous(
        p_gs.mtlBuf(),
        p_gs.byteOffset() + 2,
        null,
        &.{ 2, fx.ATTN_HQ * fx.ATTN_HD },
        .bfloat16,
    );
    p_gs_unaligned.owner = p_gs.owner;
    try std.testing.expectError(error.InvalidShape, qsa.encodeDenseSdpaUnified(ctx.dev, &ctx.pipelines, &enc, .{
        .queries = p_q,
        .kv_k_cache = p_kvk,
        .kv_v_cache = p_kvv,
        .gate_in = p_gs_unaligned,
        .out = p_out,
        .n_keys = 8,
        .scale = 0.0625,
        .epilogue = .bf16,
        .gate_mode = .pre_sigmoid_bf16,
        .scratch = .{ .maxs = p_maxs, .sums = p_sums, .p1_outs = p_p1, .p2_partials = p_p2 },
    }));
    var p_out_unaligned = try qs.Tensor.initContiguous(
        p_out.mtlBuf(),
        p_out.byteOffset() + 2,
        null,
        &.{ 2, fx.ATTN_HQ * fx.ATTN_HD },
        .bfloat16,
    );
    p_out_unaligned.owner = p_out.owner;
    try std.testing.expectError(error.InvalidShape, qsa.encodeDenseSdpaUnified(ctx.dev, &ctx.pipelines, &enc, .{
        .queries = p_q,
        .kv_k_cache = p_kvk,
        .kv_v_cache = p_kvv,
        .gate_in = p_gs,
        .out = p_out_unaligned,
        .n_keys = 8,
        .scale = 0.0625,
        .epilogue = .bf16,
        .gate_mode = .pre_sigmoid_bf16,
        .scratch = .{ .maxs = p_maxs, .sums = p_sums, .p1_outs = p_p1, .p2_partials = p_p2 },
    }));

    enc.end();
    cb.release();
}

test "gpu-oq4e-gdn-attn-lm-parity: dense SDPA D=256 4-split combine boundary & grid geometry (Plan 1 & Plan 2)" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    if (!nax(&ctx)) return error.SkipZigTest;

    var arena = try ctx.createArena(64 * 1024 * 1024);
    defer arena.deinit();

    const HQ: usize = fx.ATTN_HQ;
    const KH: usize = fx.ATTN_HKV;
    const D: usize = fx.ATTN_HD;
    const MAX_M: usize = 4;
    const KV_MAX: usize = 1152;
    const scale: f32 = 0.0625; // 1 / sqrt(256)

    const kv_k = try arena.allocTensor(&.{ 1, KH, KV_MAX, D }, .bfloat16);
    const kv_v = try arena.allocTensor(&.{ 1, KH, KV_MAX, D }, .bfloat16);
    const gate_all = try arena.allocTensor(&.{ MAX_M, HQ * D }, .bfloat16);
    const out_all = try arena.allocTensor(&.{ MAX_M, HQ * D }, .bfloat16);
    const sc_maxs = try arena.allocTensor(&.{MAX_M * HQ * qsa.qsa_unified.DENSE_SDPA_P2_BLOCKS}, .float32);
    const sc_sums = try arena.allocTensor(&.{MAX_M * HQ * qsa.qsa_unified.DENSE_SDPA_P2_BLOCKS}, .float32);
    const sc_p1 = try arena.allocTensor(&.{MAX_M * HQ * D * 32}, .float32);
    const sc_p2 = try arena.allocTensor(&.{MAX_M * HQ * qsa.qsa_unified.DENSE_SDPA_P2_BLOCKS * D}, .bfloat16);

    // Populate unique non-zero per-(row, head, d) gate values across all 4 D=256 slices.
    const gs = gate_all.hostSlice(u16).?;
    for (0..MAX_M) |r| {
        for (0..HQ) |h| {
            for (0..D) |d| {
                const sign: f32 = if (((r + h + d) & 1) == 0) 1.0 else -1.0;
                const mag: f32 = 0.25 + @as(f32, @floatFromInt((d * 7 + h * 13 + r * 31) % 192)) / 256.0;
                gs[(r * HQ + h) * D + d] = qs.f32ToBf16(sign * mag);
            }
        }
    }

    // Populate unique non-zero per-(kv, t, d) V values so every D index and every chain/block
    // has a distinct signature across all 4 D-slice boundaries (63/64, 127/128, 191/192, 255).
    const vv = kv_v.hostSlice(u16).?;
    for (0..KH) |kvh| {
        for (0..KV_MAX) |t| {
            for (0..D) |d| {
                const sign: f32 = if (((kvh + t + d) & 1) == 0) 1.0 else -1.0;
                const mag: f32 = 0.5 + @as(f32, @floatFromInt((d * 11 + t * 5 + kvh * 29) % 224)) / 128.0;
                vv[(kvh * KV_MAX + t) * D + d] = qs.f32ToBf16(sign * mag);
            }
        }
    }

    // Test both M=1 and M=4 across Plan 1 edges (1, 31, 32, 33, 1023) and Plan 2 edges (1024, 1025, 1152),
    // targeting impulse keys across distinct chains (0, 31) and partitions (0, 31, 64, 127).
    const Case = struct { m: usize, n_keys: u32, k_stars: [4]usize };
    const cases = [_]Case{
        .{ .m = 1, .n_keys = 1, .k_stars = .{ 0, 0, 0, 0 } },
        .{ .m = 1, .n_keys = 31, .k_stars = .{ 30, 0, 0, 0 } },
        .{ .m = 1, .n_keys = 32, .k_stars = .{ 31, 0, 0, 0 } },
        .{ .m = 1, .n_keys = 33, .k_stars = .{ 32, 0, 0, 0 } },
        .{ .m = 1, .n_keys = 1023, .k_stars = .{ 1022, 0, 0, 0 } },
        .{ .m = 4, .n_keys = 68, .k_stars = .{ 0, 31, 32, 67 } },
        .{ .m = 1, .n_keys = 1024, .k_stars = .{ 0, 0, 0, 0 } },
        .{ .m = 1, .n_keys = 1024, .k_stars = .{ 1023, 0, 0, 0 } },
        .{ .m = 1, .n_keys = 1025, .k_stars = .{ 1024, 0, 0, 0 } },
        .{ .m = 1, .n_keys = 1152, .k_stars = .{ 1151, 0, 0, 0 } },
        .{ .m = 4, .n_keys = 1152, .k_stars = .{ 0, 31, 64, 1151 } },
    };

    const bf_pos4 = qs.f32ToBf16(4.0);
    const bf_neg4 = qs.f32ToBf16(-4.0);

    for (cases) |cs| {
        const q_t = try arena.allocTensor(&.{ 1, HQ, @intCast(cs.m), D }, .bfloat16);
        const qs_buf = q_t.hostSlice(u16).?;
        @memset(qs_buf, 0);
        const kk = kv_k.hostSlice(u16).?;
        @memset(kk, 0);

        // Assign each row r a disjoint 64-dim orthogonal subspace so score(k_star) = +64
        // and score(other) = -64 -> exp(-128) == 0.0f in FP32 -> exact impulse on k_star[r].
        for (0..cs.m) |r| {
            const d_lo = r * 64;
            for (0..HQ) |h| {
                const q_row = qs_buf[(h * cs.m + r) * D ..][0..D];
                @memset(q_row[d_lo .. d_lo + 64], bf_pos4);
            }
            for (0..KH) |kvh| {
                for (0..cs.n_keys) |t| {
                    const val: u16 = if (t == cs.k_stars[r]) bf_pos4 else bf_neg4;
                    const k_row = kk[(kvh * KV_MAX + t) * D ..][0..D];
                    @memset(k_row[d_lo .. d_lo + 64], val);
                }
            }
        }

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        const res = try qsa.encodeDenseSdpaUnified(ctx.dev, &ctx.pipelines, &enc, .{
            .queries = q_t,
            .kv_k_cache = kv_k,
            .kv_v_cache = kv_v,
            .gate_in = firstRows(gate_all, cs.m),
            .out = firstRows(out_all, cs.m),
            .n_keys = cs.n_keys,
            .scale = scale,
            .epilogue = .bf16,
            .gate_mode = .pre_sigmoid_bf16,
            .scratch = .{ .maxs = sc_maxs, .sums = sc_sums, .p1_outs = sc_p1, .p2_partials = sc_p2 },
        });
        enc.end();
        _ = try cb.commitAndWait();

        // Assert 4-way D=256 split launch geometry (64 TGs at M=1, 64*M TGs at M>1, TG=256).
        try std.testing.expectEqual([3]u32{ @intCast(HQ), 4, @intCast(cs.m) }, res.grid);
        try std.testing.expectEqual([3]u32{ 256, 1, 1 }, res.tg);
        try std.testing.expect(res.metrics.max_total_threads_per_threadgroup >= 256);

        const got = out_all.hostSlice(u16).?;
        for (0..cs.m) |r| {
            const ks = cs.k_stars[r];
            for (0..HQ) |h| {
                const kvh = h / qsa.oq4e_attn_decode.GQA;
                for (0..D) |d| {
                    const v_bf = vv[(kvh * KV_MAX + ks) * D + d];
                    const g_bf = gs[(r * HQ + h) * D + d];
                    const want = qs.f32ToBf16(fx.toF32(v_bf) * fx.toF32(g_bf));
                    const actual = got[(r * HQ + h) * D + d];
                    try std.testing.expectEqual(want, actual);
                }
            }
        }
    }

    // Mutant check across every D-slice boundary (63/64, 127/128, 191/192, 255) on Plan 2 (n_keys=1024):
    // flipping 1 LSB in V[0, 0, d_b] must alter ONLY the corresponding output elements at d == d_b.
    {
        const q_t = try arena.allocTensor(&.{ 1, HQ, 1, D }, .bfloat16);
        const qs_buf = q_t.hostSlice(u16).?;
        @memset(qs_buf, 0);
        const kk = kv_k.hostSlice(u16).?;
        @memset(kk, 0);
        for (0..HQ) |h| @memset(qs_buf[h * D ..][0..64], bf_pos4);
        for (0..KH) |kvh| {
            for (0..1024) |t| {
                @memset(kk[(kvh * KV_MAX + t) * D ..][0..64], if (t == 0) bf_pos4 else bf_neg4);
            }
        }
        const boundary_ds = [_]usize{ 0, 63, 64, 127, 128, 191, 192, 255 };
        for (boundary_ds) |db| {
            const orig_v = vv[db];
            vv[db] = orig_v ^ 2;
            defer vv[db] = orig_v;

            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            _ = try qsa.encodeDenseSdpaUnified(ctx.dev, &ctx.pipelines, &enc, .{
                .queries = q_t,
                .kv_k_cache = kv_k,
                .kv_v_cache = kv_v,
                .gate_in = firstRows(gate_all, 1),
                .out = firstRows(out_all, 1),
                .n_keys = 1024,
                .scale = scale,
                .epilogue = .bf16,
                .gate_mode = .pre_sigmoid_bf16,
                .scratch = .{ .maxs = sc_maxs, .sums = sc_sums, .p1_outs = sc_p1, .p2_partials = sc_p2 },
            });
            enc.end();
            _ = try cb.commitAndWait();

            // Head 0 (kv=0) at d == db MUST differ from unmutated expectation.
            const unmut_want = qs.f32ToBf16(fx.toF32(orig_v) * fx.toF32(gs[db]));
            const mut_want = qs.f32ToBf16(fx.toF32(orig_v ^ 2) * fx.toF32(gs[db]));
            try std.testing.expect(unmut_want != mut_want);
            try std.testing.expectEqual(mut_want, out_all.hostSlice(u16).?[db]);
        }
    }
}

fn viewBhsdFromMhd(t: qs.Tensor, m: i32, h: i32, d: i32) qs.Tensor {
    var v = t;
    v.ndim = 4;
    v.shape = .{ 1, h, m, d, 0, 0, 0, 0 };
    v.strides = .{ @as(i64, m) * @as(i64, h) * @as(i64, d), @as(i64, d), @as(i64, h) * @as(i64, d), 1, 0, 0, 0, 0 };
    return v;
}

fn viewMhdFromBhsd(t: qs.Tensor, m: i32, h: i32, d: i32) qs.Tensor {
    var v = t;
    v.ndim = 3;
    v.shape = .{ m, h, d, 0, 0, 0, 0, 0 };
    v.strides = .{ @as(i64, d), @as(i64, m) * @as(i64, d), 1, 0, 0, 0, 0, 0 };
    return v;
}

fn viewAs(t: qs.Tensor, dims: []const i32, dtype: qs.DType) qs.Error!qs.Tensor {
    var v = try qs.Tensor.initContiguous(t.mtlBuf(), t.byteOffset(), t.hostPtr(), dims, dtype);
    v.owner = t.owner;
    return v;
}

fn sliceKvActive(kv: qs.Tensor, total_kv: i32) qs.Tensor {
    var v = kv;
    v.shape[2] = total_kv;
    return v;
}

test "gpu-oq4e-gdn-attn-lm-gate: standard micro-speed gate across 1..16 rows" {
    const allocator = std.testing.allocator;
    var ctx = try qs.Context.init(allocator);
    defer ctx.deinit();
    if (!nax(&ctx)) return error.SkipZigTest;
    try harness.initSpeedGate();
    var speed_done = false;
    defer if (!speed_done) harness.unwindSpeedGate();

    // Allocate real Qwen4-35B-A3B-oQ4e full shapes (including 248320x2048 Q6-G64 LM head)
    var arena = try ctx.createArena(768 * 1024 * 1024);
    defer arena.deinit();

    const w_qkv = try allocAffine(&arena, fx.gdn.in_qkv);
    const w_z = try allocAffine(&arena, fx.gdn.in_z);
    const w_b = try allocAffine(&arena, fx.gdn.in_b);
    const w_a = try allocAffine(&arena, fx.gdn.in_a);
    const w_gdn_out = try allocAffine(&arena, fx.gdn.out_proj);

    const w_aq = try allocAffine(&arena, fx.attn.q_proj);
    const w_ak = try allocAffine(&arena, fx.attn.k_proj);
    const w_av = try allocAffine(&arena, fx.attn.v_proj);
    const w_ai = try allocAffine(&arena, fx.attn.idx_qk);
    const w_ao = try allocAffine(&arena, fx.attn.o_proj);

    const lm_real: fx.Affine = .{ .seed = 400, .bits = 6, .group = 64, .unit = 0x1p-10, .n = 248320, .k = fx.H };
    const w_lm = try allocAffine(&arena, lm_real);

    const x_h = try arena.allocTensor(&.{ fx.ROWS, fx.H }, .bfloat16);
    const x_4k = try arena.allocTensor(&.{ fx.ROWS, 4096 }, .bfloat16);
    const y_qkv = try arena.allocTensor(&.{ fx.ROWS, fx.GDN_C }, .bfloat16);
    const y_z = try arena.allocTensor(&.{ fx.ROWS, 4096 }, .bfloat16);
    const y_b = try arena.allocTensor(&.{ fx.ROWS, 32 }, .bfloat16);
    const y_a = try arena.allocTensor(&.{ fx.ROWS, 32 }, .bfloat16);
    const y_h = try arena.allocTensor(&.{ fx.ROWS, fx.H }, .bfloat16);
    const y_lm_bf16 = try arena.allocTensor(&.{ fx.ROWS, 248320 }, .bfloat16);
    const y_lm_f32 = try arena.allocTensor(&.{ fx.ROWS, 248320 }, .float32);

    // Full-Attention old vs new buffers
    const q_scale = try arena.allocTensor(&.{fx.ATTN_HD}, .float32);
    const k_scale = try arena.allocTensor(&.{fx.ATTN_HD}, .float32);
    const q_norm_bf16 = try arena.allocTensor(&.{fx.ATTN_HD}, .bfloat16);
    const k_norm_bf16 = try arena.allocTensor(&.{fx.ATTN_HD}, .bfloat16);
    const inv_freq = try arena.allocTensor(&.{fx.ATTN_ROT / 2}, .float32);
    const sigtab = try arena.allocTensor(&.{65536}, .bfloat16);
    nax_bf16.sigtab_gates.buildSigtabHostBf16(sigtab.hostSlice(u16).?[0..65536]);
    const kv_max_seq: usize = 2048;
    const kv_k_cache = try arena.allocTensor(&.{ 1, fx.ATTN_HKV, @intCast(kv_max_seq), fx.ATTN_HD }, .bfloat16);
    const kv_v_cache = try arena.allocTensor(&.{ 1, fx.ATTN_HKV, @intCast(kv_max_seq), fx.ATTN_HD }, .bfloat16);
    const a_q_full = try arena.allocTensor(&.{ fx.ROWS, fx.ATTN_HQ * 2 * fx.ATTN_HD }, .bfloat16);
    const a_q_raw = try arena.allocTensor(&.{ fx.ROWS, fx.ATTN_HQ, fx.ATTN_HD }, .bfloat16);
    const a_q_gate = try arena.allocTensor(&.{ fx.ROWS, fx.ATTN_HQ, fx.ATTN_HD }, .bfloat16);
    const a_q_norm = try arena.allocTensor(&.{ fx.ROWS, fx.ATTN_HQ, fx.ATTN_HD }, .bfloat16);
    const a_k_raw = try arena.allocTensor(&.{ fx.ROWS, fx.ATTN_HKV * fx.ATTN_HD }, .bfloat16);
    const a_k_norm = try arena.allocTensor(&.{ fx.ROWS, fx.ATTN_HKV, fx.ATTN_HD }, .bfloat16);
    const a_v_raw = try arena.allocTensor(&.{ fx.ROWS, fx.ATTN_HKV * fx.ATTN_HD }, .bfloat16);
    const a_idx = try arena.allocTensor(&.{ fx.ROWS, (fx.IDX_NH + fx.IDX_KVH) * fx.IDX_HD }, .bfloat16);
    const gate_sig = try arena.allocTensor(&.{ fx.ROWS, fx.ATTN_HQ * fx.ATTN_HD }, .bfloat16);
    const sdpa_out = try arena.allocTensor(&.{ fx.ROWS, fx.ATTN_HQ * fx.ATTN_HD }, .bfloat16);
    const a_mhd = try arena.allocTensor(&.{ fx.ROWS, fx.ATTN_HQ, fx.ATTN_HD }, .bfloat16);
    const sc_maxs = try arena.allocTensor(&.{ fx.ROWS * fx.ATTN_HQ * 128 }, .float32);
    const sc_sums = try arena.allocTensor(&.{ fx.ROWS * fx.ATTN_HQ * 128 }, .float32);
    const sc_p1_outs = try arena.allocTensor(&.{ fx.ROWS * fx.ATTN_HQ * fx.ATTN_HD * 32 }, .float32);
    const sc_p2_parts = try arena.allocTensor(&.{ fx.ROWS * fx.ATTN_HQ * 128 * fx.ATTN_HD }, .bfloat16);
    const sdpa_scale: f32 = @floatCast(1.0 / @sqrt(@as(f64, fx.ATTN_HD)));

    var gate: harness.SpeedGate = .{};
    const ms = [_]usize{ 1, 2, 3, 4, 8, 16 };
    for (ms) |m| {
        const mi: i32 = @intCast(m);
        const m_u32: u32 = @intCast(m);
        var lbuf: [64]u8 = undefined;

        // 1. GDN in-proj: 4x affine_matmul vs 1x encodeGroup4Q8G64
        {
            const C = struct {
                ctx: *qs.Context,
                m: usize,
                x_h: qs.Tensor,
                w_qkv: AffineTensors,
                w_z: AffineTensors,
                w_b: AffineTensors,
                w_a: AffineTensors,
                y_qkv: qs.Tensor,
                y_z: qs.Tensor,
                y_b: qs.Tensor,
                y_a: qs.Tensor,

                fn runOld(self: *const @This(), enc: *qs.Encoder) anyerror!void {
                    _ = try nax_bf16.affine_matmul.encodeAffineMatmul(&self.ctx.dev, &self.ctx.pipelines, enc, .{ .bits = 8, .group_size = 64 }, firstRows(self.x_h, self.m), self.w_qkv.w_q, self.w_qkv.scales, self.w_qkv.biases, firstRows(self.y_qkv, self.m), null);
                    _ = try nax_bf16.affine_matmul.encodeAffineMatmul(&self.ctx.dev, &self.ctx.pipelines, enc, .{ .bits = 8, .group_size = 64 }, firstRows(self.x_h, self.m), self.w_z.w_q, self.w_z.scales, self.w_z.biases, firstRows(self.y_z, self.m), null);
                    _ = try nax_bf16.affine_matmul.encodeAffineMatmul(&self.ctx.dev, &self.ctx.pipelines, enc, .{ .bits = 8, .group_size = 64 }, firstRows(self.x_h, self.m), self.w_b.w_q, self.w_b.scales, self.w_b.biases, firstRows(self.y_b, self.m), null);
                    _ = try nax_bf16.affine_matmul.encodeAffineMatmul(&self.ctx.dev, &self.ctx.pipelines, enc, .{ .bits = 8, .group_size = 64 }, firstRows(self.x_h, self.m), self.w_a.w_q, self.w_a.scales, self.w_a.biases, firstRows(self.y_a, self.m), null);
                }
                fn runNew(self: *const @This(), enc: *qs.Encoder) anyerror!void {
                    _ = try rq.encodeGroup4Q8G64(self.ctx.dev, &self.ctx.pipelines, enc, .{
                        .x_in = firstRows(self.x_h, self.m),
                        .m0 = self.w_qkv.asWeights(),
                        .m1 = self.w_z.asWeights(),
                        .m2 = self.w_b.asWeights(),
                        .m3 = self.w_a.asWeights(),
                        .y0 = firstRows(self.y_qkv, self.m),
                        .y1 = firstRows(self.y_z, self.m),
                        .y2 = firstRows(self.y_b, self.m),
                        .y3 = firstRows(self.y_a, self.m),
                    });
                }
            };
            const c: C = .{ .ctx = &ctx, .m = m, .x_h = x_h, .w_qkv = w_qkv, .w_z = w_z, .w_b = w_b, .w_a = w_a, .y_qkv = y_qkv, .y_z = y_z, .y_b = y_b, .y_a = y_a };
            const lbl = std.fmt.bufPrint(&lbuf, "gdn_in4_M{d}", .{m}) catch "gdn_in4";
            _ = try harness.runStandardSpeedRow(allocator, &gate, &ctx, lbl, &c, C.runOld, C.runNew, &.{}, .{});
        }

        // 2. GDN/Attn out_proj [2048, 4096]: affine_matmul vs encodeQ8G64
        {
            const C = struct {
                ctx: *qs.Context,
                m: usize,
                x_4k: qs.Tensor,
                w_out: AffineTensors,
                y_h: qs.Tensor,

                fn runOld(self: *const @This(), enc: *qs.Encoder) anyerror!void {
                    _ = try nax_bf16.affine_matmul.encodeAffineMatmul(&self.ctx.dev, &self.ctx.pipelines, enc, .{ .bits = 8, .group_size = 64 }, firstRows(self.x_4k, self.m), self.w_out.w_q, self.w_out.scales, self.w_out.biases, firstRows(self.y_h, self.m), null);
                }
                fn runNew(self: *const @This(), enc: *qs.Encoder) anyerror!void {
                    _ = try rq.encodeQ8G64(self.ctx.dev, &self.ctx.pipelines, enc, .{
                        .x_in = firstRows(self.x_4k, self.m),
                        .w_q = self.w_out.w_q,
                        .scales = self.w_out.scales,
                        .biases = self.w_out.biases,
                        .y_out = firstRows(self.y_h, self.m),
                    });
                }
            };
            const c: C = .{ .ctx = &ctx, .m = m, .x_4k = x_4k, .w_out = w_gdn_out, .y_h = y_h };
            const lbl = std.fmt.bufPrint(&lbuf, "out_proj_M{d}", .{m}) catch "out_proj";
            _ = try harness.runStandardSpeedRow(allocator, &gate, &ctx, lbl, &c, C.runOld, C.runNew, &.{}, .{});
        }

        // 3. Full-Attention FULL 15-dispatch old chain vs 5-dispatch new chain (Plan 1 past=65 & Plan 2 past=1040)
        const q_rot = try arena.allocTensor(&.{ 1, fx.ATTN_HQ, mi, fx.ATTN_HD }, .bfloat16);
        const k_rot = try arena.allocTensor(&.{ 1, fx.ATTN_HKV, mi, fx.ATTN_HD }, .bfloat16);
        const a_sdpa_bhsd = try arena.allocTensor(&.{ 1, fx.ATTN_HQ, mi, fx.ATTN_HD }, .bfloat16);
        inline for (.{ .{ fx.ATTN_PAST_P1, "attn_p1" }, .{ fx.ATTN_PAST_P2, "attn_p2" } }) |cfg_p| {
            const past_u32: u32 = @intCast(cfg_p[0]);
            const total_kv_i: i32 = @intCast(past_u32 + m_u32);
            const C = struct {
                ctx: *qs.Context,
                m: usize,
                mi: i32,
                m_u32: u32,
                past_u32: u32,
                total_kv_i: i32,
                sdpa_scale: f32,
                x_h: qs.Tensor,
                w_aq: AffineTensors,
                w_ak: AffineTensors,
                w_av: AffineTensors,
                w_ai: AffineTensors,
                w_ao: AffineTensors,
                a_q_full: qs.Tensor,
                a_q_raw: qs.Tensor,
                a_q_gate: qs.Tensor,
                a_q_norm: qs.Tensor,
                a_k_raw: qs.Tensor,
                a_k_norm: qs.Tensor,
                a_v_raw: qs.Tensor,
                a_idx: qs.Tensor,
                q_norm_bf16: qs.Tensor,
                k_norm_bf16: qs.Tensor,
                q_rot: qs.Tensor,
                k_rot: qs.Tensor,
                kv_k_cache: qs.Tensor,
                kv_v_cache: qs.Tensor,
                a_sdpa_bhsd: qs.Tensor,
                a_mhd: qs.Tensor,
                sigtab: qs.Tensor,
                sdpa_out: qs.Tensor,
                y_h: qs.Tensor,
                q_scale: qs.Tensor,
                k_scale: qs.Tensor,
                inv_freq: qs.Tensor,
                gate_sig: qs.Tensor,
                sc_maxs: qs.Tensor,
                sc_sums: qs.Tensor,
                sc_p1_outs: qs.Tensor,
                sc_p2_parts: qs.Tensor,

                fn runOld(self: *const @This(), enc: *qs.Encoder) anyerror!void {
                    _ = try nax_bf16.affine_matmul.encodeAffineMatmul(&self.ctx.dev, &self.ctx.pipelines, enc, .{ .bits = 8, .group_size = 64 }, firstRows(self.x_h, self.m), self.w_aq.w_q, self.w_aq.scales, self.w_aq.biases, firstRows(self.a_q_full, self.m), null);
                    _ = try nax_bf16.affine_matmul.encodeAffineMatmul(&self.ctx.dev, &self.ctx.pipelines, enc, .{ .bits = 8, .group_size = 64 }, firstRows(self.x_h, self.m), self.w_ak.w_q, self.w_ak.scales, self.w_ak.biases, firstRows(self.a_k_raw, self.m), null);
                    _ = try nax_bf16.affine_matmul.encodeAffineMatmul(&self.ctx.dev, &self.ctx.pipelines, enc, .{ .bits = 8, .group_size = 64 }, firstRows(self.x_h, self.m), self.w_av.w_q, self.w_av.scales, self.w_av.biases, firstRows(self.a_v_raw, self.m), null);
                    _ = try nax_bf16.affine_matmul.encodeAffineMatmul(&self.ctx.dev, &self.ctx.pipelines, enc, .{ .bits = 8, .group_size = 64 }, firstRows(self.x_h, self.m), self.w_ai.w_q, self.w_ai.scales, self.w_ai.biases, firstRows(self.a_idx, self.m), null);
                    enc.memoryBarrierBuffers();
                    try qs_ops.ops.stridedSliceCopyBf16(self.ctx.dev, &self.ctx.pipelines, enc, firstRows(self.a_q_full, self.m), firstRows(self.a_q_raw, self.m), self.m_u32 * fx.ATTN_HQ, 2, 0, 1, fx.ATTN_HD);
                    try qs_ops.ops.stridedSliceCopyBf16(self.ctx.dev, &self.ctx.pipelines, enc, firstRows(self.a_q_full, self.m), firstRows(self.a_q_gate, self.m), self.m_u32 * fx.ATTN_HQ, 2, 1, 1, fx.ATTN_HD);
                    enc.memoryBarrierBuffers();
                    try qs_ops.ops.rmsNorm(self.ctx.dev, &self.ctx.pipelines, enc, try viewAs(self.a_q_raw, &.{ self.mi * fx.ATTN_HQ, fx.ATTN_HD }, .bfloat16), self.q_norm_bf16, try viewAs(self.a_q_norm, &.{ self.mi * fx.ATTN_HQ, fx.ATTN_HD }, .bfloat16), fx.EPS, .fast_lossless);
                    try qs_ops.ops.rmsNorm(self.ctx.dev, &self.ctx.pipelines, enc, try viewAs(self.a_k_raw, &.{ self.mi * fx.ATTN_HKV, fx.ATTN_HD }, .bfloat16), self.k_norm_bf16, try viewAs(self.a_k_norm, &.{ self.mi * fx.ATTN_HKV, fx.ATTN_HD }, .bfloat16), fx.EPS, .fast_lossless);
                    enc.memoryBarrierBuffers();
                    const q_bhsd = viewBhsdFromMhd(firstRows(self.a_q_norm, self.m), self.mi, fx.ATTN_HQ, fx.ATTN_HD);
                    const k_bhsd = viewBhsdFromMhd(firstRows(self.a_k_norm, self.m), self.mi, fx.ATTN_HKV, fx.ATTN_HD);
                    const v_bhsd = viewBhsdFromMhd(try viewAs(self.a_v_raw, &.{ self.mi, fx.ATTN_HKV, fx.ATTN_HD }, .bfloat16), self.mi, fx.ATTN_HKV, fx.ATTN_HD);
                    try qs_ops.ops.rope(self.ctx.dev, &self.ctx.pipelines, enc, q_bhsd, self.q_rot, fx.ATTN_ROT, false, fx.ROPE_THETA, 1.0, @intCast(self.past_u32), .mlx);
                    try qs_ops.ops.rope(self.ctx.dev, &self.ctx.pipelines, enc, k_bhsd, self.k_rot, fx.ATTN_ROT, false, fx.ROPE_THETA, 1.0, @intCast(self.past_u32), .mlx);
                    enc.memoryBarrierBuffers();
                    try qs_ops.ops.kvAppendPairBf16(self.ctx.dev, &self.ctx.pipelines, enc, self.k_rot, v_bhsd, self.kv_k_cache, self.kv_v_cache, self.past_u32);
                    enc.memoryBarrierBuffers();
                    const kv_k_act = sliceKvActive(self.kv_k_cache, self.total_kv_i);
                    const kv_v_act = sliceKvActive(self.kv_v_cache, self.total_kv_i);
                    if (self.m_u32 >= 9) {
                        try qs_ops.mlx_sdpa_stock.dispatchFull(self.ctx.dev, &self.ctx.pipelines, enc, self.q_rot, kv_k_act, kv_v_act, null, .{ 0, 0, 0 }, null, self.a_sdpa_bhsd, self.sdpa_scale, true, -1, true, 64, 32, 4, 2, .mlx_abi);
                    } else {
                        try qs_ops.ops.sdpa(self.ctx.dev, &self.ctx.pipelines, enc, self.q_rot, kv_k_act, kv_v_act, self.a_sdpa_bhsd, self.sdpa_scale, true, self.past_u32, .mlx);
                    }
                    enc.memoryBarrierBuffers();
                    try qs_ops.ops.copyStrided(self.ctx.dev, &self.ctx.pipelines, enc, viewMhdFromBhsd(self.a_sdpa_bhsd, self.mi, fx.ATTN_HQ, fx.ATTN_HD), firstRows(self.a_mhd, self.m));
                    enc.memoryBarrierBuffers();
                    _ = try nax_bf16.sigtab_gates.encodeSigmoidGateMul(self.ctx.dev, &self.ctx.pipelines, enc, .{
                        .x = try viewAs(self.a_mhd, &.{ self.mi, fx.ATTN_HQ * fx.ATTN_HD }, .bfloat16),
                        .gate = try viewAs(self.a_q_gate, &.{ self.mi, fx.ATTN_HQ * fx.ATTN_HD }, .bfloat16),
                        .sigtab = self.sigtab,
                        .y_out = firstRows(self.sdpa_out, self.m),
                        .group_size = 1,
                    });
                    enc.memoryBarrierBuffers();
                    _ = try nax_bf16.affine_matmul.encodeAffineMatmul(&self.ctx.dev, &self.ctx.pipelines, enc, .{ .bits = 8, .group_size = 64 }, firstRows(self.sdpa_out, self.m), self.w_ao.w_q, self.w_ao.scales, self.w_ao.biases, firstRows(self.y_h, self.m), null);
                }
                fn runNew(self: *const @This(), enc: *qs.Encoder) anyerror!void {
                    _ = try rq.encodeGroup4Q8G64(self.ctx.dev, &self.ctx.pipelines, enc, .{
                        .x_in = firstRows(self.x_h, self.m),
                        .m0 = self.w_aq.asWeights(),
                        .m1 = self.w_ak.asWeights(),
                        .m2 = self.w_av.asWeights(),
                        .m3 = self.w_ai.asWeights(),
                        .y0 = firstRows(self.a_q_full, self.m),
                        .y1 = firstRows(self.a_k_raw, self.m),
                        .y2 = firstRows(self.a_v_raw, self.m),
                        .y3 = firstRows(self.a_idx, self.m),
                    });
                    enc.memoryBarrierBuffers();
                    _ = try qsa.encodeOq4ePrepQk(self.ctx.dev, &self.ctx.pipelines, enc, .{
                        .q_proj = firstRows(self.a_q_full, self.m),
                        .k_proj = firstRows(self.a_k_raw, self.m),
                        .v_proj = firstRows(self.a_v_raw, self.m),
                        .q_scale = self.q_scale,
                        .k_scale = self.k_scale,
                        .inv_freq = self.inv_freq,
                        .queries = self.q_rot,
                        .kv_k_cache = self.kv_k_cache,
                        .kv_v_cache = self.kv_v_cache,
                        .gate_sig = firstRows(self.gate_sig, self.m),
                        .kv_pos = self.past_u32,
                        .eps = fx.EPS,
                    });
                    enc.memoryBarrierBuffers();
                    _ = try qsa.encodeDenseSdpaUnified(self.ctx.dev, &self.ctx.pipelines, enc, .{
                        .queries = self.q_rot,
                        .kv_k_cache = self.kv_k_cache,
                        .kv_v_cache = self.kv_v_cache,
                        .gate_in = firstRows(self.gate_sig, self.m),
                        .out = firstRows(self.sdpa_out, self.m),
                        .n_keys = self.past_u32 + self.m_u32,
                        .scale = self.sdpa_scale,
                        .epilogue = .bf16,
                        .gate_mode = .pre_sigmoid_bf16,
                        .scratch = .{ .maxs = self.sc_maxs, .sums = self.sc_sums, .p1_outs = self.sc_p1_outs, .p2_partials = self.sc_p2_parts },
                    });
                    enc.memoryBarrierBuffers();
                    _ = try rq.encodeQ8G64(self.ctx.dev, &self.ctx.pipelines, enc, .{
                        .x_in = firstRows(self.sdpa_out, self.m),
                        .w_q = self.w_ao.w_q,
                        .scales = self.w_ao.scales,
                        .biases = self.w_ao.biases,
                        .y_out = firstRows(self.y_h, self.m),
                    });
                }
            };
            const c: C = .{
                .ctx = &ctx, .m = m, .mi = mi, .m_u32 = m_u32, .past_u32 = past_u32, .total_kv_i = total_kv_i, .sdpa_scale = sdpa_scale,
                .x_h = x_h, .w_aq = w_aq, .w_ak = w_ak, .w_av = w_av, .w_ai = w_ai, .w_ao = w_ao,
                .a_q_full = a_q_full, .a_q_raw = a_q_raw, .a_q_gate = a_q_gate, .a_q_norm = a_q_norm,
                .a_k_raw = a_k_raw, .a_k_norm = a_k_norm, .a_v_raw = a_v_raw, .a_idx = a_idx,
                .q_norm_bf16 = q_norm_bf16, .k_norm_bf16 = k_norm_bf16,
                .q_rot = q_rot, .k_rot = k_rot, .kv_k_cache = kv_k_cache, .kv_v_cache = kv_v_cache,
                .a_sdpa_bhsd = a_sdpa_bhsd, .a_mhd = a_mhd, .sigtab = sigtab, .sdpa_out = sdpa_out, .y_h = y_h,
                .q_scale = q_scale, .k_scale = k_scale, .inv_freq = inv_freq, .gate_sig = gate_sig,
                .sc_maxs = sc_maxs, .sc_sums = sc_sums, .sc_p1_outs = sc_p1_outs, .sc_p2_parts = sc_p2_parts,
            };
            const lbl = std.fmt.bufPrint(&lbuf, "{s}_M{d}", .{ cfg_p[1], m }) catch cfg_p[1];
            _ = try harness.runStandardSpeedRow(allocator, &gate, &ctx, lbl, &c, C.runOld, C.runNew, &.{}, .{});
        }

        // 4. LM head Q6-G64 [248320, 2048]: affine_matmul + cast vs encodeQ6G64(f32)
        {
            const C = struct {
                ctx: *qs.Context,
                m: usize,
                x_h: qs.Tensor,
                w_lm: AffineTensors,
                y_lm_bf16: qs.Tensor,
                y_lm_f32: qs.Tensor,

                fn runOld(self: *const @This(), enc: *qs.Encoder) anyerror!void {
                    _ = try nax_bf16.affine_matmul.encodeAffineMatmul(&self.ctx.dev, &self.ctx.pipelines, enc, .{ .bits = 6, .group_size = 64 }, firstRows(self.x_h, self.m), self.w_lm.w_q, self.w_lm.scales, self.w_lm.biases, firstRows(self.y_lm_bf16, self.m), null);
                    enc.memoryBarrierBuffers();
                    try qs_ops.ops.cast(self.ctx.dev, &self.ctx.pipelines, enc, firstRows(self.y_lm_bf16, self.m), firstRows(self.y_lm_f32, self.m));
                }
                fn runNew(self: *const @This(), enc: *qs.Encoder) anyerror!void {
                    _ = try rq.encodeQ6G64(self.ctx.dev, &self.ctx.pipelines, enc, .{
                        .x_in = firstRows(self.x_h, self.m),
                        .w_q = self.w_lm.w_q,
                        .scales = self.w_lm.scales,
                        .biases = self.w_lm.biases,
                        .y_out = firstRows(self.y_lm_f32, self.m),
                    });
                }
            };
            const c: C = .{ .ctx = &ctx, .m = m, .x_h = x_h, .w_lm = w_lm, .y_lm_bf16 = y_lm_bf16, .y_lm_f32 = y_lm_f32 };
            const lbl = std.fmt.bufPrint(&lbuf, "lm_head_q6_M{d}", .{m}) catch "lm_head_q6";
            _ = try harness.runStandardSpeedRow(allocator, &gate, &ctx, lbl, &c, C.runOld, C.runNew, &.{}, .{});
        }
    }

    try gate.finish(ms.len * 5, "oq4e_gdn_attn_lm");
    try harness.doneSpeedGate();
    speed_done = true;
}
