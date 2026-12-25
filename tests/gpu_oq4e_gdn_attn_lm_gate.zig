// SPDX-License-Identifier: Apache-2.0
//! Stock MLX 0.33.0 0-ULP parity + negative contract + M5 Ultra A/B/B/A speed gate for the
//! oQ4e decode KGDAG kernels (`groups/nax_bf16`, `groups/gdn`, `groups/qsa`):
//!   - `RowExactAffineQmvCore` (Q8-G64 single & group4, Q6-G64 BF16 & F32-direct)
//!   - `GdnOq4eDecodeStepCore` (single-dispatch conv+L2+decay/beta+F32-state+norm-gate)
//!   - `AttnOq4ePrepQkCore` + `AttnOq4eDenseSdpa{Chains,Combine}Core` (Plan 1 & Plan 2)

const std = @import("std");
const qs = @import("quicksilver");
const nax_bf16 = @import("turbonax_nax_bf16");
const gdn = @import("turbonax_gdn");
const qsa = @import("turbonax_qsa");
const fx = @import("oq4e_gdn_attn_lm_fixture.zig");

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

    const sc_maxs = try arena.allocTensor(&.{fx.ROWS * fx.ATTN_HQ * qsa.oq4e_attn_decode.TWO_PASS_BLOCKS}, .float32);
    const sc_sums = try arena.allocTensor(&.{fx.ROWS * fx.ATTN_HQ * qsa.oq4e_attn_decode.TWO_PASS_BLOCKS}, .float32);
    const sc_p1_outs = try arena.allocTensor(&.{fx.ROWS * fx.ATTN_HQ * fx.ATTN_HD * 32}, .float32);
    const sc_p2_parts = try arena.allocTensor(&.{fx.ROWS * fx.ATTN_HQ * qsa.oq4e_attn_decode.TWO_PASS_BLOCKS * fx.ATTN_HD}, .bfloat16);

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
            _ = try qsa.encodeOq4eDenseSdpaGate(ctx.dev, &ctx.pipelines, &enc, .{
                .queries = q_rot,
                .kv_k_cache = kv_k_cache,
                .kv_v_cache = kv_v_cache,
                .gate_sig = firstRows(gate_sig, m),
                .out = firstRows(sdpa_out, m),
                .n_keys = @intCast(pl.past + m),
                .scale = sdpa_scale,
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

test "gpu-oq4e-gdn-attn-lm-parity: negative OpContract guards fail closed" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    if (!nax(&ctx)) return error.SkipZigTest;

    // Boundary checks on dense SDPA plan selection (incl. 1024 straddle & >= 16384 refusal).
    try std.testing.expectEqual(@as(?qsa.Oq4eDenseSdpaPlan, .plan1), qsa.selectDenseSdpaPlan(1, 1023));
    try std.testing.expectEqual(@as(?qsa.Oq4eDenseSdpaPlan, .split_p1_p2), qsa.selectDenseSdpaPlan(1020, 1025));
    try std.testing.expectEqual(@as(?qsa.Oq4eDenseSdpaPlan, .plan2), qsa.selectDenseSdpaPlan(1024, 16383));
    try std.testing.expectEqual(@as(?qsa.Oq4eDenseSdpaPlan, null), qsa.selectDenseSdpaPlan(16380, 16385));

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

    // 1. encodeQ8G64: M=17 and K not multiple of 256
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

    // 2. encodeGroup4Q8G64: M=17 and mismatched K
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

    // 3. encodeQ6G64: M=17 and wrong w_q cols (Q8 w_q passed to Q6)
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

    // 6. encodeOq4eDenseSdpaGate: n_keys < rows (InvalidShape) and n_keys >= 16384 (UnsupportedPlan)
    const p_maxs = try arena.allocTensor(&.{2 * fx.ATTN_HQ * 128}, .float32);
    const p_sums = try arena.allocTensor(&.{2 * fx.ATTN_HQ * 128}, .float32);
    const p_p1 = try arena.allocTensor(&.{2 * fx.ATTN_HQ * 32 * fx.ATTN_HD}, .float32);
    const p_p2 = try arena.allocTensor(&.{2 * fx.ATTN_HQ * 128 * fx.ATTN_HD}, .bfloat16);
    try std.testing.expectError(error.InvalidShape, qsa.encodeOq4eDenseSdpaGate(ctx.dev, &ctx.pipelines, &enc, .{
        .queries = p_q,
        .kv_k_cache = p_kvk,
        .kv_v_cache = p_kvv,
        .gate_sig = p_gs,
        .out = p_out,
        .n_keys = 1,
        .scale = 0.0625,
        .scratch = .{ .maxs = p_maxs, .sums = p_sums, .p1_outs = p_p1, .p2_partials = p_p2 },
    }));
    try std.testing.expectError(error.UnsupportedPlan, qsa.encodeOq4eDenseSdpaGate(ctx.dev, &ctx.pipelines, &enc, .{
        .queries = p_q,
        .kv_k_cache = p_kvk,
        .kv_v_cache = p_kvv,
        .gate_sig = p_gs,
        .out = p_out,
        .n_keys = 16384,
        .scale = 0.0625,
        .scratch = .{ .maxs = p_maxs, .sums = p_sums, .p1_outs = p_p1, .p2_partials = p_p2 },
    }));

    enc.end();
    cb.release();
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

test "gpu-oq4e-gdn-attn-lm-gate: M5 Ultra A/B/B/A micro-speed gate across 1..16 rows" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    if (!nax(&ctx)) return error.SkipZigTest;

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

    // GDN step buffers (disjoint conv_out!)
    const conv_w = try arena.allocTensor(&.{ fx.GDN_C, 4 }, .bfloat16);
    const a_log = try arena.allocTensor(&.{fx.GDN_HV}, .bfloat16);
    const dt_bias = try arena.allocTensor(&.{fx.GDN_HV}, .bfloat16);
    const norm_w = try arena.allocTensor(&.{fx.GDN_DV}, .bfloat16);
    const conv_in = try arena.allocTensor(&.{ 3, fx.GDN_C }, .bfloat16);
    const conv_out = try arena.allocTensor(&.{ 3, fx.GDN_C }, .bfloat16);
    const state_io = try arena.allocTensor(&.{ fx.GDN_HV, fx.GDN_DV, fx.GDN_DK }, .float32);
    const y_gated = try arena.allocTensor(&.{ fx.ROWS, 4096 }, .bfloat16);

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

    const ITERS: usize = 20;
    const REPS: usize = 7;
    const REGRESS_TOL: f64 = 1.02;
    std.debug.print("\n=== oQ4e GDN/Attn/LM-head A/B/B/A micro-speed gate (us/call, median of {d}) ===\n", .{REPS});

    for ([_]usize{ 1, 2, 3, 4, 8, 16 }) |m| {
        const mi: i32 = @intCast(m);
        const m_u32: u32 = @intCast(m);
        var a_us: [REPS]f64 = undefined;
        var b_us: [REPS]f64 = undefined;

        // 1. GDN in-proj: 4x affine_matmul vs 1x encodeGroup4Q8G64
        for (0..REPS) |rep| {
            for (0..2) |pass| {
                const is_b = ((rep + pass) & 1) == 1;
                var cb = try ctx.beginCommandBuffer(true);
                var enc = try cb.beginComputeConcurrent();
                for (0..ITERS) |_| {
                    if (!is_b) {
                        _ = try nax_bf16.affine_matmul.encodeAffineMatmul(&ctx.dev, &ctx.pipelines, &enc, .{ .bits = 8, .group_size = 64 }, firstRows(x_h, m), w_qkv.w_q, w_qkv.scales, w_qkv.biases, firstRows(y_qkv, m), null);
                        _ = try nax_bf16.affine_matmul.encodeAffineMatmul(&ctx.dev, &ctx.pipelines, &enc, .{ .bits = 8, .group_size = 64 }, firstRows(x_h, m), w_z.w_q, w_z.scales, w_z.biases, firstRows(y_z, m), null);
                        _ = try nax_bf16.affine_matmul.encodeAffineMatmul(&ctx.dev, &ctx.pipelines, &enc, .{ .bits = 8, .group_size = 64 }, firstRows(x_h, m), w_b.w_q, w_b.scales, w_b.biases, firstRows(y_b, m), null);
                        _ = try nax_bf16.affine_matmul.encodeAffineMatmul(&ctx.dev, &ctx.pipelines, &enc, .{ .bits = 8, .group_size = 64 }, firstRows(x_h, m), w_a.w_q, w_a.scales, w_a.biases, firstRows(y_a, m), null);
                    } else {
                        _ = try rq.encodeGroup4Q8G64(ctx.dev, &ctx.pipelines, &enc, .{
                            .x_in = firstRows(x_h, m),
                            .m0 = w_qkv.asWeights(),
                            .m1 = w_z.asWeights(),
                            .m2 = w_b.asWeights(),
                            .m3 = w_a.asWeights(),
                            .y0 = firstRows(y_qkv, m),
                            .y1 = firstRows(y_z, m),
                            .y2 = firstRows(y_b, m),
                            .y3 = firstRows(y_a, m),
                        });
                    }
                    enc.memoryBarrierBuffers();
                }
                enc.end();
                const tm = try cb.commitAndWait();
                const us = (tm.elapsedMs() * 1000.0) / @as(f64, ITERS);
                if (is_b) b_us[rep] = us else a_us[rep] = us;
            }
        }
        std.mem.sort(f64, &a_us, {}, std.sort.asc(f64));
        std.mem.sort(f64, &b_us, {}, std.sort.asc(f64));
        std.debug.print("M={d:2} gdn_in4   : old={d:7.2} us  new={d:7.2} us  speedup={d:5.2}x\n", .{ m, a_us[REPS / 2], b_us[REPS / 2], a_us[REPS / 2] / b_us[REPS / 2] });
        try std.testing.expect(b_us[REPS / 2] <= a_us[REPS / 2] * REGRESS_TOL);

        // 2. GDN/Attn out_proj [2048, 4096]: affine_matmul vs encodeQ8G64
        for (0..REPS) |rep| {
            for (0..2) |pass| {
                const is_b = ((rep + pass) & 1) == 1;
                var cb = try ctx.beginCommandBuffer(true);
                var enc = try cb.beginCompute();
                for (0..ITERS) |_| {
                    if (!is_b) {
                        _ = try nax_bf16.affine_matmul.encodeAffineMatmul(&ctx.dev, &ctx.pipelines, &enc, .{ .bits = 8, .group_size = 64 }, firstRows(x_4k, m), w_gdn_out.w_q, w_gdn_out.scales, w_gdn_out.biases, firstRows(y_h, m), null);
                    } else {
                        _ = try rq.encodeQ8G64(ctx.dev, &ctx.pipelines, &enc, .{
                            .x_in = firstRows(x_4k, m),
                            .w_q = w_gdn_out.w_q,
                            .scales = w_gdn_out.scales,
                            .biases = w_gdn_out.biases,
                            .y_out = firstRows(y_h, m),
                        });
                    }
                    enc.memoryBarrierBuffers();
                }
                enc.end();
                const tm = try cb.commitAndWait();
                const us = (tm.elapsedMs() * 1000.0) / @as(f64, ITERS);
                if (is_b) b_us[rep] = us else a_us[rep] = us;
            }
        }
        std.mem.sort(f64, &a_us, {}, std.sort.asc(f64));
        std.mem.sort(f64, &b_us, {}, std.sort.asc(f64));
        std.debug.print("M={d:2} out_proj  : old={d:7.2} us  new={d:7.2} us  speedup={d:5.2}x\n", .{ m, a_us[REPS / 2], b_us[REPS / 2], a_us[REPS / 2] / b_us[REPS / 2] });
        try std.testing.expect(b_us[REPS / 2] <= a_us[REPS / 2] * REGRESS_TOL);

        // 3. Full-Attention FULL 15-dispatch old chain vs 5-dispatch new chain (Plan 1 past=65 & Plan 2 past=1040)
        const q_rot = try arena.allocTensor(&.{ 1, fx.ATTN_HQ, mi, fx.ATTN_HD }, .bfloat16);
        const k_rot = try arena.allocTensor(&.{ 1, fx.ATTN_HKV, mi, fx.ATTN_HD }, .bfloat16);
        const a_sdpa_bhsd = try arena.allocTensor(&.{ 1, fx.ATTN_HQ, mi, fx.ATTN_HD }, .bfloat16);
        inline for (.{ .{ fx.ATTN_PAST_P1, "attn_p1  " }, .{ fx.ATTN_PAST_P2, "attn_p2  " } }) |cfg_p| {
            const past_u32: u32 = @intCast(cfg_p[0]);
            const total_kv_i: i32 = @intCast(past_u32 + m_u32);
            for (0..REPS) |rep| {
                for (0..2) |pass| {
                    const is_b = ((rep + pass) & 1) == 1;
                    var cb = try ctx.beginCommandBuffer(true);
                    var enc = try cb.beginComputeConcurrent();
                    for (0..ITERS) |_| {
                        if (!is_b) {
                            _ = try nax_bf16.affine_matmul.encodeAffineMatmul(&ctx.dev, &ctx.pipelines, &enc, .{ .bits = 8, .group_size = 64 }, firstRows(x_h, m), w_aq.w_q, w_aq.scales, w_aq.biases, firstRows(a_q_full, m), null);
                            _ = try nax_bf16.affine_matmul.encodeAffineMatmul(&ctx.dev, &ctx.pipelines, &enc, .{ .bits = 8, .group_size = 64 }, firstRows(x_h, m), w_ak.w_q, w_ak.scales, w_ak.biases, firstRows(a_k_raw, m), null);
                            _ = try nax_bf16.affine_matmul.encodeAffineMatmul(&ctx.dev, &ctx.pipelines, &enc, .{ .bits = 8, .group_size = 64 }, firstRows(x_h, m), w_av.w_q, w_av.scales, w_av.biases, firstRows(a_v_raw, m), null);
                            _ = try nax_bf16.affine_matmul.encodeAffineMatmul(&ctx.dev, &ctx.pipelines, &enc, .{ .bits = 8, .group_size = 64 }, firstRows(x_h, m), w_ai.w_q, w_ai.scales, w_ai.biases, firstRows(a_idx, m), null);
                            enc.memoryBarrierBuffers();
                            try qs.ops.stridedSliceCopyBf16(ctx.dev, &ctx.pipelines, &enc, firstRows(a_q_full, m), firstRows(a_q_raw, m), m_u32 * fx.ATTN_HQ, 2, 0, 1, fx.ATTN_HD);
                            try qs.ops.stridedSliceCopyBf16(ctx.dev, &ctx.pipelines, &enc, firstRows(a_q_full, m), firstRows(a_q_gate, m), m_u32 * fx.ATTN_HQ, 2, 1, 1, fx.ATTN_HD);
                            enc.memoryBarrierBuffers();
                            try qs.ops.rmsNorm(ctx.dev, &ctx.pipelines, &enc, try viewAs(a_q_raw, &.{ mi * fx.ATTN_HQ, fx.ATTN_HD }, .bfloat16), q_norm_bf16, try viewAs(a_q_norm, &.{ mi * fx.ATTN_HQ, fx.ATTN_HD }, .bfloat16), fx.EPS, .fast_lossless);
                            try qs.ops.rmsNorm(ctx.dev, &ctx.pipelines, &enc, try viewAs(a_k_raw, &.{ mi * fx.ATTN_HKV, fx.ATTN_HD }, .bfloat16), k_norm_bf16, try viewAs(a_k_norm, &.{ mi * fx.ATTN_HKV, fx.ATTN_HD }, .bfloat16), fx.EPS, .fast_lossless);
                            enc.memoryBarrierBuffers();
                            const q_bhsd = viewBhsdFromMhd(firstRows(a_q_norm, m), mi, fx.ATTN_HQ, fx.ATTN_HD);
                            const k_bhsd = viewBhsdFromMhd(firstRows(a_k_norm, m), mi, fx.ATTN_HKV, fx.ATTN_HD);
                            const v_bhsd = viewBhsdFromMhd(try viewAs(a_v_raw, &.{ mi, fx.ATTN_HKV, fx.ATTN_HD }, .bfloat16), mi, fx.ATTN_HKV, fx.ATTN_HD);
                            try qs.ops.rope(ctx.dev, &ctx.pipelines, &enc, q_bhsd, q_rot, fx.ATTN_ROT, false, fx.ROPE_THETA, 1.0, @intCast(past_u32), .mlx);
                            try qs.ops.rope(ctx.dev, &ctx.pipelines, &enc, k_bhsd, k_rot, fx.ATTN_ROT, false, fx.ROPE_THETA, 1.0, @intCast(past_u32), .mlx);
                            enc.memoryBarrierBuffers();
                            try qs.ops.kvAppendPairBf16(ctx.dev, &ctx.pipelines, &enc, k_rot, v_bhsd, kv_k_cache, kv_v_cache, past_u32);
                            enc.memoryBarrierBuffers();
                            const kv_k_act = sliceKvActive(kv_k_cache, total_kv_i);
                            const kv_v_act = sliceKvActive(kv_v_cache, total_kv_i);
                            if (m_u32 >= 9) {
                                try qs.mlx_sdpa_stock.dispatchFull(ctx.dev, &ctx.pipelines, &enc, q_rot, kv_k_act, kv_v_act, null, .{ 0, 0, 0 }, null, a_sdpa_bhsd, sdpa_scale, true, -1, true, 64, 32, 4, 2, .mlx_abi);
                            } else {
                                try qs.ops.sdpa(ctx.dev, &ctx.pipelines, &enc, q_rot, kv_k_act, kv_v_act, a_sdpa_bhsd, sdpa_scale, true, past_u32, .mlx);
                            }
                            enc.memoryBarrierBuffers();
                            try qs.ops.copyStrided(ctx.dev, &ctx.pipelines, &enc, viewMhdFromBhsd(a_sdpa_bhsd, mi, fx.ATTN_HQ, fx.ATTN_HD), firstRows(a_mhd, m));
                            enc.memoryBarrierBuffers();
                            _ = try nax_bf16.sigtab_gates.encodeSigmoidGateMul(ctx.dev, &ctx.pipelines, &enc, .{
                                .x = try viewAs(a_mhd, &.{ mi, fx.ATTN_HQ * fx.ATTN_HD }, .bfloat16),
                                .gate = try viewAs(a_q_gate, &.{ mi, fx.ATTN_HQ * fx.ATTN_HD }, .bfloat16),
                                .sigtab = sigtab,
                                .y_out = firstRows(sdpa_out, m),
                                .group_size = 1,
                            });
                            enc.memoryBarrierBuffers();
                            _ = try nax_bf16.affine_matmul.encodeAffineMatmul(&ctx.dev, &ctx.pipelines, &enc, .{ .bits = 8, .group_size = 64 }, firstRows(sdpa_out, m), w_ao.w_q, w_ao.scales, w_ao.biases, firstRows(y_h, m), null);
                        } else {
                            _ = try rq.encodeGroup4Q8G64(ctx.dev, &ctx.pipelines, &enc, .{
                                .x_in = firstRows(x_h, m),
                                .m0 = w_aq.asWeights(),
                                .m1 = w_ak.asWeights(),
                                .m2 = w_av.asWeights(),
                                .m3 = w_ai.asWeights(),
                                .y0 = firstRows(a_q_full, m),
                                .y1 = firstRows(a_k_raw, m),
                                .y2 = firstRows(a_v_raw, m),
                                .y3 = firstRows(a_idx, m),
                            });
                            enc.memoryBarrierBuffers();
                            _ = try qsa.encodeOq4ePrepQk(ctx.dev, &ctx.pipelines, &enc, .{
                                .q_proj = firstRows(a_q_full, m),
                                .k_proj = firstRows(a_k_raw, m),
                                .v_proj = firstRows(a_v_raw, m),
                                .q_scale = q_scale,
                                .k_scale = k_scale,
                                .inv_freq = inv_freq,
                                .queries = q_rot,
                                .kv_k_cache = kv_k_cache,
                                .kv_v_cache = kv_v_cache,
                                .gate_sig = firstRows(gate_sig, m),
                                .kv_pos = past_u32,
                                .eps = fx.EPS,
                            });
                            enc.memoryBarrierBuffers();
                            _ = try qsa.encodeOq4eDenseSdpaGate(ctx.dev, &ctx.pipelines, &enc, .{
                                .queries = q_rot,
                                .kv_k_cache = kv_k_cache,
                                .kv_v_cache = kv_v_cache,
                                .gate_sig = firstRows(gate_sig, m),
                                .out = firstRows(sdpa_out, m),
                                .n_keys = past_u32 + m_u32,
                                .scale = sdpa_scale,
                                .scratch = .{ .maxs = sc_maxs, .sums = sc_sums, .p1_outs = sc_p1_outs, .p2_partials = sc_p2_parts },
                            });
                            enc.memoryBarrierBuffers();
                            _ = try rq.encodeQ8G64(ctx.dev, &ctx.pipelines, &enc, .{
                                .x_in = firstRows(sdpa_out, m),
                                .w_q = w_ao.w_q,
                                .scales = w_ao.scales,
                                .biases = w_ao.biases,
                                .y_out = firstRows(y_h, m),
                            });
                        }
                        enc.memoryBarrierBuffers();
                    }
                    enc.end();
                    const tm = try cb.commitAndWait();
                    const us = (tm.elapsedMs() * 1000.0) / @as(f64, ITERS);
                    if (is_b) b_us[rep] = us else a_us[rep] = us;
                }
            }
            std.mem.sort(f64, &a_us, {}, std.sort.asc(f64));
            std.mem.sort(f64, &b_us, {}, std.sort.asc(f64));
            std.debug.print("M={d:2} {s} : old={d:7.2} us  new={d:7.2} us  speedup={d:5.2}x\n", .{ m, cfg_p[1], a_us[REPS / 2], b_us[REPS / 2], a_us[REPS / 2] / b_us[REPS / 2] });
            try std.testing.expect(b_us[REPS / 2] <= a_us[REPS / 2] * REGRESS_TOL);
        }

        // 4. LM head Q6-G64 [248320, 2048]: affine_matmul + cast vs encodeQ6G64(f32)
        for (0..REPS) |rep| {
            for (0..2) |pass| {
                const is_b = ((rep + pass) & 1) == 1;
                var cb = try ctx.beginCommandBuffer(true);
                var enc = try cb.beginCompute();
                for (0..5) |_| {
                    if (!is_b) {
                        _ = try nax_bf16.affine_matmul.encodeAffineMatmul(&ctx.dev, &ctx.pipelines, &enc, .{ .bits = 6, .group_size = 64 }, firstRows(x_h, m), w_lm.w_q, w_lm.scales, w_lm.biases, firstRows(y_lm_bf16, m), null);
                        enc.memoryBarrierBuffers();
                        try qs.ops.cast(ctx.dev, &ctx.pipelines, &enc, firstRows(y_lm_bf16, m), firstRows(y_lm_f32, m));
                    } else {
                        _ = try rq.encodeQ6G64(ctx.dev, &ctx.pipelines, &enc, .{
                            .x_in = firstRows(x_h, m),
                            .w_q = w_lm.w_q,
                            .scales = w_lm.scales,
                            .biases = w_lm.biases,
                            .y_out = firstRows(y_lm_f32, m),
                        });
                    }
                    enc.memoryBarrierBuffers();
                }
                enc.end();
                const tm = try cb.commitAndWait();
                const us = (tm.elapsedMs() * 1000.0) / 5.0;
                if (is_b) b_us[rep] = us else a_us[rep] = us;
            }
        }
        std.mem.sort(f64, &a_us, {}, std.sort.asc(f64));
        std.mem.sort(f64, &b_us, {}, std.sort.asc(f64));
        std.debug.print("M={d:2} lm_head_q6: old={d:7.2} us  new={d:7.2} us  speedup={d:5.2}x\n", .{ m, a_us[REPS / 2], b_us[REPS / 2], a_us[REPS / 2] / b_us[REPS / 2] });
        try std.testing.expect(b_us[REPS / 2] <= a_us[REPS / 2] * REGRESS_TOL);

        // 5. Fused GDN step standalone latency (old 4-dispatch chain lives in qwen4; full 9 vs 3 A/B runs on server)
        var gdn_us: [REPS]f64 = undefined;
        for (0..REPS) |rep| {
            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            for (0..ITERS) |_| {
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
                    .state_out = state_io,
                    .out = firstRows(y_gated, m),
                    .eps = fx.EPS,
                });
                enc.memoryBarrierBuffers();
            }
            enc.end();
            gdn_us[rep] = ((try cb.commitAndWait()).elapsedMs() * 1000.0) / @as(f64, ITERS);
        }
        std.mem.sort(f64, &gdn_us, {}, std.sort.asc(f64));
        std.debug.print("M={d:2} gdn_step  : new={d:7.2} us (1 dispatch, disjoint conv_out)\n", .{ m, gdn_us[REPS / 2] });
    }
}
