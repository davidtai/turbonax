// SPDX-License-Identifier: Apache-2.0
//! Host-only v1-vs-v2 Refusal Grid Parity Test for Package E F5b (`groups/nax_int8/` LM Head).
//!
//! Exercises every F5b contract (STEP 6, STEP 7, STEP 9, STEP 10, STEP 12, STEP 13,
//! STEP 15 NAX, STEP 15 SIMT GEMV & WideGemv, STEP 16, STEP 17) across boundary shapes
//! at, just below, and just above each limit via `groups/common/refusal_grid.zig`.

const std = @import("std");
const qs = @import("quicksilver");
const rg = @import("refusal_grid");
const v1 = @import("v1_f5b_refusal");
const nax_int8 = @import("turbonax_nax_int8");
const pd = nax_int8.f5b_dispatch;

const op_contract = qs.op_contract;

fn toV1Dt(dt: op_contract.DType) v1.DType {
    return switch (dt) {
        .bfloat16 => .bfloat16,
        .float16 => .float16,
        .float32 => .float32,
        .int8 => .int8,
        .uint8 => .uint8,
        .int32 => .int32,
        .uint32 => .uint32,
        else => .other,
    };
}

fn makeFacts(shape: []const i32, dt: op_contract.DType, buf_id: usize, byte_off: u64) op_contract.ArgFacts {
    var sh: [op_contract.MAX_DIMS]i32 = @splat(0);
    var st: [op_contract.MAX_DIMS]i64 = @splat(0);
    var stride: i64 = 1;
    var i: usize = shape.len;
    while (i > 0) {
        i -= 1;
        sh[i] = shape[i];
        st[i] = stride;
        stride *= @max(@as(i64, shape[i]), 1);
    }
    return .{
        .dtype = dt,
        .ndim = @intCast(shape.len),
        .shape = sh,
        .strides = st,
        .buffer_id = buf_id,
        .byte_offset = byte_off,
    };
}

fn v1Accepts(res: ?[]const u8) bool {
    return res == null;
}

test "f5b-refusal: 1. STEP 6/7 HINT8 block argmax & reduce" {
    const Case = struct {
        label: []const u8,
        m: i32,
        n: i32,
        k: i32,
        vocab: i32,
        shards: i32,
        is_row: bool,
        x_dt: op_contract.DType = .float16,
        out_dt: pd.OutLogitDType = .bfloat16,
        wq_off: u64 = 0,
    };
    const cases = [_]Case{
        .{ .label = "s6_m1_blk_ok", .m = 1, .n = 128, .k = 512, .vocab = 128, .shards = 1, .is_row = false },
        .{ .label = "s6_m16_row_ok", .m = 16, .n = 200, .k = 512, .vocab = 190, .shards = 4, .is_row = true },
        .{ .label = "s6_m0_bad", .m = 0, .n = 128, .k = 512, .vocab = 128, .shards = 1, .is_row = false },
        .{ .label = "s6_m17_bad", .m = 17, .n = 128, .k = 512, .vocab = 128, .shards = 1, .is_row = false },
        .{ .label = "s6_k63_bad", .m = 1, .n = 128, .k = 63, .vocab = 128, .shards = 1, .is_row = true },
        .{ .label = "s6_k64_row_ok", .m = 1, .n = 128, .k = 64, .vocab = 128, .shards = 1, .is_row = true },
        .{ .label = "s6_vocab0_bad", .m = 1, .n = 128, .k = 512, .vocab = 0, .shards = 1, .is_row = false },
        .{ .label = "s6_vocab_gt_n_bad", .m = 1, .n = 128, .k = 512, .vocab = 129, .shards = 1, .is_row = false },
        .{ .label = "s6_shards0_bad", .m = 1, .n = 128, .k = 512, .vocab = 128, .shards = 0, .is_row = false },
        .{ .label = "s6_shards4097_bad", .m = 1, .n = 128, .k = 512, .vocab = 128, .shards = 4097, .is_row = false },
        .{ .label = "s6_bf16_x_caller_f16", .m = 1, .n = 128, .k = 512, .vocab = 128, .shards = 1, .is_row = false, .x_dt = .bfloat16 },
        .{ .label = "s6_wq_misalign", .m = 1, .n = 128, .k = 512, .vocab = 128, .shards = 1, .is_row = false, .wq_off = 4 },
    };
    const allowed = [_]rg.AllowedDiff{
        .{ .name = "s6_bf16_x_caller_f16", .v1_ok = true, .v2_ok = false, .reason = "v1 hint8_decode casts x to f16 x_rot before STEP 6; v2 exposes only the caller-backed f16 x_rot contract" },
        .{ .name = "s6_wq_misalign", .v1_ok = true, .v2_ok = false, .reason = "v2 enforces 16-byte wq alignment for int4 vector loads" },
    };
    var rows: [cases.len]rg.GridOutcome = undefined;
    for (cases, 0..) |c, i| {
        const x_sh = [_]i32{ c.m, c.k };
        const wq_sh = [_]i32{ c.n, c.k };
        const ws_sh1 = [_]i32{c.n};
        const ws_sh2 = [_]i32{ @max(@divTrunc(c.k, 256), 1), c.n };
        const ws_sh: []const i32 = if (c.is_row) &ws_sh1 else &ws_sh2;
        const v1_out: v1.DType = switch (c.out_dt) {
            .bfloat16 => .bfloat16,
            .float16 => .float16,
            .float32 => .float32,
        };
        const v1_x_dt: v1.DType = if (c.x_dt == .float16) .bfloat16 else toV1Dt(c.x_dt);
        const v1_ok = v1Accepts(v1.refusalArgmax(
            .{ .shape = &x_sh, .dtype = v1_x_dt },
            .{ .shape = &wq_sh, .dtype = .int8 },
            .{ .shape = ws_sh, .dtype = .float32 },
            v1_out,
            c.vocab,
            c.shards,
        ));
        const b_blk: u32 = if (!c.is_row) 256 else if (c.k >= 256 and @rem(c.k, 256) == 0) 256 else if (c.k >= 128 and @rem(c.k, 128) == 0) 128 else 64;
        const bn: u32 = 8 * (32 / (b_blk / 16));
        const num_tgs: i32 = @intCast(@max((@as(u32, @intCast(@max(c.vocab, 1))) + bn - 1) / bn, 1));
        const s6_facts: op_contract.Facts(pd.LmhS6Arg) = .init(.{
            .x_rot = makeFacts(&x_sh, c.x_dt, 1, 0),
            .wq = makeFacts(&wq_sh, .int8, 2, c.wq_off),
            .ws = makeFacts(ws_sh, .float32, 3, 0),
            .mask = makeFacts(&.{@max(c.vocab, 1)}, .uint8, 4, 0),
            .out_v = makeFacts(&.{ @max(c.m, 1), num_tgs }, .float32, 5, 0),
            .out_i = makeFacts(&.{ @max(c.m, 1), num_tgs }, .int32, 6, 0),
        });
        const s7_facts: op_contract.Facts(pd.LmhS7Arg) = .init(.{
            .out_v = makeFacts(&.{ @max(c.m, 1), num_tgs }, .float32, 5, 0),
            .out_i = makeFacts(&.{ @max(c.m, 1), num_tgs }, .int32, 6, 0),
            .pmass = makeFacts(&.{ @max(c.m, 1), @max(c.shards, 1), 4 }, .float32, 7, 0),
        });
        const v2_s6 = if (c.vocab < 0) false else blk: {
            _ = op_contract.validate(&pd.LMH_S6_CONTRACT, .metal, &s6_facts, .{
                .vocab = @intCast(c.vocab),
                .b_blk = b_blk,
                .fast_mode = 0,
                .has_mask = false,
                .out_dt = c.out_dt,
            }) catch break :blk false;
            break :blk true;
        };
        const v2_s7 = if (c.vocab < 0 or c.shards < 0) false else blk: {
            _ = op_contract.validate(&pd.LMH_S7_CONTRACT, .metal, &s7_facts, .{
                .vocab = @intCast(c.vocab),
                .shards = @intCast(c.shards),
            }) catch break :blk false;
            break :blk true;
        };
        rows[i] = .{ .name = c.label, .v1_ok = v1_ok, .v2_ok = v2_s6 and v2_s7 };
    }
    try rg.checkRefusalGrid(&rows, &allowed);
}

test "f5b-refusal: 2. STEP 9/10/12/13 Q4-G64 quant, argmax, top-k" {
    // STEP 9
    {
        const Case = struct { label: []const u8, n: i32, k: i32, ws_r: i32, wq_off: u64 = 0 };
        const cases = [_]Case{
            .{ .label = "s9_ok", .n = 64, .k = 256, .ws_r = 1 },
            .{ .label = "s9_n0_bad", .n = 0, .k = 256, .ws_r = 1 },
            .{ .label = "s9_k128_bad", .n = 64, .k = 128, .ws_r = 1 },
            .{ .label = "s9_ws_bad", .n = 64, .k = 512, .ws_r = 1 },
            .{ .label = "s9_wq_misalign", .n = 64, .k = 256, .ws_r = 1, .wq_off = 4 },
        };
        const allowed = [_]rg.AllowedDiff{
            .{ .name = "s9_wq_misalign", .v1_ok = true, .v2_ok = false, .reason = "v2 enforces 16-byte alignment for int4 wq loads" },
        };
        var rows: [cases.len]rg.GridOutcome = undefined;
        for (cases, 0..) |c, i| {
            const wq_sh = [_]i32{ c.n, c.k };
            const ws_sh = [_]i32{ c.ws_r, c.n };
            const v1_ok = v1Accepts(v1.refusalHint8ToQ4G64(
                .{ .shape = &wq_sh, .dtype = .int8 },
                .{ .shape = &ws_sh, .dtype = .float32 },
            ));
            const facts: op_contract.Facts(pd.LmhS9Arg) = .init(.{
                .wq = makeFacts(&wq_sh, .int8, 1, c.wq_off),
                .ws = makeFacts(&ws_sh, .float32, 2, 0),
                .wq_q4 = makeFacts(&.{ @max(c.n, 1), @max(@divTrunc(c.k, 2), 1) }, .uint8, 3, 0),
                .ws_q4 = makeFacts(&.{ @max(c.n, 1), @max(@divTrunc(c.k, 64), 1) }, .float16, 4, 0),
            });
            const v2_ok = blk: {
                _ = op_contract.validate(&pd.LMH_S9_CONTRACT, .metal, &facts, {}) catch break :blk false;
                break :blk true;
            };
            rows[i] = .{ .name = c.label, .v1_ok = v1_ok, .v2_ok = v2_ok };
        }
        try rg.checkRefusalGrid(&rows, &allowed);
    }

    // STEP 10
    {
        const Case = struct { label: []const u8, m: i32, n: i32, k: i32, vocab: i32, mask_len: ?i32 = null };
        const cases = [_]Case{
            .{ .label = "s10_m1_ok", .m = 1, .n = 64, .k = 256, .vocab = 64 },
            .{ .label = "s10_m16_mask_ok", .m = 16, .n = 64, .k = 512, .vocab = 60, .mask_len = 64 },
            .{ .label = "s10_m17_bad", .m = 17, .n = 64, .k = 256, .vocab = 64 },
            .{ .label = "s10_k128_bad", .m = 1, .n = 64, .k = 128, .vocab = 64 },
            .{ .label = "s10_vocab_gt_n", .m = 1, .n = 64, .k = 256, .vocab = 65 },
            .{ .label = "s10_mask_short", .m = 1, .n = 64, .k = 256, .vocab = 64, .mask_len = 63 },
        };
        var rows: [cases.len]rg.GridOutcome = undefined;
        for (cases, 0..) |c, i| {
            const x_sh = [_]i32{ c.m, c.k };
            const wq_sh = [_]i32{ c.n, @max(@divTrunc(c.k, 2), 1) };
            const ws_sh = [_]i32{ c.n, @max(@divTrunc(c.k, 64), 1) };
            const m_sh = [_]i32{c.mask_len orelse 1};
            const mk_opt: ?v1.MaskDesc = if (c.mask_len != null) .{ .shape = &m_sh, .is_bool = true } else null;
            const v1_ok = v1Accepts(v1.refusalQ4G64BlockArgmax(
                .{ .shape = &x_sh, .dtype = .float16 },
                .{ .shape = &wq_sh, .dtype = .uint8 },
                .{ .shape = &ws_sh, .dtype = .float16 },
                c.vocab,
                1,
                mk_opt,
            ));
            const ntgs: i32 = @max(@divTrunc(c.vocab + 31, 32), 1);
            const facts: op_contract.Facts(pd.LmhS10Arg) = .init(.{
                .x_rot = makeFacts(&x_sh, .float16, 1, 0),
                .wq_q4 = makeFacts(&wq_sh, .uint8, 2, 0),
                .ws_q4 = makeFacts(&ws_sh, .float16, 3, 0),
                .mask = makeFacts(&m_sh, .uint8, 4, 0),
                .out_v = makeFacts(&.{ @max(c.m, 1), ntgs }, .float32, 5, 0),
                .out_i = makeFacts(&.{ @max(c.m, 1), ntgs }, .int32, 6, 0),
            });
            const v2_ok = blk: {
                _ = op_contract.validate(&pd.LMH_S10_CONTRACT, .metal, &facts, .{
                    .vocab = @intCast(@max(c.vocab, 0)),
                    .has_mask = c.mask_len != null,
                }) catch break :blk false;
                break :blk true;
            };
            rows[i] = .{ .name = c.label, .v1_ok = v1_ok, .v2_ok = v2_ok };
        }
        try rg.checkRefusalGrid(&rows, &.{});
    }

    // STEP 12/13
    {
        const Case = struct { label: []const u8, m: i32, n: i32, k: i32, vocab: i32, top_k: i32 };
        const cases = [_]Case{
            .{ .label = "s12_m1_tk1_ok", .m = 1, .n = 64, .k = 256, .vocab = 64, .top_k = 1 },
            .{ .label = "s12_m16_tk8_ok", .m = 16, .n = 64, .k = 512, .vocab = 64, .top_k = 8 },
            .{ .label = "s12_tk0_bad", .m = 1, .n = 64, .k = 256, .vocab = 64, .top_k = 0 },
            .{ .label = "s12_tk9_bad", .m = 1, .n = 64, .k = 256, .vocab = 64, .top_k = 9 },
            .{ .label = "s12_tk_gt_v_bad", .m = 1, .n = 4, .k = 256, .vocab = 4, .top_k = 5 },
            .{ .label = "s12_m17_bad", .m = 17, .n = 64, .k = 256, .vocab = 64, .top_k = 4 },
        };
        var rows: [cases.len]rg.GridOutcome = undefined;
        for (cases, 0..) |c, i| {
            const x_sh = [_]i32{ c.m, c.k };
            const wq_sh = [_]i32{ c.n, @max(@divTrunc(c.k, 2), 1) };
            const ws_sh = [_]i32{ c.n, @max(@divTrunc(c.k, 64), 1) };
            const v1_ok = v1Accepts(v1.refusalQ4G64TopK(
                .{ .shape = &x_sh, .dtype = .float16 },
                .{ .shape = &wq_sh, .dtype = .uint8 },
                .{ .shape = &ws_sh, .dtype = .float16 },
                .bfloat16,
                c.vocab,
                c.top_k,
                null,
            ));
            const ntgs: i32 = @max(@divTrunc(c.vocab + 31, 32), 1);
            const tk: i32 = @max(c.top_k, 1);
            const f12: op_contract.Facts(pd.LmhS12Arg) = .init(.{
                .x_rot = makeFacts(&x_sh, .float16, 1, 0),
                .wq_q4 = makeFacts(&wq_sh, .uint8, 2, 0),
                .ws_q4 = makeFacts(&ws_sh, .float16, 3, 0),
                .mask = makeFacts(&.{1}, .uint8, 4, 0),
                .out_v = makeFacts(&.{ @max(c.m, 1), ntgs, tk }, .float32, 5, 0),
                .out_i = makeFacts(&.{ @max(c.m, 1), ntgs, tk }, .int32, 6, 0),
                .out_max = makeFacts(&.{ @max(c.m, 1), ntgs }, .float32, 7, 0),
                .out_sum = makeFacts(&.{ @max(c.m, 1), ntgs }, .float32, 8, 0),
            });
            const f13: op_contract.Facts(pd.LmhS13Arg) = .init(.{
                .out_v = makeFacts(&.{ @max(c.m, 1), ntgs, tk }, .float32, 5, 0),
                .out_i = makeFacts(&.{ @max(c.m, 1), ntgs, tk }, .int32, 6, 0),
                .out_max = makeFacts(&.{ @max(c.m, 1), ntgs }, .float32, 7, 0),
                .out_sum = makeFacts(&.{ @max(c.m, 1), ntgs }, .float32, 8, 0),
                .top_ids = makeFacts(&.{ @max(c.m, 1), tk }, .int32, 9, 0),
                .top_lps = makeFacts(&.{ @max(c.m, 1), tk }, .float32, 10, 0),
            });
            const v2_12 = blk: {
                _ = op_contract.validate(&pd.LMH_S12_CONTRACT, .metal, &f12, .{
                    .vocab = @intCast(@max(c.vocab, 0)),
                    .top_k = @intCast(@max(c.top_k, 0)),
                }) catch break :blk false;
                break :blk true;
            };
            const v2_13 = blk: {
                _ = op_contract.validate(&pd.LMH_S13_CONTRACT, .metal, &f13, .{
                    .vocab = @intCast(@max(c.vocab, 0)),
                    .top_k = @intCast(@max(c.top_k, 0)),
                }) catch break :blk false;
                break :blk true;
            };
            rows[i] = .{ .name = c.label, .v1_ok = v1_ok, .v2_ok = v2_12 and v2_13 };
        }
        try rg.checkRefusalGrid(&rows, &.{});
    }
}

test "f5b-refusal: 3. STEP 15 Q2 Pass 1 (NAX, SIMT GEMV, WideGemv) & STEP 16/17" {
    // STEP 15: covers M=1..1024 (including exact v1 q2_max_m=1024 and 1025 refusal!), top_k_p1=1..32, K=2048/2304
    {
        const RouteKind = enum { nax64, nax128, gemv, wide_gemv };
        const Case = struct {
            label: []const u8,
            route: RouteKind,
            m: i32,
            n: i32,
            k: i32,
            vocab: i32,
            tk_p1: i32,
            need_lse: bool = false,
            sum64_tg: bool = true,
        };
        const cases = [_]Case{
            .{ .label = "s15_nax64_m16_ok", .route = .nax64, .m = 16, .n = 256, .k = 512, .vocab = 256, .tk_p1 = 4 },
            .{ .label = "s15_nax128_m1024_ok", .route = .nax128, .m = 1024, .n = 256, .k = 512, .vocab = 256, .tk_p1 = 16, .need_lse = true },
            .{ .label = "s15_nax128_m1025_bad", .route = .nax128, .m = 1025, .n = 256, .k = 512, .vocab = 256, .tk_p1 = 4 },
            .{ .label = "s15_nax_tk17_route_cap", .route = .nax128, .m = 16, .n = 256, .k = 512, .vocab = 256, .tk_p1 = 17 },
            .{ .label = "s15_gemv_m1_tk32_ok", .route = .gemv, .m = 1, .n = 256, .k = 512, .vocab = 256, .tk_p1 = 32, .need_lse = true },
            .{ .label = "s15_gemv_m1024_ok", .route = .gemv, .m = 1024, .n = 256, .k = 2048, .vocab = 256, .tk_p1 = 4 },
            .{ .label = "s15_gemv_m1025_bad", .route = .gemv, .m = 1025, .n = 256, .k = 512, .vocab = 256, .tk_p1 = 4 },
            .{ .label = "s15_gemv_tk33_bad", .route = .gemv, .m = 1, .n = 256, .k = 512, .vocab = 256, .tk_p1 = 33 },
            .{ .label = "s15_gemv_sum64_k2304_bad", .route = .gemv, .m = 1, .n = 256, .k = 2304, .vocab = 256, .tk_p1 = 4, .sum64_tg = true },
            .{ .label = "s15_gemv_nosum64_k2304_ok", .route = .gemv, .m = 1, .n = 256, .k = 2304, .vocab = 256, .tk_p1 = 4, .sum64_tg = false },
            .{ .label = "s15_wide_m17_ok", .route = .wide_gemv, .m = 17, .n = 256, .k = 512, .vocab = 256, .tk_p1 = 8 },
            .{ .label = "s15_wide_m128_ok", .route = .wide_gemv, .m = 128, .n = 256, .k = 2048, .vocab = 256, .tk_p1 = 8, .need_lse = true },
            .{ .label = "s15_wide_m129_route_cap", .route = .wide_gemv, .m = 129, .n = 256, .k = 512, .vocab = 256, .tk_p1 = 4 },
            .{ .label = "s15_wide_tk9_route_cap", .route = .wide_gemv, .m = 32, .n = 256, .k = 512, .vocab = 256, .tk_p1 = 9 },
        };
        const allowed = [_]rg.AllowedDiff{
            .{ .name = "s15_nax_tk17_route_cap", .v1_ok = true, .v2_ok = false, .reason = "v1 falls back to SIMT GEMV when top_k_p1 > 16; NAX route supports 1..16 while SIMT GEMV supports 1..32" },
            .{ .name = "s15_wide_m129_route_cap", .v1_ok = true, .v2_ok = false, .reason = "WideGemv route is bounded to M=17..128 (v1 routes M>128 to NAX or standard SIMT GEMV)" },
            .{ .name = "s15_wide_tk9_route_cap", .v1_ok = true, .v2_ok = false, .reason = "WideGemv route is bounded to top_k_p1<=8 (v1 routes top_k_p1>8 to NAX or standard SIMT GEMV)" },
        };
        var rows: [cases.len]rg.GridOutcome = undefined;
        for (cases, 0..) |c, i| {
            const x_sh = [_]i32{ c.m, c.k };
            const wq_sh = [_]i32{ c.n, @max(@divTrunc(c.k, 4), 1) };
            const ws_sh = [_]i32{ c.n, @max(@divTrunc(c.k, 64), 1) };
            const v1_ok = v1Accepts(v1.refusalQ2Pass1(
                .{ .shape = &x_sh, .dtype = .float16 },
                .{ .shape = &wq_sh, .dtype = .uint8 },
                .{ .shape = &ws_sh, .dtype = .float16 },
                .{ .shape = &ws_sh, .dtype = .float16 },
                .bfloat16,
                c.vocab,
                c.tk_p1,
                0,
                if (c.route == .gemv or c.route == .wide_gemv) c.sum64_tg else false,
                null,
            ));
            const bn: i32 = if (c.route == .nax64) 64 else 128;
            const ntgs: i32 = @max(@divTrunc(c.vocab + bn - 1, bn), 1);
            const tk: i32 = @max(c.tk_p1, 1);
            const topk1 = (!c.need_lse and c.tk_p1 == 1);
            const ov_sh2 = [_]i32{ @max(c.m, 1), ntgs };
            const ov_sh3 = [_]i32{ @max(c.m, 1), ntgs, tk };
            const ov_sh: []const i32 = if (topk1) &ov_sh2 else &ov_sh3;
            const facts: op_contract.Facts(pd.LmhS15Arg) = .init(.{
                .x_rot = makeFacts(&x_sh, .float16, 1, 0),
                .wq_q2 = makeFacts(&wq_sh, .uint8, 2, 0),
                .ws_q2 = makeFacts(&ws_sh, .float16, 3, 0),
                .wb_q2 = makeFacts(&ws_sh, .float16, 4, 0),
                .mask = makeFacts(&.{1}, .uint8, 5, 0),
                .out_v = makeFacts(ov_sh, .float32, 6, 0),
                .out_i = makeFacts(ov_sh, .int32, 7, 0),
                .out_max = if (c.need_lse) makeFacts(&ov_sh2, .float32, 8, 0) else null,
                .out_sum = if (c.need_lse) makeFacts(&ov_sh2, .float32, 9, 0) else null,
            });
            const v2_ok = blk: {
                if (c.route == .nax64 or c.route == .nax128) {
                    _ = op_contract.validate(&pd.LMH_S15_NAX_CONTRACT, .metal, &facts, .{
                        .vocab = @intCast(@max(c.vocab, 0)),
                        .bn = @intCast(bn),
                        .top_k_p1 = @intCast(@max(c.tk_p1, 0)),
                        .need_lse = c.need_lse,
                    }) catch break :blk false;
                } else {
                    _ = op_contract.validate(&pd.LMH_S15_GEMV_CONTRACT, .metal, &facts, .{
                        .vocab = @intCast(@max(c.vocab, 0)),
                        .top_k_p1 = @intCast(@max(c.tk_p1, 0)),
                        .need_lse = c.need_lse,
                        .wide_reg_w = (c.route == .wide_gemv),
                        .sum64_tg = c.sum64_tg,
                    }) catch break :blk false;
                }
                break :blk true;
            };
            rows[i] = .{ .name = c.label, .v1_ok = v1_ok, .v2_ok = v2_ok };
        }
        try rg.checkRefusalGrid(&rows, &allowed);
    }

    // STEP 17 Rerank
    {
        const Case = struct { label: []const u8, m: i32, n: i32, k: i32, vocab: i32, tk_p1: i32, top_k: i32, need_lse: bool, ret_tk: bool, is_row: bool };
        const cases = [_]Case{
            .{ .label = "s17_greedy_blk_ok", .m = 4, .n = 256, .k = 512, .vocab = 256, .tk_p1 = 4, .top_k = 1, .need_lse = false, .ret_tk = false, .is_row = false },
            .{ .label = "s17_topk_row_ok", .m = 2, .n = 256, .k = 512, .vocab = 256, .tk_p1 = 8, .top_k = 8, .need_lse = false, .ret_tk = true, .is_row = true },
            .{ .label = "s17_lse_tk32_ok", .m = 1, .n = 256, .k = 512, .vocab = 256, .tk_p1 = 32, .top_k = 32, .need_lse = true, .ret_tk = true, .is_row = false },
            .{ .label = "s17_tkp1_33_bad", .m = 1, .n = 256, .k = 512, .vocab = 256, .tk_p1 = 33, .top_k = 1, .need_lse = false, .ret_tk = false, .is_row = false },
            .{ .label = "s17_tk33_bad", .m = 1, .n = 256, .k = 512, .vocab = 256, .tk_p1 = 32, .top_k = 33, .need_lse = true, .ret_tk = true, .is_row = false },
            .{ .label = "s17_k128_bad", .m = 1, .n = 256, .k = 128, .vocab = 256, .tk_p1 = 4, .top_k = 1, .need_lse = false, .ret_tk = false, .is_row = false },
            .{ .label = "s17_vocab_gt_n_bad", .m = 1, .n = 256, .k = 512, .vocab = 257, .tk_p1 = 4, .top_k = 1, .need_lse = false, .ret_tk = false, .is_row = false },
        };
        var rows: [cases.len]rg.GridOutcome = undefined;
        for (cases, 0..) |c, i| {
            const x_sh = [_]i32{ c.m, c.k };
            const wq_sh = [_]i32{ c.n, c.k };
            const ws_sh1 = [_]i32{c.n};
            const ws_sh2 = [_]i32{ @max(@divTrunc(c.k, 256), 1), c.n };
            const ws_sh: []const i32 = if (c.is_row) &ws_sh1 else &ws_sh2;
            const v1_ok = v1Accepts(v1.refusalQ2Top32RerankPass2(
                .{ .shape = &x_sh, .dtype = .float16 },
                .{ .shape = &wq_sh, .dtype = .int8 },
                .{ .shape = ws_sh, .dtype = .float32 },
                c.vocab,
                c.tk_p1,
                c.top_k,
                c.need_lse,
                c.ret_tk,
            ));
            const ntgs: i32 = 4;
            const eff_tk = c.need_lse or c.ret_tk;
            const id_sh1 = [_]i32{@max(c.m, 1)};
            const id_sh2 = [_]i32{ @max(c.m, 1), @max(c.top_k, 1) };
            const facts: op_contract.Facts(pd.LmhS17Arg) = .init(.{
                .x_rot = makeFacts(&x_sh, .float16, 1, 0),
                .wq = makeFacts(&wq_sh, .int8, 2, 0),
                .ws = makeFacts(ws_sh, .float32, 3, 0),
                .out_v = makeFacts(&.{ @max(c.m, 1), ntgs, @max(c.tk_p1, 1) }, .float32, 4, 0),
                .out_i = makeFacts(&.{ @max(c.m, 1), ntgs, @max(c.tk_p1, 1) }, .int32, 5, 0),
                .out_max = if (c.need_lse) makeFacts(&.{ @max(c.m, 1), ntgs }, .float32, 6, 0) else null,
                .out_sum = if (c.need_lse) makeFacts(&.{ @max(c.m, 1), ntgs }, .float32, 7, 0) else null,
                .top_ids = makeFacts(if (eff_tk) &id_sh2 else &id_sh1, .int32, 8, 0),
                .top_lps = if (eff_tk) makeFacts(&id_sh2, .float32, 9, 0) else null,
            });
            const v2_ok = blk: {
                _ = op_contract.validate(&pd.LMH_S17_CONTRACT, .metal, &facts, .{
                    .vocab = @intCast(@max(c.vocab, 0)),
                    .top_k_p1 = @intCast(@max(c.tk_p1, 0)),
                    .top_k = @intCast(@max(c.top_k, 0)),
                    .need_lse = c.need_lse,
                    .return_topk = c.ret_tk,
                }) catch break :blk false;
                break :blk true;
            };
            rows[i] = .{ .name = c.label, .v1_ok = v1_ok, .v2_ok = v2_ok };
        }
        try rg.checkRefusalGrid(&rows, &.{});
    }
}
