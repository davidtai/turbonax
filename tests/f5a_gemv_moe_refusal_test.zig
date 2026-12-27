// SPDX-License-Identifier: Apache-2.0
//! Package E F5a (`nax_int8` GEMV & MoE, 17 shipped graphs) v1-vs-v2 Refusal Parity Host Test.
//!
//! Runs v1's refusal functions (`src/w8a8/f5a_refusal.zig`, delegated by
//! `src/w8a8/{hint8_gemv,hint8_decode}.zig`; live v1 `hint8_moe.zig` has no refusals
//! and is untouched) and v2's `op_contract.validate()` over identical boundary grids
//! across all 8 shipped F5a contracts (S8 `gemvI8B256SmallM` removed: zero shipped callers)
//! using the shared `groups/common/refusal_grid.zig` helper.

const std = @import("std");
const qs = @import("quicksilver");
const oc = qs.op_contract;
const v1 = @import("v1_f5a_refusal");
const rg = @import("refusal_grid");
const nax_int8 = @import("turbonax_nax_int8");

fn toOcDt(dt: v1.DType) oc.DType {
    return switch (dt) {
        .bfloat16 => .bfloat16,
        .float16 => .float16,
        .float32 => .float32,
        .int8 => .int8,
        .uint8 => .uint8,
        .int32 => .int32,
        .uint32 => .uint32,
        .other => unreachable,
    };
}

fn makeFacts(shape: []const i32, dt: v1.DType, handle: usize) oc.ArgFacts {
    var dims: [oc.MAX_DIMS]i32 = @splat(0);
    var strides: [oc.MAX_DIMS]i64 = @splat(0);
    for (shape, 0..) |d, i| dims[i] = d;
    if (shape.len > 0) {
        strides[shape.len - 1] = 1;
        var i: usize = shape.len - 1;
        while (i > 0) : (i -= 1) {
            const next_d: i64 = if (shape[i] > 0) shape[i] else 1;
            strides[i - 1] = strides[i] * next_d;
        }
    }
    return .{
        .dtype = toOcDt(dt),
        .ndim = @intCast(shape.len),
        .shape = dims,
        .strides = strides,
        .buffer_id = handle,
        .byte_offset = 0,
    };
}

fn mkCase(name: []const u8, v1_why: ?[]const u8, v2_res: anytype) rg.GridOutcome {
    const v2_ok = if (v2_res) |_| true else |_| false;
    return .{ .name = name, .v1_ok = (v1_why == null), .v2_ok = v2_ok };
}

test "refusal-parity: family 5a nax_int8 GEMV & MoE (17 shipped graphs) boundary grid" {
    const pd = nax_int8.f5a_dispatch;
    const rules = nax_int8.f5a_rules;
    var cases: [96]rg.GridOutcome = undefined;
    var n: usize = 0;

    // Verify shared v1/v2 pure rule helpers directly at key boundaries
    try std.testing.expectEqual(@as(?u32, 256), rules.resolveRowBBlk(1, 4096, true));
    try std.testing.expectEqual(@as(?u32, 256), rules.resolveRowBBlk(3, 4096, true));
    try std.testing.expectEqual(@as(?u32, 128), rules.resolveRowBBlk(4, 4096, true));
    try std.testing.expectEqual(@as(?u32, 256), rules.resolveRowBBlk(4, 4096, false));
    try std.testing.expectEqual(@as(?u32, 64), rules.resolveRowBBlk(1, 192, true));
    try std.testing.expectEqual(@as(u8, 2), rules.resolveQ4G64Mode(1, 2048, false));
    try std.testing.expectEqual(@as(u8, 1), rules.resolveQ4G64Mode(4, 2048, false));
    try std.testing.expectEqual(@as(u8, 0), rules.resolveQ4G64Mode(5, 2048, false));
    try std.testing.expectEqual(@as(u8, 0), rules.resolveQ4G64Mode(1, 2048, true));
    // Verify single-owner STEP 2 fast-mode / nsg / rpt rules and Multi3 nsg derivation
    try std.testing.expectEqual(@as(u8, 1), rules.resolveGemvFastMode(4, 6, 248320, 2048, true));
    try std.testing.expectEqual(@as(u8, 3), rules.resolveGemvFastMode(4, 1, 4096, 2048, true));
    try std.testing.expectEqual(@as(u8, 0), rules.resolveGemvFastMode(4, 4, 4096, 2048, true));
    try std.testing.expectEqual(@as(u8, 5), rules.resolveGemvFastMode(5, 4, 65000, 5120, false));
    try std.testing.expectEqual(@as(u8, 1), rules.resolveGemvFastMode(5, 6, 129280, 5120, false));
    try std.testing.expectEqual(@as(u8, 0), rules.resolveGemvFastMode(5, 7, 129280, 5120, false));
    try std.testing.expectEqual(@as(?rules.GemvStep2Plan, null), rules.resolveGemvStep2Plan(1, 512, 512, true, false, 0, false, 8));
    const fm2_plan = rules.resolveGemvStep2Plan(1, 4096, 2048, true, false, 2, false, 4).?;
    try std.testing.expectEqual(@as(u32, 8), fm2_plan.nsg);
    try std.testing.expectEqual(@as(u32, 2), fm2_plan.rpt);
    try std.testing.expectEqual(@as(u8, 1), fm2_plan.kernel_fast_mode);
    try std.testing.expectEqual(@as(u32, 2), rules.resolveGemvMulti3Nsg(4096));
    try std.testing.expectEqual(@as(u32, 4), rules.resolveGemvMulti3Nsg(6144));

    // 1. MOE_COOP (live v1 `hint8_moe.zig:coopGemmB256` has no refusal check -> v1_ok=true; v2 checks are named diffs)
    const mcoop_specs = [_]struct { name: []const u8, n: i32, k: i32, fg: i32, tiles: i32, mapped: bool, out_dt: v1.DType }{
        .{ .name = "mcoop_fg256_dir_retired", .n = 128, .k = 512, .fg = 256, .tiles = 1, .mapped = false, .out_dt = .bfloat16 },
        .{ .name = "mcoop_fg256_map_ok", .n = 256, .k = 512, .fg = 256, .tiles = 2, .mapped = true, .out_dt = .bfloat16 },
        .{ .name = "mcoop_fg128_uncalled", .n = 256, .k = 256, .fg = 128, .tiles = 2, .mapped = true, .out_dt = .bfloat16 },
        .{ .name = "mcoop_fg64_v2_refuse", .n = 128, .k = 256, .fg = 64, .tiles = 1, .mapped = true, .out_dt = .bfloat16 },
        .{ .name = "mcoop_n64_v2_refuse", .n = 64, .k = 256, .fg = 256, .tiles = 1, .mapped = true, .out_dt = .bfloat16 },
        .{ .name = "mcoop_k128_fg256_v2_refuse", .n = 128, .k = 128, .fg = 256, .tiles = 1, .mapped = true, .out_dt = .bfloat16 },
        .{ .name = "mcoop_tiles_65535_ok", .n = 128, .k = 256, .fg = 256, .tiles = 65535, .mapped = true, .out_dt = .bfloat16 },
        .{ .name = "mcoop_tiles_65536_grid_y", .n = 128, .k = 256, .fg = 256, .tiles = 65536, .mapped = true, .out_dt = .bfloat16 },
        .{ .name = "mcoop_out_f16_uncalled", .n = 128, .k = 256, .fg = 256, .tiles = 1, .mapped = true, .out_dt = .float16 },
        .{ .name = "mcoop_out_f32_uncalled", .n = 128, .k = 256, .fg = 256, .tiles = 1, .mapped = true, .out_dt = .float32 },
    };
    for (mcoop_specs) |s| {
        const kg = @divTrunc(@max(s.k, @max(s.fg, 1)), @max(s.fg, 1));
        const f: oc.Facts(pd.MoeCoopArg) = .init(.{
            .xq = makeFacts(&.{ 64, s.k }, .int8, 1),
            .xs = makeFacts(&.{ @max(kg, 1), 64 }, .float32, 2),
            .w = makeFacts(&.{ 2, s.n, s.k }, .int8, 3),
            .ws = makeFacts(&.{ 2, s.n, @max(kg, 1) }, .float32, 4),
            .tiles = makeFacts(&.{ s.tiles, 4 }, .uint32, 5),
            .tcount = makeFacts(&.{1}, .uint32, 6),
            .rmap = if (s.mapped) makeFacts(&.{64}, .uint32, 7) else null,
            .y = makeFacts(&.{ 64, s.n }, s.out_dt, 8),
        });
        cases[n] = mkCase(s.name, null, oc.validate(&pd.MOE_COOP_CONTRACT, .metal, &f, .{
            .fg = @intCast(s.fg), .mapped = s.mapped, .n = @intCast(s.n), .k = @intCast(s.k), .max_tiles = @intCast(s.tiles), .xs_rows = 64,
        }));
        n += 1;
    }
    // Stricter 16B alignment check on MOE_COOP xq
    {
        var xq_bad = makeFacts(&.{ 64, 256 }, .int8, 1);
        xq_bad.byte_offset = 1;
        const f: oc.Facts(pd.MoeCoopArg) = .init(.{
            .xq = xq_bad,
            .xs = makeFacts(&.{ 1, 64 }, .float32, 2),
            .w = makeFacts(&.{ 2, 128, 256 }, .int8, 3),
            .ws = makeFacts(&.{ 2, 128, 1 }, .float32, 4),
            .tiles = makeFacts(&.{ 1, 4 }, .uint32, 5),
            .tcount = makeFacts(&.{1}, .uint32, 6),
            .rmap = makeFacts(&.{64}, .uint32, 7),
            .y = makeFacts(&.{ 64, 128 }, .bfloat16, 8),
        });
        cases[n] = mkCase("mcoop_unaligned_xq_offset1", null, oc.validate(&pd.MOE_COOP_CONTRACT, .metal, &f, .{
            .fg = 256, .mapped = true, .n = 128, .k = 256, .max_tiles = 1, .xs_rows = 64,
        }));
        n += 1;
    }

    // 2. MOE_GEMV (live v1 `hint8_moe.zig:moeGemvB256` has no refusal check -> v1_ok=true; v2 checks are named diffs)
    const mgemv_specs = [_]struct { name: []const u8, p: i32, n: i32, k: i32, topk: i32, s1: bool, out_dt: v1.DType }{
        .{ .name = "mgemv_s1_k512_ok", .p = 4, .n = 16, .k = 512, .topk = 2, .s1 = true, .out_dt = .bfloat16 },
        .{ .name = "mgemv_s2_k1024_ok", .p = 4, .n = 16, .k = 1024, .topk = 0, .s1 = false, .out_dt = .bfloat16 },
        .{ .name = "mgemv_k256_v2_refuse", .p = 4, .n = 16, .k = 256, .topk = 2, .s1 = true, .out_dt = .bfloat16 },
        .{ .name = "mgemv_s1_topk0_v2_refuse", .p = 4, .n = 16, .k = 512, .topk = 0, .s1 = true, .out_dt = .bfloat16 },
        .{ .name = "mgemv_pairs_65535_ok", .p = 65535, .n = 16, .k = 512, .topk = 1, .s1 = false, .out_dt = .bfloat16 },
        .{ .name = "mgemv_pairs_65536_grid_y", .p = 65536, .n = 16, .k = 512, .topk = 1, .s1 = false, .out_dt = .bfloat16 },
        .{ .name = "mgemv_out_f16_uncalled", .p = 4, .n = 16, .k = 512, .topk = 2, .s1 = true, .out_dt = .float16 },
        .{ .name = "mgemv_out_f32_uncalled", .p = 4, .n = 16, .k = 512, .topk = 2, .s1 = true, .out_dt = .float32 },
    };
    for (mgemv_specs) |s| {
        const f: oc.Facts(pd.MoeGemvArg) = .init(.{
            .x_rot = makeFacts(&.{ s.p, s.k }, .float32, 1),
            .w = makeFacts(&.{ 2, s.n, s.k }, .int8, 2),
            .ws = makeFacts(&.{ 2, s.n, @max(@divTrunc(s.k, 256), 1) }, .float32, 3),
            .inds = makeFacts(&.{s.p}, .uint32, 4),
            .y = makeFacts(&.{ s.p, s.n }, s.out_dt, 5),
        });
        cases[n] = mkCase(s.name, null, oc.validate(&pd.MOE_GEMV_CONTRACT, .metal, &f, .{
            .total_pairs = @intCast(s.p), .n = @intCast(s.n), .k = @intCast(s.k), .topk = @intCast(s.topk), .is_stage1 = s.s1,
        }));
        n += 1;
    }

    // 3. STEP 2 & SMEM_X (`hint8_gemv.zig:refusalPreRotatedNsg` vs `GEMV_S2_CONTRACT`; `b_blk`, `nsg`, `rpt`, `fast_mode` derived via `f5a_rules`)
    const s2g_specs = [_]struct { name: []const u8, m: i32, n: i32, k: i32, row: bool, nsg: u32, fm: u8, x_dt: v1.DType, out_dt: v1.DType }{
        .{ .name = "s2g_m1_k64_row_ok", .m = 1, .n = 64, .k = 64, .row = true, .nsg = 2, .fm = 0, .x_dt = .bfloat16, .out_dt = .bfloat16 },
        .{ .name = "s2g_m5_k4096_row_b128_ok", .m = 5, .n = 64, .k = 4096, .row = true, .nsg = 4, .fm = 0, .x_dt = .bfloat16, .out_dt = .bfloat16 },
        .{ .name = "s2g_m16_k65536_blk_ok", .m = 16, .n = 64, .k = 65536, .row = false, .nsg = 4, .fm = 0, .x_dt = .bfloat16, .out_dt = .bfloat16 },
        .{ .name = "s2g_f32_f32_ok", .m = 4, .n = 64, .k = 512, .row = false, .nsg = 4, .fm = 1, .x_dt = .float32, .out_dt = .float32 },
        .{ .name = "s2g_nsg8_refused", .m = 1, .n = 64, .k = 512, .row = false, .nsg = 8, .fm = 0, .x_dt = .bfloat16, .out_dt = .bfloat16 },
        .{ .name = "s2g_k256_blk_bad", .m = 1, .n = 64, .k = 256, .row = false, .nsg = 4, .fm = 0, .x_dt = .bfloat16, .out_dt = .bfloat16 },
        .{ .name = "s2g_m17_over", .m = 17, .n = 64, .k = 256, .row = true, .nsg = 4, .fm = 0, .x_dt = .bfloat16, .out_dt = .bfloat16 },
        .{ .name = "s2g_k63_under", .m = 1, .n = 64, .k = 63, .row = true, .nsg = 4, .fm = 0, .x_dt = .bfloat16, .out_dt = .bfloat16 },
        .{ .name = "s2g_k65600_over", .m = 1, .n = 64, .k = 65600, .row = true, .nsg = 4, .fm = 0, .x_dt = .bfloat16, .out_dt = .bfloat16 },
        .{ .name = "s2g_out_f16_uncalled", .m = 1, .n = 64, .k = 512, .row = false, .nsg = 4, .fm = 0, .x_dt = .bfloat16, .out_dt = .float16 },
        .{ .name = "smemx_bf16_f32_m8_ok", .m = 8, .n = 512, .k = 512, .row = false, .nsg = 4, .fm = 5, .x_dt = .bfloat16, .out_dt = .float32 },
        .{ .name = "smemx_m9_fallback_plain_ok", .m = 9, .n = 512, .k = 512, .row = false, .nsg = 4, .fm = 5, .x_dt = .bfloat16, .out_dt = .float32 },
        .{ .name = "smemx_bf16_bf16_fallback_ok", .m = 4, .n = 512, .k = 512, .row = false, .nsg = 4, .fm = 5, .x_dt = .bfloat16, .out_dt = .bfloat16 },
    };
    for (s2g_specs) |s| {
        const x_sh = [_]i32{ s.m, s.k };
        const w_sh = [_]i32{ s.n, s.k };
        const ws1 = [_]i32{s.n};
        const scale_blk: i32 = if (s.k > 256 and @rem(s.k, 256) == 0) 256 else 64;
        const ws2 = [_]i32{ @divTrunc(@max(s.k, scale_blk), scale_blk), s.n };
        const ws_sh: []const i32 = if (s.row) &ws1 else &ws2;
        const v1_why = v1.refusalGemvPreRotatedNsg(
            .{ .shape = &x_sh, .dtype = s.x_dt },
            .{ .shape = &w_sh, .dtype = .int8 },
            .{ .shape = ws_sh, .dtype = .float32 },
            s.out_dt,
            @intCast(s.nsg),
        );
        const f: oc.Facts(pd.GemvS2Arg) = .init(.{
            .x_rot = makeFacts(&x_sh, s.x_dt, 1),
            .wq = makeFacts(&w_sh, .int8, 2),
            .ws = makeFacts(ws_sh, .float32, 3),
            .y = makeFacts(&.{ s.m, s.n }, s.out_dt, 4),
        });
        cases[n] = mkCase(s.name, v1_why, oc.validate(&pd.GEMV_S2_CONTRACT, .metal, &f, .{
            .raw_fast_mode = s.fm, .from_env = false, .base_nsg = s.nsg,
        }));
        n += 1;
    }

    // 4. GEMV_M3 (`hint8_gemv.zig:refusalPreRotatedMulti3` vs `GEMV_M3_CONTRACT`; `nsg` derived via `f5a_rules`)
    const gm3_specs = [_]struct { name: []const u8, m: i32, n: i32, n0: i32, n01: i32, x_dt: v1.DType, out_dt: v1.DType }{
        .{ .name = "gm3_m1_ok", .m = 1, .n = 64, .n0 = 16, .n01 = 48, .x_dt = .bfloat16, .out_dt = .bfloat16 },
        .{ .name = "gm3_m16_ok", .m = 16, .n = 64, .n0 = 16, .n01 = 48, .x_dt = .bfloat16, .out_dt = .bfloat16 },
        .{ .name = "gm3_m17_over", .m = 17, .n = 64, .n0 = 16, .n01 = 48, .x_dt = .bfloat16, .out_dt = .bfloat16 },
        .{ .name = "gm3_n0_gt_n01_bad", .m = 1, .n = 64, .n0 = 48, .n01 = 16, .x_dt = .bfloat16, .out_dt = .bfloat16 },
        .{ .name = "gm3_n01_gt_n_bad", .m = 1, .n = 64, .n0 = 16, .n01 = 65, .x_dt = .bfloat16, .out_dt = .bfloat16 },
        .{ .name = "gm3_f32_x_uncalled", .m = 1, .n = 64, .n0 = 16, .n01 = 48, .x_dt = .float32, .out_dt = .bfloat16 },
        .{ .name = "gm3_out_f32_uncalled", .m = 1, .n = 64, .n0 = 16, .n01 = 48, .x_dt = .bfloat16, .out_dt = .float32 },
    };
    for (gm3_specs) |s| {
        const x_sh = [_]i32{ s.m, 256 };
        const w_sh = [_]i32{ s.n, 256 };
        const ws_sh = [_]i32{s.n};
        const v1_why = v1.refusalGemvPreRotatedMulti3(
            .{ .shape = &x_sh, .dtype = s.x_dt },
            .{ .shape = &x_sh, .dtype = s.x_dt },
            .{ .shape = &x_sh, .dtype = s.x_dt },
            .{ .shape = &w_sh, .dtype = .int8 },
            .{ .shape = &ws_sh, .dtype = .float32 },
            s.n0, s.n01, s.out_dt,
        );
        const f: oc.Facts(pd.GemvM3Arg) = .init(.{
            .x0 = makeFacts(&x_sh, s.x_dt, 1),
            .x1 = makeFacts(&x_sh, s.x_dt, 2),
            .x2 = makeFacts(&x_sh, s.x_dt, 3),
            .wq = makeFacts(&w_sh, .int8, 4),
            .ws = makeFacts(&ws_sh, .float32, 5),
            .y = makeFacts(&.{ s.m, s.n }, s.out_dt, 6),
        });
        cases[n] = mkCase(s.name, v1_why, oc.validate(&pd.GEMV_M3_CONTRACT, .metal, &f, .{
            .n0 = @intCast(s.n0), .n01 = @intCast(s.n01),
        }));
        n += 1;
    }

    // 5. FUSED_ROT_S3 (`hint8_gemv.zig:refusal` vs `FUSED_ROT_S3_CONTRACT`; `h_blk` derived via `f5a_rules`)
    const s3_specs = [_]struct { name: []const u8, m: i32, k: i32, row: bool, x_dt: v1.DType, out_dt: v1.DType }{
        .{ .name = "s3_m1_k64_ok", .m = 1, .k = 64, .row = true, .x_dt = .bfloat16, .out_dt = .bfloat16 },
        .{ .name = "s3_m16_k65536_ok", .m = 16, .k = 65536, .row = false, .x_dt = .bfloat16, .out_dt = .bfloat16 },
        .{ .name = "s3_m17_over", .m = 17, .k = 256, .row = true, .x_dt = .bfloat16, .out_dt = .bfloat16 },
        .{ .name = "s3_k63_under", .m = 1, .k = 63, .row = true, .x_dt = .bfloat16, .out_dt = .bfloat16 },
        .{ .name = "s3_k65600_over", .m = 1, .k = 65600, .row = true, .x_dt = .bfloat16, .out_dt = .bfloat16 },
        .{ .name = "s3_f32_x_uncalled", .m = 1, .k = 256, .row = true, .x_dt = .float32, .out_dt = .bfloat16 },
        .{ .name = "s3_out_f32_uncalled", .m = 1, .k = 256, .row = true, .x_dt = .bfloat16, .out_dt = .float32 },
    };
    for (s3_specs) |s| {
        const x_sh = [_]i32{ s.m, s.k };
        const w_sh = [_]i32{ 64, s.k };
        const ws1 = [_]i32{64};
        const scale_blk: i32 = if (s.k > 256 and @rem(s.k, 256) == 0) 256 else 64;
        const ws2 = [_]i32{ @divTrunc(@max(s.k, scale_blk), scale_blk), 64 };
        const ws_sh: []const i32 = if (s.row) &ws1 else &ws2;
        const v1_why = v1.refusalHint8Gemv(
            .{ .shape = &x_sh, .dtype = s.x_dt },
            .{ .shape = &w_sh, .dtype = .int8 },
            .{ .shape = ws_sh, .dtype = .float32 },
            s.out_dt,
        );
        const f: oc.Facts(pd.S3Arg) = .init(.{
            .x = makeFacts(&x_sh, s.x_dt, 1),
            .wq = makeFacts(&w_sh, .int8, 2),
            .ws = makeFacts(ws_sh, .float32, 3),
            .y = makeFacts(&.{ s.m, 64 }, s.out_dt, 4),
        });
        cases[n] = mkCase(s.name, v1_why, oc.validate(&pd.FUSED_ROT_S3_CONTRACT, .metal, &f, .{}));
        n += 1;
    }

    // 6. STEP 11 SwigluRot (`hint8_decode.zig:gemvHint8SwigluRotInput` vs `SWIGLU_ROT_S11_CONTRACT`)
    const s11_specs = [_]struct { name: []const u8, m: i32, k: i32, k_gu: i32, x_dt: v1.DType, out_dt: v1.DType }{
        .{ .name = "s11_m1_ok", .m = 1, .k = 512, .k_gu = 1024, .x_dt = .bfloat16, .out_dt = .bfloat16 },
        .{ .name = "s11_m4_ok", .m = 4, .k = 512, .k_gu = 1024, .x_dt = .bfloat16, .out_dt = .bfloat16 },
        .{ .name = "s11_m5_over", .m = 5, .k = 512, .k_gu = 1024, .x_dt = .bfloat16, .out_dt = .bfloat16 },
        .{ .name = "s11_k256_bad", .m = 1, .k = 256, .k_gu = 512, .x_dt = .bfloat16, .out_dt = .bfloat16 },
        .{ .name = "s11_f16_x_uncalled", .m = 1, .k = 512, .k_gu = 1024, .x_dt = .float16, .out_dt = .bfloat16 },
        .{ .name = "s11_out_f32_uncalled", .m = 1, .k = 512, .k_gu = 1024, .x_dt = .bfloat16, .out_dt = .float32 },
    };
    for (s11_specs) |s| {
        const x_sh = [_]i32{ s.m, s.k_gu };
        const w_sh = [_]i32{ 64, s.k };
        const ws_sh = [_]i32{ 2, 64 };
        const v1_why = v1.refusalSwigluRotS11(
            .{ .shape = &x_sh, .dtype = s.x_dt },
            .{ .shape = &w_sh, .dtype = .int8 },
            .{ .shape = &ws_sh, .dtype = .float32 },
            s.out_dt,
        );
        const f: oc.Facts(pd.S11Arg) = .init(.{
            .x_gu = makeFacts(&x_sh, s.x_dt, 1),
            .wq = makeFacts(&w_sh, .int8, 2),
            .ws = makeFacts(&ws_sh, .float32, 3),
            .y = makeFacts(&.{ s.m, 64 }, s.out_dt, 4),
        });
        cases[n] = mkCase(s.name, v1_why, oc.validate(&pd.SWIGLU_ROT_S11_CONTRACT, .metal, &f, {}));
        n += 1;
    }

    // 8. STEP 18 Q4Affine (`hint8_decode.zig:refusalQ4G64PreRotated` vs `Q4_AFFINE_S18_CONTRACT`; mode derived via `f5a_rules`)
    const s18_specs = [_]struct { name: []const u8, m: i32, k: i32, x_dt: v1.DType, sb_dt: v1.DType }{
        .{ .name = "s18_m1_k256_mode2_ok", .m = 1, .k = 256, .x_dt = .bfloat16, .sb_dt = .bfloat16 },
        .{ .name = "s18_m4_k2048_mode1_ok", .m = 4, .k = 2048, .x_dt = .bfloat16, .sb_dt = .bfloat16 },
        .{ .name = "s18_m17_over", .m = 17, .k = 256, .x_dt = .bfloat16, .sb_dt = .bfloat16 },
        .{ .name = "s18_k192_under", .m = 1, .k = 192, .x_dt = .bfloat16, .sb_dt = .bfloat16 },
        .{ .name = "s18_k65792_over", .m = 1, .k = 65792, .x_dt = .bfloat16, .sb_dt = .bfloat16 },
        .{ .name = "s18_f32_x_unstaged_uncalled", .m = 1, .k = 2048, .x_dt = .float32, .sb_dt = .bfloat16 },
        .{ .name = "s18_smem_over_m5_k2048_uncalled", .m = 5, .k = 2048, .x_dt = .bfloat16, .sb_dt = .bfloat16 },
        .{ .name = "s18_f16_sb_uncalled", .m = 1, .k = 512, .x_dt = .bfloat16, .sb_dt = .float16 },
    };
    for (s18_specs) |s| {
        const x_sh = [_]i32{ s.m, s.k };
        const w_sh = [_]i32{ 64, @divTrunc(s.k, 8) };
        const sb_sh = [_]i32{ 64, @divTrunc(s.k, 64) };
        const v1_why = v1.refusalQ4G64PreRotated(
            .{ .shape = &x_sh, .dtype = s.x_dt },
            .{ .shape = &w_sh, .dtype = .uint32 },
            .{ .shape = &sb_sh, .dtype = s.sb_dt },
            .{ .shape = &sb_sh, .dtype = s.sb_dt },
            .bfloat16,
        );
        const f: oc.Facts(pd.S18Arg) = .init(.{
            .x_rot = makeFacts(&x_sh, s.x_dt, 1),
            .w = makeFacts(&w_sh, .uint32, 2),
            .scales = makeFacts(&sb_sh, s.sb_dt, 3),
            .biases = makeFacts(&sb_sh, s.sb_dt, 4),
            .y = makeFacts(&.{ s.m, 64 }, .bfloat16, 5),
        });
        cases[n] = mkCase(s.name, v1_why, oc.validate(&pd.Q4_AFFINE_S18_CONTRACT, .metal, &f, .{}));
        n += 1;
    }

    const allowed = [_]rg.AllowedDiff{
        // Live v1 `hint8_moe.zig:coopGemmB256` and `moeGemvB256` perform no input validation; v2 enforces fail-closed contracts:
        .{ .name = "mcoop_fg256_dir_retired", .v1_ok = true, .v2_ok = false, .reason = "direct (mapped=false) v2 graph retired; only mapped bf16 graph retained" },
        .{ .name = "mcoop_fg128_uncalled", .v1_ok = true, .v2_ok = false, .reason = "v1 coopGemmB256 always passes FG=256; FG=128 has no caller or v1 reference" },
        .{ .name = "mcoop_fg64_v2_refuse", .v1_ok = true, .v2_ok = false, .reason = "v1 coopGemmB256 has no refusal check; v2 fail-closes invalid fg!=256" },
        .{ .name = "mcoop_n64_v2_refuse", .v1_ok = true, .v2_ok = false, .reason = "v1 coopGemmB256 has no refusal check; v2 fail-closes N<128 or N%128!=0" },
        .{ .name = "mcoop_k128_fg256_v2_refuse", .v1_ok = true, .v2_ok = false, .reason = "v1 coopGemmB256 has no refusal check; v2 fail-closes K<256 or K%256!=0" },
        .{ .name = "mcoop_tiles_65536_grid_y", .v1_ok = true, .v2_ok = false, .reason = "v2 enforces Metal 65535 grid-y threadgroup limit on max_tiles" },
        .{ .name = "mcoop_out_f16_uncalled", .v1_ok = true, .v2_ok = false, .reason = "MOE_COOP only bf16 out has a caller (qwen4_hint8); f16 out dropped" },
        .{ .name = "mcoop_out_f32_uncalled", .v1_ok = true, .v2_ok = false, .reason = "MOE_COOP only bf16 out has a caller (qwen4_hint8); f32 out dropped" },
        .{ .name = "mcoop_unaligned_xq_offset1", .v1_ok = true, .v2_ok = false, .reason = "v2 enforces 16-byte byte_offset alignment for uint4 xq loads" },
        .{ .name = "mgemv_k256_v2_refuse", .v1_ok = true, .v2_ok = false, .reason = "v1 moeGemvB256 has no refusal check; v2 fail-closes K<512 or K%512!=0" },
        .{ .name = "mgemv_s1_topk0_v2_refuse", .v1_ok = true, .v2_ok = false, .reason = "v1 moeGemvB256 has no refusal check; v2 fail-closes is_stage1 with topk==0" },
        .{ .name = "mgemv_pairs_65536_grid_y", .v1_ok = true, .v2_ok = false, .reason = "v2 enforces Metal 65535 grid-y threadgroup limit on total_pairs" },
        .{ .name = "mgemv_out_f16_uncalled", .v1_ok = true, .v2_ok = false, .reason = "MOE_GEMV only bf16 out has a caller (qwen4_hint8); f16 out dropped" },
        .{ .name = "mgemv_out_f32_uncalled", .v1_ok = true, .v2_ok = false, .reason = "MOE_GEMV only bf16 out has a caller (qwen4_hint8); f32 out dropped" },
        // Dropped zero-caller dtypes/modes per confirmed F5 scope:
        .{ .name = "s2g_out_f16_uncalled", .v1_ok = true, .v2_ok = false, .reason = "GEMV_STEP2 out=f16 has zero callers; dropped per confirmed F5 scope" },
        .{ .name = "gm3_f32_x_uncalled", .v1_ok = true, .v2_ok = false, .reason = "GEMV_MULTI3 only bf16->bf16 has a caller (inkling2_hint8); f32 input dropped" },
        .{ .name = "gm3_out_f32_uncalled", .v1_ok = true, .v2_ok = false, .reason = "GEMV_MULTI3 only bf16->bf16 has a caller (inkling2_hint8); f32 out dropped" },
        .{ .name = "s3_f32_x_uncalled", .v1_ok = true, .v2_ok = false, .reason = "FUSED_ROT_S3 only bf16->bf16 has a caller (qwen4_hint8); f32 input dropped" },
        .{ .name = "s3_out_f32_uncalled", .v1_ok = true, .v2_ok = false, .reason = "FUSED_ROT_S3 only bf16->bf16 has a caller (qwen4_hint8); f32 out dropped" },
        .{ .name = "s11_f16_x_uncalled", .v1_ok = true, .v2_ok = false, .reason = "SWIGLU_ROT_S11 only bf16->bf16 has a caller (qwen4_hint8); f16 input dropped" },
        .{ .name = "s11_out_f32_uncalled", .v1_ok = true, .v2_ok = false, .reason = "SWIGLU_ROT_S11 only bf16->bf16 has a caller (qwen4_hint8); f32 out dropped" },
        .{ .name = "s18_f32_x_unstaged_uncalled", .v1_ok = true, .v2_ok = false, .reason = "Q4_AFFINE_S18 keeps only staged bf16 graph per confirmed F5 scope (mode 0 unstaged dropped)" },
        .{ .name = "s18_smem_over_m5_k2048_uncalled", .v1_ok = true, .v2_ok = false, .reason = "Q4_AFFINE_S18 staged path enforces M*K*2<=16384 (v1 fell back to dropped unstaged mode 0)" },
        .{ .name = "s18_f16_sb_uncalled", .v1_ok = true, .v2_ok = false, .reason = "Q4_AFFINE_S18 only bf16/bf16->bf16 has a caller (qwen4_hint8); f16 scales/biases dropped" },
    };

    try rg.checkRefusalGrid(cases[0..n], &allowed);

    var frozen: std.Io.Writer.Allocating = .init(std.testing.allocator);
    defer frozen.deinit();
    try rg.writeFrozenTable(&frozen.writer, "FROZEN_F5A_V1_REFUSAL", cases[0..n]);
    try std.testing.expect(std.mem.indexOf(u8, frozen.written(), "mcoop_fg256_map_ok") != null);
    try std.testing.expect(std.mem.indexOf(u8, frozen.written(), "s18_m4_k2048_mode1_ok") != null);
}

extern "c" fn setenv(name: [*:0]const u8, value: [*:0]const u8, overwrite: c_int) c_int;
extern "c" fn unsetenv(name: [*:0]const u8) c_int;

const ScopedEnv = struct {
    name: [*:0]const u8,
    prev: ?[:0]u8,
    alloc: std.mem.Allocator,

    fn save(alloc: std.mem.Allocator, name: [*:0]const u8) !ScopedEnv {
        const prev: ?[:0]u8 = if (std.c.getenv(name)) |p| blk: {
            const s = std.mem.sliceTo(p, 0);
            const buf = try alloc.allocSentinel(u8, s.len, 0);
            @memcpy(buf, s);
            break :blk buf;
        } else null;
        return .{ .name = name, .prev = prev, .alloc = alloc };
    }

    fn restore(self: *ScopedEnv) void {
        if (self.prev) |p| {
            _ = setenv(self.name, p.ptr, 1);
            self.alloc.free(p);
            self.prev = null;
        } else {
            _ = unsetenv(self.name);
        }
    }
};

test "f5a-served-plan: public encode matches every #182 served speed row (shape + env)" {
    const alloc = std.testing.allocator;
    const pd = nax_int8.f5a_dispatch;
    const rules = nax_int8.f5a_rules;

    var e_gf = try ScopedEnv.save(alloc, "TNX_H8_GEMV_FAST");
    defer {
        e_gf.restore();
        rules.resetEnvCacheForTest();
    }

    // Row 2: MOE_COOP map (K=512, N=2048); Row 1 (mapped=false, dir) was removed in #210.
    for ([_]struct { mapped: bool, k: i32, n: i32 }{
        .{ .mapped = false, .k = 2048, .n = 1024 },
        .{ .mapped = true, .k = 512, .n = 2048 },
    }) |r| {
        const kg = @divExact(r.k, 256);
        const f: oc.Facts(pd.MoeCoopArg) = .init(.{
            .xq = makeFacts(&.{ 1024, r.k }, .int8, 1),
            .xs = makeFacts(&.{ kg, 1024 }, .float32, 2),
            .w = makeFacts(&.{ 16, r.n, r.k }, .int8, 3),
            .ws = makeFacts(&.{ 16, r.n, kg }, .float32, 4),
            .tiles = makeFacts(&.{ 16, 4 }, .uint32, 5),
            .tcount = makeFacts(&.{1}, .uint32, 6),
            .rmap = if (r.mapped) makeFacts(&.{1024}, .uint32, 7) else null,
            .y = makeFacts(&.{ 1024, r.n }, .bfloat16, 8),
        });
        const spec: pd.MoeCoopSpec = .{
            .fg = 256, .mapped = r.mapped, .n = @intCast(r.n), .k = @intCast(r.k), .max_tiles = 16, .xs_rows = 1024,
        };
        if (r.mapped) {
            _ = try oc.validate(&pd.MOE_COOP_CONTRACT, .metal, &f, spec);
        } else {
            try std.testing.expectError(error.InvalidShape, oc.validate(&pd.MOE_COOP_CONTRACT, .metal, &f, spec));
        }
    }

    // Rows 3-4: MOE_GEMV S1 (K=2048, N=1024) & S2 (K=512, N=2048)
    for ([_]struct { s1: bool, k: i32, n: i32 }{
        .{ .s1 = true, .k = 2048, .n = 1024 },
        .{ .s1 = false, .k = 512, .n = 2048 },
    }) |r| {
        const x_rows: i32 = if (r.s1) 1 else 8;
        const f: oc.Facts(pd.MoeGemvArg) = .init(.{
            .x_rot = makeFacts(&.{ x_rows, r.k }, .float32, 1),
            .w = makeFacts(&.{ 16, r.n, r.k }, .int8, 2),
            .ws = makeFacts(&.{ 16, r.n, @divExact(r.k, 256) }, .float32, 3),
            .inds = makeFacts(&.{8}, .uint32, 4),
            .y = makeFacts(&.{ 8, r.n }, .bfloat16, 5),
        });
        _ = try oc.validate(&pd.MOE_GEMV_CONTRACT, .metal, &f, .{
            .total_pairs = 8, .n = @intCast(r.n), .k = @intCast(r.k), .topk = 8, .is_stage1 = r.s1,
        });
    }

    // Rows 5-8: STEP 2 & SMEM_X — exact v1_fast_mode, nsg, rpt, smem_x under shipped env
    const S2Row = struct {
        env_fast: ?[*:0]const u8,
        m: u32,
        n: u32,
        k: u32,
        x_bf16: bool,
        out_f32: bool,
        want_fm: u8,
        want_nsg: u32,
        want_rpt: u32,
        want_smem: bool,
    };
    for ([_]S2Row{
        // Row 5: DeepSeek wide f32 (unset env AND Qwen4 env=4 both take fast1: RPT=2, NSG=4)
        .{ .env_fast = null, .m = 1, .n = 65536, .k = 5120, .x_bf16 = true, .out_f32 = true, .want_fm = 1, .want_nsg = 4, .want_rpt = 2, .want_smem = false },
        .{ .env_fast = "4", .m = 1, .n = 65536, .k = 5120, .x_bf16 = true, .out_f32 = true, .want_fm = 1, .want_nsg = 4, .want_rpt = 2, .want_smem = false },
        // Row 6: M=4 K=2048 N=4096 bf16->bf16 (plain NSG=4 under Qwen4 env=4 and unset)
        .{ .env_fast = "4", .m = 4, .n = 4096, .k = 2048, .x_bf16 = true, .out_f32 = false, .want_fm = 0, .want_nsg = 4, .want_rpt = 1, .want_smem = false },
        .{ .env_fast = null, .m = 4, .n = 4096, .k = 2048, .x_bf16 = true, .out_f32 = false, .want_fm = 0, .want_nsg = 4, .want_rpt = 1, .want_smem = false },
        // Row 7: M=1 K=2048 N=4096 f32->bf16 (PAIR=1 NSG=4 under shipped Qwen4 env=4)
        .{ .env_fast = "4", .m = 1, .n = 4096, .k = 2048, .x_bf16 = false, .out_f32 = false, .want_fm = 3, .want_nsg = 4, .want_rpt = 1, .want_smem = false },
        // Row 8: M=4 K=5120 N=4096 bf16->f32 (SMEM_X under env=5) + DeepSeek N>16384 f32 (SMEM_X with unset env)
        .{ .env_fast = "5", .m = 4, .n = 4096, .k = 5120, .x_bf16 = true, .out_f32 = true, .want_fm = 5, .want_nsg = 4, .want_rpt = 1, .want_smem = true },
        .{ .env_fast = null, .m = 4, .n = 32768, .k = 5120, .x_bf16 = true, .out_f32 = true, .want_fm = 5, .want_nsg = 4, .want_rpt = 1, .want_smem = true },
        // Qwen4 small-N plain (N<=512 -> NSG=2)
        .{ .env_fast = "4", .m = 4, .n = 512, .k = 2048, .x_bf16 = true, .out_f32 = false, .want_fm = 0, .want_nsg = 2, .want_rpt = 1, .want_smem = false },
    }) |r| {
        if (r.env_fast) |v| {
            _ = setenv("TNX_H8_GEMV_FAST", v, 1);
        } else {
            _ = unsetenv("TNX_H8_GEMV_FAST");
        }
        rules.resetEnvCacheForTest();
        const plan = rules.resolveServedGemvStep2Plan(r.m, r.n, r.k, r.x_bf16, r.out_f32);
        try std.testing.expectEqual(r.want_fm, plan.v1_fast_mode);
        try std.testing.expectEqual(r.want_nsg, plan.nsg);
        try std.testing.expectEqual(r.want_rpt, plan.rpt);
        try std.testing.expectEqual(r.want_smem, plan.smem_x);

        // Also validate through public `GEMV_S2_CONTRACT` with default meta `.{}` (what `encodeGemvStep2` calls)
        const x_dt: v1.DType = if (r.x_bf16) .bfloat16 else .float32;
        const y_dt: v1.DType = if (r.out_f32) .float32 else .bfloat16;
        const f: oc.Facts(pd.GemvS2Arg) = .init(.{
            .x_rot = makeFacts(&.{ @intCast(r.m), @intCast(r.k) }, x_dt, 1),
            .wq = makeFacts(&.{ @intCast(r.n), @intCast(r.k) }, .int8, 2),
            .ws = makeFacts(&.{ @intCast(r.k / 256), @intCast(r.n) }, .float32, 3),
            .y = makeFacts(&.{ @intCast(r.m), @intCast(r.n) }, y_dt, 4),
        });
        const v = try oc.validate(&pd.GEMV_S2_CONTRACT, .metal, &f, .{});
        try std.testing.expectEqual(r.want_nsg, v.dims.nsg);
        try std.testing.expectEqual(r.want_rpt, v.dims.rpt);
        try std.testing.expectEqual(r.want_smem, v.dims.smem_x);
    }

    // Row 9: GEMV_MULTI3 (M=1, K=2048, N=6144 -> nsg=4; Inkling N<=4096 -> nsg=2)
    try std.testing.expectEqual(@as(u32, 4), rules.resolveGemvMulti3Nsg(6144));
    try std.testing.expectEqual(@as(u32, 2), rules.resolveGemvMulti3Nsg(4096));
    {
        const f: oc.Facts(pd.GemvM3Arg) = .init(.{
            .x0 = makeFacts(&.{ 1, 2048 }, .bfloat16, 1),
            .x1 = makeFacts(&.{ 1, 2048 }, .bfloat16, 2),
            .x2 = makeFacts(&.{ 1, 2048 }, .bfloat16, 3),
            .wq = makeFacts(&.{ 6144, 2048 }, .int8, 4),
            .ws = makeFacts(&.{ 8, 6144 }, .float32, 5),
            .y = makeFacts(&.{ 1, 6144 }, .bfloat16, 6),
        });
        const v = try oc.validate(&pd.GEMV_M3_CONTRACT, .metal, &f, .{ .n0 = 2048, .n01 = 4096 });
        try std.testing.expectEqual(@as(u32, 4), v.dims.nsg);
    }

    // Rows 10-11: FUSED_ROT_S3 (M=1, M=4, K=2048, N=4096 -> h_blk=256)
    const fmt_2048 = rules.resolveHint8FormatDims(2048).?;
    try std.testing.expectEqual(@as(u32, 256), fmt_2048.h_blk);
    try std.testing.expectEqual(@as(u32, 256), fmt_2048.scale_blk);

    // Row 12 (was Row 13 before S8 removal): SWIGLU_ROT_S11 (M=1, K=512, N=2048)
    {
        const f: oc.Facts(pd.S11Arg) = .init(.{
            .x_gu = makeFacts(&.{ 1, 1024 }, .bfloat16, 1),
            .wq = makeFacts(&.{ 2048, 512 }, .int8, 2),
            .ws = makeFacts(&.{ 2, 2048 }, .float32, 3),
            .y = makeFacts(&.{ 1, 2048 }, .bfloat16, 4),
        });
        _ = try oc.validate(&pd.SWIGLU_ROT_S11_CONTRACT, .metal, &f, {});
    }

    // Row 13 (was Row 14 before S8 removal): Q4_AFFINE_S18 (M=1, K=2048, N=4096 -> mode=2 STAGE_X=1 SUM64_TG=1)
    try std.testing.expectEqual(@as(u8, 2), rules.resolveQ4G64Mode(1, 2048, false));
}
