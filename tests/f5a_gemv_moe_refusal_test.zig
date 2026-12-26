// SPDX-License-Identifier: Apache-2.0
//! Package E F5a (`nax_int8` GEMV & MoE, 21 graphs) v1-vs-v2 Refusal Parity Host Test.
//!
//! Runs v1's split pure-Zig refusal functions (`src/w8a8/f5a_refusal.zig`, delegated
//! directly by `src/w8a8/{hint8_moe,hint8_gemv,hint8_decode}.zig`) and v2's
//! `op_contract.validate()` over identical boundary grids across all 9 F5a contracts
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

test "refusal-parity: family 5a nax_int8 GEMV & MoE (21 caller-backed graphs) boundary grid" {
    const pd = nax_int8.f5a_dispatch;
    var cases: [80]rg.GridOutcome = undefined;
    var n: usize = 0;

    // 1. MOE_COOP (`hint8_moe.zig:coopGemmB256` vs `MOE_COOP_CONTRACT`)
    const mcoop_specs = [_]struct { name: []const u8, n: i32, k: i32, fg: i32, tiles: i32, mapped: bool, out_dt: v1.DType }{
        .{ .name = "mcoop_fg256_ok", .n = 128, .k = 512, .fg = 256, .tiles = 1, .mapped = false, .out_dt = .bfloat16 },
        .{ .name = "mcoop_fg128_map_ok", .n = 256, .k = 256, .fg = 128, .tiles = 2, .mapped = true, .out_dt = .bfloat16 },
        .{ .name = "mcoop_fg64_bad", .n = 128, .k = 256, .fg = 64, .tiles = 1, .mapped = false, .out_dt = .bfloat16 },
        .{ .name = "mcoop_n64_under", .n = 64, .k = 256, .fg = 256, .tiles = 1, .mapped = false, .out_dt = .bfloat16 },
        .{ .name = "mcoop_k128_fg256_bad", .n = 128, .k = 128, .fg = 256, .tiles = 1, .mapped = false, .out_dt = .bfloat16 },
        .{ .name = "mcoop_tiles_65535_ok", .n = 128, .k = 256, .fg = 256, .tiles = 65535, .mapped = false, .out_dt = .bfloat16 },
        .{ .name = "mcoop_tiles_65536_grid_y", .n = 128, .k = 256, .fg = 256, .tiles = 65536, .mapped = false, .out_dt = .bfloat16 },
        .{ .name = "mcoop_out_f16_uncalled", .n = 128, .k = 256, .fg = 256, .tiles = 1, .mapped = false, .out_dt = .float16 },
        .{ .name = "mcoop_out_f32_uncalled", .n = 128, .k = 256, .fg = 256, .tiles = 1, .mapped = false, .out_dt = .float32 },
    };
    for (mcoop_specs) |s| {
        const kg = @divTrunc(@max(s.k, @max(s.fg, 1)), @max(s.fg, 1));
        const v1_why = v1.refusalMoeCoopB256(64, s.tiles, s.n, s.k, s.fg, s.out_dt);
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
        cases[n] = mkCase(s.name, v1_why, oc.validate(&pd.MOE_COOP_CONTRACT, .metal, &f, .{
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
            .rmap = null,
            .y = makeFacts(&.{ 64, 128 }, .bfloat16, 8),
        });
        cases[n] = mkCase("mcoop_unaligned_xq_offset1", v1.refusalMoeCoopB256(64, 1, 128, 256, 256, .bfloat16), oc.validate(&pd.MOE_COOP_CONTRACT, .metal, &f, .{
            .fg = 256, .mapped = false, .n = 128, .k = 256, .max_tiles = 1, .xs_rows = 64,
        }));
        n += 1;
    }

    // 2. MOE_GEMV (`hint8_moe.zig:moeGemvB256` vs `MOE_GEMV_CONTRACT`)
    const mgemv_specs = [_]struct { name: []const u8, p: i32, n: i32, k: i32, topk: i32, s1: bool, out_dt: v1.DType }{
        .{ .name = "mgemv_s1_k512_ok", .p = 4, .n = 16, .k = 512, .topk = 2, .s1 = true, .out_dt = .bfloat16 },
        .{ .name = "mgemv_s2_k1024_ok", .p = 4, .n = 16, .k = 1024, .topk = 0, .s1 = false, .out_dt = .bfloat16 },
        .{ .name = "mgemv_k256_under", .p = 4, .n = 16, .k = 256, .topk = 2, .s1 = true, .out_dt = .bfloat16 },
        .{ .name = "mgemv_s1_topk0_bad", .p = 4, .n = 16, .k = 512, .topk = 0, .s1 = true, .out_dt = .bfloat16 },
        .{ .name = "mgemv_pairs_65535_ok", .p = 65535, .n = 16, .k = 512, .topk = 1, .s1 = false, .out_dt = .bfloat16 },
        .{ .name = "mgemv_pairs_65536_grid_y", .p = 65536, .n = 16, .k = 512, .topk = 1, .s1 = false, .out_dt = .bfloat16 },
        .{ .name = "mgemv_out_f16_uncalled", .p = 4, .n = 16, .k = 512, .topk = 2, .s1 = true, .out_dt = .float16 },
        .{ .name = "mgemv_out_f32_uncalled", .p = 4, .n = 16, .k = 512, .topk = 2, .s1 = true, .out_dt = .float32 },
    };
    for (mgemv_specs) |s| {
        const v1_why = v1.refusalMoeGemvB256(s.p, s.n, s.k, s.topk, s.s1, s.out_dt);
        const f: oc.Facts(pd.MoeGemvArg) = .init(.{
            .x_rot = makeFacts(&.{ s.p, s.k }, .float32, 1),
            .w = makeFacts(&.{ 2, s.n, s.k }, .int8, 2),
            .ws = makeFacts(&.{ 2, s.n, @max(@divTrunc(s.k, 256), 1) }, .float32, 3),
            .inds = makeFacts(&.{s.p}, .uint32, 4),
            .y = makeFacts(&.{ s.p, s.n }, s.out_dt, 5),
        });
        cases[n] = mkCase(s.name, v1_why, oc.validate(&pd.MOE_GEMV_CONTRACT, .metal, &f, .{
            .total_pairs = @intCast(s.p), .n = @intCast(s.n), .k = @intCast(s.k), .topk = @intCast(s.topk), .is_stage1 = s.s1,
        }));
        n += 1;
    }

    // 3. STEP 2 & SMEM_X (`hint8_gemv.zig:refusalPreRotatedNsg` vs `GEMV_S2_CONTRACT`)
    const s2g_specs = [_]struct { name: []const u8, m: i32, k: i32, b_blk: u32, row: bool, nsg: u32, fm: u8, x_dt: v1.DType, out_dt: v1.DType }{
        .{ .name = "s2g_m1_k64_row_ok", .m = 1, .k = 64, .b_blk = 64, .row = true, .nsg = 2, .fm = 0, .x_dt = .bfloat16, .out_dt = .bfloat16 },
        .{ .name = "s2g_m16_k65536_blk_ok", .m = 16, .k = 65536, .b_blk = 256, .row = false, .nsg = 4, .fm = 0, .x_dt = .bfloat16, .out_dt = .bfloat16 },
        .{ .name = "s2g_f32_f32_ok", .m = 4, .k = 512, .b_blk = 256, .row = false, .nsg = 4, .fm = 1, .x_dt = .float32, .out_dt = .float32 },
        .{ .name = "s2g_m17_over", .m = 17, .k = 256, .b_blk = 256, .row = true, .nsg = 4, .fm = 0, .x_dt = .bfloat16, .out_dt = .bfloat16 },
        .{ .name = "s2g_k63_under", .m = 1, .k = 63, .b_blk = 64, .row = true, .nsg = 4, .fm = 0, .x_dt = .bfloat16, .out_dt = .bfloat16 },
        .{ .name = "s2g_k65600_over", .m = 1, .k = 65600, .b_blk = 64, .row = true, .nsg = 4, .fm = 0, .x_dt = .bfloat16, .out_dt = .bfloat16 },
        .{ .name = "s2g_out_f16_uncalled", .m = 1, .k = 512, .b_blk = 256, .row = false, .nsg = 4, .fm = 0, .x_dt = .bfloat16, .out_dt = .float16 },
        .{ .name = "smemx_bf16_f32_m8_ok", .m = 8, .k = 512, .b_blk = 256, .row = false, .nsg = 4, .fm = 3, .x_dt = .bfloat16, .out_dt = .float32 },
        .{ .name = "smemx_m9_over", .m = 9, .k = 512, .b_blk = 256, .row = false, .nsg = 4, .fm = 3, .x_dt = .bfloat16, .out_dt = .float32 },
        .{ .name = "smemx_bf16_bf16_uncalled", .m = 4, .k = 512, .b_blk = 256, .row = false, .nsg = 4, .fm = 3, .x_dt = .bfloat16, .out_dt = .bfloat16 },
    };
    for (s2g_specs) |s| {
        const x_sh = [_]i32{ s.m, s.k };
        const w_sh = [_]i32{ 64, s.k };
        const ws1 = [_]i32{64};
        const ws2 = [_]i32{ @divTrunc(@max(s.k, @as(i32, @intCast(s.b_blk))), @as(i32, @intCast(s.b_blk))), 64 };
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
            .y = makeFacts(&.{ s.m, 64 }, s.out_dt, 4),
        });
        cases[n] = mkCase(s.name, v1_why, oc.validate(&pd.GEMV_S2_CONTRACT, .metal, &f, .{
            .b_blk = s.b_blk, .is_row_mode = s.row, .nsg = s.nsg, .fast_mode = s.fm,
        }));
        n += 1;
    }

    // 4. GEMV_M3 (`hint8_gemv.zig:refusalPreRotatedMulti3Nsg` vs `GEMV_M3_CONTRACT`)
    const gm3_specs = [_]struct { name: []const u8, m: i32, n: i32, n0: i32, n01: i32, nsg: i32, x_dt: v1.DType, out_dt: v1.DType }{
        .{ .name = "gm3_m1_ok", .m = 1, .n = 64, .n0 = 16, .n01 = 48, .nsg = 4, .x_dt = .bfloat16, .out_dt = .bfloat16 },
        .{ .name = "gm3_m16_ok", .m = 16, .n = 64, .n0 = 16, .n01 = 48, .nsg = 2, .x_dt = .bfloat16, .out_dt = .bfloat16 },
        .{ .name = "gm3_m17_over", .m = 17, .n = 64, .n0 = 16, .n01 = 48, .nsg = 4, .x_dt = .bfloat16, .out_dt = .bfloat16 },
        .{ .name = "gm3_nsg8_bad", .m = 1, .n = 64, .n0 = 16, .n01 = 48, .nsg = 8, .x_dt = .bfloat16, .out_dt = .bfloat16 },
        .{ .name = "gm3_n0_gt_n01_bad", .m = 1, .n = 64, .n0 = 48, .n01 = 16, .nsg = 4, .x_dt = .bfloat16, .out_dt = .bfloat16 },
        .{ .name = "gm3_n01_gt_n_bad", .m = 1, .n = 64, .n0 = 16, .n01 = 65, .nsg = 4, .x_dt = .bfloat16, .out_dt = .bfloat16 },
        .{ .name = "gm3_f32_x_uncalled", .m = 1, .n = 64, .n0 = 16, .n01 = 48, .nsg = 4, .x_dt = .float32, .out_dt = .bfloat16 },
        .{ .name = "gm3_out_f32_uncalled", .m = 1, .n = 64, .n0 = 16, .n01 = 48, .nsg = 4, .x_dt = .bfloat16, .out_dt = .float32 },
    };
    for (gm3_specs) |s| {
        const x_sh = [_]i32{ s.m, 256 };
        const w_sh = [_]i32{ s.n, 256 };
        const ws_sh = [_]i32{s.n};
        const v1_why = v1.refusalGemvPreRotatedMulti3Nsg(
            .{ .shape = &x_sh, .dtype = s.x_dt },
            .{ .shape = &x_sh, .dtype = s.x_dt },
            .{ .shape = &x_sh, .dtype = s.x_dt },
            .{ .shape = &w_sh, .dtype = .int8 },
            .{ .shape = &ws_sh, .dtype = .float32 },
            s.n0, s.n01, s.out_dt, s.nsg,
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
            .b_blk = 256, .is_row_mode = true, .nsg = @intCast(s.nsg), .n0 = @intCast(s.n0), .n01 = @intCast(s.n01),
        }));
        n += 1;
    }

    // 5. FUSED_ROT_S3 (`hint8_gemv.zig:refusal` vs `FUSED_ROT_S3_CONTRACT`)
    const s3_specs = [_]struct { name: []const u8, m: i32, k: i32, b_blk: u32, row: bool, x_dt: v1.DType, out_dt: v1.DType }{
        .{ .name = "s3_m1_k64_ok", .m = 1, .k = 64, .b_blk = 64, .row = true, .x_dt = .bfloat16, .out_dt = .bfloat16 },
        .{ .name = "s3_m16_k65536_ok", .m = 16, .k = 65536, .b_blk = 256, .row = false, .x_dt = .bfloat16, .out_dt = .bfloat16 },
        .{ .name = "s3_m17_over", .m = 17, .k = 256, .b_blk = 256, .row = true, .x_dt = .bfloat16, .out_dt = .bfloat16 },
        .{ .name = "s3_k63_under", .m = 1, .k = 63, .b_blk = 64, .row = true, .x_dt = .bfloat16, .out_dt = .bfloat16 },
        .{ .name = "s3_k65600_over", .m = 1, .k = 65600, .b_blk = 256, .row = true, .x_dt = .bfloat16, .out_dt = .bfloat16 },
        .{ .name = "s3_f32_x_uncalled", .m = 1, .k = 256, .b_blk = 256, .row = true, .x_dt = .float32, .out_dt = .bfloat16 },
        .{ .name = "s3_out_f32_uncalled", .m = 1, .k = 256, .b_blk = 256, .row = true, .x_dt = .bfloat16, .out_dt = .float32 },
    };
    for (s3_specs) |s| {
        const x_sh = [_]i32{ s.m, s.k };
        const w_sh = [_]i32{ 64, s.k };
        const ws1 = [_]i32{64};
        const ws2 = [_]i32{ @divTrunc(@max(s.k, @as(i32, @intCast(s.b_blk))), @as(i32, @intCast(s.b_blk))), 64 };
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
        cases[n] = mkCase(s.name, v1_why, oc.validate(&pd.FUSED_ROT_S3_CONTRACT, .metal, &f, .{
            .b_blk = s.b_blk, .is_row_mode = s.row,
        }));
        n += 1;
    }

    // 6. STEP 8 I8SmallM (`hint8_decode.zig:refusalGemvI8B256SmallM` vs `I8_SMALLM_S8_CONTRACT`)
    const s8_specs = [_]struct { name: []const u8, m: i32, k: i32, nsg: i32, out_dt: v1.DType }{
        .{ .name = "s8_m1_k256_nsg2_ok", .m = 1, .k = 256, .nsg = 2, .out_dt = .bfloat16 },
        .{ .name = "s8_m16_k65536_nsg4_ok", .m = 16, .k = 65536, .nsg = 4, .out_dt = .bfloat16 },
        .{ .name = "s8_m17_over", .m = 17, .k = 256, .nsg = 4, .out_dt = .bfloat16 },
        .{ .name = "s8_k255_under", .m = 1, .k = 255, .nsg = 4, .out_dt = .bfloat16 },
        .{ .name = "s8_k65792_over", .m = 1, .k = 65792, .nsg = 4, .out_dt = .bfloat16 },
        .{ .name = "s8_nsg1_bad", .m = 1, .k = 256, .nsg = 1, .out_dt = .bfloat16 },
        .{ .name = "s8_nsg8_bad", .m = 1, .k = 256, .nsg = 8, .out_dt = .bfloat16 },
        .{ .name = "s8_out_f16_uncalled", .m = 1, .k = 256, .nsg = 4, .out_dt = .float16 },
        .{ .name = "s8_out_f32_uncalled", .m = 1, .k = 256, .nsg = 4, .out_dt = .float32 },
    };
    for (s8_specs) |s| {
        const nb = @divTrunc(@max(s.k, 256), 256);
        const x_sh = [_]i32{ s.m, s.k };
        const xs_sh = [_]i32{ s.m, nb };
        const w_sh = [_]i32{ 64, s.k };
        const ws_sh = [_]i32{ nb, 64 };
        const v1_why = v1.refusalGemvI8B256SmallMNsg(
            .{ .shape = &x_sh, .dtype = .int8 },
            .{ .shape = &xs_sh, .dtype = .float32 },
            .{ .shape = &w_sh, .dtype = .int8 },
            .{ .shape = &ws_sh, .dtype = .float32 },
            s.out_dt, s.nsg,
        );
        const f: oc.Facts(pd.S8Arg) = .init(.{
            .xq = makeFacts(&x_sh, .int8, 1),
            .xs = makeFacts(&xs_sh, .float32, 2),
            .wq = makeFacts(&w_sh, .int8, 3),
            .ws = makeFacts(&ws_sh, .float32, 4),
            .y = makeFacts(&.{ s.m, 64 }, s.out_dt, 5),
        });
        cases[n] = mkCase(s.name, v1_why, oc.validate(&pd.I8_SMALLM_S8_CONTRACT, .metal, &f, .{ .nsg = @intCast(s.nsg) }));
        n += 1;
    }

    // 7. STEP 11 SwigluRot (`hint8_decode.zig:gemvHint8SwigluRotInput` vs `SWIGLU_ROT_S11_CONTRACT`)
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

    // 8. STEP 18 Q4Affine (`hint8_decode.zig:refusalQ4G64PreRotated` vs `Q4_AFFINE_S18_CONTRACT`)
    const s18_specs = [_]struct { name: []const u8, m: i32, k: i32, stg: bool, s64: bool, sb_dt: v1.DType }{
        .{ .name = "s18_m1_k256_stg_sum64_ok", .m = 1, .k = 256, .stg = true, .s64 = true, .sb_dt = .bfloat16 },
        .{ .name = "s18_m4_k2048_stg_nosum_ok", .m = 4, .k = 2048, .stg = true, .s64 = false, .sb_dt = .bfloat16 },
        .{ .name = "s18_m17_over", .m = 17, .k = 256, .stg = true, .s64 = false, .sb_dt = .bfloat16 },
        .{ .name = "s18_k192_under", .m = 1, .k = 192, .stg = true, .s64 = false, .sb_dt = .bfloat16 },
        .{ .name = "s18_k65792_over", .m = 1, .k = 65792, .stg = true, .s64 = false, .sb_dt = .bfloat16 },
        .{ .name = "s18_dir_uncalled", .m = 1, .k = 2048, .stg = false, .s64 = false, .sb_dt = .bfloat16 },
        .{ .name = "s18_smem_over_m16_k2048", .m = 16, .k = 2048, .stg = true, .s64 = false, .sb_dt = .bfloat16 },
        .{ .name = "s18_f16_sb_uncalled", .m = 1, .k = 512, .stg = true, .s64 = true, .sb_dt = .float16 },
    };
    for (s18_specs) |s| {
        const x_sh = [_]i32{ s.m, s.k };
        const w_sh = [_]i32{ 64, @divTrunc(s.k, 8) };
        const sb_sh = [_]i32{ 64, @divTrunc(s.k, 64) };
        const v1_why = v1.refusalQ4G64PreRotated(
            .{ .shape = &x_sh, .dtype = .bfloat16 },
            .{ .shape = &w_sh, .dtype = .uint32 },
            .{ .shape = &sb_sh, .dtype = s.sb_dt },
            .{ .shape = &sb_sh, .dtype = s.sb_dt },
            .bfloat16,
        );
        const f: oc.Facts(pd.S18Arg) = .init(.{
            .x_rot = makeFacts(&x_sh, .bfloat16, 1),
            .w = makeFacts(&w_sh, .uint32, 2),
            .scales = makeFacts(&sb_sh, s.sb_dt, 3),
            .biases = makeFacts(&sb_sh, s.sb_dt, 4),
            .y = makeFacts(&.{ s.m, 64 }, .bfloat16, 5),
        });
        cases[n] = mkCase(s.name, v1_why, oc.validate(&pd.Q4_AFFINE_S18_CONTRACT, .metal, &f, .{
            .stage_x = s.stg, .sum64_tg = s.s64,
        }));
        n += 1;
    }

    const allowed = [_]rg.AllowedDiff{
        .{ .name = "mcoop_tiles_65536_grid_y", .v1_ok = true, .v2_ok = false, .reason = "v2 enforces Metal 65535 grid-y threadgroup limit on max_tiles" },
        .{ .name = "mcoop_out_f16_uncalled", .v1_ok = true, .v2_ok = false, .reason = "MOE_COOP only bf16 out has a caller (qwen4_hint8); f16 out dropped" },
        .{ .name = "mcoop_out_f32_uncalled", .v1_ok = true, .v2_ok = false, .reason = "MOE_COOP only bf16 out has a caller (qwen4_hint8); f32 out dropped" },
        .{ .name = "mcoop_unaligned_xq_offset1", .v1_ok = true, .v2_ok = false, .reason = "v2 enforces 16-byte byte_offset alignment for uint4 xq loads" },
        .{ .name = "mgemv_pairs_65536_grid_y", .v1_ok = true, .v2_ok = false, .reason = "v2 enforces Metal 65535 grid-y threadgroup limit on total_pairs" },
        .{ .name = "mgemv_out_f16_uncalled", .v1_ok = true, .v2_ok = false, .reason = "MOE_GEMV only bf16 out has a caller (qwen4_hint8); f16 out dropped" },
        .{ .name = "mgemv_out_f32_uncalled", .v1_ok = true, .v2_ok = false, .reason = "MOE_GEMV only bf16 out has a caller (qwen4_hint8); f32 out dropped" },
        .{ .name = "s2g_out_f16_uncalled", .v1_ok = true, .v2_ok = false, .reason = "GEMV_STEP2 out=f16 has zero callers; dropped per confirmed F5 scope" },
        .{ .name = "smemx_m9_over", .v1_ok = true, .v2_ok = false, .reason = "GEMV_SMEM_X TG SRAM ping-pong path requires M <= 8 (v1 auto-falls back to plain at M > 8)" },
        .{ .name = "smemx_bf16_bf16_uncalled", .v1_ok = true, .v2_ok = false, .reason = "GEMV_SMEM_X only bf16->f32 has a caller (ds41_hint8); bf16 out dropped" },
        .{ .name = "gm3_f32_x_uncalled", .v1_ok = true, .v2_ok = false, .reason = "GEMV_MULTI3 only bf16->bf16 has a caller (inkling2_hint8); f32 input dropped" },
        .{ .name = "gm3_out_f32_uncalled", .v1_ok = true, .v2_ok = false, .reason = "GEMV_MULTI3 only bf16->bf16 has a caller (inkling2_hint8); f32 out dropped" },
        .{ .name = "s3_f32_x_uncalled", .v1_ok = true, .v2_ok = false, .reason = "FUSED_ROT_S3 only bf16->bf16 has a caller (qwen4_hint8); f32 input dropped" },
        .{ .name = "s3_out_f32_uncalled", .v1_ok = true, .v2_ok = false, .reason = "FUSED_ROT_S3 only bf16->bf16 has a caller (qwen4_hint8); f32 out dropped" },
        .{ .name = "s8_out_f16_uncalled", .v1_ok = true, .v2_ok = false, .reason = "I8_SMALLM_S8 only bf16 out has a caller (qwen4_hint8); f16 out dropped" },
        .{ .name = "s8_out_f32_uncalled", .v1_ok = true, .v2_ok = false, .reason = "I8_SMALLM_S8 only bf16 out has a caller (qwen4_hint8); f32 out dropped" },
        .{ .name = "s11_f16_x_uncalled", .v1_ok = true, .v2_ok = false, .reason = "SWIGLU_ROT_S11 only bf16->bf16 has a caller (qwen4_hint8); f16 input dropped" },
        .{ .name = "s11_out_f32_uncalled", .v1_ok = true, .v2_ok = false, .reason = "SWIGLU_ROT_S11 only bf16->bf16 has a caller (qwen4_hint8); f32 out dropped" },
        .{ .name = "s18_dir_uncalled", .v1_ok = true, .v2_ok = false, .reason = "Q4_AFFINE_S18 keeps only staged bf16 graph per confirmed F5 scope (dir dropped)" },
        .{ .name = "s18_smem_over_m16_k2048", .v1_ok = true, .v2_ok = false, .reason = "Q4_AFFINE_S18 staged path enforces 16KB TG SMEM bound (v1 fell back to dropped dir path)" },
        .{ .name = "s18_f16_sb_uncalled", .v1_ok = true, .v2_ok = false, .reason = "Q4_AFFINE_S18 only bf16/bf16->bf16 has a caller (qwen4_hint8); f16 scales/biases dropped" },
    };

    try rg.checkRefusalGrid(cases[0..n], &allowed);

    // Emit frozen v1 table directly from test execution (verifies writeFrozenTable compatibility).
    var frozen: std.Io.Writer.Allocating = .init(std.testing.allocator);
    defer frozen.deinit();
    try rg.writeFrozenTable(&frozen.writer, "FROZEN_F5A_V1_REFUSAL", cases[0..n]);
    try std.testing.expect(std.mem.indexOf(u8, frozen.written(), "mcoop_fg256_ok") != null);
    try std.testing.expect(std.mem.indexOf(u8, frozen.written(), "s18_m4_k2048_stg_nosum_ok") != null);
}
