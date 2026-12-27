// SPDX-License-Identifier: Apache-2.0
//! Host v1-vs-v2 Refusal Grid Parity Test for Package E F5b (`nax_int8` Q2-G64 LM Head: STEP 15 & STEP 17).
//!
//! Compares v1's exact pure-Zig refusal rules (`src/w8a8/f5b_refusal.zig`) against v2's
//! `op_contract.validate()` (`groups/nax_int8/src/f5b_dispatch.zig`) over boundary grids
//! including `MAX_GRID_X`/`MAX_GRID_Y` (`65535`/`65536`), alignment, and single-owner
//! `f5a_rules` Q2 routing derivations across all 5 shipped routes.

const std = @import("std");
const qs = @import("quicksilver");
const op_contract = qs.op_contract;
const rg = @import("refusal_grid");
const v1 = @import("v1_f5b_refusal");
const nax_int8 = @import("turbonax_nax_int8");
const pd = nax_int8.f5b_dispatch;
const rules = nax_int8.f5a_rules;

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

test "f5b-refusal: 1. STEP 15 unified Q2 Pass 1 (0 routing diffs + alignment + MAX_GRID_X 65535/65536)" {
    const Case = struct {
        label: []const u8,
        m: i32,
        n: i32,
        k: i32,
        vocab: i32,
        tk_p1: ?i32,
        need_lse: bool = false,
        x_off: u64 = 0,
        wq_off: u64 = 0,
        settings: rules.LmhSettings = .{},
    };
    const cases = [_]Case{
        .{ .label = "s15_nax_smallm_m8_ok", .m = 8, .n = 256, .k = 512, .vocab = 256, .tk_p1 = 4, .settings = .{ .q2_wide_nax_smallm = true } },
        .{ .label = "s15_nax_m128_bn64_m96_ok", .m = 96, .n = 256, .k = 512, .vocab = 256, .tk_p1 = 4, .settings = .{ .q2_wide_nax_m128_bn64 = true } },
        .{ .label = "s15_nax128_m1024_ok", .m = 1024, .n = 256, .k = 512, .vocab = 256, .tk_p1 = 16, .need_lse = true, .settings = .{ .q2_wide_nax = true } },
        .{ .label = "s15_nax128_m1025_bad", .m = 1025, .n = 256, .k = 512, .vocab = 256, .tk_p1 = 4, .settings = .{ .q2_wide_nax = true } },
        // Routing fallbacks (v1 and v2 both accept and route to SIMT -> zero routing AllowedDiffs):
        .{ .label = "s15_tk17_routes_simt_ok", .m = 16, .n = 256, .k = 512, .vocab = 256, .tk_p1 = 17, .settings = .{ .q2_wide_nax_smallm = true } },
        .{ .label = "s15_m129_routes_simt_ok", .m = 129, .n = 256, .k = 512, .vocab = 256, .tk_p1 = 4 },
        .{ .label = "s15_m32_tk9_routes_simt_ok", .m = 32, .n = 256, .k = 512, .vocab = 256, .tk_p1 = 9 },
        .{ .label = "s15_default_tk_null_ok", .m = 1, .n = 256, .k = 512, .vocab = 256, .tk_p1 = null, .need_lse = true },
        .{ .label = "s15_gemv_m1_tk32_ok", .m = 1, .n = 256, .k = 512, .vocab = 256, .tk_p1 = 32, .need_lse = true },
        .{ .label = "s15_gemv_m1024_ok", .m = 1024, .n = 256, .k = 2048, .vocab = 256, .tk_p1 = 4 },
        .{ .label = "s15_gemv_m1025_bad", .m = 1025, .n = 256, .k = 512, .vocab = 256, .tk_p1 = 4 },
        .{ .label = "s15_gemv_m0_bad", .m = 0, .n = 256, .k = 512, .vocab = 256, .tk_p1 = 4 },
        .{ .label = "s15_gemv_k128_bad", .m = 1, .n = 256, .k = 128, .vocab = 256, .tk_p1 = 4 },
        .{ .label = "s15_gemv_tk0_bad", .m = 1, .n = 256, .k = 512, .vocab = 256, .tk_p1 = 0 },
        .{ .label = "s15_gemv_tk33_bad", .m = 1, .n = 256, .k = 512, .vocab = 256, .tk_p1 = 33 },
        .{ .label = "s15_vocab_gt_n_bad", .m = 1, .n = 256, .k = 512, .vocab = 257, .tk_p1 = 4 },
        // DeepSeek V4.1 K=5120 (>2048 -> sum64_tg=false):
        .{ .label = "s15_ds41_k5120_ok", .m = 8, .n = 256, .k = 5120, .vocab = 256, .tk_p1 = 4 },
        // Alignment enforcement (v2 stricter than v1):
        .{ .label = "s15_x_misaligned_2b", .m = 1, .n = 256, .k = 512, .vocab = 256, .tk_p1 = 4, .x_off = 2 },
        .{ .label = "s15_wq_misaligned_4b", .m = 1, .n = 256, .k = 512, .vocab = 256, .tk_p1 = 4, .wq_off = 4 },
        // MAX_GRID_X boundaries: bn=64 -> 65535*64 = 4_194_240 ok, 4_194_241 cap; bn=128 -> 65535*128 = 8_388_480 ok, 8_388_481 cap
        .{ .label = "s15_nax64_grid_x_65535_ok", .m = 8, .n = 4_194_240, .k = 256, .vocab = 4_194_240, .tk_p1 = 4, .settings = .{ .q2_wide_nax_smallm = true } },
        .{ .label = "s15_nax64_grid_x_65536_cap", .m = 8, .n = 4_194_241, .k = 256, .vocab = 4_194_241, .tk_p1 = 4, .settings = .{ .q2_wide_nax_smallm = true } },
        .{ .label = "s15_simt_grid_x_65535_ok", .m = 1, .n = 8_388_480, .k = 256, .vocab = 8_388_480, .tk_p1 = 4 },
        .{ .label = "s15_simt_grid_x_65536_cap", .m = 1, .n = 8_388_481, .k = 256, .vocab = 8_388_481, .tk_p1 = 4 },
    };
    const allowed = [_]rg.AllowedDiff{
        .{ .name = "s15_x_misaligned_2b", .v1_ok = true, .v2_ok = false, .reason = "v2 enforces 8-byte alignment on half4 x_rot device loads; v1 relies on MLX base alignment" },
        .{ .name = "s15_wq_misaligned_4b", .v1_ok = true, .v2_ok = false, .reason = "v2 enforces 16-byte alignment on uint4 wq_q2 device loads; v1 relies on MLX base alignment" },
        .{ .name = "s15_nax64_grid_x_65536_cap", .v1_ok = true, .v2_ok = false, .reason = "v2 enforces MAX_GRID_X=65535 on num_tgs; v1 does not cap num_tgs" },
        .{ .name = "s15_simt_grid_x_65536_cap", .v1_ok = true, .v2_ok = false, .reason = "v2 enforces MAX_GRID_X=65535 on num_tgs; v1 does not cap num_tgs" },
    };
    var rows: [cases.len]rg.GridOutcome = undefined;
    for (cases, 0..) |c, i| {
        const x_sh = [_]i32{ c.m, c.k };
        const wq_sh = [_]i32{ c.n, @max(@divTrunc(c.k, 4), 1) };
        const ws_sh = [_]i32{ c.n, @max(@divTrunc(c.k, 64), 1) };
        const sum64_v1 = rules.resolveQ2Sum64Tg(@intCast(@max(c.k, 0)));
        const v1_ok = v1Accepts(v1.refusalQ2Pass1(
            .{ .shape = &x_sh, .dtype = .float16 },
            .{ .shape = &wq_sh, .dtype = .uint8 },
            .{ .shape = &ws_sh, .dtype = .float16 },
            .{ .shape = &ws_sh, .dtype = .float16 },
            .bfloat16,
            c.vocab,
            c.tk_p1,
            0,
            sum64_v1,
            null,
        ));
        const tk_in_u32: ?u32 = if (c.tk_p1) |t| (if (t >= 0) @intCast(t) else null) else null;
        const plan_opt = if (c.m > 0 and c.k > 0 and c.vocab > 0)
            rules.resolveQ2Pass1Plan(@intCast(c.m), @intCast(c.k), @intCast(c.vocab), tk_in_u32, c.settings)
        else
            null;
        const ntgs: i32 = if (plan_opt) |pl| @intCast(pl.num_tgs) else @max(@divTrunc(c.vocab + 127, 128), 1);
        const tk: i32 = if (plan_opt) |pl| @intCast(pl.top_k_p1) else @max(c.tk_p1 orelse 4, 1);
        const topk1 = (!c.need_lse and tk == 1);
        const ov_sh2 = [_]i32{ @max(c.m, 1), ntgs };
        const ov_sh3 = [_]i32{ @max(c.m, 1), ntgs, tk };
        const ov_sh: []const i32 = if (topk1) &ov_sh2 else &ov_sh3;
        const facts: op_contract.Facts(pd.LmhS15Arg) = .init(.{
            .x_rot = makeFacts(&x_sh, .float16, 1, c.x_off),
            .wq_q2 = makeFacts(&wq_sh, .uint8, 2, c.wq_off),
            .ws_q2 = makeFacts(&ws_sh, .float16, 3, 0),
            .wb_q2 = makeFacts(&ws_sh, .float16, 4, 0),
            .mask = makeFacts(&.{1}, .uint8, 5, 0),
            .out_v = makeFacts(ov_sh, .float32, 6, 0),
            .out_i = makeFacts(ov_sh, .int32, 7, 0),
            .out_max = if (c.need_lse) makeFacts(&ov_sh2, .float32, 8, 0) else null,
            .out_sum = if (c.need_lse) makeFacts(&ov_sh2, .float32, 9, 0) else null,
        });
        const v2_ok = blk: {
            _ = op_contract.validate(&pd.LMH_S15_CONTRACT, .metal, &facts, .{
                .spec = .{
                    .vocab = @intCast(@max(c.vocab, 0)),
                    .top_k_p1 = tk_in_u32,
                    .need_lse = c.need_lse,
                },
                .settings = c.settings,
            }) catch break :blk false;
            break :blk true;
        };
        rows[i] = .{ .name = c.label, .v1_ok = v1_ok, .v2_ok = v2_ok };
    }
    try rg.checkRefusalGrid(&rows, &allowed);
}

test "f5b-refusal: 2. STEP 17 Q2 Rerank Pass 2 (incl. alignment & MAX_GRID_Y 65535/65536)" {
    const Case = struct {
        label: []const u8,
        m: i32,
        n: i32,
        k: i32,
        vocab: i32,
        tk_p1: i32,
        top_k: i32,
        need_lse: bool,
        ret_tk: bool,
        is_row: bool,
        wq_off: u64 = 0,
        settings: rules.LmhSettings = .{},
    };
    const cases = [_]Case{
        .{ .label = "s17_greedy_blk_ok", .m = 4, .n = 256, .k = 512, .vocab = 256, .tk_p1 = 4, .top_k = 1, .need_lse = false, .ret_tk = false, .is_row = false },
        .{ .label = "s17_greedy_k16_ok", .m = 4, .n = 256, .k = 512, .vocab = 256, .tk_p1 = 4, .top_k = 1, .need_lse = false, .ret_tk = false, .is_row = false, .settings = .{ .q2_pass2_greedy_k = 16 } },
        .{ .label = "s17_ds41_k5120_ok", .m = 8, .n = 256, .k = 5120, .vocab = 256, .tk_p1 = 4, .top_k = 1, .need_lse = false, .ret_tk = false, .is_row = false },
        .{ .label = "s17_topk_nolse_row_ok", .m = 2, .n = 256, .k = 512, .vocab = 256, .tk_p1 = 8, .top_k = 8, .need_lse = false, .ret_tk = true, .is_row = true },
        .{ .label = "s17_lse_tk32_ok", .m = 1, .n = 256, .k = 512, .vocab = 256, .tk_p1 = 32, .top_k = 32, .need_lse = true, .ret_tk = true, .is_row = false },
        .{ .label = "s17_tkp1_0_bad", .m = 1, .n = 256, .k = 512, .vocab = 256, .tk_p1 = 0, .top_k = 1, .need_lse = false, .ret_tk = false, .is_row = false },
        .{ .label = "s17_tkp1_33_bad", .m = 1, .n = 256, .k = 512, .vocab = 256, .tk_p1 = 33, .top_k = 1, .need_lse = false, .ret_tk = false, .is_row = false },
        .{ .label = "s17_tk33_bad", .m = 1, .n = 256, .k = 512, .vocab = 256, .tk_p1 = 32, .top_k = 33, .need_lse = true, .ret_tk = true, .is_row = false },
        .{ .label = "s17_k128_bad", .m = 1, .n = 256, .k = 128, .vocab = 256, .tk_p1 = 4, .top_k = 1, .need_lse = false, .ret_tk = false, .is_row = false },
        .{ .label = "s17_vocab_gt_n_bad", .m = 1, .n = 256, .k = 512, .vocab = 257, .tk_p1 = 4, .top_k = 1, .need_lse = false, .ret_tk = false, .is_row = false },
        .{ .label = "s17_wq_misaligned_4b", .m = 1, .n = 256, .k = 512, .vocab = 256, .tk_p1 = 4, .top_k = 1, .need_lse = false, .ret_tk = false, .is_row = false, .wq_off = 4 },
        .{ .label = "s17_grid_y_65535_ok", .m = 65535, .n = 256, .k = 256, .vocab = 256, .tk_p1 = 4, .top_k = 1, .need_lse = false, .ret_tk = false, .is_row = false },
        .{ .label = "s17_grid_y_65536_cap", .m = 65536, .n = 256, .k = 256, .vocab = 256, .tk_p1 = 4, .top_k = 1, .need_lse = false, .ret_tk = false, .is_row = false },
    };
    const allowed = [_]rg.AllowedDiff{
        .{ .name = "s17_wq_misaligned_4b", .v1_ok = true, .v2_ok = false, .reason = "v2 enforces 16-byte alignment on uint4 wq device loads; v1 relies on MLX base alignment" },
        .{ .name = "s17_grid_y_65536_cap", .v1_ok = true, .v2_ok = false, .reason = "v2 enforces MAX_GRID_Y=65535 on m; v1 does not cap m in Pass 2" },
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
            .wq = makeFacts(&wq_sh, .int8, 2, c.wq_off),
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
                .spec = .{
                    .vocab = @intCast(@max(c.vocab, 0)),
                    .top_k_p1 = @intCast(@max(c.tk_p1, 0)),
                    .top_k = @intCast(@max(c.top_k, 0)),
                    .need_lse = c.need_lse,
                    .return_topk = c.ret_tk,
                },
                .settings = c.settings,
            }) catch break :blk false;
            break :blk true;
        };
        rows[i] = .{ .name = c.label, .v1_ok = v1_ok, .v2_ok = v2_ok };
    }
    try rg.checkRefusalGrid(&rows, &allowed);
}

test "f5b-refusal: 3. Single-owner f5a_rules Q2 routing derivations match shipped Qwen4 & DeepSeek envs" {
    // Shipped qwen4_hint4l.env (WIDE_NAX=1, SMALLM=1, M128_BN64=1, PASS2_GREEDY_K=16)
    const hint4l_env: rules.LmhSettings = .{
        .nax_available = true,
        .q2_wide_nax = true,
        .q2_wide_nax_smallm = true,
        .q2_wide_nax_m128_bn64 = true,
        .q2_pass2_greedy_k = 16,
    };
    try std.testing.expectEqual(rules.Q2Pass1Route.simt_tm1, rules.resolveQ2Pass1Plan(1, 2048, 248320, null, hint4l_env).?.route);
    try std.testing.expectEqual(rules.Q2Pass1Route.simt_tm8, rules.resolveQ2Pass1Plan(3, 2048, 248320, null, hint4l_env).?.route);
    const p_m8 = rules.resolveQ2Pass1Plan(8, 2048, 248320, null, hint4l_env).?;
    try std.testing.expectEqual(rules.Q2Pass1Route.nax_smallm_bn64, p_m8.route);
    try std.testing.expectEqual(@as(u32, 64), p_m8.bn);
    try std.testing.expectEqual(@as(u32, 4), p_m8.top_k_p1);
    const p_m32 = rules.resolveQ2Pass1Plan(32, 2048, 248320, null, hint4l_env).?;
    try std.testing.expectEqual(rules.Q2Pass1Route.nax_bn128, p_m32.route);
    try std.testing.expectEqual(@as(u32, 128), p_m32.bn);
    const p_m96 = rules.resolveQ2Pass1Plan(96, 2048, 248320, null, hint4l_env).?;
    try std.testing.expectEqual(rules.Q2Pass1Route.nax_m128_bn64, p_m96.route);
    try std.testing.expectEqual(@as(u32, 64), p_m96.bn);

    // Shipped qwen4_hint8.env (WIDE_NAX=1 only -> M=2..16 takes simt_tm8, M=17..1024 takes nax_bn128)
    const hint8_env: rules.LmhSettings = .{ .nax_available = true, .q2_wide_nax = true };
    try std.testing.expectEqual(rules.Q2Pass1Route.simt_tm8, rules.resolveQ2Pass1Plan(8, 2048, 248320, null, hint8_env).?.route);
    try std.testing.expectEqual(rules.Q2Pass1Route.nax_bn128, rules.resolveQ2Pass1Plan(128, 2048, 248320, null, hint8_env).?.route);

    // DeepSeek V4.1 (ds41_hint8: K=5120 > 2048, V=129280, default settings -> simt_tm1/tm8 with sum64_tg=false)
    const p_ds1 = rules.resolveQ2Pass1Plan(1, 5120, 129280, null, .{}).?;
    try std.testing.expectEqual(rules.Q2Pass1Route.simt_tm1, p_ds1.route);
    try std.testing.expect(!p_ds1.sum64_tg);
    const p_ds8 = rules.resolveQ2Pass1Plan(8, 5120, 129280, null, .{}).?;
    try std.testing.expectEqual(rules.Q2Pass1Route.simt_tm8, p_ds8.route);
    try std.testing.expect(!p_ds8.sum64_tg);

    // Fallbacks: top_k_p1=17 -> SIMT; small vocab (num_tgs<8) -> top_k_p1=32 -> SIMT; !nax_available -> simt_tm8
    try std.testing.expectEqual(rules.Q2Pass1Route.simt_tm8, rules.resolveQ2Pass1Plan(8, 2048, 248320, 17, hint4l_env).?.route);
    const p_smallv = rules.resolveQ2Pass1Plan(8, 2048, 256, null, hint4l_env).?;
    try std.testing.expectEqual(@as(u32, 32), p_smallv.top_k_p1);
    try std.testing.expectEqual(rules.Q2Pass1Route.simt_tm8, p_smallv.route);
    try std.testing.expectEqual(rules.Q2Pass1Route.simt_tm8, rules.resolveQ2Pass1Plan(32, 2048, 248320, 4, .{ .nax_available = false, .q2_wide_nax = true }).?.route);

    // S17: rerank_k=16 only for greedy (!need_lse && !return_topk) when q2_pass2_greedy_k==16
    try std.testing.expectEqual(@as(u8, 16), rules.resolveQ2Pass2RerankK(false, false, hint4l_env));
    try std.testing.expectEqual(@as(u8, 32), rules.resolveQ2Pass2RerankK(false, true, hint4l_env));
    try std.testing.expectEqual(@as(u8, 32), rules.resolveQ2Pass2RerankK(true, false, hint4l_env));
    try std.testing.expectEqual(@as(u8, 32), rules.resolveQ2Pass2RerankK(false, false, hint8_env));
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

test "f5b-refusal: 4. Scoped-env single-owner loadLmhSettings and loadGemvFastEnv" {
    const alloc = std.testing.allocator;
    var e_wn = try ScopedEnv.save(alloc, "TNX_Q2_WIDE_NAX");
    defer e_wn.restore();
    var e_sm = try ScopedEnv.save(alloc, "TNX_Q2_WIDE_NAX_SMALLM");
    defer e_sm.restore();
    var e_m128 = try ScopedEnv.save(alloc, "TNX_Q2_WIDE_NAX_M128_BN64");
    defer e_m128.restore();
    var e_gk = try ScopedEnv.save(alloc, "TNX_Q2_PASS2_GREEDY_K");
    defer e_gk.restore();
    var e_gf = try ScopedEnv.save(alloc, "TNX_H8_GEMV_FAST");
    defer {
        e_gf.restore();
        rules.resetEnvCacheForTest();
    }

    _ = unsetenv("TNX_Q2_WIDE_NAX");
    _ = unsetenv("TNX_Q2_WIDE_NAX_SMALLM");
    _ = unsetenv("TNX_Q2_WIDE_NAX_M128_BN64");
    _ = unsetenv("TNX_Q2_PASS2_GREEDY_K");
    _ = unsetenv("TNX_H8_GEMV_FAST");
    rules.resetEnvCacheForTest();

    const def_s = rules.loadLmhSettings(true);
    try std.testing.expect(def_s.nax_available);
    try std.testing.expect(!def_s.q2_wide_nax);
    try std.testing.expect(!def_s.q2_wide_nax_smallm);
    try std.testing.expect(!def_s.q2_wide_nax_m128_bn64);
    try std.testing.expectEqual(@as(u8, 32), def_s.q2_pass2_greedy_k);
    try std.testing.expectEqual(@as(u8, 0), rules.loadGemvFastEnv());

    // Mutate env WITHOUT resetting cache -> atomic cache serves previous values (0 getenv calls per encode)
    _ = setenv("TNX_Q2_WIDE_NAX", "1", 1);
    _ = setenv("TNX_H8_GEMV_FAST", "4", 1);
    try std.testing.expect(!rules.loadLmhSettings(true).q2_wide_nax);
    try std.testing.expectEqual(@as(u8, 0), rules.loadGemvFastEnv());

    _ = setenv("TNX_Q2_WIDE_NAX_SMALLM", "1", 1);
    _ = setenv("TNX_Q2_WIDE_NAX_M128_BN64", "true", 1);
    _ = setenv("TNX_Q2_PASS2_GREEDY_K", "16", 1);
    rules.resetEnvCacheForTest();

    const set_s = rules.loadLmhSettings(false);
    try std.testing.expect(!set_s.nax_available);
    try std.testing.expect(set_s.q2_wide_nax);
    try std.testing.expect(set_s.q2_wide_nax_smallm);
    try std.testing.expect(set_s.q2_wide_nax_m128_bn64);
    try std.testing.expectEqual(@as(u8, 16), set_s.q2_pass2_greedy_k);
    try std.testing.expectEqual(@as(u8, 4), rules.loadGemvFastEnv());
}
