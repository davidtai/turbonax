// SPDX-License-Identifier: Apache-2.0
//! Host refusal-parity suite for Package C (`turbonax_gemm_gather`).
//!
//! Enforces that v1's refusal specification is the contract for every ported Package C kernel:
//! imports the shared `groups/common/refusal_grid.zig` checker and calls the real host-only
//! refusal predicates shared directly with v1's live launchers (`src/{narrow,mlx_gemm,
//! gather}/refusal.zig`) plus the written header-comment specification for `decoded_gather`
//! (`src/decoded_gather/refusal.zig`, where v1 has no runtime launcher) against v2's
//! `op_contract.validate()` over identical boundary shapes (at, just under, and just over
//! every limit).
//!
//! Deliberate differences between v1 and v2 are permitted only as explicit named entries in
//! `refusal_grid.AllowedDiff` with an exact `(v1_ok, v2_ok)` direction and justification.

const std = @import("std");
const qs = @import("quicksilver");
const gg = @import("turbonax_gemm_gather");
const refusal_grid = @import("refusal_grid");
const v1_narrow = @import("v1_narrow_refusal");
const v1_mlx_gemm = @import("v1_mlx_gemm_refusal");
const v1_decoded_gather = @import("v1_decoded_gather_refusal");
const v1_gather = @import("v1_gather_refusal");

const op_contract = qs.op_contract;
const DType = op_contract.DType;
const common = gg.common;
const narrow = gg.narrow;
const mlx_gemm = gg.mlx_gemm;
const decoded_gather = gg.decoded_gather;
const gather_qmm = gg.gather_qmm;

const AllowedDiff = refusal_grid.AllowedDiff;
const GridOutcome = refusal_grid.GridOutcome;
const checkRefusalGrid = refusal_grid.checkRefusalGrid;

fn toNarrowDType(dt: DType) v1_narrow.DType {
    return switch (dt) {
        .bfloat16 => .bfloat16,
        .float16 => .float16,
        .float32 => .float32,
        else => .other,
    };
}

fn toMlxGemmDType(dt: DType) v1_mlx_gemm.DType {
    return switch (dt) {
        .bfloat16 => .bfloat16,
        .float16 => .float16,
        .float32 => .float32,
        else => .other,
    };
}

fn toDecodedGatherDType(dt: DType) v1_decoded_gather.DType {
    return switch (dt) {
        .bfloat16 => .bfloat16,
        .float16 => .float16,
        else => .other,
    };
}

fn toGatherDType(dt: DType) v1_gather.DType {
    return switch (dt) {
        .bfloat16 => .bfloat16,
        .float16 => .float16,
        .float32 => .float32,
        .uint8 => .uint8,
        .uint32 => .uint32,
        else => .other,
    };
}

// ── Test 1: NarrowGemmN32 boundary refusal parity ──

test "refusal-parity: NarrowGemmN32 boundary grid matches v1 (named diffs only)" {
    const Case = struct {
        name: []const u8,
        x_dt: DType = .bfloat16,
        w_dt: DType = .bfloat16,
        out_dt: DType = .bfloat16,
        l: usize = 16,
        k: usize = 256,
        w0: usize = 32,
        w1: usize = 256,
        x_off: usize = 0,
    };
    const grid = [_]Case{
        .{ .name = "narrow_l0", .l = 0 },
        .{ .name = "narrow_l1", .l = 1 },
        .{ .name = "narrow_l2", .l = 2 },
        .{ .name = "narrow_k0", .k = 0, .w1 = 0 },
        .{ .name = "narrow_k255", .k = 255, .w1 = 255 },
        .{ .name = "narrow_k256", .k = 256, .w1 = 256 },
        .{ .name = "narrow_k257", .k = 257, .w1 = 257 },
        .{ .name = "narrow_w31", .w0 = 31 },
        .{ .name = "narrow_w32", .w0 = 32 },
        .{ .name = "narrow_w33", .w0 = 33 },
        .{ .name = "narrow_k_mismatch", .k = 256, .w1 = 512 },
        .{ .name = "narrow_out_f16", .out_dt = .float16 },
        .{ .name = "narrow_out_f32", .out_dt = .float32 },
        .{ .name = "narrow_out_i8", .out_dt = .int8 },
        .{ .name = "narrow_x_f16", .x_dt = .float16 },
        .{ .name = "narrow_x_misaligned", .x_off = 2 },
    };

    var outcomes: [grid.len]GridOutcome = undefined;
    for (grid, 0..) |c, i| {
        const xs = [_]c_int{ @intCast(c.l), @intCast(c.k) };
        const ws = [_]c_int{ @intCast(c.w0), @intCast(c.w1) };
        const v1_ok = v1_narrow.gemmN32Accepts(
            toNarrowDType(c.x_dt),
            toNarrowDType(c.w_dt),
            toNarrowDType(c.out_dt),
            &xs,
            &ws,
        );
        const facts: op_contract.Facts(narrow.NarrowArg) = .init(.{
            .x = common.makeFakeFactsAt(&.{ c.l, c.k }, c.x_dt, 1, c.x_off),
            .w = common.makeFakeFactsAt(&.{ c.w0, c.w1 }, c.w_dt, 2, 0),
            .y = common.makeFakeFactsAt(&.{ c.l, 32 }, c.out_dt, 3, 0),
        });
        const v2_ok = if (op_contract.validate(&narrow.NARROW_N32_CONTRACT, .metal, &facts, {})) |_| true else |_| false;
        outcomes[i] = .{ .name = c.name, .v1_ok = v1_ok, .v2_ok = v2_ok };
    }

    const allowed = [_]AllowedDiff{
        .{
            .name = "narrow_k0",
            .v1_ok = true,
            .v2_ok = false,
            .reason = "v1 only checks @rem(K, 256) == 0 without K > 0; v2 refuses zero-extent K via checkedPosDimU32",
        },
        .{
            .name = "narrow_x_misaligned",
            .v1_ok = true,
            .v2_ok = false,
            .reason = "v2 enforces 16-byte alignment for vector loads on x",
        },
    };
    try checkRefusalGrid(&outcomes, &allowed);
}

// ── Test 2: MlxGemmNt boundary refusal parity ──

test "refusal-parity: MlxGemmNt boundary grid matches v1 (named diffs only)" {
    const Case = struct {
        name: []const u8,
        a_dt: DType = .bfloat16,
        b_dt: DType = .bfloat16,
        m: usize = 64,
        n: usize = 128,
        k_a: usize = 256,
        k_b: usize = 256,
        y_off: usize = 0,
    };
    const grid = [_]Case{
        .{ .name = "mlx_m0", .m = 0 },
        .{ .name = "mlx_m1", .m = 1 },
        .{ .name = "mlx_n0", .n = 0 },
        .{ .name = "mlx_n1", .n = 1 },
        .{ .name = "mlx_k0", .k_a = 0, .k_b = 0 },
        .{ .name = "mlx_k1", .k_a = 1, .k_b = 1 },
        .{ .name = "mlx_k_mismatch", .k_a = 64, .k_b = 32 },
        .{ .name = "mlx_a_f16_b_f32", .a_dt = .float16, .b_dt = .float32 },
        .{ .name = "mlx_a_u8", .a_dt = .uint8 },
        .{ .name = "mlx_y_misaligned", .y_off = 2 },
    };

    var outcomes: [grid.len]GridOutcome = undefined;
    for (grid, 0..) |c, i| {
        const as_ = [_]c_int{ @intCast(c.m), @intCast(c.k_a) };
        const bs = [_]c_int{ @intCast(c.n), @intCast(c.k_b) };
        const v1_ok = v1_mlx_gemm.shapeOfDims(
            toMlxGemmDType(c.a_dt),
            toMlxGemmDType(c.b_dt),
            &as_,
            &bs,
        ) != null;
        const facts: op_contract.Facts(mlx_gemm.MlxGemmArg) = .init(.{
            .a = common.makeFakeFactsAt(&.{ c.m, c.k_a }, c.a_dt, 1, 0),
            .b = common.makeFakeFactsAt(&.{ c.n, c.k_b }, c.b_dt, 2, 0),
            .y = common.makeFakeFactsAt(&.{ c.m, c.n }, .float32, 3, c.y_off),
        });
        const cp: mlx_gemm.MlxGemmCheckParams = .{ .mma_dtype = .float32, .out_round = .float32, .blocked = false };
        const v2_ok = if (op_contract.validate(&mlx_gemm.MLX_GEMM_NT_CONTRACT, .metal, &facts, cp)) |_| true else |_| false;
        outcomes[i] = .{ .name = c.name, .v1_ok = v1_ok, .v2_ok = v2_ok };
    }

    const allowed = [_]AllowedDiff{
        .{
            .name = "mlx_y_misaligned",
            .v1_ok = true,
            .v2_ok = false,
            .reason = "v2 enforces 4-byte alignment on float32 output y",
        },
    };
    try checkRefusalGrid(&outcomes, &allowed);
}

// ── Test 3: DecodedGather Plain & Gu boundary parity against written header-comment spec ──

test "refusal-parity: DecodedGather plain & gu boundary grid matches written spec" {
    const Case = struct {
        name: []const u8,
        is_gu: bool,
        dt: DType = .bfloat16,
        pairs: usize = 64,
        k: usize = 128,
        n: usize = 128,
        e: usize = 4,
    };
    const grid = [_]Case{
        .{ .name = "dg_plain_p63", .is_gu = false, .pairs = 63 },
        .{ .name = "dg_plain_p64", .is_gu = false, .pairs = 64 },
        .{ .name = "dg_plain_p65", .is_gu = false, .pairs = 65 },
        .{ .name = "dg_plain_k63", .is_gu = false, .k = 63 },
        .{ .name = "dg_plain_k64", .is_gu = false, .k = 64 },
        .{ .name = "dg_plain_n64", .is_gu = false, .n = 64 },
        .{ .name = "dg_plain_n127", .is_gu = false, .n = 127 },
        .{ .name = "dg_plain_n128", .is_gu = false, .n = 128 },
        .{ .name = "dg_plain_e0", .is_gu = false, .e = 0 },
        .{ .name = "dg_plain_f32", .is_gu = false, .dt = .float32 },
        .{ .name = "dg_gu_p63", .is_gu = true, .pairs = 63 },
        .{ .name = "dg_gu_p64", .is_gu = true, .pairs = 64 },
        .{ .name = "dg_gu_n63", .is_gu = true, .n = 63 },
        .{ .name = "dg_gu_n64", .is_gu = true, .n = 64 },
        .{ .name = "dg_gu_k63", .is_gu = true, .k = 63 },
    };

    var outcomes: [grid.len]GridOutcome = undefined;
    for (grid, 0..) |c, i| {
        const v1_ok = v1_decoded_gather.accepts(
            toDecodedGatherDType(c.dt),
            @intCast(c.pairs),
            @intCast(c.k),
            @intCast(c.n),
            @intCast(c.e),
            c.is_gu,
        );
        const v2_ok = if (!c.is_gu) blk: {
            const facts: op_contract.Facts(decoded_gather.PlainArg) = .init(.{
                .x = common.makeFakeFactsAt(&.{ c.pairs, c.k }, c.dt, 1, 0),
                .w = common.makeFakeFactsAt(&.{ c.e, c.n, c.k * 2 }, .uint8, 2, 0),
                .offs = common.makeFakeFactsAt(&.{c.e + 1}, .int32, 3, 0),
                .tiles = common.makeFakeFactsAt(&.{c.e + 1}, .int32, 4, 0),
                .out = common.makeFakeFactsAt(&.{ c.pairs, c.n }, c.dt, 5, 0),
            });
            break :blk if (op_contract.validate(&decoded_gather.DECODED_PLAIN_CONTRACT, .metal, &facts, {})) |_| true else |_| false;
        } else blk: {
            const facts: op_contract.Facts(decoded_gather.GuArg) = .init(.{
                .x = common.makeFakeFactsAt(&.{ c.pairs, c.k }, c.dt, 1, 0),
                .wg = common.makeFakeFactsAt(&.{ c.e, c.n, c.k * 2 }, .uint8, 2, 0),
                .wu = common.makeFakeFactsAt(&.{ c.e, c.n, c.k * 2 }, .uint8, 3, 0),
                .offs = common.makeFakeFactsAt(&.{c.e + 1}, .int32, 4, 0),
                .tiles = common.makeFakeFactsAt(&.{c.e + 1}, .int32, 5, 0),
                .wts = common.makeFakeFactsAt(&.{c.pairs}, .float32, 6, 0),
                .lim = common.makeFakeFactsAt(&.{1}, .float32, 7, 0),
                .out = common.makeFakeFactsAt(&.{ c.pairs, c.n }, c.dt, 8, 0),
            });
            break :blk if (op_contract.validate(&decoded_gather.DECODED_GU_CONTRACT, .metal, &facts, {})) |_| true else |_| false;
        };
        outcomes[i] = .{ .name = c.name, .v1_ok = v1_ok, .v2_ok = v2_ok };
    }

    try checkRefusalGrid(&outcomes, &.{});
}

// ── Test 4: GatherQmm SegDb plain (non-prompt, prompt, rmap, affine bits, scales/wcols) ──

test "refusal-parity: GatherQmm SegDb plain (non-prompt & prompt) boundary grid matches v1" {
    const Case = struct {
        name: []const u8,
        x_rows: ?usize = null, // null => m (unmapped); non-null => rmap path
        rmap_len: ?usize = null, // null => m when x_rows != null
        m: usize = 64,
        e: usize = 8,
        n: usize = 128,
        k: usize = 128,
        bits: u32 = 4,
        group: u32 = 16,
        mx: bool = true,
        prompt: bool = false,
        w_cols_override: ?usize = null,
        sc_groups_override: ?usize = null,
        x_off: usize = 0,
    };
    const grid = [_]Case{
        // Non-prompt row-block floor (`M >= 16 && M / E >= 4`, v1 `src/gather/refusal.zig`)
        .{ .name = "plain_np_m12_e2", .m = 12, .e = 2, .prompt = false },
        .{ .name = "plain_np_m15_e1", .m = 15, .e = 1, .prompt = false },
        .{ .name = "plain_np_m16_e4", .m = 16, .e = 4, .prompt = false },
        .{ .name = "plain_np_m16_e5", .m = 16, .e = 5, .prompt = false },
        .{ .name = "plain_np_m20_e8", .m = 20, .e = 8, .prompt = false },
        .{ .name = "plain_np_m31_e8", .m = 31, .e = 8, .prompt = false },
        .{ .name = "plain_np_m32_e8", .m = 32, .e = 8, .prompt = false },
        // Prompt mode: M/E < 4 accepted by both; M < 16 is a caller speed choice in v2
        .{ .name = "plain_pr_m12_e2", .m = 12, .e = 2, .prompt = true },
        .{ .name = "plain_pr_m15_e1", .m = 15, .e = 1, .prompt = true },
        .{ .name = "plain_pr_m16_e8", .m = 16, .e = 8, .prompt = true },
        .{ .name = "plain_pr_m20_e8", .m = 20, .e = 8, .prompt = true },
        // Row-map path: length match & u32 x_rows*K < 2^32 - 1 guard (one under & at limit)
        .{ .name = "plain_rmap_ok", .x_rows = 32, .m = 64, .e = 8, .prompt = false },
        .{ .name = "plain_rmap_len_mismatch", .x_rows = 32, .rmap_len = 63, .m = 64, .e = 8, .prompt = false },
        .{ .name = "plain_rmap_u32_under", .x_rows = 33_554_431, .m = 64, .e = 8, .k = 128, .prompt = false },
        .{ .name = "plain_rmap_u32_limit", .x_rows = 33_554_432, .m = 64, .e = 8, .k = 128, .prompt = false },
        // Expert & dimension boundaries
        .{ .name = "plain_e0", .m = 64, .e = 0 },
        .{ .name = "plain_e2048", .m = 8192, .e = 2048 },
        .{ .name = "plain_e2049", .m = 8196, .e = 2049 },
        .{ .name = "plain_k31", .k = 31 },
        .{ .name = "plain_k32", .k = 32 },
        .{ .name = "plain_n31", .n = 31 },
        .{ .name = "plain_n32", .n = 32 },
        // Format, affine bits 2/3/4/8, K % group, w_cols*32 == K*bits, and scales shape boundaries
        .{ .name = "plain_mxfp4_g32", .bits = 4, .group = 32, .mx = true },
        .{ .name = "plain_mx_bad_g64", .bits = 4, .group = 64, .mx = true },
        .{ .name = "plain_affine2_g64", .bits = 2, .group = 64, .mx = false },
        .{ .name = "plain_affine3_g64", .bits = 3, .group = 64, .mx = false },
        .{ .name = "plain_affine4_g64", .bits = 4, .group = 64, .mx = false },
        .{ .name = "plain_affine8_g128", .bits = 8, .group = 128, .mx = false },
        .{ .name = "plain_affine_bad_bits5", .bits = 5, .group = 32, .mx = false },
        .{ .name = "plain_affine_bad_g16", .bits = 4, .group = 16, .mx = false },
        .{ .name = "plain_k_not_mult_group", .k = 96, .bits = 4, .group = 64, .mx = false },
        .{ .name = "plain_wcols_mismatch", .bits = 4, .group = 32, .mx = true, .w_cols_override = 15 },
        .{ .name = "plain_scales_shape_mismatch", .bits = 4, .group = 16, .mx = true, .sc_groups_override = 7 },
        // Alignment stricter in v2
        .{ .name = "plain_x_misaligned", .x_off = 2 },
    };

    var outcomes: [grid.len]GridOutcome = undefined;
    for (grid, 0..) |c, i| {
        const x_rows = c.x_rows orelse c.m;
        const has_rmap = c.x_rows != null;
        const rmap_len = c.rmap_len orelse c.m;
        const w_cols: usize = c.w_cols_override orelse ((c.k * c.bits) / 32);
        const sc_dt: DType = if (c.mx) .uint8 else .bfloat16;
        const n_groups: usize = c.sc_groups_override orelse (if (c.group > 0) c.k / c.group else 1);
        const x_shape = [_]c_int{ @intCast(x_rows), 1, @intCast(c.k) };
        const w_shape = [_]c_int{ @intCast(c.e), @intCast(c.n), @intCast(w_cols) };
        const sc_shape = [_]c_int{ @intCast(c.e), @intCast(c.n), @intCast(n_groups) };
        const idx_shape = [_]c_int{@intCast(c.m)};
        const rmap_shape = [_]c_int{@intCast(rmap_len)};
        const rmap_meta: ?v1_gather.ArrayMeta = if (has_rmap) .{ .dt = .uint32, .shape = &rmap_shape } else null;
        const v1_ok = v1_gather.supportedDims(
            .{ .dt = .bfloat16, .shape = &x_shape },
            .{ .dt = .uint32, .shape = &w_shape },
            .{ .dt = toGatherDType(sc_dt), .shape = &sc_shape },
            if (c.mx) .{ .present = false } else .{ .dt = .bfloat16, .shape = &sc_shape },
            .{ .dt = .uint32, .shape = &idx_shape },
            c.bits,
            c.group,
            c.mx,
            rmap_meta,
            c.prompt,
        );
        const max_t: usize = if (c.m > 0 and c.e > 0) gather_qmm.maxTilesFor(@intCast(c.m), @intCast(c.e), 32) else 16;
        const facts: op_contract.Facts(gather_qmm.GatherPlainArg) = .init(.{
            .x = common.makeFakeFactsAt(&.{ x_rows, 1, c.k }, .bfloat16, 1, c.x_off),
            .w = common.makeFakeFactsAt(&.{ c.e, c.n, w_cols }, .uint32, 2, 0),
            .scales = common.makeFakeFactsAt(&.{ c.e, c.n, n_groups }, sc_dt, 3, 0),
            .biases = if (c.mx) null else common.makeFakeFactsAt(&.{ c.e, c.n, n_groups }, .bfloat16, 4, 0),
            .tiles = common.makeFakeFactsAt(&.{max_t * 4}, .uint32, 5, 0),
            .tile_count = common.makeFakeFactsAt(&.{1}, .uint32, 6, 0),
            .rmap = if (has_rmap) common.makeFakeFactsAt(&.{rmap_len}, .uint32, 8, 0) else null,
            .y = common.makeFakeFactsAt(&.{ c.m, 1, c.n }, .bfloat16, 7, 0),
        });
        const v2_ok = if (op_contract.validate(&gather_qmm.GATHER_PLAIN_CONTRACT, .metal, &facts, .{
            .format = .{ .bits = c.bits, .group = c.group, .mx = c.mx },
            .prompt = c.prompt,
        })) |_| true else |_| false;
        outcomes[i] = .{ .name = c.name, .v1_ok = v1_ok, .v2_ok = v2_ok };
    }

    const allowed = [_]AllowedDiff{
        .{
            .name = "plain_pr_m12_e2",
            .v1_ok = false,
            .v2_ok = true,
            .reason = "prompt path M < 16 is a speed floor owned by the caller (no MTP verify bit-exactness constraint)",
        },
        .{
            .name = "plain_pr_m15_e1",
            .v1_ok = false,
            .v2_ok = true,
            .reason = "prompt path M < 16 is a speed floor owned by the caller (no MTP verify bit-exactness constraint)",
        },
        .{
            .name = "plain_x_misaligned",
            .v1_ok = true,
            .v2_ok = false,
            .reason = "v2 enforces 16-byte alignment for vector loads on x",
        },
    };
    try checkRefusalGrid(&outcomes, &allowed);
}

// ── Test 5: GatherQmm SegDb paired SwiGLU (separate & fused), Routed, and Staged parity ──

test "refusal-parity: GatherQmm SegDb paired SwiGLU, Routed & Staged boundary grids match v1" {
    // Part A1: SegDb paired SwiGLU separate-bank non-prompt (`sortedGateUpAll`: epi_mode 0/1 + sigtab)
    const SwigluSepCase = struct {
        name: []const u8,
        m: usize = 64,
        e: usize = 8,
        n: usize = 128,
        up_n: ?usize = null,
        k: usize = 128,
        epi_mode: u32 = 0,
        limit_u32: u32 = 0,
        sigtab_len: usize = 65536,
        sigtab_dt: DType = .bfloat16,
        has_esc: bool = false,
        row_wt_len: ?usize = null,
    };
    const swiglu_sep_grid = [_]SwigluSepCase{
        .{ .name = "pair_np_m12_e2", .m = 12, .e = 2 },
        .{ .name = "pair_np_m15_e1", .m = 15, .e = 1 },
        .{ .name = "pair_np_m16_e4", .m = 16, .e = 4 },
        .{ .name = "pair_np_m20_e8", .m = 20, .e = 8 },
        .{ .name = "pair_np_m32_e8", .m = 32, .e = 8 },
        .{ .name = "pair_esc_e7", .m = 28, .e = 7, .has_esc = true },
        .{ .name = "pair_esc_e8", .m = 32, .e = 8, .has_esc = true },
        .{ .name = "pair_swiglu_epi1_ok", .epi_mode = 1, .limit_u32 = 7 },
        .{ .name = "pair_sigtab_65535", .sigtab_len = 65535 },
        .{ .name = "pair_sigtab_f32", .sigtab_dt = .float32 },
        .{ .name = "pair_up_bank_mismatch", .up_n = 64 },
        .{ .name = "pair_row_wt_ok", .row_wt_len = 64 },
        .{ .name = "pair_row_wt_m_minus_1", .row_wt_len = 63 },
    };

    var swiglu_sep_outcomes: [swiglu_sep_grid.len]GridOutcome = undefined;
    for (swiglu_sep_grid, 0..) |c, i| {
        const up_n = c.up_n orelse c.n;
        const w_cols: usize = (c.k * 4) / 32;
        const x_shape = [_]c_int{ @intCast(c.m), 1, @intCast(c.k) };
        const w_shape = [_]c_int{ @intCast(c.e), @intCast(c.n), @intCast(w_cols) };
        const up_w_shape = [_]c_int{ @intCast(c.e), @intCast(up_n), @intCast(w_cols) };
        const sc_shape = [_]c_int{ @intCast(c.e), @intCast(c.n), @intCast(c.k / 16) };
        const up_sc_shape = [_]c_int{ @intCast(c.e), @intCast(up_n), @intCast(c.k / 16) };
        const idx_shape = [_]c_int{@intCast(c.m)};
        const esc_shape = [_]c_int{@intCast(c.e)};
        const st_shape = [_]c_int{@intCast(c.sigtab_len)};
        const wt_shape = [_]c_int{@intCast(c.row_wt_len orelse 0)};
        const gate_esc: ?v1_gather.ArrayMeta = if (c.has_esc) .{ .dt = .bfloat16, .shape = &esc_shape } else null;
        const row_wt_meta: ?v1_gather.ArrayMeta = if (c.row_wt_len != null) .{ .dt = .float32, .shape = &wt_shape } else null;

        const g_ok = v1_gather.supportedDims(
            .{ .dt = .bfloat16, .shape = &x_shape },
            .{ .dt = .uint32, .shape = &w_shape },
            .{ .dt = .uint8, .shape = &sc_shape },
            .{ .present = false },
            .{ .dt = .uint32, .shape = &idx_shape },
            4,
            16,
            true,
            null,
            false,
        );
        const u_ok = v1_gather.supportedDims(
            .{ .dt = .bfloat16, .shape = &x_shape },
            .{ .dt = .uint32, .shape = &up_w_shape },
            .{ .dt = .uint8, .shape = &up_sc_shape },
            .{ .present = false },
            .{ .dt = .uint32, .shape = &idx_shape },
            4,
            16,
            true,
            null,
            false,
        );
        const v1_ok = g_ok and u_ok and
            v1_gather.pairedBankMatchOk(&w_shape, &up_w_shape) and
            v1_gather.sigtabFits(.{ .dt = toGatherDType(c.sigtab_dt), .shape = &st_shape }) and
            v1_gather.expertScalesFitDims(gate_esc, null, @intCast(c.e), .bfloat16) and
            v1_gather.validWtDims(row_wt_meta, @intCast(c.m));

        const max_t: usize = gather_qmm.maxTilesFor(@intCast(c.m), @intCast(c.e), 32);
        const facts: op_contract.Facts(gather_qmm.GatherPairedArg) = .init(.{
            .x = common.makeFakeFactsAt(&.{ c.m, 1, c.k }, .bfloat16, 1, 0),
            .w = common.makeFakeFactsAt(&.{ c.e, c.n, w_cols }, .uint32, 2, 0),
            .scales = common.makeFakeFactsAt(&.{ c.e, c.n, c.k / 16 }, .uint8, 3, 0),
            .biases = null,
            .up_w = common.makeFakeFactsAt(&.{ c.e, up_n, w_cols }, .uint32, 4, 0),
            .up_scales = common.makeFakeFactsAt(&.{ c.e, up_n, c.k / 16 }, .uint8, 5, 0),
            .up_biases = null,
            .tiles = common.makeFakeFactsAt(&.{max_t * 4}, .uint32, 6, 0),
            .tile_count = common.makeFakeFactsAt(&.{1}, .uint32, 7, 0),
            .rmap = null,
            .sigtab = common.makeFakeFactsAt(&.{c.sigtab_len}, c.sigtab_dt, 11, 0),
            .gsc = if (c.has_esc) common.makeFakeFactsAt(&.{c.e}, .bfloat16, 8, 0) else null,
            .usc = null,
            .rw = null,
            .row_wt = if (c.row_wt_len) |wl| common.makeFakeFactsAt(&.{wl}, .float32, 12, 0) else null,
            .y = common.makeFakeFactsAt(&.{ c.m, 1, c.n }, .bfloat16, 10, 0),
        });
        const v2_ok = if (op_contract.validate(&gather_qmm.GATHER_PAIRED_CONTRACT, .metal, &facts, .{
            .format = .{ .bits = 4, .group = 16, .mx = true },
            .fused_bank = false,
            .epi_mode = c.epi_mode,
            .limit_u32 = c.limit_u32,
            .prompt = false,
        })) |_| true else |_| false;
        swiglu_sep_outcomes[i] = .{ .name = c.name, .v1_ok = v1_ok, .v2_ok = v2_ok };
    }

    const swiglu_sep_allowed = [_]AllowedDiff{
        .{
            .name = "pair_esc_e7",
            .v1_ok = false,
            .v2_ok = true,
            .reason = "v1 ExpertScales E >= 8 floor is an MLX constant-memory binding quirk; v2 binds device buffers at any E >= 1",
        },
    };
    try checkRefusalGrid(&swiglu_sep_outcomes, &swiglu_sep_allowed);

    // Part A2: SegDb paired SwiGLU fused-bank prompt (`sortedGateUpFusedWithWt`: epi_mode 0 + sigtab)
    const SwigluFusedCase = struct {
        name: []const u8,
        m: usize = 64,
        e: usize = 8,
        n: usize = 64,
        k: usize = 128,
        sigtab_len: usize = 65536,
        row_wt_len: ?usize = null,
    };
    const swiglu_fused_grid = [_]SwigluFusedCase{
        .{ .name = "pair_fused_pr_m12_e2", .m = 12, .e = 2 },
        .{ .name = "pair_fused_pr_m20_e8", .m = 20, .e = 8 },
        .{ .name = "pair_fused_wn32", .n = 16 },
        .{ .name = "pair_fused_wn64", .n = 32 },
        .{ .name = "pair_fused_sigtab_65535", .sigtab_len = 65535 },
        .{ .name = "pair_fused_row_wt_m_minus_1", .row_wt_len = 63 },
    };

    var swiglu_fused_outcomes: [swiglu_fused_grid.len]GridOutcome = undefined;
    for (swiglu_fused_grid, 0..) |c, i| {
        const w_n = c.n * 2;
        const w_cols: usize = (c.k * 4) / 32;
        const x_shape = [_]c_int{ @intCast(c.m), 1, @intCast(c.k) };
        const w_shape = [_]c_int{ @intCast(c.e), @intCast(w_n), @intCast(w_cols) };
        const sc_shape = [_]c_int{ @intCast(c.e), @intCast(w_n), @intCast(c.k / 16) };
        const idx_shape = [_]c_int{@intCast(c.m)};
        const st_shape = [_]c_int{@intCast(c.sigtab_len)};
        const wt_shape = [_]c_int{@intCast(c.row_wt_len orelse 0)};
        const row_wt_meta: ?v1_gather.ArrayMeta = if (c.row_wt_len != null) .{ .dt = .float32, .shape = &wt_shape } else null;

        const v1_ok = v1_gather.supportedDims(
            .{ .dt = .bfloat16, .shape = &x_shape },
            .{ .dt = .uint32, .shape = &w_shape },
            .{ .dt = .uint8, .shape = &sc_shape },
            .{ .present = false },
            .{ .dt = .uint32, .shape = &idx_shape },
            4,
            16,
            true,
            null,
            true,
        ) and
            v1_gather.sigtabFits(.{ .dt = .bfloat16, .shape = &st_shape }) and
            v1_gather.validWtDims(row_wt_meta, @intCast(c.m)) and
            v1_gather.fusedWidthOk(@intCast(w_n));

        const max_t: usize = gather_qmm.maxTilesFor(@intCast(c.m), @intCast(c.e), 32);
        const facts: op_contract.Facts(gather_qmm.GatherPairedArg) = .init(.{
            .x = common.makeFakeFactsAt(&.{ c.m, 1, c.k }, .bfloat16, 1, 0),
            .w = common.makeFakeFactsAt(&.{ c.e, w_n, w_cols }, .uint32, 2, 0),
            .scales = common.makeFakeFactsAt(&.{ c.e, w_n, c.k / 16 }, .uint8, 3, 0),
            .biases = null,
            .up_w = common.makeFakeFactsAt(&.{ c.e, w_n, w_cols }, .uint32, 4, 0),
            .up_scales = common.makeFakeFactsAt(&.{ c.e, w_n, c.k / 16 }, .uint8, 5, 0),
            .up_biases = null,
            .tiles = common.makeFakeFactsAt(&.{max_t * 4}, .uint32, 6, 0),
            .tile_count = common.makeFakeFactsAt(&.{1}, .uint32, 7, 0),
            .rmap = null,
            .sigtab = common.makeFakeFactsAt(&.{c.sigtab_len}, .bfloat16, 11, 0),
            .gsc = null,
            .usc = null,
            .rw = null,
            .row_wt = if (c.row_wt_len) |wl| common.makeFakeFactsAt(&.{wl}, .float32, 12, 0) else null,
            .y = common.makeFakeFactsAt(&.{ c.m, 1, c.n }, .bfloat16, 10, 0),
        });
        const v2_ok = if (op_contract.validate(&gather_qmm.GATHER_PAIRED_CONTRACT, .metal, &facts, .{
            .format = .{ .bits = 4, .group = 16, .mx = true },
            .fused_bank = true,
            .epi_mode = 0,
            .limit_u32 = 0,
            .prompt = true,
        })) |_| true else |_| false;
        swiglu_fused_outcomes[i] = .{ .name = c.name, .v1_ok = v1_ok, .v2_ok = v2_ok };
    }

    const swiglu_fused_allowed = [_]AllowedDiff{
        .{
            .name = "pair_fused_pr_m12_e2",
            .v1_ok = false,
            .v2_ok = true,
            .reason = "prompt path M < 16 is a speed floor owned by the caller",
        },
    };
    try checkRefusalGrid(&swiglu_fused_outcomes, &swiglu_fused_allowed);

    // Part A3: SegDb paired Routed fused-bank prompt (`routedFits`: epi_mode 2 + rw)
    const RoutedCase = struct {
        name: []const u8,
        m: usize = 64,
        e: usize = 8,
        n: usize = 64,
        k: usize = 128,
        has_esc: bool = false,
        rw_len: ?usize = null,
        rw_dt: DType = .float32,
    };
    const routed_grid = [_]RoutedCase{
        .{ .name = "routed_ok" },
        .{ .name = "routed_pr_m12_e2", .m = 12, .e = 2 },
        .{ .name = "routed_pr_m20_e8", .m = 20, .e = 8 },
        .{ .name = "routed_wn32", .n = 16 },
        .{ .name = "routed_esc_e7", .m = 28, .e = 7, .has_esc = true },
        .{ .name = "routed_esc_e8", .m = 32, .e = 8, .has_esc = true },
        .{ .name = "routed_rw_m_minus_1", .rw_len = 63 },
        .{ .name = "routed_rw_bf16", .rw_dt = .bfloat16 },
    };

    var routed_outcomes: [routed_grid.len]GridOutcome = undefined;
    for (routed_grid, 0..) |c, i| {
        const w_n = c.n * 2;
        const w_cols: usize = (c.k * 4) / 32;
        const rw_len = c.rw_len orelse c.m;
        const x_shape = [_]c_int{ @intCast(c.m), 1, @intCast(c.k) };
        const w_shape = [_]c_int{ @intCast(c.e), @intCast(w_n), @intCast(w_cols) };
        const sc_shape = [_]c_int{ @intCast(c.e), @intCast(w_n), @intCast(c.k / 16) };
        const idx_shape = [_]c_int{@intCast(c.m)};
        const esc_shape = [_]c_int{@intCast(c.e)};
        const rw_shape = [_]c_int{@intCast(rw_len)};
        const gate_esc: ?v1_gather.ArrayMeta = if (c.has_esc) .{ .dt = .bfloat16, .shape = &esc_shape } else null;
        const route_meta: v1_gather.ArrayMeta = .{ .dt = toGatherDType(c.rw_dt), .shape = &rw_shape };

        const v1_ok = v1_gather.supportedDims(
            .{ .dt = .bfloat16, .shape = &x_shape },
            .{ .dt = .uint32, .shape = &w_shape },
            .{ .dt = .uint8, .shape = &sc_shape },
            .{ .present = false },
            .{ .dt = .uint32, .shape = &idx_shape },
            4,
            16,
            true,
            null,
            true,
        ) and v1_gather.routedBankAndRouteDims(
            @intCast(w_n),
            @intCast(c.e),
            .bfloat16,
            gate_esc,
            null,
            route_meta,
            @intCast(c.m),
        ) == .ok;

        const max_t: usize = gather_qmm.maxTilesFor(@intCast(c.m), @intCast(c.e), 32);
        const facts: op_contract.Facts(gather_qmm.GatherPairedArg) = .init(.{
            .x = common.makeFakeFactsAt(&.{ c.m, 1, c.k }, .bfloat16, 1, 0),
            .w = common.makeFakeFactsAt(&.{ c.e, w_n, w_cols }, .uint32, 2, 0),
            .scales = common.makeFakeFactsAt(&.{ c.e, w_n, c.k / 16 }, .uint8, 3, 0),
            .biases = null,
            .up_w = common.makeFakeFactsAt(&.{ c.e, w_n, w_cols }, .uint32, 4, 0),
            .up_scales = common.makeFakeFactsAt(&.{ c.e, w_n, c.k / 16 }, .uint8, 5, 0),
            .up_biases = null,
            .tiles = common.makeFakeFactsAt(&.{max_t * 4}, .uint32, 6, 0),
            .tile_count = common.makeFakeFactsAt(&.{1}, .uint32, 7, 0),
            .rmap = null,
            .sigtab = null,
            .gsc = if (c.has_esc) common.makeFakeFactsAt(&.{c.e}, .bfloat16, 8, 0) else null,
            .usc = null,
            .rw = common.makeFakeFactsAt(&.{rw_len}, c.rw_dt, 9, 0),
            .row_wt = null,
            .y = common.makeFakeFactsAt(&.{ c.m, 1, c.n }, .bfloat16, 10, 0),
        });
        const v2_ok = if (op_contract.validate(&gather_qmm.GATHER_PAIRED_CONTRACT, .metal, &facts, .{
            .format = .{ .bits = 4, .group = 16, .mx = true },
            .fused_bank = true,
            .epi_mode = 2,
            .limit_u32 = 0,
            .prompt = true,
        })) |_| true else |_| false;
        routed_outcomes[i] = .{ .name = c.name, .v1_ok = v1_ok, .v2_ok = v2_ok };
    }

    const routed_allowed = [_]AllowedDiff{
        .{
            .name = "routed_pr_m12_e2",
            .v1_ok = false,
            .v2_ok = true,
            .reason = "prompt path M < 16 is a speed floor owned by the caller",
        },
        .{
            .name = "routed_esc_e7",
            .v1_ok = false,
            .v2_ok = true,
            .reason = "v1 ExpertScales E >= 8 floor is an MLX constant-memory binding quirk; v2 binds device buffers at any E >= 1",
        },
    };
    try checkRefusalGrid(&routed_outcomes, &routed_allowed);

    // Part B: Staged FP4 plain, scatter, and paired (always prompt-mode in v1)
    const StgCase = struct {
        name: []const u8,
        m: usize = 64,
        e: usize = 8,
        n: usize = 128,
        k: usize = 128,
        group: u32 = 32,
        mx: bool = true,
        scat_k: u32 = 0,
        paired: bool = false,
        has_esc: bool = false,
        rw_len: ?usize = null,
        rw_dt: DType = .float32,
        tile: gather_qmm.StagedTile = .{ .bm = 64, .wm = 4, .wn = 1, .gx = 32, .bn = 64, .bk = 64 },
    };
    const stg_grid = [_]StgCase{
        .{ .name = "stg_m12_e2", .m = 12, .e = 2 },
        .{ .name = "stg_m15_e1", .m = 15, .e = 1 },
        .{ .name = "stg_m16_e8", .m = 16, .e = 8 },
        .{ .name = "stg_k32", .k = 32 },
        .{ .name = "stg_k64", .k = 64 },
        .{ .name = "stg_n32", .n = 32 },
        .{ .name = "stg_n64", .n = 64 },
        .{ .name = "stg_affine_refused", .mx = false },
        .{ .name = "stg_wide_down_k32", .tile = gather_qmm.wide_down },
        .{ .name = "stg_scat_k1", .scat_k = 1 },
        .{ .name = "stg_scat_k8", .scat_k = 8 },
        .{ .name = "stg_scat_k9", .scat_k = 9 },
        .{ .name = "stg_scat_indivisible", .m = 65, .scat_k = 4 },
        .{ .name = "stg_pair_esc_e7", .m = 28, .e = 7, .paired = true, .has_esc = true },
        .{ .name = "stg_pair_esc_e8", .m = 32, .e = 8, .paired = true, .has_esc = true },
        .{ .name = "stg_pair_rw_m_minus_1", .paired = true, .rw_len = 63 },
        .{ .name = "stg_pair_rw_bf16", .paired = true, .rw_dt = .bfloat16 },
    };

    var stg_outcomes: [stg_grid.len]GridOutcome = undefined;
    for (stg_grid, 0..) |c, i| {
        const w_n: usize = if (c.paired) c.n * 2 else c.n;
        const rw_len = c.rw_len orelse c.m;
        const x_shape = [_]c_int{ @intCast(c.m), 1, @intCast(c.k) };
        const w_shape = [_]c_int{ @intCast(c.e), @intCast(w_n), @intCast(c.k / 8) };
        const sc_shape = [_]c_int{ @intCast(c.e), @intCast(w_n), @intCast(c.k / c.group) };
        const idx_shape = [_]c_int{@intCast(c.m)};
        const esc_shape = [_]c_int{@intCast(c.e)};
        const rw_shape = [_]c_int{@intCast(rw_len)};
        const gate_esc: ?v1_gather.ArrayMeta = if (c.has_esc) .{ .dt = .bfloat16, .shape = &esc_shape } else null;
        const route_meta: v1_gather.ArrayMeta = .{ .dt = toGatherDType(c.rw_dt), .shape = &rw_shape };
        const scat_meta: v1_gather.ArrayMeta = .{ .dt = .uint32, .shape = &idx_shape };

        const base_ok = v1_gather.supportedDims(
            .{ .dt = .bfloat16, .shape = &x_shape },
            .{ .dt = .uint32, .shape = &w_shape },
            .{ .dt = .uint8, .shape = &sc_shape },
            .{ .present = false },
            .{ .dt = .uint32, .shape = &idx_shape },
            4,
            c.group,
            c.mx,
            null,
            true,
        );
        const routed_ok = !c.paired or v1_gather.routedBankAndRouteDims(
            @intCast(w_n),
            @intCast(c.e),
            .bfloat16,
            gate_esc,
            null,
            route_meta,
            @intCast(c.m),
        ) == .ok;
        const fit_ok = v1_gather.stagedFitsDims(
            @intCast(c.k),
            @intCast(w_n),
            c.mx,
            @intCast(c.tile.bn),
            @intCast(c.tile.bk),
        );
        const scat_ok = c.scat_k == 0 or v1_gather.stagedTokDims(
            @intCast(c.scat_k),
            @intCast(c.m),
            scat_meta,
            scat_meta,
        );
        const v1_ok = base_ok and routed_ok and fit_ok and scat_ok;

        const max_t: usize = gather_qmm.maxTilesFor(@intCast(c.m), @intCast(c.e), c.tile.bm);
        const v2_ok = if (!c.paired) blk: {
            const facts: op_contract.Facts(gather_qmm.StagedPlainArg) = .init(.{
                .x = common.makeFakeFactsAt(&.{ c.m, 1, c.k }, .bfloat16, 1, 0),
                .w = common.makeFakeFactsAt(&.{ c.e, c.n, c.k / 8 }, .uint32, 2, 0),
                .scales = common.makeFakeFactsAt(&.{ c.e, c.n, c.k / c.group }, .uint8, 3, 0),
                .tiles = common.makeFakeFactsAt(&.{max_t * 4}, .uint32, 4, 0),
                .tile_count = common.makeFakeFactsAt(&.{1}, .uint32, 5, 0),
                .rmap = if (c.scat_k > 0) common.makeFakeFactsAt(&.{c.m}, .uint32, 6, 0) else null,
                .ridx = if (c.scat_k > 0) common.makeFakeFactsAt(&.{c.m}, .uint32, 7, 0) else null,
                .y = common.makeFakeFactsAt(&.{ c.m, 1, c.n }, .bfloat16, 8, 0),
            });
            break :blk if (op_contract.validate(&gather_qmm.STAGED_PLAIN_CONTRACT, .metal, &facts, .{
                .format = .{ .bits = 4, .group = c.group, .mx = c.mx },
                .scat_k = c.scat_k,
                .override_tile = c.tile,
            })) |_| true else |_| false;
        } else blk: {
            const facts: op_contract.Facts(gather_qmm.StagedPairedArg) = .init(.{
                .x = common.makeFakeFactsAt(&.{ c.m, 1, c.k }, .bfloat16, 1, 0),
                .w = common.makeFakeFactsAt(&.{ c.e, w_n, c.k / 8 }, .uint32, 2, 0),
                .scales = common.makeFakeFactsAt(&.{ c.e, w_n, c.k / c.group }, .uint8, 3, 0),
                .up_w = common.makeFakeFactsAt(&.{ c.e, w_n, c.k / 8 }, .uint32, 4, 0),
                .up_scales = common.makeFakeFactsAt(&.{ c.e, w_n, c.k / c.group }, .uint8, 5, 0),
                .tiles = common.makeFakeFactsAt(&.{max_t * 4}, .uint32, 6, 0),
                .tile_count = common.makeFakeFactsAt(&.{1}, .uint32, 7, 0),
                .rmap = null,
                .sigtab = null,
                .gsc = if (c.has_esc) common.makeFakeFactsAt(&.{c.e}, .bfloat16, 8, 0) else null,
                .usc = null,
                .rw = common.makeFakeFactsAt(&.{rw_len}, c.rw_dt, 9, 0),
                .row_wt = null,
                .y = common.makeFakeFactsAt(&.{ c.m, 1, c.n }, .bfloat16, 10, 0),
            });
            break :blk if (op_contract.validate(&gather_qmm.STAGED_PAIRED_CONTRACT, .metal, &facts, .{
                .format = .{ .bits = 4, .group = c.group, .mx = c.mx },
                .fused_bank = true,
                .epi_mode = 2,
                .limit_u32 = 0,
                .override_tile = c.tile,
            })) |_| true else |_| false;
        };
        stg_outcomes[i] = .{ .name = c.name, .v1_ok = v1_ok, .v2_ok = v2_ok };
    }

    const stg_allowed = [_]AllowedDiff{
        .{
            .name = "stg_m12_e2",
            .v1_ok = false,
            .v2_ok = true,
            .reason = "staged prompt path M < 16 is a speed floor owned by the caller",
        },
        .{
            .name = "stg_m15_e1",
            .v1_ok = false,
            .v2_ok = true,
            .reason = "staged prompt path M < 16 is a speed floor owned by the caller",
        },
        .{
            .name = "stg_pair_esc_e7",
            .v1_ok = false,
            .v2_ok = true,
            .reason = "v1 ExpertScales E >= 8 floor is an MLX constant-memory binding quirk; v2 binds device buffers at any E >= 1",
        },
    };
    try checkRefusalGrid(&stg_outcomes, &stg_allowed);
}
