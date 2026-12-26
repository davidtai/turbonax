// SPDX-License-Identifier: Apache-2.0
//! Host refusal-parity suite for Package C (`turbonax_gemm_gather`).
//!
//! Enforces that v1's refusal specification is the contract for every ported Package C kernel:
//! imports the shared `groups/common/refusal_grid.zig` checker and calls the real host-only
//! refusal predicates shared directly with v1's live launchers (`src/{narrow,mlx_gemm,
//! decoded_gather,gather}/refusal.zig`) against v2's `op_contract.validate()` over identical
//! boundary shapes (at, just under, and just over every limit).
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

// ── Test 3: DecodedGather Plain & Gu boundary refusal parity ──

test "refusal-parity: DecodedGather plain & gu boundary grid matches v1" {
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

// ── Test 4: GatherQmm SegDb plain (non-prompt & prompt) boundary refusal parity ──

test "refusal-parity: GatherQmm SegDb plain (non-prompt & prompt) boundary grid matches v1" {
    const Case = struct {
        name: []const u8,
        m: usize = 64,
        e: usize = 8,
        n: usize = 128,
        k: usize = 128,
        bits: u32 = 4,
        group: u32 = 16,
        mx: bool = true,
        prompt: bool = false,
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
        // Expert & dimension boundaries
        .{ .name = "plain_e0", .m = 64, .e = 0 },
        .{ .name = "plain_e2048", .m = 8192, .e = 2048 },
        .{ .name = "plain_e2049", .m = 8196, .e = 2049 },
        .{ .name = "plain_k31", .k = 31 },
        .{ .name = "plain_k32", .k = 32 },
        .{ .name = "plain_n31", .n = 31 },
        .{ .name = "plain_n32", .n = 32 },
        // Format boundaries
        .{ .name = "plain_mxfp4_g32", .bits = 4, .group = 32, .mx = true },
        .{ .name = "plain_mx_bad_g64", .bits = 4, .group = 64, .mx = true },
        .{ .name = "plain_affine4_g64", .bits = 4, .group = 64, .mx = false },
        .{ .name = "plain_affine_bad_bits5", .bits = 5, .group = 32, .mx = false },
        .{ .name = "plain_affine_bad_g16", .bits = 4, .group = 16, .mx = false },
        // Alignment stricter in v2
        .{ .name = "plain_x_misaligned", .x_off = 2 },
    };

    var outcomes: [grid.len]GridOutcome = undefined;
    for (grid, 0..) |c, i| {
        const w_cols: usize = (c.k * c.bits) / 32;
        const sc_dt: DType = if (c.mx) .uint8 else .bfloat16;
        const n_groups: usize = if (c.group > 0) c.k / c.group else 1;
        const x_shape = [_]c_int{ @intCast(c.m), 1, @intCast(c.k) };
        const w_shape = [_]c_int{ @intCast(c.e), @intCast(c.n), @intCast(w_cols) };
        const sc_shape = [_]c_int{ @intCast(c.e), @intCast(c.n), @intCast(n_groups) };
        const idx_shape = [_]c_int{@intCast(c.m)};
        const v1_ok = v1_gather.supportedDims(
            .{ .dt = .bfloat16, .shape = &x_shape },
            .{ .dt = .uint32, .shape = &w_shape },
            .{ .dt = toGatherDType(sc_dt), .shape = &sc_shape },
            if (c.mx) .{ .present = false } else .{ .dt = .bfloat16, .shape = &sc_shape },
            .{ .dt = .uint32, .shape = &idx_shape },
            c.bits,
            c.group,
            c.mx,
            null,
            c.prompt,
        );
        const max_t: usize = if (c.m > 0 and c.e > 0) gather_qmm.maxTilesFor(@intCast(c.m), @intCast(c.e), 32) else 16;
        const facts: op_contract.Facts(gather_qmm.GatherPlainArg) = .init(.{
            .x = common.makeFakeFactsAt(&.{ c.m, 1, c.k }, .bfloat16, 1, c.x_off),
            .w = common.makeFakeFactsAt(&.{ c.e, c.n, w_cols }, .uint32, 2, 0),
            .scales = common.makeFakeFactsAt(&.{ c.e, c.n, n_groups }, sc_dt, 3, 0),
            .biases = if (c.mx) null else common.makeFakeFactsAt(&.{ c.e, c.n, n_groups }, .bfloat16, 4, 0),
            .tiles = common.makeFakeFactsAt(&.{max_t * 4}, .uint32, 5, 0),
            .tile_count = common.makeFakeFactsAt(&.{1}, .uint32, 6, 0),
            .rmap = null,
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

// ── Test 5: GatherQmm SegDb paired & Staged boundary refusal parity ──

test "refusal-parity: GatherQmm SegDb paired & Staged boundary grid matches v1" {
    // Part A: SegDb paired (non-prompt vs prompt/fused, expert scales E=7 vs E=8)
    const PairCase = struct {
        name: []const u8,
        m: usize = 64,
        e: usize = 8,
        n: usize = 128,
        k: usize = 128,
        fused: bool = false,
        prompt: bool = false,
        has_esc: bool = false,
    };
    const pair_grid = [_]PairCase{
        .{ .name = "pair_np_m12_e2", .m = 12, .e = 2, .prompt = false },
        .{ .name = "pair_np_m15_e1", .m = 15, .e = 1, .prompt = false },
        .{ .name = "pair_np_m16_e4", .m = 16, .e = 4, .prompt = false },
        .{ .name = "pair_np_m20_e8", .m = 20, .e = 8, .prompt = false },
        .{ .name = "pair_np_m32_e8", .m = 32, .e = 8, .prompt = false },
        .{ .name = "pair_pr_m12_e2", .m = 12, .e = 2, .fused = true, .prompt = true },
        .{ .name = "pair_pr_m20_e8", .m = 20, .e = 8, .fused = true, .prompt = true },
        .{ .name = "pair_esc_e7", .m = 28, .e = 7, .prompt = false, .has_esc = true },
        .{ .name = "pair_esc_e8", .m = 32, .e = 8, .prompt = false, .has_esc = true },
        .{ .name = "pair_fused_wn32", .m = 64, .e = 8, .n = 16, .fused = true, .prompt = true },
        .{ .name = "pair_fused_wn64", .m = 64, .e = 8, .n = 32, .fused = true, .prompt = true },
    };

    var pair_outcomes: [pair_grid.len]GridOutcome = undefined;
    for (pair_grid, 0..) |c, i| {
        const w_n: usize = if (c.fused) c.n * 2 else c.n;
        const w_cols: usize = (c.k * 4) / 32;
        const x_shape = [_]c_int{ @intCast(c.m), 1, @intCast(c.k) };
        const w_shape = [_]c_int{ @intCast(c.e), @intCast(w_n), @intCast(w_cols) };
        const sc_shape = [_]c_int{ @intCast(c.e), @intCast(w_n), @intCast(c.k / 16) };
        const idx_shape = [_]c_int{@intCast(c.m)};
        const esc_shape = [_]c_int{@intCast(c.e)};
        const gate_esc: ?v1_gather.ArrayMeta = if (c.has_esc) .{ .dt = .bfloat16, .shape = &esc_shape } else null;

        const base_ok = v1_gather.supportedDims(
            .{ .dt = .bfloat16, .shape = &x_shape },
            .{ .dt = .uint32, .shape = &w_shape },
            .{ .dt = .uint8, .shape = &sc_shape },
            .{ .present = false },
            .{ .dt = .uint32, .shape = &idx_shape },
            4,
            16,
            true,
            null,
            c.prompt,
        );
        const fused_ok = !c.fused or v1_gather.fusedWidthOk(@intCast(w_n));
        const esc_ok = v1_gather.expertScalesFitDims(gate_esc, null, @intCast(c.e), .bfloat16);
        const v1_ok = base_ok and fused_ok and esc_ok;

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
            .rw = common.makeFakeFactsAt(&.{c.m}, .float32, 9, 0),
            .row_wt = null,
            .y = common.makeFakeFactsAt(&.{ c.m, 1, c.n }, .bfloat16, 10, 0),
        });
        const v2_ok = if (op_contract.validate(&gather_qmm.GATHER_PAIRED_CONTRACT, .metal, &facts, .{
            .format = .{ .bits = 4, .group = 16, .mx = true },
            .fused_bank = c.fused,
            .epi_mode = 2,
            .limit_u32 = 0,
            .prompt = c.prompt,
        })) |_| true else |_| false;
        pair_outcomes[i] = .{ .name = c.name, .v1_ok = v1_ok, .v2_ok = v2_ok };
    }

    const pair_allowed = [_]AllowedDiff{
        .{
            .name = "pair_pr_m12_e2",
            .v1_ok = false,
            .v2_ok = true,
            .reason = "prompt path M < 16 is a speed floor owned by the caller",
        },
        .{
            .name = "pair_esc_e7",
            .v1_ok = false,
            .v2_ok = true,
            .reason = "v1 ExpertScales E >= 8 floor is an MLX constant-memory binding quirk; v2 binds device buffers at any E >= 1",
        },
    };
    try checkRefusalGrid(&pair_outcomes, &pair_allowed);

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
    };

    var stg_outcomes: [stg_grid.len]GridOutcome = undefined;
    for (stg_grid, 0..) |c, i| {
        const w_n: usize = if (c.paired) c.n * 2 else c.n;
        const x_shape = [_]c_int{ @intCast(c.m), 1, @intCast(c.k) };
        const w_shape = [_]c_int{ @intCast(c.e), @intCast(w_n), @intCast(c.k / 8) };
        const sc_shape = [_]c_int{ @intCast(c.e), @intCast(w_n), @intCast(c.k / c.group) };
        const idx_shape = [_]c_int{@intCast(c.m)};
        const esc_shape = [_]c_int{@intCast(c.e)};
        const gate_esc: ?v1_gather.ArrayMeta = if (c.has_esc) .{ .dt = .bfloat16, .shape = &esc_shape } else null;
        const route_meta: v1_gather.ArrayMeta = .{ .dt = .float32, .shape = &idx_shape };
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
                .rw = common.makeFakeFactsAt(&.{c.m}, .float32, 9, 0),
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
