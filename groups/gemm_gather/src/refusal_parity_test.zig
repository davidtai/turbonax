// SPDX-License-Identifier: Apache-2.0
//! Host refusal-parity suite for Package C (`turbonax_gemm_gather`).
//!
//! Enforces the invariant that v1's refusal predicate is the specification for every ported
//! Package C kernel: a single shared grid helper runs the v1 refusal specification and v2's
//! `op_contract.validate()` over identical boundary shapes (at, just under, and just over every
//! limit) across all 4 sub-families (`narrow`, `mlx_gemm`, `decoded_gather`, `gather_qmm`).
//!
//! Deliberate differences between v1 and v2 are permitted ONLY as explicit named entries in
//! `AllowedDiff` with an exact `(v1_ok, v2_ok)` direction and justification, and the helper
//! fails closed on both unexpected mismatches and stale/unhit `AllowedDiff` entries.

const std = @import("std");
const qs = @import("quicksilver");
const common = @import("common.zig");
const narrow = @import("narrow.zig");
const mlx_gemm = @import("mlx_gemm.zig");
const decoded_gather = @import("decoded_gather.zig");
const gather_qmm = @import("gather_qmm.zig");

const op_contract = qs.op_contract;
const DType = op_contract.DType;

const AllowedDiff = struct {
    name: []const u8,
    v1_ok: bool,
    v2_ok: bool,
    reason: []const u8,
};

const GridOutcome = struct {
    name: []const u8,
    v1_ok: bool,
    v2_ok: bool,
};

/// Shared v1-vs-v2 refusal grid checker.
/// Fails closed if any case disagrees without an exact matching `AllowedDiff` entry,
/// or if any `AllowedDiff` entry was never exercised (stale allowlist).
fn checkRefusalGrid(outcomes: []const GridOutcome, allowed: []const AllowedDiff) !void {
    var hit_buf: [64]bool = @splat(false);
    try std.testing.expect(allowed.len <= hit_buf.len);
    const hits = hit_buf[0..allowed.len];

    for (outcomes) |o| {
        if (o.v1_ok == o.v2_ok) continue;
        var matched = false;
        for (allowed, 0..) |a, i| {
            if (std.mem.eql(u8, a.name, o.name)) {
                if (a.v1_ok != o.v1_ok or a.v2_ok != o.v2_ok) {
                    std.debug.print(
                        "[refusal-parity] FAIL '{s}': direction mismatch (got v1={} v2={}, allowed v1={} v2={})\n",
                        .{ o.name, o.v1_ok, o.v2_ok, a.v1_ok, a.v2_ok },
                    );
                    return error.RefusalDirectionMismatch;
                }
                hits[i] = true;
                matched = true;
                break;
            }
        }
        if (!matched) {
            std.debug.print(
                "[refusal-parity] FAIL '{s}': unallowlisted v1={} vs v2={} disagreement\n",
                .{ o.name, o.v1_ok, o.v2_ok },
            );
            return error.RefusalParityMismatch;
        }
    }

    for (allowed, 0..) |a, i| {
        if (!hits[i]) {
            std.debug.print("[refusal-parity] FAIL stale AllowedDiff '{s}' (never hit)\n", .{a.name});
            return error.StaleAllowedRefusalDiff;
        }
    }
}

// ── Pure-Zig mirrors of v1 refusal predicates (verbatim from src/ at pre-delete boundary) ──

/// Mirror of `src/narrow/narrow.zig:24-30` (`gemmN32`).
fn v1NarrowAccepts(x_dt: DType, w_dt: DType, out_dt: DType, l: i32, k: i32, w0: i32, w1: i32) bool {
    if (x_dt != .bfloat16 or w_dt != .bfloat16) return false;
    if (out_dt != .bfloat16 and out_dt != .float16 and out_dt != .float32) return false;
    if (w0 != 32 or w1 != k or l < 1 or @rem(k, 256) != 0) return false;
    return true;
}

/// Mirror of `src/mlx_gemm/mlx_gemm.zig:97-108` (`shapeOf`).
fn v1MlxGemmAccepts(a_dt: DType, b_dt: DType, m: i32, n: i32, k_a: i32, k_b: i32) bool {
    const isFloat = struct {
        fn f(dt: DType) bool {
            return dt == .bfloat16 or dt == .float16 or dt == .float32;
        }
    }.f;
    if (!isFloat(a_dt) or !isFloat(b_dt)) return false;
    if (k_a != k_b or m < 1 or n < 1 or k_a < 1) return false;
    return true;
}

/// Mirror of `src/decoded_gather/decoded_gather.zig` header invariants (`TILE_ROWS=64`, `UNIT=32`).
fn v1DecodedGatherAccepts(dt: DType, pairs: i32, k: i32, n: i32, e: i32, is_gu: bool) bool {
    if (dt != .bfloat16 and dt != .float16) return false;
    if (pairs < 64 or k <= 0 or n <= 0 or e <= 0) return false;
    if (@rem(k, 64) != 0) return false;
    const n_mult: i32 = if (is_gu) 64 else 128;
    if (@rem(n, n_mult) != 0) return false;
    return true;
}

/// Mirror of `src/gather/gather.zig:68-97` (`supported`).
fn v1GatherSupported(
    x_rows: i32,
    k: i32,
    e: i32,
    w_n: i32,
    w_cols: i32,
    m: i32,
    bits: u32,
    group: u32,
    mx: bool,
    has_bias: bool,
    sc_dt: DType,
    has_rmap: bool,
    prompt: bool,
) bool {
    if (mx) {
        if (bits != 4 or (group != 32 and group != 16) or has_bias or sc_dt != .uint8) return false;
    } else {
        if (!has_bias) return false;
        if (bits != 2 and bits != 3 and bits != 4 and bits != 8) return false;
        if (group != 32 and group != 64 and group != 128) return false;
        if (sc_dt != .bfloat16) return false;
    }
    if (k <= 0 or @rem(k, 32) != 0 or @rem(k, @as(i32, @intCast(group))) != 0) return false;
    if (has_rmap) {
        if (@as(i64, x_rows) * k >= std.math.maxInt(u32)) return false;
    } else if (x_rows != m) return false;
    if (e <= 0 or e > 2048 or w_n <= 0 or @rem(w_n, 32) != 0 or @as(i64, w_cols) * 32 != @as(i64, k) * bits) return false;
    if (m < 16 or (!prompt and @divTrunc(m, e) < 4)) return false;
    return true;
}

/// Mirror of `src/gather/gather.zig:224-229` (`ExpertScales.fits`).
fn v1ExpertScalesFits(has_esc: bool, e: i32) bool {
    if (!has_esc) return true;
    return e >= 8;
}

/// Mirror of `src/gather/gather.zig:790-793` (`stagedFits`) + `sortedGatherPromptTokTile:944`.
fn v1StagedAccepts(
    m: i32,
    e: i32,
    n_width: i32,
    k: i32,
    bits: u32,
    group: u32,
    mx: bool,
    tile: gather_qmm.StagedTile,
    scat_k: u32,
    has_esc: bool,
    fused_bank: bool,
) bool {
    const w_cols: i32 = @intCast((@as(u64, @intCast(@max(k, 0))) * bits) / 32);
    if (!v1GatherSupported(m, k, e, n_width, w_cols, m, bits, group, mx, false, .uint8, false, true)) return false;
    if (fused_bank and @rem(n_width, 64) != 0) return false;
    if (!v1ExpertScalesFits(has_esc, e)) return false;
    if (!mx or @rem(k, 64) != 0 or @rem(n_width, 64) != 0) return false;
    if (@rem(k, @as(i32, @intCast(tile.bk))) != 0 or @rem(n_width, @as(i32, @intCast(tile.bn))) != 0) return false;
    if (scat_k > 0 and (scat_k > 8 or @rem(m, @as(i32, @intCast(scat_k))) != 0)) return false;
    return true;
}

// ── Test 1: Helper negative controls (fail closed on unallowlisted diff or stale entry) ──

test "refusal-parity: shared helper fails closed on unallowlisted mismatch and stale AllowedDiff" {
    const bad = [_]GridOutcome{
        .{ .name = "unallowlisted_case", .v1_ok = false, .v2_ok = true },
    };
    try std.testing.expectError(error.RefusalParityMismatch, checkRefusalGrid(&bad, &.{}));

    const ok = [_]GridOutcome{
        .{ .name = "agree_case", .v1_ok = true, .v2_ok = true },
    };
    const stale = [_]AllowedDiff{
        .{ .name = "never_hit", .v1_ok = false, .v2_ok = true, .reason = "stale" },
    };
    try std.testing.expectError(error.StaleAllowedRefusalDiff, checkRefusalGrid(&ok, &stale));

    const wrong_dir = [_]AllowedDiff{
        .{ .name = "unallowlisted_case", .v1_ok = true, .v2_ok = false, .reason = "inverted" },
    };
    try std.testing.expectError(error.RefusalDirectionMismatch, checkRefusalGrid(&bad, &wrong_dir));
}

// ── Test 2: NarrowGemmN32 boundary refusal parity ──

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
        const v1_ok = v1NarrowAccepts(c.x_dt, c.w_dt, c.out_dt, @intCast(c.l), @intCast(c.k), @intCast(c.w0), @intCast(c.w1));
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

// ── Test 3: MlxGemmNt boundary refusal parity ──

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
        const v1_ok = v1MlxGemmAccepts(c.a_dt, c.b_dt, @intCast(c.m), @intCast(c.n), @intCast(c.k_a), @intCast(c.k_b));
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

// ── Test 4: DecodedGather Plain & Gu boundary refusal parity ──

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
        const v1_ok = v1DecodedGatherAccepts(c.dt, @intCast(c.pairs), @intCast(c.k), @intCast(c.n), @intCast(c.e), c.is_gu);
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

// ── Test 5: GatherQmm SegDb Plain, SegDb Paired, and Staged boundary refusal parity ──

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
        // Non-prompt row-block floor (`M >= 16 && M / E >= 4`, v1 `src/gather/gather.zig:93`)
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
        const v1_ok = v1GatherSupported(
            @intCast(c.m),
            @intCast(c.k),
            @intCast(c.e),
            @intCast(c.n),
            @intCast(w_cols),
            @intCast(c.m),
            c.bits,
            c.group,
            c.mx,
            !c.mx,
            sc_dt,
            false,
            c.prompt,
        );
        const max_t: usize = if (c.m > 0 and c.e > 0) gather_qmm.maxTilesFor(@intCast(c.m), @intCast(c.e), 32) else 16;
        const n_groups: usize = if (c.group > 0) c.k / c.group else 1;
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
        const base_ok = v1GatherSupported(
            @intCast(c.m),
            @intCast(c.k),
            @intCast(c.e),
            @intCast(w_n),
            @intCast(w_cols),
            @intCast(c.m),
            4,
            16,
            true,
            false,
            .uint8,
            false,
            c.prompt,
        );
        const fused_ok = !c.fused or (@rem(@as(i32, @intCast(w_n)), 64) == 0);
        const v1_ok = base_ok and fused_ok and v1ExpertScalesFits(c.has_esc, @intCast(c.e));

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
        const v1_ok = v1StagedAccepts(
            @intCast(c.m),
            @intCast(c.e),
            @intCast(w_n),
            @intCast(c.k),
            4,
            c.group,
            c.mx,
            c.tile,
            c.scat_k,
            c.has_esc,
            c.paired,
        );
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
