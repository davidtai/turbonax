// SPDX-License-Identifier: Apache-2.0
//! Fail-closed Quicksilver CBC runtime dispatch for `HcAffineQ8G64L2Core`
//! (6 composable KGDAG graphs: `{no_inj, inj} x no in {32, 64, 128}`).
//!
//! ## Ordering contract
//! Runs on a caller-owned single-CommandBuffer `qs.Encoder`. Whenever `xn` or `parts` was
//! written earlier in the same compute encoder (e.g. by `encodeHcAffineQ8G64L1`), the caller
//! MUST issue `enc.memoryBarrierBuffers()` before calling `encodeHcAffineQ8G64L2`, and again
//! before any downstream kernel reads `mixed` or `inj`.

const std = @import("std");
const qs = @import("quicksilver");
const fusion_gen = @import("turbonax_fusion_generated");
const graphs = @import("graphs.zig");
const common = @import("common.zig");

const op_contract = qs.op_contract;

pub const SIMD_WIDTH: u32 = 32;
pub const TG_THREADS: u32 = graphs.AFFINE_Q8G64_L2_TG_THREADS; // 320
pub const SUPPORTED_HC: u32 = graphs.SUPPORTED_HC; // 4
pub const SUPPORTED_HIDDEN: u32 = graphs.SUPPORTED_HIDDEN; // 2048
pub const SUPPORTED_K: u32 = graphs.SUPPORTED_K; // 8192
pub const SUPPORTED_N_DOWN: u32 = graphs.SUPPORTED_N_DOWN; // 256
pub const GROUP_SIZE: u32 = graphs.AFFINE_Q8G64_GROUP_SIZE; // 64
pub const PACK_FACTOR: u32 = graphs.AFFINE_Q8G64_PACK_FACTOR; // 4
pub const PARTS_COLS: u32 = graphs.AFFINE_Q8G64_PARTS_COLS; // 260
pub const MAX_M_ROWS: u32 = graphs.AFFINE_Q8G64_MAX_M; // 16

pub const HcAffineQ8G64L2Spec = struct {
    /// Normalized streams `[M, 8192]`, `[1, M, 8192]`, `[M, 4, 2048]`, or `[1, M, 4, 2048]`, BF16.
    xn: qs.Tensor,
    /// Per-stream K-slice partials `[M, 4, 260]`, F32.
    parts: qs.Tensor,
    /// Packed affine 8-bit up weights `[8192, 64]`, U32.
    up_w: qs.Tensor,
    /// Affine G64 up scales `[8192, 4]`, BF16.
    up_s: qs.Tensor,
    /// Affine G64 up biases `[8192, 4]`, BF16.
    up_b: qs.Tensor,
    /// Mixed hidden output `[M, 2048]` or `[1, M, 2048]`, BF16, non-aliasing.
    mixed: qs.Tensor,
    /// Optional reduced branch inject gate `[M, 4]`, `[1, M, 4]`, `[1, M, 4, 1]`, or `[4]` (M==1), BF16.
    inj: ?qs.Tensor = null,
    /// Scale applied to summed `parts` before SiLU / 2*sigmoid (`0.25f` for raw unscaled down/inject weights, `1.0f` if caller pre-scaled by `0.25`).
    inv_hc: f32 = 0.25,
    /// Optional explicit outputs-per-threadgroup override (`32`, `64`, or `128`; `null` selects auto heuristic).
    no_override: ?u32 = null,
};

pub const HcAffineQ8G64L2Extra = struct {
    inv_hc: f32 = 0.25,
    no_override: ?u32 = null,
};

pub const HcAffineQ8G64L2Arg = enum(u8) {
    xn,
    parts,
    up_w,
    up_s,
    up_b,
    mixed,
    inj,
};

pub const HcAffineQ8G64L2Dims = struct {
    m_rows: u32,
    with_inj: bool,
    no: u32,
};

pub fn autoNo(m: u32) u32 {
    if (m <= 1) return 32;
    if (m <= 3) return 64;
    return 128;
}

fn parseStreamRows(f: op_contract.ArgFacts) op_contract.Error!u32 {
    if (f.ndim == 2) {
        if (f.shape[1] != SUPPORTED_K) return error.InvalidShape;
        return op_contract.checkedPosDimU32(f.shape[0]);
    } else if (f.ndim == 3) {
        if (f.shape[0] == 1 and f.shape[2] == SUPPORTED_K) {
            return op_contract.checkedPosDimU32(f.shape[1]);
        }
        if (f.shape[1] == SUPPORTED_HC and f.shape[2] == SUPPORTED_HIDDEN) {
            return op_contract.checkedPosDimU32(f.shape[0]);
        }
    } else if (f.ndim == 4) {
        if (f.shape[0] == 1 and f.shape[2] == SUPPORTED_HC and f.shape[3] == SUPPORTED_HIDDEN) {
            return op_contract.checkedPosDimU32(f.shape[1]);
        }
    }
    return error.InvalidShape;
}

fn validateL2Dims(
    facts: *const op_contract.Facts(HcAffineQ8G64L2Arg),
    extra: HcAffineQ8G64L2Extra,
) op_contract.Error!op_contract.Need(HcAffineQ8G64L2Arg, HcAffineQ8G64L2Dims) {
    if (!std.math.isFinite(extra.inv_hc) or extra.inv_hc <= 0.0) return error.InvalidShape;

    const xnf = facts.get(.xn) orelse return error.InvalidShape;
    const pf = facts.get(.parts) orelse return error.InvalidShape;
    const uwf = facts.get(.up_w) orelse return error.InvalidShape;
    const usf = facts.get(.up_s) orelse return error.InvalidShape;
    const ubf = facts.get(.up_b) orelse return error.InvalidShape;
    const mxf = facts.get(.mixed) orelse return error.InvalidShape;

    const m = try op_contract.checkedPosDimU32(pf.shape[0]);
    if (m > MAX_M_ROWS) return error.InvalidShape;
    if (pf.shape[1] != SUPPORTED_HC or pf.shape[2] != PARTS_COLS) return error.InvalidShape;
    const m_i: i32 = @intCast(m);

    const xn_m = try parseStreamRows(xnf);
    if (xn_m != m) return error.InvalidShape;

    const packed_r: i32 = @intCast(SUPPORTED_N_DOWN / PACK_FACTOR); // 64
    const groups_r: i32 = @intCast(SUPPORTED_N_DOWN / GROUP_SIZE); // 4
    if (uwf.shape[0] != SUPPORTED_K or uwf.shape[1] != packed_r) return error.InvalidShape;
    if (usf.shape[0] != SUPPORTED_K or usf.shape[1] != groups_r) return error.InvalidShape;
    if (ubf.shape[0] != SUPPORTED_K or ubf.shape[1] != groups_r) return error.InvalidShape;

    if (mxf.ndim == 2) {
        if (mxf.shape[0] != m_i or mxf.shape[1] != SUPPORTED_HIDDEN) return error.InvalidShape;
    } else if (mxf.ndim == 3) {
        if (mxf.shape[0] != 1 or mxf.shape[1] != m_i or mxf.shape[2] != SUPPORTED_HIDDEN) return error.InvalidShape;
    } else return error.InvalidShape;

    const with_inj = facts.get(.inj) != null;
    if (facts.get(.inj)) |ijf| {
        if (ijf.ndim == 1) {
            if (m != 1 or ijf.shape[0] != SUPPORTED_HC) return error.InvalidShape;
        } else if (ijf.ndim == 2) {
            if (ijf.shape[0] != m_i or ijf.shape[1] != SUPPORTED_HC) return error.InvalidShape;
        } else if (ijf.ndim == 3) {
            if (ijf.shape[0] != 1 or ijf.shape[1] != m_i or ijf.shape[2] != SUPPORTED_HC) return error.InvalidShape;
        } else if (ijf.ndim == 4) {
            if (ijf.shape[0] != 1 or ijf.shape[1] != m_i or ijf.shape[2] != SUPPORTED_HC or ijf.shape[3] != 1) return error.InvalidShape;
        } else return error.InvalidShape;
    }

    const no = extra.no_override orelse autoNo(m);
    if (no != 32 and no != 64 and no != 128) return error.InvalidShape;

    return .{
        .dims = .{
            .m_rows = m,
            .with_inj = with_inj,
            .no = no,
        },
        .elems = .init(.{
            .xn = try op_contract.checkedMulU64(m, SUPPORTED_K),
            .parts = try op_contract.checkedMulU64(m, @as(u64, SUPPORTED_HC) * PARTS_COLS),
            .up_w = @as(u64, SUPPORTED_K) * (SUPPORTED_N_DOWN / PACK_FACTOR),
            .up_s = @as(u64, SUPPORTED_K) * (SUPPORTED_N_DOWN / GROUP_SIZE),
            .up_b = @as(u64, SUPPORTED_K) * (SUPPORTED_N_DOWN / GROUP_SIZE),
            .mixed = try op_contract.checkedMulU64(m, SUPPORTED_HIDDEN),
            .inj = if (with_inj) try op_contract.checkedMulU64(m, SUPPORTED_HC) else 0,
        }),
    };
}

fn roArg(rank: op_contract.Rank, dt: op_contract.DType, req: bool) op_contract.ArgContract(common.Route) {
    return .{ .role = .buffer_ro, .required = req, .rank = rank, .dtypes = op_contract.DTypeSet.only(dt), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null };
}

fn woArg(rank: op_contract.Rank, dt: op_contract.DType, req: bool) op_contract.ArgContract(common.Route) {
    return .{ .role = .buffer_wo, .required = req, .rank = rank, .dtypes = op_contract.DTypeSet.only(dt), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null };
}

pub const HC_AFFINE_Q8G64_L2_CONTRACT: op_contract.OpContract(
    HcAffineQ8G64L2Arg,
    common.Route,
    HcAffineQ8G64L2Extra,
    HcAffineQ8G64L2Dims,
) = .{
    .args = .init(.{
        .xn = roArg(op_contract.Rank.range(2, 4), .bfloat16, true),
        .parts = roArg(op_contract.Rank.exact(3), .float32, true),
        .up_w = roArg(op_contract.Rank.exact(2), .uint32, true),
        .up_s = roArg(op_contract.Rank.exact(2), .bfloat16, true),
        .up_b = roArg(op_contract.Rank.exact(2), .bfloat16, true),
        .mixed = woArg(op_contract.Rank.range(2, 3), .bfloat16, true),
        .inj = woArg(op_contract.Rank.range(1, 4), .bfloat16, false),
    }),
    .kernels = .init(.{
        .metal = &.{
            fusion_gen.hc_affine_q8g64_l2_noinj_no32_metal_fn,
            fusion_gen.hc_affine_q8g64_l2_noinj_no64_metal_fn,
            fusion_gen.hc_affine_q8g64_l2_noinj_no128_metal_fn,
            fusion_gen.hc_affine_q8g64_l2_inj_no32_metal_fn,
            fusion_gen.hc_affine_q8g64_l2_inj_no64_metal_fn,
            fusion_gen.hc_affine_q8g64_l2_inj_no128_metal_fn,
        },
    }),
    .dims = validateL2Dims,
};

fn smemBytesForNo(no: u32) u32 {
    return switch (no) {
        32 => graphs.AFFINE_Q8G64_L2_NO32_SMEM_BYTES,
        64 => graphs.AFFINE_Q8G64_L2_NO64_SMEM_BYTES,
        128 => graphs.AFFINE_Q8G64_L2_NO128_SMEM_BYTES,
        else => unreachable,
    };
}

fn hasSlot(comptime root: anytype, comptime name: []const u8) bool {
    const abi = comptime @import("quickgroup_fusion").params.deriveRootAbiLayout(root, .metal);
    for (abi.buffers) |b| {
        if (std.mem.eql(u8, b.name, name)) return true;
    }
    return false;
}

fn dispatchVariant(
    comptime root: anytype,
    bundle: qs.KernelBundle,
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    ticket: anytype,
    spec: HcAffineQ8G64L2Spec,
    dims: HcAffineQ8G64L2Dims,
) common.DispatchError!common.DispatchResult {
    const pso = try cache.getOrCompileBundle(dev, bundle);
    const metrics: common.PsoMetrics = .{
        .max_total_threads_per_threadgroup = pso.max_tg_threads,
        .thread_execution_width = pso.simd_width,
        .static_tg_memory_bytes = smemBytesForNo(dims.no),
    };
    if (metrics.thread_execution_width != SIMD_WIDTH) return error.OccupancyFloorFailed;
    if (metrics.max_total_threads_per_threadgroup < TG_THREADS) return error.OccupancyFloorFailed;

    const p: graphs.HcAffineQ8G64L2Params = .{ .inv_hc = spec.inv_hc };
    const grid: [3]u32 = .{ 1, SUPPORTED_K / dims.no, dims.m_rows };
    const tg: [3]u32 = .{ TG_THREADS, 1, 1 };

    try enc.bindPipeline(ticket, pso);
    try enc.setTensorReadOnly(spec.xn, comptime common.bufSlot(root, "xn"));
    try enc.setTensorReadOnly(spec.parts, comptime common.bufSlot(root, "parts"));
    try enc.setTensorReadOnly(spec.up_w, comptime common.bufSlot(root, "up_w"));
    try enc.setTensorReadOnly(spec.up_s, comptime common.bufSlot(root, "up_s"));
    try enc.setTensorReadOnly(spec.up_b, comptime common.bufSlot(root, "up_b"));
    try enc.setTensor(spec.mixed, comptime common.bufSlot(root, "mixed"));
    if (comptime hasSlot(root, "inj")) {
        try enc.setTensor(spec.inj.?, comptime common.bufSlot(root, "inj"));
    }
    try enc.setBytes(&p, @sizeOf(@TypeOf(p)), comptime common.paramsSlot(root));
    try enc.launchThreadgroups(ticket, grid, tg);

    return .{
        .graph_name = common.graphNameFromBundle(bundle),
        .grid = grid,
        .tg = tg,
        .metrics = metrics,
    };
}

pub fn encodeHcAffineQ8G64L2(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: HcAffineQ8G64L2Spec,
) common.DispatchError!common.DispatchResult {
    if (dev.vt.kind != .metal) return error.UnsupportedOperation;
    const facts: op_contract.Facts(HcAffineQ8G64L2Arg) = .init(.{
        .xn = spec.xn.facts(),
        .parts = spec.parts.facts(),
        .up_w = spec.up_w.facts(),
        .up_s = spec.up_s.facts(),
        .up_b = spec.up_b.facts(),
        .mixed = spec.mixed.facts(),
        .inj = if (spec.inj) |t| t.facts() else null,
    });
    const v = try op_contract.validate(&HC_AFFINE_Q8G64_L2_CONTRACT, .metal, &facts, .{
        .inv_hc = spec.inv_hc,
        .no_override = spec.no_override,
    });
    const d = v.dims;
    const no_idx: u8 = switch (d.no) {
        32 => 0,
        64 => 1,
        128 => 2,
        else => unreachable,
    };
    const variant: u8 = (@as(u8, @intFromBool(d.with_inj)) * 3) + no_idx;
    return switch (variant) {
        0 => dispatchVariant(graphs.graph_hc_affine_q8g64_l2_noinj_no32.single, .{ .fn_name_z = fusion_gen.hc_affine_q8g64_l2_noinj_no32_metal_fn, .msl_source = fusion_gen.hc_affine_q8g64_l2_noinj_no32_metal_msl, .math_mode = fusion_gen.hc_affine_q8g64_l2_noinj_no32_metal_math_mode }, dev, cache, enc, v.ticket(), spec, d),
        1 => dispatchVariant(graphs.graph_hc_affine_q8g64_l2_noinj_no64.single, .{ .fn_name_z = fusion_gen.hc_affine_q8g64_l2_noinj_no64_metal_fn, .msl_source = fusion_gen.hc_affine_q8g64_l2_noinj_no64_metal_msl, .math_mode = fusion_gen.hc_affine_q8g64_l2_noinj_no64_metal_math_mode }, dev, cache, enc, v.ticket(), spec, d),
        2 => dispatchVariant(graphs.graph_hc_affine_q8g64_l2_noinj_no128.single, .{ .fn_name_z = fusion_gen.hc_affine_q8g64_l2_noinj_no128_metal_fn, .msl_source = fusion_gen.hc_affine_q8g64_l2_noinj_no128_metal_msl, .math_mode = fusion_gen.hc_affine_q8g64_l2_noinj_no128_metal_math_mode }, dev, cache, enc, v.ticket(), spec, d),
        3 => dispatchVariant(graphs.graph_hc_affine_q8g64_l2_inj_no32.single, .{ .fn_name_z = fusion_gen.hc_affine_q8g64_l2_inj_no32_metal_fn, .msl_source = fusion_gen.hc_affine_q8g64_l2_inj_no32_metal_msl, .math_mode = fusion_gen.hc_affine_q8g64_l2_inj_no32_metal_math_mode }, dev, cache, enc, v.ticket(), spec, d),
        4 => dispatchVariant(graphs.graph_hc_affine_q8g64_l2_inj_no64.single, .{ .fn_name_z = fusion_gen.hc_affine_q8g64_l2_inj_no64_metal_fn, .msl_source = fusion_gen.hc_affine_q8g64_l2_inj_no64_metal_msl, .math_mode = fusion_gen.hc_affine_q8g64_l2_inj_no64_metal_math_mode }, dev, cache, enc, v.ticket(), spec, d),
        5 => dispatchVariant(graphs.graph_hc_affine_q8g64_l2_inj_no128.single, .{ .fn_name_z = fusion_gen.hc_affine_q8g64_l2_inj_no128_metal_fn, .msl_source = fusion_gen.hc_affine_q8g64_l2_inj_no128_metal_msl, .math_mode = fusion_gen.hc_affine_q8g64_l2_inj_no128_metal_math_mode }, dev, cache, enc, v.ticket(), spec, d),
        else => unreachable,
    };
}

test "hc affine_q8g64_l2 contract: validates all variants and fails closed on bad shapes, dtypes, or alias" {
    const base: op_contract.Facts(HcAffineQ8G64L2Arg) = .init(.{
        .xn = common.makeFakeFacts(&.{ 1, 4, 4, 2048 }, .bfloat16, 1),
        .parts = common.makeFakeFacts(&.{ 4, 4, 260 }, .float32, 2),
        .up_w = common.makeFakeFacts(&.{ 8192, 64 }, .uint32, 3),
        .up_s = common.makeFakeFacts(&.{ 8192, 4 }, .bfloat16, 4),
        .up_b = common.makeFakeFacts(&.{ 8192, 4 }, .bfloat16, 5),
        .mixed = common.makeFakeFacts(&.{ 1, 4, 2048 }, .bfloat16, 6),
        .inj = common.makeFakeFacts(&.{ 1, 4, 4, 1 }, .bfloat16, 7),
    });
    const ok = try op_contract.validate(&HC_AFFINE_Q8G64_L2_CONTRACT, .metal, &base, .{});
    try std.testing.expectEqual(@as(u32, 4), ok.dims.m_rows);
    try std.testing.expect(ok.dims.with_inj);
    try std.testing.expectEqual(@as(u32, 128), ok.dims.no);

    // No-inj variant valid
    var no_inj = base;
    no_inj.set(.inj, null);
    const ok_ni = try op_contract.validate(&HC_AFFINE_Q8G64_L2_CONTRACT, .metal, &no_inj, .{ .no_override = 64 });
    try std.testing.expect(!ok_ni.dims.with_inj);
    try std.testing.expectEqual(@as(u32, 64), ok_ni.dims.no);

    // M > 16, bad NO, bad inv_hc, bad weight shape, bad dtype, and alias refused
    var bad_m = base;
    bad_m.set(.parts, common.makeFakeFacts(&.{ 17, 4, 260 }, .float32, 2));
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&HC_AFFINE_Q8G64_L2_CONTRACT, .metal, &bad_m, .{}));
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&HC_AFFINE_Q8G64_L2_CONTRACT, .metal, &base, .{ .no_override = 96 }));
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&HC_AFFINE_Q8G64_L2_CONTRACT, .metal, &base, .{ .inv_hc = 0.0 }));

    var bad_up = base;
    bad_up.set(.up_w, common.makeFakeFacts(&.{ 8192, 128 }, .uint32, 3));
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&HC_AFFINE_Q8G64_L2_CONTRACT, .metal, &bad_up, .{}));

    var bad_dt = base;
    bad_dt.set(.up_w, common.makeFakeFacts(&.{ 8192, 64 }, .int8, 3));
    try std.testing.expectError(error.InvalidDType, op_contract.validate(&HC_AFFINE_Q8G64_L2_CONTRACT, .metal, &bad_dt, .{}));

    var bad_alias = base;
    bad_alias.set(.mixed, common.makeFakeFacts(&.{ 1, 4, 2048 }, .bfloat16, 1));
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&HC_AFFINE_Q8G64_L2_CONTRACT, .metal, &bad_alias, .{}));
}
