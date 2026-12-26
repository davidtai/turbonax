// SPDX-License-Identifier: Apache-2.0
//! Fail-closed Quicksilver CBC runtime dispatch for `tnx_hc_silu_rot_up_mix2_u2v[_inj]`
//! (`HcL2U2vCore`, `HC_MODE == 17`, `U2V_MODE=3`, `UP_JHS=1`, `BM=1..8` x `{no_inj, inj}`,
//! covering all 16 served rows L15..L244; 46,775 calls).
//!
//! ## Ordering contract
//! Runs on a caller-owned single-CommandBuffer `qs.Encoder`. Whenever `down_part`, `n4`, or
//! `inj_part` was written earlier in the same compute encoder (e.g. by `encodeHcL1Fast`),
//! the caller MUST issue `enc.memoryBarrierBuffers()` before calling `encodeHcL2U2v`, and
//! again before any downstream kernel reads `mixed` or `inj`.

const std = @import("std");
const qs = @import("quicksilver");
const fusion = @import("quickgroup_fusion");
const fusion_gen = @import("turbonax_fusion_generated");
const graphs = @import("graphs.zig");
const common = @import("common.zig");

const op_contract = qs.op_contract;

pub const SIMD_WIDTH: u32 = 32;
pub const TG_THREADS: u32 = 256;
pub const SUPPORTED_HC: u32 = graphs.SUPPORTED_HC; // 4
pub const SUPPORTED_HIDDEN: u32 = graphs.SUPPORTED_HIDDEN; // 2048
pub const SUPPORTED_N_DOWN: u32 = graphs.SUPPORTED_N_DOWN; // 256
pub const GRID_X_TGS: u32 = graphs.SUPPORTED_L2_GROUPS; // 128

pub const HcL2U2vSpec = struct {
    /// Down projection partials `[M, n_parts, 256]` (typically `n_parts == 4`), F32, row-contiguous.
    down_part: qs.Tensor,
    /// JHS-transposed up projection weights `[2048, 4, 256]`, I8, row-contiguous (pre-transpose `[4, 2048, 256]` and flat `[8192, 256]` are refused).
    up_q: qs.Tensor,
    /// JHS-transposed up projection scales `[2048, 4]`, F32, row-contiguous (pre-transpose `[4, 2048]` and flat `[8192]` are refused).
    up_s: qs.Tensor,
    /// Normalized streams `[1, M, 4, 2048]` or `[M, 4, 2048]`, BF16, row-contiguous.
    n4: qs.Tensor,
    /// Optional inject partials `[M, 4, 4]` (or `[M, 4, 32]`), F32, row-contiguous.
    inj_part: ?qs.Tensor = null,
    /// Mixed hidden output `[1, M, 2048]` or `[M, 2048]`, BF16, row-contiguous, non-aliasing.
    mixed: qs.Tensor,
    /// Optional reduced branch inject weights `[1, M, 4, 1]` or `[M, 4]`, BF16, required iff `inj_part != null`.
    inj: ?qs.Tensor = null,
    /// Explicit BM tile (`1..8` dividing `M`; `null` selects the same auto rule as v1: `M` for `M<=8`, else largest of 8/4/2/1 dividing `M`).
    bm_override: ?u32 = null,
};

pub const HcL2Arg = enum(u8) { down_part, up_q, up_s, n4, inj_part, mixed, inj };

pub const HcL2Dims = struct {
    m_rows: u32,
    n_parts: u32,
    inj_dim2: u32,
    bm: u32,
    with_inj: bool,
};

fn autoBm(m: u32) u32 {
    if (m <= 8) return m;
    if ((m % 8) == 0) return 8;
    if ((m % 4) == 0) return 4;
    if ((m % 2) == 0) return 2;
    return 1;
}

fn validateHcL2Dims(
    facts: *const op_contract.Facts(HcL2Arg),
    bm_override: ?u32,
) op_contract.Error!op_contract.Need(HcL2Arg, HcL2Dims) {
    const dpf = facts.get(.down_part) orelse return error.InvalidShape;
    const uqf = facts.get(.up_q) orelse return error.InvalidShape;
    const usf = facts.get(.up_s) orelse return error.InvalidShape;
    const n4f = facts.get(.n4) orelse return error.InvalidShape;
    const mxf = facts.get(.mixed) orelse return error.InvalidShape;

    const m = try op_contract.checkedPosDimU32(dpf.shape[0]);
    if (m > graphs.SUPPORTED_L2_MAX_BM) return error.InvalidShape;
    const n_parts = try op_contract.checkedPosDimU32(dpf.shape[1]);
    if (n_parts != SUPPORTED_HC) return error.InvalidShape;
    if (dpf.shape[2] != SUPPORTED_N_DOWN) return error.InvalidShape;
    const m_i: i32 = @intCast(m);

    if (!op_contract.isByteOffsetAligned(dpf, 16) or !op_contract.isByteOffsetAligned(uqf, 16)) {
        return error.InvalidShape;
    }

    // JHS-transposed up_q `[2048, 4, 256]` and up_s `[2048, 4]` ONLY;
    // refuse flat `[8192, 256]` / `[8192]` and pre-transpose `[4, 2048, 256]` / `[4, 2048]`.
    if (uqf.ndim != 3 or uqf.shape[0] != SUPPORTED_HIDDEN or uqf.shape[1] != SUPPORTED_HC or uqf.shape[2] != SUPPORTED_N_DOWN) {
        return error.InvalidShape;
    }
    if (usf.ndim != 2 or usf.shape[0] != SUPPORTED_HIDDEN or usf.shape[1] != SUPPORTED_HC) {
        return error.InvalidShape;
    }

    if (n4f.ndim == 3) {
        if (n4f.shape[0] != m_i or n4f.shape[1] != SUPPORTED_HC or n4f.shape[2] != SUPPORTED_HIDDEN) return error.InvalidShape;
    } else if (n4f.ndim == 4) {
        if (n4f.shape[0] != 1 or n4f.shape[1] != m_i or n4f.shape[2] != SUPPORTED_HC or n4f.shape[3] != SUPPORTED_HIDDEN) return error.InvalidShape;
    } else return error.InvalidShape;

    if (mxf.ndim == 2) {
        if (mxf.shape[0] != m_i or mxf.shape[1] != SUPPORTED_HIDDEN) return error.InvalidShape;
    } else if (mxf.ndim == 3) {
        if (mxf.shape[0] != 1 or mxf.shape[1] != m_i or mxf.shape[2] != SUPPORTED_HIDDEN) return error.InvalidShape;
    } else return error.InvalidShape;

    const has_ip = facts.get(.inj_part) != null;
    const has_ij = facts.get(.inj) != null;
    if (has_ip != has_ij) return error.InvalidShape;
    var inj_dim2: u32 = SUPPORTED_HC;
    if (has_ip) {
        const ipf = facts.get(.inj_part).?;
        if (ipf.shape[0] != m_i or ipf.shape[1] != SUPPORTED_HC) return error.InvalidShape;
        inj_dim2 = try op_contract.checkedPosDimU32(ipf.shape[2]);
        if (inj_dim2 != SUPPORTED_HC) return error.InvalidShape;

        const ijf = facts.get(.inj).?;
        if (ijf.ndim == 2) {
            if (ijf.shape[0] != m_i or ijf.shape[1] != SUPPORTED_HC) return error.InvalidShape;
        } else if (ijf.ndim == 3) {
            if (ijf.shape[0] != 1 or ijf.shape[1] != m_i or ijf.shape[2] != SUPPORTED_HC) return error.InvalidShape;
        } else if (ijf.ndim == 4) {
            if (ijf.shape[0] != 1 or ijf.shape[1] != m_i or ijf.shape[2] != SUPPORTED_HC or ijf.shape[3] != 1) return error.InvalidShape;
        } else return error.InvalidShape;
    }

    // Matches v1 `hc.zig:1552-1560`: U2V serves M in 1..8 with BM == M.
    const bm = bm_override orelse m;
    if (bm != m) return error.InvalidShape;

    return .{
        .dims = .{
            .m_rows = m,
            .n_parts = n_parts,
            .inj_dim2 = inj_dim2,
            .bm = bm,
            .with_inj = has_ip,
        },
        .elems = .init(.{
            .down_part = try op_contract.checkedMulU64(try op_contract.checkedMulU64(m, n_parts), SUPPORTED_N_DOWN),
            .up_q = @as(u64, SUPPORTED_HC) * SUPPORTED_HIDDEN * SUPPORTED_N_DOWN,
            .up_s = @as(u64, SUPPORTED_HC) * SUPPORTED_HIDDEN,
            .n4 = try op_contract.checkedMulU64(m, @as(u64, SUPPORTED_HC) * SUPPORTED_HIDDEN),
            .inj_part = if (has_ip) try op_contract.checkedMulU64(m, @as(u64, SUPPORTED_HC) * inj_dim2) else 0,
            .mixed = try op_contract.checkedMulU64(m, SUPPORTED_HIDDEN),
            .inj = if (has_ip) try op_contract.checkedMulU64(m, SUPPORTED_HC) else 0,
        }),
    };
}

fn roArg(rank: op_contract.Rank, dt: op_contract.DType, req: bool) op_contract.ArgContract(common.Route) {
    return .{ .role = .buffer_ro, .required = req, .rank = rank, .dtypes = op_contract.DTypeSet.only(dt), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null };
}

fn woArg(rank: op_contract.Rank, dt: op_contract.DType, req: bool) op_contract.ArgContract(common.Route) {
    return .{ .role = .buffer_wo, .required = req, .rank = rank, .dtypes = op_contract.DTypeSet.only(dt), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null };
}

pub const HC_L2_U2V_CONTRACT: op_contract.OpContract(HcL2Arg, common.Route, ?u32, HcL2Dims) = .{
    .args = .init(.{
        .down_part = roArg(op_contract.Rank.exact(3), .float32, true),
        .up_q = roArg(op_contract.Rank.exact(3), .int8, true),
        .up_s = roArg(op_contract.Rank.exact(2), .float32, true),
        .n4 = roArg(op_contract.Rank.range(3, 4), .bfloat16, true),
        .inj_part = roArg(op_contract.Rank.exact(3), .float32, false),
        .mixed = woArg(op_contract.Rank.range(2, 3), .bfloat16, true),
        .inj = woArg(op_contract.Rank.range(2, 4), .bfloat16, false),
    }),
    .kernels = .init(.{
        .metal = &.{
            fusion_gen.hc_l2_u2v_bm1_metal_fn,
            fusion_gen.hc_l2_u2v_bm2_metal_fn,
            fusion_gen.hc_l2_u2v_bm3_metal_fn,
            fusion_gen.hc_l2_u2v_bm4_metal_fn,
            fusion_gen.hc_l2_u2v_bm5_metal_fn,
            fusion_gen.hc_l2_u2v_bm6_metal_fn,
            fusion_gen.hc_l2_u2v_bm7_metal_fn,
            fusion_gen.hc_l2_u2v_bm8_metal_fn,
            fusion_gen.hc_l2_u2v_bm1_inj_metal_fn,
            fusion_gen.hc_l2_u2v_bm2_inj_metal_fn,
            fusion_gen.hc_l2_u2v_bm3_inj_metal_fn,
            fusion_gen.hc_l2_u2v_bm4_inj_metal_fn,
            fusion_gen.hc_l2_u2v_bm5_inj_metal_fn,
            fusion_gen.hc_l2_u2v_bm6_inj_metal_fn,
            fusion_gen.hc_l2_u2v_bm7_inj_metal_fn,
            fusion_gen.hc_l2_u2v_bm8_inj_metal_fn,
        },
    }),
    .dims = validateHcL2Dims,
};

fn bundleFor(bm: u32, with_inj: bool) qs.KernelBundle {
    if (!with_inj) {
        return switch (bm) {
            1 => .{ .fn_name_z = fusion_gen.hc_l2_u2v_bm1_metal_fn, .msl_source = fusion_gen.hc_l2_u2v_bm1_metal_msl, .math_mode = fusion_gen.hc_l2_u2v_bm1_metal_math_mode },
            2 => .{ .fn_name_z = fusion_gen.hc_l2_u2v_bm2_metal_fn, .msl_source = fusion_gen.hc_l2_u2v_bm2_metal_msl, .math_mode = fusion_gen.hc_l2_u2v_bm2_metal_math_mode },
            3 => .{ .fn_name_z = fusion_gen.hc_l2_u2v_bm3_metal_fn, .msl_source = fusion_gen.hc_l2_u2v_bm3_metal_msl, .math_mode = fusion_gen.hc_l2_u2v_bm3_metal_math_mode },
            4 => .{ .fn_name_z = fusion_gen.hc_l2_u2v_bm4_metal_fn, .msl_source = fusion_gen.hc_l2_u2v_bm4_metal_msl, .math_mode = fusion_gen.hc_l2_u2v_bm4_metal_math_mode },
            5 => .{ .fn_name_z = fusion_gen.hc_l2_u2v_bm5_metal_fn, .msl_source = fusion_gen.hc_l2_u2v_bm5_metal_msl, .math_mode = fusion_gen.hc_l2_u2v_bm5_metal_math_mode },
            6 => .{ .fn_name_z = fusion_gen.hc_l2_u2v_bm6_metal_fn, .msl_source = fusion_gen.hc_l2_u2v_bm6_metal_msl, .math_mode = fusion_gen.hc_l2_u2v_bm6_metal_math_mode },
            7 => .{ .fn_name_z = fusion_gen.hc_l2_u2v_bm7_metal_fn, .msl_source = fusion_gen.hc_l2_u2v_bm7_metal_msl, .math_mode = fusion_gen.hc_l2_u2v_bm7_metal_math_mode },
            8 => .{ .fn_name_z = fusion_gen.hc_l2_u2v_bm8_metal_fn, .msl_source = fusion_gen.hc_l2_u2v_bm8_metal_msl, .math_mode = fusion_gen.hc_l2_u2v_bm8_metal_math_mode },
            else => unreachable,
        };
    }
    return switch (bm) {
        1 => .{ .fn_name_z = fusion_gen.hc_l2_u2v_bm1_inj_metal_fn, .msl_source = fusion_gen.hc_l2_u2v_bm1_inj_metal_msl, .math_mode = fusion_gen.hc_l2_u2v_bm1_inj_metal_math_mode },
        2 => .{ .fn_name_z = fusion_gen.hc_l2_u2v_bm2_inj_metal_fn, .msl_source = fusion_gen.hc_l2_u2v_bm2_inj_metal_msl, .math_mode = fusion_gen.hc_l2_u2v_bm2_inj_metal_math_mode },
        3 => .{ .fn_name_z = fusion_gen.hc_l2_u2v_bm3_inj_metal_fn, .msl_source = fusion_gen.hc_l2_u2v_bm3_inj_metal_msl, .math_mode = fusion_gen.hc_l2_u2v_bm3_inj_metal_math_mode },
        4 => .{ .fn_name_z = fusion_gen.hc_l2_u2v_bm4_inj_metal_fn, .msl_source = fusion_gen.hc_l2_u2v_bm4_inj_metal_msl, .math_mode = fusion_gen.hc_l2_u2v_bm4_inj_metal_math_mode },
        5 => .{ .fn_name_z = fusion_gen.hc_l2_u2v_bm5_inj_metal_fn, .msl_source = fusion_gen.hc_l2_u2v_bm5_inj_metal_msl, .math_mode = fusion_gen.hc_l2_u2v_bm5_inj_metal_math_mode },
        6 => .{ .fn_name_z = fusion_gen.hc_l2_u2v_bm6_inj_metal_fn, .msl_source = fusion_gen.hc_l2_u2v_bm6_inj_metal_msl, .math_mode = fusion_gen.hc_l2_u2v_bm6_inj_metal_math_mode },
        7 => .{ .fn_name_z = fusion_gen.hc_l2_u2v_bm7_inj_metal_fn, .msl_source = fusion_gen.hc_l2_u2v_bm7_inj_metal_msl, .math_mode = fusion_gen.hc_l2_u2v_bm7_inj_metal_math_mode },
        8 => .{ .fn_name_z = fusion_gen.hc_l2_u2v_bm8_inj_metal_fn, .msl_source = fusion_gen.hc_l2_u2v_bm8_inj_metal_msl, .math_mode = fusion_gen.hc_l2_u2v_bm8_inj_metal_math_mode },
        else => unreachable,
    };
}

pub fn buildHcL2U2vFnConstants(with_inj: bool, n_parts: u32, inj_dim2: u32) qs.Error!qs.FnConstants {
    comptime {
        for ([_]fusion.tree.Root{
            graphs.graph_hc_l2_u2v_bm1.single,
            graphs.graph_hc_l2_u2v_bm8.single,
        }) |r| {
            if (fusion.params.fnConstSlot(r, "n_parts") != 0) {
                @compileError("HcL2U2vCore (no_inj) fn_const_params slot mismatch");
            }
        }
        for ([_]fusion.tree.Root{
            graphs.graph_hc_l2_u2v_bm1_inj.single,
            graphs.graph_hc_l2_u2v_bm8_inj.single,
        }) |r| {
            if (fusion.params.fnConstSlot(r, "n_parts") != 0 or fusion.params.fnConstSlot(r, "inj_dim2") != 1) {
                @compileError("HcL2U2vCore (with_inj) fn_const_params slot mismatch");
            }
        }
    }
    var fc: qs.FnConstants = .{};
    if (with_inj) {
        try fusion.params.putFnConst(graphs.graph_hc_l2_u2v_bm1_inj.single, "n_parts", &fc, n_parts);
        try fusion.params.putFnConst(graphs.graph_hc_l2_u2v_bm1_inj.single, "inj_dim2", &fc, inj_dim2);
    } else {
        try fusion.params.putFnConst(graphs.graph_hc_l2_u2v_bm1.single, "n_parts", &fc, n_parts);
    }
    return fc;
}

/// Pre-compiles and caches the `(n_parts[, inj_dim2])`-specialized `HcL2U2vCore` Metal pipeline
/// for `(bm, with_inj)` at model load.
pub fn prewarmHcL2U2vFc(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    bm: u32,
    with_inj: bool,
    n_parts: u32,
    inj_dim2: u32,
) common.DispatchError!qs.Pipeline {
    if (dev.vt.kind != .metal) return error.UnsupportedOperation;
    if (bm == 0 or bm > graphs.SUPPORTED_L2_MAX_BM) return error.InvalidShape;
    if (n_parts != SUPPORTED_HC or (with_inj and inj_dim2 != SUPPORTED_HC)) return error.InvalidShape;
    const bundle = bundleFor(bm, with_inj);
    const fc = try buildHcL2U2vFnConstants(with_inj, n_parts, inj_dim2);
    const pso = try cache.getOrCompileBundleFc(dev, bundle, &fc);
    if (pso.simd_width != SIMD_WIDTH or pso.max_tg_threads < TG_THREADS) return error.OccupancyFloorFailed;
    return pso;
}

fn encodeHcL2U2vImpl(
    comptime require_fc: bool,
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: HcL2U2vSpec,
) common.DispatchError!common.DispatchResult {
    if (dev.vt.kind != .metal) return error.UnsupportedOperation;
    const facts: op_contract.Facts(HcL2Arg) = .init(.{
        .down_part = spec.down_part.facts(),
        .up_q = spec.up_q.facts(),
        .up_s = spec.up_s.facts(),
        .n4 = spec.n4.facts(),
        .inj_part = if (spec.inj_part) |t| t.facts() else null,
        .mixed = spec.mixed.facts(),
        .inj = if (spec.inj) |t| t.facts() else null,
    });
    const v = try op_contract.validate(&HC_L2_U2V_CONTRACT, .metal, &facts, spec.bm_override);
    const d = v.dims;
    const bundle = bundleFor(d.bm, d.with_inj);
    const p: graphs.HcL2U2vParams = .{ .n_parts = d.n_parts, .inj_dim2 = d.inj_dim2 };
    const grid: [3]u32 = .{ GRID_X_TGS, d.m_rows / d.bm, 1 };
    const tg: [3]u32 = .{ TG_THREADS, 1, 1 };

    const pso = if (d.with_inj) blk: {
        const root = graphs.graph_hc_l2_u2v_bm1_inj.single;
        const pso_sel = if (comptime require_fc) fc_blk: {
            const fc = try buildHcL2U2vFnConstants(true, d.n_parts, d.inj_dim2);
            break :fc_blk try fusion.params.requireAndBindSpecialized(root, dev, cache, enc, v.ticket(), bundle, &fc, &p);
        } else rt_blk: {
            const pso_rt = try cache.getOrCompileBundle(dev, bundle);
            try enc.bindPipeline(v.ticket(), pso_rt);
            try enc.setValue(graphs.HcL2U2vParams, &p, comptime common.paramsSlot(root));
            break :rt_blk pso_rt;
        };
        try enc.setTensorReadOnly(spec.down_part, comptime common.bufSlot(root, "down_part"));
        try enc.setTensorReadOnly(spec.up_q, comptime common.bufSlot(root, "up_q"));
        try enc.setTensorReadOnly(spec.up_s, comptime common.bufSlot(root, "up_s"));
        try enc.setTensorReadOnly(spec.n4, comptime common.bufSlot(root, "n4"));
        try enc.setTensorReadOnly(spec.inj_part.?, comptime common.bufSlot(root, "inj_part"));
        try enc.setTensor(spec.mixed, comptime common.bufSlot(root, "mixed"));
        try enc.setTensor(spec.inj.?, comptime common.bufSlot(root, "inj"));
        break :blk pso_sel;
    } else blk: {
        const root = graphs.graph_hc_l2_u2v_bm1.single;
        const pso_sel = if (comptime require_fc) fc_blk: {
            const fc = try buildHcL2U2vFnConstants(false, d.n_parts, 0);
            break :fc_blk try fusion.params.requireAndBindSpecialized(root, dev, cache, enc, v.ticket(), bundle, &fc, &p);
        } else rt_blk: {
            const pso_rt = try cache.getOrCompileBundle(dev, bundle);
            try enc.bindPipeline(v.ticket(), pso_rt);
            try enc.setValue(graphs.HcL2U2vParams, &p, comptime common.paramsSlot(root));
            break :rt_blk pso_rt;
        };
        try enc.setTensorReadOnly(spec.down_part, comptime common.bufSlot(root, "down_part"));
        try enc.setTensorReadOnly(spec.up_q, comptime common.bufSlot(root, "up_q"));
        try enc.setTensorReadOnly(spec.up_s, comptime common.bufSlot(root, "up_s"));
        try enc.setTensorReadOnly(spec.n4, comptime common.bufSlot(root, "n4"));
        try enc.setTensor(spec.mixed, comptime common.bufSlot(root, "mixed"));
        break :blk pso_sel;
    };
    const metrics: common.PsoMetrics = .{
        .max_total_threads_per_threadgroup = pso.max_tg_threads,
        .thread_execution_width = pso.simd_width,
        .static_tg_memory_bytes = d.bm * 256 * 2,
    };
    if (metrics.thread_execution_width != SIMD_WIDTH) return error.OccupancyFloorFailed;
    if (metrics.max_total_threads_per_threadgroup < TG_THREADS) return error.OccupancyFloorFailed;
    try enc.launchThreadgroups(v.ticket(), grid, tg);

    return .{
        .graph_name = common.graphNameFromBundle(bundle),
        .grid = grid,
        .tg = tg,
        .metrics = metrics,
    };
}

/// Encodes unspecialized runtime-Params `HcL2U2vCore`.
pub fn encodeHcL2U2v(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: HcL2U2vSpec,
) common.DispatchError!common.DispatchResult {
    return encodeHcL2U2vImpl(false, dev, cache, enc, spec);
}

/// Fail-closed request-path dispatch for prewarmed `(n_parts, inj_dim2)`-specialized `HcL2U2vCore`.
/// Returns `Error.PipelineNotPrepared` if missing; never falls back.
pub fn encodeHcL2U2vFc(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: HcL2U2vSpec,
) common.DispatchError!common.DispatchResult {
    return encodeHcL2U2vImpl(true, dev, cache, enc, spec);
}

test "hc l2_u2v contract: validates BM=1..8 with/without inj and rejects bad bm or partial inj" {
    const base: op_contract.Facts(HcL2Arg) = .init(.{
        .down_part = common.makeFakeFacts(&.{ 5, 4, 256 }, .float32, 1),
        .up_q = common.makeFakeFacts(&.{ 2048, 4, 256 }, .int8, 2),
        .up_s = common.makeFakeFacts(&.{ 2048, 4 }, .float32, 3),
        .n4 = common.makeFakeFacts(&.{ 1, 5, 4, 2048 }, .bfloat16, 4),
        .inj_part = common.makeFakeFacts(&.{ 5, 4, 4 }, .float32, 5),
        .mixed = common.makeFakeFacts(&.{ 1, 5, 2048 }, .bfloat16, 6),
        .inj = common.makeFakeFacts(&.{ 1, 5, 4, 1 }, .bfloat16, 7),
    });
    const ok = try op_contract.validate(&HC_L2_U2V_CONTRACT, .metal, &base, null);
    try std.testing.expectEqual(@as(u32, 5), ok.dims.bm);
    try std.testing.expect(ok.dims.with_inj);

    // Reject pre-transpose [4, 2048] / flat [8192] up_s, flat [8192, 256] / pre-transpose [4, 2048, 256] up_q,
    // M > 8, n_parts != 4, inj_dim2 != 4, bad bm, or partial inj.
    var bad_ups = base;
    bad_ups.set(.up_s, common.makeFakeFacts(&.{ 4, 2048 }, .float32, 3));
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&HC_L2_U2V_CONTRACT, .metal, &bad_ups, null));
    var bad_ups_flat = base;
    bad_ups_flat.set(.up_s, common.makeFakeFacts(&.{8192}, .float32, 3));
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&HC_L2_U2V_CONTRACT, .metal, &bad_ups_flat, null));
    var bad_upq_flat = base;
    bad_upq_flat.set(.up_q, common.makeFakeFacts(&.{ 8192, 256 }, .int8, 2));
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&HC_L2_U2V_CONTRACT, .metal, &bad_upq_flat, null));
    var bad_upq_hs = base;
    bad_upq_hs.set(.up_q, common.makeFakeFacts(&.{ 4, 2048, 256 }, .int8, 2));
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&HC_L2_U2V_CONTRACT, .metal, &bad_upq_hs, null));
    var bad_m = base;
    bad_m.set(.down_part, common.makeFakeFacts(&.{ 9, 4, 256 }, .float32, 1));
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&HC_L2_U2V_CONTRACT, .metal, &bad_m, null));
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&HC_L2_U2V_CONTRACT, .metal, &base, 4));
    var bad_inj = base;
    bad_inj.set(.inj, null);
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&HC_L2_U2V_CONTRACT, .metal, &bad_inj, null));
}
