// SPDX-License-Identifier: Apache-2.0
//! Fail-closed Quicksilver CBC runtime dispatch for `HcAffineQ8G64L1Core`
//! (12 composable KGDAG graphs: `{no_write, write} x {no_inj, inj} x rps in {1, 2, 4}`).
//!
//! ## Ordering contract
//! Runs on a caller-owned single-CommandBuffer `qs.Encoder`. Whenever `h_in`, `prev_out`, or
//! `prev_inj` was written earlier in the same compute encoder, the caller MUST issue
//! `enc.memoryBarrierBuffers()` before calling `encodeHcAffineQ8G64L1`, and again before
//! `encodeHcAffineQ8G64L2` (or any downstream kernel) reads `h_next`, `xn`, or `parts`.

const std = @import("std");
const qs = @import("quicksilver");
const fusion_gen = @import("turbonax_fusion_generated");
const graphs = @import("graphs.zig");
const common = @import("common.zig");

const op_contract = qs.op_contract;

pub const SIMD_WIDTH: u32 = 32;
pub const TG_THREADS: u32 = graphs.AFFINE_Q8G64_L1_TG_THREADS; // 256
pub const SUPPORTED_HC: u32 = graphs.SUPPORTED_HC; // 4
pub const SUPPORTED_HIDDEN: u32 = graphs.SUPPORTED_HIDDEN; // 2048
pub const SUPPORTED_K: u32 = graphs.SUPPORTED_K; // 8192
pub const SUPPORTED_N_DOWN: u32 = graphs.SUPPORTED_N_DOWN; // 256
pub const GROUP_SIZE: u32 = graphs.AFFINE_Q8G64_GROUP_SIZE; // 64
pub const PACK_FACTOR: u32 = graphs.AFFINE_Q8G64_PACK_FACTOR; // 4
pub const PARTS_COLS: u32 = graphs.AFFINE_Q8G64_PARTS_COLS; // 260
pub const MAX_M_ROWS: u32 = graphs.AFFINE_Q8G64_MAX_M; // 16

pub const HcAffineQ8G64L1Spec = struct {
    /// Residual streams `[1, M, 8192]`, `[M, 8192]`, `[M, 4, 2048]`, or `[1, M, 4, 2048]`, BF16.
    h_in: qs.Tensor,
    /// Per-stream RMSNorm weights `[8192]` or `[4, 2048]`, BF16.
    norm_w: qs.Tensor,
    /// Packed affine 8-bit down weights `[256, 2048]`, U32.
    down_w: qs.Tensor,
    /// Affine G64 down scales `[256, 128]`, BF16.
    down_s: qs.Tensor,
    /// Affine G64 down biases `[256, 128]`, BF16.
    down_b: qs.Tensor,
    /// Optional packed affine 8-bit inject weights `[4, 2048]`, U32 (all 3 inject tensors or none).
    inject_w: ?qs.Tensor = null,
    /// Optional affine G64 inject scales `[4, 128]`, BF16.
    inject_s: ?qs.Tensor = null,
    /// Optional affine G64 inject biases `[4, 128]`, BF16.
    inject_b: ?qs.Tensor = null,
    /// Optional deferred previous branch output `[M, 2048]` or `[1, M, 2048]`, BF16.
    prev_out: ?qs.Tensor = null,
    /// Optional deferred previous inject gate `[M, 4]`, `[1, M, 4]`, `[1, M, 4, 1]`, or `[4]` (M==1), BF16.
    prev_inj: ?qs.Tensor = null,
    /// Optional updated residual stream output (required iff `prev_out != null`), non-aliasing.
    h_next: ?qs.Tensor = null,
    /// Normalized streams output `[M, 8192]`, `[1, M, 8192]`, `[M, 4, 2048]`, or `[1, M, 4, 2048]`, BF16, non-aliasing.
    xn: qs.Tensor,
    /// Per-stream K-slice partials `[M, 4, 260]`, F32, non-aliasing.
    parts: qs.Tensor,
    /// RMSNorm epsilon (default `1e-6f`).
    eps: f32 = @bitCast(graphs.SUPPORTED_EPS_BITS),
    /// Additive offset applied to `norm_w` in FP32 (`1.0f` for raw delta checkpoint weights, `0.0f` if pre-added).
    norm_add: f32 = 1.0,
    /// Optional explicit rows-per-simdgroup override (`1`, `2`, or `4`; `null` selects auto heuristic).
    rps_override: ?u32 = null,
};

pub const HcAffineQ8G64L1Extra = struct {
    eps: f32 = @bitCast(graphs.SUPPORTED_EPS_BITS),
    norm_add: f32 = 1.0,
    rps_override: ?u32 = null,
};

pub const HcAffineQ8G64L1Arg = enum(u8) {
    h_in,
    norm_w,
    down_w,
    down_s,
    down_b,
    inject_w,
    inject_s,
    inject_b,
    prev_out,
    prev_inj,
    h_next,
    xn,
    parts,
};

pub const HcAffineQ8G64L1Dims = struct {
    m_rows: u32,
    with_write: bool,
    with_inj: bool,
    rps: u32,
};

pub fn autoRps(m: u32) u32 {
    if (m <= 1) return 1;
    if (m <= 3) return 2;
    return 4;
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

fn checkPrevOutShape(f: op_contract.ArgFacts, m: u32) op_contract.Error!void {
    const m_i: i32 = @intCast(m);
    if (f.ndim == 2) {
        if (f.shape[0] != m_i or f.shape[1] != SUPPORTED_HIDDEN) return error.InvalidShape;
    } else if (f.ndim == 3) {
        if (f.shape[0] != 1 or f.shape[1] != m_i or f.shape[2] != SUPPORTED_HIDDEN) return error.InvalidShape;
    } else return error.InvalidShape;
}

fn checkPrevInjShape(f: op_contract.ArgFacts, m: u32) op_contract.Error!void {
    const m_i: i32 = @intCast(m);
    if (f.ndim == 1) {
        if (m != 1 or f.shape[0] != SUPPORTED_HC) return error.InvalidShape;
    } else if (f.ndim == 2) {
        if (f.shape[0] != m_i or f.shape[1] != SUPPORTED_HC) return error.InvalidShape;
    } else if (f.ndim == 3) {
        if (f.shape[0] != 1 or f.shape[1] != m_i or f.shape[2] != SUPPORTED_HC) return error.InvalidShape;
    } else if (f.ndim == 4) {
        if (f.shape[0] != 1 or f.shape[1] != m_i or f.shape[2] != SUPPORTED_HC or f.shape[3] != 1) return error.InvalidShape;
    } else return error.InvalidShape;
}

fn validateL1Dims(
    facts: *const op_contract.Facts(HcAffineQ8G64L1Arg),
    extra: HcAffineQ8G64L1Extra,
) op_contract.Error!op_contract.Need(HcAffineQ8G64L1Arg, HcAffineQ8G64L1Dims) {
    if (!std.math.isFinite(extra.eps) or extra.eps <= 0.0) return error.InvalidShape;
    if (!std.math.isFinite(extra.norm_add)) return error.InvalidShape;

    const hf = facts.get(.h_in) orelse return error.InvalidShape;
    const nwf = facts.get(.norm_w) orelse return error.InvalidShape;
    const dwf = facts.get(.down_w) orelse return error.InvalidShape;
    const dsf = facts.get(.down_s) orelse return error.InvalidShape;
    const dbf = facts.get(.down_b) orelse return error.InvalidShape;
    const xnf = facts.get(.xn) orelse return error.InvalidShape;
    const pf = facts.get(.parts) orelse return error.InvalidShape;

    const m = try parseStreamRows(hf);
    if (m > MAX_M_ROWS) return error.InvalidShape;
    const m_i: i32 = @intCast(m);

    if (nwf.ndim == 1) {
        if (nwf.shape[0] != SUPPORTED_K) return error.InvalidShape;
    } else if (nwf.ndim == 2) {
        if (nwf.shape[0] != SUPPORTED_HC or nwf.shape[1] != SUPPORTED_HIDDEN) return error.InvalidShape;
    } else return error.InvalidShape;

    const packed_k: i32 = @intCast(SUPPORTED_K / PACK_FACTOR); // 2048
    const groups_k: i32 = @intCast(SUPPORTED_K / GROUP_SIZE); // 128
    if (dwf.shape[0] != SUPPORTED_N_DOWN or dwf.shape[1] != packed_k) return error.InvalidShape;
    if (dsf.shape[0] != SUPPORTED_N_DOWN or dsf.shape[1] != groups_k) return error.InvalidShape;
    if (dbf.shape[0] != SUPPORTED_N_DOWN or dbf.shape[1] != groups_k) return error.InvalidShape;

    const has_iw = facts.get(.inject_w) != null;
    const has_is = facts.get(.inject_s) != null;
    const has_ib = facts.get(.inject_b) != null;
    if (has_iw != has_is or has_iw != has_ib) return error.InvalidShape;
    const with_inj = has_iw;
    if (with_inj) {
        const iwf = facts.get(.inject_w).?;
        const isf = facts.get(.inject_s).?;
        const ibf = facts.get(.inject_b).?;
        if (iwf.shape[0] != SUPPORTED_HC or iwf.shape[1] != packed_k) return error.InvalidShape;
        if (isf.shape[0] != SUPPORTED_HC or isf.shape[1] != groups_k) return error.InvalidShape;
        if (ibf.shape[0] != SUPPORTED_HC or ibf.shape[1] != groups_k) return error.InvalidShape;
    }

    const has_po = facts.get(.prev_out) != null;
    const has_pi = facts.get(.prev_inj) != null;
    const has_hn = facts.get(.h_next) != null;
    if (has_po != has_pi or has_po != has_hn) return error.InvalidShape;
    const with_write = has_po;
    if (with_write) {
        try checkPrevOutShape(facts.get(.prev_out).?, m);
        try checkPrevInjShape(facts.get(.prev_inj).?, m);
        const hn_m = try parseStreamRows(facts.get(.h_next).?);
        if (hn_m != m) return error.InvalidShape;
    }

    const xn_m = try parseStreamRows(xnf);
    if (xn_m != m) return error.InvalidShape;
    if (pf.shape[0] != m_i or pf.shape[1] != SUPPORTED_HC or pf.shape[2] != PARTS_COLS) return error.InvalidShape;

    const rps = extra.rps_override orelse autoRps(m);
    if (rps != 1 and rps != 2 and rps != 4) return error.InvalidShape;

    const k_elems = try op_contract.checkedMulU64(m, SUPPORTED_K);
    const down_w_elems: u64 = @as(u64, SUPPORTED_N_DOWN) * (SUPPORTED_K / PACK_FACTOR);
    const down_g_elems: u64 = @as(u64, SUPPORTED_N_DOWN) * (SUPPORTED_K / GROUP_SIZE);
    const inj_w_elems: u64 = @as(u64, SUPPORTED_HC) * (SUPPORTED_K / PACK_FACTOR);
    const inj_g_elems: u64 = @as(u64, SUPPORTED_HC) * (SUPPORTED_K / GROUP_SIZE);

    return .{
        .dims = .{
            .m_rows = m,
            .with_write = with_write,
            .with_inj = with_inj,
            .rps = rps,
        },
        .elems = .init(.{
            .h_in = k_elems,
            .norm_w = SUPPORTED_K,
            .down_w = down_w_elems,
            .down_s = down_g_elems,
            .down_b = down_g_elems,
            .inject_w = if (with_inj) inj_w_elems else 0,
            .inject_s = if (with_inj) inj_g_elems else 0,
            .inject_b = if (with_inj) inj_g_elems else 0,
            .prev_out = if (with_write) try op_contract.checkedMulU64(m, SUPPORTED_HIDDEN) else 0,
            .prev_inj = if (with_write) try op_contract.checkedMulU64(m, SUPPORTED_HC) else 0,
            .h_next = if (with_write) k_elems else 0,
            .xn = k_elems,
            .parts = try op_contract.checkedMulU64(m, @as(u64, SUPPORTED_HC) * PARTS_COLS),
        }),
    };
}

fn roArg(rank: op_contract.Rank, dt: op_contract.DType, req: bool) op_contract.ArgContract(common.Route) {
    return .{ .role = .buffer_ro, .required = req, .rank = rank, .dtypes = op_contract.DTypeSet.only(dt), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null };
}

fn woArg(rank: op_contract.Rank, dt: op_contract.DType, req: bool) op_contract.ArgContract(common.Route) {
    return .{ .role = .buffer_wo, .required = req, .rank = rank, .dtypes = op_contract.DTypeSet.only(dt), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null };
}

pub const HC_AFFINE_Q8G64_L1_CONTRACT: op_contract.OpContract(
    HcAffineQ8G64L1Arg,
    common.Route,
    HcAffineQ8G64L1Extra,
    HcAffineQ8G64L1Dims,
) = .{
    .args = .init(.{
        .h_in = roArg(op_contract.Rank.range(2, 4), .bfloat16, true),
        .norm_w = roArg(op_contract.Rank.range(1, 2), .bfloat16, true),
        .down_w = roArg(op_contract.Rank.exact(2), .uint32, true),
        .down_s = roArg(op_contract.Rank.exact(2), .bfloat16, true),
        .down_b = roArg(op_contract.Rank.exact(2), .bfloat16, true),
        .inject_w = roArg(op_contract.Rank.exact(2), .uint32, false),
        .inject_s = roArg(op_contract.Rank.exact(2), .bfloat16, false),
        .inject_b = roArg(op_contract.Rank.exact(2), .bfloat16, false),
        .prev_out = roArg(op_contract.Rank.range(2, 3), .bfloat16, false),
        .prev_inj = roArg(op_contract.Rank.range(1, 4), .bfloat16, false),
        .h_next = woArg(op_contract.Rank.range(2, 4), .bfloat16, false),
        .xn = woArg(op_contract.Rank.range(2, 4), .bfloat16, true),
        .parts = woArg(op_contract.Rank.exact(3), .float32, true),
    }),
    .kernels = .init(.{
        .metal = &.{
            fusion_gen.hc_affine_q8g64_l1_noinj_rps1_metal_fn,
            fusion_gen.hc_affine_q8g64_l1_noinj_rps2_metal_fn,
            fusion_gen.hc_affine_q8g64_l1_noinj_rps4_metal_fn,
            fusion_gen.hc_affine_q8g64_l1_inj_rps1_metal_fn,
            fusion_gen.hc_affine_q8g64_l1_inj_rps2_metal_fn,
            fusion_gen.hc_affine_q8g64_l1_inj_rps4_metal_fn,
            fusion_gen.hc_affine_q8g64_l1_write_noinj_rps1_metal_fn,
            fusion_gen.hc_affine_q8g64_l1_write_noinj_rps2_metal_fn,
            fusion_gen.hc_affine_q8g64_l1_write_noinj_rps4_metal_fn,
            fusion_gen.hc_affine_q8g64_l1_write_inj_rps1_metal_fn,
            fusion_gen.hc_affine_q8g64_l1_write_inj_rps2_metal_fn,
            fusion_gen.hc_affine_q8g64_l1_write_inj_rps4_metal_fn,
        },
    }),
    .dims = validateL1Dims,
};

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
    spec: HcAffineQ8G64L1Spec,
    dims: HcAffineQ8G64L1Dims,
) common.DispatchError!common.DispatchResult {
    const pso = try cache.getOrCompileBundle(dev, bundle);
    const metrics: common.PsoMetrics = .{
        .max_total_threads_per_threadgroup = pso.max_tg_threads,
        .thread_execution_width = pso.simd_width,
        .static_tg_memory_bytes = graphs.AFFINE_Q8G64_L1_SMEM_BYTES,
    };
    if (metrics.thread_execution_width != SIMD_WIDTH) return error.OccupancyFloorFailed;
    if (metrics.max_total_threads_per_threadgroup < TG_THREADS) return error.OccupancyFloorFailed;

    const p: graphs.HcAffineQ8G64L1Params = .{
        .eps = spec.eps,
        .norm_add = spec.norm_add,
    };
    const ndg: u32 = SUPPORTED_N_DOWN / (8 * dims.rps);
    const row_groups: u32 = ndg + @intFromBool(dims.with_inj);
    const grid: [3]u32 = .{ 1, SUPPORTED_HC * row_groups, dims.m_rows };
    const tg: [3]u32 = .{ TG_THREADS, 1, 1 };

    try enc.bindPipeline(ticket, pso);
    try enc.setTensorReadOnly(spec.h_in, comptime common.bufSlot(root, "h_in"));
    try enc.setTensorReadOnly(spec.norm_w, comptime common.bufSlot(root, "norm_w"));
    try enc.setTensorReadOnly(spec.down_w, comptime common.bufSlot(root, "down_w"));
    try enc.setTensorReadOnly(spec.down_s, comptime common.bufSlot(root, "down_s"));
    try enc.setTensorReadOnly(spec.down_b, comptime common.bufSlot(root, "down_b"));
    if (comptime hasSlot(root, "inject_w")) {
        try enc.setTensorReadOnly(spec.inject_w.?, comptime common.bufSlot(root, "inject_w"));
        try enc.setTensorReadOnly(spec.inject_s.?, comptime common.bufSlot(root, "inject_s"));
        try enc.setTensorReadOnly(spec.inject_b.?, comptime common.bufSlot(root, "inject_b"));
    }
    if (comptime hasSlot(root, "prev_out")) {
        try enc.setTensorReadOnly(spec.prev_out.?, comptime common.bufSlot(root, "prev_out"));
        try enc.setTensorReadOnly(spec.prev_inj.?, comptime common.bufSlot(root, "prev_inj"));
        try enc.setTensor(spec.h_next.?, comptime common.bufSlot(root, "h_next"));
    }
    try enc.setTensor(spec.xn, comptime common.bufSlot(root, "xn"));
    try enc.setTensor(spec.parts, comptime common.bufSlot(root, "parts"));
    try enc.setBytes(&p, @sizeOf(@TypeOf(p)), comptime common.paramsSlot(root));
    try enc.launchThreadgroups(ticket, grid, tg);

    return .{
        .graph_name = common.graphNameFromBundle(bundle),
        .grid = grid,
        .tg = tg,
        .metrics = metrics,
    };
}

pub fn encodeHcAffineQ8G64L1(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: HcAffineQ8G64L1Spec,
) common.DispatchError!common.DispatchResult {
    if (dev.vt.kind != .metal) return error.UnsupportedOperation;
    const facts: op_contract.Facts(HcAffineQ8G64L1Arg) = .init(.{
        .h_in = spec.h_in.facts(),
        .norm_w = spec.norm_w.facts(),
        .down_w = spec.down_w.facts(),
        .down_s = spec.down_s.facts(),
        .down_b = spec.down_b.facts(),
        .inject_w = if (spec.inject_w) |t| t.facts() else null,
        .inject_s = if (spec.inject_s) |t| t.facts() else null,
        .inject_b = if (spec.inject_b) |t| t.facts() else null,
        .prev_out = if (spec.prev_out) |t| t.facts() else null,
        .prev_inj = if (spec.prev_inj) |t| t.facts() else null,
        .h_next = if (spec.h_next) |t| t.facts() else null,
        .xn = spec.xn.facts(),
        .parts = spec.parts.facts(),
    });
    const v = try op_contract.validate(&HC_AFFINE_Q8G64_L1_CONTRACT, .metal, &facts, .{
        .eps = spec.eps,
        .norm_add = spec.norm_add,
        .rps_override = spec.rps_override,
    });
    const d = v.dims;
    const rps_idx: u8 = switch (d.rps) {
        1 => 0,
        2 => 1,
        4 => 2,
        else => unreachable,
    };
    const variant: u8 = (@as(u8, @intFromBool(d.with_write)) * 6) +
        (@as(u8, @intFromBool(d.with_inj)) * 3) +
        rps_idx;
    return switch (variant) {
        0 => dispatchVariant(graphs.graph_hc_affine_q8g64_l1_noinj_rps1.single, .{ .fn_name_z = fusion_gen.hc_affine_q8g64_l1_noinj_rps1_metal_fn, .msl_source = fusion_gen.hc_affine_q8g64_l1_noinj_rps1_metal_msl, .math_mode = fusion_gen.hc_affine_q8g64_l1_noinj_rps1_metal_math_mode }, dev, cache, enc, v.ticket(), spec, d),
        1 => dispatchVariant(graphs.graph_hc_affine_q8g64_l1_noinj_rps2.single, .{ .fn_name_z = fusion_gen.hc_affine_q8g64_l1_noinj_rps2_metal_fn, .msl_source = fusion_gen.hc_affine_q8g64_l1_noinj_rps2_metal_msl, .math_mode = fusion_gen.hc_affine_q8g64_l1_noinj_rps2_metal_math_mode }, dev, cache, enc, v.ticket(), spec, d),
        2 => dispatchVariant(graphs.graph_hc_affine_q8g64_l1_noinj_rps4.single, .{ .fn_name_z = fusion_gen.hc_affine_q8g64_l1_noinj_rps4_metal_fn, .msl_source = fusion_gen.hc_affine_q8g64_l1_noinj_rps4_metal_msl, .math_mode = fusion_gen.hc_affine_q8g64_l1_noinj_rps4_metal_math_mode }, dev, cache, enc, v.ticket(), spec, d),
        3 => dispatchVariant(graphs.graph_hc_affine_q8g64_l1_inj_rps1.single, .{ .fn_name_z = fusion_gen.hc_affine_q8g64_l1_inj_rps1_metal_fn, .msl_source = fusion_gen.hc_affine_q8g64_l1_inj_rps1_metal_msl, .math_mode = fusion_gen.hc_affine_q8g64_l1_inj_rps1_metal_math_mode }, dev, cache, enc, v.ticket(), spec, d),
        4 => dispatchVariant(graphs.graph_hc_affine_q8g64_l1_inj_rps2.single, .{ .fn_name_z = fusion_gen.hc_affine_q8g64_l1_inj_rps2_metal_fn, .msl_source = fusion_gen.hc_affine_q8g64_l1_inj_rps2_metal_msl, .math_mode = fusion_gen.hc_affine_q8g64_l1_inj_rps2_metal_math_mode }, dev, cache, enc, v.ticket(), spec, d),
        5 => dispatchVariant(graphs.graph_hc_affine_q8g64_l1_inj_rps4.single, .{ .fn_name_z = fusion_gen.hc_affine_q8g64_l1_inj_rps4_metal_fn, .msl_source = fusion_gen.hc_affine_q8g64_l1_inj_rps4_metal_msl, .math_mode = fusion_gen.hc_affine_q8g64_l1_inj_rps4_metal_math_mode }, dev, cache, enc, v.ticket(), spec, d),
        6 => dispatchVariant(graphs.graph_hc_affine_q8g64_l1_write_noinj_rps1.single, .{ .fn_name_z = fusion_gen.hc_affine_q8g64_l1_write_noinj_rps1_metal_fn, .msl_source = fusion_gen.hc_affine_q8g64_l1_write_noinj_rps1_metal_msl, .math_mode = fusion_gen.hc_affine_q8g64_l1_write_noinj_rps1_metal_math_mode }, dev, cache, enc, v.ticket(), spec, d),
        7 => dispatchVariant(graphs.graph_hc_affine_q8g64_l1_write_noinj_rps2.single, .{ .fn_name_z = fusion_gen.hc_affine_q8g64_l1_write_noinj_rps2_metal_fn, .msl_source = fusion_gen.hc_affine_q8g64_l1_write_noinj_rps2_metal_msl, .math_mode = fusion_gen.hc_affine_q8g64_l1_write_noinj_rps2_metal_math_mode }, dev, cache, enc, v.ticket(), spec, d),
        8 => dispatchVariant(graphs.graph_hc_affine_q8g64_l1_write_noinj_rps4.single, .{ .fn_name_z = fusion_gen.hc_affine_q8g64_l1_write_noinj_rps4_metal_fn, .msl_source = fusion_gen.hc_affine_q8g64_l1_write_noinj_rps4_metal_msl, .math_mode = fusion_gen.hc_affine_q8g64_l1_write_noinj_rps4_metal_math_mode }, dev, cache, enc, v.ticket(), spec, d),
        9 => dispatchVariant(graphs.graph_hc_affine_q8g64_l1_write_inj_rps1.single, .{ .fn_name_z = fusion_gen.hc_affine_q8g64_l1_write_inj_rps1_metal_fn, .msl_source = fusion_gen.hc_affine_q8g64_l1_write_inj_rps1_metal_msl, .math_mode = fusion_gen.hc_affine_q8g64_l1_write_inj_rps1_metal_math_mode }, dev, cache, enc, v.ticket(), spec, d),
        10 => dispatchVariant(graphs.graph_hc_affine_q8g64_l1_write_inj_rps2.single, .{ .fn_name_z = fusion_gen.hc_affine_q8g64_l1_write_inj_rps2_metal_fn, .msl_source = fusion_gen.hc_affine_q8g64_l1_write_inj_rps2_metal_msl, .math_mode = fusion_gen.hc_affine_q8g64_l1_write_inj_rps2_metal_math_mode }, dev, cache, enc, v.ticket(), spec, d),
        11 => dispatchVariant(graphs.graph_hc_affine_q8g64_l1_write_inj_rps4.single, .{ .fn_name_z = fusion_gen.hc_affine_q8g64_l1_write_inj_rps4_metal_fn, .msl_source = fusion_gen.hc_affine_q8g64_l1_write_inj_rps4_metal_msl, .math_mode = fusion_gen.hc_affine_q8g64_l1_write_inj_rps4_metal_math_mode }, dev, cache, enc, v.ticket(), spec, d),
        else => unreachable,
    };
}

test "hc affine_q8g64_l1 contract: validates all variants and fails closed on bad shapes, dtypes, partial args, or alias" {
    const base: op_contract.Facts(HcAffineQ8G64L1Arg) = .init(.{
        .h_in = common.makeFakeFacts(&.{ 1, 4, 8192 }, .bfloat16, 1),
        .norm_w = common.makeFakeFacts(&.{8192}, .bfloat16, 2),
        .down_w = common.makeFakeFacts(&.{ 256, 2048 }, .uint32, 3),
        .down_s = common.makeFakeFacts(&.{ 256, 128 }, .bfloat16, 4),
        .down_b = common.makeFakeFacts(&.{ 256, 128 }, .bfloat16, 5),
        .inject_w = common.makeFakeFacts(&.{ 4, 2048 }, .uint32, 6),
        .inject_s = common.makeFakeFacts(&.{ 4, 128 }, .bfloat16, 7),
        .inject_b = common.makeFakeFacts(&.{ 4, 128 }, .bfloat16, 8),
        .prev_out = common.makeFakeFacts(&.{ 1, 4, 2048 }, .bfloat16, 9),
        .prev_inj = common.makeFakeFacts(&.{ 1, 4, 4, 1 }, .bfloat16, 10),
        .h_next = common.makeFakeFacts(&.{ 1, 4, 8192 }, .bfloat16, 11),
        .xn = common.makeFakeFacts(&.{ 1, 4, 4, 2048 }, .bfloat16, 12),
        .parts = common.makeFakeFacts(&.{ 4, 4, 260 }, .float32, 13),
    });
    const ok = try op_contract.validate(&HC_AFFINE_Q8G64_L1_CONTRACT, .metal, &base, .{});
    try std.testing.expectEqual(@as(u32, 4), ok.dims.m_rows);
    try std.testing.expect(ok.dims.with_write and ok.dims.with_inj);
    try std.testing.expectEqual(@as(u32, 4), ok.dims.rps);

    // M > 16 refused
    var bad_m = base;
    bad_m.set(.h_in, common.makeFakeFacts(&.{ 1, 17, 8192 }, .bfloat16, 1));
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&HC_AFFINE_Q8G64_L1_CONTRACT, .metal, &bad_m, .{}));

    // Invalid rps, eps, norm_add refused
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&HC_AFFINE_Q8G64_L1_CONTRACT, .metal, &base, .{ .rps_override = 3 }));
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&HC_AFFINE_Q8G64_L1_CONTRACT, .metal, &base, .{ .eps = 0.0 }));
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&HC_AFFINE_Q8G64_L1_CONTRACT, .metal, &base, .{ .norm_add = std.math.nan(f32) }));

    // Partial inject or partial write refused
    var bad_inj = base;
    bad_inj.set(.inject_b, null);
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&HC_AFFINE_Q8G64_L1_CONTRACT, .metal, &bad_inj, .{}));

    var bad_wr = base;
    bad_wr.set(.h_next, null);
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&HC_AFFINE_Q8G64_L1_CONTRACT, .metal, &bad_wr, .{}));

    // Wrong weight dtype refused (i8 instead of u32)
    var bad_dt = base;
    bad_dt.set(.down_w, common.makeFakeFacts(&.{ 256, 2048 }, .int8, 3));
    try std.testing.expectError(error.InvalidDType, op_contract.validate(&HC_AFFINE_Q8G64_L1_CONTRACT, .metal, &bad_dt, .{}));

    // Aliasing h_in == h_next or h_in == xn refused
    var bad_alias = base;
    bad_alias.set(.h_next, common.makeFakeFacts(&.{ 1, 4, 8192 }, .bfloat16, 1));
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&HC_AFFINE_Q8G64_L1_CONTRACT, .metal, &bad_alias, .{}));
}
