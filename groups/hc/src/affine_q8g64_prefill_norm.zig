// SPDX-License-Identifier: Apache-2.0
//! Fail-closed Quicksilver CBC runtime dispatch for `HcAffineQ8G64PrefillNormCore`
//! (4 composable KGDAG graphs: `{no_write, write} x {no_inj, inj}`, any `M >= 1`).
//!
//! ## Ordering contract
//! Runs on a caller-owned single-CommandBuffer `qs.Encoder`. Whenever `h_in`, `prev_out`, or
//! `prev_inj` was written earlier in the same compute encoder, the caller MUST issue
//! `enc.memoryBarrierBuffers()` before calling `encodeHcAffineQ8G64PrefillNorm`, and again
//! before downstream kernels (`down` matmul, `encodeHcAffineQ8G64PrefillUpMix`, or `hcWrite`)
//! read `h_next`, `xn`, or `inj`.

const std = @import("std");
const qs = @import("quicksilver");
const fusion_gen = @import("turbonax_fusion_generated");
const graphs = @import("graphs.zig");
const common = @import("common.zig");

const op_contract = qs.op_contract;

pub const SIMD_WIDTH: u32 = 32;
pub const TG_THREADS: u32 = graphs.AFFINE_Q8G64_PREFILL_NORM_TG_THREADS; // 512
pub const SUPPORTED_HC: u32 = graphs.SUPPORTED_HC; // 4
pub const SUPPORTED_HIDDEN: u32 = graphs.SUPPORTED_HIDDEN; // 2048
pub const SUPPORTED_K: u32 = graphs.SUPPORTED_K; // 8192
pub const GROUP_SIZE: u32 = graphs.AFFINE_Q8G64_GROUP_SIZE; // 64
pub const PACK_FACTOR: u32 = graphs.AFFINE_Q8G64_PACK_FACTOR; // 4
pub const SIGTAB_ELEMS: u32 = graphs.SIGTAB_ELEMS; // 65536

pub const HcAffineQ8G64PrefillNormSpec = struct {
    /// Residual streams `[1, M, 8192]`, `[M, 8192]`, `[M, 4, 2048]`, or `[1, M, 4, 2048]`, BF16.
    h_in: qs.Tensor,
    /// Per-stream RMSNorm weights `[8192]` or `[4, 2048]`, BF16.
    norm_w: qs.Tensor,
    /// The norm scale is `norm_add + norm_w` in F32: 1 for a weight as stored (stock's rounding), 0 for one that holds `1 + w`.
    norm_add: f32,
    /// Optional packed affine 8-bit inject weights `[4, 2048]`, U32 (all 5 inject tensors or none).
    inject_w: ?qs.Tensor = null,
    /// Optional affine G64 inject scales `[4, 128]`, BF16.
    inject_s: ?qs.Tensor = null,
    /// Optional affine G64 inject biases `[4, 128]`, BF16.
    inject_b: ?qs.Tensor = null,
    /// Optional 65,536-entry BF16 sigmoid lookup table `[65536]`, BF16 (required iff inject enabled).
    sigtab: ?qs.Tensor = null,
    /// Optional deferred previous branch output `[M, 2048]` or `[1, M, 2048]`, BF16.
    prev_out: ?qs.Tensor = null,
    /// Optional deferred previous inject gate `[M, 4]`, `[1, M, 4]`, `[1, M, 4, 1]`, or `[4]` (M==1), BF16.
    prev_inj: ?qs.Tensor = null,
    /// Normalized streams output `[M, 8192]`, `[1, M, 8192]`, `[M, 4, 2048]`, or `[1, M, 4, 2048]`, BF16, non-aliasing.
    xn: qs.Tensor,
    /// Optional updated residual stream output (required iff `prev_out != null`), non-aliasing.
    h_next: ?qs.Tensor = null,
    /// Optional branch inject gate output `2 * sigmoid(raw)` `[M, 4]`, `[1, M, 4]`, `[1, M, 4, 1]`, or `[4]` (M==1), BF16.
    inj: ?qs.Tensor = null,
    /// RMSNorm epsilon (default `1e-6f`).
    eps: f32 = @bitCast(graphs.SUPPORTED_EPS_BITS),
};

pub const HcAffineQ8G64PrefillNormExtra = struct {
    eps: f32 = @bitCast(graphs.SUPPORTED_EPS_BITS),
    norm_add: f32 = 1.0,
};

pub const HcAffineQ8G64PrefillNormArg = enum(u8) {
    h_in,
    norm_w,
    inject_w,
    inject_s,
    inject_b,
    sigtab,
    prev_out,
    prev_inj,
    xn,
    h_next,
    inj,
};

pub const HcAffineQ8G64PrefillNormDims = struct {
    m_rows: u32,
    with_write: bool,
    with_inj: bool,
};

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

fn checkInjShape(f: op_contract.ArgFacts, m: u32) op_contract.Error!void {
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

fn validateNormDims(
    facts: *const op_contract.Facts(HcAffineQ8G64PrefillNormArg),
    extra: HcAffineQ8G64PrefillNormExtra,
) op_contract.Error!op_contract.Need(HcAffineQ8G64PrefillNormArg, HcAffineQ8G64PrefillNormDims) {
    if (!std.math.isFinite(extra.eps) or extra.eps <= 0.0) return error.InvalidShape;
    if (extra.norm_add != 0.0 and extra.norm_add != 1.0) return error.InvalidShape;

    const hf = facts.get(.h_in) orelse return error.InvalidShape;
    const nwf = facts.get(.norm_w) orelse return error.InvalidShape;
    const xnf = facts.get(.xn) orelse return error.InvalidShape;

    const m = try parseStreamRows(hf);
    if (nwf.ndim == 1) {
        if (nwf.shape[0] != SUPPORTED_K) return error.InvalidShape;
    } else if (nwf.ndim == 2) {
        if (nwf.shape[0] != SUPPORTED_HC or nwf.shape[1] != SUPPORTED_HIDDEN) return error.InvalidShape;
    } else return error.InvalidShape;

    if ((try parseStreamRows(xnf)) != m) return error.InvalidShape;

    const packed_k: i32 = @intCast(SUPPORTED_K / PACK_FACTOR); // 2048
    const groups_k: i32 = @intCast(SUPPORTED_K / GROUP_SIZE); // 128

    const has_iw = facts.get(.inject_w) != null;
    const has_is = facts.get(.inject_s) != null;
    const has_ib = facts.get(.inject_b) != null;
    const has_st = facts.get(.sigtab) != null;
    const has_io = facts.get(.inj) != null;
    if (has_iw != has_is or has_iw != has_ib or has_iw != has_st or has_iw != has_io) {
        return error.InvalidShape;
    }
    const with_inj = has_iw;
    if (with_inj) {
        const iwf = facts.get(.inject_w).?;
        const isf = facts.get(.inject_s).?;
        const ibf = facts.get(.inject_b).?;
        const stf = facts.get(.sigtab).?;
        if (iwf.shape[0] != SUPPORTED_HC or iwf.shape[1] != packed_k) return error.InvalidShape;
        if (isf.shape[0] != SUPPORTED_HC or isf.shape[1] != groups_k) return error.InvalidShape;
        if (ibf.shape[0] != SUPPORTED_HC or ibf.shape[1] != groups_k) return error.InvalidShape;
        if (stf.shape[0] != SIGTAB_ELEMS) return error.InvalidShape;
        try checkInjShape(facts.get(.inj).?, m);
    }

    const has_po = facts.get(.prev_out) != null;
    const has_pi = facts.get(.prev_inj) != null;
    const has_hn = facts.get(.h_next) != null;
    if (has_po != has_pi or has_po != has_hn) return error.InvalidShape;
    const with_write = has_po;
    if (with_write) {
        try checkPrevOutShape(facts.get(.prev_out).?, m);
        try checkInjShape(facts.get(.prev_inj).?, m);
        if ((try parseStreamRows(facts.get(.h_next).?)) != m) return error.InvalidShape;
    }

    const k_elems = try op_contract.checkedMulU64(m, SUPPORTED_K);
    const inj_w_elems: u64 = @as(u64, SUPPORTED_HC) * (SUPPORTED_K / PACK_FACTOR);
    const inj_g_elems: u64 = @as(u64, SUPPORTED_HC) * (SUPPORTED_K / GROUP_SIZE);

    return .{
        .dims = .{
            .m_rows = m,
            .with_write = with_write,
            .with_inj = with_inj,
        },
        .elems = .init(.{
            .h_in = k_elems,
            .norm_w = SUPPORTED_K,
            .inject_w = if (with_inj) inj_w_elems else 0,
            .inject_s = if (with_inj) inj_g_elems else 0,
            .inject_b = if (with_inj) inj_g_elems else 0,
            .sigtab = if (with_inj) SIGTAB_ELEMS else 0,
            .prev_out = if (with_write) try op_contract.checkedMulU64(m, SUPPORTED_HIDDEN) else 0,
            .prev_inj = if (with_write) try op_contract.checkedMulU64(m, SUPPORTED_HC) else 0,
            .xn = k_elems,
            .h_next = if (with_write) k_elems else 0,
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

pub const HC_AFFINE_Q8G64_PREFILL_NORM_CONTRACT: op_contract.OpContract(
    HcAffineQ8G64PrefillNormArg,
    common.Route,
    HcAffineQ8G64PrefillNormExtra,
    HcAffineQ8G64PrefillNormDims,
) = .{
    .args = .init(.{
        .h_in = roArg(op_contract.Rank.range(2, 4), .bfloat16, true),
        .norm_w = roArg(op_contract.Rank.range(1, 2), .bfloat16, true),
        .inject_w = roArg(op_contract.Rank.exact(2), .uint32, false),
        .inject_s = roArg(op_contract.Rank.exact(2), .bfloat16, false),
        .inject_b = roArg(op_contract.Rank.exact(2), .bfloat16, false),
        .sigtab = roArg(op_contract.Rank.exact(1), .bfloat16, false),
        .prev_out = roArg(op_contract.Rank.range(2, 3), .bfloat16, false),
        .prev_inj = roArg(op_contract.Rank.range(1, 4), .bfloat16, false),
        .xn = woArg(op_contract.Rank.range(2, 4), .bfloat16, true),
        .h_next = woArg(op_contract.Rank.range(2, 4), .bfloat16, false),
        .inj = woArg(op_contract.Rank.range(1, 4), .bfloat16, false),
    }),
    .kernels = .init(.{
        .metal = &.{
            fusion_gen.hc_affine_q8g64_prefill_norm_noinj_metal_fn,
            fusion_gen.hc_affine_q8g64_prefill_norm_inj_metal_fn,
            fusion_gen.hc_affine_q8g64_prefill_norm_write_noinj_metal_fn,
            fusion_gen.hc_affine_q8g64_prefill_norm_write_inj_metal_fn,
        },
    }),
    .dims = validateNormDims,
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
    spec: HcAffineQ8G64PrefillNormSpec,
    dims: HcAffineQ8G64PrefillNormDims,
) common.DispatchError!common.DispatchResult {
    const pso = try cache.getOrCompileBundle(dev, bundle);
    const metrics: common.PsoMetrics = .{
        .max_total_threads_per_threadgroup = pso.max_tg_threads,
        .thread_execution_width = pso.simd_width,
        .static_tg_memory_bytes = graphs.AFFINE_Q8G64_PREFILL_NORM_SMEM_BYTES,
    };
    if (metrics.thread_execution_width != SIMD_WIDTH) return error.OccupancyFloorFailed;
    if (metrics.max_total_threads_per_threadgroup < TG_THREADS) return error.OccupancyFloorFailed;

    const p: graphs.HcAffineQ8G64PrefillNormParams = .{ .eps = spec.eps, .norm_add = spec.norm_add };
    const grid: [3]u32 = .{ dims.m_rows, 1, 1 };
    const tg: [3]u32 = .{ TG_THREADS, 1, 1 };

    try enc.bindPipeline(ticket, pso);
    try enc.setTensorReadOnly(spec.h_in, comptime common.bufSlot(root, "h_in"));
    try enc.setTensorReadOnly(spec.norm_w, comptime common.bufSlot(root, "norm_w"));
    if (comptime hasSlot(root, "inject_w")) {
        try enc.setTensorReadOnly(spec.inject_w.?, comptime common.bufSlot(root, "inject_w"));
        try enc.setTensorReadOnly(spec.inject_s.?, comptime common.bufSlot(root, "inject_s"));
        try enc.setTensorReadOnly(spec.inject_b.?, comptime common.bufSlot(root, "inject_b"));
        try enc.setTensorReadOnly(spec.sigtab.?, comptime common.bufSlot(root, "sigtab"));
    }
    if (comptime hasSlot(root, "prev_out")) {
        try enc.setTensorReadOnly(spec.prev_out.?, comptime common.bufSlot(root, "prev_out"));
        try enc.setTensorReadOnly(spec.prev_inj.?, comptime common.bufSlot(root, "prev_inj"));
    }
    try enc.setTensor(spec.xn, comptime common.bufSlot(root, "xn"));
    if (comptime hasSlot(root, "h_next")) {
        try enc.setTensor(spec.h_next.?, comptime common.bufSlot(root, "h_next"));
    }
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

pub fn encodeHcAffineQ8G64PrefillNorm(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: HcAffineQ8G64PrefillNormSpec,
) common.DispatchError!common.DispatchResult {
    if (dev.vt.kind != .metal) return error.UnsupportedOperation;
    const facts: op_contract.Facts(HcAffineQ8G64PrefillNormArg) = .init(.{
        .h_in = spec.h_in.facts(),
        .norm_w = spec.norm_w.facts(),
        .inject_w = if (spec.inject_w) |t| t.facts() else null,
        .inject_s = if (spec.inject_s) |t| t.facts() else null,
        .inject_b = if (spec.inject_b) |t| t.facts() else null,
        .sigtab = if (spec.sigtab) |t| t.facts() else null,
        .prev_out = if (spec.prev_out) |t| t.facts() else null,
        .prev_inj = if (spec.prev_inj) |t| t.facts() else null,
        .xn = spec.xn.facts(),
        .h_next = if (spec.h_next) |t| t.facts() else null,
        .inj = if (spec.inj) |t| t.facts() else null,
    });
    const v = try op_contract.validate(&HC_AFFINE_Q8G64_PREFILL_NORM_CONTRACT, .metal, &facts, .{ .eps = spec.eps, .norm_add = spec.norm_add });
    const d = v.dims;
    const variant: u8 = (@as(u8, @intFromBool(d.with_write)) * 2) + @as(u8, @intFromBool(d.with_inj));
    return switch (variant) {
        0 => dispatchVariant(graphs.graph_hc_affine_q8g64_prefill_norm_noinj.single, .{ .fn_name_z = fusion_gen.hc_affine_q8g64_prefill_norm_noinj_metal_fn, .msl_source = fusion_gen.hc_affine_q8g64_prefill_norm_noinj_metal_msl, .math_mode = fusion_gen.hc_affine_q8g64_prefill_norm_noinj_metal_math_mode }, dev, cache, enc, v.ticket(), spec, d),
        1 => dispatchVariant(graphs.graph_hc_affine_q8g64_prefill_norm_inj.single, .{ .fn_name_z = fusion_gen.hc_affine_q8g64_prefill_norm_inj_metal_fn, .msl_source = fusion_gen.hc_affine_q8g64_prefill_norm_inj_metal_msl, .math_mode = fusion_gen.hc_affine_q8g64_prefill_norm_inj_metal_math_mode }, dev, cache, enc, v.ticket(), spec, d),
        2 => dispatchVariant(graphs.graph_hc_affine_q8g64_prefill_norm_write_noinj.single, .{ .fn_name_z = fusion_gen.hc_affine_q8g64_prefill_norm_write_noinj_metal_fn, .msl_source = fusion_gen.hc_affine_q8g64_prefill_norm_write_noinj_metal_msl, .math_mode = fusion_gen.hc_affine_q8g64_prefill_norm_write_noinj_metal_math_mode }, dev, cache, enc, v.ticket(), spec, d),
        3 => dispatchVariant(graphs.graph_hc_affine_q8g64_prefill_norm_write_inj.single, .{ .fn_name_z = fusion_gen.hc_affine_q8g64_prefill_norm_write_inj_metal_fn, .msl_source = fusion_gen.hc_affine_q8g64_prefill_norm_write_inj_metal_msl, .math_mode = fusion_gen.hc_affine_q8g64_prefill_norm_write_inj_metal_math_mode }, dev, cache, enc, v.ticket(), spec, d),
        else => unreachable,
    };
}

/// Generated Metal bundle for `hc_affine_q8g64_prefill_norm_write_inj` (used by shader-mutant tests).
pub const WRITE_INJ_BUNDLE: qs.KernelBundle = .{
    .fn_name_z = fusion_gen.hc_affine_q8g64_prefill_norm_write_inj_metal_fn,
    .msl_source = fusion_gen.hc_affine_q8g64_prefill_norm_write_inj_metal_msl,
    .math_mode = fusion_gen.hc_affine_q8g64_prefill_norm_write_inj_metal_math_mode,
};

/// Dispatch `hc_affine_q8g64_prefill_norm_write_inj` with a caller-supplied bundle (e.g. GPU shader-mutant gate).
pub fn encodeHcAffineQ8G64PrefillNormWriteInjBundle(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    bundle: qs.KernelBundle,
    spec: HcAffineQ8G64PrefillNormSpec,
) common.DispatchError!common.DispatchResult {
    if (dev.vt.kind != .metal) return error.UnsupportedOperation;
    const facts: op_contract.Facts(HcAffineQ8G64PrefillNormArg) = .init(.{
        .h_in = spec.h_in.facts(),
        .norm_w = spec.norm_w.facts(),
        .inject_w = if (spec.inject_w) |t| t.facts() else null,
        .inject_s = if (spec.inject_s) |t| t.facts() else null,
        .inject_b = if (spec.inject_b) |t| t.facts() else null,
        .sigtab = if (spec.sigtab) |t| t.facts() else null,
        .prev_out = if (spec.prev_out) |t| t.facts() else null,
        .prev_inj = if (spec.prev_inj) |t| t.facts() else null,
        .xn = spec.xn.facts(),
        .h_next = if (spec.h_next) |t| t.facts() else null,
        .inj = if (spec.inj) |t| t.facts() else null,
    });
    const v = try op_contract.validate(&HC_AFFINE_Q8G64_PREFILL_NORM_CONTRACT, .metal, &facts, .{ .eps = spec.eps, .norm_add = spec.norm_add });
    if (!v.dims.with_write or !v.dims.with_inj) return error.InvalidShape;
    return dispatchVariant(graphs.graph_hc_affine_q8g64_prefill_norm_write_inj.single, bundle, dev, cache, enc, v.ticket(), spec, v.dims);
}

test "hc affine q8g64 prefill norm: comptime ABI slots" {
    const r = graphs.graph_hc_affine_q8g64_prefill_norm_write_inj.single;
    try std.testing.expectEqual(@as(u32, 0), comptime common.bufSlot(r, "h_in"));
    try std.testing.expectEqual(@as(u32, 1), comptime common.bufSlot(r, "norm_w"));
    try std.testing.expectEqual(@as(u32, 2), comptime common.bufSlot(r, "inject_w"));
    try std.testing.expectEqual(@as(u32, 3), comptime common.bufSlot(r, "inject_s"));
    try std.testing.expectEqual(@as(u32, 4), comptime common.bufSlot(r, "inject_b"));
    try std.testing.expectEqual(@as(u32, 5), comptime common.bufSlot(r, "sigtab"));
    try std.testing.expectEqual(@as(u32, 6), comptime common.bufSlot(r, "prev_out"));
    try std.testing.expectEqual(@as(u32, 7), comptime common.bufSlot(r, "prev_inj"));
    try std.testing.expectEqual(@as(u32, 8), comptime common.bufSlot(r, "xn"));
    try std.testing.expectEqual(@as(u32, 9), comptime common.bufSlot(r, "h_next"));
    try std.testing.expectEqual(@as(u32, 10), comptime common.bufSlot(r, "inj"));
    try std.testing.expectEqual(@as(u32, 11), comptime common.paramsSlot(r));
}

test "hc affine q8g64 prefill norm: fail-closed contract validation" {
    const base: op_contract.Facts(HcAffineQ8G64PrefillNormArg) = .init(.{
        .h_in = common.makeFakeFacts(&.{ 64, 4, 2048 }, .bfloat16, 1),
        .norm_w = common.makeFakeFacts(&.{ 4, 2048 }, .bfloat16, 2),
        .inject_w = common.makeFakeFacts(&.{ 4, 2048 }, .uint32, 3),
        .inject_s = common.makeFakeFacts(&.{ 4, 128 }, .bfloat16, 4),
        .inject_b = common.makeFakeFacts(&.{ 4, 128 }, .bfloat16, 5),
        .sigtab = common.makeFakeFacts(&.{65536}, .bfloat16, 6),
        .prev_out = common.makeFakeFacts(&.{ 64, 2048 }, .bfloat16, 7),
        .prev_inj = common.makeFakeFacts(&.{ 64, 4 }, .bfloat16, 8),
        .xn = common.makeFakeFacts(&.{ 64, 4, 2048 }, .bfloat16, 9),
        .h_next = common.makeFakeFacts(&.{ 64, 4, 2048 }, .bfloat16, 10),
        .inj = common.makeFakeFacts(&.{ 64, 4 }, .bfloat16, 11),
    });
    const ok = try op_contract.validate(&HC_AFFINE_Q8G64_PREFILL_NORM_CONTRACT, .metal, &base, .{});
    try std.testing.expectEqual(@as(u32, 64), ok.dims.m_rows);
    try std.testing.expect(ok.dims.with_write and ok.dims.with_inj);

    // Aliasing h_in == xn refused.
    var bad_alias = base;
    bad_alias.set(.xn, common.makeFakeFacts(&.{ 64, 4, 2048 }, .bfloat16, 1));
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&HC_AFFINE_Q8G64_PREFILL_NORM_CONTRACT, .metal, &bad_alias, .{}));

    // Partial inject (missing sigtab) refused.
    var bad_inj = base;
    bad_inj.set(.sigtab, null);
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&HC_AFFINE_Q8G64_PREFILL_NORM_CONTRACT, .metal, &bad_inj, .{}));

    // Wrong dtype refused.
    var bad_dt = base;
    bad_dt.set(.h_in, common.makeFakeFacts(&.{ 64, 4, 2048 }, .float16, 1));
    try std.testing.expectError(error.InvalidDType, op_contract.validate(&HC_AFFINE_Q8G64_PREFILL_NORM_CONTRACT, .metal, &bad_dt, .{}));

    // Non-positive eps refused.
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&HC_AFFINE_Q8G64_PREFILL_NORM_CONTRACT, .metal, &base, .{ .eps = 0.0 }));

    // Only the two weight conventions are accepted.
    _ = try op_contract.validate(&HC_AFFINE_Q8G64_PREFILL_NORM_CONTRACT, .metal, &base, .{ .norm_add = 0.0 });
    for ([_]f32{ 0.5, 2.0, std.math.nan(f32) }) |bad_add| {
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&HC_AFFINE_Q8G64_PREFILL_NORM_CONTRACT, .metal, &base, .{ .norm_add = bad_add }));
    }
}
