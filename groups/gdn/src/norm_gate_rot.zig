// SPDX-License-Identifier: Apache-2.0
//! Fail-closed Quicksilver CBC runtime dispatch for `tnx_gdn_norm_gate_rot`
//! (`GdnNormGateRotCore`, graph `gdn_norm_gate_rot_bf16`, `EPI_MODE == 1`).
//!
//! ## Ordering contract
//! Runs on a caller-owned single-CommandBuffer `qs.Encoder`. Whenever `y_in`, `z_buf`, or
//! `norm_w` was written earlier in the same compute encoder, the caller MUST issue
//! `enc.memoryBarrierBuffers()` before calling `encodeNormGateRot`, and again before any
//! downstream kernel reads `x_rot_out`.

const std = @import("std");
const qs = @import("quicksilver");
const fusion = @import("quickgroup_fusion");
const fusion_gen = @import("turbonax_fusion_generated");
const graphs = @import("graphs.zig");
const common = @import("common.zig");

const op_contract = qs.op_contract;

pub const SIMD_WIDTH: u32 = 32;
pub const TG_THREADS: u32 = 32;

// ── Single-owner served domain table (read by both validator and GPU/unit gates) ──
pub const MIN_M: u32 = graphs.SUPPORTED_NGR_MIN_M; // 1
pub const MAX_M: u32 = graphs.SUPPORTED_NGR_MAX_M; // 12 (matches nax_int8 MAX_COMPILED_BM)
pub const SUPPORTED_HV: u32 = graphs.SUPPORTED_HV; // 32
pub const SUPPORTED_DV: u32 = graphs.SUPPORTED_DV; // 128
pub const SUPPORTED_ROW_DIM: u32 = SUPPORTED_HV * SUPPORTED_DV; // 4096

pub const ZLayout = struct {
    z_stride: u32,
    z_off: u32,
};

/// Exact served `(z_stride, z_off)` layouts: standalone `z` `[M, 4096]` and joined `qkvz` `[M, 12288]`.
pub const SERVED_Z_LAYOUTS = [_]ZLayout{
    .{ .z_stride = SUPPORTED_ROW_DIM, .z_off = 0 },
    .{ .z_stride = graphs.SUPPORTED_Z_STRIDE, .z_off = graphs.SUPPORTED_Z_OFF },
};

fn isServedZLayout(z_stride: u32, z_off: u32) bool {
    inline for (SERVED_Z_LAYOUTS) |lay| {
        if (lay.z_stride == z_stride and lay.z_off == z_off) return true;
    }
    return false;
}

pub const NormGateRotSpec = struct {
    /// GDN output `[M, 32, 128]` or `[1, M, 32, 128]`, BF16, row-contiguous.
    y_in: qs.Tensor,
    /// Gate buffer `[M, z_stride]`, `[1, M, z_stride]`, or `[M, 32, 128]`, BF16, row-contiguous.
    z_buf: qs.Tensor,
    /// Per-head RMSNorm weights `[128]`, BF16, row-contiguous.
    norm_w: qs.Tensor,
    /// Rotated output `[M, 4096]`, BF16, row-contiguous, non-aliasing.
    x_rot_out: qs.Tensor,
    /// Column offset into each row of `z_buf` (`0` for standalone `z`, `8192` for joined `qkvz`).
    z_off: u32 = 0,
    /// RMSNorm epsilon (default `1e-6f`).
    eps: f32 = 1e-6,
};

pub const NormGateRotArg = enum(u8) { y, z_buf, norm_w, x_rot };

pub const NormGateRotConfig = struct {
    z_off: u32 = 0,
    eps: f32 = 1e-6,
};

pub const NormGateRotDims = struct {
    m_rows: u32,
    hv: u32,
    z_off: u32,
    z_stride: u32,
    eps_bits: u32,
};

fn validateNormGateRotDims(
    facts: *const op_contract.Facts(NormGateRotArg),
    cfg: NormGateRotConfig,
) op_contract.Error!op_contract.Need(NormGateRotArg, NormGateRotDims) {
    const yf = facts.get(.y) orelse return error.InvalidShape;
    const zf = facts.get(.z_buf) orelse return error.InvalidShape;
    const nf = facts.get(.norm_w) orelse return error.InvalidShape;
    const xf = facts.get(.x_rot) orelse return error.InvalidShape;

    if (!std.math.isFinite(cfg.eps) or cfg.eps < 0.0) return error.InvalidShape;

    var m_i: i32 = 0;
    var hv_i: i32 = 0;
    if (yf.ndim == 3) {
        m_i = yf.shape[0];
        hv_i = yf.shape[1];
        if (yf.shape[2] != SUPPORTED_DV) return error.InvalidShape;
    } else if (yf.ndim == 4) {
        if (yf.shape[0] != 1 or yf.shape[3] != SUPPORTED_DV) return error.InvalidShape;
        m_i = yf.shape[1];
        hv_i = yf.shape[2];
    } else return error.InvalidShape;

    const m = try op_contract.checkedPosDimU32(m_i);
    if (m < MIN_M or m > MAX_M) return error.InvalidShape;
    if (hv_i != SUPPORTED_HV) return error.InvalidShape;

    var z_stride: u32 = 0;
    if (zf.ndim == 2) {
        if (zf.shape[0] != m_i) return error.InvalidShape;
        z_stride = try op_contract.checkedPosDimU32(zf.shape[1]);
    } else if (zf.ndim == 3) {
        if (zf.shape[0] == 1 and zf.shape[1] == m_i) {
            z_stride = try op_contract.checkedPosDimU32(zf.shape[2]);
        } else if (zf.shape[0] == m_i and zf.shape[1] == SUPPORTED_HV and zf.shape[2] == SUPPORTED_DV) {
            z_stride = SUPPORTED_ROW_DIM;
        } else return error.InvalidShape;
    } else return error.InvalidShape;

    if (!isServedZLayout(z_stride, cfg.z_off)) return error.InvalidShape;
    if (nf.shape[0] != SUPPORTED_DV) return error.InvalidShape;
    if (xf.shape[0] != m_i or xf.shape[1] != SUPPORTED_ROW_DIM) return error.InvalidShape;

    // 8-byte alignment for `vec<bfloat, 4>` vector loads & stores.
    if (!op_contract.isByteOffsetAligned(yf, 8) or
        !op_contract.isByteOffsetAligned(zf, 8) or
        !op_contract.isByteOffsetAligned(nf, 8) or
        !op_contract.isByteOffsetAligned(xf, 8))
    {
        return error.InvalidShape;
    }

    return .{
        .dims = .{
            .m_rows = m,
            .hv = SUPPORTED_HV,
            .z_off = cfg.z_off,
            .z_stride = z_stride,
            .eps_bits = @bitCast(cfg.eps),
        },
        .elems = .init(.{
            .y = try op_contract.checkedMulU64(m, SUPPORTED_ROW_DIM),
            .z_buf = try op_contract.checkedMulU64(m, z_stride),
            .norm_w = SUPPORTED_DV,
            .x_rot = try op_contract.checkedMulU64(m, SUPPORTED_ROW_DIM),
        }),
    };
}

/// Fail-closed contract for `gdn_norm_gate_rot_bf16`.
/// Domain bounds (single-owner): `MIN_M <= M <= MAX_M`, `HV == SUPPORTED_HV`, `DV == SUPPORTED_DV`,
/// and `(z_stride, z_off)` in `SERVED_Z_LAYOUTS`.
pub const NORM_GATE_ROT_CONTRACT: op_contract.OpContract(NormGateRotArg, common.Route, NormGateRotConfig, NormGateRotDims) = .{
    .args = .init(.{
        .y = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.range(3, 4), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .z_buf = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.range(2, 3), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .norm_w = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(1), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .x_rot = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
    }),
    .kernels = .init(.{
        .metal = &.{fusion_gen.gdn_norm_gate_rot_bf16_metal_fn},
    }),
    .dims = validateNormGateRotDims,
};

pub const NormGateRotFcKey = struct {
    hv: u32,
    z_off: u32,
    z_stride: u32,
    eps_bits: u32,
};

pub fn buildNormGateRotFnConstants(key: NormGateRotFcKey) qs.Error!qs.FnConstants {
    const root = graphs.graph_gdn_norm_gate_rot_bf16.single;
    var fc: qs.FnConstants = .{};
    try fusion.params.putFnConst(root, "hv", &fc, key.hv);
    try fusion.params.putFnConst(root, "z_off", &fc, key.z_off);
    try fusion.params.putFnConst(root, "z_stride", &fc, key.z_stride);
    try fusion.params.putFnConst(root, "eps_bits", &fc, key.eps_bits);
    return fc;
}

/// Pre-compiles and caches the `(hv, z_off, z_stride, eps_bits)`-specialized `GdnNormGateRotCore`
/// Metal pipeline at model load.
pub fn prewarmNormGateRotFc(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    key: NormGateRotFcKey,
) common.DispatchError!qs.Pipeline {
    if (dev.vt.kind != .metal) return error.UnsupportedOperation;
    if (key.hv < 2 or (key.hv & 1) != 0) return error.InvalidShape;
    if ((key.z_off & 3) != 0 or (key.z_stride & 3) != 0) return error.InvalidShape;
    const row_dim = @as(u64, key.hv) * SUPPORTED_DV;
    if (@as(u64, key.z_stride) < @as(u64, key.z_off) + row_dim) return error.InvalidShape;
    const eps: f32 = @bitCast(key.eps_bits);
    if (!std.math.isFinite(eps) or eps < 0.0) return error.InvalidShape;
    const bundle: qs.KernelBundle = .{
        .fn_name_z = fusion_gen.gdn_norm_gate_rot_bf16_metal_fn,
        .msl_source = fusion_gen.gdn_norm_gate_rot_bf16_metal_msl,
        .math_mode = fusion_gen.gdn_norm_gate_rot_bf16_metal_math_mode,
    };
    const fc = try buildNormGateRotFnConstants(key);
    const pso = try cache.getOrCompileBundleFc(dev, bundle, &fc);
    if (pso.simd_width != SIMD_WIDTH or pso.max_tg_threads < TG_THREADS) return error.OccupancyFloorFailed;
    return pso;
}

fn dispatchNormGateRotValidated(
    comptime require_fc: bool,
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    v: anytype,
    spec: NormGateRotSpec,
) common.DispatchError!common.DispatchResult {
    const bundle: qs.KernelBundle = .{
        .fn_name_z = fusion_gen.gdn_norm_gate_rot_bf16_metal_fn,
        .msl_source = fusion_gen.gdn_norm_gate_rot_bf16_metal_msl,
        .math_mode = fusion_gen.gdn_norm_gate_rot_bf16_metal_math_mode,
    };
    const root = graphs.graph_gdn_norm_gate_rot_bf16.single;
    const p: graphs.NormGateRotParams = .{
        .hv = v.dims.hv,
        .z_off = v.dims.z_off,
        .z_stride = v.dims.z_stride,
        .eps_bits = v.dims.eps_bits,
    };
    const grid: [3]u32 = .{ v.dims.hv / 2, v.dims.m_rows, 1 };
    const tg: [3]u32 = .{ TG_THREADS, 1, 1 };

    const pso = if (comptime require_fc) blk: {
        const fc = try buildNormGateRotFnConstants(.{
            .hv = v.dims.hv,
            .z_off = v.dims.z_off,
            .z_stride = v.dims.z_stride,
            .eps_bits = v.dims.eps_bits,
        });
        break :blk try fusion.params.requireAndBindSpecialized(root, dev, cache, enc, v.ticket(), bundle, &fc, &p);
    } else blk: {
        const pso_rt = try cache.getOrCompileBundle(dev, bundle);
        try enc.bindPipeline(v.ticket(), pso_rt);
        try enc.setValue(graphs.NormGateRotParams, &p, comptime common.paramsSlot(root));
        break :blk pso_rt;
    };
    const metrics: common.PsoMetrics = .{
        .max_total_threads_per_threadgroup = pso.max_tg_threads,
        .thread_execution_width = pso.simd_width,
        .static_tg_memory_bytes = 0,
    };
    if (metrics.thread_execution_width != SIMD_WIDTH) return error.OccupancyFloorFailed;
    if (metrics.max_total_threads_per_threadgroup < TG_THREADS) return error.OccupancyFloorFailed;

    try enc.setTensorReadOnly(spec.y_in, comptime common.bufSlot(root, "y"));
    try enc.setTensorReadOnly(spec.z_buf, comptime common.bufSlot(root, "z_buf"));
    try enc.setTensorReadOnly(spec.norm_w, comptime common.bufSlot(root, "norm_w"));
    try enc.setTensor(spec.x_rot_out, comptime common.bufSlot(root, "x_rot"));
    try enc.launchThreadgroups(v.ticket(), grid, tg);
    return .{ .graph_name = common.graphNameFromBundle(bundle), .grid = grid, .tg = tg, .metrics = metrics };
}

/// Encodes unspecialized runtime-Params `gdn_norm_gate_rot_bf16`.
pub fn encodeNormGateRot(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: NormGateRotSpec,
) common.DispatchError!common.DispatchResult {
    if (dev.vt.kind != .metal) return error.UnsupportedOperation;
    const facts: op_contract.Facts(NormGateRotArg) = .init(.{
        .y = spec.y_in.facts(),
        .z_buf = spec.z_buf.facts(),
        .norm_w = spec.norm_w.facts(),
        .x_rot = spec.x_rot_out.facts(),
    });
    const v = try op_contract.validate(&NORM_GATE_ROT_CONTRACT, .metal, &facts, .{
        .z_off = spec.z_off,
        .eps = spec.eps,
    });
    return dispatchNormGateRotValidated(false, dev, cache, enc, v, spec);
}

/// Fail-closed request-path dispatch for prewarmed `gdn_norm_gate_rot_bf16`.
/// Returns `Error.PipelineNotPrepared` if missing; never falls back.
pub fn encodeNormGateRotFc(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: NormGateRotSpec,
) common.DispatchError!common.DispatchResult {
    if (dev.vt.kind != .metal) return error.UnsupportedOperation;
    const facts: op_contract.Facts(NormGateRotArg) = .init(.{
        .y = spec.y_in.facts(),
        .z_buf = spec.z_buf.facts(),
        .norm_w = spec.norm_w.facts(),
        .x_rot = spec.x_rot_out.facts(),
    });
    const v = try op_contract.validate(&NORM_GATE_ROT_CONTRACT, .metal, &facts, .{
        .z_off = spec.z_off,
        .eps = spec.eps,
    });
    return dispatchNormGateRotValidated(true, dev, cache, enc, v, spec);
}

fn validateNormGateRotGenericDims(
    facts: *const op_contract.Facts(NormGateRotArg),
    cfg: NormGateRotConfig,
) op_contract.Error!op_contract.Need(NormGateRotArg, NormGateRotDims) {
    const yf = facts.get(.y) orelse return error.InvalidShape;
    const zf = facts.get(.z_buf) orelse return error.InvalidShape;
    const nf = facts.get(.norm_w) orelse return error.InvalidShape;
    const xf = facts.get(.x_rot) orelse return error.InvalidShape;

    if (!std.math.isFinite(cfg.eps) or cfg.eps < 0.0) return error.InvalidShape;

    var m_i: i32 = 0;
    var hv_i: i32 = 0;
    if (yf.ndim == 3) {
        m_i = yf.shape[0];
        hv_i = yf.shape[1];
        if (yf.shape[2] != SUPPORTED_DV) return error.InvalidShape;
    } else if (yf.ndim == 4) {
        if (yf.shape[0] != 1 or yf.shape[3] != SUPPORTED_DV) return error.InvalidShape;
        m_i = yf.shape[1];
        hv_i = yf.shape[2];
    } else return error.InvalidShape;

    const m = try op_contract.checkedPosDimU32(m_i);
    const hv = try op_contract.checkedPosDimU32(hv_i);
    if ((hv & 1) != 0) return error.InvalidShape;
    const row_dim_u64 = try op_contract.checkedMulU64(hv, SUPPORTED_DV);
    const row_dim: u32 = std.math.cast(u32, row_dim_u64) orelse return error.InvalidShape;

    var z_stride: u32 = 0;
    if (zf.ndim == 2) {
        if (zf.shape[0] != m_i) return error.InvalidShape;
        z_stride = try op_contract.checkedPosDimU32(zf.shape[1]);
    } else if (zf.ndim == 3) {
        if (zf.shape[0] == 1 and zf.shape[1] == m_i) {
            z_stride = try op_contract.checkedPosDimU32(zf.shape[2]);
        } else if (zf.shape[0] == m_i and zf.shape[1] == hv_i and zf.shape[2] == SUPPORTED_DV) {
            z_stride = row_dim;
        } else return error.InvalidShape;
    } else return error.InvalidShape;

    if ((cfg.z_off & 3) != 0 or (z_stride & 3) != 0) return error.InvalidShape;
    if (@as(u64, z_stride) < @as(u64, cfg.z_off) + row_dim_u64) return error.InvalidShape;
    if (nf.shape[0] != SUPPORTED_DV) return error.InvalidShape;
    if (xf.shape[0] != m_i or xf.shape[1] != @as(i32, @intCast(row_dim))) return error.InvalidShape;

    if (!op_contract.isByteOffsetAligned(yf, 8) or
        !op_contract.isByteOffsetAligned(zf, 8) or
        !op_contract.isByteOffsetAligned(nf, 8) or
        !op_contract.isByteOffsetAligned(xf, 8))
    {
        return error.InvalidShape;
    }

    const y_elems = try op_contract.checkedMulU64(m, row_dim);
    const z_elems = try op_contract.checkedMulU64(m, z_stride);
    if (y_elems > std.math.maxInt(u32) or z_elems > std.math.maxInt(u32)) return error.InvalidShape;

    return .{
        .dims = .{
            .m_rows = m,
            .hv = hv,
            .z_off = cfg.z_off,
            .z_stride = z_stride,
            .eps_bits = @bitCast(cfg.eps),
        },
        .elems = .init(.{
            .y = y_elems,
            .z_buf = z_elems,
            .norm_w = SUPPORTED_DV,
            .x_rot = y_elems,
        }),
    };
}

/// Fail-closed runtime-shape contract for `gdn_norm_gate_rot_bf16` (arbitrary even `HV >= 2`,
/// `M >= 1`, `z_stride >= z_off + HV * 128`, 8-byte aligned).
pub const NORM_GATE_ROT_GENERIC_CONTRACT: op_contract.OpContract(NormGateRotArg, common.Route, NormGateRotConfig, NormGateRotDims) = .{
    .args = NORM_GATE_ROT_CONTRACT.args,
    .kernels = NORM_GATE_ROT_CONTRACT.kernels,
    .dims = validateNormGateRotGenericDims,
};

/// Encodes unspecialized `gdn_norm_gate_rot_bf16` for arbitrary even `HV >= 2`, `M >= 1`, and `z_off`/`z_stride`.
pub fn encodeNormGateRotGeneric(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: NormGateRotSpec,
) common.DispatchError!common.DispatchResult {
    if (dev.vt.kind != .metal) return error.UnsupportedOperation;
    const facts: op_contract.Facts(NormGateRotArg) = .init(.{
        .y = spec.y_in.facts(),
        .z_buf = spec.z_buf.facts(),
        .norm_w = spec.norm_w.facts(),
        .x_rot = spec.x_rot_out.facts(),
    });
    const v = try op_contract.validate(&NORM_GATE_ROT_GENERIC_CONTRACT, .metal, &facts, .{
        .z_off = spec.z_off,
        .eps = spec.eps,
    });
    return dispatchNormGateRotValidated(false, dev, cache, enc, v, spec);
}

/// Fail-closed request-path dispatch for prewarmed `gdn_norm_gate_rot_bf16` over the generic domain.
/// Returns `Error.PipelineNotPrepared` if missing; never falls back.
pub fn encodeNormGateRotGenericFc(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: NormGateRotSpec,
) common.DispatchError!common.DispatchResult {
    if (dev.vt.kind != .metal) return error.UnsupportedOperation;
    const facts: op_contract.Facts(NormGateRotArg) = .init(.{
        .y = spec.y_in.facts(),
        .z_buf = spec.z_buf.facts(),
        .norm_w = spec.norm_w.facts(),
        .x_rot = spec.x_rot_out.facts(),
    });
    const v = try op_contract.validate(&NORM_GATE_ROT_GENERIC_CONTRACT, .metal, &facts, .{
        .z_off = spec.z_off,
        .eps = spec.eps,
    });
    return dispatchNormGateRotValidated(true, dev, cache, enc, v, spec);
}

test "gdn/norm_gate_rot: generic runtime-shape contract accepts arbitrary even HV and M" {
    for ([_]u32{ 2, 4, 8, 32 }) |hv| {
        const row_dim = hv * SUPPORTED_DV;
        const ok: op_contract.Facts(NormGateRotArg) = .init(.{
            .y = common.makeFakeFacts(&.{ 32, hv, SUPPORTED_DV }, .bfloat16, 1),
            .z_buf = common.makeFakeFacts(&.{ 32, row_dim }, .bfloat16, 2),
            .norm_w = common.makeFakeFacts(&.{SUPPORTED_DV}, .bfloat16, 3),
            .x_rot = common.makeFakeFacts(&.{ 32, row_dim }, .bfloat16, 4),
        });
        const v = try op_contract.validate(&NORM_GATE_ROT_GENERIC_CONTRACT, .metal, &ok, .{});
        try std.testing.expectEqual(hv, v.dims.hv);
        try std.testing.expectEqual(@as(u32, 32), v.dims.m_rows);
    }

    // Odd HV refused
    const odd_hv: op_contract.Facts(NormGateRotArg) = .init(.{
        .y = common.makeFakeFacts(&.{ 4, 3, SUPPORTED_DV }, .bfloat16, 1),
        .z_buf = common.makeFakeFacts(&.{ 4, 3 * SUPPORTED_DV }, .bfloat16, 2),
        .norm_w = common.makeFakeFacts(&.{SUPPORTED_DV}, .bfloat16, 3),
        .x_rot = common.makeFakeFacts(&.{ 4, 3 * SUPPORTED_DV }, .bfloat16, 4),
    });
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&NORM_GATE_ROT_GENERIC_CONTRACT, .metal, &odd_hv, .{}));

    // Unaligned z_off refused (vec<bfloat,4> requires z_off % 4 == 0)
    const bad_zoff: op_contract.Facts(NormGateRotArg) = .init(.{
        .y = common.makeFakeFacts(&.{ 4, 4, SUPPORTED_DV }, .bfloat16, 1),
        .z_buf = common.makeFakeFacts(&.{ 4, 4 * SUPPORTED_DV + 8 }, .bfloat16, 2),
        .norm_w = common.makeFakeFacts(&.{SUPPORTED_DV}, .bfloat16, 3),
        .x_rot = common.makeFakeFacts(&.{ 4, 4 * SUPPORTED_DV }, .bfloat16, 4),
    });
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&NORM_GATE_ROT_GENERIC_CONTRACT, .metal, &bad_zoff, .{ .z_off = 2 }));
}

test "gdn/norm_gate_rot: comptime ABI slots and fail-closed contract" {
    const root = graphs.graph_gdn_norm_gate_rot_bf16.single;
    try std.testing.expectEqual(@as(u32, 0), comptime common.bufSlot(root, "y"));
    try std.testing.expectEqual(@as(u32, 1), comptime common.bufSlot(root, "z_buf"));
    try std.testing.expectEqual(@as(u32, 2), comptime common.bufSlot(root, "norm_w"));
    try std.testing.expectEqual(@as(u32, 3), comptime common.bufSlot(root, "x_rot"));
    try std.testing.expectEqual(@as(u32, 4), comptime common.paramsSlot(root));

    // Exact MIN_M and MAX_M across every served z_layout from SERVED_Z_LAYOUTS.
    for (SERVED_Z_LAYOUTS) |lay| {
        for ([_]u32{ MIN_M, MAX_M }) |m| {
            const ok: op_contract.Facts(NormGateRotArg) = .init(.{
                .y = common.makeFakeFacts(&.{ m, SUPPORTED_HV, SUPPORTED_DV }, .bfloat16, 1),
                .z_buf = common.makeFakeFacts(&.{ m, lay.z_stride }, .bfloat16, 2),
                .norm_w = common.makeFakeFacts(&.{SUPPORTED_DV}, .bfloat16, 3),
                .x_rot = common.makeFakeFacts(&.{ m, SUPPORTED_ROW_DIM }, .bfloat16, 4),
            });
            const v = try op_contract.validate(&NORM_GATE_ROT_CONTRACT, .metal, &ok, .{ .z_off = lay.z_off });
            try std.testing.expectEqual(m, v.dims.m_rows);
            try std.testing.expectEqual(lay.z_stride, v.dims.z_stride);
            try std.testing.expectEqual(lay.z_off, v.dims.z_off);
        }
    }

    // One-past-MAX_M refusal.
    const over_m: op_contract.Facts(NormGateRotArg) = .init(.{
        .y = common.makeFakeFacts(&.{ MAX_M + 1, SUPPORTED_HV, SUPPORTED_DV }, .bfloat16, 1),
        .z_buf = common.makeFakeFacts(&.{ MAX_M + 1, SUPPORTED_ROW_DIM }, .bfloat16, 2),
        .norm_w = common.makeFakeFacts(&.{SUPPORTED_DV}, .bfloat16, 3),
        .x_rot = common.makeFakeFacts(&.{ MAX_M + 1, SUPPORTED_ROW_DIM }, .bfloat16, 4),
    });
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&NORM_GATE_ROT_CONTRACT, .metal, &over_m, .{}));

    // Non-served HV refusal (only SUPPORTED_HV is served).
    const bad_hv: op_contract.Facts(NormGateRotArg) = .init(.{
        .y = common.makeFakeFacts(&.{ MIN_M, SUPPORTED_HV - 2, SUPPORTED_DV }, .bfloat16, 1),
        .z_buf = common.makeFakeFacts(&.{ MIN_M, (SUPPORTED_HV - 2) * SUPPORTED_DV }, .bfloat16, 2),
        .norm_w = common.makeFakeFacts(&.{SUPPORTED_DV}, .bfloat16, 3),
        .x_rot = common.makeFakeFacts(&.{ MIN_M, (SUPPORTED_HV - 2) * SUPPORTED_DV }, .bfloat16, 4),
    });
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&NORM_GATE_ROT_CONTRACT, .metal, &bad_hv, .{}));

    // Non-served (z_stride, z_off) refusal.
    const bad_z: op_contract.Facts(NormGateRotArg) = .init(.{
        .y = common.makeFakeFacts(&.{ MIN_M, SUPPORTED_HV, SUPPORTED_DV }, .bfloat16, 1),
        .z_buf = common.makeFakeFacts(&.{ MIN_M, graphs.SUPPORTED_Z_STRIDE }, .bfloat16, 2),
        .norm_w = common.makeFakeFacts(&.{SUPPORTED_DV}, .bfloat16, 3),
        .x_rot = common.makeFakeFacts(&.{ MIN_M, SUPPORTED_ROW_DIM }, .bfloat16, 4),
    });
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&NORM_GATE_ROT_CONTRACT, .metal, &bad_z, .{ .z_off = 0 }));

    // Misaligned 8-byte vector operand refusal.
    var bad_align_y = common.makeFakeFacts(&.{ MIN_M, SUPPORTED_HV, SUPPORTED_DV }, .bfloat16, 1);
    bad_align_y.byte_offset = 2;
    const bad_align: op_contract.Facts(NormGateRotArg) = .init(.{
        .y = bad_align_y,
        .z_buf = common.makeFakeFacts(&.{ MIN_M, SUPPORTED_ROW_DIM }, .bfloat16, 2),
        .norm_w = common.makeFakeFacts(&.{SUPPORTED_DV}, .bfloat16, 3),
        .x_rot = common.makeFakeFacts(&.{ MIN_M, SUPPORTED_ROW_DIM }, .bfloat16, 4),
    });
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&NORM_GATE_ROT_CONTRACT, .metal, &bad_align, .{}));

    // Aliasing output with input refusal.
    const bad_alias: op_contract.Facts(NormGateRotArg) = .init(.{
        .y = common.makeFakeFacts(&.{ MIN_M, SUPPORTED_HV, SUPPORTED_DV }, .bfloat16, 1),
        .z_buf = common.makeFakeFacts(&.{ MIN_M, SUPPORTED_ROW_DIM }, .bfloat16, 2),
        .norm_w = common.makeFakeFacts(&.{SUPPORTED_DV}, .bfloat16, 3),
        .x_rot = common.makeFakeFacts(&.{ MIN_M, SUPPORTED_ROW_DIM }, .bfloat16, 1),
    });
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&NORM_GATE_ROT_CONTRACT, .metal, &bad_alias, .{}));
}
