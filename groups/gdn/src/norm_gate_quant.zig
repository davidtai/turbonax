// SPDX-License-Identifier: Apache-2.0
//! Fail-closed Quicksilver CBC runtime dispatch for `tnx_gdn_norm_gate_quant_prefill`
//! (`GdnNormGateQuantCore`, graphs `gdn_norm_gate_quant_prefill_rps{1,4}_bf16`).
//!
//! ## Ordering contract
//! Runs on a caller-owned single-CommandBuffer `qs.Encoder`. Whenever `y`, `z_buf`, or `norm_w`
//! was written earlier in the same compute encoder (for example `y` produced by `encodeWyStateOutV6Dv8`),
//! the caller MUST issue `enc.memoryBarrierBuffers()` before calling `encodeNormGateQuantPrefill`,
//! and again before any downstream kernel reads `xq` or `xs`.

const std = @import("std");
const qs = @import("quicksilver");
const fusion_gen = @import("turbonax_fusion_generated");
const graphs = @import("graphs.zig");
const common = @import("common.zig");

const op_contract = qs.op_contract;

pub const SIMD_WIDTH: u32 = 32;
pub const TG_THREADS: u32 = 256;
pub const SUPPORTED_HV: u32 = graphs.SUPPORTED_HV; // 32
pub const SUPPORTED_DV: u32 = graphs.SUPPORTED_DV; // 128
pub const SUPPORTED_Z_OFF: u32 = graphs.SUPPORTED_Z_OFF; // 8192
pub const SUPPORTED_Z_STRIDE: u32 = graphs.SUPPORTED_Z_STRIDE; // 12288
pub const RPS1_MAX_M: u32 = graphs.SUPPORTED_NGQ_RPS1_MAX_M; // 63 (explicit rps1 refused for M >= 64)

pub const RowsPerSg = enum(u8) { rps1 = 1, rps4 = 4 };

pub const NormGateQuantSpec = struct {
    /// GDN output `[1, M, HV, 128]`, BF16, row-contiguous.
    y: qs.Tensor,
    /// Joined QKVZ buffer `[1, M, Z_STRIDE]` (or `[M, Z_STRIDE]`), BF16, row-contiguous.
    z_buf: qs.Tensor,
    /// Per-head RMSNorm weights `[128]`, BF16, row-contiguous.
    norm_w: qs.Tensor,
    /// Quantized INT8 output `[M, HV * 128]`, I8, row-contiguous, non-aliasing.
    xq: qs.Tensor,
    /// Block scales `[HV / 2, M]`, F32, row-contiguous, non-aliasing.
    xs: qs.Tensor,
    /// Explicit `ROWS_PER_SG` specialization (`rps1` or `rps4`; `null` selects `rps4` for `M >= 64` else `rps1`).
    rows_per_sg: ?RowsPerSg = null,
};

pub const NormGateQuantArg = enum(u8) { y, z_buf, norm_w, xq, xs };

pub const NormGateQuantDims = struct {
    m_rows: u32,
    rps: RowsPerSg,
};

fn validateNormGateQuantDims(
    facts: *const op_contract.Facts(NormGateQuantArg),
    rows_per_sg: ?RowsPerSg,
) op_contract.Error!op_contract.Need(NormGateQuantArg, NormGateQuantDims) {
    const yf = facts.get(.y) orelse return error.InvalidShape;
    const zf = facts.get(.z_buf) orelse return error.InvalidShape;
    const nf = facts.get(.norm_w) orelse return error.InvalidShape;
    const xqf = facts.get(.xq) orelse return error.InvalidShape;
    const xsf = facts.get(.xs) orelse return error.InvalidShape;

    if (yf.shape[0] != 1 or yf.shape[2] != SUPPORTED_HV or yf.shape[3] != SUPPORTED_DV) return error.InvalidShape;
    const m = try op_contract.checkedPosDimU32(yf.shape[1]);
    const rps: RowsPerSg = rows_per_sg orelse (if (m > RPS1_MAX_M) .rps4 else .rps1);
    if (rps == .rps1 and m > RPS1_MAX_M) return error.InvalidShape;
    if (zf.ndim == 2) {
        if (zf.shape[0] != yf.shape[1] or zf.shape[1] != SUPPORTED_Z_STRIDE) return error.InvalidShape;
    } else if (zf.ndim == 3) {
        if (zf.shape[0] != 1 or zf.shape[1] != yf.shape[1] or zf.shape[2] != SUPPORTED_Z_STRIDE) return error.InvalidShape;
    } else return error.InvalidShape;

    if (nf.shape[0] != SUPPORTED_DV) return error.InvalidShape;
    if (xqf.shape[0] != yf.shape[1] or xqf.shape[1] != SUPPORTED_HV * SUPPORTED_DV) return error.InvalidShape;
    if (xsf.shape[0] != SUPPORTED_HV / 2 or xsf.shape[1] != yf.shape[1]) return error.InvalidShape;

    return .{
        .dims = .{ .m_rows = m, .rps = rps },
        .elems = .init(.{
            .y = try op_contract.checkedMulU64(m, @as(u64, SUPPORTED_HV) * SUPPORTED_DV),
            .z_buf = try op_contract.checkedMulU64(m, SUPPORTED_Z_STRIDE),
            .norm_w = SUPPORTED_DV,
            .xq = try op_contract.checkedMulU64(m, @as(u64, SUPPORTED_HV) * SUPPORTED_DV),
            .xs = try op_contract.checkedMulU64(SUPPORTED_HV / 2, m),
        }),
    };
}

/// Fail-closed contract for `gdn_norm_gate_quant_prefill_rps{1,4}_bf16`.
/// Refuses explicit `.rps1` for `M > RPS1_MAX_M` (63); `M >= 64` requires `.rps4` or `null` (auto).
/// Caller MUST issue `enc.memoryBarrierBuffers()` before calling `encodeNormGateQuantPrefill`
/// whenever `y`, `z_buf`, or `norm_w` was written earlier in the same compute encoder, and again
/// before any downstream kernel reads `xq` or `xs`.
pub const NORM_GATE_QUANT_CONTRACT: op_contract.OpContract(NormGateQuantArg, common.Route, ?RowsPerSg, NormGateQuantDims) = .{
    .args = .init(.{
        .y = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(4), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .z_buf = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.range(2, 3), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .norm_w = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(1), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .xq = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.int8), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .xs = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
    }),
    .kernels = .init(.{
        .metal = &.{
            fusion_gen.gdn_norm_gate_quant_prefill_rps1_bf16_metal_fn,
            fusion_gen.gdn_norm_gate_quant_prefill_rps4_bf16_metal_fn,
        },
    }),
    .dims = validateNormGateQuantDims,
};

/// Encodes `gdn_norm_gate_quant_prefill_rps{1,4}_bf16` on a caller-owned `qs.Encoder`.
/// Caller MUST issue `enc.memoryBarrierBuffers()` before this call whenever `y`, `z_buf`, or
/// `norm_w` was produced earlier in the same compute encoder, and again before any downstream
/// kernel reads `xq` or `xs`.
pub fn encodeNormGateQuantPrefill(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: NormGateQuantSpec,
) common.DispatchError!common.DispatchResult {
    if (dev.vt.kind != .metal) return error.UnsupportedOperation;
    const facts: op_contract.Facts(NormGateQuantArg) = .init(.{
        .y = spec.y.facts(),
        .z_buf = spec.z_buf.facts(),
        .norm_w = spec.norm_w.facts(),
        .xq = spec.xq.facts(),
        .xs = spec.xs.facts(),
    });
    const v = try op_contract.validate(&NORM_GATE_QUANT_CONTRACT, .metal, &facts, spec.rows_per_sg);
    const rps: RowsPerSg = v.dims.rps;
    const bundle: qs.KernelBundle = switch (rps) {
        .rps1 => .{
            .fn_name_z = fusion_gen.gdn_norm_gate_quant_prefill_rps1_bf16_metal_fn,
            .msl_source = fusion_gen.gdn_norm_gate_quant_prefill_rps1_bf16_metal_msl,
            .math_mode = fusion_gen.gdn_norm_gate_quant_prefill_rps1_bf16_metal_math_mode,
        },
        .rps4 => .{
            .fn_name_z = fusion_gen.gdn_norm_gate_quant_prefill_rps4_bf16_metal_fn,
            .msl_source = fusion_gen.gdn_norm_gate_quant_prefill_rps4_bf16_metal_msl,
            .math_mode = fusion_gen.gdn_norm_gate_quant_prefill_rps4_bf16_metal_math_mode,
        },
    };
    const pso = try cache.getOrCompileBundle(dev, bundle);
    const metrics: common.PsoMetrics = .{
        .max_total_threads_per_threadgroup = pso.max_tg_threads,
        .thread_execution_width = pso.simd_width,
        .static_tg_memory_bytes = 0,
    };
    if (metrics.thread_execution_width != SIMD_WIDTH) return error.OccupancyFloorFailed;
    if (metrics.max_total_threads_per_threadgroup < TG_THREADS) return error.OccupancyFloorFailed;

    const root = graphs.graph_gdn_norm_gate_quant_prefill_rps4_bf16.single;
    const p: graphs.NormGateQuantParams = .{ .m_rows = v.dims.m_rows };
    const rps_u32: u32 = @intFromEnum(rps);
    const grid: [3]u32 = .{ SUPPORTED_HV / 2, common.ceilDiv(v.dims.m_rows, 8 * rps_u32), 1 };
    const tg: [3]u32 = .{ TG_THREADS, 1, 1 };

    try enc.bindPipeline(v.ticket(), pso);
    try enc.setTensorReadOnly(spec.y, comptime common.bufSlot(root, "y"));
    try enc.setTensorReadOnly(spec.z_buf, comptime common.bufSlot(root, "z_buf"));
    try enc.setTensorReadOnly(spec.norm_w, comptime common.bufSlot(root, "norm_w"));
    try enc.setTensor(spec.xq, comptime common.bufSlot(root, "xq"));
    try enc.setTensor(spec.xs, comptime common.bufSlot(root, "xs"));
    try enc.setValue(graphs.NormGateQuantParams, &p, comptime common.paramsSlot(root));
    try enc.launchThreadgroups(v.ticket(), grid, tg);
    return .{ .graph_name = common.graphNameFromBundle(bundle), .grid = grid, .tg = tg, .metrics = metrics };
}

pub const GENERIC_TG_THREADS: u32 = 128;

pub const NormGateQuantGenericSpec = struct {
    /// GDN output `[M, HV, 128]` or `[1, M, HV, 128]`, BF16, row-contiguous, 8-byte aligned.
    y_in: qs.Tensor,
    /// Gate buffer `[M, z_stride]`, `[1, M, z_stride]`, or `[M, HV, 128]`, BF16, row-contiguous, 8-byte aligned.
    z_buf: qs.Tensor,
    /// Per-head RMSNorm weights `[128]`, BF16, row-contiguous, 8-byte aligned.
    norm_w: qs.Tensor,
    /// Quantized INT8 output `[M, HV * 128]`, I8, row-contiguous, 8-byte aligned, non-aliasing.
    q_out: qs.Tensor,
    /// Block scales `[HV / 2, M]`, F32, row-contiguous, non-aliasing.
    s_out: qs.Tensor,
    /// Column offset into each row of `z_buf` (`0` for standalone `z`, `8192` for joined `qkvz`).
    z_off: u32 = 0,
    /// RMSNorm epsilon (default `1e-6`).
    eps: f32 = 1e-6,
    /// Quantization scale floor (`> 0`, finite; default `1e-20`).
    floor_s: f32 = 1e-20,
};

pub const NormGateQuantGenericArg = enum(u8) { y_in, z_buf, norm_w, q_out, s_out };

pub const NormGateQuantGenericConfig = struct {
    z_off: u32 = 0,
    eps: f32 = 1e-6,
    floor_s: f32 = 1e-20,
};

pub const NormGateQuantGenericDims = struct {
    hv: u32,
    m_rows: u32,
    z_stride: u32,
    z_off: u32,
    eps_bits: u32,
    floor_s: f32,
};

fn validateNormGateQuantGenericDims(
    facts: *const op_contract.Facts(NormGateQuantGenericArg),
    cfg: NormGateQuantGenericConfig,
) op_contract.Error!op_contract.Need(NormGateQuantGenericArg, NormGateQuantGenericDims) {
    if (!std.math.isFinite(cfg.eps) or cfg.eps < 0.0) return error.InvalidShape;
    if (!std.math.isFinite(cfg.floor_s) or !(cfg.floor_s > 0.0)) return error.InvalidShape;

    const yf = facts.get(.y_in) orelse return error.InvalidShape;
    const zf = facts.get(.z_buf) orelse return error.InvalidShape;
    const nf = facts.get(.norm_w) orelse return error.InvalidShape;
    const qf = facts.get(.q_out) orelse return error.InvalidShape;
    const sf = facts.get(.s_out) orelse return error.InvalidShape;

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
    const k_tot_u64 = try op_contract.checkedMulU64(hv, SUPPORTED_DV);
    const k_tot: u32 = std.math.cast(u32, k_tot_u64) orelse return error.InvalidShape;

    var z_stride: u32 = 0;
    if (zf.ndim == 2) {
        if (zf.shape[0] != m_i) return error.InvalidShape;
        z_stride = try op_contract.checkedPosDimU32(zf.shape[1]);
    } else if (zf.ndim == 3) {
        if (zf.shape[0] == 1 and zf.shape[1] == m_i) {
            z_stride = try op_contract.checkedPosDimU32(zf.shape[2]);
        } else if (zf.shape[0] == m_i and zf.shape[1] == hv_i and zf.shape[2] == SUPPORTED_DV) {
            z_stride = k_tot;
        } else return error.InvalidShape;
    } else return error.InvalidShape;

    if ((cfg.z_off & 3) != 0 or (z_stride & 3) != 0) return error.InvalidShape;
    if (@as(u64, z_stride) < @as(u64, cfg.z_off) + k_tot_u64) return error.InvalidShape;
    if (nf.shape[0] != SUPPORTED_DV) return error.InvalidShape;
    if (qf.shape[0] != m_i or qf.shape[1] != @as(i32, @intCast(k_tot))) return error.InvalidShape;
    if (sf.shape[0] != @as(i32, @intCast(hv / 2)) or sf.shape[1] != m_i) return error.InvalidShape;

    if (!op_contract.isByteOffsetAligned(yf, 8) or
        !op_contract.isByteOffsetAligned(zf, 8) or
        !op_contract.isByteOffsetAligned(nf, 8) or
        !op_contract.isByteOffsetAligned(qf, 8))
    {
        return error.InvalidShape;
    }

    const mk = try op_contract.checkedMulU64(m, k_tot);
    const z_elems = try op_contract.checkedMulU64(m, z_stride);
    if (mk > std.math.maxInt(u32) or z_elems > std.math.maxInt(u32)) return error.InvalidShape;

    return .{
        .dims = .{
            .hv = hv,
            .m_rows = m,
            .z_stride = z_stride,
            .z_off = cfg.z_off,
            .eps_bits = @bitCast(cfg.eps),
            .floor_s = cfg.floor_s,
        },
        .elems = .init(.{
            .y_in = mk,
            .z_buf = z_elems,
            .norm_w = SUPPORTED_DV,
            .q_out = mk,
            .s_out = try op_contract.checkedMulU64(hv / 2, m),
        }),
    };
}

/// Fail-closed runtime-shape contract for `gdn_norm_gate_quant_generic_bf16`.
pub const NORM_GATE_QUANT_GENERIC_CONTRACT: op_contract.OpContract(NormGateQuantGenericArg, common.Route, NormGateQuantGenericConfig, NormGateQuantGenericDims) = .{
    .args = .init(.{
        .y_in = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.range(3, 4), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .z_buf = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.range(2, 3), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .norm_w = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(1), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .q_out = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.int8), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .s_out = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
    }),
    .kernels = .init(.{
        .metal = &.{fusion_gen.gdn_norm_gate_quant_generic_bf16_metal_fn},
    }),
    .dims = validateNormGateQuantGenericDims,
};

/// Encodes runtime-shape `gdn_norm_gate_quant_generic_bf16` for arbitrary even `HV >= 2`,
/// `M >= 1`, `z_off`, `z_stride`, `eps`, and `floor_s`.
pub fn encodeNormGateQuant(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: NormGateQuantGenericSpec,
) common.DispatchError!common.DispatchResult {
    if (dev.vt.kind != .metal) return error.UnsupportedOperation;
    const facts: op_contract.Facts(NormGateQuantGenericArg) = .init(.{
        .y_in = spec.y_in.facts(),
        .z_buf = spec.z_buf.facts(),
        .norm_w = spec.norm_w.facts(),
        .q_out = spec.q_out.facts(),
        .s_out = spec.s_out.facts(),
    });
    const v = try op_contract.validate(&NORM_GATE_QUANT_GENERIC_CONTRACT, .metal, &facts, .{
        .z_off = spec.z_off,
        .eps = spec.eps,
        .floor_s = spec.floor_s,
    });
    const bundle: qs.KernelBundle = .{
        .fn_name_z = fusion_gen.gdn_norm_gate_quant_generic_bf16_metal_fn,
        .msl_source = fusion_gen.gdn_norm_gate_quant_generic_bf16_metal_msl,
        .math_mode = fusion_gen.gdn_norm_gate_quant_generic_bf16_metal_math_mode,
    };
    const pso = try cache.getOrCompileBundle(dev, bundle);
    const metrics: common.PsoMetrics = .{
        .max_total_threads_per_threadgroup = pso.max_tg_threads,
        .thread_execution_width = pso.simd_width,
        .static_tg_memory_bytes = 0,
    };
    if (metrics.thread_execution_width != SIMD_WIDTH) return error.OccupancyFloorFailed;
    if (metrics.max_total_threads_per_threadgroup < GENERIC_TG_THREADS) return error.OccupancyFloorFailed;

    const root = graphs.graph_gdn_norm_gate_quant_generic_bf16.single;
    const p: graphs.NormGateQuantGenericParams = .{
        .hv = v.dims.hv,
        .m_rows = v.dims.m_rows,
        .z_stride = v.dims.z_stride,
        .z_off = v.dims.z_off,
        .eps_bits = v.dims.eps_bits,
        .floor_s = v.dims.floor_s,
    };
    const grid: [3]u32 = .{ v.dims.hv / 2, common.ceilDiv(v.dims.m_rows, 4), 1 };
    const tg: [3]u32 = .{ GENERIC_TG_THREADS, 1, 1 };

    try enc.bindPipeline(v.ticket(), pso);
    try enc.setTensorReadOnly(spec.y_in, comptime common.bufSlot(root, "y_in"));
    try enc.setTensorReadOnly(spec.z_buf, comptime common.bufSlot(root, "z_buf"));
    try enc.setTensorReadOnly(spec.norm_w, comptime common.bufSlot(root, "norm_w"));
    try enc.setTensor(spec.q_out, comptime common.bufSlot(root, "q_out"));
    try enc.setTensor(spec.s_out, comptime common.bufSlot(root, "s_out"));
    try enc.setValue(graphs.NormGateQuantGenericParams, &p, comptime common.paramsSlot(root));
    try enc.launchThreadgroups(v.ticket(), grid, tg);
    return .{ .graph_name = common.graphNameFromBundle(bundle), .grid = grid, .tg = tg, .metrics = metrics };
}

test "gdn/norm_gate_quant: generic comptime ABI slots and fail-closed contract" {
    const root = graphs.graph_gdn_norm_gate_quant_generic_bf16.single;
    try std.testing.expectEqual(@as(u32, 0), comptime common.bufSlot(root, "y_in"));
    try std.testing.expectEqual(@as(u32, 1), comptime common.bufSlot(root, "z_buf"));
    try std.testing.expectEqual(@as(u32, 2), comptime common.bufSlot(root, "norm_w"));
    try std.testing.expectEqual(@as(u32, 3), comptime common.bufSlot(root, "q_out"));
    try std.testing.expectEqual(@as(u32, 4), comptime common.bufSlot(root, "s_out"));
    try std.testing.expectEqual(@as(u32, 5), comptime common.paramsSlot(root));

    for ([_]u32{ 2, 8, 32 }) |hv| {
        const k_tot = hv * SUPPORTED_DV;
        const ok: op_contract.Facts(NormGateQuantGenericArg) = .init(.{
            .y_in = common.makeFakeFacts(&.{ 17, hv, SUPPORTED_DV }, .bfloat16, 1),
            .z_buf = common.makeFakeFacts(&.{ 17, k_tot }, .bfloat16, 2),
            .norm_w = common.makeFakeFacts(&.{SUPPORTED_DV}, .bfloat16, 3),
            .q_out = common.makeFakeFacts(&.{ 17, k_tot }, .int8, 4),
            .s_out = common.makeFakeFacts(&.{ hv / 2, 17 }, .float32, 5),
        });
        const v = try op_contract.validate(&NORM_GATE_QUANT_GENERIC_CONTRACT, .metal, &ok, .{});
        try std.testing.expectEqual(hv, v.dims.hv);
        try std.testing.expectEqual(@as(u32, 17), v.dims.m_rows);
    }

    // Refuse non-positive floor_s and odd hv
    const ok_base: op_contract.Facts(NormGateQuantGenericArg) = .init(.{
        .y_in = common.makeFakeFacts(&.{ 4, 4, SUPPORTED_DV }, .bfloat16, 1),
        .z_buf = common.makeFakeFacts(&.{ 4, 512 }, .bfloat16, 2),
        .norm_w = common.makeFakeFacts(&.{SUPPORTED_DV}, .bfloat16, 3),
        .q_out = common.makeFakeFacts(&.{ 4, 512 }, .int8, 4),
        .s_out = common.makeFakeFacts(&.{ 2, 4 }, .float32, 5),
    });
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&NORM_GATE_QUANT_GENERIC_CONTRACT, .metal, &ok_base, .{ .floor_s = 0.0 }));
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&NORM_GATE_QUANT_GENERIC_CONTRACT, .metal, &ok_base, .{ .eps = -1.0 }));
}

test "gdn/norm_gate_quant: comptime ABI slots and fail-closed contract" {
    const r1 = graphs.graph_gdn_norm_gate_quant_prefill_rps1_bf16.single;
    const r4 = graphs.graph_gdn_norm_gate_quant_prefill_rps4_bf16.single;
    inline for (.{ r1, r4 }) |root| {
        try std.testing.expectEqual(@as(u32, 0), comptime common.bufSlot(root, "y"));
        try std.testing.expectEqual(@as(u32, 3), comptime common.bufSlot(root, "xq"));
        try std.testing.expectEqual(@as(u32, 4), comptime common.bufSlot(root, "xs"));
        try std.testing.expectEqual(@as(u32, 5), comptime common.paramsSlot(root));
    }

    const ok: op_contract.Facts(NormGateQuantArg) = .init(.{
        .y = common.makeFakeFacts(&.{ 1, 1279, 32, 128 }, .bfloat16, 1),
        .z_buf = common.makeFakeFacts(&.{ 1, 1279, 12288 }, .bfloat16, 2),
        .norm_w = common.makeFakeFacts(&.{128}, .bfloat16, 3),
        .xq = common.makeFakeFacts(&.{ 1279, 4096 }, .int8, 4),
        .xs = common.makeFakeFacts(&.{ 16, 1279 }, .float32, 5),
    });
    const v = try op_contract.validate(&NORM_GATE_QUANT_CONTRACT, .metal, &ok, null);
    try std.testing.expectEqual(@as(u32, 1279), v.dims.m_rows);
    try std.testing.expectEqual(RowsPerSg.rps4, v.dims.rps);

    // Explicit rps1 refused for M >= 64 (gate-compared rps1 domain is 1..63).
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&NORM_GATE_QUANT_CONTRACT, .metal, &ok, .rps1));

    var m64 = ok;
    m64.set(.y, common.makeFakeFacts(&.{ 1, 64, 32, 128 }, .bfloat16, 1));
    m64.set(.z_buf, common.makeFakeFacts(&.{ 1, 64, 12288 }, .bfloat16, 2));
    m64.set(.xq, common.makeFakeFacts(&.{ 64, 4096 }, .int8, 4));
    m64.set(.xs, common.makeFakeFacts(&.{ 16, 64 }, .float32, 5));
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&NORM_GATE_QUANT_CONTRACT, .metal, &m64, .rps1));
    const v64_auto = try op_contract.validate(&NORM_GATE_QUANT_CONTRACT, .metal, &m64, null);
    try std.testing.expectEqual(RowsPerSg.rps4, v64_auto.dims.rps);

    // Explicit rps1 accepted at exact boundary M = 63.
    var m63 = ok;
    m63.set(.y, common.makeFakeFacts(&.{ 1, 63, 32, 128 }, .bfloat16, 1));
    m63.set(.z_buf, common.makeFakeFacts(&.{ 1, 63, 12288 }, .bfloat16, 2));
    m63.set(.xq, common.makeFakeFacts(&.{ 63, 4096 }, .int8, 4));
    m63.set(.xs, common.makeFakeFacts(&.{ 16, 63 }, .float32, 5));
    const v63 = try op_contract.validate(&NORM_GATE_QUANT_CONTRACT, .metal, &m63, .rps1);
    try std.testing.expectEqual(RowsPerSg.rps1, v63.dims.rps);

    var bad_z = ok;
    bad_z.set(.z_buf, common.makeFakeFacts(&.{ 1, 1279, 8192 }, .bfloat16, 2));
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&NORM_GATE_QUANT_CONTRACT, .metal, &bad_z, null));
}
