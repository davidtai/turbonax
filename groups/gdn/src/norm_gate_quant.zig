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
