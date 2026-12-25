// SPDX-License-Identifier: Apache-2.0
//! Fail-closed Quicksilver CBC runtime dispatch for `tnx_gdn_rot_and_ab`
//! (`GdnRotAndAbCore`, graph `gdn_rot_and_ab_2048_32_bf16`).
//!
//! ## Ordering contract
//! Runs on a caller-owned single-CommandBuffer `qs.Encoder`. Whenever `x` or `w_ab` was written
//! earlier in the same compute encoder, the caller MUST issue `enc.memoryBarrierBuffers()` before
//! calling `encodeRotAndAb`, and again before any downstream kernel reads `x_rot`, `a_out`, or `b_out`.

const std = @import("std");
const qs = @import("quicksilver");
const fusion_gen = @import("turbonax_fusion_generated");
const graphs = @import("graphs.zig");
const common = @import("common.zig");

const op_contract = qs.op_contract;

pub const SIMD_WIDTH: u32 = 32;
pub const TG_THREADS: u32 = 256;
pub const SUPPORTED_K: u32 = graphs.SUPPORTED_ROT_K; // 2048
pub const SUPPORTED_HV: u32 = graphs.SUPPORTED_HV; // 32
pub const MAX_M_ROWS: u32 = graphs.SUPPORTED_ROT_MAX_M; // 512

pub const RotAndAbSpec = struct {
    /// Input activations `[M, K]`, BF16, row-contiguous.
    x: qs.Tensor,
    /// Pre-transposed joined `a`/`b` weights `[K, 2 * HV]`, BF16, row-contiguous.
    w_ab: qs.Tensor,
    /// Rotated output `[M, K]`, BF16, row-contiguous, non-aliasing.
    x_rot: qs.Tensor,
    /// Projected `a` `[1, M, HV]`, BF16, row-contiguous, non-aliasing.
    a_out: qs.Tensor,
    /// Projected `b` `[1, M, HV]`, BF16, row-contiguous, non-aliasing.
    b_out: qs.Tensor,
};

pub const RotAndAbArg = enum(u8) { x, w_ab, x_rot, a_out, b_out };

pub const RotAndAbDims = struct {
    m_rows: u32,
};

fn validateRotAndAbDims(
    facts: *const op_contract.Facts(RotAndAbArg),
    _: void,
) op_contract.Error!op_contract.Need(RotAndAbArg, RotAndAbDims) {
    const xf = facts.get(.x) orelse return error.InvalidShape;
    const wf = facts.get(.w_ab) orelse return error.InvalidShape;
    const xrf = facts.get(.x_rot) orelse return error.InvalidShape;
    const af = facts.get(.a_out) orelse return error.InvalidShape;
    const bf = facts.get(.b_out) orelse return error.InvalidShape;

    const m = try op_contract.checkedPosDimU32(xf.shape[0]);
    if (m > MAX_M_ROWS) return error.InvalidShape;
    if (xf.shape[1] != SUPPORTED_K) return error.InvalidShape;
    if (wf.shape[0] != SUPPORTED_K or wf.shape[1] != 2 * SUPPORTED_HV) return error.InvalidShape;
    if (xrf.shape[0] != xf.shape[0] or xrf.shape[1] != SUPPORTED_K) return error.InvalidShape;
    if (af.shape[0] != 1 or af.shape[1] != xf.shape[0] or af.shape[2] != SUPPORTED_HV) return error.InvalidShape;
    if (bf.shape[0] != 1 or bf.shape[1] != xf.shape[0] or bf.shape[2] != SUPPORTED_HV) return error.InvalidShape;

    return .{
        .dims = .{ .m_rows = m },
        .elems = .init(.{
            .x = try op_contract.checkedMulU64(m, SUPPORTED_K),
            .w_ab = @as(u64, SUPPORTED_K) * (2 * SUPPORTED_HV),
            .x_rot = try op_contract.checkedMulU64(m, SUPPORTED_K),
            .a_out = try op_contract.checkedMulU64(m, SUPPORTED_HV),
            .b_out = try op_contract.checkedMulU64(m, SUPPORTED_HV),
        }),
    };
}

/// Fail-closed contract for `gdn_rot_and_ab_2048_32_bf16`.
/// Caller MUST issue `enc.memoryBarrierBuffers()` before calling `encodeRotAndAb` whenever
/// `x` or `w_ab` was written earlier in the same compute encoder, and again before downstream reads.
pub const ROT_AND_AB_CONTRACT: op_contract.OpContract(RotAndAbArg, common.Route, void, RotAndAbDims) = .{
    .args = .init(.{
        .x = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .w_ab = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .x_rot = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .a_out = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.exact(3), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .b_out = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.exact(3), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
    }),
    .kernels = .init(.{
        .metal = &.{
            fusion_gen.gdn_rot_and_ab_2048_32_bf16_metal_fn,
            fusion_gen.gdn_rot_and_ab_parity_2048_32_bf16_metal_fn,
        },
    }),
    .dims = validateRotAndAbDims,
};

fn encodeRotAndAbImpl(
    comptime root: @TypeOf(graphs.graph_gdn_rot_and_ab_2048_32_bf16.single),
    bundle: qs.KernelBundle,
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: RotAndAbSpec,
) common.DispatchError!common.DispatchResult {
    if (dev.vt.kind != .metal) return error.UnsupportedOperation;
    const facts: op_contract.Facts(RotAndAbArg) = .init(.{
        .x = spec.x.facts(),
        .w_ab = spec.w_ab.facts(),
        .x_rot = spec.x_rot.facts(),
        .a_out = spec.a_out.facts(),
        .b_out = spec.b_out.facts(),
    });
    const v = try op_contract.validate(&ROT_AND_AB_CONTRACT, .metal, &facts, {});
    const pso = try cache.getOrCompileBundle(dev, bundle);
    const metrics: common.PsoMetrics = .{
        .max_total_threads_per_threadgroup = pso.max_tg_threads,
        .thread_execution_width = pso.simd_width,
        .static_tg_memory_bytes = graphs.ROT_AND_AB_SMEM_BYTES,
    };
    if (metrics.thread_execution_width != SIMD_WIDTH) return error.OccupancyFloorFailed;
    if (metrics.max_total_threads_per_threadgroup < TG_THREADS) return error.OccupancyFloorFailed;

    const p: graphs.RotAndAbParams = .{ .m_rows = v.dims.m_rows };
    const grid: [3]u32 = .{ 1 + (2 * SUPPORTED_HV) / 16, v.dims.m_rows, 1 };
    const tg: [3]u32 = .{ TG_THREADS, 1, 1 };

    try enc.bindPipeline(v.ticket(), pso);
    try enc.setTensorReadOnly(spec.x, comptime common.bufSlot(root, "x"));
    try enc.setTensorReadOnly(spec.w_ab, comptime common.bufSlot(root, "w_ab"));
    try enc.setTensor(spec.x_rot, comptime common.bufSlot(root, "x_rot"));
    try enc.setTensor(spec.a_out, comptime common.bufSlot(root, "a_out"));
    try enc.setTensor(spec.b_out, comptime common.bufSlot(root, "b_out"));
    try enc.setValue(graphs.RotAndAbParams, &p, comptime common.paramsSlot(root));
    try enc.launchThreadgroups(v.ticket(), grid, tg);
    return .{ .graph_name = common.graphNameFromBundle(bundle), .grid = grid, .tg = tg, .metrics = metrics };
}

/// Encodes `gdn_rot_and_ab_2048_32_bf16` on a caller-owned `qs.Encoder`.
/// Caller MUST issue `enc.memoryBarrierBuffers()` before this call whenever `x` or `w_ab` was
/// produced earlier in the same compute encoder, and again before any downstream kernel reads
/// `x_rot`, `a_out`, or `b_out`.
pub fn encodeRotAndAb(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: RotAndAbSpec,
) common.DispatchError!common.DispatchResult {
    return encodeRotAndAbImpl(
        graphs.graph_gdn_rot_and_ab_2048_32_bf16.single,
        .{
            .fn_name_z = fusion_gen.gdn_rot_and_ab_2048_32_bf16_metal_fn,
            .msl_source = fusion_gen.gdn_rot_and_ab_2048_32_bf16_metal_msl,
            .math_mode = fusion_gen.gdn_rot_and_ab_2048_32_bf16_metal_math_mode,
        },
        dev,
        cache,
        enc,
        spec,
    );
}

/// Encodes `gdn_rot_and_ab_parity_2048_32_bf16` (128-chunk balanced binary-tree A/B reduction
/// matching `GdnVerify1DispCore` 0-ULP across `TL=2..8` with full `N_K_SG` parallelism).
pub fn encodeRotAndAbParity(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: RotAndAbSpec,
) common.DispatchError!common.DispatchResult {
    return encodeRotAndAbImpl(
        graphs.graph_gdn_rot_and_ab_parity_2048_32_bf16.single,
        .{
            .fn_name_z = fusion_gen.gdn_rot_and_ab_parity_2048_32_bf16_metal_fn,
            .msl_source = fusion_gen.gdn_rot_and_ab_parity_2048_32_bf16_metal_msl,
            .math_mode = fusion_gen.gdn_rot_and_ab_parity_2048_32_bf16_metal_math_mode,
        },
        dev,
        cache,
        enc,
        spec,
    );
}

test "gdn/rot_and_ab: comptime ABI slots and fail-closed contract" {
    const root = graphs.graph_gdn_rot_and_ab_2048_32_bf16.single;
    try std.testing.expectEqual(@as(u32, 0), comptime common.bufSlot(root, "x"));
    try std.testing.expectEqual(@as(u32, 4), comptime common.bufSlot(root, "b_out"));
    try std.testing.expectEqual(@as(u32, 5), comptime common.paramsSlot(root));

    const ok: op_contract.Facts(RotAndAbArg) = .init(.{
        .x = common.makeFakeFacts(&.{ 8, 2048 }, .bfloat16, 1),
        .w_ab = common.makeFakeFacts(&.{ 2048, 64 }, .bfloat16, 2),
        .x_rot = common.makeFakeFacts(&.{ 8, 2048 }, .bfloat16, 3),
        .a_out = common.makeFakeFacts(&.{ 1, 8, 32 }, .bfloat16, 4),
        .b_out = common.makeFakeFacts(&.{ 1, 8, 32 }, .bfloat16, 5),
    });
    const v = try op_contract.validate(&ROT_AND_AB_CONTRACT, .metal, &ok, {});
    try std.testing.expectEqual(@as(u32, 8), v.dims.m_rows);

    var bad_k = ok;
    bad_k.set(.x, common.makeFakeFacts(&.{ 8, 1024 }, .bfloat16, 1));
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&ROT_AND_AB_CONTRACT, .metal, &bad_k, {}));
}
