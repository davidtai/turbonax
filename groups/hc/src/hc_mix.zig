// SPDX-License-Identifier: Apache-2.0
//! Fail-closed Quicksilver CBC runtime dispatch for `hc_mix_bf16`
//! (`HcMixCore`): generic multi-stream Hyper-Connection residual write + per-stream RMSNorm + mix.
//!
//! ## Ordering contract
//! Runs on a caller-owned single-CommandBuffer `qs.Encoder`. Whenever inputs were written earlier
//! in the same compute encoder, the caller MUST issue `enc.memoryBarrierBuffers()` before calling
//! `encodeHcMix`, and again before any downstream kernel reads `h_next` or `mixed_out`.

const std = @import("std");
const qs = @import("quicksilver");
const fusion_gen = @import("turbonax_fusion_generated");
const graphs = @import("graphs.zig");
const common = @import("common.zig");

const op_contract = qs.op_contract;

pub const SIMD_WIDTH: u32 = 32;
pub const TG_THREADS: u32 = 256;
pub const MAX_HC: u32 = 8;

pub const HcMixSpec = struct {
    /// Input multi-stream state `[M, HC, H]`, BF16, row-contiguous (`1 <= HC <= 8`).
    h_in: qs.Tensor,
    /// Branch output `[M, H]`, BF16, row-contiguous.
    branch_out: qs.Tensor,
    /// Residual inject weights `[M, HC]`, BF16, row-contiguous.
    inj_w: qs.Tensor,
    /// Collapse mix weights `[M, HC]`, F32, row-contiguous.
    mix_w: qs.Tensor,
    /// Per-stream RMSNorm weights `[HC, H]`, BF16, row-contiguous.
    norm_w: qs.Tensor,
    /// Updated multi-stream state `[M, HC, H]`, BF16, row-contiguous, non-aliasing.
    h_next: qs.Tensor,
    /// Collapsed mixed output `[M, H]`, BF16, row-contiguous, non-aliasing.
    mixed_out: qs.Tensor,
    /// RMSNorm epsilon (`> 0`, finite).
    eps: f32 = 1e-6,
};

pub const HcMixArg = enum(u8) { h_in, branch_out, inj_w, mix_w, norm_w, h_next, mixed_out };

pub const HcMixDims = struct {
    m_rows: u32,
    hc: u32,
    hidden: u32,
};

fn validateHcMixDims(
    facts: *const op_contract.Facts(HcMixArg),
    eps: f32,
) op_contract.Error!op_contract.Need(HcMixArg, HcMixDims) {
    if (!std.math.isFinite(eps) or eps <= 0.0) return error.InvalidShape;
    const hf = facts.get(.h_in) orelse return error.InvalidShape;
    const bf = facts.get(.branch_out) orelse return error.InvalidShape;
    const iwf = facts.get(.inj_w) orelse return error.InvalidShape;
    const mwf = facts.get(.mix_w) orelse return error.InvalidShape;
    const nwf = facts.get(.norm_w) orelse return error.InvalidShape;
    const hnf = facts.get(.h_next) orelse return error.InvalidShape;
    const mof = facts.get(.mixed_out) orelse return error.InvalidShape;

    const m = try op_contract.checkedPosDimU32(hf.shape[0]);
    const hc = try op_contract.checkedPosDimU32(hf.shape[1]);
    const hidden = try op_contract.checkedPosDimU32(hf.shape[2]);
    if (hc > MAX_HC) return error.InvalidShape;

    if (bf.shape[0] != hf.shape[0] or bf.shape[1] != hf.shape[2]) return error.InvalidShape;
    if (iwf.shape[0] != hf.shape[0] or iwf.shape[1] != hf.shape[1]) return error.InvalidShape;
    if (mwf.shape[0] != hf.shape[0] or mwf.shape[1] != hf.shape[1]) return error.InvalidShape;
    if (nwf.shape[0] != hf.shape[1] or nwf.shape[1] != hf.shape[2]) return error.InvalidShape;
    if (hnf.shape[0] != hf.shape[0] or hnf.shape[1] != hf.shape[1] or hnf.shape[2] != hf.shape[2]) return error.InvalidShape;
    if (mof.shape[0] != hf.shape[0] or mof.shape[1] != hf.shape[2]) return error.InvalidShape;

    const mh = try op_contract.checkedMulU64(m, hidden);
    const mhc = try op_contract.checkedMulU64(m, hc);
    const mhch = try op_contract.checkedMulU64(mhc, hidden);
    const hch = try op_contract.checkedMulU64(hc, hidden);

    return .{
        .dims = .{ .m_rows = m, .hc = hc, .hidden = hidden },
        .elems = .init(.{
            .h_in = mhch,
            .branch_out = mh,
            .inj_w = mhc,
            .mix_w = mhc,
            .norm_w = hch,
            .h_next = mhch,
            .mixed_out = mh,
        }),
    };
}

pub const HC_MIX_CONTRACT: op_contract.OpContract(HcMixArg, common.Route, f32, HcMixDims) = .{
    .args = .init(.{
        .h_in = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(3), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .branch_out = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .inj_w = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .mix_w = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .norm_w = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .h_next = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.exact(3), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .mixed_out = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
    }),
    .kernels = .init(.{
        .metal = &.{fusion_gen.hc_mix_bf16_metal_fn},
    }),
    .dims = validateHcMixDims,
};

pub fn encodeHcMix(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: HcMixSpec,
) common.DispatchError!common.DispatchResult {
    if (dev.vt.kind != .metal) return error.UnsupportedOperation;
    const facts: op_contract.Facts(HcMixArg) = .init(.{
        .h_in = spec.h_in.facts(),
        .branch_out = spec.branch_out.facts(),
        .inj_w = spec.inj_w.facts(),
        .mix_w = spec.mix_w.facts(),
        .norm_w = spec.norm_w.facts(),
        .h_next = spec.h_next.facts(),
        .mixed_out = spec.mixed_out.facts(),
    });
    const v = try op_contract.validate(&HC_MIX_CONTRACT, .metal, &facts, spec.eps);
    const bundle: qs.KernelBundle = .{
        .fn_name_z = fusion_gen.hc_mix_bf16_metal_fn,
        .msl_source = fusion_gen.hc_mix_bf16_metal_msl,
        .math_mode = fusion_gen.hc_mix_bf16_metal_math_mode,
    };
    const pso = try cache.getOrCompileBundle(dev, bundle);
    const metrics: common.PsoMetrics = .{
        .max_total_threads_per_threadgroup = pso.max_tg_threads,
        .thread_execution_width = pso.simd_width,
        .static_tg_memory_bytes = graphs.HC_MIX_SMEM_BYTES,
    };
    if (metrics.thread_execution_width != SIMD_WIDTH) return error.OccupancyFloorFailed;
    if (metrics.max_total_threads_per_threadgroup < TG_THREADS) return error.OccupancyFloorFailed;

    const root = graphs.graph_hc_mix_bf16.single;
    const p: graphs.HcMixParams = .{
        .m_rows = v.dims.m_rows,
        .hc = v.dims.hc,
        .hidden = v.dims.hidden,
        .eps = spec.eps,
    };
    const grid: [3]u32 = .{ v.dims.m_rows, 1, 1 };
    const tg: [3]u32 = .{ TG_THREADS, 1, 1 };

    try enc.bindPipeline(v.ticket(), pso);
    try enc.setTensorReadOnly(spec.h_in, comptime common.bufSlot(root, "h_in"));
    try enc.setTensorReadOnly(spec.branch_out, comptime common.bufSlot(root, "branch_out"));
    try enc.setTensorReadOnly(spec.inj_w, comptime common.bufSlot(root, "inj_w"));
    try enc.setTensorReadOnly(spec.mix_w, comptime common.bufSlot(root, "mix_w"));
    try enc.setTensorReadOnly(spec.norm_w, comptime common.bufSlot(root, "norm_w"));
    try enc.setTensor(spec.h_next, comptime common.bufSlot(root, "h_next"));
    try enc.setTensor(spec.mixed_out, comptime common.bufSlot(root, "mixed_out"));
    try enc.setValue(graphs.HcMixParams, &p, comptime common.paramsSlot(root));
    try enc.launchThreadgroups(v.ticket(), grid, tg);
    return .{ .graph_name = common.graphNameFromBundle(bundle), .grid = grid, .tg = tg, .metrics = metrics };
}

test "hc/hc_mix: comptime ABI slots and fail-closed contract" {
    const root = graphs.graph_hc_mix_bf16.single;
    try std.testing.expectEqual(@as(u32, 0), comptime common.bufSlot(root, "h_in"));
    try std.testing.expectEqual(@as(u32, 1), comptime common.bufSlot(root, "branch_out"));
    try std.testing.expectEqual(@as(u32, 2), comptime common.bufSlot(root, "inj_w"));
    try std.testing.expectEqual(@as(u32, 3), comptime common.bufSlot(root, "mix_w"));
    try std.testing.expectEqual(@as(u32, 4), comptime common.bufSlot(root, "norm_w"));
    try std.testing.expectEqual(@as(u32, 5), comptime common.bufSlot(root, "h_next"));
    try std.testing.expectEqual(@as(u32, 6), comptime common.bufSlot(root, "mixed_out"));
    try std.testing.expectEqual(@as(u32, 7), comptime common.paramsSlot(root));

    const ok: op_contract.Facts(HcMixArg) = .init(.{
        .h_in = common.makeFakeFacts(&.{ 3, 4, 256 }, .bfloat16, 1),
        .branch_out = common.makeFakeFacts(&.{ 3, 256 }, .bfloat16, 2),
        .inj_w = common.makeFakeFacts(&.{ 3, 4 }, .bfloat16, 3),
        .mix_w = common.makeFakeFacts(&.{ 3, 4 }, .float32, 4),
        .norm_w = common.makeFakeFacts(&.{ 4, 256 }, .bfloat16, 5),
        .h_next = common.makeFakeFacts(&.{ 3, 4, 256 }, .bfloat16, 6),
        .mixed_out = common.makeFakeFacts(&.{ 3, 256 }, .bfloat16, 7),
    });
    const v = try op_contract.validate(&HC_MIX_CONTRACT, .metal, &ok, 1e-6);
    try std.testing.expectEqual(@as(u32, 3), v.dims.m_rows);
    try std.testing.expectEqual(@as(u32, 4), v.dims.hc);
    try std.testing.expectEqual(@as(u32, 256), v.dims.hidden);

    // hc > 8 refused
    var bad_hc = ok;
    bad_hc.set(.h_in, common.makeFakeFacts(&.{ 3, 9, 256 }, .bfloat16, 1));
    bad_hc.set(.inj_w, common.makeFakeFacts(&.{ 3, 9 }, .bfloat16, 3));
    bad_hc.set(.mix_w, common.makeFakeFacts(&.{ 3, 9 }, .float32, 4));
    bad_hc.set(.norm_w, common.makeFakeFacts(&.{ 9, 256 }, .bfloat16, 5));
    bad_hc.set(.h_next, common.makeFakeFacts(&.{ 3, 9, 256 }, .bfloat16, 6));
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&HC_MIX_CONTRACT, .metal, &bad_hc, 1e-6));

    // Non-positive eps refused
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&HC_MIX_CONTRACT, .metal, &ok, 0.0));
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&HC_MIX_CONTRACT, .metal, &ok, std.math.nan(f32)));

    // Aliasing h_next with h_in refused
    var bad_alias = ok;
    bad_alias.set(.h_next, common.makeFakeFacts(&.{ 3, 4, 256 }, .bfloat16, 1));
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&HC_MIX_CONTRACT, .metal, &bad_alias, 1e-6));
}
