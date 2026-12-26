// SPDX-License-Identifier: Apache-2.0
//! Fail-closed Quicksilver CBC runtime dispatch for `gdn_bf16_norm_gate_bf16`
//! (`GdnBf16NormGateCore`): per-head BF16 RMSNorm * norm_w * sigmoid(z).
//!
//! ## Ordering contract
//! Runs on a caller-owned single-CommandBuffer `qs.Encoder`. Whenever `y_in`, `z_in`, or
//! `norm_w` was written earlier in the same compute encoder, the caller MUST issue
//! `enc.memoryBarrierBuffers()` before calling `encodeBf16GdnNormGate`, and again before any
//! downstream kernel reads `y_out`.

const std = @import("std");
const qs = @import("quicksilver");
const fusion = @import("quickgroup_fusion");
const fusion_gen = @import("turbonax_fusion_generated");
const graphs = @import("graphs.zig");
const common = @import("common.zig");

const op_contract = qs.op_contract;

pub const SIMD_WIDTH: u32 = 32;
pub const HEADS_PER_TG: u32 = 4;
pub const TG_THREADS: u32 = SIMD_WIDTH * HEADS_PER_TG; // 128 threads = (32, 4, 1)

pub const Bf16GdnNormGateSpec = struct {
    /// GDN output `[M, HV, D]`, BF16, row-contiguous.
    y_in: qs.Tensor,
    /// Gate input `[M, HV, D]`, BF16, row-contiguous.
    z_in: qs.Tensor,
    /// Per-head RMSNorm weights `[D]`, BF16, row-contiguous.
    norm_w: qs.Tensor,
    /// Normalized & gated output `[M, HV, D]`, BF16, row-contiguous, non-aliasing.
    y_out: qs.Tensor,
    /// RMSNorm epsilon (`> 0`, finite; e.g. `1e-6`).
    eps: f32 = 1e-6,
};

pub const Bf16GdnNormGateArg = enum(u8) { y_in, z_in, norm_w, y_out };

pub const Bf16GdnNormGateDims = struct {
    m_rows: u32,
    hv: u32,
    head_dim: u32,
};

fn validateBf16GdnNormGateDims(
    facts: *const op_contract.Facts(Bf16GdnNormGateArg),
    eps: f32,
) op_contract.Error!op_contract.Need(Bf16GdnNormGateArg, Bf16GdnNormGateDims) {
    if (!std.math.isFinite(eps) or eps <= 0.0) return error.InvalidShape;
    const yf = facts.get(.y_in) orelse return error.InvalidShape;
    const zf = facts.get(.z_in) orelse return error.InvalidShape;
    const wf = facts.get(.norm_w) orelse return error.InvalidShape;
    const of = facts.get(.y_out) orelse return error.InvalidShape;

    const m = try op_contract.checkedPosDimU32(yf.shape[0]);
    const hv = try op_contract.checkedPosDimU32(yf.shape[1]);
    const head_dim = try op_contract.checkedPosDimU32(yf.shape[2]);
    if (zf.shape[0] != yf.shape[0] or zf.shape[1] != yf.shape[1] or zf.shape[2] != yf.shape[2]) return error.InvalidShape;
    if (wf.shape[0] != yf.shape[2]) return error.InvalidShape;
    if (of.shape[0] != yf.shape[0] or of.shape[1] != yf.shape[1] or of.shape[2] != yf.shape[2]) return error.InvalidShape;

    const total = try op_contract.checkedMulU64(try op_contract.checkedMulU64(m, hv), head_dim);
    // Fast 1-pass `vec<bfloat, 4>` path (`head_dim == 128`) requires 8-byte aligned tensor offsets.
    if (head_dim == 128) {
        if (!op_contract.isByteOffsetAligned(yf, 8) or
            !op_contract.isByteOffsetAligned(zf, 8) or
            !op_contract.isByteOffsetAligned(wf, 8) or
            !op_contract.isByteOffsetAligned(of, 8))
        {
            return error.InvalidShape;
        }
    }
    return .{
        .dims = .{ .m_rows = m, .hv = hv, .head_dim = head_dim },
        .elems = .init(.{
            .y_in = total,
            .z_in = total,
            .norm_w = head_dim,
            .y_out = total,
        }),
    };
}

pub const BF16_GDN_NORM_GATE_CONTRACT: op_contract.OpContract(Bf16GdnNormGateArg, common.Route, f32, Bf16GdnNormGateDims) = .{
    .args = .init(.{
        .y_in = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(3), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .z_in = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(3), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .norm_w = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(1), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .y_out = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.exact(3), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
    }),
    .kernels = .init(.{
        .metal = &.{fusion_gen.gdn_bf16_norm_gate_bf16_metal_fn},
    }),
    .dims = validateBf16GdnNormGateDims,
};

pub fn buildBf16GdnNormGateFnConstants(hv: u32, head_dim: u32) qs.Error!qs.FnConstants {
    const root = graphs.graph_gdn_bf16_norm_gate_bf16.single;
    comptime {
        if (fusion.params.hasFnConst(root, "m_rows")) {
            @compileError("GdnBf16NormGateCore must never mark m_rows as a function constant");
        }
        if (fusion.params.fnConstSlot(root, "hv") != 0 or fusion.params.fnConstSlot(root, "head_dim") != 1) {
            @compileError("GdnBf16NormGateCore fn_const_params slot mismatch");
        }
    }
    var fc: qs.FnConstants = .{};
    try fusion.params.putFnConst(root, "hv", &fc, hv);
    try fusion.params.putFnConst(root, "head_dim", &fc, head_dim);
    return fc;
}

/// Pre-compiles and caches the `(hv, head_dim)`-specialized `GdnBf16NormGateCore` Metal pipeline at model load.
pub fn prewarmBf16GdnNormGateFc(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    hv: u32,
    head_dim: u32,
) common.DispatchError!qs.Pipeline {
    if (dev.vt.kind != .metal) return error.UnsupportedOperation;
    if (hv == 0 or head_dim == 0) return error.InvalidShape;
    const bundle: qs.KernelBundle = .{
        .fn_name_z = fusion_gen.gdn_bf16_norm_gate_bf16_metal_fn,
        .msl_source = fusion_gen.gdn_bf16_norm_gate_bf16_metal_msl,
        .math_mode = fusion_gen.gdn_bf16_norm_gate_bf16_metal_math_mode,
    };
    const fc = try buildBf16GdnNormGateFnConstants(hv, head_dim);
    const pso = try cache.getOrCompileBundleFc(dev, bundle, &fc);
    if (pso.simd_width != SIMD_WIDTH or pso.max_tg_threads < TG_THREADS) return error.OccupancyFloorFailed;
    return pso;
}

fn encodeBf16GdnNormGateImpl(
    comptime require_fc: bool,
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: Bf16GdnNormGateSpec,
) common.DispatchError!common.DispatchResult {
    if (dev.vt.kind != .metal) return error.UnsupportedOperation;
    const facts: op_contract.Facts(Bf16GdnNormGateArg) = .init(.{
        .y_in = spec.y_in.facts(),
        .z_in = spec.z_in.facts(),
        .norm_w = spec.norm_w.facts(),
        .y_out = spec.y_out.facts(),
    });
    const v = try op_contract.validate(&BF16_GDN_NORM_GATE_CONTRACT, .metal, &facts, spec.eps);
    const bundle: qs.KernelBundle = .{
        .fn_name_z = fusion_gen.gdn_bf16_norm_gate_bf16_metal_fn,
        .msl_source = fusion_gen.gdn_bf16_norm_gate_bf16_metal_msl,
        .math_mode = fusion_gen.gdn_bf16_norm_gate_bf16_metal_math_mode,
    };
    const root = graphs.graph_gdn_bf16_norm_gate_bf16.single;
    const p: graphs.Bf16GdnNormGateParams = .{
        .m_rows = v.dims.m_rows,
        .hv = v.dims.hv,
        .head_dim = v.dims.head_dim,
        .eps = spec.eps,
    };
    const grid: [3]u32 = .{ common.ceilDiv(v.dims.hv, HEADS_PER_TG), v.dims.m_rows, 1 };
    const tg: [3]u32 = .{ SIMD_WIDTH, HEADS_PER_TG, 1 };

    const pso = if (comptime require_fc) blk: {
        const fc = try buildBf16GdnNormGateFnConstants(v.dims.hv, v.dims.head_dim);
        break :blk try fusion.params.requireAndBindSpecialized(root, dev, cache, enc, v.ticket(), bundle, &fc, &p);
    } else blk: {
        const pso_rt = try cache.getOrCompileBundle(dev, bundle);
        try enc.bindPipeline(v.ticket(), pso_rt);
        try enc.setValue(graphs.Bf16GdnNormGateParams, &p, comptime common.paramsSlot(root));
        break :blk pso_rt;
    };
    const metrics: common.PsoMetrics = .{
        .max_total_threads_per_threadgroup = pso.max_tg_threads,
        .thread_execution_width = pso.simd_width,
        .static_tg_memory_bytes = 0,
    };
    if (metrics.thread_execution_width != SIMD_WIDTH) return error.OccupancyFloorFailed;
    if (metrics.max_total_threads_per_threadgroup < TG_THREADS) return error.OccupancyFloorFailed;

    try enc.setTensorReadOnly(spec.y_in, comptime common.bufSlot(root, "y_in"));
    try enc.setTensorReadOnly(spec.z_in, comptime common.bufSlot(root, "z_in"));
    try enc.setTensorReadOnly(spec.norm_w, comptime common.bufSlot(root, "norm_w"));
    try enc.setTensor(spec.y_out, comptime common.bufSlot(root, "y_out"));
    try enc.launchThreadgroups(v.ticket(), grid, tg);
    return .{ .graph_name = common.graphNameFromBundle(bundle), .grid = grid, .tg = tg, .metrics = metrics };
}

/// Encodes unspecialized runtime-Params `GdnBf16NormGateCore`.
pub fn encodeBf16GdnNormGate(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: Bf16GdnNormGateSpec,
) common.DispatchError!common.DispatchResult {
    return encodeBf16GdnNormGateImpl(false, dev, cache, enc, spec);
}

/// Fail-closed request-path dispatch for prewarmed `(hv, head_dim)`-specialized `GdnBf16NormGateCore`.
/// Returns `Error.PipelineNotPrepared` if missing; never falls back.
pub fn encodeBf16GdnNormGateFc(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: Bf16GdnNormGateSpec,
) common.DispatchError!common.DispatchResult {
    return encodeBf16GdnNormGateImpl(true, dev, cache, enc, spec);
}

test "gdn/bf16_norm_gate: comptime ABI slots and fail-closed contract" {
    const root = graphs.graph_gdn_bf16_norm_gate_bf16.single;
    try std.testing.expectEqual(@as(u32, 0), comptime common.bufSlot(root, "y_in"));
    try std.testing.expectEqual(@as(u32, 1), comptime common.bufSlot(root, "z_in"));
    try std.testing.expectEqual(@as(u32, 2), comptime common.bufSlot(root, "norm_w"));
    try std.testing.expectEqual(@as(u32, 3), comptime common.bufSlot(root, "y_out"));
    try std.testing.expectEqual(@as(u32, 4), comptime common.paramsSlot(root));

    const ok: op_contract.Facts(Bf16GdnNormGateArg) = .init(.{
        .y_in = common.makeFakeFacts(&.{ 4, 8, 128 }, .bfloat16, 1),
        .z_in = common.makeFakeFacts(&.{ 4, 8, 128 }, .bfloat16, 2),
        .norm_w = common.makeFakeFacts(&.{128}, .bfloat16, 3),
        .y_out = common.makeFakeFacts(&.{ 4, 8, 128 }, .bfloat16, 4),
    });
    const v = try op_contract.validate(&BF16_GDN_NORM_GATE_CONTRACT, .metal, &ok, 1e-6);
    try std.testing.expectEqual(@as(u32, 4), v.dims.m_rows);
    try std.testing.expectEqual(@as(u32, 8), v.dims.hv);
    try std.testing.expectEqual(@as(u32, 128), v.dims.head_dim);

    // Non-positive or NaN eps refused
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&BF16_GDN_NORM_GATE_CONTRACT, .metal, &ok, 0.0));
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&BF16_GDN_NORM_GATE_CONTRACT, .metal, &ok, -1e-6));
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&BF16_GDN_NORM_GATE_CONTRACT, .metal, &ok, std.math.nan(f32)));

    // Mismatched norm_w refused
    var bad_w = ok;
    bad_w.set(.norm_w, common.makeFakeFacts(&.{64}, .bfloat16, 3));
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&BF16_GDN_NORM_GATE_CONTRACT, .metal, &bad_w, 1e-6));

    // Aliasing y_out with y_in refused
    var bad_alias = ok;
    bad_alias.set(.y_out, common.makeFakeFacts(&.{ 4, 8, 128 }, .bfloat16, 1));
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&BF16_GDN_NORM_GATE_CONTRACT, .metal, &bad_alias, 1e-6));

    // Wrong dtype refused
    var bad_dt = ok;
    bad_dt.set(.y_out, common.makeFakeFacts(&.{ 4, 8, 128 }, .float32, 4));
    try std.testing.expectError(error.InvalidDType, op_contract.validate(&BF16_GDN_NORM_GATE_CONTRACT, .metal, &bad_dt, 1e-6));

    // Math mode MUST be `.mlx_safe` (RED on `.fast` before #161).
    try std.testing.expectEqual(qs.types.MathMode.mlx_safe, fusion_gen.gdn_bf16_norm_gate_bf16_metal_math_mode);

    // 4 heads/TG geometry checks (`TG=(32, 4, 1)`, `grid_x = ceilDiv(hv, 4)`).
    try std.testing.expectEqual(@as(u32, 4), HEADS_PER_TG);
    try std.testing.expectEqual(@as(u32, 128), TG_THREADS);
    try std.testing.expectEqual(@as(u32, 1), common.ceilDiv(1, HEADS_PER_TG));
    try std.testing.expectEqual(@as(u32, 1), common.ceilDiv(3, HEADS_PER_TG));
    try std.testing.expectEqual(@as(u32, 1), common.ceilDiv(4, HEADS_PER_TG));
    try std.testing.expectEqual(@as(u32, 2), common.ceilDiv(5, HEADS_PER_TG));
    try std.testing.expectEqual(@as(u32, 8), common.ceilDiv(32, HEADS_PER_TG));

    // Misaligned 8-byte offset refused on fast 1-pass `head_dim == 128` vec4 path.
    var bad_align = ok;
    var y_off = common.makeFakeFacts(&.{ 4, 8, 128 }, .bfloat16, 1);
    y_off.byte_offset = 2;
    bad_align.set(.y_in, y_off);
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&BF16_GDN_NORM_GATE_CONTRACT, .metal, &bad_align, 1e-6));

    // Non-128 head_dim takes scalar fallback and accepts 2-byte aligned offset.
    var scalar_y = common.makeFakeFacts(&.{ 2, 4, 64 }, .bfloat16, 1);
    scalar_y.byte_offset = 2;
    const scalar_ok: op_contract.Facts(Bf16GdnNormGateArg) = .init(.{
        .y_in = scalar_y,
        .z_in = common.makeFakeFacts(&.{ 2, 4, 64 }, .bfloat16, 2),
        .norm_w = common.makeFakeFacts(&.{64}, .bfloat16, 3),
        .y_out = common.makeFakeFacts(&.{ 2, 4, 64 }, .bfloat16, 4),
    });
    _ = try op_contract.validate(&BF16_GDN_NORM_GATE_CONTRACT, .metal, &scalar_ok, 1e-6);
}
