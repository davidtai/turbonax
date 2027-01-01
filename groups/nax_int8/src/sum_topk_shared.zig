// SPDX-License-Identifier: Apache-2.0
//! Fail-closed Quicksilver CBC runtime dispatch for `hint8_moe_sum_topk_shared_inv_v4`
//! (`InvPairTopk8Bf16Loader`) over the decomposed KGDAG
//! `InvPairTopk8Bf16Loader -> MoeSumTopkCore -> SharedSigmoidGateAddHook -> Bf16Vec8Store`.
//!
//! ## Ordering contract (`hint8_moe_sum_topk_shared_inv_dep_v4` replacement)
//! Both `hint8_moe_sum_topk_shared_inv_v4` and `hint8_moe_sum_topk_shared_inv_dep_v4` map to the
//! single non-dep graph `nax_int8_moe_sum_topk_shared_inv_v4_bf16` (`encodeSumTopkSharedInv` takes
//! no dummy `DEP` buffer). In v1, `DEP` existed solely to enforce read-after-write ordering in
//! MLX's graph scheduler after in-place Stage-2 / shared-expert writes. Under Quicksilver's
//! explicit single-CommandBuffer encoder, the caller MUST issue `enc.memoryBarrierBuffers()`
//! between the preceding producers of `y_pairs`/`shared`/`gate` and `encodeSumTopkSharedInv`
//! whenever any of those buffers was written earlier in the same compute encoder.
//!
//! Refuses any `M == 0`, any `K_OUT != SUPPORTED_K_OUT` (`2048`, matching the compile-time
//! loader stride `kOut = 2048`), mismatched pair counts (`!= M * 8`), wrong dtypes,
//! non-contiguous layouts, or aliasing output buffers.

const std = @import("std");
const qs = @import("quicksilver");
const fusion = @import("quickgroup_fusion");
const fusion_gen = @import("turbonax_fusion_generated");
const graphs = @import("graphs.zig");
const dispatch = @import("dispatch.zig");

const op_contract = qs.op_contract;

pub const SIMD_WIDTH: u32 = 32;
pub const TG_THREADS: u32 = 256;
pub const TOPK: u32 = 8;
pub const VEC_ELEMS: u32 = 8;
/// Single-owner supported `K_OUT` re-exported from `graphs.SUPPORTED_K_OUT`.
pub const SUPPORTED_K_OUT: u32 = graphs.SUPPORTED_K_OUT;

fn ceilDiv(a: u32, b: u32) u32 {
    return (a + b - 1) / b;
}

fn bufSlot(comptime root: fusion.tree.Root, comptime name: []const u8) u32 {
    return comptime blk: {
        const abi = fusion.params.deriveRootAbiLayout(root, .metal);
        for (abi.buffers) |b| {
            if (std.mem.eql(u8, b.name, name)) break :blk b.index;
        }
        @compileError("missing buffer slot: " ++ name);
    };
}

fn paramsSlot(comptime root: fusion.tree.Root) u32 {
    return comptime fusion.params.deriveRootAbiLayout(root, .metal).params_buffer_index;
}

fn graphNameFromBundle(bundle: qs.KernelBundle) []const u8 {
    const fn_name: []const u8 = bundle.fn_name_z;
    const prefix = "qs_fus__";
    return if (std.mem.startsWith(u8, fn_name, prefix)) fn_name[prefix.len..] else fn_name;
}

pub const SumTopkSpec = struct {
    /// Contiguous row-order per-pair expert outputs `[M * 8, 2048]`, BF16.
    y_pairs: qs.Tensor,
    shared: qs.Tensor,
    gate: qs.Tensor,
    out: qs.Tensor,
};

pub const SumTopkArg = enum(u8) { y_pairs, shared, gate, out };

pub const SumTopkInvSpec = struct {
    y_pairs: qs.Tensor,
    /// Inverse permutation `[M * 8]`, U32, row-contiguous.
    inv_pair: qs.Tensor,
    shared: qs.Tensor,
    gate: qs.Tensor,
    out: qs.Tensor,
};

pub const SumTopkInvArg = enum(u8) { y_pairs, inv_pair, shared, gate, out };

pub const SumTopkDims = struct {
    m_tokens: u32,
    k_out: u32,
};

fn validateSumTopkDims(
    facts: *const op_contract.Facts(SumTopkArg),
    _: void,
) op_contract.Error!op_contract.Need(SumTopkArg, SumTopkDims) {
    const ypf = facts.get(.y_pairs) orelse return error.InvalidShape;
    const shf = facts.get(.shared) orelse return error.InvalidShape;
    const gtf = facts.get(.gate) orelse return error.InvalidShape;
    const of = facts.get(.out) orelse return error.InvalidShape;

    const m = try op_contract.checkedPosDimU32(shf.shape[0]);
    const k_out = try op_contract.checkedPosDimU32(shf.shape[1]);
    if (k_out != SUPPORTED_K_OUT) return error.InvalidShape;

    const pairs = std.math.mul(u32, m, TOPK) catch return error.InvalidShape;
    if (ypf.shape[0] != @as(i32, @intCast(pairs)) or ypf.shape[1] != shf.shape[1]) return error.InvalidShape;
    if (gtf.shape[0] != shf.shape[0]) return error.InvalidShape;
    if (gtf.ndim == 2 and gtf.shape[1] != 1) return error.InvalidShape;
    if (of.shape[0] != shf.shape[0] or of.shape[1] != shf.shape[1]) return error.InvalidShape;

    return .{
        .dims = .{ .m_tokens = m, .k_out = k_out },
        .elems = .init(.{
            .y_pairs = try op_contract.checkedMulU64(pairs, k_out),
            .shared = try op_contract.checkedMulU64(m, k_out),
            .gate = m,
            .out = try op_contract.checkedMulU64(m, k_out),
        }),
    };
}

fn validateSumTopkInvDims(
    facts: *const op_contract.Facts(SumTopkInvArg),
    _: void,
) op_contract.Error!op_contract.Need(SumTopkInvArg, SumTopkDims) {
    const ypf = facts.get(.y_pairs) orelse return error.InvalidShape;
    const ipf = facts.get(.inv_pair) orelse return error.InvalidShape;
    const shf = facts.get(.shared) orelse return error.InvalidShape;
    const gtf = facts.get(.gate) orelse return error.InvalidShape;
    const of = facts.get(.out) orelse return error.InvalidShape;

    const m = try op_contract.checkedPosDimU32(shf.shape[0]);
    const k_out = try op_contract.checkedPosDimU32(shf.shape[1]);
    if (k_out != SUPPORTED_K_OUT) return error.InvalidShape;

    const pairs = std.math.mul(u32, m, TOPK) catch return error.InvalidShape;
    if (ypf.shape[0] != @as(i32, @intCast(pairs)) or ypf.shape[1] != shf.shape[1]) return error.InvalidShape;
    if (ipf.shape[0] != @as(i32, @intCast(pairs))) return error.InvalidShape;
    if (gtf.shape[0] != shf.shape[0]) return error.InvalidShape;
    if (gtf.ndim == 2 and gtf.shape[1] != 1) return error.InvalidShape;
    if (of.shape[0] != shf.shape[0] or of.shape[1] != shf.shape[1]) return error.InvalidShape;

    return .{
        .dims = .{ .m_tokens = m, .k_out = k_out },
        .elems = .init(.{
            .y_pairs = try op_contract.checkedMulU64(pairs, k_out),
            .inv_pair = pairs,
            .shared = try op_contract.checkedMulU64(m, k_out),
            .gate = m,
            .out = try op_contract.checkedMulU64(m, k_out),
        }),
    };
}

/// Contract for `nax_int8_moe_sum_topk_shared_v4_bf16` (contiguous row-order `hint8_moe_sum_topk_shared_v4`).
pub const SUM_TOPK_CONTRACT: op_contract.OpContract(SumTopkArg, dispatch.Route, void, SumTopkDims) = .{
    .args = .init(.{
        .y_pairs = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .shared = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .gate = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.range(1, 2), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .out = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
    }),
    .kernels = .init(.{
        .metal = &.{fusion_gen.nax_int8_moe_sum_topk_shared_v4_bf16_metal_fn},
    }),
    .dims = validateSumTopkDims,
};

/// Contract for `nax_int8_moe_sum_topk_shared_v4_tg32_bf16` (32-thread TG variant for small-M `grid=(8, M, 1)` wave fill).
pub const SUM_TOPK_TG32_CONTRACT: op_contract.OpContract(SumTopkArg, dispatch.Route, void, SumTopkDims) = .{
    .args = .init(.{
        .y_pairs = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .shared = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .gate = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.range(1, 2), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .out = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
    }),
    .kernels = .init(.{
        .metal = &.{fusion_gen.nax_int8_moe_sum_topk_shared_v4_tg32_bf16_metal_fn},
    }),
    .dims = validateSumTopkDims,
};

pub const SUM_TOPK_TG32_BUNDLE: qs.KernelBundle = .{
    .fn_name_z = fusion_gen.nax_int8_moe_sum_topk_shared_v4_tg32_bf16_metal_fn,
    .msl_source = fusion_gen.nax_int8_moe_sum_topk_shared_v4_tg32_bf16_metal_msl,
    .math_mode = fusion_gen.nax_int8_moe_sum_topk_shared_v4_tg32_bf16_metal_math_mode,
};

pub const SUM_TOPK_BUNDLE: qs.KernelBundle = .{
    .fn_name_z = fusion_gen.nax_int8_moe_sum_topk_shared_v4_bf16_metal_fn,
    .msl_source = fusion_gen.nax_int8_moe_sum_topk_shared_v4_bf16_metal_msl,
    .math_mode = fusion_gen.nax_int8_moe_sum_topk_shared_v4_bf16_metal_math_mode,
};

/// Encode contiguous row-order `hint8_moe_sum_topk_shared_v4` with a caller-prewarmed PSO.
pub fn encodeSumTopkSharedWithPso(
    enc: *qs.Encoder,
    pso: qs.Pipeline,
    spec: SumTopkSpec,
) dispatch.DispatchError!dispatch.DispatchResult {
    const facts: op_contract.Facts(SumTopkArg) = .init(.{
        .y_pairs = spec.y_pairs.facts(),
        .shared = spec.shared.facts(),
        .gate = spec.gate.facts(),
        .out = spec.out.facts(),
    });
    const v = try op_contract.validate(&SUM_TOPK_CONTRACT, .metal, &facts, {});
    if (pso.kernel_id != op_contract.kernelId(SUM_TOPK_BUNDLE.fn_name_z)) return error.UnvalidatedDispatch;
    const metrics: dispatch.PsoMetrics = .{
        .max_total_threads_per_threadgroup = pso.max_tg_threads,
        .thread_execution_width = pso.simd_width,
        .static_tg_memory_bytes = 0,
    };
    if (metrics.thread_execution_width != SIMD_WIDTH) return error.OccupancyFloorFailed;
    if (metrics.max_total_threads_per_threadgroup < TG_THREADS) return error.OccupancyFloorFailed;

    const root = graphs.graph_nax_int8_moe_sum_topk_shared_v4_bf16.single;
    const p: graphs.SumTopkParams = .{ .m_tokens = v.dims.m_tokens };
    const grid: [3]u32 = .{ ceilDiv(v.dims.k_out / VEC_ELEMS, TG_THREADS), v.dims.m_tokens, 1 };
    const tg: [3]u32 = .{ SIMD_WIDTH, TG_THREADS / SIMD_WIDTH, 1 };

    try enc.bindPipeline(v.ticket(), pso);
    try enc.setTensorReadOnly(spec.y_pairs, comptime bufSlot(root, "y_pairs"));
    try enc.setTensorReadOnly(spec.shared, comptime bufSlot(root, "shared"));
    try enc.setTensorReadOnly(spec.gate, comptime bufSlot(root, "gate"));
    try enc.setTensor(spec.out, comptime bufSlot(root, "out"));
    try enc.setValue(graphs.SumTopkParams, &p, comptime paramsSlot(root));
    try enc.launchThreadgroups(v.ticket(), grid, tg);
    return .{ .graph_name = graphNameFromBundle(SUM_TOPK_BUNDLE), .grid = grid, .tg = tg, .metrics = metrics };
}

/// Encode contiguous row-order `hint8_moe_sum_topk_shared_v4`.
/// Ordering contract: callers MUST issue `enc.memoryBarrierBuffers()` before this call whenever
/// `y_pairs`, `shared`, or `gate` was written earlier in the same compute encoder.
pub fn encodeSumTopkShared(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: SumTopkSpec,
) dispatch.DispatchError!dispatch.DispatchResult {
    if (dev.vt.kind != .metal) return error.UnsupportedOperation;
    const pso = try cache.getOrCompileBundle(dev, SUM_TOPK_BUNDLE);
    return encodeSumTopkSharedWithPso(enc, pso, spec);
}

/// Encode contiguous row-order `hint8_moe_sum_topk_shared_v4_tg32` (`tg=(32,1,1)`, `grid=(8, M, 1)` for `K=2048`)
/// with a caller-prewarmed PSO, eliminating 80-core wave starvation at `M=4..16` (0-ULP bit-exact to `TG=256`).
pub fn encodeSumTopkSharedTg32WithPso(
    enc: *qs.Encoder,
    pso: qs.Pipeline,
    spec: SumTopkSpec,
) dispatch.DispatchError!dispatch.DispatchResult {
    const facts: op_contract.Facts(SumTopkArg) = .init(.{
        .y_pairs = spec.y_pairs.facts(),
        .shared = spec.shared.facts(),
        .gate = spec.gate.facts(),
        .out = spec.out.facts(),
    });
    const v = try op_contract.validate(&SUM_TOPK_TG32_CONTRACT, .metal, &facts, {});
    if (pso.kernel_id != op_contract.kernelId(SUM_TOPK_TG32_BUNDLE.fn_name_z)) return error.UnvalidatedDispatch;
    const metrics: dispatch.PsoMetrics = .{
        .max_total_threads_per_threadgroup = pso.max_tg_threads,
        .thread_execution_width = pso.simd_width,
        .static_tg_memory_bytes = 0,
    };
    if (metrics.thread_execution_width != SIMD_WIDTH) return error.OccupancyFloorFailed;
    if (metrics.max_total_threads_per_threadgroup < SIMD_WIDTH) return error.OccupancyFloorFailed;

    const root = graphs.graph_nax_int8_moe_sum_topk_shared_v4_tg32_bf16.single;
    const p: graphs.SumTopkParams = .{ .m_tokens = v.dims.m_tokens };
    const grid: [3]u32 = .{ ceilDiv(v.dims.k_out / VEC_ELEMS, SIMD_WIDTH), v.dims.m_tokens, 1 };
    const tg: [3]u32 = .{ SIMD_WIDTH, 1, 1 };

    try enc.bindPipeline(v.ticket(), pso);
    try enc.setTensorReadOnly(spec.y_pairs, comptime bufSlot(root, "y_pairs"));
    try enc.setTensorReadOnly(spec.shared, comptime bufSlot(root, "shared"));
    try enc.setTensorReadOnly(spec.gate, comptime bufSlot(root, "gate"));
    try enc.setTensor(spec.out, comptime bufSlot(root, "out"));
    try enc.setValue(graphs.SumTopkParams, &p, comptime paramsSlot(root));
    try enc.launchThreadgroups(v.ticket(), grid, tg);
    return .{ .graph_name = graphNameFromBundle(SUM_TOPK_TG32_BUNDLE), .grid = grid, .tg = tg, .metrics = metrics };
}

pub fn encodeSumTopkSharedTg32(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: SumTopkSpec,
) dispatch.DispatchError!dispatch.DispatchResult {
    if (dev.vt.kind != .metal) return error.UnsupportedOperation;
    const pso = try cache.getOrCompileBundle(dev, SUM_TOPK_TG32_BUNDLE);
    return encodeSumTopkSharedTg32WithPso(enc, pso, spec);
}

/// Contract for `nax_int8_moe_sum_topk_shared_inv_v4_bf16` (covers both
/// `hint8_moe_sum_topk_shared_inv_v4` and `hint8_moe_sum_topk_shared_inv_dep_v4`).
/// Ordering contract: `encodeSumTopkSharedInv` takes no dummy `DEP` buffer; callers migrating from
/// `hint8_moe_sum_topk_shared_inv_dep_v4` (or any same-encoder producer) MUST issue
/// `enc.memoryBarrierBuffers()` before calling `encodeSumTopkSharedInv` whenever `y_pairs`,
/// `inv_pair`, `shared`, or `gate` was written earlier in the same compute encoder.
pub const SUM_TOPK_INV_CONTRACT: op_contract.OpContract(SumTopkInvArg, dispatch.Route, void, SumTopkDims) = .{
    .args = .init(.{
        .y_pairs = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .inv_pair = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(1), .dtypes = op_contract.DTypeSet.only(.uint32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .shared = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .gate = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.range(1, 2), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .out = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
    }),
    .kernels = .init(.{
        .metal = &.{fusion_gen.nax_int8_moe_sum_topk_shared_inv_v4_bf16_metal_fn},
    }),
    .dims = validateSumTopkInvDims,
};

/// Encode `inv_pair`-gathered `hint8_moe_sum_topk_shared_inv_v4` (also replaces `_inv_dep_v4`).
/// Ordering contract: takes no dummy `DEP` buffer; callers MUST issue `enc.memoryBarrierBuffers()`
/// before this call whenever `y_pairs`, `inv_pair`, `shared`, or `gate` was written earlier in
/// the same compute encoder.
pub fn encodeSumTopkSharedInv(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: SumTopkInvSpec,
) dispatch.DispatchError!dispatch.DispatchResult {
    if (dev.vt.kind != .metal) return error.UnsupportedOperation;
    const facts: op_contract.Facts(SumTopkInvArg) = .init(.{
        .y_pairs = spec.y_pairs.facts(),
        .inv_pair = spec.inv_pair.facts(),
        .shared = spec.shared.facts(),
        .gate = spec.gate.facts(),
        .out = spec.out.facts(),
    });
    const v = try op_contract.validate(&SUM_TOPK_INV_CONTRACT, .metal, &facts, {});
    const bundle: qs.KernelBundle = .{
        .fn_name_z = fusion_gen.nax_int8_moe_sum_topk_shared_inv_v4_bf16_metal_fn,
        .msl_source = fusion_gen.nax_int8_moe_sum_topk_shared_inv_v4_bf16_metal_msl,
        .math_mode = fusion_gen.nax_int8_moe_sum_topk_shared_inv_v4_bf16_metal_math_mode,
    };
    const pso = try cache.getOrCompileBundle(dev, bundle);
    const metrics: dispatch.PsoMetrics = .{
        .max_total_threads_per_threadgroup = pso.max_tg_threads,
        .thread_execution_width = pso.simd_width,
        .static_tg_memory_bytes = 0,
    };
    if (metrics.thread_execution_width != SIMD_WIDTH) return error.OccupancyFloorFailed;
    if (metrics.max_total_threads_per_threadgroup < TG_THREADS) return error.OccupancyFloorFailed;

    const root = graphs.graph_nax_int8_moe_sum_topk_shared_inv_v4_bf16.single;
    const p: graphs.SumTopkParams = .{ .m_tokens = v.dims.m_tokens };
    const grid: [3]u32 = .{ ceilDiv(v.dims.k_out / VEC_ELEMS, TG_THREADS), v.dims.m_tokens, 1 };
    const tg: [3]u32 = .{ SIMD_WIDTH, TG_THREADS / SIMD_WIDTH, 1 };

    try enc.bindPipeline(v.ticket(), pso);
    try enc.setTensorReadOnly(spec.y_pairs, comptime bufSlot(root, "y_pairs"));
    try enc.setTensorReadOnly(spec.inv_pair, comptime bufSlot(root, "inv_pair"));
    try enc.setTensorReadOnly(spec.shared, comptime bufSlot(root, "shared"));
    try enc.setTensorReadOnly(spec.gate, comptime bufSlot(root, "gate"));
    try enc.setTensor(spec.out, comptime bufSlot(root, "out"));
    try enc.setValue(graphs.SumTopkParams, &p, comptime paramsSlot(root));
    try enc.launchThreadgroups(v.ticket(), grid, tg);
    return .{ .graph_name = graphNameFromBundle(bundle), .grid = grid, .tg = tg, .metrics = metrics };
}

test "nax_int8/sum_topk_shared: comptime ABI slots and fail-closed shape/dtype contracts" {
    const r1 = graphs.graph_nax_int8_moe_sum_topk_shared_v4_bf16.single;
    try std.testing.expectEqual(@as(u32, 0), comptime bufSlot(r1, "y_pairs"));
    try std.testing.expectEqual(@as(u32, 1), comptime bufSlot(r1, "shared"));
    try std.testing.expectEqual(@as(u32, 2), comptime bufSlot(r1, "gate"));
    try std.testing.expectEqual(@as(u32, 3), comptime bufSlot(r1, "out"));
    try std.testing.expectEqual(@as(u32, 4), comptime paramsSlot(r1));
    {
        const f_ok: op_contract.Facts(SumTopkArg) = .init(.{
            .y_pairs = dispatch.makeFakeFacts(&.{ 32, 2048 }, .bfloat16, 1),
            .shared = dispatch.makeFakeFacts(&.{ 4, 2048 }, .bfloat16, 2),
            .gate = dispatch.makeFakeFacts(&.{4}, .bfloat16, 3),
            .out = dispatch.makeFakeFacts(&.{ 4, 2048 }, .bfloat16, 4),
        });
        const v1 = try op_contract.validate(&SUM_TOPK_CONTRACT, .metal, &f_ok, {});
        try std.testing.expectEqual(@as(u32, 4), v1.dims.m_tokens);

        const f_bad_pairs: op_contract.Facts(SumTopkArg) = .init(.{
            .y_pairs = dispatch.makeFakeFacts(&.{ 24, 2048 }, .bfloat16, 1),
            .shared = dispatch.makeFakeFacts(&.{ 4, 2048 }, .bfloat16, 2),
            .gate = dispatch.makeFakeFacts(&.{4}, .bfloat16, 3),
            .out = dispatch.makeFakeFacts(&.{ 4, 2048 }, .bfloat16, 4),
        });
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&SUM_TOPK_CONTRACT, .metal, &f_bad_pairs, {}));
    }

    const r2 = graphs.graph_nax_int8_moe_sum_topk_shared_inv_v4_bf16.single;
    try std.testing.expectEqual(@as(u32, 0), comptime bufSlot(r2, "y_pairs"));
    try std.testing.expectEqual(@as(u32, 1), comptime bufSlot(r2, "inv_pair"));
    try std.testing.expectEqual(@as(u32, 2), comptime bufSlot(r2, "shared"));
    try std.testing.expectEqual(@as(u32, 3), comptime bufSlot(r2, "gate"));
    try std.testing.expectEqual(@as(u32, 4), comptime bufSlot(r2, "out"));
    try std.testing.expectEqual(@as(u32, 5), comptime paramsSlot(r2));

    // Valid inv boundary checks.
    {
        const f_inv_ok: op_contract.Facts(SumTopkInvArg) = .init(.{
            .y_pairs = dispatch.makeFakeFacts(&.{ 256, 2048 }, .bfloat16, 1),
            .inv_pair = dispatch.makeFakeFacts(&.{256}, .uint32, 2),
            .shared = dispatch.makeFakeFacts(&.{ 32, 2048 }, .bfloat16, 3),
            .gate = dispatch.makeFakeFacts(&.{32}, .bfloat16, 4),
            .out = dispatch.makeFakeFacts(&.{ 32, 2048 }, .bfloat16, 5),
        });
        const vi = try op_contract.validate(&SUM_TOPK_INV_CONTRACT, .metal, &f_inv_ok, {});
        try std.testing.expectEqual(@as(u32, 32), vi.dims.m_tokens);
    }

    // Fail-closed: K_OUT != SUPPORTED_K_OUT, mismatched pairs, wrong dtype.
    {
        for ([_]usize{ 1024, 2050, 4096 }) |bad_k| {
            const f_bad_k: op_contract.Facts(SumTopkInvArg) = .init(.{
                .y_pairs = dispatch.makeFakeFacts(&.{ 32, bad_k }, .bfloat16, 1),
                .inv_pair = dispatch.makeFakeFacts(&.{32}, .uint32, 2),
                .shared = dispatch.makeFakeFacts(&.{ 4, bad_k }, .bfloat16, 3),
                .gate = dispatch.makeFakeFacts(&.{4}, .bfloat16, 4),
                .out = dispatch.makeFakeFacts(&.{ 4, bad_k }, .bfloat16, 5),
            });
            try std.testing.expectError(error.InvalidShape, op_contract.validate(&SUM_TOPK_INV_CONTRACT, .metal, &f_bad_k, {}));
        }

        const f_bad_pairs: op_contract.Facts(SumTopkInvArg) = .init(.{
            .y_pairs = dispatch.makeFakeFacts(&.{ 16, 2048 }, .bfloat16, 1),
            .inv_pair = dispatch.makeFakeFacts(&.{16}, .uint32, 2),
            .shared = dispatch.makeFakeFacts(&.{ 4, 2048 }, .bfloat16, 3),
            .gate = dispatch.makeFakeFacts(&.{4}, .bfloat16, 4),
            .out = dispatch.makeFakeFacts(&.{ 4, 2048 }, .bfloat16, 5),
        });
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&SUM_TOPK_INV_CONTRACT, .metal, &f_bad_pairs, {}));

        const f_bad_dt: op_contract.Facts(SumTopkInvArg) = .init(.{
            .y_pairs = dispatch.makeFakeFacts(&.{ 32, 2048 }, .bfloat16, 1),
            .inv_pair = dispatch.makeFakeFacts(&.{32}, .int32, 2),
            .shared = dispatch.makeFakeFacts(&.{ 4, 2048 }, .bfloat16, 3),
            .gate = dispatch.makeFakeFacts(&.{4}, .bfloat16, 4),
            .out = dispatch.makeFakeFacts(&.{ 4, 2048 }, .bfloat16, 5),
        });
        try std.testing.expectError(error.InvalidDType, op_contract.validate(&SUM_TOPK_INV_CONTRACT, .metal, &f_bad_dt, {}));
    }
}
