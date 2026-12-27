// SPDX-License-Identifier: Apache-2.0
//! Fail-closed runtime contract and dispatcher for `DenseInt8NarrowFusedCore` (2 graphs:
//! `MAX_M=8` [12,288 B SMEM] & `MAX_M=16` [17,664 B SMEM], `bf16 -> bf16`).
//! Kept separate from `f4_ext_dispatch.zig` because these 2 graphs have no function constants
//! and bind standard compiled bundles (keeps FC-pipeline audit clean across all `groups/`).

const std = @import("std");
const qs = @import("quicksilver");
const fusion_gen = @import("turbonax_fusion_generated");
const ext_rules = @import("dense_rf_rules").ext;
const f4_graphs = @import("f4_ext_graphs.zig");
const common = @import("common.zig");

const op_contract = qs.op_contract;
const SIMD_WIDTH: u32 = 32;

fn makeBundle(comptime prefix: []const u8) qs.KernelBundle {
    return .{
        .fn_name_z = @field(fusion_gen, prefix ++ "_metal_fn"),
        .msl_source = @field(fusion_gen, prefix ++ "_metal_msl"),
        .math_mode = @field(fusion_gen, prefix ++ "_metal_math_mode"),
    };
}

pub const NARROW_FUSED_M8_BUNDLE = makeBundle("dense_narrow_fused_m8_bf16_bf16");
pub const NARROW_FUSED_M16_BUNDLE = makeBundle("dense_narrow_fused_m16_bf16_bf16");

const NARROW_FUSED_KERNELS = [_][:0]const u8{
    NARROW_FUSED_M8_BUNDLE.fn_name_z,
    NARROW_FUSED_M16_BUNDLE.fn_name_z,
};

pub const NarrowFusedArg = enum { x, wq, ws, y };

pub const NarrowFusedDims = struct {
    m: u32,
    n: u32,
    k: u32,
    use_m8: bool,
};

pub const NarrowFusedSpec = struct {
    x: qs.Tensor,
    wq: qs.Tensor,
    ws: qs.Tensor,
    y: qs.Tensor,
};

fn ocToRefusalDType(dt: op_contract.DType) ext_rules.refusal.DType {
    return switch (dt) {
        .bfloat16 => .bfloat16,
        .float16 => .float16,
        .float32 => .float32,
        .int8 => .int8,
        .int32 => .int32,
        .uint32 => .uint32,
        else => .other,
    };
}

fn validateNarrowFused(
    facts: *const op_contract.Facts(NarrowFusedArg),
    _: void,
) op_contract.Error!op_contract.Need(NarrowFusedArg, NarrowFusedDims) {
    const xf = facts.get(.x) orelse return error.InvalidShape;
    const wqf = facts.get(.wq) orelse return error.InvalidShape;
    const wsf = facts.get(.ws) orelse return error.InvalidShape;
    const yf = facts.get(.y) orelse return error.InvalidShape;

    if (ext_rules.refusal.refusalGemmI8NarrowFused(
        .{ .shape = xf.shape[0..xf.ndim], .dtype = ocToRefusalDType(xf.dtype) },
        .{ .shape = wqf.shape[0..wqf.ndim], .dtype = ocToRefusalDType(wqf.dtype) },
        .{ .shape = wsf.shape[0..wsf.ndim], .dtype = ocToRefusalDType(wsf.dtype) },
        ocToRefusalDType(yf.dtype),
    ) != null) return error.InvalidShape;

    const m: u32 = @intCast(xf.shape[0]);
    const k: u32 = @intCast(xf.shape[1]);
    const n: u32 = @intCast(wqf.shape[0]);
    if (yf.shape[0] != xf.shape[0] or yf.shape[1] != wqf.shape[0]) return error.InvalidShape;

    if (!op_contract.isByteOffsetAligned(xf, 2) or
        !op_contract.isByteOffsetAligned(wsf, 4) or
        !op_contract.isByteOffsetAligned(yf, 2))
    {
        return error.InvalidShape;
    }

    return .{
        .dims = .{ .m = m, .n = n, .k = k, .use_m8 = (m <= 8) },
        .elems = .init(.{
            .x = try op_contract.checkedMulU64(m, k),
            .wq = try op_contract.checkedMulU64(n, k),
            .ws = n,
            .y = try op_contract.checkedMulU64(m, n),
        }),
    };
}

pub const NARROW_FUSED_CONTRACT: op_contract.OpContract(NarrowFusedArg, common.Route, void, NarrowFusedDims) = .{
    .args = .init(.{
        .x = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .wq = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.int8), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .ws = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(1), .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .y = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
    }),
    .index = .init(.{ .metal = .{ .width = .i64, .counts = .elements } }),
    .kernels = .init(.{ .metal = &NARROW_FUSED_KERNELS }),
    .dims = validateNarrowFused,
};

pub fn encodeNarrowFusedWithPso(enc: *qs.Encoder, pso: qs.Pipeline, spec: NarrowFusedSpec) common.DispatchError!common.DispatchResult {
    const facts: op_contract.Facts(NarrowFusedArg) = .init(.{
        .x = spec.x.facts(),
        .wq = spec.wq.facts(),
        .ws = spec.ws.facts(),
        .y = spec.y.facts(),
    });
    const v = try op_contract.validate(&NARROW_FUSED_CONTRACT, .metal, &facts, {});
    const tg_threads: u32 = 4 * SIMD_WIDTH;
    const bundle = if (v.dims.use_m8) NARROW_FUSED_M8_BUNDLE else NARROW_FUSED_M16_BUNDLE;
    if (pso.kernel_id != op_contract.kernelId(bundle.fn_name_z)) return error.UnvalidatedDispatch;
    if (pso.simd_width != SIMD_WIDTH or pso.max_tg_threads < tg_threads) return error.OccupancyFloorFailed;

    const grid: [3]u32 = .{ v.dims.n / 64, 1, 1 };
    const tg: [3]u32 = .{ tg_threads, 1, 1 };
    const p: f4_graphs.MnkParams = .{ .m_rows = v.dims.m, .n_cols = v.dims.n, .k_dim = v.dims.k };
    const root = f4_graphs.g_nfused_m8_bf16_bf16.single;

    try enc.bindPipeline(v.ticket(), pso);
    try enc.setTensorReadOnly(spec.x, comptime common.bufSlot(root, "x"));
    try enc.setTensorReadOnly(spec.wq, comptime common.bufSlot(root, "wq"));
    try enc.setTensorReadOnly(spec.ws, comptime common.bufSlot(root, "ws"));
    try enc.setTensor(spec.y, comptime common.bufSlot(root, "y"));
    try enc.setValue(f4_graphs.MnkParams, &p, comptime common.paramsSlot(root));
    try enc.launchThreadgroups(v.ticket(), grid, tg);
    return .{
        .graph_name = common.graphNameFromBundle(bundle),
        .grid = grid,
        .tg = tg,
        .metrics = .{
            .max_total_threads_per_threadgroup = pso.max_tg_threads,
            .thread_execution_width = pso.simd_width,
            .static_tg_memory_bytes = if (v.dims.use_m8) 12288 else 17664,
        },
    };
}

pub fn encodeNarrowFused(dev: qs.Device, cache: *qs.PipelineCache, enc: *qs.Encoder, spec: NarrowFusedSpec) common.DispatchError!common.DispatchResult {
    if (dev.vt.kind != .metal) return error.UnsupportedOperation;
    const facts: op_contract.Facts(NarrowFusedArg) = .init(.{
        .x = spec.x.facts(),
        .wq = spec.wq.facts(),
        .ws = spec.ws.facts(),
        .y = spec.y.facts(),
    });
    const v = try op_contract.validate(&NARROW_FUSED_CONTRACT, .metal, &facts, {});
    const bundle = if (v.dims.use_m8) NARROW_FUSED_M8_BUNDLE else NARROW_FUSED_M16_BUNDLE;
    const pso = try cache.getOrCompileBundle(dev, bundle);
    return encodeNarrowFusedWithPso(enc, pso, spec);
}
