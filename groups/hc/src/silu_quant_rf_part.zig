// SPDX-License-Identifier: Apache-2.0
//! Fail-closed Quicksilver CBC runtime dispatch for `tnx_hc_silu_quant_rf_part[_inj]_f16`
//! (`HcSiluQuantRfPartCore`, `HC_MODE == 5`, covering served row L130 plus `no_inj` variant).
//!
//! ## Ordering contract
//! Runs on a caller-owned single-CommandBuffer `qs.Encoder`. Caller MUST issue
//! `enc.memoryBarrierBuffers()` before calling `encodeHcSiluQuantRfPart` whenever `down_part`
//! or `inj_part` was written earlier in the same compute encoder (e.g. by `encodeHcPrefillDown`),
//! and again before `encodeHcUpMixPrefillFromH` reads `act_q` / `act_s`.

const std = @import("std");
const qs = @import("quicksilver");
const fusion = @import("quickgroup_fusion");
const fusion_gen = @import("turbonax_fusion_generated");
const graphs = @import("graphs.zig");
const common = @import("common.zig");

const op_contract = qs.op_contract;

pub const SIMD_WIDTH: u32 = 32;
pub const TG_THREADS: u32 = 128;
pub const SUPPORTED_HC: u32 = graphs.SUPPORTED_HC; // 4
pub const SUPPORTED_N_DOWN: u32 = graphs.SUPPORTED_N_DOWN; // 256

pub const HcSiluQuantRfPartSpec = struct {
    /// FP16 Split-K down projection partials `[sk_cnt, M, 256]`, F16, row-contiguous.
    down_part: qs.Tensor,
    /// Optional Split-K inject partials `[sk_cnt, M, 4]`, F32, row-contiguous.
    inj_part: ?qs.Tensor = null,
    /// Quantized INT8-RF activations `[M, 256]`, I8, row-contiguous, non-aliasing.
    act_q: qs.Tensor,
    /// Row-wise F32 scales `[M]`, F32, row-contiguous, non-aliasing.
    act_s: qs.Tensor,
    /// Optional reduced branch inject weights `[1, M, 4, 1]` or `[M, 4]`, BF16, required iff `inj_part != null`.
    inj: ?qs.Tensor = null,
};

pub const HcSiluQuantArg = enum(u8) { down_part, inj_part, act_q, act_s, inj };

pub const HcSiluQuantDims = struct {
    m_rows: u32,
    sk_cnt: u32,
    with_inj: bool,
};

fn validateHcSiluQuantDims(
    facts: *const op_contract.Facts(HcSiluQuantArg),
    _: void,
) op_contract.Error!op_contract.Need(HcSiluQuantArg, HcSiluQuantDims) {
    const dpf = facts.get(.down_part) orelse return error.InvalidShape;
    const aqf = facts.get(.act_q) orelse return error.InvalidShape;
    const asf = facts.get(.act_s) orelse return error.InvalidShape;

    const sk = try op_contract.checkedPosDimU32(dpf.shape[0]);
    if (sk != graphs.SUPPORTED_PREFILL_SPLIT_K) return error.InvalidShape;
    const m = try op_contract.checkedPosDimU32(dpf.shape[1]);
    if (dpf.shape[2] != SUPPORTED_N_DOWN) return error.InvalidShape;
    if (!op_contract.isByteOffsetAligned(dpf, 16) or !op_contract.isByteOffsetAligned(aqf, 8)) return error.InvalidShape;
    const m_i: i32 = @intCast(m);

    if (aqf.shape[0] != m_i or aqf.shape[1] != SUPPORTED_N_DOWN) return error.InvalidShape;
    if (asf.shape[0] != m_i) return error.InvalidShape;

    const has_ip = facts.get(.inj_part) != null;
    const has_ij = facts.get(.inj) != null;
    if (has_ip != has_ij) return error.InvalidShape;
    if (has_ip) {
        const ipf = facts.get(.inj_part).?;
        if (ipf.shape[0] != @as(i32, @intCast(sk)) or ipf.shape[1] != m_i or ipf.shape[2] != SUPPORTED_HC) return error.InvalidShape;
        const ijf = facts.get(.inj).?;
        if (ijf.ndim == 2) {
            if (ijf.shape[0] != m_i or ijf.shape[1] != SUPPORTED_HC) return error.InvalidShape;
        } else if (ijf.ndim == 3) {
            if (ijf.shape[0] != 1 or ijf.shape[1] != m_i or ijf.shape[2] != SUPPORTED_HC) return error.InvalidShape;
        } else if (ijf.ndim == 4) {
            if (ijf.shape[0] != 1 or ijf.shape[1] != m_i or ijf.shape[2] != SUPPORTED_HC or ijf.shape[3] != 1) return error.InvalidShape;
        } else return error.InvalidShape;
    }

    return .{
        .dims = .{ .m_rows = m, .sk_cnt = sk, .with_inj = has_ip },
        .elems = .init(.{
            .down_part = try op_contract.checkedMulU64(try op_contract.checkedMulU64(sk, m), SUPPORTED_N_DOWN),
            .inj_part = if (has_ip) try op_contract.checkedMulU64(try op_contract.checkedMulU64(sk, m), SUPPORTED_HC) else 0,
            .act_q = try op_contract.checkedMulU64(m, SUPPORTED_N_DOWN),
            .act_s = m,
            .inj = if (has_ip) try op_contract.checkedMulU64(m, SUPPORTED_HC) else 0,
        }),
    };
}

fn roArg(rank: op_contract.Rank, dt: op_contract.DType, req: bool) op_contract.ArgContract(common.Route) {
    return .{ .role = .buffer_ro, .required = req, .rank = rank, .dtypes = op_contract.DTypeSet.only(dt), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null };
}

fn woArg(rank: op_contract.Rank, dt: op_contract.DType, req: bool) op_contract.ArgContract(common.Route) {
    return .{ .role = .buffer_wo, .required = req, .rank = rank, .dtypes = op_contract.DTypeSet.only(dt), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null };
}

pub const HC_SILU_QUANT_RF_PART_CONTRACT: op_contract.OpContract(HcSiluQuantArg, common.Route, void, HcSiluQuantDims) = .{
    .args = .init(.{
        .down_part = roArg(op_contract.Rank.exact(3), .float16, true),
        .inj_part = roArg(op_contract.Rank.exact(3), .float32, false),
        .act_q = woArg(op_contract.Rank.exact(2), .int8, true),
        .act_s = woArg(op_contract.Rank.exact(1), .float32, true),
        .inj = woArg(op_contract.Rank.range(2, 4), .bfloat16, false),
    }),
    .kernels = .init(.{
        .metal = &.{
            fusion_gen.hc_silu_quant_rf_part_inj_f16_metal_fn,
            fusion_gen.hc_silu_quant_rf_part_f16_metal_fn,
        },
    }),
    .dims = validateHcSiluQuantDims,
};

fn bundleFor(with_inj: bool) qs.KernelBundle {
    return if (with_inj) .{
        .fn_name_z = fusion_gen.hc_silu_quant_rf_part_inj_f16_metal_fn,
        .msl_source = fusion_gen.hc_silu_quant_rf_part_inj_f16_metal_msl,
        .math_mode = fusion_gen.hc_silu_quant_rf_part_inj_f16_metal_math_mode,
    } else .{
        .fn_name_z = fusion_gen.hc_silu_quant_rf_part_f16_metal_fn,
        .msl_source = fusion_gen.hc_silu_quant_rf_part_f16_metal_msl,
        .math_mode = fusion_gen.hc_silu_quant_rf_part_f16_metal_math_mode,
    };
}

pub fn buildHcSiluQuantRfPartFnConstants(sk_cnt: u32) qs.Error!qs.FnConstants {
    comptime {
        for ([_]fusion.tree.Root{
            graphs.graph_hc_silu_quant_rf_part_f16.single,
            graphs.graph_hc_silu_quant_rf_part_inj_f16.single,
        }) |r| {
            if (fusion.params.fnConstSlot(r, "sk_cnt") != 0) {
                @compileError("HcSiluQuantRfPartCore fn_const_params slot mismatch");
            }
        }
    }
    var fc: qs.FnConstants = .{};
    try fusion.params.putFnConst(graphs.graph_hc_silu_quant_rf_part_f16.single, "sk_cnt", &fc, sk_cnt);
    return fc;
}

/// Pre-compiles and caches the `sk_cnt`-specialized `HcSiluQuantRfPartCore` pipeline.
pub fn prewarmHcSiluQuantRfPartFc(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    with_inj: bool,
    sk_cnt: u32,
) common.DispatchError!qs.Pipeline {
    if (dev.vt.kind != .metal) return error.UnsupportedOperation;
    if (sk_cnt == 0) return error.InvalidShape;
    const bundle = bundleFor(with_inj);
    const fc = try buildHcSiluQuantRfPartFnConstants(sk_cnt);
    const pso = try cache.getOrCompileBundleFc(dev, bundle, &fc);
    if (pso.simd_width != SIMD_WIDTH or pso.max_tg_threads < TG_THREADS) return error.OccupancyFloorFailed;
    return pso;
}

fn encodeHcSiluQuantRfPartImpl(
    comptime require_fc: bool,
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: HcSiluQuantRfPartSpec,
) common.DispatchError!common.DispatchResult {
    if (dev.vt.kind != .metal) return error.UnsupportedOperation;
    const facts: op_contract.Facts(HcSiluQuantArg) = .init(.{
        .down_part = spec.down_part.facts(),
        .inj_part = if (spec.inj_part) |t| t.facts() else null,
        .act_q = spec.act_q.facts(),
        .act_s = spec.act_s.facts(),
        .inj = if (spec.inj) |t| t.facts() else null,
    });
    const v = try op_contract.validate(&HC_SILU_QUANT_RF_PART_CONTRACT, .metal, &facts, {});
    const d = v.dims;
    const bundle = bundleFor(d.with_inj);
    const p: graphs.HcSiluQuantRfPartParams = .{ .m_rows = d.m_rows, .sk_cnt = d.sk_cnt };
    const grid: [3]u32 = .{ common.ceilDiv(d.m_rows, 4), 1, 1 };
    const tg: [3]u32 = .{ TG_THREADS, 1, 1 };

    const pso = if (d.with_inj) blk: {
        const root = graphs.graph_hc_silu_quant_rf_part_inj_f16.single;
        const pso_sel = if (comptime require_fc) fc_blk: {
            const fc = try buildHcSiluQuantRfPartFnConstants(d.sk_cnt);
            break :fc_blk try fusion.params.requireAndBindSpecialized(root, dev, cache, enc, v.ticket(), bundle, &fc, &p);
        } else rt_blk: {
            const pso_rt = try cache.getOrCompileBundle(dev, bundle);
            try enc.bindPipeline(v.ticket(), pso_rt);
            try enc.setBytes(&p, @sizeOf(@TypeOf(p)), comptime common.paramsSlot(root));
            break :rt_blk pso_rt;
        };
        try enc.setTensorReadOnly(spec.down_part, comptime common.bufSlot(root, "down_part"));
        try enc.setTensorReadOnly(spec.inj_part.?, comptime common.bufSlot(root, "inj_part"));
        try enc.setTensor(spec.act_q, comptime common.bufSlot(root, "act_q"));
        try enc.setTensor(spec.act_s, comptime common.bufSlot(root, "act_s"));
        try enc.setTensor(spec.inj.?, comptime common.bufSlot(root, "inj"));
        break :blk pso_sel;
    } else blk: {
        const root = graphs.graph_hc_silu_quant_rf_part_f16.single;
        const pso_sel = if (comptime require_fc) fc_blk: {
            const fc = try buildHcSiluQuantRfPartFnConstants(d.sk_cnt);
            break :fc_blk try fusion.params.requireAndBindSpecialized(root, dev, cache, enc, v.ticket(), bundle, &fc, &p);
        } else rt_blk: {
            const pso_rt = try cache.getOrCompileBundle(dev, bundle);
            try enc.bindPipeline(v.ticket(), pso_rt);
            try enc.setBytes(&p, @sizeOf(@TypeOf(p)), comptime common.paramsSlot(root));
            break :rt_blk pso_rt;
        };
        try enc.setTensorReadOnly(spec.down_part, comptime common.bufSlot(root, "down_part"));
        try enc.setTensor(spec.act_q, comptime common.bufSlot(root, "act_q"));
        try enc.setTensor(spec.act_s, comptime common.bufSlot(root, "act_s"));
        break :blk pso_sel;
    };
    const metrics: common.PsoMetrics = .{
        .max_total_threads_per_threadgroup = pso.max_tg_threads,
        .thread_execution_width = pso.simd_width,
        .static_tg_memory_bytes = 0,
    };
    if (metrics.thread_execution_width != SIMD_WIDTH) return error.OccupancyFloorFailed;
    if (metrics.max_total_threads_per_threadgroup < TG_THREADS) return error.OccupancyFloorFailed;
    try enc.launchThreadgroups(v.ticket(), grid, tg);

    return .{
        .graph_name = common.graphNameFromBundle(bundle),
        .grid = grid,
        .tg = tg,
        .metrics = metrics,
    };
}

pub fn encodeHcSiluQuantRfPart(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: HcSiluQuantRfPartSpec,
) common.DispatchError!common.DispatchResult {
    return encodeHcSiluQuantRfPartImpl(false, dev, cache, enc, spec);
}

/// Encodes `sk_cnt`-specialized `HcSiluQuantRfPartCore` (`requireBundleFc` fail-closed).
pub fn encodeHcSiluQuantRfPartFc(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: HcSiluQuantRfPartSpec,
) common.DispatchError!common.DispatchResult {
    return encodeHcSiluQuantRfPartImpl(true, dev, cache, enc, spec);
}

test "hc silu_quant_rf_part contract: validates inj/no_inj and rejects sk mismatch" {
    const base: op_contract.Facts(HcSiluQuantArg) = .init(.{
        .down_part = common.makeFakeFacts(&.{ 4, 17786, 256 }, .float16, 1),
        .inj_part = common.makeFakeFacts(&.{ 4, 17786, 4 }, .float32, 2),
        .act_q = common.makeFakeFacts(&.{ 17786, 256 }, .int8, 3),
        .act_s = common.makeFakeFacts(&.{17786}, .float32, 4),
        .inj = common.makeFakeFacts(&.{ 1, 17786, 4, 1 }, .bfloat16, 5),
    });
    const ok = try op_contract.validate(&HC_SILU_QUANT_RF_PART_CONTRACT, .metal, &base, {});
    try std.testing.expectEqual(@as(u32, 17786), ok.dims.m_rows);
    try std.testing.expect(ok.dims.with_inj);

    var bad_sk = base;
    bad_sk.set(.inj_part, common.makeFakeFacts(&.{ 2, 17786, 4 }, .float32, 2));
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&HC_SILU_QUANT_RF_PART_CONTRACT, .metal, &bad_sk, {}));
}
