// SPDX-License-Identifier: Apache-2.0
//! Fail-closed Quicksilver CBC runtime dispatchers for the Package D legacy HC cores:
//!   - `encodeHcSmallMNormQuant` (`HC_MODE 21`, L280-L282)
//!   - `encodeHcSmallMDownSplitKF16` (`HC_MODE 22`, L268, L269, L307)
//!   - `encodeHcSmallMSiluQuantRfF16` (`HC_MODE 23`, L245, L283)
//!   - `encodeHcNormRotDown` (`HC_MODE 8`, L144, L196, L346, L749)
//!   - `encodeHcSiluRotUpMix2` (`HC_MODE 3`, L44, L61, L205, L225)

const std = @import("std");
const qs = @import("quicksilver");
const fusion_gen = @import("turbonax_fusion_generated");
const graphs = @import("graphs.zig");
const common = @import("common.zig");

const op_contract = qs.op_contract;

pub const HC: u32 = graphs.SUPPORTED_HC; // 4
pub const HIDDEN: u32 = graphs.SUPPORTED_HIDDEN; // 2048
pub const K_DIM: u32 = graphs.SUPPORTED_K; // 8192
pub const N_DOWN: u32 = graphs.SUPPORTED_N_DOWN; // 256
pub const NB_TOT: u32 = K_DIM / 256; // 32
pub const SIMD_WIDTH: u32 = 32;

fn roArg(rank: u8, dt: op_contract.DType, required: bool) op_contract.ArgContract(common.Route) {
    return .{
        .role = .buffer_ro,
        .required = required,
        .rank = op_contract.Rank.exact(rank),
        .dtypes = op_contract.DTypeSet.only(dt),
        .dtype_as = null,
        .layout = .init(.{ .metal = .row_contiguous }),
        .extent = .exact,
        .in_place_with = null,
    };
}

fn woArg(rank: u8, dt: op_contract.DType, required: bool) op_contract.ArgContract(common.Route) {
    return .{
        .role = .buffer_wo,
        .required = required,
        .rank = op_contract.Rank.exact(rank),
        .dtypes = op_contract.DTypeSet.only(dt),
        .dtype_as = null,
        .layout = .init(.{ .metal = .row_contiguous }),
        .extent = .exact,
        .in_place_with = null,
    };
}

// ── 1. Small-M Norm+Quant (`HC_MODE 21`) ──────────────────────────────────
pub const HcSmallMNormQuantSpec = struct {
    h_in: qs.Tensor,
    norm_w: qs.Tensor,
    inj_w: ?qs.Tensor = null,
    prev_out: ?qs.Tensor = null,
    prev_inj: ?qs.Tensor = null,
    h_next: ?qs.Tensor = null,
    inv_rms: qs.Tensor,
    xq: qs.Tensor,
    xs: qs.Tensor,
    inj_part: ?qs.Tensor = null,
};

pub const SmallMNormQuantArg = enum(u8) { h_in, norm_w, inj_w, prev_out, prev_inj, h_next, inv_rms, xq, xs, inj_part };
pub const SmallMNormQuantDims = struct { m_rows: u32, with_write: bool, with_inj: bool };

fn validateSmallMNormQuant(
    facts: *const op_contract.Facts(SmallMNormQuantArg),
    _: void,
) op_contract.Error!op_contract.Need(SmallMNormQuantArg, SmallMNormQuantDims) {
    const hif = facts.get(.h_in) orelse return error.InvalidShape;
    const nwf = facts.get(.norm_w) orelse return error.InvalidShape;
    const irf = facts.get(.inv_rms) orelse return error.InvalidShape;
    const xqf = facts.get(.xq) orelse return error.InvalidShape;
    const xsf = facts.get(.xs) orelse return error.InvalidShape;

    const m = try op_contract.checkedPosDimU32(hif.shape[0]);
    if (m > 1024) return error.InvalidShape;
    if (hif.shape[1] != HC or hif.shape[2] != HIDDEN) return error.InvalidShape;
    if (nwf.shape[0] != HC or nwf.shape[1] != HIDDEN) return error.InvalidShape;
    if (irf.shape[0] != m or irf.shape[1] != HC) return error.InvalidShape;
    if (xqf.shape[0] != m or xqf.shape[1] != K_DIM) return error.InvalidShape;
    if (xsf.shape[0] != NB_TOT or xsf.shape[1] != m) return error.InvalidShape;

    if (!op_contract.isByteOffsetAligned(hif, 16) or !op_contract.isByteOffsetAligned(nwf, 16) or
        !op_contract.isByteOffsetAligned(irf, 4) or !op_contract.isByteOffsetAligned(xqf, 8) or
        !op_contract.isByteOffsetAligned(xsf, 4)) return error.InvalidShape;

    const has_pout = facts.get(.prev_out) != null;
    const has_pinj = facts.get(.prev_inj) != null;
    const has_hnext = facts.get(.h_next) != null;
    if (has_pout != has_pinj or has_pout != has_hnext) return error.InvalidShape;
    if (has_pout) {
        const pof = facts.get(.prev_out).?;
        const pif = facts.get(.prev_inj).?;
        const hnf = facts.get(.h_next).?;
        if (pof.shape[0] != m or pof.shape[1] != HIDDEN) return error.InvalidShape;
        if (pif.shape[0] != m or pif.shape[1] != HC) return error.InvalidShape;
        if (hnf.shape[0] != m or hnf.shape[1] != HC or hnf.shape[2] != HIDDEN) return error.InvalidShape;
        if (!op_contract.isByteOffsetAligned(pof, 16) or !op_contract.isByteOffsetAligned(pif, 2) or
            !op_contract.isByteOffsetAligned(hnf, 16)) return error.InvalidShape;
    }

    const has_iw = facts.get(.inj_w) != null;
    const has_ip = facts.get(.inj_part) != null;
    if (has_iw != has_ip) return error.InvalidShape;
    if (has_iw) {
        const iwf = facts.get(.inj_w).?;
        const ipf = facts.get(.inj_part).?;
        if (iwf.shape[0] != K_DIM or iwf.shape[1] != HC) return error.InvalidShape;
        if (ipf.shape[0] != HC or ipf.shape[1] != m or ipf.shape[2] != HC) return error.InvalidShape;
        if (!op_contract.isByteOffsetAligned(iwf, 16) or !op_contract.isByteOffsetAligned(ipf, 4)) return error.InvalidShape;
    }
    const m64: u64 = m;
    return .{
        .dims = .{ .m_rows = m, .with_write = has_pout, .with_inj = has_iw },
        .elems = .init(.{
            .h_in = m64 * HC * HIDDEN,
            .norm_w = @as(u64, HC) * HIDDEN,
            .inj_w = if (has_iw) @as(u64, K_DIM) * HC else 0,
            .prev_out = if (has_pout) m64 * HIDDEN else 0,
            .prev_inj = if (has_pout) m64 * HC else 0,
            .h_next = if (has_pout) m64 * HC * HIDDEN else 0,
            .inv_rms = m64 * HC,
            .xq = m64 * K_DIM,
            .xs = m64 * NB_TOT,
            .inj_part = if (has_iw) @as(u64, HC) * m64 * HC else 0,
        }),
    };
}

pub const SMALLM_NORM_QUANT_CONTRACT: op_contract.OpContract(SmallMNormQuantArg, common.Route, void, SmallMNormQuantDims) = .{
    .args = .init(.{
        .h_in = roArg(3, .bfloat16, true),
        .norm_w = roArg(2, .bfloat16, true),
        .inj_w = roArg(2, .bfloat16, false),
        .prev_out = roArg(2, .bfloat16, false),
        .prev_inj = roArg(2, .bfloat16, false),
        .h_next = woArg(3, .bfloat16, false),
        .inv_rms = woArg(2, .float32, true),
        .xq = woArg(2, .int8, true),
        .xs = woArg(2, .float32, true),
        .inj_part = woArg(3, .float32, false),
    }),
    .kernels = .init(.{
        .metal = &.{
            fusion_gen.hc_smallm_norm_quant_bf16_metal_fn,
            fusion_gen.hc_smallm_norm_quant_inj_bf16_metal_fn,
            fusion_gen.hc_smallm_norm_quant_write_bf16_metal_fn,
            fusion_gen.hc_smallm_norm_quant_write_inj_bf16_metal_fn,
        },
    }),
    .dims = validateSmallMNormQuant,
};

fn bindSmallMNormQuant(
    comptime root: anytype,
    comptime with_write: bool,
    comptime with_inj: bool,
    bundle: qs.KernelBundle,
    dev: qs.Device,
    pipelines: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: HcSmallMNormQuantSpec,
    v: anytype,
) common.DispatchError!common.DispatchResult {
    const pso = try pipelines.getOrCompileBundle(dev, bundle);
    if (pso.simd_width != SIMD_WIDTH or pso.max_tg_threads < 256) return error.OccupancyFloorFailed;
    try enc.bindPipeline(v.ticket(), pso);
    try enc.setTensorReadOnly(spec.h_in, comptime common.bufSlot(root, "h_in"));
    try enc.setTensorReadOnly(spec.norm_w, comptime common.bufSlot(root, "norm_w"));
    if (with_inj) try enc.setTensorReadOnly(spec.inj_w.?, comptime common.bufSlot(root, "inj_w"));
    if (with_write) {
        try enc.setTensorReadOnly(spec.prev_out.?, comptime common.bufSlot(root, "prev_out"));
        try enc.setTensorReadOnly(spec.prev_inj.?, comptime common.bufSlot(root, "prev_inj"));
        try enc.setTensor(spec.h_next.?, comptime common.bufSlot(root, "h_next"));
    }
    try enc.setTensor(spec.inv_rms, comptime common.bufSlot(root, "inv_rms"));
    try enc.setTensor(spec.xq, comptime common.bufSlot(root, "xq"));
    try enc.setTensor(spec.xs, comptime common.bufSlot(root, "xs"));
    if (with_inj) try enc.setTensor(spec.inj_part.?, comptime common.bufSlot(root, "inj_part"));
    const p: graphs.HcSmallMNormQuantParams = .{ .m_rows = v.dims.m_rows };
    try enc.setValue(graphs.HcSmallMNormQuantParams, &p, comptime common.paramsSlot(root));
    const grid = [3]u32{ HC, v.dims.m_rows, 1 };
    const tg = [3]u32{ 256, 1, 1 };
    try enc.launchThreadgroups(v.ticket(), grid, tg);
    return .{
        .graph_name = common.graphNameFromBundle(bundle),
        .grid = grid,
        .tg = tg,
        .metrics = .{
            .max_total_threads_per_threadgroup = pso.max_tg_threads,
            .thread_execution_width = pso.simd_width,
            .static_tg_memory_bytes = if (with_inj) graphs.SMALLM_NORM_QUANT_INJ_SMEM_BYTES else graphs.SMALLM_NORM_QUANT_NOINJ_SMEM_BYTES,
        },
    };
}

pub fn encodeHcSmallMNormQuant(
    dev: qs.Device,
    pipelines: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: HcSmallMNormQuantSpec,
) common.DispatchError!common.DispatchResult {
    if (dev.vt.kind != .metal) return error.UnsupportedOperation;
    const facts = op_contract.Facts(SmallMNormQuantArg).init(.{
        .h_in = spec.h_in.facts(),
        .norm_w = spec.norm_w.facts(),
        .inj_w = if (spec.inj_w) |t| t.facts() else null,
        .prev_out = if (spec.prev_out) |t| t.facts() else null,
        .prev_inj = if (spec.prev_inj) |t| t.facts() else null,
        .h_next = if (spec.h_next) |t| t.facts() else null,
        .inv_rms = spec.inv_rms.facts(),
        .xq = spec.xq.facts(),
        .xs = spec.xs.facts(),
        .inj_part = if (spec.inj_part) |t| t.facts() else null,
    });
    const v = try op_contract.validate(&SMALLM_NORM_QUANT_CONTRACT, .metal, &facts, {});
    if (v.dims.with_write) {
        if (v.dims.with_inj) return bindSmallMNormQuant(graphs.graph_hc_smallm_norm_quant_write_inj_bf16.single, true, true, .{
            .fn_name_z = fusion_gen.hc_smallm_norm_quant_write_inj_bf16_metal_fn,
            .msl_source = fusion_gen.hc_smallm_norm_quant_write_inj_bf16_metal_msl,
            .math_mode = fusion_gen.hc_smallm_norm_quant_write_inj_bf16_metal_math_mode,
        }, dev, pipelines, enc, spec, v);
        return bindSmallMNormQuant(graphs.graph_hc_smallm_norm_quant_write_bf16.single, true, false, .{
            .fn_name_z = fusion_gen.hc_smallm_norm_quant_write_bf16_metal_fn,
            .msl_source = fusion_gen.hc_smallm_norm_quant_write_bf16_metal_msl,
            .math_mode = fusion_gen.hc_smallm_norm_quant_write_bf16_metal_math_mode,
        }, dev, pipelines, enc, spec, v);
    }
    if (v.dims.with_inj) return bindSmallMNormQuant(graphs.graph_hc_smallm_norm_quant_inj_bf16.single, false, true, .{
        .fn_name_z = fusion_gen.hc_smallm_norm_quant_inj_bf16_metal_fn,
        .msl_source = fusion_gen.hc_smallm_norm_quant_inj_bf16_metal_msl,
        .math_mode = fusion_gen.hc_smallm_norm_quant_inj_bf16_metal_math_mode,
    }, dev, pipelines, enc, spec, v);
    return bindSmallMNormQuant(graphs.graph_hc_smallm_norm_quant_bf16.single, false, false, .{
        .fn_name_z = fusion_gen.hc_smallm_norm_quant_bf16_metal_fn,
        .msl_source = fusion_gen.hc_smallm_norm_quant_bf16_metal_msl,
        .math_mode = fusion_gen.hc_smallm_norm_quant_bf16_metal_math_mode,
    }, dev, pipelines, enc, spec, v);
}

// ── 2. Small-M Down Split-K F16 (`HC_MODE 22`) ────────────────────────────
pub const HcSmallMDownSplitKF16Spec = struct {
    xq: qs.Tensor,
    xs: qs.Tensor,
    down_q: qs.Tensor,
    down_s: qs.Tensor,
    down_part: qs.Tensor,
    bm: u32 = 64,
};

pub const SmallMDownArg = enum(u8) { xq, xs, down_q, down_s, down_part };
pub const SmallMDownDims = struct { m_rows: u32, split_k: u32, bm: u32 };

pub const SmallMDownPolicy = struct {
    bm: u32,
    split_k: u32,
};

/// Single-owner small-M down-projection policy matching plugin `hcSmallMDownSplitK`
/// (`DOWN_BN=32`, `M192_SK4=4`, `PART_F16=1`).
pub fn smallMDownPolicy(m_rows: u32) SmallMDownPolicy {
    if (m_rows >= 192) return .{ .bm = 64, .split_k = 8 };
    if (m_rows <= 32) return .{ .bm = 32, .split_k = 16 };
    if (m_rows <= 64) return .{ .bm = 64, .split_k = 16 };
    return .{ .bm = 128, .split_k = 16 };
}

fn validateSmallMDown(
    facts: *const op_contract.Facts(SmallMDownArg),
    bm: u32,
) op_contract.Error!op_contract.Need(SmallMDownArg, SmallMDownDims) {
    if (bm != 32 and bm != 64 and bm != 128) return error.InvalidShape;
    const xqf = facts.get(.xq) orelse return error.InvalidShape;
    const xsf = facts.get(.xs) orelse return error.InvalidShape;
    const dqf = facts.get(.down_q) orelse return error.InvalidShape;
    const dsf = facts.get(.down_s) orelse return error.InvalidShape;
    const dpf = facts.get(.down_part) orelse return error.InvalidShape;
    const m = try op_contract.checkedPosDimU32(xqf.shape[0]);
    if (m > 1024) return error.InvalidShape;
    const sk = try op_contract.checkedPosDimU32(dpf.shape[0]);
    if (sk != 1 and sk != 4 and sk != 8 and sk != 16) return error.InvalidShape;
    if (xqf.shape[1] != K_DIM) return error.InvalidShape;
    if (xsf.shape[0] != NB_TOT or xsf.shape[1] != m) return error.InvalidShape;
    if (dqf.shape[0] != N_DOWN or dqf.shape[1] != K_DIM) return error.InvalidShape;
    if (dsf.shape[0] != NB_TOT or dsf.shape[1] != N_DOWN) return error.InvalidShape;
    if (dpf.shape[1] != m or dpf.shape[2] != N_DOWN) return error.InvalidShape;
    const xs_align: usize = if ((m & 3) == 0 and m >= bm) 16 else 4;
    if (!op_contract.isByteOffsetAligned(xqf, 16) or !op_contract.isByteOffsetAligned(xsf, xs_align) or
        !op_contract.isByteOffsetAligned(dqf, 16) or !op_contract.isByteOffsetAligned(dsf, 16) or
        !op_contract.isByteOffsetAligned(dpf, 16)) return error.InvalidShape;
    const m64: u64 = m;
    return .{
        .dims = .{ .m_rows = m, .split_k = sk, .bm = bm },
        .elems = .init(.{
            .xq = m64 * K_DIM,
            .xs = m64 * NB_TOT,
            .down_q = @as(u64, N_DOWN) * K_DIM,
            .down_s = @as(u64, NB_TOT) * N_DOWN,
            .down_part = @as(u64, sk) * m64 * N_DOWN,
        }),
    };
}

pub const SMALLM_DOWN_SPLITK_F16_CONTRACT: op_contract.OpContract(SmallMDownArg, common.Route, u32, SmallMDownDims) = .{
    .args = .init(.{
        .xq = roArg(2, .int8, true),
        .xs = roArg(2, .float32, true),
        .down_q = roArg(2, .int8, true),
        .down_s = roArg(2, .float32, true),
        .down_part = woArg(3, .float16, true),
    }),
    .kernels = .init(.{
        .metal = &.{
            fusion_gen.hc_smallm_down_splitk_f16_bm32_metal_fn,
            fusion_gen.hc_smallm_down_splitk_f16_bm64_metal_fn,
            fusion_gen.hc_smallm_down_splitk_f16_bm128_metal_fn,
            fusion_gen.hc_smallm_down_splitk_f16_bm32_sk16_metal_fn,
            fusion_gen.hc_smallm_down_splitk_f16_bm64_sk16_metal_fn,
            fusion_gen.hc_smallm_down_splitk_f16_bm128_sk16_metal_fn,
            fusion_gen.hc_smallm_down_splitk_f16_bm64_sk8_metal_fn,
        },
    }),
    .dims = validateSmallMDown,
};

fn bindSmallMDown(
    comptime root: anytype,
    comptime fixed_sk: bool,
    bundle: qs.KernelBundle,
    dev: qs.Device,
    pipelines: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: HcSmallMDownSplitKF16Spec,
    v: anytype,
) common.DispatchError!common.DispatchResult {
    const pso = try pipelines.getOrCompileBundle(dev, bundle);
    if (pso.simd_width != SIMD_WIDTH or pso.max_tg_threads < 128) return error.OccupancyFloorFailed;
    try enc.bindPipeline(v.ticket(), pso);
    try enc.setTensorReadOnly(spec.xq, comptime common.bufSlot(root, "xq"));
    try enc.setTensorReadOnly(spec.xs, comptime common.bufSlot(root, "xs"));
    try enc.setTensorReadOnly(spec.down_q, comptime common.bufSlot(root, "down_q"));
    try enc.setTensorReadOnly(spec.down_s, comptime common.bufSlot(root, "down_s"));
    try enc.setTensor(spec.down_part, comptime common.bufSlot(root, "down_part"));
    if (fixed_sk) {
        const p: graphs.HcSmallMDownSplitKFixedParams = .{ .m_rows = v.dims.m_rows };
        try enc.setValue(graphs.HcSmallMDownSplitKFixedParams, &p, comptime common.paramsSlot(root));
    } else {
        const p: graphs.HcSmallMDownSplitKParams = .{ .m_rows = v.dims.m_rows, .split_k = v.dims.split_k };
        try enc.setValue(graphs.HcSmallMDownSplitKParams, &p, comptime common.paramsSlot(root));
    }
    const grid = [3]u32{ N_DOWN / 32, common.ceilDiv(v.dims.m_rows, v.dims.bm), v.dims.split_k };
    const tg = [3]u32{ 128, 1, 1 };
    try enc.launchThreadgroups(v.ticket(), grid, tg);
    return .{
        .graph_name = common.graphNameFromBundle(bundle),
        .grid = grid,
        .tg = tg,
        .metrics = .{
            .max_total_threads_per_threadgroup = pso.max_tg_threads,
            .thread_execution_width = pso.simd_width,
            .static_tg_memory_bytes = switch (v.dims.bm) {
                32 => graphs.SMALLM_DOWN_BM32_SMEM_BYTES,
                64 => graphs.SMALLM_DOWN_BM64_SMEM_BYTES,
                128 => graphs.SMALLM_DOWN_BM128_SMEM_BYTES,
                else => unreachable,
            },
        },
    };
}

pub fn encodeHcSmallMDownSplitKF16(
    dev: qs.Device,
    pipelines: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: HcSmallMDownSplitKF16Spec,
) common.DispatchError!common.DispatchResult {
    if (dev.vt.kind != .metal or !dev.info.supportsNax()) return error.UnsupportedOperation;
    const facts = op_contract.Facts(SmallMDownArg).init(.{
        .xq = spec.xq.facts(),
        .xs = spec.xs.facts(),
        .down_q = spec.down_q.facts(),
        .down_s = spec.down_s.facts(),
        .down_part = spec.down_part.facts(),
    });
    const v = try op_contract.validate(&SMALLM_DOWN_SPLITK_F16_CONTRACT, .metal, &facts, spec.bm);
    if (v.dims.bm == 128) {
        if (v.dims.split_k == 16) {
            return bindSmallMDown(graphs.graph_hc_smallm_down_splitk_f16_bm128_sk16.single, true, .{
                .fn_name_z = fusion_gen.hc_smallm_down_splitk_f16_bm128_sk16_metal_fn,
                .msl_source = fusion_gen.hc_smallm_down_splitk_f16_bm128_sk16_metal_msl,
                .math_mode = fusion_gen.hc_smallm_down_splitk_f16_bm128_sk16_metal_math_mode,
            }, dev, pipelines, enc, spec, v);
        }
        return bindSmallMDown(graphs.graph_hc_smallm_down_splitk_f16_bm128.single, false, .{
            .fn_name_z = fusion_gen.hc_smallm_down_splitk_f16_bm128_metal_fn,
            .msl_source = fusion_gen.hc_smallm_down_splitk_f16_bm128_metal_msl,
            .math_mode = fusion_gen.hc_smallm_down_splitk_f16_bm128_metal_math_mode,
        }, dev, pipelines, enc, spec, v);
    }
    if (v.dims.bm == 32) {
        if (v.dims.split_k == 16) {
            return bindSmallMDown(graphs.graph_hc_smallm_down_splitk_f16_bm32_sk16.single, true, .{
                .fn_name_z = fusion_gen.hc_smallm_down_splitk_f16_bm32_sk16_metal_fn,
                .msl_source = fusion_gen.hc_smallm_down_splitk_f16_bm32_sk16_metal_msl,
                .math_mode = fusion_gen.hc_smallm_down_splitk_f16_bm32_sk16_metal_math_mode,
            }, dev, pipelines, enc, spec, v);
        }
        return bindSmallMDown(graphs.graph_hc_smallm_down_splitk_f16_bm32.single, false, .{
            .fn_name_z = fusion_gen.hc_smallm_down_splitk_f16_bm32_metal_fn,
            .msl_source = fusion_gen.hc_smallm_down_splitk_f16_bm32_metal_msl,
            .math_mode = fusion_gen.hc_smallm_down_splitk_f16_bm32_metal_math_mode,
        }, dev, pipelines, enc, spec, v);
    }
    if (v.dims.split_k == 16) {
        return bindSmallMDown(graphs.graph_hc_smallm_down_splitk_f16_bm64_sk16.single, true, .{
            .fn_name_z = fusion_gen.hc_smallm_down_splitk_f16_bm64_sk16_metal_fn,
            .msl_source = fusion_gen.hc_smallm_down_splitk_f16_bm64_sk16_metal_msl,
            .math_mode = fusion_gen.hc_smallm_down_splitk_f16_bm64_sk16_metal_math_mode,
        }, dev, pipelines, enc, spec, v);
    }
    if (v.dims.split_k == 8) {
        return bindSmallMDown(graphs.graph_hc_smallm_down_splitk_f16_bm64_sk8.single, true, .{
            .fn_name_z = fusion_gen.hc_smallm_down_splitk_f16_bm64_sk8_metal_fn,
            .msl_source = fusion_gen.hc_smallm_down_splitk_f16_bm64_sk8_metal_msl,
            .math_mode = fusion_gen.hc_smallm_down_splitk_f16_bm64_sk8_metal_math_mode,
        }, dev, pipelines, enc, spec, v);
    }
    return bindSmallMDown(graphs.graph_hc_smallm_down_splitk_f16_bm64.single, false, .{
        .fn_name_z = fusion_gen.hc_smallm_down_splitk_f16_bm64_metal_fn,
        .msl_source = fusion_gen.hc_smallm_down_splitk_f16_bm64_metal_msl,
        .math_mode = fusion_gen.hc_smallm_down_splitk_f16_bm64_metal_math_mode,
    }, dev, pipelines, enc, spec, v);
}

// ── 3. Small-M SiLU+Quant-RF F16 (`HC_MODE 23`) ───────────────────────────
pub const HcSmallMSiluQuantRfF16Spec = struct {
    down_part: qs.Tensor,
    inj_part: ?qs.Tensor = null,
    act_q: qs.Tensor,
    act_s: qs.Tensor,
    inj: ?qs.Tensor = null,
};

pub const SmallMSiluArg = enum(u8) { down_part, inj_part, act_q, act_s, inj };
pub const SmallMSiluDims = struct { m_rows: u32, sk_cnt: u32, with_inj: bool };

fn validateSmallMSilu(
    facts: *const op_contract.Facts(SmallMSiluArg),
    _: void,
) op_contract.Error!op_contract.Need(SmallMSiluArg, SmallMSiluDims) {
    const dpf = facts.get(.down_part) orelse return error.InvalidShape;
    const aqf = facts.get(.act_q) orelse return error.InvalidShape;
    const asf = facts.get(.act_s) orelse return error.InvalidShape;
    const sk = try op_contract.checkedPosDimU32(dpf.shape[0]);
    const m = try op_contract.checkedPosDimU32(dpf.shape[1]);
    if (m > 1024) return error.InvalidShape;
    if (dpf.shape[2] != N_DOWN) return error.InvalidShape;
    if (aqf.shape[0] != m or aqf.shape[1] != N_DOWN) return error.InvalidShape;
    if (asf.shape[0] != m) return error.InvalidShape;
    if (!op_contract.isByteOffsetAligned(dpf, 16) or !op_contract.isByteOffsetAligned(aqf, 8) or
        !op_contract.isByteOffsetAligned(asf, 4)) return error.InvalidShape;
    const has_ip = facts.get(.inj_part) != null;
    const has_inj = facts.get(.inj) != null;
    if (has_ip != has_inj) return error.InvalidShape;
    if (has_ip) {
        const ipf = facts.get(.inj_part).?;
        const inf = facts.get(.inj).?;
        if (ipf.shape[0] != HC or ipf.shape[1] != m or ipf.shape[2] != HC) return error.InvalidShape;
        if (inf.shape[0] != 1 or inf.shape[1] != m or inf.shape[2] != HC or inf.shape[3] != 1) return error.InvalidShape;
        if (!op_contract.isByteOffsetAligned(ipf, 4) or !op_contract.isByteOffsetAligned(inf, 2)) return error.InvalidShape;
    }
    const m64: u64 = m;
    return .{
        .dims = .{ .m_rows = m, .sk_cnt = sk, .with_inj = has_ip },
        .elems = .init(.{
            .down_part = @as(u64, sk) * m64 * N_DOWN,
            .inj_part = if (has_ip) @as(u64, HC) * m64 * HC else 0,
            .act_q = m64 * N_DOWN,
            .act_s = m64,
            .inj = if (has_ip) m64 * HC else 0,
        }),
    };
}

pub const SMALLM_SILU_QUANT_RF_F16_CONTRACT: op_contract.OpContract(SmallMSiluArg, common.Route, void, SmallMSiluDims) = .{
    .args = .init(.{
        .down_part = roArg(3, .float16, true),
        .inj_part = roArg(3, .float32, false),
        .act_q = woArg(2, .int8, true),
        .act_s = woArg(1, .float32, true),
        .inj = woArg(4, .bfloat16, false),
    }),
    .kernels = .init(.{
        .metal = &.{
            fusion_gen.hc_smallm_silu_quant_rf_f16_metal_fn,
            fusion_gen.hc_smallm_silu_quant_rf_sk16_f16_metal_fn,
            fusion_gen.hc_smallm_silu_quant_rf_inj_f16_metal_fn,
        },
    }),
    .dims = validateSmallMSilu,
};

fn bindSmallMSilu(
    comptime root: anytype,
    comptime with_inj: bool,
    comptime fixed_sk: bool,
    bundle: qs.KernelBundle,
    dev: qs.Device,
    pipelines: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: HcSmallMSiluQuantRfF16Spec,
    v: anytype,
) common.DispatchError!common.DispatchResult {
    const pso = try pipelines.getOrCompileBundle(dev, bundle);
    if (pso.simd_width != SIMD_WIDTH or pso.max_tg_threads < 32) return error.OccupancyFloorFailed;
    try enc.bindPipeline(v.ticket(), pso);
    try enc.setTensorReadOnly(spec.down_part, comptime common.bufSlot(root, "down_part"));
    if (with_inj) try enc.setTensorReadOnly(spec.inj_part.?, comptime common.bufSlot(root, "inj_part"));
    try enc.setTensor(spec.act_q, comptime common.bufSlot(root, "act_q"));
    try enc.setTensor(spec.act_s, comptime common.bufSlot(root, "act_s"));
    if (with_inj) try enc.setTensor(spec.inj.?, comptime common.bufSlot(root, "inj"));
    if (fixed_sk) {
        const p: graphs.HcSmallMSiluQuantRfFixedParams = .{ .m_rows = v.dims.m_rows };
        try enc.setValue(graphs.HcSmallMSiluQuantRfFixedParams, &p, comptime common.paramsSlot(root));
    } else {
        const p: graphs.HcSmallMSiluQuantRfParams = .{ .m_rows = v.dims.m_rows, .sk_cnt = v.dims.sk_cnt };
        try enc.setValue(graphs.HcSmallMSiluQuantRfParams, &p, comptime common.paramsSlot(root));
    }
    const grid = [3]u32{ v.dims.m_rows, 1, 1 };
    const tg = [3]u32{ 32, 1, 1 };
    try enc.launchThreadgroups(v.ticket(), grid, tg);
    return .{
        .graph_name = common.graphNameFromBundle(bundle),
        .grid = grid,
        .tg = tg,
        .metrics = .{
            .max_total_threads_per_threadgroup = pso.max_tg_threads,
            .thread_execution_width = pso.simd_width,
            .static_tg_memory_bytes = 0,
        },
    };
}

pub fn encodeHcSmallMSiluQuantRfF16(
    dev: qs.Device,
    pipelines: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: HcSmallMSiluQuantRfF16Spec,
) common.DispatchError!common.DispatchResult {
    if (dev.vt.kind != .metal) return error.UnsupportedOperation;
    const facts = op_contract.Facts(SmallMSiluArg).init(.{
        .down_part = spec.down_part.facts(),
        .inj_part = if (spec.inj_part) |t| t.facts() else null,
        .act_q = spec.act_q.facts(),
        .act_s = spec.act_s.facts(),
        .inj = if (spec.inj) |t| t.facts() else null,
    });
    const v = try op_contract.validate(&SMALLM_SILU_QUANT_RF_F16_CONTRACT, .metal, &facts, {});
    if (v.dims.with_inj) {
        return bindSmallMSilu(graphs.graph_hc_smallm_silu_quant_rf_inj_f16.single, true, false, .{
            .fn_name_z = fusion_gen.hc_smallm_silu_quant_rf_inj_f16_metal_fn,
            .msl_source = fusion_gen.hc_smallm_silu_quant_rf_inj_f16_metal_msl,
            .math_mode = fusion_gen.hc_smallm_silu_quant_rf_inj_f16_metal_math_mode,
        }, dev, pipelines, enc, spec, v);
    }
    if (v.dims.sk_cnt == 16) {
        return bindSmallMSilu(graphs.graph_hc_smallm_silu_quant_rf_sk16_f16.single, false, true, .{
            .fn_name_z = fusion_gen.hc_smallm_silu_quant_rf_sk16_f16_metal_fn,
            .msl_source = fusion_gen.hc_smallm_silu_quant_rf_sk16_f16_metal_msl,
            .math_mode = fusion_gen.hc_smallm_silu_quant_rf_sk16_f16_metal_math_mode,
        }, dev, pipelines, enc, spec, v);
    }
    return bindSmallMSilu(graphs.graph_hc_smallm_silu_quant_rf_f16.single, false, false, .{
        .fn_name_z = fusion_gen.hc_smallm_silu_quant_rf_f16_metal_fn,
        .msl_source = fusion_gen.hc_smallm_silu_quant_rf_f16_metal_msl,
        .math_mode = fusion_gen.hc_smallm_silu_quant_rf_f16_metal_math_mode,
    }, dev, pipelines, enc, spec, v);
}

// ── 4. Legacy L1 Norm+Rot+Down (`HC_MODE 8`, NSG=4, ROWS_SG=2) ────────────
pub const HcNormRotDownSpec = struct {
    h_in: qs.Tensor,
    norm_w: qs.Tensor,
    down_q: qs.Tensor,
    down_s: qs.Tensor,
    inj_w: qs.Tensor,
    prev_out: ?qs.Tensor = null,
    prev_inj: ?qs.Tensor = null,
    h_next: ?qs.Tensor = null,
    n4: qs.Tensor,
    down_part: qs.Tensor,
    inj_part: qs.Tensor,
    bm: u32 = 1,
};

pub const NormRotDownArg = enum(u8) { h_in, norm_w, down_q, down_s, inj_w, prev_out, prev_inj, h_next, n4, down_part, inj_part };
pub const NormRotDownDims = struct { m_rows: u32, bm: u32, with_write: bool };

fn validateNormRotDown(
    facts: *const op_contract.Facts(NormRotDownArg),
    bm: u32,
) op_contract.Error!op_contract.Need(NormRotDownArg, NormRotDownDims) {
    if (bm != 1 and bm != 2) return error.InvalidShape;
    const hif = facts.get(.h_in) orelse return error.InvalidShape;
    const nwf = facts.get(.norm_w) orelse return error.InvalidShape;
    const dqf = facts.get(.down_q) orelse return error.InvalidShape;
    const dsf = facts.get(.down_s) orelse return error.InvalidShape;
    const iwf = facts.get(.inj_w) orelse return error.InvalidShape;
    const n4f = facts.get(.n4) orelse return error.InvalidShape;
    const dpf = facts.get(.down_part) orelse return error.InvalidShape;
    const ipf = facts.get(.inj_part) orelse return error.InvalidShape;
    const m = try op_contract.checkedPosDimU32(hif.shape[0]);
    if (m > 64 or (m % bm) != 0) return error.InvalidShape;
    if (hif.shape[1] != HC or hif.shape[2] != HIDDEN) return error.InvalidShape;
    if (nwf.shape[0] != HC or nwf.shape[1] != HIDDEN) return error.InvalidShape;
    if (dqf.shape[0] != N_DOWN or dqf.shape[1] != K_DIM) return error.InvalidShape;
    if (dsf.shape[0] != NB_TOT or dsf.shape[1] != N_DOWN) return error.InvalidShape;
    if (iwf.shape[0] != K_DIM or iwf.shape[1] != HC) return error.InvalidShape;
    if (n4f.shape[0] != m or n4f.shape[1] != HC or n4f.shape[2] != HIDDEN) return error.InvalidShape;
    if (dpf.shape[0] != m or dpf.shape[1] != HC or dpf.shape[2] != N_DOWN) return error.InvalidShape;
    if (ipf.shape[0] != m or ipf.shape[1] != HC or ipf.shape[2] != HC) return error.InvalidShape;
    if (!op_contract.isByteOffsetAligned(hif, 16) or !op_contract.isByteOffsetAligned(nwf, 16) or
        !op_contract.isByteOffsetAligned(dqf, 16) or !op_contract.isByteOffsetAligned(dsf, 4) or
        !op_contract.isByteOffsetAligned(iwf, 16) or !op_contract.isByteOffsetAligned(n4f, 16) or
        !op_contract.isByteOffsetAligned(dpf, 4) or !op_contract.isByteOffsetAligned(ipf, 4)) return error.InvalidShape;
    const has_pout = facts.get(.prev_out) != null;
    const has_pinj = facts.get(.prev_inj) != null;
    const has_hnext = facts.get(.h_next) != null;
    if (has_pout != has_pinj or has_pout != has_hnext) return error.InvalidShape;
    if (has_pout) {
        const pof = facts.get(.prev_out).?;
        const pif = facts.get(.prev_inj).?;
        const hnf = facts.get(.h_next).?;
        if (pof.shape[0] != m or pof.shape[1] != HIDDEN) return error.InvalidShape;
        if (pif.shape[0] != m or pif.shape[1] != HC) return error.InvalidShape;
        if (hnf.shape[0] != m or hnf.shape[1] != HC or hnf.shape[2] != HIDDEN) return error.InvalidShape;
        if (!op_contract.isByteOffsetAligned(pof, 16) or !op_contract.isByteOffsetAligned(pif, 2) or
            !op_contract.isByteOffsetAligned(hnf, 16)) return error.InvalidShape;
    }
    const m64: u64 = m;
    return .{
        .dims = .{ .m_rows = m, .bm = bm, .with_write = has_pout },
        .elems = .init(.{
            .h_in = m64 * HC * HIDDEN,
            .norm_w = @as(u64, HC) * HIDDEN,
            .down_q = @as(u64, N_DOWN) * K_DIM,
            .down_s = @as(u64, NB_TOT) * N_DOWN,
            .inj_w = @as(u64, K_DIM) * HC,
            .prev_out = if (has_pout) m64 * HIDDEN else 0,
            .prev_inj = if (has_pout) m64 * HC else 0,
            .h_next = if (has_pout) m64 * HC * HIDDEN else 0,
            .n4 = m64 * HC * HIDDEN,
            .down_part = @as(u64, HC) * m64 * N_DOWN,
            .inj_part = @as(u64, HC) * m64 * HC,
        }),
    };
}

pub const NORM_ROT_DOWN_CONTRACT: op_contract.OpContract(NormRotDownArg, common.Route, u32, NormRotDownDims) = .{
    .args = .init(.{
        .h_in = roArg(3, .bfloat16, true),
        .norm_w = roArg(2, .bfloat16, true),
        .down_q = roArg(2, .int8, true),
        .down_s = roArg(2, .float32, true),
        .inj_w = roArg(2, .bfloat16, true),
        .prev_out = roArg(2, .bfloat16, false),
        .prev_inj = roArg(2, .bfloat16, false),
        .h_next = woArg(3, .bfloat16, false),
        .n4 = woArg(3, .bfloat16, true),
        .down_part = woArg(3, .float32, true),
        .inj_part = woArg(3, .float32, true),
    }),
    .kernels = .init(.{
        .metal = &.{
            fusion_gen.hc_norm_rot_down_bm1_bf16_metal_fn,
            fusion_gen.hc_norm_rot_down_write_bm1_bf16_metal_fn,
            fusion_gen.hc_norm_rot_down_bm2_bf16_metal_fn,
            fusion_gen.hc_norm_rot_down_write_bm2_bf16_metal_fn,
        },
    }),
    .dims = validateNormRotDown,
};

fn bindNormRotDown(
    comptime root: anytype,
    comptime with_write: bool,
    bundle: qs.KernelBundle,
    dev: qs.Device,
    pipelines: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: HcNormRotDownSpec,
    v: anytype,
) common.DispatchError!common.DispatchResult {
    const pso = try pipelines.getOrCompileBundle(dev, bundle);
    if (pso.simd_width != SIMD_WIDTH or pso.max_tg_threads < 128) return error.OccupancyFloorFailed;
    try enc.bindPipeline(v.ticket(), pso);
    try enc.setTensorReadOnly(spec.h_in, comptime common.bufSlot(root, "h_in"));
    try enc.setTensorReadOnly(spec.norm_w, comptime common.bufSlot(root, "norm_w"));
    try enc.setTensorReadOnly(spec.down_q, comptime common.bufSlot(root, "down_q"));
    try enc.setTensorReadOnly(spec.down_s, comptime common.bufSlot(root, "down_s"));
    try enc.setTensorReadOnly(spec.inj_w, comptime common.bufSlot(root, "inj_w"));
    if (with_write) {
        try enc.setTensorReadOnly(spec.prev_out.?, comptime common.bufSlot(root, "prev_out"));
        try enc.setTensorReadOnly(spec.prev_inj.?, comptime common.bufSlot(root, "prev_inj"));
        try enc.setTensor(spec.h_next.?, comptime common.bufSlot(root, "h_next"));
    }
    try enc.setTensor(spec.n4, comptime common.bufSlot(root, "n4"));
    try enc.setTensor(spec.down_part, comptime common.bufSlot(root, "down_part"));
    try enc.setTensor(spec.inj_part, comptime common.bufSlot(root, "inj_part"));
    const p: graphs.HcNormRotDownParams = .{ .m_rows = v.dims.m_rows };
    try enc.setValue(graphs.HcNormRotDownParams, &p, comptime common.paramsSlot(root));
    const grid = [3]u32{ graphs.SUPPORTED_L1_TOTAL_TGS, common.ceilDiv(v.dims.m_rows, v.dims.bm), 1 };
    const tg = [3]u32{ 128, 1, 1 };
    try enc.launchThreadgroups(v.ticket(), grid, tg);
    return .{
        .graph_name = common.graphNameFromBundle(bundle),
        .grid = grid,
        .tg = tg,
        .metrics = .{
            .max_total_threads_per_threadgroup = pso.max_tg_threads,
            .thread_execution_width = pso.simd_width,
            .static_tg_memory_bytes = if (v.dims.bm == 1) graphs.NORM_ROT_DOWN_BM1_SMEM_BYTES else graphs.NORM_ROT_DOWN_BM2_SMEM_BYTES,
        },
    };
}

pub fn encodeHcNormRotDown(
    dev: qs.Device,
    pipelines: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: HcNormRotDownSpec,
) common.DispatchError!common.DispatchResult {
    if (dev.vt.kind != .metal) return error.UnsupportedOperation;
    const facts = op_contract.Facts(NormRotDownArg).init(.{
        .h_in = spec.h_in.facts(),
        .norm_w = spec.norm_w.facts(),
        .down_q = spec.down_q.facts(),
        .down_s = spec.down_s.facts(),
        .inj_w = spec.inj_w.facts(),
        .prev_out = if (spec.prev_out) |t| t.facts() else null,
        .prev_inj = if (spec.prev_inj) |t| t.facts() else null,
        .h_next = if (spec.h_next) |t| t.facts() else null,
        .n4 = spec.n4.facts(),
        .down_part = spec.down_part.facts(),
        .inj_part = spec.inj_part.facts(),
    });
    const v = try op_contract.validate(&NORM_ROT_DOWN_CONTRACT, .metal, &facts, spec.bm);
    if (v.dims.bm == 1) {
        if (v.dims.with_write) return bindNormRotDown(graphs.graph_hc_norm_rot_down_write_bm1_bf16.single, true, .{
            .fn_name_z = fusion_gen.hc_norm_rot_down_write_bm1_bf16_metal_fn,
            .msl_source = fusion_gen.hc_norm_rot_down_write_bm1_bf16_metal_msl,
            .math_mode = fusion_gen.hc_norm_rot_down_write_bm1_bf16_metal_math_mode,
        }, dev, pipelines, enc, spec, v);
        return bindNormRotDown(graphs.graph_hc_norm_rot_down_bm1_bf16.single, false, .{
            .fn_name_z = fusion_gen.hc_norm_rot_down_bm1_bf16_metal_fn,
            .msl_source = fusion_gen.hc_norm_rot_down_bm1_bf16_metal_msl,
            .math_mode = fusion_gen.hc_norm_rot_down_bm1_bf16_metal_math_mode,
        }, dev, pipelines, enc, spec, v);
    }
    if (v.dims.with_write) return bindNormRotDown(graphs.graph_hc_norm_rot_down_write_bm2_bf16.single, true, .{
        .fn_name_z = fusion_gen.hc_norm_rot_down_write_bm2_bf16_metal_fn,
        .msl_source = fusion_gen.hc_norm_rot_down_write_bm2_bf16_metal_msl,
        .math_mode = fusion_gen.hc_norm_rot_down_write_bm2_bf16_metal_math_mode,
    }, dev, pipelines, enc, spec, v);
    return bindNormRotDown(graphs.graph_hc_norm_rot_down_bm2_bf16.single, false, .{
        .fn_name_z = fusion_gen.hc_norm_rot_down_bm2_bf16_metal_fn,
        .msl_source = fusion_gen.hc_norm_rot_down_bm2_bf16_metal_msl,
        .math_mode = fusion_gen.hc_norm_rot_down_bm2_bf16_metal_math_mode,
    }, dev, pipelines, enc, spec, v);
}

// ── 5. Legacy L2 SiLU+Rot+Up+Mix2 (`HC_MODE 3`, COL_SG=1, NSG=8) ─────────
pub const HcSiluRotUpMix2Spec = struct {
    down_part: qs.Tensor,
    up_q: qs.Tensor,
    up_s: qs.Tensor,
    n4: qs.Tensor,
    inj_part: ?qs.Tensor = null,
    mixed: qs.Tensor,
    inj: ?qs.Tensor = null,
    bm: u32 = 1,
};

pub const SiluRotUpMix2Arg = enum(u8) { down_part, up_q, up_s, n4, inj_part, mixed, inj };
pub const SiluRotUpMix2Dims = struct { m_rows: u32, bm: u32, with_inj: bool };

fn validateSiluRotUpMix2(
    facts: *const op_contract.Facts(SiluRotUpMix2Arg),
    bm: u32,
) op_contract.Error!op_contract.Need(SiluRotUpMix2Arg, SiluRotUpMix2Dims) {
    if (bm != 1 and bm != 4) return error.InvalidShape;
    const dpf = facts.get(.down_part) orelse return error.InvalidShape;
    const uqf = facts.get(.up_q) orelse return error.InvalidShape;
    const usf = facts.get(.up_s) orelse return error.InvalidShape;
    const n4f = facts.get(.n4) orelse return error.InvalidShape;
    const mxf = facts.get(.mixed) orelse return error.InvalidShape;
    const m = try op_contract.checkedPosDimU32(n4f.shape[0]);
    if (m > 64 or (m % bm) != 0) return error.InvalidShape;
    if (dpf.shape[0] != m or dpf.shape[1] != HC or dpf.shape[2] != N_DOWN) return error.InvalidShape;
    if (uqf.shape[0] != K_DIM or uqf.shape[1] != N_DOWN) return error.InvalidShape;
    if (usf.shape[0] != K_DIM) return error.InvalidShape;
    if (n4f.shape[1] != HC or n4f.shape[2] != HIDDEN) return error.InvalidShape;
    if (mxf.shape[0] != 1 or mxf.shape[1] != m or mxf.shape[2] != HIDDEN) return error.InvalidShape;
    if (!op_contract.isByteOffsetAligned(dpf, 16) or !op_contract.isByteOffsetAligned(uqf, 16) or
        !op_contract.isByteOffsetAligned(usf, 4) or !op_contract.isByteOffsetAligned(n4f, 2) or
        !op_contract.isByteOffsetAligned(mxf, 2)) return error.InvalidShape;
    const has_ip = facts.get(.inj_part) != null;
    const has_inj = facts.get(.inj) != null;
    if (has_ip != has_inj) return error.InvalidShape;
    if (has_ip) {
        const ipf = facts.get(.inj_part).?;
        const inf = facts.get(.inj).?;
        if (ipf.shape[0] != m or ipf.shape[1] != HC or ipf.shape[2] != HC) return error.InvalidShape;
        if (inf.shape[0] != 1 or inf.shape[1] != m or inf.shape[2] != HC or inf.shape[3] != 1) return error.InvalidShape;
        if (!op_contract.isByteOffsetAligned(ipf, 4) or !op_contract.isByteOffsetAligned(inf, 2)) return error.InvalidShape;
    }
    const m64: u64 = m;
    return .{
        .dims = .{ .m_rows = m, .bm = bm, .with_inj = has_ip },
        .elems = .init(.{
            .down_part = @as(u64, HC) * m64 * N_DOWN,
            .up_q = @as(u64, K_DIM) * N_DOWN,
            .up_s = K_DIM,
            .n4 = m64 * HC * HIDDEN,
            .inj_part = if (has_ip) @as(u64, HC) * m64 * HC else 0,
            .mixed = m64 * HIDDEN,
            .inj = if (has_ip) m64 * HC else 0,
        }),
    };
}

pub const SILU_ROT_UP_MIX2_CONTRACT: op_contract.OpContract(SiluRotUpMix2Arg, common.Route, u32, SiluRotUpMix2Dims) = .{
    .args = .init(.{
        .down_part = roArg(3, .float32, true),
        .up_q = roArg(2, .int8, true),
        .up_s = roArg(1, .float32, true),
        .n4 = roArg(3, .bfloat16, true),
        .inj_part = roArg(3, .float32, false),
        .mixed = woArg(3, .bfloat16, true),
        .inj = woArg(4, .bfloat16, false),
    }),
    .kernels = .init(.{
        .metal = &.{
            fusion_gen.hc_silu_rot_up_mix2_bm1_bf16_metal_fn,
            fusion_gen.hc_silu_rot_up_mix2_inj_bm1_bf16_metal_fn,
            fusion_gen.hc_silu_rot_up_mix2_bm4_bf16_metal_fn,
            fusion_gen.hc_silu_rot_up_mix2_inj_bm4_bf16_metal_fn,
        },
    }),
    .dims = validateSiluRotUpMix2,
};

fn bindSiluRotUpMix2(
    comptime root: anytype,
    comptime with_inj: bool,
    bundle: qs.KernelBundle,
    dev: qs.Device,
    pipelines: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: HcSiluRotUpMix2Spec,
    v: anytype,
) common.DispatchError!common.DispatchResult {
    const pso = try pipelines.getOrCompileBundle(dev, bundle);
    if (pso.simd_width != SIMD_WIDTH or pso.max_tg_threads < 256) return error.OccupancyFloorFailed;
    try enc.bindPipeline(v.ticket(), pso);
    try enc.setTensorReadOnly(spec.down_part, comptime common.bufSlot(root, "down_part"));
    try enc.setTensorReadOnly(spec.up_q, comptime common.bufSlot(root, "up_q"));
    try enc.setTensorReadOnly(spec.up_s, comptime common.bufSlot(root, "up_s"));
    try enc.setTensorReadOnly(spec.n4, comptime common.bufSlot(root, "n4"));
    if (with_inj) try enc.setTensorReadOnly(spec.inj_part.?, comptime common.bufSlot(root, "inj_part"));
    try enc.setTensor(spec.mixed, comptime common.bufSlot(root, "mixed"));
    if (with_inj) try enc.setTensor(spec.inj.?, comptime common.bufSlot(root, "inj"));
    const p: graphs.HcSiluRotUpMix2Params = .{ .m_rows = v.dims.m_rows };
    try enc.setValue(graphs.HcSiluRotUpMix2Params, &p, comptime common.paramsSlot(root));
    const grid = [3]u32{ HIDDEN / 8, common.ceilDiv(v.dims.m_rows, v.dims.bm), 1 };
    const tg = [3]u32{ 256, 1, 1 };
    try enc.launchThreadgroups(v.ticket(), grid, tg);
    return .{
        .graph_name = common.graphNameFromBundle(bundle),
        .grid = grid,
        .tg = tg,
        .metrics = .{
            .max_total_threads_per_threadgroup = pso.max_tg_threads,
            .thread_execution_width = pso.simd_width,
            .static_tg_memory_bytes = if (v.dims.bm == 1) graphs.SILU_ROT_UP_MIX2_BM1_SMEM_BYTES else graphs.SILU_ROT_UP_MIX2_BM4_SMEM_BYTES,
        },
    };
}

pub fn encodeHcSiluRotUpMix2(
    dev: qs.Device,
    pipelines: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: HcSiluRotUpMix2Spec,
) common.DispatchError!common.DispatchResult {
    if (dev.vt.kind != .metal) return error.UnsupportedOperation;
    const facts = op_contract.Facts(SiluRotUpMix2Arg).init(.{
        .down_part = spec.down_part.facts(),
        .up_q = spec.up_q.facts(),
        .up_s = spec.up_s.facts(),
        .n4 = spec.n4.facts(),
        .inj_part = if (spec.inj_part) |t| t.facts() else null,
        .mixed = spec.mixed.facts(),
        .inj = if (spec.inj) |t| t.facts() else null,
    });
    const v = try op_contract.validate(&SILU_ROT_UP_MIX2_CONTRACT, .metal, &facts, spec.bm);
    if (v.dims.bm == 1) {
        if (v.dims.with_inj) return bindSiluRotUpMix2(graphs.graph_hc_silu_rot_up_mix2_inj_bm1_bf16.single, true, .{
            .fn_name_z = fusion_gen.hc_silu_rot_up_mix2_inj_bm1_bf16_metal_fn,
            .msl_source = fusion_gen.hc_silu_rot_up_mix2_inj_bm1_bf16_metal_msl,
            .math_mode = fusion_gen.hc_silu_rot_up_mix2_inj_bm1_bf16_metal_math_mode,
        }, dev, pipelines, enc, spec, v);
        return bindSiluRotUpMix2(graphs.graph_hc_silu_rot_up_mix2_bm1_bf16.single, false, .{
            .fn_name_z = fusion_gen.hc_silu_rot_up_mix2_bm1_bf16_metal_fn,
            .msl_source = fusion_gen.hc_silu_rot_up_mix2_bm1_bf16_metal_msl,
            .math_mode = fusion_gen.hc_silu_rot_up_mix2_bm1_bf16_metal_math_mode,
        }, dev, pipelines, enc, spec, v);
    }
    if (v.dims.with_inj) return bindSiluRotUpMix2(graphs.graph_hc_silu_rot_up_mix2_inj_bm4_bf16.single, true, .{
        .fn_name_z = fusion_gen.hc_silu_rot_up_mix2_inj_bm4_bf16_metal_fn,
        .msl_source = fusion_gen.hc_silu_rot_up_mix2_inj_bm4_bf16_metal_msl,
        .math_mode = fusion_gen.hc_silu_rot_up_mix2_inj_bm4_bf16_metal_math_mode,
    }, dev, pipelines, enc, spec, v);
    return bindSiluRotUpMix2(graphs.graph_hc_silu_rot_up_mix2_bm4_bf16.single, false, .{
        .fn_name_z = fusion_gen.hc_silu_rot_up_mix2_bm4_bf16_metal_fn,
        .msl_source = fusion_gen.hc_silu_rot_up_mix2_bm4_bf16_metal_msl,
        .math_mode = fusion_gen.hc_silu_rot_up_mix2_bm4_bf16_metal_math_mode,
    }, dev, pipelines, enc, spec, v);
}

// ── Host Contract Unit Tests ──────────────────────────────────────────────
test "legacy_hc: contract validators accept served shapes and refuse bad boundaries" {
    // 1. SmallM Norm+Quant
    {
        const f_ok = op_contract.Facts(SmallMNormQuantArg).init(.{
            .h_in = common.makeFakeFacts(&.{ 32, HC, HIDDEN }, .bfloat16, 1),
            .norm_w = common.makeFakeFacts(&.{ HC, HIDDEN }, .bfloat16, 2),
            .inj_w = null,
            .prev_out = null,
            .prev_inj = null,
            .h_next = null,
            .inv_rms = common.makeFakeFacts(&.{ 32, HC }, .float32, 3),
            .xq = common.makeFakeFacts(&.{ 32, K_DIM }, .int8, 4),
            .xs = common.makeFakeFacts(&.{ NB_TOT, 32 }, .float32, 5),
            .inj_part = null,
        });
        const v = try op_contract.validate(&SMALLM_NORM_QUANT_CONTRACT, .metal, &f_ok, {});
        try std.testing.expectEqual(@as(u32, 32), v.dims.m_rows);
        try std.testing.expect(!v.dims.with_write);
        try std.testing.expect(!v.dims.with_inj);

        var f_bad = f_ok;
        f_bad.set(.prev_out, common.makeFakeFacts(&.{ 32, HIDDEN }, .bfloat16, 6));
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&SMALLM_NORM_QUANT_CONTRACT, .metal, &f_bad, {}));
    }
    // 2. SmallM Down Split-K F16
    {
        const f_ok = op_contract.Facts(SmallMDownArg).init(.{
            .xq = common.makeFakeFacts(&.{ 32, K_DIM }, .int8, 1),
            .xs = common.makeFakeFacts(&.{ NB_TOT, 32 }, .float32, 2),
            .down_q = common.makeFakeFacts(&.{ N_DOWN, K_DIM }, .int8, 3),
            .down_s = common.makeFakeFacts(&.{ NB_TOT, N_DOWN }, .float32, 4),
            .down_part = common.makeFakeFacts(&.{ 4, 32, N_DOWN }, .float16, 5),
        });
        const v = try op_contract.validate(&SMALLM_DOWN_SPLITK_F16_CONTRACT, .metal, &f_ok, 32);
        try std.testing.expectEqual(@as(u32, 4), v.dims.split_k);
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&SMALLM_DOWN_SPLITK_F16_CONTRACT, .metal, &f_ok, 16));
    }
    // 3. SmallM SiLU+Quant-RF F16
    {
        const f_ok = op_contract.Facts(SmallMSiluArg).init(.{
            .down_part = common.makeFakeFacts(&.{ 4, 32, N_DOWN }, .float16, 1),
            .inj_part = common.makeFakeFacts(&.{ HC, 32, HC }, .float32, 2),
            .act_q = common.makeFakeFacts(&.{ 32, N_DOWN }, .int8, 3),
            .act_s = common.makeFakeFacts(&.{32}, .float32, 4),
            .inj = common.makeFakeFacts(&.{ 1, 32, HC, 1 }, .bfloat16, 5),
        });
        const v = try op_contract.validate(&SMALLM_SILU_QUANT_RF_F16_CONTRACT, .metal, &f_ok, {});
        try std.testing.expect(v.dims.with_inj);
    }
    // 4. Norm+Rot+Down (HC_MODE 8)
    {
        const f_ok = op_contract.Facts(NormRotDownArg).init(.{
            .h_in = common.makeFakeFacts(&.{ 2, HC, HIDDEN }, .bfloat16, 1),
            .norm_w = common.makeFakeFacts(&.{ HC, HIDDEN }, .bfloat16, 2),
            .down_q = common.makeFakeFacts(&.{ N_DOWN, K_DIM }, .int8, 3),
            .down_s = common.makeFakeFacts(&.{ NB_TOT, N_DOWN }, .float32, 4),
            .inj_w = common.makeFakeFacts(&.{ K_DIM, HC }, .bfloat16, 5),
            .prev_out = null,
            .prev_inj = null,
            .h_next = null,
            .n4 = common.makeFakeFacts(&.{ 2, HC, HIDDEN }, .bfloat16, 6),
            .down_part = common.makeFakeFacts(&.{ 2, HC, N_DOWN }, .float32, 7),
            .inj_part = common.makeFakeFacts(&.{ 2, HC, HC }, .float32, 8),
        });
        const v = try op_contract.validate(&NORM_ROT_DOWN_CONTRACT, .metal, &f_ok, 2);
        try std.testing.expectEqual(@as(u32, 2), v.dims.bm);
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&NORM_ROT_DOWN_CONTRACT, .metal, &f_ok, 4));
        var f_odd = f_ok;
        f_odd.set(.h_in, common.makeFakeFacts(&.{ 3, HC, HIDDEN }, .bfloat16, 1));
        f_odd.set(.n4, common.makeFakeFacts(&.{ 3, HC, HIDDEN }, .bfloat16, 6));
        f_odd.set(.down_part, common.makeFakeFacts(&.{ 3, HC, N_DOWN }, .float32, 7));
        f_odd.set(.inj_part, common.makeFakeFacts(&.{ 3, HC, HC }, .float32, 8));
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&NORM_ROT_DOWN_CONTRACT, .metal, &f_odd, 2));
    }
    // 5. SiLU+Rot+Up+Mix2 (HC_MODE 3)
    {
        const f_ok = op_contract.Facts(SiluRotUpMix2Arg).init(.{
            .down_part = common.makeFakeFacts(&.{ 4, HC, N_DOWN }, .float32, 1),
            .up_q = common.makeFakeFacts(&.{ K_DIM, N_DOWN }, .int8, 2),
            .up_s = common.makeFakeFacts(&.{K_DIM}, .float32, 3),
            .n4 = common.makeFakeFacts(&.{ 4, HC, HIDDEN }, .bfloat16, 4),
            .inj_part = null,
            .mixed = common.makeFakeFacts(&.{ 1, 4, HIDDEN }, .bfloat16, 5),
            .inj = null,
        });
        const v = try op_contract.validate(&SILU_ROT_UP_MIX2_CONTRACT, .metal, &f_ok, 4);
        try std.testing.expectEqual(@as(u32, 4), v.dims.bm);
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&SILU_ROT_UP_MIX2_CONTRACT, .metal, &f_ok, 2));
        var f_rem = f_ok;
        f_rem.set(.down_part, common.makeFakeFacts(&.{ 5, HC, N_DOWN }, .float32, 1));
        f_rem.set(.n4, common.makeFakeFacts(&.{ 5, HC, HIDDEN }, .bfloat16, 4));
        f_rem.set(.mixed, common.makeFakeFacts(&.{ 1, 5, HIDDEN }, .bfloat16, 5));
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&SILU_ROT_UP_MIX2_CONTRACT, .metal, &f_rem, 4));
    }
}

fn checkAlign(comptime ContractPtr: anytype, base: anytype, scalars: anytype, comptime arg: anytype, req: usize) !void {
    var ok = base;
    var ok_f = base.get(arg).?;
    ok_f.byte_offset = req;
    ok.set(arg, ok_f);
    _ = try op_contract.validate(ContractPtr, .metal, &ok, scalars);

    var bad = base;
    var bad_f = base.get(arg).?;
    bad_f.byte_offset = req / 2;
    bad.set(arg, bad_f);
    try std.testing.expectError(error.InvalidShape, op_contract.validate(ContractPtr, .metal, &bad, scalars));
}

test "legacy_hc: contract validators enforce byte_offset alignment per slot" {
    // 1. SmallM Norm+Quant (all optional slots enabled)
    {
        const f = op_contract.Facts(SmallMNormQuantArg).init(.{
            .h_in = common.makeFakeFacts(&.{ 32, HC, HIDDEN }, .bfloat16, 1),
            .norm_w = common.makeFakeFacts(&.{ HC, HIDDEN }, .bfloat16, 2),
            .inj_w = common.makeFakeFacts(&.{ K_DIM, HC }, .bfloat16, 3),
            .prev_out = common.makeFakeFacts(&.{ 32, HIDDEN }, .bfloat16, 4),
            .prev_inj = common.makeFakeFacts(&.{ 32, HC }, .bfloat16, 5),
            .h_next = common.makeFakeFacts(&.{ 32, HC, HIDDEN }, .bfloat16, 6),
            .inv_rms = common.makeFakeFacts(&.{ 32, HC }, .float32, 7),
            .xq = common.makeFakeFacts(&.{ 32, K_DIM }, .int8, 8),
            .xs = common.makeFakeFacts(&.{ NB_TOT, 32 }, .float32, 9),
            .inj_part = common.makeFakeFacts(&.{ HC, 32, HC }, .float32, 10),
        });
        try checkAlign(&SMALLM_NORM_QUANT_CONTRACT, f, {}, .h_in, 16);
        try checkAlign(&SMALLM_NORM_QUANT_CONTRACT, f, {}, .norm_w, 16);
        try checkAlign(&SMALLM_NORM_QUANT_CONTRACT, f, {}, .inj_w, 16);
        try checkAlign(&SMALLM_NORM_QUANT_CONTRACT, f, {}, .prev_out, 16);
        try checkAlign(&SMALLM_NORM_QUANT_CONTRACT, f, {}, .prev_inj, 2);
        try checkAlign(&SMALLM_NORM_QUANT_CONTRACT, f, {}, .h_next, 16);
        try checkAlign(&SMALLM_NORM_QUANT_CONTRACT, f, {}, .inv_rms, 4);
        try checkAlign(&SMALLM_NORM_QUANT_CONTRACT, f, {}, .xq, 8);
        try checkAlign(&SMALLM_NORM_QUANT_CONTRACT, f, {}, .xs, 4);
        try checkAlign(&SMALLM_NORM_QUANT_CONTRACT, f, {}, .inj_part, 4);
    }
    // 2. SmallM Down Split-K F16 (vec4 xs when m>=bm && (m&3)==0; scalar xs otherwise)
    {
        const f = op_contract.Facts(SmallMDownArg).init(.{
            .xq = common.makeFakeFacts(&.{ 32, K_DIM }, .int8, 1),
            .xs = common.makeFakeFacts(&.{ NB_TOT, 32 }, .float32, 2),
            .down_q = common.makeFakeFacts(&.{ N_DOWN, K_DIM }, .int8, 3),
            .down_s = common.makeFakeFacts(&.{ NB_TOT, N_DOWN }, .float32, 4),
            .down_part = common.makeFakeFacts(&.{ 4, 32, N_DOWN }, .float16, 5),
        });
        try checkAlign(&SMALLM_DOWN_SPLITK_F16_CONTRACT, f, 32, .xq, 16);
        try checkAlign(&SMALLM_DOWN_SPLITK_F16_CONTRACT, f, 32, .xs, 16);
        try checkAlign(&SMALLM_DOWN_SPLITK_F16_CONTRACT, f, 32, .down_q, 16);
        try checkAlign(&SMALLM_DOWN_SPLITK_F16_CONTRACT, f, 32, .down_s, 16);
        try checkAlign(&SMALLM_DOWN_SPLITK_F16_CONTRACT, f, 32, .down_part, 16);

        const f_small = op_contract.Facts(SmallMDownArg).init(.{
            .xq = common.makeFakeFacts(&.{ 1, K_DIM }, .int8, 1),
            .xs = common.makeFakeFacts(&.{ NB_TOT, 1 }, .float32, 2),
            .down_q = common.makeFakeFacts(&.{ N_DOWN, K_DIM }, .int8, 3),
            .down_s = common.makeFakeFacts(&.{ NB_TOT, N_DOWN }, .float32, 4),
            .down_part = common.makeFakeFacts(&.{ 4, 1, N_DOWN }, .float16, 5),
        });
        try checkAlign(&SMALLM_DOWN_SPLITK_F16_CONTRACT, f_small, 32, .xs, 4);

        const f_128 = op_contract.Facts(SmallMDownArg).init(.{
            .xq = common.makeFakeFacts(&.{ 128, K_DIM }, .int8, 1),
            .xs = common.makeFakeFacts(&.{ NB_TOT, 128 }, .float32, 2),
            .down_q = common.makeFakeFacts(&.{ N_DOWN, K_DIM }, .int8, 3),
            .down_s = common.makeFakeFacts(&.{ NB_TOT, N_DOWN }, .float32, 4),
            .down_part = common.makeFakeFacts(&.{ 16, 128, N_DOWN }, .float16, 5),
        });
        const v128 = try op_contract.validate(&SMALLM_DOWN_SPLITK_F16_CONTRACT, .metal, &f_128, 128);
        try std.testing.expectEqual(@as(u32, 128), v128.dims.bm);
        try std.testing.expectEqual(@as(u32, 16), v128.dims.split_k);
        try std.testing.expectEqual(SmallMDownPolicy{ .bm = 32, .split_k = 16 }, smallMDownPolicy(32));
        try std.testing.expectEqual(SmallMDownPolicy{ .bm = 64, .split_k = 16 }, smallMDownPolicy(64));
        try std.testing.expectEqual(SmallMDownPolicy{ .bm = 128, .split_k = 16 }, smallMDownPolicy(65));
        try std.testing.expectEqual(SmallMDownPolicy{ .bm = 128, .split_k = 16 }, smallMDownPolicy(191));
        try std.testing.expectEqual(SmallMDownPolicy{ .bm = 64, .split_k = 8 }, smallMDownPolicy(192));
        try std.testing.expectEqual(SmallMDownPolicy{ .bm = 64, .split_k = 8 }, smallMDownPolicy(512));
    }
    // 3. SmallM SiLU+Quant-RF F16
    {
        const f = op_contract.Facts(SmallMSiluArg).init(.{
            .down_part = common.makeFakeFacts(&.{ 4, 32, N_DOWN }, .float16, 1),
            .inj_part = common.makeFakeFacts(&.{ HC, 32, HC }, .float32, 2),
            .act_q = common.makeFakeFacts(&.{ 32, N_DOWN }, .int8, 3),
            .act_s = common.makeFakeFacts(&.{32}, .float32, 4),
            .inj = common.makeFakeFacts(&.{ 1, 32, HC, 1 }, .bfloat16, 5),
        });
        try checkAlign(&SMALLM_SILU_QUANT_RF_F16_CONTRACT, f, {}, .down_part, 16);
        try checkAlign(&SMALLM_SILU_QUANT_RF_F16_CONTRACT, f, {}, .inj_part, 4);
        try checkAlign(&SMALLM_SILU_QUANT_RF_F16_CONTRACT, f, {}, .act_q, 8);
        try checkAlign(&SMALLM_SILU_QUANT_RF_F16_CONTRACT, f, {}, .act_s, 4);
        try checkAlign(&SMALLM_SILU_QUANT_RF_F16_CONTRACT, f, {}, .inj, 2);
    }
    // 4. Norm+Rot+Down (with optional write slots)
    {
        const f = op_contract.Facts(NormRotDownArg).init(.{
            .h_in = common.makeFakeFacts(&.{ 2, HC, HIDDEN }, .bfloat16, 1),
            .norm_w = common.makeFakeFacts(&.{ HC, HIDDEN }, .bfloat16, 2),
            .down_q = common.makeFakeFacts(&.{ N_DOWN, K_DIM }, .int8, 3),
            .down_s = common.makeFakeFacts(&.{ NB_TOT, N_DOWN }, .float32, 4),
            .inj_w = common.makeFakeFacts(&.{ K_DIM, HC }, .bfloat16, 5),
            .prev_out = common.makeFakeFacts(&.{ 2, HIDDEN }, .bfloat16, 6),
            .prev_inj = common.makeFakeFacts(&.{ 2, HC }, .bfloat16, 7),
            .h_next = common.makeFakeFacts(&.{ 2, HC, HIDDEN }, .bfloat16, 8),
            .n4 = common.makeFakeFacts(&.{ 2, HC, HIDDEN }, .bfloat16, 9),
            .down_part = common.makeFakeFacts(&.{ 2, HC, N_DOWN }, .float32, 10),
            .inj_part = common.makeFakeFacts(&.{ 2, HC, HC }, .float32, 11),
        });
        try checkAlign(&NORM_ROT_DOWN_CONTRACT, f, 2, .h_in, 16);
        try checkAlign(&NORM_ROT_DOWN_CONTRACT, f, 2, .norm_w, 16);
        try checkAlign(&NORM_ROT_DOWN_CONTRACT, f, 2, .down_q, 16);
        try checkAlign(&NORM_ROT_DOWN_CONTRACT, f, 2, .down_s, 4);
        try checkAlign(&NORM_ROT_DOWN_CONTRACT, f, 2, .inj_w, 16);
        try checkAlign(&NORM_ROT_DOWN_CONTRACT, f, 2, .prev_out, 16);
        try checkAlign(&NORM_ROT_DOWN_CONTRACT, f, 2, .prev_inj, 2);
        try checkAlign(&NORM_ROT_DOWN_CONTRACT, f, 2, .h_next, 16);
        try checkAlign(&NORM_ROT_DOWN_CONTRACT, f, 2, .n4, 16);
        try checkAlign(&NORM_ROT_DOWN_CONTRACT, f, 2, .down_part, 4);
        try checkAlign(&NORM_ROT_DOWN_CONTRACT, f, 2, .inj_part, 4);
    }
    // 5. SiLU+Rot+Up+Mix2 (with optional inj slots)
    {
        const f = op_contract.Facts(SiluRotUpMix2Arg).init(.{
            .down_part = common.makeFakeFacts(&.{ 4, HC, N_DOWN }, .float32, 1),
            .up_q = common.makeFakeFacts(&.{ K_DIM, N_DOWN }, .int8, 2),
            .up_s = common.makeFakeFacts(&.{K_DIM}, .float32, 3),
            .n4 = common.makeFakeFacts(&.{ 4, HC, HIDDEN }, .bfloat16, 4),
            .inj_part = common.makeFakeFacts(&.{ 4, HC, HC }, .float32, 5),
            .mixed = common.makeFakeFacts(&.{ 1, 4, HIDDEN }, .bfloat16, 6),
            .inj = common.makeFakeFacts(&.{ 1, 4, HC, 1 }, .bfloat16, 7),
        });
        try checkAlign(&SILU_ROT_UP_MIX2_CONTRACT, f, 4, .down_part, 16);
        try checkAlign(&SILU_ROT_UP_MIX2_CONTRACT, f, 4, .up_q, 16);
        try checkAlign(&SILU_ROT_UP_MIX2_CONTRACT, f, 4, .up_s, 4);
        try checkAlign(&SILU_ROT_UP_MIX2_CONTRACT, f, 4, .n4, 2);
        try checkAlign(&SILU_ROT_UP_MIX2_CONTRACT, f, 4, .inj_part, 4);
        try checkAlign(&SILU_ROT_UP_MIX2_CONTRACT, f, 4, .mixed, 2);
        try checkAlign(&SILU_ROT_UP_MIX2_CONTRACT, f, 4, .inj, 2);
    }
}
