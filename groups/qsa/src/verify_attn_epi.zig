// SPDX-License-Identifier: Apache-2.0
//! Fail-closed Quicksilver CBC runtime dispatch for MTP/verify attention epilogue & joined QKV prep:
//!   - `L33`: `tnx_attn_gate_mul_rot` (`QsaAttnGateMulRotCore`, `M=1..32`, `Q_STRIDE in {8192, 9856}`)
//!   - `L60`: `tnx_attn_prep_from_joined_kraw` (`QsaAttnPrepJoinedCore`, `S=1..32`, `J_STRIDE=9856`)
//!   - `L50`: `tnx_attn_prep_from_joined_kraw_idxq` (`QsaAttnPrepJoinedCore`, `S=1..32`, `J_STRIDE=9856`)

const std = @import("std");
const qs = @import("quicksilver");
const op_contract = qs.op_contract;
const fusion_gen = @import("turbonax_fusion_generated");
const graphs = @import("graphs.zig");
const prep = @import("prep.zig");

pub const H_COUNT: u32 = 16;
pub const HK_COUNT: u32 = 2;
pub const HEAD_DIM: u32 = 256;
pub const ROPE_DIM: u32 = 64;
pub const IDX_HEADS: u32 = 4;
pub const IDX_DIM: u32 = 128;
pub const OUT_DIM: u32 = H_COUNT * HEAD_DIM; // 4096
pub const JOINED_STRIDE: u32 = 9856;
pub const STANDALONE_Q_STRIDE: u32 = 8192;
pub const MIN_M: u32 = 1;
pub const MAX_M: u32 = 32;
pub const MIN_S: u32 = 1;
pub const MAX_S: u32 = 32;

const DT_BF16 = op_contract.DTypeSet.only(.bfloat16);
const DT_F32 = op_contract.DTypeSet.only(.float32);

fn roArg(comptime rank: op_contract.Rank, comptime dts: op_contract.DTypeSet) op_contract.ArgContract(prep.Route) {
    return .{
        .role = .buffer_ro,
        .required = true,
        .rank = rank,
        .dtypes = dts,
        .dtype_as = null,
        .layout = .init(.{ .metal = .row_contiguous }),
        .extent = .exact,
        .in_place_with = null,
    };
}

fn woArg(comptime rank: op_contract.Rank, comptime dts: op_contract.DTypeSet) op_contract.ArgContract(prep.Route) {
    return .{
        .role = .buffer_wo,
        .required = true,
        .rank = rank,
        .dtypes = dts,
        .dtype_as = null,
        .layout = .init(.{ .metal = .row_contiguous }),
        .extent = .exact,
        .in_place_with = null,
    };
}

// ============================================================================
// 1. `tnx_attn_gate_mul_rot` (`L33`)
// ============================================================================

pub const AttnGateMulRotSpec = struct {
    /// `[1, 16, M, 256]` bf16 untransposed SDPA output, 8B aligned.
    attn_out: qs.Tensor,
    /// `[M, q_stride]` bf16 (`q_stride in {8192, 9856}`), 8B aligned.
    q_proj: qs.Tensor,
    /// `[M, 4096]` bf16 rotated output, 8B aligned, non-aliasing.
    x_rot: qs.Tensor,
};

pub const AttnGateMulRotArg = enum(u8) { attn_out, q_proj, x_rot };
pub const AttnGateMulRotDims = struct { m_rows: u32, q_stride: u32 };

const ROOT_GMR = graphs.graph_qsa_attn_gate_mul_rot_bf16.single;

fn validateAttnGateMulRotDims(
    facts: *const op_contract.Facts(AttnGateMulRotArg),
    _: void,
) op_contract.Error!op_contract.Need(AttnGateMulRotArg, AttnGateMulRotDims) {
    const af = facts.get(.attn_out) orelse return error.InvalidShape;
    const qf = facts.get(.q_proj) orelse return error.InvalidShape;
    const xf = facts.get(.x_rot) orelse return error.InvalidShape;

    if (try op_contract.checkedPosDimU32(af.shape[0]) != 1) return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(af.shape[1]) != H_COUNT) return error.InvalidShape;
    const m = try op_contract.checkedPosDimU32(af.shape[2]);
    if (m < MIN_M or m > MAX_M) return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(af.shape[3]) != HEAD_DIM) return error.InvalidShape;

    if (try op_contract.checkedPosDimU32(qf.shape[0]) != m) return error.InvalidShape;
    const q_stride = try op_contract.checkedPosDimU32(qf.shape[1]);
    if (q_stride != STANDALONE_Q_STRIDE and q_stride != JOINED_STRIDE) return error.InvalidShape;

    if (try op_contract.checkedPosDimU32(xf.shape[0]) != m) return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(xf.shape[1]) != OUT_DIM) return error.InvalidShape;

    if (!op_contract.isByteOffsetAligned(af, 8) or
        !op_contract.isByteOffsetAligned(qf, 8) or
        !op_contract.isByteOffsetAligned(xf, 8))
    {
        return error.InvalidShape;
    }

    return .{
        .dims = .{ .m_rows = m, .q_stride = q_stride },
        .elems = .init(.{
            .attn_out = try op_contract.checkedMulU64(m, OUT_DIM),
            .q_proj = try op_contract.checkedMulU64(m, q_stride),
            .x_rot = try op_contract.checkedMulU64(m, OUT_DIM),
        }),
    };
}

pub const ATTN_GATE_MUL_ROT_CONTRACT: op_contract.OpContract(AttnGateMulRotArg, prep.Route, void, AttnGateMulRotDims) = .{
    .args = .init(.{
        .attn_out = roArg(op_contract.Rank.exact(4), DT_BF16),
        .q_proj = roArg(op_contract.Rank.exact(2), DT_BF16),
        .x_rot = woArg(op_contract.Rank.exact(2), DT_BF16),
    }),
    .kernels = .init(.{ .metal = &.{fusion_gen.qsa_attn_gate_mul_rot_bf16_metal_fn} }),
    .dims = validateAttnGateMulRotDims,
};

pub const ATTN_GATE_MUL_ROT_BUNDLE: qs.KernelBundle = .{
    .fn_name_z = fusion_gen.qsa_attn_gate_mul_rot_bf16_metal_fn,
    .msl_source = fusion_gen.qsa_attn_gate_mul_rot_bf16_metal_msl,
    .math_mode = fusion_gen.qsa_attn_gate_mul_rot_bf16_metal_math_mode,
};

pub fn encodeAttnGateMulRotWithPso(
    enc: *qs.Encoder,
    pso: qs.Pipeline,
    spec: AttnGateMulRotSpec,
) prep.DispatchError!prep.DispatchResult {
    const facts: op_contract.Facts(AttnGateMulRotArg) = .init(.{
        .attn_out = spec.attn_out.facts(),
        .q_proj = spec.q_proj.facts(),
        .x_rot = spec.x_rot.facts(),
    });
    const v = try op_contract.validate(&ATTN_GATE_MUL_ROT_CONTRACT, .metal, &facts, {});
    if (pso.kernel_id != op_contract.kernelId(ATTN_GATE_MUL_ROT_BUNDLE.fn_name_z)) return error.UnvalidatedDispatch;
    if (pso.simd_width != prep.SIMD_WIDTH or pso.max_tg_threads < prep.SIMD_WIDTH) return error.OccupancyFloorFailed;

    const p: graphs.AttnGateMulRotParams = .{
        .m_rows = v.dims.m_rows,
        .q_stride = v.dims.q_stride,
    };
    const grid: [3]u32 = .{ H_COUNT, v.dims.m_rows, 1 };
    const tg: [3]u32 = .{ prep.SIMD_WIDTH, 1, 1 };

    try enc.bindPipeline(v.ticket(), pso);
    try enc.setTensorReadOnly(spec.attn_out, comptime prep.bufSlot(ROOT_GMR, "attn_out"));
    try enc.setTensorReadOnly(spec.q_proj, comptime prep.bufSlot(ROOT_GMR, "q_proj"));
    try enc.setTensor(spec.x_rot, comptime prep.bufSlot(ROOT_GMR, "x_rot"));
    try enc.setValue(graphs.AttnGateMulRotParams, &p, comptime prep.paramsSlot(ROOT_GMR));
    try enc.launchThreadgroups(v.ticket(), grid, tg);
    return .{
        .graph_name = prep.graphNameFromBundle(ATTN_GATE_MUL_ROT_BUNDLE),
        .grid = grid,
        .tg = tg,
        .metrics = .{
            .max_total_threads_per_threadgroup = pso.max_tg_threads,
            .thread_execution_width = pso.simd_width,
            .static_tg_memory_bytes = 0,
        },
    };
}

pub fn encodeAttnGateMulRot(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: AttnGateMulRotSpec,
) prep.DispatchError!prep.DispatchResult {
    if (dev.vt.kind != .metal) return error.UnsupportedOperation;
    const pso = try cache.getOrCompileBundle(dev, ATTN_GATE_MUL_ROT_BUNDLE);
    return encodeAttnGateMulRotWithPso(enc, pso, spec);
}

// ============================================================================
// 2. `tnx_attn_prep_from_joined_kraw` (`L60`) & `_idxq` (`L50`)
// ============================================================================

pub const AttnPrepJoinedConfig = struct {
    eps: f32 = 1e-6,
};

pub const AttnPrepJoinedDims = struct {
    seq_len: u32,
    eps_bits: u32,
};

fn extract2dOr3d(f: op_contract.ArgFacts) op_contract.Error!struct { rows: i32, cols: i32 } {
    if (f.ndim == 2) return .{ .rows = f.shape[0], .cols = f.shape[1] };
    if (f.ndim == 3 and f.shape[0] == 1) return .{ .rows = f.shape[1], .cols = f.shape[2] };
    return error.InvalidShape;
}

pub const AttnPrepJoinedKrawSpec = struct {
    /// `[S, 9856]` or `[1, S, 9856]` bf16 joined QKV+idx+kraw projection, 8B aligned.
    j_all: qs.Tensor,
    /// `[256]` bf16 Q RMSNorm weight, 8B aligned.
    qw: qs.Tensor,
    /// `[256]` bf16 K RMSNorm weight, 8B aligned.
    kw: qs.Tensor,
    /// `[S, 64]` or `[1, S, 64]` f32 precomputed `[cos(32), sin(32)]` RoPE angles, 4B aligned.
    angles: qs.Tensor,
    /// `[1, 16, S, 256]` bf16 normalized + RoPE Q, 8B aligned.
    oq: qs.Tensor,
    /// `[1, 2, S, 256]` bf16 normalized + RoPE K, 8B aligned.
    ok: qs.Tensor,
    /// `[1, 2, S, 256]` bf16 transposed V, 8B aligned.
    ov: qs.Tensor,
    /// `[1, S, 128]` or `[S, 128]` bf16 raw indexer K, 2B aligned.
    ok_raw: qs.Tensor,
    eps: f32 = 1e-6,
};

pub const AttnPrepJoinedKrawArg = enum(u8) { j_all, qw, kw, angles, oq, ok, ov, ok_raw };

const ROOT_PREP_KRAW = graphs.graph_qsa_attn_prep_joined_kraw_bf16.single;

fn validateAttnPrepJoinedKrawDims(
    facts: *const op_contract.Facts(AttnPrepJoinedKrawArg),
    cfg: AttnPrepJoinedConfig,
) op_contract.Error!op_contract.Need(AttnPrepJoinedKrawArg, AttnPrepJoinedDims) {
    if (!std.math.isFinite(cfg.eps) or cfg.eps < 0.0) return error.InvalidShape;
    const jf = facts.get(.j_all) orelse return error.InvalidShape;
    const qwf = facts.get(.qw) orelse return error.InvalidShape;
    const kwf = facts.get(.kw) orelse return error.InvalidShape;
    const angf = facts.get(.angles) orelse return error.InvalidShape;
    const oqf = facts.get(.oq) orelse return error.InvalidShape;
    const okf = facts.get(.ok) orelse return error.InvalidShape;
    const ovf = facts.get(.ov) orelse return error.InvalidShape;
    const krf = facts.get(.ok_raw) orelse return error.InvalidShape;

    const j_rc = try extract2dOr3d(jf);
    const s = try op_contract.checkedPosDimU32(j_rc.rows);
    if (s < MIN_S or s > MAX_S) return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(j_rc.cols) != JOINED_STRIDE) return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(qwf.shape[0]) != HEAD_DIM) return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(kwf.shape[0]) != HEAD_DIM) return error.InvalidShape;

    const ang_rc = try extract2dOr3d(angf);
    if (try op_contract.checkedPosDimU32(ang_rc.rows) != s or try op_contract.checkedPosDimU32(ang_rc.cols) != ROPE_DIM) {
        return error.InvalidShape;
    }

    if (oqf.shape[0] != 1 or oqf.shape[1] != H_COUNT or oqf.shape[2] != j_rc.rows or oqf.shape[3] != HEAD_DIM) return error.InvalidShape;
    if (okf.shape[0] != 1 or okf.shape[1] != HK_COUNT or okf.shape[2] != j_rc.rows or okf.shape[3] != HEAD_DIM) return error.InvalidShape;
    if (ovf.shape[0] != 1 or ovf.shape[1] != HK_COUNT or ovf.shape[2] != j_rc.rows or ovf.shape[3] != HEAD_DIM) return error.InvalidShape;
    const kr_rc = try extract2dOr3d(krf);
    if (kr_rc.rows != j_rc.rows or try op_contract.checkedPosDimU32(kr_rc.cols) != IDX_DIM) return error.InvalidShape;

    if (!op_contract.isByteOffsetAligned(jf, 8) or
        !op_contract.isByteOffsetAligned(qwf, 8) or
        !op_contract.isByteOffsetAligned(kwf, 8) or
        !op_contract.isByteOffsetAligned(angf, 4) or
        !op_contract.isByteOffsetAligned(oqf, 8) or
        !op_contract.isByteOffsetAligned(okf, 8) or
        !op_contract.isByteOffsetAligned(ovf, 8) or
        !op_contract.isByteOffsetAligned(krf, 2))
    {
        return error.InvalidShape;
    }

    return .{
        .dims = .{ .seq_len = s, .eps_bits = @bitCast(cfg.eps) },
        .elems = .init(.{
            .j_all = try op_contract.checkedMulU64(s, JOINED_STRIDE),
            .qw = HEAD_DIM,
            .kw = HEAD_DIM,
            .angles = try op_contract.checkedMulU64(s, ROPE_DIM),
            .oq = try op_contract.checkedMulU64(s, H_COUNT * HEAD_DIM),
            .ok = try op_contract.checkedMulU64(s, HK_COUNT * HEAD_DIM),
            .ov = try op_contract.checkedMulU64(s, HK_COUNT * HEAD_DIM),
            .ok_raw = try op_contract.checkedMulU64(s, IDX_DIM),
        }),
    };
}

pub const ATTN_PREP_JOINED_KRAW_CONTRACT: op_contract.OpContract(AttnPrepJoinedKrawArg, prep.Route, AttnPrepJoinedConfig, AttnPrepJoinedDims) = .{
    .args = .init(.{
        .j_all = roArg(op_contract.Rank.range(2, 3), DT_BF16),
        .qw = roArg(op_contract.Rank.exact(1), DT_BF16),
        .kw = roArg(op_contract.Rank.exact(1), DT_BF16),
        .angles = roArg(op_contract.Rank.range(2, 3), DT_F32),
        .oq = woArg(op_contract.Rank.exact(4), DT_BF16),
        .ok = woArg(op_contract.Rank.exact(4), DT_BF16),
        .ov = woArg(op_contract.Rank.exact(4), DT_BF16),
        .ok_raw = woArg(op_contract.Rank.range(2, 3), DT_BF16),
    }),
    .kernels = .init(.{ .metal = &.{fusion_gen.qsa_attn_prep_joined_kraw_bf16_metal_fn} }),
    .dims = validateAttnPrepJoinedKrawDims,
};

pub const ATTN_PREP_JOINED_KRAW_BUNDLE: qs.KernelBundle = .{
    .fn_name_z = fusion_gen.qsa_attn_prep_joined_kraw_bf16_metal_fn,
    .msl_source = fusion_gen.qsa_attn_prep_joined_kraw_bf16_metal_msl,
    .math_mode = fusion_gen.qsa_attn_prep_joined_kraw_bf16_metal_math_mode,
};

pub fn encodeAttnPrepJoinedKrawWithPso(
    enc: *qs.Encoder,
    pso: qs.Pipeline,
    spec: AttnPrepJoinedKrawSpec,
) prep.DispatchError!prep.DispatchResult {
    const facts: op_contract.Facts(AttnPrepJoinedKrawArg) = .init(.{
        .j_all = spec.j_all.facts(),
        .qw = spec.qw.facts(),
        .kw = spec.kw.facts(),
        .angles = spec.angles.facts(),
        .oq = spec.oq.facts(),
        .ok = spec.ok.facts(),
        .ov = spec.ov.facts(),
        .ok_raw = spec.ok_raw.facts(),
    });
    const v = try op_contract.validate(&ATTN_PREP_JOINED_KRAW_CONTRACT, .metal, &facts, .{ .eps = spec.eps });
    if (pso.kernel_id != op_contract.kernelId(ATTN_PREP_JOINED_KRAW_BUNDLE.fn_name_z)) return error.UnvalidatedDispatch;
    if (pso.simd_width != prep.SIMD_WIDTH or pso.max_tg_threads < 64) return error.OccupancyFloorFailed;

    const p: graphs.AttnPrepJoinedParams = .{
        .seq_len = v.dims.seq_len,
        .eps_bits = v.dims.eps_bits,
    };
    const grid: [3]u32 = .{ 21 * v.dims.seq_len, 1, 1 };
    const tg: [3]u32 = .{ 64, 1, 1 };

    try enc.bindPipeline(v.ticket(), pso);
    try enc.setTensorReadOnly(spec.j_all, comptime prep.bufSlot(ROOT_PREP_KRAW, "j_all"));
    try enc.setTensorReadOnly(spec.qw, comptime prep.bufSlot(ROOT_PREP_KRAW, "qw"));
    try enc.setTensorReadOnly(spec.kw, comptime prep.bufSlot(ROOT_PREP_KRAW, "kw"));
    try enc.setTensorReadOnly(spec.angles, comptime prep.bufSlot(ROOT_PREP_KRAW, "angles"));
    try enc.setTensor(spec.oq, comptime prep.bufSlot(ROOT_PREP_KRAW, "oq"));
    try enc.setTensor(spec.ok, comptime prep.bufSlot(ROOT_PREP_KRAW, "ok"));
    try enc.setTensor(spec.ov, comptime prep.bufSlot(ROOT_PREP_KRAW, "ov"));
    try enc.setTensor(spec.ok_raw, comptime prep.bufSlot(ROOT_PREP_KRAW, "ok_raw"));
    try enc.setValue(graphs.AttnPrepJoinedParams, &p, comptime prep.paramsSlot(ROOT_PREP_KRAW));
    try enc.launchThreadgroups(v.ticket(), grid, tg);
    return .{
        .graph_name = prep.graphNameFromBundle(ATTN_PREP_JOINED_KRAW_BUNDLE),
        .grid = grid,
        .tg = tg,
        .metrics = .{
            .max_total_threads_per_threadgroup = pso.max_tg_threads,
            .thread_execution_width = pso.simd_width,
            .static_tg_memory_bytes = graphs.ATTN_PREP_JOINED_SMEM_BYTES,
        },
    };
}

pub fn encodeAttnPrepJoinedKraw(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: AttnPrepJoinedKrawSpec,
) prep.DispatchError!prep.DispatchResult {
    if (dev.vt.kind != .metal) return error.UnsupportedOperation;
    const pso = try cache.getOrCompileBundle(dev, ATTN_PREP_JOINED_KRAW_BUNDLE);
    return encodeAttnPrepJoinedKrawWithPso(enc, pso, spec);
}

pub const AttnPrepJoinedKrawIdxQSpec = struct {
    j_all: qs.Tensor,
    qw: qs.Tensor,
    kw: qs.Tensor,
    angles: qs.Tensor,
    /// `[128]` bf16 indexer Q RMSNorm weight, 2B aligned.
    iqw: qs.Tensor,
    oq: qs.Tensor,
    ok: qs.Tensor,
    ov: qs.Tensor,
    ok_raw: qs.Tensor,
    /// `[1, 4, S, 128]` bf16 normalized + RoPE indexer Q, 2B aligned.
    oq_idx: qs.Tensor,
    eps: f32 = 1e-6,
};

pub const AttnPrepJoinedKrawIdxQArg = enum(u8) { j_all, qw, kw, angles, iqw, oq, ok, ov, ok_raw, oq_idx };

const ROOT_PREP_IDXQ = graphs.graph_qsa_attn_prep_joined_kraw_idxq_bf16.single;

fn validateAttnPrepJoinedKrawIdxQDims(
    facts: *const op_contract.Facts(AttnPrepJoinedKrawIdxQArg),
    cfg: AttnPrepJoinedConfig,
) op_contract.Error!op_contract.Need(AttnPrepJoinedKrawIdxQArg, AttnPrepJoinedDims) {
    if (!std.math.isFinite(cfg.eps) or cfg.eps < 0.0) return error.InvalidShape;
    const jf = facts.get(.j_all) orelse return error.InvalidShape;
    const qwf = facts.get(.qw) orelse return error.InvalidShape;
    const kwf = facts.get(.kw) orelse return error.InvalidShape;
    const angf = facts.get(.angles) orelse return error.InvalidShape;
    const iqwf = facts.get(.iqw) orelse return error.InvalidShape;
    const oqf = facts.get(.oq) orelse return error.InvalidShape;
    const okf = facts.get(.ok) orelse return error.InvalidShape;
    const ovf = facts.get(.ov) orelse return error.InvalidShape;
    const krf = facts.get(.ok_raw) orelse return error.InvalidShape;
    const oif = facts.get(.oq_idx) orelse return error.InvalidShape;

    const j_rc = try extract2dOr3d(jf);
    const s = try op_contract.checkedPosDimU32(j_rc.rows);
    if (s < MIN_S or s > MAX_S) return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(j_rc.cols) != JOINED_STRIDE) return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(qwf.shape[0]) != HEAD_DIM) return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(kwf.shape[0]) != HEAD_DIM) return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(iqwf.shape[0]) != IDX_DIM) return error.InvalidShape;

    const ang_rc = try extract2dOr3d(angf);
    if (try op_contract.checkedPosDimU32(ang_rc.rows) != s or try op_contract.checkedPosDimU32(ang_rc.cols) != ROPE_DIM) {
        return error.InvalidShape;
    }

    if (oqf.shape[0] != 1 or oqf.shape[1] != H_COUNT or oqf.shape[2] != j_rc.rows or oqf.shape[3] != HEAD_DIM) return error.InvalidShape;
    if (okf.shape[0] != 1 or okf.shape[1] != HK_COUNT or okf.shape[2] != j_rc.rows or okf.shape[3] != HEAD_DIM) return error.InvalidShape;
    if (ovf.shape[0] != 1 or ovf.shape[1] != HK_COUNT or ovf.shape[2] != j_rc.rows or ovf.shape[3] != HEAD_DIM) return error.InvalidShape;
    const kr_rc = try extract2dOr3d(krf);
    if (kr_rc.rows != j_rc.rows or try op_contract.checkedPosDimU32(kr_rc.cols) != IDX_DIM) return error.InvalidShape;
    if (oif.shape[0] != 1 or oif.shape[1] != IDX_HEADS or oif.shape[2] != j_rc.rows or oif.shape[3] != IDX_DIM) return error.InvalidShape;

    if (!op_contract.isByteOffsetAligned(jf, 8) or
        !op_contract.isByteOffsetAligned(qwf, 8) or
        !op_contract.isByteOffsetAligned(kwf, 8) or
        !op_contract.isByteOffsetAligned(angf, 4) or
        !op_contract.isByteOffsetAligned(iqwf, 2) or
        !op_contract.isByteOffsetAligned(oqf, 8) or
        !op_contract.isByteOffsetAligned(okf, 8) or
        !op_contract.isByteOffsetAligned(ovf, 8) or
        !op_contract.isByteOffsetAligned(krf, 2) or
        !op_contract.isByteOffsetAligned(oif, 2))
    {
        return error.InvalidShape;
    }

    return .{
        .dims = .{ .seq_len = s, .eps_bits = @bitCast(cfg.eps) },
        .elems = .init(.{
            .j_all = try op_contract.checkedMulU64(s, JOINED_STRIDE),
            .qw = HEAD_DIM,
            .kw = HEAD_DIM,
            .angles = try op_contract.checkedMulU64(s, ROPE_DIM),
            .iqw = IDX_DIM,
            .oq = try op_contract.checkedMulU64(s, H_COUNT * HEAD_DIM),
            .ok = try op_contract.checkedMulU64(s, HK_COUNT * HEAD_DIM),
            .ov = try op_contract.checkedMulU64(s, HK_COUNT * HEAD_DIM),
            .ok_raw = try op_contract.checkedMulU64(s, IDX_DIM),
            .oq_idx = try op_contract.checkedMulU64(s, IDX_HEADS * IDX_DIM),
        }),
    };
}

pub const ATTN_PREP_JOINED_KRAW_IDXQ_CONTRACT: op_contract.OpContract(AttnPrepJoinedKrawIdxQArg, prep.Route, AttnPrepJoinedConfig, AttnPrepJoinedDims) = .{
    .args = .init(.{
        .j_all = roArg(op_contract.Rank.range(2, 3), DT_BF16),
        .qw = roArg(op_contract.Rank.exact(1), DT_BF16),
        .kw = roArg(op_contract.Rank.exact(1), DT_BF16),
        .angles = roArg(op_contract.Rank.range(2, 3), DT_F32),
        .iqw = roArg(op_contract.Rank.exact(1), DT_BF16),
        .oq = woArg(op_contract.Rank.exact(4), DT_BF16),
        .ok = woArg(op_contract.Rank.exact(4), DT_BF16),
        .ov = woArg(op_contract.Rank.exact(4), DT_BF16),
        .ok_raw = woArg(op_contract.Rank.range(2, 3), DT_BF16),
        .oq_idx = woArg(op_contract.Rank.exact(4), DT_BF16),
    }),
    .kernels = .init(.{ .metal = &.{fusion_gen.qsa_attn_prep_joined_kraw_idxq_bf16_metal_fn} }),
    .dims = validateAttnPrepJoinedKrawIdxQDims,
};

pub const ATTN_PREP_JOINED_KRAW_IDXQ_BUNDLE: qs.KernelBundle = .{
    .fn_name_z = fusion_gen.qsa_attn_prep_joined_kraw_idxq_bf16_metal_fn,
    .msl_source = fusion_gen.qsa_attn_prep_joined_kraw_idxq_bf16_metal_msl,
    .math_mode = fusion_gen.qsa_attn_prep_joined_kraw_idxq_bf16_metal_math_mode,
};

pub fn encodeAttnPrepJoinedKrawIdxQWithPso(
    enc: *qs.Encoder,
    pso: qs.Pipeline,
    spec: AttnPrepJoinedKrawIdxQSpec,
) prep.DispatchError!prep.DispatchResult {
    const facts: op_contract.Facts(AttnPrepJoinedKrawIdxQArg) = .init(.{
        .j_all = spec.j_all.facts(),
        .qw = spec.qw.facts(),
        .kw = spec.kw.facts(),
        .angles = spec.angles.facts(),
        .iqw = spec.iqw.facts(),
        .oq = spec.oq.facts(),
        .ok = spec.ok.facts(),
        .ov = spec.ov.facts(),
        .ok_raw = spec.ok_raw.facts(),
        .oq_idx = spec.oq_idx.facts(),
    });
    const v = try op_contract.validate(&ATTN_PREP_JOINED_KRAW_IDXQ_CONTRACT, .metal, &facts, .{ .eps = spec.eps });
    if (pso.kernel_id != op_contract.kernelId(ATTN_PREP_JOINED_KRAW_IDXQ_BUNDLE.fn_name_z)) return error.UnvalidatedDispatch;
    if (pso.simd_width != prep.SIMD_WIDTH or pso.max_tg_threads < 64) return error.OccupancyFloorFailed;

    const p: graphs.AttnPrepJoinedParams = .{
        .seq_len = v.dims.seq_len,
        .eps_bits = v.dims.eps_bits,
    };
    const grid: [3]u32 = .{ 25 * v.dims.seq_len, 1, 1 };
    const tg: [3]u32 = .{ 64, 1, 1 };

    try enc.bindPipeline(v.ticket(), pso);
    try enc.setTensorReadOnly(spec.j_all, comptime prep.bufSlot(ROOT_PREP_IDXQ, "j_all"));
    try enc.setTensorReadOnly(spec.qw, comptime prep.bufSlot(ROOT_PREP_IDXQ, "qw"));
    try enc.setTensorReadOnly(spec.kw, comptime prep.bufSlot(ROOT_PREP_IDXQ, "kw"));
    try enc.setTensorReadOnly(spec.angles, comptime prep.bufSlot(ROOT_PREP_IDXQ, "angles"));
    try enc.setTensorReadOnly(spec.iqw, comptime prep.bufSlot(ROOT_PREP_IDXQ, "iqw"));
    try enc.setTensor(spec.oq, comptime prep.bufSlot(ROOT_PREP_IDXQ, "oq"));
    try enc.setTensor(spec.ok, comptime prep.bufSlot(ROOT_PREP_IDXQ, "ok"));
    try enc.setTensor(spec.ov, comptime prep.bufSlot(ROOT_PREP_IDXQ, "ov"));
    try enc.setTensor(spec.ok_raw, comptime prep.bufSlot(ROOT_PREP_IDXQ, "ok_raw"));
    try enc.setTensor(spec.oq_idx, comptime prep.bufSlot(ROOT_PREP_IDXQ, "oq_idx"));
    try enc.setValue(graphs.AttnPrepJoinedParams, &p, comptime prep.paramsSlot(ROOT_PREP_IDXQ));
    try enc.launchThreadgroups(v.ticket(), grid, tg);
    return .{
        .graph_name = prep.graphNameFromBundle(ATTN_PREP_JOINED_KRAW_IDXQ_BUNDLE),
        .grid = grid,
        .tg = tg,
        .metrics = .{
            .max_total_threads_per_threadgroup = pso.max_tg_threads,
            .thread_execution_width = pso.simd_width,
            .static_tg_memory_bytes = graphs.ATTN_PREP_JOINED_SMEM_BYTES,
        },
    };
}

pub fn encodeAttnPrepJoinedKrawIdxQ(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: AttnPrepJoinedKrawIdxQSpec,
) prep.DispatchError!prep.DispatchResult {
    if (dev.vt.kind != .metal) return error.UnsupportedOperation;
    const pso = try cache.getOrCompileBundle(dev, ATTN_PREP_JOINED_KRAW_IDXQ_BUNDLE);
    return encodeAttnPrepJoinedKrawIdxQWithPso(enc, pso, spec);
}

test "qsa/verify_attn_epi: L33/L60/L50 domain boundaries, alignment, and PSO guards" {
    // L33 accept boundaries & reject M=0, M=33, bad stride.
    for ([_]usize{ MIN_M, 3, 8, MAX_M }) |m| {
        for ([_]usize{ STANDALONE_Q_STRIDE, JOINED_STRIDE }) |qs_val| {
            const ok: op_contract.Facts(AttnGateMulRotArg) = .init(.{
                .attn_out = prep.makeFakeFacts(&.{ 1, H_COUNT, m, HEAD_DIM }, .bfloat16, 1),
                .q_proj = prep.makeFakeFacts(&.{ m, qs_val }, .bfloat16, 2),
                .x_rot = prep.makeFakeFacts(&.{ m, OUT_DIM }, .bfloat16, 3),
            });
            const v = try op_contract.validate(&ATTN_GATE_MUL_ROT_CONTRACT, .metal, &ok, {});
            try std.testing.expectEqual(@as(u32, @intCast(m)), v.dims.m_rows);
            try std.testing.expectEqual(@as(u32, @intCast(qs_val)), v.dims.q_stride);
        }
    }
    const bad_m33: op_contract.Facts(AttnGateMulRotArg) = .init(.{
        .attn_out = prep.makeFakeFacts(&.{ 1, H_COUNT, MAX_M + 1, HEAD_DIM }, .bfloat16, 1),
        .q_proj = prep.makeFakeFacts(&.{ MAX_M + 1, JOINED_STRIDE }, .bfloat16, 2),
        .x_rot = prep.makeFakeFacts(&.{ MAX_M + 1, OUT_DIM }, .bfloat16, 3),
    });
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&ATTN_GATE_MUL_ROT_CONTRACT, .metal, &bad_m33, {}));

    // L33 rejects unserved q_stride and 4B-only alignment on 8B vector buffers.
    const bad_stride: op_contract.Facts(AttnGateMulRotArg) = .init(.{
        .attn_out = prep.makeFakeFacts(&.{ 1, H_COUNT, 3, HEAD_DIM }, .bfloat16, 1),
        .q_proj = prep.makeFakeFacts(&.{ 3, 4096 }, .bfloat16, 2),
        .x_rot = prep.makeFakeFacts(&.{ 3, OUT_DIM }, .bfloat16, 3),
    });
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&ATTN_GATE_MUL_ROT_CONTRACT, .metal, &bad_stride, {}));
    var bad_align = bad_stride;
    bad_align.set(.q_proj, prep.makeFakeFacts(&.{ 3, JOINED_STRIDE }, .bfloat16, 2));
    var af_unaligned = prep.makeFakeFacts(&.{ 1, H_COUNT, 3, HEAD_DIM }, .bfloat16, 1);
    af_unaligned.byte_offset = 4;
    bad_align.set(.attn_out, af_unaligned);
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&ATTN_GATE_MUL_ROT_CONTRACT, .metal, &bad_align, {}));

    // L60 & L50 accept S=1..32, reject S=33 and bad joined stride.
    for ([_]usize{ MIN_S, 3, 8, MAX_S }) |s| {
        const ok60: op_contract.Facts(AttnPrepJoinedKrawArg) = .init(.{
            .j_all = prep.makeFakeFacts(&.{ s, JOINED_STRIDE }, .bfloat16, 1),
            .qw = prep.makeFakeFacts(&.{HEAD_DIM}, .bfloat16, 2),
            .kw = prep.makeFakeFacts(&.{HEAD_DIM}, .bfloat16, 3),
            .angles = prep.makeFakeFacts(&.{ s, ROPE_DIM }, .float32, 4),
            .oq = prep.makeFakeFacts(&.{ 1, H_COUNT, s, HEAD_DIM }, .bfloat16, 5),
            .ok = prep.makeFakeFacts(&.{ 1, HK_COUNT, s, HEAD_DIM }, .bfloat16, 6),
            .ov = prep.makeFakeFacts(&.{ 1, HK_COUNT, s, HEAD_DIM }, .bfloat16, 7),
            .ok_raw = prep.makeFakeFacts(&.{ 1, s, IDX_DIM }, .bfloat16, 8),
        });
        _ = try op_contract.validate(&ATTN_PREP_JOINED_KRAW_CONTRACT, .metal, &ok60, .{});

        const ok50: op_contract.Facts(AttnPrepJoinedKrawIdxQArg) = .init(.{
            .j_all = prep.makeFakeFacts(&.{ s, JOINED_STRIDE }, .bfloat16, 1),
            .qw = prep.makeFakeFacts(&.{HEAD_DIM}, .bfloat16, 2),
            .kw = prep.makeFakeFacts(&.{HEAD_DIM}, .bfloat16, 3),
            .angles = prep.makeFakeFacts(&.{ s, ROPE_DIM }, .float32, 4),
            .iqw = prep.makeFakeFacts(&.{IDX_DIM}, .bfloat16, 5),
            .oq = prep.makeFakeFacts(&.{ 1, H_COUNT, s, HEAD_DIM }, .bfloat16, 6),
            .ok = prep.makeFakeFacts(&.{ 1, HK_COUNT, s, HEAD_DIM }, .bfloat16, 7),
            .ov = prep.makeFakeFacts(&.{ 1, HK_COUNT, s, HEAD_DIM }, .bfloat16, 8),
            .ok_raw = prep.makeFakeFacts(&.{ 1, s, IDX_DIM }, .bfloat16, 9),
            .oq_idx = prep.makeFakeFacts(&.{ 1, IDX_HEADS, s, IDX_DIM }, .bfloat16, 10),
        });
        _ = try op_contract.validate(&ATTN_PREP_JOINED_KRAW_IDXQ_CONTRACT, .metal, &ok50, .{});
    }

    const bad_s33: op_contract.Facts(AttnPrepJoinedKrawArg) = .init(.{
        .j_all = prep.makeFakeFacts(&.{ MAX_S + 1, JOINED_STRIDE }, .bfloat16, 1),
        .qw = prep.makeFakeFacts(&.{HEAD_DIM}, .bfloat16, 2),
        .kw = prep.makeFakeFacts(&.{HEAD_DIM}, .bfloat16, 3),
        .angles = prep.makeFakeFacts(&.{ MAX_S + 1, ROPE_DIM }, .float32, 4),
        .oq = prep.makeFakeFacts(&.{ 1, H_COUNT, MAX_S + 1, HEAD_DIM }, .bfloat16, 5),
        .ok = prep.makeFakeFacts(&.{ 1, HK_COUNT, MAX_S + 1, HEAD_DIM }, .bfloat16, 6),
        .ov = prep.makeFakeFacts(&.{ 1, HK_COUNT, MAX_S + 1, HEAD_DIM }, .bfloat16, 7),
        .ok_raw = prep.makeFakeFacts(&.{ 1, MAX_S + 1, IDX_DIM }, .bfloat16, 8),
    });
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&ATTN_PREP_JOINED_KRAW_CONTRACT, .metal, &bad_s33, .{}));

    // Wrong PSO kernel_id rejected fail-closed before binding.
    var dummy_enc: qs.Encoder = undefined;
    var wrong_pso: qs.Pipeline = undefined;
    wrong_pso.max_tg_threads = 256;
    wrong_pso.simd_width = 32;
    wrong_pso.kernel_id = op_contract.kernelId(ATTN_PREP_JOINED_KRAW_BUNDLE.fn_name_z);
    const t = struct {
        fn make(shape: []const i32, dt: qs.DType, id: usize) qs.Tensor {
            return qs.Tensor.initContiguous(@ptrFromInt(id * 4096), 0, null, shape, dt) catch unreachable;
        }
    }.make;
    try std.testing.expectError(
        error.UnvalidatedDispatch,
        encodeAttnGateMulRotWithPso(&dummy_enc, wrong_pso, .{
            .attn_out = t(&.{ 1, H_COUNT, 3, HEAD_DIM }, .bfloat16, 1),
            .q_proj = t(&.{ 3, JOINED_STRIDE }, .bfloat16, 2),
            .x_rot = t(&.{ 3, OUT_DIM }, .bfloat16, 3),
        }),
    );
}
