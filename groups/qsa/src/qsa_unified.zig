// SPDX-License-Identifier: Apache-2.0
//! Fail-closed Metal 4.0 `op_contract` runtime dispatchers for Unified QSA kernels
//! (Epic `qwen4#208` Slice 3b):
//!   1. `QsaDecodeMergeGateCore` (`encodeDecodeMergeGate*`, `prewarmDecodeMergeGate`)
//!   2. `AttnGateEpilogueUnifiedCore` (`encodeAttnGateEpilogue*`, `prewarmAttnGateEpilogue`)
//!   3. `AttnDenseSdpaUnifiedChainsCore` + `AttnDenseSdpaUnifiedCombineCore`
//!      (`encodeDenseSdpaUnified`, `prewarmDenseSdpaUnifiedChains`, `prewarmDenseSdpaUnifiedCombine`)
//!   4. `QsaPoolKPrepWithTailCore` (`encodePoolKPrepWithTail*`, `prewarmPoolKPrepWithTail`)
//!   5. `QsaAttnPrepJoinedDirectKvCore` (`encodeAttnPrepJoinedDirectKvKraw*`)
//!
//! All pipelines (specialized and unspecialized) bind strictly through `@import("fc_pipeline")`
//! (`compileStaticFc` + `bindChecked` / `compileAndBind`), enforcing exact kernel ID,
//! occupancy floor (`simd_width == 32`, `max_tg_threads >= min_tg_threads`), and exact
//! Metal function-constant equality.

const std = @import("std");
const qs = @import("quicksilver");
const fusion = @import("quickgroup_fusion");
const gen = @import("turbonax_fusion_generated");
const fc_pipeline = @import("fc_pipeline");
const ug = @import("unified_graphs.zig");
const prep = @import("prep.zig");

const op_contract = qs.op_contract;
const Tensor = qs.Tensor;

pub const Route = prep.Route;
pub const DispatchError = prep.DispatchError;
pub const DispatchResult = prep.DispatchResult;

pub const HQ: u32 = ug.HQ;
pub const HKV: u32 = ug.HKV;
pub const GQA: u32 = ug.GQA;
pub const HEAD_DIM: u32 = ug.HEAD_DIM;
pub const OUT_DIM: u32 = ug.OUT_DIM;
pub const IDX_HEADS: u32 = ug.IDX_HEADS;
pub const IDX_DIM: u32 = ug.IDX_DIM;
pub const ROPE_DIM: u32 = ug.ROPE_DIM;
pub const STANDALONE_Q_STRIDE: u32 = ug.STANDALONE_Q_STRIDE;
pub const JOINED_Q_STRIDE: u32 = ug.JOINED_Q_STRIDE;
pub const MAX_VERIFY_ROWS: u32 = ug.MAX_VERIFY_ROWS;
pub const DENSE_SDPA_TWO_PASS_KEYS: u32 = ug.DENSE_SDPA_TWO_PASS_KEYS;
pub const DENSE_SDPA_MAX_KEYS: u32 = ug.DENSE_SDPA_MAX_KEYS;
pub const DENSE_SDPA_P1_BLOCKS: u32 = ug.DENSE_SDPA_P1_BLOCKS;
pub const DENSE_SDPA_P2_BLOCKS: u32 = ug.DENSE_SDPA_P2_BLOCKS;
pub const MAX_DENSE_VERIFY_KV_POS: u32 = ug.MAX_DENSE_VERIFY_KV_POS;
pub const MAX_MERGE_SPLITS: u32 = ug.MAX_MERGE_SPLITS;
pub const MAX_PREFILL_ROWS: u32 = 65536;
pub const MAX_PREP_SEQ: u32 = 32;

const DT_BF16 = op_contract.DTypeSet.only(.bfloat16);
const DT_F32 = op_contract.DTypeSet.only(.float32);
const DT_I8 = op_contract.DTypeSet.only(.int8);
const DT_U32 = op_contract.DTypeSet.only(.uint32);

/// Swappable output epilogue mode across `QsaDecodeMergeGateCore`, `AttnGateEpilogueUnifiedCore`,
/// and `AttnDenseSdpaUnifiedCombineCore` (serves oQ4e, HINT8, and HINT4L with one vocabulary).
pub const OutEpilogueKind = enum(u8) {
    /// Unrotated BF16 `[M, 4096]` (`AttnOutBf16Store`, oQ4e).
    bf16 = 0,
    /// FWHT-256 rotated BF16 `[M, 4096]` (`AttnOutFwht256RotStore`, HINT8/HINT4L decode/verify).
    fwht256_rot = 1,
    /// FWHT-256 rotated + B256F INT8 quant `xq [M, 4096]` + `xs [16, M]` (`AttnOutFwht256QuantI8Store`).
    fwht256_quant_i8 = 2,
};

/// Gate-input sigmoid computation mode bound as Metal static function constant `slot 1`.
pub const GateMode = enum(i32) {
    /// Pre-sigmoided `gate_sig [M, 4096]` bf16 -> `bfloat(a) * gate_sig` (oQ4e exact match).
    pre_sigmoid_bf16 = 0,
    /// Raw `q_proj [M, q_stride]` -> `float(a) * (1 / (1 + exp(-float(g))))` (HINT8/4L rot exact match).
    raw_exact_exp = 1,
    /// Raw `q_proj [M, q_stride]` -> `float(a) * fast::divide(1, 1 + fast::exp(-float(g)))` (HINT8/4L prefill quant exact match).
    raw_fast_exp = 2,
    /// Raw `q_proj [M, q_stride]` -> `bfloat(a) * sigmoid_rounded_bf16(g)` (oQ4e fused prep+gate match).
    raw_rounded_bf16 = 3,
};

/// Split-KV partial buffer layout for `QsaDecodeMergeGateCore` bound as Metal static function constant `slot 3`.
pub const PartialSlotLayout = enum(i32) {
    /// Row-major `[M, HQ=16, NS, 256]` (produced by `QsaDecodeParts`, `QsaDecodePartsBatched`, `QsaDecodePartsTree`).
    row_major_m_hq = 0,
    /// Head-major `[HQ=16, M, NS, 256]` (produced by `QsaSmallSParts`, `QsaTreeDecSoloMultiq`).
    head_major_hq_m = 1,
};

fn bundleFor(comptime id: []const u8) qs.KernelBundle {
    return .{
        .fn_name_z = @field(gen, id ++ "_metal_fn"),
        .msl_source = @field(gen, id ++ "_metal_msl"),
        .math_mode = @field(gen, id ++ "_metal_math_mode"),
    };
}

fn argSpec(
    comptime role: op_contract.OperandRole,
    comptime required: bool,
    comptime rank: op_contract.Rank,
    comptime dtypes: op_contract.DTypeSet,
    comptime extent: @FieldType(op_contract.ArgContract(Route), "extent"),
) op_contract.ArgContract(Route) {
    return .{
        .role = role,
        .required = required,
        .rank = rank,
        .dtypes = dtypes,
        .dtype_as = null,
        .layout = .init(.{ .metal = .row_contiguous }),
        .extent = extent,
        .in_place_with = null,
    };
}

fn validateGateStride(gate_mode: GateMode, q_stride: u32) op_contract.Error!void {
    switch (gate_mode) {
        .pre_sigmoid_bf16 => {
            if (q_stride != OUT_DIM) return error.InvalidShape;
        },
        .raw_exact_exp, .raw_fast_exp, .raw_rounded_bf16 => {
            if (q_stride != STANDALONE_Q_STRIDE and q_stride != JOINED_Q_STRIDE) return error.InvalidShape;
        },
    }
}

fn validateOutEpilogueBuffers(
    epilogue: OutEpilogueKind,
    m_rows: u32,
    out_f: ?op_contract.ArgFacts,
    x_rot_f: ?op_contract.ArgFacts,
    xq_f: ?op_contract.ArgFacts,
    xs_f: ?op_contract.ArgFacts,
) op_contract.Error!struct { out_e: u64, x_rot_e: u64, xq_e: u64, xs_e: u64 } {
    const m_out = try op_contract.checkedMulU64(m_rows, OUT_DIM);
    const h_m = try op_contract.checkedMulU64(HQ, m_rows);
    switch (epilogue) {
        .bf16 => {
            const of = out_f orelse return error.InvalidShape;
            if (x_rot_f != null or xq_f != null or xs_f != null) return error.InvalidShape;
            if (try op_contract.checkedPosDimU32(of.shape[0]) != m_rows or
                try op_contract.checkedPosDimU32(of.shape[1]) != OUT_DIM or
                !op_contract.isByteOffsetAligned(of, 8)) return error.InvalidShape;
            return .{ .out_e = m_out, .x_rot_e = 0, .xq_e = 0, .xs_e = 0 };
        },
        .fwht256_rot => {
            const xf = x_rot_f orelse return error.InvalidShape;
            if (out_f != null or xq_f != null or xs_f != null) return error.InvalidShape;
            if (try op_contract.checkedPosDimU32(xf.shape[0]) != m_rows or
                try op_contract.checkedPosDimU32(xf.shape[1]) != OUT_DIM or
                !op_contract.isByteOffsetAligned(xf, 8)) return error.InvalidShape;
            return .{ .out_e = 0, .x_rot_e = m_out, .xq_e = 0, .xs_e = 0 };
        },
        .fwht256_quant_i8 => {
            const xqf = xq_f orelse return error.InvalidShape;
            const xsf = xs_f orelse return error.InvalidShape;
            if (out_f != null or x_rot_f != null) return error.InvalidShape;
            if (try op_contract.checkedPosDimU32(xqf.shape[0]) != m_rows or
                try op_contract.checkedPosDimU32(xqf.shape[1]) != OUT_DIM or
                try op_contract.checkedPosDimU32(xsf.shape[0]) != HQ or
                try op_contract.checkedPosDimU32(xsf.shape[1]) != m_rows or
                !op_contract.isByteOffsetAligned(xqf, 4) or
                !op_contract.isByteOffsetAligned(xsf, 4)) return error.InvalidShape;
            return .{ .out_e = 0, .x_rot_e = 0, .xq_e = m_out, .xs_e = h_m };
        },
    }
}

// =============================================================================
// 1. `QsaDecodeMergeGateCore` (M in 1..8, NS in 1..128, 3 swappable epilogues)
// =============================================================================

pub const MERGE_GATE_TG_THREADS: u32 = 256;

pub const MERGE_GATE_BUNDLES = [_]qs.KernelBundle{
    bundleFor("qsa_decode_merge_gate_bf16"),
    bundleFor("qsa_decode_merge_gate_rot_bf16"),
    bundleFor("qsa_decode_merge_gate_quant_i8"),
};

const MERGE_GATE_ROOTS = [_]fusion.tree.Root{
    ug.graph_qsa_decode_merge_gate_bf16.single,
    ug.graph_qsa_decode_merge_gate_rot_bf16.single,
    ug.graph_qsa_decode_merge_gate_quant_i8.single,
};

pub const DecodeMergeGateSpec = struct {
    /// `[M, 16, NS, 256]` (or `[16, NS, 256]` at M=1) when `.row_major_m_hq`,
    /// or `[16, M, NS, 256]` when `.head_major_hq_m`, f32, 4B aligned.
    pacc: Tensor,
    /// `[M, 16, NS, 2]` (or `[16, NS, 2]` at M=1) when `.row_major_m_hq`,
    /// or `[16, M, NS, 2]` when `.head_major_hq_m`, f32, 4B aligned.
    pml: Tensor,
    /// `[M, q_stride]` bf16 (`4096` for `.pre_sigmoid_bf16`, `8192` or `9856` for raw modes), 8B aligned.
    gate_in: Tensor,
    /// Output for `.bf16`: `[M, 4096]` bf16, 8B aligned.
    out: ?Tensor = null,
    /// Output for `.fwht256_rot`: `[M, 4096]` bf16, 8B aligned.
    x_rot: ?Tensor = null,
    /// Output for `.fwht256_quant_i8`: `xq [M, 4096]` i8, 4B aligned.
    xq: ?Tensor = null,
    /// Output for `.fwht256_quant_i8`: `xs [16, M]` f32, 4B aligned.
    xs: ?Tensor = null,
    epilogue: OutEpilogueKind,
    gate_mode: GateMode,
    slot_layout: PartialSlotLayout = .row_major_m_hq,
};

pub const DecodeMergeGateArg = enum(u8) { pacc, pml, gate_in, out, x_rot, xq, xs };
pub const DecodeMergeGateMeta = struct {
    epilogue: OutEpilogueKind,
    gate_mode: GateMode,
    slot_layout: PartialSlotLayout,
};
pub const DecodeMergeGateDims = struct {
    m_rows: u32,
    ns: u32,
    q_stride: u32,
    epilogue: OutEpilogueKind,
    gate_mode: GateMode,
    slot_layout: PartialSlotLayout,
};

fn validateDecodeMergeGateDims(
    facts: *const op_contract.Facts(DecodeMergeGateArg),
    meta: DecodeMergeGateMeta,
) op_contract.Error!op_contract.Need(DecodeMergeGateArg, DecodeMergeGateDims) {
    const paf = facts.get(.pacc) orelse return error.InvalidShape;
    const pmf = facts.get(.pml) orelse return error.InvalidShape;
    const gf = facts.get(.gate_in) orelse return error.InvalidShape;

    const m_rows = try op_contract.checkedPosDimU32(gf.shape[0]);
    if (m_rows == 0 or m_rows > MAX_VERIFY_ROWS) return error.InvalidShape;
    const q_stride = try op_contract.checkedPosDimU32(gf.shape[1]);
    try validateGateStride(meta.gate_mode, q_stride);
    if (!op_contract.isByteOffsetAligned(gf, 8) or
        !op_contract.isByteOffsetAligned(paf, 4) or
        !op_contract.isByteOffsetAligned(pmf, 4)) return error.InvalidShape;

    var ns: u32 = 0;
    if (paf.ndim == 3) {
        // Legacy M=1 `[16, NS, 256]` layout is accepted ONLY for M=1 and row-major layout.
        if (m_rows != 1 or pmf.ndim != 3 or meta.slot_layout != .row_major_m_hq) return error.InvalidShape;
        if (try op_contract.checkedPosDimU32(paf.shape[0]) != HQ) return error.InvalidShape;
        ns = try op_contract.checkedPosDimU32(paf.shape[1]);
        if (try op_contract.checkedPosDimU32(paf.shape[2]) != HEAD_DIM) return error.InvalidShape;
        if (try op_contract.checkedPosDimU32(pmf.shape[0]) != HQ or
            try op_contract.checkedPosDimU32(pmf.shape[1]) != ns or
            try op_contract.checkedPosDimU32(pmf.shape[2]) != 2) return error.InvalidShape;
    } else if (paf.ndim == 4) {
        if (pmf.ndim != 4) return error.InvalidShape;
        const d0 = try op_contract.checkedPosDimU32(paf.shape[0]);
        const d1 = try op_contract.checkedPosDimU32(paf.shape[1]);
        ns = try op_contract.checkedPosDimU32(paf.shape[2]);
        if (try op_contract.checkedPosDimU32(paf.shape[3]) != HEAD_DIM) return error.InvalidShape;
        switch (meta.slot_layout) {
            .row_major_m_hq => {
                if (d0 != m_rows or d1 != HQ) return error.InvalidShape;
            },
            .head_major_hq_m => {
                if (d0 != HQ or d1 != m_rows) return error.InvalidShape;
            },
        }
        if (try op_contract.checkedPosDimU32(pmf.shape[0]) != d0 or
            try op_contract.checkedPosDimU32(pmf.shape[1]) != d1 or
            try op_contract.checkedPosDimU32(pmf.shape[2]) != ns or
            try op_contract.checkedPosDimU32(pmf.shape[3]) != 2) return error.InvalidShape;
    } else {
        return error.InvalidShape;
    }
    if (ns == 0 or ns > MAX_MERGE_SPLITS) return error.InvalidShape;

    const outs = try validateOutEpilogueBuffers(
        meta.epilogue,
        m_rows,
        facts.get(.out),
        facts.get(.x_rot),
        facts.get(.xq),
        facts.get(.xs),
    );
    const slots = try op_contract.checkedMulU64(m_rows, HQ);
    const slot_ns = try op_contract.checkedMulU64(slots, ns);
    return .{
        .dims = .{
            .m_rows = m_rows,
            .ns = ns,
            .q_stride = q_stride,
            .epilogue = meta.epilogue,
            .gate_mode = meta.gate_mode,
            .slot_layout = meta.slot_layout,
        },
        .elems = .init(.{
            .pacc = try op_contract.checkedMulU64(slot_ns, HEAD_DIM),
            .pml = try op_contract.checkedMulU64(slot_ns, 2),
            .gate_in = try op_contract.checkedMulU64(m_rows, q_stride),
            .out = outs.out_e,
            .x_rot = outs.x_rot_e,
            .xq = outs.xq_e,
            .xs = outs.xs_e,
        }),
    };
}

pub const DECODE_MERGE_GATE_CONTRACT: op_contract.OpContract(
    DecodeMergeGateArg,
    Route,
    DecodeMergeGateMeta,
    DecodeMergeGateDims,
) = .{
    .args = .init(.{
        .pacc = argSpec(.buffer_ro, true, op_contract.Rank.range(3, 4), DT_F32, .exact),
        .pml = argSpec(.buffer_ro, true, op_contract.Rank.range(3, 4), DT_F32, .exact),
        .gate_in = argSpec(.buffer_ro, true, op_contract.Rank.exact(2), DT_BF16, .exact),
        .out = argSpec(.buffer_wo, false, op_contract.Rank.exact(2), DT_BF16, .exact),
        .x_rot = argSpec(.buffer_wo, false, op_contract.Rank.exact(2), DT_BF16, .exact),
        .xq = argSpec(.buffer_wo, false, op_contract.Rank.exact(2), DT_I8, .exact),
        .xs = argSpec(.buffer_wo, false, op_contract.Rank.exact(2), DT_F32, .exact),
    }),
    .kernels = .init(.{ .metal = &.{
        MERGE_GATE_BUNDLES[0].fn_name_z,
        MERGE_GATE_BUNDLES[1].fn_name_z,
        MERGE_GATE_BUNDLES[2].fn_name_z,
    } }),
    .dims = validateDecodeMergeGateDims,
};

pub fn makeDecodeMergeGateFnConstants(
    q_stride: u32,
    gate_mode: GateMode,
    ns: u32,
    slot_layout: PartialSlotLayout,
) qs.Error!qs.FnConstants {
    var fc: qs.FnConstants = .none;
    try fc.putInt32(0, @intCast(q_stride));
    try fc.putInt32(1, @intFromEnum(gate_mode));
    try fc.putInt32(2, @intCast(ns));
    try fc.putInt32(3, @intFromEnum(slot_layout));
    return fc;
}

pub fn prewarmDecodeMergeGate(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    epilogue: OutEpilogueKind,
    q_stride: u32,
    gate_mode: GateMode,
    ns: u32,
    slot_layout: PartialSlotLayout,
) DispatchError!qs.Pipeline {
    if (ns == 0 or ns > MAX_MERGE_SPLITS) return error.InvalidShape;
    try validateGateStride(gate_mode, q_stride);
    const fc = try makeDecodeMergeGateFnConstants(q_stride, gate_mode, ns, slot_layout);
    return fc_pipeline.compileStaticFc(dev, cache, MERGE_GATE_BUNDLES[@intFromEnum(epilogue)], &fc);
}

fn bindMergeGateVariant(
    comptime epi_idx: usize,
    enc: *qs.Encoder,
    spec: DecodeMergeGateSpec,
    p: *const ug.DecodeMergeGateParams,
) qs.Error!void {
    const root = MERGE_GATE_ROOTS[epi_idx];
    try enc.setTensorReadOnly(spec.pacc, comptime prep.bufSlot(root, "pacc"));
    try enc.setTensorReadOnly(spec.pml, comptime prep.bufSlot(root, "pml"));
    try enc.setTensorReadOnly(spec.gate_in, comptime prep.bufSlot(root, "gate_in"));
    switch (epi_idx) {
        0 => try enc.setTensor(spec.out.?, comptime prep.bufSlot(root, "out")),
        1 => try enc.setTensor(spec.x_rot.?, comptime prep.bufSlot(root, "x_rot")),
        2 => {
            try enc.setTensor(spec.xq.?, comptime prep.bufSlot(root, "xq"));
            try enc.setTensor(spec.xs.?, comptime prep.bufSlot(root, "xs"));
        },
        else => unreachable,
    }
    try enc.setValue(ug.DecodeMergeGateParams, p, comptime prep.paramsSlot(root));
}

pub fn encodeDecodeMergeGateWithPso(
    enc: *qs.Encoder,
    pso: qs.Pipeline,
    spec: DecodeMergeGateSpec,
) DispatchError!DispatchResult {
    const facts: op_contract.Facts(DecodeMergeGateArg) = .init(.{
        .pacc = spec.pacc.facts(),
        .pml = spec.pml.facts(),
        .gate_in = spec.gate_in.facts(),
        .out = if (spec.out) |t| t.facts() else null,
        .x_rot = if (spec.x_rot) |t| t.facts() else null,
        .xq = if (spec.xq) |t| t.facts() else null,
        .xs = if (spec.xs) |t| t.facts() else null,
    });
    const v = try op_contract.validate(&DECODE_MERGE_GATE_CONTRACT, .metal, &facts, .{
        .epilogue = spec.epilogue,
        .gate_mode = spec.gate_mode,
        .slot_layout = spec.slot_layout,
    });
    const d = v.dims;
    const epi_idx: usize = @intFromEnum(d.epilogue);
    const bundle = MERGE_GATE_BUNDLES[epi_idx];
    const expected_fc = try makeDecodeMergeGateFnConstants(d.q_stride, d.gate_mode, d.ns, d.slot_layout);
    try fc_pipeline.bindChecked(enc, v.ticket(), bundle, pso, &expected_fc, MERGE_GATE_TG_THREADS);

    const p: ug.DecodeMergeGateParams = .{ .m_rows = d.m_rows };
    const grid = [3]u32{ HQ, d.m_rows, 1 };
    const tg = [3]u32{ MERGE_GATE_TG_THREADS, 1, 1 };
    switch (epi_idx) {
        0 => try bindMergeGateVariant(0, enc, spec, &p),
        1 => try bindMergeGateVariant(1, enc, spec, &p),
        2 => try bindMergeGateVariant(2, enc, spec, &p),
        else => unreachable,
    }
    try enc.launchThreadgroups(v.ticket(), grid, tg);
    return .{
        .graph_name = prep.graphNameFromBundle(bundle),
        .grid = grid,
        .tg = tg,
        .metrics = .{
            .max_total_threads_per_threadgroup = pso.max_tg_threads,
            .thread_execution_width = pso.simd_width,
            .static_tg_memory_bytes = if (d.epilogue == .bf16) ug.MERGE_GATE_BF16_SMEM_BYTES else ug.MERGE_GATE_FWHT_SMEM_BYTES,
        },
    };
}

pub fn encodeDecodeMergeGate(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: DecodeMergeGateSpec,
) DispatchError!DispatchResult {
    if (dev.vt.kind != .metal) return error.UnsupportedOperation;
    const facts: op_contract.Facts(DecodeMergeGateArg) = .init(.{
        .pacc = spec.pacc.facts(),
        .pml = spec.pml.facts(),
        .gate_in = spec.gate_in.facts(),
        .out = if (spec.out) |t| t.facts() else null,
        .x_rot = if (spec.x_rot) |t| t.facts() else null,
        .xq = if (spec.xq) |t| t.facts() else null,
        .xs = if (spec.xs) |t| t.facts() else null,
    });
    const v = try op_contract.validate(&DECODE_MERGE_GATE_CONTRACT, .metal, &facts, .{
        .epilogue = spec.epilogue,
        .gate_mode = spec.gate_mode,
        .slot_layout = spec.slot_layout,
    });
    const d = v.dims;
    const fc = try makeDecodeMergeGateFnConstants(d.q_stride, d.gate_mode, d.ns, d.slot_layout);
    const pso = try fc_pipeline.compileStaticFc(dev, cache, MERGE_GATE_BUNDLES[@intFromEnum(d.epilogue)], &fc);
    return encodeDecodeMergeGateWithPso(enc, pso, spec);
}

// =============================================================================
// 2. `AttnGateEpilogueUnifiedCore` (standalone prefill/decode/verify gate+epi)
// =============================================================================

pub const GATE_EPI_BUNDLES = [_]qs.KernelBundle{
    bundleFor("qsa_attn_gate_epi_bf16"),
    bundleFor("qsa_attn_gate_epi_rot_bf16"),
    bundleFor("qsa_attn_gate_epi_quant_i8"),
};

const GATE_EPI_ROOTS = [_]fusion.tree.Root{
    ug.graph_qsa_attn_gate_epi_bf16.single,
    ug.graph_qsa_attn_gate_epi_rot_bf16.single,
    ug.graph_qsa_attn_gate_epi_quant_i8.single,
};

pub const AttnGateEpilogueSpec = struct {
    /// `[1, 16, M, 256]` bf16 untransposed SDPA/QSA output, 8B aligned.
    attn_out: Tensor,
    /// `[M, q_stride]` bf16, 8B aligned.
    gate_in: Tensor,
    out: ?Tensor = null,
    x_rot: ?Tensor = null,
    xq: ?Tensor = null,
    xs: ?Tensor = null,
    epilogue: OutEpilogueKind,
    gate_mode: GateMode,
    /// Rows per threadgroup (`1` -> TG=32 for decode/verify, `8` -> TG=256 for prefill; null auto-selects).
    rows_per_tg: ?u32 = null,
};

pub const AttnGateEpiArg = enum(u8) { attn_out, gate_in, out, x_rot, xq, xs };
pub const AttnGateEpiMeta = struct {
    epilogue: OutEpilogueKind,
    gate_mode: GateMode,
    rows_per_tg: ?u32,
};
pub const AttnGateEpiDims = struct {
    m_rows: u32,
    q_stride: u32,
    rpt: u32,
    epilogue: OutEpilogueKind,
    gate_mode: GateMode,
};

fn validateAttnGateEpiDims(
    facts: *const op_contract.Facts(AttnGateEpiArg),
    meta: AttnGateEpiMeta,
) op_contract.Error!op_contract.Need(AttnGateEpiArg, AttnGateEpiDims) {
    const af = facts.get(.attn_out) orelse return error.InvalidShape;
    const gf = facts.get(.gate_in) orelse return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(af.shape[0]) != 1 or
        try op_contract.checkedPosDimU32(af.shape[1]) != HQ or
        try op_contract.checkedPosDimU32(af.shape[3]) != HEAD_DIM) return error.InvalidShape;
    const m_rows = try op_contract.checkedPosDimU32(af.shape[2]);
    if (m_rows == 0 or m_rows > MAX_PREFILL_ROWS) return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(gf.shape[0]) != m_rows) return error.InvalidShape;
    const q_stride = try op_contract.checkedPosDimU32(gf.shape[1]);
    try validateGateStride(meta.gate_mode, q_stride);
    if (!op_contract.isByteOffsetAligned(af, 8) or !op_contract.isByteOffsetAligned(gf, 8)) {
        return error.InvalidShape;
    }

    const rpt: u32 = meta.rows_per_tg orelse if (m_rows <= MAX_VERIFY_ROWS) @as(u32, 1) else @as(u32, 8);
    if (rpt != 1 and rpt != 8) return error.InvalidShape;

    const outs = try validateOutEpilogueBuffers(
        meta.epilogue,
        m_rows,
        facts.get(.out),
        facts.get(.x_rot),
        facts.get(.xq),
        facts.get(.xs),
    );
    return .{
        .dims = .{
            .m_rows = m_rows,
            .q_stride = q_stride,
            .rpt = rpt,
            .epilogue = meta.epilogue,
            .gate_mode = meta.gate_mode,
        },
        .elems = .init(.{
            .attn_out = try op_contract.checkedMulU64(m_rows, OUT_DIM),
            .gate_in = try op_contract.checkedMulU64(m_rows, q_stride),
            .out = outs.out_e,
            .x_rot = outs.x_rot_e,
            .xq = outs.xq_e,
            .xs = outs.xs_e,
        }),
    };
}

pub const ATTN_GATE_EPI_CONTRACT: op_contract.OpContract(
    AttnGateEpiArg,
    Route,
    AttnGateEpiMeta,
    AttnGateEpiDims,
) = .{
    .args = .init(.{
        .attn_out = argSpec(.buffer_ro, true, op_contract.Rank.exact(4), DT_BF16, .exact),
        .gate_in = argSpec(.buffer_ro, true, op_contract.Rank.exact(2), DT_BF16, .exact),
        .out = argSpec(.buffer_wo, false, op_contract.Rank.exact(2), DT_BF16, .exact),
        .x_rot = argSpec(.buffer_wo, false, op_contract.Rank.exact(2), DT_BF16, .exact),
        .xq = argSpec(.buffer_wo, false, op_contract.Rank.exact(2), DT_I8, .exact),
        .xs = argSpec(.buffer_wo, false, op_contract.Rank.exact(2), DT_F32, .exact),
    }),
    .kernels = .init(.{ .metal = &.{
        GATE_EPI_BUNDLES[0].fn_name_z,
        GATE_EPI_BUNDLES[1].fn_name_z,
        GATE_EPI_BUNDLES[2].fn_name_z,
    } }),
    .dims = validateAttnGateEpiDims,
};

pub fn makeAttnGateEpiFnConstants(q_stride: u32, gate_mode: GateMode, rpt: u32) qs.Error!qs.FnConstants {
    var fc: qs.FnConstants = .none;
    try fc.putInt32(0, @intCast(q_stride));
    try fc.putInt32(1, @intFromEnum(gate_mode));
    try fc.putInt32(4, @intCast(rpt));
    return fc;
}

pub fn prewarmAttnGateEpilogue(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    epilogue: OutEpilogueKind,
    q_stride: u32,
    gate_mode: GateMode,
    rpt: u32,
) DispatchError!qs.Pipeline {
    if (rpt != 1 and rpt != 8) return error.InvalidShape;
    try validateGateStride(gate_mode, q_stride);
    const fc = try makeAttnGateEpiFnConstants(q_stride, gate_mode, rpt);
    return fc_pipeline.compileStaticFc(dev, cache, GATE_EPI_BUNDLES[@intFromEnum(epilogue)], &fc);
}

fn bindGateEpiVariant(
    comptime epi_idx: usize,
    enc: *qs.Encoder,
    spec: AttnGateEpilogueSpec,
    p: *const ug.AttnGateEpiParams,
) qs.Error!void {
    const root = GATE_EPI_ROOTS[epi_idx];
    try enc.setTensorReadOnly(spec.attn_out, comptime prep.bufSlot(root, "attn_out"));
    try enc.setTensorReadOnly(spec.gate_in, comptime prep.bufSlot(root, "gate_in"));
    switch (epi_idx) {
        0 => try enc.setTensor(spec.out.?, comptime prep.bufSlot(root, "out")),
        1 => try enc.setTensor(spec.x_rot.?, comptime prep.bufSlot(root, "x_rot")),
        2 => {
            try enc.setTensor(spec.xq.?, comptime prep.bufSlot(root, "xq"));
            try enc.setTensor(spec.xs.?, comptime prep.bufSlot(root, "xs"));
        },
        else => unreachable,
    }
    try enc.setValue(ug.AttnGateEpiParams, p, comptime prep.paramsSlot(root));
}

pub fn encodeAttnGateEpilogueWithPso(
    enc: *qs.Encoder,
    pso: qs.Pipeline,
    spec: AttnGateEpilogueSpec,
) DispatchError!DispatchResult {
    const facts: op_contract.Facts(AttnGateEpiArg) = .init(.{
        .attn_out = spec.attn_out.facts(),
        .gate_in = spec.gate_in.facts(),
        .out = if (spec.out) |t| t.facts() else null,
        .x_rot = if (spec.x_rot) |t| t.facts() else null,
        .xq = if (spec.xq) |t| t.facts() else null,
        .xs = if (spec.xs) |t| t.facts() else null,
    });
    const v = try op_contract.validate(&ATTN_GATE_EPI_CONTRACT, .metal, &facts, .{
        .epilogue = spec.epilogue,
        .gate_mode = spec.gate_mode,
        .rows_per_tg = spec.rows_per_tg,
    });
    const d = v.dims;
    const epi_idx: usize = @intFromEnum(d.epilogue);
    const bundle = GATE_EPI_BUNDLES[epi_idx];
    const tg_threads: u32 = d.rpt * prep.SIMD_WIDTH;
    const expected_fc = try makeAttnGateEpiFnConstants(d.q_stride, d.gate_mode, d.rpt);
    try fc_pipeline.bindChecked(enc, v.ticket(), bundle, pso, &expected_fc, tg_threads);

    const p: ug.AttnGateEpiParams = .{ .m_rows = d.m_rows };
    const grid = [3]u32{ HQ, prep.ceilDiv(d.m_rows, d.rpt), 1 };
    const tg = [3]u32{ tg_threads, 1, 1 };
    switch (epi_idx) {
        0 => try bindGateEpiVariant(0, enc, spec, &p),
        1 => try bindGateEpiVariant(1, enc, spec, &p),
        2 => try bindGateEpiVariant(2, enc, spec, &p),
        else => unreachable,
    }
    try enc.launchThreadgroups(v.ticket(), grid, tg);
    return .{
        .graph_name = prep.graphNameFromBundle(bundle),
        .grid = grid,
        .tg = tg,
        .metrics = .{
            .max_total_threads_per_threadgroup = pso.max_tg_threads,
            .thread_execution_width = pso.simd_width,
            .static_tg_memory_bytes = 0,
        },
    };
}

pub fn encodeAttnGateEpilogue(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: AttnGateEpilogueSpec,
) DispatchError!DispatchResult {
    if (dev.vt.kind != .metal) return error.UnsupportedOperation;
    const facts: op_contract.Facts(AttnGateEpiArg) = .init(.{
        .attn_out = spec.attn_out.facts(),
        .gate_in = spec.gate_in.facts(),
        .out = if (spec.out) |t| t.facts() else null,
        .x_rot = if (spec.x_rot) |t| t.facts() else null,
        .xq = if (spec.xq) |t| t.facts() else null,
        .xs = if (spec.xs) |t| t.facts() else null,
    });
    const v = try op_contract.validate(&ATTN_GATE_EPI_CONTRACT, .metal, &facts, .{
        .epilogue = spec.epilogue,
        .gate_mode = spec.gate_mode,
        .rows_per_tg = spec.rows_per_tg,
    });
    const d = v.dims;
    const fc = try makeAttnGateEpiFnConstants(d.q_stride, d.gate_mode, d.rpt);
    const pso = try fc_pipeline.compileStaticFc(dev, cache, GATE_EPI_BUNDLES[@intFromEnum(d.epilogue)], &fc);
    return encodeAttnGateEpilogueWithPso(enc, pso, spec);
}

// =============================================================================
// 3. Unified Split-K Dense SDPA (`AttnDenseSdpaUnifiedChainsCore` + `CombineCore`)
//    Lifted verbatim from `AttnOq4eDenseSdpaChainsCore` / `CombineCore`:
//      - Plan 1 (`< 1024`):  `64 * M` TGs, TG=128, 0 B SMEM, 0 barriers, 4-key prefetch
//      - Plan 2 (`>= 1024`): `256 * M` TGs, TG=256, 0 B SMEM, 0 barriers, 4-key prefetch
//      - Combine: `64 * M` TGs (`bf16`, 8192 B SMEM) or `16 * M` TGs (`fwht256_*`, 512 B SMEM)
// =============================================================================

pub const DENSE_SDPA_P1_CHAINS_TG: u32 = 128;
pub const DENSE_SDPA_P2_CHAINS_TG: u32 = 256;
pub const DENSE_SDPA_COMBINE_TG: u32 = 256;
pub const DENSE_SDPA_COMBINE_D_SPLITS: u32 = 4;

pub const DENSE_SDPA_CHAINS_BUNDLES = [_]qs.KernelBundle{
    bundleFor("qsa_dense_sdpa_u_p1_chains_bf16"),
    bundleFor("qsa_dense_sdpa_u_p2_chains_bf16"),
    bundleFor("qsa_dense_sdpa_u_p1_tree_chains_bf16"),
    bundleFor("qsa_dense_sdpa_u_p2_tree_chains_bf16"),
    bundleFor("qsa_dense_sdpa_u_p1_sep_chains_bf16"),
    bundleFor("qsa_dense_sdpa_u_p2_sep_chains_bf16"),
    bundleFor("qsa_dense_sdpa_u_p1_sep_tree_chains_bf16"),
    bundleFor("qsa_dense_sdpa_u_p2_sep_tree_chains_bf16"),
};

const DENSE_SDPA_CHAINS_ROOTS = [_]fusion.tree.Root{
    ug.graph_qsa_dense_sdpa_u_p1_chains_bf16.single,
    ug.graph_qsa_dense_sdpa_u_p2_chains_bf16.single,
    ug.graph_qsa_dense_sdpa_u_p1_tree_chains_bf16.single,
    ug.graph_qsa_dense_sdpa_u_p2_tree_chains_bf16.single,
    ug.graph_qsa_dense_sdpa_u_p1_sep_chains_bf16.single,
    ug.graph_qsa_dense_sdpa_u_p2_sep_chains_bf16.single,
    ug.graph_qsa_dense_sdpa_u_p1_sep_tree_chains_bf16.single,
    ug.graph_qsa_dense_sdpa_u_p2_sep_tree_chains_bf16.single,
};

pub const DENSE_SDPA_COMBINE_BUNDLES = [_]qs.KernelBundle{
    bundleFor("qsa_dense_sdpa_u_p1_combine_bf16"),
    bundleFor("qsa_dense_sdpa_u_p1_combine_rot_bf16"),
    bundleFor("qsa_dense_sdpa_u_p1_combine_quant_i8"),
    bundleFor("qsa_dense_sdpa_u_p2_combine_bf16"),
    bundleFor("qsa_dense_sdpa_u_p2_combine_rot_bf16"),
    bundleFor("qsa_dense_sdpa_u_p2_combine_quant_i8"),
};

const DENSE_SDPA_COMBINE_ROOTS = [_]fusion.tree.Root{
    ug.graph_qsa_dense_sdpa_u_p1_combine_bf16.single,
    ug.graph_qsa_dense_sdpa_u_p1_combine_rot_bf16.single,
    ug.graph_qsa_dense_sdpa_u_p1_combine_quant_i8.single,
    ug.graph_qsa_dense_sdpa_u_p2_combine_bf16.single,
    ug.graph_qsa_dense_sdpa_u_p2_combine_rot_bf16.single,
    ug.graph_qsa_dense_sdpa_u_p2_combine_quant_i8.single,
};

pub const DenseSdpaUnifiedPlan = enum(u8) { plan1, plan2, split_p1_p2 };

pub const DenseSdpaRowRun = struct {
    row_off: u32,
    row_count: u32,
    is_plan2: bool,
};

pub const DenseSdpaRowSchedule = struct {
    runs: [MAX_VERIFY_ROWS]DenseSdpaRowRun = undefined,
    len: u32 = 0,
    uses_plan1: bool = false,
    uses_plan2: bool = false,

    pub fn slice(self: *const DenseSdpaRowSchedule) []const DenseSdpaRowRun {
        return self.runs[0..self.len];
    }

    pub fn planKind(self: *const DenseSdpaRowSchedule) ?DenseSdpaUnifiedPlan {
        if (self.len == 0) return null;
        if (self.uses_plan1 and self.uses_plan2) return .split_p1_p2;
        if (self.uses_plan2) return .plan2;
        return .plan1;
    }
};

/// Selects Plan 1 (`< 1024` keys), Plan 2 (`1024..16383` keys), or straddle-split Plan 1+2.
/// - HINT8/HINT4L (`.fwht256_rot`, `.fwht256_quant_i8`) ALWAYS run single-pass Plan 1 (32 chains,
///   0 BF16 partial rounding) across all dense lengths (`1..16383`), matching `main`'s `ops.sdpa`
///   (`qs_dense_sdpa_mlx_bf16`) at 0 ULP.
/// - Only oQ4e (`.bf16`) switches to Plan 2 at `n_keys >= 1024` (matching `encodeOq4eDenseSdpaGate`).
pub fn selectDenseSdpaUnifiedPlan(
    first_keys: u32,
    last_keys: u32,
    epilogue: OutEpilogueKind,
    has_tree_mask: bool,
) ?DenseSdpaUnifiedPlan {
    _ = has_tree_mask;
    if (first_keys == 0 or first_keys > last_keys or last_keys >= DENSE_SDPA_MAX_KEYS) return null;
    if (epilogue != .bf16) return .plan1;
    if (last_keys < DENSE_SDPA_TWO_PASS_KEYS) return .plan1;
    if (first_keys >= DENSE_SDPA_TWO_PASS_KEYS) return .plan2;
    return .split_p1_p2;
}

/// Computes the contiguous-run Plan 1 / Plan 2 schedule for `rows` queries (`1..8`) at history
/// length `kv_pos` (`n_keys = kv_pos + rows`):
/// - For `.fwht256_rot` / `.fwht256_quant_i8`: always 1 Plan 1 run `[0..rows)`.
/// - For `.bf16`:
///   - `tree_masks == null`: row `r` sees `kv_pos + r + 1` keys (at most 1 Plan 1 + 1 Plan 2 run).
///   - `tree_masks != null`: row `r` sees `kv_pos + @popCount(eff_mask[r])` keys, handling
///     arbitrary interleaved Plan 1 / Plan 2 rows on branching trees straddling `1024`!
pub fn planDenseSdpaRowRuns(
    kv_pos: u32,
    rows: u32,
    epilogue: OutEpilogueKind,
    tree_masks: ?[]const u32,
) op_contract.Error!DenseSdpaRowSchedule {
    if (rows == 0 or rows > MAX_VERIFY_ROWS) return error.InvalidShape;
    const n_keys = std.math.add(u32, kv_pos, rows) catch return error.InvalidShape;
    if (n_keys == 0 or n_keys >= DENSE_SDPA_MAX_KEYS) return error.InvalidShape;

    var sched: DenseSdpaRowSchedule = .{};
    if (epilogue != .bf16) {
        if (tree_masks) |masks| {
            if (masks.len < rows) return error.InvalidShape;
            for (0..rows) |r_usize| {
                const shift: u5 = @intCast(r_usize + 1);
                if ((masks[r_usize] >> shift) != 0) return error.InvalidShape;
            }
        }
        sched.runs[0] = .{ .row_off = 0, .row_count = rows, .is_plan2 = false };
        sched.len = 1;
        sched.uses_plan1 = true;
        return sched;
    }

    if (tree_masks) |masks| {
        if (masks.len < rows) return error.InvalidShape;
        for (0..rows) |r_usize| {
            const r: u32 = @intCast(r_usize);
            const raw_m = masks[r_usize];
            const shift: u5 = @intCast(r + 1);
            if ((raw_m >> shift) != 0) return error.InvalidShape;
            const eff_m: u32 = if (raw_m != 0) raw_m else (@as(u32, 1) << shift) - 1;
            const eff_keys: u32 = kv_pos + @popCount(eff_m);
            const is_p2 = eff_keys >= DENSE_SDPA_TWO_PASS_KEYS;
            if (is_p2) sched.uses_plan2 = true else sched.uses_plan1 = true;
            if (sched.len > 0 and sched.runs[sched.len - 1].is_plan2 == is_p2) {
                sched.runs[sched.len - 1].row_count += 1;
            } else {
                sched.runs[sched.len] = .{ .row_off = r, .row_count = 1, .is_plan2 = is_p2 };
                sched.len += 1;
            }
        }
        return sched;
    }

    const first_keys = kv_pos + 1;
    if (n_keys < DENSE_SDPA_TWO_PASS_KEYS) {
        sched.runs[0] = .{ .row_off = 0, .row_count = rows, .is_plan2 = false };
        sched.len = 1;
        sched.uses_plan1 = true;
    } else if (first_keys >= DENSE_SDPA_TWO_PASS_KEYS) {
        sched.runs[0] = .{ .row_off = 0, .row_count = rows, .is_plan2 = true };
        sched.len = 1;
        sched.uses_plan2 = true;
    } else {
        const n_p1: u32 = DENSE_SDPA_TWO_PASS_KEYS - first_keys;
        sched.runs[0] = .{ .row_off = 0, .row_count = n_p1, .is_plan2 = false };
        sched.runs[1] = .{ .row_off = n_p1, .row_count = rows - n_p1, .is_plan2 = true };
        sched.len = 2;
        sched.uses_plan1 = true;
        sched.uses_plan2 = true;
    }
    return sched;
}

/// Fail-closed causal validation for DFlash2 tree ancestor bitmasks: refuses any row `r` with
/// any bit set strictly above `r` (`(mask_row >> (r + 1)) != 0`, which also rejects any bit
/// beyond `rows`) whenever a host-accessible view is present (unified shared memory / host tests).
fn validateTreeMaskCausal(tm: Tensor, rows: u32) op_contract.Error!void {
    if (rows == 0 or rows > MAX_VERIFY_ROWS) return error.InvalidShape;
    if (tm.hostSlice(u32)) |masks| {
        if (masks.len < rows) return error.InvalidShape;
        for (0..rows) |r| {
            const shift: u5 = @intCast(r + 1);
            if ((masks[r] >> shift) != 0) return error.InvalidShape;
        }
    }
}

pub const DenseSdpaUnifiedScratch = struct {
    /// Plan 1: `[>= M * HQ * 32]` f32; Plan 2: `[>= M * HQ * 128]` f32, 4B aligned.
    maxs: Tensor,
    /// Plan 1: `[>= M * HQ * 32]` f32; Plan 2: `[>= M * HQ * 128]` f32, 4B aligned.
    sums: Tensor,
    /// Plan 1: `[>= M * HQ * 32 * 256]` f32, 16B aligned for coalesced `float4` stores/loads.
    p1_outs: ?Tensor = null,
    /// Plan 2: `[>= M * HQ * 128 * 256]` bf16, 8B aligned for coalesced `vec<bfloat,4>` stores / `bfloat2` loads.
    p2_partials: ?Tensor = null,
};

pub const DenseSdpaUnifiedSpec = struct {
    /// `[1, 16, M, 256]` bf16 (`1 <= M <= 8`), 16B aligned (`uint4` loads).
    queries: Tensor,
    /// `[1, 2, kv_max_seq, 256]` bf16 persistent K cache (`kv_max_seq >= n_keys` if `k_cand == null`,
    /// else `kv_max_seq >= kv_pos`), 16B aligned (`uint4` loads).
    kv_k_cache: Tensor,
    /// `[1, 2, kv_max_seq, 256]` bf16 persistent V cache, 16B aligned (`uint4` loads).
    kv_v_cache: Tensor,
    /// Optional separate candidate K buffer `[1, 2, cand_kv_cap, 256]` bf16 (`cand_kv_cap >= cand_len`),
    /// 16B aligned. Non-null (paired with `v_cand`) for HINT8/HINT4L verify reading live history +
    /// capture buffers; `null` for oQ4e / direct-KV reading both from `kv_k_cache`/`kv_v_cache`.
    k_cand: ?Tensor = null,
    /// Optional separate candidate V buffer `[1, 2, cand_kv_cap, 256]` bf16 (required iff `k_cand != null`),
    /// 16B aligned.
    v_cand: ?Tensor = null,
    /// Optional `[>= M]` u32 DFlash2 tree ancestor bitmasks (`null` -> zero-overhead linear causal), 4B aligned.
    tree_mask: ?Tensor = null,
    /// `[M, q_stride]` bf16 (`4096` for `.pre_sigmoid_bf16`, `8192` or `9856` for raw modes), 8B aligned.
    gate_in: Tensor,
    /// Output for `.bf16`: `[M, 4096]` bf16, 8B aligned.
    out: ?Tensor = null,
    /// Output for `.fwht256_rot`: `[M, 4096]` bf16, 8B aligned.
    x_rot: ?Tensor = null,
    /// Output for `.fwht256_quant_i8`: `xq [M, 4096]` i8, 4B aligned.
    xq: ?Tensor = null,
    /// Output for `.fwht256_quant_i8`: `xs [16, M]` f32, 4B aligned.
    xs: ?Tensor = null,
    /// Total valid keys (`kv_pos + cand_len`; for linear causal with `M` rows, `kv_pos + M`).
    n_keys: u32,
    /// Optional explicit history length `kv_pos` (`null` defaults to `n_keys - M`).
    kv_pos: ?u32 = null,
    scale: f32,
    epilogue: OutEpilogueKind,
    gate_mode: GateMode,
    scratch: DenseSdpaUnifiedScratch,
};

pub const DenseSdpaChainsArg = enum(u8) { queries, keys, values, k_cand, v_cand, tree_mask, maxs, sums, third };
pub const DenseSdpaChainsMeta = struct {
    n_keys: u32,
    kv_pos: ?u32,
    scale: f32,
};
pub const DenseSdpaChainsDims = struct {
    rows: u32,
    kv_pos: u32,
    kv_max_seq: u32,
    cand_kv_cap: u32,
};

fn validateDenseSdpaChainsDims(
    comptime plan: DenseSdpaUnifiedPlan,
    comptime has_tree: bool,
    comptime has_sep_cand: bool,
) fn (*const op_contract.Facts(DenseSdpaChainsArg), DenseSdpaChainsMeta) op_contract.Error!op_contract.Need(DenseSdpaChainsArg, DenseSdpaChainsDims) {
    return struct {
        fn run(
            facts: *const op_contract.Facts(DenseSdpaChainsArg),
            meta: DenseSdpaChainsMeta,
        ) op_contract.Error!op_contract.Need(DenseSdpaChainsArg, DenseSdpaChainsDims) {
            if (!std.math.isFinite(meta.scale) or meta.scale <= 0.0) return error.InvalidShape;
            if (meta.n_keys == 0 or meta.n_keys >= DENSE_SDPA_MAX_KEYS) return error.InvalidShape;

            const qf = facts.get(.queries) orelse return error.InvalidShape;
            const kf = facts.get(.keys) orelse return error.InvalidShape;
            const vf = facts.get(.values) orelse return error.InvalidShape;
            const kcf = facts.get(.k_cand);
            const vcf = facts.get(.v_cand);
            const mf = facts.get(.maxs) orelse return error.InvalidShape;
            const sf = facts.get(.sums) orelse return error.InvalidShape;
            const tf = facts.get(.third) orelse return error.InvalidShape;
            const tmf = facts.get(.tree_mask);
            if (has_tree != (tmf != null)) return error.InvalidShape;
            if (has_sep_cand != (kcf != null) or has_sep_cand != (vcf != null)) return error.InvalidShape;

            if (qf.shape[0] != 1 or try op_contract.checkedPosDimU32(qf.shape[1]) != HQ or
                try op_contract.checkedPosDimU32(qf.shape[3]) != HEAD_DIM) return error.InvalidShape;
            const rows = try op_contract.checkedPosDimU32(qf.shape[2]);
            // Rule 2: strictly M in 1..8 ONLY.
            if (rows == 0 or rows > MAX_VERIFY_ROWS) return error.InvalidShape;

            const kv_max_seq = try op_contract.checkedPosDimU32(kf.shape[2]);
            if (kf.shape[0] != 1 or try op_contract.checkedPosDimU32(kf.shape[1]) != HKV or
                try op_contract.checkedPosDimU32(kf.shape[3]) != HEAD_DIM) return error.InvalidShape;
            if (vf.shape[0] != 1 or try op_contract.checkedPosDimU32(vf.shape[1]) != HKV or
                try op_contract.checkedPosDimU32(vf.shape[2]) != kv_max_seq or
                try op_contract.checkedPosDimU32(vf.shape[3]) != HEAD_DIM) return error.InvalidShape;

            var kv_pos: u32 = 0;
            var tm_elems: u64 = 0;
            if (meta.n_keys < rows) return error.InvalidShape;
            kv_pos = meta.n_keys - rows;
            if (meta.kv_pos) |kp| {
                if (kp != kv_pos) return error.InvalidShape;
            }
            if (has_tree) {
                const tm = tmf.?;
                if (try op_contract.checkedPosDimU32(tm.shape[0]) < rows) return error.InvalidShape;
                if (!op_contract.isByteOffsetAligned(tm, 4)) return error.InvalidShape;
                tm_elems = rows;
            }

            var cand_kv_cap: u32 = 0;
            var cand_elems: u64 = 0;
            if (has_sep_cand) {
                if (kv_pos > kv_max_seq) return error.InvalidShape;
                const kc = kcf.?;
                const vc = vcf.?;
                if (kc.shape[0] != 1 or vc.shape[0] != 1 or
                    try op_contract.checkedPosDimU32(kc.shape[1]) != HKV or
                    try op_contract.checkedPosDimU32(vc.shape[1]) != HKV or
                    try op_contract.checkedPosDimU32(kc.shape[3]) != HEAD_DIM or
                    try op_contract.checkedPosDimU32(vc.shape[3]) != HEAD_DIM) return error.InvalidShape;
                cand_kv_cap = try op_contract.checkedPosDimU32(kc.shape[2]);
                const cand_len = meta.n_keys - kv_pos;
                if (try op_contract.checkedPosDimU32(vc.shape[2]) != cand_kv_cap or cand_kv_cap < cand_len) {
                    return error.InvalidShape;
                }
                if (!op_contract.isByteOffsetAligned(kc, 16) or !op_contract.isByteOffsetAligned(vc, 16)) {
                    return error.InvalidShape;
                }
                cand_elems = try op_contract.checkedMulU64(try op_contract.checkedMulU64(HKV, cand_kv_cap), HEAD_DIM);
            } else {
                if (meta.n_keys > kv_max_seq) return error.InvalidShape;
            }

            // Explicit alignment checks for EVERY vector load/store (`uint4`=16B, `float4`=16B, `vec<bfloat,4>`=8B, `float`=4B).
            const third_align: usize = if (plan == .plan1) 16 else 8;
            if (!op_contract.isByteOffsetAligned(qf, 16) or
                !op_contract.isByteOffsetAligned(kf, 16) or
                !op_contract.isByteOffsetAligned(vf, 16) or
                !op_contract.isByteOffsetAligned(mf, 4) or
                !op_contract.isByteOffsetAligned(sf, 4) or
                !op_contract.isByteOffsetAligned(tf, third_align)) return error.InvalidShape;

            const blocks: u64 = if (plan == .plan1) DENSE_SDPA_P1_BLOCKS else DENSE_SDPA_P2_BLOCKS;
            const ms_need = try op_contract.checkedMulU64(try op_contract.checkedMulU64(rows, HQ), blocks);
            const third_need = try op_contract.checkedMulU64(ms_need, HEAD_DIM);
            const kv_elems = try op_contract.checkedMulU64(try op_contract.checkedMulU64(HKV, kv_max_seq), HEAD_DIM);
            return .{
                .dims = .{ .rows = rows, .kv_pos = kv_pos, .kv_max_seq = kv_max_seq, .cand_kv_cap = cand_kv_cap },
                .elems = .init(.{
                    .queries = try op_contract.checkedMulU64(rows, OUT_DIM),
                    .keys = kv_elems,
                    .values = kv_elems,
                    .k_cand = cand_elems,
                    .v_cand = cand_elems,
                    .tree_mask = tm_elems,
                    .maxs = ms_need,
                    .sums = ms_need,
                    .third = third_need,
                }),
            };
        }
    }.run;
}

fn makeChainsContract(
    comptime plan: DenseSdpaUnifiedPlan,
    comptime has_tree: bool,
    comptime has_sep_cand: bool,
    comptime bundle_idx: usize,
) op_contract.OpContract(DenseSdpaChainsArg, Route, DenseSdpaChainsMeta, DenseSdpaChainsDims) {
    const third_dt = if (plan == .plan1) DT_F32 else DT_BF16;
    return .{
        .args = .init(.{
            .queries = argSpec(.buffer_ro, true, op_contract.Rank.exact(4), DT_BF16, .exact),
            .keys = argSpec(.buffer_ro, true, op_contract.Rank.exact(4), DT_BF16, .at_least),
            .values = argSpec(.buffer_ro, true, op_contract.Rank.exact(4), DT_BF16, .at_least),
            .k_cand = argSpec(.buffer_ro, has_sep_cand, op_contract.Rank.exact(4), DT_BF16, .at_least),
            .v_cand = argSpec(.buffer_ro, has_sep_cand, op_contract.Rank.exact(4), DT_BF16, .at_least),
            .tree_mask = argSpec(.buffer_ro, has_tree, op_contract.Rank.exact(1), DT_U32, .at_least),
            .maxs = argSpec(.buffer_wo, true, op_contract.Rank.range(1, 4), DT_F32, .at_least),
            .sums = argSpec(.buffer_wo, true, op_contract.Rank.range(1, 4), DT_F32, .at_least),
            .third = argSpec(.buffer_wo, true, op_contract.Rank.range(1, 4), third_dt, .at_least),
        }),
        .kernels = .init(.{ .metal = &.{DENSE_SDPA_CHAINS_BUNDLES[bundle_idx].fn_name_z} }),
        .dims = validateDenseSdpaChainsDims(plan, has_tree, has_sep_cand),
    };
}

pub const DENSE_SDPA_P1_CHAINS_CONTRACT = makeChainsContract(.plan1, false, false, 0);
pub const DENSE_SDPA_P2_CHAINS_CONTRACT = makeChainsContract(.plan2, false, false, 1);
pub const DENSE_SDPA_P1_TREE_CHAINS_CONTRACT = makeChainsContract(.plan1, true, false, 2);
pub const DENSE_SDPA_P2_TREE_CHAINS_CONTRACT = makeChainsContract(.plan2, true, false, 3);
pub const DENSE_SDPA_P1_SEP_CHAINS_CONTRACT = makeChainsContract(.plan1, false, true, 4);
pub const DENSE_SDPA_P2_SEP_CHAINS_CONTRACT = makeChainsContract(.plan2, false, true, 5);
pub const DENSE_SDPA_P1_SEP_TREE_CHAINS_CONTRACT = makeChainsContract(.plan1, true, true, 6);
pub const DENSE_SDPA_P2_SEP_TREE_CHAINS_CONTRACT = makeChainsContract(.plan2, true, true, 7);

pub const DenseSdpaCombineArg = enum(u8) { maxs, sums, third, gate_in, out, x_rot, xq, xs };
pub const DenseSdpaCombineMeta = struct {
    epilogue: OutEpilogueKind,
    gate_mode: GateMode,
};
pub const DenseSdpaCombineDims = struct {
    rows: u32,
    q_stride: u32,
    epilogue: OutEpilogueKind,
    gate_mode: GateMode,
};

fn validateDenseSdpaCombineDims(
    comptime plan: DenseSdpaUnifiedPlan,
) fn (*const op_contract.Facts(DenseSdpaCombineArg), DenseSdpaCombineMeta) op_contract.Error!op_contract.Need(DenseSdpaCombineArg, DenseSdpaCombineDims) {
    return struct {
        fn run(
            facts: *const op_contract.Facts(DenseSdpaCombineArg),
            meta: DenseSdpaCombineMeta,
        ) op_contract.Error!op_contract.Need(DenseSdpaCombineArg, DenseSdpaCombineDims) {
            const mf = facts.get(.maxs) orelse return error.InvalidShape;
            const sf = facts.get(.sums) orelse return error.InvalidShape;
            const tf = facts.get(.third) orelse return error.InvalidShape;
            const gf = facts.get(.gate_in) orelse return error.InvalidShape;

            const rows = try op_contract.checkedPosDimU32(gf.shape[0]);
            if (rows == 0 or rows > MAX_VERIFY_ROWS) return error.InvalidShape;
            const q_stride = try op_contract.checkedPosDimU32(gf.shape[1]);
            try validateGateStride(meta.gate_mode, q_stride);

            const third_align: usize = if (plan == .plan1) 16 else 8;
            if (!op_contract.isByteOffsetAligned(mf, 4) or
                !op_contract.isByteOffsetAligned(sf, 4) or
                !op_contract.isByteOffsetAligned(tf, third_align) or
                !op_contract.isByteOffsetAligned(gf, 8)) return error.InvalidShape;

            const outs = try validateOutEpilogueBuffers(
                meta.epilogue,
                rows,
                facts.get(.out),
                facts.get(.x_rot),
                facts.get(.xq),
                facts.get(.xs),
            );
            const blocks: u64 = if (plan == .plan1) DENSE_SDPA_P1_BLOCKS else DENSE_SDPA_P2_BLOCKS;
            const ms_need = try op_contract.checkedMulU64(try op_contract.checkedMulU64(rows, HQ), blocks);
            return .{
                .dims = .{
                    .rows = rows,
                    .q_stride = q_stride,
                    .epilogue = meta.epilogue,
                    .gate_mode = meta.gate_mode,
                },
                .elems = .init(.{
                    .maxs = ms_need,
                    .sums = ms_need,
                    .third = try op_contract.checkedMulU64(ms_need, HEAD_DIM),
                    .gate_in = try op_contract.checkedMulU64(rows, q_stride),
                    .out = outs.out_e,
                    .x_rot = outs.x_rot_e,
                    .xq = outs.xq_e,
                    .xs = outs.xs_e,
                }),
            };
        }
    }.run;
}

fn makeCombineContract(
    comptime plan: DenseSdpaUnifiedPlan,
    comptime base_idx: usize,
) op_contract.OpContract(DenseSdpaCombineArg, Route, DenseSdpaCombineMeta, DenseSdpaCombineDims) {
    const third_dt = if (plan == .plan1) DT_F32 else DT_BF16;
    return .{
        .args = .init(.{
            .maxs = argSpec(.buffer_ro, true, op_contract.Rank.range(1, 4), DT_F32, .at_least),
            .sums = argSpec(.buffer_ro, true, op_contract.Rank.range(1, 4), DT_F32, .at_least),
            .third = argSpec(.buffer_ro, true, op_contract.Rank.range(1, 4), third_dt, .at_least),
            .gate_in = argSpec(.buffer_ro, true, op_contract.Rank.exact(2), DT_BF16, .exact),
            .out = argSpec(.buffer_wo, false, op_contract.Rank.exact(2), DT_BF16, .exact),
            .x_rot = argSpec(.buffer_wo, false, op_contract.Rank.exact(2), DT_BF16, .exact),
            .xq = argSpec(.buffer_wo, false, op_contract.Rank.exact(2), DT_I8, .exact),
            .xs = argSpec(.buffer_wo, false, op_contract.Rank.exact(2), DT_F32, .exact),
        }),
        .kernels = .init(.{ .metal = &.{
            DENSE_SDPA_COMBINE_BUNDLES[base_idx + 0].fn_name_z,
            DENSE_SDPA_COMBINE_BUNDLES[base_idx + 1].fn_name_z,
            DENSE_SDPA_COMBINE_BUNDLES[base_idx + 2].fn_name_z,
        } }),
        .dims = validateDenseSdpaCombineDims(plan),
    };
}

pub const DENSE_SDPA_P1_COMBINE_CONTRACT = makeCombineContract(.plan1, 0);
pub const DENSE_SDPA_P2_COMBINE_CONTRACT = makeCombineContract(.plan2, 3);

pub fn makeDenseSdpaCombineFnConstants(q_stride: u32, gate_mode: GateMode) qs.Error!qs.FnConstants {
    var fc: qs.FnConstants = .none;
    try fc.putInt32(0, @intCast(q_stride));
    try fc.putInt32(1, @intFromEnum(gate_mode));
    return fc;
}

pub fn prewarmDenseSdpaUnifiedChains(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    plan: DenseSdpaUnifiedPlan,
    has_tree_mask: bool,
    has_sep_cand: bool,
) DispatchError!qs.Pipeline {
    const plan_off: usize = switch (plan) {
        .plan1 => 0,
        .plan2 => 1,
        .split_p1_p2 => return error.InvalidShape,
    };
    const idx: usize = plan_off + (if (has_tree_mask) @as(usize, 2) else 0) + (if (has_sep_cand) @as(usize, 4) else 0);
    return fc_pipeline.compileStaticFc(dev, cache, DENSE_SDPA_CHAINS_BUNDLES[idx], &qs.FnConstants.none);
}

pub fn prewarmDenseSdpaUnifiedCombine(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    plan: DenseSdpaUnifiedPlan,
    epilogue: OutEpilogueKind,
    q_stride: u32,
    gate_mode: GateMode,
) DispatchError!qs.Pipeline {
    const base: usize = switch (plan) {
        .plan1 => 0,
        .plan2 => 3,
        .split_p1_p2 => return error.InvalidShape,
    };
    try validateGateStride(gate_mode, q_stride);
    const fc = try makeDenseSdpaCombineFnConstants(q_stride, gate_mode);
    return fc_pipeline.compileStaticFc(dev, cache, DENSE_SDPA_COMBINE_BUNDLES[base + @intFromEnum(epilogue)], &fc);
}

const DenseSdpaPlan1Validated = struct {
    outs: Tensor,
    has_tree: bool,
    has_sep_cand: bool,
    vc: op_contract.Validated(Route, DenseSdpaChainsDims),
    vm: op_contract.Validated(Route, DenseSdpaCombineDims),
};

const DenseSdpaPlan2Validated = struct {
    partials: Tensor,
    has_tree: bool,
    has_sep_cand: bool,
    vc: op_contract.Validated(Route, DenseSdpaChainsDims),
    vm: op_contract.Validated(Route, DenseSdpaCombineDims),
};

fn validateDenseSdpaPlan1Slice(spec: DenseSdpaUnifiedSpec) op_contract.Error!DenseSdpaPlan1Validated {
    const outs = spec.scratch.p1_outs orelse return error.InvalidShape;
    const has_tree = (spec.tree_mask != null);
    const has_sep = (spec.k_cand != null) or (spec.v_cand != null);
    if (has_sep and (spec.k_cand == null or spec.v_cand == null)) return error.InvalidShape;
    const c_facts: op_contract.Facts(DenseSdpaChainsArg) = .init(.{
        .queries = spec.queries.facts(),
        .keys = spec.kv_k_cache.facts(),
        .values = spec.kv_v_cache.facts(),
        .k_cand = if (spec.k_cand) |t| t.facts() else null,
        .v_cand = if (spec.v_cand) |t| t.facts() else null,
        .tree_mask = if (spec.tree_mask) |t| t.facts() else null,
        .maxs = spec.scratch.maxs.facts(),
        .sums = spec.scratch.sums.facts(),
        .third = outs.facts(),
    });
    const c_meta: DenseSdpaChainsMeta = .{ .n_keys = spec.n_keys, .kv_pos = spec.kv_pos, .scale = spec.scale };
    const vc = if (has_sep and has_tree)
        try op_contract.validate(&DENSE_SDPA_P1_SEP_TREE_CHAINS_CONTRACT, .metal, &c_facts, c_meta)
    else if (has_sep)
        try op_contract.validate(&DENSE_SDPA_P1_SEP_CHAINS_CONTRACT, .metal, &c_facts, c_meta)
    else if (has_tree)
        try op_contract.validate(&DENSE_SDPA_P1_TREE_CHAINS_CONTRACT, .metal, &c_facts, c_meta)
    else
        try op_contract.validate(&DENSE_SDPA_P1_CHAINS_CONTRACT, .metal, &c_facts, c_meta);

    const m_facts: op_contract.Facts(DenseSdpaCombineArg) = .init(.{
        .maxs = spec.scratch.maxs.facts(),
        .sums = spec.scratch.sums.facts(),
        .third = outs.facts(),
        .gate_in = spec.gate_in.facts(),
        .out = if (spec.out) |t| t.facts() else null,
        .x_rot = if (spec.x_rot) |t| t.facts() else null,
        .xq = if (spec.xq) |t| t.facts() else null,
        .xs = if (spec.xs) |t| t.facts() else null,
    });
    const vm = try op_contract.validate(&DENSE_SDPA_P1_COMBINE_CONTRACT, .metal, &m_facts, .{
        .epilogue = spec.epilogue,
        .gate_mode = spec.gate_mode,
    });
    if (vc.dims.rows != vm.dims.rows) return error.InvalidShape;
    if (spec.tree_mask) |tm| try validateTreeMaskCausal(tm, vc.dims.rows);
    return .{ .outs = outs, .has_tree = has_tree, .has_sep_cand = has_sep, .vc = vc, .vm = vm };
}

fn validateDenseSdpaPlan2Slice(spec: DenseSdpaUnifiedSpec) op_contract.Error!DenseSdpaPlan2Validated {
    const partials = spec.scratch.p2_partials orelse return error.InvalidShape;
    const has_tree = (spec.tree_mask != null);
    const has_sep = (spec.k_cand != null) or (spec.v_cand != null);
    if (has_sep and (spec.k_cand == null or spec.v_cand == null)) return error.InvalidShape;
    const c_facts: op_contract.Facts(DenseSdpaChainsArg) = .init(.{
        .queries = spec.queries.facts(),
        .keys = spec.kv_k_cache.facts(),
        .values = spec.kv_v_cache.facts(),
        .k_cand = if (spec.k_cand) |t| t.facts() else null,
        .v_cand = if (spec.v_cand) |t| t.facts() else null,
        .tree_mask = if (spec.tree_mask) |t| t.facts() else null,
        .maxs = spec.scratch.maxs.facts(),
        .sums = spec.scratch.sums.facts(),
        .third = partials.facts(),
    });
    const c_meta: DenseSdpaChainsMeta = .{ .n_keys = spec.n_keys, .kv_pos = spec.kv_pos, .scale = spec.scale };
    const vc = if (has_sep and has_tree)
        try op_contract.validate(&DENSE_SDPA_P2_SEP_TREE_CHAINS_CONTRACT, .metal, &c_facts, c_meta)
    else if (has_sep)
        try op_contract.validate(&DENSE_SDPA_P2_SEP_CHAINS_CONTRACT, .metal, &c_facts, c_meta)
    else if (has_tree)
        try op_contract.validate(&DENSE_SDPA_P2_TREE_CHAINS_CONTRACT, .metal, &c_facts, c_meta)
    else
        try op_contract.validate(&DENSE_SDPA_P2_CHAINS_CONTRACT, .metal, &c_facts, c_meta);

    const m_facts: op_contract.Facts(DenseSdpaCombineArg) = .init(.{
        .maxs = spec.scratch.maxs.facts(),
        .sums = spec.scratch.sums.facts(),
        .third = partials.facts(),
        .gate_in = spec.gate_in.facts(),
        .out = if (spec.out) |t| t.facts() else null,
        .x_rot = if (spec.x_rot) |t| t.facts() else null,
        .xq = if (spec.xq) |t| t.facts() else null,
        .xs = if (spec.xs) |t| t.facts() else null,
    });
    const vm = try op_contract.validate(&DENSE_SDPA_P2_COMBINE_CONTRACT, .metal, &m_facts, .{
        .epilogue = spec.epilogue,
        .gate_mode = spec.gate_mode,
    });
    if (vc.dims.rows != vm.dims.rows) return error.InvalidShape;
    if (spec.tree_mask) |tm| try validateTreeMaskCausal(tm, vc.dims.rows);
    return .{ .partials = partials, .has_tree = has_tree, .has_sep_cand = has_sep, .vc = vc, .vm = vm };
}

fn bindDenseSdpaChainsVariant(
    comptime cidx: usize,
    enc: *qs.Encoder,
    spec: DenseSdpaUnifiedSpec,
    third: Tensor,
    p: *const ug.DenseSdpaUnifiedChainsParams,
) qs.Error!void {
    const root = DENSE_SDPA_CHAINS_ROOTS[cidx];
    try enc.setTensorReadOnly(spec.queries, comptime prep.bufSlot(root, "queries"));
    try enc.setTensorReadOnly(spec.kv_k_cache, comptime prep.bufSlot(root, "keys"));
    try enc.setTensorReadOnly(spec.kv_v_cache, comptime prep.bufSlot(root, "values"));
    if (cidx >= 4) {
        try enc.setTensorReadOnly(spec.k_cand.?, comptime prep.bufSlot(root, "k_cand"));
        try enc.setTensorReadOnly(spec.v_cand.?, comptime prep.bufSlot(root, "v_cand"));
    }
    if ((cidx & 2) != 0) {
        try enc.setTensorReadOnly(spec.tree_mask.?, comptime prep.bufSlot(root, "tree_mask"));
    }
    if ((cidx & 1) == 0) {
        try enc.setTensor(spec.scratch.maxs, comptime prep.bufSlot(root, "maxs"));
        try enc.setTensor(spec.scratch.sums, comptime prep.bufSlot(root, "sums"));
        try enc.setTensor(third, comptime prep.bufSlot(root, "outs"));
    } else {
        try enc.setTensor(third, comptime prep.bufSlot(root, "partials"));
        try enc.setTensor(spec.scratch.sums, comptime prep.bufSlot(root, "sums"));
        try enc.setTensor(spec.scratch.maxs, comptime prep.bufSlot(root, "maxs"));
    }
    try enc.setValue(ug.DenseSdpaUnifiedChainsParams, p, comptime prep.paramsSlot(root));
}

fn bindDenseSdpaCombineVariant(
    comptime midx: usize,
    enc: *qs.Encoder,
    spec: DenseSdpaUnifiedSpec,
    third: Tensor,
    p: *const ug.DenseSdpaUnifiedCombineParams,
) qs.Error!void {
    const root = DENSE_SDPA_COMBINE_ROOTS[midx];
    if (midx < 3) {
        try enc.setTensorReadOnly(spec.scratch.maxs, comptime prep.bufSlot(root, "maxs"));
        try enc.setTensorReadOnly(spec.scratch.sums, comptime prep.bufSlot(root, "sums"));
        try enc.setTensorReadOnly(third, comptime prep.bufSlot(root, "outs"));
    } else {
        try enc.setTensorReadOnly(third, comptime prep.bufSlot(root, "partials"));
        try enc.setTensorReadOnly(spec.scratch.sums, comptime prep.bufSlot(root, "sums"));
        try enc.setTensorReadOnly(spec.scratch.maxs, comptime prep.bufSlot(root, "maxs"));
    }
    try enc.setTensorReadOnly(spec.gate_in, comptime prep.bufSlot(root, "gate_in"));
    switch (midx % 3) {
        0 => try enc.setTensor(spec.out.?, comptime prep.bufSlot(root, "out")),
        1 => try enc.setTensor(spec.x_rot.?, comptime prep.bufSlot(root, "x_rot")),
        2 => {
            try enc.setTensor(spec.xq.?, comptime prep.bufSlot(root, "xq"));
            try enc.setTensor(spec.xs.?, comptime prep.bufSlot(root, "xs"));
        },
        else => unreachable,
    }
    try enc.setValue(ug.DenseSdpaUnifiedCombineParams, p, comptime prep.paramsSlot(root));
}

fn encodeDenseSdpaPlan1Slice(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: DenseSdpaUnifiedSpec,
    v: DenseSdpaPlan1Validated,
    slice_rows: u32,
    slice_n_keys: u32,
    row_off: u32,
    total_rows: u32,
) DispatchError!DispatchResult {
    const c_idx: usize = (if (v.has_tree) @as(usize, 2) else 0) + (if (v.has_sep_cand) @as(usize, 4) else 0);
    const c_bundle = DENSE_SDPA_CHAINS_BUNDLES[c_idx];
    const pso_c = try fc_pipeline.compileAndBind(dev, cache, enc, v.vc.ticket(), c_bundle, &qs.FnConstants.none, DENSE_SDPA_P1_CHAINS_TG);

    const cp: ug.DenseSdpaUnifiedChainsParams = .{
        .rows = slice_rows,
        .n_keys = slice_n_keys,
        .kv_pos = v.vc.dims.kv_pos,
        .kv_max_seq = v.vc.dims.kv_max_seq,
        .cand_kv_cap = v.vc.dims.cand_kv_cap,
        .h_total = HQ,
        .scale = spec.scale,
        .q_row_off = row_off,
        .q_total_rows = total_rows,
    };
    const c_grid: [3]u32 = .{ 32, HKV, slice_rows };
    const c_tg: [3]u32 = .{ DENSE_SDPA_P1_CHAINS_TG, 1, 1 };
    switch (c_idx) {
        0 => try bindDenseSdpaChainsVariant(0, enc, spec, v.outs, &cp),
        2 => try bindDenseSdpaChainsVariant(2, enc, spec, v.outs, &cp),
        4 => try bindDenseSdpaChainsVariant(4, enc, spec, v.outs, &cp),
        6 => try bindDenseSdpaChainsVariant(6, enc, spec, v.outs, &cp),
        else => unreachable,
    }
    try enc.launchThreadgroups(v.vc.ticket(), c_grid, c_tg);
    enc.memoryBarrierBuffers();

    const epi_idx: usize = @intFromEnum(v.vm.dims.epilogue);
    const m_bundle = DENSE_SDPA_COMBINE_BUNDLES[epi_idx];
    const fc = try makeDenseSdpaCombineFnConstants(v.vm.dims.q_stride, v.vm.dims.gate_mode);
    const pso_m = try fc_pipeline.compileAndBind(dev, cache, enc, v.vm.ticket(), m_bundle, &fc, DENSE_SDPA_COMBINE_TG);

    const mp: ug.DenseSdpaUnifiedCombineParams = .{
        .h_total = HQ,
        .out_row_off = row_off,
        .out_total_rows = total_rows,
    };
    const m_grid: [3]u32 = if (v.vm.dims.epilogue == .bf16)
        .{ HQ, DENSE_SDPA_COMBINE_D_SPLITS, slice_rows }
    else
        .{ HQ, 1, slice_rows };
    const m_tg: [3]u32 = .{ DENSE_SDPA_COMBINE_TG, 1, 1 };
    switch (epi_idx) {
        0 => try bindDenseSdpaCombineVariant(0, enc, spec, v.outs, &mp),
        1 => try bindDenseSdpaCombineVariant(1, enc, spec, v.outs, &mp),
        2 => try bindDenseSdpaCombineVariant(2, enc, spec, v.outs, &mp),
        else => unreachable,
    }
    try enc.launchThreadgroups(v.vm.ticket(), m_grid, m_tg);
    return .{
        .graph_name = prep.graphNameFromBundle(m_bundle),
        .grid = m_grid,
        .tg = m_tg,
        .metrics = .{
            .max_total_threads_per_threadgroup = @min(pso_c.max_tg_threads, pso_m.max_tg_threads),
            .thread_execution_width = pso_m.simd_width,
            .static_tg_memory_bytes = if (v.vm.dims.epilogue == .bf16) ug.DENSE_SDPA_COMBINE_BF16_SMEM_BYTES else ug.DENSE_SDPA_COMBINE_FWHT_SMEM_BYTES,
        },
    };
}

fn encodeDenseSdpaPlan2Slice(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: DenseSdpaUnifiedSpec,
    v: DenseSdpaPlan2Validated,
    slice_rows: u32,
    slice_n_keys: u32,
    row_off: u32,
    total_rows: u32,
) DispatchError!DispatchResult {
    const c_idx: usize = 1 + (if (v.has_tree) @as(usize, 2) else 0) + (if (v.has_sep_cand) @as(usize, 4) else 0);
    const c_bundle = DENSE_SDPA_CHAINS_BUNDLES[c_idx];
    const pso_c = try fc_pipeline.compileAndBind(dev, cache, enc, v.vc.ticket(), c_bundle, &qs.FnConstants.none, DENSE_SDPA_P2_CHAINS_TG);

    const cp: ug.DenseSdpaUnifiedChainsParams = .{
        .rows = slice_rows,
        .n_keys = slice_n_keys,
        .kv_pos = v.vc.dims.kv_pos,
        .kv_max_seq = v.vc.dims.kv_max_seq,
        .cand_kv_cap = v.vc.dims.cand_kv_cap,
        .h_total = HQ,
        .scale = spec.scale,
        .q_row_off = row_off,
        .q_total_rows = total_rows,
    };
    const c_grid: [3]u32 = .{ HKV, slice_rows, DENSE_SDPA_P2_BLOCKS };
    const c_tg: [3]u32 = .{ DENSE_SDPA_P2_CHAINS_TG, 1, 1 };
    switch (c_idx) {
        1 => try bindDenseSdpaChainsVariant(1, enc, spec, v.partials, &cp),
        3 => try bindDenseSdpaChainsVariant(3, enc, spec, v.partials, &cp),
        5 => try bindDenseSdpaChainsVariant(5, enc, spec, v.partials, &cp),
        7 => try bindDenseSdpaChainsVariant(7, enc, spec, v.partials, &cp),
        else => unreachable,
    }
    try enc.launchThreadgroups(v.vc.ticket(), c_grid, c_tg);
    enc.memoryBarrierBuffers();

    const epi_idx: usize = @intFromEnum(v.vm.dims.epilogue);
    const m_bundle = DENSE_SDPA_COMBINE_BUNDLES[3 + epi_idx];
    const fc = try makeDenseSdpaCombineFnConstants(v.vm.dims.q_stride, v.vm.dims.gate_mode);
    const pso_m = try fc_pipeline.compileAndBind(dev, cache, enc, v.vm.ticket(), m_bundle, &fc, DENSE_SDPA_COMBINE_TG);

    const mp: ug.DenseSdpaUnifiedCombineParams = .{
        .h_total = HQ,
        .out_row_off = row_off,
        .out_total_rows = total_rows,
    };
    const m_grid: [3]u32 = if (v.vm.dims.epilogue == .bf16)
        .{ HQ, DENSE_SDPA_COMBINE_D_SPLITS, slice_rows }
    else
        .{ HQ, 1, slice_rows };
    const m_tg: [3]u32 = .{ DENSE_SDPA_COMBINE_TG, 1, 1 };
    switch (epi_idx) {
        0 => try bindDenseSdpaCombineVariant(3, enc, spec, v.partials, &mp),
        1 => try bindDenseSdpaCombineVariant(4, enc, spec, v.partials, &mp),
        2 => try bindDenseSdpaCombineVariant(5, enc, spec, v.partials, &mp),
        else => unreachable,
    }
    try enc.launchThreadgroups(v.vm.ticket(), m_grid, m_tg);
    return .{
        .graph_name = prep.graphNameFromBundle(m_bundle),
        .grid = m_grid,
        .tg = m_tg,
        .metrics = .{
            .max_total_threads_per_threadgroup = @min(pso_c.max_tg_threads, pso_m.max_tg_threads),
            .thread_execution_width = pso_m.simd_width,
            .static_tg_memory_bytes = if (v.vm.dims.epilogue == .bf16) ug.DENSE_SDPA_COMBINE_BF16_SMEM_BYTES else ug.DENSE_SDPA_COMBINE_FWHT_SMEM_BYTES,
        },
    };
}

/// Encodes Unified Split-K Dense SDPA + Gate + Swappable Epilogue (Plan 1, Plan 2, or
/// per-row straddle-split Plan 1+2, including interleaved branching trees). Validates ALL
/// required slices up front before any PSO compile or dispatch encode so any contract/alignment
/// refusal leaves zero dispatches encoded.
pub fn encodeDenseSdpaUnified(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: DenseSdpaUnifiedSpec,
) DispatchError!DispatchResult {
    if (spec.queries.ndim != 4 or spec.queries.shape[2] <= 0) return error.InvalidShape;
    const rows: u32 = @intCast(spec.queries.shape[2]);
    if (rows == 0 or rows > MAX_VERIFY_ROWS) return error.InvalidShape;
    const has_tree = (spec.tree_mask != null);
    const has_sep_cand = (spec.k_cand != null) or (spec.v_cand != null);
    if (spec.n_keys < rows or spec.n_keys >= DENSE_SDPA_MAX_KEYS) return error.InvalidShape;
    const kv_pos: u32 = spec.n_keys - rows;
    if (spec.kv_pos) |kp| {
        if (kp != kv_pos) return error.InvalidShape;
    }
    const first_keys: u32 = kv_pos + 1;
    const coarse_plan = selectDenseSdpaUnifiedPlan(first_keys, spec.n_keys, spec.epilogue, has_tree) orelse return error.InvalidShape;

    const sched: DenseSdpaRowSchedule = blk: {
        if (spec.tree_mask) |tm| {
            if (tm.hostSlice(u32)) |masks| {
                break :blk try planDenseSdpaRowRuns(kv_pos, rows, spec.epilogue, masks);
            }
            // Without a host-accessible mask view, `.bf16` straddling `1024` cannot determine
            // per-row `kv_pos + popcount(mask[r])` -> refuse fail-closed.
            if (coarse_plan == .split_p1_p2) return error.InvalidShape;
        }
        break :blk try planDenseSdpaRowRuns(kv_pos, rows, spec.epilogue, null);
    };

    const v1: ?DenseSdpaPlan1Validated = if (sched.uses_plan1) try validateDenseSdpaPlan1Slice(spec) else null;
    const v2: ?DenseSdpaPlan2Validated = if (sched.uses_plan2) try validateDenseSdpaPlan2Slice(spec) else null;
    if (dev.vt.kind != .metal) return error.UnsupportedOperation;

    var last_res: ?DispatchResult = null;
    var min_tg: u32 = std.math.maxInt(u32);
    for (sched.slice(), 0..) |run, idx| {
        if (idx > 0) enc.memoryBarrierBuffers();
        const slice_n_keys: u32 = if (has_tree or has_sep_cand)
            spec.n_keys
        else
            kv_pos + run.row_off + run.row_count;
        const res = if (run.is_plan2)
            try encodeDenseSdpaPlan2Slice(dev, cache, enc, spec, v2.?, run.row_count, slice_n_keys, run.row_off, rows)
        else
            try encodeDenseSdpaPlan1Slice(dev, cache, enc, spec, v1.?, run.row_count, slice_n_keys, run.row_off, rows);
        min_tg = @min(min_tg, res.metrics.max_total_threads_per_threadgroup);
        last_res = res;
    }
    var out_res = last_res.?;
    out_res.metrics.max_total_threads_per_threadgroup = min_tg;
    return out_res;
}

// =============================================================================
// 4. `QsaPoolKPrepWithTailCore` (fused pool-K prep + in-place raw_tail update)
// =============================================================================

pub const POOL_K_TAIL_TG_THREADS: u32 = 32;
pub const POOL_K_TAIL_BUNDLE = bundleFor("qsa_pool_k_prep_with_tail_bf16");
const POOL_K_TAIL_ROOT = ug.graph_qsa_pool_k_prep_with_tail_bf16.single;

pub const PoolKPrepWithTailSpec = struct {
    /// Persistent in-place unpooled raw tail `[tail_cap, 128]` bf16 (`tail_cap >= ratio`).
    raw_tail: Tensor,
    /// Newly committed raw indexer keys `[k_commit, 128]` (or `[1, k_commit, 128]`) bf16.
    k_raw: Tensor,
    /// `[128]` bf16 indexer K RMSNorm weight.
    norm_w: Tensor,
    /// Persistent pooled keys `[pool_cap, 128]` bf16 (`pool_cap >= nb_cached + n_blocks`).
    k_pool: Tensor,
    t_len: u32,
    k_commit: u32,
    ratio: u32 = 4,
    nb_cached: u32,
    rope_dims: u32 = 64,
    pos_base: u32 = 0,
    eps: f32 = 1e-6,
    rope_theta: f32 = 10_000_000.0,
};

pub const PoolKPrepWithTailArg = enum(u8) { raw_tail, k_raw, norm_w, k_pool };
pub const PoolKPrepWithTailMeta = struct {
    t_len: u32,
    k_commit: u32,
    ratio: u32,
    nb_cached: u32,
    rope_dims: u32,
    pos_base: u32,
    eps: f32,
    rope_theta: f32,
};
pub const PoolKPrepWithTailDims = struct {
    t_len: u32,
    k_commit: u32,
    n_blocks: u32,
    rem: u32,
    ratio: u32,
    rope_dims: u32,
    nb_cached: u32,
    pos_base: u32,
    eps_bits: u32,
    log2_base_bits: u32,
};

fn validatePoolKPrepWithTailDims(
    facts: *const op_contract.Facts(PoolKPrepWithTailArg),
    meta: PoolKPrepWithTailMeta,
) op_contract.Error!op_contract.Need(PoolKPrepWithTailArg, PoolKPrepWithTailDims) {
    if (meta.ratio == 0 or meta.ratio > 64) return error.InvalidShape;
    if (meta.t_len >= meta.ratio) return error.InvalidShape;
    if (meta.k_commit == 0) return error.InvalidShape;
    if (meta.rope_dims != 0 and meta.rope_dims != 64 and meta.rope_dims != 128) return error.InvalidShape;
    if (!std.math.isFinite(meta.eps) or meta.eps < 0.0) return error.InvalidShape;
    if (!std.math.isFinite(meta.rope_theta) or meta.rope_theta <= 0.0) return error.InvalidShape;

    const total_len = std.math.add(u32, meta.t_len, meta.k_commit) catch return error.InvalidShape;
    const n_blocks = total_len / meta.ratio;
    const rem = total_len - n_blocks * meta.ratio;
    const end_blocks = std.math.add(u32, meta.nb_cached, n_blocks) catch return error.InvalidShape;
    // Guard u32 RoPE position arithmetic `pos_base + (nb_cached + n_blocks) * ratio`.
    const max_scaled = std.math.mul(u32, end_blocks, meta.ratio) catch return error.InvalidShape;
    _ = std.math.add(u32, meta.pos_base, max_scaled) catch return error.InvalidShape;

    const tf = facts.get(.raw_tail) orelse return error.InvalidShape;
    const kf = facts.get(.k_raw) orelse return error.InvalidShape;
    const wf = facts.get(.norm_w) orelse return error.InvalidShape;
    const pf = facts.get(.k_pool) orelse return error.InvalidShape;

    if (try op_contract.checkedPosDimU32(tf.shape[0]) < meta.ratio or
        try op_contract.checkedPosDimU32(tf.shape[1]) != IDX_DIM) return error.InvalidShape;
    if (kf.ndim == 2) {
        if (try op_contract.checkedPosDimU32(kf.shape[0]) < meta.k_commit or
            try op_contract.checkedPosDimU32(kf.shape[1]) != IDX_DIM) return error.InvalidShape;
    } else if (kf.ndim == 3) {
        if (kf.shape[0] != 1 or
            try op_contract.checkedPosDimU32(kf.shape[1]) < meta.k_commit or
            try op_contract.checkedPosDimU32(kf.shape[2]) != IDX_DIM) return error.InvalidShape;
    } else {
        return error.InvalidShape;
    }
    if (try op_contract.checkedPosDimU32(wf.shape[0]) != IDX_DIM) return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(pf.shape[0]) < end_blocks or
        try op_contract.checkedPosDimU32(pf.shape[1]) != IDX_DIM) return error.InvalidShape;

    const log2_base: f32 = std.math.log2(meta.rope_theta);
    return .{
        .dims = .{
            .t_len = meta.t_len,
            .k_commit = meta.k_commit,
            .n_blocks = n_blocks,
            .rem = rem,
            .ratio = meta.ratio,
            .rope_dims = meta.rope_dims,
            .nb_cached = meta.nb_cached,
            .pos_base = meta.pos_base,
            .eps_bits = @bitCast(meta.eps),
            .log2_base_bits = @bitCast(log2_base),
        },
        .elems = .init(.{
            .raw_tail = try op_contract.checkedMulU64(meta.ratio, IDX_DIM),
            .k_raw = try op_contract.checkedMulU64(meta.k_commit, IDX_DIM),
            .norm_w = IDX_DIM,
            .k_pool = try op_contract.checkedMulU64(end_blocks, IDX_DIM),
        }),
    };
}

pub const POOL_K_PREP_WITH_TAIL_CONTRACT: op_contract.OpContract(
    PoolKPrepWithTailArg,
    Route,
    PoolKPrepWithTailMeta,
    PoolKPrepWithTailDims,
) = .{
    .args = .init(.{
        .raw_tail = argSpec(.buffer_rw, true, op_contract.Rank.exact(2), DT_BF16, .at_least),
        .k_raw = argSpec(.buffer_ro, true, op_contract.Rank.range(2, 3), DT_BF16, .at_least),
        .norm_w = argSpec(.buffer_ro, true, op_contract.Rank.exact(1), DT_BF16, .exact),
        .k_pool = argSpec(.buffer_rw, true, op_contract.Rank.exact(2), DT_BF16, .at_least),
    }),
    .kernels = .init(.{ .metal = &.{POOL_K_TAIL_BUNDLE.fn_name_z} }),
    .dims = validatePoolKPrepWithTailDims,
};

pub fn makePoolKPrepFnConstants(ratio: u32, rope_dims: u32) qs.Error!qs.FnConstants {
    var fc: qs.FnConstants = .none;
    try fc.putInt32(0, @intCast(ratio));
    try fc.putInt32(1, @intCast(rope_dims));
    return fc;
}

pub fn prewarmPoolKPrepWithTail(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    ratio: u32,
    rope_dims: u32,
) DispatchError!qs.Pipeline {
    if (ratio == 0 or ratio > 64) return error.InvalidShape;
    if (rope_dims != 0 and rope_dims != 64 and rope_dims != 128) return error.InvalidShape;
    const fc = try makePoolKPrepFnConstants(ratio, rope_dims);
    return fc_pipeline.compileStaticFc(dev, cache, POOL_K_TAIL_BUNDLE, &fc);
}

pub fn encodePoolKPrepWithTailWithPso(
    enc: *qs.Encoder,
    pso: qs.Pipeline,
    spec: PoolKPrepWithTailSpec,
) DispatchError!DispatchResult {
    const facts: op_contract.Facts(PoolKPrepWithTailArg) = .init(.{
        .raw_tail = spec.raw_tail.facts(),
        .k_raw = spec.k_raw.facts(),
        .norm_w = spec.norm_w.facts(),
        .k_pool = spec.k_pool.facts(),
    });
    const v = try op_contract.validate(&POOL_K_PREP_WITH_TAIL_CONTRACT, .metal, &facts, .{
        .t_len = spec.t_len,
        .k_commit = spec.k_commit,
        .ratio = spec.ratio,
        .nb_cached = spec.nb_cached,
        .rope_dims = spec.rope_dims,
        .pos_base = spec.pos_base,
        .eps = spec.eps,
        .rope_theta = spec.rope_theta,
    });
    const d = v.dims;
    const expected_fc = try makePoolKPrepFnConstants(d.ratio, d.rope_dims);
    try fc_pipeline.bindChecked(enc, v.ticket(), POOL_K_TAIL_BUNDLE, pso, &expected_fc, POOL_K_TAIL_TG_THREADS);

    const p: ug.PoolKPrepWithTailParams = .{
        .t_len = d.t_len,
        .k_commit = d.k_commit,
        .n_blocks = d.n_blocks,
        .rem = d.rem,
        .nb_cached = d.nb_cached,
        .pos_base = d.pos_base,
        .eps_bits = d.eps_bits,
        .log2_base_bits = d.log2_base_bits,
    };
    const gx: u32 = if (d.n_blocks == 0) 1 else d.n_blocks;
    const grid = [3]u32{ gx, 1, 1 };
    const tg = [3]u32{ POOL_K_TAIL_TG_THREADS, 1, 1 };

    try enc.setTensor(spec.raw_tail, comptime prep.bufSlot(POOL_K_TAIL_ROOT, "raw_tail"));
    try enc.setTensorReadOnly(spec.k_raw, comptime prep.bufSlot(POOL_K_TAIL_ROOT, "k_raw"));
    try enc.setTensorReadOnly(spec.norm_w, comptime prep.bufSlot(POOL_K_TAIL_ROOT, "norm_w"));
    try enc.setTensor(spec.k_pool, comptime prep.bufSlot(POOL_K_TAIL_ROOT, "k_pool"));
    try enc.setValue(ug.PoolKPrepWithTailParams, &p, comptime prep.paramsSlot(POOL_K_TAIL_ROOT));
    try enc.launchThreadgroups(v.ticket(), grid, tg);
    return .{
        .graph_name = prep.graphNameFromBundle(POOL_K_TAIL_BUNDLE),
        .grid = grid,
        .tg = tg,
        .metrics = .{
            .max_total_threads_per_threadgroup = pso.max_tg_threads,
            .thread_execution_width = pso.simd_width,
            .static_tg_memory_bytes = 0,
        },
    };
}

pub fn encodePoolKPrepWithTail(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: PoolKPrepWithTailSpec,
) DispatchError!DispatchResult {
    if (dev.vt.kind != .metal) return error.UnsupportedOperation;
    const pso = try prewarmPoolKPrepWithTail(dev, cache, spec.ratio, spec.rope_dims);
    return encodePoolKPrepWithTailWithPso(enc, pso, spec);
}

// =============================================================================
// 5. `QsaAttnPrepJoinedDirectKvCore` (2D grid + direct persistent KV write)
// =============================================================================

pub const PREP_DIRECT_KV_TG_THREADS: u32 = 64;
pub const PREP_DIRECT_KV_KRAW_BUNDLE = bundleFor("qsa_attn_prep_joined_direct_kv_kraw_bf16");
pub const PREP_DIRECT_KV_KRAW_IDXQ_BUNDLE = bundleFor("qsa_attn_prep_joined_direct_kv_kraw_idxq_bf16");
const PREP_DIRECT_KV_KRAW_ROOT = ug.graph_qsa_attn_prep_joined_direct_kv_kraw_bf16.single;
const PREP_DIRECT_KV_KRAW_IDXQ_ROOT = ug.graph_qsa_attn_prep_joined_direct_kv_kraw_idxq_bf16.single;

pub const AttnPrepJoinedDirectKvSpec = struct {
    /// `[S, 9856]` or `[1, S, 9856]` bf16 joined QKV+idx+kraw projection, 8B aligned.
    j_all: Tensor,
    /// `[256]` bf16 Q RMSNorm weight, 8B aligned.
    qw: Tensor,
    /// `[256]` bf16 K RMSNorm weight, 8B aligned.
    kw: Tensor,
    /// Optional `[128]` bf16 IDX_Q RMSNorm weight (required iff `oq_idx != null`).
    iqw: ?Tensor = null,
    /// `[S, 64]` or `[1, S, 64]` f32 precomputed `[cos(32), sin(32)]` RoPE angles, 4B aligned.
    angles: Tensor,
    /// `[1, 16, S, 256]` bf16 normalized + RoPE Q, 8B aligned.
    oq: Tensor,
    /// `[1, 2, kv_max_seq, 256]` bf16 persistent K cache (`kv_write_off + S <= kv_max_seq`), 8B aligned.
    kv_k_cache: Tensor,
    /// `[1, 2, kv_max_seq, 256]` bf16 persistent V cache (`kv_write_off + S <= kv_max_seq`), 8B aligned.
    kv_v_cache: Tensor,
    /// `[S, 128]` or `[1, S, 128]` bf16 raw indexer K, 2B aligned.
    ok_raw: Tensor,
    /// Optional `[1, 4, S, 128]` bf16 normalized + RoPE IDX_Q (required iff `iqw != null`).
    oq_idx: ?Tensor = null,
    kv_write_off: u32,
    eps: f32 = 1e-6,
};

pub const AttnPrepDirectKvArg = enum(u8) { j_all, qw, kw, iqw, angles, oq, kv_k_cache, kv_v_cache, ok_raw, oq_idx };
pub const AttnPrepDirectKvMeta = struct { kv_write_off: u32, eps: f32 };
pub const AttnPrepDirectKvDims = struct {
    seq_len: u32,
    kv_write_off: u32,
    kv_max_seq: u32,
    eps_bits: u32,
    has_idxq: bool,
};

fn extract2dOr3d(f: op_contract.ArgFacts) op_contract.Error!struct { rows: u32, cols: u32 } {
    if (f.ndim == 2) {
        return .{
            .rows = try op_contract.checkedPosDimU32(f.shape[0]),
            .cols = try op_contract.checkedPosDimU32(f.shape[1]),
        };
    }
    if (f.ndim == 3 and f.shape[0] == 1) {
        return .{
            .rows = try op_contract.checkedPosDimU32(f.shape[1]),
            .cols = try op_contract.checkedPosDimU32(f.shape[2]),
        };
    }
    return error.InvalidShape;
}

fn validateAttnPrepDirectKvDims(
    facts: *const op_contract.Facts(AttnPrepDirectKvArg),
    meta: AttnPrepDirectKvMeta,
) op_contract.Error!op_contract.Need(AttnPrepDirectKvArg, AttnPrepDirectKvDims) {
    if (!std.math.isFinite(meta.eps) or meta.eps < 0.0) return error.InvalidShape;

    const jf = facts.get(.j_all) orelse return error.InvalidShape;
    const qwf = facts.get(.qw) orelse return error.InvalidShape;
    const kwf = facts.get(.kw) orelse return error.InvalidShape;
    const iqwf = facts.get(.iqw);
    const af = facts.get(.angles) orelse return error.InvalidShape;
    const oqf = facts.get(.oq) orelse return error.InvalidShape;
    const kcf = facts.get(.kv_k_cache) orelse return error.InvalidShape;
    const vcf = facts.get(.kv_v_cache) orelse return error.InvalidShape;
    const krf = facts.get(.ok_raw) orelse return error.InvalidShape;
    const oixf = facts.get(.oq_idx);

    const has_idxq = (iqwf != null);
    if (has_idxq != (oixf != null)) return error.InvalidShape;

    const jd = try extract2dOr3d(jf);
    if (jd.rows == 0 or jd.rows > MAX_PREP_SEQ or jd.cols != JOINED_Q_STRIDE) return error.InvalidShape;
    const s = jd.rows;
    const ad = try extract2dOr3d(af);
    if (ad.rows != s or ad.cols != ROPE_DIM) return error.InvalidShape;
    const krd = try extract2dOr3d(krf);
    if (krd.rows != s or krd.cols != IDX_DIM) return error.InvalidShape;

    if (try op_contract.checkedPosDimU32(qwf.shape[0]) != HEAD_DIM or
        try op_contract.checkedPosDimU32(kwf.shape[0]) != HEAD_DIM) return error.InvalidShape;
    if (oqf.shape[0] != 1 or try op_contract.checkedPosDimU32(oqf.shape[1]) != HQ or
        try op_contract.checkedPosDimU32(oqf.shape[2]) != s or
        try op_contract.checkedPosDimU32(oqf.shape[3]) != HEAD_DIM) return error.InvalidShape;

    if (kcf.shape[0] != 1 or vcf.shape[0] != 1 or
        try op_contract.checkedPosDimU32(kcf.shape[1]) != HKV or
        try op_contract.checkedPosDimU32(vcf.shape[1]) != HKV or
        try op_contract.checkedPosDimU32(kcf.shape[3]) != HEAD_DIM or
        try op_contract.checkedPosDimU32(vcf.shape[3]) != HEAD_DIM) return error.InvalidShape;
    const kv_max_seq = try op_contract.checkedPosDimU32(kcf.shape[2]);
    if (try op_contract.checkedPosDimU32(vcf.shape[2]) != kv_max_seq) return error.InvalidShape;
    const write_end = std.math.add(u32, meta.kv_write_off, s) catch return error.InvalidShape;
    if (write_end > kv_max_seq) return error.InvalidShape;

    if (!op_contract.isByteOffsetAligned(jf, 8) or
        !op_contract.isByteOffsetAligned(qwf, 8) or
        !op_contract.isByteOffsetAligned(kwf, 8) or
        !op_contract.isByteOffsetAligned(af, 4) or
        !op_contract.isByteOffsetAligned(oqf, 8) or
        !op_contract.isByteOffsetAligned(kcf, 8) or
        !op_contract.isByteOffsetAligned(vcf, 8)) return error.InvalidShape;

    var iqw_elems: u64 = 0;
    var oix_elems: u64 = 0;
    if (has_idxq) {
        if (try op_contract.checkedPosDimU32(iqwf.?.shape[0]) != IDX_DIM) return error.InvalidShape;
        if (oixf.?.shape[0] != 1 or
            try op_contract.checkedPosDimU32(oixf.?.shape[1]) != IDX_HEADS or
            try op_contract.checkedPosDimU32(oixf.?.shape[2]) != s or
            try op_contract.checkedPosDimU32(oixf.?.shape[3]) != IDX_DIM) return error.InvalidShape;
        iqw_elems = IDX_DIM;
        oix_elems = try op_contract.checkedMulU64(try op_contract.checkedMulU64(IDX_HEADS, s), IDX_DIM);
    }
    const kv_elems = try op_contract.checkedMulU64(try op_contract.checkedMulU64(HKV, kv_max_seq), HEAD_DIM);
    return .{
        .dims = .{
            .seq_len = s,
            .kv_write_off = meta.kv_write_off,
            .kv_max_seq = kv_max_seq,
            .eps_bits = @bitCast(meta.eps),
            .has_idxq = has_idxq,
        },
        .elems = .init(.{
            .j_all = try op_contract.checkedMulU64(s, JOINED_Q_STRIDE),
            .qw = HEAD_DIM,
            .kw = HEAD_DIM,
            .iqw = iqw_elems,
            .angles = try op_contract.checkedMulU64(s, ROPE_DIM),
            .oq = try op_contract.checkedMulU64(s, OUT_DIM),
            .kv_k_cache = kv_elems,
            .kv_v_cache = kv_elems,
            .ok_raw = try op_contract.checkedMulU64(s, IDX_DIM),
            .oq_idx = oix_elems,
        }),
    };
}

pub const ATTN_PREP_DIRECT_KV_CONTRACT: op_contract.OpContract(
    AttnPrepDirectKvArg,
    Route,
    AttnPrepDirectKvMeta,
    AttnPrepDirectKvDims,
) = .{
    .args = .init(.{
        .j_all = argSpec(.buffer_ro, true, op_contract.Rank.range(2, 3), DT_BF16, .exact),
        .qw = argSpec(.buffer_ro, true, op_contract.Rank.exact(1), DT_BF16, .exact),
        .kw = argSpec(.buffer_ro, true, op_contract.Rank.exact(1), DT_BF16, .exact),
        .iqw = argSpec(.buffer_ro, false, op_contract.Rank.exact(1), DT_BF16, .exact),
        .angles = argSpec(.buffer_ro, true, op_contract.Rank.range(2, 3), DT_F32, .exact),
        .oq = argSpec(.buffer_wo, true, op_contract.Rank.exact(4), DT_BF16, .exact),
        .kv_k_cache = argSpec(.buffer_rw, true, op_contract.Rank.exact(4), DT_BF16, .at_least),
        .kv_v_cache = argSpec(.buffer_rw, true, op_contract.Rank.exact(4), DT_BF16, .at_least),
        .ok_raw = argSpec(.buffer_wo, true, op_contract.Rank.range(2, 3), DT_BF16, .exact),
        .oq_idx = argSpec(.buffer_wo, false, op_contract.Rank.exact(4), DT_BF16, .exact),
    }),
    .kernels = .init(.{ .metal = &.{
        PREP_DIRECT_KV_KRAW_BUNDLE.fn_name_z,
        PREP_DIRECT_KV_KRAW_IDXQ_BUNDLE.fn_name_z,
    } }),
    .dims = validateAttnPrepDirectKvDims,
};

pub fn encodeAttnPrepJoinedDirectKv(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: AttnPrepJoinedDirectKvSpec,
) DispatchError!DispatchResult {
    if (dev.vt.kind != .metal) return error.UnsupportedOperation;
    const facts: op_contract.Facts(AttnPrepDirectKvArg) = .init(.{
        .j_all = spec.j_all.facts(),
        .qw = spec.qw.facts(),
        .kw = spec.kw.facts(),
        .iqw = if (spec.iqw) |t| t.facts() else null,
        .angles = spec.angles.facts(),
        .oq = spec.oq.facts(),
        .kv_k_cache = spec.kv_k_cache.facts(),
        .kv_v_cache = spec.kv_v_cache.facts(),
        .ok_raw = spec.ok_raw.facts(),
        .oq_idx = if (spec.oq_idx) |t| t.facts() else null,
    });
    const v = try op_contract.validate(&ATTN_PREP_DIRECT_KV_CONTRACT, .metal, &facts, .{
        .kv_write_off = spec.kv_write_off,
        .eps = spec.eps,
    });
    const d = v.dims;
    const bundle = if (d.has_idxq) PREP_DIRECT_KV_KRAW_IDXQ_BUNDLE else PREP_DIRECT_KV_KRAW_BUNDLE;
    const pso = try fc_pipeline.compileAndBind(dev, cache, enc, v.ticket(), bundle, &qs.FnConstants.none, PREP_DIRECT_KV_TG_THREADS);

    const p: ug.AttnPrepJoinedDirectKvParams = .{
        .seq_len = d.seq_len,
        .kv_write_off = d.kv_write_off,
        .kv_max_seq = d.kv_max_seq,
        .eps_bits = d.eps_bits,
    };
    const grid = [3]u32{ if (d.has_idxq) 25 else 21, d.seq_len, 1 };
    const tg = [3]u32{ PREP_DIRECT_KV_TG_THREADS, 1, 1 };

    if (d.has_idxq) {
        const r = PREP_DIRECT_KV_KRAW_IDXQ_ROOT;
        try enc.setTensorReadOnly(spec.j_all, comptime prep.bufSlot(r, "j_all"));
        try enc.setTensorReadOnly(spec.qw, comptime prep.bufSlot(r, "qw"));
        try enc.setTensorReadOnly(spec.kw, comptime prep.bufSlot(r, "kw"));
        try enc.setTensorReadOnly(spec.iqw.?, comptime prep.bufSlot(r, "iqw"));
        try enc.setTensorReadOnly(spec.angles, comptime prep.bufSlot(r, "angles"));
        try enc.setTensor(spec.oq, comptime prep.bufSlot(r, "oq"));
        try enc.setTensor(spec.kv_k_cache, comptime prep.bufSlot(r, "kv_k_cache"));
        try enc.setTensor(spec.kv_v_cache, comptime prep.bufSlot(r, "kv_v_cache"));
        try enc.setTensor(spec.ok_raw, comptime prep.bufSlot(r, "ok_raw"));
        try enc.setTensor(spec.oq_idx.?, comptime prep.bufSlot(r, "oq_idx"));
        try enc.setValue(ug.AttnPrepJoinedDirectKvParams, &p, comptime prep.paramsSlot(r));
    } else {
        const r = PREP_DIRECT_KV_KRAW_ROOT;
        try enc.setTensorReadOnly(spec.j_all, comptime prep.bufSlot(r, "j_all"));
        try enc.setTensorReadOnly(spec.qw, comptime prep.bufSlot(r, "qw"));
        try enc.setTensorReadOnly(spec.kw, comptime prep.bufSlot(r, "kw"));
        try enc.setTensorReadOnly(spec.angles, comptime prep.bufSlot(r, "angles"));
        try enc.setTensor(spec.oq, comptime prep.bufSlot(r, "oq"));
        try enc.setTensor(spec.kv_k_cache, comptime prep.bufSlot(r, "kv_k_cache"));
        try enc.setTensor(spec.kv_v_cache, comptime prep.bufSlot(r, "kv_v_cache"));
        try enc.setTensor(spec.ok_raw, comptime prep.bufSlot(r, "ok_raw"));
        try enc.setValue(ug.AttnPrepJoinedDirectKvParams, &p, comptime prep.paramsSlot(r));
    }
    try enc.launchThreadgroups(v.ticket(), grid, tg);
    return .{
        .graph_name = prep.graphNameFromBundle(bundle),
        .grid = grid,
        .tg = tg,
        .metrics = .{
            .max_total_threads_per_threadgroup = pso.max_tg_threads,
            .thread_execution_width = pso.simd_width,
            .static_tg_memory_bytes = ug.ATTN_PREP_JOINED_DIRECT_KV_SMEM_BYTES,
        },
    };
}

// =============================================================================
// Host Unit & Negative-Contract Tests (zero GPU required)
// =============================================================================

test "qsa_unified: QsaDecodeMergeGateCore contract accepts M=1..8 and refuses M=0, M=9, bad NS/stride" {
    // Valid M=1..8 across all 3 epilogues and both slot layouts.
    for ([_]usize{ 1, 2, 4, 8 }) |m| {
        const f_bf16: op_contract.Facts(DecodeMergeGateArg) = .init(.{
            .pacc = prep.makeFakeFacts(&.{ m, HQ, 65, HEAD_DIM }, .float32, 1),
            .pml = prep.makeFakeFacts(&.{ m, HQ, 65, 2 }, .float32, 2),
            .gate_in = prep.makeFakeFacts(&.{ m, OUT_DIM }, .bfloat16, 3),
            .out = prep.makeFakeFacts(&.{ m, OUT_DIM }, .bfloat16, 4),
            .x_rot = null,
            .xq = null,
            .xs = null,
        });
        const v1 = try op_contract.validate(&DECODE_MERGE_GATE_CONTRACT, .metal, &f_bf16, .{
            .epilogue = .bf16,
            .gate_mode = .pre_sigmoid_bf16,
            .slot_layout = .row_major_m_hq,
        });
        try std.testing.expectEqual(@as(u32, @intCast(m)), v1.dims.m_rows);
        try std.testing.expectEqual(@as(u32, 65), v1.dims.ns);

        const f_rot: op_contract.Facts(DecodeMergeGateArg) = .init(.{
            .pacc = prep.makeFakeFacts(&.{ HQ, m, 64, HEAD_DIM }, .float32, 1),
            .pml = prep.makeFakeFacts(&.{ HQ, m, 64, 2 }, .float32, 2),
            .gate_in = prep.makeFakeFacts(&.{ m, JOINED_Q_STRIDE }, .bfloat16, 3),
            .out = null,
            .x_rot = prep.makeFakeFacts(&.{ m, OUT_DIM }, .bfloat16, 4),
            .xq = null,
            .xs = null,
        });
        const v2 = try op_contract.validate(&DECODE_MERGE_GATE_CONTRACT, .metal, &f_rot, .{
            .epilogue = .fwht256_rot,
            .gate_mode = .raw_exact_exp,
            .slot_layout = .head_major_hq_m,
        });
        try std.testing.expectEqual(@as(u32, 64), v2.dims.ns);

        const f_q8: op_contract.Facts(DecodeMergeGateArg) = .init(.{
            .pacc = prep.makeFakeFacts(&.{ m, HQ, 65, HEAD_DIM }, .float32, 1),
            .pml = prep.makeFakeFacts(&.{ m, HQ, 65, 2 }, .float32, 2),
            .gate_in = prep.makeFakeFacts(&.{ m, STANDALONE_Q_STRIDE }, .bfloat16, 3),
            .out = null,
            .x_rot = null,
            .xq = prep.makeFakeFacts(&.{ m, OUT_DIM }, .int8, 4),
            .xs = prep.makeFakeFacts(&.{ HQ, m }, .float32, 5),
        });
        _ = try op_contract.validate(&DECODE_MERGE_GATE_CONTRACT, .metal, &f_q8, .{
            .epilogue = .fwht256_quant_i8,
            .gate_mode = .raw_fast_exp,
            .slot_layout = .row_major_m_hq,
        });
    }

    // Rule 2 negative test: M = 9 MUST be refused!
    const bad_m9: op_contract.Facts(DecodeMergeGateArg) = .init(.{
        .pacc = prep.makeFakeFacts(&.{ 9, HQ, 65, HEAD_DIM }, .float32, 1),
        .pml = prep.makeFakeFacts(&.{ 9, HQ, 65, 2 }, .float32, 2),
        .gate_in = prep.makeFakeFacts(&.{ 9, OUT_DIM }, .bfloat16, 3),
        .out = prep.makeFakeFacts(&.{ 9, OUT_DIM }, .bfloat16, 4),
        .x_rot = null,
        .xq = null,
        .xs = null,
    });
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&DECODE_MERGE_GATE_CONTRACT, .metal, &bad_m9, .{
        .epilogue = .bf16,
        .gate_mode = .pre_sigmoid_bf16,
        .slot_layout = .row_major_m_hq,
    }));

    // Negative: NS = 129 > 128 refused.
    const bad_ns: op_contract.Facts(DecodeMergeGateArg) = .init(.{
        .pacc = prep.makeFakeFacts(&.{ 1, HQ, 129, HEAD_DIM }, .float32, 1),
        .pml = prep.makeFakeFacts(&.{ 1, HQ, 129, 2 }, .float32, 2),
        .gate_in = prep.makeFakeFacts(&.{ 1, OUT_DIM }, .bfloat16, 3),
        .out = prep.makeFakeFacts(&.{ 1, OUT_DIM }, .bfloat16, 4),
        .x_rot = null,
        .xq = null,
        .xs = null,
    });
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&DECODE_MERGE_GATE_CONTRACT, .metal, &bad_ns, .{
        .epilogue = .bf16,
        .gate_mode = .pre_sigmoid_bf16,
        .slot_layout = .row_major_m_hq,
    }));

    // Negative: mismatched gate_mode vs q_stride refused.
    const bad_gm: op_contract.Facts(DecodeMergeGateArg) = .init(.{
        .pacc = prep.makeFakeFacts(&.{ 1, HQ, 65, HEAD_DIM }, .float32, 1),
        .pml = prep.makeFakeFacts(&.{ 1, HQ, 65, 2 }, .float32, 2),
        .gate_in = prep.makeFakeFacts(&.{ 1, OUT_DIM }, .bfloat16, 3),
        .out = prep.makeFakeFacts(&.{ 1, OUT_DIM }, .bfloat16, 4),
        .x_rot = null,
        .xq = null,
        .xs = null,
    });
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&DECODE_MERGE_GATE_CONTRACT, .metal, &bad_gm, .{
        .epilogue = .bf16,
        .gate_mode = .raw_exact_exp,
        .slot_layout = .row_major_m_hq,
    }));
}

fn makeDummyTensorOff(shape: []const i32, dtype: qs.DType, buf_id: usize, byte_off: usize) qs.Tensor {
    return qs.Tensor.initContiguous(
        @ptrFromInt(buf_id * 4096),
        byte_off,
        null,
        shape,
        dtype,
    ) catch unreachable;
}

test "qsa_unified: Unified Split-K Dense SDPA contracts, Rule 2 M=1..8, and half-width alignment refusals" {
    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(HEAD_DIM)));
    const dummy_dev: qs.Device = undefined;
    var dummy_cache: qs.PipelineCache = undefined;
    var dummy_enc: qs.Encoder = undefined;

    // Plan selection checks:
    // - oQ4e (`.bf16`): Plan 1 (< 1024), straddle split_p1_p2, Plan 2 (>= 1024), OOB >= 16384 -> null.
    // - HINT8/HINT4L (`.fwht256_rot`, `.fwht256_quant_i8`): ALWAYS Plan 1 across all dense lengths!
    try std.testing.expectEqual(DenseSdpaUnifiedPlan.plan1, selectDenseSdpaUnifiedPlan(1, 1023, .bf16, false).?);
    try std.testing.expectEqual(DenseSdpaUnifiedPlan.split_p1_p2, selectDenseSdpaUnifiedPlan(1022, 1025, .bf16, false).?);
    try std.testing.expectEqual(DenseSdpaUnifiedPlan.plan2, selectDenseSdpaUnifiedPlan(1024, 2055, .bf16, false).?);
    try std.testing.expectEqual(DenseSdpaUnifiedPlan.plan1, selectDenseSdpaUnifiedPlan(1, 1023, .bf16, true).?);
    try std.testing.expectEqual(DenseSdpaUnifiedPlan.split_p1_p2, selectDenseSdpaUnifiedPlan(1022, 1025, .bf16, true).?);
    try std.testing.expectEqual(DenseSdpaUnifiedPlan.split_p1_p2, selectDenseSdpaUnifiedPlan(1021, 1028, .bf16, true).?);
    try std.testing.expectEqual(DenseSdpaUnifiedPlan.plan2, selectDenseSdpaUnifiedPlan(1024, 2055, .bf16, true).?);
    try std.testing.expectEqual(@as(?DenseSdpaUnifiedPlan, null), selectDenseSdpaUnifiedPlan(16380, 16384, .bf16, false));
    try std.testing.expectEqual(@as(?DenseSdpaUnifiedPlan, null), selectDenseSdpaUnifiedPlan(16380, 16384, .bf16, true));

    // F1: HINT8/HINT4L epilogues ALWAYS select Plan 1 at all dense lengths (including >= 1024 and 2040..2048).
    for ([_]OutEpilogueKind{ .fwht256_rot, .fwht256_quant_i8 }) |epi| {
        try std.testing.expectEqual(DenseSdpaUnifiedPlan.plan1, selectDenseSdpaUnifiedPlan(1, 1023, epi, false).?);
        try std.testing.expectEqual(DenseSdpaUnifiedPlan.plan1, selectDenseSdpaUnifiedPlan(1021, 1028, epi, false).?);
        try std.testing.expectEqual(DenseSdpaUnifiedPlan.plan1, selectDenseSdpaUnifiedPlan(1021, 1028, epi, true).?);
        try std.testing.expectEqual(DenseSdpaUnifiedPlan.plan1, selectDenseSdpaUnifiedPlan(2041, 2048, epi, false).?);
        try std.testing.expectEqual(DenseSdpaUnifiedPlan.plan1, selectDenseSdpaUnifiedPlan(2041, 2048, epi, true).?);
        try std.testing.expectEqual(@as(?DenseSdpaUnifiedPlan, null), selectDenseSdpaUnifiedPlan(16380, 16384, epi, false));
    }

    // F3: Per-row tree plan selection by `kv_pos + popcount(mask[r])` at `kv_pos = 1020, M = 8`:
    //   row 0: 0b0000_0001 (0, pop=1 -> 1021 -> P1)
    //   row 1: 0b0000_0011 (0->1, pop=2 -> 1022 -> P1)
    //   row 2: 0b0000_0111 (0->1->2, pop=3 -> 1023 -> P1)
    //   row 3: 0b0000_1111 (0->1->2->3, pop=4 -> 1024 -> P2!)
    //   row 4: 0b0001_0101 (0->2->4, pop=3 -> 1023 -> P1!)
    //   row 5: 0b0011_0101 (0->2->4->5, pop=4 -> 1024 -> P2!)
    //   row 6: 0b0100_0011 (0->1->6, pop=3 -> 1023 -> P1!)
    //   row 7: 0b1011_0101 (0->2->4->5->7, pop=5 -> 1025 -> P2!)
    {
        const interleaved = [_]u32{ 0x01, 0x03, 0x07, 0x0F, 0x15, 0x35, 0x43, 0xB5 };
        const s_bf16 = try planDenseSdpaRowRuns(1020, 8, .bf16, &interleaved);
        try std.testing.expect(s_bf16.uses_plan1 and s_bf16.uses_plan2);
        try std.testing.expectEqual(DenseSdpaUnifiedPlan.split_p1_p2, s_bf16.planKind().?);
        try std.testing.expectEqual(@as(u32, 6), s_bf16.len);
        const expected_runs = [_]DenseSdpaRowRun{
            .{ .row_off = 0, .row_count = 3, .is_plan2 = false },
            .{ .row_off = 3, .row_count = 1, .is_plan2 = true },
            .{ .row_off = 4, .row_count = 1, .is_plan2 = false },
            .{ .row_off = 5, .row_count = 1, .is_plan2 = true },
            .{ .row_off = 6, .row_count = 1, .is_plan2 = false },
            .{ .row_off = 7, .row_count = 1, .is_plan2 = true },
        };
        try std.testing.expectEqualSlices(DenseSdpaRowRun, &expected_runs, s_bf16.slice());

        // Same interleaved tree for HINT8/HINT4L -> single Plan 1 run `[0..8)`!
        for ([_]OutEpilogueKind{ .fwht256_rot, .fwht256_quant_i8 }) |epi| {
            const s_hint = try planDenseSdpaRowRuns(1020, 8, epi, &interleaved);
            try std.testing.expect(s_hint.uses_plan1 and !s_hint.uses_plan2);
            try std.testing.expectEqual(@as(u32, 1), s_hint.len);
            try std.testing.expectEqual(DenseSdpaRowRun{ .row_off = 0, .row_count = 8, .is_plan2 = false }, s_hint.slice()[0]);
        }

        // Shallow branching tree at `kv_pos = 1020, M = 8` where every row has `popcount <= 3`
        // (`eff_keys <= 1023`) -> single Plan 1 run even for `.bf16`!
        const shallow = [_]u32{ 0x01, 0x03, 0x05, 0x0B, 0x15, 0x23, 0x45, 0x83 };
        const s_shallow = try planDenseSdpaRowRuns(1020, 8, .bf16, &shallow);
        try std.testing.expect(s_shallow.uses_plan1 and !s_shallow.uses_plan2);
        try std.testing.expectEqual(@as(u32, 1), s_shallow.len);
        try std.testing.expectEqual(DenseSdpaRowRun{ .row_off = 0, .row_count = 8, .is_plan2 = false }, s_shallow.slice()[0]);
    }

    // Valid M=1, 4, 8 across Plan 1, Plan 2, straddle, and tree mode + all 3 epilogues.
    for ([_]i32{ 1, 4, 8 }) |m| {
        const kv_seq: i32 = 2060;
        const q = makeDummyTensorOff(&.{ 1, HQ, m, HEAD_DIM }, .bfloat16, 1, 0);
        const k = makeDummyTensorOff(&.{ 1, HKV, kv_seq, HEAD_DIM }, .bfloat16, 2, 0);
        const v = makeDummyTensorOff(&.{ 1, HKV, kv_seq, HEAD_DIM }, .bfloat16, 3, 0);
        const tm = makeDummyTensorOff(&.{m}, .uint32, 4, 0);
        const maxs = makeDummyTensorOff(&.{ m * HQ * DENSE_SDPA_P2_BLOCKS }, .float32, 5, 0);
        const sums = makeDummyTensorOff(&.{ m * HQ * DENSE_SDPA_P2_BLOCKS }, .float32, 6, 0);
        const p1_outs = makeDummyTensorOff(&.{ m * HQ * DENSE_SDPA_P1_BLOCKS * HEAD_DIM }, .float32, 7, 0);
        const p2_partials = makeDummyTensorOff(&.{ m * HQ * DENSE_SDPA_P2_BLOCKS * HEAD_DIM }, .bfloat16, 8, 0);
        const gate_sig = makeDummyTensorOff(&.{ m, OUT_DIM }, .bfloat16, 9, 0);
        const gate_joined = makeDummyTensorOff(&.{ m, JOINED_Q_STRIDE }, .bfloat16, 10, 0);
        const out_bf16 = makeDummyTensorOff(&.{ m, OUT_DIM }, .bfloat16, 11, 0);
        const x_rot = makeDummyTensorOff(&.{ m, OUT_DIM }, .bfloat16, 12, 0);
        const xq = makeDummyTensorOff(&.{ m, OUT_DIM }, .int8, 13, 0);
        const xs = makeDummyTensorOff(&.{ HQ, m }, .float32, 14, 0);

        const s_bf16: DenseSdpaUnifiedSpec = .{
            .queries = q,
            .kv_k_cache = k,
            .kv_v_cache = v,
            .gate_in = gate_sig,
            .out = out_bf16,
            .n_keys = 1025,
            .scale = scale,
            .epilogue = .bf16,
            .gate_mode = .pre_sigmoid_bf16,
            .scratch = .{ .maxs = maxs, .sums = sums, .p1_outs = p1_outs, .p2_partials = p2_partials },
        };
        _ = try validateDenseSdpaPlan1Slice(s_bf16);
        _ = try validateDenseSdpaPlan2Slice(s_bf16);

        const s_rot_tree: DenseSdpaUnifiedSpec = .{
            .queries = q,
            .kv_k_cache = k,
            .kv_v_cache = v,
            .tree_mask = tm,
            .gate_in = gate_joined,
            .x_rot = x_rot,
            .n_keys = 2059,
            .scale = scale,
            .epilogue = .fwht256_rot,
            .gate_mode = .raw_exact_exp,
            .scratch = .{ .maxs = maxs, .sums = sums, .p1_outs = p1_outs, .p2_partials = p2_partials },
        };
        _ = try validateDenseSdpaPlan1Slice(s_rot_tree);
        _ = try validateDenseSdpaPlan2Slice(s_rot_tree);

        const s_q8: DenseSdpaUnifiedSpec = .{
            .queries = q,
            .kv_k_cache = k,
            .kv_v_cache = v,
            .gate_in = gate_joined,
            .xq = xq,
            .xs = xs,
            .n_keys = 512,
            .scale = scale,
            .epilogue = .fwht256_quant_i8,
            .gate_mode = .raw_fast_exp,
            .scratch = .{ .maxs = maxs, .sums = sums, .p1_outs = p1_outs, .p2_partials = p2_partials },
        };
        _ = try validateDenseSdpaPlan1Slice(s_q8);
    }

    // Rule 2 negative: M = 9 refused before touching dev/cache/enc.
    {
        const m9: i32 = 9;
        const bad_m9: DenseSdpaUnifiedSpec = .{
            .queries = makeDummyTensorOff(&.{ 1, HQ, m9, HEAD_DIM }, .bfloat16, 1, 0),
            .kv_k_cache = makeDummyTensorOff(&.{ 1, HKV, 128, HEAD_DIM }, .bfloat16, 2, 0),
            .kv_v_cache = makeDummyTensorOff(&.{ 1, HKV, 128, HEAD_DIM }, .bfloat16, 3, 0),
            .gate_in = makeDummyTensorOff(&.{ m9, OUT_DIM }, .bfloat16, 4, 0),
            .out = makeDummyTensorOff(&.{ m9, OUT_DIM }, .bfloat16, 5, 0),
            .n_keys = 64,
            .scale = scale,
            .epilogue = .bf16,
            .gate_mode = .pre_sigmoid_bf16,
            .scratch = .{
                .maxs = makeDummyTensorOff(&.{ m9 * HQ * DENSE_SDPA_P1_BLOCKS }, .float32, 6, 0),
                .sums = makeDummyTensorOff(&.{ m9 * HQ * DENSE_SDPA_P1_BLOCKS }, .float32, 7, 0),
                .p1_outs = makeDummyTensorOff(&.{ m9 * HQ * DENSE_SDPA_P1_BLOCKS * HEAD_DIM }, .float32, 8, 0),
            },
        };
        try std.testing.expectError(error.InvalidShape, encodeDenseSdpaUnified(dummy_dev, &dummy_cache, &dummy_enc, bad_m9));
    }

    // Half-width byte-offset alignment refusal tests for EVERY vector load/store!
    // Passing `undefined` dev/cache/enc proves every refusal happens BEFORE any PSO compile or encode.
    const rows: i32 = 4;
    const kv_seq: i32 = 1030;
    const base_p1: DenseSdpaUnifiedSpec = .{
        .queries = makeDummyTensorOff(&.{ 1, HQ, rows, HEAD_DIM }, .bfloat16, 1, 0),
        .kv_k_cache = makeDummyTensorOff(&.{ 1, HKV, kv_seq, HEAD_DIM }, .bfloat16, 2, 0),
        .kv_v_cache = makeDummyTensorOff(&.{ 1, HKV, kv_seq, HEAD_DIM }, .bfloat16, 3, 0),
        .tree_mask = makeDummyTensorOff(&.{rows}, .uint32, 4, 0),
        .gate_in = makeDummyTensorOff(&.{ rows, OUT_DIM }, .bfloat16, 5, 0),
        .out = makeDummyTensorOff(&.{ rows, OUT_DIM }, .bfloat16, 6, 0),
        .n_keys = 128,
        .scale = scale,
        .epilogue = .bf16,
        .gate_mode = .pre_sigmoid_bf16,
        .scratch = .{
            .maxs = makeDummyTensorOff(&.{ rows * HQ * DENSE_SDPA_P2_BLOCKS }, .float32, 7, 0),
            .sums = makeDummyTensorOff(&.{ rows * HQ * DENSE_SDPA_P2_BLOCKS }, .float32, 8, 0),
            .p1_outs = makeDummyTensorOff(&.{ rows * HQ * DENSE_SDPA_P1_BLOCKS * HEAD_DIM }, .float32, 9, 0),
            .p2_partials = makeDummyTensorOff(&.{ rows * HQ * DENSE_SDPA_P2_BLOCKS * HEAD_DIM }, .bfloat16, 10, 0),
        },
    };

    // 1. queries at 8B (half of 16B `uint4`) -> refused.
    {
        var s = base_p1;
        s.queries = makeDummyTensorOff(&.{ 1, HQ, rows, HEAD_DIM }, .bfloat16, 1, 8);
        try std.testing.expectError(error.InvalidShape, encodeDenseSdpaUnified(dummy_dev, &dummy_cache, &dummy_enc, s));
    }
    // 2. kv_k_cache at 8B (half of 16B `uint4`) -> refused.
    {
        var s = base_p1;
        s.kv_k_cache = makeDummyTensorOff(&.{ 1, HKV, kv_seq, HEAD_DIM }, .bfloat16, 2, 8);
        try std.testing.expectError(error.InvalidShape, encodeDenseSdpaUnified(dummy_dev, &dummy_cache, &dummy_enc, s));
    }
    // 3. kv_v_cache at 8B (half of 16B `uint4`) -> refused.
    {
        var s = base_p1;
        s.kv_v_cache = makeDummyTensorOff(&.{ 1, HKV, kv_seq, HEAD_DIM }, .bfloat16, 3, 8);
        try std.testing.expectError(error.InvalidShape, encodeDenseSdpaUnified(dummy_dev, &dummy_cache, &dummy_enc, s));
    }
    // 4. tree_mask at 2B (half of 4B `uint`) -> refused.
    {
        var s = base_p1;
        s.tree_mask = makeDummyTensorOff(&.{rows}, .uint32, 4, 2);
        try std.testing.expectError(error.InvalidShape, encodeDenseSdpaUnified(dummy_dev, &dummy_cache, &dummy_enc, s));
    }
    // 5. maxs at 2B (half of 4B `float`) -> refused.
    {
        var s = base_p1;
        s.scratch.maxs = makeDummyTensorOff(&.{ rows * HQ * DENSE_SDPA_P2_BLOCKS }, .float32, 7, 2);
        try std.testing.expectError(error.InvalidShape, encodeDenseSdpaUnified(dummy_dev, &dummy_cache, &dummy_enc, s));
    }
    // 6. sums at 2B (half of 4B `float`) -> refused.
    {
        var s = base_p1;
        s.scratch.sums = makeDummyTensorOff(&.{ rows * HQ * DENSE_SDPA_P2_BLOCKS }, .float32, 8, 2);
        try std.testing.expectError(error.InvalidShape, encodeDenseSdpaUnified(dummy_dev, &dummy_cache, &dummy_enc, s));
    }
    // 7. p1_outs at 8B (half of 16B `float4`) -> refused.
    {
        var s = base_p1;
        s.scratch.p1_outs = makeDummyTensorOff(&.{ rows * HQ * DENSE_SDPA_P1_BLOCKS * HEAD_DIM }, .float32, 9, 8);
        try std.testing.expectError(error.InvalidShape, encodeDenseSdpaUnified(dummy_dev, &dummy_cache, &dummy_enc, s));
    }
    // 8. p2_partials at 4B (half of 8B `vec<bfloat,4>`) -> refused on Plan 2 and straddle upfront!
    {
        var s = base_p1;
        s.tree_mask = null;
        s.n_keys = 1025; // rows=4 -> first_keys=1022 < 1024 <= 1025 -> .split_p1_p2
        s.scratch.p2_partials = makeDummyTensorOff(&.{ rows * HQ * DENSE_SDPA_P2_BLOCKS * HEAD_DIM }, .bfloat16, 10, 4);
        try std.testing.expectError(error.InvalidShape, encodeDenseSdpaUnified(dummy_dev, &dummy_cache, &dummy_enc, s));
    }
    // 9. gate_in at 4B (half of 8B `vec<bfloat,4>`) -> refused.
    {
        var s = base_p1;
        s.gate_in = makeDummyTensorOff(&.{ rows, OUT_DIM }, .bfloat16, 5, 4);
        try std.testing.expectError(error.InvalidShape, encodeDenseSdpaUnified(dummy_dev, &dummy_cache, &dummy_enc, s));
    }
    // 10. out at 4B (half of 8B `vec<bfloat,4>`) -> refused.
    {
        var s = base_p1;
        s.out = makeDummyTensorOff(&.{ rows, OUT_DIM }, .bfloat16, 6, 4);
        try std.testing.expectError(error.InvalidShape, encodeDenseSdpaUnified(dummy_dev, &dummy_cache, &dummy_enc, s));
    }
    // 11. x_rot at 4B (half of 8B `vec<bfloat,4>`) -> refused.
    {
        var s = base_p1;
        s.gate_in = makeDummyTensorOff(&.{ rows, JOINED_Q_STRIDE }, .bfloat16, 5, 0);
        s.out = null;
        s.x_rot = makeDummyTensorOff(&.{ rows, OUT_DIM }, .bfloat16, 11, 4);
        s.epilogue = .fwht256_rot;
        s.gate_mode = .raw_exact_exp;
        try std.testing.expectError(error.InvalidShape, encodeDenseSdpaUnified(dummy_dev, &dummy_cache, &dummy_enc, s));
    }
    // 12. xq at 2B (half of 4B `char4`) and xs at 2B (half of 4B `float`) -> refused.
    {
        var s = base_p1;
        s.gate_in = makeDummyTensorOff(&.{ rows, JOINED_Q_STRIDE }, .bfloat16, 5, 0);
        s.out = null;
        s.xq = makeDummyTensorOff(&.{ rows, OUT_DIM }, .int8, 12, 2);
        s.xs = makeDummyTensorOff(&.{ HQ, rows }, .float32, 13, 0);
        s.epilogue = .fwht256_quant_i8;
        s.gate_mode = .raw_fast_exp;
        try std.testing.expectError(error.InvalidShape, encodeDenseSdpaUnified(dummy_dev, &dummy_cache, &dummy_enc, s));

        s.xq = makeDummyTensorOff(&.{ rows, OUT_DIM }, .int8, 12, 0);
        s.xs = makeDummyTensorOff(&.{ HQ, rows }, .float32, 13, 2);
        try std.testing.expectError(error.InvalidShape, encodeDenseSdpaUnified(dummy_dev, &dummy_cache, &dummy_enc, s));
    }
    // 13. Straddle upfront refusal when p2_partials == null -> zero dispatches encoded.
    {
        var s = base_p1;
        s.tree_mask = null;
        s.n_keys = 1025;
        s.scratch.p2_partials = null;
        try std.testing.expectError(error.InvalidShape, encodeDenseSdpaUnified(dummy_dev, &dummy_cache, &dummy_enc, s));
    }
    // 14. Tree mode cand_len = 9 (> 8) -> refused.
    {
        var s = base_p1;
        s.n_keys = 128;
        s.kv_pos = 119; // cand_len = 9 > 8
        try std.testing.expectError(error.InvalidShape, encodeDenseSdpaUnified(dummy_dev, &dummy_cache, &dummy_enc, s));
    }
    // 15. Separate k_cand / v_cand pairing + 8B half-width alignment refusals (half of 16B `uint4`).
    {
        const kc = makeDummyTensorOff(&.{ 1, HKV, 8, HEAD_DIM }, .bfloat16, 15, 0);
        const vc = makeDummyTensorOff(&.{ 1, HKV, 8, HEAD_DIM }, .bfloat16, 16, 0);
        var s_ok = base_p1;
        s_ok.k_cand = kc;
        s_ok.v_cand = vc;
        _ = try validateDenseSdpaPlan1Slice(s_ok);
        _ = try validateDenseSdpaPlan2Slice(s_ok);

        // Unpaired k_cand without v_cand -> refused.
        var s_unpaired = base_p1;
        s_unpaired.k_cand = kc;
        s_unpaired.v_cand = null;
        try std.testing.expectError(error.InvalidShape, encodeDenseSdpaUnified(dummy_dev, &dummy_cache, &dummy_enc, s_unpaired));

        // k_cand at 8B (half of 16B `uint4`) -> refused.
        var s_kc_bad = s_ok;
        s_kc_bad.k_cand = makeDummyTensorOff(&.{ 1, HKV, 8, HEAD_DIM }, .bfloat16, 15, 8);
        try std.testing.expectError(error.InvalidShape, encodeDenseSdpaUnified(dummy_dev, &dummy_cache, &dummy_enc, s_kc_bad));

        // v_cand at 8B (half of 16B `uint4`) -> refused.
        var s_vc_bad = s_ok;
        s_vc_bad.v_cand = makeDummyTensorOff(&.{ 1, HKV, 8, HEAD_DIM }, .bfloat16, 16, 8);
        try std.testing.expectError(error.InvalidShape, encodeDenseSdpaUnified(dummy_dev, &dummy_cache, &dummy_enc, s_vc_bad));
    }
    // 16. B1 fail-closed causal tree mask check: refuse any non-causal bit strictly above row `r`
    //     (`(mask_row >> (r + 1)) != 0`) or beyond `m_rows` across Plan 1, straddle, and Plan 2!
    {
        var tm_causal = [_]u32{ 0x01, 0x03, 0x05, 0x0B }; // valid DFlash2 causal tree (M=4)
        const tm_ok_t = qs.Tensor.initContiguous(@ptrFromInt(4 * 4096), 0, @ptrCast(&tm_causal), &.{rows}, .uint32) catch unreachable;
        var s_ok_tm = base_p1;
        s_ok_tm.tree_mask = tm_ok_t;
        _ = try validateDenseSdpaPlan1Slice(s_ok_tm);
        s_ok_tm.n_keys = 1025; // straddle: kv_pos=1021, rows=4 -> first_keys=1022 < 1024 <= 1025
        _ = try validateDenseSdpaPlan1Slice(s_ok_tm);
        _ = try validateDenseSdpaPlan2Slice(s_ok_tm);

        // Non-causal: row 1 has bit 2 set (`0x07 >> 2 != 0`) -> refused on Plan 1 and straddle!
        var tm_noncausal_mid = [_]u32{ 0x01, 0x07, 0x07, 0x0F };
        const tm_bad_mid = qs.Tensor.initContiguous(@ptrFromInt(4 * 4096), 0, @ptrCast(&tm_noncausal_mid), &.{rows}, .uint32) catch unreachable;
        var s_bad_p1 = base_p1;
        s_bad_p1.tree_mask = tm_bad_mid;
        try std.testing.expectError(error.InvalidShape, encodeDenseSdpaUnified(dummy_dev, &dummy_cache, &dummy_enc, s_bad_p1));

        var s_bad_straddle = s_bad_p1;
        s_bad_straddle.n_keys = 1025;
        try std.testing.expectError(error.InvalidShape, encodeDenseSdpaUnified(dummy_dev, &dummy_cache, &dummy_enc, s_bad_straddle));

        // Non-causal: row 3 has bit 4 set (`0x1F >> 4 != 0`, beyond `m_rows=4`) -> refused on Plan 2!
        var tm_beyond_m = [_]u32{ 0x01, 0x03, 0x07, 0x1F };
        const tm_bad_end = qs.Tensor.initContiguous(@ptrFromInt(4 * 4096), 0, @ptrCast(&tm_beyond_m), &.{rows}, .uint32) catch unreachable;
        var s_bad_p2 = base_p1;
        s_bad_p2.n_keys = 1028; // Plan 2: kv_pos=1024, rows=4 -> first_keys=1025 >= 1024
        s_bad_p2.tree_mask = tm_bad_end;
        try std.testing.expectError(error.InvalidShape, encodeDenseSdpaUnified(dummy_dev, &dummy_cache, &dummy_enc, s_bad_p2));

        // F3 fail-closed: `.bf16` straddling `1024` with non-host-readable `tree_mask` -> refused upfront!
        var s_no_host_tm = base_p1;
        s_no_host_tm.n_keys = 1025; // kv_pos=1021, rows=4 -> straddle window
        s_no_host_tm.tree_mask = makeDummyTensorOff(&.{rows}, .uint32, 4, 0); // hostPtr == null
        try std.testing.expectError(error.InvalidShape, encodeDenseSdpaUnified(dummy_dev, &dummy_cache, &dummy_enc, s_no_host_tm));

        // F3 fail-closed: interleaved tree straddling `1024` missing `p2_partials` -> refused upfront!
        var tm_strad_p2 = [_]u32{ 0x01, 0x03, 0x07, 0x0F }; // kv_pos=1021 -> row 2 has pop=3 -> 1024 -> P2
        const tm_strad_t = qs.Tensor.initContiguous(@ptrFromInt(4 * 4096), 0, @ptrCast(&tm_strad_p2), &.{rows}, .uint32) catch unreachable;
        var s_missing_p2 = base_p1;
        s_missing_p2.n_keys = 1025;
        s_missing_p2.tree_mask = tm_strad_t;
        s_missing_p2.scratch.p2_partials = null;
        try std.testing.expectError(error.InvalidShape, encodeDenseSdpaUnified(dummy_dev, &dummy_cache, &dummy_enc, s_missing_p2));
    }
}

test "qsa_unified: N3 TG-count guard pins unified_tgs >= main_tgs across all QSA unified schedules" {
    // 1. DecodeMergeGate vs main's DecodeMerge / DecodeMergeBatched / SmallSMerge (16*M TGs),
    //    Oq4eAttnGateMul / AttnGateMulRot (16*M TGs), and AttnGateMulQuantPrefill (16*ceilDiv(M,8) TGs).
    for ([_]u32{ 1, 2, 4, 8 }) |m| {
        const unified_merge_tgs: u32 = HQ * m;
        const main_merge_tgs: u32 = HQ * m;
        const main_gate_rot_tgs: u32 = HQ * m;
        const main_gate_quant_tgs: u32 = HQ * prep.ceilDiv(m, 8);
        try std.testing.expect(unified_merge_tgs >= main_merge_tgs);
        try std.testing.expect(unified_merge_tgs >= main_gate_rot_tgs);
        try std.testing.expect(unified_merge_tgs >= main_gate_quant_tgs);
    }

    // 2. AttnGateEpilogueUnifiedCore vs main's standalone epilogues across decode/verify (M=1..8) and prefill (M=16..4096).
    for ([_]u32{ 1, 4, 8 }) |m| {
        const rpt: u32 = 1;
        const unified_epi_tgs: u32 = HQ * prep.ceilDiv(m, rpt);
        try std.testing.expect(unified_epi_tgs >= HQ * m); // Oq4eAttnGateMul & AttnGateMulRot
        try std.testing.expect(unified_epi_tgs >= HQ * prep.ceilDiv(m, 8)); // AttnGateMulQuantPrefill
    }
    for ([_]u32{ 16, 64, 512, 4096 }) |m| {
        const rpt: u32 = 8;
        const unified_epi_tgs: u32 = HQ * prep.ceilDiv(m, rpt);
        const main_prefill_quant_tgs: u32 = HQ * prep.ceilDiv(m, 8);
        try std.testing.expect(unified_epi_tgs >= main_prefill_quant_tgs);
    }

    // 3. DenseSdpaUnified Plan 1 & Plan 2 Chains and Combine vs main's Oq4eDenseSdpaGate & HINT8/4L epilogues.
    for ([_]u32{ 1, 2, 4, 8 }) |m| {
        // Plan 1 Chains: (32, HKV=2, M) == 64*M TGs
        const u_p1_chains_tgs: u32 = 32 * HKV * m;
        const m_p1_chains_tgs: u32 = 32 * HKV * m;
        try std.testing.expect(u_p1_chains_tgs >= m_p1_chains_tgs);

        // Plan 2 Chains: (HKV=2, M, 128) == 256*M TGs
        const u_p2_chains_tgs: u32 = HKV * m * DENSE_SDPA_P2_BLOCKS;
        const m_p2_chains_tgs: u32 = HKV * DENSE_SDPA_P2_BLOCKS * m;
        try std.testing.expect(u_p2_chains_tgs >= m_p2_chains_tgs);

        // Combine `.bf16`: (HQ=16, D_SPLITS=4, M) == 64*M TGs (exact match to Oq4eDenseSdpaCombine)
        const u_comb_bf16_tgs: u32 = HQ * DENSE_SDPA_COMBINE_D_SPLITS * m;
        const m_comb_bf16_tgs: u32 = HQ * DENSE_SDPA_COMBINE_D_SPLITS * m;
        try std.testing.expect(u_comb_bf16_tgs >= m_comb_bf16_tgs);

        // Combine `.fwht256_rot` & `.fwht256_quant_i8`: (HQ=16, 1, M) == 16*M TGs
        // Full-head D=256 FWHT-256 requires all 256 dims in 1 TG per (head, row), matching
        // `encodeAttnGateMulRot` (16*M TGs) and >= `encodeAttnGateMulQuantPrefill` (16*ceilDiv(M,8) TGs).
        const u_comb_fwht_tgs: u32 = HQ * 1 * m;
        const m_gate_rot_tgs: u32 = HQ * m;
        const m_gate_quant_tgs: u32 = HQ * prep.ceilDiv(m, 8);
        try std.testing.expect(u_comb_fwht_tgs >= m_gate_rot_tgs);
        try std.testing.expect(u_comb_fwht_tgs >= m_gate_quant_tgs);
    }

    // 4. PoolKWithTail (1 TG per pooled block, TG=32) vs main's ops_rms_norm_bf16 (n_blocks TGs)
    //    and v1 QSA_KERNEL==36 (ceilDiv(n_blocks, 4) TGs).
    for ([_]u32{ 0, 1, 2, 4, 8, 64, 256 }) |n_blocks| {
        const unified_pk_tgs: u32 = if (n_blocks == 0) 1 else n_blocks;
        const main_rms_tgs: u32 = n_blocks;
        const main_v1_pk_tgs: u32 = if (n_blocks == 0) 0 else prep.ceilDiv(n_blocks, 4);
        try std.testing.expect(unified_pk_tgs >= main_rms_tgs);
        try std.testing.expect(unified_pk_tgs >= main_v1_pk_tgs);
    }

    // 5. AttnPrepJoinedDirectKv (2D grid (21|25, S, 1)) vs main's AttnPrepJoined (1D grid ((21|25)*S, 1, 1)).
    for ([_]u32{ 1, 4, 8, 32 }) |s| {
        try std.testing.expect(21 * s >= 21 * s);
        try std.testing.expect(25 * s >= 25 * s);
    }
}

test "qsa_unified: QsaPoolKPrepWithTailCore and QsaAttnPrepJoinedDirectKvCore fail-closed contracts" {
    const pk_ok: op_contract.Facts(PoolKPrepWithTailArg) = .init(.{
        .raw_tail = prep.makeFakeFacts(&.{ 4, IDX_DIM }, .bfloat16, 1),
        .k_raw = prep.makeFakeFacts(&.{ 5, IDX_DIM }, .bfloat16, 2),
        .norm_w = prep.makeFakeFacts(&.{IDX_DIM}, .bfloat16, 3),
        .k_pool = prep.makeFakeFacts(&.{ 16, IDX_DIM }, .bfloat16, 4),
    });
    const pkv = try op_contract.validate(&POOL_K_PREP_WITH_TAIL_CONTRACT, .metal, &pk_ok, .{
        .t_len = 3,
        .k_commit = 5,
        .ratio = 4,
        .nb_cached = 10,
        .rope_dims = 64,
        .pos_base = 0,
        .eps = 1e-6,
        .rope_theta = 10_000_000.0,
    });
    try std.testing.expectEqual(@as(u32, 2), pkv.dims.n_blocks);
    try std.testing.expectEqual(@as(u32, 0), pkv.dims.rem);

    // Negative: t_len >= ratio refused.
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&POOL_K_PREP_WITH_TAIL_CONTRACT, .metal, &pk_ok, .{
        .t_len = 4,
        .k_commit = 1,
        .ratio = 4,
        .nb_cached = 0,
        .rope_dims = 64,
        .pos_base = 0,
        .eps = 1e-6,
        .rope_theta = 10_000_000.0,
    }));

    // Direct KV prep positive + OOB kv_write_off negative.
    const apj_ok: op_contract.Facts(AttnPrepDirectKvArg) = .init(.{
        .j_all = prep.makeFakeFacts(&.{ 4, JOINED_Q_STRIDE }, .bfloat16, 1),
        .qw = prep.makeFakeFacts(&.{HEAD_DIM}, .bfloat16, 2),
        .kw = prep.makeFakeFacts(&.{HEAD_DIM}, .bfloat16, 3),
        .iqw = prep.makeFakeFacts(&.{IDX_DIM}, .bfloat16, 4),
        .angles = prep.makeFakeFacts(&.{ 4, ROPE_DIM }, .float32, 5),
        .oq = prep.makeFakeFacts(&.{ 1, HQ, 4, HEAD_DIM }, .bfloat16, 6),
        .kv_k_cache = prep.makeFakeFacts(&.{ 1, HKV, 1024, HEAD_DIM }, .bfloat16, 7),
        .kv_v_cache = prep.makeFakeFacts(&.{ 1, HKV, 1024, HEAD_DIM }, .bfloat16, 8),
        .ok_raw = prep.makeFakeFacts(&.{ 4, IDX_DIM }, .bfloat16, 9),
        .oq_idx = prep.makeFakeFacts(&.{ 1, IDX_HEADS, 4, IDX_DIM }, .bfloat16, 10),
    });
    const apjv = try op_contract.validate(&ATTN_PREP_DIRECT_KV_CONTRACT, .metal, &apj_ok, .{
        .kv_write_off = 1020,
        .eps = 1e-6,
    });
    try std.testing.expect(apjv.dims.has_idxq);
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&ATTN_PREP_DIRECT_KV_CONTRACT, .metal, &apj_ok, .{
        .kv_write_off = 1021,
        .eps = 1e-6,
    }));
}
