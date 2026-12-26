// SPDX-License-Identifier: Apache-2.0
//! Fail-closed Quicksilver CBC runtime dispatch for S=1 split-KV QSA decode:
//!   - Single-owner `QsaDecodeSplitPlan`: computes `n_splits` ONCE and ties `encodeDecodeParts`
//!     (`L262`) and `encodeDecodeMerge` (`L271` `NS=65`, `L759` `NS=64`) together so mismatched
//!     partial split counts are structurally impossible.
//!
//! ## Ordering contract
//! Caller MUST issue `enc.memoryBarrierBuffers()` before `encodeDecodeParts` whenever `q`/`k`/`v`/
//! `blocks` was written earlier in the same compute encoder, AND between `encodeDecodeParts` and
//! `encodeDecodeMerge` so `pacc` and `pml` are visible to the merge pass.

const std = @import("std");
const qs = @import("quicksilver");
const fusion = @import("quickgroup_fusion");
const fusion_gen = @import("turbonax_fusion_generated");
const graphs = @import("graphs.zig");
const prep = @import("prep.zig");

const op_contract = qs.op_contract;

/// Single-owner split plan shared across `encodeDecodeParts` and `encodeDecodeMerge`.
/// Matches verbatim `src/attention/qsa.zig:qsaGatherSdpaDecode` (`S = 1`).
pub const QsaDecodeSplitPlan = struct {
    kv_len: u32,
    kb: u32,
    ratio: u32,
    max_l: u32,
    n_splits: u32,

    pub fn init(kv_len: u32, kb: u32, ratio: u32) op_contract.Error!QsaDecodeSplitPlan {
        // Narrowed to the served Qwen4 L262/L271/L759 domain (`kb == 512`, `ratio == 4`, `NS in {64, 65}`).
        if (kv_len == 0 or kb != graphs.PREFILL_TOPK_CAP or ratio != graphs.RATIO_SERVED) {
            return error.InvalidShape;
        }
        const complete_nb: u32 = kv_len / ratio;
        // Preserve v1 invariant `kb = min(complete_nb, 512)`: refuse `kv_len < kb * ratio`
        // (e.g. `kv_len 2017..2047` at `kb=512, ratio=4`, where the tail would land inside split 63).
        if (complete_nb < kb) return error.InvalidShape;
        const max_sel: u32 = @min(complete_nb, kb);
        const max_l: u32 = max_sel * ratio + (kv_len - complete_nb * ratio);
        const ns: u32 = @max(@as(u32, 1), prep.ceilDiv(max_l, graphs.DECODE_CH));
        if (ns != graphs.DECODE_NS_64 and ns != graphs.DECODE_NS_65) {
            return error.InvalidShape;
        }
        return .{
            .kv_len = kv_len,
            .kb = kb,
            .ratio = ratio,
            .max_l = max_l,
            .n_splits = ns,
        };
    }

    pub fn mergeBundle(self: QsaDecodeSplitPlan) op_contract.Error!qs.KernelBundle {
        return switch (self.n_splits) {
            graphs.DECODE_NS_65 => .{
                .fn_name_z = fusion_gen.qsa_decode_merge_ns65_bf16_metal_fn,
                .msl_source = fusion_gen.qsa_decode_merge_ns65_bf16_metal_msl,
                .math_mode = fusion_gen.qsa_decode_merge_ns65_bf16_metal_math_mode,
            },
            graphs.DECODE_NS_64 => .{
                .fn_name_z = fusion_gen.qsa_decode_merge_ns64_bf16_metal_fn,
                .msl_source = fusion_gen.qsa_decode_merge_ns64_bf16_metal_msl,
                .math_mode = fusion_gen.qsa_decode_merge_ns64_bf16_metal_math_mode,
            },
            else => error.InvalidShape,
        };
    }
};

// ── 1. `QsaDecodePartsCore` (L262) ───────────────────────────────────────────

pub const DecodePartsSpec = struct {
    /// `[1, hq, 1, 256]` BF16, row-contiguous, 16-byte aligned (`hq == hkv * 8`).
    q: qs.Tensor,
    /// `[1, hkv, kv_cap, 256]` BF16 (`kv_cap >= plan.kv_len`, contiguous head-dim & capacity-strided
    /// `s3 == 1, s2 == 256, s1 >= kv_cap * 256`, 16-byte aligned).
    k: qs.Tensor,
    /// `[1, hkv, kv_cap, 256]` BF16 (`kv_cap >= plan.kv_len`, contiguous head-dim & capacity-strided
    /// `s3 == 1, s2 == 256, s1 >= kv_cap * 256`, 16-byte aligned).
    v: qs.Tensor,
    /// `[1, 1, plan.kb]` I32, row-contiguous.
    blocks: qs.Tensor,
    /// `[hq, plan.n_splits, 256]` F32, row-contiguous, non-aliasing.
    pacc: qs.Tensor,
    /// `[hq, plan.n_splits, 2]` F32, row-contiguous, non-aliasing.
    pml: qs.Tensor,
    scale: f32,
    plan: QsaDecodeSplitPlan,
};

pub const DecodePartsArg = enum(u8) { q, k, v, blocks, pacc, pml };
pub const DecodePartsDims = struct {
    hq: u32,
    hkv: u32,
    bl_s2: u32,
    q_s1: u32,
    q_s3: u32,
    k_s1: u32,
    k_s2: u32,
    k_s3: u32,
    v_s1: u32,
    v_s2: u32,
    v_s3: u32,
};

fn validateDecodePartsDims(
    facts: *const op_contract.Facts(DecodePartsArg),
    plan: QsaDecodeSplitPlan,
) op_contract.Error!op_contract.Need(DecodePartsArg, DecodePartsDims) {
    // Re-derive the single-owner plan so manually constructed / mismatched plans fail closed.
    const expected = try QsaDecodeSplitPlan.init(plan.kv_len, plan.kb, plan.ratio);
    if (plan.n_splits != expected.n_splits or plan.max_l != expected.max_l) return error.InvalidShape;
    const qf = facts.get(.q) orelse return error.InvalidShape;
    const kf = facts.get(.k) orelse return error.InvalidShape;
    const vf = facts.get(.v) orelse return error.InvalidShape;
    const blf = facts.get(.blocks) orelse return error.InvalidShape;
    const paf = facts.get(.pacc) orelse return error.InvalidShape;
    const pmf = facts.get(.pml) orelse return error.InvalidShape;

    if (qf.shape[0] != 1 or qf.shape[2] != 1 or try op_contract.checkedPosDimU32(qf.shape[3]) != graphs.HEAD_DIM) {
        return error.InvalidShape;
    }
    const hq = try op_contract.checkedPosDimU32(qf.shape[1]);
    if (kf.shape[0] != 1 or vf.shape[0] != 1) return error.InvalidShape;
    const hkv = try op_contract.checkedPosDimU32(kf.shape[1]);
    if (hkv != 2 or hq != hkv * graphs.GQA_SERVED) return error.InvalidShape;
    const k_cap = try op_contract.checkedPosDimU32(kf.shape[2]);
    const v_cap = try op_contract.checkedPosDimU32(vf.shape[2]);
    if (k_cap < plan.kv_len or v_cap < plan.kv_len) return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(kf.shape[3]) != graphs.HEAD_DIM or
        try op_contract.checkedPosDimU32(vf.shape[3]) != graphs.HEAD_DIM) return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(vf.shape[1]) != hkv) return error.InvalidShape;

    if (blf.shape[0] != 1 or blf.shape[1] != 1 or try op_contract.checkedPosDimU32(blf.shape[2]) != plan.kb) {
        return error.InvalidShape;
    }
    if (try op_contract.checkedPosDimU32(paf.shape[0]) != hq or
        try op_contract.checkedPosDimU32(paf.shape[1]) != plan.n_splits or
        try op_contract.checkedPosDimU32(paf.shape[2]) != graphs.HEAD_DIM) return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(pmf.shape[0]) != hq or
        try op_contract.checkedPosDimU32(pmf.shape[1]) != plan.n_splits or
        try op_contract.checkedPosDimU32(pmf.shape[2]) != 2) return error.InvalidShape;

    // Narrowed to contiguous head-dim & capacity-strided KV cache views (`s3 == 1, s2 == 256, s1 >= cap*256`)
    // and 16-byte aligned `q`, `k`, `v`, and `pacc`.
    const k_s1 = try prep.checkedStrideU32(kf.strides[1]);
    const k_s2 = try prep.checkedStrideU32(kf.strides[2]);
    const k_s3 = try prep.checkedStrideU32(kf.strides[3]);
    const v_s1 = try prep.checkedStrideU32(vf.strides[1]);
    const v_s2 = try prep.checkedStrideU32(vf.strides[2]);
    const v_s3 = try prep.checkedStrideU32(vf.strides[3]);
    const min_k_s1 = std.math.mul(u32, k_cap, graphs.HEAD_DIM) catch return error.InvalidShape;
    const min_v_s1 = std.math.mul(u32, v_cap, graphs.HEAD_DIM) catch return error.InvalidShape;
    if (k_s3 != 1 or k_s2 != graphs.HEAD_DIM or k_s1 < min_k_s1 or
        v_s3 != 1 or v_s2 != graphs.HEAD_DIM or v_s1 < min_v_s1)
    {
        return error.InvalidShape;
    }
    if (!op_contract.isByteOffsetAligned(qf, 16) or
        !op_contract.isByteOffsetAligned(kf, 16) or
        !op_contract.isByteOffsetAligned(vf, 16) or
        !op_contract.isByteOffsetAligned(paf, 16))
    {
        return error.InvalidShape;
    }

    return .{
        .dims = .{
            .hq = hq,
            .hkv = hkv,
            .bl_s2 = try prep.checkedStrideU32(blf.strides[2]),
            .q_s1 = try prep.checkedStrideU32(qf.strides[1]),
            .q_s3 = try prep.checkedStrideU32(qf.strides[3]),
            .k_s1 = k_s1,
            .k_s2 = k_s2,
            .k_s3 = k_s3,
            .v_s1 = v_s1,
            .v_s2 = v_s2,
            .v_s3 = v_s3,
        },
        .elems = .init(.{
            .q = try op_contract.checkedMulU64(hq, graphs.HEAD_DIM),
            .k = try op_contract.checkedMulU64(try op_contract.checkedMulU64(hkv, k_cap), graphs.HEAD_DIM),
            .v = try op_contract.checkedMulU64(try op_contract.checkedMulU64(hkv, v_cap), graphs.HEAD_DIM),
            .blocks = plan.kb,
            .pacc = try op_contract.checkedMulU64(try op_contract.checkedMulU64(hq, plan.n_splits), graphs.HEAD_DIM),
            .pml = try op_contract.checkedMulU64(try op_contract.checkedMulU64(hq, plan.n_splits), 2),
        }),
    };
}

/// Fail-closed contract for `qsa_decode_parts_gqa8_ch32_bf16`.
/// Caller MUST issue `enc.memoryBarrierBuffers()` before calling `encodeDecodeParts` whenever
/// inputs were written earlier in the same compute encoder, and again before `encodeDecodeMerge`.
pub const DECODE_PARTS_CONTRACT: op_contract.OpContract(DecodePartsArg, prep.Route, QsaDecodeSplitPlan, DecodePartsDims) = .{
    .args = .init(.{
        .q = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(4), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .k = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(4), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .strided }), .extent = .at_least, .in_place_with = null },
        .v = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(4), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .strided }), .extent = .at_least, .in_place_with = null },
        .blocks = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(3), .dtypes = op_contract.DTypeSet.only(.int32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .pacc = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.exact(3), .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .pml = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.exact(3), .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
    }),
    .kernels = .init(.{ .metal = &.{fusion_gen.qsa_decode_parts_gqa8_ch32_bf16_metal_fn} }),
    .dims = validateDecodePartsDims,
};

pub const DECODE_PARTS_BUNDLE: qs.KernelBundle = .{
    .fn_name_z = fusion_gen.qsa_decode_parts_gqa8_ch32_bf16_metal_fn,
    .msl_source = fusion_gen.qsa_decode_parts_gqa8_ch32_bf16_metal_msl,
    .math_mode = fusion_gen.qsa_decode_parts_gqa8_ch32_bf16_metal_math_mode,
};

pub const DecodePartsFcKey = struct {
    ratio: u32,
    kb: u32,
    bl_s2: u32,
    q_s1: u32,
    q_s3: u32,
    k_s2: u32,
    k_s3: u32,
    v_s2: u32,
    v_s3: u32,
};

pub fn buildDecodePartsFnConstants(key: DecodePartsFcKey) qs.Error!qs.FnConstants {
    const root = graphs.graph_qsa_decode_parts_gqa8_ch32_bf16.single;
    comptime {
        for ([_][]const u8{ "k_len", "ns", "k_s1", "v_s1" }) |rt_nm| {
            if (fusion.params.hasFnConst(root, rt_nm)) {
                @compileError("QsaDecodePartsCore must never mark context-varying '" ++ rt_nm ++ "' as a function constant");
            }
        }
    }
    var fc: qs.FnConstants = .{};
    try fusion.params.putFnConst(root, "ratio", &fc, key.ratio);
    try fusion.params.putFnConst(root, "kb", &fc, key.kb);
    try fusion.params.putFnConst(root, "bl_s2", &fc, key.bl_s2);
    try fusion.params.putFnConst(root, "q_s1", &fc, key.q_s1);
    try fusion.params.putFnConst(root, "q_s3", &fc, key.q_s3);
    try fusion.params.putFnConst(root, "k_s2", &fc, key.k_s2);
    try fusion.params.putFnConst(root, "k_s3", &fc, key.k_s3);
    try fusion.params.putFnConst(root, "v_s2", &fc, key.v_s2);
    try fusion.params.putFnConst(root, "v_s3", &fc, key.v_s3);
    return fc;
}

/// Pre-compiles and caches the model-fixed geometry/stride-specialized `QsaDecodePartsCore`
/// Metal pipeline at model load (`k_len`, `ns`, `k_s1`, `v_s1` stay runtime).
pub fn prewarmDecodePartsFc(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    key: DecodePartsFcKey,
) prep.DispatchError!qs.Pipeline {
    if (dev.vt.kind != .metal) return error.UnsupportedOperation;
    if (key.ratio == 0 or key.kb == 0 or key.k_s3 != 1 or key.v_s3 != 1 or key.k_s2 != graphs.HEAD_DIM or key.v_s2 != graphs.HEAD_DIM) {
        return error.InvalidShape;
    }
    const fc = try buildDecodePartsFnConstants(key);
    const pso = try cache.getOrCompileBundleFc(dev, DECODE_PARTS_BUNDLE, &fc);
    if (pso.simd_width != prep.SIMD_WIDTH or pso.max_tg_threads < 256) return error.OccupancyFloorFailed;
    return pso;
}

fn encodeDecodePartsImpl(
    comptime require_fc: bool,
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: DecodePartsSpec,
) prep.DispatchError!prep.DispatchResult {
    if (dev.vt.kind != .metal) return error.UnsupportedOperation;
    const facts: op_contract.Facts(DecodePartsArg) = .init(.{
        .q = spec.q.facts(),
        .k = spec.k.facts(),
        .v = spec.v.facts(),
        .blocks = spec.blocks.facts(),
        .pacc = spec.pacc.facts(),
        .pml = spec.pml.facts(),
    });
    const v = try op_contract.validate(&DECODE_PARTS_CONTRACT, .metal, &facts, spec.plan);

    const root = graphs.graph_qsa_decode_parts_gqa8_ch32_bf16.single;
    const p: graphs.DecodePartsParams = .{
        .ratio = spec.plan.ratio,
        .k_len = spec.plan.kv_len,
        .kb = spec.plan.kb,
        .scale = spec.scale,
        .ns = spec.plan.n_splits,
        .bl_s2 = v.dims.bl_s2,
        .q_s1 = v.dims.q_s1,
        .q_s3 = v.dims.q_s3,
        .k_s1 = v.dims.k_s1,
        .k_s2 = v.dims.k_s2,
        .k_s3 = v.dims.k_s3,
        .v_s1 = v.dims.v_s1,
        .v_s2 = v.dims.v_s2,
        .v_s3 = v.dims.v_s3,
    };
    const grid = [3]u32{ spec.plan.n_splits, v.dims.hkv, 1 };
    const tg = [3]u32{ graphs.GQA_SERVED * prep.SIMD_WIDTH, 1, 1 };

    const pso = if (comptime require_fc) blk: {
        const fc = try buildDecodePartsFnConstants(.{
            .ratio = spec.plan.ratio,
            .kb = spec.plan.kb,
            .bl_s2 = v.dims.bl_s2,
            .q_s1 = v.dims.q_s1,
            .q_s3 = v.dims.q_s3,
            .k_s2 = v.dims.k_s2,
            .k_s3 = v.dims.k_s3,
            .v_s2 = v.dims.v_s2,
            .v_s3 = v.dims.v_s3,
        });
        break :blk try fusion.params.requireAndBindSpecialized(root, dev, cache, enc, v.ticket(), DECODE_PARTS_BUNDLE, &fc, &p);
    } else blk: {
        const pso_rt = try cache.getOrCompileBundle(dev, DECODE_PARTS_BUNDLE);
        try enc.bindPipeline(v.ticket(), pso_rt);
        try enc.setValue(graphs.DecodePartsParams, &p, comptime prep.paramsSlot(root));
        break :blk pso_rt;
    };
    if (pso.simd_width != prep.SIMD_WIDTH or pso.max_tg_threads < 256) return error.OccupancyFloorFailed;

    try enc.setTensorReadOnly(spec.q, comptime prep.bufSlot(root, "q"));
    try enc.setTensorReadOnly(spec.k, comptime prep.bufSlot(root, "k"));
    try enc.setTensorReadOnly(spec.v, comptime prep.bufSlot(root, "v"));
    try enc.setTensorReadOnly(spec.blocks, comptime prep.bufSlot(root, "blocks"));
    try enc.setTensor(spec.pacc, comptime prep.bufSlot(root, "pacc"));
    try enc.setTensor(spec.pml, comptime prep.bufSlot(root, "pml"));
    try enc.launchThreadgroups(v.ticket(), grid, tg);
    return .{
        .graph_name = prep.graphNameFromBundle(DECODE_PARTS_BUNDLE),
        .grid = grid,
        .tg = tg,
        .metrics = .{ .max_total_threads_per_threadgroup = pso.max_tg_threads, .thread_execution_width = pso.simd_width, .static_tg_memory_bytes = 0 },
    };
}

/// Encodes unspecialized runtime-Params `qsa_decode_parts_gqa8_ch32_bf16`.
pub fn encodeDecodeParts(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: DecodePartsSpec,
) prep.DispatchError!prep.DispatchResult {
    return encodeDecodePartsImpl(false, dev, cache, enc, spec);
}

/// Fail-closed request-path dispatch for prewarmed `qsa_decode_parts_gqa8_ch32_bf16`.
/// Returns `Error.PipelineNotPrepared` if `prewarmDecodePartsFc` was not called at load; never falls back.
pub fn encodeDecodePartsFc(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: DecodePartsSpec,
) prep.DispatchError!prep.DispatchResult {
    return encodeDecodePartsImpl(true, dev, cache, enc, spec);
}

// ── 2. `QsaDecodeMergeCore` (L271 `NS=65`, L759 `NS=64`) ─────────────────────

pub const DecodeMergeSpec = struct {
    pacc: qs.Tensor,
    pml: qs.Tensor,
    /// `[1, hq, 1, 256]` BF16, row-contiguous, non-aliasing.
    out: qs.Tensor,
    plan: QsaDecodeSplitPlan,
};

pub const DecodeMergeArg = enum(u8) { pacc, pml, out };
pub const DecodeMergeDims = struct {
    hq: u32,
};

fn validateDecodeMergeDims(
    facts: *const op_contract.Facts(DecodeMergeArg),
    plan: QsaDecodeSplitPlan,
) op_contract.Error!op_contract.Need(DecodeMergeArg, DecodeMergeDims) {
    const expected = try QsaDecodeSplitPlan.init(plan.kv_len, plan.kb, plan.ratio);
    if (plan.n_splits != expected.n_splits or plan.max_l != expected.max_l) return error.InvalidShape;
    _ = try plan.mergeBundle();
    const paf = facts.get(.pacc) orelse return error.InvalidShape;
    const pmf = facts.get(.pml) orelse return error.InvalidShape;
    const of = facts.get(.out) orelse return error.InvalidShape;

    const hq = try op_contract.checkedPosDimU32(paf.shape[0]);
    if (hq != 2 * graphs.GQA_SERVED) return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(paf.shape[1]) != plan.n_splits or
        try op_contract.checkedPosDimU32(paf.shape[2]) != graphs.HEAD_DIM) return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(pmf.shape[0]) != hq or
        try op_contract.checkedPosDimU32(pmf.shape[1]) != plan.n_splits or
        try op_contract.checkedPosDimU32(pmf.shape[2]) != 2) return error.InvalidShape;
    if (of.shape[0] != 1 or try op_contract.checkedPosDimU32(of.shape[1]) != hq or
        of.shape[2] != 1 or try op_contract.checkedPosDimU32(of.shape[3]) != graphs.HEAD_DIM)
    {
        return error.InvalidShape;
    }

    return .{
        .dims = .{ .hq = hq },
        .elems = .init(.{
            .pacc = try op_contract.checkedMulU64(try op_contract.checkedMulU64(hq, plan.n_splits), graphs.HEAD_DIM),
            .pml = try op_contract.checkedMulU64(try op_contract.checkedMulU64(hq, plan.n_splits), 2),
            .out = try op_contract.checkedMulU64(hq, graphs.HEAD_DIM),
        }),
    };
}

/// Fail-closed contract for `qsa_decode_merge_ns{64,65}_bf16`.
/// Caller MUST issue `enc.memoryBarrierBuffers()` between `encodeDecodeParts` and `encodeDecodeMerge`.
pub const DECODE_MERGE_CONTRACT: op_contract.OpContract(DecodeMergeArg, prep.Route, QsaDecodeSplitPlan, DecodeMergeDims) = .{
    .args = .init(.{
        .pacc = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(3), .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .pml = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(3), .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .out = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.exact(4), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
    }),
    .kernels = .init(.{ .metal = &.{
        fusion_gen.qsa_decode_merge_ns65_bf16_metal_fn,
        fusion_gen.qsa_decode_merge_ns64_bf16_metal_fn,
    } }),
    .dims = validateDecodeMergeDims,
};

/// Encodes `qsa_decode_merge_ns{64,65}_bf16`. Caller MUST issue `enc.memoryBarrierBuffers()` after
/// `encodeDecodeParts` before this call, and before reusing `pacc`/`pml` in a subsequent step (WAR hazard).
pub fn encodeDecodeMerge(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: DecodeMergeSpec,
) prep.DispatchError!prep.DispatchResult {
    comptime {
        const r65 = graphs.graph_qsa_decode_merge_ns65_bf16.single;
        const r64 = graphs.graph_qsa_decode_merge_ns64_bf16.single;
        for ([_][]const u8{ "pacc", "pml", "out" }) |nm| {
            if (prep.bufSlot(r65, nm) != prep.bufSlot(r64, nm)) @compileError("decode_merge ABI mismatch on " ++ nm);
        }
        if (prep.paramsSlot(r65) != prep.paramsSlot(r64)) @compileError("decode_merge params slot mismatch");
    }
    if (dev.vt.kind != .metal) return error.UnsupportedOperation;
    const facts: op_contract.Facts(DecodeMergeArg) = .init(.{
        .pacc = spec.pacc.facts(),
        .pml = spec.pml.facts(),
        .out = spec.out.facts(),
    });
    const v = try op_contract.validate(&DECODE_MERGE_CONTRACT, .metal, &facts, spec.plan);
    const bundle = try spec.plan.mergeBundle();
    const pso = try cache.getOrCompileBundle(dev, bundle);
    if (pso.simd_width != prep.SIMD_WIDTH or pso.max_tg_threads < 256) return error.OccupancyFloorFailed;

    const root = graphs.graph_qsa_decode_merge_ns65_bf16.single;
    const p: graphs.DecodeMergeParams = .{ .hq = v.dims.hq };
    const grid = [3]u32{ v.dims.hq, 1, 1 };
    const tg = [3]u32{ graphs.HEAD_DIM, 1, 1 };

    try enc.bindPipeline(v.ticket(), pso);
    try enc.setTensorReadOnly(spec.pacc, comptime prep.bufSlot(root, "pacc"));
    try enc.setTensorReadOnly(spec.pml, comptime prep.bufSlot(root, "pml"));
    try enc.setTensor(spec.out, comptime prep.bufSlot(root, "out"));
    try enc.setValue(graphs.DecodeMergeParams, &p, comptime prep.paramsSlot(root));
    try enc.launchThreadgroups(v.ticket(), grid, tg);
    return .{
        .graph_name = prep.graphNameFromBundle(bundle),
        .grid = grid,
        .tg = tg,
        .metrics = .{ .max_total_threads_per_threadgroup = pso.max_tg_threads, .thread_execution_width = pso.simd_width, .static_tg_memory_bytes = 272 },
    };
}

// ── 3. Batched Linear-Verify `QsaDecodeParts` + `QsaDecodeMerge` (`M = 1..8`) ──

pub const MAX_BATCHED_VERIFY_ROWS: u32 = 8;

/// Single-owner split plan for batched linear-verify sparse QSA (`1 <= m_rows <= 8`).
/// Row `r in [0, m_rows)` attends causally to `kv_len_base + r` keys (`kv_len_base = past_len + 1`).
/// Always uses `n_splits = 65` so rows with `tail == 0` (`L = 2048`) and `tail in 1..3` (`L = 2049..2051`)
/// coexist in one batched launch with 0-ULP bit-exact parity against sequential `M = 1` decode.
pub const QsaDecodeBatchedSplitPlan = struct {
    kv_len_base: u32,
    m_rows: u32,
    kb: u32,
    ratio: u32,
    n_splits: u32,

    pub fn init(kv_len_base: u32, m_rows: u32, kb: u32, ratio: u32) op_contract.Error!QsaDecodeBatchedSplitPlan {
        if (kv_len_base == 0 or m_rows == 0 or m_rows > MAX_BATCHED_VERIFY_ROWS or
            kb != graphs.PREFILL_TOPK_CAP or ratio != graphs.RATIO_SERVED)
        {
            return error.InvalidShape;
        }
        const complete_nb: u32 = kv_len_base / ratio;
        if (complete_nb < kb) return error.InvalidShape;
        return .{
            .kv_len_base = kv_len_base,
            .m_rows = m_rows,
            .kb = kb,
            .ratio = ratio,
            .n_splits = graphs.DECODE_NS_65,
        };
    }

    pub fn maxKvLen(self: QsaDecodeBatchedSplitPlan) op_contract.Error!u32 {
        return std.math.add(u32, self.kv_len_base, self.m_rows - 1) catch return error.InvalidShape;
    }
};

pub const DecodePartsBatchedSpec = struct {
    /// `[1, hq, m_rows, 256]` BF16, row-contiguous, 16-byte aligned (`hq == hkv * 8`).
    q: qs.Tensor,
    /// `[1, hkv, kv_cap, 256]` BF16 (`kv_cap >= plan.kv_len_base + plan.m_rows - 1`), 16-byte aligned.
    k: qs.Tensor,
    /// `[1, hkv, kv_cap, 256]` BF16 (`kv_cap >= plan.kv_len_base + plan.m_rows - 1`), 16-byte aligned.
    v: qs.Tensor,
    /// `[1, m_rows, plan.kb]` I32, row-contiguous.
    blocks: qs.Tensor,
    /// `[m_rows, hq, 65, 256]` F32, row-contiguous, 16-byte aligned, non-aliasing.
    pacc: qs.Tensor,
    /// `[m_rows, hq, 65, 2]` F32, row-contiguous, non-aliasing.
    pml: qs.Tensor,
    scale: f32,
    plan: QsaDecodeBatchedSplitPlan,
};

pub const DecodePartsBatchedDims = struct {
    hq: u32,
    hkv: u32,
    m_rows: u32,
    bl_s1: u32,
    bl_s2: u32,
    q_s1: u32,
    q_s2: u32,
    q_s3: u32,
    k_s1: u32,
    k_s2: u32,
    k_s3: u32,
    v_s1: u32,
    v_s2: u32,
    v_s3: u32,
};

fn validateDecodePartsBatchedDims(
    facts: *const op_contract.Facts(DecodePartsArg),
    plan: QsaDecodeBatchedSplitPlan,
) op_contract.Error!op_contract.Need(DecodePartsArg, DecodePartsBatchedDims) {
    const expected = try QsaDecodeBatchedSplitPlan.init(plan.kv_len_base, plan.m_rows, plan.kb, plan.ratio);
    if (plan.n_splits != expected.n_splits) return error.InvalidShape;
    const max_kv = try expected.maxKvLen();
    const qf = facts.get(.q) orelse return error.InvalidShape;
    const kf = facts.get(.k) orelse return error.InvalidShape;
    const vf = facts.get(.v) orelse return error.InvalidShape;
    const blf = facts.get(.blocks) orelse return error.InvalidShape;
    const paf = facts.get(.pacc) orelse return error.InvalidShape;
    const pmf = facts.get(.pml) orelse return error.InvalidShape;

    if (qf.shape[0] != 1 or
        try op_contract.checkedPosDimU32(qf.shape[2]) != plan.m_rows or
        try op_contract.checkedPosDimU32(qf.shape[3]) != graphs.HEAD_DIM)
    {
        return error.InvalidShape;
    }
    const hq = try op_contract.checkedPosDimU32(qf.shape[1]);
    if (kf.shape[0] != 1 or vf.shape[0] != 1) return error.InvalidShape;
    const hkv = try op_contract.checkedPosDimU32(kf.shape[1]);
    if (hkv != 2 or hq != hkv * graphs.GQA_SERVED) return error.InvalidShape;
    const k_cap = try op_contract.checkedPosDimU32(kf.shape[2]);
    const v_cap = try op_contract.checkedPosDimU32(vf.shape[2]);
    if (k_cap < max_kv or v_cap < max_kv) return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(kf.shape[3]) != graphs.HEAD_DIM or
        try op_contract.checkedPosDimU32(vf.shape[3]) != graphs.HEAD_DIM) return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(vf.shape[1]) != hkv) return error.InvalidShape;

    if (blf.shape[0] != 1 or
        try op_contract.checkedPosDimU32(blf.shape[1]) != plan.m_rows or
        try op_contract.checkedPosDimU32(blf.shape[2]) != plan.kb)
    {
        return error.InvalidShape;
    }
    if (try op_contract.checkedPosDimU32(paf.shape[0]) != plan.m_rows or
        try op_contract.checkedPosDimU32(paf.shape[1]) != hq or
        try op_contract.checkedPosDimU32(paf.shape[2]) != plan.n_splits or
        try op_contract.checkedPosDimU32(paf.shape[3]) != graphs.HEAD_DIM)
    {
        return error.InvalidShape;
    }
    if (try op_contract.checkedPosDimU32(pmf.shape[0]) != plan.m_rows or
        try op_contract.checkedPosDimU32(pmf.shape[1]) != hq or
        try op_contract.checkedPosDimU32(pmf.shape[2]) != plan.n_splits or
        try op_contract.checkedPosDimU32(pmf.shape[3]) != 2)
    {
        return error.InvalidShape;
    }

    const k_s1 = try prep.checkedStrideU32(kf.strides[1]);
    const k_s2 = try prep.checkedStrideU32(kf.strides[2]);
    const k_s3 = try prep.checkedStrideU32(kf.strides[3]);
    const v_s1 = try prep.checkedStrideU32(vf.strides[1]);
    const v_s2 = try prep.checkedStrideU32(vf.strides[2]);
    const v_s3 = try prep.checkedStrideU32(vf.strides[3]);
    const min_k_s1 = std.math.mul(u32, k_cap, graphs.HEAD_DIM) catch return error.InvalidShape;
    const min_v_s1 = std.math.mul(u32, v_cap, graphs.HEAD_DIM) catch return error.InvalidShape;
    if (k_s3 != 1 or k_s2 != graphs.HEAD_DIM or k_s1 < min_k_s1 or
        v_s3 != 1 or v_s2 != graphs.HEAD_DIM or v_s1 < min_v_s1)
    {
        return error.InvalidShape;
    }
    if (!op_contract.isByteOffsetAligned(qf, 16) or
        !op_contract.isByteOffsetAligned(kf, 16) or
        !op_contract.isByteOffsetAligned(vf, 16) or
        !op_contract.isByteOffsetAligned(paf, 16))
    {
        return error.InvalidShape;
    }

    const slots = try op_contract.checkedMulU64(plan.m_rows, hq);
    const slot_splits = try op_contract.checkedMulU64(slots, plan.n_splits);
    return .{
        .dims = .{
            .hq = hq,
            .hkv = hkv,
            .m_rows = plan.m_rows,
            .bl_s1 = try prep.checkedStrideU32(blf.strides[1]),
            .bl_s2 = try prep.checkedStrideU32(blf.strides[2]),
            .q_s1 = try prep.checkedStrideU32(qf.strides[1]),
            .q_s2 = try prep.checkedStrideU32(qf.strides[2]),
            .q_s3 = try prep.checkedStrideU32(qf.strides[3]),
            .k_s1 = k_s1,
            .k_s2 = k_s2,
            .k_s3 = k_s3,
            .v_s1 = v_s1,
            .v_s2 = v_s2,
            .v_s3 = v_s3,
        },
        .elems = .init(.{
            .q = try op_contract.checkedMulU64(slots, graphs.HEAD_DIM),
            .k = try op_contract.checkedMulU64(try op_contract.checkedMulU64(hkv, k_cap), graphs.HEAD_DIM),
            .v = try op_contract.checkedMulU64(try op_contract.checkedMulU64(hkv, v_cap), graphs.HEAD_DIM),
            .blocks = try op_contract.checkedMulU64(plan.m_rows, plan.kb),
            .pacc = try op_contract.checkedMulU64(slot_splits, graphs.HEAD_DIM),
            .pml = try op_contract.checkedMulU64(slot_splits, 2),
        }),
    };
}

pub const DECODE_PARTS_BATCHED_CONTRACT: op_contract.OpContract(DecodePartsArg, prep.Route, QsaDecodeBatchedSplitPlan, DecodePartsBatchedDims) = .{
    .args = .init(.{
        .q = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(4), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .k = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(4), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .strided }), .extent = .at_least, .in_place_with = null },
        .v = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(4), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .strided }), .extent = .at_least, .in_place_with = null },
        .blocks = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(3), .dtypes = op_contract.DTypeSet.only(.int32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .pacc = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.exact(4), .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .pml = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.exact(4), .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
    }),
    .kernels = .init(.{ .metal = &.{fusion_gen.qsa_decode_parts_batched_gqa8_ch32_bf16_metal_fn} }),
    .dims = validateDecodePartsBatchedDims,
};

pub const DECODE_PARTS_BATCHED_BUNDLE: qs.KernelBundle = .{
    .fn_name_z = fusion_gen.qsa_decode_parts_batched_gqa8_ch32_bf16_metal_fn,
    .msl_source = fusion_gen.qsa_decode_parts_batched_gqa8_ch32_bf16_metal_msl,
    .math_mode = fusion_gen.qsa_decode_parts_batched_gqa8_ch32_bf16_metal_math_mode,
};

pub fn encodeDecodePartsBatched(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: DecodePartsBatchedSpec,
) prep.DispatchError!prep.DispatchResult {
    if (dev.vt.kind != .metal) return error.UnsupportedOperation;
    const facts: op_contract.Facts(DecodePartsArg) = .init(.{
        .q = spec.q.facts(),
        .k = spec.k.facts(),
        .v = spec.v.facts(),
        .blocks = spec.blocks.facts(),
        .pacc = spec.pacc.facts(),
        .pml = spec.pml.facts(),
    });
    const v = try op_contract.validate(&DECODE_PARTS_BATCHED_CONTRACT, .metal, &facts, spec.plan);
    const pso = try cache.getOrCompileBundle(dev, DECODE_PARTS_BATCHED_BUNDLE);
    if (pso.simd_width != prep.SIMD_WIDTH or pso.max_tg_threads < 256) return error.OccupancyFloorFailed;

    const root = graphs.graph_qsa_decode_parts_batched_gqa8_ch32_bf16.single;
    const p: graphs.DecodePartsBatchedParams = .{
        .ratio = spec.plan.ratio,
        .k_len = spec.plan.kv_len_base,
        .kb = spec.plan.kb,
        .scale = spec.scale,
        .ns = spec.plan.n_splits,
        .m_rows = v.dims.m_rows,
        .hq = v.dims.hq,
        .bl_s1 = v.dims.bl_s1,
        .bl_s2 = v.dims.bl_s2,
        .q_s1 = v.dims.q_s1,
        .q_s2 = v.dims.q_s2,
        .q_s3 = v.dims.q_s3,
        .k_s1 = v.dims.k_s1,
        .k_s2 = v.dims.k_s2,
        .k_s3 = v.dims.k_s3,
        .v_s1 = v.dims.v_s1,
        .v_s2 = v.dims.v_s2,
        .v_s3 = v.dims.v_s3,
    };
    const grid = [3]u32{ spec.plan.n_splits, v.dims.hkv, v.dims.m_rows };
    const tg = [3]u32{ graphs.GQA_SERVED * prep.SIMD_WIDTH, 1, 1 };

    try enc.bindPipeline(v.ticket(), pso);
    try enc.setTensorReadOnly(spec.q, comptime prep.bufSlot(root, "q"));
    try enc.setTensorReadOnly(spec.k, comptime prep.bufSlot(root, "k"));
    try enc.setTensorReadOnly(spec.v, comptime prep.bufSlot(root, "v"));
    try enc.setTensorReadOnly(spec.blocks, comptime prep.bufSlot(root, "blocks"));
    try enc.setTensor(spec.pacc, comptime prep.bufSlot(root, "pacc"));
    try enc.setTensor(spec.pml, comptime prep.bufSlot(root, "pml"));
    try enc.setValue(graphs.DecodePartsBatchedParams, &p, comptime prep.paramsSlot(root));
    try enc.launchThreadgroups(v.ticket(), grid, tg);
    return .{
        .graph_name = prep.graphNameFromBundle(DECODE_PARTS_BATCHED_BUNDLE),
        .grid = grid,
        .tg = tg,
        .metrics = .{ .max_total_threads_per_threadgroup = pso.max_tg_threads, .thread_execution_width = pso.simd_width, .static_tg_memory_bytes = 0 },
    };
}

pub const DecodeMergeBatchedSpec = struct {
    /// `[m_rows, hq, 65, 256]` F32, row-contiguous.
    pacc: qs.Tensor,
    /// `[m_rows, hq, 65, 2]` F32, row-contiguous.
    pml: qs.Tensor,
    /// `[1, hq, m_rows, 256]` BF16, row-contiguous, non-aliasing.
    out: qs.Tensor,
    plan: QsaDecodeBatchedSplitPlan,
};

pub const DecodeMergeBatchedDims = struct {
    hq: u32,
    m_rows: u32,
};

fn validateDecodeMergeBatchedDims(
    facts: *const op_contract.Facts(DecodeMergeArg),
    plan: QsaDecodeBatchedSplitPlan,
) op_contract.Error!op_contract.Need(DecodeMergeArg, DecodeMergeBatchedDims) {
    const expected = try QsaDecodeBatchedSplitPlan.init(plan.kv_len_base, plan.m_rows, plan.kb, plan.ratio);
    if (plan.n_splits != expected.n_splits) return error.InvalidShape;
    const paf = facts.get(.pacc) orelse return error.InvalidShape;
    const pmf = facts.get(.pml) orelse return error.InvalidShape;
    const of = facts.get(.out) orelse return error.InvalidShape;

    const hq = try op_contract.checkedPosDimU32(paf.shape[1]);
    if (hq != 2 * graphs.GQA_SERVED) return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(paf.shape[0]) != plan.m_rows or
        try op_contract.checkedPosDimU32(paf.shape[2]) != plan.n_splits or
        try op_contract.checkedPosDimU32(paf.shape[3]) != graphs.HEAD_DIM)
    {
        return error.InvalidShape;
    }
    if (try op_contract.checkedPosDimU32(pmf.shape[0]) != plan.m_rows or
        try op_contract.checkedPosDimU32(pmf.shape[1]) != hq or
        try op_contract.checkedPosDimU32(pmf.shape[2]) != plan.n_splits or
        try op_contract.checkedPosDimU32(pmf.shape[3]) != 2)
    {
        return error.InvalidShape;
    }
    if (of.shape[0] != 1 or
        try op_contract.checkedPosDimU32(of.shape[1]) != hq or
        try op_contract.checkedPosDimU32(of.shape[2]) != plan.m_rows or
        try op_contract.checkedPosDimU32(of.shape[3]) != graphs.HEAD_DIM)
    {
        return error.InvalidShape;
    }

    const slots = try op_contract.checkedMulU64(plan.m_rows, hq);
    const slot_splits = try op_contract.checkedMulU64(slots, plan.n_splits);
    return .{
        .dims = .{ .hq = hq, .m_rows = plan.m_rows },
        .elems = .init(.{
            .pacc = try op_contract.checkedMulU64(slot_splits, graphs.HEAD_DIM),
            .pml = try op_contract.checkedMulU64(slot_splits, 2),
            .out = try op_contract.checkedMulU64(slots, graphs.HEAD_DIM),
        }),
    };
}

pub const DECODE_MERGE_BATCHED_CONTRACT: op_contract.OpContract(DecodeMergeArg, prep.Route, QsaDecodeBatchedSplitPlan, DecodeMergeBatchedDims) = .{
    .args = .init(.{
        .pacc = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(4), .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .pml = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(4), .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .out = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.exact(4), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
    }),
    .kernels = .init(.{ .metal = &.{fusion_gen.qsa_decode_merge_batched_ns65_bf16_metal_fn} }),
    .dims = validateDecodeMergeBatchedDims,
};

pub const DECODE_MERGE_BATCHED_BUNDLE: qs.KernelBundle = .{
    .fn_name_z = fusion_gen.qsa_decode_merge_batched_ns65_bf16_metal_fn,
    .msl_source = fusion_gen.qsa_decode_merge_batched_ns65_bf16_metal_msl,
    .math_mode = fusion_gen.qsa_decode_merge_batched_ns65_bf16_metal_math_mode,
};

pub fn encodeDecodeMergeBatched(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: DecodeMergeBatchedSpec,
) prep.DispatchError!prep.DispatchResult {
    if (dev.vt.kind != .metal) return error.UnsupportedOperation;
    const facts: op_contract.Facts(DecodeMergeArg) = .init(.{
        .pacc = spec.pacc.facts(),
        .pml = spec.pml.facts(),
        .out = spec.out.facts(),
    });
    const v = try op_contract.validate(&DECODE_MERGE_BATCHED_CONTRACT, .metal, &facts, spec.plan);
    const pso = try cache.getOrCompileBundle(dev, DECODE_MERGE_BATCHED_BUNDLE);
    if (pso.simd_width != prep.SIMD_WIDTH or pso.max_tg_threads < 256) return error.OccupancyFloorFailed;

    const root = graphs.graph_qsa_decode_merge_batched_ns65_bf16.single;
    const p: graphs.DecodeMergeBatchedParams = .{ .hq = v.dims.hq, .m_rows = v.dims.m_rows };
    const grid = [3]u32{ v.dims.hq, v.dims.m_rows, 1 };
    const tg = [3]u32{ graphs.HEAD_DIM, 1, 1 };

    try enc.bindPipeline(v.ticket(), pso);
    try enc.setTensorReadOnly(spec.pacc, comptime prep.bufSlot(root, "pacc"));
    try enc.setTensorReadOnly(spec.pml, comptime prep.bufSlot(root, "pml"));
    try enc.setTensor(spec.out, comptime prep.bufSlot(root, "out"));
    try enc.setValue(graphs.DecodeMergeBatchedParams, &p, comptime prep.paramsSlot(root));
    try enc.launchThreadgroups(v.ticket(), grid, tg);
    return .{
        .graph_name = prep.graphNameFromBundle(DECODE_MERGE_BATCHED_BUNDLE),
        .grid = grid,
        .tg = tg,
        .metrics = .{ .max_total_threads_per_threadgroup = pso.max_tg_threads, .thread_execution_width = pso.simd_width, .static_tg_memory_bytes = 272 },
    };
}

// ── 4. Batched Tree/Linear Separate-KV Verify `QsaDecodePartsTree` (`M = 1..8`) ──

pub const MAX_TREE_NK_LEN: u32 = 16;

/// Single-owner split plan for tree/linear separate-KV decode & verify (`1 <= m_rows <= 8`).
/// Serves single-row separate-KV MTP drafting (`m_rows == 1`, `tree_mode == true`, `ancb[0] = (1 << nk_len) - 1`)
/// as well as linear and branching verify trees (`m_rows = 2..8`) on immutable history `(k, v)` (`[0..p0)`)
/// + separate candidate `(nk, nv)` (`[0..nk_len)`), reusing `DECODE_MERGE_BATCHED_BUNDLE` (`NS = 65`) unchanged.
///
/// ## Caller contract on GPU data (not host-verifiable)
/// - Candidate order within the verify window is ascending candidate index (`nth_set_bit16`),
///   which matches root-to-node path order iff parents have strictly lower indices than children
///   and each `ancb[row]` contains `row`'s own bit plus only its true ancestors.
/// - `nb_blk_limit` is mandatory in `[p0 / 4, p0 / 4 + ((p0 % 4) + nk_len) / 4]` (zero is refused)
///   so complete in-window blocks close identically to sequential `M = 1` `QsaDecodeParts` (`0-ULP`).
/// - Any block ID in `[hist_complete + n_extra(row), nb_blk_limit)` is masked out by the kernel;
///   for 0-ULP parity with `M = 1`, the caller's scorer/selector must mask uncompleted extra blocks
///   per row (via `vflags`) so both select identical block lists.
pub const QsaDecodeTreeSplitPlan = struct {
    p0: u32,
    m_rows: u32,
    nk_len: u32,
    nb_blk_limit: u32,
    tree_mode: bool,
    kb: u32,
    ratio: u32,
    n_splits: u32,

    pub fn init(
        p0: u32,
        m_rows: u32,
        nk_len: u32,
        nb_blk_limit: u32,
        tree_mode: bool,
        kb: u32,
        ratio: u32,
    ) op_contract.Error!QsaDecodeTreeSplitPlan {
        if (p0 < graphs.RATIO_SERVED or m_rows < 1 or m_rows > MAX_BATCHED_VERIFY_ROWS or
            nk_len < m_rows or nk_len > MAX_TREE_NK_LEN or
            kb != graphs.PREFILL_TOPK_CAP or ratio != graphs.RATIO_SERVED)
        {
            return error.InvalidShape;
        }
        const n_htail: u32 = p0 % ratio;
        if (n_htail + nk_len > MAX_TREE_NK_LEN) return error.InvalidShape;
        const hist_complete: u32 = p0 / ratio;
        const max_extra: u32 = (n_htail + nk_len) / ratio;
        if (hist_complete + max_extra < kb) return error.InvalidShape;
        if (nb_blk_limit < hist_complete or nb_blk_limit > hist_complete + max_extra) {
            return error.InvalidShape;
        }
        return .{
            .p0 = p0,
            .m_rows = m_rows,
            .nk_len = nk_len,
            .nb_blk_limit = nb_blk_limit,
            .tree_mode = tree_mode,
            .kb = kb,
            .ratio = ratio,
            .n_splits = graphs.DECODE_NS_65,
        };
    }
};

pub const DecodePartsTreeSpec = struct {
    /// `[1, hq, m_rows, 256]` BF16, row-contiguous, 16-byte aligned (`hq == 16`).
    q: qs.Tensor,
    /// `[1, hkv, hk_cap, 256]` BF16, immutable history K (`hk_cap >= plan.p0`, 16-byte aligned).
    k: qs.Tensor,
    /// `[1, hkv, hv_cap, 256]` BF16, immutable history V (`hv_cap >= plan.p0`, 16-byte aligned).
    v: qs.Tensor,
    /// `[1, hkv, nk_cap, 256]` BF16, candidate K (`nk_cap >= plan.nk_len`, 16-byte aligned).
    nk: qs.Tensor,
    /// `[1, hkv, nv_cap, 256]` BF16, candidate V (`nv_cap >= plan.nk_len`, 16-byte aligned).
    nv: qs.Tensor,
    /// `[1, m_rows, plan.kb]` I32, row-contiguous, sorted ascending, `0x7fffffff` padded.
    blocks: qs.Tensor,
    /// `[anc_len]` U32 (`anc_len >= m_rows` when `tree_mode`, else `>= 1`), row-contiguous.
    ancb: qs.Tensor,
    /// `[m_rows, hq, 65, 256]` F32, row-contiguous, 16-byte aligned, non-aliasing.
    pacc: qs.Tensor,
    /// `[m_rows, hq, 65, 2]` F32, row-contiguous, non-aliasing.
    pml: qs.Tensor,
    scale: f32,
    plan: QsaDecodeTreeSplitPlan,
};

pub const DecodePartsTreeArg = enum(u8) { q, k, v, nk, nv, blocks, ancb, pacc, pml };
pub const DecodePartsTreeDims = struct {
    hq: u32,
    hkv: u32,
    m_rows: u32,
    bl_s1: u32,
    bl_s2: u32,
    q_s1: u32,
    q_s2: u32,
    q_s3: u32,
    k_s1: u32,
    k_s2: u32,
    k_s3: u32,
    v_s1: u32,
    v_s2: u32,
    v_s3: u32,
    nk_s1: u32,
    nk_s2: u32,
    nk_s3: u32,
    nv_s1: u32,
    nv_s2: u32,
    nv_s3: u32,
};

fn validateDecodePartsTreeDims(
    facts: *const op_contract.Facts(DecodePartsTreeArg),
    plan: QsaDecodeTreeSplitPlan,
) op_contract.Error!op_contract.Need(DecodePartsTreeArg, DecodePartsTreeDims) {
    const expected = try QsaDecodeTreeSplitPlan.init(
        plan.p0,
        plan.m_rows,
        plan.nk_len,
        plan.nb_blk_limit,
        plan.tree_mode,
        plan.kb,
        plan.ratio,
    );
    if (plan.n_splits != expected.n_splits) return error.InvalidShape;

    const qf = facts.get(.q) orelse return error.InvalidShape;
    const kf = facts.get(.k) orelse return error.InvalidShape;
    const vf = facts.get(.v) orelse return error.InvalidShape;
    const nkf = facts.get(.nk) orelse return error.InvalidShape;
    const nvf = facts.get(.nv) orelse return error.InvalidShape;
    const blf = facts.get(.blocks) orelse return error.InvalidShape;
    const ancf = facts.get(.ancb) orelse return error.InvalidShape;
    const paf = facts.get(.pacc) orelse return error.InvalidShape;
    const pmf = facts.get(.pml) orelse return error.InvalidShape;

    if (qf.shape[0] != 1 or
        try op_contract.checkedPosDimU32(qf.shape[2]) != plan.m_rows or
        try op_contract.checkedPosDimU32(qf.shape[3]) != graphs.HEAD_DIM)
    {
        return error.InvalidShape;
    }
    const hq = try op_contract.checkedPosDimU32(qf.shape[1]);
    if (kf.shape[0] != 1 or vf.shape[0] != 1 or nkf.shape[0] != 1 or nvf.shape[0] != 1) return error.InvalidShape;
    const hkv = try op_contract.checkedPosDimU32(kf.shape[1]);
    if (hkv != 2 or hq != hkv * graphs.GQA_SERVED) return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(vf.shape[1]) != hkv or
        try op_contract.checkedPosDimU32(nkf.shape[1]) != hkv or
        try op_contract.checkedPosDimU32(nvf.shape[1]) != hkv) return error.InvalidShape;

    const k_cap = try op_contract.checkedPosDimU32(kf.shape[2]);
    const v_cap = try op_contract.checkedPosDimU32(vf.shape[2]);
    const nk_cap = try op_contract.checkedPosDimU32(nkf.shape[2]);
    const nv_cap = try op_contract.checkedPosDimU32(nvf.shape[2]);
    if (k_cap < plan.p0 or v_cap < plan.p0 or nk_cap < plan.nk_len or nv_cap < plan.nk_len) return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(kf.shape[3]) != graphs.HEAD_DIM or
        try op_contract.checkedPosDimU32(vf.shape[3]) != graphs.HEAD_DIM or
        try op_contract.checkedPosDimU32(nkf.shape[3]) != graphs.HEAD_DIM or
        try op_contract.checkedPosDimU32(nvf.shape[3]) != graphs.HEAD_DIM) return error.InvalidShape;

    if (blf.shape[0] != 1 or
        try op_contract.checkedPosDimU32(blf.shape[1]) != plan.m_rows or
        try op_contract.checkedPosDimU32(blf.shape[2]) != plan.kb)
    {
        return error.InvalidShape;
    }
    const anc_len = try op_contract.checkedPosDimU32(ancf.shape[0]);
    const min_anc: u32 = if (plan.tree_mode) plan.m_rows else 1;
    if (anc_len < min_anc) return error.InvalidShape;

    if (try op_contract.checkedPosDimU32(paf.shape[0]) != plan.m_rows or
        try op_contract.checkedPosDimU32(paf.shape[1]) != hq or
        try op_contract.checkedPosDimU32(paf.shape[2]) != plan.n_splits or
        try op_contract.checkedPosDimU32(paf.shape[3]) != graphs.HEAD_DIM)
    {
        return error.InvalidShape;
    }
    if (try op_contract.checkedPosDimU32(pmf.shape[0]) != plan.m_rows or
        try op_contract.checkedPosDimU32(pmf.shape[1]) != hq or
        try op_contract.checkedPosDimU32(pmf.shape[2]) != plan.n_splits or
        try op_contract.checkedPosDimU32(pmf.shape[3]) != 2)
    {
        return error.InvalidShape;
    }

    const k_s1 = try prep.checkedStrideU32(kf.strides[1]);
    const k_s2 = try prep.checkedStrideU32(kf.strides[2]);
    const k_s3 = try prep.checkedStrideU32(kf.strides[3]);
    const v_s1 = try prep.checkedStrideU32(vf.strides[1]);
    const v_s2 = try prep.checkedStrideU32(vf.strides[2]);
    const v_s3 = try prep.checkedStrideU32(vf.strides[3]);
    const nk_s1 = try prep.checkedStrideU32(nkf.strides[1]);
    const nk_s2 = try prep.checkedStrideU32(nkf.strides[2]);
    const nk_s3 = try prep.checkedStrideU32(nkf.strides[3]);
    const nv_s1 = try prep.checkedStrideU32(nvf.strides[1]);
    const nv_s2 = try prep.checkedStrideU32(nvf.strides[2]);
    const nv_s3 = try prep.checkedStrideU32(nvf.strides[3]);
    const min_k_s1 = std.math.mul(u32, k_cap, graphs.HEAD_DIM) catch return error.InvalidShape;
    const min_v_s1 = std.math.mul(u32, v_cap, graphs.HEAD_DIM) catch return error.InvalidShape;
    const min_nk_s1 = std.math.mul(u32, nk_cap, graphs.HEAD_DIM) catch return error.InvalidShape;
    const min_nv_s1 = std.math.mul(u32, nv_cap, graphs.HEAD_DIM) catch return error.InvalidShape;
    if (k_s3 != 1 or k_s2 != graphs.HEAD_DIM or k_s1 < min_k_s1 or
        v_s3 != 1 or v_s2 != graphs.HEAD_DIM or v_s1 < min_v_s1 or
        nk_s3 != 1 or nk_s2 != graphs.HEAD_DIM or nk_s1 < min_nk_s1 or
        nv_s3 != 1 or nv_s2 != graphs.HEAD_DIM or nv_s1 < min_nv_s1)
    {
        return error.InvalidShape;
    }
    if (!op_contract.isByteOffsetAligned(qf, 16) or
        !op_contract.isByteOffsetAligned(kf, 16) or
        !op_contract.isByteOffsetAligned(vf, 16) or
        !op_contract.isByteOffsetAligned(nkf, 16) or
        !op_contract.isByteOffsetAligned(nvf, 16) or
        !op_contract.isByteOffsetAligned(paf, 16))
    {
        return error.InvalidShape;
    }

    const slots = try op_contract.checkedMulU64(plan.m_rows, hq);
    const slot_splits = try op_contract.checkedMulU64(slots, plan.n_splits);
    return .{
        .dims = .{
            .hq = hq,
            .hkv = hkv,
            .m_rows = plan.m_rows,
            .bl_s1 = try prep.checkedStrideU32(blf.strides[1]),
            .bl_s2 = try prep.checkedStrideU32(blf.strides[2]),
            .q_s1 = try prep.checkedStrideU32(qf.strides[1]),
            .q_s2 = try prep.checkedStrideU32(qf.strides[2]),
            .q_s3 = try prep.checkedStrideU32(qf.strides[3]),
            .k_s1 = k_s1,
            .k_s2 = k_s2,
            .k_s3 = k_s3,
            .v_s1 = v_s1,
            .v_s2 = v_s2,
            .v_s3 = v_s3,
            .nk_s1 = nk_s1,
            .nk_s2 = nk_s2,
            .nk_s3 = nk_s3,
            .nv_s1 = nv_s1,
            .nv_s2 = nv_s2,
            .nv_s3 = nv_s3,
        },
        .elems = .init(.{
            .q = try op_contract.checkedMulU64(slots, graphs.HEAD_DIM),
            .k = try op_contract.checkedMulU64(try op_contract.checkedMulU64(hkv, k_cap), graphs.HEAD_DIM),
            .v = try op_contract.checkedMulU64(try op_contract.checkedMulU64(hkv, v_cap), graphs.HEAD_DIM),
            .nk = try op_contract.checkedMulU64(try op_contract.checkedMulU64(hkv, nk_cap), graphs.HEAD_DIM),
            .nv = try op_contract.checkedMulU64(try op_contract.checkedMulU64(hkv, nv_cap), graphs.HEAD_DIM),
            .blocks = try op_contract.checkedMulU64(plan.m_rows, plan.kb),
            .ancb = anc_len,
            .pacc = try op_contract.checkedMulU64(slot_splits, graphs.HEAD_DIM),
            .pml = try op_contract.checkedMulU64(slot_splits, 2),
        }),
    };
}

pub const DECODE_PARTS_TREE_CONTRACT: op_contract.OpContract(DecodePartsTreeArg, prep.Route, QsaDecodeTreeSplitPlan, DecodePartsTreeDims) = .{
    .args = .init(.{
        .q = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(4), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .k = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(4), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .strided }), .extent = .at_least, .in_place_with = null },
        .v = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(4), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .strided }), .extent = .at_least, .in_place_with = null },
        .nk = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(4), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .strided }), .extent = .at_least, .in_place_with = null },
        .nv = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(4), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .strided }), .extent = .at_least, .in_place_with = null },
        .blocks = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(3), .dtypes = op_contract.DTypeSet.only(.int32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .ancb = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(1), .dtypes = op_contract.DTypeSet.only(.uint32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .at_least, .in_place_with = null },
        .pacc = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.exact(4), .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .pml = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.exact(4), .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
    }),
    .kernels = .init(.{ .metal = &.{fusion_gen.qsa_decode_parts_tree_gqa8_ch32_bf16_metal_fn} }),
    .dims = validateDecodePartsTreeDims,
};

pub const DECODE_PARTS_TREE_BUNDLE: qs.KernelBundle = .{
    .fn_name_z = fusion_gen.qsa_decode_parts_tree_gqa8_ch32_bf16_metal_fn,
    .msl_source = fusion_gen.qsa_decode_parts_tree_gqa8_ch32_bf16_metal_msl,
    .math_mode = fusion_gen.qsa_decode_parts_tree_gqa8_ch32_bf16_metal_math_mode,
};

pub fn encodeDecodePartsTreeWithPso(
    dev: qs.Device,
    pso: qs.Pipeline,
    enc: *qs.Encoder,
    spec: DecodePartsTreeSpec,
) prep.DispatchError!prep.DispatchResult {
    if (dev.vt.kind != .metal) return error.UnsupportedOperation;
    if (!std.math.isFinite(spec.scale) or spec.scale <= 0.0) return error.InvalidShape;
    const facts: op_contract.Facts(DecodePartsTreeArg) = .init(.{
        .q = spec.q.facts(),
        .k = spec.k.facts(),
        .v = spec.v.facts(),
        .nk = spec.nk.facts(),
        .nv = spec.nv.facts(),
        .blocks = spec.blocks.facts(),
        .ancb = spec.ancb.facts(),
        .pacc = spec.pacc.facts(),
        .pml = spec.pml.facts(),
    });
    const v = try op_contract.validate(&DECODE_PARTS_TREE_CONTRACT, .metal, &facts, spec.plan);
    if (pso.simd_width != prep.SIMD_WIDTH or pso.max_tg_threads < 256) return error.OccupancyFloorFailed;

    const root = graphs.graph_qsa_decode_parts_tree_gqa8_ch32_bf16.single;
    const p: graphs.DecodePartsTreeParams = .{
        .ratio = spec.plan.ratio,
        .p0 = spec.plan.p0,
        .nk_len = spec.plan.nk_len,
        .nb_blk_limit = spec.plan.nb_blk_limit,
        .tree_mode = if (spec.plan.tree_mode) 1 else 0,
        .kb = spec.plan.kb,
        .scale = spec.scale,
        .ns = spec.plan.n_splits,
        .m_rows = v.dims.m_rows,
        .hq = v.dims.hq,
        .bl_s1 = v.dims.bl_s1,
        .bl_s2 = v.dims.bl_s2,
        .q_s1 = v.dims.q_s1,
        .q_s2 = v.dims.q_s2,
        .q_s3 = v.dims.q_s3,
        .k_s1 = v.dims.k_s1,
        .k_s2 = v.dims.k_s2,
        .k_s3 = v.dims.k_s3,
        .v_s1 = v.dims.v_s1,
        .v_s2 = v.dims.v_s2,
        .v_s3 = v.dims.v_s3,
        .nk_s1 = v.dims.nk_s1,
        .nk_s2 = v.dims.nk_s2,
        .nk_s3 = v.dims.nk_s3,
        .nv_s1 = v.dims.nv_s1,
        .nv_s2 = v.dims.nv_s2,
        .nv_s3 = v.dims.nv_s3,
    };
    const grid = [3]u32{ spec.plan.n_splits, v.dims.hkv, v.dims.m_rows };
    const tg = [3]u32{ graphs.GQA_SERVED * prep.SIMD_WIDTH, 1, 1 };

    try enc.bindPipeline(v.ticket(), pso);
    try enc.setTensorReadOnly(spec.q, comptime prep.bufSlot(root, "q"));
    try enc.setTensorReadOnly(spec.k, comptime prep.bufSlot(root, "k"));
    try enc.setTensorReadOnly(spec.v, comptime prep.bufSlot(root, "v"));
    try enc.setTensorReadOnly(spec.nk, comptime prep.bufSlot(root, "nk"));
    try enc.setTensorReadOnly(spec.nv, comptime prep.bufSlot(root, "nv"));
    try enc.setTensorReadOnly(spec.blocks, comptime prep.bufSlot(root, "blocks"));
    try enc.setTensorReadOnly(spec.ancb, comptime prep.bufSlot(root, "ancb"));
    try enc.setTensor(spec.pacc, comptime prep.bufSlot(root, "pacc"));
    try enc.setTensor(spec.pml, comptime prep.bufSlot(root, "pml"));
    try enc.setValue(graphs.DecodePartsTreeParams, &p, comptime prep.paramsSlot(root));
    try enc.launchThreadgroups(v.ticket(), grid, tg);
    return .{
        .graph_name = prep.graphNameFromBundle(DECODE_PARTS_TREE_BUNDLE),
        .grid = grid,
        .tg = tg,
        .metrics = .{ .max_total_threads_per_threadgroup = pso.max_tg_threads, .thread_execution_width = pso.simd_width, .static_tg_memory_bytes = 0 },
    };
}

pub fn encodeDecodePartsTree(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: DecodePartsTreeSpec,
) prep.DispatchError!prep.DispatchResult {
    if (dev.vt.kind != .metal) return error.UnsupportedOperation;
    const pso = try cache.getOrCompileBundle(dev, DECODE_PARTS_TREE_BUNDLE);
    return encodeDecodePartsTreeWithPso(dev, pso, enc, spec);
}

pub const DecodeMergeTreeSpec = struct {
    /// `[m_rows, hq, 65, 256]` F32, row-contiguous.
    pacc: qs.Tensor,
    /// `[m_rows, hq, 65, 2]` F32, row-contiguous.
    pml: qs.Tensor,
    /// `[1, hq, m_rows, 256]` BF16, row-contiguous, non-aliasing.
    out: qs.Tensor,
    plan: QsaDecodeTreeSplitPlan,
};

fn validateDecodeMergeTreeDims(
    facts: *const op_contract.Facts(DecodeMergeArg),
    plan: QsaDecodeTreeSplitPlan,
) op_contract.Error!op_contract.Need(DecodeMergeArg, DecodeMergeBatchedDims) {
    const expected = try QsaDecodeTreeSplitPlan.init(
        plan.p0,
        plan.m_rows,
        plan.nk_len,
        plan.nb_blk_limit,
        plan.tree_mode,
        plan.kb,
        plan.ratio,
    );
    if (plan.n_splits != expected.n_splits) return error.InvalidShape;
    const paf = facts.get(.pacc) orelse return error.InvalidShape;
    const pmf = facts.get(.pml) orelse return error.InvalidShape;
    const of = facts.get(.out) orelse return error.InvalidShape;

    const hq = try op_contract.checkedPosDimU32(paf.shape[1]);
    if (hq != 2 * graphs.GQA_SERVED) return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(paf.shape[0]) != plan.m_rows or
        try op_contract.checkedPosDimU32(paf.shape[2]) != plan.n_splits or
        try op_contract.checkedPosDimU32(paf.shape[3]) != graphs.HEAD_DIM)
    {
        return error.InvalidShape;
    }
    if (try op_contract.checkedPosDimU32(pmf.shape[0]) != plan.m_rows or
        try op_contract.checkedPosDimU32(pmf.shape[1]) != hq or
        try op_contract.checkedPosDimU32(pmf.shape[2]) != plan.n_splits or
        try op_contract.checkedPosDimU32(pmf.shape[3]) != 2)
    {
        return error.InvalidShape;
    }
    if (of.shape[0] != 1 or
        try op_contract.checkedPosDimU32(of.shape[1]) != hq or
        try op_contract.checkedPosDimU32(of.shape[2]) != plan.m_rows or
        try op_contract.checkedPosDimU32(of.shape[3]) != graphs.HEAD_DIM)
    {
        return error.InvalidShape;
    }

    const slots = try op_contract.checkedMulU64(plan.m_rows, hq);
    const slot_splits = try op_contract.checkedMulU64(slots, plan.n_splits);
    return .{
        .dims = .{ .hq = hq, .m_rows = plan.m_rows },
        .elems = .init(.{
            .pacc = try op_contract.checkedMulU64(slot_splits, graphs.HEAD_DIM),
            .pml = try op_contract.checkedMulU64(slot_splits, 2),
            .out = try op_contract.checkedMulU64(slots, graphs.HEAD_DIM),
        }),
    };
}

pub const DECODE_MERGE_TREE_CONTRACT: op_contract.OpContract(DecodeMergeArg, prep.Route, QsaDecodeTreeSplitPlan, DecodeMergeBatchedDims) = .{
    .args = .init(.{
        .pacc = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(4), .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .pml = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(4), .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .out = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.exact(4), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
    }),
    .kernels = .init(.{ .metal = &.{fusion_gen.qsa_decode_merge_batched_ns65_bf16_metal_fn} }),
    .dims = validateDecodeMergeTreeDims,
};

/// Reuses `DECODE_MERGE_BATCHED_BUNDLE` (`qsa_decode_merge_batched_ns65_bf16`) with `QsaDecodeTreeSplitPlan`.
pub fn encodeDecodeMergeTree(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: DecodeMergeTreeSpec,
) prep.DispatchError!prep.DispatchResult {
    if (dev.vt.kind != .metal) return error.UnsupportedOperation;
    const facts: op_contract.Facts(DecodeMergeArg) = .init(.{
        .pacc = spec.pacc.facts(),
        .pml = spec.pml.facts(),
        .out = spec.out.facts(),
    });
    const v = try op_contract.validate(&DECODE_MERGE_TREE_CONTRACT, .metal, &facts, spec.plan);
    const pso = try cache.getOrCompileBundle(dev, DECODE_MERGE_BATCHED_BUNDLE);
    if (pso.simd_width != prep.SIMD_WIDTH or pso.max_tg_threads < 256) return error.OccupancyFloorFailed;

    const root = graphs.graph_qsa_decode_merge_batched_ns65_bf16.single;
    const p: graphs.DecodeMergeBatchedParams = .{ .hq = v.dims.hq, .m_rows = v.dims.m_rows };
    const grid = [3]u32{ v.dims.hq, v.dims.m_rows, 1 };
    const tg = [3]u32{ graphs.HEAD_DIM, 1, 1 };

    try enc.bindPipeline(v.ticket(), pso);
    try enc.setTensorReadOnly(spec.pacc, comptime prep.bufSlot(root, "pacc"));
    try enc.setTensorReadOnly(spec.pml, comptime prep.bufSlot(root, "pml"));
    try enc.setTensor(spec.out, comptime prep.bufSlot(root, "out"));
    try enc.setValue(graphs.DecodeMergeBatchedParams, &p, comptime prep.paramsSlot(root));
    try enc.launchThreadgroups(v.ticket(), grid, tg);
    return .{
        .graph_name = prep.graphNameFromBundle(DECODE_MERGE_BATCHED_BUNDLE),
        .grid = grid,
        .tg = tg,
        .metrics = .{ .max_total_threads_per_threadgroup = pso.max_tg_threads, .thread_execution_width = pso.simd_width, .static_tg_memory_bytes = 272 },
    };
}

test "qsa/decode: tree separate-KV split plan and fail-closed contracts" {
    const plan_b = try QsaDecodeTreeSplitPlan.init(2047, 5, 5, 513, true, 512, 4);
    try std.testing.expectEqual(@as(u32, 65), plan_b.n_splits);
    // Exact hist_complete limit (n_extra == 0) is accepted.
    const plan_no_extra = try QsaDecodeTreeSplitPlan.init(17724, 3, 3, 4431, true, 512, 4);
    try std.testing.expectEqual(@as(u32, 65), plan_no_extra.n_splits);
    // Single-row separate-KV overlay (M=1, nk_len=1..7, e.g. MTP drafting without padding rows) is accepted.
    const plan_m1 = try QsaDecodeTreeSplitPlan.init(2048, 1, 4, 513, true, 512, 4);
    try std.testing.expectEqual(@as(u32, 65), plan_m1.n_splits);
    const plan_m1_cross = try QsaDecodeTreeSplitPlan.init(2047, 1, 5, 513, true, 512, 4);
    try std.testing.expectEqual(@as(u32, 65), plan_m1_cross.n_splits);
    const f_m1_parts: op_contract.Facts(DecodePartsTreeArg) = .init(.{
        .q = prep.makeFakeFacts(&.{ 1, 16, 1, 256 }, .bfloat16, 1),
        .k = prep.makeFakeFacts(&.{ 1, 2, 2048, 256 }, .bfloat16, 2),
        .v = prep.makeFakeFacts(&.{ 1, 2, 2048, 256 }, .bfloat16, 3),
        .nk = prep.makeFakeFacts(&.{ 1, 2, 4, 256 }, .bfloat16, 4),
        .nv = prep.makeFakeFacts(&.{ 1, 2, 4, 256 }, .bfloat16, 5),
        .blocks = prep.makeFakeFacts(&.{ 1, 1, 512 }, .int32, 6),
        .ancb = prep.makeFakeFacts(&.{1}, .uint32, 7),
        .pacc = prep.makeFakeFacts(&.{ 1, 16, 65, 256 }, .float32, 8),
        .pml = prep.makeFakeFacts(&.{ 1, 16, 65, 2 }, .float32, 9),
    });
    _ = try op_contract.validate(&DECODE_PARTS_TREE_CONTRACT, .metal, &f_m1_parts, plan_m1);
    const f_m1_merge: op_contract.Facts(DecodeMergeArg) = .init(.{
        .pacc = prep.makeFakeFacts(&.{ 1, 16, 65, 256 }, .float32, 1),
        .pml = prep.makeFakeFacts(&.{ 1, 16, 65, 2 }, .float32, 2),
        .out = prep.makeFakeFacts(&.{ 1, 16, 1, 256 }, .bfloat16, 3),
    });
    _ = try op_contract.validate(&DECODE_MERGE_TREE_CONTRACT, .metal, &f_m1_merge, plan_m1);

    // Refuses M=0, M=9, nk_len<m_rows, nk_len>16, tail+nk>16,
    // small p0 where hist_complete+max_extra < 512, nb_blk_limit==0 (both tree and linear), bad nb_blk_limit, bad kb/ratio.
    try std.testing.expectError(error.InvalidShape, QsaDecodeTreeSplitPlan.init(2048, 0, 4, 512, true, 512, 4));
    try std.testing.expectError(error.InvalidShape, QsaDecodeTreeSplitPlan.init(2048, 1, 0, 512, true, 512, 4));
    try std.testing.expectError(error.InvalidShape, QsaDecodeTreeSplitPlan.init(2048, 9, 9, 514, true, 512, 4));
    try std.testing.expectError(error.InvalidShape, QsaDecodeTreeSplitPlan.init(2048, 5, 4, 513, true, 512, 4));
    try std.testing.expectError(error.InvalidShape, QsaDecodeTreeSplitPlan.init(2048, 4, 17, 516, true, 512, 4));
    try std.testing.expectError(error.InvalidShape, QsaDecodeTreeSplitPlan.init(2051, 4, 14, 516, true, 512, 4)); // tail=3 + 14 = 17 > 16
    try std.testing.expectError(error.InvalidShape, QsaDecodeTreeSplitPlan.init(2040, 4, 4, 511, true, 512, 4)); // 510 + 1 < 512
    try std.testing.expectError(error.InvalidShape, QsaDecodeTreeSplitPlan.init(2048, 4, 4, 0, true, 512, 4)); // nb_blk_limit==0 refused (tree)
    try std.testing.expectError(error.InvalidShape, QsaDecodeTreeSplitPlan.init(2048, 4, 4, 0, false, 512, 4)); // nb_blk_limit==0 refused (linear)
    try std.testing.expectError(error.InvalidShape, QsaDecodeTreeSplitPlan.init(2048, 4, 4, 511, true, 512, 4)); // nb_blk_limit < hist_complete
    try std.testing.expectError(error.InvalidShape, QsaDecodeTreeSplitPlan.init(2048, 4, 4, 514, true, 512, 4)); // nb_blk_limit > hist_complete + max_extra
    try std.testing.expectError(error.InvalidShape, QsaDecodeTreeSplitPlan.init(2048, 4, 4, 512, true, 510, 4));
    try std.testing.expectError(error.InvalidShape, QsaDecodeTreeSplitPlan.init(2048, 4, 4, 512, true, 512, 8));

    // Forged n_splits=64 refused fail-closed.
    const forged: QsaDecodeTreeSplitPlan = .{
        .p0 = 17725, .m_rows = 4, .nk_len = 4, .nb_blk_limit = 4432, .tree_mode = true, .kb = 512, .ratio = 4, .n_splits = 64,
    };
    const f_merge_bad: op_contract.Facts(DecodeMergeArg) = .init(.{
        .pacc = prep.makeFakeFacts(&.{ 4, 16, 64, 256 }, .float32, 1),
        .pml = prep.makeFakeFacts(&.{ 4, 16, 64, 2 }, .float32, 2),
        .out = prep.makeFakeFacts(&.{ 1, 16, 4, 256 }, .bfloat16, 3),
    });
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&DECODE_MERGE_TREE_CONTRACT, .metal, &f_merge_bad, forged));

    // ancb length < m_rows refused when tree_mode=true; accepted when tree_mode=false with len>=1.
    const plan_t = try QsaDecodeTreeSplitPlan.init(17725, 5, 5, 4432, true, 512, 4);
    const f_parts_bad_anc: op_contract.Facts(DecodePartsTreeArg) = .init(.{
        .q = prep.makeFakeFacts(&.{ 1, 16, 5, 256 }, .bfloat16, 1),
        .k = prep.makeFakeFacts(&.{ 1, 2, 17725, 256 }, .bfloat16, 2),
        .v = prep.makeFakeFacts(&.{ 1, 2, 17725, 256 }, .bfloat16, 3),
        .nk = prep.makeFakeFacts(&.{ 1, 2, 5, 256 }, .bfloat16, 4),
        .nv = prep.makeFakeFacts(&.{ 1, 2, 5, 256 }, .bfloat16, 5),
        .blocks = prep.makeFakeFacts(&.{ 1, 5, 512 }, .int32, 6),
        .ancb = prep.makeFakeFacts(&.{4}, .uint32, 7),
        .pacc = prep.makeFakeFacts(&.{ 5, 16, 65, 256 }, .float32, 8),
        .pml = prep.makeFakeFacts(&.{ 5, 16, 65, 2 }, .float32, 9),
    });
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&DECODE_PARTS_TREE_CONTRACT, .metal, &f_parts_bad_anc, plan_t));

    const plan_lin = try QsaDecodeTreeSplitPlan.init(17725, 5, 5, 4432, false, 512, 4);
    _ = try op_contract.validate(&DECODE_PARTS_TREE_CONTRACT, .metal, &f_parts_bad_anc, plan_lin);
}

test "qsa/decode: batched linear-verify split plan and fail-closed contracts" {
    const plan = try QsaDecodeBatchedSplitPlan.init(2048, 8, 512, 4);
    try std.testing.expectEqual(@as(u32, 65), plan.n_splits);
    try std.testing.expectEqual(@as(u32, 2055), try plan.maxKvLen());

    // Refuses m_rows=0, m_rows=9, kv_len_base<2048, kb!=512, ratio!=4.
    try std.testing.expectError(error.InvalidShape, QsaDecodeBatchedSplitPlan.init(2048, 0, 512, 4));
    try std.testing.expectError(error.InvalidShape, QsaDecodeBatchedSplitPlan.init(2048, 9, 512, 4));
    try std.testing.expectError(error.InvalidShape, QsaDecodeBatchedSplitPlan.init(2047, 4, 512, 4));
    try std.testing.expectError(error.InvalidShape, QsaDecodeBatchedSplitPlan.init(2048, 4, 510, 4));
    try std.testing.expectError(error.InvalidShape, QsaDecodeBatchedSplitPlan.init(2048, 4, 512, 8));

    // Forged n_splits=64 refused fail-closed.
    const forged: QsaDecodeBatchedSplitPlan = .{ .kv_len_base = 2048, .m_rows = 4, .kb = 512, .ratio = 4, .n_splits = 64 };
    const f_merge_bad: op_contract.Facts(DecodeMergeArg) = .init(.{
        .pacc = prep.makeFakeFacts(&.{ 4, 16, 64, 256 }, .float32, 1),
        .pml = prep.makeFakeFacts(&.{ 4, 16, 64, 2 }, .float32, 2),
        .out = prep.makeFakeFacts(&.{ 1, 16, 4, 256 }, .bfloat16, 3),
    });
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&DECODE_MERGE_BATCHED_CONTRACT, .metal, &f_merge_bad, forged));

    const plan4 = try QsaDecodeBatchedSplitPlan.init(17724, 4, 512, 4);
    const f_merge_ok: op_contract.Facts(DecodeMergeArg) = .init(.{
        .pacc = prep.makeFakeFacts(&.{ 4, 16, 65, 256 }, .float32, 1),
        .pml = prep.makeFakeFacts(&.{ 4, 16, 65, 2 }, .float32, 2),
        .out = prep.makeFakeFacts(&.{ 1, 16, 4, 256 }, .bfloat16, 3),
    });
    _ = try op_contract.validate(&DECODE_MERGE_BATCHED_CONTRACT, .metal, &f_merge_ok, plan4);
}

test "qsa/decode: single-owner QsaDecodeSplitPlan ties parts and merge NS=64/65 (A2)" {
    // Exact NS=64 (tail == 0, kv_len=17724, kb=512, ratio=4 -> max_l=2048 -> 64 splits).
    const plan64 = try QsaDecodeSplitPlan.init(17724, 512, 4);
    try std.testing.expectEqual(@as(u32, 64), plan64.n_splits);
    _ = try plan64.mergeBundle();

    // Exact NS=65 (tail == 1, kv_len=17725, kb=512, ratio=4 -> max_l=2049 -> 65 splits).
    const plan65 = try QsaDecodeSplitPlan.init(17725, 512, 4);
    try std.testing.expectEqual(@as(u32, 65), plan65.n_splits);
    _ = try plan65.mergeBundle();

    // Unsupported NS=16 (kv_len=512 -> 16 splits), kv_len < kb*ratio (2017..2047 where tail would land inside split 63),
    // non-served kb!=512, and non-served ratio=8 refused fail-closed by init.
    try std.testing.expectError(error.InvalidShape, QsaDecodeSplitPlan.init(512, 512, 4));
    try std.testing.expectError(error.InvalidShape, QsaDecodeSplitPlan.init(2017, 512, 4));
    try std.testing.expectError(error.InvalidShape, QsaDecodeSplitPlan.init(2047, 512, 4));
    try std.testing.expectEqual(@as(u32, 64), (try QsaDecodeSplitPlan.init(2048, 512, 4)).n_splits);
    try std.testing.expectEqual(@as(u32, 65), (try QsaDecodeSplitPlan.init(2049, 512, 4)).n_splits);
    try std.testing.expectError(error.InvalidShape, QsaDecodeSplitPlan.init(17724, 512, 8));
    try std.testing.expectError(error.InvalidShape, QsaDecodeSplitPlan.init(17724, 510, 4));

    // Manually forged QsaDecodeSplitPlan with mismatched n_splits refused fail-closed.
    const forged_plan: QsaDecodeSplitPlan = .{ .kv_len = 17724, .kb = 512, .ratio = 4, .max_l = 2048, .n_splits = 65 };
    const f_forged: op_contract.Facts(DecodeMergeArg) = .init(.{
        .pacc = prep.makeFakeFacts(&.{ 16, 65, 256 }, .float32, 1),
        .pml = prep.makeFakeFacts(&.{ 16, 65, 2 }, .float32, 2),
        .out = prep.makeFakeFacts(&.{ 1, 16, 1, 256 }, .bfloat16, 3),
    });
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&DECODE_MERGE_CONTRACT, .metal, &f_forged, forged_plan));

    // Mismatched pacc/pml split count vs plan refused fail-closed.
    const f_mismatch: op_contract.Facts(DecodeMergeArg) = .init(.{
        .pacc = prep.makeFakeFacts(&.{ 16, 64, 256 }, .float32, 1),
        .pml = prep.makeFakeFacts(&.{ 16, 64, 2 }, .float32, 2),
        .out = prep.makeFakeFacts(&.{ 1, 16, 1, 256 }, .bfloat16, 3),
    });
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&DECODE_MERGE_CONTRACT, .metal, &f_mismatch, plan65));
    _ = try op_contract.validate(&DECODE_MERGE_CONTRACT, .metal, &f_mismatch, plan64);
}
