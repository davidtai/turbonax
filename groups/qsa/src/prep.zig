// SPDX-License-Identifier: Apache-2.0
//! Fail-closed Quicksilver CBC runtime dispatch for QSA prep & KV quantization kernels:
//!   - `encodePrepIdxQ`     (`qsa_prep_idx_q_bf16`, L234)
//!   - `encodeKvStatsPart`  (`qsa_kvstats_part_bf16`, L254)
//!   - `encodeKvStatsMerge` (`qsa_kvstats_merge_f32`, L253)
//!   - `encodeKvPrep256`    (`qsa_kvprep_256_blk_bf16` L257 / `qsa_kvprep_256_flat_bf16` L761)
//!
//! ## Ordering contract
//! All encoders run on a caller-owned single-CommandBuffer `qs.Encoder`. Whenever any input
//! buffer was produced earlier in the same compute encoder, the caller MUST issue
//! `enc.memoryBarrierBuffers()` before calling the consumer encoder (e.g. between
//! `encodeKvStatsPart` -> `encodeKvStatsMerge` -> `encodeKvPrep256`).

const std = @import("std");
const qs = @import("quicksilver");
const fusion = @import("quickgroup_fusion");
const fusion_gen = @import("turbonax_fusion_generated");
const graphs = @import("graphs.zig");

const op_contract = qs.op_contract;

pub const SIMD_WIDTH: u32 = 32;
pub const IDX_HEADS: u32 = graphs.IDX_HEADS;
pub const IDX_DIM: u32 = graphs.IDX_DIM;
pub const HEAD_DIM: u32 = graphs.HEAD_DIM;

pub const Route = enum(u8) { metal = 0 };

pub const PsoMetrics = struct {
    max_total_threads_per_threadgroup: u32,
    thread_execution_width: u32,
    static_tg_memory_bytes: u32,
};

pub const OccupancyError = error{
    OccupancyFloorFailed,
    ThreadgroupSramExceeded,
};

pub const DispatchError = qs.Error || OccupancyError;

pub const DispatchResult = struct {
    graph_name: []const u8,
    grid: [3]u32,
    tg: [3]u32,
    metrics: PsoMetrics,
};

pub fn ceilDiv(a: u32, b: u32) u32 {
    return (a + b - 1) / b;
}

pub fn bufSlot(comptime root: fusion.tree.Root, comptime name: []const u8) u32 {
    return comptime blk: {
        const abi = fusion.params.deriveRootAbiLayout(root, .metal);
        for (abi.buffers) |b| {
            if (std.mem.eql(u8, b.name, name)) break :blk b.index;
        }
        @compileError("missing buffer slot: " ++ name);
    };
}

pub fn paramsSlot(comptime root: fusion.tree.Root) u32 {
    return comptime fusion.params.deriveRootAbiLayout(root, .metal).params_buffer_index;
}

pub fn graphNameFromBundle(bundle: qs.KernelBundle) []const u8 {
    const fn_name: []const u8 = bundle.fn_name_z;
    const prefix = "qs_fus__";
    return if (std.mem.startsWith(u8, fn_name, prefix)) fn_name[prefix.len..] else fn_name;
}

pub fn checkedStrideU32(s: i64) op_contract.Error!u32 {
    if (s < 0 or s > std.math.maxInt(u32)) return error.InvalidShape;
    return @intCast(s);
}

/// Single-owner split-count calculation for `QsaKvStatsPartCore` / `QsaKvStatsMergeCore`
/// matching verbatim `src/attention/qsa.zig:prepKvStatsOnly`.
pub fn planKvStatsSplits(k_len: u32) op_contract.Error!u32 {
    if (k_len == 0) return error.InvalidShape;
    return @min(@as(u32, 64), ceilDiv(k_len, 256));
}

// ── 1. `QsaPrepIdxQCore` (L234) ──────────────────────────────────────────────

pub const PrepIdxQSpec = struct {
    /// `[1, n_q, C]` BF16 (`C >= 512`, strided allowed).
    qk: qs.Tensor,
    /// `[128]` BF16, row-contiguous.
    q_norm: qs.Tensor,
    /// `[n_q]` I32 (or `[1]` dummy when `use_offset == true`).
    pos: qs.Tensor,
    /// `[1, 4, n_q, 128]` BF16, row-contiguous, non-aliasing.
    out: qs.Tensor,
    rope_dims: u32 = 64,
    rope_theta: f32 = 10_000_000.0,
    eps: f32 = 1e-6,
    use_offset: bool = true,
    offset: i32 = 0,
};

pub const PrepIdxQArg = enum(u8) { qk, q_norm, pos, out };
pub const PrepIdxQOpts = struct {
    rope_dims: u32,
    use_offset: bool,
};
pub const PrepIdxQDims = struct {
    n_q: u32,
    qk_s1: u32,
    qk_s2: u32,
    pos_s0: u32,
};

fn validatePrepIdxQDims(
    facts: *const op_contract.Facts(PrepIdxQArg),
    opts: PrepIdxQOpts,
) op_contract.Error!op_contract.Need(PrepIdxQArg, PrepIdxQDims) {
    // Narrowed to the served Qwen4 L234 domain verified by `tests/qsa_served_gate.zig`.
    if (opts.rope_dims != 64 or !opts.use_offset) return error.InvalidShape;
    const qkf = facts.get(.qk) orelse return error.InvalidShape;
    const qnf = facts.get(.q_norm) orelse return error.InvalidShape;
    const pf = facts.get(.pos) orelse return error.InvalidShape;
    const of = facts.get(.out) orelse return error.InvalidShape;

    if (qkf.shape[0] != 1) return error.InvalidShape;
    const n_q = try op_contract.checkedPosDimU32(qkf.shape[1]);
    const c_dim = try op_contract.checkedPosDimU32(qkf.shape[2]);
    if (c_dim < IDX_HEADS * IDX_DIM) return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(qnf.shape[0]) != IDX_DIM) return error.InvalidShape;

    const pos_len = try op_contract.checkedPosDimU32(pf.shape[0]);

    if (of.shape[0] != 1 or
        try op_contract.checkedPosDimU32(of.shape[1]) != IDX_HEADS or
        try op_contract.checkedPosDimU32(of.shape[2]) != n_q or
        try op_contract.checkedPosDimU32(of.shape[3]) != IDX_DIM)
    {
        return error.InvalidShape;
    }

    const qk_s1 = try checkedStrideU32(qkf.strides[1]);
    const qk_s2 = try checkedStrideU32(qkf.strides[2]);
    // Narrowed to unit-stride feature axis (`qk_s2 == 1`) and non-overlapping row stride (`qk_s1 >= c_dim`).
    if (qk_s2 != 1 or qk_s1 < c_dim) return error.InvalidShape;
    const pos_s0 = try checkedStrideU32(pf.strides[0]);

    return .{
        .dims = .{ .n_q = n_q, .qk_s1 = qk_s1, .qk_s2 = qk_s2, .pos_s0 = pos_s0 },
        .elems = .init(.{
            .qk = try op_contract.checkedMulU64(n_q, c_dim),
            .q_norm = IDX_DIM,
            .pos = pos_len,
            .out = try op_contract.checkedMulU64(try op_contract.checkedMulU64(IDX_HEADS, n_q), IDX_DIM),
        }),
    };
}

/// Fail-closed contract for `qsa_prep_idx_q_bf16`.
/// Caller MUST issue `enc.memoryBarrierBuffers()` before `encodePrepIdxQ` if `qk` or `pos` was written
/// earlier in the same compute encoder.
pub const PREP_IDX_Q_CONTRACT: op_contract.OpContract(PrepIdxQArg, Route, PrepIdxQOpts, PrepIdxQDims) = .{
    .args = .init(.{
        .qk = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(3), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .strided }), .extent = .at_least, .in_place_with = null },
        .q_norm = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(1), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .pos = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(1), .dtypes = op_contract.DTypeSet.only(.int32), .dtype_as = null, .layout = .init(.{ .metal = .strided }), .extent = .at_least, .in_place_with = null },
        .out = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.exact(4), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
    }),
    .kernels = .init(.{ .metal = &.{fusion_gen.qsa_prep_idx_q_bf16_metal_fn} }),
    .dims = validatePrepIdxQDims,
};

pub const PREP_IDX_Q_BUNDLE: qs.KernelBundle = .{
    .fn_name_z = fusion_gen.qsa_prep_idx_q_bf16_metal_fn,
    .msl_source = fusion_gen.qsa_prep_idx_q_bf16_metal_msl,
    .math_mode = fusion_gen.qsa_prep_idx_q_bf16_metal_math_mode,
};

pub fn buildPrepIdxQFnConstants(
    rope_dims: u32,
    use_offset: bool,
    qk_s1: u32,
    qk_s2: u32,
    pos_s0: u32,
) qs.Error!qs.FnConstants {
    const root = graphs.graph_qsa_prep_idx_q_bf16.single;
    comptime {
        if (fusion.params.fnConstSlot(root, "rope_dims") != 0 or
            fusion.params.fnConstSlot(root, "use_offset") != 1 or
            fusion.params.fnConstSlot(root, "qk_s1") != 2 or
            fusion.params.fnConstSlot(root, "qk_s2") != 3 or
            fusion.params.fnConstSlot(root, "pos_s0") != 4)
        {
            @compileError("QsaPrepIdxQCore fn_const_params slot mismatch");
        }
    }
    var fc: qs.FnConstants = .{};
    try fusion.params.putFnConst(root, "rope_dims", &fc, rope_dims);
    try fusion.params.putFnConst(root, "use_offset", &fc, @as(u32, @intFromBool(use_offset)));
    try fusion.params.putFnConst(root, "qk_s1", &fc, qk_s1);
    try fusion.params.putFnConst(root, "qk_s2", &fc, qk_s2);
    try fusion.params.putFnConst(root, "pos_s0", &fc, pos_s0);
    return fc;
}

/// Pre-compiles and caches the specialized `QsaPrepIdxQCore` Metal pipeline.
pub fn prewarmPrepIdxQFc(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    rope_dims: u32,
    use_offset: bool,
    qk_s1: u32,
    qk_s2: u32,
    pos_s0: u32,
) DispatchError!qs.Pipeline {
    if (dev.vt.kind != .metal) return error.UnsupportedOperation;
    if ((rope_dims != 0 and rope_dims != 64) or qk_s1 < 512 or qk_s2 == 0 or pos_s0 == 0) {
        return error.InvalidShape;
    }
    const fc = try buildPrepIdxQFnConstants(rope_dims, use_offset, qk_s1, qk_s2, pos_s0);
    const pso = try cache.getOrCompileBundleFc(dev, PREP_IDX_Q_BUNDLE, &fc);
    if (pso.simd_width != SIMD_WIDTH or pso.max_tg_threads < 128) return error.OccupancyFloorFailed;
    return pso;
}

fn encodePrepIdxQImpl(
    comptime require_fc: bool,
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: PrepIdxQSpec,
) DispatchError!DispatchResult {
    if (dev.vt.kind != .metal) return error.UnsupportedOperation;
    const facts: op_contract.Facts(PrepIdxQArg) = .init(.{
        .qk = spec.qk.facts(),
        .q_norm = spec.q_norm.facts(),
        .pos = spec.pos.facts(),
        .out = spec.out.facts(),
    });
    const v = try op_contract.validate(&PREP_IDX_Q_CONTRACT, .metal, &facts, .{
        .rope_dims = spec.rope_dims,
        .use_offset = spec.use_offset,
    });

    const root = graphs.graph_qsa_prep_idx_q_bf16.single;
    const p: graphs.PrepIdxQParams = .{
        .n_q = v.dims.n_q,
        .rope_dims = spec.rope_dims,
        .rope_theta = spec.rope_theta,
        .eps = spec.eps,
        .use_offset = @intFromBool(spec.use_offset),
        .offset = spec.offset,
        .qk_s1 = v.dims.qk_s1,
        .qk_s2 = v.dims.qk_s2,
        .pos_s0 = v.dims.pos_s0,
    };
    const grid = [3]u32{ v.dims.n_q, 1, 1 };
    const tg = [3]u32{ 128, 1, 1 };

    const pso = if (comptime require_fc) fc_blk: {
        const fc = try buildPrepIdxQFnConstants(spec.rope_dims, spec.use_offset, v.dims.qk_s1, v.dims.qk_s2, v.dims.pos_s0);
        break :fc_blk try fusion.params.requireAndBindSpecialized(root, dev, cache, enc, v.ticket(), PREP_IDX_Q_BUNDLE, &fc, &p);
    } else rt_blk: {
        const pso_rt = try cache.getOrCompileBundle(dev, PREP_IDX_Q_BUNDLE);
        try enc.bindPipeline(v.ticket(), pso_rt);
        try enc.setValue(graphs.PrepIdxQParams, &p, comptime paramsSlot(root));
        break :rt_blk pso_rt;
    };
    if (pso.simd_width != SIMD_WIDTH or pso.max_tg_threads < 128) return error.OccupancyFloorFailed;
    try enc.setTensorReadOnly(spec.qk, comptime bufSlot(root, "qk"));
    try enc.setTensorReadOnly(spec.q_norm, comptime bufSlot(root, "q_norm"));
    try enc.setTensorReadOnly(spec.pos, comptime bufSlot(root, "pos"));
    try enc.setTensor(spec.out, comptime bufSlot(root, "out"));
    try enc.launchThreadgroups(v.ticket(), grid, tg);
    return .{
        .graph_name = graphNameFromBundle(PREP_IDX_Q_BUNDLE),
        .grid = grid,
        .tg = tg,
        .metrics = .{ .max_total_threads_per_threadgroup = pso.max_tg_threads, .thread_execution_width = pso.simd_width, .static_tg_memory_bytes = 0 },
    };
}

/// Encodes `qsa_prep_idx_q_bf16`. Caller MUST issue `enc.memoryBarrierBuffers()` before this
/// call whenever `qk` or `pos` was written earlier in the same compute encoder.
pub fn encodePrepIdxQ(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: PrepIdxQSpec,
) DispatchError!DispatchResult {
    return encodePrepIdxQImpl(false, dev, cache, enc, spec);
}

/// Encodes specialized `qsa_prep_idx_q_bf16` (`requireBundleFc` fail-closed).
pub fn encodePrepIdxQFc(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: PrepIdxQSpec,
) DispatchError!DispatchResult {
    return encodePrepIdxQImpl(true, dev, cache, enc, spec);
}

// ── 1b. `QsaPrepIdxQCore` Angle-Table Variant (`qsa_prep_idx_q_angles_bf16`) ─

pub const PrepIdxQAnglesSpec = struct {
    /// `[1, n_q, C]` BF16 (`C >= 512`, `qk_s2 == 1`, `qk_s1 >= C`).
    qk: qs.Tensor,
    /// `[128]` BF16, row-contiguous.
    q_norm: qs.Tensor,
    /// `[n_q, 64]` or `[1, n_q, 64]` F32 `[cos(32), sin(32)]` RoPE angles, 4-byte aligned.
    angles: qs.Tensor,
    /// `[1, 4, n_q, 128]` BF16, row-contiguous, non-aliasing.
    out: qs.Tensor,
    eps: f32 = 1e-6,
};

pub const PrepIdxQAnglesArg = enum(u8) { qk, q_norm, angles, out };
pub const PrepIdxQAnglesDims = struct {
    n_q: u32,
    qk_s1: u32,
    qk_s2: u32,
};

fn validatePrepIdxQAnglesDims(
    facts: *const op_contract.Facts(PrepIdxQAnglesArg),
    _: void,
) op_contract.Error!op_contract.Need(PrepIdxQAnglesArg, PrepIdxQAnglesDims) {
    const qkf = facts.get(.qk) orelse return error.InvalidShape;
    const qnf = facts.get(.q_norm) orelse return error.InvalidShape;
    const af = facts.get(.angles) orelse return error.InvalidShape;
    const of = facts.get(.out) orelse return error.InvalidShape;

    if (qkf.shape[0] != 1) return error.InvalidShape;
    const n_q = try op_contract.checkedPosDimU32(qkf.shape[1]);
    const c_dim = try op_contract.checkedPosDimU32(qkf.shape[2]);
    if (c_dim < IDX_HEADS * IDX_DIM) return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(qnf.shape[0]) != IDX_DIM) return error.InvalidShape;

    if (af.ndim == 2) {
        if (try op_contract.checkedPosDimU32(af.shape[0]) != n_q or
            try op_contract.checkedPosDimU32(af.shape[1]) != 64) return error.InvalidShape;
    } else if (af.ndim == 3) {
        if (af.shape[0] != 1 or
            try op_contract.checkedPosDimU32(af.shape[1]) != n_q or
            try op_contract.checkedPosDimU32(af.shape[2]) != 64) return error.InvalidShape;
    } else {
        return error.InvalidShape;
    }
    if (!op_contract.isByteOffsetAligned(af, 4)) return error.InvalidShape;

    if (of.shape[0] != 1 or
        try op_contract.checkedPosDimU32(of.shape[1]) != IDX_HEADS or
        try op_contract.checkedPosDimU32(of.shape[2]) != n_q or
        try op_contract.checkedPosDimU32(of.shape[3]) != IDX_DIM)
    {
        return error.InvalidShape;
    }

    const qk_s1 = try checkedStrideU32(qkf.strides[1]);
    const qk_s2 = try checkedStrideU32(qkf.strides[2]);
    if (qk_s2 != 1 or qk_s1 < c_dim) return error.InvalidShape;

    return .{
        .dims = .{ .n_q = n_q, .qk_s1 = qk_s1, .qk_s2 = qk_s2 },
        .elems = .init(.{
            .qk = try op_contract.checkedMulU64(n_q, c_dim),
            .q_norm = IDX_DIM,
            .angles = try op_contract.checkedMulU64(n_q, 64),
            .out = try op_contract.checkedMulU64(try op_contract.checkedMulU64(IDX_HEADS, n_q), IDX_DIM),
        }),
    };
}

pub const PREP_IDX_Q_ANGLES_CONTRACT: op_contract.OpContract(PrepIdxQAnglesArg, Route, void, PrepIdxQAnglesDims) = .{
    .args = .init(.{
        .qk = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(3), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .strided }), .extent = .at_least, .in_place_with = null },
        .q_norm = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(1), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .angles = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.range(2, 3), .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .out = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.exact(4), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
    }),
    .kernels = .init(.{ .metal = &.{fusion_gen.qsa_prep_idx_q_angles_bf16_metal_fn} }),
    .dims = validatePrepIdxQAnglesDims,
};

pub const PREP_IDX_Q_ANGLES_BUNDLE: qs.KernelBundle = .{
    .fn_name_z = fusion_gen.qsa_prep_idx_q_angles_bf16_metal_fn,
    .msl_source = fusion_gen.qsa_prep_idx_q_angles_bf16_metal_msl,
    .math_mode = fusion_gen.qsa_prep_idx_q_angles_bf16_metal_math_mode,
};

pub fn buildPrepIdxQAnglesFnConstants(qk_s1: u32, qk_s2: u32) qs.Error!qs.FnConstants {
    const root = graphs.graph_qsa_prep_idx_q_angles_bf16.single;
    comptime {
        if (fusion.params.fnConstSlot(root, "qk_s1") != 0 or
            fusion.params.fnConstSlot(root, "qk_s2") != 1)
        {
            @compileError("QsaPrepIdxQAngles fn_const_params slot mismatch");
        }
    }
    var fc: qs.FnConstants = .{};
    try fusion.params.putFnConst(root, "qk_s1", &fc, qk_s1);
    try fusion.params.putFnConst(root, "qk_s2", &fc, qk_s2);
    return fc;
}

pub fn prewarmPrepIdxQAnglesFc(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    qk_s1: u32,
    qk_s2: u32,
) DispatchError!qs.Pipeline {
    if (dev.vt.kind != .metal) return error.UnsupportedOperation;
    if (qk_s1 < IDX_HEADS * IDX_DIM or qk_s2 != 1) return error.InvalidShape;
    const fc = try buildPrepIdxQAnglesFnConstants(qk_s1, qk_s2);
    const pso = try cache.getOrCompileBundleFc(dev, PREP_IDX_Q_ANGLES_BUNDLE, &fc);
    if (pso.simd_width != SIMD_WIDTH or pso.max_tg_threads < 128) return error.OccupancyFloorFailed;
    return pso;
}

fn encodePrepIdxQAnglesImpl(
    comptime require_fc: bool,
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: PrepIdxQAnglesSpec,
) DispatchError!DispatchResult {
    if (dev.vt.kind != .metal) return error.UnsupportedOperation;
    if (!std.math.isFinite(spec.eps) or spec.eps < 0.0) return error.InvalidShape;
    const facts: op_contract.Facts(PrepIdxQAnglesArg) = .init(.{
        .qk = spec.qk.facts(),
        .q_norm = spec.q_norm.facts(),
        .angles = spec.angles.facts(),
        .out = spec.out.facts(),
    });
    const v = try op_contract.validate(&PREP_IDX_Q_ANGLES_CONTRACT, .metal, &facts, {});

    const root = graphs.graph_qsa_prep_idx_q_angles_bf16.single;
    const p: graphs.PrepIdxQAnglesParams = .{
        .n_q = v.dims.n_q,
        .eps = spec.eps,
        .qk_s1 = v.dims.qk_s1,
        .qk_s2 = v.dims.qk_s2,
    };
    const grid = [3]u32{ v.dims.n_q, 1, 1 };
    const tg = [3]u32{ 128, 1, 1 };

    const pso = if (comptime require_fc) fc_blk: {
        const fc = try buildPrepIdxQAnglesFnConstants(v.dims.qk_s1, v.dims.qk_s2);
        break :fc_blk try fusion.params.requireAndBindSpecialized(root, dev, cache, enc, v.ticket(), PREP_IDX_Q_ANGLES_BUNDLE, &fc, &p);
    } else rt_blk: {
        const pso_rt = try cache.getOrCompileBundle(dev, PREP_IDX_Q_ANGLES_BUNDLE);
        try enc.bindPipeline(v.ticket(), pso_rt);
        try enc.setValue(graphs.PrepIdxQAnglesParams, &p, comptime paramsSlot(root));
        break :rt_blk pso_rt;
    };
    if (pso.simd_width != SIMD_WIDTH or pso.max_tg_threads < 128) return error.OccupancyFloorFailed;
    try enc.setTensorReadOnly(spec.qk, comptime bufSlot(root, "qk"));
    try enc.setTensorReadOnly(spec.q_norm, comptime bufSlot(root, "q_norm"));
    try enc.setTensorReadOnly(spec.angles, comptime bufSlot(root, "angles"));
    try enc.setTensor(spec.out, comptime bufSlot(root, "out"));
    try enc.launchThreadgroups(v.ticket(), grid, tg);
    return .{
        .graph_name = graphNameFromBundle(PREP_IDX_Q_ANGLES_BUNDLE),
        .grid = grid,
        .tg = tg,
        .metrics = .{ .max_total_threads_per_threadgroup = pso.max_tg_threads, .thread_execution_width = pso.simd_width, .static_tg_memory_bytes = 0 },
    };
}

pub fn encodePrepIdxQAngles(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: PrepIdxQAnglesSpec,
) DispatchError!DispatchResult {
    return encodePrepIdxQAnglesImpl(false, dev, cache, enc, spec);
}

pub fn encodePrepIdxQAnglesFc(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: PrepIdxQAnglesSpec,
) DispatchError!DispatchResult {
    return encodePrepIdxQAnglesImpl(true, dev, cache, enc, spec);
}

// ── 2. `QsaKvStatsPartCore` (L254) & `QsaKvStatsMergeCore` (L253) ────────────

pub const KvStatsPartSpec = struct {
    /// `[1, hkv, k_len, 256]` BF16 (strided allowed).
    k: qs.Tensor,
    /// `[1, hkv, k_len, 256]` BF16 (strided allowed).
    v: qs.Tensor,
    /// `[2, hkv, n_splits, 256]` F32, row-contiguous, non-aliasing.
    part: qs.Tensor,
};

pub const KvStatsPartArg = enum(u8) { k, v, part };
pub const KvStatsPartDims = struct {
    hkv: u32,
    k_len: u32,
    n_splits: u32,
    k_s1: u32,
    k_s2: u32,
    k_s3: u32,
    v_s1: u32,
    v_s2: u32,
    v_s3: u32,
};

fn validateKvStatsPartDims(
    facts: *const op_contract.Facts(KvStatsPartArg),
    _: void,
) op_contract.Error!op_contract.Need(KvStatsPartArg, KvStatsPartDims) {
    const kf = facts.get(.k) orelse return error.InvalidShape;
    const vf = facts.get(.v) orelse return error.InvalidShape;
    const pf = facts.get(.part) orelse return error.InvalidShape;

    if (kf.shape[0] != 1 or vf.shape[0] != 1) return error.InvalidShape;
    const hkv = try op_contract.checkedPosDimU32(kf.shape[1]);
    if (hkv != 2) return error.InvalidShape;
    const k_len = try op_contract.checkedPosDimU32(kf.shape[2]);
    if (try op_contract.checkedPosDimU32(kf.shape[3]) != HEAD_DIM) return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(vf.shape[1]) != hkv or
        try op_contract.checkedPosDimU32(vf.shape[2]) != k_len or
        try op_contract.checkedPosDimU32(vf.shape[3]) != HEAD_DIM)
    {
        return error.InvalidShape;
    }

    if (pf.shape[0] != 2 or try op_contract.checkedPosDimU32(pf.shape[1]) != hkv or
        try op_contract.checkedPosDimU32(pf.shape[3]) != HEAD_DIM)
    {
        return error.InvalidShape;
    }
    const n_splits = try op_contract.checkedPosDimU32(pf.shape[2]);
    if (n_splits != try planKvStatsSplits(k_len)) return error.InvalidShape;
    const k_s1 = try checkedStrideU32(kf.strides[1]);
    const k_s2 = try checkedStrideU32(kf.strides[2]);
    const k_s3 = try checkedStrideU32(kf.strides[3]);
    const v_s1 = try checkedStrideU32(vf.strides[1]);
    const v_s2 = try checkedStrideU32(vf.strides[2]);
    const v_s3 = try checkedStrideU32(vf.strides[3]);
    const min_head_stride = std.math.mul(u32, k_len, HEAD_DIM) catch return error.InvalidShape;
    // Narrowed to contiguous head-dim & capacity-strided KV cache views (`s3 == 1, s2 == 256, s1 >= k_len*256`, 16B aligned).
    if (k_s3 != 1 or k_s2 != HEAD_DIM or k_s1 < min_head_stride or
        v_s3 != 1 or v_s2 != HEAD_DIM or v_s1 < min_head_stride)
    {
        return error.InvalidShape;
    }
    if (!op_contract.isByteOffsetAligned(kf, 16) or !op_contract.isByteOffsetAligned(vf, 16)) {
        return error.InvalidShape;
    }

    const kv_elems = try op_contract.checkedMulU64(try op_contract.checkedMulU64(hkv, k_len), HEAD_DIM);
    const part_elems = try op_contract.checkedMulU64(try op_contract.checkedMulU64(2 * hkv, n_splits), HEAD_DIM);

    return .{
        .dims = .{
            .hkv = hkv,
            .k_len = k_len,
            .n_splits = n_splits,
            .k_s1 = k_s1,
            .k_s2 = k_s2,
            .k_s3 = k_s3,
            .v_s1 = v_s1,
            .v_s2 = v_s2,
            .v_s3 = v_s3,
        },
        .elems = .init(.{ .k = kv_elems, .v = kv_elems, .part = part_elems }),
    };
}

/// Fail-closed contract for `qsa_kvstats_part_bf16`.
/// Caller MUST issue `enc.memoryBarrierBuffers()` before calling `encodeKvStatsPart` if `k`/`v`
/// were written earlier in the same compute encoder.
pub const KVSTATS_PART_CONTRACT: op_contract.OpContract(KvStatsPartArg, Route, void, KvStatsPartDims) = .{
    .args = .init(.{
        .k = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(4), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .strided }), .extent = .at_least, .in_place_with = null },
        .v = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(4), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .strided }), .extent = .at_least, .in_place_with = null },
        .part = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.exact(4), .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
    }),
    .kernels = .init(.{ .metal = &.{fusion_gen.qsa_kvstats_part_bf16_metal_fn} }),
    .dims = validateKvStatsPartDims,
};

pub const KVSTATS_PART_BUNDLE: qs.KernelBundle = .{
    .fn_name_z = fusion_gen.qsa_kvstats_part_bf16_metal_fn,
    .msl_source = fusion_gen.qsa_kvstats_part_bf16_metal_msl,
    .math_mode = fusion_gen.qsa_kvstats_part_bf16_metal_math_mode,
};

/// Encodes `qsa_kvstats_part_bf16`. Caller MUST issue `enc.memoryBarrierBuffers()` before this
/// call whenever `k`/`v` were written earlier in the same compute encoder, and again before
/// `encodeKvStatsMerge` (and before reusing `part` for a subsequent layer to avoid WAR races).
pub fn encodeKvStatsPart(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: KvStatsPartSpec,
) DispatchError!DispatchResult {
    if (dev.vt.kind != .metal) return error.UnsupportedOperation;
    const facts: op_contract.Facts(KvStatsPartArg) = .init(.{
        .k = spec.k.facts(),
        .v = spec.v.facts(),
        .part = spec.part.facts(),
    });
    const v = try op_contract.validate(&KVSTATS_PART_CONTRACT, .metal, &facts, {});
    const pso = try cache.getOrCompileBundle(dev, KVSTATS_PART_BUNDLE);
    if (pso.simd_width != SIMD_WIDTH or pso.max_tg_threads < 256) return error.OccupancyFloorFailed;

    const root = graphs.graph_qsa_kvstats_part_bf16.single;
    const p: graphs.KvStatsPartParams = .{
        .hkv = v.dims.hkv,
        .k_len = v.dims.k_len,
        .n_splits = v.dims.n_splits,
        .k_s1 = v.dims.k_s1,
        .k_s2 = v.dims.k_s2,
        .k_s3 = v.dims.k_s3,
        .v_s1 = v.dims.v_s1,
        .v_s2 = v.dims.v_s2,
        .v_s3 = v.dims.v_s3,
    };
    const grid = [3]u32{ v.dims.n_splits, v.dims.hkv * 2, 1 };
    const tg = [3]u32{ 32, 8, 1 };

    try enc.bindPipeline(v.ticket(), pso);
    try enc.setTensorReadOnly(spec.k, comptime bufSlot(root, "k"));
    try enc.setTensorReadOnly(spec.v, comptime bufSlot(root, "v"));
    try enc.setTensor(spec.part, comptime bufSlot(root, "part"));
    try enc.setValue(graphs.KvStatsPartParams, &p, comptime paramsSlot(root));
    try enc.launchThreadgroups(v.ticket(), grid, tg);
    return .{
        .graph_name = graphNameFromBundle(KVSTATS_PART_BUNDLE),
        .grid = grid,
        .tg = tg,
        .metrics = .{ .max_total_threads_per_threadgroup = pso.max_tg_threads, .thread_execution_width = pso.simd_width, .static_tg_memory_bytes = 8192 },
    };
}

pub const KvStatsMergeSpec = struct {
    /// `[2, hkv, n_splits, 256]` F32, row-contiguous.
    part: qs.Tensor,
    /// `[1, hkv, 256]` F32, row-contiguous, non-aliasing.
    k_mu: qs.Tensor,
    /// `[1, hkv, 256]` F32, row-contiguous, non-aliasing.
    vm: qs.Tensor,
    k_len: u32,
};

pub const KvStatsMergeArg = enum(u8) { part, k_mu, vm };
pub const KvStatsMergeDims = struct {
    hkv: u32,
    n_splits: u32,
};

fn validateKvStatsMergeDims(
    facts: *const op_contract.Facts(KvStatsMergeArg),
    k_len: u32,
) op_contract.Error!op_contract.Need(KvStatsMergeArg, KvStatsMergeDims) {
    if (k_len == 0) return error.InvalidShape;
    const pf = facts.get(.part) orelse return error.InvalidShape;
    const mf = facts.get(.k_mu) orelse return error.InvalidShape;
    const vf = facts.get(.vm) orelse return error.InvalidShape;

    if (pf.shape[0] != 2 or try op_contract.checkedPosDimU32(pf.shape[3]) != HEAD_DIM) return error.InvalidShape;
    const hkv = try op_contract.checkedPosDimU32(pf.shape[1]);
    if (hkv != 2) return error.InvalidShape;
    const n_splits = try op_contract.checkedPosDimU32(pf.shape[2]);
    if (n_splits != try planKvStatsSplits(k_len)) return error.InvalidShape;

    if (mf.shape[0] != 1 or try op_contract.checkedPosDimU32(mf.shape[1]) != hkv or
        try op_contract.checkedPosDimU32(mf.shape[2]) != HEAD_DIM) return error.InvalidShape;
    if (vf.shape[0] != 1 or try op_contract.checkedPosDimU32(vf.shape[1]) != hkv or
        try op_contract.checkedPosDimU32(vf.shape[2]) != HEAD_DIM) return error.InvalidShape;

    const part_elems = try op_contract.checkedMulU64(try op_contract.checkedMulU64(2 * hkv, n_splits), HEAD_DIM);
    const stat_elems = try op_contract.checkedMulU64(hkv, HEAD_DIM);
    return .{
        .dims = .{ .hkv = hkv, .n_splits = n_splits },
        .elems = .init(.{ .part = part_elems, .k_mu = stat_elems, .vm = stat_elems }),
    };
}

/// Fail-closed contract for `qsa_kvstats_merge_f32`.
/// Caller MUST issue `enc.memoryBarrierBuffers()` between `encodeKvStatsPart` and `encodeKvStatsMerge`.
pub const KVSTATS_MERGE_CONTRACT: op_contract.OpContract(KvStatsMergeArg, Route, u32, KvStatsMergeDims) = .{
    .args = .init(.{
        .part = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(4), .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .k_mu = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.exact(3), .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .vm = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.exact(3), .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
    }),
    .kernels = .init(.{ .metal = &.{fusion_gen.qsa_kvstats_merge_f32_metal_fn} }),
    .dims = validateKvStatsMergeDims,
};

pub const KVSTATS_MERGE_BUNDLE: qs.KernelBundle = .{
    .fn_name_z = fusion_gen.qsa_kvstats_merge_f32_metal_fn,
    .msl_source = fusion_gen.qsa_kvstats_merge_f32_metal_msl,
    .math_mode = fusion_gen.qsa_kvstats_merge_f32_metal_math_mode,
};

/// Encodes `qsa_kvstats_merge_f32`. Caller MUST issue `enc.memoryBarrierBuffers()` after
/// `encodeKvStatsPart` before this call, and again before `encodeKvPrep256` (and before reusing
/// `k_mu`/`vm` to avoid WAR races).
pub fn encodeKvStatsMerge(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: KvStatsMergeSpec,
) DispatchError!DispatchResult {
    if (dev.vt.kind != .metal) return error.UnsupportedOperation;
    const facts: op_contract.Facts(KvStatsMergeArg) = .init(.{
        .part = spec.part.facts(),
        .k_mu = spec.k_mu.facts(),
        .vm = spec.vm.facts(),
    });
    const v = try op_contract.validate(&KVSTATS_MERGE_CONTRACT, .metal, &facts, spec.k_len);
    const pso = try cache.getOrCompileBundle(dev, KVSTATS_MERGE_BUNDLE);
    if (pso.simd_width != SIMD_WIDTH or pso.max_tg_threads < 256) return error.OccupancyFloorFailed;

    const root = graphs.graph_qsa_kvstats_merge_f32.single;
    const p: graphs.KvStatsMergeParams = .{
        .hkv = v.dims.hkv,
        .k_len = spec.k_len,
        .n_splits = v.dims.n_splits,
    };
    const grid = [3]u32{ 1, v.dims.hkv, 1 };
    const tg = [3]u32{ HEAD_DIM, 1, 1 };

    try enc.bindPipeline(v.ticket(), pso);
    try enc.setTensorReadOnly(spec.part, comptime bufSlot(root, "part"));
    try enc.setTensor(spec.k_mu, comptime bufSlot(root, "k_mu"));
    try enc.setTensor(spec.vm, comptime bufSlot(root, "vm"));
    try enc.setValue(graphs.KvStatsMergeParams, &p, comptime paramsSlot(root));
    try enc.launchThreadgroups(v.ticket(), grid, tg);
    return .{
        .graph_name = graphNameFromBundle(KVSTATS_MERGE_BUNDLE),
        .grid = grid,
        .tg = tg,
        .metrics = .{ .max_total_threads_per_threadgroup = pso.max_tg_threads, .thread_execution_width = pso.simd_width, .static_tg_memory_bytes = 0 },
    };
}

// ── 3. `QsaKvPrep256Core` (`BLK_KV=1` L257 & `BLK_KV=0` L761) ────────────────

pub const KvPrep256Spec = struct {
    k: qs.Tensor,
    v: qs.Tensor,
    k_mu: qs.Tensor,
    /// The largest `|v|` per column, from `encodeKvStatsMerge`: +0, positive, +Inf or NaN. The kernel does not floor a
    /// negative value or -0.
    vm: qs.Tensor,
    kq: qs.Tensor,
    ks: qs.Tensor,
    vq: qs.Tensor,
    blk_kv: bool = true,
};

pub const KvPrep256Arg = enum(u8) { k, v, k_mu, vm, kq, ks, vq };
pub const KvPrep256Dims = struct {
    hkv: u32,
    kv_len: u32,
    kv_len_pad: u32,
    k_s1: u32,
    k_s2: u32,
    k_s3: u32,
    v_s1: u32,
    v_s2: u32,
    v_s3: u32,
    mu_s1: u32,
    mu_s2: u32,
    vm_s1: u32,
    vm_s2: u32,
};

fn validateKvPrep256Dims(
    facts: *const op_contract.Facts(KvPrep256Arg),
    blk_kv: bool,
) op_contract.Error!op_contract.Need(KvPrep256Arg, KvPrep256Dims) {
    const kf = facts.get(.k) orelse return error.InvalidShape;
    const vf = facts.get(.v) orelse return error.InvalidShape;
    const mf = facts.get(.k_mu) orelse return error.InvalidShape;
    const vmf = facts.get(.vm) orelse return error.InvalidShape;
    const kqf = facts.get(.kq) orelse return error.InvalidShape;
    const ksf = facts.get(.ks) orelse return error.InvalidShape;
    const vqf = facts.get(.vq) orelse return error.InvalidShape;

    if (kf.shape[0] != 1 or vf.shape[0] != 1 or mf.shape[0] != 1 or vmf.shape[0] != 1) return error.InvalidShape;
    const hkv = try op_contract.checkedPosDimU32(kf.shape[1]);
    if (hkv != 2) return error.InvalidShape;
    const kv_len = try op_contract.checkedPosDimU32(kf.shape[2]);
    if (try op_contract.checkedPosDimU32(kf.shape[3]) != HEAD_DIM) return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(vf.shape[1]) != hkv or
        try op_contract.checkedPosDimU32(vf.shape[2]) != kv_len or
        try op_contract.checkedPosDimU32(vf.shape[3]) != HEAD_DIM) return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(mf.shape[1]) != hkv or
        try op_contract.checkedPosDimU32(mf.shape[2]) != HEAD_DIM) return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(vmf.shape[1]) != hkv or
        try op_contract.checkedPosDimU32(vmf.shape[2]) != HEAD_DIM) return error.InvalidShape;

    // Flat (`blk_kv=false`) requires `kv_len % 4 == 0` (`hkv * kv_len % 8 == 0`), matching the
    // compared L761 served domain without exercising the uncompared partial-TG early return.
    if (!blk_kv and (kv_len % 4) != 0) return error.InvalidShape;
    const kv_len_pad: u32 = if (blk_kv) ceilDiv(kv_len, 4) * 4 else kv_len;
    if (kqf.shape[0] != 1 or try op_contract.checkedPosDimU32(kqf.shape[1]) != hkv or
        try op_contract.checkedPosDimU32(kqf.shape[2]) != kv_len_pad or
        try op_contract.checkedPosDimU32(kqf.shape[3]) != HEAD_DIM) return error.InvalidShape;
    if (vqf.shape[0] != 1 or try op_contract.checkedPosDimU32(vqf.shape[1]) != hkv or
        try op_contract.checkedPosDimU32(vqf.shape[2]) != kv_len_pad or
        try op_contract.checkedPosDimU32(vqf.shape[3]) != HEAD_DIM) return error.InvalidShape;
    const ks_rows = std.math.mul(u32, hkv, kv_len_pad) catch return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(ksf.shape[0]) != ks_rows) return error.InvalidShape;

    const k_s1 = try checkedStrideU32(kf.strides[1]);
    const k_s2 = try checkedStrideU32(kf.strides[2]);
    const k_s3 = try checkedStrideU32(kf.strides[3]);
    const v_s1 = try checkedStrideU32(vf.strides[1]);
    const v_s2 = try checkedStrideU32(vf.strides[2]);
    const v_s3 = try checkedStrideU32(vf.strides[3]);
    const min_head_stride = std.math.mul(u32, kv_len, HEAD_DIM) catch return error.InvalidShape;
    // Narrowed to contiguous head-dim & capacity-strided KV cache views (`s3 == 1, s2 == 256, s1 >= kv_len*256`, 16B aligned).
    if (k_s3 != 1 or k_s2 != HEAD_DIM or k_s1 < min_head_stride or
        v_s3 != 1 or v_s2 != HEAD_DIM or v_s1 < min_head_stride)
    {
        return error.InvalidShape;
    }
    if (!op_contract.isByteOffsetAligned(kf, 16) or !op_contract.isByteOffsetAligned(vf, 16)) {
        return error.InvalidShape;
    }

    // 8-byte `uint2` stores on `kq` and `vq` require 8-byte base alignment.
    if (!op_contract.isByteOffsetAligned(kqf, 8) or !op_contract.isByteOffsetAligned(vqf, 8)) {
        return error.InvalidShape;
    }

    const kv_elems = try op_contract.checkedMulU64(try op_contract.checkedMulU64(hkv, kv_len), HEAD_DIM);
    const kv_pad_elems = try op_contract.checkedMulU64(ks_rows, HEAD_DIM);
    const stat_elems = try op_contract.checkedMulU64(hkv, HEAD_DIM);
    return .{
        .dims = .{
            .hkv = hkv,
            .kv_len = kv_len,
            .kv_len_pad = kv_len_pad,
            .k_s1 = k_s1,
            .k_s2 = k_s2,
            .k_s3 = k_s3,
            .v_s1 = v_s1,
            .v_s2 = v_s2,
            .v_s3 = v_s3,
            .mu_s1 = try checkedStrideU32(mf.strides[1]),
            .mu_s2 = try checkedStrideU32(mf.strides[2]),
            .vm_s1 = try checkedStrideU32(vmf.strides[1]),
            .vm_s2 = try checkedStrideU32(vmf.strides[2]),
        },
        .elems = .init(.{
            .k = kv_elems,
            .v = kv_elems,
            .k_mu = stat_elems,
            .vm = stat_elems,
            .kq = kv_pad_elems,
            .ks = ks_rows,
            .vq = kv_pad_elems,
        }),
    };
}

/// Fail-closed contract for `qsa_kvprep_256_{blk,flat}_bf16`.
/// Caller MUST issue `enc.memoryBarrierBuffers()` after `k`/`v` writes and `encodeKvStatsMerge`
/// before calling `encodeKvPrep256`.
pub const KVPREP_256_CONTRACT: op_contract.OpContract(KvPrep256Arg, Route, bool, KvPrep256Dims) = .{
    .args = .init(.{
        .k = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(4), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .strided }), .extent = .at_least, .in_place_with = null },
        .v = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(4), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .strided }), .extent = .at_least, .in_place_with = null },
        .k_mu = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(3), .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .vm = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(3), .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .kq = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.exact(4), .dtypes = op_contract.DTypeSet.only(.int8), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .ks = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.exact(1), .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .vq = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.exact(4), .dtypes = op_contract.DTypeSet.only(.int8), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
    }),
    .kernels = .init(.{ .metal = &.{
        fusion_gen.qsa_kvprep_256_blk_bf16_metal_fn,
        fusion_gen.qsa_kvprep_256_flat_bf16_metal_fn,
    } }),
    .dims = validateKvPrep256Dims,
};

pub const KVPREP_256_BLK_BUNDLE: qs.KernelBundle = .{
    .fn_name_z = fusion_gen.qsa_kvprep_256_blk_bf16_metal_fn,
    .msl_source = fusion_gen.qsa_kvprep_256_blk_bf16_metal_msl,
    .math_mode = fusion_gen.qsa_kvprep_256_blk_bf16_metal_math_mode,
};

pub const KVPREP_256_FLAT_BUNDLE: qs.KernelBundle = .{
    .fn_name_z = fusion_gen.qsa_kvprep_256_flat_bf16_metal_fn,
    .msl_source = fusion_gen.qsa_kvprep_256_flat_bf16_metal_msl,
    .math_mode = fusion_gen.qsa_kvprep_256_flat_bf16_metal_math_mode,
};

/// Encodes `qsa_kvprep_256_{blk,flat}_bf16`. Caller MUST issue `enc.memoryBarrierBuffers()` after
/// `k`/`v` writes and `encodeKvStatsMerge` before this call, and before `encodePrefillNaxI8Paired`
/// (and before overwriting `kq`/`ks`/`vq` in a later layer to avoid WAR races).
pub fn encodeKvPrep256(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: KvPrep256Spec,
) DispatchError!DispatchResult {
    comptime {
        const r_blk = graphs.graph_qsa_kvprep_256_blk_bf16.single;
        const r_flat = graphs.graph_qsa_kvprep_256_flat_bf16.single;
        for ([_][]const u8{ "k", "v", "k_mu", "vm", "kq", "ks", "vq" }) |nm| {
            if (bufSlot(r_blk, nm) != bufSlot(r_flat, nm)) @compileError("kvprep ABI mismatch on " ++ nm);
        }
        if (paramsSlot(r_blk) != paramsSlot(r_flat)) @compileError("kvprep params slot mismatch");
    }
    if (dev.vt.kind != .metal) return error.UnsupportedOperation;
    const facts: op_contract.Facts(KvPrep256Arg) = .init(.{
        .k = spec.k.facts(),
        .v = spec.v.facts(),
        .k_mu = spec.k_mu.facts(),
        .vm = spec.vm.facts(),
        .kq = spec.kq.facts(),
        .ks = spec.ks.facts(),
        .vq = spec.vq.facts(),
    });
    const v = try op_contract.validate(&KVPREP_256_CONTRACT, .metal, &facts, spec.blk_kv);
    const bundle = if (spec.blk_kv) KVPREP_256_BLK_BUNDLE else KVPREP_256_FLAT_BUNDLE;
    const pso = try cache.getOrCompileBundle(dev, bundle);
    if (pso.simd_width != SIMD_WIDTH or pso.max_tg_threads < 256) return error.OccupancyFloorFailed;

    const root = graphs.graph_qsa_kvprep_256_blk_bf16.single;
    const p: graphs.KvPrep256Params = .{
        .hkv = v.dims.hkv,
        .kv_len = v.dims.kv_len,
        .k_s1 = v.dims.k_s1,
        .k_s2 = v.dims.k_s2,
        .k_s3 = v.dims.k_s3,
        .v_s1 = v.dims.v_s1,
        .v_s2 = v.dims.v_s2,
        .v_s3 = v.dims.v_s3,
        .mu_s1 = v.dims.mu_s1,
        .mu_s2 = v.dims.mu_s2,
        .vm_s1 = v.dims.vm_s1,
        .vm_s2 = v.dims.vm_s2,
    };
    const grid = [3]u32{ ceilDiv(v.dims.hkv * v.dims.kv_len_pad, 8), 1, 1 };
    const tg = [3]u32{ 256, 1, 1 };

    try enc.bindPipeline(v.ticket(), pso);
    try enc.setTensorReadOnly(spec.k, comptime bufSlot(root, "k"));
    try enc.setTensorReadOnly(spec.v, comptime bufSlot(root, "v"));
    try enc.setTensorReadOnly(spec.k_mu, comptime bufSlot(root, "k_mu"));
    try enc.setTensorReadOnly(spec.vm, comptime bufSlot(root, "vm"));
    try enc.setTensor(spec.kq, comptime bufSlot(root, "kq"));
    try enc.setTensor(spec.ks, comptime bufSlot(root, "ks"));
    try enc.setTensor(spec.vq, comptime bufSlot(root, "vq"));
    try enc.setValue(graphs.KvPrep256Params, &p, comptime paramsSlot(root));
    try enc.launchThreadgroups(v.ticket(), grid, tg);
    return .{
        .graph_name = graphNameFromBundle(bundle),
        .grid = grid,
        .tg = tg,
        .metrics = .{ .max_total_threads_per_threadgroup = pso.max_tg_threads, .thread_execution_width = pso.simd_width, .static_tg_memory_bytes = 0 },
    };
}

pub fn makeFakeFacts(shape: []const usize, dtype: op_contract.DType, buf_id: usize) op_contract.ArgFacts {
    var sh: [op_contract.MAX_DIMS]i32 = @splat(0);
    var st: [op_contract.MAX_DIMS]i64 = @splat(0);
    var stride: i64 = 1;
    var i: usize = shape.len;
    while (i > 0) {
        i -= 1;
        sh[i] = @intCast(shape[i]);
        st[i] = stride;
        stride *= @as(i64, @intCast(shape[i]));
    }
    return .{
        .dtype = dtype,
        .ndim = @intCast(shape.len),
        .shape = sh,
        .strides = st,
        .buffer_id = buf_id,
        .byte_offset = 0,
    };
}

test "qsa/prep: comptime ABI slots and fail-closed contracts" {
    const r_idx = graphs.graph_qsa_prep_idx_q_bf16.single;
    try std.testing.expectEqual(@as(u32, 0), comptime bufSlot(r_idx, "qk"));
    try std.testing.expectEqual(@as(u32, 1), comptime bufSlot(r_idx, "q_norm"));
    try std.testing.expectEqual(@as(u32, 2), comptime bufSlot(r_idx, "pos"));
    try std.testing.expectEqual(@as(u32, 3), comptime bufSlot(r_idx, "out"));
    try std.testing.expectEqual(@as(u32, 4), comptime paramsSlot(r_idx));

    try std.testing.expectEqual(@as(u32, 1), try planKvStatsSplits(64));
    try std.testing.expectEqual(@as(u32, 1), try planKvStatsSplits(256));
    try std.testing.expectEqual(@as(u32, 64), try planKvStatsSplits(17724));
    try std.testing.expectError(error.InvalidShape, planKvStatsSplits(0));

    // KvPrep256 blk_kv=true pads kv_len=17725 -> 17728; refuses unpadded or misaligned kq.
    const f_ok: op_contract.Facts(KvPrep256Arg) = .init(.{
        .k = makeFakeFacts(&.{ 1, 2, 65, 256 }, .bfloat16, 1),
        .v = makeFakeFacts(&.{ 1, 2, 65, 256 }, .bfloat16, 2),
        .k_mu = makeFakeFacts(&.{ 1, 2, 256 }, .float32, 3),
        .vm = makeFakeFacts(&.{ 1, 2, 256 }, .float32, 4),
        .kq = makeFakeFacts(&.{ 1, 2, 68, 256 }, .int8, 5),
        .ks = makeFakeFacts(&.{2 * 68}, .float32, 6),
        .vq = makeFakeFacts(&.{ 1, 2, 68, 256 }, .int8, 7),
    });
    const v = try op_contract.validate(&KVPREP_256_CONTRACT, .metal, &f_ok, true);
    try std.testing.expectEqual(@as(u32, 68), v.dims.kv_len_pad);

    // Flat (`blk_kv=false`) accepts kv_len multiple of 4 (64) and refuses non-multiples (65).
    const f_flat_ok: op_contract.Facts(KvPrep256Arg) = .init(.{
        .k = makeFakeFacts(&.{ 1, 2, 64, 256 }, .bfloat16, 1),
        .v = makeFakeFacts(&.{ 1, 2, 64, 256 }, .bfloat16, 2),
        .k_mu = makeFakeFacts(&.{ 1, 2, 256 }, .float32, 3),
        .vm = makeFakeFacts(&.{ 1, 2, 256 }, .float32, 4),
        .kq = makeFakeFacts(&.{ 1, 2, 64, 256 }, .int8, 5),
        .ks = makeFakeFacts(&.{2 * 64}, .float32, 6),
        .vq = makeFakeFacts(&.{ 1, 2, 64, 256 }, .int8, 7),
    });
    _ = try op_contract.validate(&KVPREP_256_CONTRACT, .metal, &f_flat_ok, false);
    const f_flat_odd: op_contract.Facts(KvPrep256Arg) = .init(.{
        .k = makeFakeFacts(&.{ 1, 2, 65, 256 }, .bfloat16, 1),
        .v = makeFakeFacts(&.{ 1, 2, 65, 256 }, .bfloat16, 2),
        .k_mu = makeFakeFacts(&.{ 1, 2, 256 }, .float32, 3),
        .vm = makeFakeFacts(&.{ 1, 2, 256 }, .float32, 4),
        .kq = makeFakeFacts(&.{ 1, 2, 65, 256 }, .int8, 5),
        .ks = makeFakeFacts(&.{2 * 65}, .float32, 6),
        .vq = makeFakeFacts(&.{ 1, 2, 65, 256 }, .int8, 7),
    });
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&KVPREP_256_CONTRACT, .metal, &f_flat_odd, false));

    var bad_align = f_ok;
    var kq_bad = makeFakeFacts(&.{ 1, 2, 68, 256 }, .int8, 5);
    kq_bad.byte_offset = 4;
    bad_align.set(.kq, kq_bad);
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&KVPREP_256_CONTRACT, .metal, &bad_align, true));

    // Narrowed domain refusals: rope_dims!=64 / use_offset=false, mismatched n_splits, hkv!=2.
    const f_idx: op_contract.Facts(PrepIdxQArg) = .init(.{
        .qk = makeFakeFacts(&.{ 1, 3, 640 }, .bfloat16, 1),
        .q_norm = makeFakeFacts(&.{128}, .bfloat16, 2),
        .pos = makeFakeFacts(&.{1}, .int32, 3),
        .out = makeFakeFacts(&.{ 1, 4, 3, 128 }, .bfloat16, 4),
    });
    _ = try op_contract.validate(&PREP_IDX_Q_CONTRACT, .metal, &f_idx, .{ .rope_dims = 64, .use_offset = true });
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&PREP_IDX_Q_CONTRACT, .metal, &f_idx, .{ .rope_dims = 0, .use_offset = true }));
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&PREP_IDX_Q_CONTRACT, .metal, &f_idx, .{ .rope_dims = 64, .use_offset = false }));

    const f_part_bad_sp: op_contract.Facts(KvStatsPartArg) = .init(.{
        .k = makeFakeFacts(&.{ 1, 2, 65, 256 }, .bfloat16, 1),
        .v = makeFakeFacts(&.{ 1, 2, 65, 256 }, .bfloat16, 2),
        .part = makeFakeFacts(&.{ 2, 2, 2, 256 }, .float32, 3), // planKvStatsSplits(65) == 1
    });
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&KVSTATS_PART_CONTRACT, .metal, &f_part_bad_sp, {}));

    // PrepIdxQAngles ABI slots & contract positive/negative checks.
    const r_idx_ang = graphs.graph_qsa_prep_idx_q_angles_bf16.single;
    try std.testing.expectEqual(@as(u32, 0), comptime bufSlot(r_idx_ang, "qk"));
    try std.testing.expectEqual(@as(u32, 1), comptime bufSlot(r_idx_ang, "q_norm"));
    try std.testing.expectEqual(@as(u32, 2), comptime bufSlot(r_idx_ang, "angles"));
    try std.testing.expectEqual(@as(u32, 3), comptime bufSlot(r_idx_ang, "out"));
    try std.testing.expectEqual(@as(u32, 4), comptime paramsSlot(r_idx_ang));

    const f_idx_ang: op_contract.Facts(PrepIdxQAnglesArg) = .init(.{
        .qk = makeFakeFacts(&.{ 1, 64, 640 }, .bfloat16, 1),
        .q_norm = makeFakeFacts(&.{128}, .bfloat16, 2),
        .angles = makeFakeFacts(&.{ 64, 64 }, .float32, 3),
        .out = makeFakeFacts(&.{ 1, 4, 64, 128 }, .bfloat16, 4),
    });
    const via = try op_contract.validate(&PREP_IDX_Q_ANGLES_CONTRACT, .metal, &f_idx_ang, {});
    try std.testing.expectEqual(@as(u32, 64), via.dims.n_q);
    try std.testing.expectEqual(@as(u32, 640), via.dims.qk_s1);

    var f_idx_ang_3d = f_idx_ang;
    f_idx_ang_3d.set(.angles, makeFakeFacts(&.{ 1, 64, 64 }, .float32, 3));
    _ = try op_contract.validate(&PREP_IDX_Q_ANGLES_CONTRACT, .metal, &f_idx_ang_3d, {});

    var bad_ang_rows = f_idx_ang;
    bad_ang_rows.set(.angles, makeFakeFacts(&.{ 63, 64 }, .float32, 3));
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&PREP_IDX_Q_ANGLES_CONTRACT, .metal, &bad_ang_rows, {}));
    var bad_ang_align = f_idx_ang;
    var af = bad_ang_align.get(.angles).?;
    af.byte_offset = 2;
    bad_ang_align.set(.angles, af);
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&PREP_IDX_Q_ANGLES_CONTRACT, .metal, &bad_ang_align, {}));
    var bad_ang_dt = f_idx_ang;
    bad_ang_dt.set(.angles, makeFakeFacts(&.{ 64, 64 }, .bfloat16, 3));
    try std.testing.expectError(error.InvalidDType, op_contract.validate(&PREP_IDX_Q_ANGLES_CONTRACT, .metal, &bad_ang_dt, {}));
    var alias_out = f_idx_ang;
    alias_out.set(.out, makeFakeFacts(&.{ 1, 4, 64, 128 }, .bfloat16, 1));
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&PREP_IDX_Q_ANGLES_CONTRACT, .metal, &alias_out, {}));
}
