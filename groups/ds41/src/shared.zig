// SPDX-License-Identifier: Apache-2.0
//! Precision-independent DeepSeek-V4.1 typed runtime dispatch (`turbonax-ds41/shared`):
//! - `encodeSinkhornHc4`: 4x4 doubly-stochastic Sinkhorn-Knopp HC routing + 4-stream mix
//! - `encodeEngramLookupGate`: hashed n-gram embedding gather + sigmoid-gated residual fusion
//! - `encodeDsaIndexScore`: DeepSeek Sparse Attention weighted ReLU index projection scorer
//! - `encodeDsaIndexTopK`: deterministic 4-pass 8-bit MSB radix top-K selector
//!
//! All dispatches are CBC `op_contract` validated with zero defaults and zero hidden GPU allocations.

const std = @import("std");
const qs = @import("quicksilver");
const fusion = @import("quickgroup_fusion");
const fusion_gen = @import("turbonax_fusion_generated");
const graphs = @import("graphs.zig");

const op_contract = qs.op_contract;

pub const SIMD_WIDTH: u32 = 32;
pub const MAX_STATIC_TG_SRAM_BYTES: u32 = 16384;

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
    grid: [3]u32,
    tg: [3]u32,
    metrics: PsoMetrics,
};

pub const Route = enum(u8) { metal = 0 };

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

pub fn compileAndValidate(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    bundle: qs.KernelBundle,
    required_tg_threads: u32,
) DispatchError!struct { pso: qs.Pipeline, metrics: PsoMetrics } {
    if (dev.vt.kind != .metal) return error.UnsupportedOperation;
    const pso = try cache.getOrCompileBundle(dev, bundle);
    const metrics: PsoMetrics = .{
        .max_total_threads_per_threadgroup = pso.max_tg_threads,
        .thread_execution_width = pso.simd_width,
        .static_tg_memory_bytes = 0,
    };
    if (metrics.thread_execution_width != SIMD_WIDTH) return error.OccupancyFloorFailed;
    if (metrics.max_total_threads_per_threadgroup < required_tg_threads) return error.OccupancyFloorFailed;
    if (metrics.static_tg_memory_bytes > MAX_STATIC_TG_SRAM_BYTES) return error.ThreadgroupSramExceeded;
    return .{ .pso = pso, .metrics = metrics };
}

// ── 1. Sinkhorn-Knopp 4x4 HC Routing + 4-Stream Mix ──────────────────────────

pub const SinkhornHc4Spec = struct {
    z_in: qs.Tensor,
    x_in: qs.Tensor,
    y_branch: qs.Tensor,
    pre_out: qs.Tensor,
    post_out: qs.Tensor,
    comb_out: qs.Tensor,
    x_out: qs.Tensor,
    iters: u32,
    eps: f32,
};

pub const SinkhornArg = enum(u8) { z_in, x_in, y_branch, pre_out, post_out, comb_out, x_out };
const SinkhornScalars = struct { iters: u32, eps: f32 };
const SinkhornDims = struct { l: u32, d: u32 };

fn validateSinkhornDims(facts: *const op_contract.Facts(SinkhornArg), sc: SinkhornScalars) op_contract.Error!op_contract.Need(SinkhornArg, SinkhornDims) {
    if (sc.iters == 0 or !std.math.isFinite(sc.eps) or sc.eps <= 0.0) return error.InvalidShape;
    const zf = facts.get(.z_in) orelse return error.InvalidShape;
    const xf = facts.get(.x_in) orelse return error.InvalidShape;
    const yf = facts.get(.y_branch) orelse return error.InvalidShape;
    const pref = facts.get(.pre_out) orelse return error.InvalidShape;
    const postf = facts.get(.post_out) orelse return error.InvalidShape;
    const combf = facts.get(.comb_out) orelse return error.InvalidShape;
    const xof = facts.get(.x_out) orelse return error.InvalidShape;

    const l = try op_contract.checkedPosDimU32(xf.shape[0]);
    const hc = try op_contract.checkedPosDimU32(xf.shape[1]);
    const d = try op_contract.checkedPosDimU32(xf.shape[2]);
    if (hc != 4) return error.InvalidShape;

    const z1 = try op_contract.checkedPosDimU32(zf.shape[1]);
    if (zf.shape[0] != xf.shape[0] or z1 != 24) return error.InvalidShape;
    if (yf.shape[0] != xf.shape[0] or yf.shape[1] != xf.shape[2]) return error.InvalidShape;
    const pre1 = try op_contract.checkedPosDimU32(pref.shape[1]);
    const post1 = try op_contract.checkedPosDimU32(postf.shape[1]);
    const comb1 = try op_contract.checkedPosDimU32(combf.shape[1]);
    const comb2 = try op_contract.checkedPosDimU32(combf.shape[2]);
    if (pref.shape[0] != xf.shape[0] or pre1 != 4) return error.InvalidShape;
    if (postf.shape[0] != xf.shape[0] or post1 != 4) return error.InvalidShape;
    if (combf.shape[0] != xf.shape[0] or comb1 != 4 or comb2 != 4) return error.InvalidShape;
    if (xof.shape[0] != xf.shape[0] or xof.shape[1] != xf.shape[1] or xof.shape[2] != xf.shape[2]) return error.InvalidShape;

    const ld = try op_contract.checkedMulU64(l, d);
    const l4d = try op_contract.checkedMulU64(4, ld);
    return .{
        .dims = .{ .l = l, .d = d },
        .elems = .init(.{
            .z_in = try op_contract.checkedMulU64(l, 24),
            .x_in = l4d,
            .y_branch = ld,
            .pre_out = try op_contract.checkedMulU64(l, 4),
            .post_out = try op_contract.checkedMulU64(l, 4),
            .comb_out = try op_contract.checkedMulU64(l, 16),
            .x_out = l4d,
        }),
    };
}

const SINKHORN_CONTRACT: op_contract.OpContract(SinkhornArg, Route, SinkhornScalars, SinkhornDims) = .{
    .args = .init(.{
        .z_in = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .x_in = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(3), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .y_branch = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .pre_out = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .post_out = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .comb_out = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.exact(3), .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .x_out = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.exact(3), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
    }),
    .kernels = .init(.{ .metal = &.{fusion_gen.ds41_sinkhorn_hc4_metal_fn} }),
    .dims = validateSinkhornDims,
};

pub fn encodeSinkhornHc4(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: SinkhornHc4Spec,
) DispatchError!DispatchResult {
    const root = graphs.graph_ds41_sinkhorn_hc4.single;
    const facts: op_contract.Facts(SinkhornArg) = .init(.{
        .z_in = spec.z_in.facts(),
        .x_in = spec.x_in.facts(),
        .y_branch = spec.y_branch.facts(),
        .pre_out = spec.pre_out.facts(),
        .post_out = spec.post_out.facts(),
        .comb_out = spec.comb_out.facts(),
        .x_out = spec.x_out.facts(),
    });
    const v = try op_contract.validate(&SINKHORN_CONTRACT, .metal, &facts, .{ .iters = spec.iters, .eps = spec.eps });
    const bundle: qs.KernelBundle = .{
        .fn_name_z = fusion_gen.ds41_sinkhorn_hc4_metal_fn,
        .msl_source = fusion_gen.ds41_sinkhorn_hc4_metal_msl,
        .math_mode = fusion_gen.ds41_sinkhorn_hc4_metal_math_mode,
    };
    const compiled = try compileAndValidate(dev, cache, bundle, 128);
    const p: graphs.SinkhornHc4Params = .{
        .l_rows = v.dims.l,
        .d_dim = v.dims.d,
        .iters = spec.iters,
        .eps = spec.eps,
    };
    const grid: [3]u32 = .{ v.dims.l, 1, 1 };
    const tg: [3]u32 = .{ 128, 1, 1 };

    try enc.bindPipeline(v.ticket(), compiled.pso);
    try enc.setTensorReadOnly(spec.z_in, comptime bufSlot(root, "z_in"));
    try enc.setTensorReadOnly(spec.y_branch, comptime bufSlot(root, "y_branch"));
    try enc.setTensorReadOnly(spec.x_in, comptime bufSlot(root, "x_in"));
    try enc.setTensor(spec.pre_out, comptime bufSlot(root, "pre_out"));
    try enc.setTensor(spec.post_out, comptime bufSlot(root, "post_out"));
    try enc.setTensor(spec.comb_out, comptime bufSlot(root, "comb_out"));
    try enc.setTensor(spec.x_out, comptime bufSlot(root, "x_out"));
    try enc.setValue(graphs.SinkhornHc4Params, &p, comptime paramsSlot(root));
    try enc.launchThreadgroups(v.ticket(), grid, tg);
    return .{ .grid = grid, .tg = tg, .metrics = compiled.metrics };
}

// ── 2. Engram Hashed N-Gram Lookup + Sigmoid-Gated Residual Fusion ───────────

pub const EngramLookupGateSpec = struct {
    table_in: qs.Tensor,
    row_ids: qs.Tensor,
    x_in: qs.Tensor,
    k_in: qs.Tensor,
    qk_w: qs.Tensor,
    out: qs.Tensor,
    eps: f32,
};

pub const EngramArg = enum(u8) { table_in, row_ids, x_in, k_in, qk_w, out };
const EngramDims = struct { l: u32, hc: u32, d: u32, n_slots: u32, table_rows: u32 };

fn validateEngramDims(facts: *const op_contract.Facts(EngramArg), eps: f32) op_contract.Error!op_contract.Need(EngramArg, EngramDims) {
    if (!std.math.isFinite(eps) or eps <= 0.0) return error.InvalidShape;
    const tf = facts.get(.table_in) orelse return error.InvalidShape;
    const idf = facts.get(.row_ids) orelse return error.InvalidShape;
    const xf = facts.get(.x_in) orelse return error.InvalidShape;
    const kf = facts.get(.k_in) orelse return error.InvalidShape;
    const qkf = facts.get(.qk_w) orelse return error.InvalidShape;
    const of = facts.get(.out) orelse return error.InvalidShape;

    const table_rows = try op_contract.checkedPosDimU32(tf.shape[0]);
    const l = try op_contract.checkedPosDimU32(xf.shape[0]);
    const hc = try op_contract.checkedPosDimU32(xf.shape[1]);
    const d = try op_contract.checkedPosDimU32(xf.shape[2]);
    const n_slots = try op_contract.checkedPosDimU32(idf.shape[1]);

    if (tf.shape[1] != xf.shape[2]) return error.InvalidShape;
    if (idf.shape[0] != xf.shape[0]) return error.InvalidShape;
    if (kf.shape[0] != xf.shape[0] or kf.shape[1] != xf.shape[1] or kf.shape[2] != xf.shape[2]) return error.InvalidShape;
    if (qkf.shape[0] != xf.shape[1] or qkf.shape[1] != xf.shape[2]) return error.InvalidShape;
    if (of.shape[0] != xf.shape[0] or of.shape[1] != xf.shape[1] or of.shape[2] != xf.shape[2]) return error.InvalidShape;

    const x_elems = try op_contract.checkedMulU64(try op_contract.checkedMulU64(l, hc), d);
    return .{
        .dims = .{ .l = l, .hc = hc, .d = d, .n_slots = n_slots, .table_rows = table_rows },
        .elems = .init(.{
            .table_in = try op_contract.checkedMulU64(table_rows, d),
            .row_ids = try op_contract.checkedMulU64(l, n_slots),
            .x_in = x_elems,
            .k_in = x_elems,
            .qk_w = try op_contract.checkedMulU64(hc, d),
            .out = x_elems,
        }),
    };
}

const ENGRAM_CONTRACT: op_contract.OpContract(EngramArg, Route, f32, EngramDims) = .{
    .args = .init(.{
        .table_in = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .row_ids = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.uint32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .x_in = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(3), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .k_in = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(3), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .qk_w = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .out = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.exact(3), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
    }),
    .kernels = .init(.{ .metal = &.{fusion_gen.ds41_engram_lookup_gate_metal_fn} }),
    .dims = validateEngramDims,
};

pub fn encodeEngramLookupGate(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: EngramLookupGateSpec,
) DispatchError!DispatchResult {
    const root = graphs.graph_ds41_engram_lookup_gate.single;
    const facts: op_contract.Facts(EngramArg) = .init(.{
        .table_in = spec.table_in.facts(),
        .row_ids = spec.row_ids.facts(),
        .x_in = spec.x_in.facts(),
        .k_in = spec.k_in.facts(),
        .qk_w = spec.qk_w.facts(),
        .out = spec.out.facts(),
    });
    const v = try op_contract.validate(&ENGRAM_CONTRACT, .metal, &facts, spec.eps);
    const bundle: qs.KernelBundle = .{
        .fn_name_z = fusion_gen.ds41_engram_lookup_gate_metal_fn,
        .msl_source = fusion_gen.ds41_engram_lookup_gate_metal_msl,
        .math_mode = fusion_gen.ds41_engram_lookup_gate_metal_math_mode,
    };
    const compiled = try compileAndValidate(dev, cache, bundle, 256);
    const p: graphs.EngramLookupGateParams = .{
        .l_rows = v.dims.l,
        .hc = v.dims.hc,
        .d_dim = v.dims.d,
        .n_slots = v.dims.n_slots,
        .table_rows = v.dims.table_rows,
        .eps = spec.eps,
    };
    const grid: [3]u32 = .{ v.dims.hc, v.dims.l, 1 };
    const tg: [3]u32 = .{ 256, 1, 1 };

    try enc.bindPipeline(v.ticket(), compiled.pso);
    try enc.setTensorReadOnly(spec.table_in, comptime bufSlot(root, "table_in"));
    try enc.setTensorReadOnly(spec.row_ids, comptime bufSlot(root, "row_ids"));
    try enc.setTensorReadOnly(spec.k_in, comptime bufSlot(root, "k_in"));
    try enc.setTensorReadOnly(spec.qk_w, comptime bufSlot(root, "qk_w"));
    try enc.setTensorReadOnly(spec.x_in, comptime bufSlot(root, "x_in"));
    try enc.setTensor(spec.out, comptime bufSlot(root, "out"));
    try enc.setValue(graphs.EngramLookupGateParams, &p, comptime paramsSlot(root));
    try enc.launchThreadgroups(v.ticket(), grid, tg);
    return .{ .grid = grid, .tg = tg, .metrics = compiled.metrics };
}

// ── 3. DSA Index Projection Scorer ───────────────────────────────────────────

pub const DsaIndexScoreSpec = struct {
    q_idx: qs.Tensor,
    k_idx: qs.Tensor,
    w_head: qs.Tensor,
    scores: qs.Tensor,
    p0: u32,
    ratio: u32,
    key0: u32,
    wscale: f32,
};

pub const DsaScoreArg = enum(u8) { q_idx, k_idx, w_head, scores };
const DsaScoreDims = struct { l: u32, nb: u32, ih: u32, ihd: u32 };

fn validateDsaScoreDims(facts: *const op_contract.Facts(DsaScoreArg), wscale: f32) op_contract.Error!op_contract.Need(DsaScoreArg, DsaScoreDims) {
    if (!std.math.isFinite(wscale)) return error.InvalidShape;
    const qf = facts.get(.q_idx) orelse return error.InvalidShape;
    const kf = facts.get(.k_idx) orelse return error.InvalidShape;
    const wf = facts.get(.w_head) orelse return error.InvalidShape;
    const sf = facts.get(.scores) orelse return error.InvalidShape;

    const l = try op_contract.checkedPosDimU32(qf.shape[0]);
    const ih = try op_contract.checkedPosDimU32(qf.shape[1]);
    const ihd = try op_contract.checkedPosDimU32(qf.shape[2]);
    const nb = try op_contract.checkedPosDimU32(kf.shape[0]);

    if (kf.shape[1] != qf.shape[2]) return error.InvalidShape;
    if (wf.shape[0] != qf.shape[0] or wf.shape[1] != qf.shape[1]) return error.InvalidShape;
    if (sf.shape[0] != qf.shape[0] or sf.shape[1] != kf.shape[0]) return error.InvalidShape;

    return .{
        .dims = .{ .l = l, .nb = nb, .ih = ih, .ihd = ihd },
        .elems = .init(.{
            .q_idx = try op_contract.checkedMulU64(try op_contract.checkedMulU64(l, ih), ihd),
            .k_idx = try op_contract.checkedMulU64(nb, ihd),
            .w_head = try op_contract.checkedMulU64(l, ih),
            .scores = try op_contract.checkedMulU64(l, nb),
        }),
    };
}

const DSA_SCORE_CONTRACT: op_contract.OpContract(DsaScoreArg, Route, f32, DsaScoreDims) = .{
    .args = .init(.{
        .q_idx = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(3), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .k_idx = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .w_head = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .scores = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
    }),
    .kernels = .init(.{ .metal = &.{fusion_gen.ds41_dsa_index_score_metal_fn} }),
    .dims = validateDsaScoreDims,
};

pub fn encodeDsaIndexScore(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: DsaIndexScoreSpec,
) DispatchError!DispatchResult {
    const root = graphs.graph_ds41_dsa_index_score.single;
    const facts: op_contract.Facts(DsaScoreArg) = .init(.{
        .q_idx = spec.q_idx.facts(),
        .k_idx = spec.k_idx.facts(),
        .w_head = spec.w_head.facts(),
        .scores = spec.scores.facts(),
    });
    const v = try op_contract.validate(&DSA_SCORE_CONTRACT, .metal, &facts, spec.wscale);
    const bundle: qs.KernelBundle = .{
        .fn_name_z = fusion_gen.ds41_dsa_index_score_metal_fn,
        .msl_source = fusion_gen.ds41_dsa_index_score_metal_msl,
        .math_mode = fusion_gen.ds41_dsa_index_score_metal_math_mode,
    };
    const compiled = try compileAndValidate(dev, cache, bundle, 128);
    const p: graphs.DsaIndexScoreParams = .{
        .l_rows = v.dims.l,
        .nb = v.dims.nb,
        .ih = v.dims.ih,
        .ihd = v.dims.ihd,
        .p0 = spec.p0,
        .ratio = spec.ratio,
        .key0 = spec.key0,
        .wscale = spec.wscale,
    };
    const grid: [3]u32 = .{ ceilDiv(v.dims.nb, 4), v.dims.l, 1 };
    const tg: [3]u32 = .{ 128, 1, 1 };

    try enc.bindPipeline(v.ticket(), compiled.pso);
    try enc.setTensorReadOnly(spec.k_idx, comptime bufSlot(root, "k_idx"));
    try enc.setTensorReadOnly(spec.w_head, comptime bufSlot(root, "w_head"));
    try enc.setTensorReadOnly(spec.q_idx, comptime bufSlot(root, "q_idx"));
    try enc.setTensor(spec.scores, comptime bufSlot(root, "scores"));
    try enc.setValue(graphs.DsaIndexScoreParams, &p, comptime paramsSlot(root));
    try enc.launchThreadgroups(v.ticket(), grid, tg);
    return .{ .grid = grid, .tg = tg, .metrics = compiled.metrics };
}

// ── 4. DSA Deterministic Top-K Selector ──────────────────────────────────────

pub const DsaIndexTopKSpec = struct {
    scores: qs.Tensor,
    topk_ids: qs.Tensor,
};

pub const DsaTopKArg = enum(u8) { scores, topk_ids };
const DsaTopKDims = struct { l: u32, nb: u32, ktop: u32 };

fn validateDsaTopKDims(facts: *const op_contract.Facts(DsaTopKArg), _: void) op_contract.Error!op_contract.Need(DsaTopKArg, DsaTopKDims) {
    const sf = facts.get(.scores) orelse return error.InvalidShape;
    const tf = facts.get(.topk_ids) orelse return error.InvalidShape;

    const l = try op_contract.checkedPosDimU32(sf.shape[0]);
    const nb = try op_contract.checkedPosDimU32(sf.shape[1]);
    const ktop = try op_contract.checkedPosDimU32(tf.shape[1]);
    if (tf.shape[0] != sf.shape[0]) return error.InvalidShape;

    return .{
        .dims = .{ .l = l, .nb = nb, .ktop = ktop },
        .elems = .init(.{
            .scores = try op_contract.checkedMulU64(l, nb),
            .topk_ids = try op_contract.checkedMulU64(l, ktop),
        }),
    };
}

const DSA_TOPK_CONTRACT: op_contract.OpContract(DsaTopKArg, Route, void, DsaTopKDims) = .{
    .args = .init(.{
        .scores = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .topk_ids = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.int32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
    }),
    .kernels = .init(.{ .metal = &.{fusion_gen.ds41_dsa_index_topk_metal_fn} }),
    .dims = validateDsaTopKDims,
};

pub fn encodeDsaIndexTopK(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: DsaIndexTopKSpec,
) DispatchError!DispatchResult {
    const root = graphs.graph_ds41_dsa_index_topk.single;
    const facts: op_contract.Facts(DsaTopKArg) = .init(.{
        .scores = spec.scores.facts(),
        .topk_ids = spec.topk_ids.facts(),
    });
    const v = try op_contract.validate(&DSA_TOPK_CONTRACT, .metal, &facts, {});
    const bundle: qs.KernelBundle = .{
        .fn_name_z = fusion_gen.ds41_dsa_index_topk_metal_fn,
        .msl_source = fusion_gen.ds41_dsa_index_topk_metal_msl,
        .math_mode = fusion_gen.ds41_dsa_index_topk_metal_math_mode,
    };
    const compiled = try compileAndValidate(dev, cache, bundle, 256);
    const p: graphs.DsaIndexTopKParams = .{
        .l_rows = v.dims.l,
        .nb = v.dims.nb,
        .ktop = v.dims.ktop,
    };
    const grid: [3]u32 = .{ v.dims.l, 1, 1 };
    const tg: [3]u32 = .{ 256, 1, 1 };

    try enc.bindPipeline(v.ticket(), compiled.pso);
    try enc.setTensorReadOnly(spec.scores, comptime bufSlot(root, "scores"));
    try enc.setTensor(spec.topk_ids, comptime bufSlot(root, "topk_ids"));
    try enc.setValue(graphs.DsaIndexTopKParams, &p, comptime paramsSlot(root));
    try enc.launchThreadgroups(v.ticket(), grid, tg);
    return .{ .grid = grid, .tg = tg, .metrics = compiled.metrics };
}

test "ds41/shared: comptime ABI slots" {
    try std.testing.expectEqual(@as(u32, 7), comptime paramsSlot(graphs.graph_ds41_sinkhorn_hc4.single));
    try std.testing.expectEqual(@as(u32, 6), comptime paramsSlot(graphs.graph_ds41_engram_lookup_gate.single));
    try std.testing.expectEqual(@as(u32, 4), comptime paramsSlot(graphs.graph_ds41_dsa_index_score.single));
    try std.testing.expectEqual(@as(u32, 2), comptime paramsSlot(graphs.graph_ds41_dsa_index_topk.single));
}
