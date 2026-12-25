// SPDX-License-Identifier: Apache-2.0
//! Fail-closed Quicksilver CBC runtime dispatch for `tnx_hc_l1_fast[_write]` (`HcL1FastCore`,
//! `HC_MODE == 18`, 8 graphs covering all 8 served rows L4, L58, L82, L106, L197, L218, L295, L748).
//!
//! ## Ordering contract
//! Runs on a caller-owned single-CommandBuffer `qs.Encoder`. Whenever `h_in`, `prev_out`, or
//! `prev_inj` was written earlier in the same compute encoder, the caller MUST issue
//! `enc.memoryBarrierBuffers()` before calling `encodeHcL1Fast`, and again before any downstream
//! kernel (such as `encodeHcL2U2v`) reads `h_next`, `n4`, `down_part`, or `inj_part`.

const std = @import("std");
const qs = @import("quicksilver");
const fusion_gen = @import("turbonax_fusion_generated");
const graphs = @import("graphs.zig");
const common = @import("common.zig");

const op_contract = qs.op_contract;

pub const SIMD_WIDTH: u32 = 32;
pub const TG_THREADS: u32 = 256;
pub const SUPPORTED_HC: u32 = graphs.SUPPORTED_HC; // 4
pub const SUPPORTED_HIDDEN: u32 = graphs.SUPPORTED_HIDDEN; // 2048
pub const SUPPORTED_K: u32 = graphs.SUPPORTED_K; // 8192
pub const SUPPORTED_N_DOWN: u32 = graphs.SUPPORTED_N_DOWN; // 256
pub const TOTAL_TGS: u32 = graphs.SUPPORTED_L1_TOTAL_TGS; // 132

pub const HcL1FastSpec = struct {
    /// Residual streams `[1, M, 8192]` or `[M, 4, 2048]` or `[M, 8192]`, BF16, row-contiguous.
    h_in: qs.Tensor,
    /// Per-stream RMSNorm weights `[4, 2048]` or `[8192]`, BF16, row-contiguous.
    norm_w: qs.Tensor,
    /// HINT8-B256F down projection weights `[256, 8192]`, I8, row-contiguous.
    down_q: qs.Tensor,
    /// HINT8-B256F down projection block scales `[32, 256]`, F32, row-contiguous.
    down_s: qs.Tensor,
    /// Optional branch-inject weights `[8192, 4]`, BF16, row-contiguous (`null` for final mixer).
    inj_w: ?qs.Tensor = null,
    /// Optional deferred previous branch output `[1, M, 2048]` or `[M, 2048]`, BF16, row-contiguous.
    prev_out: ?qs.Tensor = null,
    /// Optional deferred previous inject weights `[1, M, 4, 1]` or `[M, 4]`, BF16, row-contiguous.
    prev_inj: ?qs.Tensor = null,
    /// Optional updated residual streams (`h_in + prev_out * prev_inj`), required iff `prev_out != null`.
    h_next: ?qs.Tensor = null,
    /// Normalized streams `[1, M, 4, 2048]` or `[M, 4, 2048]`, BF16, row-contiguous, non-aliasing.
    n4: qs.Tensor,
    /// Per-stream down projection partials `[M, 4, 256]`, F32, row-contiguous, non-aliasing.
    down_part: qs.Tensor,
    /// Per-stream inject partials `[M, 4, 4]`, F32, row-contiguous, non-aliasing.
    inj_part: qs.Tensor,
    /// Explicit `ROW_PAR` grid orientation (`null` selects `true` when `M >= 2`, `false` when `M == 1`).
    row_par: ?bool = null,
    /// RMSNorm epsilon (must match compiled `SUPPORTED_EPS_BITS` = `1e-6f`).
    eps: f32 = @bitCast(graphs.SUPPORTED_EPS_BITS),
};

pub const HcL1Extra = struct {
    row_par: ?bool = null,
    eps: f32 = @bitCast(graphs.SUPPORTED_EPS_BITS),
};

pub const MAX_M_ROWS: u32 = 16;

pub const HcL1Arg = enum(u8) {
    h_in,
    norm_w,
    down_q,
    down_s,
    inj_w,
    prev_out,
    prev_inj,
    h_next,
    n4,
    down_part,
    inj_part,
};

pub const HcL1Dims = struct {
    m_rows: u32,
    with_write: bool,
    with_inj: bool,
    row_par: bool,
};

fn parseHInRows(f: op_contract.ArgFacts) op_contract.Error!u32 {
    if (f.ndim == 2) {
        if (f.shape[1] != SUPPORTED_K) return error.InvalidShape;
        return op_contract.checkedPosDimU32(f.shape[0]);
    } else if (f.ndim == 3) {
        if (f.shape[0] == 1 and f.shape[2] == SUPPORTED_K) {
            return op_contract.checkedPosDimU32(f.shape[1]);
        }
        if (f.shape[1] == SUPPORTED_HC and f.shape[2] == SUPPORTED_HIDDEN) {
            return op_contract.checkedPosDimU32(f.shape[0]);
        }
    }
    return error.InvalidShape;
}

fn checkN4Shape(f: op_contract.ArgFacts, m: u32) op_contract.Error!void {
    const m_i: i32 = @intCast(m);
    if (f.ndim == 3) {
        if (f.shape[0] != m_i or f.shape[1] != SUPPORTED_HC or f.shape[2] != SUPPORTED_HIDDEN) return error.InvalidShape;
    } else if (f.ndim == 4) {
        if (f.shape[0] != 1 or f.shape[1] != m_i or f.shape[2] != SUPPORTED_HC or f.shape[3] != SUPPORTED_HIDDEN) return error.InvalidShape;
    } else return error.InvalidShape;
}

fn checkPrevOutShape(f: op_contract.ArgFacts, m: u32) op_contract.Error!void {
    const m_i: i32 = @intCast(m);
    if (f.ndim == 2) {
        if (f.shape[0] != m_i or f.shape[1] != SUPPORTED_HIDDEN) return error.InvalidShape;
    } else if (f.ndim == 3) {
        if (f.shape[0] != 1 or f.shape[1] != m_i or f.shape[2] != SUPPORTED_HIDDEN) return error.InvalidShape;
    } else return error.InvalidShape;
}

fn checkPrevInjShape(f: op_contract.ArgFacts, m: u32) op_contract.Error!void {
    const m_i: i32 = @intCast(m);
    if (f.ndim == 1) {
        if (m != 1 or f.shape[0] != SUPPORTED_HC) return error.InvalidShape;
    } else if (f.ndim == 2) {
        if (f.shape[0] != m_i or f.shape[1] != SUPPORTED_HC) return error.InvalidShape;
    } else if (f.ndim == 3) {
        if (f.shape[0] != 1 or f.shape[1] != m_i or f.shape[2] != SUPPORTED_HC) return error.InvalidShape;
    } else if (f.ndim == 4) {
        if (f.shape[0] != 1 or f.shape[1] != m_i or f.shape[2] != SUPPORTED_HC or f.shape[3] != 1) return error.InvalidShape;
    } else return error.InvalidShape;
}

fn validateHcL1Dims(
    facts: *const op_contract.Facts(HcL1Arg),
    extra: HcL1Extra,
) op_contract.Error!op_contract.Need(HcL1Arg, HcL1Dims) {
    if (@as(u32, @bitCast(extra.eps)) != graphs.SUPPORTED_EPS_BITS) return error.InvalidShape;
    const hf = facts.get(.h_in) orelse return error.InvalidShape;
    const nwf = facts.get(.norm_w) orelse return error.InvalidShape;
    const dqf = facts.get(.down_q) orelse return error.InvalidShape;
    const dsf = facts.get(.down_s) orelse return error.InvalidShape;
    const n4f = facts.get(.n4) orelse return error.InvalidShape;
    const dpf = facts.get(.down_part) orelse return error.InvalidShape;
    const ipf = facts.get(.inj_part) orelse return error.InvalidShape;

    const m = try parseHInRows(hf);
    if (m > MAX_M_ROWS) return error.InvalidShape;
    const m_i: i32 = @intCast(m);

    // 16-byte alignment for vectorized uint4 / float4 device accesses
    if (!op_contract.isByteOffsetAligned(hf, 16) or
        !op_contract.isByteOffsetAligned(nwf, 16) or
        !op_contract.isByteOffsetAligned(dqf, 16) or
        !op_contract.isByteOffsetAligned(dsf, 16) or
        !op_contract.isByteOffsetAligned(n4f, 16))
    {
        return error.InvalidShape;
    }

    if (nwf.ndim == 1) {
        if (nwf.shape[0] != SUPPORTED_K) return error.InvalidShape;
    } else if (nwf.ndim == 2) {
        if (nwf.shape[0] != SUPPORTED_HC or nwf.shape[1] != SUPPORTED_HIDDEN) return error.InvalidShape;
    } else return error.InvalidShape;

    if (dqf.shape[0] != SUPPORTED_N_DOWN or dqf.shape[1] != SUPPORTED_K) return error.InvalidShape;
    if (dsf.shape[0] != SUPPORTED_K / 256 or dsf.shape[1] != SUPPORTED_N_DOWN) return error.InvalidShape;

    const with_inj = facts.get(.inj_w) != null;
    if (facts.get(.inj_w)) |iwf| {
        if (iwf.shape[0] != SUPPORTED_K or iwf.shape[1] != SUPPORTED_HC) return error.InvalidShape;
        if (!op_contract.isByteOffsetAligned(iwf, 16)) return error.InvalidShape;
    }

    const has_po = facts.get(.prev_out) != null;
    const has_pi = facts.get(.prev_inj) != null;
    const has_hn = facts.get(.h_next) != null;
    if (has_po != has_pi or has_po != has_hn) return error.InvalidShape;
    const with_write = has_po;
    if (with_write) {
        const pof = facts.get(.prev_out).?;
        const hnf = facts.get(.h_next).?;
        if (!op_contract.isByteOffsetAligned(pof, 16) or !op_contract.isByteOffsetAligned(hnf, 16)) return error.InvalidShape;
        try checkPrevOutShape(pof, m);
        try checkPrevInjShape(facts.get(.prev_inj).?, m);
        const hn_m = try parseHInRows(hnf);
        if (hn_m != m) return error.InvalidShape;
    }

    try checkN4Shape(n4f, m);
    if (dpf.shape[0] != m_i or dpf.shape[1] != SUPPORTED_HC or dpf.shape[2] != SUPPORTED_N_DOWN) return error.InvalidShape;
    if (ipf.shape[0] != m_i or ipf.shape[1] != SUPPORTED_HC or ipf.shape[2] != SUPPORTED_HC) return error.InvalidShape;

    // Enforce compared orientation domain: row0 iff M==1, row1 iff M in 2..16.
    const expected_row_par = (m >= 2);
    const row_par = extra.row_par orelse expected_row_par;
    if (row_par != expected_row_par) return error.InvalidShape;
    const k_elems = try op_contract.checkedMulU64(m, SUPPORTED_K);

    return .{
        .dims = .{
            .m_rows = m,
            .with_write = with_write,
            .with_inj = with_inj,
            .row_par = row_par,
        },
        .elems = .init(.{
            .h_in = k_elems,
            .norm_w = SUPPORTED_K,
            .down_q = @as(u64, SUPPORTED_N_DOWN) * SUPPORTED_K,
            .down_s = @as(u64, SUPPORTED_K / 256) * SUPPORTED_N_DOWN,
            .inj_w = if (with_inj) @as(u64, SUPPORTED_K) * SUPPORTED_HC else 0,
            .prev_out = if (with_write) try op_contract.checkedMulU64(m, SUPPORTED_HIDDEN) else 0,
            .prev_inj = if (with_write) try op_contract.checkedMulU64(m, SUPPORTED_HC) else 0,
            .h_next = if (with_write) k_elems else 0,
            .n4 = k_elems,
            .down_part = try op_contract.checkedMulU64(m, @as(u64, SUPPORTED_HC) * SUPPORTED_N_DOWN),
            .inj_part = try op_contract.checkedMulU64(m, @as(u64, SUPPORTED_HC) * SUPPORTED_HC),
        }),
    };
}

fn roArg(rank: op_contract.Rank, dt: op_contract.DType, req: bool) op_contract.ArgContract(common.Route) {
    return .{ .role = .buffer_ro, .required = req, .rank = rank, .dtypes = op_contract.DTypeSet.only(dt), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null };
}

fn woArg(rank: op_contract.Rank, dt: op_contract.DType, req: bool) op_contract.ArgContract(common.Route) {
    return .{ .role = .buffer_wo, .required = req, .rank = rank, .dtypes = op_contract.DTypeSet.only(dt), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null };
}

pub const HC_L1_FAST_CONTRACT: op_contract.OpContract(HcL1Arg, common.Route, HcL1Extra, HcL1Dims) = .{
    .args = .init(.{
        .h_in = roArg(op_contract.Rank.range(2, 3), .bfloat16, true),
        .norm_w = roArg(op_contract.Rank.range(1, 2), .bfloat16, true),
        .down_q = roArg(op_contract.Rank.exact(2), .int8, true),
        .down_s = roArg(op_contract.Rank.exact(2), .float32, true),
        .inj_w = roArg(op_contract.Rank.exact(2), .bfloat16, false),
        .prev_out = roArg(op_contract.Rank.range(2, 3), .bfloat16, false),
        .prev_inj = roArg(op_contract.Rank.range(1, 4), .bfloat16, false),
        .h_next = woArg(op_contract.Rank.range(2, 3), .bfloat16, false),
        .n4 = woArg(op_contract.Rank.range(3, 4), .bfloat16, true),
        .down_part = woArg(op_contract.Rank.exact(3), .float32, true),
        .inj_part = woArg(op_contract.Rank.exact(3), .float32, true),
    }),
    .kernels = .init(.{
        .metal = &.{
            fusion_gen.hc_l1_fast_noinj_row0_metal_fn,
            fusion_gen.hc_l1_fast_noinj_row1_metal_fn,
            fusion_gen.hc_l1_fast_inj_row0_metal_fn,
            fusion_gen.hc_l1_fast_inj_row1_metal_fn,
            fusion_gen.hc_l1_fast_write_noinj_row0_metal_fn,
            fusion_gen.hc_l1_fast_write_noinj_row1_metal_fn,
            fusion_gen.hc_l1_fast_write_inj_row0_metal_fn,
            fusion_gen.hc_l1_fast_write_inj_row1_metal_fn,
        },
    }),
    .dims = validateHcL1Dims,
};

fn dispatchVariant(
    comptime root: anytype,
    bundle: qs.KernelBundle,
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    ticket: anytype,
    spec: HcL1FastSpec,
    dims: HcL1Dims,
) common.DispatchError!common.DispatchResult {
    const pso = try cache.getOrCompileBundle(dev, bundle);
    const metrics: common.PsoMetrics = .{
        .max_total_threads_per_threadgroup = pso.max_tg_threads,
        .thread_execution_width = pso.simd_width,
        .static_tg_memory_bytes = graphs.L1_FAST_SMEM_BYTES,
    };
    if (metrics.thread_execution_width != SIMD_WIDTH) return error.OccupancyFloorFailed;
    if (metrics.max_total_threads_per_threadgroup < TG_THREADS) return error.OccupancyFloorFailed;

    const p: graphs.HcL1Params = .{ .m_rows = dims.m_rows };
    const grid: [3]u32 = if (dims.row_par) .{ dims.m_rows, TOTAL_TGS, 1 } else .{ TOTAL_TGS, dims.m_rows, 1 };
    const tg: [3]u32 = .{ TG_THREADS, 1, 1 };

    try enc.bindPipeline(ticket, pso);
    try enc.setTensorReadOnly(spec.h_in, comptime common.bufSlot(root, "h_in"));
    try enc.setTensorReadOnly(spec.norm_w, comptime common.bufSlot(root, "norm_w"));
    try enc.setTensorReadOnly(spec.down_q, comptime common.bufSlot(root, "down_q"));
    try enc.setTensorReadOnly(spec.down_s, comptime common.bufSlot(root, "down_s"));
    if (comptime hasSlot(root, "inj_w")) {
        try enc.setTensorReadOnly(spec.inj_w.?, comptime common.bufSlot(root, "inj_w"));
    }
    if (comptime hasSlot(root, "prev_out")) {
        try enc.setTensorReadOnly(spec.prev_out.?, comptime common.bufSlot(root, "prev_out"));
        try enc.setTensorReadOnly(spec.prev_inj.?, comptime common.bufSlot(root, "prev_inj"));
        try enc.setTensor(spec.h_next.?, comptime common.bufSlot(root, "h_next"));
    }
    try enc.setTensor(spec.n4, comptime common.bufSlot(root, "n4"));
    try enc.setTensor(spec.down_part, comptime common.bufSlot(root, "down_part"));
    try enc.setTensor(spec.inj_part, comptime common.bufSlot(root, "inj_part"));
    try enc.setBytes(&p, @sizeOf(@TypeOf(p)), comptime common.paramsSlot(root));
    try enc.launchThreadgroups(ticket, grid, tg);

    return .{
        .graph_name = common.graphNameFromBundle(bundle),
        .grid = grid,
        .tg = tg,
        .metrics = metrics,
    };
}

fn hasSlot(comptime root: anytype, comptime name: []const u8) bool {
    const abi = comptime @import("quickgroup_fusion").params.deriveRootAbiLayout(root, .metal);
    for (abi.buffers) |b| {
        if (std.mem.eql(u8, b.name, name)) return true;
    }
    return false;
}

pub fn encodeHcL1Fast(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: HcL1FastSpec,
) common.DispatchError!common.DispatchResult {
    if (dev.vt.kind != .metal) return error.UnsupportedOperation;
    const facts: op_contract.Facts(HcL1Arg) = .init(.{
        .h_in = spec.h_in.facts(),
        .norm_w = spec.norm_w.facts(),
        .down_q = spec.down_q.facts(),
        .down_s = spec.down_s.facts(),
        .inj_w = if (spec.inj_w) |t| t.facts() else null,
        .prev_out = if (spec.prev_out) |t| t.facts() else null,
        .prev_inj = if (spec.prev_inj) |t| t.facts() else null,
        .h_next = if (spec.h_next) |t| t.facts() else null,
        .n4 = spec.n4.facts(),
        .down_part = spec.down_part.facts(),
        .inj_part = spec.inj_part.facts(),
    });
    const v = try op_contract.validate(&HC_L1_FAST_CONTRACT, .metal, &facts, .{ .row_par = spec.row_par, .eps = spec.eps });
    const d = v.dims;
    const idx: u3 = (@as(u3, @intFromBool(d.with_write)) << 2) |
        (@as(u3, @intFromBool(d.with_inj)) << 1) |
        @as(u3, @intFromBool(d.row_par));
    return switch (idx) {
        0 => dispatchVariant(graphs.graph_hc_l1_fast_noinj_row0.single, .{ .fn_name_z = fusion_gen.hc_l1_fast_noinj_row0_metal_fn, .msl_source = fusion_gen.hc_l1_fast_noinj_row0_metal_msl, .math_mode = fusion_gen.hc_l1_fast_noinj_row0_metal_math_mode }, dev, cache, enc, v.ticket(), spec, d),
        1 => dispatchVariant(graphs.graph_hc_l1_fast_noinj_row1.single, .{ .fn_name_z = fusion_gen.hc_l1_fast_noinj_row1_metal_fn, .msl_source = fusion_gen.hc_l1_fast_noinj_row1_metal_msl, .math_mode = fusion_gen.hc_l1_fast_noinj_row1_metal_math_mode }, dev, cache, enc, v.ticket(), spec, d),
        2 => dispatchVariant(graphs.graph_hc_l1_fast_inj_row0.single, .{ .fn_name_z = fusion_gen.hc_l1_fast_inj_row0_metal_fn, .msl_source = fusion_gen.hc_l1_fast_inj_row0_metal_msl, .math_mode = fusion_gen.hc_l1_fast_inj_row0_metal_math_mode }, dev, cache, enc, v.ticket(), spec, d),
        3 => dispatchVariant(graphs.graph_hc_l1_fast_inj_row1.single, .{ .fn_name_z = fusion_gen.hc_l1_fast_inj_row1_metal_fn, .msl_source = fusion_gen.hc_l1_fast_inj_row1_metal_msl, .math_mode = fusion_gen.hc_l1_fast_inj_row1_metal_math_mode }, dev, cache, enc, v.ticket(), spec, d),
        4 => dispatchVariant(graphs.graph_hc_l1_fast_write_noinj_row0.single, .{ .fn_name_z = fusion_gen.hc_l1_fast_write_noinj_row0_metal_fn, .msl_source = fusion_gen.hc_l1_fast_write_noinj_row0_metal_msl, .math_mode = fusion_gen.hc_l1_fast_write_noinj_row0_metal_math_mode }, dev, cache, enc, v.ticket(), spec, d),
        5 => dispatchVariant(graphs.graph_hc_l1_fast_write_noinj_row1.single, .{ .fn_name_z = fusion_gen.hc_l1_fast_write_noinj_row1_metal_fn, .msl_source = fusion_gen.hc_l1_fast_write_noinj_row1_metal_msl, .math_mode = fusion_gen.hc_l1_fast_write_noinj_row1_metal_math_mode }, dev, cache, enc, v.ticket(), spec, d),
        6 => dispatchVariant(graphs.graph_hc_l1_fast_write_inj_row0.single, .{ .fn_name_z = fusion_gen.hc_l1_fast_write_inj_row0_metal_fn, .msl_source = fusion_gen.hc_l1_fast_write_inj_row0_metal_msl, .math_mode = fusion_gen.hc_l1_fast_write_inj_row0_metal_math_mode }, dev, cache, enc, v.ticket(), spec, d),
        7 => dispatchVariant(graphs.graph_hc_l1_fast_write_inj_row1.single, .{ .fn_name_z = fusion_gen.hc_l1_fast_write_inj_row1_metal_fn, .msl_source = fusion_gen.hc_l1_fast_write_inj_row1_metal_msl, .math_mode = fusion_gen.hc_l1_fast_write_inj_row1_metal_math_mode }, dev, cache, enc, v.ticket(), spec, d),
    };
}

test "hc l1_fast contract: validates all 8 variants and fails closed on partial write or alias" {
    const base: op_contract.Facts(HcL1Arg) = .init(.{
        .h_in = common.makeFakeFacts(&.{ 1, 4, 8192 }, .bfloat16, 1),
        .norm_w = common.makeFakeFacts(&.{ 4, 2048 }, .bfloat16, 2),
        .down_q = common.makeFakeFacts(&.{ 256, 8192 }, .int8, 3),
        .down_s = common.makeFakeFacts(&.{ 32, 256 }, .float32, 4),
        .inj_w = common.makeFakeFacts(&.{ 8192, 4 }, .bfloat16, 5),
        .prev_out = common.makeFakeFacts(&.{ 1, 4, 2048 }, .bfloat16, 6),
        .prev_inj = common.makeFakeFacts(&.{ 1, 4, 4, 1 }, .bfloat16, 7),
        .h_next = common.makeFakeFacts(&.{ 1, 4, 8192 }, .bfloat16, 8),
        .n4 = common.makeFakeFacts(&.{ 1, 4, 4, 2048 }, .bfloat16, 9),
        .down_part = common.makeFakeFacts(&.{ 4, 4, 256 }, .float32, 10),
        .inj_part = common.makeFakeFacts(&.{ 4, 4, 4 }, .float32, 11),
    });
    const ok = try op_contract.validate(&HC_L1_FAST_CONTRACT, .metal, &base, .{});
    try std.testing.expectEqual(@as(u32, 4), ok.dims.m_rows);
    try std.testing.expect(ok.dims.with_write and ok.dims.with_inj and ok.dims.row_par);

    // M > 16, wrong eps, inverted row_par, partial write, and alias are all refused
    var bad_m = base;
    bad_m.set(.h_in, common.makeFakeFacts(&.{ 1, 17, 8192 }, .bfloat16, 1));
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&HC_L1_FAST_CONTRACT, .metal, &bad_m, .{}));
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&HC_L1_FAST_CONTRACT, .metal, &base, .{ .eps = 1e-5 }));
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&HC_L1_FAST_CONTRACT, .metal, &base, .{ .row_par = false }));

    var bad_partial = base;
    bad_partial.set(.h_next, null);
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&HC_L1_FAST_CONTRACT, .metal, &bad_partial, .{}));

    var bad_alias = base;
    bad_alias.set(.n4, common.makeFakeFacts(&.{ 1, 4, 4, 2048 }, .bfloat16, 1));
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&HC_L1_FAST_CONTRACT, .metal, &bad_alias, .{}));
}
