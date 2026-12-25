// SPDX-License-Identifier: Apache-2.0
//! Fail-closed Quicksilver CBC runtime dispatch for `tnx_hc15_norm_[write_]down_silu_quant_rf_prefill_split_inj_f16`
//! (`HcPrefillDownCore`, `HC_MODE == 15`, covering served rows L133 & L298 plus `no_inj` variant).
//!
//! ## Ordering contract
//! Runs on a caller-owned single-CommandBuffer `qs.Encoder`. Caller MUST issue
//! `enc.memoryBarrierBuffers()` before calling `encodeHcPrefillDown` whenever `h_in`, `prev_out`,
//! or `prev_inj` was written earlier in the same compute encoder, and again before
//! `encodeHcSiluQuantRfPart` or `encodeHcUpMixPrefillFromH` reads `h_next`, `inv_rms`, `down_part`,
//! or `inj_part`.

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
pub const PREFILL_BM: u32 = graphs.SUPPORTED_PREFILL_BM; // 32
pub const SPLIT_K: u32 = graphs.SUPPORTED_PREFILL_SPLIT_K; // 4

pub const HcPrefillDownSpec = struct {
    /// Residual streams `[M, 4, 2048]` or `[M, 8192]` or `[1, M, 8192]`, BF16, row-contiguous.
    h_in: qs.Tensor,
    /// Per-stream RMSNorm weights `[4, 2048]` or `[8192]`, BF16, row-contiguous.
    norm_w: qs.Tensor,
    /// HINT8-B256F down projection weights `[256, 8192]`, I8, row-contiguous.
    down_q: qs.Tensor,
    /// HINT8-B256F down projection block scales `[32, 256]`, F32, row-contiguous.
    down_s: qs.Tensor,
    /// Optional branch-inject weights `[8192, 4]`, BF16, row-contiguous.
    inj_w: ?qs.Tensor = null,
    /// Optional deferred previous branch output `[M, 2048]` or `[1, M, 2048]`, BF16, row-contiguous.
    prev_out: ?qs.Tensor = null,
    /// Optional deferred previous inject weights `[1, M, 4, 1]` or `[M, 4]`, BF16, row-contiguous.
    prev_inj: ?qs.Tensor = null,
    /// Optional updated residual streams, required iff `prev_out != null`.
    h_next: ?qs.Tensor = null,
    /// Per-stream reciprocal RMS `[M, 4]`, F32, row-contiguous, non-aliasing.
    inv_rms: qs.Tensor,
    /// FP16 Split-K down projection partials `[4, M, 256]`, F16, row-contiguous, non-aliasing.
    down_part: qs.Tensor,
    /// Optional Split-K inject partials `[4, M, 4]`, F32, required iff `inj_w != null`.
    inj_part: ?qs.Tensor = null,
    /// RMSNorm epsilon (must match compiled `SUPPORTED_EPS_BITS` = `1e-6f`).
    eps: f32 = @bitCast(graphs.SUPPORTED_EPS_BITS),
};

pub const HcPrefillDownArg = enum(u8) {
    h_in,
    norm_w,
    down_q,
    down_s,
    inj_w,
    prev_out,
    prev_inj,
    h_next,
    inv_rms,
    down_part,
    inj_part,
};

pub const HcPrefillDownDims = struct {
    m_rows: u32,
    with_write: bool,
    with_inj: bool,
};

fn parseHRows(f: op_contract.ArgFacts) op_contract.Error!u32 {
    if (f.ndim == 2) {
        if (f.shape[1] != SUPPORTED_K) return error.InvalidShape;
        return op_contract.checkedPosDimU32(f.shape[0]);
    } else if (f.ndim == 3) {
        if (f.shape[0] == 1 and f.shape[2] == SUPPORTED_K) return op_contract.checkedPosDimU32(f.shape[1]);
        if (f.shape[1] == SUPPORTED_HC and f.shape[2] == SUPPORTED_HIDDEN) return op_contract.checkedPosDimU32(f.shape[0]);
    }
    return error.InvalidShape;
}

fn validateHcPrefillDownDims(
    facts: *const op_contract.Facts(HcPrefillDownArg),
    eps: f32,
) op_contract.Error!op_contract.Need(HcPrefillDownArg, HcPrefillDownDims) {
    if (@as(u32, @bitCast(eps)) != graphs.SUPPORTED_EPS_BITS) return error.InvalidShape;
    const hf = facts.get(.h_in) orelse return error.InvalidShape;
    const nwf = facts.get(.norm_w) orelse return error.InvalidShape;
    const dqf = facts.get(.down_q) orelse return error.InvalidShape;
    const dsf = facts.get(.down_s) orelse return error.InvalidShape;
    const irf = facts.get(.inv_rms) orelse return error.InvalidShape;
    const dpf = facts.get(.down_part) orelse return error.InvalidShape;

    if (!op_contract.isByteOffsetAligned(hf, 16) or
        !op_contract.isByteOffsetAligned(nwf, 16) or
        !op_contract.isByteOffsetAligned(dqf, 16) or
        !op_contract.isByteOffsetAligned(dsf, 16))
    {
        return error.InvalidShape;
    }

    const m = try parseHRows(hf);
    const m_i: i32 = @intCast(m);

    if (nwf.ndim == 1) {
        if (nwf.shape[0] != SUPPORTED_K) return error.InvalidShape;
    } else if (nwf.ndim == 2) {
        if (nwf.shape[0] != SUPPORTED_HC or nwf.shape[1] != SUPPORTED_HIDDEN) return error.InvalidShape;
    } else return error.InvalidShape;

    if (dqf.shape[0] != SUPPORTED_N_DOWN or dqf.shape[1] != SUPPORTED_K) return error.InvalidShape;
    if (dsf.shape[0] != SUPPORTED_K / 256 or dsf.shape[1] != SUPPORTED_N_DOWN) return error.InvalidShape;
    if (irf.shape[0] != m_i or irf.shape[1] != SUPPORTED_HC) return error.InvalidShape;
    if (dpf.shape[0] != SPLIT_K or dpf.shape[1] != m_i or dpf.shape[2] != SUPPORTED_N_DOWN) return error.InvalidShape;

    const has_iw = facts.get(.inj_w) != null;
    const has_ip = facts.get(.inj_part) != null;
    if (has_iw != has_ip) return error.InvalidShape;
    if (has_iw) {
        const iwf = facts.get(.inj_w).?;
        const ipf = facts.get(.inj_part).?;
        if (!op_contract.isByteOffsetAligned(iwf, 16)) return error.InvalidShape;
        if (iwf.shape[0] != SUPPORTED_K or iwf.shape[1] != SUPPORTED_HC) return error.InvalidShape;
        if (ipf.shape[0] != SPLIT_K or ipf.shape[1] != m_i or ipf.shape[2] != SUPPORTED_HC) return error.InvalidShape;
    }

    const has_po = facts.get(.prev_out) != null;
    const has_pi = facts.get(.prev_inj) != null;
    const has_hn = facts.get(.h_next) != null;
    if (has_po != has_pi or has_po != has_hn) return error.InvalidShape;
    if (has_po and !has_iw) return error.InvalidShape; // served write variant always pairs with inj
    if (has_po) {
        const pof = facts.get(.prev_out).?;
        const hnf = facts.get(.h_next).?;
        if (!op_contract.isByteOffsetAligned(pof, 16) or !op_contract.isByteOffsetAligned(hnf, 16)) {
            return error.InvalidShape;
        }
        if (pof.ndim == 2) {
            if (pof.shape[0] != m_i or pof.shape[1] != SUPPORTED_HIDDEN) return error.InvalidShape;
        } else if (pof.ndim == 3) {
            if (pof.shape[0] != 1 or pof.shape[1] != m_i or pof.shape[2] != SUPPORTED_HIDDEN) return error.InvalidShape;
        } else return error.InvalidShape;

        const pif = facts.get(.prev_inj).?;
        if (pif.ndim == 2) {
            if (pif.shape[0] != m_i or pif.shape[1] != SUPPORTED_HC) return error.InvalidShape;
        } else if (pif.ndim == 3) {
            if (pif.shape[0] != 1 or pif.shape[1] != m_i or pif.shape[2] != SUPPORTED_HC) return error.InvalidShape;
        } else if (pif.ndim == 4) {
            if (pif.shape[0] != 1 or pif.shape[1] != m_i or pif.shape[2] != SUPPORTED_HC or pif.shape[3] != 1) return error.InvalidShape;
        } else return error.InvalidShape;

        const hn_m = try parseHRows(hnf);
        if (hn_m != m) return error.InvalidShape;
    }

    const k_elems = try op_contract.checkedMulU64(m, SUPPORTED_K);
    return .{
        .dims = .{ .m_rows = m, .with_write = has_po, .with_inj = has_iw },
        .elems = .init(.{
            .h_in = k_elems,
            .norm_w = SUPPORTED_K,
            .down_q = @as(u64, SUPPORTED_N_DOWN) * SUPPORTED_K,
            .down_s = @as(u64, SUPPORTED_K / 256) * SUPPORTED_N_DOWN,
            .inj_w = if (has_iw) @as(u64, SUPPORTED_K) * SUPPORTED_HC else 0,
            .prev_out = if (has_po) try op_contract.checkedMulU64(m, SUPPORTED_HIDDEN) else 0,
            .prev_inj = if (has_po) try op_contract.checkedMulU64(m, SUPPORTED_HC) else 0,
            .h_next = if (has_po) k_elems else 0,
            .inv_rms = try op_contract.checkedMulU64(m, SUPPORTED_HC),
            .down_part = try op_contract.checkedMulU64(m, @as(u64, SPLIT_K) * SUPPORTED_N_DOWN),
            .inj_part = if (has_iw) try op_contract.checkedMulU64(m, @as(u64, SPLIT_K) * SUPPORTED_HC) else 0,
        }),
    };
}

fn roArg(rank: op_contract.Rank, dt: op_contract.DType, req: bool) op_contract.ArgContract(common.Route) {
    return .{ .role = .buffer_ro, .required = req, .rank = rank, .dtypes = op_contract.DTypeSet.only(dt), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null };
}

fn woArg(rank: op_contract.Rank, dt: op_contract.DType, req: bool) op_contract.ArgContract(common.Route) {
    return .{ .role = .buffer_wo, .required = req, .rank = rank, .dtypes = op_contract.DTypeSet.only(dt), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null };
}

pub const HC_PREFILL_DOWN_CONTRACT: op_contract.OpContract(HcPrefillDownArg, common.Route, f32, HcPrefillDownDims) = .{
    .args = .init(.{
        .h_in = roArg(op_contract.Rank.range(2, 3), .bfloat16, true),
        .norm_w = roArg(op_contract.Rank.range(1, 2), .bfloat16, true),
        .down_q = roArg(op_contract.Rank.exact(2), .int8, true),
        .down_s = roArg(op_contract.Rank.exact(2), .float32, true),
        .inj_w = roArg(op_contract.Rank.exact(2), .bfloat16, false),
        .prev_out = roArg(op_contract.Rank.range(2, 3), .bfloat16, false),
        .prev_inj = roArg(op_contract.Rank.range(2, 4), .bfloat16, false),
        .h_next = woArg(op_contract.Rank.range(2, 3), .bfloat16, false),
        .inv_rms = woArg(op_contract.Rank.exact(2), .float32, true),
        .down_part = woArg(op_contract.Rank.exact(3), .float16, true),
        .inj_part = woArg(op_contract.Rank.exact(3), .float32, false),
    }),
    .kernels = .init(.{
        .metal = &.{
            fusion_gen.hc_prefill_down_split_inj_f16_metal_fn,
            fusion_gen.hc_prefill_write_down_split_inj_f16_metal_fn,
            fusion_gen.hc_prefill_down_split_noinj_f16_metal_fn,
        },
    }),
    .dims = validateHcPrefillDownDims,
};

fn hasSlot(comptime root: anytype, comptime name: []const u8) bool {
    const abi = comptime @import("quickgroup_fusion").params.deriveRootAbiLayout(root, .metal);
    for (abi.buffers) |b| {
        if (std.mem.eql(u8, b.name, name)) return true;
    }
    return false;
}

fn dispatchVariant(
    comptime root: anytype,
    bundle: qs.KernelBundle,
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    ticket: anytype,
    spec: HcPrefillDownSpec,
    dims: HcPrefillDownDims,
) common.DispatchError!common.DispatchResult {
    const pso = try cache.getOrCompileBundle(dev, bundle);
    const metrics: common.PsoMetrics = .{
        .max_total_threads_per_threadgroup = pso.max_tg_threads,
        .thread_execution_width = pso.simd_width,
        .static_tg_memory_bytes = graphs.PREFILL_DOWN_SMEM_BYTES,
    };
    if (metrics.thread_execution_width != SIMD_WIDTH) return error.OccupancyFloorFailed;
    if (metrics.max_total_threads_per_threadgroup < TG_THREADS) return error.OccupancyFloorFailed;

    const p: graphs.HcPrefillDownParams = .{ .m_rows = dims.m_rows };
    const gy = common.ceilDiv(dims.m_rows, PREFILL_BM);
    const grid: [3]u32 = .{ gy * SPLIT_K, 1, 1 };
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
    try enc.setTensor(spec.inv_rms, comptime common.bufSlot(root, "inv_rms"));
    try enc.setTensor(spec.down_part, comptime common.bufSlot(root, "down_part"));
    if (comptime hasSlot(root, "inj_part")) {
        try enc.setTensor(spec.inj_part.?, comptime common.bufSlot(root, "inj_part"));
    }
    try enc.setBytes(&p, @sizeOf(@TypeOf(p)), comptime common.paramsSlot(root));
    try enc.launchThreadgroups(ticket, grid, tg);

    return .{
        .graph_name = common.graphNameFromBundle(bundle),
        .grid = grid,
        .tg = tg,
        .metrics = metrics,
    };
}

pub fn encodeHcPrefillDown(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: HcPrefillDownSpec,
) common.DispatchError!common.DispatchResult {
    if (dev.vt.kind != .metal) return error.UnsupportedOperation;
    const facts: op_contract.Facts(HcPrefillDownArg) = .init(.{
        .h_in = spec.h_in.facts(),
        .norm_w = spec.norm_w.facts(),
        .down_q = spec.down_q.facts(),
        .down_s = spec.down_s.facts(),
        .inj_w = if (spec.inj_w) |t| t.facts() else null,
        .prev_out = if (spec.prev_out) |t| t.facts() else null,
        .prev_inj = if (spec.prev_inj) |t| t.facts() else null,
        .h_next = if (spec.h_next) |t| t.facts() else null,
        .inv_rms = spec.inv_rms.facts(),
        .down_part = spec.down_part.facts(),
        .inj_part = if (spec.inj_part) |t| t.facts() else null,
    });
    const v = try op_contract.validate(&HC_PREFILL_DOWN_CONTRACT, .metal, &facts, spec.eps);
    const d = v.dims;
    if (d.with_write) {
        return dispatchVariant(graphs.graph_hc_prefill_write_down_split_inj_f16.single, .{
            .fn_name_z = fusion_gen.hc_prefill_write_down_split_inj_f16_metal_fn,
            .msl_source = fusion_gen.hc_prefill_write_down_split_inj_f16_metal_msl,
            .math_mode = fusion_gen.hc_prefill_write_down_split_inj_f16_metal_math_mode,
        }, dev, cache, enc, v.ticket(), spec, d);
    } else if (d.with_inj) {
        return dispatchVariant(graphs.graph_hc_prefill_down_split_inj_f16.single, .{
            .fn_name_z = fusion_gen.hc_prefill_down_split_inj_f16_metal_fn,
            .msl_source = fusion_gen.hc_prefill_down_split_inj_f16_metal_msl,
            .math_mode = fusion_gen.hc_prefill_down_split_inj_f16_metal_math_mode,
        }, dev, cache, enc, v.ticket(), spec, d);
    } else {
        return dispatchVariant(graphs.graph_hc_prefill_down_split_noinj_f16.single, .{
            .fn_name_z = fusion_gen.hc_prefill_down_split_noinj_f16_metal_fn,
            .msl_source = fusion_gen.hc_prefill_down_split_noinj_f16_metal_msl,
            .math_mode = fusion_gen.hc_prefill_down_split_noinj_f16_metal_math_mode,
        }, dev, cache, enc, v.ticket(), spec, d);
    }
}

test "hc prefill_down contract: validates split f16 variants and rejects wrong split_k or alias" {
    const base: op_contract.Facts(HcPrefillDownArg) = .init(.{
        .h_in = common.makeFakeFacts(&.{ 1, 17786, 8192 }, .bfloat16, 1),
        .norm_w = common.makeFakeFacts(&.{ 4, 2048 }, .bfloat16, 2),
        .down_q = common.makeFakeFacts(&.{ 256, 8192 }, .int8, 3),
        .down_s = common.makeFakeFacts(&.{ 32, 256 }, .float32, 4),
        .inj_w = common.makeFakeFacts(&.{ 8192, 4 }, .bfloat16, 5),
        .prev_out = common.makeFakeFacts(&.{ 1, 17786, 2048 }, .bfloat16, 6),
        .prev_inj = common.makeFakeFacts(&.{ 1, 17786, 4, 1 }, .bfloat16, 7),
        .h_next = common.makeFakeFacts(&.{ 1, 17786, 8192 }, .bfloat16, 8),
        .inv_rms = common.makeFakeFacts(&.{ 17786, 4 }, .float32, 9),
        .down_part = common.makeFakeFacts(&.{ 4, 17786, 256 }, .float16, 10),
        .inj_part = common.makeFakeFacts(&.{ 4, 17786, 4 }, .float32, 11),
    });
    const ok = try op_contract.validate(&HC_PREFILL_DOWN_CONTRACT, .metal, &base, @bitCast(graphs.SUPPORTED_EPS_BITS));
    try std.testing.expectEqual(@as(u32, 17786), ok.dims.m_rows);
    try std.testing.expect(ok.dims.with_write and ok.dims.with_inj);
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&HC_PREFILL_DOWN_CONTRACT, .metal, &base, 1e-5));

    var bad_sk = base;
    bad_sk.set(.down_part, common.makeFakeFacts(&.{ 2, 17786, 256 }, .float16, 10));
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&HC_PREFILL_DOWN_CONTRACT, .metal, &bad_sk, @bitCast(graphs.SUPPORTED_EPS_BITS)));

    var bad_iw = base;
    var iw_f = common.makeFakeFacts(&.{ 8192, 4 }, .bfloat16, 5);
    iw_f.byte_offset = 4;
    bad_iw.set(.inj_w, iw_f);
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&HC_PREFILL_DOWN_CONTRACT, .metal, &bad_iw, @bitCast(graphs.SUPPORTED_EPS_BITS)));

    var bad_po = base;
    var po_f = common.makeFakeFacts(&.{ 1, 17786, 2048 }, .bfloat16, 6);
    po_f.byte_offset = 4;
    bad_po.set(.prev_out, po_f);
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&HC_PREFILL_DOWN_CONTRACT, .metal, &bad_po, @bitCast(graphs.SUPPORTED_EPS_BITS)));

    var bad_hn = base;
    var hn_f = common.makeFakeFacts(&.{ 1, 17786, 8192 }, .bfloat16, 8);
    hn_f.byte_offset = 4;
    bad_hn.set(.h_next, hn_f);
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&HC_PREFILL_DOWN_CONTRACT, .metal, &bad_hn, @bitCast(graphs.SUPPORTED_EPS_BITS)));
}
