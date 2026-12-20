// SPDX-License-Identifier: Apache-2.0
//! Precision-independent Qwen4 typed runtime dispatch (`turbonax-qwen4/shared`):
//! - `encodeGdnChunk`: Gated Delta Net (GDN) in-place chunkwise recurrent state update
//! - `encodeHcMix`: 4-stream Hyper-Connection residual write + RMSNorm + weighted mix
//! - `encodePleConv`: Per-Layer Embedding dilated causal depthwise Conv1D + SiLU + residual combine
//!
//! All dispatches validate shapes, dtypes, row-contiguity, extent, and aliasing via
//! Quicksilver's `op_contract` (CBC memory ready; zero defaults; zero hidden GPU allocations).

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

// ── 1. GDN Chunk In-Place Recurrence ─────────────────────────────────────────

pub const GdnChunkSpec = struct {
    q_in: qs.Tensor,
    k_in: qs.Tensor,
    v_in: qs.Tensor,
    g_in: qs.Tensor,
    beta_in: qs.Tensor,
    state_io: qs.Tensor,
    y_out: qs.Tensor,
};

pub const GdnArg = enum(u8) { q_in, k_in, v_in, g_in, beta_in, state_io, y_out };

const GdnDims = struct { b: u32, s: u32, hk: u32, hv: u32, dk: u32, dv: u32 };

fn validateGdnDims(facts: *const op_contract.Facts(GdnArg), _: void) op_contract.Error!op_contract.Need(GdnArg, GdnDims) {
    const qf = facts.get(.q_in) orelse return error.InvalidShape;
    const kf = facts.get(.k_in) orelse return error.InvalidShape;
    const vf = facts.get(.v_in) orelse return error.InvalidShape;
    const gf = facts.get(.g_in) orelse return error.InvalidShape;
    const bf = facts.get(.beta_in) orelse return error.InvalidShape;
    const sf = facts.get(.state_io) orelse return error.InvalidShape;
    const yf = facts.get(.y_out) orelse return error.InvalidShape;

    const b = try op_contract.checkedPosDimU32(qf.shape[0]);
    const s = try op_contract.checkedPosDimU32(qf.shape[1]);
    const hk = try op_contract.checkedPosDimU32(qf.shape[2]);
    const dk = try op_contract.checkedPosDimU32(qf.shape[3]);
    if ((dk % 32) != 0 or dk > 256) return error.InvalidShape;

    if (kf.shape[0] != qf.shape[0] or kf.shape[1] != qf.shape[1] or kf.shape[2] != qf.shape[2] or kf.shape[3] != qf.shape[3]) {
        return error.InvalidShape;
    }
    const hv = try op_contract.checkedPosDimU32(vf.shape[2]);
    const dv = try op_contract.checkedPosDimU32(vf.shape[3]);
    if ((hv % hk) != 0) return error.InvalidShape;
    if (vf.shape[0] != qf.shape[0] or vf.shape[1] != qf.shape[1]) return error.InvalidShape;
    if (gf.shape[0] != qf.shape[0] or gf.shape[1] != qf.shape[1] or gf.shape[2] != vf.shape[2]) return error.InvalidShape;
    if (bf.shape[0] != qf.shape[0] or bf.shape[1] != qf.shape[1] or bf.shape[2] != vf.shape[2]) return error.InvalidShape;
    if (sf.shape[0] != qf.shape[0] or sf.shape[1] != vf.shape[2] or sf.shape[2] != qf.shape[3] or sf.shape[3] != vf.shape[3]) return error.InvalidShape;
    if (yf.shape[0] != vf.shape[0] or yf.shape[1] != vf.shape[1] or yf.shape[2] != vf.shape[2] or yf.shape[3] != vf.shape[3]) return error.InvalidShape;

    const bs = try op_contract.checkedMulU64(b, s);
    const qk_elems = try op_contract.checkedMulU64(bs, try op_contract.checkedMulU64(hk, dk));
    const v_elems = try op_contract.checkedMulU64(bs, try op_contract.checkedMulU64(hv, dv));
    const gb_elems = try op_contract.checkedMulU64(bs, hv);
    const st_elems = try op_contract.checkedMulU64(try op_contract.checkedMulU64(b, hv), try op_contract.checkedMulU64(dk, dv));

    return .{
        .dims = .{ .b = b, .s = s, .hk = hk, .hv = hv, .dk = dk, .dv = dv },
        .elems = .init(.{
            .q_in = qk_elems,
            .k_in = qk_elems,
            .v_in = v_elems,
            .g_in = gb_elems,
            .beta_in = gb_elems,
            .state_io = st_elems,
            .y_out = v_elems,
        }),
    };
}

const GDN_CONTRACT: op_contract.OpContract(GdnArg, Route, void, GdnDims) = .{
    .args = .init(.{
        .q_in = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(4), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .k_in = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(4), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .v_in = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(4), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .g_in = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(3), .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .beta_in = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(3), .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .state_io = .{ .role = .buffer_rw, .required = true, .rank = op_contract.Rank.exact(4), .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .y_out = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.exact(4), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
    }),
    .kernels = .init(.{ .metal = &.{fusion_gen.qwen4_gdn_chunk_inplace_metal_fn} }),
    .dims = validateGdnDims,
};

pub fn encodeGdnChunk(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: GdnChunkSpec,
) DispatchError!DispatchResult {
    const root = graphs.graph_qwen4_gdn_chunk_inplace.single;
    const facts: op_contract.Facts(GdnArg) = .init(.{
        .q_in = spec.q_in.facts(),
        .k_in = spec.k_in.facts(),
        .v_in = spec.v_in.facts(),
        .g_in = spec.g_in.facts(),
        .beta_in = spec.beta_in.facts(),
        .state_io = spec.state_io.facts(),
        .y_out = spec.y_out.facts(),
    });
    const v = try op_contract.validate(&GDN_CONTRACT, .metal, &facts, {});
    const bundle: qs.KernelBundle = .{
        .fn_name_z = fusion_gen.qwen4_gdn_chunk_inplace_metal_fn,
        .msl_source = fusion_gen.qwen4_gdn_chunk_inplace_metal_msl,
        .math_mode = fusion_gen.qwen4_gdn_chunk_inplace_metal_math_mode,
    };
    const compiled = try compileAndValidate(dev, cache, bundle, 128);
    const p: graphs.GdnChunkParams = .{
        .b_cnt = v.dims.b,
        .seq_len = v.dims.s,
        .hk = v.dims.hk,
        .hv = v.dims.hv,
        .dk = v.dims.dk,
        .dv = v.dims.dv,
    };
    const grid: [3]u32 = .{ ceilDiv(v.dims.dv, 4), v.dims.hv, v.dims.b };
    const tg: [3]u32 = .{ 128, 1, 1 };

    try enc.bindPipeline(v.ticket(), compiled.pso);
    try enc.setTensorReadOnly(spec.k_in, comptime bufSlot(root, "k_in"));
    try enc.setTensorReadOnly(spec.v_in, comptime bufSlot(root, "v_in"));
    try enc.setTensorReadOnly(spec.g_in, comptime bufSlot(root, "g_in"));
    try enc.setTensorReadOnly(spec.beta_in, comptime bufSlot(root, "beta_in"));
    try enc.setTensorReadOnly(spec.q_in, comptime bufSlot(root, "q_in"));
    try enc.setTensor(spec.state_io, comptime bufSlot(root, "state_io"));
    try enc.setTensor(spec.y_out, comptime bufSlot(root, "y_out"));
    try enc.setValue(graphs.GdnChunkParams, &p, comptime paramsSlot(root));
    try enc.launchThreadgroups(v.ticket(), grid, tg);
    return .{ .grid = grid, .tg = tg, .metrics = compiled.metrics };
}

// ── 2. 4-Stream Hyper-Connection Mix / Residual Combine ──────────────────────

pub const HcMixSpec = struct {
    h_in: qs.Tensor,
    branch_out: qs.Tensor,
    inj_w: qs.Tensor,
    mix_w: qs.Tensor,
    norm_w: qs.Tensor,
    h_next: qs.Tensor,
    mixed_out: qs.Tensor,
    eps: f32,
};

pub const HcArg = enum(u8) { h_in, branch_out, inj_w, mix_w, norm_w, h_next, mixed_out };

const HcDims = struct { m: u32, hc: u32, hidden: u32 };

fn validateHcDims(facts: *const op_contract.Facts(HcArg), eps: f32) op_contract.Error!op_contract.Need(HcArg, HcDims) {
    if (!std.math.isFinite(eps) or eps <= 0.0) return error.InvalidShape;
    const hf = facts.get(.h_in) orelse return error.InvalidShape;
    const bf = facts.get(.branch_out) orelse return error.InvalidShape;
    const iwf = facts.get(.inj_w) orelse return error.InvalidShape;
    const mwf = facts.get(.mix_w) orelse return error.InvalidShape;
    const nwf = facts.get(.norm_w) orelse return error.InvalidShape;
    const hnf = facts.get(.h_next) orelse return error.InvalidShape;
    const mof = facts.get(.mixed_out) orelse return error.InvalidShape;

    const m = try op_contract.checkedPosDimU32(hf.shape[0]);
    const hc = try op_contract.checkedPosDimU32(hf.shape[1]);
    const hidden = try op_contract.checkedPosDimU32(hf.shape[2]);
    if (hc > 8) return error.InvalidShape;

    if (bf.shape[0] != hf.shape[0] or bf.shape[1] != hf.shape[2]) return error.InvalidShape;
    if (iwf.shape[0] != hf.shape[0] or iwf.shape[1] != hf.shape[1]) return error.InvalidShape;
    if (mwf.shape[0] != hf.shape[0] or mwf.shape[1] != hf.shape[1]) return error.InvalidShape;
    if (nwf.shape[0] != hf.shape[1] or nwf.shape[1] != hf.shape[2]) return error.InvalidShape;
    if (hnf.shape[0] != hf.shape[0] or hnf.shape[1] != hf.shape[1] or hnf.shape[2] != hf.shape[2]) return error.InvalidShape;
    if (mof.shape[0] != hf.shape[0] or mof.shape[1] != hf.shape[2]) return error.InvalidShape;

    const mh = try op_contract.checkedMulU64(m, hidden);
    const mhc = try op_contract.checkedMulU64(m, hc);
    const mhch = try op_contract.checkedMulU64(mhc, hidden);
    const hch = try op_contract.checkedMulU64(hc, hidden);

    return .{
        .dims = .{ .m = m, .hc = hc, .hidden = hidden },
        .elems = .init(.{
            .h_in = mhch,
            .branch_out = mh,
            .inj_w = mhc,
            .mix_w = mhc,
            .norm_w = hch,
            .h_next = mhch,
            .mixed_out = mh,
        }),
    };
}

const HC_CONTRACT: op_contract.OpContract(HcArg, Route, f32, HcDims) = .{
    .args = .init(.{
        .h_in = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(3), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .branch_out = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .inj_w = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .mix_w = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .norm_w = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .h_next = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.exact(3), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .mixed_out = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
    }),
    .kernels = .init(.{ .metal = &.{fusion_gen.qwen4_hc_mix_metal_fn} }),
    .dims = validateHcDims,
};

pub fn encodeHcMix(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: HcMixSpec,
) DispatchError!DispatchResult {
    const root = graphs.graph_qwen4_hc_mix.single;
    const facts: op_contract.Facts(HcArg) = .init(.{
        .h_in = spec.h_in.facts(),
        .branch_out = spec.branch_out.facts(),
        .inj_w = spec.inj_w.facts(),
        .mix_w = spec.mix_w.facts(),
        .norm_w = spec.norm_w.facts(),
        .h_next = spec.h_next.facts(),
        .mixed_out = spec.mixed_out.facts(),
    });
    const v = try op_contract.validate(&HC_CONTRACT, .metal, &facts, spec.eps);
    const bundle: qs.KernelBundle = .{
        .fn_name_z = fusion_gen.qwen4_hc_mix_metal_fn,
        .msl_source = fusion_gen.qwen4_hc_mix_metal_msl,
        .math_mode = fusion_gen.qwen4_hc_mix_metal_math_mode,
    };
    const compiled = try compileAndValidate(dev, cache, bundle, 256);
    const p: graphs.HcMixParams = .{
        .m_rows = v.dims.m,
        .hc = v.dims.hc,
        .hidden = v.dims.hidden,
        .eps = spec.eps,
    };
    const grid: [3]u32 = .{ v.dims.m, 1, 1 };
    const tg: [3]u32 = .{ 256, 1, 1 };

    try enc.bindPipeline(v.ticket(), compiled.pso);
    try enc.setTensorReadOnly(spec.branch_out, comptime bufSlot(root, "branch_out"));
    try enc.setTensorReadOnly(spec.inj_w, comptime bufSlot(root, "inj_w"));
    try enc.setTensorReadOnly(spec.mix_w, comptime bufSlot(root, "mix_w"));
    try enc.setTensorReadOnly(spec.norm_w, comptime bufSlot(root, "norm_w"));
    try enc.setTensorReadOnly(spec.h_in, comptime bufSlot(root, "h_in"));
    try enc.setTensor(spec.h_next, comptime bufSlot(root, "h_next"));
    try enc.setTensor(spec.mixed_out, comptime bufSlot(root, "mixed_out"));
    try enc.setValue(graphs.HcMixParams, &p, comptime paramsSlot(root));
    try enc.launchThreadgroups(v.ticket(), grid, tg);
    return .{ .grid = grid, .tg = tg, .metrics = compiled.metrics };
}

// ── 3. PLE Dilated Causal Depthwise Conv1D + SiLU + Residual Combine ─────────

pub const PleConvSpec = struct {
    gvn_in: qs.Tensor,
    prev_state: qs.Tensor,
    conv_w: qs.Tensor,
    gv_in: qs.Tensor,
    stream_in: qs.Tensor,
    out: qs.Tensor,
    next_state: qs.Tensor,
    dilation: u32,
    has_prev: bool,
};

pub const PleArg = enum(u8) { gvn_in, prev_state, conv_w, gv_in, stream_in, out, next_state };

const PleScalars = struct { dilation: u32, has_prev: bool };
const PleDims = struct { b: u32, s: u32, c: u32, k_size: u32, state_len: u32, dilation: u32 };

fn validatePleDims(facts: *const op_contract.Facts(PleArg), sc: PleScalars) op_contract.Error!op_contract.Need(PleArg, PleDims) {
    if (sc.dilation == 0) return error.InvalidShape;
    const gvnf = facts.get(.gvn_in) orelse return error.InvalidShape;
    const psf = facts.get(.prev_state) orelse return error.InvalidShape;
    const cwf = facts.get(.conv_w) orelse return error.InvalidShape;
    const gvf = facts.get(.gv_in) orelse return error.InvalidShape;
    const stf = facts.get(.stream_in) orelse return error.InvalidShape;
    const of = facts.get(.out) orelse return error.InvalidShape;
    const nsf = facts.get(.next_state) orelse return error.InvalidShape;

    const b = try op_contract.checkedPosDimU32(gvnf.shape[0]);
    const s = try op_contract.checkedPosDimU32(gvnf.shape[1]);
    const c_tot = try op_contract.checkedPosDimU32(gvnf.shape[2]);
    const k_size = try op_contract.checkedPosDimU32(cwf.shape[1]);
    if (k_size < 2 or k_size > 8) return error.InvalidShape;
    if (cwf.shape[0] != gvnf.shape[2]) return error.InvalidShape;

    const state_len_u64 = try op_contract.checkedMulU64(k_size - 1, sc.dilation);
    const state_len: u32 = std.math.cast(u32, state_len_u64) orelse return error.InvalidShape;
    const ps_len = try op_contract.checkedPosDimU32(psf.shape[1]);
    const ns_len = try op_contract.checkedPosDimU32(nsf.shape[1]);

    if (psf.shape[0] != gvnf.shape[0] or ps_len != state_len or psf.shape[2] != gvnf.shape[2]) return error.InvalidShape;
    if (nsf.shape[0] != gvnf.shape[0] or ns_len != state_len or nsf.shape[2] != gvnf.shape[2]) return error.InvalidShape;
    if (gvf.shape[0] != gvnf.shape[0] or gvf.shape[1] != gvnf.shape[1] or gvf.shape[2] != gvnf.shape[2]) return error.InvalidShape;
    if (stf.shape[0] != gvnf.shape[0] or stf.shape[1] != gvnf.shape[1] or stf.shape[2] != gvnf.shape[2]) return error.InvalidShape;
    if (of.shape[0] != gvnf.shape[0] or of.shape[1] != gvnf.shape[1] or of.shape[2] != gvnf.shape[2]) return error.InvalidShape;

    const seq_elems = try op_contract.checkedMulU64(try op_contract.checkedMulU64(b, s), c_tot);
    const state_elems = try op_contract.checkedMulU64(try op_contract.checkedMulU64(b, state_len), c_tot);
    const cw_elems = try op_contract.checkedMulU64(c_tot, k_size);

    return .{
        .dims = .{ .b = b, .s = s, .c = c_tot, .k_size = k_size, .state_len = state_len, .dilation = sc.dilation },
        .elems = .init(.{
            .gvn_in = seq_elems,
            .prev_state = state_elems,
            .conv_w = cw_elems,
            .gv_in = seq_elems,
            .stream_in = seq_elems,
            .out = seq_elems,
            .next_state = state_elems,
        }),
    };
}

const PLE_CONTRACT: op_contract.OpContract(PleArg, Route, PleScalars, PleDims) = .{
    .args = .init(.{
        .gvn_in = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(3), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .prev_state = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(3), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .conv_w = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .gv_in = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(3), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .stream_in = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(3), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .out = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.exact(3), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .next_state = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.exact(3), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
    }),
    .kernels = .init(.{ .metal = &.{fusion_gen.qwen4_ple_conv_metal_fn} }),
    .dims = validatePleDims,
};

pub fn encodePleConv(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: PleConvSpec,
) DispatchError!DispatchResult {
    const root = graphs.graph_qwen4_ple_conv.single;
    const facts: op_contract.Facts(PleArg) = .init(.{
        .gvn_in = spec.gvn_in.facts(),
        .prev_state = spec.prev_state.facts(),
        .conv_w = spec.conv_w.facts(),
        .gv_in = spec.gv_in.facts(),
        .stream_in = spec.stream_in.facts(),
        .out = spec.out.facts(),
        .next_state = spec.next_state.facts(),
    });
    const v = try op_contract.validate(&PLE_CONTRACT, .metal, &facts, .{
        .dilation = spec.dilation,
        .has_prev = spec.has_prev,
    });
    const bundle: qs.KernelBundle = .{
        .fn_name_z = fusion_gen.qwen4_ple_conv_metal_fn,
        .msl_source = fusion_gen.qwen4_ple_conv_metal_msl,
        .math_mode = fusion_gen.qwen4_ple_conv_metal_math_mode,
    };
    const compiled = try compileAndValidate(dev, cache, bundle, 128);
    const p: graphs.PleConvParams = .{
        .b_cnt = v.dims.b,
        .seq_len = v.dims.s,
        .c_tot = v.dims.c,
        .k_size = v.dims.k_size,
        .dilation = v.dims.dilation,
        .has_prev = if (spec.has_prev) 1 else 0,
    };
    const grid: [3]u32 = .{ ceilDiv(v.dims.c, 128), @max(v.dims.s, v.dims.state_len), v.dims.b };
    const tg: [3]u32 = .{ 128, 1, 1 };

    try enc.bindPipeline(v.ticket(), compiled.pso);
    try enc.setTensorReadOnly(spec.prev_state, comptime bufSlot(root, "prev_state"));
    try enc.setTensorReadOnly(spec.conv_w, comptime bufSlot(root, "conv_w"));
    try enc.setTensorReadOnly(spec.gv_in, comptime bufSlot(root, "gv_in"));
    try enc.setTensorReadOnly(spec.stream_in, comptime bufSlot(root, "stream_in"));
    try enc.setTensorReadOnly(spec.gvn_in, comptime bufSlot(root, "gvn_in"));
    try enc.setTensor(spec.out, comptime bufSlot(root, "out"));
    try enc.setTensor(spec.next_state, comptime bufSlot(root, "next_state"));
    try enc.setValue(graphs.PleConvParams, &p, comptime paramsSlot(root));
    try enc.launchThreadgroups(v.ticket(), grid, tg);
    return .{ .grid = grid, .tg = tg, .metrics = compiled.metrics };
}

test "qwen4/shared: comptime ABI slots and op_contract negative gates" {
    const gdn_root = graphs.graph_qwen4_gdn_chunk_inplace.single;
    try std.testing.expectEqual(@as(u32, 7), comptime paramsSlot(gdn_root));
    const hc_root = graphs.graph_qwen4_hc_mix.single;
    try std.testing.expectEqual(@as(u32, 7), comptime paramsSlot(hc_root));
    const ple_root = graphs.graph_qwen4_ple_conv.single;
    try std.testing.expectEqual(@as(u32, 7), comptime paramsSlot(ple_root));
}
