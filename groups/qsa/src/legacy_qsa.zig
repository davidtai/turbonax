// SPDX-License-Identifier: Apache-2.0
//! Fail-closed Quicksilver CBC runtime dispatchers for the 6 legacy QSA plugin rows (`Package D`):
//!   - `encodeAttnPrefillQkvPrepBf16` (`L222`)
//!   - `encodeSmallSParts`            (`L353`)
//!   - `encodeTreeDecodeParts`        (`L275`, tree and linear modes)
//!   - `encodeSelectSplitLocal`       (`L351`)
//!   - `encodeSelectSplitMerge`       (`L352`)
//!   - `encodeDenseCausalNaxI8Paired` (`L760`)

const std = @import("std");
const qs = @import("quicksilver");
const fusion_gen = @import("turbonax_fusion_generated");
const lg = @import("legacy_qsa_graphs.zig");
const prep = @import("prep.zig");

const op_contract = qs.op_contract;

fn checkedStrideU32(s: i64) op_contract.Error!u32 {
    if (s < 0 or s > std.math.maxInt(u32)) return error.InvalidShape;
    return @intCast(s);
}

fn roContig(rank: u8, dt: op_contract.DType) op_contract.ArgContract(prep.Route) {
    return .{
        .role = .buffer_ro,
        .required = true,
        .rank = op_contract.Rank.exact(rank),
        .dtypes = op_contract.DTypeSet.only(dt),
        .dtype_as = null,
        .layout = .init(.{ .metal = .row_contiguous }),
        .extent = .exact,
        .in_place_with = null,
    };
}

fn roStrided(rank: u8, dt: op_contract.DType) op_contract.ArgContract(prep.Route) {
    return .{
        .role = .buffer_ro,
        .required = true,
        .rank = op_contract.Rank.exact(rank),
        .dtypes = op_contract.DTypeSet.only(dt),
        .dtype_as = null,
        .layout = .init(.{ .metal = .strided }),
        .extent = .at_least,
        .in_place_with = null,
    };
}

fn woContig(rank: u8, dt: op_contract.DType) op_contract.ArgContract(prep.Route) {
    return .{
        .role = .buffer_wo,
        .required = true,
        .rank = op_contract.Rank.exact(rank),
        .dtypes = op_contract.DTypeSet.only(dt),
        .dtype_as = null,
        .layout = .init(.{ .metal = .row_contiguous }),
        .extent = .exact,
        .in_place_with = null,
    };
}

// ── 1. encodeAttnPrefillQkvPrepBf16 (`L222`) ────────────────────────────────

pub const AttnPrefillQkvPrepBf16Spec = struct {
    q_proj: qs.Tensor, // [1, S, HQ * 512] bf16 (possibly strided)
    k_proj: qs.Tensor, // [1, S, HK * 256] bf16 (possibly strided)
    v_proj: qs.Tensor, // [1, S, HK * 256] bf16 (possibly strided)
    qw: qs.Tensor, // [256] bf16
    kw: qs.Tensor, // [256] bf16
    oq: qs.Tensor, // [1, HQ, S, 256] bf16
    ok: qs.Tensor, // [1, HK, S, 256] bf16
    ov: qs.Tensor, // [1, HK, S, 256] bf16
    offset: i32,
    rope_dim: u32,
    rope_theta: f32,
    eps: f32,
};

pub const QkvPrepArg = enum(u8) { q_proj, k_proj, v_proj, qw, kw, oq, ok, ov };
pub const QkvPrepOpts = struct { rope_dim: u32, rope_theta: f32, eps: f32 };
pub const QkvPrepDims = struct {
    seq_len: u32,
    hq: u32,
    hk: u32,
    q_s1: u32,
    q_s2: u32,
    k_s1: u32,
    k_s2: u32,
    v_s1: u32,
    v_s2: u32,
    qw_s0: u32,
    kw_s0: u32,
};

fn validateQkvPrepDims(
    facts: *const op_contract.Facts(QkvPrepArg),
    opts: QkvPrepOpts,
) op_contract.Error!op_contract.Need(QkvPrepArg, QkvPrepDims) {
    if (opts.rope_dim > lg.HEAD_DIM or (opts.rope_dim & 1) != 0) return error.InvalidShape;
    if (opts.rope_dim > 0 and !(opts.rope_theta > 0.0 and std.math.isFinite(opts.rope_theta))) return error.InvalidShape;
    if (!(opts.eps >= 0.0 and std.math.isFinite(opts.eps))) return error.InvalidShape;

    const qpf = facts.get(.q_proj) orelse return error.InvalidShape;
    const kpf = facts.get(.k_proj) orelse return error.InvalidShape;
    const vpf = facts.get(.v_proj) orelse return error.InvalidShape;
    const qwf = facts.get(.qw) orelse return error.InvalidShape;
    const kwf = facts.get(.kw) orelse return error.InvalidShape;
    const oqf = facts.get(.oq) orelse return error.InvalidShape;
    const okf = facts.get(.ok) orelse return error.InvalidShape;
    const ovf = facts.get(.ov) orelse return error.InvalidShape;

    if (qpf.shape[0] != 1 or kpf.shape[0] != 1 or vpf.shape[0] != 1 or
        oqf.shape[0] != 1 or okf.shape[0] != 1 or ovf.shape[0] != 1) return error.InvalidShape;
    const seq_len = try op_contract.checkedPosDimU32(qpf.shape[1]);
    const hq = try op_contract.checkedPosDimU32(oqf.shape[1]);
    const hk = try op_contract.checkedPosDimU32(okf.shape[1]);
    if (qpf.shape[2] < @as(i32, @intCast(hq * 512))) return error.InvalidShape;
    if (kpf.shape[1] != seq_len or kpf.shape[2] < @as(i32, @intCast(hk * 256))) return error.InvalidShape;
    if (vpf.shape[1] != seq_len or vpf.shape[2] < @as(i32, @intCast(hk * 256))) return error.InvalidShape;
    if (qwf.shape[0] != lg.HEAD_DIM or kwf.shape[0] != lg.HEAD_DIM) return error.InvalidShape;
    if (oqf.shape[2] != seq_len or oqf.shape[3] != lg.HEAD_DIM) return error.InvalidShape;
    if (okf.shape[2] != seq_len or okf.shape[3] != lg.HEAD_DIM) return error.InvalidShape;
    if (ovf.shape[1] != hk or ovf.shape[2] != seq_len or ovf.shape[3] != lg.HEAD_DIM) return error.InvalidShape;
    if (qpf.strides[1] < 0 or qpf.strides[2] < 0 or kpf.strides[1] < 0 or kpf.strides[2] < 0 or
        vpf.strides[1] < 0 or vpf.strides[2] < 0 or qwf.strides[0] < 0 or kwf.strides[0] < 0) return error.InvalidShape;

    return .{
        .dims = .{
            .seq_len = seq_len,
            .hq = hq,
            .hk = hk,
            .q_s1 = try checkedStrideU32(qpf.strides[1]),
            .q_s2 = try checkedStrideU32(qpf.strides[2]),
            .k_s1 = try checkedStrideU32(kpf.strides[1]),
            .k_s2 = try checkedStrideU32(kpf.strides[2]),
            .v_s1 = try checkedStrideU32(vpf.strides[1]),
            .v_s2 = try checkedStrideU32(vpf.strides[2]),
            .qw_s0 = try checkedStrideU32(qwf.strides[0]),
            .kw_s0 = try checkedStrideU32(kwf.strides[0]),
        },
        .elems = .init(.{
            .q_proj = @as(u64, seq_len) * hq * 512,
            .k_proj = @as(u64, seq_len) * hk * 256,
            .v_proj = @as(u64, seq_len) * hk * 256,
            .qw = lg.HEAD_DIM,
            .kw = lg.HEAD_DIM,
            .oq = @as(u64, hq) * seq_len * lg.HEAD_DIM,
            .ok = @as(u64, hk) * seq_len * lg.HEAD_DIM,
            .ov = @as(u64, hk) * seq_len * lg.HEAD_DIM,
        }),
    };
}

pub const QKV_PREP_BF16_CONTRACT: op_contract.OpContract(QkvPrepArg, prep.Route, QkvPrepOpts, QkvPrepDims) = .{
    .args = .init(.{
        .q_proj = roStrided(3, .bfloat16),
        .k_proj = roStrided(3, .bfloat16),
        .v_proj = roStrided(3, .bfloat16),
        .qw = roStrided(1, .bfloat16),
        .kw = roStrided(1, .bfloat16),
        .oq = woContig(4, .bfloat16),
        .ok = woContig(4, .bfloat16),
        .ov = woContig(4, .bfloat16),
    }),
    .kernels = .init(.{ .metal = &.{fusion_gen.qsa_attn_prefill_qkv_prep_bf16_metal_fn} }),
    .dims = validateQkvPrepDims,
};

pub fn encodeAttnPrefillQkvPrepBf16(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: AttnPrefillQkvPrepBf16Spec,
) prep.DispatchError!prep.DispatchResult {
    if (dev.vt.kind != .metal) return error.UnsupportedOperation;
    const facts: op_contract.Facts(QkvPrepArg) = .init(.{
        .q_proj = spec.q_proj.facts(),
        .k_proj = spec.k_proj.facts(),
        .v_proj = spec.v_proj.facts(),
        .qw = spec.qw.facts(),
        .kw = spec.kw.facts(),
        .oq = spec.oq.facts(),
        .ok = spec.ok.facts(),
        .ov = spec.ov.facts(),
    });
    const v = try op_contract.validate(&QKV_PREP_BF16_CONTRACT, .metal, &facts, .{
        .rope_dim = spec.rope_dim,
        .rope_theta = spec.rope_theta,
        .eps = spec.eps,
    });
    const bundle: qs.KernelBundle = .{
        .fn_name_z = fusion_gen.qsa_attn_prefill_qkv_prep_bf16_metal_fn,
        .msl_source = fusion_gen.qsa_attn_prefill_qkv_prep_bf16_metal_msl,
        .math_mode = fusion_gen.qsa_attn_prefill_qkv_prep_bf16_metal_math_mode,
    };
    const pso = try cache.getOrCompileBundle(dev, bundle);
    if (pso.simd_width != prep.SIMD_WIDTH or pso.max_tg_threads < 32) return error.OccupancyFloorFailed;

    const root = lg.graph_qsa_attn_prefill_qkv_prep_bf16.single;
    const p: lg.AttnPrefillQkvPrepBf16Params = .{
        .seq_len = v.dims.seq_len,
        .offset = spec.offset,
        .rope_dim = spec.rope_dim,
        .rope_theta = spec.rope_theta,
        .eps = spec.eps,
        .hq = v.dims.hq,
        .hk = v.dims.hk,
        .q_s1 = v.dims.q_s1,
        .q_s2 = v.dims.q_s2,
        .k_s1 = v.dims.k_s1,
        .k_s2 = v.dims.k_s2,
        .v_s1 = v.dims.v_s1,
        .v_s2 = v.dims.v_s2,
        .qw_s0 = v.dims.qw_s0,
        .kw_s0 = v.dims.kw_s0,
    };
    const grid = [3]u32{ (v.dims.hq + 2 * v.dims.hk) * v.dims.seq_len, 1, 1 };
    const tg = [3]u32{ 32, 1, 1 };
    try enc.bindPipeline(v.ticket(), pso);
    try enc.setTensorReadOnly(spec.q_proj, comptime prep.bufSlot(root, "q_proj"));
    try enc.setTensorReadOnly(spec.k_proj, comptime prep.bufSlot(root, "k_proj"));
    try enc.setTensorReadOnly(spec.v_proj, comptime prep.bufSlot(root, "v_proj"));
    try enc.setTensorReadOnly(spec.qw, comptime prep.bufSlot(root, "qw"));
    try enc.setTensorReadOnly(spec.kw, comptime prep.bufSlot(root, "kw"));
    try enc.setTensor(spec.oq, comptime prep.bufSlot(root, "oq"));
    try enc.setTensor(spec.ok, comptime prep.bufSlot(root, "ok"));
    try enc.setTensor(spec.ov, comptime prep.bufSlot(root, "ov"));
    try enc.setValue(lg.AttnPrefillQkvPrepBf16Params, &p, comptime prep.paramsSlot(root));
    try enc.launchThreadgroups(v.ticket(), grid, tg);
    return .{
        .graph_name = "qsa_attn_prefill_qkv_prep_bf16",
        .grid = grid,
        .tg = tg,
        .metrics = .{
            .max_total_threads_per_threadgroup = pso.max_tg_threads,
            .thread_execution_width = pso.simd_width,
            .static_tg_memory_bytes = 512,
        },
    };
}

// ── 2. encodeSmallSParts (`L353`) ───────────────────────────────────────────

pub const SmallSPartsSpec = struct {
    q: qs.Tensor, // [1, Hq, qL, 256] bf16
    k: qs.Tensor, // [1, Hk, kL, 256] bf16
    v: qs.Tensor, // [1, Hk, kL, 256] bf16
    blocks: qs.Tensor, // [1, qL, KB] i32
    pacc: qs.Tensor, // [Hq, qL, 16, 256] f32
    pml: qs.Tensor, // [Hq, qL, 16, 2] f32
    offset: i32,
    ratio: u32,
    scale: f32,
};

pub const SmallSPartsArg = enum(u8) { q, k, v, blocks, pacc, pml };
pub const SmallSPartsOpts = struct { ratio: u32, scale: f32 };
pub const SmallSPartsDims = struct {
    q_len: u32,
    hq: u32,
    hk: u32,
    k_len: u32,
    kb: u32,
    q_s1: u32,
    q_s2: u32,
    q_s3: u32,
    k_s1: u32,
    k_s2: u32,
    k_s3: u32,
    v_s1: u32,
    v_s2: u32,
    v_s3: u32,
    bl_s1: u32,
    bl_s2: u32,
};

fn validateSmallSPartsDims(
    facts: *const op_contract.Facts(SmallSPartsArg),
    opts: SmallSPartsOpts,
) op_contract.Error!op_contract.Need(SmallSPartsArg, SmallSPartsDims) {
    if (opts.ratio == 0 or !std.math.isFinite(opts.scale)) return error.InvalidShape;
    const qf = facts.get(.q) orelse return error.InvalidShape;
    const kf = facts.get(.k) orelse return error.InvalidShape;
    const vf = facts.get(.v) orelse return error.InvalidShape;
    const bf = facts.get(.blocks) orelse return error.InvalidShape;
    const af = facts.get(.pacc) orelse return error.InvalidShape;
    const mf = facts.get(.pml) orelse return error.InvalidShape;
    if (qf.shape[0] != 1 or kf.shape[0] != 1 or vf.shape[0] != 1 or bf.shape[0] != 1) return error.InvalidShape;
    const hq = try op_contract.checkedPosDimU32(qf.shape[1]);
    const q_len = try op_contract.checkedPosDimU32(qf.shape[2]);
    const hk = try op_contract.checkedPosDimU32(kf.shape[1]);
    const k_len = try op_contract.checkedPosDimU32(kf.shape[2]);
    const kb = try op_contract.checkedPosDimU32(bf.shape[2]);
    if ((hq % hk) != 0 or hq / hk > 8) return error.InvalidShape;
    if (qf.shape[3] != lg.HEAD_DIM or kf.shape[3] != lg.HEAD_DIM or vf.shape[3] != lg.HEAD_DIM) return error.InvalidShape;
    if (vf.shape[1] != hk or vf.shape[2] != k_len or bf.shape[1] != q_len) return error.InvalidShape;
    if (af.shape[0] != hq or af.shape[1] != q_len or af.shape[2] != 16 or af.shape[3] != lg.HEAD_DIM) return error.InvalidShape;
    if (mf.shape[0] != hq or mf.shape[1] != q_len or mf.shape[2] != 16 or mf.shape[3] != 2) return error.InvalidShape;
    return .{
        .dims = .{
            .q_len = q_len,
            .hq = hq,
            .hk = hk,
            .k_len = k_len,
            .kb = kb,
            .q_s1 = try checkedStrideU32(qf.strides[1]),
            .q_s2 = try checkedStrideU32(qf.strides[2]),
            .q_s3 = try checkedStrideU32(qf.strides[3]),
            .k_s1 = try checkedStrideU32(kf.strides[1]),
            .k_s2 = try checkedStrideU32(kf.strides[2]),
            .k_s3 = try checkedStrideU32(kf.strides[3]),
            .v_s1 = try checkedStrideU32(vf.strides[1]),
            .v_s2 = try checkedStrideU32(vf.strides[2]),
            .v_s3 = try checkedStrideU32(vf.strides[3]),
            .bl_s1 = try checkedStrideU32(bf.strides[1]),
            .bl_s2 = try checkedStrideU32(bf.strides[2]),
        },
        .elems = .init(.{
            .q = @as(u64, hq) * q_len * lg.HEAD_DIM,
            .k = @as(u64, hk) * k_len * lg.HEAD_DIM,
            .v = @as(u64, hk) * k_len * lg.HEAD_DIM,
            .blocks = @as(u64, q_len) * kb,
            .pacc = @as(u64, hq) * q_len * 16 * lg.HEAD_DIM,
            .pml = @as(u64, hq) * q_len * 16 * 2,
        }),
    };
}

pub const SMALL_S_PARTS_CONTRACT: op_contract.OpContract(SmallSPartsArg, prep.Route, SmallSPartsOpts, SmallSPartsDims) = .{
    .args = .init(.{
        .q = roStrided(4, .bfloat16),
        .k = roStrided(4, .bfloat16),
        .v = roStrided(4, .bfloat16),
        .blocks = roStrided(3, .int32),
        .pacc = woContig(4, .float32),
        .pml = woContig(4, .float32),
    }),
    .kernels = .init(.{ .metal = &.{fusion_gen.qsa_small_s_parts_bf16_nsg1_bk16_ns16_metal_fn} }),
    .dims = validateSmallSPartsDims,
};

pub fn encodeSmallSParts(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: SmallSPartsSpec,
) prep.DispatchError!prep.DispatchResult {
    if (dev.vt.kind != .metal) return error.UnsupportedOperation;
    const facts: op_contract.Facts(SmallSPartsArg) = .init(.{
        .q = spec.q.facts(),
        .k = spec.k.facts(),
        .v = spec.v.facts(),
        .blocks = spec.blocks.facts(),
        .pacc = spec.pacc.facts(),
        .pml = spec.pml.facts(),
    });
    const v = try op_contract.validate(&SMALL_S_PARTS_CONTRACT, .metal, &facts, .{ .ratio = spec.ratio, .scale = spec.scale });
    const bundle: qs.KernelBundle = .{
        .fn_name_z = fusion_gen.qsa_small_s_parts_bf16_nsg1_bk16_ns16_metal_fn,
        .msl_source = fusion_gen.qsa_small_s_parts_bf16_nsg1_bk16_ns16_metal_msl,
        .math_mode = fusion_gen.qsa_small_s_parts_bf16_nsg1_bk16_ns16_metal_math_mode,
    };
    const pso = try cache.getOrCompileBundle(dev, bundle);
    if (pso.simd_width != prep.SIMD_WIDTH or pso.max_tg_threads < 32) return error.OccupancyFloorFailed;

    const root = lg.graph_qsa_small_s_parts_bf16_nsg1_bk16_ns16.single;
    const p: lg.SmallSPartsParams = .{
        .q_len = v.dims.q_len,
        .hq = v.dims.hq,
        .hk = v.dims.hk,
        .offset = spec.offset,
        .ratio = spec.ratio,
        .k_len = v.dims.k_len,
        .kb = v.dims.kb,
        .scale = spec.scale,
        .q_s1 = v.dims.q_s1,
        .q_s2 = v.dims.q_s2,
        .q_s3 = v.dims.q_s3,
        .k_s1 = v.dims.k_s1,
        .k_s2 = v.dims.k_s2,
        .k_s3 = v.dims.k_s3,
        .v_s1 = v.dims.v_s1,
        .v_s2 = v.dims.v_s2,
        .v_s3 = v.dims.v_s3,
        .bl_s1 = v.dims.bl_s1,
        .bl_s2 = v.dims.bl_s2,
    };
    const grid = [3]u32{ v.dims.q_len, v.dims.hk, 16 };
    const tg = [3]u32{ 32, 1, 1 };
    try enc.bindPipeline(v.ticket(), pso);
    try enc.setTensorReadOnly(spec.q, comptime prep.bufSlot(root, "q"));
    try enc.setTensorReadOnly(spec.k, comptime prep.bufSlot(root, "k"));
    try enc.setTensorReadOnly(spec.v, comptime prep.bufSlot(root, "v"));
    try enc.setTensorReadOnly(spec.blocks, comptime prep.bufSlot(root, "blocks"));
    try enc.setTensor(spec.pacc, comptime prep.bufSlot(root, "pacc"));
    try enc.setTensor(spec.pml, comptime prep.bufSlot(root, "pml"));
    try enc.setValue(lg.SmallSPartsParams, &p, comptime prep.paramsSlot(root));
    try enc.launchThreadgroups(v.ticket(), grid, tg);
    return .{
        .graph_name = "qsa_small_s_parts_bf16_nsg1_bk16_ns16",
        .grid = grid,
        .tg = tg,
        .metrics = .{
            .max_total_threads_per_threadgroup = pso.max_tg_threads,
            .thread_execution_width = pso.simd_width,
            .static_tg_memory_bytes = 12304,
        },
    };
}

// ── 3. encodeTreeDecodeParts (`L275`) ───────────────────────────────────────

pub const TreeDecodePartsSpec = struct {
    q: qs.Tensor, // [1, Hk*8, qL, 256] bf16
    hk: qs.Tensor, // [1, Hk, >=p0, 256] bf16
    hv: qs.Tensor, // [1, Hk, >=p0, 256] bf16
    nk: qs.Tensor, // [1, Hk, nkL, 256] bf16
    nv: qs.Tensor, // [1, Hk, nkL, 256] bf16
    blocks: qs.Tensor, // [1, qL, KB] i32
    anc_mask: qs.Tensor, // [>=qL] u32
    pacc: qs.Tensor, // [Hk*8, qL, ns, 256] f32
    pml: qs.Tensor, // [Hk*8, qL, ns, 2] f32
    p0: i32,
    ratio: u32,
    scale: f32,
    nb_blk_limit: i32 = 0,
    ns: u32,
    ch: u32 = 32,
    tree_mode: bool = true,
};

pub const TreeDecArg = enum(u8) { q, hk, hv, nk, nv, blocks, anc_mask, pacc, pml };
pub const TreeDecOpts = struct { p0: i32, ratio: u32, scale: f32, ns: u32, ch: u32, tree_mode: bool };
pub const TreeDecDims = struct {
    q_len: u32,
    hk_n: u32,
    nk_len: u32,
    kb: u32,
    q_s1: u32,
    q_s2: u32,
    q_s3: u32,
    hk_s1: u32,
    hk_s2: u32,
    hk_s3: u32,
    hv_s1: u32,
    hv_s2: u32,
    hv_s3: u32,
    nk_s1: u32,
    nk_s2: u32,
    nk_s3: u32,
    nv_s1: u32,
    nv_s2: u32,
    nv_s3: u32,
    bl_s1: u32,
    bl_s2: u32,
};

fn validateTreeDecDims(
    facts: *const op_contract.Facts(TreeDecArg),
    opts: TreeDecOpts,
) op_contract.Error!op_contract.Need(TreeDecArg, TreeDecDims) {
    if (opts.p0 < 0 or opts.ratio == 0 or opts.ns == 0 or opts.ch != 32) return error.InvalidShape;
    if (!std.math.isFinite(opts.scale)) return error.InvalidShape;
    const qf = facts.get(.q) orelse return error.InvalidShape;
    const hkf = facts.get(.hk) orelse return error.InvalidShape;
    const hvf = facts.get(.hv) orelse return error.InvalidShape;
    const nkf = facts.get(.nk) orelse return error.InvalidShape;
    const nvf = facts.get(.nv) orelse return error.InvalidShape;
    const bf = facts.get(.blocks) orelse return error.InvalidShape;
    const amf = facts.get(.anc_mask) orelse return error.InvalidShape;
    const af = facts.get(.pacc) orelse return error.InvalidShape;
    const mf = facts.get(.pml) orelse return error.InvalidShape;

    if (qf.shape[0] != 1 or hkf.shape[0] != 1 or hvf.shape[0] != 1 or nkf.shape[0] != 1 or nvf.shape[0] != 1 or bf.shape[0] != 1) return error.InvalidShape;
    const hq = try op_contract.checkedPosDimU32(qf.shape[1]);
    const q_len = try op_contract.checkedPosDimU32(qf.shape[2]);
    const hk_n = try op_contract.checkedPosDimU32(nkf.shape[1]);
    const nk_len = try op_contract.checkedPosDimU32(nkf.shape[2]);
    const kb = try op_contract.checkedPosDimU32(bf.shape[2]);
    if (hq != hk_n * 8) return error.InvalidShape;
    if (qf.shape[3] != lg.HEAD_DIM or hkf.shape[3] != lg.HEAD_DIM or hvf.shape[3] != lg.HEAD_DIM or
        nkf.shape[3] != lg.HEAD_DIM or nvf.shape[3] != lg.HEAD_DIM) return error.InvalidShape;
    if (hkf.shape[1] != hk_n or hvf.shape[1] != hk_n or nvf.shape[1] != hk_n or nvf.shape[2] != nk_len) return error.InvalidShape;
    if (bf.shape[1] != q_len) return error.InvalidShape;
    if (opts.tree_mode and amf.shape[0] < q_len) return error.InvalidShape;
    if (af.shape[0] != hq or af.shape[1] != q_len or af.shape[2] != opts.ns or af.shape[3] != lg.HEAD_DIM) return error.InvalidShape;
    if (mf.shape[0] != hq or mf.shape[1] != q_len or mf.shape[2] != opts.ns or mf.shape[3] != 2) return error.InvalidShape;

    return .{
        .dims = .{
            .q_len = q_len,
            .hk_n = hk_n,
            .nk_len = nk_len,
            .kb = kb,
            .q_s1 = try checkedStrideU32(qf.strides[1]),
            .q_s2 = try checkedStrideU32(qf.strides[2]),
            .q_s3 = try checkedStrideU32(qf.strides[3]),
            .hk_s1 = try checkedStrideU32(hkf.strides[1]),
            .hk_s2 = try checkedStrideU32(hkf.strides[2]),
            .hk_s3 = try checkedStrideU32(hkf.strides[3]),
            .hv_s1 = try checkedStrideU32(hvf.strides[1]),
            .hv_s2 = try checkedStrideU32(hvf.strides[2]),
            .hv_s3 = try checkedStrideU32(hvf.strides[3]),
            .nk_s1 = try checkedStrideU32(nkf.strides[1]),
            .nk_s2 = try checkedStrideU32(nkf.strides[2]),
            .nk_s3 = try checkedStrideU32(nkf.strides[3]),
            .nv_s1 = try checkedStrideU32(nvf.strides[1]),
            .nv_s2 = try checkedStrideU32(nvf.strides[2]),
            .nv_s3 = try checkedStrideU32(nvf.strides[3]),
            .bl_s1 = try checkedStrideU32(bf.strides[1]),
            .bl_s2 = try checkedStrideU32(bf.strides[2]),
        },
        .elems = .init(.{
            .q = @as(u64, hq) * q_len * lg.HEAD_DIM,
            .hk = @as(u64, hk_n) * @as(u64, @intCast(hkf.shape[2])) * lg.HEAD_DIM,
            .hv = @as(u64, hk_n) * @as(u64, @intCast(hvf.shape[2])) * lg.HEAD_DIM,
            .nk = @as(u64, hk_n) * nk_len * lg.HEAD_DIM,
            .nv = @as(u64, hk_n) * nk_len * lg.HEAD_DIM,
            .blocks = @as(u64, q_len) * kb,
            .anc_mask = @intCast(amf.shape[0]),
            .pacc = @as(u64, hq) * q_len * opts.ns * lg.HEAD_DIM,
            .pml = @as(u64, hq) * q_len * opts.ns * 2,
        }),
    };
}

pub const TREE_DEC_PARTS_CONTRACT: op_contract.OpContract(TreeDecArg, prep.Route, TreeDecOpts, TreeDecDims) = .{
    .args = .init(.{
        .q = roStrided(4, .bfloat16),
        .hk = roStrided(4, .bfloat16),
        .hv = roStrided(4, .bfloat16),
        .nk = roStrided(4, .bfloat16),
        .nv = roStrided(4, .bfloat16),
        .blocks = roStrided(3, .int32),
        .anc_mask = roStrided(1, .uint32),
        .pacc = woContig(4, .float32),
        .pml = woContig(4, .float32),
    }),
    .kernels = .init(.{
        .metal = &.{
            fusion_gen.qsa_tree_decode_parts_tree_bf16_metal_fn,
            fusion_gen.qsa_tree_decode_parts_linear_bf16_metal_fn,
        },
    }),
    .dims = validateTreeDecDims,
};

pub fn encodeTreeDecodeParts(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: TreeDecodePartsSpec,
) prep.DispatchError!prep.DispatchResult {
    if (dev.vt.kind != .metal) return error.UnsupportedOperation;
    const facts: op_contract.Facts(TreeDecArg) = .init(.{
        .q = spec.q.facts(),
        .hk = spec.hk.facts(),
        .hv = spec.hv.facts(),
        .nk = spec.nk.facts(),
        .nv = spec.nv.facts(),
        .blocks = spec.blocks.facts(),
        .anc_mask = spec.anc_mask.facts(),
        .pacc = spec.pacc.facts(),
        .pml = spec.pml.facts(),
    });
    const v = try op_contract.validate(&TREE_DEC_PARTS_CONTRACT, .metal, &facts, .{
        .p0 = spec.p0,
        .ratio = spec.ratio,
        .scale = spec.scale,
        .ns = spec.ns,
        .ch = spec.ch,
        .tree_mode = spec.tree_mode,
    });
    const bundle: qs.KernelBundle = if (spec.tree_mode) .{
        .fn_name_z = fusion_gen.qsa_tree_decode_parts_tree_bf16_metal_fn,
        .msl_source = fusion_gen.qsa_tree_decode_parts_tree_bf16_metal_msl,
        .math_mode = fusion_gen.qsa_tree_decode_parts_tree_bf16_metal_math_mode,
    } else .{
        .fn_name_z = fusion_gen.qsa_tree_decode_parts_linear_bf16_metal_fn,
        .msl_source = fusion_gen.qsa_tree_decode_parts_linear_bf16_metal_msl,
        .math_mode = fusion_gen.qsa_tree_decode_parts_linear_bf16_metal_math_mode,
    };
    const pso = try cache.getOrCompileBundle(dev, bundle);
    if (pso.simd_width != prep.SIMD_WIDTH or pso.max_tg_threads < 256) return error.OccupancyFloorFailed;

    const root = lg.graph_qsa_tree_decode_parts_tree_bf16.single;
    const p: lg.TreeDecodePartsParams = .{
        .q_len = v.dims.q_len,
        .nk_len = v.dims.nk_len,
        .p0 = spec.p0,
        .ratio = spec.ratio,
        .kb = v.dims.kb,
        .scale = spec.scale,
        .nb_blk_limit = spec.nb_blk_limit,
        .ns = spec.ns,
        .ch = spec.ch,
        .q_s1 = v.dims.q_s1,
        .q_s2 = v.dims.q_s2,
        .q_s3 = v.dims.q_s3,
        .hk_s1 = v.dims.hk_s1,
        .hk_s2 = v.dims.hk_s2,
        .hk_s3 = v.dims.hk_s3,
        .hv_s1 = v.dims.hv_s1,
        .hv_s2 = v.dims.hv_s2,
        .hv_s3 = v.dims.hv_s3,
        .nk_s1 = v.dims.nk_s1,
        .nk_s2 = v.dims.nk_s2,
        .nk_s3 = v.dims.nk_s3,
        .nv_s1 = v.dims.nv_s1,
        .nv_s2 = v.dims.nv_s2,
        .nv_s3 = v.dims.nv_s3,
        .bl_s1 = v.dims.bl_s1,
        .bl_s2 = v.dims.bl_s2,
    };
    const grid = [3]u32{ spec.ns, v.dims.hk_n, v.dims.q_len };
    const tg = [3]u32{ 256, 1, 1 };
    try enc.bindPipeline(v.ticket(), pso);
    try enc.setTensorReadOnly(spec.q, comptime prep.bufSlot(root, "q"));
    try enc.setTensorReadOnly(spec.hk, comptime prep.bufSlot(root, "hk"));
    try enc.setTensorReadOnly(spec.hv, comptime prep.bufSlot(root, "hv"));
    try enc.setTensorReadOnly(spec.nk, comptime prep.bufSlot(root, "nk"));
    try enc.setTensorReadOnly(spec.nv, comptime prep.bufSlot(root, "nv"));
    try enc.setTensorReadOnly(spec.blocks, comptime prep.bufSlot(root, "blocks"));
    try enc.setTensorReadOnly(spec.anc_mask, comptime prep.bufSlot(root, "anc_mask"));
    try enc.setTensor(spec.pacc, comptime prep.bufSlot(root, "pacc"));
    try enc.setTensor(spec.pml, comptime prep.bufSlot(root, "pml"));
    try enc.setValue(lg.TreeDecodePartsParams, &p, comptime prep.paramsSlot(root));
    try enc.launchThreadgroups(v.ticket(), grid, tg);
    return .{
        .graph_name = if (spec.tree_mode) "qsa_tree_decode_parts_tree_bf16" else "qsa_tree_decode_parts_linear_bf16",
        .grid = grid,
        .tg = tg,
        .metrics = .{
            .max_total_threads_per_threadgroup = pso.max_tg_threads,
            .thread_execution_width = pso.simd_width,
            .static_tg_memory_bytes = 8352,
        },
    };
}

// ── 4. encodeSelectSplitLocal (`L351`) & encodeSelectSplitMerge (`L352`) ────

pub const SelectSplitLocalSpec = struct {
    scores: qs.Tensor, // [1, seq_len, nb] f32
    local_ids: qs.Tensor, // [1, seq_len, n_groups * 512] i32
    offset: i32,
    ratio: u32,
    n_groups: u32,
};

pub const SelectSplitLocalArg = enum(u8) { scores, local_ids };
pub const SelectSplitLocalOpts = struct { ratio: u32, n_groups: u32 };
pub const SelectSplitLocalDims = struct { seq_len: u32, nb: u32 };

fn validateSelectSplitLocalDims(
    facts: *const op_contract.Facts(SelectSplitLocalArg),
    opts: SelectSplitLocalOpts,
) op_contract.Error!op_contract.Need(SelectSplitLocalArg, SelectSplitLocalDims) {
    if (opts.ratio == 0 or opts.n_groups == 0) return error.InvalidShape;
    const sf = facts.get(.scores) orelse return error.InvalidShape;
    const lf = facts.get(.local_ids) orelse return error.InvalidShape;
    if (sf.shape[0] != 1 or lf.shape[0] != 1) return error.InvalidShape;
    const seq_len = try op_contract.checkedPosDimU32(sf.shape[1]);
    const nb = try op_contract.checkedPosDimU32(sf.shape[2]);
    if (lf.shape[1] != seq_len or lf.shape[2] != @as(i32, @intCast(opts.n_groups * 512))) return error.InvalidShape;
    return .{
        .dims = .{ .seq_len = seq_len, .nb = nb },
        .elems = .init(.{
            .scores = @as(u64, seq_len) * nb,
            .local_ids = @as(u64, seq_len) * opts.n_groups * 512,
        }),
    };
}

pub const SELECT_SPLIT_LOCAL_CONTRACT: op_contract.OpContract(SelectSplitLocalArg, prep.Route, SelectSplitLocalOpts, SelectSplitLocalDims) = .{
    .args = .init(.{
        .scores = roContig(3, .float32),
        .local_ids = woContig(3, .int32),
    }),
    .kernels = .init(.{ .metal = &.{fusion_gen.qsa_select_split_local_f32_t512_k512_d8_metal_fn} }),
    .dims = validateSelectSplitLocalDims,
};

pub fn encodeSelectSplitLocal(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: SelectSplitLocalSpec,
) prep.DispatchError!prep.DispatchResult {
    if (dev.vt.kind != .metal) return error.UnsupportedOperation;
    const facts: op_contract.Facts(SelectSplitLocalArg) = .init(.{
        .scores = spec.scores.facts(),
        .local_ids = spec.local_ids.facts(),
    });
    const v = try op_contract.validate(&SELECT_SPLIT_LOCAL_CONTRACT, .metal, &facts, .{ .ratio = spec.ratio, .n_groups = spec.n_groups });
    const bundle: qs.KernelBundle = .{
        .fn_name_z = fusion_gen.qsa_select_split_local_f32_t512_k512_d8_metal_fn,
        .msl_source = fusion_gen.qsa_select_split_local_f32_t512_k512_d8_metal_msl,
        .math_mode = fusion_gen.qsa_select_split_local_f32_t512_k512_d8_metal_math_mode,
    };
    const pso = try cache.getOrCompileBundle(dev, bundle);
    if (pso.simd_width != prep.SIMD_WIDTH or pso.max_tg_threads < 512) return error.OccupancyFloorFailed;

    const root = lg.graph_qsa_select_split_local_f32_t512_k512_d8.single;
    const p: lg.SelectSplitParams = .{
        .seq_len = v.dims.seq_len,
        .nb = v.dims.nb,
        .offset = spec.offset,
        .ratio = spec.ratio,
        .n_groups = spec.n_groups,
        .nc = 0,
    };
    const grid = [3]u32{ spec.n_groups, v.dims.seq_len, 1 };
    const tg = [3]u32{ 512, 1, 1 };
    try enc.bindPipeline(v.ticket(), pso);
    try enc.setTensorReadOnly(spec.scores, comptime prep.bufSlot(root, "scores"));
    try enc.setTensor(spec.local_ids, comptime prep.bufSlot(root, "ids"));
    try enc.setValue(lg.SelectSplitParams, &p, comptime prep.paramsSlot(root));
    try enc.launchThreadgroups(v.ticket(), grid, tg);
    return .{
        .graph_name = "qsa_select_split_local_f32_t512_k512_d8",
        .grid = grid,
        .tg = tg,
        .metrics = .{
            .max_total_threads_per_threadgroup = pso.max_tg_threads,
            .thread_execution_width = pso.simd_width,
            .static_tg_memory_bytes = 3104,
        },
    };
}

pub const SelectSplitMergeSpec = struct {
    scores: qs.Tensor, // [1, seq_len, nb] f32
    local_ids: qs.Tensor, // [1, seq_len, nc] i32
    ids: qs.Tensor, // [1, seq_len, 512] i32
};

pub const SelectSplitMergeArg = enum(u8) { scores, local_ids, ids };
pub const SelectSplitMergeDims = struct { seq_len: u32, nb: u32, nc: u32 };

fn validateSelectSplitMergeDims(
    facts: *const op_contract.Facts(SelectSplitMergeArg),
    _: void,
) op_contract.Error!op_contract.Need(SelectSplitMergeArg, SelectSplitMergeDims) {
    const sf = facts.get(.scores) orelse return error.InvalidShape;
    const lf = facts.get(.local_ids) orelse return error.InvalidShape;
    const of = facts.get(.ids) orelse return error.InvalidShape;
    if (sf.shape[0] != 1 or lf.shape[0] != 1 or of.shape[0] != 1) return error.InvalidShape;
    const seq_len = try op_contract.checkedPosDimU32(sf.shape[1]);
    const nb = try op_contract.checkedPosDimU32(sf.shape[2]);
    const nc = try op_contract.checkedPosDimU32(lf.shape[2]);
    if (lf.shape[1] != seq_len or of.shape[1] != seq_len or of.shape[2] != 512) return error.InvalidShape;
    return .{
        .dims = .{ .seq_len = seq_len, .nb = nb, .nc = nc },
        .elems = .init(.{
            .scores = @as(u64, seq_len) * nb,
            .local_ids = @as(u64, seq_len) * nc,
            .ids = @as(u64, seq_len) * 512,
        }),
    };
}

pub const SELECT_SPLIT_MERGE_CONTRACT: op_contract.OpContract(SelectSplitMergeArg, prep.Route, void, SelectSplitMergeDims) = .{
    .args = .init(.{
        .scores = roContig(3, .float32),
        .local_ids = roContig(3, .int32),
        .ids = woContig(3, .int32),
    }),
    .kernels = .init(.{ .metal = &.{fusion_gen.qsa_select_split_merge_f32_t1024_k512_d8_metal_fn} }),
    .dims = validateSelectSplitMergeDims,
};

pub fn encodeSelectSplitMerge(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: SelectSplitMergeSpec,
) prep.DispatchError!prep.DispatchResult {
    if (dev.vt.kind != .metal) return error.UnsupportedOperation;
    const facts: op_contract.Facts(SelectSplitMergeArg) = .init(.{
        .scores = spec.scores.facts(),
        .local_ids = spec.local_ids.facts(),
        .ids = spec.ids.facts(),
    });
    const v = try op_contract.validate(&SELECT_SPLIT_MERGE_CONTRACT, .metal, &facts, {});
    const bundle: qs.KernelBundle = .{
        .fn_name_z = fusion_gen.qsa_select_split_merge_f32_t1024_k512_d8_metal_fn,
        .msl_source = fusion_gen.qsa_select_split_merge_f32_t1024_k512_d8_metal_msl,
        .math_mode = fusion_gen.qsa_select_split_merge_f32_t1024_k512_d8_metal_math_mode,
    };
    const pso = try cache.getOrCompileBundle(dev, bundle);
    if (pso.simd_width != prep.SIMD_WIDTH or pso.max_tg_threads < 1024) return error.OccupancyFloorFailed;

    const root = lg.graph_qsa_select_split_merge_f32_t1024_k512_d8.single;
    const p: lg.SelectSplitParams = .{
        .seq_len = v.dims.seq_len,
        .nb = v.dims.nb,
        .offset = 0,
        .ratio = 1,
        .n_groups = 1,
        .nc = v.dims.nc,
    };
    const grid = [3]u32{ 1, v.dims.seq_len, 1 };
    const tg = [3]u32{ 1024, 1, 1 };
    try enc.bindPipeline(v.ticket(), pso);
    try enc.setTensorReadOnly(spec.scores, comptime prep.bufSlot(root, "scores"));
    try enc.setTensorReadOnly(spec.local_ids, comptime prep.bufSlot(root, "local_ids"));
    try enc.setTensor(spec.ids, comptime prep.bufSlot(root, "ids"));
    try enc.setValue(lg.SelectSplitParams, &p, comptime prep.paramsSlot(root));
    try enc.launchThreadgroups(v.ticket(), grid, tg);
    return .{
        .graph_name = "qsa_select_split_merge_f32_t1024_k512_d8",
        .grid = grid,
        .tg = tg,
        .metrics = .{
            .max_total_threads_per_threadgroup = pso.max_tg_threads,
            .thread_execution_width = pso.simd_width,
            .static_tg_memory_bytes = 4128,
        },
    };
}

// ── 5. encodeDenseCausalNaxI8Paired (`L760`) ────────────────────────────────

pub const DenseCausalNaxI8PairedSpec = struct {
    q_q: qs.Tensor, // [1, Hk*8, qL, 256] i8
    q_s: qs.Tensor, // [Hk*8 * qL] f32
    k_q: qs.Tensor, // [1, Hk, kL, 256] i8
    k_s: qs.Tensor, // [Hk * kL] f32
    v_q: qs.Tensor, // [1, Hk, kL, 256] i8
    vm: qs.Tensor, // [1, Hk, 256] f32
    out: qs.Tensor, // [1, Hk*8, qL, 256] bf16
    offset: i32,
    scale: f32,
};

pub const DenseCausalArg = enum(u8) { q_q, q_s, k_q, k_s, v_q, vm, out };
pub const DenseCausalOpts = struct { offset: i32, scale: f32 };
pub const DenseCausalDims = struct { q_len: u32, hkv: u32, k_len: u32, vm_s1: u32, vm_s2: u32 };

fn validateDenseCausalDims(
    facts: *const op_contract.Facts(DenseCausalArg),
    opts: DenseCausalOpts,
) op_contract.Error!op_contract.Need(DenseCausalArg, DenseCausalDims) {
    if (opts.offset < 0 or !std.math.isFinite(opts.scale)) return error.InvalidShape;
    const qqf = facts.get(.q_q) orelse return error.InvalidShape;
    const qsf = facts.get(.q_s) orelse return error.InvalidShape;
    const kqf = facts.get(.k_q) orelse return error.InvalidShape;
    const ksf = facts.get(.k_s) orelse return error.InvalidShape;
    const vqf = facts.get(.v_q) orelse return error.InvalidShape;
    const vmf = facts.get(.vm) orelse return error.InvalidShape;
    const of = facts.get(.out) orelse return error.InvalidShape;

    if (qqf.shape[0] != 1 or kqf.shape[0] != 1 or vqf.shape[0] != 1 or vmf.shape[0] != 1 or of.shape[0] != 1) return error.InvalidShape;
    const hq = try op_contract.checkedPosDimU32(qqf.shape[1]);
    const q_len = try op_contract.checkedPosDimU32(qqf.shape[2]);
    const hkv = try op_contract.checkedPosDimU32(kqf.shape[1]);
    const k_len = try op_contract.checkedPosDimU32(kqf.shape[2]);
    if (hq != hkv * 8) return error.InvalidShape;
    if (@as(u64, @intCast(opts.offset)) + q_len > k_len) return error.InvalidShape;
    if (qqf.shape[3] != lg.HEAD_DIM or kqf.shape[3] != lg.HEAD_DIM or vqf.shape[3] != lg.HEAD_DIM or of.shape[3] != lg.HEAD_DIM) return error.InvalidShape;
    if (vqf.shape[1] != hkv or vqf.shape[2] != k_len) return error.InvalidShape;
    if (vmf.shape[1] != hkv or vmf.shape[2] != lg.HEAD_DIM) return error.InvalidShape;
    if (of.shape[1] != hq or of.shape[2] != q_len) return error.InvalidShape;
    if (qsf.shape[0] != @as(i32, @intCast(hq * q_len)) or ksf.shape[0] != @as(i32, @intCast(hkv * k_len))) return error.InvalidShape;
    return .{
        .dims = .{
            .q_len = q_len,
            .hkv = hkv,
            .k_len = k_len,
            .vm_s1 = try checkedStrideU32(vmf.strides[1]),
            .vm_s2 = try checkedStrideU32(vmf.strides[2]),
        },
        .elems = .init(.{
            .q_q = @as(u64, hq) * q_len * lg.HEAD_DIM,
            .q_s = @as(u64, hq) * q_len,
            .k_q = @as(u64, hkv) * k_len * lg.HEAD_DIM,
            .k_s = @as(u64, hkv) * k_len,
            .v_q = @as(u64, hkv) * k_len * lg.HEAD_DIM,
            .vm = @as(u64, hkv) * lg.HEAD_DIM,
            .out = @as(u64, hq) * q_len * lg.HEAD_DIM,
        }),
    };
}

pub const DENSE_CAUSAL_CONTRACT: op_contract.OpContract(DenseCausalArg, prep.Route, DenseCausalOpts, DenseCausalDims) = .{
    .args = .init(.{
        .q_q = roContig(4, .int8),
        .q_s = roContig(1, .float32),
        .k_q = roContig(4, .int8),
        .k_s = roContig(1, .float32),
        .v_q = roContig(4, .int8),
        .vm = roStrided(3, .float32),
        .out = woContig(4, .bfloat16),
    }),
    .kernels = .init(.{ .metal = &.{fusion_gen.qsa_dense_causal_nax_i8_paired_m0_bf16_metal_fn} }),
    .dims = validateDenseCausalDims,
};

pub fn encodeDenseCausalNaxI8Paired(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: DenseCausalNaxI8PairedSpec,
) prep.DispatchError!prep.DispatchResult {
    if (dev.vt.kind != .metal or !dev.info.supportsNax()) return error.UnsupportedOperation;
    const facts: op_contract.Facts(DenseCausalArg) = .init(.{
        .q_q = spec.q_q.facts(),
        .q_s = spec.q_s.facts(),
        .k_q = spec.k_q.facts(),
        .k_s = spec.k_s.facts(),
        .v_q = spec.v_q.facts(),
        .vm = spec.vm.facts(),
        .out = spec.out.facts(),
    });
    const v = try op_contract.validate(&DENSE_CAUSAL_CONTRACT, .metal, &facts, .{ .offset = spec.offset, .scale = spec.scale });
    const bundle: qs.KernelBundle = .{
        .fn_name_z = fusion_gen.qsa_dense_causal_nax_i8_paired_m0_bf16_metal_fn,
        .msl_source = fusion_gen.qsa_dense_causal_nax_i8_paired_m0_bf16_metal_msl,
        .math_mode = fusion_gen.qsa_dense_causal_nax_i8_paired_m0_bf16_metal_math_mode,
    };
    const pso = try cache.getOrCompileBundle(dev, bundle);
    if (pso.simd_width != prep.SIMD_WIDTH or pso.max_tg_threads < 64) return error.OccupancyFloorFailed;

    const root = lg.graph_qsa_dense_causal_nax_i8_paired_m0_bf16.single;
    const p: lg.DenseCausalNaxI8PairedParams = .{
        .q_len = v.dims.q_len,
        .offset = spec.offset,
        .k_len = v.dims.k_len,
        .scale = spec.scale,
        .vm_s1 = v.dims.vm_s1,
        .vm_s2 = v.dims.vm_s2,
    };
    const grid = [3]u32{ prep.ceilDiv(v.dims.q_len, 2), v.dims.hkv, 1 };
    const tg = [3]u32{ 64, 1, 1 };
    try enc.bindPipeline(v.ticket(), pso);
    try enc.setTensorReadOnly(spec.q_q, comptime prep.bufSlot(root, "q_q"));
    try enc.setTensorReadOnly(spec.q_s, comptime prep.bufSlot(root, "q_s"));
    try enc.setTensorReadOnly(spec.k_q, comptime prep.bufSlot(root, "k_q"));
    try enc.setTensorReadOnly(spec.k_s, comptime prep.bufSlot(root, "k_s"));
    try enc.setTensorReadOnly(spec.v_q, comptime prep.bufSlot(root, "v_q"));
    try enc.setTensorReadOnly(spec.vm, comptime prep.bufSlot(root, "vm"));
    try enc.setTensor(spec.out, comptime prep.bufSlot(root, "out"));
    try enc.setValue(lg.DenseCausalNaxI8PairedParams, &p, comptime prep.paramsSlot(root));
    try enc.launchThreadgroups(v.ticket(), grid, tg);
    return .{
        .graph_name = "qsa_dense_causal_nax_i8_paired_m0_bf16",
        .grid = grid,
        .tg = tg,
        .metrics = .{
            .max_total_threads_per_threadgroup = pso.max_tg_threads,
            .thread_execution_width = pso.simd_width,
            .static_tg_memory_bytes = 4352,
        },
    };
}

// ── Host Contract Unit Tests ────────────────────────────────────────────────

fn fakeFacts(shape: []const usize, dtype: op_contract.DType, buf_id: usize) op_contract.ArgFacts {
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
    return .{ .dtype = dtype, .ndim = @intCast(shape.len), .shape = sh, .strides = st, .buffer_id = buf_id, .byte_offset = 0 };
}

test "legacy_qsa: contract validators accept served shapes and refuse bad boundaries" {
    // 1. L222
    {
        const f = op_contract.Facts(QkvPrepArg).init(.{
            .q_proj = fakeFacts(&.{ 1, 4, 16 * 512 }, .bfloat16, 1),
            .k_proj = fakeFacts(&.{ 1, 4, 2 * 256 }, .bfloat16, 2),
            .v_proj = fakeFacts(&.{ 1, 4, 2 * 256 }, .bfloat16, 3),
            .qw = fakeFacts(&.{256}, .bfloat16, 4),
            .kw = fakeFacts(&.{256}, .bfloat16, 5),
            .oq = fakeFacts(&.{ 1, 16, 4, 256 }, .bfloat16, 6),
            .ok = fakeFacts(&.{ 1, 2, 4, 256 }, .bfloat16, 7),
            .ov = fakeFacts(&.{ 1, 2, 4, 256 }, .bfloat16, 8),
        });
        _ = try op_contract.validate(&QKV_PREP_BF16_CONTRACT, .metal, &f, .{ .rope_dim = 64, .rope_theta = 10000.0, .eps = 1e-6 });
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&QKV_PREP_BF16_CONTRACT, .metal, &f, .{ .rope_dim = 63, .rope_theta = 10000.0, .eps = 1e-6 }));
    }
    // 2. L353
    {
        const f = op_contract.Facts(SmallSPartsArg).init(.{
            .q = fakeFacts(&.{ 1, 16, 3, 256 }, .bfloat16, 1),
            .k = fakeFacts(&.{ 1, 2, 64, 256 }, .bfloat16, 2),
            .v = fakeFacts(&.{ 1, 2, 64, 256 }, .bfloat16, 3),
            .blocks = fakeFacts(&.{ 1, 3, 16 }, .int32, 4),
            .pacc = fakeFacts(&.{ 16, 3, 16, 256 }, .float32, 5),
            .pml = fakeFacts(&.{ 16, 3, 16, 2 }, .float32, 6),
        });
        _ = try op_contract.validate(&SMALL_S_PARTS_CONTRACT, .metal, &f, .{ .ratio = 4, .scale = 0.0625 });
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&SMALL_S_PARTS_CONTRACT, .metal, &f, .{ .ratio = 0, .scale = 0.0625 }));
    }
    // 3. L275
    {
        const f = op_contract.Facts(TreeDecArg).init(.{
            .q = fakeFacts(&.{ 1, 16, 1, 256 }, .bfloat16, 1),
            .hk = fakeFacts(&.{ 1, 2, 64, 256 }, .bfloat16, 2),
            .hv = fakeFacts(&.{ 1, 2, 64, 256 }, .bfloat16, 3),
            .nk = fakeFacts(&.{ 1, 2, 4, 256 }, .bfloat16, 4),
            .nv = fakeFacts(&.{ 1, 2, 4, 256 }, .bfloat16, 5),
            .blocks = fakeFacts(&.{ 1, 1, 16 }, .int32, 6),
            .anc_mask = fakeFacts(&.{4}, .uint32, 7),
            .pacc = fakeFacts(&.{ 16, 1, 65, 256 }, .float32, 8),
            .pml = fakeFacts(&.{ 16, 1, 65, 2 }, .float32, 9),
        });
        _ = try op_contract.validate(&TREE_DEC_PARTS_CONTRACT, .metal, &f, .{ .p0 = 64, .ratio = 4, .scale = 0.0625, .ns = 65, .ch = 32, .tree_mode = true });
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&TREE_DEC_PARTS_CONTRACT, .metal, &f, .{ .p0 = 64, .ratio = 4, .scale = 0.0625, .ns = 65, .ch = 31, .tree_mode = true }));
    }
    // 4. L351 & L352
    {
        const fl = op_contract.Facts(SelectSplitLocalArg).init(.{
            .scores = fakeFacts(&.{ 1, 2, 24576 }, .float32, 1),
            .local_ids = fakeFacts(&.{ 1, 2, 16 * 512 }, .int32, 2),
        });
        _ = try op_contract.validate(&SELECT_SPLIT_LOCAL_CONTRACT, .metal, &fl, .{ .ratio = 4, .n_groups = 16 });
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&SELECT_SPLIT_LOCAL_CONTRACT, .metal, &fl, .{ .ratio = 4, .n_groups = 0 }));

        const fm = op_contract.Facts(SelectSplitMergeArg).init(.{
            .scores = fakeFacts(&.{ 1, 2, 24576 }, .float32, 1),
            .local_ids = fakeFacts(&.{ 1, 2, 16 * 512 }, .int32, 2),
            .ids = fakeFacts(&.{ 1, 2, 512 }, .int32, 3),
        });
        _ = try op_contract.validate(&SELECT_SPLIT_MERGE_CONTRACT, .metal, &fm, {});
    }
    // 5. L760
    {
        const fd = op_contract.Facts(DenseCausalArg).init(.{
            .q_q = fakeFacts(&.{ 1, 16, 64, 256 }, .int8, 1),
            .q_s = fakeFacts(&.{16 * 64}, .float32, 2),
            .k_q = fakeFacts(&.{ 1, 2, 64, 256 }, .int8, 3),
            .k_s = fakeFacts(&.{2 * 64}, .float32, 4),
            .v_q = fakeFacts(&.{ 1, 2, 64, 256 }, .int8, 5),
            .vm = fakeFacts(&.{ 1, 2, 256 }, .float32, 6),
            .out = fakeFacts(&.{ 1, 16, 64, 256 }, .bfloat16, 7),
        });
        _ = try op_contract.validate(&DENSE_CAUSAL_CONTRACT, .metal, &fd, .{ .offset = 0, .scale = 0.0625 });
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&DENSE_CAUSAL_CONTRACT, .metal, &fd, .{ .offset = 1, .scale = 0.0625 }));
    }
}
