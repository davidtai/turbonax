// SPDX-License-Identifier: Apache-2.0
//! Fail-closed runtime dispatch for NAX Dense Prefill Attention (`dk128/192, dv128, wn1/2, bf16/f16`)
//! and NAX 256-Q8 Prefill Attention (`wm4, bf16/f16`).

const std = @import("std");
const qs = @import("quicksilver");
const gen = @import("turbonax_fusion_generated");
const graphs = @import("graphs.zig");
const common = @import("common.zig");

const op_contract = qs.op_contract;
const Route = common.Route;

pub const BK: u32 = 32;
pub const PASS_KEYS: u32 = 8192;
pub const PASS_MIN_GROUPS: u32 = 512;
pub const MAX_PASSES: usize = 64;

pub const FLAG_CAUSAL: u32 = 1;
pub const FLAG_HAS_SINKS: u32 = 2;
pub const FLAG_FIRST: u32 = 4;
pub const FLAG_LAST: u32 = 8;
pub const FLAG_ALIGN_Q: u32 = 16;
pub const FLAG_ALIGN_K: u32 = 32;

/// Key-block pass boundaries matching `src/attention/nax_attention.zig:passEdges`.
pub fn passEdges(out: *[MAX_PASSES + 1]u32, groups: u32, nk: u32, window: u32) []const u32 {
    const n_pass: u32 = if (window > 0 or groups < PASS_MIN_GROUPS or nk == 0)
        1
    else
        @max(1, @min(@min(nk, @as(u32, MAX_PASSES)), (nk * BK + PASS_KEYS / 2) / PASS_KEYS));
    for (0..@as(usize, n_pass) + 1) |i| {
        out[i] = (@as(u32, @intCast(i)) * nk) / n_pass;
    }
    return out[0 .. @as(usize, n_pass) + 1];
}

// ── 1. Dense NAX Prefill (`DK in {128, 192}, DV = 128, WN in {1, 2}, bf16/f16`) ──

pub const DenseNaxMeta = struct {
    B: u32,
    H: u32,
    HKV: u32,
    DK: u32,
    qL: u32,
    kL: u32,
    wn: u32,
    scale: f32,
    window: u32,
    do_causal: bool = true,
    has_sinks: bool = false,
    first_pass: bool = true,
    last_pass: bool = true,
    kb_begin: u32,
    kb_end: u32,
    q_strides: [3]i64,
    k_strides: [3]i64,
    v_strides: [3]i64,
    o_strides: [3]i64,
};

pub const DenseNaxBuffers = struct {
    q: qs.Tensor,
    k: qs.Tensor,
    v: qs.Tensor,
    sinks: qs.Tensor,
    state_in: qs.Tensor,
    out: qs.Tensor,
    state_out: qs.Tensor,
};

pub const DenseNaxArg = enum(u8) {
    q = 0,
    k = 1,
    v = 2,
    sinks = 3,
    state_in = 4,
    out = 5,
    state_out = 6,
};

pub const DenseNaxDims = struct {
    nq: u32,
    nk: u32,
    bq: u32,
    dtype: qs.DType,
};

fn validateDenseNaxMeta(
    facts: *const op_contract.Facts(DenseNaxArg),
    meta: DenseNaxMeta,
) op_contract.Error!op_contract.Need(DenseNaxArg, DenseNaxDims) {
    // Match v1 `src/attention/nax_attention.zig:72`: causal only, qL > 8, kL >= qL.
    if (meta.B == 0 or meta.H == 0 or meta.HKV == 0 or meta.qL <= 8 or meta.kL < meta.qL) return error.InvalidShape;
    if (!meta.do_causal) return error.InvalidShape;
    if ((meta.H % meta.HKV) != 0) return error.InvalidShape;
    if (meta.DK != 128 and meta.DK != 192) return error.InvalidShape;
    if (meta.wn != 1 and meta.wn != 2) return error.InvalidShape;
    const wm: u32 = 4 / meta.wn;
    const bq: u32 = 16 * wm;
    const nq = common.ceilDivPos(meta.qL, bq);
    const nk = common.ceilDivPos(meta.kL, BK);
    if (meta.kb_begin > meta.kb_end or meta.kb_end > nk) return error.InvalidShape;

    const qf = facts.get(.q) orelse return error.InvalidShape;
    const kf = facts.get(.k) orelse return error.InvalidShape;
    const vf = facts.get(.v) orelse return error.InvalidShape;
    const skf = facts.get(.sinks) orelse return error.InvalidShape;
    const of = facts.get(.out) orelse return error.InvalidShape;
    if (qf.dtype != kf.dtype or qf.dtype != vf.dtype or qf.dtype != skf.dtype or qf.dtype != of.dtype) {
        return error.InvalidDType;
    }

    try common.checkStridedBuffer4(qf, .{ meta.B, meta.H, meta.qL, meta.DK }, .{ meta.q_strides[0], meta.q_strides[1], meta.q_strides[2], 1 });
    try common.checkStridedBuffer4(kf, .{ meta.B, meta.HKV, meta.kL, meta.DK }, .{ meta.k_strides[0], meta.k_strides[1], meta.k_strides[2], 1 });
    try common.checkStridedBuffer4(vf, .{ meta.B, meta.HKV, meta.kL, 128 }, .{ meta.v_strides[0], meta.v_strides[1], meta.v_strides[2], 1 });
    if (meta.last_pass) {
        try common.assertNonOverlappingOutput3(.{ meta.B, meta.H, meta.qL }, meta.o_strides, 128);
        try common.checkStridedBuffer4(of, .{ meta.B, meta.H, meta.qL, 128 }, .{ meta.o_strides[0], meta.o_strides[1], meta.o_strides[2], 1 });
    } else {
        if (meta.o_strides[0] < 0 or meta.o_strides[1] < 0 or meta.o_strides[2] < 0) return error.InvalidShape;
    }

    const b_h = try op_contract.checkedMulU64(meta.B, meta.H);
    const state_rows = try op_contract.checkedMulU64(b_h, try op_contract.checkedMulU64(nq, bq));
    const state_elems = try op_contract.checkedMulU64(state_rows, 130);
    const out_elems = if (meta.last_pass)
        try op_contract.checkedMulU64(try op_contract.checkedMulU64(b_h, meta.qL), 128)
    else
        1;
    const sinks_need: u64 = if (meta.has_sinks) meta.H else 1;
    const state_in_need: u64 = if (meta.first_pass) 1 else state_elems;
    const state_out_need: u64 = if (meta.last_pass) 1 else state_elems;

    return .{
        .dims = .{ .nq = nq, .nk = nk, .bq = bq, .dtype = qf.dtype },
        .elems = .init(.{
            .q = try op_contract.checkedMulU64(try op_contract.checkedMulU64(b_h, meta.qL), meta.DK),
            .k = try op_contract.checkedMulU64(try op_contract.checkedMulU64(try op_contract.checkedMulU64(meta.B, meta.HKV), meta.kL), meta.DK),
            .v = try op_contract.checkedMulU64(try op_contract.checkedMulU64(try op_contract.checkedMulU64(meta.B, meta.HKV), meta.kL), 128),
            .sinks = sinks_need,
            .state_in = state_in_need,
            .out = out_elems,
            .state_out = state_out_need,
        }),
    };
}

const BF16_F16 = op_contract.DTypeSet.fromSlice(&.{ .bfloat16, .float16 });
const ANY_RANK = op_contract.Rank.range(1, 4);

const DENSE_NAX_CONTRACT: op_contract.OpContract(DenseNaxArg, Route, DenseNaxMeta, DenseNaxDims) = .{
    .args = .init(.{
        .q = .{ .role = .buffer_ro, .required = true, .rank = ANY_RANK, .dtypes = BF16_F16, .dtype_as = null, .layout = .init(.{ .metal = .strided }), .extent = .at_least, .in_place_with = null },
        .k = .{ .role = .buffer_ro, .required = true, .rank = ANY_RANK, .dtypes = BF16_F16, .dtype_as = @intFromEnum(DenseNaxArg.q), .layout = .init(.{ .metal = .strided }), .extent = .at_least, .in_place_with = null },
        .v = .{ .role = .buffer_ro, .required = true, .rank = ANY_RANK, .dtypes = BF16_F16, .dtype_as = @intFromEnum(DenseNaxArg.q), .layout = .init(.{ .metal = .strided }), .extent = .at_least, .in_place_with = null },
        .sinks = .{ .role = .buffer_ro, .required = true, .rank = ANY_RANK, .dtypes = BF16_F16, .dtype_as = @intFromEnum(DenseNaxArg.q), .layout = .init(.{ .metal = .strided }), .extent = .at_least, .in_place_with = null },
        .state_in = .{ .role = .buffer_ro, .required = true, .rank = ANY_RANK, .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = .init(.{ .metal = .strided }), .extent = .at_least, .in_place_with = null },
        .out = .{ .role = .buffer_wo, .required = true, .rank = ANY_RANK, .dtypes = BF16_F16, .dtype_as = @intFromEnum(DenseNaxArg.q), .layout = .init(.{ .metal = .strided }), .extent = .at_least, .in_place_with = null },
        .state_out = .{ .role = .buffer_wo, .required = true, .rank = ANY_RANK, .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = .init(.{ .metal = .strided }), .extent = .at_least, .in_place_with = null },
    }),
    .kernels = .init(.{ .metal = &.{
        gen.attn_dense_nax_dk128_dv128_wn1_bf16_metal_fn,
        gen.attn_dense_nax_dk128_dv128_wn2_bf16_metal_fn,
        gen.attn_dense_nax_dk192_dv128_wn1_bf16_metal_fn,
        gen.attn_dense_nax_dk192_dv128_wn2_bf16_metal_fn,
        gen.attn_dense_nax_dk128_dv128_wn1_f16_metal_fn,
        gen.attn_dense_nax_dk128_dv128_wn2_f16_metal_fn,
        gen.attn_dense_nax_dk192_dv128_wn1_f16_metal_fn,
        gen.attn_dense_nax_dk192_dv128_wn2_f16_metal_fn,
    } }),
    .dims = validateDenseNaxMeta,
};

fn denseNaxBundle(dk: u32, wn: u32, dt: qs.DType) qs.KernelBundle {
    if (dt == .float16) {
        if (dk == 128) {
            return if (wn == 1)
                .{ .fn_name_z = gen.attn_dense_nax_dk128_dv128_wn1_f16_metal_fn, .msl_source = gen.attn_dense_nax_dk128_dv128_wn1_f16_metal_msl, .math_mode = gen.attn_dense_nax_dk128_dv128_wn1_f16_metal_math_mode }
            else
                .{ .fn_name_z = gen.attn_dense_nax_dk128_dv128_wn2_f16_metal_fn, .msl_source = gen.attn_dense_nax_dk128_dv128_wn2_f16_metal_msl, .math_mode = gen.attn_dense_nax_dk128_dv128_wn2_f16_metal_math_mode };
        }
        return if (wn == 1)
            .{ .fn_name_z = gen.attn_dense_nax_dk192_dv128_wn1_f16_metal_fn, .msl_source = gen.attn_dense_nax_dk192_dv128_wn1_f16_metal_msl, .math_mode = gen.attn_dense_nax_dk192_dv128_wn1_f16_metal_math_mode }
        else
            .{ .fn_name_z = gen.attn_dense_nax_dk192_dv128_wn2_f16_metal_fn, .msl_source = gen.attn_dense_nax_dk192_dv128_wn2_f16_metal_msl, .math_mode = gen.attn_dense_nax_dk192_dv128_wn2_f16_metal_math_mode };
    }
    if (dk == 128) {
        return if (wn == 1)
            .{ .fn_name_z = gen.attn_dense_nax_dk128_dv128_wn1_bf16_metal_fn, .msl_source = gen.attn_dense_nax_dk128_dv128_wn1_bf16_metal_msl, .math_mode = gen.attn_dense_nax_dk128_dv128_wn1_bf16_metal_math_mode }
        else
            .{ .fn_name_z = gen.attn_dense_nax_dk128_dv128_wn2_bf16_metal_fn, .msl_source = gen.attn_dense_nax_dk128_dv128_wn2_bf16_metal_msl, .math_mode = gen.attn_dense_nax_dk128_dv128_wn2_bf16_metal_math_mode };
    }
    return if (wn == 1)
        .{ .fn_name_z = gen.attn_dense_nax_dk192_dv128_wn1_bf16_metal_fn, .msl_source = gen.attn_dense_nax_dk192_dv128_wn1_bf16_metal_msl, .math_mode = gen.attn_dense_nax_dk192_dv128_wn1_bf16_metal_math_mode }
    else
        .{ .fn_name_z = gen.attn_dense_nax_dk192_dv128_wn2_bf16_metal_fn, .msl_source = gen.attn_dense_nax_dk192_dv128_wn2_bf16_metal_msl, .math_mode = gen.attn_dense_nax_dk192_dv128_wn2_bf16_metal_math_mode };
}

pub fn encodeDenseNax(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    bufs: DenseNaxBuffers,
    meta: DenseNaxMeta,
) common.DispatchError!common.DispatchResult {
    const facts: op_contract.Facts(DenseNaxArg) = .init(.{
        .q = bufs.q.facts(),
        .k = bufs.k.facts(),
        .v = bufs.v.facts(),
        .sinks = bufs.sinks.facts(),
        .state_in = bufs.state_in.facts(),
        .out = bufs.out.facts(),
        .state_out = bufs.state_out.facts(),
    });
    const v = try op_contract.validate(&DENSE_NAX_CONTRACT, .metal, &facts, meta);
    const align_q = (meta.qL % v.dims.bq) == 0;
    const align_k = (meta.kL % BK) == 0;
    var fc: qs.FnConstants = .{};
    try fc.putBool(0, meta.do_causal);
    try fc.putBool(1, meta.has_sinks);
    try fc.putBool(2, meta.first_pass);
    try fc.putBool(3, meta.last_pass);
    try fc.putBool(4, align_q);
    try fc.putBool(5, align_k);
    try fc.putBool(6, meta.window > 0);
    const compiled = try common.compileAndValidatePipelineFc(
        dev,
        cache,
        denseNaxBundle(meta.DK, meta.wn, v.dims.dtype),
        true,
        .{ .required_tg_threads = 128, .required_simdgroups = 4 },
        &fc,
    );

    const nq_aligned = meta.qL / v.dims.bq;
    const nk_aligned = meta.kL / BK;
    var flags: u32 = 0;
    if (meta.do_causal) flags |= FLAG_CAUSAL;
    if (meta.has_sinks) flags |= FLAG_HAS_SINKS;
    if (meta.first_pass) flags |= FLAG_FIRST;
    if (meta.last_pass) flags |= FLAG_LAST;
    if (align_q) flags |= FLAG_ALIGN_Q;
    if (align_k) flags |= FLAG_ALIGN_K;

    const p: graphs.AttnDenseNaxParams = .{
        .H = @intCast(meta.H),
        .gqa_factor = @intCast(meta.H / meta.HKV),
        .scale = meta.scale,
        .NQ = @intCast(v.dims.nq),
        .NK = @intCast(v.dims.nk),
        .NQ_aligned = @intCast(nq_aligned),
        .NK_aligned = @intCast(nk_aligned),
        .qL_rem = @intCast(meta.qL - nq_aligned * v.dims.bq),
        .kL_rem = @intCast(meta.kL - nk_aligned * BK),
        .qL_off = @as(i32, @intCast(meta.kL)) - @as(i32, @intCast(meta.qL)),
        .kb_begin = @intCast(meta.kb_begin),
        .kb_end = @intCast(meta.kb_end),
        .window = @intCast(meta.window),
        .flags = flags,
        .q_str0_lo = common.packI64Lo(meta.q_strides[0]),
        .q_str0_hi = common.packI64Hi(meta.q_strides[0]),
        .q_str1_lo = common.packI64Lo(meta.q_strides[1]),
        .q_str1_hi = common.packI64Hi(meta.q_strides[1]),
        .q_str2_lo = common.packI64Lo(meta.q_strides[2]),
        .q_str2_hi = common.packI64Hi(meta.q_strides[2]),
        .k_str0_lo = common.packI64Lo(meta.k_strides[0]),
        .k_str0_hi = common.packI64Hi(meta.k_strides[0]),
        .k_str1_lo = common.packI64Lo(meta.k_strides[1]),
        .k_str1_hi = common.packI64Hi(meta.k_strides[1]),
        .k_str2_lo = common.packI64Lo(meta.k_strides[2]),
        .k_str2_hi = common.packI64Hi(meta.k_strides[2]),
        .v_str0_lo = common.packI64Lo(meta.v_strides[0]),
        .v_str0_hi = common.packI64Hi(meta.v_strides[0]),
        .v_str1_lo = common.packI64Lo(meta.v_strides[1]),
        .v_str1_hi = common.packI64Hi(meta.v_strides[1]),
        .v_str2_lo = common.packI64Lo(meta.v_strides[2]),
        .v_str2_hi = common.packI64Hi(meta.v_strides[2]),
        .o_str0_lo = common.packI64Lo(meta.o_strides[0]),
        .o_str0_hi = common.packI64Hi(meta.o_strides[0]),
        .o_str1_lo = common.packI64Lo(meta.o_strides[1]),
        .o_str1_hi = common.packI64Hi(meta.o_strides[1]),
        .o_str2_lo = common.packI64Lo(meta.o_strides[2]),
        .o_str2_hi = common.packI64Hi(meta.o_strides[2]),
    };

    const grid = [3]u32{ v.dims.nq, meta.H, meta.B };
    const tg = [3]u32{ 128, 1, 1 };
    const root = graphs.graph_attn_dense_nax_dk128_dv128_wn1_bf16.single;
    const ticket = v.ticket();
    try enc.bindPipeline(ticket, compiled.pso);
    try enc.setTensorReadOnly(bufs.q, comptime common.bufSlot(root, "q"));
    try enc.setTensorReadOnly(bufs.k, comptime common.bufSlot(root, "k"));
    try enc.setTensorReadOnly(bufs.v, comptime common.bufSlot(root, "v"));
    try enc.setTensorReadOnly(bufs.sinks, comptime common.bufSlot(root, "sinks"));
    try enc.setTensorReadOnly(bufs.state_in, comptime common.bufSlot(root, "state_in"));
    try enc.setTensor(bufs.out, comptime common.bufSlot(root, "out"));
    try enc.setTensor(bufs.state_out, comptime common.bufSlot(root, "state_out"));
    try enc.setValue(graphs.AttnDenseNaxParams, &p, comptime common.paramsSlot(root));
    try enc.launchThreadgroups(ticket, grid, tg);
    return .{ .grid = grid, .tg = tg, .metrics = compiled.metrics };
}

// ── 2. NAX 256-Q8 Prefill Attention (`WM=4, WN=2, bf16/f16`) ──

pub const DenseNax256Q8Meta = struct {
    B: u32,
    H: u32,
    HKV: u32,
    qL: u32,
    kL: u32,
    scale: f32,
    v_strides: [3]i64,
    o_strides: [3]i64,
};

pub const DenseNax256Q8Buffers = struct {
    qi: qs.Tensor,
    ki: qs.Tensor,
    qs_buf: qs.Tensor,
    ks: qs.Tensor,
    v: qs.Tensor,
    sinks: qs.Tensor,
    state_in: qs.Tensor,
    out: qs.Tensor,
    state_out: qs.Tensor,
};

pub const DenseNax256Q8Arg = enum(u8) {
    qi = 0,
    ki = 1,
    qs_buf = 2,
    ks = 3,
    v = 4,
    sinks = 5,
    state_in = 6,
    out = 7,
    state_out = 8,
};

pub const DenseNax256Q8Dims = struct {
    nq: u32,
    nk: u32,
    dtype: qs.DType,
};

fn validateDenseNax256Q8Meta(
    facts: *const op_contract.Facts(DenseNax256Q8Arg),
    meta: DenseNax256Q8Meta,
) op_contract.Error!op_contract.Need(DenseNax256Q8Arg, DenseNax256Q8Dims) {
    if (meta.B == 0 or meta.H == 0 or meta.HKV == 0 or meta.qL < 64 or meta.kL < meta.qL) return error.InvalidShape;
    if ((meta.H % meta.HKV) != 0) return error.InvalidShape;
    if (meta.v_strides[0] < 0 or meta.v_strides[1] < 0 or meta.v_strides[2] < 0) return error.InvalidShape;
    if (meta.o_strides[0] < 0 or meta.o_strides[1] < 0 or meta.o_strides[2] < 0) return error.InvalidShape;

    const vf = facts.get(.v) orelse return error.InvalidShape;
    const skf = facts.get(.sinks) orelse return error.InvalidShape;
    const of = facts.get(.out) orelse return error.InvalidShape;
    if (vf.dtype != skf.dtype or vf.dtype != of.dtype) return error.InvalidDType;

    try common.checkStridedBuffer4(vf, .{ meta.B, meta.HKV, meta.kL, 256 }, .{ meta.v_strides[0], meta.v_strides[1], meta.v_strides[2], 1 });
    try common.assertNonOverlappingOutput3(.{ meta.B, meta.H, meta.qL }, meta.o_strides, 256);
    try common.checkStridedBuffer4(of, .{ meta.B, meta.H, meta.qL, 256 }, .{ meta.o_strides[0], meta.o_strides[1], meta.o_strides[2], 1 });

    const nq = common.ceilDivPos(meta.qL, 64);
    const nk = common.ceilDivPos(meta.kL, BK);
    const bh = try op_contract.checkedMulU64(meta.B, meta.H);
    const bhkv = try op_contract.checkedMulU64(meta.B, meta.HKV);
    return .{
        .dims = .{ .nq = nq, .nk = nk, .dtype = vf.dtype },
        .elems = .init(.{
            .qi = try op_contract.checkedMulU64(try op_contract.checkedMulU64(bh, meta.qL), 256),
            .ki = try op_contract.checkedMulU64(try op_contract.checkedMulU64(bhkv, meta.kL), 256),
            .qs_buf = try op_contract.checkedMulU64(bh, nq),
            .ks = try op_contract.checkedMulU64(bhkv, nk),
            .v = try op_contract.checkedMulU64(try op_contract.checkedMulU64(bhkv, meta.kL), 256),
            .sinks = 1,
            .state_in = 1,
            .out = try op_contract.checkedMulU64(try op_contract.checkedMulU64(bh, meta.qL), 256),
            .state_out = 1,
        }),
    };
}

const DENSE_256Q8_CONTRACT: op_contract.OpContract(DenseNax256Q8Arg, Route, DenseNax256Q8Meta, DenseNax256Q8Dims) = .{
    .args = .init(.{
        .qi = .{ .role = .buffer_ro, .required = true, .rank = ANY_RANK, .dtypes = op_contract.DTypeSet.only(.int8), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .at_least, .in_place_with = null },
        .ki = .{ .role = .buffer_ro, .required = true, .rank = ANY_RANK, .dtypes = op_contract.DTypeSet.only(.int8), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .at_least, .in_place_with = null },
        .qs_buf = .{ .role = .buffer_ro, .required = true, .rank = ANY_RANK, .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .at_least, .in_place_with = null },
        .ks = .{ .role = .buffer_ro, .required = true, .rank = ANY_RANK, .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .at_least, .in_place_with = null },
        .v = .{ .role = .buffer_ro, .required = true, .rank = ANY_RANK, .dtypes = BF16_F16, .dtype_as = null, .layout = .init(.{ .metal = .strided }), .extent = .at_least, .in_place_with = null },
        .sinks = .{ .role = .buffer_ro, .required = true, .rank = ANY_RANK, .dtypes = BF16_F16, .dtype_as = @intFromEnum(DenseNax256Q8Arg.v), .layout = .init(.{ .metal = .strided }), .extent = .at_least, .in_place_with = null },
        .state_in = .{ .role = .buffer_ro, .required = true, .rank = ANY_RANK, .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = .init(.{ .metal = .strided }), .extent = .at_least, .in_place_with = null },
        .out = .{ .role = .buffer_wo, .required = true, .rank = ANY_RANK, .dtypes = BF16_F16, .dtype_as = @intFromEnum(DenseNax256Q8Arg.v), .layout = .init(.{ .metal = .strided }), .extent = .at_least, .in_place_with = null },
        .state_out = .{ .role = .buffer_wo, .required = true, .rank = ANY_RANK, .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = .init(.{ .metal = .strided }), .extent = .at_least, .in_place_with = null },
    }),
    .kernels = .init(.{ .metal = &.{
        gen.attn_dense_nax_256q8_wm4_bf16_metal_fn,
        gen.attn_dense_nax_256q8_wm4_f16_metal_fn,
    } }),
    .dims = validateDenseNax256Q8Meta,
};

pub fn encodeDenseNax256Q8(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    bufs: DenseNax256Q8Buffers,
    meta: DenseNax256Q8Meta,
) common.DispatchError!common.DispatchResult {
    const facts: op_contract.Facts(DenseNax256Q8Arg) = .init(.{
        .qi = bufs.qi.facts(),
        .ki = bufs.ki.facts(),
        .qs_buf = bufs.qs_buf.facts(),
        .ks = bufs.ks.facts(),
        .v = bufs.v.facts(),
        .sinks = bufs.sinks.facts(),
        .state_in = bufs.state_in.facts(),
        .out = bufs.out.facts(),
        .state_out = bufs.state_out.facts(),
    });
    const v = try op_contract.validate(&DENSE_256Q8_CONTRACT, .metal, &facts, meta);
    const bundle: qs.KernelBundle = if (v.dims.dtype == .float16)
        .{ .fn_name_z = gen.attn_dense_nax_256q8_wm4_f16_metal_fn, .msl_source = gen.attn_dense_nax_256q8_wm4_f16_metal_msl, .math_mode = gen.attn_dense_nax_256q8_wm4_f16_metal_math_mode }
    else
        .{ .fn_name_z = gen.attn_dense_nax_256q8_wm4_bf16_metal_fn, .msl_source = gen.attn_dense_nax_256q8_wm4_bf16_metal_msl, .math_mode = gen.attn_dense_nax_256q8_wm4_bf16_metal_math_mode };
    const align_q = (meta.qL % 64) == 0;
    const align_k = (meta.kL % BK) == 0;
    var fc: qs.FnConstants = .{};
    try fc.putBool(0, true);
    try fc.putBool(1, false);
    try fc.putBool(2, true);
    try fc.putBool(3, true);
    try fc.putBool(4, align_q);
    try fc.putBool(5, align_k);
    try fc.putBool(6, false);
    const compiled = try common.compileAndValidatePipelineFc(
        dev,
        cache,
        bundle,
        true,
        .{ .required_tg_threads = 256, .required_simdgroups = 8 },
        &fc,
    );

    const nq_aligned = meta.qL / 64;
    const nk_aligned = meta.kL / BK;
    var flags: u32 = FLAG_CAUSAL | FLAG_FIRST | FLAG_LAST;
    if (align_q) flags |= FLAG_ALIGN_Q;
    if (align_k) flags |= FLAG_ALIGN_K;

    const p: graphs.AttnDenseNax256Q8Params = .{
        .H = @intCast(meta.H),
        .qL = @intCast(meta.qL),
        .kL = @intCast(meta.kL),
        .gqa_factor = @intCast(meta.H / meta.HKV),
        .scale = meta.scale,
        .NQ = @intCast(v.dims.nq),
        .NK = @intCast(v.dims.nk),
        .NQ_aligned = @intCast(nq_aligned),
        .NK_aligned = @intCast(nk_aligned),
        .qL_rem = @intCast(meta.qL - nq_aligned * 64),
        .kL_rem = @intCast(meta.kL - nk_aligned * BK),
        .qL_off = @as(i32, @intCast(meta.kL)) - @as(i32, @intCast(meta.qL)),
        .kb_begin = 0,
        .kb_end = @intCast(v.dims.nk),
        .window = 0,
        .flags = flags,
        .v_str0_lo = common.packI64Lo(meta.v_strides[0]),
        .v_str0_hi = common.packI64Hi(meta.v_strides[0]),
        .v_str1_lo = common.packI64Lo(meta.v_strides[1]),
        .v_str1_hi = common.packI64Hi(meta.v_strides[1]),
        .v_str2_lo = common.packI64Lo(meta.v_strides[2]),
        .v_str2_hi = common.packI64Hi(meta.v_strides[2]),
        .o_str0_lo = common.packI64Lo(meta.o_strides[0]),
        .o_str0_hi = common.packI64Hi(meta.o_strides[0]),
        .o_str1_lo = common.packI64Lo(meta.o_strides[1]),
        .o_str1_hi = common.packI64Hi(meta.o_strides[1]),
        .o_str2_lo = common.packI64Lo(meta.o_strides[2]),
        .o_str2_hi = common.packI64Hi(meta.o_strides[2]),
    };

    const grid = [3]u32{ v.dims.nq, meta.H, meta.B };
    const tg = [3]u32{ 256, 1, 1 };
    const root = graphs.graph_attn_dense_nax_256q8_wm4_bf16.single;
    const ticket = v.ticket();
    try enc.bindPipeline(ticket, compiled.pso);
    try enc.setTensorReadOnly(bufs.qi, comptime common.bufSlot(root, "qi"));
    try enc.setTensorReadOnly(bufs.ki, comptime common.bufSlot(root, "ki"));
    try enc.setTensorReadOnly(bufs.qs_buf, comptime common.bufSlot(root, "qs"));
    try enc.setTensorReadOnly(bufs.ks, comptime common.bufSlot(root, "ks"));
    try enc.setTensorReadOnly(bufs.v, comptime common.bufSlot(root, "v"));
    try enc.setTensorReadOnly(bufs.sinks, comptime common.bufSlot(root, "sinks"));
    try enc.setTensorReadOnly(bufs.state_in, comptime common.bufSlot(root, "state_in"));
    try enc.setTensor(bufs.out, comptime common.bufSlot(root, "out"));
    try enc.setTensor(bufs.state_out, comptime common.bufSlot(root, "state_out"));
    try enc.setValue(graphs.AttnDenseNax256Q8Params, &p, comptime common.paramsSlot(root));
    try enc.launchThreadgroups(ticket, grid, tg);
    return .{ .grid = grid, .tg = tg, .metrics = compiled.metrics };
}

pub fn allServedBundles() []const qs.KernelBundle {
    return &.{
        .{ .fn_name_z = gen.attn_dense_nax_dk128_dv128_wn1_bf16_metal_fn, .msl_source = gen.attn_dense_nax_dk128_dv128_wn1_bf16_metal_msl, .math_mode = gen.attn_dense_nax_dk128_dv128_wn1_bf16_metal_math_mode },
        .{ .fn_name_z = gen.attn_dense_nax_dk128_dv128_wn2_bf16_metal_fn, .msl_source = gen.attn_dense_nax_dk128_dv128_wn2_bf16_metal_msl, .math_mode = gen.attn_dense_nax_dk128_dv128_wn2_bf16_metal_math_mode },
        .{ .fn_name_z = gen.attn_dense_nax_dk192_dv128_wn1_bf16_metal_fn, .msl_source = gen.attn_dense_nax_dk192_dv128_wn1_bf16_metal_msl, .math_mode = gen.attn_dense_nax_dk192_dv128_wn1_bf16_metal_math_mode },
        .{ .fn_name_z = gen.attn_dense_nax_dk192_dv128_wn2_bf16_metal_fn, .msl_source = gen.attn_dense_nax_dk192_dv128_wn2_bf16_metal_msl, .math_mode = gen.attn_dense_nax_dk192_dv128_wn2_bf16_metal_math_mode },
        .{ .fn_name_z = gen.attn_dense_nax_dk128_dv128_wn1_f16_metal_fn, .msl_source = gen.attn_dense_nax_dk128_dv128_wn1_f16_metal_msl, .math_mode = gen.attn_dense_nax_dk128_dv128_wn1_f16_metal_math_mode },
        .{ .fn_name_z = gen.attn_dense_nax_dk128_dv128_wn2_f16_metal_fn, .msl_source = gen.attn_dense_nax_dk128_dv128_wn2_f16_metal_msl, .math_mode = gen.attn_dense_nax_dk128_dv128_wn2_f16_metal_math_mode },
        .{ .fn_name_z = gen.attn_dense_nax_dk192_dv128_wn1_f16_metal_fn, .msl_source = gen.attn_dense_nax_dk192_dv128_wn1_f16_metal_msl, .math_mode = gen.attn_dense_nax_dk192_dv128_wn1_f16_metal_math_mode },
        .{ .fn_name_z = gen.attn_dense_nax_dk192_dv128_wn2_f16_metal_fn, .msl_source = gen.attn_dense_nax_dk192_dv128_wn2_f16_metal_msl, .math_mode = gen.attn_dense_nax_dk192_dv128_wn2_f16_metal_math_mode },
        .{ .fn_name_z = gen.attn_dense_nax_256q8_wm4_bf16_metal_fn, .msl_source = gen.attn_dense_nax_256q8_wm4_bf16_metal_msl, .math_mode = gen.attn_dense_nax_256q8_wm4_bf16_metal_math_mode },
        .{ .fn_name_z = gen.attn_dense_nax_256q8_wm4_f16_metal_fn, .msl_source = gen.attn_dense_nax_256q8_wm4_f16_metal_msl, .math_mode = gen.attn_dense_nax_256q8_wm4_f16_metal_math_mode },
    };
}

test "attn/nax_attention: passEdges matches v1 key-range pass split" {
    var buf: [MAX_PASSES + 1]u32 = undefined;
    try std.testing.expectEqualSlices(u32, &.{ 0, 1024 }, passEdges(&buf, 8192, 1024, 128));
    try std.testing.expectEqualSlices(u32, &.{ 0, 1024 }, passEdges(&buf, 100, 1024, 0));
    try std.testing.expectEqualSlices(u32, &.{ 0, 256, 512, 768, 1024 }, passEdges(&buf, 8192, 1024, 0));
}

comptime {
    const dense_bufs = &[_][]const u8{ "q", "k", "v", "sinks", "state_in", "out", "state_out" };
    const dense_ref = graphs.graph_attn_dense_nax_dk128_dv128_wn1_bf16.single;
    for ([_]@TypeOf(dense_ref){
        graphs.graph_attn_dense_nax_dk128_dv128_wn2_bf16.single,
        graphs.graph_attn_dense_nax_dk192_dv128_wn1_bf16.single,
        graphs.graph_attn_dense_nax_dk192_dv128_wn2_bf16.single,
        graphs.graph_attn_dense_nax_dk128_dv128_wn1_f16.single,
        graphs.graph_attn_dense_nax_dk128_dv128_wn2_f16.single,
        graphs.graph_attn_dense_nax_dk192_dv128_wn1_f16.single,
        graphs.graph_attn_dense_nax_dk192_dv128_wn2_f16.single,
    }) |other| common.assertSameAbiSlots(dense_ref, other, dense_bufs);

    common.assertSameAbiSlots(
        graphs.graph_attn_dense_nax_256q8_wm4_bf16.single,
        graphs.graph_attn_dense_nax_256q8_wm4_f16.single,
        &.{ "qi", "ki", "qs", "ks", "v", "sinks", "state_in", "out", "state_out" },
    );
}

test "attn/nax_attention: negative contract rejects bad DK, WN, kL<qL, qL<=8, non-causal, bad strides, and small qL for 256q8" {
    const dense_facts: op_contract.Facts(DenseNaxArg) = .init(.{
        .q = common.makeFakeFacts(&.{1 << 20}, .bfloat16, 1),
        .k = common.makeFakeFacts(&.{1 << 20}, .bfloat16, 2),
        .v = common.makeFakeFacts(&.{1 << 20}, .bfloat16, 3),
        .sinks = common.makeFakeFacts(&.{1 << 20}, .bfloat16, 4),
        .state_in = common.makeFakeFacts(&.{1 << 20}, .float32, 5),
        .out = common.makeFakeFacts(&.{1 << 20}, .bfloat16, 6),
        .state_out = common.makeFakeFacts(&.{1 << 20}, .float32, 7),
    });
    const base_meta: DenseNaxMeta = .{
        .B = 1, .H = 4, .HKV = 2, .DK = 192, .qL = 64, .kL = 64, .wn = 1, .scale = 0.0625, .window = 0,
        .kb_begin = 0, .kb_end = 2,
        .q_strides = .{ 4 * 64 * 192, 64 * 192, 192 },
        .k_strides = .{ 2 * 64 * 192, 64 * 192, 192 },
        .v_strides = .{ 2 * 64 * 128, 64 * 128, 128 },
        .o_strides = .{ 64 * 4 * 128, 128, 4 * 128 },
    };
    _ = try op_contract.validate(&DENSE_NAX_CONTRACT, .metal, &dense_facts, base_meta);
    var bad_dk = base_meta;
    bad_dk.DK = 256;
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&DENSE_NAX_CONTRACT, .metal, &dense_facts, bad_dk));
    var bad_wn = base_meta;
    bad_wn.wn = 4;
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&DENSE_NAX_CONTRACT, .metal, &dense_facts, bad_wn));
    var bad_kl = base_meta;
    bad_kl.kL = 32;
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&DENSE_NAX_CONTRACT, .metal, &dense_facts, bad_kl));
    var bad_ql = base_meta;
    bad_ql.qL = 8;
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&DENSE_NAX_CONTRACT, .metal, &dense_facts, bad_ql));
    var bad_causal = base_meta;
    bad_causal.do_causal = false;
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&DENSE_NAX_CONTRACT, .metal, &dense_facts, bad_causal));
    var bad_oob_stride = base_meta;
    bad_oob_stride.k_strides = .{ 2 * 64 * 192, 1 << 20, 192 };
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&DENSE_NAX_CONTRACT, .metal, &dense_facts, bad_oob_stride));
    var bad_overlap_o = base_meta;
    bad_overlap_o.o_strides = .{ 64 * 4 * 128, 0, 4 * 128 };
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&DENSE_NAX_CONTRACT, .metal, &dense_facts, bad_overlap_o));
    var bad_overlap_o2 = base_meta;
    bad_overlap_o2.o_strides = .{ 64 * 4 * 128, 64, 4 * 128 };
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&DENSE_NAX_CONTRACT, .metal, &dense_facts, bad_overlap_o2));

    const q8_facts: op_contract.Facts(DenseNax256Q8Arg) = .init(.{
        .qi = common.makeFakeFacts(&.{1 << 20}, .int8, 1),
        .ki = common.makeFakeFacts(&.{1 << 20}, .int8, 2),
        .qs_buf = common.makeFakeFacts(&.{1 << 20}, .float32, 3),
        .ks = common.makeFakeFacts(&.{1 << 20}, .float32, 4),
        .v = common.makeFakeFacts(&.{1 << 20}, .bfloat16, 5),
        .sinks = common.makeFakeFacts(&.{1 << 20}, .bfloat16, 6),
        .state_in = common.makeFakeFacts(&.{1 << 20}, .float32, 7),
        .out = common.makeFakeFacts(&.{1 << 20}, .bfloat16, 8),
        .state_out = common.makeFakeFacts(&.{1 << 20}, .float32, 9),
    });
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&DENSE_256Q8_CONTRACT, .metal, &q8_facts, .{
        .B = 1, .H = 6, .HKV = 1, .qL = 16, .kL = 400, .scale = 0.0625, .v_strides = .{ 400 * 256, 400 * 256, 256 }, .o_strides = .{ 16 * 6 * 256, 256, 6 * 256 },
    }));
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&DENSE_256Q8_CONTRACT, .metal, &q8_facts, .{
        .B = 1, .H = 6, .HKV = 1, .qL = 64, .kL = 400, .scale = 0.0625, .v_strides = .{ 400 * 256, 400 * 256, 1 << 20 }, .o_strides = .{ 64 * 6 * 256, 256, 6 * 256 },
    }));
}
