// SPDX-License-Identifier: Apache-2.0
//! Fail-closed runtime dispatch for Packed-KV Affine MPP Attention (`msv_qkv_mpp`, `DK=256`,
//! `PAGE=32`, `BITS in {4, 8}`, `GS in {32, 64, 128, 256}`, `MPAD in {8..56}`, `bf16` & `f16`).

const std = @import("std");
const qs = @import("quicksilver");
const gen = @import("turbonax_fusion_generated");
const graphs = @import("graphs.zig");
const common = @import("common.zig");

const op_contract = qs.op_contract;
const Route = common.Route;

pub const PAGE: u32 = 32;
pub const MAX_SPLITS: u32 = 128;
pub const PAGES_PER_SPLIT: u32 = 8;
pub const MAX_TQ: u32 = 8;
pub const DK: u32 = 256;
pub const MAX_PADDED_ROWS: u32 = 56;

/// Key splits for `t_k` keys: one per 8 pages, clamped to `1..128` (exact match to v1 `qkv_mpp.splits`).
pub fn splits(t_k: u32) u32 {
    const pages = (t_k + PAGE - 1) / PAGE;
    return std.math.clamp(pages / PAGES_PER_SPLIT, 1, MAX_SPLITS);
}

/// Query rows padded to matmul2d's multiple of 8 (exact match to v1 `qkv_mpp.paddedRows`).
pub fn paddedRows(gqa: u32, t_q: u32) u32 {
    return ((gqa * t_q + 7) / 8) * 8;
}

pub const QkvMppMeta = struct {
    h_kv: u32,
    gqa: u32,
    t_q: u32,
    t_k: u32,
    bits: u8,
    gs: u32,
    nsplit: u32,
    scale: f32,
    kq_sh: i64,
    kq_ss: i64,
    ks_sh: i64,
    ks_ss: i64,
    vq_sh: i64,
    vq_ss: i64,
    vs_sh: i64,
    vs_ss: i64,
};

pub const QkvMppBuffers = struct {
    q: qs.Tensor,
    kq: qs.Tensor,
    ksc: qs.Tensor,
    kbi: qs.Tensor,
    vq: qs.Tensor,
    vsc: qs.Tensor,
    vbi: qs.Tensor,
    m_out: qs.Tensor,
    l_out: qs.Tensor,
    o_out: qs.Tensor,
};

pub const QkvMppArg = enum(u8) {
    q = 0,
    kq = 1,
    ksc = 2,
    kbi = 3,
    vq = 4,
    vsc = 5,
    vbi = 6,
    m_out = 7,
    l_out = 8,
    o_out = 9,
};

pub const QkvMppDims = struct {
    mpad: u32,
    dtype: qs.DType,
};

fn validateQkvMpp(
    facts: *const op_contract.Facts(QkvMppArg),
    meta: QkvMppMeta,
) op_contract.Error!op_contract.Need(QkvMppArg, QkvMppDims) {
    if (meta.h_kv == 0 or meta.gqa == 0 or meta.t_q == 0 or meta.t_q > MAX_TQ or meta.t_k == 0) return error.InvalidShape;
    if (meta.nsplit == 0 or meta.nsplit > MAX_SPLITS) return error.InvalidShape;
    if (meta.bits != 4 and meta.bits != 8) return error.InvalidShape;
    if (meta.gs != 32 and meta.gs != 64 and meta.gs != 128 and meta.gs != 256) return error.InvalidShape;
    const mpad = paddedRows(meta.gqa, meta.t_q);
    if (mpad == 0 or mpad > MAX_PADDED_ROWS) return error.InvalidShape;

    const qf = facts.get(.q) orelse return error.InvalidShape;
    const kqf = facts.get(.kq) orelse return error.InvalidShape;
    const kscf = facts.get(.ksc) orelse return error.InvalidShape;
    const kbif = facts.get(.kbi) orelse return error.InvalidShape;
    const vqf = facts.get(.vq) orelse return error.InvalidShape;
    const vscf = facts.get(.vsc) orelse return error.InvalidShape;
    const vbif = facts.get(.vbi) orelse return error.InvalidShape;
    if (qf.dtype != kscf.dtype or qf.dtype != kbif.dtype or qf.dtype != vscf.dtype or qf.dtype != vbif.dtype) {
        return error.InvalidDType;
    }
    // Single scale/bias stride pair requires matching layout between scale and bias views.
    if (kscf.ndim == 4 and kbif.ndim == 4 and !std.mem.eql(i64, kscf.strides[0..4], kbif.strides[0..4])) {
        return error.InvalidShape;
    }
    if (vscf.ndim == 4 and vbif.ndim == 4 and !std.mem.eql(i64, vscf.strides[0..4], vbif.strides[0..4])) {
        return error.InvalidShape;
    }

    const vpw: u32 = 32 / @as(u32, meta.bits);
    const ng: u32 = DK / meta.gs;
    try common.checkStridedBuffer4(kqf, .{ 1, meta.h_kv, meta.t_k, DK / vpw }, .{ 0, meta.kq_sh, meta.kq_ss, 1 });
    try common.checkStridedBuffer4(kscf, .{ 1, meta.h_kv, meta.t_k, ng }, .{ 0, meta.ks_sh, meta.ks_ss, 1 });
    try common.checkStridedBuffer4(kbif, .{ 1, meta.h_kv, meta.t_k, ng }, .{ 0, meta.ks_sh, meta.ks_ss, 1 });
    try common.checkStridedBuffer4(vqf, .{ 1, meta.h_kv, meta.t_k, DK / vpw }, .{ 0, meta.vq_sh, meta.vq_ss, 1 });
    try common.checkStridedBuffer4(vscf, .{ 1, meta.h_kv, meta.t_k, ng }, .{ 0, meta.vs_sh, meta.vs_ss, 1 });
    try common.checkStridedBuffer4(vbif, .{ 1, meta.h_kv, meta.t_k, ng }, .{ 0, meta.vs_sh, meta.vs_ss, 1 });
    const hkv_tk = try op_contract.checkedMulU64(meta.h_kv, meta.t_k);
    const ml_elems = try op_contract.checkedMulU64(try op_contract.checkedMulU64(meta.h_kv, meta.nsplit), mpad);
    return .{
        .dims = .{ .mpad = mpad, .dtype = qf.dtype },
        .elems = .init(.{
            .q = try op_contract.checkedMulU64(try op_contract.checkedMulU64(meta.h_kv, mpad), DK),
            .kq = try op_contract.checkedMulU64(hkv_tk, DK / vpw),
            .ksc = try op_contract.checkedMulU64(hkv_tk, ng),
            .kbi = try op_contract.checkedMulU64(hkv_tk, ng),
            .vq = try op_contract.checkedMulU64(hkv_tk, DK / vpw),
            .vsc = try op_contract.checkedMulU64(hkv_tk, ng),
            .vbi = try op_contract.checkedMulU64(hkv_tk, ng),
            .m_out = ml_elems,
            .l_out = ml_elems,
            .o_out = try op_contract.checkedMulU64(ml_elems, DK),
        }),
    };
}

const BF16_F16 = op_contract.DTypeSet.fromSlice(&.{ .bfloat16, .float16 });
const ANY_RANK = op_contract.Rank.range(1, 4);

const QKV_MPP_CONTRACT: op_contract.OpContract(QkvMppArg, Route, QkvMppMeta, QkvMppDims) = .{
    .args = .init(.{
        .q = .{ .role = .buffer_ro, .required = true, .rank = ANY_RANK, .dtypes = BF16_F16, .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .at_least, .in_place_with = null },
        .kq = .{ .role = .buffer_ro, .required = true, .rank = ANY_RANK, .dtypes = op_contract.DTypeSet.only(.uint32), .dtype_as = null, .layout = .init(.{ .metal = .strided }), .extent = .at_least, .in_place_with = null },
        .ksc = .{ .role = .buffer_ro, .required = true, .rank = ANY_RANK, .dtypes = BF16_F16, .dtype_as = @intFromEnum(QkvMppArg.q), .layout = .init(.{ .metal = .strided }), .extent = .at_least, .in_place_with = null },
        .kbi = .{ .role = .buffer_ro, .required = true, .rank = ANY_RANK, .dtypes = BF16_F16, .dtype_as = @intFromEnum(QkvMppArg.q), .layout = .init(.{ .metal = .strided }), .extent = .at_least, .in_place_with = null },
        .vq = .{ .role = .buffer_ro, .required = true, .rank = ANY_RANK, .dtypes = op_contract.DTypeSet.only(.uint32), .dtype_as = null, .layout = .init(.{ .metal = .strided }), .extent = .at_least, .in_place_with = null },
        .vsc = .{ .role = .buffer_ro, .required = true, .rank = ANY_RANK, .dtypes = BF16_F16, .dtype_as = @intFromEnum(QkvMppArg.q), .layout = .init(.{ .metal = .strided }), .extent = .at_least, .in_place_with = null },
        .vbi = .{ .role = .buffer_ro, .required = true, .rank = ANY_RANK, .dtypes = BF16_F16, .dtype_as = @intFromEnum(QkvMppArg.q), .layout = .init(.{ .metal = .strided }), .extent = .at_least, .in_place_with = null },
        .m_out = .{ .role = .buffer_wo, .required = true, .rank = ANY_RANK, .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .at_least, .in_place_with = null },
        .l_out = .{ .role = .buffer_wo, .required = true, .rank = ANY_RANK, .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .at_least, .in_place_with = null },
        .o_out = .{ .role = .buffer_wo, .required = true, .rank = ANY_RANK, .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .at_least, .in_place_with = null },
    }),
    .kernels = .init(.{ .metal = &.{
        gen.attn_qkv_mpp_b4_m8_bf16_metal_fn,  gen.attn_qkv_mpp_b4_m16_bf16_metal_fn,
        gen.attn_qkv_mpp_b4_m24_bf16_metal_fn, gen.attn_qkv_mpp_b4_m32_bf16_metal_fn,
        gen.attn_qkv_mpp_b4_m40_bf16_metal_fn, gen.attn_qkv_mpp_b4_m48_bf16_metal_fn,
        gen.attn_qkv_mpp_b4_m56_bf16_metal_fn, gen.attn_qkv_mpp_b8_m8_bf16_metal_fn,
        gen.attn_qkv_mpp_b8_m16_bf16_metal_fn, gen.attn_qkv_mpp_b8_m24_bf16_metal_fn,
        gen.attn_qkv_mpp_b8_m32_bf16_metal_fn, gen.attn_qkv_mpp_b8_m40_bf16_metal_fn,
        gen.attn_qkv_mpp_b8_m48_bf16_metal_fn, gen.attn_qkv_mpp_b8_m56_bf16_metal_fn,
        gen.attn_qkv_mpp_b4_m8_f16_metal_fn,   gen.attn_qkv_mpp_b4_m16_f16_metal_fn,
        gen.attn_qkv_mpp_b4_m24_f16_metal_fn,  gen.attn_qkv_mpp_b4_m32_f16_metal_fn,
        gen.attn_qkv_mpp_b4_m40_f16_metal_fn,  gen.attn_qkv_mpp_b4_m48_f16_metal_fn,
        gen.attn_qkv_mpp_b4_m56_f16_metal_fn,  gen.attn_qkv_mpp_b8_m8_f16_metal_fn,
        gen.attn_qkv_mpp_b8_m16_f16_metal_fn,  gen.attn_qkv_mpp_b8_m24_f16_metal_fn,
        gen.attn_qkv_mpp_b8_m32_f16_metal_fn,  gen.attn_qkv_mpp_b8_m40_f16_metal_fn,
        gen.attn_qkv_mpp_b8_m48_f16_metal_fn,  gen.attn_qkv_mpp_b8_m56_f16_metal_fn,
    } }),
    .dims = validateQkvMpp,
};

fn qkvMppBundle(bits: u8, mpad: u32, dt: qs.DType) qs.KernelBundle {
    const idx: usize = (@as(usize, @intFromBool(dt == .float16)) * 14) +
        (@as(usize, @intFromBool(bits == 8)) * 7) +
        ((mpad / 8) - 1);
    return ALL_BUNDLES[idx];
}

const ALL_BUNDLES = [_]qs.KernelBundle{
    .{ .fn_name_z = gen.attn_qkv_mpp_b4_m8_bf16_metal_fn, .msl_source = gen.attn_qkv_mpp_b4_m8_bf16_metal_msl, .math_mode = gen.attn_qkv_mpp_b4_m8_bf16_metal_math_mode },
    .{ .fn_name_z = gen.attn_qkv_mpp_b4_m16_bf16_metal_fn, .msl_source = gen.attn_qkv_mpp_b4_m16_bf16_metal_msl, .math_mode = gen.attn_qkv_mpp_b4_m16_bf16_metal_math_mode },
    .{ .fn_name_z = gen.attn_qkv_mpp_b4_m24_bf16_metal_fn, .msl_source = gen.attn_qkv_mpp_b4_m24_bf16_metal_msl, .math_mode = gen.attn_qkv_mpp_b4_m24_bf16_metal_math_mode },
    .{ .fn_name_z = gen.attn_qkv_mpp_b4_m32_bf16_metal_fn, .msl_source = gen.attn_qkv_mpp_b4_m32_bf16_metal_msl, .math_mode = gen.attn_qkv_mpp_b4_m32_bf16_metal_math_mode },
    .{ .fn_name_z = gen.attn_qkv_mpp_b4_m40_bf16_metal_fn, .msl_source = gen.attn_qkv_mpp_b4_m40_bf16_metal_msl, .math_mode = gen.attn_qkv_mpp_b4_m40_bf16_metal_math_mode },
    .{ .fn_name_z = gen.attn_qkv_mpp_b4_m48_bf16_metal_fn, .msl_source = gen.attn_qkv_mpp_b4_m48_bf16_metal_msl, .math_mode = gen.attn_qkv_mpp_b4_m48_bf16_metal_math_mode },
    .{ .fn_name_z = gen.attn_qkv_mpp_b4_m56_bf16_metal_fn, .msl_source = gen.attn_qkv_mpp_b4_m56_bf16_metal_msl, .math_mode = gen.attn_qkv_mpp_b4_m56_bf16_metal_math_mode },
    .{ .fn_name_z = gen.attn_qkv_mpp_b8_m8_bf16_metal_fn, .msl_source = gen.attn_qkv_mpp_b8_m8_bf16_metal_msl, .math_mode = gen.attn_qkv_mpp_b8_m8_bf16_metal_math_mode },
    .{ .fn_name_z = gen.attn_qkv_mpp_b8_m16_bf16_metal_fn, .msl_source = gen.attn_qkv_mpp_b8_m16_bf16_metal_msl, .math_mode = gen.attn_qkv_mpp_b8_m16_bf16_metal_math_mode },
    .{ .fn_name_z = gen.attn_qkv_mpp_b8_m24_bf16_metal_fn, .msl_source = gen.attn_qkv_mpp_b8_m24_bf16_metal_msl, .math_mode = gen.attn_qkv_mpp_b8_m24_bf16_metal_math_mode },
    .{ .fn_name_z = gen.attn_qkv_mpp_b8_m32_bf16_metal_fn, .msl_source = gen.attn_qkv_mpp_b8_m32_bf16_metal_msl, .math_mode = gen.attn_qkv_mpp_b8_m32_bf16_metal_math_mode },
    .{ .fn_name_z = gen.attn_qkv_mpp_b8_m40_bf16_metal_fn, .msl_source = gen.attn_qkv_mpp_b8_m40_bf16_metal_msl, .math_mode = gen.attn_qkv_mpp_b8_m40_bf16_metal_math_mode },
    .{ .fn_name_z = gen.attn_qkv_mpp_b8_m48_bf16_metal_fn, .msl_source = gen.attn_qkv_mpp_b8_m48_bf16_metal_msl, .math_mode = gen.attn_qkv_mpp_b8_m48_bf16_metal_math_mode },
    .{ .fn_name_z = gen.attn_qkv_mpp_b8_m56_bf16_metal_fn, .msl_source = gen.attn_qkv_mpp_b8_m56_bf16_metal_msl, .math_mode = gen.attn_qkv_mpp_b8_m56_bf16_metal_math_mode },
    .{ .fn_name_z = gen.attn_qkv_mpp_b4_m8_f16_metal_fn, .msl_source = gen.attn_qkv_mpp_b4_m8_f16_metal_msl, .math_mode = gen.attn_qkv_mpp_b4_m8_f16_metal_math_mode },
    .{ .fn_name_z = gen.attn_qkv_mpp_b4_m16_f16_metal_fn, .msl_source = gen.attn_qkv_mpp_b4_m16_f16_metal_msl, .math_mode = gen.attn_qkv_mpp_b4_m16_f16_metal_math_mode },
    .{ .fn_name_z = gen.attn_qkv_mpp_b4_m24_f16_metal_fn, .msl_source = gen.attn_qkv_mpp_b4_m24_f16_metal_msl, .math_mode = gen.attn_qkv_mpp_b4_m24_f16_metal_math_mode },
    .{ .fn_name_z = gen.attn_qkv_mpp_b4_m32_f16_metal_fn, .msl_source = gen.attn_qkv_mpp_b4_m32_f16_metal_msl, .math_mode = gen.attn_qkv_mpp_b4_m32_f16_metal_math_mode },
    .{ .fn_name_z = gen.attn_qkv_mpp_b4_m40_f16_metal_fn, .msl_source = gen.attn_qkv_mpp_b4_m40_f16_metal_msl, .math_mode = gen.attn_qkv_mpp_b4_m40_f16_metal_math_mode },
    .{ .fn_name_z = gen.attn_qkv_mpp_b4_m48_f16_metal_fn, .msl_source = gen.attn_qkv_mpp_b4_m48_f16_metal_msl, .math_mode = gen.attn_qkv_mpp_b4_m48_f16_metal_math_mode },
    .{ .fn_name_z = gen.attn_qkv_mpp_b4_m56_f16_metal_fn, .msl_source = gen.attn_qkv_mpp_b4_m56_f16_metal_msl, .math_mode = gen.attn_qkv_mpp_b4_m56_f16_metal_math_mode },
    .{ .fn_name_z = gen.attn_qkv_mpp_b8_m8_f16_metal_fn, .msl_source = gen.attn_qkv_mpp_b8_m8_f16_metal_msl, .math_mode = gen.attn_qkv_mpp_b8_m8_f16_metal_math_mode },
    .{ .fn_name_z = gen.attn_qkv_mpp_b8_m16_f16_metal_fn, .msl_source = gen.attn_qkv_mpp_b8_m16_f16_metal_msl, .math_mode = gen.attn_qkv_mpp_b8_m16_f16_metal_math_mode },
    .{ .fn_name_z = gen.attn_qkv_mpp_b8_m24_f16_metal_fn, .msl_source = gen.attn_qkv_mpp_b8_m24_f16_metal_msl, .math_mode = gen.attn_qkv_mpp_b8_m24_f16_metal_math_mode },
    .{ .fn_name_z = gen.attn_qkv_mpp_b8_m32_f16_metal_fn, .msl_source = gen.attn_qkv_mpp_b8_m32_f16_metal_msl, .math_mode = gen.attn_qkv_mpp_b8_m32_f16_metal_math_mode },
    .{ .fn_name_z = gen.attn_qkv_mpp_b8_m40_f16_metal_fn, .msl_source = gen.attn_qkv_mpp_b8_m40_f16_metal_msl, .math_mode = gen.attn_qkv_mpp_b8_m40_f16_metal_math_mode },
    .{ .fn_name_z = gen.attn_qkv_mpp_b8_m48_f16_metal_fn, .msl_source = gen.attn_qkv_mpp_b8_m48_f16_metal_msl, .math_mode = gen.attn_qkv_mpp_b8_m48_f16_metal_math_mode },
    .{ .fn_name_z = gen.attn_qkv_mpp_b8_m56_f16_metal_fn, .msl_source = gen.attn_qkv_mpp_b8_m56_f16_metal_msl, .math_mode = gen.attn_qkv_mpp_b8_m56_f16_metal_math_mode },
};

pub fn encodeQkvMpp(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    bufs: QkvMppBuffers,
    meta: QkvMppMeta,
) common.DispatchError!common.DispatchResult {
    const facts: op_contract.Facts(QkvMppArg) = .init(.{
        .q = bufs.q.facts(), .kq = bufs.kq.facts(), .ksc = bufs.ksc.facts(), .kbi = bufs.kbi.facts(),
        .vq = bufs.vq.facts(), .vsc = bufs.vsc.facts(), .vbi = bufs.vbi.facts(),
        .m_out = bufs.m_out.facts(), .l_out = bufs.l_out.facts(), .o_out = bufs.o_out.facts(),
    });
    const v = try op_contract.validate(&QKV_MPP_CONTRACT, .metal, &facts, meta);
    var fc: qs.FnConstants = .{};
    try fc.putInt32(0, @intCast(meta.gs));
    try fc.putInt32(1, @intCast(meta.gqa));
    try fc.putInt32(2, @intCast(meta.t_q));
    const compiled = try common.compileAndValidatePipelineFc(
        dev,
        cache,
        qkvMppBundle(meta.bits, v.dims.mpad, v.dims.dtype),
        true,
        .{ .required_tg_threads = 256, .required_simdgroups = 8 },
        &fc,
    );

    const p: graphs.AttnQkvMppParams = .{
        .nsplit = meta.nsplit,
        .tk = @intCast(meta.t_k),
        .gqa = @intCast(meta.gqa),
        .tq = @intCast(meta.t_q),
        .gs = @intCast(meta.gs),
        .scale = meta.scale,
        .kq_sh_lo = common.packI64Lo(meta.kq_sh),
        .kq_sh_hi = common.packI64Hi(meta.kq_sh),
        .kq_ss_lo = common.packI64Lo(meta.kq_ss),
        .kq_ss_hi = common.packI64Hi(meta.kq_ss),
        .ks_sh_lo = common.packI64Lo(meta.ks_sh),
        .ks_sh_hi = common.packI64Hi(meta.ks_sh),
        .ks_ss_lo = common.packI64Lo(meta.ks_ss),
        .ks_ss_hi = common.packI64Hi(meta.ks_ss),
        .vq_sh_lo = common.packI64Lo(meta.vq_sh),
        .vq_sh_hi = common.packI64Hi(meta.vq_sh),
        .vq_ss_lo = common.packI64Lo(meta.vq_ss),
        .vq_ss_hi = common.packI64Hi(meta.vq_ss),
        .vs_sh_lo = common.packI64Lo(meta.vs_sh),
        .vs_sh_hi = common.packI64Hi(meta.vs_sh),
        .vs_ss_lo = common.packI64Lo(meta.vs_ss),
        .vs_ss_hi = common.packI64Hi(meta.vs_ss),
    };

    const grid = [3]u32{ 1, meta.h_kv, meta.nsplit };
    const tg = [3]u32{ 256, 1, 1 };
    const root = graphs.graph_attn_qkv_mpp_b4_m8_bf16.single;
    const ticket = v.ticket();
    try common.bindPipeline(enc, ticket, compiled);
    try enc.setTensorReadOnly(bufs.q, comptime common.bufSlot(root, "q"));
    try enc.setTensorReadOnly(bufs.kq, comptime common.bufSlot(root, "kq"));
    try enc.setTensorReadOnly(bufs.ksc, comptime common.bufSlot(root, "ksc"));
    try enc.setTensorReadOnly(bufs.kbi, comptime common.bufSlot(root, "kbi"));
    try enc.setTensorReadOnly(bufs.vq, comptime common.bufSlot(root, "vq"));
    try enc.setTensorReadOnly(bufs.vsc, comptime common.bufSlot(root, "vsc"));
    try enc.setTensorReadOnly(bufs.vbi, comptime common.bufSlot(root, "vbi"));
    try enc.setTensor(bufs.m_out, comptime common.bufSlot(root, "m_out"));
    try enc.setTensor(bufs.l_out, comptime common.bufSlot(root, "l_out"));
    try enc.setTensor(bufs.o_out, comptime common.bufSlot(root, "o_out"));
    try enc.setValue(graphs.AttnQkvMppParams, &p, comptime common.paramsSlot(root));
    try enc.launchThreadgroups(ticket, grid, tg);
    return .{ .grid = grid, .tg = tg, .metrics = compiled.metrics };
}

pub fn allServedBundles() []const qs.KernelBundle {
    return &ALL_BUNDLES;
}

comptime {
    const qkv_bufs = &[_][]const u8{ "q", "kq", "ksc", "kbi", "vq", "vsc", "vbi", "m_out", "l_out", "o_out" };
    const ref_r = graphs.graph_attn_qkv_mpp_b4_m8_bf16.single;
    for ([_]@TypeOf(ref_r){
        graphs.graph_attn_qkv_mpp_b4_m16_bf16.single, graphs.graph_attn_qkv_mpp_b4_m24_bf16.single,
        graphs.graph_attn_qkv_mpp_b4_m32_bf16.single, graphs.graph_attn_qkv_mpp_b4_m40_bf16.single,
        graphs.graph_attn_qkv_mpp_b4_m48_bf16.single, graphs.graph_attn_qkv_mpp_b4_m56_bf16.single,
        graphs.graph_attn_qkv_mpp_b8_m8_bf16.single,  graphs.graph_attn_qkv_mpp_b8_m16_bf16.single,
        graphs.graph_attn_qkv_mpp_b8_m24_bf16.single, graphs.graph_attn_qkv_mpp_b8_m32_bf16.single,
        graphs.graph_attn_qkv_mpp_b8_m40_bf16.single, graphs.graph_attn_qkv_mpp_b8_m48_bf16.single,
        graphs.graph_attn_qkv_mpp_b8_m56_bf16.single, graphs.graph_attn_qkv_mpp_b4_m8_f16.single,
        graphs.graph_attn_qkv_mpp_b4_m16_f16.single,  graphs.graph_attn_qkv_mpp_b4_m24_f16.single,
        graphs.graph_attn_qkv_mpp_b4_m32_f16.single,  graphs.graph_attn_qkv_mpp_b4_m40_f16.single,
        graphs.graph_attn_qkv_mpp_b4_m48_f16.single,  graphs.graph_attn_qkv_mpp_b4_m56_f16.single,
        graphs.graph_attn_qkv_mpp_b8_m8_f16.single,   graphs.graph_attn_qkv_mpp_b8_m16_f16.single,
        graphs.graph_attn_qkv_mpp_b8_m24_f16.single,  graphs.graph_attn_qkv_mpp_b8_m32_f16.single,
        graphs.graph_attn_qkv_mpp_b8_m40_f16.single,  graphs.graph_attn_qkv_mpp_b8_m48_f16.single,
        graphs.graph_attn_qkv_mpp_b8_m56_f16.single,
    }) |other| common.assertSameAbiSlots(ref_r, other, qkv_bufs);
}

test "attn/qkv_mpp: splits, paddedRows, and negative contract checks" {
    try std.testing.expectEqual(@as(u32, 2), splits(700));
    try std.testing.expectEqual(@as(u32, 11), splits(3000));
    try std.testing.expectEqual(@as(u32, 1), splits(72));
    try std.testing.expectEqual(@as(u32, 24), paddedRows(6, 4));
    try std.testing.expectEqual(@as(u32, 56), paddedRows(7, 8));

    const facts: op_contract.Facts(QkvMppArg) = .init(.{
        .q = common.makeFakeFacts(&.{1 << 22}, .bfloat16, 1),
        .kq = common.makeFakeFacts(&.{1 << 22}, .uint32, 2),
        .ksc = common.makeFakeFacts(&.{1 << 22}, .bfloat16, 3),
        .kbi = common.makeFakeFacts(&.{1 << 22}, .bfloat16, 4),
        .vq = common.makeFakeFacts(&.{1 << 22}, .uint32, 5),
        .vsc = common.makeFakeFacts(&.{1 << 22}, .bfloat16, 6),
        .vbi = common.makeFakeFacts(&.{1 << 22}, .bfloat16, 7),
        .m_out = common.makeFakeFacts(&.{1 << 22}, .float32, 8),
        .l_out = common.makeFakeFacts(&.{1 << 22}, .float32, 9),
        .o_out = common.makeFakeFacts(&.{1 << 22}, .float32, 10),
    });
    const base: QkvMppMeta = .{
        .h_kv = 4, .gqa = 6, .t_q = 4, .t_k = 700, .bits = 8, .gs = 64, .nsplit = 2, .scale = 0.0625,
        .kq_sh = 700 * 64, .kq_ss = 64, .ks_sh = 700 * 4, .ks_ss = 4, .vq_sh = 700 * 64, .vq_ss = 64, .vs_sh = 700 * 4, .vs_ss = 4,
    };
    _ = try op_contract.validate(&QKV_MPP_CONTRACT, .metal, &facts, base);
    var bad_mpad = base;
    bad_mpad.gqa = 8;
    bad_mpad.t_q = 8; // 64 > 56
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&QKV_MPP_CONTRACT, .metal, &facts, bad_mpad));
    var bad_stride = base;
    bad_stride.kq_sh = 1 << 22;
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&QKV_MPP_CONTRACT, .metal, &facts, bad_stride));
    var diff_kbi_facts = facts;
    var ksc4 = common.makeFakeFacts(&.{ 1, 4, 700, 4 }, .bfloat16, 3);
    const kbi4 = common.makeFakeFacts(&.{ 1, 4, 700, 4 }, .bfloat16, 4);
    ksc4.strides[1] = 800 * 4;
    diff_kbi_facts.set(.ksc, ksc4);
    diff_kbi_facts.set(.kbi, kbi4);
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&QKV_MPP_CONTRACT, .metal, &diff_kbi_facts, base));
    var bad_gs = base;
    bad_gs.gs = 48;
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&QKV_MPP_CONTRACT, .metal, &facts, bad_gs));
}
