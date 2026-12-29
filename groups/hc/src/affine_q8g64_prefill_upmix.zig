// SPDX-License-Identifier: Apache-2.0
//! Fail-closed Quicksilver CBC runtime dispatch for `HcAffineQ8G64PrefillUpMixCore`
//! (1 NAX Metal 4.0 KGDAG graph: `hc_affine_q8g64_prefill_upmix`, any `M >= 1`).
//!
//! ## Ordering contract
//! Runs on a caller-owned single-CommandBuffer `qs.Encoder`. Caller MUST issue
//! `enc.memoryBarrierBuffers()` after `act` (`silu(down)`) and `xn` (`encodeHcAffineQ8G64PrefillNorm`)
//! are written before calling `encodeHcAffineQ8G64PrefillUpMix`, and again before downstream
//! kernels read `mixed`.

const std = @import("std");
const qs = @import("quicksilver");
const fusion_gen = @import("turbonax_fusion_generated");
const graphs = @import("graphs.zig");
const common = @import("common.zig");

const op_contract = qs.op_contract;

pub const SIMD_WIDTH: u32 = 32;
pub const TG_THREADS: u32 = graphs.AFFINE_Q8G64_PREFILL_UPMIX_TG_THREADS; // 128
pub const BM: u32 = graphs.AFFINE_Q8G64_PREFILL_UPMIX_BM; // 64
pub const BM128_TG_THREADS: u32 = graphs.AFFINE_Q8G64_PREFILL_UPMIX_BM128_TG_THREADS; // 256
pub const BM128: u32 = graphs.AFFINE_Q8G64_PREFILL_UPMIX_BM128; // 128
pub const H_TILE: u32 = graphs.AFFINE_Q8G64_PREFILL_UPMIX_H_TILE; // 16
pub const SUPPORTED_HC: u32 = graphs.SUPPORTED_HC; // 4
pub const SUPPORTED_HIDDEN: u32 = graphs.SUPPORTED_HIDDEN; // 2048
pub const SUPPORTED_K: u32 = graphs.SUPPORTED_K; // 8192
pub const SUPPORTED_N_DOWN: u32 = graphs.SUPPORTED_N_DOWN; // 256
pub const GROUP_SIZE: u32 = graphs.AFFINE_Q8G64_GROUP_SIZE; // 64
pub const PACK_FACTOR: u32 = graphs.AFFINE_Q8G64_PACK_FACTOR; // 4
pub const SIGTAB_ELEMS: u32 = graphs.SIGTAB_ELEMS; // 65536

pub const HcAffineQ8G64PrefillUpMixSpec = struct {
    /// Post-SiLU down activations `[M, 256]` or `[1, M, 256]`, BF16.
    act: qs.Tensor,
    /// Packed affine 8-bit up weights `[8192, 64]`, U32.
    up_w: qs.Tensor,
    /// Affine G64 up scales `[8192, 4]`, BF16.
    up_s: qs.Tensor,
    /// Affine G64 up biases `[8192, 4]`, BF16.
    up_b: qs.Tensor,
    /// Normalized streams `[M, 8192]`, `[1, M, 8192]`, `[M, 4, 2048]`, or `[1, M, 4, 2048]`, BF16.
    xn: qs.Tensor,
    /// 65,536-entry BF16 sigmoid lookup table `[65536]`, BF16.
    sigtab: qs.Tensor,
    /// Mixed output `[M, 2048]` or `[1, M, 2048]`, BF16, non-aliasing.
    mixed: qs.Tensor,
};

pub const HcAffineQ8G64PrefillUpMixExtra = struct {};

pub const HcAffineQ8G64PrefillUpMixArg = enum(u8) {
    act,
    up_w,
    up_s,
    up_b,
    xn,
    sigtab,
    mixed,
};

pub const HcAffineQ8G64PrefillUpMixDims = struct {
    m_rows: u32,
};

fn parseActRows(f: op_contract.ArgFacts) op_contract.Error!u32 {
    if (f.ndim == 2) {
        if (f.shape[1] != SUPPORTED_N_DOWN) return error.InvalidShape;
        return op_contract.checkedPosDimU32(f.shape[0]);
    } else if (f.ndim == 3) {
        if (f.shape[0] != 1 or f.shape[2] != SUPPORTED_N_DOWN) return error.InvalidShape;
        return op_contract.checkedPosDimU32(f.shape[1]);
    }
    return error.InvalidShape;
}

fn parseStreamRows(f: op_contract.ArgFacts) op_contract.Error!u32 {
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
    } else if (f.ndim == 4) {
        if (f.shape[0] == 1 and f.shape[2] == SUPPORTED_HC and f.shape[3] == SUPPORTED_HIDDEN) {
            return op_contract.checkedPosDimU32(f.shape[1]);
        }
    }
    return error.InvalidShape;
}

fn checkMixedShape(f: op_contract.ArgFacts, m: u32) op_contract.Error!void {
    const m_i: i32 = @intCast(m);
    if (f.ndim == 2) {
        if (f.shape[0] != m_i or f.shape[1] != SUPPORTED_HIDDEN) return error.InvalidShape;
    } else if (f.ndim == 3) {
        if (f.shape[0] != 1 or f.shape[1] != m_i or f.shape[2] != SUPPORTED_HIDDEN) return error.InvalidShape;
    } else return error.InvalidShape;
}

fn validateUpMixDims(
    facts: *const op_contract.Facts(HcAffineQ8G64PrefillUpMixArg),
    _: HcAffineQ8G64PrefillUpMixExtra,
) op_contract.Error!op_contract.Need(HcAffineQ8G64PrefillUpMixArg, HcAffineQ8G64PrefillUpMixDims) {
    const af = facts.get(.act) orelse return error.InvalidShape;
    const uwf = facts.get(.up_w) orelse return error.InvalidShape;
    const usf = facts.get(.up_s) orelse return error.InvalidShape;
    const ubf = facts.get(.up_b) orelse return error.InvalidShape;
    const xnf = facts.get(.xn) orelse return error.InvalidShape;
    const stf = facts.get(.sigtab) orelse return error.InvalidShape;
    const mf = facts.get(.mixed) orelse return error.InvalidShape;

    const m = try parseActRows(af);
    if ((try parseStreamRows(xnf)) != m) return error.InvalidShape;
    try checkMixedShape(mf, m);

    const packed_r: i32 = @intCast(SUPPORTED_N_DOWN / PACK_FACTOR); // 64
    const groups_r: i32 = @intCast(SUPPORTED_N_DOWN / GROUP_SIZE); // 4
    if (uwf.shape[0] != SUPPORTED_K or uwf.shape[1] != packed_r) return error.InvalidShape;
    if (usf.shape[0] != SUPPORTED_K or usf.shape[1] != groups_r) return error.InvalidShape;
    if (ubf.shape[0] != SUPPORTED_K or ubf.shape[1] != groups_r) return error.InvalidShape;
    if (stf.shape[0] != SIGTAB_ELEMS) return error.InvalidShape;
    if (!op_contract.isByteOffsetAligned(uwf, 16)) return error.InvalidShape;
    if (!op_contract.isByteOffsetAligned(af, 8)) return error.InvalidShape;
    if (!op_contract.isByteOffsetAligned(xnf, 8)) return error.InvalidShape;
    if (!op_contract.isByteOffsetAligned(mf, 8)) return error.InvalidShape;

    return .{
        .dims = .{ .m_rows = m },
        .elems = .init(.{
            .act = try op_contract.checkedMulU64(m, SUPPORTED_N_DOWN),
            .up_w = @as(u64, SUPPORTED_K) * (SUPPORTED_N_DOWN / PACK_FACTOR),
            .up_s = @as(u64, SUPPORTED_K) * (SUPPORTED_N_DOWN / GROUP_SIZE),
            .up_b = @as(u64, SUPPORTED_K) * (SUPPORTED_N_DOWN / GROUP_SIZE),
            .xn = try op_contract.checkedMulU64(m, SUPPORTED_K),
            .sigtab = SIGTAB_ELEMS,
            .mixed = try op_contract.checkedMulU64(m, SUPPORTED_HIDDEN),
        }),
    };
}

fn roArg(rank: op_contract.Rank, dt: op_contract.DType) op_contract.ArgContract(common.Route) {
    return .{ .role = .buffer_ro, .required = true, .rank = rank, .dtypes = op_contract.DTypeSet.only(dt), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null };
}

fn woArg(rank: op_contract.Rank, dt: op_contract.DType) op_contract.ArgContract(common.Route) {
    return .{ .role = .buffer_wo, .required = true, .rank = rank, .dtypes = op_contract.DTypeSet.only(dt), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null };
}

pub const HC_AFFINE_Q8G64_PREFILL_UPMIX_CONTRACT: op_contract.OpContract(
    HcAffineQ8G64PrefillUpMixArg,
    common.Route,
    HcAffineQ8G64PrefillUpMixExtra,
    HcAffineQ8G64PrefillUpMixDims,
) = .{
    .args = .init(.{
        .act = roArg(op_contract.Rank.range(2, 3), .bfloat16),
        .up_w = roArg(op_contract.Rank.exact(2), .uint32),
        .up_s = roArg(op_contract.Rank.exact(2), .bfloat16),
        .up_b = roArg(op_contract.Rank.exact(2), .bfloat16),
        .xn = roArg(op_contract.Rank.range(2, 4), .bfloat16),
        .sigtab = roArg(op_contract.Rank.exact(1), .bfloat16),
        .mixed = woArg(op_contract.Rank.range(2, 3), .bfloat16),
    }),
    .kernels = .init(.{
        .metal = &.{
            fusion_gen.hc_affine_q8g64_prefill_upmix_metal_fn,
            fusion_gen.hc_affine_q8g64_prefill_upmix_bm128_metal_fn,
        },
    }),
    .dims = validateUpMixDims,
};

fn encodeWithVariant(
    comptime bm128: bool,
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: HcAffineQ8G64PrefillUpMixSpec,
) common.DispatchError!common.DispatchResult {
    if (dev.vt.kind != .metal or !dev.info.supportsNax()) return error.UnsupportedOperation;
    const facts: op_contract.Facts(HcAffineQ8G64PrefillUpMixArg) = .init(.{
        .act = spec.act.facts(),
        .up_w = spec.up_w.facts(),
        .up_s = spec.up_s.facts(),
        .up_b = spec.up_b.facts(),
        .xn = spec.xn.facts(),
        .sigtab = spec.sigtab.facts(),
        .mixed = spec.mixed.facts(),
    });
    const v = try op_contract.validate(&HC_AFFINE_Q8G64_PREFILL_UPMIX_CONTRACT, .metal, &facts, .{});

    const root = if (bm128) graphs.graph_hc_affine_q8g64_prefill_upmix_bm128.single else graphs.graph_hc_affine_q8g64_prefill_upmix.single;
    const bundle: qs.KernelBundle = if (bm128) .{
        .fn_name_z = fusion_gen.hc_affine_q8g64_prefill_upmix_bm128_metal_fn,
        .msl_source = fusion_gen.hc_affine_q8g64_prefill_upmix_bm128_metal_msl,
        .math_mode = fusion_gen.hc_affine_q8g64_prefill_upmix_bm128_metal_math_mode,
    } else .{
        .fn_name_z = fusion_gen.hc_affine_q8g64_prefill_upmix_metal_fn,
        .msl_source = fusion_gen.hc_affine_q8g64_prefill_upmix_metal_msl,
        .math_mode = fusion_gen.hc_affine_q8g64_prefill_upmix_metal_math_mode,
    };
    const tg_threads: u32 = if (bm128) BM128_TG_THREADS else TG_THREADS;
    const bm: u32 = if (bm128) BM128 else BM;

    const pso = try cache.getOrCompileBundle(dev, bundle);
    const metrics: common.PsoMetrics = .{
        .max_total_threads_per_threadgroup = pso.max_tg_threads,
        .thread_execution_width = pso.simd_width,
        .static_tg_memory_bytes = graphs.AFFINE_Q8G64_PREFILL_UPMIX_SMEM_BYTES,
    };
    if (metrics.thread_execution_width != SIMD_WIDTH) return error.OccupancyFloorFailed;
    if (metrics.max_total_threads_per_threadgroup < tg_threads) return error.OccupancyFloorFailed;

    const p: graphs.HcAffineQ8G64PrefillUpMixParams = .{ .m_rows = v.dims.m_rows };
    const grid: [3]u32 = .{
        SUPPORTED_HIDDEN / H_TILE, // 128
        common.ceilDiv(v.dims.m_rows, bm),
        1,
    };
    const tg: [3]u32 = .{ tg_threads, 1, 1 };

    try enc.bindPipeline(v.ticket(), pso);
    try enc.setTensorReadOnly(spec.act, comptime common.bufSlot(root, "act"));
    try enc.setTensorReadOnly(spec.up_w, comptime common.bufSlot(root, "up_w"));
    try enc.setTensorReadOnly(spec.up_s, comptime common.bufSlot(root, "up_s"));
    try enc.setTensorReadOnly(spec.up_b, comptime common.bufSlot(root, "up_b"));
    try enc.setTensorReadOnly(spec.xn, comptime common.bufSlot(root, "xn"));
    try enc.setTensorReadOnly(spec.sigtab, comptime common.bufSlot(root, "sigtab"));
    try enc.setTensor(spec.mixed, comptime common.bufSlot(root, "mixed"));
    try enc.setBytes(&p, @sizeOf(@TypeOf(p)), comptime common.paramsSlot(root));
    try enc.launchThreadgroups(v.ticket(), grid, tg);

    return .{
        .graph_name = common.graphNameFromBundle(bundle),
        .grid = grid,
        .tg = tg,
        .metrics = metrics,
    };
}

pub fn encodeHcAffineQ8G64PrefillUpMixBm64(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: HcAffineQ8G64PrefillUpMixSpec,
) common.DispatchError!common.DispatchResult {
    return encodeWithVariant(false, dev, cache, enc, spec);
}

pub fn encodeHcAffineQ8G64PrefillUpMixBm128(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: HcAffineQ8G64PrefillUpMixSpec,
) common.DispatchError!common.DispatchResult {
    return encodeWithVariant(true, dev, cache, enc, spec);
}

pub fn encodeHcAffineQ8G64PrefillUpMix(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: HcAffineQ8G64PrefillUpMixSpec,
) common.DispatchError!common.DispatchResult {
    return encodeWithVariant(false, dev, cache, enc, spec);
}

test "hc affine q8g64 prefill upmix: comptime ABI slots" {
    const r = graphs.graph_hc_affine_q8g64_prefill_upmix.single;
    try std.testing.expectEqual(@as(u32, 0), comptime common.bufSlot(r, "act"));
    try std.testing.expectEqual(@as(u32, 1), comptime common.bufSlot(r, "up_w"));
    try std.testing.expectEqual(@as(u32, 2), comptime common.bufSlot(r, "up_s"));
    try std.testing.expectEqual(@as(u32, 3), comptime common.bufSlot(r, "up_b"));
    try std.testing.expectEqual(@as(u32, 4), comptime common.bufSlot(r, "xn"));
    try std.testing.expectEqual(@as(u32, 5), comptime common.bufSlot(r, "sigtab"));
    try std.testing.expectEqual(@as(u32, 6), comptime common.bufSlot(r, "mixed"));
    try std.testing.expectEqual(@as(u32, 7), comptime common.paramsSlot(r));
}

test "hc affine q8g64 prefill upmix: fail-closed contract validation" {
    const base: op_contract.Facts(HcAffineQ8G64PrefillUpMixArg) = .init(.{
        .act = common.makeFakeFacts(&.{ 129, 256 }, .bfloat16, 1),
        .up_w = common.makeFakeFacts(&.{ 8192, 64 }, .uint32, 2),
        .up_s = common.makeFakeFacts(&.{ 8192, 4 }, .bfloat16, 3),
        .up_b = common.makeFakeFacts(&.{ 8192, 4 }, .bfloat16, 4),
        .xn = common.makeFakeFacts(&.{ 129, 4, 2048 }, .bfloat16, 5),
        .sigtab = common.makeFakeFacts(&.{65536}, .bfloat16, 6),
        .mixed = common.makeFakeFacts(&.{ 129, 2048 }, .bfloat16, 7),
    });
    const ok = try op_contract.validate(&HC_AFFINE_Q8G64_PREFILL_UPMIX_CONTRACT, .metal, &base, .{});
    try std.testing.expectEqual(@as(u32, 129), ok.dims.m_rows);

    // Row mismatch between act and xn refused.
    var bad_rows = base;
    bad_rows.set(.xn, common.makeFakeFacts(&.{ 128, 4, 2048 }, .bfloat16, 5));
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&HC_AFFINE_Q8G64_PREFILL_UPMIX_CONTRACT, .metal, &bad_rows, .{}));

    // Aliasing act == mixed refused.
    var bad_alias = base;
    bad_alias.set(.mixed, common.makeFakeFacts(&.{ 129, 2048 }, .bfloat16, 1));
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&HC_AFFINE_Q8G64_PREFILL_UPMIX_CONTRACT, .metal, &bad_alias, .{}));

    // Wrong up_w dtype refused.
    var bad_dt = base;
    bad_dt.set(.up_w, common.makeFakeFacts(&.{ 8192, 64 }, .int8, 2));
    try std.testing.expectError(error.InvalidDType, op_contract.validate(&HC_AFFINE_Q8G64_PREFILL_UPMIX_CONTRACT, .metal, &bad_dt, .{}));

    // Unaligned up_w (< 16B) and act/xn/mixed (< 8B) refused.
    var bad_align = base;
    var uw_unaligned = common.makeFakeFacts(&.{ 8192, 64 }, .uint32, 2);
    uw_unaligned.byte_offset = 4;
    bad_align.set(.up_w, uw_unaligned);
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&HC_AFFINE_Q8G64_PREFILL_UPMIX_CONTRACT, .metal, &bad_align, .{}));

    var bad_act_align = base;
    var act_unaligned = common.makeFakeFacts(&.{ 129, 256 }, .bfloat16, 1);
    act_unaligned.byte_offset = 2;
    bad_act_align.set(.act, act_unaligned);
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&HC_AFFINE_Q8G64_PREFILL_UPMIX_CONTRACT, .metal, &bad_act_align, .{}));
}
