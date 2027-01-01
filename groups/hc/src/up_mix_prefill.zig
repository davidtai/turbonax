// SPDX-License-Identifier: Apache-2.0
//! Fail-closed Quicksilver CBC runtime dispatch for `tnx_hc_up_mix_prefill_from_h`
//! (`HcUpMixPrefillFromHCore`, `HC_MODE == 6`, `FROM_H=1`, covering BOTH served rows:
//! L131 `BN=128, SWZ=1` and L252 `BN=32, SWZ=0`; 260 calls).
//!
//! ## Ordering contract
//! Runs on a caller-owned single-CommandBuffer `qs.Encoder`. Caller MUST issue
//! `enc.memoryBarrierBuffers()` before calling `encodeHcUpMixPrefillFromH` whenever `act_q`,
//! `act_s`, `h_cur`, or `inv_rms` was written earlier in the same compute encoder, and again
//! before any downstream kernel reads `mixed`.

const std = @import("std");
const qs = @import("quicksilver");
const fusion_gen = @import("turbonax_fusion_generated");
const graphs = @import("graphs.zig");
const common = @import("common.zig");

const op_contract = qs.op_contract;

pub const SIMD_WIDTH: u32 = 32;
pub const TG_THREADS: u32 = 128;
pub const SUPPORTED_HC: u32 = graphs.SUPPORTED_HC; // 4
pub const SUPPORTED_HIDDEN: u32 = graphs.SUPPORTED_HIDDEN; // 2048
pub const SUPPORTED_N_DOWN: u32 = graphs.SUPPORTED_N_DOWN; // 256
pub const PREFILL_BM: u32 = graphs.SUPPORTED_PREFILL_BM; // 32

pub const TileVariant = enum(u8) {
    /// Served L131 (`BM=32, BN=128, NSG=4, HC6_SWZ=1`, default for large prefill).
    bn128_swz1,
    /// Served L252 (`BM=32, BN=32, NSG=4, HC6_SWZ=0`, small-M `M = 17..191` with `UP_BN=32`).
    bn32_swz0,
    /// Served L270 (`BM=64, BN=32, NSG=4, HC6_SWZ=1, HC6_DB_MT1=1`, small-M `M >= 192` with `M192_OPT=2`).
    bm64_bn32_swz1_db,
};

/// Single-owner small-M tile selector matching plugin `hcUpMixPrefillFromHSmallM` (`UP_BN=32, UP_BM=0, M192_OPT=2`).
pub fn smallMVariant(m_rows: u32) TileVariant {
    return if (m_rows >= 192) .bm64_bn32_swz1_db else .bn32_swz0;
}

pub const HcUpMixPrefillFromHSpec = struct {
    /// Quantized INT8-RF activations `[M, 256]`, I8, row-contiguous.
    act_q: qs.Tensor,
    /// Row-wise F32 scales `[M]`, F32, row-contiguous.
    act_s: qs.Tensor,
    /// Standard (non-JHS) up projection weights `[8192, 256]` or `[4, 2048, 256]`, I8, row-contiguous.
    up_q: qs.Tensor,
    /// Standard up projection scales `[8192]` or `[4, 2048]`, F32, row-contiguous.
    up_s: qs.Tensor,
    /// Current residual streams `[1, M, 8192]` or `[M, 4, 2048]` or `[M, 8192]`, BF16, row-contiguous.
    h_cur: qs.Tensor,
    /// Per-stream RMSNorm weights `[4, 2048]` or `[8192]`, BF16, row-contiguous.
    norm_w: qs.Tensor,
    /// Per-stream reciprocal RMS `[M, 4]`, F32, row-contiguous.
    inv_rms: qs.Tensor,
    /// Mixed hidden output `[1, M, 2048]` or `[M, 2048]`, BF16, row-contiguous, non-aliasing.
    mixed: qs.Tensor,
    /// Explicit tile variant (`null` selects `.bn128_swz1`).
    variant: ?TileVariant = null,
};

pub const HcUpMixArg = enum(u8) { act_q, act_s, up_q, up_s, h_cur, norm_w, inv_rms, mixed };

pub const HcUpMixDims = struct {
    m_rows: u32,
    variant: TileVariant,
};

fn validateHcUpMixDims(
    facts: *const op_contract.Facts(HcUpMixArg),
    variant_opt: ?TileVariant,
) op_contract.Error!op_contract.Need(HcUpMixArg, HcUpMixDims) {
    const aqf = facts.get(.act_q) orelse return error.InvalidShape;
    const asf = facts.get(.act_s) orelse return error.InvalidShape;
    const uqf = facts.get(.up_q) orelse return error.InvalidShape;
    const usf = facts.get(.up_s) orelse return error.InvalidShape;
    const hcf = facts.get(.h_cur) orelse return error.InvalidShape;
    const nwf = facts.get(.norm_w) orelse return error.InvalidShape;
    const irf = facts.get(.inv_rms) orelse return error.InvalidShape;
    const mxf = facts.get(.mixed) orelse return error.InvalidShape;

    const m = try op_contract.checkedPosDimU32(aqf.shape[0]);
    const m_i: i32 = @intCast(m);
    if (!op_contract.isByteOffsetAligned(usf, 16) or !op_contract.isByteOffsetAligned(nwf, 16)) return error.InvalidShape;
    if (aqf.shape[1] != SUPPORTED_N_DOWN) return error.InvalidShape;
    if (asf.shape[0] != m_i) return error.InvalidShape;

    if (uqf.ndim == 2) {
        if (uqf.shape[0] != SUPPORTED_HC * SUPPORTED_HIDDEN or uqf.shape[1] != SUPPORTED_N_DOWN) return error.InvalidShape;
    } else if (uqf.ndim == 3) {
        if (uqf.shape[0] != SUPPORTED_HC or uqf.shape[1] != SUPPORTED_HIDDEN or uqf.shape[2] != SUPPORTED_N_DOWN) return error.InvalidShape;
    } else return error.InvalidShape;

    if (usf.ndim == 1) {
        if (usf.shape[0] != SUPPORTED_HC * SUPPORTED_HIDDEN) return error.InvalidShape;
    } else if (usf.ndim == 2) {
        if (!((usf.shape[0] == SUPPORTED_HC and usf.shape[1] == SUPPORTED_HIDDEN) or
            (usf.shape[0] == 1 and usf.shape[1] == SUPPORTED_HC * SUPPORTED_HIDDEN))) return error.InvalidShape;
    } else return error.InvalidShape;

    if (hcf.ndim == 2) {
        if (hcf.shape[0] != m_i or hcf.shape[1] != SUPPORTED_HC * SUPPORTED_HIDDEN) return error.InvalidShape;
    } else if (hcf.ndim == 3) {
        if (!((hcf.shape[0] == 1 and hcf.shape[1] == m_i and hcf.shape[2] == SUPPORTED_HC * SUPPORTED_HIDDEN) or
            (hcf.shape[0] == m_i and hcf.shape[1] == SUPPORTED_HC and hcf.shape[2] == SUPPORTED_HIDDEN))) return error.InvalidShape;
    } else return error.InvalidShape;

    if (nwf.ndim == 1) {
        if (nwf.shape[0] != SUPPORTED_HC * SUPPORTED_HIDDEN) return error.InvalidShape;
    } else if (nwf.ndim == 2) {
        if (nwf.shape[0] != SUPPORTED_HC or nwf.shape[1] != SUPPORTED_HIDDEN) return error.InvalidShape;
    } else return error.InvalidShape;

    if (irf.shape[0] != m_i or irf.shape[1] != SUPPORTED_HC) return error.InvalidShape;

    if (mxf.ndim == 2) {
        if (mxf.shape[0] != m_i or mxf.shape[1] != SUPPORTED_HIDDEN) return error.InvalidShape;
    } else if (mxf.ndim == 3) {
        if (mxf.shape[0] != 1 or mxf.shape[1] != m_i or mxf.shape[2] != SUPPORTED_HIDDEN) return error.InvalidShape;
    } else return error.InvalidShape;

    return .{
        .dims = .{ .m_rows = m, .variant = variant_opt orelse .bn128_swz1 },
        .elems = .init(.{
            .act_q = try op_contract.checkedMulU64(m, SUPPORTED_N_DOWN),
            .act_s = m,
            .up_q = @as(u64, SUPPORTED_HC) * SUPPORTED_HIDDEN * SUPPORTED_N_DOWN,
            .up_s = @as(u64, SUPPORTED_HC) * SUPPORTED_HIDDEN,
            .h_cur = try op_contract.checkedMulU64(m, @as(u64, SUPPORTED_HC) * SUPPORTED_HIDDEN),
            .norm_w = @as(u64, SUPPORTED_HC) * SUPPORTED_HIDDEN,
            .inv_rms = try op_contract.checkedMulU64(m, SUPPORTED_HC),
            .mixed = try op_contract.checkedMulU64(m, SUPPORTED_HIDDEN),
        }),
    };
}

fn roArg(rank: op_contract.Rank, dt: op_contract.DType) op_contract.ArgContract(common.Route) {
    return .{ .role = .buffer_ro, .required = true, .rank = rank, .dtypes = op_contract.DTypeSet.only(dt), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null };
}

pub const HC_UP_MIX_PREFILL_CONTRACT: op_contract.OpContract(HcUpMixArg, common.Route, ?TileVariant, HcUpMixDims) = .{
    .args = .init(.{
        .act_q = roArg(op_contract.Rank.exact(2), .int8),
        .act_s = roArg(op_contract.Rank.exact(1), .float32),
        .up_q = roArg(op_contract.Rank.range(2, 3), .int8),
        .up_s = roArg(op_contract.Rank.range(1, 2), .float32),
        .h_cur = roArg(op_contract.Rank.range(2, 3), .bfloat16),
        .norm_w = roArg(op_contract.Rank.range(1, 2), .bfloat16),
        .inv_rms = roArg(op_contract.Rank.exact(2), .float32),
        .mixed = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.range(2, 3), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
    }),
    .kernels = .init(.{
        .metal = &.{
            fusion_gen.hc_up_mix_prefill_from_h_bn128_swz1_metal_fn,
            fusion_gen.hc_up_mix_prefill_from_h_bn32_swz0_metal_fn,
            fusion_gen.hc_up_mix_prefill_from_h_bm64_bn32_swz1_db_metal_fn,
        },
    }),
    .dims = validateHcUpMixDims,
};

pub fn encodeHcUpMixPrefillFromH(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: HcUpMixPrefillFromHSpec,
) common.DispatchError!common.DispatchResult {
    if (dev.vt.kind != .metal) return error.UnsupportedOperation;
    const facts: op_contract.Facts(HcUpMixArg) = .init(.{
        .act_q = spec.act_q.facts(),
        .act_s = spec.act_s.facts(),
        .up_q = spec.up_q.facts(),
        .up_s = spec.up_s.facts(),
        .h_cur = spec.h_cur.facts(),
        .norm_w = spec.norm_w.facts(),
        .inv_rms = spec.inv_rms.facts(),
        .mixed = spec.mixed.facts(),
    });
    const v = try op_contract.validate(&HC_UP_MIX_PREFILL_CONTRACT, .metal, &facts, spec.variant);
    const d = v.dims;
    const bundle: qs.KernelBundle = switch (d.variant) {
        .bn128_swz1 => .{
            .fn_name_z = fusion_gen.hc_up_mix_prefill_from_h_bn128_swz1_metal_fn,
            .msl_source = fusion_gen.hc_up_mix_prefill_from_h_bn128_swz1_metal_msl,
            .math_mode = fusion_gen.hc_up_mix_prefill_from_h_bn128_swz1_metal_math_mode,
        },
        .bn32_swz0 => .{
            .fn_name_z = fusion_gen.hc_up_mix_prefill_from_h_bn32_swz0_metal_fn,
            .msl_source = fusion_gen.hc_up_mix_prefill_from_h_bn32_swz0_metal_msl,
            .math_mode = fusion_gen.hc_up_mix_prefill_from_h_bn32_swz0_metal_math_mode,
        },
        .bm64_bn32_swz1_db => .{
            .fn_name_z = fusion_gen.hc_up_mix_prefill_from_h_bm64_bn32_swz1_db_metal_fn,
            .msl_source = fusion_gen.hc_up_mix_prefill_from_h_bm64_bn32_swz1_db_metal_msl,
            .math_mode = fusion_gen.hc_up_mix_prefill_from_h_bm64_bn32_swz1_db_metal_math_mode,
        },
    };
    const pso = try cache.getOrCompileBundle(dev, bundle);
    const smem: u32 = switch (d.variant) {
        .bn128_swz1 => graphs.UP_MIX_BN128_SMEM_BYTES,
        .bn32_swz0 => graphs.UP_MIX_BN32_SMEM_BYTES,
        .bm64_bn32_swz1_db => graphs.UP_MIX_BM64_BN32_SMEM_BYTES,
    };
    const metrics: common.PsoMetrics = .{
        .max_total_threads_per_threadgroup = pso.max_tg_threads,
        .thread_execution_width = pso.simd_width,
        .static_tg_memory_bytes = smem,
    };
    if (metrics.thread_execution_width != SIMD_WIDTH) return error.OccupancyFloorFailed;
    if (metrics.max_total_threads_per_threadgroup < TG_THREADS) return error.OccupancyFloorFailed;

    const p: graphs.HcUpMixPrefillParams = .{ .m_rows = d.m_rows };
    const grid: [3]u32 = switch (d.variant) {
        .bn128_swz1 => .{ (SUPPORTED_HIDDEN / 128) * common.ceilDiv(d.m_rows, PREFILL_BM), 1, 1 },
        .bn32_swz0 => .{ SUPPORTED_HIDDEN / 32, common.ceilDiv(d.m_rows, PREFILL_BM), 1 },
        .bm64_bn32_swz1_db => .{ (SUPPORTED_HIDDEN / 32) * common.ceilDiv(d.m_rows, 64), 1, 1 },
    };
    const tg: [3]u32 = .{ TG_THREADS, 1, 1 };

    const root = graphs.graph_hc_up_mix_prefill_from_h_bn128_swz1.single;
    comptime {
        const roots = .{
            graphs.graph_hc_up_mix_prefill_from_h_bn32_swz0.single,
            graphs.graph_hc_up_mix_prefill_from_h_bm64_bn32_swz1_db.single,
        };
        for (roots) |other| {
            for ([_][]const u8{ "act_q", "act_s", "up_q", "up_s", "h_cur", "norm_w", "inv_rms", "mixed" }) |name| {
                if (common.bufSlot(other, name) != common.bufSlot(root, name)) {
                    @compileError("HcUpMixPrefillFromHCore variant slot mismatch for " ++ name);
                }
            }
            if (common.paramsSlot(other) != common.paramsSlot(root)) {
                @compileError("HcUpMixPrefillFromHCore variant params slot mismatch");
            }
        }
    }
    try enc.bindPipeline(v.ticket(), pso);
    try enc.setTensorReadOnly(spec.act_q, comptime common.bufSlot(root, "act_q"));
    try enc.setTensorReadOnly(spec.act_s, comptime common.bufSlot(root, "act_s"));
    try enc.setTensorReadOnly(spec.up_q, comptime common.bufSlot(root, "up_q"));
    try enc.setTensorReadOnly(spec.up_s, comptime common.bufSlot(root, "up_s"));
    try enc.setTensorReadOnly(spec.h_cur, comptime common.bufSlot(root, "h_cur"));
    try enc.setTensorReadOnly(spec.norm_w, comptime common.bufSlot(root, "norm_w"));
    try enc.setTensorReadOnly(spec.inv_rms, comptime common.bufSlot(root, "inv_rms"));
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

test "hc up_mix_prefill contract: validates bn128_swz1, bn32_swz0, bm64_bn32_swz1_db and refuses bad shapes/alias" {
    const base: op_contract.Facts(HcUpMixArg) = .init(.{
        .act_q = common.makeFakeFacts(&.{ 17786, 256 }, .int8, 1),
        .act_s = common.makeFakeFacts(&.{17786}, .float32, 2),
        .up_q = common.makeFakeFacts(&.{ 8192, 256 }, .int8, 3),
        .up_s = common.makeFakeFacts(&.{ 1, 8192 }, .float32, 4),
        .h_cur = common.makeFakeFacts(&.{ 1, 17786, 8192 }, .bfloat16, 5),
        .norm_w = common.makeFakeFacts(&.{ 4, 2048 }, .bfloat16, 6),
        .inv_rms = common.makeFakeFacts(&.{ 17786, 4 }, .float32, 7),
        .mixed = common.makeFakeFacts(&.{ 1, 17786, 2048 }, .bfloat16, 8),
    });
    const ok1 = try op_contract.validate(&HC_UP_MIX_PREFILL_CONTRACT, .metal, &base, .bn128_swz1);
    try std.testing.expectEqual(TileVariant.bn128_swz1, ok1.dims.variant);
    const ok2 = try op_contract.validate(&HC_UP_MIX_PREFILL_CONTRACT, .metal, &base, .bn32_swz0);
    try std.testing.expectEqual(TileVariant.bn32_swz0, ok2.dims.variant);
    const ok3 = try op_contract.validate(&HC_UP_MIX_PREFILL_CONTRACT, .metal, &base, .bm64_bn32_swz1_db);
    try std.testing.expectEqual(TileVariant.bm64_bn32_swz1_db, ok3.dims.variant);

    try std.testing.expectEqual(TileVariant.bn32_swz0, smallMVariant(17));
    try std.testing.expectEqual(TileVariant.bn32_swz0, smallMVariant(191));
    try std.testing.expectEqual(TileVariant.bm64_bn32_swz1_db, smallMVariant(192));
    try std.testing.expectEqual(TileVariant.bm64_bn32_swz1_db, smallMVariant(512));

    var bad_alias = base;
    bad_alias.set(.mixed, common.makeFakeFacts(&.{ 1, 17786, 2048 }, .bfloat16, 5));
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&HC_UP_MIX_PREFILL_CONTRACT, .metal, &bad_alias, null));
}
