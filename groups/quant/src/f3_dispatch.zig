// SPDX-License-Identifier: Apache-2.0
//! Fail-closed Quicksilver CBC runtime dispatchers for Option-B F3 (`turbonax_quant`):
//!   1. `encodeQuantSmallMB256Generic` / `encodeQuantSmallMRf` (`hint8_nax_narrow.metal` NARROW_OP 2)
//!   2. `encodeQuantI8` / `encodeQuantI8Fc` (`w8a8_quant.metal`, `H in {0, 64, 256}`, `B in {0, 256}`,
//!      optional `x_rot` for `bf16 -> {bf16, f32}` at `H=256`)
//!   3. `encodeHint8RotH` / `encodeHint8RotHFc` (`hint8_gemv.metal` STEP 1, `H in {64, 256}`,
//!      `bf16 -> {bf16, f16, f32}`)
//!
//! All runtime-K graphs specialize `k_dim` via `quickgroup_fusion` `fn_const_params` and
//! bind through `fusion.params.requireAndBindSpecialized` (fail-closed; never silently falls
//! back to an unspecialized kernel).

const std = @import("std");
const qs = @import("quicksilver");
const fusion = @import("quickgroup_fusion");
const fusion_gen = @import("turbonax_fusion_generated");
const graphs = @import("graphs.zig");
const f3 = @import("f3_graphs.zig");
const f3_rules = @import("f3_rules.zig");
const common = @import("common.zig");
const hint8_rot = @import("hint8_rot.zig");
const quant_b256 = @import("quant_b256.zig");

pub const Format = f3_rules.Format;
pub const Side = f3_rules.Side;

const op_contract = qs.op_contract;
const SIMD_WIDTH: u32 = 32;
pub const F3_MAX_K: u32 = f3.F3_MAX_K; // 16384
pub const SMALLM_MAX_M: u32 = 64;
pub const QUANT_MAX_M: u32 = @divTrunc(std.math.maxInt(i32), 256);

fn makeBundle(comptime prefix: []const u8) qs.KernelBundle {
    return .{
        .fn_name_z = @field(fusion_gen, prefix ++ "_metal_fn"),
        .msl_source = @field(fusion_gen, prefix ++ "_metal_msl"),
        .math_mode = @field(fusion_gen, prefix ++ "_metal_math_mode"),
    };
}

fn buildKDimFnConstants(comptime root: fusion.tree.Root, k_dim: u32) qs.Error!qs.FnConstants {
    comptime {
        if (fusion.params.hasFnConst(root, "m_rows")) {
            @compileError("F3 quant graphs must never mark m_rows as a function constant");
        }
        if (fusion.params.fnConstSlot(root, "k_dim") != 0) {
            @compileError("F3 quant fn_const_params slot mismatch for k_dim");
        }
    }
    var fc: qs.FnConstants = .{};
    try fusion.params.putFnConst(root, "k_dim", &fc, k_dim);
    return fc;
}

fn bindSpecializedOrPrewarm(
    comptime root: fusion.tree.Root,
    comptime strict_fc: bool,
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    ticket: anytype,
    bundle: qs.KernelBundle,
    p: f3.F3QuantParams,
) common.DispatchError!qs.Pipeline {
    const fc = try buildKDimFnConstants(root, p.k_dim);
    if (comptime !strict_fc) {
        _ = try cache.getOrCompileBundleFc(dev, bundle, &fc);
    }
    return try fusion.params.requireAndBindSpecialized(root, dev, cache, enc, ticket, bundle, &fc, &p);
}

// ═════════════════════════════════════════════════════════════════════════════
// 1. Small-M RF & B256F Generic (`hint8_nax_narrow.metal` NARROW_OP 2, bf16)
// ═════════════════════════════════════════════════════════════════════════════

pub const QuantSmallMRfSpec = struct {
    /// `[M, K]`, bf16, row-contiguous, 16-byte aligned (`1 <= M <= 64`, `256 <= K <= 16384`, `K % 256 == 0`).
    x: qs.Tensor,
    /// `[M, K]`, int8, row-contiguous, 8-byte aligned.
    q: qs.Tensor,
    /// `[M]`, f32, row-contiguous, 4-byte aligned.
    s: qs.Tensor,
};

pub const SmallMArg = enum(u8) { x, q, s };
pub const SmallMRfDims = struct {
    m_rows: u32,
    k_dim: u32,
    plan: f3_rules.SmallMPlan,
};

fn validateSmallMRf(
    facts: *const op_contract.Facts(SmallMArg),
    _: void,
) op_contract.Error!op_contract.Need(SmallMArg, SmallMRfDims) {
    const xf = facts.get(.x) orelse return error.InvalidShape;
    const qf = facts.get(.q) orelse return error.InvalidShape;
    const sf = facts.get(.s) orelse return error.InvalidShape;

    const m = try op_contract.checkedPosDimU32(xf.shape[0]);
    const k = try op_contract.checkedPosDimU32(xf.shape[1]);
    if (m > SMALLM_MAX_M) return error.InvalidShape;
    if (k > F3_MAX_K) return error.InvalidShape;
    const plan = f3_rules.resolveSmallMPlan(m, k, false) orelse return error.InvalidShape;
    if (qf.shape[0] != xf.shape[0] or qf.shape[1] != xf.shape[1]) return error.InvalidShape;
    if (sf.shape[0] != xf.shape[0]) return error.InvalidShape;

    if (!op_contract.isByteOffsetAligned(xf, 16)) return error.InvalidShape;
    if (!op_contract.isByteOffsetAligned(qf, 8)) return error.InvalidShape;
    if (!op_contract.isByteOffsetAligned(sf, 4)) return error.InvalidShape;

    const elems = try op_contract.checkedMulU64(m, k);
    if (elems > std.math.maxInt(u32)) return error.InvalidShape;

    return .{
        .dims = .{ .m_rows = m, .k_dim = k, .plan = plan },
        .elems = .init(.{ .x = elems, .q = elems, .s = m }),
    };
}

pub const SMALLM_RF_CONTRACT: op_contract.OpContract(SmallMArg, common.Route, void, SmallMRfDims) = .{
    .args = .init(.{
        .x = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .q = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.int8), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .s = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.exact(1), .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
    }),
    .kernels = .init(.{
        .metal = &.{fusion_gen.quant_smallm_rf_bf16_metal_fn},
    }),
    .dims = validateSmallMRf,
};

pub fn prewarmQuantSmallMRfFc(dev: qs.Device, cache: *qs.PipelineCache, k_dim: u32) common.DispatchError!qs.Pipeline {
    if (dev.vt.kind != .metal) return error.UnsupportedOperation;
    if (k_dim > F3_MAX_K) return error.InvalidShape;
    const plan = f3_rules.resolveSmallMPlan(1, k_dim, false) orelse return error.InvalidShape;
    const root = f3.graph_quant_smallm_rf_bf16.single;
    const bundle = makeBundle("quant_smallm_rf_bf16");
    const fc = try buildKDimFnConstants(root, k_dim);
    const pso = try cache.getOrCompileBundleFc(dev, bundle, &fc);
    if (pso.simd_width != SIMD_WIDTH or pso.max_tg_threads < plan.tg_threads) return error.OccupancyFloorFailed;
    return pso;
}

fn encodeQuantSmallMRfImpl(
    comptime strict_fc: bool,
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: QuantSmallMRfSpec,
) common.DispatchError!common.DispatchResult {
    if (dev.vt.kind != .metal) return error.UnsupportedOperation;
    const facts: op_contract.Facts(SmallMArg) = .init(.{
        .x = spec.x.facts(),
        .q = spec.q.facts(),
        .s = spec.s.facts(),
    });
    const v = try op_contract.validate(&SMALLM_RF_CONTRACT, .metal, &facts, {});
    const root = f3.graph_quant_smallm_rf_bf16.single;
    const bundle = makeBundle("quant_smallm_rf_bf16");
    const p: f3.F3QuantParams = .{ .m_rows = v.dims.m_rows, .k_dim = v.dims.k_dim };
    const pso = try bindSpecializedOrPrewarm(root, strict_fc, dev, cache, enc, v.ticket(), bundle, p);
    if (pso.simd_width != SIMD_WIDTH or pso.max_tg_threads < v.dims.plan.tg_threads) return error.OccupancyFloorFailed;

    const grid: [3]u32 = v.dims.plan.grid_tg;
    const tg: [3]u32 = .{ v.dims.plan.tg_threads, 1, 1 };
    try enc.setTensorReadOnly(spec.x, comptime common.bufSlot(root, "x"));
    try enc.setTensor(spec.q, comptime common.bufSlot(root, "q"));
    try enc.setTensor(spec.s, comptime common.bufSlot(root, "s"));
    try enc.launchThreadgroups(v.ticket(), grid, tg);
    return .{
        .graph_name = common.graphNameFromBundle(bundle),
        .grid = grid,
        .tg = tg,
        .metrics = .{
            .max_total_threads_per_threadgroup = pso.max_tg_threads,
            .thread_execution_width = pso.simd_width,
            .static_tg_memory_bytes = f3.SMALLM_RF_SMEM_BYTES,
        },
    };
}

pub fn encodeQuantSmallMRf(dev: qs.Device, cache: *qs.PipelineCache, enc: *qs.Encoder, spec: QuantSmallMRfSpec) common.DispatchError!common.DispatchResult {
    return encodeQuantSmallMRfImpl(false, dev, cache, enc, spec);
}

pub fn encodeQuantSmallMRfFc(dev: qs.Device, cache: *qs.PipelineCache, enc: *qs.Encoder, spec: QuantSmallMRfSpec) common.DispatchError!common.DispatchResult {
    return encodeQuantSmallMRfImpl(true, dev, cache, enc, spec);
}

pub const QuantSmallMB256GenericSpec = struct {
    /// `[M, K]`, bf16, row-contiguous, 16-byte aligned (`1 <= M <= 64`, `256 <= K <= 16384`, `K % 256 == 0`).
    x: qs.Tensor,
    /// `[M, K]`, int8, row-contiguous, 8-byte aligned.
    q: qs.Tensor,
    /// `[M, K / 256]`, f32, row-contiguous, 4-byte aligned.
    s: qs.Tensor,
};

pub const SmallMB256Dims = struct {
    m_rows: u32,
    k_dim: u32,
    plan: f3_rules.SmallMPlan,
};

fn validateSmallMB256Generic(
    facts: *const op_contract.Facts(SmallMArg),
    _: void,
) op_contract.Error!op_contract.Need(SmallMArg, SmallMB256Dims) {
    const xf = facts.get(.x) orelse return error.InvalidShape;
    const qf = facts.get(.q) orelse return error.InvalidShape;
    const sf = facts.get(.s) orelse return error.InvalidShape;

    const m = try op_contract.checkedPosDimU32(xf.shape[0]);
    const k = try op_contract.checkedPosDimU32(xf.shape[1]);
    if (m > SMALLM_MAX_M) return error.InvalidShape;
    if (k > F3_MAX_K) return error.InvalidShape;
    const plan = f3_rules.resolveSmallMPlan(m, k, true) orelse return error.InvalidShape;
    if (qf.shape[0] != xf.shape[0] or qf.shape[1] != xf.shape[1]) return error.InvalidShape;
    if (sf.shape[0] != xf.shape[0] or sf.shape[1] != @as(i32, @intCast(plan.nb))) return error.InvalidShape;

    if (!op_contract.isByteOffsetAligned(xf, 16)) return error.InvalidShape;
    if (!op_contract.isByteOffsetAligned(qf, 8)) return error.InvalidShape;
    if (!op_contract.isByteOffsetAligned(sf, 4)) return error.InvalidShape;

    const elems = try op_contract.checkedMulU64(m, k);
    const s_elems = try op_contract.checkedMulU64(m, plan.nb);
    if (elems > std.math.maxInt(u32)) return error.InvalidShape;
    return .{
        .dims = .{ .m_rows = m, .k_dim = k, .plan = plan },
        .elems = .init(.{ .x = elems, .q = elems, .s = s_elems }),
    };
}

pub const SMALLM_B256_GENERIC_CONTRACT: op_contract.OpContract(SmallMArg, common.Route, void, SmallMB256Dims) = .{
    .args = .init(.{
        .x = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .q = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.int8), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .s = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
    }),
    .kernels = .init(.{
        .metal = &.{
            fusion_gen.quant_smallm_b256_bf16_metal_fn,
            fusion_gen.quant_smallm_b256_generic_bf16_metal_fn,
        },
    }),
    .dims = validateSmallMB256Generic,
};

pub fn prewarmQuantSmallMB256GenericFc(dev: qs.Device, cache: *qs.PipelineCache, k_dim: u32) common.DispatchError!qs.Pipeline {
    if (dev.vt.kind != .metal) return error.UnsupportedOperation;
    if (k_dim > F3_MAX_K) return error.InvalidShape;
    const plan = f3_rules.resolveSmallMPlan(1, k_dim, true) orelse return error.InvalidShape;
    const root = f3.graph_quant_smallm_b256_generic_bf16.single;
    const bundle = makeBundle("quant_smallm_b256_generic_bf16");
    const fc = try buildKDimFnConstants(root, k_dim);
    const pso = try cache.getOrCompileBundleFc(dev, bundle, &fc);
    if (pso.simd_width != SIMD_WIDTH or pso.max_tg_threads < plan.tg_threads) return error.OccupancyFloorFailed;
    return pso;
}

fn encodeQuantSmallMB256GenericImpl(
    comptime strict_fc: bool,
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: QuantSmallMB256GenericSpec,
) common.DispatchError!common.DispatchResult {
    if (dev.vt.kind != .metal) return error.UnsupportedOperation;
    const facts: op_contract.Facts(SmallMArg) = .init(.{
        .x = spec.x.facts(),
        .q = spec.q.facts(),
        .s = spec.s.facts(),
    });
    const v = try op_contract.validate(&SMALLM_B256_GENERIC_CONTRACT, .metal, &facts, {});
    if (v.dims.k_dim == 2048) {
        return quant_b256.encodeQuantSmallMB256(dev, cache, enc, .{ .x = spec.x, .q = spec.q, .s = spec.s });
    }
    const root = f3.graph_quant_smallm_b256_generic_bf16.single;
    const bundle = makeBundle("quant_smallm_b256_generic_bf16");
    const p: f3.F3QuantParams = .{ .m_rows = v.dims.m_rows, .k_dim = v.dims.k_dim };
    const pso = try bindSpecializedOrPrewarm(root, strict_fc, dev, cache, enc, v.ticket(), bundle, p);
    if (pso.simd_width != SIMD_WIDTH or pso.max_tg_threads < v.dims.plan.tg_threads) return error.OccupancyFloorFailed;

    const grid: [3]u32 = v.dims.plan.grid_tg;
    const tg: [3]u32 = .{ v.dims.plan.tg_threads, 1, 1 };
    try enc.setTensorReadOnly(spec.x, comptime common.bufSlot(root, "x"));
    try enc.setTensor(spec.q, comptime common.bufSlot(root, "q"));
    try enc.setTensor(spec.s, comptime common.bufSlot(root, "s"));
    try enc.launchThreadgroups(v.ticket(), grid, tg);
    return .{
        .graph_name = common.graphNameFromBundle(bundle),
        .grid = grid,
        .tg = tg,
        .metrics = .{
            .max_total_threads_per_threadgroup = pso.max_tg_threads,
            .thread_execution_width = pso.simd_width,
            .static_tg_memory_bytes = 0,
        },
    };
}

pub fn encodeQuantSmallMB256Generic(dev: qs.Device, cache: *qs.PipelineCache, enc: *qs.Encoder, spec: QuantSmallMB256GenericSpec) common.DispatchError!common.DispatchResult {
    return encodeQuantSmallMB256GenericImpl(false, dev, cache, enc, spec);
}

pub fn encodeQuantSmallMB256GenericFc(dev: qs.Device, cache: *qs.PipelineCache, enc: *qs.Encoder, spec: QuantSmallMB256GenericSpec) common.DispatchError!common.DispatchResult {
    return encodeQuantSmallMB256GenericImpl(true, dev, cache, enc, spec);
}

// ═════════════════════════════════════════════════════════════════════════════
// 2. General Option-B Quantizer (`w8a8_quant.metal`, H in {0,64,256}, B in {0,256})
// ═════════════════════════════════════════════════════════════════════════════

pub const QuantF3RowKind = enum(u8) {
    // Served fixed-K & generic fast paths
    served_b256_k1024,
    served_b256_k2048,
    served_b256_fast_k2048,
    served_b256_generic_bf16,
    // B=256 runtime-K (QuantB256R1Core / QuantB256FastCore)
    b256_r1_gen_f32,
    b256_fast_gen_bf16,
    b256_fast_gen_f32,
    b256_r1_rot_bf16_bf16,
    b256_r1_rot_bf16_f32,
    b256_fast_rot_bf16_bf16,
    b256_fast_rot_bf16_f32,
    r0_b256_r1_bf16,
    r0_b256_r1_f32,
    // B=0 row-scaled RF (QuantRowRfCore)
    rf_h256_bf16,
    rf_h256_f32,
    rf_h256_rot_bf16_bf16,
    rf_h256_rot_bf16_f32,
    rf_h64_f32,
    rf_r0_bf16_rr8,
    rf_r0_f32_rr8,
};

pub const QuantF3ContractMeta = struct {
    format: Format,
    side: Side = .x,
};

pub const QuantF3Spec = struct {
    x: qs.Tensor,
    q: qs.Tensor,
    s: qs.Tensor,
    x_rot: ?qs.Tensor = null,
    /// Model-level quantization format (`I8-H256-B256F`, `I8-H256-RF`, `I8-H64-RF`, etc.).
    /// `f3_rules.resolveQuantPlan` derives `(h_val, b_val, fast_mode, grid, tg)` internally.
    format: Format,
    side: Side = .x,
};

pub const QuantF3Arg = enum(u8) { x, q, s, x_rot };

pub const QuantF3Dims = struct {
    m_rows: u32,
    k_dim: u32,
    plan: f3_rules.QuantPlan,
    rr: u32,
    has_rot: bool,
    kind: QuantF3RowKind,
};

fn resolveQuantF3Kind(
    h_val: u32,
    b_val: u32,
    k_dim: u32,
    x_dt: op_contract.DType,
    rot_dt: ?op_contract.DType,
    fast_mode: u8,
) ?QuantF3RowKind {
    if (fast_mode > 1) return null;
    if (fast_mode == 1) {
        if (h_val != 256 or b_val != 256) return null;
        if (rot_dt) |rdt| {
            if (x_dt != .bfloat16) return null;
            return switch (rdt) {
                .bfloat16 => .b256_fast_rot_bf16_bf16,
                .float32 => .b256_fast_rot_bf16_f32,
                else => null,
            };
        }
        return switch (x_dt) {
            .bfloat16 => if (k_dim == 2048) .served_b256_fast_k2048 else .b256_fast_gen_bf16,
            .float32 => .b256_fast_gen_f32,
            else => null,
        };
    }

    if (b_val == 256) {
        if (rot_dt) |rdt| {
            if (h_val != 256 or x_dt != .bfloat16) return null;
            return switch (rdt) {
                .bfloat16 => .b256_r1_rot_bf16_bf16,
                .float32 => .b256_r1_rot_bf16_f32,
                else => null,
            };
        }
        return switch (h_val) {
            256 => switch (x_dt) {
                .bfloat16 => if (k_dim == 2048) .served_b256_k2048 else if (k_dim == 1024) .served_b256_k1024 else .served_b256_generic_bf16,
                .float32 => .b256_r1_gen_f32,
                else => null,
            },
            0 => switch (x_dt) {
                .bfloat16 => .r0_b256_r1_bf16,
                .float32 => .r0_b256_r1_f32,
                else => null,
            },
            else => null,
        };
    }

    if (b_val == 0) {
        if (rot_dt) |rdt| {
            if (h_val != 256 or x_dt != .bfloat16) return null;
            return switch (rdt) {
                .bfloat16 => .rf_h256_rot_bf16_bf16,
                .float32 => .rf_h256_rot_bf16_f32,
                else => null,
            };
        }
        return switch (h_val) {
            256 => switch (x_dt) {
                .bfloat16 => .rf_h256_bf16,
                .float32 => .rf_h256_f32,
                else => null,
            },
            64 => switch (x_dt) {
                .float32 => .rf_h64_f32,
                else => null,
            },
            0 => if ((k_dim % 256) != 0) null else switch (x_dt) {
                .bfloat16 => .rf_r0_bf16_rr8,
                .float32 => .rf_r0_f32_rr8,
                else => null,
            },
            else => null,
        };
    }
    return null;
}

fn validateQuantF3(
    facts: *const op_contract.Facts(QuantF3Arg),
    meta: QuantF3ContractMeta,
) op_contract.Error!op_contract.Need(QuantF3Arg, QuantF3Dims) {
    const xf = facts.get(.x) orelse return error.InvalidShape;
    const qf = facts.get(.q) orelse return error.InvalidShape;
    const sf = facts.get(.s) orelse return error.InvalidShape;
    const xrf = facts.get(.x_rot);

    const m = try op_contract.checkedPosDimU32(xf.shape[0]);
    const k = try op_contract.checkedPosDimU32(xf.shape[1]);
    if (m > QUANT_MAX_M) return error.InvalidShape;
    if (k > F3_MAX_K) return error.InvalidShape;
    const plan = f3_rules.resolveQuantPlan(m, k, meta.format, meta.side) orelse return error.InvalidShape;
    if (plan.h_val != 0 and plan.h_val != 64 and plan.h_val != 256) return error.InvalidShape;
    if (plan.b_val != 0 and plan.b_val != 256) return error.InvalidShape;

    if (qf.shape[0] != xf.shape[0] or qf.shape[1] != xf.shape[1]) return error.InvalidShape;

    const s_elems: u64 = if (plan.b_val == 0) blk_s: {
        if (sf.ndim != 1 or sf.shape[0] != xf.shape[0]) return error.InvalidShape;
        break :blk_s m;
    } else blk_s: {
        const nb = k / 256;
        if (sf.ndim != 2 or sf.shape[0] != @as(i32, @intCast(nb)) or sf.shape[1] != xf.shape[0]) return error.InvalidShape;
        break :blk_s try op_contract.checkedMulU64(nb, m);
    };

    var rot_dt: ?op_contract.DType = null;
    if (xrf) |rf| {
        if (rf.shape[0] != xf.shape[0] or rf.shape[1] != xf.shape[1]) return error.InvalidShape;
        rot_dt = rf.dtype;
    }

    const kind = resolveQuantF3Kind(plan.h_val, plan.b_val, k, xf.dtype, rot_dt, plan.fast_mode) orelse return error.InvalidShape;
    const rr: u32 = switch (kind) {
        .rf_h64_f32 => 2,
        else => 8,
    };

    const x_align: usize = if (rr == 8) 16 else xf.dtype.byteSize() * 2;
    const q_align: usize = if (rr == 8) 8 else 1;
    if (!op_contract.isByteOffsetAligned(xf, x_align)) return error.InvalidShape;
    if (!op_contract.isByteOffsetAligned(qf, q_align)) return error.InvalidShape;
    if (!op_contract.isByteOffsetAligned(sf, 4)) return error.InvalidShape;
    if (xrf) |rf| {
        if (!op_contract.isByteOffsetAligned(rf, 16)) return error.InvalidShape;
    }

    const elems = try op_contract.checkedMulU64(m, k);
    if (elems > std.math.maxInt(u32)) return error.InvalidShape;

    return .{
        .dims = .{
            .m_rows = m,
            .k_dim = k,
            .plan = plan,
            .rr = rr,
            .has_rot = xrf != null,
            .kind = kind,
        },
        .elems = .init(.{
            .x = elems,
            .q = elems,
            .s = s_elems,
            .x_rot = if (xrf != null) elems else 0,
        }),
    };
}

const BF16_F32 = op_contract.DTypeSet.fromSlice(&.{ .bfloat16, .float32 });

pub const QUANT_F3_CONTRACT: op_contract.OpContract(QuantF3Arg, common.Route, QuantF3ContractMeta, QuantF3Dims) = .{
    .args = .init(.{
        .x = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = BF16_F32, .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .q = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.int8), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .s = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.range(1, 2), .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .x_rot = .{ .role = .buffer_wo, .required = false, .rank = op_contract.Rank.exact(2), .dtypes = BF16_F32, .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
    }),
    .kernels = .init(.{
        .metal = &.{
            fusion_gen.quant_b256_k1024_bf16_metal_fn,
            fusion_gen.quant_b256_k2048_bf16_metal_fn,
            fusion_gen.quant_b256_fast_bf16_metal_fn,
            fusion_gen.quant_b256_generic_bf16_metal_fn,
            fusion_gen.quant_b256_r1_gen_f32_metal_fn,
            fusion_gen.quant_b256_fast_gen_bf16_metal_fn,
            fusion_gen.quant_b256_fast_gen_f32_metal_fn,
            fusion_gen.quant_b256_r1_rot_bf16_bf16_metal_fn,
            fusion_gen.quant_b256_r1_rot_bf16_f32_metal_fn,
            fusion_gen.quant_b256_fast_rot_bf16_bf16_metal_fn,
            fusion_gen.quant_b256_fast_rot_bf16_f32_metal_fn,
            fusion_gen.quant_r0_b256_r1_bf16_metal_fn,
            fusion_gen.quant_r0_b256_r1_f32_metal_fn,
            fusion_gen.quant_rf_h256_bf16_metal_fn,
            fusion_gen.quant_rf_h256_f32_metal_fn,
            fusion_gen.quant_rf_h256_rot_bf16_bf16_metal_fn,
            fusion_gen.quant_rf_h256_rot_bf16_f32_metal_fn,
            fusion_gen.quant_rf_h64_f32_metal_fn,
            fusion_gen.quant_rf_r0_bf16_rr8_metal_fn,
            fusion_gen.quant_rf_r0_f32_rr8_metal_fn,
        },
    }),
    .dims = validateQuantF3,
};

fn dispatchQuantF3Graph(
    comptime root: fusion.tree.Root,
    comptime prefix: []const u8,
    comptime has_rot: bool,
    comptime smem_bytes: u32,
    comptime strict_fc: bool,
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    ticket: anytype,
    spec: QuantF3Spec,
    dims: QuantF3Dims,
) common.DispatchError!common.DispatchResult {
    const bundle = makeBundle(prefix);
    const p: f3.F3QuantParams = .{ .m_rows = dims.m_rows, .k_dim = dims.k_dim };
    const pso = try bindSpecializedOrPrewarm(root, strict_fc, dev, cache, enc, ticket, bundle, p);
    if (pso.simd_width != SIMD_WIDTH or pso.max_tg_threads < dims.plan.tg_threads) return error.OccupancyFloorFailed;

    const grid: [3]u32 = dims.plan.grid_tg;
    const tg: [3]u32 = .{ dims.plan.tg_threads, 1, 1 };

    try enc.setTensorReadOnly(spec.x, comptime common.bufSlot(root, "x"));
    try enc.setTensor(spec.q, comptime common.bufSlot(root, "q"));
    try enc.setTensor(spec.s, comptime common.bufSlot(root, "s"));
    if (comptime has_rot) {
        try enc.setTensor(spec.x_rot.?, comptime common.bufSlot(root, "x_rot"));
    }
    try enc.launchThreadgroups(ticket, grid, tg);
    return .{
        .graph_name = common.graphNameFromBundle(bundle),
        .grid = grid,
        .tg = tg,
        .metrics = .{
            .max_total_threads_per_threadgroup = pso.max_tg_threads,
            .thread_execution_width = pso.simd_width,
            .static_tg_memory_bytes = smem_bytes,
        },
    };
}

pub fn prewarmQuantI8Fc(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    format: Format,
    side: Side,
    m_rows: u32,
    k_dim: u32,
    x_dt: op_contract.DType,
    rot_dt: ?op_contract.DType,
) common.DispatchError!qs.Pipeline {
    if (dev.vt.kind != .metal) return error.UnsupportedOperation;
    if (m_rows > QUANT_MAX_M or k_dim > F3_MAX_K) return error.InvalidShape;
    const plan = f3_rules.resolveQuantPlan(m_rows, k_dim, format, side) orelse return error.InvalidShape;
    const kind = resolveQuantF3Kind(plan.h_val, plan.b_val, k_dim, x_dt, rot_dt, plan.fast_mode) orelse return error.InvalidShape;
    const pso = switch (kind) {
        .served_b256_k1024 => try cache.getOrCompileBundle(dev, makeBundle("quant_b256_k1024_bf16")),
        .served_b256_k2048 => try cache.getOrCompileBundle(dev, makeBundle("quant_b256_k2048_bf16")),
        .served_b256_fast_k2048 => try cache.getOrCompileBundle(dev, makeBundle("quant_b256_fast_bf16")),
        .served_b256_generic_bf16 => return quant_b256.prewarmQuantB256GenericFc(dev, cache, k_dim),
        .b256_r1_gen_f32 => try cache.getOrCompileBundleFc(dev, makeBundle("quant_b256_r1_gen_f32"), &try buildKDimFnConstants(f3.graph_quant_b256_r1_gen_f32.single, k_dim)),
        .b256_fast_gen_bf16 => try cache.getOrCompileBundleFc(dev, makeBundle("quant_b256_fast_gen_bf16"), &try buildKDimFnConstants(f3.graph_quant_b256_fast_gen_bf16.single, k_dim)),
        .b256_fast_gen_f32 => try cache.getOrCompileBundleFc(dev, makeBundle("quant_b256_fast_gen_f32"), &try buildKDimFnConstants(f3.graph_quant_b256_fast_gen_f32.single, k_dim)),
        .b256_r1_rot_bf16_bf16 => try cache.getOrCompileBundleFc(dev, makeBundle("quant_b256_r1_rot_bf16_bf16"), &try buildKDimFnConstants(f3.graph_quant_b256_r1_rot_bf16_bf16.single, k_dim)),
        .b256_r1_rot_bf16_f32 => try cache.getOrCompileBundleFc(dev, makeBundle("quant_b256_r1_rot_bf16_f32"), &try buildKDimFnConstants(f3.graph_quant_b256_r1_rot_bf16_f32.single, k_dim)),
        .b256_fast_rot_bf16_bf16 => try cache.getOrCompileBundleFc(dev, makeBundle("quant_b256_fast_rot_bf16_bf16"), &try buildKDimFnConstants(f3.graph_quant_b256_fast_rot_bf16_bf16.single, k_dim)),
        .b256_fast_rot_bf16_f32 => try cache.getOrCompileBundleFc(dev, makeBundle("quant_b256_fast_rot_bf16_f32"), &try buildKDimFnConstants(f3.graph_quant_b256_fast_rot_bf16_f32.single, k_dim)),
        .r0_b256_r1_bf16 => try cache.getOrCompileBundleFc(dev, makeBundle("quant_r0_b256_r1_bf16"), &try buildKDimFnConstants(f3.graph_quant_r0_b256_r1_bf16.single, k_dim)),
        .r0_b256_r1_f32 => try cache.getOrCompileBundleFc(dev, makeBundle("quant_r0_b256_r1_f32"), &try buildKDimFnConstants(f3.graph_quant_r0_b256_r1_f32.single, k_dim)),
        .rf_h256_bf16 => try cache.getOrCompileBundleFc(dev, makeBundle("quant_rf_h256_bf16"), &try buildKDimFnConstants(f3.graph_quant_rf_h256_bf16.single, k_dim)),
        .rf_h256_f32 => try cache.getOrCompileBundleFc(dev, makeBundle("quant_rf_h256_f32"), &try buildKDimFnConstants(f3.graph_quant_rf_h256_f32.single, k_dim)),
        .rf_h256_rot_bf16_bf16 => try cache.getOrCompileBundleFc(dev, makeBundle("quant_rf_h256_rot_bf16_bf16"), &try buildKDimFnConstants(f3.graph_quant_rf_h256_rot_bf16_bf16.single, k_dim)),
        .rf_h256_rot_bf16_f32 => try cache.getOrCompileBundleFc(dev, makeBundle("quant_rf_h256_rot_bf16_f32"), &try buildKDimFnConstants(f3.graph_quant_rf_h256_rot_bf16_f32.single, k_dim)),
        .rf_h64_f32 => try cache.getOrCompileBundleFc(dev, makeBundle("quant_rf_h64_f32"), &try buildKDimFnConstants(f3.graph_quant_rf_h64_f32.single, k_dim)),
        .rf_r0_bf16_rr8 => try cache.getOrCompileBundleFc(dev, makeBundle("quant_rf_r0_bf16_rr8"), &try buildKDimFnConstants(f3.graph_quant_rf_r0_bf16_rr8.single, k_dim)),
        .rf_r0_f32_rr8 => try cache.getOrCompileBundleFc(dev, makeBundle("quant_rf_r0_f32_rr8"), &try buildKDimFnConstants(f3.graph_quant_rf_r0_f32_rr8.single, k_dim)),
    };
    if (pso.simd_width != SIMD_WIDTH or pso.max_tg_threads < plan.tg_threads) return error.OccupancyFloorFailed;
    return pso;
}

fn encodeQuantI8Impl(
    comptime strict_fc: bool,
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: QuantF3Spec,
) common.DispatchError!common.DispatchResult {
    if (dev.vt.kind != .metal) return error.UnsupportedOperation;
    const facts: op_contract.Facts(QuantF3Arg) = .init(.{
        .x = spec.x.facts(),
        .q = spec.q.facts(),
        .s = spec.s.facts(),
        .x_rot = if (spec.x_rot) |r| r.facts() else null,
    });
    const v = try op_contract.validate(&QUANT_F3_CONTRACT, .metal, &facts, .{ .format = spec.format, .side = spec.side });
    return switch (v.dims.kind) {
        .served_b256_k1024, .served_b256_k2048 => quant_b256.encodeQuantB256(dev, cache, enc, .{ .x = spec.x, .q = spec.q, .s = spec.s, .variant = .r1 }),
        .served_b256_fast_k2048 => quant_b256.encodeQuantB256(dev, cache, enc, .{ .x = spec.x, .q = spec.q, .s = spec.s, .variant = .fast }),
        .served_b256_generic_bf16 => blk_gen: {
            if (comptime !strict_fc) {
                _ = try quant_b256.prewarmQuantB256GenericFc(dev, cache, v.dims.k_dim);
            }
            break :blk_gen quant_b256.encodeQuantB256Fc(dev, cache, enc, .{
                .x = spec.x,
                .q = spec.q,
                .s = spec.s,
                .variant = .generic,
                .floor_s = graphs.FLOOR_S,
            });
        },
        .b256_r1_gen_f32 => dispatchQuantF3Graph(f3.graph_quant_b256_r1_gen_f32.single, "quant_b256_r1_gen_f32", false, 0, strict_fc, dev, cache, enc, v.ticket(), spec, v.dims),
        .b256_fast_gen_bf16 => dispatchQuantF3Graph(f3.graph_quant_b256_fast_gen_bf16.single, "quant_b256_fast_gen_bf16", false, 0, strict_fc, dev, cache, enc, v.ticket(), spec, v.dims),
        .b256_fast_gen_f32 => dispatchQuantF3Graph(f3.graph_quant_b256_fast_gen_f32.single, "quant_b256_fast_gen_f32", false, 0, strict_fc, dev, cache, enc, v.ticket(), spec, v.dims),
        .b256_r1_rot_bf16_bf16 => dispatchQuantF3Graph(f3.graph_quant_b256_r1_rot_bf16_bf16.single, "quant_b256_r1_rot_bf16_bf16", true, 0, strict_fc, dev, cache, enc, v.ticket(), spec, v.dims),
        .b256_r1_rot_bf16_f32 => dispatchQuantF3Graph(f3.graph_quant_b256_r1_rot_bf16_f32.single, "quant_b256_r1_rot_bf16_f32", true, 0, strict_fc, dev, cache, enc, v.ticket(), spec, v.dims),
        .b256_fast_rot_bf16_bf16 => dispatchQuantF3Graph(f3.graph_quant_b256_fast_rot_bf16_bf16.single, "quant_b256_fast_rot_bf16_bf16", true, 0, strict_fc, dev, cache, enc, v.ticket(), spec, v.dims),
        .b256_fast_rot_bf16_f32 => dispatchQuantF3Graph(f3.graph_quant_b256_fast_rot_bf16_f32.single, "quant_b256_fast_rot_bf16_f32", true, 0, strict_fc, dev, cache, enc, v.ticket(), spec, v.dims),
        .r0_b256_r1_bf16 => dispatchQuantF3Graph(f3.graph_quant_r0_b256_r1_bf16.single, "quant_r0_b256_r1_bf16", false, 0, strict_fc, dev, cache, enc, v.ticket(), spec, v.dims),
        .r0_b256_r1_f32 => dispatchQuantF3Graph(f3.graph_quant_r0_b256_r1_f32.single, "quant_r0_b256_r1_f32", false, 0, strict_fc, dev, cache, enc, v.ticket(), spec, v.dims),
        .rf_h256_bf16 => dispatchQuantF3Graph(f3.graph_quant_rf_h256_bf16.single, "quant_rf_h256_bf16", false, f3.ROW_RF_SMEM_BYTES, strict_fc, dev, cache, enc, v.ticket(), spec, v.dims),
        .rf_h256_f32 => dispatchQuantF3Graph(f3.graph_quant_rf_h256_f32.single, "quant_rf_h256_f32", false, f3.ROW_RF_SMEM_BYTES, strict_fc, dev, cache, enc, v.ticket(), spec, v.dims),
        .rf_h256_rot_bf16_bf16 => dispatchQuantF3Graph(f3.graph_quant_rf_h256_rot_bf16_bf16.single, "quant_rf_h256_rot_bf16_bf16", true, f3.ROW_RF_SMEM_BYTES, strict_fc, dev, cache, enc, v.ticket(), spec, v.dims),
        .rf_h256_rot_bf16_f32 => dispatchQuantF3Graph(f3.graph_quant_rf_h256_rot_bf16_f32.single, "quant_rf_h256_rot_bf16_f32", true, f3.ROW_RF_SMEM_BYTES, strict_fc, dev, cache, enc, v.ticket(), spec, v.dims),
        .rf_h64_f32 => dispatchQuantF3Graph(f3.graph_quant_rf_h64_f32.single, "quant_rf_h64_f32", false, f3.ROW_RF_SMEM_BYTES, strict_fc, dev, cache, enc, v.ticket(), spec, v.dims),
        .rf_r0_bf16_rr8 => dispatchQuantF3Graph(f3.graph_quant_rf_r0_bf16_rr8.single, "quant_rf_r0_bf16_rr8", false, f3.ROW_RF_SMEM_BYTES, strict_fc, dev, cache, enc, v.ticket(), spec, v.dims),
        .rf_r0_f32_rr8 => dispatchQuantF3Graph(f3.graph_quant_rf_r0_f32_rr8.single, "quant_rf_r0_f32_rr8", false, f3.ROW_RF_SMEM_BYTES, strict_fc, dev, cache, enc, v.ticket(), spec, v.dims),
    };
}

pub fn encodeQuantI8(dev: qs.Device, cache: *qs.PipelineCache, enc: *qs.Encoder, spec: QuantF3Spec) common.DispatchError!common.DispatchResult {
    return encodeQuantI8Impl(false, dev, cache, enc, spec);
}

pub fn encodeQuantI8Fc(dev: qs.Device, cache: *qs.PipelineCache, enc: *qs.Encoder, spec: QuantF3Spec) common.DispatchError!common.DispatchResult {
    return encodeQuantI8Impl(true, dev, cache, enc, spec);
}

// ═════════════════════════════════════════════════════════════════════════════
// 3. STEP 1 Rotate (`Hint8RotCore`, H in {64, 256}, bf16 -> {bf16, f16, f32},
//    f16 -> f16, f32 -> f32)
// ═════════════════════════════════════════════════════════════════════════════

pub const Hint8RotHSpec = struct {
    /// `[M, K]`, bf16 / f16 / f32, row-contiguous (`16B` aligned for H=256, `2 * sizeof(IT)` for H=64).
    x: qs.Tensor,
    /// `[M, K]`, bf16 / f16 / f32, row-contiguous (`16B` aligned for H=256, `2 * sizeof(OT)` for H=64).
    x_rot: qs.Tensor,
    /// Optional model weight `Format` (e.g. Inkling 2 `I8-H64-RF` at `K=1152`).
    /// When `null`, `f3_rules.resolveRotatePlan` derives `h_blk` via `Format.hint8(K)` (matching v1 `rotateHint8X*`).
    format: ?Format = null,
};

pub const RotHArg = enum(u8) { x, x_rot };
pub const RotHDims = struct {
    m_rows: u32,
    k_dim: u32,
    plan: f3_rules.RotatePlan,
    in_dtype: op_contract.DType,
    out_dtype: op_contract.DType,
};

const ROT_DTYPES = op_contract.DTypeSet.fromSlice(&.{ .bfloat16, .float16, .float32 });

fn rotDTypePairSupported(h_blk: u32, in_dt: op_contract.DType, out_dt: op_contract.DType) bool {
    const valid_out = (out_dt == .bfloat16 or out_dt == .float16 or out_dt == .float32);
    if (!valid_out) return false;
    if (h_blk == 256) {
        return in_dt == .bfloat16 or in_dt == .float16 or in_dt == .float32;
    }
    // H=64 caller is Inkling 2 `rotateHint8Arr` (`kernels.zig:4870-4880`), where all 6 call sites
    // (`:4936, :5493, :5531, :5695, :5697, :5814`) pass `out_dt == ops.dtype(x)`.
    return switch (in_dt) {
        .bfloat16 => true,
        .float16 => out_dt == .float16,
        .float32 => out_dt == .float32,
        else => false,
    };
}

fn validateRotH(
    facts: *const op_contract.Facts(RotHArg),
    format: ?Format,
) op_contract.Error!op_contract.Need(RotHArg, RotHDims) {
    const xf = facts.get(.x) orelse return error.InvalidShape;
    const xrf = facts.get(.x_rot) orelse return error.InvalidShape;

    const m = try op_contract.checkedPosDimU32(xf.shape[0]);
    const k = try op_contract.checkedPosDimU32(xf.shape[1]);
    if (k > F3_MAX_K) return error.InvalidShape;
    const plan = f3_rules.resolveRotatePlan(m, k, format) orelse return error.InvalidShape;
    if (plan.h_blk != 64 and plan.h_blk != 256) return error.InvalidShape;
    if (!rotDTypePairSupported(plan.h_blk, xf.dtype, xrf.dtype)) return error.InvalidDType;
    if (xrf.shape[0] != xf.shape[0] or xrf.shape[1] != xf.shape[1]) return error.InvalidShape;

    const x_align: usize = if (plan.h_blk == 256) 16 else xf.dtype.byteSize() * 2;
    const out_align: usize = if (plan.h_blk == 256) 16 else xrf.dtype.byteSize() * 2;
    if (!op_contract.isByteOffsetAligned(xf, x_align)) return error.InvalidShape;
    if (!op_contract.isByteOffsetAligned(xrf, out_align)) return error.InvalidShape;

    const elems = try op_contract.checkedMulU64(m, k);
    if (elems > std.math.maxInt(u32)) return error.InvalidShape;

    return .{
        .dims = .{ .m_rows = m, .k_dim = k, .plan = plan, .in_dtype = xf.dtype, .out_dtype = xrf.dtype },
        .elems = .init(.{ .x = elems, .x_rot = elems }),
    };
}

pub const HINT8_ROT_H_CONTRACT: op_contract.OpContract(RotHArg, common.Route, ?Format, RotHDims) = .{
    .args = .init(.{
        .x = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = ROT_DTYPES, .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .x_rot = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = ROT_DTYPES, .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
    }),
    .kernels = .init(.{
        .metal = &.{
            fusion_gen.quant_hint8_rot_bf16_metal_fn,
            fusion_gen.quant_hint8_rot_f16_metal_fn,
            fusion_gen.quant_hint8_rot_f32_metal_fn,
            fusion_gen.quant_hint8_rot_generic_bf16_metal_fn,
            fusion_gen.quant_hint8_rot_generic_f16_metal_fn,
            fusion_gen.quant_hint8_rot_generic_f32_metal_fn,
            fusion_gen.quant_hint8_rot_h256_f16_bf16_metal_fn,
            fusion_gen.quant_hint8_rot_h256_f16_f16_metal_fn,
            fusion_gen.quant_hint8_rot_h256_f16_f32_metal_fn,
            fusion_gen.quant_hint8_rot_h256_f32_bf16_metal_fn,
            fusion_gen.quant_hint8_rot_h256_f32_f16_metal_fn,
            fusion_gen.quant_hint8_rot_h256_f32_f32_metal_fn,
            fusion_gen.quant_hint8_rot_h64_bf16_metal_fn,
            fusion_gen.quant_hint8_rot_h64_f16_metal_fn,
            fusion_gen.quant_hint8_rot_h64_f32_metal_fn,
            fusion_gen.quant_hint8_rot_h64_f16_f16_metal_fn,
            fusion_gen.quant_hint8_rot_h64_f32_f32_metal_fn,
        },
    }),
    .dims = validateRotH,
};

pub fn prewarmHint8RotH64Fc(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    k_dim: u32,
    out_dtype: op_contract.DType,
) common.DispatchError!qs.Pipeline {
    return prewarmHint8RotHFc(dev, cache, .{ .h = 64, .scale = .row }, k_dim, .bfloat16, out_dtype);
}

pub fn prewarmHint8RotHFc(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    format: ?Format,
    k_dim: u32,
    in_dtype: op_contract.DType,
    out_dtype: op_contract.DType,
) common.DispatchError!qs.Pipeline {
    if (dev.vt.kind != .metal) return error.UnsupportedOperation;
    if (k_dim > F3_MAX_K) return error.InvalidShape;
    const plan = f3_rules.resolveRotatePlan(1, k_dim, format) orelse return error.InvalidShape;
    const h_blk = plan.h_blk;
    if (h_blk != 64 and h_blk != 256) return error.InvalidShape;
    if (!rotDTypePairSupported(h_blk, in_dtype, out_dtype)) return error.UnsupportedDType;
    if (h_blk == 256 and in_dtype == .bfloat16) {
        if (k_dim == 2048) {
            return switch (out_dtype) {
                .bfloat16 => try cache.getOrCompileBundle(dev, makeBundle("quant_hint8_rot_bf16")),
                .float16 => try cache.getOrCompileBundle(dev, makeBundle("quant_hint8_rot_f16")),
                .float32 => try cache.getOrCompileBundle(dev, makeBundle("quant_hint8_rot_f32")),
                else => return error.UnsupportedDType,
            };
        }
        return hint8_rot.prewarmHint8RotGenericFc(dev, cache, k_dim, out_dtype);
    }
    const pso = if (h_blk == 256) switch (in_dtype) {
        .float16 => switch (out_dtype) {
            .bfloat16 => try cache.getOrCompileBundleFc(dev, makeBundle("quant_hint8_rot_h256_f16_bf16"), &try buildKDimFnConstants(f3.graph_quant_hint8_rot_h256_f16_bf16.single, k_dim)),
            .float16 => try cache.getOrCompileBundleFc(dev, makeBundle("quant_hint8_rot_h256_f16_f16"), &try buildKDimFnConstants(f3.graph_quant_hint8_rot_h256_f16_f16.single, k_dim)),
            .float32 => try cache.getOrCompileBundleFc(dev, makeBundle("quant_hint8_rot_h256_f16_f32"), &try buildKDimFnConstants(f3.graph_quant_hint8_rot_h256_f16_f32.single, k_dim)),
            else => return error.UnsupportedDType,
        },
        .float32 => switch (out_dtype) {
            .bfloat16 => try cache.getOrCompileBundleFc(dev, makeBundle("quant_hint8_rot_h256_f32_bf16"), &try buildKDimFnConstants(f3.graph_quant_hint8_rot_h256_f32_bf16.single, k_dim)),
            .float16 => try cache.getOrCompileBundleFc(dev, makeBundle("quant_hint8_rot_h256_f32_f16"), &try buildKDimFnConstants(f3.graph_quant_hint8_rot_h256_f32_f16.single, k_dim)),
            .float32 => try cache.getOrCompileBundleFc(dev, makeBundle("quant_hint8_rot_h256_f32_f32"), &try buildKDimFnConstants(f3.graph_quant_hint8_rot_h256_f32_f32.single, k_dim)),
            else => return error.UnsupportedDType,
        },
        else => return error.UnsupportedDType,
    } else switch (in_dtype) {
        .bfloat16 => switch (out_dtype) {
            .bfloat16 => try cache.getOrCompileBundleFc(dev, makeBundle("quant_hint8_rot_h64_bf16"), &try buildKDimFnConstants(f3.graph_quant_hint8_rot_h64_bf16.single, k_dim)),
            .float16 => try cache.getOrCompileBundleFc(dev, makeBundle("quant_hint8_rot_h64_f16"), &try buildKDimFnConstants(f3.graph_quant_hint8_rot_h64_f16.single, k_dim)),
            .float32 => try cache.getOrCompileBundleFc(dev, makeBundle("quant_hint8_rot_h64_f32"), &try buildKDimFnConstants(f3.graph_quant_hint8_rot_h64_f32.single, k_dim)),
            else => return error.UnsupportedDType,
        },
        .float16 => try cache.getOrCompileBundleFc(dev, makeBundle("quant_hint8_rot_h64_f16_f16"), &try buildKDimFnConstants(f3.graph_quant_hint8_rot_h64_f16_f16.single, k_dim)),
        .float32 => try cache.getOrCompileBundleFc(dev, makeBundle("quant_hint8_rot_h64_f32_f32"), &try buildKDimFnConstants(f3.graph_quant_hint8_rot_h64_f32_f32.single, k_dim)),
        else => return error.UnsupportedDType,
    };
    if (pso.simd_width != SIMD_WIDTH or pso.max_tg_threads < plan.tg_threads) return error.OccupancyFloorFailed;
    return pso;
}

fn dispatchRotH(
    comptime root: fusion.tree.Root,
    comptime prefix: []const u8,
    comptime strict_fc: bool,
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    ticket: anytype,
    spec: Hint8RotHSpec,
    dims: RotHDims,
) common.DispatchError!common.DispatchResult {
    const bundle = makeBundle(prefix);
    const p: f3.F3QuantParams = .{ .m_rows = dims.m_rows, .k_dim = dims.k_dim };
    const pso = try bindSpecializedOrPrewarm(root, strict_fc, dev, cache, enc, ticket, bundle, p);
    if (pso.simd_width != SIMD_WIDTH or pso.max_tg_threads < dims.plan.tg_threads) return error.OccupancyFloorFailed;

    const grid: [3]u32 = dims.plan.grid_tg;
    const tg: [3]u32 = .{ dims.plan.tg_threads, 1, 1 };
    try enc.setTensorReadOnly(spec.x, comptime common.bufSlot(root, "x"));
    try enc.setTensor(spec.x_rot, comptime common.bufSlot(root, "x_rot"));
    try enc.launchThreadgroups(ticket, grid, tg);
    return .{
        .graph_name = common.graphNameFromBundle(bundle),
        .grid = grid,
        .tg = tg,
        .metrics = .{
            .max_total_threads_per_threadgroup = pso.max_tg_threads,
            .thread_execution_width = pso.simd_width,
            .static_tg_memory_bytes = 0,
        },
    };
}

fn encodeHint8RotHImpl(
    comptime strict_fc: bool,
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: Hint8RotHSpec,
) common.DispatchError!common.DispatchResult {
    if (dev.vt.kind != .metal) return error.UnsupportedOperation;
    const facts: op_contract.Facts(RotHArg) = .init(.{
        .x = spec.x.facts(),
        .x_rot = spec.x_rot.facts(),
    });
    const v = try op_contract.validate(&HINT8_ROT_H_CONTRACT, .metal, &facts, spec.format);
    if (v.dims.plan.h_blk == 256) {
        return switch (v.dims.in_dtype) {
            .bfloat16 => blk_bf: {
                if (v.dims.k_dim == 2048) {
                    break :blk_bf hint8_rot.encodeHint8Rot(dev, cache, enc, .{ .x = spec.x, .x_rot = spec.x_rot });
                }
                if (comptime !strict_fc) {
                    _ = try hint8_rot.prewarmHint8RotGenericFc(dev, cache, v.dims.k_dim, v.dims.out_dtype);
                }
                break :blk_bf hint8_rot.encodeHint8RotFc(dev, cache, enc, .{ .x = spec.x, .x_rot = spec.x_rot });
            },
            .float16 => switch (v.dims.out_dtype) {
                .bfloat16 => dispatchRotH(f3.graph_quant_hint8_rot_h256_f16_bf16.single, "quant_hint8_rot_h256_f16_bf16", strict_fc, dev, cache, enc, v.ticket(), spec, v.dims),
                .float16 => dispatchRotH(f3.graph_quant_hint8_rot_h256_f16_f16.single, "quant_hint8_rot_h256_f16_f16", strict_fc, dev, cache, enc, v.ticket(), spec, v.dims),
                .float32 => dispatchRotH(f3.graph_quant_hint8_rot_h256_f16_f32.single, "quant_hint8_rot_h256_f16_f32", strict_fc, dev, cache, enc, v.ticket(), spec, v.dims),
                else => error.UnsupportedDType,
            },
            .float32 => switch (v.dims.out_dtype) {
                .bfloat16 => dispatchRotH(f3.graph_quant_hint8_rot_h256_f32_bf16.single, "quant_hint8_rot_h256_f32_bf16", strict_fc, dev, cache, enc, v.ticket(), spec, v.dims),
                .float16 => dispatchRotH(f3.graph_quant_hint8_rot_h256_f32_f16.single, "quant_hint8_rot_h256_f32_f16", strict_fc, dev, cache, enc, v.ticket(), spec, v.dims),
                .float32 => dispatchRotH(f3.graph_quant_hint8_rot_h256_f32_f32.single, "quant_hint8_rot_h256_f32_f32", strict_fc, dev, cache, enc, v.ticket(), spec, v.dims),
                else => error.UnsupportedDType,
            },
            else => error.UnsupportedDType,
        };
    }
    return switch (v.dims.in_dtype) {
        .bfloat16 => switch (v.dims.out_dtype) {
            .bfloat16 => dispatchRotH(f3.graph_quant_hint8_rot_h64_bf16.single, "quant_hint8_rot_h64_bf16", strict_fc, dev, cache, enc, v.ticket(), spec, v.dims),
            .float16 => dispatchRotH(f3.graph_quant_hint8_rot_h64_f16.single, "quant_hint8_rot_h64_f16", strict_fc, dev, cache, enc, v.ticket(), spec, v.dims),
            .float32 => dispatchRotH(f3.graph_quant_hint8_rot_h64_f32.single, "quant_hint8_rot_h64_f32", strict_fc, dev, cache, enc, v.ticket(), spec, v.dims),
            else => error.UnsupportedDType,
        },
        .float16 => dispatchRotH(f3.graph_quant_hint8_rot_h64_f16_f16.single, "quant_hint8_rot_h64_f16_f16", strict_fc, dev, cache, enc, v.ticket(), spec, v.dims),
        .float32 => dispatchRotH(f3.graph_quant_hint8_rot_h64_f32_f32.single, "quant_hint8_rot_h64_f32_f32", strict_fc, dev, cache, enc, v.ticket(), spec, v.dims),
        else => error.UnsupportedDType,
    };
}

pub fn encodeHint8RotH(dev: qs.Device, cache: *qs.PipelineCache, enc: *qs.Encoder, spec: Hint8RotHSpec) common.DispatchError!common.DispatchResult {
    return encodeHint8RotHImpl(false, dev, cache, enc, spec);
}

pub fn encodeHint8RotHFc(dev: qs.Device, cache: *qs.PipelineCache, enc: *qs.Encoder, spec: Hint8RotHSpec) common.DispatchError!common.DispatchResult {
    return encodeHint8RotHImpl(true, dev, cache, enc, spec);
}

test "quant/f3_dispatch: Option-B contract domains, f3_rules derivation, alignment, and K<=16384 limits" {
    const c_env = struct {
        extern "c" fn setenv(name: [*:0]const u8, value: [*:0]const u8, overwrite: c_int) c_int;
        extern "c" fn unsetenv(name: [*:0]const u8) c_int;
    };
    var prev_buf: [32]u8 = undefined;
    var prev_len: ?usize = null;
    if (std.c.getenv("TNX_QUANT_FAST")) |p| {
        const s = std.mem.span(p);
        const n = @min(s.len, prev_buf.len - 1);
        @memcpy(prev_buf[0..n], s[0..n]);
        prev_buf[n] = 0;
        prev_len = n;
    }
    defer {
        if (prev_len != null) {
            _ = c_env.setenv("TNX_QUANT_FAST", @ptrCast(&prev_buf), 1);
        } else {
            _ = c_env.unsetenv("TNX_QUANT_FAST");
        }
    }

    // SmallMRf accepts bf16 M in 1..64, K in 256..16384; refuses f32, M=65, K=16640
    const sm_ok: op_contract.Facts(SmallMArg) = .init(.{
        .x = common.makeFakeFacts(&.{ 64, 2304 }, .bfloat16, 1),
        .q = common.makeFakeFacts(&.{ 64, 2304 }, .int8, 2),
        .s = common.makeFakeFacts(&.{64}, .float32, 3),
    });
    const v_sm = try op_contract.validate(&SMALLM_RF_CONTRACT, .metal, &sm_ok, {});
    try std.testing.expectEqual(@as(u32, 9), v_sm.dims.plan.nsg_q);

    const sm_f32: op_contract.Facts(SmallMArg) = .init(.{
        .x = common.makeFakeFacts(&.{ 4, 2048 }, .float32, 1),
        .q = common.makeFakeFacts(&.{ 4, 2048 }, .int8, 2),
        .s = common.makeFakeFacts(&.{4}, .float32, 3),
    });
    try std.testing.expectError(error.InvalidDType, op_contract.validate(&SMALLM_RF_CONTRACT, .metal, &sm_f32, {}));

    // QuantF3 derives (h_val, b_val, fast_mode, grid) from Format + Side + TNX_QUANT_FAST
    _ = c_env.setenv("TNX_QUANT_FAST", "0", 1);
    const ds_ok: op_contract.Facts(QuantF3Arg) = .init(.{
        .x = common.makeFakeFacts(&.{ 512, 16384 }, .bfloat16, 1),
        .q = common.makeFakeFacts(&.{ 512, 16384 }, .int8, 2),
        .s = common.makeFakeFacts(&.{512}, .float32, 3),
        .x_rot = null,
    });
    const v_ds = try op_contract.validate(&QUANT_F3_CONTRACT, .metal, &ds_ok, .{ .format = .{ .h = 256, .scale = .row } });
    try std.testing.expectEqual(QuantF3RowKind.rf_h256_bf16, v_ds.dims.kind);

    const ink_ok: op_contract.Facts(QuantF3Arg) = .init(.{
        .x = common.makeFakeFacts(&.{ 128, 1152 }, .float32, 1),
        .q = common.makeFakeFacts(&.{ 128, 1152 }, .int8, 2),
        .s = common.makeFakeFacts(&.{128}, .float32, 3),
        .x_rot = null,
    });
    const v_ink = try op_contract.validate(&QUANT_F3_CONTRACT, .metal, &ink_ok, .{ .format = .{ .h = 64, .scale = .row } });
    try std.testing.expectEqual(QuantF3RowKind.rf_h64_f32, v_ink.dims.kind);

    // Split B256F/RF format with side=.w derives per-row b_val=0
    const split_w_ok: op_contract.Facts(QuantF3Arg) = .init(.{
        .x = common.makeFakeFacts(&.{ 64, 2048 }, .bfloat16, 1),
        .q = common.makeFakeFacts(&.{ 64, 2048 }, .int8, 2),
        .s = common.makeFakeFacts(&.{64}, .float32, 3),
        .x_rot = null,
    });
    const v_split_w = try op_contract.validate(&QUANT_F3_CONTRACT, .metal, &split_w_ok, .{
        .format = .{ .h = 256, .scale = .block, .b = 256, .wrow = true },
        .side = .w,
    });
    try std.testing.expectEqual(@as(u32, 0), v_split_w.dims.plan.b_val);
    try std.testing.expectEqual(QuantF3RowKind.rf_h256_bf16, v_split_w.dims.kind);

    // QuantF3 routes H=256 B=256 bf16 non-served K to existing quant_b256_generic_bf16,
    // and under TNX_QUANT_FAST=1 selects fast_mode=1 at M>=512 while keeping R1 at M=511.
    const fmt_b256: Format = .{ .h = 256, .scale = .block, .b = 256 };
    const gen_bf_ok: op_contract.Facts(QuantF3Arg) = .init(.{
        .x = common.makeFakeFacts(&.{ 64, 5120 }, .bfloat16, 1),
        .q = common.makeFakeFacts(&.{ 64, 5120 }, .int8, 2),
        .s = common.makeFakeFacts(&.{ 20, 64 }, .float32, 3),
        .x_rot = null,
    });
    const v_gen = try op_contract.validate(&QUANT_F3_CONTRACT, .metal, &gen_bf_ok, .{ .format = fmt_b256 });
    try std.testing.expectEqual(QuantF3RowKind.served_b256_generic_bf16, v_gen.dims.kind);

    _ = c_env.setenv("TNX_QUANT_FAST", "1", 1);
    const f32_m511: op_contract.Facts(QuantF3Arg) = .init(.{
        .x = common.makeFakeFacts(&.{ 511, 2048 }, .float32, 1),
        .q = common.makeFakeFacts(&.{ 511, 2048 }, .int8, 2),
        .s = common.makeFakeFacts(&.{ 8, 511 }, .float32, 3),
        .x_rot = null,
    });
    const v_f32_m511 = try op_contract.validate(&QUANT_F3_CONTRACT, .metal, &f32_m511, .{ .format = fmt_b256 });
    try std.testing.expectEqual(@as(u8, 0), v_f32_m511.dims.plan.fast_mode);
    try std.testing.expectEqual(QuantF3RowKind.b256_r1_gen_f32, v_f32_m511.dims.kind);

    const f32_fast_ok: op_contract.Facts(QuantF3Arg) = .init(.{
        .x = common.makeFakeFacts(&.{ 512, 2048 }, .float32, 1),
        .q = common.makeFakeFacts(&.{ 512, 2048 }, .int8, 2),
        .s = common.makeFakeFacts(&.{ 8, 512 }, .float32, 3),
        .x_rot = null,
    });
    const v_f32_fast = try op_contract.validate(&QUANT_F3_CONTRACT, .metal, &f32_fast_ok, .{ .format = fmt_b256 });
    try std.testing.expectEqual(@as(u8, 1), v_f32_fast.dims.plan.fast_mode);
    try std.testing.expectEqual(QuantF3RowKind.b256_fast_gen_f32, v_f32_fast.dims.kind);

    // Hint8RotH derives H from Format.hint8(K) when format==null, or uses explicit weight Format (Inkling 2 H=64 at K=1152)
    const fmt_h64: Format = .{ .h = 64, .scale = .row };
    const fmt_h128: Format = .{ .h = 128, .scale = .row };
    const rot64_ok: op_contract.Facts(RotHArg) = .init(.{
        .x = common.makeFakeFacts(&.{ 16, 1152 }, .bfloat16, 1),
        .x_rot = common.makeFakeFacts(&.{ 16, 1152 }, .bfloat16, 2),
    });
    const v_rot64 = try op_contract.validate(&HINT8_ROT_H_CONTRACT, .metal, &rot64_ok, fmt_h64);
    try std.testing.expectEqual(@as(u32, 18), v_rot64.dims.plan.nb);
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&HINT8_ROT_H_CONTRACT, .metal, &rot64_ok, fmt_h128));
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&HINT8_ROT_H_CONTRACT, .metal, &rot64_ok, null));

    const rot64_f16_ok: op_contract.Facts(RotHArg) = .init(.{
        .x = common.makeFakeFacts(&.{ 16, 1152 }, .float16, 1),
        .x_rot = common.makeFakeFacts(&.{ 16, 1152 }, .float16, 2),
    });
    _ = try op_contract.validate(&HINT8_ROT_H_CONTRACT, .metal, &rot64_f16_ok, fmt_h64);
    const rot256_f32_ok: op_contract.Facts(RotHArg) = .init(.{
        .x = common.makeFakeFacts(&.{ 16, 2304 }, .float32, 1),
        .x_rot = common.makeFakeFacts(&.{ 16, 2304 }, .float32, 2),
    });
    const v_rot256_auto = try op_contract.validate(&HINT8_ROT_H_CONTRACT, .metal, &rot256_f32_ok, null);
    try std.testing.expectEqual(@as(u32, 256), v_rot256_auto.dims.plan.h_blk);
    const rot64_mixed_bad: op_contract.Facts(RotHArg) = .init(.{
        .x = common.makeFakeFacts(&.{ 16, 1152 }, .float16, 1),
        .x_rot = common.makeFakeFacts(&.{ 16, 1152 }, .bfloat16, 2),
    });
    try std.testing.expectError(error.InvalidDType, op_contract.validate(&HINT8_ROT_H_CONTRACT, .metal, &rot64_mixed_bad, fmt_h64));
}
