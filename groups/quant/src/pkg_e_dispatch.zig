// SPDX-License-Identifier: Apache-2.0
//! Fail-closed single-table runtime dispatchers for Package E `turbonax_quant` kernels:
//!   1. `encodeQuantSmallMRf` / `encodeQuantSmallMB256Generic` (`rq.metal`, `hint8_nax_narrow.metal` NARROW_OP 2)
//!   2. `encodeQuantGeneral` (`w8a8_quant.metal`, `H/B in {0,32,64,128,256}`, `EMIT_ROT in {none,bf16,f32}`)
//!   3. `encodeHint8RotGeneral` (`hint8_gemv.metal` STEP 1, `H_BLK in {64,128,256}`, `x,out in {bf16,f16,f32}`)

const std = @import("std");
const qs = @import("quicksilver");
const fusion_gen = @import("turbonax_fusion_generated");
const graphs = @import("graphs.zig");
const pkg_e_graphs = @import("pkg_e_graphs.zig");
const common = @import("common.zig");

const op_contract = qs.op_contract;
const SIMD_WIDTH: u32 = 32;

// ── Function constant indices matching `groups/quant/kernels/quant_h256_hooks.qkh.hpp` ──
pub const FC_Q_K: u16 = 150;
pub const FC_Q_NSG: u16 = 151;
pub const FC_Q_H: u16 = 152;
pub const FC_Q_B: u16 = 153;
pub const FC_Q_INVB: u16 = 154;
pub const FC_Q_FAST: u16 = 155;

pub fn invSqrtBits(h: u32) u32 {
    return switch (h) {
        0 => 0,
        2 => @bitCast(@as(f32, @floatCast(1.0 / @sqrt(@as(f64, 2.0))))),
        4 => @bitCast(@as(f32, 0.5)),
        8 => @bitCast(@as(f32, @floatCast(1.0 / @sqrt(@as(f64, 8.0))))),
        16 => @bitCast(@as(f32, 0.25)),
        32 => @bitCast(@as(f32, @floatCast(1.0 / @sqrt(@as(f64, 32.0))))),
        64 => 0x3E000000, // 0.125f exact
        128 => @bitCast(@as(f32, @floatCast(1.0 / @sqrt(@as(f64, 128.0))))),
        256 => 0x3D800000, // 0.0625f exact
        else => 0,
    };
}

fn makeBundle(comptime prefix: []const u8) qs.KernelBundle {
    return .{
        .fn_name_z = @field(fusion_gen, prefix ++ "_metal_fn"),
        .msl_source = @field(fusion_gen, prefix ++ "_metal_msl"),
        .math_mode = @field(fusion_gen, prefix ++ "_metal_math_mode"),
    };
}

// ═════════════════════════════════════════════════════════════════════════════
// 1. Small-M RF (`rq.metal` + `hint8_nax_narrow.metal` NARROW_OP 2 IS_BLOCK 0)
// ═════════════════════════════════════════════════════════════════════════════

pub const SmallMRfGraphRow = struct {
    x_dt: op_contract.DType,
    bundle: qs.KernelBundle,
};

pub const SMALLM_RF_TABLE = [_]SmallMRfGraphRow{
    .{ .x_dt = .bfloat16, .bundle = makeBundle("quant_smallm_rf_bf16") },
    .{ .x_dt = .float32, .bundle = makeBundle("quant_smallm_rf_f32") },
};

comptime {
    const ref_root = pkg_e_graphs.graph_quant_smallm_rf_bf16.single;
    const alt_root = pkg_e_graphs.graph_quant_smallm_rf_f32.single;
    if (common.bufSlot(ref_root, "x") != common.bufSlot(alt_root, "x") or
        common.bufSlot(ref_root, "q") != common.bufSlot(alt_root, "q") or
        common.bufSlot(ref_root, "s") != common.bufSlot(alt_root, "s") or
        common.paramsSlot(ref_root) != common.paramsSlot(alt_root))
    {
        @compileError("SMALLM_RF_TABLE slot layout mismatch");
    }
}

pub fn selectSmallMRfRow(x_dt: op_contract.DType) ?*const SmallMRfGraphRow {
    for (&SMALLM_RF_TABLE) |*row| {
        if (row.x_dt == x_dt) return row;
    }
    return null;
}

pub const QuantSmallMRfSpec = struct {
    /// `[M, K]`, bf16 or f32, row-contiguous, 16-byte aligned (`K >= 256`, `K % 256 == 0`, `K <= 65536`).
    x: qs.Tensor,
    /// `[M, K]`, int8, row-contiguous, 8-byte aligned (`uint2` store).
    q: qs.Tensor,
    /// `[M]`, f32, row-contiguous, 4-byte aligned.
    s: qs.Tensor,
};

pub const SmallMRfArg = enum(u8) { x, q, s };
pub const SmallMRfDims = struct {
    m_rows: u32,
    k_dim: u32,
    nsg_q: u32,
    row_idx: usize,
};

fn validateSmallMRf(
    facts: *const op_contract.Facts(SmallMRfArg),
    _: void,
) op_contract.Error!op_contract.Need(SmallMRfArg, SmallMRfDims) {
    const xf = facts.get(.x) orelse return error.InvalidShape;
    const qf = facts.get(.q) orelse return error.InvalidShape;
    const sf = facts.get(.s) orelse return error.InvalidShape;

    const m = try op_contract.checkedPosDimU32(xf.shape[0]);
    const k = try op_contract.checkedPosDimU32(xf.shape[1]);
    if (m > 64) return error.InvalidShape;
    if (k < 256 or (k % 256) != 0 or k > 65536) return error.InvalidShape;
    if (qf.shape[0] != xf.shape[0] or qf.shape[1] != xf.shape[1]) return error.InvalidShape;
    if (sf.shape[0] != xf.shape[0]) return error.InvalidShape;

    // Widest accesses: x uint4/float4 (16B), q uint2 (8B), s float (4B).
    if (!op_contract.isByteOffsetAligned(xf, 16)) return error.InvalidShape;
    if (!op_contract.isByteOffsetAligned(qf, 8)) return error.InvalidShape;
    if (!op_contract.isByteOffsetAligned(sf, 4)) return error.InvalidShape;

    const row = selectSmallMRfRow(xf.dtype) orelse return error.InvalidDType;
    const row_idx: usize = (@intFromPtr(row) - @intFromPtr(&SMALLM_RF_TABLE[0])) / @sizeOf(SmallMRfGraphRow);
    const elems = try op_contract.checkedMulU64(m, k);
    if (elems > std.math.maxInt(u32)) return error.InvalidShape;
    const nb = k / 256;
    const nsg_q: u32 = if (nb <= 16) nb else 16;

    return .{
        .dims = .{ .m_rows = m, .k_dim = k, .nsg_q = nsg_q, .row_idx = row_idx },
        .elems = .init(.{ .x = elems, .q = elems, .s = m }),
    };
}

const BF16_F32 = op_contract.DTypeSet.fromSlice(&.{ .bfloat16, .float32 });

pub const SMALLM_RF_CONTRACT: op_contract.OpContract(SmallMRfArg, common.Route, void, SmallMRfDims) = .{
    .args = .init(.{
        .x = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = BF16_F32, .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .q = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.int8), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .s = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.exact(1), .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
    }),
    .kernels = .init(.{
        .metal = &.{
            fusion_gen.quant_smallm_rf_bf16_metal_fn,
            fusion_gen.quant_smallm_rf_f32_metal_fn,
        },
    }),
    .dims = validateSmallMRf,
};

pub fn makeSmallMRfFnConstants(k_dim: u32, nsg_q: u32) qs.Error!qs.FnConstants {
    var fc: qs.FnConstants = .none;
    try fc.putInt32(FC_Q_K, @intCast(k_dim));
    try fc.putInt32(FC_Q_NSG, @intCast(nsg_q));
    return fc;
}

pub fn encodeQuantSmallMRfWithPso(
    enc: *qs.Encoder,
    pso: qs.Pipeline,
    spec: QuantSmallMRfSpec,
) common.DispatchError!common.DispatchResult {
    const facts: op_contract.Facts(SmallMRfArg) = .init(.{
        .x = spec.x.facts(),
        .q = spec.q.facts(),
        .s = spec.s.facts(),
    });
    const v = try op_contract.validate(&SMALLM_RF_CONTRACT, .metal, &facts, {});
    const row = &SMALLM_RF_TABLE[v.dims.row_idx];
    if (pso.kernel_id != op_contract.kernelId(row.bundle.fn_name_z)) return error.InvalidShape;
    const tg_threads = v.dims.nsg_q * SIMD_WIDTH;
    if (pso.simd_width != SIMD_WIDTH or pso.max_tg_threads < tg_threads) return error.OccupancyFloorFailed;

    const root = pkg_e_graphs.graph_quant_smallm_rf_bf16.single;
    const p: pkg_e_graphs.SmallMRfParams = .{ .m_rows = v.dims.m_rows };
    const grid: [3]u32 = .{ v.dims.m_rows, 1, 1 };
    const tg: [3]u32 = .{ tg_threads, 1, 1 };

    try enc.bindPipeline(v.ticket(), pso);
    try enc.setTensorReadOnly(spec.x, comptime common.bufSlot(root, "x"));
    try enc.setTensor(spec.q, comptime common.bufSlot(root, "q"));
    try enc.setTensor(spec.s, comptime common.bufSlot(root, "s"));
    try enc.setValue(pkg_e_graphs.SmallMRfParams, &p, comptime common.paramsSlot(root));
    try enc.launchThreadgroups(v.ticket(), grid, tg);
    return .{
        .graph_name = common.graphNameFromBundle(row.bundle),
        .grid = grid,
        .tg = tg,
        .metrics = .{
            .max_total_threads_per_threadgroup = pso.max_tg_threads,
            .thread_execution_width = pso.simd_width,
            .static_tg_memory_bytes = pkg_e_graphs.SMALLM_RF_SMEM_BYTES,
        },
    };
}

pub fn encodeQuantSmallMRf(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: QuantSmallMRfSpec,
) common.DispatchError!common.DispatchResult {
    if (dev.vt.kind != .metal) return error.UnsupportedOperation;
    const facts: op_contract.Facts(SmallMRfArg) = .init(.{
        .x = spec.x.facts(),
        .q = spec.q.facts(),
        .s = spec.s.facts(),
    });
    const v = try op_contract.validate(&SMALLM_RF_CONTRACT, .metal, &facts, {});
    const row = &SMALLM_RF_TABLE[v.dims.row_idx];
    const fc = try makeSmallMRfFnConstants(v.dims.k_dim, v.dims.nsg_q);
    const src = row.bundle.msl_source orelse return error.UnsupportedOperation;
    const pso = try cache.getOrCompileStaticFc(dev, .msl, src, row.bundle.fn_name_z, row.bundle.math_mode, &fc);
    return encodeQuantSmallMRfWithPso(enc, pso, spec);
}

// ═════════════════════════════════════════════════════════════════════════════
// 2. Small-M B256F generic (`hint8_nax_narrow.metal` NARROW_OP 2 IS_BLOCK 1)
// ═════════════════════════════════════════════════════════════════════════════

pub const SMALLM_B256_TABLE = [_]SmallMRfGraphRow{
    .{ .x_dt = .bfloat16, .bundle = makeBundle("quant_smallm_b256_generic_bf16") },
    .{ .x_dt = .float32, .bundle = makeBundle("quant_smallm_b256_generic_f32") },
};

comptime {
    const ref_root = pkg_e_graphs.graph_quant_smallm_b256_generic_bf16.single;
    const alt_root = pkg_e_graphs.graph_quant_smallm_b256_generic_f32.single;
    if (common.bufSlot(ref_root, "x") != common.bufSlot(alt_root, "x") or
        common.bufSlot(ref_root, "q") != common.bufSlot(alt_root, "q") or
        common.bufSlot(ref_root, "s") != common.bufSlot(alt_root, "s") or
        common.paramsSlot(ref_root) != common.paramsSlot(alt_root))
    {
        @compileError("SMALLM_B256_TABLE slot layout mismatch");
    }
}

pub fn selectSmallMB256Row(x_dt: op_contract.DType) ?*const SmallMRfGraphRow {
    for (&SMALLM_B256_TABLE) |*row| {
        if (row.x_dt == x_dt) return row;
    }
    return null;
}

pub const QuantSmallMB256GenericSpec = struct {
    /// `[M, K]`, bf16 or f32, row-contiguous, 16-byte aligned (`K >= 256`, `K % 256 == 0`, `K <= 65536`).
    x: qs.Tensor,
    /// `[M, K]`, int8, row-contiguous, 8-byte aligned (`uint2` store).
    q: qs.Tensor,
    /// `[M, K / 256]`, f32, row-contiguous, 4-byte aligned.
    s: qs.Tensor,
};

pub const SmallMB256Dims = struct {
    m_rows: u32,
    k_dim: u32,
    nb: u32,
    row_idx: usize,
};

fn validateSmallMB256(
    facts: *const op_contract.Facts(SmallMRfArg),
    _: void,
) op_contract.Error!op_contract.Need(SmallMRfArg, SmallMB256Dims) {
    const xf = facts.get(.x) orelse return error.InvalidShape;
    const qf = facts.get(.q) orelse return error.InvalidShape;
    const sf = facts.get(.s) orelse return error.InvalidShape;

    const m = try op_contract.checkedPosDimU32(xf.shape[0]);
    const k = try op_contract.checkedPosDimU32(xf.shape[1]);
    if (m > 64) return error.InvalidShape;
    if (k < 256 or (k % 256) != 0 or k > 65536) return error.InvalidShape;
    const nb = k / 256;
    if (qf.shape[0] != xf.shape[0] or qf.shape[1] != xf.shape[1]) return error.InvalidShape;
    if (sf.shape[0] != xf.shape[0] or sf.shape[1] != @as(i32, @intCast(nb))) return error.InvalidShape;

    if (!op_contract.isByteOffsetAligned(xf, 16)) return error.InvalidShape;
    if (!op_contract.isByteOffsetAligned(qf, 8)) return error.InvalidShape;
    if (!op_contract.isByteOffsetAligned(sf, 4)) return error.InvalidShape;

    const row = selectSmallMB256Row(xf.dtype) orelse return error.InvalidDType;
    const row_idx: usize = (@intFromPtr(row) - @intFromPtr(&SMALLM_B256_TABLE[0])) / @sizeOf(SmallMRfGraphRow);
    const elems = try op_contract.checkedMulU64(m, k);
    const s_elems = try op_contract.checkedMulU64(m, nb);
    if (elems > std.math.maxInt(u32)) return error.InvalidShape;
    return .{
        .dims = .{ .m_rows = m, .k_dim = k, .nb = nb, .row_idx = row_idx },
        .elems = .init(.{ .x = elems, .q = elems, .s = s_elems }),
    };
}

pub const SMALLM_B256_CONTRACT: op_contract.OpContract(SmallMRfArg, common.Route, void, SmallMB256Dims) = .{
    .args = .init(.{
        .x = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = BF16_F32, .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .q = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.int8), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .s = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
    }),
    .kernels = .init(.{
        .metal = &.{
            fusion_gen.quant_smallm_b256_generic_bf16_metal_fn,
            fusion_gen.quant_smallm_b256_generic_f32_metal_fn,
        },
    }),
    .dims = validateSmallMB256,
};

pub fn encodeQuantSmallMB256Generic(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: QuantSmallMB256GenericSpec,
) common.DispatchError!common.DispatchResult {
    if (dev.vt.kind != .metal) return error.UnsupportedOperation;
    const facts: op_contract.Facts(SmallMRfArg) = .init(.{
        .x = spec.x.facts(),
        .q = spec.q.facts(),
        .s = spec.s.facts(),
    });
    const v = try op_contract.validate(&SMALLM_B256_CONTRACT, .metal, &facts, {});
    const row = &SMALLM_B256_TABLE[v.dims.row_idx];
    const pso = try cache.getOrCompileBundle(dev, row.bundle);
    if (pso.simd_width != SIMD_WIDTH or pso.max_tg_threads < SIMD_WIDTH) return error.OccupancyFloorFailed;

    const root = pkg_e_graphs.graph_quant_smallm_b256_generic_bf16.single;
    const p: pkg_e_graphs.SmallMB256GenericParams = .{ .m_rows = v.dims.m_rows, .k_dim = v.dims.k_dim };
    const grid: [3]u32 = .{ v.dims.nb, v.dims.m_rows, 1 };
    const tg: [3]u32 = .{ SIMD_WIDTH, 1, 1 };

    try enc.bindPipeline(v.ticket(), pso);
    try enc.setTensorReadOnly(spec.x, comptime common.bufSlot(root, "x"));
    try enc.setTensor(spec.q, comptime common.bufSlot(root, "q"));
    try enc.setTensor(spec.s, comptime common.bufSlot(root, "s"));
    try enc.setValue(pkg_e_graphs.SmallMB256GenericParams, &p, comptime common.paramsSlot(root));
    try enc.launchThreadgroups(v.ticket(), grid, tg);
    return .{
        .graph_name = common.graphNameFromBundle(row.bundle),
        .grid = grid,
        .tg = tg,
        .metrics = .{
            .max_total_threads_per_threadgroup = pso.max_tg_threads,
            .thread_execution_width = pso.simd_width,
            .static_tg_memory_bytes = 0,
        },
    };
}

// ═════════════════════════════════════════════════════════════════════════════
// 3. General `w8a8_quant.metal` (`QuantGeneralCore`, 24 graphs)
// ═════════════════════════════════════════════════════════════════════════════

pub const QuantGenGraphRow = struct {
    x_dt: op_contract.DType,
    rot_dt: ?op_contract.DType,
    rr: u32,
    bundle: qs.KernelBundle,
};

pub const QUANT_GEN_TABLE = [_]QuantGenGraphRow{
    .{ .x_dt = .bfloat16, .rot_dt = null, .rr = 1, .bundle = makeBundle("quant_gen_bf16_rr1") },
    .{ .x_dt = .bfloat16, .rot_dt = null, .rr = 2, .bundle = makeBundle("quant_gen_bf16_rr2") },
    .{ .x_dt = .bfloat16, .rot_dt = null, .rr = 4, .bundle = makeBundle("quant_gen_bf16_rr4") },
    .{ .x_dt = .bfloat16, .rot_dt = null, .rr = 8, .bundle = makeBundle("quant_gen_bf16_rr8") },
    .{ .x_dt = .float32, .rot_dt = null, .rr = 1, .bundle = makeBundle("quant_gen_f32_rr1") },
    .{ .x_dt = .float32, .rot_dt = null, .rr = 2, .bundle = makeBundle("quant_gen_f32_rr2") },
    .{ .x_dt = .float32, .rot_dt = null, .rr = 4, .bundle = makeBundle("quant_gen_f32_rr4") },
    .{ .x_dt = .float32, .rot_dt = null, .rr = 8, .bundle = makeBundle("quant_gen_f32_rr8") },
    .{ .x_dt = .bfloat16, .rot_dt = .bfloat16, .rr = 1, .bundle = makeBundle("quant_gen_rot_bf16_bf16_rr1") },
    .{ .x_dt = .bfloat16, .rot_dt = .bfloat16, .rr = 2, .bundle = makeBundle("quant_gen_rot_bf16_bf16_rr2") },
    .{ .x_dt = .bfloat16, .rot_dt = .bfloat16, .rr = 4, .bundle = makeBundle("quant_gen_rot_bf16_bf16_rr4") },
    .{ .x_dt = .bfloat16, .rot_dt = .bfloat16, .rr = 8, .bundle = makeBundle("quant_gen_rot_bf16_bf16_rr8") },
    .{ .x_dt = .bfloat16, .rot_dt = .float32, .rr = 1, .bundle = makeBundle("quant_gen_rot_bf16_f32_rr1") },
    .{ .x_dt = .bfloat16, .rot_dt = .float32, .rr = 2, .bundle = makeBundle("quant_gen_rot_bf16_f32_rr2") },
    .{ .x_dt = .bfloat16, .rot_dt = .float32, .rr = 4, .bundle = makeBundle("quant_gen_rot_bf16_f32_rr4") },
    .{ .x_dt = .bfloat16, .rot_dt = .float32, .rr = 8, .bundle = makeBundle("quant_gen_rot_bf16_f32_rr8") },
    .{ .x_dt = .float32, .rot_dt = .bfloat16, .rr = 1, .bundle = makeBundle("quant_gen_rot_f32_bf16_rr1") },
    .{ .x_dt = .float32, .rot_dt = .bfloat16, .rr = 2, .bundle = makeBundle("quant_gen_rot_f32_bf16_rr2") },
    .{ .x_dt = .float32, .rot_dt = .bfloat16, .rr = 4, .bundle = makeBundle("quant_gen_rot_f32_bf16_rr4") },
    .{ .x_dt = .float32, .rot_dt = .bfloat16, .rr = 8, .bundle = makeBundle("quant_gen_rot_f32_bf16_rr8") },
    .{ .x_dt = .float32, .rot_dt = .float32, .rr = 1, .bundle = makeBundle("quant_gen_rot_f32_f32_rr1") },
    .{ .x_dt = .float32, .rot_dt = .float32, .rr = 2, .bundle = makeBundle("quant_gen_rot_f32_f32_rr2") },
    .{ .x_dt = .float32, .rot_dt = .float32, .rr = 4, .bundle = makeBundle("quant_gen_rot_f32_f32_rr4") },
    .{ .x_dt = .float32, .rot_dt = .float32, .rr = 8, .bundle = makeBundle("quant_gen_rot_f32_f32_rr8") },
};

comptime {
    const plain_roots = [_]@import("quickgroup_fusion").tree.Root{
        pkg_e_graphs.graph_quant_gen_bf16_rr1.single,
        pkg_e_graphs.graph_quant_gen_bf16_rr2.single,
        pkg_e_graphs.graph_quant_gen_bf16_rr4.single,
        pkg_e_graphs.graph_quant_gen_bf16_rr8.single,
        pkg_e_graphs.graph_quant_gen_f32_rr1.single,
        pkg_e_graphs.graph_quant_gen_f32_rr2.single,
        pkg_e_graphs.graph_quant_gen_f32_rr4.single,
        pkg_e_graphs.graph_quant_gen_f32_rr8.single,
    };
    for (plain_roots[1..]) |r| {
        if (common.bufSlot(plain_roots[0], "x") != common.bufSlot(r, "x") or
            common.bufSlot(plain_roots[0], "sgn") != common.bufSlot(r, "sgn") or
            common.bufSlot(plain_roots[0], "q") != common.bufSlot(r, "q") or
            common.bufSlot(plain_roots[0], "s") != common.bufSlot(r, "s") or
            common.paramsSlot(plain_roots[0]) != common.paramsSlot(r))
        {
            @compileError("QUANT_GEN_TABLE plain slot layout mismatch");
        }
    }
    const rot_roots = [_]@import("quickgroup_fusion").tree.Root{
        pkg_e_graphs.graph_quant_gen_rot_bf16_bf16_rr1.single,
        pkg_e_graphs.graph_quant_gen_rot_bf16_bf16_rr8.single,
        pkg_e_graphs.graph_quant_gen_rot_bf16_f32_rr1.single,
        pkg_e_graphs.graph_quant_gen_rot_bf16_f32_rr8.single,
        pkg_e_graphs.graph_quant_gen_rot_f32_bf16_rr1.single,
        pkg_e_graphs.graph_quant_gen_rot_f32_bf16_rr8.single,
        pkg_e_graphs.graph_quant_gen_rot_f32_f32_rr1.single,
        pkg_e_graphs.graph_quant_gen_rot_f32_f32_rr8.single,
    };
    for (rot_roots[1..]) |r| {
        if (common.bufSlot(rot_roots[0], "x") != common.bufSlot(r, "x") or
            common.bufSlot(rot_roots[0], "sgn") != common.bufSlot(r, "sgn") or
            common.bufSlot(rot_roots[0], "q") != common.bufSlot(r, "q") or
            common.bufSlot(rot_roots[0], "s") != common.bufSlot(r, "s") or
            common.bufSlot(rot_roots[0], "x_rot") != common.bufSlot(r, "x_rot") or
            common.paramsSlot(rot_roots[0]) != common.paramsSlot(r))
        {
            @compileError("QUANT_GEN_TABLE rot slot layout mismatch");
        }
    }
}

pub fn selectQuantGenRow(x_dt: op_contract.DType, rot_dt: ?op_contract.DType, rr: u32) ?*const QuantGenGraphRow {
    for (&QUANT_GEN_TABLE) |*row| {
        if (row.x_dt == x_dt and row.rot_dt == rot_dt and row.rr == rr) return row;
    }
    return null;
}

pub const QuantGenMeta = struct {
    h_val: u32, // 0, 32, 64, 128, 256
    b_val: u32, // 0 (per-row), 32, 64, 128, 256
    fast_mode: u8 = 0, // 0, 1 (RPT=8), 2 (RPT=4); only valid when H==256 && B==256
};

pub const QuantGenSpec = struct {
    x: qs.Tensor,
    sgn: qs.Tensor,
    q: qs.Tensor,
    s: qs.Tensor,
    x_rot: ?qs.Tensor = null,
    meta: QuantGenMeta,
};

pub const QuantGenArg = enum(u8) { x, sgn, q, s, x_rot };
pub const QuantGenDims = struct {
    m_rows: u32,
    k_dim: u32,
    h_val: u32,
    b_val: u32,
    rr: u32,
    sg: u32,
    nseg: u32,
    fast_mode: u8,
    has_rot: bool,
    row_idx: usize,
};

fn isValidH(v: u32) bool {
    return v == 0 or (std.math.isPowerOfTwo(v) and v >= 2 and v <= 256);
}

fn isValidB(v: u32) bool {
    return v == 0 or v == 32 or v == 64 or v == 128 or v == 256;
}

fn validateQuantGen(
    facts: *const op_contract.Facts(QuantGenArg),
    meta: QuantGenMeta,
) op_contract.Error!op_contract.Need(QuantGenArg, QuantGenDims) {
    if (!isValidH(meta.h_val) or !isValidB(meta.b_val)) return error.InvalidShape;
    if (meta.fast_mode > 2) return error.InvalidShape;
    if (meta.fast_mode != 0 and (meta.h_val != 256 or meta.b_val != 256)) return error.InvalidShape;

    const xf = facts.get(.x) orelse return error.InvalidShape;
    const sgnf = facts.get(.sgn) orelse return error.InvalidShape;
    const qf = facts.get(.q) orelse return error.InvalidShape;
    const sf = facts.get(.s) orelse return error.InvalidShape;
    const xrf = facts.get(.x_rot);

    const m = try op_contract.checkedPosDimU32(xf.shape[0]);
    const k = try op_contract.checkedPosDimU32(xf.shape[1]);
    const sg0: u32 = if (meta.h_val > 32) meta.h_val else 32;
    const sg: u32 = if (meta.b_val > sg0) meta.b_val else sg0;
    const rr: u32 = sg / 32;
    // Match v1 `refusalQuant` (`src/root.zig:753`): K must be a multiple of 64 in 64..65536 (and multiple of sg).
    if (k < 64 or (k % 64) != 0 or k < sg or (k % sg) != 0 or k > 65536) return error.InvalidShape;
    if (meta.h_val > 0 and (k % meta.h_val) != 0) return error.InvalidShape;
    if (meta.b_val > 0 and (k % meta.b_val) != 0) return error.InvalidShape;
    const nseg = k / sg;

    if (sgnf.shape[0] != xf.shape[1]) return error.InvalidShape;
    if (qf.shape[0] != xf.shape[0] or qf.shape[1] != xf.shape[1]) return error.InvalidShape;

    const s_elems: u64 = if (meta.b_val == 0) blk_s: {
        if (sf.ndim != 1 or sf.shape[0] != xf.shape[0]) return error.InvalidShape;
        break :blk_s m;
    } else blk_s: {
        const nb = k / meta.b_val;
        if (sf.ndim != 2 or sf.shape[0] != @as(i32, @intCast(nb)) or sf.shape[1] != xf.shape[0]) return error.InvalidShape;
        break :blk_s try op_contract.checkedMulU64(nb, m);
    };

    var rot_dt: ?op_contract.DType = null;
    if (xrf) |rf| {
        if (rf.shape[0] != xf.shape[0] or rf.shape[1] != xf.shape[1]) return error.InvalidShape;
        rot_dt = rf.dtype;
    }

    // Exact alignment checks matching widest device access:
    // RR == 8: x uint4/float4 (16B), sgn float4 (16B), q uint2 (8B), x_rot uint4/float4 (16B), s float (4B).
    // RR < 8:  x scalar (dtype), sgn float (4B), q int8 (1B), x_rot scalar (dtype), s float (4B).
    const x_align: usize = if (rr == 8) 16 else xf.dtype.byteSize();
    const sgn_align: usize = if (rr == 8) 16 else 4;
    const q_align: usize = if (rr == 8) 8 else 1;
    if (!op_contract.isByteOffsetAligned(xf, x_align)) return error.InvalidShape;
    if (!op_contract.isByteOffsetAligned(sgnf, sgn_align)) return error.InvalidShape;
    if (!op_contract.isByteOffsetAligned(qf, q_align)) return error.InvalidShape;
    if (!op_contract.isByteOffsetAligned(sf, 4)) return error.InvalidShape;
    if (xrf) |rf| {
        const r_align: usize = if (rr == 8) 16 else rf.dtype.byteSize();
        if (!op_contract.isByteOffsetAligned(rf, r_align)) return error.InvalidShape;
    }

    const row = selectQuantGenRow(xf.dtype, rot_dt, rr) orelse return error.InvalidDType;
    const row_idx: usize = (@intFromPtr(row) - @intFromPtr(&QUANT_GEN_TABLE[0])) / @sizeOf(QuantGenGraphRow);
    const elems = try op_contract.checkedMulU64(m, k);
    if (elems > std.math.maxInt(u32)) return error.InvalidShape;

    return .{
        .dims = .{
            .m_rows = m,
            .k_dim = k,
            .h_val = meta.h_val,
            .b_val = meta.b_val,
            .rr = rr,
            .sg = sg,
            .nseg = nseg,
            .fast_mode = meta.fast_mode,
            .has_rot = xrf != null,
            .row_idx = row_idx,
        },
        .elems = .init(.{
            .x = elems,
            .sgn = k,
            .q = elems,
            .s = s_elems,
            .x_rot = if (xrf != null) elems else 0,
        }),
    };
}

pub const QUANT_GEN_CONTRACT: op_contract.OpContract(QuantGenArg, common.Route, QuantGenMeta, QuantGenDims) = .{
    .args = .init(.{
        .x = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = BF16_F32, .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .sgn = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(1), .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .q = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.int8), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .s = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.range(1, 2), .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .x_rot = .{ .role = .buffer_wo, .required = false, .rank = op_contract.Rank.exact(2), .dtypes = BF16_F32, .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
    }),
    .kernels = .init(.{
        .metal = &.{
            fusion_gen.quant_gen_bf16_rr1_metal_fn,
            fusion_gen.quant_gen_bf16_rr2_metal_fn,
            fusion_gen.quant_gen_bf16_rr4_metal_fn,
            fusion_gen.quant_gen_bf16_rr8_metal_fn,
            fusion_gen.quant_gen_f32_rr1_metal_fn,
            fusion_gen.quant_gen_f32_rr2_metal_fn,
            fusion_gen.quant_gen_f32_rr4_metal_fn,
            fusion_gen.quant_gen_f32_rr8_metal_fn,
            fusion_gen.quant_gen_rot_bf16_bf16_rr1_metal_fn,
            fusion_gen.quant_gen_rot_bf16_bf16_rr2_metal_fn,
            fusion_gen.quant_gen_rot_bf16_bf16_rr4_metal_fn,
            fusion_gen.quant_gen_rot_bf16_bf16_rr8_metal_fn,
            fusion_gen.quant_gen_rot_bf16_f32_rr1_metal_fn,
            fusion_gen.quant_gen_rot_bf16_f32_rr2_metal_fn,
            fusion_gen.quant_gen_rot_bf16_f32_rr4_metal_fn,
            fusion_gen.quant_gen_rot_bf16_f32_rr8_metal_fn,
            fusion_gen.quant_gen_rot_f32_bf16_rr1_metal_fn,
            fusion_gen.quant_gen_rot_f32_bf16_rr2_metal_fn,
            fusion_gen.quant_gen_rot_f32_bf16_rr4_metal_fn,
            fusion_gen.quant_gen_rot_f32_bf16_rr8_metal_fn,
            fusion_gen.quant_gen_rot_f32_f32_rr1_metal_fn,
            fusion_gen.quant_gen_rot_f32_f32_rr2_metal_fn,
            fusion_gen.quant_gen_rot_f32_f32_rr4_metal_fn,
            fusion_gen.quant_gen_rot_f32_f32_rr8_metal_fn,
        },
    }),
    .dims = validateQuantGen,
};

pub fn makeQuantGenFnConstants(rr: u32, k_dim: u32, h_val: u32, b_val: u32, fast_mode: u8) qs.Error!qs.FnConstants {
    var fc: qs.FnConstants = .none;
    try fc.putInt32(FC_Q_K, @intCast(k_dim));
    try fc.putInt32(FC_Q_H, @intCast(h_val));
    try fc.putInt32(FC_Q_B, @intCast(b_val));
    try fc.putUint32(FC_Q_INVB, invSqrtBits(h_val));
    if (rr == 8) {
        try fc.putInt32(FC_Q_FAST, @intCast(fast_mode));
    }
    return fc;
}

pub fn encodeQuantGeneralWithPso(
    enc: *qs.Encoder,
    pso: qs.Pipeline,
    spec: QuantGenSpec,
) common.DispatchError!common.DispatchResult {
    const facts: op_contract.Facts(QuantGenArg) = .init(.{
        .x = spec.x.facts(),
        .sgn = spec.sgn.facts(),
        .q = spec.q.facts(),
        .s = spec.s.facts(),
        .x_rot = if (spec.x_rot) |r| r.facts() else null,
    });
    const v = try op_contract.validate(&QUANT_GEN_CONTRACT, .metal, &facts, spec.meta);
    const row = &QUANT_GEN_TABLE[v.dims.row_idx];
    if (pso.kernel_id != op_contract.kernelId(row.bundle.fn_name_z)) return error.InvalidShape;
    if (pso.simd_width != SIMD_WIDTH or pso.max_tg_threads < graphs.QUANT_TG_THREADS) return error.OccupancyFloorFailed;

    const grid_x: u32 = switch (v.dims.fast_mode) {
        2 => common.ceilDiv(v.dims.m_rows, 4),
        1 => common.ceilDiv(v.dims.m_rows, 8),
        else => v.dims.m_rows,
    };
    const grid_y: u32 = if (v.dims.b_val > 0) common.ceilDiv(v.dims.nseg, 8) else 1;
    const grid: [3]u32 = .{ grid_x, grid_y, 1 };
    const tg: [3]u32 = .{ graphs.QUANT_TG_THREADS, 1, 1 };
    const p: pkg_e_graphs.QuantGenParams = .{ .m_rows = v.dims.m_rows };

    try enc.bindPipeline(v.ticket(), pso);
    if (v.dims.has_rot) {
        const root = pkg_e_graphs.graph_quant_gen_rot_bf16_bf16_rr1.single;
        try enc.setTensorReadOnly(spec.x, comptime common.bufSlot(root, "x"));
        try enc.setTensorReadOnly(spec.sgn, comptime common.bufSlot(root, "sgn"));
        try enc.setTensor(spec.q, comptime common.bufSlot(root, "q"));
        try enc.setTensor(spec.s, comptime common.bufSlot(root, "s"));
        try enc.setTensor(spec.x_rot.?, comptime common.bufSlot(root, "x_rot"));
        try enc.setValue(pkg_e_graphs.QuantGenParams, &p, comptime common.paramsSlot(root));
    } else {
        const root = pkg_e_graphs.graph_quant_gen_bf16_rr1.single;
        try enc.setTensorReadOnly(spec.x, comptime common.bufSlot(root, "x"));
        try enc.setTensorReadOnly(spec.sgn, comptime common.bufSlot(root, "sgn"));
        try enc.setTensor(spec.q, comptime common.bufSlot(root, "q"));
        try enc.setTensor(spec.s, comptime common.bufSlot(root, "s"));
        try enc.setValue(pkg_e_graphs.QuantGenParams, &p, comptime common.paramsSlot(root));
    }
    try enc.launchThreadgroups(v.ticket(), grid, tg);
    return .{
        .graph_name = common.graphNameFromBundle(row.bundle),
        .grid = grid,
        .tg = tg,
        .metrics = .{
            .max_total_threads_per_threadgroup = pso.max_tg_threads,
            .thread_execution_width = pso.simd_width,
            .static_tg_memory_bytes = pkg_e_graphs.QUANT_GEN_SMEM_BYTES,
        },
    };
}

pub fn encodeQuantGeneral(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: QuantGenSpec,
) common.DispatchError!common.DispatchResult {
    if (dev.vt.kind != .metal) return error.UnsupportedOperation;
    const facts: op_contract.Facts(QuantGenArg) = .init(.{
        .x = spec.x.facts(),
        .sgn = spec.sgn.facts(),
        .q = spec.q.facts(),
        .s = spec.s.facts(),
        .x_rot = if (spec.x_rot) |r| r.facts() else null,
    });
    const v = try op_contract.validate(&QUANT_GEN_CONTRACT, .metal, &facts, spec.meta);
    const row = &QUANT_GEN_TABLE[v.dims.row_idx];
    const fc = try makeQuantGenFnConstants(row.rr, v.dims.k_dim, v.dims.h_val, v.dims.b_val, v.dims.fast_mode);
    const src = row.bundle.msl_source orelse return error.UnsupportedOperation;
    const pso = try cache.getOrCompileStaticFc(dev, .msl, src, row.bundle.fn_name_z, row.bundle.math_mode, &fc);
    return encodeQuantGeneralWithPso(enc, pso, spec);
}

// ═════════════════════════════════════════════════════════════════════════════
// 4. General STEP 1 Rotate (`Hint8RotCore`, all 27 `{bf16,f16,f32}^2 x {64,128,256}`)
// ═════════════════════════════════════════════════════════════════════════════

pub const RotGenGraphRow = struct {
    x_dt: op_contract.DType,
    out_dt: op_contract.DType,
    h_blk: u32,
    bundle: qs.KernelBundle,
};

pub const ROT_GEN_TABLE = [_]RotGenGraphRow{
    // H=256 (3 existing generic bf16 + 6 Package E f16/f32)
    .{ .x_dt = .bfloat16, .out_dt = .bfloat16, .h_blk = 256, .bundle = makeBundle("quant_hint8_rot_generic_bf16") },
    .{ .x_dt = .bfloat16, .out_dt = .float16, .h_blk = 256, .bundle = makeBundle("quant_hint8_rot_generic_f16") },
    .{ .x_dt = .bfloat16, .out_dt = .float32, .h_blk = 256, .bundle = makeBundle("quant_hint8_rot_generic_f32") },
    .{ .x_dt = .float16, .out_dt = .bfloat16, .h_blk = 256, .bundle = makeBundle("quant_rot_f16_bf16_h256") },
    .{ .x_dt = .float16, .out_dt = .float16, .h_blk = 256, .bundle = makeBundle("quant_rot_f16_f16_h256") },
    .{ .x_dt = .float16, .out_dt = .float32, .h_blk = 256, .bundle = makeBundle("quant_rot_f16_f32_h256") },
    .{ .x_dt = .float32, .out_dt = .bfloat16, .h_blk = 256, .bundle = makeBundle("quant_rot_f32_bf16_h256") },
    .{ .x_dt = .float32, .out_dt = .float16, .h_blk = 256, .bundle = makeBundle("quant_rot_f32_f16_h256") },
    .{ .x_dt = .float32, .out_dt = .float32, .h_blk = 256, .bundle = makeBundle("quant_rot_f32_f32_h256") },
    // H=128
    .{ .x_dt = .bfloat16, .out_dt = .bfloat16, .h_blk = 128, .bundle = makeBundle("quant_rot_bf16_bf16_h128") },
    .{ .x_dt = .bfloat16, .out_dt = .float16, .h_blk = 128, .bundle = makeBundle("quant_rot_bf16_f16_h128") },
    .{ .x_dt = .bfloat16, .out_dt = .float32, .h_blk = 128, .bundle = makeBundle("quant_rot_bf16_f32_h128") },
    .{ .x_dt = .float16, .out_dt = .bfloat16, .h_blk = 128, .bundle = makeBundle("quant_rot_f16_bf16_h128") },
    .{ .x_dt = .float16, .out_dt = .float16, .h_blk = 128, .bundle = makeBundle("quant_rot_f16_f16_h128") },
    .{ .x_dt = .float16, .out_dt = .float32, .h_blk = 128, .bundle = makeBundle("quant_rot_f16_f32_h128") },
    .{ .x_dt = .float32, .out_dt = .bfloat16, .h_blk = 128, .bundle = makeBundle("quant_rot_f32_bf16_h128") },
    .{ .x_dt = .float32, .out_dt = .float16, .h_blk = 128, .bundle = makeBundle("quant_rot_f32_f16_h128") },
    .{ .x_dt = .float32, .out_dt = .float32, .h_blk = 128, .bundle = makeBundle("quant_rot_f32_f32_h128") },
    // H=64
    .{ .x_dt = .bfloat16, .out_dt = .bfloat16, .h_blk = 64, .bundle = makeBundle("quant_rot_bf16_bf16_h64") },
    .{ .x_dt = .bfloat16, .out_dt = .float16, .h_blk = 64, .bundle = makeBundle("quant_rot_bf16_f16_h64") },
    .{ .x_dt = .bfloat16, .out_dt = .float32, .h_blk = 64, .bundle = makeBundle("quant_rot_bf16_f32_h64") },
    .{ .x_dt = .float16, .out_dt = .bfloat16, .h_blk = 64, .bundle = makeBundle("quant_rot_f16_bf16_h64") },
    .{ .x_dt = .float16, .out_dt = .float16, .h_blk = 64, .bundle = makeBundle("quant_rot_f16_f16_h64") },
    .{ .x_dt = .float16, .out_dt = .float32, .h_blk = 64, .bundle = makeBundle("quant_rot_f16_f32_h64") },
    .{ .x_dt = .float32, .out_dt = .bfloat16, .h_blk = 64, .bundle = makeBundle("quant_rot_f32_bf16_h64") },
    .{ .x_dt = .float32, .out_dt = .float16, .h_blk = 64, .bundle = makeBundle("quant_rot_f32_f16_h64") },
    .{ .x_dt = .float32, .out_dt = .float32, .h_blk = 64, .bundle = makeBundle("quant_rot_f32_f32_h64") },
};

comptime {
    const ref_root = graphs.graph_quant_hint8_rot_generic_bf16.single;
    const sample_roots = [_]@import("quickgroup_fusion").tree.Root{
        graphs.graph_quant_hint8_rot_generic_f16.single,
        graphs.graph_quant_hint8_rot_generic_f32.single,
        pkg_e_graphs.graph_quant_rot_f16_bf16_h256.single,
        pkg_e_graphs.graph_quant_rot_f32_f32_h256.single,
        pkg_e_graphs.graph_quant_rot_bf16_bf16_h128.single,
        pkg_e_graphs.graph_quant_rot_f32_f32_h128.single,
        pkg_e_graphs.graph_quant_rot_bf16_bf16_h64.single,
        pkg_e_graphs.graph_quant_rot_f32_f32_h64.single,
    };
    for (sample_roots) |r| {
        if (common.bufSlot(ref_root, "x") != common.bufSlot(r, "x") or
            common.bufSlot(ref_root, "x_rot") != common.bufSlot(r, "x_rot") or
            common.paramsSlot(ref_root) != common.paramsSlot(r))
        {
            @compileError("ROT_GEN_TABLE slot layout mismatch");
        }
    }
}

pub fn selectRotGenRow(x_dt: op_contract.DType, out_dt: op_contract.DType, h_blk: u32) ?*const RotGenGraphRow {
    for (&ROT_GEN_TABLE) |*row| {
        if (row.x_dt == x_dt and row.out_dt == out_dt and row.h_blk == h_blk) return row;
    }
    return null;
}

pub const Hint8RotGeneralSpec = struct {
    x: qs.Tensor,
    x_rot: qs.Tensor,
    h_blk: u32,
};

pub const RotGenArg = enum(u8) { x, x_rot };
pub const RotGenDims = struct {
    m_rows: u32,
    k_dim: u32,
    h_blk: u32,
    nb: u32,
    row_idx: usize,
};

const FLOAT_DTYPES = op_contract.DTypeSet.fromSlice(&.{ .bfloat16, .float16, .float32 });

fn validateRotGen(
    facts: *const op_contract.Facts(RotGenArg),
    h_blk: u32,
) op_contract.Error!op_contract.Need(RotGenArg, RotGenDims) {
    if (h_blk != 64 and h_blk != 128 and h_blk != 256) return error.InvalidShape;
    const xf = facts.get(.x) orelse return error.InvalidShape;
    const xrf = facts.get(.x_rot) orelse return error.InvalidShape;

    const m = try op_contract.checkedPosDimU32(xf.shape[0]);
    const k = try op_contract.checkedPosDimU32(xf.shape[1]);
    if (k < h_blk or (k % h_blk) != 0 or k > 65536) return error.InvalidShape;
    if (xrf.shape[0] != xf.shape[0] or xrf.shape[1] != xf.shape[1]) return error.InvalidShape;

    // Widest accesses:
    // H == 256: x uint4/float4 (16B), x_rot vec2(bf16)=4B / half4=8B / float4=16B (require 16B matching hint8_rot.zig).
    // H in {64,128}: x scalar (dtype), x_rot vec<OT, 2> (out_dt.byteSize() * 2).
    const x_align: usize = if (h_blk == 256) 16 else xf.dtype.byteSize();
    const out_align: usize = if (h_blk == 256) 16 else xrf.dtype.byteSize() * 2;
    if (!op_contract.isByteOffsetAligned(xf, x_align)) return error.InvalidShape;
    if (!op_contract.isByteOffsetAligned(xrf, out_align)) return error.InvalidShape;

    const row = selectRotGenRow(xf.dtype, xrf.dtype, h_blk) orelse return error.InvalidDType;
    const row_idx: usize = (@intFromPtr(row) - @intFromPtr(&ROT_GEN_TABLE[0])) / @sizeOf(RotGenGraphRow);
    const elems = try op_contract.checkedMulU64(m, k);
    if (elems > std.math.maxInt(u32)) return error.InvalidShape;
    return .{
        .dims = .{ .m_rows = m, .k_dim = k, .h_blk = h_blk, .nb = k / h_blk, .row_idx = row_idx },
        .elems = .init(.{ .x = elems, .x_rot = elems }),
    };
}

pub const ROT_GEN_CONTRACT: op_contract.OpContract(RotGenArg, common.Route, u32, RotGenDims) = .{
    .args = .init(.{
        .x = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = FLOAT_DTYPES, .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .x_rot = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = FLOAT_DTYPES, .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
    }),
    .kernels = .init(.{
        .metal = &.{
            fusion_gen.quant_hint8_rot_generic_bf16_metal_fn,
            fusion_gen.quant_hint8_rot_generic_f16_metal_fn,
            fusion_gen.quant_hint8_rot_generic_f32_metal_fn,
            fusion_gen.quant_rot_f16_bf16_h256_metal_fn,
            fusion_gen.quant_rot_f16_f16_h256_metal_fn,
            fusion_gen.quant_rot_f16_f32_h256_metal_fn,
            fusion_gen.quant_rot_f32_bf16_h256_metal_fn,
            fusion_gen.quant_rot_f32_f16_h256_metal_fn,
            fusion_gen.quant_rot_f32_f32_h256_metal_fn,
            fusion_gen.quant_rot_bf16_bf16_h128_metal_fn,
            fusion_gen.quant_rot_bf16_f16_h128_metal_fn,
            fusion_gen.quant_rot_bf16_f32_h128_metal_fn,
            fusion_gen.quant_rot_f16_bf16_h128_metal_fn,
            fusion_gen.quant_rot_f16_f16_h128_metal_fn,
            fusion_gen.quant_rot_f16_f32_h128_metal_fn,
            fusion_gen.quant_rot_f32_bf16_h128_metal_fn,
            fusion_gen.quant_rot_f32_f16_h128_metal_fn,
            fusion_gen.quant_rot_f32_f32_h128_metal_fn,
            fusion_gen.quant_rot_bf16_bf16_h64_metal_fn,
            fusion_gen.quant_rot_bf16_f16_h64_metal_fn,
            fusion_gen.quant_rot_bf16_f32_h64_metal_fn,
            fusion_gen.quant_rot_f16_bf16_h64_metal_fn,
            fusion_gen.quant_rot_f16_f16_h64_metal_fn,
            fusion_gen.quant_rot_f16_f32_h64_metal_fn,
            fusion_gen.quant_rot_f32_bf16_h64_metal_fn,
            fusion_gen.quant_rot_f32_f16_h64_metal_fn,
            fusion_gen.quant_rot_f32_f32_h64_metal_fn,
        },
    }),
    .dims = validateRotGen,
};

pub fn encodeHint8RotGeneralWithPso(
    enc: *qs.Encoder,
    pso: qs.Pipeline,
    spec: Hint8RotGeneralSpec,
) common.DispatchError!common.DispatchResult {
    const facts: op_contract.Facts(RotGenArg) = .init(.{
        .x = spec.x.facts(),
        .x_rot = spec.x_rot.facts(),
    });
    const v = try op_contract.validate(&ROT_GEN_CONTRACT, .metal, &facts, spec.h_blk);
    const row = &ROT_GEN_TABLE[v.dims.row_idx];
    if (pso.kernel_id != op_contract.kernelId(row.bundle.fn_name_z)) return error.InvalidShape;
    if (pso.simd_width != SIMD_WIDTH or pso.max_tg_threads < graphs.ROT_TG_THREADS) return error.OccupancyFloorFailed;

    const root = graphs.graph_quant_hint8_rot_generic_bf16.single;
    const p: graphs.QuantRotGenericParams = .{ .m_rows = v.dims.m_rows, .k_dim = v.dims.k_dim };
    // Exact v1 grid (`src/w8a8/hint8_gemv.zig:523`): ceil(nb / 4) threadgroups in X, M in Y, TG=128.
    const grid: [3]u32 = .{ common.ceilDiv(v.dims.nb, graphs.ROT_NSG), v.dims.m_rows, 1 };
    const tg: [3]u32 = .{ graphs.ROT_TG_THREADS, 1, 1 };

    try enc.bindPipeline(v.ticket(), pso);
    try enc.setTensorReadOnly(spec.x, comptime common.bufSlot(root, "x"));
    try enc.setTensor(spec.x_rot, comptime common.bufSlot(root, "x_rot"));
    try enc.setValue(graphs.QuantRotGenericParams, &p, comptime common.paramsSlot(root));
    try enc.launchThreadgroups(v.ticket(), grid, tg);
    return .{
        .graph_name = common.graphNameFromBundle(row.bundle),
        .grid = grid,
        .tg = tg,
        .metrics = .{
            .max_total_threads_per_threadgroup = pso.max_tg_threads,
            .thread_execution_width = pso.simd_width,
            .static_tg_memory_bytes = 0,
        },
    };
}

pub fn encodeHint8RotGeneral(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: Hint8RotGeneralSpec,
) common.DispatchError!common.DispatchResult {
    if (dev.vt.kind != .metal) return error.UnsupportedOperation;
    const facts: op_contract.Facts(RotGenArg) = .init(.{
        .x = spec.x.facts(),
        .x_rot = spec.x_rot.facts(),
    });
    const v = try op_contract.validate(&ROT_GEN_CONTRACT, .metal, &facts, spec.h_blk);
    const row = &ROT_GEN_TABLE[v.dims.row_idx];
    const pso = try cache.getOrCompileBundle(dev, row.bundle);
    return encodeHint8RotGeneralWithPso(enc, pso, spec);
}

// ═════════════════════════════════════════════════════════════════════════════
// Host Contract Tests
// ═════════════════════════════════════════════════════════════════════════════

test "quant/pkg_e: SmallMRf contract rejects bad alignment and K" {
    const x = common.makeFakeFacts(&.{ 2, 512 }, .bfloat16, 1);
    const q = common.makeFakeFacts(&.{ 2, 512 }, .int8, 2);
    const s = common.makeFakeFacts(&.{2}, .float32, 3);
    const ok: op_contract.Facts(SmallMRfArg) = .init(.{ .x = x, .q = q, .s = s });
    const v = try op_contract.validate(&SMALLM_RF_CONTRACT, .metal, &ok, {});
    try std.testing.expectEqual(@as(u32, 2), v.dims.nsg_q);

    // Misaligned q (offset=4 violates 8B uint2 store)
    var q_bad = q;
    q_bad.byte_offset = 4;
    const bad_q: op_contract.Facts(SmallMRfArg) = .init(.{ .x = x, .q = q_bad, .s = s });
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&SMALLM_RF_CONTRACT, .metal, &bad_q, {}));

    // Misaligned x (offset=8 violates 16B uint4 load)
    var x_bad = x;
    x_bad.byte_offset = 8;
    const bad_x: op_contract.Facts(SmallMRfArg) = .init(.{ .x = x_bad, .q = q, .s = s });
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&SMALLM_RF_CONTRACT, .metal, &bad_x, {}));
}

test "quant/pkg_e: QuantGen contract validates RR=8 alignment and fast_mode" {
    const x = common.makeFakeFacts(&.{ 4, 512 }, .bfloat16, 1);
    const sgn = common.makeFakeFacts(&.{512}, .float32, 2);
    const q = common.makeFakeFacts(&.{ 4, 512 }, .int8, 3);
    const s_blk = common.makeFakeFacts(&.{ 2, 4 }, .float32, 4);
    const x_rot = common.makeFakeFacts(&.{ 4, 512 }, .bfloat16, 5);
    const ok: op_contract.Facts(QuantGenArg) = .init(.{ .x = x, .sgn = sgn, .q = q, .s = s_blk, .x_rot = x_rot });
    const v = try op_contract.validate(&QUANT_GEN_CONTRACT, .metal, &ok, .{ .h_val = 256, .b_val = 256, .fast_mode = 1 });
    try std.testing.expectEqual(@as(u32, 8), v.dims.rr);

    // fast_mode != 0 with B != 256 must fail
    try std.testing.expectError(
        error.InvalidShape,
        op_contract.validate(&QUANT_GEN_CONTRACT, .metal, &ok, .{ .h_val = 256, .b_val = 128, .fast_mode = 1 }),
    );
    // Misaligned sgn (offset=8 violates 16B float4 load at RR=8)
    var sgn_bad = sgn;
    sgn_bad.byte_offset = 8;
    const bad_sgn: op_contract.Facts(QuantGenArg) = .init(.{ .x = x, .sgn = sgn_bad, .q = q, .s = s_blk, .x_rot = x_rot });
    try std.testing.expectError(
        error.InvalidShape,
        op_contract.validate(&QUANT_GEN_CONTRACT, .metal, &bad_sgn, .{ .h_val = 256, .b_val = 256 }),
    );
    // Misaligned x_rot (offset=8 violates 16B uint4 store at RR=8)
    var rot_bad = x_rot;
    rot_bad.byte_offset = 8;
    const bad_rot: op_contract.Facts(QuantGenArg) = .init(.{ .x = x, .sgn = sgn, .q = q, .s = s_blk, .x_rot = rot_bad });
    try std.testing.expectError(
        error.InvalidShape,
        op_contract.validate(&QUANT_GEN_CONTRACT, .metal, &bad_rot, .{ .h_val = 256, .b_val = 256 }),
    );
}

test "quant/pkg_e: RotGen table covers all 27 (x, out, H) combinations and checks vec2 alignment" {
    try std.testing.expectEqual(@as(usize, 27), ROT_GEN_TABLE.len);
    const x = common.makeFakeFacts(&.{ 2, 128 }, .float16, 1);
    const xr = common.makeFakeFacts(&.{ 2, 128 }, .float32, 2);
    const ok: op_contract.Facts(RotGenArg) = .init(.{ .x = x, .x_rot = xr });
    const v = try op_contract.validate(&ROT_GEN_CONTRACT, .metal, &ok, 64);
    try std.testing.expectEqual(@as(u32, 2), v.dims.nb);

    // f32 vec2 store requires 8-byte alignment at H=64
    var xr_bad = xr;
    xr_bad.byte_offset = 4;
    const bad: op_contract.Facts(RotGenArg) = .init(.{ .x = x, .x_rot = xr_bad });
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&ROT_GEN_CONTRACT, .metal, &bad, 64));
}
