// SPDX-License-Identifier: Apache-2.0
//! CBC-validated typed runtime dispatchers for `MoeDetI32FinalizeCore` (`DET_I32=2` Q31.22
//! deterministic unbounded MoE Stage-2 finalizer: plain & fused shared-expert sigmoid-gate add).

const std = @import("std");
const qs = @import("quicksilver");
const fusion = @import("quickgroup_fusion");
const fusion_gen = @import("turbonax_fusion_generated");
const graphs = @import("generic_graphs.zig");

const op_contract = qs.op_contract;

pub const MoeDetI32FinalizeParams = graphs.MoeDetI32FinalizeParams;
pub const DET5_LOG_CAP: u32 = 262144;
pub const DET5_HT_SIZE: u32 = 524288;
pub const DET5_BLOOM_WORDS: u32 = 4096;

pub const DispatchResult = struct {
    grid: [3]u32,
    tg: [3]u32,
    max_tg_threads: u32,
};

pub const DispatchError = qs.Error || op_contract.Error || error{
    OccupancyFloorViolated,
};

pub const Route = enum(u8) { metal };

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

// ── 1. Plain `DET_I32=2` Finalizer ──────────────────────────────────────────

pub const PlainFinalizeSpec = struct {
    y_acc: qs.Tensor, // [M, K] int32
    y_hi: qs.Tensor, // [M, K] int32
    y_ovf: qs.Tensor, // [1] uint32
    y_row_ovf: qs.Tensor, // [ceilDiv(M, 32)] uint32
    y_out: qs.Tensor, // [M, K] bf16
};

const PlainArg = enum(u8) { y_acc, y_hi, y_ovf, y_row_ovf, y_out };
const Dims = struct { m_rows: u32, k_out: u32 };

fn validatePlainDims(facts: *const op_contract.Facts(PlainArg), _: void) op_contract.Error!op_contract.Need(PlainArg, Dims) {
    const af = facts.get(.y_acc) orelse return error.InvalidShape;
    const hf = facts.get(.y_hi) orelse return error.InvalidShape;
    const of = facts.get(.y_ovf) orelse return error.InvalidShape;
    const rf = facts.get(.y_row_ovf) orelse return error.InvalidShape;
    const yf = facts.get(.y_out) orelse return error.InvalidShape;

    const m_rows = try op_contract.checkedPosDimU32(af.shape[0]);
    const k_out = try op_contract.checkedPosDimU32(af.shape[1]);
    if ((k_out % 8) != 0) return error.InvalidShape;
    if (hf.shape[0] != m_rows or hf.shape[1] != k_out) return error.InvalidShape;
    if (yf.shape[0] != m_rows or yf.shape[1] != k_out) return error.InvalidShape;
    if (of.shape[0] != 1) return error.InvalidShape;
    const row_words: u32 = (m_rows + 31) / 32;
    if (rf.shape[0] < row_words) return error.InvalidShape;

    const mk = try op_contract.checkedMulU64(m_rows, k_out);
    return .{
        .dims = .{ .m_rows = m_rows, .k_out = k_out },
        .elems = .init(.{
            .y_acc = mk,
            .y_hi = mk,
            .y_ovf = 1,
            .y_row_ovf = row_words,
            .y_out = mk,
        }),
    };
}

const PLAIN_CONTRACT: op_contract.OpContract(PlainArg, Route, void, Dims) = .{
    .args = .init(.{
        .y_acc = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.int32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .y_hi = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.int32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .y_ovf = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(1), .dtypes = op_contract.DTypeSet.only(.uint32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .y_row_ovf = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(1), .dtypes = op_contract.DTypeSet.only(.uint32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .at_least, .in_place_with = null },
        .y_out = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
    }),
    .kernels = .init(.{ .metal = &.{fusion_gen.nax_int8_moe_det_i32_finalize_bf16_metal_fn} }),
    .dims = validatePlainDims,
};

pub fn encodeDetI32FinalizePlain(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: PlainFinalizeSpec,
) DispatchError!DispatchResult {
    const facts: op_contract.Facts(PlainArg) = .init(.{
        .y_acc = spec.y_acc.facts(),
        .y_hi = spec.y_hi.facts(),
        .y_ovf = spec.y_ovf.facts(),
        .y_row_ovf = spec.y_row_ovf.facts(),
        .y_out = spec.y_out.facts(),
    });
    const v = try op_contract.validate(&PLAIN_CONTRACT, .metal, &facts, {});
    const pso = try cache.getOrCompileBundle(dev, .{
        .fn_name_z = fusion_gen.nax_int8_moe_det_i32_finalize_bf16_metal_fn,
        .msl_source = fusion_gen.nax_int8_moe_det_i32_finalize_bf16_metal_msl,
        .math_mode = fusion_gen.nax_int8_moe_det_i32_finalize_bf16_metal_math_mode,
    });
    if (pso.max_tg_threads < 32) return error.OccupancyFloorViolated;

    const root = graphs.graph_nax_int8_moe_det_i32_finalize_bf16.single;
    const p: MoeDetI32FinalizeParams = .{ .m_rows = v.dims.m_rows, .k_out = v.dims.k_out };
    const n_vec8: u32 = v.dims.k_out / 8;
    const grid = [3]u32{ (n_vec8 + 31) / 32, v.dims.m_rows, 1 };
    const tg = [3]u32{ 32, 1, 1 };
    try enc.bindPipeline(v.ticket(), pso);
    try enc.setTensorReadOnly(spec.y_acc, comptime bufSlot(root, "y_acc"));
    try enc.setTensorReadOnly(spec.y_hi, comptime bufSlot(root, "y_hi"));
    try enc.setTensorReadOnly(spec.y_ovf, comptime bufSlot(root, "y_ovf"));
    try enc.setTensorReadOnly(spec.y_row_ovf, comptime bufSlot(root, "y_row_ovf"));
    try enc.setTensor(spec.y_out, comptime bufSlot(root, "y_out"));
    try enc.setValue(MoeDetI32FinalizeParams, &p, comptime paramsSlot(root));
    try enc.launchThreadgroups(v.ticket(), grid, tg);
    return .{ .grid = grid, .tg = tg, .max_tg_threads = pso.max_tg_threads };
}

// ── 2. Shared-Expert Sigmoid-Gated `DET_I32=2` Finalizer ────────────────────

pub const SharedFinalizeSpec = struct {
    y_acc: qs.Tensor, // [M, K] int32
    y_hi: qs.Tensor, // [M, K] int32
    y_ovf: qs.Tensor, // [1] uint32
    y_row_ovf: qs.Tensor, // [ceilDiv(M, 32)] uint32
    shared: qs.Tensor, // [M, K] bf16
    gate: qs.Tensor, // [M] bf16
    y_out: qs.Tensor, // [M, K] bf16
};

const SharedArg = enum(u8) { y_acc, y_hi, y_ovf, y_row_ovf, shared, gate, y_out };

fn validateSharedDims(facts: *const op_contract.Facts(SharedArg), _: void) op_contract.Error!op_contract.Need(SharedArg, Dims) {
    const af = facts.get(.y_acc) orelse return error.InvalidShape;
    const hf = facts.get(.y_hi) orelse return error.InvalidShape;
    const of = facts.get(.y_ovf) orelse return error.InvalidShape;
    const rf = facts.get(.y_row_ovf) orelse return error.InvalidShape;
    const sf = facts.get(.shared) orelse return error.InvalidShape;
    const gf = facts.get(.gate) orelse return error.InvalidShape;
    const yf = facts.get(.y_out) orelse return error.InvalidShape;

    const m_rows = try op_contract.checkedPosDimU32(af.shape[0]);
    const k_out = try op_contract.checkedPosDimU32(af.shape[1]);
    if ((k_out % 8) != 0) return error.InvalidShape;
    if (hf.shape[0] != m_rows or hf.shape[1] != k_out) return error.InvalidShape;
    if (sf.shape[0] != m_rows or sf.shape[1] != k_out) return error.InvalidShape;
    if (yf.shape[0] != m_rows or yf.shape[1] != k_out) return error.InvalidShape;
    if (gf.shape[0] != m_rows) return error.InvalidShape;
    if (of.shape[0] != 1) return error.InvalidShape;
    const row_words: u32 = (m_rows + 31) / 32;
    if (rf.shape[0] < row_words) return error.InvalidShape;

    const mk = try op_contract.checkedMulU64(m_rows, k_out);
    return .{
        .dims = .{ .m_rows = m_rows, .k_out = k_out },
        .elems = .init(.{
            .y_acc = mk,
            .y_hi = mk,
            .y_ovf = 1,
            .y_row_ovf = row_words,
            .shared = mk,
            .gate = m_rows,
            .y_out = mk,
        }),
    };
}

const SHARED_CONTRACT: op_contract.OpContract(SharedArg, Route, void, Dims) = .{
    .args = .init(.{
        .y_acc = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.int32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .y_hi = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.int32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .y_ovf = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(1), .dtypes = op_contract.DTypeSet.only(.uint32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .y_row_ovf = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(1), .dtypes = op_contract.DTypeSet.only(.uint32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .at_least, .in_place_with = null },
        .shared = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .gate = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(1), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .y_out = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
    }),
    .kernels = .init(.{ .metal = &.{fusion_gen.nax_int8_moe_det_i32_finalize_shared_bf16_metal_fn} }),
    .dims = validateSharedDims,
};

pub fn encodeDetI32FinalizeShared(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: SharedFinalizeSpec,
) DispatchError!DispatchResult {
    const facts: op_contract.Facts(SharedArg) = .init(.{
        .y_acc = spec.y_acc.facts(),
        .y_hi = spec.y_hi.facts(),
        .y_ovf = spec.y_ovf.facts(),
        .y_row_ovf = spec.y_row_ovf.facts(),
        .shared = spec.shared.facts(),
        .gate = spec.gate.facts(),
        .y_out = spec.y_out.facts(),
    });
    const v = try op_contract.validate(&SHARED_CONTRACT, .metal, &facts, {});
    const pso = try cache.getOrCompileBundle(dev, .{
        .fn_name_z = fusion_gen.nax_int8_moe_det_i32_finalize_shared_bf16_metal_fn,
        .msl_source = fusion_gen.nax_int8_moe_det_i32_finalize_shared_bf16_metal_msl,
        .math_mode = fusion_gen.nax_int8_moe_det_i32_finalize_shared_bf16_metal_math_mode,
    });
    if (pso.max_tg_threads < 32) return error.OccupancyFloorViolated;

    const root = graphs.graph_nax_int8_moe_det_i32_finalize_shared_bf16.single;
    const p: MoeDetI32FinalizeParams = .{ .m_rows = v.dims.m_rows, .k_out = v.dims.k_out };
    const n_vec8: u32 = v.dims.k_out / 8;
    const grid = [3]u32{ (n_vec8 + 31) / 32, v.dims.m_rows, 1 };
    const tg = [3]u32{ 32, 1, 1 };
    try enc.bindPipeline(v.ticket(), pso);
    try enc.setTensorReadOnly(spec.y_acc, comptime bufSlot(root, "y_acc"));
    try enc.setTensorReadOnly(spec.y_hi, comptime bufSlot(root, "y_hi"));
    try enc.setTensorReadOnly(spec.y_ovf, comptime bufSlot(root, "y_ovf"));
    try enc.setTensorReadOnly(spec.y_row_ovf, comptime bufSlot(root, "y_row_ovf"));
    try enc.setTensorReadOnly(spec.shared, comptime bufSlot(root, "shared"));
    try enc.setTensorReadOnly(spec.gate, comptime bufSlot(root, "gate"));
    try enc.setTensor(spec.y_out, comptime bufSlot(root, "y_out"));
    try enc.setValue(MoeDetI32FinalizeParams, &p, comptime paramsSlot(root));
    try enc.launchThreadgroups(v.ticket(), grid, tg);
    return .{ .grid = grid, .tg = tg, .max_tg_threads = pso.max_tg_threads };
}

// ── 3. Served `DET_I32=5` Hash Table Builder (`FUSED_MOE_MODE == 46`) ───────


comptime {
    op_contract.assertValidDecl(&PLAIN_CONTRACT);
    op_contract.assertValidDecl(&SHARED_CONTRACT);
}

test "turbonax-nax-int8 moe_det_i32_dispatch: parameter size" {
    try std.testing.expectEqual(@as(usize, 8), @sizeOf(MoeDetI32FinalizeParams));
}
