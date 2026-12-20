// SPDX-License-Identifier: Apache-2.0
//! Fast 8-bit DeepSeek-V4.1 typed runtime dispatch (`turbonax-ds41/int8`):
//! - `encodeInt8H256RfQuant`: SplitMix64 sign + FWHT-256 + row-wise symmetric INT8 (HINT8-RF) quantizer
//! - `encodeInt8MlaIndexQuant`: symmetric per-row INT8 MLA / DSA index quantizer
//!
//! All dispatches are CBC `op_contract` validated with zero defaults and zero hidden GPU allocations.

const std = @import("std");
const qs = @import("quicksilver");
const fusion = @import("quickgroup_fusion");
const fusion_gen = @import("turbonax_fusion_generated");
const graphs = @import("graphs.zig");
const shared = @import("shared.zig");

const op_contract = qs.op_contract;
pub const DispatchError = shared.DispatchError;
pub const DispatchResult = shared.DispatchResult;
pub const Route = shared.Route;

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

// ── 1. H256 / HINT8-RF Row-Scale Activation Quantizer ────────────────────────

pub const Int8H256RfQuantSpec = struct {
    x_in: qs.Tensor,
    q_out: qs.Tensor,
    s_out: qs.Tensor,
    floor_s: f32,
};

pub const RowQuantArg = enum(u8) { x_in, q_out, s_out };
const RowQuantDims = struct { rows: u32, cols: u32 };

fn validateH256RfDims(facts: *const op_contract.Facts(RowQuantArg), floor_s: f32) op_contract.Error!op_contract.Need(RowQuantArg, RowQuantDims) {
    if (!std.math.isFinite(floor_s) or floor_s <= 0.0) return error.InvalidShape;
    const xf = facts.get(.x_in) orelse return error.InvalidShape;
    const qf = facts.get(.q_out) orelse return error.InvalidShape;
    const sf = facts.get(.s_out) orelse return error.InvalidShape;

    const m = try op_contract.checkedPosDimU32(xf.shape[0]);
    const k = try op_contract.checkedPosDimU32(xf.shape[1]);
    if ((k % 256) != 0) return error.InvalidShape;
    if (qf.shape[0] != xf.shape[0] or qf.shape[1] != xf.shape[1]) return error.InvalidShape;
    if (sf.shape[0] != xf.shape[0]) return error.InvalidShape;

    const mk = try op_contract.checkedMulU64(m, k);
    return .{
        .dims = .{ .rows = m, .cols = k },
        .elems = .init(.{
            .x_in = mk,
            .q_out = mk,
            .s_out = m,
        }),
    };
}

const ROW_QUANT_ARGS: std.enums.EnumArray(RowQuantArg, op_contract.ArgContract(Route)) = .init(.{
    .x_in = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
    .q_out = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.int8), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
    .s_out = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.exact(1), .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
});

const H256_RF_CONTRACT: op_contract.OpContract(RowQuantArg, Route, f32, RowQuantDims) = .{
    .args = ROW_QUANT_ARGS,
    .kernels = .init(.{ .metal = &.{fusion_gen.ds41_int8_h256_rf_quant_metal_fn} }),
    .dims = validateH256RfDims,
};

pub fn encodeInt8H256RfQuant(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: Int8H256RfQuantSpec,
) DispatchError!DispatchResult {
    const root = graphs.graph_ds41_int8_h256_rf_quant.single;
    const facts: op_contract.Facts(RowQuantArg) = .init(.{
        .x_in = spec.x_in.facts(),
        .q_out = spec.q_out.facts(),
        .s_out = spec.s_out.facts(),
    });
    const v = try op_contract.validate(&H256_RF_CONTRACT, .metal, &facts, spec.floor_s);
    const bundle: qs.KernelBundle = .{
        .fn_name_z = fusion_gen.ds41_int8_h256_rf_quant_metal_fn,
        .msl_source = fusion_gen.ds41_int8_h256_rf_quant_metal_msl,
        .math_mode = fusion_gen.ds41_int8_h256_rf_quant_metal_math_mode,
    };
    const compiled = try shared.compileAndValidate(dev, cache, bundle, 256);
    const p: graphs.Int8H256RfParams = .{
        .m_rows = v.dims.rows,
        .k_dim = v.dims.cols,
        .floor_s = spec.floor_s,
    };
    const grid: [3]u32 = .{ v.dims.rows, 1, 1 };
    const tg: [3]u32 = .{ 256, 1, 1 };

    try enc.bindPipeline(v.ticket(), compiled.pso);
    try enc.setTensorReadOnly(spec.x_in, comptime bufSlot(root, "x_in"));
    try enc.setTensor(spec.s_out, comptime bufSlot(root, "s_out"));
    try enc.setTensor(spec.q_out, comptime bufSlot(root, "q_out"));
    try enc.setValue(graphs.Int8H256RfParams, &p, comptime paramsSlot(root));
    try enc.launchThreadgroups(v.ticket(), grid, tg);
    return .{ .grid = grid, .tg = tg, .metrics = compiled.metrics };
}

// ── 2. MLA / DSA Q8 Index Per-Row Quantizer ──────────────────────────────────

pub const Int8MlaIndexQuantSpec = struct {
    x_in: qs.Tensor,
    q_out: qs.Tensor,
    s_out: qs.Tensor,
    floor_s: f32,
};

fn validateMlaIndexQuantDims(facts: *const op_contract.Facts(RowQuantArg), floor_s: f32) op_contract.Error!op_contract.Need(RowQuantArg, RowQuantDims) {
    if (!std.math.isFinite(floor_s) or floor_s <= 0.0) return error.InvalidShape;
    const xf = facts.get(.x_in) orelse return error.InvalidShape;
    const qf = facts.get(.q_out) orelse return error.InvalidShape;
    const sf = facts.get(.s_out) orelse return error.InvalidShape;

    const n_rows = try op_contract.checkedPosDimU32(xf.shape[0]);
    const d_dim = try op_contract.checkedPosDimU32(xf.shape[1]);
    if ((d_dim % 32) != 0) return error.InvalidShape;
    if (qf.shape[0] != xf.shape[0] or qf.shape[1] != xf.shape[1]) return error.InvalidShape;
    if (sf.shape[0] != xf.shape[0]) return error.InvalidShape;

    const total = try op_contract.checkedMulU64(n_rows, d_dim);
    return .{
        .dims = .{ .rows = n_rows, .cols = d_dim },
        .elems = .init(.{
            .x_in = total,
            .q_out = total,
            .s_out = n_rows,
        }),
    };
}

const MLA_INDEX_QUANT_CONTRACT: op_contract.OpContract(RowQuantArg, Route, f32, RowQuantDims) = .{
    .args = ROW_QUANT_ARGS,
    .kernels = .init(.{ .metal = &.{fusion_gen.ds41_int8_mla_index_quant_metal_fn} }),
    .dims = validateMlaIndexQuantDims,
};

pub fn encodeInt8MlaIndexQuant(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: Int8MlaIndexQuantSpec,
) DispatchError!DispatchResult {
    const root = graphs.graph_ds41_int8_mla_index_quant.single;
    const facts: op_contract.Facts(RowQuantArg) = .init(.{
        .x_in = spec.x_in.facts(),
        .q_out = spec.q_out.facts(),
        .s_out = spec.s_out.facts(),
    });
    const v = try op_contract.validate(&MLA_INDEX_QUANT_CONTRACT, .metal, &facts, spec.floor_s);
    const bundle: qs.KernelBundle = .{
        .fn_name_z = fusion_gen.ds41_int8_mla_index_quant_metal_fn,
        .msl_source = fusion_gen.ds41_int8_mla_index_quant_metal_msl,
        .math_mode = fusion_gen.ds41_int8_mla_index_quant_metal_math_mode,
    };
    const compiled = try shared.compileAndValidate(dev, cache, bundle, 128);
    const p: graphs.Int8MlaIndexQuantParams = .{
        .n_rows = v.dims.rows,
        .d_dim = v.dims.cols,
        .floor_s = spec.floor_s,
    };
    const grid: [3]u32 = .{ ceilDiv(v.dims.rows, 4), 1, 1 };
    const tg: [3]u32 = .{ 128, 1, 1 };

    try enc.bindPipeline(v.ticket(), compiled.pso);
    try enc.setTensorReadOnly(spec.x_in, comptime bufSlot(root, "x_in"));
    try enc.setTensor(spec.s_out, comptime bufSlot(root, "s_out"));
    try enc.setTensor(spec.q_out, comptime bufSlot(root, "q_out"));
    try enc.setValue(graphs.Int8MlaIndexQuantParams, &p, comptime paramsSlot(root));
    try enc.launchThreadgroups(v.ticket(), grid, tg);
    return .{ .grid = grid, .tg = tg, .metrics = compiled.metrics };
}

test "ds41/int8: comptime ABI slots" {
    try std.testing.expectEqual(@as(u32, 3), comptime paramsSlot(graphs.graph_ds41_int8_h256_rf_quant.single));
    try std.testing.expectEqual(@as(u32, 3), comptime paramsSlot(graphs.graph_ds41_int8_mla_index_quant.single));
}
