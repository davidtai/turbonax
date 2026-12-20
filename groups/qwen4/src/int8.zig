// SPDX-License-Identifier: Apache-2.0
//! Fast 8-bit Qwen4 typed runtime dispatch (`turbonax-qwen4/int8`):
//! - `encodeH256RotQuant`: fused SplitMix64 sign + FWHT-256 + symmetric INT8 B256F quantizer
//! - `encodeAttnGateRotQuant`: fused SDPA gate*mul + SplitMix64 sign + FWHT-256 + INT8 B256F quantizer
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

// ── 1. H256 Rotation + Symmetric INT8 B256F Activation Quantizer ─────────────

pub const H256RotQuantSpec = struct {
    x_in: qs.Tensor,
    q_out: qs.Tensor,
    s_out: qs.Tensor,
    floor_s: f32,
};

pub const H256Arg = enum(u8) { x_in, q_out, s_out };
const H256Dims = struct { m: u32, k: u32, nb: u32 };

fn validateH256Dims(facts: *const op_contract.Facts(H256Arg), floor_s: f32) op_contract.Error!op_contract.Need(H256Arg, H256Dims) {
    if (!std.math.isFinite(floor_s) or floor_s <= 0.0) return error.InvalidShape;
    const xf = facts.get(.x_in) orelse return error.InvalidShape;
    const qf = facts.get(.q_out) orelse return error.InvalidShape;
    const sf = facts.get(.s_out) orelse return error.InvalidShape;

    const m = try op_contract.checkedPosDimU32(xf.shape[0]);
    const k = try op_contract.checkedPosDimU32(xf.shape[1]);
    if ((k % 256) != 0) return error.InvalidShape;
    const nb = k / 256;

    const sf0 = try op_contract.checkedPosDimU32(sf.shape[0]);
    if (qf.shape[0] != xf.shape[0] or qf.shape[1] != xf.shape[1]) return error.InvalidShape;
    if (sf0 != nb or sf.shape[1] != xf.shape[0]) return error.InvalidShape;

    const mk = try op_contract.checkedMulU64(m, k);
    const nbm = try op_contract.checkedMulU64(nb, m);
    return .{
        .dims = .{ .m = m, .k = k, .nb = nb },
        .elems = .init(.{
            .x_in = mk,
            .q_out = mk,
            .s_out = nbm,
        }),
    };
}

const H256_CONTRACT: op_contract.OpContract(H256Arg, Route, f32, H256Dims) = .{
    .args = .init(.{
        .x_in = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .q_out = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.int8), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .s_out = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
    }),
    .kernels = .init(.{ .metal = &.{fusion_gen.qwen4_int8_h256_rot_quant_metal_fn} }),
    .dims = validateH256Dims,
};

pub fn encodeH256RotQuant(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: H256RotQuantSpec,
) DispatchError!DispatchResult {
    const root = graphs.graph_qwen4_int8_h256_rot_quant.single;
    const facts: op_contract.Facts(H256Arg) = .init(.{
        .x_in = spec.x_in.facts(),
        .q_out = spec.q_out.facts(),
        .s_out = spec.s_out.facts(),
    });
    const v = try op_contract.validate(&H256_CONTRACT, .metal, &facts, spec.floor_s);
    const bundle: qs.KernelBundle = .{
        .fn_name_z = fusion_gen.qwen4_int8_h256_rot_quant_metal_fn,
        .msl_source = fusion_gen.qwen4_int8_h256_rot_quant_metal_msl,
        .math_mode = fusion_gen.qwen4_int8_h256_rot_quant_metal_math_mode,
    };
    const compiled = try shared.compileAndValidate(dev, cache, bundle, 128);
    const p: graphs.H256RotQuantParams = .{
        .m_rows = v.dims.m,
        .k_dim = v.dims.k,
        .floor_s = spec.floor_s,
    };
    const grid: [3]u32 = .{ v.dims.nb, ceilDiv(v.dims.m, 4), 1 };
    const tg: [3]u32 = .{ 128, 1, 1 };

    try enc.bindPipeline(v.ticket(), compiled.pso);
    try enc.setTensorReadOnly(spec.x_in, comptime bufSlot(root, "x_in"));
    try enc.setTensor(spec.s_out, comptime bufSlot(root, "s_out"));
    try enc.setTensor(spec.q_out, comptime bufSlot(root, "q_out"));
    try enc.setValue(graphs.H256RotQuantParams, &p, comptime paramsSlot(root));
    try enc.launchThreadgroups(v.ticket(), grid, tg);
    return .{ .grid = grid, .tg = tg, .metrics = compiled.metrics };
}

// ── 2. Fused Attention Gate*Mul + H256 Rotation + INT8 B256F Quantizer ───────

pub const AttnGateRotQuantSpec = struct {
    attn_out: qs.Tensor,
    gate_in: qs.Tensor,
    q_out: qs.Tensor,
    s_out: qs.Tensor,
    floor_s: f32,
};

pub const AttnGateArg = enum(u8) { attn_out, gate_in, q_out, s_out };
const AttnGateDims = struct { h: u32, m: u32 };

fn validateAttnGateDims(facts: *const op_contract.Facts(AttnGateArg), floor_s: f32) op_contract.Error!op_contract.Need(AttnGateArg, AttnGateDims) {
    if (!std.math.isFinite(floor_s) or floor_s <= 0.0) return error.InvalidShape;
    const af = facts.get(.attn_out) orelse return error.InvalidShape;
    const gf = facts.get(.gate_in) orelse return error.InvalidShape;
    const qf = facts.get(.q_out) orelse return error.InvalidShape;
    const sf = facts.get(.s_out) orelse return error.InvalidShape;

    const h = try op_contract.checkedPosDimU32(af.shape[0]);
    const m = try op_contract.checkedPosDimU32(af.shape[1]);
    const hd = try op_contract.checkedPosDimU32(af.shape[2]);
    if (hd != 256) return error.InvalidShape;

    const k_tot = try op_contract.checkedMulU64(h, 256);
    const gf1 = try op_contract.checkedPosDimU32(gf.shape[1]);
    const qf1 = try op_contract.checkedPosDimU32(qf.shape[1]);
    if (gf.shape[0] != af.shape[1] or @as(u64, gf1) != k_tot) return error.InvalidShape;
    if (qf.shape[0] != af.shape[1] or @as(u64, qf1) != k_tot) return error.InvalidShape;
    if (sf.shape[0] != af.shape[0] or sf.shape[1] != af.shape[1]) return error.InvalidShape;

    const total = try op_contract.checkedMulU64(m, k_tot);
    const hm = try op_contract.checkedMulU64(h, m);
    return .{
        .dims = .{ .h = h, .m = m },
        .elems = .init(.{
            .attn_out = total,
            .gate_in = total,
            .q_out = total,
            .s_out = hm,
        }),
    };
}

const ATTN_GATE_CONTRACT: op_contract.OpContract(AttnGateArg, Route, f32, AttnGateDims) = .{
    .args = .init(.{
        .attn_out = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(3), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .gate_in = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .q_out = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.int8), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .s_out = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
    }),
    .kernels = .init(.{ .metal = &.{fusion_gen.qwen4_int8_attn_gate_rot_quant_metal_fn} }),
    .dims = validateAttnGateDims,
};

pub fn encodeAttnGateRotQuant(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: AttnGateRotQuantSpec,
) DispatchError!DispatchResult {
    const root = graphs.graph_qwen4_int8_attn_gate_rot_quant.single;
    const facts: op_contract.Facts(AttnGateArg) = .init(.{
        .attn_out = spec.attn_out.facts(),
        .gate_in = spec.gate_in.facts(),
        .q_out = spec.q_out.facts(),
        .s_out = spec.s_out.facts(),
    });
    const v = try op_contract.validate(&ATTN_GATE_CONTRACT, .metal, &facts, spec.floor_s);
    const bundle: qs.KernelBundle = .{
        .fn_name_z = fusion_gen.qwen4_int8_attn_gate_rot_quant_metal_fn,
        .msl_source = fusion_gen.qwen4_int8_attn_gate_rot_quant_metal_msl,
        .math_mode = fusion_gen.qwen4_int8_attn_gate_rot_quant_metal_math_mode,
    };
    const compiled = try shared.compileAndValidate(dev, cache, bundle, 128);
    const p: graphs.AttnGateRotQuantParams = .{
        .h_cnt = v.dims.h,
        .m_rows = v.dims.m,
        .floor_s = spec.floor_s,
    };
    const grid: [3]u32 = .{ v.dims.h, ceilDiv(v.dims.m, 4), 1 };
    const tg: [3]u32 = .{ 128, 1, 1 };

    try enc.bindPipeline(v.ticket(), compiled.pso);
    try enc.setTensorReadOnly(spec.gate_in, comptime bufSlot(root, "gate_in"));
    try enc.setTensorReadOnly(spec.attn_out, comptime bufSlot(root, "attn_out"));
    try enc.setTensor(spec.s_out, comptime bufSlot(root, "s_out"));
    try enc.setTensor(spec.q_out, comptime bufSlot(root, "q_out"));
    try enc.setValue(graphs.AttnGateRotQuantParams, &p, comptime paramsSlot(root));
    try enc.launchThreadgroups(v.ticket(), grid, tg);
    return .{ .grid = grid, .tg = tg, .metrics = compiled.metrics };
}

test "qwen4/int8: comptime ABI slots" {
    try std.testing.expectEqual(@as(u32, 3), comptime paramsSlot(graphs.graph_qwen4_int8_h256_rot_quant.single));
    try std.testing.expectEqual(@as(u32, 4), comptime paramsSlot(graphs.graph_qwen4_int8_attn_gate_rot_quant.single));
}
