// SPDX-License-Identifier: Apache-2.0
//! BF16 Qwen4 typed runtime dispatch (`turbonax-qwen4/bf16`):
//! - `encodeBf16RmsNormResidual`: fused Residual-Add + RMSNorm + BF16 store
//! - `encodeBf16GdnNormGate`: per-head RMSNorm * norm_w * sigmoid(z) BF16 epilogue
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

// ── 1. Fused BF16 Residual-Add + RMSNorm ─────────────────────────────────────

pub const Bf16RmsNormResidualSpec = struct {
    x_in: qs.Tensor,
    residual_in: qs.Tensor,
    norm_w: qs.Tensor,
    res_out: qs.Tensor,
    norm_out: qs.Tensor,
    eps: f32,
};

pub const RmsArg = enum(u8) { x_in, residual_in, norm_w, res_out, norm_out };
const RmsDims = struct { m: u32, d: u32 };

fn validateRmsDims(facts: *const op_contract.Facts(RmsArg), eps: f32) op_contract.Error!op_contract.Need(RmsArg, RmsDims) {
    if (!std.math.isFinite(eps) or eps <= 0.0) return error.InvalidShape;
    const xf = facts.get(.x_in) orelse return error.InvalidShape;
    const rf = facts.get(.residual_in) orelse return error.InvalidShape;
    const wf = facts.get(.norm_w) orelse return error.InvalidShape;
    const rof = facts.get(.res_out) orelse return error.InvalidShape;
    const nof = facts.get(.norm_out) orelse return error.InvalidShape;

    const m = try op_contract.checkedPosDimU32(xf.shape[0]);
    const d = try op_contract.checkedPosDimU32(xf.shape[1]);
    if (rf.shape[0] != xf.shape[0] or rf.shape[1] != xf.shape[1]) return error.InvalidShape;
    if (wf.shape[0] != xf.shape[1]) return error.InvalidShape;
    if (rof.shape[0] != xf.shape[0] or rof.shape[1] != xf.shape[1]) return error.InvalidShape;
    if (nof.shape[0] != xf.shape[0] or nof.shape[1] != xf.shape[1]) return error.InvalidShape;

    const md = try op_contract.checkedMulU64(m, d);
    return .{
        .dims = .{ .m = m, .d = d },
        .elems = .init(.{
            .x_in = md,
            .residual_in = md,
            .norm_w = d,
            .res_out = md,
            .norm_out = md,
        }),
    };
}

const RMS_CONTRACT: op_contract.OpContract(RmsArg, Route, f32, RmsDims) = .{
    .args = .init(.{
        .x_in = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .residual_in = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .norm_w = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(1), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .res_out = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .norm_out = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
    }),
    .kernels = .init(.{ .metal = &.{fusion_gen.qwen4_bf16_rms_norm_residual_metal_fn} }),
    .dims = validateRmsDims,
};

pub fn encodeBf16RmsNormResidual(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: Bf16RmsNormResidualSpec,
) DispatchError!DispatchResult {
    const root = graphs.graph_qwen4_bf16_rms_norm_residual.single;
    const facts: op_contract.Facts(RmsArg) = .init(.{
        .x_in = spec.x_in.facts(),
        .residual_in = spec.residual_in.facts(),
        .norm_w = spec.norm_w.facts(),
        .res_out = spec.res_out.facts(),
        .norm_out = spec.norm_out.facts(),
    });
    const v = try op_contract.validate(&RMS_CONTRACT, .metal, &facts, spec.eps);
    const bundle: qs.KernelBundle = .{
        .fn_name_z = fusion_gen.qwen4_bf16_rms_norm_residual_metal_fn,
        .msl_source = fusion_gen.qwen4_bf16_rms_norm_residual_metal_msl,
        .math_mode = fusion_gen.qwen4_bf16_rms_norm_residual_metal_math_mode,
    };
    const compiled = try shared.compileAndValidate(dev, cache, bundle, 256);
    const p: graphs.Bf16RmsNormResidualParams = .{
        .m_rows = v.dims.m,
        .d_dim = v.dims.d,
        .eps = spec.eps,
    };
    const grid: [3]u32 = .{ v.dims.m, 1, 1 };
    const tg: [3]u32 = .{ 256, 1, 1 };

    try enc.bindPipeline(v.ticket(), compiled.pso);
    try enc.setTensorReadOnly(spec.x_in, comptime bufSlot(root, "x_in"));
    try enc.setTensorReadOnly(spec.residual_in, comptime bufSlot(root, "residual_in"));
    try enc.setTensorReadOnly(spec.norm_w, comptime bufSlot(root, "norm_w"));
    try enc.setTensor(spec.res_out, comptime bufSlot(root, "res_out"));
    try enc.setTensor(spec.norm_out, comptime bufSlot(root, "norm_out"));
    try enc.setValue(graphs.Bf16RmsNormResidualParams, &p, comptime paramsSlot(root));
    try enc.launchThreadgroups(v.ticket(), grid, tg);
    return .{ .grid = grid, .tg = tg, .metrics = compiled.metrics };
}

// ── 2. BF16 GDN Per-Head RMSNorm + Sigmoid Gate ──────────────────────────────

pub const Bf16GdnNormGateSpec = struct {
    y_in: qs.Tensor,
    z_in: qs.Tensor,
    norm_w: qs.Tensor,
    y_out: qs.Tensor,
    eps: f32,
};

pub const GdnGateArg = enum(u8) { y_in, z_in, norm_w, y_out };
const GdnGateDims = struct { m: u32, hv: u32, head_dim: u32 };

fn validateGdnGateDims(facts: *const op_contract.Facts(GdnGateArg), eps: f32) op_contract.Error!op_contract.Need(GdnGateArg, GdnGateDims) {
    if (!std.math.isFinite(eps) or eps <= 0.0) return error.InvalidShape;
    const yf = facts.get(.y_in) orelse return error.InvalidShape;
    const zf = facts.get(.z_in) orelse return error.InvalidShape;
    const wf = facts.get(.norm_w) orelse return error.InvalidShape;
    const of = facts.get(.y_out) orelse return error.InvalidShape;

    const m = try op_contract.checkedPosDimU32(yf.shape[0]);
    const hv = try op_contract.checkedPosDimU32(yf.shape[1]);
    const head_dim = try op_contract.checkedPosDimU32(yf.shape[2]);
    if (zf.shape[0] != yf.shape[0] or zf.shape[1] != yf.shape[1] or zf.shape[2] != yf.shape[2]) return error.InvalidShape;
    if (wf.shape[0] != yf.shape[2]) return error.InvalidShape;
    if (of.shape[0] != yf.shape[0] or of.shape[1] != yf.shape[1] or of.shape[2] != yf.shape[2]) return error.InvalidShape;

    const total = try op_contract.checkedMulU64(try op_contract.checkedMulU64(m, hv), head_dim);
    return .{
        .dims = .{ .m = m, .hv = hv, .head_dim = head_dim },
        .elems = .init(.{
            .y_in = total,
            .z_in = total,
            .norm_w = head_dim,
            .y_out = total,
        }),
    };
}

const GDN_GATE_CONTRACT: op_contract.OpContract(GdnGateArg, Route, f32, GdnGateDims) = .{
    .args = .init(.{
        .y_in = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(3), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .z_in = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(3), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .norm_w = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(1), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .y_out = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.exact(3), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
    }),
    .kernels = .init(.{ .metal = &.{fusion_gen.qwen4_bf16_gdn_norm_gate_metal_fn} }),
    .dims = validateGdnGateDims,
};

pub fn encodeBf16GdnNormGate(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: Bf16GdnNormGateSpec,
) DispatchError!DispatchResult {
    const root = graphs.graph_qwen4_bf16_gdn_norm_gate.single;
    const facts: op_contract.Facts(GdnGateArg) = .init(.{
        .y_in = spec.y_in.facts(),
        .z_in = spec.z_in.facts(),
        .norm_w = spec.norm_w.facts(),
        .y_out = spec.y_out.facts(),
    });
    const v = try op_contract.validate(&GDN_GATE_CONTRACT, .metal, &facts, spec.eps);
    const bundle: qs.KernelBundle = .{
        .fn_name_z = fusion_gen.qwen4_bf16_gdn_norm_gate_metal_fn,
        .msl_source = fusion_gen.qwen4_bf16_gdn_norm_gate_metal_msl,
        .math_mode = fusion_gen.qwen4_bf16_gdn_norm_gate_metal_math_mode,
    };
    const compiled = try shared.compileAndValidate(dev, cache, bundle, 32);
    const p: graphs.Bf16GdnNormGateParams = .{
        .m_rows = v.dims.m,
        .hv = v.dims.hv,
        .head_dim = v.dims.head_dim,
        .eps = spec.eps,
    };
    const grid: [3]u32 = .{ v.dims.hv, v.dims.m, 1 };
    const tg: [3]u32 = .{ 32, 1, 1 };

    try enc.bindPipeline(v.ticket(), compiled.pso);
    try enc.setTensorReadOnly(spec.z_in, comptime bufSlot(root, "z_in"));
    try enc.setTensorReadOnly(spec.norm_w, comptime bufSlot(root, "norm_w"));
    try enc.setTensorReadOnly(spec.y_in, comptime bufSlot(root, "y_in"));
    try enc.setTensor(spec.y_out, comptime bufSlot(root, "y_out"));
    try enc.setValue(graphs.Bf16GdnNormGateParams, &p, comptime paramsSlot(root));
    try enc.launchThreadgroups(v.ticket(), grid, tg);
    return .{ .grid = grid, .tg = tg, .metrics = compiled.metrics };
}

test "qwen4/bf16: comptime ABI slots" {
    try std.testing.expectEqual(@as(u32, 5), comptime paramsSlot(graphs.graph_qwen4_bf16_rms_norm_residual.single));
    try std.testing.expectEqual(@as(u32, 4), comptime paramsSlot(graphs.graph_qwen4_bf16_gdn_norm_gate.single));
}
