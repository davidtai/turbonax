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

// ── 3. EPI-01 `attnGateMulRot` (BF16 or F16 rotated output on Fwht256BlockCore) ─

pub const AttnGateMulRotSpec = struct {
    /// Untransposed SDPA `[H, M, 256]` bf16.
    attn_out: qs.Tensor,
    /// Strided Q+gate projection `[M, q_stride]` bf16 (`q_stride >= H * 512`).
    q_proj: qs.Tensor,
    /// Output rotated activation `[M, H * 256]` bf16 or f16.
    x_rot_out: qs.Tensor,
};

const Epi01Arg = enum(u8) { attn_out, q_proj, x_rot_out };
const Epi01OutDType = enum(u8) { bf16, f16, f32 };
const Epi01Dims = struct { h: u32, m: u32, q_stride: u32, out_dt: Epi01OutDType };

fn validateEpi01Dims(facts: *const op_contract.Facts(Epi01Arg), _: void) op_contract.Error!op_contract.Need(Epi01Arg, Epi01Dims) {
    const af = facts.get(.attn_out) orelse return error.InvalidShape;
    const qf = facts.get(.q_proj) orelse return error.InvalidShape;
    const xf = facts.get(.x_rot_out) orelse return error.InvalidShape;

    const h = try op_contract.checkedPosDimU32(af.shape[0]);
    const m = try op_contract.checkedPosDimU32(af.shape[1]);
    if (af.shape[2] != 256) return error.InvalidShape;

    const q_stride = try op_contract.checkedPosDimU32(qf.shape[1]);
    const k_tot = try op_contract.checkedMulU64(h, 256);
    const min_q_stride = try op_contract.checkedMulU64(h, 512);
    if (qf.shape[0] != m or @as(u64, q_stride) < min_q_stride) return error.InvalidShape;
    if (xf.shape[0] != m or @as(u64, try op_contract.checkedPosDimU32(xf.shape[1])) != k_tot) return error.InvalidShape;

    const out_dt: Epi01OutDType = switch (xf.dtype) {
        .bfloat16 => .bf16,
        .float16 => .f16,
        .float32 => .f32,
        else => return error.InvalidDType,
    };

    const a_elems = try op_contract.checkedMulU64(m, k_tot);
    const q_elems = try op_contract.checkedMulU64(m, q_stride);
    return .{
        .dims = .{ .h = h, .m = m, .q_stride = q_stride, .out_dt = out_dt },
        .elems = .init(.{
            .attn_out = a_elems,
            .q_proj = q_elems,
            .x_rot_out = a_elems,
        }),
    };
}

const EPI01_OUT_DTYPES: op_contract.DTypeSet = op_contract.DTypeSet.fromSlice(&.{ .bfloat16, .float16, .float32 });

const EPI01_CONTRACT: op_contract.OpContract(Epi01Arg, Route, void, Epi01Dims) = .{
    .args = .init(.{
        .attn_out = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(3), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .q_proj = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .x_rot_out = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = EPI01_OUT_DTYPES, .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
    }),
    .kernels = .init(.{ .metal = &.{
        fusion_gen.qwen4_int8_attn_gate_mul_rot_bf16_metal_fn,
        fusion_gen.qwen4_int8_attn_gate_mul_rot_f16_metal_fn,
        fusion_gen.qwen4_int8_attn_gate_mul_rot_f32_metal_fn,
    } }),
    .dims = validateEpi01Dims,
};

fn encodeEpi01Root(
    comptime root: fusion.tree.Root,
    bundle: qs.KernelBundle,
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    v: anytype,
    spec: AttnGateMulRotSpec,
) DispatchError!DispatchResult {
    const compiled = try shared.compileAndValidate(dev, cache, bundle, 128);
    const p: graphs.AttnGateMulRotParams = .{
        .h_cnt = v.dims.h,
        .m_rows = v.dims.m,
        .q_stride = v.dims.q_stride,
    };
    const grid: [3]u32 = .{ v.dims.h, ceilDiv(v.dims.m, 4), 1 };
    const tg: [3]u32 = .{ 128, 1, 1 };

    try enc.bindPipeline(v.ticket(), compiled.pso);
    try enc.setTensorReadOnly(spec.attn_out, comptime bufSlot(root, "attn_out"));
    try enc.setTensorReadOnly(spec.q_proj, comptime bufSlot(root, "q_proj"));
    try enc.setTensor(spec.x_rot_out, comptime bufSlot(root, "x_rot_out"));
    try enc.setValue(graphs.AttnGateMulRotParams, &p, comptime paramsSlot(root));
    try enc.launchThreadgroups(v.ticket(), grid, tg);
    return .{ .grid = grid, .tg = tg, .metrics = compiled.metrics };
}

pub fn encodeAttnGateMulRot(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: AttnGateMulRotSpec,
) DispatchError!DispatchResult {
    const facts: op_contract.Facts(Epi01Arg) = .init(.{
        .attn_out = spec.attn_out.facts(),
        .q_proj = spec.q_proj.facts(),
        .x_rot_out = spec.x_rot_out.facts(),
    });
    const v = try op_contract.validate(&EPI01_CONTRACT, .metal, &facts, {});
    return switch (v.dims.out_dt) {
        .bf16 => encodeEpi01Root(
            graphs.graph_qwen4_int8_attn_gate_mul_rot_bf16.single,
            .{
                .fn_name_z = fusion_gen.qwen4_int8_attn_gate_mul_rot_bf16_metal_fn,
                .msl_source = fusion_gen.qwen4_int8_attn_gate_mul_rot_bf16_metal_msl,
                .math_mode = fusion_gen.qwen4_int8_attn_gate_mul_rot_bf16_metal_math_mode,
            },
            dev,
            cache,
            enc,
            v,
            spec,
        ),
        .f16 => encodeEpi01Root(
            graphs.graph_qwen4_int8_attn_gate_mul_rot_f16.single,
            .{
                .fn_name_z = fusion_gen.qwen4_int8_attn_gate_mul_rot_f16_metal_fn,
                .msl_source = fusion_gen.qwen4_int8_attn_gate_mul_rot_f16_metal_msl,
                .math_mode = fusion_gen.qwen4_int8_attn_gate_mul_rot_f16_metal_math_mode,
            },
            dev,
            cache,
            enc,
            v,
            spec,
        ),
        .f32 => encodeEpi01Root(
            graphs.graph_qwen4_int8_attn_gate_mul_rot_f32.single,
            .{
                .fn_name_z = fusion_gen.qwen4_int8_attn_gate_mul_rot_f32_metal_fn,
                .msl_source = fusion_gen.qwen4_int8_attn_gate_mul_rot_f32_metal_msl,
                .math_mode = fusion_gen.qwen4_int8_attn_gate_mul_rot_f32_metal_math_mode,
            },
            dev,
            cache,
            enc,
            v,
            spec,
        ),
    };
}

test "qwen4/int8: comptime ABI slots" {
    try std.testing.expectEqual(@as(u32, 3), comptime paramsSlot(graphs.graph_qwen4_int8_h256_rot_quant.single));
    try std.testing.expectEqual(@as(u32, 4), comptime paramsSlot(graphs.graph_qwen4_int8_attn_gate_rot_quant.single));
    try std.testing.expectEqual(@as(u32, 3), comptime paramsSlot(graphs.graph_qwen4_int8_attn_gate_mul_rot_bf16.single));
    try std.testing.expectEqual(@as(u32, 3), comptime paramsSlot(graphs.graph_qwen4_int8_attn_gate_mul_rot_f16.single));
    try std.testing.expectEqual(@as(u32, 4), comptime paramsSlot(graphs.graph_qwen4_int8_strided_attn_gate_quant.single));
    try std.testing.expectEqual(@as(u32, 4), comptime paramsSlot(graphs.graph_qwen4_int8_gdn_norm_gate_rot_bf16.single));
    try std.testing.expectEqual(@as(u32, 4), comptime paramsSlot(graphs.graph_qwen4_int8_gdn_norm_gate_rot_f16.single));
    try std.testing.expectEqual(@as(u32, 5), comptime paramsSlot(graphs.graph_qwen4_int8_gdn_norm_gate_quant.single));
    try std.testing.expectEqual(@as(u32, 3), comptime paramsSlot(graphs.graph_qwen4_int8_rms_norm_rot_bf16.single));
    try std.testing.expectEqual(@as(u32, 3), comptime paramsSlot(graphs.graph_qwen4_int8_rms_norm_rot_f16.single));
    try std.testing.expectEqual(@as(u32, 2), comptime paramsSlot(graphs.graph_qwen4_int8_h256_rot_bf16.single));
    try std.testing.expectEqual(@as(u32, 2), comptime paramsSlot(graphs.graph_qwen4_int8_h256_rot_f16.single));
}

// ── 4. EPI_MODE == 4: Strided `attnGateMulQuantPrefill` on Fwht256BlockCore ──

pub const StridedAttnGateQuantSpec = struct {
    attn_out: qs.Tensor,
    q_proj: qs.Tensor,
    q_out: qs.Tensor,
    s_out: qs.Tensor,
    /// Scale floor; default `1e-20` matches v1 constant `1e-20f` (non-default values leave v1 parity).
    floor_s: f32 = 1e-20,
};

const Epi4Arg = enum(u8) { attn_out, q_proj, q_out, s_out };
const Epi4Dims = struct { h: u32, m: u32, q_stride: u32 };

fn validateEpi4Dims(facts: *const op_contract.Facts(Epi4Arg), floor_s: f32) op_contract.Error!op_contract.Need(Epi4Arg, Epi4Dims) {
    if (!(floor_s > 0.0) or !std.math.isFinite(floor_s)) return error.InvalidShape;
    const af = facts.get(.attn_out) orelse return error.InvalidShape;
    const qf = facts.get(.q_proj) orelse return error.InvalidShape;
    const of = facts.get(.q_out) orelse return error.InvalidShape;
    const sf = facts.get(.s_out) orelse return error.InvalidShape;

    const h = try op_contract.checkedPosDimU32(af.shape[0]);
    const m = try op_contract.checkedPosDimU32(af.shape[1]);
    if (af.shape[2] != 256) return error.InvalidShape;
    const q_stride = try op_contract.checkedPosDimU32(qf.shape[1]);
    const k_tot = try op_contract.checkedMulU64(h, 256);
    if (qf.shape[0] != m or @as(u64, q_stride) < try op_contract.checkedMulU64(h, 512)) return error.InvalidShape;
    if (of.shape[0] != m or @as(u64, try op_contract.checkedPosDimU32(of.shape[1])) != k_tot) return error.InvalidShape;
    if (sf.shape[0] != h or sf.shape[1] != m) return error.InvalidShape;

    const a_elems = try op_contract.checkedMulU64(m, k_tot);
    return .{
        .dims = .{ .h = h, .m = m, .q_stride = q_stride },
        .elems = .init(.{
            .attn_out = a_elems,
            .q_proj = try op_contract.checkedMulU64(m, q_stride),
            .q_out = a_elems,
            .s_out = try op_contract.checkedMulU64(h, m),
        }),
    };
}

const EPI4_CONTRACT: op_contract.OpContract(Epi4Arg, Route, f32, Epi4Dims) = .{
    .args = .init(.{
        .attn_out = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(3), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .q_proj = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .q_out = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.int8), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .s_out = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
    }),
    .kernels = .init(.{ .metal = &.{fusion_gen.qwen4_int8_strided_attn_gate_quant_metal_fn} }),
    .dims = validateEpi4Dims,
};

pub fn encodeStridedAttnGateQuant(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: StridedAttnGateQuantSpec,
) DispatchError!DispatchResult {
    const root = graphs.graph_qwen4_int8_strided_attn_gate_quant.single;
    const facts: op_contract.Facts(Epi4Arg) = .init(.{
        .attn_out = spec.attn_out.facts(),
        .q_proj = spec.q_proj.facts(),
        .q_out = spec.q_out.facts(),
        .s_out = spec.s_out.facts(),
    });
    const v = try op_contract.validate(&EPI4_CONTRACT, .metal, &facts, spec.floor_s);
    const compiled = try shared.compileAndValidate(dev, cache, .{
        .fn_name_z = fusion_gen.qwen4_int8_strided_attn_gate_quant_metal_fn,
        .msl_source = fusion_gen.qwen4_int8_strided_attn_gate_quant_metal_msl,
        .math_mode = fusion_gen.qwen4_int8_strided_attn_gate_quant_metal_math_mode,
    }, 128);
    const p: graphs.StridedAttnGateQuantParams = .{
        .h_cnt = v.dims.h,
        .m_rows = v.dims.m,
        .q_stride = v.dims.q_stride,
        .floor_s = spec.floor_s,
    };
    const grid: [3]u32 = .{ v.dims.h, ceilDiv(v.dims.m, 4), 1 };
    const tg: [3]u32 = .{ 128, 1, 1 };

    try enc.bindPipeline(v.ticket(), compiled.pso);
    try enc.setTensorReadOnly(spec.attn_out, comptime bufSlot(root, "attn_out"));
    try enc.setTensorReadOnly(spec.q_proj, comptime bufSlot(root, "q_proj"));
    try enc.setTensor(spec.s_out, comptime bufSlot(root, "s_out"));
    try enc.setTensor(spec.q_out, comptime bufSlot(root, "q_out"));
    try enc.setValue(graphs.StridedAttnGateQuantParams, &p, comptime paramsSlot(root));
    try enc.launchThreadgroups(v.ticket(), grid, tg);
    return .{ .grid = grid, .tg = tg, .metrics = compiled.metrics };
}

// ── 5. EPI_MODE == 1 (`gdnNormGateRot` BF16/F16) & EPI_MODE == 3 (`Quant`) ───

pub const GdnNormGateRotSpec = struct {
    y_in: qs.Tensor, // [M, HV, 128] bf16
    z_buf: qs.Tensor, // [M, z_stride] bf16
    norm_w: qs.Tensor, // [128] bf16
    x_rot_out: qs.Tensor, // [M, HV * 128] bf16 or f16
    z_off: u32 = 0,
    eps: f32 = 1e-6,
};

const Epi1Arg = enum(u8) { y_in, z_buf, norm_w, x_rot_out };
const Epi1Meta = struct { z_off: u32, eps: f32 };
const Epi1Dims = struct { hv: u32, m: u32, z_stride: u32, out_dt: Epi01OutDType };

fn validateEpi1Dims(facts: *const op_contract.Facts(Epi1Arg), meta: Epi1Meta) op_contract.Error!op_contract.Need(Epi1Arg, Epi1Dims) {
    if (!(meta.eps >= 0.0) or !std.math.isFinite(meta.eps)) return error.InvalidShape;
    const yf = facts.get(.y_in) orelse return error.InvalidShape;
    const zf = facts.get(.z_buf) orelse return error.InvalidShape;
    const nf = facts.get(.norm_w) orelse return error.InvalidShape;
    const of = facts.get(.x_rot_out) orelse return error.InvalidShape;

    const m = try op_contract.checkedPosDimU32(yf.shape[0]);
    const hv = try op_contract.checkedPosDimU32(yf.shape[1]);
    if ((hv & 1) != 0 or yf.shape[2] != 128) return error.InvalidShape;
    if (nf.shape[0] != 128) return error.InvalidShape;
    const k_tot = try op_contract.checkedMulU64(hv, 128);
    const z_stride = try op_contract.checkedPosDimU32(zf.shape[1]);
    if (zf.shape[0] != m or @as(u64, z_stride) < @as(u64, meta.z_off) + k_tot) return error.InvalidShape;
    if (of.shape[0] != m or @as(u64, try op_contract.checkedPosDimU32(of.shape[1])) != k_tot) return error.InvalidShape;

    const out_dt: Epi01OutDType = switch (of.dtype) {
        .bfloat16 => .bf16,
        .float16 => .f16,
        else => return error.InvalidDType,
    };
    const mk = try op_contract.checkedMulU64(m, k_tot);
    return .{
        .dims = .{ .hv = hv, .m = m, .z_stride = z_stride, .out_dt = out_dt },
        .elems = .init(.{
            .y_in = mk,
            .z_buf = try op_contract.checkedMulU64(m, z_stride),
            .norm_w = 128,
            .x_rot_out = mk,
        }),
    };
}

const EPI1_CONTRACT: op_contract.OpContract(Epi1Arg, Route, Epi1Meta, Epi1Dims) = .{
    .args = .init(.{
        .y_in = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(3), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .z_buf = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .norm_w = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(1), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .x_rot_out = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = EPI01_OUT_DTYPES, .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
    }),
    .kernels = .init(.{ .metal = &.{
        fusion_gen.qwen4_int8_gdn_norm_gate_rot_bf16_metal_fn,
        fusion_gen.qwen4_int8_gdn_norm_gate_rot_f16_metal_fn,
    } }),
    .dims = validateEpi1Dims,
};

fn encodeEpi1Root(
    comptime root: fusion.tree.Root,
    bundle: qs.KernelBundle,
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    v: anytype,
    spec: GdnNormGateRotSpec,
) DispatchError!DispatchResult {
    const compiled = try shared.compileAndValidate(dev, cache, bundle, 128);
    const p: graphs.GdnNormGateRotParams = .{
        .hv = v.dims.hv,
        .m_rows = v.dims.m,
        .z_stride = v.dims.z_stride,
        .z_off = spec.z_off,
        .eps_bits = @bitCast(spec.eps),
    };
    const grid: [3]u32 = .{ v.dims.hv / 2, ceilDiv(v.dims.m, 4), 1 };
    const tg: [3]u32 = .{ 128, 1, 1 };

    try enc.bindPipeline(v.ticket(), compiled.pso);
    try enc.setTensorReadOnly(spec.y_in, comptime bufSlot(root, "y_in"));
    try enc.setTensorReadOnly(spec.z_buf, comptime bufSlot(root, "z_buf"));
    try enc.setTensorReadOnly(spec.norm_w, comptime bufSlot(root, "norm_w"));
    try enc.setTensor(spec.x_rot_out, comptime bufSlot(root, "x_rot_out"));
    try enc.setValue(graphs.GdnNormGateRotParams, &p, comptime paramsSlot(root));
    try enc.launchThreadgroups(v.ticket(), grid, tg);
    return .{ .grid = grid, .tg = tg, .metrics = compiled.metrics };
}

pub fn encodeGdnNormGateRot(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: GdnNormGateRotSpec,
) DispatchError!DispatchResult {
    const facts: op_contract.Facts(Epi1Arg) = .init(.{
        .y_in = spec.y_in.facts(),
        .z_buf = spec.z_buf.facts(),
        .norm_w = spec.norm_w.facts(),
        .x_rot_out = spec.x_rot_out.facts(),
    });
    const v = try op_contract.validate(&EPI1_CONTRACT, .metal, &facts, .{ .z_off = spec.z_off, .eps = spec.eps });
    return switch (v.dims.out_dt) {
        .bf16 => encodeEpi1Root(graphs.graph_qwen4_int8_gdn_norm_gate_rot_bf16.single, .{
            .fn_name_z = fusion_gen.qwen4_int8_gdn_norm_gate_rot_bf16_metal_fn,
            .msl_source = fusion_gen.qwen4_int8_gdn_norm_gate_rot_bf16_metal_msl,
            .math_mode = fusion_gen.qwen4_int8_gdn_norm_gate_rot_bf16_metal_math_mode,
        }, dev, cache, enc, v, spec),
        .f16 => encodeEpi1Root(graphs.graph_qwen4_int8_gdn_norm_gate_rot_f16.single, .{
            .fn_name_z = fusion_gen.qwen4_int8_gdn_norm_gate_rot_f16_metal_fn,
            .msl_source = fusion_gen.qwen4_int8_gdn_norm_gate_rot_f16_metal_msl,
            .math_mode = fusion_gen.qwen4_int8_gdn_norm_gate_rot_f16_metal_math_mode,
        }, dev, cache, enc, v, spec),
        // Note: `ROT_T = f32` (`MLX_SERVE_QWEN4_XROT_F32=1`) is inactive in served configs and unsupported here.
        .f32 => return error.InvalidDType,
    };
}

pub const GdnNormGateQuantSpec = struct {
    y_in: qs.Tensor,
    z_buf: qs.Tensor,
    norm_w: qs.Tensor,
    q_out: qs.Tensor,
    s_out: qs.Tensor,
    z_off: u32 = 0,
    eps: f32 = 1e-6,
    /// Scale floor; default `1e-20` matches v1 constant `1e-20f` (non-default values leave v1 parity).
    floor_s: f32 = 1e-20,
};

const Epi3Arg = enum(u8) { y_in, z_buf, norm_w, q_out, s_out };
const Epi3Meta = struct { z_off: u32, eps: f32, floor_s: f32 };
const Epi3Dims = struct { hv: u32, m: u32, z_stride: u32 };

fn validateEpi3Dims(facts: *const op_contract.Facts(Epi3Arg), meta: Epi3Meta) op_contract.Error!op_contract.Need(Epi3Arg, Epi3Dims) {
    if (!(meta.eps >= 0.0) or !std.math.isFinite(meta.eps) or !(meta.floor_s > 0.0) or !std.math.isFinite(meta.floor_s)) return error.InvalidShape;
    const yf = facts.get(.y_in) orelse return error.InvalidShape;
    const zf = facts.get(.z_buf) orelse return error.InvalidShape;
    const nf = facts.get(.norm_w) orelse return error.InvalidShape;
    const qf = facts.get(.q_out) orelse return error.InvalidShape;
    const sf = facts.get(.s_out) orelse return error.InvalidShape;

    const m = try op_contract.checkedPosDimU32(yf.shape[0]);
    const hv = try op_contract.checkedPosDimU32(yf.shape[1]);
    if ((hv & 1) != 0 or yf.shape[2] != 128 or nf.shape[0] != 128) return error.InvalidShape;
    const k_tot = try op_contract.checkedMulU64(hv, 128);
    const z_stride = try op_contract.checkedPosDimU32(zf.shape[1]);
    if (zf.shape[0] != m or @as(u64, z_stride) < @as(u64, meta.z_off) + k_tot) return error.InvalidShape;
    if (qf.shape[0] != m or @as(u64, try op_contract.checkedPosDimU32(qf.shape[1])) != k_tot) return error.InvalidShape;
    if (sf.shape[0] != hv / 2 or sf.shape[1] != m) return error.InvalidShape;

    const mk = try op_contract.checkedMulU64(m, k_tot);
    return .{
        .dims = .{ .hv = hv, .m = m, .z_stride = z_stride },
        .elems = .init(.{
            .y_in = mk,
            .z_buf = try op_contract.checkedMulU64(m, z_stride),
            .norm_w = 128,
            .q_out = mk,
            .s_out = try op_contract.checkedMulU64(hv / 2, m),
        }),
    };
}

const EPI3_CONTRACT: op_contract.OpContract(Epi3Arg, Route, Epi3Meta, Epi3Dims) = .{
    .args = .init(.{
        .y_in = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(3), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .z_buf = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .norm_w = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(1), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .q_out = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.int8), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .s_out = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
    }),
    .kernels = .init(.{ .metal = &.{fusion_gen.qwen4_int8_gdn_norm_gate_quant_metal_fn} }),
    .dims = validateEpi3Dims,
};

pub fn encodeGdnNormGateQuant(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: GdnNormGateQuantSpec,
) DispatchError!DispatchResult {
    const root = graphs.graph_qwen4_int8_gdn_norm_gate_quant.single;
    const facts: op_contract.Facts(Epi3Arg) = .init(.{
        .y_in = spec.y_in.facts(),
        .z_buf = spec.z_buf.facts(),
        .norm_w = spec.norm_w.facts(),
        .q_out = spec.q_out.facts(),
        .s_out = spec.s_out.facts(),
    });
    const v = try op_contract.validate(&EPI3_CONTRACT, .metal, &facts, .{ .z_off = spec.z_off, .eps = spec.eps, .floor_s = spec.floor_s });
    const compiled = try shared.compileAndValidate(dev, cache, .{
        .fn_name_z = fusion_gen.qwen4_int8_gdn_norm_gate_quant_metal_fn,
        .msl_source = fusion_gen.qwen4_int8_gdn_norm_gate_quant_metal_msl,
        .math_mode = fusion_gen.qwen4_int8_gdn_norm_gate_quant_metal_math_mode,
    }, 128);
    const p: graphs.GdnNormGateQuantParams = .{
        .hv = v.dims.hv,
        .m_rows = v.dims.m,
        .z_stride = v.dims.z_stride,
        .z_off = spec.z_off,
        .eps_bits = @bitCast(spec.eps),
        .floor_s = spec.floor_s,
    };
    const grid: [3]u32 = .{ v.dims.hv / 2, ceilDiv(v.dims.m, 4), 1 };
    const tg: [3]u32 = .{ 128, 1, 1 };

    try enc.bindPipeline(v.ticket(), compiled.pso);
    try enc.setTensorReadOnly(spec.y_in, comptime bufSlot(root, "y_in"));
    try enc.setTensorReadOnly(spec.z_buf, comptime bufSlot(root, "z_buf"));
    try enc.setTensorReadOnly(spec.norm_w, comptime bufSlot(root, "norm_w"));
    try enc.setTensor(spec.s_out, comptime bufSlot(root, "s_out"));
    try enc.setTensor(spec.q_out, comptime bufSlot(root, "q_out"));
    try enc.setValue(graphs.GdnNormGateQuantParams, &p, comptime paramsSlot(root));
    try enc.launchThreadgroups(v.ticket(), grid, tg);
    return .{ .grid = grid, .tg = tg, .metrics = compiled.metrics };
}

// ── 6. EPI_MODE == 9: `rmsNormRotH256` (BF16 & F16 on RmsNormFwht256Core) ────

pub const RmsNormRotSpec = struct {
    x_in: qs.Tensor, // [M, norm_dim] bf16
    norm_w: qs.Tensor, // [norm_dim] bf16
    x_rot_out: qs.Tensor, // [M, norm_dim] bf16 or f16
    row_dim: u32, // <= norm_dim, multiple of 256, divides norm_dim
    eps: f32 = 1e-6,
};

const Epi9Arg = enum(u8) { x_in, norm_w, x_rot_out };
const Epi9Meta = struct { row_dim: u32, eps: f32 };
const Epi9Dims = struct { m: u32, norm_dim: u32, row_dim: u32, out_dt: Epi01OutDType };

fn validateEpi9Dims(facts: *const op_contract.Facts(Epi9Arg), meta: Epi9Meta) op_contract.Error!op_contract.Need(Epi9Arg, Epi9Dims) {
    if (!(meta.eps >= 0.0) or !std.math.isFinite(meta.eps)) return error.InvalidShape;
    const xf = facts.get(.x_in) orelse return error.InvalidShape;
    const nf = facts.get(.norm_w) orelse return error.InvalidShape;
    const of = facts.get(.x_rot_out) orelse return error.InvalidShape;

    const m = try op_contract.checkedPosDimU32(xf.shape[0]);
    const norm_dim = try op_contract.checkedPosDimU32(xf.shape[1]);
    if (norm_dim < 256 or (norm_dim % 256) != 0 or (norm_dim / 256) > 32) return error.InvalidShape;
    if (meta.row_dim < 256 or (meta.row_dim % 256) != 0 or (norm_dim % meta.row_dim) != 0) return error.InvalidShape;
    if (nf.shape[0] != norm_dim) return error.InvalidShape;
    if (of.shape[0] != m or of.shape[1] != norm_dim) return error.InvalidShape;

    const out_dt: Epi01OutDType = switch (of.dtype) {
        .bfloat16 => .bf16,
        .float16 => .f16,
        else => return error.InvalidDType,
    };
    const mn = try op_contract.checkedMulU64(m, norm_dim);
    return .{
        .dims = .{ .m = m, .norm_dim = norm_dim, .row_dim = meta.row_dim, .out_dt = out_dt },
        .elems = .init(.{ .x_in = mn, .norm_w = norm_dim, .x_rot_out = mn }),
    };
}

const EPI9_CONTRACT: op_contract.OpContract(Epi9Arg, Route, Epi9Meta, Epi9Dims) = .{
    .args = .init(.{
        .x_in = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .norm_w = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(1), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .x_rot_out = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = EPI01_OUT_DTYPES, .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
    }),
    .kernels = .init(.{ .metal = &.{
        fusion_gen.qwen4_int8_rms_norm_rot_bf16_metal_fn,
        fusion_gen.qwen4_int8_rms_norm_rot_f16_metal_fn,
    } }),
    .dims = validateEpi9Dims,
};

fn encodeEpi9Root(
    comptime root: fusion.tree.Root,
    bundle: qs.KernelBundle,
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    v: anytype,
    spec: RmsNormRotSpec,
) DispatchError!DispatchResult {
    const tg_x: u32 = (v.dims.norm_dim / 256) * 32;
    const compiled = try shared.compileAndValidate(dev, cache, bundle, tg_x);
    const p: graphs.RmsNormRotParams = .{
        .m_rows = v.dims.m,
        .norm_dim = v.dims.norm_dim,
        .row_dim = v.dims.row_dim,
        .eps_bits = @bitCast(spec.eps),
    };
    const grid: [3]u32 = .{ 1, v.dims.m, 1 };
    const tg: [3]u32 = .{ tg_x, 1, 1 };

    try enc.bindPipeline(v.ticket(), compiled.pso);
    try enc.setTensorReadOnly(spec.x_in, comptime bufSlot(root, "x_in"));
    try enc.setTensorReadOnly(spec.norm_w, comptime bufSlot(root, "norm_w"));
    try enc.setTensor(spec.x_rot_out, comptime bufSlot(root, "x_rot_out"));
    try enc.setValue(graphs.RmsNormRotParams, &p, comptime paramsSlot(root));
    try enc.launchThreadgroups(v.ticket(), grid, tg);
    return .{ .grid = grid, .tg = tg, .metrics = compiled.metrics };
}

pub fn encodeRmsNormRot(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: RmsNormRotSpec,
) DispatchError!DispatchResult {
    const facts: op_contract.Facts(Epi9Arg) = .init(.{
        .x_in = spec.x_in.facts(),
        .norm_w = spec.norm_w.facts(),
        .x_rot_out = spec.x_rot_out.facts(),
    });
    const v = try op_contract.validate(&EPI9_CONTRACT, .metal, &facts, .{ .row_dim = spec.row_dim, .eps = spec.eps });
    return switch (v.dims.out_dt) {
        .bf16 => encodeEpi9Root(graphs.graph_qwen4_int8_rms_norm_rot_bf16.single, .{
            .fn_name_z = fusion_gen.qwen4_int8_rms_norm_rot_bf16_metal_fn,
            .msl_source = fusion_gen.qwen4_int8_rms_norm_rot_bf16_metal_msl,
            .math_mode = fusion_gen.qwen4_int8_rms_norm_rot_bf16_metal_math_mode,
        }, dev, cache, enc, v, spec),
        .f16 => encodeEpi9Root(graphs.graph_qwen4_int8_rms_norm_rot_f16.single, .{
            .fn_name_z = fusion_gen.qwen4_int8_rms_norm_rot_f16_metal_fn,
            .msl_source = fusion_gen.qwen4_int8_rms_norm_rot_f16_metal_msl,
            .math_mode = fusion_gen.qwen4_int8_rms_norm_rot_f16_metal_math_mode,
        }, dev, cache, enc, v, spec),
        // Note: `ROT_T = f32` (`MLX_SERVE_QWEN4_XROT_F32=1`) is inactive in served configs and unsupported here.
        .f32 => return error.InvalidDType,
    };
}

// ── 7. HINT8_STEP == 1: Pure H=256 FWHT rotation -> BF16 / F16 ──────────────

pub const H256RotSpec = struct {
    x_in: qs.Tensor, // [M, K] bf16
    x_rot_out: qs.Tensor, // [M, K] bf16 or f16
};

const H256RotOutDt = enum(u8) { bf16, f16 };
const H256RotArg = enum(u8) { x_in, x_rot_out };
const H256RotDims = struct { m: u32, k: u32, nb: u32, out_dt: H256RotOutDt };

fn validateH256RotDims(facts: *const op_contract.Facts(H256RotArg), _: void) op_contract.Error!op_contract.Need(H256RotArg, H256RotDims) {
    const xf = facts.get(.x_in) orelse return error.InvalidShape;
    const of = facts.get(.x_rot_out) orelse return error.InvalidShape;

    const m = try op_contract.checkedPosDimU32(xf.shape[0]);
    const k = try op_contract.checkedPosDimU32(xf.shape[1]);
    if (k < 256 or (k % 256) != 0) return error.InvalidShape;
    if (of.shape[0] != m or of.shape[1] != k) return error.InvalidShape;

    const out_dt: H256RotOutDt = switch (of.dtype) {
        .bfloat16 => .bf16,
        .float16 => .f16,
        else => return error.InvalidDType,
    };
    const mk = try op_contract.checkedMulU64(m, k);
    return .{
        .dims = .{ .m = m, .k = k, .nb = k / 256, .out_dt = out_dt },
        .elems = .init(.{ .x_in = mk, .x_rot_out = mk }),
    };
}

const H256_ROT_CONTRACT: op_contract.OpContract(H256RotArg, Route, void, H256RotDims) = .{
    .args = .init(.{
        .x_in = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .x_rot_out = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = EPI01_OUT_DTYPES, .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
    }),
    .kernels = .init(.{ .metal = &.{
        fusion_gen.qwen4_int8_h256_rot_bf16_metal_fn,
        fusion_gen.qwen4_int8_h256_rot_f16_metal_fn,
    } }),
    .dims = validateH256RotDims,
};

fn encodeH256RotRoot(
    comptime root: fusion.tree.Root,
    bundle: qs.KernelBundle,
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    v: anytype,
    spec: H256RotSpec,
) DispatchError!DispatchResult {
    const compiled = try shared.compileAndValidate(dev, cache, bundle, 128);
    const p: graphs.H256RotParams = .{
        .m_rows = v.dims.m,
        .k_dim = v.dims.k,
    };
    const grid: [3]u32 = .{ v.dims.nb, ceilDiv(v.dims.m, 4), 1 };
    const tg: [3]u32 = .{ 128, 1, 1 };

    try enc.bindPipeline(v.ticket(), compiled.pso);
    try enc.setTensorReadOnly(spec.x_in, comptime bufSlot(root, "x_in"));
    try enc.setTensor(spec.x_rot_out, comptime bufSlot(root, "x_rot_out"));
    try enc.setValue(graphs.H256RotParams, &p, comptime paramsSlot(root));
    try enc.launchThreadgroups(v.ticket(), grid, tg);
    return .{ .grid = grid, .tg = tg, .metrics = compiled.metrics };
}

pub fn encodeH256Rot(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: H256RotSpec,
) DispatchError!DispatchResult {
    const facts: op_contract.Facts(H256RotArg) = .init(.{
        .x_in = spec.x_in.facts(),
        .x_rot_out = spec.x_rot_out.facts(),
    });
    const v = try op_contract.validate(&H256_ROT_CONTRACT, .metal, &facts, {});
    return switch (v.dims.out_dt) {
        .bf16 => encodeH256RotRoot(graphs.graph_qwen4_int8_h256_rot_bf16.single, .{
            .fn_name_z = fusion_gen.qwen4_int8_h256_rot_bf16_metal_fn,
            .msl_source = fusion_gen.qwen4_int8_h256_rot_bf16_metal_msl,
            .math_mode = fusion_gen.qwen4_int8_h256_rot_bf16_metal_math_mode,
        }, dev, cache, enc, v, spec),
        .f16 => encodeH256RotRoot(graphs.graph_qwen4_int8_h256_rot_f16.single, .{
            .fn_name_z = fusion_gen.qwen4_int8_h256_rot_f16_metal_fn,
            .msl_source = fusion_gen.qwen4_int8_h256_rot_f16_metal_msl,
            .math_mode = fusion_gen.qwen4_int8_h256_rot_f16_metal_math_mode,
        }, dev, cache, enc, v, spec),
    };
}
