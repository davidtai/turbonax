// SPDX-License-Identifier: Apache-2.0
//! BF16 DeepSeek-V4.1 typed runtime dispatch (`turbonax-ds41/bf16`):
//! - `encodeBf16MlaKvAbsorb`: per-head MLA absorbed query-to-latent contraction
//! - `encodeBf16Fp8Block128Dequant`: 2D 128x128 OCP FP8-E4M3FN -> BF16 dequantizer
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

// ── 1. BF16 MLA KV-Absorb Contraction ────────────────────────────────────────

pub const Bf16MlaKvAbsorbSpec = struct {
    q_nope: qs.Tensor,
    w_uk: qs.Tensor,
    q_absorb: qs.Tensor,
};

pub const MlaArg = enum(u8) { q_nope, w_uk, q_absorb };
const MlaDims = struct { l: u32, h: u32, d_nope: u32, d_lat: u32 };

fn validateMlaDims(facts: *const op_contract.Facts(MlaArg), _: void) op_contract.Error!op_contract.Need(MlaArg, MlaDims) {
    const qf = facts.get(.q_nope) orelse return error.InvalidShape;
    const wf = facts.get(.w_uk) orelse return error.InvalidShape;
    const of = facts.get(.q_absorb) orelse return error.InvalidShape;

    const l = try op_contract.checkedPosDimU32(qf.shape[0]);
    const h = try op_contract.checkedPosDimU32(qf.shape[1]);
    const d_nope = try op_contract.checkedPosDimU32(qf.shape[2]);
    const d_lat = try op_contract.checkedPosDimU32(wf.shape[2]);

    if (wf.shape[0] != qf.shape[1] or wf.shape[1] != qf.shape[2]) return error.InvalidShape;
    if (of.shape[0] != qf.shape[0] or of.shape[1] != qf.shape[1] or of.shape[2] != wf.shape[2]) return error.InvalidShape;

    return .{
        .dims = .{ .l = l, .h = h, .d_nope = d_nope, .d_lat = d_lat },
        .elems = .init(.{
            .q_nope = try op_contract.checkedMulU64(try op_contract.checkedMulU64(l, h), d_nope),
            .w_uk = try op_contract.checkedMulU64(try op_contract.checkedMulU64(h, d_nope), d_lat),
            .q_absorb = try op_contract.checkedMulU64(try op_contract.checkedMulU64(l, h), d_lat),
        }),
    };
}

const MLA_CONTRACT: op_contract.OpContract(MlaArg, Route, void, MlaDims) = .{
    .args = .init(.{
        .q_nope = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(3), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .w_uk = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(3), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .q_absorb = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.exact(3), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
    }),
    .kernels = .init(.{ .metal = &.{fusion_gen.ds41_bf16_mla_kv_absorb_metal_fn} }),
    .dims = validateMlaDims,
};

pub fn encodeBf16MlaKvAbsorb(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: Bf16MlaKvAbsorbSpec,
) DispatchError!DispatchResult {
    const root = graphs.graph_ds41_bf16_mla_kv_absorb.single;
    const facts: op_contract.Facts(MlaArg) = .init(.{
        .q_nope = spec.q_nope.facts(),
        .w_uk = spec.w_uk.facts(),
        .q_absorb = spec.q_absorb.facts(),
    });
    const v = try op_contract.validate(&MLA_CONTRACT, .metal, &facts, {});
    const bundle: qs.KernelBundle = .{
        .fn_name_z = fusion_gen.ds41_bf16_mla_kv_absorb_metal_fn,
        .msl_source = fusion_gen.ds41_bf16_mla_kv_absorb_metal_msl,
        .math_mode = fusion_gen.ds41_bf16_mla_kv_absorb_metal_math_mode,
    };
    const compiled = try shared.compileAndValidate(dev, cache, bundle, 128);
    const p: graphs.Bf16MlaAbsorbParams = .{
        .l_rows = v.dims.l,
        .h_cnt = v.dims.h,
        .d_nope = v.dims.d_nope,
        .d_lat = v.dims.d_lat,
    };
    const grid: [3]u32 = .{ ceilDiv(v.dims.d_lat, 4), v.dims.h, v.dims.l };
    const tg: [3]u32 = .{ 128, 1, 1 };

    try enc.bindPipeline(v.ticket(), compiled.pso);
    try enc.setTensorReadOnly(spec.w_uk, comptime bufSlot(root, "w_uk"));
    try enc.setTensorReadOnly(spec.q_nope, comptime bufSlot(root, "q_nope"));
    try enc.setTensor(spec.q_absorb, comptime bufSlot(root, "q_absorb"));
    try enc.setValue(graphs.Bf16MlaAbsorbParams, &p, comptime paramsSlot(root));
    try enc.launchThreadgroups(v.ticket(), grid, tg);
    return .{ .grid = grid, .tg = tg, .metrics = compiled.metrics };
}

// ── 2. BF16 2D 128x128 OCP FP8-E4M3FN Weight Dequantizer ─────────────────────

pub const Bf16Fp8Block128Spec = struct {
    w_fp8: qs.Tensor,
    w_scales: qs.Tensor,
    w_bf16: qs.Tensor,
};

pub const Fp8Arg = enum(u8) { w_fp8, w_scales, w_bf16 };
const Fp8Dims = struct { n: u32, k: u32 };

fn validateFp8Dims(facts: *const op_contract.Facts(Fp8Arg), _: void) op_contract.Error!op_contract.Need(Fp8Arg, Fp8Dims) {
    const wf = facts.get(.w_fp8) orelse return error.InvalidShape;
    const sf = facts.get(.w_scales) orelse return error.InvalidShape;
    const of = facts.get(.w_bf16) orelse return error.InvalidShape;

    const n = try op_contract.checkedPosDimU32(wf.shape[0]);
    const k = try op_contract.checkedPosDimU32(wf.shape[1]);
    const nb_n = ceilDiv(n, 128);
    const nb_k = ceilDiv(k, 128);
    const s0 = try op_contract.checkedPosDimU32(sf.shape[0]);
    const s1 = try op_contract.checkedPosDimU32(sf.shape[1]);
    if (s0 != nb_n or s1 != nb_k) return error.InvalidShape;
    if (of.shape[0] != wf.shape[0] or of.shape[1] != wf.shape[1]) return error.InvalidShape;

    const nk = try op_contract.checkedMulU64(n, k);
    return .{
        .dims = .{ .n = n, .k = k },
        .elems = .init(.{
            .w_fp8 = nk,
            .w_scales = try op_contract.checkedMulU64(nb_n, nb_k),
            .w_bf16 = nk,
        }),
    };
}

const FP8_CONTRACT: op_contract.OpContract(Fp8Arg, Route, void, Fp8Dims) = .{
    .args = .init(.{
        .w_fp8 = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.uint8), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .w_scales = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .w_bf16 = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
    }),
    .kernels = .init(.{ .metal = &.{fusion_gen.ds41_bf16_fp8_block128_dequant_metal_fn} }),
    .dims = validateFp8Dims,
};

pub fn encodeBf16Fp8Block128Dequant(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: Bf16Fp8Block128Spec,
) DispatchError!DispatchResult {
    const root = graphs.graph_ds41_bf16_fp8_block128_dequant.single;
    const facts: op_contract.Facts(Fp8Arg) = .init(.{
        .w_fp8 = spec.w_fp8.facts(),
        .w_scales = spec.w_scales.facts(),
        .w_bf16 = spec.w_bf16.facts(),
    });
    const v = try op_contract.validate(&FP8_CONTRACT, .metal, &facts, {});
    const bundle: qs.KernelBundle = .{
        .fn_name_z = fusion_gen.ds41_bf16_fp8_block128_dequant_metal_fn,
        .msl_source = fusion_gen.ds41_bf16_fp8_block128_dequant_metal_msl,
        .math_mode = fusion_gen.ds41_bf16_fp8_block128_dequant_metal_math_mode,
    };
    const compiled = try shared.compileAndValidate(dev, cache, bundle, 128);
    const p: graphs.Bf16Fp8Block128Params = .{
        .n_dim = v.dims.n,
        .k_dim = v.dims.k,
    };
    const grid: [3]u32 = .{ ceilDiv(v.dims.k, 128), v.dims.n, 1 };
    const tg: [3]u32 = .{ 128, 1, 1 };

    try enc.bindPipeline(v.ticket(), compiled.pso);
    try enc.setTensorReadOnly(spec.w_fp8, comptime bufSlot(root, "w_fp8"));
    try enc.setTensorReadOnly(spec.w_scales, comptime bufSlot(root, "w_scales"));
    try enc.setTensor(spec.w_bf16, comptime bufSlot(root, "w_bf16"));
    try enc.setValue(graphs.Bf16Fp8Block128Params, &p, comptime paramsSlot(root));
    try enc.launchThreadgroups(v.ticket(), grid, tg);
    return .{ .grid = grid, .tg = tg, .metrics = compiled.metrics };
}

test "ds41/bf16: comptime ABI slots" {
    try std.testing.expectEqual(@as(u32, 3), comptime paramsSlot(graphs.graph_ds41_bf16_mla_kv_absorb.single));
    try std.testing.expectEqual(@as(u32, 3), comptime paramsSlot(graphs.graph_ds41_bf16_fp8_block128_dequant.single));
}
