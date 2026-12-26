// SPDX-License-Identifier: Apache-2.0
//! CBC-validated typed runtime dispatch for `Q4G64RowInvariantGemvCore`
//! (exact SIMT row-invariant affine Q4-G64 GEMV for `bf16`, `f16`, and `f32`).
//!
//! Guarantees 0-ULP row invariance across arbitrary batch sizes `M = 1..16+`
//! (zero dependence on `M`, `#pragma clang fp reassociate(off)`, deterministic
//! `simd_shuffle_xor(1, 2, 4)` butterfly).
//!
//! Dtype scope: enforces same-dtype `x_in`, `scales`, `biases`, and `y_out`
//! (matching served `dflash2` and `draft_overlap` callers). Mixed-dtype output
//! (v1 `gemvQ4G64RowInvariantWithDtype`, e.g. `bf16` in -> `f32` out) is refused.

const std = @import("std");
const qs = @import("quicksilver");
const fusion = @import("quickgroup_fusion");
const fusion_gen = @import("turbonax_fusion_generated");
const graphs = @import("graphs.zig");

const op_contract = qs.op_contract;

pub const Q4RowInvParams = graphs.Q4RowInvParams;

pub const DTypeKind = enum(u8) {
    bf16,
    f16,
    f32,
};

pub const Q4RowInvSpec = struct {
    x_in: qs.Tensor,
    w_q: qs.Tensor,
    scales: qs.Tensor,
    biases: qs.Tensor,
    y_out: qs.Tensor,
};

pub const DispatchResult = struct {
    grid: [3]u32,
    tg: [3]u32,
    max_tg_threads: u32,
};

pub const DispatchError = qs.Error || op_contract.Error || error{
    UnsupportedDType,
    OccupancyFloorViolated,
};

pub const Route = enum(u8) { metal };
pub const Arg = enum(u8) { x_in, w_q, scales, biases, y_out };
const Dims = struct { m: u32, n: u32, k: u32, dtype: DTypeKind };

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

fn validateDims(facts: *const op_contract.Facts(Arg), _: void) op_contract.Error!op_contract.Need(Arg, Dims) {
    const xf = facts.get(.x_in) orelse return error.InvalidShape;
    const wf = facts.get(.w_q) orelse return error.InvalidShape;
    const sf = facts.get(.scales) orelse return error.InvalidShape;
    const bf = facts.get(.biases) orelse return error.InvalidShape;
    const yf = facts.get(.y_out) orelse return error.InvalidShape;

    const m = try op_contract.checkedPosDimU32(xf.shape[0]);
    const k = try op_contract.checkedPosDimU32(xf.shape[1]);
    const n = try op_contract.checkedPosDimU32(wf.shape[0]);
    if (k < 64 or (k % 64) != 0) return error.InvalidShape;
    if (wf.shape[1] != k / 8) return error.InvalidShape;
    if (sf.shape[0] != n or sf.shape[1] != k / 64) return error.InvalidShape;
    if (bf.shape[0] != n or bf.shape[1] != k / 64) return error.InvalidShape;
    if (yf.shape[0] != m or yf.shape[1] != n) return error.InvalidShape;

    const dt: DTypeKind = switch (xf.dtype) {
        .bfloat16 => .bf16,
        .float16 => .f16,
        .float32 => .f32,
        else => return error.InvalidDType,
    };

    const mk = try op_contract.checkedMulU64(m, k);
    const nw = try op_contract.checkedMulU64(n, k / 8);
    const nsb = try op_contract.checkedMulU64(n, k / 64);
    const mn = try op_contract.checkedMulU64(m, n);
    return .{
        .dims = .{ .m = m, .n = n, .k = k, .dtype = dt },
        .elems = .init(.{
            .x_in = mk,
            .w_q = nw,
            .scales = nsb,
            .biases = nsb,
            .y_out = mn,
        }),
    };
}

const FLOAT_DTYPES: op_contract.DTypeSet = op_contract.DTypeSet.fromSlice(&.{ .bfloat16, .float16, .float32 });

const CONTRACT: op_contract.OpContract(Arg, Route, void, Dims) = .{
    .args = .init(.{
        .x_in = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = FLOAT_DTYPES, .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .w_q = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.uint32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .scales = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = FLOAT_DTYPES, .dtype_as = @intFromEnum(Arg.x_in), .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .biases = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = FLOAT_DTYPES, .dtype_as = @intFromEnum(Arg.x_in), .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .y_out = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = FLOAT_DTYPES, .dtype_as = @intFromEnum(Arg.x_in), .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
    }),
    .kernels = .init(.{ .metal = &.{
        fusion_gen.nax_bf16_q4_g64_row_inv_bf16_metal_fn,
        fusion_gen.nax_bf16_q4_g64_row_inv_f16_metal_fn,
        fusion_gen.nax_bf16_q4_g64_row_inv_f32_metal_fn,
    } }),
    .dims = validateDims,
};

pub fn kernelBundle(dtype: DTypeKind) qs.KernelBundle {
    return switch (dtype) {
        .bf16 => .{
            .fn_name_z = fusion_gen.nax_bf16_q4_g64_row_inv_bf16_metal_fn,
            .msl_source = fusion_gen.nax_bf16_q4_g64_row_inv_bf16_metal_msl,
            .math_mode = fusion_gen.nax_bf16_q4_g64_row_inv_bf16_metal_math_mode,
        },
        .f16 => .{
            .fn_name_z = fusion_gen.nax_bf16_q4_g64_row_inv_f16_metal_fn,
            .msl_source = fusion_gen.nax_bf16_q4_g64_row_inv_f16_metal_msl,
            .math_mode = fusion_gen.nax_bf16_q4_g64_row_inv_f16_metal_math_mode,
        },
        .f32 => .{
            .fn_name_z = fusion_gen.nax_bf16_q4_g64_row_inv_f32_metal_fn,
            .msl_source = fusion_gen.nax_bf16_q4_g64_row_inv_f32_metal_msl,
            .math_mode = fusion_gen.nax_bf16_q4_g64_row_inv_f32_metal_math_mode,
        },
    };
}

pub fn buildQ4RowInvFnConstants(n_dim: u32, k_dim: u32) qs.Error!qs.FnConstants {
    const root = graphs.graph_nax_bf16_q4_g64_row_inv_bf16.single;
    comptime {
        const roots = [_]fusion.tree.Root{
            graphs.graph_nax_bf16_q4_g64_row_inv_bf16.single,
            graphs.graph_nax_bf16_q4_g64_row_inv_f16.single,
            graphs.graph_nax_bf16_q4_g64_row_inv_f32.single,
        };
        for (roots) |r| {
            if (fusion.params.hasFnConst(r, "m_dim")) {
                @compileError("Q4G64RowInvariantGemvCore must never mark m_dim as a function constant");
            }
            if (fusion.params.fnConstSlot(r, "n_dim") != 0 or fusion.params.fnConstSlot(r, "k_dim") != 1) {
                @compileError("Q4G64RowInvariantGemvCore fn_const_params slot mismatch");
            }
        }
    }
    var fc: qs.FnConstants = .{};
    try fusion.params.putFnConst(root, "n_dim", &fc, n_dim);
    try fusion.params.putFnConst(root, "k_dim", &fc, k_dim);
    return fc;
}

/// Pre-compiles and caches the `(n_dim, k_dim)`-specialized `Q4G64RowInvariantGemvCore` Metal
/// pipeline at model load so `encodeFc` binds via `requireAndBindSpecialized` with zero
/// request-time compilation.
pub fn prewarmQ4RowInvFc(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    dtype: DTypeKind,
    n_dim: u32,
    k_dim: u32,
) DispatchError!qs.Pipeline {
    if (dev.vt.kind != .metal) return error.UnsupportedOperation;
    if (n_dim == 0 or k_dim < 64 or (k_dim % 64) != 0) return error.InvalidShape;
    const fc = try buildQ4RowInvFnConstants(n_dim, k_dim);
    const pso = try cache.getOrCompileBundleFc(dev, kernelBundle(dtype), &fc);
    if (pso.max_tg_threads < 64) return error.OccupancyFloorViolated;
    return pso;
}

fn encodeForRoot(
    comptime root: fusion.tree.Root,
    comptime require_fc: bool,
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    v: anytype,
    spec: Q4RowInvSpec,
) DispatchError!DispatchResult {
    const p: Q4RowInvParams = .{
        .m_dim = v.dims.m,
        .n_dim = v.dims.n,
        .k_dim = v.dims.k,
    };
    const grid: [3]u32 = .{ v.dims.m, (v.dims.n + 7) / 8, 1 };
    const tg: [3]u32 = .{ 64, 1, 1 };
    const bundle = kernelBundle(v.dims.dtype);

    const pso = if (comptime require_fc) blk: {
        const fc = try buildQ4RowInvFnConstants(v.dims.n, v.dims.k);
        break :blk try fusion.params.requireAndBindSpecialized(root, dev, cache, enc, v.ticket(), bundle, &fc, &p);
    } else blk: {
        const pso_rt = try cache.getOrCompileBundle(dev, bundle);
        try enc.bindPipeline(v.ticket(), pso_rt);
        try enc.setValue(Q4RowInvParams, &p, comptime paramsSlot(root));
        break :blk pso_rt;
    };
    if (pso.max_tg_threads < 64) {
        return error.OccupancyFloorViolated;
    }

    try enc.setTensorReadOnly(spec.x_in, comptime bufSlot(root, "x_in"));
    try enc.setTensorReadOnly(spec.w_q, comptime bufSlot(root, "w_q"));
    try enc.setTensorReadOnly(spec.scales, comptime bufSlot(root, "scales"));
    try enc.setTensorReadOnly(spec.biases, comptime bufSlot(root, "biases"));
    try enc.setTensor(spec.y_out, comptime bufSlot(root, "y_out"));
    try enc.launchThreadgroups(v.ticket(), grid, tg);
    return .{ .grid = grid, .tg = tg, .max_tg_threads = pso.max_tg_threads };
}

fn encodeImpl(
    comptime require_fc: bool,
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: Q4RowInvSpec,
) DispatchError!DispatchResult {
    const facts: op_contract.Facts(Arg) = .init(.{
        .x_in = spec.x_in.facts(),
        .w_q = spec.w_q.facts(),
        .scales = spec.scales.facts(),
        .biases = spec.biases.facts(),
        .y_out = spec.y_out.facts(),
    });
    const v = try op_contract.validate(&CONTRACT, .metal, &facts, {});
    return switch (v.dims.dtype) {
        .bf16 => encodeForRoot(graphs.graph_nax_bf16_q4_g64_row_inv_bf16.single, require_fc, dev, cache, enc, v, spec),
        .f16 => encodeForRoot(graphs.graph_nax_bf16_q4_g64_row_inv_f16.single, require_fc, dev, cache, enc, v, spec),
        .f32 => encodeForRoot(graphs.graph_nax_bf16_q4_g64_row_inv_f32.single, require_fc, dev, cache, enc, v, spec),
    };
}

/// Encodes unspecialized runtime-Params `Q4G64RowInvariantGemvCore`.
pub fn encode(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: Q4RowInvSpec,
) DispatchError!DispatchResult {
    return encodeImpl(false, dev, cache, enc, spec);
}

/// Fail-closed request-path dispatch for prewarmed `(n_dim, k_dim)`-specialized
/// `Q4G64RowInvariantGemvCore`. Returns `Error.PipelineNotPrepared` if missing; never falls back.
pub fn encodeFc(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: Q4RowInvSpec,
) DispatchError!DispatchResult {
    return encodeImpl(true, dev, cache, enc, spec);
}
