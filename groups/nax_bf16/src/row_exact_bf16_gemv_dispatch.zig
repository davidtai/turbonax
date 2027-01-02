// SPDX-License-Identifier: Apache-2.0
//! Fail-closed OpContract dispatcher for `RowExactBf16GemvCore` (`Y[M, N] = X[M, K] @ W[N, K]^T`,
//! `M = 1..16`, `K % 128 == 0`, 0-ULP `M = 1` vs `M = 2..16` and 0-ULP vs Stock MLX `M = 1`
//! MoE router GEMV).

const std = @import("std");
const qs = @import("quicksilver");
const fusion = @import("quickgroup_fusion");
const gen = @import("turbonax_fusion_generated");
const rg = @import("row_exact_bf16_gemv_graphs.zig");
const kernelRowsForM = @import("row_exact_qmv_dispatch.zig").kernelRowsForM;

const op_contract = qs.op_contract;

pub const RowExactBf16Params = rg.RowExactBf16Params;

pub const DispatchResult = struct {
    grid: [3]u32,
    tg: [3]u32,
    max_tg_threads: u32,
};

pub const DispatchError = qs.Error || op_contract.Error || error{
    OccupancyFloorViolated,
};

pub const Route = enum(u8) { metal };

/// Single-owner contract row ceiling for `encodeRowExactBf16Gemv` (`1..16` rows).
pub const MAX_ROWS: u32 = 16;

pub const Spec = struct {
    x_in: qs.Tensor, // [M, K] bf16 (M in 1..16, K % 128 == 0)
    w_nk: qs.Tensor, // [N, K] bf16
    y_out: qs.Tensor, // [M, N] bf16
};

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

pub fn allServedBundles() []const qs.KernelBundle {
    const S = struct {
        const list = [_]qs.KernelBundle{
            .{ .fn_name_z = gen.nax_bf16_row_exact_bf16_dot1_bf16_metal_fn, .msl_source = gen.nax_bf16_row_exact_bf16_dot1_bf16_metal_msl, .math_mode = gen.nax_bf16_row_exact_bf16_dot1_bf16_metal_math_mode },
            .{ .fn_name_z = gen.nax_bf16_row_exact_bf16_splitk8_bf16_metal_fn, .msl_source = gen.nax_bf16_row_exact_bf16_splitk8_bf16_metal_msl, .math_mode = gen.nax_bf16_row_exact_bf16_splitk8_bf16_metal_math_mode },
            .{ .fn_name_z = gen.nax_bf16_row_exact_bf16_r1_rps1_bf16_metal_fn, .msl_source = gen.nax_bf16_row_exact_bf16_r1_rps1_bf16_metal_msl, .math_mode = gen.nax_bf16_row_exact_bf16_r1_rps1_bf16_metal_math_mode },
            .{ .fn_name_z = gen.nax_bf16_row_exact_bf16_r1_rps4_bf16_metal_fn, .msl_source = gen.nax_bf16_row_exact_bf16_r1_rps4_bf16_metal_msl, .math_mode = gen.nax_bf16_row_exact_bf16_r1_rps4_bf16_metal_math_mode },
            .{ .fn_name_z = gen.nax_bf16_row_exact_bf16_r2_rps4_bf16_metal_fn, .msl_source = gen.nax_bf16_row_exact_bf16_r2_rps4_bf16_metal_msl, .math_mode = gen.nax_bf16_row_exact_bf16_r2_rps4_bf16_metal_math_mode },
            .{ .fn_name_z = gen.nax_bf16_row_exact_bf16_r4_rps4_bf16_metal_fn, .msl_source = gen.nax_bf16_row_exact_bf16_r4_rps4_bf16_metal_msl, .math_mode = gen.nax_bf16_row_exact_bf16_r4_rps4_bf16_metal_math_mode },
            .{ .fn_name_z = gen.nax_bf16_row_exact_bf16_r5_rps2_bf16_metal_fn, .msl_source = gen.nax_bf16_row_exact_bf16_r5_rps2_bf16_metal_msl, .math_mode = gen.nax_bf16_row_exact_bf16_r5_rps2_bf16_metal_math_mode },
            .{ .fn_name_z = gen.nax_bf16_row_exact_bf16_r6_rps2_bf16_metal_fn, .msl_source = gen.nax_bf16_row_exact_bf16_r6_rps2_bf16_metal_msl, .math_mode = gen.nax_bf16_row_exact_bf16_r6_rps2_bf16_metal_math_mode },
            .{ .fn_name_z = gen.nax_bf16_row_exact_bf16_r7_rps2_bf16_metal_fn, .msl_source = gen.nax_bf16_row_exact_bf16_r7_rps2_bf16_metal_msl, .math_mode = gen.nax_bf16_row_exact_bf16_r7_rps2_bf16_metal_math_mode },
            .{ .fn_name_z = gen.nax_bf16_row_exact_bf16_r8_rps2_bf16_metal_fn, .msl_source = gen.nax_bf16_row_exact_bf16_r8_rps2_bf16_metal_msl, .math_mode = gen.nax_bf16_row_exact_bf16_r8_rps2_bf16_metal_math_mode },
        };
    };
    return &S.list;
}

const Arg = enum(u8) { x_in, w_nk, y_out };
const Dims = struct { m: u32, n: u32, k: u32 };

fn validateDims(facts: *const op_contract.Facts(Arg), _: void) op_contract.Error!op_contract.Need(Arg, Dims) {
    const xf = facts.get(.x_in) orelse return error.InvalidShape;
    const wf = facts.get(.w_nk) orelse return error.InvalidShape;
    const yf = facts.get(.y_out) orelse return error.InvalidShape;

    const m = try op_contract.checkedPosDimU32(xf.shape[0]);
    const k = try op_contract.checkedPosDimU32(xf.shape[1]);
    const n = try op_contract.checkedPosDimU32(wf.shape[0]);
    if (m > MAX_ROWS or k < 128 or (k % 128) != 0 or k > (1 << 27)) return error.InvalidShape;
    if (wf.shape[1] != k) return error.InvalidShape;
    if (yf.shape[0] != m or yf.shape[1] != n) return error.InvalidShape;

    const mk = try op_contract.checkedMulU64(m, k);
    const nk = try op_contract.checkedMulU64(n, k);
    const mn = try op_contract.checkedMulU64(m, n);
    return .{
        .dims = .{ .m = m, .n = n, .k = k },
        .elems = .init(.{ .x_in = mk, .w_nk = nk, .y_out = mn }),
    };
}

const CONTRACT: op_contract.OpContract(Arg, Route, void, Dims) = .{
    .args = .init(.{
        .x_in = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .w_nk = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .y_out = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
    }),
    .kernels = .init(.{ .metal = &.{
        gen.nax_bf16_row_exact_bf16_dot1_bf16_metal_fn,
        gen.nax_bf16_row_exact_bf16_splitk8_bf16_metal_fn,
        gen.nax_bf16_row_exact_bf16_r1_rps1_bf16_metal_fn,
        gen.nax_bf16_row_exact_bf16_r1_rps4_bf16_metal_fn,
        gen.nax_bf16_row_exact_bf16_r2_rps4_bf16_metal_fn,
        gen.nax_bf16_row_exact_bf16_r4_rps4_bf16_metal_fn,
        gen.nax_bf16_row_exact_bf16_r5_rps2_bf16_metal_fn,
        gen.nax_bf16_row_exact_bf16_r6_rps2_bf16_metal_fn,
        gen.nax_bf16_row_exact_bf16_r7_rps2_bf16_metal_fn,
        gen.nax_bf16_row_exact_bf16_r8_rps2_bf16_metal_fn,
    } }),
    .dims = validateDims,
};

fn launch(
    comptime root: fusion.tree.Root,
    comptime rows_per_tg: u32,
    comptime rps: u32,
    bundle: qs.KernelBundle,
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    v: anytype,
    spec: Spec,
) DispatchError!DispatchResult {
    const pso = try cache.getOrCompileBundle(dev, bundle);
    if (pso.max_tg_threads < 64) return error.OccupancyFloorViolated;
    const p: RowExactBf16Params = .{ .m_dim = v.dims.m, .n_dim = v.dims.n, .k_dim = v.dims.k };
    const grid: [3]u32 = .{ 1, ceilDiv(v.dims.m, rows_per_tg), ceilDiv(v.dims.n, 2 * rps) };
    const tg: [3]u32 = .{ 32, 2, 1 };
    try enc.bindPipeline(v.ticket(), pso);
    try enc.setTensorReadOnly(spec.x_in, comptime bufSlot(root, "x_in"));
    try enc.setTensorReadOnly(spec.w_nk, comptime bufSlot(root, "w_nk"));
    try enc.setTensor(spec.y_out, comptime bufSlot(root, "y_out"));
    try enc.setValue(RowExactBf16Params, &p, comptime paramsSlot(root));
    try enc.launchThreadgroups(v.ticket(), grid, tg);
    return .{ .grid = grid, .tg = tg, .max_tg_threads = pso.max_tg_threads };
}

fn launchDot1(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    v: anytype,
    spec: Spec,
) DispatchError!DispatchResult {
    const root = rg.graph_bf16_dot1.single;
    const pso = try cache.getOrCompileBundle(dev, .{
        .fn_name_z = gen.nax_bf16_row_exact_bf16_dot1_bf16_metal_fn,
        .msl_source = gen.nax_bf16_row_exact_bf16_dot1_bf16_metal_msl,
        .math_mode = gen.nax_bf16_row_exact_bf16_dot1_bf16_metal_math_mode,
    });
    if (pso.max_tg_threads < 512) return error.OccupancyFloorViolated;
    const p: RowExactBf16Params = .{ .m_dim = v.dims.m, .n_dim = v.dims.n, .k_dim = v.dims.k };
    const grid: [3]u32 = .{ 1, v.dims.m, 1 };
    const tg: [3]u32 = .{ 512, 1, 1 };
    try enc.bindPipeline(v.ticket(), pso);
    try enc.setTensorReadOnly(spec.x_in, comptime bufSlot(root, "x_in"));
    try enc.setTensorReadOnly(spec.w_nk, comptime bufSlot(root, "w_nk"));
    try enc.setTensor(spec.y_out, comptime bufSlot(root, "y_out"));
    try enc.setValue(RowExactBf16Params, &p, comptime paramsSlot(root));
    try enc.launchThreadgroups(v.ticket(), grid, tg);
    return .{ .grid = grid, .tg = tg, .max_tg_threads = pso.max_tg_threads };
}

fn launchSplitK8(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    v: anytype,
    spec: Spec,
) DispatchError!DispatchResult {
    const root = rg.graph_bf16_splitk8.single;
    const pso = try cache.getOrCompileBundle(dev, .{
        .fn_name_z = gen.nax_bf16_row_exact_bf16_splitk8_bf16_metal_fn,
        .msl_source = gen.nax_bf16_row_exact_bf16_splitk8_bf16_metal_msl,
        .math_mode = gen.nax_bf16_row_exact_bf16_splitk8_bf16_metal_math_mode,
    });
    if (pso.max_tg_threads < 256) return error.OccupancyFloorViolated;
    const p: RowExactBf16Params = .{ .m_dim = v.dims.m, .n_dim = v.dims.n, .k_dim = v.dims.k };
    const grid: [3]u32 = .{ 1, v.dims.m, v.dims.n };
    const tg: [3]u32 = .{ 32, 8, 1 };
    try enc.bindPipeline(v.ticket(), pso);
    try enc.setTensorReadOnly(spec.x_in, comptime bufSlot(root, "x_in"));
    try enc.setTensorReadOnly(spec.w_nk, comptime bufSlot(root, "w_nk"));
    try enc.setTensor(spec.y_out, comptime bufSlot(root, "y_out"));
    try enc.setValue(RowExactBf16Params, &p, comptime paramsSlot(root));
    try enc.launchThreadgroups(v.ticket(), grid, tg);
    return .{ .grid = grid, .tg = tg, .max_tg_threads = pso.max_tg_threads };
}

fn launchR1Rps1(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    v: anytype,
    spec: Spec,
) DispatchError!DispatchResult {
    const root = rg.graph_bf16_r1_rps1.single;
    const pso = try cache.getOrCompileBundle(dev, .{
        .fn_name_z = gen.nax_bf16_row_exact_bf16_r1_rps1_bf16_metal_fn,
        .msl_source = gen.nax_bf16_row_exact_bf16_r1_rps1_bf16_metal_msl,
        .math_mode = gen.nax_bf16_row_exact_bf16_r1_rps1_bf16_metal_math_mode,
    });
    if (pso.max_tg_threads < 32) return error.OccupancyFloorViolated;
    const p: RowExactBf16Params = .{ .m_dim = v.dims.m, .n_dim = v.dims.n, .k_dim = v.dims.k };
    const grid: [3]u32 = .{ v.dims.n, 1, 1 };
    const tg: [3]u32 = .{ 32, 1, 1 };
    try enc.bindPipeline(v.ticket(), pso);
    try enc.setTensorReadOnly(spec.x_in, comptime bufSlot(root, "x_in"));
    try enc.setTensorReadOnly(spec.w_nk, comptime bufSlot(root, "w_nk"));
    try enc.setTensor(spec.y_out, comptime bufSlot(root, "y_out"));
    try enc.setValue(RowExactBf16Params, &p, comptime paramsSlot(root));
    try enc.launchThreadgroups(v.ticket(), grid, tg);
    return .{ .grid = grid, .tg = tg, .max_tg_threads = pso.max_tg_threads };
}

/// Encodes row-exact dense BF16 GEMV (`M = 1..16`, `K % 128 == 0`, 0-ULP across `M = 1..16`
/// and 0-ULP vs Stock MLX `bf16GemmNt(M = 1)` for both `K >= 16 * N` and `K < 16 * N`).
pub fn encodeRowExactBf16Gemv(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: Spec,
) DispatchError!DispatchResult {
    const facts: op_contract.Facts(Arg) = .init(.{
        .x_in = spec.x_in.facts(),
        .w_nk = spec.w_nk.facts(),
        .y_out = spec.y_out.facts(),
    });
    const v = try op_contract.validate(&CONTRACT, .metal, &facts, {});
    // Match Stock MLX `bf16GemmNt(M = 1)` dispatch (`ops.zig:735,670`):
    //   - `N == 1`: exact `qs_bf16_mlx_dot_product_bf16` reduction (16 SGs, 512 threads).
    //   - `N > 1 && K >= 16 * N`: exact `bm1_bn8` split-K reduction (8 SGs, 256 threads).
    //   - `N > 1 && K < 16 * N`: exact `bm4_bn1` reduction:
    //       * `M == 1 && N <= 512` (8B-aligned `x_in`/`w_nk`): `R1Rps1` (1 SG, 32 threads,
    //         `grid = (N, 1, 1)` -> 256 TGs for `N = 256` MoE router).
    //       * Otherwise: the kernel of `kernelRowsForM(.bf16, M)` (2 SGs, 64 threads).
    if (v.dims.n == 1) {
        return launchDot1(dev, cache, enc, v, spec);
    }
    if (@as(u64, v.dims.k) >= 16 * @as(u64, v.dims.n)) {
        return launchSplitK8(dev, cache, enc, v, spec);
    }
    if (v.dims.m == 1) {
        if (v.dims.n <= 512 and (spec.x_in.byteOffset() % 8) == 0 and (spec.w_nk.byteOffset() % 8) == 0) {
            return launchR1Rps1(dev, cache, enc, v, spec);
        }
        return launch(rg.graph_bf16_r1_rps4.single, 1, 4, .{
            .fn_name_z = gen.nax_bf16_row_exact_bf16_r1_rps4_bf16_metal_fn,
            .msl_source = gen.nax_bf16_row_exact_bf16_r1_rps4_bf16_metal_msl,
            .math_mode = gen.nax_bf16_row_exact_bf16_r1_rps4_bf16_metal_math_mode,
        }, dev, cache, enc, v, spec);
    }
    if (v.dims.m == 2) {
        return launch(rg.graph_bf16_r2_rps4.single, 2, 4, .{
            .fn_name_z = gen.nax_bf16_row_exact_bf16_r2_rps4_bf16_metal_fn,
            .msl_source = gen.nax_bf16_row_exact_bf16_r2_rps4_bf16_metal_msl,
            .math_mode = gen.nax_bf16_row_exact_bf16_r2_rps4_bf16_metal_math_mode,
        }, dev, cache, enc, v, spec);
    }
    return switch (kernelRowsForM(.bf16, v.dims.m)) {
        4 => launch(rg.graph_bf16_r4_rps4.single, 4, 4, .{
            .fn_name_z = gen.nax_bf16_row_exact_bf16_r4_rps4_bf16_metal_fn,
            .msl_source = gen.nax_bf16_row_exact_bf16_r4_rps4_bf16_metal_msl,
            .math_mode = gen.nax_bf16_row_exact_bf16_r4_rps4_bf16_metal_math_mode,
        }, dev, cache, enc, v, spec),
        5 => launch(rg.graph_bf16_r5_rps2.single, 5, 2, .{
            .fn_name_z = gen.nax_bf16_row_exact_bf16_r5_rps2_bf16_metal_fn,
            .msl_source = gen.nax_bf16_row_exact_bf16_r5_rps2_bf16_metal_msl,
            .math_mode = gen.nax_bf16_row_exact_bf16_r5_rps2_bf16_metal_math_mode,
        }, dev, cache, enc, v, spec),
        6 => launch(rg.graph_bf16_r6_rps2.single, 6, 2, .{
            .fn_name_z = gen.nax_bf16_row_exact_bf16_r6_rps2_bf16_metal_fn,
            .msl_source = gen.nax_bf16_row_exact_bf16_r6_rps2_bf16_metal_msl,
            .math_mode = gen.nax_bf16_row_exact_bf16_r6_rps2_bf16_metal_math_mode,
        }, dev, cache, enc, v, spec),
        7 => launch(rg.graph_bf16_r7_rps2.single, 7, 2, .{
            .fn_name_z = gen.nax_bf16_row_exact_bf16_r7_rps2_bf16_metal_fn,
            .msl_source = gen.nax_bf16_row_exact_bf16_r7_rps2_bf16_metal_msl,
            .math_mode = gen.nax_bf16_row_exact_bf16_r7_rps2_bf16_metal_math_mode,
        }, dev, cache, enc, v, spec),
        else => launch(rg.graph_bf16_r8_rps2.single, 8, 2, .{
            .fn_name_z = gen.nax_bf16_row_exact_bf16_r8_rps2_bf16_metal_fn,
            .msl_source = gen.nax_bf16_row_exact_bf16_r8_rps2_bf16_metal_msl,
            .math_mode = gen.nax_bf16_row_exact_bf16_r8_rps2_bf16_metal_math_mode,
        }, dev, cache, enc, v, spec),
    };
}

comptime {
    for (rg.ALL_GRAPHS) |g| {
        const abi = fusion.params.deriveRootAbiLayout(g.single, .metal);
        if (abi.params_size != @sizeOf(RowExactBf16Params)) {
            @compileError("RowExactBf16Params ABI size mismatch");
        }
    }
}
