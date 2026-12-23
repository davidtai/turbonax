// SPDX-License-Identifier: Apache-2.0
//! Fail-closed Quicksilver CBC runtime dispatch for `turbonax-nax-bf16` dense NT matmul
//! (`Y[M, N] = X[M, K] @ W[N, K]^T`, all BF16, f32 NAX accumulation).
//!
//! Covers `in_proj_ab` (`N=64, K=2048`), `ple_proj` (`N=256, K=2048`), and any BF16 NT linear
//! within single-owner domain bounds (`MIN_M..MAX_M`, `MIN_N..MAX_N`, `MIN_K..MAX_K` `% ALIGN_K == 0`):
//!   - `M <= NARROW_MAX_M` (`1..16`): `nax_bf16_gemm_nt_bm16_bf16` (`BM=16, BN=64, NSG=4, SWZ=0`)
//!   - `M > NARROW_MAX_M` (`17..65536`): `nax_bf16_gemm_nt_bm64_bf16` (`BM=64, BN=64, NSG=4, SWZ=3`)

const std = @import("std");
const qs = @import("quicksilver");
const fusion = @import("quickgroup_fusion");
const fusion_gen = @import("turbonax_fusion_generated");
const graphs = @import("graphs.zig");

const op_contract = qs.op_contract;

pub const SIMD_WIDTH: u32 = 32;
pub const NSG_TILE: u32 = graphs.NSG_TILE;
pub const BM_NARROW: u32 = graphs.BM_NARROW;
pub const BM_DENSE: u32 = graphs.BM_DENSE;
pub const BN_TILE: u32 = graphs.BN_TILE;
pub const SWZ_DENSE: u32 = graphs.SWZ_DENSE;

pub const ServedShape = graphs.ServedShape;
pub const SERVED_SHAPES = graphs.SERVED_SHAPES;
pub const MIN_M: u32 = graphs.MIN_M;
pub const NARROW_MAX_M: u32 = graphs.NARROW_MAX_M;
pub const MAX_M: u32 = graphs.MAX_M;
pub const ALIGN_K: u32 = graphs.ALIGN_K;

pub fn isServedShape(n: u32, k: u32) bool {
    inline for (SERVED_SHAPES) |sh| {
        if (sh.n == n and sh.k == k) return true;
    }
    return false;
}

pub const CoreKind = enum(u8) {
    narrow_bm16 = 0,
    dense_bm64 = 1,
};

pub const PsoMetrics = struct {
    max_total_threads_per_threadgroup: u32,
    thread_execution_width: u32,
    static_tg_memory_bytes: u32,
};

pub const OccupancyError = error{
    OccupancyFloorFailed,
    ThreadgroupSramExceeded,
};

pub const DispatchError = qs.Error || OccupancyError;

pub const DispatchResult = struct {
    graph_name: []const u8,
    core: CoreKind,
    grid: [3]u32,
    tg: [3]u32,
    metrics: PsoMetrics,
};

pub const Route = enum(u8) { metal = 0 };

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

pub const Bf16DenseSpec = struct {
    /// BF16 activations `[M, K]`, row-contiguous.
    x_in: qs.Tensor,
    /// BF16 weights `[N, K]`, row-contiguous (NT layout).
    w_in: qs.Tensor,
    /// BF16 output `[M, N]`, row-contiguous, non-aliasing.
    y_out: qs.Tensor,
};

pub const Bf16DenseArg = enum(u8) { x_in, w_in, y_out };

pub const Bf16DenseDims = struct {
    m: u32,
    n: u32,
    k: u32,
};

fn validateBf16DenseDims(
    facts: *const op_contract.Facts(Bf16DenseArg),
    _: void,
) op_contract.Error!op_contract.Need(Bf16DenseArg, Bf16DenseDims) {
    const xf = facts.get(.x_in) orelse return error.InvalidShape;
    const wf = facts.get(.w_in) orelse return error.InvalidShape;
    const yf = facts.get(.y_out) orelse return error.InvalidShape;

    const m = try op_contract.checkedPosDimU32(xf.shape[0]);
    const k = try op_contract.checkedPosDimU32(xf.shape[1]);
    const n = try op_contract.checkedPosDimU32(wf.shape[0]);

    if (m < MIN_M or m > MAX_M) return error.InvalidShape;
    if (!isServedShape(n, k)) return error.InvalidShape;

    if (wf.shape[1] != xf.shape[1]) return error.InvalidShape;
    if (yf.shape[0] != xf.shape[0] or yf.shape[1] != wf.shape[0]) return error.InvalidShape;

    return .{
        .dims = .{ .m = m, .n = n, .k = k },
        .elems = .init(.{
            .x_in = try op_contract.checkedMulU64(m, k),
            .w_in = try op_contract.checkedMulU64(n, k),
            .y_out = try op_contract.checkedMulU64(m, n),
        }),
    };
}

const BF16_METAL_KERNELS = [_][:0]const u8{
    fusion_gen.nax_bf16_gemm_nt_bm16_bf16_metal_fn,
    fusion_gen.nax_bf16_gemm_nt_bm64_bf16_metal_fn,
};

pub const BF16_DENSE_CONTRACT: op_contract.OpContract(Bf16DenseArg, Route, void, Bf16DenseDims) = .{
    .args = .init(.{
        .x_in = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .w_in = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .y_out = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
    }),
    .kernels = .init(.{
        .metal = &BF16_METAL_KERNELS,
    }),
    .dims = validateBf16DenseDims,
};

pub fn selectCore(m: u32) CoreKind {
    return if (m <= NARROW_MAX_M) .narrow_bm16 else .dense_bm64;
}

fn bundleForCore(core: CoreKind) qs.KernelBundle {
    return switch (core) {
        .narrow_bm16 => .{
            .fn_name_z = fusion_gen.nax_bf16_gemm_nt_bm16_bf16_metal_fn,
            .msl_source = fusion_gen.nax_bf16_gemm_nt_bm16_bf16_metal_msl,
            .math_mode = fusion_gen.nax_bf16_gemm_nt_bm16_bf16_metal_math_mode,
        },
        .dense_bm64 => .{
            .fn_name_z = fusion_gen.nax_bf16_gemm_nt_bm64_bf16_metal_fn,
            .msl_source = fusion_gen.nax_bf16_gemm_nt_bm64_bf16_metal_msl,
            .math_mode = fusion_gen.nax_bf16_gemm_nt_bm64_bf16_metal_math_mode,
        },
    };
}

fn graphNameFromBundle(bundle: qs.KernelBundle) []const u8 {
    const fn_name: []const u8 = bundle.fn_name_z;
    const prefix = "qs_fus__";
    return if (std.mem.startsWith(u8, fn_name, prefix)) fn_name[prefix.len..] else fn_name;
}

/// Encodes `y_out[M, N] = x_in[M, K] @ w_in[N, K]^T` using `narrow_bm16` (`M <= 16`) or `dense_bm64` (`M > 16`).
pub fn encodeBf16Dense(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: Bf16DenseSpec,
) DispatchError!DispatchResult {
    const m_raw = spec.x_in.shape[0];
    const core: CoreKind = if (m_raw > 0 and @as(u32, @intCast(m_raw)) <= NARROW_MAX_M) .narrow_bm16 else .dense_bm64;
    return encodeBf16DenseForCore(core, dev, cache, enc, spec);
}

/// Encodes `y_out[M, N] = x_in[M, K] @ w_in[N, K]^T` with an explicit core choice.
pub fn encodeBf16DenseForCore(
    core: CoreKind,
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: Bf16DenseSpec,
) DispatchError!DispatchResult {
    if (dev.vt.kind != .metal or !dev.info.supportsNax()) return error.UnsupportedOperation;
    const facts: op_contract.Facts(Bf16DenseArg) = .init(.{
        .x_in = spec.x_in.facts(),
        .w_in = spec.w_in.facts(),
        .y_out = spec.y_out.facts(),
    });
    const v = try op_contract.validate(&BF16_DENSE_CONTRACT, .metal, &facts, {});
    const bundle = bundleForCore(core);
    const pso = try cache.getOrCompileBundle(dev, bundle);
    const metrics: PsoMetrics = .{
        .max_total_threads_per_threadgroup = pso.max_tg_threads,
        .thread_execution_width = pso.simd_width,
        .static_tg_memory_bytes = 0,
    };
    if (metrics.thread_execution_width != SIMD_WIDTH) return error.OccupancyFloorFailed;
    if (metrics.max_total_threads_per_threadgroup < SIMD_WIDTH * NSG_TILE) return error.OccupancyFloorFailed;

    const root = graphs.graph_nax_bf16_gemm_nt_bm16_bf16.single;
    const p: graphs.Bf16GemmParams = .{
        .m_dim = v.dims.m,
        .n_dim = v.dims.n,
        .k_dim = v.dims.k,
    };
    const grid: [3]u32 = switch (core) {
        .narrow_bm16 => .{ ceilDiv(v.dims.n, BN_TILE), ceilDiv(v.dims.m, BM_NARROW), 1 },
        .dense_bm64 => .{ ceilDiv(v.dims.m, BM_DENSE) * ceilDiv(v.dims.n, BN_TILE), 1, 1 },
    };
    const tg: [3]u32 = .{ SIMD_WIDTH, NSG_TILE, 1 };

    try enc.bindPipeline(v.ticket(), pso);
    try enc.setTensorReadOnly(spec.x_in, comptime bufSlot(root, "x_in"));
    try enc.setTensorReadOnly(spec.w_in, comptime bufSlot(root, "w_in"));
    try enc.setTensor(spec.y_out, comptime bufSlot(root, "y_out"));
    try enc.setValue(graphs.Bf16GemmParams, &p, comptime paramsSlot(root));
    try enc.launchThreadgroups(v.ticket(), grid, tg);
    return .{
        .graph_name = graphNameFromBundle(bundle),
        .core = core,
        .grid = grid,
        .tg = tg,
        .metrics = metrics,
    };
}

pub fn makeFakeFacts(shape: []const usize, dtype: op_contract.DType, buf_id: usize) op_contract.ArgFacts {
    var sh: [op_contract.MAX_DIMS]i32 = @splat(0);
    var st: [op_contract.MAX_DIMS]i64 = @splat(0);
    var stride: i64 = 1;
    var i: usize = shape.len;
    while (i > 0) {
        i -= 1;
        sh[i] = @intCast(shape[i]);
        st[i] = stride;
        stride *= @as(i64, @intCast(shape[i]));
    }
    return .{
        .dtype = dtype,
        .ndim = @intCast(shape.len),
        .shape = sh,
        .strides = st,
        .buffer_id = buf_id,
        .byte_offset = 0,
    };
}

test "nax_bf16/dispatch: comptime ABI slots and fail-closed single-owner domain bounds" {
    inline for (graphs.GRAPHS) |entry| {
        const root = entry.graph.single;
        try std.testing.expectEqual(@as(u32, 0), comptime bufSlot(root, "x_in"));
        try std.testing.expectEqual(@as(u32, 1), comptime bufSlot(root, "w_in"));
        try std.testing.expectEqual(@as(u32, 2), comptime bufSlot(root, "y_out"));
        try std.testing.expectEqual(@as(u32, 3), comptime paramsSlot(root));
    }

    // Core routing boundary around NARROW_MAX_M.
    try std.testing.expectEqual(CoreKind.narrow_bm16, selectCore(MIN_M));
    try std.testing.expectEqual(CoreKind.narrow_bm16, selectCore(NARROW_MAX_M));
    try std.testing.expectEqual(CoreKind.dense_bm64, selectCore(NARROW_MAX_M + 1));
    try std.testing.expectEqual(CoreKind.dense_bm64, selectCore(MAX_M));

    // Valid single-owner domain table shapes across MIN_M..MAX_M.
    for (SERVED_SHAPES) |sh| {
        for ([_]usize{ MIN_M, NARROW_MAX_M, NARROW_MAX_M + 1, 1279, 17724, MAX_M }) |m| {
            const facts: op_contract.Facts(Bf16DenseArg) = .init(.{
                .x_in = makeFakeFacts(&.{ m, sh.k }, .bfloat16, 1),
                .w_in = makeFakeFacts(&.{ sh.n, sh.k }, .bfloat16, 2),
                .y_out = makeFakeFacts(&.{ m, sh.n }, .bfloat16, 3),
            });
            const v = try op_contract.validate(&BF16_DENSE_CONTRACT, .metal, &facts, {});
            try std.testing.expectEqual(@as(u32, @intCast(m)), v.dims.m);
            try std.testing.expectEqual(sh.n, v.dims.n);
            try std.testing.expectEqual(sh.k, v.dims.k);
        }
    }

    // Fail-closed boundary refusals derived directly from single-owner constants & SERVED_SHAPES.
    const sh0 = SERVED_SHAPES[0];
    for ([_]usize{ MIN_M - 1, MAX_M + 1 }) |bad_m| {
        const facts: op_contract.Facts(Bf16DenseArg) = .init(.{
            .x_in = makeFakeFacts(&.{ bad_m, sh0.k }, .bfloat16, 1),
            .w_in = makeFakeFacts(&.{ sh0.n, sh0.k }, .bfloat16, 2),
            .y_out = makeFakeFacts(&.{ bad_m, sh0.n }, .bfloat16, 3),
        });
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&BF16_DENSE_CONTRACT, .metal, &facts, {}));
    }
    for ([_]usize{ 0, sh0.n - 1, sh0.n + 1, 512 }) |bad_n| {
        const facts: op_contract.Facts(Bf16DenseArg) = .init(.{
            .x_in = makeFakeFacts(&.{ MIN_M, sh0.k }, .bfloat16, 1),
            .w_in = makeFakeFacts(&.{ bad_n, sh0.k }, .bfloat16, 2),
            .y_out = makeFakeFacts(&.{ MIN_M, bad_n }, .bfloat16, 3),
        });
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&BF16_DENSE_CONTRACT, .metal, &facts, {}));
    }
    for ([_]usize{ 0, sh0.k - ALIGN_K, sh0.k + ALIGN_K }) |bad_k| {
        const facts: op_contract.Facts(Bf16DenseArg) = .init(.{
            .x_in = makeFakeFacts(&.{ MIN_M, bad_k }, .bfloat16, 1),
            .w_in = makeFakeFacts(&.{ sh0.n, bad_k }, .bfloat16, 2),
            .y_out = makeFakeFacts(&.{ MIN_M, sh0.n }, .bfloat16, 3),
        });
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&BF16_DENSE_CONTRACT, .metal, &facts, {}));
    }
    // Fail-closed dtype and shape mismatch refusals.
    for ([_]op_contract.DType{ .float32, .float16, .int8 }) |bad_dt| {
        const facts: op_contract.Facts(Bf16DenseArg) = .init(.{
            .x_in = makeFakeFacts(&.{ 4, 2048 }, bad_dt, 1),
            .w_in = makeFakeFacts(&.{ 64, 2048 }, .bfloat16, 2),
            .y_out = makeFakeFacts(&.{ 4, 64 }, .bfloat16, 3),
        });
        try std.testing.expectError(error.InvalidDType, op_contract.validate(&BF16_DENSE_CONTRACT, .metal, &facts, {}));
    }
    {
        const facts: op_contract.Facts(Bf16DenseArg) = .init(.{
            .x_in = makeFakeFacts(&.{ 4, 2048 }, .bfloat16, 1),
            .w_in = makeFakeFacts(&.{ 64, 1024 }, .bfloat16, 2),
            .y_out = makeFakeFacts(&.{ 4, 64 }, .bfloat16, 3),
        });
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&BF16_DENSE_CONTRACT, .metal, &facts, {}));
    }
}
