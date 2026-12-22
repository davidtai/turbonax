// SPDX-License-Identifier: Apache-2.0
//! Fail-closed Quicksilver CBC runtime dispatch for `turbonax-nax-int8` PR 1 (`hint8_gemv`).
//!
//! Refuses any `M` (`BM`) not compiled (`M not in {1, 2, 3, 4}`), any `N` outside the
//! compiled `nsg4`/`fast3` regime (`N == 0` or `N >= 65536`; `N >= 65536` belongs to the
//! unported `fast1` `RPT=2` regime), any `K` not a positive multiple of `256`, wrong dtypes,
//! non-contiguous layouts, under-sized extents, or aliasing output buffers.

const std = @import("std");
const qs = @import("quicksilver");
const fusion = @import("quickgroup_fusion");
const fusion_gen = @import("turbonax_fusion_generated");
const graphs = @import("graphs.zig");

const op_contract = qs.op_contract;

pub const SIMD_WIDTH: u32 = 32;
pub const GEMV_NSG: u32 = 4;
pub const GEMV_BN: u32 = 8;
pub const GEMV_FG: u32 = 256;
pub const MAX_COMPILED_BM: u32 = 12;
/// Served `fast3`/`nsg4` regime ceiling (`N >= 65536` dispatches `fast1` RPT=2 in v1, unported in PR 1).
pub const MAX_SERVED_NSG4_N: u32 = 65535;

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

pub const GemvSpec = struct {
    /// Pre-rotated BF16 activations `[M, K]`, row-contiguous. `M` must be in `{1, 2, 3, 4}`.
    x_in: qs.Tensor,
    /// Quantized INT8 weights `[N, K]`, row-contiguous. `1 <= N <= 65535`, `K % 256 == 0`.
    w_q: qs.Tensor,
    /// Per-256-block FP32 weight scales `[K / 256, N]`, row-contiguous.
    w_s: qs.Tensor,
    /// BF16 output `[M, N]`, row-contiguous, non-aliasing.
    y_out: qs.Tensor,
};

pub const GemvArg = enum(u8) { x_in, w_q, w_s, y_out };

const GemvDims = struct {
    m: u32,
    n: u32,
    k: u32,
};

fn validateGemvDims(facts: *const op_contract.Facts(GemvArg), _: void) op_contract.Error!op_contract.Need(GemvArg, GemvDims) {
    const xf = facts.get(.x_in) orelse return error.InvalidShape;
    const wf = facts.get(.w_q) orelse return error.InvalidShape;
    const sf = facts.get(.w_s) orelse return error.InvalidShape;
    const yf = facts.get(.y_out) orelse return error.InvalidShape;

    const m = try op_contract.checkedPosDimU32(xf.shape[0]);
    const k = try op_contract.checkedPosDimU32(xf.shape[1]);
    const n = try op_contract.checkedPosDimU32(wf.shape[0]);

    // Fail-closed: refuse any BM or N that was not compiled for this PR 1 family.
    if (m < 1 or m > MAX_COMPILED_BM) return error.InvalidShape;
    if (n > MAX_SERVED_NSG4_N) return error.InvalidShape;
    if ((k % GEMV_FG) != 0) return error.InvalidShape;

    const nb = k / GEMV_FG;
    if (wf.shape[1] != xf.shape[1]) return error.InvalidShape;
    if (sf.shape[0] != nb or sf.shape[1] != wf.shape[0]) return error.InvalidShape;
    if (yf.shape[0] != xf.shape[0] or yf.shape[1] != wf.shape[0]) return error.InvalidShape;

    return .{
        .dims = .{ .m = m, .n = n, .k = k },
        .elems = .init(.{
            .x_in = try op_contract.checkedMulU64(m, k),
            .w_q = try op_contract.checkedMulU64(n, k),
            .w_s = try op_contract.checkedMulU64(nb, n),
            .y_out = try op_contract.checkedMulU64(m, n),
        }),
    };
}

pub const GEMV_CONTRACT: op_contract.OpContract(GemvArg, Route, void, GemvDims) = .{
    .args = .init(.{
        .x_in = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .w_q = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.int8), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .w_s = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .y_out = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
    }),
    .kernels = .init(.{
        .metal = &.{
            fusion_gen.nax_int8_gemv_i8_b256f_m1_bf16_metal_fn,
            fusion_gen.nax_int8_gemv_i8_b256f_m2_bf16_metal_fn,
            fusion_gen.nax_int8_gemv_i8_b256f_m3_bf16_metal_fn,
            fusion_gen.nax_int8_gemv_i8_b256f_m4_bf16_metal_fn,
            fusion_gen.nax_int8_gemv_i8_b256f_m5_bf16_metal_fn,
            fusion_gen.nax_int8_gemv_i8_b256f_m6_bf16_metal_fn,
            fusion_gen.nax_int8_gemv_i8_b256f_m7_bf16_metal_fn,
            fusion_gen.nax_int8_gemv_i8_b256f_m8_bf16_metal_fn,
            fusion_gen.nax_int8_gemv_i8_b256f_m9_bf16_metal_fn,
            fusion_gen.nax_int8_gemv_i8_b256f_m10_bf16_metal_fn,
            fusion_gen.nax_int8_gemv_i8_b256f_m11_bf16_metal_fn,
            fusion_gen.nax_int8_gemv_i8_b256f_m12_bf16_metal_fn,
        },
    }),
    .dims = validateGemvDims,
};

fn bundleForBm(bm: u32) qs.KernelBundle {
    return switch (bm) {
        1 => .{
            .fn_name_z = fusion_gen.nax_int8_gemv_i8_b256f_m1_bf16_metal_fn,
            .msl_source = fusion_gen.nax_int8_gemv_i8_b256f_m1_bf16_metal_msl,
            .math_mode = fusion_gen.nax_int8_gemv_i8_b256f_m1_bf16_metal_math_mode,
        },
        2 => .{
            .fn_name_z = fusion_gen.nax_int8_gemv_i8_b256f_m2_bf16_metal_fn,
            .msl_source = fusion_gen.nax_int8_gemv_i8_b256f_m2_bf16_metal_msl,
            .math_mode = fusion_gen.nax_int8_gemv_i8_b256f_m2_bf16_metal_math_mode,
        },
        3 => .{
            .fn_name_z = fusion_gen.nax_int8_gemv_i8_b256f_m3_bf16_metal_fn,
            .msl_source = fusion_gen.nax_int8_gemv_i8_b256f_m3_bf16_metal_msl,
            .math_mode = fusion_gen.nax_int8_gemv_i8_b256f_m3_bf16_metal_math_mode,
        },
        4 => .{
            .fn_name_z = fusion_gen.nax_int8_gemv_i8_b256f_m4_bf16_metal_fn,
            .msl_source = fusion_gen.nax_int8_gemv_i8_b256f_m4_bf16_metal_msl,
            .math_mode = fusion_gen.nax_int8_gemv_i8_b256f_m4_bf16_metal_math_mode,
        },
        5 => .{
            .fn_name_z = fusion_gen.nax_int8_gemv_i8_b256f_m5_bf16_metal_fn,
            .msl_source = fusion_gen.nax_int8_gemv_i8_b256f_m5_bf16_metal_msl,
            .math_mode = fusion_gen.nax_int8_gemv_i8_b256f_m5_bf16_metal_math_mode,
        },
        6 => .{
            .fn_name_z = fusion_gen.nax_int8_gemv_i8_b256f_m6_bf16_metal_fn,
            .msl_source = fusion_gen.nax_int8_gemv_i8_b256f_m6_bf16_metal_msl,
            .math_mode = fusion_gen.nax_int8_gemv_i8_b256f_m6_bf16_metal_math_mode,
        },
        7 => .{
            .fn_name_z = fusion_gen.nax_int8_gemv_i8_b256f_m7_bf16_metal_fn,
            .msl_source = fusion_gen.nax_int8_gemv_i8_b256f_m7_bf16_metal_msl,
            .math_mode = fusion_gen.nax_int8_gemv_i8_b256f_m7_bf16_metal_math_mode,
        },
        8 => .{
            .fn_name_z = fusion_gen.nax_int8_gemv_i8_b256f_m8_bf16_metal_fn,
            .msl_source = fusion_gen.nax_int8_gemv_i8_b256f_m8_bf16_metal_msl,
            .math_mode = fusion_gen.nax_int8_gemv_i8_b256f_m8_bf16_metal_math_mode,
        },
        9 => .{
            .fn_name_z = fusion_gen.nax_int8_gemv_i8_b256f_m9_bf16_metal_fn,
            .msl_source = fusion_gen.nax_int8_gemv_i8_b256f_m9_bf16_metal_msl,
            .math_mode = fusion_gen.nax_int8_gemv_i8_b256f_m9_bf16_metal_math_mode,
        },
        10 => .{
            .fn_name_z = fusion_gen.nax_int8_gemv_i8_b256f_m10_bf16_metal_fn,
            .msl_source = fusion_gen.nax_int8_gemv_i8_b256f_m10_bf16_metal_msl,
            .math_mode = fusion_gen.nax_int8_gemv_i8_b256f_m10_bf16_metal_math_mode,
        },
        11 => .{
            .fn_name_z = fusion_gen.nax_int8_gemv_i8_b256f_m11_bf16_metal_fn,
            .msl_source = fusion_gen.nax_int8_gemv_i8_b256f_m11_bf16_metal_msl,
            .math_mode = fusion_gen.nax_int8_gemv_i8_b256f_m11_bf16_metal_math_mode,
        },
        12 => .{
            .fn_name_z = fusion_gen.nax_int8_gemv_i8_b256f_m12_bf16_metal_fn,
            .msl_source = fusion_gen.nax_int8_gemv_i8_b256f_m12_bf16_metal_msl,
            .math_mode = fusion_gen.nax_int8_gemv_i8_b256f_m12_bf16_metal_math_mode,
        },
        else => unreachable,
    };
}

fn graphNameFromBundle(bundle: qs.KernelBundle) []const u8 {
    const fn_name: []const u8 = bundle.fn_name_z;
    const prefix = "qs_fus__";
    return if (std.mem.startsWith(u8, fn_name, prefix)) fn_name[prefix.len..] else fn_name;
}

pub fn encodeGemv(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: GemvSpec,
) DispatchError!DispatchResult {
    if (dev.vt.kind != .metal) return error.UnsupportedOperation;
    const facts: op_contract.Facts(GemvArg) = .init(.{
        .x_in = spec.x_in.facts(),
        .w_q = spec.w_q.facts(),
        .w_s = spec.w_s.facts(),
        .y_out = spec.y_out.facts(),
    });
    const v = try op_contract.validate(&GEMV_CONTRACT, .metal, &facts, {});
    const bundle = bundleForBm(v.dims.m);
    const pso = try cache.getOrCompileBundle(dev, bundle);
    const metrics: PsoMetrics = .{
        .max_total_threads_per_threadgroup = pso.max_tg_threads,
        .thread_execution_width = pso.simd_width,
        .static_tg_memory_bytes = 0,
    };
    if (metrics.thread_execution_width != SIMD_WIDTH) return error.OccupancyFloorFailed;
    if (metrics.max_total_threads_per_threadgroup < SIMD_WIDTH * GEMV_NSG) return error.OccupancyFloorFailed;

    const root = graphs.graph_nax_int8_gemv_i8_b256f_m1_bf16.single;
    const p: graphs.GemvParams = .{
        .m_dim = v.dims.m,
        .n_dim = v.dims.n,
        .k_dim = v.dims.k,
    };
    const grid: [3]u32 = .{ ceilDiv(v.dims.n, GEMV_BN), 1, 1 };
    const tg: [3]u32 = .{ SIMD_WIDTH, GEMV_NSG, 1 };

    try enc.bindPipeline(v.ticket(), pso);
    try enc.setTensorReadOnly(spec.x_in, comptime bufSlot(root, "x_in"));
    try enc.setTensorReadOnly(spec.w_q, comptime bufSlot(root, "w_q"));
    try enc.setTensorReadOnly(spec.w_s, comptime bufSlot(root, "w_s"));
    try enc.setTensor(spec.y_out, comptime bufSlot(root, "y_out"));
    try enc.setValue(graphs.GemvParams, &p, comptime paramsSlot(root));
    try enc.launchThreadgroups(v.ticket(), grid, tg);
    return .{ .graph_name = graphNameFromBundle(bundle), .grid = grid, .tg = tg, .metrics = metrics };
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

test "nax_int8/dispatch: comptime ABI slots and fail-closed BM/N/K contract" {
    // All 4 compiled BM graphs share the exact same buffer & params ABI layout.
    inline for (graphs.GRAPHS) |entry| {
        const root = entry.graph.single;
        try std.testing.expectEqual(@as(u32, 0), comptime bufSlot(root, "x_in"));
        try std.testing.expectEqual(@as(u32, 1), comptime bufSlot(root, "w_q"));
        try std.testing.expectEqual(@as(u32, 2), comptime bufSlot(root, "w_s"));
        try std.testing.expectEqual(@as(u32, 3), comptime bufSlot(root, "y_out"));
        try std.testing.expectEqual(@as(u32, 4), comptime paramsSlot(root));
    }

    // Boundary valid shapes: BM in {1..12}, N in {1, MAX_SERVED_NSG4_N}, K=256 (nb=1).
    // (Exhaustive per-row recorded-table acceptance and uncovered-row refusal live in
    // `tests/gpu_served_dispatch_gate.zig`, directly over `generated_served_dispatch_table.ROWS`.)
    for ([_]usize{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12 }) |m| {
        for ([_]usize{ 1, MAX_SERVED_NSG4_N }) |n| {
            const k: usize = 256;
            const facts: op_contract.Facts(GemvArg) = .init(.{
                .x_in = makeFakeFacts(&.{ m, k }, .bfloat16, 1),
                .w_q = makeFakeFacts(&.{ n, k }, .int8, 2),
                .w_s = makeFakeFacts(&.{ k / 256, n }, .float32, 3),
                .y_out = makeFakeFacts(&.{ m, n }, .bfloat16, 4),
            });
            const v = try op_contract.validate(&GEMV_CONTRACT, .metal, &facts, {});
            try std.testing.expectEqual(@as(u32, @intCast(m)), v.dims.m);
            try std.testing.expectEqual(@as(u32, @intCast(n)), v.dims.n);
            try std.testing.expectEqual(@as(u32, @intCast(k)), v.dims.k);
        }
    }

    // Boundary refusals: M=0, M=MAX_COMPILED_BM+1, N=0, N=MAX_SERVED_NSG4_N+1.
    for ([_]usize{ 0, MAX_COMPILED_BM + 1 }) |bad_m| {
        const facts: op_contract.Facts(GemvArg) = .init(.{
            .x_in = makeFakeFacts(&.{ bad_m, 256 }, .bfloat16, 1),
            .w_q = makeFakeFacts(&.{ 64, 256 }, .int8, 2),
            .w_s = makeFakeFacts(&.{ 1, 64 }, .float32, 3),
            .y_out = makeFakeFacts(&.{ bad_m, 64 }, .bfloat16, 4),
        });
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&GEMV_CONTRACT, .metal, &facts, {}));
    }

    for ([_]usize{ 0, MAX_SERVED_NSG4_N + 1 }) |bad_n| {
        const facts: op_contract.Facts(GemvArg) = .init(.{
            .x_in = makeFakeFacts(&.{ 1, 256 }, .bfloat16, 1),
            .w_q = makeFakeFacts(&.{ bad_n, 256 }, .int8, 2),
            .w_s = makeFakeFacts(&.{ 1, bad_n }, .float32, 3),
            .y_out = makeFakeFacts(&.{ 1, bad_n }, .bfloat16, 4),
        });
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&GEMV_CONTRACT, .metal, &facts, {}));
    }

    // Fail-closed: K not multiple of 256 MUST be refused.
    {
        const facts: op_contract.Facts(GemvArg) = .init(.{
            .x_in = makeFakeFacts(&.{ 4, 128 }, .bfloat16, 1),
            .w_q = makeFakeFacts(&.{ 2048, 128 }, .int8, 2),
            .w_s = makeFakeFacts(&.{ 1, 2048 }, .float32, 3),
            .y_out = makeFakeFacts(&.{ 4, 2048 }, .bfloat16, 4),
        });
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&GEMV_CONTRACT, .metal, &facts, {}));
    }

    // Fail-closed: TY=float32 output (uncompiled in PR 1) MUST be refused.
    {
        const facts: op_contract.Facts(GemvArg) = .init(.{
            .x_in = makeFakeFacts(&.{ 4, 2048 }, .bfloat16, 1),
            .w_q = makeFakeFacts(&.{ 2048, 2048 }, .int8, 2),
            .w_s = makeFakeFacts(&.{ 8, 2048 }, .float32, 3),
            .y_out = makeFakeFacts(&.{ 4, 2048 }, .float32, 4),
        });
        try std.testing.expectError(error.InvalidDType, op_contract.validate(&GEMV_CONTRACT, .metal, &facts, {}));
    }

    // Fail-closed: XT=float32 input MUST be refused.
    {
        const facts: op_contract.Facts(GemvArg) = .init(.{
            .x_in = makeFakeFacts(&.{ 4, 2048 }, .float32, 1),
            .w_q = makeFakeFacts(&.{ 2048, 2048 }, .int8, 2),
            .w_s = makeFakeFacts(&.{ 8, 2048 }, .float32, 3),
            .y_out = makeFakeFacts(&.{ 4, 2048 }, .bfloat16, 4),
        });
        try std.testing.expectError(error.InvalidDType, op_contract.validate(&GEMV_CONTRACT, .metal, &facts, {}));
    }

    // Fail-closed: rank-1 ws (row-mode scale, uncompiled in PR 1) MUST be refused.
    {
        const facts: op_contract.Facts(GemvArg) = .init(.{
            .x_in = makeFakeFacts(&.{ 4, 2048 }, .bfloat16, 1),
            .w_q = makeFakeFacts(&.{ 2048, 2048 }, .int8, 2),
            .w_s = makeFakeFacts(&.{ 2048 }, .float32, 3),
            .y_out = makeFakeFacts(&.{ 4, 2048 }, .bfloat16, 4),
        });
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&GEMV_CONTRACT, .metal, &facts, {}));
    }

    // Boundary: K=256 (single 256-element block, nb=1) is legal and accepted; K=0 is refused.
    {
        const facts_ok: op_contract.Facts(GemvArg) = .init(.{
            .x_in = makeFakeFacts(&.{ 1, 256 }, .bfloat16, 1),
            .w_q = makeFakeFacts(&.{ 2048, 256 }, .int8, 2),
            .w_s = makeFakeFacts(&.{ 1, 2048 }, .float32, 3),
            .y_out = makeFakeFacts(&.{ 1, 2048 }, .bfloat16, 4),
        });
        const v_ok = try op_contract.validate(&GEMV_CONTRACT, .metal, &facts_ok, {});
        try std.testing.expectEqual(@as(u32, 256), v_ok.dims.k);

        const facts_zero: op_contract.Facts(GemvArg) = .init(.{
            .x_in = makeFakeFacts(&.{ 1, 0 }, .bfloat16, 1),
            .w_q = makeFakeFacts(&.{ 2048, 0 }, .int8, 2),
            .w_s = makeFakeFacts(&.{ 0, 2048 }, .float32, 3),
            .y_out = makeFakeFacts(&.{ 1, 2048 }, .bfloat16, 4),
        });
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&GEMV_CONTRACT, .metal, &facts_zero, {}));
    }
}
