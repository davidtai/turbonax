// SPDX-License-Identifier: Apache-2.0
//! Fail-closed Quicksilver CBC runtime dispatch for `NarrowGemmN32Core`:
//!   y[L, 32] (bf16 | f16 | f32) = x[L, K] (bf16) . w[32, K]^T (bf16), K % 256 == 0, L >= 1.
//! Bit-identical to `src/narrow/gemm_n32.metal` (`turbonax.narrow.gemmN32`).

const std = @import("std");
const qs = @import("quicksilver");
const fusion_gen = @import("turbonax_fusion_generated");
const graphs = @import("graphs.zig");
const common = @import("common.zig");

const op_contract = qs.op_contract;

pub const SIMD_WIDTH: u32 = 32;
pub const N_COLS: u32 = graphs.NARROW_N; // 32
pub const K_STEP: u32 = graphs.NARROW_K_STEP; // 256
pub const TG_THREADS: u32 = graphs.NARROW_TG_THREADS; // 256

pub const NarrowGemmN32Spec = struct {
    /// Activations `[L, K]` bfloat16, row-contiguous.
    x: qs.Tensor,
    /// Weights `[32, K]` bfloat16, row-contiguous.
    w: qs.Tensor,
    /// Output `[L, 32]` bfloat16 / float16 / float32, row-contiguous.
    y: qs.Tensor,
};

pub const NarrowArg = enum(u8) { x, w, y };

pub const NarrowDims = struct {
    l_rows: u32,
    k_dim: u32,
    out_dtype: qs.DType,
};

fn validateNarrowDims(
    facts: *const op_contract.Facts(NarrowArg),
    _: void,
) op_contract.Error!op_contract.Need(NarrowArg, NarrowDims) {
    const xf = facts.get(.x) orelse return error.InvalidShape;
    const wf = facts.get(.w) orelse return error.InvalidShape;
    const yf = facts.get(.y) orelse return error.InvalidShape;

    const l = try op_contract.checkedPosDimU32(xf.shape[0]);
    const k = try op_contract.checkedPosDimU32(xf.shape[1]);
    if ((k % K_STEP) != 0) return error.InvalidShape;
    if (wf.shape[0] != @as(i32, @intCast(N_COLS)) or wf.shape[1] != xf.shape[1]) return error.InvalidShape;
    if (yf.shape[0] != xf.shape[0] or yf.shape[1] != @as(i32, @intCast(N_COLS))) return error.InvalidShape;

    if (!op_contract.isByteOffsetAligned(xf, 16) or !op_contract.isByteOffsetAligned(wf, 16)) {
        return error.InvalidShape;
    }
    const y_align: usize = if (yf.dtype == .float32) 8 else 4;
    if (!op_contract.isByteOffsetAligned(yf, y_align)) return error.InvalidShape;

    const x_elems = try op_contract.checkedMulU64(l, k);
    const w_elems = try op_contract.checkedMulU64(N_COLS, k);
    const y_elems = try op_contract.checkedMulU64(l, N_COLS);

    return .{
        .dims = .{
            .l_rows = l,
            .k_dim = k,
            .out_dtype = yf.dtype,
        },
        .elems = .init(.{
            .x = x_elems,
            .w = w_elems,
            .y = y_elems,
        }),
    };
}

const ALL_NARROW_KERNELS = [_][:0]const u8{
    fusion_gen.gemm_gather_narrow_n32_bf16_metal_fn,
    fusion_gen.gemm_gather_narrow_n32_f16_metal_fn,
    fusion_gen.gemm_gather_narrow_n32_f32_metal_fn,
};

const OUT_DTYPES = op_contract.DTypeSet.fromSlice(&.{ .bfloat16, .float16, .float32 });

pub const NARROW_N32_CONTRACT: op_contract.OpContract(NarrowArg, common.Route, void, NarrowDims) = .{
    .args = .init(.{
        .x = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .w = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .y = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = OUT_DTYPES, .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
    }),
    .kernels = .init(.{ .metal = &ALL_NARROW_KERNELS }),
    .dims = validateNarrowDims,
};

fn dispatchNarrow(
    comptime root: anytype,
    comptime fn_name: [:0]const u8,
    comptime msl_src: []const u8,
    comptime math_mode: qs.types.MathMode,
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    ticket: op_contract.DispatchTicket,
    spec: NarrowGemmN32Spec,
    dims: NarrowDims,
) common.DispatchError!common.DispatchResult {
    const bundle: qs.KernelBundle = .{
        .fn_name_z = fn_name,
        .msl_source = msl_src,
        .math_mode = math_mode,
    };
    var fc: qs.FnConstants = .{};
    try fc.putInt32(0, @intCast(dims.k_dim));
    const pso = try common.compilePipelineFc(dev, cache, bundle, &fc);
    const metrics: common.PsoMetrics = .{
        .max_total_threads_per_threadgroup = pso.max_tg_threads,
        .thread_execution_width = pso.simd_width,
        .static_tg_memory_bytes = graphs.NARROW_SMEM_BYTES,
    };
    if (metrics.thread_execution_width != SIMD_WIDTH) return error.OccupancyFloorFailed;
    if (metrics.max_total_threads_per_threadgroup < TG_THREADS) return error.OccupancyFloorFailed;

    const p: graphs.NarrowGemmN32Params = .{
        .l_rows = dims.l_rows,
    };
    const grid: [3]u32 = .{ 1, common.ceilDiv(dims.l_rows, 16), 1 };
    const tg: [3]u32 = .{ TG_THREADS, 1, 1 };

    try common.bindPipelineFc(enc, ticket, pso, &fc);
    try enc.setTensorReadOnly(spec.x, comptime common.bufSlot(root, "x"));
    try enc.setTensorReadOnly(spec.w, comptime common.bufSlot(root, "w"));
    try enc.setTensor(spec.y, comptime common.bufSlot(root, "y"));
    try enc.setValue(graphs.NarrowGemmN32Params, &p, comptime common.paramsSlot(root));
    try enc.launchThreadgroups(ticket, grid, tg);

    return .{
        .graph_name = common.graphNameFromBundle(bundle),
        .grid = grid,
        .tg = tg,
        .metrics = metrics,
    };
}

pub fn encodeNarrowGemmN32(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: NarrowGemmN32Spec,
) common.DispatchError!common.DispatchResult {
    if (dev.vt.kind != .metal) return error.UnsupportedOperation;
    const facts: op_contract.Facts(NarrowArg) = .init(.{
        .x = spec.x.facts(),
        .w = spec.w.facts(),
        .y = spec.y.facts(),
    });
    const v = try op_contract.validate(&NARROW_N32_CONTRACT, .metal, &facts, {});
    return switch (v.dims.out_dtype) {
        .bfloat16 => dispatchNarrow(graphs.graph_gemm_gather_narrow_n32_bf16.single, fusion_gen.gemm_gather_narrow_n32_bf16_metal_fn, fusion_gen.gemm_gather_narrow_n32_bf16_metal_msl, fusion_gen.gemm_gather_narrow_n32_bf16_metal_math_mode, dev, cache, enc, v.ticket(), spec, v.dims),
        .float16 => dispatchNarrow(graphs.graph_gemm_gather_narrow_n32_f16.single, fusion_gen.gemm_gather_narrow_n32_f16_metal_fn, fusion_gen.gemm_gather_narrow_n32_f16_metal_msl, fusion_gen.gemm_gather_narrow_n32_f16_metal_math_mode, dev, cache, enc, v.ticket(), spec, v.dims),
        .float32 => dispatchNarrow(graphs.graph_gemm_gather_narrow_n32_f32.single, fusion_gen.gemm_gather_narrow_n32_f32_metal_fn, fusion_gen.gemm_gather_narrow_n32_f32_metal_msl, fusion_gen.gemm_gather_narrow_n32_f32_metal_math_mode, dev, cache, enc, v.ticket(), spec, v.dims),
        else => error.InvalidDType,
    };
}

test "gemm_gather/narrow: contract accepts valid shapes and refuses bad K/N/dtype/aliasing" {
    const ok_f: op_contract.Facts(NarrowArg) = .init(.{
        .x = common.makeFakeFacts(&.{ 37, 5120 }, .bfloat16, 1),
        .w = common.makeFakeFacts(&.{ 32, 5120 }, .bfloat16, 2),
        .y = common.makeFakeFacts(&.{ 37, 32 }, .float32, 3),
    });
    const ok = try op_contract.validate(&NARROW_N32_CONTRACT, .metal, &ok_f, {});
    try std.testing.expectEqual(@as(u32, 37), ok.dims.l_rows);
    try std.testing.expectEqual(@as(u32, 5120), ok.dims.k_dim);

    // K not multiple of 256 refused.
    const bad_k: op_contract.Facts(NarrowArg) = .init(.{
        .x = common.makeFakeFacts(&.{ 16, 384 }, .bfloat16, 1),
        .w = common.makeFakeFacts(&.{ 32, 384 }, .bfloat16, 2),
        .y = common.makeFakeFacts(&.{ 16, 32 }, .bfloat16, 3),
    });
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&NARROW_N32_CONTRACT, .metal, &bad_k, {}));

    // N != 32 refused.
    const bad_n: op_contract.Facts(NarrowArg) = .init(.{
        .x = common.makeFakeFacts(&.{ 16, 512 }, .bfloat16, 1),
        .w = common.makeFakeFacts(&.{ 64, 512 }, .bfloat16, 2),
        .y = common.makeFakeFacts(&.{ 16, 64 }, .bfloat16, 3),
    });
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&NARROW_N32_CONTRACT, .metal, &bad_n, {}));

    // Aliasing y == x refused.
    const aliased: op_contract.Facts(NarrowArg) = .init(.{
        .x = common.makeFakeFacts(&.{ 16, 512 }, .bfloat16, 1),
        .w = common.makeFakeFacts(&.{ 32, 512 }, .bfloat16, 2),
        .y = common.makeFakeFacts(&.{ 16, 32 }, .bfloat16, 1),
    });
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&NARROW_N32_CONTRACT, .metal, &aliased, {}));
}
