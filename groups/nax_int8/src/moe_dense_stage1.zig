// SPDX-License-Identifier: Apache-2.0
//! Fail-closed Quicksilver CBC runtime dispatch for composable Dense Stage-1 HINT8 B256F NAX
//! GEMM + SwiGLU + FWHT-256 + INT8 Quant (`L142`: `hint8_moe_dense_stage1_swiglu_quant_b256`).
//!
//! Replaces 4 separate dispatches (`shared_gate` + `shared_up` + `silu_mul` + `quant_b256`) with
//! ONE single NAX dispatch producing `(act_q [M, 512] i8, act_s [2, M] f32)` ready for `shared_down`.

const std = @import("std");
const qs = @import("quicksilver");
const op_contract = qs.op_contract;
const fusion = @import("quickgroup_fusion");
const fusion_gen = @import("turbonax_fusion_generated");
const graphs = @import("graphs.zig");
const dispatch = @import("dispatch.zig");

pub const K_DIM: u32 = graphs.SUPPORTED_K_OUT; // 2048
pub const INTER_DIM: u32 = graphs.SUPPORTED_INTER; // 512
pub const BM: u32 = 32;
pub const BN: u32 = 256;
pub const NSG: u32 = 8;
pub const NT: u32 = NSG * 32; // 256
pub const FG: u32 = 256;
pub const KG: u32 = K_DIM / FG; // 8
pub const NB_I: u32 = INTER_DIM / 256; // 2
pub const SMEM_BYTES: u32 = 8704;
pub const MAX_M: u32 = 65536;

pub const DenseStage1Spec = struct {
    /// `[M, 2048]` int8, 16-byte aligned.
    xq: qs.Tensor,
    /// `[1024, 2048]` int8 (rows 0..511 = gate, rows 512..1023 = up), 16-byte aligned.
    w_gu: qs.Tensor,
    /// `[8, M]` f32, 4-byte aligned.
    xs: qs.Tensor,
    /// `[8, 1024]` f32 (cols 0..511 = gate, cols 512..1023 = up), 4-byte aligned.
    ws_gu: qs.Tensor,
    /// `[M, 512]` int8 output, 16-byte aligned.
    act_q: qs.Tensor,
    /// `[2, M]` f32 output scales, 4-byte aligned.
    act_s: qs.Tensor,
};

pub const DenseStage1Arg = enum(u8) { xq, w_gu, xs, ws_gu, act_q, act_s };

pub const DenseStage1Dims = struct {
    m_rows: u32,
};

const ROOT = graphs.graph_nax_int8_moe_dense_stage1_swiglu_quant_b256_k2048_i512.single;

fn bufSlot(comptime name: []const u8) u32 {
    return comptime blk: {
        @setEvalBranchQuota(200_000);
        const abi = fusion.params.deriveRootAbiLayout(ROOT, .metal);
        for (abi.buffers) |b| {
            if (std.mem.eql(u8, b.name, name)) break :blk b.index;
        }
        @compileError("missing buffer slot: " ++ name);
    };
}

fn paramsSlot() u32 {
    return comptime blk: {
        @setEvalBranchQuota(200_000);
        break :blk fusion.params.deriveRootAbiLayout(ROOT, .metal).params_buffer_index;
    };
}

fn validateDenseStage1Dims(
    facts: *const op_contract.Facts(DenseStage1Arg),
    _: void,
) op_contract.Error!op_contract.Need(DenseStage1Arg, DenseStage1Dims) {
    const xqf = facts.get(.xq) orelse return error.InvalidShape;
    const wgf = facts.get(.w_gu) orelse return error.InvalidShape;
    const xsf = facts.get(.xs) orelse return error.InvalidShape;
    const wsf = facts.get(.ws_gu) orelse return error.InvalidShape;
    const aqf = facts.get(.act_q) orelse return error.InvalidShape;
    const asf = facts.get(.act_s) orelse return error.InvalidShape;

    const m = try op_contract.checkedPosDimU32(xqf.shape[0]);
    if (m == 0 or m > MAX_M) return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(xqf.shape[1]) != K_DIM) return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(wgf.shape[0]) != 2 * INTER_DIM) return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(wgf.shape[1]) != K_DIM) return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(xsf.shape[0]) != KG) return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(xsf.shape[1]) != m) return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(wsf.shape[0]) != KG) return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(wsf.shape[1]) != 2 * INTER_DIM) return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(aqf.shape[0]) != m) return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(aqf.shape[1]) != INTER_DIM) return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(asf.shape[0]) != NB_I) return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(asf.shape[1]) != m) return error.InvalidShape;

    if (!op_contract.isByteOffsetAligned(xqf, 16) or
        !op_contract.isByteOffsetAligned(wgf, 16) or
        !op_contract.isByteOffsetAligned(aqf, 16) or
        !op_contract.isByteOffsetAligned(xsf, 4) or
        !op_contract.isByteOffsetAligned(wsf, 4) or
        !op_contract.isByteOffsetAligned(asf, 4))
    {
        return error.InvalidShape;
    }

    return .{
        .dims = .{ .m_rows = m },
        .elems = .init(.{
            .xq = try op_contract.checkedMulU64(m, K_DIM),
            .w_gu = @as(u64, 2 * INTER_DIM) * @as(u64, K_DIM),
            .xs = try op_contract.checkedMulU64(KG, m),
            .ws_gu = @as(u64, KG) * @as(u64, 2 * INTER_DIM),
            .act_q = try op_contract.checkedMulU64(m, INTER_DIM),
            .act_s = try op_contract.checkedMulU64(NB_I, m),
        }),
    };
}

pub const DENSE_STAGE1_CONTRACT: op_contract.OpContract(DenseStage1Arg, dispatch.Route, void, DenseStage1Dims) = .{
    .args = .init(.{
        .xq = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.int8), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .w_gu = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.int8), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .xs = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .ws_gu = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .act_q = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.int8), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .act_s = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
    }),
    .kernels = .init(.{ .metal = &.{fusion_gen.nax_int8_moe_dense_stage1_swiglu_quant_b256_k2048_i512_metal_fn} }),
    .dims = validateDenseStage1Dims,
};

pub const DENSE_STAGE1_BUNDLE: qs.KernelBundle = .{
    .fn_name_z = fusion_gen.nax_int8_moe_dense_stage1_swiglu_quant_b256_k2048_i512_metal_fn,
    .msl_source = fusion_gen.nax_int8_moe_dense_stage1_swiglu_quant_b256_k2048_i512_metal_msl,
    .math_mode = fusion_gen.nax_int8_moe_dense_stage1_swiglu_quant_b256_k2048_i512_metal_math_mode,
};

pub fn encodeMoeDenseStage1SwigluQuantB256(
    dev: qs.Device,
    pipelines: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: DenseStage1Spec,
) dispatch.DispatchError!dispatch.DispatchResult {
    const facts: op_contract.Facts(DenseStage1Arg) = .init(.{
        .xq = spec.xq.facts(),
        .w_gu = spec.w_gu.facts(),
        .xs = spec.xs.facts(),
        .ws_gu = spec.ws_gu.facts(),
        .act_q = spec.act_q.facts(),
        .act_s = spec.act_s.facts(),
    });
    const v = try op_contract.validate(&DENSE_STAGE1_CONTRACT, .metal, &facts, {});

    if (dev.vt.kind != .metal or !dev.info.supportsNax()) return error.UnsupportedOperation;
    const pso = try pipelines.getOrCompileBundle(dev, DENSE_STAGE1_BUNDLE);
    if (pso.simd_width != 32 or pso.max_tg_threads < NT) return error.OccupancyFloorFailed;

    const p: graphs.SwigluRotParams = .{ .m_rows = v.dims.m_rows };
    const n_tgs: u32 = ((v.dims.m_rows + BM - 1) / BM) * NB_I;
    const grid: [3]u32 = .{ n_tgs, 1, 1 };
    const tg: [3]u32 = .{ NT, 1, 1 };

    try enc.bindPipeline(v.ticket(), pso);
    try enc.setTensorReadOnly(spec.xq, comptime bufSlot("xq"));
    try enc.setTensorReadOnly(spec.w_gu, comptime bufSlot("w_gu"));
    try enc.setTensorReadOnly(spec.xs, comptime bufSlot("xs"));
    try enc.setTensorReadOnly(spec.ws_gu, comptime bufSlot("ws_gu"));
    try enc.setTensor(spec.act_q, comptime bufSlot("act_q"));
    try enc.setTensor(spec.act_s, comptime bufSlot("act_s"));
    try enc.setValue(graphs.SwigluRotParams, &p, comptime paramsSlot());
    try enc.launchThreadgroups(v.ticket(), grid, tg);

    return .{
        .graph_name = "nax_int8_moe_dense_stage1_swiglu_quant_b256_k2048_i512",
        .grid = grid,
        .tg = tg,
        .metrics = .{
            .max_total_threads_per_threadgroup = pso.max_tg_threads,
            .thread_execution_width = pso.simd_width,
            .static_tg_memory_bytes = SMEM_BYTES,
        },
    };
}

test "nax_int8/moe_dense_stage1: contract accepts served shapes and refuses bad shapes/alignment" {
    for ([_]usize{ 1, 32, 49, 512, 1279, 17724 }) |m| {
        const ok: op_contract.Facts(DenseStage1Arg) = .init(.{
            .xq = dispatch.makeFakeFacts(&.{ m, K_DIM }, .int8, 1),
            .w_gu = dispatch.makeFakeFacts(&.{ 2 * INTER_DIM, K_DIM }, .int8, 2),
            .xs = dispatch.makeFakeFacts(&.{ KG, m }, .float32, 3),
            .ws_gu = dispatch.makeFakeFacts(&.{ KG, 2 * INTER_DIM }, .float32, 4),
            .act_q = dispatch.makeFakeFacts(&.{ m, INTER_DIM }, .int8, 5),
            .act_s = dispatch.makeFakeFacts(&.{ NB_I, m }, .float32, 6),
        });
        const v = try op_contract.validate(&DENSE_STAGE1_CONTRACT, .metal, &ok, {});
        try std.testing.expectEqual(@as(u32, @intCast(m)), v.dims.m_rows);
    }

    var bad_k: op_contract.Facts(DenseStage1Arg) = .init(.{
        .xq = dispatch.makeFakeFacts(&.{ 32, 1024 }, .int8, 1),
        .w_gu = dispatch.makeFakeFacts(&.{ 2 * INTER_DIM, K_DIM }, .int8, 2),
        .xs = dispatch.makeFakeFacts(&.{ KG, 32 }, .float32, 3),
        .ws_gu = dispatch.makeFakeFacts(&.{ KG, 2 * INTER_DIM }, .float32, 4),
        .act_q = dispatch.makeFakeFacts(&.{ 32, INTER_DIM }, .int8, 5),
        .act_s = dispatch.makeFakeFacts(&.{ NB_I, 32 }, .float32, 6),
    });
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&DENSE_STAGE1_CONTRACT, .metal, &bad_k, {}));

    const ok_base: op_contract.Facts(DenseStage1Arg) = .init(.{
        .xq = dispatch.makeFakeFacts(&.{ 32, K_DIM }, .int8, 1),
        .w_gu = dispatch.makeFakeFacts(&.{ 2 * INTER_DIM, K_DIM }, .int8, 2),
        .xs = dispatch.makeFakeFacts(&.{ KG, 32 }, .float32, 3),
        .ws_gu = dispatch.makeFakeFacts(&.{ KG, 2 * INTER_DIM }, .float32, 4),
        .act_q = dispatch.makeFakeFacts(&.{ 32, INTER_DIM }, .int8, 5),
        .act_s = dispatch.makeFakeFacts(&.{ NB_I, 32 }, .float32, 6),
    });
    const align_cases = [_]struct { arg: DenseStage1Arg, bad_off: usize }{
        .{ .arg = .xq, .bad_off = 8 },
        .{ .arg = .w_gu, .bad_off = 8 },
        .{ .arg = .xs, .bad_off = 2 },
        .{ .arg = .ws_gu, .bad_off = 2 },
        .{ .arg = .act_q, .bad_off = 2 },
        .{ .arg = .act_s, .bad_off = 2 },
    };
    for (align_cases) |tc| {
        var f = ok_base;
        var bad = f.get(tc.arg).?;
        bad.byte_offset = tc.bad_off;
        f.set(tc.arg, bad);
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&DENSE_STAGE1_CONTRACT, .metal, &f, {}));
    }
}
