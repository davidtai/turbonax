// SPDX-License-Identifier: Apache-2.0
//! Fail-closed Quicksilver CBC runtime dispatch for composable Prefill Attention Gate-Mul +
//! FWHT-256 + INT8 Quant (`L215` `Q_STRIDE=9856`, `L729` `Q_STRIDE=8192`:
//! `tnx_attn_gate_mul_quant_prefill`).

const std = @import("std");
const qs = @import("quicksilver");
const op_contract = qs.op_contract;
const fusion_gen = @import("turbonax_fusion_generated");
const graphs = @import("graphs.zig");
const prep = @import("prep.zig");

pub const H_COUNT: u32 = 16;
pub const HEAD_DIM: u32 = 256;
pub const OUT_DIM: u32 = H_COUNT * HEAD_DIM; // 4096
pub const TG_THREADS: u32 = 256;
pub const MAX_M: u32 = 65536;

pub const AttnGateMulQuantPrefillSpec = struct {
    /// `[1, 16, M, 256]` bf16 untransposed SDPA/QSA output, 8-byte aligned.
    attn_out: qs.Tensor,
    /// `[M, q_stride]` bf16 (`q_stride == 8192` for unjoined `q_proj` or `9856` for joined `qkvi`), 8-byte aligned.
    q_proj: qs.Tensor,
    /// `[M, 4096]` int8 quantized o_proj activation, 8-byte aligned.
    xq: qs.Tensor,
    /// `[16, M]` f32 block-major scales, 4-byte aligned.
    xs: qs.Tensor,
};

pub const AttnGateMulQuantArg = enum(u8) { attn_out, q_proj, xq, xs };

pub const AttnGateMulQuantDims = struct {
    m_rows: u32,
    q_stride: u32,
};

const ROOT = graphs.graph_qsa_attn_gate_mul_quant_prefill_bf16.single;

fn validateAttnGateMulQuantDims(
    facts: *const op_contract.Facts(AttnGateMulQuantArg),
    _: void,
) op_contract.Error!op_contract.Need(AttnGateMulQuantArg, AttnGateMulQuantDims) {
    const af = facts.get(.attn_out) orelse return error.InvalidShape;
    const qf = facts.get(.q_proj) orelse return error.InvalidShape;
    const xqf = facts.get(.xq) orelse return error.InvalidShape;
    const xsf = facts.get(.xs) orelse return error.InvalidShape;

    if (try op_contract.checkedPosDimU32(af.shape[0]) != 1) return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(af.shape[1]) != H_COUNT) return error.InvalidShape;
    const m = try op_contract.checkedPosDimU32(af.shape[2]);
    if (m == 0 or m > MAX_M) return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(af.shape[3]) != HEAD_DIM) return error.InvalidShape;

    if (try op_contract.checkedPosDimU32(qf.shape[0]) != m) return error.InvalidShape;
    const q_stride = try op_contract.checkedPosDimU32(qf.shape[1]);
    if (q_stride != 8192 and q_stride != 9856) return error.InvalidShape;

    if (try op_contract.checkedPosDimU32(xqf.shape[0]) != m) return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(xqf.shape[1]) != OUT_DIM) return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(xsf.shape[0]) != H_COUNT) return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(xsf.shape[1]) != m) return error.InvalidShape;

    if (!op_contract.isByteOffsetAligned(af, 8) or
        !op_contract.isByteOffsetAligned(qf, 8) or
        !op_contract.isByteOffsetAligned(xqf, 4) or
        !op_contract.isByteOffsetAligned(xsf, 4))
    {
        return error.InvalidShape;
    }

    return .{
        .dims = .{ .m_rows = m, .q_stride = q_stride },
        .elems = .init(.{
            .attn_out = try op_contract.checkedMulU64(m, OUT_DIM),
            .q_proj = try op_contract.checkedMulU64(m, q_stride),
            .xq = try op_contract.checkedMulU64(m, OUT_DIM),
            .xs = try op_contract.checkedMulU64(H_COUNT, m),
        }),
    };
}

pub const ATTN_GATE_MUL_QUANT_CONTRACT: op_contract.OpContract(AttnGateMulQuantArg, prep.Route, void, AttnGateMulQuantDims) = .{
    .args = .init(.{
        .attn_out = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(4), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .q_proj = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .xq = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.int8), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .xs = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
    }),
    .kernels = .init(.{ .metal = &.{fusion_gen.qsa_attn_gate_mul_quant_prefill_bf16_metal_fn} }),
    .dims = validateAttnGateMulQuantDims,
};

pub const ATTN_GATE_MUL_QUANT_BUNDLE: qs.KernelBundle = .{
    .fn_name_z = fusion_gen.qsa_attn_gate_mul_quant_prefill_bf16_metal_fn,
    .msl_source = fusion_gen.qsa_attn_gate_mul_quant_prefill_bf16_metal_msl,
    .math_mode = fusion_gen.qsa_attn_gate_mul_quant_prefill_bf16_metal_math_mode,
};

pub fn encodeAttnGateMulQuantPrefill(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: AttnGateMulQuantPrefillSpec,
) prep.DispatchError!prep.DispatchResult {
    const facts: op_contract.Facts(AttnGateMulQuantArg) = .init(.{
        .attn_out = spec.attn_out.facts(),
        .q_proj = spec.q_proj.facts(),
        .xq = spec.xq.facts(),
        .xs = spec.xs.facts(),
    });
    const v = try op_contract.validate(&ATTN_GATE_MUL_QUANT_CONTRACT, .metal, &facts, {});

    if (dev.vt.kind != .metal) return error.UnsupportedOperation;
    const pso = try cache.getOrCompileBundle(dev, ATTN_GATE_MUL_QUANT_BUNDLE);
    if (pso.simd_width != prep.SIMD_WIDTH or pso.max_tg_threads < TG_THREADS) return error.OccupancyFloorFailed;

    const p: graphs.AttnGateMulQuantPrefillParams = .{
        .m_rows = v.dims.m_rows,
        .q_stride = v.dims.q_stride,
    };
    const grid: [3]u32 = .{ H_COUNT, prep.ceilDiv(v.dims.m_rows, 8), 1 };
    const tg: [3]u32 = .{ TG_THREADS, 1, 1 };

    try enc.bindPipeline(v.ticket(), pso);
    try enc.setTensorReadOnly(spec.attn_out, comptime prep.bufSlot(ROOT, "attn_out"));
    try enc.setTensorReadOnly(spec.q_proj, comptime prep.bufSlot(ROOT, "q_proj"));
    try enc.setTensor(spec.xq, comptime prep.bufSlot(ROOT, "xq"));
    try enc.setTensor(spec.xs, comptime prep.bufSlot(ROOT, "xs"));
    try enc.setValue(graphs.AttnGateMulQuantPrefillParams, &p, comptime prep.paramsSlot(ROOT));
    try enc.launchThreadgroups(v.ticket(), grid, tg);

    return .{
        .graph_name = prep.graphNameFromBundle(ATTN_GATE_MUL_QUANT_BUNDLE),
        .grid = grid,
        .tg = tg,
        .metrics = .{
            .max_total_threads_per_threadgroup = pso.max_tg_threads,
            .thread_execution_width = pso.simd_width,
            .static_tg_memory_bytes = 0,
        },
    };
}

test "qsa/attn_prefill_epilogue: contract accepts L215/L729 q_strides and refuses bad shapes" {
    for ([_]usize{ 8192, 9856 }) |qs_val| {
        for ([_]usize{ 1, 49, 1024, 17724 }) |m| {
            const ok: op_contract.Facts(AttnGateMulQuantArg) = .init(.{
                .attn_out = prep.makeFakeFacts(&.{ 1, H_COUNT, m, HEAD_DIM }, .bfloat16, 1),
                .q_proj = prep.makeFakeFacts(&.{ m, qs_val }, .bfloat16, 2),
                .xq = prep.makeFakeFacts(&.{ m, OUT_DIM }, .int8, 3),
                .xs = prep.makeFakeFacts(&.{ H_COUNT, m }, .float32, 4),
            });
            const v = try op_contract.validate(&ATTN_GATE_MUL_QUANT_CONTRACT, .metal, &ok, {});
            try std.testing.expectEqual(@as(u32, @intCast(m)), v.dims.m_rows);
            try std.testing.expectEqual(@as(u32, @intCast(qs_val)), v.dims.q_stride);
        }
    }

    const bad_stride: op_contract.Facts(AttnGateMulQuantArg) = .init(.{
        .attn_out = prep.makeFakeFacts(&.{ 1, H_COUNT, 64, HEAD_DIM }, .bfloat16, 1),
        .q_proj = prep.makeFakeFacts(&.{ 64, 4096 }, .bfloat16, 2),
        .xq = prep.makeFakeFacts(&.{ 64, OUT_DIM }, .int8, 3),
        .xs = prep.makeFakeFacts(&.{ H_COUNT, 64 }, .float32, 4),
    });
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&ATTN_GATE_MUL_QUANT_CONTRACT, .metal, &bad_stride, {}));

    const ok_base: op_contract.Facts(AttnGateMulQuantArg) = .init(.{
        .attn_out = prep.makeFakeFacts(&.{ 1, H_COUNT, 64, HEAD_DIM }, .bfloat16, 1),
        .q_proj = prep.makeFakeFacts(&.{ 64, 9856 }, .bfloat16, 2),
        .xq = prep.makeFakeFacts(&.{ 64, OUT_DIM }, .int8, 3),
        .xs = prep.makeFakeFacts(&.{ H_COUNT, 64 }, .float32, 4),
    });
    const align_cases = [_]struct { arg: AttnGateMulQuantArg, bad_off: usize }{
        .{ .arg = .attn_out, .bad_off = 4 },
        .{ .arg = .q_proj, .bad_off = 4 },
        .{ .arg = .xq, .bad_off = 2 },
        .{ .arg = .xs, .bad_off = 2 },
    };
    for (align_cases) |tc| {
        var f = ok_base;
        var bad = f.get(tc.arg).?;
        bad.byte_offset = tc.bad_off;
        f.set(tc.arg, bad);
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&ATTN_GATE_MUL_QUANT_CONTRACT, .metal, &f, {}));
    }
}
