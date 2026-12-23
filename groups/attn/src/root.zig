// SPDX-License-Identifier: Apache-2.0
//! `turbonax-attn` — Generic Attention & KV Apple Metal 4.0 composable kernel group.
//!
//! Strictly separates Standard BF16 (`bf16.zig`, 7 graphs) and Fast 8-bit (`int8.zig`, 2 graphs):
//! - Standard BF16: QSA sparse attention (`score_bf16`, `select_topk`, `gather_prefill_bf16`,
//!   `gather_decode_partial_bf16`, `gather_decode_merge_bf16`, `tree_decode_batch_bf16`,
//!   `score_decode_pooled_bf16`).
//! - Fast 8-bit: QSA NAX INT8 block scorer (`qsa_score_int8`) and per-row 128-wide INT8
//!   index quantizer (`int8_row_quant`).
//! All dispatches are CBC `op_contract` validated with zero default fields and zero hidden GPU allocations.

const std = @import("std");
const fusion = @import("quickgroup_fusion");

pub const graphs = @import("graphs.zig");
pub const bf16 = @import("bf16.zig");
pub const int8 = @import("int8.zig");
pub const qsa_pooled = @import("qsa_pooled_decode_dispatch.zig");

pub const QsaScoreParams = graphs.QsaScoreParams;
pub const QsaScoreInt8Params = graphs.QsaScoreInt8Params;
pub const QsaSelectTopKParams = graphs.QsaSelectTopKParams;
pub const QsaGatherPrefillParams = graphs.QsaGatherPrefillParams;
pub const QsaGatherDecodePartialParams = graphs.QsaGatherDecodePartialParams;
pub const QsaTreeDecodeBatchParams = graphs.QsaTreeDecodeBatchParams;
pub const Int8RowQuantParams = graphs.Int8RowQuantParams;
pub const QsaScoreDecodePooledParams = graphs.QsaScoreDecodePooledParams;

fn expectZeroDefaultFields(comptime T: type) !void {
    const info = @typeInfo(T);
    inline for (info.@"struct".field_attrs) |fa| {
        try std.testing.expect(fa.default_value_ptr == null);
    }
}

test "turbonax-attn: all 15 graphs validate comptime and derive exact ABI layouts" {
    try std.testing.expectEqual(@as(usize, 13), graphs.BF16_GRAPHS.len);
    try std.testing.expectEqual(@as(usize, 2), graphs.INT8_GRAPHS.len);
    try std.testing.expectEqual(@as(usize, 15), graphs.GRAPHS.len);

    try std.testing.expectEqual(@as(usize, 24), @sizeOf(QsaScoreParams));
    try std.testing.expectEqual(@as(usize, 28), @sizeOf(QsaScoreInt8Params));
    try std.testing.expectEqual(@as(usize, 16), @sizeOf(QsaSelectTopKParams));
    try std.testing.expectEqual(@as(usize, 56), @sizeOf(QsaGatherPrefillParams));
    try std.testing.expectEqual(@as(usize, 56), @sizeOf(QsaGatherDecodePartialParams));
    try std.testing.expectEqual(@as(usize, 60), @sizeOf(QsaTreeDecodeBatchParams));
    try std.testing.expectEqual(@as(usize, 4), @sizeOf(Int8RowQuantParams));
    try std.testing.expectEqual(@as(usize, 4), @sizeOf(QsaScoreDecodePooledParams));

    inline for (graphs.GRAPHS) |entry| {
        const abi = comptime fusion.params.deriveRootAbiLayout(entry.graph.single, .metal);
        const total_bindings = abi.buffers.len + @as(usize, if (abi.hasParamsBinding()) 1 else 0);
        try std.testing.expect(abi.buffers.len >= 2);
        try std.testing.expect(total_bindings <= 30);
    }
}

test "turbonax-attn: zero default field values across all public structs" {
    const public_structs = .{
        QsaScoreParams,
        QsaScoreInt8Params,
        QsaSelectTopKParams,
        QsaGatherPrefillParams,
        QsaGatherDecodePartialParams,
        QsaTreeDecodeBatchParams,
        Int8RowQuantParams,
        QsaScoreDecodePooledParams,
        bf16.OccupancyContract,
        bf16.PsoMetrics,
        bf16.CompiledPipeline,
        bf16.DispatchResult,
        bf16.QsaScoreOptions,
        bf16.QsaScoreBuffers,
        bf16.QsaSelectTopKOptions,
        bf16.QsaSelectTopKBuffers,
        bf16.QsaGatherPrefillOptions,
        bf16.QsaGatherPrefillBuffers,
        bf16.QsaGatherDecodePartialOptions,
        bf16.QsaGatherDecodePartialBuffers,
        bf16.QsaGatherDecodeMergeBuffers,
        bf16.QsaTreeDecodeBatchOptions,
        bf16.QsaTreeDecodeBatchBuffers,
        int8.OccupancyContract,
        int8.PsoMetrics,
        int8.CompiledPipeline,
        int8.DispatchResult,
        int8.QsaScoreInt8Options,
        int8.QsaScoreInt8Buffers,
        int8.Int8RowQuantBuffers,
        qsa_pooled.QsaScoreDecodePooledOptions,
        qsa_pooled.QsaScoreDecodePooledBuffers,
        qsa_pooled.DispatchResult,
    };
    inline for (public_structs) |T| {
        try expectZeroDefaultFields(T);
    }
}

test {
    _ = bf16;
    _ = int8;
    _ = qsa_pooled;
}
