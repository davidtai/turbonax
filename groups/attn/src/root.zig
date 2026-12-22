// SPDX-License-Identifier: Apache-2.0
//! `turbonax-attn` — Generic Attention & KV Apple Metal 4.0 composable kernel group.
//!
//! Strictly separates Standard BF16 (`bf16.zig`, 13 graphs) and Fast 8-bit (`int8.zig`, 4 graphs):
//! - Standard BF16: NAX prefill attention (`dk128`/`dk192`, `wn1`/`wn2`), lane decode attention
//!   (`partial`, `tail`, `merge`), and QSA sparse attention (`score`, `select_topk`, `gather_prefill`,
//!   `gather_decode_partial`, `gather_decode_merge`, `tree_decode_batch`).
//! - Fast 8-bit: NAX Q8 prefill attention (`dk256`, `wn2`), NAX Q8 quantizer, QSA INT8 block scorer,
//!   and per-row 128-wide INT8 index quantizer.
//! All dispatches are CBC `op_contract` validated with zero default fields and zero hidden GPU allocations.

const std = @import("std");
const fusion = @import("quickgroup_fusion");

pub const graphs = @import("graphs.zig");
pub const bf16 = @import("bf16.zig");
pub const int8 = @import("int8.zig");
pub const qsa_pooled = @import("qsa_pooled_decode_dispatch.zig");

pub const NaxPrefillCfg = graphs.NaxPrefillCfg;
pub const QsaTreeDecodeMetaHeader = graphs.QsaTreeDecodeMetaHeader;
pub const QsaTreeDecodeLaneMeta = graphs.QsaTreeDecodeLaneMeta;
pub const LaneAttnPartialParams = graphs.LaneAttnPartialParams;
pub const LaneAttnTailParams = graphs.LaneAttnTailParams;
pub const LaneAttnMergeParams = graphs.LaneAttnMergeParams;
pub const QsaScoreParams = graphs.QsaScoreParams;
pub const QsaSelectTopKParams = graphs.QsaSelectTopKParams;
pub const QsaGatherPrefillParams = graphs.QsaGatherPrefillParams;
pub const QsaGatherDecodePartialParams = graphs.QsaGatherDecodePartialParams;
pub const QsaGatherDecodeMergeParams = graphs.QsaGatherDecodeMergeParams;
pub const NaxAttnQ8QuantParams = graphs.NaxAttnQ8QuantParams;
pub const Int8RowQuantParams = graphs.Int8RowQuantParams;
pub const QsaScoreDecodePooledParams = graphs.QsaScoreDecodePooledParams;

fn expectZeroDefaultFields(comptime T: type) !void {
    const info = @typeInfo(T);
    inline for (info.@"struct".field_attrs) |fa| {
        try std.testing.expect(fa.default_value_ptr == null);
    }
}

test "turbonax-attn: all 18 graphs validate comptime and derive exact ABI layouts" {
    try std.testing.expectEqual(@as(usize, 14), graphs.BF16_GRAPHS.len);
    try std.testing.expectEqual(@as(usize, 4), graphs.INT8_GRAPHS.len);
    try std.testing.expectEqual(@as(usize, 18), graphs.GRAPHS.len);

    try std.testing.expectEqual(@as(usize, 112), @sizeOf(NaxPrefillCfg));
    try std.testing.expectEqual(@as(usize, 32), @sizeOf(QsaTreeDecodeMetaHeader));
    try std.testing.expectEqual(@as(usize, 32), @sizeOf(QsaTreeDecodeLaneMeta));
    try std.testing.expectEqual(@as(usize, 44), @sizeOf(LaneAttnPartialParams));
    try std.testing.expectEqual(@as(usize, 52), @sizeOf(LaneAttnTailParams));
    try std.testing.expectEqual(@as(usize, 24), @sizeOf(LaneAttnMergeParams));
    try std.testing.expectEqual(@as(usize, 24), @sizeOf(QsaScoreParams));
    try std.testing.expectEqual(@as(usize, 12), @sizeOf(QsaSelectTopKParams));
    try std.testing.expectEqual(@as(usize, 40), @sizeOf(QsaGatherPrefillParams));
    try std.testing.expectEqual(@as(usize, 44), @sizeOf(QsaGatherDecodePartialParams));
    try std.testing.expectEqual(@as(usize, 16), @sizeOf(QsaGatherDecodeMergeParams));
    try std.testing.expectEqual(@as(usize, 16), @sizeOf(NaxAttnQ8QuantParams));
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
        NaxPrefillCfg,
        QsaTreeDecodeMetaHeader,
        QsaTreeDecodeLaneMeta,
        LaneAttnPartialParams,
        LaneAttnTailParams,
        LaneAttnMergeParams,
        QsaScoreParams,
        QsaSelectTopKParams,
        QsaGatherPrefillParams,
        QsaGatherDecodePartialParams,
        QsaGatherDecodeMergeParams,
        NaxAttnQ8QuantParams,
        Int8RowQuantParams,
        bf16.OccupancyContract,
        bf16.PsoMetrics,
        bf16.CompiledPipeline,
        bf16.DispatchResult,
        bf16.NaxPrefillOptions,
        bf16.NaxPrefillBuffers,
        bf16.NaxPrefillPlan,
        bf16.LanePartialOptions,
        bf16.LanePartialBuffers,
        bf16.LaneTailOptions,
        bf16.LaneTailBuffers,
        bf16.LaneMergeOptions,
        bf16.LaneMergeBuffers,
        bf16.QsaScoreOptions,
        bf16.QsaScoreBuffers,
        bf16.QsaSelectTopKBuffers,
        bf16.QsaGatherPrefillOptions,
        bf16.QsaGatherPrefillBuffers,
        bf16.QsaGatherDecodePartialOptions,
        bf16.QsaGatherDecodePartialBuffers,
        bf16.QsaGatherDecodeMergeOptions,
        bf16.QsaGatherDecodeMergeBuffers,
        bf16.QsaTreeDecodeBatchOptions,
        bf16.QsaTreeDecodeBatchBuffers,
        int8.OccupancyContract,
        int8.PsoMetrics,
        int8.CompiledPipeline,
        int8.DispatchResult,
        int8.NaxPrefillQ8Options,
        int8.NaxPrefillQ8Buffers,
        int8.NaxPrefillQ8Plan,
        int8.NaxAttnQ8QuantOptions,
        int8.NaxAttnQ8QuantBuffers,
        int8.QsaScoreInt8Options,
        int8.QsaScoreInt8Buffers,
        int8.Int8RowQuantBuffers,
        QsaScoreDecodePooledParams,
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
