// SPDX-License-Identifier: Apache-2.0
//! Public entry point for `turbonax_dense_int8` (`groups/dense_int8/`).

pub const common = @import("common.zig");
pub const graphs = @import("graphs.zig");
pub const dense_fold = @import("dense_fold.zig");
pub const dense_narrow = @import("dense_narrow.zig");
pub const dense_splitk = @import("dense_splitk.zig");
pub const rf_graphs = @import("rf_graphs.zig");
pub const rf_dispatch = @import("rf_dispatch.zig");

pub const DenseFoldSchedule = dense_fold.DenseFoldSchedule;
pub const DenseFoldSpec = dense_fold.DenseFoldSpec;
pub const encodeDenseFold = dense_fold.encodeDenseFold;
pub const foldGridTgs = dense_fold.foldGridTgs;

pub const DenseNarrowSpec = dense_narrow.DenseNarrowSpec;
pub const encodeDenseNarrow = dense_narrow.encodeDenseNarrow;
pub const narrowGridTgs = dense_narrow.narrowGridTgs;

pub const DenseFoldSplitKSchedule = dense_splitk.DenseFoldSplitKSchedule;
pub const DenseFoldSplitKSpec = dense_splitk.DenseFoldSplitKSpec;
pub const encodeDenseFoldSplitK = dense_splitk.encodeDenseFoldSplitK;
pub const foldSplitKGridTgs = dense_splitk.foldSplitKGridTgs;
pub const SplitKReduceMode = dense_splitk.SplitKReduceMode;
pub const DenseSplitKReduceSpec = dense_splitk.DenseSplitKReduceSpec;
pub const encodeDenseSplitKReduce = dense_splitk.encodeDenseSplitKReduce;
pub const DenseFoldSplitKAndReduceResult = dense_splitk.DenseFoldSplitKAndReduceResult;
pub const encodeDenseFoldSplitKAndReduce = dense_splitk.encodeDenseFoldSplitKAndReduce;

pub const GemmMode01Tile = rf_dispatch.GemmMode01Tile;
pub const GemmMode01Meta = rf_dispatch.GemmMode01Meta;
pub const GemmMode01Spec = rf_dispatch.GemmMode01Spec;
pub const encodeGemmMode01 = rf_dispatch.encodeGemmMode01;
pub const encodeGemmMode01WithPso = rf_dispatch.encodeGemmMode01WithPso;
pub const makeGemmMode01FnConstants = rf_dispatch.makeGemmMode01FnConstants;
pub const gemmSliceThreadgroups = rf_dispatch.gemmSliceThreadgroups;

test {
    _ = graphs;
    _ = dense_fold;
    _ = dense_narrow;
    _ = dense_splitk;
    _ = rf_graphs;
    _ = rf_dispatch;
}
