// SPDX-License-Identifier: Apache-2.0
//! Public entry point for `turbonax_dense_int8` (`groups/dense_int8/`).

pub const common = @import("common.zig");
pub const graphs = @import("graphs.zig");
pub const dense_fold = @import("dense_fold.zig");
pub const dense_narrow = @import("dense_narrow.zig");
pub const dense_splitk = @import("dense_splitk.zig");
pub const rf_graphs = @import("rf_graphs.zig");
pub const rf_dispatch = @import("rf_dispatch.zig");
pub const rf_rules = rf_dispatch.rf_rules;
pub const narrow_rf_graphs = @import("narrow_rf_graphs.zig");
pub const narrow_rf_dispatch = @import("narrow_rf_dispatch.zig");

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

pub const RfRoute = rf_rules.RfRoute;
pub const GemmMode01Tile = rf_dispatch.GemmMode01Tile;
pub const GemmMode01RouteMeta = rf_dispatch.GemmMode01RouteMeta;
pub const GemmMode01Spec = rf_dispatch.GemmMode01Spec;
pub const prewarmGemmMode01 = rf_dispatch.prewarmGemmMode01;
pub const encodeGemmMode01 = rf_dispatch.encodeGemmMode01;
pub const encodeGemmMode01Fc = rf_dispatch.encodeGemmMode01Fc;
pub const encodeGemmMode01WithPso = rf_dispatch.encodeGemmMode01WithPso;
pub const makeGemmMode01FnConstants = rf_dispatch.makeGemmMode01FnConstants;

pub const NarrowRfBn = narrow_rf_dispatch.NarrowRfBn;
pub const NarrowRfNsg = narrow_rf_dispatch.NarrowRfNsg;
pub const DenseNarrowRfSpec = narrow_rf_dispatch.DenseNarrowRfSpec;
pub const encodeDenseNarrowRf = narrow_rf_dispatch.encodeDenseNarrowRf;
pub const DenseNarrowRfMulti3Spec = narrow_rf_dispatch.DenseNarrowRfMulti3Spec;
pub const encodeDenseNarrowRfMulti3 = narrow_rf_dispatch.encodeDenseNarrowRfMulti3;

test {
    _ = graphs;
    _ = dense_fold;
    _ = dense_narrow;
    _ = dense_splitk;
    _ = rf_graphs;
    _ = rf_dispatch;
    _ = narrow_rf_graphs;
    _ = narrow_rf_dispatch;
}
