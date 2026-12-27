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
pub const f4_ext_graphs = @import("f4_ext_graphs.zig");
pub const f4_ext_dispatch = @import("f4_ext_dispatch.zig");
pub const ext_rules = f4_ext_dispatch.ext_rules;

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

pub const FoldRoute = ext_rules.FoldRoute;
pub const NarrowRoute = ext_rules.NarrowRoute;
pub const NarrowSchedule = ext_rules.NarrowSchedule;
pub const FoldExtTile = f4_ext_dispatch.FoldExtTile;
pub const FoldExtSpec = f4_ext_dispatch.FoldExtSpec;
pub const prewarmFoldExt = f4_ext_dispatch.prewarmFoldExt;
pub const encodeFoldExt = f4_ext_dispatch.encodeFoldExt;
pub const encodeFoldExtFc = f4_ext_dispatch.encodeFoldExtFc;
pub const encodeFoldExtWithPso = f4_ext_dispatch.encodeFoldExtWithPso;
pub const FoldDet5Spec = f4_ext_dispatch.FoldDet5Spec;
pub const prewarmFoldDet5 = f4_ext_dispatch.prewarmFoldDet5;
pub const encodeFoldDet5 = f4_ext_dispatch.encodeFoldDet5;
pub const encodeFoldDet5Fc = f4_ext_dispatch.encodeFoldDet5Fc;
pub const encodeFoldDet5WithPso = f4_ext_dispatch.encodeFoldDet5WithPso;
pub const NarrowExtSpec = f4_ext_dispatch.NarrowExtSpec;
pub const prewarmNarrowExt = f4_ext_dispatch.prewarmNarrowExt;
pub const encodeNarrowExt = f4_ext_dispatch.encodeNarrowExt;
pub const encodeNarrowExtFc = f4_ext_dispatch.encodeNarrowExtFc;
pub const encodeNarrowExtWithPso = f4_ext_dispatch.encodeNarrowExtWithPso;
pub const NarrowM3Spec = f4_ext_dispatch.NarrowM3Spec;
pub const prewarmNarrowM3 = f4_ext_dispatch.prewarmNarrowM3;
pub const encodeNarrowM3 = f4_ext_dispatch.encodeNarrowM3;
pub const encodeNarrowM3Fc = f4_ext_dispatch.encodeNarrowM3Fc;
pub const encodeNarrowM3WithPso = f4_ext_dispatch.encodeNarrowM3WithPso;
pub const NarrowFusedSpec = f4_ext_dispatch.NarrowFusedSpec;
pub const encodeNarrowFused = f4_ext_dispatch.encodeNarrowFused;
pub const encodeNarrowFusedWithPso = f4_ext_dispatch.encodeNarrowFusedWithPso;

test {
    _ = graphs;
    _ = dense_fold;
    _ = dense_narrow;
    _ = dense_splitk;
    _ = rf_graphs;
    _ = rf_dispatch;
    _ = f4_ext_graphs;
    _ = f4_ext_dispatch;
}
