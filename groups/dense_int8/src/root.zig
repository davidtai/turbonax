// SPDX-License-Identifier: Apache-2.0
//! Public entry point for `turbonax_dense_int8` (`groups/dense_int8/`).

pub const common = @import("common.zig");
pub const graphs = @import("graphs.zig");
pub const dense_fold = @import("dense_fold.zig");
pub const dense_narrow = @import("dense_narrow.zig");

pub const DenseFoldSchedule = dense_fold.DenseFoldSchedule;
pub const DenseFoldSpec = dense_fold.DenseFoldSpec;
pub const encodeDenseFold = dense_fold.encodeDenseFold;
pub const foldGridTgs = dense_fold.foldGridTgs;

pub const DenseNarrowSpec = dense_narrow.DenseNarrowSpec;
pub const encodeDenseNarrow = dense_narrow.encodeDenseNarrow;
pub const narrowGridTgs = dense_narrow.narrowGridTgs;

test {
    _ = graphs;
    _ = dense_fold;
    _ = dense_narrow;
}
