// SPDX-License-Identifier: Apache-2.0
//! Public root module for `turbonax_qsa` (PR #5: composable Metal 4.0 QSA prefill, select, and S=1 decode).

pub const graphs = @import("graphs.zig");
pub const prep = @import("prep.zig");
pub const score_select = @import("score_select.zig");
pub const prefill = @import("prefill.zig");
pub const decode = @import("decode.zig");

pub const encodePrepIdxQ = prep.encodePrepIdxQ;
pub const PrepIdxQSpec = prep.PrepIdxQSpec;
pub const planKvStatsSplits = prep.planKvStatsSplits;
pub const encodeKvStatsPart = prep.encodeKvStatsPart;
pub const KvStatsPartSpec = prep.KvStatsPartSpec;
pub const encodeKvStatsMerge = prep.encodeKvStatsMerge;
pub const KvStatsMergeSpec = prep.KvStatsMergeSpec;
pub const encodeKvPrep256 = prep.encodeKvPrep256;
pub const KvPrep256Spec = prep.KvPrep256Spec;

pub const encodeScoreI8 = score_select.encodeScoreI8;
pub const ScoreI8Spec = score_select.ScoreI8Spec;
pub const computeScoreI8Nsh = score_select.computeScoreI8Nsh;
pub const encodeSelectPacked = score_select.encodeSelectPacked;
pub const SelectPackedSpec = score_select.SelectPackedSpec;
pub const SelectPackedPolicy = score_select.SelectPackedPolicy;

pub const encodePrefillNaxI8Paired = prefill.encodePrefillNaxI8Paired;
pub const PrefillNaxI8PairedSpec = prefill.PrefillNaxI8PairedSpec;

pub const QsaDecodeSplitPlan = decode.QsaDecodeSplitPlan;
pub const encodeDecodeParts = decode.encodeDecodeParts;
pub const DecodePartsSpec = decode.DecodePartsSpec;
pub const encodeDecodeMerge = decode.encodeDecodeMerge;
pub const DecodeMergeSpec = decode.DecodeMergeSpec;

test {
    _ = graphs;
    _ = prep;
    _ = score_select;
    _ = prefill;
    _ = decode;
}
