// SPDX-License-Identifier: Apache-2.0
//! Public root module for `turbonax_qsa` (PR #5: composable Metal 4.0 QSA prefill, select, and S=1 decode).

pub const graphs = @import("graphs.zig");
pub const prep = @import("prep.zig");
pub const score_select = @import("score_select.zig");
pub const prefill = @import("prefill.zig");
pub const decode = @import("decode.zig");
pub const attn_prefill_epilogue = @import("attn_prefill_epilogue.zig");
pub const attn_prefill_qkv_prep = @import("attn_prefill_qkv_prep.zig");
pub const qk_norm_rope_256 = @import("qk_norm_rope_256.zig");
pub const pool_norm_rope_quant = @import("pool_norm_rope_quant.zig");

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

pub const encodeAttnGateMulQuantPrefill = attn_prefill_epilogue.encodeAttnGateMulQuantPrefill;
pub const AttnGateMulQuantPrefillSpec = attn_prefill_epilogue.AttnGateMulQuantPrefillSpec;
pub const encodeAttnPrefillQkvPrepQuant = attn_prefill_qkv_prep.encodeAttnPrefillQkvPrepQuant;
pub const AttnPrefillQkvPrepSpec = attn_prefill_qkv_prep.AttnPrefillQkvPrepSpec;

pub const qkNormRope256Bundle = qk_norm_rope_256.qkNormRope256Bundle;
pub const encodeQkNormRope256 = qk_norm_rope_256.encodeQkNormRope256;
pub const encodeQkNormRope256WithPso = qk_norm_rope_256.encodeQkNormRope256WithPso;
pub const QkNormRope256Spec = qk_norm_rope_256.QkNormRope256Spec;

pub const poolNormRopeQuantBundle = pool_norm_rope_quant.poolNormRopeQuantBundle;
pub const encodePoolNormRopeQuant = pool_norm_rope_quant.encodePoolNormRopeQuant;
pub const encodePoolNormRopeQuantWithPso = pool_norm_rope_quant.encodePoolNormRopeQuantWithPso;
pub const PoolNormRopeQuantSpec = pool_norm_rope_quant.PoolNormRopeQuantSpec;

test {
    _ = graphs;
    _ = prep;
    _ = score_select;
    _ = prefill;
    _ = decode;
    _ = attn_prefill_epilogue;
    _ = attn_prefill_qkv_prep;
    _ = qk_norm_rope_256;
    _ = pool_norm_rope_quant;
}
