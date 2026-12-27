// SPDX-License-Identifier: Apache-2.0
//! Public root module for `turbonax_qsa` (PR #5: composable Metal 4.0 QSA prefill, select, and S=1 decode).

pub const graphs = @import("graphs.zig");
pub const prep = @import("prep.zig");
pub const score_select = @import("score_select.zig");
pub const select_packed_fc = @import("select_packed_fc.zig");
pub const prefill = @import("prefill.zig");
pub const decode = @import("decode.zig");
pub const attn_prefill_epilogue = @import("attn_prefill_epilogue.zig");
pub const attn_prefill_qkv_prep = @import("attn_prefill_qkv_prep.zig");
pub const qk_norm_rope_256 = @import("qk_norm_rope_256.zig");
pub const verify_attn_epi = @import("verify_attn_epi.zig");
pub const verify_score_decode = @import("verify_score_decode.zig");
pub const verify_tree_sdpa = @import("verify_tree_sdpa.zig");
pub const bf16 = @import("bf16_qsa.zig");
pub const int8 = @import("int8_row_quant.zig");
pub const oq4e_attn_graphs = @import("oq4e_attn_graphs.zig");
pub const oq4e_attn_decode = @import("oq4e_attn_decode.zig");
pub const legacy_qsa_graphs = @import("legacy_qsa_graphs.zig");
pub const legacy_qsa = @import("legacy_qsa.zig");

pub const encodePrepIdxQ = prep.encodePrepIdxQ;
pub const encodePrepIdxQFc = prep.encodePrepIdxQFc;
pub const prewarmPrepIdxQFc = prep.prewarmPrepIdxQFc;
pub const buildPrepIdxQFnConstants = prep.buildPrepIdxQFnConstants;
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
pub const encodeSelectPackedFc = select_packed_fc.encodeSelectPackedFc;
pub const encodeSelectAutoFc = select_packed_fc.encodeSelectAutoFc;
pub const prewarmSelectPackedFc = select_packed_fc.prewarmSelectPackedFc;
pub const buildSelectPackedFnConstants = select_packed_fc.buildSelectPackedFnConstants;
pub const SelectPackedSpec = score_select.SelectPackedSpec;
pub const SelectPackedPolicy = score_select.SelectPackedPolicy;
pub const SELECT_SPLIT_G = score_select.SELECT_SPLIT_G;
pub const SELECT_SPLIT_TOPK = score_select.SELECT_SPLIT_TOPK;
pub const SELECT_SPLIT_MIN_NB = score_select.SELECT_SPLIT_MIN_NB;
pub const SELECT_SPLIT_MAX_NB = score_select.SELECT_SPLIT_MAX_NB;
pub const SELECT_SPLIT_MAX_ROWS = score_select.SELECT_SPLIT_MAX_ROWS;
pub const splitLocalScratchElems = score_select.splitLocalScratchElems;
pub const shouldUseSplitSelect = score_select.shouldUseSplitSelect;
pub const SelectSplitDType = score_select.SelectSplitDType;
pub const SelectSplitLocalSpec = score_select.SelectSplitLocalSpec;
pub const SelectSplitMergeSpec = score_select.SelectSplitMergeSpec;
pub const SelectSplitSpec = score_select.SelectSplitSpec;
pub const SelectAutoSpec = score_select.SelectAutoSpec;
pub const SelectAutoResult = score_select.SelectAutoResult;
pub const encodeSelectSplitLocal = score_select.encodeSelectSplitLocal;
pub const encodeSelectSplitLocalWithPso = score_select.encodeSelectSplitLocalWithPso;
pub const encodeSelectSplitMerge = score_select.encodeSelectSplitMerge;
pub const encodeSelectSplitMergeWithPso = score_select.encodeSelectSplitMergeWithPso;
pub const encodeSelectSplit = score_select.encodeSelectSplit;
pub const encodeSelectAuto = score_select.encodeSelectAuto;

pub const encodePrefillNaxI8Paired = prefill.encodePrefillNaxI8Paired;
pub const PrefillNaxI8PairedSpec = prefill.PrefillNaxI8PairedSpec;

pub const QsaDecodeSplitPlan = decode.QsaDecodeSplitPlan;
pub const encodeDecodeParts = decode.encodeDecodeParts;
pub const encodeDecodePartsFc = decode.encodeDecodePartsFc;
pub const prewarmDecodePartsFc = decode.prewarmDecodePartsFc;
pub const buildDecodePartsFnConstants = decode.buildDecodePartsFnConstants;
pub const DecodePartsFcKey = decode.DecodePartsFcKey;
pub const DecodePartsSpec = decode.DecodePartsSpec;
pub const encodeDecodeMerge = decode.encodeDecodeMerge;
pub const DecodeMergeSpec = decode.DecodeMergeSpec;
pub const QsaDecodeBatchedSplitPlan = decode.QsaDecodeBatchedSplitPlan;
pub const encodeDecodePartsBatched = decode.encodeDecodePartsBatched;
pub const DecodePartsBatchedSpec = decode.DecodePartsBatchedSpec;
pub const encodeDecodeMergeBatched = decode.encodeDecodeMergeBatched;
pub const DecodeMergeBatchedSpec = decode.DecodeMergeBatchedSpec;
pub const QsaDecodeTreeSplitPlan = decode.QsaDecodeTreeSplitPlan;
pub const DECODE_PARTS_TREE_BUNDLE = decode.DECODE_PARTS_TREE_BUNDLE;
pub const encodeDecodePartsTree = decode.encodeDecodePartsTree;
pub const encodeDecodePartsTreeWithPso = decode.encodeDecodePartsTreeWithPso;
pub const DecodePartsTreeSpec = decode.DecodePartsTreeSpec;
pub const encodeDecodeMergeTree = decode.encodeDecodeMergeTree;
pub const DecodeMergeTreeSpec = decode.DecodeMergeTreeSpec;

pub const encodeAttnGateMulQuantPrefill = attn_prefill_epilogue.encodeAttnGateMulQuantPrefill;
pub const AttnGateMulQuantPrefillSpec = attn_prefill_epilogue.AttnGateMulQuantPrefillSpec;
pub const encodeAttnPrefillQkvPrepQuant = attn_prefill_qkv_prep.encodeAttnPrefillQkvPrepQuant;
pub const AttnPrefillQkvPrepSpec = attn_prefill_qkv_prep.AttnPrefillQkvPrepSpec;
pub const ATTN_PREFILL_QKV_PREP_BF16_BUNDLE = attn_prefill_qkv_prep.ATTN_PREFILL_QKV_PREP_BF16_BUNDLE;
pub const encodeAttnPrefillQkvPrepKvBf16 = attn_prefill_qkv_prep.encodeAttnPrefillQkvPrepKvBf16;
pub const AttnPrefillQkvPrepKvBf16Spec = attn_prefill_qkv_prep.AttnPrefillQkvPrepKvBf16Spec;

pub const qkNormRope256Bundle = qk_norm_rope_256.qkNormRope256Bundle;
pub const encodeQkNormRope256 = qk_norm_rope_256.encodeQkNormRope256;
pub const encodeQkNormRope256WithPso = qk_norm_rope_256.encodeQkNormRope256WithPso;
pub const QkNormRope256Spec = qk_norm_rope_256.QkNormRope256Spec;

pub const encodeAttnGateMulRot = verify_attn_epi.encodeAttnGateMulRot;
pub const encodeAttnGateMulRotWithPso = verify_attn_epi.encodeAttnGateMulRotWithPso;
pub const AttnGateMulRotSpec = verify_attn_epi.AttnGateMulRotSpec;
pub const encodeAttnPrepJoinedKraw = verify_attn_epi.encodeAttnPrepJoinedKraw;
pub const encodeAttnPrepJoinedKrawWithPso = verify_attn_epi.encodeAttnPrepJoinedKrawWithPso;
pub const AttnPrepJoinedKrawSpec = verify_attn_epi.AttnPrepJoinedKrawSpec;
pub const encodeAttnPrepJoinedKrawIdxQ = verify_attn_epi.encodeAttnPrepJoinedKrawIdxQ;
pub const encodeAttnPrepJoinedKrawIdxQWithPso = verify_attn_epi.encodeAttnPrepJoinedKrawIdxQWithPso;
pub const AttnPrepJoinedKrawIdxQSpec = verify_attn_epi.AttnPrepJoinedKrawIdxQSpec;

pub const encodeScoreDecode = verify_score_decode.encodeScoreDecode;
pub const encodeScoreDecodeWithPso = verify_score_decode.encodeScoreDecodeWithPso;
pub const ScoreDecodeSpec = verify_score_decode.ScoreDecodeSpec;
pub const encodeScoreDecodeExtra = verify_score_decode.encodeScoreDecodeExtra;
pub const encodeScoreDecodeExtraWithPso = verify_score_decode.encodeScoreDecodeExtraWithPso;
pub const ScoreDecodeExtraSpec = verify_score_decode.ScoreDecodeExtraSpec;

pub const planTreeDecSoloSplits = verify_tree_sdpa.planTreeDecSoloSplits;
pub const encodeTreeDecSoloMultiq = verify_tree_sdpa.encodeTreeDecSoloMultiq;
pub const encodeTreeDecSoloMultiqWithPso = verify_tree_sdpa.encodeTreeDecSoloMultiqWithPso;
pub const TreeDecSoloSpec = verify_tree_sdpa.TreeDecSoloSpec;
pub const encodeSmallSMerge = verify_tree_sdpa.encodeSmallSMerge;
pub const encodeSmallSMergeWithPso = verify_tree_sdpa.encodeSmallSMergeWithPso;
pub const SmallSMergeSpec = verify_tree_sdpa.SmallSMergeSpec;

pub const encodeOq4ePrepQk = oq4e_attn_decode.encodeOq4ePrepQk;
pub const encodeOq4eDenseSdpaGate = oq4e_attn_decode.encodeOq4eDenseSdpaGate;
pub const encodeOq4eAttnGateMul = oq4e_attn_decode.encodeOq4eAttnGateMul;
pub const selectDenseSdpaPlan = oq4e_attn_decode.selectDenseSdpaPlan;
pub const Oq4ePrepQkSpec = oq4e_attn_decode.PrepQkSpec;
pub const Oq4eDenseSdpaGateSpec = oq4e_attn_decode.DenseSdpaGateSpec;
pub const Oq4eAttnGateMulSpec = oq4e_attn_decode.AttnGateMulSpec;
pub const Oq4eDenseSdpaScratch = oq4e_attn_decode.DenseSdpaScratch;
pub const Oq4eDenseSdpaPlan = oq4e_attn_decode.DenseSdpaPlan;

pub const encodeAttnPrefillQkvPrepBf16 = legacy_qsa.encodeAttnPrefillQkvPrepBf16;
pub const AttnPrefillQkvPrepBf16Spec = legacy_qsa.AttnPrefillQkvPrepBf16Spec;
pub const encodeSmallSParts = legacy_qsa.encodeSmallSParts;
pub const SmallSPartsSpec = legacy_qsa.SmallSPartsSpec;
pub const encodeTreeDecodeParts = legacy_qsa.encodeTreeDecodeParts;
pub const TreeDecodePartsSpec = legacy_qsa.TreeDecodePartsSpec;
pub const encodeDenseCausalNaxI8Paired = legacy_qsa.encodeDenseCausalNaxI8Paired;
pub const DenseCausalNaxI8PairedSpec = legacy_qsa.DenseCausalNaxI8PairedSpec;

test {
    _ = graphs;
    _ = prep;
    _ = score_select;
    _ = select_packed_fc;
    _ = prefill;
    _ = decode;
    _ = attn_prefill_epilogue;
    _ = attn_prefill_qkv_prep;
    _ = qk_norm_rope_256;
    _ = verify_attn_epi;
    _ = verify_score_decode;
    _ = verify_tree_sdpa;
    _ = bf16;
    _ = int8;
    _ = oq4e_attn_graphs;
    _ = oq4e_attn_decode;
    _ = legacy_qsa_graphs;
    _ = legacy_qsa;
}
