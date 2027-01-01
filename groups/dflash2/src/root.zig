// SPDX-License-Identifier: Apache-2.0
//! TurboNAX v2 DFlash2 drafter & selector kernel group (`groups/dflash2/`).

pub const graphs = @import("graphs.zig");
pub const dispatch = @import("dispatch.zig");
pub const pool_dispatch = @import("pool_dispatch.zig");
pub const sampled_select_dispatch = @import("sampled_select_dispatch.zig");
pub const request_table = @import("request_table");

pub const Error = dispatch.Error;
pub const AttnSplitPlan = dispatch.AttnSplitPlan;
pub const DEFAULT_ATTN_SPLIT_WANT = dispatch.DEFAULT_ATTN_SPLIT_WANT;
pub const planAttnSplits = dispatch.planAttnSplits;

pub const dyn_conv_s0_bundle = dispatch.dyn_conv_s0_bundle;
pub const dyn_conv_s1_bundle = dispatch.dyn_conv_s1_bundle;
pub const dyn_conv_s0_lb2_bundle = dispatch.dyn_conv_s0_lb2_bundle;
pub const dyn_conv_s0_lb3_bundle = dispatch.dyn_conv_s0_lb3_bundle;
pub const dyn_conv_s0_lb4_bundle = dispatch.dyn_conv_s0_lb4_bundle;
pub const dyn_conv_s0_lb8_bundle = dispatch.dyn_conv_s0_lb8_bundle;
pub const dyn_conv_s1_lb2_bundle = dispatch.dyn_conv_s1_lb2_bundle;
pub const dyn_conv_s1_lb3_bundle = dispatch.dyn_conv_s1_lb3_bundle;
pub const dyn_conv_s1_lb4_bundle = dispatch.dyn_conv_s1_lb4_bundle;
pub const dyn_conv_s1_lb8_bundle = dispatch.dyn_conv_s1_lb8_bundle;
pub const dynConvBundleFor = dispatch.dynConvBundleFor;
pub const kv_norm_rope_bundle = dispatch.kv_norm_rope_bundle;
pub const kv_norm_rope_ring_bundle = dispatch.kv_norm_rope_ring_bundle;
pub const qkv_norm_rope_bundle = dispatch.qkv_norm_rope_bundle;
pub const swiglu_bundle = dispatch.swiglu_bundle;
pub const attn_part_bundle = dispatch.attn_part_bundle;
pub const attn_merge_bundle = dispatch.attn_merge_bundle;
pub const edges_probs_bundle = dispatch.edges_probs_bundle;
pub const scatter_probs_bundle = dispatch.scatter_probs_bundle;
pub const sampled_select_bundle = dispatch.sampled_select_bundle;
pub const overlap_verdict_bundle = dispatch.overlap_verdict_bundle;
pub const qkv_norm_rope_ragged_bundle = pool_dispatch.qkv_norm_rope_ragged_bundle;
pub const dyn_conv_s0_ragged_bundle = pool_dispatch.dyn_conv_s0_ragged_bundle;
pub const kv_norm_rope_ring_pool_bundle = pool_dispatch.kv_norm_rope_ring_pool_bundle;
pub const attn_part_pool_bundle = pool_dispatch.attn_part_pool_bundle;
pub const edges_probs_batch_bundle = pool_dispatch.edges_probs_batch_bundle;
pub const allServedPoolBundles = pool_dispatch.allServedPoolBundles;

pub const DynConvSpec = dispatch.DynConvSpec;
pub const KvNormRopeSpec = dispatch.KvNormRopeSpec;
pub const KvNormRopeRingSpec = dispatch.KvNormRopeRingSpec;
pub const QkvNormRopeSpec = dispatch.QkvNormRopeSpec;
pub const AttnPartSpec = dispatch.AttnPartSpec;
pub const AttnMergeSpec = dispatch.AttnMergeSpec;
pub const EdgesProbsSpec = dispatch.EdgesProbsSpec;
pub const ScatterProbsSpec = dispatch.ScatterProbsSpec;
pub const SampledSelectSpec = dispatch.SampledSelectSpec;
pub const OverlapVerdictSpec = dispatch.OverlapVerdictSpec;
pub const QkvNormRopeRaggedSpec = pool_dispatch.QkvNormRopeRaggedSpec;
pub const DynConvRaggedSpec = pool_dispatch.DynConvRaggedSpec;
pub const KvNormRopeRingPoolRow = pool_dispatch.KvNormRopeRingPoolRow;
pub const KvNormRopeRingPoolSpec = pool_dispatch.KvNormRopeRingPoolSpec;
pub const AttnPoolReqMeta = pool_dispatch.AttnPoolReqMeta;
pub const AttnPoolSplitPlan = pool_dispatch.AttnPoolSplitPlan;
pub const AttnPartPoolSpec = pool_dispatch.AttnPartPoolSpec;
pub const EdgesProbsBatchSpec = pool_dispatch.EdgesProbsBatchSpec;

pub const validateDynConv = dispatch.validateDynConv;
pub const encodeDynConvWithPso = dispatch.encodeDynConvWithPso;
pub const validateKvNormRope = dispatch.validateKvNormRope;
pub const encodeKvNormRopeWithPso = dispatch.encodeKvNormRopeWithPso;
pub const validateKvNormRopeRing = dispatch.validateKvNormRopeRing;
pub const encodeKvNormRopeRingWithPso = dispatch.encodeKvNormRopeRingWithPso;
pub const validateQkvNormRope = dispatch.validateQkvNormRope;
pub const encodeQkvNormRopeWithPso = dispatch.encodeQkvNormRopeWithPso;
pub const validateSwiglu = dispatch.validateSwiglu;
pub const encodeSwigluWithPso = dispatch.encodeSwigluWithPso;
pub const validateAttnPart = dispatch.validateAttnPart;
pub const encodeAttnPartWithPso = dispatch.encodeAttnPartWithPso;
pub const validateAttnMerge = dispatch.validateAttnMerge;
pub const encodeAttnMergeWithPso = dispatch.encodeAttnMergeWithPso;
pub const validateEdgesProbs = dispatch.validateEdgesProbs;
pub const encodeEdgesProbsWithPso = dispatch.encodeEdgesProbsWithPso;
pub const validateScatterProbs = dispatch.validateScatterProbs;
pub const encodeScatterProbsWithPso = dispatch.encodeScatterProbsWithPso;
pub const validateSampledSelect = dispatch.validateSampledSelect;
pub const sampledSelectFnConstants = sampled_select_dispatch.sampledSelectFnConstants;
pub const compileSampledSelectPipeline = sampled_select_dispatch.compileSampledSelectPipeline;
pub const encodeSampledSelectWithPso = sampled_select_dispatch.encodeSampledSelectWithPso;
pub const encodeSampledSelect = sampled_select_dispatch.encodeSampledSelect;
pub const validateOverlapVerdict = dispatch.validateOverlapVerdict;
pub const encodeOverlapVerdictWithPso = dispatch.encodeOverlapVerdictWithPso;
pub const checkPackedRequests = pool_dispatch.checkPackedRequests;
pub const planAttnPoolSplits = pool_dispatch.planAttnPoolSplits;
pub const validateQkvNormRopeRagged = pool_dispatch.validateQkvNormRopeRagged;
pub const encodeQkvNormRopeRaggedWithPso = pool_dispatch.encodeQkvNormRopeRaggedWithPso;
pub const validateDynConvRagged = pool_dispatch.validateDynConvRagged;
pub const encodeDynConvRaggedWithPso = pool_dispatch.encodeDynConvRaggedWithPso;
pub const validateKvNormRopeRingPool = pool_dispatch.validateKvNormRopeRingPool;
pub const encodeKvNormRopeRingPoolWithPso = pool_dispatch.encodeKvNormRopeRingPoolWithPso;
pub const encodeAttnPartPoolWithPso = pool_dispatch.encodeAttnPartPoolWithPso;
pub const validateEdgesProbsBatch = pool_dispatch.validateEdgesProbsBatch;
pub const encodeEdgesProbsBatchWithPso = pool_dispatch.encodeEdgesProbsBatchWithPso;

test {
    _ = graphs;
    _ = dispatch;
    _ = pool_dispatch;
    _ = sampled_select_dispatch;
}
