// SPDX-License-Identifier: Apache-2.0
//! Public root module for `turbonax_nax_int8`.

const qs = @import("quicksilver");
pub const graphs = @import("graphs.zig");
pub const dispatch = @import("dispatch.zig");
pub const swiglu_rot = @import("swiglu_rot.zig");
pub const sum_topk_shared = @import("sum_topk_shared.zig");
pub const moe_route_gate = @import("moe_route_gate.zig");
pub const prefill_router_i8 = @import("prefill_router_i8.zig");
pub const prefill_route_sort = @import("prefill_route_sort.zig");
pub const moe_det5_finalize = @import("moe_det5_finalize.zig");
pub const moe_coop_b256 = @import("moe_coop_b256.zig");
pub const hint4l_moe_grouped = @import("hint4l_moe_grouped.zig");
pub const hint4l_moe_hybrid = @import("hint4l_moe_hybrid.zig");
pub const hint4v2_unpack = @import("hint4v2_unpack.zig");
pub const moe_dense_stage1 = @import("moe_dense_stage1.zig");
pub const q2_lm_head = @import("q2_lm_head.zig");
pub const generic_dispatch = @import("generic_dispatch.zig");
pub const moe_det_i32 = @import("moe_det_i32.zig");
pub const w8a16_graphs = @import("w8a16_graphs.zig");
pub const w8a16 = @import("w8a16.zig");
pub const legacy_moe_graphs = @import("legacy_moe_graphs.zig");
pub const legacy_moe = @import("legacy_moe.zig");
pub const f5a_graphs = @import("f5a_graphs.zig");
pub const f5a_rules = @import("f5a_rules.zig");
pub const f5a_dispatch = @import("f5a_dispatch.zig");
pub const f5b_graphs = @import("f5b_graphs.zig");
pub const f5b_dispatch = @import("f5b_dispatch.zig");
pub const moe_unified_graphs = @import("moe_unified_graphs.zig");
pub const moe_unified = @import("moe_unified.zig");

pub const encodeGemv = dispatch.encodeGemv;
pub const encodeGemvFc = dispatch.encodeGemvFc;
pub const prewarmGemvFc = dispatch.prewarmGemvFc;
pub const buildGemvFnConstants = dispatch.buildGemvFnConstants;
pub const encodeGemvInlineRotM1 = dispatch.encodeGemvInlineRotM1;
pub const encodeGemvInlineRotM1Fc = dispatch.encodeGemvInlineRotM1Fc;
pub const prewarmGemvInlineRotM1Fc = dispatch.prewarmGemvInlineRotM1Fc;
pub const buildGemvInlineRotM1FnConstants = dispatch.buildGemvInlineRotM1FnConstants;
pub const GemvSpec = dispatch.GemvSpec;
pub const encodeHintGemv = dispatch.encodeHintGemv;
pub const encodeHintGemvFc = dispatch.encodeHintGemvFc;
pub const prewarmHintGemvFc = dispatch.prewarmHintGemvFc;
pub const buildHintGemvFnConstants = dispatch.buildHintGemvFnConstants;
pub const HintGemvSpec = dispatch.HintGemvSpec;
pub const allServedHintGemvBundles = dispatch.allServedHintGemvBundles;
pub const Q2Pass1Kernel = q2_lm_head.Q2Pass1Kernel;
pub const selectQ2Pass1Kernel = q2_lm_head.selectQ2Pass1Kernel;
pub const numTgsForPass1Kernel = q2_lm_head.numTgsForPass1Kernel;
pub const q2Pass1BundleFor = q2_lm_head.q2Pass1BundleFor;
pub const allWideNaxPass1Bundles = q2_lm_head.allWideNaxPass1Bundles;
pub const encodeQ2WideNaxWithPso = q2_lm_head.encodeQ2WideNaxWithPso;
pub const encodeQ2WideNaxM128Bn64WithPso = q2_lm_head.encodeQ2WideNaxM128Bn64WithPso;
pub const encodeQ2Pass1WithPso = q2_lm_head.encodeQ2Pass1WithPso;
pub const Q2RerankBlkFcKey = q2_lm_head.Q2RerankBlkFcKey;
pub const buildQ2RerankBlkLseFnConstants = q2_lm_head.buildQ2RerankBlkLseFnConstants;
pub const prewarmQ2RerankBlkLseFc = q2_lm_head.prewarmQ2RerankBlkLseFc;
pub const encodeQ2RerankBlkLseFc = q2_lm_head.encodeQ2RerankBlkLseFc;
pub const HintV2ToQ2Spec = q2_lm_head.HintV2ToQ2Spec;
pub const Q2RerankBlkHintV2Spec = q2_lm_head.Q2RerankBlkHintV2Spec;
pub const hintV2ToQ2BundleFor = q2_lm_head.hintV2ToQ2BundleFor;
pub const q2RerankBlkHintV2BundleFor = q2_lm_head.q2RerankBlkHintV2BundleFor;
pub const allServedHintV2Q2Bundles = q2_lm_head.allServedHintV2Q2Bundles;
pub const encodeHintV2ToQ2WithPso = q2_lm_head.encodeHintV2ToQ2WithPso;
pub const buildQ2RerankBlkHintV2LseFnConstants = q2_lm_head.buildQ2RerankBlkHintV2LseFnConstants;
pub const prewarmQ2RerankBlkHintV2LseFc = q2_lm_head.prewarmQ2RerankBlkHintV2LseFc;
pub const encodeQ2RerankBlkHintV2LseFc = q2_lm_head.encodeQ2RerankBlkHintV2LseFc;
pub const encodeQ2RerankBlkHintV2WithPso = q2_lm_head.encodeQ2RerankBlkHintV2WithPso;
pub const encodeSwigluRot = swiglu_rot.encodeSwigluRot;
pub const SwigluRotSpec = swiglu_rot.SwigluRotSpec;
pub const encodeSumTopkShared = sum_topk_shared.encodeSumTopkShared;
pub const encodeSumTopkSharedWithPso = sum_topk_shared.encodeSumTopkSharedWithPso;
pub const encodeSumTopkSharedTg32 = sum_topk_shared.encodeSumTopkSharedTg32;
pub const encodeSumTopkSharedTg32WithPso = sum_topk_shared.encodeSumTopkSharedTg32WithPso;
pub const SumTopkSpec = sum_topk_shared.SumTopkSpec;
pub const encodeSumTopkSharedInv = sum_topk_shared.encodeSumTopkSharedInv;
pub const SumTopkInvSpec = sum_topk_shared.SumTopkInvSpec;
pub const encodeMoeGroupSmallMDesc = moe_route_gate.encodeMoeGroupSmallMDesc;
pub const encodeMoeGroupSmallMDescWithPso = moe_route_gate.encodeMoeGroupSmallMDescWithPso;
pub const GroupSmallMSpec = moe_route_gate.GroupSmallMSpec;
pub const encodeMoeGroupSmallMHybrid = moe_route_gate.encodeMoeGroupSmallMHybrid;
pub const encodeMoeRotRouterGate = moe_route_gate.encodeMoeRotRouterGate;
pub const encodeMoeRotRouterGateEk = moe_route_gate.encodeMoeRotRouterGateEk;
pub const prewarmMoeRotRouterGateEk = moe_route_gate.prewarmMoeRotRouterGateEk;
pub const selectRotRouterGate = moe_route_gate.selectRotRouterGate;
pub const encodeMoeRouterSoftmax = moe_route_gate.encodeMoeRouterSoftmax;
pub const encodeMoeRouterSoftmaxGate = moe_route_gate.encodeMoeRouterSoftmaxGate;
pub const encodeMoeDet5BuildTable = moe_det5_finalize.encodeMoeDet5BuildTable;
pub const encodeMoeDetI32FinDet5SharedBf16 = moe_det5_finalize.encodeMoeDetI32FinDet5SharedBf16;
pub const encodeMoeDetI32FinDet5F32 = moe_det5_finalize.encodeMoeDetI32FinDet5F32;
pub const Det5BuildTableSpec = moe_det5_finalize.Det5BuildTableSpec;
pub const Det5FinSharedBf16Spec = moe_det5_finalize.Det5FinSharedBf16Spec;
pub const Det5FinF32Spec = moe_det5_finalize.Det5FinF32Spec;
pub const HintFormatFacts = hint4l_moe_hybrid.HintFormatFacts;
pub const HintPromptFormat = hint4l_moe_hybrid.HintPromptFormat;
pub const HintPromptStage = hint4l_moe_hybrid.HintPromptStage;
pub const HintPromptPath = hint4l_moe_hybrid.HintPromptPath;
pub const HintPromptSelectError = hint4l_moe_hybrid.HintPromptSelectError;
pub const hintFormatFacts = hint4l_moe_hybrid.hintFormatFacts;
pub const requireServedTrunkDecodeFormat = hint4l_moe_hybrid.requireServedTrunkDecodeFormat;
pub const selectHintPromptPath = hint4l_moe_hybrid.selectHintPromptPath;
pub const hybridPromptBundles = hint4l_moe_hybrid.hybridPromptBundles;
pub const prewarmHybridPrompt = hint4l_moe_hybrid.prewarmHybridPrompt;
pub const coopPromptBundles = moe_coop_b256.coopPromptBundles;
pub const prewarmCoopPrompt = moe_coop_b256.prewarmCoopPrompt;
pub const hint4v2UnpackBundle = hint4v2_unpack.hint4v2UnpackBundle;
pub const prewarmHint4v2Unpack = hint4v2_unpack.prewarmHint4v2Unpack;
pub const encodeHint4v2Unpack = hint4v2_unpack.encodeHint4v2Unpack;
pub const encodeHint4v2UnpackWithPso = hint4v2_unpack.encodeHint4v2UnpackWithPso;
pub const prewarmHintTrunkUnpack = hint4v2_unpack.prewarmHintTrunkUnpack;
pub const encodeHintTrunkUnpack = hint4v2_unpack.encodeHintTrunkUnpack;
pub const encodeHintTrunkUnpackWithPso = hint4v2_unpack.encodeHintTrunkUnpackWithPso;
pub const Hint4v2UnpackSpec = hint4v2_unpack.Hint4v2UnpackSpec;

/// All 8 served prompt expert PSO bundles (4 Hybrid M=17..511 + 4 Inline Coop B256) for `fmt`.
pub fn hintPromptBundles(fmt: HintPromptFormat) [8]qs.KernelBundle {
    const h = hybridPromptBundles(fmt);
    const c = coopPromptBundles(fmt);
    return .{ h[0], h[1], h[2], h[3], c[0], c[1], c[2], c[3] };
}

/// Prewarm all served prompt expert PSOs for `fmt` at model load (`rt_jit == 0`),
/// including the large-prefill (`S1: 5121..63488`, `S2: 7169..63488` for HINT4v2) G16 -> INT8 unpack PSO for HINTv2 formats.
pub fn prewarmHintPrompt(dev: qs.Device, cache: *qs.PipelineCache, fmt: HintPromptFormat) dispatch.DispatchError!void {
    try prewarmHybridPrompt(dev, cache, fmt);
    try prewarmCoopPrompt(dev, cache, fmt);
    if (fmt != .hint4l) try prewarmHint4v2Unpack(dev, cache, fmt);
}

pub const encodeHint4lMoeGroupedS1 = hint4l_moe_grouped.encodeHint4lMoeGroupedS1;
pub const encodeHint4lMoeGroupedS1WithPso = hint4l_moe_grouped.encodeHint4lMoeGroupedS1WithPso;
pub const encodeHint4lMoeGroupedS2 = hint4l_moe_grouped.encodeHint4lMoeGroupedS2;
pub const encodeHint4lMoeGroupedS2WithPso = hint4l_moe_grouped.encodeHint4lMoeGroupedS2WithPso;
pub const Hint4lGroupedS1Spec = hint4l_moe_grouped.Hint4lGroupedS1Spec;
pub const Hint4lGroupedS2Spec = hint4l_moe_grouped.Hint4lGroupedS2Spec;
pub const groupedRouteBundles = hint4l_moe_grouped.groupedRouteBundles;
pub const prewarmGroupedRoute = hint4l_moe_grouped.prewarmGroupedRoute;
pub const encodeHint4lMoeColdS1 = hint4l_moe_hybrid.encodeHint4lMoeColdS1;
pub const encodeHint4lMoeColdS1WithPso = hint4l_moe_hybrid.encodeHint4lMoeColdS1WithPso;
pub const encodeHint4lMoeHotS1 = hint4l_moe_hybrid.encodeHint4lMoeHotS1;
pub const encodeHint4lMoeHotS1WithPso = hint4l_moe_hybrid.encodeHint4lMoeHotS1WithPso;
pub const encodeHint4lMoeColdS2 = hint4l_moe_hybrid.encodeHint4lMoeColdS2;
pub const encodeHint4lMoeColdS2WithPso = hint4l_moe_hybrid.encodeHint4lMoeColdS2WithPso;
pub const encodeHint4lMoeHotS2 = hint4l_moe_hybrid.encodeHint4lMoeHotS2;
pub const encodeHint4lMoeHotS2WithPso = hint4l_moe_hybrid.encodeHint4lMoeHotS2WithPso;
pub const Hint4lColdS1Spec = hint4l_moe_hybrid.Hint4lColdS1Spec;
pub const Hint4lHotS1Spec = hint4l_moe_hybrid.Hint4lHotS1Spec;
pub const Hint4lColdS2Spec = hint4l_moe_hybrid.Hint4lColdS2Spec;
pub const Hint4lHotS2Spec = hint4l_moe_hybrid.Hint4lHotS2Spec;
pub const GroupSmallMHybridSpec = moe_route_gate.GroupSmallMHybridSpec;
pub const RotRouterGateSpec = moe_route_gate.RotRouterGateSpec;
pub const RouterSoftmaxSpec = moe_route_gate.RouterSoftmaxSpec;
pub const RouterSoftmaxGateSpec = moe_route_gate.RouterSoftmaxGateSpec;
pub const encodeMoeRouterTopkGatePrefillI8 = prefill_router_i8.encodeMoeRouterTopkGatePrefillI8;
pub const encodeMoeRouterSplitNGemmI8 = prefill_router_i8.encodeMoeRouterSplitNGemmI8;
pub const encodeMoeRouterSplitNSoftmaxI8 = prefill_router_i8.encodeMoeRouterSplitNSoftmaxI8;
pub const PrefillRouterI8Spec = prefill_router_i8.PrefillRouterI8Spec;
pub const RouterSplitNGemmSpec = prefill_router_i8.RouterSplitNGemmSpec;
pub const RouterSplitNSoftmaxSpec = prefill_router_i8.RouterSplitNSoftmaxSpec;
pub const encodeMoeRouteTilesB256 = prefill_route_sort.encodeMoeRouteTilesB256;
pub const encodeMoeRouteHistB256 = prefill_route_sort.encodeMoeRouteHistB256;
pub const encodeMoeRouteScanB256 = prefill_route_sort.encodeMoeRouteScanB256;
pub const encodeMoeRouteScatterB256 = prefill_route_sort.encodeMoeRouteScatterB256;
pub const encodeMoeRouteParFastInv = prefill_route_sort.encodeMoeRouteParFastInv;
pub const encodeMoeRouteParPass1 = prefill_route_sort.encodeMoeRouteParPass1;
pub const encodeMoeRouteParPass2Inv = prefill_route_sort.encodeMoeRouteParPass2Inv;
pub const RouteTilesB256Spec = prefill_route_sort.RouteTilesB256Spec;
pub const RouteHistB256Spec = prefill_route_sort.RouteHistB256Spec;
pub const RouteScanB256Spec = prefill_route_sort.RouteScanB256Spec;
pub const RouteScatterB256Spec = prefill_route_sort.RouteScatterB256Spec;
pub const RouteParFastInvSpec = prefill_route_sort.RouteParFastInvSpec;
pub const RouteParPass1Spec = prefill_route_sort.RouteParPass1Spec;
pub const RouteParPass2InvSpec = prefill_route_sort.RouteParPass2InvSpec;
pub const encodeMoeCoopStage1DirectB256 = moe_coop_b256.encodeMoeCoopStage1DirectB256;
pub const encodeMoeCoopStage1DirectB256SplitW = moe_coop_b256.encodeMoeCoopStage1DirectB256SplitW;
pub const encodeMoeCoopStage1Hint4lB256 = moe_coop_b256.encodeMoeCoopStage1Hint4lB256;
pub const encodeMoeCoopStage1Hint4lB256WithPso = moe_coop_b256.encodeMoeCoopStage1Hint4lB256WithPso;
pub const encodeMoeCoopStage1Hint4lB256Variant = moe_coop_b256.encodeMoeCoopStage1Hint4lB256Variant;
pub const encodeMoeCoopStage1Hint4lB256VariantWithPso = moe_coop_b256.encodeMoeCoopStage1Hint4lB256VariantWithPso;
pub const Stage1Hint4lVariant = moe_coop_b256.Stage1Hint4lVariant;
pub const selectStage1Hint4lVariant = moe_coop_b256.selectStage1Hint4lVariant;
pub const STAGE1_HINT4L_KO32_MAX_M = moe_coop_b256.STAGE1_HINT4L_KO32_MAX_M;
pub const Stage2BmVariant = moe_coop_b256.Stage2BmVariant;
pub const selectStage2Hint4lVariant = moe_coop_b256.selectStage2Hint4lVariant;
pub const STAGE2_HINT4L_BM32_MAX_M = moe_coop_b256.STAGE2_HINT4L_BM32_MAX_M;
pub const encodeMoeCoopStage2Det5B256 = moe_coop_b256.encodeMoeCoopStage2Det5B256;
pub const encodeMoeCoopStage2Det5Hint4lB256 = moe_coop_b256.encodeMoeCoopStage2Det5Hint4lB256;
pub const encodeMoeCoopStage2Det5Hint4lB256WithPso = moe_coop_b256.encodeMoeCoopStage2Det5Hint4lB256WithPso;
pub const CoopStage1Spec = moe_coop_b256.CoopStage1Spec;
pub const CoopStage1SplitWSpec = moe_coop_b256.CoopStage1SplitWSpec;
pub const CoopStage1Hint4lSpec = moe_coop_b256.CoopStage1Hint4lSpec;
pub const STAGE1_HINT4L_DOMAIN = moe_coop_b256.STAGE1_HINT4L_DOMAIN;
pub const CoopStage2Det5Spec = moe_coop_b256.CoopStage2Det5Spec;
pub const CoopStage2Det5Hint4lSpec = moe_coop_b256.CoopStage2Det5Hint4lSpec;
pub const STAGE2_HINT4L_BM32_DOMAIN = moe_coop_b256.STAGE2_HINT4L_BM32_DOMAIN;
pub const STAGE2_HINT4L_BM64_DOMAIN = moe_coop_b256.STAGE2_HINT4L_BM64_DOMAIN;
pub const encodeMoeDenseStage1SwigluQuantB256 = moe_dense_stage1.encodeMoeDenseStage1SwigluQuantB256;
pub const DenseStage1Spec = moe_dense_stage1.DenseStage1Spec;
pub const encodeW8A16B256PreRotated = w8a16.encodeW8A16B256PreRotated;
pub const encodeW8A16B256PreRotatedMulti3 = w8a16.encodeW8A16B256PreRotatedMulti3;
pub const encodeW8A16B256RotX = w8a16.encodeW8A16B256RotX;
pub const encodeW8A16HwPreRotated = w8a16.encodeW8A16HwPreRotated;
pub const encodeW8A16HwPreRotatedMulti3 = w8a16.encodeW8A16HwPreRotatedMulti3;
pub const W8A16B256Spec = w8a16.W8A16B256Spec;
pub const W8A16B256Multi3Spec = w8a16.W8A16B256Multi3Spec;
pub const W8A16B256RotXSpec = w8a16.W8A16B256RotXSpec;
pub const W8A16HwSpec = w8a16.W8A16HwSpec;
pub const W8A16HwMulti3Spec = w8a16.W8A16HwMulti3Spec;
pub const W8A16Bm = w8a16.W8A16Bm;
pub const W8A16Cfg = w8a16.W8A16Cfg;
pub const W8A16HwCfg = w8a16.W8A16HwCfg;
pub const encodeMoeAddSharedGate = legacy_moe.encodeMoeAddSharedGate;
pub const MoeAddSharedGateSpec = legacy_moe.MoeAddSharedGateSpec;
pub const encodeMoeGatherX = legacy_moe.encodeMoeGatherX;
pub const MoeGatherXSpec = legacy_moe.MoeGatherXSpec;
pub const encodeMoeSwigluQuant = legacy_moe.encodeMoeSwigluQuant;
pub const MoeSwigluQuantSpec = legacy_moe.MoeSwigluQuantSpec;
pub const encodeMoeCoopStage1PreB256 = legacy_moe.encodeMoeCoopStage1PreB256;
pub const MoeCoopStage1PreB256Spec = legacy_moe.MoeCoopStage1PreB256Spec;
pub const encodeHint4lMoeRegdirectS1 = legacy_moe.encodeHint4lMoeRegdirectS1;
pub const Hint4lMoeRegdirectS1Spec = legacy_moe.Hint4lMoeRegdirectS1Spec;
pub const encodeHint4lMoeRegdirectS2 = legacy_moe.encodeHint4lMoeRegdirectS2;
pub const Hint4lMoeRegdirectS2Spec = legacy_moe.Hint4lMoeRegdirectS2Spec;
pub const encodeHint4v2MoeRegdirectS1 = legacy_moe.encodeHint4v2MoeRegdirectS1;
pub const encodeHint4v2MoeRegdirectS1WithPso = legacy_moe.encodeHint4v2MoeRegdirectS1WithPso;
pub const Hint4v2MoeRegdirectS1Spec = legacy_moe.Hint4v2MoeRegdirectS1Spec;
pub const encodeHint4v2MoeRegdirectS2 = legacy_moe.encodeHint4v2MoeRegdirectS2;
pub const encodeHint4v2MoeRegdirectS2WithPso = legacy_moe.encodeHint4v2MoeRegdirectS2WithPso;
pub const Hint4v2MoeRegdirectS2Spec = legacy_moe.Hint4v2MoeRegdirectS2Spec;
pub const regdirectHint4v2Bundles = legacy_moe.regdirectHint4v2Bundles;
pub const prewarmRegdirectHint4v2 = legacy_moe.prewarmRegdirectHint4v2;
pub const RegdirectSwitches = legacy_moe.RegdirectSwitches;
pub const regdirectBundles = legacy_moe.regdirectBundles;
pub const allRegdirectBundles = legacy_moe.allRegdirectBundles;
pub const prewarmRegdirect = legacy_moe.prewarmRegdirect;
pub const HintV2MoeRegdirectS1Spec = legacy_moe.HintV2MoeRegdirectS1Spec;
pub const HintV2MoeRegdirectS2Spec = legacy_moe.HintV2MoeRegdirectS2Spec;
pub const encodeHintV2MoeRegdirectS1 = legacy_moe.encodeHintV2MoeRegdirectS1;
pub const encodeHintV2MoeRegdirectS1WithPso = legacy_moe.encodeHintV2MoeRegdirectS1WithPso;
pub const encodeHintV2MoeRegdirectS2 = legacy_moe.encodeHintV2MoeRegdirectS2;
pub const encodeHintV2MoeRegdirectS2WithPso = legacy_moe.encodeHintV2MoeRegdirectS2WithPso;
pub const MoeUnifiedPack = moe_unified.Pack;
pub const MoeUnifiedS1Spec = moe_unified.MoeUnifiedS1Spec;
pub const MoeUnifiedS1RouterSpec = moe_unified.MoeUnifiedS1RouterSpec;
pub const MoeUnifiedS2Spec = moe_unified.MoeUnifiedS2Spec;
pub const MoeUnifiedVerifySpec = moe_unified.MoeUnifiedVerifySpec;
pub const MoeUnifiedStage = moe_unified.MoeUnifiedStage;
pub const MoeUnifiedPrewarmEntry = moe_unified.MoeUnifiedPrewarmEntry;
pub const MoeUnifiedPrewarmSpec = moe_unified.MoeUnifiedPrewarmSpec;
pub const MOE_UNIFIED_PREWARM_LIST = moe_unified.MOE_UNIFIED_PREWARM_LIST;
pub const moeUnifiedAllServedBundles = moe_unified.allServedBundles;
pub const encodeMoeUnifiedDecodeS1 = moe_unified.encodeMoeUnifiedDecodeS1;
pub const encodeMoeUnifiedDecodeS1FusedRouter = moe_unified.encodeMoeUnifiedDecodeS1FusedRouter;
pub const encodeMoeUnifiedDecodeS1FusedRouterNoMid = moe_unified.encodeMoeUnifiedDecodeS1FusedRouterNoMid;
pub const encodeMoeUnifiedDecodeS2 = moe_unified.encodeMoeUnifiedDecodeS2;
pub const MoeUnifiedS2MidFusedSpec = moe_unified.MoeUnifiedS2MidFusedSpec;
pub const encodeMoeUnifiedDecodeS2MidFused = moe_unified.encodeMoeUnifiedDecodeS2MidFused;
pub const encodeMoeUnifiedVerify = moe_unified.encodeMoeUnifiedVerify;
pub const encodeMoeUnifiedVerifyHalves = moe_unified.encodeMoeUnifiedVerifyHalves;
pub const prewarmMoeUnifiedPack = moe_unified.prewarmMoeUnifiedPack;
pub const prewarmMoeUnifiedAll = moe_unified.prewarmMoeUnifiedAll;
pub const FUSED_MID_S2_MAX_DIM = moe_unified.FUSED_MID_S2_MAX_DIM;
pub const FUSED_MID_S2_MAX_M = moe_unified.FUSED_MID_S2_MAX_M;
pub const FUSED_ROUTER_MAX_M_OQ4E = moe_unified.FUSED_ROUTER_MAX_M_OQ4E;
pub const FUSED_ROUTER_MAX_M_FORM2 = moe_unified.FUSED_ROUTER_MAX_M_FORM2;
pub const fusedRouterMaxM = moe_unified.fusedRouterMaxM;
pub const validateS2MidFusedShape = moe_unified.validateS2MidFusedShape;
pub const useFusedMidS2 = moe_unified.useFusedMidS2;
pub const verifyActScratchElems = moe_unified.verifyActScratchElems;
pub const verifyActScratchElemsForPack = moe_unified.verifyActScratchElemsForPack;
pub const verifySwScratchElems = moe_unified.verifySwScratchElems;
pub const DispatchResult = dispatch.DispatchResult;
pub const DispatchError = dispatch.DispatchError;

test {
    _ = graphs;
    _ = dispatch;
    _ = swiglu_rot;
    _ = sum_topk_shared;
    _ = moe_route_gate;
    _ = prefill_router_i8;
    _ = prefill_route_sort;
    _ = moe_det5_finalize;
    _ = moe_coop_b256;
    _ = hint4l_moe_grouped;
    _ = hint4l_moe_hybrid;
    _ = hint4v2_unpack;
    _ = moe_dense_stage1;
    _ = q2_lm_head;
    _ = generic_dispatch;
    _ = moe_det_i32;
    _ = w8a16;
    _ = legacy_moe_graphs;
    _ = legacy_moe;
    _ = f5a_graphs;
    _ = f5a_rules;
    _ = f5a_dispatch;
    _ = f5b_graphs;
    _ = f5b_dispatch;
    _ = moe_unified_graphs;
    _ = moe_unified;
}

test "nax_int8: HINTv2 s16d16 exact spec hex literals, safe math mode, format facts, and picker parity" {
    const std = @import("std");
    const Cases = [_]struct {
        fmt: HintPromptFormat,
        tag: []const u8,
        hook_tag: []const u8,
        param_spec: []const u8,
        kscale: []const u8,
        kshift: []const u8,
    }{
        .{
            .fmt = .hint2v2_g8m5,
            .tag = "hint2v2_g8m5",
            .hook_tag = "Hint2v2",
            .param_spec = "struct HintV2Params<2u> {",
            .kscale = "0x1.77b426p+15f",
            .kshift = "0x1.623c24p+2f",
        },
        .{
            .fmt = .hint4v2_s16d16,
            .tag = "hint4v2_s16d16",
            .hook_tag = "Hint4v2",
            .param_spec = "struct Hint4v2S16D16Params {",
            .kscale = "0x1.0f06b0p+14f",
            .kshift = "0x1.4a1c1ep+0f",
        },
        .{
            .fmt = .hint5v2_s16d16,
            .tag = "hint5v2_s16d16",
            .hook_tag = "Hint5v2",
            .param_spec = "struct HintV2Params<5u> {",
            .kscale = "0x1.7e9caap+13f",
            .kshift = "0x1.cfb9c8p-1f",
        },
        .{
            .fmt = .hint6v2_s16d16,
            .tag = "hint6v2_s16d16",
            .hook_tag = "Hint6v2",
            .param_spec = "struct HintV2Params<6u> {",
            .kscale = "0x1.7f7e50p+13f",
            .kshift = "0x1.4099bap-1f",
        },
        .{
            .fmt = .hint3v2_s16d16,
            .tag = "hint3v2_s16d16",
            .hook_tag = "Hint3v2",
            .param_spec = "struct HintV2Params<3u> {",
            .kscale = "0x1.9225a0p+14f",
            .kshift = "0x1.be8cfap+0f",
        },
    };

    const checkBundle = struct {
        fn run(b: qs.KernelBundle, hook_tag: []const u8, param_spec: []const u8, kscale: []const u8, kshift: []const u8) !void {
            const src = b.msl_source orelse return error.TestUnexpectedResult;
            try std.testing.expect(b.math_mode == .mlx_safe or b.math_mode == .precise);
            const p_start = std.mem.indexOf(u8, src, param_spec) orelse return error.TestUnexpectedResult;
            const p_end = std.mem.indexOfPos(u8, src, p_start, "};") orelse return error.TestUnexpectedResult;
            const p_body = src[p_start..p_end];
            try std.testing.expect(std.mem.indexOf(u8, p_body, kscale) != null);
            try std.testing.expect(std.mem.indexOf(u8, p_body, kshift) != null);
            const gen_start = std.mem.indexOf(u8, src, "namespace qs_gen__") orelse return error.TestUnexpectedResult;
            try std.testing.expect(std.mem.indexOf(u8, src[gen_start..], hook_tag) != null);
        }
    }.run;

    for (Cases) |tc| {
        for (hybridPromptBundles(tc.fmt)) |b| try checkBundle(b, tc.hook_tag, tc.param_spec, tc.kscale, tc.kshift);
        for (coopPromptBundles(tc.fmt)) |b| try checkBundle(b, tc.hook_tag, tc.param_spec, tc.kscale, tc.kshift);
        try checkBundle(try hint4v2UnpackBundle(tc.fmt), tc.hook_tag, tc.param_spec, tc.kscale, tc.kshift);
        if (tc.fmt == .hint4v2_s16d16) {
            for (regdirectHint4v2Bundles()) |b| try checkBundle(b, tc.hook_tag, tc.param_spec, tc.kscale, tc.kshift);
        }
        for (regdirectBundles(tc.fmt)) |b| try checkBundle(b, tc.hook_tag, tc.param_spec, tc.kscale, tc.kshift);

        var unified_count: usize = 0;
        for (moeUnifiedAllServedBundles()) |b| {
            const fn_name: []const u8 = b.fn_name_z;
            if (std.mem.indexOf(u8, fn_name, tc.tag) != null) {
                unified_count += 1;
                try checkBundle(b, tc.hook_tag, tc.param_spec, tc.kscale, tc.kshift);
            }
        }
        const expected_unified: usize = switch (tc.fmt) {
            .hint4v2_s16d16 => 8, // 4 (HINT8 shared incl. s2_mid) + 4 (served sh_hint6v2 for HINT6-E4-P4 incl. s2_mid)
            .hint5v2_s16d16 => 3, // 3 (HINT8 shared)
            .hint6v2_s16d16 => 3, // 3 (HINT8 shared)
            .hint3v2_s16d16 => 7, // 3 (HINT8 shared) + 4 (served sh_hint5v2 for HINT5-E3-P4 incl. s2_mid)
            .hint2v2_g8m5 => 7, // 3 (HINT8 shared) + 4 (served sh_hint4v2 for HINT4-E2-P4 incl. s2_mid)
            .hint4l => unreachable,
        };
        try std.testing.expectEqual(expected_unified, unified_count);

        // 2D trunk decode bundles: 28 GEMV + 5 Q2 LM-head per served trunk width (HINT2/HINT3 have none).
        const served_trunk = hintFormatFacts(tc.fmt).served_trunk_decode;
        var gemv_count: usize = 0;
        for (allServedHintGemvBundles()) |b| {
            const fn_name: []const u8 = b.fn_name_z;
            const needle = switch (tc.fmt) {
                .hint4v2_s16d16 => "hint4v2",
                .hint5v2_s16d16 => "hint5v2",
                .hint6v2_s16d16 => "hint6v2",
                .hint3v2_s16d16 => "hint3v2",
                .hint2v2_g8m5 => "hint2v2",
                .hint4l => unreachable,
            };
            if (std.mem.indexOf(u8, fn_name, needle) != null) {
                gemv_count += 1;
                try checkBundle(b, tc.hook_tag, tc.param_spec, tc.kscale, tc.kshift);
            }
        }
        try std.testing.expectEqual(@as(usize, if (served_trunk) 28 else 0), gemv_count);

        var q2_count: usize = 0;
        for (allServedHintV2Q2Bundles()) |b| {
            const fn_name: []const u8 = b.fn_name_z;
            const needle = switch (tc.fmt) {
                .hint4v2_s16d16 => "hint4v2",
                .hint5v2_s16d16 => "hint5v2",
                .hint6v2_s16d16 => "hint6v2",
                .hint3v2_s16d16 => "hint3v2",
                .hint2v2_g8m5 => "hint2v2",
                .hint4l => unreachable,
            };
            if (std.mem.indexOf(u8, fn_name, needle) != null) {
                q2_count += 1;
                try checkBundle(b, tc.hook_tag, tc.param_spec, tc.kscale, tc.kshift);
            }
        }
        try std.testing.expectEqual(@as(usize, if (served_trunk) 5 else 0), q2_count);
    }

    // Trunk decode served flags, single-owner trunk `-RM-V2` layout IDs (#311), and `.hint4l`/`.hint3v2_s16d16`/`.hint2v2_g8m5` refusal.
    try std.testing.expect(!hintFormatFacts(.hint4l).served_trunk_decode);
    try std.testing.expectEqual(@as(?[]const u8, null), hintFormatFacts(.hint4l).trunk_layout_name);
    try std.testing.expect(!hintFormatFacts(.hint3v2_s16d16).served_trunk_decode);
    try std.testing.expectEqual(@as(?[]const u8, null), hintFormatFacts(.hint3v2_s16d16).trunk_layout_name);
    try std.testing.expect(!hintFormatFacts(.hint2v2_g8m5).served_trunk_decode);
    try std.testing.expectEqual(@as(?[]const u8, null), hintFormatFacts(.hint2v2_g8m5).trunk_layout_name);
    try std.testing.expect(hintFormatFacts(.hint4v2_s16d16).served_trunk_decode);
    try std.testing.expectEqualStrings("L4G16M8-H256-B256F-RM-V2", hintFormatFacts(.hint4v2_s16d16).trunk_layout_name.?);
    try std.testing.expect(hintFormatFacts(.hint5v2_s16d16).served_trunk_decode);
    try std.testing.expectEqualStrings("L5G16M8-H256-B256F-RM-V2", hintFormatFacts(.hint5v2_s16d16).trunk_layout_name.?);
    try std.testing.expect(hintFormatFacts(.hint6v2_s16d16).served_trunk_decode);
    try std.testing.expectEqualStrings("L6G16M8-H256-B256F-RM-V2", hintFormatFacts(.hint6v2_s16d16).trunk_layout_name.?);
    try std.testing.expectError(error.InvalidDType, requireServedTrunkDecodeFormat(.hint4l));
    try std.testing.expectError(error.InvalidDType, requireServedTrunkDecodeFormat(.hint3v2_s16d16));
    try std.testing.expectError(error.InvalidDType, requireServedTrunkDecodeFormat(.hint2v2_g8m5));
    try requireServedTrunkDecodeFormat(.hint4v2_s16d16);
    try requireServedTrunkDecodeFormat(.hint5v2_s16d16);
    try requireServedTrunkDecodeFormat(.hint6v2_s16d16);

    // Single-owner format facts match docs/formats/hint-v2.md (#301) and moe_unified Pack mapping.
    try std.testing.expectEqual(@as(u16, 64), hintFormatFacts(.hint2v2_g8m5).block_bytes);
    try std.testing.expectEqual(@as(u16, 20), hintFormatFacts(.hint2v2_g8m5).m_bytes_per_256);
    try std.testing.expectEqual(@as(usize, 16), hintFormatFacts(.hint2v2_g8m5).w_align_bytes);
    try std.testing.expectEqual(@as(usize, 16), hintFormatFacts(.hint2v2_g8m5).s2_w_align_bytes);
    try std.testing.expectEqual(@as(usize, 4), hintFormatFacts(.hint2v2_g8m5).ms_align_bytes);
    try std.testing.expectEqual(@as(u32, 160), HintPromptFormat.hint2v2_g8m5.msLastDim(2048));
    try std.testing.expectEqual(@as(u32, 40), HintPromptFormat.hint2v2_g8m5.msLastDim(512));
    try std.testing.expect(hintFormatFacts(.hint2v2_g8m5).served_expert_decode);
    try std.testing.expect(hintFormatFacts(.hint2v2_g8m5).served_expert_prompt);
    try std.testing.expectEqualStrings("hint2v2-g8-m5", hintFormatFacts(.hint2v2_g8m5).format_name);
    try std.testing.expectEqualStrings("L2G8M5-H256-B256F-V2", hintFormatFacts(.hint2v2_g8m5).layout_name);
    try std.testing.expectEqual(HintPromptFormat.hint2v2_g8m5, moe_unified.packHintFormat(.hint2v2_g8m5).?);
    try std.testing.expectEqual(@as(u16, 128), hintFormatFacts(.hint4v2_s16d16).block_bytes);
    try std.testing.expectEqual(@as(u16, 160), hintFormatFacts(.hint5v2_s16d16).block_bytes);
    try std.testing.expectEqual(@as(u16, 192), hintFormatFacts(.hint6v2_s16d16).block_bytes);
    try std.testing.expectEqual(@as(usize, 8), hintFormatFacts(.hint4l).s2_w_align_bytes);
    try std.testing.expectEqual(@as(usize, 8), hintFormatFacts(.hint4v2_s16d16).s2_w_align_bytes);
    try std.testing.expectEqual(@as(usize, 16), hintFormatFacts(.hint5v2_s16d16).s2_w_align_bytes);
    try std.testing.expectEqual(@as(usize, 16), hintFormatFacts(.hint6v2_s16d16).s2_w_align_bytes);
    try std.testing.expectEqual(@as(u32, 8), HintPromptFormat.hint4l.msLastDim(2048));
    try std.testing.expectEqual(@as(u32, 128), HintPromptFormat.hint4v2_s16d16.msLastDim(2048));
    try std.testing.expectEqual(@as(u32, 128), HintPromptFormat.hint5v2_s16d16.msLastDim(2048));
    try std.testing.expectEqual(@as(u32, 128), HintPromptFormat.hint6v2_s16d16.msLastDim(2048));
    try std.testing.expect(hintFormatFacts(.hint5v2_s16d16).served_expert_decode);
    try std.testing.expect(hintFormatFacts(.hint6v2_s16d16).served_expert_decode);
    try std.testing.expectEqual(@as(u16, 96), hintFormatFacts(.hint3v2_s16d16).block_bytes);
    try std.testing.expectEqual(@as(usize, 16), hintFormatFacts(.hint3v2_s16d16).s2_w_align_bytes);
    try std.testing.expectEqual(@as(u32, 128), HintPromptFormat.hint3v2_s16d16.msLastDim(2048));
    try std.testing.expect(hintFormatFacts(.hint3v2_s16d16).served_expert_decode);
    try std.testing.expectEqualStrings("hint5v2-g16-m8", hintFormatFacts(.hint5v2_s16d16).format_name);
    try std.testing.expectEqualStrings("hint6v2-g16-m8", hintFormatFacts(.hint6v2_s16d16).format_name);
    try std.testing.expectEqualStrings("hint3v2-g16-m8", hintFormatFacts(.hint3v2_s16d16).format_name);
    try std.testing.expect(hintFormatFacts(.hint5v2_s16d16).served_expert_prompt);
    try std.testing.expect(hintFormatFacts(.hint6v2_s16d16).served_expert_prompt);
    try std.testing.expect(hintFormatFacts(.hint3v2_s16d16).served_expert_prompt);
    try std.testing.expectEqual(HintPromptFormat.hint5v2_s16d16, moe_unified.packHintFormat(.hint5v2_s16d16).?);
    try std.testing.expectEqual(HintPromptFormat.hint6v2_s16d16, moe_unified.packHintFormat(.hint6v2_s16d16).?);
    try std.testing.expectEqual(HintPromptFormat.hint3v2_s16d16, moe_unified.packHintFormat(.hint3v2_s16d16).?);
    try std.testing.expect(hintFormatFacts(.hint4l).served_expert_regdirect);
    try std.testing.expect(hintFormatFacts(.hint4v2_s16d16).served_expert_regdirect);
    try std.testing.expect(!hintFormatFacts(.hint5v2_s16d16).served_expert_regdirect);
    try std.testing.expect(!hintFormatFacts(.hint6v2_s16d16).served_expert_regdirect);
    try std.testing.expect(!hintFormatFacts(.hint3v2_s16d16).served_expert_regdirect);
    try std.testing.expect(!hintFormatFacts(.hint2v2_g8m5).served_expert_regdirect);
    try std.testing.expectEqual(@as(usize, 12), allRegdirectBundles().len);

    // Single-owner picker agrees with EVERY encoder's domain and variant selector at EVERY border
    // (HINT2v2, HINT3v2, HINT5v2, and HINT6v2 currently share HINT4v2's borders as starting values, not measured yet).
    const hdom = hint4l_moe_hybrid.HINT4L_HYBRID_DOMAIN;
    for ([_]HintPromptFormat{ .hint4l, .hint2v2_g8m5, .hint3v2_s16d16, .hint4v2_s16d16, .hint5v2_s16d16, .hint6v2_s16d16 }) |fmt| {
        // 1. Hybrid domain (17..511) for both stages.
        try std.testing.expectError(error.InvalidShape, selectHintPromptPath(fmt, .stage1, hdom.min_m - 1));
        try std.testing.expectError(error.InvalidShape, selectHintPromptPath(fmt, .stage2, hdom.min_m - 1));
        for ([_]u32{ hdom.min_m, hdom.max_m }) |m| {
            try std.testing.expectEqual(HintPromptPath.hybrid, try selectHintPromptPath(fmt, .stage1, m));
            try std.testing.expectEqual(HintPromptPath.hybrid, try selectHintPromptPath(fmt, .stage2, m));
        }

        // 2. Coop S1 domain (`STAGE1_HINT4L_DOMAIN`, 512..5120) and `selectStage1Hint4lVariant` (2048/2049).
        try std.testing.expectEqual(hdom.max_m + 1, STAGE1_HINT4L_DOMAIN.min_m);
        for ([_]u32{ STAGE1_HINT4L_DOMAIN.min_m, STAGE1_HINT4L_KO32_MAX_M, STAGE1_HINT4L_KO32_MAX_M + 1, STAGE1_HINT4L_DOMAIN.max_m }) |m| {
            const path = try selectHintPromptPath(fmt, .stage1, m);
            const variant = selectStage1Hint4lVariant(m);
            try std.testing.expectEqual(
                if (variant == .ko32_f2) HintPromptPath.coop_s1_ko32_f2 else HintPromptPath.coop_s1_ko64_f1,
                path,
            );
        }
        try std.testing.expectEqual(HintPromptPath.unpack_direct, try selectHintPromptPath(fmt, .stage1, STAGE1_HINT4L_DOMAIN.max_m + 1));

        // 3. Coop S2 domains (`STAGE2_HINT4L_BM32_DOMAIN`/`BM64_DOMAIN`, 512..7168) and `selectStage2Hint4lVariant` (1004/1005).
        try std.testing.expectEqual(hdom.max_m + 1, STAGE2_HINT4L_BM32_DOMAIN.min_m);
        try std.testing.expectEqual(STAGE2_HINT4L_BM32_DOMAIN.min_m, STAGE2_HINT4L_BM64_DOMAIN.min_m);
        try std.testing.expectEqual(STAGE2_HINT4L_BM32_DOMAIN.max_m, STAGE2_HINT4L_BM64_DOMAIN.max_m);
        for ([_]u32{ STAGE2_HINT4L_BM32_DOMAIN.min_m, STAGE2_HINT4L_BM32_MAX_M, STAGE2_HINT4L_BM32_MAX_M + 1, STAGE2_HINT4L_BM64_DOMAIN.max_m }) |m| {
            const path = try selectHintPromptPath(fmt, .stage2, m);
            const variant = selectStage2Hint4lVariant(m);
            try std.testing.expectEqual(
                if (variant == .bm32) HintPromptPath.coop_s2_bm32 else HintPromptPath.coop_s2_bm64,
                path,
            );
        }
        try std.testing.expectEqual(HintPromptPath.unpack_direct, try selectHintPromptPath(fmt, .stage2, STAGE2_HINT4L_BM64_DOMAIN.max_m + 1));

        // 4. Direct B256 tile cap (63488 accepted, 63489 refused) matches `STAGE1_DOMAIN` and `STAGE2_BM64_DOMAIN`.
        const max_m = graphs.COOP_B256_MAX_M;
        try std.testing.expectEqual(@as(u32, 63488), max_m);
        try std.testing.expect(prefill_route_sort.b256MaxTiles(max_m * graphs.PREFILL_ROUTER_TOPK) <= moe_coop_b256.STAGE1_DOMAIN.max_max_tiles);
        try std.testing.expect(prefill_route_sort.b256MaxTiles(max_m * graphs.PREFILL_ROUTER_TOPK) <= moe_coop_b256.STAGE2_BM64_DOMAIN.max_max_tiles);
        try std.testing.expect(prefill_route_sort.b256MaxTiles((max_m + 1) * graphs.PREFILL_ROUTER_TOPK) > moe_coop_b256.STAGE1_DOMAIN.max_max_tiles);
        try std.testing.expect(prefill_route_sort.b256MaxTiles((max_m + 1) * graphs.PREFILL_ROUTER_TOPK) > moe_coop_b256.STAGE2_BM64_DOMAIN.max_max_tiles);
        for ([_]HintPromptStage{ .stage1, .stage2 }) |st| {
            try std.testing.expectEqual(HintPromptPath.unpack_direct, try selectHintPromptPath(fmt, st, max_m));
            try std.testing.expectError(error.InvalidShape, selectHintPromptPath(fmt, st, max_m + 1));
        }
    }

    // Formats without a proven prompt route (`served_expert_prompt = false`) fail closed with `UnservedPromptWidth`.
    for ([_]HintPromptFormat{ .hint2v2_g8m5, .hint3v2_s16d16, .hint5v2_s16d16, .hint6v2_s16d16 }) |fmt| {
        var unserved = hintFormatFacts(fmt);
        unserved.served_expert_prompt = false;
        for ([_]HintPromptStage{ .stage1, .stage2 }) |st| {
            try std.testing.expectError(error.UnservedPromptWidth, hint4l_moe_hybrid.selectHintPromptPathForFacts(unserved, st, 512));
        }
    }
}
