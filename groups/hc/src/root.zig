// SPDX-License-Identifier: Apache-2.0
//! Public root module for `turbonax_hc` (composable Hyper-Connection decode + prefill kernels).

pub const graphs = @import("graphs.zig");
pub const common = @import("common.zig");
pub const l1_fast = @import("l1_fast.zig");
pub const l2_u2v = @import("l2_u2v.zig");
pub const affine_q8g64_l1 = @import("affine_q8g64_l1.zig");
pub const affine_q8g64_l2 = @import("affine_q8g64_l2.zig");
pub const affine_q8g64_prefill_norm = @import("affine_q8g64_prefill_norm.zig");
pub const affine_q8g64_prefill_upmix = @import("affine_q8g64_prefill_upmix.zig");
pub const prefill_down = @import("prefill_down.zig");
pub const silu_quant_rf_part = @import("silu_quant_rf_part.zig");
pub const up_mix_prefill = @import("up_mix_prefill.zig");
pub const ple = @import("ple.zig");
pub const ple_ext = @import("ple_ext.zig");
pub const ple_conv = @import("ple_conv.zig");
pub const hc_mix = @import("hc_mix.zig");

pub const encodeHcL1Fast = l1_fast.encodeHcL1Fast;
pub const HcL1FastSpec = l1_fast.HcL1FastSpec;
pub const encodeHcL2U2v = l2_u2v.encodeHcL2U2v;
pub const encodeHcL2U2vFc = l2_u2v.encodeHcL2U2vFc;
pub const prewarmHcL2U2vFc = l2_u2v.prewarmHcL2U2vFc;
pub const buildHcL2U2vFnConstants = l2_u2v.buildHcL2U2vFnConstants;
pub const HcL2U2vSpec = l2_u2v.HcL2U2vSpec;
pub const encodeHcAffineQ8G64L1 = affine_q8g64_l1.encodeHcAffineQ8G64L1;
pub const HcAffineQ8G64L1Spec = affine_q8g64_l1.HcAffineQ8G64L1Spec;
pub const encodeHcAffineQ8G64L2 = affine_q8g64_l2.encodeHcAffineQ8G64L2;
pub const HcAffineQ8G64L2Spec = affine_q8g64_l2.HcAffineQ8G64L2Spec;
pub const encodeHcAffineQ8G64PrefillNorm = affine_q8g64_prefill_norm.encodeHcAffineQ8G64PrefillNorm;
pub const HcAffineQ8G64PrefillNormSpec = affine_q8g64_prefill_norm.HcAffineQ8G64PrefillNormSpec;
pub const encodeHcAffineQ8G64PrefillUpMix = affine_q8g64_prefill_upmix.encodeHcAffineQ8G64PrefillUpMix;
pub const HcAffineQ8G64PrefillUpMixSpec = affine_q8g64_prefill_upmix.HcAffineQ8G64PrefillUpMixSpec;
pub const encodeHcPrefillDown = prefill_down.encodeHcPrefillDown;
pub const HcPrefillDownSpec = prefill_down.HcPrefillDownSpec;
pub const encodeHcSiluQuantRfPart = silu_quant_rf_part.encodeHcSiluQuantRfPart;
pub const HcSiluQuantRfPartSpec = silu_quant_rf_part.HcSiluQuantRfPartSpec;
pub const encodeHcUpMixPrefillFromH = up_mix_prefill.encodeHcUpMixPrefillFromH;
pub const HcUpMixPrefillFromHSpec = up_mix_prefill.HcUpMixPrefillFromHSpec;
pub const pleGateNormJoinedBundle = ple.pleGateNormJoinedBundle;
pub const encodePleGateNormJoined = ple.encodePleGateNormJoined;
pub const encodePleGateNormJoinedWithPso = ple.encodePleGateNormJoinedWithPso;
pub const PleGateNormJoinedSpec = ple.PleGateNormJoinedSpec;
pub const pleDilatedConvAddBundle = ple.pleDilatedConvAddBundle;
pub const encodePleDilatedConvAdd = ple.encodePleDilatedConvAdd;
pub const encodePleDilatedConvAddWithPso = ple.encodePleDilatedConvAddWithPso;
pub const PleDilatedConvAddSpec = ple.PleDilatedConvAddSpec;
pub const pleGateNormConvAddV2Bundle = ple.pleGateNormConvAddV2Bundle;
pub const encodePleGateNormConvAddV2 = ple.encodePleGateNormConvAddV2;
pub const encodePleGateNormConvAddV2WithPso = ple.encodePleGateNormConvAddV2WithPso;
pub const PleGateNormConvAddV2Spec = ple.PleGateNormConvAddV2Spec;
pub const encodePleConv = ple_conv.encodePleConv;
pub const PleConvSpec = ple_conv.PleConvSpec;
pub const encodeHcMix = hc_mix.encodeHcMix;
pub const HcMixSpec = hc_mix.HcMixSpec;
pub const DispatchResult = common.DispatchResult;
pub const DispatchError = common.DispatchError;

test {
    _ = graphs;
    _ = common;
    _ = l1_fast;
    _ = l2_u2v;
    _ = affine_q8g64_l1;
    _ = affine_q8g64_l2;
    _ = affine_q8g64_prefill_norm;
    _ = affine_q8g64_prefill_upmix;
    _ = prefill_down;
    _ = silu_quant_rf_part;
    _ = up_mix_prefill;
    _ = ple;
    _ = ple_ext;
    _ = ple_conv;
    _ = hc_mix;
}
