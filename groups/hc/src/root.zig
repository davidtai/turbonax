// SPDX-License-Identifier: Apache-2.0
//! Public root module for `turbonax_hc` (composable Hyper-Connection decode + prefill kernels).

pub const graphs = @import("graphs.zig");
pub const common = @import("common.zig");
pub const l1_fast = @import("l1_fast.zig");
pub const l2_u2v = @import("l2_u2v.zig");
pub const prefill_down = @import("prefill_down.zig");
pub const silu_quant_rf_part = @import("silu_quant_rf_part.zig");
pub const up_mix_prefill = @import("up_mix_prefill.zig");
pub const ple = @import("ple.zig");

pub const encodeHcL1Fast = l1_fast.encodeHcL1Fast;
pub const HcL1FastSpec = l1_fast.HcL1FastSpec;
pub const encodeHcL2U2v = l2_u2v.encodeHcL2U2v;
pub const HcL2U2vSpec = l2_u2v.HcL2U2vSpec;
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
pub const DispatchResult = common.DispatchResult;
pub const DispatchError = common.DispatchError;

test {
    _ = graphs;
    _ = common;
    _ = l1_fast;
    _ = l2_u2v;
    _ = prefill_down;
    _ = silu_quant_rf_part;
    _ = up_mix_prefill;
    _ = ple;
}
