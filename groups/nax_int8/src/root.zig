// SPDX-License-Identifier: Apache-2.0
//! Public root module for `turbonax_nax_int8`.

pub const graphs = @import("graphs.zig");
pub const dispatch = @import("dispatch.zig");
pub const swiglu_rot = @import("swiglu_rot.zig");
pub const sum_topk_shared = @import("sum_topk_shared.zig");
pub const moe_route_gate = @import("moe_route_gate.zig");
pub const prefill_router_i8 = @import("prefill_router_i8.zig");
pub const prefill_route_sort = @import("prefill_route_sort.zig");
pub const moe_det5_finalize = @import("moe_det5_finalize.zig");
pub const moe_coop_b256 = @import("moe_coop_b256.zig");

pub const encodeGemv = dispatch.encodeGemv;
pub const GemvSpec = dispatch.GemvSpec;
pub const encodeSwigluRot = swiglu_rot.encodeSwigluRot;
pub const SwigluRotSpec = swiglu_rot.SwigluRotSpec;
pub const encodeSumTopkShared = sum_topk_shared.encodeSumTopkShared;
pub const encodeSumTopkSharedInv = sum_topk_shared.encodeSumTopkSharedInv;
pub const SumTopkSpec = sum_topk_shared.SumTopkSpec;
pub const SumTopkInvSpec = sum_topk_shared.SumTopkInvSpec;
pub const encodeMoeGroupSmallMDesc = moe_route_gate.encodeMoeGroupSmallMDesc;
pub const encodeMoeGroupSmallMHybrid = moe_route_gate.encodeMoeGroupSmallMHybrid;
pub const encodeMoeRotRouterGate = moe_route_gate.encodeMoeRotRouterGate;
pub const encodeMoeRouterSoftmax = moe_route_gate.encodeMoeRouterSoftmax;
pub const encodeMoeRouterSoftmaxGate = moe_route_gate.encodeMoeRouterSoftmaxGate;
pub const encodeMoeDet5BuildTable = moe_det5_finalize.encodeMoeDet5BuildTable;
pub const encodeMoeDetI32FinDet5SharedBf16 = moe_det5_finalize.encodeMoeDetI32FinDet5SharedBf16;
pub const encodeMoeDetI32FinDet5F32 = moe_det5_finalize.encodeMoeDetI32FinDet5F32;
pub const Det5BuildTableSpec = moe_det5_finalize.Det5BuildTableSpec;
pub const Det5FinSharedBf16Spec = moe_det5_finalize.Det5FinSharedBf16Spec;
pub const Det5FinF32Spec = moe_det5_finalize.Det5FinF32Spec;
pub const GroupSmallMSpec = moe_route_gate.GroupSmallMSpec;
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
pub const encodeMoeCoopStage2Det5B256 = moe_coop_b256.encodeMoeCoopStage2Det5B256;
pub const CoopStage1Spec = moe_coop_b256.CoopStage1Spec;
pub const CoopStage1SplitWSpec = moe_coop_b256.CoopStage1SplitWSpec;
pub const CoopStage2Det5Spec = moe_coop_b256.CoopStage2Det5Spec;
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
}
