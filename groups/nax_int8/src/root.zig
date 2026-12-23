// SPDX-License-Identifier: Apache-2.0
//! Public root module for `turbonax_nax_int8`.

pub const graphs = @import("graphs.zig");
pub const dispatch = @import("dispatch.zig");
pub const swiglu_rot = @import("swiglu_rot.zig");
pub const sum_topk_shared = @import("sum_topk_shared.zig");
pub const moe_route_gate = @import("moe_route_gate.zig");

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
pub const GroupSmallMSpec = moe_route_gate.GroupSmallMSpec;
pub const GroupSmallMHybridSpec = moe_route_gate.GroupSmallMHybridSpec;
pub const RotRouterGateSpec = moe_route_gate.RotRouterGateSpec;
pub const RouterSoftmaxSpec = moe_route_gate.RouterSoftmaxSpec;
pub const RouterSoftmaxGateSpec = moe_route_gate.RouterSoftmaxGateSpec;
pub const DispatchResult = dispatch.DispatchResult;
pub const DispatchError = dispatch.DispatchError;

test {
    _ = graphs;
    _ = dispatch;
    _ = swiglu_rot;
    _ = sum_topk_shared;
    _ = moe_route_gate;
}
