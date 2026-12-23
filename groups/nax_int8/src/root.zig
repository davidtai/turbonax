// SPDX-License-Identifier: Apache-2.0
//! Public root module for `turbonax_nax_int8` (PR 1: composable HINT8 decode GEMV).

pub const graphs = @import("graphs.zig");
pub const dispatch = @import("dispatch.zig");
pub const swiglu_rot = @import("swiglu_rot.zig");
pub const sum_topk_shared = @import("sum_topk_shared.zig");

pub const encodeGemv = dispatch.encodeGemv;
pub const GemvSpec = dispatch.GemvSpec;
pub const encodeSwigluRot = swiglu_rot.encodeSwigluRot;
pub const SwigluRotSpec = swiglu_rot.SwigluRotSpec;
pub const encodeSumTopkShared = sum_topk_shared.encodeSumTopkShared;
pub const encodeSumTopkSharedInv = sum_topk_shared.encodeSumTopkSharedInv;
pub const SumTopkSpec = sum_topk_shared.SumTopkSpec;
pub const SumTopkInvSpec = sum_topk_shared.SumTopkInvSpec;
pub const DispatchResult = dispatch.DispatchResult;
pub const DispatchError = dispatch.DispatchError;

test {
    _ = graphs;
    _ = dispatch;
    _ = swiglu_rot;
    _ = sum_topk_shared;
}
