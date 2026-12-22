// SPDX-License-Identifier: Apache-2.0
//! Public root module for `turbonax_nax_int8` (PR 1: composable HINT8 decode GEMV).

pub const graphs = @import("graphs.zig");
pub const dispatch = @import("dispatch.zig");

pub const encodeGemv = dispatch.encodeGemv;
pub const GemvSpec = dispatch.GemvSpec;
pub const DispatchResult = dispatch.DispatchResult;
pub const DispatchError = dispatch.DispatchError;

test {
    _ = graphs;
    _ = dispatch;
}
