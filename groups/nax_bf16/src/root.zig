// SPDX-License-Identifier: Apache-2.0
//! Public root module for `turbonax_nax_bf16`.

pub const graphs = @import("graphs.zig");
pub const dispatch = @import("dispatch.zig");

pub const encodeBf16Dense = dispatch.encodeBf16Dense;
pub const encodeBf16DenseForCore = dispatch.encodeBf16DenseForCore;
pub const Bf16DenseSpec = dispatch.Bf16DenseSpec;
pub const CoreKind = dispatch.CoreKind;
pub const DispatchResult = dispatch.DispatchResult;
pub const DispatchError = dispatch.DispatchError;

test {
    _ = graphs;
    _ = dispatch;
}
