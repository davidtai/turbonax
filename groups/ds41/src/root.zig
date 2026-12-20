// SPDX-License-Identifier: Apache-2.0
//! `turbonax-ds41` — DeepSeek-V4.1 model-specific composable kernel group (pure Quicksilver).
//!
//! Mirrored `shared/` + `bf16/` + `int8/` split:
//! - `shared`: `SinkhornHc4Core`, `EngramLookupGateCore`, `DsaIndexScoreCore`, `DsaIndexTopKCore`
//! - `bf16`:   `Ds41Bf16MlaKvAbsorbCore`, `Ds41Fp8Block128DequantCore` (`Ds41Fp8Block128Loader`)
//! - `int8`:   `Ds41Int8H256RfQuantCore`, `Ds41Int8MlaIndexQuantCore`
//! All dispatches are CBC `op_contract` validated with zero hidden GPU allocations.

const std = @import("std");
const fusion = @import("quickgroup_fusion");

pub const graphs = @import("graphs.zig");
pub const shared = @import("shared.zig");
pub const bf16 = @import("bf16.zig");
pub const int8 = @import("int8.zig");

pub const SinkhornHc4Params = graphs.SinkhornHc4Params;
pub const EngramLookupGateParams = graphs.EngramLookupGateParams;
pub const DsaIndexScoreParams = graphs.DsaIndexScoreParams;
pub const DsaIndexTopKParams = graphs.DsaIndexTopKParams;
pub const Bf16MlaAbsorbParams = graphs.Bf16MlaAbsorbParams;
pub const Bf16Fp8Block128Params = graphs.Bf16Fp8Block128Params;
pub const Int8H256RfParams = graphs.Int8H256RfParams;
pub const Int8MlaIndexQuantParams = graphs.Int8MlaIndexQuantParams;

test "turbonax-ds41: all 8 graphs validate comptime and derive exact ABI layouts" {
    try std.testing.expectEqual(@as(usize, 8), graphs.GRAPHS.len);
    try std.testing.expectEqual(@as(usize, 16), @sizeOf(SinkhornHc4Params));
    try std.testing.expectEqual(@as(usize, 24), @sizeOf(EngramLookupGateParams));
    try std.testing.expectEqual(@as(usize, 32), @sizeOf(DsaIndexScoreParams));
    try std.testing.expectEqual(@as(usize, 12), @sizeOf(DsaIndexTopKParams));
    try std.testing.expectEqual(@as(usize, 16), @sizeOf(Bf16MlaAbsorbParams));
    try std.testing.expectEqual(@as(usize, 8), @sizeOf(Bf16Fp8Block128Params));
    try std.testing.expectEqual(@as(usize, 12), @sizeOf(Int8H256RfParams));
    try std.testing.expectEqual(@as(usize, 12), @sizeOf(Int8MlaIndexQuantParams));
    inline for (graphs.GRAPHS) |entry| {
        const abi = comptime fusion.params.deriveRootAbiLayout(entry.graph.single, .metal);
        try std.testing.expect(abi.buffers.len >= 2 and abi.buffers.len <= 10);
    }
}

test {
    _ = shared;
    _ = bf16;
    _ = int8;
}
