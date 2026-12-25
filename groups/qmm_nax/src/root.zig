// SPDX-License-Identifier: Apache-2.0
//! TurboNAX `qmm_nax` kernel group: composable KGDAG quantized matmul cores (Package B).

const qs = @import("quicksilver");

pub const graphs = @import("graphs.zig");
pub const vqmm_nax = @import("vqmm_nax.zig");
pub const qmv_nax2 = @import("qmv_nax2.zig");
pub const qmm_int8 = @import("qmm_int8.zig");
pub const lane_qmm = @import("lane_qmm.zig");

pub fn allServedBundles() []const qs.KernelBundle {
    const S = struct {
        const list = blk: {
            const a = vqmm_nax.allServedBundles();
            const b = qmv_nax2.allServedBundles();
            const c = qmm_int8.allServedBundles();
            const d = lane_qmm.allServedBundles();
            var out: [a.len + b.len + c.len + d.len]qs.KernelBundle = undefined;
            @memcpy(out[0..a.len], a);
            @memcpy(out[a.len .. a.len + b.len], b);
            @memcpy(out[a.len + b.len .. a.len + b.len + c.len], c);
            @memcpy(out[a.len + b.len + c.len ..], d);
            break :blk out;
        };
    };
    return &S.list;
}

test {
    _ = vqmm_nax;
    _ = qmv_nax2;
    _ = qmm_int8;
    _ = lane_qmm;
}
