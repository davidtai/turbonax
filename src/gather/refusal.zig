// SPDX-License-Identifier: Apache-2.0
//! Host-only refusal specifications for v1 `src/gather/gather.zig`.
//!
//! Pure Zig with no MLX dependency so both the v1 entry points in `gather.zig` and host
//! refusal-parity tests call the exact same predicates without duplicating logic.

const std = @import("std");

pub const DType = enum { bfloat16, float16, float32, uint8, uint32, other };

pub const ArrayMeta = struct {
    present: bool = true,
    dt: DType = .other,
    shape: []const c_int = &.{},

    pub fn elemCount(self: ArrayMeta) usize {
        if (!self.present) return 0;
        var total: usize = 1;
        for (self.shape) |d| {
            if (d <= 0) return 0;
            total *= @intCast(d);
        }
        return total;
    }
};

/// Verbatim refusal check of `src/gather/gather.zig` `supported`.
pub fn supportedDims(
    x: ArrayMeta,
    w: ArrayMeta,
    sc: ArrayMeta,
    bi: ArrayMeta,
    idx: ArrayMeta,
    bits: u32,
    group: u32,
    mx: bool,
    row_map: ?ArrayMeta,
    prompt: bool,
) bool {
    if (!x.present or !w.present or !sc.present or !idx.present) return false;
    if (mx) {
        if (bits != 4 or (group != 32 and group != 16) or bi.present or sc.dt != .uint8) return false;
    } else {
        if (!bi.present) return false;
        if (bits != 2 and bits != 3 and bits != 4 and bits != 8) return false;
        if (group != 32 and group != 64 and group != 128) return false;
        if (sc.dt != .bfloat16 or bi.dt != .bfloat16 or bi.shape.len != 3) return false;
        if (!std.mem.eql(c_int, sc.shape, bi.shape)) return false;
    }
    if (x.dt != .bfloat16 or w.dt != .uint32 or idx.dt != .uint32) return false;
    if (x.shape.len != 3 or w.shape.len != 3 or sc.shape.len != 3 or idx.shape.len != 1) return false;
    const xs = x.shape;
    const ws = w.shape;
    const ss = sc.shape;
    const ids = idx.shape;
    if (xs[1] != 1 or xs[2] <= 0 or @rem(xs[2], 32) != 0 or @rem(xs[2], @as(c_int, @intCast(group))) != 0) return false;
    if (row_map) |map| {
        if (!map.present or map.dt != .uint32 or map.shape.len != 1 or map.shape[0] != ids[0]) return false;
        if (@as(i64, xs[0]) * xs[2] >= std.math.maxInt(u32)) return false;
    } else if (xs[0] != ids[0]) return false;
    if (ws[0] <= 0 or ws[0] > 2048 or ws[1] <= 0 or @rem(ws[1], 32) != 0 or @as(i64, ws[2]) * 32 != @as(i64, xs[2]) * bits) return false;
    // Take only the calls MLX sends to its sorted row-block kernel (`B >= 16 && B / E >= 4`,
    // quantized.cpp GatherQMM::eval_gpu); below that it runs gather_qmv, which sums in another
    // order, and MTP verify rounds must keep its bits. A prompt (`prompt`) keeps no such bits: any 16 rows.
    if (ids[0] < 16 or (!prompt and @divTrunc(ids[0], ws[0]) < 4)) return false;
    return ss[0] == ws[0] and ss[1] == ws[1] and ss[2] == @divTrunc(xs[2], @as(c_int, @intCast(group)));
}

/// Verbatim refusal check of `src/gather/gather.zig` `ExpertScales.fits`.
pub fn expertScalesFitDims(gate: ?ArrayMeta, up: ?ArrayMeta, experts: c_int, dt: DType) bool {
    inline for (.{ gate, up }) |o| if (o) |a| {
        if (!a.present or a.dt != dt or a.shape.len != 1 or a.shape[0] != experts or experts < 8) return false;
    };
    return true;
}

/// Verbatim refusal check of `src/gather/gather.zig` `validWt`.
pub fn validWtDims(row_wt: ?ArrayMeta, idx_len: c_int) bool {
    const wt = row_wt orelse return true;
    return wt.present and wt.dt == .float32 and wt.shape.len == 1 and wt.shape[0] == idx_len;
}

/// Verbatim refusal check of `src/gather/gather.zig` `stagedFits`.
pub fn stagedFitsDims(k: c_int, width: c_int, mx: bool, bn: c_int, bk: c_int) bool {
    return mx and @rem(k, 64) == 0 and @rem(width, 64) == 0 and @rem(k, bk) == 0 and @rem(width, bn) == 0;
}

/// Verbatim refusal check of `src/gather/gather.zig` `sortedGatherPromptTokTile` scatter checks.
pub fn stagedTokDims(k: c_int, m: c_int, rows: ArrayMeta, ids: ArrayMeta) bool {
    if (k < 1 or k > 8 or @rem(m, k) != 0) return false;
    for ([_]ArrayMeta{ rows, ids }) |a| {
        if (!a.present or a.dt != .uint32 or a.elemCount() != @as(usize, @intCast(m))) return false;
    }
    return true;
}

/// Verbatim refusal check of `src/gather/gather.zig` `sortedGateUpAll` up-bank match & width guard.
pub fn pairedBankMatchOk(w_shape: []const c_int, up_w_shape: []const c_int) bool {
    return std.mem.eql(c_int, w_shape, up_w_shape) and w_shape.len >= 2 and @rem(w_shape[1], 32) == 0;
}

/// Verbatim refusal check of `src/gather/gather.zig` `sortedGateUpAll` / `sortedGateUpFusedWithWt` sigtab guard.
pub fn sigtabFits(sigtab: ArrayMeta) bool {
    return sigtab.present and sigtab.dt == .bfloat16 and sigtab.elemCount() == 65536;
}

/// Verbatim refusal check of `src/gather/gather.zig` `sortedGateUpFusedWithWt` fused width guard.
pub fn fusedWidthOk(w_n: c_int) bool {
    return @rem(w_n, 64) == 0;
}

/// Verbatim refusal check of `src/gather/gather.zig` `routedFits` width/scale/route guards.
pub const RoutedCheck = enum { ok, bad_width_or_scales, bad_route };

pub fn routedBankAndRouteDims(
    w_n: c_int,
    experts: c_int,
    x_dt: DType,
    gate: ?ArrayMeta,
    up: ?ArrayMeta,
    route: ArrayMeta,
    m: c_int,
) RoutedCheck {
    if (!fusedWidthOk(w_n) or !expertScalesFitDims(gate, up, experts, x_dt)) return .bad_width_or_scales;
    if (!route.present or route.dt != .float32 or route.shape.len != 1 or route.shape[0] != m) return .bad_route;
    return .ok;
}
