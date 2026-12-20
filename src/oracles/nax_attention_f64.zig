// SPDX-License-Identifier: Apache-2.0
//! Float64 reference oracle for NAX prefill attention (`DK` in `{128, 192}`, `DV = 128`).
//!
//! Pure std-only Zig (zero MLX, zero GPU dependency) so host unit tests and live GPU
//! parity tests can evaluate exact `f64` reference outputs and analytical error bounds
//! from host operand slices (`q [H, qL, DK]`, `k [HK, kL, DK]`, `v [HK, kL, 128]`,
//! optional `sinks [H]`).
//!
//! Query `i` (position `p = i + kL - qL`) attends keys `c <= p`, and `c > p - window`
//! when `window > 0`; a sink adds `exp(sink[h])` to the row denominator and nothing to
//! its numerator.
//!
//! Analytical bound for an output `y` with float64 reference `r`,
//! `A = sum_j p_j |v_j| / Z`, and score magnitude `S = max_j scale * sum_d |q_d k_jd|`:
//!   `|y - r| <= 2^-8 |r| + (2^-8 + 2 e_s + 2 kL u) (A + |r|) + 1e-5`
//! where `u = 2^-24` and `e_s = 2 * DK * u * S`.

const std = @import("std");

pub const DV: usize = 128;

pub const Case = struct {
    dk: usize,
    h: usize,
    hk: usize,
    ql: usize,
    kl: usize,
    window: usize,
    sinks: bool,
};

pub const Plant = enum {
    none,
    next_head,
    wider_band,
    no_sinks,
};

/// Count of outputs past the analytical bound (`miss`) and outputs evaluated (`changed`).
pub const Tally = struct {
    miss: usize,
    changed: usize,
};

/// Host operands: `q [H, qL, DK]`, `k [HK, kL, DK]`, `v [HK, kL, 128]`, `sinks [H]` (or empty).
pub const Host = struct {
    q: []const f32,
    k: []const f32,
    v: []const f32,
    sinks: []const f32,
};

/// Round an `f32` value to nearest-even BF16, returned as `f32`.
pub fn roundBf16(v: f32) f32 {
    if (std.math.isNan(v)) return v;
    const u: u32 = @bitCast(v);
    const r: u32 = ((u +% 0x7FFF +% ((u >> 16) & 1)) >> 16) << 16;
    return @bitCast(r);
}

/// Fill `buf` with normal values `N(mean, sd)` rounded to BF16.
pub fn fillNormalBf16(buf: []f32, mean: f32, sd: f32, seed: u64) void {
    var prng = std.Random.DefaultPrng.init(seed);
    const rng = prng.random();
    for (buf) |*v| {
        v.* = roundBf16(mean + rng.floatNorm(f32) * sd);
    }
}

/// Compute exact float64 reference attention output `[H, qL, DV]` (caller frees slice).
pub fn computeReference(allocator: std.mem.Allocator, c: Case, x: *const Host) ![]f32 {
    const out = try allocator.alloc(f32, c.h * c.ql * DV);
    errdefer allocator.free(out);
    const g = c.h / c.hk;
    const scale: f64 = 1.0 / @sqrt(@as(f64, @floatFromInt(c.dk)));
    const sc = try allocator.alloc(f64, c.kl);
    defer allocator.free(sc);
    var ref: [DV]f64 = undefined;

    for (0..c.h) |h| {
        const hk = h / g;
        for (0..c.ql) |i| {
            const p = i + c.kl - c.ql;
            const lo: usize = if (c.window > 0 and p + 1 > c.window) p + 1 - c.window else 0;
            const qr = x.q[(h * c.ql + i) * c.dk ..][0..c.dk];
            var mx: f64 = if (c.sinks) x.sinks[h] else -std.math.inf(f64);
            for (lo..p + 1) |j| {
                const kr = x.k[(hk * c.kl + j) * c.dk ..][0..c.dk];
                var acc: f64 = 0;
                for (qr, kr) |a, b| acc += @as(f64, a) * b;
                sc[j] = acc * scale;
                mx = @max(mx, sc[j]);
            }
            var z: f64 = if (c.sinks) @exp(@as(f64, x.sinks[h]) - mx) else 0;
            @memset(&ref, 0);
            for (lo..p + 1) |j| {
                const pj = @exp(sc[j] - mx);
                z += pj;
                const vr = x.v[(hk * c.kl + j) * DV ..][0..DV];
                for (vr, &ref) |vv, *o| o.* += pj * vv;
            }
            const dst = out[(h * c.ql + i) * DV ..][0..DV];
            for (dst, ref) |*d, o| d.* = roundBf16(@floatCast(o / z));
        }
    }
    return out;
}

/// Evaluate `y [H, qL, DV]` against the float64 reference under `plant`.
pub fn tally(allocator: std.mem.Allocator, c: Case, x: *const Host, y: []const f32, plant: Plant) !Tally {
    var t: Tally = .{ .miss = 0, .changed = 0 };
    const g = c.h / c.hk;
    const scale: f64 = 1.0 / @sqrt(@as(f64, @floatFromInt(c.dk)));
    const u = std.math.pow(f64, 2, -24);
    const sc = try allocator.alloc(f64, c.kl);
    defer allocator.free(sc);
    var ref: [DV]f64 = undefined;
    var mag: [DV]f64 = undefined;

    for (0..c.h) |h| {
        const hk0 = h / g;
        const hk = if (plant == .next_head) (hk0 + 1) % c.hk else hk0;
        const use_sink = c.sinks and plant != .no_sinks;
        if (plant == .no_sinks and !c.sinks) return t;
        for (0..c.ql) |i| {
            const p = i + c.kl - c.ql;
            var lo: usize = if (c.window > 0 and p + 1 > c.window) p + 1 - c.window else 0;
            if (plant == .wider_band) {
                if (c.window == 0 or lo == 0) continue;
                lo -= 1;
            }
            const qr = x.q[(h * c.ql + i) * c.dk ..][0..c.dk];
            var mx: f64 = if (use_sink) x.sinks[h] else -std.math.inf(f64);
            var smag: f64 = 0;
            for (lo..p + 1) |j| {
                const kr = x.k[(hk * c.kl + j) * c.dk ..][0..c.dk];
                var acc: f64 = 0;
                var m: f64 = 0;
                for (qr, kr) |a, b| {
                    acc += @as(f64, a) * b;
                    m += @abs(@as(f64, a) * b);
                }
                sc[j] = acc * scale;
                mx = @max(mx, sc[j]);
                smag = @max(smag, m * scale);
            }
            var z: f64 = if (use_sink) @exp(@as(f64, x.sinks[h]) - mx) else 0;
            @memset(&ref, 0);
            @memset(&mag, 0);
            for (lo..p + 1) |j| {
                const pj = @exp(sc[j] - mx);
                z += pj;
                const vr = x.v[(hk * c.kl + j) * DV ..][0..DV];
                for (vr, &ref, &mag) |vv, *o, *mg| {
                    o.* += pj * vv;
                    mg.* += pj * @abs(@as(f64, vv));
                }
            }
            const es = 2.0 * @as(f64, @floatFromInt(c.dk)) * u * smag;
            const rel = std.math.pow(f64, 2, -8) + 2.0 * es + 2.0 * @as(f64, @floatFromInt(c.kl)) * u;
            const got = y[(h * c.ql + i) * DV ..][0..DV];
            for (got, ref, mag) |a, o, mg| {
                const r = o / z;
                const bound = std.math.pow(f64, 2, -8) * @abs(r) + rel * (mg / z + @abs(r)) + 1e-5;
                t.changed += 1;
                if (!(@abs(@as(f64, a) - r) <= bound)) t.miss += 1;
            }
        }
    }
    return t;
}

test "nax_attention_f64: reference passes bound and planted controls fail" {
    const alloc = std.testing.allocator;
    const cases = [_]struct { c: Case, plants: []const Plant, seed: u64 }{
        .{ .c = .{ .dk = 192, .h = 4, .hk = 2, .ql = 16, .kl = 32, .window = 0, .sinks = false }, .plants = &.{.next_head}, .seed = 1 },
        .{ .c = .{ .dk = 128, .h = 4, .hk = 4, .ql = 16, .kl = 16, .window = 8, .sinks = true }, .plants = &.{ .next_head, .wider_band, .no_sinks }, .seed = 5 },
    };

    for (cases) |tc| {
        const q = try alloc.alloc(f32, tc.c.h * tc.c.ql * tc.c.dk);
        defer alloc.free(q);
        const k = try alloc.alloc(f32, tc.c.hk * tc.c.kl * tc.c.dk);
        defer alloc.free(k);
        const v = try alloc.alloc(f32, tc.c.hk * tc.c.kl * DV);
        defer alloc.free(v);
        const sinks = try alloc.alloc(f32, if (tc.c.sinks) tc.c.h else 0);
        defer alloc.free(sinks);

        fillNormalBf16(q, 0.0, 0.5, tc.seed);
        fillNormalBf16(k, 0.0, 0.5, tc.seed + 1);
        fillNormalBf16(v, 0.0, 0.5, tc.seed + 2);
        if (tc.c.sinks) fillNormalBf16(sinks, 1.0, 0.5, tc.seed + 3);

        const host: Host = .{ .q = q, .k = k, .v = v, .sinks = sinks };
        const y = try computeReference(alloc, tc.c, &host);
        defer alloc.free(y);

        const ok = try tally(alloc, tc.c, &host, y, .none);
        try std.testing.expectEqual(@as(usize, 0), ok.miss);
        try std.testing.expect(ok.changed > 0);

        for (tc.plants) |plant| {
            const pt = try tally(alloc, tc.c, &host, y, plant);
            try std.testing.expect(pt.changed > 0 and pt.miss * 2 >= pt.changed);
        }
    }
}
