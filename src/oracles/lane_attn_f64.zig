// SPDX-License-Identifier: Apache-2.0
//! Float64 reference oracle for lane decode attention (`D = 256`, `scale = 1/16`).
//!
//! Pure std-only Zig (zero MLX, zero GPU dependency) so host unit tests and live GPU
//! parity tests can verify chain and tree decode windows against exact `f64` reference
//! outputs and analytical bounds.
//!
//! Each output row is checked against attention computed on the CPU in float64 from
//! the operands the kernels read: `q`, `k`, and `v` as stored (BF16), scale `1/16`,
//! each row over its own visible keys (a chain row `r` sees `[0, committed + r + 1)`;
//! a tree node sees `[0, committed)` plus `committed + path[r][0..depth[r]+1]`).
//!
//! Analytical bound for an output `y` with float64 reference `r`,
//! `A = sum_j p_j |v_j| / sum_j p_j`, and score magnitude `S = max_j scale * sum_d |q_d k_jd|`:
//!   `|y - r| <= 2^-8 |r| + (2^-10 + 2 e_s + 1e-5) (A + |r|) + 1e-4`
//! where `e_s = 2 * D * 2^-24 * S`.

const std = @import("std");

pub const D: usize = 256;
pub const SCALE: f64 = 1.0 / 16.0;

pub const Plant = enum {
    none,
    next_head,
    drop_newest,
    drop_own,
};

/// Count of outputs past the analytical bound (`miss`) and outputs evaluated (`changed`).
pub const Tally = struct {
    miss: usize,
    changed: usize,
};

/// Host operands: `q [H, W, D]`, `k [HKV, LK, D]`, `v [HKV, LK, D]`.
pub const Host = struct {
    q: []const f32,
    k: []const f32,
    v: []const f32,
    h: usize,
    hkv: usize,
    w: usize,
    lk: usize,

    pub fn qRow(self: *const Host, head: usize, r: usize) []const f32 {
        return self.q[(head * self.w + r) * D ..][0..D];
    }

    pub fn kRow(self: *const Host, hk: usize, j: usize) []const f32 {
        return self.k[(hk * self.lk + j) * D ..][0..D];
    }

    pub fn vRow(self: *const Host, hk: usize, j: usize) []const f32 {
        return self.v[(hk * self.lk + j) * D ..][0..D];
    }
};

/// Visible keys per window row: chain (`[0, committed + r + 1)`) or tree (`[0, committed)` + path).
pub const Rows = struct {
    chain: bool,
    committed: usize,
    depth: []const i32,
    path: []const i32,
    maxd: usize,

    pub fn keys(self: Rows, r: usize, plant: Plant, buf: []usize) []usize {
        if (self.chain) {
            var n = self.committed + r + 1;
            if (plant == .drop_newest) n -= 1;
            for (0..n) |i| buf[i] = i;
            return buf[0..n];
        }
        var n: usize = 0;
        for (0..self.committed) |i| {
            buf[n] = i;
            n += 1;
        }
        const du: usize = @intCast(self.depth[r]);
        const last = if (plant == .drop_own) du else du + 1;
        for (0..last) |i| {
            buf[n] = self.committed + @as(usize, @intCast(self.path[r * self.maxd + i]));
            n += 1;
        }
        return buf[0..n];
    }
};

/// Round an `f32` value to nearest-even BF16, returned as `f32`.
pub fn roundBf16(v: f32) f32 {
    if (std.math.isNan(v)) return v;
    const u: u32 = @bitCast(v);
    const r: u32 = ((u +% 0x7FFF +% ((u >> 16) & 1)) >> 16) << 16;
    return @bitCast(r);
}

/// Fill `buf` with standard normal values rounded to BF16.
pub fn fillNormalBf16(buf: []f32, seed: u64) void {
    var prng = std.Random.DefaultPrng.init(seed);
    const rng = prng.random();
    for (buf) |*v| v.* = roundBf16(rng.floatNorm(f32));
}

/// Compute exact float64 attention row over `keys` of KV head `hk`, plus per-column bounds.
pub fn refRow(
    allocator: std.mem.Allocator,
    x: *const Host,
    head: usize,
    r: usize,
    hk: usize,
    keys: []const usize,
    out: *[D]f64,
    bound: *[D]f64,
) !void {
    const sc = try allocator.alloc(f64, keys.len);
    defer allocator.free(sc);
    const qr = x.qRow(head, r);
    var mx: f64 = -std.math.inf(f64);
    var smag: f64 = 0;
    for (keys, sc) |j, *sj| {
        var acc: f64 = 0;
        var mag: f64 = 0;
        for (qr, x.kRow(hk, j)) |a, b| {
            acc += @as(f64, a) * b;
            mag += @abs(@as(f64, a) * b);
        }
        sj.* = acc * SCALE;
        mx = @max(mx, sj.*);
        smag = @max(smag, mag * SCALE);
    }
    @memset(out, 0);
    var mag_v: [D]f64 = @splat(0);
    var z: f64 = 0;
    for (keys, sc) |j, sj| {
        const p = @exp(sj - mx);
        z += p;
        for (x.vRow(hk, j), out, &mag_v) |vv, *o, *m| {
            o.* += p * vv;
            m.* += p * @abs(@as(f64, vv));
        }
    }
    const es = 2.0 * @as(f64, @floatFromInt(D)) * std.math.pow(f64, 2, -24) * smag;
    const rel = std.math.pow(f64, 2, -10) + 2.0 * es + 1e-5;
    for (out, bound, mag_v) |*o, *b, m| {
        o.* /= z;
        b.* = std.math.pow(f64, 2, -8) * @abs(o.*) + rel * (m / z + @abs(o.*)) + 1e-4;
    }
}

/// Compute exact float64 reference output rounded to BF16 `[H, W, D]` (caller frees slice).
pub fn computeReference(allocator: std.mem.Allocator, x: *const Host, rows: Rows) ![]f32 {
    const out = try allocator.alloc(f32, x.h * x.w * D);
    errdefer allocator.free(out);
    const key_buf = try allocator.alloc(usize, x.lk);
    defer allocator.free(key_buf);
    const g = x.h / x.hkv;
    var ref: [D]f64 = undefined;
    var bound: [D]f64 = undefined;

    for (0..x.h) |head| {
        const hk = head / g;
        for (0..x.w) |r| {
            const ks = rows.keys(r, .none, key_buf);
            try refRow(allocator, x, head, r, hk, ks, &ref, &bound);
            const dst = out[(head * x.w + r) * D ..][0..D];
            for (dst, ref) |*d, o| d.* = roundBf16(@floatCast(o));
        }
    }
    return out;
}

/// Evaluate `y [H, W, D]` against the float64 reference under `plant`.
pub fn tally(allocator: std.mem.Allocator, x: *const Host, rows: Rows, y: []const f32, plant: Plant) !Tally {
    var t: Tally = .{ .miss = 0, .changed = 0 };
    const buf = try allocator.alloc(usize, x.lk);
    defer allocator.free(buf);
    const g = x.h / x.hkv;
    var ref: [D]f64 = undefined;
    var bound: [D]f64 = undefined;

    for (0..x.h) |head| {
        const hk = head / g;
        const rh = if (plant == .next_head) (hk + 1) % x.hkv else hk;
        for (0..x.w) |r| {
            const ks = rows.keys(r, plant, buf);
            try refRow(allocator, x, head, r, rh, ks, &ref, &bound);
            const got = y[(head * x.w + r) * D ..][0..D];
            for (got, ref, bound) |a, b, e| {
                t.changed += 1;
                if (!(@abs(@as(f64, a) - b) <= e)) t.miss += 1;
            }
        }
    }
    return t;
}

test "lane_attn_f64: chain and tree references pass bound and planted controls fail" {
    const alloc = std.testing.allocator;
    const h: usize = 8;
    const hkv: usize = 2;

    // Chain case: W=8, LK=24 (committed=16).
    {
        const w: usize = 8;
        const lk: usize = 24;
        const q = try alloc.alloc(f32, h * w * D);
        defer alloc.free(q);
        const k = try alloc.alloc(f32, hkv * lk * D);
        defer alloc.free(k);
        const v = try alloc.alloc(f32, hkv * lk * D);
        defer alloc.free(v);
        fillNormalBf16(q, 1);
        fillNormalBf16(k, 2);
        fillNormalBf16(v, 3);

        const host: Host = .{ .q = q, .k = k, .v = v, .h = h, .hkv = hkv, .w = w, .lk = lk };
        const rows: Rows = .{ .chain = true, .committed = lk - w, .depth = &.{}, .path = &.{}, .maxd = 0 };
        const y = try computeReference(alloc, &host, rows);
        defer alloc.free(y);

        const ok = try tally(alloc, &host, rows, y, .none);
        try std.testing.expectEqual(@as(usize, 0), ok.miss);
        for ([_]Plant{ .next_head, .drop_newest }) |plant| {
            const pt = try tally(alloc, &host, rows, y, plant);
            try std.testing.expect(pt.changed > 0 and pt.miss * 2 >= pt.changed);
        }
    }

    // Tree case: 6 nodes over 10 committed keys.
    {
        const tw: usize = 6;
        const maxd: usize = 4;
        const committed: usize = 10;
        const lk: usize = committed + tw;
        const parents = [_]i32{ -1, 0, 0, 1, 2, 3 };
        var depth: [tw]i32 = undefined;
        var path: [tw * maxd]i32 = @splat(0);
        for (0..tw) |r| {
            depth[r] = if (parents[r] < 0) 0 else depth[@intCast(parents[r])] + 1;
            var cur: i32 = @intCast(r);
            var d = depth[r];
            while (cur >= 0) : (d -= 1) {
                path[r * maxd + @as(usize, @intCast(d))] = cur;
                cur = parents[@intCast(cur)];
            }
        }

        const q = try alloc.alloc(f32, h * tw * D);
        defer alloc.free(q);
        const k = try alloc.alloc(f32, hkv * lk * D);
        defer alloc.free(k);
        const v = try alloc.alloc(f32, hkv * lk * D);
        defer alloc.free(v);
        fillNormalBf16(q, 11);
        fillNormalBf16(k, 12);
        fillNormalBf16(v, 13);

        const host: Host = .{ .q = q, .k = k, .v = v, .h = h, .hkv = hkv, .w = tw, .lk = lk };
        const rows: Rows = .{ .chain = false, .committed = committed, .depth = &depth, .path = &path, .maxd = maxd };
        const y = try computeReference(alloc, &host, rows);
        defer alloc.free(y);

        const ok = try tally(alloc, &host, rows, y, .none);
        try std.testing.expectEqual(@as(usize, 0), ok.miss);
        for ([_]Plant{ .next_head, .drop_own }) |plant| {
            const pt = try tally(alloc, &host, rows, y, plant);
            try std.testing.expect(pt.changed > 0 and pt.miss * 2 >= pt.changed);
        }
    }
}
