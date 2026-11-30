//! Float64 references for the lane decode attention (lane_attn.zig), apart from MLX's sdpa and the one-row step, which
//! lane_attn.zig's own tests compare against. Each output row is checked against attention computed on the CPU in
//! float64 from the operands the kernels read: q, k and v as stored (bf16), scale 1/16, each row over its own keys (a
//! chain's row r at position L - W + r sees keys [0, L - W + r + 1); a tree node sees the committed keys and its path's
//! rows).
//!
//! The kernels: QK^T through the tensor op in f32 (bf16 products are exact in f32), an online softmax in f32 with
//! fast::exp, the probabilities rounded to half for the PV tensor op while the row sums keep the f32 values, the chunks
//! merged in f32, the output rounded to bf16. The bound of an output y with float64 reference r, A = sum_j p_j |v_j| /
//! sum_j p_j and the row's score magnitude S = max_j scale sum_d |q_d k_jd|:
//!   |y - r| <= 2^-8 |r| + (2^-10 + 2 e_s + 1e-5) (A + |r|) + 1e-4,
//! with e_s = 2 D u S (u = 2^-24, D = 256, the f32 sums doubled) the scores' error, which moves each weight by at most
//! 2 e_s relative; 2^-10 the half probabilities' rounding (2^-11) doubled for fast::exp and the sum order; 2^-8 |r| the
//! bf16 output (2^-9) doubled; 1e-4 the probabilities below half's normal range (2^-25 each, up to 600 keys, |v| < 5).
//!
//! Every check has planted controls that it must reject: the next kv head's keys and values, (a chain over a short
//! cache) each row without its own newest key, and (a tree over a short prefix) each node without its own row. A plant
//! passes only when most of the outputs it changes fail the bound.

const std = @import("std");
const sdk = @import("sdk");
const mlx = sdk.mlx;
const lane = @import("lane_attn.zig");

const gpa = std.testing.allocator;

// Qwen3.8-27B's attention: 24 query heads over 4 kv heads, head dim 256.
const H: usize = 24;
const HKV: usize = 4;
const G: usize = H / HKV;
const D: usize = 256;
const SCALE: f64 = 1.0 / 16.0;

fn requireNax() !void {
    mlx.installErrorHandler();
    if (mlx.noGpuBackend() or !sdk.mlx_device.naxAvailable()) return error.SkipZigTest;
}

fn randBf16(shape: []const c_int, seed: u64, s: mlx.mlx_stream) !mlx.mlx_array {
    var key = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(key);
    try mlx.check(mlx.mlx_random_key(&key, seed));
    var f = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(f);
    try mlx.check(mlx.mlx_random_normal(&f, shape.ptr, shape.len, .float32, 0.0, 1.0, key, s));
    var out = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_astype(&out, f, .bfloat16, s));
    return out;
}

/// `a`'s values as f32 on the host, row-major whatever its strides (a copy the caller frees).
fn readF32(a: mlx.mlx_array, s: mlx.mlx_stream) ![]f32 {
    var f = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(f);
    try mlx.check(mlx.mlx_astype(&f, a, .float32, s));
    var c = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(c);
    try mlx.check(mlx.mlx_contiguous(&c, f, false, s));
    try mlx.check(mlx.mlx_array_eval(c));
    const len: usize = mlx.mlx_array_size(c);
    const out = try gpa.alloc(f32, len);
    @memcpy(out, (mlx.mlx_array_data_float32(c) orelse return error.NoHostData)[0..len]);
    return out;
}

/// The operands on the host: q [H, W, D], k and v [HKV, LK, D].
const Host = struct {
    q: []f32,
    k: []f32,
    v: []f32,
    w: usize,
    lk: usize,

    fn qRow(self: *const Host, h: usize, r: usize) []const f32 {
        return self.q[(h * self.w + r) * D ..][0..D];
    }

    fn kRow(self: *const Host, hk: usize, j: usize) []const f32 {
        return self.k[(hk * self.lk + j) * D ..][0..D];
    }

    fn vRow(self: *const Host, hk: usize, j: usize) []const f32 {
        return self.v[(hk * self.lk + j) * D ..][0..D];
    }

    fn deinit(self: Host) void {
        gpa.free(self.q);
        gpa.free(self.k);
        gpa.free(self.v);
    }
};

/// The float64 row over keys `keys` of kv head `hk`; `bound` gets each column's bound.
fn refRow(x: *const Host, h: usize, r: usize, hk: usize, keys: []const usize, out: *[D]f64, bound: *[D]f64) !void {
    const sc = try gpa.alloc(f64, keys.len);
    defer gpa.free(sc);
    const qr = x.qRow(h, r);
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

const Plant = enum { none, next_head, drop_newest, drop_own };

/// Outputs past the bound, and outputs the plant changed (all of them but for a plant that leaves a row as it is).
const Tally = struct { miss: usize = 0, changed: usize = 0 };

/// A row's keys: a chain row r sees [0, L - W + r + 1), a tree node the committed keys [0, P) and P + its path's rows
/// (depth order, itself last).
const Rows = struct {
    chain: bool,
    committed: usize,
    depth: []const i32,
    path: []const i32,
    maxd: usize,

    fn keys(self: Rows, r: usize, plant: Plant, buf: []usize) []usize {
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

fn tally(x: *const Host, rows: Rows, y: []const f32, plant: Plant) !Tally {
    var t: Tally = .{};
    const buf = try gpa.alloc(usize, x.lk);
    defer gpa.free(buf);
    var ref: [D]f64 = undefined;
    var bound: [D]f64 = undefined;
    for (0..H) |h| {
        const hk = h / G;
        const rh = if (plant == .next_head) (hk + 1) % HKV else hk;
        for (0..x.w) |r| {
            const ks = rows.keys(r, plant, buf);
            try refRow(x, h, r, rh, ks, &ref, &bound);
            const got = y[(h * x.w + r) * D ..][0..D];
            for (got, ref, bound) |a, b, e| {
                t.changed += 1;
                if (!(@abs(@as(f64, a) - b) <= e)) t.miss += 1;
            }
        }
    }
    return t;
}

/// One window: q [1, H, W, D] over k, v [1, HKV, LK, D] (views into CAP-row buffers when `cap` > LK, so the kernels
/// read through strides), checked and its plants rejected.
fn runCase(w: usize, lk: usize, cap: usize, tree: ?lane.Tree, rows: Rows, plants: []const Plant, seed: u64) !void {
    const s = mlx.mlx_default_gpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    const wc: c_int = @intCast(w);
    const lc: c_int = @intCast(lk);
    const cc: c_int = @intCast(@max(cap, lk));
    const q = try randBf16(&.{ 1, @intCast(H), wc, @intCast(D) }, seed, s);
    defer _ = mlx.mlx_array_free(q);
    const kb = try randBf16(&.{ 1, @intCast(HKV), cc, @intCast(D) }, seed + 1, s);
    defer _ = mlx.mlx_array_free(kb);
    const vb = try randBf16(&.{ 1, @intCast(HKV), cc, @intCast(D) }, seed + 2, s);
    defer _ = mlx.mlx_array_free(vb);
    var k = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(k);
    var v = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(v);
    const start = [_]c_int{ 0, 0, 0, 0 };
    const stop = [_]c_int{ 1, @intCast(HKV), lc, @intCast(D) };
    const step = [_]c_int{ 1, 1, 1, 1 };
    try mlx.check(mlx.mlx_slice(&k, kb, &start, 4, &stop, 4, &step, 4, s));
    try mlx.check(mlx.mlx_slice(&v, vb, &start, 4, &stop, 4, &step, 4, s));
    const x: Host = .{ .q = try readF32(q, s), .k = try readF32(k, s), .v = try readF32(v, s), .w = w, .lk = lk };
    defer x.deinit();

    var out = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(out);
    if (!try lane.sdpa(&out, q, k, v, @floatCast(SCALE), tree, s)) return error.KernelDeclined;
    const y = try readF32(out, s);
    defer gpa.free(y);

    const ok = try tally(&x, rows, y, .none);
    if (ok.miss != 0) std.debug.print("lane_attn f64 W={d} keys={d}: {d} of {d} outputs past the bound\n", .{ w, lk, ok.miss, ok.changed });
    try std.testing.expectEqual(@as(usize, 0), ok.miss);
    for (plants) |p| {
        const pt = try tally(&x, rows, y, p);
        if (pt.miss * 2 < pt.changed) std.debug.print("lane_attn f64 W={d} keys={d}: plant {s} caught only {d} of {d}\n", .{ w, lk, @tagName(p), pt.miss, pt.changed });
        try std.testing.expect(pt.changed > 0 and pt.miss * 2 >= pt.changed);
    }
}

fn caseFloat64() !void {
    try requireNax();
    // Chains: 600 keys (one whole chunk, a second ending mid-tile) read through strides of 700-row buffers; and 24 keys
    // (one partial tile, rows over 9 to 24 keys), where one key moves every output measurably.
    const W: usize = 16;
    try runCase(W, 600, 700, null, .{ .chain = true, .committed = 600 - W, .depth = &.{}, .path = &.{}, .maxd = 0 }, &.{.next_head}, 1);
    try runCase(W, 24, 0, null, .{ .chain = true, .committed = 24 - W, .depth = &.{}, .path = &.{}, .maxd = 0 }, &.{ .next_head, .drop_newest }, 4);

    // A tree: 0 root, 1 and 2 children of 0, 3 child of 1, 4 child of 2, 5 child of 3; over 150 committed keys (two
    // whole tiles and a partial one) and over 10 (no whole tile; one row is a measurable share of a node's keys).
    const TW: usize = 6;
    const MAXD: usize = 4;
    const parents = [_]i32{ -1, 0, 0, 1, 2, 3 };
    var depth: [TW]i32 = undefined;
    var path: [TW * MAXD]i32 = @splat(0);
    for (0..TW) |r| {
        depth[r] = if (parents[r] < 0) 0 else depth[@intCast(parents[r])] + 1;
        var cur: i32 = @intCast(r);
        var d = depth[r];
        while (cur >= 0) : (d -= 1) {
            path[r * MAXD + @as(usize, @intCast(d))] = cur;
            cur = parents[@intCast(cur)];
        }
    }
    const tree = lane.Tree{
        .depth = mlx.mlx_array_new_data(&depth, &[_]c_int{@intCast(TW)}, 1, .int32),
        .path = mlx.mlx_array_new_data(&path, &[_]c_int{ @intCast(TW), @intCast(MAXD) }, 2, .int32),
        .max_depth = @intCast(MAXD - 1),
    };
    defer _ = mlx.mlx_array_free(tree.depth);
    defer _ = mlx.mlx_array_free(tree.path);
    for ([_]usize{ 150, 10 }) |p| {
        const rows: Rows = .{ .chain = false, .committed = p, .depth = &depth, .path = &path, .maxd = MAXD };
        const plants: []const Plant = if (p <= 16) &.{ .next_head, .drop_own } else &.{.next_head};
        try runCase(TW, p + TW, 0, tree, rows, plants, 11 + p);
    }
}

pub const suite = struct {
    pub const testFloat64 = caseFloat64;
};
