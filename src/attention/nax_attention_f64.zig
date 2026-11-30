//! Float64 references for the NAX prefill attention at q/k 192 or 128, v 128 (nax_attention.zig), apart from MLX's
//! fp32 sdpa, which nax_attention.zig's own tests compare against. Each output is checked against attention computed on
//! the CPU in float64 from the operands the kernel reads: q, k, v and the sinks as stored (bf16), scale 1/sqrt(DK);
//! query i (position p = i + kL - qL) sees keys c <= p, and c > p - WINDOW when WINDOW > 0; a sink adds exp(sink[h])
//! to the row's denominator and nothing to its sum.
//!
//! The kernel: QK^T through the tensor op in f32 (bf16 products are exact in f32), the scores times scale log2(e) and
//! an online softmax through fast::exp2 in f32, PV through the tensor op with the f32 probabilities against bf16 V
//! (counted as if the probabilities were rounded to bf16), the f32 row sum, the output times 1 / sum rounded to bf16.
//! The bound of an output y with float64 reference r, A = sum_j p_j |v_j| / Z (Z the denominator, the sink included)
//! and the row's score magnitude S = max_j scale sum_d |q_d k_jd|:
//!   |y - r| <= 2^-8 |r| + (2^-8 + 2 e_s + 2 kL u) (A + |r|) + 1e-5,
//! with u = 2^-24, e_s = 2 DK u S the scores' error (f32 sums doubled), which moves each weight by at most 2 e_s
//! relative; 2^-8 the probabilities' rounding into the PV op (2^-9) doubled for fast::exp2; 2 kL u the f32 PV and row
//! sums; 2^-8 |r| the bf16 output (2^-9) doubled.
//!
//! Every check has planted controls that it must reject: the next kv head's keys and values, (a sliding band of 8)
//! the band one key wider, and (sinks over that band) the sinks dropped. A plant passes only when most of the outputs
//! it changes fail the bound. The opt-in hd-256 int8 QK path is lossy and has its own fp32 tracking test there.

const std = @import("std");
const sdk = @import("sdk");
const mlx = sdk.mlx;
const nax = @import("nax_attention.zig");

const gpa = std.testing.allocator;
const DV: usize = 128;

fn requireNax() !void {
    mlx.installErrorHandler();
    if (mlx.noGpuBackend() or !sdk.mlx_device.naxAvailable()) return error.SkipZigTest;
}

/// bf16 values N(mean, sd) of `shape`.
fn randBf16(shape: []const c_int, mean: f32, sd: f32, seed: u64, s: mlx.mlx_stream) !mlx.mlx_array {
    var key = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(key);
    try mlx.check(mlx.mlx_random_key(&key, seed));
    var f = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(f);
    try mlx.check(mlx.mlx_random_normal(&f, shape.ptr, shape.len, .float32, mean, sd, key, s));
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

const Case = struct { dk: usize, h: usize, hk: usize, ql: usize, kl: usize, window: usize, sinks: bool };

const Plant = enum { none, next_head, wider_band, no_sinks };

/// Outputs past the bound, and outputs the plant changed.
const Tally = struct { miss: usize = 0, changed: usize = 0 };

/// The operands on the host: q [H, qL, DK], k [HK, kL, DK], v [HK, kL, 128], the sinks [H] (empty without).
const Host = struct {
    q: []f32,
    k: []f32,
    v: []f32,
    sinks: []f32,

    fn deinit(self: Host) void {
        gpa.free(self.q);
        gpa.free(self.k);
        gpa.free(self.v);
        gpa.free(self.sinks);
    }
};

fn tally(c: Case, x: *const Host, y: []const f32, plant: Plant) !Tally {
    var t: Tally = .{};
    const g = c.h / c.hk;
    const scale: f64 = 1.0 / @sqrt(@as(f64, @floatFromInt(c.dk)));
    const u = std.math.pow(f64, 2, -24);
    const sc = try gpa.alloc(f64, c.kl);
    defer gpa.free(sc);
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
                if (c.window == 0 or lo == 0) continue; // the band is already at key 0: nothing changes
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

fn runCase(c: Case, plants: []const Plant, seed: u64) !void {
    const s = mlx.mlx_default_gpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    const q = try randBf16(&.{ 1, @intCast(c.h), @intCast(c.ql), @intCast(c.dk) }, 0, 0.5, seed, s);
    defer _ = mlx.mlx_array_free(q);
    const k = try randBf16(&.{ 1, @intCast(c.hk), @intCast(c.kl), @intCast(c.dk) }, 0, 0.5, seed + 1, s);
    defer _ = mlx.mlx_array_free(k);
    const v = try randBf16(&.{ 1, @intCast(c.hk), @intCast(c.kl), @intCast(DV) }, 0, 0.5, seed + 2, s);
    defer _ = mlx.mlx_array_free(v);
    // Sinks near e^1 against a band of 8 keys of weight ~1 each: a share of every row's denominator.
    const sk: ?mlx.mlx_array = if (c.sinks) try randBf16(&.{@intCast(c.h)}, 1.0, 0.5, seed + 3, s) else null;
    defer if (sk) |a| {
        _ = mlx.mlx_array_free(a);
    };
    const x: Host = .{
        .q = try readF32(q, s),
        .k = try readF32(k, s),
        .v = try readF32(v, s),
        .sinks = if (sk) |a| try readF32(a, s) else try gpa.alloc(f32, 0),
    };
    defer x.deinit();
    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(c.dk)));
    const out = (try nax.attention(s, q, k, v, scale, @intCast(c.window), sk)) orelse return error.KernelDeclined;
    defer _ = mlx.mlx_array_free(out);
    const y = try readF32(out, s);
    defer gpa.free(y);

    const ok = try tally(c, &x, y, .none);
    if (ok.miss != 0) std.debug.print("nax_attention f64 {any}: {d} of {d} outputs past the bound\n", .{ c, ok.miss, ok.changed });
    try std.testing.expectEqual(@as(usize, 0), ok.miss);
    for (plants) |p| {
        const pt = try tally(c, &x, y, p);
        if (pt.miss * 2 < pt.changed) std.debug.print("nax_attention f64 {any}: plant {s} caught only {d} of {d}\n", .{ c, @tagName(p), pt.miss, pt.changed });
        try std.testing.expect(pt.changed > 0 and pt.miss * 2 >= pt.changed);
    }
}

fn caseFloat64() !void {
    try requireNax();
    // A cached prefix with ragged query and key tails (MiMo's 192); a band of 8 with sinks over whole tiles of 40
    // (Flint's 128), where one key or the sinks move every output measurably; a band of 128 with sinks at GQA 4.
    try runCase(.{ .dk = 192, .h = 4, .hk = 2, .ql = 100, .kl = 300, .window = 0, .sinks = false }, &.{.next_head}, 1);
    try runCase(.{ .dk = 128, .h = 4, .hk = 4, .ql = 40, .kl = 40, .window = 8, .sinks = true }, &.{ .next_head, .wider_band, .no_sinks }, 5);
    try runCase(.{ .dk = 192, .h = 8, .hk = 2, .ql = 200, .kl = 333, .window = 128, .sinks = true }, &.{.next_head}, 9);
}

pub const suite = struct {
    pub const testFloat64 = caseFloat64;
};
