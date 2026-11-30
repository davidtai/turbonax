//! Float64 references for the media DiTs' int8 attention (int8_attn.zig), apart from MLX's bf16 sdpa, which
//! int8_attn.zig's own tests compare against within quantization error. The kernel is lossy by design, so the
//! reference is attention over the int8 codes the kernel itself uses: Q's codes and per-row scales and K's codes (K less
//! its per-channel mean, which no softmax row sees) and per-32-key-block scales, read back from `prepQ` and `prepK`;
//! V's per-channel codes recomputed on the host by the V prep's recipe (scale max(|v|max, 1e-20) / 127, code
//! rint(v / scale)); scale 1/sqrt(128). The one quantization the reference cannot reproduce, P's int8 codes against
//! each key block's row max, is bounded from those block maxima.
//!
//! The kernel: S = Q K^T exact in int32, times the f32 product of the row's and the block's scales (and scale log2(e))
//! for exp2; P = rint(127 2^(s - block max)) in int8, the row sum over those codes; O = P V exact in int32, rescaled per
//! block in f32; the output O |v|max / (127 l) rounded to bf16. With float64 weights p_j = exp(s_j - max s), Z their
//! sum, V's dequantized codes v^ and reference r = sum_j p_j v^_j / Z, the output is the same average with P's codes in
//! place of p, so per output column:
//!   |y - r| <= sum_j d_j |v^_j - r| / (Z - sum_j d_j) + a + 2^-8 |r| + 1e-5 A + 1e-6,
//! with d_j = (0.52 / 127) B_j + 2e-6 p_j (B_j the max weight of key j's block: P's half-code rounding, exp2's error at
//! most 0.02 code, the f32 scale products), a = sum_{j tied} (p_j + d_j) |v|max / 127 / (Z - sum d) for the keys whose
//! v / scale lies within 1e-4 of a rounding tie (the GPU's division may round them the other way), 2^-8 |r| the bf16
//! output (2^-9) doubled, A = sum_j p_j |v^_j| / Z.
//!
//! Every check has planted controls that it must reject: the next kv head's keys and values, and the keys shifted by
//! one against the values (key j + 1 scored for value j). A plant passes only when most of the outputs it changes fail
//! the bound.

const std = @import("std");
const sdk = @import("sdk");
const mlx = sdk.mlx;
const i8a = @import("int8_attn.zig");

const gpa = std.testing.allocator;
const D: usize = 128;
const BK: usize = 32;

fn requireNax() !void {
    mlx.installErrorHandler();
    if (mlx.noGpuBackend() or !sdk.mlx_device.naxAvailable()) return error.SkipZigTest;
}

fn randn(shape: []const c_int, seed: u64, s: mlx.mlx_stream) !mlx.mlx_array {
    var key = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(key);
    try mlx.check(mlx.mlx_random_key(&key, seed));
    var x = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_random_normal(&x, shape.ptr, shape.len, .float32, 0.0, 1.0, key, s));
    return x;
}

fn toBf16(x: mlx.mlx_array, s: mlx.mlx_stream) !mlx.mlx_array {
    var y = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_astype(&y, x, .bfloat16, s));
    return y;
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

const Case = struct { h: usize, kv: usize, lq: usize, l: usize };

/// The codes and scales on the host: qi [H, Lq, D], qs [H * Lq], ki [KV, L, D], ks [KV * NB], V's dequantized codes
/// vh [KV, L, D], its tie flags and the per-channel |v|max vm [KV, D].
const Host = struct {
    qi: []f32,
    qs: []f32,
    ki: []f32,
    ks: []f32,
    vh: []f64,
    tie: []bool,
    vm: []f32,

    fn deinit(self: Host) void {
        gpa.free(self.qi);
        gpa.free(self.qs);
        gpa.free(self.ki);
        gpa.free(self.ks);
        gpa.free(self.vh);
        gpa.free(self.tie);
        gpa.free(self.vm);
    }
};

/// V's codes by the V prep's recipe, dequantized; a code whose v / scale is within 1e-4 of a tie is flagged.
fn vCodes(c: Case, v: []const f32, vh: []f64, tie: []bool, vm: []f32) void {
    for (0..c.kv) |hk| for (0..D) |d| {
        var mx: f32 = 0;
        for (0..c.l) |j| mx = @max(mx, @abs(v[(hk * c.l + j) * D + d]));
        vm[hk * D + d] = mx;
    };
    for (0..c.kv) |hk| for (0..c.l) |j| for (0..D) |d| {
        const at = (hk * c.l + j) * D + d;
        const m = vm[hk * D + d];
        const sc: f32 = @max(m, 1e-20) / 127.0;
        const t: f32 = v[at] / sc;
        const code = @round(t);
        tie[at] = @abs(@abs(t - @floor(t)) - 0.5) < 1e-4;
        vh[at] = @as(f64, code) * (@as(f64, m) / 127.0);
    };
}

const Plant = enum { none, next_head, shifted_keys };

/// Outputs past the bound, and outputs the plant changed.
const Tally = struct { miss: usize = 0, changed: usize = 0 };

fn tally(c: Case, x: *const Host, y: []const f32, plant: Plant) !Tally {
    var t: Tally = .{};
    const g = c.h / c.kv;
    const nb = (c.l + BK - 1) / BK;
    const scale: f64 = 1.0 / @sqrt(128.0);
    const sc = try gpa.alloc(f64, c.l);
    defer gpa.free(sc);
    const bmax = try gpa.alloc(f64, nb);
    defer gpa.free(bmax);
    var ref: [D]f64 = undefined;
    var mag: [D]f64 = undefined;
    var dev: [D]f64 = undefined;
    var amb: [D]f64 = undefined;
    for (0..c.h) |h| {
        const hk0 = h / g;
        const hk = if (plant == .next_head) (hk0 + 1) % c.kv else hk0;
        for (0..c.lq) |i| {
            const qr = x.qi[(h * c.lq + i) * D ..][0..D];
            const qsc = @as(f64, x.qs[h * c.lq + i]) * scale;
            var mx: f64 = -std.math.inf(f64);
            for (0..c.l) |j| {
                // shifted_keys: value j meets key j + 1 (the last value meets key 0).
                const kj = if (plant == .shifted_keys) (j + 1) % c.l else j;
                const kr = x.ki[(hk * c.l + kj) * D ..][0..D];
                var acc: f64 = 0;
                for (qr, kr) |a, b| acc += @as(f64, a) * b;
                sc[j] = acc * qsc * x.ks[hk * nb + kj / BK];
                mx = @max(mx, sc[j]);
            }
            @memset(bmax, 0);
            var z: f64 = 0;
            for (0..c.l) |j| {
                sc[j] = @exp(sc[j] - mx); // the weight p_j from here on
                z += sc[j];
                bmax[j / BK] = @max(bmax[j / BK], sc[j]);
            }
            @memset(&ref, 0);
            @memset(&mag, 0);
            for (0..c.l) |j| {
                const vr = x.vh[(hk * c.l + j) * D ..][0..D];
                for (vr, &ref, &mag) |vv, *o, *mg| {
                    o.* += sc[j] * vv;
                    mg.* += sc[j] * @abs(vv);
                }
            }
            for (&ref, &mag) |*o, *mg| {
                o.* /= z;
                mg.* /= z;
            }
            @memset(&dev, 0);
            @memset(&amb, 0);
            var dsum: f64 = 0;
            for (0..c.l) |j| {
                const dj = (0.52 / 127.0) * bmax[j / BK] + 2e-6 * sc[j];
                dsum += dj;
                const at = (hk * c.l + j) * D;
                for (0..D) |d| {
                    dev[d] += dj * @abs(x.vh[at + d] - ref[d]);
                    if (x.tie[at + d]) amb[d] += (sc[j] + dj) * @as(f64, x.vm[hk * D + d]) / 127.0;
                }
            }
            const zr = z - dsum;
            if (!(zr > 0)) return error.BoundUndefined;
            const got = y[(i * c.h + h) * D ..][0..D];
            for (got, ref, mag, dev, amb) |a, r, mg, dv, am| {
                const bound = dv / zr + am / zr + std.math.pow(f64, 2, -8) * @abs(r) + 1e-5 * mg + 1e-6;
                t.changed += 1;
                if (!(@abs(@as(f64, a) - r) <= bound)) t.miss += 1;
            }
        }
    }
    return t;
}

fn runCase(c: Case, seed: u64) !void {
    const s = mlx.mlx_default_gpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    const qf = try randn(&.{ 1, @intCast(c.h), @intCast(c.lq), @intCast(D) }, seed, s);
    defer _ = mlx.mlx_array_free(qf);
    const kf = try randn(&.{ 1, @intCast(c.kv), @intCast(c.l), @intCast(D) }, seed + 1, s);
    defer _ = mlx.mlx_array_free(kf);
    // A per-channel offset on every key, the one K's smoothing removes.
    const bias = try randn(&.{ 1, @intCast(c.kv), 1, @intCast(D) }, seed + 2, s);
    defer _ = mlx.mlx_array_free(bias);
    var kb = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(kb);
    try mlx.check(mlx.mlx_add(&kb, kf, bias, s));
    const vf = try randn(&.{ 1, @intCast(c.kv), @intCast(c.l), @intCast(D) }, seed + 3, s);
    defer _ = mlx.mlx_array_free(vf);
    const q = try toBf16(qf, s);
    defer _ = mlx.mlx_array_free(q);
    const k = try toBf16(kb, s);
    defer _ = mlx.mlx_array_free(k);
    const v = try toBf16(vf, s);
    defer _ = mlx.mlx_array_free(v);

    const qp = try i8a.prepQ(q, s);
    defer for (qp) |a| {
        _ = mlx.mlx_array_free(a);
    };
    const kp = try i8a.prepK(k, s);
    defer for (kp) |a| {
        _ = mlx.mlx_array_free(a);
    };
    const vhost = try readF32(v, s);
    defer gpa.free(vhost);
    const n = c.kv * c.l * D;
    const x: Host = .{
        .qi = try readF32(qp[0], s),
        .qs = try readF32(qp[1], s),
        .ki = try readF32(kp[0], s),
        .ks = try readF32(kp[1], s),
        .vh = try gpa.alloc(f64, n),
        .tie = try gpa.alloc(bool, n),
        .vm = try gpa.alloc(f32, c.kv * D),
    };
    defer x.deinit();
    vCodes(c, vhost, x.vh, x.tie, x.vm);

    const scale: f32 = 1.0 / @sqrt(128.0);
    const out = (try i8a.attention(q, k, v, scale, s)) orelse return error.KernelDeclined;
    defer _ = mlx.mlx_array_free(out);
    const y = try readF32(out, s);
    defer gpa.free(y);

    const ok = try tally(c, &x, y, .none);
    if (ok.miss != 0) std.debug.print("int8_attn f64 {any}: {d} of {d} outputs past the bound\n", .{ c, ok.miss, ok.changed });
    try std.testing.expectEqual(@as(usize, 0), ok.miss);
    for ([_]Plant{ .next_head, .shifted_keys }) |p| {
        const pt = try tally(c, &x, y, p);
        if (pt.miss * 2 < pt.changed) std.debug.print("int8_attn f64 {any}: plant {s} caught only {d} of {d}\n", .{ c, @tagName(p), pt.miss, pt.changed });
        try std.testing.expect(pt.changed > 0 and pt.miss * 2 >= pt.changed);
    }
}

fn caseFloat64() !void {
    try requireNax();
    // GQA 4 with fewer queries than keys and a ragged last key block (333 = 10 x 32 + 13); MHA over whole blocks.
    try runCase(.{ .h = 8, .kv = 2, .lq = 100, .l = 333 }, 21);
    try runCase(.{ .h = 4, .kv = 4, .lq = 64, .l = 256 }, 31);
}

pub const suite = struct {
    pub const testFloat64 = caseFloat64;
};
