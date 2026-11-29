//! Float64 references for the gathered GEMMs (gather.zig), apart from MLX's own gather_qmm, which gather.zig's
//! bit-for-bit tests compare against. Each output is checked against a product computed on the CPU in float64 from the
//! same operands: x as stored (bf16), the bank as MLX's dequantize gives it in f32 (an fp4 value times its scale is
//! exact in f32 and in bf16; an affine weight is scale x q + bias, which the kernel rounds to bf16 before its tile).
//!
//! The bound of an output y with float64 reference r and term magnitude m = sum_k |x_k w_k|:
//!   |y - r| <= e_w m + 2^-8 |r|,
//! e_w = 1e-3 for fp4 banks (the f32 sums' order) and 2^-8 for affine ones (each weight's bf16 rounding on top). The
//! paired SwiGLU propagates its two products' bounds through silu(g) u (|silu'| < 1.1), plus the bf16 roundings of the
//! scaled products, the sigmoid table's value and the output (2^-6 of |silu(g) u| in all).
//!
//! Every check has a planted control that it must reject: the experts shifted by one (a wrong bank row), the row map
//! one token late, a dropped per-expert gate scale. A plant passes only when most of its outputs fail the bound.

const std = @import("std");
const sdk = @import("sdk");
const mlx = sdk.mlx;
const gather = @import("gather.zig");

const gpa = std.testing.allocator;

const Format = struct { name: []const u8, bits: u32, group: u32, mx: bool };

const formats = [_]Format{
    .{ .name = "affine 4-bit g64", .bits = 4, .group = 64, .mx = false },
    .{ .name = "affine 8-bit g32", .bits = 8, .group = 32, .mx = false },
    .{ .name = "MXFP4", .bits = 4, .group = 32, .mx = true },
    .{ .name = "NVFP4", .bits = 4, .group = 16, .mx = true },
};

fn modeName(f: Format) [*:0]const u8 {
    return if (!f.mx) "affine" else if (f.group == 16) "nvfp4" else "mxfp4";
}

const experts: c_int = 16;
const n: c_int = 128;
const k: c_int = 256;
const tokens: c_int = 96;
const top_k: c_int = 4;
const rows: c_int = tokens * top_k;

fn requireNax() !void {
    mlx.installErrorHandler();
    if (mlx.noGpuBackend() or !sdk.mlx_device.naxAvailable()) return error.SkipZigTest;
}

/// A quantized bank [experts, n, k] and its dequantized f32 values on the host.
const Bank = struct {
    w: mlx.mlx_array,
    sc: mlx.mlx_array,
    bi: mlx.mlx_array,
    host: []f32,

    fn init(f: Format, seed: u64, s: mlx.mlx_stream) !Bank {
        var key = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(key);
        try mlx.check(mlx.mlx_random_key(&key, seed));
        var wf = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(wf);
        try mlx.check(mlx.mlx_random_normal(&wf, &[_]c_int{ experts, n, k }, 3, .bfloat16, 0, 0.05, key, s));
        var q = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(q);
        try mlx.check(mlx.mlx_quantize(&q, wf, mlx.mlx_optional_int.some(@intCast(f.group)), mlx.mlx_optional_int.some(@intCast(f.bits)), modeName(f), .{}, s));
        var w = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(w);
        var sc = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(sc);
        var bi: mlx.mlx_array = .{ .ctx = null };
        errdefer if (bi.ctx != null) {
            _ = mlx.mlx_array_free(bi);
        };
        try mlx.check(mlx.mlx_vector_array_get(&w, q, 0));
        try mlx.check(mlx.mlx_vector_array_get(&sc, q, 1));
        if (!f.mx) {
            bi = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_vector_array_get(&bi, q, 2));
        }
        var wd = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(wd);
        try mlx.check(mlx.mlx_dequantize(&wd, w, sc, bi, mlx.mlx_optional_int.some(@intCast(f.group)), mlx.mlx_optional_int.some(@intCast(f.bits)), modeName(f), .{}, .{ .value = .float32, .has_value = true }, s));
        const host = try readF32(wd, s);
        return .{ .w = w, .sc = sc, .bi = bi, .host = host };
    }

    fn deinit(b: Bank) void {
        _ = mlx.mlx_array_free(b.w);
        _ = mlx.mlx_array_free(b.sc);
        if (b.bi.ctx != null) _ = mlx.mlx_array_free(b.bi);
        gpa.free(b.host);
    }

    fn at(b: Bank, e: usize, j: usize) []const f32 {
        const off = (e * @as(usize, @intCast(n)) + j) * @as(usize, @intCast(k));
        return b.host[off..][0..@intCast(k)];
    }
};

/// `a`'s values as f32 on the host (any float dtype; a copy the caller frees).
fn readF32(a: mlx.mlx_array, s: mlx.mlx_stream) ![]f32 {
    var f = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(f);
    try mlx.check(mlx.mlx_astype(&f, a, .float32, s));
    try mlx.check(mlx.mlx_array_eval(f));
    const len: usize = mlx.mlx_array_size(f);
    const out = try gpa.alloc(f32, len);
    @memcpy(out, (mlx.mlx_array_data_float32(f) orelse return error.NoHostData)[0..len]);
    return out;
}

/// The call's operands: x [tokens, 1, k] (bf16), the rows' experts `ids` (sorted, every expert at least 8 rows, uneven)
/// and their tokens `map`.
const Call = struct {
    x: mlx.mlx_array,
    xh: []f32,
    ids_h: [rows]u32,
    map_h: [rows]u32,
    ids: mlx.mlx_array,
    map: mlx.mlx_array,

    fn init(seed: u64, s: mlx.mlx_stream) !Call {
        var key = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(key);
        try mlx.check(mlx.mlx_random_key(&key, seed));
        var x = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(x);
        try mlx.check(mlx.mlx_random_normal(&x, &[_]c_int{ tokens, 1, k }, 3, .bfloat16, 0, 0.5, key, s));
        try mlx.check(mlx.mlx_array_eval(x));
        var c: Call = .{ .x = x, .xh = try readF32(x, s), .ids_h = undefined, .map_h = undefined, .ids = undefined, .map = undefined };
        // Expert e takes 8 + 2 (e mod 9) rows, the rest go to the last expert; sorted by expert.
        var at: usize = 0;
        for (0..@intCast(experts)) |e| {
            const take: usize = if (e + 1 == experts) rows - at else 8 + 2 * (e % 9);
            for (0..take) |_| {
                c.ids_h[at] = @intCast(e);
                at += 1;
            }
        }
        std.debug.assert(at == rows);
        for (&c.map_h, 0..) |*v, i| v.* = @intCast((i * 37 + 5) % @as(usize, @intCast(tokens)));
        c.ids = mlx.mlx_array_new_data(&c.ids_h, &[_]c_int{rows}, 1, .uint32);
        c.map = mlx.mlx_array_new_data(&c.map_h, &[_]c_int{rows}, 1, .uint32);
        return c;
    }

    fn deinit(c: Call) void {
        _ = mlx.mlx_array_free(c.x);
        _ = mlx.mlx_array_free(c.ids);
        _ = mlx.mlx_array_free(c.map);
        gpa.free(c.xh);
    }

    fn row(c: *const Call, t: usize) []const f32 {
        return c.xh[t * @as(usize, @intCast(k)) ..][0..@intCast(k)];
    }
};

/// A float64 dot product and its term magnitude.
const Dot = struct { v: f64, mag: f64 };

fn dot(x: []const f32, w: []const f32) Dot {
    var v: f64 = 0;
    var mag: f64 = 0;
    for (x, w) |a, b| {
        const p = @as(f64, a) * @as(f64, b);
        v += p;
        mag += @abs(p);
    }
    return .{ .v = v, .mag = mag };
}

fn weightErr(f: Format) f64 {
    return if (f.mx) 1e-3 else std.math.pow(f64, 2, -8);
}

/// How many of `got`'s outputs ([rows, 1, n], bf16) fall outside the bound of the plain or row-mapped product over
/// `bank` at experts `ids` and tokens `tok` (null: row r's own token).
fn plainMisses(f: Format, bank: Bank, c: *const Call, got: mlx.mlx_array, ids: []const u32, tok: ?[]const u32, s: mlx.mlx_stream) !usize {
    const y = try readF32(got, s);
    defer gpa.free(y);
    if (y.len != rows * @as(usize, @intCast(n))) return error.BadOutputShape;
    var misses: usize = 0;
    for (0..rows) |r| {
        const t = if (tok) |m| m[r] else r;
        for (0..@intCast(n)) |j| {
            const d = dot(c.row(t), bank.at(ids[r], j));
            const bound = weightErr(f) * d.mag + std.math.pow(f64, 2, -8) * @abs(d.v);
            const g: f64 = y[r * @as(usize, @intCast(n)) + j];
            if (!(@abs(g - d.v) <= bound)) misses += 1;
        }
    }
    return misses;
}

fn shifted(ids: []const u32) [rows]u32 {
    var out: [rows]u32 = undefined;
    for (&out, ids) |*o, e| o.* = (e + 1) % @as(u32, @intCast(experts));
    return out;
}

fn late(map: []const u32) [rows]u32 {
    var out: [rows]u32 = undefined;
    for (&out, map) |*o, t| o.* = (t + 1) % @as(u32, @intCast(tokens));
    return out;
}

const total: usize = rows * @as(usize, @intCast(n));

/// The sorted gather and the row-mapped gather against float64, every format; the plants (experts shifted by one, the
/// row map one token late) fail.
pub fn testFloat64Gathers() !void {
    try requireNax();
    const s = mlx.gpuStream();
    for (formats, 0..) |f, fi| {
        const bank = try Bank.init(f, 0x64A0 + fi, s);
        defer bank.deinit();
        const c = try Call.init(0x64B0 + fi, s);
        defer c.deinit();
        // The sorted gather reads row r of x for row r: x is the first `rows` rows of the tokens' rows repeated.
        var xr = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(xr);
        try mlx.check(mlx.mlx_take_axis(&xr, c.x, c.map, 0, s));
        const plain = (try gather.sortedGather(xr, bank.w, bank.sc, bank.bi, c.ids, f.bits, f.group, f.mx, true, s)) orelse return error.KernelDeclinedTestShape;
        defer _ = mlx.mlx_array_free(plain);
        try std.testing.expectEqual(@as(usize, 0), try plainMisses(f, bank, &c, plain, &c.ids_h, &c.map_h, s));
        const wrong = shifted(&c.ids_h);
        const plant_e = try plainMisses(f, bank, &c, plain, &wrong, &c.map_h, s);
        if (plant_e * 2 < total) std.debug.print("[gather-f64] {s}: the shifted-expert plant missed only {d} of {d}\n", .{ f.name, plant_e, total });
        try std.testing.expect(plant_e * 2 >= total);

        const mapped = (try gather.sortedGatherMapped(c.x, c.map, bank.w, bank.sc, bank.bi, c.ids, f.bits, f.group, f.mx, true, s)) orelse return error.KernelDeclinedTestShape;
        defer _ = mlx.mlx_array_free(mapped);
        try std.testing.expectEqual(@as(usize, 0), try plainMisses(f, bank, &c, mapped, &c.ids_h, &c.map_h, s));
        const off = late(&c.map_h);
        const plant_m = try plainMisses(f, bank, &c, mapped, &c.ids_h, &off, s);
        if (plant_m * 2 < total) std.debug.print("[gather-f64] {s}: the late row-map plant missed only {d} of {d}\n", .{ f.name, plant_m, total });
        try std.testing.expect(plant_m * 2 >= total);
    }
}

fn silu(v: f64) f64 {
    return v / (1 + @exp(-v));
}

/// How many paired outputs ([rows, 1, n]) fall outside the propagated bound of silu(gs g) (us u), with `gs` / `us` the
/// experts' scales (null: 1).
fn pairedMisses(f: Format, gate: Bank, up: Bank, c: *const Call, got: mlx.mlx_array, gs: ?[]const f32, us: ?[]const f32, s: mlx.mlx_stream) !usize {
    const y = try readF32(got, s);
    defer gpa.free(y);
    if (y.len != total) return error.BadOutputShape;
    const r8 = std.math.pow(f64, 2, -8);
    var misses: usize = 0;
    for (0..rows) |r| {
        const e = c.ids_h[r];
        const x = c.row(c.map_h[r]);
        const sg: f64 = if (gs) |v| v[e] else 1;
        const su: f64 = if (us) |v| v[e] else 1;
        for (0..@intCast(n)) |j| {
            const dg = dot(x, gate.at(e, j));
            const du = dot(x, up.at(e, j));
            const g = sg * dg.v;
            const u = su * du.v;
            // Each product's bound, then the bf16 roundings of the product and of the scaled value.
            const eg = sg * (weightErr(f) * dg.mag + r8 * @abs(dg.v)) + 2 * r8 * @abs(g);
            const eu = su * (weightErr(f) * du.mag + r8 * @abs(du.v)) + 2 * r8 * @abs(u);
            const want = silu(g) * u;
            const bound = 1.1 * eg * (@abs(u) + eu) + @abs(silu(g)) * eu + 4 * r8 * @abs(want) + 1e-6;
            const v: f64 = y[r * @as(usize, @intCast(n)) + j];
            if (!(@abs(v - want) <= bound)) misses += 1;
        }
    }
    return misses;
}

/// The paired SwiGLU against float64 on every format, and on NVFP4 with per-expert gate and up scales; the plants
/// (experts shifted by one; the gate scale dropped) fail.
pub fn testFloat64Paired() !void {
    try requireNax();
    const s = mlx.gpuStream();
    const sigtab = try sdk.nax_host.sigmoidTable(s);
    for (formats, 0..) |f, fi| {
        const gate = try Bank.init(f, 0x64C0 + fi, s);
        defer gate.deinit();
        const up = try Bank.init(f, 0x64D0 + fi, s);
        defer up.deinit();
        const c = try Call.init(0x64E0 + fi, s);
        defer c.deinit();
        const got = (try gather.sortedGateUp(c.x, c.map, gate.w, gate.sc, gate.bi, up.w, up.sc, up.bi, c.ids, sigtab, 0, f.bits, f.group, f.mx, true, s)) orelse return error.KernelDeclinedTestShape;
        defer _ = mlx.mlx_array_free(got);
        try std.testing.expectEqual(@as(usize, 0), try pairedMisses(f, gate, up, &c, got, null, null, s));
        // The plant: the same output read as if each row's expert were the next one's.
        var wrong = c;
        wrong.ids_h = shifted(&c.ids_h);
        const plant = try pairedMisses(f, gate, up, &wrong, got, null, null, s);
        try std.testing.expect(plant * 2 >= total);
    }
    // NVFP4 with ModelOpt's per-expert scales, each in [2, 4) (bf16), on both products.
    const f = formats[3];
    const gate = try Bank.init(f, 0x64F0, s);
    defer gate.deinit();
    const up = try Bank.init(f, 0x64F1, s);
    defer up.deinit();
    const c = try Call.init(0x64F2, s);
    defer c.deinit();
    var esc: [2]mlx.mlx_array = undefined;
    var esc_h: [2][]f32 = undefined;
    for (&esc, &esc_h, [_]u64{ 0x64F3, 0x64F4 }) |*o, *h, seed| {
        var key = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(key);
        try mlx.check(mlx.mlx_random_key(&key, seed));
        const lo = mlx.mlx_array_new_float(2.0);
        defer _ = mlx.mlx_array_free(lo);
        const hi = mlx.mlx_array_new_float(4.0);
        defer _ = mlx.mlx_array_free(hi);
        o.* = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_random_uniform(o, lo, hi, &[_]c_int{experts}, 1, .bfloat16, key, s));
        try mlx.check(mlx.mlx_array_eval(o.*));
        h.* = try readF32(o.*, s);
    }
    defer for (esc, esc_h) |a, h| {
        _ = mlx.mlx_array_free(a);
        gpa.free(h);
    };
    const got = (try gather.sortedGateUpScaled(c.x, c.map, gate.w, gate.sc, gate.bi, up.w, up.sc, up.bi, c.ids, sigtab, 0, .{ .gate = esc[0], .up = esc[1] }, f.bits, f.group, f.mx, true, s)) orelse return error.KernelDeclinedTestShape;
    defer _ = mlx.mlx_array_free(got);
    try std.testing.expectEqual(@as(usize, 0), try pairedMisses(f, gate, up, &c, got, esc_h[0], esc_h[1], s));
    // The plant: the gate scale dropped from the reference.
    const plant = try pairedMisses(f, gate, up, &c, got, null, esc_h[1], s);
    if (plant * 2 < total) std.debug.print("[gather-f64] NVFP4 scaled: the dropped-gate-scale plant missed only {d} of {d}\n", .{ plant, total });
    try std.testing.expect(plant * 2 >= total);
}
