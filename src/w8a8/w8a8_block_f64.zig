//! The int8 GEMM formats of docs/int8-formats.md on the host, to the bit, and their float64 study. MLX-free (std only),
//! so `zig build test` runs `testFloat64` and any consumer can call `study` on its own operands.
//!
//! What it holds, in the standard's order:
//!   - the names: `Format` (`I8-H128-B128F/RF`), its code form (`i8_h128_b128f_rf`), `parse`, the validity rule and
//!     the L budget `budget(K)` = U(K);
//!   - the rotation H<h> (splitmix64 signs over all of K, radix-2 butterflies on bits 0 .. log2 h - 1, then one multiply
//!     by the f32 nearest 1/sqrt(h)), in f32;
//!   - the quantizers F, E and L, in f32 (`quantize`): the codes and scales a conforming quantizer must give bit for bit;
//!   - the folds R, B, B/R and L (`fold`): each output's f32 value before the output rounding T, in the reference
//!     order (B: acc = fma(float(C_g), xs[m, g] * ws[n, g], acc) for g = 0, 1, ...), or in a split-K kernel's order
//!     (each K slice folds its blocks from +0 in order, then the slices add in order);
//!   - the arm list (`armsFor`): the four standard families at b = 32, 64 and 128 with the rotation size = b, the L
//!     offset limits within U(K), and the reference arms. The race (llm-test-infra `races/inkling2.zig`) runs the same
//!     list, so speed and accuracy cover the same arms;
//!   - the study (`truth`, `study`, `rowStats`): an arm's output on host operands against their float64 product, with
//!     its error metrics and the planted controls that must fail.
//!
//! Layouts (also the kernels' layouts, src/kernels/gemm.metal MODE 2 and src/w8a8/w8a8_fold.metal): codes row-major
//! [rows, K]; a per-row scale [rows]; per-block scales, e8m0 codes and L offsets block-major [K / b, rows], so one
//! block's scales of a tile are contiguous.
//!
//! The float64 truth is the product of the unrotated, unquantized operands (the bf16 input and the exact weight). The
//! rotation is orthogonal, so every arm aims at the same truth.

const std = @import("std");

// ── names ──

/// The scale term's kind: one scale per row over all of K (`R`), one per row per K-block (`B`), or an f32 row scale
/// times a power-of-two offset per K-block (`L`).
pub const Scale = enum { row, block, two };

/// The scale type of `R` and `B`: f32 (`F`) or e8m0 by the OCP MX rule (`E`).
pub const Kind = enum { f, e };

/// One format name. `h` 0 is `R0` (no rotation).
pub const Format = struct {
    h: u32 = 0,
    scale: Scale,
    t: Kind = .f,
    /// The K-block of `B` and `L` (0 for `R`).
    b: u32 = 0,
    /// `B<b><t>/R<t>`: the weights take one scale per row.
    wrow: bool = false,
    /// `L`'s offset limits: activations 0 .. ux, weights 0 .. uw.
    ux: u32 = 0,
    uw: u32 = 0,
    /// Not a name: the study's `L` with no clamp (ux = uw = 20), folded exactly in int128; the pairs past int32 are
    /// counted. A kernel never takes it.
    unclamped: bool = false,

    /// The standard's family (1 row-scaled F, 2 block f32, 3 block e8m0, 4 two-level), 0 for any other valid name.
    pub fn family(f: Format) u8 {
        return switch (f.scale) {
            .row => if (f.t == .f) 1 else 0,
            .block => if (f.wrow) 0 else if (f.t == .f) 2 else 3,
            .two => if (f.unclamped) 0 else 4,
        };
    }

    fn limitX(f: Format) u32 {
        return if (f.unclamped) unclamped_u else f.ux;
    }
    fn limitW(f: Format) u32 {
        return if (f.unclamped) unclamped_u else f.uw;
    }

    /// The name, `I8-H128-B128F/RF`.
    pub fn name(f: Format, buf: []u8) []const u8 {
        return f.write(buf, false) catch "?";
    }

    /// The code form, `i8_h128_b128f_rf`.
    pub fn code(f: Format, buf: []u8) []const u8 {
        return f.write(buf, true) catch "?";
    }

    fn write(f: Format, buf: []u8, lower: bool) ![]const u8 {
        var w: std.Io.Writer = .fixed(buf);
        const sep: u8 = if (lower) '_' else '-';
        try w.writeAll(if (lower) "i8" else "I8");
        try w.writeByte(sep);
        if (f.h == 0) try w.writeAll(if (lower) "r0" else "R0") else try w.print("{s}{d}", .{ if (lower) "h" else "H", f.h });
        try w.writeByte(sep);
        const tc: []const u8 = switch (f.t) {
            .f => if (lower) "f" else "F",
            .e => if (lower) "e" else "E",
        };
        switch (f.scale) {
            .row => try w.print("{s}{s}", .{ if (lower) "r" else "R", tc }),
            .block => {
                try w.print("{s}{d}{s}", .{ if (lower) "b" else "B", f.b, tc });
                if (f.wrow) try w.print("{s}{s}{s}", .{ if (lower) "_" else "/", if (lower) "r" else "R", tc });
            },
            .two => if (f.unclamped)
                try w.print("{s}{d}{s}", .{ if (lower) "l" else "L", f.b, if (lower) "_unclamped" else " unclamped" })
            else
                try w.print("{s}{d}{s}{d}{s}{d}", .{ if (lower) "l" else "L", f.b, if (lower) "x" else "X", f.ux, if (lower) "w" else "W", f.uw }),
        }
        return w.buffered();
    }

    /// Why the name is not valid at reduction depth `k`, or null. The standard's rules: a fold row exists for the
    /// scale terms, h and b are powers of two that divide K, and `L` keeps ux + uw within U(K).
    pub fn invalid(f: Format, k: usize) ?[]const u8 {
        if (k == 0) return "K must be at least 1";
        if (f.h != 0 and (!std.math.isPowerOfTwo(f.h) or f.h < 2 or k % f.h != 0)) return "the rotation size must be a power of two that divides K";
        switch (f.scale) {
            .row => if (f.wrow or f.b != 0) return "R takes no block",
            .block, .two => {
                if (f.b < 2 or !std.math.isPowerOfTwo(f.b) or k % f.b != 0) return "the K-block must be a power of two that divides K";
                if (f.scale == .two and f.t != .f) return "L's row scale is f32";
                if (f.scale == .two and f.wrow) return "L is one term on both sides (a per-row weight is uw = 0)";
            },
        }
        if (f.scale == .two and !f.unclamped) {
            const u = budget(k) orelse return "L needs U(K) >= 0";
            if (f.ux + f.uw > u) return "ux + uw must be at most U(K)";
        }
        return null;
    }
};

/// The study's offset limit for an unclamped `L` (its sums are folded in int128).
pub const unclamped_u: u32 = 20;

/// U(K): the largest U with K * 127^2 * 2^U < 2^31, or null when none (K > 133,144).
pub fn budget(k: usize) ?u32 {
    var u: u32 = 0;
    const lim: u64 = 1 << 31;
    if (@as(u64, k) * 127 * 127 >= lim) return null;
    while (u < 31 and (@as(u64, k) * 127 * 127) << @intCast(u + 1) < lim) u += 1;
    return u;
}

/// A name in code form (`i8_h128_b128f_rf`, `i8_h64_l64x3w2`), or null.
pub fn parse(text: []const u8) ?Format {
    var it = std.mem.splitScalar(u8, text, '_');
    if (!std.mem.eql(u8, it.next() orelse return null, "i8")) return null;
    const rot = it.next() orelse return null;
    var f: Format = .{ .scale = .row };
    if (std.mem.eql(u8, rot, "r0")) {
        f.h = 0;
    } else {
        if (rot.len < 2 or rot[0] != 'h') return null;
        f.h = std.fmt.parseInt(u32, rot[1..], 10) catch return null;
    }
    const sc = it.next() orelse return null;
    if (sc.len < 2) return null;
    switch (sc[0]) {
        'r' => {
            if (sc.len != 2) return null;
            f.t = kindOf(sc[1]) orelse return null;
        },
        'b' => {
            f.scale = .block;
            f.t = kindOf(sc[sc.len - 1]) orelse return null;
            f.b = std.fmt.parseInt(u32, sc[1 .. sc.len - 1], 10) catch return null;
            if (it.next()) |wr| {
                if (wr.len != 2 or wr[0] != 'r' or kindOf(wr[1]) != f.t) return null;
                f.wrow = true;
            }
        },
        'l' => {
            f.scale = .two;
            const xi = std.mem.findScalar(u8, sc, 'x') orelse return null;
            const wi = std.mem.findScalar(u8, sc, 'w') orelse return null;
            if (wi < xi) return null;
            f.b = std.fmt.parseInt(u32, sc[1..xi], 10) catch return null;
            f.ux = std.fmt.parseInt(u32, sc[xi + 1 .. wi], 10) catch return null;
            f.uw = std.fmt.parseInt(u32, sc[wi + 1 ..], 10) catch return null;
        },
        else => return null,
    }
    if (it.next() != null) return null;
    return f;
}

fn kindOf(c: u8) ?Kind {
    return switch (c) {
        'f' => .f,
        'e' => .e,
        else => null,
    };
}

/// The arms of the benchmark at reduction depth `k` (speed: the race; accuracy: `study`), into `buf`; the names
/// invalid at `k` are left out (H256 at K 1,152). In order:
///   family 1 `I8-H256-RF`; family 2 `I8-H<b>-B<b>F` and family 3 `I8-H<b>-B<b>E` at b 32, 64, 128; family 4 at b 32,
///   64, 128, each with the split of U(K) (ux, uw) = (U - 2, 2) for U >= 5, (3, 1) at U = 4, and the per-row weight
///   (U, 0); then the references: `I8-H128-B128F/RF`, `I8-H256-B128F` (a rotation wider than the block), Inkling's
///   served unrotated `I8-R0-B128F` and `I8-R0-B64F`, OCP MXINT8 `I8-R0-B32E`.
/// With `unclamped`, each family-4 block also gets its unclamped study arm (int128; not a kernel arm).
pub fn armsFor(k: usize, unclamped: bool, buf: []Format) []Format {
    var n: usize = 0;
    const add = struct {
        fn one(b: []Format, i: *usize, f: Format, kk: usize) void {
            if (f.invalid(kk) != null or i.* == b.len) return;
            b[i.*] = f;
            i.* += 1;
        }
    }.one;
    add(buf, &n, .{ .h = 256, .scale = .row }, k);
    for ([_]Kind{ .f, .e }) |t| for ([_]u32{ 32, 64, 128 }) |b| add(buf, &n, .{ .h = b, .scale = .block, .t = t, .b = b }, k);
    if (budget(k)) |u| for ([_]u32{ 32, 64, 128 }) |b| {
        const ux: u32 = if (u >= 5) u - 2 else if (u == 4) 3 else u;
        add(buf, &n, .{ .h = b, .scale = .two, .b = b, .ux = ux, .uw = u - ux }, k);
        add(buf, &n, .{ .h = b, .scale = .two, .b = b, .ux = u, .uw = 0 }, k);
        if (unclamped) add(buf, &n, .{ .h = b, .scale = .two, .b = b, .unclamped = true }, k);
    };
    add(buf, &n, .{ .h = 128, .scale = .block, .b = 128, .wrow = true }, k);
    add(buf, &n, .{ .h = 256, .scale = .block, .b = 128 }, k);
    add(buf, &n, .{ .h = 0, .scale = .block, .b = 128 }, k);
    add(buf, &n, .{ .h = 0, .scale = .block, .b = 64 }, k);
    add(buf, &n, .{ .h = 0, .scale = .block, .t = .e, .b = 32 }, k);
    return buf[0..n];
}

// ── arithmetic ──

/// The scale floor 1e-20 (f32 0x1E3CE508).
pub const scale_floor: f32 = @bitCast(@as(u32, 0x1E3CE508));
const min_normal: f32 = @bitCast(@as(u32, 0x00800000));

/// Round half to even (rint), exact for every f64.
pub fn rint(x: f64) f64 {
    const r = @round(x);
    if (@abs(x - @trunc(x)) == 0.5 and @mod(r, 2.0) != 0) return r - std.math.copysign(@as(f64, 1), x);
    return r;
}

/// `v` flushed to zero when its magnitude is below 2^-126 (the standard's rule for the scale product, and for
/// float(C) * xs in the R and L rows).
pub fn ftz(v: f32) f32 {
    return if (@abs(v) < min_normal) 0.0 * v else v;
}

fn clamp127(v: f64) i8 {
    return @intFromFloat(@max(-127.0, @min(127.0, v)));
}

pub fn splitmix64(k: u64) u64 {
    var z = k +% 0x9E3779B97F4A7C15;
    z = (z ^ (z >> 30)) *% 0xBF58476D1CE4E5B9;
    z = (z ^ (z >> 27)) *% 0x94D049BB133111EB;
    return z ^ (z >> 31);
}

/// σ[k]: +1 when splitmix64(k) is even, -1 when odd.
pub fn sign(k: usize) f32 {
    return if (splitmix64(k) & 1 == 0) 1 else -1;
}

/// The f32 nearest 1/sqrt(h), h a power of two (0x3E3504F3, 0x3E000000, 0x3DB504F3, 0x3D800000 at 32 .. 256).
pub fn invSqrt(h: u32) f32 {
    const l: i32 = @intCast(std.math.log2_int(u32, h));
    if (@mod(l, 2) == 0) return std.math.ldexp(@as(f32, 1), -@divExact(l, 2));
    const rs2: f32 = @bitCast(@as(u32, 0x3F3504F3)); // the f32 nearest 1/sqrt(2)
    return std.math.ldexp(rs2, -@divExact(l - 1, 2));
}

/// H<h> on one row of K values, in place, in f32 (the standard's three steps). h divides row.len.
pub fn rotateRow(row: []f32, h: u32) void {
    for (row, 0..) |*v, k| v.* *= sign(k);
    const hh: usize = h;
    var base: usize = 0;
    while (base < row.len) : (base += hh) {
        const blk = row[base..][0..hh];
        var bit: usize = 1;
        while (bit < hh) : (bit <<= 1) {
            for (0..hh) |i| {
                if (i & bit != 0) continue;
                const p = blk[i];
                const r = blk[i + bit];
                blk[i] = p + r;
                blk[i + bit] = p - r;
            }
        }
    }
    const c = invSqrt(h);
    for (row) |*v| v.* *= c;
}

fn amax(v: []const f32) f32 {
    var a: f32 = 0;
    for (v) |x| a = @max(a, @abs(x));
    return a;
}

/// `F` on one group: q = clamp(rint(v * (1 / s))), s = max(a / 127, 1e-20); returns s.
pub fn quantGroupF(v: []const f32, q: []i8) f32 {
    const s = @max(amax(v) / 127.0, scale_floor);
    const inv: f32 = 1.0 / s;
    for (v, q) |x, *o| o.* = clamp127(rint(x * inv));
    return s;
}

/// `E` on one group (OCP MXINT8, symmetric): subnormals flushed, e = floor(log2 a) (-127 for a = 0),
/// q = clamp(rint(ldexp(v, 6 - e))); returns the code c = e + 127.
pub fn quantGroupE(v: []const f32, q: []i8) u8 {
    var a: f32 = 0;
    for (v) |x| {
        if (@abs(x) >= min_normal) a = @max(a, @abs(x));
    }
    const e: i32 = if (a == 0) -127 else @as(i32, @intCast((@as(u32, @bitCast(a)) >> 23) & 0xFF)) - 127;
    for (v, q) |x, *o| {
        const xf: f64 = if (@abs(x) < min_normal) 0 else x;
        o.* = clamp127(rint(std.math.ldexp(xf, 6 - e)));
    }
    return @intCast(e + 127);
}

/// The fold's value of an e8m0 code: 2^(c - 133), flushed to zero below 2^-126 (c < 7).
pub fn eValue(c: u8) f32 {
    if (c < 7) return 0;
    return @bitCast(@as(u32, c - 6) << 23);
}

// ── quantized operands ──

/// Which operand a quantizer serves: the activations x [M, K] or the weights w [N, K] (rows = output columns).
pub const Side = enum { x, w };

/// One quantized operand, in the kernels' layouts (file comment).
pub const Quant = struct {
    rows: usize,
    k: usize,
    /// K / b for B and L; 1 for R.
    nb: usize,
    /// The block of the scales (K for R and for a per-row weight).
    b: usize,
    q: []i8,
    /// The fold's scale values: R and per-row: [rows]; B: block-major [nb, rows] (E: each code's value); L: the stored
    /// row scale s_row * 2^-u, [rows].
    s: []f32,
    /// E: the codes, the layout of `s`; empty otherwise.
    c: []u8,
    /// L: the offsets o_g, block-major [nb, rows]; empty otherwise.
    o: []u8,
    /// L: rows with a nonzero block whose wanted offset passes the limit (the clamp touched them).
    clamped: usize = 0,
    /// L: rows by the spread of their wanted offsets over the nonzero blocks (max - min, unclamped, at most 32).
    spread: [33]u32 = @splat(0),

    pub fn deinit(qd: *Quant, a: std.mem.Allocator) void {
        a.free(qd.q);
        a.free(qd.s);
        a.free(qd.c);
        a.free(qd.o);
    }

    /// The fold's scale of row r at block g (R and per-row: the row's).
    pub fn scaleAt(qd: *const Quant, r: usize, g: usize) f32 {
        return if (qd.s.len == qd.rows) qd.s[r] else qd.s[g * qd.rows + r];
    }

    pub fn offsetAt(qd: *const Quant, r: usize, g: usize) u32 {
        return qd.o[g * qd.rows + r];
    }

    pub fn alloc(a: std.mem.Allocator, rows: usize, k: usize, b: usize, per_block_scale: bool, codes: bool, offsets: bool) !Quant {
        const nb = k / b;
        const q = try a.alloc(i8, rows * k);
        errdefer a.free(q);
        const s = try a.alloc(f32, if (per_block_scale) nb * rows else rows);
        errdefer a.free(s);
        const c = try a.alloc(u8, if (codes) s.len else 0);
        errdefer a.free(c);
        const o = try a.alloc(u8, if (offsets) nb * rows else 0);
        return .{ .rows = rows, .k = k, .nb = nb, .b = b, .q = q, .s = s, .c = c, .o = o };
    }
};

/// The side's quantizer of format `f` over `vals` ([rows, k], unrotated), with the rotation when `rotate` (the plant
/// "rotation on the activations only" passes false for w). The scale, codes and offsets follow the standard to the bit.
pub fn quantize(a: std.mem.Allocator, f: Format, side: Side, vals: []const f32, rows: usize, k: usize, rotate: bool) !Quant {
    const per_row = f.scale == .row or (f.scale == .block and f.wrow and side == .w);
    const b: usize = if (per_row) k else f.b;
    var qd = try Quant.alloc(a, rows, k, b, f.scale == .block and !per_row, f.t == .e, f.scale == .two);
    errdefer qd.deinit(a);
    const row = try a.alloc(f32, k);
    defer a.free(row);
    const u: u32 = if (side == .x) f.limitX() else f.limitW();
    for (0..rows) |r| {
        @memcpy(row, vals[r * k ..][0..k]);
        if (rotate and f.h != 0) rotateRow(row, f.h);
        const qr = qd.q[r * k ..][0..k];
        switch (f.scale) {
            .row, .block => for (0..qd.nb) |g| {
                const at = if (qd.s.len == rows) r else g * rows + r;
                const v = row[g * b ..][0..b];
                const qg = qr[g * b ..][0..b];
                if (f.t == .e) {
                    qd.c[at] = quantGroupE(v, qg);
                    qd.s[at] = eValue(qd.c[at]);
                } else qd.s[at] = quantGroupF(v, qg);
            },
            .two => {
                const ar = amax(row);
                const s_row = @max(ar / 127.0, scale_floor);
                const inv: f32 = 1.0 / s_row;
                var lo: u32 = 255;
                var hi: u32 = 0;
                var touched = false;
                for (0..qd.nb) |g| {
                    const v = row[g * b ..][0..b];
                    const ag = amax(v);
                    var e: u32 = u;
                    if (ag != 0) {
                        // the largest e in 0 .. u with ag * 2^e <= a_row (exact in f64); and the unclamped one
                        var want: u32 = 0;
                        while (want < 32 and @as(f64, ag) * std.math.ldexp(@as(f64, 1), @intCast(want + 1)) <= ar) want += 1;
                        e = @min(want, u);
                        if (want > u) touched = true;
                        lo = @min(lo, want);
                        hi = @max(hi, want);
                    }
                    const sc = std.math.ldexp(@as(f32, 1), @intCast(e));
                    for (v, qr[g * b ..][0..b]) |x, *o| o.* = clamp127(rint((x * inv) * sc));
                    qd.o[g * rows + r] = @intCast(u - e);
                }
                qd.s[r] = s_row * std.math.ldexp(@as(f32, 1), -@as(i32, @intCast(u)));
                if (touched) qd.clamped += 1;
                if (hi >= lo) qd.spread[hi - lo] += 1;
            },
        }
    }
    return qd;
}

// ── the folds ──

/// The output type T.
pub const Out = enum { bf16, f16, f32 };

/// `v` rounded to T (nearest even), as f32.
pub fn roundOut(o: Out, v: f32) f32 {
    return switch (o) {
        .f32 => v,
        .f16 => @floatCast(@as(f16, @floatCast(v))),
        .bf16 => blk: {
            const u: u32 = @bitCast(v);
            if (std.math.isNan(v)) break :blk v;
            const r: u32 = ((u +% 0x7FFF +% ((u >> 16) & 1)) >> 16) << 16;
            break :blk @as(f32, @bitCast(r));
        },
    };
}

/// The planted controls (each must fail).
pub const Plant = enum {
    none,
    /// the input rows one late (row r holds row r + 1)
    shift_rows,
    /// B: block g folded at block g + 1's scales (both sides)
    next_block_scale,
    /// L: the shifts left out
    no_shift,
    /// the rotation on the activations only
    rot_x_only,
};

/// One output before T: its f32 value, and (L, R) whether an int32 sum would pass 2^31 on the way.
pub const Pair = struct { y: f32, overflow: bool = false };

/// The exact int32 sum of `n` code products of row i of `x` and row j of `w` from column `k0`.
pub fn dotCodes(x: *const Quant, i: usize, w: *const Quant, j: usize, k0: usize, n: usize) i32 {
    const xa = x.q[i * x.k + k0 ..][0..n];
    const wa = w.q[j * w.k + k0 ..][0..n];
    const V = 16;
    var acc: @Vector(V, i32) = @splat(0);
    var c: usize = 0;
    while (c + V <= n) : (c += V) {
        const xv: @Vector(V, i32) = @intCast(@as(@Vector(V, i8), xa[c..][0..V].*));
        const wv: @Vector(V, i32) = @intCast(@as(@Vector(V, i8), wa[c..][0..V].*));
        acc += xv * wv;
    }
    var s: i32 = @reduce(.Add, acc);
    while (c < n) : (c += 1) s += @as(i32, xa[c]) * wa[c];
    return s;
}

/// Output (i, j) of format `f` over the quantized x row i and w row j, before T. `slices` is the K split of the kernel
/// whose order it gives (1: the reference order; B only: each slice folds its blocks from +0, then the slices add in
/// order; R and L sums are exact, so their value does not depend on it).
pub fn fold(f: Format, x: *const Quant, i: usize, w: *const Quant, j: usize, plant: Plant, slices: usize) Pair {
    const k = x.k;
    switch (f.scale) {
        .row => {
            const c = dotCodes(x, i, w, j, 0, k);
            return .{ .y = ftz(@as(f32, @floatFromInt(c)) * x.s[i]) * w.s[j] };
        },
        .block => {
            const nb = x.nb;
            const b = x.b;
            const per = nb / slices;
            var total: f32 = 0;
            for (0..slices) |sl| {
                var acc: f32 = 0;
                for (sl * per..(sl + 1) * per) |g| {
                    const gs = if (plant == .next_block_scale) (g + 1) % nb else g;
                    const c: f32 = @floatFromInt(dotCodes(x, i, w, j, g * b, b));
                    const p = if (f.wrow) x.s[gs * x.rows + i] else ftz(x.s[gs * x.rows + i] * w.s[gs * w.rows + j]);
                    acc = @mulAdd(f32, c, p, acc);
                }
                total = if (sl == 0) acc else total + acc;
            }
            return .{ .y = if (f.wrow) total * w.s[j] else total };
        },
        .two => {
            const b = x.b;
            var acc: i128 = 0;
            var over = false;
            for (0..x.nb) |g| {
                const c: i128 = dotCodes(x, i, w, j, g * b, b);
                const sh: u7 = if (plant == .no_shift) 0 else @intCast(x.offsetAt(i, g) + w.offsetAt(j, g));
                acc += c * (@as(i128, 1) << sh);
                if (@abs(acc) >= (1 << 31)) over = true;
            }
            const fa: f32 = @floatFromInt(acc);
            return .{ .y = ftz(fa * x.s[i]) * w.s[j], .overflow = over };
        },
    }
}

// ── the study ──

/// Host operands of one projection: x [m, k] (the input's values), w [n, k] (the exact weight's values), and the
/// sampled rows of each (`rows` of x, `cols` of w: the output columns).
pub const Operands = struct {
    x: []const f32,
    m: usize,
    w: []const f32,
    n: usize,
    k: usize,
    rows: []const usize,
    cols: []const usize,
};

/// One study arm.
pub const Arm = struct { fmt: Format, plant: Plant = .none, out: Out = .bf16 };

/// An arm's errors against the float64 truth over the sampled outputs.
pub const Result = struct {
    /// relative l2: sqrt(sum (y - t)^2 / sum t^2)
    l2: f64 = 0,
    /// the largest |y - t| over the largest |t|
    max: f64 = 0,
    /// the mean of the worst 1% of sampled rows' relative l2 (at least one row), and the worst row's
    worst1: f64 = 0,
    worst_row: f64 = 0,
    /// the relative l2 of the first four sampled rows (NaN past the sample)
    first: [4]f64 = @splat(std.math.nan(f64)),
    /// L: sampled pairs whose int32 sum would pass 2^31 (the clamped arms must have none)
    overflow: usize = 0,
    pairs: usize = 0,
    /// L: the rows (x) and columns (w) the clamp touched, and their wanted-offset spreads
    clamped_x: usize = 0,
    clamped_w: usize = 0,
    spread_x: [33]u32 = @splat(0),
    spread_w: [33]u32 = @splat(0),
    /// the share of the sampled weights' nonzero (unrotated) values below a / 256 of their K-block (R: of their row),
    /// the values an unrotated int8 group would round to zero
    w_small: f64 = 0,
};

/// The float64 truth [rows.len, cols.len] of `ops` (the caller frees it).
pub fn truth(a: std.mem.Allocator, ops: Operands) ![]f64 {
    const t = try a.alloc(f64, ops.rows.len * ops.cols.len);
    const Ctx = struct {
        o: Operands,
        t: []f64,
        fn run(c: *const @This(), lo: usize, hi: usize) void {
            for (lo..hi) |ri| {
                const xr = c.o.x[c.o.rows[ri] * c.o.k ..][0..c.o.k];
                for (c.o.cols, 0..) |cj, ci| {
                    const wr = c.o.w[cj * c.o.k ..][0..c.o.k];
                    var acc: f64 = 0;
                    for (xr, wr) |p, q| acc += @as(f64, p) * q;
                    c.t[ri * c.o.cols.len + ci] = acc;
                }
            }
        }
    };
    const ctx: Ctx = .{ .o = ops, .t = t };
    parallelFor(ops.rows.len, &ctx, Ctx.run);
    return t;
}

/// Arm `arm` on `ops` against `t` (from `truth`): quantizes the sampled rows of each side (rotated per the name),
/// folds every sampled output in the reference order, rounds to T, and measures.
pub fn study(a: std.mem.Allocator, ops: Operands, t: []const f64, arm: Arm) !Result {
    const f = arm.fmt;
    if (f.invalid(ops.k)) |why| {
        std.debug.print("w8a8_block_f64 study: {s}: {s}\n", .{ f.name(&name_buf), why });
        return error.InvalidFormat;
    }
    const k = ops.k;
    const xs = try a.alloc(f32, ops.rows.len * k);
    defer a.free(xs);
    for (ops.rows, 0..) |r, ri| {
        const src = if (arm.plant == .shift_rows) (r + 1) % ops.m else r;
        @memcpy(xs[ri * k ..][0..k], ops.x[src * k ..][0..k]);
    }
    const ws = try a.alloc(f32, ops.cols.len * k);
    defer a.free(ws);
    for (ops.cols, 0..) |c, ci| @memcpy(ws[ci * k ..][0..k], ops.w[c * k ..][0..k]);
    var xq = try quantize(a, f, .x, xs, ops.rows.len, k, true);
    defer xq.deinit(a);
    var wq = try quantize(a, f, .w, ws, ops.cols.len, k, arm.plant != .rot_x_only);
    defer wq.deinit(a);
    const y = try a.alloc(f32, ops.rows.len * ops.cols.len);
    defer a.free(y);
    const over = try a.alloc(bool, y.len);
    defer a.free(over);
    const Ctx = struct {
        f: Format,
        arm: Arm,
        xq: *const Quant,
        wq: *const Quant,
        y: []f32,
        over: []bool,
        nc: usize,
        fn run(c: *const @This(), lo: usize, hi: usize) void {
            for (lo..hi) |ri| for (0..c.nc) |ci| {
                const p = fold(c.f, c.xq, ri, c.wq, ci, c.arm.plant, 1);
                c.y[ri * c.nc + ci] = roundOut(c.arm.out, p.y);
                c.over[ri * c.nc + ci] = p.overflow;
            };
        }
    };
    const ctx: Ctx = .{ .f = f, .arm = arm, .xq = &xq, .wq = &wq, .y = y, .over = over, .nc = ops.cols.len };
    parallelFor(ops.rows.len, &ctx, Ctx.run);
    var res: Result = .{ .pairs = y.len, .clamped_x = xq.clamped, .clamped_w = wq.clamped, .spread_x = xq.spread, .spread_w = wq.spread };
    for (over) |o| res.overflow += @intFromBool(o);
    var se: f64 = 0;
    var st: f64 = 0;
    var md: f64 = 0;
    var mt: f64 = 0;
    const per_row = try a.alloc(f64, ops.rows.len);
    defer a.free(per_row);
    for (0..ops.rows.len) |ri| {
        var re: f64 = 0;
        var rt: f64 = 0;
        for (0..ops.cols.len) |ci| {
            const idx = ri * ops.cols.len + ci;
            const d = @as(f64, y[idx]) - t[idx];
            re += d * d;
            rt += t[idx] * t[idx];
            md = @max(md, @abs(d));
            mt = @max(mt, @abs(t[idx]));
        }
        se += re;
        st += rt;
        per_row[ri] = if (rt > 0) @sqrt(re / rt) else @sqrt(re);
        if (ri < 4) res.first[ri] = per_row[ri];
    }
    res.l2 = if (st > 0) @sqrt(se / st) else @sqrt(se);
    res.max = if (mt > 0) md / mt else md;
    std.mem.sort(f64, per_row, {}, std.sort.desc(f64));
    const worst = @max(per_row.len / 100, 1);
    var sw: f64 = 0;
    for (per_row[0..worst]) |v| sw += v;
    res.worst1 = sw / @as(f64, @floatFromInt(worst));
    res.worst_row = per_row[0];
    res.w_small = smallShare(ws, ops.cols.len, k, if (f.scale == .row or (f.wrow)) k else f.b);
    return res;
}

var name_buf: [64]u8 = undefined;

fn smallShare(w: []const f32, rows: usize, k: usize, b: usize) f64 {
    var small: usize = 0;
    var nz: usize = 0;
    for (0..rows) |r| {
        var g: usize = 0;
        while (g < k) : (g += b) {
            const v = w[r * k + g ..][0..b];
            const lim = amax(v) / 256.0;
            for (v) |x| {
                if (x == 0) continue;
                nz += 1;
                if (@abs(x) < lim) small += 1;
            }
        }
    }
    return if (nz == 0) 0 else @as(f64, @floatFromInt(small)) / @as(f64, @floatFromInt(nz));
}

/// The median, 99th percentile and largest value of one per-row statistic.
pub const Summary = struct { med: f64, p99: f64, max: f64 };

/// Per-row statistics of an operand after rotation H<h> (0: none): the crest c (the row's largest absolute value
/// over its rms) and κ at blocks of 128 and 256 (the largest block rms over the row rms; NaN where the block does not
/// divide K).
pub const Stats = struct { crest: Summary, kappa128: Summary, kappa256: Summary };

pub fn rowStats(a: std.mem.Allocator, vals: []const f32, rows: usize, k: usize, h: u32) !Stats {
    const row = try a.alloc(f32, k);
    defer a.free(row);
    const cr = try a.alloc(f64, rows);
    defer a.free(cr);
    const k1 = try a.alloc(f64, rows);
    defer a.free(k1);
    const k2 = try a.alloc(f64, rows);
    defer a.free(k2);
    for (0..rows) |r| {
        @memcpy(row, vals[r * k ..][0..k]);
        if (h != 0) rotateRow(row, h);
        const rms = rmsOf(row);
        cr[r] = if (rms > 0) @as(f64, amax(row)) / rms else 0;
        k1[r] = kappa(row, 128, rms);
        k2[r] = kappa(row, 256, rms);
    }
    return .{ .crest = summarize(cr), .kappa128 = summarize(k1), .kappa256 = summarize(k2) };
}

fn rmsOf(v: []const f32) f64 {
    var s: f64 = 0;
    for (v) |x| s += @as(f64, x) * x;
    return @sqrt(s / @as(f64, @floatFromInt(v.len)));
}

fn kappa(row: []const f32, b: usize, rms: f64) f64 {
    if (row.len % b != 0) return std.math.nan(f64);
    var best: f64 = 0;
    var g: usize = 0;
    while (g < row.len) : (g += b) best = @max(best, rmsOf(row[g..][0..b]));
    return if (rms > 0) best / rms else 0;
}

fn summarize(v: []f64) Summary {
    std.mem.sort(f64, v, {}, std.sort.asc(f64));
    if (v.len == 0) return .{ .med = 0, .p99 = 0, .max = 0 };
    return .{ .med = v[v.len / 2], .p99 = v[@min(v.len - 1, (v.len * 99) / 100)], .max = v[v.len - 1] };
}

/// Runs `body(ctx, lo, hi)` over [0, n) on up to 32 threads (in the calling thread when a spawn fails).
fn parallelFor(n: usize, ctx: anytype, comptime body: anytype) void {
    const cpus = std.Thread.getCpuCount() catch 1;
    const nt: usize = @min(@max(cpus, 1), 32, @max(n, 1));
    if (nt <= 1) return body(ctx, 0, n);
    var threads: [32]?std.Thread = @splat(null);
    const per = (n + nt - 1) / nt;
    for (0..nt) |ti| {
        const lo = ti * per;
        const hi = @min(n, lo + per);
        if (lo >= hi) break;
        threads[ti] = std.Thread.spawn(.{}, body, .{ ctx, lo, hi }) catch blk: {
            body(ctx, lo, hi);
            break :blk null;
        };
    }
    for (threads) |th| if (th) |x| x.join();
}

// ── random codes for the kernel tests ──

/// A quantized operand of random codes for format `f` (no quantizer): codes -127 .. 127; F scales in
/// [0.5, 1.5) / 128; E codes 120 .. 130; L row scales in [0.5, 1.5) / 128 with offsets 0 .. the side's limit (so any
/// pair stays within the L budget when ux + uw <= U(K)). The kernels' tests check each fold mode against `fold` on it.
pub fn randomQuant(a: std.mem.Allocator, f: Format, side: Side, rows: usize, k: usize, seed: u64) !Quant {
    const per_row = f.scale == .row or (f.scale == .block and f.wrow and side == .w);
    const b: usize = if (per_row) k else f.b;
    var qd = try Quant.alloc(a, rows, k, b, f.scale == .block and !per_row, f.t == .e, f.scale == .two);
    errdefer qd.deinit(a);
    var prng = std.Random.DefaultPrng.init(seed);
    const r = prng.random();
    for (qd.q) |*v| v.* = r.intRangeAtMost(i8, -127, 127);
    for (qd.s, 0..) |*v, idx| {
        if (f.t == .e) {
            qd.c[idx] = r.intRangeAtMost(u8, 120, 130);
            v.* = eValue(qd.c[idx]);
        } else v.* = (0.5 + r.float(f32)) / 128.0;
    }
    const u: u32 = if (side == .x) f.limitX() else f.limitW();
    for (qd.o) |*v| v.* = r.intRangeAtMost(u8, 0, @intCast(u));
    return qd;
}

// ── the synthetic test ──

const ta = std.testing.allocator;

fn gaussRows(a: std.mem.Allocator, rows: usize, k: usize, seed: u64, kappa_hi: f32) ![]f32 {
    const v = try a.alloc(f32, rows * k);
    var prng = std.Random.DefaultPrng.init(seed);
    const r = prng.random();
    for (0..rows) |i| for (0..k) |c| {
        // with kappa_hi > 1: one 256-value region of each row (its place varies by row) carries kappa_hi times the rms
        const hot = kappa_hi > 1 and (c / 256) == (i % (k / 256));
        v[i * k + c] = r.floatNorm(f32) * (if (hot) kappa_hi else 1);
    };
    return v;
}

/// The per-operand relative rms error of format f's quantizer on `vals`, and the uniform-rounding model's prediction
/// from each group's own step (sum over groups of b s^2 / 12, over sum v^2).
const OpErr = struct { meas: f64, model: f64, worst_bound: f64 };

fn opErr(f: Format, side: Side, vals: []const f32, rows: usize, k: usize) !OpErr {
    var qd = try quantize(ta, f, side, vals, rows, k, true);
    defer qd.deinit(ta);
    const row = try ta.alloc(f32, k);
    defer ta.free(row);
    var e2: f64 = 0;
    var v2: f64 = 0;
    var m2: f64 = 0;
    var worst: f64 = 0; // the largest |dequant - v| over half a step
    for (0..rows) |r| {
        @memcpy(row, vals[r * k ..][0..k]);
        if (f.h != 0) rotateRow(row, f.h);
        for (0..k) |c| {
            const g = c / qd.b;
            const step: f64 = switch (f.scale) {
                .row, .block => qd.scaleAt(r, g),
                .two => @as(f64, qd.s[r]) * std.math.ldexp(@as(f64, 1), @intCast(qd.offsetAt(r, g))),
            };
            const d = @as(f64, @floatFromInt(qd.q[r * k + c])) * step - row[c];
            e2 += d * d;
            v2 += @as(f64, row[c]) * row[c];
            m2 += step * step / 12.0;
            if (step > 0) worst = @max(worst, @abs(d) / (step / 2));
        }
    }
    return .{ .meas = @sqrt(e2 / v2), .model = @sqrt(m2 / v2), .worst_bound = worst };
}

fn caseNames() !void {
    var b1: [64]u8 = undefined;
    var b2: [64]u8 = undefined;
    const split: Format = .{ .h = 128, .scale = .block, .b = 128, .wrow = true };
    try std.testing.expectEqualStrings("I8-H128-B128F/RF", split.name(&b1));
    try std.testing.expectEqualStrings("i8_h128_b128f_rf", split.code(&b2));
    const l: Format = .{ .h = 128, .scale = .two, .b = 128, .ux = 3, .uw = 2 };
    try std.testing.expectEqualStrings("I8-H128-L128X3W2", l.name(&b1));
    try std.testing.expectEqualStrings("i8_h128_l128x3w2", l.code(&b2));
    try std.testing.expectEqualStrings("I8-H256-RF", (Format{ .h = 256, .scale = .row }).name(&b1));
    try std.testing.expectEqualStrings("I8-R0-B32E", (Format{ .scale = .block, .t = .e, .b = 32 }).name(&b1));
    // every arm at Inkling's and DeepSeek's K round-trips through its code form and is valid
    var ab: [32]Format = undefined;
    for ([_]usize{ 1152, 2304, 3072, 1280, 5120, 8192 }) |k| {
        for (armsFor(k, false, &ab)) |f| {
            try std.testing.expect(f.invalid(k) == null);
            const back = parse(f.code(&b2)) orelse return error.TestParse;
            try std.testing.expect(std.meta.eql(back, f));
        }
    }
    // H256 does not divide 1,152 (Inkling's down): its arms are left out
    for (armsFor(1152, false, &ab)) |f| try std.testing.expect(f.h != 256);
    try std.testing.expectEqual(@as(usize, 18), armsFor(2304, false, &ab).len);
    try std.testing.expect((Format{ .h = 128, .scale = .two, .b = 128, .ux = 4, .uw = 2 }).invalid(2304) != null); // 6 > U(2304) = 5
    try std.testing.expect(parse("i8_h128_b128f_re") == null); // one t per split
    try std.testing.expect(parse("i8_h128_q128f") == null);
}

fn caseConstants() !void {
    try std.testing.expectEqual(@as(u64, 0xE220A8397B1DCDAF), splitmix64(0));
    try std.testing.expectEqual(@as(u32, 0x3E3504F3), @as(u32, @bitCast(invSqrt(32))));
    try std.testing.expectEqual(@as(u32, 0x3E000000), @as(u32, @bitCast(invSqrt(64))));
    try std.testing.expectEqual(@as(u32, 0x3DB504F3), @as(u32, @bitCast(invSqrt(128))));
    try std.testing.expectEqual(@as(u32, 0x3D800000), @as(u32, @bitCast(invSqrt(256))));
    try std.testing.expectEqual(@as(f32, 1e-20), scale_floor);
    // the standard's U(K) table, and Inkling's K
    const kt = [_][2]usize{ .{ 1280, 6 }, .{ 2304, 5 }, .{ 4096, 5 }, .{ 5120, 4 }, .{ 8192, 4 }, .{ 1152, 6 }, .{ 3072, 5 } };
    for (kt) |e| try std.testing.expectEqual(@as(?u32, @intCast(e[1])), budget(e[0]));
    try std.testing.expectEqual(@as(?u32, null), budget(133145));
    // rint is half to even
    try std.testing.expectEqual(@as(f64, 2), rint(2.5));
    try std.testing.expectEqual(@as(f64, -2), rint(-2.5));
    try std.testing.expectEqual(@as(f64, 4), rint(3.5));
    try std.testing.expectEqual(@as(f64, 1), rint(0.5000001));
    // e8m0 values: 2^(c - 133), zero below 2^-126
    try std.testing.expectEqual(@as(f32, 0), eValue(6));
    try std.testing.expectEqual(std.math.ldexp(@as(f32, 1), -126), eValue(7));
    try std.testing.expectEqual(@as(f32, 1.0 / 64.0), eValue(127));
}

fn caseRotation() !void {
    // e_c within one block maps to σ[c] (-1)^popcount(i & c') / sqrt(h) at i (c' = c mod h), exactly
    const k = 512;
    var row: [k]f32 = undefined;
    for ([_]u32{ 32, 64, 128, 256 }) |h| for ([_]usize{ 0, 5, 300, 511 }) |c| {
        @memset(&row, 0);
        row[c] = 1;
        rotateRow(&row, h);
        const base = (c / h) * h;
        for (0..k) |i| {
            const want: f32 = if (i / h != c / h) 0 else blk: {
                const par = @popCount((i - base) & (c - base)) & 1;
                break :blk sign(c) * (if (par == 0) @as(f32, 1) else -1) * invSqrt(h);
            };
            try std.testing.expectEqual(want, row[i]);
        }
    };
    // inner products survive (orthogonal): within f32 rounding
    const x = try gaussRows(ta, 2, 2304, 7, 1);
    defer ta.free(x);
    const dot0 = dot64(x[0..2304], x[2304..]);
    for ([_]u32{ 32, 64, 128, 256 }) |h| {
        const y = try ta.dupe(f32, x);
        defer ta.free(y);
        rotateRow(y[0..2304], h);
        rotateRow(y[2304..], h);
        try std.testing.expect(@abs(dot64(y[0..2304], y[2304..]) - dot0) <= 1e-4 * @sqrt(dot64(x[0..2304], x[0..2304]) * dot64(x[2304..], x[2304..])));
    }
}

fn dot64(p: []const f32, q: []const f32) f64 {
    var s: f64 = 0;
    for (p, q) |u, v| s += @as(f64, u) * v;
    return s;
}

fn caseQuantizers() !void {
    const rows = 64;
    const k = 2304;
    const x = try gaussRows(ta, rows, k, 11, 1);
    defer ta.free(x);
    // F: every value within half a step; the error is the uniform model's (within 10%) and DESIGN 1.2's c / 440
    const expect_f = [_][2]f64{ .{ 32, 0.0053 }, .{ 64, 0.0059 }, .{ 128, 0.0064 } };
    var err_f: [3]f64 = undefined;
    for (expect_f, 0..) |e, i| {
        const b: u32 = @intFromFloat(e[0]);
        const r = try opErr(.{ .h = b, .scale = .block, .b = b }, .x, x, rows, k);
        try std.testing.expect(r.worst_bound <= 1.0 + 1e-5);
        try std.testing.expect(@abs(r.meas / r.model - 1) < 0.1);
        try std.testing.expect(@abs(r.meas / e[1] - 1) < 0.2);
        err_f[i] = r.meas;
    }
    // E: the power-of-two scale costs about 1.47 (DESIGN 1.2)
    for ([_]u32{ 32, 64, 128 }, 0..) |b, i| {
        const r = try opErr(.{ .h = b, .scale = .block, .t = .e, .b = b }, .x, x, rows, k);
        const ratio = r.meas / err_f[i];
        try std.testing.expect(ratio > 1.3 and ratio < 1.65);
    }
    // L (U(2304) = 5): about 1.47 times F at the same block on even rows (DESIGN 1.2), no value past half a step
    for ([_]u32{ 32, 64, 128 }, 0..) |b, i| {
        const r = try opErr(.{ .h = b, .scale = .two, .b = b, .ux = 5 }, .x, x, rows, k);
        const ratio = r.meas / err_f[i];
        try std.testing.expect(ratio > 1.15 and ratio < 1.75);
        try std.testing.expect(r.worst_bound <= 1.0 + 1e-5);
    }
    // E clips only 127.5 s .. 128 s: a block topped by 1.999 * 2^3 gives 127 there, a power of two 64
    var v: [32]f32 = @splat(0.5);
    var q: [32]i8 = undefined;
    v[3] = 1.999 * 8;
    try std.testing.expectEqual(@as(u8, 130), quantGroupE(&v, &q));
    try std.testing.expectEqual(@as(i8, 127), q[3]);
    v[3] = 8;
    _ = quantGroupE(&v, &q);
    try std.testing.expectEqual(@as(i8, 64), q[3]);
    // a zero group: F stores the floor, E code 0, codes 0
    @memset(&v, 0);
    try std.testing.expectEqual(scale_floor, quantGroupF(&v, &q));
    try std.testing.expectEqual(@as(u8, 0), quantGroupE(&v, &q));
    for (q) |c| try std.testing.expectEqual(@as(i8, 0), c);
    // one spike 1000 times the others in a 128-block: H128 spreads it, the step is about spike / 1437 (DESIGN 1.3)
    var spike: [128]f32 = undefined;
    var prng = std.Random.DefaultPrng.init(5);
    for (&spike) |*s| s.* = prng.random().floatNorm(f32);
    spike[17] = 1000;
    var sq: [128]i8 = undefined;
    rotateRow(&spike, 128);
    const step = quantGroupF(&spike, &sq);
    try std.testing.expect(@abs(step / (1000.0 / 1437.0) - 1) < 0.05);
}

fn caseUneven() !void {
    // κ = 3 rows (one 256-value region 3 times the rms): the block formats beat the row scale (DESIGN 2)
    const m = 96;
    const n = 64;
    const k = 2304;
    const x = try gaussRows(ta, m, k, 21, 3);
    defer ta.free(x);
    const w = try gaussRows(ta, n, k, 22, 1);
    defer ta.free(w);
    var rows: [m]usize = undefined;
    for (&rows, 0..) |*r, i| r.* = i;
    var cols: [n]usize = undefined;
    for (&cols, 0..) |*c, i| c.* = i;
    const ops: Operands = .{ .x = x, .m = m, .w = w, .n = n, .k = k, .rows = &rows, .cols = &cols };
    const t = try truth(ta, ops);
    defer ta.free(t);
    const r1 = try study(ta, ops, t, .{ .fmt = .{ .h = 256, .scale = .row }, .out = .f32 });
    const r2 = try study(ta, ops, t, .{ .fmt = .{ .h = 128, .scale = .block, .b = 128 }, .out = .f32 });
    const r3 = try study(ta, ops, t, .{ .fmt = .{ .h = 128, .scale = .block, .t = .e, .b = 128 }, .out = .f32 });
    const r4 = try study(ta, ops, t, .{ .fmt = .{ .h = 128, .scale = .two, .b = 128, .ux = 3, .uw = 2 }, .out = .f32 });
    const r4u = try study(ta, ops, t, .{ .fmt = .{ .h = 128, .scale = .two, .b = 128, .unclamped = true }, .out = .f32 });
    std.debug.print("w8a8_block_f64 κ=3 rows, K 2304, f32 out: l2 I8-H256-RF {d:.5}, I8-H128-B128F {d:.5}, I8-H128-B128E {d:.5}, I8-H128-L128X3W2 {d:.5} (clamped rows {d}), unclamped {d:.5} (int32 overflows {d} of {d})\n", .{ r1.l2, r2.l2, r3.l2, r4.l2, r4.clamped_x, r4u.l2, r4u.overflow, r4u.pairs });
    try std.testing.expect(r2.l2 * 1.8 < r1.l2);
    try std.testing.expect(r3.l2 < r1.l2);
    try std.testing.expect(r4.l2 * 1.4 < r1.l2);
    try std.testing.expectEqual(@as(usize, 0), r4.overflow);
    try std.testing.expect(r4.l2 >= r4u.l2 * 0.95);
    // the plants fail: rows one late and the rotation on x only by l2 > 0.3; B at the next block's scales and L
    // without its shifts by at least 10 times the arm's error
    const p1 = try study(ta, ops, t, .{ .fmt = r2Fmt(), .plant = .shift_rows, .out = .f32 });
    const p2 = try study(ta, ops, t, .{ .fmt = r2Fmt(), .plant = .rot_x_only, .out = .f32 });
    const p3 = try study(ta, ops, t, .{ .fmt = r2Fmt(), .plant = .next_block_scale, .out = .f32 });
    const p4 = try study(ta, ops, t, .{ .fmt = .{ .h = 128, .scale = .two, .b = 128, .ux = 3, .uw = 2 }, .plant = .no_shift, .out = .f32 });
    std.debug.print("w8a8_block_f64 plants: rows one late {d:.4}, rotation on x only {d:.4}, B at the next block's scales {d:.4} ({d:.1}x), L without shifts {d:.4} ({d:.1}x)\n", .{ p1.l2, p2.l2, p3.l2, p3.l2 / r2.l2, p4.l2, p4.l2 / r4.l2 });
    try std.testing.expect(p1.l2 > 0.3 and p2.l2 > 0.3);
    try std.testing.expect(p3.l2 > 10 * r2.l2 and p4.l2 > 10 * r4.l2);
}

fn r2Fmt() Format {
    return .{ .h = 128, .scale = .block, .b = 128 };
}

fn caseFolds() !void {
    // On random codes: R and L equal their exact integer sums (checked per element, not per block); B in the
    // reference order is within (K / b) 2^-24 sum|terms| of the float64 sum of its terms; a split-K order stays in the
    // same bound; the L budget holds at its worst case and fails one bit past it.
    const k = 2304;
    for ([_]Format{ .{ .h = 64, .scale = .block, .b = 64 }, .{ .h = 128, .scale = .block, .t = .e, .b = 128 }, .{ .h = 128, .scale = .block, .b = 128, .wrow = true }, .{ .h = 32, .scale = .two, .b = 32, .ux = 3, .uw = 2 }, .{ .h = 256, .scale = .row } }) |f| {
        var x = try randomQuant(ta, f, .x, 8, k, 31);
        defer x.deinit(ta);
        var w = try randomQuant(ta, f, .w, 8, k, 32);
        defer w.deinit(ta);
        for (0..8) |i| for (0..8) |j| {
            const p = fold(f, &x, i, &w, j, .none, 1);
            var ref: f64 = 0;
            var mag: f64 = 0;
            var exact: i64 = 0;
            for (0..k) |c| {
                const g = c / x.b;
                const qq = @as(i64, x.q[i * k + c]) * w.q[j * k + c];
                switch (f.scale) {
                    .row => exact += qq,
                    .two => exact += qq * (@as(i64, 1) << @intCast(x.offsetAt(i, g) + w.offsetAt(j, g))),
                    .block => {
                        const term = @as(f64, @floatFromInt(qq)) * x.scaleAt(i, g) * w.scaleAt(j, c / w.b);
                        ref += term;
                        mag += @abs(term);
                    },
                }
            }
            switch (f.scale) {
                .row, .two => {
                    const fe: f32 = @floatFromInt(exact);
                    try std.testing.expectEqual(ftz(fe * x.s[i]) * w.s[j], p.y);
                    try std.testing.expect(!p.overflow);
                },
                .block => {
                    const nb: f64 = @floatFromInt(k / f.b);
                    const bound = (nb + 4) * std.math.ldexp(@as(f64, 1), -24) * mag;
                    try std.testing.expect(@abs(p.y - ref) <= bound);
                    for ([_]usize{ 2, 3 }) |sl| {
                        if ((k / f.b) % sl != 0) continue;
                        try std.testing.expect(@abs(fold(f, &x, i, &w, j, .none, sl).y - ref) <= bound);
                    }
                },
            }
        };
    }
    // the budget: every code 127 and every offset at its limit, ux + uw = U(K): no int32 overflow; one more bit: overflow
    for ([_]usize{ 1152, 2304, 3072 }) |k2| {
        const u = budget(k2).?;
        for ([_]u32{ 0, 1 }) |extra| {
            const f: Format = .{ .h = 32, .scale = .two, .b = 32, .ux = u - 2 + extra, .uw = 2 };
            var x = try randomQuant(ta, f, .x, 1, k2, 1);
            defer x.deinit(ta);
            var w = try randomQuant(ta, f, .w, 1, k2, 2);
            defer w.deinit(ta);
            @memset(x.q, 127);
            @memset(w.q, 127);
            @memset(x.o, @intCast(f.ux));
            @memset(w.o, @intCast(f.uw));
            try std.testing.expectEqual(extra == 1, fold(f, &x, 0, &w, 0, .none, 1).overflow);
        }
    }
}

fn caseFloat64() !void {
    try caseNames();
    try caseConstants();
    try caseRotation();
    try caseQuantizers();
    try caseFolds();
    try caseUneven();
}

pub const suite = struct {
    /// The synthetic test (DESIGN 1.2-1.4): the names and their code forms, the constants and U(K), the rotation's
    /// known answers, the quantizers' bounds (F within the uniform model and c / 440, E and L about 1.47 times F, E's
    /// clip, the spike step), the folds against their exact sums and the B bound, the L budget, and on κ = 3 rows the
    /// block formats ahead of the row scale with the four plants failing.
    pub const testFloat64 = caseFloat64;
};

test "w8a8_block_f64: i8_h256_rf, i8_h<b>_b<b>f, i8_h<b>_b<b>e and i8_h<b>_l<b>x<ux>w<uw> (b 32, 64, 128) match their formulas and DESIGN 1.2-1.4's bounds; the plants fail" {
    try caseFloat64();
}
