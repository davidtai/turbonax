//! The int8 GEMM formats of docs/int8-formats.md on the host, to the bit, and their float64 study. MLX-free (std only),
//! so `zig build test` runs `testFloat64` and any consumer can call `study` on its own operands.
//!
//! What it holds, in docs/int8-formats.md's order:
//!   - the names: `Format` (`I8-H256-B256F`, `HINT8`), its code form (`i8_h256_b256f`), `Format.hint8(K)`,
//!     `Format.hint8Row(K)`, `parse`, and the validity rule;
//!   - the rotation H<h> (splitmix64 signs over all of K, radix-2 butterflies on bits 0 .. log2 h - 1, then one multiply
//!     by the f32 nearest 1/sqrt(h)), in f32;
//!   - the quantizer F, in f32 (`quantize`): the codes and scales a conforming quantizer must give bit for bit;
//!   - the folds R, B and B/R (`fold`): each output's f32 value before the output rounding T, in the reference
//!     order (B: acc = fma(float(C_g), xs[g, m] * ws[g, n], acc) for g = 0, 1, ...), or in a split-K kernel's order
//!     (each K slice folds its blocks from +0 in order, then the slices add in order);
//!   - the arm list (`armsFor`): HINT8 (`I8-H256-B256F`), the smaller block sizes (128, 64, 32), row-scaled
//!     (`I8-H256-RF` / `I8-H128-RF`), and the split / unrotated references;
//!   - the study (`truth`, `study`, `rowStats`): an arm's output on host operands against their float64 product, with
//!     its error metrics and the planted controls that must fail.
//!
//! Layouts (also the kernels' layouts, src/kernels/gemm.metal MODE 2 and src/w8a8/w8a8_fold.metal): codes row-major
//! [rows, K]; a per-row scale [rows]; per-block scales block-major [K / b, rows], so one block's scales of a tile are
//! contiguous.
//!
//! The float64 truth is the product of the unrotated, unquantized operands (the bf16 input and the exact weight). The
//! rotation is orthogonal, so every arm aims at the same truth.

const std = @import("std");

// ── names ──

/// The scale term's kind: one f32 scale per row over all of K (`R`), or one f32 scale per row per K-block (`B`).
pub const Scale = enum { row, block };

/// Largest power-of-two Hadamard block size in 32 .. 256 that divides `k`, or null.
pub fn maxHad(k: usize) ?u32 {
    if (k < 32) return null;
    const tz: u5 = @intCast(@min(@ctz(k), 8));
    const h: u32 = @as(u32, 1) << tz;
    return if (h >= 32) h else null;
}

/// One format name. `h` 0 is `R0` (no rotation).
pub const Format = struct {
    h: u32 = 0,
    scale: Scale,
    /// The K-block of `B` (0 for `R`).
    b: u32 = 0,
    /// `B<b>F/RF`: the weights take one f32 scale per row.
    wrow: bool = false,

    /// HINT8 at reduction depth `k`: 256-block integer quantization with Hadamard rotation (`I8-H256-B256F` when
    /// 256 | k and k > 256; layer-width `I8-H<k>-RF` when k <= 256 is a power of two; `I8-H<b>-B<b>F` at the largest
    /// power of two b <= 256 dividing k otherwise, e.g. `I8-H128-B128F` at k = 1,152).
    pub fn hint8(k: usize) ?Format {
        const h = maxHad(k) orelse return null;
        if (k == h) return .{ .h = h, .scale = .row };
        return .{ .h = h, .scale = .block, .b = h };
    }

    /// Full-row-scaled HINT8 (`I8-H<h>-RF`) at the largest power-of-two rotation h <= 256 dividing `k`.
    pub fn hint8Row(k: usize) ?Format {
        const h = maxHad(k) orelse return null;
        return .{ .h = h, .scale = .row };
    }

    /// The format's family (1 row-scaled RF, 2 block-scaled B<b>F), 0 for split or unrotated variants.
    pub fn family(f: Format) u8 {
        return switch (f.scale) {
            .row => if (f.h != 0) 1 else 0,
            .block => if (!f.wrow and f.h != 0) 2 else 0,
        };
    }

    /// The name, e.g. `I8-H256-B256F` or `I8-H256-B256F/RF`.
    pub fn name(f: Format, buf: []u8) []const u8 {
        return f.write(buf, false) catch "?";
    }

    /// The code form, e.g. `i8_h256_b256f` or `i8_h256_b256f_rf`.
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
        switch (f.scale) {
            .row => try w.writeAll(if (lower) "rf" else "RF"),
            .block => {
                try w.print("{s}{d}{s}", .{ if (lower) "b" else "B", f.b, if (lower) "f" else "F" });
                if (f.wrow) try w.writeAll(if (lower) "_rf" else "/RF");
            },
        }
        return w.buffered();
    }

    /// Why the name is not valid at reduction depth `k`, or null.
    pub fn invalid(f: Format, k: usize) ?[]const u8 {
        if (k == 0) return "K must be at least 1";
        if (f.h != 0 and (!std.math.isPowerOfTwo(f.h) or f.h < 2 or f.h > 256 or k % f.h != 0))
            return "the rotation size must be a power of two up to 256 that divides K";
        switch (f.scale) {
            .row => {
                if (f.wrow or f.b != 0) return "R takes no block";
                if (k > 133144) return "R needs K <= 133144";
            },
            .block => {
                if (f.b != 32 and f.b != 64 and f.b != 128 and f.b != 256)
                    return "the K-block must be 32, 64, 128 or 256";
                if (k % f.b != 0) return "the K-block must divide K";
            },
        }
        return null;
    }
};

/// Parse a format in code form (`i8_h256_b256f`, `i8_h128_b128f_rf`, `i8_h256_rf`), or null.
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
    if (std.mem.eql(u8, sc, "rf")) {
        if (it.next() != null) return null;
        return f;
    }
    if (sc.len < 3 or sc[0] != 'b' or sc[sc.len - 1] != 'f') return null;
    f.scale = .block;
    f.b = std.fmt.parseInt(u32, sc[1 .. sc.len - 1], 10) catch return null;
    if (it.next()) |wr| {
        if (!std.mem.eql(u8, wr, "rf")) return null;
        f.wrow = true;
    }
    if (it.next() != null) return null;
    return f;
}

/// The benchmark arms at reduction depth `k` into `buf` (names invalid at `k` are omitted, e.g. H256/B256 at K 1,152):
///   - HINT8 `I8-H256-B256F`, then `I8-H128-B128F`, `I8-H64-B64F`, `I8-H32-B32F`;
///   - row-scaled `I8-H256-RF` (or `I8-H128-RF` where 256 does not divide K);
///   - split `I8-H256-B256F/RF`, `I8-H128-B128F/RF` and `I8-H256-B128F`;
///   - unrotated references `I8-R0-B256F`, `I8-R0-B128F`, `I8-R0-B64F`, `I8-R0-RF`.
pub fn armsFor(k: usize, buf: []Format) []Format {
    var count: usize = 0;
    const add = struct {
        fn one(b: []Format, idx: *usize, f: Format, kk: usize) void {
            if (f.invalid(kk) != null or idx.* == b.len) return;
            for (b[0..idx.*]) |prev| if (std.meta.eql(prev, f)) return;
            b[idx.*] = f;
            idx.* += 1;
        }
    }.one;
    for ([_]u32{ 256, 128, 64, 32 }) |blk| add(buf, &count, .{ .h = blk, .scale = .block, .b = blk }, k);
    if (k % 256 == 0) add(buf, &count, .{ .h = 256, .scale = .row }, k) else add(buf, &count, .{ .h = 128, .scale = .row }, k);
    add(buf, &count, .{ .h = 256, .scale = .block, .b = 256, .wrow = true }, k);
    add(buf, &count, .{ .h = 128, .scale = .block, .b = 128, .wrow = true }, k);
    add(buf, &count, .{ .h = 256, .scale = .block, .b = 128 }, k);
    add(buf, &count, .{ .h = 0, .scale = .block, .b = 256 }, k);
    add(buf, &count, .{ .h = 0, .scale = .block, .b = 128 }, k);
    add(buf, &count, .{ .h = 0, .scale = .block, .b = 64 }, k);
    add(buf, &count, .{ .h = 0, .scale = .row }, k);
    return buf[0..count];
}

// ── arithmetic ──

/// The scale floor 1e-20 (f32 0x1E3CE508).
pub const scale_floor: f32 = @bitCast(@as(u32, 0x1E3CE508));

/// Round half to even (rint), exact for every f64.
pub fn rint(x: f64) f64 {
    const r = @round(x);
    if (@abs(x - @trunc(x)) == 0.5 and @mod(r, 2.0) != 0) return r - std.math.copysign(@as(f64, 1), x);
    return r;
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

/// H<h> on one row of K values, in place, in f32 (docs/int8-formats.md's three steps). h divides row.len.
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

// ── quantized operands ──

/// Which operand a quantizer serves: the activations x [M, K] or the weights w [N, K] (rows = output columns).
pub const Side = enum { x, w };

/// One quantized operand, in the kernels' layouts (file comment).
pub const Quant = struct {
    rows: usize,
    k: usize,
    /// K / b for B; 1 for R and per-row weights.
    nb: usize,
    /// The block of the scales (K for R and for a per-row weight).
    b: usize,
    q: []i8,
    /// The fold's scale values: R and per-row: [rows]; B: block-major [nb, rows].
    s: []f32,

    pub fn deinit(qd: *Quant, a: std.mem.Allocator) void {
        a.free(qd.q);
        a.free(qd.s);
    }

    /// The fold's scale of row r at block g (R and per-row: the row's).
    pub fn scaleAt(qd: *const Quant, r: usize, g: usize) f32 {
        return if (qd.s.len == qd.rows) qd.s[r] else qd.s[g * qd.rows + r];
    }

    pub fn alloc(a: std.mem.Allocator, rows: usize, k: usize, b: usize, per_block_scale: bool) !Quant {
        const nb = k / b;
        const q = try a.alloc(i8, rows * k);
        errdefer a.free(q);
        const s = try a.alloc(f32, if (per_block_scale) nb * rows else rows);
        return .{ .rows = rows, .k = k, .nb = nb, .b = b, .q = q, .s = s };
    }
};

/// The side's quantizer of format `f` over `vals` ([rows, k], unrotated), with the rotation when `rotate` (the plant
/// "rotation on the activations only" passes false for w).
pub fn quantize(a: std.mem.Allocator, f: Format, side: Side, vals: []const f32, rows: usize, k: usize, rotate: bool) !Quant {
    const per_row = f.scale == .row or (f.scale == .block and f.wrow and side == .w);
    const b: usize = if (per_row) k else f.b;
    var qd = try Quant.alloc(a, rows, k, b, f.scale == .block and !per_row);
    errdefer qd.deinit(a);
    const row = try a.alloc(f32, k);
    defer a.free(row);
    for (0..rows) |r| {
        @memcpy(row, vals[r * k ..][0..k]);
        if (rotate and f.h != 0) rotateRow(row, f.h);
        const qr = qd.q[r * k ..][0..k];
        for (0..qd.nb) |g| {
            const at = if (qd.s.len == rows) r else g * rows + r;
            qd.s[at] = quantGroupF(row[g * b ..][0..b], qr[g * b ..][0..b]);
        }
    }
    return qd;
}

/// Row-major small-M activation quantization oracle matching `quantizeActSmallM` (`hint8_nax_narrow.metal`):
/// H=256 rotation using `splitmix64` signs + F quantizer, storing `q` `[num_rows, k_dim]` int8 and `s` either
/// `[num_rows]` (`!is_block`, `I8-H256-RF`) or row-major `[num_rows, k_dim / 256]` (`is_block`, `I8-H256-B256F`).
pub fn quantizeActSmallMOracle(alloc: std.mem.Allocator, vals: []const f32, num_rows: usize, k_dim: usize, is_block: bool) !Quant {
    if (k_dim < 256 or k_dim % 256 != 0) return error.InvalidHint8K;
    const nb_cnt: usize = if (is_block) k_dim / 256 else 1;
    const grp_b: usize = if (is_block) 256 else k_dim;
    const q_buf = try alloc.alloc(i8, num_rows * k_dim);
    errdefer alloc.free(q_buf);
    const s_buf = try alloc.alloc(f32, num_rows * nb_cnt);
    errdefer alloc.free(s_buf);
    const row_tmp = try alloc.alloc(f32, k_dim);
    defer alloc.free(row_tmp);
    for (0..num_rows) |row_i| {
        @memcpy(row_tmp, vals[row_i * k_dim ..][0..k_dim]);
        rotateRow(row_tmp, 256);
        const q_row = q_buf[row_i * k_dim ..][0..k_dim];
        for (0..nb_cnt) |blk_i| {
            s_buf[row_i * nb_cnt + blk_i] = quantGroupF(row_tmp[blk_i * grp_b ..][0..grp_b], q_row[blk_i * grp_b ..][0..grp_b]);
        }
    }
    return .{ .rows = num_rows, .k = k_dim, .nb = nb_cnt, .b = grp_b, .q = q_buf, .s = s_buf };
}

/// Row-major B256F / RF narrow fold oracle matching `gemmI8Narrow` (`hint8_nax_narrow.metal`):
/// `xs` is `[M]` (RF) or row-major `[M, K/256]` (B256F), `ws` is `[N]` (RF) or row-major `[N, K/256]` (B256F),
/// accumulating `nsg_cnt` contiguous K-block slices in f32 before summing across slices.
pub fn foldNarrowRowMajor(xq_in: *const Quant, row_i: usize, wq_in: *const Quant, col_i: usize, is_block: bool, nsg_cnt: usize) f32 {
    const k_dim = xq_in.k;
    if (!is_block) {
        const dot_i32 = dotCodes(xq_in, row_i, wq_in, col_i, 0, k_dim);
        return (@as(f32, @floatFromInt(dot_i32)) * xq_in.s[row_i]) * wq_in.s[col_i];
    }
    const nb_cnt = k_dim / 256;
    const per_sg = (nb_cnt + nsg_cnt - 1) / nsg_cnt;
    var tot_acc: f32 = 0;
    for (0..nsg_cnt) |sg_i| {
        const g0_idx = sg_i * per_sg;
        if (g0_idx >= nb_cnt) break;
        const g1_idx = @min(nb_cnt, g0_idx + per_sg);
        var sg_acc: f32 = 0;
        for (g0_idx..g1_idx) |blk_i| {
            const dot_g: f32 = @floatFromInt(dotCodes(xq_in, row_i, wq_in, col_i, blk_i * 256, 256));
            const xs_v = xq_in.s[row_i * nb_cnt + blk_i];
            const ws_v = wq_in.s[col_i * nb_cnt + blk_i];
            sg_acc = @mulAdd(f32, dot_g, xs_v * ws_v, sg_acc);
        }
        tot_acc += sg_acc;
    }
    return tot_acc;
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
    /// the rotation on the activations only
    rot_x_only,
};

/// One output before T.
pub const Pair = struct { y: f32 };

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
/// whose order it gives (1: the reference order; B with split > 1: each slice folds its blocks from +0, then the slices
/// add in order; R sums are exact in int32, so their value does not depend on split).
pub fn fold(f: Format, x: *const Quant, i: usize, w: *const Quant, j: usize, plant: Plant, slices: usize) Pair {
    const k = x.k;
    switch (f.scale) {
        .row => {
            const c = dotCodes(x, i, w, j, 0, k);
            return .{ .y = (@as(f32, @floatFromInt(c)) * x.s[i]) * w.s[j] };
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
                    const p: f32 = if (f.wrow) x.s[gs * x.rows + i] else x.s[gs * x.rows + i] * w.s[gs * w.rows + j];
                    acc = @mulAdd(f32, c, p, acc);
                }
                total = if (sl == 0) acc else total + acc;
            }
            return .{ .y = if (f.wrow) total * w.s[j] else total };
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
    pairs: usize = 0,
    /// the share of the sampled weights' nonzero (unrotated) values below a / 256 of their K-block (R: of their row)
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
        var name_buf: [64]u8 = undefined;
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
    const Ctx = struct {
        f: Format,
        arm: Arm,
        xq: *const Quant,
        wq: *const Quant,
        y: []f32,
        nc: usize,
        fn run(c: *const @This(), lo: usize, hi: usize) void {
            for (lo..hi) |ri| for (0..c.nc) |ci| {
                const p = fold(c.f, c.xq, ri, c.wq, ci, c.arm.plant, 1);
                c.y[ri * c.nc + ci] = roundOut(c.arm.out, p.y);
            };
        }
    };
    const ctx: Ctx = .{ .f = f, .arm = arm, .xq = &xq, .wq = &wq, .y = y, .nc = ops.cols.len };
    parallelFor(ops.rows.len, &ctx, Ctx.run);
    var res: Result = .{ .pairs = y.len };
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
    res.w_small = smallShare(ws, ops.cols.len, k, if (f.scale == .row or f.wrow) k else f.b);
    return res;
}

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

/// Per-row statistics of an operand after rotation H<h> (0: none): the crest c and κ at blocks of 128 and 256.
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

/// A quantized operand of random codes for format `f` (no quantizer): codes -127 .. 127 and F scales in [0.5, 1.5) / 128.
pub fn randomQuant(a: std.mem.Allocator, f: Format, side: Side, rows: usize, k: usize, seed: u64) !Quant {
    const per_row = f.scale == .row or (f.scale == .block and f.wrow and side == .w);
    const b: usize = if (per_row) k else f.b;
    var qd = try Quant.alloc(a, rows, k, b, f.scale == .block and !per_row);
    errdefer qd.deinit(a);
    var prng = std.Random.DefaultPrng.init(seed);
    const r = prng.random();
    for (qd.q) |*v| v.* = r.intRangeAtMost(i8, -127, 127);
    for (qd.s) |*v| v.* = (0.5 + r.float(f32)) / 128.0;
    return qd;
}

// ── the synthetic test ──

const ta = std.testing.allocator;

fn gaussRows(a: std.mem.Allocator, rows: usize, k: usize, seed: u64, kappa_hi: f32) ![]f32 {
    const v = try a.alloc(f32, rows * k);
    var prng = std.Random.DefaultPrng.init(seed);
    const r = prng.random();
    for (0..rows) |i| for (0..k) |c| {
        const hot = kappa_hi > 1 and (c / 256) == (i % (k / 256));
        v[i * k + c] = r.floatNorm(f32) * (if (hot) kappa_hi else 1);
    };
    return v;
}

const OpErr = struct { meas: f64, model: f64, worst_bound: f64 };

fn opErr(f: Format, side: Side, vals: []const f32, rows: usize, k: usize) !OpErr {
    var qd = try quantize(ta, f, side, vals, rows, k, true);
    defer qd.deinit(ta);
    const row = try ta.alloc(f32, k);
    defer ta.free(row);
    var e2: f64 = 0;
    var v2: f64 = 0;
    var m2: f64 = 0;
    var worst: f64 = 0;
    for (0..rows) |r| {
        @memcpy(row, vals[r * k ..][0..k]);
        if (f.h != 0) rotateRow(row, f.h);
        for (0..k) |c| {
            const g = c / qd.b;
            const step: f64 = qd.scaleAt(r, g);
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
    const h8 = Format.hint8(2304).?;
    try std.testing.expectEqualStrings("I8-H256-B256F", h8.name(&b1));
    try std.testing.expectEqualStrings("i8_h256_b256f", h8.code(&b2));
    // Layer-width HINT8 when K <= 256; 128-block fallback at K 1,152
    try std.testing.expectEqualStrings("I8-H256-RF", Format.hint8(256).?.name(&b1));
    try std.testing.expectEqualStrings("I8-H128-RF", Format.hint8(128).?.name(&b1));
    try std.testing.expectEqualStrings("I8-H64-RF", Format.hint8(64).?.name(&b1));
    try std.testing.expectEqualStrings("I8-H128-B128F", Format.hint8(1152).?.name(&b1));
    try std.testing.expectEqualStrings("I8-H256-RF", Format.hint8Row(2304).?.name(&b1));
    const split: Format = .{ .h = 256, .scale = .block, .b = 256, .wrow = true };
    try std.testing.expectEqualStrings("I8-H256-B256F/RF", split.name(&b1));
    try std.testing.expectEqualStrings("i8_h256_b256f_rf", split.code(&b2));
    // every arm at Inkling's, GLM's and DeepSeek's K round-trips through its code form and is valid
    var ab: [32]Format = undefined;
    for ([_]usize{ 1152, 2304, 3072, 1280, 5120, 6144, 8192 }) |k| {
        for (armsFor(k, &ab)) |f| {
            try std.testing.expect(f.invalid(k) == null);
            const back = parse(f.code(&b2)) orelse return error.TestParse;
            try std.testing.expect(std.meta.eql(back, f));
        }
    }
    // H256 and B256 do not divide 1,152 (Inkling's down): their arms are left out
    for (armsFor(1152, &ab)) |f| try std.testing.expect(f.h != 256 and f.b != 256);
    try std.testing.expect(parse("i8_h128_b128f_re") == null);
    try std.testing.expect(parse("i8_h128_l128x3w2") == null);
    try std.testing.expect(parse("i8_h128_q128f") == null);
}

fn caseConstants() !void {
    try std.testing.expectEqual(@as(u64, 0xE220A8397B1DCDAF), splitmix64(0));
    try std.testing.expectEqual(@as(u32, 0x3E3504F3), @as(u32, @bitCast(invSqrt(32))));
    try std.testing.expectEqual(@as(u32, 0x3E000000), @as(u32, @bitCast(invSqrt(64))));
    try std.testing.expectEqual(@as(u32, 0x3DB504F3), @as(u32, @bitCast(invSqrt(128))));
    try std.testing.expectEqual(@as(u32, 0x3D800000), @as(u32, @bitCast(invSqrt(256))));
    try std.testing.expectEqual(@as(f32, 1e-20), scale_floor);
    try std.testing.expectEqual(@as(f64, 2), rint(2.5));
    try std.testing.expectEqual(@as(f64, -2), rint(-2.5));
    try std.testing.expectEqual(@as(f64, 4), rint(3.5));
    try std.testing.expectEqual(@as(f64, 1), rint(0.5000001));
}

fn caseRotation() !void {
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
    const expect_f = [_][2]f64{ .{ 32, 0.0053 }, .{ 64, 0.0059 }, .{ 128, 0.0064 }, .{ 256, 0.0069 } };
    for (expect_f) |e| {
        const b: u32 = @intFromFloat(e[0]);
        const r = try opErr(.{ .h = b, .scale = .block, .b = b }, .x, x, rows, k);
        try std.testing.expect(r.worst_bound <= 1.0 + 1e-5);
        try std.testing.expect(@abs(r.meas / r.model - 1) < 0.1);
        try std.testing.expect(@abs(r.meas / e[1] - 1) < 0.2);
    }
    var v: [32]f32 = @splat(0);
    var q: [32]i8 = undefined;
    try std.testing.expectEqual(scale_floor, quantGroupF(&v, &q));
    for (q) |c| try std.testing.expectEqual(@as(i8, 0), c);
    var spike: [256]f32 = undefined;
    var prng = std.Random.DefaultPrng.init(5);
    for (&spike) |*s| s.* = prng.random().floatNorm(f32);
    spike[17] = 1000;
    var sq: [256]i8 = undefined;
    rotateRow(&spike, 256);
    const step = quantGroupF(&spike, &sq);
    try std.testing.expect(@abs(step / (1000.0 / (16.0 * 127.0)) - 1) < 0.05);
}

fn caseUneven() !void {
    // κ = 3 rows (one 256-value region 3x hotter): HINT8 (I8-H256-B256F) and B128F both beat row-scaled I8-H256-RF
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
    const rf = try study(ta, ops, t, .{ .fmt = .{ .h = 256, .scale = .row }, .out = .f32 });
    const h256 = try study(ta, ops, t, .{ .fmt = Format.hint8(k).?, .out = .f32 });
    const h128 = try study(ta, ops, t, .{ .fmt = .{ .h = 128, .scale = .block, .b = 128 }, .out = .f32 });
    std.debug.print("w8a8_block_f64 κ=3 rows, K 2304, f32 out: l2 I8-H256-RF {d:.5}, HINT8 I8-H256-B256F {d:.5}, I8-H128-B128F {d:.5}\n", .{ rf.l2, h256.l2, h128.l2 });
    try std.testing.expect(h256.l2 * 1.65 < rf.l2);
    try std.testing.expect(h128.l2 * 1.8 < rf.l2);
    const p1 = try study(ta, ops, t, .{ .fmt = Format.hint8(k).?, .plant = .shift_rows, .out = .f32 });
    const p2 = try study(ta, ops, t, .{ .fmt = Format.hint8(k).?, .plant = .rot_x_only, .out = .f32 });
    const p3 = try study(ta, ops, t, .{ .fmt = Format.hint8(k).?, .plant = .next_block_scale, .out = .f32 });
    std.debug.print("w8a8_block_f64 plants: rows one late {d:.4}, rotation on x only {d:.4}, B at next block's scales {d:.4} ({d:.1}x)\n", .{ p1.l2, p2.l2, p3.l2, p3.l2 / h256.l2 });
    try std.testing.expect(p1.l2 > 0.3 and p2.l2 > 0.3);
    try std.testing.expect(p3.l2 > 10 * h256.l2);
}

fn caseFolds() !void {
    const k = 2304;
    for ([_]Format{ .{ .h = 256, .scale = .block, .b = 256 }, .{ .h = 128, .scale = .block, .b = 128 }, .{ .h = 64, .scale = .block, .b = 64 }, .{ .h = 256, .scale = .block, .b = 256, .wrow = true }, .{ .h = 256, .scale = .row } }) |f| {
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
                    .block => {
                        const term = @as(f64, @floatFromInt(qq)) * x.scaleAt(i, g) * w.scaleAt(j, c / w.b);
                        ref += term;
                        mag += @abs(term);
                    },
                }
            }
            switch (f.scale) {
                .row => {
                    const fe: f32 = @floatFromInt(exact);
                    try std.testing.expectEqual((fe * x.s[i]) * w.s[j], p.y);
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
}

fn caseQuantActSmallM() !void {
    const test_ms = [_]usize{ 1, 7, 16, 17, 32 };
    const test_ks = [_]usize{ 256, 2304, 3072 };
    for (test_ms, 0..) |m_cnt, m_seed| {
        for (test_ks, 0..) |k_cnt, k_seed| {
            const x_in = try gaussRows(ta, m_cnt, k_cnt, 0x7000 + m_seed * 16 + k_seed, 3);
            defer ta.free(x_in);
            // 1. RF (I8-H256-RF): bit-for-bit parity with quantize()
            {
                const fmt_rf: Format = .{ .h = 256, .scale = .row };
                var ref_rf = try quantize(ta, fmt_rf, .x, x_in, m_cnt, k_cnt, true);
                defer ref_rf.deinit(ta);
                var got_rf = try quantizeActSmallMOracle(ta, x_in, m_cnt, k_cnt, false);
                defer got_rf.deinit(ta);
                try std.testing.expectEqualSlices(i8, ref_rf.q, got_rf.q);
                for (ref_rf.s, got_rf.s) |rv, gv| {
                    try std.testing.expectEqual(@as(u32, @bitCast(rv)), @as(u32, @bitCast(gv)));
                }
            }
            // 2. B256F (I8-H256-B256F): bit-for-bit parity with quantize() transposed to row-major [M, K/256]
            {
                const fmt_blk: Format = .{ .h = 256, .scale = .block, .b = 256 };
                var ref_blk = try quantize(ta, fmt_blk, .x, x_in, m_cnt, k_cnt, true);
                defer ref_blk.deinit(ta);
                var got_blk = try quantizeActSmallMOracle(ta, x_in, m_cnt, k_cnt, true);
                defer got_blk.deinit(ta);
                try std.testing.expectEqualSlices(i8, ref_blk.q, got_blk.q);
                const nb_cnt = k_cnt / 256;
                for (0..m_cnt) |row_i| {
                    for (0..nb_cnt) |blk_i| {
                        const ref_bits: u32 = @bitCast(ref_blk.s[blk_i * m_cnt + row_i]);
                        const got_bits: u32 = @bitCast(got_blk.s[row_i * nb_cnt + blk_i]);
                        try std.testing.expectEqual(ref_bits, got_bits);
                    }
                }
            }
        }
    }
    // 3. Narrow fold parity with block/row fold oracle & float64 truth (M = 7, N = 8, K = 3072 -> 12 blocks divisible by 4)
    {
        const m_cnt: usize = 7;
        const n_cnt: usize = 8;
        const k_cnt: usize = 3072;
        const x_in = try gaussRows(ta, m_cnt, k_cnt, 0x7100, 1);
        defer ta.free(x_in);
        const w_in = try gaussRows(ta, n_cnt, k_cnt, 0x7200, 1);
        defer ta.free(w_in);
        var xq_blk = try quantizeActSmallMOracle(ta, x_in, m_cnt, k_cnt, true);
        defer xq_blk.deinit(ta);
        var wq_blk = try quantizeActSmallMOracle(ta, w_in, n_cnt, k_cnt, true);
        defer wq_blk.deinit(ta);

        const fmt_blk: Format = .{ .h = 256, .scale = .block, .b = 256 };
        var xq_col = try quantize(ta, fmt_blk, .x, x_in, m_cnt, k_cnt, true);
        defer xq_col.deinit(ta);
        var wq_col = try quantize(ta, fmt_blk, .w, w_in, n_cnt, k_cnt, true);
        defer wq_col.deinit(ta);

        for (0..m_cnt) |row_i| {
            for (0..n_cnt) |col_i| {
                const narrow_y = foldNarrowRowMajor(&xq_blk, row_i, &wq_blk, col_i, true, 4);
                const ref_y = fold(fmt_blk, &xq_col, row_i, &wq_col, col_i, .none, 4).y;
                try std.testing.expectEqual(@as(u32, @bitCast(ref_y)), @as(u32, @bitCast(narrow_y)));
            }
        }
        // Planted control: unrotated quantize fails to match
        var xq_unrot = try quantize(ta, fmt_blk, .x, x_in, m_cnt, k_cnt, false);
        defer xq_unrot.deinit(ta);
        var diffs: usize = 0;
        for (xq_blk.q, xq_unrot.q) |qa, qb| diffs += @intFromBool(qa != qb);
        try std.testing.expect(diffs * 2 > xq_blk.q.len);
    }
}

fn caseFloat64() !void {
    try caseNames();
    try caseConstants();
    try caseRotation();
    try caseQuantizers();
    try caseFolds();
    try caseUneven();
    try caseQuantActSmallM();
}

pub const suite = struct {
    /// Synthetic float64 verification of HINT8 (`I8-H256-B256F`), block sizes 32..256, and row-scaled `I8-H256-RF`,
    /// with planted controls.
    pub const testFloat64 = caseFloat64;
};

test "w8a8_block_f64: HINT8 (i8_h256_b256f), i8_h<b>_b<b>f (b 32..256) and i8_h256_rf match their formulas and bounds; plants fail" {
    try caseFloat64();
}
