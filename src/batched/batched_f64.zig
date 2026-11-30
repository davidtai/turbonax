//! The batched GEMM (src/batched/batched.zig) against float64, through the views a consumer passes: GLM-5.3's
//! per-head pair, 64 batches (heads) of
//!
//!   - attend_wk: x = q_nope [1, 64, M, 192], the heads of a [M, 64 * 256] projection output (reshaped, transposed and
//!     sliced: strides head 256, row 16384), times w_k [64, 192, 512] (`.kn`), a slice of a stacked [64, 448, 512]
//!     weight (strides head 229376, row 512); y [64, M, 512];
//!   - w_v: x = o_lat [64, M, 512] (contiguous) times w_v^T, w_v [64, 256, 512] (`.nk`), the same weight's rows 192 to
//!     448 (offset 192 rows); y [64, M, 256] (`.bmn`) and [M, 64 * 256] (`.mbn`);
//!   - attend_wk200 and w_v200: the same with N 200 (w_k's first 200 columns; w_v's rows 192 to 392), off every tile
//!     width: the column edge tiles of both weight layouts.
//!
//! Every candidate config (split-K aside) at an edge row count (M = 300: off every tile) and a full one (M = 512), every
//! output of four batches (0, 1, 33, 63: the first, the next, a middle one and the last) checked against the float64
//! sum of the same bf16 products: within 1e-3 of the sum of the terms' magnitudes plus the output type's rounding. The
//! table's path at one row and at 4098 rows (sampled), and once with an f16 output. MLX's own batched matmul on the same views, its float64 distance
//! (l2 over the checked outputs) beside the kernel's: the kernel's must be no larger than 1.1 times MLX's. Plants: x's
//! rows one late, and w_k one row of the stacked weight late (a view whose offset was not read); the check must miss
//! both. The refusals, by name.

const std = @import("std");
const sdk = @import("sdk");
const mlx = sdk.mlx;
const lib = @import("../root.zig");
const bat = @import("batched.zig");
const host = @import("../host.zig");
const tune = @import("../tune.zig");

const gpa = std.heap.c_allocator;
const Config = tune.Config;

const H = 64; // batches (heads)
const NOPE = 192; // attend_wk's K
const V = 256; // w_v's N
const LAT = 512; // attend_wk's N, w_v's K
const QW = 256; // a head's columns in the projection output (192 + 64)
const KVR = NOPE + V; // the stacked weight's rows a head
const V200 = 200; // the column-edge case's N
const checked_batches = [_]usize{ 0, 1, 33, 63 };

fn errHandler(text: [*:0]const u8, _: ?*anyopaque) callconv(.c) void {
    std.debug.print("[mlx] {s}\n", .{std.mem.span(text)});
}

fn bf(buf: []const u8, i: usize) f64 {
    return host.bf16Value(std.mem.readInt(u16, buf[2 * i ..][0..2], .little));
}

fn bf16Array(buf: []const u8, shape: []const c_int) mlx.mlx_array {
    return mlx.mlx_array_new_data(buf.ptr, shape.ptr, @intCast(shape.len), .bfloat16);
}

fn slice3(a: mlx.mlx_array, start: [3]c_int, stop: [3]c_int, s: mlx.mlx_stream) !mlx.mlx_array {
    var r = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_slice(&r, a, &start, 3, &stop, 3, &[_]c_int{ 1, 1, 1 }, 3, s));
    return r;
}

/// The shared weight: kv_b [64, 448, 512] (a head's 192 w_k rows, then its 256 w_v rows), and its two views.
const Weight = struct {
    h: []u8,
    kvb: mlx.mlx_array,
    wk: mlx.mlx_array,
    wv: mlx.mlx_array,
    wk_late: mlx.mlx_array,
    wv200: mlx.mlx_array,
    wk200: mlx.mlx_array,

    fn init(s: mlx.mlx_stream) !Weight {
        const h = try gpa.alloc(u8, host.sizeOf(.bf16, H * KVR, LAT));
        host.fill(.bf16, h, 7001);
        const kvb = bf16Array(h, &.{ H, KVR, LAT });
        const wk = try slice3(kvb, .{ 0, 0, 0 }, .{ H, NOPE, LAT }, s);
        const wv = try slice3(kvb, .{ 0, NOPE, 0 }, .{ H, KVR, LAT }, s);
        const wk_late = try slice3(kvb, .{ 0, 1, 0 }, .{ H, NOPE + 1, LAT }, s);
        const wv200 = try slice3(kvb, .{ 0, NOPE, 0 }, .{ H, NOPE + V200, LAT }, s);
        const wk200 = try slice3(kvb, .{ 0, 0, 0 }, .{ H, NOPE, V200 }, s);
        for ([_]mlx.mlx_array{ wk, wv, wk_late, wv200, wk200 }) |a| try mlx.check(mlx.mlx_array_eval(a));
        return .{ .h = h, .kvb = kvb, .wk = wk, .wv = wv, .wk_late = wk_late, .wv200 = wv200, .wk200 = wk200 };
    }
    fn deinit(o: *Weight) void {
        for ([_]mlx.mlx_array{ o.kvb, o.wk, o.wv, o.wk_late, o.wv200, o.wk200 }) |a| _ = mlx.mlx_array_free(a);
        gpa.free(o.h);
    }
    /// A call's weight view.
    fn of(o: *const Weight, case: Case) mlx.mlx_array {
        return switch (case) {
            .attend_wk => o.wk,
            .w_v => o.wv,
            .attend_wk200 => o.wk200,
            .w_v200 => o.wv200,
        };
    }
    /// w_k[b][k][n] and w_v[b][n][k], as stored.
    fn wkAt(o: *const Weight, b: usize, k: usize, n: usize) f64 {
        return bf(o.h, (b * KVR + k) * LAT + n);
    }
    fn wvAt(o: *const Weight, b: usize, n: usize, k: usize) f64 {
        return bf(o.h, (b * KVR + NOPE + n) * LAT + k);
    }
};

/// A call's weight (and so its N and K): attend_wk, w_v, or either at N 200. Its x is attend_wk's or w_v's.
const Case = enum { attend_wk, w_v, attend_wk200, w_v200 };

fn isWk(case: Case) bool {
    return case == .attend_wk or case == .attend_wk200;
}

/// One call's x (the view the consumer passes) and its host bytes.
const Input = struct {
    case: Case,
    m: usize,
    h: []u8,
    base: mlx.mlx_array,
    x: mlx.mlx_array,

    fn init(case: Case, m: usize, seed: u64, late: bool, s: mlx.mlx_stream) !Input {
        const per: usize = if (case == .attend_wk) H * QW else H * LAT;
        const h = try gpa.alloc(u8, host.sizeOf(.bf16, m, per));
        host.fill(.bf16, h, seed);
        var dev = h;
        var shifted: ?[]u8 = null;
        defer if (shifted) |p| gpa.free(p);
        if (late) { // row r holds row r + 1 (the plant)
            const p = try gpa.alloc(u8, h.len);
            const row = h.len / m;
            @memcpy(p[0 .. p.len - row], h[row..]);
            @memcpy(p[p.len - row ..], h[0..row]);
            shifted = p;
            dev = p;
        }
        const mi: c_int = @intCast(m);
        if (case == .w_v) {
            const x = bf16Array(dev, &.{ H, mi, LAT });
            return .{ .case = case, .m = m, .h = h, .base = x, .x = x };
        }
        const base = bf16Array(dev, &.{ mi, H * QW });
        var r4 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(r4);
        try mlx.check(mlx.mlx_reshape(&r4, base, &[_]c_int{ 1, mi, H, QW }, 4, s));
        var tr = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(tr);
        try mlx.check(mlx.mlx_transpose_axes(&tr, r4, &[_]c_int{ 0, 2, 1, 3 }, 4, s));
        var x = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_slice(&x, tr, &[_]c_int{ 0, 0, 0, 0 }, 4, &[_]c_int{ 1, H, mi, NOPE }, 4, &[_]c_int{ 1, 1, 1, 1 }, 4, s));
        try mlx.check(mlx.mlx_array_eval(x));
        return .{ .case = case, .m = m, .h = h, .base = base, .x = x };
    }
    fn deinit(o: *Input) void {
        if (o.x.ctx != o.base.ctx) _ = mlx.mlx_array_free(o.x);
        _ = mlx.mlx_array_free(o.base);
        gpa.free(o.h);
    }
    fn xAt(o: *const Input, b: usize, m: usize, k: usize) f64 {
        return if (o.case == .attend_wk) bf(o.h, m * H * QW + b * QW + k) else bf(o.h, (b * o.m + m) * LAT + k);
    }
};

fn nOf(case: Case) usize {
    return switch (case) {
        .attend_wk => LAT,
        .w_v => V,
        .attend_wk200, .w_v200 => V200,
    };
}
fn kOf(case: Case) usize {
    return if (isWk(case)) NOPE else LAT;
}

/// The float64 product of output (b, m, n) and the sum of its terms' magnitudes.
fn ref(w: *const Weight, case: Case, in: *const Input, b: usize, m: usize, n: usize) host.Dot {
    var r: f64 = 0;
    var mag: f64 = 0;
    for (0..kOf(case)) |k| {
        const p = in.xAt(b, m, k) * (if (isWk(case)) w.wkAt(b, k, n) else w.wvAt(b, n, k));
        r += p;
        mag += @abs(p);
    }
    return .{ .ref = r, .mag = mag };
}

fn outAt(y: mlx.mlx_array, dt: mlx.mlx_dtype, ol: bat.OutLayout, m_all: usize, n_all: usize, b: usize, m: usize, n: usize) f64 {
    const idx = if (ol == .bmn) (b * m_all + m) * n_all + n else m * (H * n_all) + b * n_all + n;
    return switch (dt) {
        .bfloat16 => host.bf16Value((mlx.mlx_array_data_bfloat16(y) orelse unreachable)[idx]),
        .float16 => (mlx.mlx_array_data_float16(y) orelse unreachable)[idx],
        else => (mlx.mlx_array_data_float32(y) orelse unreachable)[idx],
    };
}

const Verdict = struct { n: usize = 0, bad: usize = 0, l2: f64 = 0, worst: f64 = 0, first_bad: ?[3]usize = null };

fn checkOne(w: *const Weight, case: Case, in: *const Input, y: mlx.mlx_array, dt: mlx.mlx_dtype, ol: bat.OutLayout, b: usize, m: usize, n: usize, v: *Verdict) void {
    const d = ref(w, case, in, b, m, n);
    const got = outAt(y, dt, ol, in.m, nOf(case), b, m, n);
    const round: f64 = if (dt == .float32) 0 else (if (dt == .bfloat16) std.math.pow(f64, 2, -8) else std.math.pow(f64, 2, -11));
    const err = @abs(got - d.ref);
    v.n += 1;
    v.l2 += err * err;
    v.worst = @max(v.worst, err);
    if (!(err <= 1e-3 * d.mag + round * @abs(d.ref) + 1e-6)) {
        v.bad += 1;
        if (v.first_bad == null) v.first_bad = .{ b, m, n };
    }
}

/// Every output of the checked batches (`samples` 0), or `samples` random outputs over every batch.
fn verify(w: *const Weight, case: Case, in: *const Input, y: mlx.mlx_array, dt: mlx.mlx_dtype, ol: bat.OutLayout, samples: usize) Verdict {
    var v: Verdict = .{};
    if (samples == 0) {
        for (checked_batches) |b| for (0..in.m) |m| for (0..nOf(case)) |n| checkOne(w, case, in, y, dt, ol, b, m, n, &v);
    } else {
        var prng = std.Random.DefaultPrng.init(4243);
        const r = prng.random();
        for (0..samples) |_| checkOne(w, case, in, y, dt, ol, r.uintLessThan(usize, H), r.uintLessThan(usize, in.m), r.uintLessThan(usize, nOf(case)), &v);
    }
    v.l2 = @sqrt(v.l2);
    return v;
}

fn cfgText(buf: []u8, cfg: Config) []const u8 {
    return std.fmt.bufPrint(buf, "[{s} {d}x{d} sg{d} bk{d} swz{d}{s}]", .{
        if (cfg.mode == 0) "device" else "device-kloop", cfg.bm, cfg.bn, cfg.nsg, cfg.bk, cfg.swz, if (cfg.two) " 2d" else "",
    }) catch "[?]";
}

/// Evaluates and checks `y`; prints one line; the verdict, or null when it did not run.
fn evalCheck(label: []const u8, w: *const Weight, case: Case, in: *const Input, y: mlx.mlx_array, dt: mlx.mlx_dtype, ol: bat.OutLayout, samples: usize) ?Verdict {
    mlx.check(mlx.mlx_array_eval(y)) catch {
        std.debug.print("gpu-nax bmm {s}: FAILED to run (the MLX message above)\n", .{label});
        return null;
    };
    const v = verify(w, case, in, y, dt, ol, samples);
    std.debug.print("gpu-nax bmm {s}: {s} M {d} out {s} {s}: {d} outputs checked, {d} outside the bound, max err {e:.3}, l2 {e:.3} -> {s}\n", .{
        label, @tagName(case), in.m, @tagName(ol), if (dt == .bfloat16) "bf16" else if (dt == .float16) "f16" else "f32", v.n, v.bad, v.worst, v.l2, if (v.bad == 0) "ok" else "FAIL",
    });
    if (v.first_bad) |fb| std.debug.print("gpu-nax bmm {s}:   first miss at batch {d}, row {d}, column {d}\n", .{ label, fb[0], fb[1], fb[2] });
    return v;
}

fn passed(v: ?Verdict) bool {
    return if (v) |x| x.bad == 0 else false;
}

/// See the file comment.
pub fn correctness() !void {
    if (!lib.nax()) return error.SkipZigTest;
    mlx.mlx_set_error_handler(errHandler, null, null);
    const s = mlx.mlx_default_gpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    std.debug.print("gpu-nax bmm: machine {s}\n", .{lib.machine()});
    var w = try Weight.init(s);
    defer w.deinit();
    var ok = true;
    var lb: [128]u8 = undefined;

    const Call = struct { case: Case, wl: bat.WLayout, ol: bat.OutLayout };
    const calls = [_]Call{
        .{ .case = .attend_wk, .wl = .kn, .ol = .bmn }, .{ .case = .w_v, .wl = .nk, .ol = .bmn },        .{ .case = .w_v, .wl = .nk, .ol = .mbn },
        .{ .case = .attend_wk200, .wl = .kn, .ol = .bmn }, .{ .case = .w_v200, .wl = .nk, .ol = .bmn }, .{ .case = .w_v200, .wl = .nk, .ol = .mbn },
    };
    for ([_]usize{ 300, 512 }, 0..) |m, mi| {
        var ins = [2]Input{ try Input.init(.attend_wk, m, 7100 + mi, false, s), try Input.init(.w_v, m, 7200 + mi, false, s) };
        defer for (&ins) |*x| x.deinit();
        for (tune.candidates, 0..) |cfg, ci| {
            if (cfg.split != 1) continue;
            var cb: [64]u8 = undefined;
            const ct = cfgText(&cb, cfg);
            for (calls) |call| {
                const in = &ins[@intFromBool(!isWk(call.case))];
                const wt = w.of(call.case);
                const dt: mlx.mlx_dtype = if (mi == 0) .bfloat16 else .float32;
                const label = std.fmt.bufPrint(&lb, "cfg {d} {s}", .{ ci, ct }) catch "cfg";
                const y = bat.bmmWith(cfg, in.x, wt, call.wl, call.ol, dt, s) catch {
                    std.debug.print("gpu-nax bmm {s}: REFUSED\n", .{label});
                    ok = false;
                    continue;
                };
                defer _ = mlx.mlx_array_free(y);
                ok = passed(evalCheck(label, &w, call.case, in, y, dt, call.ol, 0)) and ok;
            }
        }
    }

    // The table's path: one row, and the last chunk's 4098 rows (sampled), each call against MLX's matmul's distance.
    for ([_]usize{ 1, 4098 }, 0..) |m, mi| {
        var ins = [2]Input{ try Input.init(.attend_wk, m, 7300 + mi, false, s), try Input.init(.w_v, m, 7400 + mi, false, s) };
        defer for (&ins) |*x| x.deinit();
        for (calls) |call| {
            const in = &ins[@intFromBool(!isWk(call.case))];
            const wt = w.of(call.case);
            const samples: usize = if (m == 1) 0 else 4096;
            const y = try bat.bmmBf16(in.x, wt, call.wl, call.ol, .bfloat16, s);
            defer _ = mlx.mlx_array_free(y);
            const v = evalCheck(if (m == 1) "table one row" else "table 4098 rows", &w, call.case, in, y, .bfloat16, call.ol, samples);
            ok = passed(v) and ok;
            if (call.ol == .mbn) continue;
            // MLX's batched matmul on the same views, checked the same way.
            var ym = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(ym);
            if (isWk(call.case)) {
                try mlx.check(mlx.mlx_matmul(&ym, in.x, wt, s));
            } else {
                var wtt = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(wtt);
                try mlx.check(mlx.mlx_transpose_axes(&wtt, wt, &[_]c_int{ 0, 2, 1 }, 3, s));
                try mlx.check(mlx.mlx_matmul(&ym, in.x, wtt, s));
            }
            var ymc = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(ymc);
            try mlx.check(mlx.mlx_contiguous(&ymc, ym, false, s));
            const vm = evalCheck("MLX matmul", &w, call.case, in, ymc, .bfloat16, .bmn, samples);
            if (v != null and vm != null) {
                const close = v.?.l2 <= 1.1 * vm.?.l2 + 1e-12;
                std.debug.print("gpu-nax bmm {s} M {d}: float64 distance (l2) kernel {e:.4} vs MLX {e:.4} -> {s}\n", .{ @tagName(call.case), m, v.?.l2, vm.?.l2, if (close) "ok" else "FAIL (farther than 1.1x MLX's)" });
                ok = close and ok;
            } else ok = false;
        }
    }

    // An f16 output: every call through the table at an edge row count, every output of the checked batches.
    {
        var ins = [2]Input{ try Input.init(.attend_wk, 300, 7600, false, s), try Input.init(.w_v, 300, 7700, false, s) };
        defer for (&ins) |*x| x.deinit();
        for (calls) |call| {
            const in = &ins[@intFromBool(!isWk(call.case))];
            const y = try bat.bmmBf16(in.x, w.of(call.case), call.wl, call.ol, .float16, s);
            defer _ = mlx.mlx_array_free(y);
            ok = passed(evalCheck("table f16 out", &w, call.case, in, y, .float16, call.ol, 0)) and ok;
        }
    }

    // The plants: x's rows one late, and w_k one stacked row late; each checked against the true operands: must miss.
    {
        var real = try Input.init(.attend_wk, 300, 7100, false, s);
        defer real.deinit();
        var late = try Input.init(.attend_wk, 300, 7100, true, s);
        defer late.deinit();
        const yp = try bat.bmmWith(tune.fallback, late.x, w.wk, .kn, .bmn, .bfloat16, s);
        defer _ = mlx.mlx_array_free(yp);
        try mlx.check(mlx.mlx_array_eval(yp));
        const v1 = verify(&w, .attend_wk, &real, yp, .bfloat16, .bmn, 0);
        const yo = try bat.bmmWith(tune.fallback, real.x, w.wk_late, .kn, .bmn, .bfloat16, s);
        defer _ = mlx.mlx_array_free(yo);
        try mlx.check(mlx.mlx_array_eval(yo));
        const v2 = verify(&w, .attend_wk, &real, yo, .bfloat16, .bmn, 0);
        const c1 = v1.bad > v1.n / 2;
        const c2 = v2.bad > v2.n / 2;
        std.debug.print("gpu-nax bmm plant (x rows one late): {d} of {d} outside the bound -> {s}\n", .{ v1.bad, v1.n, if (c1) "caught" else "MISSED" });
        std.debug.print("gpu-nax bmm plant (w_k one stacked row late): {d} of {d} outside the bound -> {s}\n", .{ v2.bad, v2.n, if (c2) "caught" else "MISSED" });
        ok = c1 and c2 and ok;
    }

    // The refusals, by name.
    {
        var in = try Input.init(.w_v, 64, 7500, false, s);
        defer in.deinit();
        const split2: Config = .{ .bm = 128, .bn = 128, .nsg = 8, .split = 2 };
        const why_shape = bat.refusal(tune.fallback, in.x, w.wk, .kn, .bfloat16); // K 512 against w_k's 192
        const why_split = bat.refusal(split2, in.x, w.wv, .nk, .bfloat16);
        const why_out = bat.refusal(tune.fallback, in.x, w.wv, .nk, .int32);
        const why_none = bat.refusal(tune.fallback, in.x, w.wv, .nk, .bfloat16);
        // A row stride past int (an as_strided view over x's own bytes: a view only, never launched).
        var wide = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(wide);
        try mlx.check(mlx.mlx_as_strided(&wide, in.x, &[_]c_int{ H, 64, LAT }, 3, &[_]i64{ LAT, 1 << 31, 1 }, 3, 0, s));
        try mlx.check(mlx.mlx_array_eval(wide));
        const why_stride = bat.refusal(tune.fallback, wide, w.wv, .nk, .bfloat16);
        std.debug.print("gpu-nax bmm refusals: K mismatch: {s}; split-K: {s}; int32 out: {s}; a 2^31 row stride: {s}; a good call: {s}\n", .{
            why_shape orelse "TAKEN", why_split orelse "TAKEN", why_out orelse "TAKEN", why_stride orelse "TAKEN", why_none orelse "taken",
        });
        ok = why_shape != null and why_split != null and why_out != null and why_stride != null and why_none == null and ok;
    }
    try std.testing.expect(ok);
}
