//! The library GEMM's correctness tests, as functions, so that any consumer's test binary names and runs them (Zig
//! runs the tests of its root module only; src/tests.zig is this package's own root of them).
//!
//! `correctness(kind)`: every candidate config at a full-tile shape and at an edge shape (M and N off every tile),
//! every output checked; the table's path at a wide shape (sampled) and a one-row call; a plant (x's rows one late)
//! that the check must catch; the refusals. int8: with unit scales the f32 outputs are the int32 sums, exactly; with
//! random scales each output is within one unit in the last place of its type of T(float(sum) * xs * ws) computed on
//! the CPU in f32 (the count of bit-exact ones printed). bf16: within 1e-3 of the sum of the terms' magnitudes, plus
//! the output type's rounding, of the float64 product.
//!
//! Benches are not here: a consumer times the kernels with its own bench harness.

const std = @import("std");
const sdk = @import("sdk");
const mlx = sdk.mlx;
const lib = @import("root.zig");
const host = @import("host.zig");
const arrays = @import("arrays.zig");
const tune = @import("tune.zig");

const Kind = tune.Kind;
const Config = tune.Config;
const gpa = std.heap.c_allocator;

fn errHandler(text: [*:0]const u8, _: ?*anyopaque) callconv(.c) void {
    std.debug.print("[mlx] {s}\n", .{std.mem.span(text)});
}

/// One GEMM's operands, on the host and as MLX arrays.
const Ops = struct {
    kind: Kind,
    m: usize,
    n: usize,
    k: usize,
    xh: []u8,
    wh: []u8,
    xsh: []f32,
    wsh: []f32,
    x: mlx.mlx_array,
    w: mlx.mlx_array,
    xs: ?mlx.mlx_array,
    ws: ?mlx.mlx_array,

    /// Random operands: int8 values from -127 to 127 and scales in [0.5, 1.5) / 128 (all 1 with `unit`); normal bf16.
    fn init(kind: Kind, m: usize, n: usize, k: usize, seed: u64, unit: bool) !Ops {
        const e: host.Elem = if (kind == .int8) .i8 else .bf16;
        const xh = try gpa.alloc(u8, host.sizeOf(e, m, k));
        errdefer gpa.free(xh);
        const wh = try gpa.alloc(u8, host.sizeOf(e, n, k));
        errdefer gpa.free(wh);
        host.fill(e, xh, seed);
        host.fill(e, wh, seed + 1);
        const xsh = try gpa.alloc(f32, m);
        errdefer gpa.free(xsh);
        const wsh = try gpa.alloc(f32, n);
        errdefer gpa.free(wsh);
        if (unit) {
            @memset(xsh, 1);
            @memset(wsh, 1);
        } else {
            host.fillF32(xsh, seed + 2, 0.5 / 128.0, 1.0 / 128.0);
            host.fillF32(wsh, seed + 3, 0.5 / 128.0, 1.0 / 128.0);
        }
        return .{
            .kind = kind,
            .m = m,
            .n = n,
            .k = k,
            .xh = xh,
            .wh = wh,
            .xsh = xsh,
            .wsh = wsh,
            .x = arrays.array(e, xh, m, k),
            .w = arrays.array(e, wh, n, k),
            .xs = if (kind == .int8) arrays.vector(xsh) else null,
            .ws = if (kind == .int8) arrays.vector(wsh) else null,
        };
    }

    fn deinit(o: *Ops) void {
        _ = mlx.mlx_array_free(o.x);
        _ = mlx.mlx_array_free(o.w);
        if (o.xs) |a| _ = mlx.mlx_array_free(a);
        if (o.ws) |a| _ = mlx.mlx_array_free(a);
        gpa.free(o.xh);
        gpa.free(o.wh);
        gpa.free(o.xsh);
        gpa.free(o.wsh);
    }

    fn run(o: *const Ops, cfg: Config, out: mlx.mlx_dtype, s: mlx.mlx_stream) !mlx.mlx_array {
        return lib.gemmWith(o.kind, cfg, o.x, o.w, o.xs, o.ws, out, s);
    }
};

const Verdict = struct { n: usize = 0, bad: usize = 0, exact: usize = 0, first_bad: ?[2]usize = null };

/// Output (i, j) of `y` (evaluated, type `dt`) against the host reference of `o`.
fn checkOne(o: *const Ops, y: mlx.mlx_array, dt: mlx.mlx_dtype, i: usize, j: usize, v: *Verdict) void {
    const got = arrays.outAt(y, dt, i * o.n + j);
    var good: bool = undefined;
    var exact: bool = undefined;
    if (o.kind == .int8) {
        const sum = host.sumI8(o.xh, o.wh, o.k, i, j);
        const want32: f32 = @as(f32, @floatFromInt(sum)) * o.xsh[i] * o.wsh[j];
        const want = arrays.roundTo(dt, want32);
        exact = got == want;
        good = @abs(got - want) <= arrays.relUlp(dt) * @abs(want) + 1e-30;
    } else {
        const d = host.dotBf16(o.xh, o.wh, o.k, i, j);
        const out_round: f64 = if (dt == .float32) 0 else arrays.relUlp(dt) / 2;
        exact = got == arrays.roundTo(dt, @floatCast(d.ref));
        good = @abs(got - d.ref) <= 1e-3 * d.mag + out_round * @abs(d.ref) + 1e-6;
    }
    v.n += 1;
    if (exact) v.exact += 1;
    if (!good) {
        v.bad += 1;
        if (v.first_bad == null) v.first_bad = .{ i, j };
    }
}

/// Every output (`all`) or `samples` random ones.
fn verify(o: *const Ops, y: mlx.mlx_array, dt: mlx.mlx_dtype, all: bool, samples: usize, seed: u64) Verdict {
    var v: Verdict = .{};
    if (all) {
        for (0..o.m) |i| for (0..o.n) |j| checkOne(o, y, dt, i, j, &v);
    } else {
        var prng = std.Random.DefaultPrng.init(seed);
        const r = prng.random();
        for (0..samples) |_| checkOne(o, y, dt, r.uintLessThan(usize, o.m), r.uintLessThan(usize, o.n), &v);
    }
    return v;
}

fn cfgText(buf: []u8, cfg: Config) []const u8 {
    return std.fmt.bufPrint(buf, "[{s} {d}x{d} sg{d} bk{d} swz{d}{s} split{d}]", .{
        if (cfg.mode == 0) "device" else "device-kloop", cfg.bm, cfg.bn, cfg.nsg, cfg.bk, cfg.swz, if (cfg.two) " 2d" else "", cfg.split,
    }) catch "[?]";
}

fn dtName(dt: mlx.mlx_dtype) []const u8 {
    return switch (dt) {
        .bfloat16 => "bf16",
        .float16 => "f16",
        else => "f32",
    };
}

/// Evaluates `y` and checks it; prints one line; true if it passed.
fn evalCheck(label: []const u8, o: *const Ops, y: mlx.mlx_array, dt: mlx.mlx_dtype, all: bool, samples: usize, want_exact: bool) bool {
    mlx.check(mlx.mlx_array_eval(y)) catch {
        std.debug.print("gpu-nax correct {s}: FAILED to run (the MLX message above)\n", .{label});
        return false;
    };
    const v = verify(o, y, dt, all, samples, 4242);
    const pass = v.bad == 0 and (!want_exact or v.exact == v.n);
    std.debug.print("gpu-nax correct {s}: {d}x{d}x{d} out {s}: {d} outputs checked, {d} bit-exact, {d} outside the bound{s} -> {s}\n", .{
        label, o.m, o.n, o.k, dtName(dt), v.n, v.exact, v.bad, if (want_exact) " (exact required)" else "", if (pass) "ok" else "FAIL",
    });
    if (v.first_bad) |fb| std.debug.print("gpu-nax correct {s}:   first miss at ({d}, {d})\n", .{ label, fb[0], fb[1] });
    return pass;
}

/// See the file comment.
pub fn correctness(kind: Kind) !void {
    if (!lib.nax()) return error.SkipZigTest;
    mlx.mlx_set_error_handler(errHandler, null, null);
    const s = mlx.mlx_default_gpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    std.debug.print("gpu-nax correct {s}: machine {s}\n", .{ @tagName(kind), lib.machine() });
    var ok = true;
    var full = try Ops.init(kind, 512, 256, 512, 100, kind == .int8);
    defer full.deinit();
    var edge = try Ops.init(kind, 300, 200, 1024, 200, false);
    defer edge.deinit();
    var lb: [96]u8 = undefined;
    for (tune.candidates, 0..) |cfg, ci| {
        var cb: [64]u8 = undefined;
        const ct = cfgText(&cb, cfg);
        const y1 = full.run(cfg, .float32, s) catch {
            std.debug.print("gpu-nax correct cfg {d} {s}: REFUSED\n", .{ ci, ct });
            ok = false;
            continue;
        };
        ok = evalCheck(std.fmt.bufPrint(&lb, "cfg {d} {s} full tiles", .{ ci, ct }) catch "cfg", &full, y1, .float32, true, 0, kind == .int8) and ok;
        _ = mlx.mlx_array_free(y1);
        const y2 = edge.run(cfg, .bfloat16, s) catch {
            std.debug.print("gpu-nax correct cfg {d} {s} edge tiles: REFUSED\n", .{ ci, ct });
            ok = false;
            continue;
        };
        ok = evalCheck(std.fmt.bufPrint(&lb, "cfg {d} {s} edge tiles", .{ ci, ct }) catch "cfg", &edge, y2, .bfloat16, true, 0, false) and ok;
        _ = mlx.mlx_array_free(y2);
    }

    // The table's path: a wide call (kv_a-like: N off the tiles) sampled, and a one-row call in full.
    var wide = try Ops.init(kind, 1536, 576, 6144, 300, false);
    defer wide.deinit();
    const yw = if (kind == .int8) try lib.gemmI8(wide.x, wide.xs.?, wide.w, wide.ws.?, .bfloat16, s) else try lib.gemmBf16(wide.x, wide.w, .bfloat16, s);
    ok = evalCheck("table 1536 rows", &wide, yw, .bfloat16, false, 256, false) and ok;
    _ = mlx.mlx_array_free(yw);
    var one = try Ops.init(kind, 1, 128, 64, 400, false);
    defer one.deinit();
    const y1r = if (kind == .int8) try lib.gemmI8(one.x, one.xs.?, one.w, one.ws.?, .float32, s) else try lib.gemmBf16(one.x, one.w, .float32, s);
    ok = evalCheck("table one row", &one, y1r, .float32, true, 0, false) and ok;
    _ = mlx.mlx_array_free(y1r);

    // The plant: x's rows one late (row i holds row i + 1), checked against the true operands: the check must miss.
    {
        const e: host.Elem = if (kind == .int8) .i8 else .bf16;
        const row = host.sizeOf(e, 1, edge.k);
        const shifted = try gpa.alloc(u8, edge.xh.len);
        defer gpa.free(shifted);
        @memcpy(shifted[0 .. shifted.len - row], edge.xh[row..]);
        @memcpy(shifted[shifted.len - row ..], edge.xh[0..row]);
        const xp = arrays.array(e, shifted, edge.m, edge.k);
        defer _ = mlx.mlx_array_free(xp);
        const yp = try lib.gemmWith(kind, tune.fallback, xp, edge.w, edge.xs, edge.ws, .bfloat16, s);
        defer _ = mlx.mlx_array_free(yp);
        try mlx.check(mlx.mlx_array_eval(yp));
        const v = verify(&edge, yp, .bfloat16, true, 0, 0);
        const caught = v.bad > v.n / 2;
        std.debug.print("gpu-nax correct plant (x rows one late): {d} of {d} outputs outside the bound -> {s}\n", .{ v.bad, v.n, if (caught) "caught" else "MISSED" });
        ok = caught and ok;
    }

    // The refusals, by name.
    {
        var bad = try Ops.init(kind, 64, 128, 128, 500, false);
        defer bad.deinit();
        const short = arrays.array(if (kind == .int8) .i8 else .bf16, bad.xh[0..host.sizeOf(if (kind == .int8) .i8 else .bf16, 64, 100)], 64, 100);
        defer _ = mlx.mlx_array_free(short);
        const why_k = lib.refusal(kind, tune.fallback, short, short, bad.xs, bad.ws, .bfloat16);
        const why_out = lib.refusal(kind, tune.fallback, bad.x, bad.w, bad.xs, bad.ws, .int32);
        const why_scale = if (kind == .int8) lib.refusal(kind, tune.fallback, bad.x, bad.w, bad.ws, bad.ws, .bfloat16) else "n/a";
        const why_none = lib.refusal(kind, tune.fallback, bad.x, bad.w, bad.xs, bad.ws, .bfloat16);
        std.debug.print("gpu-nax correct refusals: K 100: {s}; int32 out: {s}; scales: {s}; a good call: {s}\n", .{
            why_k orelse "TAKEN", why_out orelse "TAKEN", why_scale orelse "TAKEN", why_none orelse "taken",
        });
        ok = why_k != null and why_out != null and why_scale != null and why_none == null and ok;
    }
    try std.testing.expect(ok);
}

/// The w8a8 tile (src/w8a8/) against the library's int8 GEMM: the same bits at DeepSeek-V4.1's PF_INT8 reductions
/// (K 1280, 2304, 5120, 8192) on both of its tile heights (rows below and from 8,192), edges off every tile, and every
/// output within the int8 bound of the host reference; the plant (x's rows one late) misses.
pub fn w8a8MatchesGemmI8() !void {
    if (!lib.nax()) return error.SkipZigTest;
    mlx.mlx_set_error_handler(errHandler, null, null);
    const s = mlx.mlx_default_gpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    var ok = true;
    const shapes = [_][3]usize{ .{ 300, 192, 1280 }, .{ 129, 256, 5120 }, .{ 1500, 64, 2304 }, .{ 8200, 128, 8192 } };
    for (shapes, 0..) |sh, si| {
        var o = try Ops.init(.int8, sh[0], sh[1], sh[2], 600 + si, false);
        defer o.deinit();
        for ([_]mlx.mlx_dtype{ .bfloat16, .float32 }) |dt| {
            const tile = try lib.w8a8.gemm(o.x, o.xs.?, o.w, o.ws.?, dt, false, s);
            defer _ = mlx.mlx_array_free(tile);
            const ref = try lib.gemmI8(o.x, o.xs.?, o.w, o.ws.?, dt, s);
            defer _ = mlx.mlx_array_free(ref);
            var eq = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(eq);
            try mlx.check(mlx.mlx_array_equal(&eq, tile, ref, false, s));
            try mlx.check(mlx.mlx_array_eval(eq));
            var same = false;
            try mlx.check(mlx.mlx_array_item_bool(&same, eq));
            var lb: [64]u8 = undefined;
            const label = std.fmt.bufPrint(&lb, "w8a8 tile {d} rows", .{sh[0]}) catch "w8a8 tile";
            const checked = evalCheck(label, &o, tile, dt, sh[0] < 2048, 512, false);
            std.debug.print("gpu-nax w8a8 tile {d}x{d}x{d} out {s}: the same bits as gemmI8 -> {s}\n", .{ sh[0], sh[1], sh[2], dtName(dt), if (same) "yes" else "NO" });
            ok = same and checked and ok;
        }
    }
    // The plant: x's rows one late, checked against the true operands.
    var p = try Ops.init(.int8, 300, 192, 1280, 700, false);
    defer p.deinit();
    const row = host.sizeOf(.i8, 1, p.k);
    const shifted = try gpa.alloc(u8, p.xh.len);
    defer gpa.free(shifted);
    @memcpy(shifted[0 .. shifted.len - row], p.xh[row..]);
    @memcpy(shifted[shifted.len - row ..], p.xh[0..row]);
    const xp = arrays.array(.i8, shifted, p.m, p.k);
    defer _ = mlx.mlx_array_free(xp);
    const yp = try lib.w8a8.gemm(xp, p.xs.?, p.w, p.ws.?, .bfloat16, false, s);
    defer _ = mlx.mlx_array_free(yp);
    try mlx.check(mlx.mlx_array_eval(yp));
    const v = verify(&p, yp, .bfloat16, true, 0, 0);
    const caught = v.bad > v.n / 2;
    std.debug.print("gpu-nax w8a8 tile plant (x rows one late): {d} of {d} outside the bound -> {s}\n", .{ v.bad, v.n, if (caught) "caught" else "MISSED" });
    try std.testing.expect(ok and caught);
}
