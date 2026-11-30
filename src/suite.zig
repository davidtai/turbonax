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

// ── the block folds (gemmI8Block) ──

const bf64 = @import("w8a8/w8a8_block_f64.zig");

/// One block-format GEMM's operands: random codes, scales and offsets in the oracle's layouts (`bf64.randomQuant`), on
/// the host and as MLX arrays.
const BlockOps = struct {
    f: bf64.Format,
    m: usize,
    n: usize,
    k: usize,
    xq: bf64.Quant,
    wq: bf64.Quant,
    x: mlx.mlx_array,
    w: mlx.mlx_array,
    xs: mlx.mlx_array,
    ws: mlx.mlx_array,
    ox: ?mlx.mlx_array,
    ow: ?mlx.mlx_array,

    fn init(f: bf64.Format, m: usize, n: usize, k: usize, seed: u64) !BlockOps {
        var xq = try bf64.randomQuant(gpa, f, .x, m, k, seed);
        errdefer xq.deinit(gpa);
        var wq = try bf64.randomQuant(gpa, f, .w, n, k, seed + 1);
        errdefer wq.deinit(gpa);
        const nb: c_int = @intCast(k / f.b);
        const mi: c_int = @intCast(m);
        const ni: c_int = @intCast(n);
        var o: BlockOps = .{ .f = f, .m = m, .n = n, .k = k, .xq = xq, .wq = wq, .x = arrays.array(.i8, std.mem.sliceAsBytes(xq.q), m, k), .w = arrays.array(.i8, std.mem.sliceAsBytes(wq.q), n, k), .xs = undefined, .ws = undefined, .ox = null, .ow = null };
        switch (f.scale) {
            .block => {
                o.xs = scales(&xq, &.{ nb, mi }, f.t == .e);
                o.ws = if (f.wrow) scales(&wq, &.{ni}, f.t == .e) else scales(&wq, &.{ nb, ni }, f.t == .e);
            },
            .two => {
                o.xs = scales(&xq, &.{mi}, false);
                o.ws = scales(&wq, &.{ni}, false);
                o.ox = mlx.mlx_array_new_data(xq.o.ptr, &[_]c_int{ nb, mi }, 2, .uint8);
                if (f.uw != 0) o.ow = mlx.mlx_array_new_data(wq.o.ptr, &[_]c_int{ nb, ni }, 2, .uint8);
            },
            .row => return error.NotABlockFormat,
        }
        return o;
    }

    /// A Quant's scales as an MLX array of `shape`: the f32 values, or the e8m0 codes (uint8).
    fn scales(q: *const bf64.Quant, shape: []const c_int, codes: bool) mlx.mlx_array {
        return if (codes)
            mlx.mlx_array_new_data(q.c.ptr, shape.ptr, @intCast(shape.len), .uint8)
        else
            mlx.mlx_array_new_data(q.s.ptr, shape.ptr, @intCast(shape.len), .float32);
    }

    fn deinit(o: *BlockOps) void {
        for ([_]?mlx.mlx_array{ o.x, o.w, o.xs, o.ws, o.ox, o.ow }) |a| if (a) |v| {
            _ = mlx.mlx_array_free(v);
        };
        o.xq.deinit(gpa);
        o.wq.deinit(gpa);
    }

    fn run(o: *const BlockOps, cfg: Config, out: mlx.mlx_dtype, s: mlx.mlx_stream) !mlx.mlx_array {
        return lib.gemmI8Block(o.x, o.w, o.xs, o.ws, o.ox, o.ow, cfg, out, s);
    }
};

fn outOf(dt: mlx.mlx_dtype) bf64.Out {
    return switch (dt) {
        .bfloat16 => .bf16,
        .float16 => .f16,
        else => .f32,
    };
}

/// The checked outputs: every row of a call up to 64 rows, else rows 0 .. 7, every 7th row and the last 70 (the edge
/// tile and the tile before it); every column.
fn blockRowChecked(m: usize, i: usize) bool {
    return m <= 64 or i < 8 or i % 7 == 0 or i + 70 >= m;
}

const BlockTally = struct { n: usize = 0, bad: usize = 0, first_bad: ?[2]usize = null };

/// `y` against the oracle's fold of `xq` and `wq` (format `f`, the kernel's split order), rounded to T: each output
/// must have the oracle's bits. `plant` re-folds with a planted control instead (the check must then miss most outputs).
fn blockTally(f: bf64.Format, xq: *const bf64.Quant, wq: *const bf64.Quant, y: mlx.mlx_array, dt: mlx.mlx_dtype, slices: usize, plant: bf64.Plant) BlockTally {
    var t: BlockTally = .{};
    for (0..xq.rows) |i| {
        if (!blockRowChecked(xq.rows, i)) continue;
        for (0..wq.rows) |j| {
            const want = bf64.roundOut(outOf(dt), bf64.fold(f, xq, i, wq, j, plant, slices).y);
            const got = arrays.outAt(y, dt, i * wq.rows + j);
            t.n += 1;
            if (!(got == want)) {
                t.bad += 1;
                if (t.first_bad == null) t.first_bad = .{ i, j };
            }
        }
    }
    return t;
}

fn blockCfgText(buf: []u8, cfg: Config) []const u8 {
    return std.fmt.bufPrint(buf, "[{s} {d}x{d} sg{d} swz{d}{s} split{d}{s}]", .{
        if (cfg.mode == 3) "layout S" else "layout C", cfg.bm, cfg.bn, cfg.nsg, cfg.swz, if (cfg.two) " 2d" else "", cfg.split, if (cfg.ping) " ping-pong" else "",
    }) catch "[?]";
}

/// The kernel numerics the suite covers: B (F and E) at b 32, 64, 128; B/R (F at 128, E at 64); L (ux 3, uw 2) at b 32,
/// 64, 128 and L with uw = 0 at 128. The rotation is the caller's and does not reach the kernel, so h is b here.
const block_formats = [_]bf64.Format{
    .{ .h = 32, .scale = .block, .b = 32 },
    .{ .h = 64, .scale = .block, .b = 64 },
    .{ .h = 128, .scale = .block, .b = 128 },
    .{ .h = 32, .scale = .block, .t = .e, .b = 32 },
    .{ .h = 64, .scale = .block, .t = .e, .b = 64 },
    .{ .h = 128, .scale = .block, .t = .e, .b = 128 },
    .{ .h = 128, .scale = .block, .b = 128, .wrow = true },
    .{ .h = 64, .scale = .block, .t = .e, .b = 64, .wrow = true },
    .{ .h = 32, .scale = .two, .b = 32, .ux = 3, .uw = 2 },
    .{ .h = 64, .scale = .two, .b = 64, .ux = 3, .uw = 2 },
    .{ .h = 128, .scale = .two, .b = 128, .ux = 3, .uw = 2 },
    .{ .h = 128, .scale = .two, .b = 128, .ux = 5, .uw = 0 },
};

/// gemmI8Block against the oracle's formula of each fold mode (w8a8_block_f64.fold): every block format above on every
/// block candidate (layout C with and without ping-pong and split-K, layout S), on full tiles (256 x 256 x 512), edge
/// tiles (300 x 200 x 2304 on layout C, 300 x 320 x 2304 on layout S: a last tile of 64 columns, as Inkling's w6 8,640
/// and q4 6,592; K 2,304 is Inkling's), Inkling's o (N 2,304, K 3,072) at 8 rows, and a one-row call (1 x 128
/// x 128, whose scale inputs MLX binds `constant`), bf16, f16 and f32 out: every checked output has the oracle's bits
/// (B in the kernel's order: the reference order, or the split's). Combinations a config refuses by name (an odd block
/// count with ping-pong, layout S off 64 columns) are printed and skipped; each format must run on both layouts. The
/// plants must miss most outputs: x's rows one late, B at the next block's scales, L without its shifts. The refusals
/// by name.
pub fn blockCorrectness() !void {
    if (!lib.nax()) return error.SkipZigTest;
    mlx.mlx_set_error_handler(errHandler, null, null);
    const s = mlx.mlx_default_gpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    std.debug.print("gpu-nax block: machine {s}\n", .{lib.machine()});
    var ok = true;
    const Shape = struct { m: usize, n: usize, k: usize, dt: mlx.mlx_dtype, s_only: bool, c_only: bool };
    const shapes = [_]Shape{
        .{ .m = 256, .n = 256, .k = 512, .dt = .float32, .s_only = false, .c_only = false },
        .{ .m = 300, .n = 200, .k = 2304, .dt = .bfloat16, .s_only = false, .c_only = true },
        .{ .m = 300, .n = 320, .k = 2304, .dt = .float16, .s_only = true, .c_only = false },
        .{ .m = 8, .n = 2304, .k = 3072, .dt = .bfloat16, .s_only = false, .c_only = false },
        .{ .m = 1, .n = 128, .k = 128, .dt = .float32, .s_only = false, .c_only = false },
    };
    for (block_formats, 0..) |f, fi| {
        var ran = [2]bool{ false, false };
        var nb_buf: [64]u8 = undefined;
        const fname = f.name(&nb_buf);
        for (shapes, 0..) |sh, si| {
            var o = try BlockOps.init(f, sh.m, sh.n, sh.k, 0x5000 + 16 * fi + si);
            defer o.deinit();
            for (tune.block_candidates) |base| {
                if ((sh.s_only and base.mode != 3) or (sh.c_only and base.mode != 2)) continue;
                const cfg = tune.withFormat(base, f).?;
                var cb: [96]u8 = undefined;
                const ct = blockCfgText(&cb, cfg);
                if (lib.refusalBlock(cfg, o.x, o.w, o.xs, o.ws, o.ox, o.ow, sh.dt)) |why| {
                    std.debug.print("gpu-nax block {s} {s} {d}x{d}x{d}: skipped (refused: {s})\n", .{ fname, ct, sh.m, sh.n, sh.k, why });
                    continue;
                }
                const y = o.run(cfg, sh.dt, s) catch {
                    std.debug.print("gpu-nax block {s} {s} {d}x{d}x{d}: FAILED to launch\n", .{ fname, ct, sh.m, sh.n, sh.k });
                    ok = false;
                    continue;
                };
                defer _ = mlx.mlx_array_free(y);
                mlx.check(mlx.mlx_array_eval(y)) catch {
                    std.debug.print("gpu-nax block {s} {s} {d}x{d}x{d}: FAILED to run (the MLX message above)\n", .{ fname, ct, sh.m, sh.n, sh.k });
                    ok = false;
                    continue;
                };
                const t = blockTally(f, &o.xq, &o.wq, y, sh.dt, @intCast(cfg.split), .none);
                const pass = t.bad == 0 and t.n > 0;
                ran[@intFromBool(cfg.mode == 3)] = ran[@intFromBool(cfg.mode == 3)] or pass;
                std.debug.print("gpu-nax block {s} {s} {d}x{d}x{d} out {s}: {d} outputs checked, {d} without the oracle's bits -> {s}\n", .{ fname, ct, sh.m, sh.n, sh.k, dtName(sh.dt), t.n, t.bad, if (pass) "ok" else "FAIL" });
                if (t.first_bad) |fb| std.debug.print("gpu-nax block {s}:   first miss at ({d}, {d})\n", .{ fname, fb[0], fb[1] });
                ok = pass and ok;
            }
        }
        if (!(ran[0] and ran[1])) {
            std.debug.print("gpu-nax block {s}: did not pass on both layouts (C {}, S {}) -> FAIL\n", .{ fname, ran[0], ran[1] });
            ok = false;
        }
    }
    ok = (try blockPlants(s)) and ok;
    ok = (try blockRefusals()) and ok;
    try std.testing.expect(ok);
}

/// The plants: on a correct output, the check must miss most outputs when the operands or the formula are wrong.
fn blockPlants(s: mlx.mlx_stream) !bool {
    var ok = true;
    const fb: bf64.Format = .{ .h = 128, .scale = .block, .b = 128 };
    const fl: bf64.Format = .{ .h = 128, .scale = .two, .b = 128, .ux = 3, .uw = 2 };
    for ([_]bf64.Format{ fb, fl }) |f| {
        var o = try BlockOps.init(f, 300, 200, 2304, 0x5F00 + f.ux);
        defer o.deinit();
        const cfg = tune.withFormat(tune.block_fallback, f).?;
        // x's rows one late (row i holds row i + 1), checked against the true codes
        const row = o.k;
        const bytes = std.mem.sliceAsBytes(o.xq.q);
        const shifted = try gpa.alloc(u8, bytes.len);
        defer gpa.free(shifted);
        @memcpy(shifted[0 .. shifted.len - row], bytes[row..]);
        @memcpy(shifted[shifted.len - row ..], bytes[0..row]);
        const xp = arrays.array(.i8, shifted, o.m, o.k);
        defer _ = mlx.mlx_array_free(xp);
        const yp = try lib.gemmI8Block(xp, o.w, o.xs, o.ws, o.ox, o.ow, cfg, .float32, s);
        defer _ = mlx.mlx_array_free(yp);
        try mlx.check(mlx.mlx_array_eval(yp));
        const p1 = blockTally(f, &o.xq, &o.wq, yp, .float32, 1, .none);
        // the formula wrong: B at the next block's scales; L without its shifts
        const y = try o.run(cfg, .float32, s);
        defer _ = mlx.mlx_array_free(y);
        try mlx.check(mlx.mlx_array_eval(y));
        const plant: bf64.Plant = if (f.scale == .block) .next_block_scale else .no_shift;
        const p2 = blockTally(f, &o.xq, &o.wq, y, .float32, 1, plant);
        var nb_buf: [64]u8 = undefined;
        const c1 = p1.bad * 2 > p1.n;
        const c2 = p2.bad * 2 > p2.n;
        std.debug.print("gpu-nax block plants {s}: x rows one late {d} of {d} missed -> {s}; {s} {d} of {d} missed -> {s}\n", .{ f.name(&nb_buf), p1.bad, p1.n, if (c1) "caught" else "MISSED", @tagName(plant), p2.bad, p2.n, if (c2) "caught" else "MISSED" });
        ok = c1 and c2 and ok;
    }
    return ok;
}

/// The refusals, by name: K off the block, an odd block count with ping-pong, too many sums a thread, layout S off 128
/// columns, f32 scales on an e8m0 config, L on B's operands, row-major scales, and a good call taken.
fn blockRefusals() !bool {
    const f: bf64.Format = .{ .h = 128, .scale = .block, .b = 128 };
    var o = try BlockOps.init(f, 64, 200, 1152, 0x5E00);
    defer o.deinit();
    const c = tune.withFormat(tune.block_fallback, f).?;
    var ping = c;
    ping.ping = true; // 1152 / 128 = 9 blocks
    var wide = c;
    wide.bm = 128;
    wide.bn = 128;
    wide.nsg = 4; // 128 sums a thread
    var lay_s = c;
    lay_s.mode = 3;
    lay_s.swz = 0;
    var e = c;
    e.e8m0 = true;
    var l = c;
    l.fold = 2;
    const xs_rows = mlx.mlx_array_new_data(o.xq.s.ptr, &[_]c_int{ 64, 9 }, 2, .float32);
    defer _ = mlx.mlx_array_free(xs_rows);
    var kb = c;
    kb.fb = 256;
    const why = [_]?[]const u8{
        lib.refusalBlock(kb, o.x, o.w, o.xs, o.ws, null, null, .bfloat16),
        lib.refusalBlock(ping, o.x, o.w, o.xs, o.ws, null, null, .bfloat16),
        lib.refusalBlock(wide, o.x, o.w, o.xs, o.ws, null, null, .bfloat16),
        lib.refusalBlock(lay_s, o.x, o.w, o.xs, o.ws, null, null, .bfloat16),
        lib.refusalBlock(e, o.x, o.w, o.xs, o.ws, null, null, .bfloat16),
        lib.refusalBlock(l, o.x, o.w, o.xs, o.ws, null, null, .bfloat16),
        lib.refusalBlock(c, o.x, o.w, xs_rows, o.ws, null, null, .bfloat16),
    };
    const good = lib.refusalBlock(c, o.x, o.w, o.xs, o.ws, null, null, .bfloat16);
    const labels = [_][]const u8{ "K-block 256", "ping-pong on 9 blocks", "128 sums a thread", "layout S at N 200 (not a multiple of 64)", "f32 scales on e8m0", "L on B's operands", "row-major xs" };
    var ok = good == null;
    for (why, labels) |w, lbl| {
        std.debug.print("gpu-nax block refusals: {s}: {s}\n", .{ lbl, w orelse "TAKEN" });
        ok = ok and w != null;
    }
    std.debug.print("gpu-nax block refusals: a good call: {s}\n", .{good orelse "taken"});
    return ok;
}

// ── the formats' quantizer (quantizeI8) ──

/// Host rows for the quantizer's test: normal values with one 256-value region 3 times hotter (its place varies by
/// row), a 1000x spike in row 1, a zero K-block in row 2, subnormal and tiny values in row 3, ties in row 4 (values on
/// half steps survive the rotation only unrotated, so the R0 names see them). Every value is a bf16 value, so the
/// bf16 and f32 runs quantize the same values.
fn quantRows(m: usize, k: usize, seed: u64) ![]f32 {
    const v = try gpa.alloc(f32, m * k);
    var prng = std.Random.DefaultPrng.init(seed);
    const r = prng.random();
    for (0..m) |i| for (0..k) |c| {
        const hot = (c / 256) == (i % @max(k / 256, 1));
        v[i * k + c] = host.bf16Value(host.bf16Bits(r.floatNorm(f32) * (if (hot) @as(f32, 3) else 1)));
    };
    if (m > 4) {
        v[1 * k + 17] = 1000;
        @memset(v[2 * k + 128 ..][0..128], 0);
        // bf16 values (the bf16 runs cast the f32 input): the bf16 subnormal 2^-133 and normal values times 1e-30
        for (v[3 * k ..][0..k], 0..) |*x, c| x.* = if (c % 3 == 0) @bitCast(@as(u32, 0x00010000)) else host.bf16Value(host.bf16Bits(x.* * 1e-30));
        for (v[4 * k ..][0..k], 0..) |*x, c| x.* = @as(f32, @floatFromInt(@as(i32, @intCast(c % 255)) - 127)) * 0.5 + 0.25;
    }
    return v;
}

/// The GPU quantizer of `f` (side `side`) on `vals` against `w8a8_block_f64.quantize`: the codes, the scales (or e8m0
/// codes) and L's offsets, every one bit for bit. Returns the count of differing values.
fn quantCheck(f: bf64.Format, side: bf64.Side, vals: []const f32, m: usize, k: usize, as_f32: bool, rotate_ref: bool, s: mlx.mlx_stream) !usize {
    var want = try bf64.quantize(gpa, f, side, vals, m, k, rotate_ref);
    defer want.deinit(gpa);
    const x32 = mlx.mlx_array_new_data(vals.ptr, &[_]c_int{ @intCast(m), @intCast(k) }, 2, .float32);
    defer _ = mlx.mlx_array_free(x32);
    var x = x32;
    var xb = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(xb);
    if (!as_f32) {
        try mlx.check(mlx.mlx_astype(&xb, x32, .bfloat16, s));
        x = xb;
    }
    var got = try lib.quantizeI8(x, f, side, s);
    defer got.deinit();
    try mlx.check(mlx.mlx_array_eval(got.q));
    try mlx.check(mlx.mlx_array_eval(got.s));
    var bad: usize = 0;
    // the codes widened to int32 (the consumer's bindings read no int8 data)
    var q32 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(q32);
    try mlx.check(mlx.mlx_astype(&q32, got.q, .int32, s));
    try mlx.check(mlx.mlx_array_eval(q32));
    const q = (mlx.mlx_array_data_int32(q32) orelse return error.NoHostData)[0 .. m * k];
    for (q, want.q) |a, b| bad += @intFromBool(a != b);
    if (f.t == .e and f.scale != .two) {
        const c = (mlx.mlx_array_data_uint8(got.s) orelse return error.NoHostData)[0..want.c.len];
        for (c, want.c) |a, b| bad += @intFromBool(a != b);
    } else {
        const sc = (mlx.mlx_array_data_float32(got.s) orelse return error.NoHostData)[0..want.s.len];
        for (sc, want.s) |a, b| bad += @intFromBool(@as(u32, @bitCast(a)) != @as(u32, @bitCast(b)));
    }
    if (got.o) |o| {
        try mlx.check(mlx.mlx_array_eval(o));
        const ov = (mlx.mlx_array_data_uint8(o) orelse return error.NoHostData)[0..want.o.len];
        for (ov, want.o) |a, b| bad += @intFromBool(a != b);
    }
    return bad;
}

/// quantizeI8 against the oracle's quantizer, bit for bit: every arm of `w8a8_block_f64.armsFor` at Inkling's K (1,152,
/// 2,304, 3,072) on both sides (a split name's weight side per row, L's weight side at uw), bf16 and f32 input, on rows
/// with uneven blocks, a spike, a zero block, subnormals and ties; one row of K 64. The plant (the reference without
/// its rotation) must differ in most codes. The refusals by name.
pub fn quantCorrectness() !void {
    if (!lib.nax()) return error.SkipZigTest;
    mlx.mlx_set_error_handler(errHandler, null, null);
    const s = mlx.mlx_default_gpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    var ok = true;
    var ab: [32]bf64.Format = undefined;
    for ([_]usize{ 1152, 2304, 3072 }, 0..) |k, ki| {
        const m = 37;
        const vals = try quantRows(m, k, 0x6000 + ki);
        defer gpa.free(vals);
        for (bf64.armsFor(k, false, &ab)) |f| for ([_]bf64.Side{ .x, .w }) |side| for ([_]bool{ false, true }) |as_f32| {
            const bad = try quantCheck(f, side, vals, m, k, as_f32, true, s);
            var nb: [64]u8 = undefined;
            std.debug.print("gpu-nax quant {s} side {s} K {d} {s} in: {d} values differ from the oracle -> {s}\n", .{ f.name(&nb), @tagName(side), k, if (as_f32) "f32" else "bf16", bad, if (bad == 0) "ok" else "FAIL" });
            ok = bad == 0 and ok;
        };
    }
    {
        const one = try quantRows(1, 64, 0x6100);
        defer gpa.free(one);
        const f: bf64.Format = .{ .h = 32, .scale = .block, .b = 32 };
        const bad = try quantCheck(f, .x, one, 1, 64, false, true, s);
        std.debug.print("gpu-nax quant one row K 64: {d} values differ -> {s}\n", .{ bad, if (bad == 0) "ok" else "FAIL" });
        ok = bad == 0 and ok;
    }
    {
        const vals = try quantRows(37, 2304, 0x6200);
        defer gpa.free(vals);
        const f: bf64.Format = .{ .h = 128, .scale = .block, .b = 128 };
        const bad = try quantCheck(f, .x, vals, 37, 2304, false, false, s);
        const caught = bad * 2 > 37 * 2304;
        std.debug.print("gpu-nax quant plant (the reference unrotated): {d} values differ -> {s}\n", .{ bad, if (caught) "caught" else "MISSED" });
        ok = caught and ok;
    }
    {
        const vals = try quantRows(4, 1152, 0x6300);
        defer gpa.free(vals);
        const x = mlx.mlx_array_new_data(vals.ptr, &[_]c_int{ 4, 1152 }, 2, .float32);
        defer _ = mlx.mlx_array_free(x);
        const h256 = lib.refusalQuant(x, .{ .h = 256, .scale = .row });
        const unc = lib.refusalQuant(x, .{ .h = 128, .scale = .two, .b = 128, .unclamped = true });
        const over = lib.refusalQuant(x, .{ .h = 128, .scale = .two, .b = 128, .ux = 6, .uw = 1 });
        const good = lib.refusalQuant(x, .{ .h = 128, .scale = .two, .b = 128, .ux = 4, .uw = 2 });
        std.debug.print("gpu-nax quant refusals: H256 at K 1152: {s}; unclamped L: {s}; ux + uw past U(1152) = 6: {s}; a good call: {s}\n", .{ h256 orelse "TAKEN", unc orelse "TAKEN", over orelse "TAKEN", good orelse "taken" });
        ok = h256 != null and unc != null and over != null and good == null and ok;
    }
    try std.testing.expect(ok);
}
