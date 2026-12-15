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
    // The last runs through a tuned row (DeepSeek-V4.1's wq_a+wkv, N 1,792, K 5,120, from 2,048 rows).
    const shapes = [_][3]usize{ .{ 300, 192, 1280 }, .{ 129, 256, 5120 }, .{ 1500, 64, 2304 }, .{ 8200, 128, 8192 }, .{ 2048, 1792, 5120 } };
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

/// One block-format GEMM's operands: random codes and f32 scales in the oracle's layouts (`bf64.randomQuant`), on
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

    fn init(f: bf64.Format, m: usize, n: usize, k: usize, seed: u64) !BlockOps {
        if (f.scale != .block) return error.NotABlockFormat;
        var xq = try bf64.randomQuant(gpa, f, .x, m, k, seed);
        errdefer xq.deinit(gpa);
        var wq = try bf64.randomQuant(gpa, f, .w, n, k, seed + 1);
        errdefer wq.deinit(gpa);
        const nb: c_int = @intCast(k / f.b);
        const mi: c_int = @intCast(m);
        const ni: c_int = @intCast(n);
        return .{
            .f = f,
            .m = m,
            .n = n,
            .k = k,
            .xq = xq,
            .wq = wq,
            .x = arrays.array(.i8, std.mem.sliceAsBytes(xq.q), m, k),
            .w = arrays.array(.i8, std.mem.sliceAsBytes(wq.q), n, k),
            .xs = scales(&xq, &.{ nb, mi }),
            .ws = if (f.wrow) scales(&wq, &.{ni}) else scales(&wq, &.{ nb, ni }),
        };
    }

    fn scales(q: *const bf64.Quant, shape: []const c_int) mlx.mlx_array {
        return mlx.mlx_array_new_data(q.s.ptr, shape.ptr, @intCast(shape.len), .float32);
    }

    fn deinit(o: *BlockOps) void {
        for ([_]mlx.mlx_array{ o.x, o.w, o.xs, o.ws }) |v| _ = mlx.mlx_array_free(v);
        o.xq.deinit(gpa);
        o.wq.deinit(gpa);
    }

    fn run(o: *const BlockOps, cfg: Config, out: mlx.mlx_dtype, s: mlx.mlx_stream) !mlx.mlx_array {
        return lib.gemmI8Block(o.x, o.w, o.xs, o.ws, cfg, out, s);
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
    return std.fmt.bufPrint(buf, "[{s} {d}x{d} sg{d} swz{d}{s} split{d}]", .{
        if (cfg.mode == 3) "layout S" else "layout C", cfg.bm, cfg.bn, cfg.nsg, cfg.swz, if (cfg.two) " 2d" else "", cfg.split,
    }) catch "[?]";
}

/// The kernel numerics the suite covers: HINT8 (`I8-H256-B256F`), B at b 32, 64, 128, and B/R at b 128 and 256.
/// The rotation is the caller's and does not reach the kernel, so h is b here.
const block_formats = [_]bf64.Format{
    .{ .h = 32, .scale = .block, .b = 32 },
    .{ .h = 64, .scale = .block, .b = 64 },
    .{ .h = 128, .scale = .block, .b = 128 },
    .{ .h = 256, .scale = .block, .b = 256 },
    .{ .h = 128, .scale = .block, .b = 128, .wrow = true },
    .{ .h = 256, .scale = .block, .b = 256, .wrow = true },
};

/// gemmI8Block against the oracle's formula (w8a8_block_f64.fold): HINT8 (B256F) and every block format above on every
/// block candidate (layout C including 128 x 64 sg8 and split-K, layout S), on full tiles (256 x 256 x 512), edge tiles
/// (300 x 200 x 2304 on layout C, 300 x 320 x 2304 on layout S: a last tile of 64 columns, as Inkling's w6 8,640 and q4
/// 6,592; K 2,304 is Inkling's), Inkling's o (N 2,304, K 3,072) at 8 rows, and a one-row call (1 x 128 x 256, whose
/// scale inputs MLX binds `constant`), bf16, f16 and f32 out: every checked output has the oracle's bits (in the
/// reference order, or the split's). Combinations a config refuses by name (K / split off the block, layout S off 64
/// columns) are printed and skipped; each format must run on both layouts. The plants must miss most outputs: x's rows
/// one late and B at the next block's scales. The refusals by name.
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
        .{ .m = 1, .n = 128, .k = 256, .dt = .float32, .s_only = false, .c_only = false },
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
                if (lib.refusalBlock(cfg, o.x, o.w, o.xs, o.ws, sh.dt)) |why| {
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
    const h8 = bf64.Format.hint8(2304).?;
    const fwr: bf64.Format = .{ .h = 128, .scale = .block, .b = 128, .wrow = true };
    for ([_]bf64.Format{ h8, fwr }, 0..) |f, pi| {
        var o = try BlockOps.init(f, 300, 200, 2304, 0x5F00 + pi);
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
        const yp = try lib.gemmI8Block(xp, o.w, o.xs, o.ws, cfg, .float32, s);
        defer _ = mlx.mlx_array_free(yp);
        try mlx.check(mlx.mlx_array_eval(yp));
        const p1 = blockTally(f, &o.xq, &o.wq, yp, .float32, 1, .none);
        // the formula wrong: B at the next block's scales
        const y = try o.run(cfg, .float32, s);
        defer _ = mlx.mlx_array_free(y);
        try mlx.check(mlx.mlx_array_eval(y));
        const p2 = blockTally(f, &o.xq, &o.wq, y, .float32, 1, .next_block_scale);
        var nb_buf: [64]u8 = undefined;
        const c1 = p1.bad * 2 > p1.n;
        const c2 = p2.bad * 2 > p2.n;
        std.debug.print("gpu-nax block plants {s}: x rows one late {d} of {d} missed -> {s}; next_block_scale {d} of {d} missed -> {s}\n", .{ f.name(&nb_buf), p1.bad, p1.n, if (c1) "caught" else "MISSED", p2.bad, p2.n, if (c2) "caught" else "MISSED" });
        ok = c1 and c2 and ok;
    }
    return ok;
}

/// The refusals, by name: K-block 512, K / split off the block, too many sums a thread, layout S off 64 columns,
/// wrong fold id, row-major scales, and a good HINT8 call taken.
fn blockRefusals() !bool {
    const f = bf64.Format.hint8(1152).?; // I8-H128-B128F
    var o = try BlockOps.init(f, 64, 200, 1152, 0x5E00);
    defer o.deinit();
    const c = tune.withFormat(tune.block_fallback, f).?;
    var bad_split = c;
    bad_split.split = 2; // 1152 / 2 = 576, not a multiple of 128
    var wide = c;
    wide.bm = 128;
    wide.bn = 128;
    wide.nsg = 4; // 128 sums a thread
    var lay_s = c;
    lay_s.mode = 3;
    lay_s.bm = 64;
    lay_s.bn = 128;
    lay_s.nsg = 8;
    lay_s.swz = 0;
    var bad_fold = c;
    bad_fold.fold = 2;
    const xs_rows = mlx.mlx_array_new_data(o.xq.s.ptr, &[_]c_int{ 64, 9 }, 2, .float32);
    defer _ = mlx.mlx_array_free(xs_rows);
    var kb = c;
    kb.fb = 512;
    const why = [_]?[]const u8{
        lib.refusalBlock(kb, o.x, o.w, o.xs, o.ws, .bfloat16),
        lib.refusalBlock(bad_split, o.x, o.w, o.xs, o.ws, .bfloat16),
        lib.refusalBlock(wide, o.x, o.w, o.xs, o.ws, .bfloat16),
        lib.refusalBlock(lay_s, o.x, o.w, o.xs, o.ws, .bfloat16),
        lib.refusalBlock(bad_fold, o.x, o.w, o.xs, o.ws, .bfloat16),
        lib.refusalBlock(c, o.x, o.w, xs_rows, o.ws, .bfloat16),
    };
    var o256 = try BlockOps.init(bf64.Format.hint8(2304).?, 64, 200, 2304, 0x5E10);
    defer o256.deinit();
    const c256 = tune.withFormat(tune.block_fallback, bf64.Format.hint8(2304).?).?;
    const good128 = lib.refusalBlock(c, o.x, o.w, o.xs, o.ws, .bfloat16);
    const good256 = lib.refusalBlock(c256, o256.x, o256.w, o256.xs, o256.ws, .bfloat16);
    const labels = [_][]const u8{ "K-block 512", "K / split off K-block", "128 sums a thread", "layout S at N 200 (not a multiple of 64)", "fold 2", "row-major xs" };
    var ok = good128 == null and good256 == null;
    for (why, labels) |w, lbl| {
        std.debug.print("gpu-nax block refusals: {s}: {s}\n", .{ lbl, w orelse "TAKEN" });
        ok = ok and w != null;
    }
    std.debug.print("gpu-nax block refusals: HINT8(1152): {s}; HINT8(2304): {s}\n", .{ good128 orelse "taken", good256 orelse "taken" });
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
        @memset(v[2 * k + 128 ..][0..@min(256, k - 128)], 0);
        // bf16 values (the bf16 runs cast the f32 input): the bf16 subnormal 2^-133 and normal values times 1e-30
        for (v[3 * k ..][0..k], 0..) |*x, c| x.* = if (c % 3 == 0) @bitCast(@as(u32, 0x00010000)) else host.bf16Value(host.bf16Bits(x.* * 1e-30));
        for (v[4 * k ..][0..k], 0..) |*x, c| x.* = @as(f32, @floatFromInt(@as(i32, @intCast(c % 255)) - 127)) * 0.5 + 0.25;
    }
    return v;
}

/// The GPU quantizer of `f` (side `side`) on `vals` against `w8a8_block_f64.quantize`: the codes and f32 scales,
/// every one bit for bit. Returns the count of differing values.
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
    const sc = (mlx.mlx_array_data_float32(got.s) orelse return error.NoHostData)[0..want.s.len];
    for (sc, want.s) |a, b| bad += @intFromBool(@as(u32, @bitCast(a)) != @as(u32, @bitCast(b)));
    return bad;
}

/// quantizeI8 against the oracle's quantizer, bit for bit: every arm of `w8a8_block_f64.armsFor` (including HINT8 =
/// `I8-H256-B256F` where 256 | K) at Inkling's K (1,152, 2,304, 3,072) on both sides (a split name's weight side per
/// row), bf16 and f32 input, on rows with uneven blocks, a spike, a zero block, subnormals and ties; one row of K 64
/// (`Format.hint8(64)` = `I8-H64-RF`). The plant (the reference without its rotation) must differ in most codes. The
/// refusals by name.
pub fn quantCorrectness() !void {
    if (!lib.nax()) return error.SkipZigTest;
    mlx.mlx_set_error_handler(errHandler, null, null);
    const s = mlx.mlx_default_gpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    var ok = true;
    var ab: [16]bf64.Format = undefined;
    for ([_]usize{ 1152, 2304, 3072 }, 0..) |k, ki| {
        const m = 37;
        const vals = try quantRows(m, k, 0x6000 + ki);
        defer gpa.free(vals);
        for (bf64.armsFor(k, &ab)) |f| for ([_]bf64.Side{ .x, .w }) |side| for ([_]bool{ false, true }) |as_f32| {
            const bad = try quantCheck(f, side, vals, m, k, as_f32, true, s);
            var nb: [64]u8 = undefined;
            std.debug.print("gpu-nax quant {s} side {s} K {d} {s} in: {d} values differ from the oracle -> {s}\n", .{ f.name(&nb), @tagName(side), k, if (as_f32) "f32" else "bf16", bad, if (bad == 0) "ok" else "FAIL" });
            ok = bad == 0 and ok;
        };
    }
    {
        const one = try quantRows(1, 64, 0x6100);
        defer gpa.free(one);
        const f = bf64.Format.hint8(64).?; // I8-H64-RF (layer width <= 256)
        const bad = try quantCheck(f, .x, one, 1, 64, false, true, s);
        std.debug.print("gpu-nax quant HINT8(64) one row K 64: {d} values differ -> {s}\n", .{ bad, if (bad == 0) "ok" else "FAIL" });
        ok = bad == 0 and ok;
    }
    {
        const vals = try quantRows(37, 2304, 0x6200);
        defer gpa.free(vals);
        const f = bf64.Format.hint8(2304).?; // I8-H256-B256F
        const bad = try quantCheck(f, .x, vals, 37, 2304, false, false, s);
        const caught = bad * 2 > 37 * 2304;
        std.debug.print("gpu-nax quant plant (HINT8(2304) vs unrotated reference): {d} values differ -> {s}\n", .{ bad, if (caught) "caught" else "MISSED" });
        ok = caught and ok;
    }
    {
        const vals = try quantRows(4, 1152, 0x6300);
        defer gpa.free(vals);
        const x = mlx.mlx_array_new_data(vals.ptr, &[_]c_int{ 4, 1152 }, 2, .float32);
        defer _ = mlx.mlx_array_free(x);
        const h256 = lib.refusalQuant(x, .{ .h = 256, .scale = .row });
        const b256 = lib.refusalQuant(x, .{ .h = 128, .scale = .block, .b = 256 });
        const h512 = lib.refusalQuant(x, .{ .h = 512, .scale = .row });
        const good = lib.refusalQuant(x, bf64.Format.hint8(1152).?);
        std.debug.print("gpu-nax quant refusals: H256 at K 1152: {s}; B256 at K 1152: {s}; H512: {s}; HINT8(1152): {s}\n", .{ h256 orelse "TAKEN", b256 orelse "TAKEN", h512 orelse "TAKEN", good orelse "taken" });
        ok = h256 != null and b256 != null and h512 != null and good == null and ok;
    }
    try std.testing.expect(ok);
}

/// A kernel on the reference header (`w8a8/rq.metal`) the way a consumer's row kernel calls it: a threadgroup a row, a
/// SIMD group a block of 256, each lane 8 contiguous values times the sign of its column, then `msv_rq_rotate`,
/// `msv_rq_row_amax`, `msv_rq_scale` and `msv_rq_store`. Inputs x [M, K] f32; outputs q [M, K] int8 and s [M] f32.
const rq_ref_source =
    \\constexpr int NB = K / 256;
    \\threadgroup float tg_max[NB];
    \\const uint m = threadgroup_position_in_grid.x;
    \\const uint sg = simdgroup_index_in_threadgroup;
    \\const uint lane = thread_index_in_simdgroup;
    \\const uint k0 = sg * 256u + lane * 8u;
    \\float v[8];
    \\for (int p = 0; p < 8; p++) v[p] = x[size_t(m) * K + k0 + p] * msv_rq_sign(k0 + p);
    \\const float am = msv_rq_rotate(v, lane);
    \\const float amax = msv_rq_row_amax(am, tg_max, sg, lane, uint(NB));
    \\const float sc = msv_rq_scale(amax);
    \\msv_rq_store(v, sc, q + size_t(m) * K + k0);
    \\if (sg == 0u && lane == 0u) s[m] = sc;
;

fn rqReference(x: mlx.mlx_array, s: mlx.mlx_stream) !lib.QuantI8 {
    const sh = mlx.getShape(x);
    const m = sh[0];
    const k = sh[1];
    const names = [_][*:0]const u8{"x"};
    const outs = [_][*:0]const u8{ "q", "s" };
    const iv = mlx.mlx_vector_string_new_data(&names, names.len);
    defer _ = mlx.mlx_vector_string_free(iv);
    const ov_names = mlx.mlx_vector_string_new_data(&outs, outs.len);
    defer _ = mlx.mlx_vector_string_free(ov_names);
    const kern = mlx.mlx_fast_metal_kernel_new("turbonax_rq_reference_test", iv, ov_names, rq_ref_source, lib.RQ_HEADER, true, false);
    if (kern.ctx == null) return error.TurboNaxKernelRefused;
    defer _ = mlx.mlx_fast_metal_kernel_free(kern);
    const c = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(c);
    const qsh = [_]c_int{ m, k };
    const ssh = [_]c_int{m};
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &qsh, qsh.len, .int8));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &ssh, ssh.len, .float32));
    const nb = @divExact(k, 256);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, m * nb * 32, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, nb * 32, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "K", k));
    const ins = [1]mlx.mlx_array{x};
    const in_v = mlx.mlx_vector_array_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_array_free(in_v);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, kern, in_v, c, s));
    var out: lib.QuantI8 = .{ .q = mlx.mlx_array_new(), .s = mlx.mlx_array_new() };
    try mlx.check(mlx.mlx_vector_array_get(&out.q, ov, 0));
    try mlx.check(mlx.mlx_vector_array_get(&out.s, ov, 1));
    return out;
}

/// The count of codes and scales (bit patterns) where `a` and `b` differ, over [m, k] codes and m row scales.
fn quantDiff(a: *const lib.QuantI8, b: *const lib.QuantI8, m: usize, k: usize, s: mlx.mlx_stream) !usize {
    var bad: usize = 0;
    var qa = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(qa);
    var qb = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(qb);
    try mlx.check(mlx.mlx_astype(&qa, a.q, .int32, s));
    try mlx.check(mlx.mlx_astype(&qb, b.q, .int32, s));
    try mlx.check(mlx.mlx_array_eval(qa));
    try mlx.check(mlx.mlx_array_eval(qb));
    try mlx.check(mlx.mlx_array_eval(a.s));
    try mlx.check(mlx.mlx_array_eval(b.s));
    const xa = (mlx.mlx_array_data_int32(qa) orelse return error.NoHostData)[0 .. m * k];
    const xb = (mlx.mlx_array_data_int32(qb) orelse return error.NoHostData)[0 .. m * k];
    for (xa, xb) |u, v| bad += @intFromBool(u != v);
    const sa = (mlx.mlx_array_data_float32(a.s) orelse return error.NoHostData)[0..m];
    const sb = (mlx.mlx_array_data_float32(b.s) orelse return error.NoHostData)[0..m];
    for (sa, sb) |u, v| bad += @intFromBool(@as(u32, @bitCast(u)) != @as(u32, @bitCast(v)));
    return bad;
}

/// The reference HINT8 row quantizer (`RQ_HEADER`, src/w8a8/rq.metal) binds TurboNAX's other copies of the format,
/// bit for bit: at K 2,304 and 3,072 (Inkling 2's widths that 256 divides) on the quantizer test's rows (a spike, a
/// zero block, subnormals, ties), f32 input, the reference header's codes and row scales equal `quantizeI8` at
/// `I8-H256-RF` (`w8a8_quant.metal`) and the oracle (`w8a8_block_f64.quantize`) at M 37, and `quantizeActSmallM`
/// (`hint8_nax_narrow.metal`, RF) at M 37 and at M 64 (its widest). A plant (one row's input scaled by 2^-1, so its
/// codes stay and its scale halves) must differ.
pub fn rqReferenceCorrectness() !void {
    if (!lib.nax()) return error.SkipZigTest;
    mlx.mlx_set_error_handler(errHandler, null, null);
    const s = mlx.mlx_default_gpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    const f: bf64.Format = .{ .h = 256, .scale = .row };
    var ok = true;
    for ([_]usize{ 2304, 3072 }, 0..) |k, ki| for ([_]usize{ 37, 64 }) |m| {
        const vals = try quantRows(m, k, 0x6400 + ki);
        defer gpa.free(vals);
        const x = mlx.mlx_array_new_data(vals.ptr, &[_]c_int{ @intCast(m), @intCast(k) }, 2, .float32);
        defer _ = mlx.mlx_array_free(x);
        var ref = try rqReference(x, s);
        defer ref.deinit();
        var small = try lib.quantizeActSmallM(x, false, s);
        defer small.deinit();
        const bad_small = try quantDiff(&ref, &small, m, k, s);
        std.debug.print("gpu-nax rq reference vs quantizeActSmallM (RF) M {d} K {d}: {d} values differ -> {s}\n", .{ m, k, bad_small, if (bad_small == 0) "ok" else "FAIL" });
        ok = bad_small == 0 and ok;
        if (m != 37) continue;
        var q8 = try lib.quantizeI8(x, f, .x, s);
        defer q8.deinit();
        const bad_q8 = try quantDiff(&ref, &q8, m, k, s);
        std.debug.print("gpu-nax rq reference vs quantizeI8 I8-H256-RF M {d} K {d}: {d} values differ -> {s}\n", .{ m, k, bad_q8, if (bad_q8 == 0) "ok" else "FAIL" });
        ok = bad_q8 == 0 and ok;
        const bad_oracle = try quantCheckArray(&ref, f, vals, m, k, s);
        std.debug.print("gpu-nax rq reference vs the oracle I8-H256-RF M {d} K {d}: {d} values differ -> {s}\n", .{ m, k, bad_oracle, if (bad_oracle == 0) "ok" else "FAIL" });
        ok = bad_oracle == 0 and ok;
        // The plant: row 0 of the input halved moves its scale (a power of two: the codes stay).
        const planted = try gpa.dupe(f32, vals);
        defer gpa.free(planted);
        for (planted[0..k]) |*v| v.* *= 0.5;
        const xp = mlx.mlx_array_new_data(planted.ptr, &[_]c_int{ @intCast(m), @intCast(k) }, 2, .float32);
        defer _ = mlx.mlx_array_free(xp);
        var refp = try rqReference(xp, s);
        defer refp.deinit();
        const caught = (try quantDiff(&refp, &q8, m, k, s)) > 0;
        std.debug.print("gpu-nax rq reference plant (row 0 halved) K {d}: {s}\n", .{ k, if (caught) "caught" else "MISSED" });
        ok = caught and ok;
    };
    try std.testing.expect(ok);
}

/// The oracle's codes and scales of `f` (side x) on `vals` against `got`, bit for bit: the count that differ.
fn quantCheckArray(got: *const lib.QuantI8, f: bf64.Format, vals: []const f32, m: usize, k: usize, s: mlx.mlx_stream) !usize {
    var want = try bf64.quantize(gpa, f, .x, vals, m, k, true);
    defer want.deinit(gpa);
    var q32 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(q32);
    try mlx.check(mlx.mlx_astype(&q32, got.q, .int32, s));
    try mlx.check(mlx.mlx_array_eval(q32));
    try mlx.check(mlx.mlx_array_eval(got.s));
    var bad: usize = 0;
    const q = (mlx.mlx_array_data_int32(q32) orelse return error.NoHostData)[0 .. m * k];
    for (q, want.q) |a, b| bad += @intFromBool(a != b);
    const sc = (mlx.mlx_array_data_float32(got.s) orelse return error.NoHostData)[0..want.s.len];
    for (sc, want.s) |a, b| bad += @intFromBool(@as(u32, @bitCast(a)) != @as(u32, @bitCast(b)));
    return bad;
}

/// Native HINT8 decode GEMV (`gemvHint8`) against float64 reference across M = 1, 4, 8 (plus 16 and edge),
/// K = 64, 128, 1152, 2304, 3072, N = 64, 1024, 2304, bf16/f32 inputs and outputs, with planted corruptions and refusals.
pub fn gemvHint8Correctness() !void {
    return lib.hint8_gemv.suite.gemvHint8Correctness();
}

/// Vector Hadamard transform `rotateHint8` across M = 1, 8, 64, K = 1152/2304, H = 64/256, bf16 and f32.
pub fn rotateHint8Correctness() !void {
    return lib.hint8_gemv.suite.rotateHint8Correctness();
}

/// Narrow M=1..64 INT8xINT8 NAX GEMM (`gemmI8Narrow`, `gemmI8NarrowMulti3`) and small-M quantizer (`quantizeActSmallM`)
/// correctness against `w8a8_block_f64` oracle (bit-for-bit quantizer parity + RF/B256F folds, plants, refusals).
pub fn gemmI8NarrowCorrectness() !void {
    return lib.hint8_gemv.suite.gemmI8NarrowCorrectness();
}

// ── the retrofit converters (w8a8/hint8_convert.zig) ──

const retrofit = @import("pack/retrofit.zig");
const convert = @import("w8a8/hint8_convert.zig");

/// A retrofit source as MLX arrays: `w` the u32 words, `sc` the u8 scale codes (NVFP4 e4m3, MXFP8 ue8m0) or the
/// affine-8 scales, `bi` the affine-8 biases or null. Rows are the leading dimensions; K is the caller's.
pub const RetrofitSource = struct {
    src: retrofit.Source,
    w: mlx.mlx_array,
    sc: mlx.mlx_array,
    bi: ?mlx.mlx_array = null,
};

/// The first `rows` of `x` seen as [total, size / total], evaluated and row-contiguous (the caller frees it).
fn firstRows(x: mlx.mlx_array, total: usize, rows: usize, s: mlx.mlx_stream) !mlx.mlx_array {
    const per: usize = mlx.mlx_array_size(x) / total;
    var r = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(r);
    const sh = [_]c_int{ @intCast(total), @intCast(per) };
    try mlx.check(mlx.mlx_reshape(&r, x, &sh, sh.len, s));
    var sl = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(sl);
    const start = [_]c_int{ 0, 0 };
    const stop = [_]c_int{ @intCast(rows), @intCast(per) };
    const step = [_]c_int{ 1, 1 };
    try mlx.check(mlx.mlx_slice(&sl, r, &start, 2, &stop, 2, &step, 2, s));
    var c = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(c);
    try mlx.check(mlx.mlx_contiguous(&c, sl, false, s));
    try mlx.check(mlx.mlx_array_eval(c));
    return c;
}

/// The first `rows` of `x` as f32 values (exact for bf16, f16 and f32), evaluated (the caller frees it).
fn firstRowsF32(x: mlx.mlx_array, total: usize, rows: usize, s: mlx.mlx_stream) !mlx.mlx_array {
    var f = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(f);
    try mlx.check(mlx.mlx_astype(&f, x, .float32, s));
    return firstRows(f, total, rows, s);
}

/// The first `rows` rows of a retrofit source dequantized by the retrofit rows (`pack/retrofit.zig`),
/// [rows, K] f32 (the caller frees it with `gpa`).
fn retrofitRows(src: RetrofitSource, rows: usize, k: usize, s: mlx.mlx_stream) ![]f32 {
    const wpr: usize = if (src.src == .nvfp4) k / 8 else k / 4;
    const total = mlx.mlx_array_size(src.w) / wpr;
    const w = try firstRows(src.w, total, rows, s);
    defer _ = mlx.mlx_array_free(w);
    const words = (mlx.mlx_array_data_uint32(w) orelse return error.NoHostData)[0 .. rows * wpr];
    const spr: usize = mlx.mlx_array_size(src.sc) / total;
    const x = try gpa.alloc(f32, rows * k);
    errdefer gpa.free(x);
    switch (src.src) {
        .nvfp4, .mxfp8 => {
            const sc = try firstRows(src.sc, total, rows, s);
            defer _ = mlx.mlx_array_free(sc);
            const codes = (mlx.mlx_array_data_uint8(sc) orelse return error.NoHostData)[0 .. rows * spr];
            for (0..rows) |r| {
                const out = x[r * k ..][0..k];
                const wr = words[r * wpr ..][0..wpr];
                const sr = codes[r * spr ..][0..spr];
                if (src.src == .nvfp4) try retrofit.nvfp4Row(wr, sr, out) else try retrofit.mxfp8Row(wr, sr, out);
            }
        },
        .affine8 => {
            const sc = try firstRowsF32(src.sc, total, rows, s);
            defer _ = mlx.mlx_array_free(sc);
            const scales = (mlx.mlx_array_data_float32(sc) orelse return error.NoHostData)[0 .. rows * spr];
            var bi: mlx.mlx_array = .{};
            defer if (bi.ctx != null) {
                _ = mlx.mlx_array_free(bi);
            };
            if (src.bi) |b| bi = try firstRowsF32(b, total, rows, s);
            const biases: ?[]const f32 = if (src.bi != null) (mlx.mlx_array_data_float32(bi) orelse return error.NoHostData)[0 .. rows * spr] else null;
            for (0..rows) |r| try retrofit.affine8Row(words[r * wpr ..][0..wpr], scales[r * spr ..][0..spr], if (biases) |b| b[r * spr ..][0..spr] else null, k / spr, x[r * k ..][0..k]);
        },
    }
    return x;
}

/// The count of codes and scales (bit patterns) of a converter's output `got` (codes [.., K], one scale a row for a
/// row format, block-major [K / b, rows] for a block one) that differ from the retrofit reference: the source's
/// dequantize by the retrofit rows, then the formats' quantizer (`w8a8_block_f64.quantize`, side w) at
/// `f`, over the first `rows` rows (every row for a block format). A consumer's test calls it on a real layer.
pub fn retrofitDiff(src: RetrofitSource, got: *const lib.QuantI8, f: bf64.Format, rows: usize, k: usize, s: mlx.mlx_stream) !usize {
    const total = mlx.mlx_array_size(got.q) / k;
    if (rows == 0 or rows > total or (f.scale == .block and rows != total)) return error.TestUnexpectedResult;
    const x = try retrofitRows(src, rows, k, s);
    defer gpa.free(x);
    var want = try bf64.quantize(gpa, f, .w, x, rows, k, true);
    defer want.deinit(gpa);
    const q8 = try firstRows(got.q, total, rows, s);
    defer _ = mlx.mlx_array_free(q8);
    // the codes widened to int32 (the consumer's bindings read no int8 data)
    var q32 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(q32);
    try mlx.check(mlx.mlx_astype(&q32, q8, .int32, s));
    try mlx.check(mlx.mlx_array_eval(q32));
    var bad: usize = 0;
    const q = (mlx.mlx_array_data_int32(q32) orelse return error.NoHostData)[0 .. rows * k];
    for (q, want.q) |a, b| bad += @intFromBool(a != b);
    const sc = try firstRows(got.s, if (f.scale == .row) total else 1, if (f.scale == .row) rows else 1, s);
    defer _ = mlx.mlx_array_free(sc);
    const sv = (mlx.mlx_array_data_float32(sc) orelse return error.NoHostData)[0..want.s.len];
    for (sv, want.s) |a, b| bad += @intFromBool(@as(u32, @bitCast(a)) != @as(u32, @bitCast(b)));
    return bad;
}

/// A seeded retrofit fixture: `rows` source rows of K as MLX arrays (the caller frees them with `free`). NVFP4: random
/// nibbles under random e4m3 scale codes (every code but NaN); MXFP8: random e4m3 bytes (but NaN) under ue8m0 scales
/// 2^-15 .. 2^15, one row's first block at e = 0 (2^-127); affine-8: random codes, scales 2^-10 .. 2^-6 and biases
/// within ±128 scales, as bf16 or f16 values.
const Fixture = struct {
    src: RetrofitSource,

    fn make(which: retrofit.Source, shape: []const c_int, k: usize, g: usize, sdt: mlx.mlx_dtype, bias: bool, seed: u64) !Fixture {
        var rows: usize = 1;
        for (shape) |d| rows *= @intCast(d);
        var prng = std.Random.DefaultPrng.init(seed);
        const r = prng.random();
        const wpr: usize = if (which == .nvfp4) k / 8 else k / 4;
        const spr: usize = switch (which) {
            .nvfp4 => k / 16,
            .mxfp8 => k / 32,
            .affine8 => k / g,
        };
        const words = try gpa.alloc(u32, rows * wpr);
        defer gpa.free(words);
        for (words) |*v| v.* = r.int(u32);
        if (which == .mxfp8) for (words) |*v| {
            // e4m3 NaN bytes (0x7F, 0xFF) are outside the definition: clear their low bit.
            var b: [4]u8 = @bitCast(v.*);
            for (&b) |*x| if ((x.* & 0x7F) == 0x7F) {
                x.* ^= 1;
            };
            v.* = @bitCast(b);
        };
        var nd: [4]c_int = undefined;
        @memcpy(nd[0..shape.len], shape);
        nd[shape.len] = @intCast(wpr);
        const w = mlx.mlx_array_new_data(words.ptr, &nd, @intCast(shape.len + 1), .uint32);
        nd[shape.len] = @intCast(spr);
        var out: Fixture = .{ .src = .{ .src = which, .w = w, .sc = .{} } };
        switch (which) {
            .nvfp4, .mxfp8 => {
                const codes = try gpa.alloc(u8, rows * spr);
                defer gpa.free(codes);
                for (codes) |*c| c.* = if (which == .nvfp4) blk: {
                    var b = r.int(u8);
                    if ((b & 0x7F) == 0x7F) b ^= 1;
                    break :blk b;
                } else r.intRangeAtMost(u8, 112, 142);
                if (which == .mxfp8 and rows > 1) codes[spr] = 0;
                out.src.sc = mlx.mlx_array_new_data(codes.ptr, &nd, @intCast(shape.len + 1), .uint8);
            },
            .affine8 => {
                const sv = try gpa.alloc(f32, rows * spr);
                defer gpa.free(sv);
                const bv = try gpa.alloc(f32, rows * spr);
                defer gpa.free(bv);
                for (sv, bv) |*sx, *bx| {
                    const scale = std.math.ldexp(1.0 + r.float(f32), -10 + @as(i32, r.intRangeAtMost(u8, 0, 3)));
                    const b = (r.float(f32) * 2 - 1) * 128 * scale;
                    sx.* = if (sdt == .float16) @floatCast(@as(f16, @floatCast(scale))) else host.bf16Value(host.bf16Bits(scale));
                    bx.* = if (sdt == .float16) @floatCast(@as(f16, @floatCast(b))) else host.bf16Value(host.bf16Bits(b));
                }
                out.src.sc = try asDtype(sv, nd[0 .. shape.len + 1], sdt);
                if (bias) out.src.bi = try asDtype(bv, nd[0 .. shape.len + 1], sdt);
            },
        }
        return out;
    }

    fn free(fx: *Fixture) void {
        _ = mlx.mlx_array_free(fx.src.w);
        _ = mlx.mlx_array_free(fx.src.sc);
        if (fx.src.bi) |b| _ = mlx.mlx_array_free(b);
    }
};

/// f32 values (already values of `dt`) as an evaluated array of `dt`.
fn asDtype(v: []const f32, shape: []const c_int, dt: mlx.mlx_dtype) !mlx.mlx_array {
    const f = mlx.mlx_array_new_data(v.ptr, shape.ptr, @intCast(shape.len), .float32);
    defer _ = mlx.mlx_array_free(f);
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_astype(&out, f, dt, s));
    try mlx.check(mlx.mlx_array_eval(out));
    return out;
}

/// The retrofit converters against the retrofit reference (`pack/retrofit.zig`'s dequantize, then the formats'
/// quantizer), bit for bit, every code and scale: the expert-bank converter on NVFP4, MXFP8 and affine-8 banks (bf16
/// scales with biases, f16 without) at Inkling 2's widths (gate_up K 2,304 at h 256, down K 1,152 at h 64) and at one
/// segment (K 256 at h 256, K 128 at h 64); the linear converter on affine-8 and MXFP8 linears at `I8-H<h>-RF` (K 256,
/// 1,152, 2,304 and 8,192: one segment, h 128, a row in threadgroup memory, a row streamed) and at the HINT8 block
/// format (K 1,152 and 2,304). A plant (the reference at h 64 for an h 256 bank) must differ. The refusals by name.
pub fn convertCorrectness() !void {
    if (!lib.nax()) return error.SkipZigTest;
    mlx.mlx_set_error_handler(errHandler, null, null);
    const s = mlx.mlx_default_gpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    var ok = true;
    const Bank = struct { src: retrofit.Source, k: usize, h: u32, g: usize = 0, sdt: mlx.mlx_dtype = .uint8, bias: bool = false };
    const banks = [_]Bank{
        .{ .src = .nvfp4, .k = 2304, .h = 256 },
        .{ .src = .nvfp4, .k = 1152, .h = 64 },
        .{ .src = .nvfp4, .k = 256, .h = 256 },
        .{ .src = .nvfp4, .k = 128, .h = 64 },
        .{ .src = .mxfp8, .k = 2304, .h = 256 },
        .{ .src = .mxfp8, .k = 1152, .h = 64 },
        .{ .src = .affine8, .k = 2304, .h = 256, .g = 64, .sdt = .bfloat16, .bias = true },
        .{ .src = .affine8, .k = 1152, .h = 64, .g = 32, .sdt = .float16 },
    };
    for (banks, 0..) |c, ci| {
        var fx = try Fixture.make(c.src, &.{ 3, 7 }, c.k, c.g, c.sdt, c.bias, 0x7100 + ci);
        defer fx.free();
        const kind: convert.BankSource = switch (c.src) {
            .nvfp4 => .nvfp4,
            .mxfp8 => .mxfp8,
            .affine8 => .affine8,
        };
        var got = try convert.convertBank(kind, fx.src.w, fx.src.sc, fx.src.bi, @intCast(c.k), @intCast(c.h), null, s);
        defer got.deinit();
        try mlx.check(mlx.mlx_array_eval(got.q));
        try mlx.check(mlx.mlx_array_eval(got.s));
        const bad = try retrofitDiff(fx.src, &got, .{ .h = c.h, .scale = .row }, 21, c.k, s);
        std.debug.print("gpu-nax convert bank {s}{s} [3, 7, {d}] -> I8-H{d}-RF: {d} values differ from the retrofit reference -> {s}\n", .{ @tagName(c.src), if (c.src == .affine8) (if (c.bias) " bf16+bias" else " f16") else "", c.k, c.h, bad, if (bad == 0) "ok" else "FAIL" });
        ok = bad == 0 and ok;
        if (ci == 0) {
            const planted = try retrofitDiff(fx.src, &got, .{ .h = 64, .scale = .row }, 21, c.k, s);
            const caught = planted * 2 > 21 * c.k;
            std.debug.print("gpu-nax convert plant (an h 256 bank against the h 64 reference): {d} values differ -> {s}\n", .{ planted, if (caught) "caught" else "MISSED" });
            ok = caught and ok;
        }
    }
    const Lin = struct { mxfp8: bool, k: usize, layout: convert.Layout };
    const lins = [_]Lin{
        .{ .mxfp8 = false, .k = 256, .layout = .row },
        .{ .mxfp8 = false, .k = 1152, .layout = .row },
        .{ .mxfp8 = false, .k = 2304, .layout = .row },
        .{ .mxfp8 = false, .k = 8192, .layout = .row },
        .{ .mxfp8 = true, .k = 256, .layout = .row },
        .{ .mxfp8 = true, .k = 1152, .layout = .row },
        .{ .mxfp8 = true, .k = 2304, .layout = .row },
        .{ .mxfp8 = true, .k = 8192, .layout = .row },
        .{ .mxfp8 = false, .k = 1152, .layout = .block },
        .{ .mxfp8 = false, .k = 2304, .layout = .block },
        .{ .mxfp8 = true, .k = 2304, .layout = .block },
    };
    for (lins, 0..) |c, ci| {
        const g: usize = if (c.mxfp8) 32 else 64;
        var fx = try Fixture.make(if (c.mxfp8) .mxfp8 else .affine8, &.{9}, c.k, g, .bfloat16, !c.mxfp8, 0x7200 + ci);
        defer fx.free();
        const f = convert.linearFormat(c.k, c.layout).?;
        var got = try convert.convertLinear(fx.src.w, fx.src.sc, fx.src.bi, g, c.mxfp8, c.layout, s);
        defer got.deinit();
        try mlx.check(mlx.mlx_array_eval(got.q));
        try mlx.check(mlx.mlx_array_eval(got.s));
        const bad = try retrofitDiff(fx.src, &got, f, 9, c.k, s);
        var nb: [64]u8 = undefined;
        std.debug.print("gpu-nax convert linear {s} [9, {d}] -> {s}: {d} values differ from the retrofit reference -> {s}\n", .{ if (c.mxfp8) "mxfp8" else "affine8 bf16+bias", c.k, f.name(&nb), bad, if (bad == 0) "ok" else "FAIL" });
        ok = bad == 0 and ok;
    }
    {
        var fx = try Fixture.make(.affine8, &.{ 1, 4 }, 1152, 8, .bfloat16, true, 0x7300);
        defer fx.free();
        var mx = try Fixture.make(.mxfp8, &.{4}, 1152, 0, .uint8, false, 0x7301);
        defer mx.free();
        const h128 = convert.refusalBank(.nvfp4, fx.src.w, fx.src.sc, null, 1152, 128);
        const g8 = convert.refusalBank(.affine8, fx.src.w, fx.src.sc, fx.src.bi, 1152, 64);
        const lin_g64 = convert.refusalLinear(mx.src.w, mx.src.sc, null, 64, true, .row);
        const lin_ok = convert.refusalLinear(mx.src.w, mx.src.sc, null, 32, true, .row);
        // f32 affine scales: outside the retrofit definition, refused by the bank and the linear converter.
        var f32b = try Fixture.make(.affine8, &.{ 1, 4 }, 1152, 64, .float32, true, 0x7302);
        defer f32b.free();
        var f32l = try Fixture.make(.affine8, &.{4}, 1152, 64, .float32, false, 0x7303);
        defer f32l.free();
        const bank_f32 = convert.refusalBank(.affine8, f32b.src.w, f32b.src.sc, f32b.src.bi, 1152, 64);
        const lin_f32 = convert.refusalLinear(f32l.src.w, f32l.src.sc, null, 64, false, .row);
        std.debug.print("gpu-nax convert refusals: h 128: {s}; affine-8 g 8: {s}; MXFP8 linear g 64: {s}; MXFP8 linear g 32: {s}; affine-8 bank f32 scales: {s}; affine-8 linear f32 scales: {s}\n", .{ h128 orelse "TAKEN", g8 orelse "TAKEN", lin_g64 orelse "TAKEN", lin_ok orelse "taken", bank_f32 orelse "TAKEN", lin_f32 orelse "TAKEN" });
        ok = h128 != null and g8 != null and lin_g64 != null and lin_ok == null and bank_f32 != null and lin_f32 != null and ok;
    }
    try std.testing.expect(ok);
}
