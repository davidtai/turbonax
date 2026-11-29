//! Float64 references for the fp4 gathers in both formats, from one test source each: NVFP4 (e4m3 per 16, with ModelOpt's
//! per-expert gate and up scales where the call takes them) and MXFP4 (e8m0 per 32, as the MXFP4 view serves it: no
//! per-expert scales). At DeepSeek-V4.1's served shapes (hidden 5120, intermediate 2304, 384 experts, 6 picks a token,
//! the staged and seg/db tiles at 13, 1254 and 8192 tokens) every launch the prompt serves: the routed gate+up (seg/db
//! and staged), the row-mapped gather, the down (seg/db, staged, the 32-deep PF_DOWN_BK32 tile) and the down scattered
//! to token order; and the weighted paired SwiGLU (single and fused bank) at a small shape.
//!
//! The banks are read on the host where they lie (packed e2m1 words and scale bytes, decoded as MLX's fp4_e2m1 /
//! fp8_e4m3 / fp8_e8m0 do: an fp4 value times its scale is exact), so a served-shape bank needs no dequantized copy; a
//! fixed sample of each call's outputs (32 rows spread over the pairs, first and last included, 64 columns a row) is
//! checked. With term magnitude m = sum_k |x_k w_k| and float64 reference r:
//!   a plain product: |y - r| <= 1e-3 m + 2^-8 |r| (the f32 sums' order, the bf16 output);
//!   the routed epilogue (moe_act): each product to bf16, times its expert's scale to bf16 again, then in f32 the clamp,
//!   silu(g) u and the routing weight, rounded once: g and u within e = s (1e-3 m + 2^-8 |p|) + 2^-7 |s p|, carried
//!   through silu(g) u (|silu'| < 1.1) times the weight, plus 2^-7 of the result;
//!   the weighted pair: the same products, the bf16 sigmoid table and the rounded activation, the row weight on it:
//!   4 x 2^-8 of |silu(g) u| beside the carried bounds, then 2^-7 of the result.
//! Planted controls each must reject: the experts shifted by one, the routing (or row) weight of the next pair, the row
//! map one token late, the scattered output read in sorted order. A plant passes only when most checked outputs fail;
//! for the routed gate+up, most of the outputs it moves past both bounds, and it must move at least a quarter of them
//! (the routed calls take x at 2^-6 so the gates and ups mostly sit inside the SwiGLU limit, unsaturated).

const std = @import("std");
const sdk = @import("sdk");
const mlx = sdk.mlx;
const gather = @import("gather.zig");
const ds = gather.suite.ds;

const gpa = std.testing.allocator;
const r8: f64 = 1.0 / 256.0;
const e_w: f64 = 1e-3;

fn requireNax() !void {
    mlx.installErrorHandler();
    if (mlx.noGpuBackend() or !sdk.mlx_device.naxAvailable()) return error.SkipZigTest;
}

// ---- host decoders (MLX's fp4_e2m1, fp8_e4m3, fp8_e8m0) and host views ----

fn e2m1(c: u32) f64 {
    const mag = [8]f64{ 0, 0.5, 1, 1.5, 2, 3, 4, 6 };
    const v = mag[c & 7];
    return if ((c & 8) != 0) -v else v;
}

fn e8m0(b: u8) f64 {
    if (b == 0xff) return std.math.nan(f64);
    return std.math.ldexp(@as(f64, 1.0), @as(i32, b) - 127);
}

fn e4m3(b: u8) f64 {
    const e: i32 = (b >> 3) & 0xf;
    const m: f64 = @floatFromInt(b & 7);
    if (e == 15 and (b & 7) == 7) return std.math.nan(f64);
    const v = if (e == 0) m / 8.0 * std.math.ldexp(@as(f64, 1.0), -6) else (1.0 + m / 8.0) * std.math.ldexp(@as(f64, 1.0), e - 7);
    return if ((b & 0x80) != 0) -v else v;
}

fn bf(h: u16) f64 {
    return @as(f32, @bitCast(@as(u32, h) << 16));
}

fn u32s(a: mlx.mlx_array) ![*]const u32 {
    try mlx.check(mlx.mlx_array_eval(a));
    return mlx.mlx_array_data_uint32(a) orelse error.NoHostData;
}

fn u8s(a: mlx.mlx_array) ![*]const u8 {
    try mlx.check(mlx.mlx_array_eval(a));
    return mlx.mlx_array_data_uint8(a) orelse error.NoHostData;
}

fn bf16s(a: mlx.mlx_array) ![*]const u16 {
    try mlx.check(mlx.mlx_array_eval(a));
    return mlx.mlx_array_data_bfloat16(a) orelse error.NoHostData;
}

fn f32s(a: mlx.mlx_array) ![*]const f32 {
    try mlx.check(mlx.mlx_array_eval(a));
    return mlx.mlx_array_data_float32(a) orelse error.NoHostData;
}

/// A packed fp4 bank `[E, n, k]` read in place: e2m1 nibbles (value j of a word at bits 4 j), a scale byte per `gs`.
const HostBank = struct {
    w: [*]const u32,
    sc: [*]const u8,
    n: usize,
    k: usize,
    gs: usize,

    fn of(w: mlx.mlx_array, sc: mlx.mlx_array, gs: u32) !HostBank {
        const ws = mlx.getShape(w);
        return .{ .w = try u32s(w), .sc = try u8s(sc), .n = @intCast(ws[1]), .k = @as(usize, @intCast(ws[2])) * 8, .gs = gs };
    }

    fn scale(b: HostBank, byte: u8) f64 {
        return if (b.gs == 16) e4m3(byte) else e8m0(byte);
    }

    /// Row `row` of expert `e` against the bf16 vector at `x`.
    fn dot(b: HostBank, e: usize, row: usize, x: [*]const u16) Dot {
        const at = e * b.n + row;
        const words = b.w + at * (b.k / 8);
        const scales = b.sc + at * (b.k / b.gs);
        var v: f64 = 0;
        var mag: f64 = 0;
        for (0..b.k / b.gs) |g| {
            const s = b.scale(scales[g]);
            for (0..b.gs) |t| {
                const kk = g * b.gs + t;
                const c = (words[kk / 8] >> @intCast(4 * (kk % 8))) & 0xf;
                const p = bf(x[kk]) * (e2m1(c) * s);
                v += p;
                mag += @abs(p);
            }
        }
        return .{ .v = v, .mag = mag };
    }
};

const Dot = struct { v: f64, mag: f64 };

fn silu(v: f64) f64 {
    return v / (1 + @exp(-v));
}

/// Checked outputs: 32 rows spread over `rows` (first and last included), 64 columns a row spread over `n`.
const NS: usize = 32;
const NC: usize = 64;

fn sampleRow(i: usize, rows: usize) usize {
    return if (rows <= 1) 0 else i * (rows - 1) / (NS - 1);
}

fn sampleCol(i: usize, j: usize, n: usize) usize {
    return (j * 131 + i * 17) % n;
}

/// Outputs past the bound, and outputs checked. A routed plant checks only the outputs it can move (`sampled` the
/// outputs looked at): where the planted reference differs from the true one by more than both bounds.
const Tally = struct { miss: usize = 0, checked: usize = 0, sampled: usize = 0 };

fn expectClean(t: Tally, what: []const u8, fmt: []const u8, tokens: usize) !void {
    if (t.miss != 0) std.debug.print("[gather-f64-fp4] {s} {s} tokens={d}: {d} of {d} checked outputs past the bound\n", .{ what, fmt, tokens, t.miss, t.checked });
    try std.testing.expectEqual(@as(usize, 0), t.miss);
}

fn expectCaught(t: Tally, what: []const u8, fmt: []const u8, tokens: usize) !void {
    if (t.sampled > 0 and t.checked * 4 < t.sampled) std.debug.print("[gather-f64-fp4] {s} {s} tokens={d}: the plant moves only {d} of {d} outputs past the bounds\n", .{ what, fmt, tokens, t.checked, t.sampled });
    try std.testing.expect(t.sampled == 0 or t.checked * 4 >= t.sampled);
    if (t.miss * 2 < t.checked) std.debug.print("[gather-f64-fp4] {s} {s} tokens={d}: the plant failed only {d} of {d}\n", .{ what, fmt, tokens, t.miss, t.checked });
    try std.testing.expect(t.miss * 2 >= t.checked);
}

/// A served form: NVFP4 with both per-expert scales, MXFP4 without (the view folds the globals into e8m0).
const Form = struct { name: []const u8, group: u32, scaled: bool };
const forms = [_]Form{ .{ .name = "NVFP4", .group = 16, .scaled = true }, .{ .name = "MXFP4", .group = 32, .scaled = false } };
const token_counts = [_]usize{ 13, 1254, 8192 };

/// The host view of a DeepSeek call: experts and tokens of the sorted pairs, the routing weights, the scales.
const HostCall = struct {
    ids: [*]const u32,
    map: [*]const u32,
    rw: [*]const f32,
    x: [*]const u16,
    act: [*]const u16,
    gsc: ?[*]const u16,
    usc: ?[*]const u16,
    pairs: usize,

    fn of(c: ds.Call, scaled: bool) !HostCall {
        return .{
            .ids = try u32s(c.ids),
            .map = try u32s(c.map),
            .rw = try f32s(c.route),
            .x = try bf16s(c.x),
            .act = try bf16s(c.act),
            .gsc = if (scaled) try bf16s(c.esc[0]) else null,
            .usc = if (scaled) try bf16s(c.esc[1]) else null,
            .pairs = @intCast(c.pairs),
        };
    }
};

const Plant = enum { none, shifted, next_weight, late_map, sorted_order };

fn expertOf(h: HostCall, p: usize, plant: Plant) usize {
    const e: usize = h.ids[p];
    return if (plant == .shifted) (e + 1) % @as(usize, @intCast(ds.experts)) else e;
}

/// The routed gate+up `[pairs, 1, inter]` (`moe_act` over the fused bank's gate rows then up rows).
const Ref = struct { want: f64, bound: f64 };

/// Pair p's output at `col` through expert `e` with routing weight `w`, and its bound.
fn routedRef(gu: HostBank, h: HostCall, p: usize, e: usize, w: f64, col: usize) Ref {
    const n = gu.n / 2;
    const hidden: usize = @intCast(ds.hidden);
    const lim: f64 = ds.limit;
    const x = h.x + @as(usize, h.map[p]) * hidden;
    const sg: f64 = if (h.gsc) |v| bf(v[e]) else 1;
    const su: f64 = if (h.usc) |v| bf(v[e]) else 1;
    const dg = gu.dot(e, col, x);
    const du = gu.dot(e, n + col, x);
    var g = sg * dg.v;
    var u = su * du.v;
    const eg = sg * (e_w * dg.mag + r8 * @abs(dg.v)) + 2 * r8 * @abs(g);
    const eu = su * (e_w * du.mag + r8 * @abs(du.v)) + 2 * r8 * @abs(u);
    g = @min(g, lim);
    u = std.math.clamp(u, -lim, lim);
    const want = silu(g) * u * w;
    return .{ .want = want, .bound = @abs(w) * (1.1 * eg * (@abs(u) + eu) + @abs(silu(g)) * eu) + 2 * r8 * @abs(want) + 1e-6 };
}

/// The routed gate+up's checked outputs against the reference `plant` gives. A plant counts only the outputs it moves
/// past both bounds: where the activation saturates (silu of a gate far below zero, a clamped gate and up) the planted
/// reference can sit within the true one's bound, and no check can see the plant there.
fn routedTally(gu: HostBank, h: HostCall, y_arr: mlx.mlx_array, plant: Plant) !Tally {
    const y = try bf16s(y_arr);
    const n = gu.n / 2;
    var t: Tally = .{};
    for (0..NS) |i| {
        const p = sampleRow(i, h.pairs);
        const e = expertOf(h, p, plant);
        const w: f64 = h.rw[if (plant == .next_weight) (p + 1) % h.pairs else p];
        for (0..NC) |j| {
            const col = sampleCol(i, j, n);
            const r = routedRef(gu, h, p, e, w, col);
            if (plant != .none) {
                t.sampled += 1;
                const tr = routedRef(gu, h, p, expertOf(h, p, .none), h.rw[p], col);
                if (!(@abs(r.want - tr.want) > r.bound + tr.bound)) continue;
            }
            t.checked += 1;
            if (!(@abs(bf(y[p * n + col]) - r.want) <= r.bound)) t.miss += 1;
        }
    }
    return t;
}

/// A plain product `[rows, 1, n]` over `bank`: row p reads `src` row `srcRow(p)` (the act rows, or x through the map)
/// and lands at output row `slot(p)` (its pair's slot after the scatter, else p).
fn plainTally(bank: HostBank, h: HostCall, src: [*]const u16, src_w: usize, mapped: bool, slots: ?[]const u32, y_arr: mlx.mlx_array, plant: Plant) !Tally {
    const y = try bf16s(y_arr);
    const tokens = h.pairs / ds.top_k;
    var t: Tally = .{};
    for (0..NS) |i| {
        const p = sampleRow(i, h.pairs);
        const e = expertOf(h, p, plant);
        const tok: usize = if (mapped) (if (plant == .late_map) (h.map[p] + 1) % tokens else h.map[p]) else p;
        const out_row: usize = if (slots) |s| (if (plant == .sorted_order) p else s[p]) else p;
        for (0..NC) |j| {
            const col = sampleCol(i, j, bank.n);
            const d = bank.dot(e, col, src + tok * src_w);
            t.checked += 1;
            if (!(@abs(bf(y[out_row * bank.n + col]) - d.v) <= e_w * d.mag + r8 * @abs(d.v))) t.miss += 1;
        }
    }
    return t;
}

fn freeOut(a: mlx.mlx_array) void {
    _ = mlx.mlx_array_free(a);
}

/// `a` (bf16) times `f`, a power of two, in bf16: exact (no value here is near bf16's range ends). Evaluated.
fn scaledBf16(a: mlx.mlx_array, f: f32, s: mlx.mlx_stream) !mlx.mlx_array {
    const k = mlx.mlx_array_new_float(f);
    defer _ = mlx.mlx_array_free(k);
    var kb = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(kb);
    try mlx.check(mlx.mlx_astype(&kb, k, .bfloat16, s));
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_multiply(&out, a, kb, s));
    try mlx.check(mlx.mlx_array_eval(out));
    return out;
}

/// The routed gate+up (seg/db and staged) and the row-mapped gather over the fused bank, both formats.
fn caseServedGateUp() !void {
    try requireNax();
    const s = mlx.gpuStream();
    for (forms) |f| {
        const b = try ds.Banks.init(f.group, s);
        defer b.deinit();
        const gu = try HostBank.of(b.gu.w, b.gu.sc, f.group);
        for (token_counts, 0..) |tokens, ti| {
            const c = try ds.call(tokens, 0x6F40 + ti, s);
            defer c.deinit();
            const h = try HostCall.of(c, f.scaled);
            const scales: gather.ExpertScales = if (f.scaled) .{ .gate = c.esc[0], .up = c.esc[1] } else .{};
            // The routed calls take x at 2^-6 (exact in bf16): the random banks' products would put most gates and ups
            // far past the SwiGLU limit, where the epilogue saturates and neither the bound nor a plant sees anything.
            const xr = try scaledBf16(c.x, 1.0 / 64.0, s);
            defer freeOut(xr);
            var hr = h;
            hr.x = try bf16s(xr);
            const segdb = (try gather.sortedGateUpRouted(xr, c.map, b.gu.w, b.gu.sc, b.gu.bi, c.ids, c.route, ds.limit, scales, 4, f.group, true, true, s)) orelse return error.KernelDeclinedTestShape;
            defer freeOut(segdb);
            const staged = (try gather.sortedGateUpRoutedStaged(xr, c.map, b.gu.w, b.gu.sc, b.gu.bi, c.ids, c.route, ds.limit, scales, 4, f.group, true, true, s)) orelse return error.KernelDeclinedTestShape;
            defer freeOut(staged);
            for ([_]mlx.mlx_array{ segdb, staged }, [_][]const u8{ "routed gate+up seg/db", "routed gate+up staged" }) |y, what| {
                try expectClean(try routedTally(gu, hr, y, .none), what, f.name, tokens);
                try expectCaught(try routedTally(gu, hr, y, .shifted), what, f.name, tokens);
                try expectCaught(try routedTally(gu, hr, y, .next_weight), what, f.name, tokens);
            }
            const mapped = (try gather.sortedGatherMappedPrompt(c.x, c.map, b.gu.w, b.gu.sc, b.gu.bi, c.ids, 4, f.group, true, true, s)) orelse return error.KernelDeclinedTestShape;
            defer freeOut(mapped);
            const hidden: usize = @intCast(ds.hidden);
            try expectClean(try plainTally(gu, h, h.x, hidden, true, null, mapped, .none), "row-mapped gather", f.name, tokens);
            try expectCaught(try plainTally(gu, h, h.x, hidden, true, null, mapped, .shifted), "row-mapped gather", f.name, tokens);
            try expectCaught(try plainTally(gu, h, h.x, hidden, true, null, mapped, .late_map), "row-mapped gather", f.name, tokens);
        }
    }
}

/// The down (seg/db, staged, the 32-deep tile) and the down scattered to token order (staged and 32-deep), both formats.
fn caseServedDown() !void {
    try requireNax();
    const s = mlx.gpuStream();
    const k: usize = ds.top_k;
    const inter: usize = @intCast(ds.inter);
    for (forms) |f| {
        const b = try ds.Banks.init(f.group, s);
        defer b.deinit();
        const dn = try HostBank.of(b.down.w, b.down.sc, f.group);
        for (token_counts, 0..) |tokens, ti| {
            const c = try ds.call(tokens, 0x6F50 + ti, s);
            defer c.deinit();
            const h = try HostCall.of(c, false);
            // Each sorted pair's slot among its token's picks, and the flat picks in that order.
            const slots = try gpa.alloc(u32, h.pairs);
            defer gpa.free(slots);
            const flat = try gpa.alloc(u32, h.pairs);
            defer gpa.free(flat);
            const fill = try gpa.alloc(u32, tokens);
            defer gpa.free(fill);
            @memset(fill, 0);
            for (0..h.pairs) |p| {
                const tok: usize = h.map[p];
                const q = tok * k + fill[tok];
                fill[tok] += 1;
                slots[p] = @intCast(q);
                flat[q] = h.ids[p];
            }
            const flat_a = mlx.mlx_array_new_data(flat.ptr, &[_]c_int{@intCast(h.pairs)}, 1, .uint32);
            defer freeOut(flat_a);

            var outs: [5]mlx.mlx_array = undefined;
            var n_out: usize = 0;
            defer for (outs[0..n_out]) |a| freeOut(a);
            outs[0] = (try gather.sortedGatherPrompt(c.act, b.down.w, b.down.sc, b.down.bi, c.ids, 4, f.group, true, true, s)) orelse return error.KernelDeclinedTestShape;
            n_out = 1;
            outs[1] = (try gather.sortedGatherPromptStaged(c.act, b.down.w, b.down.sc, b.down.bi, c.ids, 4, f.group, true, true, s)) orelse return error.KernelDeclinedTestShape;
            n_out = 2;
            outs[2] = (try gather.sortedGatherPromptTile(c.act, b.down.w, b.down.sc, b.down.bi, c.ids, 4, f.group, true, true, gather.wide_down, s)) orelse return error.KernelDeclinedTestShape;
            n_out = 3;
            outs[3] = (try gather.sortedGatherPromptStagedTok(c.act, b.down.w, b.down.sc, b.down.bi, c.ids, c.map, flat_a, @intCast(k), 4, f.group, true, true, s)) orelse return error.KernelDeclinedTestShape;
            n_out = 4;
            outs[4] = (try gather.sortedGatherPromptTokTile(c.act, b.down.w, b.down.sc, b.down.bi, c.ids, c.map, flat_a, @intCast(k), 4, f.group, true, true, gather.wide_down, s)) orelse return error.KernelDeclinedTestShape;
            n_out = 5;
            const names = [_][]const u8{ "down seg/db", "down staged", "down PF_DOWN_BK32 tile", "down token order", "down token order PF_DOWN_BK32 tile" };
            for (outs, names, 0..) |y, what, oi| {
                const sl: ?[]const u32 = if (oi >= 3) slots else null;
                try expectClean(try plainTally(dn, h, h.act, inter, false, sl, y, .none), what, f.name, tokens);
                try expectCaught(try plainTally(dn, h, h.act, inter, false, sl, y, .shifted), what, f.name, tokens);
                if (sl != null and tokens > 1) try expectCaught(try plainTally(dn, h, h.act, inter, false, sl, y, .sorted_order), what, f.name, tokens);
            }
        }
    }
}

// ---- the weighted paired SwiGLU at a small shape ----

const W_E: c_int = 16;
const W_N: c_int = 128;
const W_K: c_int = 256;
const W_TOKENS: usize = 96;
const W_TOPK: usize = 4;
const W_ROWS: usize = W_TOKENS * W_TOPK;

const SmallBank = struct {
    w: mlx.mlx_array,
    sc: mlx.mlx_array,

    fn init(group: u32, seed: u64, s: mlx.mlx_stream) !SmallBank {
        var key = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(key);
        try mlx.check(mlx.mlx_random_key(&key, seed));
        var wf = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(wf);
        try mlx.check(mlx.mlx_random_normal(&wf, &[_]c_int{ W_E, W_N, W_K }, 3, .bfloat16, 0, 0.05, key, s));
        var q = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(q);
        try mlx.check(mlx.mlx_quantize(&q, wf, mlx.mlx_optional_int.some(@intCast(group)), mlx.mlx_optional_int.some(4), if (group == 16) "nvfp4" else "mxfp4", .{}, s));
        var b: SmallBank = .{ .w = mlx.mlx_array_new(), .sc = mlx.mlx_array_new() };
        errdefer b.deinit();
        try mlx.check(mlx.mlx_vector_array_get(&b.w, q, 0));
        try mlx.check(mlx.mlx_vector_array_get(&b.sc, q, 1));
        try mlx.check(mlx.mlx_array_eval(b.w));
        try mlx.check(mlx.mlx_array_eval(b.sc));
        return b;
    }

    fn deinit(b: SmallBank) void {
        _ = mlx.mlx_array_free(b.w);
        _ = mlx.mlx_array_free(b.sc);
    }
};

/// The weighted pair `[rows, 1, n]` against float64: silu(g) u (clamped under `limit`, none at 0) times the row weight.
fn weightedTally(gate: HostBank, up: HostBank, gate_off: usize, up_off: usize, ids: []const u32, map: []const u32, wt: []const f32, x: [*]const u16, y_arr: mlx.mlx_array, limit: u32, plant: Plant) !Tally {
    const y = try bf16s(y_arr);
    const n: usize = @intCast(W_N);
    const k: usize = @intCast(W_K);
    const lim: f64 = @floatFromInt(limit);
    var t: Tally = .{};
    for (0..W_ROWS) |r| {
        const e: usize = if (plant == .shifted) (ids[r] + 1) % @as(usize, @intCast(W_E)) else ids[r];
        const w: f64 = wt[if (plant == .next_weight) (r + 1) % W_ROWS else r];
        const xr = x + @as(usize, map[r]) * k;
        for (0..n) |j| {
            const dg = gate.dot(e, gate_off + j, xr);
            const du = up.dot(e, up_off + j, xr);
            var g = dg.v;
            var u = du.v;
            const eg = e_w * dg.mag + r8 * @abs(dg.v);
            const eu = e_w * du.mag + r8 * @abs(du.v);
            if (limit > 0) {
                g = @min(g, lim);
                u = std.math.clamp(u, -lim, lim);
            }
            const a = silu(g) * u;
            const want = a * w;
            const bound = @abs(w) * (1.1 * eg * (@abs(u) + eu) + @abs(silu(g)) * eu + 4 * r8 * @abs(a)) + 2 * r8 * @abs(want) + 1e-6;
            t.checked += 1;
            if (!(@abs(bf(y[r * n + j]) - want) <= bound)) t.miss += 1;
        }
    }
    return t;
}

/// The weighted paired SwiGLU over two banks and over one bank fused along its rows, both formats, limit 0 and 1.
fn caseWeightedPaired() !void {
    try requireNax();
    const s = mlx.gpuStream();
    const sigtab = try sdk.nax_host.sigmoidTable(s);
    var ids: [W_ROWS]u32 = undefined;
    var map: [W_ROWS]u32 = undefined;
    var wt: [W_ROWS]f32 = undefined;
    // Expert e takes 16 + 2 (e mod 9) rows, the rest go to the last expert; sorted by expert.
    var at: usize = 0;
    for (0..@intCast(W_E)) |e| {
        const take: usize = if (e + 1 == W_E) W_ROWS - at else 16 + 2 * (e % 9);
        for (0..take) |_| {
            ids[at] = @intCast(e);
            at += 1;
        }
    }
    for (&map, &wt, 0..) |*m, *w, i| {
        m.* = @intCast((i * 37 + 5) % W_TOKENS);
        w.* = 0.05 + @as(f32, @floatFromInt((i * 37 + 7) % 101)) * 0.025;
    }
    const ids_a = mlx.mlx_array_new_data(&ids, &[_]c_int{@intCast(W_ROWS)}, 1, .uint32);
    defer freeOut(ids_a);
    const map_a = mlx.mlx_array_new_data(&map, &[_]c_int{@intCast(W_ROWS)}, 1, .uint32);
    defer freeOut(map_a);
    const wt_a = mlx.mlx_array_new_data(&wt, &[_]c_int{@intCast(W_ROWS)}, 1, .float32);
    defer freeOut(wt_a);
    for (forms, 0..) |f, fi| {
        const gate = try SmallBank.init(f.group, 0x6F60 + fi, s);
        defer gate.deinit();
        const up = try SmallBank.init(f.group, 0x6F70 + fi, s);
        defer up.deinit();
        var key = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(key);
        try mlx.check(mlx.mlx_random_key(&key, 0x6F80 + fi));
        var x = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(x);
        try mlx.check(mlx.mlx_random_normal(&x, &[_]c_int{ @intCast(W_TOKENS), 1, W_K }, 3, .bfloat16, 0, 0.5, key, s));
        const xh = try bf16s(x);
        // The fused bank: each expert's gate rows then its up rows.
        var fused: [2]mlx.mlx_array = undefined;
        for ([_][2]mlx.mlx_array{ .{ gate.w, up.w }, .{ gate.sc, up.sc } }, &fused) |pair, *o| {
            const v = mlx.mlx_vector_array_new_data(&pair, 2);
            defer _ = mlx.mlx_vector_array_free(v);
            o.* = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_concatenate_axis(o, v, 1, s));
            try mlx.check(mlx.mlx_array_eval(o.*));
        }
        defer for (fused) |a| freeOut(a);
        const hg = try HostBank.of(gate.w, gate.sc, f.group);
        const hu = try HostBank.of(up.w, up.sc, f.group);
        const hf = try HostBank.of(fused[0], fused[1], f.group);
        const none: mlx.mlx_array = .{ .ctx = null };
        for ([_]u32{ 0, 1 }) |limit| {
            const two = (try gather.sortedGateUpWeighted(x, map_a, gate.w, gate.sc, none, up.w, up.sc, none, ids_a, sigtab, wt_a, limit, 4, f.group, true, true, s)) orelse return error.KernelDeclinedTestShape;
            defer freeOut(two);
            const one = (try gather.sortedGateUpFusedWeighted(x, map_a, fused[0], fused[1], none, ids_a, sigtab, wt_a, limit, 4, f.group, true, true, s)) orelse return error.KernelDeclinedTestShape;
            defer freeOut(one);
            const n: usize = @intCast(W_N);
            try expectClean(try weightedTally(hg, hu, 0, 0, &ids, &map, &wt, xh, two, limit, .none), "weighted pair", f.name, W_TOKENS);
            try expectCaught(try weightedTally(hg, hu, 0, 0, &ids, &map, &wt, xh, two, limit, .shifted), "weighted pair", f.name, W_TOKENS);
            try expectCaught(try weightedTally(hg, hu, 0, 0, &ids, &map, &wt, xh, two, limit, .next_weight), "weighted pair", f.name, W_TOKENS);
            try expectClean(try weightedTally(hf, hf, 0, n, &ids, &map, &wt, xh, one, limit, .none), "weighted pair, fused bank", f.name, W_TOKENS);
            try expectCaught(try weightedTally(hf, hf, 0, n, &ids, &map, &wt, xh, one, limit, .shifted), "weighted pair, fused bank", f.name, W_TOKENS);
        }
    }
}

pub const suite = struct {
    pub const testServedGateUp = caseServedGateUp;
    pub const testServedDown = caseServedDown;
    pub const testWeightedPaired = caseWeightedPaired;
};
