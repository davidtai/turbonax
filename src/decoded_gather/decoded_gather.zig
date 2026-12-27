//! The gathered MoE GEMM on the matrix units over a consumer's weight-row decoder (mlx-serve's GGUF `gather_nax` and
//! `gather_nax_gu`): x [pairs >= 64, K] each (token, expert) pair's row, sorted by expert; `offs` [E + 1] the first row
//! of each expert's run and `tiles` [E + 1] its first 64-row tile. Threadgroup (x, t) takes tile t's 64 rows times 128
//! outputs (`BODY`) or times 64 outputs of a gate and an up bank with the clipped SwiGLU times each pair's weight
//! (`BODY_GU`). Each K step every thread decodes two units of its weight row into a padded threadgroup tile and each
//! simdgroup multiplies 32 outputs of them through matmul2d. Moved from mlx-serve's `sdk/quant/gguf/metal/kernels/`
//! unchanged; the GGUF block decoders, the source composition, the run starts and the launch stay there.
//!
//! The consumer composes a kernel as header `NAX_INCLUDE ++ <its decoders>` and source `BUF ++ <its decoder setup> ++
//! BODY` (or `BODY_GU`), and defines:
//!   - `T` (template dtype, 16-bit), `K`, `N`, `E`, `ROWB` (row bytes of a bank row) as template ints;
//!   - `UNIT` (weights per decoded unit) and `UPB` (units per block), with K a multiple of 2 * UNIT;
//!   - `GgRow<T>`: `{ threadgroup T *row; void emit(uint i, float4 v); }`, storing weights 4i..4i+3 of a unit at `row`;
//!   - `DEQ_AT(w, row, blk, u, o)`: decode unit `u` of block `blk` of bank row `row` (bank base `w`, uint8) into `o`.
//! Inputs `x, w, offs, tiles` (`BODY`) or `x, wg, wu, offs, tiles, wts, lim` (`BODY_GU`, `wts` [pairs] f32, `lim` [1]
//! f32, 0 = no clip); output `out` [pairs, N]. Grid (N, groups, 1) for `BODY`, (2 N, groups, 1) for `BODY_GU`,
//! threadgroup (128, 1, 1), groups >= the tile count (ceil(pairs / 64) + E bounds it).
//!
//! Imports from the consumer's `sdk`: `mlx`, `mlx_device` (tests).

const std = @import("std");
const sdk = @import("sdk");
const mlx = sdk.mlx;
const refusal = @import("refusal.zig");

/// The matrix units' tensor ops, first in the header.
pub const NAX_INCLUDE = "#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>\n";
/// The threadgroup tile and output stage, first in the source.
pub const BUF = "threadgroup float buf[128 * (2 * UNIT + 8) / 2];\n";
pub const BODY = @embedFile("gather_nax.metal");
pub const BODY_GU = @embedFile("gather_nax_gu.metal");
pub const INPUTS = [_][*:0]const u8{ "x", "w", "offs", "tiles" };
pub const INPUTS_GU = [_][*:0]const u8{ "x", "wg", "wu", "offs", "tiles", "wts", "lim" };
/// Rows per tile.
pub const TILE_ROWS: c_int = refusal.TILE_ROWS;

// ---- Tests: both bodies against float64, with planted controls ------------------------------------------------------
//
// The test decoder reads f16 weight rows (UNIT 32, UPB 1). The weights are bf16-representable, so staging them into the
// bf16 tile is exact; x is bf16. Bounds per output with float64 reference r and term magnitude m = sum_k |x_k w_k|:
//   BODY: |y - r| <= 2^-8 |r| + 3e-5 m (the bf16 output; f32 sums of 256 terms, n u = 1.5e-5, doubled).
//   BODY_GU: g and u each within e = 2^-8 |.| + 3e-5 m of their float64 sums (the epilogue rounds each to bf16), carried
//   through silu(g) u (|silu'| < 1.1) times the pair's weight, plus 2^-7 of the result (the products' and output's
//   bf16 roundings, the sigmoid).
// Planted controls each must reject: the experts shifted by one (the next bank), the rows one late (the next pair's
// x), and (BODY_GU, where the clip binds) the reference without the clip. A plant passes only when most of the outputs
// it changes fail the bound.

const gpa = std.testing.allocator;

const TEST_HEADER = NAX_INCLUDE ++
    \\template <typename T>
    \\struct GgRow {
    \\    threadgroup T *row;
    \\    void emit(uint i, float4 v) { *(threadgroup vec<T, 4> *)(row + 4 * i) = vec<T, 4>(v); }
    \\};
    \\constexpr constant uint UNIT = 32;
    \\constexpr constant uint UPB = 1;
    \\#define DEQ_AT(w, row, blk, u, o) { \
    \\    const device half *p_ = (const device half *)((w) + size_t(row) * ROWB) + size_t(blk) * UNIT; \
    \\    for (uint i_ = 0; i_ < 8; i_++) (o).emit(i_, float4(p_[4 * i_], p_[4 * i_ + 1], p_[4 * i_ + 2], p_[4 * i_ + 3])); }
    \\
;

const E: usize = 6;
const N: usize = 256;
const K: usize = 256;
/// Rows per expert: uneven, one expert empty, one run of a single row, one of exactly a tile.
const counts = [E]usize{ 70, 0, 9, 130, 1, 64 };
const P: usize = blk: {
    var s: usize = 0;
    for (counts) |c| s += c;
    break :blk s;
};

fn requireNax() !void {
    mlx.installErrorHandler();
    if (mlx.noGpuBackend() or !sdk.mlx_device.naxAvailable()) return error.SkipZigTest;
}

fn bf16(x: f32) f32 {
    const b: u32 = @bitCast(x);
    return @bitCast((b +% 0x7fff +% ((b >> 16) & 1)) & 0xffff0000);
}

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

/// A bank [E, N, K] of bf16-representable f16 weights: the device bytes [E, N, 2K] and the values on the host.
const Bank = struct {
    dev: mlx.mlx_array,
    host: []f32,

    fn init(seed: u64) !Bank {
        var rng = std.Random.DefaultPrng.init(seed);
        const r = rng.random();
        const host = try gpa.alloc(f32, E * N * K);
        errdefer gpa.free(host);
        const bytes = try gpa.alloc(f16, E * N * K);
        defer gpa.free(bytes);
        for (host, bytes) |*h, *b| {
            const v = bf16(@floatCast(r.floatNorm(f64) * 0.05));
            b.* = @floatCast(v);
            h.* = @floatCast(b.*);
        }
        const shape = [_]c_int{ @intCast(E), @intCast(N), @intCast(2 * K) };
        return .{ .dev = mlx.mlx_array_new_data(bytes.ptr, &shape, 3, .uint8), .host = host };
    }

    fn deinit(b: Bank) void {
        _ = mlx.mlx_array_free(b.dev);
        gpa.free(b.host);
    }

    fn row(b: Bank, e: usize, j: usize) []const f32 {
        return b.host[(e * N + j) * K ..][0..K];
    }
};

/// The pairs' experts (sorted runs per `counts`), and the runs' and tiles' starts.
const Runs = struct {
    ids: [P]usize,
    offs: [E + 1]i32,
    tiles: [E + 1]i32,

    fn init() Runs {
        var r: Runs = undefined;
        var at: usize = 0;
        var tile: i32 = 0;
        for (counts, 0..) |c, e| {
            r.offs[e] = @intCast(at);
            r.tiles[e] = tile;
            for (0..c) |_| {
                r.ids[at] = e;
                at += 1;
            }
            tile += @intCast((c + 63) / 64);
        }
        r.offs[E] = @intCast(at);
        r.tiles[E] = tile;
        return r;
    }
};

fn dot(x: []const f32, w: []const f32) [2]f64 {
    var acc: f64 = 0;
    var mag: f64 = 0;
    for (x, w) |a, b| {
        acc += @as(f64, a) * b;
        mag += @abs(@as(f64, a) * b);
    }
    return .{ acc, mag };
}

fn run(gu: bool, x: mlx.mlx_array, banks: []const mlx.mlx_array, runs: *const Runs, wts: mlx.mlx_array, lim: f32, s: mlx.mlx_stream) ![]f32 {
    const in_names: []const [*:0]const u8 = if (gu) &INPUTS_GU else &INPUTS;
    const out_names = [_][*:0]const u8{"out"};
    const in_vec = mlx.mlx_vector_string_new_data(in_names.ptr, in_names.len);
    defer _ = mlx.mlx_vector_string_free(in_vec);
    const out_vec = mlx.mlx_vector_string_new_data(&out_names, out_names.len);
    defer _ = mlx.mlx_vector_string_free(out_vec);
    const src: [:0]const u8 = if (gu) BUF ++ BODY_GU else BUF ++ BODY;
    const k = mlx.mlx_fast_metal_kernel_new(if (gu) "tnx_test_decoded_gather_gu" else "tnx_test_decoded_gather", in_vec, out_vec, src, TEST_HEADER, true, false);
    if (k.ctx == null) return error.MetalKernelCompileFailed;
    defer _ = mlx.mlx_fast_metal_kernel_free(k);
    const config = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(config);
    const out_shape = [_]c_int{ @intCast(P), @intCast(N) };
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(config, &out_shape, 2, .bfloat16));
    const groups: c_int = @intCast((P + 63) / 64 + E);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(config, @intCast(if (gu) 2 * N else N), groups, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(config, 128, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(config, "T", .bfloat16));
    for ([_]struct { [*:0]const u8, c_int }{ .{ "K", @intCast(K) }, .{ "N", @intCast(N) }, .{ "E", @intCast(E) }, .{ "ROWB", @intCast(2 * K) } }) |c|
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(config, c[0], c[1]));
    const one = [_]c_int{@intCast(E + 1)};
    const offs = mlx.mlx_array_new_data(&runs.offs, &one, 1, .int32);
    defer _ = mlx.mlx_array_free(offs);
    const tiles = mlx.mlx_array_new_data(&runs.tiles, &one, 1, .int32);
    defer _ = mlx.mlx_array_free(tiles);
    const lim_d = [_]f32{lim};
    const lim_a = mlx.mlx_array_new_data(&lim_d, &[_]c_int{1}, 1, .float32);
    defer _ = mlx.mlx_array_free(lim_a);
    var inputs: [7]mlx.mlx_array = undefined;
    const ins: []const mlx.mlx_array = if (gu) blk: {
        inputs = .{ x, banks[0], banks[1], offs, tiles, wts, lim_a };
        break :blk inputs[0..7];
    } else blk: {
        inputs[0..4].* = .{ x, banks[0], offs, tiles };
        break :blk inputs[0..4];
    };
    const inputs_vec = mlx.mlx_vector_array_new_data(ins.ptr, ins.len);
    defer _ = mlx.mlx_vector_array_free(inputs_vec);
    var outs = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(outs);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&outs, k, inputs_vec, config, s));
    var y = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(y);
    try mlx.check(mlx.mlx_vector_array_get(&y, outs, 0));
    return readF32(y, s);
}

const Plant = enum { none, next_expert, late_row, no_clip };
const Tally = struct { miss: usize = 0, changed: usize = 0 };

fn tallyPlain(xh: []const f32, bank: Bank, runs: *const Runs, y: []const f32, plant: Plant) Tally {
    var t: Tally = .{};
    for (0..P) |r| {
        const e = if (plant == .next_expert) (runs.ids[r] + 1) % E else runs.ids[r];
        const xr = if (plant == .late_row) (r + 1) % P else r;
        for (0..N) |c| {
            const d = dot(xh[xr * K ..][0..K], bank.row(e, c));
            t.changed += 1;
            if (!(@abs(y[r * N + c] - d[0]) <= std.math.pow(f64, 2, -8) * @abs(d[0]) + 3e-5 * d[1])) t.miss += 1;
        }
    }
    return t;
}

fn silu(g: f64) f64 {
    return g / (1.0 + @exp(-g));
}

fn tallyGu(xh: []const f32, gate: Bank, up: Bank, runs: *const Runs, wts: []const f32, lim: f64, y: []const f32, plant: Plant) Tally {
    var t: Tally = .{};
    const e8 = std.math.pow(f64, 2, -8);
    for (0..P) |r| {
        const e = if (plant == .next_expert) (runs.ids[r] + 1) % E else runs.ids[r];
        const xr = if (plant == .late_row) (r + 1) % P else r;
        for (0..N) |c| {
            const gd = dot(xh[xr * K ..][0..K], gate.row(e, c));
            const ud = dot(xh[xr * K ..][0..K], up.row(e, c));
            var g = gd[0];
            var u = ud[0];
            const clip = plant != .no_clip and lim > 0;
            if (plant == .no_clip and !(lim > 0 and (g > lim or @abs(u) > lim))) continue;
            if (clip) {
                g = @min(g, lim);
                u = std.math.clamp(u, -lim, lim);
            }
            const w: f64 = wts[r];
            const ref = silu(g) * u * w;
            const eg = e8 * @abs(g) + 3e-5 * gd[1];
            const eu = e8 * @abs(u) + 3e-5 * ud[1];
            const bound = @abs(w) * (1.1 * eg * (@abs(u) + eu) + @abs(silu(g)) * eu) + 2.0 * e8 * @abs(ref) + 1e-6;
            t.changed += 1;
            if (!(@abs(y[r * N + c] - ref) <= bound)) t.miss += 1;
        }
    }
    return t;
}

fn caseFloat64() !void {
    try requireNax();
    const s = mlx.mlx_default_gpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    const runs = Runs.init();
    var key = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(key);
    try mlx.check(mlx.mlx_random_key(&key, 7));
    var x = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(x);
    try mlx.check(mlx.mlx_random_normal(&x, &[_]c_int{ @intCast(P), @intCast(K) }, 2, .bfloat16, 0, 1.0, key, s));
    const xh = try readF32(x, s);
    defer gpa.free(xh);
    const gate = try Bank.init(11);
    defer gate.deinit();
    const up = try Bank.init(13);
    defer up.deinit();
    var wts_h: [P]f32 = undefined;
    var rng = std.Random.DefaultPrng.init(17);
    for (&wts_h) |*w| w.* = 0.1 + 0.9 * rng.random().float(f32);
    const wts = mlx.mlx_array_new_data(&wts_h, &[_]c_int{@intCast(P)}, 1, .float32);
    defer _ = mlx.mlx_array_free(wts);

    // The plain gather.
    {
        const y = try run(false, x, &.{gate.dev}, &runs, wts, 0, s);
        defer gpa.free(y);
        const ok = tallyPlain(xh, gate, &runs, y, .none);
        if (ok.miss != 0) std.debug.print("decoded gather f64: {d} of {d} outputs past the bound\n", .{ ok.miss, ok.changed });
        try std.testing.expectEqual(@as(usize, 0), ok.miss);
        for ([_]Plant{ .next_expert, .late_row }) |p| {
            const pt = tallyPlain(xh, gate, &runs, y, p);
            try std.testing.expect(pt.miss * 2 >= pt.changed);
        }
    }
    // The gate+up with and without the clip (|g|, |u| have sd ~0.8 here; a 0.5 clip binds on most outputs).
    for ([_]f32{ 0, 0.5 }) |lim| {
        const y = try run(true, x, &.{ gate.dev, up.dev }, &runs, wts, lim, s);
        defer gpa.free(y);
        const ok = tallyGu(xh, gate, up, &runs, &wts_h, lim, y, .none);
        if (ok.miss != 0) std.debug.print("decoded gather gu (lim {d}) f64: {d} of {d} outputs past the bound\n", .{ lim, ok.miss, ok.changed });
        try std.testing.expectEqual(@as(usize, 0), ok.miss);
        for ([_]Plant{ .next_expert, .late_row }) |p| {
            const pt = tallyGu(xh, gate, up, &runs, &wts_h, lim, y, p);
            try std.testing.expect(pt.miss * 2 >= pt.changed);
        }
        if (lim > 0) {
            const nc = tallyGu(xh, gate, up, &runs, &wts_h, lim, y, .no_clip);
            try std.testing.expect(nc.changed > 0 and nc.miss * 2 >= nc.changed);
        }
    }
}

pub const suite = struct {
    pub const testFloat64 = caseFloat64;
};
