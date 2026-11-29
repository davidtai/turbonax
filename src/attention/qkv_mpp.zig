//! Packed-KV attention through matmul2d (mlx-serve's `msv_qkv_mpp`): a quantized K/V cache (affine 4 or 8 bits, groups
//! of 32..256, head dim 256), t_q 1..8 query rows per kv head, no mask or end-aligned causal. Per 32-key page it
//! dequantizes K into a threadgroup tile, runs QK through the matmul2d tensor op, keeps an online softmax per q row,
//! dequantizes V into the same tile, and accumulates PV into a cooperative running output that is rescaled when a row's
//! max grows. Each split emits (m, l, unnormalized O) partials, natural-log units; the caller merges them. Structure
//! after Inco Splash's q8 attention tile (Apache-2.0, see NOTICE). Moved from mlx-serve's
//! `sdk/blocks/attention/kv_quant_attn.zig` unchanged; the window, the declines, the query padding and the merge stay
//! there.
//!
//! Imports from the consumer's `sdk`: `mlx`, `mlx_device` (tests).

const std = @import("std");
const sdk = @import("sdk");
const mlx = sdk.mlx;

/// The matmul2d header (MetalPerformancePrimitives and the simdgroup headers), shared with the consumer's QSA score
/// sheet.
pub const HEADER: [:0]const u8 = @embedFile("qsa_score_header.metal");
pub const SOURCE: [:0]const u8 = @embedFile("qkv_mpp.metal");

pub const PAGE: c_int = 32;
pub const MAX_SPLITS: c_int = 128;
pub const PAGES_PER_SPLIT: c_int = 8;
pub const MAX_TQ: c_int = 8;
/// Head dim the kernel serves.
pub const DK: c_int = 256;
/// Past 56 padded rows the threadgroup arrays exceed Metal's 32 KiB.
pub const MAX_PADDED_ROWS: c_int = 56;

/// Key splits for `t_k` keys: one per 8 pages, 1..128.
pub fn splits(t_k: c_int) c_int {
    const pages = @divTrunc(t_k + PAGE - 1, PAGE);
    return std.math.clamp(@divTrunc(pages, PAGES_PER_SPLIT), 1, MAX_SPLITS);
}

/// Query rows padded to matmul2d's multiple of 8.
pub fn paddedRows(gqa: c_int, t_q: c_int) c_int {
    return @divTrunc(gqa * t_q + 7, 8) * 8;
}

/// One packed cache side: codes [1, Hkv, Tk, DK / (32 / bits)] uint32, scales and biases [1, Hkv, Tk, DK / gs].
pub const Packed = struct { q: mlx.mlx_array, scales: mlx.mlx_array, biases: mlx.mlx_array };

var kernel: ?mlx.mlx_fast_metal_kernel = null;
const CfgKey = struct { hkv: c_int, dk: c_int, bits: u8, gs: u32, gqa: c_int, tq: c_int, nsplit: c_int, dtype: mlx.mlx_dtype };
var cfgs: [@intCast(MAX_TQ + 1)]?mlx.mlx_fast_metal_kernel_config = @splat(null);
var cfg_keys: [@intCast(MAX_TQ + 1)]CfgKey = @splat(std.mem.zeroes(CfgKey));

/// One launch over `q` [Hkv, paddedRows(gqa, t_q), DK] (contiguous; row = group head * t_q + query row, pad rows
/// after): the partials m, l [Hkv, nsplit, M] and O [Hkv, nsplit, M, DK], all f32, in a vector the caller frees. A query
/// row r < gqa * t_q sees keys [0, t_k - t_q + 1 + r % t_q) (end-aligned causal; t_q 1 = every key); pad rows see every
/// key. Null = the kernel did not compile.
pub fn launch(s: mlx.mlx_stream, q: mlx.mlx_array, k: Packed, v: Packed, scale: f32, t_k: c_int, bits: u8, gs: u32, gqa: c_int, t_q: c_int, nsplit: c_int, qdt: mlx.mlx_dtype) !?mlx.mlx_vector_array {
    const qs = mlx.getShape(q);
    const h_kv: c_int = qs[0];
    const m_rows: c_int = qs[1];
    const dk: c_int = qs[2];
    if (kernel == null) {
        const input_names = [_][*:0]const u8{ "q", "kq", "ksc", "kbi", "vq", "vsc", "vbi", "scl", "tk" };
        const output_names = [_][*:0]const u8{ "m_out", "l_out", "o_out" };
        const in_vec = mlx.mlx_vector_string_new_data(&input_names, input_names.len);
        defer _ = mlx.mlx_vector_string_free(in_vec);
        const out_vec = mlx.mlx_vector_string_new_data(&output_names, output_names.len);
        defer _ = mlx.mlx_vector_string_free(out_vec);
        const kk = mlx.mlx_fast_metal_kernel_new("msv_qkv_mpp", in_vec, out_vec, SOURCE, HEADER, false, false);
        if (kk.ctx == null) return null;
        kernel = kk;
    }
    const slot: usize = @intCast(t_q);
    const key = CfgKey{ .hkv = h_kv, .dk = dk, .bits = bits, .gs = gs, .gqa = gqa, .tq = t_q, .nsplit = nsplit, .dtype = qdt };
    if (cfgs[slot] == null or !std.meta.eql(cfg_keys[slot], key)) {
        if (cfgs[slot]) |c| _ = mlx.mlx_fast_metal_kernel_config_free(c);
        cfgs[slot] = null;
        const config = mlx.mlx_fast_metal_kernel_config_new();
        errdefer _ = mlx.mlx_fast_metal_kernel_config_free(config);
        const ml_shape = [_]c_int{ h_kv, nsplit, m_rows };
        const o_shape = [_]c_int{ h_kv, nsplit, m_rows, dk };
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(config, &ml_shape, 3, .float32));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(config, &ml_shape, 3, .float32));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(config, &o_shape, 4, .float32));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(config, 256, h_kv, nsplit));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(config, 256, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(config, "T", qdt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(config, "BITS", @intCast(bits)));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(config, "GS", @intCast(gs)));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(config, "DK", dk));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(config, "GQA", gqa));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(config, "TQ", t_q));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(config, "MPAD", m_rows));
        cfgs[slot] = config;
        cfg_keys[slot] = key;
    }
    const one = [_]c_int{1};
    const scl_data = [_]f32{scale};
    const scl = mlx.mlx_array_new_data(&scl_data, &one, 1, .float32);
    defer _ = mlx.mlx_array_free(scl);
    const tk_data = [_]i32{t_k};
    const tk = mlx.mlx_array_new_data(&tk_data, &one, 1, .int32);
    defer _ = mlx.mlx_array_free(tk);
    const inputs_arr = [_]mlx.mlx_array{ q, k.q, k.scales, k.biases, v.q, v.scales, v.biases, scl, tk };
    const inputs_vec = mlx.mlx_vector_array_new_data(&inputs_arr, inputs_arr.len);
    defer _ = mlx.mlx_vector_array_free(inputs_vec);
    var outputs_vec = mlx.mlx_vector_array_new();
    errdefer _ = mlx.mlx_vector_array_free(outputs_vec);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&outputs_vec, kernel.?, inputs_vec, cfgs[slot].?, s));
    return outputs_vec;
}

// ---- Tests: the kernel against float64 attention, with planted controls --------------------------------------------
//
// Each output is checked against attention computed on the CPU in float64 from the operands the kernel reads: q as
// stored, K and V as scale x code + bias in f32 rounded to the tile's dtype (bf16). The partials are merged on the host
// in float64. Bound per output: |y - r| <= 2^-8 (sum_j p_j |v_j|) / (sum_j p_j) + 1e-5 (the probabilities' rounding
// into the PV tensor op, f32 sums). Planted controls the check must reject: the reference read from the next kv head,
// the kernel told one page fewer keys (up to ~1K keys), and (t_q > 1, a short cache) the reference without the causal
// limit. A plant passes only when
// most of the outputs it changes fail the bound.

const gpa = std.testing.allocator;
/// The head dim as a host index.
const D: usize = @intCast(DK);

fn requireNax() !void {
    mlx.installErrorHandler();
    if (mlx.noGpuBackend() or !sdk.mlx_device.naxAvailable()) return error.SkipZigTest;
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

fn bf16(x: f32) f32 {
    const b: u32 = @bitCast(x);
    const r: u32 = 0x7fff + ((b >> 16) & 1);
    return @bitCast((b +% r) & 0xffff0000);
}

/// A packed side [1, Hkv, Tk, DK] and its tile values (f32 dequant rounded to bf16) on the host.
const Side = struct {
    p: Packed,
    host: []f32,

    fn init(h_kv: c_int, t_k: c_int, bits: u8, gs: u32, seed: u64, s: mlx.mlx_stream) !Side {
        var key = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(key);
        try mlx.check(mlx.mlx_random_key(&key, seed));
        var xf = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(xf);
        try mlx.check(mlx.mlx_random_normal(&xf, &[_]c_int{ 1, h_kv, t_k, DK }, 4, .bfloat16, 0, 1.0, key, s));
        var qv = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(qv);
        try mlx.check(mlx.mlx_quantize(&qv, xf, mlx.mlx_optional_int.some(@intCast(gs)), mlx.mlx_optional_int.some(@intCast(bits)), "affine", .{}, s));
        var p: Packed = .{ .q = mlx.mlx_array_new(), .scales = mlx.mlx_array_new(), .biases = mlx.mlx_array_new() };
        errdefer freePacked(p);
        try mlx.check(mlx.mlx_vector_array_get(&p.q, qv, 0));
        try mlx.check(mlx.mlx_vector_array_get(&p.scales, qv, 1));
        try mlx.check(mlx.mlx_vector_array_get(&p.biases, qv, 2));
        var d = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(d);
        try mlx.check(mlx.mlx_dequantize(&d, p.q, p.scales, p.biases, mlx.mlx_optional_int.some(@intCast(gs)), mlx.mlx_optional_int.some(@intCast(bits)), "affine", .{}, .{ .value = .float32, .has_value = true }, s));
        const host = try readF32(d, s);
        for (host) |*x| x.* = bf16(x.*);
        return .{ .p = p, .host = host };
    }

    fn deinit(self: Side) void {
        freePacked(self.p);
        gpa.free(self.host);
    }

    fn row(self: Side, t_k: c_int, h: usize, j: usize) []const f32 {
        return self.host[(h * @as(usize, @intCast(t_k)) + j) * D ..][0..D];
    }
};

fn freePacked(p: Packed) void {
    _ = mlx.mlx_array_free(p.q);
    _ = mlx.mlx_array_free(p.scales);
    _ = mlx.mlx_array_free(p.biases);
}

const Case = struct { h_kv: c_int, gqa: c_int, t_q: c_int, t_k: c_int, bits: u8, gs: u32 };

/// The float64 reference row: attention of query `qr` over keys [0, lim) of head `h`; `bound` gets each column's bound.
fn refRow(k: Side, v: Side, t_k: c_int, h: usize, qr: []const f32, lim: usize, scale: f64, out: []f64, bound: []f64) !void {
    const sc = try gpa.alloc(f64, lim);
    defer gpa.free(sc);
    var mx: f64 = -std.math.inf(f64);
    for (0..lim) |j| {
        var acc: f64 = 0;
        for (qr, k.row(t_k, h, j)) |a, b| acc += @as(f64, a) * b;
        sc[j] = acc * scale;
        mx = @max(mx, sc[j]);
    }
    @memset(out, 0);
    @memset(bound, 0);
    var l: f64 = 0;
    for (0..lim) |j| {
        const p = @exp(sc[j] - mx);
        l += p;
        for (v.row(t_k, h, j), out, bound) |x, *o, *b| {
            o.* += p * x;
            b.* += p * @abs(@as(f64, x));
        }
    }
    for (out, bound) |*o, *b| {
        o.* /= l;
        b.* = b.* / l / 256.0 + 1e-5;
    }
}

/// The kernel's merged outputs [Hkv, M, DK] in float64.
fn mergedOut(outs: mlx.mlx_vector_array, c: Case, nsplit: c_int, s: mlx.mlx_stream) ![]f64 {
    var parts: [3][]f32 = undefined;
    var got: usize = 0;
    defer for (parts[0..got]) |p| gpa.free(p);
    for (0..3) |i| {
        var a = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(a);
        try mlx.check(mlx.mlx_vector_array_get(&a, outs, i));
        parts[i] = try readF32(a, s);
        got += 1;
    }
    const hk: usize = @intCast(c.h_kv);
    const m: usize = @intCast(paddedRows(c.gqa, c.t_q));
    const ns: usize = @intCast(nsplit);
    const out = try gpa.alloc(f64, hk * m * D);
    for (0..hk) |h| {
        for (0..m) |r| {
            var big: f64 = -1e30;
            for (0..ns) |si| big = @max(big, parts[0][(h * ns + si) * m + r]);
            var l: f64 = 0;
            const o = out[(h * m + r) * D ..][0..D];
            @memset(o, 0);
            for (0..ns) |si| {
                const w = @exp(@as(f64, parts[0][(h * ns + si) * m + r]) - big);
                l += parts[1][(h * ns + si) * m + r] * w;
                const src = parts[2][((h * ns + si) * m + r) * D ..][0..D];
                for (o, src) |*x, y| x.* += y * w;
            }
            for (o) |*x| x.* /= l;
        }
    }
    return out;
}

const Plant = enum { none, next_head, no_causal };

/// Outputs past the bound, and outputs whose reference the plant changed (all of them for `.none`).
const Tally = struct { miss: usize, changed: usize };

fn tally(c: Case, k: Side, v: Side, qh: []const f32, got: []const f64, plant: Plant) !Tally {
    const hk: usize = @intCast(c.h_kv);
    const m: usize = @intCast(paddedRows(c.gqa, c.t_q));
    const mr: usize = @intCast(c.gqa * c.t_q);
    const tq: usize = @intCast(c.t_q);
    const tk: usize = @intCast(c.t_k);
    const scale: f64 = 1.0 / 16.0;
    var ref: [D]f64 = undefined;
    var bound: [D]f64 = undefined;
    var t: Tally = .{ .miss = 0, .changed = 0 };
    for (0..hk) |h| {
        for (0..m) |r| {
            const causal = if (r < mr) tk - tq + 1 + r % tq else tk;
            const lim = if (plant == .no_causal) tk else causal;
            if (plant == .no_causal and lim == causal) continue;
            const rh = if (plant == .next_head) (h + 1) % hk else h;
            try refRow(k, v, c.t_k, rh, qh[(h * m + r) * D ..][0..D], lim, scale, &ref, &bound);
            const y = got[(h * m + r) * D ..][0..D];
            for (y, ref, bound) |a, b, e| {
                t.changed += 1;
                if (!(@abs(a - b) <= e)) t.miss += 1;
            }
        }
    }
    return t;
}

fn runCase(c: Case, seed: u64) !void {
    const s = mlx.mlx_default_gpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    const k = try Side.init(c.h_kv, c.t_k, c.bits, c.gs, seed, s);
    defer k.deinit();
    const v = try Side.init(c.h_kv, c.t_k, c.bits, c.gs, seed + 1, s);
    defer v.deinit();
    const m = paddedRows(c.gqa, c.t_q);
    var key = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(key);
    try mlx.check(mlx.mlx_random_key(&key, seed + 2));
    var q = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(q);
    try mlx.check(mlx.mlx_random_normal(&q, &[_]c_int{ c.h_kv, m, DK }, 3, .bfloat16, 0, 1.0, key, s));
    const qh = try readF32(q, s);
    defer gpa.free(qh);
    const nsplit = splits(c.t_k);

    // The kernel at the case's length.
    {
        const outs = (try launch(s, q, k.p, v.p, 1.0 / 16.0, c.t_k, c.bits, c.gs, c.gqa, c.t_q, nsplit, .bfloat16)) orelse return error.KernelDeclined;
        defer _ = mlx.mlx_vector_array_free(outs);
        const got = try mergedOut(outs, c, nsplit, s);
        defer gpa.free(got);
        const ok = try tally(c, k, v, qh, got, .none);
        if (ok.miss != 0) std.debug.print("qkv_mpp f64 {any}: {d} of {d} outputs past the bound\n", .{ c, ok.miss, ok.changed });
        try std.testing.expectEqual(@as(usize, 0), ok.miss);
        const nh = try tally(c, k, v, qh, got, .next_head);
        try std.testing.expect(nh.miss * 2 >= nh.changed);
        // Up to t_q - 1 extra keys move an output measurably only in a short cache.
        if (c.t_q > 1 and c.t_k <= 128) {
            const nc = try tally(c, k, v, qh, got, .no_causal);
            try std.testing.expect(nc.changed > 0 and nc.miss * 2 >= nc.changed);
        }
    }
    // Plant: the kernel told one page fewer keys than the reference reads (a page is a measurable share of the
    // weight up to ~1K keys).
    if (c.t_k <= 1024) {
        const outs = (try launch(s, q, k.p, v.p, 1.0 / 16.0, c.t_k - PAGE, c.bits, c.gs, c.gqa, c.t_q, nsplit, .bfloat16)) orelse return error.KernelDeclined;
        defer _ = mlx.mlx_vector_array_free(outs);
        const got = try mergedOut(outs, c, nsplit, s);
        defer gpa.free(got);
        const short = try tally(c, k, v, qh, got, .none);
        try std.testing.expect(short.miss * 2 >= short.changed);
    }
}

fn caseFloat64() !void {
    try requireNax();
    // 24/4 hd 256 (qwen3_5's live geometry) at kv8 g64, t_q 4, a partial last page, 2 splits.
    try runCase(.{ .h_kv = 4, .gqa = 6, .t_q = 4, .t_k = 700, .bits = 8, .gs = 64 }, 11);
    // kv4 g32, t_q 8 at GQA 2 (16 padded rows), 11 splits.
    try runCase(.{ .h_kv = 8, .gqa = 2, .t_q = 8, .t_k = 3000, .bits = 4, .gs = 32 }, 23);
    // One decode row (no mask) at kv4 g64.
    try runCase(.{ .h_kv = 4, .gqa = 6, .t_q = 1, .t_k = 700, .bits = 4, .gs = 64 }, 37);
    // A short cache: t_q 8 over 72 keys (the causal limit cuts up to 7 of them), GQA 7 (56 padded rows, the limit).
    try runCase(.{ .h_kv = 2, .gqa = 7, .t_q = 8, .t_k = 72, .bits = 8, .gs = 128 }, 41);
}

pub const suite = struct {
    pub const testFloat64 = caseFloat64;
};
