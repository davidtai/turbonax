//! The int8 tile GEMM of mlx-serve's W8A8 linears: y = x . w^T over int8 x [M, K] and int8 w [N, K], the int32 sums
//! scaled once, T(float(sum) * xs[m] * ws[n]) (`gemmI8`'s formula and order, so the same bits), or with `swiglu`
//! `silu(gate) * up` over a weight whose rows interleave (gate j, up j): [M, N / 2].
//!
//! A BM x BN output tile per threadgroup (four simdgroups share one tensor op), K stepped by 64, tiles row-major: BM 128
//! x BN 64 below 8,192 rows, 64 x 128 from 8,192. The rotation and the quantizer of the activation stay with the
//! consumer (they are not a GEMM).
//!
//! Imports from the consumer's `sdk`: `mlx` (mlx-serve's `mlx/ffi.zig`).

const std = @import("std");
const sdk = @import("sdk");
const mlx = sdk.mlx;
const bf64 = @import("w8a8_block_f64.zig");
const host = @import("../host.zig");
const arrays = @import("../arrays.zig");

/// The tensor ops' header (Metal Performance Primitives) and the held-element rule (src/mpp.metal).
pub const HEADER = @embedFile("../mpp.metal");

/// A BM x BN output tile per threadgroup (four simdgroups share one tensor op),
/// K stepped by 64, tiles row-major. The epilogue follows (`EPI_*`).
pub const GEMM_BODY = @embedFile("w8a8_gemm_body.metal");
pub const GEMM_OPT_SRC = @embedFile("w8a8_gemm_opt.metal");

/// Full tiles store through the destination tensor; an edge tile stores
/// element by element, since the tensor store does not clip.
pub const EPI_PLAIN = @embedFile("w8a8_epi_plain.metal");

/// `silu(gate) * up` on a weight whose rows interleave (gate j, up j): a thread
/// holds runs of four consecutive columns of one row, i.e. two whole pairs.
pub const EPI_SWIGLU = @embedFile("w8a8_epi_swiglu.metal");

var gemm_kernel: ?mlx.mlx_fast_metal_kernel = null;
var swiglu_kernel: ?mlx.mlx_fast_metal_kernel = null;
const GemmKey = struct { m: c_int, n: c_int, dt: mlx.mlx_dtype, swiglu: bool };
var gemm_cfg: std.AutoHashMapUnmanaged(GemmKey, mlx.mlx_fast_metal_kernel_config) = .{};

fn newKernel(name: [*:0]const u8, ins: []const [*:0]const u8, outs: []const [*:0]const u8, src: [*:0]const u8, header: [*:0]const u8) !mlx.mlx_fast_metal_kernel {
    const iv = mlx.mlx_vector_string_new_data(ins.ptr, ins.len);
    defer _ = mlx.mlx_vector_string_free(iv);
    const ov = mlx.mlx_vector_string_new_data(outs.ptr, outs.len);
    defer _ = mlx.mlx_vector_string_free(ov);
    const k = mlx.mlx_fast_metal_kernel_new(name, iv, ov, src, header, true, false);
    if (k.ctx == null) return error.MetalKernelCompileFailed;
    return k;
}

/// The tile rows of a call: tall tiles below 8,192 rows, wide ones from there (measured on M5 Ultra).
pub fn tileRows(m: c_int) c_int {
    return if (m < 8192) 128 else 64;
}

fn gemmConfig(key: GemmKey) !mlx.mlx_fast_metal_kernel_config {
    if (gemm_cfg.get(key)) |c| return c;
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    errdefer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    const out_n = if (key.swiglu) @divExact(key.n, 2) else key.n;
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ key.m, out_n }, 2, key.dt));
    const bm: c_int = tileRows(key.m);
    const bn: c_int = @divExact(8192, bm);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, @divTrunc(key.n + bn - 1, bn) * 128, @divTrunc(key.m + bm - 1, bm), 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, 128, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", key.dt));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "BM", bm));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "BN", bn));
    try gemm_cfg.put(std.heap.c_allocator, key, cfg);
    return cfg;
}

/// `xq @ wq^T` in `dt`: [M, N], or [M, N / 2] `silu(gate) * up` when `swiglu` (`wq`'s rows interleaved gate/up).
/// `xq` int8 [M, K], `xs` f32 [M], `wq` int8 [N, K], `ws` f32 [N]. The caller frees the result.
pub fn gemm(xq: mlx.mlx_array, xs: mlx.mlx_array, wq: mlx.mlx_array, ws: mlx.mlx_array, dt: mlx.mlx_dtype, swiglu: bool, s: mlx.mlx_stream) !mlx.mlx_array {
    const m = mlx.getShape(xq)[0];
    const n = mlx.getShape(wq)[0];
    const kp = if (swiglu) &swiglu_kernel else &gemm_kernel;
    if (kp.* == null) kp.* = if (swiglu)
        try newKernel("msv_w8a8_swiglu", &.{ "xq", "wq", "xs", "ws" }, &.{"y"}, GEMM_BODY ++ EPI_SWIGLU, HEADER)
    else
        try newKernel("msv_w8a8_gemm", &.{ "xq", "wq", "xs", "ws" }, &.{"y"}, GEMM_BODY ++ EPI_PLAIN, HEADER);
    const inputs = [_]mlx.mlx_array{ xq, wq, xs, ws };
    const iv = mlx.mlx_vector_array_new_data(&inputs, inputs.len);
    defer _ = mlx.mlx_vector_array_free(iv);
    var outs = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(outs);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&outs, kp.*.?, iv, try gemmConfig(.{ .m = m, .n = n, .dt = dt, .swiglu = swiglu }), s));
    var y = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_vector_array_get(&y, outs, 0));
    return y;
}

const GemmOptKey = struct { m: c_int, n: c_int, dt: mlx.mlx_dtype, bm: c_int, bn: c_int, bk: c_int, nsg: c_int, swz: c_int };
var g_gemm_opt_mu: std.c.pthread_mutex_t = .{};
var gemm_opt_kernel: ?mlx.mlx_fast_metal_kernel = null;
var gemm_opt_cfg: std.AutoHashMapUnmanaged(GemmOptKey, mlx.mlx_fast_metal_kernel_config) = .{};

fn gemmOptConfig(key: GemmOptKey) !mlx.mlx_fast_metal_kernel_config {
    if (gemm_opt_cfg.get(key)) |c| return c;
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    errdefer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ key.m, key.n }, 2, key.dt));
    const m_tiles = @divTrunc(key.m + key.bm - 1, key.bm);
    const n_tiles = @divTrunc(key.n + key.bn - 1, key.bn);
    const nt = key.nsg * 32;
    if (key.swz > 0) {
        const n_strips = @divTrunc(n_tiles + key.swz - 1, key.swz);
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, m_tiles * key.swz * nt, n_strips, 1));
    } else {
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, n_tiles * nt, m_tiles, 1));
    }
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, nt, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", key.dt));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "BM", key.bm));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "BN", key.bn));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "BK", key.bk));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "NSG", key.nsg));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "SWZ", key.swz));
    try gemm_opt_cfg.put(std.heap.c_allocator, key, cfg);
    return cfg;
}

/// CTA-swizzled 8-SG `matmul2d` W8A8 GEMM (`w8a8_gemm_opt.metal`). Falls back to `gemm` when `K % bk != 0`.
pub fn gemmOpt(
    xq: mlx.mlx_array,
    xs: mlx.mlx_array,
    wq: mlx.mlx_array,
    ws: mlx.mlx_array,
    dt: mlx.mlx_dtype,
    bm: c_int,
    bn: c_int,
    bk: c_int,
    nsg: c_int,
    swz: c_int,
    s: mlx.mlx_stream,
) !mlx.mlx_array {
    const xsh = mlx.getShape(xq);
    const wsh = mlx.getShape(wq);
    const m = xsh[0];
    const k = xsh[1];
    const n = wsh[0];
    if (bk <= 0 or @rem(k, bk) != 0) return gemm(xq, xs, wq, ws, dt, false, s);
    var kern: mlx.mlx_fast_metal_kernel = undefined;
    var cfg: mlx.mlx_fast_metal_kernel_config = undefined;
    {
        _ = std.c.pthread_mutex_lock(&g_gemm_opt_mu);
        defer _ = std.c.pthread_mutex_unlock(&g_gemm_opt_mu);
        if (gemm_opt_kernel == null) gemm_opt_kernel = try newKernel("msv_w8a8_gemm_opt", &.{ "xq", "wq", "xs", "ws" }, &.{"y"}, GEMM_OPT_SRC, HEADER);
        kern = gemm_opt_kernel.?;
        cfg = try gemmOptConfig(.{ .m = m, .n = n, .dt = dt, .bm = bm, .bn = bn, .bk = bk, .nsg = nsg, .swz = swz });
    }
    const inputs = [_]mlx.mlx_array{ xq, wq, xs, ws };
    const iv = mlx.mlx_vector_array_new_data(&inputs, inputs.len);
    defer _ = mlx.mlx_vector_array_free(iv);
    var outs = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(outs);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&outs, kern, iv, cfg, s));
    var y = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_vector_array_get(&y, outs, 0));
    return y;
}

// ── Fused M = 1..16 NAX Narrow INT8xINT8 (`gemmI8NarrowFused`, NARROW_OP == 3) ──

pub const NARROW_SOURCE = @embedFile("hint8_nax_narrow.metal");
const SRC_NARROW_FUSED: [*:0]const u8 = "#define NARROW_OP 3\n#define NSG 4\n" ++ NARROW_SOURCE;

pub const narrow_fused_max_m: c_int = 16;
pub const narrow_fused_nsg: c_int = 4;
pub const narrow_fused_max_k: c_int = 65536;

var g_narrow_fused_mu: std.c.pthread_mutex_t = .{};
var narrow_fused_kernels: [3]?mlx.mlx_fast_metal_kernel = .{ null, null, null };

fn narrowFusedKernel(in_dt: mlx.mlx_dtype) !mlx.mlx_fast_metal_kernel {
    _ = std.c.pthread_mutex_lock(&g_narrow_fused_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_narrow_fused_mu);
    const idx: usize = switch (in_dt) {
        .bfloat16 => 0,
        .float16 => 1,
        .float32 => 2,
        else => return error.TurboNaxBadShape,
    };
    if (narrow_fused_kernels[idx]) |kern| return kern;
    const names = [3][*:0]const u8{
        "tnx_gemm_i8_narrow_fused_bf16",
        "tnx_gemm_i8_narrow_fused_f16",
        "tnx_gemm_i8_narrow_fused_f32",
    };
    const kern = try newKernel(
        names[idx],
        &.{ "x", "wq", "ws" },
        &.{"y"},
        SRC_NARROW_FUSED,
        HEADER,
    );
    narrow_fused_kernels[idx] = kern;
    return kern;
}

/// Why `gemmI8NarrowFused` refuses a call, or null when it takes it.
pub fn refusalGemmI8NarrowFused(x: mlx.mlx_array, wq: mlx.mlx_array, ws: mlx.mlx_array, out: mlx.mlx_dtype) ?[]const u8 {
    const xsh = mlx.getShape(x);
    const wqs = mlx.getShape(wq);
    if (xsh.len != 2 or wqs.len != 2 or xsh[1] != wqs[1]) return "x and wq must be [M, K] and [N, K]";
    const m = xsh[0];
    const n = wqs[0];
    const k = xsh[1];
    if (m < 1 or m > narrow_fused_max_m) return "M must be 1 to 16";
    if (n < 64 or @rem(n, 64) != 0) return "N must be a positive multiple of 64";
    if (k < 256 or @rem(k, 256) != 0 or k > narrow_fused_max_k) return "K must be a multiple of 256 from 256 to 65536";
    const xdt = mlx.mlx_array_dtype(x);
    if (xdt != .bfloat16 and xdt != .float16 and xdt != .float32) return "x must be bf16, f16 or f32";
    if (mlx.mlx_array_dtype(wq) != .int8) return "wq must be int8";
    if (mlx.mlx_array_dtype(ws) != .float32) return "ws must be f32";
    const wss = mlx.getShape(ws);
    if (wss.len != 1 or wss[0] != n) return "ws must be [N]";
    if (out != .bfloat16 and out != .float16 and out != .float32) return "the output must be bf16, f16 or f32";
    const tn: i64 = @divExact(n, 64);
    if (tn * narrow_fused_nsg * 32 > std.math.maxInt(c_int)) return "the grid is too large";
    return null;
}

/// Single-launch fused H=256 rotation + per-256-block INT8 activation quantization + `16 x 64` NAX GEMM
/// for `1 <= M <= 16` against RF weights (`wq [N, K]` int8, `ws [N]` f32, `K % 256 == 0`, `N % 64 == 0`).
/// Caller frees the returned `[M, N]` array.
pub fn gemmI8NarrowFused(x: mlx.mlx_array, wq: mlx.mlx_array, ws: mlx.mlx_array, out: mlx.mlx_dtype, s: mlx.mlx_stream) !mlx.mlx_array {
    if (refusalGemmI8NarrowFused(x, wq, ws, out)) |why| {
        std.debug.print("turbonax: gemmI8NarrowFused refused: {s}\n", .{why});
        return error.TurboNaxBadShape;
    }
    const xsh = mlx.getShape(x);
    const wqs = mlx.getShape(wq);
    const m = xsh[0];
    const n = wqs[0];
    const kern = try narrowFusedKernel(mlx.mlx_array_dtype(x));
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    const osh = [_]c_int{ m, n };
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &osh, osh.len, out));
    const tn: c_int = @divExact(n, 64);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, tn * narrow_fused_nsg * 32, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, narrow_fused_nsg * 32, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", out));
    const max_m: c_int = if (m <= 8) 8 else 16;
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "MAX_M", max_m));
    const ins = [_]mlx.mlx_array{ x, wq, ws };
    const iv = mlx.mlx_vector_array_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, kern, iv, cfg, s));
    var y = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(y);
    try mlx.check(mlx.mlx_vector_array_get(&y, ov, 0));
    return y;
}

// ── Fused narrow oracle & CPU/GPU tests ──

/// Host oracle for `gemmI8NarrowFused` (`NARROW_OP == 3`):
/// `x` is rotated and quantized per 256-block (`xq_blk`), `w` is RF quantized (`wq_rf` with `ws [N]`),
/// accumulated over `nsg_cnt` contiguous 256-block slices in f32, then multiplied by `ws[col_i]` once.
pub fn foldNarrowFusedOracle(xq_blk: *const bf64.Quant, row_i: usize, wq_rf: *const bf64.Quant, col_i: usize, nsg_cnt: usize) f32 {
    const k_dim = xq_blk.k;
    const nb_cnt = k_dim / 256;
    const per_sg = (nb_cnt + nsg_cnt - 1) / nsg_cnt;
    var tot_acc: f32 = 0;
    for (0..nsg_cnt) |sg_i| {
        const g0_idx = sg_i * per_sg;
        if (g0_idx >= nb_cnt) break;
        const g1_idx = @min(nb_cnt, g0_idx + per_sg);
        var sg_acc: f32 = 0;
        for (g0_idx..g1_idx) |blk_i| {
            const dot_g: f32 = @floatFromInt(bf64.dotCodes(xq_blk, row_i, wq_rf, col_i, blk_i * 256, 256));
            const xs_v = xq_blk.s[row_i * nb_cnt + blk_i];
            sg_acc = @mulAdd(f32, dot_g, xs_v, sg_acc);
        }
        tot_acc += sg_acc;
    }
    return tot_acc * wq_rf.s[col_i];
}

fn fillNormalFused(buf: []f32, seed: u64, dt: mlx.mlx_dtype) void {
    var prng = std.Random.DefaultPrng.init(seed);
    const rng = prng.random();
    for (buf) |*slot_ptr| {
        const val = rng.floatNorm(f32);
        slot_ptr.* = switch (dt) {
            .bfloat16 => host.bf16Value(host.bf16Bits(val)),
            .float16 => @floatCast(@as(f16, @floatCast(val))),
            else => val,
        };
    }
}

fn outKindFused(dt: mlx.mlx_dtype) bf64.Out {
    return switch (dt) {
        .bfloat16 => .bf16,
        .float16 => .f16,
        else => .f32,
    };
}

fn errHandlerFused(text: [*:0]const u8, _: ?*anyopaque) callconv(.c) void {
    std.debug.print("[mlx] {s}\n", .{std.mem.span(text)});
}

/// MLX-free CPU test for `foldNarrowFusedOracle`: verifies quantized fused fold against float64 dot product
/// and checks planted row-shift mismatch fails.
pub fn checkNarrowFusedHostOracle() !void {
    const alloc = std.testing.allocator;
    const m_cnt: usize = 8;
    const n_cnt: usize = 64;
    const k_cnt: usize = 2304;
    const x_vals = try alloc.alloc(f32, m_cnt * k_cnt);
    defer alloc.free(x_vals);
    const w_vals = try alloc.alloc(f32, n_cnt * k_cnt);
    defer alloc.free(w_vals);
    fillNormalFused(x_vals, 0xD001, .bfloat16);
    fillNormalFused(w_vals, 0xD002, .float32);

    var xq_blk = try bf64.quantizeActSmallMOracle(alloc, x_vals, m_cnt, k_cnt, true);
    defer xq_blk.deinit(alloc);
    var wq_rf = try bf64.quantizeActSmallMOracle(alloc, w_vals, n_cnt, k_cnt, false);
    defer wq_rf.deinit(alloc);

    var err_sq: f64 = 0;
    var ref_sq: f64 = 0;
    var shift_err: usize = 0;
    for (0..m_cnt) |row_idx| {
        const xr = x_vals[row_idx * k_cnt ..][0..k_cnt];
        for (0..n_cnt) |col_idx| {
            const got_val: f64 = foldNarrowFusedOracle(&xq_blk, row_idx, &wq_rf, col_idx, @intCast(narrow_fused_nsg));
            const wr = w_vals[col_idx * k_cnt ..][0..k_cnt];
            var f64_dot: f64 = 0;
            for (0..k_cnt) |k_idx| f64_dot += @as(f64, xr[k_idx]) * @as(f64, wr[k_idx]);
            const diff = got_val - f64_dot;
            err_sq += diff * diff;
            ref_sq += f64_dot * f64_dot;

            const shifted_val: f64 = foldNarrowFusedOracle(&xq_blk, (row_idx + 1) % m_cnt, &wq_rf, col_idx, @intCast(narrow_fused_nsg));
            if (shifted_val != got_val) shift_err += 1;
        }
    }
    const rel_l2 = if (ref_sq > 0) @sqrt(err_sq / ref_sq) else @sqrt(err_sq);
    try std.testing.expect(rel_l2 < 0.03);
    try std.testing.expect(shift_err * 2 > m_cnt * n_cnt);
}

fn checkNarrowFusedGpuCase(m_cnt: usize, n_cnt: usize, k_cnt: usize, in_dt: mlx.mlx_dtype, out_dt: mlx.mlx_dtype, seed: u64, s: mlx.mlx_stream) !bool {
    const alloc = std.heap.c_allocator;
    const x_vals = try alloc.alloc(f32, m_cnt * k_cnt);
    defer alloc.free(x_vals);
    const w_vals = try alloc.alloc(f32, n_cnt * k_cnt);
    defer alloc.free(w_vals);
    fillNormalFused(x_vals, seed, in_dt);
    fillNormalFused(w_vals, seed + 1, .float32);

    var xq_blk = try bf64.quantizeActSmallMOracle(alloc, x_vals, m_cnt, k_cnt, true);
    defer xq_blk.deinit(alloc);
    var wq_rf = try bf64.quantizeActSmallMOracle(alloc, w_vals, n_cnt, k_cnt, false);
    defer wq_rf.deinit(alloc);

    const x_f32_arr = mlx.mlx_array_new_data(x_vals.ptr, &[_]c_int{ @intCast(m_cnt), @intCast(k_cnt) }, 2, .float32);
    defer _ = mlx.mlx_array_free(x_f32_arr);
    var x_cast = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(x_cast);
    const x_in = if (in_dt == .float32) x_f32_arr else blk: {
        try mlx.check(mlx.mlx_astype(&x_cast, x_f32_arr, in_dt, s));
        break :blk x_cast;
    };

    const w_arr = arrays.array(.i8, std.mem.sliceAsBytes(wq_rf.q), n_cnt, k_cnt);
    defer _ = mlx.mlx_array_free(w_arr);
    const ws_arr = arrays.vector(wq_rf.s);
    defer _ = mlx.mlx_array_free(ws_arr);

    const y = try gemmI8NarrowFused(x_in, w_arr, ws_arr, out_dt, s);
    defer _ = mlx.mlx_array_free(y);
    try mlx.check(mlx.mlx_array_eval(y));

    const out_kind = outKindFused(out_dt);
    const V = 8;
    var bit_bad: usize = 0;
    var err_sq: f64 = 0;
    var ref_sq: f64 = 0;
    for (0..m_cnt) |row_idx| {
        const xr = x_vals[row_idx * k_cnt ..][0..k_cnt];
        for (0..n_cnt) |col_idx| {
            const want_val = bf64.roundOut(out_kind, foldNarrowFusedOracle(&xq_blk, row_idx, &wq_rf, col_idx, @intCast(narrow_fused_nsg)));
            const got_val = arrays.outAt(y, out_dt, row_idx * n_cnt + col_idx);
            if (got_val != want_val) bit_bad += 1;

            const wr = w_vals[col_idx * k_cnt ..][0..k_cnt];
            var bacc: @Vector(V, f64) = @splat(0);
            var k_idx: usize = 0;
            while (k_idx + V <= k_cnt) : (k_idx += V) {
                const xv_vec: @Vector(V, f64) = @floatCast(@as(@Vector(V, f32), xr[k_idx..][0..V].*));
                const wv_vec: @Vector(V, f64) = @floatCast(@as(@Vector(V, f32), wr[k_idx..][0..V].*));
                bacc += xv_vec * wv_vec;
            }
            var f64_dot = @reduce(.Add, bacc);
            while (k_idx < k_cnt) : (k_idx += 1) f64_dot += @as(f64, xr[k_idx]) * @as(f64, wr[k_idx]);
            const diff = got_val - f64_dot;
            err_sq += diff * diff;
            ref_sq += f64_dot * f64_dot;
        }
    }
    const rel_l2 = if (ref_sq > 0) @sqrt(err_sq / ref_sq) else @sqrt(err_sq);
    const pass = bit_bad == 0 and rel_l2 < 0.03;
    if (!pass) {
        std.debug.print("gpu-nax gemmI8NarrowFused {d}x{d}x{d} in={d} out={d}: bit_bad={d} rel_l2={e:.3} -> FAIL\n", .{
            m_cnt, n_cnt, k_cnt, @intFromEnum(in_dt), @intFromEnum(out_dt), bit_bad, rel_l2,
        });
    }
    return pass;
}

fn checkNarrowFusedPlantsAndRefusals(s: mlx.mlx_stream) !bool {
    const alloc = std.heap.c_allocator;
    var ok = true;

    // Planted corruptions on M=8, N=64, K=2304
    {
        const m_cnt: usize = 8;
        const n_cnt: usize = 64;
        const k_cnt: usize = 2304;
        const x_vals = try alloc.alloc(f32, m_cnt * k_cnt);
        defer alloc.free(x_vals);
        const w_vals = try alloc.alloc(f32, n_cnt * k_cnt);
        defer alloc.free(w_vals);
        fillNormalFused(x_vals, 0xE100, .float32);
        fillNormalFused(w_vals, 0xE200, .float32);

        var xq_blk = try bf64.quantizeActSmallMOracle(alloc, x_vals, m_cnt, k_cnt, true);
        defer xq_blk.deinit(alloc);
        var wq_rf = try bf64.quantizeActSmallMOracle(alloc, w_vals, n_cnt, k_cnt, false);
        defer wq_rf.deinit(alloc);

        const x_arr = mlx.mlx_array_new_data(x_vals.ptr, &[_]c_int{ @intCast(m_cnt), @intCast(k_cnt) }, 2, .float32);
        defer _ = mlx.mlx_array_free(x_arr);
        const w_arr = arrays.array(.i8, std.mem.sliceAsBytes(wq_rf.q), n_cnt, k_cnt);
        defer _ = mlx.mlx_array_free(w_arr);
        const ws_arr = arrays.vector(wq_rf.s);
        defer _ = mlx.mlx_array_free(ws_arr);

        // Plant 1: shift x rows by 1
        const x_shift = try alloc.alloc(f32, x_vals.len);
        defer alloc.free(x_shift);
        @memcpy(x_shift[0 .. (m_cnt - 1) * k_cnt], x_vals[k_cnt..]);
        @memcpy(x_shift[(m_cnt - 1) * k_cnt ..], x_vals[0..k_cnt]);
        const xs_arr = mlx.mlx_array_new_data(x_shift.ptr, &[_]c_int{ @intCast(m_cnt), @intCast(k_cnt) }, 2, .float32);
        defer _ = mlx.mlx_array_free(xs_arr);
        const y_p1 = try gemmI8NarrowFused(xs_arr, w_arr, ws_arr, .float32, s);
        defer _ = mlx.mlx_array_free(y_p1);
        try mlx.check(mlx.mlx_array_eval(y_p1));

        var err_p1: usize = 0;
        for (0..m_cnt) |row_i| {
            for (0..n_cnt) |col_i| {
                const want_v = foldNarrowFusedOracle(&xq_blk, row_i, &wq_rf, col_i, @intCast(narrow_fused_nsg));
                if (arrays.outAt(y_p1, .float32, row_i * n_cnt + col_i) != want_v) err_p1 += 1;
            }
        }
        ok = ok and (err_p1 * 2 > m_cnt * n_cnt);

        // Plant 2: shift ws by 1
        const ws_shift = try alloc.alloc(f32, wq_rf.s.len);
        defer alloc.free(ws_shift);
        for (0..n_cnt) |col_i| ws_shift[col_i] = wq_rf.s[(col_i + 1) % n_cnt];
        const wss_arr = arrays.vector(ws_shift);
        defer _ = mlx.mlx_array_free(wss_arr);
        const y_p2 = try gemmI8NarrowFused(x_arr, w_arr, wss_arr, .float32, s);
        defer _ = mlx.mlx_array_free(y_p2);
        try mlx.check(mlx.mlx_array_eval(y_p2));

        var err_p2: usize = 0;
        for (0..m_cnt) |row_i| {
            for (0..n_cnt) |col_i| {
                const want_v = foldNarrowFusedOracle(&xq_blk, row_i, &wq_rf, col_i, @intCast(narrow_fused_nsg));
                if (arrays.outAt(y_p2, .float32, row_i * n_cnt + col_i) != want_v) err_p2 += 1;
            }
        }
        ok = ok and (err_p2 * 2 > m_cnt * n_cnt);
    }

    // Refusals by name
    {
        const zf = try alloc.alloc(f32, 17 * 384);
        defer alloc.free(zf);
        @memset(zf, 0);
        const zi = try alloc.alloc(u8, 65 * 384);
        defer alloc.free(zi);
        @memset(zi, 0);

        const x_m8 = mlx.mlx_array_new_data(zf.ptr, &[_]c_int{ 8, 256 }, 2, .float32);
        defer _ = mlx.mlx_array_free(x_m8);
        const x_m17 = mlx.mlx_array_new_data(zf.ptr, &[_]c_int{ 17, 256 }, 2, .float32);
        defer _ = mlx.mlx_array_free(x_m17);
        const x_k128 = mlx.mlx_array_new_data(zf.ptr, &[_]c_int{ 8, 128 }, 2, .float32);
        defer _ = mlx.mlx_array_free(x_k128);
        const x_k384 = mlx.mlx_array_new_data(zf.ptr, &[_]c_int{ 8, 384 }, 2, .float32);
        defer _ = mlx.mlx_array_free(x_k384);
        const x_i8 = arrays.array(.i8, zi[0 .. 8 * 256], 8, 256);
        defer _ = mlx.mlx_array_free(x_i8);

        const wq_ok = arrays.array(.i8, zi[0 .. 64 * 256], 64, 256);
        defer _ = mlx.mlx_array_free(wq_ok);
        const wq_n65 = arrays.array(.i8, zi[0 .. 65 * 256], 65, 256);
        defer _ = mlx.mlx_array_free(wq_n65);
        const wq_k384 = arrays.array(.i8, zi[0 .. 64 * 384], 64, 384);
        defer _ = mlx.mlx_array_free(wq_k384);
        var wq_bf16 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(wq_bf16);
        try mlx.check(mlx.mlx_astype(&wq_bf16, wq_ok, .bfloat16, s));

        const ws_ok = mlx.mlx_array_new_data(zf.ptr, &[_]c_int{64}, 1, .float32);
        defer _ = mlx.mlx_array_free(ws_ok);
        const ws_2d = mlx.mlx_array_new_data(zf.ptr, &[_]c_int{ 64, 1 }, 2, .float32);
        defer _ = mlx.mlx_array_free(ws_2d);
        var ws_bf16 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(ws_bf16);
        try mlx.check(mlx.mlx_astype(&ws_bf16, ws_ok, .bfloat16, s));

        ok = ok and (refusalGemmI8NarrowFused(x_m17, wq_ok, ws_ok, .bfloat16) != null);
        ok = ok and (refusalGemmI8NarrowFused(x_k128, wq_ok, ws_ok, .bfloat16) != null);
        ok = ok and (refusalGemmI8NarrowFused(x_k384, wq_k384, ws_ok, .bfloat16) != null);
        ok = ok and (refusalGemmI8NarrowFused(x_i8, wq_ok, ws_ok, .bfloat16) != null);
        ok = ok and (refusalGemmI8NarrowFused(x_m8, wq_n65, ws_ok, .bfloat16) != null);
        ok = ok and (refusalGemmI8NarrowFused(x_m8, wq_bf16, ws_ok, .bfloat16) != null);
        ok = ok and (refusalGemmI8NarrowFused(x_m8, wq_ok, ws_2d, .bfloat16) != null);
        ok = ok and (refusalGemmI8NarrowFused(x_m8, wq_ok, ws_bf16, .bfloat16) != null);
        ok = ok and (refusalGemmI8NarrowFused(x_m8, wq_ok, ws_ok, .int32) != null);
        ok = ok and (refusalGemmI8NarrowFused(x_m8, wq_ok, ws_ok, .bfloat16) == null);
        ok = ok and (refusalGemmI8NarrowFused(x_m8, wq_ok, ws_ok, .float16) == null);
        ok = ok and (refusalGemmI8NarrowFused(x_m8, wq_ok, ws_ok, .float32) == null);
    }

    return ok;
}

/// GPU correctness test for `gemmI8NarrowFused` (`NARROW_OP == 3`, `M = 1..16`, RF weights).
pub fn gemmI8NarrowFusedCorrectness() !void {
    if (!sdk.mlx_device.naxAvailable()) return error.SkipZigTest;
    mlx.mlx_set_error_handler(errHandlerFused, null, null);
    const s = mlx.mlx_default_gpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);

    var ok = true;
    for ([_]usize{ 1, 7, 8, 9, 16 }) |m_cnt| {
        for ([_]usize{ 64, 1024 }) |n_cnt| {
            for ([_]usize{ 256, 2304, 3072 }) |k_cnt| {
                for ([_]mlx.mlx_dtype{ .bfloat16, .float32 }) |in_dt| {
                    for ([_]mlx.mlx_dtype{ .bfloat16, .float32 }) |out_dt| {
                        ok = (try checkNarrowFusedGpuCase(m_cnt, n_cnt, k_cnt, in_dt, out_dt, 0xC000 + m_cnt * 64 + n_cnt + k_cnt + @as(usize, @intCast(@intFromEnum(in_dt))), s)) and ok;
                    }
                }
            }
        }
    }
    ok = (try checkNarrowFusedGpuCase(8, 2304, 3072, .float16, .float16, 0xD100, s)) and ok;
    ok = (try checkNarrowFusedGpuCase(16, 2304, 2304, .float16, .bfloat16, 0xD101, s)) and ok;
    ok = (try checkNarrowFusedPlantsAndRefusals(s)) and ok;

    std.debug.print("gpu-nax hint8_nax_narrow: gemmI8NarrowFused (M=1..16, RF, bf16/f16/f32, plants/refusals) -> {s}\n", .{
        if (ok) "ok" else "FAIL",
    });
    try std.testing.expect(ok);
}
