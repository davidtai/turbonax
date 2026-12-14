//! Row-invariant affine Q4-G64 GEMV (`group_size = 64`, `bits = 4`, MLX affine packing).
//!
//! Guarantees 0-ULP bit-for-bit row invariance across arbitrary batch sizes `M` (`M = 1, 2, ..., 16, ...`):
//! output row `m` (`y[..., m, :]`) executes the exact same Metal shader binary, lane-to-K assignment,
//! ascending K-group order, FP32 FMA sequence, and butterfly reduction regardless of `M`.
//! Unlocks 0-ULP 1-chain `draft_overlap` in DFlash2 (`w.fc` K=10240->N=2048, `lw.kv_proj` 2048->2048)
//! and accelerates DFlash2 `draft` projections (`M=1..16`, `K=2048/6144`, `N=2048/4096/6144`).

const std = @import("std");
const sdk = @import("sdk");
const mlx = sdk.mlx;
const arrays = @import("../arrays.zig");

pub const SOURCE = @embedFile("q4_gemv.metal");

const max_k_dim: c_int = 65536;
const max_cached_cfgs: usize = 256;
const max_cached_m: i64 = 64;

var g_q4_mu: std.c.pthread_mutex_t = std.c.PTHREAD_MUTEX_INITIALIZER;
var g_q4_kernel: ?mlx.mlx_fast_metal_kernel = null;

const Q4GemvCfgKey = struct {
    ndim: u8,
    lead: [4]c_int,
    n: c_int,
    k: c_int,
    x_dt: mlx.mlx_dtype,
    s_dt: mlx.mlx_dtype,
    b_dt: mlx.mlx_dtype,
    out_dt: mlx.mlx_dtype,
};

var g_q4_cfgs: std.AutoHashMapUnmanaged(Q4GemvCfgKey, mlx.mlx_fast_metal_kernel_config) = .{};

fn isValidFloatDt(dt: mlx.mlx_dtype) bool {
    return dt == .bfloat16 or dt == .float16 or dt == .float32;
}

fn getQ4GemvKernel() !mlx.mlx_fast_metal_kernel {
    _ = std.c.pthread_mutex_lock(&g_q4_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_q4_mu);
    if (g_q4_kernel) |kern| return kern;
    const ins = [_][*:0]const u8{ "x", "w_q", "scales", "biases" };
    const outs = [_][*:0]const u8{"y"};
    const iv = mlx.mlx_vector_string_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_string_free(iv);
    const ov = mlx.mlx_vector_string_new_data(&outs, outs.len);
    defer _ = mlx.mlx_vector_string_free(ov);
    const kern = mlx.mlx_fast_metal_kernel_new(
        "tnx_qwen4_q4_g64_gemv_row_inv",
        iv,
        ov,
        SOURCE,
        "",
        true, // ensure_row_contiguous
        false, // atomic_outputs
    );
    if (kern.ctx == null) return error.MetalKernelCompileFailed;
    g_q4_kernel = kern;
    return kern;
}

fn computeTotalRows(x_sh: []const c_int) ?i64 {
    var m_tot: i64 = 1;
    for (x_sh[0 .. x_sh.len - 1]) |dim| {
        if (dim < 1) return null;
        const prod = @mulWithOverflow(m_tot, @as(i64, dim));
        if (prod[1] != 0) return null;
        m_tot = prod[0];
    }
    return m_tot;
}

/// Why `gemvQ4G64RowInvariantWithDtype` refuses a call, or null when it accepts it.
pub fn refusalQ4G64RowInvariant(
    x: mlx.mlx_array,
    w_q: mlx.mlx_array,
    scales: mlx.mlx_array,
    biases: mlx.mlx_array,
    out_dt: mlx.mlx_dtype,
) ?[]const u8 {
    const x_sh = mlx.getShape(x);
    const w_sh = mlx.getShape(w_q);
    const s_sh = mlx.getShape(scales);
    const b_sh = mlx.getShape(biases);
    if (x_sh.len < 1 or x_sh.len > 8) return "x must have rank 1..8";
    if (w_sh.len != 2 or s_sh.len != 2 or b_sh.len != 2) return "w_q, scales, biases must be 2D";
    const k = x_sh[x_sh.len - 1];
    const n = w_sh[0];
    if (n < 1) return "N must be at least 1";
    if (k < 64 or @rem(k, 64) != 0 or k > max_k_dim) return "K must be a multiple of 64 in 64..65536";
    const m_tot = computeTotalRows(x_sh) orelse return "x leading dims must be positive without overflow";
    if (m_tot > @divTrunc(std.math.maxInt(c_int), 64)) return "grid.x is too large";
    if (@divTrunc(@as(i64, n) + 7, 8) > std.math.maxInt(c_int)) return "grid.y is too large";
    if (w_sh[1] != @divExact(k, 8)) return "w_q must be [N, K/8]";
    const ng64 = @divExact(k, 64);
    if (s_sh[0] != n or s_sh[1] != ng64 or b_sh[0] != n or b_sh[1] != ng64) {
        return "scales and biases must be [N, K/64]";
    }
    if (!isValidFloatDt(mlx.mlx_array_dtype(x))) return "x must be bf16, f16, or f32";
    if (mlx.mlx_array_dtype(w_q) != .uint32) return "w_q must be uint32";
    if (!isValidFloatDt(mlx.mlx_array_dtype(scales)) or !isValidFloatDt(mlx.mlx_array_dtype(biases))) {
        return "scales and biases must be bf16, f16, or f32";
    }
    if (!isValidFloatDt(out_dt)) return "out_dt must be bf16, f16, or f32";
    return null;
}

fn makeConfig(
    out_shape: []const c_int,
    m_tot: i64,
    n: c_int,
    k: c_int,
    x_dt: mlx.mlx_dtype,
    s_dt: mlx.mlx_dtype,
    b_dt: mlx.mlx_dtype,
    out_dt: mlx.mlx_dtype,
) !mlx.mlx_fast_metal_kernel_config {
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    errdefer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, out_shape.ptr, out_shape.len, out_dt));
    const gx: c_int = @intCast(m_tot * 64);
    const gy: c_int = @intCast(@divTrunc(@as(i64, n) + 7, 8));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, gx, gy, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, 64, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "K_DIM", k));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "XT", x_dt));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "ST", s_dt));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "BT", b_dt));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "TY", out_dt));
    return cfg;
}

/// Row-invariant affine Q4-G64 GEMV with explicit output dtype:
/// `x [..., M, K]` x affine Q4-G64 `(w_q [N, K/8] uint32, scales [N, K/64], biases [N, K/64])` -> `[..., M, N]` (`out_dt`).
pub fn gemvQ4G64RowInvariantWithDtype(
    x: mlx.mlx_array,
    w_q: mlx.mlx_array,
    scales: mlx.mlx_array,
    biases: mlx.mlx_array,
    out_dt: mlx.mlx_dtype,
    s: mlx.mlx_stream,
) !mlx.mlx_array {
    if (!mlx.streamIsGpu(s)) return error.TurboNaxBadShape;
    if (refusalQ4G64RowInvariant(x, w_q, scales, biases, out_dt)) |why| {
        std.debug.print("turbonax: gemvQ4G64RowInvariant refused: {s}\n", .{why});
        return error.TurboNaxBadShape;
    }
    const x_sh = mlx.getShape(x);
    const w_sh = mlx.getShape(w_q);
    const k = x_sh[x_sh.len - 1];
    const n = w_sh[0];
    const m_tot = computeTotalRows(x_sh) orelse return error.TurboNaxBadShape;
    const x_dt = mlx.mlx_array_dtype(x);
    const s_dt = mlx.mlx_array_dtype(scales);
    const b_dt = mlx.mlx_array_dtype(biases);

    var osh_buf: [8]c_int = @splat(0);
    for (0..x_sh.len - 1) |di| osh_buf[di] = x_sh[di];
    osh_buf[x_sh.len - 1] = n;
    const out_shape = osh_buf[0..x_sh.len];

    const kern = try getQ4GemvKernel();
    const can_cache = (x_sh.len <= 4 and m_tot <= max_cached_m);
    var cfg_owned = false;
    var cfg: mlx.mlx_fast_metal_kernel_config = undefined;
    if (can_cache) {
        var lead: [4]c_int = @splat(0);
        for (0..x_sh.len - 1) |di| lead[di] = x_sh[di];
        const key = Q4GemvCfgKey{
            .ndim = @intCast(x_sh.len),
            .lead = lead,
            .n = n,
            .k = k,
            .x_dt = x_dt,
            .s_dt = s_dt,
            .b_dt = b_dt,
            .out_dt = out_dt,
        };
        _ = std.c.pthread_mutex_lock(&g_q4_mu);
        const existing = g_q4_cfgs.get(key);
        const count = g_q4_cfgs.count();
        _ = std.c.pthread_mutex_unlock(&g_q4_mu);
        if (existing) |c_hit| {
            cfg = c_hit;
        } else {
            const c_new = try makeConfig(out_shape, m_tot, n, k, x_dt, s_dt, b_dt, out_dt);
            if (count < max_cached_cfgs) {
                _ = std.c.pthread_mutex_lock(&g_q4_mu);
                defer _ = std.c.pthread_mutex_unlock(&g_q4_mu);
                if (g_q4_cfgs.get(key)) |c_race| {
                    _ = mlx.mlx_fast_metal_kernel_config_free(c_new);
                    cfg = c_race;
                } else if (g_q4_cfgs.count() < max_cached_cfgs) {
                    g_q4_cfgs.put(std.heap.c_allocator, key, c_new) catch {
                        _ = mlx.mlx_fast_metal_kernel_config_free(c_new);
                        return error.OutOfMemory;
                    };
                    cfg = c_new;
                } else {
                    cfg = c_new;
                    cfg_owned = true;
                }
            } else {
                cfg = c_new;
                cfg_owned = true;
            }
        }
    } else {
        cfg = try makeConfig(out_shape, m_tot, n, k, x_dt, s_dt, b_dt, out_dt);
        cfg_owned = true;
    }
    defer if (cfg_owned) {
        _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    };

    const ins = [_]mlx.mlx_array{ x, w_q, scales, biases };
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

/// Row-invariant affine Q4-G64 GEMV matching `x`'s dtype (`[..., M, K]` -> `[..., M, N]`).
pub fn gemvQ4G64RowInvariant(
    x: mlx.mlx_array,
    w_q: mlx.mlx_array,
    scales: mlx.mlx_array,
    biases: mlx.mlx_array,
    s: mlx.mlx_stream,
) !mlx.mlx_array {
    return gemvQ4G64RowInvariantWithDtype(x, w_q, scales, biases, mlx.mlx_array_dtype(x), s);
}

// ── GPU parity & 0-ULP row-invariance tests ──

fn splitmixF32(seed: u64, idx: usize) f32 {
    var z: u64 = seed +% @as(u64, @intCast(idx)) *% 0x9E3779B97F4A7C15;
    z = (z ^ (z >> 30)) *% 0xBF58476D1CE4E5B9;
    z = (z ^ (z >> 27)) *% 0x94D049BB133111EB;
    z = z ^ (z >> 31);
    const u: f32 = @as(f32, @floatFromInt(z >> 40)) / 16777216.0;
    return (u - 0.5) * 2.0;
}

fn rawElemBits(arr: mlx.mlx_array, dt: mlx.mlx_dtype, idx: usize) u32 {
    return switch (dt) {
        .bfloat16 => @as(u32, (mlx.mlx_array_data_bfloat16(arr) orelse unreachable)[idx]),
        .float16 => @as(u32, @as(u16, @bitCast((mlx.mlx_array_data_float16(arr) orelse unreachable)[idx]))),
        else => @bitCast((mlx.mlx_array_data_float32(arr) orelse unreachable)[idx]),
    };
}

fn relL2(got: []const f64, want: []const f64) f64 {
    var num: f64 = 0.0;
    var den: f64 = 0.0;
    for (got, want) |gv, wv| {
        const dv = gv - wv;
        num += dv * dv;
        den += wv * wv;
    }
    return if (den > 0.0) @sqrt(num / den) else @sqrt(num);
}

fn checkShapeRowInvariant(
    n_cnt: usize,
    k_cnt: usize,
    ms: []const usize,
    rank3: bool,
    dt: mlx.mlx_dtype,
    seed: u64,
    s: mlx.mlx_stream,
) !void {
    const alloc = std.heap.c_allocator;
    var max_m: usize = 1;
    for (ms) |mv| {
        if (mv > max_m) max_m = mv;
    }

    const x_host = try alloc.alloc(f32, max_m * k_cnt);
    defer alloc.free(x_host);
    const w_host = try alloc.alloc(f32, n_cnt * k_cnt);
    defer alloc.free(w_host);
    for (x_host, 0..) |*dst, idx| dst.* = splitmixF32(seed, idx) * 0.5;
    for (w_host, 0..) |*dst, idx| dst.* = splitmixF32(seed +% 1337, idx) * 0.25;

    const w_f32 = mlx.mlx_array_new_data(w_host.ptr, &[_]c_int{ @intCast(n_cnt), @intCast(k_cnt) }, 2, .float32);
    defer _ = mlx.mlx_array_free(w_f32);
    var w_cast = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(w_cast);
    var w_src = w_f32;
    if (dt != .float32) {
        try mlx.check(mlx.mlx_astype(&w_cast, w_f32, dt, s));
        w_src = w_cast;
    }

    var qv = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(qv);
    try mlx.check(mlx.mlx_quantize(&qv, w_src, mlx.mlx_optional_int.some(64), mlx.mlx_optional_int.some(4), "affine", .{ .ctx = null }, s));
    var wq = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(wq);
    var sc = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(sc);
    var bi = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(bi);
    try mlx.check(mlx.mlx_vector_array_get(&wq, qv, 0));
    try mlx.check(mlx.mlx_vector_array_get(&sc, qv, 1));
    try mlx.check(mlx.mlx_vector_array_get(&bi, qv, 2));

    // Reference row-by-row bits from M=1 calls for every row r in 0..max_m-1.
    const ref_row_bits = try alloc.alloc(u32, max_m * n_cnt);
    defer alloc.free(ref_row_bits);
    for (0..max_m) |ri| {
        const x1_f32 = if (rank3)
            mlx.mlx_array_new_data(x_host[ri * k_cnt ..].ptr, &[_]c_int{ 1, 1, @intCast(k_cnt) }, 3, .float32)
        else
            mlx.mlx_array_new_data(x_host[ri * k_cnt ..].ptr, &[_]c_int{ 1, @intCast(k_cnt) }, 2, .float32);
        defer _ = mlx.mlx_array_free(x1_f32);
        var x1_cast = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(x1_cast);
        var x1 = x1_f32;
        if (dt != .float32) {
            try mlx.check(mlx.mlx_astype(&x1_cast, x1_f32, dt, s));
            x1 = x1_cast;
        }
        const y1 = try gemvQ4G64RowInvariant(x1, wq, sc, bi, s);
        defer _ = mlx.mlx_array_free(y1);
        const ev1 = mlx.mlx_vector_array_new_data(&[_]mlx.mlx_array{y1}, 1);
        defer _ = mlx.mlx_vector_array_free(ev1);
        try mlx.check(mlx.mlx_eval(ev1));
        for (0..n_cnt) |ni| {
            ref_row_bits[ri * n_cnt + ni] = rawElemBits(y1, dt, ni);
        }
    }

    // Verify every batch size M in ms matches M=1 row-by-row 0-ULP bit-for-bit AND matches MLX quantized_matmul.
    const got_f64 = try alloc.alloc(f64, max_m * n_cnt);
    defer alloc.free(got_f64);
    const qmm_f64 = try alloc.alloc(f64, max_m * n_cnt);
    defer alloc.free(qmm_f64);

    for (ms) |mv| {
        const xm_f32 = if (rank3)
            mlx.mlx_array_new_data(x_host.ptr, &[_]c_int{ 1, @intCast(mv), @intCast(k_cnt) }, 3, .float32)
        else
            mlx.mlx_array_new_data(x_host.ptr, &[_]c_int{ @intCast(mv), @intCast(k_cnt) }, 2, .float32);
        defer _ = mlx.mlx_array_free(xm_f32);
        var xm_cast = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(xm_cast);
        var xm = xm_f32;
        if (dt != .float32) {
            try mlx.check(mlx.mlx_astype(&xm_cast, xm_f32, dt, s));
            xm = xm_cast;
        }

        const ym_a = try gemvQ4G64RowInvariant(xm, wq, sc, bi, s);
        defer _ = mlx.mlx_array_free(ym_a);
        const ym_b = try gemvQ4G64RowInvariant(xm, wq, sc, bi, s);
        defer _ = mlx.mlx_array_free(ym_b);

        var y_qmm = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(y_qmm);
        try mlx.check(mlx.mlx_quantized_matmul(
            &y_qmm,
            xm,
            wq,
            sc,
            bi,
            true,
            mlx.mlx_optional_int.some(64),
            mlx.mlx_optional_int.some(4),
            "affine",
            s,
        ));

        const ev = mlx.mlx_vector_array_new_data(&[_]mlx.mlx_array{ ym_a, ym_b, y_qmm }, 3);
        defer _ = mlx.mlx_vector_array_free(ev);
        try mlx.check(mlx.mlx_eval(ev));

        const y_sh = mlx.getShape(ym_a);
        if (rank3) {
            if (y_sh.len != 3 or y_sh[0] != 1 or y_sh[1] != @as(c_int, @intCast(mv)) or y_sh[2] != @as(c_int, @intCast(n_cnt))) {
                return error.ParityTestFailed;
            }
        } else {
            if (y_sh.len != 2 or y_sh[0] != @as(c_int, @intCast(mv)) or y_sh[1] != @as(c_int, @intCast(n_cnt))) {
                return error.ParityTestFailed;
            }
        }

        for (0..mv * n_cnt) |idx| {
            const ba = rawElemBits(ym_a, dt, idx);
            const bb = rawElemBits(ym_b, dt, idx);
            if (ba != bb or ba != ref_row_bits[idx]) {
                std.debug.print(
                    "gpu-nax q4_gemv row-invariance FAIL N={d} K={d} M={d} idx={d}: got=0x{x} rep=0x{x} m1=0x{x}\n",
                    .{ n_cnt, k_cnt, mv, idx, ba, bb, ref_row_bits[idx] },
                );
                return error.ParityTestFailed;
            }
            got_f64[idx] = arrays.outAt(ym_a, dt, idx);
            qmm_f64[idx] = arrays.outAt(y_qmm, dt, idx);
        }

        const l2 = relL2(got_f64[0 .. mv * n_cnt], qmm_f64[0 .. mv * n_cnt]);
        const lim: f64 = switch (dt) {
            .float32 => 1e-5,
            .float16 => 2e-3,
            else => 1e-2,
        };
        if (!(l2 <= lim)) {
            std.debug.print(
                "gpu-nax q4_gemv parity FAIL N={d} K={d} M={d} dt={d}: qmm_l2={e:.3} > {e:.3}\n",
                .{ n_cnt, k_cnt, mv, @intFromEnum(dt), l2, lim },
            );
            return error.ParityTestFailed;
        }
    }
}

fn checkRefusals(s: mlx.mlx_stream) !void {
    const z64: [64]f32 = @splat(0.0);
    const z96: [96]f32 = @splat(0.0);
    const w8: [8]u32 = @splat(0);
    const w12: [12]u32 = @splat(0);
    const sb1 = [_]f32{1.0};
    const sb2 = [_]f32{ 1.0, 1.0 };

    const x_ok = mlx.mlx_array_new_data(&z64, &[_]c_int{ 1, 64 }, 2, .float32);
    defer _ = mlx.mlx_array_free(x_ok);
    const x_bad_k = mlx.mlx_array_new_data(&z96, &[_]c_int{ 1, 96 }, 2, .float32);
    defer _ = mlx.mlx_array_free(x_bad_k);
    const w_ok = mlx.mlx_array_new_data(&w8, &[_]c_int{ 1, 8 }, 2, .uint32);
    defer _ = mlx.mlx_array_free(w_ok);
    const w_bad_dt = mlx.mlx_array_new_data(&w8, &[_]c_int{ 1, 8 }, 2, .int32);
    defer _ = mlx.mlx_array_free(w_bad_dt);
    const w_bad_k = mlx.mlx_array_new_data(&w12, &[_]c_int{ 1, 12 }, 2, .uint32);
    defer _ = mlx.mlx_array_free(w_bad_k);
    const sb_ok = mlx.mlx_array_new_data(&sb1, &[_]c_int{ 1, 1 }, 2, .float32);
    defer _ = mlx.mlx_array_free(sb_ok);
    const sb_bad = mlx.mlx_array_new_data(&sb2, &[_]c_int{ 1, 2 }, 2, .float32);
    defer _ = mlx.mlx_array_free(sb_bad);

    if (refusalQ4G64RowInvariant(x_ok, w_ok, sb_ok, sb_ok, .bfloat16) != null) return error.ParityTestFailed;
    if (refusalQ4G64RowInvariant(x_bad_k, w_bad_k, sb_ok, sb_ok, .bfloat16) == null) return error.ParityTestFailed;
    if (refusalQ4G64RowInvariant(x_ok, w_bad_dt, sb_ok, sb_ok, .bfloat16) == null) return error.ParityTestFailed;
    if (refusalQ4G64RowInvariant(x_ok, w_ok, sb_bad, sb_ok, .bfloat16) == null) return error.ParityTestFailed;
    if (refusalQ4G64RowInvariant(x_ok, w_ok, sb_ok, sb_ok, .int32) == null) return error.ParityTestFailed;

    // Non-contiguous transposed [2, 64] view must match contiguous [2, 64] 0-ULP via ensure_row_contiguous.
    var nc_src: [128]f32 = undefined;
    var c_src: [128]f32 = undefined;
    for (0..64) |ki| {
        for (0..2) |mi| {
            const val = splitmixF32(0x29C2_9999, mi * 64 + ki);
            nc_src[ki * 2 + mi] = val;
            c_src[mi * 64 + ki] = val;
        }
    }
    const x_t_f32 = mlx.mlx_array_new_data(&nc_src, &[_]c_int{ 64, 2 }, 2, .float32);
    defer _ = mlx.mlx_array_free(x_t_f32);
    var x_t_bf = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(x_t_bf);
    try mlx.check(mlx.mlx_astype(&x_t_bf, x_t_f32, .bfloat16, s));
    var x_nc = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(x_nc);
    try mlx.check(mlx.mlx_transpose(&x_nc, x_t_bf, s)); // non-contiguous [2, 64], strides [1, 2]

    const x_c_f32 = mlx.mlx_array_new_data(&c_src, &[_]c_int{ 2, 64 }, 2, .float32);
    defer _ = mlx.mlx_array_free(x_c_f32);
    var x_c_bf = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(x_c_bf);
    try mlx.check(mlx.mlx_astype(&x_c_bf, x_c_f32, .bfloat16, s));

    const w_nc_words = [_]u32{ 0x12345678, 0x9ABCDEF0, 0x0F1E2D3C, 0x4B5A6978, 0x8796A5B4, 0xC3D2E1F0, 0x13579BDF, 0x2468ACE0 };
    const w_nc = mlx.mlx_array_new_data(&w_nc_words, &[_]c_int{ 1, 8 }, 2, .uint32);
    defer _ = mlx.mlx_array_free(w_nc);
    var sb_bf = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(sb_bf);
    try mlx.check(mlx.mlx_astype(&sb_bf, sb_ok, .bfloat16, s));

    const y_nc = try gemvQ4G64RowInvariant(x_nc, w_nc, sb_bf, sb_bf, s);
    defer _ = mlx.mlx_array_free(y_nc);
    const y_c = try gemvQ4G64RowInvariant(x_c_bf, w_nc, sb_bf, sb_bf, s);
    defer _ = mlx.mlx_array_free(y_c);
    const ev = mlx.mlx_vector_array_new_data(&[_]mlx.mlx_array{ y_nc, y_c }, 2);
    defer _ = mlx.mlx_vector_array_free(ev);
    try mlx.check(mlx.mlx_eval(ev));
    for (0..2) |mi| {
        if (rawElemBits(y_nc, .bfloat16, mi) != rawElemBits(y_c, .bfloat16, mi)) return error.ParityTestFailed;
    }

    // Contiguous offset sub-slices (non-16B-aligned base pointers) must match un-offset copies 0-ULP
    // across both tail (K=64, NB=0, TAIL_G=1) and main-loop (K=256, NB=1, TAIL_G=0) paths.
    const step2 = [_]c_int{ 1, 1 };
    inline for (.{ 64, 256 }) |k_sl| {
        const k_u: usize = @intCast(k_sl);
        const w_u: usize = k_u / 8;
        const g_u: usize = k_u / 64;
        var x_pad: [k_u + 2]f32 = undefined;
        x_pad[0] = 0.0;
        x_pad[k_u + 1] = 0.0;
        for (0..k_u) |ki| x_pad[1 + ki] = splitmixF32(0x29C2_A110 +% k_u, ki) * 0.5;
        var w_pad: [w_u + 2]u32 = undefined;
        w_pad[0] = 0;
        w_pad[w_u + 1] = 0;
        for (0..w_u) |wi| {
            const v_u: u32 = @truncate((@as(u64, wi + 1) *% 0x9E3779B97F4A7C15) >> 32);
            w_pad[1 + wi] = v_u;
        }
        var sc_buf: [g_u]f32 = undefined;
        var bi_buf: [g_u]f32 = undefined;
        for (0..g_u) |gi| {
            sc_buf[gi] = 0.125 + @as(f32, @floatFromInt(gi)) * 0.03125;
            bi_buf[gi] = -0.25 + @as(f32, @floatFromInt(gi)) * 0.0625;
        }

        const xp_f32 = mlx.mlx_array_new_data(&x_pad, &[_]c_int{ 1, @intCast(k_u + 2) }, 2, .float32);
        defer _ = mlx.mlx_array_free(xp_f32);
        var xp_bf = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(xp_bf);
        try mlx.check(mlx.mlx_astype(&xp_bf, xp_f32, .bfloat16, s));
        var x_off = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(x_off);
        try mlx.check(mlx.mlx_slice(&x_off, xp_bf, &[_]c_int{ 0, 1 }, 2, &[_]c_int{ 1, @intCast(k_u + 1) }, 2, &step2, 2, s));

        const x0_f32 = mlx.mlx_array_new_data(x_pad[1..].ptr, &[_]c_int{ 1, @intCast(k_u) }, 2, .float32);
        defer _ = mlx.mlx_array_free(x0_f32);
        var x0_bf = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(x0_bf);
        try mlx.check(mlx.mlx_astype(&x0_bf, x0_f32, .bfloat16, s));

        const wp_arr = mlx.mlx_array_new_data(&w_pad, &[_]c_int{ 1, @intCast(w_u + 2) }, 2, .uint32);
        defer _ = mlx.mlx_array_free(wp_arr);
        var w_off = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(w_off);
        try mlx.check(mlx.mlx_slice(&w_off, wp_arr, &[_]c_int{ 0, 1 }, 2, &[_]c_int{ 1, @intCast(w_u + 1) }, 2, &step2, 2, s));

        const w0_arr = mlx.mlx_array_new_data(w_pad[1..].ptr, &[_]c_int{ 1, @intCast(w_u) }, 2, .uint32);
        defer _ = mlx.mlx_array_free(w0_arr);

        const sc_f32 = mlx.mlx_array_new_data(&sc_buf, &[_]c_int{ 1, @intCast(g_u) }, 2, .float32);
        defer _ = mlx.mlx_array_free(sc_f32);
        var sc_bf = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(sc_bf);
        try mlx.check(mlx.mlx_astype(&sc_bf, sc_f32, .bfloat16, s));

        const bi_f32 = mlx.mlx_array_new_data(&bi_buf, &[_]c_int{ 1, @intCast(g_u) }, 2, .float32);
        defer _ = mlx.mlx_array_free(bi_f32);
        var bi_bf = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(bi_bf);
        try mlx.check(mlx.mlx_astype(&bi_bf, bi_f32, .bfloat16, s));

        const y_off = try gemvQ4G64RowInvariant(x_off, w_off, sc_bf, bi_bf, s);
        defer _ = mlx.mlx_array_free(y_off);
        const y_aln = try gemvQ4G64RowInvariant(x0_bf, w0_arr, sc_bf, bi_bf, s);
        defer _ = mlx.mlx_array_free(y_aln);
        const ev_off = mlx.mlx_vector_array_new_data(&[_]mlx.mlx_array{ y_off, y_aln }, 2);
        defer _ = mlx.mlx_vector_array_free(ev_off);
        try mlx.check(mlx.mlx_eval(ev_off));
        if (rawElemBits(y_off, .bfloat16, 0) != rawElemBits(y_aln, .bfloat16, 0)) return error.ParityTestFailed;
    }
}

pub fn runRowInvariantParity(s: mlx.mlx_stream) !void {
    if (!sdk.mlx_device.naxAvailable()) return error.SkipZigTest;
    try checkRefusals(s);
    // DFlash2 w.fc (K=10240, N=2048)
    try checkShapeRowInvariant(2048, 10240, &.{ 1, 2, 3, 5, 8, 16 }, false, .bfloat16, 0x29C2_0001, s);
    // DFlash2 lw.kv_proj / q_proj / o_proj (K=2048, N=2048, 3D [1, M, K])
    try checkShapeRowInvariant(2048, 2048, &.{ 1, 4, 8, 16 }, true, .bfloat16, 0x29C2_0002, s);
    // DFlash2 draft MLP (K=2048->6144, K=6144->2048)
    try checkShapeRowInvariant(6144, 2048, &.{ 1, 5, 16 }, false, .bfloat16, 0x29C2_0003, s);
    try checkShapeRowInvariant(2048, 6144, &.{ 1, 5, 16 }, false, .bfloat16, 0x29C2_0004, s);
    // Edge shapes: tail groups (K=192, N=253), tiny constant-space scales/biases (K=64, N=1), f16 & f32
    try checkShapeRowInvariant(253, 192, &.{ 1, 3, 7 }, false, .bfloat16, 0x29C2_0005, s);
    try checkShapeRowInvariant(1, 64, &.{ 1, 4 }, false, .bfloat16, 0x29C2_0006, s);
    try checkShapeRowInvariant(128, 512, &.{ 1, 5 }, false, .float16, 0x29C2_0007, s);
    try checkShapeRowInvariant(128, 512, &.{ 1, 5 }, false, .float32, 0x29C2_0008, s);
    std.debug.print(
        "gpu-nax qwen4/q4_gemv: row-invariant Q4-G64 GEMV (10240->2048, 2048->2048 3D, 2048<->6144, K=192/N=253, K=64/N=1, bf16/f16/f32; 0-ULP M=1..16) -> ok\n",
        .{},
    );
}

pub fn suiteParity() !void {
    return runRowInvariantParity(mlx.gpuStream());
}
