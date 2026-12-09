//! GPU correctness tests for `hint8_gemv`: vector Hadamard rotation (`rotateHint8*`), HINT8 decode GEMV
//! (`gemvHint8*`, single and Multi3, NSG 2 and 4), small-M quantizer (`quantizeActSmallM`), and narrow M=1..64
//! INT8xINT8 NAX GEMM (`gemmI8Narrow*`, `gemmI8NarrowMulti3*`). The GEMV's float64 reference is MLX-free, in `hint8_gemv_f64.zig`.

const std = @import("std");
const sdk = @import("sdk");
const mlx = sdk.mlx;
const bf64 = @import("w8a8_block_f64.zig");
const host = @import("../host.zig");
const arrays = @import("../arrays.zig");
const gv = @import("hint8_gemv.zig");
const ref = @import("hint8_gemv_f64.zig");
const fillNormalBf16F32 = ref.fillNormalBf16F32;
const RefVals = ref.RefVals;
const computeF64Ref = ref.computeF64Ref;
const relL2 = ref.relL2;

fn errHandler(text: [*:0]const u8, _: ?*anyopaque) callconv(.c) void {
    std.debug.print("[mlx] {s}\n", .{std.mem.span(text)});
}

const Metrics = struct {
    rel_l2: f64,
    max_abs: f64,
    max_ref: f64,
    bound_misses: usize,
    count: usize,
};

fn evalMetrics(y: mlx.mlx_array, out_dt: mlx.mlx_dtype, rv: *const RefVals, k: usize) Metrics {
    var err_sq: f64 = 0;
    var ref_sq: f64 = 0;
    var max_abs: f64 = 0;
    var max_ref: f64 = 0;
    var misses: usize = 0;
    const u = std.math.pow(f64, 2, -24);
    const out_eps: f64 = switch (out_dt) {
        .float32 => 0.0,
        .float16 => std.math.pow(f64, 2, -10),
        else => std.math.pow(f64, 2, -7),
    };
    for (0..rv.ref.len) |idx| {
        const got = arrays.outAt(y, out_dt, idx);
        const r = rv.ref[idx];
        const diff = @abs(got - r);
        err_sq += diff * diff;
        ref_sq += r * r;
        max_abs = @max(max_abs, diff);
        max_ref = @max(max_ref, @abs(r));
        const bound = 8.0 * @as(f64, @floatFromInt(k)) * u * rv.mag[idx] + out_eps * @abs(r) + 1e-6;
        if (!(diff <= bound)) misses += 1;
    }
    return .{
        .rel_l2 = if (ref_sq > 0) @sqrt(err_sq / ref_sq) else @sqrt(err_sq),
        .max_abs = max_abs,
        .max_ref = max_ref,
        .bound_misses = misses,
        .count = rv.ref.len,
    };
}

fn checkCase(m: usize, n: usize, k: usize, x_f32: bool, force_row: bool, out_dt: mlx.mlx_dtype, seed: u64, s: mlx.mlx_stream) !bool {
    const a = std.heap.c_allocator;
    const f = if (force_row) (bf64.Format.hint8Row(k) orelse return error.InvalidHint8K) else (bf64.Format.hint8(k) orelse return error.InvalidHint8K);
    const x_vals = try a.alloc(f32, m * k);
    defer a.free(x_vals);
    const w_orig = try a.alloc(f32, n * k);
    defer a.free(w_orig);
    fillNormalBf16F32(x_vals, seed, !x_f32);
    fillNormalBf16F32(w_orig, seed + 1, false);

    var wq = try bf64.quantize(a, f, .w, w_orig, n, k, true);
    defer wq.deinit(a);

    var rv = try computeF64Ref(a, f, x_vals, m, &wq);
    defer rv.deinit(a);

    const x_f32_arr = mlx.mlx_array_new_data(x_vals.ptr, &[_]c_int{ @intCast(m), @intCast(k) }, 2, .float32);
    defer _ = mlx.mlx_array_free(x_f32_arr);
    var x_arr = x_f32_arr;
    var x_bf16 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(x_bf16);
    if (!x_f32) {
        try mlx.check(mlx.mlx_astype(&x_bf16, x_f32_arr, .bfloat16, s));
        x_arr = x_bf16;
    }

    const w_arr = arrays.array(.i8, std.mem.sliceAsBytes(wq.q), n, k);
    defer _ = mlx.mlx_array_free(w_arr);
    const ws_shape_row = [_]c_int{@intCast(n)};
    const ws_shape_blk = [_]c_int{ @intCast(wq.nb), @intCast(n) };
    const ws_arr = if (f.scale == .row)
        mlx.mlx_array_new_data(wq.s.ptr, &ws_shape_row, 1, .float32)
    else
        mlx.mlx_array_new_data(wq.s.ptr, &ws_shape_blk, 2, .float32);
    defer _ = mlx.mlx_array_free(ws_arr);

    const y = try gv.gemvHint8(x_arr, w_arr, ws_arr, out_dt, s);
    defer _ = mlx.mlx_array_free(y);
    try mlx.check(mlx.mlx_array_eval(y));

    const x_rot = try gv.rotateHint8X(x_arr, s);
    defer _ = mlx.mlx_array_free(x_rot);
    const y_pre = try gv.gemvHint8PreRotated(x_rot, w_arr, ws_arr, out_dt, s);
    defer _ = mlx.mlx_array_free(y_pre);
    try mlx.check(mlx.mlx_array_eval(y_pre));

    const x_rot32 = try gv.rotateHint8XWithDtype(x_arr, .float32, s);
    defer _ = mlx.mlx_array_free(x_rot32);
    const y_f32rot = try gv.gemvHint8PreRotated(x_rot32, w_arr, ws_arr, out_dt, s);
    defer _ = mlx.mlx_array_free(y_f32rot);
    try mlx.check(mlx.mlx_array_eval(y_f32rot));

    const met = evalMetrics(y_f32rot, out_dt, &rv, k);
    const met_bf = evalMetrics(y, out_dt, &rv, k);
    const met_pre = evalMetrics(y_pre, out_dt, &rv, k);
    const y_bf_v = try a.alloc(f64, rv.ref.len);
    defer a.free(y_bf_v);
    const y_pre_v = try a.alloc(f64, rv.ref.len);
    defer a.free(y_pre_v);
    const y_f32_v = try a.alloc(f64, rv.ref.len);
    defer a.free(y_f32_v);
    for (0..rv.ref.len) |idx| {
        y_bf_v[idx] = arrays.outAt(y, out_dt, idx);
        y_pre_v[idx] = arrays.outAt(y_pre, out_dt, idx);
        y_f32_v[idx] = arrays.outAt(y_f32rot, out_dt, idx);
    }
    const agree_l2 = relL2(y_bf_v, y_pre_v);
    const bf_vs_f32_l2 = relL2(y_bf_v, y_f32_v);
    const agree_lim: f64 = if (out_dt == .float32) 1e-5 else 5e-3;
    const l2_lim: f64 = switch (out_dt) {
        .float32 => 1e-4,
        .float16 => 2e-3,
        else => 5e-3,
    };
    const pass = met.bound_misses == 0 and met.rel_l2 <= l2_lim and
        met_bf.rel_l2 <= 5e-3 and met_pre.rel_l2 <= 5e-3 and
        agree_l2 <= agree_lim and bf_vs_f32_l2 <= 5e-3;
    const out_name = switch (out_dt) {
        .bfloat16 => "bf16",
        .float16 => "f16",
        else => "f32",
    };
    if (!pass) {
        std.debug.print("gpu-nax hint8_gemv {d}x{d}x{d} in={s} out={s}: f32_l2={e:.3} bf_l2={e:.3} bf_vs_f32={e:.3} agree_l2={e:.3} misses={d}/{d} -> FAIL\n", .{
            m, n, k, if (x_f32) "f32" else "bf16", out_name, met.rel_l2, met_bf.rel_l2, bf_vs_f32_l2, agree_l2, met.bound_misses, met.count,
        });
    }
    return pass;
}

fn checkPlantsAndRefusals(s: mlx.mlx_stream) !bool {
    const a = std.heap.c_allocator;
    var ok = true;

    // Planted corruptions on GPU at M = 4, N = 64, K = 2304.
    {
        const m: usize = 4;
        const n: usize = 64;
        const k: usize = 2304;
        const f = bf64.Format.hint8(k).?;
        const x_vals = try a.alloc(f32, m * k);
        defer a.free(x_vals);
        const w_orig = try a.alloc(f32, n * k);
        defer a.free(w_orig);
        fillNormalBf16F32(x_vals, 0xC100, true);
        fillNormalBf16F32(w_orig, 0xC200, false);

        var wq = try bf64.quantize(a, f, .w, w_orig, n, k, true);
        defer wq.deinit(a);
        var rv = try computeF64Ref(a, f, x_vals, m, &wq);
        defer rv.deinit(a);

        const x_arr = mlx.mlx_array_new_data(x_vals.ptr, &[_]c_int{ @intCast(m), @intCast(k) }, 2, .float32);
        defer _ = mlx.mlx_array_free(x_arr);
        const w_arr = arrays.array(.i8, std.mem.sliceAsBytes(wq.q), n, k);
        defer _ = mlx.mlx_array_free(w_arr);
        const ws_arr = mlx.mlx_array_new_data(wq.s.ptr, &[_]c_int{ @intCast(wq.nb), @intCast(n) }, 2, .float32);
        defer _ = mlx.mlx_array_free(ws_arr);

        const x_shift = try a.alloc(f32, m * k);
        defer a.free(x_shift);
        @memcpy(x_shift[0 .. (m - 1) * k], x_vals[k..]);
        @memcpy(x_shift[(m - 1) * k ..], x_vals[0..k]);
        const xs_arr = mlx.mlx_array_new_data(x_shift.ptr, &[_]c_int{ @intCast(m), @intCast(k) }, 2, .float32);
        defer _ = mlx.mlx_array_free(xs_arr);
        const y_p1 = try gv.gemvHint8(xs_arr, w_arr, ws_arr, .float32, s);
        defer _ = mlx.mlx_array_free(y_p1);
        try mlx.check(mlx.mlx_array_eval(y_p1));
        ok = ok and (evalMetrics(y_p1, .float32, &rv, k).rel_l2 > 0.5);

        const ws_shift = try a.alloc(f32, wq.s.len);
        defer a.free(ws_shift);
        @memcpy(ws_shift[0 .. (wq.nb - 1) * n], wq.s[n..]);
        @memcpy(ws_shift[(wq.nb - 1) * n ..], wq.s[0..n]);
        const wss_arr = mlx.mlx_array_new_data(ws_shift.ptr, &[_]c_int{ @intCast(wq.nb), @intCast(n) }, 2, .float32);
        defer _ = mlx.mlx_array_free(wss_arr);
        const y_p2 = try gv.gemvHint8(x_arr, w_arr, wss_arr, .float32, s);
        defer _ = mlx.mlx_array_free(y_p2);
        try mlx.check(mlx.mlx_array_eval(y_p2));
        ok = ok and (evalMetrics(y_p2, .float32, &rv, k).rel_l2 > 0.1);

        var wq_unrot = try bf64.quantize(a, f, .w, w_orig, n, k, false);
        defer wq_unrot.deinit(a);
        const wu_arr = arrays.array(.i8, std.mem.sliceAsBytes(wq_unrot.q), n, k);
        defer _ = mlx.mlx_array_free(wu_arr);
        const wsu_arr = mlx.mlx_array_new_data(wq_unrot.s.ptr, &[_]c_int{ @intCast(wq_unrot.nb), @intCast(n) }, 2, .float32);
        defer _ = mlx.mlx_array_free(wsu_arr);
        const y_p3 = try gv.gemvHint8(x_arr, wu_arr, wsu_arr, .float32, s);
        defer _ = mlx.mlx_array_free(y_p3);
        try mlx.check(mlx.mlx_array_eval(y_p3));
        ok = ok and (evalMetrics(y_p3, .float32, &rv, k).rel_l2 > 0.5);
    }

    // Refusal checks by name.
    {
        const zeros_f32 = try a.alloc(f32, 17 * 1152);
        defer a.free(zeros_f32);
        @memset(zeros_f32, 0);
        const zeros_i8 = try a.alloc(u8, 64 * 1152);
        defer a.free(zeros_i8);
        @memset(zeros_i8, 0);

        const x_ok = mlx.mlx_array_new_data(zeros_f32.ptr, &[_]c_int{ 4, 1152 }, 2, .float32);
        defer _ = mlx.mlx_array_free(x_ok);
        const x_m17 = mlx.mlx_array_new_data(zeros_f32.ptr, &[_]c_int{ 17, 1152 }, 2, .float32);
        defer _ = mlx.mlx_array_free(x_m17);
        const x_k100 = mlx.mlx_array_new_data(zeros_f32.ptr, &[_]c_int{ 4, 100 }, 2, .float32);
        defer _ = mlx.mlx_array_free(x_k100);
        const x_i8 = arrays.array(.i8, zeros_i8[0 .. 4 * 1152], 4, 1152);
        defer _ = mlx.mlx_array_free(x_i8);

        const w_ok = arrays.array(.i8, zeros_i8[0 .. 64 * 1152], 64, 1152);
        defer _ = mlx.mlx_array_free(w_ok);
        const w_k100 = arrays.array(.i8, zeros_i8[0 .. 64 * 100], 64, 100);
        defer _ = mlx.mlx_array_free(w_k100);
        const w_f32 = mlx.mlx_array_new_data(zeros_f32.ptr, &[_]c_int{ 64, 1152 }, 2, .float32);
        defer _ = mlx.mlx_array_free(w_f32);

        const ws_ok = mlx.mlx_array_new_data(zeros_f32.ptr, &[_]c_int{ 9, 64 }, 2, .float32);
        defer _ = mlx.mlx_array_free(ws_ok);
        const ws_row = mlx.mlx_array_new_data(zeros_f32.ptr, &[_]c_int{64}, 1, .float32);
        defer _ = mlx.mlx_array_free(ws_row);
        const ws_bad_row = mlx.mlx_array_new_data(zeros_f32.ptr, &[_]c_int{32}, 1, .float32);
        defer _ = mlx.mlx_array_free(ws_bad_row);

        const x_r128 = mlx.mlx_array_new_data(zeros_f32.ptr, &[_]c_int{ 4, 128 }, 2, .float32);
        defer _ = mlx.mlx_array_free(x_r128);
        const w_r128 = arrays.array(.i8, zeros_i8[0 .. 64 * 128], 64, 128);
        defer _ = mlx.mlx_array_free(w_r128);
        const ws_blk128 = mlx.mlx_array_new_data(zeros_f32.ptr, &[_]c_int{ 1, 64 }, 2, .float32);
        defer _ = mlx.mlx_array_free(ws_blk128);

        var ws_bf16 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(ws_bf16);
        try mlx.check(mlx.mlx_astype(&ws_bf16, ws_ok, .bfloat16, s));

        ok = ok and (gv.refusal(x_m17, w_ok, ws_ok, .bfloat16) != null);
        ok = ok and (gv.refusal(x_k100, w_k100, ws_row, .bfloat16) != null);
        ok = ok and (gv.refusal(x_i8, w_ok, ws_ok, .bfloat16) != null);
        ok = ok and (gv.refusal(x_ok, w_f32, ws_ok, .bfloat16) != null);
        ok = ok and (gv.refusal(x_ok, w_ok, ws_bad_row, .bfloat16) != null);
        ok = ok and (gv.refusal(x_r128, w_r128, ws_blk128, .bfloat16) != null);
        ok = ok and (gv.refusal(x_ok, w_ok, ws_bf16, .bfloat16) != null);
        ok = ok and (gv.refusal(x_ok, w_ok, ws_ok, .int32) != null);
        ok = ok and (gv.refusal(x_ok, w_ok, ws_ok, .bfloat16) == null);
        ok = ok and (gv.refusal(x_ok, w_ok, ws_row, .bfloat16) == null);
        ok = ok and (gv.refusal(x_r128, w_r128, ws_row, .float32) == null);
        for ([_]c_int{ 0, 1, 3, 8 }) |bad_nsg| {
            ok = ok and (gv.refusalPreRotatedNsg(x_ok, w_ok, ws_ok, .bfloat16, bad_nsg) != null);
            ok = ok and (gv.refusalPreRotatedMulti3Nsg(x_ok, x_ok, x_ok, w_ok, ws_ok, 16, 32, .bfloat16, bad_nsg) != null);
        }
        for ([_]c_int{ 2, 4 }) |good_nsg| {
            ok = ok and (gv.refusalPreRotatedNsg(x_ok, w_ok, ws_ok, .bfloat16, good_nsg) == null);
            ok = ok and (gv.refusalPreRotatedMulti3Nsg(x_ok, x_ok, x_ok, w_ok, ws_ok, 16, 32, .bfloat16, good_nsg) == null);
        }
    }

    return ok;
}

fn checkMulti3NsgCase(
    m: usize,
    n: usize,
    n0: usize,
    n01: usize,
    k: usize,
    x_f32: bool,
    force_row: bool,
    out_dt: mlx.mlx_dtype,
    seed: u64,
    s: mlx.mlx_stream,
) !bool {
    const a = std.heap.c_allocator;
    const f = if (force_row) (bf64.Format.hint8Row(k) orelse return error.InvalidHint8K) else (bf64.Format.hint8(k) orelse return error.InvalidHint8K);
    const x0_vals = try a.alloc(f32, m * k);
    defer a.free(x0_vals);
    const x1_vals = try a.alloc(f32, m * k);
    defer a.free(x1_vals);
    const x2_vals = try a.alloc(f32, m * k);
    defer a.free(x2_vals);
    const w_orig = try a.alloc(f32, n * k);
    defer a.free(w_orig);
    fillNormalBf16F32(x0_vals, seed, !x_f32);
    fillNormalBf16F32(x1_vals, seed + 17, !x_f32);
    fillNormalBf16F32(x2_vals, seed + 31, !x_f32);
    fillNormalBf16F32(w_orig, seed + 53, false);

    var wq = try bf64.quantize(a, f, .w, w_orig, n, k, true);
    defer wq.deinit(a);

    const rot_dt: mlx.mlx_dtype = if (x_f32) .float32 else .bfloat16;
    const x0_arr = mlx.mlx_array_new_data(x0_vals.ptr, &[_]c_int{ @intCast(m), @intCast(k) }, 2, .float32);
    defer _ = mlx.mlx_array_free(x0_arr);
    const x1_arr = mlx.mlx_array_new_data(x1_vals.ptr, &[_]c_int{ @intCast(m), @intCast(k) }, 2, .float32);
    defer _ = mlx.mlx_array_free(x1_arr);
    const x2_arr = mlx.mlx_array_new_data(x2_vals.ptr, &[_]c_int{ @intCast(m), @intCast(k) }, 2, .float32);
    defer _ = mlx.mlx_array_free(x2_arr);

    const xr0 = try gv.rotateHint8XWithDtype(x0_arr, rot_dt, s);
    defer _ = mlx.mlx_array_free(xr0);
    const xr1 = try gv.rotateHint8XWithDtype(x1_arr, rot_dt, s);
    defer _ = mlx.mlx_array_free(xr1);
    const xr2 = try gv.rotateHint8XWithDtype(x2_arr, rot_dt, s);
    defer _ = mlx.mlx_array_free(xr2);

    const w_arr = arrays.array(.i8, std.mem.sliceAsBytes(wq.q), n, k);
    defer _ = mlx.mlx_array_free(w_arr);
    const ws_shape_row = [_]c_int{@intCast(n)};
    const ws_shape_blk = [_]c_int{ @intCast(wq.nb), @intCast(n) };
    const ws_arr = if (f.scale == .row)
        mlx.mlx_array_new_data(wq.s.ptr, &ws_shape_row, 1, .float32)
    else
        mlx.mlx_array_new_data(wq.s.ptr, &ws_shape_blk, 2, .float32);
    defer _ = mlx.mlx_array_free(ws_arr);

    const y_nsg4 = try gv.gemvHint8Multi3PreRotatedWithOptsNsg(xr0, xr1, xr2, w_arr, ws_arr, @intCast(n0), @intCast(n01), out_dt, 4, s);
    defer _ = mlx.mlx_array_free(y_nsg4);
    const y_nsg2 = try gv.gemvHint8Multi3PreRotatedWithOptsNsg(xr0, xr1, xr2, w_arr, ws_arr, @intCast(n0), @intCast(n01), out_dt, 2, s);
    defer _ = mlx.mlx_array_free(y_nsg2);
    const y_def = try gv.gemvHint8PreRotatedMulti3(xr0, xr1, xr2, w_arr, ws_arr, @intCast(n0), @intCast(n01), out_dt, s);
    defer _ = mlx.mlx_array_free(y_def);

    const y_s0 = try gv.gemvHint8PreRotated(xr0, w_arr, ws_arr, out_dt, s);
    defer _ = mlx.mlx_array_free(y_s0);
    const y_s1 = try gv.gemvHint8PreRotated(xr1, w_arr, ws_arr, out_dt, s);
    defer _ = mlx.mlx_array_free(y_s1);
    const y_s2 = try gv.gemvHint8PreRotated(xr2, w_arr, ws_arr, out_dt, s);
    defer _ = mlx.mlx_array_free(y_s2);

    try mlx.check(mlx.mlx_array_eval(y_nsg4));
    try mlx.check(mlx.mlx_array_eval(y_nsg2));
    try mlx.check(mlx.mlx_array_eval(y_def));
    try mlx.check(mlx.mlx_array_eval(y_s0));
    try mlx.check(mlx.mlx_array_eval(y_s1));
    try mlx.check(mlx.mlx_array_eval(y_s2));

    var bad: usize = 0;
    for (0..m) |mi| {
        for (0..n) |ni| {
            const idx_mn = mi * n + ni;
            const v4 = arrays.outAt(y_nsg4, out_dt, idx_mn);
            const v2 = arrays.outAt(y_nsg2, out_dt, idx_mn);
            const vd = arrays.outAt(y_def, out_dt, idx_mn);
            const y_ref = if (ni < n0) y_s0 else if (ni < n01) y_s1 else y_s2;
            const vr = arrays.outAt(y_ref, out_dt, idx_mn);
            if (v4 != v2 or v4 != vd or v4 != vr) bad += 1;
        }
    }
    if (bad > 0) {
        std.debug.print("gpu-nax hint8_gemv multi3_nsg2 m={d} n={d} k={d} f32={} row={}: {d} mismatches -> FAIL\n", .{
            m, n, k, x_f32, force_row, bad,
        });
    }
    return bad == 0;
}

/// `gemvHint8PreRotatedWithOptsNsg` at NSG 2 against float64 (relative l2; with an f32 `x_rot`, also every output
/// within the bound of `evalMetrics`), and bit for bit against NSG 4 and the default `gemvHint8PreRotated`: NSG only
/// assigns output rows to SIMD groups.
fn checkSingleNsgCase(m: usize, n: usize, k: usize, x_f32: bool, force_row: bool, out_dt: mlx.mlx_dtype, seed: u64, s: mlx.mlx_stream) !bool {
    const a = std.heap.c_allocator;
    const f = if (force_row) (bf64.Format.hint8Row(k) orelse return error.InvalidHint8K) else (bf64.Format.hint8(k) orelse return error.InvalidHint8K);
    const x_vals = try a.alloc(f32, m * k);
    defer a.free(x_vals);
    const w_orig = try a.alloc(f32, n * k);
    defer a.free(w_orig);
    fillNormalBf16F32(x_vals, seed, !x_f32);
    fillNormalBf16F32(w_orig, seed + 1, false);

    var wq = try bf64.quantize(a, f, .w, w_orig, n, k, true);
    defer wq.deinit(a);
    var rv = try computeF64Ref(a, f, x_vals, m, &wq);
    defer rv.deinit(a);

    const x_arr = mlx.mlx_array_new_data(x_vals.ptr, &[_]c_int{ @intCast(m), @intCast(k) }, 2, .float32);
    defer _ = mlx.mlx_array_free(x_arr);
    const x_rot = try gv.rotateHint8XWithDtype(x_arr, if (x_f32) .float32 else .bfloat16, s);
    defer _ = mlx.mlx_array_free(x_rot);
    const w_arr = arrays.array(.i8, std.mem.sliceAsBytes(wq.q), n, k);
    defer _ = mlx.mlx_array_free(w_arr);
    const ws_arr = if (f.scale == .row)
        mlx.mlx_array_new_data(wq.s.ptr, &[_]c_int{@intCast(n)}, 1, .float32)
    else
        mlx.mlx_array_new_data(wq.s.ptr, &[_]c_int{ @intCast(wq.nb), @intCast(n) }, 2, .float32);
    defer _ = mlx.mlx_array_free(ws_arr);

    const y2 = try gv.gemvHint8PreRotatedWithOptsNsg(x_rot, w_arr, ws_arr, out_dt, 2, s);
    defer _ = mlx.mlx_array_free(y2);
    const y4 = try gv.gemvHint8PreRotatedWithOptsNsg(x_rot, w_arr, ws_arr, out_dt, 4, s);
    defer _ = mlx.mlx_array_free(y4);
    const yd = try gv.gemvHint8PreRotated(x_rot, w_arr, ws_arr, out_dt, s);
    defer _ = mlx.mlx_array_free(yd);
    try mlx.check(mlx.mlx_array_eval(y2));
    try mlx.check(mlx.mlx_array_eval(y4));
    try mlx.check(mlx.mlx_array_eval(yd));

    var bad: usize = 0;
    for (0..m * n) |idx| {
        const v2 = arrays.outAt(y2, out_dt, idx);
        if (v2 != arrays.outAt(y4, out_dt, idx) or v2 != arrays.outAt(yd, out_dt, idx)) bad += 1;
    }
    const met = evalMetrics(y2, out_dt, &rv, k);
    const l2_lim: f64 = if (out_dt == .float32 and x_f32) 1e-4 else 5e-3;
    const pass = bad == 0 and (!x_f32 or met.bound_misses == 0) and met.rel_l2 <= l2_lim;
    if (!pass) {
        std.debug.print("gpu-nax hint8_gemv nsg2 m={d} n={d} k={d} f32={} row={}: {d} differ from NSG 4, rel_l2={e:.3}, misses={d}/{d} -> FAIL\n", .{
            m, n, k, x_f32, force_row, bad, met.rel_l2, met.bound_misses, met.count,
        });
    }
    return pass;
}

pub fn gemvHint8Correctness() !void {
    if (!sdk.mlx_device.naxAvailable()) return error.SkipZigTest;
    mlx.mlx_set_error_handler(errHandler, null, null);
    const s = mlx.mlx_default_gpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);

    var ok = true;
    const ms = [_]usize{ 1, 4, 8 };
    const ks = [_]usize{ 64, 128, 1152, 2304, 3072 };
    const ns = [_]usize{ 64, 1024, 2304 };
    const outs = [_]mlx.mlx_dtype{ .bfloat16, .float32 };

    var idx: u64 = 0;
    for (ms) |m| {
        for (ks) |k| {
            for (ns) |n| {
                for (outs) |out_dt| {
                    ok = (try checkCase(m, n, k, false, false, out_dt, 0xD000 + idx * 4, s)) and ok;
                    idx += 1;
                }
            }
        }
    }

    ok = (try checkCase(1, 64, 64, true, false, .float32, 0xE001, s)) and ok;
    ok = (try checkCase(4, 1024, 1152, true, false, .bfloat16, 0xE002, s)) and ok;
    ok = (try checkCase(8, 2304, 2304, true, false, .float32, 0xE003, s)) and ok;
    ok = (try checkCase(16, 1024, 2304, false, false, .bfloat16, 0xE004, s)) and ok;
    ok = (try checkCase(16, 64, 128, true, false, .float32, 0xE005, s)) and ok;
    ok = (try checkCase(3, 200, 1152, false, false, .float16, 0xE006, s)) and ok;
    ok = (try checkCase(1, 1, 64, false, false, .float32, 0xE007, s)) and ok;
    ok = (try checkCase(1, 8600, 2304, false, true, .bfloat16, 0xE008, s)) and ok;
    ok = (try checkCase(4, 1024, 2304, true, true, .float32, 0xE009, s)) and ok;
    ok = (try checkCase(7, 2304, 2304, false, true, .bfloat16, 0xE00B, s)) and ok;
    ok = (try checkCase(8, 2304, 2304, false, true, .bfloat16, 0xE00C, s)) and ok;
    ok = (try checkCase(7, 2304, 2304, false, false, .bfloat16, 0xE00D, s)) and ok;
    ok = (try checkCase(16, 2304, 3072, false, true, .bfloat16, 0xE00A, s)) and ok;

    ok = (try checkPlantsAndRefusals(s)) and ok;
    for ([_]usize{ 1, 4, 8 }) |m| {
        ok = (try checkMulti3NsgCase(m, 192, 64, 128, 2304, false, false, .bfloat16, 0x7100 + m, s)) and ok;
        ok = (try checkMulti3NsgCase(m, 200, 53, 131, 2304, false, true, .bfloat16, 0x7200 + m, s)) and ok;
        ok = (try checkMulti3NsgCase(m, 192, 64, 128, 256, true, true, .float32, 0x7300 + m, s)) and ok;
    }
    for ([_]usize{ 1, 3, 4, 7, 8, 16 }) |m| {
        ok = (try checkSingleNsgCase(m, 200, 2304, false, true, .bfloat16, 0x7400 + m, s)) and ok;
        ok = (try checkSingleNsgCase(m, 1088, 2304, false, false, .bfloat16, 0x7500 + m, s)) and ok;
        ok = (try checkSingleNsgCase(m, 200, 1152, true, true, .float32, 0x7600 + m, s)) and ok;
        ok = (try checkSingleNsgCase(m, 64, 3072, true, false, .float32, 0x7700 + m, s)) and ok;
    }
    std.debug.print("gpu-nax hint8_gemv: {d} grid cases + f32/M=16/edge + plants/refusals + multi3_nsg + single_nsg2 -> {s}\n", .{
        idx, if (ok) "ok" else "FAIL",
    });
    try std.testing.expect(ok);
}

fn outKind(dt: mlx.mlx_dtype) bf64.Out {
    return switch (dt) {
        .bfloat16 => .bf16,
        .float16 => .f16,
        else => .f32,
    };
}

fn checkNarrowQuant(m_cnt: usize, k_cnt: usize, is_block: bool, as_f32: bool, seed: u64, s: mlx.mlx_stream) !bool {
    const alloc = std.heap.c_allocator;
    const x_vals = try alloc.alloc(f32, m_cnt * k_cnt);
    defer alloc.free(x_vals);
    fillNormalBf16F32(x_vals, seed, !as_f32);
    if (m_cnt >= 3) {
        x_vals[0 * k_cnt + 17] = if (as_f32) 1000.0 else host.bf16Value(host.bf16Bits(1000.0));
        @memset(x_vals[1 * k_cnt + 0 ..][0..256], 0);
        for (x_vals[2 * k_cnt ..][0..256]) |*vp| {
            vp.* = if (as_f32) vp.* * 3.0 else host.bf16Value(host.bf16Bits(vp.* * 3.0));
        }
    }

    var want = try bf64.quantizeActSmallMOracle(alloc, x_vals, m_cnt, k_cnt, is_block);
    defer want.deinit(alloc);

    const x32 = mlx.mlx_array_new_data(x_vals.ptr, &[_]c_int{ @intCast(m_cnt), @intCast(k_cnt) }, 2, .float32);
    defer _ = mlx.mlx_array_free(x32);
    var x_in = x32;
    var x_bf = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(x_bf);
    if (!as_f32) {
        try mlx.check(mlx.mlx_astype(&x_bf, x32, .bfloat16, s));
        x_in = x_bf;
    }

    var got = try gv.quantizeActSmallM(x_in, is_block, s);
    defer got.deinit();
    try mlx.check(mlx.mlx_array_eval(got.q));
    try mlx.check(mlx.mlx_array_eval(got.s));

    var q32 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(q32);
    try mlx.check(mlx.mlx_astype(&q32, got.q, .int32, s));
    try mlx.check(mlx.mlx_array_eval(q32));

    const q_got = (mlx.mlx_array_data_int32(q32) orelse return error.NoHostData)[0 .. m_cnt * k_cnt];
    const s_got = (mlx.mlx_array_data_float32(got.s) orelse return error.NoHostData)[0..want.s.len];
    var bad: usize = 0;
    for (q_got, want.q) |qg, qw| bad += @intFromBool(qg != qw);
    for (s_got, want.s) |sg_v, sw_v| bad += @intFromBool(@as(u32, @bitCast(sg_v)) != @as(u32, @bitCast(sw_v)));
    if (bad > 0) {
        std.debug.print("gpu-nax quantizeActSmallM {d}x{d} block={} f32={}: {d} mismatches -> FAIL\n", .{ m_cnt, k_cnt, is_block, as_f32, bad });
    }
    return bad == 0;
}

fn checkNarrowGemmOpts(m_cnt: usize, n_cnt: usize, k_cnt: usize, is_block: bool, out_dt: mlx.mlx_dtype, bn: c_int, nsg: c_int, seed: u64, s: mlx.mlx_stream) !bool {
    const alloc = std.heap.c_allocator;
    const x_vals = try alloc.alloc(f32, m_cnt * k_cnt);
    defer alloc.free(x_vals);
    const w_vals = try alloc.alloc(f32, n_cnt * k_cnt);
    defer alloc.free(w_vals);
    fillNormalBf16F32(x_vals, seed, true);
    fillNormalBf16F32(w_vals, seed + 1, false);

    var xq_host = try bf64.quantizeActSmallMOracle(alloc, x_vals, m_cnt, k_cnt, is_block);
    defer xq_host.deinit(alloc);
    var wq_host = try bf64.quantizeActSmallMOracle(alloc, w_vals, n_cnt, k_cnt, is_block);
    defer wq_host.deinit(alloc);

    const x_f32 = mlx.mlx_array_new_data(x_vals.ptr, &[_]c_int{ @intCast(m_cnt), @intCast(k_cnt) }, 2, .float32);
    defer _ = mlx.mlx_array_free(x_f32);
    var x_bf = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(x_bf);
    try mlx.check(mlx.mlx_astype(&x_bf, x_f32, .bfloat16, s));

    var q_act = try gv.quantizeActSmallM(x_bf, is_block, s);
    defer q_act.deinit();

    const w_arr = arrays.array(.i8, std.mem.sliceAsBytes(wq_host.q), n_cnt, k_cnt);
    defer _ = mlx.mlx_array_free(w_arr);
    const nb_cnt = k_cnt / 256;
    const ws_row_sh = [_]c_int{@intCast(n_cnt)};
    const ws_blk_sh = [_]c_int{ @intCast(n_cnt), @intCast(nb_cnt) };
    const ws_arr = if (is_block)
        mlx.mlx_array_new_data(wq_host.s.ptr, &ws_blk_sh, 2, .float32)
    else
        mlx.mlx_array_new_data(wq_host.s.ptr, &ws_row_sh, 1, .float32);
    defer _ = mlx.mlx_array_free(ws_arr);

    const y = try gv.gemmI8NarrowWithOpts(q_act.q, q_act.s, w_arr, ws_arr, out_dt, bn, nsg, s);
    defer _ = mlx.mlx_array_free(y);
    try mlx.check(mlx.mlx_array_eval(y));

    const bm_used = gv.selectNarrowBmFor(@intCast(m_cnt), @intCast(n_cnt), bn, nsg);
    const fold_nsg: usize = if (bm_used == 16) @intCast(nsg) else 1;
    const out_kind = outKind(out_dt);
    const V = 8;
    var bit_bad: usize = 0;
    var err_sq: f64 = 0;
    var ref_sq: f64 = 0;
    for (0..m_cnt) |row_i| {
        const xr = x_vals[row_i * k_cnt ..][0..k_cnt];
        for (0..n_cnt) |col_i| {
            const want_val = bf64.roundOut(out_kind, bf64.foldNarrowRowMajor(&xq_host, row_i, &wq_host, col_i, is_block, fold_nsg));
            const got_val = arrays.outAt(y, out_dt, row_i * n_cnt + col_i);
            if (got_val != want_val) bit_bad += 1;

            const wr = w_vals[col_i * k_cnt ..][0..k_cnt];
            var bacc: @Vector(V, f64) = @splat(0);
            var k_i: usize = 0;
            while (k_i + V <= k_cnt) : (k_i += V) {
                const xv_vec: @Vector(V, f64) = @floatCast(@as(@Vector(V, f32), xr[k_i..][0..V].*));
                const wv_vec: @Vector(V, f64) = @floatCast(@as(@Vector(V, f32), wr[k_i..][0..V].*));
                bacc += xv_vec * wv_vec;
            }
            var f64_dot = @reduce(.Add, bacc);
            while (k_i < k_cnt) : (k_i += 1) f64_dot += @as(f64, xr[k_i]) * @as(f64, wr[k_i]);
            const diff = got_val - f64_dot;
            err_sq += diff * diff;
            ref_sq += f64_dot * f64_dot;
        }
    }
    const rel_l2 = if (ref_sq > 0) @sqrt(err_sq / ref_sq) else @sqrt(err_sq);
    const pass = bit_bad == 0 and rel_l2 < 0.03;
    if (!pass) {
        std.debug.print("gpu-nax gemmI8Narrow {d}x{d}x{d} bn={d} nsg={d} block={} out={}: bit_bad={d} rel_l2={e:.3} -> FAIL\n", .{
            m_cnt, n_cnt, k_cnt, bn, nsg, is_block, @intFromEnum(out_dt), bit_bad, rel_l2,
        });
    }
    return pass;
}

fn checkNarrowMulti3Case(m_cnt: usize, n0: usize, n1: usize, n2: usize, k_cnt: usize, is_block: bool, out_dt: mlx.mlx_dtype, bn: c_int, nsg: c_int, seed: u64, s: mlx.mlx_stream) !bool {
    const alloc = std.heap.c_allocator;
    const n_tot = n0 + n1 + n2;
    const nb_cnt = k_cnt / 256;
    const n_scales = if (is_block) m_cnt * nb_cnt else m_cnt;
    const wn_scales = if (is_block) n_tot * nb_cnt else n_tot;

    var x_h: [3]bf64.Quant = undefined;
    var xq_arrs: [3]mlx.mlx_array = undefined;
    var xs_arrs: [3]mlx.mlx_array = undefined;
    var inited: usize = 0;
    defer for (0..inited) |i| {
        x_h[i].deinit(alloc);
        _ = mlx.mlx_array_free(xq_arrs[i]);
        _ = mlx.mlx_array_free(xs_arrs[i]);
    };
    for (0..3) |i| {
        const xv = try alloc.alloc(f32, m_cnt * k_cnt);
        defer alloc.free(xv);
        fillNormalBf16F32(xv, seed + i * 101, true);
        x_h[i] = try bf64.quantizeActSmallMOracle(alloc, xv, m_cnt, k_cnt, is_block);
        xq_arrs[i] = arrays.array(.i8, std.mem.sliceAsBytes(x_h[i].q), m_cnt, k_cnt);
        const ssh_blk = [_]c_int{ @intCast(m_cnt), @intCast(nb_cnt) };
        const ssh_row = [_]c_int{@intCast(m_cnt)};
        xs_arrs[i] = if (is_block)
            mlx.mlx_array_new_data(x_h[i].s[0..n_scales].ptr, &ssh_blk, 2, .float32)
        else
            mlx.mlx_array_new_data(x_h[i].s[0..n_scales].ptr, &ssh_row, 1, .float32);
        inited += 1;
    }

    const wv = try alloc.alloc(f32, n_tot * k_cnt);
    defer alloc.free(wv);
    fillNormalBf16F32(wv, seed + 505, false);
    var w_h = try bf64.quantizeActSmallMOracle(alloc, wv, n_tot, k_cnt, is_block);
    defer w_h.deinit(alloc);
    const wq_arr = arrays.array(.i8, std.mem.sliceAsBytes(w_h.q), n_tot, k_cnt);
    defer _ = mlx.mlx_array_free(wq_arr);
    const wsh_blk = [_]c_int{ @intCast(n_tot), @intCast(nb_cnt) };
    const wsh_row = [_]c_int{@intCast(n_tot)};
    const ws_arr = if (is_block)
        mlx.mlx_array_new_data(w_h.s[0..wn_scales].ptr, &wsh_blk, 2, .float32)
    else
        mlx.mlx_array_new_data(w_h.s[0..wn_scales].ptr, &wsh_row, 1, .float32);
    defer _ = mlx.mlx_array_free(ws_arr);

    const y = try gv.gemmI8NarrowMulti3WithOpts(
        xq_arrs[0],
        xs_arrs[0],
        xq_arrs[1],
        xs_arrs[1],
        xq_arrs[2],
        xs_arrs[2],
        wq_arr,
        ws_arr,
        @intCast(n0),
        @intCast(n0 + n1),
        out_dt,
        bn,
        nsg,
        s,
    );
    defer _ = mlx.mlx_array_free(y);
    try mlx.check(mlx.mlx_array_eval(y));

    const bm_used = gv.selectNarrowBmFor(@intCast(m_cnt), @intCast(n_tot), bn, nsg);
    const fold_nsg: usize = if (bm_used == 16) @intCast(nsg) else 1;
    const out_kind = outKind(out_dt);
    var bit_bad: usize = 0;
    for (0..m_cnt) |row_i| {
        for (0..n_tot) |col_i| {
            const branch: usize = if (col_i < n0) 0 else if (col_i < n0 + n1) 1 else 2;
            const want_val = bf64.roundOut(out_kind, bf64.foldNarrowRowMajor(&x_h[branch], row_i, &w_h, col_i, is_block, fold_nsg));
            const got_val = arrays.outAt(y, out_dt, row_i * n_tot + col_i);
            if (got_val != want_val) bit_bad += 1;
        }
    }
    if (bit_bad > 0) {
        std.debug.print("gpu-nax gemmI8NarrowMulti3 M={d} N={d} K={d} bn={d} nsg={d} block={}: bit_bad={d} -> FAIL\n", .{
            m_cnt, n_tot, k_cnt, bn, nsg, is_block, bit_bad,
        });
    }
    return bit_bad == 0;
}

fn checkNarrowGemm(m_cnt: usize, n_cnt: usize, k_cnt: usize, is_block: bool, out_dt: mlx.mlx_dtype, seed: u64, s: mlx.mlx_stream) !bool {
    return checkNarrowGemmOpts(m_cnt, n_cnt, k_cnt, is_block, out_dt, 64, gv.narrow_nsg, seed, s);
}

fn checkNarrowPlantsAndRefusals(s: mlx.mlx_stream) !bool {
    const alloc = std.heap.c_allocator;
    var ok = true;

    {
        const m_cnt: usize = 7;
        const n_cnt: usize = 64;
        const k_cnt: usize = 2304;
        const nb_cnt = k_cnt / 256;
        const x_vals = try alloc.alloc(f32, m_cnt * k_cnt);
        defer alloc.free(x_vals);
        const w_vals = try alloc.alloc(f32, n_cnt * k_cnt);
        defer alloc.free(w_vals);
        fillNormalBf16F32(x_vals, 0xF100, true);
        fillNormalBf16F32(w_vals, 0xF200, false);

        var xq_h = try bf64.quantizeActSmallMOracle(alloc, x_vals, m_cnt, k_cnt, true);
        defer xq_h.deinit(alloc);
        var wq_h = try bf64.quantizeActSmallMOracle(alloc, w_vals, n_cnt, k_cnt, true);
        defer wq_h.deinit(alloc);

        const xq_arr = arrays.array(.i8, std.mem.sliceAsBytes(xq_h.q), m_cnt, k_cnt);
        defer _ = mlx.mlx_array_free(xq_arr);
        const xs_arr = mlx.mlx_array_new_data(xq_h.s.ptr, &[_]c_int{ @intCast(m_cnt), @intCast(nb_cnt) }, 2, .float32);
        defer _ = mlx.mlx_array_free(xs_arr);
        const wq_arr = arrays.array(.i8, std.mem.sliceAsBytes(wq_h.q), n_cnt, k_cnt);
        defer _ = mlx.mlx_array_free(wq_arr);
        const ws_arr = mlx.mlx_array_new_data(wq_h.s.ptr, &[_]c_int{ @intCast(n_cnt), @intCast(nb_cnt) }, 2, .float32);
        defer _ = mlx.mlx_array_free(ws_arr);

        const xq_shift = try alloc.alloc(i8, xq_h.q.len);
        defer alloc.free(xq_shift);
        @memcpy(xq_shift[0 .. (m_cnt - 1) * k_cnt], xq_h.q[k_cnt..]);
        @memcpy(xq_shift[(m_cnt - 1) * k_cnt ..], xq_h.q[0..k_cnt]);
        const xqs_arr = arrays.array(.i8, std.mem.sliceAsBytes(xq_shift), m_cnt, k_cnt);
        defer _ = mlx.mlx_array_free(xqs_arr);
        const y_p1 = try gv.gemmI8Narrow(xqs_arr, xs_arr, wq_arr, ws_arr, .float32, s);
        defer _ = mlx.mlx_array_free(y_p1);
        try mlx.check(mlx.mlx_array_eval(y_p1));

        var err_p1: usize = 0;
        for (0..m_cnt) |row_i| {
            for (0..n_cnt) |col_i| {
                const want_v = bf64.foldNarrowRowMajor(&xq_h, row_i, &wq_h, col_i, true, @intCast(gv.narrow_nsg));
                if (arrays.outAt(y_p1, .float32, row_i * n_cnt + col_i) != want_v) err_p1 += 1;
            }
        }
        ok = ok and (err_p1 * 2 > m_cnt * n_cnt);

        const ws_shift = try alloc.alloc(f32, wq_h.s.len);
        defer alloc.free(ws_shift);
        for (0..n_cnt) |col_i| {
            for (0..nb_cnt) |blk_i| {
                ws_shift[col_i * nb_cnt + blk_i] = wq_h.s[col_i * nb_cnt + (blk_i + 1) % nb_cnt];
            }
        }
        const wss_arr = mlx.mlx_array_new_data(ws_shift.ptr, &[_]c_int{ @intCast(n_cnt), @intCast(nb_cnt) }, 2, .float32);
        defer _ = mlx.mlx_array_free(wss_arr);
        const y_p2 = try gv.gemmI8Narrow(xq_arr, xs_arr, wq_arr, wss_arr, .float32, s);
        defer _ = mlx.mlx_array_free(y_p2);
        try mlx.check(mlx.mlx_array_eval(y_p2));

        var err_p2: usize = 0;
        for (0..m_cnt) |row_i| {
            for (0..n_cnt) |col_i| {
                const want_v = bf64.foldNarrowRowMajor(&xq_h, row_i, &wq_h, col_i, true, @intCast(gv.narrow_nsg));
                if (arrays.outAt(y_p2, .float32, row_i * n_cnt + col_i) != want_v) err_p2 += 1;
            }
        }
        ok = ok and (err_p2 * 2 > m_cnt * n_cnt);
    }

    {
        const zf = try alloc.alloc(f32, 65 * 256);
        defer alloc.free(zf);
        @memset(zf, 0);
        const zi = try alloc.alloc(u8, 65 * 256);
        defer alloc.free(zi);
        @memset(zi, 0);

        const x_ok = mlx.mlx_array_new_data(zf.ptr, &[_]c_int{ 8, 256 }, 2, .float32);
        defer _ = mlx.mlx_array_free(x_ok);
        const x_m65 = mlx.mlx_array_new_data(zf.ptr, &[_]c_int{ 65, 256 }, 2, .float32);
        defer _ = mlx.mlx_array_free(x_m65);
        const x_k128 = mlx.mlx_array_new_data(zf.ptr, &[_]c_int{ 8, 128 }, 2, .float32);
        defer _ = mlx.mlx_array_free(x_k128);

        const xq_ok = arrays.array(.i8, zi[0 .. 8 * 256], 8, 256);
        defer _ = mlx.mlx_array_free(xq_ok);
        const xq_m65 = arrays.array(.i8, zi[0 .. 65 * 256], 65, 256);
        defer _ = mlx.mlx_array_free(xq_m65);
        const wq_ok = arrays.array(.i8, zi[0 .. 64 * 256], 64, 256);
        defer _ = mlx.mlx_array_free(wq_ok);
        const wq_n65 = arrays.array(.i8, zi[0 .. 65 * 256], 65, 256);
        defer _ = mlx.mlx_array_free(wq_n65);
        const wq_n32 = arrays.array(.i8, zi[0 .. 32 * 256], 32, 256);
        defer _ = mlx.mlx_array_free(wq_n32);

        const xs_rf = mlx.mlx_array_new_data(zf.ptr, &[_]c_int{8}, 1, .float32);
        defer _ = mlx.mlx_array_free(xs_rf);
        const xs_rf65 = mlx.mlx_array_new_data(zf.ptr, &[_]c_int{65}, 1, .float32);
        defer _ = mlx.mlx_array_free(xs_rf65);
        const ws_rf = mlx.mlx_array_new_data(zf.ptr, &[_]c_int{64}, 1, .float32);
        defer _ = mlx.mlx_array_free(ws_rf);
        const ws_rf32 = mlx.mlx_array_new_data(zf.ptr, &[_]c_int{32}, 1, .float32);
        defer _ = mlx.mlx_array_free(ws_rf32);
        const xs_blk = mlx.mlx_array_new_data(zf.ptr, &[_]c_int{ 8, 1 }, 2, .float32);
        defer _ = mlx.mlx_array_free(xs_blk);
        const ws_blk = mlx.mlx_array_new_data(zf.ptr, &[_]c_int{ 64, 1 }, 2, .float32);
        defer _ = mlx.mlx_array_free(ws_blk);

        ok = ok and (gv.refusalQuantActSmallM(x_m65) != null);
        ok = ok and (gv.refusalQuantActSmallM(x_k128) != null);
        ok = ok and (gv.refusalQuantActSmallM(xq_ok) != null);
        ok = ok and (gv.refusalQuantActSmallM(x_ok) == null);

        ok = ok and (gv.refusalGemmI8NarrowWithOpts(xq_m65, xs_rf65, wq_ok, ws_rf, .bfloat16, 64, 4) != null);
        ok = ok and (gv.refusalGemmI8NarrowWithOpts(xq_ok, xs_rf, wq_n65, ws_rf, .bfloat16, 64, 4) != null);
        ok = ok and (gv.refusalGemmI8NarrowWithOpts(xq_ok, xs_rf, wq_ok, ws_blk, .bfloat16, 64, 4) != null);
        ok = ok and (gv.refusalGemmI8NarrowWithOpts(xq_ok, xs_rf, wq_ok, ws_rf, .int32, 64, 4) != null);
        ok = ok and (gv.refusalGemmI8NarrowWithOpts(xq_ok, xs_rf, wq_ok, ws_rf, .bfloat16, 64, 4) == null);
        ok = ok and (gv.refusalGemmI8NarrowWithOpts(xq_ok, xs_blk, wq_ok, ws_blk, .float16, 64, 4) == null);
        ok = ok and (gv.refusalGemmI8NarrowWithOpts(xq_ok, xs_rf, wq_ok, ws_rf, .bfloat16, 48, 4) != null);
        ok = ok and (gv.refusalGemmI8NarrowWithOpts(xq_ok, xs_rf, wq_ok, ws_rf, .bfloat16, 32, 3) != null);
        ok = ok and (gv.refusalGemmI8NarrowWithOpts(xq_ok, xs_rf, wq_n32, ws_rf32, .bfloat16, 64, 4) != null);
        ok = ok and (gv.refusalGemmI8NarrowWithOpts(xq_ok, xs_rf, wq_n32, ws_rf32, .bfloat16, 32, 4) == null);
        ok = ok and (gv.refusalGemmI8NarrowWithOpts(xq_ok, xs_rf, wq_n32, ws_rf32, .bfloat16, 32, 2) == null);

        // BM > 16 allows N % 64 == 0 (N >= 128) for BN=128 while BM=16 keeps N % 128 == 0.
        const xq_m17 = arrays.array(.i8, zi[0 .. 17 * 256], 17, 256);
        defer _ = mlx.mlx_array_free(xq_m17);
        const xs_rf17 = mlx.mlx_array_new_data(zf.ptr, &[_]c_int{17}, 1, .float32);
        defer _ = mlx.mlx_array_free(xs_rf17);
        const wq_n192 = arrays.array(.i8, zi[0 .. 192 * 256], 192, 256);
        defer _ = mlx.mlx_array_free(wq_n192);
        const ws_rf192 = mlx.mlx_array_new_data(zf.ptr, &[_]c_int{192}, 1, .float32);
        defer _ = mlx.mlx_array_free(ws_rf192);
        const wq_n160 = arrays.array(.i8, zi[0 .. 160 * 256], 160, 256);
        defer _ = mlx.mlx_array_free(wq_n160);
        const ws_rf160 = mlx.mlx_array_new_data(zf.ptr, &[_]c_int{160}, 1, .float32);
        defer _ = mlx.mlx_array_free(ws_rf160);
        const wq_n320 = arrays.array(.i8, zi[0 .. 320 * 256], 320, 256);
        defer _ = mlx.mlx_array_free(wq_n320);
        const ws_rf320 = mlx.mlx_array_new_data(zf.ptr, &[_]c_int{320}, 1, .float32);
        defer _ = mlx.mlx_array_free(ws_rf320);
        ok = ok and (gv.refusalGemmI8NarrowWithOpts(xq_ok, xs_rf, wq_n192, ws_rf192, .bfloat16, 128, 2) != null);
        ok = ok and (gv.refusalGemmI8NarrowWithOpts(xq_m17, xs_rf17, wq_n192, ws_rf192, .bfloat16, 128, 2) == null);
        ok = ok and (gv.refusalGemmI8NarrowWithOpts(xq_m17, xs_rf17, wq_ok, ws_rf, .bfloat16, 128, 2) != null);
        ok = ok and (gv.refusalGemmI8NarrowWithOpts(xq_m17, xs_rf17, wq_n160, ws_rf160, .bfloat16, 128, 2) != null);
        ok = ok and (gv.refusalGemmI8NarrowMulti3WithOpts(xq_m17, xs_rf17, xq_m17, xs_rf17, xq_m17, xs_rf17, wq_n192, ws_rf192, 64, 128, .bfloat16, 128, 2) != null);
        ok = ok and (gv.refusalGemmI8NarrowMulti3WithOpts(xq_m17, xs_rf17, xq_m17, xs_rf17, xq_m17, xs_rf17, wq_n320, ws_rf320, 128, 256, .bfloat16, 128, 2) == null);
    }

    return ok;
}

pub fn gemmI8NarrowCorrectness() !void {
    if (!sdk.mlx_device.naxAvailable()) return error.SkipZigTest;
    mlx.mlx_set_error_handler(errHandler, null, null);
    const s = mlx.mlx_default_gpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);

    var ok = true;
    for ([_]usize{ 1, 7, 16, 17, 24, 32, 48, 64 }) |m_cnt| {
        for ([_]usize{ 256, 2304, 3072, 6912, 8192, 9216 }) |k_cnt| {
            for ([_]bool{ false, true }) |is_block| {
                for ([_]bool{ false, true }) |as_f32| {
                    ok = (try checkNarrowQuant(m_cnt, k_cnt, is_block, as_f32, 0x9000 + m_cnt * 32 + k_cnt, s)) and ok;
                }
            }
        }
    }

    for ([_]usize{ 1, 7, 16, 17, 24, 32, 48, 64 }) |m_cnt| {
        for ([_]usize{ 64, 1024 }) |n_cnt| {
            for ([_]usize{ 256, 2304, 3072 }) |k_cnt| {
                for ([_]bool{ false, true }) |is_block| {
                    for ([_]mlx.mlx_dtype{ .bfloat16, .float32 }) |out_dt| {
                        ok = (try checkNarrowGemm(m_cnt, n_cnt, k_cnt, is_block, out_dt, 0xA000 + m_cnt * 64 + n_cnt + k_cnt + @intFromBool(is_block), s)) and ok;
                    }
                }
            }
        }
    }
    ok = (try checkNarrowGemm(8, 2304, 3072, false, .bfloat16, 0xB000, s)) and ok;
    ok = (try checkNarrowGemm(8, 2304, 3072, true, .float32, 0xB001, s)) and ok;
    ok = (try checkNarrowGemm(7, 2304, 2304, true, .float16, 0xB002, s)) and ok;
    ok = (try checkNarrowGemm(17, 1024, 3072, false, .float16, 0xB003, s)) and ok;
    ok = (try checkNarrowGemm(32, 2304, 2304, true, .bfloat16, 0xB004, s)) and ok;
    ok = (try checkNarrowGemm(48, 2304, 2304, false, .bfloat16, 0xB005, s)) and ok;
    ok = (try checkNarrowGemm(64, 2304, 3072, true, .float16, 0xB006, s)) and ok;

    for ([_]struct { bn: c_int, nsg: c_int }{
        .{ .bn = 32, .nsg = 4 },
        .{ .bn = 32, .nsg = 2 },
        .{ .bn = 64, .nsg = 2 },
        .{ .bn = 128, .nsg = 2 },
    }) |cfg| {
        const n_list = if (cfg.bn == 32) [_]usize{ 32, 64, 2304 } else if (cfg.bn == 64) [_]usize{ 64, 128, 2304 } else [_]usize{ 128, 256, 2304 };
        for ([_]usize{ 1, 7, 8, 16, 17, 24, 32, 48, 64 }) |m_cnt| {
            for (n_list) |n_cnt| {
                for ([_]usize{ 256, 2048, 2304 }) |k_cnt| {
                    for ([_]bool{ false, true }) |is_block| {
                        for ([_]mlx.mlx_dtype{ .bfloat16, .float32 }) |out_dt| {
                            ok = (try checkNarrowGemmOpts(m_cnt, n_cnt, k_cnt, is_block, out_dt, cfg.bn, cfg.nsg, 0xC000 + m_cnt * 64 + n_cnt + k_cnt + @as(usize, @intCast(cfg.bn)) + @as(usize, @intCast(cfg.nsg)) + @intFromBool(is_block), s)) and ok;
                        }
                    }
                }
            }
        }
    }
    for ([_]usize{ 1, 4, 7, 8, 17, 24, 32, 48, 64 }) |m_cnt| {
        for ([_]bool{ false, true }) |is_block| {
            ok = (try checkNarrowMulti3Case(m_cnt, 192, 64, 128, 2304, is_block, .bfloat16, 64, 4, 0xD100 + m_cnt + @intFromBool(is_block), s)) and ok;
            ok = (try checkNarrowMulti3Case(m_cnt, 256, 128, 256, 2304, is_block, .float32, 128, 2, 0xD200 + m_cnt + @intFromBool(is_block), s)) and ok;
        }
    }
    // N % 64 == 0 (not % 128) with BN=128 at BM > 16 (RF + B256F) and dT.store(dS) full-tile float16 parity.
    for ([_]usize{ 17, 32, 48, 64 }) |m_cnt| {
        for ([_]struct { n0: usize, n1: usize, n2: usize, k: usize }{
            .{ .n0 = 256, .n1 = 512, .n2 = 320, .k = 2304 }, // N = 1088
            .{ .n0 = 2048, .n1 = 2048, .n2 = 2496, .k = 256 }, // N = 6592
            .{ .n0 = 2048, .n1 = 4096, .n2 = 2496, .k = 256 }, // N = 8640
        }) |sp| {
            const n_tot = sp.n0 + sp.n1 + sp.n2;
            for ([_]bool{ false, true }) |is_block| {
                ok = (try checkNarrowGemmOpts(m_cnt, n_tot, sp.k, is_block, .bfloat16, 128, 2, 0xD300 + m_cnt + n_tot + @intFromBool(is_block), s)) and ok;
                ok = (try checkNarrowMulti3Case(m_cnt, sp.n0, sp.n1, sp.n2, sp.k, is_block, .float32, 128, 2, 0xD400 + m_cnt + n_tot + @intFromBool(is_block), s)) and ok;
            }
        }
    }
    for ([_]usize{ 32, 64 }) |m_cnt| {
        for ([_]struct { bn: c_int, nsg: c_int }{
            .{ .bn = 32, .nsg = 2 },
            .{ .bn = 32, .nsg = 4 },
            .{ .bn = 64, .nsg = 2 },
            .{ .bn = 64, .nsg = 4 },
            .{ .bn = 128, .nsg = 2 },
            .{ .bn = 128, .nsg = 4 },
        }) |cfg| {
            ok = (try checkNarrowGemmOpts(m_cnt, 256, 256, false, .float16, cfg.bn, cfg.nsg, 0xD500 + m_cnt + @as(usize, @intCast(cfg.bn)) + @as(usize, @intCast(cfg.nsg)), s)) and ok;
        }
    }
    ok = (try checkNarrowPlantsAndRefusals(s)) and ok;

    std.debug.print("gpu-nax hint8_nax_narrow: quantizeActSmallM + gemmI8Narrow (M=1..64, Multi3, RF/B256F, plants/refusals) -> {s}\n", .{
        if (ok) "ok" else "FAIL",
    });
    try std.testing.expect(ok);
}

fn checkRotateHint8Case(m_cnt: usize, k_cnt: usize, h_blk: usize, x_f32: bool, out_dt: mlx.mlx_dtype, seed: u64, s: mlx.mlx_stream) !bool {
    const a = std.heap.c_allocator;
    const x_vals = try a.alloc(f32, m_cnt * k_cnt);
    defer a.free(x_vals);
    fillNormalBf16F32(x_vals, seed, !x_f32);

    const x_f32_arr = mlx.mlx_array_new_data(x_vals.ptr, &[_]c_int{ @intCast(m_cnt), @intCast(k_cnt) }, 2, .float32);
    defer _ = mlx.mlx_array_free(x_f32_arr);
    var x_arr = x_f32_arr;
    var x_bf16 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(x_bf16);
    if (!x_f32) {
        try mlx.check(mlx.mlx_astype(&x_bf16, x_f32_arr, .bfloat16, s));
        x_arr = x_bf16;
    }

    const y = try gv.rotateHint8(x_arr, @intCast(h_blk), out_dt, s);
    defer _ = mlx.mlx_array_free(y);
    try mlx.check(mlx.mlx_array_eval(y));

    const ref_row = try a.alloc(f32, k_cnt);
    defer a.free(ref_row);
    var err_sq: f64 = 0;
    var ref_sq: f64 = 0;
    const tol: f64 = if (out_dt == .bfloat16) 1e-2 else 1e-5;
    for (0..m_cnt) |mi| {
        @memcpy(ref_row, x_vals[mi * k_cnt ..][0..k_cnt]);
        bf64.rotateRow(ref_row, @intCast(h_blk));
        for (0..k_cnt) |ki| {
            const want = arrays.roundTo(out_dt, ref_row[ki]);
            const got = arrays.outAt(y, out_dt, mi * k_cnt + ki);
            const diff = got - want;
            err_sq += diff * diff;
            ref_sq += want * want;
        }
    }
    const rel_l2 = if (ref_sq > 0) @sqrt(err_sq / ref_sq) else @sqrt(err_sq);
    if (rel_l2 > tol) {
        std.debug.print("gpu-nax rotateHint8 {d}x{d} H={d} in_f32={} out={d}: rel_l2={e:.3} -> FAIL\n", .{
            m_cnt, k_cnt, h_blk, x_f32, @intFromEnum(out_dt), rel_l2,
        });
        return false;
    }
    return true;
}

pub fn rotateHint8Correctness() !void {
    if (!sdk.mlx_device.naxAvailable()) return error.SkipZigTest;
    mlx.mlx_set_error_handler(errHandler, null, null);
    const s = mlx.mlx_default_gpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);

    var ok = true;
    for ([_]usize{ 1, 8, 64 }) |m_cnt| {
        for ([_]struct { k: usize, h: usize }{
            .{ .k = 1152, .h = 64 },
            .{ .k = 2304, .h = 256 },
        }) |kh| {
            for ([_]bool{ false, true }) |x_f32| {
                for ([_]mlx.mlx_dtype{ .bfloat16, .float32 }) |out_dt| {
                    ok = (try checkRotateHint8Case(m_cnt, kh.k, kh.h, x_f32, out_dt, 0x7000 + m_cnt * 13 + kh.k, s)) and ok;
                }
            }
        }
    }

    var z: [256]f32 = @splat(0);
    const x_bad_k = mlx.mlx_array_new_data(&z, &[_]c_int{ 1, 100 }, 2, .float32);
    defer _ = mlx.mlx_array_free(x_bad_k);
    const x_ok = mlx.mlx_array_new_data(&z, &[_]c_int{ 1, 256 }, 2, .float32);
    defer _ = mlx.mlx_array_free(x_ok);
    ok = ok and (gv.refusal(x_bad_k, x_bad_k, x_bad_k, .bfloat16) != null);

    std.debug.print("gpu-nax rotateHint8: M=1/8/64 K=1152/2304 H=64/256 bf16+f32 -> {s}\n", .{if (ok) "ok" else "FAIL"});
    try std.testing.expect(ok);
}
