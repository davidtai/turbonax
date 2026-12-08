//! Tests for `hint8_decode`: the affine Q4-G64 GEMV (`gemvQ4G64PreRotated`) against MLX's `quantized_matmul` and a
//! float64 sum, the hardware W8A16 GEMV (`gemvHint8W8a16HwPreRotated`) against the float64 reference and
//! `hint8_gemv.gemvHint8PreRotated`, and the fused narrow GEMM (`gemmI8NarrowFused`) against its host oracle bit for
//! bit, each with planted controls and its refusals. The fused narrow GEMM's host oracle test is MLX-free.

const std = @import("std");
const sdk = @import("sdk");
const mlx = sdk.mlx;
const bf64 = @import("w8a8_block_f64.zig");
const host = @import("../host.zig");
const arrays = @import("../arrays.zig");
const gv = @import("hint8_gemv.zig");
const ref = @import("hint8_gemv_f64.zig");
const dec = @import("hint8_decode.zig");
const fillNormalBf16F32 = ref.fillNormalBf16F32;
const computeF64Ref = ref.computeF64Ref;
const relL2 = ref.relL2;
const gemvQ4G64PreRotated = dec.gemvQ4G64PreRotated;
const refusalQ4G64PreRotated = dec.refusalQ4G64PreRotated;
const gemmI8NarrowFused = dec.gemmI8NarrowFused;
const refusalGemmI8NarrowFused = dec.refusalGemmI8NarrowFused;
const narrow_fused_nsg = dec.narrow_fused_nsg;

fn errHandler(text: [*:0]const u8, _: ?*anyopaque) callconv(.c) void {
    std.debug.print("[mlx] {s}\n", .{std.mem.span(text)});
}

// ── gemvQ4G64PreRotated ──

fn checkQ4G64Case(
    m_cnt: usize,
    n_cnt: usize,
    k_cnt: usize,
    x_dt: mlx.mlx_dtype,
    w_dt: mlx.mlx_dtype,
    out_dt: mlx.mlx_dtype,
    seed: u64,
    s: mlx.mlx_stream,
) !bool {
    const a = std.heap.c_allocator;
    const x_f32 = try a.alloc(f32, m_cnt * k_cnt);
    defer a.free(x_f32);
    const w_f32 = try a.alloc(f32, n_cnt * k_cnt);
    defer a.free(w_f32);
    fillNormalBf16F32(x_f32, seed, x_dt == .bfloat16);
    fillNormalBf16F32(w_f32, seed + 1, w_dt == .bfloat16);

    const x_f32_arr = mlx.mlx_array_new_data(x_f32.ptr, &[_]c_int{ @intCast(m_cnt), @intCast(k_cnt) }, 2, .float32);
    defer _ = mlx.mlx_array_free(x_f32_arr);
    var x_arr = x_f32_arr;
    var x_cast = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(x_cast);
    if (x_dt != .float32) {
        try mlx.check(mlx.mlx_astype(&x_cast, x_f32_arr, x_dt, s));
        x_arr = x_cast;
    }

    const w_f32_arr = mlx.mlx_array_new_data(w_f32.ptr, &[_]c_int{ @intCast(n_cnt), @intCast(k_cnt) }, 2, .float32);
    defer _ = mlx.mlx_array_free(w_f32_arr);
    var w_src = w_f32_arr;
    var w_cast = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(w_cast);
    if (w_dt != .float32) {
        try mlx.check(mlx.mlx_astype(&w_cast, w_f32_arr, w_dt, s));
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

    const y_got = try gemvQ4G64PreRotated(x_arr, wq, sc, bi, out_dt, s);
    defer _ = mlx.mlx_array_free(y_got);

    // Reference 1: MLX quantized_matmul (inputs cast to x_dt if needed, output cast to out_dt).
    var sc_x = sc;
    var bi_x = bi;
    var sc_cast = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(sc_cast);
    var bi_cast = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(bi_cast);
    if (mlx.mlx_array_dtype(sc) != x_dt) {
        try mlx.check(mlx.mlx_astype(&sc_cast, sc, x_dt, s));
        try mlx.check(mlx.mlx_astype(&bi_cast, bi, x_dt, s));
        sc_x = sc_cast;
        bi_x = bi_cast;
    }
    var y_qmm_raw = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(y_qmm_raw);
    try mlx.check(mlx.mlx_quantized_matmul(&y_qmm_raw, x_arr, wq, sc_x, bi_x, true, mlx.mlx_optional_int.some(64), mlx.mlx_optional_int.some(4), "affine", s));
    var y_qmm = y_qmm_raw;
    var y_qmm_cast = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(y_qmm_cast);
    if (mlx.mlx_array_dtype(y_qmm_raw) != out_dt) {
        try mlx.check(mlx.mlx_astype(&y_qmm_cast, y_qmm_raw, out_dt, s));
        y_qmm = y_qmm_cast;
    }

    const ev = mlx.mlx_vector_array_new_data(&[_]mlx.mlx_array{ y_got, y_qmm }, 2);
    defer _ = mlx.mlx_vector_array_free(ev);
    try mlx.check(mlx.mlx_eval(ev));

    // Reference 2: exact f64 dot product over quantized nibbles, scales, biases, and x_arr.
    var x_f32_eval = x_arr;
    var x_f32_tmp = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(x_f32_tmp);
    if (x_dt != .float32) {
        try mlx.check(mlx.mlx_astype(&x_f32_tmp, x_arr, .float32, s));
        x_f32_eval = x_f32_tmp;
    }
    var sc_f32_tmp = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(sc_f32_tmp);
    var bi_f32_tmp = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(bi_f32_tmp);
    var sc_f32_eval = sc;
    var bi_f32_eval = bi;
    if (w_dt != .float32) {
        try mlx.check(mlx.mlx_astype(&sc_f32_tmp, sc, .float32, s));
        try mlx.check(mlx.mlx_astype(&bi_f32_tmp, bi, .float32, s));
        sc_f32_eval = sc_f32_tmp;
        bi_f32_eval = bi_f32_tmp;
    }
    const ev_ref = mlx.mlx_vector_array_new_data(&[_]mlx.mlx_array{ x_f32_eval, wq, sc_f32_eval, bi_f32_eval }, 4);
    defer _ = mlx.mlx_vector_array_free(ev_ref);
    try mlx.check(mlx.mlx_eval(ev_ref));

    const xp = (mlx.mlx_array_data_float32(x_f32_eval) orelse return error.NoHostData)[0 .. m_cnt * k_cnt];
    const wp = (mlx.mlx_array_data_uint32(wq) orelse return error.NoHostData)[0 .. n_cnt * (k_cnt / 8)];
    const sp = (mlx.mlx_array_data_float32(sc_f32_eval) orelse return error.NoHostData)[0 .. n_cnt * (k_cnt / 64)];
    const bp = (mlx.mlx_array_data_float32(bi_f32_eval) orelse return error.NoHostData)[0 .. n_cnt * (k_cnt / 64)];

    const got_v = try a.alloc(f64, m_cnt * n_cnt);
    defer a.free(got_v);
    const qmm_v = try a.alloc(f64, m_cnt * n_cnt);
    defer a.free(qmm_v);
    const f64_v = try a.alloc(f64, m_cnt * n_cnt);
    defer a.free(f64_v);

    const ng64 = k_cnt / 64;
    for (0..m_cnt) |mi| {
        const xr = xp[mi * k_cnt ..][0..k_cnt];
        for (0..n_cnt) |ni| {
            const idx_out = mi * n_cnt + ni;
            got_v[idx_out] = arrays.outAt(y_got, out_dt, idx_out);
            qmm_v[idx_out] = arrays.outAt(y_qmm, out_dt, idx_out);
            var acc_f64: f64 = 0.0;
            for (0..ng64) |gi| {
                const sv: f64 = sp[ni * ng64 + gi];
                const bv: f64 = bp[ni * ng64 + gi];
                var d_grp: f64 = 0.0;
                var s_grp: f64 = 0.0;
                for (0..8) |qi| {
                    const u = wp[ni * (k_cnt / 8) + gi * 8 + qi];
                    inline for (0..8) |nib_i| {
                        const xv: f64 = xr[gi * 64 + qi * 8 + nib_i];
                        const qv_f: f64 = @floatFromInt((u >> @intCast(4 * nib_i)) & 0xF);
                        d_grp += qv_f * xv;
                        s_grp += xv;
                    }
                }
                acc_f64 += d_grp * sv + s_grp * bv;
            }
            f64_v[idx_out] = acc_f64;
        }
    }

    const qmm_l2 = relL2(got_v, qmm_v);
    const f64_l2 = relL2(got_v, f64_v);
    const l2_lim: f64 = switch (out_dt) {
        .float32 => if (x_dt == .float32) 1e-5 else 2e-3,
        .float16 => 2e-3,
        else => 8e-3,
    };
    const pass = f64_l2 <= l2_lim and (w_dt != x_dt or qmm_l2 <= l2_lim * 2.0);
    if (!pass) {
        std.debug.print("gpu-nax gemvQ4G64PreRotated {d}x{d}x{d} x={d} w={d} out={d}: f64_l2={e:.3} qmm_l2={e:.3} -> FAIL\n", .{
            m_cnt, n_cnt, k_cnt, @backingInt(x_dt), @backingInt(w_dt), @backingInt(out_dt), f64_l2, qmm_l2,
        });
    }
    return pass;
}

fn checkQ4G64Refusals(s: mlx.mlx_stream) !bool {
    const a = std.heap.c_allocator;
    const zf = try a.alloc(f32, 17 * 256);
    defer a.free(zf);
    @memset(zf, 0);
    const zu = try a.alloc(u32, 16 * 32);
    defer a.free(zu);
    @memset(zu, 0);

    const x_ok = mlx.mlx_array_new_data(zf.ptr, &[_]c_int{ 4, 256 }, 2, .float32);
    defer _ = mlx.mlx_array_free(x_ok);
    const x_m17 = mlx.mlx_array_new_data(zf.ptr, &[_]c_int{ 17, 256 }, 2, .float32);
    defer _ = mlx.mlx_array_free(x_m17);
    const x_k128 = mlx.mlx_array_new_data(zf.ptr, &[_]c_int{ 4, 128 }, 2, .float32);
    defer _ = mlx.mlx_array_free(x_k128);
    const w_ok = mlx.mlx_array_new_data(zu.ptr, &[_]c_int{ 16, 32 }, 2, .uint32);
    defer _ = mlx.mlx_array_free(w_ok);
    const w_bad = mlx.mlx_array_new_data(zu.ptr, &[_]c_int{ 16, 16 }, 2, .uint32);
    defer _ = mlx.mlx_array_free(w_bad);
    const sb_ok = mlx.mlx_array_new_data(zf.ptr, &[_]c_int{ 16, 4 }, 2, .float32);
    defer _ = mlx.mlx_array_free(sb_ok);
    const sb_bad = mlx.mlx_array_new_data(zf.ptr, &[_]c_int{ 16, 2 }, 2, .float32);
    defer _ = mlx.mlx_array_free(sb_bad);
    var sb_bf = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(sb_bf);
    try mlx.check(mlx.mlx_astype(&sb_bf, sb_ok, .bfloat16, s));

    var ok = true;
    ok = ok and (refusalQ4G64PreRotated(x_m17, w_ok, sb_ok, sb_ok, .bfloat16) != null);
    ok = ok and (refusalQ4G64PreRotated(x_k128, w_bad, sb_bad, sb_bad, .bfloat16) != null);
    ok = ok and (refusalQ4G64PreRotated(x_ok, w_bad, sb_ok, sb_ok, .bfloat16) != null);
    ok = ok and (refusalQ4G64PreRotated(x_ok, w_ok, sb_bad, sb_ok, .bfloat16) != null);
    ok = ok and (refusalQ4G64PreRotated(x_ok, w_ok, sb_ok, sb_ok, .int32) != null);
    ok = ok and (refusalQ4G64PreRotated(x_ok, w_ok, sb_bf, sb_bf, .bfloat16) == null);
    ok = ok and (refusalQ4G64PreRotated(x_ok, w_ok, sb_ok, sb_ok, .float32) == null);
    return ok;
}

pub fn gemvQ4G64Correctness() !void {
    if (!sdk.mlx_device.naxAvailable()) return error.SkipZigTest;
    mlx.mlx_set_error_handler(errHandler, null, null);
    const s = mlx.mlx_default_gpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);

    var ok = try checkQ4G64Refusals(s);
    // Test M = 1, 3, 4, 8 across [12288, 2048] and [2048, 4096] (covers STAGE_X+SUM64_TG, STAGE_X-only, and direct).
    for ([_]usize{ 1, 3, 4, 8 }) |m_cnt| {
        ok = (try checkQ4G64Case(m_cnt, 12288, 2048, .bfloat16, .bfloat16, .bfloat16, 0x4100 + m_cnt, s)) and ok;
        ok = (try checkQ4G64Case(m_cnt, 2048, 4096, .bfloat16, .bfloat16, .bfloat16, 0x4200 + m_cnt, s)) and ok;
    }
    // Additional coverage: M=2 at K=4096 (STAGE_X=1, SUM64_TG=0), M=16, non-multiple N=200, K=256, f16 & f32.
    ok = (try checkQ4G64Case(2, 2048, 4096, .float16, .float16, .float16, 0x4301, s)) and ok;
    ok = (try checkQ4G64Case(16, 200, 256, .bfloat16, .float16, .float32, 0x4302, s)) and ok;
    ok = (try checkQ4G64Case(3, 512, 2048, .float32, .float32, .float32, 0x4303, s)) and ok;
    ok = (try checkQ4G64Case(4, 512, 2048, .float16, .bfloat16, .bfloat16, 0x4304, s)) and ok;

    std.debug.print("gpu-nax gemvQ4G64PreRotated: M=1,3,4,8 [12288x2048 & 2048x4096] + edge/f16/f32 -> {s}\n", .{if (ok) "ok" else "FAIL"});
    try std.testing.expect(ok);
}

// ── gemvHint8W8a16HwPreRotated ──

fn checkW8a16HwRefusals(s: mlx.mlx_stream) !bool {
    const a = std.heap.c_allocator;
    const zf = try a.alloc(f32, 17 * 192);
    defer a.free(zf);
    @memset(zf, 0);
    const zi = try a.alloc(u8, 128 * 192);
    defer a.free(zi);
    @memset(zi, 0);

    const x_f32 = mlx.mlx_array_new_data(zf.ptr, &[_]c_int{ 4, 128 }, 2, .float32);
    defer _ = mlx.mlx_array_free(x_f32);
    var x_bf16 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(x_bf16);
    try mlx.check(mlx.mlx_astype(&x_bf16, x_f32, .bfloat16, s));

    const x_m17_f32 = mlx.mlx_array_new_data(zf.ptr, &[_]c_int{ 17, 128 }, 2, .float32);
    defer _ = mlx.mlx_array_free(x_m17_f32);
    var x_m17 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(x_m17);
    try mlx.check(mlx.mlx_astype(&x_m17, x_m17_f32, .bfloat16, s));

    const x_k100_f32 = mlx.mlx_array_new_data(zf.ptr, &[_]c_int{ 4, 100 }, 2, .float32);
    defer _ = mlx.mlx_array_free(x_k100_f32);
    var x_k100 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(x_k100);
    try mlx.check(mlx.mlx_astype(&x_k100, x_k100_f32, .bfloat16, s));

    const w_ok = arrays.array(.i8, zi[0 .. 128 * 128], 128, 128);
    defer _ = mlx.mlx_array_free(w_ok);
    const w_k100 = arrays.array(.i8, zi[0 .. 128 * 100], 128, 100);
    defer _ = mlx.mlx_array_free(w_k100);
    const w_f32 = mlx.mlx_array_new_data(zf.ptr, &[_]c_int{ 128, 128 }, 2, .float32);
    defer _ = mlx.mlx_array_free(w_f32);

    const ws_ok = mlx.mlx_array_new_data(zf.ptr, &[_]c_int{128}, 1, .float32);
    defer _ = mlx.mlx_array_free(ws_ok);
    const ws_2d = mlx.mlx_array_new_data(zf.ptr, &[_]c_int{ 1, 128 }, 2, .float32);
    defer _ = mlx.mlx_array_free(ws_2d);
    const ws_bad_len = mlx.mlx_array_new_data(zf.ptr, &[_]c_int{64}, 1, .float32);
    defer _ = mlx.mlx_array_free(ws_bad_len);
    var ws_bf16 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(ws_bf16);
    try mlx.check(mlx.mlx_astype(&ws_bf16, ws_ok, .bfloat16, s));

    var ok = true;
    // Single refusals.
    ok = ok and (dec.refusalW8a16HwPreRotated(x_f32, w_ok, ws_ok, .bfloat16) != null);
    ok = ok and (dec.refusalW8a16HwPreRotated(x_m17, w_ok, ws_ok, .bfloat16) != null);
    ok = ok and (dec.refusalW8a16HwPreRotated(x_k100, w_k100, ws_ok, .bfloat16) != null);
    ok = ok and (dec.refusalW8a16HwPreRotated(x_bf16, w_f32, ws_ok, .bfloat16) != null);
    ok = ok and (dec.refusalW8a16HwPreRotated(x_bf16, w_ok, ws_2d, .bfloat16) != null);
    ok = ok and (dec.refusalW8a16HwPreRotated(x_bf16, w_ok, ws_bad_len, .bfloat16) != null);
    ok = ok and (dec.refusalW8a16HwPreRotated(x_bf16, w_ok, ws_bf16, .bfloat16) != null);
    ok = ok and (dec.refusalW8a16HwPreRotated(x_bf16, w_ok, ws_ok, .int32) != null);
    ok = ok and (dec.refusalW8a16HwPreRotated(x_bf16, w_ok, ws_ok, .bfloat16) == null);
    ok = ok and (dec.refusalW8a16HwPreRotated(x_bf16, w_ok, ws_ok, .float16) == null);
    ok = ok and (dec.refusalW8a16HwPreRotated(x_bf16, w_ok, ws_ok, .float32) == null);

    // Invalid (bn, ks) config rejected.
    if (dec.gemvHint8W8a16HwPreRotated(x_bf16, w_ok, ws_ok, .bfloat16, 64, 4, s)) |y_bad| {
        _ = mlx.mlx_array_free(y_bad);
        ok = false;
    } else |err| {
        ok = ok and (err == error.TurboNaxBadShape);
    }
    return ok;
}

fn checkW8a16HwSingleCase(
    m_cnt: usize,
    n_cnt: usize,
    k_cnt: usize,
    out_dt: mlx.mlx_dtype,
    bn: c_int,
    ks: c_int,
    seed: u64,
    s: mlx.mlx_stream,
) !bool {
    const a = std.heap.c_allocator;
    const f = bf64.Format.hint8Row(k_cnt) orelse return error.InvalidHint8K;
    const x_vals = try a.alloc(f32, m_cnt * k_cnt);
    defer a.free(x_vals);
    const w_orig = try a.alloc(f32, n_cnt * k_cnt);
    defer a.free(w_orig);
    fillNormalBf16F32(x_vals, seed, true);
    fillNormalBf16F32(w_orig, seed + 1, false);

    var wq = try bf64.quantize(a, f, .w, w_orig, n_cnt, k_cnt, true);
    defer wq.deinit(a);
    var rv = try computeF64Ref(a, f, x_vals, m_cnt, &wq);
    defer rv.deinit(a);

    const x_f32 = mlx.mlx_array_new_data(x_vals.ptr, &[_]c_int{ @intCast(m_cnt), @intCast(k_cnt) }, 2, .float32);
    defer _ = mlx.mlx_array_free(x_f32);
    var x_bf16 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(x_bf16);
    try mlx.check(mlx.mlx_astype(&x_bf16, x_f32, .bfloat16, s));

    const x_rot = try gv.rotateHint8(x_bf16, @intCast(f.h), .bfloat16, s);
    defer _ = mlx.mlx_array_free(x_rot);
    const w_arr = arrays.array(.i8, std.mem.sliceAsBytes(wq.q), n_cnt, k_cnt);
    defer _ = mlx.mlx_array_free(w_arr);
    const ws_arr = mlx.mlx_array_new_data(wq.s.ptr, &[_]c_int{@intCast(n_cnt)}, 1, .float32);
    defer _ = mlx.mlx_array_free(ws_arr);

    const y_nax = try dec.gemvHint8W8a16HwPreRotated(x_rot, w_arr, ws_arr, out_dt, bn, ks, s);
    defer _ = mlx.mlx_array_free(y_nax);
    try mlx.check(mlx.mlx_array_eval(y_nax));

    const y_ref = try gv.gemvHint8PreRotated(x_rot, w_arr, ws_arr, out_dt, s);
    defer _ = mlx.mlx_array_free(y_ref);
    try mlx.check(mlx.mlx_array_eval(y_ref));

    const y_nax_v = try a.alloc(f64, rv.ref.len);
    defer a.free(y_nax_v);
    const y_ref_v = try a.alloc(f64, rv.ref.len);
    defer a.free(y_ref_v);
    for (0..rv.ref.len) |idx| {
        y_nax_v[idx] = arrays.outAt(y_nax, out_dt, idx);
        y_ref_v[idx] = arrays.outAt(y_ref, out_dt, idx);
    }
    const agree_l2 = relL2(y_nax_v, y_ref_v);
    const agree_lim: f64 = if (out_dt == .float32) 1e-4 else 5e-3;
    const rel_l2 = relL2(y_nax_v, rv.ref);
    const pass = rel_l2 <= 5e-3 and agree_l2 <= agree_lim;
    if (!pass) {
        std.debug.print("gpu-nax w8a16_hw {d}x{d}x{d} bn={d} ks={d} out={d}: rel_l2={e:.3} agree_l2={e:.3} -> FAIL\n", .{
            m_cnt, n_cnt, k_cnt, bn, ks, @backingInt(out_dt), rel_l2, agree_l2,
        });
    }
    return pass;
}

fn checkW8a16HwPlants(s: mlx.mlx_stream) !bool {
    const a = std.heap.c_allocator;
    const m_cnt: usize = 4;
    const n_cnt: usize = 64;
    const k_cnt: usize = 2304;
    const f = bf64.Format.hint8Row(k_cnt).?;
    const x_vals = try a.alloc(f32, m_cnt * k_cnt);
    defer a.free(x_vals);
    const w_orig = try a.alloc(f32, n_cnt * k_cnt);
    defer a.free(w_orig);
    fillNormalBf16F32(x_vals, 0xE100, true);
    fillNormalBf16F32(w_orig, 0xE200, false);

    var wq = try bf64.quantize(a, f, .w, w_orig, n_cnt, k_cnt, true);
    defer wq.deinit(a);
    var rv = try computeF64Ref(a, f, x_vals, m_cnt, &wq);
    defer rv.deinit(a);

    // Plant: x rows shifted by 1.
    const x_shift = try a.alloc(f32, m_cnt * k_cnt);
    defer a.free(x_shift);
    @memcpy(x_shift[0 .. (m_cnt - 1) * k_cnt], x_vals[k_cnt..]);
    @memcpy(x_shift[(m_cnt - 1) * k_cnt ..], x_vals[0..k_cnt]);
    const xs_f32 = mlx.mlx_array_new_data(x_shift.ptr, &[_]c_int{ @intCast(m_cnt), @intCast(k_cnt) }, 2, .float32);
    defer _ = mlx.mlx_array_free(xs_f32);
    var xs_bf = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(xs_bf);
    try mlx.check(mlx.mlx_astype(&xs_bf, xs_f32, .bfloat16, s));
    const xs_rot = try gv.rotateHint8(xs_bf, @intCast(f.h), .bfloat16, s);
    defer _ = mlx.mlx_array_free(xs_rot);

    const w_arr = arrays.array(.i8, std.mem.sliceAsBytes(wq.q), n_cnt, k_cnt);
    defer _ = mlx.mlx_array_free(w_arr);
    const ws_arr = mlx.mlx_array_new_data(wq.s.ptr, &[_]c_int{@intCast(n_cnt)}, 1, .float32);
    defer _ = mlx.mlx_array_free(ws_arr);

    const y_p1 = try dec.gemvHint8W8a16HwPreRotated(xs_rot, w_arr, ws_arr, .float32, 64, 2, s);
    defer _ = mlx.mlx_array_free(y_p1);
    try mlx.check(mlx.mlx_array_eval(y_p1));
    const got = try a.alloc(f64, rv.ref.len);
    defer a.free(got);
    for (got, 0..) |*g, idx| g.* = arrays.outAt(y_p1, .float32, idx);
    return relL2(got, rv.ref) > 0.5;
}

pub fn gemvHint8W8a16HwCorrectness() !void {
    if (!sdk.mlx_device.naxAvailable()) return error.SkipZigTest;
    mlx.mlx_set_error_handler(errHandler, null, null);
    const s = mlx.mlx_default_gpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);

    var ok = try checkW8a16HwRefusals(s);
    const cfgs = [_]struct { bn: c_int, ks: c_int }{
        .{ .bn = 64, .ks = 2 },
        .{ .bn = 32, .ks = 4 },
    };
    for (cfgs) |cfg| {
        for ([_]usize{ 1, 8, 9, 16 }) |m_cnt| {
            for ([_]usize{ 32, 100, 1024 }) |n_cnt| {
                for ([_]usize{ 64, 1152, 2304 }) |k_cnt| {
                    if (m_cnt == 9 and n_cnt == 1024 and k_cnt == 1152) continue;
                    for ([_]mlx.mlx_dtype{ .bfloat16, .float16, .float32 }) |out_dt| {
                        if (out_dt == .float16 and n_cnt == 1024) continue;
                        ok = (try checkW8a16HwSingleCase(m_cnt, n_cnt, k_cnt, out_dt, cfg.bn, cfg.ks, 0x8100 + m_cnt * 13 + n_cnt + k_cnt, s)) and ok;
                    }
                }
            }
        }
        // Edge N=1 (cb=1 OOB when bn=64).
        ok = (try checkW8a16HwSingleCase(4, 1, 128, .float32, cfg.bn, cfg.ks, 0x8201, s)) and ok;
    }
    ok = (try checkW8a16HwPlants(s)) and ok;
    std.debug.print("gpu-nax hint8_w8a16_hw: bn64/ks2 + bn32/ks4, M=1..16, refusals + plants -> {s}\n", .{if (ok) "ok" else "FAIL"});
    try std.testing.expect(ok);
}

// ── gemmI8NarrowFused ──

/// Host oracle for `gemmI8NarrowFused` (`NARROW_OP == 3`):
/// `x` is rotated and quantized per 256-block (`xq_blk`), `w` is RF quantized (`wq_rf` with `ws [N]`),
/// accumulated over `nsg_cnt` contiguous 256-block slices in f32, then multiplied by `ws[col_i]` once.
fn foldNarrowFusedOracle(xq_blk: *const bf64.Quant, row_i: usize, wq_rf: *const bf64.Quant, col_i: usize, nsg_cnt: usize) f32 {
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
            m_cnt, n_cnt, k_cnt, @backingInt(in_dt), @backingInt(out_dt), bit_bad, rel_l2,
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
    mlx.mlx_set_error_handler(errHandler, null, null);
    const s = mlx.mlx_default_gpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);

    var ok = true;
    for ([_]usize{ 1, 7, 8, 9, 16 }) |m_cnt| {
        for ([_]usize{ 64, 1024 }) |n_cnt| {
            for ([_]usize{ 256, 2304, 3072 }) |k_cnt| {
                for ([_]mlx.mlx_dtype{ .bfloat16, .float32 }) |in_dt| {
                    for ([_]mlx.mlx_dtype{ .bfloat16, .float32 }) |out_dt| {
                        ok = (try checkNarrowFusedGpuCase(m_cnt, n_cnt, k_cnt, in_dt, out_dt, 0xC000 + m_cnt * 64 + n_cnt + k_cnt + @as(usize, @intCast(@backingInt(in_dt))), s)) and ok;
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
