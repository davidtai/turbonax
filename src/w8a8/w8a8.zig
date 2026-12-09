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

/// The tensor ops' header (Metal Performance Primitives) and the held-element rule (src/mpp.metal).
pub const HEADER = @embedFile("../mpp.metal");

/// A BM x BN output tile per threadgroup (four simdgroups share one tensor op),
/// K stepped by 64, tiles row-major. The epilogue follows (`EPI_*`).
pub const GEMM_BODY = @embedFile("w8a8_gemm_body.metal");

/// Full tiles store through the destination tensor; an edge tile stores
/// element by element, since the tensor store does not clip.
pub const EPI_PLAIN = @embedFile("w8a8_epi_plain.metal");

/// The reference HINT8 row quantizer (`I8-H256-RF`): the functions every int8-row kernel of a consumer includes
/// (`rq.metal`). `quantizeI8` and `quantizeActSmallM` give the same bits (`suite.rqReferenceCorrectness`).
pub const RQ_HEADER = @embedFile("rq.metal");

/// `silu(gate) * up` on a weight whose rows interleave (gate j, up j): a thread
/// holds runs of four consecutive columns of one row, i.e. two whole pairs.
pub const EPI_SWIGLU = @embedFile("w8a8_epi_swiglu.metal");

var g_gemm_mu: std.c.pthread_mutex_t = .{};
var gemm_kernel: ?mlx.mlx_fast_metal_kernel = null;
var swiglu_kernel: ?mlx.mlx_fast_metal_kernel = null;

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

fn validateDenseInputs(xq: mlx.mlx_array, xs: mlx.mlx_array, wq: mlx.mlx_array, ws: mlx.mlx_array) error{TurboNaxBadShape}!struct { m: c_int, n: c_int, k: c_int } {
    const xsh = mlx.getShape(xq);
    const wsh = mlx.getShape(wq);
    if (xsh.len != 2 or wsh.len != 2) return error.TurboNaxBadShape;
    const m = xsh[0];
    const k = xsh[1];
    const n = wsh[0];
    if (m < 1 or n < 1 or k < 1 or k != wsh[1]) return error.TurboNaxBadShape;
    const xssh = mlx.getShape(xs);
    const wssh = mlx.getShape(ws);
    if (xssh.len != 1 or xssh[0] != m or wssh.len != 1 or wssh[0] != n) return error.TurboNaxBadShape;
    if (mlx.mlx_array_dtype(xq) != .int8 or mlx.mlx_array_dtype(wq) != .int8) return error.TurboNaxBadShape;
    if (mlx.mlx_array_dtype(xs) != .float32 or mlx.mlx_array_dtype(ws) != .float32) return error.TurboNaxBadShape;
    return .{ .m = m, .n = n, .k = k };
}

fn makeGemmConfig(m: c_int, n: c_int, dt: mlx.mlx_dtype, swiglu: bool) !mlx.mlx_fast_metal_kernel_config {
    const out_n = if (swiglu) @divExact(n, 2) else n;
    const bm: c_int = tileRows(m);
    const bn: c_int = @divExact(8192, bm);
    const gx: i64 = @as(i64, @divTrunc(@as(i64, n) + bn - 1, bn)) * 128;
    const gy: i64 = @divTrunc(@as(i64, m) + bm - 1, bm);
    if (gx > std.math.maxInt(c_int) or gy > std.math.maxInt(c_int)) return error.TurboNaxBadShape;
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    errdefer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ m, out_n }, 2, dt));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, @intCast(gx), @intCast(gy), 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, 128, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", dt));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "BM", bm));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "BN", bn));
    return cfg;
}

/// `xq @ wq^T` in `dt`: [M, N], or [M, N / 2] `silu(gate) * up` when `swiglu` (`wq`'s rows interleaved gate/up).
/// `xq` int8 [M, K], `xs` f32 [M], `wq` int8 [N, K], `ws` f32 [N]. The caller frees the result.
pub fn gemm(xq: mlx.mlx_array, xs: mlx.mlx_array, wq: mlx.mlx_array, ws: mlx.mlx_array, dt: mlx.mlx_dtype, swiglu: bool, s: mlx.mlx_stream) !mlx.mlx_array {
    const d = try validateDenseInputs(xq, xs, wq, ws);
    if (swiglu and @rem(d.n, 2) != 0) return error.TurboNaxBadShape;
    var kern: mlx.mlx_fast_metal_kernel = undefined;
    {
        _ = std.c.pthread_mutex_lock(&g_gemm_mu);
        defer _ = std.c.pthread_mutex_unlock(&g_gemm_mu);
        const kp = if (swiglu) &swiglu_kernel else &gemm_kernel;
        if (kp.* == null) kp.* = if (swiglu)
            try newKernel("msv_w8a8_swiglu", &.{ "xq", "wq", "xs", "ws" }, &.{"y"}, GEMM_BODY ++ EPI_SWIGLU, HEADER)
        else
            try newKernel("msv_w8a8_gemm", &.{ "xq", "wq", "xs", "ws" }, &.{"y"}, GEMM_BODY ++ EPI_PLAIN, HEADER);
        kern = kp.*.?;
    }
    const cfg = try makeGemmConfig(d.m, d.n, dt, swiglu);
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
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
