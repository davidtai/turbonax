//! The verify GEMM's NAX m16 tile (mlx-serve's `verify_qmm` NAX lane): y [BMT, N] = x16 [BMT, K] . dequant(w)^T over an
//! affine bank (2/3/4/8 bits, groups of 32/64/128), the activations row-padded by the caller to the tile height. The
//! body is MTPLX's `_build_kernel_m16_nax_ktmpl` verbatim (nax_verify.py, Apache-2.0; single-brace form of their
//! f-string): threadgroup = 256 threads = 8 simdgroups, each owning a K/8 chunk and staging a dequantized 16 x 32 B tile
//! in threadgroup memory; matmul2d (16 x 32 x 16 multiply_accumulate, one simdgroup) into an fp32 accumulator; the 8
//! partial tiles reduce across the threadgroup. T, BITS, GS, KCONST and BMT are template arguments. Moved from mlx-serve's
//! `sdk/blocks/linear/verify_qmm_nax.zig` unchanged; the lane's policy (the probe, the tiles, padding the rows) stays
//! there.
//!
//! Imports from the consumer's `sdk`: `mlx`.

const sdk = @import("sdk");
const mlx = sdk.mlx;

pub const HEADER: [:0]const u8 = @embedFile("vqmm_nax_header.metal");
pub const SOURCE: [:0]const u8 = @embedFile("vqmm_nax.metal");

var kernel: ?mlx.mlx_fast_metal_kernel = null;

fn getKernel() !mlx.mlx_fast_metal_kernel {
    if (kernel) |k| return k;
    const input_names = [_][*:0]const u8{ "x", "w_q", "scales", "biases", "N_size" };
    const output_names = [_][*:0]const u8{"y"};
    const in_vec = mlx.mlx_vector_string_new_data(&input_names, input_names.len);
    defer _ = mlx.mlx_vector_string_free(in_vec);
    const out_vec = mlx.mlx_vector_string_new_data(&output_names, output_names.len);
    defer _ = mlx.mlx_vector_string_free(out_vec);
    const k = mlx.mlx_fast_metal_kernel_new("mlxserve_vqmm_nax_m16", in_vec, out_vec, SOURCE, HEADER, true, false);
    if (k.ctx == null) return error.MetalKernelCompileFailed;
    kernel = k;
    return k;
}

/// One m16 launch: y [tile, N] in `xd` for the row-padded `x16` [tile, K]; `n_arr` the scalar N (an int32 array) the
/// kernel reads. Grid (256, N / 32). The caller frees y.
pub fn launch(s: mlx.mlx_stream, x16: mlx.mlx_array, w: mlx.mlx_array, sc: mlx.mlx_array, bi: mlx.mlx_array, n_arr: mlx.mlx_array, bits: u32, group_size: u32, tile: c_int, K: c_int, N: c_int, xd: mlx.mlx_dtype) !mlx.mlx_array {
    const config = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(config);
    const y_shape = [_]c_int{ tile, N };
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(config, &y_shape, 2, xd));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(config, 256, @divExact(N, 32), 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(config, 256, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(config, "T", xd));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(config, "BITS", @intCast(bits)));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(config, "GS", @intCast(group_size)));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(config, "KCONST", K));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(config, "BMT", tile));
    const inputs_arr = [_]mlx.mlx_array{ x16, w, sc, bi, n_arr };
    const inputs_vec = mlx.mlx_vector_array_new_data(&inputs_arr, inputs_arr.len);
    defer _ = mlx.mlx_vector_array_free(inputs_vec);
    var outputs_vec = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(outputs_vec);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&outputs_vec, try getKernel(), inputs_vec, config, s));
    if (mlx.mlx_vector_array_size(outputs_vec) != 1) return error.MetalKernelBadOutputCount;
    var y = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(y);
    try mlx.check(mlx.mlx_vector_array_get(&y, outputs_vec, 0));
    return y;
}
