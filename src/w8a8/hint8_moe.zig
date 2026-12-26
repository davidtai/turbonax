//! TurboNAX HINT8 3D MoE kernels (`I8-H256-B256F`):
//!   - `coopGemmB256`: cooperative BM=64 BN=128 NAX grouped GEMM for sorted prefill tiles
//!   - `moeGemvB256`: coalesced uint4 gather-GEMV over pre-rotated f32 X_ROT for decode/small M

const std = @import("std");
const sdk = @import("sdk");
const mlx = sdk.mlx;
const f5a_refusal = @import("f5a_refusal.zig");

fn toRefusalDt(dt: mlx.mlx_dtype) f5a_refusal.DType {
    return switch (dt) {
        .bfloat16 => .bfloat16,
        .float16 => .float16,
        .float32 => .float32,
        .int8 => .int8,
        .uint8 => .uint8,
        .int32 => .int32,
        .uint32 => .uint32,
        else => .other,
    };
}

const MOE_SRC = @embedFile("hint8_moe.metal");
const MPP_HEADER = @embedFile("mpp_metal");

var coop_gemm_kernel: ?mlx.mlx_fast_metal_kernel = null;
var moe_gemv_kernel: ?mlx.mlx_fast_metal_kernel = null;
var no_rmap_dummy: mlx.mlx_array = .{ .ctx = null };

pub fn dummyRmap() mlx.mlx_array {
    if (no_rmap_dummy.ctx == null) {
        const vals = [_]u32{ 0, 0, 0, 0, 0, 0, 0, 0 };
        no_rmap_dummy = mlx.mlx_array_new_data(&vals, &[_]c_int{8}, 1, .uint32);
    }
    return no_rmap_dummy;
}

fn getCoopGemmKernel() !mlx.mlx_fast_metal_kernel {
    if (coop_gemm_kernel) |k| return k;
    const ins = [_][*:0]const u8{ "XQ", "W", "XS", "WS", "TILES", "TCOUNT", "RMAP" };
    const outs = [_][*:0]const u8{"Y"};
    const in_vec = mlx.mlx_vector_string_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_string_free(in_vec);
    const out_vec = mlx.mlx_vector_string_new_data(&outs, outs.len);
    defer _ = mlx.mlx_vector_string_free(out_vec);
    const header = "#define KERNEL_MODE 3\n" ++ MPP_HEADER;
    const k = mlx.mlx_fast_metal_kernel_new("hint8_moe_coop_b256_gemm", in_vec, out_vec, MOE_SRC, header, true, false);
    if (k.ctx == null) return error.MetalKernelCompileFailed;
    coop_gemm_kernel = k;
    return k;
}

fn getMoeGemvKernel() !mlx.mlx_fast_metal_kernel {
    if (moe_gemv_kernel) |k| return k;
    const ins = [_][*:0]const u8{ "X_ROT", "W", "WS", "INDS" };
    const outs = [_][*:0]const u8{"Y"};
    const in_vec = mlx.mlx_vector_string_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_string_free(in_vec);
    const out_vec = mlx.mlx_vector_string_new_data(&outs, outs.len);
    defer _ = mlx.mlx_vector_string_free(out_vec);
    const k = mlx.mlx_fast_metal_kernel_new("hint8_moe_gemv", in_vec, out_vec, MOE_SRC, "#define KERNEL_MODE 4\n", true, false);
    if (k.ctx == null) return error.MetalKernelCompileFailed;
    moe_gemv_kernel = k;
    return k;
}

/// Sorted grouped NAX GEMM for `I8-H256-B256F` 3D experts (`WS [E, N, K/256]`).
pub fn coopGemmB256(
    xq: mlx.mlx_array,
    w: mlx.mlx_array,
    xs: mlx.mlx_array,
    ws: mlx.mlx_array,
    tiles: mlx.mlx_array,
    tcount: mlx.mlx_array,
    rmap: mlx.mlx_array,
    total_pairs: c_int,
    max_tiles: c_int,
    n: c_int,
    k: c_int,
    is_mapped: bool,
    out_dt: mlx.mlx_dtype,
    s: mlx.mlx_stream,
) !mlx.mlx_array {
    if (f5a_refusal.refusalMoeCoopB256(total_pairs, max_tiles, n, k, 256, toRefusalDt(out_dt)) != null) return error.TurboNaxBadShape;
    const kern = try getCoopGemmKernel();
    const kcfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(kcfg);

    const osh = [_]c_int{ total_pairs, n };
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(kcfg, &osh, 2, out_dt));
    const n_blocks = @divExact(n, 128);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(kcfg, n_blocks * 256, max_tiles, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(kcfg, 256, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(kcfg, "T", out_dt));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(kcfg, "K", k));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(kcfg, "N", n));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(kcfg, "FG", 256));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(kcfg, "MAP", @intFromBool(is_mapped)));

    const rmap_use = if (is_mapped) rmap else dummyRmap();
    const ins = [_]mlx.mlx_array{ xq, w, xs, ws, tiles, tcount, rmap_use };
    const in_vec = mlx.mlx_vector_array_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_array_free(in_vec);
    var out_vec = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(out_vec);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&out_vec, kern, in_vec, kcfg, s));
    var y = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(y);
    try mlx.check(mlx.mlx_vector_array_get(&y, out_vec, 0));
    return y;
}

/// Gather-GEMV over pre-rotated f32 activations (`X_ROT`) for `I8-H256-B256F` 3D experts (`WS [E, N, K/256]`).
pub fn moeGemvB256(
    x_rot_f32: mlx.mlx_array,
    w: mlx.mlx_array,
    ws: mlx.mlx_array,
    inds: mlx.mlx_array,
    total_pairs: c_int,
    n: c_int,
    k: c_int,
    topk: c_int,
    is_stage1: bool,
    out_dt: mlx.mlx_dtype,
    s: mlx.mlx_stream,
) !mlx.mlx_array {
    if (f5a_refusal.refusalMoeGemvB256(total_pairs, n, k, topk, is_stage1, toRefusalDt(out_dt)) != null) return error.TurboNaxBadShape;
    const kern = try getMoeGemvKernel();
    const kcfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(kcfg);

    const osh = [_]c_int{ total_pairs, n };
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(kcfg, &osh, 2, out_dt));
    const n_blocks = @divExact(n, 8);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(kcfg, n_blocks * 256, total_pairs, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(kcfg, 256, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(kcfg, "T", out_dt));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(kcfg, "K", k));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(kcfg, "N", n));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(kcfg, "K_TOP", topk));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(kcfg, "IS_STAGE1", @intFromBool(is_stage1)));

    const ins = [_]mlx.mlx_array{ x_rot_f32, w, ws, inds };
    const in_vec = mlx.mlx_vector_array_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_array_free(in_vec);
    var out_vec = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(out_vec);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&out_vec, kern, in_vec, kcfg, s));
    var y = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(y);
    try mlx.check(mlx.mlx_vector_array_get(&y, out_vec, 0));
    return y;
}
