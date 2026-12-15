//! The SwiGLU references of the gathers' tests (gather.zig `suite`), copied from mlx-serve's served activations so the
//! tests need no test hook from the consumer's `sdk`:
//! - `clampedSwiGLU`: GLM-5-Next's `silu(min(gate, limit)) * clip(up, ±limit)` as MLX's op chain, in the gate's dtype
//!   (mlx-serve `sdk/blocks/mlp/activations.zig`);
//! - `fusedSwiGLU`: `silu(gate) * up` in one dispatch, its sigmoid read from `nax_host.sigmoidTable` by the gate's bit
//!   pattern (mlx-serve `sdk/blocks/mlp/fused_activations.zig`, its bf16 arm, `swiglu_ref.metal` = its `swiglu.metal`).
const std = @import("std");
const sdk = @import("sdk");
const mlx = sdk.mlx;

fn scalarOf(val: f32, dt: mlx.mlx_dtype, s: mlx.mlx_stream) !mlx.mlx_array {
    const raw = mlx.mlx_array_new_float(val);
    defer _ = mlx.mlx_array_free(raw);
    var out = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_astype(&out, raw, dt, s));
    return out;
}

pub fn clampedSwiGLU(s: mlx.mlx_stream, gate: mlx.mlx_array, up: mlx.mlx_array, limit: f32) !mlx.mlx_array {
    const dt = mlx.mlx_array_dtype(gate);
    const hi = try scalarOf(limit, dt, s);
    defer _ = mlx.mlx_array_free(hi);
    const lo = try scalarOf(-limit, dt, s);
    defer _ = mlx.mlx_array_free(lo);
    var g = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(g);
    try mlx.check(mlx.mlx_minimum(&g, gate, hi, s));
    var u = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(u);
    try mlx.check(mlx.mlx_clip(&u, up, lo, hi, s));
    var sig = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(sig);
    try mlx.check(mlx.mlx_sigmoid(&sig, g, s));
    var act = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(act);
    try mlx.check(mlx.mlx_multiply(&act, g, sig, s));
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_multiply(&out, act, u, s));
    return out;
}

var swiglu_kernel: ?mlx.mlx_fast_metal_kernel = null;

/// Null when the served kernel declines: off the GPU, another dtype than bf16, or unequal shapes.
pub fn fusedSwiGLU(s: mlx.mlx_stream, gate: mlx.mlx_array, up: mlx.mlx_array) !?mlx.mlx_array {
    if (!mlx.streamIsGpu(s)) return null;
    if (mlx.mlx_array_dtype(gate) != .bfloat16 or mlx.mlx_array_dtype(up) != .bfloat16) return null;
    const gsh = mlx.getShape(gate);
    const ush = mlx.getShape(up);
    if (gsh.len != ush.len or gsh.len == 0 or gsh.len > 5) return null;
    var n: i64 = 1;
    for (gsh, ush) |a, b| {
        if (a != b) return null;
        n *= a;
    }
    if (n <= 0 or n > std.math.maxInt(c_int)) return null;
    const ni: c_int = @intCast(n);
    const tg: c_int = @min(@as(c_int, 256), @max(@as(c_int, 32), @divTrunc(ni + 31, 32) * 32));
    if (swiglu_kernel == null) {
        const in_names = [_][*:0]const u8{ "gate", "up", "sigtab", "N_size" };
        const out_names = [_][*:0]const u8{"y"};
        const in_vec = mlx.mlx_vector_string_new_data(&in_names, in_names.len);
        defer _ = mlx.mlx_vector_string_free(in_vec);
        const out_vec = mlx.mlx_vector_string_new_data(&out_names, out_names.len);
        defer _ = mlx.mlx_vector_string_free(out_vec);
        const k = mlx.mlx_fast_metal_kernel_new("tnx_swiglu_ref", in_vec, out_vec, @embedFile("swiglu_ref.metal"), "", true, false);
        if (k.ctx == null) return error.MetalKernelCompileFailed;
        swiglu_kernel = k;
    }
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, gsh.ptr, gsh.len, .bfloat16));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, @divTrunc(ni + tg - 1, tg) * tg, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, tg, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", .bfloat16));
    const n_arr = mlx.mlx_array_new_int(ni);
    defer _ = mlx.mlx_array_free(n_arr);
    const ins = [_]mlx.mlx_array{ gate, up, try sdk.nax_host.sigmoidTable(s), n_arr };
    const in_vec = mlx.mlx_vector_array_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_array_free(in_vec);
    var outs = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(outs);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&outs, swiglu_kernel.?, in_vec, cfg, s));
    if (mlx.mlx_vector_array_size(outs) != 1) return error.MetalKernelBadOutputCount;
    var y = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(y);
    try mlx.check(mlx.mlx_vector_array_get(&y, outs, 0));
    return y;
}
