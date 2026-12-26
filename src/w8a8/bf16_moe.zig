//! Fused BF16 3D MoE decode GEMV kernels (`M = 1..4`):
//!   - `moeGemvBf16Stage1Swiglu`: Stage-1 gather-GEMV + SwiGLU `[M, K] x [E, 2*INTER, K] -> [total_pairs, INTER]` bf16
//!   - `moeGemvBf16Stage2Wsum`: Stage-2 gather-GEMV across `topk` + weighted sum `[total_pairs, INTER] x [E, K_OUT, INTER] -> [M, K_OUT]` bf16

const std = @import("std");
const sdk = @import("sdk");
const mlx = sdk.mlx;
const refusal = @import("bf16_moe_refusal.zig");

fn toRefusalDType(dt: mlx.mlx_dtype) refusal.DType {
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

fn toRefusalDesc(a: mlx.mlx_array, buf: *[8]i32) refusal.ArrayDesc {
    if (a.ctx == null) return .{ .shape = &.{}, .dtype = .other };
    const sh = mlx.getShape(a);
    if (sh.len > buf.len) return .{ .shape = &.{}, .dtype = toRefusalDType(mlx.mlx_array_dtype(a)) };
    for (sh, 0..) |d, i| buf[i] = @intCast(d);
    return .{ .shape = buf[0..sh.len], .dtype = toRefusalDType(mlx.mlx_array_dtype(a)) };
}

fn optRefusalDesc(opt: ?mlx.mlx_array, buf: *[8]i32) ?refusal.ArrayDesc {
    const a = opt orelse return null;
    return toRefusalDesc(a, buf);
}

pub const SOURCE = @embedFile("bf16_moe.metal");

var g_mu: std.c.pthread_mutex_t = std.c.PTHREAD_MUTEX_INITIALIZER;
const Stage1CfgKey = struct { total_pairs: c_int, inter: c_int, k: c_int, topk: c_int, ind_dt: mlx.mlx_dtype };
const Stage2CfgKey = struct { m_rows: c_int, k_out: c_int, inter: c_int, topk: c_int, with_shared: bool, ind_dt: mlx.mlx_dtype, sc_dt: mlx.mlx_dtype };
var g_s1_cfgs: std.AutoHashMapUnmanaged(Stage1CfgKey, mlx.mlx_fast_metal_kernel_config) = .{};
var g_s2_cfgs: std.AutoHashMapUnmanaged(Stage2CfgKey, mlx.mlx_fast_metal_kernel_config) = .{};
var g_s1_kern: ?mlx.mlx_fast_metal_kernel = null;
var g_s2_kern: ?mlx.mlx_fast_metal_kernel = null;
var g_s2_shared_kern: ?mlx.mlx_fast_metal_kernel = null;

fn buildKernel(
    kname: [*:0]const u8,
    ins: []const [*:0]const u8,
    outs: []const [*:0]const u8,
    hdr: [*:0]const u8,
) !mlx.mlx_fast_metal_kernel {
    const iv = mlx.mlx_vector_string_new_data(ins.ptr, ins.len);
    defer _ = mlx.mlx_vector_string_free(iv);
    const ov = mlx.mlx_vector_string_new_data(outs.ptr, outs.len);
    defer _ = mlx.mlx_vector_string_free(ov);
    const kern = mlx.mlx_fast_metal_kernel_new(kname, iv, ov, SOURCE, hdr, true, false);
    if (kern.ctx == null) return error.MetalKernelCompileFailed;
    return kern;
}

fn getStage1Kernel() !mlx.mlx_fast_metal_kernel {
    _ = std.c.pthread_mutex_lock(&g_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_mu);
    if (g_s1_kern) |k| return k;
    const k = try buildKernel("tnx_bf16_moe_s1_swiglu", &.{ "X", "W", "INDS" }, &.{"ACT"}, "#define BF16_MOE_MODE 1\n");
    g_s1_kern = k;
    return k;
}

fn getStage2Kernel(with_shared: bool) !mlx.mlx_fast_metal_kernel {
    _ = std.c.pthread_mutex_lock(&g_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_mu);
    if (with_shared) {
        if (g_s2_shared_kern) |k| return k;
        const k = try buildKernel("tnx_bf16_moe_s2_wsum_shared", &.{ "ACT", "W_DN", "INDS", "SCORES", "SHARED", "GATE" }, &.{"OUT"}, "#define BF16_MOE_MODE 2\n#define WITH_SHARED 1\n");
        g_s2_shared_kern = k;
        return k;
    }
    if (g_s2_kern) |k| return k;
    const k = try buildKernel("tnx_bf16_moe_s2_wsum", &.{ "ACT", "W_DN", "INDS", "SCORES" }, &.{"OUT"}, "#define BF16_MOE_MODE 2\n#define WITH_SHARED 0\n");
    g_s2_kern = k;
    return k;
}

/// Fused Stage-1 BF16 MoE gather-GEMV + SwiGLU:
/// `x [M, K] bf16`, `w [E, 2*inter, K] bf16`, `inds [total_pairs]` -> `act [total_pairs, inter] bf16`.
pub fn moeGemvBf16Stage1Swiglu(
    x: mlx.mlx_array,
    w: mlx.mlx_array,
    inds: mlx.mlx_array,
    total_pairs: c_int,
    inter: c_int,
    k: c_int,
    topk: c_int,
    s: mlx.mlx_stream,
) !mlx.mlx_array {
    var xb: [8]i32 = undefined;
    var wb: [8]i32 = undefined;
    var ib: [8]i32 = undefined;
    if (refusal.refusalS1(
        toRefusalDesc(x, &xb),
        toRefusalDesc(w, &wb),
        toRefusalDesc(inds, &ib),
        total_pairs,
        inter,
        k,
        topk,
    ) != null) return error.TurboNaxBadShape;
    const ind_dt = mlx.mlx_array_dtype(inds);

    const kern = try getStage1Kernel();
    const key = Stage1CfgKey{ .total_pairs = total_pairs, .inter = inter, .k = k, .topk = topk, .ind_dt = ind_dt };
    _ = std.c.pthread_mutex_lock(&g_mu);
    const kcfg = g_s1_cfgs.get(key) orelse blk_cfg: {
        const c = mlx.mlx_fast_metal_kernel_config_new();
        errdefer {
            _ = mlx.mlx_fast_metal_kernel_config_free(c);
            _ = std.c.pthread_mutex_unlock(&g_mu);
        }
        const osh = [_]c_int{ total_pairs, inter };
        const n_blocks = @divTrunc(inter + 7, 8);
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &osh, 2, .bfloat16));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, n_blocks * 256, total_pairs, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, 256, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "IND_T", ind_dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "INTER", inter));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "K", k));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "K_TOP", topk));
        try g_s1_cfgs.put(std.heap.c_allocator, key, c);
        break :blk_cfg c;
    };
    _ = std.c.pthread_mutex_unlock(&g_mu);

    const ins = [_]mlx.mlx_array{ x, w, inds };
    const iv = mlx.mlx_vector_array_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, kern, iv, kcfg, s));

    var act = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(act);
    try mlx.check(mlx.mlx_vector_array_get(&act, ov, 0));
    return act;
}

fn launchBf16Stage2Wsum(
    act: mlx.mlx_array,
    w_dn: mlx.mlx_array,
    inds: mlx.mlx_array,
    scores: mlx.mlx_array,
    shared_opt: ?mlx.mlx_array,
    gate_opt: ?mlx.mlx_array,
    m_rows: c_int,
    k_out: c_int,
    inter: c_int,
    topk: c_int,
    s: mlx.mlx_stream,
) !mlx.mlx_array {
    var ab: [8]i32 = undefined;
    var wb: [8]i32 = undefined;
    var ib: [8]i32 = undefined;
    var sb: [8]i32 = undefined;
    var shb: [8]i32 = undefined;
    var gtb: [8]i32 = undefined;
    if (refusal.refusalS2(
        toRefusalDesc(act, &ab),
        toRefusalDesc(w_dn, &wb),
        toRefusalDesc(inds, &ib),
        toRefusalDesc(scores, &sb),
        optRefusalDesc(shared_opt, &shb),
        optRefusalDesc(gate_opt, &gtb),
        m_rows,
        k_out,
        inter,
        topk,
    ) != null) return error.TurboNaxBadShape;
    const ind_dt = mlx.mlx_array_dtype(inds);
    const sc_dt = mlx.mlx_array_dtype(scores);

    const with_shared = shared_opt != null and gate_opt != null;
    var gate_1d = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(gate_1d);
    if (with_shared) {
        try mlx.check(mlx.mlx_reshape(&gate_1d, gate_opt.?, &[_]c_int{m_rows}, 1, s));
    }

    const total_pairs = m_rows * topk;
    var scores_1d = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(scores_1d);
    if (mlx.mlx_array_ndim(scores) == 1) {
        try mlx.check(mlx.mlx_array_set(&scores_1d, scores));
    } else {
        try mlx.check(mlx.mlx_reshape(&scores_1d, scores, &[_]c_int{total_pairs}, 1, s));
    }

    const kern = try getStage2Kernel(with_shared);
    const key = Stage2CfgKey{ .m_rows = m_rows, .k_out = k_out, .inter = inter, .topk = topk, .with_shared = with_shared, .ind_dt = ind_dt, .sc_dt = sc_dt };
    _ = std.c.pthread_mutex_lock(&g_mu);
    const kcfg = g_s2_cfgs.get(key) orelse blk_cfg: {
        const c = mlx.mlx_fast_metal_kernel_config_new();
        errdefer {
            _ = mlx.mlx_fast_metal_kernel_config_free(c);
            _ = std.c.pthread_mutex_unlock(&g_mu);
        }
        const osh = [_]c_int{ m_rows, k_out };
        const n_blocks = @divTrunc(k_out + 7, 8);
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &osh, 2, .bfloat16));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, n_blocks * 256, m_rows, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, 256, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "IND_T", ind_dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "ST", sc_dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "K_OUT", k_out));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "INTER", inter));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "TOPK", topk));
        try g_s2_cfgs.put(std.heap.c_allocator, key, c);
        break :blk_cfg c;
    };
    _ = std.c.pthread_mutex_unlock(&g_mu);

    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    if (with_shared) {
        const ins = [_]mlx.mlx_array{ act, w_dn, inds, scores_1d, shared_opt.?, gate_1d };
        const iv = mlx.mlx_vector_array_new_data(&ins, ins.len);
        defer _ = mlx.mlx_vector_array_free(iv);
        try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, kern, iv, kcfg, s));
    } else {
        const ins = [_]mlx.mlx_array{ act, w_dn, inds, scores_1d };
        const iv = mlx.mlx_vector_array_new_data(&ins, ins.len);
        defer _ = mlx.mlx_vector_array_free(iv);
        try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, kern, iv, kcfg, s));
    }

    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_vector_array_get(&out, ov, 0));
    return out;
}

/// Fused Stage-2 BF16 MoE gather-GEMV across `topk` experts + weighted sum:
/// `act [total_pairs, inter] bf16`, `w_dn [E, k_out, inter] bf16`, `inds`, `scores` -> `out [m_rows, k_out] bf16`.
pub fn moeGemvBf16Stage2Wsum(
    act: mlx.mlx_array,
    w_dn: mlx.mlx_array,
    inds: mlx.mlx_array,
    scores: mlx.mlx_array,
    m_rows: c_int,
    k_out: c_int,
    inter: c_int,
    topk: c_int,
    s: mlx.mlx_stream,
) !mlx.mlx_array {
    return launchBf16Stage2Wsum(act, w_dn, inds, scores, null, null, m_rows, k_out, inter, topk, s);
}

/// Fused Stage-2 BF16 MoE gather-GEMV across `topk` experts + weighted sum + fused shared-expert sigmoid-gated add.
pub fn moeGemvBf16Stage2WsumShared(
    act: mlx.mlx_array,
    w_dn: mlx.mlx_array,
    inds: mlx.mlx_array,
    scores: mlx.mlx_array,
    shared_down: mlx.mlx_array,
    gate_logit: mlx.mlx_array,
    m_rows: c_int,
    k_out: c_int,
    inter: c_int,
    topk: c_int,
    s: mlx.mlx_stream,
) !mlx.mlx_array {
    return launchBf16Stage2Wsum(act, w_dn, inds, scores, shared_down, gate_logit, m_rows, k_out, inter, topk, s);
}
