//! Fused Qwen4 Per-Layer Embedding (PLE) GPU tail kernels:
//!   - `pleGateNorm` / `pleGateNormJoined`: 3x hcGroupNorm + kq gate + value mul.
//!   - `pleDilatedConvAdd`: concat(prev_state, gvn) + dilated conv1d + SiLU + gv + stream + next conv state.

const std = @import("std");
const sdk = @import("sdk");
const mlx = sdk.mlx;
const host = @import("../host.zig");
const arrays = @import("../arrays.zig");

pub const SOURCE = @embedFile("ple.metal");

var g_ple_mu: std.c.pthread_mutex_t = std.c.PTHREAD_MUTEX_INITIALIZER;

const GateNormCfgKey = struct { batch: c_int, seq_len: c_int, hc: c_int, hidden: c_int, eps_bits: u32, has_joined: bool };
const GateNormV2CfgKey = struct { batch: c_int, seq_len: c_int, hc: c_int, hidden: c_int, eps_bits: u32, has_write: bool };
const ConvAddCfgKey = struct { batch: c_int, seq_len: c_int, c_tot: c_int, state_len: c_int, k_size: c_int, dilation: c_int, has_prev: bool };
const ConvAddV2CfgKey = struct { batch: c_int, seq_len: c_int, c_tot: c_int, state_len: c_int, k_size: c_int, dilation: c_int, has_prev: bool };

var g_gate_norm_cfgs: std.AutoHashMapUnmanaged(GateNormCfgKey, mlx.mlx_fast_metal_kernel_config) = .{};
var g_gate_norm_v2_cfgs: std.AutoHashMapUnmanaged(GateNormV2CfgKey, mlx.mlx_fast_metal_kernel_config) = .{};
var g_conv_add_cfgs: std.AutoHashMapUnmanaged(ConvAddCfgKey, mlx.mlx_fast_metal_kernel_config) = .{};
var g_conv_add_v2_cfgs: std.AutoHashMapUnmanaged(ConvAddV2CfgKey, mlx.mlx_fast_metal_kernel_config) = .{};

var gate_norm_sep_kernel: ?mlx.mlx_fast_metal_kernel = null;
var gate_norm_joined_kernel: ?mlx.mlx_fast_metal_kernel = null;
var gate_norm_v2_kernel: [2]?mlx.mlx_fast_metal_kernel = .{ null, null };
var conv_add_kernel: [2]?mlx.mlx_fast_metal_kernel = .{ null, null };
var conv_add_v2_kernel: [2]?mlx.mlx_fast_metal_kernel = .{ null, null };

fn buildKernel(
    kname: [*:0]const u8,
    ins: []const [*:0]const u8,
    outs: []const [*:0]const u8,
    hdr: [:0]const u8,
) !mlx.mlx_fast_metal_kernel {
    const iv = mlx.mlx_vector_string_new_data(ins.ptr, ins.len);
    defer _ = mlx.mlx_vector_string_free(iv);
    const ov = mlx.mlx_vector_string_new_data(outs.ptr, outs.len);
    defer _ = mlx.mlx_vector_string_free(ov);
    const kern = mlx.mlx_fast_metal_kernel_new(kname, iv, ov, SOURCE, hdr.ptr, true, false);
    if (kern.ctx == null) return error.MetalKernelCompileFailed;
    return kern;
}

fn getGateNormKernel(has_joined: bool) !mlx.mlx_fast_metal_kernel {
    _ = std.c.pthread_mutex_lock(&g_ple_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_ple_mu);
    if (has_joined) {
        if (gate_norm_joined_kernel) |k| return k;
        const k = try buildKernel(
            "tnx_ple_gate_norm_joined",
            &.{ "j_out", "stream_in", "norm_key", "norm_query", "norm_conv" },
            &.{ "gv", "gvn" },
            "#define PLE_MODE 1\n#define HAS_JOINED 1\n",
        );
        gate_norm_joined_kernel = k;
        return k;
    }
    if (gate_norm_sep_kernel) |k| return k;
    const k = try buildKernel(
        "tnx_ple_gate_norm_sep",
        &.{ "key_in", "val_in", "stream_in", "norm_key", "norm_query", "norm_conv" },
        &.{ "gv", "gvn" },
        "#define PLE_MODE 1\n#define HAS_JOINED 0\n",
    );
    gate_norm_sep_kernel = k;
    return k;
}

fn getConvAddKernel(has_prev: bool) !mlx.mlx_fast_metal_kernel {
    const idx: usize = @intFromBool(has_prev);
    _ = std.c.pthread_mutex_lock(&g_ple_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_ple_mu);
    if (conv_add_kernel[idx]) |k| return k;
    const k = try buildKernel(
        if (has_prev) "tnx_ple_dilated_conv_add" else "tnx_ple_dilated_conv_add_noprev",
        &.{ "prev_state", "gvn", "gv", "stream_in", "conv_w" },
        &.{ "out", "new_state" },
        if (has_prev) "#define PLE_MODE 2\n#define HAS_PREV 1\n" else "#define PLE_MODE 2\n#define HAS_PREV 0\n",
    );
    conv_add_kernel[idx] = k;
    return k;
}

fn getGateNormV2Kernel(has_write: bool) !mlx.mlx_fast_metal_kernel {
    const idx: usize = @intFromBool(has_write);
    _ = std.c.pthread_mutex_lock(&g_ple_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_ple_mu);
    if (gate_norm_v2_kernel[idx]) |k| return k;
    const ins_write = [_][*:0]const u8{ "j_out", "stream_in", "norm_key", "norm_query", "norm_conv", "prev_out", "prev_inj" };
    const ins_nowrite = [_][*:0]const u8{ "j_out", "stream_in", "norm_key", "norm_query", "norm_conv" };
    const k = try buildKernel(
        if (has_write) "tnx_ple_gate_norm_v2_write" else "tnx_ple_gate_norm_v2",
        if (has_write) &ins_write else &ins_nowrite,
        &.{ "stream_gv", "gvn" },
        if (has_write) "#define PLE_MODE 3\n#define HAS_JOINED 1\n#define HAS_WRITE 1\n" else "#define PLE_MODE 3\n#define HAS_JOINED 1\n#define HAS_WRITE 0\n",
    );
    gate_norm_v2_kernel[idx] = k;
    return k;
}

fn getConvAddV2Kernel(has_prev: bool) !mlx.mlx_fast_metal_kernel {
    const idx: usize = @intFromBool(has_prev);
    _ = std.c.pthread_mutex_lock(&g_ple_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_ple_mu);
    if (conv_add_v2_kernel[idx]) |k| return k;
    const k = try buildKernel(
        if (has_prev) "tnx_ple_dilated_conv_add_v2" else "tnx_ple_dilated_conv_add_v2_noprev",
        &.{ "prev_state", "gvn", "stream_gv", "conv_w" },
        &.{ "out", "new_state" },
        if (has_prev) "#define PLE_MODE 4\n#define HAS_PREV 1\n" else "#define PLE_MODE 4\n#define HAS_PREV 0\n",
    );
    conv_add_v2_kernel[idx] = k;
    return k;
}

pub const GateNormOut = struct {
    gv: mlx.mlx_array, // [batch, seq_len, hc * hidden] bf16
    gvn: mlx.mlx_array, // [batch, seq_len, hc * hidden] bf16

    pub fn deinit(self: *GateNormOut) void {
        if (self.gv.ctx != null) _ = mlx.mlx_array_free(self.gv);
        if (self.gvn.ctx != null) _ = mlx.mlx_array_free(self.gvn);
        self.* = .{ .gv = .{ .ctx = null }, .gvn = .{ .ctx = null } };
    }
};

fn launchGateNorm(
    j_out_opt: ?mlx.mlx_array,
    key_opt: ?mlx.mlx_array,
    val_opt: ?mlx.mlx_array,
    stream_in: mlx.mlx_array,
    norm_key: mlx.mlx_array,
    norm_query: mlx.mlx_array,
    norm_conv: mlx.mlx_array,
    hc: c_int,
    hidden: c_int,
    batch: c_int,
    seq_len: c_int,
    eps: f32,
    st: mlx.mlx_stream,
) !GateNormOut {
    const m_rows = batch * seq_len;
    if (m_rows < 1 or hc < 1 or hc > 8 or hidden < 256 or hidden > 4096 or @rem(hidden, 256) != 0) {
        return error.TurboNaxBadShape;
    }
    const has_joined = j_out_opt != null;
    const kern = try getGateNormKernel(has_joined);
    const eps_bits: u32 = @bitCast(eps);
    const key = GateNormCfgKey{ .batch = batch, .seq_len = seq_len, .hc = hc, .hidden = hidden, .eps_bits = eps_bits, .has_joined = has_joined };
    _ = std.c.pthread_mutex_lock(&g_ple_mu);
    const cfg = g_gate_norm_cfgs.get(key) orelse blk_cfg: {
        const c = mlx.mlx_fast_metal_kernel_config_new();
        errdefer {
            _ = mlx.mlx_fast_metal_kernel_config_free(c);
            _ = std.c.pthread_mutex_unlock(&g_ple_mu);
        }
        const out_sh = [_]c_int{ batch, seq_len, hc * hidden };
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &out_sh, 3, .bfloat16));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &out_sh, 3, .bfloat16));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, hc * 256, m_rows, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, 256, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "HC", hc));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "HIDDEN", hidden));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "EPS_BITS", @bitCast(eps_bits)));
        try g_gate_norm_cfgs.put(std.heap.c_allocator, key, c);
        break :blk_cfg c;
    };
    _ = std.c.pthread_mutex_unlock(&g_ple_mu);

    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    if (has_joined) {
        const ins = [_]mlx.mlx_array{ j_out_opt.?, stream_in, norm_key, norm_query, norm_conv };
        const iv = mlx.mlx_vector_array_new_data(&ins, ins.len);
        defer _ = mlx.mlx_vector_array_free(iv);
        try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, kern, iv, cfg, st));
    } else {
        const ins = [_]mlx.mlx_array{ key_opt.?, val_opt.?, stream_in, norm_key, norm_query, norm_conv };
        const iv = mlx.mlx_vector_array_new_data(&ins, ins.len);
        defer _ = mlx.mlx_vector_array_free(iv);
        try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, kern, iv, cfg, st));
    }
    var out: GateNormOut = .{ .gv = mlx.mlx_array_new(), .gvn = mlx.mlx_array_new() };
    errdefer out.deinit();
    try mlx.check(mlx.mlx_vector_array_get(&out.gv, ov, 0));
    try mlx.check(mlx.mlx_vector_array_get(&out.gvn, ov, 1));
    return out;
}

pub fn pleGateNormJoined(
    j_out: mlx.mlx_array,
    stream_in: mlx.mlx_array,
    norm_key: mlx.mlx_array,
    norm_query: mlx.mlx_array,
    norm_conv: mlx.mlx_array,
    hc: c_int,
    hidden: c_int,
    batch: c_int,
    seq_len: c_int,
    eps: f32,
    st: mlx.mlx_stream,
) !GateNormOut {
    return launchGateNorm(j_out, null, null, stream_in, norm_key, norm_query, norm_conv, hc, hidden, batch, seq_len, eps, st);
}

pub fn pleGateNorm(
    key_in: mlx.mlx_array,
    val_in: mlx.mlx_array,
    stream_in: mlx.mlx_array,
    norm_key: mlx.mlx_array,
    norm_query: mlx.mlx_array,
    norm_conv: mlx.mlx_array,
    hc: c_int,
    hidden: c_int,
    batch: c_int,
    seq_len: c_int,
    eps: f32,
    st: mlx.mlx_stream,
) !GateNormOut {
    return launchGateNorm(null, key_in, val_in, stream_in, norm_key, norm_query, norm_conv, hc, hidden, batch, seq_len, eps, st);
}

pub const ConvAddOut = struct {
    out: mlx.mlx_array, // [batch, seq_len, hc * hidden] bf16
    new_state: mlx.mlx_array, // [batch, state_len, hc * hidden] bf16

    pub fn deinit(self: *ConvAddOut) void {
        if (self.out.ctx != null) _ = mlx.mlx_array_free(self.out);
        if (self.new_state.ctx != null) _ = mlx.mlx_array_free(self.new_state);
        self.* = .{ .out = .{ .ctx = null }, .new_state = .{ .ctx = null } };
    }
};

pub fn pleDilatedConvAdd(
    prev_state_opt: ?mlx.mlx_array,
    gvn: mlx.mlx_array,
    gv: mlx.mlx_array,
    stream_in: mlx.mlx_array,
    conv_w: mlx.mlx_array,
    batch: c_int,
    seq_len: c_int,
    c_tot: c_int,
    k_size: c_int,
    dilation: c_int,
    st: mlx.mlx_stream,
) !ConvAddOut {
    if (batch < 1 or seq_len < 1 or c_tot < 4 or @rem(c_tot, 4) != 0 or k_size < 1 or k_size > 8 or dilation < 1) {
        return error.TurboNaxBadShape;
    }
    const state_len: c_int = (k_size - 1) * dilation;
    const has_prev = prev_state_opt != null;
    const kern = try getConvAddKernel(has_prev);
    const key = ConvAddCfgKey{
        .batch = batch,
        .seq_len = seq_len,
        .c_tot = c_tot,
        .state_len = state_len,
        .k_size = k_size,
        .dilation = dilation,
        .has_prev = has_prev,
    };
    _ = std.c.pthread_mutex_lock(&g_ple_mu);
    const cfg = g_conv_add_cfgs.get(key) orelse blk_cfg: {
        const c = mlx.mlx_fast_metal_kernel_config_new();
        errdefer {
            _ = mlx.mlx_fast_metal_kernel_config_free(c);
            _ = std.c.pthread_mutex_unlock(&g_ple_mu);
        }
        const out_sh = [_]c_int{ batch, seq_len, c_tot };
        const st_sh = [_]c_int{ batch, state_len, c_tot };
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &out_sh, 3, .bfloat16));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &st_sh, 3, .bfloat16));
        const n_c4 = @divExact(c_tot, 4);
        const n_tg_x = @divTrunc(n_c4 + 255, 256);
        const grid_y = @max(seq_len, state_len);
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, n_tg_x * 256, grid_y, batch));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, 256, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "C_TOT", c_tot));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "STATE_LEN", state_len));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "K_SIZE", k_size));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "DILATION", dilation));
        try g_conv_add_cfgs.put(std.heap.c_allocator, key, c);
        break :blk_cfg c;
    };
    _ = std.c.pthread_mutex_unlock(&g_ple_mu);

    const prev_in = prev_state_opt orelse gvn;
    const ins = [_]mlx.mlx_array{ prev_in, gvn, gv, stream_in, conv_w };
    const iv = mlx.mlx_vector_array_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, kern, iv, cfg, st));
    var out: ConvAddOut = .{ .out = mlx.mlx_array_new(), .new_state = mlx.mlx_array_new() };
    errdefer out.deinit();
    try mlx.check(mlx.mlx_vector_array_get(&out.out, ov, 0));
    try mlx.check(mlx.mlx_vector_array_get(&out.new_state, ov, 1));
    return out;
}

/// Fused V2 GateNorm (`PLE_MODE == 3`): optional Layer-0 `hcWrite` + GateNorm, returning
/// `.gv` holding `stream_gv = bf16(stream_cur + gv)` and `.gvn` holding normalized gate*value.
pub fn pleGateNormJoinedV2(
    j_out: mlx.mlx_array,
    stream_in: mlx.mlx_array,
    prev_out_opt: ?mlx.mlx_array,
    prev_inj_opt: ?mlx.mlx_array,
    norm_key: mlx.mlx_array,
    norm_query: mlx.mlx_array,
    norm_conv: mlx.mlx_array,
    hc: c_int,
    hidden: c_int,
    batch: c_int,
    seq_len: c_int,
    eps: f32,
    st: mlx.mlx_stream,
) !GateNormOut {
    const m_rows = batch * seq_len;
    if (m_rows < 1 or hc < 1 or hc > 8 or hidden < 256 or hidden > 4096 or @rem(hidden, 256) != 0) {
        return error.TurboNaxBadShape;
    }
    if ((prev_out_opt != null) != (prev_inj_opt != null)) {
        return error.TurboNaxBadShape;
    }
    const has_write = prev_out_opt != null;
    const kern = try getGateNormV2Kernel(has_write);
    const eps_bits: u32 = @bitCast(eps);
    const key = GateNormV2CfgKey{ .batch = batch, .seq_len = seq_len, .hc = hc, .hidden = hidden, .eps_bits = eps_bits, .has_write = has_write };
    _ = std.c.pthread_mutex_lock(&g_ple_mu);
    const cfg = g_gate_norm_v2_cfgs.get(key) orelse blk_cfg: {
        const c = mlx.mlx_fast_metal_kernel_config_new();
        errdefer {
            _ = mlx.mlx_fast_metal_kernel_config_free(c);
            _ = std.c.pthread_mutex_unlock(&g_ple_mu);
        }
        const out_sh = [_]c_int{ batch, seq_len, hc * hidden };
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &out_sh, 3, .bfloat16));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &out_sh, 3, .bfloat16));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, hc * 256, m_rows, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, 256, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "HC", hc));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "HIDDEN", hidden));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "EPS_BITS", @bitCast(eps_bits)));
        try g_gate_norm_v2_cfgs.put(std.heap.c_allocator, key, c);
        break :blk_cfg c;
    };
    _ = std.c.pthread_mutex_unlock(&g_ple_mu);

    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    if (has_write) {
        const ins = [_]mlx.mlx_array{ j_out, stream_in, norm_key, norm_query, norm_conv, prev_out_opt.?, prev_inj_opt.? };
        const iv = mlx.mlx_vector_array_new_data(&ins, ins.len);
        defer _ = mlx.mlx_vector_array_free(iv);
        try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, kern, iv, cfg, st));
    } else {
        const ins = [_]mlx.mlx_array{ j_out, stream_in, norm_key, norm_query, norm_conv };
        const iv = mlx.mlx_vector_array_new_data(&ins, ins.len);
        defer _ = mlx.mlx_vector_array_free(iv);
        try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, kern, iv, cfg, st));
    }
    var out: GateNormOut = .{ .gv = mlx.mlx_array_new(), .gvn = mlx.mlx_array_new() };
    errdefer out.deinit();
    try mlx.check(mlx.mlx_vector_array_get(&out.gv, ov, 0));
    try mlx.check(mlx.mlx_vector_array_get(&out.gvn, ov, 1));
    return out;
}

/// Fused V2 dilated conv1d + SiLU + `stream_gv` add + next conv state (`PLE_MODE == 4`).
/// Requires `k_size in 2..8` and `seq_len >= (k_size - 1) * dilation`.
pub fn pleDilatedConvAddV2(
    prev_state_opt: ?mlx.mlx_array,
    gvn: mlx.mlx_array,
    stream_gv: mlx.mlx_array,
    conv_w: mlx.mlx_array,
    batch: c_int,
    seq_len: c_int,
    c_tot: c_int,
    k_size: c_int,
    dilation: c_int,
    st: mlx.mlx_stream,
) !ConvAddOut {
    if (batch < 1 or seq_len < 1 or c_tot < 4 or @rem(c_tot, 4) != 0 or k_size < 2 or k_size > 8 or dilation < 1) {
        return error.TurboNaxBadShape;
    }
    const state_len: c_int = (k_size - 1) * dilation;
    if (seq_len < state_len) return error.TurboNaxBadShape;
    const has_prev = prev_state_opt != null;
    const kern = try getConvAddV2Kernel(has_prev);
    const key = ConvAddV2CfgKey{
        .batch = batch,
        .seq_len = seq_len,
        .c_tot = c_tot,
        .state_len = state_len,
        .k_size = k_size,
        .dilation = dilation,
        .has_prev = has_prev,
    };
    _ = std.c.pthread_mutex_lock(&g_ple_mu);
    const cfg = g_conv_add_v2_cfgs.get(key) orelse blk_cfg: {
        const c = mlx.mlx_fast_metal_kernel_config_new();
        errdefer {
            _ = mlx.mlx_fast_metal_kernel_config_free(c);
            _ = std.c.pthread_mutex_unlock(&g_ple_mu);
        }
        const out_sh = [_]c_int{ batch, seq_len, c_tot };
        const st_sh = [_]c_int{ batch, state_len, c_tot };
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &out_sh, 3, .bfloat16));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &st_sh, 3, .bfloat16));
        const t_tile: c_int = 32;
        const n_c4 = @divExact(c_tot, 4);
        const n_tg_x = @divTrunc(n_c4 + 255, 256);
        const tile_span = t_tile * dilation;
        const n_blk = @divTrunc(seq_len + tile_span - 1, tile_span);
        const grid_y = dilation * n_blk;
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, n_tg_x * 256, grid_y, batch));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, 256, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "C_TOT", c_tot));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "STATE_LEN", state_len));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "K_SIZE", k_size));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "DILATION", dilation));
        try g_conv_add_v2_cfgs.put(std.heap.c_allocator, key, c);
        break :blk_cfg c;
    };
    _ = std.c.pthread_mutex_unlock(&g_ple_mu);

    const prev_in = prev_state_opt orelse gvn;
    const ins = [_]mlx.mlx_array{ prev_in, gvn, stream_gv, conv_w };
    const iv = mlx.mlx_vector_array_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, kern, iv, cfg, st));
    var out: ConvAddOut = .{ .out = mlx.mlx_array_new(), .new_state = mlx.mlx_array_new() };
    errdefer out.deinit();
    try mlx.check(mlx.mlx_vector_array_get(&out.out, ov, 0));
    try mlx.check(mlx.mlx_vector_array_get(&out.new_state, ov, 1));
    return out;
}

const PleGateKind = enum {
    joined,
    separate,
    v2_nowrite,
    v2_write,
};

fn makeRandBf16Array(
    alloc: std.mem.Allocator,
    seed: u64,
    shape: []const c_int,
    mean: f32,
    scale: f32,
) !mlx.mlx_array {
    var total: usize = 1;
    for (shape) |dim_v| total *= @intCast(dim_v);
    const buf = try alloc.alloc(u16, total);
    defer alloc.free(buf);
    var prng = std.Random.DefaultPrng.init(seed);
    const rng = prng.random();
    for (buf) |*slot| {
        slot.* = host.bf16Bits(mean + rng.floatNorm(f32) * scale);
    }
    const arr = mlx.mlx_array_new_data(buf.ptr, shape.ptr, @intCast(shape.len), .bfloat16);
    if (arr.ctx == null) return error.OutOfMemory;
    return arr;
}

fn evalPair(a: mlx.mlx_array, b: mlx.mlx_array) !void {
    const pair = [_]mlx.mlx_array{ a, b };
    const ev = mlx.mlx_vector_array_new_data(&pair, pair.len);
    defer _ = mlx.mlx_vector_array_free(ev);
    try mlx.check(mlx.mlx_eval(ev));
}

fn bf16Slice(arr: mlx.mlx_array, len: usize) []const u16 {
    return (mlx.mlx_array_data_bfloat16(arr) orelse unreachable)[0..len];
}

fn firstDiffIdx(a: []const u16, b: []const u16) ?usize {
    for (a, b, 0..) |va, vb, idx| {
        if (va != vb) return idx;
    }
    return null;
}

fn launchPleCase(
    kind: PleGateKind,
    j_or_key: mlx.mlx_array,
    val_arr: mlx.mlx_array,
    stream_in: mlx.mlx_array,
    prev_out: mlx.mlx_array,
    prev_inj: mlx.mlx_array,
    norm_key: mlx.mlx_array,
    norm_query: mlx.mlx_array,
    norm_conv: mlx.mlx_array,
    hc: c_int,
    hidden: c_int,
    seq_len: c_int,
    eps: f32,
    st: mlx.mlx_stream,
) !GateNormOut {
    return switch (kind) {
        .joined => try pleGateNormJoined(j_or_key, stream_in, norm_key, norm_query, norm_conv, hc, hidden, 1, seq_len, eps, st),
        .separate => try pleGateNorm(j_or_key, val_arr, stream_in, norm_key, norm_query, norm_conv, hc, hidden, 1, seq_len, eps, st),
        .v2_nowrite => try pleGateNormJoinedV2(j_or_key, stream_in, null, null, norm_key, norm_query, norm_conv, hc, hidden, 1, seq_len, eps, st),
        .v2_write => try pleGateNormJoinedV2(j_or_key, stream_in, prev_out, prev_inj, norm_key, norm_query, norm_conv, hc, hidden, 1, seq_len, eps, st),
    };
}

fn checkRepeatGateNorm(
    alloc: std.mem.Allocator,
    label: []const u8,
    seq_len: c_int,
    reps: usize,
    kind: PleGateKind,
    st: mlx.mlx_stream,
) !void {
    const hc: c_int = 4;
    const hidden: c_int = 2048;
    const eps: f32 = 1e-6;
    const kw: c_int = hc * hidden;
    const n_elems: usize = @intCast(seq_len * kw);

    const k_cols: c_int = if (kind == .separate) kw else (hc + 1) * hidden;
    const j_or_key = try makeRandBf16Array(alloc, 0x101 + @as(u64, @intCast(seq_len)), &.{ 1, seq_len, k_cols }, 0.0, 0.5);
    defer _ = mlx.mlx_array_free(j_or_key);
    const val_arr = try makeRandBf16Array(alloc, 0x202 + @as(u64, @intCast(seq_len)), &.{ 1, seq_len, hidden }, 0.0, 0.5);
    defer _ = mlx.mlx_array_free(val_arr);
    const stream_in = try makeRandBf16Array(alloc, 0x303 + @as(u64, @intCast(seq_len)), &.{ 1, seq_len, kw }, 0.0, 0.5);
    defer _ = mlx.mlx_array_free(stream_in);
    const prev_out = try makeRandBf16Array(alloc, 0x404 + @as(u64, @intCast(seq_len)), &.{ 1, seq_len, hidden }, 0.0, 0.25);
    defer _ = mlx.mlx_array_free(prev_out);
    const prev_inj = try makeRandBf16Array(alloc, 0x505 + @as(u64, @intCast(seq_len)), &.{ 1, seq_len, hc, 1 }, 0.5, 0.25);
    defer _ = mlx.mlx_array_free(prev_inj);
    const norm_key = try makeRandBf16Array(alloc, 0x606, &.{ hc, hidden }, 1.0, 0.2);
    defer _ = mlx.mlx_array_free(norm_key);
    const norm_query = try makeRandBf16Array(alloc, 0x707, &.{ hc, hidden }, 1.0, 0.2);
    defer _ = mlx.mlx_array_free(norm_query);
    const norm_conv = try makeRandBf16Array(alloc, 0x808, &.{ hc, hidden }, 1.0, 0.2);
    defer _ = mlx.mlx_array_free(norm_conv);

    try evalPair(j_or_key, stream_in);
    try evalPair(val_arr, prev_out);
    try evalPair(prev_inj, norm_key);
    try evalPair(norm_query, norm_conv);

    var first = try launchPleCase(kind, j_or_key, val_arr, stream_in, prev_out, prev_inj, norm_key, norm_query, norm_conv, hc, hidden, seq_len, eps, st);
    defer first.deinit();
    try evalPair(first.gv, first.gvn);

    const first_gv = bf16Slice(first.gv, n_elems);
    const first_gvn = bf16Slice(first.gvn, n_elems);
    for (0..n_elems) |el_i| {
        if (!std.math.isFinite(host.bf16Value(first_gv[el_i])) or !std.math.isFinite(host.bf16Value(first_gvn[el_i]))) {
            std.debug.print("ple repeat {s} S={d}: non-finite output at {d}\n", .{ label, seq_len, el_i });
            return error.PleRepeatNonFinite;
        }
    }

    const ref_gv = try alloc.dupe(u16, first_gv);
    defer alloc.free(ref_gv);
    const ref_gvn = try alloc.dupe(u16, first_gvn);
    defer alloc.free(ref_gvn);

    for (1..reps) |rep_i| {
        var cur = try launchPleCase(kind, j_or_key, val_arr, stream_in, prev_out, prev_inj, norm_key, norm_query, norm_conv, hc, hidden, seq_len, eps, st);
        defer cur.deinit();
        try evalPair(cur.gv, cur.gvn);

        const cur_gv = bf16Slice(cur.gv, n_elems);
        const cur_gvn = bf16Slice(cur.gvn, n_elems);
        if (firstDiffIdx(ref_gv, cur_gv)) |bad_i| {
            std.debug.print(
                "ple repeat {s} S={d} rep={d}: gv mismatch at {d} (ref=0x{x:0>4} got=0x{x:0>4})\n",
                .{ label, seq_len, rep_i, bad_i, ref_gv[bad_i], cur_gv[bad_i] },
            );
            return error.PleRepeatMismatch;
        }
        if (firstDiffIdx(ref_gvn, cur_gvn)) |bad_i| {
            std.debug.print(
                "ple repeat {s} S={d} rep={d}: gvn mismatch at {d} (ref=0x{x:0>4} got=0x{x:0>4})\n",
                .{ label, seq_len, rep_i, bad_i, ref_gvn[bad_i], cur_gvn[bad_i] },
            );
            return error.PleRepeatMismatch;
        }
    }
}

/// The unfused gate-norm in MLX ops, with the fused kernel's rounding points: every op rounds to bf16 as the
/// plugin's op chain does, except the key-query dot, which sums in f32 and rounds once, the gate's scalar chain,
/// which runs in f32 and rounds once (see the gate below), and mode 3's write, one f32 fma rounded once.
fn unfusedGateNormRef(
    key_raw: mlx.mlx_array,
    val_raw: mlx.mlx_array,
    stream_in: mlx.mlx_array,
    prev_out_opt: ?mlx.mlx_array,
    prev_inj_opt: ?mlx.mlx_array,
    norm_key: mlx.mlx_array,
    norm_query: mlx.mlx_array,
    norm_conv: mlx.mlx_array,
    hc: c_int,
    hidden: c_int,
    seq_len: c_int,
    eps: f32,
    return_stream_gv: bool,
    st: mlx.mlx_stream,
) !GateNormOut {
    const kw = hc * hidden;
    const shape4 = [_]c_int{ 1, seq_len, hc, hidden };
    const flat_sh = [_]c_int{ 1, seq_len, kw };

    var ones = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(ones);
    try mlx.check(mlx.mlx_ones(&ones, &.{hidden}, 1, .bfloat16, st));

    var stream_cur = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(stream_cur);
    if (prev_out_opt) |po| {
        var po4 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(po4);
        try mlx.check(mlx.mlx_reshape(&po4, po, &.{ 1, seq_len, 1, hidden }, 4, st));
        var s4 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(s4);
        try mlx.check(mlx.mlx_reshape(&s4, stream_in, &shape4, 4, st));
        // The kernel's write: fma(prev_out, prev_inj, stream) in f32, rounded to bf16 once.
        var po4f = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(po4f);
        try mlx.check(mlx.mlx_astype(&po4f, po4, .float32, st));
        var injf = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(injf);
        try mlx.check(mlx.mlx_astype(&injf, prev_inj_opt.?, .float32, st));
        var s4f = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(s4f);
        try mlx.check(mlx.mlx_astype(&s4f, s4, .float32, st));
        var prod_w = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(prod_w);
        try mlx.check(mlx.mlx_multiply(&prod_w, po4f, injf, st));
        var cur4f = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(cur4f);
        try mlx.check(mlx.mlx_add(&cur4f, s4f, prod_w, st));
        var cur4 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(cur4);
        try mlx.check(mlx.mlx_astype(&cur4, cur4f, .bfloat16, st));
        try mlx.check(mlx.mlx_reshape(&stream_cur, cur4, &flat_sh, 3, st));
    } else {
        try mlx.check(mlx.mlx_array_set(&stream_cur, stream_in));
    }

    var key4_in = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(key4_in);
    try mlx.check(mlx.mlx_reshape(&key4_in, key_raw, &shape4, 4, st));
    var key_rms = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(key_rms);
    try mlx.check(mlx.mlx_fast_rms_norm(&key_rms, key4_in, ones, eps, st));
    var key4 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(key4);
    try mlx.check(mlx.mlx_multiply(&key4, key_rms, norm_key, st));

    var qry4_in = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(qry4_in);
    try mlx.check(mlx.mlx_reshape(&qry4_in, stream_cur, &shape4, 4, st));
    var qry_rms = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(qry_rms);
    try mlx.check(mlx.mlx_fast_rms_norm(&qry_rms, qry4_in, ones, eps, st));
    var query4 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(query4);
    try mlx.check(mlx.mlx_multiply(&query4, qry_rms, norm_query, st));

    var kq = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(kq);
    try mlx.check(mlx.mlx_multiply(&kq, key4, query4, st));
    // The kernel's gate: the bf16 products summed in f32, the sum rounded to bf16 once. MLX's sum of a bf16 array
    // accumulates in bf16 (its reduce kernels take the input type as the accumulator), and that running rounding over
    // HIDDEN terms, through the signed square root near a zero gate, moves a gate by up to about 5e-2.
    var kq_f32 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(kq_f32);
    try mlx.check(mlx.mlx_astype(&kq_f32, kq, .float32, st));
    var gate_f32 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(gate_f32);
    try mlx.check(mlx.mlx_sum_axis(&gate_f32, kq_f32, -1, true, st));
    var gate = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(gate);
    try mlx.check(mlx.mlx_astype(&gate, gate_f32, .bfloat16, st));

    // The gate's scalar chain in f32, as the kernel computes it: gate_sc = bf16(dot) / sqrt(H), the signed square root,
    // then the sigmoid, rounded to bf16 once. The plugin's op chain rounds gate_sc, the square root and the sigmoid's
    // steps to bf16 one by one; a one-ulp difference in the gate scales a whole row of gv.
    var gate_f = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(gate_f);
    try mlx.check(mlx.mlx_astype(&gate_f, gate, .float32, st));
    const inv_sqrt_h = mlx.mlx_array_new_float(1.0 / @sqrt(@as(f32, @floatFromInt(hidden))));
    defer _ = mlx.mlx_array_free(inv_sqrt_h);
    var gate_sc = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(gate_sc);
    try mlx.check(mlx.mlx_multiply(&gate_sc, gate_f, inv_sqrt_h, st));

    var g_abs = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(g_abs);
    try mlx.check(mlx.mlx_abs(&g_abs, gate_sc, st));
    const floor_arr = mlx.mlx_array_new_float(1e-6);
    defer _ = mlx.mlx_array_free(floor_arr);
    var g_max = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(g_max);
    try mlx.check(mlx.mlx_maximum(&g_max, g_abs, floor_arr, st));
    var g_sqrt = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(g_sqrt);
    try mlx.check(mlx.mlx_sqrt(&g_sqrt, g_max, st));
    var g_sign = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(g_sign);
    try mlx.check(mlx.mlx_sign(&g_sign, gate_sc, st));
    var g_signed = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(g_signed);
    try mlx.check(mlx.mlx_multiply(&g_signed, g_sqrt, g_sign, st));
    var g_sig_f = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(g_sig_f);
    try mlx.check(mlx.mlx_sigmoid(&g_sig_f, g_signed, st));
    var g_sig = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(g_sig);
    try mlx.check(mlx.mlx_astype(&g_sig, g_sig_f, .bfloat16, st));

    var val4 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(val4);
    try mlx.check(mlx.mlx_reshape(&val4, val_raw, &.{ 1, seq_len, 1, hidden }, 4, st));
    var gv4 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(gv4);
    try mlx.check(mlx.mlx_multiply(&gv4, g_sig, val4, st));
    var gv_only = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(gv_only);
    try mlx.check(mlx.mlx_reshape(&gv_only, gv4, &flat_sh, 3, st));

    var gvn_rms = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(gvn_rms);
    try mlx.check(mlx.mlx_fast_rms_norm(&gvn_rms, gv4, ones, eps, st));
    var gvn4 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(gvn4);
    try mlx.check(mlx.mlx_multiply(&gvn4, gvn_rms, norm_conv, st));
    var gvn_out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(gvn_out);
    try mlx.check(mlx.mlx_reshape(&gvn_out, gvn4, &flat_sh, 3, st));

    var gv_out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(gv_out);
    if (return_stream_gv) {
        try mlx.check(mlx.mlx_add(&gv_out, stream_cur, gv_only, st));
    } else {
        try mlx.check(mlx.mlx_array_set(&gv_out, gv_only));
    }

    return .{ .gv = gv_out, .gvn = gvn_out };
}

/// One bf16 ulp at `x` (8 significant bits); the subnormal ulp below the smallest normal.
fn bf16Ulp(x: f64) f64 {
    const a = @abs(x);
    const e: f64 = if (a == 0.0) -126.0 else @max(std.math.floor(std.math.log2(a)), -126.0);
    return std.math.pow(f64, 2.0, e - 7.0);
}

/// Prints one case's numbers and returns whether it is within the bounds: cosine, max_abs, rms, and, for the record,
/// the reference value at the max_abs element, the worst error in bf16 ulps of the reference, and how many elements are
/// more than 1 and more than 2 ulps off.
fn checkArrayParity(
    label: []const u8,
    what: []const u8,
    got_arr: mlx.mlx_array,
    ref_arr: mlx.mlx_array,
    n_elems: usize,
    min_cos: f64,
    max_abs_bound: f64,
    max_rms_bound: f64,
) bool {
    var dot: f64 = 0.0;
    var norm_g: f64 = 0.0;
    var norm_r: f64 = 0.0;
    var max_abs: f64 = 0.0;
    var ref_at_max: f64 = 0.0;
    var worst_ulps: f64 = 0.0;
    var over1: usize = 0;
    var over2: usize = 0;
    var sq_err: f64 = 0.0;
    var non_fin = false;
    for (0..n_elems) |el_i| {
        const va = arrays.outAt(got_arr, .bfloat16, el_i);
        const vb = arrays.outAt(ref_arr, .bfloat16, el_i);
        if (!std.math.isFinite(va) or !std.math.isFinite(vb)) {
            non_fin = true;
            break;
        }
        dot += va * vb;
        norm_g += va * va;
        norm_r += vb * vb;
        const diff = @abs(va - vb);
        if (diff > max_abs) {
            max_abs = diff;
            ref_at_max = vb;
        }
        const ulps = diff / bf16Ulp(vb);
        worst_ulps = @max(worst_ulps, ulps);
        if (ulps > 1.0) over1 += 1;
        if (ulps > 2.0) over2 += 1;
        sq_err += diff * diff;
    }
    const cos = dot / (@sqrt(norm_g * norm_r) + 1e-30);
    const rms = @sqrt(sq_err / @as(f64, @floatFromInt(n_elems)));
    const ok = !non_fin and std.math.isFinite(cos) and cos >= min_cos and max_abs <= max_abs_bound and rms <= max_rms_bound;
    std.debug.print(
        "ple parity {s} {s}: nonfin={any} cos={d:.7} max_abs={e:.3} (ref {d:.4}) worst={d:.2} ulp >1ulp={d} >2ulp={d} of {d} rms={e:.3} -> {s}\n",
        .{ label, what, non_fin, cos, max_abs, ref_at_max, worst_ulps, over1, over2, n_elems, rms, if (ok) "ok" else "FAIL" },
    );
    return ok;
}

/// The GPU suite's entry point (`src/tests.zig`): `runRepeatTests` on the default GPU stream.
pub fn suiteRepeat() !void {
    return runRepeatTests(mlx.gpuStream());
}

/// GPU repeatability test: fused PLE gate-norm (modes 1 and 3) produces byte-identical
/// bf16 outputs across repeated launches at S=256 (32 reps) and S=8192 (8 reps).
pub fn runRepeatTests(st: mlx.mlx_stream) !void {
    if (!sdk.mlx_device.naxAvailable()) return error.SkipZigTest;
    const alloc = std.heap.c_allocator;

    try checkRepeatGateNorm(alloc, "mode1_joined", 256, 32, .joined, st);
    try checkRepeatGateNorm(alloc, "mode1_separate", 256, 32, .separate, st);
    try checkRepeatGateNorm(alloc, "mode3_v2_nowrite", 256, 32, .v2_nowrite, st);
    try checkRepeatGateNorm(alloc, "mode3_v2_write", 256, 32, .v2_write, st);

    try checkRepeatGateNorm(alloc, "mode1_joined", 8192, 8, .joined, st);
    try checkRepeatGateNorm(alloc, "mode3_v2_nowrite", 8192, 8, .v2_nowrite, st);
    try checkRepeatGateNorm(alloc, "mode3_v2_write", 8192, 8, .v2_write, st);

    std.debug.print("gpu-nax qwen4/ple: gate-norm (modes 1 and 3) repeatability at S=256,8192 -> ok\n", .{});
}

/// The GPU suite's entry point (`src/tests.zig`): `runParityTests` on the default GPU stream.
pub fn suiteParity() !void {
    return runParityTests(mlx.gpuStream());
}

/// GPU parity test: compares fused PLE gate-norm (modes 1 and 3, joined/separate, with/without write)
/// against the unfused MLX reference path (its key-query dot summed in f32, as the kernel sums it) at S=256:
/// cosine >= 0.9999, max_abs <= 5e-2, rms <= 5e-3. Each case prints its numbers, with the worst element's error in
/// bf16 ulps of its reference value.
pub fn runParityTests(st: mlx.mlx_stream) !void {
    if (!sdk.mlx_device.naxAvailable()) return error.SkipZigTest;
    const alloc = std.heap.c_allocator;
    const hc: c_int = 4;
    const hidden: c_int = 2048;
    const seq_len: c_int = 256;
    const eps: f32 = 1e-6;
    const kw: c_int = hc * hidden;
    const n_elems: usize = @intCast(seq_len * kw);

    const j_out = try makeRandBf16Array(alloc, 0xA01, &.{ 1, seq_len, (hc + 1) * hidden }, 0.0, 0.5);
    defer _ = mlx.mlx_array_free(j_out);
    const stream_in = try makeRandBf16Array(alloc, 0xA02, &.{ 1, seq_len, kw }, 0.0, 0.5);
    defer _ = mlx.mlx_array_free(stream_in);
    const prev_out = try makeRandBf16Array(alloc, 0xA03, &.{ 1, seq_len, hidden }, 0.0, 0.25);
    defer _ = mlx.mlx_array_free(prev_out);
    const prev_inj = try makeRandBf16Array(alloc, 0xA04, &.{ 1, seq_len, hc, 1 }, 0.5, 0.25);
    defer _ = mlx.mlx_array_free(prev_inj);
    const norm_key = try makeRandBf16Array(alloc, 0xA05, &.{ hc, hidden }, 1.0, 0.2);
    defer _ = mlx.mlx_array_free(norm_key);
    const norm_query = try makeRandBf16Array(alloc, 0xA06, &.{ hc, hidden }, 1.0, 0.2);
    defer _ = mlx.mlx_array_free(norm_query);
    const norm_conv = try makeRandBf16Array(alloc, 0xA07, &.{ hc, hidden }, 1.0, 0.2);
    defer _ = mlx.mlx_array_free(norm_conv);

    const st3 = [_]c_int{ 1, 1, 1 };
    var key_raw = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(key_raw);
    try mlx.check(mlx.mlx_slice(&key_raw, j_out, &.{ 0, 0, 0 }, 3, &.{ 1, seq_len, kw }, 3, &st3, 3, st));
    var val_raw = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(val_raw);
    try mlx.check(mlx.mlx_slice(&val_raw, j_out, &.{ 0, 0, kw }, 3, &.{ 1, seq_len, kw + hidden }, 3, &st3, 3, st));

    const kinds = [_]PleGateKind{ .joined, .separate, .v2_nowrite, .v2_write };
    const names = [_][]const u8{ "mode1_joined", "mode1_separate", "mode3_v2_nowrite", "mode3_v2_write" };
    var failed: usize = 0;
    for (kinds, names) |kind, name| {
        const is_v2 = (kind == .v2_nowrite or kind == .v2_write);
        const with_write = (kind == .v2_write);
        var got = try launchPleCase(kind, if (kind == .separate) key_raw else j_out, val_raw, stream_in, prev_out, prev_inj, norm_key, norm_query, norm_conv, hc, hidden, seq_len, eps, st);
        defer got.deinit();
        var ref = try unfusedGateNormRef(key_raw, val_raw, stream_in, if (with_write) prev_out else null, if (with_write) prev_inj else null, norm_key, norm_query, norm_conv, hc, hidden, seq_len, eps, is_v2, st);
        defer ref.deinit();

        try evalPair(got.gv, got.gvn);
        try evalPair(ref.gv, ref.gvn);

        if (!checkArrayParity(name, "gv", got.gv, ref.gv, n_elems, 0.9999, 5e-2, 5e-3)) failed += 1;
        if (!checkArrayParity(name, "gvn", got.gvn, ref.gvn, n_elems, 0.9999, 5e-2, 5e-3)) failed += 1;
    }

    // Every case runs and prints before the verdict, so one run shows all four modes.
    if (failed > 0) {
        std.debug.print("gpu-nax qwen4/ple: gate-norm unfused parity: {d} of 8 outputs out of bound -> FAIL\n", .{failed});
        return error.PleParityFailed;
    }
    std.debug.print("gpu-nax qwen4/ple: gate-norm (modes 1 and 3) unfused parity -> ok\n", .{});
}
