//! Concurrent W8A8 MoE gather-GEMM kernels (`BM=16` split2x64 / simd_dn + `BM=32/64` prefill arms):
//!   - `scanTiles`: GPU tile scanner turning sorted expert IDs `[pairs]` -> `(tiles [max_tiles, 4], count [1])`.
//!   - `gateUpSwigluB64f`: RF gather Gate+Up GEMM + interleaved (soft-capped) SwiGLU + `splitmix64` signs + FWHT-64 -> `I8-H64-B64F` `(yq, ys)`.
//!   - `downB64f`: sorted B64F Down GEMM (`xs [pairs, K/64]`, `ws [E, N]`) -> `[pairs, N]`.
//!   - `downRf`: sorted RF Down GEMM (`xs [pairs]`, `ws [E, N]`) -> `[pairs, N]`.
//!
//! Imports from consumer's `sdk`: `mlx`, `mlx_device`.

const std = @import("std");
const sdk = @import("sdk");
const mlx = sdk.mlx;
const bf64 = @import("w8a8_block_f64.zig");

pub const SOURCE = @embedFile("w8a8_gather.metal");
pub const HEADER = @embedFile("../mpp.metal");

pub const Tiles = struct {
    tiles: mlx.mlx_array,
    count: mlx.mlx_array,

    pub fn deinit(t: *Tiles) void {
        _ = mlx.mlx_array_free(t.tiles);
        _ = mlx.mlx_array_free(t.count);
    }
};

pub const QuantOut = struct {
    q: mlx.mlx_array,
    s: mlx.mlx_array,

    pub fn deinit(o: *QuantOut) void {
        _ = mlx.mlx_array_free(o.q);
        _ = mlx.mlx_array_free(o.s);
    }
};

const ScanKey = struct { bm: c_int, experts: c_int };
const ScanEntry = struct { key: ScanKey, kern: mlx.mlx_fast_metal_kernel };

var g_mu: std.c.pthread_mutex_t = .{};
var scan_entries: [64]?ScanEntry = @splat(null);
var gu_kernels: [3]?mlx.mlx_fast_metal_kernel = @splat(null);
var dn_b64f_kernels: [3]?mlx.mlx_fast_metal_kernel = @splat(null);
var dn_rf_kernels: [3]?mlx.mlx_fast_metal_kernel = @splat(null);

var g_moe_bm_cache: std.atomic.Value(u8) = std.atomic.Value(u8).init(0);

fn bmToIdx(bm: c_int) ?usize {
    return switch (bm) {
        16 => 0,
        32 => 1,
        64 => 2,
        else => null,
    };
}

fn envBmOverride(name: [*:0]const u8) ?c_int {
    const p = std.c.getenv(name) orelse return null;
    const s = std.mem.span(p);
    if (std.mem.eql(u8, s, "16")) return 16;
    if (std.mem.eql(u8, s, "32")) return 32;
    if (std.mem.eql(u8, s, "64")) return 64;
    return null;
}

fn cachedMoeBmOverride() ?c_int {
    const cached = g_moe_bm_cache.load(.acquire);
    if (cached != 0) return if (cached == 1) null else @intCast(cached);
    const ov = envBmOverride("TNX_W8A8_MOE_BM");
    g_moe_bm_cache.store(if (ov) |v| @intCast(v) else 1, .release);
    return ov;
}

/// Recommends M-tile height `BM` (`16` when `per_expert < 16`, else `64`; overridable via `TNX_W8A8_MOE_BM`).
pub fn recommendBm(pairs: c_int, experts: c_int) c_int {
    if (cachedMoeBmOverride()) |v| return v;
    const per_expert = @divTrunc(pairs, @max(experts, 1));
    return if (per_expert < 16) 16 else 64;
}

/// Exact upper bound `min(pairs, experts + pairs / bm)` on non-empty expert tiles for `pairs` rows over `experts`.
pub fn maxTileCount(pairs: c_int, experts: c_int, bm: c_int) c_int {
    if (pairs <= 0) return 0;
    return @min(pairs, experts + @divTrunc(pairs, bm));
}

fn newKernelWithDefines(
    name: [*:0]const u8,
    ins: []const [*:0]const u8,
    outs: []const [*:0]const u8,
    defs: []const u8,
) !mlx.mlx_fast_metal_kernel {
    const a = std.heap.c_allocator;
    const buf = try a.allocSentinel(u8, defs.len + SOURCE.len, 0);
    defer a.free(buf);
    @memcpy(buf[0..defs.len], defs);
    @memcpy(buf[defs.len..], SOURCE);
    const iv = mlx.mlx_vector_string_new_data(ins.ptr, ins.len);
    defer _ = mlx.mlx_vector_string_free(iv);
    const ov = mlx.mlx_vector_string_new_data(outs.ptr, outs.len);
    defer _ = mlx.mlx_vector_string_free(ov);
    const kern = mlx.mlx_fast_metal_kernel_new(name, iv, ov, buf.ptr, HEADER, true, false);
    if (kern.ctx == null) return error.MetalCompileFail;
    return kern;
}

fn scanKernel(bm: c_int, experts: c_int) !mlx.mlx_fast_metal_kernel {
    _ = std.c.pthread_mutex_lock(&g_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_mu);
    var free_slot: ?*?ScanEntry = null;
    for (&scan_entries) |*slot| {
        if (slot.*) |e| {
            if (e.key.bm == bm and e.key.experts == experts) return e.kern;
        } else if (free_slot == null) {
            free_slot = slot;
        }
    }
    const dst = free_slot orelse return error.TurboNaxTooManyKernels;
    var name_buf: [64]u8 = undefined;
    const ns = std.fmt.bufPrint(&name_buf, "tnx_w8a8_scan_bm{d}_e{d}", .{ bm, experts }) catch unreachable;
    name_buf[ns.len] = 0;
    var def_buf: [96]u8 = undefined;
    const defs = std.fmt.bufPrint(&def_buf, "#define WG_OP 0\n#define WG_BM {d}\n#define WG_E {d}\n", .{ bm, experts }) catch unreachable;
    const kern = try newKernelWithDefines(name_buf[0..ns.len :0], &.{"idx"}, &.{ "tiles", "tile_count" }, defs);
    dst.* = .{ .key = .{ .bm = bm, .experts = experts }, .kern = kern };
    return kern;
}

fn moeKernel(op: u8, bm: c_int) !mlx.mlx_fast_metal_kernel {
    _ = std.c.pthread_mutex_lock(&g_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_mu);
    const idx = bmToIdx(bm) orelse return error.TurboNaxBadShape;
    const table: *[3]?mlx.mlx_fast_metal_kernel = switch (op) {
        1 => &gu_kernels,
        2 => &dn_b64f_kernels,
        3 => &dn_rf_kernels,
        else => return error.TurboNaxBadShape,
    };
    if (table[idx]) |k| return k;
    var name_buf: [64]u8 = undefined;
    const prefix: []const u8 = switch (op) {
        1 => "tnx_w8a8_gu_swiglu_b64f",
        2 => "tnx_w8a8_dn_b64f",
        else => "tnx_w8a8_dn_rf",
    };
    const ns = std.fmt.bufPrint(&name_buf, "{s}_bm{d}", .{ prefix, bm }) catch unreachable;
    name_buf[ns.len] = 0;
    var def_buf: [64]u8 = undefined;
    const defs = std.fmt.bufPrint(&def_buf, "#define WG_OP {d}\n#define WG_BM {d}\n", .{ op, bm }) catch unreachable;
    const ins: []const [*:0]const u8 = switch (op) {
        1 => &.{ "XQ", "XS", "W", "WS", "TILES", "TCOUNT", "RMAP", "AUX" },
        else => &.{ "XQ", "XS", "W", "WS", "TILES", "TCOUNT" },
    };
    const outs: []const [*:0]const u8 = if (op == 1) &.{ "YQ", "YS" } else &.{"Y"};
    const kern = try newKernelWithDefines(name_buf[0..ns.len :0], ins, outs, defs);
    table[idx] = kern;
    return kern;
}

// ── Refusals ──

/// Why `scanTiles` refuses a call, or null when it takes it.
pub fn refusalScanTiles(sorted_experts: mlx.mlx_array, experts: c_int, bm: c_int) ?[]const u8 {
    if (bmToIdx(bm) == null) return "bm must be 16, 32, or 64";
    if (experts < 1 or experts > 2048) return "experts must be 1..2048";
    const sh = mlx.getShape(sorted_experts);
    if (sh.len != 1 or sh[0] < 1) return "sorted_experts must be non-empty 1D [pairs]";
    if (mlx.mlx_array_dtype(sorted_experts) != .uint32) return "sorted_experts must be uint32";
    return null;
}

fn refusalTilesPair(tiles: mlx.mlx_array, tile_count: mlx.mlx_array) ?[]const u8 {
    const tsh = mlx.getShape(tiles);
    const csh = mlx.getShape(tile_count);
    if (tsh.len != 2 or tsh[0] < 1 or tsh[1] != 4) return "tiles must be [max_tiles, 4]";
    if (csh.len != 1 or csh[0] != 1) return "tile_count must be [1]";
    if (mlx.mlx_array_dtype(tiles) != .uint32 or mlx.mlx_array_dtype(tile_count) != .uint32) return "tiles and tile_count must be uint32";
    return null;
}

/// Why `gateUpSwigluB64f` refuses a call, or null when it takes it.
pub fn refusalGateUpSwigluB64f(
    xq: mlx.mlx_array,
    xs: mlx.mlx_array,
    w: mlx.mlx_array,
    ws: mlx.mlx_array,
    tiles: mlx.mlx_array,
    tile_count: mlx.mlx_array,
    rmap: mlx.mlx_array,
    aux: mlx.mlx_array,
    bm: c_int,
) ?[]const u8 {
    if (bmToIdx(bm) == null) return "bm must be 16, 32, or 64";
    if (refusalTilesPair(tiles, tile_count)) |why| return why;
    const xqs = mlx.getShape(xq);
    const xss = mlx.getShape(xs);
    const wsh = mlx.getShape(w);
    const wss = mlx.getShape(ws);
    const rsh = mlx.getShape(rmap);
    const ash = mlx.getShape(aux);
    if (xqs.len != 2 or xss.len != 1 or xss[0] != xqs[0]) return "xq must be [M_tok, K] and xs [M_tok]";
    if (xqs[0] < 1) return "M_tok must be at least 1";
    if (wsh.len != 3 or wss.len != 2) return "w must be [E, N, K] and ws [E, N]";
    const e = wsh[0];
    const n = wsh[1];
    const k = wsh[2];
    if (k != xqs[1] or wss[0] != e or wss[1] != n) return "w/ws/xq shape mismatch";
    if (e < 1 or k < 64 or @rem(k, 64) != 0) return "K must be a positive multiple of 64";
    if (k > @import("../root.zig").max_k) return "K exceeds int32 accumulation limit";
    if (n < 128 or @rem(n, 128) != 0) return "N (2 * inter) must be a positive multiple of 128";
    if (@as(i64, @divExact(n, 128)) * 128 > std.math.maxInt(c_int)) return "the grid is too large";
    if (rsh.len != 1 or rsh[0] < 1) return "rmap must be 1D [pairs]";
    if (ash.len != 1 or @as(i64, ash[0]) != 4 + @as(i64, e)) return "aux must be [4 + E]";
    if (mlx.mlx_array_dtype(xq) != .int8 or mlx.mlx_array_dtype(w) != .int8) return "xq and w must be int8";
    if (mlx.mlx_array_dtype(xs) != .float32 or mlx.mlx_array_dtype(ws) != .float32 or mlx.mlx_array_dtype(aux) != .float32) {
        return "xs, ws, and aux must be float32";
    }
    if (mlx.mlx_array_dtype(rmap) != .uint32) return "rmap must be uint32";
    return null;
}

fn refusalDownCommon(
    xq: mlx.mlx_array,
    xs: mlx.mlx_array,
    w: mlx.mlx_array,
    ws: mlx.mlx_array,
    tiles: mlx.mlx_array,
    tile_count: mlx.mlx_array,
    out: mlx.mlx_dtype,
    bm: c_int,
    is_b64f: bool,
) ?[]const u8 {
    if (bmToIdx(bm) == null) return "bm must be 16, 32, or 64";
    if (refusalTilesPair(tiles, tile_count)) |why| return why;
    const xqs = mlx.getShape(xq);
    const xss = mlx.getShape(xs);
    const wsh = mlx.getShape(w);
    const wss = mlx.getShape(ws);
    if (xqs.len != 2 or wsh.len != 3 or wss.len != 2) return "xq [pairs, K], w [E, N, K], ws [E, N] required";
    const pairs = xqs[0];
    const k = xqs[1];
    const e = wsh[0];
    const n = wsh[1];
    if (wsh[2] != k or wss[0] != e or wss[1] != n) return "w/ws/xq shape mismatch";
    if (pairs < 1 or e < 1) return "pairs and E must be positive";
    if (k > @import("../root.zig").max_k) return "K exceeds int32 accumulation limit";
    if (is_b64f) {
        if (k < 64 or @rem(k, 64) != 0) return "K must be a positive multiple of 64";
        if (xss.len != 2 or xss[0] != pairs or xss[1] != @divExact(k, 64)) return "xs must be [pairs, K / 64] for downB64f";
    } else {
        if (k < 32 or @rem(k, 32) != 0) return "K must be a positive multiple of 32";
        if (xss.len != 1 or xss[0] != pairs) return "xs must be [pairs] for downRf";
    }
    if (n < 64 or @rem(n, 64) != 0) return "N must be a positive multiple of 64";
    if (@as(i64, @divExact(n, 64)) * 128 > std.math.maxInt(c_int)) return "the grid is too large";
    if (mlx.mlx_array_dtype(xq) != .int8 or mlx.mlx_array_dtype(w) != .int8) return "xq and w must be int8";
    if (mlx.mlx_array_dtype(xs) != .float32 or mlx.mlx_array_dtype(ws) != .float32) return "xs and ws must be float32";
    if (out != .bfloat16 and out != .float16 and out != .float32) return "out must be bf16, f16, or f32";
    return null;
}

/// Why `downB64f` refuses a call, or null when it takes it.
pub fn refusalDownB64f(xq: mlx.mlx_array, xs: mlx.mlx_array, w: mlx.mlx_array, ws: mlx.mlx_array, tiles: mlx.mlx_array, tile_count: mlx.mlx_array, out: mlx.mlx_dtype, bm: c_int) ?[]const u8 {
    return refusalDownCommon(xq, xs, w, ws, tiles, tile_count, out, bm, true);
}

/// Why `downRf` refuses a call, or null when it takes it.
pub fn refusalDownRf(xq: mlx.mlx_array, xs: mlx.mlx_array, w: mlx.mlx_array, ws: mlx.mlx_array, tiles: mlx.mlx_array, tile_count: mlx.mlx_array, out: mlx.mlx_dtype, bm: c_int) ?[]const u8 {
    return refusalDownCommon(xq, xs, w, ws, tiles, tile_count, out, bm, false);
}

// ── Launchers ──

/// Scans sorted `[pairs]` u32 expert IDs into `(tiles [max_tiles, 4] u32, count [1] u32)` for tile height `bm`
/// (`16`, `32`, or `64`). Caller frees the returned `Tiles` via `deinit()`.
pub fn scanTiles(sorted_experts: mlx.mlx_array, experts: c_int, bm: c_int, s: mlx.mlx_stream) !Tiles {
    if (refusalScanTiles(sorted_experts, experts, bm)) |why| {
        std.debug.print("turbonax: w8a8_gather.scanTiles refused: {s}\n", .{why});
        return error.TurboNaxBadShape;
    }
    const pairs = mlx.getShape(sorted_experts)[0];
    const max_tiles = maxTileCount(pairs, experts, bm);
    const kern = try scanKernel(bm, experts);
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ max_tiles, 4 }, 2, .uint32));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{1}, 1, .uint32));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, 256, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, 256, 1, 1));
    const iv_arr = [_]mlx.mlx_array{sorted_experts};
    const iv = mlx.mlx_vector_array_new_data(&iv_arr, 1);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, kern, iv, cfg, s));
    var t_arr = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(t_arr);
    try mlx.check(mlx.mlx_vector_array_get(&t_arr, ov, 0));
    var c_arr = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(c_arr);
    try mlx.check(mlx.mlx_vector_array_get(&c_arr, ov, 1));
    return .{ .tiles = t_arr, .count = c_arr };
}

/// Concurrent W8A8 RF gather Gate+Up GEMM (`xq [M_tok, K]`, `xs [M_tok]`, `w [E, 2*inter, K]`, `ws [E, 2*inter]`,
/// gathered via `rmap [pairs]`) + interleaved (soft-capped via `aux [4+E]`) SwiGLU + `splitmix64` signs + FWHT-64 ->
/// `I8-H64-B64F` `(q [pairs, inter], s [pairs, inter/64])`. Caller frees the returned `QuantOut` via `deinit()`.
pub fn gateUpSwigluB64f(
    xq: mlx.mlx_array,
    xs: mlx.mlx_array,
    w: mlx.mlx_array,
    ws: mlx.mlx_array,
    tiles: mlx.mlx_array,
    tile_count: mlx.mlx_array,
    rmap: mlx.mlx_array,
    aux: mlx.mlx_array,
    bm: c_int,
    s: mlx.mlx_stream,
) !QuantOut {
    if (refusalGateUpSwigluB64f(xq, xs, w, ws, tiles, tile_count, rmap, aux, bm)) |why| {
        std.debug.print("turbonax: w8a8_gather.gateUpSwigluB64f refused: {s}\n", .{why});
        return error.TurboNaxBadShape;
    }
    const wsh = mlx.getShape(w);
    const n = wsh[1];
    const k = wsh[2];
    const pairs = mlx.getShape(rmap)[0];
    const max_tiles = mlx.getShape(tiles)[0];
    const inter = @divExact(n, 2);
    const nb_out = @divExact(inter, 64);

    const kern = try moeKernel(1, bm);
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ pairs, inter }, 2, .int8));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ pairs, nb_out }, 2, .float32));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "K", k));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "N", n));
    const n_tiles = @divExact(n, 128);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, 128 * n_tiles, max_tiles, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, 128, 1, 1));

    const ins = [_]mlx.mlx_array{ xq, xs, w, ws, tiles, tile_count, rmap, aux };
    const iv = mlx.mlx_vector_array_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, kern, iv, cfg, s));
    var yq = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(yq);
    try mlx.check(mlx.mlx_vector_array_get(&yq, ov, 0));
    var ys = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(ys);
    try mlx.check(mlx.mlx_vector_array_get(&ys, ov, 1));
    return .{ .q = yq, .s = ys };
}

fn launchDown(
    op: u8,
    xq: mlx.mlx_array,
    xs: mlx.mlx_array,
    w: mlx.mlx_array,
    ws: mlx.mlx_array,
    tiles: mlx.mlx_array,
    tile_count: mlx.mlx_array,
    out: mlx.mlx_dtype,
    bm: c_int,
    s: mlx.mlx_stream,
) !mlx.mlx_array {
    const wsh = mlx.getShape(w);
    const n = wsh[1];
    const k = wsh[2];
    const pairs = mlx.getShape(xq)[0];
    const max_tiles = mlx.getShape(tiles)[0];

    const kern = try moeKernel(op, bm);
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ pairs, n }, 2, out));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "K", k));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "N", n));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", out));
    const n_tiles = @divExact(n, 64);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, 128 * n_tiles, max_tiles, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, 128, 1, 1));

    const ins = [_]mlx.mlx_array{ xq, xs, w, ws, tiles, tile_count };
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

/// Concurrent sorted Down GEMM over `I8-H64-B64F` inputs `(xq [pairs, K], xs [pairs, K/64])` and
/// `w [E, N, K]`, `ws [E, N]` -> `[pairs, N]` (`bf16`, `f16`, or `f32`). Caller frees the returned array.
pub fn downB64f(
    xq: mlx.mlx_array,
    xs: mlx.mlx_array,
    w: mlx.mlx_array,
    ws: mlx.mlx_array,
    tiles: mlx.mlx_array,
    tile_count: mlx.mlx_array,
    out: mlx.mlx_dtype,
    bm: c_int,
    s: mlx.mlx_stream,
) !mlx.mlx_array {
    if (refusalDownB64f(xq, xs, w, ws, tiles, tile_count, out, bm)) |why| {
        std.debug.print("turbonax: w8a8_gather.downB64f refused: {s}\n", .{why});
        return error.TurboNaxBadShape;
    }
    return launchDown(2, xq, xs, w, ws, tiles, tile_count, out, bm, s);
}

/// Concurrent sorted Down GEMM over RF inputs `(xq [pairs, K], xs [pairs])` and
/// `w [E, N, K]`, `ws [E, N]` -> `[pairs, N]` (`bf16`, `f16`, or `f32`). Caller frees the returned array.
pub fn downRf(
    xq: mlx.mlx_array,
    xs: mlx.mlx_array,
    w: mlx.mlx_array,
    ws: mlx.mlx_array,
    tiles: mlx.mlx_array,
    tile_count: mlx.mlx_array,
    out: mlx.mlx_dtype,
    bm: c_int,
    s: mlx.mlx_stream,
) !mlx.mlx_array {
    if (refusalDownRf(xq, xs, w, ws, tiles, tile_count, out, bm)) |why| {
        std.debug.print("turbonax: w8a8_gather.downRf refused: {s}\n", .{why});
        return error.TurboNaxBadShape;
    }
    return launchDown(3, xq, xs, w, ws, tiles, tile_count, out, bm, s);
}

// ── GPU Parity Tests ──

const turbonax = @import("../root.zig");
const arrays = @import("../arrays.zig");

fn fwht64InPlace(v: []f64) void {
    var stride: usize = 1;
    while (stride < 64) : (stride *= 2) {
        var i: usize = 0;
        while (i < 64) : (i += 2 * stride) {
            for (0..stride) |j| {
                const a = v[i + j];
                const b = v[i + j + stride];
                v[i + j] = a + b;
                v[i + j + stride] = a - b;
            }
        }
    }
    const inv_sqrt8: f64 = 1.0 / 8.0;
    for (v) |*x| x.* *= inv_sqrt8;
}

fn fillI8(buf: []i8, seed: u64) void {
    var st = seed | 1;
    for (buf) |*v| {
        st ^= st << 13;
        st ^= st >> 7;
        st ^= st << 17;
        const raw: i32 = @intCast((st >> 16) % 61);
        v.* = @intCast(raw - 30);
    }
}

fn fillScales(buf: []f32, lo: f32, span: f32, seed: u64) void {
    var st = seed | 1;
    for (buf) |*v| {
        st ^= st << 13;
        st ^= st >> 7;
        st ^= st << 17;
        const u = @as(f32, @floatFromInt(st & 0xffff)) / 65536.0;
        v.* = lo + u * span;
    }
}

fn buildSortedRouting(
    alloc: std.mem.Allocator,
    m_tok: usize,
    ksel: usize,
    e: usize,
    skewed: bool,
    seed: u64,
) !struct { sorted_ex: []u32, rmap: []u32 } {
    const pairs = m_tok * ksel;
    const raw = try alloc.alloc(struct { ex: u32, tok: u32 }, pairs);
    defer alloc.free(raw);
    var st = seed | 1;
    for (0..pairs) |i| {
        st ^= st << 13;
        st ^= st >> 7;
        st ^= st << 17;
        const ex: u32 = if (skewed and (i % 5 != 0))
            @intCast((st >> 8) % @min(e, 4))
        else
            @intCast((st >> 8) % e);
        raw[i] = .{ .ex = ex, .tok = @intCast(i / ksel) };
    }
    const Ctx = struct {
        fn less(_: void, a: @TypeOf(raw[0]), b: @TypeOf(raw[0])) bool {
            if (a.ex != b.ex) return a.ex < b.ex;
            return a.tok < b.tok;
        }
    };
    std.mem.sort(@TypeOf(raw[0]), raw, {}, Ctx.less);
    const sorted_ex = try alloc.alloc(u32, pairs);
    errdefer alloc.free(sorted_ex);
    const rmap = try alloc.alloc(u32, pairs);
    for (raw, 0..) |item, i| {
        sorted_ex[i] = item.ex;
        rmap[i] = item.tok;
    }
    return .{ .sorted_ex = sorted_ex, .rmap = rmap };
}

fn checkW8a8GatherCase(
    m_tok: usize,
    ksel: usize,
    e: usize,
    hidden: usize,
    inter: usize,
    bm: c_int,
    skewed: bool,
    out_dt: mlx.mlx_dtype,
    seed: u64,
    s: mlx.mlx_stream,
) !bool {
    const alloc = std.heap.c_allocator;
    const pairs = m_tok * ksel;
    const n_gu = 2 * inter;
    const nb_inter = inter / 64;

    const routing = try buildSortedRouting(alloc, m_tok, ksel, e, skewed, seed);
    defer alloc.free(routing.sorted_ex);
    defer alloc.free(routing.rmap);

    const xq_h = try alloc.alloc(i8, m_tok * hidden);
    defer alloc.free(xq_h);
    const xs_h = try alloc.alloc(f32, m_tok);
    defer alloc.free(xs_h);
    const wgu_h = try alloc.alloc(i8, e * n_gu * hidden);
    defer alloc.free(wgu_h);
    const wsgu_h = try alloc.alloc(f32, e * n_gu);
    defer alloc.free(wsgu_h);
    const wdn_f32_h = try alloc.alloc(f32, e * hidden * inter);
    defer alloc.free(wdn_f32_h);
    const aux_h = try alloc.alloc(f32, 4 + e);
    defer alloc.free(aux_h);

    fillI8(xq_h, seed + 1);
    fillScales(xs_h, 0.015, 0.02, seed + 2);
    fillI8(wgu_h, seed + 3);
    fillScales(wsgu_h, 0.008, 0.012, seed + 4);
    fillScales(wdn_f32_h, -0.5, 1.0, seed + 5);
    const limit: f32 = 7.0;
    aux_h[0] = 1.0 / limit;
    aux_h[1] = limit;
    aux_h[2] = 1.0 / limit;
    aux_h[3] = limit;
    fillScales(aux_h[4..], 0.8, 0.4, seed + 7);

    const xq = arrays.array(.i8, std.mem.sliceAsBytes(xq_h), m_tok, hidden);
    defer _ = mlx.mlx_array_free(xq);
    const xs = mlx.mlx_array_new_data(xs_h.ptr, &[_]c_int{@intCast(m_tok)}, 1, .float32);
    defer _ = mlx.mlx_array_free(xs);
    const wgu = mlx.mlx_array_new_data(wgu_h.ptr, &[_]c_int{ @intCast(e), @intCast(n_gu), @intCast(hidden) }, 3, .int8);
    defer _ = mlx.mlx_array_free(wgu);
    const wsgu = mlx.mlx_array_new_data(wsgu_h.ptr, &[_]c_int{ @intCast(e), @intCast(n_gu) }, 2, .float32);
    defer _ = mlx.mlx_array_free(wsgu);
    const wdn_2d = mlx.mlx_array_new_data(wdn_f32_h.ptr, &[_]c_int{ @intCast(e * hidden), @intCast(inter) }, 2, .float32);
    defer _ = mlx.mlx_array_free(wdn_2d);
    var wdn_qi = try turbonax.quantizeI8(wdn_2d, .{ .h = 64, .scale = .row }, .w, s);
    defer wdn_qi.deinit();
    var wdn = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(wdn);
    try mlx.check(mlx.mlx_reshape(&wdn, wdn_qi.q, &[_]c_int{ @intCast(e), @intCast(hidden), @intCast(inter) }, 3, s));
    var wsdn = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(wsdn);
    try mlx.check(mlx.mlx_reshape(&wsdn, wdn_qi.s, &[_]c_int{ @intCast(e), @intCast(hidden) }, 2, s));
    const sorted_ex = mlx.mlx_array_new_data(routing.sorted_ex.ptr, &[_]c_int{@intCast(pairs)}, 1, .uint32);
    defer _ = mlx.mlx_array_free(sorted_ex);
    const rmap = mlx.mlx_array_new_data(routing.rmap.ptr, &[_]c_int{@intCast(pairs)}, 1, .uint32);
    defer _ = mlx.mlx_array_free(rmap);
    const aux = mlx.mlx_array_new_data(aux_h.ptr, &[_]c_int{@intCast(4 + e)}, 1, .float32);
    defer _ = mlx.mlx_array_free(aux);

    var sc = try scanTiles(sorted_ex, @intCast(e), bm, s);
    defer sc.deinit();
    var gu = try gateUpSwigluB64f(xq, xs, wgu, wsgu, sc.tiles, sc.count, rmap, aux, bm, s);
    defer gu.deinit();
    const dn = try downB64f(gu.q, gu.s, wdn, wsdn, sc.tiles, sc.count, out_dt, bm, s);
    defer _ = mlx.mlx_array_free(dn);

    try mlx.check(mlx.mlx_array_eval(gu.q));
    try mlx.check(mlx.mlx_array_eval(gu.s));
    try mlx.check(mlx.mlx_array_eval(dn));

    // Dequantize GPU intermediate H64-B64F -> f64 (inverse: FWHT-64 then splitmix64 signs).
    var guq32 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(guq32);
    try mlx.check(mlx.mlx_astype(&guq32, gu.q, .int32, s));
    try mlx.check(mlx.mlx_array_eval(guq32));
    const got_yq = (mlx.mlx_array_data_int32(guq32) orelse return error.NoHostData)[0 .. pairs * inter];
    const got_ys = (mlx.mlx_array_data_float32(gu.s) orelse return error.NoHostData)[0 .. pairs * nb_inter];

    var wdnq32 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(wdnq32);
    try mlx.check(mlx.mlx_astype(&wdnq32, wdn_qi.q, .int32, s));
    try mlx.check(mlx.mlx_array_eval(wdnq32));
    try mlx.check(mlx.mlx_array_eval(wdn_qi.s));
    const wdn_q_h = (mlx.mlx_array_data_int32(wdnq32) orelse return error.NoHostData)[0 .. e * hidden * inter];
    const wsdn_q_h = (mlx.mlx_array_data_float32(wdn_qi.s) orelse return error.NoHostData)[0 .. e * hidden];

    var gu_err_sq: f64 = 0;
    var gu_ref_sq: f64 = 0;
    var gu_max_abs: f64 = 0;
    var dn_err_sq: f64 = 0;
    var dn_ref_sq: f64 = 0;
    var dn_max_abs: f64 = 0;
    var e2e_err_sq: f64 = 0;
    var e2e_ref_sq: f64 = 0;
    var e2e_max_abs: f64 = 0;

    const act_f64 = try alloc.alloc(f64, inter);
    defer alloc.free(act_f64);
    const got_act_blk = try alloc.alloc(f64, 64);
    defer alloc.free(got_act_blk);

    for (0..pairs) |p| {
        const ex = routing.sorted_ex[p];
        const tok = routing.rmap[p];
        const esc: f64 = aux_h[4 + ex];
        const xrow = xq_h[tok * hidden ..][0..hidden];
        const x_sc: f64 = xs_h[tok];

        for (0..nb_inter) |b| {
            for (0..64) |j| {
                const gc = b * 128 + j * 2;
                const wg = wgu_h[(ex * n_gu + gc) * hidden ..][0..hidden];
                const wu = wgu_h[(ex * n_gu + gc + 1) * hidden ..][0..hidden];
                var dot_g: i64 = 0;
                var dot_u: i64 = 0;
                for (0..hidden) |k_i| {
                    dot_g += @as(i64, xrow[k_i]) * @as(i64, wg[k_i]);
                    dot_u += @as(i64, xrow[k_i]) * @as(i64, wu[k_i]);
                }
                const g_val = @as(f64, @floatFromInt(dot_g)) * x_sc * @as(f64, wsgu_h[ex * n_gu + gc]) * esc;
                const u_val = @as(f64, @floatFromInt(dot_u)) * x_sc * @as(f64, wsgu_h[ex * n_gu + gc + 1]) * esc;
                const g_cap = std.math.tanh(g_val * aux_h[0]) * aux_h[1];
                const u_cap = std.math.tanh(u_val * aux_h[2]) * aux_h[3];
                const act_v = (g_cap * u_cap) / (1.0 + @exp(-g_val));
                act_f64[b * 64 + j] = act_v;
                got_act_blk[j] = @as(f64, @floatFromInt(got_yq[p * inter + b * 64 + j])) * @as(f64, got_ys[p * nb_inter + b]);
            }
            fwht64InPlace(got_act_blk);
            for (0..64) |j| {
                const want = act_f64[b * 64 + j];
                const got = got_act_blk[j] * @as(f64, bf64.sign(b * 64 + j));
                const diff = @abs(got - want);
                gu_err_sq += diff * diff;
                gu_ref_sq += want * want;
                if (diff > gu_max_abs) gu_max_abs = diff;
            }
        }

        // Verify downB64f against exact f64 reference applied to GPU's quantized (gu.q, gu.s)
        // AND end-to-end against unrotated f64 truth (act_f64 @ wdn_f32_h) with signed H64 Down weights.
        for (0..hidden) |col| {
            const wrow_q = wdn_q_h[(ex * hidden + col) * inter ..][0..inter];
            const wrow_f = wdn_f32_h[(ex * hidden + col) * inter ..][0..inter];
            const w_sc: f64 = wsdn_q_h[ex * hidden + col];
            var ref_y: f64 = 0;
            for (0..nb_inter) |b| {
                var blk_dot: i64 = 0;
                for (0..64) |j| {
                    blk_dot += @as(i64, got_yq[p * inter + b * 64 + j]) * @as(i64, wrow_q[b * 64 + j]);
                }
                ref_y += @as(f64, @floatFromInt(blk_dot)) * @as(f64, got_ys[p * nb_inter + b]) * w_sc;
            }
            const want_dn = arrays.roundTo(out_dt, @floatCast(ref_y));
            const got_dn = arrays.outAt(dn, out_dt, p * hidden + col);
            const diff = @abs(got_dn - want_dn);
            dn_err_sq += diff * diff;
            dn_ref_sq += want_dn * want_dn;
            if (diff > dn_max_abs) dn_max_abs = diff;

            var e2e_y: f64 = 0;
            for (0..inter) |k_i| {
                e2e_y += act_f64[k_i] * @as(f64, wrow_f[k_i]);
            }
            const e2e_diff = @abs(got_dn - e2e_y);
            e2e_err_sq += e2e_diff * e2e_diff;
            e2e_ref_sq += e2e_y * e2e_y;
            if (e2e_diff > e2e_max_abs) e2e_max_abs = e2e_diff;
        }
    }

    // Also test downRf on a single BM case using constant per-row scale xs[:, 0].
    var rf_rel_l2: f64 = 0;
    {
        const xs_1d_h = try alloc.alloc(f32, pairs);
        defer alloc.free(xs_1d_h);
        for (0..pairs) |p| xs_1d_h[p] = got_ys[p * nb_inter];
        const xs_1d = mlx.mlx_array_new_data(xs_1d_h.ptr, &[_]c_int{@intCast(pairs)}, 1, .float32);
        defer _ = mlx.mlx_array_free(xs_1d);
        const dn_rf = try downRf(gu.q, xs_1d, wdn, wsdn, sc.tiles, sc.count, out_dt, bm, s);
        defer _ = mlx.mlx_array_free(dn_rf);
        try mlx.check(mlx.mlx_array_eval(dn_rf));

        var rf_e2: f64 = 0;
        var rf_r2: f64 = 0;
        for (0..pairs) |p| {
            const ex = routing.sorted_ex[p];
            for (0..hidden) |col| {
                const wrow_q = wdn_q_h[(ex * hidden + col) * inter ..][0..inter];
                var dot: i64 = 0;
                for (0..inter) |k_i| dot += @as(i64, got_yq[p * inter + k_i]) * @as(i64, wrow_q[k_i]);
                const want = arrays.roundTo(out_dt, @floatCast(@as(f64, @floatFromInt(dot)) * @as(f64, xs_1d_h[p]) * @as(f64, wsdn_q_h[ex * hidden + col])));
                const got = arrays.outAt(dn_rf, out_dt, p * hidden + col);
                const d = got - want;
                rf_e2 += d * d;
                rf_r2 += want * want;
            }
        }
        rf_rel_l2 = if (rf_r2 > 0) @sqrt(rf_e2 / rf_r2) else @sqrt(rf_e2);
    }

    const gu_rel = if (gu_ref_sq > 0) @sqrt(gu_err_sq / gu_ref_sq) else @sqrt(gu_err_sq);
    const dn_rel = if (dn_ref_sq > 0) @sqrt(dn_err_sq / dn_ref_sq) else @sqrt(dn_err_sq);
    const e2e_rel = if (e2e_ref_sq > 0) @sqrt(e2e_err_sq / e2e_ref_sq) else @sqrt(e2e_err_sq);
    const dn_tol: f64 = if (out_dt == .bfloat16) 1e-2 else if (out_dt == .float16) 2e-3 else 1e-4;
    const pass = (gu_rel < 0.03) and (dn_rel < dn_tol) and (e2e_rel < 2e-2) and (rf_rel_l2 < dn_tol);
    const out_name = if (out_dt == .bfloat16) "bf16" else if (out_dt == .float16) "f16" else "f32";
    std.debug.print(
        "gpu-nax w8a8_gather M={d} KSEL={d} E={d} BM={d} skew={} out={s}: gu_rel={e:.3} e2e_rel={e:.3} e2e_max={e:.3} dn_rel={e:.3} dn_max={e:.3} rf_rel={e:.3} -> {s}\n",
        .{ m_tok, ksel, e, bm, skewed, out_name, gu_rel, e2e_rel, e2e_max_abs, dn_rel, dn_max_abs, rf_rel_l2, if (pass) "ok" else "FAIL" },
    );
    return pass;
}

fn checkW8a8GatherPlantsAndRefusals(s: mlx.mlx_stream) !bool {
    const alloc = std.heap.c_allocator;
    var ok = true;

    // Planted control: shift rmap by 1 -> Gate+Up output must diverge sharply.
    const m_tok: usize = 8;
    const ksel: usize = 4;
    const pairs = m_tok * ksel;
    const e: usize = 8;
    const hidden: usize = 256;
    const inter: usize = 128;

    const routing = try buildSortedRouting(alloc, m_tok, ksel, e, true, 0xCAFE);
    defer alloc.free(routing.sorted_ex);
    defer alloc.free(routing.rmap);
    const rmap_bad = try alloc.alloc(u32, pairs);
    defer alloc.free(rmap_bad);
    @memcpy(rmap_bad, routing.rmap);
    for (rmap_bad) |*v| v.* = (v.* + 1) % @as(u32, @intCast(m_tok));

    const xq_h = try alloc.alloc(i8, m_tok * hidden);
    defer alloc.free(xq_h);
    const xs_h = try alloc.alloc(f32, m_tok);
    defer alloc.free(xs_h);
    const wgu_h = try alloc.alloc(i8, e * 2 * inter * hidden);
    defer alloc.free(wgu_h);
    const wsgu_h = try alloc.alloc(f32, e * 2 * inter);
    defer alloc.free(wsgu_h);
    const aux_h = try alloc.alloc(f32, 4 + e);
    defer alloc.free(aux_h);
    fillI8(xq_h, 0x1111);
    fillScales(xs_h, 0.02, 0.01, 0x2222);
    fillI8(wgu_h, 0x3333);
    fillScales(wsgu_h, 0.01, 0.01, 0x4444);
    @memset(aux_h, 1.0);
    aux_h[0] = 0.0; // test uncapped path too!
    aux_h[2] = 0.0;

    const xq = arrays.array(.i8, std.mem.sliceAsBytes(xq_h), m_tok, hidden);
    defer _ = mlx.mlx_array_free(xq);
    const xs = mlx.mlx_array_new_data(xs_h.ptr, &[_]c_int{@intCast(m_tok)}, 1, .float32);
    defer _ = mlx.mlx_array_free(xs);
    const wgu = mlx.mlx_array_new_data(wgu_h.ptr, &[_]c_int{ @intCast(e), @intCast(2 * inter), @intCast(hidden) }, 3, .int8);
    defer _ = mlx.mlx_array_free(wgu);
    const wsgu = mlx.mlx_array_new_data(wsgu_h.ptr, &[_]c_int{ @intCast(e), @intCast(2 * inter) }, 2, .float32);
    defer _ = mlx.mlx_array_free(wsgu);
    const sorted_ex = mlx.mlx_array_new_data(routing.sorted_ex.ptr, &[_]c_int{@intCast(pairs)}, 1, .uint32);
    defer _ = mlx.mlx_array_free(sorted_ex);
    const rmap_good = mlx.mlx_array_new_data(routing.rmap.ptr, &[_]c_int{@intCast(pairs)}, 1, .uint32);
    defer _ = mlx.mlx_array_free(rmap_good);
    const rmap_shift = mlx.mlx_array_new_data(rmap_bad.ptr, &[_]c_int{@intCast(pairs)}, 1, .uint32);
    defer _ = mlx.mlx_array_free(rmap_shift);
    const aux = mlx.mlx_array_new_data(aux_h.ptr, &[_]c_int{@intCast(4 + e)}, 1, .float32);
    defer _ = mlx.mlx_array_free(aux);

    var sc = try scanTiles(sorted_ex, @intCast(e), 16, s);
    defer sc.deinit();
    var gu1 = try gateUpSwigluB64f(xq, xs, wgu, wsgu, sc.tiles, sc.count, rmap_good, aux, 16, s);
    defer gu1.deinit();
    var gu2 = try gateUpSwigluB64f(xq, xs, wgu, wsgu, sc.tiles, sc.count, rmap_shift, aux, 16, s);
    defer gu2.deinit();

    var q1_32 = mlx.mlx_array_new();
    var q2_32 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(q1_32);
    defer _ = mlx.mlx_array_free(q2_32);
    try mlx.check(mlx.mlx_astype(&q1_32, gu1.q, .int32, s));
    try mlx.check(mlx.mlx_astype(&q2_32, gu2.q, .int32, s));
    try mlx.check(mlx.mlx_array_eval(q1_32));
    try mlx.check(mlx.mlx_array_eval(q2_32));
    const p1 = (mlx.mlx_array_data_int32(q1_32) orelse return error.NoHostData)[0 .. pairs * inter];
    const p2 = (mlx.mlx_array_data_int32(q2_32) orelse return error.NoHostData)[0 .. pairs * inter];
    var diffs: usize = 0;
    for (p1, p2) |a, b| diffs += @intFromBool(a != b);
    ok = ok and (diffs * 2 > pairs * inter);

    // Refusals
    ok = ok and (refusalScanTiles(sorted_ex, 128, 24) != null);
    ok = ok and (refusalScanTiles(sorted_ex, 0, 16) != null);
    ok = ok and (refusalScanTiles(sorted_ex, 128, 16) == null);
    ok = ok and (refusalGateUpSwigluB64f(xq, xs, wgu, wsgu, sc.tiles, sc.count, rmap_good, aux, 24) != null);
    ok = ok and (refusalGateUpSwigluB64f(xq, xs, wgu, wsgu, sc.tiles, sc.count, rmap_good, aux, 16) == null);
    ok = ok and (refusalDownRf(xq, xs, wgu, wsgu, sc.tiles, sc.count, .int32, 16) != null);
    return ok;
}

pub fn correctness() !void {
    if (!sdk.mlx_device.naxAvailable()) return error.SkipZigTest;
    mlx.mlx_set_error_handler(errHandler, null, null);
    const s = mlx.mlx_default_gpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);

    var ok = true;
    const cases = [_]struct { m: usize, ksel: usize, e: usize, hidden: usize, inter: usize, bm: c_int, skew: bool, out: mlx.mlx_dtype }{
        .{ .m = 1, .ksel = 1, .e = 4, .hidden = 256, .inter = 128, .bm = 16, .skew = false, .out = .bfloat16 },
        .{ .m = 1, .ksel = 1, .e = 4, .hidden = 256, .inter = 128, .bm = 32, .skew = false, .out = .float32 },
        .{ .m = 1, .ksel = 1, .e = 4, .hidden = 320, .inter = 128, .bm = 64, .skew = false, .out = .float16 },
        .{ .m = 8, .ksel = 8, .e = 16, .hidden = 256, .inter = 128, .bm = 16, .skew = false, .out = .bfloat16 },
        .{ .m = 8, .ksel = 8, .e = 16, .hidden = 256, .inter = 128, .bm = 16, .skew = true, .out = .float32 },
        .{ .m = 32, .ksel = 8, .e = 32, .hidden = 320, .inter = 192, .bm = 32, .skew = false, .out = .float16 },
        .{ .m = 32, .ksel = 8, .e = 32, .hidden = 256, .inter = 192, .bm = 16, .skew = false, .out = .bfloat16 },
        .{ .m = 32, .ksel = 8, .e = 32, .hidden = 256, .inter = 192, .bm = 16, .skew = true, .out = .float32 },
        .{ .m = 64, .ksel = 8, .e = 32, .hidden = 384, .inter = 128, .bm = 16, .skew = false, .out = .bfloat16 },
        .{ .m = 64, .ksel = 8, .e = 32, .hidden = 384, .inter = 128, .bm = 32, .skew = true, .out = .float32 },
        .{ .m = 64, .ksel = 8, .e = 16, .hidden = 320, .inter = 128, .bm = 64, .skew = true, .out = .float16 },
        .{ .m = 64, .ksel = 8, .e = 16, .hidden = 256, .inter = 128, .bm = 64, .skew = true, .out = .bfloat16 },
    };
    for (cases, 0..) |c, i| {
        ok = (try checkW8a8GatherCase(c.m, c.ksel, c.e, c.hidden, c.inter, c.bm, c.skew, c.out, 0x8800 + i * 37, s)) and ok;
    }
    ok = (try checkW8a8GatherPlantsAndRefusals(s)) and ok;
    if (cachedMoeBmOverride() == null) {
        try std.testing.expect(recommendBm(64, 128) == 16);
        try std.testing.expect(recommendBm(256, 128) == 16);
        try std.testing.expect(recommendBm(512, 128) == 16);
        try std.testing.expect(recommendBm(16384, 128) == 64);
    }

    std.debug.print("gpu-nax w8a8_gather: scanTiles + gateUpSwigluB64f + downB64f + downRf (BM=16/32/64, uniform+skew, M=8/32/64) -> {s}\n", .{
        if (ok) "ok" else "FAIL",
    });
    try std.testing.expect(ok);
}

fn errHandler(text: [*:0]const u8, _: ?*anyopaque) callconv(.c) void {
    std.debug.print("[mlx] {s}\n", .{std.mem.span(text)});
}
