//! TurboNAX: GEMMs on the matrix units of Apple's M5-class GPUs ("NAX": Metal's `matmul2d` tensor ops). The dense
//! GEMMs take a kernel config a shape and machine (src/tune.zig); `gather` holds the gathered GEMMs of mixture-of-experts
//! layers, every format (src/gather/); `w8a8` the int8 tile GEMM of mlx-serve's W8A8 linears (src/w8a8/); `mlx_gemm`
//! MLX's own fused NAX GEMM at a tile of the caller's, with MLX's words (src/mlx_gemm/). The dense entry points,
//! all y = x . w^T with the weight stored [N, K]:
//!
//!   - `gemmI8`: int8 x int8, the sums in int32 (exact), each output scaled once: y[m, n] = T(float(sum) * xs[m] *
//!     ws[n]) in that order, with one f32 scale an x row (`xs` [M]) and a w row (`ws` [N]) (`I8-H256-RF`, `HINT8-RF`).
//!   - `gemmBf16`: bf16 x bf16, the sums in f32, y = T(sum).
//!   - `gemmI8Block`: int8 x int8 with an f32 fold every K-block of 32, 64, 128 or 256 (`HINT8` = `I8-H256-B256F` for
//!     K > 256 when 256 | K; docs/int8-formats.md's `B` and `B/R` folds), on gemm.metal's cooperative tile (config mode
//!     2) or w8a8_fold.metal's per-SIMD-group MMAs (mode 3; N a multiple of 64).
//!
//! T is bf16, f16 or f32. M is any row count (one pipeline serves every M); N is any width; K is a multiple of 64.
//! The arrays are MLX arrays and the launch is an MLX custom Metal kernel on the caller's stream.
//!
//! Imports: `sdk`, from the consumer: `sdk.mlx` (mlx-c's bindings, shaped as mlx-serve's `mlx/ffi.zig` declares
//! them, with `check` and `getShape`) and `sdk.mlx_device.naxAvailable()`; `gather` also reads `sdk.log` and
//! `sdk.nax_host` (the consumer's fp4/fp8 scale decode, its bf16 sigmoid table, MLX's steel headers, and for the tests
//! its SwiGLU references; mlx-serve's `src/sdk/nax_host.zig`). mlx-serve's plugin kit root has all of them, so a plugin passes the
//! kit's root module as `sdk`.

const std = @import("std");
const sdk = @import("sdk");
const mlx = sdk.mlx;
const sources = @import("sources.zig");

pub const tune = @import("tune.zig");
pub const host = @import("host.zig");
pub const arrays = @import("arrays.zig");
pub const suite = @import("suite.zig");
/// Batched bf16 GEMMs over strided views, the batches on the grid's z (src/batched/).
pub const batched = @import("batched/batched.zig");
/// The batched GEMM against float64 through a consumer's views, with planted controls (src/batched/).
pub const batched_f64 = @import("batched/batched_f64.zig");
pub const gather = @import("gather/gather.zig");
/// The gathers' float64-reference tests, with their plants (src/gather/reference.zig).
pub const gather_f64 = @import("gather/reference.zig");
pub const w8a8 = @import("w8a8/w8a8.zig");
/// Native HINT8 decode GEMV (`M = 1..16`, DRAM-bandwidth optimal) (src/w8a8/hint8_gemv.zig).
pub const hint8_gemv = @import("w8a8/hint8_gemv.zig");
/// The int8 GEMM formats of docs/int8-formats.md on the host, to the bit (`HINT8`, names, the H<h> rotation, the F
/// quantizer, the R, B and B/R folds, the arm list), and their float64 study with planted controls (src/w8a8/).
pub const w8a8_block_f64 = @import("w8a8/w8a8_block_f64.zig");
/// MLX's fused NAX GEMM at a tile of the caller's, with MLX's words (src/mlx_gemm/).
pub const mlx_gemm = @import("mlx_gemm/mlx_gemm.zig");
/// The 32-column GEMM (src/narrow/).
pub const narrow = @import("narrow/narrow.zig");
/// The gathers against float64 at DeepSeek-V4.1's served shapes in both fp4 formats (NVFP4 with per-expert scales, MXFP4), with planted controls (src/gather/).
pub const gather_fp4_f64 = @import("gather/reference_fp4.zig");
/// The int8 attention against float64 over its own codes, with planted controls (src/dit/).
pub const int8_attn_f64 = @import("dit/int8_attn_f64.zig");
/// The NAX prefill attention against float64, with planted controls (src/attention/).
pub const nax_attention_f64 = @import("attention/nax_attention_f64.zig");
/// The lane decode attention against float64, with planted controls (src/attention/).
pub const lane_attn_f64 = @import("attention/lane_attn_f64.zig");
/// The 32-column GEMM against float64, with planted controls (src/narrow/).
pub const narrow_f64 = @import("narrow/narrow_f64.zig");
/// MLX's fused NAX GEMM against float64, with planted controls (src/mlx_gemm/).
pub const mlx_gemm_f64 = @import("mlx_gemm/mlx_gemm_f64.zig");
/// The verify GEMM's NAX m16 tile against float64, with planted controls (src/linear/).
pub const vqmm_nax_f64 = @import("linear/vqmm_nax_f64.zig");
/// The lane GEMM against float64, with planted controls (src/qmm/).
pub const lane_qmm_f64 = @import("qmm/lane_qmm_f64.zig");
/// The gathered MoE GEMM and fused gate+up on the matrix units over a consumer's weight-row decoder (GGUF's gather_nax) (src/decoded_gather/).
pub const decoded_gather = @import("decoded_gather/decoded_gather.zig");
/// Packed-KV (affine 4/8-bit) attention through matmul2d, t_q 1..8, head dim 256 (src/attention/).
pub const qkv_mpp = @import("attention/qkv_mpp.zig");
/// The NAX prefill attention (q/k 192 or 128, v 128; hd-256 int8 QK), MLX's steel attention by way of oMLX (src/attention/).
pub const nax_attention = @import("attention/nax_attention.zig");
/// The media DiTs' int8 attention, SageAttention's recipe (src/dit/).
pub const int8_attn = @import("dit/int8_attn.zig");
/// Decode attention with the one-row step's bits on every row (src/attention/).
pub const lane_attn = @import("attention/lane_attn.zig");
/// The opt-in, lossy int8-activation prefill of 2-bit Prism packs (src/qmm/).
pub const qmm_int8 = @import("qmm/qmm_int8.zig");
/// The row-exact lane GEMM (4, 5, 6 and 8 bits, 1 to 128 rows, the tiled weight's prompt and int8 prefill) (src/qmm/).
pub const lane_qmm = @import("qmm/lane_qmm.zig");
/// The verify GEMM's NAX m16 tile over affine banks (src/linear/).
pub const vqmm_nax = @import("linear/vqmm_nax.zig");
/// The 2-bit few-row NAX GEMM of Prism packs at verify widths 6 to 16 (src/qmm/).
pub const qmv_nax2 = @import("qmm/qmv_nax2.zig");
/// The MPP layout test: every launched (descriptor, simdgroups, types) against this OS's MPP map (src/mpp.metal's rule).
pub const mpp_layout = @import("mpp_layout.zig");

pub const Kind = tune.Kind;
pub const Config = tune.Config;

/// The canonical HINT8 format at layer width `k`: 256-block integer quantization (or layer width when K <= 256) with
/// Hadamard rotation (`I8-H256-B256F` when K > 256 and 256 | K; `I8-H<K>-RF` when K <= 256; `I8-H<b>-B<b>F` at the
/// largest power-of-two b <= 256 dividing K otherwise).
pub fn hint8Format(k: usize) ?w8a8_block_f64.Format {
    return w8a8_block_f64.Format.hint8(k);
}

/// The deepest K taken: 65536 x 128^2 = 2^30, so no int32 sum can overflow, whatever the int8 values.
pub const max_k: c_int = 65536;

/// Whether this machine has the matrix units these kernels are written for (the consumer's gate).
pub fn nax() bool {
    return sdk.mlx_device.naxAvailable();
}

var g_arch_mu: std.c.pthread_mutex_t = .{};
var arch_buf: [128]u8 = undefined;
var arch_len: ?usize = null;

/// The machine key of the tuning table: the GPU architecture string MLX reports ("" when it reports none).
pub fn machine() []const u8 {
    _ = std.c.pthread_mutex_lock(&g_arch_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_arch_mu);
    if (arch_len) |n| return arch_buf[0..n];
    arch_len = 0;
    var dev = mlx.mlx_device{ .ctx = null };
    if (mlx.mlx_get_default_device(&dev) != 0) return "";
    defer _ = mlx.mlx_device_free(dev);
    var info = mlx.mlx_device_info_new();
    defer _ = mlx.mlx_device_info_free(info);
    if (mlx.mlx_device_info_get(&info, dev) != 0) return "";
    var cstr: [*:0]const u8 = undefined;
    if (mlx.mlx_device_info_get_string(&cstr, info, "architecture") != 0) return "";
    const a = std.mem.span(cstr);
    if (a.len > arch_buf.len) return "";
    @memcpy(arch_buf[0..a.len], a);
    arch_len = a.len;
    return arch_buf[0..a.len];
}

/// The config `gemmI8` / `gemmBf16` take for this machine and shape.
pub fn configFor(kind: Kind, m: c_int, n: c_int, k: c_int) Config {
    return tune.pick(&tune.rows, machine(), kind, m, n, k);
}

/// y[M, N] = T(float(sum_k xq[m, k] * wq[n, k]) * xs[m] * ws[n]): `xq` int8 [M, K], `xs` f32 [M], `wq` int8 [N, K],
/// `ws` f32 [N]; `out` bf16, f16 or f32.
pub fn gemmI8(xq: mlx.mlx_array, xs: mlx.mlx_array, wq: mlx.mlx_array, ws: mlx.mlx_array, out: mlx.mlx_dtype, s: mlx.mlx_stream) !mlx.mlx_array {
    const d = try dims(xq, wq);
    return gemmWith(.int8, configFor(.int8, d.m, d.n, d.k), xq, wq, xs, ws, out, s);
}

/// Why `gemmI8Multi3` refuses a call, or null when it takes it.
pub fn refusalGemmI8Multi3(
    xq0: mlx.mlx_array,
    xs0: mlx.mlx_array,
    xq1: mlx.mlx_array,
    xs1: mlx.mlx_array,
    xq2: mlx.mlx_array,
    xs2: mlx.mlx_array,
    wq: mlx.mlx_array,
    ws: mlx.mlx_array,
    n_split0: c_int,
    n_split1: c_int,
    out: mlx.mlx_dtype,
) ?[]const u8 {
    const d = dims(xq0, wq) catch return "xq0..2 and wq must be [M, K] and [N, K]";
    const s1 = mlx.getShape(xq1);
    const s2 = mlx.getShape(xq2);
    if (s1.len != 2 or s2.len != 2 or s1[0] != d.m or s1[1] != d.k or s2[0] != d.m or s2[1] != d.k) {
        return "xq0, xq1, xq2 shapes must match [M, K]";
    }
    if (d.m < 1 or d.n < 1) return "M and N must be at least 1";
    if (d.k < 64 or @rem(d.k, 64) != 0 or d.k > max_k) return "K must be a multiple of 64 from 64 to 65536";
    if (n_split0 < 0 or n_split1 < n_split0 or n_split1 > d.n) return "invalid n_split0 / n_split1 split";
    if (out != .bfloat16 and out != .float16 and out != .float32) return "the output must be bf16, f16 or f32";
    if (mlx.mlx_array_dtype(xq0) != .int8 or mlx.mlx_array_dtype(xq1) != .int8 or mlx.mlx_array_dtype(xq2) != .int8 or mlx.mlx_array_dtype(wq) != .int8) {
        return "xq0..2 and wq must be int8";
    }
    if (mlx.mlx_array_dtype(xs0) != .float32 or mlx.mlx_array_dtype(xs1) != .float32 or mlx.mlx_array_dtype(xs2) != .float32 or mlx.mlx_array_dtype(ws) != .float32) {
        return "xs0..2 and ws must be f32";
    }
    const ss0 = mlx.getShape(xs0);
    const ss1 = mlx.getShape(xs1);
    const ss2 = mlx.getShape(xs2);
    const ssw = mlx.getShape(ws);
    if (ss0.len != 1 or ss1.len != 1 or ss2.len != 1 or ssw.len != 1 or ss0[0] != d.m or ss1[0] != d.m or ss2[0] != d.m or ssw[0] != d.n) {
        return "xs0..2 must be [M] and ws [N]";
    }
    return null;
}

fn gemmI8Multi3Fallback(
    xq0: mlx.mlx_array,
    xs0: mlx.mlx_array,
    xq1: mlx.mlx_array,
    xs1: mlx.mlx_array,
    xq2: mlx.mlx_array,
    xs2: mlx.mlx_array,
    wq: mlx.mlx_array,
    ws: mlx.mlx_array,
    n_split0: c_int,
    n_split1: c_int,
    _: c_int,
    n: c_int,
    k: c_int,
    out: mlx.mlx_dtype,
    s: mlx.mlx_stream,
) !mlx.mlx_array {
    const xqs = [3]mlx.mlx_array{ xq0, xq1, xq2 };
    const xss = [3]mlx.mlx_array{ xs0, xs1, xs2 };
    const bounds = [4]c_int{ 0, n_split0, n_split1, n };
    var parts: [3]mlx.mlx_array = undefined;
    var count: usize = 0;
    errdefer for (0..count) |pi| {
        _ = mlx.mlx_array_free(parts[pi]);
    };
    for (0..3) |i| {
        const lo = bounds[i];
        const hi = bounds[i + 1];
        if (hi <= lo) continue;
        var w_s = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(w_s);
        try mlx.check(mlx.mlx_slice(&w_s, wq, &[_]c_int{ lo, 0 }, 2, &[_]c_int{ hi, k }, 2, &[_]c_int{ 1, 1 }, 2, s));
        var ws_s = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(ws_s);
        try mlx.check(mlx.mlx_slice(&ws_s, ws, &[_]c_int{lo}, 1, &[_]c_int{hi}, 1, &[_]c_int{1}, 1, s));
        parts[count] = try gemmI8(xqs[i], xss[i], w_s, ws_s, out, s);
        count += 1;
    }
    if (count == 1) return parts[0];
    defer for (0..count) |pi| {
        _ = mlx.mlx_array_free(parts[pi]);
    };
    const vec = mlx.mlx_vector_array_new_data(&parts, count);
    defer _ = mlx.mlx_vector_array_free(vec);
    var res = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_concatenate_axis(&res, vec, 1, s));
    return res;
}

/// Multi-input dense INT8xINT8 NAX GEMM over `(xq0, xs0)` for `[0, n_split0)`, `(xq1, xs1)` for `[n_split0, n_split1)`,
/// and `(xq2, xs2)` for `[n_split1, N)`. Uses cooperative `MODE 0` `BN=64` NAX tiles when splits align to `BN`,
/// falling back cleanly to sliced `gemmI8` + axis-1 concat otherwise. Caller frees the returned `[M, N]` array.
pub fn gemmI8Multi3(
    xq0: mlx.mlx_array,
    xs0: mlx.mlx_array,
    xq1: mlx.mlx_array,
    xs1: mlx.mlx_array,
    xq2: mlx.mlx_array,
    xs2: mlx.mlx_array,
    wq: mlx.mlx_array,
    ws: mlx.mlx_array,
    n_split0: c_int,
    n_split1: c_int,
    out: mlx.mlx_dtype,
    s: mlx.mlx_stream,
) !mlx.mlx_array {
    if (refusalGemmI8Multi3(xq0, xs0, xq1, xs1, xq2, xs2, wq, ws, n_split0, n_split1, out)) |why| {
        std.debug.print("turbonax: gemmI8Multi3 refused: {s}\n", .{why});
        return error.TurboNaxBadShape;
    }
    const d = try dims(xq0, wq);
    var cfg = configFor(.int8, d.m, d.n, d.k);
    if (cfg.mode != 0 or cfg.split != 1 or @rem(n_split0, cfg.bn) != 0 or @rem(n_split1, cfg.bn) != 0) {
        if (@rem(n_split0, 64) == 0 and @rem(n_split1, 64) == 0) {
            cfg = if (d.m <= 512)
                .{ .mode = 0, .bm = 128, .bn = 64, .nsg = 8, .bk = 64, .swz = 3, .two = false, .split = 1 }
            else
                .{ .mode = 0, .bm = 256, .bn = 64, .nsg = 8, .bk = 64, .swz = 3, .two = false, .split = 1 };
        } else {
            return gemmI8Multi3Fallback(xq0, xs0, xq1, xs1, xq2, xs2, wq, ws, n_split0, n_split1, d.m, d.n, d.k, out, s);
        }
    }
    if (threadgroups(cfg, d.m, d.n) * cfg.nsg * 32 > std.math.maxInt(c_int)) return error.TurboNaxBadShape;
    const kern = try kernelForMulti3(.int8, cfg, true);
    const c = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(c);
    const osh = [_]c_int{ d.m, d.n };
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &osh, osh.len, out));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, @intCast(threadgroups(cfg, d.m, d.n) * cfg.nsg * 32), 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, cfg.nsg * 32, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "N", d.n));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "K", d.k));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "N_SPLIT0", n_split0));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "N_SPLIT1", n_split1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "T", out));
    const ins = [_]mlx.mlx_array{ xq0, xq1, xq2, wq, xs0, xs1, xs2, ws };
    const iv = mlx.mlx_vector_array_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, kern, iv, c, s));
    var y = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_vector_array_get(&y, ov, 0));
    return y;
}

/// Configurable CTA-swizzled dense INT8 GEMM (`w8a8_gemm_opt.metal`). Falls back to `gemmI8` if `K % bk != 0`.
pub fn gemmI8Opt(
    xq: mlx.mlx_array,
    xs: mlx.mlx_array,
    wq: mlx.mlx_array,
    ws: mlx.mlx_array,
    out: mlx.mlx_dtype,
    bm: c_int,
    bn: c_int,
    bk: c_int,
    nsg: c_int,
    swz: c_int,
    s: mlx.mlx_stream,
) !mlx.mlx_array {
    const d = try dims(xq, wq);
    if (@rem(d.k, bk) != 0) return gemmI8(xq, xs, wq, ws, out, s);
    return w8a8.gemmOpt(xq, xs, wq, ws, out, bm, bn, bk, nsg, swz, s);
}

/// y[M, N] = T(sum_k x[m, k] * w[n, k]) in f32: `x` bf16 [M, K], `w` bf16 [N, K]; `out` bf16, f16 or f32.
pub fn gemmBf16(x: mlx.mlx_array, w: mlx.mlx_array, out: mlx.mlx_dtype, s: mlx.mlx_stream) !mlx.mlx_array {
    const d = try dims(x, w);
    return gemmWith(.bf16, configFor(.bf16, d.m, d.n, d.k), x, w, null, null, out, s);
}

const Dims = struct { m: c_int, n: c_int, k: c_int };

fn dims(x: mlx.mlx_array, w: mlx.mlx_array) error{TurboNaxBadShape}!Dims {
    const xs = mlx.getShape(x);
    const ws = mlx.getShape(w);
    if (xs.len != 2 or ws.len != 2 or xs[1] != ws[1]) return error.TurboNaxBadShape;
    return .{ .m = xs[0], .n = ws[0], .k = xs[1] };
}

/// Why `gemmWith` refuses a call, or null when it takes it.
pub fn refusal(kind: Kind, cfg: Config, x: mlx.mlx_array, w: mlx.mlx_array, xs: ?mlx.mlx_array, ws: ?mlx.mlx_array, out: mlx.mlx_dtype) ?[]const u8 {
    const d = dims(x, w) catch return "x and w must be [M, K] and [N, K]";
    if (d.m < 1 or d.n < 1) return "M and N must be at least 1";
    if (d.k < 64 or @rem(d.k, 64) != 0 or d.k > max_k) return "K must be a multiple of 64 from 64 to 65536";
    if (cfg.mode != 0 and cfg.mode != 1) return "the config's mode must be 0 or 1";
    if (cfg.fold != 0) return "a fold config goes through gemmI8Block";
    if (cfg.bm < 16 or cfg.bn < 16 or cfg.nsg < 1 or cfg.swz < 0 or cfg.swz > 8 or cfg.bk < 16 or cfg.split < 1 or cfg.split > 16) return "the config is out of range";
    if (@rem(d.k, cfg.split) != 0 or @rem(@divTrunc(d.k, cfg.split), 64) != 0) return "K / split must be a multiple of 64";
    if (cfg.mode == 1 and @rem(@divTrunc(d.k, cfg.split), cfg.bk) != 0) return "K / split must be a multiple of the config's slice depth";
    if (threadgroups(cfg, d.m, d.n) * cfg.split * cfg.nsg * 32 > std.math.maxInt(c_int)) return "the grid is too large";
    if (@as(i64, d.m) * cfg.split > std.math.maxInt(c_int)) return "M x split is too large";
    if (cfg.split > 1 and @as(i64, d.m) * d.n > std.math.maxInt(c_int) - 256) return "M x N is too large for split-K";
    if (out != .bfloat16 and out != .float16 and out != .float32) return "the output must be bf16, f16 or f32";
    const want: mlx.mlx_dtype = if (kind == .int8) .int8 else .bfloat16;
    if (mlx.mlx_array_dtype(x) != want or mlx.mlx_array_dtype(w) != want) return "x and w must be int8 (gemmI8) or bf16 (gemmBf16)";
    if (kind == .int8) {
        const a = xs orelse return "gemmI8 needs xs and ws";
        const b = ws orelse return "gemmI8 needs xs and ws";
        const sa = mlx.getShape(a);
        const sb = mlx.getShape(b);
        if (sa.len != 1 or sa[0] != d.m or sb.len != 1 or sb[0] != d.n) return "xs must be [M] and ws [N]";
        if (mlx.mlx_array_dtype(a) != .float32 or mlx.mlx_array_dtype(b) != .float32) return "xs and ws must be f32";
    }
    return null;
}

/// The threadgroups of one K slice of a launch (the grid padded to whole tile groups or blocks, as gemm.metal reads
/// it), in i64 so that the refusal's size check cannot overflow.
pub fn threadgroups(cfg: Config, m: c_int, n: c_int) i64 {
    const tm = ceilDiv(m, cfg.bm);
    const tn = ceilDiv(n, cfg.bn);
    const g = @min(@as(i64, 1) << @intCast(cfg.swz), tm);
    if (cfg.two) {
        const gc = @min(@as(i64, 1) << @intCast(cfg.swz), tn);
        return ceilDiv(tm, g) * g * ceilDiv(tn, gc) * gc;
    }
    return ceilDiv(tm, g) * g * tn;
}

fn ceilDiv(a: i64, b: i64) i64 {
    return @divTrunc(a + b - 1, b);
}

/// One GEMM with an explicit config (a consumer's benches and the tests; `gemmI8` and `gemmBf16` pick theirs from the table).
/// `xs` and `ws` are gemmI8's scales (null for bf16). Refuses by name (`refusal`) with error.TurboNaxBadShape.
pub fn gemmWith(kind: Kind, cfg: Config, x: mlx.mlx_array, w: mlx.mlx_array, xs: ?mlx.mlx_array, ws: ?mlx.mlx_array, out: mlx.mlx_dtype, s: mlx.mlx_stream) !mlx.mlx_array {
    if (refusal(kind, cfg, x, w, xs, ws, out)) |why| {
        std.debug.print("turbonax: refused: {s}\n", .{why});
        return error.TurboNaxBadShape;
    }
    const d = try dims(x, w);
    const kern = try kernelFor(kind, cfg);
    const c = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(c);
    const split = cfg.split > 1;
    const acc: mlx.mlx_dtype = if (kind == .int8) .int32 else .float32;
    // Split-K: the GEMM's output is the [split * M, N] slice sums; `reduce` adds them and applies the epilogue.
    const osh = [_]c_int{ d.m * cfg.split, d.n };
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &osh, osh.len, if (split) acc else out));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, @intCast(threadgroups(cfg, d.m, d.n) * cfg.split * cfg.nsg * 32), 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, cfg.nsg * 32, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "N", d.n));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "K", d.k));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "T", out));
    const ins_buf = [4]mlx.mlx_array{ x, w, xs orelse x, ws orelse w };
    const ins: []const mlx.mlx_array = if (kind == .int8 and !split) ins_buf[0..4] else ins_buf[0..2];
    const iv = mlx.mlx_vector_array_new_data(ins.ptr, ins.len);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, kern, iv, c, s));
    var y = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_vector_array_get(&y, ov, 0));
    if (!split) return y;
    defer _ = mlx.mlx_array_free(y);
    return reduce(kind, y, xs, ws, d.m, d.n, cfg.split, out, s);
}

/// The split-K pass (kernels/reduce.metal): y[m, n] = epilogue(sum over s of part[s * M + m, n]).
fn reduce(kind: Kind, part: mlx.mlx_array, xs: ?mlx.mlx_array, ws: ?mlx.mlx_array, m: c_int, n: c_int, split: c_int, out: mlx.mlx_dtype, s: mlx.mlx_stream) !mlx.mlx_array {
    const kern = try reduceKernel(kind);
    const c = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(c);
    const osh = [_]c_int{ m, n };
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &osh, osh.len, out));
    const total: i64 = @as(i64, m) * n; // refusal() bounds it
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, @intCast(@divTrunc(total + 255, 256) * 256), 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, 256, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "N", n));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "S", split));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "T", out));
    const ins_buf = [3]mlx.mlx_array{ part, xs orelse part, ws orelse part };
    const ins: []const mlx.mlx_array = if (kind == .int8) ins_buf[0..3] else ins_buf[0..1];
    const iv = mlx.mlx_vector_array_new_data(ins.ptr, ins.len);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, kern, iv, c, s));
    var y = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_vector_array_get(&y, ov, 0));
    return y;
}

var g_kern_mu: std.c.pthread_mutex_t = .{};
var reduce_kernels: [2]?mlx.mlx_fast_metal_kernel = .{ null, null };

fn reduceKernel(kind: Kind) !mlx.mlx_fast_metal_kernel {
    _ = std.c.pthread_mutex_lock(&g_kern_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_kern_mu);
    const slot = &reduce_kernels[@intFromEnum(kind)];
    if (slot.*) |kern| return kern;
    const a = std.heap.c_allocator;
    const i8k = kind == .int8;
    const src = try std.fmt.allocPrintSentinel(a, "#define TACC {s}\n#define INT8 {d}\n{s}", .{ if (i8k) "int32_t" else "float", @intFromBool(i8k), sources.reduce }, 0);
    defer a.free(src);
    const in8 = [_][*:0]const u8{ "part", "xs", "ws" };
    const ins: []const [*:0]const u8 = if (i8k) in8[0..3] else in8[0..1];
    const outs = [_][*:0]const u8{"y"};
    const iv = mlx.mlx_vector_string_new_data(ins.ptr, ins.len);
    defer _ = mlx.mlx_vector_string_free(iv);
    const ov = mlx.mlx_vector_string_new_data(&outs, outs.len);
    defer _ = mlx.mlx_vector_string_free(ov);
    const kern = mlx.mlx_fast_metal_kernel_new(if (i8k) "turbonax_reduce_int8" else "turbonax_reduce_bf16", iv, ov, src.ptr, "", true, false);
    if (kern.ctx == null) return error.TurboNaxKernelRefused;
    slot.* = kern;
    return kern;
}

// ── the block folds ──

/// The config `gemmI8Block` takes for format `f` (its fold; the rotation is the caller's) at this machine and shape:
/// the block table's tile (tune.block_rows) with the format's fold, or null for a format with no fold (`R`).
pub fn blockConfigFor(f: w8a8_block_f64.Format, m: c_int, n: c_int, k: c_int) ?Config {
    const t = tune.pick(&tune.block_rows, machine(), .int8, m, n, k);
    return tune.withFormat(if (t.mode == 2 or t.mode == 3) t else tune.block_fallback, f);
}

/// The block-scaled int8 GEMM: y = x . w^T over int8 `x` [M, K] and int8 `w` [N, K] with the fold of `cfg` (set by
/// `tune.withFormat` from the format, docs/int8-formats.md):
///   - `B` (`wrow` false): `xs` [K / fb, M] and `ws` [K / fb, N] block-major, f32 (`fb` in 32, 64, 128, 256).
///     y = T(acc), acc = fma(float(C_g), xs[g, m] * ws[g, n], acc) for g in order;
///   - `B/R` (`wrow` true): `xs` [K / fb, M] block-major f32 and `ws` [N] f32.
///     acc = fma(float(C_g), xs[g, m], acc), y = T(acc * ws[n]).
/// Split-K (`cfg.split` > 1, mode 2): each slice folds its blocks in order from 0, then the slices add in order
/// (`w8a8_block_f64.fold(.., slices)` gives it). Refuses by name (`refusalBlock`) with error.TurboNaxBadShape.
pub fn gemmI8Block(x: mlx.mlx_array, w: mlx.mlx_array, xs: mlx.mlx_array, ws: mlx.mlx_array, cfg: Config, out: mlx.mlx_dtype, s: mlx.mlx_stream) !mlx.mlx_array {
    if (refusalBlock(cfg, x, w, xs, ws, out)) |why| {
        std.debug.print("turbonax: refused: {s}\n", .{why});
        return error.TurboNaxBadShape;
    }
    const d = try dims(x, w);
    const kern = try kernelFor(.int8, cfg);
    const c = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(c);
    const split = cfg.split > 1;
    const osh = [_]c_int{ d.m * cfg.split, d.n };
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &osh, osh.len, if (split) .float32 else out));
    if (cfg.mode == 3) {
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, @intCast(ceilDiv(d.n, 128) * 256), @intCast(ceilDiv(d.m, 64)), 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, 256, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "FB", cfg.fb));
    } else {
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, @intCast(threadgroups(cfg, d.m, d.n) * cfg.split * cfg.nsg * 32), 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, cfg.nsg * 32, 1, 1));
    }
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "N", d.n));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "K", d.k));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "T", out));
    const ins = [4]mlx.mlx_array{ x, w, xs, ws };
    const iv = mlx.mlx_vector_array_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, kern, iv, c, s));
    var y = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_vector_array_get(&y, ov, 0));
    if (!split) return y;
    defer _ = mlx.mlx_array_free(y);
    if (!cfg.wrow) return reduce(.bf16, y, null, null, d.m, d.n, cfg.split, out, s);
    return reduceWrow(y, ws, d.m, d.n, cfg.split, out, s);
}

/// Why `gemmI8Block` refuses a call, or null when it takes it.
pub fn refusalBlock(cfg: Config, x: mlx.mlx_array, w: mlx.mlx_array, xs: mlx.mlx_array, ws: mlx.mlx_array, out: mlx.mlx_dtype) ?[]const u8 {
    const d = dims(x, w) catch return "x and w must be [M, K] and [N, K]";
    if (d.m < 1 or d.n < 1) return "M and N must be at least 1";
    if (d.k < 64 or @rem(d.k, 64) != 0 or d.k > max_k) return "K must be a multiple of 64 from 64 to 65536";
    if (mlx.mlx_array_dtype(x) != .int8 or mlx.mlx_array_dtype(w) != .int8) return "x and w must be int8";
    if (out != .bfloat16 and out != .float16 and out != .float32) return "the output must be bf16, f16 or f32";
    if (cfg.mode != 2 and cfg.mode != 3) return "a fold config's mode must be 2 (layout C) or 3 (layout S)";
    if (cfg.fold != 1) return "the fold must be 1 (B or B/R)";
    if (cfg.fb != 32 and cfg.fb != 64 and cfg.fb != 128 and cfg.fb != 256) return "the K-block must be 32, 64, 128 or 256";
    if (cfg.split < 1 or cfg.split > 16) return "the split must be 1 to 16";
    if (@rem(d.k, cfg.split) != 0 or @rem(@divTrunc(d.k, cfg.split), cfg.fb) != 0) return "K / split must be a multiple of the K-block";
    if (cfg.mode == 3) {
        if (cfg.bm != 64 or cfg.bn != 128 or cfg.nsg != 8 or cfg.split != 1 or cfg.two) return "layout S is one 64 x 128 tile of 8 SIMD groups, no split";
        if (@rem(d.n, 64) != 0) return "layout S needs N a multiple of 64";
        if (ceilDiv(d.m, 64) > std.math.maxInt(c_int) or ceilDiv(d.n, 128) * 256 > std.math.maxInt(c_int)) return "the grid is too large";
    } else {
        if (cfg.bm < 16 or cfg.bn < 16 or cfg.nsg < 1 or cfg.swz < 0 or cfg.swz > 8 or cfg.split < 1 or cfg.split > 16) return "the config is out of range";
        if (@rem(cfg.bm * cfg.bn, 32 * cfg.nsg) != 0) return "the tile must split evenly over the threads";
        const cap = @divTrunc(cfg.bm * cfg.bn, 32 * cfg.nsg);
        if (cap > 64) return "too many sums a thread for the fold (64 at most)";
        if (threadgroups(cfg, d.m, d.n) * cfg.split * cfg.nsg * 32 > std.math.maxInt(c_int)) return "the grid is too large";
        if (@as(i64, d.m) * cfg.split > std.math.maxInt(c_int)) return "M x split is too large";
        if (cfg.split > 1 and @as(i64, d.m) * d.n > std.math.maxInt(c_int) - 256) return "M x N is too large for split-K";
    }
    const nb = @divExact(d.k, cfg.fb);
    const sx = mlx.getShape(xs);
    const sw = mlx.getShape(ws);
    if (mlx.mlx_array_dtype(xs) != .float32 or mlx.mlx_array_dtype(ws) != .float32) return "B's scales must be f32";
    if (sx.len != 2 or sx[0] != nb or sx[1] != d.m) return "B's xs must be [K / fb, M]";
    if (cfg.wrow) {
        if (sw.len != 1 or sw[0] != d.n) return "B/R's ws must be [N]";
    } else if (sw.len != 2 or sw[0] != nb or sw[1] != d.n) return "B's ws must be [K / fb, N]";
    return null;
}

var reduce_wrow: ?mlx.mlx_fast_metal_kernel = null;

fn reduceWrowKernel() !mlx.mlx_fast_metal_kernel {
    _ = std.c.pthread_mutex_lock(&g_kern_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_kern_mu);
    if (reduce_wrow) |kern| return kern;
    const a = std.heap.c_allocator;
    const src = try std.fmt.allocPrintSentinel(a, "#define TACC float\n#define INT8 0\n#define WROW 1\n{s}", .{sources.reduce}, 0);
    defer a.free(src);
    const names = [_][*:0]const u8{ "part", "ws" };
    const outs = [_][*:0]const u8{"y"};
    const iv = mlx.mlx_vector_string_new_data(&names, names.len);
    defer _ = mlx.mlx_vector_string_free(iv);
    const ov = mlx.mlx_vector_string_new_data(&outs, outs.len);
    defer _ = mlx.mlx_vector_string_free(ov);
    const kern = mlx.mlx_fast_metal_kernel_new("turbonax_reduce_wrow", iv, ov, src.ptr, "", true, false);
    if (kern.ctx == null) return error.TurboNaxKernelRefused;
    reduce_wrow = kern;
    return kern;
}

/// B/R's split-K pass (kernels/reduce.metal with WROW): y = T((sum over s of part[s * M + m, n]) * ws[n]).
fn reduceWrow(part: mlx.mlx_array, ws: mlx.mlx_array, m: c_int, n: c_int, split: c_int, out: mlx.mlx_dtype, s: mlx.mlx_stream) !mlx.mlx_array {
    const kern = try reduceWrowKernel();
    const c = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(c);
    const osh = [_]c_int{ m, n };
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &osh, osh.len, out));
    const total: i64 = @as(i64, m) * n;
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, @intCast(@divTrunc(total + 255, 256) * 256), 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, 256, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "N", n));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "S", split));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "T", out));
    const ins = [2]mlx.mlx_array{ part, ws };
    const iv = mlx.mlx_vector_array_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, kern, iv, c, s));
    var y = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_vector_array_get(&y, ov, 0));
    return y;
}

// ── the formats' quantizer ──

/// One operand quantized by `quantizeI8`: the codes `q` int8 [rows, K] and the f32 scales `s` (per block, block-major
/// [K / b, rows], or per row [rows]). The caller frees them (`deinit`).
pub const QuantI8 = struct {
    q: mlx.mlx_array,
    s: mlx.mlx_array,

    pub fn deinit(qa: *QuantI8) void {
        _ = mlx.mlx_array_free(qa.q);
        _ = mlx.mlx_array_free(qa.s);
    }
};

/// Why `quantizeI8` refuses, or null.
pub fn refusalQuant(x: mlx.mlx_array, f: w8a8_block_f64.Format) ?[]const u8 {
    const sh = mlx.getShape(x);
    if (sh.len != 2 or sh[0] < 1) return "x must be [M, K] with M at least 1";
    const dt = mlx.mlx_array_dtype(x);
    if (dt != .bfloat16 and dt != .float32) return "x must be bf16 or f32";
    if (sh[1] < 64 or @rem(sh[1], 64) != 0 or sh[1] > max_k) return "K must be a multiple of 64 from 64 to 65536";
    if (f.h > 256) return "the rotation must be at most 256";
    if (f.invalid(@intCast(sh[1]))) |why| return why;
    return null;
}

/// One side of format `f` quantized on the GPU, by docs/int8-formats.md's steps (the H<h> rotation, then F), with the
/// codes and scales of `w8a8_block_f64.quantize` bit for bit: `x` [M, K] bf16 or f32 (activations: side x; weights:
/// side w, which takes the per-row scale of a `B/R` name). Refuses by name (`refusalQuant`) with error.TurboNaxBadShape.
pub fn quantizeI8(x: mlx.mlx_array, f: w8a8_block_f64.Format, side: w8a8_block_f64.Side, s: mlx.mlx_stream) !QuantI8 {
    if (refusalQuant(x, f)) |why| {
        std.debug.print("turbonax: refused: {s}\n", .{why});
        return error.TurboNaxBadShape;
    }
    const sh = mlx.getShape(x);
    const m = sh[0];
    const k = sh[1];
    const per_row = f.scale == .row or (f.scale == .block and f.wrow and side == .w);
    const b: c_int = if (per_row) 0 else @intCast(f.b);
    const kern = try quantKernel(mlx.mlx_array_dtype(x) == .float32);
    const c = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(c);
    const qsh = [_]c_int{ m, k };
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &qsh, qsh.len, .int8));
    const nb: c_int = if (b == 0) 1 else @divExact(k, b);
    const ssh_block = [_]c_int{ nb, m };
    const ssh_row = [_]c_int{m};
    if (b == 0) try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &ssh_row, ssh_row.len, .float32)) else try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &ssh_block, ssh_block.len, .float32));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, m * 256, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, 256, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "K", k));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "H", @intCast(f.h)));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "B", b));
    const invb: u32 = if (f.h == 0) 0 else @bitCast(w8a8_block_f64.invSqrt(f.h));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "INVB", @bitCast(invb)));
    const ins = [2]mlx.mlx_array{ x, try signTable(k) };
    const iv = mlx.mlx_vector_array_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, kern, iv, c, s));
    var out: QuantI8 = .{ .q = mlx.mlx_array_new(), .s = mlx.mlx_array_new() };
    try mlx.check(mlx.mlx_vector_array_get(&out.q, ov, 0));
    try mlx.check(mlx.mlx_vector_array_get(&out.s, ov, 1));
    return out;
}

var quant_kernels: [2]?mlx.mlx_fast_metal_kernel = .{ null, null };

fn quantKernel(f32_in: bool) !mlx.mlx_fast_metal_kernel {
    _ = std.c.pthread_mutex_lock(&g_kern_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_kern_mu);
    const slot = &quant_kernels[@intFromBool(f32_in)];
    if (slot.*) |kern| return kern;
    const names = [_][*:0]const u8{ "x", "sgn" };
    const outs = [_][*:0]const u8{ "q", "s" };
    const iv = mlx.mlx_vector_string_new_data(&names, names.len);
    defer _ = mlx.mlx_vector_string_free(iv);
    const ov = mlx.mlx_vector_string_new_data(&outs, outs.len);
    defer _ = mlx.mlx_vector_string_free(ov);
    const kern = mlx.mlx_fast_metal_kernel_new(if (f32_in) "turbonax_quant_f32" else "turbonax_quant_bf16", iv, ov, sources.quant, w8a8.HEADER, true, false);
    if (kern.ctx == null) return error.TurboNaxKernelRefused;
    slot.* = kern;
    return kern;
}

var g_sign_mu: std.c.pthread_mutex_t = .{};
const SignTable = struct { k: c_int, a: mlx.mlx_array };
var sign_tables: [64]SignTable = undefined;
var n_sign_tables: usize = 0;

/// σ[k] for k < K as f32 ±1 (the rotation's signs, from splitmix64), made once a K a process.
fn signTable(k: c_int) !mlx.mlx_array {
    _ = std.c.pthread_mutex_lock(&g_sign_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_sign_mu);
    for (sign_tables[0..n_sign_tables]) |t| if (t.k == k) return t.a;
    if (n_sign_tables == sign_tables.len) return error.TurboNaxTooManyKernels;
    const a = std.heap.c_allocator;
    const v = try a.alloc(f32, @intCast(k));
    defer a.free(v);
    for (v, 0..) |*x, i| x.* = w8a8_block_f64.sign(i);
    const arr = mlx.mlx_array_new_data(v.ptr, &[_]c_int{k}, 1, .float32);
    sign_tables[n_sign_tables] = .{ .k = k, .a = arr };
    n_sign_tables += 1;
    return arr;
}

// ── HINT8 decode GEMV (M = 1..16) ──

/// Why `gemvHint8` refuses a call, or null when it takes it.
pub fn refusalGemvHint8(x: mlx.mlx_array, wq: mlx.mlx_array, ws: mlx.mlx_array, out: mlx.mlx_dtype) ?[]const u8 {
    return hint8_gemv.refusal(x, wq, ws, out);
}

/// Why `rotateHint8` refuses a call, or null when it takes it.
pub fn refusalRotateHint8(x: mlx.mlx_array, h_blk: c_int) ?[]const u8 {
    return hint8_gemv.refusalRotateHint8(x, h_blk);
}

/// Rotates `x [M, K]` in f32 via `splitmix64` signs + FWHT(`h_blk`) -> `x_rot [M, K]` in `out_dt`.
pub fn rotateHint8(x: mlx.mlx_array, h_blk: c_int, out_dt: mlx.mlx_dtype, s: mlx.mlx_stream) !mlx.mlx_array {
    return hint8_gemv.rotateHint8(x, h_blk, out_dt, s);
}

/// Pre-rotates `x [M, K]` (bf16 or f32) -> `x_rot [M, K]` in `out_dt` so shared-input projections rotate once.
pub fn rotateHint8XWithDtype(x: mlx.mlx_array, out_dt: mlx.mlx_dtype, s: mlx.mlx_stream) !mlx.mlx_array {
    return hint8_gemv.rotateHint8XWithDtype(x, out_dt, s);
}

/// Pre-rotates `x [M, K]` (bf16 or f32) -> `x_rot [M, K]` (bf16) so shared-input projections rotate once.
pub fn rotateHint8X(x: mlx.mlx_array, s: mlx.mlx_stream) !mlx.mlx_array {
    return hint8_gemv.rotateHint8X(x, s);
}

/// Native HINT8 decode GEMV (`M = 1..16`) over pre-rotated `x_rot [M, K]` (bf16 or f32) with optional row `B_BLK` override, `NSG` (`2` or `4`), and `RPL` (`1` or `2`).
pub fn gemvHint8PreRotatedWithOptsRpl(x_rot: mlx.mlx_array, wq: mlx.mlx_array, ws: mlx.mlx_array, out: mlx.mlx_dtype, row_b_blk_override: ?c_int, nsg: c_int, rpl: c_int, s: mlx.mlx_stream) !mlx.mlx_array {
    return hint8_gemv.gemvHint8PreRotatedWithOptsRpl(x_rot, wq, ws, out, row_b_blk_override, nsg, rpl, s);
}

/// Native HINT8 decode GEMV (`M = 1..16`) over pre-rotated `x_rot [M, K]` (bf16 or f32) with optional row `B_BLK` override and `NSG` (`2` or `4`).
pub fn gemvHint8PreRotatedWithOptsNsg(x_rot: mlx.mlx_array, wq: mlx.mlx_array, ws: mlx.mlx_array, out: mlx.mlx_dtype, row_b_blk_override: ?c_int, nsg: c_int, s: mlx.mlx_stream) !mlx.mlx_array {
    return hint8_gemv.gemvHint8PreRotatedWithOptsNsg(x_rot, wq, ws, out, row_b_blk_override, nsg, s);
}

/// Native HINT8 decode GEMV (`M = 1..16`) over pre-rotated `x_rot [M, K]` (bf16 or f32) with optional row `B_BLK` override.
pub fn gemvHint8PreRotatedWithOpts(x_rot: mlx.mlx_array, wq: mlx.mlx_array, ws: mlx.mlx_array, out: mlx.mlx_dtype, row_b_blk_override: ?c_int, s: mlx.mlx_stream) !mlx.mlx_array {
    return hint8_gemv.gemvHint8PreRotatedWithOpts(x_rot, wq, ws, out, row_b_blk_override, s);
}

/// Native HINT8 decode GEMV (`M = 1..16`) over pre-rotated `x_rot [M, K]` (bf16 or f32) from `rotateHint8X`.
pub fn gemvHint8PreRotated(x_rot: mlx.mlx_array, wq: mlx.mlx_array, ws: mlx.mlx_array, out: mlx.mlx_dtype, s: mlx.mlx_stream) !mlx.mlx_array {
    return hint8_gemv.gemvHint8PreRotated(x_rot, wq, ws, out, s);
}

/// Native HINT8 decode GEMV (`M = 1..16`) with explicit `x_rot_dt` and optional row `B_BLK` override (`64|128|256`).
pub fn gemvHint8WithOpts(x: mlx.mlx_array, wq: mlx.mlx_array, ws: mlx.mlx_array, out: mlx.mlx_dtype, x_rot_dt: mlx.mlx_dtype, row_b_blk_override: ?c_int, s: mlx.mlx_stream) !mlx.mlx_array {
    return hint8_gemv.gemvHint8WithOpts(x, wq, ws, out, x_rot_dt, row_b_blk_override, s);
}

/// Native HINT8 decode GEMV (`M = 1..16`, DRAM-bandwidth optimal): rotates `x [M, K]` (bf16 or f32) in f32
/// without quantizing activations, then multiplies against pre-rotated HINT8 weights `wq [N, K]` int8 and
/// scales `ws` (`[K / B, N]` or `[N]` f32) to `y [M, N]` (`out`: bf16, f16 or f32). Refuses by name
/// (`refusalGemvHint8`) with `error.TurboNaxBadShape`.
pub fn gemvHint8(x: mlx.mlx_array, wq: mlx.mlx_array, ws: mlx.mlx_array, out: mlx.mlx_dtype, s: mlx.mlx_stream) !mlx.mlx_array {
    return hint8_gemv.gemvHint8(x, wq, ws, out, s);
}

/// Experimental single-launch fused HINT8 decode GEMV (`M = 1..16`, TG SRAM FWHT per B-block).
pub fn gemvHint8Fused(x: mlx.mlx_array, wq: mlx.mlx_array, ws: mlx.mlx_array, out: mlx.mlx_dtype, s: mlx.mlx_stream) !mlx.mlx_array {
    return hint8_gemv.gemvHint8Fused(x, wq, ws, out, s);
}

pub const GemvM8TgMode = hint8_gemv.GemvM8TgMode;

/// Opt-in `TNX_GEMV_M8_TG` mode (`off`, `nax`, `simt`).
pub fn gemvM8TgMode() GemvM8TgMode {
    return hint8_gemv.gemvM8TgMode();
}

/// Opt-in `TNX_GEMV_M8_FAST` mode (`0`: off, `1`: NSG=1 for N<=4096, `2`: half4 dot, `3`: both).
pub fn gemvM8FastMode() u8 {
    return hint8_gemv.gemvM8FastMode();
}

/// Why `gemvHint8WithXRotTG` refuses a call, or null when it takes it.
pub fn refusalGemvHint8WithXRotTG(x: mlx.mlx_array, wq: mlx.mlx_array, ws: mlx.mlx_array, out: mlx.mlx_dtype, fused_rot: bool) ?[]const u8 {
    return hint8_gemv.refusalGemvHint8WithXRotTG(x, wq, ws, out, fused_rot);
}

/// High-bandwidth `M = 2..8` cooperative TG-SRAM `xs_tg` HINT8 GEMV (pre-rotated or fused rotation).
pub fn gemvHint8WithXRotTG(
    x: mlx.mlx_array,
    wq: mlx.mlx_array,
    ws: mlx.mlx_array,
    out: mlx.mlx_dtype,
    mode: GemvM8TgMode,
    fused_rot: bool,
    row_b_blk_override: ?c_int,
    s: mlx.mlx_stream,
) !mlx.mlx_array {
    return hint8_gemv.gemvHint8WithXRotTG(x, wq, ws, out, mode, fused_rot, row_b_blk_override, s);
}

/// High-bandwidth `M = 2..8` cooperative TG-SRAM `xs_tg` Multi3 HINT8 GEMV over `x0, x1, x2`.
pub fn gemvHint8TgPreRotatedMulti3(
    x0: mlx.mlx_array,
    x1: mlx.mlx_array,
    x2: mlx.mlx_array,
    wq: mlx.mlx_array,
    ws: mlx.mlx_array,
    n0: c_int,
    n01: c_int,
    out: mlx.mlx_dtype,
    mode: GemvM8TgMode,
    row_b_blk_override: ?c_int,
    s: mlx.mlx_stream,
) !mlx.mlx_array {
    return hint8_gemv.gemvHint8TgPreRotatedMulti3(x0, x1, x2, wq, ws, n0, n01, out, mode, row_b_blk_override, s);
}

/// Why `gemvHint8Argmax` refuses a call, or null when it takes it.
pub fn refusalGemvHint8Argmax(x: mlx.mlx_array, wq: mlx.mlx_array, ws: mlx.mlx_array, out: mlx.mlx_dtype, vocab: c_int, shards: c_int) ?[]const u8 {
    return hint8_gemv.refusalArgmax(x, wq, ws, out, vocab, shards);
}

/// Fused HINT8 LM-head GEMV + softcap + optional suppress mask + sharded argmax -> `[M, shards, 4]` f32.
pub fn gemvHint8Argmax(
    x: mlx.mlx_array,
    wq: mlx.mlx_array,
    ws: mlx.mlx_array,
    out: mlx.mlx_dtype,
    vocab: c_int,
    softcap: f32,
    mask_opt: ?mlx.mlx_array,
    shards: c_int,
    row_b_blk_override: ?c_int,
    s: mlx.mlx_stream,
) !mlx.mlx_array {
    return hint8_gemv.gemvHint8Argmax(x, wq, ws, out, vocab, softcap, mask_opt, shards, row_b_blk_override, s);
}

/// Stage-1 output buffers (`out_v [M, num_tgs]` f32, `out_i [M, num_tgs]` i32) from `STEP == 6`.
pub const ArgmaxStage1Result = hint8_gemv.ArgmaxStage1Result;

/// Why `gemvHint8PreRotatedArgmaxWithOptsRpl` refuses a call, or null when it takes it.
pub fn refusalGemvHint8PreRotatedArgmax(x_rot: mlx.mlx_array, wq: mlx.mlx_array, ws: mlx.mlx_array, out: mlx.mlx_dtype, vocab: c_int, shards: c_int) ?[]const u8 {
    return hint8_gemv.refusalPreRotatedArgmax(x_rot, wq, ws, out, vocab, shards);
}

/// Why `gemvHint8PreRotatedArgmaxStage1WithOpts` refuses a call, or null when it takes it.
pub fn refusalGemvHint8PreRotatedArgmaxStage1(x_rot: mlx.mlx_array, wq: mlx.mlx_array, ws: mlx.mlx_array, out: mlx.mlx_dtype, vocab: c_int) ?[]const u8 {
    return hint8_gemv.refusalPreRotatedArgmaxStage1(x_rot, wq, ws, out, vocab);
}

/// Stage-1 coalesced STEP=6 LM-head GEMV (`M = 1..16`) over pre-rotated `x_rot [M, K]` + per-block argmax
/// -> `out_v [M, num_tgs]` f32 and `out_i [M, num_tgs]` int32, with explicit `NSG`, `RPL`, and `use_xs_tg`.
pub fn gemvHint8PreRotatedArgmaxStage1WithOpts(
    x_rot: mlx.mlx_array,
    wq: mlx.mlx_array,
    ws: mlx.mlx_array,
    out: mlx.mlx_dtype,
    vocab: c_int,
    softcap: f32,
    mask_opt: ?mlx.mlx_array,
    row_b_blk_override: ?c_int,
    nsg: c_int,
    rpl: c_int,
    use_xs_tg: bool,
    s: mlx.mlx_stream,
) !ArgmaxStage1Result {
    return hint8_gemv.gemvHint8PreRotatedArgmaxStage1WithOpts(x_rot, wq, ws, out, vocab, softcap, mask_opt, row_b_blk_override, nsg, rpl, use_xs_tg, s);
}

/// Coalesced STEP=2-layout LM-head GEMV (`M = 1..16`) over pre-rotated `x_rot [M, K]` + per-block argmax
/// + stage-2 shard reduce -> `[M, shards, 4]` f32, with explicit `NSG`, `RPL`, and `use_xs_tg`.
pub fn gemvHint8PreRotatedArgmaxWithOptsTg(
    x_rot: mlx.mlx_array,
    wq: mlx.mlx_array,
    ws: mlx.mlx_array,
    out: mlx.mlx_dtype,
    vocab: c_int,
    softcap: f32,
    mask_opt: ?mlx.mlx_array,
    shards: c_int,
    row_b_blk_override: ?c_int,
    nsg: c_int,
    rpl: c_int,
    use_xs_tg: bool,
    s: mlx.mlx_stream,
) !mlx.mlx_array {
    return hint8_gemv.gemvHint8PreRotatedArgmaxWithOptsTg(x_rot, wq, ws, out, vocab, softcap, mask_opt, shards, row_b_blk_override, nsg, rpl, use_xs_tg, s);
}

/// Coalesced STEP=2-layout LM-head GEMV (`M = 1..16`) over pre-rotated `x_rot [M, K]` + per-block argmax
/// + stage-2 shard reduce -> `[M, shards, 4]` f32, with explicit `NSG` (`2` or `4`) and `RPL` (`1` or `2`).
pub fn gemvHint8PreRotatedArgmaxWithOptsRpl(
    x_rot: mlx.mlx_array,
    wq: mlx.mlx_array,
    ws: mlx.mlx_array,
    out: mlx.mlx_dtype,
    vocab: c_int,
    softcap: f32,
    mask_opt: ?mlx.mlx_array,
    shards: c_int,
    row_b_blk_override: ?c_int,
    nsg: c_int,
    rpl: c_int,
    s: mlx.mlx_stream,
) !mlx.mlx_array {
    return hint8_gemv.gemvHint8PreRotatedArgmaxWithOptsRpl(x_rot, wq, ws, out, vocab, softcap, mask_opt, shards, row_b_blk_override, nsg, rpl, s);
}

/// Why `gemvHint8BlockArgmaxStage1WithOpts` refuses a call, or null when it takes it.
pub fn refusalGemvHint8BlockArgmaxStage1(x: mlx.mlx_array, wq: mlx.mlx_array, ws: mlx.mlx_array, out: mlx.mlx_dtype, vocab: c_int) ?[]const u8 {
    return hint8_gemv.refusalBlockArgmaxStage1(x, wq, ws, out, vocab);
}

/// Stage-1 coalesced STEP=6 LM-head GEMV (`M = 1..16`) + per-block argmax -> `out_v [M, num_tgs]` f32 and
/// `out_i [M, num_tgs]` int32, with explicit `NSG`, `RPL`, and `use_xs_tg`.
pub fn gemvHint8BlockArgmaxStage1WithOpts(
    x: mlx.mlx_array,
    wq: mlx.mlx_array,
    ws: mlx.mlx_array,
    out: mlx.mlx_dtype,
    vocab: c_int,
    softcap: f32,
    mask_opt: ?mlx.mlx_array,
    row_b_blk_override: ?c_int,
    nsg: c_int,
    rpl: c_int,
    use_xs_tg: bool,
    s: mlx.mlx_stream,
) !ArgmaxStage1Result {
    return hint8_gemv.gemvHint8BlockArgmaxStage1WithOpts(x, wq, ws, out, vocab, softcap, mask_opt, row_b_blk_override, nsg, rpl, use_xs_tg, s);
}

/// Coalesced STEP=2-layout LM-head GEMV (`M = 1..16`) + per-block argmax + stage-2 shard reduce -> `[M, shards, 4]` f32
/// with explicit `NSG`, `RPL`, and `use_xs_tg`.
pub fn gemvHint8BlockArgmaxWithOptsTg(
    x: mlx.mlx_array,
    wq: mlx.mlx_array,
    ws: mlx.mlx_array,
    out: mlx.mlx_dtype,
    vocab: c_int,
    softcap: f32,
    mask_opt: ?mlx.mlx_array,
    shards: c_int,
    row_b_blk_override: ?c_int,
    nsg: c_int,
    rpl: c_int,
    use_xs_tg: bool,
    s: mlx.mlx_stream,
) !mlx.mlx_array {
    return hint8_gemv.gemvHint8BlockArgmaxWithOptsTg(x, wq, ws, out, vocab, softcap, mask_opt, shards, row_b_blk_override, nsg, rpl, use_xs_tg, s);
}

/// Coalesced STEP=2-layout LM-head GEMV (`M = 1..16`) + per-block argmax + stage-2 shard reduce -> `[M, shards, 4]` f32
/// with explicit `NSG` (`2` or `4`) and `RPL` (`1` or `2`).
pub fn gemvHint8BlockArgmaxWithOptsRpl(
    x: mlx.mlx_array,
    wq: mlx.mlx_array,
    ws: mlx.mlx_array,
    out: mlx.mlx_dtype,
    vocab: c_int,
    softcap: f32,
    mask_opt: ?mlx.mlx_array,
    shards: c_int,
    row_b_blk_override: ?c_int,
    nsg: c_int,
    rpl: c_int,
    s: mlx.mlx_stream,
) !mlx.mlx_array {
    return hint8_gemv.gemvHint8BlockArgmaxWithOptsRpl(x, wq, ws, out, vocab, softcap, mask_opt, shards, row_b_blk_override, nsg, rpl, s);
}

/// Why `gemvHint8BlockArgmax` refuses a call, or null when it takes it.
pub fn refusalGemvHint8BlockArgmax(x: mlx.mlx_array, wq: mlx.mlx_array, ws: mlx.mlx_array, out: mlx.mlx_dtype, vocab: c_int, shards: c_int) ?[]const u8 {
    return hint8_gemv.refusalArgmax(x, wq, ws, out, vocab, shards);
}

/// Coalesced STEP=2-layout LM-head GEMV (`M = 1..16`) + per-block argmax + stage-2 shard reduce -> `[M, shards, 4]` f32.
pub fn gemvHint8BlockArgmax(
    x: mlx.mlx_array,
    wq: mlx.mlx_array,
    ws: mlx.mlx_array,
    out: mlx.mlx_dtype,
    vocab: c_int,
    softcap: f32,
    mask_opt: ?mlx.mlx_array,
    shards: c_int,
    row_b_blk_override: ?c_int,
    s: mlx.mlx_stream,
) !mlx.mlx_array {
    return hint8_gemv.gemvHint8BlockArgmax(x, wq, ws, out, vocab, softcap, mask_opt, shards, row_b_blk_override, s);
}

/// Why `gemvHint8PreRotatedMulti3` refuses a call, or null when it takes it.
pub fn refusalGemvHint8PreRotatedMulti3(
    x0: mlx.mlx_array,
    x1: mlx.mlx_array,
    x2: mlx.mlx_array,
    wq: mlx.mlx_array,
    ws: mlx.mlx_array,
    n0: c_int,
    n01: c_int,
    out: mlx.mlx_dtype,
) ?[]const u8 {
    return hint8_gemv.refusalPreRotatedMulti3(x0, x1, x2, wq, ws, n0, n01, out);
}

/// Multi-input pre-rotated HINT8 GEMV over `x0 [0..n0)`, `x1 [n0..n01)`, `x2 [n01..N)` with explicit `NSG` (`2` or `4`) and `RPL` (`1` or `2`).
pub fn gemvHint8Multi3PreRotatedWithOptsNsgRpl(
    x0: mlx.mlx_array,
    x1: mlx.mlx_array,
    x2: mlx.mlx_array,
    wq: mlx.mlx_array,
    ws: mlx.mlx_array,
    n0: c_int,
    n01: c_int,
    out: mlx.mlx_dtype,
    row_b_blk_override: ?c_int,
    nsg: c_int,
    rpl: c_int,
    s: mlx.mlx_stream,
) !mlx.mlx_array {
    return hint8_gemv.gemvHint8Multi3PreRotatedWithOptsNsgRpl(x0, x1, x2, wq, ws, n0, n01, out, row_b_blk_override, nsg, rpl, s);
}

/// Multi-input pre-rotated HINT8 GEMV over `x0 [0..n0)`, `x1 [n0..n01)`, `x2 [n01..N)` with explicit `NSG` (`2` or `4`).
pub fn gemvHint8Multi3PreRotatedWithOptsNsg(
    x0: mlx.mlx_array,
    x1: mlx.mlx_array,
    x2: mlx.mlx_array,
    wq: mlx.mlx_array,
    ws: mlx.mlx_array,
    n0: c_int,
    n01: c_int,
    out: mlx.mlx_dtype,
    row_b_blk_override: ?c_int,
    nsg: c_int,
    s: mlx.mlx_stream,
) !mlx.mlx_array {
    return hint8_gemv.gemvHint8Multi3PreRotatedWithOptsNsg(x0, x1, x2, wq, ws, n0, n01, out, row_b_blk_override, nsg, s);
}

/// Multi-input pre-rotated HINT8 GEMV over `x0 [0..n0)`, `x1 [n0..n01)`, `x2 [n01..N)`.
pub fn gemvHint8PreRotatedMulti3(
    x0: mlx.mlx_array,
    x1: mlx.mlx_array,
    x2: mlx.mlx_array,
    wq: mlx.mlx_array,
    ws: mlx.mlx_array,
    n0: c_int,
    n01: c_int,
    out: mlx.mlx_dtype,
    row_b_blk_override: ?c_int,
    s: mlx.mlx_stream,
) !mlx.mlx_array {
    return hint8_gemv.gemvHint8PreRotatedMulti3(x0, x1, x2, wq, ws, n0, n01, out, row_b_blk_override, s);
}

/// Why `gemvHint8W8a16NaxPreRotated` refuses a call, or null when it takes it.
pub fn refusalW8a16NaxPreRotated(x_rot: mlx.mlx_array, wq: mlx.mlx_array, ws: mlx.mlx_array, out: mlx.mlx_dtype) ?[]const u8 {
    return hint8_gemv.refusalW8a16NaxPreRotated(x_rot, wq, ws, out);
}

/// W8A16 NAX GEMV (`M = 1..16`) over pre-rotated `x_rot [M, K]` (`bfloat16`), `wq [N, K]` (`int8`), and `ws [N]` (`f32`).
/// Supported `(bn, ks)`: `(64, 2)` or `(32, 4)`.
pub fn gemvHint8W8a16NaxPreRotated(
    x_rot: mlx.mlx_array,
    wq: mlx.mlx_array,
    ws: mlx.mlx_array,
    out: mlx.mlx_dtype,
    bn: c_int,
    ks: c_int,
    s: mlx.mlx_stream,
) !mlx.mlx_array {
    return hint8_gemv.gemvHint8W8a16NaxPreRotated(x_rot, wq, ws, out, bn, ks, s);
}

/// Why `gemvHint8W8a16NaxPreRotatedMulti3` refuses a call, or null when it takes it.
pub fn refusalW8a16NaxPreRotatedMulti3(
    x0: mlx.mlx_array,
    x1: mlx.mlx_array,
    x2: mlx.mlx_array,
    wq: mlx.mlx_array,
    ws: mlx.mlx_array,
    n_split0: c_int,
    n_split1: c_int,
    out: mlx.mlx_dtype,
) ?[]const u8 {
    return hint8_gemv.refusalW8a16NaxPreRotatedMulti3(x0, x1, x2, wq, ws, n_split0, n_split1, out);
}

/// Multi-input W8A16 NAX GEMV (`M = 1..16`) reading `x0` for `[0, n_split0)`, `x1` for `[n_split0, n_split1)`,
/// and `x2` for `[n_split1, N)`. Supported `(bn, ks)`: `(64, 2)` or `(32, 4)`.
pub fn gemvHint8W8a16NaxPreRotatedMulti3(
    x0: mlx.mlx_array,
    x1: mlx.mlx_array,
    x2: mlx.mlx_array,
    wq: mlx.mlx_array,
    ws: mlx.mlx_array,
    n_split0: c_int,
    n_split1: c_int,
    out: mlx.mlx_dtype,
    bn: c_int,
    ks: c_int,
    s: mlx.mlx_stream,
) !mlx.mlx_array {
    return hint8_gemv.gemvHint8W8a16NaxPreRotatedMulti3(x0, x1, x2, wq, ws, n_split0, n_split1, out, bn, ks, s);
}

/// Why `gemvHint8W8a16HwPreRotated` refuses a call, or null when it takes it.
pub fn refusalW8a16HwPreRotated(x_rot: mlx.mlx_array, wq: mlx.mlx_array, ws: mlx.mlx_array, out: mlx.mlx_dtype) ?[]const u8 {
    return hint8_gemv.refusalW8a16HwPreRotated(x_rot, wq, ws, out);
}

/// Direct hardware `tensor<device bfloat> x tensor<device int8_t> -> float` W8A16 NAX GEMV (`M = 1..16`) over
/// pre-rotated `x_rot [M, K]` (`bfloat16`), `wq [N, K]` (`int8`), and `ws [N]` (`f32`).
/// Supported `(bn, ks)`: `(64, 2)` or `(32, 4)`.
pub fn gemvHint8W8a16HwPreRotated(
    x_rot: mlx.mlx_array,
    wq: mlx.mlx_array,
    ws: mlx.mlx_array,
    out: mlx.mlx_dtype,
    bn: c_int,
    ks: c_int,
    s: mlx.mlx_stream,
) !mlx.mlx_array {
    return hint8_gemv.gemvHint8W8a16HwPreRotated(x_rot, wq, ws, out, bn, ks, s);
}

/// Why `gemvHint8W8a16HwPreRotatedMulti3` refuses a call, or null when it takes it.
pub fn refusalW8a16HwPreRotatedMulti3(
    x0: mlx.mlx_array,
    x1: mlx.mlx_array,
    x2: mlx.mlx_array,
    wq: mlx.mlx_array,
    ws: mlx.mlx_array,
    n_split0: c_int,
    n_split1: c_int,
    out: mlx.mlx_dtype,
) ?[]const u8 {
    return hint8_gemv.refusalW8a16HwPreRotatedMulti3(x0, x1, x2, wq, ws, n_split0, n_split1, out);
}

/// Multi-input direct hardware `bfloat x int8_t -> float` W8A16 NAX GEMV (`M = 1..16`) reading `x0` for `[0, n_split0)`,
/// `x1` for `[n_split0, n_split1)`, and `x2` for `[n_split1, N)`. Supported `(bn, ks)`: `(64, 2)` or `(32, 4)`.
pub fn gemvHint8W8a16HwPreRotatedMulti3(
    x0: mlx.mlx_array,
    x1: mlx.mlx_array,
    x2: mlx.mlx_array,
    wq: mlx.mlx_array,
    ws: mlx.mlx_array,
    n_split0: c_int,
    n_split1: c_int,
    out: mlx.mlx_dtype,
    bn: c_int,
    ks: c_int,
    s: mlx.mlx_stream,
) !mlx.mlx_array {
    return hint8_gemv.gemvHint8W8a16HwPreRotatedMulti3(x0, x1, x2, wq, ws, n_split0, n_split1, out, bn, ks, s);
}

/// Why `gemvHint8Sgm8` refuses a call, or null when it takes it.
pub fn refusalGemvHint8Sgm8(x_rot: mlx.mlx_array, wq: mlx.mlx_array, ws: mlx.mlx_array, out: mlx.mlx_dtype) ?[]const u8 {
    return hint8_gemv.refusalSgm8(x_rot, wq, ws, out);
}

/// `M = 2..8` 8x8 simdgroup_matrix W8A16 GEMV over pre-rotated `x_rot [M, K]`, RF `wq [N, K]`, and `ws [N]`.
pub fn gemvHint8Sgm8(
    x_rot: mlx.mlx_array,
    wq: mlx.mlx_array,
    ws: mlx.mlx_array,
    out: mlx.mlx_dtype,
    s: mlx.mlx_stream,
) !mlx.mlx_array {
    return hint8_gemv.gemvHint8Sgm8(x_rot, wq, ws, out, s);
}

/// Why `gemvHint8Sgm8Multi3` refuses a call, or null when it takes it.
pub fn refusalGemvHint8Sgm8Multi3(
    x0: mlx.mlx_array,
    x1: mlx.mlx_array,
    x2: mlx.mlx_array,
    wq: mlx.mlx_array,
    ws: mlx.mlx_array,
    n_split0: c_int,
    n_split1: c_int,
    out: mlx.mlx_dtype,
) ?[]const u8 {
    return hint8_gemv.refusalSgm8Multi3(x0, x1, x2, wq, ws, n_split0, n_split1, out);
}

/// Multi-input `M = 2..8` 8x8 simdgroup_matrix W8A16 GEMV reading `x0` for `[0, n_split0)`,
/// `x1` for `[n_split0, n_split1)`, and `x2` for `[n_split1, N)`.
pub fn gemvHint8Sgm8Multi3(
    x0: mlx.mlx_array,
    x1: mlx.mlx_array,
    x2: mlx.mlx_array,
    wq: mlx.mlx_array,
    ws: mlx.mlx_array,
    n_split0: c_int,
    n_split1: c_int,
    out: mlx.mlx_dtype,
    s: mlx.mlx_stream,
) !mlx.mlx_array {
    return hint8_gemv.gemvHint8Sgm8Multi3(x0, x1, x2, wq, ws, n_split0, n_split1, out, s);
}

// ── M = 1..32 NAX Narrow INT8xINT8 (`gemmI8Narrow`) & Small-M Quantizer (`quantizeActSmallM`) ──

/// Why `quantizeActSmallM` refuses a call, or null when it takes it.
pub fn refusalQuantActSmallM(x: mlx.mlx_array) ?[]const u8 {
    return hint8_gemv.refusalQuantActSmallM(x);
}

/// Fused single-pass H=256 activation rotation + quantization for `M <= 32` (`x` `[M, K]` bf16 or f32 ->
/// `QuantI8` with `q [M, K]` int8 and `s` `[M]` f32 when `!block_scaled` or `[M, K / 256]` f32 when `block_scaled`).
/// Uses the exact `splitmix64` sign table of `w8a8_block_f64` / `quantizeI8` bit for bit.
pub fn quantizeActSmallM(x: mlx.mlx_array, block_scaled: bool, s: mlx.mlx_stream) !QuantI8 {
    const qa = try hint8_gemv.quantizeActSmallM(x, block_scaled, s);
    return .{ .q = qa.q, .s = qa.s };
}

/// Why `gemmI8NarrowWithOpts` refuses a call, or null when it takes it.
pub fn refusalGemmI8NarrowWithOpts(xq: mlx.mlx_array, xs: mlx.mlx_array, wq: mlx.mlx_array, ws: mlx.mlx_array, out: mlx.mlx_dtype, bn: c_int, nsg: c_int) ?[]const u8 {
    return hint8_gemv.refusalGemmI8NarrowWithOpts(xq, xs, wq, ws, out, bn, nsg);
}

/// Narrow M=1..32 INT8xINT8 NAX GEMM (`16 x BN`, `BN = 32|64`, `NSG = 2|4` using Apple NAX `matmul2d(16, BN, 32)`):
/// supports RF (`xs [M]`, `ws [N]`) and B256F (`xs [M, K/256]`, `ws [N, K/256]`).
/// `M` bounds-checked in registers (zero extra pad kernel), `K % 256 == 0`, `N % BN == 0`.
pub fn gemmI8NarrowWithOpts(xq: mlx.mlx_array, xs: mlx.mlx_array, wq: mlx.mlx_array, ws: mlx.mlx_array, out: mlx.mlx_dtype, bn: c_int, nsg: c_int, s: mlx.mlx_stream) !mlx.mlx_array {
    return hint8_gemv.gemmI8NarrowWithOpts(xq, xs, wq, ws, out, bn, nsg, s);
}

/// Why `gemmI8Narrow` refuses a call, or null when it takes it.
pub fn refusalGemmI8Narrow(xq: mlx.mlx_array, xs: mlx.mlx_array, wq: mlx.mlx_array, ws: mlx.mlx_array, out: mlx.mlx_dtype) ?[]const u8 {
    return hint8_gemv.refusalGemmI8Narrow(xq, xs, wq, ws, out);
}

/// Narrow M=1..32 INT8xINT8 NAX GEMM (`16 x 64`, 4 SGs/TG using Apple NAX `matmul2d(16, 64, 32)`):
/// supports RF (`xs [M]`, `ws [N]`) and B256F (`xs [M, K/256]`, `ws [N, K/256]`).
/// `M` bounds-checked in registers (zero extra pad kernel), `K % 256 == 0`, `N % 64 == 0`.
pub fn gemmI8Narrow(xq: mlx.mlx_array, xs: mlx.mlx_array, wq: mlx.mlx_array, ws: mlx.mlx_array, out: mlx.mlx_dtype, s: mlx.mlx_stream) !mlx.mlx_array {
    return hint8_gemv.gemmI8Narrow(xq, xs, wq, ws, out, s);
}

/// Why `gemmI8NarrowMulti3` refuses a call, or null when it takes it.
pub fn refusalGemmI8NarrowMulti3(xq0: mlx.mlx_array, xs0: mlx.mlx_array, xq1: mlx.mlx_array, xs1: mlx.mlx_array, xq2: mlx.mlx_array, xs2: mlx.mlx_array, wq: mlx.mlx_array, ws: mlx.mlx_array, split0: c_int, split1: c_int, out: mlx.mlx_dtype, bn: c_int, nsg: c_int) ?[]const u8 {
    return hint8_gemv.refusalGemmI8NarrowMulti3(xq0, xs0, xq1, xs1, xq2, xs2, wq, ws, split0, split1, out, bn, nsg);
}

/// Narrow M=1..32 multi-stream RF INT8xINT8 NAX GEMM (`16 x BN`, `BN = 32|64`, `NSG = 2|4`):
/// dispatches rows `[0, split0)` with `(xq0, xs0)`, `[split0, split1)` with `(xq1, xs1)`, `[split1, N)` with `(xq2, xs2)`.
pub fn gemmI8NarrowMulti3(xq0: mlx.mlx_array, xs0: mlx.mlx_array, xq1: mlx.mlx_array, xs1: mlx.mlx_array, xq2: mlx.mlx_array, xs2: mlx.mlx_array, wq: mlx.mlx_array, ws: mlx.mlx_array, split0: c_int, split1: c_int, out: mlx.mlx_dtype, bn: c_int, nsg: c_int, s: mlx.mlx_stream) !mlx.mlx_array {
    return hint8_gemv.gemmI8NarrowMulti3(xq0, xs0, xq1, xs1, xq2, xs2, wq, ws, split0, split1, out, bn, nsg, s);
}

/// Why `gemmI8NarrowFused` refuses a call, or null when it takes it.
pub fn refusalGemmI8NarrowFused(x: mlx.mlx_array, wq: mlx.mlx_array, ws: mlx.mlx_array, out: mlx.mlx_dtype) ?[]const u8 {
    return w8a8.refusalGemmI8NarrowFused(x, wq, ws, out);
}

/// Single-launch fused H=256 rotation + per-256-block INT8 activation quantization + `16 x 64` NAX GEMM
/// for `1 <= M <= 16` against RF weights (`wq [N, K]` int8, `ws [N]` f32, `K % 256 == 0`, `N % 64 == 0`).
pub fn gemmI8NarrowFused(x: mlx.mlx_array, wq: mlx.mlx_array, ws: mlx.mlx_array, out: mlx.mlx_dtype, s: mlx.mlx_stream) !mlx.mlx_array {
    return w8a8.gemmI8NarrowFused(x, wq, ws, out, s);
}

// ── the kernel of each (kind, config), made once a process ──

const Made = struct { kind: Kind, cfg: Config, multi3: bool = false, kernel: mlx.mlx_fast_metal_kernel };
var made: [1024]Made = undefined;
var n_made: usize = 0;

/// The `#define` lines of a config (gemm.metal's file comment); the caller frees them.
pub fn defines(a: std.mem.Allocator, kind: Kind, cfg: Config) ![]u8 {
    return definesWithMulti3(a, kind, cfg, false);
}

fn definesWithMulti3(a: std.mem.Allocator, kind: Kind, cfg: Config, multi3: bool) ![]u8 {
    const i8k = kind == .int8;
    if (cfg.mode == 3) return std.fmt.allocPrint(a, "#define WROW {d}\n", .{@intFromBool(cfg.wrow)});
    if (cfg.mode == 2) return std.fmt.allocPrint(a, "#define TX int8_t\n#define TACC int32_t\n#define INT8 1\n#define MODE 2\n#define BM {d}\n#define BN {d}\n#define NSG {d}\n#define BK {d}\n#define SWZ {d}\n#define ORDER2D {d}\n#define SPLIT {d}\n#define FB {d}\n#define WROW {d}\n", .{
        cfg.bm, cfg.bn, cfg.nsg, cfg.bk, cfg.swz, @intFromBool(cfg.two), cfg.split, cfg.fb, @intFromBool(cfg.wrow),
    });
    return std.fmt.allocPrint(a, "#define MULTI3 {d}\n#define TX {s}\n#define TACC {s}\n#define INT8 {d}\n#define MODE {d}\n#define BM {d}\n#define BN {d}\n#define NSG {d}\n#define BK {d}\n#define SWZ {d}\n#define ORDER2D {d}\n#define SPLIT {d}\n", .{
        @intFromBool(multi3), if (i8k) "int8_t" else "bfloat", if (i8k) "int32_t" else "float", @intFromBool(i8k), cfg.mode, cfg.bm, cfg.bn, cfg.nsg, cfg.bk, cfg.swz, @intFromBool(cfg.two), cfg.split,
    });
}

/// The kernel's name: one name a text (MLX caches its libraries by name).
pub fn kernelName(a: std.mem.Allocator, kind: Kind, cfg: Config) ![:0]u8 {
    return kernelNameWithMulti3(a, kind, cfg, false);
}

fn kernelNameWithMulti3(a: std.mem.Allocator, kind: Kind, cfg: Config, multi3: bool) ![:0]u8 {
    if (cfg.mode == 3) return std.fmt.allocPrintSentinel(a, "turbonax_fold_s_b{d}{s}", .{ cfg.fb, if (cfg.wrow) "_wr" else "" }, 0);
    if (cfg.mode == 2) return std.fmt.allocPrintSentinel(a, "turbonax_gemm_fold_m2_{d}x{d}_sg{d}_s{d}{s}_k{d}_b{d}{s}", .{
        cfg.bm, cfg.bn, cfg.nsg, cfg.swz, if (cfg.two) "_2d" else "", cfg.split, cfg.fb, if (cfg.wrow) "_wr" else "",
    }, 0);
    return std.fmt.allocPrintSentinel(a, "turbonax_gemm_{s}{s}_m{d}_{d}x{d}_sg{d}_bk{d}_s{d}{s}_k{d}", .{
        @tagName(kind), if (multi3) "_m3" else "", cfg.mode, cfg.bm, cfg.bn, cfg.nsg, cfg.bk, cfg.swz, if (cfg.two) "_2d" else "", cfg.split,
    }, 0);
}

fn kernelFor(kind: Kind, cfg: Config) !mlx.mlx_fast_metal_kernel {
    return kernelForMulti3(kind, cfg, false);
}

fn kernelForMulti3(kind: Kind, cfg: Config, multi3: bool) !mlx.mlx_fast_metal_kernel {
    _ = std.c.pthread_mutex_lock(&g_kern_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_kern_mu);
    for (made[0..n_made]) |e| if (e.kind == kind and e.multi3 == multi3 and std.meta.eql(e.cfg, cfg)) return e.kernel;
    if (n_made == made.len) return error.TurboNaxTooManyKernels;
    const a = std.heap.c_allocator;
    const defs = try definesWithMulti3(a, kind, cfg, multi3);
    defer a.free(defs);
    const src = try std.fmt.allocPrintSentinel(a, "{s}{s}", .{ defs, if (cfg.mode == 3) sources.fold else sources.gemm }, 0);
    defer a.free(src);
    const name = try kernelNameWithMulti3(a, kind, cfg, multi3);
    defer a.free(name);
    const in4 = [_][*:0]const u8{ "x", "w", "xs", "ws" };
    const in8 = [_][*:0]const u8{ "xq0", "xq1", "xq2", "wq", "xs0", "xs1", "xs2", "ws" };
    const ins: []const [*:0]const u8 = if (multi3)
        in8[0..8]
    else if (cfg.mode >= 2)
        in4[0..4]
    else if (kind == .int8 and cfg.split == 1)
        in4[0..4]
    else
        in4[0..2];
    const outs = [_][*:0]const u8{"y"};
    const iv = mlx.mlx_vector_string_new_data(ins.ptr, ins.len);
    defer _ = mlx.mlx_vector_string_free(iv);
    const ov = mlx.mlx_vector_string_new_data(&outs, outs.len);
    defer _ = mlx.mlx_vector_string_free(ov);
    const hdr: [*:0]const u8 = if (cfg.mode == 3) w8a8.HEADER else sources.header;
    const kern = mlx.mlx_fast_metal_kernel_new(name.ptr, iv, ov, src.ptr, hdr, true, false);
    if (kern.ctx == null) return error.TurboNaxKernelRefused;
    made[n_made] = .{ .kind = kind, .cfg = cfg, .multi3 = multi3, .kernel = kern };
    n_made += 1;
    return kern;
}
