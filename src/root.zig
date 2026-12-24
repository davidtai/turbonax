//! TurboNAX: GEMMs on the matrix units of Apple's M5-class GPUs ("NAX": Metal's `matmul2d` tensor ops). The dense
//! GEMMs take a kernel config a shape and machine (src/tune.zig); `gather` holds the gathered GEMMs of mixture-of-experts
//! layers, every format (src/gather/); `w8a8` the int8 tile GEMM of mlx-serve's W8A8 linears (src/w8a8/); `hint8_gemv`
//! the HINT8 decode GEMV, vector Hadamard rotation, and narrow M=1..64 INT8xINT8 NAX GEMMs + small-M quantizer;
//! `mlx_gemm` MLX's own fused NAX GEMM at a tile of the caller's, with MLX's words (src/mlx_gemm/). The dense entry
//! points, all y = x . w^T with the weight stored [N, K]:
//!
//!   - `gemmI8`: int8 x int8, the sums in int32 (exact), each output scaled once: y[m, n] = T(float(sum) * xs[m] *
//!     ws[n]) in that order, with one f32 scale an x row (`xs` [M]) and a w row (`ws` [N]) (`I8-H256-RF`, `HINT8-RF`).
//!   - `gemmBf16`: bf16 x bf16, the sums in f32, y = T(sum).
//!   - `gemmI8Block`: int8 x int8 with an f32 fold every K-block of 32, 64, 128 or 256 (`HINT8` = `I8-H256-B256F` for
//!     K > 256 when 256 | K; docs/int8-formats.md's `B` and `B/R` folds), on gemm.metal's cooperative tile (config mode
//!     2) or w8a8_fold.metal's per-SIMD-group MMAs (mode 3; N a multiple of 64).
//!   - `gemvHint8*` / `rotateHint8*`: unquantized-activation W8A16 decode GEMV (`M = 1..16`, single & Multi3) and
//!     Hadamard rotation (`H = 64, 128, 256`).
//!   - `quantizeActSmallM` / `gemmI8Narrow*`: fused small-M H=256 quantizer and narrow `BM x BN` INT8xINT8 NAX GEMM
//!     (`M = 1..64`, RF and B256F, single & Multi3).
//!
//! T is bf16, f16 or f32. M is any row count (one pipeline serves every M); N is any width; K is a multiple of 64.
//! The arrays are MLX arrays and the launch is an MLX custom Metal kernel on the caller's stream.
//!
//! Imports: `sdk`, from the consumer: `sdk.mlx` (mlx-c's bindings, shaped as mlx-serve's `mlx/ffi.zig` declares
//! them, with `check` and `getShape`) and `sdk.mlx_device.naxAvailable()`; `gather` also reads `sdk.log` and
//! `sdk.nax_host` (the consumer's fp4/fp8 scale decode, its bf16 sigmoid table, MLX's steel headers; mlx-serve's
//! `src/sdk/nax_host.zig`). mlx-serve's plugin kit root has all of them, so a plugin passes the kit's root module as
//! `sdk`. The kit this repository is tested against is pinned in build.zig.zon (`mlx_serve_kit`, build.zig `suite`).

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
/// The reference HINT8 row quantizer's Metal functions (`w8a8.RQ_HEADER`, src/w8a8/rq.metal), for a consumer's
/// int8-row kernels.
pub const RQ_HEADER = w8a8.RQ_HEADER;
/// Native HINT8 decode GEMV (`M = 1..16`, unquantized activations x int8 weights) (src/w8a8/hint8_gemv.zig).
pub const hint8_gemv = @import("w8a8/hint8_gemv.zig");
/// The Qwen4 HINT8 decode entry points `hint8_gemv` does not hold: the pipelined and fused GEMVs, the LM-head GEMVs
/// with their argmax and top-k (HINT8, Q4-G64, Q2-G64), the affine Q4-G64 GEMV, the hardware W8A16 GEMV, and the
/// block-major B256F and fused narrow int8 GEMMs (src/w8a8/hint8_decode.zig).
pub const hint8_decode = @import("w8a8/hint8_decode.zig");
/// The retrofit converters: an NVFP4, MXFP8 or 8-bit affine expert bank or linear to `I8-H<h>-RF` on the GPU, in one
/// pass (src/w8a8/hint8_convert.zig).
pub const hint8_convert = @import("w8a8/hint8_convert.zig");
/// HINT8 3D MoE kernels: the prefill cooperative NAX GEMM and the decode gather-GEMV (src/w8a8/hint8_moe.zig).
pub const hint8_moe = @import("w8a8/hint8_moe.zig");
/// Fused BF16 3D MoE decode gather-GEMV kernels (`M = 1..4`, Stage 1 + SwiGLU and the Stage 2 weighted sum)
/// (src/w8a8/bf16_moe.zig).
pub const bf16_moe = @import("w8a8/bf16_moe.zig");
/// Fused HINT8 MoE prefill (Stage 1 SwiGLU + H256 quantizer, Stage 2 scatter-reduce) and the multi-row decode GEMVs
/// (src/w8a8/hint8_moe_fused.zig).
pub const hint8_moe_fused = @import("w8a8/hint8_moe_fused.zig");
/// The hardware NAX W8A16 GEMV over `I8-H256-B256F` weights (`M = 1..16`) (src/w8a8/hint8_w8a16_b256.zig).
pub const hint8_w8a16_b256 = @import("w8a8/hint8_w8a16_b256.zig");
/// HINT4 4-bit LUT MoE kernels (`L4G16`, `L4G16-M8`, `L4G32`) (src/hint4l/).
pub const hint4l = @import("hint4l/hint4l.zig");
/// Qwen4's fused kernels: the 4-stream hyper-connections, the GDN and attention H256 epilogues, the per-layer
/// embedding and the GDN chunked prefill (src/qwen4/).
pub const qwen4 = @import("qwen4/qwen4.zig");
/// Query-sparse attention (QSA): the fused block score, the radix top-k select, and the sparse prefill and decode
/// gather SDPA (src/attention/qsa.zig).
pub const qsa = @import("attention/qsa.zig");
/// The `hint8-rf` pack (README "The hint8-rf pack"), MLX-free: its reader (`rf`), safetensors files (`files`), writer
/// (`writer`) and the retrofit sources' dequantize (`retrofit`) (src/pack/).
pub const pack = struct {
    pub const rf = @import("pack/rf.zig");
    pub const files = @import("pack/files.zig");
    pub const writer = @import("pack/writer.zig");
    pub const retrofit = @import("pack/retrofit.zig");
};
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

/// The machine key of the tuning table: `tune.machineKey` of the GPU architecture MLX reports ("" when it reports none).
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
    const a = tune.machineKey(std.mem.span(cstr));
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
    if (gemmThreadgroups(cfg, d.m, d.n, noDeadTgEnabled()) * cfg.split * cfg.nsg * 32 > std.math.maxInt(c_int)) return "the grid is too large";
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

fn gemmThreadgroups(cfg: Config, m: c_int, n: c_int, no_dead_tg: bool) i64 {
    if (no_dead_tg) return ceilDiv(m, cfg.bm) * ceilDiv(n, cfg.bn);
    return threadgroups(cfg, m, n);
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
    const split = cfg.split > 1;
    const no_dead_tg = noDeadTgEnabled();
    const cfg_key = GemmCfgKey{
        .kind = kind,
        .m = d.m,
        .n = d.n,
        .k = d.k,
        .out_dt = out,
        .cfg = cfg,
        .no_dead_tg = no_dead_tg,
    };
    _ = std.c.pthread_mutex_lock(&g_kern_mu);
    const c = g_gemm_cfgs.get(cfg_key) orelse blk_gcfg: {
        const mc = mlx.mlx_fast_metal_kernel_config_new();
        errdefer {
            _ = mlx.mlx_fast_metal_kernel_config_free(mc);
            _ = std.c.pthread_mutex_unlock(&g_kern_mu);
        }
        const acc: mlx.mlx_dtype = if (kind == .int8) .int32 else .float32;
        // Split-K: the GEMM's output is the [split * M, N] slice sums; `reduce` adds them and applies the epilogue.
        const osh = [_]c_int{ d.m * cfg.split, d.n };
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(mc, &osh, osh.len, if (split) acc else out));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(mc, @intCast(gemmThreadgroups(cfg, d.m, d.n, no_dead_tg) * cfg.split * cfg.nsg * 32), 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(mc, cfg.nsg * 32, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(mc, "N", d.n));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(mc, "K", d.k));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(mc, "T", out));
        try g_gemm_cfgs.put(std.heap.c_allocator, cfg_key, mc);
        break :blk_gcfg mc;
    };
    _ = std.c.pthread_mutex_unlock(&g_kern_mu);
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

fn getReduceCfg(m: c_int, n: c_int, split: c_int, out: mlx.mlx_dtype) !mlx.mlx_fast_metal_kernel_config {
    const cfg_key = ReduceCfgKey{ .m = m, .n = n, .split = split, .out_dt = out };
    _ = std.c.pthread_mutex_lock(&g_kern_mu);
    const c = g_reduce_cfgs.get(cfg_key) orelse blk_rcfg: {
        const mc = mlx.mlx_fast_metal_kernel_config_new();
        errdefer {
            _ = mlx.mlx_fast_metal_kernel_config_free(mc);
            _ = std.c.pthread_mutex_unlock(&g_kern_mu);
        }
        const osh = [_]c_int{ m, n };
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(mc, &osh, osh.len, out));
        const total: i64 = @as(i64, m) * n; // refusal() bounds it
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(mc, @intCast(@divTrunc(total + 255, 256) * 256), 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(mc, 256, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(mc, "N", n));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(mc, "S", split));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(mc, "T", out));
        try g_reduce_cfgs.put(std.heap.c_allocator, cfg_key, mc);
        break :blk_rcfg mc;
    };
    _ = std.c.pthread_mutex_unlock(&g_kern_mu);
    return c;
}

/// The split-K pass (kernels/reduce.metal): y[m, n] = epilogue(sum over s of part[s * M + m, n]).
fn reduce(kind: Kind, part: mlx.mlx_array, xs: ?mlx.mlx_array, ws: ?mlx.mlx_array, m: c_int, n: c_int, split: c_int, out: mlx.mlx_dtype, s: mlx.mlx_stream) !mlx.mlx_array {
    const kern = try reduceKernel(kind);
    const c = try getReduceCfg(m, n, split, out);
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

const GemmCfgKey = struct {
    kind: Kind,
    m: c_int,
    n: c_int,
    k: c_int,
    out_dt: mlx.mlx_dtype,
    cfg: Config,
    no_dead_tg: bool,
};
const GemmBlockCfgKey = struct {
    m: c_int,
    n: c_int,
    k: c_int,
    out_dt: mlx.mlx_dtype,
    cfg: Config,
    no_dead_tg: bool,
};
const ReduceCfgKey = struct {
    m: c_int,
    n: c_int,
    split: c_int,
    out_dt: mlx.mlx_dtype,
};
var g_kern_mu: std.c.pthread_mutex_t = .{};
var g_gemm_cfgs: std.AutoHashMapUnmanaged(GemmCfgKey, mlx.mlx_fast_metal_kernel_config) = .{};
var g_gemm_blk_cfgs: std.AutoHashMapUnmanaged(GemmBlockCfgKey, mlx.mlx_fast_metal_kernel_config) = .{};
var g_reduce_cfgs: std.AutoHashMapUnmanaged(ReduceCfgKey, mlx.mlx_fast_metal_kernel_config) = .{};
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

var g_w17h_tune_mode: std.atomic.Value(u8) = std.atomic.Value(u8).init(255);
var g_w17h_ovr_state: std.atomic.Value(u8) = std.atomic.Value(u8).init(0);
var g_w17h_ovr_mu: std.c.pthread_mutex_t = .{};
var g_w17h_ovr: tune.ShapeOverrides = .{};
var g_mode2_pipe: std.atomic.Value(u8) = std.atomic.Value(u8).init(255);
var g_no_dead_tg: std.atomic.Value(u8) = std.atomic.Value(u8).init(255);

fn envBoolFlag(cache: *std.atomic.Value(u8), name: [*:0]const u8) bool {
    const cached = cache.load(.acquire);
    if (cached != 255) return cached != 0;
    var parsed: u8 = 0;
    if (std.c.getenv(name)) |ptr| {
        const val = std.mem.span(ptr);
        if (std.mem.eql(u8, val, "1")) {
            parsed = 1;
        } else if (std.mem.eql(u8, val, "0")) {
            parsed = 0;
        } else {
            std.debug.panic("turbonax: refused: {s}=\"{s}\" is not 0 or 1\n", .{ name, val });
        }
    }
    cache.store(parsed, .release);
    return parsed != 0;
}

/// `TNX_GEMM_MODE2_PIPE`: unset or 0 (default), or 1 (double-buffered mode-2 fold). Any other value is refused by name.
fn mode2PipeEnabled() bool {
    return envBoolFlag(&g_mode2_pipe, "TNX_GEMM_MODE2_PIPE");
}

/// `TNX_GEMM_NO_DEAD_TG`: unset or 0 (default), or 1 (exact TM * TN grid with compact partial end bands). Any other value is refused by name.
fn noDeadTgEnabled() bool {
    return envBoolFlag(&g_no_dead_tg, "TNX_GEMM_NO_DEAD_TG");
}

/// Test helper: clear once-cached GEMM env flags so parity tests can toggle them within one process.
pub fn resetGemmEnvCacheForTest() void {
    g_mode2_pipe.store(255, .release);
    g_no_dead_tg.store(255, .release);
    g_w17h_tune_mode.store(255, .release);
    _ = std.c.pthread_mutex_lock(&g_w17h_ovr_mu);
    g_w17h_ovr.len = 0;
    g_w17h_ovr_state.store(0, .release);
    _ = std.c.pthread_mutex_unlock(&g_w17h_ovr_mu);
}

/// `TNX_GEMM_W17H_TUNE`: unset or 0 (no preset), or preset 1..4 (w17hPreset). Any other value is refused by name.
fn w17hTuneMode() u8 {
    const cached = g_w17h_tune_mode.load(.acquire);
    if (cached != 255) return cached;
    var parsed: u8 = 0;
    if (std.c.getenv("TNX_GEMM_W17H_TUNE")) |ptr| {
        const val = std.mem.span(ptr);
        if (val.len == 1 and val[0] >= '0' and val[0] <= '4') {
            parsed = val[0] - '0';
        } else {
            std.debug.panic("turbonax: refused: TNX_GEMM_W17H_TUNE=\"{s}\" is not 0, 1, 2, 3 or 4\n", .{val});
        }
    }
    g_w17h_tune_mode.store(parsed, .release);
    return parsed;
}

/// The `TNX_GEMM_W17H_OVR` tile for an N x K call (tune.parseShapeOverrides), read once. A spec it cannot take is
/// refused by name at the first block GEMM (the load's warm-up), never skipped.
fn w17hOverride(n: c_int, k: c_int) ?Config {
    if (g_w17h_ovr_state.load(.acquire) == 0) {
        _ = std.c.pthread_mutex_lock(&g_w17h_ovr_mu);
        defer _ = std.c.pthread_mutex_unlock(&g_w17h_ovr_mu);
        if (g_w17h_ovr_state.load(.monotonic) == 0) {
            if (std.c.getenv("TNX_GEMM_W17H_OVR")) |ptr| {
                const raw = std.mem.span(ptr);
                if (tune.parseShapeOverrides(raw, &g_w17h_ovr)) |why| {
                    std.debug.panic("turbonax: refused: TNX_GEMM_W17H_OVR=\"{s}\": {s}\n", .{ raw, why });
                }
            }
            g_w17h_ovr_state.store(1, .release);
        }
    }
    return g_w17h_ovr.get(n, k);
}

fn w17hPreset(mode: u8, m: c_int, n: c_int, k: c_int) ?Config {
    if (mode == 0) return null;
    const swz_hi: c_int = if (mode == 3 and m >= 12288) 4 else 3;
    if (mode <= 3) {
        if (n == 12288 and k == 2048 and m >= 12288) {
            return .{ .mode = 2, .bm = 128, .bn = 64, .nsg = 8, .swz = 4, .two = true };
        }
        if (n == 2048 and k == 512) {
            return .{ .mode = 2, .bm = 64, .bn = 128, .nsg = 8, .swz = swz_hi, .two = true };
        }
        if (mode >= 2) {
            if ((n == 9856 and k == 2048) or (n == 10240 and k == 1024)) {
                return .{ .mode = 2, .bm = 64, .bn = 128, .nsg = 8, .swz = swz_hi, .two = true };
            }
        }
        if (mode == 3 and m >= 12288) {
            if (n == 2048 and k == 4096) {
                return .{ .mode = 2, .bm = 128, .bn = 64, .nsg = 8, .swz = 4, .two = false };
            }
            if (n == 1024 and k == 2048) {
                return .{ .mode = 2, .bm = 128, .bn = 64, .nsg = 8, .swz = 4, .two = true };
            }
        }
        return null;
    }
    if (mode == 4) {
        if ((n == 12288 and k == 2048) or (n == 9856 and k == 2048) or (n == 10240 and k == 1024)) {
            return .{ .mode = 2, .bm = 128, .bn = 128, .nsg = 16, .swz = 3, .two = true };
        }
        if (n == 2048 and k == 512) {
            return .{ .mode = 2, .bm = 64, .bn = 128, .nsg = 8, .swz = 3, .two = true };
        }
        if (n == 2048 and k == 4096) {
            return .{ .mode = 2, .bm = 128, .bn = 64, .nsg = 8, .swz = 4, .two = true };
        }
    }
    return null;
}

/// The config `gemmI8Block` takes for format `f` (its fold; the rotation is the caller's) at this machine and shape:
/// the block table's tile (tune.block_rows) with the format's fold, or null for a format with no fold (`R`).
pub fn blockConfigFor(f: w8a8_block_f64.Format, m: c_int, n: c_int, k: c_int) ?Config {
    const arch = machine();
    const t_base = tune.pick(&tune.block_rows, arch, .int8, m, n, k);
    var t = t_base;
    if (m >= 2048 and std.mem.eql(u8, arch, "applegpu_g17d") and f.scale == .block and f.h == 256 and f.b == 256 and !f.wrow) {
        if (w17hPreset(w17hTuneMode(), m, n, k)) |cfg_preset| t = cfg_preset;
        if (w17hOverride(n, k)) |cfg_ovr| t = cfg_ovr;
    }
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
    return gemmI8BlockImpl(x, w, xs, ws, cfg, out, s, null);
}

pub const FinalDn = struct { det: hint8_moe_fused.Det5Deferred, gate: mlx.mlx_array };

/// Unreduced split-K FP32 slice partials `[split * M, N]` and validated `split` count (`> 1`)
/// emitted by `gemmI8BlockSplitPartials`.
pub const SplitPartials = struct {
    partials: mlx.mlx_array,
    split: c_int,

    pub fn deinit(self: *SplitPartials) void {
        _ = mlx.mlx_array_free(self.partials);
    }
};

/// Exposes raw split-K FP32 slice partials `[cfg.split * M, N]` from the exact validated `gemmI8Block`
/// producer (`cfg.split > 1`) and cached kernel configs, skipping the standalone `reduce` / `reduceWrow`
/// pass so a fused epilogue (e.g. `hint8_moe_fused.swigluQuantHint8FromSplitKExactBf16`) can consume them
/// directly. Refuses with `error.TurboNaxBadShape` if `cfg.split <= 1` or `refusalBlock` rejects the call.
pub fn gemmI8BlockSplitPartials(
    x: mlx.mlx_array,
    w: mlx.mlx_array,
    xs: mlx.mlx_array,
    ws: mlx.mlx_array,
    cfg: Config,
    out: mlx.mlx_dtype,
    s: mlx.mlx_stream,
) !SplitPartials {
    if (cfg.split <= 1) return error.TurboNaxBadShape;
    const y = try gemmI8BlockCore(x, w, xs, ws, cfg, out, s, null);
    return .{ .partials = y, .split = cfg.split };
}

fn gemmI8BlockCore(x: mlx.mlx_array, w: mlx.mlx_array, xs: mlx.mlx_array, ws: mlx.mlx_array, cfg: Config, out: mlx.mlx_dtype, s: mlx.mlx_stream, final: ?FinalDn) !mlx.mlx_array {
    if (refusalBlock(cfg, x, w, xs, ws, out)) |why| {
        std.debug.print("turbonax: refused: {s}\n", .{why});
        return error.TurboNaxBadShape;
    }
    const d = try dims(x, w);
    var ins = [10]mlx.mlx_array{ x, w, xs, ws, undefined, undefined, undefined, undefined, undefined, undefined };
    if (final) |f| {
        if (cfg.mode != 2 or cfg.split != 1 or cfg.wrow or cfg.fb != 256 or out != .bfloat16 or
            d.k != 512 or d.n != 2048 or d.m > 1048576) return error.TurboNaxBadShape;
        ins[4..].* = .{ f.det.y_acc, f.det.ht_key, f.det.ht_val, f.det.ovf_bloom, f.det.ht_stat, f.gate };
        const types = [_]mlx.mlx_dtype{ .int32, .uint32, .int32, .uint32, .uint32, .bfloat16 };
        const counts = [_]c_int{ d.m, 524288, 524288, 4096, 1, d.m };
        for (ins[4..], types, counts, 0..) |arr, dt, count, i| {
            if (arr.ctx == null or mlx.mlx_array_dtype(arr) != dt) return error.TurboNaxBadShape;
            const sh = mlx.getShape(arr);
            if (i == 0) {
                if (sh.len != 2 or sh[0] != count or sh[1] != d.n) return error.TurboNaxBadShape;
            } else if (sh.len != 1 or sh[0] != count) return error.TurboNaxBadShape;
        }
    }
    const kern = try kernelForImpl(.int8, cfg, final != null);
    const split = cfg.split > 1;
    const no_dead_tg = (cfg.mode != 3) and noDeadTgEnabled();
    const cfg_key = GemmBlockCfgKey{
        .m = d.m,
        .n = d.n,
        .k = d.k,
        .out_dt = out,
        .cfg = cfg,
        .no_dead_tg = no_dead_tg,
    };
    _ = std.c.pthread_mutex_lock(&g_kern_mu);
    const c = g_gemm_blk_cfgs.get(cfg_key) orelse blk_bcfg: {
        const mc = mlx.mlx_fast_metal_kernel_config_new();
        errdefer {
            _ = mlx.mlx_fast_metal_kernel_config_free(mc);
            _ = std.c.pthread_mutex_unlock(&g_kern_mu);
        }
        const osh = [_]c_int{ d.m * cfg.split, d.n };
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(mc, &osh, osh.len, if (split) .float32 else out));
        if (cfg.mode == 3) {
            try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(mc, @intCast(ceilDiv(d.n, 128) * 256), @intCast(ceilDiv(d.m, 64)), 1));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(mc, 256, 1, 1));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(mc, "FB", cfg.fb));
        } else {
            try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(mc, @intCast(gemmThreadgroups(cfg, d.m, d.n, no_dead_tg) * cfg.split * cfg.nsg * 32), 1, 1));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(mc, cfg.nsg * 32, 1, 1));
        }
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(mc, "N", d.n));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(mc, "K", d.k));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(mc, "T", out));
        try g_gemm_blk_cfgs.put(std.heap.c_allocator, cfg_key, mc);
        break :blk_bcfg mc;
    };
    _ = std.c.pthread_mutex_unlock(&g_kern_mu);
    const iv = mlx.mlx_vector_array_new_data(&ins, if (final != null) 10 else 4);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, kern, iv, c, s));
    var y = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(y);
    try mlx.check(mlx.mlx_vector_array_get(&y, ov, 0));
    return y;
}

pub fn gemmI8BlockImpl(x: mlx.mlx_array, w: mlx.mlx_array, xs: mlx.mlx_array, ws: mlx.mlx_array, cfg: Config, out: mlx.mlx_dtype, s: mlx.mlx_stream, final: ?FinalDn) !mlx.mlx_array {
    const y = try gemmI8BlockCore(x, w, xs, ws, cfg, out, s, final);
    if (cfg.split <= 1) return y;
    defer _ = mlx.mlx_array_free(y);
    const d = try dims(x, w);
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
        if (gemmThreadgroups(cfg, d.m, d.n, noDeadTgEnabled()) * cfg.split * cfg.nsg * 32 > std.math.maxInt(c_int)) return "the grid is too large";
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
    const c = try getReduceCfg(m, n, split, out);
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

/// One operand quantized + rotated in a single launch (`quantizeI8WithRot`): codes `q` int8 [rows, K],
/// f32 scales `s` ([K / b, rows] or [rows]), and rotated activations `x_rot` [rows, K] (bf16 or f32).
pub const QuantI8WithRot = struct {
    q: mlx.mlx_array,
    s: mlx.mlx_array,
    x_rot: mlx.mlx_array,

    pub fn deinit(qa: *QuantI8WithRot) void {
        _ = mlx.mlx_array_free(qa.q);
        _ = mlx.mlx_array_free(qa.s);
        _ = mlx.mlx_array_free(qa.x_rot);
    }
};

/// Why `quantizeI8` refuses, or null.
pub fn refusalQuant(x: mlx.mlx_array, f: w8a8_block_f64.Format) ?[]const u8 {
    const sh = mlx.getShape(x);
    if (sh.len != 2 or sh[0] < 1) return "x must be [M, K] with M at least 1";
    if (sh[0] > @divTrunc(std.math.maxInt(c_int), 256)) return "M is too large for the quantization grid";
    const dt = mlx.mlx_array_dtype(x);
    if (dt != .bfloat16 and dt != .float32) return "x must be bf16 or f32";
    if (sh[1] < 64 or @rem(sh[1], 64) != 0 or sh[1] > max_k) return "K must be a multiple of 64 from 64 to 65536";
    if (f.h > 256) return "the rotation must be at most 256";
    if (f.invalid(@intCast(sh[1]))) |why| return why;
    return null;
}

fn quantFastMode() u8 {
    if (std.c.getenv("TNX_QUANT_FAST")) |ptr| {
        const val = std.mem.span(ptr);
        if (std.mem.eql(u8, val, "2")) return 2;
        if (std.mem.eql(u8, val, "1") or std.mem.eql(u8, val, "true")) return 1;
    }
    return 0;
}

const QuantCfgKey = struct {
    m: c_int,
    k: c_int,
    h: c_int,
    b: c_int,
    fast_mode: u8,
};
const QuantRotCfgKey = struct {
    m: c_int,
    k: c_int,
    h: c_int,
    b: c_int,
    fast_mode: u8,
    rot_dt: mlx.mlx_dtype,
};
var g_quant_cfgs: std.AutoHashMapUnmanaged(QuantCfgKey, mlx.mlx_fast_metal_kernel_config) = .{};
var g_quant_rot_cfgs: std.AutoHashMapUnmanaged(QuantRotCfgKey, mlx.mlx_fast_metal_kernel_config) = .{};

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
    const h_val: c_int = @intCast(f.h);
    const fast_mode: u8 = if (b == 256 and h_val == 256 and @rem(k, 256) == 0 and m >= 512) quantFastMode() else 0;
    const kern = try quantKernel(mlx.mlx_array_dtype(x) == .float32, fast_mode);
    const cfg_key = QuantCfgKey{ .m = m, .k = k, .h = h_val, .b = b, .fast_mode = fast_mode };
    _ = std.c.pthread_mutex_lock(&g_kern_mu);
    const c = g_quant_cfgs.get(cfg_key) orelse blk_qcfg: {
        const cfg = mlx.mlx_fast_metal_kernel_config_new();
        errdefer {
            _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
            _ = std.c.pthread_mutex_unlock(&g_kern_mu);
        }
        const qsh = [_]c_int{ m, k };
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &qsh, qsh.len, .int8));
        const nb: c_int = if (b == 0) 1 else @divExact(k, b);
        const ssh_block = [_]c_int{ nb, m };
        const ssh_row = [_]c_int{m};
        if (b == 0) try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &ssh_row, ssh_row.len, .float32)) else try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &ssh_block, ssh_block.len, .float32));
        const sg0: c_int = if (h_val > 32) h_val else 32;
        const sg: c_int = if (b > sg0) b else sg0;
        const nseg: c_int = @divExact(k, sg);
        const grid_x: c_int = switch (fast_mode) {
            2 => @divTrunc(m + 3, 4) * 256,
            1 => @divTrunc(m + 7, 8) * 256,
            else => m * 256,
        };
        const grid_y: c_int = if (b > 0) @divTrunc(nseg + 7, 8) else 1;
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, grid_x, grid_y, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, 256, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "K", k));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "H", h_val));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "B", b));
        const invb: u32 = if (f.h == 0) 0 else @bitCast(w8a8_block_f64.invSqrt(f.h));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "INVB", @bitCast(invb)));
        try g_quant_cfgs.put(std.heap.c_allocator, cfg_key, cfg);
        break :blk_qcfg cfg;
    };
    _ = std.c.pthread_mutex_unlock(&g_kern_mu);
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

/// Fused single-launch rotation + quantization (`EMIT_ROT=1` on `turbonax_quant_*`):
/// computes identical `(q, s)` to `quantizeI8` AND emits rotated `x_rot [M, K]` (`rot_dt`: `.bfloat16` or `.float32`)
/// matching `rotateHint8` bit-for-bit using the exact same SplitMix64 sign table and FWHT butterflies.
pub fn quantizeI8WithRot(
    x: mlx.mlx_array,
    f: w8a8_block_f64.Format,
    side: w8a8_block_f64.Side,
    rot_dt: mlx.mlx_dtype,
    s: mlx.mlx_stream,
) !QuantI8WithRot {
    if (refusalQuant(x, f)) |why| {
        std.debug.print("turbonax: refused: {s}\n", .{why});
        return error.TurboNaxBadShape;
    }
    if (rot_dt != .bfloat16 and rot_dt != .float32) {
        std.debug.print("turbonax: refused: rot_dt must be bf16 or f32\n", .{});
        return error.TurboNaxBadShape;
    }
    const sh = mlx.getShape(x);
    const m = sh[0];
    const k = sh[1];
    const per_row = f.scale == .row or (f.scale == .block and f.wrow and side == .w);
    const b: c_int = if (per_row) 0 else @intCast(f.b);
    const h_val: c_int = @intCast(f.h);
    const fast_mode: u8 = if (b == 256 and h_val == 256 and @rem(k, 256) == 0 and m >= 512) quantFastMode() else 0;
    const kern = try quantRotKernel(mlx.mlx_array_dtype(x) == .float32, fast_mode);
    const cfg_key = QuantRotCfgKey{ .m = m, .k = k, .h = h_val, .b = b, .fast_mode = fast_mode, .rot_dt = rot_dt };
    _ = std.c.pthread_mutex_lock(&g_kern_mu);
    const c = g_quant_rot_cfgs.get(cfg_key) orelse blk_qrcfg: {
        const cfg = mlx.mlx_fast_metal_kernel_config_new();
        errdefer {
            _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
            _ = std.c.pthread_mutex_unlock(&g_kern_mu);
        }
        const qsh = [_]c_int{ m, k };
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &qsh, qsh.len, .int8));
        const nb: c_int = if (b == 0) 1 else @divExact(k, b);
        const ssh_block = [_]c_int{ nb, m };
        const ssh_row = [_]c_int{m};
        if (b == 0) try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &ssh_row, ssh_row.len, .float32)) else try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &ssh_block, ssh_block.len, .float32));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &qsh, qsh.len, rot_dt));
        const sg0: c_int = if (h_val > 32) h_val else 32;
        const sg: c_int = if (b > sg0) b else sg0;
        const nseg: c_int = @divExact(k, sg);
        const grid_x: c_int = switch (fast_mode) {
            2 => @divTrunc(m + 3, 4) * 256,
            1 => @divTrunc(m + 7, 8) * 256,
            else => m * 256,
        };
        const grid_y: c_int = if (b > 0) @divTrunc(nseg + 7, 8) else 1;
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, grid_x, grid_y, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, 256, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "K", k));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "H", h_val));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "B", b));
        const invb: u32 = if (f.h == 0) 0 else @bitCast(w8a8_block_f64.invSqrt(f.h));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "INVB", @bitCast(invb)));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "ROT_T", rot_dt));
        try g_quant_rot_cfgs.put(std.heap.c_allocator, cfg_key, cfg);
        break :blk_qrcfg cfg;
    };
    _ = std.c.pthread_mutex_unlock(&g_kern_mu);
    const ins = [2]mlx.mlx_array{ x, try signTable(k) };
    const iv = mlx.mlx_vector_array_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, kern, iv, c, s));
    var out: QuantI8WithRot = .{
        .q = mlx.mlx_array_new(),
        .s = mlx.mlx_array_new(),
        .x_rot = mlx.mlx_array_new(),
    };
    errdefer out.deinit();
    try mlx.check(mlx.mlx_vector_array_get(&out.q, ov, 0));
    try mlx.check(mlx.mlx_vector_array_get(&out.s, ov, 1));
    try mlx.check(mlx.mlx_vector_array_get(&out.x_rot, ov, 2));
    return out;
}

var quant_kernels: [6]?mlx.mlx_fast_metal_kernel = .{ null, null, null, null, null, null };
var quant_rot_kernels: [6]?mlx.mlx_fast_metal_kernel = .{ null, null, null, null, null, null };

fn quantRotKernel(f32_in: bool, fast_mode: u8) !mlx.mlx_fast_metal_kernel {
    _ = std.c.pthread_mutex_lock(&g_kern_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_kern_mu);
    const idx: usize = (@as(usize, fast_mode) << 1) | @as(usize, @intFromBool(f32_in));
    const slot = &quant_rot_kernels[idx];
    if (slot.*) |kern| return kern;
    const names = [_][*:0]const u8{ "x", "sgn" };
    const outs = [_][*:0]const u8{ "q", "s", "x_rot" };
    const iv = mlx.mlx_vector_string_new_data(&names, names.len);
    defer _ = mlx.mlx_vector_string_free(iv);
    const ov = mlx.mlx_vector_string_new_data(&outs, outs.len);
    defer _ = mlx.mlx_vector_string_free(ov);
    const kname: [*:0]const u8 = switch (fast_mode) {
        2 => if (f32_in) "turbonax_quant_rot_fast2_f32" else "turbonax_quant_rot_fast2_bf16",
        1 => if (f32_in) "turbonax_quant_rot_fast_f32" else "turbonax_quant_rot_fast_bf16",
        else => if (f32_in) "turbonax_quant_rot_f32" else "turbonax_quant_rot_bf16",
    };
    const hdr: [*:0]const u8 = switch (fast_mode) {
        2 => "#define EMIT_ROT 1\n#define QUANT_FAST 2\n" ++ w8a8.HEADER,
        1 => "#define EMIT_ROT 1\n#define QUANT_FAST 1\n" ++ w8a8.HEADER,
        else => "#define EMIT_ROT 1\n" ++ w8a8.HEADER,
    };
    const kern = mlx.mlx_fast_metal_kernel_new(kname, iv, ov, sources.quant, hdr, true, false);
    if (kern.ctx == null) return error.TurboNaxKernelRefused;
    slot.* = kern;
    return kern;
}

fn quantKernel(f32_in: bool, fast_mode: u8) !mlx.mlx_fast_metal_kernel {
    _ = std.c.pthread_mutex_lock(&g_kern_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_kern_mu);
    const idx: usize = (@as(usize, fast_mode) << 1) | @as(usize, @intFromBool(f32_in));
    const slot = &quant_kernels[idx];
    if (slot.*) |kern| return kern;
    const names = [_][*:0]const u8{ "x", "sgn" };
    const outs = [_][*:0]const u8{ "q", "s" };
    const iv = mlx.mlx_vector_string_new_data(&names, names.len);
    defer _ = mlx.mlx_vector_string_free(iv);
    const ov = mlx.mlx_vector_string_new_data(&outs, outs.len);
    defer _ = mlx.mlx_vector_string_free(ov);
    const kname: [*:0]const u8 = switch (fast_mode) {
        2 => if (f32_in) "turbonax_quant_fast2_f32" else "turbonax_quant_fast2_bf16",
        1 => if (f32_in) "turbonax_quant_fast_f32" else "turbonax_quant_fast_bf16",
        else => if (f32_in) "turbonax_quant_f32" else "turbonax_quant_bf16",
    };
    const hdr: [*:0]const u8 = switch (fast_mode) {
        2 => "#define QUANT_FAST 2\n" ++ w8a8.HEADER,
        1 => "#define QUANT_FAST 1\n" ++ w8a8.HEADER,
        else => w8a8.HEADER,
    };
    const kern = mlx.mlx_fast_metal_kernel_new(kname, iv, ov, sources.quant, hdr, true, false);
    if (kern.ctx == null) return error.TurboNaxKernelRefused;
    slot.* = kern;
    return kern;
}

var g_sign_mu: std.c.pthread_mutex_t = .{};
const SignTable = struct { k: c_int, a: mlx.mlx_array };
var sign_tables: [64]SignTable = undefined;
var n_sign_tables: usize = 0;

/// σ[k] for k < K as f32 ±1 (the rotation's signs, from splitmix64), made once a K a process.
pub fn signTable(k: c_int) !mlx.mlx_array {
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

/// Why `gemvHint8PreRotatedWithOptsNsg` refuses a call, or null when it takes it.
pub fn refusalGemvHint8PreRotatedNsg(x_rot: mlx.mlx_array, wq: mlx.mlx_array, ws: mlx.mlx_array, out: mlx.mlx_dtype, nsg: c_int) ?[]const u8 {
    return hint8_gemv.refusalPreRotatedNsg(x_rot, wq, ws, out, nsg);
}

/// Native HINT8 decode GEMV (`M = 1..16`) over pre-rotated `x_rot [M, K]` (bf16 or f32) with explicit `NSG` (`2` or `4`;
/// any other value is refused by name).
pub fn gemvHint8PreRotatedWithOptsNsg(x_rot: mlx.mlx_array, wq: mlx.mlx_array, ws: mlx.mlx_array, out: mlx.mlx_dtype, nsg: c_int, s: mlx.mlx_stream) !mlx.mlx_array {
    return hint8_gemv.gemvHint8PreRotatedWithOptsNsg(x_rot, wq, ws, out, nsg, s);
}

/// Native HINT8 decode GEMV (`M = 1..16`) over pre-rotated `x_rot [M, K]` (bf16 or f32) from `rotateHint8X`.
pub fn gemvHint8PreRotated(x_rot: mlx.mlx_array, wq: mlx.mlx_array, ws: mlx.mlx_array, out: mlx.mlx_dtype, s: mlx.mlx_stream) !mlx.mlx_array {
    return hint8_gemv.gemvHint8PreRotated(x_rot, wq, ws, out, s);
}

/// Native HINT8 decode GEMV (`M = 1..16`): rotates `x [M, K]` (bf16 or f32) in f32 and rounds the rotated `x_rot` to
/// bf16, without quantizing activations, then multiplies against pre-rotated HINT8 weights `wq [N, K]` int8 and
/// scales `ws` (`[K / B, N]` or `[N]` f32) to `y [M, N]` (`out`: bf16, f16 or f32). An f32 `x` therefore loses
/// precision at the bf16 round; to keep an f32 `x_rot`, call `rotateHint8XWithDtype(x, .float32)` and then
/// `gemvHint8PreRotated`. Refuses by name (`refusalGemvHint8`) with `error.TurboNaxBadShape`.
pub fn gemvHint8(x: mlx.mlx_array, wq: mlx.mlx_array, ws: mlx.mlx_array, out: mlx.mlx_dtype, s: mlx.mlx_stream) !mlx.mlx_array {
    return hint8_gemv.gemvHint8(x, wq, ws, out, s);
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

/// Why `gemvHint8Multi3PreRotatedWithOptsNsg` refuses a call, or null when it takes it.
pub fn refusalGemvHint8Multi3PreRotatedNsg(
    x0: mlx.mlx_array,
    x1: mlx.mlx_array,
    x2: mlx.mlx_array,
    wq: mlx.mlx_array,
    ws: mlx.mlx_array,
    n0: c_int,
    n01: c_int,
    out: mlx.mlx_dtype,
    nsg: c_int,
) ?[]const u8 {
    return hint8_gemv.refusalPreRotatedMulti3Nsg(x0, x1, x2, wq, ws, n0, n01, out, nsg);
}

/// Multi-input pre-rotated HINT8 GEMV over `x0 [0..n0)`, `x1 [n0..n01)`, `x2 [n01..N)` with explicit `NSG` (`2` or `4`;
/// any other value is refused by name).
pub fn gemvHint8Multi3PreRotatedWithOptsNsg(
    x0: mlx.mlx_array,
    x1: mlx.mlx_array,
    x2: mlx.mlx_array,
    wq: mlx.mlx_array,
    ws: mlx.mlx_array,
    n0: c_int,
    n01: c_int,
    out: mlx.mlx_dtype,
    nsg: c_int,
    s: mlx.mlx_stream,
) !mlx.mlx_array {
    return hint8_gemv.gemvHint8Multi3PreRotatedWithOptsNsg(x0, x1, x2, wq, ws, n0, n01, out, nsg, s);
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
    s: mlx.mlx_stream,
) !mlx.mlx_array {
    return hint8_gemv.gemvHint8PreRotatedMulti3(x0, x1, x2, wq, ws, n0, n01, out, s);
}

// ── M = 1..64 NAX Narrow INT8xINT8 (`gemmI8Narrow`) & Small-M Quantizer (`quantizeActSmallM`) ──

/// The most rows `quantizeActSmallM` and `gemmI8Narrow*` take.
pub const narrow_max_m: c_int = hint8_gemv.narrow_max_m;

/// Why `quantizeActSmallM` refuses a call, or null when it takes it.
pub fn refusalQuantActSmallM(x: mlx.mlx_array) ?[]const u8 {
    return hint8_gemv.refusalQuantActSmallM(x);
}

/// Fused single-pass H=256 activation rotation + quantization for `M <= 64` (`x` `[M, K]` bf16 or f32 ->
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

/// Narrow M=1..64 INT8xINT8 NAX GEMM (`BM x BN`, `BM = 16|32|64`, `BN = 32|64|128`, `NSG = 2|4`):
/// supports RF (`xs [M]`, `ws [N]`) and B256F (`xs [M, K/256]`, `ws [N, K/256]`, row-major: not `quantizeI8`'s
/// block-major scales, which the shape check cannot tell apart when M or N equals K / 256).
/// `BN=128` requires `NSG=2` when `M <= 16` and promotes to `NSG=4` at `BM=64`; `K % 256 == 0`, `N >= BN` with
/// `N % BN == 0` (or `N % 64 == 0` when `BN=128` and `M > 16`).
pub fn gemmI8NarrowWithOpts(xq: mlx.mlx_array, xs: mlx.mlx_array, wq: mlx.mlx_array, ws: mlx.mlx_array, out: mlx.mlx_dtype, bn: c_int, nsg: c_int, s: mlx.mlx_stream) !mlx.mlx_array {
    return hint8_gemv.gemmI8NarrowWithOpts(xq, xs, wq, ws, out, bn, nsg, s);
}

/// Narrow M=1..64 INT8xINT8 NAX GEMM (`BM x 64`, 4 SGs/TG):
/// supports RF (`xs [M]`, `ws [N]`) and B256F (`xs [M, K/256]`, `ws [N, K/256]`, row-major, as in
/// `gemmI8NarrowWithOpts`). `K % 256 == 0`, `N % 64 == 0`.
pub fn gemmI8Narrow(xq: mlx.mlx_array, xs: mlx.mlx_array, wq: mlx.mlx_array, ws: mlx.mlx_array, out: mlx.mlx_dtype, s: mlx.mlx_stream) !mlx.mlx_array {
    return hint8_gemv.gemmI8Narrow(xq, xs, wq, ws, out, s);
}

/// Why `gemmI8NarrowMulti3WithOpts` refuses a call, or null when it takes it.
pub fn refusalGemmI8NarrowMulti3WithOpts(
    xq0: mlx.mlx_array,
    xs0: mlx.mlx_array,
    xq1: mlx.mlx_array,
    xs1: mlx.mlx_array,
    xq2: mlx.mlx_array,
    xs2: mlx.mlx_array,
    wq: mlx.mlx_array,
    ws: mlx.mlx_array,
    n0: c_int,
    n01: c_int,
    out: mlx.mlx_dtype,
    bn: c_int,
    nsg: c_int,
) ?[]const u8 {
    return hint8_gemv.refusalGemmI8NarrowMulti3WithOpts(xq0, xs0, xq1, xs1, xq2, xs2, wq, ws, n0, n01, out, bn, nsg);
}

/// Multi-input narrow M=1..64 INT8xINT8 NAX GEMM (`BM x BN`, `BN = 32|64|128`, `NSG = 2|4`) reading `(xq0, xs0)`
/// for `[0, n0)`, `(xq1, xs1)` for `[n0, n01)`, and `(xq2, xs2)` for `[n01, N)` in one launch.
pub fn gemmI8NarrowMulti3WithOpts(
    xq0: mlx.mlx_array,
    xs0: mlx.mlx_array,
    xq1: mlx.mlx_array,
    xs1: mlx.mlx_array,
    xq2: mlx.mlx_array,
    xs2: mlx.mlx_array,
    wq: mlx.mlx_array,
    ws: mlx.mlx_array,
    n0: c_int,
    n01: c_int,
    out: mlx.mlx_dtype,
    bn: c_int,
    nsg: c_int,
    s: mlx.mlx_stream,
) !mlx.mlx_array {
    return hint8_gemv.gemmI8NarrowMulti3WithOpts(xq0, xs0, xq1, xs1, xq2, xs2, wq, ws, n0, n01, out, bn, nsg, s);
}

/// Why `gemmI8NarrowMulti3` refuses a call, or null when it takes it.
pub fn refusalGemmI8NarrowMulti3(
    xq0: mlx.mlx_array,
    xs0: mlx.mlx_array,
    xq1: mlx.mlx_array,
    xs1: mlx.mlx_array,
    xq2: mlx.mlx_array,
    xs2: mlx.mlx_array,
    wq: mlx.mlx_array,
    ws: mlx.mlx_array,
    n0: c_int,
    n01: c_int,
    out: mlx.mlx_dtype,
) ?[]const u8 {
    return hint8_gemv.refusalGemmI8NarrowMulti3(xq0, xs0, xq1, xs1, xq2, xs2, wq, ws, n0, n01, out);
}

/// Multi-input narrow M=1..64 INT8xINT8 NAX GEMM (`BM x 64`, 4 SGs/TG) reading `(xq0, xs0)` for `[0, n0)`,
/// `(xq1, xs1)` for `[n0, n01)`, and `(xq2, xs2)` for `[n01, N)` in one launch.
pub fn gemmI8NarrowMulti3(
    xq0: mlx.mlx_array,
    xs0: mlx.mlx_array,
    xq1: mlx.mlx_array,
    xs1: mlx.mlx_array,
    xq2: mlx.mlx_array,
    xs2: mlx.mlx_array,
    wq: mlx.mlx_array,
    ws: mlx.mlx_array,
    n0: c_int,
    n01: c_int,
    out: mlx.mlx_dtype,
    s: mlx.mlx_stream,
) !mlx.mlx_array {
    return hint8_gemv.gemmI8NarrowMulti3(xq0, xs0, xq1, xs1, xq2, xs2, wq, ws, n0, n01, out, s);
}
// ── the kernel of each (kind, config), made once a process ──

const Made = struct { kind: Kind, cfg: Config, mode2_pipe: bool, no_dead_tg: bool, final_dn: bool, kernel: mlx.mlx_fast_metal_kernel };
var made: [1024]Made = undefined;
var n_made: usize = 0;

/// The `#define` lines of a config (gemm.metal's file comment); the caller frees them.
pub fn defines(a: std.mem.Allocator, kind: Kind, cfg: Config) ![]u8 {
    return definesWithOpts(a, kind, cfg, false, false);
}

fn definesWithOpts(a: std.mem.Allocator, kind: Kind, cfg: Config, mode2_pipe: bool, no_dead_tg: bool) ![]u8 {
    const i8k = kind == .int8;
    if (cfg.mode == 3) return std.fmt.allocPrint(a, "#define WROW {d}\n", .{@intFromBool(cfg.wrow)});
    if (cfg.mode == 2) return std.fmt.allocPrint(a, "#define TX int8_t\n#define TACC int32_t\n#define INT8 1\n#define MODE 2\n#define BM {d}\n#define BN {d}\n#define NSG {d}\n#define BK {d}\n#define SWZ {d}\n#define ORDER2D {d}\n#define SPLIT {d}\n#define FB {d}\n#define WROW {d}\n#define MODE2_PIPE {d}\n#define NO_DEAD_TG {d}\n", .{
        cfg.bm, cfg.bn, cfg.nsg, cfg.bk, cfg.swz, @intFromBool(cfg.two), cfg.split, cfg.fb, @intFromBool(cfg.wrow), @intFromBool(mode2_pipe), @intFromBool(no_dead_tg),
    });
    return std.fmt.allocPrint(a, "#define TX {s}\n#define TACC {s}\n#define INT8 {d}\n#define MODE {d}\n#define BM {d}\n#define BN {d}\n#define NSG {d}\n#define BK {d}\n#define SWZ {d}\n#define ORDER2D {d}\n#define SPLIT {d}\n#define NO_DEAD_TG {d}\n", .{
        if (i8k) "int8_t" else "bfloat", if (i8k) "int32_t" else "float", @intFromBool(i8k), cfg.mode, cfg.bm, cfg.bn, cfg.nsg, cfg.bk, cfg.swz, @intFromBool(cfg.two), cfg.split, @intFromBool(no_dead_tg),
    });
}

/// The kernel's name: one name a text (MLX caches its libraries by name).
pub fn kernelName(a: std.mem.Allocator, kind: Kind, cfg: Config) ![:0]u8 {
    return kernelNameWithOpts(a, kind, cfg, false, false);
}

fn kernelNameWithOpts(a: std.mem.Allocator, kind: Kind, cfg: Config, mode2_pipe: bool, no_dead_tg: bool) ![:0]u8 {
    if (cfg.mode == 3) return std.fmt.allocPrintSentinel(a, "turbonax_fold_s_b{d}{s}", .{ cfg.fb, if (cfg.wrow) "_wr" else "" }, 0);
    const nd = if (no_dead_tg) "_nd" else "";
    if (cfg.mode == 2) return std.fmt.allocPrintSentinel(a, "turbonax_gemm_fold_m2_{d}x{d}_sg{d}_s{d}{s}_k{d}_b{d}{s}{s}{s}", .{
        cfg.bm, cfg.bn, cfg.nsg, cfg.swz, if (cfg.two) "_2d" else "", cfg.split, cfg.fb, if (cfg.wrow) "_wr" else "", if (mode2_pipe) "_p" else "", nd,
    }, 0);
    return std.fmt.allocPrintSentinel(a, "turbonax_gemm_{s}_m{d}_{d}x{d}_sg{d}_bk{d}_s{d}{s}_k{d}{s}", .{
        @tagName(kind), cfg.mode, cfg.bm, cfg.bn, cfg.nsg, cfg.bk, cfg.swz, if (cfg.two) "_2d" else "", cfg.split, nd,
    }, 0);
}

fn kernelFor(kind: Kind, cfg: Config) !mlx.mlx_fast_metal_kernel {
    return kernelForImpl(kind, cfg, false);
}

fn kernelForImpl(kind: Kind, cfg: Config, final_dn: bool) !mlx.mlx_fast_metal_kernel {
    _ = std.c.pthread_mutex_lock(&g_kern_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_kern_mu);
    const pipe = (cfg.mode == 2) and mode2PipeEnabled();
    const no_dead_tg = (cfg.mode != 3) and noDeadTgEnabled();
    for (made[0..n_made]) |e| if (e.final_dn == final_dn and e.kind == kind and std.meta.eql(e.cfg, cfg) and e.mode2_pipe == pipe and e.no_dead_tg == no_dead_tg) return e.kernel;
    if (n_made == made.len) return error.TurboNaxTooManyKernels;
    const a = std.heap.c_allocator;
    const defs = try definesWithOpts(a, kind, cfg, pipe, no_dead_tg);
    defer a.free(defs);
    const src = try std.fmt.allocPrintSentinel(a, "{s}{s}{s}", .{ if (final_dn) "#define TNX_FINAL_DN 1\n" else "", defs, if (cfg.mode == 3) sources.fold else sources.gemm }, 0);
    defer a.free(src);
    const name = try kernelNameWithOpts(a, kind, cfg, pipe, no_dead_tg);
    defer a.free(name);
    const dn_name = if (final_dn) try std.fmt.allocPrintSentinel(a, "{s}_final_dn", .{name}, 0) else null;
    defer if (dn_name) |dn| a.free(dn);
    const in4 = [_][*:0]const u8{ "x", "w", "xs", "ws", "dn_acc", "dn_keys", "dn_vals", "dn_bloom", "dn_stat", "dn_gate" };
    const ins: []const [*:0]const u8 = if (final_dn) &in4 else if (cfg.mode >= 2 or (kind == .int8 and cfg.split == 1)) in4[0..4] else in4[0..2];
    const outs = [_][*:0]const u8{"y"};
    const iv = mlx.mlx_vector_string_new_data(ins.ptr, ins.len);
    defer _ = mlx.mlx_vector_string_free(iv);
    const ov = mlx.mlx_vector_string_new_data(&outs, outs.len);
    defer _ = mlx.mlx_vector_string_free(ov);
    const hdr: [*:0]const u8 = if (cfg.mode == 3) w8a8.HEADER else sources.header;
    const kern = mlx.mlx_fast_metal_kernel_new((dn_name orelse name).ptr, iv, ov, src.ptr, hdr, true, false);
    if (kern.ctx == null) return error.TurboNaxKernelRefused;
    made[n_made] = .{ .kind = kind, .cfg = cfg, .mode2_pipe = pipe, .no_dead_tg = no_dead_tg, .final_dn = final_dn, .kernel = kern };
    n_made += 1;
    return kern;
}
