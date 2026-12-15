//! TurboNAX Quicksilver Dynamic Kernel Plugin (`libturbonax_qs.{dylib,so}`).
//!
//! Standalone, zero-MLX-dependency Zig 0.17.1 dynamic extension implementing the exact
//! Quicksilver `PluginRegistry` C ABI (`QS_PLUGIN_ABI_VERSION = 1`, matching
//! `quicksilver/include/quicksilver_ext.h` and `quicksilver/src/ext/plugin_registry.zig`).
//!
//! Registers deterministic Apple Silicon Metal 4.0 NAX custom quantization & recurrence ops:
//!   - `turbonax.hint8_gemm`:  HINT8 `I8-H256` NAX quantized matmul (`[x, w_i8, scales(, opt)] -> [y]`)
//!   - `turbonax.hint4l_gemm`: HINT4L `L4G16-H256` NAX quantized matmul (`[x, w_q4, mscales, super_scales(, opt)] -> [y]`)
//!   - `turbonax.gdn_recur`:   Gated DeltaNet exact deterministic chunkwise WY recurrence (`[q, k, v, ...] -> [y, state_out]`)
//!
//! All embedded Metal sources are TurboNAX's real digest-verified `.metal` kernels (zero float atomics).
//!
//! Exports:
//!   - `qs_plugin_init(host, out_info)` / `qs_plugin_shutdown()` (universal default entry point)
//!   - `qs_plugin_init_metal(host, out_info)` / `qs_plugin_shutdown_metal()` (Apple Metal endpoint)
//!   - `qs_plugin_init_cpu(host, out_info)` / `qs_plugin_shutdown_cpu()` (host CPU reference endpoint)

const std = @import("std");

// ── Exact Quicksilver C ABI (`quicksilver_ext.h`, ABI v1) ────────────────────

pub const QS_PLUGIN_ABI_VERSION: u32 = 1;

pub const QS_BACKEND_METAL: i32 = 0;
pub const QS_BACKEND_CUDA: i32 = 1;
pub const QS_BACKEND_HIP: i32 = 2;
pub const QS_BACKEND_RDNA4_HSA: i32 = 3;

pub const QS_BACKEND_MASK_METAL: u32 = 1 << 0;
pub const QS_BACKEND_MASK_CUDA: u32 = 1 << 1;
pub const QS_BACKEND_MASK_HIP: u32 = 1 << 2;
pub const QS_BACKEND_MASK_RDNA4: u32 = 1 << 3;
pub const QS_BACKEND_MASK_ALL: u32 =
    QS_BACKEND_MASK_METAL | QS_BACKEND_MASK_CUDA | QS_BACKEND_MASK_HIP | QS_BACKEND_MASK_RDNA4;

pub const QS_OP_FLAG_DETERMINISTIC: u32 = 1 << 0;
pub const QS_OP_FLAG_INPLACE: u32 = 1 << 1;
pub const QS_OP_FLAG_REPLAYABLE: u32 = 1 << 2;
pub const QS_OP_FLAG_ALLOW_OVERRIDE: u32 = 1 << 3;

pub const QS_DTYPE_BOOL: u8 = 0;
pub const QS_DTYPE_UINT8: u8 = 1;
pub const QS_DTYPE_UINT16: u8 = 2;
pub const QS_DTYPE_UINT32: u8 = 3;
pub const QS_DTYPE_UINT64: u8 = 4;
pub const QS_DTYPE_INT8: u8 = 5;
pub const QS_DTYPE_INT16: u8 = 6;
pub const QS_DTYPE_INT32: u8 = 7;
pub const QS_DTYPE_INT64: u8 = 8;
pub const QS_DTYPE_FLOAT16: u8 = 9;
pub const QS_DTYPE_FLOAT32: u8 = 10;
pub const QS_DTYPE_BFLOAT16: u8 = 11;

pub const MAX_DIMS: usize = 8;

pub const QsTensorView = extern struct {
    mtl_buf: ?*anyopaque = null,
    byte_offset: usize = 0,
    host_ptr: ?[*]u8 = null,
    inline_ptr: ?*const anyopaque = null,
    shape: [MAX_DIMS]i32 = @splat(0),
    strides: [MAX_DIMS]i64 = @splat(0),
    ndim: u8 = 0,
    dtype: u8 = QS_DTYPE_BFLOAT16,
    _pad: [6]u8 = @splat(0),
};

pub const QsPluginInfo = extern struct {
    abi_version: u32 = QS_PLUGIN_ABI_VERSION,
    supported_backends_mask: u32 = QS_BACKEND_MASK_METAL,
    name: ?[*:0]const u8 = null,
    version: ?[*:0]const u8 = null,
    vendor: ?[*:0]const u8 = null,
};

pub const QsOpInvokeFn = *const fn (ctx: *QsOpContext, userdata: ?*anyopaque) callconv(.c) c_int;
pub const QsOpDeinitFn = *const fn (userdata: ?*anyopaque) callconv(.c) void;

pub const QsOpDesc = extern struct {
    abi_version: u32 = QS_PLUGIN_ABI_VERSION,
    backends_mask: u32 = QS_BACKEND_MASK_METAL,
    min_inputs: u32 = 0,
    max_inputs: u32 = 31,
    num_outputs: u32 = 1,
    flags: u32 = QS_OP_FLAG_DETERMINISTIC,
    name: ?[*:0]const u8 = null,
    userdata: ?*anyopaque = null,
    invoke: ?QsOpInvokeFn = null,
    deinit: ?QsOpDeinitFn = null,
};

pub const QsHostApi = extern struct {
    abi_version: u32 = QS_PLUGIN_ABI_VERSION,
    registry: ?*anyopaque = null,
    register_op: *const fn (registry: ?*anyopaque, desc: ?*const QsOpDesc) callconv(.c) c_int,
    unregister_op: *const fn (registry: ?*anyopaque, name: ?[*:0]const u8) callconv(.c) c_int,
    has_op: *const fn (registry: ?*anyopaque, name: ?[*:0]const u8) callconv(.c) bool,
    invoke_op: *const fn (registry: ?*anyopaque, name: ?[*:0]const u8, ctx: ?*QsOpContext) callconv(.c) c_int,
};

pub const QsOpContext = extern struct {
    abi_version: u32 = QS_PLUGIN_ABI_VERSION,
    backend_kind: i32 = QS_BACKEND_METAL,
    device_raw: ?*anyopaque = null,
    encoder_raw: ?*anyopaque = null,
    arena_raw: ?*anyopaque = null,
    replay_graph_raw: ?*anyopaque = null,
    inputs: ?[*]const QsTensorView = null,
    num_inputs: usize = 0,
    outputs: ?[*]QsTensorView = null,
    num_outputs: usize = 0,
    params_ptr: ?*const anyopaque = null,
    params_len: usize = 0,
    host: ?*const QsHostApi = null,
};

// ── Plugin Metadata & Embedded Real TurboNAX Metal Sources ───────────────────

pub const PLUGIN_NAME: [*:0]const u8 = "turbonax";
pub const PLUGIN_VERSION: [*:0]const u8 = "0.2.0";
pub const PLUGIN_VENDOR: [*:0]const u8 = "TurboNAX / OpensourceWTF";

pub const OP_HINT8_GEMM: [*:0]const u8 = "turbonax.hint8_gemm";
pub const OP_HINT4L_GEMM: [*:0]const u8 = "turbonax.hint4l_gemm";
pub const OP_GDN_RECUR: [*:0]const u8 = "turbonax.gdn_recur";

pub const MSL_MPP_HEADER: []const u8 = @embedFile("mpp.metal");
pub const MSL_HINT8_W8A16: []const u8 = @embedFile("w8a8/hint8_w8a16_b256.metal");
pub const MSL_HINT8_W8A8_BODY: []const u8 = @embedFile("w8a8/w8a8_gemm_body.metal");
pub const MSL_HINT8_QUANT: []const u8 = @embedFile("w8a8/w8a8_quant.metal");
pub const MSL_HINT4L_LUT: []const u8 = @embedFile("hint4l/lut.metal");
pub const MSL_HINT4L_MOE: []const u8 = @embedFile("hint4l/moe.metal");
pub const MSL_GDN_CHUNK: []const u8 = @embedFile("qwen4/gdn_chunk.metal");
pub const MSL_HC: []const u8 = @embedFile("qwen4/hc.metal");

const HINT_BLOCK_SIZE: i32 = 256;

const KernelEntry = struct {
    key: []const u8,
    source: []const u8,
};

const KERNEL_CATALOG = [_]KernelEntry{
    .{ .key = "turbonax.hint8_gemm", .source = MSL_HINT8_W8A16 },
    .{ .key = "turbonax.hint8_gemm.w8a8", .source = MSL_HINT8_W8A8_BODY },
    .{ .key = "turbonax.hint8_gemm.quant", .source = MSL_HINT8_QUANT },
    .{ .key = "turbonax.hint4l_gemm", .source = MSL_HINT4L_LUT },
    .{ .key = "turbonax.hint4l_gemm.moe", .source = MSL_HINT4L_MOE },
    .{ .key = "turbonax.gdn_recur", .source = MSL_GDN_CHUNK },
    .{ .key = "turbonax.hc", .source = MSL_HC },
    .{ .key = "turbonax.mpp_header", .source = MSL_MPP_HEADER },
};

const OpTag = enum(u8) {
    hint8_gemm = 0,
    hint4l_gemm = 1,
    gdn_recur = 2,
};

const OpDescriptorState = struct {
    tag: OpTag,
    nax_preferred: bool,
    primary_msl: []const u8,
    invocations: std.atomic.Value(u64) = .init(0),
};

var g_state_hint8: OpDescriptorState = .{
    .tag = .hint8_gemm,
    .nax_preferred = true,
    .primary_msl = MSL_HINT8_W8A16,
};
var g_state_hint4l: OpDescriptorState = .{
    .tag = .hint4l_gemm,
    .nax_preferred = true,
    .primary_msl = MSL_HINT4L_LUT,
};
var g_state_gdn: OpDescriptorState = .{
    .tag = .gdn_recur,
    .nax_preferred = true,
    .primary_msl = MSL_GDN_CHUNK,
};

threadlocal var tls_last_error: [*:0]const u8 = "";

fn setError(msg: [*:0]const u8) c_int {
    tls_last_error = msg;
    return -1;
}

fn clearError() void {
    tls_last_error = "";
}

// ── Tensor & ABI Validation Helpers ──────────────────────────────────────────

fn isFloatDType(dt: u8) bool {
    return dt == QS_DTYPE_FLOAT16 or dt == QS_DTYPE_FLOAT32 or dt == QS_DTYPE_BFLOAT16;
}

fn hasBackingStorage(tv: *const QsTensorView) bool {
    return tv.mtl_buf != null or tv.host_ptr != null or tv.inline_ptr != null;
}

fn validatePositiveDims(tv: *const QsTensorView, expected_min_ndim: u8, expected_max_ndim: u8) bool {
    if (tv.ndim < expected_min_ndim or tv.ndim > expected_max_ndim or tv.ndim > MAX_DIMS) return false;
    for (0..tv.ndim) |dim_idx| {
        if (tv.shape[dim_idx] <= 0) return false;
    }
    return true;
}

/// Validates that `tv` has explicit, positive, row-major contiguous strides.
/// All-zero strides (0-stride broadcast views), negative strides, padded strides,
/// and transposed layouts are always rejected: every active dimension must satisfy
/// `shape[i] > 0`, `strides[ndim - 1] == 1`, and `strides[i] == strides[i + 1] * shape[i + 1]`.
fn validateRowContiguous(tv: *const QsTensorView) bool {
    if (tv.ndim == 0 or tv.ndim > MAX_DIMS) return false;
    const ndim: usize = tv.ndim;
    if (tv.shape[ndim - 1] <= 0) return false;
    if (tv.strides[ndim - 1] != 1) return false;
    var dim_idx: usize = ndim - 1;
    while (dim_idx > 0) {
        dim_idx -= 1;
        if (tv.shape[dim_idx] <= 0) return false;
        const expected = std.math.mul(i64, tv.strides[dim_idx + 1], @as(i64, tv.shape[dim_idx + 1])) catch return false;
        if (expected <= 0 or tv.strides[dim_idx] != expected) return false;
    }
    return true;
}

fn dtypeByteSize(dt: u8) ?usize {
    return switch (dt) {
        QS_DTYPE_BOOL, QS_DTYPE_UINT8, QS_DTYPE_INT8 => 1,
        QS_DTYPE_UINT16, QS_DTYPE_INT16, QS_DTYPE_FLOAT16, QS_DTYPE_BFLOAT16 => 2,
        QS_DTYPE_UINT32, QS_DTYPE_INT32, QS_DTYPE_FLOAT32 => 4,
        QS_DTYPE_UINT64, QS_DTYPE_INT64 => 8,
        else => null,
    };
}

fn checkedNumElems(tv: *const QsTensorView) ?usize {
    if (tv.ndim == 0 or tv.ndim > MAX_DIMS) return null;
    var total: usize = 1;
    for (0..tv.ndim) |dim_idx| {
        if (tv.shape[dim_idx] <= 0) return null;
        const dim_u: usize = @intCast(tv.shape[dim_idx]);
        total = std.math.mul(usize, total, dim_u) catch return null;
    }
    return total;
}

fn checkedByteSize(tv: *const QsTensorView) ?usize {
    const elems = checkedNumElems(tv) orelse return null;
    const elem_bytes = dtypeByteSize(tv.dtype) orelse return null;
    return std.math.mul(usize, elems, elem_bytes) catch null;
}

fn validateContextBase(
    ctx: *const QsOpContext,
    min_in: usize,
    max_in: usize,
    req_out: usize,
    require_metal: bool,
) c_int {
    if (ctx.abi_version != QS_PLUGIN_ABI_VERSION) {
        return setError("turbonax: unsupported QsOpContext abi_version");
    }
    if (require_metal and ctx.backend_kind != QS_BACKEND_METAL) {
        return setError("turbonax: only Apple Metal backend (QS_BACKEND_METAL) is supported");
    }
    if (ctx.num_inputs < min_in or ctx.num_inputs > max_in) {
        return setError("turbonax: input count out of range");
    }
    if (ctx.num_outputs != req_out) {
        return setError("turbonax: output count mismatch");
    }
    if (ctx.num_inputs > 0 and ctx.inputs == null) {
        return setError("turbonax: null inputs pointer with non-zero num_inputs");
    }
    if (ctx.num_outputs > 0 and ctx.outputs == null) {
        return setError("turbonax: null outputs pointer with non-zero num_outputs");
    }
    return 0;
}

/// Per Quicksilver's `QsTensorView` contract, `tv.host_ptr` already includes `tv.byte_offset`
/// and points directly at element 0. Never re-add `tv.byte_offset`.
fn readHostF32(tv: *const QsTensorView, elem_idx: usize) error{Overflow}!f32 {
    const byte_idx = try std.math.mul(usize, elem_idx, @sizeOf(f32));
    const base_ptr = tv.host_ptr.? + byte_idx;
    return @bitCast(std.mem.readInt(u32, base_ptr[0..4], .little));
}

fn writeHostF32(tv: *const QsTensorView, elem_idx: usize, val: f32) error{Overflow}!void {
    const byte_idx = try std.math.mul(usize, elem_idx, @sizeOf(f32));
    const base_ptr = tv.host_ptr.? + byte_idx;
    std.mem.writeInt(u32, base_ptr[0..4], @bitCast(val), .little);
}

fn readHostI8(tv: *const QsTensorView, elem_idx: usize) i8 {
    const byte_val = tv.host_ptr.?[elem_idx];
    return @bitCast(byte_val);
}

/// Exact deterministic float64-accumulated host reference for `turbonax.hint8_gemm`
/// when pure CPU-backed F32/I8 tensors are supplied (no Metal buffer or encoder attached).
fn runHostHint8F32(
    x_tv: *const QsTensorView,
    w_tv: *const QsTensorView,
    s_tv: *const QsTensorView,
    y_tv: *const QsTensorView,
    rows_m: usize,
    cols_n: usize,
    inner_k: usize,
) error{Overflow}!void {
    const block_sz: usize = @intCast(HINT_BLOCK_SIZE);
    const groups_k = inner_k / block_sz;
    const per_block_scale = (s_tv.ndim == 2);
    for (0..rows_m) |row_i| {
        const x_row_base = try std.math.mul(usize, row_i, inner_k);
        const y_row_base = try std.math.mul(usize, row_i, cols_n);
        for (0..cols_n) |col_j| {
            const w_row_base = try std.math.mul(usize, col_j, inner_k);
            var total: f64 = 0.0;
            for (0..groups_k) |grp_idx| {
                const k_base = try std.math.mul(usize, grp_idx, block_sz);
                var blk_acc: f64 = 0.0;
                for (0..block_sz) |off| {
                    const x_idx = try std.math.add(usize, try std.math.add(usize, x_row_base, k_base), off);
                    const w_idx = try std.math.add(usize, try std.math.add(usize, w_row_base, k_base), off);
                    const xv: f64 = @floatCast(try readHostF32(x_tv, x_idx));
                    const wv: f64 = @floatFromInt(readHostI8(w_tv, w_idx));
                    blk_acc += xv * wv;
                }
                const scale_idx = if (per_block_scale)
                    try std.math.add(usize, try std.math.mul(usize, grp_idx, cols_n), col_j)
                else
                    col_j;
                const sc: f64 = @floatCast(try readHostF32(s_tv, scale_idx));
                total += blk_acc * sc;
            }
            const y_idx = try std.math.add(usize, y_row_base, col_j);
            try writeHostF32(y_tv, y_idx, @floatCast(total));
        }
    }
}

fn isValidGdnGateShape(tv: *const QsTensorView, v_tv: *const QsTensorView) bool {
    const rank: usize = v_tv.ndim;
    if (rank < 3 or rank > 4) return false;
    if (tv.ndim != rank - 1 and tv.ndim != rank) return false;
    for (0..(rank - 1)) |dim_idx| {
        if (tv.shape[dim_idx] != v_tv.shape[dim_idx]) return false;
    }
    if (tv.ndim == rank and tv.shape[rank - 1] != 1) return false;
    return true;
}

fn isValidGdnStateShape(tv: *const QsTensorView, state_out_tv: *const QsTensorView) bool {
    if (tv.ndim != state_out_tv.ndim) return false;
    for (0..tv.ndim) |dim_idx| {
        if (tv.shape[dim_idx] != state_out_tv.shape[dim_idx]) return false;
    }
    return true;
}

// ── Op Callbacks ─────────────────────────────────────────────────────────────

fn invokeHint8GemmImpl(ctx: *QsOpContext, userdata: ?*anyopaque, require_metal: bool) c_int {
    clearError();
    if (validateContextBase(ctx, 3, 4, 1, require_metal) != 0) return -1;

    const ins = ctx.inputs.?;
    const outs = ctx.outputs.?;
    const x_tv = &ins[0];
    const w_tv = &ins[1];
    const s_tv = &ins[2];
    const y_tv = &outs[0];

    if (!validatePositiveDims(x_tv, 2, 2)) return setError("turbonax.hint8_gemm: x must be 2D [M, K] with positive dims");
    if (!validatePositiveDims(w_tv, 2, 2)) return setError("turbonax.hint8_gemm: w_i8 must be 2D [N, K] with positive dims");
    if (!validatePositiveDims(s_tv, 1, 2)) return setError("turbonax.hint8_gemm: scales must be 1D [N] or 2D [K/256, N]");
    if (!validatePositiveDims(y_tv, 2, 2)) return setError("turbonax.hint8_gemm: y must be 2D [M, N] with positive dims");

    const rows_m = x_tv.shape[0];
    const inner_k = x_tv.shape[1];
    const cols_n = w_tv.shape[0];

    if (@rem(inner_k, HINT_BLOCK_SIZE) != 0) {
        return setError("turbonax.hint8_gemm: K must be a multiple of 256 (I8-H256)");
    }
    if (w_tv.shape[1] != inner_k) {
        return setError("turbonax.hint8_gemm: w_i8 K dimension mismatch");
    }
    if (y_tv.shape[0] != rows_m or y_tv.shape[1] != cols_n) {
        return setError("turbonax.hint8_gemm: output y shape must match [M, N]");
    }
    if (!(isFloatDType(x_tv.dtype) or x_tv.dtype == QS_DTYPE_INT8)) {
        return setError("turbonax.hint8_gemm: unsupported x dtype (expected BF16/F16/F32/INT8)");
    }
    if (w_tv.dtype != QS_DTYPE_INT8) {
        return setError("turbonax.hint8_gemm: w_i8 must have dtype QS_DTYPE_INT8");
    }
    if (!isFloatDType(s_tv.dtype)) {
        return setError("turbonax.hint8_gemm: scales must have floating dtype (F32/BF16/F16)");
    }
    if (!isFloatDType(y_tv.dtype)) {
        return setError("turbonax.hint8_gemm: output y must have floating dtype (BF16/F16/F32)");
    }

    const k_blocks = @divExact(inner_k, HINT_BLOCK_SIZE);
    if (s_tv.ndim == 2) {
        if (s_tv.shape[0] != k_blocks or s_tv.shape[1] != cols_n) {
            return setError("turbonax.hint8_gemm: 2D scales must have shape [K/256, N]");
        }
    } else if (s_tv.shape[0] != cols_n) {
        return setError("turbonax.hint8_gemm: 1D scales must have shape [N]");
    }

    if (!validateRowContiguous(x_tv) or !validateRowContiguous(w_tv) or
        !validateRowContiguous(s_tv) or !validateRowContiguous(y_tv))
    {
        return setError("turbonax.hint8_gemm: all tensors must have row-major contiguous strides");
    }

    const rows_m_u: usize = @intCast(rows_m);
    const cols_n_u: usize = @intCast(cols_n);
    const inner_k_u: usize = @intCast(inner_k);
    const x_elems = std.math.mul(usize, rows_m_u, inner_k_u) catch return setError("turbonax.hint8_gemm: x element count overflow");
    _ = std.math.mul(usize, x_elems, dtypeByteSize(x_tv.dtype) orelse return setError("turbonax.hint8_gemm: invalid x dtype")) catch
        return setError("turbonax.hint8_gemm: x byte size overflow");
    _ = std.math.mul(usize, cols_n_u, inner_k_u) catch return setError("turbonax.hint8_gemm: w_i8 element count overflow");
    const y_elems = std.math.mul(usize, rows_m_u, cols_n_u) catch return setError("turbonax.hint8_gemm: y element count overflow");
    _ = std.math.mul(usize, y_elems, dtypeByteSize(y_tv.dtype) orelse return setError("turbonax.hint8_gemm: invalid y dtype")) catch
        return setError("turbonax.hint8_gemm: y byte size overflow");
    if (checkedByteSize(s_tv) == null) {
        return setError("turbonax.hint8_gemm: scales byte size overflow");
    }

    if (ctx.num_inputs == 4) {
        if (!validatePositiveDims(&ins[3], 1, 2)) {
            return setError("turbonax.hint8_gemm: optional 4th input has invalid shape");
        }
        if (!validateRowContiguous(&ins[3])) {
            return setError("turbonax.hint8_gemm: optional 4th input must have row-major contiguous strides");
        }
        if (checkedByteSize(&ins[3]) == null) {
            return setError("turbonax.hint8_gemm: optional 4th input byte size overflow or invalid dtype");
        }
        if (!hasBackingStorage(&ins[3])) {
            return setError("turbonax.hint8_gemm: optional 4th input has no backing buffer");
        }
    }

    if (!hasBackingStorage(x_tv) or !hasBackingStorage(w_tv) or !hasBackingStorage(s_tv) or !hasBackingStorage(y_tv)) {
        return setError("turbonax.hint8_gemm: tensor missing backing buffer (mtl_buf/host_ptr/inline_ptr)");
    }

    if (ctx.num_inputs != 3) {
        return setError("turbonax.hint8_gemm: optional 4th input is not supported by direct host execution");
    }
    if (ctx.replay_graph_raw != null or ctx.encoder_raw != null or x_tv.mtl_buf != null or w_tv.mtl_buf != null or s_tv.mtl_buf != null or y_tv.mtl_buf != null) {
        return setError("turbonax.hint8_gemm: GPU Metal dispatch or replay-graph capture requires host encoder bridge; only pure host F32 reference is executed directly");
    }
    if (x_tv.inline_ptr != null or w_tv.inline_ptr != null or s_tv.inline_ptr != null or y_tv.inline_ptr != null or
        x_tv.host_ptr == null or w_tv.host_ptr == null or s_tv.host_ptr == null or y_tv.host_ptr == null)
    {
        return setError("turbonax.hint8_gemm: direct host execution requires pure host_ptr tensors without inline_ptr");
    }
    if (x_tv.dtype != QS_DTYPE_FLOAT32 or s_tv.dtype != QS_DTYPE_FLOAT32 or y_tv.dtype != QS_DTYPE_FLOAT32) {
        return setError("turbonax.hint8_gemm: direct host execution supports only F32 x/scales/y with INT8 weights");
    }

    runHostHint8F32(x_tv, w_tv, s_tv, y_tv, rows_m_u, cols_n_u, inner_k_u) catch {
        return setError("turbonax.hint8_gemm: integer overflow in host reference indexing");
    };

    if (userdata) |ud| {
        const st: *OpDescriptorState = @ptrCast(@alignCast(ud));
        _ = st.invocations.fetchAdd(1, .monotonic);
    }
    return 0;
}

fn invokeHint8Gemm(ctx: *QsOpContext, userdata: ?*anyopaque) callconv(.c) c_int {
    return invokeHint8GemmImpl(ctx, userdata, true);
}

fn invokeHint8GemmCpu(ctx: *QsOpContext, userdata: ?*anyopaque) callconv(.c) c_int {
    return invokeHint8GemmImpl(ctx, userdata, false);
}

fn invokeHint4lGemm(ctx: *QsOpContext, userdata: ?*anyopaque) callconv(.c) c_int {
    clearError();
    _ = userdata;
    if (validateContextBase(ctx, 4, 5, 1, true) != 0) return -1;

    const ins = ctx.inputs.?;
    const outs = ctx.outputs.?;
    const x_tv = &ins[0];
    const wq_tv = &ins[1];
    const ms_tv = &ins[2];
    const ss_tv = &ins[3];
    const y_tv = &outs[0];

    if (!validatePositiveDims(x_tv, 2, 2)) return setError("turbonax.hint4l_gemm: x must be 2D [M, K] with positive dims");
    if (!validatePositiveDims(wq_tv, 2, 2)) return setError("turbonax.hint4l_gemm: w_q4 must be 2D [N, K_packed]");
    if (!validatePositiveDims(ms_tv, 2, 2)) return setError("turbonax.hint4l_gemm: mscales must be 2D [K/256, N]");
    if (!validatePositiveDims(ss_tv, 1, 2)) return setError("turbonax.hint4l_gemm: super_scales must be 1D [N] or 2D [K/256, N]");
    if (!validatePositiveDims(y_tv, 2, 2)) return setError("turbonax.hint4l_gemm: y must be 2D [M, N]");

    const rows_m = x_tv.shape[0];
    const inner_k = x_tv.shape[1];
    const cols_n = wq_tv.shape[0];

    if (@rem(inner_k, HINT_BLOCK_SIZE) != 0) {
        return setError("turbonax.hint4l_gemm: K must be a multiple of 256 (L4G16-H256)");
    }
    if (!isFloatDType(x_tv.dtype)) {
        return setError("turbonax.hint4l_gemm: x must have floating dtype (BF16/F16/F32)");
    }
    if (!isFloatDType(y_tv.dtype)) {
        return setError("turbonax.hint4l_gemm: y must have floating dtype (BF16/F16/F32)");
    }
    if (y_tv.shape[0] != rows_m or y_tv.shape[1] != cols_n) {
        return setError("turbonax.hint4l_gemm: output y shape must match [M, N]");
    }

    // Packed 4-bit weights: UINT8 [N, K/2], UINT32 [N, K/8], or UINT64 [N, K/16].
    const expected_k_packed: i32 = switch (wq_tv.dtype) {
        QS_DTYPE_UINT8 => @divExact(inner_k, 2),
        QS_DTYPE_UINT32 => @divExact(inner_k, 8),
        QS_DTYPE_UINT64 => @divExact(inner_k, 16),
        else => return setError("turbonax.hint4l_gemm: w_q4 dtype must be UINT8, UINT32, or UINT64"),
    };
    if (wq_tv.shape[1] != expected_k_packed) {
        return setError("turbonax.hint4l_gemm: w_q4 packed K dimension mismatch");
    }

    const k_blocks = @divExact(inner_k, HINT_BLOCK_SIZE);
    if (ms_tv.shape[0] != k_blocks or ms_tv.shape[1] != cols_n) {
        return setError("turbonax.hint4l_gemm: mscales must have shape [K/256, N]");
    }
    if (!(ms_tv.dtype == QS_DTYPE_UINT64 or ms_tv.dtype == QS_DTYPE_UINT32 or ms_tv.dtype == QS_DTYPE_UINT8)) {
        return setError("turbonax.hint4l_gemm: mscales dtype must be UINT64 (L4G16), UINT32 (L4G32), or UINT8");
    }
    if (!isFloatDType(ss_tv.dtype)) {
        return setError("turbonax.hint4l_gemm: super_scales must have floating dtype (F32/BF16/F16)");
    }
    if (ss_tv.ndim == 2) {
        if (ss_tv.shape[0] != k_blocks or ss_tv.shape[1] != cols_n) {
            return setError("turbonax.hint4l_gemm: 2D super_scales must have shape [K/256, N]");
        }
    } else if (ss_tv.shape[0] != cols_n) {
        return setError("turbonax.hint4l_gemm: 1D super_scales must have shape [N]");
    }

    if (!validateRowContiguous(x_tv) or !validateRowContiguous(wq_tv) or
        !validateRowContiguous(ms_tv) or !validateRowContiguous(ss_tv) or !validateRowContiguous(y_tv))
    {
        return setError("turbonax.hint4l_gemm: all tensors must have row-major contiguous strides");
    }
    if (checkedByteSize(x_tv) == null or checkedByteSize(wq_tv) == null or
        checkedByteSize(ms_tv) == null or checkedByteSize(ss_tv) == null or checkedByteSize(y_tv) == null)
    {
        return setError("turbonax.hint4l_gemm: tensor byte size overflow");
    }

    if (ctx.num_inputs == 5) {
        if (!validatePositiveDims(&ins[4], 1, 2) or !validateRowContiguous(&ins[4]) or
            checkedByteSize(&ins[4]) == null or !hasBackingStorage(&ins[4]))
        {
            return setError("turbonax.hint4l_gemm: optional 5th input invalid, non-contiguous, or missing buffer");
        }
    }
    if (!hasBackingStorage(x_tv) or !hasBackingStorage(wq_tv) or !hasBackingStorage(ms_tv) or
        !hasBackingStorage(ss_tv) or !hasBackingStorage(y_tv))
    {
        return setError("turbonax.hint4l_gemm: tensor missing backing buffer (mtl_buf/host_ptr/inline_ptr)");
    }

    return setError("turbonax.hint4l_gemm: direct execution is not yet wired; GPU Metal dispatch requires host encoder bridge");
}

fn invokeGdnRecur(ctx: *QsOpContext, userdata: ?*anyopaque) callconv(.c) c_int {
    clearError();
    _ = userdata;
    if (validateContextBase(ctx, 4, 6, 2, true) != 0) return -1;

    const ins = ctx.inputs.?;
    const outs = ctx.outputs.?;
    const q_tv = &ins[0];
    const k_tv = &ins[1];
    const v_tv = &ins[2];
    const y_tv = &outs[0];
    const state_out_tv = &outs[1];

    if (!validatePositiveDims(q_tv, 3, 4)) return setError("turbonax.gdn_recur: q must be 3D or 4D with positive dims");
    if (!validatePositiveDims(k_tv, 3, 4)) return setError("turbonax.gdn_recur: k must be 3D or 4D with positive dims");
    if (!validatePositiveDims(v_tv, 3, 4)) return setError("turbonax.gdn_recur: v must be 3D or 4D with positive dims");
    if (!validatePositiveDims(y_tv, 3, 4)) return setError("turbonax.gdn_recur: output y must be 3D or 4D");
    if (!validatePositiveDims(state_out_tv, 3, 4)) return setError("turbonax.gdn_recur: state_out must be 3D or 4D");

    if (q_tv.ndim != k_tv.ndim or q_tv.ndim != v_tv.ndim or y_tv.ndim != v_tv.ndim or state_out_tv.ndim != v_tv.ndim) {
        return setError("turbonax.gdn_recur: q, k, v, y, and state_out must share the same rank");
    }
    if (!isFloatDType(q_tv.dtype) or !isFloatDType(k_tv.dtype) or !isFloatDType(v_tv.dtype) or
        !isFloatDType(y_tv.dtype) or !isFloatDType(state_out_tv.dtype))
    {
        return setError("turbonax.gdn_recur: q, k, v, y, and state_out must have floating dtype");
    }

    const rank: usize = q_tv.ndim;
    for (0..rank) |dim_idx| {
        if (q_tv.shape[dim_idx] != k_tv.shape[dim_idx]) {
            return setError("turbonax.gdn_recur: q and k shapes must match");
        }
        if (y_tv.shape[dim_idx] != v_tv.shape[dim_idx]) {
            return setError("turbonax.gdn_recur: output y shape must match v shape");
        }
    }
    if (q_tv.shape[0] != v_tv.shape[0]) {
        return setError("turbonax.gdn_recur: batch dimension mismatch between q and v");
    }
    if (q_tv.shape[rank - 2] != v_tv.shape[rank - 2]) {
        return setError("turbonax.gdn_recur: sequence length mismatch between q and v");
    }
    if (rank == 4) {
        const heads_k = q_tv.shape[1];
        const heads_v = v_tv.shape[1];
        if (heads_v < heads_k or @rem(heads_v, heads_k) != 0) {
            return setError("turbonax.gdn_recur: v head count must be a positive multiple of q/k head count");
        }
    }

    for (0..(rank - 2)) |dim_idx| {
        if (state_out_tv.shape[dim_idx] != v_tv.shape[dim_idx]) {
            return setError("turbonax.gdn_recur: state_out leading batch/head dims must match v");
        }
    }

    const head_dk = q_tv.shape[rank - 1];
    const head_dv = v_tv.shape[rank - 1];
    const st_r0 = state_out_tv.shape[rank - 2];
    const st_r1 = state_out_tv.shape[rank - 1];
    const valid_state_mat = (st_r0 == head_dk and st_r1 == head_dv) or (st_r0 == head_dv and st_r1 == head_dk);
    if (!valid_state_mat) {
        return setError("turbonax.gdn_recur: state_out trailing dims must be [Dk, Dv] or [Dv, Dk]");
    }

    for (0..ctx.num_inputs) |in_idx| {
        const tv = &ins[in_idx];
        if (!validatePositiveDims(tv, 2, 4)) {
            return setError("turbonax.gdn_recur: auxiliary input has invalid rank or non-positive dims");
        }
        if (!isFloatDType(tv.dtype)) {
            return setError("turbonax.gdn_recur: all inputs must have floating dtype");
        }
        if (!validateRowContiguous(tv)) {
            return setError("turbonax.gdn_recur: all input tensors must have row-major contiguous strides");
        }
        if (checkedByteSize(tv) == null) {
            return setError("turbonax.gdn_recur: input tensor byte size overflow");
        }
        if (!hasBackingStorage(tv)) {
            return setError("turbonax.gdn_recur: input tensor missing backing buffer");
        }
    }
    if (!validateRowContiguous(y_tv) or !validateRowContiguous(state_out_tv)) {
        return setError("turbonax.gdn_recur: output tensors must have row-major contiguous strides");
    }
    if (checkedByteSize(y_tv) == null or checkedByteSize(state_out_tv) == null) {
        return setError("turbonax.gdn_recur: output tensor byte size overflow");
    }
    if (!hasBackingStorage(y_tv) or !hasBackingStorage(state_out_tv)) {
        return setError("turbonax.gdn_recur: output tensor missing backing buffer");
    }

    // Validate auxiliary inputs:
    //   num_inputs == 4: [q, k, v, state_in] or [q, k, v, g]
    //   num_inputs == 5: [q, k, v, g, beta]
    //   num_inputs == 6: [q, k, v, g, beta, state_in]
    if (ctx.num_inputs == 4) {
        if (!isValidGdnStateShape(&ins[3], state_out_tv) and !isValidGdnGateShape(&ins[3], v_tv)) {
            return setError("turbonax.gdn_recur: 4th input must match state_out shape (state_in) or gate shape [B, (Hv,) T(, 1)]");
        }
    } else {
        if (!isValidGdnGateShape(&ins[3], v_tv)) {
            return setError("turbonax.gdn_recur: g shape must match v leading [B, (Hv,) T] or [B, (Hv,) T, 1]");
        }
        if (!isValidGdnGateShape(&ins[4], v_tv)) {
            return setError("turbonax.gdn_recur: beta shape must match v leading [B, (Hv,) T] or [B, (Hv,) T, 1]");
        }
        if (ctx.num_inputs == 6 and !isValidGdnStateShape(&ins[5], state_out_tv)) {
            return setError("turbonax.gdn_recur: state_in shape must match state_out");
        }
    }

    return setError("turbonax.gdn_recur: direct execution is not yet wired; GPU Metal dispatch requires host encoder bridge");
}

// ── Exported Quicksilver Plugin Lifecycle & Introspection C ABI ──────────────

const REGISTERED_OPS = [_]QsOpDesc{
    .{
        .abi_version = QS_PLUGIN_ABI_VERSION,
        .backends_mask = QS_BACKEND_MASK_METAL,
        .min_inputs = 3,
        .max_inputs = 4,
        .num_outputs = 1,
        .flags = QS_OP_FLAG_DETERMINISTIC,
        .name = OP_HINT8_GEMM,
        .userdata = @ptrCast(&g_state_hint8),
        .invoke = &invokeHint8Gemm,
        .deinit = null,
    },
    .{
        .abi_version = QS_PLUGIN_ABI_VERSION,
        .backends_mask = QS_BACKEND_MASK_METAL,
        .min_inputs = 4,
        .max_inputs = 5,
        .num_outputs = 1,
        .flags = QS_OP_FLAG_DETERMINISTIC,
        .name = OP_HINT4L_GEMM,
        .userdata = @ptrCast(&g_state_hint4l),
        .invoke = &invokeHint4lGemm,
        .deinit = null,
    },
    .{
        .abi_version = QS_PLUGIN_ABI_VERSION,
        .backends_mask = QS_BACKEND_MASK_METAL,
        .min_inputs = 4,
        .max_inputs = 6,
        .num_outputs = 2,
        .flags = QS_OP_FLAG_DETERMINISTIC,
        .name = OP_GDN_RECUR,
        .userdata = @ptrCast(&g_state_gdn),
        .invoke = &invokeGdnRecur,
        .deinit = null,
    },
};

const CPU_OPS = [_]QsOpDesc{
    .{
        .abi_version = QS_PLUGIN_ABI_VERSION,
        .backends_mask = QS_BACKEND_MASK_ALL,
        .min_inputs = 3,
        .max_inputs = 4,
        .num_outputs = 1,
        .flags = QS_OP_FLAG_DETERMINISTIC,
        .name = OP_HINT8_GEMM,
        .userdata = @ptrCast(&g_state_hint8),
        .invoke = &invokeHint8GemmCpu,
        .deinit = null,
    },
};

fn initPluginWithOps(
    host: ?*const QsHostApi,
    out_info: ?*QsPluginInfo,
    ops: []const QsOpDesc,
    supported_backends_mask: u32,
) c_int {
    clearError();
    const api = host orelse return setError("turbonax: null QsHostApi passed to qs_plugin_init");
    if (api.abi_version != QS_PLUGIN_ABI_VERSION) {
        return setError("turbonax: QsHostApi abi_version mismatch");
    }

    var registered_count: usize = 0;
    for (ops) |*desc| {
        if (api.register_op(api.registry, desc) != 0) {
            var rb_idx = registered_count;
            while (rb_idx > 0) {
                rb_idx -= 1;
                if (ops[rb_idx].name) |nm| {
                    _ = api.unregister_op(api.registry, nm);
                }
            }
            return setError("turbonax: host.register_op failed during qs_plugin_init");
        }
        registered_count += 1;
    }

    if (out_info) |info| {
        info.* = .{
            .abi_version = QS_PLUGIN_ABI_VERSION,
            .supported_backends_mask = supported_backends_mask,
            .name = PLUGIN_NAME,
            .version = PLUGIN_VERSION,
            .vendor = PLUGIN_VENDOR,
        };
    }
    return 0;
}

/// Quicksilver `PluginRegistry` universal default dynamic library entry point (`QsPluginInitFn`).
/// Validates `host.abi_version == QS_PLUGIN_ABI_VERSION`, populates `out_info`,
/// and registers all deterministic TurboNAX ops with rollback on partial failure.
pub export fn qs_plugin_init(host: ?*const QsHostApi, out_info: ?*QsPluginInfo) callconv(.c) c_int {
    return initPluginWithOps(host, out_info, &REGISTERED_OPS, QS_BACKEND_MASK_METAL);
}

/// Per-endpoint Metal entry point (`entrypoints.metal.symbol` in `quickpack.yaml`).
pub export fn qs_plugin_init_metal(host: ?*const QsHostApi, out_info: ?*QsPluginInfo) callconv(.c) c_int {
    return initPluginWithOps(host, out_info, &REGISTERED_OPS, QS_BACKEND_MASK_METAL);
}

/// Per-endpoint host CPU reference entry point (`entrypoints.cpu.symbol` in `quickpack.yaml`).
pub export fn qs_plugin_init_cpu(host: ?*const QsHostApi, out_info: ?*QsPluginInfo) callconv(.c) c_int {
    return initPluginWithOps(host, out_info, &CPU_OPS, QS_BACKEND_MASK_ALL);
}

/// Optional Quicksilver universal plugin shutdown hook (`QsPluginShutdownFn`).
pub export fn qs_plugin_shutdown() callconv(.c) void {
    clearError();
}

/// Per-endpoint Metal shutdown hook (`entrypoints.metal.shutdown_symbol` in `quickpack.yaml`).
pub export fn qs_plugin_shutdown_metal() callconv(.c) void {
    clearError();
}

/// Per-endpoint CPU reference shutdown hook (`entrypoints.cpu.shutdown_symbol` in `quickpack.yaml`).
pub export fn qs_plugin_shutdown_cpu() callconv(.c) void {
    clearError();
}

/// Returns the NUL-terminated TurboNAX Quicksilver plugin version string.
pub export fn qs_turbonax_plugin_version() callconv(.c) [*:0]const u8 {
    return PLUGIN_VERSION;
}

/// Returns the number of custom ops registered by the TurboNAX plugin.
pub export fn qs_turbonax_op_count() callconv(.c) usize {
    return REGISTERED_OPS.len;
}

/// Returns the embedded deterministic Metal Shading Language (MSL) source for a
/// TurboNAX op or helper key (e.g. `"turbonax.hint8_gemm"`, `"turbonax.hint4l_gemm"`,
/// `"turbonax.gdn_recur"`, `"turbonax.mpp_header"`), or null if unknown.
pub export fn qs_turbonax_kernel_source(op_name: ?[*:0]const u8, out_len: ?*usize) callconv(.c) ?[*]const u8 {
    const nm = op_name orelse return null;
    const key = std.mem.span(nm);
    for (KERNEL_CATALOG) |entry| {
        if (std.mem.eql(u8, entry.key, key)) {
            if (out_len) |len_ptr| len_ptr.* = entry.source.len;
            return entry.source.ptr;
        }
    }
    return null;
}

/// Returns the thread-local last error string set by the plugin (empty string if none).
pub export fn qs_turbonax_last_error() callconv(.c) [*:0]const u8 {
    return tls_last_error;
}

// ── Headless Unit Tests (zero MLX, zero GPU device calls) ────────────────────

test "quicksilver_plugin: exact C ABI struct sizes and offsets on 64-bit" {
    if (@sizeOf(usize) == 8) {
        try std.testing.expectEqual(@as(usize, 136), @sizeOf(QsTensorView));
        try std.testing.expectEqual(@as(usize, 32), @sizeOf(QsPluginInfo));
        try std.testing.expectEqual(@as(usize, 56), @sizeOf(QsOpDesc));
        try std.testing.expectEqual(@as(usize, 48), @sizeOf(QsHostApi));
        try std.testing.expectEqual(@as(usize, 96), @sizeOf(QsOpContext));
        try std.testing.expectEqual(@as(usize, 128), @offsetOf(QsTensorView, "ndim"));
        try std.testing.expectEqual(@as(usize, 129), @offsetOf(QsTensorView, "dtype"));
    }
}

test "quicksilver_plugin: embedded real MSL catalog and version symbol" {
    try std.testing.expectEqualStrings("0.2.0", std.mem.span(qs_turbonax_plugin_version()));
    try std.testing.expectEqual(@as(usize, 3), qs_turbonax_op_count());

    var src_len: usize = 0;
    const h8_ptr = qs_turbonax_kernel_source(OP_HINT8_GEMM, &src_len);
    try std.testing.expect(h8_ptr != null and src_len > 100);

    const h4_ptr = qs_turbonax_kernel_source(OP_HINT4L_GEMM, &src_len);
    try std.testing.expect(h4_ptr != null and src_len > 100);

    const gdn_ptr = qs_turbonax_kernel_source(OP_GDN_RECUR, &src_len);
    try std.testing.expect(gdn_ptr != null and src_len > 100);

    try std.testing.expect(qs_turbonax_kernel_source("turbonax.unknown", &src_len) == null);
}

test "quicksilver_plugin: qs_plugin_init registration and deterministic host hint8_gemm" {
    const MockReg = struct {
        count: usize = 0,
        descs: [8]QsOpDesc = undefined,

        fn regOp(raw: ?*anyopaque, d: ?*const QsOpDesc) callconv(.c) c_int {
            const self: *@This() = @ptrCast(@alignCast(raw orelse return -1));
            const desc = d orelse return -1;
            if (self.count >= self.descs.len) return -1;
            self.descs[self.count] = desc.*;
            self.count += 1;
            return 0;
        }
        fn unregOp(_: ?*anyopaque, _: ?[*:0]const u8) callconv(.c) c_int {
            return 0;
        }
        fn hasOp(_: ?*anyopaque, _: ?[*:0]const u8) callconv(.c) bool {
            return false;
        }
        fn invOp(_: ?*anyopaque, _: ?[*:0]const u8, _: ?*QsOpContext) callconv(.c) c_int {
            return -1;
        }
    };

    var mock: MockReg = .{};
    const host_api: QsHostApi = .{
        .abi_version = QS_PLUGIN_ABI_VERSION,
        .registry = @ptrCast(&mock),
        .register_op = &MockReg.regOp,
        .unregister_op = &MockReg.unregOp,
        .has_op = &MockReg.hasOp,
        .invoke_op = &MockReg.invOp,
    };
    var info: QsPluginInfo = .{};
    try std.testing.expectEqual(@as(c_int, 0), qs_plugin_init(&host_api, &info));
    try std.testing.expectEqual(@as(usize, 3), mock.count);
    try std.testing.expectEqual(QS_PLUGIN_ABI_VERSION, info.abi_version);
    try std.testing.expectEqualStrings("turbonax", std.mem.span(info.name.?));
    try std.testing.expectEqualStrings("0.2.0", std.mem.span(info.version.?));

    // All ops must be deterministic and must NOT advertise REPLAYABLE before ReplayGraph encoding exists.
    for (0..mock.count) |op_idx| {
        try std.testing.expectEqual(QS_OP_FLAG_DETERMINISTIC, mock.descs[op_idx].flags);
        try std.testing.expectEqual(@as(u32, 0), mock.descs[op_idx].flags & QS_OP_FLAG_REPLAYABLE);
    }

    // Deterministic host HINT8 [1, 256] x [2, 256]^T -> [1, 2].
    var x_buf: [256]f32 = @splat(1.0);
    var w_buf: [2 * 256]i8 = @splat(0);
    for (0..256) |idx| {
        w_buf[idx] = 2;
        w_buf[256 + idx] = -3;
    }
    var s_buf: [2]f32 = .{ 0.5, 0.25 };
    var y_buf: [2]f32 = @splat(0.0);

    var ins = [_]QsTensorView{
        .{ .host_ptr = @ptrCast(&x_buf), .shape = .{ 1, 256, 0, 0, 0, 0, 0, 0 }, .strides = .{ 256, 1, 0, 0, 0, 0, 0, 0 }, .ndim = 2, .dtype = QS_DTYPE_FLOAT32 },
        .{ .host_ptr = @ptrCast(&w_buf), .shape = .{ 2, 256, 0, 0, 0, 0, 0, 0 }, .strides = .{ 256, 1, 0, 0, 0, 0, 0, 0 }, .ndim = 2, .dtype = QS_DTYPE_INT8 },
        .{ .host_ptr = @ptrCast(&s_buf), .shape = .{ 1, 2, 0, 0, 0, 0, 0, 0 }, .strides = .{ 2, 1, 0, 0, 0, 0, 0, 0 }, .ndim = 2, .dtype = QS_DTYPE_FLOAT32 },
    };
    var outs = [_]QsTensorView{
        .{ .host_ptr = @ptrCast(&y_buf), .shape = .{ 1, 2, 0, 0, 0, 0, 0, 0 }, .strides = .{ 2, 1, 0, 0, 0, 0, 0, 0 }, .ndim = 2, .dtype = QS_DTYPE_FLOAT32 },
    };
    var ctx: QsOpContext = .{
        .abi_version = QS_PLUGIN_ABI_VERSION,
        .backend_kind = QS_BACKEND_METAL,
        .inputs = &ins,
        .num_inputs = 3,
        .outputs = &outs,
        .num_outputs = 1,
    };
    try std.testing.expectEqual(@as(c_int, 0), mock.descs[0].invoke.?(&ctx, mock.descs[0].userdata));
    try std.testing.expectApproxEqAbs(@as(f32, 256.0), y_buf[0], 1e-4);
    try std.testing.expectApproxEqAbs(@as(f32, -192.0), y_buf[1], 1e-4);

    // Invalid K (not multiple of 256) must fail cleanly.
    ins[0].shape[1] = 128;
    ins[1].shape[1] = 128;
    try std.testing.expectEqual(@as(c_int, -1), mock.descs[0].invoke.?(&ctx, mock.descs[0].userdata));

    // GPU-backed `hint4l_gemm` must return non-zero error (never silent no-op `0`).
    const dummy_gpu: *anyopaque = @ptrFromInt(0x4000);
    const h4_ins = [_]QsTensorView{
        .{ .mtl_buf = dummy_gpu, .shape = .{ 1, 256, 0, 0, 0, 0, 0, 0 }, .strides = .{ 256, 1, 0, 0, 0, 0, 0, 0 }, .ndim = 2, .dtype = QS_DTYPE_BFLOAT16 },
        .{ .mtl_buf = dummy_gpu, .shape = .{ 64, 128, 0, 0, 0, 0, 0, 0 }, .strides = .{ 128, 1, 0, 0, 0, 0, 0, 0 }, .ndim = 2, .dtype = QS_DTYPE_UINT8 },
        .{ .mtl_buf = dummy_gpu, .shape = .{ 1, 64, 0, 0, 0, 0, 0, 0 }, .strides = .{ 64, 1, 0, 0, 0, 0, 0, 0 }, .ndim = 2, .dtype = QS_DTYPE_UINT64 },
        .{ .mtl_buf = dummy_gpu, .shape = .{ 1, 64, 0, 0, 0, 0, 0, 0 }, .strides = .{ 64, 1, 0, 0, 0, 0, 0, 0 }, .ndim = 2, .dtype = QS_DTYPE_FLOAT32 },
    };
    var h4_outs = [_]QsTensorView{
        .{ .mtl_buf = dummy_gpu, .shape = .{ 1, 64, 0, 0, 0, 0, 0, 0 }, .strides = .{ 64, 1, 0, 0, 0, 0, 0, 0 }, .ndim = 2, .dtype = QS_DTYPE_BFLOAT16 },
    };
    var h4_ctx: QsOpContext = .{
        .abi_version = QS_PLUGIN_ABI_VERSION,
        .backend_kind = QS_BACKEND_METAL,
        .inputs = &h4_ins,
        .num_inputs = 4,
        .outputs = &h4_outs,
        .num_outputs = 1,
    };
    try std.testing.expectEqual(@as(c_int, -1), mock.descs[1].invoke.?(&h4_ctx, mock.descs[1].userdata));
    try std.testing.expect(std.mem.indexOf(u8, std.mem.span(qs_turbonax_last_error()), "not yet wired") != null);

    // GPU-backed `gdn_recur` must validate contract and return non-zero error (never silent `0`).
    const gdn_ins = [_]QsTensorView{
        .{ .mtl_buf = dummy_gpu, .shape = .{ 1, 16, 64, 128, 0, 0, 0, 0 }, .strides = .{ 16 * 64 * 128, 64 * 128, 128, 1, 0, 0, 0, 0 }, .ndim = 4, .dtype = QS_DTYPE_BFLOAT16 },
        .{ .mtl_buf = dummy_gpu, .shape = .{ 1, 16, 64, 128, 0, 0, 0, 0 }, .strides = .{ 16 * 64 * 128, 64 * 128, 128, 1, 0, 0, 0, 0 }, .ndim = 4, .dtype = QS_DTYPE_BFLOAT16 },
        .{ .mtl_buf = dummy_gpu, .shape = .{ 1, 32, 64, 128, 0, 0, 0, 0 }, .strides = .{ 32 * 64 * 128, 64 * 128, 128, 1, 0, 0, 0, 0 }, .ndim = 4, .dtype = QS_DTYPE_BFLOAT16 },
        .{ .mtl_buf = dummy_gpu, .shape = .{ 1, 32, 128, 128, 0, 0, 0, 0 }, .strides = .{ 32 * 128 * 128, 128 * 128, 128, 1, 0, 0, 0, 0 }, .ndim = 4, .dtype = QS_DTYPE_FLOAT32 },
    };
    var gdn_outs = [_]QsTensorView{
        .{ .mtl_buf = dummy_gpu, .shape = .{ 1, 32, 64, 128, 0, 0, 0, 0 }, .strides = .{ 32 * 64 * 128, 64 * 128, 128, 1, 0, 0, 0, 0 }, .ndim = 4, .dtype = QS_DTYPE_BFLOAT16 },
        .{ .mtl_buf = dummy_gpu, .shape = .{ 1, 32, 128, 128, 0, 0, 0, 0 }, .strides = .{ 32 * 128 * 128, 128 * 128, 128, 1, 0, 0, 0, 0 }, .ndim = 4, .dtype = QS_DTYPE_FLOAT32 },
    };
    var gdn_ctx: QsOpContext = .{
        .abi_version = QS_PLUGIN_ABI_VERSION,
        .backend_kind = QS_BACKEND_METAL,
        .inputs = &gdn_ins,
        .num_inputs = 4,
        .outputs = &gdn_outs,
        .num_outputs = 2,
    };
    try std.testing.expectEqual(@as(c_int, -1), mock.descs[2].invoke.?(&gdn_ctx, mock.descs[2].userdata));
    try std.testing.expect(std.mem.indexOf(u8, std.mem.span(qs_turbonax_last_error()), "not yet wired") != null);
    qs_plugin_shutdown();
}

test "quicksilver_plugin: non-zero byte_offset does not double-offset host_ptr" {
    // Allocate padded backing storage with sentinels before and after each active view.
    var x_storage: [16 + 256 + 16]f32 = @splat(999.0);
    var w_storage: [32 + 2 * 256 + 32]i8 = @splat(127);
    var s_storage: [8 + 2 + 8]f32 = @splat(77.0);
    var y_storage: [12 + 2 + 12]f32 = @splat(-555.0);

    for (0..256) |idx| {
        x_storage[16 + idx] = 1.0;
        w_storage[32 + idx] = 2;
        w_storage[32 + 256 + idx] = -3;
    }
    s_storage[8] = 0.5;
    s_storage[9] = 0.25;

    const x_off: usize = 16 * @sizeOf(f32);
    const w_off: usize = 32;
    const s_off: usize = 8 * @sizeOf(f32);
    const y_off: usize = 4 * @sizeOf(f32);

    const x_base: [*]u8 = @ptrCast(&x_storage);
    const w_base: [*]u8 = @ptrCast(&w_storage);
    const s_base: [*]u8 = @ptrCast(&s_storage);
    const y_base: [*]u8 = @ptrCast(&y_storage);

    // Per Quicksilver contract, host_ptr already points to base + byte_offset.
    const ins = [_]QsTensorView{
        .{ .host_ptr = x_base + x_off, .byte_offset = x_off, .shape = .{ 1, 256, 0, 0, 0, 0, 0, 0 }, .strides = .{ 256, 1, 0, 0, 0, 0, 0, 0 }, .ndim = 2, .dtype = QS_DTYPE_FLOAT32 },
        .{ .host_ptr = w_base + w_off, .byte_offset = w_off, .shape = .{ 2, 256, 0, 0, 0, 0, 0, 0 }, .strides = .{ 256, 1, 0, 0, 0, 0, 0, 0 }, .ndim = 2, .dtype = QS_DTYPE_INT8 },
        .{ .host_ptr = s_base + s_off, .byte_offset = s_off, .shape = .{ 1, 2, 0, 0, 0, 0, 0, 0 }, .strides = .{ 2, 1, 0, 0, 0, 0, 0, 0 }, .ndim = 2, .dtype = QS_DTYPE_FLOAT32 },
    };
    var outs = [_]QsTensorView{
        .{ .host_ptr = y_base + y_off, .byte_offset = y_off, .shape = .{ 1, 2, 0, 0, 0, 0, 0, 0 }, .strides = .{ 2, 1, 0, 0, 0, 0, 0, 0 }, .ndim = 2, .dtype = QS_DTYPE_FLOAT32 },
    };
    var ctx: QsOpContext = .{
        .abi_version = QS_PLUGIN_ABI_VERSION,
        .backend_kind = QS_BACKEND_METAL,
        .inputs = &ins,
        .num_inputs = 3,
        .outputs = &outs,
        .num_outputs = 1,
    };

    try std.testing.expectEqual(@as(c_int, 0), invokeHint8Gemm(&ctx, null));
    try std.testing.expectApproxEqAbs(@as(f32, 256.0), y_storage[4], 1e-4);
    try std.testing.expectApproxEqAbs(@as(f32, -192.0), y_storage[5], 1e-4);
    // Sentinel regions before and after [4..6] must remain untouched.
    for (0..4) |idx| {
        try std.testing.expectEqual(@as(f32, -555.0), y_storage[idx]);
    }
    for (6..y_storage.len) |idx| {
        try std.testing.expectEqual(@as(f32, -555.0), y_storage[idx]);
    }
}

test "quicksilver_plugin: non-contiguous, negative, partial-zero, and all-zero strides rejected" {
    var x_buf: [2 * 256]f32 = @splat(1.0);
    var w_buf: [2 * 256]i8 = @splat(1);
    var s_buf: [2]f32 = @splat(1.0);
    var y_buf: [2 * 2]f32 = @splat(-1.0);

    const bad_strides = [_][MAX_DIMS]i64{
        .{ 512, 1, 0, 0, 0, 0, 0, 0 }, // padded row stride
        .{ 1, 2, 0, 0, 0, 0, 0, 0 }, // transposed / non-unit inner stride
        .{ -256, 1, 0, 0, 0, 0, 0, 0 }, // negative stride
        .{ 0, 1, 0, 0, 0, 0, 0, 0 }, // broadcast / partially-zero outer stride
        .{ 256, 0, 0, 0, 0, 0, 0, 0 }, // zero inner stride
        .{ 0, 0, 0, 0, 0, 0, 0, 0 }, // all-zero broadcast view
    };

    for (bad_strides) |st| {
        const ins = [_]QsTensorView{
            .{ .host_ptr = @ptrCast(&x_buf), .shape = .{ 2, 256, 0, 0, 0, 0, 0, 0 }, .strides = st, .ndim = 2, .dtype = QS_DTYPE_FLOAT32 },
            .{ .host_ptr = @ptrCast(&w_buf), .shape = .{ 2, 256, 0, 0, 0, 0, 0, 0 }, .strides = .{ 256, 1, 0, 0, 0, 0, 0, 0 }, .ndim = 2, .dtype = QS_DTYPE_INT8 },
            .{ .host_ptr = @ptrCast(&s_buf), .shape = .{ 1, 2, 0, 0, 0, 0, 0, 0 }, .strides = .{ 2, 1, 0, 0, 0, 0, 0, 0 }, .ndim = 2, .dtype = QS_DTYPE_FLOAT32 },
        };
        var outs = [_]QsTensorView{
            .{ .host_ptr = @ptrCast(&y_buf), .shape = .{ 2, 2, 0, 0, 0, 0, 0, 0 }, .strides = .{ 2, 1, 0, 0, 0, 0, 0, 0 }, .ndim = 2, .dtype = QS_DTYPE_FLOAT32 },
        };
        var ctx: QsOpContext = .{
            .abi_version = QS_PLUGIN_ABI_VERSION,
            .backend_kind = QS_BACKEND_METAL,
            .inputs = &ins,
            .num_inputs = 3,
            .outputs = &outs,
            .num_outputs = 1,
        };
        try std.testing.expectEqual(@as(c_int, -1), invokeHint8Gemm(&ctx, null));
        try std.testing.expect(std.mem.indexOf(u8, std.mem.span(qs_turbonax_last_error()), "contiguous") != null);
    }

    // All-zero strides on output tensor must also be rejected.
    {
        const ins = [_]QsTensorView{
            .{ .host_ptr = @ptrCast(&x_buf), .shape = .{ 2, 256, 0, 0, 0, 0, 0, 0 }, .strides = .{ 256, 1, 0, 0, 0, 0, 0, 0 }, .ndim = 2, .dtype = QS_DTYPE_FLOAT32 },
            .{ .host_ptr = @ptrCast(&w_buf), .shape = .{ 2, 256, 0, 0, 0, 0, 0, 0 }, .strides = .{ 256, 1, 0, 0, 0, 0, 0, 0 }, .ndim = 2, .dtype = QS_DTYPE_INT8 },
            .{ .host_ptr = @ptrCast(&s_buf), .shape = .{ 1, 2, 0, 0, 0, 0, 0, 0 }, .strides = .{ 2, 1, 0, 0, 0, 0, 0, 0 }, .ndim = 2, .dtype = QS_DTYPE_FLOAT32 },
        };
        var outs = [_]QsTensorView{
            .{ .host_ptr = @ptrCast(&y_buf), .shape = .{ 2, 2, 0, 0, 0, 0, 0, 0 }, .strides = @splat(0), .ndim = 2, .dtype = QS_DTYPE_FLOAT32 },
        };
        var ctx: QsOpContext = .{
            .abi_version = QS_PLUGIN_ABI_VERSION,
            .backend_kind = QS_BACKEND_METAL,
            .inputs = &ins,
            .num_inputs = 3,
            .outputs = &outs,
            .num_outputs = 1,
        };
        try std.testing.expectEqual(@as(c_int, -1), invokeHint8Gemm(&ctx, null));
        try std.testing.expect(std.mem.indexOf(u8, std.mem.span(qs_turbonax_last_error()), "contiguous") != null);
    }

    // Output must remain untouched on every rejected call.
    for (y_buf) |val| {
        try std.testing.expectEqual(@as(f32, -1.0), val);
    }
}

test "quicksilver_plugin: GPU, encoder, replay_graph, non-F32, inline_ptr, and 4th-input paths return error" {
    var x_buf: [256]f32 = @splat(1.0);
    var w_buf: [2 * 256]i8 = @splat(2);
    var s_buf: [2]f32 = .{ 0.5, 0.25 };
    var extra_buf: [2]f32 = @splat(0.0);
    var y_buf: [2]f32 = @splat(-99.0);
    const dummy_gpu: *anyopaque = @ptrFromInt(0x4000);

    // 1. GPU mtl_buf attached -> must fail cleanly without touching host output.
    {
        const ins = [_]QsTensorView{
            .{ .mtl_buf = dummy_gpu, .host_ptr = @ptrCast(&x_buf), .shape = .{ 1, 256, 0, 0, 0, 0, 0, 0 }, .strides = .{ 256, 1, 0, 0, 0, 0, 0, 0 }, .ndim = 2, .dtype = QS_DTYPE_FLOAT32 },
            .{ .host_ptr = @ptrCast(&w_buf), .shape = .{ 2, 256, 0, 0, 0, 0, 0, 0 }, .strides = .{ 256, 1, 0, 0, 0, 0, 0, 0 }, .ndim = 2, .dtype = QS_DTYPE_INT8 },
            .{ .host_ptr = @ptrCast(&s_buf), .shape = .{ 1, 2, 0, 0, 0, 0, 0, 0 }, .strides = .{ 2, 1, 0, 0, 0, 0, 0, 0 }, .ndim = 2, .dtype = QS_DTYPE_FLOAT32 },
        };
        var outs = [_]QsTensorView{
            .{ .host_ptr = @ptrCast(&y_buf), .shape = .{ 1, 2, 0, 0, 0, 0, 0, 0 }, .strides = .{ 2, 1, 0, 0, 0, 0, 0, 0 }, .ndim = 2, .dtype = QS_DTYPE_FLOAT32 },
        };
        var ctx: QsOpContext = .{
            .abi_version = QS_PLUGIN_ABI_VERSION,
            .backend_kind = QS_BACKEND_METAL,
            .inputs = &ins,
            .num_inputs = 3,
            .outputs = &outs,
            .num_outputs = 1,
        };
        try std.testing.expectEqual(@as(c_int, -1), invokeHint8Gemm(&ctx, null));
        try std.testing.expect(std.mem.indexOf(u8, std.mem.span(qs_turbonax_last_error()), "encoder bridge") != null);
        try std.testing.expectEqual(@as(f32, -99.0), y_buf[0]);
    }

    // 2. Non-null encoder_raw -> must fail cleanly.
    {
        const ins = [_]QsTensorView{
            .{ .host_ptr = @ptrCast(&x_buf), .shape = .{ 1, 256, 0, 0, 0, 0, 0, 0 }, .strides = .{ 256, 1, 0, 0, 0, 0, 0, 0 }, .ndim = 2, .dtype = QS_DTYPE_FLOAT32 },
            .{ .host_ptr = @ptrCast(&w_buf), .shape = .{ 2, 256, 0, 0, 0, 0, 0, 0 }, .strides = .{ 256, 1, 0, 0, 0, 0, 0, 0 }, .ndim = 2, .dtype = QS_DTYPE_INT8 },
            .{ .host_ptr = @ptrCast(&s_buf), .shape = .{ 1, 2, 0, 0, 0, 0, 0, 0 }, .strides = .{ 2, 1, 0, 0, 0, 0, 0, 0 }, .ndim = 2, .dtype = QS_DTYPE_FLOAT32 },
        };
        var outs = [_]QsTensorView{
            .{ .host_ptr = @ptrCast(&y_buf), .shape = .{ 1, 2, 0, 0, 0, 0, 0, 0 }, .strides = .{ 2, 1, 0, 0, 0, 0, 0, 0 }, .ndim = 2, .dtype = QS_DTYPE_FLOAT32 },
        };
        var ctx: QsOpContext = .{
            .abi_version = QS_PLUGIN_ABI_VERSION,
            .backend_kind = QS_BACKEND_METAL,
            .encoder_raw = dummy_gpu,
            .inputs = &ins,
            .num_inputs = 3,
            .outputs = &outs,
            .num_outputs = 1,
        };
        try std.testing.expectEqual(@as(c_int, -1), invokeHint8Gemm(&ctx, null));
        try std.testing.expect(std.mem.indexOf(u8, std.mem.span(qs_turbonax_last_error()), "encoder bridge") != null);
        try std.testing.expectEqual(@as(f32, -99.0), y_buf[0]);
    }

    // 2b. Non-null replay_graph_raw -> must fail cleanly without executing on CPU.
    {
        const ins = [_]QsTensorView{
            .{ .host_ptr = @ptrCast(&x_buf), .shape = .{ 1, 256, 0, 0, 0, 0, 0, 0 }, .strides = .{ 256, 1, 0, 0, 0, 0, 0, 0 }, .ndim = 2, .dtype = QS_DTYPE_FLOAT32 },
            .{ .host_ptr = @ptrCast(&w_buf), .shape = .{ 2, 256, 0, 0, 0, 0, 0, 0 }, .strides = .{ 256, 1, 0, 0, 0, 0, 0, 0 }, .ndim = 2, .dtype = QS_DTYPE_INT8 },
            .{ .host_ptr = @ptrCast(&s_buf), .shape = .{ 1, 2, 0, 0, 0, 0, 0, 0 }, .strides = .{ 2, 1, 0, 0, 0, 0, 0, 0 }, .ndim = 2, .dtype = QS_DTYPE_FLOAT32 },
        };
        var outs = [_]QsTensorView{
            .{ .host_ptr = @ptrCast(&y_buf), .shape = .{ 1, 2, 0, 0, 0, 0, 0, 0 }, .strides = .{ 2, 1, 0, 0, 0, 0, 0, 0 }, .ndim = 2, .dtype = QS_DTYPE_FLOAT32 },
        };
        var ctx: QsOpContext = .{
            .abi_version = QS_PLUGIN_ABI_VERSION,
            .backend_kind = QS_BACKEND_METAL,
            .replay_graph_raw = dummy_gpu,
            .inputs = &ins,
            .num_inputs = 3,
            .outputs = &outs,
            .num_outputs = 1,
        };
        try std.testing.expectEqual(@as(c_int, -1), invokeHint8Gemm(&ctx, null));
        try std.testing.expect(std.mem.indexOf(u8, std.mem.span(qs_turbonax_last_error()), "replay-graph") != null);
        try std.testing.expectEqual(@as(f32, -99.0), y_buf[0]);
    }

    // 3. Non-F32 dtype (BF16) on host -> must fail cleanly.
    {
        const ins = [_]QsTensorView{
            .{ .host_ptr = @ptrCast(&x_buf), .shape = .{ 1, 256, 0, 0, 0, 0, 0, 0 }, .strides = .{ 256, 1, 0, 0, 0, 0, 0, 0 }, .ndim = 2, .dtype = QS_DTYPE_BFLOAT16 },
            .{ .host_ptr = @ptrCast(&w_buf), .shape = .{ 2, 256, 0, 0, 0, 0, 0, 0 }, .strides = .{ 256, 1, 0, 0, 0, 0, 0, 0 }, .ndim = 2, .dtype = QS_DTYPE_INT8 },
            .{ .host_ptr = @ptrCast(&s_buf), .shape = .{ 1, 2, 0, 0, 0, 0, 0, 0 }, .strides = .{ 2, 1, 0, 0, 0, 0, 0, 0 }, .ndim = 2, .dtype = QS_DTYPE_FLOAT32 },
        };
        var outs = [_]QsTensorView{
            .{ .host_ptr = @ptrCast(&y_buf), .shape = .{ 1, 2, 0, 0, 0, 0, 0, 0 }, .strides = .{ 2, 1, 0, 0, 0, 0, 0, 0 }, .ndim = 2, .dtype = QS_DTYPE_FLOAT32 },
        };
        var ctx: QsOpContext = .{
            .abi_version = QS_PLUGIN_ABI_VERSION,
            .backend_kind = QS_BACKEND_METAL,
            .inputs = &ins,
            .num_inputs = 3,
            .outputs = &outs,
            .num_outputs = 1,
        };
        try std.testing.expectEqual(@as(c_int, -1), invokeHint8Gemm(&ctx, null));
        try std.testing.expect(std.mem.indexOf(u8, std.mem.span(qs_turbonax_last_error()), "only F32") != null);
    }

    // 4. inline_ptr attached -> must fail cleanly.
    {
        const ins = [_]QsTensorView{
            .{ .host_ptr = @ptrCast(&x_buf), .inline_ptr = @ptrCast(&x_buf), .shape = .{ 1, 256, 0, 0, 0, 0, 0, 0 }, .strides = .{ 256, 1, 0, 0, 0, 0, 0, 0 }, .ndim = 2, .dtype = QS_DTYPE_FLOAT32 },
            .{ .host_ptr = @ptrCast(&w_buf), .shape = .{ 2, 256, 0, 0, 0, 0, 0, 0 }, .strides = .{ 256, 1, 0, 0, 0, 0, 0, 0 }, .ndim = 2, .dtype = QS_DTYPE_INT8 },
            .{ .host_ptr = @ptrCast(&s_buf), .shape = .{ 1, 2, 0, 0, 0, 0, 0, 0 }, .strides = .{ 2, 1, 0, 0, 0, 0, 0, 0 }, .ndim = 2, .dtype = QS_DTYPE_FLOAT32 },
        };
        var outs = [_]QsTensorView{
            .{ .host_ptr = @ptrCast(&y_buf), .shape = .{ 1, 2, 0, 0, 0, 0, 0, 0 }, .strides = .{ 2, 1, 0, 0, 0, 0, 0, 0 }, .ndim = 2, .dtype = QS_DTYPE_FLOAT32 },
        };
        var ctx: QsOpContext = .{
            .abi_version = QS_PLUGIN_ABI_VERSION,
            .backend_kind = QS_BACKEND_METAL,
            .inputs = &ins,
            .num_inputs = 3,
            .outputs = &outs,
            .num_outputs = 1,
        };
        try std.testing.expectEqual(@as(c_int, -1), invokeHint8Gemm(&ctx, null));
        try std.testing.expect(std.mem.indexOf(u8, std.mem.span(qs_turbonax_last_error()), "inline_ptr") != null);
    }

    // 5. Unsupported 4th input on pure host F32 -> must fail cleanly.
    {
        const ins = [_]QsTensorView{
            .{ .host_ptr = @ptrCast(&x_buf), .shape = .{ 1, 256, 0, 0, 0, 0, 0, 0 }, .strides = .{ 256, 1, 0, 0, 0, 0, 0, 0 }, .ndim = 2, .dtype = QS_DTYPE_FLOAT32 },
            .{ .host_ptr = @ptrCast(&w_buf), .shape = .{ 2, 256, 0, 0, 0, 0, 0, 0 }, .strides = .{ 256, 1, 0, 0, 0, 0, 0, 0 }, .ndim = 2, .dtype = QS_DTYPE_INT8 },
            .{ .host_ptr = @ptrCast(&s_buf), .shape = .{ 1, 2, 0, 0, 0, 0, 0, 0 }, .strides = .{ 2, 1, 0, 0, 0, 0, 0, 0 }, .ndim = 2, .dtype = QS_DTYPE_FLOAT32 },
            .{ .host_ptr = @ptrCast(&extra_buf), .shape = .{ 2, 0, 0, 0, 0, 0, 0, 0 }, .strides = .{ 1, 0, 0, 0, 0, 0, 0, 0 }, .ndim = 1, .dtype = QS_DTYPE_FLOAT32 },
        };
        var outs = [_]QsTensorView{
            .{ .host_ptr = @ptrCast(&y_buf), .shape = .{ 1, 2, 0, 0, 0, 0, 0, 0 }, .strides = .{ 2, 1, 0, 0, 0, 0, 0, 0 }, .ndim = 2, .dtype = QS_DTYPE_FLOAT32 },
        };
        var ctx: QsOpContext = .{
            .abi_version = QS_PLUGIN_ABI_VERSION,
            .backend_kind = QS_BACKEND_METAL,
            .inputs = &ins,
            .num_inputs = 4,
            .outputs = &outs,
            .num_outputs = 1,
        };
        try std.testing.expectEqual(@as(c_int, -1), invokeHint8Gemm(&ctx, null));
        try std.testing.expect(std.mem.indexOf(u8, std.mem.span(qs_turbonax_last_error()), "optional 4th input") != null);
        try std.testing.expectEqual(@as(f32, -99.0), y_buf[0]);
    }
}

test "quicksilver_plugin: gdn_recur validates sequence length, state_out dims, aux inputs, and overflow" {
    const dummy_gpu: *anyopaque = @ptrFromInt(0x4000);

    // 1. Mismatched sequence length between q (T=64) and v (T=32) must fail with sequence length error.
    {
        const ins = [_]QsTensorView{
            .{ .mtl_buf = dummy_gpu, .shape = .{ 1, 16, 64, 128, 0, 0, 0, 0 }, .strides = .{ 16 * 64 * 128, 64 * 128, 128, 1, 0, 0, 0, 0 }, .ndim = 4, .dtype = QS_DTYPE_BFLOAT16 },
            .{ .mtl_buf = dummy_gpu, .shape = .{ 1, 16, 64, 128, 0, 0, 0, 0 }, .strides = .{ 16 * 64 * 128, 64 * 128, 128, 1, 0, 0, 0, 0 }, .ndim = 4, .dtype = QS_DTYPE_BFLOAT16 },
            .{ .mtl_buf = dummy_gpu, .shape = .{ 1, 32, 32, 128, 0, 0, 0, 0 }, .strides = .{ 32 * 32 * 128, 32 * 128, 128, 1, 0, 0, 0, 0 }, .ndim = 4, .dtype = QS_DTYPE_BFLOAT16 },
            .{ .mtl_buf = dummy_gpu, .shape = .{ 1, 32, 128, 128, 0, 0, 0, 0 }, .strides = .{ 32 * 128 * 128, 128 * 128, 128, 1, 0, 0, 0, 0 }, .ndim = 4, .dtype = QS_DTYPE_FLOAT32 },
        };
        var outs = [_]QsTensorView{
            .{ .mtl_buf = dummy_gpu, .shape = .{ 1, 32, 32, 128, 0, 0, 0, 0 }, .strides = .{ 32 * 32 * 128, 32 * 128, 128, 1, 0, 0, 0, 0 }, .ndim = 4, .dtype = QS_DTYPE_BFLOAT16 },
            .{ .mtl_buf = dummy_gpu, .shape = .{ 1, 32, 128, 128, 0, 0, 0, 0 }, .strides = .{ 32 * 128 * 128, 128 * 128, 128, 1, 0, 0, 0, 0 }, .ndim = 4, .dtype = QS_DTYPE_FLOAT32 },
        };
        var ctx: QsOpContext = .{
            .abi_version = QS_PLUGIN_ABI_VERSION,
            .backend_kind = QS_BACKEND_METAL,
            .inputs = &ins,
            .num_inputs = 4,
            .outputs = &outs,
            .num_outputs = 2,
        };
        try std.testing.expectEqual(@as(c_int, -1), invokeGdnRecur(&ctx, null));
        try std.testing.expect(std.mem.indexOf(u8, std.mem.span(qs_turbonax_last_error()), "sequence length") != null);
    }

    // 2. Mismatched state_out leading head dim (Hv=16 vs v Hv=32) must fail.
    {
        const ins = [_]QsTensorView{
            .{ .mtl_buf = dummy_gpu, .shape = .{ 1, 16, 64, 128, 0, 0, 0, 0 }, .strides = .{ 16 * 64 * 128, 64 * 128, 128, 1, 0, 0, 0, 0 }, .ndim = 4, .dtype = QS_DTYPE_BFLOAT16 },
            .{ .mtl_buf = dummy_gpu, .shape = .{ 1, 16, 64, 128, 0, 0, 0, 0 }, .strides = .{ 16 * 64 * 128, 64 * 128, 128, 1, 0, 0, 0, 0 }, .ndim = 4, .dtype = QS_DTYPE_BFLOAT16 },
            .{ .mtl_buf = dummy_gpu, .shape = .{ 1, 32, 64, 128, 0, 0, 0, 0 }, .strides = .{ 32 * 64 * 128, 64 * 128, 128, 1, 0, 0, 0, 0 }, .ndim = 4, .dtype = QS_DTYPE_BFLOAT16 },
            .{ .mtl_buf = dummy_gpu, .shape = .{ 1, 16, 128, 128, 0, 0, 0, 0 }, .strides = .{ 16 * 128 * 128, 128 * 128, 128, 1, 0, 0, 0, 0 }, .ndim = 4, .dtype = QS_DTYPE_FLOAT32 },
        };
        var outs = [_]QsTensorView{
            .{ .mtl_buf = dummy_gpu, .shape = .{ 1, 32, 64, 128, 0, 0, 0, 0 }, .strides = .{ 32 * 64 * 128, 64 * 128, 128, 1, 0, 0, 0, 0 }, .ndim = 4, .dtype = QS_DTYPE_BFLOAT16 },
            .{ .mtl_buf = dummy_gpu, .shape = .{ 1, 16, 128, 128, 0, 0, 0, 0 }, .strides = .{ 16 * 128 * 128, 128 * 128, 128, 1, 0, 0, 0, 0 }, .ndim = 4, .dtype = QS_DTYPE_FLOAT32 },
        };
        var ctx: QsOpContext = .{
            .abi_version = QS_PLUGIN_ABI_VERSION,
            .backend_kind = QS_BACKEND_METAL,
            .inputs = &ins,
            .num_inputs = 4,
            .outputs = &outs,
            .num_outputs = 2,
        };
        try std.testing.expectEqual(@as(c_int, -1), invokeGdnRecur(&ctx, null));
        try std.testing.expect(std.mem.indexOf(u8, std.mem.span(qs_turbonax_last_error()), "state_out leading") != null);
    }

    // 3. 6-input form with mismatched auxiliary g shape must fail before dispatch check.
    {
        var ins = [_]QsTensorView{
            .{ .mtl_buf = dummy_gpu, .shape = .{ 1, 16, 64, 128, 0, 0, 0, 0 }, .strides = .{ 16 * 64 * 128, 64 * 128, 128, 1, 0, 0, 0, 0 }, .ndim = 4, .dtype = QS_DTYPE_BFLOAT16 },
            .{ .mtl_buf = dummy_gpu, .shape = .{ 1, 16, 64, 128, 0, 0, 0, 0 }, .strides = .{ 16 * 64 * 128, 64 * 128, 128, 1, 0, 0, 0, 0 }, .ndim = 4, .dtype = QS_DTYPE_BFLOAT16 },
            .{ .mtl_buf = dummy_gpu, .shape = .{ 1, 32, 64, 128, 0, 0, 0, 0 }, .strides = .{ 32 * 64 * 128, 64 * 128, 128, 1, 0, 0, 0, 0 }, .ndim = 4, .dtype = QS_DTYPE_BFLOAT16 },
            .{ .mtl_buf = dummy_gpu, .shape = .{ 1, 32, 32, 0, 0, 0, 0, 0 }, .strides = .{ 32 * 32, 32, 1, 0, 0, 0, 0, 0 }, .ndim = 3, .dtype = QS_DTYPE_FLOAT32 }, // bad T=32
            .{ .mtl_buf = dummy_gpu, .shape = .{ 1, 32, 64, 0, 0, 0, 0, 0 }, .strides = .{ 32 * 64, 64, 1, 0, 0, 0, 0, 0 }, .ndim = 3, .dtype = QS_DTYPE_FLOAT32 },
            .{ .mtl_buf = dummy_gpu, .shape = .{ 1, 32, 128, 128, 0, 0, 0, 0 }, .strides = .{ 32 * 128 * 128, 128 * 128, 128, 1, 0, 0, 0, 0 }, .ndim = 4, .dtype = QS_DTYPE_FLOAT32 },
        };
        var outs = [_]QsTensorView{
            .{ .mtl_buf = dummy_gpu, .shape = .{ 1, 32, 64, 128, 0, 0, 0, 0 }, .strides = .{ 32 * 64 * 128, 64 * 128, 128, 1, 0, 0, 0, 0 }, .ndim = 4, .dtype = QS_DTYPE_BFLOAT16 },
            .{ .mtl_buf = dummy_gpu, .shape = .{ 1, 32, 128, 128, 0, 0, 0, 0 }, .strides = .{ 32 * 128 * 128, 128 * 128, 128, 1, 0, 0, 0, 0 }, .ndim = 4, .dtype = QS_DTYPE_FLOAT32 },
        };
        var ctx: QsOpContext = .{
            .abi_version = QS_PLUGIN_ABI_VERSION,
            .backend_kind = QS_BACKEND_METAL,
            .inputs = &ins,
            .num_inputs = 6,
            .outputs = &outs,
            .num_outputs = 2,
        };
        try std.testing.expectEqual(@as(c_int, -1), invokeGdnRecur(&ctx, null));
        try std.testing.expect(std.mem.indexOf(u8, std.mem.span(qs_turbonax_last_error()), "g shape") != null);

        // Fix g shape, break state_in shape -> must fail with state_in error.
        ins[3].shape[2] = 64;
        ins[3].strides = .{ 32 * 64, 64, 1, 0, 0, 0, 0, 0 };
        ins[5].shape[2] = 64;
        ins[5].strides = .{ 32 * 64 * 128, 64 * 128, 128, 1, 0, 0, 0, 0 };
        try std.testing.expectEqual(@as(c_int, -1), invokeGdnRecur(&ctx, null));
        try std.testing.expect(std.mem.indexOf(u8, std.mem.span(qs_turbonax_last_error()), "state_in shape") != null);

        // Fix state_in shape -> validation passes and reaches explicit not-yet-wired error.
        ins[5].shape[2] = 128;
        ins[5].strides = .{ 32 * 128 * 128, 128 * 128, 128, 1, 0, 0, 0, 0 };
        try std.testing.expectEqual(@as(c_int, -1), invokeGdnRecur(&ctx, null));
        try std.testing.expect(std.mem.indexOf(u8, std.mem.span(qs_turbonax_last_error()), "not yet wired") != null);
    }

    // 4. Integer overflow in tensor byte size must return -1 cleanly without panic.
    {
        const huge: i32 = 1 << 20;
        const huge_strides = [MAX_DIMS]i64{
            @as(i64, 1) << 60,
            @as(i64, 1) << 40,
            @as(i64, 1) << 20,
            1,
            0,
            0,
            0,
            0,
        };
        const ins = [_]QsTensorView{
            .{ .mtl_buf = dummy_gpu, .shape = .{ huge, huge, huge, huge, 0, 0, 0, 0 }, .strides = huge_strides, .ndim = 4, .dtype = QS_DTYPE_FLOAT32 },
            .{ .mtl_buf = dummy_gpu, .shape = .{ huge, huge, huge, huge, 0, 0, 0, 0 }, .strides = huge_strides, .ndim = 4, .dtype = QS_DTYPE_FLOAT32 },
            .{ .mtl_buf = dummy_gpu, .shape = .{ huge, huge, huge, huge, 0, 0, 0, 0 }, .strides = huge_strides, .ndim = 4, .dtype = QS_DTYPE_FLOAT32 },
            .{ .mtl_buf = dummy_gpu, .shape = .{ huge, huge, huge, huge, 0, 0, 0, 0 }, .strides = huge_strides, .ndim = 4, .dtype = QS_DTYPE_FLOAT32 },
        };
        var outs = [_]QsTensorView{
            .{ .mtl_buf = dummy_gpu, .shape = .{ huge, huge, huge, huge, 0, 0, 0, 0 }, .strides = huge_strides, .ndim = 4, .dtype = QS_DTYPE_FLOAT32 },
            .{ .mtl_buf = dummy_gpu, .shape = .{ huge, huge, huge, huge, 0, 0, 0, 0 }, .strides = huge_strides, .ndim = 4, .dtype = QS_DTYPE_FLOAT32 },
        };
        var ctx: QsOpContext = .{
            .abi_version = QS_PLUGIN_ABI_VERSION,
            .backend_kind = QS_BACKEND_METAL,
            .inputs = &ins,
            .num_inputs = 4,
            .outputs = &outs,
            .num_outputs = 2,
        };
        try std.testing.expectEqual(@as(c_int, -1), invokeGdnRecur(&ctx, null));
        try std.testing.expect(std.mem.indexOf(u8, std.mem.span(qs_turbonax_last_error()), "overflow") != null);
    }
}

test "quicksilver_plugin: qs_plugin_init rolls back on partial failure and leaves out_info untouched" {
    const FailingReg = struct {
        fail_on_call: usize,
        reg_calls: usize = 0,
        active_count: usize = 0,
        unreg_count: usize = 0,
        unreg_names: [4][*:0]const u8 = undefined,

        fn regOp(raw: ?*anyopaque, desc_ptr: ?*const QsOpDesc) callconv(.c) c_int {
            const self: *@This() = @ptrCast(@alignCast(raw orelse return -1));
            _ = desc_ptr orelse return -1;
            const call_idx = self.reg_calls;
            self.reg_calls += 1;
            if (call_idx == self.fail_on_call) return -1;
            self.active_count += 1;
            return 0;
        }
        fn unregOp(raw: ?*anyopaque, name_ptr: ?[*:0]const u8) callconv(.c) c_int {
            const self: *@This() = @ptrCast(@alignCast(raw orelse return -1));
            const nm = name_ptr orelse return -1;
            self.unreg_names[self.unreg_count] = nm;
            self.unreg_count += 1;
            if (self.active_count > 0) self.active_count -= 1;
            return 0;
        }
        fn hasOp(_: ?*anyopaque, _: ?[*:0]const u8) callconv(.c) bool {
            return false;
        }
        fn invOp(_: ?*anyopaque, _: ?[*:0]const u8, _: ?*QsOpContext) callconv(.c) c_int {
            return -1;
        }
    };

    var mock: FailingReg = .{ .fail_on_call = 2 };
    const host_api: QsHostApi = .{
        .abi_version = QS_PLUGIN_ABI_VERSION,
        .registry = @ptrCast(&mock),
        .register_op = &FailingReg.regOp,
        .unregister_op = &FailingReg.unregOp,
        .has_op = &FailingReg.hasOp,
        .invoke_op = &FailingReg.invOp,
    };
    var info: QsPluginInfo = .{
        .abi_version = 777,
        .supported_backends_mask = 0,
        .name = null,
        .version = null,
        .vendor = null,
    };
    try std.testing.expectEqual(@as(c_int, -1), qs_plugin_init(&host_api, &info));
    try std.testing.expectEqual(@as(usize, 0), mock.active_count);
    try std.testing.expectEqual(@as(usize, 2), mock.unreg_count);
    try std.testing.expectEqualStrings("turbonax.hint4l_gemm", std.mem.span(mock.unreg_names[0]));
    try std.testing.expectEqualStrings("turbonax.hint8_gemm", std.mem.span(mock.unreg_names[1]));
    try std.testing.expectEqual(@as(u32, 777), info.abi_version);
    try std.testing.expectEqual(@as(?[*:0]const u8, null), info.name);
    try std.testing.expect(std.mem.span(qs_turbonax_last_error()).len > 0);
}

test "quicksilver_plugin: per-endpoint metal and cpu init/shutdown symbols and RDNA4 constants" {
    try std.testing.expectEqual(@as(i32, 3), QS_BACKEND_RDNA4_HSA);
    try std.testing.expectEqual(@as(u32, 1 << 3), QS_BACKEND_MASK_RDNA4);
    try std.testing.expectEqual(@as(u32, 0x0F), QS_BACKEND_MASK_ALL);

    const MockReg = struct {
        count: usize = 0,
        descs: [8]QsOpDesc = undefined,

        fn regOp(raw: ?*anyopaque, d: ?*const QsOpDesc) callconv(.c) c_int {
            const self: *@This() = @ptrCast(@alignCast(raw orelse return -1));
            const desc = d orelse return -1;
            if (self.count >= self.descs.len) return -1;
            self.descs[self.count] = desc.*;
            self.count += 1;
            return 0;
        }
        fn unregOp(_: ?*anyopaque, _: ?[*:0]const u8) callconv(.c) c_int {
            return 0;
        }
        fn hasOp(_: ?*anyopaque, _: ?[*:0]const u8) callconv(.c) bool {
            return false;
        }
        fn invOp(_: ?*anyopaque, _: ?[*:0]const u8, _: ?*QsOpContext) callconv(.c) c_int {
            return -1;
        }
    };

    // Metal endpoint registers all 3 Metal ops and advertises QS_BACKEND_MASK_METAL.
    var metal_mock: MockReg = .{};
    const metal_host: QsHostApi = .{
        .abi_version = QS_PLUGIN_ABI_VERSION,
        .registry = @ptrCast(&metal_mock),
        .register_op = &MockReg.regOp,
        .unregister_op = &MockReg.unregOp,
        .has_op = &MockReg.hasOp,
        .invoke_op = &MockReg.invOp,
    };
    var metal_info: QsPluginInfo = .{};
    try std.testing.expectEqual(@as(c_int, 0), qs_plugin_init_metal(&metal_host, &metal_info));
    try std.testing.expectEqual(QS_BACKEND_MASK_METAL, metal_info.supported_backends_mask);
    try std.testing.expectEqualStrings("turbonax", std.mem.span(metal_info.name.?));
    try std.testing.expectEqual(@as(usize, 3), metal_mock.count);
    for (0..metal_mock.count) |idx| {
        try std.testing.expectEqual(QS_BACKEND_MASK_METAL, metal_mock.descs[idx].backends_mask);
    }
    qs_plugin_shutdown_metal();

    // CPU endpoint registers the deterministic host CPU reference op and runs on any backend_kind.
    var cpu_mock: MockReg = .{};
    const cpu_host: QsHostApi = .{
        .abi_version = QS_PLUGIN_ABI_VERSION,
        .registry = @ptrCast(&cpu_mock),
        .register_op = &MockReg.regOp,
        .unregister_op = &MockReg.unregOp,
        .has_op = &MockReg.hasOp,
        .invoke_op = &MockReg.invOp,
    };
    var cpu_info: QsPluginInfo = .{};
    try std.testing.expectEqual(@as(c_int, 0), qs_plugin_init_cpu(&cpu_host, &cpu_info));
    try std.testing.expectEqual(QS_BACKEND_MASK_ALL, cpu_info.supported_backends_mask);
    try std.testing.expectEqualStrings("turbonax", std.mem.span(cpu_info.name.?));
    try std.testing.expectEqual(@as(usize, 1), cpu_mock.count);
    try std.testing.expectEqualStrings("turbonax.hint8_gemm", std.mem.span(cpu_mock.descs[0].name.?));
    try std.testing.expectEqual(QS_BACKEND_MASK_ALL, cpu_mock.descs[0].backends_mask);

    var x_buf: [256]f32 = @splat(1.0);
    var w_buf: [2 * 256]i8 = @splat(0);
    for (0..256) |idx| {
        w_buf[idx] = 2;
        w_buf[256 + idx] = -3;
    }
    var s_buf: [2]f32 = .{ 0.5, 0.25 };
    var y_buf: [2]f32 = @splat(0.0);
    const ins = [_]QsTensorView{
        .{ .host_ptr = @ptrCast(&x_buf), .shape = .{ 1, 256, 0, 0, 0, 0, 0, 0 }, .strides = .{ 256, 1, 0, 0, 0, 0, 0, 0 }, .ndim = 2, .dtype = QS_DTYPE_FLOAT32 },
        .{ .host_ptr = @ptrCast(&w_buf), .shape = .{ 2, 256, 0, 0, 0, 0, 0, 0 }, .strides = .{ 256, 1, 0, 0, 0, 0, 0, 0 }, .ndim = 2, .dtype = QS_DTYPE_INT8 },
        .{ .host_ptr = @ptrCast(&s_buf), .shape = .{ 1, 2, 0, 0, 0, 0, 0, 0 }, .strides = .{ 2, 1, 0, 0, 0, 0, 0, 0 }, .ndim = 2, .dtype = QS_DTYPE_FLOAT32 },
    };
    var outs = [_]QsTensorView{
        .{ .host_ptr = @ptrCast(&y_buf), .shape = .{ 1, 2, 0, 0, 0, 0, 0, 0 }, .strides = .{ 2, 1, 0, 0, 0, 0, 0, 0 }, .ndim = 2, .dtype = QS_DTYPE_FLOAT32 },
    };
    var ctx: QsOpContext = .{
        .abi_version = QS_PLUGIN_ABI_VERSION,
        .backend_kind = QS_BACKEND_RDNA4_HSA,
        .inputs = &ins,
        .num_inputs = 3,
        .outputs = &outs,
        .num_outputs = 1,
    };
    try std.testing.expectEqual(@as(c_int, 0), cpu_mock.descs[0].invoke.?(&ctx, cpu_mock.descs[0].userdata));
    try std.testing.expectApproxEqAbs(@as(f32, 256.0), y_buf[0], 1e-4);
    try std.testing.expectApproxEqAbs(@as(f32, -192.0), y_buf[1], 1e-4);
    qs_plugin_shutdown_cpu();
}
