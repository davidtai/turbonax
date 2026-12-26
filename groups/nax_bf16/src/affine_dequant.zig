// SPDX-License-Identifier: Apache-2.0
//! Fail-closed Quicksilver Metal 4.0 OpContract dispatcher for flat vectorized MLX affine
//! quantized weight dequantization (`groups/nax_bf16/`).
//!
//! Dequantizes row-contiguous Q4/Q6/Q8 weights `w_q[N, K * BITS / 32]` (`uint32`) + BF16
//! `w_scales[N, K/G]` + `w_biases[N, K/G]` (`G in {32, 64, 128}`) into transient BF16 `out[N, K]`
//! using vectorized coalesced loads and 128-bit `uint4` stores (16 elements/thread) with Apple
//! MLX's exact `bfloat` `scale * d + bias` arithmetic (0-ULP bit-exact with `affine_dequantize`).

const std = @import("std");
const qs = @import("quicksilver");
const fusion = @import("quickgroup_fusion");
const gen = @import("turbonax_fusion_generated");
const graphs = @import("graphs.zig");

const op_contract = qs.op_contract;
const Tensor = qs.Tensor;

pub const AffineFormat = graphs.AffineFormat;

pub const Route = enum { metal };

pub const Error = error{
    UnsupportedFormat,
    UnsupportedDtype,
    InvalidShape,
    BufferTooSmall,
    UnalignedBuffer,
    AliasedOutput,
    InvalidKernelId,
    UnsupportedSimdWidth,
    ThreadgroupTooLarge,
} || op_contract.Error || qs.Error;

pub const DequantPlan = struct {
    format: AffineFormat,
    n: u32,
    k: u32,
    total_packs16: u32,
    bundle: qs.KernelBundle,
    grid: [3]u32,
    tg: [3]u32,
};

fn ceilDiv(a: u32, b: u32) u32 {
    return (a + b - 1) / b;
}

fn bundleFor(comptime id: []const u8) qs.KernelBundle {
    return .{
        .fn_name_z = @field(gen, id ++ "_metal_fn"),
        .msl_source = @field(gen, id ++ "_metal_msl"),
        .math_mode = @field(gen, id ++ "_metal_math_mode"),
    };
}

pub const dequant_q4_g32_bundle = bundleFor("nax_bf16_affine_dequant_q4_g32_bf16");
pub const dequant_q4_g64_bundle = bundleFor("nax_bf16_affine_dequant_q4_g64_bf16");
pub const dequant_q4_g128_bundle = bundleFor("nax_bf16_affine_dequant_q4_g128_bf16");
pub const dequant_q6_g32_bundle = bundleFor("nax_bf16_affine_dequant_q6_g32_bf16");
pub const dequant_q6_g64_bundle = bundleFor("nax_bf16_affine_dequant_q6_g64_bf16");
pub const dequant_q6_g128_bundle = bundleFor("nax_bf16_affine_dequant_q6_g128_bf16");
pub const dequant_q8_g32_bundle = bundleFor("nax_bf16_affine_dequant_q8_g32_bf16");
pub const dequant_q8_g64_bundle = bundleFor("nax_bf16_affine_dequant_q8_g64_bf16");
pub const dequant_q8_g128_bundle = bundleFor("nax_bf16_affine_dequant_q8_g128_bf16");

pub fn bundleForFormat(fmt: AffineFormat) Error!qs.KernelBundle {
    if (fmt.bits == 4 and fmt.group_size == 32) return dequant_q4_g32_bundle;
    if (fmt.bits == 4 and fmt.group_size == 64) return dequant_q4_g64_bundle;
    if (fmt.bits == 4 and fmt.group_size == 128) return dequant_q4_g128_bundle;
    if (fmt.bits == 6 and fmt.group_size == 32) return dequant_q6_g32_bundle;
    if (fmt.bits == 6 and fmt.group_size == 64) return dequant_q6_g64_bundle;
    if (fmt.bits == 6 and fmt.group_size == 128) return dequant_q6_g128_bundle;
    if (fmt.bits == 8 and fmt.group_size == 32) return dequant_q8_g32_bundle;
    if (fmt.bits == 8 and fmt.group_size == 64) return dequant_q8_g64_bundle;
    if (fmt.bits == 8 and fmt.group_size == 128) return dequant_q8_g128_bundle;
    return error.UnsupportedFormat;
}

pub fn allServedBundles() []const qs.KernelBundle {
    const S = struct {
        const list = [_]qs.KernelBundle{
            dequant_q4_g32_bundle,
            dequant_q4_g64_bundle,
            dequant_q4_g128_bundle,
            dequant_q6_g32_bundle,
            dequant_q6_g64_bundle,
            dequant_q6_g128_bundle,
            dequant_q8_g32_bundle,
            dequant_q8_g64_bundle,
            dequant_q8_g128_bundle,
        };
    };
    return &S.list;
}

const DequantArg = enum { w_q, w_scales, w_biases, out };

fn roArg(comptime dt: op_contract.DType) op_contract.ArgContract(Route) {
    return .{
        .role = .buffer_ro,
        .required = true,
        .rank = op_contract.Rank.exact(2),
        .dtypes = op_contract.DTypeSet.only(dt),
        .dtype_as = null,
        .layout = .init(.{ .metal = .row_contiguous }),
        .extent = .at_least,
        .in_place_with = null,
    };
}

fn woArg(comptime dt: op_contract.DType) op_contract.ArgContract(Route) {
    return .{
        .role = .buffer_wo,
        .required = true,
        .rank = op_contract.Rank.exact(2),
        .dtypes = op_contract.DTypeSet.only(dt),
        .dtype_as = null,
        .layout = .init(.{ .metal = .row_contiguous }),
        .extent = .at_least,
        .in_place_with = null,
    };
}

const DEQUANT_CONTRACT: op_contract.OpContract(DequantArg, Route, void, void) = .{
    .args = .init(.{
        .w_q = roArg(.uint32),
        .w_scales = roArg(.bfloat16),
        .w_biases = roArg(.bfloat16),
        .out = woArg(.bfloat16),
    }),
    .kernels = .init(.{ .metal = &.{
        gen.nax_bf16_affine_dequant_q4_g32_bf16_metal_fn,
        gen.nax_bf16_affine_dequant_q4_g64_bf16_metal_fn,
        gen.nax_bf16_affine_dequant_q4_g128_bf16_metal_fn,
        gen.nax_bf16_affine_dequant_q6_g32_bf16_metal_fn,
        gen.nax_bf16_affine_dequant_q6_g64_bf16_metal_fn,
        gen.nax_bf16_affine_dequant_q6_g128_bf16_metal_fn,
        gen.nax_bf16_affine_dequant_q8_g32_bf16_metal_fn,
        gen.nax_bf16_affine_dequant_q8_g64_bf16_metal_fn,
        gen.nax_bf16_affine_dequant_q8_g128_bf16_metal_fn,
    } }),
    .dims = struct {
        fn run(facts: *const op_contract.Facts(DequantArg), _: void) op_contract.Error!op_contract.Need(DequantArg, void) {
            var elems: std.EnumArray(DequantArg, u64) = std.EnumArray(DequantArg, u64).initFill(0);
            inline for (std.enums.values(DequantArg)) |tag| {
                const af = facts.get(tag) orelse return error.InvalidShape;
                var n: u64 = 1;
                for (0..af.ndim) |di| n = try op_contract.checkedMulU64(n, try op_contract.checkedPosDimU32(af.shape[di]));
                elems.set(tag, n);
            }
            return .{ .dims = {}, .elems = elems };
        }
    }.run,
};

fn checkNoAlias(out_t: Tensor, out_bytes: usize, inputs: []const Tensor) Error!void {
    const o_lo = out_t.byteOffset();
    const o_hi = o_lo + out_bytes;
    for (inputs) |inp| {
        if (inp.mtlBuf() == out_t.mtlBuf()) {
            const i_lo = inp.byteOffset();
            const i_hi = i_lo + inp.nbytes();
            if (o_lo < i_hi and i_lo < o_hi) return error.AliasedOutput;
        }
    }
}

pub fn validateOperands(
    fmt: AffineFormat,
    w_q: Tensor,
    w_scales: Tensor,
    w_biases: Tensor,
    out: Tensor,
) Error!DequantPlan {
    const bundle = try bundleForFormat(fmt);
    if (w_q.dtype != .uint32 or w_scales.dtype != .bfloat16 or w_biases.dtype != .bfloat16 or out.dtype != .bfloat16) {
        return error.UnsupportedDtype;
    }
    if (w_q.ndim != 2 or w_scales.ndim != 2 or w_biases.ndim != 2 or out.ndim != 2) {
        return error.InvalidShape;
    }
    if (out.shape[0] <= 0 or out.shape[1] <= 0) return error.InvalidShape;

    const n: u32 = @intCast(out.shape[0]);
    const k: u32 = @intCast(out.shape[1]);
    if ((k % fmt.group_size) != 0) return error.InvalidShape;

    if (w_q.shape[0] != out.shape[0] or w_q.shape[1] != @as(i32, @intCast(fmt.packedWordsPerRow(k)))) return error.InvalidShape;
    if (w_scales.shape[0] != out.shape[0] or w_scales.shape[1] != @as(i32, @intCast(fmt.groupsPerRow(k)))) return error.InvalidShape;
    if (w_biases.shape[0] != out.shape[0] or w_biases.shape[1] != @as(i32, @intCast(fmt.groupsPerRow(k)))) return error.InvalidShape;

    if ((w_q.byteOffset() % 16) != 0 or (w_scales.byteOffset() % 2) != 0 or (w_biases.byteOffset() % 2) != 0 or (out.byteOffset() % 16) != 0) {
        return error.UnalignedBuffer;
    }

    const total_elems_u64 = @as(u64, n) * @as(u64, k);
    const total_packs_u64 = total_elems_u64 / 16;
    if (total_packs_u64 == 0 or total_packs_u64 > std.math.maxInt(u32)) return error.InvalidShape;
    const total_packs16: u32 = @intCast(total_packs_u64);

    const w_bytes = @as(usize, n) * @as(usize, fmt.packedWordsPerRow(k)) * 4;
    const g_bytes = @as(usize, n) * @as(usize, fmt.groupsPerRow(k)) * 2;
    const out_bytes = @as(usize, n) * @as(usize, k) * 2;
    if (w_q.nbytes() < w_bytes or w_scales.nbytes() < g_bytes or w_biases.nbytes() < g_bytes or out.nbytes() < out_bytes) {
        return error.BufferTooSmall;
    }

    try checkNoAlias(out, out_bytes, &.{ w_q, w_scales, w_biases });

    return .{
        .format = fmt,
        .n = n,
        .k = k,
        .total_packs16 = total_packs16,
        .bundle = bundle,
        .grid = .{ ceilDiv(total_packs16, graphs.DEQUANT_TG_THREADS), 1, 1 },
        .tg = .{ graphs.DEQUANT_TG_THREADS, 1, 1 },
    };
}

fn dispatchWithPso(
    enc: *qs.Encoder,
    plan: DequantPlan,
    pso: qs.Pipeline,
    w_q: Tensor,
    w_scales: Tensor,
    w_biases: Tensor,
    out: Tensor,
) Error!void {
    if (pso.kernel_id != op_contract.kernelId(plan.bundle.fn_name_z)) return error.InvalidKernelId;
    if (pso.simd_width != 32) return error.UnsupportedSimdWidth;
    if (pso.max_tg_threads < graphs.DEQUANT_TG_THREADS) return error.ThreadgroupTooLarge;

    const facts: op_contract.Facts(DequantArg) = .init(.{
        .w_q = w_q.facts(),
        .w_scales = w_scales.facts(),
        .w_biases = w_biases.facts(),
        .out = out.facts(),
    });
    const v = try op_contract.validate(&DEQUANT_CONTRACT, .metal, &facts, {});
    try enc.bindPipeline(v.ticket(), pso);
    try enc.setTensorReadOnly(w_q, 0);
    try enc.setTensorReadOnly(w_scales, 1);
    try enc.setTensorReadOnly(w_biases, 2);
    try enc.setTensor(out, 3);
    const p: graphs.AffineDequantParams = .{
        .total_packs16 = plan.total_packs16,
    };
    try enc.setValue(graphs.AffineDequantParams, &p, 4);
    try enc.launchThreadgroups(v.ticket(), plan.grid, plan.tg);
}

/// Encode vectorized Q8 affine dequantization into an existing compute encoder.
pub fn encodeAffineDequant(
    dev: *const qs.Device,
    pipelines: *qs.PipelineCache,
    enc: *qs.Encoder,
    fmt: AffineFormat,
    w_q: Tensor,
    w_scales: Tensor,
    w_biases: Tensor,
    out: Tensor,
) Error!DequantPlan {
    const plan = try validateOperands(fmt, w_q, w_scales, w_biases, out);
    const pso = try pipelines.getOrCompileBundle(dev.*, plan.bundle);
    try dispatchWithPso(enc, plan, pso, w_q, w_scales, w_biases, out);
    return plan;
}

/// Encode with caller-supplied pipeline.
pub fn encodeAffineDequantWithPso(
    enc: *qs.Encoder,
    pso: qs.Pipeline,
    fmt: AffineFormat,
    w_q: Tensor,
    w_scales: Tensor,
    w_biases: Tensor,
    out: Tensor,
) Error!DequantPlan {
    const plan = try validateOperands(fmt, w_q, w_scales, w_biases, out);
    try dispatchWithPso(enc, plan, pso, w_q, w_scales, w_biases, out);
    return plan;
}

// ── Comptime ABI Verification ──

comptime {
    @setEvalBranchQuota(400_000);
    for ([_]fusion.tree.Graph{
        graphs.graph_dequant_q4_g32_bf16,
        graphs.graph_dequant_q4_g64_bf16,
        graphs.graph_dequant_q4_g128_bf16,
        graphs.graph_dequant_q6_g32_bf16,
        graphs.graph_dequant_q6_g64_bf16,
        graphs.graph_dequant_q6_g128_bf16,
        graphs.graph_dequant_q8_g32_bf16,
        graphs.graph_dequant_q8_g64_bf16,
        graphs.graph_dequant_q8_g128_bf16,
    }) |g| {
        const abi = fusion.params.deriveRootAbiLayout(g.single, .metal);
        if (abi.buffers.len != 4 or abi.params_buffer_index != 4) @compileError("AffineDequant buffer layout mismatch");
        if (!std.mem.eql(u8, abi.buffers[0].name, "w_q")) @compileError("AffineDequant slot 0 must be w_q");
        if (!std.mem.eql(u8, abi.buffers[1].name, "w_scales")) @compileError("AffineDequant slot 1 must be w_scales");
        if (!std.mem.eql(u8, abi.buffers[2].name, "w_biases")) @compileError("AffineDequant slot 2 must be w_biases");
        if (!std.mem.eql(u8, abi.buffers[3].name, "out")) @compileError("AffineDequant slot 3 must be out");
        if (abi.params_size != @sizeOf(graphs.AffineDequantParams)) @compileError("AffineDequantParams size mismatch");
        if (!std.mem.eql(u8, abi.param_fields[0].name, "total_packs16")) @compileError("AffineDequantParams field mismatch");
    }
}

// ── Host Contract Unit Tests ──

fn dummyTensor2d(buf_id: usize, byte_offset: usize, r: i32, c_dim: i32, dt: qs.DType) Tensor {
    const shape = [_]i32{ r, c_dim };
    return Tensor.initContiguous(@ptrFromInt(buf_id * 0x10000), byte_offset, null, &shape, dt) catch unreachable;
}

test "host: affine_dequant valid plans and fail-closed refusals" {
    const q8_g64: AffineFormat = .{ .bits = 8, .group_size = 64 };
    const q8_g128: AffineFormat = .{ .bits = 8, .group_size = 128 };

    const w_q = dummyTensor2d(1, 0, 8192, 512, .uint32);
    const w_s64 = dummyTensor2d(2, 0, 8192, 32, .bfloat16);
    const w_b64 = dummyTensor2d(3, 0, 8192, 32, .bfloat16);
    const out = dummyTensor2d(4, 0, 8192, 2048, .bfloat16);

    const plan64 = try validateOperands(q8_g64, w_q, w_s64, w_b64, out);
    try std.testing.expectEqual(@as(u32, 1048576), plan64.total_packs16);
    try std.testing.expectEqual(@as(u32, 4096), plan64.grid[0]);
    try std.testing.expectEqual(@as(u32, 256), plan64.tg[0]);

    const w_s128 = dummyTensor2d(5, 0, 512, 16, .bfloat16);
    const w_b128 = dummyTensor2d(6, 0, 512, 16, .bfloat16);
    const w_q128 = dummyTensor2d(7, 0, 512, 512, .uint32);
    const out128 = dummyTensor2d(8, 0, 512, 2048, .bfloat16);
    const plan128 = try validateOperands(q8_g128, w_q128, w_s128, w_b128, out128);
    try std.testing.expectEqual(@as(u32, 65536), plan128.total_packs16);
    try std.testing.expectEqual(@as(u32, 256), plan128.grid[0]);

    // Verify all 9 supported (bits in {4, 6, 8}) x (group_size in {32, 64, 128}) formats
    for (graphs.SUPPORTED_BITS) |bits| {
        for (graphs.SUPPORTED_GROUP_SIZES) |gs| {
            const fmt: AffineFormat = .{ .bits = bits, .group_size = gs };
            const wq = dummyTensor2d(10, 0, 256, @intCast(fmt.packedWordsPerRow(2048)), .uint32);
            const ws = dummyTensor2d(11, 0, 256, @intCast(fmt.groupsPerRow(2048)), .bfloat16);
            const wb = dummyTensor2d(12, 0, 256, @intCast(fmt.groupsPerRow(2048)), .bfloat16);
            const y_out = dummyTensor2d(13, 0, 256, 2048, .bfloat16);
            const p = try validateOperands(fmt, wq, ws, wb, y_out);
            try std.testing.expectEqual(@as(u32, (256 * 2048) / 16), p.total_packs16);
        }
    }

    // Refusals: unsupported format, bad dtype, shape mismatch, unaligned 16B, alias
    try std.testing.expectError(error.UnsupportedFormat, validateOperands(.{ .bits = 3, .group_size = 64 }, w_q, w_s64, w_b64, out));
    try std.testing.expectError(error.UnsupportedFormat, validateOperands(.{ .bits = 8, .group_size = 16 }, w_q, w_s64, w_b64, out));
    const bad_out = dummyTensor2d(4, 0, 8192, 2048, .float16);
    try std.testing.expectError(error.UnsupportedDtype, validateOperands(q8_g64, w_q, w_s64, w_b64, bad_out));
    const bad_shape = dummyTensor2d(4, 0, 4096, 2048, .bfloat16);
    try std.testing.expectError(error.InvalidShape, validateOperands(q8_g64, w_q, w_s64, w_b64, bad_shape));
    const unal_out = dummyTensor2d(4, 8, 8192, 2048, .bfloat16);
    try std.testing.expectError(error.UnalignedBuffer, validateOperands(q8_g64, w_q, w_s64, w_b64, unal_out));
    const alias_out = dummyTensor2d(1, 0, 8192, 2048, .bfloat16);
    try std.testing.expectError(error.AliasedOutput, validateOperands(q8_g64, w_q, w_s64, w_b64, alias_out));
}
