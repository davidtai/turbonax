// SPDX-License-Identifier: Apache-2.0
//! Fail-closed Quicksilver Metal 4.0 OpContract dispatcher for row-selective MLX affine
//! quantized BF16 embedding gather (`groups/nax_bf16/`).
//!
//! Reads ONLY the `M` requested rows `tokens[0..M-1]` from `[V, K]` quantized tables
//! (`w_q`, `w_scales`, `w_biases`) and dequantizes directly into `out[M, K]` BF16,
//! matching Apple MLX `affine_dequantize` + row gather 0-ULP bit-for-bit.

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

pub const EmbedGatherPlan = struct {
    format: AffineFormat,
    m: u32,
    vocab: u32,
    k: u32,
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

pub const embed_q8_g64_bundle = bundleFor("nax_bf16_embed_gather_q8_g64_bf16");
pub const embed_q8_g128_bundle = bundleFor("nax_bf16_embed_gather_q8_g128_bf16");
pub const embed_q6_g64_bundle = bundleFor("nax_bf16_embed_gather_q6_g64_bf16");
pub const embed_q4_g32_bundle = bundleFor("nax_bf16_embed_gather_q4_g32_bf16");

pub fn bundleForFormat(fmt: AffineFormat) Error!qs.KernelBundle {
    if (!fmt.isSupportedParameter()) return error.UnsupportedFormat;
    if (fmt.bits == 8 and fmt.group_size == 64) return embed_q8_g64_bundle;
    if (fmt.bits == 8 and fmt.group_size == 128) return embed_q8_g128_bundle;
    if (fmt.bits == 6 and fmt.group_size == 64) return embed_q6_g64_bundle;
    if (fmt.bits == 4 and fmt.group_size == 32) return embed_q4_g32_bundle;
    return error.UnsupportedFormat;
}

pub fn allServedBundles() []const qs.KernelBundle {
    const S = struct {
        const list = [_]qs.KernelBundle{
            embed_q8_g64_bundle,
            embed_q8_g128_bundle,
            embed_q6_g64_bundle,
            embed_q4_g32_bundle,
        };
    };
    return &S.list;
}

const EmbedArg = enum { tokens, w_q, w_scales, w_biases, out };

fn roArg(comptime dts: op_contract.DTypeSet) op_contract.ArgContract(Route) {
    return .{
        .role = .buffer_ro,
        .required = true,
        .rank = op_contract.Rank.range(1, 4),
        .dtypes = dts,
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
        .rank = op_contract.Rank.range(1, 4),
        .dtypes = op_contract.DTypeSet.only(dt),
        .dtype_as = null,
        .layout = .init(.{ .metal = .row_contiguous }),
        .extent = .at_least,
        .in_place_with = null,
    };
}

const EMBED_CONTRACT: op_contract.OpContract(EmbedArg, Route, void, void) = .{
    .args = .init(.{
        .tokens = roArg(op_contract.DTypeSet.fromSlice(&.{ .uint32, .int32 })),
        .w_q = roArg(op_contract.DTypeSet.only(.uint32)),
        .w_scales = roArg(op_contract.DTypeSet.only(.bfloat16)),
        .w_biases = roArg(op_contract.DTypeSet.only(.bfloat16)),
        .out = woArg(.bfloat16),
    }),
    .kernels = .init(.{ .metal = &.{
        gen.nax_bf16_embed_gather_q8_g64_bf16_metal_fn,
        gen.nax_bf16_embed_gather_q8_g128_bf16_metal_fn,
        gen.nax_bf16_embed_gather_q6_g64_bf16_metal_fn,
        gen.nax_bf16_embed_gather_q4_g32_bf16_metal_fn,
    } }),
    .dims = struct {
        fn run(facts: *const op_contract.Facts(EmbedArg), _: void) op_contract.Error!op_contract.Need(EmbedArg, void) {
            var elems: std.EnumArray(EmbedArg, u64) = std.EnumArray(EmbedArg, u64).initFill(0);
            inline for (std.enums.values(EmbedArg)) |tag| {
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

fn validateOperands(
    fmt: AffineFormat,
    tokens: Tensor,
    w_q: Tensor,
    w_scales: Tensor,
    w_biases: Tensor,
    out: Tensor,
) Error!EmbedGatherPlan {
    const bundle = try bundleForFormat(fmt);
    if (tokens.dtype != .uint32 and tokens.dtype != .int32) return error.UnsupportedDtype;
    if (w_q.dtype != .uint32 or w_scales.dtype != .bfloat16 or w_biases.dtype != .bfloat16 or out.dtype != .bfloat16) {
        return error.UnsupportedDtype;
    }
    if (tokens.ndim != 1 or w_q.ndim != 2 or w_scales.ndim != 2 or w_biases.ndim != 2 or out.ndim != 2) {
        return error.InvalidShape;
    }
    if (tokens.shape[0] <= 0 or w_q.shape[0] <= 0 or out.shape[1] <= 0) return error.InvalidShape;

    const m: u32 = @intCast(tokens.shape[0]);
    const vocab: u32 = @intCast(w_q.shape[0]);
    const k: u32 = @intCast(out.shape[1]);
    if ((k % fmt.group_size) != 0) return error.InvalidShape;
    if ((k * fmt.bits) % 32 != 0) return error.InvalidShape;
    if ((k % fmt.packFactor32()) != 0) return error.InvalidShape;

    if (out.shape[0] != tokens.shape[0]) return error.InvalidShape;
    if (w_q.shape[1] != @as(i32, @intCast(fmt.packedWordsPerRow(k)))) return error.InvalidShape;
    if (w_scales.shape[0] != w_q.shape[0] or w_scales.shape[1] != @as(i32, @intCast(fmt.groupsPerRow(k)))) return error.InvalidShape;
    if (w_biases.shape[0] != w_q.shape[0] or w_biases.shape[1] != @as(i32, @intCast(fmt.groupsPerRow(k)))) return error.InvalidShape;

    if ((tokens.byteOffset() % 4) != 0 or (w_q.byteOffset() % 4) != 0 or (w_scales.byteOffset() % 2) != 0 or (w_biases.byteOffset() % 2) != 0 or (out.byteOffset() % 2) != 0) {
        return error.UnalignedBuffer;
    }

    const tok_bytes = @as(usize, m) * 4;
    const w_bytes = @as(usize, vocab) * @as(usize, fmt.packedWordsPerRow(k)) * 4;
    const g_bytes = @as(usize, vocab) * @as(usize, fmt.groupsPerRow(k)) * 2;
    const out_bytes = @as(usize, m) * @as(usize, k) * 2;
    if (tokens.nbytes() < tok_bytes or w_q.nbytes() < w_bytes or w_scales.nbytes() < g_bytes or w_biases.nbytes() < g_bytes or out.nbytes() < out_bytes) {
        return error.BufferTooSmall;
    }

    try checkNoAlias(out, out_bytes, &.{ tokens, w_q, w_scales, w_biases });

    const packs_per_row = k / fmt.packFactor32();
    return .{
        .format = fmt,
        .m = m,
        .vocab = vocab,
        .k = k,
        .bundle = bundle,
        .grid = .{ ceilDiv(packs_per_row, graphs.EMBED_TG_THREADS), m, 1 },
        .tg = .{ graphs.EMBED_TG_THREADS, 1, 1 },
    };
}

fn dispatchWithPso(
    enc: *qs.Encoder,
    plan: EmbedGatherPlan,
    pso: qs.Pipeline,
    tokens: Tensor,
    w_q: Tensor,
    w_scales: Tensor,
    w_biases: Tensor,
    out: Tensor,
) Error!void {
    if (pso.kernel_id != op_contract.kernelId(plan.bundle.fn_name_z)) return error.InvalidKernelId;
    if (pso.simd_width != 32) return error.UnsupportedSimdWidth;
    if (pso.max_tg_threads < graphs.EMBED_TG_THREADS) return error.ThreadgroupTooLarge;

    const facts: op_contract.Facts(EmbedArg) = .init(.{
        .tokens = tokens.facts(),
        .w_q = w_q.facts(),
        .w_scales = w_scales.facts(),
        .w_biases = w_biases.facts(),
        .out = out.facts(),
    });
    const v = try op_contract.validate(&EMBED_CONTRACT, .metal, &facts, {});
    try enc.bindPipeline(v.ticket(), pso);
    try enc.setTensorReadOnly(tokens, 0);
    try enc.setTensorReadOnly(w_q, 1);
    try enc.setTensorReadOnly(w_scales, 2);
    try enc.setTensorReadOnly(w_biases, 3);
    try enc.setTensor(out, 4);
    const p: graphs.EmbedGatherParams = .{
        .m_dim = plan.m,
        .vocab_dim = plan.vocab,
        .k_dim = plan.k,
    };
    try enc.setValue(graphs.EmbedGatherParams, &p, 5);
    try enc.launchThreadgroups(v.ticket(), plan.grid, plan.tg);
}

/// Encode row-selective affine embedding gather into an existing compute encoder.
pub fn encodeAffineEmbedGather(
    dev: *const qs.Device,
    pipelines: *qs.PipelineCache,
    enc: *qs.Encoder,
    fmt: AffineFormat,
    tokens: Tensor,
    w_q: Tensor,
    w_scales: Tensor,
    w_biases: Tensor,
    out: Tensor,
) Error!EmbedGatherPlan {
    const plan = try validateOperands(fmt, tokens, w_q, w_scales, w_biases, out);
    const pso = try pipelines.getOrCompileBundle(dev.*, plan.bundle);
    try dispatchWithPso(enc, plan, pso, tokens, w_q, w_scales, w_biases, out);
    return plan;
}

/// Encode with caller-supplied pipeline (for fresh-pipeline A/B/B/A retries and compiled GPU mutants).
pub fn encodeAffineEmbedGatherWithPso(
    enc: *qs.Encoder,
    pso: qs.Pipeline,
    fmt: AffineFormat,
    tokens: Tensor,
    w_q: Tensor,
    w_scales: Tensor,
    w_biases: Tensor,
    out: Tensor,
) Error!EmbedGatherPlan {
    const plan = try validateOperands(fmt, tokens, w_q, w_scales, w_biases, out);
    try dispatchWithPso(enc, plan, pso, tokens, w_q, w_scales, w_biases, out);
    return plan;
}

// ── Comptime ABI Verification ──

comptime {
    @setEvalBranchQuota(200_000);
    const abi = fusion.params.deriveRootAbiLayout(graphs.graph_embed_q8_g64_bf16.single, .metal);
    if (abi.buffers.len != 5 or abi.params_buffer_index != 5) @compileError("EmbedGather buffer layout mismatch");
    if (!std.mem.eql(u8, abi.buffers[0].name, "tokens")) @compileError("EmbedGather slot 0 must be tokens");
    if (!std.mem.eql(u8, abi.buffers[1].name, "w_q")) @compileError("EmbedGather slot 1 must be w_q");
    if (!std.mem.eql(u8, abi.buffers[2].name, "w_scales")) @compileError("EmbedGather slot 2 must be w_scales");
    if (!std.mem.eql(u8, abi.buffers[3].name, "w_biases")) @compileError("EmbedGather slot 3 must be w_biases");
    if (!std.mem.eql(u8, abi.buffers[4].name, "out")) @compileError("EmbedGather slot 4 must be out");
    if (abi.params_size != @sizeOf(graphs.EmbedGatherParams)) @compileError("EmbedGatherParams size mismatch");
    if (!std.mem.eql(u8, abi.param_fields[0].name, "m_dim") or
        !std.mem.eql(u8, abi.param_fields[1].name, "vocab_dim") or
        !std.mem.eql(u8, abi.param_fields[2].name, "k_dim"))
        @compileError("EmbedGatherParams scalar field order mismatch");
}

// ── Host Contract Unit Tests ──

fn dummyTensor1d(buf_id: usize, byte_offset: usize, len: i32, dt: qs.DType) Tensor {
    const shape = [_]i32{len};
    return Tensor.initContiguous(@ptrFromInt(buf_id * 0x10000), byte_offset, null, &shape, dt) catch unreachable;
}

fn dummyTensor2d(buf_id: usize, byte_offset: usize, r: i32, c_dim: i32, dt: qs.DType) Tensor {
    const shape = [_]i32{ r, c_dim };
    return Tensor.initContiguous(@ptrFromInt(buf_id * 0x10000), byte_offset, null, &shape, dt) catch unreachable;
}

test "host: embed_gather valid plans and fail-closed refusals" {
    const q8_g64: AffineFormat = .{ .bits = 8, .group_size = 64 };
    const q6_g64: AffineFormat = .{ .bits = 6, .group_size = 64 };

    // Valid Q8-G64 oQ4e embed_tokens shape: V=248320, K=2048, M=8
    const toks = dummyTensor1d(1, 0, 8, .uint32);
    const w_q = dummyTensor2d(2, 0, 248320, 512, .uint32);
    const w_s = dummyTensor2d(3, 0, 248320, 32, .bfloat16);
    const w_b = dummyTensor2d(4, 0, 248320, 32, .bfloat16);
    const out = dummyTensor2d(5, 0, 8, 2048, .bfloat16);

    const plan = try validateOperands(q8_g64, toks, w_q, w_s, w_b, out);
    try std.testing.expectEqual(@as(u32, 4), plan.grid[0]); // 512 uint32 packs / 128
    try std.testing.expectEqual(@as(u32, 8), plan.grid[1]);

    // Q6-G64 packs 4 values per thread -> 512 packs / 128 = 4 TGs along X
    const w_q6 = dummyTensor2d(6, 0, 248320, 384, .uint32);
    const plan6 = try validateOperands(q6_g64, toks, w_q6, w_s, w_b, out);
    try std.testing.expectEqual(@as(u32, 4), plan6.grid[0]);

    // Refusals: unsupported format, bad dtype, shape mismatch, unaligned, alias
    try std.testing.expectError(error.UnsupportedFormat, validateOperands(.{ .bits = 3, .group_size = 64 }, toks, w_q, w_s, w_b, out));
    const bad_toks = dummyTensor1d(1, 0, 8, .bfloat16);
    try std.testing.expectError(error.UnsupportedDtype, validateOperands(q8_g64, bad_toks, w_q, w_s, w_b, out));

    const bad_out = dummyTensor2d(5, 0, 7, 2048, .bfloat16);
    try std.testing.expectError(error.InvalidShape, validateOperands(q8_g64, toks, w_q, w_s, w_b, bad_out));

    const unal_out = dummyTensor2d(5, 1, 8, 2048, .bfloat16);
    try std.testing.expectError(error.UnalignedBuffer, validateOperands(q8_g64, toks, w_q, w_s, w_b, unal_out));

    const alias_out = dummyTensor2d(2, 0, 8, 2048, .bfloat16);
    try std.testing.expectError(error.AliasedOutput, validateOperands(q8_g64, toks, w_q, w_s, w_b, alias_out));
}
