// SPDX-License-Identifier: Apache-2.0
//! Fail-closed runtime dispatch for DiT / Shared Block-INT8 Quantizer (`int8_attn_quant.metal`),
//! Per-Channel INT8 V-Prep (`int8_attn_vprep.metal`), and General Flash-INT8 SDPA (`int8_attn.metal`).

const std = @import("std");
const qs = @import("quicksilver");
const gen = @import("turbonax_fusion_generated");
const graphs = @import("graphs.zig");
const common = @import("common.zig");

const op_contract = qs.op_contract;
const Route = common.Route;

const BF16_F16 = op_contract.DTypeSet.fromSlice(&.{ .bfloat16, .float16 });
const ANY_RANK = op_contract.Rank.range(1, 4);

// ── 1. Block-INT8 Quantizer (`D in {128, 256}, ROWS in {1, 16, 32, 64}, bf16/f16`) ──

pub const QuantKind = enum(u8) {
    q1_d128,
    k32_d128_mean,
    q16_d128_mul,
    k32_d128_mul,
    q64_d256,
    k32_d256_mean,

    pub fn headDim(self: QuantKind) u32 {
        return switch (self) {
            .q1_d128, .k32_d128_mean, .q16_d128_mul, .k32_d128_mul => 128,
            .q64_d256, .k32_d256_mean => 256,
        };
    }

    pub fn rowsPerBlock(self: QuantKind) u32 {
        return switch (self) {
            .q1_d128 => 1,
            .q16_d128_mul => 16,
            .k32_d128_mean, .k32_d128_mul, .k32_d256_mean => 32,
            .q64_d256 => 64,
        };
    }

    pub fn hasMean(self: QuantKind) bool {
        return switch (self) {
            .k32_d128_mean, .k32_d256_mean => true,
            else => false,
        };
    }
};

pub const Int8QuantMeta = struct {
    kind: QuantKind,
    B: u32,
    H: u32,
    L: u32,
    contig: bool,
    eps: f32,
    strides: [4]i64,
};

pub const Int8QuantBuffers = struct {
    x: qs.Tensor,
    mean: qs.Tensor,
    q: qs.Tensor,
    scales: qs.Tensor,
};

pub const Int8QuantArg = enum(u8) { x = 0, mean = 1, q = 2, scales = 3 };

pub const Int8QuantDims = struct {
    blocks: u32,
    sg_per_tg: u32,
    dtype: qs.DType,
};

fn validateInt8Quant(
    facts: *const op_contract.Facts(Int8QuantArg),
    meta: Int8QuantMeta,
) op_contract.Error!op_contract.Need(Int8QuantArg, Int8QuantDims) {
    if (meta.B == 0 or meta.H == 0 or meta.L == 0) return error.InvalidShape;
    // `qs_floor_scale_f32` needs a normal floor: a subnormal scale would pass a floor of 0 or a subnormal one.
    if (!std.math.isNormal(meta.eps) or !(meta.eps > 0.0)) return error.InvalidShape;
    const xf = facts.get(.x) orelse return error.InvalidShape;
    const mf = facts.get(.mean) orelse return error.InvalidShape;
    if (xf.dtype != mf.dtype) return error.InvalidDType;
    const d = meta.kind.headDim();
    const rows = meta.kind.rowsPerBlock();
    const nb = common.ceilDivPos(meta.L, rows);
    const bh = try op_contract.checkedMulU64(meta.B, meta.H);
    const blocks64 = try op_contract.checkedMulU64(bh, nb);
    if (blocks64 > std.math.maxInt(u32)) return error.InvalidShape;
    const elems = try op_contract.checkedMulU64(try op_contract.checkedMulU64(bh, meta.L), d);
    try common.checkStridedBuffer4(xf, .{ meta.B, meta.H, meta.L, d }, meta.strides);
    if (meta.contig) {
        // op_contract Step 4 enforces x/q element count <= maxInt(u32) (error.ElementLimitExceeded),
        // keeping the 32-bit contiguous element offset strictly in-bounds.
        if ((try op_contract.layoutOf(xf)) != .row_contiguous) return error.InvalidShape;
        const exp_s2: i64 = @intCast(d);
        const exp_s1: i64 = @intCast(try op_contract.checkedMulU64(meta.L, d));
        const exp_s0: i64 = @intCast(try op_contract.checkedMulU64(try op_contract.checkedMulU64(meta.H, meta.L), d));
        if (meta.strides[3] != 1) return error.InvalidShape;
        if (meta.L > 1 and meta.strides[2] != exp_s2) return error.InvalidShape;
        if (meta.H > 1 and meta.strides[1] != exp_s1) return error.InvalidShape;
        if (meta.B > 1 and meta.strides[0] != exp_s0) return error.InvalidShape;
    }
    return .{
        .dims = .{
            .blocks = @intCast(blocks64),
            .sg_per_tg = if (meta.contig) 8 else 1,
            .dtype = xf.dtype,
        },
        .elems = .init(.{
            .x = elems,
            .mean = if (meta.kind.hasMean()) try op_contract.checkedMulU64(bh, d) else 1,
            .q = elems,
            .scales = blocks64,
        }),
    };
}

pub const INT8_QUANT_CONTRACT: op_contract.OpContract(Int8QuantArg, Route, Int8QuantMeta, Int8QuantDims) = .{
    .args = .init(.{
        .x = .{ .role = .buffer_ro, .required = true, .rank = ANY_RANK, .dtypes = BF16_F16, .dtype_as = null, .layout = .init(.{ .metal = .strided }), .extent = .at_least, .in_place_with = null },
        .mean = .{ .role = .buffer_ro, .required = true, .rank = ANY_RANK, .dtypes = BF16_F16, .dtype_as = @intFromEnum(Int8QuantArg.x), .layout = .init(.{ .metal = .strided }), .extent = .at_least, .in_place_with = null },
        .q = .{ .role = .buffer_wo, .required = true, .rank = ANY_RANK, .dtypes = op_contract.DTypeSet.only(.int8), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .at_least, .in_place_with = null },
        .scales = .{ .role = .buffer_wo, .required = true, .rank = ANY_RANK, .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .at_least, .in_place_with = null },
    }),
    .kernels = .init(.{ .metal = &.{
        gen.attn_int8_quant_q1_d128_bf16_metal_fn,
        gen.attn_int8_quant_k32_d128_mean_bf16_metal_fn,
        gen.attn_int8_quant_q16_d128_mul_bf16_metal_fn,
        gen.attn_int8_quant_k32_d128_mul_bf16_metal_fn,
        gen.attn_int8_quant_q64_d256_bf16_metal_fn,
        gen.attn_int8_quant_k32_d256_mean_bf16_metal_fn,
        gen.attn_int8_quant_q1_d128_f16_metal_fn,
        gen.attn_int8_quant_k32_d128_mean_f16_metal_fn,
        gen.attn_int8_quant_q16_d128_mul_f16_metal_fn,
        gen.attn_int8_quant_k32_d128_mul_f16_metal_fn,
        gen.attn_int8_quant_q64_d256_f16_metal_fn,
        gen.attn_int8_quant_k32_d256_mean_f16_metal_fn,
    } }),
    .dims = validateInt8Quant,
};

const QUANT_BUNDLES = [_]qs.KernelBundle{
    .{ .fn_name_z = gen.attn_int8_quant_q1_d128_bf16_metal_fn, .msl_source = gen.attn_int8_quant_q1_d128_bf16_metal_msl, .math_mode = gen.attn_int8_quant_q1_d128_bf16_metal_math_mode },
    .{ .fn_name_z = gen.attn_int8_quant_k32_d128_mean_bf16_metal_fn, .msl_source = gen.attn_int8_quant_k32_d128_mean_bf16_metal_msl, .math_mode = gen.attn_int8_quant_k32_d128_mean_bf16_metal_math_mode },
    .{ .fn_name_z = gen.attn_int8_quant_q16_d128_mul_bf16_metal_fn, .msl_source = gen.attn_int8_quant_q16_d128_mul_bf16_metal_msl, .math_mode = gen.attn_int8_quant_q16_d128_mul_bf16_metal_math_mode },
    .{ .fn_name_z = gen.attn_int8_quant_k32_d128_mul_bf16_metal_fn, .msl_source = gen.attn_int8_quant_k32_d128_mul_bf16_metal_msl, .math_mode = gen.attn_int8_quant_k32_d128_mul_bf16_metal_math_mode },
    .{ .fn_name_z = gen.attn_int8_quant_q64_d256_bf16_metal_fn, .msl_source = gen.attn_int8_quant_q64_d256_bf16_metal_msl, .math_mode = gen.attn_int8_quant_q64_d256_bf16_metal_math_mode },
    .{ .fn_name_z = gen.attn_int8_quant_k32_d256_mean_bf16_metal_fn, .msl_source = gen.attn_int8_quant_k32_d256_mean_bf16_metal_msl, .math_mode = gen.attn_int8_quant_k32_d256_mean_bf16_metal_math_mode },
    .{ .fn_name_z = gen.attn_int8_quant_q1_d128_f16_metal_fn, .msl_source = gen.attn_int8_quant_q1_d128_f16_metal_msl, .math_mode = gen.attn_int8_quant_q1_d128_f16_metal_math_mode },
    .{ .fn_name_z = gen.attn_int8_quant_k32_d128_mean_f16_metal_fn, .msl_source = gen.attn_int8_quant_k32_d128_mean_f16_metal_msl, .math_mode = gen.attn_int8_quant_k32_d128_mean_f16_metal_math_mode },
    .{ .fn_name_z = gen.attn_int8_quant_q16_d128_mul_f16_metal_fn, .msl_source = gen.attn_int8_quant_q16_d128_mul_f16_metal_msl, .math_mode = gen.attn_int8_quant_q16_d128_mul_f16_metal_math_mode },
    .{ .fn_name_z = gen.attn_int8_quant_k32_d128_mul_f16_metal_fn, .msl_source = gen.attn_int8_quant_k32_d128_mul_f16_metal_msl, .math_mode = gen.attn_int8_quant_k32_d128_mul_f16_metal_math_mode },
    .{ .fn_name_z = gen.attn_int8_quant_q64_d256_f16_metal_fn, .msl_source = gen.attn_int8_quant_q64_d256_f16_metal_msl, .math_mode = gen.attn_int8_quant_q64_d256_f16_metal_math_mode },
    .{ .fn_name_z = gen.attn_int8_quant_k32_d256_mean_f16_metal_fn, .msl_source = gen.attn_int8_quant_k32_d256_mean_f16_metal_msl, .math_mode = gen.attn_int8_quant_k32_d256_mean_f16_metal_math_mode },
};

pub fn encodeInt8Quant(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    bufs: Int8QuantBuffers,
    meta: Int8QuantMeta,
) common.DispatchError!common.DispatchResult {
    const facts: op_contract.Facts(Int8QuantArg) = .init(.{
        .x = bufs.x.facts(), .mean = bufs.mean.facts(), .q = bufs.q.facts(), .scales = bufs.scales.facts(),
    });
    const v = try op_contract.validate(&INT8_QUANT_CONTRACT, .metal, &facts, meta);
    const bidx = @as(usize, @intFromBool(v.dims.dtype == .float16)) * 6 + @intFromEnum(meta.kind);
    var fc: qs.FnConstants = .{};
    try fc.putBool(0, meta.contig);
    try fc.putUint32(1, v.dims.sg_per_tg);
    try fc.putBool(2, meta.strides[3] == 1);
    const compiled = try common.compileAndValidatePipelineFc(
        dev,
        cache,
        QUANT_BUNDLES[bidx],
        false,
        .{ .required_tg_threads = v.dims.sg_per_tg * 32, .required_simdgroups = v.dims.sg_per_tg },
        &fc,
    );
    const p: graphs.AttnInt8QuantParams = .{
        .B = meta.B,
        .H = meta.H,
        .L = meta.L,
        .eps = meta.eps,
        .s0_lo = common.packI64Lo(meta.strides[0]),
        .s0_hi = common.packI64Hi(meta.strides[0]),
        .s1_lo = common.packI64Lo(meta.strides[1]),
        .s1_hi = common.packI64Hi(meta.strides[1]),
        .s2_lo = common.packI64Lo(meta.strides[2]),
        .s2_hi = common.packI64Hi(meta.strides[2]),
        .s3_lo = common.packI64Lo(meta.strides[3]),
        .s3_hi = common.packI64Hi(meta.strides[3]),
    };
    const grid = [3]u32{ common.ceilDivPos(v.dims.blocks, v.dims.sg_per_tg), 1, 1 };
    const tg = [3]u32{ v.dims.sg_per_tg * 32, 1, 1 };
    const root = graphs.graph_attn_int8_quant_q1_d128_bf16.single;
    const ticket = v.ticket();
    try common.bindPipelineFc(enc, ticket, compiled, &fc);
    try enc.setTensorReadOnly(bufs.x, comptime common.bufSlot(root, "x"));
    try enc.setTensorReadOnly(bufs.mean, comptime common.bufSlot(root, "mean"));
    try enc.setTensor(bufs.q, comptime common.bufSlot(root, "q"));
    try enc.setTensor(bufs.scales, comptime common.bufSlot(root, "scales"));
    try enc.setValue(graphs.AttnInt8QuantParams, &p, comptime common.paramsSlot(root));
    try enc.launchThreadgroups(ticket, grid, tg);
    return .{ .grid = grid, .tg = tg, .metrics = compiled.metrics };
}

// ── 2. Per-Channel INT8 V-Prep (`D=128, bf16/f16`) ──

pub const Int8VprepMeta = struct {
    kvh: u32,
    L: u32,
};

pub const Int8VprepBuffers = struct {
    v: qs.Tensor,
    vm: qs.Tensor,
    vi: qs.Tensor,
};

pub const Int8VprepArg = enum(u8) { v = 0, vm = 1, vi = 2 };

fn validateInt8Vprep(
    facts: *const op_contract.Facts(Int8VprepArg),
    meta: Int8VprepMeta,
) op_contract.Error!op_contract.Need(Int8VprepArg, qs.DType) {
    if (meta.kvh == 0 or meta.L == 0) return error.InvalidShape;
    const vf = facts.get(.v) orelse return error.InvalidShape;
    const elems = try op_contract.checkedMulU64(try op_contract.checkedMulU64(meta.kvh, meta.L), 128);
    return .{
        .dims = vf.dtype,
        .elems = .init(.{
            .v = elems,
            .vm = try op_contract.checkedMulU64(meta.kvh, 128),
            .vi = elems,
        }),
    };
}

pub const INT8_VPREP_CONTRACT: op_contract.OpContract(Int8VprepArg, Route, Int8VprepMeta, qs.DType) = .{
    .args = .init(.{
        .v = .{ .role = .buffer_ro, .required = true, .rank = ANY_RANK, .dtypes = BF16_F16, .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .at_least, .in_place_with = null },
        .vm = .{ .role = .buffer_ro, .required = true, .rank = ANY_RANK, .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .at_least, .in_place_with = null },
        .vi = .{ .role = .buffer_wo, .required = true, .rank = ANY_RANK, .dtypes = op_contract.DTypeSet.only(.int8), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .at_least, .in_place_with = null },
    }),
    .kernels = .init(.{ .metal = &.{
        gen.attn_int8_vprep_d128_bf16_metal_fn,
        gen.attn_int8_vprep_d128_f16_metal_fn,
    } }),
    .dims = validateInt8Vprep,
};

pub fn encodeInt8Vprep(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    bufs: Int8VprepBuffers,
    meta: Int8VprepMeta,
) common.DispatchError!common.DispatchResult {
    const facts: op_contract.Facts(Int8VprepArg) = .init(.{
        .v = bufs.v.facts(), .vm = bufs.vm.facts(), .vi = bufs.vi.facts(),
    });
    const v = try op_contract.validate(&INT8_VPREP_CONTRACT, .metal, &facts, meta);
    const bundle: qs.KernelBundle = if (v.dims == .float16)
        .{ .fn_name_z = gen.attn_int8_vprep_d128_f16_metal_fn, .msl_source = gen.attn_int8_vprep_d128_f16_metal_msl, .math_mode = gen.attn_int8_vprep_d128_f16_metal_math_mode }
    else
        .{ .fn_name_z = gen.attn_int8_vprep_d128_bf16_metal_fn, .msl_source = gen.attn_int8_vprep_d128_bf16_metal_msl, .math_mode = gen.attn_int8_vprep_d128_bf16_metal_math_mode };
    const compiled = try common.compileAndValidatePipeline(
        dev,
        cache,
        bundle,
        false,
        .{ .required_tg_threads = 256, .required_simdgroups = 8 },
    );
    const p: graphs.AttnInt8VprepParams = .{ .kvh = meta.kvh, .L = meta.L };
    const grid = [3]u32{ common.ceilDivPos(meta.kvh * meta.L, 8), 1, 1 };
    const tg = [3]u32{ 256, 1, 1 };
    const root = graphs.graph_attn_int8_vprep_d128_bf16.single;
    const ticket = v.ticket();
    try common.bindPipeline(enc, ticket, compiled);
    try enc.setTensorReadOnly(bufs.v, comptime common.bufSlot(root, "v"));
    try enc.setTensorReadOnly(bufs.vm, comptime common.bufSlot(root, "vm"));
    try enc.setTensor(bufs.vi, comptime common.bufSlot(root, "vi"));
    try enc.setValue(graphs.AttnInt8VprepParams, &p, comptime common.paramsSlot(root));
    try enc.launchThreadgroups(ticket, grid, tg);
    return .{ .grid = grid, .tg = tg, .metrics = compiled.metrics };
}

// ── 3. General Flash-INT8 SDPA (`D=128, bf16/f16`) ──

pub const FlashInt8Meta = struct {
    H: u32,
    KVH: u32,
    LQ: u32,
    L: u32,
    scale: f32,
};

pub const FlashInt8Buffers = struct {
    qi: qs.Tensor,
    ki: qs.Tensor,
    vi: qs.Tensor,
    qs_buf: qs.Tensor,
    ks: qs.Tensor,
    vm: qs.Tensor,
    out: qs.Tensor,
};

pub const FlashInt8Arg = enum(u8) { qi = 0, ki = 1, vi = 2, qs_buf = 3, ks = 4, vm = 5, out = 6 };

fn validateFlashInt8(
    facts: *const op_contract.Facts(FlashInt8Arg),
    meta: FlashInt8Meta,
) op_contract.Error!op_contract.Need(FlashInt8Arg, qs.DType) {
    if (meta.H == 0 or meta.KVH == 0 or (meta.H % meta.KVH) != 0 or meta.LQ == 0 or meta.L < 32) return error.InvalidShape;
    const of = facts.get(.out) orelse return error.InvalidShape;
    const nb = common.ceilDivPos(meta.L, 32);
    return .{
        .dims = of.dtype,
        .elems = .init(.{
            .qi = try op_contract.checkedMulU64(try op_contract.checkedMulU64(meta.H, meta.LQ), 128),
            .ki = try op_contract.checkedMulU64(try op_contract.checkedMulU64(meta.KVH, meta.L), 128),
            .vi = try op_contract.checkedMulU64(try op_contract.checkedMulU64(meta.KVH, meta.L), 128),
            .qs_buf = try op_contract.checkedMulU64(meta.H, meta.LQ),
            .ks = try op_contract.checkedMulU64(meta.KVH, nb),
            .vm = try op_contract.checkedMulU64(meta.KVH, 128),
            .out = try op_contract.checkedMulU64(try op_contract.checkedMulU64(meta.LQ, meta.H), 128),
        }),
    };
}

pub const FLASH_INT8_CONTRACT: op_contract.OpContract(FlashInt8Arg, Route, FlashInt8Meta, qs.DType) = .{
    .args = .init(.{
        .qi = .{ .role = .buffer_ro, .required = true, .rank = ANY_RANK, .dtypes = op_contract.DTypeSet.only(.int8), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .at_least, .in_place_with = null },
        .ki = .{ .role = .buffer_ro, .required = true, .rank = ANY_RANK, .dtypes = op_contract.DTypeSet.only(.int8), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .at_least, .in_place_with = null },
        .vi = .{ .role = .buffer_ro, .required = true, .rank = ANY_RANK, .dtypes = op_contract.DTypeSet.only(.int8), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .at_least, .in_place_with = null },
        .qs_buf = .{ .role = .buffer_ro, .required = true, .rank = ANY_RANK, .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .at_least, .in_place_with = null },
        .ks = .{ .role = .buffer_ro, .required = true, .rank = ANY_RANK, .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .at_least, .in_place_with = null },
        .vm = .{ .role = .buffer_ro, .required = true, .rank = ANY_RANK, .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .at_least, .in_place_with = null },
        .out = .{ .role = .buffer_wo, .required = true, .rank = ANY_RANK, .dtypes = BF16_F16, .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .at_least, .in_place_with = null },
    }),
    .kernels = .init(.{ .metal = &.{
        gen.attn_flash_int8_d128_bf16_metal_fn,
        gen.attn_flash_int8_d128_f16_metal_fn,
    } }),
    .dims = validateFlashInt8,
};

pub fn encodeFlashInt8D128(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    bufs: FlashInt8Buffers,
    meta: FlashInt8Meta,
) common.DispatchError!common.DispatchResult {
    const facts: op_contract.Facts(FlashInt8Arg) = .init(.{
        .qi = bufs.qi.facts(), .ki = bufs.ki.facts(), .vi = bufs.vi.facts(),
        .qs_buf = bufs.qs_buf.facts(), .ks = bufs.ks.facts(), .vm = bufs.vm.facts(),
        .out = bufs.out.facts(),
    });
    const v = try op_contract.validate(&FLASH_INT8_CONTRACT, .metal, &facts, meta);
    const bundle: qs.KernelBundle = if (v.dims == .float16)
        .{ .fn_name_z = gen.attn_flash_int8_d128_f16_metal_fn, .msl_source = gen.attn_flash_int8_d128_f16_metal_msl, .math_mode = gen.attn_flash_int8_d128_f16_metal_math_mode }
    else
        .{ .fn_name_z = gen.attn_flash_int8_d128_bf16_metal_fn, .msl_source = gen.attn_flash_int8_d128_bf16_metal_msl, .math_mode = gen.attn_flash_int8_d128_bf16_metal_math_mode };
    const compiled = try common.compileAndValidatePipeline(
        dev,
        cache,
        bundle,
        true,
        .{ .required_tg_threads = 128, .required_simdgroups = 4 },
    );
    const p: graphs.AttnFlashInt8D128Params = .{
        .H = @intCast(meta.H),
        .LQ = @intCast(meta.LQ),
        .L = @intCast(meta.L),
        .KVH = @intCast(meta.KVH),
        .scale_log2e = meta.scale * std.math.log2e,
    };
    const grid = [3]u32{ common.ceilDivPos(meta.LQ, 64), meta.H, 1 };
    const tg = [3]u32{ 128, 1, 1 };
    const root = graphs.graph_attn_flash_int8_d128_bf16.single;
    const ticket = v.ticket();
    try common.bindPipeline(enc, ticket, compiled);
    try enc.setTensorReadOnly(bufs.qi, comptime common.bufSlot(root, "qi"));
    try enc.setTensorReadOnly(bufs.ki, comptime common.bufSlot(root, "ki"));
    try enc.setTensorReadOnly(bufs.vi, comptime common.bufSlot(root, "vi"));
    try enc.setTensorReadOnly(bufs.qs_buf, comptime common.bufSlot(root, "qs"));
    try enc.setTensorReadOnly(bufs.ks, comptime common.bufSlot(root, "ks"));
    try enc.setTensorReadOnly(bufs.vm, comptime common.bufSlot(root, "vm"));
    try enc.setTensor(bufs.out, comptime common.bufSlot(root, "out"));
    try enc.setValue(graphs.AttnFlashInt8D128Params, &p, comptime common.paramsSlot(root));
    try enc.launchThreadgroups(ticket, grid, tg);
    return .{ .grid = grid, .tg = tg, .metrics = compiled.metrics };
}

pub fn allServedBundles() []const qs.KernelBundle {
    const extra = [_]qs.KernelBundle{
        .{ .fn_name_z = gen.attn_int8_vprep_d128_bf16_metal_fn, .msl_source = gen.attn_int8_vprep_d128_bf16_metal_msl, .math_mode = gen.attn_int8_vprep_d128_bf16_metal_math_mode },
        .{ .fn_name_z = gen.attn_int8_vprep_d128_f16_metal_fn, .msl_source = gen.attn_int8_vprep_d128_f16_metal_msl, .math_mode = gen.attn_int8_vprep_d128_f16_metal_math_mode },
        .{ .fn_name_z = gen.attn_flash_int8_d128_bf16_metal_fn, .msl_source = gen.attn_flash_int8_d128_bf16_metal_msl, .math_mode = gen.attn_flash_int8_d128_bf16_metal_math_mode },
        .{ .fn_name_z = gen.attn_flash_int8_d128_f16_metal_fn, .msl_source = gen.attn_flash_int8_d128_f16_metal_msl, .math_mode = gen.attn_flash_int8_d128_f16_metal_math_mode },
    };
    const S = struct {
        const combined = QUANT_BUNDLES ++ extra;
    };
    return &S.combined;
}

comptime {
    const q_bufs = &[_][]const u8{ "x", "mean", "q", "scales" };
    const q_ref = graphs.graph_attn_int8_quant_q1_d128_bf16.single;
    for ([_]@TypeOf(q_ref){
        graphs.graph_attn_int8_quant_k32_d128_mean_bf16.single,
        graphs.graph_attn_int8_quant_q16_d128_mul_bf16.single,
        graphs.graph_attn_int8_quant_k32_d128_mul_bf16.single,
        graphs.graph_attn_int8_quant_q64_d256_bf16.single,
        graphs.graph_attn_int8_quant_k32_d256_mean_bf16.single,
        graphs.graph_attn_int8_quant_q1_d128_f16.single,
        graphs.graph_attn_int8_quant_k32_d128_mean_f16.single,
        graphs.graph_attn_int8_quant_q16_d128_mul_f16.single,
        graphs.graph_attn_int8_quant_k32_d128_mul_f16.single,
        graphs.graph_attn_int8_quant_q64_d256_f16.single,
        graphs.graph_attn_int8_quant_k32_d256_mean_f16.single,
    }) |other| common.assertSameAbiSlots(q_ref, other, q_bufs);

    common.assertSameAbiSlots(
        graphs.graph_attn_int8_vprep_d128_bf16.single,
        graphs.graph_attn_int8_vprep_d128_f16.single,
        &.{ "v", "vm", "vi" },
    );
    common.assertSameAbiSlots(
        graphs.graph_attn_flash_int8_d128_bf16.single,
        graphs.graph_attn_flash_int8_d128_f16.single,
        &.{ "qi", "ki", "vi", "qs", "ks", "vm", "out" },
    );
}

test "attn/int8_attn: negative contracts reject L < 32, mismatched GQA, bad quant strides, and contig=true on strided x" {
    const facts: op_contract.Facts(FlashInt8Arg) = .init(.{
        .qi = common.makeFakeFacts(&.{1 << 20}, .int8, 1),
        .ki = common.makeFakeFacts(&.{1 << 20}, .int8, 2),
        .vi = common.makeFakeFacts(&.{1 << 20}, .int8, 3),
        .qs_buf = common.makeFakeFacts(&.{1 << 20}, .float32, 4),
        .ks = common.makeFakeFacts(&.{1 << 20}, .float32, 5),
        .vm = common.makeFakeFacts(&.{1 << 20}, .float32, 6),
        .out = common.makeFakeFacts(&.{1 << 20}, .bfloat16, 7),
    });
    _ = try op_contract.validate(&FLASH_INT8_CONTRACT, .metal, &facts, .{ .H = 8, .KVH = 2, .LQ = 100, .L = 333, .scale = 0.088 });
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&FLASH_INT8_CONTRACT, .metal, &facts, .{ .H = 8, .KVH = 2, .LQ = 100, .L = 16, .scale = 0.088 }));
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&FLASH_INT8_CONTRACT, .metal, &facts, .{ .H = 7, .KVH = 2, .LQ = 100, .L = 64, .scale = 0.088 }));

    var x_trans = common.makeFakeFacts(&.{ 1, 4, 64, 128 }, .bfloat16, 1);
    const trans_strides: [4]i64 = .{ 4 * 64 * 128, 128, 4 * 128, 1 }; // transposed [1, L, H, D]
    @memcpy(x_trans.strides[0..4], &trans_strides);
    const qfacts_strided: op_contract.Facts(Int8QuantArg) = .init(.{
        .x = x_trans,
        .mean = common.makeFakeFacts(&.{ 1, 4, 1, 128 }, .bfloat16, 2),
        .q = common.makeFakeFacts(&.{ 1, 4, 64, 128 }, .int8, 3),
        .scales = common.makeFakeFacts(&.{256}, .float32, 4),
    });
    // contig=false succeeds on transposed view; contig=true MUST be rejected.
    _ = try op_contract.validate(&INT8_QUANT_CONTRACT, .metal, &qfacts_strided, .{
        .kind = .q1_d128, .B = 1, .H = 4, .L = 64, .contig = false, .eps = 1e-20, .strides = trans_strides,
    });
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&INT8_QUANT_CONTRACT, .metal, &qfacts_strided, .{
        .kind = .q1_d128, .B = 1, .H = 4, .L = 64, .contig = true, .eps = 1e-20, .strides = trans_strides,
    }));
    // A floor that is not a positive normal number MUST be rejected.
    for ([_]f32{ 0.0, -1e-20, 1e-40, std.math.inf(f32), std.math.nan(f32) }) |bad_eps| {
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&INT8_QUANT_CONTRACT, .metal, &qfacts_strided, .{
            .kind = .q1_d128, .B = 1, .H = 4, .L = 64, .contig = false, .eps = bad_eps, .strides = trans_strides,
        }));
    }
    // OOB padded stride MUST be rejected.
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&INT8_QUANT_CONTRACT, .metal, &qfacts_strided, .{
        .kind = .q1_d128, .B = 1, .H = 4, .L = 64, .contig = false, .eps = 1e-20, .strides = .{ 4 * 64 * 128, 1 << 20, 128, 1 },
    }));
    // 2^32 contiguous elements MUST be rejected by op_contract Step 4 before 32-bit kernel indexing.
    const qfacts_u32_limit: op_contract.Facts(Int8QuantArg) = .init(.{
        .x = common.makeFakeFacts(&.{ 1, 32, 1 << 20, 128 }, .bfloat16, 1),
        .mean = common.makeFakeFacts(&.{ 1, 32, 1, 128 }, .bfloat16, 2),
        .q = common.makeFakeFacts(&.{ 1, 32, 1 << 20, 128 }, .int8, 3),
        .scales = common.makeFakeFacts(&.{ 32 * (1 << 20) }, .float32, 4),
    });
    try std.testing.expectError(error.ElementLimitExceeded, op_contract.validate(&INT8_QUANT_CONTRACT, .metal, &qfacts_u32_limit, .{
        .kind = .q1_d128, .B = 1, .H = 32, .L = 1 << 20, .contig = true, .eps = 1e-20,
        .strides = .{ 32 * (1 << 20) * 128, (1 << 20) * 128, 128, 1 },
    }));
}
