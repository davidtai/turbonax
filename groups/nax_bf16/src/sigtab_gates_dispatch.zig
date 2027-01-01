// SPDX-License-Identifier: Apache-2.0
//! CBC-validated typed runtime dispatchers for MLX-exact `sigtab[65536]` BF16 gates & SwiGLU
//! (`nax_bf16_sigtab_sigmoid_gate_mul_bf16`, `nax_bf16_sigtab_strided_sigmoid_gate_mul_bf16`,
//!  `nax_bf16_sigtab_swiglu_bf16`, `nax_bf16_sigtab_swiglu_joined_bf16`).
//! Single owner of `bf16SigmoidBits` / `buildSigtabHostBf16` (and `f16SigmoidBits` / `buildSigtabHostF16`)
//! matching MLX Metal `Sigmoid<bfloat>` / `Sigmoid<half>` step-by-step rounding.

const std = @import("std");
const qs = @import("quicksilver");
const fusion = @import("quickgroup_fusion");
const fusion_gen = @import("turbonax_fusion_generated");
const graphs = @import("graphs.zig");

const op_contract = qs.op_contract;

pub const SigtabGateMulParams = graphs.SigtabGateMulParams;
pub const SigtabStridedGateMulParams = graphs.SigtabStridedGateMulParams;
pub const SigtabSwigluParams = graphs.SigtabSwigluParams;
pub const SigtabSwigluJoinedParams = graphs.SigtabSwigluJoinedParams;

pub const SIGTAB_LEN: usize = 65536;

pub const DispatchResult = struct {
    grid: [3]u32,
    tg: [3]u32,
    max_tg_threads: u32,
};

pub const DispatchError = qs.Error || op_contract.Error || error{
    OccupancyFloorViolated,
};

pub const Route = enum(u8) { metal };

fn bufSlot(comptime root: fusion.tree.Root, comptime name: []const u8) u32 {
    return comptime blk: {
        const abi = fusion.params.deriveRootAbiLayout(root, .metal);
        for (abi.buffers) |b| {
            if (std.mem.eql(u8, b.name, name)) break :blk b.index;
        }
        @compileError("missing buffer slot: " ++ name);
    };
}

fn paramsSlot(comptime root: fusion.tree.Root) u32 {
    return comptime fusion.params.deriveRootAbiLayout(root, .metal).params_buffer_index;
}

/// Rounds to nearest, ties to even. A subnormal result is zero, as on the GPU.
fn bf16FromF32Rne(x: f32) u16 {
    const u: u32 = @bitCast(x);
    if ((u & 0x7FFF_FFFF) > 0x7F80_0000) return 0x7FC0;
    const lsb: u32 = (u >> 16) & 1;
    const rounded: u32 = u +% 0x7FFF +% lsb;
    const bits: u16 = @intCast(rounded >> 16);
    return if (bits & 0x7F80 == 0) bits & 0x8000 else bits;
}

fn f32FromBf16(bits: u16) f32 {
    return @bitCast(@as(u32, bits) << 16);
}

/// Exact MLX Metal `Sigmoid<bfloat16_t>` step-by-step rounding:
/// `T y = T(1) / (T(1) + T(exp(abs(x)))); return (x < T(0)) ? y : T(1) - y;`
/// Matches served Qwen4 (`bf16SigmoidBits`), eliminating the 1,089/65,536 1-ULP differences
/// produced by naive FP32 `bf16(1 / (1 + exp(-x)))`.
pub fn bf16SigmoidBits(bits: u16) u16 {
    const x = f32FromBf16(bits);
    if (std.math.isNan(x)) return 0x7FC0;
    const ax = @abs(x);
    const ex = f32FromBf16(bf16FromF32Rne(@exp(ax)));
    const den = f32FromBf16(bf16FromF32Rne(1.0 + ex));
    const y_b = bf16FromF32Rne(1.0 / den);
    if (x < 0.0) return y_b;
    return bf16FromF32Rne(1.0 - f32FromBf16(y_b));
}

/// Exact MLX Metal `Sigmoid<half>` step-by-step rounding:
/// `half y = half(1) / (half(1) + half(exp(abs(x)))); return (x < half(0)) ? y : half(1) - y;`
pub fn f16SigmoidBits(bits: u16) u16 {
    const x_h: f16 = @bitCast(bits);
    if (std.math.isNan(x_h)) return 0x7E00;
    const x_f: f32 = @floatCast(x_h);
    const ex_h: f16 = @floatCast(@exp(@abs(x_f)));
    const den_h: f16 = @as(f16, 1.0) + ex_h;
    const y_h: f16 = @as(f16, 1.0) / den_h;
    const out_h: f16 = if (x_h < 0.0) y_h else (@as(f16, 1.0) - y_h);
    return @bitCast(out_h);
}

/// Builds the single-owner 65,536-entry MLX `Sigmoid<bfloat>` lookup table.
pub fn buildSigtabHostBf16(out: *[SIGTAB_LEN]u16) void {
    for (0..SIGTAB_LEN) |raw| {
        out[raw] = bf16SigmoidBits(@intCast(raw));
    }
}

/// `bf16(1 / (1 + exp(-x)))` in F32 with one rounding: the sigmoid in the fused hyper-connection kernels of Qwen4's
/// stock model (oMLX `qwen4_exp/hc_fused.py`). `bf16SigmoidBits` is MLX's own op, with a rounding after each step.
pub fn bf16SigmoidOnceBits(bits: u16) u16 {
    return bf16FromF32Rne(1.0 / (1.0 + @exp(-f32FromBf16(bits))));
}

/// Builds the 65,536-entry table of `bf16SigmoidOnceBits`.
pub fn buildSigtabOnceHostBf16(out: *[SIGTAB_LEN]u16) void {
    for (0..SIGTAB_LEN) |raw| {
        out[raw] = bf16SigmoidOnceBits(@intCast(raw));
    }
}

/// Builds the single-owner 65,536-entry MLX `Sigmoid<half>` lookup table.
pub fn buildSigtabHostF16(out: *[SIGTAB_LEN]u16) void {
    for (0..SIGTAB_LEN) |raw| {
        out[raw] = f16SigmoidBits(@intCast(raw));
    }
}

fn gridForElems(n_elems: u32) [3]u32 {
    return .{ (n_elems + 255) / 256, 1, 1 };
}

// ---------------------------------------------------------------------------
// 1. SigmoidGateMul (`y[i] = x[i] * sigtab[gate[i / group_size]]`)
// ---------------------------------------------------------------------------

pub const GateMulArg = enum(u8) { x, gate, sigtab, y_out };
const GateMulDims = struct { n_elems: u32, group_size: u32 };

pub const SigmoidGateMulSpec = struct {
    x: qs.Tensor,
    gate: qs.Tensor,
    sigtab: qs.Tensor,
    y_out: qs.Tensor,
    group_size: u32 = 1,
};

fn validateGateMulDims(facts: *const op_contract.Facts(GateMulArg), group_size: u32) op_contract.Error!op_contract.Need(GateMulArg, GateMulDims) {
    if (group_size == 0) return error.InvalidShape;
    const xf = facts.get(.x) orelse return error.InvalidShape;
    const gf = facts.get(.gate) orelse return error.InvalidShape;
    const sf = facts.get(.sigtab) orelse return error.InvalidShape;
    const yf = facts.get(.y_out) orelse return error.InvalidShape;

    const n_x = try op_contract.checkedElemCount(xf);
    const n_g = try op_contract.checkedElemCount(gf);
    const n_s = try op_contract.checkedElemCount(sf);
    const n_y = try op_contract.checkedElemCount(yf);
    if (n_x == 0 or n_x > std.math.maxInt(u32)) return error.InvalidShape;
    if (n_y != n_x) return error.InvalidShape;
    if (n_s != SIGTAB_LEN) return error.InvalidShape;
    const expected_g = (n_x + @as(u64, group_size) - 1) / @as(u64, group_size);
    if (n_g < expected_g) return error.InvalidShape;

    return .{
        .dims = .{ .n_elems = @intCast(n_x), .group_size = group_size },
        .elems = .init(.{ .x = n_x, .gate = n_g, .sigtab = SIGTAB_LEN, .y_out = n_y }),
    };
}

const GATE_MUL_CONTRACT: op_contract.OpContract(GateMulArg, Route, u32, GateMulDims) = .{
    .args = .init(.{
        .x = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.at_least_1, .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .gate = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.at_least_1, .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .sigtab = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(1), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .y_out = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.at_least_1, .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
    }),
    .kernels = .init(.{ .metal = &.{fusion_gen.nax_bf16_sigtab_sigmoid_gate_mul_bf16_metal_fn} }),
    .dims = validateGateMulDims,
};

pub fn encodeSigmoidGateMul(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: SigmoidGateMulSpec,
) DispatchError!DispatchResult {
    const facts: op_contract.Facts(GateMulArg) = .init(.{
        .x = spec.x.facts(),
        .gate = spec.gate.facts(),
        .sigtab = spec.sigtab.facts(),
        .y_out = spec.y_out.facts(),
    });
    const v = try op_contract.validate(&GATE_MUL_CONTRACT, .metal, &facts, spec.group_size);
    const pso = try cache.getOrCompileBundle(dev, .{
        .fn_name_z = fusion_gen.nax_bf16_sigtab_sigmoid_gate_mul_bf16_metal_fn,
        .msl_source = fusion_gen.nax_bf16_sigtab_sigmoid_gate_mul_bf16_metal_msl,
        .math_mode = fusion_gen.nax_bf16_sigtab_sigmoid_gate_mul_bf16_metal_math_mode,
    });
    if (pso.max_tg_threads < 256) return error.OccupancyFloorViolated;
    const root = graphs.graph_nax_bf16_sigtab_sigmoid_gate_mul_bf16.single;
    const p: SigtabGateMulParams = .{
        .n_elems = v.dims.n_elems,
        .group_size = v.dims.group_size,
    };
    const grid = gridForElems(v.dims.n_elems);
    const tg: [3]u32 = .{ 256, 1, 1 };
    try enc.bindPipeline(v.ticket(), pso);
    try enc.setTensorReadOnly(spec.x, comptime bufSlot(root, "x"));
    try enc.setTensorReadOnly(spec.gate, comptime bufSlot(root, "gate"));
    try enc.setTensorReadOnly(spec.sigtab, comptime bufSlot(root, "sigtab"));
    try enc.setTensor(spec.y_out, comptime bufSlot(root, "y_out"));
    try enc.setValue(SigtabGateMulParams, &p, comptime paramsSlot(root));
    try enc.launchThreadgroups(v.ticket(), grid, tg);
    return .{ .grid = grid, .tg = tg, .max_tg_threads = pso.max_tg_threads };
}

// ---------------------------------------------------------------------------
// 2. StridedSigmoidGateMul (`4D [B, S, H, D]` strided x & gate)
// ---------------------------------------------------------------------------

pub const StridedGateArg = enum(u8) { x, gate, sigtab, y_out };
pub const StridedMeta = struct {
    shape: [4]u32, // [B, S, H, D]
    x_strides: [4]u32,
    gate_strides: [4]u32,
};
const StridedGateDims = struct { n_elems: u32, meta: StridedMeta };

pub const StridedSigmoidGateMulSpec = struct {
    x: qs.Tensor,
    gate: qs.Tensor,
    sigtab: qs.Tensor,
    y_out: qs.Tensor,
    meta: StridedMeta,
};

fn stridedRequiredSpan(shape: [4]u32, strides: [4]u32) op_contract.Error!u64 {
    var max_off: u64 = 0;
    inline for (0..4) |k| {
        if (shape[k] == 0) return error.InvalidShape;
        const term = try op_contract.checkedMulU64(@as(u64, shape[k] - 1), @as(u64, strides[k]));
        max_off = std.math.add(u64, max_off, term) catch return error.InvalidShape;
    }
    return std.math.add(u64, max_off, 1) catch return error.InvalidShape;
}

fn validateStridedGateDims(facts: *const op_contract.Facts(StridedGateArg), meta: StridedMeta) op_contract.Error!op_contract.Need(StridedGateArg, StridedGateDims) {
    const xf = facts.get(.x) orelse return error.InvalidShape;
    const gf = facts.get(.gate) orelse return error.InvalidShape;
    const sf = facts.get(.sigtab) orelse return error.InvalidShape;
    const yf = facts.get(.y_out) orelse return error.InvalidShape;

    var n_total: u64 = 1;
    inline for (0..4) |k| {
        if (meta.shape[k] == 0) return error.InvalidShape;
        n_total = try op_contract.checkedMulU64(n_total, meta.shape[k]);
    }
    if (n_total > std.math.maxInt(u32)) return error.InvalidShape;

    const x_span = try stridedRequiredSpan(meta.shape, meta.x_strides);
    const g_span = try stridedRequiredSpan(meta.shape, meta.gate_strides);
    const n_x = try op_contract.checkedElemCount(xf);
    const n_g = try op_contract.checkedElemCount(gf);
    const n_s = try op_contract.checkedElemCount(sf);
    const n_y = try op_contract.checkedElemCount(yf);
    if (n_x < x_span or n_g < g_span) return error.InvalidShape;
    if (n_s != SIGTAB_LEN) return error.InvalidShape;
    if (n_y != n_total) return error.InvalidShape;

    return .{
        .dims = .{ .n_elems = @intCast(n_total), .meta = meta },
        .elems = .init(.{ .x = n_x, .gate = n_g, .sigtab = SIGTAB_LEN, .y_out = n_y }),
    };
}

const STRIDED_GATE_CONTRACT: op_contract.OpContract(StridedGateArg, Route, StridedMeta, StridedGateDims) = .{
    .args = .init(.{
        .x = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.at_least_1, .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .strided }), .extent = .at_least, .in_place_with = null },
        .gate = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.at_least_1, .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .strided }), .extent = .at_least, .in_place_with = null },
        .sigtab = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(1), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .y_out = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.at_least_1, .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
    }),
    .kernels = .init(.{ .metal = &.{fusion_gen.nax_bf16_sigtab_strided_sigmoid_gate_mul_bf16_metal_fn} }),
    .dims = validateStridedGateDims,
};

pub fn encodeStridedSigmoidGateMul(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: StridedSigmoidGateMulSpec,
) DispatchError!DispatchResult {
    const facts: op_contract.Facts(StridedGateArg) = .init(.{
        .x = spec.x.facts(),
        .gate = spec.gate.facts(),
        .sigtab = spec.sigtab.facts(),
        .y_out = spec.y_out.facts(),
    });
    const v = try op_contract.validate(&STRIDED_GATE_CONTRACT, .metal, &facts, spec.meta);
    const pso = try cache.getOrCompileBundle(dev, .{
        .fn_name_z = fusion_gen.nax_bf16_sigtab_strided_sigmoid_gate_mul_bf16_metal_fn,
        .msl_source = fusion_gen.nax_bf16_sigtab_strided_sigmoid_gate_mul_bf16_metal_msl,
        .math_mode = fusion_gen.nax_bf16_sigtab_strided_sigmoid_gate_mul_bf16_metal_math_mode,
    });
    if (pso.max_tg_threads < 256) return error.OccupancyFloorViolated;
    const root = graphs.graph_nax_bf16_sigtab_strided_sigmoid_gate_mul_bf16.single;
    const m = v.dims.meta;
    const p: SigtabStridedGateMulParams = .{
        .n_elems = v.dims.n_elems,
        .d_dim = m.shape[3],
        .h_dim = m.shape[2],
        .s_dim = m.shape[1],
        .xs0 = m.x_strides[0],
        .xs1 = m.x_strides[1],
        .xs2 = m.x_strides[2],
        .xs3 = m.x_strides[3],
        .gs0 = m.gate_strides[0],
        .gs1 = m.gate_strides[1],
        .gs2 = m.gate_strides[2],
        .gs3 = m.gate_strides[3],
    };
    const grid = gridForElems(v.dims.n_elems);
    const tg: [3]u32 = .{ 256, 1, 1 };
    try enc.bindPipeline(v.ticket(), pso);
    try enc.setTensorReadOnly(spec.x, comptime bufSlot(root, "x"));
    try enc.setTensorReadOnly(spec.gate, comptime bufSlot(root, "gate"));
    try enc.setTensorReadOnly(spec.sigtab, comptime bufSlot(root, "sigtab"));
    try enc.setTensor(spec.y_out, comptime bufSlot(root, "y_out"));
    try enc.setValue(SigtabStridedGateMulParams, &p, comptime paramsSlot(root));
    try enc.launchThreadgroups(v.ticket(), grid, tg);
    return .{ .grid = grid, .tg = tg, .max_tg_threads = pso.max_tg_threads };
}

// ---------------------------------------------------------------------------
// 3. SwiGLU (`act = bf16(gate * sigtab[gate]); y = bf16(act * up)`)
// ---------------------------------------------------------------------------

pub const SwigluArg = enum(u8) { gate, up, sigtab, y_out };
const SwigluDims = struct { n_elems: u32 };

pub const SwigluSpec = struct {
    gate: qs.Tensor,
    up: qs.Tensor,
    sigtab: qs.Tensor,
    y_out: qs.Tensor,
};

fn validateSwigluDims(facts: *const op_contract.Facts(SwigluArg), _: void) op_contract.Error!op_contract.Need(SwigluArg, SwigluDims) {
    const gf = facts.get(.gate) orelse return error.InvalidShape;
    const uf = facts.get(.up) orelse return error.InvalidShape;
    const sf = facts.get(.sigtab) orelse return error.InvalidShape;
    const yf = facts.get(.y_out) orelse return error.InvalidShape;

    const n_g = try op_contract.checkedElemCount(gf);
    const n_u = try op_contract.checkedElemCount(uf);
    const n_s = try op_contract.checkedElemCount(sf);
    const n_y = try op_contract.checkedElemCount(yf);
    if (n_g == 0 or n_g > std.math.maxInt(u32)) return error.InvalidShape;
    if (n_u != n_g or n_y != n_g) return error.InvalidShape;
    if (n_s != SIGTAB_LEN) return error.InvalidShape;

    return .{
        .dims = .{ .n_elems = @intCast(n_g) },
        .elems = .init(.{ .gate = n_g, .up = n_u, .sigtab = SIGTAB_LEN, .y_out = n_y }),
    };
}

const SWIGLU_CONTRACT: op_contract.OpContract(SwigluArg, Route, void, SwigluDims) = .{
    .args = .init(.{
        .gate = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.at_least_1, .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .up = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.at_least_1, .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .sigtab = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(1), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .y_out = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.at_least_1, .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
    }),
    .kernels = .init(.{ .metal = &.{fusion_gen.nax_bf16_sigtab_swiglu_bf16_metal_fn} }),
    .dims = validateSwigluDims,
};

pub fn encodeSwiglu(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: SwigluSpec,
) DispatchError!DispatchResult {
    const facts: op_contract.Facts(SwigluArg) = .init(.{
        .gate = spec.gate.facts(),
        .up = spec.up.facts(),
        .sigtab = spec.sigtab.facts(),
        .y_out = spec.y_out.facts(),
    });
    const v = try op_contract.validate(&SWIGLU_CONTRACT, .metal, &facts, {});
    const pso = try cache.getOrCompileBundle(dev, .{
        .fn_name_z = fusion_gen.nax_bf16_sigtab_swiglu_bf16_metal_fn,
        .msl_source = fusion_gen.nax_bf16_sigtab_swiglu_bf16_metal_msl,
        .math_mode = fusion_gen.nax_bf16_sigtab_swiglu_bf16_metal_math_mode,
    });
    if (pso.max_tg_threads < 256) return error.OccupancyFloorViolated;
    const root = graphs.graph_nax_bf16_sigtab_swiglu_bf16.single;
    const p: SigtabSwigluParams = .{ .n_elems = v.dims.n_elems };
    const grid = gridForElems(v.dims.n_elems);
    const tg: [3]u32 = .{ 256, 1, 1 };
    try enc.bindPipeline(v.ticket(), pso);
    try enc.setTensorReadOnly(spec.gate, comptime bufSlot(root, "gate"));
    try enc.setTensorReadOnly(spec.up, comptime bufSlot(root, "up"));
    try enc.setTensorReadOnly(spec.sigtab, comptime bufSlot(root, "sigtab"));
    try enc.setTensor(spec.y_out, comptime bufSlot(root, "y_out"));
    try enc.setValue(SigtabSwigluParams, &p, comptime paramsSlot(root));
    try enc.launchThreadgroups(v.ticket(), grid, tg);
    return .{ .grid = grid, .tg = tg, .max_tg_threads = pso.max_tg_threads };
}

// ---------------------------------------------------------------------------
// 4. SwiGLU Joined (`both [rows, 2*F] -> y_out [rows, F]`)
// ---------------------------------------------------------------------------

pub const SwigluJoinedArg = enum(u8) { both, sigtab, y_out };
const SwigluJoinedDims = struct { n_elems: u32, f_dim: u32 };

pub const SwigluJoinedSpec = struct {
    both: qs.Tensor,
    sigtab: qs.Tensor,
    y_out: qs.Tensor,
};

fn validateSwigluJoinedDims(facts: *const op_contract.Facts(SwigluJoinedArg), _: void) op_contract.Error!op_contract.Need(SwigluJoinedArg, SwigluJoinedDims) {
    const bf = facts.get(.both) orelse return error.InvalidShape;
    const sf = facts.get(.sigtab) orelse return error.InvalidShape;
    const yf = facts.get(.y_out) orelse return error.InvalidShape;

    const rows = try op_contract.checkedPosDimU32(bf.shape[0]);
    const two_f = try op_contract.checkedPosDimU32(bf.shape[1]);
    if ((two_f & 1) != 0) return error.InvalidShape;
    const f_dim = two_f / 2;
    const n_y = try op_contract.checkedMulU64(rows, f_dim);
    if (n_y > std.math.maxInt(u32)) return error.InvalidShape;
    const n_b = try op_contract.checkedMulU64(rows, two_f);
    const n_s = try op_contract.checkedElemCount(sf);
    if (n_s != SIGTAB_LEN) return error.InvalidShape;
    if (yf.shape[0] != rows or yf.shape[1] != f_dim) return error.InvalidShape;

    return .{
        .dims = .{ .n_elems = @intCast(n_y), .f_dim = f_dim },
        .elems = .init(.{ .both = n_b, .sigtab = SIGTAB_LEN, .y_out = n_y }),
    };
}

const SWIGLU_JOINED_CONTRACT: op_contract.OpContract(SwigluJoinedArg, Route, void, SwigluJoinedDims) = .{
    .args = .init(.{
        .both = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .sigtab = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(1), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .y_out = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
    }),
    .kernels = .init(.{ .metal = &.{fusion_gen.nax_bf16_sigtab_swiglu_joined_bf16_metal_fn} }),
    .dims = validateSwigluJoinedDims,
};

pub fn encodeSwigluJoined(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: SwigluJoinedSpec,
) DispatchError!DispatchResult {
    const facts: op_contract.Facts(SwigluJoinedArg) = .init(.{
        .both = spec.both.facts(),
        .sigtab = spec.sigtab.facts(),
        .y_out = spec.y_out.facts(),
    });
    const v = try op_contract.validate(&SWIGLU_JOINED_CONTRACT, .metal, &facts, {});
    const pso = try cache.getOrCompileBundle(dev, .{
        .fn_name_z = fusion_gen.nax_bf16_sigtab_swiglu_joined_bf16_metal_fn,
        .msl_source = fusion_gen.nax_bf16_sigtab_swiglu_joined_bf16_metal_msl,
        .math_mode = fusion_gen.nax_bf16_sigtab_swiglu_joined_bf16_metal_math_mode,
    });
    if (pso.max_tg_threads < 256) return error.OccupancyFloorViolated;
    const root = graphs.graph_nax_bf16_sigtab_swiglu_joined_bf16.single;
    const p: SigtabSwigluJoinedParams = .{ .n_elems = v.dims.n_elems, .f_dim = v.dims.f_dim };
    const grid = gridForElems(v.dims.n_elems);
    const tg: [3]u32 = .{ 256, 1, 1 };
    try enc.bindPipeline(v.ticket(), pso);
    try enc.setTensorReadOnly(spec.both, comptime bufSlot(root, "both"));
    try enc.setTensorReadOnly(spec.sigtab, comptime bufSlot(root, "sigtab"));
    try enc.setTensor(spec.y_out, comptime bufSlot(root, "y_out"));
    try enc.setValue(SigtabSwigluJoinedParams, &p, comptime paramsSlot(root));
    try enc.launchThreadgroups(v.ticket(), grid, tg);
    return .{ .grid = grid, .tg = tg, .max_tg_threads = pso.max_tg_threads };
}

test "sigtab host builder exhaustive 65,536-pattern MLX Sigmoid<bfloat> & Sigmoid<half> (+ red-first f32 diff check)" {
    const tab = try std.testing.allocator.create([SIGTAB_LEN]u16);
    defer std.testing.allocator.destroy(tab);
    buildSigtabHostBf16(tab);

    // Known MLX Sigmoid<bfloat> landmarks where step-by-step BF16 rounding differs from FP32 sigmoid
    try std.testing.expectEqual(@as(u16, 0x3F00), tab[0x3C01]); // MLX BF16 = 0x3f00, naive FP32 = 0x3f01
    try std.testing.expectEqual(@as(u16, 0x3DDA), tab[0xC008]); // -2.125: MLX BF16 = 0.10645 (0x3dda)
    try std.testing.expectEqual(@as(u16, 0x3EC3), tab[0xBEFC]); // -0.4921875: MLX BF16 = 0.38086 (0x3ec3)
    // Boundary & special values
    try std.testing.expectEqual(@as(u16, 0x3F00), tab[0x0000]); // sigmoid(+0.0) = 0.5
    try std.testing.expectEqual(@as(u16, 0x3F00), tab[0x8000]); // sigmoid(-0.0) = 0.5
    try std.testing.expectEqual(@as(u16, 0x3F80), tab[0x7F80]); // sigmoid(+inf) = 1.0
    try std.testing.expectEqual(@as(u16, 0x0000), tab[0xFF80]); // sigmoid(-inf) = 0.0
    try std.testing.expectEqual(@as(u16, 0x7FC0), tab[0x7FC0]); // sigmoid(NaN) = qNaN

    // Exhaustive 65,536-pattern verification against exact step-by-step MLX Sigmoid<bfloat>,
    // AND red-first proof that naive FP32 `bf16(1 / (1 + exp(-x)))` differs on 1,089 non-NaN patterns!
    const once = try std.testing.allocator.create([SIGTAB_LEN]u16);
    defer std.testing.allocator.destroy(once);
    buildSigtabOnceHostBf16(once);
    try std.testing.expectEqual(@as(u16, 0x3F01), once[0x3C01]);
    // -87.0 is the last input with a normal result; -87.5, -88.0 and -88.5 are zero in MLX 0.33.0 on the GPU.
    for ([_]*const [SIGTAB_LEN]u16{ tab, once }) |t| {
        try std.testing.expect(t[0xC2AE] >= 0x0080);
        try std.testing.expectEqualSlices(u16, &.{ 0, 0, 0 }, t[0xC2AF..0xC2B2]);
    }
    var f32_diff_count: usize = 0;
    for (0..SIGTAB_LEN) |raw| {
        const bits: u16 = @intCast(raw);
        const x = f32FromBf16(bits);
        const expected: u16 = if (std.math.isNan(x)) 0x7FC0 else blk: {
            const ex = f32FromBf16(bf16FromF32Rne(@exp(@abs(x))));
            const den = f32FromBf16(bf16FromF32Rne(1.0 + ex));
            const y_b = bf16FromF32Rne(1.0 / den);
            break :blk if (x < 0.0) y_b else bf16FromF32Rne(1.0 - f32FromBf16(y_b));
        };
        try std.testing.expectEqual(expected, tab[raw]);
        if (!std.math.isNan(x)) {
            if (once[raw] != tab[raw]) f32_diff_count += 1;
        }
    }
    try std.testing.expectEqual(@as(usize, 1089), f32_diff_count);

    // FP16 MLX Sigmoid<half> boundary checks
    const tab_f16 = try std.testing.allocator.create([SIGTAB_LEN]u16);
    defer std.testing.allocator.destroy(tab_f16);
    buildSigtabHostF16(tab_f16);
    try std.testing.expectEqual(@as(u16, @bitCast(@as(f16, 0.5))), tab_f16[@as(u16, @bitCast(@as(f16, 0.0)))]);
    try std.testing.expectEqual(@as(u16, @bitCast(@as(f16, 0.5))), tab_f16[0x8000]);
    try std.testing.expectEqual(@as(u16, @bitCast(@as(f16, 1.0))), tab_f16[0x7C00]);
    try std.testing.expectEqual(@as(u16, @bitCast(@as(f16, 0.0))), tab_f16[0xFC00]);
    try std.testing.expectEqual(@as(u16, 0x7E00), tab_f16[0x7E00]);
}
