// SPDX-License-Identifier: Apache-2.0
//! Fail-closed Quicksilver Metal 4.0 OpContract dispatchers for all 11 DFlash2 graphs (`groups/dflash2/`).
//!
//! Mirrors every host refusal and split-K planning rule in v1 `dflash2.zig`:
//!   - `planAttnSplits(total_keys, splits_cfg)` matches `computeSplitsAndKps` line-for-line
//!   - Ticketed `op_contract` validation (shape, dtype, alignment, non-aliasing, `kernel_id`, SIMD=32, TG cap)
//!   - Zero `MLX_SERVE` runtime dependencies.

const std = @import("std");
const qs = @import("quicksilver");
const fusion = @import("quickgroup_fusion");
const gen = @import("turbonax_fusion_generated");
const graphs = @import("graphs.zig");

const op_contract = qs.op_contract;
const Tensor = qs.Tensor;

pub const Route = enum { metal };

pub const Error = error{
    UnsupportedDtype,
    InvalidShape,
    BufferTooSmall,
    UnalignedBuffer,
    AliasedOutput,
    InvalidKernelId,
    InvalidSplits,
    InvalidSelectorTopK,
    UnsupportedSimdWidth,
    ThreadgroupTooLarge,
    UnvalidatedDispatch,
} || op_contract.Error || qs.Error;

pub const DynConvParams = graphs.DynConvGenericParams;
pub const DynConvFixedParams = graphs.DynConvFixedParams;
pub const KvNormRopeParams = graphs.KvNormRopeHostParams;
pub const KvNormRopeRingParams = graphs.KvNormRopeRingHostParams;
pub const QkvNormRopeParams = graphs.QkvNormRopeHostParams;
pub const SwigluParams = graphs.SwigluHostParams;
pub const AttnPartParams = graphs.AttnPartHostParams;
pub const AttnMergeParams = graphs.AttnMergeHostParams;
pub const EdgesProbsParams = graphs.EdgesProbsHostParams;
pub const ScatterProbsParams = graphs.ScatterProbsHostParams;
pub const SampledSelectParams = graphs.SampledSelectHostParams;
pub const OverlapVerdictParams = graphs.OverlapVerdictHostParams;

fn assertParamsAbiMatches(comptime T: type, comptime root: fusion.tree.Root) void {
    @setEvalBranchQuota(200_000);
    const abi = fusion.params.deriveRootAbiLayout(root, .metal);
    const info = @typeInfo(T).@"struct";
    if (@sizeOf(T) != abi.params_size) @compileError("params struct size mismatch vs derived ABI layout");
    if (info.field_names.len != abi.param_fields.len) @compileError("params struct field count mismatch vs derived ABI layout");
    inline for (info.field_names, info.field_types, abi.param_fields) |fname, ftype, af| {
        if (!std.mem.eql(u8, fname, af.name)) @compileError("params struct field order/name mismatch: " ++ fname ++ " vs " ++ af.name);
        if (@offsetOf(T, fname) != af.offset) @compileError("params struct field offset mismatch: " ++ fname);
        if (@sizeOf(ftype) != af.size) @compileError("params struct field size mismatch: " ++ fname);
    }
}

comptime {
    assertParamsAbiMatches(KvNormRopeParams, graphs.graph_dflash2_kv_norm_rope_bf16.single);
    assertParamsAbiMatches(KvNormRopeRingParams, graphs.graph_dflash2_kv_norm_rope_ring_bf16.single);
    assertParamsAbiMatches(AttnPartParams, graphs.graph_dflash2_attn_part_bf16.single);
    assertParamsAbiMatches(AttnPartParams, graphs.graph_dflash2_attn_part_sp_bf16.single);
    assertParamsAbiMatches(EdgesProbsParams, graphs.graph_dflash2_edges_probs_bf16.single);
    assertParamsAbiMatches(ScatterProbsParams, graphs.graph_dflash2_scatter_probs_f32.single);
    assertParamsAbiMatches(SampledSelectParams, graphs.graph_dflash2_sampled_select_bf16.single);
    assertParamsAbiMatches(OverlapVerdictParams, graphs.graph_dflash2_overlap_verdict_i32.single);
}

pub const AttnSplitPlan = struct {
    kps: u32,
    splits: u32,
};

/// Single-owner port of v1 `computeSplitsAndKps` (`dflash2.zig:6040-6050`) for `HKV = 2`.
pub fn planAttnSplits(total_keys: u32, splits_cfg: u32) Error!AttnSplitPlan {
    if (total_keys == 0) return error.InvalidShape;
    const hkv: u32 = graphs.SUPPORTED_HKV;
    const want: u32 = if (splits_cfg > 0)
        @min(splits_cfg, @max(@as(u32, 1), (total_keys + 31) / 32))
    else
        (128 + hkv - 1) / hkv;
    const per_want = (total_keys + want - 1) / want;
    const kps: u32 = @max(@as(u32, 32), ((per_want + 15) / 16) * 16);
    const splits: u32 = @max(@as(u32, 1), (total_keys + kps - 1) / kps);
    return .{ .kps = kps, .splits = splits };
}

// ── Kernel Bundles ──

pub const dyn_conv_s0_bundle: qs.KernelBundle = .{
    .fn_name_z = gen.dflash2_dyn_conv_v2_s0_bf16_metal_fn,
    .msl_source = gen.dflash2_dyn_conv_v2_s0_bf16_metal_msl,
    .math_mode = gen.dflash2_dyn_conv_v2_s0_bf16_metal_math_mode,
};
pub const dyn_conv_s1_bundle: qs.KernelBundle = .{
    .fn_name_z = gen.dflash2_dyn_conv_v2_s1_bf16_metal_fn,
    .msl_source = gen.dflash2_dyn_conv_v2_s1_bf16_metal_msl,
    .math_mode = gen.dflash2_dyn_conv_v2_s1_bf16_metal_math_mode,
};
pub const dyn_conv_s0_lb2_bundle: qs.KernelBundle = .{
    .fn_name_z = gen.dflash2_dyn_conv_v2_s0_lb2_bf16_metal_fn,
    .msl_source = gen.dflash2_dyn_conv_v2_s0_lb2_bf16_metal_msl,
    .math_mode = gen.dflash2_dyn_conv_v2_s0_lb2_bf16_metal_math_mode,
};
pub const dyn_conv_s0_lb3_bundle: qs.KernelBundle = .{
    .fn_name_z = gen.dflash2_dyn_conv_v2_s0_lb3_bf16_metal_fn,
    .msl_source = gen.dflash2_dyn_conv_v2_s0_lb3_bf16_metal_msl,
    .math_mode = gen.dflash2_dyn_conv_v2_s0_lb3_bf16_metal_math_mode,
};
pub const dyn_conv_s0_lb4_bundle: qs.KernelBundle = .{
    .fn_name_z = gen.dflash2_dyn_conv_v2_s0_lb4_bf16_metal_fn,
    .msl_source = gen.dflash2_dyn_conv_v2_s0_lb4_bf16_metal_msl,
    .math_mode = gen.dflash2_dyn_conv_v2_s0_lb4_bf16_metal_math_mode,
};
pub const dyn_conv_s0_lb8_bundle: qs.KernelBundle = .{
    .fn_name_z = gen.dflash2_dyn_conv_v2_s0_lb8_bf16_metal_fn,
    .msl_source = gen.dflash2_dyn_conv_v2_s0_lb8_bf16_metal_msl,
    .math_mode = gen.dflash2_dyn_conv_v2_s0_lb8_bf16_metal_math_mode,
};
pub const dyn_conv_s1_lb2_bundle: qs.KernelBundle = .{
    .fn_name_z = gen.dflash2_dyn_conv_v2_s1_lb2_bf16_metal_fn,
    .msl_source = gen.dflash2_dyn_conv_v2_s1_lb2_bf16_metal_msl,
    .math_mode = gen.dflash2_dyn_conv_v2_s1_lb2_bf16_metal_math_mode,
};
pub const dyn_conv_s1_lb3_bundle: qs.KernelBundle = .{
    .fn_name_z = gen.dflash2_dyn_conv_v2_s1_lb3_bf16_metal_fn,
    .msl_source = gen.dflash2_dyn_conv_v2_s1_lb3_bf16_metal_msl,
    .math_mode = gen.dflash2_dyn_conv_v2_s1_lb3_bf16_metal_math_mode,
};
pub const dyn_conv_s1_lb4_bundle: qs.KernelBundle = .{
    .fn_name_z = gen.dflash2_dyn_conv_v2_s1_lb4_bf16_metal_fn,
    .msl_source = gen.dflash2_dyn_conv_v2_s1_lb4_bf16_metal_msl,
    .math_mode = gen.dflash2_dyn_conv_v2_s1_lb4_bf16_metal_math_mode,
};
pub const dyn_conv_s1_lb8_bundle: qs.KernelBundle = .{
    .fn_name_z = gen.dflash2_dyn_conv_v2_s1_lb8_bf16_metal_fn,
    .msl_source = gen.dflash2_dyn_conv_v2_s1_lb8_bf16_metal_msl,
    .math_mode = gen.dflash2_dyn_conv_v2_s1_lb8_bf16_metal_math_mode,
};

/// Single-owner selector for DynConv V2: served fixed lengths `{2, 3, 4, 8}` use the fixed-L
/// specialized MapCore bundles (`total_elems` only); other positive `lb_len` use the generic bundle.
pub fn dynConvBundleFor(stage: u32, lb_len: u32) Error!qs.KernelBundle {
    if (stage > 1 or lb_len == 0) return error.InvalidShape;
    if (stage == 0) {
        return switch (lb_len) {
            2 => dyn_conv_s0_lb2_bundle,
            3 => dyn_conv_s0_lb3_bundle,
            4 => dyn_conv_s0_lb4_bundle,
            8 => dyn_conv_s0_lb8_bundle,
            else => dyn_conv_s0_bundle,
        };
    }
    return switch (lb_len) {
        2 => dyn_conv_s1_lb2_bundle,
        3 => dyn_conv_s1_lb3_bundle,
        4 => dyn_conv_s1_lb4_bundle,
        8 => dyn_conv_s1_lb8_bundle,
        else => dyn_conv_s1_bundle,
    };
}
pub const kv_norm_rope_bundle: qs.KernelBundle = .{
    .fn_name_z = gen.dflash2_kv_norm_rope_bf16_metal_fn,
    .msl_source = gen.dflash2_kv_norm_rope_bf16_metal_msl,
    .math_mode = gen.dflash2_kv_norm_rope_bf16_metal_math_mode,
};
pub const kv_norm_rope_ring_bundle: qs.KernelBundle = .{
    .fn_name_z = gen.dflash2_kv_norm_rope_ring_bf16_metal_fn,
    .msl_source = gen.dflash2_kv_norm_rope_ring_bf16_metal_msl,
    .math_mode = gen.dflash2_kv_norm_rope_ring_bf16_metal_math_mode,
};
pub const qkv_norm_rope_bundle: qs.KernelBundle = .{
    .fn_name_z = gen.dflash2_qkv_norm_rope_bf16_metal_fn,
    .msl_source = gen.dflash2_qkv_norm_rope_bf16_metal_msl,
    .math_mode = gen.dflash2_qkv_norm_rope_bf16_metal_math_mode,
};
pub const swiglu_bundle: qs.KernelBundle = .{
    .fn_name_z = gen.dflash2_swiglu_bf16_metal_fn,
    .msl_source = gen.dflash2_swiglu_bf16_metal_msl,
    .math_mode = gen.dflash2_swiglu_bf16_metal_math_mode,
};
pub const attn_part_bundle: qs.KernelBundle = .{
    .fn_name_z = gen.dflash2_attn_part_bf16_metal_fn,
    .msl_source = gen.dflash2_attn_part_bf16_metal_msl,
    .math_mode = gen.dflash2_attn_part_bf16_metal_math_mode,
};
pub const attn_part_sp_bundle: qs.KernelBundle = .{
    .fn_name_z = gen.dflash2_attn_part_sp_bf16_metal_fn,
    .msl_source = gen.dflash2_attn_part_sp_bf16_metal_msl,
    .math_mode = gen.dflash2_attn_part_sp_bf16_metal_math_mode,
};
pub const attn_merge_bundle: qs.KernelBundle = .{
    .fn_name_z = gen.dflash2_attn_merge_bf16_metal_fn,
    .msl_source = gen.dflash2_attn_merge_bf16_metal_msl,
    .math_mode = gen.dflash2_attn_merge_bf16_metal_math_mode,
};
pub const edges_probs_bundle: qs.KernelBundle = .{
    .fn_name_z = gen.dflash2_edges_probs_bf16_metal_fn,
    .msl_source = gen.dflash2_edges_probs_bf16_metal_msl,
    .math_mode = gen.dflash2_edges_probs_bf16_metal_math_mode,
};
pub const scatter_probs_bundle: qs.KernelBundle = .{
    .fn_name_z = gen.dflash2_scatter_probs_f32_metal_fn,
    .msl_source = gen.dflash2_scatter_probs_f32_metal_msl,
    .math_mode = gen.dflash2_scatter_probs_f32_metal_math_mode,
};
pub const sampled_select_bundle: qs.KernelBundle = .{
    .fn_name_z = gen.dflash2_sampled_select_bf16_metal_fn,
    .msl_source = gen.dflash2_sampled_select_bf16_metal_msl,
    .math_mode = gen.dflash2_sampled_select_bf16_metal_math_mode,
};
pub const overlap_verdict_bundle: qs.KernelBundle = .{
    .fn_name_z = gen.dflash2_overlap_verdict_i32_metal_fn,
    .msl_source = gen.dflash2_overlap_verdict_i32_metal_msl,
    .math_mode = gen.dflash2_overlap_verdict_i32_metal_math_mode,
};

fn bufSlot(comptime root: fusion.tree.Root, comptime name: []const u8) u32 {
    const abi = comptime blk: {
        @setEvalBranchQuota(200_000);
        break :blk fusion.params.deriveRootAbiLayout(root, .metal);
    };
    inline for (abi.buffers) |b| {
        if (std.mem.eql(u8, b.name, name)) return b.index;
    }
    @compileError("missing buffer slot: " ++ name);
}

fn paramsSlot(comptime root: fusion.tree.Root) u32 {
    const abi = comptime blk: {
        @setEvalBranchQuota(200_000);
        break :blk fusion.params.deriveRootAbiLayout(root, .metal);
    };
    return abi.params_buffer_index;
}

fn roArg(comptime dt: op_contract.DType) op_contract.ArgContract(Route) {
    return .{
        .role = .buffer_ro,
        .required = true,
        .rank = op_contract.Rank.range(1, 4),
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
        .rank = op_contract.Rank.range(1, 4),
        .dtypes = op_contract.DTypeSet.only(dt),
        .dtype_as = null,
        .layout = .init(.{ .metal = .row_contiguous }),
        .extent = .at_least,
        .in_place_with = null,
    };
}

fn checkPso(pso: qs.Pipeline, bundle: qs.KernelBundle, tg_x: u32) Error!void {
    if (pso.kernel_id != op_contract.kernelId(bundle.fn_name_z)) return error.InvalidKernelId;
    if (pso.simd_width != 32) return error.UnsupportedSimdWidth;
    if (pso.max_tg_threads < tg_x) return error.ThreadgroupTooLarge;
}

fn checkBuf(t: Tensor, dtype: qs.DType, min_bytes: usize, align_bytes: usize) Error!void {
    if (t.dtype != dtype) return error.UnsupportedDtype;
    if (t.byteOffset() % align_bytes != 0) return error.UnalignedBuffer;
    if (t.nbytes() < min_bytes) return error.BufferTooSmall;
}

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

fn makeDummyContract(comptime Arg: type, comptime fn_name: [:0]const u8, comptime args: std.EnumArray(Arg, op_contract.ArgContract(Route))) op_contract.OpContract(Arg, Route, void, void) {
    const Validate = struct {
        fn run(facts: *const op_contract.Facts(Arg), _: void) op_contract.Error!op_contract.Need(Arg, void) {
            var elems: std.EnumArray(Arg, u64) = std.EnumArray(Arg, u64).initFill(0);
            inline for (std.enums.values(Arg)) |tag| {
                const af = facts.get(tag) orelse return error.InvalidShape;
                var n: u64 = 1;
                for (0..af.ndim) |di| n = try op_contract.checkedMulU64(n, try op_contract.checkedPosDimU32(af.shape[di]));
                elems.set(tag, n);
            }
            return .{ .dims = {}, .elems = elems };
        }
    };
    return .{
        .args = args,
        .kernels = .init(.{ .metal = &.{fn_name} }),
        .dims = Validate.run,
    };
}

// ── 1. DynConv V2 (L38 stage=0, L39 stage=1) ──

pub const DynConvSpec = struct { l_len: u32, lb_len: u32, stage: u32 };
const DynConvS0Arg = enum { x, dyn_flat, base, y };
const DynConvS1Arg = enum { x, dyn_flat, base, res, y };
const DYN_CONV_S0_CONTRACT = makeDummyContract(DynConvS0Arg, gen.dflash2_dyn_conv_v2_s0_bf16_metal_fn, .init(.{
    .x = roArg(.bfloat16), .dyn_flat = roArg(.bfloat16), .base = roArg(.bfloat16), .y = woArg(.bfloat16),
}));
const DYN_CONV_S1_CONTRACT = makeDummyContract(DynConvS1Arg, gen.dflash2_dyn_conv_v2_s1_bf16_metal_fn, .init(.{
    .x = roArg(.bfloat16), .dyn_flat = roArg(.bfloat16), .base = roArg(.bfloat16), .res = roArg(.bfloat16), .y = woArg(.bfloat16),
}));
const DYN_CONV_S0_LB2_CONTRACT = makeDummyContract(DynConvS0Arg, gen.dflash2_dyn_conv_v2_s0_lb2_bf16_metal_fn, .init(.{
    .x = roArg(.bfloat16), .dyn_flat = roArg(.bfloat16), .base = roArg(.bfloat16), .y = woArg(.bfloat16),
}));
const DYN_CONV_S0_LB3_CONTRACT = makeDummyContract(DynConvS0Arg, gen.dflash2_dyn_conv_v2_s0_lb3_bf16_metal_fn, .init(.{
    .x = roArg(.bfloat16), .dyn_flat = roArg(.bfloat16), .base = roArg(.bfloat16), .y = woArg(.bfloat16),
}));
const DYN_CONV_S0_LB4_CONTRACT = makeDummyContract(DynConvS0Arg, gen.dflash2_dyn_conv_v2_s0_lb4_bf16_metal_fn, .init(.{
    .x = roArg(.bfloat16), .dyn_flat = roArg(.bfloat16), .base = roArg(.bfloat16), .y = woArg(.bfloat16),
}));
const DYN_CONV_S0_LB8_CONTRACT = makeDummyContract(DynConvS0Arg, gen.dflash2_dyn_conv_v2_s0_lb8_bf16_metal_fn, .init(.{
    .x = roArg(.bfloat16), .dyn_flat = roArg(.bfloat16), .base = roArg(.bfloat16), .y = woArg(.bfloat16),
}));
const DYN_CONV_S1_LB2_CONTRACT = makeDummyContract(DynConvS1Arg, gen.dflash2_dyn_conv_v2_s1_lb2_bf16_metal_fn, .init(.{
    .x = roArg(.bfloat16), .dyn_flat = roArg(.bfloat16), .base = roArg(.bfloat16), .res = roArg(.bfloat16), .y = woArg(.bfloat16),
}));
const DYN_CONV_S1_LB3_CONTRACT = makeDummyContract(DynConvS1Arg, gen.dflash2_dyn_conv_v2_s1_lb3_bf16_metal_fn, .init(.{
    .x = roArg(.bfloat16), .dyn_flat = roArg(.bfloat16), .base = roArg(.bfloat16), .res = roArg(.bfloat16), .y = woArg(.bfloat16),
}));
const DYN_CONV_S1_LB4_CONTRACT = makeDummyContract(DynConvS1Arg, gen.dflash2_dyn_conv_v2_s1_lb4_bf16_metal_fn, .init(.{
    .x = roArg(.bfloat16), .dyn_flat = roArg(.bfloat16), .base = roArg(.bfloat16), .res = roArg(.bfloat16), .y = woArg(.bfloat16),
}));
const DYN_CONV_S1_LB8_CONTRACT = makeDummyContract(DynConvS1Arg, gen.dflash2_dyn_conv_v2_s1_lb8_bf16_metal_fn, .init(.{
    .x = roArg(.bfloat16), .dyn_flat = roArg(.bfloat16), .base = roArg(.bfloat16), .res = roArg(.bfloat16), .y = woArg(.bfloat16),
}));

pub fn validateDynConv(spec: DynConvSpec, x: Tensor, dyn_flat: Tensor, base: Tensor, res_opt: ?Tensor, y: Tensor) Error!void {
    if (spec.stage > 1 or spec.l_len == 0 or spec.lb_len == 0 or spec.l_len % spec.lb_len != 0) return error.InvalidShape;
    _ = std.math.mul(u32, spec.l_len, graphs.SUPPORTED_HIDDEN) catch return error.InvalidShape;
    const h: usize = graphs.SUPPORTED_HIDDEN;
    const ks: usize = graphs.SUPPORTED_CONV_KS;
    const g: usize = graphs.SUPPORTED_CONV_GROUPS;
    const l: usize = spec.l_len;
    const x_bytes = l * h * 2;
    try checkBuf(x, .bfloat16, x_bytes, 2);
    try checkBuf(dyn_flat, .bfloat16, l * 2 * ks * g * 2, 2);
    try checkBuf(base, .bfloat16, 2 * ks * h * 2, 2);
    try checkBuf(y, .bfloat16, x_bytes, 2);
    if (spec.stage == 1) {
        const res = res_opt orelse return error.InvalidShape;
        try checkBuf(res, .bfloat16, x_bytes, 2);
        try checkNoAlias(y, x_bytes, &.{ x, dyn_flat, base, res });
    } else {
        try checkNoAlias(y, x_bytes, &.{ x, dyn_flat, base });
    }
}

pub fn encodeDynConvWithPso(enc: *qs.Encoder, pso: qs.Pipeline, spec: DynConvSpec, x: Tensor, dyn_flat: Tensor, base: Tensor, res_opt: ?Tensor, y: Tensor) Error!void {
    try validateDynConv(spec, x, dyn_flat, base, res_opt, y);
    const bundle = try dynConvBundleFor(spec.stage, spec.lb_len);
    try checkPso(pso, bundle, 256);
    const total: u32 = std.math.mul(u32, spec.l_len, graphs.SUPPORTED_HIDDEN) catch return error.InvalidShape;
    const gx: u32 = (total + 255) / 256;
    if (spec.stage == 0) {
        const facts: op_contract.Facts(DynConvS0Arg) = .init(.{ .x = x.facts(), .dyn_flat = dyn_flat.facts(), .base = base.facts(), .y = y.facts() });
        const v = switch (spec.lb_len) {
            2 => try op_contract.validate(&DYN_CONV_S0_LB2_CONTRACT, .metal, &facts, {}),
            3 => try op_contract.validate(&DYN_CONV_S0_LB3_CONTRACT, .metal, &facts, {}),
            4 => try op_contract.validate(&DYN_CONV_S0_LB4_CONTRACT, .metal, &facts, {}),
            8 => try op_contract.validate(&DYN_CONV_S0_LB8_CONTRACT, .metal, &facts, {}),
            else => try op_contract.validate(&DYN_CONV_S0_CONTRACT, .metal, &facts, {}),
        };
        const root = graphs.graph_dflash2_dyn_conv_v2_s0_bf16.single;
        const fixed_root = graphs.graph_dflash2_dyn_conv_v2_s0_lb2_bf16.single;
        comptime {
            for ([_]fusion.tree.Graph{
                graphs.graph_dflash2_dyn_conv_v2_s0_lb2_bf16,
                graphs.graph_dflash2_dyn_conv_v2_s0_lb3_bf16,
                graphs.graph_dflash2_dyn_conv_v2_s0_lb4_bf16,
                graphs.graph_dflash2_dyn_conv_v2_s0_lb8_bf16,
            }) |fg| {
                if (bufSlot(fg.single, "x") != bufSlot(root, "x") or
                    bufSlot(fg.single, "dyn_flat") != bufSlot(root, "dyn_flat") or
                    bufSlot(fg.single, "base") != bufSlot(root, "base") or
                    bufSlot(fg.single, "act") != bufSlot(root, "act") or
                    paramsSlot(fg.single) != paramsSlot(fixed_root))
                    @compileError("fixed-length dyn_conv s0 buffer/params slots diverged");
            }
        }
        try enc.bindPipeline(v.ticket(), pso);
        try enc.setTensorReadOnly(x, comptime bufSlot(root, "x"));
        try enc.setTensorReadOnly(dyn_flat, comptime bufSlot(root, "dyn_flat"));
        try enc.setTensorReadOnly(base, comptime bufSlot(root, "base"));
        try enc.setTensor(y, comptime bufSlot(root, "act"));
        switch (spec.lb_len) {
            2, 3, 4, 8 => {
                const p: DynConvFixedParams = .{ .total_elems = total };
                try enc.setValue(DynConvFixedParams, &p, comptime paramsSlot(fixed_root));
            },
            else => {
                const p: DynConvParams = .{ .total_elems = total, .lb_len = spec.lb_len };
                try enc.setValue(DynConvParams, &p, comptime paramsSlot(root));
            },
        }
        try enc.launchThreadgroups(v.ticket(), .{ gx, 1, 1 }, .{ 256, 1, 1 });
    } else {
        const res = res_opt.?;
        const facts: op_contract.Facts(DynConvS1Arg) = .init(.{ .x = x.facts(), .dyn_flat = dyn_flat.facts(), .base = base.facts(), .res = res.facts(), .y = y.facts() });
        const v = switch (spec.lb_len) {
            2 => try op_contract.validate(&DYN_CONV_S1_LB2_CONTRACT, .metal, &facts, {}),
            3 => try op_contract.validate(&DYN_CONV_S1_LB3_CONTRACT, .metal, &facts, {}),
            4 => try op_contract.validate(&DYN_CONV_S1_LB4_CONTRACT, .metal, &facts, {}),
            8 => try op_contract.validate(&DYN_CONV_S1_LB8_CONTRACT, .metal, &facts, {}),
            else => try op_contract.validate(&DYN_CONV_S1_CONTRACT, .metal, &facts, {}),
        };
        const root = graphs.graph_dflash2_dyn_conv_v2_s1_bf16.single;
        const fixed_root = graphs.graph_dflash2_dyn_conv_v2_s1_lb2_bf16.single;
        comptime {
            for ([_]fusion.tree.Graph{
                graphs.graph_dflash2_dyn_conv_v2_s1_lb2_bf16,
                graphs.graph_dflash2_dyn_conv_v2_s1_lb3_bf16,
                graphs.graph_dflash2_dyn_conv_v2_s1_lb4_bf16,
                graphs.graph_dflash2_dyn_conv_v2_s1_lb8_bf16,
            }) |fg| {
                if (bufSlot(fg.single, "x") != bufSlot(root, "x") or
                    bufSlot(fg.single, "dyn_flat") != bufSlot(root, "dyn_flat") or
                    bufSlot(fg.single, "base") != bufSlot(root, "base") or
                    bufSlot(fg.single, "res") != bufSlot(root, "res") or
                    bufSlot(fg.single, "act") != bufSlot(root, "act") or
                    paramsSlot(fg.single) != paramsSlot(fixed_root))
                    @compileError("fixed-length dyn_conv s1 buffer/params slots diverged");
            }
        }
        try enc.bindPipeline(v.ticket(), pso);
        try enc.setTensorReadOnly(x, comptime bufSlot(root, "x"));
        try enc.setTensorReadOnly(dyn_flat, comptime bufSlot(root, "dyn_flat"));
        try enc.setTensorReadOnly(base, comptime bufSlot(root, "base"));
        try enc.setTensorReadOnly(res, comptime bufSlot(root, "res"));
        try enc.setTensor(y, comptime bufSlot(root, "act"));
        switch (spec.lb_len) {
            2, 3, 4, 8 => {
                const p: DynConvFixedParams = .{ .total_elems = total };
                try enc.setValue(DynConvFixedParams, &p, comptime paramsSlot(fixed_root));
            },
            else => {
                const p: DynConvParams = .{ .total_elems = total, .lb_len = spec.lb_len };
                try enc.setValue(DynConvParams, &p, comptime paramsSlot(root));
            },
        }
        try enc.launchThreadgroups(v.ticket(), .{ gx, 1, 1 }, .{ 256, 1, 1 });
    }
}

// ── 2. KV Norm+RoPE (L24) ──

pub const KvNormRopeSpec = struct { b_len: u32, eps: f32, rope_theta: f32 };
const KvNormRopeArg = enum { kv, k_norm, pos_arr, k_out, v_out };
const KV_NORM_ROPE_CONTRACT = makeDummyContract(KvNormRopeArg, gen.dflash2_kv_norm_rope_bf16_metal_fn, .init(.{
    .kv = roArg(.bfloat16), .k_norm = roArg(.bfloat16), .pos_arr = roArg(.int32), .k_out = woArg(.bfloat16), .v_out = woArg(.bfloat16),
}));

pub fn validateKvNormRope(spec: KvNormRopeSpec, kv: Tensor, k_norm: Tensor, pos_arr: Tensor, k_out: Tensor, v_out: Tensor) Error!void {
    if (spec.b_len == 0 or !std.math.isFinite(spec.eps) or spec.eps < 0.0 or !std.math.isFinite(spec.rope_theta) or spec.rope_theta <= 0.0) return error.InvalidShape;
    const b: usize = spec.b_len;
    const hkv: usize = graphs.SUPPORTED_HKV;
    const d: usize = graphs.SUPPORTED_HEAD_DIM;
    const out_bytes = hkv * b * d * 2;
    try checkBuf(kv, .bfloat16, b * 2 * hkv * d * 2, 2);
    try checkBuf(k_norm, .bfloat16, d * 2, 2);
    try checkBuf(pos_arr, .int32, 2 * 4, 4);
    try checkBuf(k_out, .bfloat16, out_bytes, 2);
    try checkBuf(v_out, .bfloat16, out_bytes, 2);
    try checkNoAlias(k_out, out_bytes, &.{ kv, k_norm, pos_arr, v_out });
    try checkNoAlias(v_out, out_bytes, &.{ kv, k_norm, pos_arr, k_out });
}

pub fn encodeKvNormRopeWithPso(enc: *qs.Encoder, pso: qs.Pipeline, spec: KvNormRopeSpec, kv: Tensor, k_norm: Tensor, pos_arr: Tensor, k_out: Tensor, v_out: Tensor) Error!void {
    try validateKvNormRope(spec, kv, k_norm, pos_arr, k_out, v_out);
    try checkPso(pso, kv_norm_rope_bundle, 32);
    const facts: op_contract.Facts(KvNormRopeArg) = .init(.{ .kv = kv.facts(), .k_norm = k_norm.facts(), .pos_arr = pos_arr.facts(), .k_out = k_out.facts(), .v_out = v_out.facts() });
    const v = try op_contract.validate(&KV_NORM_ROPE_CONTRACT, .metal, &facts, {});
    const log_theta: f32 = @floatCast(@log(@as(f64, spec.rope_theta)));
    const p: KvNormRopeParams = .{ .eps_bits = @bitCast(spec.eps), .log_theta_bits = @bitCast(log_theta) };
    const root = graphs.graph_dflash2_kv_norm_rope_bf16.single;
    try enc.bindPipeline(v.ticket(), pso);
    try enc.setTensorReadOnly(kv, comptime bufSlot(root, "kv"));
    try enc.setTensorReadOnly(k_norm, comptime bufSlot(root, "k_norm"));
    try enc.setTensorReadOnly(pos_arr, comptime bufSlot(root, "pos_arr"));
    try enc.setTensor(k_out, comptime bufSlot(root, "k_out"));
    try enc.setTensor(v_out, comptime bufSlot(root, "v_out"));
    try enc.setValue(KvNormRopeParams, &p, comptime paramsSlot(root));
    try enc.launchThreadgroups(v.ticket(), .{ 1, spec.b_len, 2 * graphs.SUPPORTED_HKV }, .{ 32, 1, 1 });
}

// ── 2b. KV Norm+RoPE Circular Ring Store (writes directly into k_ring/v_ring [HKV, ring_cap, 128]) ──

pub const KvNormRopeRingSpec = struct {
    b_len: u32,
    write_start: u32,
    ring_cap: u32,
    eps: f32,
    rope_theta: f32,
};
const KvNormRopeRingArg = enum { kv, k_norm, pos_arr, k_ring, v_ring };
const KV_NORM_ROPE_RING_CONTRACT = makeDummyContract(KvNormRopeRingArg, gen.dflash2_kv_norm_rope_ring_bf16_metal_fn, .init(.{
    .kv = roArg(.bfloat16), .k_norm = roArg(.bfloat16), .pos_arr = roArg(.int32), .k_ring = woArg(.bfloat16), .v_ring = woArg(.bfloat16),
}));

comptime {
    const ring_root = graphs.graph_dflash2_kv_norm_rope_ring_bf16.single;
    if (bufSlot(ring_root, "kv") != 0 or
        bufSlot(ring_root, "k_norm") != 1 or
        bufSlot(ring_root, "pos_arr") != 2 or
        bufSlot(ring_root, "k_ring") != 3 or
        bufSlot(ring_root, "v_ring") != 4 or
        paramsSlot(ring_root) != 5)
    {
        @compileError("unexpected ABI slots for dflash2_kv_norm_rope_ring_bf16");
    }
}

pub fn validateKvNormRopeRing(spec: KvNormRopeRingSpec, kv: Tensor, k_norm: Tensor, pos_arr: Tensor, k_ring: Tensor, v_ring: Tensor) Error!void {
    const max_i32: u32 = @intCast(std.math.maxInt(i32));
    if (spec.b_len == 0 or spec.ring_cap == 0 or spec.ring_cap > max_i32 or
        spec.b_len > spec.ring_cap or spec.write_start >= spec.ring_cap or
        !std.math.isFinite(spec.eps) or spec.eps < 0.0 or
        !std.math.isFinite(spec.rope_theta) or spec.rope_theta <= 0.0)
    {
        return error.InvalidShape;
    }
    const b: usize = spec.b_len;
    const cap: usize = spec.ring_cap;
    const hkv: usize = graphs.SUPPORTED_HKV;
    const d: usize = graphs.SUPPORTED_HEAD_DIM;
    const kv_bytes = std.math.mul(usize, b, 2 * hkv * d * 2) catch return error.InvalidShape;
    const ring_bytes = std.math.mul(usize, cap, hkv * d * 2) catch return error.InvalidShape;
    try checkBuf(kv, .bfloat16, kv_bytes, 2);
    try checkBuf(k_norm, .bfloat16, d * 2, 2);
    try checkBuf(pos_arr, .int32, 2 * 4, 4);
    try checkBuf(k_ring, .bfloat16, ring_bytes, 2);
    try checkBuf(v_ring, .bfloat16, ring_bytes, 2);
    try checkNoAlias(k_ring, ring_bytes, &.{ kv, k_norm, pos_arr, v_ring });
    try checkNoAlias(v_ring, ring_bytes, &.{ kv, k_norm, pos_arr, k_ring });
}

pub fn encodeKvNormRopeRingWithPso(enc: *qs.Encoder, pso: qs.Pipeline, spec: KvNormRopeRingSpec, kv: Tensor, k_norm: Tensor, pos_arr: Tensor, k_ring: Tensor, v_ring: Tensor) Error!void {
    try validateKvNormRopeRing(spec, kv, k_norm, pos_arr, k_ring, v_ring);
    try checkPso(pso, kv_norm_rope_ring_bundle, 32);
    const facts: op_contract.Facts(KvNormRopeRingArg) = .init(.{
        .kv = kv.facts(),
        .k_norm = k_norm.facts(),
        .pos_arr = pos_arr.facts(),
        .k_ring = k_ring.facts(),
        .v_ring = v_ring.facts(),
    });
    const v = try op_contract.validate(&KV_NORM_ROPE_RING_CONTRACT, .metal, &facts, {});
    const log_theta: f32 = @floatCast(@log(@as(f64, spec.rope_theta)));
    const p: KvNormRopeRingParams = .{
        .eps_bits = @bitCast(spec.eps),
        .log_theta_bits = @bitCast(log_theta),
        .write_start = spec.write_start,
        .ring_cap = spec.ring_cap,
    };
    const root = graphs.graph_dflash2_kv_norm_rope_ring_bf16.single;
    try enc.bindPipeline(v.ticket(), pso);
    try enc.setTensorReadOnly(kv, comptime bufSlot(root, "kv"));
    try enc.setTensorReadOnly(k_norm, comptime bufSlot(root, "k_norm"));
    try enc.setTensorReadOnly(pos_arr, comptime bufSlot(root, "pos_arr"));
    try enc.setTensor(k_ring, comptime bufSlot(root, "k_ring"));
    try enc.setTensor(v_ring, comptime bufSlot(root, "v_ring"));
    try enc.setValue(KvNormRopeRingParams, &p, comptime paramsSlot(root));
    try enc.launchThreadgroups(v.ticket(), .{ 1, spec.b_len, 2 * graphs.SUPPORTED_HKV }, .{ 32, 1, 1 });
}

// ── 3. QKV Norm+RoPE (L65) ──

pub const QkvNormRopeSpec = struct { q_len: u32, eps: f32, rope_theta: f32 };
const QkvNormRopeArg = enum { qkv, q_norm, k_norm, pos_arr, q_out, k_out, v_out };
const QKV_NORM_ROPE_CONTRACT = makeDummyContract(QkvNormRopeArg, gen.dflash2_qkv_norm_rope_bf16_metal_fn, .init(.{
    .qkv = roArg(.bfloat16), .q_norm = roArg(.bfloat16), .k_norm = roArg(.bfloat16), .pos_arr = roArg(.int32),
    .q_out = woArg(.bfloat16), .k_out = woArg(.bfloat16), .v_out = woArg(.bfloat16),
}));

pub fn validateQkvNormRope(spec: QkvNormRopeSpec, qkv: Tensor, q_norm: Tensor, k_norm: Tensor, pos_arr: Tensor, q_out: Tensor, k_out: Tensor, v_out: Tensor) Error!void {
    if (spec.q_len == 0 or !std.math.isFinite(spec.eps) or spec.eps < 0.0 or !std.math.isFinite(spec.rope_theta) or spec.rope_theta <= 0.0) return error.InvalidShape;
    const ql: usize = spec.q_len;
    const hq: usize = graphs.SUPPORTED_HQ;
    const hkv: usize = graphs.SUPPORTED_HKV;
    const d: usize = graphs.SUPPORTED_HEAD_DIM;
    const q_bytes = hq * ql * d * 2;
    const kv_bytes = hkv * ql * d * 2;
    try checkBuf(qkv, .bfloat16, ql * (hq + 2 * hkv) * d * 2, 2);
    try checkBuf(q_norm, .bfloat16, d * 2, 2);
    try checkBuf(k_norm, .bfloat16, d * 2, 2);
    try checkBuf(pos_arr, .int32, 4, 4);
    try checkBuf(q_out, .bfloat16, q_bytes, 2);
    try checkBuf(k_out, .bfloat16, kv_bytes, 2);
    try checkBuf(v_out, .bfloat16, kv_bytes, 2);
    try checkNoAlias(q_out, q_bytes, &.{ qkv, q_norm, k_norm, pos_arr, k_out, v_out });
    try checkNoAlias(k_out, kv_bytes, &.{ qkv, q_norm, k_norm, pos_arr, q_out, v_out });
    try checkNoAlias(v_out, kv_bytes, &.{ qkv, q_norm, k_norm, pos_arr, q_out, k_out });
}

pub fn encodeQkvNormRopeWithPso(enc: *qs.Encoder, pso: qs.Pipeline, spec: QkvNormRopeSpec, qkv: Tensor, q_norm: Tensor, k_norm: Tensor, pos_arr: Tensor, q_out: Tensor, k_out: Tensor, v_out: Tensor) Error!void {
    try validateQkvNormRope(spec, qkv, q_norm, k_norm, pos_arr, q_out, k_out, v_out);
    try checkPso(pso, qkv_norm_rope_bundle, 32);
    const facts: op_contract.Facts(QkvNormRopeArg) = .init(.{ .qkv = qkv.facts(), .q_norm = q_norm.facts(), .k_norm = k_norm.facts(), .pos_arr = pos_arr.facts(), .q_out = q_out.facts(), .k_out = k_out.facts(), .v_out = v_out.facts() });
    const v = try op_contract.validate(&QKV_NORM_ROPE_CONTRACT, .metal, &facts, {});
    const log_theta: f32 = @floatCast(@log(@as(f64, spec.rope_theta)));
    const p: QkvNormRopeParams = .{
        .hq = graphs.SUPPORTED_HQ,
        .hkv = graphs.SUPPORTED_HKV,
        .seq_len = spec.q_len,
        .head_dim = graphs.SUPPORTED_HEAD_DIM,
        .pos_is_array = 0,
        .trad = 0,
        .eps = spec.eps,
        .log_theta = log_theta,
    };
    const root = graphs.graph_dflash2_qkv_norm_rope_bf16.single;
    try enc.bindPipeline(v.ticket(), pso);
    try enc.setTensorReadOnly(q_norm, comptime bufSlot(root, "q_norm"));
    try enc.setTensorReadOnly(k_norm, comptime bufSlot(root, "k_norm"));
    try enc.setTensorReadOnly(pos_arr, comptime bufSlot(root, "pos_arr"));
    try enc.setTensorReadOnly(qkv, comptime bufSlot(root, "packed_in"));
    try enc.setTensor(q_out, comptime bufSlot(root, "q_out"));
    try enc.setTensor(k_out, comptime bufSlot(root, "k_out"));
    try enc.setTensor(v_out, comptime bufSlot(root, "v_out"));
    try enc.setValue(QkvNormRopeParams, &p, comptime paramsSlot(root));
    try enc.launchThreadgroups(v.ticket(), .{ 1, spec.q_len, graphs.SUPPORTED_HQ + 2 * graphs.SUPPORTED_HKV }, .{ 32, 1, 1 });
}

// ── 4. Fused SwiGLU (L66) on shared qs_cores::MapCore + drf04_hooks ──

const SwigluArg = enum { gu, act };
const SWIGLU_CONTRACT = makeDummyContract(SwigluArg, gen.dflash2_swiglu_bf16_metal_fn, .init(.{ .gu = roArg(.bfloat16), .act = woArg(.bfloat16) }));

pub fn validateSwiglu(b_len: u32, gu: Tensor, act: Tensor) Error!void {
    if (b_len == 0) return error.InvalidShape;
    _ = std.math.mul(u32, b_len, graphs.SUPPORTED_INTER) catch return error.InvalidShape;
    const inter: usize = graphs.SUPPORTED_INTER;
    const act_bytes = @as(usize, b_len) * inter * 2;
    try checkBuf(gu, .bfloat16, @as(usize, b_len) * 2 * inter * 2, 2);
    try checkBuf(act, .bfloat16, act_bytes, 2);
    try checkNoAlias(act, act_bytes, &.{gu});
}

pub fn encodeSwigluWithPso(enc: *qs.Encoder, pso: qs.Pipeline, b_len: u32, gu: Tensor, act: Tensor) Error!void {
    try validateSwiglu(b_len, gu, act);
    try checkPso(pso, swiglu_bundle, 256);
    const facts: op_contract.Facts(SwigluArg) = .init(.{ .gu = gu.facts(), .act = act.facts() });
    const v = try op_contract.validate(&SWIGLU_CONTRACT, .metal, &facts, {});
    const total: u32 = std.math.mul(u32, b_len, graphs.SUPPORTED_INTER) catch return error.InvalidShape;
    const p: SwigluParams = .{ .total_elems = total, .inter = graphs.SUPPORTED_INTER };
    const root = graphs.graph_dflash2_swiglu_bf16.single;
    try enc.bindPipeline(v.ticket(), pso);
    try enc.setTensorReadOnly(gu, comptime bufSlot(root, "gu"));
    try enc.setTensor(act, comptime bufSlot(root, "act"));
    try enc.setValue(SwigluParams, &p, comptime paramsSlot(root));
    try enc.launchThreadgroups(v.ticket(), .{ (total + 255) / 256, 1, 1 }, .{ 256, 1, 1 });
}

// ── 5. Split-K Attention Part (L64 + Single-Pass) & Merge (L63) ──

pub const AttnPartSpec = struct { q_len: u32, cap: u32, splits: u32, is_causal: bool };
const AttnPartArg = enum { q, kb, vb, k_ctx, v_ctx, meta, part, ml };
const AttnPartSpArg = enum { q, kb, vb, k_ctx, v_ctx, meta, out };
const AttnMergeArg = enum { part, ml, out };

const ATTN_PART_CONTRACT = makeDummyContract(AttnPartArg, gen.dflash2_attn_part_bf16_metal_fn, .init(.{
    .q = roArg(.bfloat16), .kb = roArg(.bfloat16), .vb = roArg(.bfloat16), .k_ctx = roArg(.bfloat16),
    .v_ctx = roArg(.bfloat16), .meta = roArg(.int32), .part = woArg(.float32), .ml = woArg(.float32),
}));
const ATTN_PART_SP_CONTRACT = makeDummyContract(AttnPartSpArg, gen.dflash2_attn_part_sp_bf16_metal_fn, .init(.{
    .q = roArg(.bfloat16), .kb = roArg(.bfloat16), .vb = roArg(.bfloat16), .k_ctx = roArg(.bfloat16),
    .v_ctx = roArg(.bfloat16), .meta = roArg(.int32), .out = woArg(.bfloat16),
}));
const ATTN_MERGE_CONTRACT = makeDummyContract(AttnMergeArg, gen.dflash2_attn_merge_bf16_metal_fn, .init(.{
    .part = roArg(.float32), .ml = roArg(.float32), .out = woArg(.bfloat16),
}));

pub fn validateAttnPart(spec: AttnPartSpec, q: Tensor, kb: Tensor, vb: Tensor, k_ctx: Tensor, v_ctx: Tensor, meta: Tensor, part: Tensor, ml: Tensor) Error!void {
    if (spec.q_len == 0 or spec.q_len > graphs.SUPPORTED_ATTN_MAX_Q_LEN or spec.cap == 0 or !spec.is_causal) return error.InvalidShape;
    if (spec.splits == 0) return error.InvalidSplits;
    const hq: usize = graphs.SUPPORTED_HQ;
    const hkv: usize = graphs.SUPPORTED_HKV;
    const d: usize = graphs.SUPPORTED_HEAD_DIM;
    const ql: usize = spec.q_len;
    const rows = ql * hq;
    const part_bytes = @as(usize, spec.splits) * rows * d * 4;
    const ml_bytes = @as(usize, spec.splits) * rows * 2 * 4;
    try checkBuf(q, .bfloat16, hq * ql * d * 2, 2);
    try checkBuf(kb, .bfloat16, hkv * ql * d * 2, 8);
    try checkBuf(vb, .bfloat16, hkv * ql * d * 2, 8);
    try checkBuf(k_ctx, .bfloat16, hkv * @as(usize, spec.cap) * d * 2, 8);
    try checkBuf(v_ctx, .bfloat16, hkv * @as(usize, spec.cap) * d * 2, 8);
    try checkBuf(meta, .int32, 5 * 4, 4);
    try checkBuf(part, .float32, part_bytes, 4);
    try checkBuf(ml, .float32, ml_bytes, 4);
    try checkNoAlias(part, part_bytes, &.{ q, kb, vb, k_ctx, v_ctx, meta, ml });
    try checkNoAlias(ml, ml_bytes, &.{ q, kb, vb, k_ctx, v_ctx, meta, part });
}

pub fn encodeAttnPartWithPso(enc: *qs.Encoder, pso: qs.Pipeline, spec: AttnPartSpec, q: Tensor, kb: Tensor, vb: Tensor, k_ctx: Tensor, v_ctx: Tensor, meta: Tensor, part: Tensor, ml: Tensor) Error!void {
    try validateAttnPart(spec, q, kb, vb, k_ctx, v_ctx, meta, part, ml);
    try checkPso(pso, attn_part_bundle, 256);
    const facts: op_contract.Facts(AttnPartArg) = .init(.{ .q = q.facts(), .kb = kb.facts(), .vb = vb.facts(), .k_ctx = k_ctx.facts(), .v_ctx = v_ctx.facts(), .meta = meta.facts(), .part = part.facts(), .ml = ml.facts() });
    const v = try op_contract.validate(&ATTN_PART_CONTRACT, .metal, &facts, {});
    const p: AttnPartParams = .{ .q_len = spec.q_len, .is_causal = @intFromBool(spec.is_causal) };
    const root = graphs.graph_dflash2_attn_part_bf16.single;
    try enc.bindPipeline(v.ticket(), pso);
    try enc.setTensorReadOnly(q, comptime bufSlot(root, "q"));
    try enc.setTensorReadOnly(kb, comptime bufSlot(root, "kb"));
    try enc.setTensorReadOnly(vb, comptime bufSlot(root, "vb"));
    try enc.setTensorReadOnly(k_ctx, comptime bufSlot(root, "k_ctx"));
    try enc.setTensorReadOnly(v_ctx, comptime bufSlot(root, "v_ctx"));
    try enc.setTensorReadOnly(meta, comptime bufSlot(root, "meta"));
    try enc.setTensor(part, comptime bufSlot(root, "part"));
    try enc.setTensor(ml, comptime bufSlot(root, "ml"));
    try enc.setValue(AttnPartParams, &p, comptime paramsSlot(root));
    try enc.launchThreadgroups(v.ticket(), .{ spec.splits, graphs.SUPPORTED_HKV, 1 }, .{ 256, 1, 1 });
}

pub fn validateAttnPartSp(spec: AttnPartSpec, q: Tensor, kb: Tensor, vb: Tensor, k_ctx: Tensor, v_ctx: Tensor, meta: Tensor, out: Tensor) Error!void {
    if (spec.q_len == 0 or spec.q_len > graphs.SUPPORTED_ATTN_MAX_Q_LEN or spec.cap == 0 or !spec.is_causal) return error.InvalidShape;
    if (spec.splits != 1) return error.InvalidSplits;
    const hq: usize = graphs.SUPPORTED_HQ;
    const hkv: usize = graphs.SUPPORTED_HKV;
    const d: usize = graphs.SUPPORTED_HEAD_DIM;
    const ql: usize = spec.q_len;
    const out_bytes = ql * hq * d * 2;
    try checkBuf(q, .bfloat16, hq * ql * d * 2, 2);
    try checkBuf(kb, .bfloat16, hkv * ql * d * 2, 8);
    try checkBuf(vb, .bfloat16, hkv * ql * d * 2, 8);
    try checkBuf(k_ctx, .bfloat16, hkv * @as(usize, spec.cap) * d * 2, 8);
    try checkBuf(v_ctx, .bfloat16, hkv * @as(usize, spec.cap) * d * 2, 8);
    try checkBuf(meta, .int32, 5 * 4, 4);
    try checkBuf(out, .bfloat16, out_bytes, 2);
    try checkNoAlias(out, out_bytes, &.{ q, kb, vb, k_ctx, v_ctx, meta });
}

pub fn encodeAttnPartSpWithPso(enc: *qs.Encoder, pso: qs.Pipeline, spec: AttnPartSpec, q: Tensor, kb: Tensor, vb: Tensor, k_ctx: Tensor, v_ctx: Tensor, meta: Tensor, out: Tensor) Error!void {
    try validateAttnPartSp(spec, q, kb, vb, k_ctx, v_ctx, meta, out);
    try checkPso(pso, attn_part_sp_bundle, 256);
    const facts: op_contract.Facts(AttnPartSpArg) = .init(.{ .q = q.facts(), .kb = kb.facts(), .vb = vb.facts(), .k_ctx = k_ctx.facts(), .v_ctx = v_ctx.facts(), .meta = meta.facts(), .out = out.facts() });
    const v = try op_contract.validate(&ATTN_PART_SP_CONTRACT, .metal, &facts, {});
    const p: AttnPartParams = .{ .q_len = spec.q_len, .is_causal = @intFromBool(spec.is_causal) };
    const root = graphs.graph_dflash2_attn_part_sp_bf16.single;
    try enc.bindPipeline(v.ticket(), pso);
    try enc.setTensorReadOnly(q, comptime bufSlot(root, "q"));
    try enc.setTensorReadOnly(kb, comptime bufSlot(root, "kb"));
    try enc.setTensorReadOnly(vb, comptime bufSlot(root, "vb"));
    try enc.setTensorReadOnly(k_ctx, comptime bufSlot(root, "k_ctx"));
    try enc.setTensorReadOnly(v_ctx, comptime bufSlot(root, "v_ctx"));
    try enc.setTensorReadOnly(meta, comptime bufSlot(root, "meta"));
    try enc.setTensor(out, comptime bufSlot(root, "out"));
    try enc.setValue(AttnPartParams, &p, comptime paramsSlot(root));
    try enc.launchThreadgroups(v.ticket(), .{ 1, graphs.SUPPORTED_HKV, 1 }, .{ 256, 1, 1 });
}

pub const AttnMergeSpec = struct { splits: u32, rows: u32 };

pub fn validateAttnMerge(spec: AttnMergeSpec, part: Tensor, ml: Tensor, out: Tensor) Error!void {
    if (spec.splits == 0) return error.InvalidSplits;
    if (spec.rows == 0) return error.InvalidShape;
    _ = std.math.mul(u32, spec.rows, graphs.SUPPORTED_HEAD_DIM) catch return error.InvalidShape;
    const d: usize = graphs.SUPPORTED_HEAD_DIM;
    const out_bytes = @as(usize, spec.rows) * d * 2;
    try checkBuf(part, .float32, @as(usize, spec.splits) * @as(usize, spec.rows) * d * 4, 4);
    try checkBuf(ml, .float32, @as(usize, spec.splits) * @as(usize, spec.rows) * 2 * 4, 4);
    try checkBuf(out, .bfloat16, out_bytes, 2);
    try checkNoAlias(out, out_bytes, &.{ part, ml });
}

pub fn encodeAttnMergeWithPso(enc: *qs.Encoder, pso: qs.Pipeline, spec: AttnMergeSpec, part: Tensor, ml: Tensor, out: Tensor) Error!void {
    try validateAttnMerge(spec, part, ml, out);
    try checkPso(pso, attn_merge_bundle, 128);
    const facts: op_contract.Facts(AttnMergeArg) = .init(.{ .part = part.facts(), .ml = ml.facts(), .out = out.facts() });
    const v = try op_contract.validate(&ATTN_MERGE_CONTRACT, .metal, &facts, {});
    const total: u32 = std.math.mul(u32, spec.rows, graphs.SUPPORTED_HEAD_DIM) catch return error.InvalidShape;
    const p: AttnMergeParams = .{ .total_elems = total, .splits = spec.splits, .rows = spec.rows };
    const root = graphs.graph_dflash2_attn_merge_bf16.single;
    try enc.bindPipeline(v.ticket(), pso);
    try enc.setTensorReadOnly(part, comptime bufSlot(root, "part"));
    try enc.setTensorReadOnly(ml, comptime bufSlot(root, "ml"));
    try enc.setTensor(out, comptime bufSlot(root, "act"));
    try enc.setValue(AttnMergeParams, &p, comptime paramsSlot(root));
    try enc.launchThreadgroups(v.ticket(), .{ spec.rows, 1, 1 }, .{ 128, 1, 1 });
}

// ── 6. Selector: Edges Probs (L117), Scatter Probs (L172), Sampled Select (L174) ──

pub const EdgesProbsSpec = struct { r: u32, k_sel: u32, vocab_size: u32, true_mass: bool };
const EdgesProbsArg = enum { cands, unary, hp, pred, succ, anchor, probs };
const EDGES_PROBS_CONTRACT = makeDummyContract(EdgesProbsArg, gen.dflash2_edges_probs_bf16_metal_fn, .init(.{
    .cands = roArg(.int32), .unary = roArg(.float32), .hp = roArg(.bfloat16), .pred = roArg(.bfloat16),
    .succ = roArg(.bfloat16), .anchor = roArg(.int32), .probs = woArg(.float32),
}));

pub fn validateEdgesProbs(spec: EdgesProbsSpec, cands: Tensor, unary: Tensor, hp: Tensor, pred: Tensor, succ: Tensor, anchor: Tensor, probs: Tensor) Error!void {
    if (spec.r == 0 or spec.k_sel == 0 or spec.k_sel > graphs.SUPPORTED_SELECTOR_MAX_K) return error.InvalidSelectorTopK;
    if (spec.vocab_size == 0) return error.InvalidShape;
    const rank: usize = graphs.SUPPORTED_SELECTOR_RANK;
    const rk = @as(usize, spec.r) * @as(usize, spec.k_sel);
    const cb_bytes = @as(usize, spec.vocab_size) * rank * 2;
    const probs_bytes = rk * @as(usize, spec.k_sel) * 4;
    try checkBuf(cands, .int32, rk * 4, 4);
    try checkBuf(unary, .float32, rk * 4, 4);
    try checkBuf(hp, .bfloat16, @as(usize, spec.r) * rank * 2, 2);
    try checkBuf(pred, .bfloat16, cb_bytes, 2);
    try checkBuf(succ, .bfloat16, cb_bytes, 2);
    try checkBuf(anchor, .int32, 4, 4);
    try checkBuf(probs, .float32, probs_bytes, 4);
    try checkNoAlias(probs, probs_bytes, &.{ cands, unary, hp, pred, succ, anchor });
}

pub fn encodeEdgesProbsWithPso(enc: *qs.Encoder, pso: qs.Pipeline, spec: EdgesProbsSpec, cands: Tensor, unary: Tensor, hp: Tensor, pred: Tensor, succ: Tensor, anchor: Tensor, probs: Tensor) Error!void {
    try validateEdgesProbs(spec, cands, unary, hp, pred, succ, anchor, probs);
    try checkPso(pso, edges_probs_bundle, 32);
    const facts: op_contract.Facts(EdgesProbsArg) = .init(.{ .cands = cands.facts(), .unary = unary.facts(), .hp = hp.facts(), .pred = pred.facts(), .succ = succ.facts(), .anchor = anchor.facts(), .probs = probs.facts() });
    const v = try op_contract.validate(&EDGES_PROBS_CONTRACT, .metal, &facts, {});
    const p: EdgesProbsParams = .{ .k_sel = spec.k_sel, .true_mass = @intFromBool(spec.true_mass), .vocab_size = spec.vocab_size };
    const root = graphs.graph_dflash2_edges_probs_bf16.single;
    try enc.bindPipeline(v.ticket(), pso);
    try enc.setTensorReadOnly(cands, comptime bufSlot(root, "cands"));
    try enc.setTensorReadOnly(unary, comptime bufSlot(root, "unary"));
    try enc.setTensorReadOnly(hp, comptime bufSlot(root, "hp"));
    try enc.setTensorReadOnly(pred, comptime bufSlot(root, "pred"));
    try enc.setTensorReadOnly(succ, comptime bufSlot(root, "succ"));
    try enc.setTensorReadOnly(anchor, comptime bufSlot(root, "anchor"));
    try enc.setTensor(probs, comptime bufSlot(root, "probs"));
    try enc.setValue(EdgesProbsParams, &p, comptime paramsSlot(root));
    try enc.launchThreadgroups(v.ticket(), .{ spec.k_sel, spec.r, 1 }, .{ 32, 1, 1 });
}

pub const ScatterProbsSpec = struct { rows: u32, k_sel: u32, vocab_size: u32 };
const ScatterProbsArg = enum { ids, probs, out };
const SCATTER_PROBS_CONTRACT = makeDummyContract(ScatterProbsArg, gen.dflash2_scatter_probs_f32_metal_fn, .init(.{
    .ids = roArg(.int32), .probs = roArg(.float32), .out = woArg(.float32),
}));

pub fn validateScatterProbs(spec: ScatterProbsSpec, ids: Tensor, probs: Tensor, out: Tensor) Error!void {
    if (spec.k_sel == 0 or spec.k_sel > graphs.SUPPORTED_SELECTOR_MAX_K or spec.vocab_size == 0) return error.InvalidSelectorTopK;
    if (spec.rows == 0) return error.InvalidShape;
    const rk = @as(usize, spec.rows) * @as(usize, spec.k_sel);
    const out_bytes = @as(usize, spec.rows) * @as(usize, spec.vocab_size) * 4;
    try checkBuf(ids, .int32, rk * 4, 4);
    try checkBuf(probs, .float32, rk * 4, 4);
    try checkBuf(out, .float32, out_bytes, 4);
    try checkNoAlias(out, out_bytes, &.{ ids, probs });
}

pub fn encodeScatterProbsWithPso(enc: *qs.Encoder, pso: qs.Pipeline, spec: ScatterProbsSpec, ids: Tensor, probs: Tensor, out: Tensor) Error!void {
    try validateScatterProbs(spec, ids, probs, out);
    try checkPso(pso, scatter_probs_bundle, 256);
    const facts: op_contract.Facts(ScatterProbsArg) = .init(.{ .ids = ids.facts(), .probs = probs.facts(), .out = out.facts() });
    const v = try op_contract.validate(&SCATTER_PROBS_CONTRACT, .metal, &facts, {});
    const p: ScatterProbsParams = .{ .k_sel = spec.k_sel, .vocab_size = spec.vocab_size };
    const gx: u32 = (spec.vocab_size + 255) / 256;
    const root = graphs.graph_dflash2_scatter_probs_f32.single;
    try enc.bindPipeline(v.ticket(), pso);
    try enc.setTensorReadOnly(ids, comptime bufSlot(root, "ids"));
    try enc.setTensorReadOnly(probs, comptime bufSlot(root, "probs"));
    try enc.setTensor(out, comptime bufSlot(root, "out"));
    try enc.setValue(ScatterProbsParams, &p, comptime paramsSlot(root));
    try enc.launchThreadgroups(v.ticket(), .{ gx, spec.rows, 1 }, .{ 256, 1, 1 });
}

pub const SampledSelectSpec = struct { batch: u32, eff: u32, k_sel: u32, top_k: u32, vocab_size: u32, true_mass: bool };
const SampledSelectArg = enum { cands, unary, hp, pred, succ, anchor, inv_temps, fmeta, seeds, picks, out_probs, chosen_q };
const SAMPLED_SELECT_CONTRACT = makeDummyContract(SampledSelectArg, gen.dflash2_sampled_select_bf16_metal_fn, .init(.{
    .cands = roArg(.int32), .unary = roArg(.float32), .hp = roArg(.bfloat16), .pred = roArg(.bfloat16),
    .succ = roArg(.bfloat16), .anchor = roArg(.int32), .inv_temps = roArg(.float32), .fmeta = roArg(.float32),
    .seeds = roArg(.uint32), .picks = woArg(.int32), .out_probs = woArg(.float32), .chosen_q = woArg(.float32),
}));

pub fn validateSampledSelect(
    spec: SampledSelectSpec,
    cands: Tensor, unary: Tensor, hp: Tensor, pred: Tensor, succ: Tensor,
    anchor: Tensor, inv_temps: Tensor, fmeta: Tensor, seeds: Tensor,
    picks: Tensor, out_probs: Tensor, chosen_q: Tensor,
) Error!void {
    if (spec.batch == 0 or spec.batch > graphs.SUPPORTED_SAMPLED_MAX_BATCH or
        spec.eff == 0 or spec.k_sel == 0 or spec.k_sel > graphs.SUPPORTED_SELECTOR_MAX_K) return error.InvalidSelectorTopK;
    if (spec.vocab_size == 0) return error.InvalidShape;
    const rank: usize = graphs.SUPPORTED_SELECTOR_RANK;
    const b: usize = spec.batch;
    const be = b * @as(usize, spec.eff);
    const bek = be * @as(usize, spec.k_sel);
    const cb_bytes = @as(usize, spec.vocab_size) * rank * 2;
    try checkBuf(cands, .int32, bek * 4, 4);
    try checkBuf(unary, .float32, bek * 4, 4);
    try checkBuf(hp, .bfloat16, be * rank * 2, 2);
    try checkBuf(pred, .bfloat16, cb_bytes, 2);
    try checkBuf(succ, .bfloat16, cb_bytes, 2);
    try checkBuf(anchor, .int32, b * 4, 4);
    try checkBuf(inv_temps, .float32, b * 4, 4);
    try checkBuf(fmeta, .float32, 4 * 4, 4);
    try checkBuf(seeds, .uint32, b * 2 * 4, 4);
    try checkBuf(picks, .int32, be * 4, 4);
    try checkBuf(out_probs, .float32, bek * 4, 4);
    try checkBuf(chosen_q, .float32, be * 4, 4);
    const ins = [_]Tensor{ cands, unary, hp, pred, succ, anchor, inv_temps, fmeta, seeds };
    try checkNoAlias(picks, be * 4, &ins);
    try checkNoAlias(picks, be * 4, &.{ out_probs, chosen_q });
    try checkNoAlias(out_probs, bek * 4, &ins);
    try checkNoAlias(out_probs, bek * 4, &.{ picks, chosen_q });
    try checkNoAlias(chosen_q, be * 4, &ins);
    try checkNoAlias(chosen_q, be * 4, &.{ picks, out_probs });
}

pub fn encodeSampledSelectWithPso(
    enc: *qs.Encoder, pso: qs.Pipeline, spec: SampledSelectSpec,
    cands: Tensor, unary: Tensor, hp: Tensor, pred: Tensor, succ: Tensor,
    anchor: Tensor, inv_temps: Tensor, fmeta: Tensor, seeds: Tensor,
    picks: Tensor, out_probs: Tensor, chosen_q: Tensor,
) Error!void {
    try validateSampledSelect(spec, cands, unary, hp, pred, succ, anchor, inv_temps, fmeta, seeds, picks, out_probs, chosen_q);
    try checkPso(pso, sampled_select_bundle, 256);
    const facts: op_contract.Facts(SampledSelectArg) = .init(.{
        .cands = cands.facts(), .unary = unary.facts(), .hp = hp.facts(), .pred = pred.facts(),
        .succ = succ.facts(), .anchor = anchor.facts(), .inv_temps = inv_temps.facts(), .fmeta = fmeta.facts(),
        .seeds = seeds.facts(), .picks = picks.facts(), .out_probs = out_probs.facts(), .chosen_q = chosen_q.facts(),
    });
    const v = try op_contract.validate(&SAMPLED_SELECT_CONTRACT, .metal, &facts, {});
    const eff_top_k: u32 = if (spec.top_k > 0 and spec.top_k < spec.k_sel) spec.top_k else 0;
    const p: SampledSelectParams = .{ .eff = spec.eff, .k_sel = spec.k_sel, .top_k = eff_top_k, .true_mass = @intFromBool(spec.true_mass), .vocab_size = spec.vocab_size };
    const root = graphs.graph_dflash2_sampled_select_bf16.single;
    try enc.bindPipeline(v.ticket(), pso);
    try enc.setTensorReadOnly(cands, comptime bufSlot(root, "cands"));
    try enc.setTensorReadOnly(unary, comptime bufSlot(root, "unary"));
    try enc.setTensorReadOnly(hp, comptime bufSlot(root, "hp"));
    try enc.setTensorReadOnly(pred, comptime bufSlot(root, "pred"));
    try enc.setTensorReadOnly(succ, comptime bufSlot(root, "succ"));
    try enc.setTensorReadOnly(anchor, comptime bufSlot(root, "anchor"));
    try enc.setTensorReadOnly(inv_temps, comptime bufSlot(root, "inv_temps"));
    try enc.setTensorReadOnly(fmeta, comptime bufSlot(root, "fmeta"));
    try enc.setTensorReadOnly(seeds, comptime bufSlot(root, "seeds"));
    try enc.setTensor(picks, comptime bufSlot(root, "picks"));
    try enc.setTensor(out_probs, comptime bufSlot(root, "out_probs"));
    try enc.setTensor(chosen_q, comptime bufSlot(root, "chosen_q"));
    try enc.setValue(SampledSelectParams, &p, comptime paramsSlot(root));
    try enc.launchThreadgroups(v.ticket(), .{ 1, spec.batch, 1 }, .{ 256, 1, 1 });
}

// ── 7. Overlap Greedy Verdict (`msv_q4dflash2_overlap_verdict`, 1,021 served calls) ──

pub const OverlapVerdictSpec = struct {
    w_len: u32,
    p_len: u32,
    q_len: u32,
    max_accept: u32,
    vocab: u32,
    p0: i32,
    head: u32,
    cap: u32,
    kps: i32,
    window: u32,
    mask_token: u32,
    n_chains: u32,
    /// Active context length before the round's rows land (`0` = full window, matching v1 `draft_overlap.zig:282`).
    cur_ctx_len: u32 = 0,
};
const OverlapVerdictArg = enum { want, tree, path, info, pos, meta, ids, aid, vidx };
const OVERLAP_VERDICT_CONTRACT = makeDummyContract(OverlapVerdictArg, gen.dflash2_overlap_verdict_i32_metal_fn, .init(.{
    .want = roArg(.int32), .tree = roArg(.int32),
    .path = woArg(.int32), .info = woArg(.int32), .pos = woArg(.int32),
    .meta = woArg(.int32), .ids = woArg(.int32), .aid = woArg(.int32), .vidx = woArg(.int32),
}));

pub fn validateOverlapVerdict(
    spec: OverlapVerdictSpec,
    want: Tensor, tree: Tensor,
    path: Tensor, info: Tensor, pos: Tensor, meta: Tensor, ids: Tensor, aid: Tensor, vidx: Tensor,
) Error!void {
    const max_r = graphs.SUPPORTED_OVERLAP_MAX_ROWS;
    const max_i32: u32 = @intCast(std.math.maxInt(i32));
    // Mirrors every host refusal in served v1 `draft_overlap.zig:274`:
    //   w_n == 0 || w_n > 32 || p_rows == 0 || p_rows > 32 || q_len == 0 || q_len > 32 ||
    //   n_chains == 0 || n_chains > p_rows || cap == 0 || window == 0 || cur_ctx_len > window
    if (spec.w_len == 0 or spec.w_len > max_r or
        spec.p_len == 0 or spec.p_len > max_r or
        spec.q_len == 0 or spec.q_len > max_r or
        spec.n_chains == 0 or spec.n_chains > spec.p_len or
        spec.cap == 0 or spec.cap > max_i32 or
        spec.window == 0 or spec.window > max_i32 or
        spec.cur_ctx_len > spec.window or
        spec.max_accept > max_i32 or spec.vocab > max_i32 or
        spec.head > max_i32 or spec.mask_token > max_i32)
        return error.InvalidShape;
    const w_b = @as(usize, spec.w_len) * 4;
    const p_b = @as(usize, spec.p_len) * 4;
    const q_b = @as(usize, spec.q_len) * 4;
    try checkBuf(want, .int32, w_b, 4);
    try checkBuf(tree, .int32, 3 * w_b, 4);
    try checkBuf(path, .int32, p_b, 4);
    try checkBuf(info, .int32, 4 * 4, 4);
    try checkBuf(pos, .int32, 4, 4);
    try checkBuf(meta, .int32, 5 * 4, 4);
    try checkBuf(ids, .int32, q_b, 4);
    try checkBuf(aid, .int32, 4, 4);
    try checkBuf(vidx, .int32, 4, 4);
    const ins = [_]Tensor{ want, tree };
    const outs = [_]struct { t: Tensor, bytes: usize }{
        .{ .t = path, .bytes = p_b },
        .{ .t = info, .bytes = 16 },
        .{ .t = pos, .bytes = 4 },
        .{ .t = meta, .bytes = 20 },
        .{ .t = ids, .bytes = q_b },
        .{ .t = aid, .bytes = 4 },
        .{ .t = vidx, .bytes = 4 },
    };
    for (outs, 0..) |o, oi| {
        try checkNoAlias(o.t, o.bytes, &ins);
        for (outs, 0..) |o2, o2i| {
            if (oi != o2i) try checkNoAlias(o.t, o.bytes, &.{o2.t});
        }
    }
}

pub fn encodeOverlapVerdictWithPso(
    enc: *qs.Encoder, pso: qs.Pipeline, spec: OverlapVerdictSpec,
    want: Tensor, tree: Tensor,
    path: Tensor, info: Tensor, pos: Tensor, meta: Tensor, ids: Tensor, aid: Tensor, vidx: Tensor,
) Error!void {
    try validateOverlapVerdict(spec, want, tree, path, info, pos, meta, ids, aid, vidx);
    try checkPso(pso, overlap_verdict_bundle, 32);
    const facts: op_contract.Facts(OverlapVerdictArg) = .init(.{
        .want = want.facts(), .tree = tree.facts(),
        .path = path.facts(), .info = info.facts(), .pos = pos.facts(),
        .meta = meta.facts(), .ids = ids.facts(), .aid = aid.facts(), .vidx = vidx.facts(),
    });
    const v = try op_contract.validate(&OVERLAP_VERDICT_CONTRACT, .metal, &facts, {});
    const cur_ctx_len_eff: u32 = if (spec.cur_ctx_len == 0) spec.window else spec.cur_ctx_len;
    const p: OverlapVerdictParams = .{
        .w_len = spec.w_len,
        .p_len = spec.p_len,
        .q_len = spec.q_len,
        .max_accept = @intCast(spec.max_accept),
        .vocab = @intCast(spec.vocab),
        .p0 = spec.p0,
        .head = @intCast(spec.head),
        .cap = @intCast(spec.cap),
        .kps = spec.kps,
        .window = @intCast(spec.window),
        .mask_token = @intCast(spec.mask_token),
        .n_chains = @intCast(spec.n_chains),
        .cur_ctx_len = @intCast(cur_ctx_len_eff),
    };
    const root = graphs.graph_dflash2_overlap_verdict_i32.single;
    try enc.bindPipeline(v.ticket(), pso);
    try enc.setTensorReadOnly(want, comptime bufSlot(root, "want"));
    try enc.setTensorReadOnly(tree, comptime bufSlot(root, "tree"));
    try enc.setTensor(path, comptime bufSlot(root, "path"));
    try enc.setTensor(info, comptime bufSlot(root, "info"));
    try enc.setTensor(pos, comptime bufSlot(root, "pos"));
    try enc.setTensor(meta, comptime bufSlot(root, "meta"));
    try enc.setTensor(ids, comptime bufSlot(root, "ids"));
    try enc.setTensor(aid, comptime bufSlot(root, "aid"));
    try enc.setTensor(vidx, comptime bufSlot(root, "vidx"));
    try enc.setValue(OverlapVerdictParams, &p, comptime paramsSlot(root));
    try enc.launchThreadgroups(v.ticket(), .{ 1, 1, 1 }, .{ 32, 1, 1 });
}

// ── Host Unit Tests ──

fn dummyTensor(buf_id: usize, byte_offset: usize, elems: usize, dtype: qs.DType) Tensor {
    const shape = [_]i32{@intCast(elems)};
    return Tensor.initContiguous(@ptrFromInt(buf_id * 0x10000), byte_offset, null, &shape, dtype) catch unreachable;
}

test "dflash2: planAttnSplits matches v1 computeSplitsAndKps across small and full windows" {
    try std.testing.expectEqual(AttnSplitPlan{ .kps = 32, .splits = 1 }, try planAttnSplits(8, 0));
    try std.testing.expectEqual(AttnSplitPlan{ .kps = 32, .splits = 1 }, try planAttnSplits(32, 0));
    try std.testing.expectEqual(AttnSplitPlan{ .kps = 32, .splits = 2 }, try planAttnSplits(33, 0));
    try std.testing.expectEqual(AttnSplitPlan{ .kps = 48, .splits = 43 }, try planAttnSplits(2056, 0));
    try std.testing.expectEqual(AttnSplitPlan{ .kps = 32, .splits = 64 }, try planAttnSplits(2048, 0));
    try std.testing.expectError(error.InvalidShape, planAttnSplits(0, 0));
}

test "dflash2: fail-closed domain, alignment, and alias checks" {
    const x = dummyTensor(1, 0, 8 * 2048, .bfloat16);
    const dyn = dummyTensor(2, 0, 8 * 512, .bfloat16);
    const base = dummyTensor(3, 0, 4 * 2048, .bfloat16);
    const res = dummyTensor(4, 0, 8 * 2048, .bfloat16);
    const y = dummyTensor(5, 0, 8 * 2048, .bfloat16);
    try validateDynConv(.{ .l_len = 8, .lb_len = 8, .stage = 0 }, x, dyn, base, null, y);
    try validateDynConv(.{ .l_len = 8, .lb_len = 8, .stage = 1 }, x, dyn, base, res, y);
    try validateDynConv(.{ .l_len = 8, .lb_len = 4, .stage = 0 }, x, dyn, base, null, y);
    try std.testing.expectEqualStrings(dyn_conv_s0_lb2_bundle.fn_name_z, (try dynConvBundleFor(0, 2)).fn_name_z);
    try std.testing.expectEqualStrings(dyn_conv_s0_lb3_bundle.fn_name_z, (try dynConvBundleFor(0, 3)).fn_name_z);
    try std.testing.expectEqualStrings(dyn_conv_s0_lb4_bundle.fn_name_z, (try dynConvBundleFor(0, 4)).fn_name_z);
    try std.testing.expectEqualStrings(dyn_conv_s0_lb8_bundle.fn_name_z, (try dynConvBundleFor(0, 8)).fn_name_z);
    try std.testing.expectEqualStrings(dyn_conv_s1_lb2_bundle.fn_name_z, (try dynConvBundleFor(1, 2)).fn_name_z);
    try std.testing.expectEqualStrings(dyn_conv_s1_lb3_bundle.fn_name_z, (try dynConvBundleFor(1, 3)).fn_name_z);
    try std.testing.expectEqualStrings(dyn_conv_s1_lb4_bundle.fn_name_z, (try dynConvBundleFor(1, 4)).fn_name_z);
    try std.testing.expectEqualStrings(dyn_conv_s1_lb8_bundle.fn_name_z, (try dynConvBundleFor(1, 8)).fn_name_z);
    try std.testing.expectEqualStrings(dyn_conv_s0_bundle.fn_name_z, (try dynConvBundleFor(0, 6)).fn_name_z);
    try std.testing.expectEqualStrings(dyn_conv_s1_bundle.fn_name_z, (try dynConvBundleFor(1, 6)).fn_name_z);
    try std.testing.expectError(error.InvalidShape, dynConvBundleFor(0, 0));
    try std.testing.expectError(error.InvalidShape, dynConvBundleFor(2, 8));
    try std.testing.expectError(error.InvalidShape, validateDynConv(.{ .l_len = 8, .lb_len = 8, .stage = 2 }, x, dyn, base, res, y));
    try std.testing.expectError(error.InvalidShape, validateDynConv(.{ .l_len = 7, .lb_len = 4, .stage = 0 }, x, dyn, base, null, y));
    try std.testing.expectError(error.InvalidShape, validateDynConv(.{ .l_len = 8, .lb_len = 8, .stage = 1 }, x, dyn, base, null, y));
    try std.testing.expectError(error.InvalidShape, validateDynConv(.{ .l_len = 0x0040_0000, .lb_len = 0x0040_0000, .stage = 0 }, x, dyn, base, null, y));
    try std.testing.expectError(error.InvalidShape, validateSwiglu(0x0010_0000, x, y));
    try std.testing.expectError(error.InvalidShape, validateAttnMerge(.{ .splits = 2, .rows = 0x0400_0000 }, dummyTensor(16, 0, 2 * 128 * 128, .float32), dummyTensor(17, 0, 2 * 128 * 2, .float32), y));
    try std.testing.expectError(error.AliasedOutput, validateDynConv(.{ .l_len = 8, .lb_len = 8, .stage = 0 }, x, dyn, base, null, x));

    const q = dummyTensor(10, 0, 16 * 8 * 128, .bfloat16);
    const kb = dummyTensor(11, 0, 2 * 8 * 128, .bfloat16);
    const vb = dummyTensor(12, 0, 2 * 8 * 128, .bfloat16);
    const k_ctx = dummyTensor(13, 0, 2 * 64 * 128, .bfloat16);
    const v_ctx = dummyTensor(14, 0, 2 * 64 * 128, .bfloat16);
    const meta = dummyTensor(15, 0, 5, .int32);
    const part = dummyTensor(16, 0, 2 * 128 * 128, .float32);
    const ml = dummyTensor(17, 0, 2 * 128 * 2, .float32);
    try validateAttnPart(.{ .q_len = 8, .cap = 64, .splits = 1, .is_causal = true }, q, kb, vb, k_ctx, v_ctx, meta, part, ml);
    try validateAttnPart(.{ .q_len = 8, .cap = 64, .splits = 2, .is_causal = true }, q, kb, vb, k_ctx, v_ctx, meta, part, ml);
    try std.testing.expectError(error.InvalidShape, validateAttnPart(.{ .q_len = 8, .cap = 64, .splits = 2, .is_causal = false }, q, kb, vb, k_ctx, v_ctx, meta, part, ml));
    try std.testing.expectError(error.InvalidShape, validateAttnPart(.{ .q_len = 9, .cap = 64, .splits = 2, .is_causal = true }, q, kb, vb, k_ctx, v_ctx, meta, part, ml));
    try std.testing.expectError(error.InvalidSplits, validateAttnPart(.{ .q_len = 8, .cap = 64, .splits = 0, .is_causal = true }, q, kb, vb, k_ctx, v_ctx, meta, part, ml));
    try validateAttnMerge(.{ .splits = 1, .rows = 128 }, part, ml, y);
    try std.testing.expectError(error.InvalidSplits, validateAttnMerge(.{ .splits = 0, .rows = 128 }, part, ml, y));
    try std.testing.expectError(error.InvalidShape, validateAttnPartSp(.{ .q_len = 8, .cap = 64, .splits = 1, .is_causal = false }, q, kb, vb, k_ctx, v_ctx, meta, y));
    try std.testing.expectError(error.UnalignedBuffer, validateAttnPart(.{ .q_len = 8, .cap = 64, .splits = 2, .is_causal = true }, q, kb, vb, dummyTensor(13, 4, 2 * 64 * 128, .bfloat16), v_ctx, meta, part, ml));

    const cands = dummyTensor(20, 0, 2 * 7 * 16, .int32);
    const unary = dummyTensor(21, 0, 2 * 7 * 16, .float32);
    const hp = dummyTensor(22, 0, 2 * 7 * 256, .bfloat16);
    const cb = dummyTensor(23, 0, 128 * 256, .bfloat16);
    const anc = dummyTensor(24, 0, 2, .int32);
    const probs = dummyTensor(25, 0, 7 * 16 * 16, .float32);
    try validateEdgesProbs(.{ .r = 7, .k_sel = 16, .vocab_size = 128, .true_mass = true }, cands, unary, hp, cb, cb, anc, probs);
    try std.testing.expectError(error.InvalidSelectorTopK, validateEdgesProbs(.{ .r = 7, .k_sel = 65, .vocab_size = 128, .true_mass = true }, cands, unary, hp, cb, cb, anc, probs));
    try std.testing.expectError(error.InvalidShape, validateEdgesProbs(.{ .r = 7, .k_sel = 16, .vocab_size = 0, .true_mass = false }, cands, unary, hp, cb, cb, anc, probs));
    try std.testing.expectError(error.InvalidSelectorTopK, validateScatterProbs(.{ .rows = 7, .k_sel = 0, .vocab_size = 128 }, cands, unary, probs));
    // Sampled select requires per-row seeds (`batch * 2` u32)
    try validateSampledSelect(
        .{ .batch = 2, .eff = 7, .k_sel = 16, .top_k = 0, .vocab_size = 128, .true_mass = false },
        cands, unary, hp, cb, cb, anc,
        dummyTensor(26, 0, 2, .float32), dummyTensor(27, 0, 4, .float32), dummyTensor(28, 0, 4, .uint32),
        dummyTensor(29, 0, 2 * 7, .int32), dummyTensor(30, 0, 2 * 7 * 16, .float32), dummyTensor(31, 0, 2 * 7, .float32),
    );
    try std.testing.expectError(error.InvalidShape, validateSampledSelect(
        .{ .batch = 2, .eff = 7, .k_sel = 16, .top_k = 0, .vocab_size = 0, .true_mass = false },
        cands, unary, hp, cb, cb, anc,
        dummyTensor(26, 0, 2, .float32), dummyTensor(27, 0, 4, .float32), dummyTensor(28, 0, 4, .uint32),
        dummyTensor(29, 0, 2 * 7, .int32), dummyTensor(30, 0, 2 * 7 * 16, .float32), dummyTensor(31, 0, 2 * 7, .float32),
    ));
    try std.testing.expectError(error.BufferTooSmall, validateSampledSelect(
        .{ .batch = 2, .eff = 7, .k_sel = 16, .top_k = 0, .vocab_size = 128, .true_mass = false },
        cands, unary, hp, cb, cb, anc,
        dummyTensor(26, 0, 2, .float32), dummyTensor(27, 0, 4, .float32), dummyTensor(28, 0, 2, .uint32),
        dummyTensor(29, 0, 2 * 7, .int32), dummyTensor(30, 0, 2 * 7 * 16, .float32), dummyTensor(31, 0, 2 * 7, .float32),
    ));
    try std.testing.expectError(error.InvalidSelectorTopK, validateSampledSelect(
        .{ .batch = 17, .eff = 7, .k_sel = 16, .top_k = 0, .vocab_size = 128, .true_mass = false },
        cands, unary, hp, cb, cb, anc,
        dummyTensor(26, 0, 17, .float32), dummyTensor(27, 0, 4, .float32), dummyTensor(28, 0, 34, .uint32),
        dummyTensor(29, 0, 17 * 7, .int32), dummyTensor(30, 0, 17 * 7 * 16, .float32), dummyTensor(31, 0, 17 * 7, .float32),
    ));

    // Overlap verdict domain, v1 host refusals (draft_overlap.zig:274), and aliasing checks
    const ov_want = dummyTensor(40, 0, 8, .int32);
    const ov_tree = dummyTensor(41, 0, 24, .int32);
    const ov_path = dummyTensor(43, 0, 8, .int32);
    const ov_info = dummyTensor(44, 0, 4, .int32);
    const ov_pos = dummyTensor(45, 0, 1, .int32);
    const ov_meta = dummyTensor(46, 0, 5, .int32);
    const ov_ids = dummyTensor(47, 0, 8, .int32);
    const ov_aid = dummyTensor(48, 0, 1, .int32);
    const ov_vidx = dummyTensor(49, 0, 1, .int32);
    const ov_ok: OverlapVerdictSpec = .{
        .w_len = 8, .p_len = 8, .q_len = 8,
        .max_accept = 7, .vocab = 248320, .p0 = 1000,
        .head = 512, .cap = 2048, .kps = 48, .window = 2048,
        .mask_token = 248319, .n_chains = 8, .cur_ctx_len = 64,
    };
    try validateOverlapVerdict(ov_ok, ov_want, ov_tree, ov_path, ov_info, ov_pos, ov_meta, ov_ids, ov_aid, ov_vidx);
    // cur_ctx_len == 0 (full window) and cur_ctx_len == window are both valid
    var ov_ctx0 = ov_ok;
    ov_ctx0.cur_ctx_len = 0;
    try validateOverlapVerdict(ov_ctx0, ov_want, ov_tree, ov_path, ov_info, ov_pos, ov_meta, ov_ids, ov_aid, ov_vidx);
    var ov_ctx_full = ov_ok;
    ov_ctx_full.cur_ctx_len = ov_ok.window;
    try validateOverlapVerdict(ov_ctx_full, ov_want, ov_tree, ov_path, ov_info, ov_pos, ov_meta, ov_ids, ov_aid, ov_vidx);
    // W/P/Q bounds
    var ov_bad = ov_ok;
    ov_bad.w_len = 0;
    try std.testing.expectError(error.InvalidShape, validateOverlapVerdict(ov_bad, ov_want, ov_tree, ov_path, ov_info, ov_pos, ov_meta, ov_ids, ov_aid, ov_vidx));
    ov_bad = ov_ok;
    ov_bad.w_len = 33;
    try std.testing.expectError(error.InvalidShape, validateOverlapVerdict(ov_bad, dummyTensor(40, 0, 33, .int32), dummyTensor(41, 0, 99, .int32), ov_path, ov_info, ov_pos, ov_meta, ov_ids, ov_aid, ov_vidx));
    // v1 draft_overlap.zig:274 refusals: n_chains==0, n_chains>p_len, cap==0, window==0, cur_ctx_len>window
    ov_bad = ov_ok;
    ov_bad.n_chains = 0;
    try std.testing.expectError(error.InvalidShape, validateOverlapVerdict(ov_bad, ov_want, ov_tree, ov_path, ov_info, ov_pos, ov_meta, ov_ids, ov_aid, ov_vidx));
    ov_bad = ov_ok;
    ov_bad.n_chains = ov_ok.p_len + 1;
    try std.testing.expectError(error.InvalidShape, validateOverlapVerdict(ov_bad, ov_want, ov_tree, ov_path, ov_info, ov_pos, ov_meta, ov_ids, ov_aid, ov_vidx));
    ov_bad = ov_ok;
    ov_bad.cap = 0;
    try std.testing.expectError(error.InvalidShape, validateOverlapVerdict(ov_bad, ov_want, ov_tree, ov_path, ov_info, ov_pos, ov_meta, ov_ids, ov_aid, ov_vidx));
    ov_bad = ov_ok;
    ov_bad.window = 0;
    try std.testing.expectError(error.InvalidShape, validateOverlapVerdict(ov_bad, ov_want, ov_tree, ov_path, ov_info, ov_pos, ov_meta, ov_ids, ov_aid, ov_vidx));
    ov_bad = ov_ok;
    ov_bad.cur_ctx_len = ov_ok.window + 1;
    try std.testing.expectError(error.InvalidShape, validateOverlapVerdict(ov_bad, ov_want, ov_tree, ov_path, ov_info, ov_pos, ov_meta, ov_ids, ov_aid, ov_vidx));
    // Aliasing checks
    try std.testing.expectError(error.AliasedOutput, validateOverlapVerdict(ov_ok, ov_want, ov_tree, ov_want, ov_info, ov_pos, ov_meta, ov_ids, ov_aid, ov_vidx));
    try std.testing.expectError(error.AliasedOutput, validateOverlapVerdict(ov_ok, ov_want, ov_tree, ov_path, ov_info, ov_aid, ov_meta, ov_ids, ov_aid, ov_vidx));

    // KV Norm+RoPE circular ring store validation (non-wrap, wrap, full-ring, and fail-closed refusals)
    const rk_kv = dummyTensor(50, 0, 8 * 512, .bfloat16);
    const rk_kn = dummyTensor(51, 0, 128, .bfloat16);
    const rk_pos = dummyTensor(52, 0, 2, .int32);
    const rk_kr = dummyTensor(53, 0, 2 * 64 * 128, .bfloat16);
    const rk_vr = dummyTensor(54, 0, 2 * 64 * 128, .bfloat16);
    try validateKvNormRopeRing(.{ .b_len = 8, .write_start = 0, .ring_cap = 64, .eps = 1e-6, .rope_theta = 10_000_000.0 }, rk_kv, rk_kn, rk_pos, rk_kr, rk_vr);
    try validateKvNormRopeRing(.{ .b_len = 8, .write_start = 60, .ring_cap = 64, .eps = 1e-6, .rope_theta = 10_000_000.0 }, rk_kv, rk_kn, rk_pos, rk_kr, rk_vr);
    try validateKvNormRopeRing(.{ .b_len = 64, .write_start = 63, .ring_cap = 64, .eps = 0.0, .rope_theta = 10_000.0 }, dummyTensor(55, 0, 64 * 512, .bfloat16), rk_kn, rk_pos, rk_kr, rk_vr);
    try std.testing.expectError(error.InvalidShape, validateKvNormRopeRing(.{ .b_len = 0, .write_start = 0, .ring_cap = 64, .eps = 1e-6, .rope_theta = 10_000.0 }, rk_kv, rk_kn, rk_pos, rk_kr, rk_vr));
    try std.testing.expectError(error.InvalidShape, validateKvNormRopeRing(.{ .b_len = 8, .write_start = 0, .ring_cap = 0, .eps = 1e-6, .rope_theta = 10_000.0 }, rk_kv, rk_kn, rk_pos, rk_kr, rk_vr));
    try std.testing.expectError(error.InvalidShape, validateKvNormRopeRing(.{ .b_len = 65, .write_start = 0, .ring_cap = 64, .eps = 1e-6, .rope_theta = 10_000.0 }, dummyTensor(55, 0, 65 * 512, .bfloat16), rk_kn, rk_pos, rk_kr, rk_vr));
    try std.testing.expectError(error.InvalidShape, validateKvNormRopeRing(.{ .b_len = 8, .write_start = 64, .ring_cap = 64, .eps = 1e-6, .rope_theta = 10_000.0 }, rk_kv, rk_kn, rk_pos, rk_kr, rk_vr));
    try std.testing.expectError(error.InvalidShape, validateKvNormRopeRing(.{ .b_len = 8, .write_start = 0, .ring_cap = 64, .eps = -1e-6, .rope_theta = 10_000.0 }, rk_kv, rk_kn, rk_pos, rk_kr, rk_vr));
    try std.testing.expectError(error.InvalidShape, validateKvNormRopeRing(.{ .b_len = 8, .write_start = 0, .ring_cap = 64, .eps = std.math.nan(f32), .rope_theta = 10_000.0 }, rk_kv, rk_kn, rk_pos, rk_kr, rk_vr));
    try std.testing.expectError(error.InvalidShape, validateKvNormRopeRing(.{ .b_len = 8, .write_start = 0, .ring_cap = 64, .eps = 1e-6, .rope_theta = 0.0 }, rk_kv, rk_kn, rk_pos, rk_kr, rk_vr));
    try std.testing.expectError(error.BufferTooSmall, validateKvNormRopeRing(.{ .b_len = 8, .write_start = 0, .ring_cap = 64, .eps = 1e-6, .rope_theta = 10_000.0 }, rk_kv, rk_kn, rk_pos, dummyTensor(53, 0, 2 * 63 * 128, .bfloat16), rk_vr));
    try std.testing.expectError(error.UnsupportedDtype, validateKvNormRopeRing(.{ .b_len = 8, .write_start = 0, .ring_cap = 64, .eps = 1e-6, .rope_theta = 10_000.0 }, rk_kv, rk_kn, rk_pos, dummyTensor(53, 0, 2 * 64 * 128, .float32), rk_vr));
    try std.testing.expectError(error.UnalignedBuffer, validateKvNormRopeRing(.{ .b_len = 8, .write_start = 0, .ring_cap = 64, .eps = 1e-6, .rope_theta = 10_000.0 }, rk_kv, rk_kn, dummyTensor(52, 2, 2, .int32), rk_kr, rk_vr));
    const rk_kv_full = dummyTensor(55, 0, 64 * 512, .bfloat16);
    try std.testing.expectError(error.AliasedOutput, validateKvNormRopeRing(.{ .b_len = 8, .write_start = 0, .ring_cap = 64, .eps = 1e-6, .rope_theta = 10_000.0 }, rk_kv, rk_kn, rk_pos, rk_kr, rk_kr));
    try std.testing.expectError(error.AliasedOutput, validateKvNormRopeRing(.{ .b_len = 64, .write_start = 0, .ring_cap = 64, .eps = 1e-6, .rope_theta = 10_000.0 }, rk_kv_full, rk_kn, rk_pos, rk_kv_full, rk_vr));
}
