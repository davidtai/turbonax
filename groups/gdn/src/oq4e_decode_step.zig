// SPDX-License-Identifier: Apache-2.0
//! Fail-closed OpContract dispatcher for `GdnOq4eDecodeStepCore` (oQ4e 1-dispatch GDN step, 1..16 rows).

const std = @import("std");
const qs = @import("quicksilver");
const fusion = @import("quickgroup_fusion");
const gen = @import("turbonax_fusion_generated");
const graphs = @import("graphs.zig");
const common = @import("common.zig");

const op_contract = qs.op_contract;

pub const DispatchError = common.DispatchError;
pub const DispatchResult = common.DispatchResult;
pub const Route = enum(u8) { metal };

pub const Oq4eDecodeStepParams = graphs.Oq4eDecodeStepParams;
pub const Oq4eDecodeStepSplitParams = graphs.Oq4eDecodeStepSplitParams;
pub const Oq4eNormGateParams = graphs.Oq4eNormGateParams;
pub const SPLIT4_DV_SPLIT: u32 = graphs.DECODE_1DISP_SPLIT4_DV_SPLIT; // 4
pub const SPLIT4_TG_THREADS: u32 = 256; // (32, 8, 1)

pub const Oq4eDecodeStepSpec = struct {
    qkv: qs.Tensor, // [S, 8192] bf16
    z_in: qs.Tensor, // [S, 4096] bf16
    b_in: qs.Tensor, // [S, 32] bf16
    a_in: qs.Tensor, // [S, 32] bf16
    conv_state: qs.Tensor, // [3, 8192] or [1, 3, 8192] bf16
    conv_w: qs.Tensor, // [8192, 4] or [8192, 4, 1] bf16
    a_log: qs.Tensor, // [32] bf16
    dt_bias: qs.Tensor, // [32] bf16
    state_in: qs.Tensor, // [32, 128, 128] or [1, 32, 128, 128] f32
    norm_w: qs.Tensor, // [128] bf16
    conv_out: qs.Tensor, // [3, 8192] or [1, 3, 8192] bf16 (MUST be disjoint from conv_state)
    state_out: qs.Tensor, // [32, 128, 128] or [1, 32, 128, 128] f32 (may alias state_in)
    out: qs.Tensor, // [S, 4096] bf16
    eps: f32 = 1e-6,
};

pub fn allServedBundles() []const qs.KernelBundle {
    const S = struct {
        const list = [_]qs.KernelBundle{
            .{ .fn_name_z = gen.gdn_oq4e_decode_step_s1_f32_metal_fn, .msl_source = gen.gdn_oq4e_decode_step_s1_f32_metal_msl, .math_mode = gen.gdn_oq4e_decode_step_s1_f32_metal_math_mode },
            .{ .fn_name_z = gen.gdn_oq4e_decode_step_s4_f32_metal_fn, .msl_source = gen.gdn_oq4e_decode_step_s4_f32_metal_msl, .math_mode = gen.gdn_oq4e_decode_step_s4_f32_metal_math_mode },
            .{ .fn_name_z = gen.gdn_oq4e_decode_step_s16_f32_metal_fn, .msl_source = gen.gdn_oq4e_decode_step_s16_f32_metal_msl, .math_mode = gen.gdn_oq4e_decode_step_s16_f32_metal_math_mode },
        };
    };
    return &S.list;
}

pub fn allSplit4ServedBundles() []const qs.KernelBundle {
    const S = struct {
        const list = [_]qs.KernelBundle{
            .{ .fn_name_z = gen.gdn_oq4e_decode_step_split4_s1_f32_metal_fn, .msl_source = gen.gdn_oq4e_decode_step_split4_s1_f32_metal_msl, .math_mode = gen.gdn_oq4e_decode_step_split4_s1_f32_metal_math_mode },
            .{ .fn_name_z = gen.gdn_oq4e_decode_step_split4_s4_f32_metal_fn, .msl_source = gen.gdn_oq4e_decode_step_split4_s4_f32_metal_msl, .math_mode = gen.gdn_oq4e_decode_step_split4_s4_f32_metal_math_mode },
            .{ .fn_name_z = gen.gdn_oq4e_decode_step_split4_s16_f32_metal_fn, .msl_source = gen.gdn_oq4e_decode_step_split4_s16_f32_metal_msl, .math_mode = gen.gdn_oq4e_decode_step_split4_s16_f32_metal_math_mode },
            .{ .fn_name_z = gen.gdn_oq4e_norm_gate_bf16_metal_fn, .msl_source = gen.gdn_oq4e_norm_gate_bf16_metal_msl, .math_mode = gen.gdn_oq4e_norm_gate_bf16_metal_math_mode },
        };
    };
    return &S.list;
}

const Arg = enum(u8) {
    qkv,
    z_in,
    b_in,
    a_in,
    conv_state,
    conv_w,
    a_log,
    dt_bias,
    state_in,
    norm_w,
    conv_out,
    state_out,
    out,
};

const Dims = struct { s: u32 };

fn flatElems(f: op_contract.ArgFacts) op_contract.Error!u64 {
    var prod: u64 = 1;
    for (0..f.ndim) |i| {
        prod = try op_contract.checkedMulU64(prod, try op_contract.checkedPosDimU32(f.shape[i]));
    }
    return prod;
}

fn validateDims(facts: *const op_contract.Facts(Arg), _: void) op_contract.Error!op_contract.Need(Arg, Dims) {
    const qkv_f = facts.get(.qkv) orelse return error.InvalidShape;
    const z_f = facts.get(.z_in) orelse return error.InvalidShape;
    const b_f = facts.get(.b_in) orelse return error.InvalidShape;
    const a_f = facts.get(.a_in) orelse return error.InvalidShape;
    const cs_f = facts.get(.conv_state) orelse return error.InvalidShape;
    const cw_f = facts.get(.conv_w) orelse return error.InvalidShape;
    const al_f = facts.get(.a_log) orelse return error.InvalidShape;
    const dt_f = facts.get(.dt_bias) orelse return error.InvalidShape;
    const si_f = facts.get(.state_in) orelse return error.InvalidShape;
    const nw_f = facts.get(.norm_w) orelse return error.InvalidShape;
    const co_f = facts.get(.conv_out) orelse return error.InvalidShape;
    const so_f = facts.get(.state_out) orelse return error.InvalidShape;
    const out_f = facts.get(.out) orelse return error.InvalidShape;

    const s = try op_contract.checkedPosDimU32(qkv_f.shape[0]);
    if (s == 0 or s > 16) return error.InvalidShape;
    if (qkv_f.shape[1] != graphs.SUPPORTED_CONV_DIM) return error.InvalidShape;
    const v_dim: u32 = graphs.SUPPORTED_HV * graphs.SUPPORTED_DV;
    if (z_f.shape[0] != s or z_f.shape[1] != v_dim) return error.InvalidShape;
    if (b_f.shape[0] != s or b_f.shape[1] != graphs.SUPPORTED_HV) return error.InvalidShape;
    if (a_f.shape[0] != s or a_f.shape[1] != graphs.SUPPORTED_HV) return error.InvalidShape;
    if (out_f.shape[0] != s or out_f.shape[1] != v_dim) return error.InvalidShape;

    const cs_need: u64 = 3 * graphs.SUPPORTED_CONV_DIM;
    const cw_need: u64 = graphs.SUPPORTED_CONV_DIM * 4;
    const st_need: u64 = @as(u64, graphs.SUPPORTED_HV) * graphs.SUPPORTED_DV * graphs.SUPPORTED_DK;
    if ((try flatElems(cs_f)) != cs_need) return error.InvalidShape;
    if ((try flatElems(co_f)) != cs_need) return error.InvalidShape;
    if ((try flatElems(cw_f)) != cw_need) return error.InvalidShape;
    if ((try flatElems(al_f)) != graphs.SUPPORTED_HV) return error.InvalidShape;
    if ((try flatElems(dt_f)) != graphs.SUPPORTED_HV) return error.InvalidShape;
    if ((try flatElems(si_f)) != st_need) return error.InvalidShape;
    if ((try flatElems(so_f)) != st_need) return error.InvalidShape;
    if ((try flatElems(nw_f)) != graphs.SUPPORTED_DV) return error.InvalidShape;

    return .{
        .dims = .{ .s = s },
        .elems = .init(.{
            .qkv = @as(u64, s) * graphs.SUPPORTED_CONV_DIM,
            .z_in = @as(u64, s) * v_dim,
            .b_in = @as(u64, s) * graphs.SUPPORTED_HV,
            .a_in = @as(u64, s) * graphs.SUPPORTED_HV,
            .conv_state = cs_need,
            .conv_w = cw_need,
            .a_log = graphs.SUPPORTED_HV,
            .dt_bias = graphs.SUPPORTED_HV,
            .state_in = st_need,
            .norm_w = graphs.SUPPORTED_DV,
            .conv_out = cs_need,
            .state_out = st_need,
            .out = @as(u64, s) * v_dim,
        }),
    };
}

fn roBf16(min_r: u8, max_r: u8) op_contract.ArgContract(Route) {
    return .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.range(min_r, max_r), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null };
}

const CONTRACT: op_contract.OpContract(Arg, Route, void, Dims) = .{
    .args = .init(.{
        .qkv = roBf16(2, 2),
        .z_in = roBf16(2, 2),
        .b_in = roBf16(2, 2),
        .a_in = roBf16(2, 2),
        .conv_state = roBf16(2, 3),
        .conv_w = roBf16(2, 3),
        .a_log = roBf16(1, 1),
        .dt_bias = roBf16(1, 1),
        .state_in = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.range(3, 4), .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .norm_w = roBf16(1, 1),
        .conv_out = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.range(2, 3), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .state_out = .{ .role = .buffer_rw, .required = true, .rank = op_contract.Rank.range(3, 4), .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = @intFromEnum(Arg.state_in) },
        .out = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
    }),
    .kernels = .init(.{ .metal = &.{
        gen.gdn_oq4e_decode_step_s1_f32_metal_fn,
        gen.gdn_oq4e_decode_step_s4_f32_metal_fn,
        gen.gdn_oq4e_decode_step_s16_f32_metal_fn,
    } }),
    .dims = validateDims,
};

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

fn launch(
    comptime root: fusion.tree.Root,
    comptime smem_bytes: u32,
    bundle: qs.KernelBundle,
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    v: anytype,
    spec: Oq4eDecodeStepSpec,
) DispatchError!DispatchResult {
    const pso = try cache.getOrCompileBundle(dev, bundle);
    const tg: [3]u32 = .{ 32, graphs.SUPPORTED_DV / 8, 1 };
    const tg_threads: u32 = tg[0] * tg[1];
    if (pso.max_tg_threads < tg_threads) return error.OccupancyFloorFailed;

    const grid: [3]u32 = .{ 1, 1, graphs.SUPPORTED_HV };
    const p: Oq4eDecodeStepParams = .{
        .s_steps = v.dims.s,
        .q_scale = @floatCast(1.0 / @sqrt(@as(f64, @floatFromInt(graphs.SUPPORTED_DK)))),
        .eps = spec.eps,
    };

    try enc.bindPipeline(v.ticket(), pso);
    try enc.setTensorReadOnly(spec.qkv, comptime bufSlot(root, "qkv"));
    try enc.setTensorReadOnly(spec.z_in, comptime bufSlot(root, "z_in"));
    try enc.setTensorReadOnly(spec.b_in, comptime bufSlot(root, "b_in"));
    try enc.setTensorReadOnly(spec.a_in, comptime bufSlot(root, "a_in"));
    try enc.setTensorReadOnly(spec.conv_state, comptime bufSlot(root, "conv_state"));
    try enc.setTensorReadOnly(spec.conv_w, comptime bufSlot(root, "conv_w"));
    try enc.setTensorReadOnly(spec.a_log, comptime bufSlot(root, "a_log"));
    try enc.setTensorReadOnly(spec.dt_bias, comptime bufSlot(root, "dt_bias"));
    try enc.setTensorReadOnly(spec.state_in, comptime bufSlot(root, "state_in"));
    try enc.setTensorReadOnly(spec.norm_w, comptime bufSlot(root, "norm_w"));
    try enc.setTensor(spec.conv_out, comptime bufSlot(root, "conv_out"));
    try enc.setTensor(spec.state_out, comptime bufSlot(root, "state_out"));
    try enc.setTensor(spec.out, comptime bufSlot(root, "out"));
    try enc.setValue(Oq4eDecodeStepParams, &p, comptime paramsSlot(root));
    try enc.launchThreadgroups(v.ticket(), grid, tg);
    return .{
        .graph_name = common.graphNameFromBundle(bundle),
        .grid = grid,
        .tg = tg,
        .metrics = .{
            .max_total_threads_per_threadgroup = pso.max_tg_threads,
            .thread_execution_width = pso.simd_width,
            .static_tg_memory_bytes = smem_bytes,
        },
    };
}

pub fn encodeOq4eDecodeStep(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: Oq4eDecodeStepSpec,
) DispatchError!DispatchResult {
    const facts: op_contract.Facts(Arg) = .init(.{
        .qkv = spec.qkv.facts(),
        .z_in = spec.z_in.facts(),
        .b_in = spec.b_in.facts(),
        .a_in = spec.a_in.facts(),
        .conv_state = spec.conv_state.facts(),
        .conv_w = spec.conv_w.facts(),
        .a_log = spec.a_log.facts(),
        .dt_bias = spec.dt_bias.facts(),
        .state_in = spec.state_in.facts(),
        .norm_w = spec.norm_w.facts(),
        .conv_out = spec.conv_out.facts(),
        .state_out = spec.state_out.facts(),
        .out = spec.out.facts(),
    });
    const v = try op_contract.validate(&CONTRACT, .metal, &facts, {});
    if (v.dims.s == 1) {
        return launch(
            graphs.graph_gdn_oq4e_decode_step_s1_f32.single,
            graphs.OQ4E_STEP_S1_SMEM_BYTES,
            .{
                .fn_name_z = gen.gdn_oq4e_decode_step_s1_f32_metal_fn,
                .msl_source = gen.gdn_oq4e_decode_step_s1_f32_metal_msl,
                .math_mode = gen.gdn_oq4e_decode_step_s1_f32_metal_math_mode,
            },
            dev,
            cache,
            enc,
            v,
            spec,
        );
    }
    if (v.dims.s <= 4) {
        return launch(
            graphs.graph_gdn_oq4e_decode_step_s4_f32.single,
            graphs.OQ4E_STEP_S4_SMEM_BYTES,
            .{
                .fn_name_z = gen.gdn_oq4e_decode_step_s4_f32_metal_fn,
                .msl_source = gen.gdn_oq4e_decode_step_s4_f32_metal_msl,
                .math_mode = gen.gdn_oq4e_decode_step_s4_f32_metal_math_mode,
            },
            dev,
            cache,
            enc,
            v,
            spec,
        );
    }
    return launch(
        graphs.graph_gdn_oq4e_decode_step_s16_f32.single,
        graphs.OQ4E_STEP_S16_SMEM_BYTES,
        .{
            .fn_name_z = gen.gdn_oq4e_decode_step_s16_f32_metal_fn,
            .msl_source = gen.gdn_oq4e_decode_step_s16_f32_metal_msl,
            .math_mode = gen.gdn_oq4e_decode_step_s16_f32_metal_math_mode,
        },
        dev,
        cache,
        enc,
        v,
        spec,
    );
}

// ── Split-DV (128-TG, TG=256, coalesced float4) + Norm-Gate 2-Dispatch ───────

pub const Oq4eDecodeStepSplitStateSpec = struct {
    qkv: qs.Tensor, // [S, 8192] bf16
    b_in: qs.Tensor, // [S, 32] bf16
    a_in: qs.Tensor, // [S, 32] bf16
    conv_state: qs.Tensor, // [3, 8192] or [1, 3, 8192] bf16
    conv_w: qs.Tensor, // [8192, 4] or [8192, 4, 1] bf16
    a_log: qs.Tensor, // [32] bf16
    dt_bias: qs.Tensor, // [32] bf16
    state_in: qs.Tensor, // [32, 128, 128] or [1, 32, 128, 128] f32 (16B aligned)
    conv_out: qs.Tensor, // [3, 8192] or [1, 3, 8192] bf16 (disjoint from conv_state)
    state_out: qs.Tensor, // [32, 128, 128] or [1, 32, 128, 128] f32 (may alias state_in, 16B aligned)
    y_out: qs.Tensor, // [S, 4096] or [S, 32, 128] bf16 (8B aligned)
};

pub const Oq4eNormGateSpec = struct {
    y_in: qs.Tensor, // [S, 4096] or [S, 32, 128] bf16 (8B aligned)
    z_in: qs.Tensor, // [S, 4096] bf16 (8B aligned)
    norm_w: qs.Tensor, // [128] bf16 (8B aligned)
    out: qs.Tensor, // [S, 4096] bf16 (8B aligned)
    eps: f32 = 1e-6,
};

pub const Oq4eDecodeStepSplit2DispSpec = struct {
    qkv: qs.Tensor,
    z_in: qs.Tensor,
    b_in: qs.Tensor,
    a_in: qs.Tensor,
    conv_state: qs.Tensor,
    conv_w: qs.Tensor,
    a_log: qs.Tensor,
    dt_bias: qs.Tensor,
    state_in: qs.Tensor,
    norm_w: qs.Tensor,
    conv_out: qs.Tensor,
    state_out: qs.Tensor,
    /// SLC-resident intermediate `[S, 4096]` or `[S, 32, 128]` bf16 (8B aligned, non-aliasing).
    y_scratch: qs.Tensor,
    out: qs.Tensor,
    eps: f32 = 1e-6,
};

const SplitArg = enum(u8) {
    qkv,
    b_in,
    a_in,
    conv_state,
    conv_w,
    a_log,
    dt_bias,
    state_in,
    conv_out,
    state_out,
    y_out,
};

fn validateSplitDims(facts: *const op_contract.Facts(SplitArg), _: void) op_contract.Error!op_contract.Need(SplitArg, Dims) {
    const qkv_f = facts.get(.qkv) orelse return error.InvalidShape;
    const b_f = facts.get(.b_in) orelse return error.InvalidShape;
    const a_f = facts.get(.a_in) orelse return error.InvalidShape;
    const cs_f = facts.get(.conv_state) orelse return error.InvalidShape;
    const cw_f = facts.get(.conv_w) orelse return error.InvalidShape;
    const al_f = facts.get(.a_log) orelse return error.InvalidShape;
    const dt_f = facts.get(.dt_bias) orelse return error.InvalidShape;
    const si_f = facts.get(.state_in) orelse return error.InvalidShape;
    const co_f = facts.get(.conv_out) orelse return error.InvalidShape;
    const so_f = facts.get(.state_out) orelse return error.InvalidShape;
    const y_f = facts.get(.y_out) orelse return error.InvalidShape;

    const s = try op_contract.checkedPosDimU32(qkv_f.shape[0]);
    if (s == 0 or s > 16) return error.InvalidShape;
    if (qkv_f.shape[1] != graphs.SUPPORTED_CONV_DIM) return error.InvalidShape;
    const v_dim: u32 = graphs.SUPPORTED_HV * graphs.SUPPORTED_DV;
    if (b_f.shape[0] != s or b_f.shape[1] != graphs.SUPPORTED_HV) return error.InvalidShape;
    if (a_f.shape[0] != s or a_f.shape[1] != graphs.SUPPORTED_HV) return error.InvalidShape;
    if (y_f.ndim == 2) {
        if (y_f.shape[0] != s or y_f.shape[1] != v_dim) return error.InvalidShape;
    } else if (y_f.ndim == 3) {
        if (y_f.shape[0] != s or y_f.shape[1] != graphs.SUPPORTED_HV or y_f.shape[2] != graphs.SUPPORTED_DV) return error.InvalidShape;
    } else return error.InvalidShape;

    const cs_need: u64 = 3 * graphs.SUPPORTED_CONV_DIM;
    const cw_need: u64 = graphs.SUPPORTED_CONV_DIM * 4;
    const st_need: u64 = @as(u64, graphs.SUPPORTED_HV) * graphs.SUPPORTED_DV * graphs.SUPPORTED_DK;
    if ((try flatElems(cs_f)) != cs_need) return error.InvalidShape;
    if ((try flatElems(co_f)) != cs_need) return error.InvalidShape;
    if ((try flatElems(cw_f)) != cw_need) return error.InvalidShape;
    if ((try flatElems(al_f)) != graphs.SUPPORTED_HV) return error.InvalidShape;
    if ((try flatElems(dt_f)) != graphs.SUPPORTED_HV) return error.InvalidShape;
    if ((try flatElems(si_f)) != st_need) return error.InvalidShape;
    if ((try flatElems(so_f)) != st_need) return error.InvalidShape;

    if (!op_contract.isByteOffsetAligned(si_f, 16) or
        !op_contract.isByteOffsetAligned(so_f, 16) or
        !op_contract.isByteOffsetAligned(y_f, 8))
    {
        return error.InvalidShape;
    }

    return .{
        .dims = .{ .s = s },
        .elems = .init(.{
            .qkv = @as(u64, s) * graphs.SUPPORTED_CONV_DIM,
            .b_in = @as(u64, s) * graphs.SUPPORTED_HV,
            .a_in = @as(u64, s) * graphs.SUPPORTED_HV,
            .conv_state = cs_need,
            .conv_w = cw_need,
            .a_log = graphs.SUPPORTED_HV,
            .dt_bias = graphs.SUPPORTED_HV,
            .state_in = st_need,
            .conv_out = cs_need,
            .state_out = st_need,
            .y_out = @as(u64, s) * v_dim,
        }),
    };
}

const SPLIT4_CONTRACT: op_contract.OpContract(SplitArg, Route, void, Dims) = .{
    .args = .init(.{
        .qkv = roBf16(2, 2),
        .b_in = roBf16(2, 2),
        .a_in = roBf16(2, 2),
        .conv_state = roBf16(2, 3),
        .conv_w = roBf16(2, 3),
        .a_log = roBf16(1, 1),
        .dt_bias = roBf16(1, 1),
        .state_in = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.range(3, 4), .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .conv_out = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.range(2, 3), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .state_out = .{ .role = .buffer_rw, .required = true, .rank = op_contract.Rank.range(3, 4), .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = @intFromEnum(SplitArg.state_in) },
        .y_out = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.range(2, 3), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
    }),
    .kernels = .init(.{ .metal = &.{
        gen.gdn_oq4e_decode_step_split4_s1_f32_metal_fn,
        gen.gdn_oq4e_decode_step_split4_s4_f32_metal_fn,
        gen.gdn_oq4e_decode_step_split4_s16_f32_metal_fn,
    } }),
    .dims = validateSplitDims,
};

pub fn split4BundleForS(s: u32) op_contract.Error!qs.KernelBundle {
    if (s == 0 or s > 16) return error.InvalidShape;
    if (s == 1) {
        return .{
            .fn_name_z = gen.gdn_oq4e_decode_step_split4_s1_f32_metal_fn,
            .msl_source = gen.gdn_oq4e_decode_step_split4_s1_f32_metal_msl,
            .math_mode = gen.gdn_oq4e_decode_step_split4_s1_f32_metal_math_mode,
        };
    }
    if (s <= 4) {
        return .{
            .fn_name_z = gen.gdn_oq4e_decode_step_split4_s4_f32_metal_fn,
            .msl_source = gen.gdn_oq4e_decode_step_split4_s4_f32_metal_msl,
            .math_mode = gen.gdn_oq4e_decode_step_split4_s4_f32_metal_math_mode,
        };
    }
    return .{
        .fn_name_z = gen.gdn_oq4e_decode_step_split4_s16_f32_metal_fn,
        .msl_source = gen.gdn_oq4e_decode_step_split4_s16_f32_metal_msl,
        .math_mode = gen.gdn_oq4e_decode_step_split4_s16_f32_metal_math_mode,
    };
}

pub fn split4SmemBytesForS(s: u32) op_contract.Error!u32 {
    if (s == 0 or s > 16) return error.InvalidShape;
    if (s == 1) return graphs.OQ4E_STEP_SPLIT4_S1_SMEM_BYTES;
    if (s <= 4) return graphs.OQ4E_STEP_SPLIT4_S4_SMEM_BYTES;
    return graphs.OQ4E_STEP_SPLIT4_S16_SMEM_BYTES;
}

pub fn encodeOq4eDecodeStepSplitStateWithPso(
    enc: *qs.Encoder,
    pso: qs.Pipeline,
    spec: Oq4eDecodeStepSplitStateSpec,
) DispatchError!DispatchResult {
    comptime {
        const r1 = graphs.graph_gdn_oq4e_decode_step_split4_s1_f32.single;
        const r4 = graphs.graph_gdn_oq4e_decode_step_split4_s4_f32.single;
        const r16 = graphs.graph_gdn_oq4e_decode_step_split4_s16_f32.single;
        for ([_][]const u8{
            "qkv", "b_in", "a_in", "conv_state", "conv_w", "a_log", "dt_bias",
            "state_in", "conv_out", "state_out", "y_out",
        }) |nm| {
            if (bufSlot(r1, nm) != bufSlot(r4, nm) or bufSlot(r1, nm) != bufSlot(r16, nm))
                @compileError("oq4e_decode_step_split4 buffer slot mismatch: " ++ nm);
        }
        if (paramsSlot(r1) != paramsSlot(r4) or paramsSlot(r1) != paramsSlot(r16))
            @compileError("oq4e_decode_step_split4 params slot mismatch");
    }
    const facts: op_contract.Facts(SplitArg) = .init(.{
        .qkv = spec.qkv.facts(),
        .b_in = spec.b_in.facts(),
        .a_in = spec.a_in.facts(),
        .conv_state = spec.conv_state.facts(),
        .conv_w = spec.conv_w.facts(),
        .a_log = spec.a_log.facts(),
        .dt_bias = spec.dt_bias.facts(),
        .state_in = spec.state_in.facts(),
        .conv_out = spec.conv_out.facts(),
        .state_out = spec.state_out.facts(),
        .y_out = spec.y_out.facts(),
    });
    const v = try op_contract.validate(&SPLIT4_CONTRACT, .metal, &facts, {});
    const bundle = try split4BundleForS(v.dims.s);
    if (pso.kernel_id != op_contract.kernelId(bundle.fn_name_z)) return error.UnvalidatedDispatch;
    const tg: [3]u32 = .{ 32, 8, 1 };
    const tg_threads: u32 = tg[0] * tg[1];
    if (pso.simd_width != 32) return error.OccupancyFloorFailed;
    if (pso.max_tg_threads < tg_threads) return error.OccupancyFloorFailed;

    const root = graphs.graph_gdn_oq4e_decode_step_split4_s1_f32.single;
    const grid: [3]u32 = .{ SPLIT4_DV_SPLIT, 1, graphs.SUPPORTED_HV };
    const p: Oq4eDecodeStepSplitParams = .{
        .s_steps = v.dims.s,
        .q_scale = @floatCast(1.0 / @sqrt(@as(f64, @floatFromInt(graphs.SUPPORTED_DK)))),
    };

    try enc.bindPipeline(v.ticket(), pso);
    try enc.setTensorReadOnly(spec.qkv, comptime bufSlot(root, "qkv"));
    try enc.setTensorReadOnly(spec.b_in, comptime bufSlot(root, "b_in"));
    try enc.setTensorReadOnly(spec.a_in, comptime bufSlot(root, "a_in"));
    try enc.setTensorReadOnly(spec.conv_state, comptime bufSlot(root, "conv_state"));
    try enc.setTensorReadOnly(spec.conv_w, comptime bufSlot(root, "conv_w"));
    try enc.setTensorReadOnly(spec.a_log, comptime bufSlot(root, "a_log"));
    try enc.setTensorReadOnly(spec.dt_bias, comptime bufSlot(root, "dt_bias"));
    try enc.setTensorReadOnly(spec.state_in, comptime bufSlot(root, "state_in"));
    try enc.setTensor(spec.conv_out, comptime bufSlot(root, "conv_out"));
    try enc.setTensor(spec.state_out, comptime bufSlot(root, "state_out"));
    try enc.setTensor(spec.y_out, comptime bufSlot(root, "y_out"));
    try enc.setValue(Oq4eDecodeStepSplitParams, &p, comptime paramsSlot(root));
    try enc.launchThreadgroups(v.ticket(), grid, tg);
    return .{
        .graph_name = common.graphNameFromBundle(bundle),
        .grid = grid,
        .tg = tg,
        .metrics = .{
            .max_total_threads_per_threadgroup = pso.max_tg_threads,
            .thread_execution_width = pso.simd_width,
            .static_tg_memory_bytes = try split4SmemBytesForS(v.dims.s),
        },
    };
}

pub fn encodeOq4eDecodeStepSplitState(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: Oq4eDecodeStepSplitStateSpec,
) DispatchError!DispatchResult {
    if (dev.vt.kind != .metal) return error.UnsupportedOperation;
    const qkv_f = spec.qkv.facts();
    if (qkv_f.ndim != 2) return error.InvalidShape;
    const s = try op_contract.checkedPosDimU32(qkv_f.shape[0]);
    const bundle = try split4BundleForS(s);
    const pso = try cache.getOrCompileBundle(dev, bundle);
    return encodeOq4eDecodeStepSplitStateWithPso(enc, pso, spec);
}

const NormGateArg = enum(u8) { y_in, z_in, norm_w, out };

fn validateNormGateDims(facts: *const op_contract.Facts(NormGateArg), eps: f32) op_contract.Error!op_contract.Need(NormGateArg, Dims) {
    if (!std.math.isFinite(eps) or eps < 0.0) return error.InvalidShape;
    const y_f = facts.get(.y_in) orelse return error.InvalidShape;
    const z_f = facts.get(.z_in) orelse return error.InvalidShape;
    const nw_f = facts.get(.norm_w) orelse return error.InvalidShape;
    const out_f = facts.get(.out) orelse return error.InvalidShape;

    const s = try op_contract.checkedPosDimU32(z_f.shape[0]);
    if (s == 0 or s > 16) return error.InvalidShape;
    const v_dim: u32 = graphs.SUPPORTED_HV * graphs.SUPPORTED_DV;
    if (z_f.shape[1] != v_dim) return error.InvalidShape;
    if (out_f.shape[0] != s or out_f.shape[1] != v_dim) return error.InvalidShape;
    if (y_f.ndim == 2) {
        if (y_f.shape[0] != s or y_f.shape[1] != v_dim) return error.InvalidShape;
    } else if (y_f.ndim == 3) {
        if (y_f.shape[0] != s or y_f.shape[1] != graphs.SUPPORTED_HV or y_f.shape[2] != graphs.SUPPORTED_DV) return error.InvalidShape;
    } else return error.InvalidShape;
    if ((try flatElems(nw_f)) != graphs.SUPPORTED_DV) return error.InvalidShape;

    if (!op_contract.isByteOffsetAligned(y_f, 8) or
        !op_contract.isByteOffsetAligned(z_f, 8) or
        !op_contract.isByteOffsetAligned(nw_f, 8) or
        !op_contract.isByteOffsetAligned(out_f, 8))
    {
        return error.InvalidShape;
    }

    return .{
        .dims = .{ .s = s },
        .elems = .init(.{
            .y_in = @as(u64, s) * v_dim,
            .z_in = @as(u64, s) * v_dim,
            .norm_w = graphs.SUPPORTED_DV,
            .out = @as(u64, s) * v_dim,
        }),
    };
}

const NORM_GATE_CONTRACT: op_contract.OpContract(NormGateArg, Route, f32, Dims) = .{
    .args = .init(.{
        .y_in = roBf16(2, 3),
        .z_in = roBf16(2, 2),
        .norm_w = roBf16(1, 1),
        .out = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
    }),
    .kernels = .init(.{ .metal = &.{gen.gdn_oq4e_norm_gate_bf16_metal_fn} }),
    .dims = validateNormGateDims,
};

pub fn encodeOq4eNormGate(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: Oq4eNormGateSpec,
) DispatchError!DispatchResult {
    if (dev.vt.kind != .metal) return error.UnsupportedOperation;
    const facts: op_contract.Facts(NormGateArg) = .init(.{
        .y_in = spec.y_in.facts(),
        .z_in = spec.z_in.facts(),
        .norm_w = spec.norm_w.facts(),
        .out = spec.out.facts(),
    });
    const v = try op_contract.validate(&NORM_GATE_CONTRACT, .metal, &facts, spec.eps);
    const bundle: qs.KernelBundle = .{
        .fn_name_z = gen.gdn_oq4e_norm_gate_bf16_metal_fn,
        .msl_source = gen.gdn_oq4e_norm_gate_bf16_metal_msl,
        .math_mode = gen.gdn_oq4e_norm_gate_bf16_metal_math_mode,
    };
    const pso = try cache.getOrCompileBundle(dev, bundle);
    if (pso.simd_width != 32) return error.OccupancyFloorFailed;
    if (pso.max_tg_threads < 32) return error.OccupancyFloorFailed;

    const root = graphs.graph_gdn_oq4e_norm_gate_bf16.single;
    const p: Oq4eNormGateParams = .{ .s_steps = v.dims.s, .eps = spec.eps };
    const grid: [3]u32 = .{ graphs.SUPPORTED_HV, v.dims.s, 1 };
    const tg: [3]u32 = .{ 32, 1, 1 };

    try enc.bindPipeline(v.ticket(), pso);
    try enc.setTensorReadOnly(spec.y_in, comptime bufSlot(root, "y_in"));
    try enc.setTensorReadOnly(spec.z_in, comptime bufSlot(root, "z_in"));
    try enc.setTensorReadOnly(spec.norm_w, comptime bufSlot(root, "norm_w"));
    try enc.setTensor(spec.out, comptime bufSlot(root, "out"));
    try enc.setValue(Oq4eNormGateParams, &p, comptime paramsSlot(root));
    try enc.launchThreadgroups(v.ticket(), grid, tg);
    return .{
        .graph_name = common.graphNameFromBundle(bundle),
        .grid = grid,
        .tg = tg,
        .metrics = .{
            .max_total_threads_per_threadgroup = pso.max_tg_threads,
            .thread_execution_width = pso.simd_width,
            .static_tg_memory_bytes = 0,
        },
    };
}

/// 2-dispatch split-DV oQ4e GDN step (128-TG coalesced F32 state recurrence + barrier +
/// `GdnOq4eNormGateCore`), bit-exact 0-ULP with `encodeOq4eDecodeStep` while scaling 32 -> 128 TGs.
pub fn encodeOq4eDecodeStepSplit2Disp(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: Oq4eDecodeStepSplit2DispSpec,
) DispatchError!DispatchResult {
    const res = try encodeOq4eDecodeStepSplitState(dev, cache, enc, .{
        .qkv = spec.qkv,
        .b_in = spec.b_in,
        .a_in = spec.a_in,
        .conv_state = spec.conv_state,
        .conv_w = spec.conv_w,
        .a_log = spec.a_log,
        .dt_bias = spec.dt_bias,
        .state_in = spec.state_in,
        .conv_out = spec.conv_out,
        .state_out = spec.state_out,
        .y_out = spec.y_scratch,
    });
    enc.memoryBarrierBuffers();
    _ = try encodeOq4eNormGate(dev, cache, enc, .{
        .y_in = spec.y_scratch,
        .z_in = spec.z_in,
        .norm_w = spec.norm_w,
        .out = spec.out,
        .eps = spec.eps,
    });
    return res;
}

test "gdn/oq4e_decode_step_split4: comptime ABI slots, domain, alignment, and aliasing contracts" {
    const r1 = graphs.graph_gdn_oq4e_decode_step_split4_s1_f32.single;
    try std.testing.expectEqual(@as(u32, 0), comptime bufSlot(r1, "qkv"));
    try std.testing.expectEqual(@as(u32, 7), comptime bufSlot(r1, "state_in"));
    try std.testing.expectEqual(@as(u32, 8), comptime bufSlot(r1, "conv_out"));
    try std.testing.expectEqual(@as(u32, 9), comptime bufSlot(r1, "state_out"));
    try std.testing.expectEqual(@as(u32, 10), comptime bufSlot(r1, "y_out"));
    try std.testing.expectEqual(@as(u32, 11), comptime paramsSlot(r1));

    const rng = graphs.graph_gdn_oq4e_norm_gate_bf16.single;
    try std.testing.expectEqual(@as(u32, 0), comptime bufSlot(rng, "y_in"));
    try std.testing.expectEqual(@as(u32, 1), comptime bufSlot(rng, "z_in"));
    try std.testing.expectEqual(@as(u32, 2), comptime bufSlot(rng, "norm_w"));
    try std.testing.expectEqual(@as(u32, 3), comptime bufSlot(rng, "out"));
    try std.testing.expectEqual(@as(u32, 4), comptime paramsSlot(rng));

    const mk = struct {
        fn facts(s: usize, state_inplace: bool) op_contract.Facts(SplitArg) {
            return .init(.{
                .qkv = common.makeFakeFacts(&.{ s, graphs.SUPPORTED_CONV_DIM }, .bfloat16, 1),
                .b_in = common.makeFakeFacts(&.{ s, graphs.SUPPORTED_HV }, .bfloat16, 2),
                .a_in = common.makeFakeFacts(&.{ s, graphs.SUPPORTED_HV }, .bfloat16, 3),
                .conv_state = common.makeFakeFacts(&.{ 3, graphs.SUPPORTED_CONV_DIM }, .bfloat16, 4),
                .conv_w = common.makeFakeFacts(&.{ graphs.SUPPORTED_CONV_DIM, 4 }, .bfloat16, 5),
                .a_log = common.makeFakeFacts(&.{graphs.SUPPORTED_HV}, .bfloat16, 6),
                .dt_bias = common.makeFakeFacts(&.{graphs.SUPPORTED_HV}, .bfloat16, 7),
                .state_in = common.makeFakeFacts(&.{ graphs.SUPPORTED_HV, graphs.SUPPORTED_DV, graphs.SUPPORTED_DK }, .float32, 8),
                .conv_out = common.makeFakeFacts(&.{ 3, graphs.SUPPORTED_CONV_DIM }, .bfloat16, 9),
                .state_out = common.makeFakeFacts(&.{ graphs.SUPPORTED_HV, graphs.SUPPORTED_DV, graphs.SUPPORTED_DK }, .float32, if (state_inplace) 8 else 10),
                .y_out = common.makeFakeFacts(&.{ s, graphs.SUPPORTED_HV * graphs.SUPPORTED_DV }, .bfloat16, 11),
            });
        }
    }.facts;

    for ([_]usize{ 1, 4, 16 }) |s| {
        const v_ip = try op_contract.validate(&SPLIT4_CONTRACT, .metal, &mk(s, true), {});
        try std.testing.expectEqual(@as(u32, @intCast(s)), v_ip.dims.s);
        const v_oop = try op_contract.validate(&SPLIT4_CONTRACT, .metal, &mk(s, false), {});
        try std.testing.expectEqual(@as(u32, @intCast(s)), v_oop.dims.s);
    }
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&SPLIT4_CONTRACT, .metal, &mk(17, true), {}));

    // conv_out == conv_state MUST fail closed (cross-TG race).
    var bad_conv = mk(1, true);
    bad_conv.set(.conv_out, common.makeFakeFacts(&.{ 3, graphs.SUPPORTED_CONV_DIM }, .bfloat16, 4));
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&SPLIT4_CONTRACT, .metal, &bad_conv, {}));

    // Unaligned state_in (< 16B) MUST fail closed.
    var bad_st_align = mk(1, false);
    var si_bad = common.makeFakeFacts(&.{ graphs.SUPPORTED_HV, graphs.SUPPORTED_DV, graphs.SUPPORTED_DK }, .float32, 8);
    si_bad.byte_offset = 4;
    bad_st_align.set(.state_in, si_bad);
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&SPLIT4_CONTRACT, .metal, &bad_st_align, {}));

    // Norm-gate contract: valid S=1..16, bad S=17 refused, aliasing out == y_in refused.
    const ok_ng: op_contract.Facts(NormGateArg) = .init(.{
        .y_in = common.makeFakeFacts(&.{ 4, graphs.SUPPORTED_HV, graphs.SUPPORTED_DV }, .bfloat16, 1),
        .z_in = common.makeFakeFacts(&.{ 4, graphs.SUPPORTED_HV * graphs.SUPPORTED_DV }, .bfloat16, 2),
        .norm_w = common.makeFakeFacts(&.{graphs.SUPPORTED_DV}, .bfloat16, 3),
        .out = common.makeFakeFacts(&.{ 4, graphs.SUPPORTED_HV * graphs.SUPPORTED_DV }, .bfloat16, 4),
    });
    const vng = try op_contract.validate(&NORM_GATE_CONTRACT, .metal, &ok_ng, 1e-6);
    try std.testing.expectEqual(@as(u32, 4), vng.dims.s);

    var bad_ng_alias = ok_ng;
    bad_ng_alias.set(.out, common.makeFakeFacts(&.{ 4, graphs.SUPPORTED_HV * graphs.SUPPORTED_DV }, .bfloat16, 1));
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&NORM_GATE_CONTRACT, .metal, &bad_ng_alias, 1e-6));
}
