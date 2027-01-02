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

/// Single-owner contract row ceiling for `encodeOq4eDecodeStep` (`1..16` rows).
pub const MAX_ROWS: u32 = 16;

pub const Oq4eDecodeStepParams = graphs.Oq4eDecodeStepParams;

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
    if (s == 0 or s > MAX_ROWS) return error.InvalidShape;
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

    // Fail-closed 16B alignment guard for coalesced `float4` state loads/stores (`M = 1` 32-SG path).
    if ((si_f.byte_offset % 16) != 0 or (so_f.byte_offset % 16) != 0) return error.InvalidShape;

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
    // Gate 32-SG coalesced float4 (NT = 1024) strictly to M = 1 (kMaxS == 1); keep 16-SG (NT = 512)
    // verbatim for M = 2..16 (kMaxS = 4, 16).
    const tg: [3]u32 = if (v.dims.s == 1)
        .{ 32, graphs.SUPPORTED_DV / 4, 1 }
    else
        .{ 32, graphs.SUPPORTED_DV / 8, 1 };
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

test "oq4e_decode_step: MAX_ROWS contract boundary accepts 1..16 and refuses 17" {
    const mk = struct {
        fn f(dims: []const i32, dtype: qs.DType, buf_id: u64) op_contract.ArgFacts {
            var shape: [8]i32 = @splat(0);
            var strides: [8]i64 = @splat(0);
            var stride: i64 = 1;
            var i: usize = dims.len;
            while (i > 0) {
                i -= 1;
                shape[i] = dims[i];
                strides[i] = stride;
                stride *= dims[i];
            }
            return .{
                .ndim = @intCast(dims.len),
                .shape = shape,
                .strides = strides,
                .dtype = dtype,
                .buf_id = buf_id,
                .byte_offset = 0,
                .buf_len_bytes = @as(usize, @intCast(stride)) * dtype.byteSize(),
            };
        }
        fn factsFor(s: i32) op_contract.Facts(Arg) {
            const v_dim: i32 = @intCast(graphs.SUPPORTED_HV * graphs.SUPPORTED_DV);
            const hv: i32 = @intCast(graphs.SUPPORTED_HV);
            const dv: i32 = @intCast(graphs.SUPPORTED_DV);
            const dk: i32 = @intCast(graphs.SUPPORTED_DK);
            const cd: i32 = @intCast(graphs.SUPPORTED_CONV_DIM);
            return .init(.{
                .qkv = f(&.{ s, cd }, .bfloat16, 1),
                .z_in = f(&.{ s, v_dim }, .bfloat16, 2),
                .b_in = f(&.{ s, hv }, .bfloat16, 3),
                .a_in = f(&.{ s, hv }, .bfloat16, 4),
                .conv_state = f(&.{ 3, cd }, .bfloat16, 5),
                .conv_w = f(&.{ cd, 4 }, .bfloat16, 6),
                .a_log = f(&.{hv}, .bfloat16, 7),
                .dt_bias = f(&.{hv}, .bfloat16, 8),
                .state_in = f(&.{ hv, dv, dk }, .float32, 9),
                .norm_w = f(&.{dv}, .bfloat16, 10),
                .conv_out = f(&.{ 3, cd }, .bfloat16, 11),
                .state_out = f(&.{ hv, dv, dk }, .float32, 12),
                .out = f(&.{ s, v_dim }, .bfloat16, 13),
            });
        }
    };

    try std.testing.expectEqual(@as(u32, 16), MAX_ROWS);
    const ok = mk.factsFor(@intCast(MAX_ROWS));
    const v = try op_contract.validate(&CONTRACT, .metal, &ok, {});
    try std.testing.expectEqual(MAX_ROWS, v.dims.s);

    const too_many = mk.factsFor(@intCast(MAX_ROWS + 1));
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&CONTRACT, .metal, &too_many, {}));
}
