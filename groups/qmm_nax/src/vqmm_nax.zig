// SPDX-License-Identifier: Apache-2.0
//! Fail-closed OpContract dispatcher for `VqmmNaxM16Core` (verify QMM NAX m16 tile).

const std = @import("std");
const qs = @import("quicksilver");
const fusion = @import("quickgroup_fusion");
const gen = @import("turbonax_fusion_generated");
const graphs = @import("graphs.zig");

const op_contract = qs.op_contract;

pub const VqmmNaxM16Params = graphs.VqmmNaxM16Params;

pub const Spec = struct {
    x_in: qs.Tensor,
    w_q: qs.Tensor,
    scales: qs.Tensor,
    biases: qs.Tensor,
    y_out: qs.Tensor,
    bits: u32,
    group_size: u32,
};

pub const DispatchResult = struct {
    grid: [3]u32,
    tg: [3]u32,
    max_tg_threads: u32,
    bundle_index: usize,
};

pub const DispatchError = error{
    OccupancyFloorViolated,
} || op_contract.Error || qs.Error;

const Arg = enum(u8) { x_in, w_q, scales, biases, y_out };
const Route = enum(u8) { metal };
const Meta = struct { bits: u32, group_size: u32 };
const Dims = struct { n: u32, k: u32, gs_shift: u32, bits: u32, is_f16: bool };

fn slotIndex(comptime root: fusion.tree.Root, comptime name: []const u8) u32 {
    return comptime blk: {
        const abi = fusion.params.deriveRootAbiLayout(root, .metal);
        for (abi.buffers) |b| if (std.mem.eql(u8, b.name, name)) break :blk b.index;
        @compileError("missing buffer slot: " ++ name);
    };
}

fn paramsSlot(comptime root: fusion.tree.Root) u32 {
    return comptime fusion.params.deriveRootAbiLayout(root, .metal).params_buffer_index;
}

fn makeBundle(comptime name: []const u8) qs.KernelBundle {
    return .{
        .fn_name_z = @field(gen, name ++ "_metal_fn"),
        .msl_source = @field(gen, name ++ "_metal_msl"),
        .math_mode = @field(gen, name ++ "_metal_math_mode"),
    };
}

pub fn allServedBundles() []const qs.KernelBundle {
    const S = struct {
        const list = [_]qs.KernelBundle{
            makeBundle("vqmm_nax_m16_b4_bf16"),
            makeBundle("vqmm_nax_m16_b5_bf16"),
            makeBundle("vqmm_nax_m16_b6_bf16"),
            makeBundle("vqmm_nax_m16_b8_bf16"),
            makeBundle("vqmm_nax_m16_b4_f16"),
            makeBundle("vqmm_nax_m16_b5_f16"),
            makeBundle("vqmm_nax_m16_b6_f16"),
            makeBundle("vqmm_nax_m16_b8_f16"),
        };
    };
    return &S.list;
}

fn validateDims(facts: *const op_contract.Facts(Arg), meta: Meta) op_contract.Error!op_contract.Need(Arg, Dims) {
    if (meta.bits != 4 and meta.bits != 5 and meta.bits != 6 and meta.bits != 8) return error.InvalidShape;
    const gs_shift: u32 = switch (meta.group_size) {
        32 => 5,
        64 => 6,
        128 => 7,
        else => return error.InvalidShape,
    };
    const xf = facts.get(.x_in) orelse return error.InvalidShape;
    const wf = facts.get(.w_q) orelse return error.InvalidShape;
    const sf = facts.get(.scales) orelse return error.InvalidShape;
    const bf = facts.get(.biases) orelse return error.InvalidShape;
    const yf = facts.get(.y_out) orelse return error.InvalidShape;

    if (!op_contract.isByteOffsetAligned(xf, 2) or
        !op_contract.isByteOffsetAligned(wf, 4) or
        !op_contract.isByteOffsetAligned(sf, 2) or
        !op_contract.isByteOffsetAligned(bf, 2) or
        !op_contract.isByteOffsetAligned(yf, 2))
    {
        return error.InvalidShape;
    }

    const m = try op_contract.checkedPosDimU32(xf.shape[0]);
    const k = try op_contract.checkedPosDimU32(xf.shape[1]);
    const n = try op_contract.checkedPosDimU32(wf.shape[0]);
    if (m != 16 or (k % 128) != 0 or (n % 32) != 0) return error.InvalidShape;
    const w_cols = (k * meta.bits) / 32;
    const k_groups = k >> @intCast(gs_shift);
    if (wf.shape[1] != w_cols) return error.InvalidShape;
    if (sf.shape[0] != n or sf.shape[1] != k_groups) return error.InvalidShape;
    if (bf.shape[0] != n or bf.shape[1] != k_groups) return error.InvalidShape;
    if (yf.shape[0] != 16 or yf.shape[1] != n) return error.InvalidShape;

    return .{
        .dims = .{ .n = n, .k = k, .gs_shift = gs_shift, .bits = meta.bits, .is_f16 = xf.dtype == .float16 },
        .elems = .init(.{
            .x_in = try op_contract.checkedMulU64(16, k),
            .w_q = try op_contract.checkedMulU64(n, w_cols),
            .scales = try op_contract.checkedMulU64(n, k_groups),
            .biases = try op_contract.checkedMulU64(n, k_groups),
            .y_out = try op_contract.checkedMulU64(16, n),
        }),
    };
}

const F16_OR_BF16 = op_contract.DTypeSet.fromSlice(&.{ .bfloat16, .float16 });

const VQMM_CONTRACT: op_contract.OpContract(Arg, Route, Meta, Dims) = .{
    .args = .init(.{
        .x_in = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = F16_OR_BF16, .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .w_q = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.uint32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .scales = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = F16_OR_BF16, .dtype_as = @intFromEnum(Arg.x_in), .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .biases = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = F16_OR_BF16, .dtype_as = @intFromEnum(Arg.x_in), .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .y_out = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = F16_OR_BF16, .dtype_as = @intFromEnum(Arg.x_in), .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
    }),
    .kernels = .init(.{ .metal = &.{
        gen.vqmm_nax_m16_b4_bf16_metal_fn,
        gen.vqmm_nax_m16_b5_bf16_metal_fn,
        gen.vqmm_nax_m16_b6_bf16_metal_fn,
        gen.vqmm_nax_m16_b8_bf16_metal_fn,
        gen.vqmm_nax_m16_b4_f16_metal_fn,
        gen.vqmm_nax_m16_b5_f16_metal_fn,
        gen.vqmm_nax_m16_b6_f16_metal_fn,
        gen.vqmm_nax_m16_b8_f16_metal_fn,
    } }),
    .dims = validateDims,
};

fn selectBundleIdx(bits: u32, is_f16: bool) usize {
    const b_idx: usize = switch (bits) {
        4 => 0,
        5 => 1,
        6 => 2,
        8 => 3,
        else => unreachable,
    };
    return (if (is_f16) @as(usize, 4) else @as(usize, 0)) + b_idx;
}

fn compilePipelineFc(
    dev: qs.Device,
    pcache: *qs.PipelineCache,
    bundle: qs.KernelBundle,
    fc: *const qs.FnConstants,
) DispatchError!qs.Pipeline {
    if (dev.vt.kind != .metal) return error.UnsupportedOperation;
    const target = bundle.sourceFor(dev.vt.kind) orelse return error.UnsupportedOperation;
    return pcache.getOrCompileStaticFc(dev, target.lang, target.src, bundle.fn_name_z, bundle.math_mode, fc);
}

pub fn encodeVqmmNaxM16(
    dev: qs.Device,
    pcache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: Spec,
) DispatchError!DispatchResult {
    const facts: op_contract.Facts(Arg) = .init(.{
        .x_in = spec.x_in.facts(),
        .w_q = spec.w_q.facts(),
        .scales = spec.scales.facts(),
        .biases = spec.biases.facts(),
        .y_out = spec.y_out.facts(),
    });
    const v = try op_contract.validate(&VQMM_CONTRACT, .metal, &facts, .{ .bits = spec.bits, .group_size = spec.group_size });
    const bundle_idx = selectBundleIdx(v.dims.bits, v.dims.is_f16);
    var fc: qs.FnConstants = .none;
    try fc.putInt32(0, @intCast(v.dims.n));
    try fc.putInt32(1, @intCast(v.dims.k));
    try fc.putUint32(2, v.dims.gs_shift);
    const pso = try compilePipelineFc(dev, pcache, allServedBundles()[bundle_idx], &fc);
    if (pso.max_tg_threads < 256) return error.OccupancyFloorViolated;

    const root = graphs.graph_vqmm_nax_m16_b4_bf16.single;
    const p: VqmmNaxM16Params = .{ .qs__empty = 0 };
    const grid: [3]u32 = .{ v.dims.n / 32, 1, 1 };
    const tg: [3]u32 = .{ 256, 1, 1 };

    try enc.bindPipeline(v.ticket(), pso);
    try enc.setTensorReadOnly(spec.x_in, comptime slotIndex(root, "x_in"));
    try enc.setTensorReadOnly(spec.w_q, comptime slotIndex(root, "w_q"));
    try enc.setTensorReadOnly(spec.scales, comptime slotIndex(root, "scales"));
    try enc.setTensorReadOnly(spec.biases, comptime slotIndex(root, "biases"));
    try enc.setTensor(spec.y_out, comptime slotIndex(root, "y_out"));
    try enc.setValue(VqmmNaxM16Params, &p, comptime paramsSlot(root));
    try enc.launchThreadgroups(v.ticket(), grid, tg);
    return .{ .grid = grid, .tg = tg, .max_tg_threads = pso.max_tg_threads, .bundle_index = bundle_idx };
}

test "host: vqmm_nax contract validation and refusals" {
    try std.testing.expectEqual(@as(usize, 8), allServedBundles().len);
    const tx = op_contract.ArgFacts{ .buffer_id = 1, .byte_offset = 0, .dtype = .bfloat16, .ndim = 2, .shape = .{ 16, 128, 0, 0, 0, 0, 0, 0 }, .strides = .{ 128, 1, 0, 0, 0, 0, 0, 0 } };
    const tw = op_contract.ArgFacts{ .buffer_id = 2, .byte_offset = 0, .dtype = .uint32, .ndim = 2, .shape = .{ 32, 16, 0, 0, 0, 0, 0, 0 }, .strides = .{ 16, 1, 0, 0, 0, 0, 0, 0 } };
    const ts = op_contract.ArgFacts{ .buffer_id = 3, .byte_offset = 0, .dtype = .bfloat16, .ndim = 2, .shape = .{ 32, 2, 0, 0, 0, 0, 0, 0 }, .strides = .{ 2, 1, 0, 0, 0, 0, 0, 0 } };
    const tb = op_contract.ArgFacts{ .buffer_id = 4, .byte_offset = 0, .dtype = .bfloat16, .ndim = 2, .shape = .{ 32, 2, 0, 0, 0, 0, 0, 0 }, .strides = .{ 2, 1, 0, 0, 0, 0, 0, 0 } };
    const ty = op_contract.ArgFacts{ .buffer_id = 5, .byte_offset = 0, .dtype = .bfloat16, .ndim = 2, .shape = .{ 16, 32, 0, 0, 0, 0, 0, 0 }, .strides = .{ 32, 1, 0, 0, 0, 0, 0, 0 } };

    const ok: op_contract.Facts(Arg) = .init(.{ .x_in = tx, .w_q = tw, .scales = ts, .biases = tb, .y_out = ty });
    _ = try op_contract.validate(&VQMM_CONTRACT, .metal, &ok, .{ .bits = 4, .group_size = 64 });
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&VQMM_CONTRACT, .metal, &ok, .{ .bits = 3, .group_size = 64 }));
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&VQMM_CONTRACT, .metal, &ok, .{ .bits = 4, .group_size = 16 }));
    const ty_alias = op_contract.ArgFacts{ .buffer_id = 1, .byte_offset = 0, .dtype = .bfloat16, .ndim = 2, .shape = .{ 16, 32, 0, 0, 0, 0, 0, 0 }, .strides = .{ 32, 1, 0, 0, 0, 0, 0, 0 } };
    const aliased: op_contract.Facts(Arg) = .init(.{ .x_in = tx, .w_q = tw, .scales = ts, .biases = tb, .y_out = ty_alias });
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&VQMM_CONTRACT, .metal, &aliased, .{ .bits = 4, .group_size = 64 }));

    var tw_bad = tw;
    tw_bad.byte_offset = 2;
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&VQMM_CONTRACT, .metal, &.init(.{ .x_in = tx, .w_q = tw_bad, .scales = ts, .biases = tb, .y_out = ty }), .{ .bits = 4, .group_size = 64 }));
    tw_bad.byte_offset = 4;
    _ = try op_contract.validate(&VQMM_CONTRACT, .metal, &.init(.{ .x_in = tx, .w_q = tw_bad, .scales = ts, .biases = tb, .y_out = ty }), .{ .bits = 4, .group_size = 64 });
}
