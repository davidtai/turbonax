// SPDX-License-Identifier: Apache-2.0
//! CBC-validated typed runtime dispatcher for `Hint4lUnpackV43Core` (HINT4L G16-M8 -> INT8
//! unpack with `SPLIT2` row-slice support).

const std = @import("std");
const qs = @import("quicksilver");
const fusion = @import("quickgroup_fusion");
const fusion_gen = @import("turbonax_fusion_generated");
const graphs = @import("graphs.zig");

const op_contract = qs.op_contract;

pub const Hint4lUnpackParams = graphs.Hint4lUnpackParams;

pub const UnpackSpec = struct {
    /// Packed 4-bit weights `[src_rows, K / 2]` uint8 (`src_rows >= row_off + total_rows`).
    w_pack: qs.Tensor,
    /// Per-16-element LUT row selector `[src_rows, K / 16]` uint8 (`src_rows >= row_off + total_rows`).
    m_scales: qs.Tensor,
    /// Output unpacked INT8 `[total_rows, K]` int8.
    q_out: qs.Tensor,
    /// Starting source row offset for `SPLIT2` slice unpacking (default 0).
    row_off: u32 = 0,
};

pub const DispatchResult = struct {
    grid: [3]u32,
    tg: [3]u32,
    max_tg_threads: u32,
};

pub const DispatchError = qs.Error || op_contract.Error || error{
    OccupancyFloorViolated,
};

pub const Route = enum(u8) { metal };
pub const Arg = enum(u8) { w_pack, m_scales, q_out };
const Dims = struct { total_rows: u32, k_dim: u32, row_off: u32 };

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

fn validateDims(facts: *const op_contract.Facts(Arg), row_off: u32) op_contract.Error!op_contract.Need(Arg, Dims) {
    const wf = facts.get(.w_pack) orelse return error.InvalidShape;
    const mf = facts.get(.m_scales) orelse return error.InvalidShape;
    const qf = facts.get(.q_out) orelse return error.InvalidShape;

    const total_rows = try op_contract.checkedPosDimU32(qf.shape[0]);
    const k_dim = try op_contract.checkedPosDimU32(qf.shape[1]);
    if (k_dim < 256 or (k_dim % 256) != 0) return error.InvalidShape;

    const src_rows = try op_contract.checkedPosDimU32(wf.shape[0]);
    const need_src_rows = std.math.add(u64, row_off, total_rows) catch return error.InvalidShape;
    if (@as(u64, src_rows) < need_src_rows) return error.InvalidShape;
    if (wf.shape[1] != k_dim / 2) return error.InvalidShape;

    const ms_rows = try op_contract.checkedPosDimU32(mf.shape[0]);
    if (@as(u64, ms_rows) < need_src_rows) return error.InvalidShape;
    if (mf.shape[1] != k_dim / 16) return error.InvalidShape;

    const w_elems = try op_contract.checkedMulU64(src_rows, k_dim / 2);
    const m_elems = try op_contract.checkedMulU64(ms_rows, k_dim / 16);
    const q_elems = try op_contract.checkedMulU64(total_rows, k_dim);

    return .{
        .dims = .{ .total_rows = total_rows, .k_dim = k_dim, .row_off = row_off },
        .elems = .init(.{
            .w_pack = w_elems,
            .m_scales = m_elems,
            .q_out = q_elems,
        }),
    };
}

const CONTRACT: op_contract.OpContract(Arg, Route, u32, Dims) = .{
    .args = .init(.{
        .w_pack = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.uint8), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .m_scales = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.uint8), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .q_out = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.int8), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
    }),
    .kernels = .init(.{ .metal = &.{fusion_gen.nax_int8_hint4l_g16_m8_unpack_i8_metal_fn} }),
    .dims = validateDims,
};

pub fn encodeUnpackG16M8(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: UnpackSpec,
) DispatchError!DispatchResult {
    const facts: op_contract.Facts(Arg) = .init(.{
        .w_pack = spec.w_pack.facts(),
        .m_scales = spec.m_scales.facts(),
        .q_out = spec.q_out.facts(),
    });
    const v = try op_contract.validate(&CONTRACT, .metal, &facts, spec.row_off);
    const pso = try cache.getOrCompileBundle(dev, .{
        .fn_name_z = fusion_gen.nax_int8_hint4l_g16_m8_unpack_i8_metal_fn,
        .msl_source = fusion_gen.nax_int8_hint4l_g16_m8_unpack_i8_metal_msl,
        .math_mode = fusion_gen.nax_int8_hint4l_g16_m8_unpack_i8_metal_math_mode,
    });
    if (pso.max_tg_threads < 256) return error.OccupancyFloorViolated;

    const root = graphs.graph_nax_int8_hint4l_g16_m8_unpack_i8.single;
    const p: Hint4lUnpackParams = .{
        .total_rows = v.dims.total_rows,
        .k_dim = v.dims.k_dim,
        .row_off = v.dims.row_off,
    };
    const total_chunks16: u64 = @as(u64, v.dims.total_rows) * @as(u64, v.dims.k_dim / 16);
    const grid_x: u32 = @intCast((total_chunks16 + 2047) / 2048);
    const grid: [3]u32 = .{ grid_x, 1, 1 };
    const tg: [3]u32 = .{ 256, 1, 1 };

    try enc.bindPipeline(v.ticket(), pso);
    try enc.setTensorReadOnly(spec.w_pack, comptime bufSlot(root, "w_pack"));
    try enc.setTensorReadOnly(spec.m_scales, comptime bufSlot(root, "m_scales"));
    try enc.setTensor(spec.q_out, comptime bufSlot(root, "q_out"));
    try enc.setValue(Hint4lUnpackParams, &p, comptime paramsSlot(root));
    try enc.launchThreadgroups(v.ticket(), grid, tg);
    return .{ .grid = grid, .tg = tg, .max_tg_threads = pso.max_tg_threads };
}

test "hint4l_unpack_dispatch: ABI slots and parameter size" {
    const root = graphs.graph_nax_int8_hint4l_g16_m8_unpack_i8.single;
    try std.testing.expectEqual(@as(usize, 12), @sizeOf(Hint4lUnpackParams));
    try std.testing.expectEqual(@as(u32, 3), comptime paramsSlot(root));
}
