// SPDX-License-Identifier: Apache-2.0
//! Fail-closed OpContract dispatcher for `QmvNax2NarrowCore` (2-bit group-128 NAX narrow QMV).

const std = @import("std");
const qs = @import("quicksilver");
const fusion = @import("quickgroup_fusion");
const gen = @import("turbonax_fusion_generated");
const graphs = @import("graphs.zig");

const op_contract = qs.op_contract;

pub const QmvNax2Params = graphs.QmvNax2Params;
pub const MIN_ROWS: u32 = 6;
pub const DEFAULT_MAX_ROWS: u32 = 16;

pub const Form = enum { decline, narrow };

/// Policy rule matching v1 `qmv_nax2.formFor`.
pub fn formFor(nax: bool, bits: u32, group_size: u32, m: u32, n: u32, k: u32, max_rows: u32) Form {
    if (bits != 2 or group_size != 128 or !nax) return .decline;
    if (m < MIN_ROWS or m > max_rows) return .decline;
    if ((k % 128) != 0 or (n % 32) != 0) return .decline;
    return .narrow;
}

pub const Spec = struct {
    x_in: qs.Tensor,
    w_q: qs.Tensor,
    scales: qs.Tensor,
    biases: qs.Tensor,
    y_out: qs.Tensor,
    /// When true and dtype is `float16`, uses the bit-identical half2 dequant path (`HDQ=1`).
    half_dq: bool = true,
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
const Dims = struct { m: u32, n: u32, k: u32, is_f16: bool };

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
            makeBundle("qmv_nax2_narrow_f16_hdq"),
            makeBundle("qmv_nax2_narrow_f16_f32dq"),
            makeBundle("qmv_nax2_narrow_bf16"),
        };
    };
    return &S.list;
}

fn validateDims(facts: *const op_contract.Facts(Arg), _: void) op_contract.Error!op_contract.Need(Arg, Dims) {
    const xf = facts.get(.x_in) orelse return error.InvalidShape;
    const wf = facts.get(.w_q) orelse return error.InvalidShape;
    const sf = facts.get(.scales) orelse return error.InvalidShape;
    const bf = facts.get(.biases) orelse return error.InvalidShape;
    const yf = facts.get(.y_out) orelse return error.InvalidShape;

    // `w_q` is loaded through `device uint4*` (16-byte aligned); `x_in`, `scales`, `biases`, `y_out` as `device T*` (2-byte aligned).
    if (!op_contract.isByteOffsetAligned(xf, 2) or
        !op_contract.isByteOffsetAligned(wf, 16) or
        !op_contract.isByteOffsetAligned(sf, 2) or
        !op_contract.isByteOffsetAligned(bf, 2) or
        !op_contract.isByteOffsetAligned(yf, 2))
    {
        return error.InvalidShape;
    }

    const m = try op_contract.checkedPosDimU32(xf.shape[0]);
    const k = try op_contract.checkedPosDimU32(xf.shape[1]);
    const n = try op_contract.checkedPosDimU32(wf.shape[0]);
    if ((k % 128) != 0 or (n % 32) != 0) return error.InvalidShape;
    const kw = k / 16;
    const kg = k / 128;
    if (wf.shape[1] != kw) return error.InvalidShape;
    if (sf.shape[0] != n or sf.shape[1] != kg) return error.InvalidShape;
    if (bf.shape[0] != n or bf.shape[1] != kg) return error.InvalidShape;
    if (yf.shape[0] != m or yf.shape[1] != n) return error.InvalidShape;

    return .{
        .dims = .{ .m = m, .n = n, .k = k, .is_f16 = xf.dtype == .float16 },
        .elems = .init(.{
            .x_in = try op_contract.checkedMulU64(m, k),
            .w_q = try op_contract.checkedMulU64(n, kw),
            .scales = try op_contract.checkedMulU64(n, kg),
            .biases = try op_contract.checkedMulU64(n, kg),
            .y_out = try op_contract.checkedMulU64(m, n),
        }),
    };
}

const F16_OR_BF16 = op_contract.DTypeSet.fromSlice(&.{ .bfloat16, .float16 });

const QMV2_CONTRACT: op_contract.OpContract(Arg, Route, void, Dims) = .{
    .args = .init(.{
        .x_in = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = F16_OR_BF16, .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .w_q = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.uint32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .scales = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = F16_OR_BF16, .dtype_as = @intFromEnum(Arg.x_in), .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .biases = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = F16_OR_BF16, .dtype_as = @intFromEnum(Arg.x_in), .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .y_out = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = F16_OR_BF16, .dtype_as = @intFromEnum(Arg.x_in), .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
    }),
    .kernels = .init(.{ .metal = &.{
        gen.qmv_nax2_narrow_f16_hdq_metal_fn,
        gen.qmv_nax2_narrow_f16_f32dq_metal_fn,
        gen.qmv_nax2_narrow_bf16_metal_fn,
    } }),
    .dims = validateDims,
};

pub fn encodeQmvNax2Narrow(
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
    const v = try op_contract.validate(&QMV2_CONTRACT, .metal, &facts, {});
    const bundle_idx: usize = if (!v.dims.is_f16)
        2
    else if (spec.half_dq)
        0
    else
        1;
    const pso = try pcache.getOrCompileBundle(dev, allServedBundles()[bundle_idx]);
    if (pso.max_tg_threads < 128) return error.OccupancyFloorViolated;

    const root = graphs.graph_qmv_nax2_narrow_f16_hdq.single;
    const p: QmvNax2Params = .{ .m_dim = v.dims.m, .n_dim = v.dims.n, .k_dim = v.dims.k };
    const grid: [3]u32 = .{ (v.dims.n + 63) / 64, (v.dims.m + 15) / 16, 1 };
    const tg: [3]u32 = .{ 128, 1, 1 };

    try enc.bindPipeline(v.ticket(), pso);
    try enc.setTensorReadOnly(spec.x_in, comptime slotIndex(root, "x_in"));
    try enc.setTensorReadOnly(spec.w_q, comptime slotIndex(root, "w_q"));
    try enc.setTensorReadOnly(spec.scales, comptime slotIndex(root, "scales"));
    try enc.setTensorReadOnly(spec.biases, comptime slotIndex(root, "biases"));
    try enc.setTensor(spec.y_out, comptime slotIndex(root, "y_out"));
    try enc.setValue(QmvNax2Params, &p, comptime paramsSlot(root));
    try enc.launchThreadgroups(v.ticket(), grid, tg);
    return .{ .grid = grid, .tg = tg, .max_tg_threads = pso.max_tg_threads, .bundle_index = bundle_idx };
}

test "host: qmv_nax2 formFor and contract validation" {
    try std.testing.expectEqual(@as(usize, 3), allServedBundles().len);
    for ([_]u32{ 1, 4, 5, 17 }) |m| {
        try std.testing.expectEqual(Form.decline, formFor(true, 2, 128, m, 17408, 5120, DEFAULT_MAX_ROWS));
    }
    for ([_]u32{ 6, 9, 12, 16 }) |m| {
        try std.testing.expectEqual(Form.narrow, formFor(true, 2, 128, m, 17408, 5120, DEFAULT_MAX_ROWS));
    }
    try std.testing.expectEqual(Form.decline, formFor(false, 2, 128, 12, 17408, 5120, DEFAULT_MAX_ROWS));
    try std.testing.expectEqual(Form.decline, formFor(true, 4, 128, 12, 17408, 5120, DEFAULT_MAX_ROWS));
    try std.testing.expectEqual(Form.decline, formFor(true, 2, 64, 12, 17408, 5120, DEFAULT_MAX_ROWS));

    // Alignment refusals: `w_q` requires 16-byte alignment (`device uint4*` loads); 4/8/12-byte offsets fail closed.
    const tx = op_contract.ArgFacts{ .buffer_id = 1, .byte_offset = 0, .dtype = .float16, .ndim = 2, .shape = .{ 12, 128, 0, 0, 0, 0, 0, 0 }, .strides = .{ 128, 1, 0, 0, 0, 0, 0, 0 } };
    const tw = op_contract.ArgFacts{ .buffer_id = 2, .byte_offset = 0, .dtype = .uint32, .ndim = 2, .shape = .{ 32, 8, 0, 0, 0, 0, 0, 0 }, .strides = .{ 8, 1, 0, 0, 0, 0, 0, 0 } };
    const ts = op_contract.ArgFacts{ .buffer_id = 3, .byte_offset = 0, .dtype = .float16, .ndim = 2, .shape = .{ 32, 1, 0, 0, 0, 0, 0, 0 }, .strides = .{ 1, 1, 0, 0, 0, 0, 0, 0 } };
    const tb = op_contract.ArgFacts{ .buffer_id = 4, .byte_offset = 0, .dtype = .float16, .ndim = 2, .shape = .{ 32, 1, 0, 0, 0, 0, 0, 0 }, .strides = .{ 1, 1, 0, 0, 0, 0, 0, 0 } };
    const ty = op_contract.ArgFacts{ .buffer_id = 5, .byte_offset = 0, .dtype = .float16, .ndim = 2, .shape = .{ 12, 32, 0, 0, 0, 0, 0, 0 }, .strides = .{ 32, 1, 0, 0, 0, 0, 0, 0 } };
    _ = try op_contract.validate(&QMV2_CONTRACT, .metal, &.init(.{ .x_in = tx, .w_q = tw, .scales = ts, .biases = tb, .y_out = ty }), {});
    for ([_]usize{ 4, 8, 12 }) |bad_off| {
        var tw_bad = tw;
        tw_bad.byte_offset = bad_off;
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&QMV2_CONTRACT, .metal, &.init(.{ .x_in = tx, .w_q = tw_bad, .scales = ts, .biases = tb, .y_out = ty }), {}));
    }
    var tw_ok = tw;
    tw_ok.byte_offset = 16;
    _ = try op_contract.validate(&QMV2_CONTRACT, .metal, &.init(.{ .x_in = tx, .w_q = tw_ok, .scales = ts, .biases = tb, .y_out = ty }), {});
}
