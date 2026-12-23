// SPDX-License-Identifier: Apache-2.0
//! Fail-closed Quicksilver CBC runtime dispatch for `hint8_moe_swiglu_rot` (`Fwht256RowCore`).
//!
//! Computes fused SwiGLU + SplitMix64 sign flip + 256-point FWHT rotation on `[M, 2*INTER] bf16`
//! gate/up pairs into `[M, INTER] bf16` pre-rotated activations.
//!
//! ## Ordering contract (`hint8_moe_swiglu_rot_dep` replacement)
//! Both `hint8_moe_swiglu_rot` and `hint8_moe_swiglu_rot_dep` map to the single non-dep graph
//! `nax_int8_moe_swiglu_rot_512_bf16` (`encodeSwigluRot` takes no dummy `DEP` buffer). In v1,
//! `DEP` existed solely to enforce read-after-write ordering in MLX's graph scheduler after an
//! in-place Stage-1 write. Under Quicksilver's explicit single-CommandBuffer encoder, the caller
//! MUST issue `enc.memoryBarrierBuffers()` between the preceding producer of `y1` and
//! `encodeSwigluRot` whenever `y1` was written earlier in the same compute encoder.
//!
//! Refuses any `M == 0`, any `INTER != SUPPORTED_INTER` (`512`, matching the single compiled
//! served graph `nax_int8_moe_swiglu_rot_512_bf16`), mismatched `y1.shape[1] != 2 * act_rot.shape[1]`,
//! wrong dtypes, non-contiguous layouts, or aliasing output buffers.

const std = @import("std");
const qs = @import("quicksilver");
const fusion = @import("quickgroup_fusion");
const fusion_gen = @import("turbonax_fusion_generated");
const graphs = @import("graphs.zig");
const dispatch = @import("dispatch.zig");

const op_contract = qs.op_contract;

pub const SIMD_WIDTH: u32 = 32;
pub const FWHT_BLOCK: u32 = 256;
/// Single-owner supported `INTER` re-exported from `graphs.SUPPORTED_INTER`.
pub const SUPPORTED_INTER: u32 = graphs.SUPPORTED_INTER;

pub const SwigluRotSpec = struct {
    /// Gate+Up input `[M, 2 * INTER]`, BF16, row-contiguous.
    y1: qs.Tensor,
    /// Rotated SwiGLU output `[M, INTER]`, BF16, row-contiguous, non-aliasing.
    act_rot: qs.Tensor,
};

pub const SwigluRotArg = enum(u8) { y1, act_rot };

pub const SwigluRotDims = struct {
    m_rows: u32,
    inter: u32,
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

fn validateSwigluRotDims(
    facts: *const op_contract.Facts(SwigluRotArg),
    _: void,
) op_contract.Error!op_contract.Need(SwigluRotArg, SwigluRotDims) {
    const yf = facts.get(.y1) orelse return error.InvalidShape;
    const af = facts.get(.act_rot) orelse return error.InvalidShape;

    const m_rows = try op_contract.checkedPosDimU32(af.shape[0]);
    const inter = try op_contract.checkedPosDimU32(af.shape[1]);

    if (inter != SUPPORTED_INTER) return error.InvalidShape;
    const two_inter = std.math.mul(u32, inter, 2) catch return error.InvalidShape;
    if (yf.shape[0] != af.shape[0] or yf.shape[1] != @as(i32, @intCast(two_inter))) {
        return error.InvalidShape;
    }
    if (!op_contract.isByteOffsetAligned(yf, 16) or !op_contract.isByteOffsetAligned(af, 16)) {
        return error.InvalidShape;
    }

    return .{
        .dims = .{ .m_rows = m_rows, .inter = inter },
        .elems = .init(.{
            .y1 = try op_contract.checkedMulU64(m_rows, two_inter),
            .act_rot = try op_contract.checkedMulU64(m_rows, inter),
        }),
    };
}

/// Contract for `nax_int8_moe_swiglu_rot_512_bf16` (covers both `hint8_moe_swiglu_rot` and
/// `hint8_moe_swiglu_rot_dep`). Callers migrating from `hint8_moe_swiglu_rot_dep` MUST place
/// `enc.memoryBarrierBuffers()` before calling `encodeSwigluRot` to order reads of `y1` after
/// any preceding write in the same compute encoder.
pub const SWIGLU_ROT_CONTRACT: op_contract.OpContract(SwigluRotArg, dispatch.Route, void, SwigluRotDims) = .{
    .args = .init(.{
        .y1 = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .act_rot = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
    }),
    .kernels = .init(.{
        .metal = &.{
            fusion_gen.nax_int8_moe_swiglu_rot_512_bf16_metal_fn,
        },
    }),
    .dims = validateSwigluRotDims,
};

fn graphNameFromBundle(bundle: qs.KernelBundle) []const u8 {
    const fn_name: []const u8 = bundle.fn_name_z;
    const prefix = "qs_fus__";
    return if (std.mem.startsWith(u8, fn_name, prefix)) fn_name[prefix.len..] else fn_name;
}

pub fn encodeSwigluRot(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: SwigluRotSpec,
) dispatch.DispatchError!dispatch.DispatchResult {
    if (dev.vt.kind != .metal) return error.UnsupportedOperation;
    const facts: op_contract.Facts(SwigluRotArg) = .init(.{
        .y1 = spec.y1.facts(),
        .act_rot = spec.act_rot.facts(),
    });
    const v = try op_contract.validate(&SWIGLU_ROT_CONTRACT, .metal, &facts, {});
    const bundle: qs.KernelBundle = .{
        .fn_name_z = fusion_gen.nax_int8_moe_swiglu_rot_512_bf16_metal_fn,
        .msl_source = fusion_gen.nax_int8_moe_swiglu_rot_512_bf16_metal_msl,
        .math_mode = fusion_gen.nax_int8_moe_swiglu_rot_512_bf16_metal_math_mode,
    };
    const pso = try cache.getOrCompileBundle(dev, bundle);
    const metrics: dispatch.PsoMetrics = .{
        .max_total_threads_per_threadgroup = pso.max_tg_threads,
        .thread_execution_width = pso.simd_width,
        .static_tg_memory_bytes = 0,
    };
    if (metrics.thread_execution_width != SIMD_WIDTH) return error.OccupancyFloorFailed;
    if (metrics.max_total_threads_per_threadgroup < SIMD_WIDTH) return error.OccupancyFloorFailed;

    const root = graphs.graph_nax_int8_moe_swiglu_rot_512_bf16.single;
    const p: graphs.SwigluRotParams = .{
        .m_rows = v.dims.m_rows,
    };
    const grid: [3]u32 = .{ v.dims.inter / FWHT_BLOCK, v.dims.m_rows, 1 };
    const tg: [3]u32 = .{ SIMD_WIDTH, 1, 1 };

    try enc.bindPipeline(v.ticket(), pso);
    try enc.setTensorReadOnly(spec.y1, comptime bufSlot(root, "y1"));
    try enc.setTensor(spec.act_rot, comptime bufSlot(root, "act_rot"));
    try enc.setValue(graphs.SwigluRotParams, &p, comptime paramsSlot(root));
    try enc.launchThreadgroups(v.ticket(), grid, tg);
    return .{ .graph_name = graphNameFromBundle(bundle), .grid = grid, .tg = tg, .metrics = metrics };
}

test "nax_int8/swiglu_rot: comptime ABI slots and fail-closed shape/dtype contract" {
    const root = graphs.graph_nax_int8_moe_swiglu_rot_512_bf16.single;
    try std.testing.expectEqual(@as(u32, 0), comptime bufSlot(root, "y1"));
    try std.testing.expectEqual(@as(u32, 1), comptime bufSlot(root, "act_rot"));
    try std.testing.expectEqual(@as(u32, 2), comptime paramsSlot(root));

    // Valid shape: exact single-owner served width `SUPPORTED_INTER` (512).
    {
        const facts: op_contract.Facts(SwigluRotArg) = .init(.{
            .y1 = dispatch.makeFakeFacts(&.{ 4, SUPPORTED_INTER * 2 }, .bfloat16, 1),
            .act_rot = dispatch.makeFakeFacts(&.{ 4, SUPPORTED_INTER }, .bfloat16, 2),
        });
        const v = try op_contract.validate(&SWIGLU_ROT_CONTRACT, .metal, &facts, {});
        try std.testing.expectEqual(@as(u32, 4), v.dims.m_rows);
        try std.testing.expectEqual(SUPPORTED_INTER, v.dims.inter);
    }

    // Fail-closed: M=0, any INTER != 512 (including other 256-multiples), mismatched width, wrong dtypes, aliasing.
    {
        const f_m0: op_contract.Facts(SwigluRotArg) = .init(.{
            .y1 = dispatch.makeFakeFacts(&.{ 0, 1024 }, .bfloat16, 1),
            .act_rot = dispatch.makeFakeFacts(&.{ 0, 512 }, .bfloat16, 2),
        });
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&SWIGLU_ROT_CONTRACT, .metal, &f_m0, {}));

        for ([_]usize{ 256, 384, 768, 1024, 16384 }) |bad_inter| {
            const f_bad_inter: op_contract.Facts(SwigluRotArg) = .init(.{
                .y1 = dispatch.makeFakeFacts(&.{ 4, bad_inter * 2 }, .bfloat16, 1),
                .act_rot = dispatch.makeFakeFacts(&.{ 4, bad_inter }, .bfloat16, 2),
            });
            try std.testing.expectError(error.InvalidShape, op_contract.validate(&SWIGLU_ROT_CONTRACT, .metal, &f_bad_inter, {}));
        }

        const f_mismatch: op_contract.Facts(SwigluRotArg) = .init(.{
            .y1 = dispatch.makeFakeFacts(&.{ 4, 512 }, .bfloat16, 1),
            .act_rot = dispatch.makeFakeFacts(&.{ 4, 512 }, .bfloat16, 2),
        });
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&SWIGLU_ROT_CONTRACT, .metal, &f_mismatch, {}));

        const f_bad_dt: op_contract.Facts(SwigluRotArg) = .init(.{
            .y1 = dispatch.makeFakeFacts(&.{ 4, 1024 }, .float32, 1),
            .act_rot = dispatch.makeFakeFacts(&.{ 4, 512 }, .bfloat16, 2),
        });
        try std.testing.expectError(error.InvalidDType, op_contract.validate(&SWIGLU_ROT_CONTRACT, .metal, &f_bad_dt, {}));

        const f_alias: op_contract.Facts(SwigluRotArg) = .init(.{
            .y1 = dispatch.makeFakeFacts(&.{ 4, 1024 }, .bfloat16, 1),
            .act_rot = dispatch.makeFakeFacts(&.{ 4, 512 }, .bfloat16, 1),
        });
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&SWIGLU_ROT_CONTRACT, .metal, &f_alias, {}));

        var y1_unaligned = dispatch.makeFakeFacts(&.{ 4, 1024 }, .bfloat16, 1);
        y1_unaligned.byte_offset = 8;
        const f_unalign_in: op_contract.Facts(SwigluRotArg) = .init(.{
            .y1 = y1_unaligned,
            .act_rot = dispatch.makeFakeFacts(&.{ 4, 512 }, .bfloat16, 2),
        });
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&SWIGLU_ROT_CONTRACT, .metal, &f_unalign_in, {}));

        var out_unaligned = dispatch.makeFakeFacts(&.{ 4, 512 }, .bfloat16, 2);
        out_unaligned.byte_offset = 8;
        const f_unalign_out: op_contract.Facts(SwigluRotArg) = .init(.{
            .y1 = dispatch.makeFakeFacts(&.{ 4, 1024 }, .bfloat16, 1),
            .act_rot = out_unaligned,
        });
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&SWIGLU_ROT_CONTRACT, .metal, &f_unalign_out, {}));
    }
}
