// SPDX-License-Identifier: Apache-2.0
//! Shared dispatch types and comptime ABI slot helpers for `turbonax_gemm_gather`.

const std = @import("std");
const qs = @import("quicksilver");
const fusion = @import("quickgroup_fusion");

pub const Route = enum(u8) { metal };

pub const PsoMetrics = struct {
    max_total_threads_per_threadgroup: u32,
    thread_execution_width: u32,
    static_tg_memory_bytes: u32,
};

pub const DispatchResult = struct {
    graph_name: []const u8,
    grid: [3]u32,
    tg: [3]u32,
    metrics: PsoMetrics,
};

pub const DispatchError = qs.Error || qs.op_contract.Error || error{
    OccupancyFloorFailed,
};

pub fn compilePipelineFc(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    bundle: qs.KernelBundle,
    fc: *const qs.FnConstants,
) DispatchError!qs.Pipeline {
    if (dev.vt.kind != .metal) return error.UnsupportedOperation;
    const target = bundle.sourceFor(dev.vt.kind) orelse return error.UnsupportedOperation;
    return cache.getOrCompileStaticFc(dev, target.lang, target.src, bundle.fn_name_z, bundle.math_mode, fc);
}

pub fn bindPipelineFc(
    enc: *qs.Encoder,
    ticket: qs.op_contract.DispatchTicket,
    pso: qs.Pipeline,
    fc: *const qs.FnConstants,
) qs.Error!void {
    try enc.bindSpecializedPipeline(ticket, pso, fc);
}

pub fn ceilDiv(a: u32, b: u32) u32 {
    return (a + b - 1) / b;
}

pub fn bufSlot(comptime root: fusion.tree.Root, comptime name: []const u8) u32 {
    return comptime blk: {
        @setEvalBranchQuota(200_000);
        const abi = fusion.params.deriveRootAbiLayout(root, .metal);
        for (abi.buffers) |b| {
            if (std.mem.eql(u8, b.name, name)) break :blk b.index;
        }
        @compileError("missing buffer slot: " ++ name);
    };
}

pub fn paramsSlot(comptime root: fusion.tree.Root) u32 {
    return comptime blk: {
        @setEvalBranchQuota(200_000);
        break :blk fusion.params.deriveRootAbiLayout(root, .metal).params_buffer_index;
    };
}

pub fn graphNameFromBundle(bundle: qs.KernelBundle) []const u8 {
    const fn_name: []const u8 = bundle.fn_name_z;
    const prefix = "qs_fus__";
    return if (std.mem.startsWith(u8, fn_name, prefix)) fn_name[prefix.len..] else fn_name;
}

pub fn makeFakeFacts(shape: []const usize, dtype: qs.op_contract.DType, buf_id: usize) qs.op_contract.ArgFacts {
    return makeFakeFactsAt(shape, dtype, buf_id, 0);
}

pub fn makeFakeFactsAt(shape: []const usize, dtype: qs.op_contract.DType, buf_id: usize, byte_offset: usize) qs.op_contract.ArgFacts {
    var sh: [qs.op_contract.MAX_DIMS]i32 = @splat(0);
    var st: [qs.op_contract.MAX_DIMS]i64 = @splat(0);
    var stride: i64 = 1;
    var i: usize = shape.len;
    while (i > 0) {
        i -= 1;
        sh[i] = @intCast(shape[i]);
        st[i] = stride;
        stride *= @as(i64, @intCast(shape[i]));
    }
    return .{
        .dtype = dtype,
        .ndim = @intCast(shape.len),
        .shape = sh,
        .strides = st,
        .buffer_id = buf_id,
        .byte_offset = byte_offset,
    };
}
