// SPDX-License-Identifier: Apache-2.0
//! Shared comptime ABI slot helpers, occupancy validation, and stride packing for `turbonax_attn`.

const std = @import("std");
const qs = @import("quicksilver");
const catalog = @import("quickgroup_catalog");
const fusion = @import("quickgroup_fusion");

pub const SIMD_WIDTH: u32 = 32;
pub const MAX_STATIC_TG_SRAM_BYTES: u32 = 32768;

pub const Route = enum(u8) {
    metal = 0,
};

pub const OccupancyError = error{
    OccupancyFloorFailed,
    ThreadgroupSramExceeded,
};

pub const DispatchError = qs.Error || OccupancyError;

pub const OccupancyContract = struct {
    required_tg_threads: u32,
    required_simdgroups: u32,
    max_static_tg_sram_bytes: u32 = MAX_STATIC_TG_SRAM_BYTES,
};

pub const PsoMetrics = struct {
    max_total_threads_per_threadgroup: u32,
    thread_execution_width: u32,
    static_tg_memory_bytes: u32,
};

pub const CompiledPipeline = struct {
    pso: qs.Pipeline,
    metrics: PsoMetrics,
};

pub const DispatchResult = struct {
    grid: [3]u32,
    tg: [3]u32,
    metrics: PsoMetrics,
};

pub fn ceilDivPos(a: u32, b: u32) u32 {
    return ((a - 1) / b) + 1;
}

pub fn makeFakeFacts(shape: []const usize, dtype: qs.op_contract.DType, buf_id: usize) qs.op_contract.ArgFacts {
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
        .byte_offset = 0,
    };
}

pub fn packI64Lo(v: i64) u32 {
    return @truncate(@as(u64, @bitCast(v)));
}

pub fn packI64Hi(v: i64) u32 {
    return @truncate(@as(u64, @bitCast(v)) >> 32);
}

/// Minimum flat element span required by a 4-D strided access `[shape[0], shape[1], shape[2], shape[3]]`
/// with non-negative element strides `strides`. Fails closed on zero dims, negative strides, or overflow.
pub fn stridedSpan4(shape: [4]u32, strides: [4]i64) qs.op_contract.Error!u64 {
    var max_off: u64 = 0;
    inline for (0..4) |k| {
        if (shape[k] == 0 or strides[k] < 0) return error.InvalidShape;
        const term = try qs.op_contract.checkedMulU64(@as(u64, shape[k] - 1), @intCast(strides[k]));
        max_off = std.math.add(u64, max_off, term) catch return error.InvalidShape;
    }
    return std.math.add(u64, max_off, 1) catch return error.InvalidShape;
}

/// Physical element span covered by `f`'s tensor view `[byte_offset, byte_hi)`.
pub fn backingSpanElems(f: qs.op_contract.ArgFacts) qs.op_contract.Error!u64 {
    const sp = try qs.op_contract.computeSpan(f);
    if (sp.byte_lo < f.byte_offset or sp.byte_hi <= f.byte_offset) return error.InvalidShape;
    const elem_bytes: u64 = f.dtype.byteSize();
    if (elem_bytes == 0) return error.InvalidDType;
    return (sp.byte_hi - f.byte_offset) / elem_bytes;
}

/// Verifies `f`'s physical span covers every element accessed by `(shape, strides)`.
pub fn checkStridedBuffer4(f: qs.op_contract.ArgFacts, shape: [4]u32, strides: [4]i64) qs.op_contract.Error!void {
    const req = try stridedSpan4(shape, strides);
    const avail = try backingSpanElems(f);
    if (avail < req) return error.InvalidShape;
}

/// Verifies a written 4-D output `[shape[0], shape[1], shape[2], inner_elems]` with unit inner stride
/// and outer strides `strides` has zero overlapping addresses (refuses zero stride on any dim > 1
/// and any overlapping/aliased outer strides).
pub fn assertNonOverlappingOutput3(shape: [3]u32, strides: [3]i64, inner_elems: u32) qs.op_contract.Error!void {
    if (inner_elems == 0) return error.InvalidShape;
    const Axis = struct { len: u64, stride: u64 };
    var active: [3]Axis = undefined;
    var n: usize = 0;
    inline for (0..3) |k| {
        if (shape[k] == 0 or strides[k] < 0) return error.InvalidShape;
        if (shape[k] > 1) {
            if (strides[k] == 0) return error.InvalidShape;
            active[n] = .{ .len = shape[k], .stride = @intCast(strides[k]) };
            n += 1;
        }
    }
    // Sort active axes by ascending stride (at most 3 elements).
    for (0..n) |i| {
        for (i + 1..n) |j| {
            if (active[j].stride < active[i].stride) {
                const tmp = active[i];
                active[i] = active[j];
                active[j] = tmp;
            }
        }
    }
    var min_next: u64 = inner_elems;
    for (0..n) |i| {
        if (active[i].stride < min_next) return error.InvalidShape;
        min_next = try qs.op_contract.checkedMulU64(active[i].len, active[i].stride);
    }
}

/// Comptime check asserting two KGDAG roots bind every named buffer and params at identical Metal slots.
pub fn assertSameAbiSlots(
    comptime ref_root: fusion.tree.Root,
    comptime other_root: fusion.tree.Root,
    comptime buf_names: []const []const u8,
) void {
    comptime {
        @setEvalBranchQuota(1_000_000);
        const ref_abi = fusion.params.deriveRootAbiLayout(ref_root, .metal);
        const other_abi = fusion.params.deriveRootAbiLayout(other_root, .metal);
        if (!ref_abi.hasParamsBinding() or !other_abi.hasParamsBinding()) {
            @compileError("graph elides params binding between " ++ ref_root.id() ++ " and " ++ other_root.id());
        }
        if (ref_abi.params_buffer_index != other_abi.params_buffer_index) {
            @compileError("ABI params slot drift between " ++ ref_root.id() ++ " and " ++ other_root.id());
        }
        for (buf_names) |name| {
            var ref_idx: ?u32 = null;
            for (ref_abi.buffers) |b| {
                if (std.mem.eql(u8, b.name, name)) {
                    ref_idx = b.index;
                    break;
                }
            }
            var other_idx: ?u32 = null;
            for (other_abi.buffers) |b| {
                if (std.mem.eql(u8, b.name, name)) {
                    other_idx = b.index;
                    break;
                }
            }
            if (ref_idx == null or other_idx == null or ref_idx.? != other_idx.?) {
                @compileError("ABI buffer slot drift for '" ++ name ++ "' between " ++ ref_root.id() ++ " and " ++ other_root.id());
            }
        }
    }
}

pub fn bufSlot(comptime root: fusion.tree.Root, comptime name: []const u8) u32 {
    return comptime blk: {
        const abi = fusion.params.deriveRootAbiLayout(root, .metal);
        for (abi.buffers) |b| {
            if (std.mem.eql(u8, b.name, name)) break :blk b.index;
        }
        @compileError("unknown attn buffer operand: " ++ name ++ " in " ++ root.id());
    };
}

pub fn paramsSlot(comptime root: fusion.tree.Root) u32 {
    return comptime blk: {
        const abi = fusion.params.deriveRootAbiLayout(root, .metal);
        if (!abi.hasParamsBinding()) @compileError("graph elides params binding: " ++ root.id());
        break :blk abi.params_buffer_index;
    };
}

pub fn validatePsoOccupancy(metrics: PsoMetrics, contract: OccupancyContract) OccupancyError!void {
    if (contract.required_tg_threads == 0 or contract.required_simdgroups == 0) {
        return error.OccupancyFloorFailed;
    }
    if (metrics.thread_execution_width == 0) return error.OccupancyFloorFailed;
    if ((contract.required_tg_threads % metrics.thread_execution_width) != 0) {
        return error.OccupancyFloorFailed;
    }
    if ((contract.required_tg_threads / metrics.thread_execution_width) != contract.required_simdgroups) {
        return error.OccupancyFloorFailed;
    }
    if (metrics.max_total_threads_per_threadgroup < contract.required_tg_threads) {
        return error.OccupancyFloorFailed;
    }
    if (metrics.static_tg_memory_bytes > contract.max_static_tg_sram_bytes) {
        return error.ThreadgroupSramExceeded;
    }
}

pub fn compileAndValidatePipeline(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    bundle: qs.KernelBundle,
    require_nax: bool,
    occupancy: OccupancyContract,
) DispatchError!CompiledPipeline {
    return compileAndValidatePipelineFc(dev, cache, bundle, require_nax, occupancy, &.none);
}

pub fn compileAndValidatePipelineFc(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    bundle: qs.KernelBundle,
    require_nax: bool,
    occupancy: OccupancyContract,
    fc: *const qs.FnConstants,
) DispatchError!CompiledPipeline {
    if (dev.vt.kind != .metal) return error.UnsupportedOperation;
    if (require_nax and !dev.info.supportsNax()) return error.UnsupportedOperation;
    const pso = try catalog.precompiled_catalog.compileUnitBundleFc(cache, dev, bundle, fc);
    const metrics: PsoMetrics = .{
        .max_total_threads_per_threadgroup = pso.max_tg_threads,
        .thread_execution_width = pso.simd_width,
        .static_tg_memory_bytes = 0,
    };
    try validatePsoOccupancy(metrics, occupancy);
    return .{ .pso = pso, .metrics = metrics };
}

/// Centralized bind helper for unspecialized (`FnConstants.none`) Package A attention pipelines.
pub fn bindPipeline(enc: *qs.Encoder, ticket: anytype, compiled: CompiledPipeline) qs.Error!void {
    try enc.bindPipeline(ticket, compiled.pso);
}

/// Centralized bind helper for function-constant specialized Package A attention pipelines;
/// validates `compiled.pso` against caller-supplied expected `fc` via `bindSpecializedPipeline`.
pub fn bindPipelineFc(
    enc: *qs.Encoder,
    ticket: anytype,
    compiled: CompiledPipeline,
    fc: *const qs.FnConstants,
) qs.Error!void {
    try enc.bindSpecializedPipeline(ticket, compiled.pso, fc);
}

test "host: attn pipelines compile only through precompiled_catalog" {
    try std.testing.expect(std.mem.indexOf(u8, @embedFile("common.zig"), "getOr" ++ "Compile") == null);
}
