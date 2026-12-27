// SPDX-License-Identifier: Apache-2.0
//! The installed macOS's map of `matmul2d` cooperative tensors against the rule in `groups/common/mpp.metal`.
//!
//! MPP chooses which elements of a tile each thread holds, and a macOS update can change that choice. For tile shapes
//! that v2 kernels launch, one threadgroup records its map through the header's own `TNX_FOR_HELD`. No matmul runs.
//! Checks:
//!   1. the threads together hold every output of the tile exactly once;
//!   2. the capacity fits the kernels' per-element arrays (`BM * BN / threads`);
//!   3. a `bfloat` destination of the same op has the same map as the accumulator, because kernels index both with one i;
//!   4. the left input of the one-simdgroup int8 op has the map that `DenseInt8NarrowCore` writes by hand.

const std = @import("std");
const qs = @import("quicksilver");
const harness = @import("gpu_gate_harness.zig");

const HEADER = @embedFile("mpp_metal");
const PROBE_FN: [:0]const u8 = "tnx_mpp_map_probe";

/// Elements a record can hold. A thread's record is its capacity, then `row << 16 | col` per element (-1: not held).
const MAX_ELEMS = 64;
const RECORD = 1 + MAX_ELEMS;
const RECORDS_PER_THREAD = 3;
const MAX_THREADS = 8 * 32;

const Record = enum(usize) { accumulator, bfloat_copy, left_input };

const Op = struct {
    user: []const u8,
    bm: u32,
    bn: u32,
    bk: u32,
    /// 0: `execution_simdgroup`.
    simdgroups: u32,
    int8: bool,
    transpose_right: bool = true,
    hand_left_input: bool = false,

    fn threads(op: Op) u32 {
        return @max(op.simdgroups, 1) * 32;
    }

    fn capacity(op: Op) u32 {
        return op.bm * op.bn / op.threads();
    }

    fn msl(comptime op: Op) [:0]const u8 {
        return std.fmt.comptimePrint(
            \\#include <metal_stdlib>
            \\using namespace metal;
            \\#define BM {d}
            \\#define BN {d}
            \\#define BK {d}
            \\#define SCOPE {s}
            \\#define ELEM {s}
            \\#define ACC {s}
            \\#define TRANSPOSE_RIGHT {}
            \\#define HAND_LEFT_INPUT {d}
            \\
        , .{
            op.bm,
            op.bn,
            op.bk,
            if (op.simdgroups == 0) "execution_simdgroup" else std.fmt.comptimePrint("execution_simdgroups<{d}>", .{op.simdgroups}),
            if (op.int8) "int8_t" else "bfloat",
            if (op.int8) "int32_t" else "float",
            op.transpose_right,
            @intFromBool(op.hand_left_input),
        }) ++ HEADER ++ PROBE_BODY;
    }
};

const PROBE_BODY = "\nkernel void " ++ PROBE_FN ++ "(\n" ++
    \\    device int* out [[buffer(0)]],
    \\    uint tid [[thread_index_in_threadgroup]]) {
    \\    constexpr int MAX_ELEMS = 64;
    \\    device int* rec = out + tid * 3u * uint(1 + MAX_ELEMS);
    \\    for (int i = 0; i < 3 * (1 + MAX_ELEMS); ++i) rec[i] = -1;
    \\    constexpr auto desc = matmul2d_descriptor(BM, BN, BK, false, TRANSPOSE_RIGHT, false, matmul2d_descriptor::mode::multiply);
    \\    matmul2d<desc, SCOPE> op;
    \\    using operand = tensor<device ELEM, dextents<int32_t, 2>, tensor_inline>;
    \\    auto acc = op.template get_destination_cooperative_tensor<operand, operand, ACC>();
    \\    auto copy = op.template get_destination_cooperative_tensor<operand, operand, bfloat>();
    \\    rec[0] = int(acc.get_capacity());
    \\    TNX_FOR_HELD(acc, i, row, col) { if (i < MAX_ELEMS) rec[1 + i] = (row << 16) | col; }
    \\    rec += 1 + MAX_ELEMS;
    \\    rec[0] = int(copy.get_capacity());
    \\    TNX_FOR_HELD(copy, i, row, col) { if (i < MAX_ELEMS) rec[1 + i] = (row << 16) | col; }
    \\#if HAND_LEFT_INPUT
    \\    rec += 1 + MAX_ELEMS;
    \\    auto left = op.template get_left_input_cooperative_tensor<ELEM, ELEM, ACC>();
    \\    rec[0] = int(left.get_capacity());
    \\    for (ushort i = 0; i < ushort(min(rec[0], MAX_ELEMS)); ++i) {
    \\        const auto ids = left.get_multidimensional_index(i);
    \\        rec[1 + i] = (int(ids[1]) << 16) | int(ids[0]);
    \\    }
    \\#endif
    \\}
    \\
;

const OPS = [_]Op{
    .{ .user = "DenseInt8FoldCore", .bm = 128, .bn = 64, .bk = 256, .simdgroups = 8, .int8 = true },
    .{ .user = "DenseInt8FoldCore", .bm = 64, .bn = 128, .bk = 256, .simdgroups = 8, .int8 = true },
    .{ .user = "DenseInt8NarrowCore", .bm = 16, .bn = 64, .bk = 32, .simdgroups = 0, .int8 = true, .hand_left_input = true },
    .{ .user = "Hint4l hot stage 1", .bm = 16, .bn = 64, .bk = 64, .simdgroups = 4, .int8 = false },
    .{ .user = "GdnWyPrepV6Core", .bm = 64, .bn = 64, .bk = 128, .simdgroups = 8, .int8 = false },
    .{ .user = "GdnWyPrepV6Core", .bm = 64, .bn = 128, .bk = 64, .simdgroups = 8, .int8 = false, .transpose_right = false },
};

const ProbeArg = enum { out };
const Probe = harness.RefLauncher(ProbeArg, void, &.{PROBE_FN}, .init(.{
    .out = .{ .slot = 0, .ro = false, .rank = 1, .dtype = .int32, .metal_type = "int" },
}), harness.refShapeElems(ProbeArg));

const MapError = error{ CapacityTooLarge, OutputOutsideTile, OutputHeldTwice, OutputNotHeld, CopyMapDiffers, LeftInputMapDiffers };

fn record(recs: []const i32, thread: usize, which: Record) []const i32 {
    return recs[(thread * RECORDS_PER_THREAD + @intFromEnum(which)) * RECORD ..][0..RECORD];
}

fn checkMap(op: Op, recs: []const i32) MapError!void {
    var held: [128 * 128]bool = @splat(false);
    var count: usize = 0;
    for (0..op.threads()) |thread| {
        const acc = record(recs, thread, .accumulator);
        if (acc[0] < 0 or acc[0] > op.capacity()) return error.CapacityTooLarge;
        for (acc[1..]) |v| {
            if (v < 0) continue;
            const row: usize = @intCast(v >> 16);
            const col: usize = @intCast(v & 0xffff);
            if (row >= op.bm or col >= op.bn) return error.OutputOutsideTile;
            if (held[row * op.bn + col]) return error.OutputHeldTwice;
            held[row * op.bn + col] = true;
            count += 1;
        }
        if (!std.mem.eql(i32, acc, record(recs, thread, .bfloat_copy))) return error.CopyMapDiffers;
        if (op.hand_left_input and !std.mem.eql(i32, &handLeftInput(thread), record(recs, thread, .left_input))) return error.LeftInputMapDiffers;
    }
    if (count != op.bm * op.bn) return error.OutputNotHeld;
}

/// `DenseInt8NarrowCore`: lane `lane` holds rows fm and fm + 8, columns fn .. fn + 3 and fn + 16 .. fn + 19.
fn handLeftInput(lane: usize) [RECORD]i32 {
    const quad = lane >> 2;
    const first_row = (quad & 4) | ((lane >> 1) & 3);
    const first_col = ((quad & 2) | (lane & 1)) * 4;
    var rec: [RECORD]i32 = @splat(-1);
    rec[0] = 16;
    for (0..16) |i| {
        const row = first_row + ((i >> 2) & 1) * 8;
        const col = first_col + (i >> 3) * 16 + (i & 3);
        rec[1 + i] = @intCast((row << 16) | col);
    }
    return rec;
}

test "host: mpp map probe signature" {
    inline for (OPS) |op| try Probe.expectMslSignature(comptime op.msl());
}

test "gpu-mpp-map: this macOS spreads matmul2d tiles as the v2 kernels assume" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    if (ctx.dev.vt.kind != .metal or !ctx.dev.info.supportsNax()) return error.SkipZigTest;
    var arena = try ctx.createArena(4 * 1024 * 1024);
    defer arena.deinit();

    var failed: usize = 0;
    inline for (OPS) |op| {
        try arena.reset();
        const out = try arena.allocTensor(&.{MAX_THREADS * RECORDS_PER_THREAD * RECORD}, .int32);
        const recs = out.hostSlice(i32).?;
        @memset(recs, std.math.minInt(i32));
        const pso = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{
            .fn_name_z = PROBE_FN,
            .msl_source = comptime op.msl(),
            .math_mode = .mlx_safe,
        });
        const tensors: Probe.Tensors = .init(.{ .out = out });
        const ticket = try Probe.ticketForTensors(tensors, {});
        var cb = try ctx.beginCommandBuffer(false);
        var enc = try cb.beginCompute();
        try enc.bindPipeline(ticket, pso);
        try Probe.bindTensors(&enc, tensors);
        try enc.launchThreadgroups(ticket, .{ 1, 1, 1 }, .{ op.threads(), 1, 1 });
        enc.end();
        _ = try cb.commitAndWait();

        if (checkMap(op, recs)) |_| {
            try expectPlantsCaught(op, recs);
            std.debug.print("[MPP-MAP] PASS {s} {d}x{d}x{d} sg{d}\n", .{ op.user, op.bm, op.bn, op.bk, op.simdgroups });
        } else |err| {
            failed += 1;
            std.debug.print("[MPP-MAP] FAIL {s} {d}x{d}x{d} sg{d}: {s}\n", .{ op.user, op.bm, op.bn, op.bk, op.simdgroups, @errorName(err) });
        }
    }
    try std.testing.expectEqual(@as(usize, 0), failed);
}

/// Each check must fail on a real map with one planted fault.
fn expectPlantsCaught(op: Op, recs: []i32) !void {
    const other_thread = RECORDS_PER_THREAD * RECORD;
    const copy = @intFromEnum(Record.bfloat_copy) * RECORD;
    const left = @intFromEnum(Record.left_input) * RECORD;
    const Plant = struct { at: usize, value: i32, want: MapError };
    const plants = [_]Plant{
        .{ .at = 0, .value = @intCast(op.capacity() + 1), .want = error.CapacityTooLarge },
        .{ .at = other_thread + 1, .value = recs[1], .want = error.OutputHeldTwice },
        .{ .at = 1, .value = @intCast(op.bm << 16), .want = error.OutputOutsideTile },
        .{ .at = copy + 1, .value = recs[copy + 2], .want = error.CopyMapDiffers },
        .{ .at = left + 1, .value = recs[left + 2], .want = error.LeftInputMapDiffers },
    };
    for (plants) |plant| {
        if (plant.want == error.LeftInputMapDiffers and !op.hand_left_input) continue;
        const saved = recs[plant.at];
        defer recs[plant.at] = saved;
        recs[plant.at] = plant.value;
        try std.testing.expectError(plant.want, checkMap(op, recs));
    }
    // An output that no thread holds, removed from both destinations.
    const saved = recs[1];
    defer {
        recs[1] = saved;
        recs[copy + 1] = saved;
    }
    recs[1] = -1;
    recs[copy + 1] = -1;
    try std.testing.expectError(error.OutputNotHeld, checkMap(op, recs));
}
