// SPDX-License-Identifier: Apache-2.0
//! `encodeMoeRotRouterGateEk` (router `[E, K]` as stored) against `encodeMoeRotRouterGate` (router `[K, E]`), bit for
//! bit. `gpu_served_dispatch_gate.zig` checks the latter against verbatim v1 and an f64 oracle.

const std = @import("std");
const qs = @import("quicksilver");
const nax_int8 = @import("turbonax_nax_int8");
const harness = @import("gpu_gate_harness.zig");

const rg = nax_int8.moe_route_gate;
const K: usize = rg.ROUTER_K_DIM;
const E: usize = rg.ROUTER_E_DIM;

const Input = enum { uniform, wide, canceling, negative_zero, one_nan, one_inf };

/// Values in +-0.5, for `wide` times 2^-10 to 2^10.
fn fill(dst: []u16, seed: u64, wide: bool) void {
    for (dst, 0..) |*x, i| {
        const r = harness.splitmix64(seed *% 0x9E3779B97F4A7C15 +% i);
        const f: f32 = @as(f32, @floatFromInt(r & 0xFFFF)) / 65536.0 - 0.5;
        const e: i32 = if (wide) @as(i32, @intCast((r >> 32) % 21)) - 10 else 0;
        x.* = harness.f32ToBf16Bits(std.math.ldexp(f, e));
    }
}

/// `canceling` negates the first half of each row in its second half. With `mirrored` weights every sum is then 0
/// plus its rounding errors: the BF16 output shows the order of adding, which it hides for all other inputs.
fn fillInput(x: []u16, input: Input) void {
    fill(x, 7, input == .wide);
    for (0..x.len / K) |m| {
        const row = x[m * K ..][0..K];
        switch (input) {
            .uniform, .wide => {},
            .canceling => for (0..K / 2) |k| {
                row[K / 2 + k] = row[k] ^ 0x8000;
            },
            .negative_zero => @memset(row, 0x8000),
            .one_nan => row[777] = 0x7FC1,
            .one_inf => row[1301] = 0xFF80,
        }
    }
}

const WeightKind = enum { uniform, wide, mirrored, nonfinite };

const Weights = struct {
    ek: qs.Tensor,
    ke: qs.Tensor,
    sg: qs.Tensor,

    fn init(arena: *qs.Arena, seed: u64, kind: WeightKind) !Weights {
        const w: Weights = .{
            .ek = try arena.allocTensor(&.{ E, K }, .bfloat16),
            .ke = try arena.allocTensor(&.{ K, E }, .bfloat16),
            .sg = try arena.allocTensor(&.{K}, .bfloat16),
        };
        const ek = w.ek.hostSlice(u16).?;
        const ke = w.ke.hostSlice(u16).?;
        const sg = w.sg.hostSlice(u16).?;
        const wide = kind == .wide or kind == .mirrored;
        fill(ek, seed, wide);
        fill(sg, seed + 1, wide);
        switch (kind) {
            .uniform, .wide => {},
            .mirrored => {
                for (0..E) |e| @memcpy(ek[e * K + K / 2 ..][0 .. K / 2], ek[e * K ..][0 .. K / 2]);
                @memcpy(sg[K / 2 ..], sg[0 .. K / 2]);
            },
            .nonfinite => {
                ek[3 * K + 777] = 0x7FC1; // NaN
                ek[9 * K + 100] = 0x7F80; // +Inf
                // Two +Inf, half a row apart: a `canceling` input makes them Inf - Inf.
                for ([_]usize{ 100, 100 + K / 2 }) |k| {
                    ek[200 * K + k] = 0x7F80;
                    sg[k] = 0x7F80;
                }
            },
        }
        for (0..E) |e| {
            for (0..K) |k| ke[k * E + e] = ek[e * K + k];
        }
        return w;
    }
};

const Outputs = struct {
    x_rot: harness.GuardedTensor,
    r_logits: harness.GuardedTensor,
    sg_logit: harness.GuardedTensor,

    fn init(arena: *qs.Arena, m: i32, is_v2: bool) !Outputs {
        return .{
            .x_rot = try harness.allocGuardedTensor(arena, &.{ m, K }, .bfloat16, is_v2),
            .r_logits = try harness.allocGuardedTensor(arena, &.{ m, E }, .bfloat16, is_v2),
            .sg_logit = try harness.allocGuardedTensor(arena, &.{m}, .bfloat16, is_v2),
        };
    }

    fn spec(o: Outputs, x: qs.Tensor, w_r: qs.Tensor, w_sg: qs.Tensor) nax_int8.RotRouterGateSpec {
        return .{ .x_in = x, .w_r = w_r, .w_sg = w_sg, .x_rot = o.x_rot.view, .r_logits = o.r_logits.view, .sg_logit = o.sg_logit.view };
    }
};

fn outputPairs(a: Outputs, b: Outputs) [3]harness.OutputPair {
    return .{
        .{ .name = "x_rot", .v1 = a.x_rot, .v2 = b.x_rot },
        .{ .name = "r_logits", .v1 = a.r_logits, .v2 = b.r_logits },
        .{ .name = "sg_logit", .v1 = a.sg_logit, .v2 = b.sg_logit },
    };
}

/// Launches `pso`, a mutated `ROT_ROUTER_GATE_EK_BUNDLE`, with the grid that `runParity` pins.
fn dispatchMutant(ctx: *qs.Context, pso: qs.Pipeline, spec: nax_int8.RotRouterGateSpec) !void {
    const facts: qs.op_contract.Facts(rg.RotRouterGateArg) = .init(.{
        .x_in = spec.x_in.facts(),
        .w_r = spec.w_r.facts(),
        .w_sg = spec.w_sg.facts(),
        .x_rot = spec.x_rot.facts(),
        .r_logits = spec.r_logits.facts(),
        .sg_logit = spec.sg_logit.facts(),
    });
    const v = try qs.op_contract.validate(&rg.ROT_ROUTER_GATE_EK_CONTRACT, .metal, &facts, {});
    const root = nax_int8.graphs.graph_nax_int8_moe_rot_router_gate_ek_e256_k2048_bf16.single;
    var cb = try ctx.beginCommandBuffer(false);
    var enc = try cb.beginCompute();
    try enc.bindPipeline(v.ticket(), pso);
    try enc.setTensorReadOnly(spec.x_in, comptime nax_int8.dispatch.bufSlot(root, "x_in"));
    try enc.setTensorReadOnly(spec.w_r, comptime nax_int8.dispatch.bufSlot(root, "w_r"));
    try enc.setTensorReadOnly(spec.w_sg, comptime nax_int8.dispatch.bufSlot(root, "w_sg"));
    try enc.setTensor(spec.x_rot, comptime nax_int8.dispatch.bufSlot(root, "x_rot"));
    try enc.setTensor(spec.r_logits, comptime nax_int8.dispatch.bufSlot(root, "r_logits"));
    try enc.setTensor(spec.sg_logit, comptime nax_int8.dispatch.bufSlot(root, "sg_logit"));
    try enc.launchThreadgroups(v.ticket(), .{ 265, v.dims.m_rows, 1 }, .{ 32, 1, 1 });
    enc.end();
    _ = try cb.commitAndWait();
}

pub fn runParity() !void {
    const allocator = std.testing.allocator;
    var ctx = try qs.Context.init(allocator);
    defer ctx.deinit();
    var arena = try ctx.createArena(32 * 1024 * 1024);
    defer arena.deinit();

    _ = try nax_int8.prewarmMoeRotRouterGateEk(ctx.dev, &ctx.pipelines);

    var checked: usize = 0;
    for (1..rg.ROUTER_MAX_M + 1) |rows| {
        const m: i32 = @intCast(rows);
        for (std.meta.tags(WeightKind), 0..) |kind, wi| {
            try arena.reset();
            const w = try Weights.init(&arena, 100 + 10 * wi, kind);
            const x = try arena.allocTensor(&.{ m, K }, .bfloat16);
            const old = try Outputs.init(&arena, m, false);
            const new = try Outputs.init(&arena, m, true);
            for (std.meta.tags(Input)) |input| {
                fillInput(x.hostSlice(u16).?, input);
                for (outputPairs(old, new)) |o| {
                    try o.v1.resetSentinel();
                    try o.v2.resetSentinel();
                }
                var cb = try ctx.beginCommandBuffer(false);
                var enc = try cb.beginCompute();
                const jit_before = ctx.dev.runtimeCompileCount();
                const res = try nax_int8.encodeMoeRotRouterGateEk(ctx.dev, &ctx.pipelines, &enc, new.spec(x, w.ek, w.sg));
                try std.testing.expectEqual(jit_before, ctx.dev.runtimeCompileCount());
                try std.testing.expectEqual([3]u32{ 265, @intCast(m), 1 }, res.grid);
                try std.testing.expectEqual([3]u32{ 32, 1, 1 }, res.tg);
                _ = try nax_int8.encodeMoeRotRouterGate(ctx.dev, &ctx.pipelines, &enc, old.spec(x, w.ke, w.sg));
                enc.end();
                _ = try cb.commitAndWait();
                try harness.verifyAllOutputsExact(&outputPairs(old, new), @tagName(input));
                checked += rows * (K + E + 1);
            }
        }
    }
    std.debug.print("[ROUTER-EK] {d} values, 0 differ\n", .{checked});
}

/// Row `r` of an M-row launch has the bits of a one-row launch on input row `r`, for M = 1 to `ROUTER_MAX_M`.
/// The rows differ, and one of them holds a NaN, so a value that leaks between rows shows.
pub fn runRowInvariance() !void {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    var arena = try ctx.createArena(8 * 1024 * 1024);
    defer arena.deinit();

    const max_m = rg.ROUTER_MAX_M;
    const w = try Weights.init(&arena, 700, .mirrored);
    const x_all = try arena.allocTensor(&.{ max_m, K }, .bfloat16);
    const rows_in = x_all.hostSlice(u16).?;
    fillInput(rows_in, .canceling);
    rows_in[2 * K + 777] = 0x7FC1;

    const one_x = try arena.allocTensor(&.{ 1, K }, .bfloat16);
    const one = try Outputs.init(&arena, 1, false);
    var want_x_rot: [max_m * K]u16 = undefined;
    var want_logits: [max_m * E]u16 = undefined;
    var want_gate: [max_m]u16 = undefined;
    for (0..max_m) |r| {
        @memcpy(one_x.hostSlice(u16).?, rows_in[r * K ..][0..K]);
        try launchStored(&ctx, one.spec(one_x, w.ek, w.sg));
        @memcpy(want_x_rot[r * K ..][0..K], one.x_rot.view.hostSlice(u16).?);
        @memcpy(want_logits[r * E ..][0..E], one.r_logits.view.hostSlice(u16).?);
        want_gate[r] = one.sg_logit.view.hostSlice(u16).?[0];
    }

    for (1..max_m + 1) |rows| {
        const m: i32 = @intCast(rows);
        const x = try arena.allocTensor(&.{ m, K }, .bfloat16);
        @memcpy(x.hostSlice(u16).?, rows_in[0 .. rows * K]);
        const out = try Outputs.init(&arena, m, true);
        try launchStored(&ctx, out.spec(x, w.ek, w.sg));
        try std.testing.expectEqualSlices(u16, want_x_rot[0 .. rows * K], out.x_rot.view.hostSlice(u16).?);
        try std.testing.expectEqualSlices(u16, want_logits[0 .. rows * E], out.r_logits.view.hostSlice(u16).?);
        try std.testing.expectEqualSlices(u16, want_gate[0..rows], out.sg_logit.view.hostSlice(u16).?);
    }
}

fn launchStored(ctx: *qs.Context, spec: nax_int8.RotRouterGateSpec) !void {
    var cb = try ctx.beginCommandBuffer(false);
    var enc = try cb.beginCompute();
    _ = try nax_int8.encodeMoeRotRouterGateEk(ctx.dev, &ctx.pipelines, &enc, spec);
    enc.end();
    _ = try cb.commitAndWait();
}

pub fn runMutants() !void {
    const allocator = std.testing.allocator;
    var ctx = try qs.Context.init(allocator);
    defer ctx.deinit();
    var arena = try ctx.createArena(8 * 1024 * 1024);
    defer arena.deinit();

    const m = rg.ROUTER_MAX_M;
    const w = try Weights.init(&arena, 500, .mirrored);
    const x = try arena.allocTensor(&.{ m, K }, .bfloat16);
    fillInput(x.hostSlice(u16).?, .canceling);
    const old = try Outputs.init(&arena, m, false);
    const new = try Outputs.init(&arena, m, true);

    var cb = try ctx.beginCommandBuffer(false);
    var enc = try cb.beginCompute();
    _ = try nax_int8.encodeMoeRotRouterGate(ctx.dev, &ctx.pipelines, &enc, old.spec(x, w.ke, w.sg));
    enc.end();
    _ = try cb.commitAndWait();

    try harness.runGpuMutantSuite(
        nax_int8.RotRouterGateSpec,
        allocator,
        &ctx,
        "router-ek",
        rg.ROT_ROUTER_GATE_EK_BUNDLE.fn_name_z,
        rg.ROT_ROUTER_GATE_EK_BUNDLE.msl_source.?,
        rg.ROT_ROUTER_GATE_EK_BUNDLE.math_mode,
        &outputPairs(old, new),
        &.{
            .{
                .patch = .{ .name = "router-sum-reversed", .site_class = .reduction, .needle = "metal::simd_broadcast(acc, g)", .replacement = "metal::simd_broadcast(acc, ushort(31 - g))" },
                .killed_outputs = &.{.{ .output_idx = 1 }},
                .unchanged_outputs = &.{ 0, 2 },
            },
            .{
                .patch = .{ .name = "gate-blocks-reversed", .site_class = .indexing, .needle = "blk * 256u + lane * 8u, x0", .replacement = "(BLOCKS - 1u - blk) * 256u + lane * 8u, x0" },
                .killed_outputs = &.{.{ .output_idx = 2 }},
                .unchanged_outputs = &.{ 0, 1 },
            },
            .{
                .patch = .{ .name = "rotation-one-sign-flipped", .site_class = .sign_or_scale, .needle = "v1 = float(x0[1]), v2 = float(x0[2])", .replacement = "v1 = -float(x0[1]), v2 = float(x0[2])" },
                .killed_outputs = &.{.{ .output_idx = 0 }},
                .unchanged_outputs = &.{ 1, 2 },
            },
            .{
                .patch = .{ .name = "router-chunk-one-load-short", .site_class = .bounds, .needle = "k < (lane + 1u) * K_CHUNK", .replacement = "k + 8u < (lane + 1u) * K_CHUNK" },
                .killed_outputs = &.{.{ .output_idx = 1 }},
                .unchanged_outputs = &.{ 0, 2 },
            },
            .{
                .patch = .{
                    .name = "gate-pair-swapped",
                    .site_class = .rounding,
                    .needle = "float(x0[i]), float(w0[i]), acc);\n                    acc = metal::fma(float(x1[i]), float(w1[i]), acc);",
                    .replacement = "float(x1[i]), float(w1[i]), acc);\n                    acc = metal::fma(float(x0[i]), float(w0[i]), acc);",
                },
                .killed_outputs = &.{.{ .output_idx = 2 }},
                .unchanged_outputs = &.{ 0, 1 },
            },
            .{
                .patch = .{
                    .name = "router-pair-swapped",
                    .site_class = .stride,
                    .needle = "float(x0[0]), float(w0[0]), acc);\n            acc = metal::fma(float(x0[1]), float(w0[1]), acc);",
                    .replacement = "float(x0[1]), float(w0[1]), acc);\n            acc = metal::fma(float(x0[0]), float(w0[0]), acc);",
                },
                .killed_outputs = &.{.{ .output_idx = 1 }},
                .unchanged_outputs = &.{ 0, 2 },
            },
        },
        new.spec(x, w.ek, w.sg),
        dispatchMutant,
    );
}
