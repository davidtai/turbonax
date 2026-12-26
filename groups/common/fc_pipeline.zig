// SPDX-License-Identifier: Apache-2.0
//! Shared fail-closed Metal function-constant pipeline compile & bind helper for
//! TurboNAX v2 KGDAG dispatchers.
//!
//! Every dispatcher that compiles specialized pipelines via `getOrCompileStaticFc`
//! MUST bind through `bindChecked` (or `compileAndBind`), which validates kernel ID,
//! occupancy floor (`simd_width == 32`, `max_tg_threads >= min_tg_threads`), and
//! exact function-constant equality against the validated dispatch ticket via
//! `Encoder.bindSpecializedPipeline`.

const std = @import("std");
const qs = @import("quicksilver");
const op_contract = qs.op_contract;

pub const BindError = qs.Error || error{
    OccupancyFloorFailed,
};

/// Compile `bundle` for `dev` with Metal function constants `fc`
/// (pass `&qs.FnConstants.none` for unspecialized pipelines).
pub fn compileStaticFc(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    bundle: qs.KernelBundle,
    fc: *const qs.FnConstants,
) qs.Error!qs.Pipeline {
    if (dev.vt.kind != .metal) return error.UnsupportedOperation;
    const target = bundle.sourceFor(dev.vt.kind) orelse return error.UnsupportedOperation;
    return cache.getOrCompileStaticFc(
        dev,
        target.lang,
        target.src,
        bundle.fn_name_z,
        bundle.math_mode,
        fc,
    );
}

/// Fail-closed bind of an already-compiled `pso` against `ticket`, `bundle`,
/// minimum threadgroup occupancy `min_tg_threads`, and expected function
/// constants `expected_fc`.
///
/// `Encoder.bindSpecializedPipeline` enforces exact constant-set equality in
/// every build mode (including `ReleaseFast`) for both specialized and
/// unspecialized (`expected_fc == &FnConstants.none`) pipelines.
pub fn bindChecked(
    enc: *qs.Encoder,
    ticket: op_contract.DispatchTicket,
    bundle: qs.KernelBundle,
    pso: qs.Pipeline,
    expected_fc: *const qs.FnConstants,
    min_tg_threads: u32,
) BindError!void {
    if (pso.kernel_id != op_contract.kernelId(bundle.fn_name_z)) {
        return error.UnvalidatedDispatch;
    }
    if (pso.simd_width != 32 or pso.max_tg_threads < min_tg_threads) {
        return error.OccupancyFloorFailed;
    }
    try enc.bindSpecializedPipeline(ticket, pso, expected_fc);
}

/// Compile `bundle` with `fc`, validate kernel id and occupancy floor, and
/// bind it to `enc` with `ticket` and `fc` in a single fail-closed step.
pub fn compileAndBind(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    ticket: op_contract.DispatchTicket,
    bundle: qs.KernelBundle,
    fc: *const qs.FnConstants,
    min_tg_threads: u32,
) BindError!qs.Pipeline {
    const pso = try compileStaticFc(dev, cache, bundle, fc);
    try bindChecked(enc, ticket, bundle, pso, fc, min_tg_threads);
    return pso;
}

test "fc_pipeline: bindChecked enforces kernel_id, occupancy floor, and exact FnConstants" {
    var dummy_vt: std.meta.Child(@FieldType(qs.Encoder, "vt")) = undefined;
    var dummy_raw: u8 = 0;

    const bundle: qs.KernelBundle = .{
        .fn_name_z = "test_fc_kernel",
        .msl_source = "",
        .math_mode = .mlx_safe,
    };
    const kid = op_contract.kernelId(bundle.fn_name_z);

    var fc_a: qs.FnConstants = .none;
    try fc_a.putInt32(0, 2048);
    try fc_a.putInt32(1, 512);

    var fc_b: qs.FnConstants = .none;
    try fc_b.putInt32(0, 4096);
    try fc_b.putInt32(1, 512);

    const pso_a: qs.Pipeline = .{
        .vt = &dummy_vt,
        .raw = &dummy_raw,
        .max_tg_threads = 256,
        .simd_width = 32,
        .static_tg_memory_bytes = 0,
        .math_mode = .mlx_safe,
        .kernel_id = kid,
        .has_fn_consts = true,
        .fn_consts_hash = qs.PipelineCache.hashFnConstants(&fc_a),
        .fn_consts = &fc_a,
    };
    const pso_hash_only: qs.Pipeline = .{
        .vt = &dummy_vt,
        .raw = &dummy_raw,
        .max_tg_threads = 256,
        .simd_width = 32,
        .static_tg_memory_bytes = 0,
        .math_mode = .mlx_safe,
        .kernel_id = kid,
        .has_fn_consts = true,
        .fn_consts_hash = qs.PipelineCache.hashFnConstants(&fc_a),
        .fn_consts = null,
    };
    const pso_plain: qs.Pipeline = .{
        .vt = &dummy_vt,
        .raw = &dummy_raw,
        .max_tg_threads = 256,
        .simd_width = 32,
        .static_tg_memory_bytes = 0,
        .math_mode = .mlx_safe,
        .kernel_id = kid,
    };
    var pso_wrong_id = pso_a;
    pso_wrong_id.kernel_id = op_contract.kernelId("other_kernel");
    var pso_low_tg = pso_a;
    pso_low_tg.max_tg_threads = 128;
    var pso_bad_simd = pso_a;
    pso_bad_simd.simd_width = 16;

    var graph = qs.ReplayGraph.init(std.testing.allocator);
    defer graph.deinit();
    var enc: qs.Encoder = .{ .vt = &dummy_vt, .raw = null };
    try enc.attachRecorder(&graph);
    defer enc.end();

    const tt = op_contract.mintTestTicket();
    try std.testing.expectError(error.UnvalidatedDispatch, bindChecked(&enc, tt, bundle, pso_wrong_id, &fc_a, 256));
    try std.testing.expectError(error.OccupancyFloorFailed, bindChecked(&enc, tt, bundle, pso_low_tg, &fc_a, 256));
    try std.testing.expectError(error.OccupancyFloorFailed, bindChecked(&enc, tt, bundle, pso_bad_simd, &fc_a, 256));
    try std.testing.expectError(error.FnConstParamMismatch, bindChecked(&enc, tt, bundle, pso_a, &fc_b, 256));
    try std.testing.expectError(error.FnConstParamMismatch, bindChecked(&enc, tt, bundle, pso_a, &.none, 256));
    try std.testing.expectError(error.FnConstParamMismatch, bindChecked(&enc, tt, bundle, pso_hash_only, &fc_b, 256));
    try std.testing.expectError(error.FnConstParamMismatch, bindChecked(&enc, tt, bundle, pso_plain, &fc_a, 256));

    try bindChecked(&enc, tt, bundle, pso_a, &fc_a, 256);
    try bindChecked(&enc, tt, bundle, pso_hash_only, &fc_a, 256);
    try bindChecked(&enc, tt, bundle, pso_plain, &.none, 256);
}
