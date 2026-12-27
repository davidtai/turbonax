// SPDX-License-Identifier: Apache-2.0
//! Function-constant specialized dispatch for `QsaSelectPackedCore` (all 4 served policies).
//! Kept separate from `score_select.zig` so the non-FC `*WithPso` split-select helpers stay
//! isolated from FC signals (`tests/fc_pipeline_audit_test.zig`).

const qs = @import("quicksilver");
const fusion = @import("quickgroup_fusion");
const graphs = @import("graphs.zig");
const prep = @import("prep.zig");
const score_select = @import("score_select.zig");

const op_contract = qs.op_contract;

pub fn buildSelectPackedFnConstants(ratio: u32) qs.Error!qs.FnConstants {
    comptime {
        const roots = [_]fusion.tree.Root{
            graphs.graph_qsa_select_packed_f16_t512_k512_d8.single,
            graphs.graph_qsa_select_packed_f32_t512_k512_d11.single,
            graphs.graph_qsa_select_packed_f16_t128_k512_d8.single,
            graphs.graph_qsa_select_packed_f16_t512_k512_d11.single,
        };
        for (roots) |r| {
            if (fusion.params.fnConstSlot(r, "ratio") != 0) {
                @compileError("QsaSelectPackedCore fn_const_params slot mismatch");
            }
        }
    }
    var fc: qs.FnConstants = .{};
    try fusion.params.putFnConst(graphs.graph_qsa_select_packed_f16_t512_k512_d8.single, "ratio", &fc, ratio);
    return fc;
}

/// Pre-compiles and caches the `ratio`-specialized `QsaSelectPackedCore` pipeline for `policy`.
pub fn prewarmSelectPackedFc(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    policy: score_select.SelectPackedPolicy,
    ratio: u32,
) prep.DispatchError!qs.Pipeline {
    if (dev.vt.kind != .metal) return error.UnsupportedOperation;
    if (ratio == 0) return error.InvalidShape;
    const bundle = policy.bundle();
    const tgs = policy.tgs();
    const fc = try buildSelectPackedFnConstants(ratio);
    const pso = try cache.getOrCompileBundleFc(dev, bundle, &fc);
    if (pso.simd_width != prep.SIMD_WIDTH or pso.max_tg_threads < tgs) return error.OccupancyFloorFailed;
    return pso;
}

/// Encodes `ratio`-specialized `QsaSelectPackedCore` (`requireBundleFc` fail-closed).
pub fn encodeSelectPackedFc(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: score_select.SelectPackedSpec,
) prep.DispatchError!prep.DispatchResult {
    comptime {
        const roots = [_]fusion.tree.Root{
            graphs.graph_qsa_select_packed_f16_t512_k512_d8.single,
            graphs.graph_qsa_select_packed_f32_t512_k512_d11.single,
            graphs.graph_qsa_select_packed_f16_t128_k512_d8.single,
            graphs.graph_qsa_select_packed_f16_t512_k512_d11.single,
        };
        for (roots[1..]) |r| {
            if (prep.bufSlot(r, "scores") != prep.bufSlot(roots[0], "scores") or
                prep.bufSlot(r, "ids") != prep.bufSlot(roots[0], "ids") or
                prep.paramsSlot(r) != prep.paramsSlot(roots[0]))
            {
                @compileError("select_packed policy ABI layout mismatch");
            }
        }
    }
    if (dev.vt.kind != .metal) return error.UnsupportedOperation;
    const facts: op_contract.Facts(score_select.SelectPackedArg) = .init(.{
        .scores = spec.scores.facts(),
        .ids = spec.ids.facts(),
    });
    const v = try op_contract.validate(&score_select.SELECT_PACKED_CONTRACT, .metal, &facts, .{
        .policy = spec.policy,
        .q_offset = spec.q_offset,
        .ratio = spec.ratio,
    });
    const bundle = spec.policy.bundle();
    const tgs = spec.policy.tgs();
    const root = graphs.graph_qsa_select_packed_f16_t512_k512_d8.single;
    const p: graphs.SelectPackedParams = .{
        .seq_len = v.dims.seq_len,
        .nb = v.dims.nb,
        .q_offset = spec.q_offset,
        .ratio = spec.ratio,
    };
    const grid = [3]u32{ 1, v.dims.seq_len, 1 };
    const tg = [3]u32{ tgs, 1, 1 };

    const fc = try buildSelectPackedFnConstants(spec.ratio);
    const pso = try fusion.params.requireAndBindSpecialized(root, dev, cache, enc, v.ticket(), bundle, &fc, &p);
    if (pso.simd_width != prep.SIMD_WIDTH or pso.max_tg_threads < tgs) return error.OccupancyFloorFailed;
    try enc.setTensorReadOnly(spec.scores, comptime prep.bufSlot(root, "scores"));
    try enc.setTensor(spec.ids, comptime prep.bufSlot(root, "ids"));
    try enc.launchThreadgroups(v.ticket(), grid, tg);
    return .{
        .graph_name = prep.graphNameFromBundle(bundle),
        .grid = grid,
        .tg = tg,
        .metrics = .{ .max_total_threads_per_threadgroup = pso.max_tg_threads, .thread_execution_width = pso.simd_width, .static_tg_memory_bytes = spec.policy.smemBytes() },
    };
}

/// Function-constant-specialized counterpart of `score_select.encodeSelectAuto`.
/// Routes split-eligible shapes (`shouldUseSplitSelect`) to `encodeSelectSplit` and all
/// single-TG shapes to fail-closed `encodeSelectPackedFc`.
pub fn encodeSelectAutoFc(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: score_select.SelectAutoSpec,
) prep.DispatchError!score_select.SelectAutoResult {
    const packed_facts: op_contract.Facts(score_select.SelectPackedArg) = .init(.{
        .scores = spec.scores.facts(),
        .ids = spec.ids.facts(),
    });
    const pv = try op_contract.validate(&score_select.SELECT_PACKED_CONTRACT, .metal, &packed_facts, .{
        .policy = spec.policy,
        .q_offset = spec.q_offset,
        .ratio = spec.ratio,
    });

    if (score_select.shouldUseSplitSelect(spec.policy.dtype(), pv.dims.seq_len, pv.dims.nb, spec.policy.topK())) {
        const local_ids = spec.local_ids orelse return error.InvalidShape;
        const disp = try score_select.encodeSelectSplit(dev, cache, enc, .{
            .scores = spec.scores,
            .local_ids = local_ids,
            .ids = spec.ids,
            .q_offset = spec.q_offset,
            .ratio = spec.ratio,
        });
        return .{ .used_split = true, .dispatch = disp };
    }

    const disp = try encodeSelectPackedFc(dev, cache, enc, .{
        .scores = spec.scores,
        .ids = spec.ids,
        .q_offset = spec.q_offset,
        .ratio = spec.ratio,
        .policy = spec.policy,
    });
    return .{ .used_split = false, .dispatch = disp };
}
