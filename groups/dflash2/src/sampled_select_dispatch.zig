// SPDX-License-Identifier: Apache-2.0
//! Single-owner function-constant dispatcher for `dflash2_sampled_select_bf16`.
//!
//! Separated from non-FC `*WithPso` helpers in `dispatch.zig` so every pipeline bind in this
//! module routes exclusively through `fc_pipeline.bindChecked` (`fc_pipeline_audit_test`).

const std = @import("std");
const qs = @import("quicksilver");
const graphs = @import("graphs.zig");
const dispatch = @import("dispatch.zig");
const fc_pipeline = @import("fc_pipeline");

const op_contract = qs.op_contract;
const Tensor = qs.Tensor;

pub const BindError = fc_pipeline.BindError;
pub const Error = dispatch.Error;
pub const SampledSelectSpec = dispatch.SampledSelectSpec;
pub const SampledSelectParams = dispatch.SampledSelectParams;
pub const sampled_select_bundle = dispatch.sampled_select_bundle;

pub fn sampledSelectFnConstants(spec: SampledSelectSpec) Error!qs.FnConstants {
    if (spec.k_sel == 0 or spec.k_sel > graphs.SUPPORTED_SELECTOR_MAX_K) return error.InvalidSelectorTopK;
    const eff_top_k: u32 = if (spec.top_k > 0 and spec.top_k < spec.k_sel) spec.top_k else 0;
    var fc: qs.FnConstants = .none;
    try fc.putUint32(0, spec.k_sel);
    try fc.putUint32(1, eff_top_k);
    try fc.putBool(2, spec.true_mass);
    return fc;
}

pub fn compileSampledSelectPipeline(dev: qs.Device, cache: *qs.PipelineCache, spec: SampledSelectSpec) Error!qs.Pipeline {
    const fc = try sampledSelectFnConstants(spec);
    return fc_pipeline.compileStaticFc(dev, cache, sampled_select_bundle, &fc);
}

pub fn encodeSampledSelectWithPso(
    enc: *qs.Encoder,
    pso: qs.Pipeline,
    spec: SampledSelectSpec,
    cands: Tensor,
    unary: Tensor,
    hp: Tensor,
    pred: Tensor,
    succ: Tensor,
    anchor: Tensor,
    inv_temps: Tensor,
    fmeta: Tensor,
    seeds: Tensor,
    picks: Tensor,
    out_probs: Tensor,
    chosen_q: Tensor,
) Error!void {
    try dispatch.validateSampledSelect(spec, cands, unary, hp, pred, succ, anchor, inv_temps, fmeta, seeds, picks, out_probs, chosen_q);
    const facts: op_contract.Facts(dispatch.SampledSelectArg) = .init(.{
        .cands = cands.facts(),
        .unary = unary.facts(),
        .hp = hp.facts(),
        .pred = pred.facts(),
        .succ = succ.facts(),
        .anchor = anchor.facts(),
        .inv_temps = inv_temps.facts(),
        .fmeta = fmeta.facts(),
        .seeds = seeds.facts(),
        .picks = picks.facts(),
        .out_probs = out_probs.facts(),
        .chosen_q = chosen_q.facts(),
    });
    const v = try op_contract.validate(&dispatch.SAMPLED_SELECT_CONTRACT, .metal, &facts, {});
    const expected_fc = try sampledSelectFnConstants(spec);
    try fc_pipeline.bindChecked(enc, v.ticket(), sampled_select_bundle, pso, &expected_fc, 256);
    const eff_top_k: u32 = if (spec.top_k > 0 and spec.top_k < spec.k_sel) spec.top_k else 0;
    const p: SampledSelectParams = .{
        .eff = spec.eff,
        .k_sel = spec.k_sel,
        .top_k = eff_top_k,
        .true_mass = @intFromBool(spec.true_mass),
        .vocab_size = spec.vocab_size,
    };
    const root = graphs.graph_dflash2_sampled_select_bf16.single;
    try enc.setTensorReadOnly(cands, comptime dispatch.bufSlot(root, "cands"));
    try enc.setTensorReadOnly(unary, comptime dispatch.bufSlot(root, "unary"));
    try enc.setTensorReadOnly(hp, comptime dispatch.bufSlot(root, "hp"));
    try enc.setTensorReadOnly(pred, comptime dispatch.bufSlot(root, "pred"));
    try enc.setTensorReadOnly(succ, comptime dispatch.bufSlot(root, "succ"));
    try enc.setTensorReadOnly(anchor, comptime dispatch.bufSlot(root, "anchor"));
    try enc.setTensorReadOnly(inv_temps, comptime dispatch.bufSlot(root, "inv_temps"));
    try enc.setTensorReadOnly(fmeta, comptime dispatch.bufSlot(root, "fmeta"));
    try enc.setTensorReadOnly(seeds, comptime dispatch.bufSlot(root, "seeds"));
    try enc.setTensor(picks, comptime dispatch.bufSlot(root, "picks"));
    try enc.setTensor(out_probs, comptime dispatch.bufSlot(root, "out_probs"));
    try enc.setTensor(chosen_q, comptime dispatch.bufSlot(root, "chosen_q"));
    try enc.setValue(SampledSelectParams, &p, comptime dispatch.paramsSlot(root));
    try enc.launchThreadgroups(v.ticket(), .{ 1, spec.batch, 1 }, .{ 256, 1, 1 });
}

pub fn encodeSampledSelect(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: SampledSelectSpec,
    cands: Tensor,
    unary: Tensor,
    hp: Tensor,
    pred: Tensor,
    succ: Tensor,
    anchor: Tensor,
    inv_temps: Tensor,
    fmeta: Tensor,
    seeds: Tensor,
    picks: Tensor,
    out_probs: Tensor,
    chosen_q: Tensor,
) Error!void {
    const pso = try compileSampledSelectPipeline(dev, cache, spec);
    return encodeSampledSelectWithPso(enc, pso, spec, cands, unary, hp, pred, succ, anchor, inv_temps, fmeta, seeds, picks, out_probs, chosen_q);
}

test "dflash2 sampled_select function-constant canonicalization and bounds" {
    const fc_canon = try sampledSelectFnConstants(.{ .batch = 1, .eff = 3, .k_sel = 16, .top_k = 0, .vocab_size = 128, .true_mass = false });
    const fc_clamped = try sampledSelectFnConstants(.{ .batch = 1, .eff = 3, .k_sel = 16, .top_k = 16, .vocab_size = 128, .true_mass = false });
    const fc_diff = try sampledSelectFnConstants(.{ .batch = 1, .eff = 3, .k_sel = 16, .top_k = 8, .vocab_size = 128, .true_mass = true });
    try std.testing.expectEqualSlices(@TypeOf(fc_canon.items[0]), fc_canon.slice(), fc_clamped.slice());
    try std.testing.expect(qs.PipelineCache.hashFnConstants(&fc_canon) == qs.PipelineCache.hashFnConstants(&fc_clamped));
    try std.testing.expect(qs.PipelineCache.hashFnConstants(&fc_canon) != qs.PipelineCache.hashFnConstants(&fc_diff));
    try std.testing.expectError(error.InvalidSelectorTopK, sampledSelectFnConstants(.{ .batch = 1, .eff = 3, .k_sel = 0, .top_k = 0, .vocab_size = 128, .true_mass = false }));
    try std.testing.expectError(error.InvalidSelectorTopK, sampledSelectFnConstants(.{ .batch = 1, .eff = 3, .k_sel = 65, .top_k = 0, .vocab_size = 128, .true_mass = false }));
}
