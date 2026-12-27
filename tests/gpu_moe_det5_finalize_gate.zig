// SPDX-License-Identifier: Apache-2.0
//! Served-Dispatch Per-Row Verification & Paired A/B/B/A Gate for Prefill HINT8 MoE Stage-2 DET5
//! Overflow Table Build + Deterministic Q31.22 Finalize (PR #9):
//!   - `L154` `hint8_moe_det5_build_table`        -> `nax_int8_moe_det5_build_table`
//!   - `L158` `hint8_moe_det_i32_fin_det5_shared` -> `nax_int8_moe_det_i32_fin_det5_shared_k2048_v8_bf16`
//!   - `L316` `hint8_moe_det_i32_fin_det5`        -> `nax_int8_moe_det_i32_fin_det5_k2048_v8_f32`
//!
//! For every covered row:
//!   1. Compiles verbatim v1 `src/w8a8/hint8_moe_fused.metal` via `qmlx.custom_kernel.generateSource`
//!      with `row.det5_* .v1_defines` and asserts `gen.fn_name_z == row.pipeline`.
//!   2. Verifies 0-ULP bit-exact parity vs v1 with distinct sentinels and untouched guard tails
//!      across all recorded shapes (`L154` 262144x1; `L158` M in {8, 1279, 17724}; `L316` M = 8)
//!      PLUS synthetic v1-compared boundaries (`cnt in {0, 1, 17, 1024, 262144, 262145}`,
//!      128-entry linear-probe chain, 129-entry probe overflow -> `ht_stat == 2`, duplicate-key
//!      algebraic sum, bloom hit/miss/false-positive on `f0` and `f1`, extreme sigmoid gates,
//!      `M in {1, 2, 7, 16, 31, 33, 256}`).
//!   3. Audits every required branch from the actual buffers via `harness.BranchTracker(Det5Branch)`.
//!   4. Checks independent pure-Zig CPU oracles (exact integer hash+bloom oracle on `L154`,
//!      `f64` oracle on `L158` & `L316`, plus end-to-end `L154 -> L158`/`L316` equivalence).
//!   5. Runs `harness.runGpuMutantSuite` dual-sentinel positive controls + real compiled core-math
//!      GPU mutants across ALL 3 kernels (`L154`: 4 mutants killing all 4 outputs; `L158`: 5 mutants;
//!      `L316`: 4 mutants).
//!   6. Per-row speed gate via `harness.SpeedGate` (standard `microbench_core` timer; requires
//!      `-Dmicrobench=<dir>`).

const std = @import("std");
const qs = @import("quicksilver");
const qmlx = @import("quickmlx");
const nax_int8 = @import("turbonax_nax_int8");
const fusion_gen = @import("turbonax_fusion_generated");
const table = @import("generated_served_dispatch_table.zig");
const harness = @import("gpu_gate_harness.zig");

const det5 = nax_int8.moe_det5_finalize;
const GuardedTensor = harness.GuardedTensor;
const allocGuardedTensor = harness.allocGuardedTensor;
const f32ToBf16Bits = harness.f32ToBf16Bits;
const bf16BitsToF32 = harness.bf16BitsToF32;
const splitmix64 = harness.splitmix64;

const v1_hint8_moe_fused_src = @embedFile("v1_hint8_moe_fused_metal");

const DET5_HT_SIZE: usize = det5.DET5_HT_SIZE;
const DET5_HT_MASK: u32 = det5.DET5_HT_SIZE - 1;
const DET5_MAX_OVF: usize = det5.DET5_MAX_OVF;
const DET5_BLOOM_WORDS: usize = det5.DET5_BLOOM_WORDS;
const DET5_BLOOM_MASK: u32 = det5.DET5_BLOOM_WORDS * 32 - 1;
const DET5_MAX_PROBE: u32 = det5.DET5_MAX_PROBE;
const DET5_HASH_MUL: u32 = det5.DET5_HASH_MUL;
const DET5_K_OUT: usize = det5.DET5_K_OUT;
const DET5_VEC_W: usize = det5.DET5_VEC_W;

const CANONICAL_QNAN_F32_BITS: u32 = 0x7fc00000;
const CANONICAL_QNAN_BF16_BITS: u16 = 0x7fc0;

const Det5Branch = enum {
    build_cnt_zero,
    build_cnt_positive,
    build_cnt_exact_max,
    build_cnt_over_max,
    build_duplicate_key_sum,
    build_hash_linear_probe,
    build_probe_overflow_129,
    fin_stat_zero_fast,
    fin_stat_overflow_nan,
    fin_bloom_miss,
    fin_bloom_hit_f0,
    fin_bloom_hit_f1,
    fin_bloom_false_positive,
    fin_shared_gate_extremes,
};

fn toQsMathMode(m: table.MathMode) qs.MathMode {
    return switch (m) {
        .mlx_safe => .mlx_safe,
        .fast => .fast,
        .precise => .precise,
    };
}

fn parseDType(name: []const u8) !qs.DType {
    if (std.mem.eql(u8, name, "bfloat16")) return .bfloat16;
    if (std.mem.eql(u8, name, "float32") or std.mem.eql(u8, name, "float")) return .float32;
    return error.UnsupportedDType;
}

fn bf16Ulp(x: f64) f64 {
    const ax = @abs(x);
    const min_subnormal = std.math.ldexp(@as(f64, 1.0), -133);
    if (ax <= std.math.ldexp(@as(f64, 1.0), -126)) return min_subnormal;
    const exp: i32 = @intFromFloat(@floor(@log2(ax)));
    return @max(min_subnormal, std.math.ldexp(@as(f64, 1.0), exp - 7));
}

fn f32Ulp(x: f64) f64 {
    const ax = @abs(x);
    const min_subnormal = std.math.ldexp(@as(f64, 1.0), -149);
    if (ax <= std.math.ldexp(@as(f64, 1.0), -126)) return min_subnormal;
    const exp: i32 = @intFromFloat(@floor(@log2(ax)));
    return @max(min_subnormal, std.math.ldexp(@as(f64, 1.0), exp - 23));
}

const V1Compiled = struct {
    gen: qmlx.custom_kernel.GeneratedKernel,
    pso: qs.Pipeline,

    fn deinit(self: *V1Compiled, allocator: std.mem.Allocator) void {
        self.gen.deinit(allocator);
    }
};

// ============================================================================
// 1. Host-Only Contract & Single-Owner Constant Verification (0 GPU calls)
// ============================================================================

pub fn runMoeDet5FinalizeHostContractTests() !void {
    const dispatch = nax_int8.dispatch;

    try std.testing.expectEqual(table.DET5_HT_SIZE, det5.DET5_HT_SIZE);
    try std.testing.expectEqual(table.DET5_MAX_OVF, det5.DET5_MAX_OVF);
    try std.testing.expectEqual(table.DET5_BLOOM_WORDS, det5.DET5_BLOOM_WORDS);
    try std.testing.expectEqual(table.DET5_MAX_PROBE, det5.DET5_MAX_PROBE);
    try std.testing.expectEqual(table.DET5_HASH_MUL, det5.DET5_HASH_MUL);
    try std.testing.expectEqual(table.DET5_K_OUT, det5.DET5_K_OUT);
    try std.testing.expectEqual(table.DET5_VEC_W, det5.DET5_VEC_W);
    try std.testing.expectEqual(table.DET5_MAX_M, det5.DET5_MAX_M);

    var bt_rows: usize = 0;
    var fin_rows: usize = 0;
    var total_shapes: usize = 0;

    for (table.ROWS) |row| {
        if (row.family == .moe_det5_build_table) {
            const sp = row.det5_build_table orelse return error.MissingDet5BuildTableSpec;
            try std.testing.expect(row.v2_graph != null);
            bt_rows += 1;
            for (row.shapes) |_| {
                total_shapes += 1;
                const facts: qs.op_contract.Facts(det5.Det5BuildTableArg) = .init(.{
                    .ovf_idx = dispatch.makeFakeFacts(&.{sp.max_ovf}, .uint32, 1),
                    .ovf_val = dispatch.makeFakeFacts(&.{sp.max_ovf}, .int32, 2),
                    .ovf_cnt = dispatch.makeFakeFacts(&.{1}, .uint32, 3),
                    .ht_key = dispatch.makeFakeFacts(&.{sp.ht_size}, .uint32, 4),
                    .ht_val = dispatch.makeFakeFacts(&.{sp.ht_size}, .int32, 5),
                    .ovf_bloom = dispatch.makeFakeFacts(&.{sp.bloom_words}, .uint32, 6),
                    .ht_stat = dispatch.makeFakeFacts(&.{1}, .uint32, 7),
                });
                const v = try qs.op_contract.validate(&det5.DET5_BUILD_TABLE_CONTRACT, .metal, &facts, {});
                try std.testing.expectEqual(sp.max_ovf, v.dims.max_ovf);
            }
        } else if (row.family == .moe_det_i32_fin_det5) {
            const sp = row.det5_fin orelse return error.MissingDet5FinSpec;
            try std.testing.expect(row.v2_graph != null);
            fin_rows += 1;
            for (row.shapes) |sh| {
                total_shapes += 1;
                const m: usize = sh.n_dim;
                if (sp.with_shared) {
                    const facts: qs.op_contract.Facts(det5.Det5FinSharedBf16Arg) = .init(.{
                        .y_acc = dispatch.makeFakeFacts(&.{ m, sp.k_out }, .int32, 1),
                        .ht_key = dispatch.makeFakeFacts(&.{DET5_HT_SIZE}, .uint32, 2),
                        .ht_val = dispatch.makeFakeFacts(&.{DET5_HT_SIZE}, .int32, 3),
                        .ovf_bloom = dispatch.makeFakeFacts(&.{DET5_BLOOM_WORDS}, .uint32, 4),
                        .ht_stat = dispatch.makeFakeFacts(&.{1}, .uint32, 5),
                        .shared = dispatch.makeFakeFacts(&.{ m, sp.k_out }, .bfloat16, 6),
                        .gate = dispatch.makeFakeFacts(&.{m}, .bfloat16, 7),
                        .y = dispatch.makeFakeFacts(&.{ m, sp.k_out }, .bfloat16, 8),
                    });
                    const v = try qs.op_contract.validate(&det5.DET5_FIN_SHARED_BF16_CONTRACT, .metal, &facts, {});
                    try std.testing.expectEqual(@as(u32, @intCast(m)), v.dims.m_rows);
                } else {
                    const facts: qs.op_contract.Facts(det5.Det5FinF32Arg) = .init(.{
                        .y_acc = dispatch.makeFakeFacts(&.{ m, sp.k_out }, .int32, 1),
                        .ht_key = dispatch.makeFakeFacts(&.{DET5_HT_SIZE}, .uint32, 2),
                        .ht_val = dispatch.makeFakeFacts(&.{DET5_HT_SIZE}, .int32, 3),
                        .ovf_bloom = dispatch.makeFakeFacts(&.{DET5_BLOOM_WORDS}, .uint32, 4),
                        .ht_stat = dispatch.makeFakeFacts(&.{1}, .uint32, 5),
                        .y = dispatch.makeFakeFacts(&.{ m, sp.k_out }, .float32, 6),
                    });
                    const v = try qs.op_contract.validate(&det5.DET5_FIN_F32_CONTRACT, .metal, &facts, {});
                    try std.testing.expectEqual(@as(u32, @intCast(m)), v.dims.m_rows);
                }
            }
        }
    }

    try std.testing.expectEqual(@as(usize, 1), bt_rows);
    try std.testing.expectEqual(@as(usize, 2), fin_rows);
    try std.testing.expectEqual(@as(usize, 5), total_shapes);
}

// ============================================================================
// 2. Verbatim v1 Compilation via Quicksilver `custom_kernel.generateSource`
// ============================================================================

fn compileV1BuildTable(
    allocator: std.mem.Allocator,
    ctx: *qs.Context,
    row: table.DispatchRow,
    ovf_idx: qs.Tensor,
    ovf_val: qs.Tensor,
    ovf_cnt: qs.Tensor,
    ht_key: qs.Tensor,
    ht_val: qs.Tensor,
    ovf_bloom: qs.Tensor,
    ht_stat: qs.Tensor,
) !V1Compiled {
    const sp = row.det5_build_table orelse return error.MissingDet5BuildTableSpec;
    const desc: qmlx.custom_kernel.KernelDesc = .{
        .name = row.base_name,
        .input_names = &.{ "OVF_IDX", "OVF_VAL", "OVF_CNT" },
        .output_names = &.{ "HT_KEY", "HT_VAL", "OVF_BLOOM", "HT_STAT" },
        .source = v1_hint8_moe_fused_src,
        .header = sp.v1_defines,
        .atomic_outputs = true,
        .math_mode = toQsMathMode(row.math_mode),
    };
    const ins = [_]qs.Tensor{ ovf_idx, ovf_val, ovf_cnt };
    const outs = [_]qs.Tensor{ ht_key, ht_val, ovf_bloom, ht_stat };
    var gen = try qmlx.custom_kernel.generateSource(allocator, desc, &ins, &outs, &.{});
    errdefer gen.deinit(allocator);
    try std.testing.expectEqualStrings(row.pipeline, gen.fn_name_z);
    const pso = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{
        .fn_name_z = gen.fn_name_z,
        .msl_source = gen.source,
        .math_mode = desc.math_mode,
    });
    return .{ .gen = gen, .pso = pso };
}

fn compileV1Fin(
    allocator: std.mem.Allocator,
    ctx: *qs.Context,
    row: table.DispatchRow,
    y_acc: qs.Tensor,
    ht_key: qs.Tensor,
    ht_val: qs.Tensor,
    ovf_bloom: qs.Tensor,
    ht_stat: qs.Tensor,
    shared: ?qs.Tensor,
    gate: ?qs.Tensor,
    y_out: qs.Tensor,
    check_pipeline_name: bool,
) !V1Compiled {
    const sp = row.det5_fin orelse return error.MissingDet5FinSpec;
    const out_dt = try parseDType(sp.out_t);
    const in_names_sh = [_][]const u8{ "Y_ACC", "HT_KEY", "HT_VAL", "OVF_BLOOM", "HT_STAT", "SHARED", "GATE" };
    const in_names_nosh = [_][]const u8{ "Y_ACC", "HT_KEY", "HT_VAL", "OVF_BLOOM", "HT_STAT" };
    const desc: qmlx.custom_kernel.KernelDesc = .{
        .name = row.base_name,
        .input_names = if (sp.with_shared) &in_names_sh else &in_names_nosh,
        .output_names = &.{"Y"},
        .source = v1_hint8_moe_fused_src,
        .header = sp.v1_defines,
        .atomic_outputs = false,
        .math_mode = toQsMathMode(row.math_mode),
    };
    var in_buf: [7]qs.Tensor = undefined;
    var targs_buf: [4]qmlx.custom_kernel.TemplateBinding = undefined;
    const ins: []const qs.Tensor = if (sp.with_shared) blk: {
        in_buf[0] = y_acc;
        in_buf[1] = ht_key;
        in_buf[2] = ht_val;
        in_buf[3] = ovf_bloom;
        in_buf[4] = ht_stat;
        in_buf[5] = shared.?;
        in_buf[6] = gate.?;
        break :blk in_buf[0..7];
    } else blk: {
        in_buf[0] = y_acc;
        in_buf[1] = ht_key;
        in_buf[2] = ht_val;
        in_buf[3] = ovf_bloom;
        in_buf[4] = ht_stat;
        break :blk in_buf[0..5];
    };
    const targs: []const qmlx.custom_kernel.TemplateBinding = if (sp.with_shared) blk: {
        const sh_dt = try parseDType(sp.sh_t);
        targs_buf[0] = .{ .name = "OUT_T", .value = .{ .dtype = out_dt } };
        targs_buf[1] = .{ .name = "SH_T", .value = .{ .dtype = sh_dt } };
        targs_buf[2] = .{ .name = "K_OUT", .value = .{ .int = @intCast(sp.k_out) } };
        targs_buf[3] = .{ .name = "VEC_W", .value = .{ .int = @intCast(sp.vec_w) } };
        break :blk targs_buf[0..4];
    } else blk: {
        targs_buf[0] = .{ .name = "OUT_T", .value = .{ .dtype = out_dt } };
        targs_buf[1] = .{ .name = "K_OUT", .value = .{ .int = @intCast(sp.k_out) } };
        targs_buf[2] = .{ .name = "VEC_W", .value = .{ .int = @intCast(sp.vec_w) } };
        break :blk targs_buf[0..3];
    };
    const outs = [_]qs.Tensor{y_out};
    var gen = try qmlx.custom_kernel.generateSource(allocator, desc, ins, &outs, targs);
    errdefer gen.deinit(allocator);
    if (check_pipeline_name) try std.testing.expectEqualStrings(row.pipeline, gen.fn_name_z);
    const pso = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{
        .fn_name_z = gen.fn_name_z,
        .msl_source = gen.source,
        .math_mode = desc.math_mode,
    });
    return .{ .gen = gen, .pso = pso };
}

// ============================================================================
// 3. Pure-Zig Exact CPU Oracles (Build Table + Finalize f64)
// ============================================================================

const CpuBuildOracle = struct {
    ht_key: []u32,
    ht_val: []i32,
    ovf_bloom: []u32,
    ht_stat: u32,
    occupied_mask: []bool,
    bloom_mask: []bool,

    fn deinit(self: *CpuBuildOracle, allocator: std.mem.Allocator) void {
        allocator.free(self.ht_key);
        allocator.free(self.ht_val);
        allocator.free(self.ovf_bloom);
        allocator.free(self.occupied_mask);
        allocator.free(self.bloom_mask);
    }
};

fn runCpuBuildTableOracle(
    allocator: std.mem.Allocator,
    ovf_idx: []const u32,
    ovf_val: []const i32,
    cnt: u32,
) !CpuBuildOracle {
    const ht_key = try allocator.alloc(u32, DET5_HT_SIZE);
    errdefer allocator.free(ht_key);
    const ht_val = try allocator.alloc(i32, DET5_HT_SIZE);
    errdefer allocator.free(ht_val);
    const ovf_bloom = try allocator.alloc(u32, DET5_BLOOM_WORDS);
    errdefer allocator.free(ovf_bloom);
    const occupied_mask = try allocator.alloc(bool, DET5_HT_SIZE);
    errdefer allocator.free(occupied_mask);
    const bloom_mask = try allocator.alloc(bool, DET5_BLOOM_WORDS);
    errdefer allocator.free(bloom_mask);
    @memset(ht_key, 0);
    @memset(ht_val, 0);
    @memset(ovf_bloom, 0);
    @memset(occupied_mask, false);
    @memset(bloom_mask, false);

    var ht_stat: u32 = 0;
    if (cnt == 0) {
        return .{ .ht_key = ht_key, .ht_val = ht_val, .ovf_bloom = ovf_bloom, .ht_stat = ht_stat, .occupied_mask = occupied_mask, .bloom_mask = bloom_mask };
    }
    if (cnt > DET5_MAX_OVF) {
        ht_stat |= 2;
        return .{ .ht_key = ht_key, .ht_val = ht_val, .ovf_bloom = ovf_bloom, .ht_stat = ht_stat, .occupied_mask = occupied_mask, .bloom_mask = bloom_mask };
    }
    ht_stat |= 1;
    for (0..cnt) |i| {
        const idx = ovf_idx[i];
        const hi = ovf_val[i];
        const key: u32 = idx +% 1;
        var slot: u32 = (key *% DET5_HASH_MUL) & DET5_HT_MASK;
        var ok = false;
        var p: u32 = 0;
        while (p < DET5_MAX_PROBE) : (p += 1) {
            const cur = ht_key[slot];
            if (cur == key) {
                ok = true;
                break;
            }
            if (cur == 0) {
                ht_key[slot] = key;
                occupied_mask[slot] = true;
                ok = true;
                break;
            }
            slot = (slot + 1) & DET5_HT_MASK;
        }
        if (ok) {
            ht_val[slot] +%= hi;
            const bbit: u32 = (idx >> 2) & DET5_BLOOM_MASK;
            ovf_bloom[bbit >> 5] |= (@as(u32, 1) << @intCast(bbit & 31));
            bloom_mask[bbit >> 5] = true;
        } else {
            ht_stat |= 2;
        }
    }
    return .{ .ht_key = ht_key, .ht_val = ht_val, .ovf_bloom = ovf_bloom, .ht_stat = ht_stat, .occupied_mask = occupied_mask, .bloom_mask = bloom_mask };
}

fn lookupHashTable(ht_key: []const u32, ht_val: []const i32, idx: u32) ?i32 {
    const key: u32 = idx +% 1;
    var slot: u32 = (key *% DET5_HASH_MUL) & DET5_HT_MASK;
    var p: u32 = 0;
    while (p < DET5_MAX_PROBE) : (p += 1) {
        const cur = ht_key[slot];
        if (cur == key) return ht_val[slot];
        if (cur == 0) return null;
        slot = (slot + 1) & DET5_HT_MASK;
    }
    return null;
}

/// Verifies semantic equivalence between GPU `(ht_key, ht_val, ovf_bloom, ht_stat)` and CPU oracle
/// even when concurrent colliding keys acquire linear-probe slots in different thread orders.
fn verifyBuildTableSemanticAndUnwritten(
    ht_key_g: GuardedTensor,
    ht_val_g: GuardedTensor,
    ovf_bloom_g: GuardedTensor,
    ht_stat_g: GuardedTensor,
    oracle: *const CpuBuildOracle,
    exact_slot_order: bool,
    label: []const u8,
) !void {
    const hk = ht_key_g.view.hostSlice(u32).?;
    const hv = ht_val_g.view.hostSlice(i32).?;
    const bl = ovf_bloom_g.view.hostSlice(u32).?;
    const hs = ht_stat_g.view.hostSlice(u32).?;

    // Status word and bloom filter are always 100% deterministic and bit-exact.
    if (hs[0] != oracle.ht_stat) {
        std.debug.print("[DET5-ORACLE {s}] FAIL ht_stat got={d} want={d}\n", .{ label, hs[0], oracle.ht_stat });
        return error.Det5OracleMismatch;
    }
    for (0..DET5_BLOOM_WORDS) |w| {
        if (bl[w] != oracle.ovf_bloom[w]) {
            std.debug.print("[DET5-ORACLE {s}] FAIL bloom[{d}] got=0x{x} want=0x{x}\n", .{ label, w, bl[w], oracle.ovf_bloom[w] });
            return error.Det5OracleMismatch;
        }
    }

    if (exact_slot_order) {
        for (0..DET5_HT_SIZE) |s| {
            if (hk[s] != oracle.ht_key[s] or hv[s] != oracle.ht_val[s]) {
                std.debug.print(
                    "[DET5-ORACLE {s}] FAIL exact slot={d} got=({d},{d}) want=({d},{d})\n",
                    .{ label, s, hk[s], hv[s], oracle.ht_key[s], oracle.ht_val[s] },
                );
                return error.Det5OracleMismatch;
            }
        }
        return;
    }

    // Colliding case (when no probe overflow): exact same occupied slot set, 0 in every unoccupied
    // slot, and every oracle key resolves to the exact same algebraic sum in GPU table!
    if ((oracle.ht_stat & 2) == 0) {
        var gpu_occ: usize = 0;
        var ref_occ: usize = 0;
        for (0..DET5_HT_SIZE) |s| {
            if (oracle.occupied_mask[s]) {
                ref_occ += 1;
                if (hk[s] == 0) {
                    std.debug.print("[DET5-ORACLE {s}] FAIL expected occupied slot={d} is empty\n", .{ label, s });
                    return error.Det5OracleMismatch;
                }
            } else {
                if (hk[s] != 0 or hv[s] != 0) {
                    std.debug.print("[DET5-ORACLE {s}] FAIL unoccupied slot={d} dirty=({d},{d})\n", .{ label, s, hk[s], hv[s] });
                    return error.UnwrittenLogicalSlotModified;
                }
            }
            if (hk[s] != 0) gpu_occ += 1;
        }
        try std.testing.expectEqual(ref_occ, gpu_occ);
        for (0..DET5_HT_SIZE) |s| {
            if (oracle.ht_key[s] != 0) {
                const idx = oracle.ht_key[s] -% 1;
                const got_v = lookupHashTable(hk, hv, idx) orelse {
                    std.debug.print("[DET5-ORACLE {s}] FAIL missing key idx={d}\n", .{ label, idx });
                    return error.Det5OracleMismatch;
                };
                if (got_v != oracle.ht_val[s]) {
                    std.debug.print("[DET5-ORACLE {s}] FAIL key idx={d} got={d} want={d}\n", .{ label, idx, got_v, oracle.ht_val[s] });
                    return error.Det5OracleMismatch;
                }
            }
        }
    }
}

fn verifyFinalizeF64Oracle(
    y_acc: []const i32,
    ht_key: []const u32,
    ht_val: []const i32,
    ovf_bloom: []const u32,
    ht_stat: u32,
    shared_bf16: ?[]const u16,
    gate_bf16: ?[]const u16,
    y_out_bf16: ?[]const u16,
    y_out_f32: ?[]const f32,
    m_rows: usize,
    tracker: *harness.BranchTracker(Det5Branch),
    label: []const u8,
) !void {
    const inv_q22: f64 = std.math.ldexp(@as(f64, 1.0), -22);
    const f32_u: f64 = std.math.ldexp(@as(f64, 1.0), -24);

    if ((ht_stat & 2) != 0) {
        tracker.record(.fin_stat_overflow_nan);
        for (0..m_rows * DET5_K_OUT) |idx| {
            if (y_out_bf16) |bf| {
                if (bf[idx] != CANONICAL_QNAN_BF16_BITS) {
                    std.debug.print("[DET5-FIN-ORACLE {s}] FAIL expected canonical bf16 qNaN 0x7fc0 at {d}, got 0x{x}\n", .{ label, idx, bf[idx] });
                    return error.Det5OracleMismatch;
                }
            } else {
                const bits: u32 = @bitCast(y_out_f32.?[idx]);
                if (bits != CANONICAL_QNAN_F32_BITS) {
                    std.debug.print("[DET5-FIN-ORACLE {s}] FAIL expected canonical f32 qNaN 0x7fc00000 at {d}, got 0x{x}\n", .{ label, idx, bits });
                    return error.Det5OracleMismatch;
                }
            }
        }
        return;
    }

    if ((ht_stat & 1) == 0) {
        tracker.record(.fin_stat_zero_fast);
    }

    var saw_neg_gate = false;
    var saw_zero_gate = false;
    var saw_pos_gate = false;
    var saw_ext_gate = false;

    for (0..m_rows) |row| {
        var sg_f64: f64 = 0.0;
        if (gate_bf16) |g| {
            const gv: f64 = @floatCast(bf16BitsToF32(g[row]));
            if (gv < -0.1) saw_neg_gate = true;
            if (gv == 0.0) saw_zero_gate = true;
            if (gv > 0.1) saw_pos_gate = true;
            if (@abs(gv) >= 10.0) saw_ext_gate = true;
            sg_f64 = 1.0 / (1.0 + @exp(-gv));
        }

        for (0..DET5_K_OUT) |col| {
            const off = row * DET5_K_OUT + col;
            var want: f64 = @as(f64, @floatFromInt(y_acc[off])) * inv_q22;
            var mag: f64 = @abs(want);

            if ((ht_stat & 1) != 0) {
                const bbit: u32 = (@as(u32, @intCast(off)) >> 2) & DET5_BLOOM_MASK;
                const bloom_set = (ovf_bloom[bbit >> 5] & (@as(u32, 1) << @intCast(bbit & 31))) != 0;
                if (!bloom_set) {
                    tracker.record(.fin_bloom_miss);
                } else {
                    if (lookupHashTable(ht_key, ht_val, @intCast(off))) |hv| {
                        const add_val: f64 = @as(f64, @floatFromInt(hv)) * 32.0;
                        want += add_val;
                        mag += @abs(add_val);
                        if ((col & 7) < 4) {
                            tracker.record(.fin_bloom_hit_f0);
                        } else {
                            tracker.record(.fin_bloom_hit_f1);
                        }
                    } else {
                        tracker.record(.fin_bloom_false_positive);
                    }
                }
            }

            if (shared_bf16) |sh| {
                const sv: f64 = @floatCast(bf16BitsToF32(sh[off]));
                const prod = sv * sg_f64;
                want += prod;
                mag += @abs(prod);
            }

            if (y_out_bf16) |bf| {
                const got: f64 = @floatCast(bf16BitsToF32(bf[off]));
                const err = @abs(got - want);
                const bound = 0.5 * @max(bf16Ulp(want), bf16Ulp(got)) + 16.0 * f32_u * @max(mag, 1.0);
                if (err > bound) {
                    std.debug.print(
                        "[DET5-FIN-ORACLE {s}] FAIL bf16 off={d} want={d:.6} got={d:.6} err={e:.3} > bound={e:.3}\n",
                        .{ label, off, want, got, err, bound },
                    );
                    return error.OracleBoundExceeded;
                }
            } else {
                const got: f64 = @floatCast(y_out_f32.?[off]);
                const err = @abs(got - want);
                const bound = 4.0 * @max(f32Ulp(want), f32Ulp(got)) + 8.0 * f32_u * @max(mag, 1.0);
                if (err > bound) {
                    std.debug.print(
                        "[DET5-FIN-ORACLE {s}] FAIL f32 off={d} want={d:.6} got={d:.6} err={e:.3} > bound={e:.3}\n",
                        .{ label, off, want, got, err, bound },
                    );
                    return error.OracleBoundExceeded;
                }
            }
        }
    }

    if (saw_neg_gate and saw_zero_gate and saw_pos_gate and saw_ext_gate) {
        tracker.record(.fin_shared_gate_extremes);
    }
}

// ============================================================================
// 4. Deterministic Input Builders (Audited Branch-Complete Fixtures)
// ============================================================================

fn fillYAccAndShared(
    y_acc: []i32,
    shared_opt: ?[]u16,
    gate_opt: ?[]u16,
    m_rows: usize,
    seed: u64,
) void {
    for (0..m_rows * DET5_K_OUT) |i| {
        const r = splitmix64(seed +% @as(u64, @intCast(i)));
        // Span signed Q31.22 range including large negative/positive values & zero.
        const raw: i32 = @bitCast(@as(u32, @truncate(r)));
        y_acc[i] = if (i % 13 == 0) 0 else @divTrunc(raw, 4);
    }
    if (shared_opt) |sh| {
        harness.fillDeterministicBf16(sh, seed +% 0x1001, 2.5);
    }
    if (gate_opt) |gt| {
        const special_gates = [_]f32{ -80.0, -10.0, -0.75, 0.0, 0.25, 1.5, 10.0, 80.0 };
        for (0..m_rows) |r| {
            if (r < special_gates.len) {
                gt[r] = f32ToBf16Bits(special_gates[r]);
            } else {
                const h = splitmix64(seed +% 0x2002 +% @as(u64, @intCast(r)));
                const u: f32 = @as(f32, @floatFromInt(h & 0xFFFF)) / 32768.0 - 1.0;
                gt[r] = f32ToBf16Bits(u * 4.0);
            }
        }
    }
}

/// Fills an audited, collision-free sparse overflow log (`exact_slot_order == true`) with:
///   - `f0` hits (col % 8 in 0..3) and `f1` hits (col % 8 in 4..7)
///   - duplicate keys summing positive + negative `hi`
///   - bloom false-positive neighbors (`idx` at `row_off`, sibling `idx + 1` empty in HT)
///   - zero hash-slot collisions across distinct keys (so v1 and v2 produce bit-identical `ht_key`/`ht_val`).
fn fillCollisionFreeOvfLog(
    allocator: std.mem.Allocator,
    ovf_idx: []u32,
    ovf_val: []i32,
    max_target_off: usize,
    target_cnt: u32,
    seed: u64,
    tracker: ?*harness.BranchTracker(Det5Branch),
) !u32 {
    @memset(ovf_idx, 0);
    @memset(ovf_val, 0);
    if (target_cnt == 0) {
        if (tracker) |t| t.record(.build_cnt_zero);
        return 0;
    }

    var used_slot = try allocator.alloc(u32, DET5_HT_SIZE);
    defer allocator.free(used_slot);
    @memset(used_slot, 0);

    var n: u32 = 0;
    const cap: u32 = @min(target_cnt, @as(u32, @intCast(DET5_MAX_OVF)));

    // Plant guaranteed f0 hit + duplicate-key sum (positive + negative hi) + f1 hit + bloom-neighbor false positive!
    if (cap >= 4 and max_target_off >= 16) {
        const planted = [_]struct { idx: u32, val: i32 }{
            .{ .idx = 0, .val = 5 }, // f0 lane 0 (bloom bit 0 -> lanes 1..3 are bloom false positives!)
            .{ .idx = 0, .val = -2 }, // duplicate key sum -> net +3
            .{ .idx = 5, .val = -7 }, // f1 lane 1 (bloom bit 1 -> lanes 4,6,7 are bloom false positives!)
            .{ .idx = 5, .val = 3 }, // duplicate key sum -> net -4
        };
        for (planted) |pl| {
            const key = pl.idx +% 1;
            const slot = (key *% DET5_HASH_MUL) & DET5_HT_MASK;
            used_slot[slot] = key;
            ovf_idx[n] = pl.idx;
            ovf_val[n] = pl.val;
            n += 1;
        }
        if (tracker) |t| t.record(.build_duplicate_key_sum);
    }

    var attempt: u64 = 0;
    while (n < cap) : (attempt += 1) {
        const h = splitmix64(seed +% attempt);
        const idx: u32 = @intCast(h % @as(u64, @intCast(max_target_off)));
        const key: u32 = idx +% 1;
        const slot: u32 = (key *% DET5_HASH_MUL) & DET5_HT_MASK;
        // Allow same key (duplicate sum) or empty slot; skip distinct-key slot collision so slot order is deterministic.
        if (used_slot[slot] != 0 and used_slot[slot] != key) continue;
        used_slot[slot] = key;
        const raw_v: i32 = @as(i32, @intCast((h >> 32) % 31)) - 15;
        ovf_idx[n] = idx;
        ovf_val[n] = if (raw_v == 0) 1 else raw_v;
        n += 1;
    }

    if (tracker) |t| {
        if (n > 0) t.record(.build_cnt_positive);
        if (n == DET5_MAX_OVF) t.record(.build_cnt_exact_max);
    }
    return n;
}

/// Fills an explicit hash-collision log using `idx_j = base_idx + j * DET5_HT_SIZE` so ALL
/// `chain_len` distinct keys hash to the EXACT SAME initial slot `(base_key * HASH_MUL) & HT_MASK`.
///   - `chain_len == 128` exercises probe depths `0..127` (maximum valid chain, `ht_stat == 1`).
///   - `chain_len == 129` triggers `probe == 128` overflow (`ok = false` -> `ht_stat |= 2`).
fn fillHashCollisionChainLog(
    ovf_idx: []u32,
    ovf_val: []i32,
    base_idx: u32,
    chain_len: u32,
    add_duplicates: bool,
) u32 {
    @memset(ovf_idx, 0);
    @memset(ovf_val, 0);
    var n: u32 = 0;
    for (0..chain_len) |j| {
        const idx: u32 = base_idx +% @as(u32, @intCast(j)) *% @as(u32, @intCast(DET5_HT_SIZE));
        const val: i32 = if ((j & 1) == 0) @as(i32, @intCast(j + 1)) else -@as(i32, @intCast(j + 1));
        ovf_idx[n] = idx;
        ovf_val[n] = val;
        n += 1;
        if (add_duplicates and j < 4) {
            ovf_idx[n] = idx;
            ovf_val[n] = 10;
            n += 1;
        }
    }
    return n;
}

// ============================================================================
// 5. GPU Dispatch Helpers (v1 & v2)
// ============================================================================

fn encodeBuildTableV1(
    ctx: *qs.Context,
    enc: *qs.Encoder,
    v1: *const V1Compiled,
    ovf_idx: qs.Tensor,
    ovf_val: qs.Tensor,
    ovf_cnt: qs.Tensor,
    ht_key: qs.Tensor,
    ht_val: qs.Tensor,
    ovf_bloom: qs.Tensor,
    ht_stat: qs.Tensor,
) !void {
    const ins = [_]qs.Tensor{ ovf_idx, ovf_val, ovf_cnt };
    const outs = [_]qs.Tensor{ ht_key, ht_val, ovf_bloom, ht_stat };
    try qmlx.custom_kernel.dispatchPsoRw(
        ctx.dev,
        &ctx.pipelines,
        enc,
        v1.pso,
        v1.gen.shape_infos,
        &ins,
        &outs,
        .{ det5.DET5_MAX_OVF, 1, 1 },
        .{ 256, 1, 1 },
        null,
    );
}

fn dispatchBuildTableV1(
    ctx: *qs.Context,
    v1: *const V1Compiled,
    ovf_idx: qs.Tensor,
    ovf_val: qs.Tensor,
    ovf_cnt: qs.Tensor,
    ht_key: qs.Tensor,
    ht_val: qs.Tensor,
    ovf_bloom: qs.Tensor,
    ht_stat: qs.Tensor,
) !void {
    var cb = try ctx.beginCommandBuffer(false);
    var enc = try cb.beginCompute();
    try encodeBuildTableV1(ctx, &enc, v1, ovf_idx, ovf_val, ovf_cnt, ht_key, ht_val, ovf_bloom, ht_stat);
    enc.end();
    _ = try cb.commitAndWait();
}

fn dispatchBuildTableV2(
    ctx: *qs.Context,
    ovf_idx: qs.Tensor,
    ovf_val: qs.Tensor,
    ovf_cnt: qs.Tensor,
    ht_key: qs.Tensor,
    ht_val: qs.Tensor,
    ovf_bloom: qs.Tensor,
    ht_stat: qs.Tensor,
) !nax_int8.dispatch.DispatchResult {
    var cb = try ctx.beginCommandBuffer(false);
    var enc = try cb.beginCompute();
    const res = try det5.encodeMoeDet5BuildTable(ctx.dev, &ctx.pipelines, &enc, .{
        .ovf_idx = ovf_idx,
        .ovf_val = ovf_val,
        .ovf_cnt = ovf_cnt,
        .ht_key = ht_key,
        .ht_val = ht_val,
        .ovf_bloom = ovf_bloom,
        .ht_stat = ht_stat,
    });
    enc.end();
    _ = try cb.commitAndWait();
    return res;
}

fn encodeFinV1(
    ctx: *qs.Context,
    enc: *qs.Encoder,
    v1: *const V1Compiled,
    with_shared: bool,
    m_rows: u32,
    y_acc: qs.Tensor,
    ht_key: qs.Tensor,
    ht_val: qs.Tensor,
    ovf_bloom: qs.Tensor,
    ht_stat: qs.Tensor,
    shared: ?qs.Tensor,
    gate: ?qs.Tensor,
    y_out: qs.Tensor,
) !void {
    var in_buf: [7]qs.Tensor = undefined;
    const ins: []const qs.Tensor = if (with_shared) blk: {
        in_buf[0] = y_acc;
        in_buf[1] = ht_key;
        in_buf[2] = ht_val;
        in_buf[3] = ovf_bloom;
        in_buf[4] = ht_stat;
        in_buf[5] = shared.?;
        in_buf[6] = gate.?;
        break :blk in_buf[0..7];
    } else blk: {
        in_buf[0] = y_acc;
        in_buf[1] = ht_key;
        in_buf[2] = ht_val;
        in_buf[3] = ovf_bloom;
        in_buf[4] = ht_stat;
        break :blk in_buf[0..5];
    };
    const outs = [_]qs.Tensor{y_out};
    try qmlx.custom_kernel.dispatchPsoRw(
        ctx.dev,
        &ctx.pipelines,
        enc,
        v1.pso,
        v1.gen.shape_infos,
        ins,
        &outs,
        .{ det5.DET5_K_OUT / det5.DET5_VEC_W, m_rows, 1 },
        .{ det5.DET5_K_OUT / det5.DET5_VEC_W, 1, 1 },
        null,
    );
}

fn dispatchFinV1(
    ctx: *qs.Context,
    v1: *const V1Compiled,
    with_shared: bool,
    m_rows: u32,
    y_acc: qs.Tensor,
    ht_key: qs.Tensor,
    ht_val: qs.Tensor,
    ovf_bloom: qs.Tensor,
    ht_stat: qs.Tensor,
    shared: ?qs.Tensor,
    gate: ?qs.Tensor,
    y_out: qs.Tensor,
) !void {
    var cb = try ctx.beginCommandBuffer(false);
    var enc = try cb.beginCompute();
    try encodeFinV1(ctx, &enc, v1, with_shared, m_rows, y_acc, ht_key, ht_val, ovf_bloom, ht_stat, shared, gate, y_out);
    enc.end();
    _ = try cb.commitAndWait();
}

fn encodeFinV2(
    ctx: *qs.Context,
    enc: *qs.Encoder,
    with_shared: bool,
    y_acc: qs.Tensor,
    ht_key: qs.Tensor,
    ht_val: qs.Tensor,
    ovf_bloom: qs.Tensor,
    ht_stat: qs.Tensor,
    shared: ?qs.Tensor,
    gate: ?qs.Tensor,
    y_out: qs.Tensor,
) !nax_int8.dispatch.DispatchResult {
    return if (with_shared)
        try det5.encodeMoeDetI32FinDet5SharedBf16(ctx.dev, &ctx.pipelines, enc, .{
            .y_acc = y_acc,
            .ht_key = ht_key,
            .ht_val = ht_val,
            .ovf_bloom = ovf_bloom,
            .ht_stat = ht_stat,
            .shared = shared.?,
            .gate = gate.?,
            .y = y_out,
        })
    else
        try det5.encodeMoeDetI32FinDet5F32(ctx.dev, &ctx.pipelines, enc, .{
            .y_acc = y_acc,
            .ht_key = ht_key,
            .ht_val = ht_val,
            .ovf_bloom = ovf_bloom,
            .ht_stat = ht_stat,
            .y = y_out,
        });
}

fn dispatchFinV2(
    ctx: *qs.Context,
    with_shared: bool,
    y_acc: qs.Tensor,
    ht_key: qs.Tensor,
    ht_val: qs.Tensor,
    ovf_bloom: qs.Tensor,
    ht_stat: qs.Tensor,
    shared: ?qs.Tensor,
    gate: ?qs.Tensor,
    y_out: qs.Tensor,
) !nax_int8.dispatch.DispatchResult {
    var cb = try ctx.beginCommandBuffer(false);
    var enc = try cb.beginCompute();
    const res = try encodeFinV2(ctx, &enc, with_shared, y_acc, ht_key, ht_val, ovf_bloom, ht_stat, shared, gate, y_out);
    enc.end();
    _ = try cb.commitAndWait();
    return res;
}

// ============================================================================
// 6. Core-Math GPU Mutant Suites via Shared `harness.runGpuMutantSuite`
// ============================================================================

const BuildMutantCtx = struct {
    ovf_idx: qs.Tensor,
    ovf_val: qs.Tensor,
    ovf_cnt: qs.Tensor,
    ht_key: qs.Tensor,
    ht_val: qs.Tensor,
    ovf_bloom: qs.Tensor,
    ht_stat: qs.Tensor,
};

fn dispatchBuildMutantPso(ctx: *qs.Context, pso: qs.Pipeline, u: BuildMutantCtx) !void {
    const facts: qs.op_contract.Facts(det5.Det5BuildTableArg) = .init(.{
        .ovf_idx = u.ovf_idx.facts(),
        .ovf_val = u.ovf_val.facts(),
        .ovf_cnt = u.ovf_cnt.facts(),
        .ht_key = u.ht_key.facts(),
        .ht_val = u.ht_val.facts(),
        .ovf_bloom = u.ovf_bloom.facts(),
        .ht_stat = u.ht_stat.facts(),
    });
    const v = try qs.op_contract.validate(&det5.DET5_BUILD_TABLE_CONTRACT, .metal, &facts, {});
    var cb = try ctx.beginCommandBuffer(false);
    var enc = try cb.beginCompute();
    try enc.bindPipeline(v.ticket(), pso);
    const root = nax_int8.graphs.graph_nax_int8_moe_det5_build_table.single;
    try enc.setTensorReadOnly(u.ovf_idx, comptime nax_int8.dispatch.bufSlot(root, "ovf_idx"));
    try enc.setTensorReadOnly(u.ovf_val, comptime nax_int8.dispatch.bufSlot(root, "ovf_val"));
    try enc.setTensorReadOnly(u.ovf_cnt, comptime nax_int8.dispatch.bufSlot(root, "ovf_cnt"));
    try enc.setTensor(u.ht_key, comptime nax_int8.dispatch.bufSlot(root, "ht_key"));
    try enc.setTensor(u.ht_val, comptime nax_int8.dispatch.bufSlot(root, "ht_val"));
    try enc.setTensor(u.ovf_bloom, comptime nax_int8.dispatch.bufSlot(root, "ovf_bloom"));
    try enc.setTensor(u.ht_stat, comptime nax_int8.dispatch.bufSlot(root, "ht_stat"));
    try enc.launchThreadgroups(v.ticket(), .{ det5.DET5_MAX_OVF / 256, 1, 1 }, .{ 256, 1, 1 });
    enc.end();
    _ = try cb.commitAndWait();
}

const FinSharedMutantCtx = struct {
    m_rows: u32,
    y_acc: qs.Tensor,
    ht_key: qs.Tensor,
    ht_val: qs.Tensor,
    ovf_bloom: qs.Tensor,
    ht_stat: qs.Tensor,
    shared: qs.Tensor,
    gate: qs.Tensor,
    y: qs.Tensor,
};

fn dispatchFinSharedMutantPso(ctx: *qs.Context, pso: qs.Pipeline, u: FinSharedMutantCtx) !void {
    const facts: qs.op_contract.Facts(det5.Det5FinSharedBf16Arg) = .init(.{
        .y_acc = u.y_acc.facts(),
        .ht_key = u.ht_key.facts(),
        .ht_val = u.ht_val.facts(),
        .ovf_bloom = u.ovf_bloom.facts(),
        .ht_stat = u.ht_stat.facts(),
        .shared = u.shared.facts(),
        .gate = u.gate.facts(),
        .y = u.y.facts(),
    });
    const v = try qs.op_contract.validate(&det5.DET5_FIN_SHARED_BF16_CONTRACT, .metal, &facts, {});
    const p: nax_int8.graphs.MoeRotRouterGateParams = .{ .m_rows = u.m_rows };
    var cb = try ctx.beginCommandBuffer(false);
    var enc = try cb.beginCompute();
    try enc.bindPipeline(v.ticket(), pso);
    const root = nax_int8.graphs.graph_nax_int8_moe_det_i32_fin_det5_shared_k2048_v8_bf16.single;
    try enc.setTensorReadOnly(u.y_acc, comptime nax_int8.dispatch.bufSlot(root, "y_acc"));
    try enc.setTensorReadOnly(u.ht_key, comptime nax_int8.dispatch.bufSlot(root, "ht_key"));
    try enc.setTensorReadOnly(u.ht_val, comptime nax_int8.dispatch.bufSlot(root, "ht_val"));
    try enc.setTensorReadOnly(u.ovf_bloom, comptime nax_int8.dispatch.bufSlot(root, "ovf_bloom"));
    try enc.setTensorReadOnly(u.ht_stat, comptime nax_int8.dispatch.bufSlot(root, "ht_stat"));
    try enc.setTensorReadOnly(u.shared, comptime nax_int8.dispatch.bufSlot(root, "shared"));
    try enc.setTensorReadOnly(u.gate, comptime nax_int8.dispatch.bufSlot(root, "gate"));
    try enc.setTensor(u.y, comptime nax_int8.dispatch.bufSlot(root, "y"));
    try enc.setValue(nax_int8.graphs.MoeRotRouterGateParams, &p, comptime nax_int8.dispatch.paramsSlot(root));
    try enc.launchThreadgroups(v.ticket(), .{ 1, u.m_rows, 1 }, .{ 256, 1, 1 });
    enc.end();
    _ = try cb.commitAndWait();
}

const FinF32MutantCtx = struct {
    m_rows: u32,
    y_acc: qs.Tensor,
    ht_key: qs.Tensor,
    ht_val: qs.Tensor,
    ovf_bloom: qs.Tensor,
    ht_stat: qs.Tensor,
    y: qs.Tensor,
};

fn dispatchFinF32MutantPso(ctx: *qs.Context, pso: qs.Pipeline, u: FinF32MutantCtx) !void {
    const facts: qs.op_contract.Facts(det5.Det5FinF32Arg) = .init(.{
        .y_acc = u.y_acc.facts(),
        .ht_key = u.ht_key.facts(),
        .ht_val = u.ht_val.facts(),
        .ovf_bloom = u.ovf_bloom.facts(),
        .ht_stat = u.ht_stat.facts(),
        .y = u.y.facts(),
    });
    const v = try qs.op_contract.validate(&det5.DET5_FIN_F32_CONTRACT, .metal, &facts, {});
    const p: nax_int8.graphs.MoeRotRouterGateParams = .{ .m_rows = u.m_rows };
    var cb = try ctx.beginCommandBuffer(false);
    var enc = try cb.beginCompute();
    try enc.bindPipeline(v.ticket(), pso);
    const root = nax_int8.graphs.graph_nax_int8_moe_det_i32_fin_det5_k2048_v8_f32.single;
    try enc.setTensorReadOnly(u.y_acc, comptime nax_int8.dispatch.bufSlot(root, "y_acc"));
    try enc.setTensorReadOnly(u.ht_key, comptime nax_int8.dispatch.bufSlot(root, "ht_key"));
    try enc.setTensorReadOnly(u.ht_val, comptime nax_int8.dispatch.bufSlot(root, "ht_val"));
    try enc.setTensorReadOnly(u.ovf_bloom, comptime nax_int8.dispatch.bufSlot(root, "ovf_bloom"));
    try enc.setTensorReadOnly(u.ht_stat, comptime nax_int8.dispatch.bufSlot(root, "ht_stat"));
    try enc.setTensor(u.y, comptime nax_int8.dispatch.bufSlot(root, "y"));
    try enc.setValue(nax_int8.graphs.MoeRotRouterGateParams, &p, comptime nax_int8.dispatch.paramsSlot(root));
    try enc.launchThreadgroups(v.ticket(), .{ 1, u.m_rows, 1 }, .{ 256, 1, 1 });
    enc.end();
    _ = try cb.commitAndWait();
}

fn runAllDet5GpuMutants(
    allocator: std.mem.Allocator,
    ctx: *qs.Context,
    arena: *qs.Arena,
    row_bt: table.DispatchRow,
    row_sh: table.DispatchRow,
    row_f32: table.DispatchRow,
) !void {
    const m_mut: u32 = 8;
    const mk: usize = @as(usize, m_mut) * DET5_K_OUT;

    const ovf_idx = try arena.allocTensor(&.{@intCast(DET5_MAX_OVF)}, .uint32);
    const ovf_val = try arena.allocTensor(&.{@intCast(DET5_MAX_OVF)}, .int32);
    const ovf_cnt = try arena.allocTensor(&.{1}, .uint32);

    const ht_key_v1 = try allocGuardedTensor(arena, &.{@intCast(DET5_HT_SIZE)}, .uint32, false);
    const ht_val_v1 = try allocGuardedTensor(arena, &.{@intCast(DET5_HT_SIZE)}, .int32, false);
    const bloom_v1 = try allocGuardedTensor(arena, &.{@intCast(DET5_BLOOM_WORDS)}, .uint32, false);
    const stat_v1 = try allocGuardedTensor(arena, &.{1}, .uint32, false);

    const ht_key_v2 = try allocGuardedTensor(arena, &.{@intCast(DET5_HT_SIZE)}, .uint32, true);
    const ht_val_v2 = try allocGuardedTensor(arena, &.{@intCast(DET5_HT_SIZE)}, .int32, true);
    const bloom_v2 = try allocGuardedTensor(arena, &.{@intCast(DET5_BLOOM_WORDS)}, .uint32, true);
    const stat_v2 = try allocGuardedTensor(arena, &.{1}, .uint32, true);

    const cnt = try fillCollisionFreeOvfLog(allocator, ovf_idx.hostSlice(u32).?, ovf_val.hostSlice(i32).?, mk, 128, 0xD5001, null);
    ovf_cnt.hostSlice(u32).?[0] = cnt;

    var cpu_or = try runCpuBuildTableOracle(allocator, ovf_idx.hostSlice(u32).?, ovf_val.hostSlice(i32).?, cnt);
    defer cpu_or.deinit(allocator);

    try ht_key_v1.resetZeroPrefixWith(.primary);
    try ht_val_v1.resetZeroPrefixWith(.primary);
    try bloom_v1.resetZeroPrefixWith(.primary);
    try stat_v1.resetZeroPrefixWith(.primary);

    var v1_bt = try compileV1BuildTable(allocator, ctx, row_bt, ovf_idx, ovf_val, ovf_cnt, ht_key_v1.view, ht_val_v1.view, bloom_v1.view, stat_v1.view);
    defer v1_bt.deinit(allocator);
    try dispatchBuildTableV1(ctx, &v1_bt, ovf_idx, ovf_val, ovf_cnt, ht_key_v1.view, ht_val_v1.view, bloom_v1.view, stat_v1.view);

    // 1. L154 build_table mutant suite (4 mutants killing all 4 outputs independently).
    const bt_outs = [_]harness.OutputPair{
        .{ .name = "ht_key", .v1 = ht_key_v1, .v2 = ht_key_v2, .written_mask = cpu_or.occupied_mask, .zero_init_prefix = true },
        .{ .name = "ht_val", .v1 = ht_val_v1, .v2 = ht_val_v2, .written_mask = cpu_or.occupied_mask, .zero_init_prefix = true },
        .{ .name = "ovf_bloom", .v1 = bloom_v1, .v2 = bloom_v2, .written_mask = cpu_or.bloom_mask, .zero_init_prefix = true },
        .{ .name = "ht_stat", .v1 = stat_v1, .v2 = stat_v2, .zero_init_prefix = true },
    };
    const bt_cases = [_]harness.MutantExpectation{
        .{
            .patch = .{
                .name = "L154_hash_mul",
                .site_class = .indexing,
                .needle = "uint slot = (key * HASH_MUL) & HT_MASK;",
                .replacement = "uint slot = (key * (HASH_MUL ^ 2u)) & HT_MASK;",
            },
            .killed_outputs = &.{ .{ .output_idx = 0, .min_kills = 16 }, .{ .output_idx = 1, .min_kills = 16 } },
            .min_total_kills = 32,
            .unchanged_outputs = &.{ 2, 3 },
        },
        .{
            .patch = .{
                .name = "L154_ht_val_add",
                .site_class = .reduction,
                .needle = "metal::atomic_fetch_add_explicit(&ht_val[slot], hi, metal::memory_order_relaxed);",
                .replacement = "metal::atomic_fetch_add_explicit(&ht_val[slot], hi + 1, metal::memory_order_relaxed);",
            },
            .killed_outputs = &.{.{ .output_idx = 1, .min_kills = 16 }},
            .min_total_kills = 16,
            .unchanged_outputs = &.{ 0, 2, 3 },
        },
        .{
            .patch = .{
                .name = "L154_bloom_shift",
                .site_class = .stride,
                .needle = "const uint bbit = (idx >> 2u) & BLOOM_MASK;",
                .replacement = "const uint bbit = (idx >> 3u) & BLOOM_MASK;",
            },
            .killed_outputs = &.{.{ .output_idx = 2, .min_kills = 8 }},
            .min_total_kills = 8,
            .unchanged_outputs = &.{ 0, 1, 3 },
        },
        .{
            .patch = .{
                .name = "L154_stat_bit",
                .site_class = .bounds,
                .needle = "if (tid == 0u) metal::atomic_fetch_or_explicit(&ht_stat[0], 1u, metal::memory_order_relaxed);",
                .replacement = "if (tid == 0u) metal::atomic_fetch_or_explicit(&ht_stat[0], 3u, metal::memory_order_relaxed);",
            },
            .killed_outputs = &.{.{ .output_idx = 3, .min_kills = 1 }},
            .min_total_kills = 1,
            .unchanged_outputs = &.{ 0, 1, 2 },
        },
    };
    try harness.runGpuMutantSuite(
        BuildMutantCtx,
        allocator,
        ctx,
        "L154_build_table",
        fusion_gen.nax_int8_moe_det5_build_table_metal_fn,
        fusion_gen.nax_int8_moe_det5_build_table_metal_msl,
        fusion_gen.nax_int8_moe_det5_build_table_metal_math_mode,
        &bt_outs,
        &bt_cases,
        .{
            .ovf_idx = ovf_idx,
            .ovf_val = ovf_val,
            .ovf_cnt = ovf_cnt,
            .ht_key = ht_key_v2.view,
            .ht_val = ht_val_v2.view,
            .ovf_bloom = bloom_v2.view,
            .ht_stat = stat_v2.view,
        },
        dispatchBuildMutantPso,
    );

    // 2. L158 finalize shared bf16 mutant suite (5 core-math mutants).
    const y_acc = try arena.allocTensor(&.{ @intCast(m_mut), @intCast(DET5_K_OUT) }, .int32);
    const shared = try arena.allocTensor(&.{ @intCast(m_mut), @intCast(DET5_K_OUT) }, .bfloat16);
    const gate = try arena.allocTensor(&.{@intCast(m_mut)}, .bfloat16);
    fillYAccAndShared(y_acc.hostSlice(i32).?, shared.hostSlice(u16).?, gate.hostSlice(u16).?, m_mut, 0xD5002);

    const y_sh_v1 = try allocGuardedTensor(arena, &.{ @intCast(m_mut), @intCast(DET5_K_OUT) }, .bfloat16, false);
    const y_sh_v2 = try allocGuardedTensor(arena, &.{ @intCast(m_mut), @intCast(DET5_K_OUT) }, .bfloat16, true);
    var v1_sh = try compileV1Fin(allocator, ctx, row_sh, y_acc, ht_key_v1.view, ht_val_v1.view, bloom_v1.view, stat_v1.view, shared, gate, y_sh_v1.view, true);
    defer v1_sh.deinit(allocator);
    try dispatchFinV1(ctx, &v1_sh, true, m_mut, y_acc, ht_key_v1.view, ht_val_v1.view, bloom_v1.view, stat_v1.view, shared, gate, y_sh_v1.view);

    const sh_outs = [_]harness.OutputPair{.{ .name = "y_bf16", .v1 = y_sh_v1, .v2 = y_sh_v2 }};
    const sh_cases = [_]harness.MutantExpectation{
        .{
            .patch = .{
                .name = "L158_inv_q22",
                .site_class = .sign_or_scale,
                .needle = "float4 f0 = float4(a0) * INV_Q22;",
                .replacement = "float4 f0 = float4(a0) * (INV_Q22 * 2.0f);",
            },
            .killed_outputs = &.{.{ .output_idx = 0, .min_kills = 1024 }},
            .min_total_kills = 1024,
        },
        .{
            .patch = .{
                .name = "L158_ovf_f0_scale",
                .site_class = .quantization,
                .needle = "f0[j] = metal::fma(float(b.qs__op_ht_val[slot]), 32.0f, f0[j]);",
                .replacement = "f0[j] = metal::fma(float(b.qs__op_ht_val[slot]), 64.0f, f0[j]);",
            },
            .killed_outputs = &.{.{ .output_idx = 0, .min_kills = 16 }},
            .min_total_kills = 16,
        },
        .{
            .patch = .{
                .name = "L158_ovf_f1_scale",
                .site_class = .indexing,
                .needle = "f1[j] = metal::fma(float(b.qs__op_ht_val[slot]), 32.0f, f1[j]);",
                .replacement = "f1[j] = metal::fma(float(b.qs__op_ht_val[slot]), 64.0f, f1[j]);",
            },
            .killed_outputs = &.{.{ .output_idx = 0, .min_kills = 16 }},
            .min_total_kills = 16,
        },
        .{
            .patch = .{
                .name = "L158_gate_sigmoid_sign",
                .site_class = .reduction,
                .needle = "1.0f / (1.0f + metal::exp(-qs_bf16_to_f32(b.qs__op_gate[row])))",
                .replacement = "1.0f / (1.0f + metal::exp(qs_bf16_to_f32(b.qs__op_gate[row])))",
            },
            .killed_outputs = &.{.{ .output_idx = 0, .min_kills = 1024 }},
            .min_total_kills = 1024,
        },
        .{
            .patch = .{
                .name = "L158_bloom_b0_shift",
                .site_class = .bounds,
                .needle = "const uint b0 = (uint(off) >> 2u) & DET5_BLOOM_MASK;",
                .replacement = "const uint b0 = (uint(off) >> 3u) & DET5_BLOOM_MASK;",
            },
            .killed_outputs = &.{.{ .output_idx = 0, .min_kills = 8 }},
            .min_total_kills = 8,
        },
    };
    try harness.runGpuMutantSuite(
        FinSharedMutantCtx,
        allocator,
        ctx,
        "L158_fin_shared_bf16",
        fusion_gen.nax_int8_moe_det_i32_fin_det5_shared_k2048_v8_bf16_metal_fn,
        fusion_gen.nax_int8_moe_det_i32_fin_det5_shared_k2048_v8_bf16_metal_msl,
        fusion_gen.nax_int8_moe_det_i32_fin_det5_shared_k2048_v8_bf16_metal_math_mode,
        &sh_outs,
        &sh_cases,
        .{
            .m_rows = m_mut,
            .y_acc = y_acc,
            .ht_key = ht_key_v1.view,
            .ht_val = ht_val_v1.view,
            .ovf_bloom = bloom_v1.view,
            .ht_stat = stat_v1.view,
            .shared = shared,
            .gate = gate,
            .y = y_sh_v2.view,
        },
        dispatchFinSharedMutantPso,
    );

    // 3. L316 finalize f32 mutant suite (4 core-math mutants).
    const y_f32_v1 = try allocGuardedTensor(arena, &.{ @intCast(m_mut), @intCast(DET5_K_OUT) }, .float32, false);
    const y_f32_v2 = try allocGuardedTensor(arena, &.{ @intCast(m_mut), @intCast(DET5_K_OUT) }, .float32, true);
    var v1_f32 = try compileV1Fin(allocator, ctx, row_f32, y_acc, ht_key_v1.view, ht_val_v1.view, bloom_v1.view, stat_v1.view, null, null, y_f32_v1.view, true);
    defer v1_f32.deinit(allocator);
    try dispatchFinV1(ctx, &v1_f32, false, m_mut, y_acc, ht_key_v1.view, ht_val_v1.view, bloom_v1.view, stat_v1.view, null, null, y_f32_v1.view);

    const f32_outs = [_]harness.OutputPair{.{ .name = "y_f32", .v1 = y_f32_v1, .v2 = y_f32_v2 }};
    const f32_cases = [_]harness.MutantExpectation{
        .{
            .patch = .{
                .name = "L316_inv_q22",
                .site_class = .sign_or_scale,
                .needle = "float4 f0 = float4(a0) * INV_Q22;",
                .replacement = "float4 f0 = float4(a0) * (INV_Q22 * 2.0f);",
            },
            .killed_outputs = &.{.{ .output_idx = 0, .min_kills = 1024 }},
            .min_total_kills = 1024,
        },
        .{
            .patch = .{
                .name = "L316_ovf_f0_scale",
                .site_class = .quantization,
                .needle = "f0[j] = metal::fma(float(b.qs__op_ht_val[slot]), 32.0f, f0[j]);",
                .replacement = "f0[j] = metal::fma(float(b.qs__op_ht_val[slot]), 64.0f, f0[j]);",
            },
            .killed_outputs = &.{.{ .output_idx = 0, .min_kills = 16 }},
            .min_total_kills = 16,
        },
        .{
            .patch = .{
                .name = "L316_ovf_f1_scale",
                .site_class = .indexing,
                .needle = "f1[j] = metal::fma(float(b.qs__op_ht_val[slot]), 32.0f, f1[j]);",
                .replacement = "f1[j] = metal::fma(float(b.qs__op_ht_val[slot]), 64.0f, f1[j]);",
            },
            .killed_outputs = &.{.{ .output_idx = 0, .min_kills = 16 }},
            .min_total_kills = 16,
        },
        .{
            .patch = .{
                .name = "L316_bloom_b1_shift",
                .site_class = .stride,
                .needle = "const uint b1 = (uint(off + 4u) >> 2u) & DET5_BLOOM_MASK;",
                .replacement = "const uint b1 = (uint(off + 4u) >> 3u) & DET5_BLOOM_MASK;",
            },
            .killed_outputs = &.{.{ .output_idx = 0, .min_kills = 8 }},
            .min_total_kills = 8,
        },
    };
    try harness.runGpuMutantSuite(
        FinF32MutantCtx,
        allocator,
        ctx,
        "L316_fin_f32",
        fusion_gen.nax_int8_moe_det_i32_fin_det5_k2048_v8_f32_metal_fn,
        fusion_gen.nax_int8_moe_det_i32_fin_det5_k2048_v8_f32_metal_msl,
        fusion_gen.nax_int8_moe_det_i32_fin_det5_k2048_v8_f32_metal_math_mode,
        &f32_outs,
        &f32_cases,
        .{
            .m_rows = m_mut,
            .y_acc = y_acc,
            .ht_key = ht_key_v1.view,
            .ht_val = ht_val_v1.view,
            .ovf_bloom = bloom_v1.view,
            .ht_stat = stat_v1.view,
            .y = y_f32_v2.view,
        },
        dispatchFinF32MutantPso,
    );

    std.debug.print("[DET5-MUTANTS] PASS 3/3 kernels (L154: 4/4 outputs killed, L158: 5/5 killed, L316: 4/4 killed) + dual-fill controls\n", .{});
}

// ============================================================================
// 7. Full Per-Row Verification + Synthetic Boundaries + Paired A/B/B/A Gate
// ============================================================================

pub fn runMoeDet5FinalizePerRowVerification(run_timing: bool) !void {
    const allocator = std.testing.allocator;
    var ctx = try qs.Context.init(allocator);
    defer ctx.deinit();
    var arena = try ctx.createArena(512 * 1024 * 1024);
    defer arena.deinit();

    var row_bt_opt: ?table.DispatchRow = null;
    var row_sh_opt: ?table.DispatchRow = null;
    var row_f32_opt: ?table.DispatchRow = null;
    for (table.ROWS) |row| {
        if (row.family == .moe_det5_build_table) {
            row_bt_opt = row;
        } else if (row.family == .moe_det_i32_fin_det5) {
            if (row.det5_fin.?.with_shared) row_sh_opt = row else row_f32_opt = row;
        }
    }
    const row_bt = row_bt_opt orelse return error.MissingDet5BuildTableRow;
    const row_sh = row_sh_opt orelse return error.MissingDet5FinSharedRow;
    const row_f32 = row_f32_opt orelse return error.MissingDet5FinF32Row;

    if (run_timing) try harness.initSpeedGate();
    var speed_done = false;
    defer if (run_timing and !speed_done) harness.unwindSpeedGate();

    var tracker: harness.BranchTracker(Det5Branch) = .{};
    var speed_gate: harness.SpeedGate = .{};
    var visited_timed_shapes: usize = 0;

    // ------------------------------------------------------------------------
    // A. L154 `hint8_moe_det5_build_table` — exactness, boundaries, collisions, & timing
    // ------------------------------------------------------------------------
    {
        try arena.reset();
        const ovf_idx = try arena.allocTensor(&.{@intCast(DET5_MAX_OVF)}, .uint32);
        const ovf_val = try arena.allocTensor(&.{@intCast(DET5_MAX_OVF)}, .int32);
        const ovf_cnt = try arena.allocTensor(&.{1}, .uint32);

        const hk_v1 = try allocGuardedTensor(&arena, &.{@intCast(DET5_HT_SIZE)}, .uint32, false);
        const hv_v1 = try allocGuardedTensor(&arena, &.{@intCast(DET5_HT_SIZE)}, .int32, false);
        const bl_v1 = try allocGuardedTensor(&arena, &.{@intCast(DET5_BLOOM_WORDS)}, .uint32, false);
        const st_v1 = try allocGuardedTensor(&arena, &.{1}, .uint32, false);

        const hk_v2 = try allocGuardedTensor(&arena, &.{@intCast(DET5_HT_SIZE)}, .uint32, true);
        const hv_v2 = try allocGuardedTensor(&arena, &.{@intCast(DET5_HT_SIZE)}, .int32, true);
        const bl_v2 = try allocGuardedTensor(&arena, &.{@intCast(DET5_BLOOM_WORDS)}, .uint32, true);
        const st_v2 = try allocGuardedTensor(&arena, &.{1}, .uint32, true);

        var v1_bt = try compileV1BuildTable(allocator, &ctx, row_bt, ovf_idx, ovf_val, ovf_cnt, hk_v1.view, hv_v1.view, bl_v1.view, st_v1.view);
        defer v1_bt.deinit(allocator);

        // A1. Collision-free cases (exact bit-for-bit table parity + unwritten-slot zero verification):
        //     cnt in {0, 1, 17, 1024, 262144, 262145}.
        const cf_cnts = [_]u32{ 0, 1, 17, 1024, det5.DET5_MAX_OVF, det5.DET5_MAX_OVF + 1 };
        for (cf_cnts, 0..) |c_in, ci| {
            if (c_in > det5.DET5_MAX_OVF) {
                _ = try fillCollisionFreeOvfLog(allocator, ovf_idx.hostSlice(u32).?, ovf_val.hostSlice(i32).?, 16384, 32, 0xA000 + ci, null);
                ovf_cnt.hostSlice(u32).?[0] = c_in;
                tracker.record(.build_cnt_over_max);
            } else {
                const filled = try fillCollisionFreeOvfLog(allocator, ovf_idx.hostSlice(u32).?, ovf_val.hostSlice(i32).?, 17724 * DET5_K_OUT, c_in, 0xA100 + ci, &tracker);
                ovf_cnt.hostSlice(u32).?[0] = filled;
            }
            var cpu_or = try runCpuBuildTableOracle(allocator, ovf_idx.hostSlice(u32).?, ovf_val.hostSlice(i32).?, ovf_cnt.hostSlice(u32).?[0]);
            defer cpu_or.deinit(allocator);

            try hk_v1.resetZeroPrefixWith(.primary);
            try hv_v1.resetZeroPrefixWith(.primary);
            try bl_v1.resetZeroPrefixWith(.primary);
            try st_v1.resetZeroPrefixWith(.primary);
            try hk_v2.resetZeroPrefixWith(.primary);
            try hv_v2.resetZeroPrefixWith(.primary);
            try bl_v2.resetZeroPrefixWith(.primary);
            try st_v2.resetZeroPrefixWith(.primary);

            try dispatchBuildTableV1(&ctx, &v1_bt, ovf_idx, ovf_val, ovf_cnt, hk_v1.view, hv_v1.view, bl_v1.view, st_v1.view);
            const r2 = try dispatchBuildTableV2(&ctx, ovf_idx, ovf_val, ovf_cnt, hk_v2.view, hv_v2.view, bl_v2.view, st_v2.view);
            try std.testing.expectEqualStrings(row_bt.v2_graph.?, r2.graph_name);
            try std.testing.expectEqual([3]u32{ 1024, 1, 1 }, r2.grid);
            try std.testing.expectEqual([3]u32{ 256, 1, 1 }, r2.tg);

            const outs = [_]harness.OutputPair{
                .{ .name = "ht_key", .v1 = hk_v1, .v2 = hk_v2, .written_mask = cpu_or.occupied_mask, .zero_init_prefix = true },
                .{ .name = "ht_val", .v1 = hv_v1, .v2 = hv_v2, .written_mask = cpu_or.occupied_mask, .zero_init_prefix = true },
                .{ .name = "ovf_bloom", .v1 = bl_v1, .v2 = bl_v2, .written_mask = cpu_or.bloom_mask, .zero_init_prefix = true },
                .{ .name = "ht_stat", .v1 = st_v1, .v2 = st_v2, .zero_init_prefix = true },
            };
            try harness.verifyAllOutputsExact(&outs, "L154_cf");
            try verifyBuildTableSemanticAndUnwritten(hk_v2, hv_v2, bl_v2, st_v2, &cpu_or, true, "L154_cf_v2");
        }

        // A2. Explicit 128-entry linear-probe collision chain (`ht_stat == 1`, probe depth 0..127)
        //     and 129-entry probe overflow (`ht_stat == 3`, bit 1 set -> finalize emits qNaN!).
        for ([_]u32{ 128, 129 }) |chain_len| {
            const cnt_c = fillHashCollisionChainLog(ovf_idx.hostSlice(u32).?, ovf_val.hostSlice(i32).?, 12, chain_len, chain_len == 128);
            ovf_cnt.hostSlice(u32).?[0] = cnt_c;
            var cpu_or = try runCpuBuildTableOracle(allocator, ovf_idx.hostSlice(u32).?, ovf_val.hostSlice(i32).?, cnt_c);
            defer cpu_or.deinit(allocator);
            if (chain_len == 128) {
                try std.testing.expectEqual(@as(u32, 1), cpu_or.ht_stat);
                tracker.record(.build_hash_linear_probe);
            } else {
                try std.testing.expectEqual(@as(u32, 3), cpu_or.ht_stat);
                tracker.record(.build_probe_overflow_129);
            }

            try hk_v1.resetZeroPrefixWith(.primary);
            try hv_v1.resetZeroPrefixWith(.primary);
            try bl_v1.resetZeroPrefixWith(.primary);
            try st_v1.resetZeroPrefixWith(.primary);
            try hk_v2.resetZeroPrefixWith(.primary);
            try hv_v2.resetZeroPrefixWith(.primary);
            try bl_v2.resetZeroPrefixWith(.primary);
            try st_v2.resetZeroPrefixWith(.primary);

            try dispatchBuildTableV1(&ctx, &v1_bt, ovf_idx, ovf_val, ovf_cnt, hk_v1.view, hv_v1.view, bl_v1.view, st_v1.view);
            _ = try dispatchBuildTableV2(&ctx, ovf_idx, ovf_val, ovf_cnt, hk_v2.view, hv_v2.view, bl_v2.view, st_v2.view);

            // Bloom & ht_stat are always bit-exact even under concurrent slot probing.
            const det_outs = [_]harness.OutputPair{
                .{ .name = "ovf_bloom", .v1 = bl_v1, .v2 = bl_v2, .zero_init_prefix = true },
                .{ .name = "ht_stat", .v1 = st_v1, .v2 = st_v2, .zero_init_prefix = true },
            };
            try harness.verifyAllOutputsExact(&det_outs, "L154_chain_det");
            try verifyBuildTableSemanticAndUnwritten(hk_v1, hv_v1, bl_v1, st_v1, &cpu_or, false, "L154_chain_v1");
            try verifyBuildTableSemanticAndUnwritten(hk_v2, hv_v2, bl_v2, st_v2, &cpu_or, false, "L154_chain_v2");

            // End-to-end check: feed v1's colliding table into v1 L158 and v2's colliding table
            // into v2 L158 -> outputs MUST be 100% bit-exact despite concurrent slot probe order!
            const m_e2e: u32 = 8;
            const y_acc = try arena.allocTensor(&.{ @intCast(m_e2e), @intCast(DET5_K_OUT) }, .int32);
            const sh = try arena.allocTensor(&.{ @intCast(m_e2e), @intCast(DET5_K_OUT) }, .bfloat16);
            const gt = try arena.allocTensor(&.{@intCast(m_e2e)}, .bfloat16);
            fillYAccAndShared(y_acc.hostSlice(i32).?, sh.hostSlice(u16).?, gt.hostSlice(u16).?, m_e2e, 0xE2E0 + chain_len);
            const y1 = try allocGuardedTensor(&arena, &.{ @intCast(m_e2e), @intCast(DET5_K_OUT) }, .bfloat16, false);
            const y2 = try allocGuardedTensor(&arena, &.{ @intCast(m_e2e), @intCast(DET5_K_OUT) }, .bfloat16, true);
            var v1_sh_e2e = try compileV1Fin(allocator, &ctx, row_sh, y_acc, hk_v1.view, hv_v1.view, bl_v1.view, st_v1.view, sh, gt, y1.view, true);
            defer v1_sh_e2e.deinit(allocator);
            try dispatchFinV1(&ctx, &v1_sh_e2e, true, m_e2e, y_acc, hk_v1.view, hv_v1.view, bl_v1.view, st_v1.view, sh, gt, y1.view);
            _ = try dispatchFinV2(&ctx, true, y_acc, hk_v2.view, hv_v2.view, bl_v2.view, st_v2.view, sh, gt, y2.view);
            const e2e_outs = [_]harness.OutputPair{.{ .name = "y_e2e_bf16", .v1 = y1, .v2 = y2 }};
            try harness.verifyAllOutputsExact(&e2e_outs, "L154_to_L158_e2e");
            try verifyFinalizeF64Oracle(
                y_acc.hostSlice(i32).?,
                hk_v2.view.hostSlice(u32).?,
                hv_v2.view.hostSlice(i32).?,
                bl_v2.view.hostSlice(u32).?,
                st_v2.view.hostSlice(u32).?[0],
                sh.hostSlice(u16).?,
                gt.hostSlice(u16).?,
                y2.view.hostSlice(u16).?,
                null,
                m_e2e,
                &tracker,
                if (chain_len == 128) "L154_128_e2e" else "L154_129_nan_e2e",
            );
        }

        // A3. Standard per-row speed gate for L154 (realistic sparse overflow count = 2048).
        if (run_timing) {
            const cnt_t = try fillCollisionFreeOvfLog(allocator, ovf_idx.hostSlice(u32).?, ovf_val.hostSlice(i32).?, 1279 * DET5_K_OUT, 2048, 0xBEEF154, null);
            ovf_cnt.hostSlice(u32).?[0] = cnt_t;
            var label_buf: [128]u8 = undefined;
            const label = std.fmt.bufPrint(&label_buf, "L{d} {s}", .{ row_bt.record_line, row_bt.v2_graph.? }) catch row_bt.v2_graph.?;
            const BtTimingCtx = struct {
                ctx: *qs.Context,
                v1: *const V1Compiled,
                ovf_idx: qs.Tensor,
                ovf_val: qs.Tensor,
                ovf_cnt: qs.Tensor,
                hk: GuardedTensor,
                hv: GuardedTensor,
                bl: GuardedTensor,
                st: GuardedTensor,

                fn resetZero(self: *const @This()) !void {
                    try self.hk.resetZeroPrefixWith(.primary);
                    try self.hv.resetZeroPrefixWith(.primary);
                    try self.bl.resetZeroPrefixWith(.primary);
                    try self.st.resetZeroPrefixWith(.primary);
                }

                fn runOld(self: *const @This(), batch: usize) anyerror!void {
                    for (0..batch) |_| {
                        try self.resetZero();
                        var cb = try self.ctx.beginCommandBuffer(true);
                        var enc = try cb.beginCompute();
                        try encodeBuildTableV1(self.ctx, &enc, self.v1, self.ovf_idx, self.ovf_val, self.ovf_cnt, self.hk.view, self.hv.view, self.bl.view, self.st.view);
                        enc.end();
                        _ = try cb.commitAndWait();
                    }
                }

                fn runNew(self: *const @This(), batch: usize) anyerror!void {
                    for (0..batch) |_| {
                        try self.resetZero();
                        var cb = try self.ctx.beginCommandBuffer(true);
                        var enc = try cb.beginCompute();
                        _ = try det5.encodeMoeDet5BuildTable(self.ctx.dev, &self.ctx.pipelines, &enc, .{
                            .ovf_idx = self.ovf_idx,
                            .ovf_val = self.ovf_val,
                            .ovf_cnt = self.ovf_cnt,
                            .ht_key = self.hk.view,
                            .ht_val = self.hv.view,
                            .ovf_bloom = self.bl.view,
                            .ht_stat = self.st.view,
                        });
                        enc.end();
                        _ = try cb.commitAndWait();
                    }
                }
            };
            const bt_tctx: BtTimingCtx = .{
                .ctx = &ctx,
                .v1 = &v1_bt,
                .ovf_idx = ovf_idx,
                .ovf_val = ovf_val,
                .ovf_cnt = ovf_cnt,
                .hk = hk_v2,
                .hv = hv_v2,
                .bl = bl_v2,
                .st = st_v2,
            };
            const parity_bufs = [_]harness.ParityBuffer{
                harness.parityBuffer("ht_key", hk_v2.view),
                harness.parityBuffer("ht_val", hv_v2.view),
                harness.parityBuffer("ovf_bloom", bl_v2.view),
                harness.parityBuffer("ht_stat", st_v2.view),
            };
            _ = try harness.runStandardSubmitRow(
                allocator,
                &speed_gate,
                label,
                &bt_tctx,
                BtTimingCtx.runOld,
                BtTimingCtx.runNew,
                &parity_bufs,
                .{},
            );
        }
        visited_timed_shapes += 1;
    }

    // ------------------------------------------------------------------------
    // B. L158 (`hint8_moe_det_i32_fin_det5_shared`, BF16) & L316 (`hint8_moe_det_i32_fin_det5`, F32)
    // ------------------------------------------------------------------------
    const fin_rows = [_]table.DispatchRow{ row_sh, row_f32 };
    const synth_ms = [_]u32{ 1, 2, 7, 16, 31, 33, 256 };

    for (fin_rows) |row| {
        const sp = row.det5_fin.?;
        const out_dt: qs.DType = if (sp.with_shared) .bfloat16 else .float32;

        // B1. Synthetic v1-compared boundaries (covering ht_stat == 0, ht_stat == 1 with f0/f1/FP/miss, and ht_stat == 2 qNaN).
        for (synth_ms, 0..) |m_syn, si| {
            try arena.reset();
            const y_acc = try arena.allocTensor(&.{ @intCast(m_syn), @intCast(DET5_K_OUT) }, .int32);
            const hk = try arena.allocTensor(&.{@intCast(DET5_HT_SIZE)}, .uint32);
            const hv = try arena.allocTensor(&.{@intCast(DET5_HT_SIZE)}, .int32);
            const bl = try arena.allocTensor(&.{@intCast(DET5_BLOOM_WORDS)}, .uint32);
            const st = try arena.allocTensor(&.{1}, .uint32);
            const sh_opt: ?qs.Tensor = if (sp.with_shared) try arena.allocTensor(&.{ @intCast(m_syn), @intCast(DET5_K_OUT) }, .bfloat16) else null;
            const gt_opt: ?qs.Tensor = if (sp.with_shared) try arena.allocTensor(&.{@intCast(m_syn)}, .bfloat16) else null;
            const y_v1 = try allocGuardedTensor(&arena, &.{ @intCast(m_syn), @intCast(DET5_K_OUT) }, out_dt, false);
            const y_v2 = try allocGuardedTensor(&arena, &.{ @intCast(m_syn), @intCast(DET5_K_OUT) }, out_dt, true);

            fillYAccAndShared(
                y_acc.hostSlice(i32).?,
                if (sh_opt) |s| s.hostSlice(u16).? else null,
                if (gt_opt) |g| g.hostSlice(u16).? else null,
                m_syn,
                0xB000 + si * 17 + @as(u64, if (sp.with_shared) 0 else 500),
            );

            var v1_fin = try compileV1Fin(allocator, &ctx, row, y_acc, hk, hv, bl, st, sh_opt, gt_opt, y_v1.view, m_syn >= qmlx.custom_kernel.MAX_CONSTANT_ARRAY_SIZE or !sp.with_shared);
            defer v1_fin.deinit(allocator);

            // Cycle through stat modes: 0 (fast no-ovf), 1 (sparse hits + false positives + linear probe), 2 (qNaN overflow).
            const stat_modes: []const u32 = if (m_syn == 16) &.{ 0, 1, 2 } else &.{1};
            for (stat_modes) |sm| {
                const tmp_idx = try allocator.alloc(u32, DET5_MAX_OVF);
                defer allocator.free(tmp_idx);
                const tmp_val = try allocator.alloc(i32, DET5_MAX_OVF);
                defer allocator.free(tmp_val);
                const c_ovf: u32 = if (sm == 0) 0 else if (sm == 2) det5.DET5_MAX_OVF + 1 else try fillCollisionFreeOvfLog(allocator, tmp_idx, tmp_val, @as(usize, m_syn) * DET5_K_OUT, @min(@as(u32, 64), m_syn * 8), 0xC000 + si, null);
                var cpu_or = try runCpuBuildTableOracle(allocator, tmp_idx, tmp_val, c_ovf);
                defer cpu_or.deinit(allocator);
                @memcpy(hk.hostSlice(u32).?, cpu_or.ht_key);
                @memcpy(hv.hostSlice(i32).?, cpu_or.ht_val);
                @memcpy(bl.hostSlice(u32).?, cpu_or.ovf_bloom);
                st.hostSlice(u32).?[0] = cpu_or.ht_stat;

                try y_v1.resetSentinel();
                try y_v2.resetSentinel();
                try dispatchFinV1(&ctx, &v1_fin, sp.with_shared, m_syn, y_acc, hk, hv, bl, st, sh_opt, gt_opt, y_v1.view);
                const r2 = try dispatchFinV2(&ctx, sp.with_shared, y_acc, hk, hv, bl, st, sh_opt, gt_opt, y_v2.view);
                try std.testing.expectEqualStrings(row.v2_graph.?, r2.graph_name);
                try std.testing.expectEqual([3]u32{ 1, m_syn, 1 }, r2.grid);
                try std.testing.expectEqual([3]u32{ 256, 1, 1 }, r2.tg);

                const outs = [_]harness.OutputPair{.{ .name = "y", .v1 = y_v1, .v2 = y_v2 }};
                try harness.verifyAllOutputsExact(&outs, "fin_syn");
                try verifyFinalizeF64Oracle(
                    y_acc.hostSlice(i32).?,
                    hk.hostSlice(u32).?,
                    hv.hostSlice(i32).?,
                    bl.hostSlice(u32).?,
                    st.hostSlice(u32).?[0],
                    if (sh_opt) |s| s.hostSlice(u16).? else null,
                    if (gt_opt) |g| g.hostSlice(u16).? else null,
                    if (sp.with_shared) y_v2.view.hostSlice(u16).? else null,
                    if (!sp.with_shared) y_v2.view.hostSlice(f32).? else null,
                    m_syn,
                    &tracker,
                    if (sp.with_shared) "L158_syn" else "L316_syn",
                );
            }
        }

        // B2. All recorded served shapes (exactness + standalone standard per-row speed gate).
        for (row.shapes, 0..) |sh_rec, s_idx| {
            const m_rec: u32 = sh_rec.n_dim;
            try arena.reset();
            const y_acc = try arena.allocTensor(&.{ @intCast(m_rec), @intCast(DET5_K_OUT) }, .int32);
            const hk = try arena.allocTensor(&.{@intCast(DET5_HT_SIZE)}, .uint32);
            const hv = try arena.allocTensor(&.{@intCast(DET5_HT_SIZE)}, .int32);
            const bl = try arena.allocTensor(&.{@intCast(DET5_BLOOM_WORDS)}, .uint32);
            const st = try arena.allocTensor(&.{1}, .uint32);
            const sh_opt: ?qs.Tensor = if (sp.with_shared) try arena.allocTensor(&.{ @intCast(m_rec), @intCast(DET5_K_OUT) }, .bfloat16) else null;
            const gt_opt: ?qs.Tensor = if (sp.with_shared) try arena.allocTensor(&.{@intCast(m_rec)}, .bfloat16) else null;
            const y_v1 = try allocGuardedTensor(&arena, &.{ @intCast(m_rec), @intCast(DET5_K_OUT) }, out_dt, false);
            const y_v2 = try allocGuardedTensor(&arena, &.{ @intCast(m_rec), @intCast(DET5_K_OUT) }, out_dt, true);

            fillYAccAndShared(
                y_acc.hostSlice(i32).?,
                if (sh_opt) |s| s.hostSlice(u16).? else null,
                if (gt_opt) |g| g.hostSlice(u16).? else null,
                m_rec,
                0xD000 + s_idx * 31 + @as(u64, row.record_line),
            );
            const tmp_idx = try allocator.alloc(u32, DET5_MAX_OVF);
            defer allocator.free(tmp_idx);
            const tmp_val = try allocator.alloc(i32, DET5_MAX_OVF);
            defer allocator.free(tmp_val);
            const c_ovf = try fillCollisionFreeOvfLog(allocator, tmp_idx, tmp_val, @as(usize, m_rec) * DET5_K_OUT, @min(@as(u32, 1024), m_rec * 8), 0xE000 + s_idx, null);
            var cpu_or = try runCpuBuildTableOracle(allocator, tmp_idx, tmp_val, c_ovf);
            defer cpu_or.deinit(allocator);
            @memcpy(hk.hostSlice(u32).?, cpu_or.ht_key);
            @memcpy(hv.hostSlice(i32).?, cpu_or.ht_val);
            @memcpy(bl.hostSlice(u32).?, cpu_or.ovf_bloom);
            st.hostSlice(u32).?[0] = cpu_or.ht_stat;

            var v1_fin = try compileV1Fin(allocator, &ctx, row, y_acc, hk, hv, bl, st, sh_opt, gt_opt, y_v1.view, true);
            defer v1_fin.deinit(allocator);

            try dispatchFinV1(&ctx, &v1_fin, sp.with_shared, m_rec, y_acc, hk, hv, bl, st, sh_opt, gt_opt, y_v1.view);
            const r2 = try dispatchFinV2(&ctx, sp.with_shared, y_acc, hk, hv, bl, st, sh_opt, gt_opt, y_v2.view);
            try std.testing.expectEqualStrings(row.v2_graph.?, r2.graph_name);
            try std.testing.expectEqual([3]u32{ 1, m_rec, 1 }, r2.grid);
            try std.testing.expectEqual([3]u32{ 256, 1, 1 }, r2.tg);

            const outs = [_]harness.OutputPair{.{ .name = "y_rec", .v1 = y_v1, .v2 = y_v2 }};
            try harness.verifyAllOutputsExact(&outs, "fin_rec");

            if (run_timing) {
                var label_buf: [160]u8 = undefined;
                const label = std.fmt.bufPrint(&label_buf, "L{d} {s} M={d}", .{ row.record_line, row.v2_graph.?, m_rec }) catch row.v2_graph.?;
                const FinTimingCtx = struct {
                    ctx: *qs.Context,
                    v1: *const V1Compiled,
                    with_shared: bool,
                    m_rows: u32,
                    y_acc: qs.Tensor,
                    hk: qs.Tensor,
                    hv: qs.Tensor,
                    bl: qs.Tensor,
                    st: qs.Tensor,
                    sh_opt: ?qs.Tensor,
                    gt_opt: ?qs.Tensor,
                    y_out: qs.Tensor,

                    fn runOld(self: *const @This(), enc: *qs.Encoder) anyerror!void {
                        return encodeFinV1(self.ctx, enc, self.v1, self.with_shared, self.m_rows, self.y_acc, self.hk, self.hv, self.bl, self.st, self.sh_opt, self.gt_opt, self.y_out);
                    }

                    fn runNew(self: *const @This(), enc: *qs.Encoder) anyerror!void {
                        _ = try encodeFinV2(self.ctx, enc, self.with_shared, self.y_acc, self.hk, self.hv, self.bl, self.st, self.sh_opt, self.gt_opt, self.y_out);
                    }
                };
                const fin_tctx: FinTimingCtx = .{
                    .ctx = &ctx,
                    .v1 = &v1_fin,
                    .with_shared = sp.with_shared,
                    .m_rows = m_rec,
                    .y_acc = y_acc,
                    .hk = hk,
                    .hv = hv,
                    .bl = bl,
                    .st = st,
                    .sh_opt = sh_opt,
                    .gt_opt = gt_opt,
                    .y_out = y_v2.view,
                };
                const parity_bufs = [_]harness.ParityBuffer{harness.parityBuffer("y", y_v2.view)};
                _ = try harness.runStandardSpeedRow(
                    allocator,
                    &speed_gate,
                    &ctx,
                    label,
                    &fin_tctx,
                    FinTimingCtx.runOld,
                    FinTimingCtx.runNew,
                    &parity_bufs,
                    .{},
                );
            }
            visited_timed_shapes += 1;
        }
    }

    const EXPECTED_DET5_TIMED_ROWS: usize = comptime blk: {
        @setEvalBranchQuota(200_000);
        var n: usize = 0;
        for (table.ROWS) |row| {
            if (row.family == .moe_det5_build_table) n += 1;
            if (row.family == .moe_det_i32_fin_det5) n += row.shapes.len;
        }
        break :blk n;
    };
    try harness.expectVisitedShapes(EXPECTED_DET5_TIMED_ROWS, visited_timed_shapes);

    // Verify all 14 audited branches were genuinely reached.
    try tracker.assertAllReached("moe_det5_finalize_all_branches");
    std.debug.print("[DET5-BRANCHES] PASS 14/14 audited branches reached\n", .{});

    // Run core-math GPU mutant suites across all 3 kernels.
    try arena.reset();
    try runAllDet5GpuMutants(allocator, &ctx, &arena, row_bt, row_sh, row_f32);

    if (run_timing) {
        try speed_gate.finish(EXPECTED_DET5_TIMED_ROWS, "PR9-DET5-FINALIZE");
        try harness.doneSpeedGate();
        speed_done = true;
    } else {
        std.debug.print("[DET5-PARITY] PASS 3/3 served rows, 5/5 recorded shapes + synthetic boundaries + 14/14 branches + 13/13 GPU mutants (0-ULP)\n", .{});
    }
}
