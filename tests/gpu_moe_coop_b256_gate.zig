// SPDX-License-Identifier: Apache-2.0
//! Served-Dispatch Per-Row Verification & 1-Process A/B/B/A Gate for Prefill Coop B256 HINT8 MoE
//! Stage-1 (`L157` single-W, `L315` split-W) and Stage-2 DET5 (`L187` BM=32, `L213` BM=64):
//!   - `L157` `hint8_moe_coop_stage1_split_sw_direct_b256`        -> `nax_int8_moe_coop_stage1_direct_b256_bf16`
//!   - `L315` `hint8_moe_coop_stage1_split_sw_direct_b256_splitw` -> `nax_int8_moe_coop_stage1_direct_b256_splitw_bf16`
//!   - `L187` `hint8_moe_coop_stage2_det_i32_det5_rc_b256` (BM32) -> `nax_int8_moe_coop_stage2_det5_rc_b256_bm32`
//!   - `L213` `hint8_moe_coop_stage2_det_i32_det5_rc_b256` (BM64) -> `nax_int8_moe_coop_stage2_det5_rc_b256_bm64`

const std = @import("std");
const qs = @import("quicksilver");
const nax_int8 = @import("turbonax_nax_int8");
const fusion_gen = @import("turbonax_fusion_generated");
const table = @import("generated_served_dispatch_table.zig");
const harness = @import("gpu_gate_harness.zig");

const coop = nax_int8.moe_coop_b256;
const GuardedTensor = harness.GuardedTensor;
const allocGuardedTensor = harness.allocGuardedTensor;
const f32ToBf16Bits = harness.f32ToBf16Bits;
const splitmix64 = harness.splitmix64;
const medianUs = harness.medianUs;

const ABBA_WARMUP = harness.ABBA_WARMUP;
const ABBA_ROUNDS = harness.ABBA_ROUNDS;
const ABBA_ITERS_PER_ROUND = harness.ABBA_ITERS_PER_ROUND;
const ABBA_CALLS_PER_ARM = harness.ABBA_CALLS_PER_ARM;

const v1_hint8_moe_fused_src = @embedFile("v1_hint8_moe_fused_metal");
const v1_mpp_src = @embedFile("v1_mpp_metal");

const K_DIM: usize = coop.K_DIM; // 2048
const INTER_DIM: usize = coop.INTER_DIM; // 512
const TOPK: usize = coop.TOPK; // 8
const S1_KG: usize = coop.S1_KG; // 8
const S1_BM: u32 = coop.S1_BM; // 64
const S2_KG: usize = coop.S2_KG; // 2
const S2_MAX_OVF: usize = coop.S2_MAX_OVF; // 262144

fn toQsMathMode(m: table.MathMode) qs.MathMode {
    return switch (m) {
        .mlx_safe => .mlx_safe,
        .fast => .fast,
        .precise => .precise,
    };
}

fn makeFakeFacts(shape: []const usize, dtype: qs.op_contract.DType, buf_id: usize, byte_offset: usize) qs.op_contract.ArgFacts {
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

/// Host contract verification driven directly by single-owner Domains (`STAGE1_DOMAIN`,
/// `STAGE1_SPLITW_DOMAIN`, `STAGE2_BM32_DOMAIN`, `STAGE2_BM64_DOMAIN`) and `table.ROWS`.
pub fn runCoopB256HostContractTests() !void {
    const op_contract = qs.op_contract;
    var found: usize = 0;

    for (table.ROWS) |row| {
        if (row.family != .moe_coop_b256) continue;
        const cb = row.coop_b256 orelse return error.MissingCoopB256Spec;
        try std.testing.expect(row.v2_graph != null);
        found += 1;

        for (row.shapes) |sh| {
            const m: usize = sh.n_dim;
            const mt: usize = sh.k_dim;
            const e: usize = if (m == 8) 2 else 256;
            const tp: usize = m * TOPK;
            switch (cb.kind) {
                .stage1 => {
                    const f = op_contract.Facts(coop.CoopStage1Arg).init(.{
                        .xq = makeFakeFacts(&.{ m, K_DIM }, .int8, 1, 0),
                        .w_gu = makeFakeFacts(&.{ e, 2 * INTER_DIM, K_DIM }, .int8, 2, 0),
                        .xs = makeFakeFacts(&.{ S1_KG, m }, .float32, 3, 0),
                        .ws_gu = makeFakeFacts(&.{ e, 2 * INTER_DIM, S1_KG }, .float32, 4, 0),
                        .tiles = makeFakeFacts(&.{ mt, 4 }, .uint32, 5, 0),
                        .tcount = makeFakeFacts(&.{1}, .uint32, 6, 0),
                        .rmap = makeFakeFacts(&.{tp}, .uint32, 7, 0),
                        .act_sw = makeFakeFacts(&.{ tp, INTER_DIM }, .bfloat16, 8, 0),
                    });
                    _ = try op_contract.validate(&coop.COOP_STAGE1_CONTRACT, .metal, &f, {});
                },
                .stage1_splitw => {
                    const eh: usize = cb.e_half;
                    const f = op_contract.Facts(coop.CoopStage1SplitWArg).init(.{
                        .xq = makeFakeFacts(&.{ m, K_DIM }, .int8, 1, 0),
                        .w_lo = makeFakeFacts(&.{ eh, 2 * INTER_DIM, K_DIM }, .int8, 2, 0),
                        .w_hi = makeFakeFacts(&.{ e - eh, 2 * INTER_DIM, K_DIM }, .int8, 3, 0),
                        .xs = makeFakeFacts(&.{ S1_KG, m }, .float32, 4, 0),
                        .ws_gu = makeFakeFacts(&.{ e, 2 * INTER_DIM, S1_KG }, .float32, 5, 0),
                        .tiles = makeFakeFacts(&.{ mt, 4 }, .uint32, 6, 0),
                        .tcount = makeFakeFacts(&.{1}, .uint32, 7, 0),
                        .rmap = makeFakeFacts(&.{tp}, .uint32, 8, 0),
                        .act_sw = makeFakeFacts(&.{ tp, INTER_DIM }, .bfloat16, 9, 0),
                    });
                    _ = try op_contract.validate(&coop.COOP_STAGE1_SPLITW_CONTRACT, .metal, &f, {});
                },
                .stage2_bm32, .stage2_bm64 => {
                    const variant: coop.Stage2BmVariant = if (cb.kind == .stage2_bm32) .bm32 else .bm64;
                    const f = op_contract.Facts(coop.CoopStage2Det5Arg).init(.{
                        .act_q = makeFakeFacts(&.{ tp, INTER_DIM }, .int8, 1, 0),
                        .w_dn = makeFakeFacts(&.{ e, K_DIM, INTER_DIM }, .int8, 2, 0),
                        .act_s = makeFakeFacts(&.{ S2_KG, tp }, .float32, 3, 0),
                        .ws_dn = makeFakeFacts(&.{ e, K_DIM, S2_KG }, .float32, 4, 0),
                        .tiles = makeFakeFacts(&.{ mt, 4 }, .uint32, 5, 0),
                        .tcount = makeFakeFacts(&.{1}, .uint32, 6, 0),
                        .order = makeFakeFacts(&.{tp}, .uint32, 7, 0),
                        .scores = makeFakeFacts(&.{tp}, .bfloat16, 8, 0),
                        .y = makeFakeFacts(&.{ m, K_DIM }, .int32, 9, 0),
                        .ovf_idx = makeFakeFacts(&.{S2_MAX_OVF}, .uint32, 10, 0),
                        .ovf_val = makeFakeFacts(&.{S2_MAX_OVF}, .int32, 11, 0),
                        .ovf_cnt = makeFakeFacts(&.{1}, .uint32, 12, 0),
                    });
                    _ = try op_contract.validate(&coop.COOP_STAGE2_DET5_CONTRACT, .metal, &f, variant);
                },
            }
        }
    }
    try std.testing.expectEqual(@as(usize, 4), found);
}

// ── Deterministic Routing & Input Generators ────────────────────────────────

fn fillI8(dst: []i8, seed: u64) void {
    var s = seed;
    for (dst) |*v| {
        s = splitmix64(s +% 0x9E3779B97F4A7C15);
        const r: i32 = @intCast(s & 0xFF);
        v.* = @intCast(r - 128);
    }
}

fn fillScales(dst: []f32, seed: u64, scale_mag: f32) void {
    var s = seed;
    for (dst) |*v| {
        s = splitmix64(s +% 0x517CC1B727220A95);
        const u: f32 = @as(f32, @floatFromInt(s & 0xFFFF)) / 65535.0;
        v.* = (u * 2.0 - 1.0) * scale_mag;
    }
}

/// Builds a valid counting-sort tile partition (`tiles`, `tcount`, `rmap`, `order`) for `(m, e, max_tiles)`
/// using `BM_IN = 64`. Produces full 64-row tiles, partial 33..63 tiles (both BM=32 sub-tiles active),
/// and partial 1..31 tiles (second BM=32 sub-tile empty) whenever `total_pairs` permits.
fn fillCoopRouting(
    allocator: std.mem.Allocator,
    m_rows: u32,
    e_cnt: u32,
    max_tiles: u32,
    tiles_dst: []u32,
    tcount_dst: []u32,
    rmap_dst: []u32,
    order_dst: []u32,
    seed: u64,
) !u32 {
    const total_pairs: usize = @as(usize, m_rows) * TOPK;
    const counts = try allocator.alloc(u32, e_cnt);
    defer allocator.free(counts);
    @memset(counts, 0);

    const pair_exp = try allocator.alloc(u32, total_pairs);
    defer allocator.free(pair_exp);

    for (0..total_pairs) |p| {
        const h = splitmix64(seed ^ (@as(u64, p) * 0xBF58476D1CE4E5B9));
        // Skewed mix: ~50% hot experts (0..min(E,16)-1) so full BM=64 tiles appear even at small M,
        // ~50% uniform across all E experts so partial tiles and all experts (incl. W_LO & W_HI) fire.
        const ex: u32 = if (e_cnt == 2) blk: {
            // For E=2, put 75% on expert 0 and 25% on expert 1 (at M=8 -> 48 & 16, at M=12 -> 72 & 24 -> full+partial!)
            break :blk if ((p % 4) == 3) 1 else 0;
        } else if ((h & 1) == 0)
            @intCast((h >> 8) % @min(e_cnt, 16))
        else
            @intCast((h >> 8) % e_cnt);
        pair_exp[p] = ex;
        counts[ex] += 1;
    }

    const offs = try allocator.alloc(u32, e_cnt);
    defer allocator.free(offs);
    var cur: u32 = 0;
    for (0..e_cnt) |ex| {
        offs[ex] = cur;
        cur += counts[ex];
    }

    const write_pos = try allocator.dupe(u32, offs);
    defer allocator.free(write_pos);
    for (0..total_pairs) |p| {
        const ex = pair_exp[p];
        const pos = write_pos[ex];
        write_pos[ex] = pos + 1;
        order_dst[pos] = @intCast(p);
        rmap_dst[pos] = @intCast(p / TOPK);
    }

    @memset(tiles_dst, 0);
    var tc: u32 = 0;
    for (0..e_cnt) |ex| {
        const c = counts[ex];
        var rem = c;
        var row_s = offs[ex];
        while (rem > 0) {
            const tr: u32 = @min(S1_BM, rem);
            try std.testing.expect(tc < max_tiles);
            tiles_dst[@as(usize, tc) * 4 + 0] = row_s;
            tiles_dst[@as(usize, tc) * 4 + 1] = @intCast(ex);
            tiles_dst[@as(usize, tc) * 4 + 2] = tr;
            tiles_dst[@as(usize, tc) * 4 + 3] = 0;
            tc += 1;
            row_s += tr;
            rem -= tr;
        }
    }
    tcount_dst[0] = tc;
    return tc;
}

// ── Verbatim v1 Metal Compilation Helpers ───────────────────────────────────

const CompiledV1 = struct {
    gen: qs.custom_kernel.GeneratedKernel,
    pso: qs.Pipeline,

    fn deinit(self: *CompiledV1, allocator: std.mem.Allocator) void {
        self.gen.deinit(allocator);
    }
};

fn compileV1Stage1(
    allocator: std.mem.Allocator,
    ctx: *qs.Context,
    row: table.DispatchRow,
    split_w: bool,
    e_half: u32,
    xq: qs.Tensor,
    w_lo: qs.Tensor,
    w_hi_opt: ?qs.Tensor,
    xs: qs.Tensor,
    ws_gu: qs.Tensor,
    tiles: qs.Tensor,
    tcount: qs.Tensor,
    rmap: qs.Tensor,
    act_sw: qs.Tensor,
) !CompiledV1 {
    const cb = row.coop_b256.?;
    const hdr = try std.fmt.allocPrint(allocator, "{s}{s}", .{ cb.v1_defines, v1_mpp_src });
    defer allocator.free(hdr);

    const ins_single = [_]qs.Tensor{ xq, w_lo, xs, ws_gu, tiles, tcount, rmap };
    const ins_split = [_]qs.Tensor{ xq, w_lo, w_hi_opt orelse w_lo, xs, ws_gu, tiles, tcount, rmap };
    const names_single = [_][]const u8{ "XQ", "W_GU", "XS", "WS_GU", "TILES", "TCOUNT", "RMAP" };
    const names_split = [_][]const u8{ "XQ", "W_LO", "W_HI", "XS", "WS_GU", "TILES", "TCOUNT", "RMAP" };
    const outs = [_]qs.Tensor{act_sw};
    const out_names = [_][]const u8{"ACT_SW"};

    const tpls_single = [_]qs.custom_kernel.TemplateBinding{
        .{ .name = "OUT_T", .value = .{ .dtype = .bfloat16 } },
        .{ .name = "K", .value = .{ .int = @intCast(K_DIM) } },
        .{ .name = "INTER", .value = .{ .int = @intCast(INTER_DIM) } },
        .{ .name = "BM_T", .value = .{ .int = 64 } },
        .{ .name = "BN_T", .value = .{ .int = 64 } },
        .{ .name = "NSG_T", .value = .{ .int = 8 } },
        .{ .name = "TILE_X", .value = .{ .int = 1 } },
        .{ .name = "FAST_SILU", .value = .{ .int = 0 } },
        .{ .name = "PIPE_T", .value = .{ .int = 0 } },
        .{ .name = "M36_OPA", .value = .{ .int = 0 } },
        .{ .name = "M36_OVERLAP_T", .value = .{ .int = 0 } },
    };
    const tpls_split = [_]qs.custom_kernel.TemplateBinding{
        .{ .name = "OUT_T", .value = .{ .dtype = .bfloat16 } },
        .{ .name = "K", .value = .{ .int = @intCast(K_DIM) } },
        .{ .name = "INTER", .value = .{ .int = @intCast(INTER_DIM) } },
        .{ .name = "BM_T", .value = .{ .int = 64 } },
        .{ .name = "BN_T", .value = .{ .int = 64 } },
        .{ .name = "NSG_T", .value = .{ .int = 8 } },
        .{ .name = "TILE_X", .value = .{ .int = 1 } },
        .{ .name = "FAST_SILU", .value = .{ .int = 0 } },
        .{ .name = "PIPE_T", .value = .{ .int = 0 } },
        .{ .name = "M36_OPA", .value = .{ .int = 0 } },
        .{ .name = "M36_OVERLAP_T", .value = .{ .int = 0 } },
        .{ .name = "E_HALF", .value = .{ .int = @intCast(e_half) } },
    };

    var gen = try qs.custom_kernel.generateSource(
        allocator,
        .{
            .name = row.base_name,
            .input_names = if (split_w) &names_split else &names_single,
            .output_names = &out_names,
            .header = hdr,
            .source = v1_hint8_moe_fused_src,
            .atomic_outputs = false,
        },
        if (split_w) &ins_split else &ins_single,
        &outs,
        if (split_w) &tpls_split else &tpls_single,
    );
    errdefer gen.deinit(allocator);

    try std.testing.expectEqualStrings(row.pipeline, gen.fn_name_z);
    const pso = try ctx.pipelines.getOrCompile(ctx.dev, gen.source, gen.fn_name_z, toQsMathMode(row.math_mode));
    return .{ .gen = gen, .pso = pso };
}

fn compileV1Stage2(
    allocator: std.mem.Allocator,
    ctx: *qs.Context,
    row: table.DispatchRow,
    bm_t: i32,
    act_q: qs.Tensor,
    w_dn: qs.Tensor,
    act_s: qs.Tensor,
    ws_dn: qs.Tensor,
    tiles: qs.Tensor,
    tcount: qs.Tensor,
    order: qs.Tensor,
    scores: qs.Tensor,
    y: qs.Tensor,
    ovf_idx: qs.Tensor,
    ovf_val: qs.Tensor,
    ovf_cnt: qs.Tensor,
) !CompiledV1 {
    const cb = row.coop_b256.?;
    const hdr = try std.fmt.allocPrint(allocator, "{s}{s}", .{ cb.v1_defines, v1_mpp_src });
    defer allocator.free(hdr);

    const ins = [_]qs.Tensor{ act_q, w_dn, act_s, ws_dn, tiles, tcount, order, scores };
    const in_names = [_][]const u8{ "ACT_Q", "W_DN", "ACT_S", "WS_DN", "TILES", "TCOUNT", "ORDER", "SCORES" };
    const outs = [_]qs.Tensor{ y, ovf_idx, ovf_val, ovf_cnt };
    const out_names = [_][]const u8{ "Y", "OVF_IDX", "OVF_VAL", "OVF_CNT" };
    const tpls = [_]qs.custom_kernel.TemplateBinding{
        .{ .name = "K_IN", .value = .{ .int = @intCast(INTER_DIM) } },
        .{ .name = "N_OUT", .value = .{ .int = @intCast(K_DIM) } },
        .{ .name = "TOPK", .value = .{ .int = @intCast(TOPK) } },
        .{ .name = "SC_T", .value = .{ .dtype = .bfloat16 } },
        .{ .name = "ORD_T", .value = .{ .dtype = .uint32 } },
        .{ .name = "BM_T", .value = .{ .int = bm_t } },
        .{ .name = "BM_IN", .value = .{ .int = 64 } },
        .{ .name = "BN_T", .value = .{ .int = 128 } },
        .{ .name = "NSG_T", .value = .{ .int = 8 } },
        .{ .name = "OT_ROWS_T", .value = .{ .int = 32 } },
        .{ .name = "OT_F16_T", .value = .{ .int = 0 } },
        .{ .name = "TILE_X", .value = .{ .int = 1 } },
        .{ .name = "EXPERT_PERSIST", .value = .{ .int = 0 } },
        .{ .name = "COALESCE_TILES", .value = .{ .int = 0 } },
        .{ .name = "TILE_PAIR_T", .value = .{ .int = 1 } },
        .{ .name = "DIRECT_SCATTER_T", .value = .{ .int = 0 } },
        .{ .name = "N_REP_T", .value = .{ .int = 1 } },
        .{ .name = "COMPACT_SMEM_T", .value = .{ .int = 0 } },
        .{ .name = "KG2_OVERLAP_T", .value = .{ .int = 1 } },
    };

    var gen = try qs.custom_kernel.generateSource(
        allocator,
        .{
            .name = row.base_name,
            .input_names = &in_names,
            .output_names = &out_names,
            .header = hdr,
            .source = v1_hint8_moe_fused_src,
            .atomic_outputs = true,
        },
        &ins,
        &outs,
        &tpls,
    );
    errdefer gen.deinit(allocator);

    try std.testing.expectEqualStrings(row.pipeline, gen.fn_name_z);
    const pso = try ctx.pipelines.getOrCompile(ctx.dev, gen.source, gen.fn_name_z, toQsMathMode(row.math_mode));
    return .{ .gen = gen, .pso = pso };
}

fn dispatchStage1V1(
    ctx: *qs.Context,
    v1: *const CompiledV1,
    split_w: bool,
    max_tiles: u32,
    xq: qs.Tensor,
    w_lo: qs.Tensor,
    w_hi_opt: ?qs.Tensor,
    xs: qs.Tensor,
    ws_gu: qs.Tensor,
    tiles: qs.Tensor,
    tcount: qs.Tensor,
    rmap: qs.Tensor,
    act_sw: qs.Tensor,
    timed: bool,
) !f64 {
    var cb = try ctx.beginCommandBuffer(timed);
    var enc = try cb.beginCompute();
    const ins_single = [_]qs.Tensor{ xq, w_lo, xs, ws_gu, tiles, tcount, rmap };
    const ins_split = [_]qs.Tensor{ xq, w_lo, w_hi_opt orelse w_lo, xs, ws_gu, tiles, tcount, rmap };
    const outs = [_]qs.Tensor{act_sw};
    try qs.custom_kernel.dispatchPsoRw(
        ctx.dev,
        &ctx.pipelines,
        &enc,
        v1.pso,
        v1.gen.shape_infos,
        if (split_w) &ins_split else &ins_single,
        &outs,
        .{ max_tiles * coop.S1_NT, coop.S1_N_TILES, 1 },
        .{ coop.S1_NT, 1, 1 },
        null,
    );
    enc.end();
    return (try cb.commitAndWait()).elapsedMs() * 1000.0;
}

fn dispatchStage1V2(
    ctx: *qs.Context,
    split_w: bool,
    xq: qs.Tensor,
    w_lo: qs.Tensor,
    w_hi_opt: ?qs.Tensor,
    xs: qs.Tensor,
    ws_gu: qs.Tensor,
    tiles: qs.Tensor,
    tcount: qs.Tensor,
    rmap: qs.Tensor,
    act_sw: qs.Tensor,
    timed: bool,
) !struct { us: f64, res: nax_int8.DispatchResult } {
    var cb = try ctx.beginCommandBuffer(timed);
    var enc = try cb.beginCompute();
    const res = if (split_w)
        try coop.encodeMoeCoopStage1DirectB256SplitW(ctx.dev, &ctx.pipelines, &enc, .{
            .xq = xq,
            .w_lo = w_lo,
            .w_hi = w_hi_opt.?,
            .xs = xs,
            .ws_gu = ws_gu,
            .tiles = tiles,
            .tcount = tcount,
            .rmap = rmap,
            .act_sw = act_sw,
        })
    else
        try coop.encodeMoeCoopStage1DirectB256(ctx.dev, &ctx.pipelines, &enc, .{
            .xq = xq,
            .w_gu = w_lo,
            .xs = xs,
            .ws_gu = ws_gu,
            .tiles = tiles,
            .tcount = tcount,
            .rmap = rmap,
            .act_sw = act_sw,
        });
    enc.end();
    const us = (try cb.commitAndWait()).elapsedMs() * 1000.0;
    return .{ .us = us, .res = res };
}

fn dispatchStage2V1(
    ctx: *qs.Context,
    v1: *const CompiledV1,
    max_tiles: u32,
    sub_n: u32,
    act_q: qs.Tensor,
    w_dn: qs.Tensor,
    act_s: qs.Tensor,
    ws_dn: qs.Tensor,
    tiles: qs.Tensor,
    tcount: qs.Tensor,
    order: qs.Tensor,
    scores: qs.Tensor,
    y: qs.Tensor,
    ovf_idx: qs.Tensor,
    ovf_val: qs.Tensor,
    ovf_cnt: qs.Tensor,
    timed: bool,
) !f64 {
    var cb = try ctx.beginCommandBuffer(timed);
    var enc = try cb.beginCompute();
    const ins = [_]qs.Tensor{ act_q, w_dn, act_s, ws_dn, tiles, tcount, order, scores };
    const outs = [_]qs.Tensor{ y, ovf_idx, ovf_val, ovf_cnt };
    try qs.custom_kernel.dispatchPsoRw(
        ctx.dev,
        &ctx.pipelines,
        &enc,
        v1.pso,
        v1.gen.shape_infos,
        &ins,
        &outs,
        .{ max_tiles * sub_n * coop.S2_NT, coop.S2_N_BLOCKS, 1 },
        .{ coop.S2_NT, 1, 1 },
        null,
    );
    enc.end();
    return (try cb.commitAndWait()).elapsedMs() * 1000.0;
}

fn dispatchStage2V2(
    ctx: *qs.Context,
    variant: coop.Stage2BmVariant,
    act_q: qs.Tensor,
    w_dn: qs.Tensor,
    act_s: qs.Tensor,
    ws_dn: qs.Tensor,
    tiles: qs.Tensor,
    tcount: qs.Tensor,
    order: qs.Tensor,
    scores: qs.Tensor,
    y: qs.Tensor,
    ovf_idx: qs.Tensor,
    ovf_val: qs.Tensor,
    ovf_cnt: qs.Tensor,
    timed: bool,
) !struct { us: f64, res: nax_int8.DispatchResult } {
    var cb = try ctx.beginCommandBuffer(timed);
    var enc = try cb.beginCompute();
    const res = try coop.encodeMoeCoopStage2Det5B256(ctx.dev, &ctx.pipelines, &enc, .{
        .act_q = act_q,
        .w_dn = w_dn,
        .act_s = act_s,
        .ws_dn = ws_dn,
        .tiles = tiles,
        .tcount = tcount,
        .order = order,
        .scores = scores,
        .y = y,
        .ovf_idx = ovf_idx,
        .ovf_val = ovf_val,
        .ovf_cnt = ovf_cnt,
        .variant = variant,
    });
    enc.end();
    const us = (try cb.commitAndWait()).elapsedMs() * 1000.0;
    return .{ .us = us, .res = res };
}

fn zeroStage2Outputs(y: GuardedTensor, ovf_idx: GuardedTensor, ovf_val: GuardedTensor, ovf_cnt: GuardedTensor) void {
    @memset(y.view.hostSlice(i32).?, 0);
    @memset(ovf_idx.view.hostSlice(u32).?, 0);
    @memset(ovf_val.view.hostSlice(i32).?, 0);
    @memset(ovf_cnt.view.hostSlice(u32).?, 0);
}

/// Order-independent verification of DET5 overflow log `(ovf_idx[0..n], ovf_val[0..n])`:
/// sums `ovf_val` per `ovf_idx` in i64 and asserts bit-exact match between v1 and v2.
fn verifyDet5OverflowLogEquivalent(
    allocator: std.mem.Allocator,
    cnt1: u32,
    idx1: []const u32,
    val1: []const i32,
    cnt2: u32,
    idx2: []const u32,
    val2: []const i32,
) !void {
    try std.testing.expectEqual(cnt1, cnt2);
    const n: usize = @min(@as(usize, cnt1 & 0x7FFFFFFF), S2_MAX_OVF);
    var map1 = std.AutoHashMap(u32, i64).init(allocator);
    defer map1.deinit();
    var map2 = std.AutoHashMap(u32, i64).init(allocator);
    defer map2.deinit();
    for (0..n) |i| {
        const g1 = try map1.getOrPutValue(idx1[i], 0);
        g1.value_ptr.* += @as(i64, val1[i]);
        const g2 = try map2.getOrPutValue(idx2[i], 0);
        g2.value_ptr.* += @as(i64, val2[i]);
    }
    try std.testing.expectEqual(map1.count(), map2.count());
    var it = map1.iterator();
    while (it.next()) |e| {
        const got = map2.get(e.key_ptr.*) orelse return error.OverflowIndexMissing;
        try std.testing.expectEqual(e.value_ptr.*, got);
    }
}

// ── GPU Core-Math Mutant Suites (1 real compiled mutant per served variant) ─

fn runCoopB256GpuMutants(
    allocator: std.mem.Allocator,
    ctx: *qs.Context,
    arena: *qs.Arena,
    row_s1: table.DispatchRow,
    row_s1_sw: table.DispatchRow,
    row_s2_32: table.DispatchRow,
    row_s2_64: table.DispatchRow,
) !void {
    const m: u32 = 12;
    const e: u32 = 2;
    const e_half: u32 = 1;
    const tp: u32 = m * coop.TOPK;
    const mt: u32 = 16;

    // 1. Stage-1 single-W (`L157`) & split-W (`L315`) mutants
    for ([_]bool{ false, true }) |split_w| {
        try arena.reset();
        const xq = try arena.allocTensor(&.{ m, K_DIM }, .int8);
        const w_lo = try arena.allocTensor(&.{ if (split_w) e_half else e, 2 * INTER_DIM, K_DIM }, .int8);
        if (split_w) {
            const split_pad = try arena.allocTensor(&.{4096}, .int8);
            @memset(split_pad.hostSlice(i8).?, 0x5A);
        }
        const w_hi_opt: ?qs.Tensor = if (split_w) try arena.allocTensor(&.{ e - e_half, 2 * INTER_DIM, K_DIM }, .int8) else null;
        const xs = try arena.allocTensor(&.{ S1_KG, m }, .float32);
        const ws_gu = try arena.allocTensor(&.{ e, 2 * INTER_DIM, S1_KG }, .float32);
        const tiles = try arena.allocTensor(&.{ mt, 4 }, .uint32);
        const tcount = try arena.allocTensor(&.{1}, .uint32);
        const rmap = try arena.allocTensor(&.{tp}, .uint32);
        const order_tmp = try allocator.alloc(u32, tp);
        defer allocator.free(order_tmp);
        const out_v1 = try allocGuardedTensor(arena, &.{ tp, INTER_DIM }, .bfloat16, false);
        const out_v2 = try allocGuardedTensor(arena, &.{ tp, INTER_DIM }, .bfloat16, true);

        fillI8(xq.hostSlice(i8).?, 0x1100);
        fillI8(w_lo.hostSlice(i8).?, 0x2200);
        if (w_hi_opt) |wh| fillI8(wh.hostSlice(i8).?, 0x3300);
        fillScales(xs.hostSlice(f32).?, 0x4400, 0.05);
        fillScales(ws_gu.hostSlice(f32).?, 0x5500, 0.05);
        _ = try fillCoopRouting(allocator, m, e, mt, tiles.hostSlice(u32).?, tcount.hostSlice(u32).?, rmap.hostSlice(u32).?, order_tmp, 0x6600);

        const row = if (split_w) row_s1_sw else row_s1;
        var v1 = try compileV1Stage1(allocator, ctx, row, split_w, e_half, xq, w_lo, w_hi_opt, xs, ws_gu, tiles, tcount, rmap, out_v1.view);
        defer v1.deinit(allocator);
        _ = try dispatchStage1V1(ctx, &v1, split_w, mt, xq, w_lo, w_hi_opt, xs, ws_gu, tiles, tcount, rmap, out_v1.view, false);

        const S1MutCtx = struct {
            split_w: bool,
            xq: qs.Tensor,
            w_lo: qs.Tensor,
            w_hi_opt: ?qs.Tensor,
            xs: qs.Tensor,
            ws_gu: qs.Tensor,
            tiles: qs.Tensor,
            tcount: qs.Tensor,
            rmap: qs.Tensor,
            act_sw: qs.Tensor,
            fn dispatch(c_ctx: *qs.Context, pso: qs.Pipeline, self: @This()) anyerror!void {
                var cb = try c_ctx.beginCommandBuffer(false);
                var enc = try cb.beginCompute();
                if (self.split_w) {
                    _ = try coop.encodeMoeCoopStage1DirectB256SplitWWithPso(&enc, pso, .{
                        .xq = self.xq,
                        .w_lo = self.w_lo,
                        .w_hi = self.w_hi_opt.?,
                        .xs = self.xs,
                        .ws_gu = self.ws_gu,
                        .tiles = self.tiles,
                        .tcount = self.tcount,
                        .rmap = self.rmap,
                        .act_sw = self.act_sw,
                    });
                } else {
                    _ = try coop.encodeMoeCoopStage1DirectB256WithPso(&enc, pso, .{
                        .xq = self.xq,
                        .w_gu = self.w_lo,
                        .xs = self.xs,
                        .ws_gu = self.ws_gu,
                        .tiles = self.tiles,
                        .tcount = self.tcount,
                        .rmap = self.rmap,
                        .act_sw = self.act_sw,
                    });
                }
                enc.end();
                _ = try cb.commitAndWait();
            }
        };

        const outs = [_]harness.OutputPair{.{ .name = "act_sw", .v1 = out_v1, .v2 = out_v2 }};
        const cases_single = [_]harness.MutantExpectation{.{
            .patch = .{
                .name = "s1_silu_denom",
                .site_class = .rounding,
                .needle = "return gv / (1.0f + metal::exp(-gv));",
                .replacement = "return gv / (2.0f + metal::exp(-gv));",
            },
            .killed_outputs = &.{.{ .output_idx = 0, .min_kills = 64 }},
        }};
        const cases_split = [_]harness.MutantExpectation{.{
            .patch = .{
                .name = "s1_splitw_partition",
                .site_class = .indexing,
                .needle = "const device int8_t* base = is_lo ? b.qs__op_w_lo : b.qs__op_w_hi;",
                .replacement = "const device int8_t* base = is_lo ? b.qs__op_w_hi : b.qs__op_w_lo;",
            },
            .killed_outputs = &.{.{ .output_idx = 0, .min_kills = 64 }},
        }};

        const bundle = if (split_w) coop.COOP_STAGE1_SPLITW_BUNDLE else coop.COOP_STAGE1_BUNDLE;
        try harness.runGpuMutantSuite(
            S1MutCtx,
            allocator,
            ctx,
            if (split_w) "L315_stage1_splitw" else "L157_stage1",
            bundle.fn_name_z,
            bundle.msl_source.?,
            bundle.math_mode,
            &outs,
            if (split_w) &cases_split else &cases_single,
            S1MutCtx{
                .split_w = split_w,
                .xq = xq,
                .w_lo = w_lo,
                .w_hi_opt = w_hi_opt,
                .xs = xs,
                .ws_gu = ws_gu,
                .tiles = tiles,
                .tcount = tcount,
                .rmap = rmap,
                .act_sw = out_v2.view,
            },
            S1MutCtx.dispatch,
        );
    }

    // 2. Stage-2 BM=32 (`L187`) & BM=64 (`L213`) mutants
    for ([_]coop.Stage2BmVariant{ .bm32, .bm64 }) |variant| {
        const sub_n: u32 = if (variant == .bm32) 2 else 1;
        const bm_t: i32 = if (variant == .bm32) 32 else 64;
        const row = if (variant == .bm32) row_s2_32 else row_s2_64;
        try arena.reset();
        const act_q = try arena.allocTensor(&.{ tp, INTER_DIM }, .int8);
        const w_dn = try arena.allocTensor(&.{ e, K_DIM, INTER_DIM }, .int8);
        const act_s = try arena.allocTensor(&.{ S2_KG, tp }, .float32);
        const ws_dn = try arena.allocTensor(&.{ e, K_DIM, S2_KG }, .float32);
        const tiles = try arena.allocTensor(&.{ mt, 4 }, .uint32);
        const tcount = try arena.allocTensor(&.{1}, .uint32);
        const rmap_tmp = try allocator.alloc(u32, tp);
        defer allocator.free(rmap_tmp);
        const order = try arena.allocTensor(&.{tp}, .uint32);
        const scores = try arena.allocTensor(&.{tp}, .bfloat16);
        const y_v1 = try allocGuardedTensor(arena, &.{ m, K_DIM }, .int32, false);
        const y_v2 = try allocGuardedTensor(arena, &.{ m, K_DIM }, .int32, true);
        const oi_v1 = try allocGuardedTensor(arena, &.{S2_MAX_OVF}, .uint32, false);
        const oi_v2 = try allocGuardedTensor(arena, &.{S2_MAX_OVF}, .uint32, true);
        const ov_v1 = try allocGuardedTensor(arena, &.{S2_MAX_OVF}, .int32, false);
        const ov_v2 = try allocGuardedTensor(arena, &.{S2_MAX_OVF}, .int32, true);
        const oc_v1 = try allocGuardedTensor(arena, &.{1}, .uint32, false);
        const oc_v2 = try allocGuardedTensor(arena, &.{1}, .uint32, true);

        fillI8(act_q.hostSlice(i8).?, 0x7100);
        fillI8(w_dn.hostSlice(i8).?, 0x7200);
        fillScales(act_s.hostSlice(f32).?, 0x7300, 0.005);
        fillScales(ws_dn.hostSlice(f32).?, 0x7400, 0.005);
        for (scores.hostSlice(u16).?, 0..) |*sc, i| {
            sc.* = f32ToBf16Bits(0.125 + 0.01 * @as(f32, @floatFromInt(i % 8)));
        }
        _ = try fillCoopRouting(allocator, m, e, mt, tiles.hostSlice(u32).?, tcount.hostSlice(u32).?, rmap_tmp, order.hostSlice(u32).?, 0x7500);
        zeroStage2Outputs(y_v1, oi_v1, ov_v1, oc_v1);
        zeroStage2Outputs(y_v2, oi_v2, ov_v2, oc_v2);

        var v1 = try compileV1Stage2(allocator, ctx, row, bm_t, act_q, w_dn, act_s, ws_dn, tiles, tcount, order, scores, y_v1.view, oi_v1.view, ov_v1.view, oc_v1.view);
        defer v1.deinit(allocator);
        _ = try dispatchStage2V1(ctx, &v1, mt, sub_n, act_q, w_dn, act_s, ws_dn, tiles, tcount, order, scores, y_v1.view, oi_v1.view, ov_v1.view, oc_v1.view, false);

        const S2MutCtx = struct {
            act_q: qs.Tensor,
            w_dn: qs.Tensor,
            act_s: qs.Tensor,
            ws_dn: qs.Tensor,
            tiles: qs.Tensor,
            tcount: qs.Tensor,
            order: qs.Tensor,
            scores: qs.Tensor,
            y: qs.Tensor,
            ovf_idx: qs.Tensor,
            ovf_val: qs.Tensor,
            ovf_cnt: qs.Tensor,
            variant: coop.Stage2BmVariant,
            fn dispatch(c_ctx: *qs.Context, pso: qs.Pipeline, self: @This()) anyerror!void {
                var cb = try c_ctx.beginCommandBuffer(false);
                var enc = try cb.beginCompute();
                _ = try coop.encodeMoeCoopStage2Det5B256WithPso(&enc, pso, .{
                    .act_q = self.act_q,
                    .w_dn = self.w_dn,
                    .act_s = self.act_s,
                    .ws_dn = self.ws_dn,
                    .tiles = self.tiles,
                    .tcount = self.tcount,
                    .order = self.order,
                    .scores = self.scores,
                    .y = self.y,
                    .ovf_idx = self.ovf_idx,
                    .ovf_val = self.ovf_val,
                    .ovf_cnt = self.ovf_cnt,
                    .variant = self.variant,
                });
                enc.end();
                _ = try cb.commitAndWait();
            }
        };

        const outs = [_]harness.OutputPair{
            .{ .name = "y", .v1 = y_v1, .v2 = y_v2, .zero_init_prefix = true },
            .{ .name = "ovf_idx", .v1 = oi_v1, .v2 = oi_v2, .zero_init_prefix = true },
            .{ .name = "ovf_val", .v1 = ov_v1, .v2 = ov_v2, .zero_init_prefix = true },
            .{ .name = "ovf_cnt", .v1 = oc_v1, .v2 = oc_v2, .zero_init_prefix = true },
        };
        const cases_32 = [_]harness.MutantExpectation{.{
            .patch = .{
                .name = "s2_bm32_q31_scale",
                .site_class = .rounding,
                .needle = "int(metal::rint(v0 * 4194304.0f))",
                .replacement = "int(metal::rint(v0 * 2097152.0f))",
            },
            .killed_outputs = &.{.{ .output_idx = 0, .min_kills = 64 }},
            .unchanged_outputs = &.{ 1, 2, 3 },
        }};
        const cases_64 = [_]harness.MutantExpectation{.{
            .patch = .{
                .name = "s2_bm64_kg1_scale",
                .site_class = .reduction,
                .needle = "const threadgroup float* xsg1 = xs_t + BM;",
                .replacement = "const threadgroup float* xsg1 = xs_t;",
            },
            .killed_outputs = &.{.{ .output_idx = 0, .min_kills = 64 }},
            .unchanged_outputs = &.{ 1, 2, 3 },
        }};

        const bundle = if (variant == .bm32) coop.COOP_STAGE2_BM32_BUNDLE else coop.COOP_STAGE2_BM64_BUNDLE;
        try harness.runGpuMutantSuite(
            S2MutCtx,
            allocator,
            ctx,
            if (variant == .bm32) "L187_stage2_bm32" else "L213_stage2_bm64",
            bundle.fn_name_z,
            bundle.msl_source.?,
            bundle.math_mode,
            &outs,
            if (variant == .bm32) &cases_32 else &cases_64,
            S2MutCtx{
                .act_q = act_q,
                .w_dn = w_dn,
                .act_s = act_s,
                .ws_dn = ws_dn,
                .tiles = tiles,
                .tcount = tcount,
                .order = order,
                .scores = scores,
                .y = y_v2.view,
                .ovf_idx = oi_v2.view,
                .ovf_val = ov_v2.view,
                .ovf_cnt = oc_v2.view,
                .variant = variant,
            },
            S2MutCtx.dispatch,
        );
    }
    std.debug.print("[COOP-B256-MUTANTS] PASS 4/4 core-math GPU mutants killed across L157/L315/L187/L213\n", .{});
}

// ── Main Per-Row Verification & 1-Process A/B/B/A Entry ─────────────────────

pub fn runCoopB256PerRowVerification(run_timing: bool) !void {
    const allocator = std.testing.allocator;
    var ctx = try qs.Context.init(allocator);
    defer ctx.deinit();
    // 1.5 GiB arena covers L157 M=17724 E=256 (~873 MB) & L213 M=17724 E=256 (~640 MB) with headroom.
    var arena = try ctx.createArena(1536 * 1024 * 1024);
    defer arena.deinit();

    var row_s1_opt: ?table.DispatchRow = null;
    var row_s1_sw_opt: ?table.DispatchRow = null;
    var row_s2_32_opt: ?table.DispatchRow = null;
    var row_s2_64_opt: ?table.DispatchRow = null;
    for (table.ROWS) |r| {
        if (r.family != .moe_coop_b256) continue;
        switch (r.coop_b256.?.kind) {
            .stage1 => row_s1_opt = r,
            .stage1_splitw => row_s1_sw_opt = r,
            .stage2_bm32 => row_s2_32_opt = r,
            .stage2_bm64 => row_s2_64_opt = r,
        }
    }
    const row_s1 = row_s1_opt orelse return error.MissingStage1Row;
    const row_s1_sw = row_s1_sw_opt orelse return error.MissingStage1SplitWRow;
    const row_s2_32 = row_s2_32_opt orelse return error.MissingStage2Bm32Row;
    const row_s2_64 = row_s2_64_opt orelse return error.MissingStage2Bm64Row;

    var speed_gate: harness.SpeedGateTracker = .{};

    // ── A. Stage-1 Rows (L157 single-W & L315 split-W) ──────────────────────
    for ([_]table.DispatchRow{ row_s1, row_s1_sw }) |row| {
        const cb = row.coop_b256.?;
        const split_w = (cb.kind == .stage1_splitw);
        const e_half: u32 = if (split_w) cb.e_half else 0;

        // Synthetic boundaries: tc=0 (zero writes), M=1 (tr0=8<64), M=12 E=2 (full 64 + partial 16 + split-W).
        for ([_]struct { m: u32, e: u32, mt: u32, zero_tc: bool }{
            .{ .m = coop.STAGE1_DOMAIN.min_m, .e = if (split_w) coop.STAGE1_SPLITW_DOMAIN.min_e else coop.STAGE1_DOMAIN.min_e, .mt = 4, .zero_tc = true },
            .{ .m = coop.STAGE1_DOMAIN.min_m, .e = if (split_w) coop.STAGE1_SPLITW_DOMAIN.min_e else coop.STAGE1_DOMAIN.min_e, .mt = 4, .zero_tc = false },
            .{ .m = 12, .e = 2, .mt = 8, .zero_tc = false },
        }) |bc| {
            try arena.reset();
            const tp: u32 = bc.m * coop.TOPK;
            const xq = try arena.allocTensor(&.{ @intCast(bc.m), K_DIM }, .int8);
            const w_lo = try arena.allocTensor(&.{ @intCast(if (split_w) e_half else bc.e), 2 * INTER_DIM, K_DIM }, .int8);
            if (split_w) {
                const split_pad = try arena.allocTensor(&.{4096}, .int8);
                @memset(split_pad.hostSlice(i8).?, 0x5A);
            }
            const w_hi_opt: ?qs.Tensor = if (split_w) try arena.allocTensor(&.{ @intCast(bc.e - e_half), 2 * INTER_DIM, K_DIM }, .int8) else null;
            const xs = try arena.allocTensor(&.{ S1_KG, @intCast(bc.m) }, .float32);
            const ws_gu = try arena.allocTensor(&.{ @intCast(bc.e), 2 * INTER_DIM, S1_KG }, .float32);
            const tiles = try arena.allocTensor(&.{ @intCast(bc.mt), 4 }, .uint32);
            const tcount = try arena.allocTensor(&.{1}, .uint32);
            const rmap = try arena.allocTensor(&.{@intCast(tp)}, .uint32);
            const ord_tmp = try allocator.alloc(u32, tp);
            defer allocator.free(ord_tmp);
            const y1 = try allocGuardedTensor(&arena, &.{ @intCast(tp), INTER_DIM }, .bfloat16, false);
            const y2 = try allocGuardedTensor(&arena, &.{ @intCast(tp), INTER_DIM }, .bfloat16, true);

            fillI8(xq.hostSlice(i8).?, 0xA100 + bc.m);
            fillI8(w_lo.hostSlice(i8).?, 0xA200 + bc.e);
            if (w_hi_opt) |wh| fillI8(wh.hostSlice(i8).?, 0xA300 + bc.e);
            fillScales(xs.hostSlice(f32).?, 0xA400 + bc.m, 0.04);
            fillScales(ws_gu.hostSlice(f32).?, 0xA500 + bc.e, 0.04);
            _ = try fillCoopRouting(allocator, bc.m, bc.e, bc.mt, tiles.hostSlice(u32).?, tcount.hostSlice(u32).?, rmap.hostSlice(u32).?, ord_tmp, 0xA600 + bc.m);
            if (bc.zero_tc) tcount.hostSlice(u32).?[0] = 0;

            var v1 = try compileV1Stage1(allocator, &ctx, row, split_w, e_half, xq, w_lo, w_hi_opt, xs, ws_gu, tiles, tcount, rmap, y1.view);
            defer v1.deinit(allocator);
            _ = try dispatchStage1V1(&ctx, &v1, split_w, bc.mt, xq, w_lo, w_hi_opt, xs, ws_gu, tiles, tcount, rmap, y1.view, false);
            _ = try dispatchStage1V2(&ctx, split_w, xq, w_lo, w_hi_opt, xs, ws_gu, tiles, tcount, rmap, y2.view, false);

            const outs = [_]harness.OutputPair{.{
                .name = "act_sw_syn",
                .v1 = y1,
                .v2 = y2,
                .written_elems = if (bc.zero_tc) 0 else null,
            }};
            try harness.verifyAllOutputsExact(&outs, "stage1_syn");
        }

        // Recorded shapes + optional A/B/B/A
        var row_w_v1: f64 = 0.0;
        var row_w_v2: f64 = 0.0;
        var row_w_calls: f64 = 0.0;
        for (row.shapes, 0..) |sh_rec, s_idx| {
            const m_rec: u32 = sh_rec.n_dim;
            const mt_rec: u32 = sh_rec.k_dim;
            const e_rec: u32 = if (m_rec == 8) 2 else 256;
            const tp_rec: u32 = m_rec * coop.TOPK;
            try arena.reset();
            const xq = try arena.allocTensor(&.{ @intCast(m_rec), K_DIM }, .int8);
            const w_lo = try arena.allocTensor(&.{ @intCast(if (split_w) e_half else e_rec), 2 * INTER_DIM, K_DIM }, .int8);
            if (split_w) {
                const split_pad = try arena.allocTensor(&.{4096}, .int8);
                @memset(split_pad.hostSlice(i8).?, 0x5A);
            }
            const w_hi_opt: ?qs.Tensor = if (split_w) try arena.allocTensor(&.{ @intCast(e_rec - e_half), 2 * INTER_DIM, K_DIM }, .int8) else null;
            const xs = try arena.allocTensor(&.{ S1_KG, @intCast(m_rec) }, .float32);
            const ws_gu = try arena.allocTensor(&.{ @intCast(e_rec), 2 * INTER_DIM, S1_KG }, .float32);
            const tiles = try arena.allocTensor(&.{ @intCast(mt_rec), 4 }, .uint32);
            const tcount = try arena.allocTensor(&.{1}, .uint32);
            const rmap = try arena.allocTensor(&.{@intCast(tp_rec)}, .uint32);
            const ord_tmp = try allocator.alloc(u32, tp_rec);
            defer allocator.free(ord_tmp);
            const y1 = try allocGuardedTensor(&arena, &.{ @intCast(tp_rec), INTER_DIM }, .bfloat16, false);
            const y2 = try allocGuardedTensor(&arena, &.{ @intCast(tp_rec), INTER_DIM }, .bfloat16, true);

            fillI8(xq.hostSlice(i8).?, 0xB100 + s_idx);
            fillI8(w_lo.hostSlice(i8).?, 0xB200 + s_idx);
            if (w_hi_opt) |wh| fillI8(wh.hostSlice(i8).?, 0xB300 + s_idx);
            fillScales(xs.hostSlice(f32).?, 0xB400 + s_idx, 0.03);
            fillScales(ws_gu.hostSlice(f32).?, 0xB500 + s_idx, 0.03);
            _ = try fillCoopRouting(allocator, m_rec, e_rec, mt_rec, tiles.hostSlice(u32).?, tcount.hostSlice(u32).?, rmap.hostSlice(u32).?, ord_tmp, 0xB600 + s_idx);

            var v1 = try compileV1Stage1(allocator, &ctx, row, split_w, e_half, xq, w_lo, w_hi_opt, xs, ws_gu, tiles, tcount, rmap, y1.view);
            defer v1.deinit(allocator);
            _ = try dispatchStage1V1(&ctx, &v1, split_w, mt_rec, xq, w_lo, w_hi_opt, xs, ws_gu, tiles, tcount, rmap, y1.view, false);
            const r2 = try dispatchStage1V2(&ctx, split_w, xq, w_lo, w_hi_opt, xs, ws_gu, tiles, tcount, rmap, y2.view, false);
            try std.testing.expectEqualStrings(row.v2_graph.?, r2.res.graph_name);

            const outs = [_]harness.OutputPair{.{ .name = "act_sw_rec", .v1 = y1, .v2 = y2 }};
            try harness.verifyAllOutputsExact(&outs, "stage1_rec");

            if (run_timing) {
                var t_v1: [ABBA_CALLS_PER_ARM]f64 = undefined;
                var t_v2: [ABBA_CALLS_PER_ARM]f64 = undefined;
                for (0..ABBA_WARMUP) |_| {
                    _ = try dispatchStage1V1(&ctx, &v1, split_w, mt_rec, xq, w_lo, w_hi_opt, xs, ws_gu, tiles, tcount, rmap, y1.view, true);
                    _ = try dispatchStage1V2(&ctx, split_w, xq, w_lo, w_hi_opt, xs, ws_gu, tiles, tcount, rmap, y2.view, true);
                }
                var idx_s: usize = 0;
                for (0..ABBA_ROUNDS) |_| {
                    for (0..ABBA_ITERS_PER_ROUND) |_| {
                        t_v1[idx_s] = try dispatchStage1V1(&ctx, &v1, split_w, mt_rec, xq, w_lo, w_hi_opt, xs, ws_gu, tiles, tcount, rmap, y1.view, true);
                        t_v2[idx_s] = (try dispatchStage1V2(&ctx, split_w, xq, w_lo, w_hi_opt, xs, ws_gu, tiles, tcount, rmap, y2.view, true)).us;
                        idx_s += 1;
                    }
                    for (0..ABBA_ITERS_PER_ROUND) |_| {
                        t_v2[idx_s] = (try dispatchStage1V2(&ctx, split_w, xq, w_lo, w_hi_opt, xs, ws_gu, tiles, tcount, rmap, y2.view, true)).us;
                        t_v1[idx_s] = try dispatchStage1V1(&ctx, &v1, split_w, mt_rec, xq, w_lo, w_hi_opt, xs, ws_gu, tiles, tcount, rmap, y1.view, true);
                        idx_s += 1;
                    }
                }
                const med1 = medianUs(&t_v1);
                const med2 = medianUs(&t_v2);
                const w: f64 = @floatFromInt(sh_rec.count);
                row_w_v1 += med1 * w;
                row_w_v2 += med2 * w;
                row_w_calls += w;
                std.debug.print(
                    "    [COOP-SHAPE] L{d} M={d:<5} tiles={d:<4} E={d:<3} calls={d:<4} | v1={d:.2}us v2={d:.2}us ratio={d:.3}x (0-ULP)\n",
                    .{ row.record_line, m_rec, mt_rec, e_rec, sh_rec.count, med1, med2, med1 / med2 },
                );
            }
        }
        if (run_timing) {
            _ = speed_gate.recordRow(row.record_line, row.base_name, row.v2_graph.?, row_w_v1 / row_w_calls, row_w_v2 / row_w_calls, row_w_calls);
        }
    }

    // ── B. Stage-2 DET5 Rows (L187 BM=32 & L213 BM=64) ──────────────────────
    for ([_]table.DispatchRow{ row_s2_32, row_s2_64 }) |row| {
        const cb = row.coop_b256.?;
        const variant: coop.Stage2BmVariant = if (cb.kind == .stage2_bm32) .bm32 else .bm64;
        const sub_n: u32 = if (variant == .bm32) 2 else 1;
        const bm_t: i32 = if (variant == .bm32) 32 else 64;

        // Synthetic boundaries: (1) tc=0, (2) normal fast path with mixed sub-tiles,
        // (3) DET5 overflow (|v| >= 32 + clamp > 2^31), (4) NaN score -> 0x80000000 flag.
        const SynMode = enum { zero_tc, normal_fast, overflow_log, nan_flag };
        for ([_]SynMode{ .zero_tc, .normal_fast, .overflow_log, .nan_flag }) |mode| {
            const m: u32 = if (mode == .zero_tc) coop.STAGE2_BM32_DOMAIN.min_m else 12;
            const e: u32 = 2;
            const mt: u32 = 8;
            const tp: u32 = m * coop.TOPK;
            try arena.reset();
            const act_q = try arena.allocTensor(&.{ @intCast(tp), INTER_DIM }, .int8);
            const w_dn = try arena.allocTensor(&.{ @intCast(e), K_DIM, INTER_DIM }, .int8);
            const act_s = try arena.allocTensor(&.{ S2_KG, @intCast(tp) }, .float32);
            const ws_dn = try arena.allocTensor(&.{ @intCast(e), K_DIM, S2_KG }, .float32);
            const tiles = try arena.allocTensor(&.{ @intCast(mt), 4 }, .uint32);
            const tcount = try arena.allocTensor(&.{1}, .uint32);
            const rmap_tmp = try allocator.alloc(u32, tp);
            defer allocator.free(rmap_tmp);
            const order = try arena.allocTensor(&.{@intCast(tp)}, .uint32);
            const scores = try arena.allocTensor(&.{@intCast(tp)}, .bfloat16);
            const y1 = try allocGuardedTensor(&arena, &.{ @intCast(m), K_DIM }, .int32, false);
            const y2 = try allocGuardedTensor(&arena, &.{ @intCast(m), K_DIM }, .int32, true);
            const oi1 = try allocGuardedTensor(&arena, &.{S2_MAX_OVF}, .uint32, false);
            const oi2 = try allocGuardedTensor(&arena, &.{S2_MAX_OVF}, .uint32, true);
            const ov1 = try allocGuardedTensor(&arena, &.{S2_MAX_OVF}, .int32, false);
            const ov2 = try allocGuardedTensor(&arena, &.{S2_MAX_OVF}, .int32, true);
            const oc1 = try allocGuardedTensor(&arena, &.{1}, .uint32, false);
            const oc2 = try allocGuardedTensor(&arena, &.{1}, .uint32, true);

            const m_seed: u64 = @intFromEnum(mode);
            fillI8(act_q.hostSlice(i8).?, 0xC100 + m_seed);
            fillI8(w_dn.hostSlice(i8).?, 0xC200 + m_seed);
            const mag: f32 = if (mode == .overflow_log) 0.5 else 0.004;
            fillScales(act_s.hostSlice(f32).?, 0xC300 + m_seed, mag);
            fillScales(ws_dn.hostSlice(f32).?, 0xC400 + m_seed, mag);
            for (scores.hostSlice(u16).?, 0..) |*sc, i| {
                sc.* = f32ToBf16Bits(if (mode == .overflow_log) 2.5 else (0.125 + 0.01 * @as(f32, @floatFromInt(i % 8))));
            }
            if (mode == .nan_flag) {
                scores.hostSlice(u16).?[0] = 0x7FC0; // canonical bf16 qNaN
            }
            _ = try fillCoopRouting(allocator, m, e, mt, tiles.hostSlice(u32).?, tcount.hostSlice(u32).?, rmap_tmp, order.hostSlice(u32).?, 0xC500 + m_seed);
            if (mode == .zero_tc) tcount.hostSlice(u32).?[0] = 0;

            zeroStage2Outputs(y1, oi1, ov1, oc1);
            zeroStage2Outputs(y2, oi2, ov2, oc2);

            var v1 = try compileV1Stage2(allocator, &ctx, row, bm_t, act_q, w_dn, act_s, ws_dn, tiles, tcount, order, scores, y1.view, oi1.view, ov1.view, oc1.view);
            defer v1.deinit(allocator);
            _ = try dispatchStage2V1(&ctx, &v1, mt, sub_n, act_q, w_dn, act_s, ws_dn, tiles, tcount, order, scores, y1.view, oi1.view, ov1.view, oc1.view, false);
            _ = try dispatchStage2V2(&ctx, variant, act_q, w_dn, act_s, ws_dn, tiles, tcount, order, scores, y2.view, oi2.view, ov2.view, oc2.view, false);

            const y_outs = [_]harness.OutputPair{.{ .name = "y_syn", .v1 = y1, .v2 = y2, .zero_init_prefix = true }};
            try harness.verifyAllOutputsExact(&y_outs, "stage2_syn_y");
            try verifyDet5OverflowLogEquivalent(
                allocator,
                oc1.view.hostSlice(u32).?[0],
                oi1.view.hostSlice(u32).?,
                ov1.view.hostSlice(i32).?,
                oc2.view.hostSlice(u32).?[0],
                oi2.view.hostSlice(u32).?,
                ov2.view.hostSlice(i32).?,
            );
            switch (mode) {
                .zero_tc => try std.testing.expectEqual(@as(u32, 0), oc2.view.hostSlice(u32).?[0]),
                .normal_fast => try std.testing.expectEqual(@as(u32, 0), oc2.view.hostSlice(u32).?[0]),
                .overflow_log => try std.testing.expect((oc2.view.hostSlice(u32).?[0] & 0x7FFFFFFF) > 0),
                .nan_flag => try std.testing.expect((oc2.view.hostSlice(u32).?[0] & 0x80000000) != 0),
            }
        }

        // Recorded shapes + optional A/B/B/A
        var row_w_v1: f64 = 0.0;
        var row_w_v2: f64 = 0.0;
        var row_w_calls: f64 = 0.0;
        for (row.shapes, 0..) |sh_rec, s_idx| {
            const m_rec: u32 = sh_rec.n_dim;
            const mt_rec: u32 = sh_rec.k_dim;
            const e_rec: u32 = if (m_rec == 8) 2 else 256;
            const tp_rec: u32 = m_rec * coop.TOPK;
            try arena.reset();
            const act_q = try arena.allocTensor(&.{ @intCast(tp_rec), INTER_DIM }, .int8);
            const w_dn = try arena.allocTensor(&.{ @intCast(e_rec), K_DIM, INTER_DIM }, .int8);
            const act_s = try arena.allocTensor(&.{ S2_KG, @intCast(tp_rec) }, .float32);
            const ws_dn = try arena.allocTensor(&.{ @intCast(e_rec), K_DIM, S2_KG }, .float32);
            const tiles = try arena.allocTensor(&.{ @intCast(mt_rec), 4 }, .uint32);
            const tcount = try arena.allocTensor(&.{1}, .uint32);
            const rmap_tmp = try allocator.alloc(u32, tp_rec);
            defer allocator.free(rmap_tmp);
            const order = try arena.allocTensor(&.{@intCast(tp_rec)}, .uint32);
            const scores = try arena.allocTensor(&.{@intCast(tp_rec)}, .bfloat16);
            const y1 = try allocGuardedTensor(&arena, &.{ @intCast(m_rec), K_DIM }, .int32, false);
            const y2 = try allocGuardedTensor(&arena, &.{ @intCast(m_rec), K_DIM }, .int32, true);
            const oi1 = try allocGuardedTensor(&arena, &.{S2_MAX_OVF}, .uint32, false);
            const oi2 = try allocGuardedTensor(&arena, &.{S2_MAX_OVF}, .uint32, true);
            const ov1 = try allocGuardedTensor(&arena, &.{S2_MAX_OVF}, .int32, false);
            const ov2 = try allocGuardedTensor(&arena, &.{S2_MAX_OVF}, .int32, true);
            const oc1 = try allocGuardedTensor(&arena, &.{1}, .uint32, false);
            const oc2 = try allocGuardedTensor(&arena, &.{1}, .uint32, true);

            fillI8(act_q.hostSlice(i8).?, 0xD100 + s_idx);
            fillI8(w_dn.hostSlice(i8).?, 0xD200 + s_idx);
            fillScales(act_s.hostSlice(f32).?, 0xD300 + s_idx, 0.004);
            fillScales(ws_dn.hostSlice(f32).?, 0xD400 + s_idx, 0.004);
            for (scores.hostSlice(u16).?, 0..) |*sc, i| {
                sc.* = f32ToBf16Bits(0.125 + 0.005 * @as(f32, @floatFromInt(i % 8)));
            }
            _ = try fillCoopRouting(allocator, m_rec, e_rec, mt_rec, tiles.hostSlice(u32).?, tcount.hostSlice(u32).?, rmap_tmp, order.hostSlice(u32).?, 0xD500 + s_idx);
            zeroStage2Outputs(y1, oi1, ov1, oc1);
            zeroStage2Outputs(y2, oi2, ov2, oc2);

            var v1 = try compileV1Stage2(allocator, &ctx, row, bm_t, act_q, w_dn, act_s, ws_dn, tiles, tcount, order, scores, y1.view, oi1.view, ov1.view, oc1.view);
            defer v1.deinit(allocator);
            _ = try dispatchStage2V1(&ctx, &v1, mt_rec, sub_n, act_q, w_dn, act_s, ws_dn, tiles, tcount, order, scores, y1.view, oi1.view, ov1.view, oc1.view, false);
            const r2 = try dispatchStage2V2(&ctx, variant, act_q, w_dn, act_s, ws_dn, tiles, tcount, order, scores, y2.view, oi2.view, ov2.view, oc2.view, false);
            try std.testing.expectEqualStrings(row.v2_graph.?, r2.res.graph_name);

            const outs = [_]harness.OutputPair{
                .{ .name = "y_rec", .v1 = y1, .v2 = y2, .zero_init_prefix = true },
                .{ .name = "ovf_idx_rec", .v1 = oi1, .v2 = oi2, .zero_init_prefix = true },
                .{ .name = "ovf_val_rec", .v1 = ov1, .v2 = ov2, .zero_init_prefix = true },
                .{ .name = "ovf_cnt_rec", .v1 = oc1, .v2 = oc2, .zero_init_prefix = true },
            };
            try harness.verifyAllOutputsExact(&outs, "stage2_rec");

            if (run_timing) {
                var t_v1: [ABBA_CALLS_PER_ARM]f64 = undefined;
                var t_v2: [ABBA_CALLS_PER_ARM]f64 = undefined;
                for (0..ABBA_WARMUP) |_| {
                    _ = try dispatchStage2V1(&ctx, &v1, mt_rec, sub_n, act_q, w_dn, act_s, ws_dn, tiles, tcount, order, scores, y1.view, oi1.view, ov1.view, oc1.view, true);
                    _ = try dispatchStage2V2(&ctx, variant, act_q, w_dn, act_s, ws_dn, tiles, tcount, order, scores, y2.view, oi2.view, ov2.view, oc2.view, true);
                }
                var idx_s: usize = 0;
                for (0..ABBA_ROUNDS) |_| {
                    for (0..ABBA_ITERS_PER_ROUND) |_| {
                        t_v1[idx_s] = try dispatchStage2V1(&ctx, &v1, mt_rec, sub_n, act_q, w_dn, act_s, ws_dn, tiles, tcount, order, scores, y1.view, oi1.view, ov1.view, oc1.view, true);
                        t_v2[idx_s] = (try dispatchStage2V2(&ctx, variant, act_q, w_dn, act_s, ws_dn, tiles, tcount, order, scores, y2.view, oi2.view, ov2.view, oc2.view, true)).us;
                        idx_s += 1;
                    }
                    for (0..ABBA_ITERS_PER_ROUND) |_| {
                        t_v2[idx_s] = (try dispatchStage2V2(&ctx, variant, act_q, w_dn, act_s, ws_dn, tiles, tcount, order, scores, y2.view, oi2.view, ov2.view, oc2.view, true)).us;
                        t_v1[idx_s] = try dispatchStage2V1(&ctx, &v1, mt_rec, sub_n, act_q, w_dn, act_s, ws_dn, tiles, tcount, order, scores, y1.view, oi1.view, ov1.view, oc1.view, true);
                        idx_s += 1;
                    }
                }
                const med1 = medianUs(&t_v1);
                const med2 = medianUs(&t_v2);
                const w: f64 = @floatFromInt(sh_rec.count);
                row_w_v1 += med1 * w;
                row_w_v2 += med2 * w;
                row_w_calls += w;
                std.debug.print(
                    "    [COOP-SHAPE] L{d} M={d:<5} tiles={d:<4} E={d:<3} calls={d:<4} | v1={d:.2}us v2={d:.2}us ratio={d:.3}x (0-ULP)\n",
                    .{ row.record_line, m_rec, mt_rec, e_rec, sh_rec.count, med1, med2, med1 / med2 },
                );
            }
        }
        if (run_timing) {
            _ = speed_gate.recordRow(row.record_line, row.base_name, row.v2_graph.?, row_w_v1 / row_w_calls, row_w_v2 / row_w_calls, row_w_calls);
        }
    }

    // Core-math GPU mutant suite across all 4 variants.
    try runCoopB256GpuMutants(allocator, &ctx, &arena, row_s1, row_s1_sw, row_s2_32, row_s2_64);
    try verifyStage2Det5NanPreserved(allocator, &ctx, &arena);

    if (run_timing) {
        try speed_gate.finish(4, "PR10-COOP-B256");
    } else {
        std.debug.print("[COOP-B256-PARITY] PASS 4/4 served rows (L157, L315, L187, L213), 8/8 recorded + synthetic boundaries + 4/4 GPU mutants + NaN guard (0-ULP)\n", .{});
    }
}

/// Proves Stage 2 det5 does NOT swallow a single-lane NaN via `metal::max(NaN, finite)`
/// when sibling columns `(col + 32, +64, +96)` are finite (under served `.mlx_safe`).
fn verifyStage2Det5NanPreserved(
    allocator: std.mem.Allocator,
    ctx: *qs.Context,
    arena: *qs.Arena,
) !void {
    const m: u32 = 32;
    const e: u32 = 4;
    const tp: u32 = m * TOPK;
    const mt: u32 = 8;

    for ([_]coop.Stage2BmVariant{ .bm32, .bm64 }) |variant| {
        try arena.reset();
        const act_q = try arena.allocTensor(&.{ tp, INTER_DIM }, .int8);
        const w_dn = try arena.allocTensor(&.{ e, K_DIM, INTER_DIM }, .int8);
        const act_s = try arena.allocTensor(&.{ S2_KG, tp }, .float32);
        const ws_dn = try arena.allocTensor(&.{ e, K_DIM, S2_KG }, .float32);
        const tiles = try arena.allocTensor(&.{ mt, 4 }, .uint32);
        const tcount = try arena.allocTensor(&.{1}, .uint32);
        const rmap_tmp = try allocator.alloc(u32, tp);
        defer allocator.free(rmap_tmp);
        const order = try arena.allocTensor(&.{tp}, .uint32);
        const scores = try arena.allocTensor(&.{tp}, .bfloat16);
        const y_v2 = try allocGuardedTensor(arena, &.{ m, K_DIM }, .int32, true);
        const oi_v2 = try allocGuardedTensor(arena, &.{S2_MAX_OVF}, .uint32, true);
        const ov_v2 = try allocGuardedTensor(arena, &.{S2_MAX_OVF}, .int32, true);
        const oc_v2 = try allocGuardedTensor(arena, &.{1}, .uint32, true);

        fillI8(act_q.hostSlice(i8).?, 0x8100);
        fillI8(w_dn.hostSlice(i8).?, 0x8200);
        fillScales(act_s.hostSlice(f32).?, 0x8300, 0.005);
        fillScales(ws_dn.hostSlice(f32).?, 0x8400, 0.005);
        for (scores.hostSlice(u16).?, 0..) |*sc, i| {
            sc.* = f32ToBf16Bits(0.125 + 0.01 * @as(f32, @floatFromInt(i % 8)));
        }
        _ = try fillCoopRouting(allocator, m, e, mt, tiles.hostSlice(u32).?, tcount.hostSlice(u32).?, rmap_tmp, order.hostSlice(u32).?, 0x8500);

        // Control: finite inputs must NOT set the NaN/overflow sentinel bit 0x80000000.
        zeroStage2Outputs(y_v2, oi_v2, ov_v2, oc_v2);
        _ = try dispatchStage2V2(ctx, variant, act_q, w_dn, act_s, ws_dn, tiles, tcount, order, scores, y_v2.view, oi_v2.view, ov_v2.view, oc_v2.view, false);
        try std.testing.expectEqual(@as(u32, 0), oc_v2.view.hostSlice(u32).?[0] & 0x8000_0000);

        // Single-lane NaN on col=0 of expert 0 while sibling cols (32, 64, 96) stay finite:
        // MUST trip the NaN/overflow sentinel bit 0x80000000 (not swallowed by metal::max).
        ws_dn.hostSlice(f32).?[0] = std.math.nan(f32);
        zeroStage2Outputs(y_v2, oi_v2, ov_v2, oc_v2);
        _ = try dispatchStage2V2(ctx, variant, act_q, w_dn, act_s, ws_dn, tiles, tcount, order, scores, y_v2.view, oi_v2.view, ov_v2.view, oc_v2.view, false);
        try std.testing.expect((oc_v2.view.hostSlice(u32).?[0] & 0x8000_0000) != 0);
    }
    std.debug.print("[COOP-B256-NAN] PASS single-lane NaN preserved (0x80000000 set) for bm32 & bm64 under served mlx_safe\n", .{});
}
