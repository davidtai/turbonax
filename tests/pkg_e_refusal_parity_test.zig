// SPDX-License-Identifier: Apache-2.0
//! Package E v1-vs-v2 Refusal Parity Host Test (`tests/pkg_e_refusal_parity_test.zig`).
//!
//! Runs v1's refusal functions (`src/v1_refusal.zig`, shared verbatim with `src/`)
//! and v2's `op_contract.validate()` over identical boundary shape grids (at, just
//! under, and just over each limit) across all 5 Package E families, using the
//! shared helper `groups/common/refusal_grid.zig`.

const std = @import("std");
const qs = @import("quicksilver");
const oc = qs.op_contract;
const v1 = @import("v1_refusal");
const bf64 = @import("w8a8_block_f64");
const rg = @import("refusal_grid");

const nax_bf16 = @import("turbonax_nax_bf16");
const hc = @import("turbonax_hc");
const quant = @import("turbonax_quant");
const dense_int8 = @import("turbonax_dense_int8");
const nax_int8 = @import("turbonax_nax_int8");

fn toOcDt(dt: v1.DType) oc.DType {
    return switch (dt) {
        .bfloat16 => .bfloat16,
        .float16 => .float16,
        .float32 => .float32,
        .int8 => .int8,
        .uint8 => .uint8,
        .int32 => .int32,
        .uint32 => .uint32,
        .other => unreachable,
    };
}

fn makeFacts(shape: []const i32, dt: v1.DType, handle: usize) oc.ArgFacts {
    var dims: [oc.MAX_DIMS]i32 = @splat(0);
    var strides: [oc.MAX_DIMS]i64 = @splat(0);
    for (shape, 0..) |d, i| dims[i] = d;
    if (shape.len > 0) {
        strides[shape.len - 1] = 1;
        var i: usize = shape.len - 1;
        while (i > 0) : (i -= 1) {
            const next_d: i64 = if (shape[i] > 0) shape[i] else 1;
            strides[i - 1] = strides[i] * next_d;
        }
    }
    return .{
        .dtype = toOcDt(dt),
        .ndim = @intCast(shape.len),
        .shape = dims,
        .strides = strides,
        .buffer_id = handle,
        .byte_offset = 0,
    };
}

fn mkCase(name: []const u8, v1_why: ?[]const u8, v2_res: anytype) rg.GridOutcome {
    const v2_ok = if (v2_res) |_| true else |_| false;
    return .{ .name = name, .v1_ok = (v1_why == null), .v2_ok = v2_ok };
}

// =============================================================================
// Family 1: BF16 MoE Decode (`bf16_moe.zig` vs `bf16_moe_decode.zig`)
// =============================================================================
test "refusal-parity: family 1 bf16_moe S1 & S2 boundary grid" {
    const bm = nax_bf16.bf16_moe_decode;
    var cases: [16]rg.GridOutcome = undefined;
    var n: usize = 0;

    // S1: K at/under/over 256 multiple, inter=1/0, inds u32/i32/i8
    const s1_specs = [_]struct { name: []const u8, m: i32, k: i32, inter: i32, topk: i32, ind_dt: v1.DType }{
        .{ .name = "s1_k256_ok", .m = 1, .k = 256, .inter = 1, .topk = 1, .ind_dt = .uint32 },
        .{ .name = "s1_k255_under", .m = 1, .k = 255, .inter = 8, .topk = 2, .ind_dt = .uint32 },
        .{ .name = "s1_k257_over", .m = 1, .k = 257, .inter = 8, .topk = 2, .ind_dt = .uint32 },
        .{ .name = "s1_k512_i32_ok", .m = 2, .k = 512, .inter = 261, .topk = 4, .ind_dt = .int32 },
        .{ .name = "s1_inter0_under", .m = 1, .k = 256, .inter = 0, .topk = 2, .ind_dt = .uint32 },
        .{ .name = "s1_ind_i8_bad", .m = 1, .k = 256, .inter = 8, .topk = 2, .ind_dt = .int8 },
    };
    for (s1_specs) |s| {
        const x_sh = [_]i32{ s.m, s.k };
        const w_sh = [_]i32{ 4, s.inter * 2, s.k };
        const i_sh = [_]i32{ s.m, s.topk };
        const a_sh = [_]i32{ s.m * s.topk, s.inter };
        const v1_why = v1.refusalBf16MoeS1(
            .{ .shape = &x_sh, .dtype = .bfloat16 },
            .{ .shape = &w_sh, .dtype = .bfloat16 },
            .{ .shape = &i_sh, .dtype = s.ind_dt },
            s.m * s.topk,
            s.inter,
            s.k,
            s.topk,
        );
        const f: oc.Facts(bm.S1Arg) = .init(.{
            .x = makeFacts(&x_sh, .bfloat16, 1),
            .w = makeFacts(&w_sh, .bfloat16, 2),
            .inds = makeFacts(&i_sh, s.ind_dt, 3),
            .act = makeFacts(&a_sh, .bfloat16, 4),
        });
        const v2_res = oc.validate(&bm.S1_CONTRACT, .metal, &f, .{
            .num_experts = 4,
            .inter = @intCast(@max(s.inter, 0)),
            .topk = @intCast(@max(s.topk, 0)),
        });
        cases[n] = mkCase(s.name, v1_why, v2_res);
        n += 1;
    }

    // S2: inter at/under/over 256 multiple, shared/gate pairing, k_out=1/0, topk=16/17
    const s2_specs = [_]struct { name: []const u8, m: i32, ko: i32, inter: i32, topk: i32, sh: bool, gt: bool, sc_dt: v1.DType }{
        .{ .name = "s2_inter256_ok", .m = 1, .ko = 1, .inter = 256, .topk = 16, .sh = false, .gt = false, .sc_dt = .float32 },
        .{ .name = "s2_topk17_ok", .m = 2, .ko = 64, .inter = 256, .topk = 17, .sh = true, .gt = true, .sc_dt = .bfloat16 },
        .{ .name = "s2_inter255_under", .m = 1, .ko = 64, .inter = 255, .topk = 4, .sh = false, .gt = false, .sc_dt = .float32 },
        .{ .name = "s2_inter257_over", .m = 1, .ko = 64, .inter = 257, .topk = 4, .sh = false, .gt = false, .sc_dt = .float32 },
        .{ .name = "s2_ko0_under", .m = 1, .ko = 0, .inter = 256, .topk = 4, .sh = false, .gt = false, .sc_dt = .float32 },
        .{ .name = "s2_half_shared_bad", .m = 1, .ko = 64, .inter = 256, .topk = 4, .sh = true, .gt = false, .sc_dt = .float32 },
        .{ .name = "s2_sc_i32_bad", .m = 1, .ko = 64, .inter = 256, .topk = 4, .sh = false, .gt = false, .sc_dt = .int32 },
    };
    for (s2_specs) |s| {
        const p = s.m * s.topk;
        const act_sh = [_]i32{ p, s.inter };
        const w_sh = [_]i32{ 20, s.ko, s.inter };
        const i_sh = [_]i32{p};
        const sc_sh = [_]i32{p};
        const sh_sh = [_]i32{ s.m, s.ko };
        const gt_sh = [_]i32{s.m};
        const v1_why = v1.refusalBf16MoeS2(
            .{ .shape = &act_sh, .dtype = .bfloat16 },
            .{ .shape = &w_sh, .dtype = .bfloat16 },
            .{ .shape = &i_sh, .dtype = .uint32 },
            .{ .shape = &sc_sh, .dtype = s.sc_dt },
            if (s.sh) .{ .shape = &sh_sh, .dtype = .bfloat16 } else null,
            if (s.gt) .{ .shape = &gt_sh, .dtype = .float16 } else null,
            s.m,
            s.ko,
            s.inter,
            s.topk,
        );
        const f: oc.Facts(bm.S2Arg) = .init(.{
            .act = makeFacts(&act_sh, .bfloat16, 1),
            .w_dn = makeFacts(&w_sh, .bfloat16, 2),
            .inds = makeFacts(&i_sh, .uint32, 3),
            .scores = makeFacts(&sc_sh, s.sc_dt, 4),
            .shared = if (s.sh) makeFacts(&sh_sh, .bfloat16, 5) else null,
            .gate = if (s.gt) makeFacts(&gt_sh, .float16, 6) else null,
            .out = makeFacts(&sh_sh, .bfloat16, 7),
        });
        const v2_res = oc.validate(&bm.S2_CONTRACT, .metal, &f, .{
            .num_experts = 20,
            .topk = @intCast(@max(s.topk, 0)),
        });
        cases[n] = mkCase(s.name, v1_why, v2_res);
        n += 1;
    }

    // Named stricter-alignment exception (Rule 2): v2 enforces 16B byte_offset alignment on x/w (`uint4` loads); v1 does not check byte_offset.
    {
        const x_sh = [_]i32{ 1, 256 };
        const w_sh = [_]i32{ 4, 16, 256 };
        const i_sh = [_]i32{ 1, 2 };
        const a_sh = [_]i32{ 2, 8 };
        var x_unaligned = makeFacts(&x_sh, .bfloat16, 1);
        x_unaligned.byte_offset = 2;
        const f: oc.Facts(bm.S1Arg) = .init(.{
            .x = x_unaligned,
            .w = makeFacts(&w_sh, .bfloat16, 2),
            .inds = makeFacts(&i_sh, .uint32, 3),
            .act = makeFacts(&a_sh, .bfloat16, 4),
        });
        const v1_why = v1.refusalBf16MoeS1(
            .{ .shape = &x_sh, .dtype = .bfloat16 },
            .{ .shape = &w_sh, .dtype = .bfloat16 },
            .{ .shape = &i_sh, .dtype = .uint32 },
            2,
            8,
            256,
            2,
        );
        cases[n] = mkCase("s1_unaligned_x_offset2", v1_why, oc.validate(&bm.S1_CONTRACT, .metal, &f, .{
            .num_experts = 4,
            .inter = 8,
            .topk = 2,
        }));
        n += 1;
    }

    const s1_exceptions = [_]rg.AllowedDiff{.{
        .name = "s1_unaligned_x_offset2",
        .v1_ok = true,
        .v2_ok = false,
        .reason = "v2 enforces 16-byte byte_offset alignment for uint4 device loads in bf16_moe S1",
    }};
    try rg.checkRefusalGrid(cases[0..n], &s1_exceptions);
}

// =============================================================================
// Family 2: PLE Extended (`ple.zig` vs `ple_ext.zig`)
// =============================================================================
test "refusal-parity: family 2 ple_ext boundary grid" {
    const pe = hc.ple_ext;
    var cases: [32]rg.GridOutcome = undefined;
    var n: usize = 0;

    // GateNorm unjoined: hc in {0,1,8,9}, hidden in {255,256,257,4096,4352}
    const gn_specs = [_]struct { name: []const u8, m: i32, hc: i32, h: i32 }{
        .{ .name = "gn_min_ok", .m = 1, .hc = 1, .h = 256 },
        .{ .name = "gn_max_ok", .m = 2, .hc = 8, .h = 4096 },
        .{ .name = "gn_hc0_under", .m = 1, .hc = 0, .h = 256 },
        .{ .name = "gn_hc9_over", .m = 1, .hc = 9, .h = 256 },
        .{ .name = "gn_h255_under", .m = 1, .hc = 4, .h = 255 },
        .{ .name = "gn_h257_bad", .m = 1, .hc = 4, .h = 257 },
        .{ .name = "gn_h4352_over", .m = 1, .hc = 4, .h = 4352 },
    };
    for (gn_specs) |s| {
        const c_tot = @max(s.hc, 1) * @max(s.h, 1);
        const v1_why = v1.refusalPleGateNorm(s.m, s.hc, s.h);
        const f: oc.Facts(pe.GnSepArg) = .init(.{
            .key_in = makeFacts(&.{ s.m, c_tot }, .bfloat16, 1),
            .val_in = makeFacts(&.{ s.m, @max(s.h, 1) }, .bfloat16, 2),
            .stream_in = makeFacts(&.{ s.m, c_tot }, .bfloat16, 3),
            .norm_key = makeFacts(&.{ @max(s.hc, 1), @max(s.h, 1) }, .bfloat16, 4),
            .norm_query = makeFacts(&.{ @max(s.hc, 1), @max(s.h, 1) }, .bfloat16, 5),
            .norm_conv = makeFacts(&.{ @max(s.hc, 1), @max(s.h, 1) }, .bfloat16, 6),
            .gv = makeFacts(&.{ s.m, c_tot }, .bfloat16, 7),
            .gvn = makeFacts(&.{ s.m, c_tot }, .bfloat16, 8),
        });
        const v2_res = oc.validate(&pe.GN_SEP_CONTRACT, .metal, &f, .{
            .hc = @intCast(@max(s.hc, 0)),
            .hidden = @intCast(@max(s.h, 0)),
            .eps = 1e-6,
        });
        cases[n] = mkCase(s.name, v1_why, v2_res);
        n += 1;
    }

    // C2 OutOnly: k_size in {0,1,8,9}, c_tot in {3,4,5}, fork_tree seq_len in {4,5}
    const c2_specs = [_]struct { name: []const u8, b: i32, s: i32, c: i32, k: i32, d: i32, fork: bool }{
        .{ .name = "c2_k1_ok", .b = 2, .s = 4, .c = 4, .k = 1, .d = 1, .fork = true },
        .{ .name = "c2_k8_ok", .b = 2, .s = 5, .c = 16, .k = 8, .d = 2, .fork = false },
        .{ .name = "c2_k0_under", .b = 2, .s = 4, .c = 16, .k = 0, .d = 1, .fork = false },
        .{ .name = "c2_k9_over", .b = 2, .s = 4, .c = 16, .k = 9, .d = 1, .fork = false },
        .{ .name = "c2_c3_under", .b = 2, .s = 4, .c = 3, .k = 4, .d = 1, .fork = false },
        .{ .name = "c2_c5_bad", .b = 2, .s = 4, .c = 5, .k = 4, .d = 1, .fork = false },
        .{ .name = "c2_fork_s5_over", .b = 2, .s = 5, .c = 16, .k = 4, .d = 1, .fork = true },
    };
    for (c2_specs) |s| {
        const lm_sh = [_]i32{s.b};
        const v1_why = v1.refusalPleDilatedConvOutOnly(
            s.b,
            s.s,
            s.c,
            s.k,
            s.d,
            null,
            if (s.fork) .{ .shape = &lm_sh, .dtype = .int32 } else null,
        );
        const f: oc.Facts(pe.C2Arg) = .init(.{
            .prev_state = null,
            .gvn = makeFacts(&.{ s.b, s.s, @max(s.c, 1) }, .bfloat16, 1),
            .gv = makeFacts(&.{ s.b, s.s, @max(s.c, 1) }, .bfloat16, 2),
            .stream_in = makeFacts(&.{ s.b, s.s, @max(s.c, 1) }, .bfloat16, 3),
            .conv_w = makeFacts(&.{ @max(s.c, 1), @max(s.k, 1) }, .bfloat16, 4),
            .row_map = null,
            .lane_modes = if (s.fork) makeFacts(&lm_sh, .int32, 5) else null,
            .out = makeFacts(&.{ s.b, s.s, @max(s.c, 1) }, .bfloat16, 6),
        });
        const v2_res = oc.validate(&pe.C2_CONTRACT, .metal, &f, .{
            .k_size = @intCast(@max(s.k, 0)),
            .dilation = @intCast(@max(s.d, 0)),
        });
        cases[n] = mkCase(s.name, v1_why, v2_res);
        n += 1;
    }

    // C4 V2: k_size in {1,2,8,9}, seq_len vs state_len=(k-1)*d
    const c4_specs = [_]struct { name: []const u8, s: i32, c: i32, k: i32, d: i32 }{
        .{ .name = "c4_k2_at_sl_ok", .s = 3, .c = 4, .k = 2, .d = 3 },
        .{ .name = "c4_k8_at_sl_ok", .s = 14, .c = 16, .k = 8, .d = 2 },
        .{ .name = "c4_k1_under", .s = 4, .c = 16, .k = 1, .d = 1 },
        .{ .name = "c4_k9_over", .s = 20, .c = 16, .k = 9, .d = 1 },
        .{ .name = "c4_s_under_sl", .s = 8, .c = 16, .k = 4, .d = 3 },
    };
    for (c4_specs) |s| {
        const sl = @max((s.k - 1) * s.d, 1);
        const v1_why = v1.refusalPleDilatedConvV2(2, s.s, s.c, s.k, s.d);
        const f: oc.Facts(pe.C4Arg) = .init(.{
            .prev_state = null,
            .gvn = makeFacts(&.{ 2, s.s, s.c }, .bfloat16, 1),
            .stream_gv = makeFacts(&.{ 2, s.s, s.c }, .bfloat16, 2),
            .conv_w = makeFacts(&.{ s.c, @max(s.k, 1) }, .bfloat16, 3),
            .out = makeFacts(&.{ 2, s.s, s.c }, .bfloat16, 4),
            .new_state = makeFacts(&.{ 2, sl, s.c }, .bfloat16, 5),
        });
        const v2_res = oc.validate(&pe.C4_CONTRACT, .metal, &f, .{
            .k_size = @intCast(@max(s.k, 0)),
            .dilation = @intCast(@max(s.d, 0)),
        });
        cases[n] = mkCase(s.name, v1_why, v2_res);
        n += 1;
    }

    // C6 CommitBatch: state_cap in 1..256, state_len in 1..64, batch <= state_cap, state_cap == batch when row_map is null, c_tot % 4 == 0
    const c6_specs = [_]struct { name: []const u8, b: i32, scap: i32, sl: i32, c: i32, w: i32, mapped: bool }{
        .{ .name = "c6_nomap_eq_ok", .b = 2, .scap = 2, .sl = 6, .c = 4, .w = 4, .mapped = false },
        .{ .name = "c6_map_gt_ok", .b = 2, .scap = 8, .sl = 6, .c = 16, .w = 4, .mapped = true },
        .{ .name = "c6_scap256_sl64_ok", .b = 2, .scap = 256, .sl = 64, .c = 16, .w = 4, .mapped = true },
        .{ .name = "c6_scap257_over", .b = 2, .scap = 257, .sl = 6, .c = 16, .w = 4, .mapped = true },
        .{ .name = "c6_sl65_over", .b = 2, .scap = 8, .sl = 65, .c = 16, .w = 4, .mapped = true },
        .{ .name = "c6_b_gt_scap_bad", .b = 4, .scap = 2, .sl = 6, .c = 16, .w = 4, .mapped = true },
        .{ .name = "c6_nomap_ne_bad", .b = 2, .scap = 4, .sl = 6, .c = 16, .w = 4, .mapped = false },
        .{ .name = "c6_c3_bad", .b = 2, .scap = 2, .sl = 6, .c = 3, .w = 4, .mapped = false },
    };
    for (c6_specs) |s| {
        const rm_sh = [_]i32{s.b};
        const prev_sh = [_]i32{ s.scap, s.sl, s.c };
        const gvn_sh = [_]i32{ s.b, s.w, s.c };
        const pl_sh = [_]i32{s.b};
        const v1_why = v1.refusalPleCommitBatch(
            .{ .shape = &prev_sh, .dtype = .bfloat16 },
            .{ .shape = &gvn_sh, .dtype = .bfloat16 },
            .{ .shape = &pl_sh, .dtype = .int32 },
            if (s.mapped) .{ .shape = &rm_sh, .dtype = .int32 } else null,
            s.scap,
            s.sl,
            s.c,
        );
        const f: oc.Facts(pe.C6Arg) = .init(.{
            .prev_conv = makeFacts(&prev_sh, .bfloat16, 1),
            .gvn = makeFacts(&gvn_sh, .bfloat16, 2),
            .path_lens = makeFacts(&pl_sh, .int32, 3),
            .row_map = if (s.mapped) makeFacts(&rm_sh, .int32, 4) else null,
            .next_conv = makeFacts(&prev_sh, .bfloat16, 5),
        });
        cases[n] = mkCase(s.name, v1_why, oc.validate(&pe.C6_CONTRACT, .metal, &f, .{ .path_pack = false }));
        n += 1;
    }

    try rg.checkRefusalGrid(cases[0..n], &.{});
}

// =============================================================================
// Family 3: Quant (`root.zig`, `hint8_gemv.zig` vs `quant/pkg_e_dispatch.zig`)
// =============================================================================
test "refusal-parity: family 3 quant boundary grid" {
    const qd = quant.pkg_e_dispatch;
    var cases: [48]rg.GridOutcome = undefined;
    var n: usize = 0;

    // SmallM RF: M in {0,1,64,65}, K in {255,256,257,65536,65792}, dt in {bf16,f32,f16}
    const srf_specs = [_]struct { name: []const u8, m: i32, k: i32, dt: v1.DType }{
        .{ .name = "srf_m1_k256_ok", .m = 1, .k = 256, .dt = .bfloat16 },
        .{ .name = "srf_m64_k65536_ok", .m = 64, .k = 65536, .dt = .float32 },
        .{ .name = "srf_m0_under", .m = 0, .k = 256, .dt = .bfloat16 },
        .{ .name = "srf_m65_over", .m = 65, .k = 256, .dt = .bfloat16 },
        .{ .name = "srf_k255_under", .m = 1, .k = 255, .dt = .bfloat16 },
        .{ .name = "srf_k257_bad", .m = 1, .k = 257, .dt = .bfloat16 },
        .{ .name = "srf_k65792_over", .m = 1, .k = 65792, .dt = .bfloat16 },
        .{ .name = "srf_f16_bad", .m = 1, .k = 256, .dt = .float16 },
    };
    for (srf_specs) |s| {
        const x_sh = [_]i32{ s.m, s.k };
        const v1_why = v1.refusalQuantActSmallM(.{ .shape = &x_sh, .dtype = s.dt });
        const f: oc.Facts(qd.SmallMRfArg) = .init(.{
            .x = makeFacts(&x_sh, s.dt, 1),
            .q = makeFacts(&x_sh, .int8, 2),
            .s = makeFacts(&.{@max(s.m, 1)}, .float32, 3),
        });
        cases[n] = mkCase(s.name, v1_why, oc.validate(&qd.SMALLM_RF_CONTRACT, .metal, &f, {}));
        n += 1;
    }

    // SmallM B256: M at 64 (ok) and 65 (over, matches v1 refusalQuantActSmallM)
    for ([_]struct { name: []const u8, m: i32 }{
        .{ .name = "sb256_m64_ok", .m = 64 },
        .{ .name = "sb256_m65_over", .m = 65 },
    }) |s| {
        const x_sh = [_]i32{ s.m, 512 };
        const v1_why = v1.refusalQuantActSmallM(.{ .shape = &x_sh, .dtype = .bfloat16 });
        const f: oc.Facts(qd.SmallMRfArg) = .init(.{
            .x = makeFacts(&x_sh, .bfloat16, 1),
            .q = makeFacts(&x_sh, .int8, 2),
            .s = makeFacts(&.{ s.m, 2 }, .float32, 3),
        });
        cases[n] = mkCase(s.name, v1_why, oc.validate(&qd.SMALLM_B256_CONTRACT, .metal, &f, {}));
        n += 1;
    }

    // QuantGeneral: K in {32,63,64,96,65536,65600}, H in {0,2,16,32,64,256,512}, B in {0,32,64,256}, dt in {bf16,f32,f16}
    const qg_specs = [_]struct { name: []const u8, m: i32, k: i32, h: u32, b: u32, dt: v1.DType }{
        .{ .name = "qg_k64_h64_b64_ok", .m = 2, .k = 64, .h = 64, .b = 64, .dt = .bfloat16 },
        .{ .name = "qg_k256_h0_b256_ok", .m = 2, .k = 256, .h = 0, .b = 256, .dt = .float32 },
        .{ .name = "qg_k65536_h256_row_ok", .m = 1, .k = 65536, .h = 256, .b = 0, .dt = .bfloat16 },
        .{ .name = "qg_k32_h0_b0_under", .m = 1, .k = 32, .h = 0, .b = 0, .dt = .bfloat16 },
        .{ .name = "qg_k96_h0_b0_not64", .m = 1, .k = 96, .h = 0, .b = 0, .dt = .bfloat16 },
        .{ .name = "qg_k32_h32_b32_under", .m = 1, .k = 32, .h = 32, .b = 32, .dt = .bfloat16 },
        .{ .name = "qg_k96_h32_b32_not64", .m = 1, .k = 96, .h = 32, .b = 32, .dt = .bfloat16 },
        .{ .name = "qg_k64_h32_b32_ok", .m = 1, .k = 64, .h = 32, .b = 32, .dt = .bfloat16 },
        .{ .name = "qg_h2_k64_ok", .m = 1, .k = 64, .h = 2, .b = 0, .dt = .bfloat16 },
        .{ .name = "qg_h16_k64_ok", .m = 1, .k = 64, .h = 16, .b = 32, .dt = .bfloat16 },
        .{ .name = "qg_k63_under", .m = 1, .k = 63, .h = 0, .b = 0, .dt = .bfloat16 },
        .{ .name = "qg_k65600_over", .m = 1, .k = 65600, .h = 256, .b = 256, .dt = .bfloat16 },
        .{ .name = "qg_h512_over", .m = 1, .k = 512, .h = 512, .b = 256, .dt = .bfloat16 },
        .{ .name = "qg_f16_bad", .m = 1, .k = 256, .h = 256, .b = 256, .dt = .float16 },
    };
    for (qg_specs) |s| {
        const x_sh = [_]i32{ s.m, s.k };
        const fmt: bf64.Format = .{
            .h = s.h,
            .scale = if (s.b == 0) .row else .block,
            .b = s.b,
            .wrow = false,
        };
        const v1_why = v1.refusalQuant(.{ .shape = &x_sh, .dtype = s.dt }, fmt);
        const s_sh: []const i32 = if (s.b == 0)
            &.{s.m}
        else
            &.{ @divTrunc(@max(s.k, @as(i32, @intCast(s.b))), @as(i32, @intCast(s.b))), s.m };
        const f: oc.Facts(qd.QuantGenArg) = .init(.{
            .x = makeFacts(&x_sh, s.dt, 1),
            .sgn = makeFacts(&.{@max(s.k, 1)}, .float32, 2),
            .q = makeFacts(&x_sh, .int8, 3),
            .s = makeFacts(s_sh, .float32, 4),
            .x_rot = null,
        });
        cases[n] = mkCase(s.name, v1_why, oc.validate(&qd.QUANT_GEN_CONTRACT, .metal, &f, .{
            .h_val = s.h,
            .b_val = s.b,
            .fast_mode = 0,
        }));
        n += 1;
    }

    // RotateHint8: h_blk in {32,64,128,256,512}, K in {63,64,65536,65600}
    const rot_specs = [_]struct { name: []const u8, m: i32, k: i32, h: i32, x_dt: v1.DType, o_dt: v1.DType }{
        .{ .name = "rot_h64_k64_ok", .m = 1, .k = 64, .h = 64, .x_dt = .float16, .o_dt = .bfloat16 },
        .{ .name = "rot_h256_k65536_ok", .m = 1, .k = 65536, .h = 256, .x_dt = .float32, .o_dt = .float16 },
        .{ .name = "rot_h32_under", .m = 1, .k = 64, .h = 32, .x_dt = .bfloat16, .o_dt = .bfloat16 },
        .{ .name = "rot_h512_over", .m = 1, .k = 512, .h = 512, .x_dt = .bfloat16, .o_dt = .bfloat16 },
        .{ .name = "rot_k63_under", .m = 1, .k = 63, .h = 64, .x_dt = .bfloat16, .o_dt = .bfloat16 },
        .{ .name = "rot_k65600_over", .m = 1, .k = 65600, .h = 64, .x_dt = .bfloat16, .o_dt = .bfloat16 },
    };
    for (rot_specs) |s| {
        const x_sh = [_]i32{ s.m, s.k };
        const v1_why = v1.refusalRotateHint8(.{ .shape = &x_sh, .dtype = s.x_dt }, s.h, s.o_dt);
        const f: oc.Facts(qd.RotGenArg) = .init(.{
            .x = makeFacts(&x_sh, s.x_dt, 1),
            .x_rot = makeFacts(&x_sh, s.o_dt, 2),
        });
        cases[n] = mkCase(s.name, v1_why, oc.validate(&qd.ROT_GEN_CONTRACT, .metal, &f, @intCast(s.h)));
        n += 1;
    }

    try rg.checkRefusalGrid(cases[0..n], &.{});
}

// =============================================================================
// Family 4: Dense-Int8 (incl. C1 det5 final-DN & C3 nsg=2 at 64x128!)
// =============================================================================
test "refusal-parity: family 4 dense_int8 boundary grid (incl. C1, C3 & item-3 tiles)" {
    const dd = dense_int8.pkg_e_dispatch;
    var cases: [72]rg.GridOutcome = undefined;
    var n: usize = 0;

    // 4a. FoldExt + DET5 final-DN (C1!): v1 requires fb=256, K=512, N=2048, M<=1048576, split=1, !wrow, bf16
    const det5_specs = [_]struct { name: []const u8, m: i32, n: i32, k: i32, fb: i32, wrow: bool, split: i32, out: v1.DType }{
        .{ .name = "det5_exact_v1_ok", .m = 64, .n = 2048, .k = 512, .fb = 256, .wrow = false, .split = 1, .out = .bfloat16 },
        .{ .name = "det5_m_at_1048576_ok", .m = 1_048_576, .n = 2048, .k = 512, .fb = 256, .wrow = false, .split = 1, .out = .bfloat16 },
        .{ .name = "det5_m_over_1048576_bad", .m = 1_048_577, .n = 2048, .k = 512, .fb = 256, .wrow = false, .split = 1, .out = .bfloat16 },
        .{ .name = "det5_c1_k256_bad", .m = 64, .n = 2048, .k = 256, .fb = 256, .wrow = false, .split = 1, .out = .bfloat16 },
        .{ .name = "det5_c1_k768_bad", .m = 64, .n = 2048, .k = 768, .fb = 256, .wrow = false, .split = 1, .out = .bfloat16 },
        .{ .name = "det5_c1_n1024_bad", .m = 64, .n = 1024, .k = 512, .fb = 256, .wrow = false, .split = 1, .out = .bfloat16 },
        .{ .name = "det5_c1_n4096_bad", .m = 64, .n = 4096, .k = 512, .fb = 256, .wrow = false, .split = 1, .out = .bfloat16 },
        .{ .name = "det5_c1_fb128_bad", .m = 64, .n = 2048, .k = 512, .fb = 128, .wrow = false, .split = 1, .out = .bfloat16 },
        .{ .name = "det5_c1_wrow_bad", .m = 64, .n = 2048, .k = 512, .fb = 256, .wrow = true, .split = 1, .out = .bfloat16 },
        .{ .name = "det5_c1_split2_bad", .m = 64, .n = 2048, .k = 512, .fb = 256, .wrow = false, .split = 2, .out = .bfloat16 },
        .{ .name = "det5_c1_f16_bad", .m = 64, .n = 2048, .k = 512, .fb = 256, .wrow = false, .split = 1, .out = .float16 },
    };
    for (det5_specs) |s| {
        const nb = @divExact(s.k, s.fb);
        const x_sh = [_]i32{ s.m, s.k };
        const w_sh = [_]i32{ s.n, s.k };
        const xs_sh = [_]i32{ nb, s.m };
        const ws_sh_2 = [_]i32{ nb, s.n };
        const ws_sh_1 = [_]i32{s.n};
        const ws_sh: []const i32 = if (s.wrow) &ws_sh_1 else &ws_sh_2;
        const y_sh = [_]i32{ s.m * s.split, s.n };
        const acc_sh = [_]i32{ s.m, s.n };
        const k524 = [_]i32{524288};
        const b4096 = [_]i32{4096};
        const s1 = [_]i32{1};
        const gm = [_]i32{s.m};

        const cfg: v1.GemmConfig = .{
            .mode = 2,
            .fold = 1,
            .fb = s.fb,
            .wrow = s.wrow,
            .bm = 64,
            .bn = 128,
            .nsg = 8,
            .swz = 2,
            .two = false,
            .split = s.split,
        };
        const v1_why = v1.refusalBlockWithFinalDn(
            cfg,
            .{ .shape = &x_sh, .dtype = .int8 },
            .{ .shape = &w_sh, .dtype = .int8 },
            .{ .shape = &xs_sh, .dtype = .float32 },
            .{ .shape = ws_sh, .dtype = .float32 },
            s.out,
            false,
            .{
                .y_acc = .{ .shape = &acc_sh, .dtype = .int32 },
                .ht_key = .{ .shape = &k524, .dtype = .uint32 },
                .ht_val = .{ .shape = &k524, .dtype = .int32 },
                .ovf_bloom = .{ .shape = &b4096, .dtype = .uint32 },
                .ht_stat = .{ .shape = &s1, .dtype = .uint32 },
                .gate = .{ .shape = &gm, .dtype = .bfloat16 },
            },
        );
        const f: oc.Facts(dd.FoldExtArg) = .init(.{
            .x = makeFacts(&x_sh, .int8, 1),
            .w = makeFacts(&w_sh, .int8, 2),
            .xs = makeFacts(&xs_sh, .float32, 3),
            .ws = makeFacts(ws_sh, .float32, 4),
            .y = makeFacts(&y_sh, s.out, 5),
            .dn_acc = makeFacts(&acc_sh, .int32, 6),
            .dn_keys = makeFacts(&k524, .uint32, 7),
            .dn_vals = makeFacts(&k524, .int32, 8),
            .dn_bloom = makeFacts(&b4096, .uint32, 9),
            .dn_stat = makeFacts(&s1, .uint32, 10),
            .dn_gate = makeFacts(&gm, .bfloat16, 11),
        });
        const v2_res = oc.validate(&dd.FOLD_EXT_CONTRACT, .metal, &f, .{
            .tile = .t64x128_sg8,
            .fb = @intCast(s.fb),
            .wrow = s.wrow,
            .swz = 2,
            .split = @intCast(s.split),
        });
        cases[n] = mkCase(s.name, v1_why, v2_res);
        n += 1;
    }

    // 4b. FoldSmem (mode 3): N % 64 == 0 (incl. half last tile 192), K in {64,65536,65600}, fb in {32,64,128,256}
    const smem_specs = [_]struct { name: []const u8, m: i32, n: i32, k: i32, fb: i32 }{
        .{ .name = "smem_n64_k64_ok", .m = 1, .n = 64, .k = 64, .fb = 64 },
        .{ .name = "smem_n192_half_ok", .m = 70, .n = 192, .k = 256, .fb = 32 },
        .{ .name = "smem_n63_under", .m = 8, .n = 63, .k = 256, .fb = 256 },
        .{ .name = "smem_n65_bad", .m = 8, .n = 65, .k = 256, .fb = 256 },
        .{ .name = "smem_k65600_over", .m = 1, .n = 128, .k = 65600, .fb = 64 },
    };
    for (smem_specs) |s| {
        const nb = @divTrunc(@max(s.k, s.fb), s.fb);
        const x_sh = [_]i32{ s.m, s.k };
        const w_sh = [_]i32{ s.n, s.k };
        const xs_sh = [_]i32{ nb, s.m };
        const ws_sh = [_]i32{ nb, s.n };
        const cfg: v1.GemmConfig = .{ .mode = 3, .fold = 1, .fb = s.fb, .wrow = false, .bm = 64, .bn = 128, .nsg = 8, .split = 1 };
        const v1_why = v1.refusalBlockWithFinalDn(
            cfg,
            .{ .shape = &x_sh, .dtype = .int8 },
            .{ .shape = &w_sh, .dtype = .int8 },
            .{ .shape = &xs_sh, .dtype = .float32 },
            .{ .shape = &ws_sh, .dtype = .float32 },
            .bfloat16,
            false,
            null,
        );
        const f: oc.Facts(dd.FoldSmemArg) = .init(.{
            .x = makeFacts(&x_sh, .int8, 1),
            .w = makeFacts(&w_sh, .int8, 2),
            .xs = makeFacts(&xs_sh, .float32, 3),
            .ws = makeFacts(&ws_sh, .float32, 4),
            .y = makeFacts(&.{ s.m, s.n }, .bfloat16, 5),
        });
        cases[n] = mkCase(s.name, v1_why, oc.validate(&dd.FOLD_SMEM_CONTRACT, .metal, &f, .{
            .fb = @intCast(s.fb),
            .wrow = false,
        }));
        n += 1;
    }

    // 4c. NarrowExt (incl. C3: bm=64, bn=128, nsg=2 promoted to 4 as in v1!)
    const next_specs = [_]struct { name: []const u8, m: i32, n: i32, k: i32, bm: u32, bn: u32, nsg: u32 }{
        .{ .name = "narrow_16x128_sg2_ok", .m = 16, .n = 128, .k = 256, .bm = 16, .bn = 128, .nsg = 2 },
        .{ .name = "narrow_16x128_sg4_bad", .m = 16, .n = 128, .k = 256, .bm = 16, .bn = 128, .nsg = 4 },
        .{ .name = "narrow_c3_64x128_sg2_promote_ok", .m = 64, .n = 192, .k = 256, .bm = 64, .bn = 128, .nsg = 2 },
        .{ .name = "narrow_64x128_sg4_ok", .m = 64, .n = 192, .k = 256, .bm = 64, .bn = 128, .nsg = 4 },
        .{ .name = "narrow_m65_over", .m = 65, .n = 128, .k = 256, .bm = 64, .bn = 128, .nsg = 4 },
        .{ .name = "narrow_k255_under", .m = 4, .n = 64, .k = 255, .bm = 16, .bn = 64, .nsg = 4 },
        .{ .name = "narrow_16x128_n64_bad", .m = 4, .n = 64, .k = 256, .bm = 16, .bn = 128, .nsg = 2 },
    };
    for (next_specs) |s| {
        const x_sh = [_]i32{ s.m, s.k };
        const w_sh = [_]i32{ s.n, s.k };
        const xs_sh = [_]i32{s.m};
        const ws_sh = [_]i32{s.n};
        const v1_why = v1.refusalGemmI8NarrowWithOpts(
            .{ .shape = &x_sh, .dtype = .int8 },
            .{ .shape = &xs_sh, .dtype = .float32 },
            .{ .shape = &w_sh, .dtype = .int8 },
            .{ .shape = &ws_sh, .dtype = .float32 },
            .bfloat16,
            @intCast(s.bn),
            @intCast(s.nsg),
        );
        const f: oc.Facts(dd.NarrowExtArg) = .init(.{
            .xq = makeFacts(&x_sh, .int8, 1),
            .xs = makeFacts(&xs_sh, .float32, 2),
            .xq1 = null,
            .xs1 = null,
            .xq2 = null,
            .xs2 = null,
            .wq = makeFacts(&w_sh, .int8, 3),
            .ws = makeFacts(&ws_sh, .float32, 4),
            .y = makeFacts(&.{ s.m, s.n }, .bfloat16, 5),
        });
        cases[n] = mkCase(s.name, v1_why, oc.validate(&dd.NARROW_EXT_CONTRACT, .metal, &f, .{
            .bm = s.bm,
            .bn = s.bn,
            .nsg = s.nsg,
            .is_block = false,
        }));
        n += 1;
    }

    // 4d. NarrowFused: M in {0,1,16,17}, N in {63,64,65}, K in {255,256,65536,65792}
    const nf_specs = [_]struct { name: []const u8, m: i32, n: i32, k: i32 }{
        .{ .name = "nf_m1_n64_k256_ok", .m = 1, .n = 64, .k = 256 },
        .{ .name = "nf_m16_n128_k65536_ok", .m = 16, .n = 128, .k = 65536 },
        .{ .name = "nf_m17_over", .m = 17, .n = 64, .k = 256 },
        .{ .name = "nf_n63_under", .m = 1, .n = 63, .k = 256 },
        .{ .name = "nf_k255_under", .m = 1, .n = 64, .k = 255 },
        .{ .name = "nf_k65792_over", .m = 1, .n = 64, .k = 65792 },
    };
    for (nf_specs) |s| {
        const x_sh = [_]i32{ s.m, s.k };
        const w_sh = [_]i32{ s.n, s.k };
        const ws_sh = [_]i32{s.n};
        const v1_why = v1.refusalGemmI8NarrowFused(
            .{ .shape = &x_sh, .dtype = .bfloat16 },
            .{ .shape = &w_sh, .dtype = .int8 },
            .{ .shape = &ws_sh, .dtype = .float32 },
            .bfloat16,
        );
        const f: oc.Facts(dd.NarrowFusedArg) = .init(.{
            .x = makeFacts(&x_sh, .bfloat16, 1),
            .wq = makeFacts(&w_sh, .int8, 2),
            .ws = makeFacts(&ws_sh, .float32, 3),
            .y = makeFacts(&.{ s.m, s.n }, .bfloat16, 4),
        });
        cases[n] = mkCase(s.name, v1_why, oc.validate(&dd.NARROW_FUSED_CONTRACT, .metal, &f, {}));
        n += 1;
    }

    // 4e. GemmMode01 (mode 0/1, INT8 & BF16, K at/under/over 64..65536, split divisibility + item-3 tiles)
    const m01_specs = [_]struct { name: []const u8, is_i8: bool, mode: u8, tile: dd.GemmMode01Tile, bm: i32, bn: i32, nsg: i32, m: i32, n: i32, k: i32, split: u32, swz: u32 }{
        .{ .name = "m01_i8_k64_ok", .is_i8 = true, .mode = 0, .tile = .t64x128_sg4, .bm = 64, .bn = 128, .nsg = 4, .m = 4, .n = 64, .k = 64, .split = 1, .swz = 0 },
        .{ .name = "m01_bf16_k65536_ok", .is_i8 = false, .mode = 1, .tile = .t64x128_sg4, .bm = 64, .bn = 128, .nsg = 4, .m = 4, .n = 64, .k = 65536, .split = 2, .swz = 4 },
        .{ .name = "m01_k63_under", .is_i8 = true, .mode = 0, .tile = .t64x128_sg4, .bm = 64, .bn = 128, .nsg = 4, .m = 4, .n = 64, .k = 63, .split = 1, .swz = 0 },
        .{ .name = "m01_k65600_over", .is_i8 = false, .mode = 0, .tile = .t64x128_sg4, .bm = 64, .bn = 128, .nsg = 4, .m = 4, .n = 64, .k = 65600, .split = 1, .swz = 0 },
        .{ .name = "m01_split_bad_kl", .is_i8 = false, .mode = 1, .tile = .t64x128_sg4, .bm = 64, .bn = 128, .nsg = 4, .m = 4, .n = 64, .k = 192, .split = 2, .swz = 0 },
        // Item-3 tiles: BF16 32x32/sg4 router_small_m (K=2304, split=9 ok & split=8 bad) + INT8 32x128..256x128/128x256
        .{ .name = "m01_bf16_32x32_split9_ok", .is_i8 = false, .mode = 0, .tile = .t32x32_sg4, .bm = 32, .bn = 32, .nsg = 4, .m = 8, .n = 128, .k = 2304, .split = 9, .swz = 0 },
        .{ .name = "m01_bf16_32x32_split8_bad_kl", .is_i8 = false, .mode = 0, .tile = .t32x32_sg4, .bm = 32, .bn = 32, .nsg = 4, .m = 8, .n = 128, .k = 2304, .split = 8, .swz = 0 },
        .{ .name = "m01_i8_32x128_sg4_ok", .is_i8 = true, .mode = 1, .tile = .t32x128_sg4, .bm = 32, .bn = 128, .nsg = 4, .m = 33, .n = 128, .k = 512, .split = 2, .swz = 2 },
        .{ .name = "m01_i8_64x128_sg8_ok", .is_i8 = true, .mode = 0, .tile = .t64x128_sg8, .bm = 64, .bn = 128, .nsg = 8, .m = 64, .n = 128, .k = 256, .split = 1, .swz = 2 },
        .{ .name = "m01_i8_128x128_sg8_ok", .is_i8 = true, .mode = 1, .tile = .t128x128_sg8, .bm = 128, .bn = 128, .nsg = 8, .m = 129, .n = 256, .k = 512, .split = 1, .swz = 4 },
        .{ .name = "m01_i8_256x64_sg8_ok", .is_i8 = true, .mode = 0, .tile = .t256x64_sg8, .bm = 256, .bn = 64, .nsg = 8, .m = 260, .n = 128, .k = 512, .split = 2, .swz = 2 },
        .{ .name = "m01_i8_256x128_sg16_ok", .is_i8 = true, .mode = 1, .tile = .t256x128_sg16, .bm = 256, .bn = 128, .nsg = 16, .m = 260, .n = 256, .k = 512, .split = 1, .swz = 2 },
        .{ .name = "m01_i8_128x256_sg16_ok", .is_i8 = true, .mode = 0, .tile = .t128x256_sg16, .bm = 128, .bn = 256, .nsg = 16, .m = 130, .n = 260, .k = 512, .split = 2, .swz = 2 },
    };
    for (m01_specs) |s| {
        const x_sh = [_]i32{ s.m, s.k };
        const w_sh = [_]i32{ s.n, s.k };
        const xs_sh = [_]i32{s.m};
        const ws_sh = [_]i32{s.n};
        const y_sh = [_]i32{ s.m * @as(i32, @intCast(s.split)), s.n };
        const in_dt: v1.DType = if (s.is_i8) .int8 else .bfloat16;
        const y_dt: v1.DType = if (s.split > 1) (if (s.is_i8) .int32 else .float32) else .bfloat16;
        const cfg: v1.GemmConfig = .{ .mode = s.mode, .fold = 0, .bm = s.bm, .bn = s.bn, .nsg = s.nsg, .bk = 64, .swz = @intCast(s.swz), .split = @intCast(s.split) };
        const v1_why = v1.refusalGemmMode01(
            if (s.is_i8) .int8 else .bf16,
            cfg,
            .{ .shape = &x_sh, .dtype = in_dt },
            .{ .shape = &w_sh, .dtype = in_dt },
            if (s.is_i8) .{ .shape = &xs_sh, .dtype = .float32 } else null,
            if (s.is_i8) .{ .shape = &ws_sh, .dtype = .float32 } else null,
            .bfloat16,
            false,
        );
        const f: oc.Facts(dd.GemmMode01Arg) = .init(.{
            .x = makeFacts(&x_sh, in_dt, 1),
            .w = makeFacts(&w_sh, in_dt, 2),
            .xs = if (s.is_i8 and s.split == 1) makeFacts(&xs_sh, .float32, 3) else null,
            .ws = if (s.is_i8 and s.split == 1) makeFacts(&ws_sh, .float32, 4) else null,
            .y = makeFacts(&y_sh, y_dt, 5),
        });
        cases[n] = mkCase(s.name, v1_why, oc.validate(&dd.GEMM_MODE01_CONTRACT, .metal, &f, .{
            .mode = s.mode,
            .tile = s.tile,
            .swz = s.swz,
            .split = s.split,
        }));
        n += 1;
    }

    // 4f. Item-3 FoldExt tiles (`32x32/sg4`, `32x64/sg4` split=4, `64x32/sg4` det5, `64x64/sg4`, `256x64/sg8`)
    const fext_item3_specs = [_]struct { name: []const u8, tile: dd.FoldExtTile, bm: i32, bn: i32, nsg: i32, m: i32, n_dim: i32, k: i32, fb: i32, wrow: bool, split: i32, swz: u32, det5: bool }{
        .{ .name = "fext_32x32_sg4_ok", .tile = .t32x32_sg4, .bm = 32, .bn = 32, .nsg = 4, .m = 33, .n_dim = 64, .k = 512, .fb = 64, .wrow = false, .split = 1, .swz = 2, .det5 = false },
        .{ .name = "fext_32x64_sg4_split4_ok", .tile = .t32x64_sg4, .bm = 32, .bn = 64, .nsg = 4, .m = 67, .n_dim = 128, .k = 1024, .fb = 256, .wrow = false, .split = 4, .swz = 0, .det5 = false },
        .{ .name = "fext_32x64_sg4_split4_bad_kl", .tile = .t32x64_sg4, .bm = 32, .bn = 64, .nsg = 4, .m = 67, .n_dim = 128, .k = 512, .fb = 256, .wrow = false, .split = 4, .swz = 0, .det5 = false },
        .{ .name = "fext_64x32_sg4_det5_ok", .tile = .t64x32_sg4, .bm = 64, .bn = 32, .nsg = 4, .m = 64, .n_dim = 2048, .k = 512, .fb = 256, .wrow = false, .split = 1, .swz = 2, .det5 = true },
        .{ .name = "fext_64x32_sg4_det5_n1024_bad", .tile = .t64x32_sg4, .bm = 64, .bn = 32, .nsg = 4, .m = 64, .n_dim = 1024, .k = 512, .fb = 256, .wrow = false, .split = 1, .swz = 2, .det5 = true },
        .{ .name = "fext_64x64_sg4_ok", .tile = .t64x64_sg4, .bm = 64, .bn = 64, .nsg = 4, .m = 67, .n_dim = 131, .k = 512, .fb = 128, .wrow = false, .split = 2, .swz = 2, .det5 = false },
        .{ .name = "fext_256x64_sg8_wrow_ok", .tile = .t256x64_sg8, .bm = 256, .bn = 64, .nsg = 8, .m = 263, .n_dim = 131, .k = 512, .fb = 64, .wrow = true, .split = 1, .swz = 2, .det5 = false },
    };
    for (fext_item3_specs) |s| {
        const nb = @divTrunc(@max(s.k, s.fb), s.fb);
        const x_sh = [_]i32{ s.m, s.k };
        const w_sh = [_]i32{ s.n_dim, s.k };
        const xs_sh = [_]i32{ nb, s.m };
        const ws_sh_2 = [_]i32{ nb, s.n_dim };
        const ws_sh_1 = [_]i32{s.n_dim};
        const ws_sh: []const i32 = if (s.wrow) &ws_sh_1 else &ws_sh_2;
        const y_sh = [_]i32{ s.m * s.split, s.n_dim };
        const y_dt: v1.DType = if (s.split > 1) .float32 else .bfloat16;
        const acc_sh = [_]i32{ s.m, s.n_dim };
        const k524 = [_]i32{524288};
        const b4096 = [_]i32{4096};
        const s1 = [_]i32{1};
        const gm = [_]i32{s.m};
        const cfg: v1.GemmConfig = .{
            .mode = 2,
            .fold = 1,
            .fb = s.fb,
            .wrow = s.wrow,
            .bm = s.bm,
            .bn = s.bn,
            .nsg = s.nsg,
            .swz = @intCast(s.swz),
            .two = false,
            .split = s.split,
        };
        const v1_why = v1.refusalBlockWithFinalDn(
            cfg,
            .{ .shape = &x_sh, .dtype = .int8 },
            .{ .shape = &w_sh, .dtype = .int8 },
            .{ .shape = &xs_sh, .dtype = .float32 },
            .{ .shape = ws_sh, .dtype = .float32 },
            .bfloat16,
            false,
            if (s.det5) .{
                .y_acc = .{ .shape = &acc_sh, .dtype = .int32 },
                .ht_key = .{ .shape = &k524, .dtype = .uint32 },
                .ht_val = .{ .shape = &k524, .dtype = .int32 },
                .ovf_bloom = .{ .shape = &b4096, .dtype = .uint32 },
                .ht_stat = .{ .shape = &s1, .dtype = .uint32 },
                .gate = .{ .shape = &gm, .dtype = .bfloat16 },
            } else null,
        );
        const f: oc.Facts(dd.FoldExtArg) = .init(.{
            .x = makeFacts(&x_sh, .int8, 1),
            .w = makeFacts(&w_sh, .int8, 2),
            .xs = makeFacts(&xs_sh, .float32, 3),
            .ws = makeFacts(ws_sh, .float32, 4),
            .y = makeFacts(&y_sh, y_dt, 5),
            .dn_acc = if (s.det5) makeFacts(&acc_sh, .int32, 6) else null,
            .dn_keys = if (s.det5) makeFacts(&k524, .uint32, 7) else null,
            .dn_vals = if (s.det5) makeFacts(&k524, .int32, 8) else null,
            .dn_bloom = if (s.det5) makeFacts(&b4096, .uint32, 9) else null,
            .dn_stat = if (s.det5) makeFacts(&s1, .uint32, 10) else null,
            .dn_gate = if (s.det5) makeFacts(&gm, .bfloat16, 11) else null,
        });
        cases[n] = mkCase(s.name, v1_why, oc.validate(&dd.FOLD_EXT_CONTRACT, .metal, &f, .{
            .tile = s.tile,
            .fb = @intCast(s.fb),
            .wrow = s.wrow,
            .swz = s.swz,
            .split = @intCast(s.split),
        }));
        n += 1;
    }

    try rg.checkRefusalGrid(cases[0..n], &.{});
}

// =============================================================================
// Family 5: NAX-Int8 (incl. C2 STEP 15 Pass 1 K >= 256 & K % 256 == 0!)
// =============================================================================
test "refusal-parity: family 5 nax_int8 boundary grid (incl. C2 & item-3 S15 SIMT GEMV)" {
    const pd = nax_int8.pkg_e_dispatch;
    var cases: [64]rg.GridOutcome = undefined;
    var n: usize = 0;

    // 5a. STEP 15 Pass 1 (C2!): v1 requires K >= 256 and K % 256 == 0, M in 1..128, topk_p1 in 1..16
    const s15_specs = [_]struct { name: []const u8, m: i32, vocab: i32, k: i32, tk: i32 }{
        .{ .name = "s15_m1_k256_ok", .m = 1, .vocab = 128, .k = 256, .tk = 4 },
        .{ .name = "s15_m128_k512_ok", .m = 128, .vocab = 200, .k = 512, .tk = 16 },
        .{ .name = "s15_m129_over", .m = 129, .vocab = 128, .k = 256, .tk = 4 },
        .{ .name = "s15_c2_k64_under", .m = 4, .vocab = 128, .k = 64, .tk = 4 },
        .{ .name = "s15_c2_k128_under", .m = 4, .vocab = 128, .k = 128, .tk = 4 },
        .{ .name = "s15_c2_k192_under", .m = 4, .vocab = 128, .k = 192, .tk = 4 },
        .{ .name = "s15_c2_k320_not256", .m = 4, .vocab = 128, .k = 320, .tk = 4 },
        .{ .name = "s15_tk17_over", .m = 4, .vocab = 128, .k = 256, .tk = 17 },
        .{ .name = "s15_vocab_over_n", .m = 4, .vocab = 129, .k = 256, .tk = 4 },
    };
    for (s15_specs) |s| {
        const n_rows: i32 = 200;
        const num_tgs: i32 = @divTrunc(s.vocab + 63, 64);
        const x_sh = [_]i32{ s.m, s.k };
        const wq_sh = [_]i32{ n_rows, @divTrunc(s.k, 4) };
        const ws_sh = [_]i32{ n_rows, @divTrunc(s.k, 64) };
        const mk_sh = [_]i32{s.vocab};
        const o_sh = [_]i32{ s.m, @max(num_tgs, 1), @max(s.tk, 1) };
        const v1_why = v1.refusalLmhS15Pass1(
            .{ .shape = &x_sh, .dtype = .float16 },
            .{ .shape = &wq_sh, .dtype = .uint8 },
            .{ .shape = &ws_sh, .dtype = .float16 },
            .{ .shape = &ws_sh, .dtype = .float16 },
            .bfloat16,
            s.vocab,
            s.tk,
        );
        const f: oc.Facts(pd.LmhS15Arg) = .init(.{
            .x_rot = makeFacts(&x_sh, .float16, 1),
            .wq_q2 = makeFacts(&wq_sh, .uint8, 2),
            .ws_q2 = makeFacts(&ws_sh, .float16, 3),
            .wb_q2 = makeFacts(&ws_sh, .float16, 4),
            .mask = makeFacts(&mk_sh, .uint8, 5),
            .out_v = makeFacts(&o_sh, .float32, 6),
            .out_i = makeFacts(&o_sh, .int32, 7),
            .out_max = null,
            .out_sum = null,
        });
        const v2_res = oc.validate(&pd.LMH_S15_CONTRACT, .metal, &f, .{
            .bn = 64,
            .need_lse = false,
            .vocab = @intCast(@max(s.vocab, 0)),
            .topk_p1 = @intCast(@max(s.tk, 0)),
            .has_mask = false,
            .logit_dt = .bfloat16,
            .softcap = 0.0,
        });
        cases[n] = mkCase(s.name, v1_why, v2_res);
        n += 1;
    }

    // 5b. STEP 8 I8SmallM: M in {1,16,17}, K in {255,256,65536,65792}, nsg in {1,2,4,8}
    const s8_specs = [_]struct { name: []const u8, m: i32, k: i32, nsg: i32 }{
        .{ .name = "s8_m1_k256_nsg2_ok", .m = 1, .k = 256, .nsg = 2 },
        .{ .name = "s8_m16_k65536_nsg4_ok", .m = 16, .k = 65536, .nsg = 4 },
        .{ .name = "s8_m17_over", .m = 17, .k = 256, .nsg = 4 },
        .{ .name = "s8_k255_under", .m = 1, .k = 255, .nsg = 4 },
        .{ .name = "s8_k65792_over", .m = 1, .k = 65792, .nsg = 4 },
        .{ .name = "s8_nsg1_bad", .m = 1, .k = 256, .nsg = 1 },
        .{ .name = "s8_nsg8_bad", .m = 1, .k = 256, .nsg = 8 },
    };
    for (s8_specs) |s| {
        const nb = @divTrunc(@max(s.k, 256), 256);
        const x_sh = [_]i32{ s.m, s.k };
        const xs_sh = [_]i32{ s.m, nb };
        const w_sh = [_]i32{ 64, s.k };
        const ws_sh = [_]i32{ nb, 64 };
        const v1_why = v1.refusalGemvI8B256SmallM(
            .{ .shape = &x_sh, .dtype = .int8 },
            .{ .shape = &xs_sh, .dtype = .float32 },
            .{ .shape = &w_sh, .dtype = .int8 },
            .{ .shape = &ws_sh, .dtype = .float32 },
            .bfloat16,
            s.nsg,
        );
        const f: oc.Facts(pd.S8Arg) = .init(.{
            .xq = makeFacts(&x_sh, .int8, 1),
            .xs = makeFacts(&xs_sh, .float32, 2),
            .wq = makeFacts(&w_sh, .int8, 3),
            .ws = makeFacts(&ws_sh, .float32, 4),
            .y = makeFacts(&.{ s.m, 64 }, .bfloat16, 5),
        });
        cases[n] = mkCase(s.name, v1_why, oc.validate(&pd.I8_SMALLM_S8_CONTRACT, .metal, &f, .{
            .nsg = @intCast(s.nsg),
        }));
        n += 1;
    }

    // 5c. STEP 11 SwigluRot: M in {1,4,5}, K=512/256, K_gu=1024/512
    const s11_specs = [_]struct { name: []const u8, m: i32, k: i32, k_gu: i32 }{
        .{ .name = "s11_m1_ok", .m = 1, .k = 512, .k_gu = 1024 },
        .{ .name = "s11_m4_ok", .m = 4, .k = 512, .k_gu = 1024 },
        .{ .name = "s11_m5_over", .m = 5, .k = 512, .k_gu = 1024 },
        .{ .name = "s11_k256_bad", .m = 1, .k = 256, .k_gu = 512 },
    };
    for (s11_specs) |s| {
        const x_sh = [_]i32{ s.m, s.k_gu };
        const w_sh = [_]i32{ 64, s.k };
        const ws_sh = [_]i32{ 2, 64 };
        const v1_why = v1.refusalSwigluRotS11(
            .{ .shape = &x_sh, .dtype = .bfloat16 },
            .{ .shape = &w_sh, .dtype = .int8 },
            .{ .shape = &ws_sh, .dtype = .float32 },
            .bfloat16,
        );
        const f: oc.Facts(pd.S11Arg) = .init(.{
            .x_gu = makeFacts(&x_sh, .bfloat16, 1),
            .wq = makeFacts(&w_sh, .int8, 2),
            .ws = makeFacts(&ws_sh, .float32, 3),
            .y = makeFacts(&.{ s.m, 64 }, .bfloat16, 4),
        });
        cases[n] = mkCase(s.name, v1_why, oc.validate(&pd.SWIGLU_ROT_S11_CONTRACT, .metal, &f, {}));
        n += 1;
    }

    // 5d. STEP 18 Q4Affine: M in {1,16,17}, K in {192,256,65536,65792}
    const s18_specs = [_]struct { name: []const u8, m: i32, k: i32 }{
        .{ .name = "s18_m1_k256_ok", .m = 1, .k = 256 },
        .{ .name = "s18_m16_k65536_ok", .m = 16, .k = 65536 },
        .{ .name = "s18_m17_over", .m = 17, .k = 256 },
        .{ .name = "s18_k192_under", .m = 1, .k = 192 },
        .{ .name = "s18_k65792_over", .m = 1, .k = 65792 },
    };
    for (s18_specs) |s| {
        const x_sh = [_]i32{ s.m, s.k };
        const w_sh = [_]i32{ 64, @divTrunc(s.k, 8) };
        const sb_sh = [_]i32{ 64, @divTrunc(s.k, 64) };
        const v1_why = v1.refusalQ4G64PreRotated(
            .{ .shape = &x_sh, .dtype = .bfloat16 },
            .{ .shape = &w_sh, .dtype = .uint32 },
            .{ .shape = &sb_sh, .dtype = .float16 },
            .{ .shape = &sb_sh, .dtype = .float16 },
            .bfloat16,
        );
        const f: oc.Facts(pd.S18Arg) = .init(.{
            .x_rot = makeFacts(&x_sh, .bfloat16, 1),
            .w = makeFacts(&w_sh, .uint32, 2),
            .scales = makeFacts(&sb_sh, .float16, 3),
            .biases = makeFacts(&sb_sh, .float16, 4),
            .y = makeFacts(&.{ s.m, 64 }, .bfloat16, 5),
        });
        cases[n] = mkCase(s.name, v1_why, oc.validate(&pd.Q4_AFFINE_S18_CONTRACT, .metal, &f, .{
            .stage_x = false,
            .sum64_tg = false,
        }));
        n += 1;
    }

    // 5e. STEP 2 GemvPreRotated (M in 1..16/17, K in 63/64/65536/65600, nsg in {2,4})
    const s2g_specs = [_]struct { name: []const u8, m: i32, k: i32, b_blk: u32, row: bool, nsg: u32 }{
        .{ .name = "s2g_m1_k64_row_ok", .m = 1, .k = 64, .b_blk = 64, .row = true, .nsg = 2 },
        .{ .name = "s2g_m16_k65536_blk_ok", .m = 16, .k = 65536, .b_blk = 256, .row = false, .nsg = 4 },
        .{ .name = "s2g_m17_over", .m = 17, .k = 256, .b_blk = 256, .row = true, .nsg = 4 },
        .{ .name = "s2g_k63_under", .m = 1, .k = 63, .b_blk = 64, .row = true, .nsg = 4 },
        .{ .name = "s2g_k65600_over", .m = 1, .k = 65600, .b_blk = 64, .row = true, .nsg = 4 },
    };
    for (s2g_specs) |s| {
        const x_sh = [_]i32{ s.m, s.k };
        const w_sh = [_]i32{ 64, s.k };
        const ws1 = [_]i32{64};
        const ws2 = [_]i32{ @divTrunc(@max(s.k, @as(i32, @intCast(s.b_blk))), @as(i32, @intCast(s.b_blk))), 64 };
        const ws_sh: []const i32 = if (s.row) &ws1 else &ws2;
        const v1_why = v1.refusalGemvPreRotatedNsg(
            .{ .shape = &x_sh, .dtype = .bfloat16 },
            .{ .shape = &w_sh, .dtype = .int8 },
            .{ .shape = ws_sh, .dtype = .float32 },
            .bfloat16,
            @intCast(s.nsg),
        );
        const f: oc.Facts(pd.GemvS2Arg) = .init(.{
            .x_rot = makeFacts(&x_sh, .bfloat16, 1),
            .wq = makeFacts(&w_sh, .int8, 2),
            .ws = makeFacts(ws_sh, .float32, 3),
            .y = makeFacts(&.{ s.m, 64 }, .bfloat16, 4),
        });
        cases[n] = mkCase(s.name, v1_why, oc.validate(&pd.GEMV_S2_CONTRACT, .metal, &f, .{
            .b_blk = s.b_blk,
            .is_row_mode = s.row,
            .nsg = s.nsg,
            .fast_mode = 0,
        }));
        n += 1;
    }

    // 5f. Item-3 STEP 15 Q2-G64 SIMT GEMV / WideGemv (`LMH_S15_GEMV_CONTRACT` vs `v1.refusalLmhS15Pass1Base`)
    const s15g_specs = [_]struct { name: []const u8, m: i32, vocab: i32, k: i32, tk: i32, sum64: bool, wide_reg_w: bool }{
        .{ .name = "s15g_m1_k256_ok", .m = 1, .vocab = 128, .k = 256, .tk = 4, .sum64 = false, .wide_reg_w = false },
        .{ .name = "s15g_m16_sum64_k2048_ok", .m = 16, .vocab = 200, .k = 2048, .tk = 32, .sum64 = true, .wide_reg_w = false },
        .{ .name = "s15g_m128_k4096_ok", .m = 128, .vocab = 200, .k = 4096, .tk = 16, .sum64 = false, .wide_reg_w = false },
        .{ .name = "s15g_m129_over", .m = 129, .vocab = 128, .k = 256, .tk = 4, .sum64 = false, .wide_reg_w = false },
        .{ .name = "s15g_k192_under", .m = 4, .vocab = 128, .k = 192, .tk = 4, .sum64 = false, .wide_reg_w = false },
        .{ .name = "s15g_sum64_k2304_over", .m = 4, .vocab = 128, .k = 2304, .tk = 4, .sum64 = true, .wide_reg_w = false },
        .{ .name = "s15g_tk33_over", .m = 4, .vocab = 128, .k = 256, .tk = 33, .sum64 = false, .wide_reg_w = false },
        .{ .name = "s15g_vocab_over_n", .m = 4, .vocab = 201, .k = 256, .tk = 4, .sum64 = false, .wide_reg_w = false },
        .{ .name = "s15g_wide_reg_w_m17_ok", .m = 17, .vocab = 128, .k = 2048, .tk = 8, .sum64 = true, .wide_reg_w = true },
    };
    for (s15g_specs) |s| {
        const n_rows: i32 = 200;
        const num_tgs: i32 = @divTrunc(s.vocab + 127, 128);
        const x_sh = [_]i32{ s.m, s.k };
        const wq_sh = [_]i32{ n_rows, @divTrunc(s.k, 4) };
        const ws_sh = [_]i32{ n_rows, @divTrunc(s.k, 64) };
        const mk_sh = [_]i32{s.vocab};
        const o_sh = [_]i32{ s.m, @max(num_tgs, 1), @max(s.tk, 1) };
        const v1_why = v1.refusalLmhS15Pass1Base(
            .{ .shape = &x_sh, .dtype = .float16 },
            .{ .shape = &wq_sh, .dtype = .uint8 },
            .{ .shape = &ws_sh, .dtype = .float16 },
            .{ .shape = &ws_sh, .dtype = .float16 },
            .bfloat16,
            s.vocab,
            s.tk,
            0,
            s.sum64,
        );
        const f: oc.Facts(pd.LmhS15GemvArg) = .init(.{
            .x_rot = makeFacts(&x_sh, .float16, 1),
            .wq_q2 = makeFacts(&wq_sh, .uint8, 2),
            .ws_q2 = makeFacts(&ws_sh, .float16, 3),
            .wb_q2 = makeFacts(&ws_sh, .float16, 4),
            .mask = makeFacts(&mk_sh, .uint8, 5),
            .out_v = makeFacts(&o_sh, .float32, 6),
            .out_i = makeFacts(&o_sh, .int32, 7),
            .out_max = null,
            .out_sum = null,
        });
        cases[n] = mkCase(s.name, v1_why, oc.validate(&pd.LMH_S15_GEMV_CONTRACT, .metal, &f, .{
            .need_lse = false,
            .sum64_tg = s.sum64,
            .wide_reg_w = s.wide_reg_w,
            .vocab = @intCast(@max(s.vocab, 0)),
            .topk_p1 = @intCast(@max(s.tk, 0)),
            .has_mask = false,
            .logit_dt = .bfloat16,
            .softcap = 0.0,
        }));
        n += 1;
    }

    try rg.checkRefusalGrid(cases[0..n], &.{});

    // Rule 3 (#79): verify the grid answers can be frozen deterministically from v1 (never by hand)
    // using shared `refusal_grid.writeFrozenTable`.
    var aw: std.Io.Writer.Allocating = .init(std.testing.allocator);
    defer aw.deinit();
    try rg.writeFrozenTable(&aw.writer, "PKG_E_FAMILY5_FROZEN", cases[0..n]);
    const rendered = aw.written();
    try std.testing.expect(std.mem.indexOf(u8, rendered, "s15_c2_k64_under") != null);
    try std.testing.expect(std.mem.indexOf(u8, rendered, ".v1_ok = false") != null);
    try std.testing.expect(std.mem.indexOf(u8, rendered, ".v1_ok = true") != null);
}
