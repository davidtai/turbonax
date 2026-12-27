// SPDX-License-Identifier: Apache-2.0
//! Host v1-vs-v2 refusal-parity grid suite for all 15 Package D validators:
//! - HC (5): `SMALLM_NORM_QUANT_CONTRACT` (HC21), `SMALLM_DOWN_SPLITK_F16_CONTRACT` (HC22),
//!   `SMALLM_SILU_QUANT_RF_F16_CONTRACT` (HC23), `NORM_ROT_DOWN_CONTRACT` (HC8),
//!   `SILU_ROT_UP_MIX2_CONTRACT` (HC3).
//! - MoE (6): `ADD_SHARED_CONTRACT` (L366), `GATHER_X_CONTRACT` (L368),
//!   `SWIGLU_QUANT_CONTRACT` (L370), `COOP_S1_PRE_CONTRACT` (L367),
//!   `REGDIR_S1_CONTRACT` (L277), `REGDIR_S2_CONTRACT` (L278).
//! - QSA (4): `QKV_PREP_BF16_CONTRACT` (L222), `SMALL_S_PARTS_CONTRACT` (L353),
//!   `TREE_DEC_PARTS_CONTRACT` (L275), `DENSE_CAUSAL_CONTRACT` (L760).
//!
//! Calls the extracted host-only v1 refusal functions in `src/pkg_d_v1_refusal.zig`
//! (delegated directly by `src/qwen4/hc.zig`, `src/w8a8/hint8_moe_fused.zig`,
//! `src/hint4l/moe.zig`, and `src/attention/qsa.zig`) against v2 `op_contract.validate()`
//! over identical boundary grids via the shared `groups/common/refusal_grid.zig` helper.

const std = @import("std");
const qs = @import("quicksilver");
const rg = @import("refusal_grid");
const v1 = @import("pkg_d_v1_refusal");
const hc = @import("turbonax_hc");
const nax_int8 = @import("turbonax_nax_int8");
const qsa = @import("turbonax_qsa");

const op_contract = qs.op_contract;
const DType = op_contract.DType;
const ArgFacts = op_contract.ArgFacts;
const GridOutcome = rg.GridOutcome;
const AllowedDiff = rg.AllowedDiff;

fn fakeFactsOff(shape: []const i32, dtype: DType, id: usize, byte_offset: usize) ArgFacts {
    var sh: [op_contract.MAX_DIMS]i32 = @splat(0);
    var st: [op_contract.MAX_DIMS]i64 = @splat(0);
    var stride: i64 = 1;
    var i: usize = shape.len;
    while (i > 0) {
        i -= 1;
        sh[i] = shape[i];
        st[i] = stride;
        stride *= @max(@as(i64, 1), @as(i64, shape[i]));
    }
    return .{
        .dtype = dtype,
        .ndim = @intCast(shape.len),
        .shape = sh,
        .strides = st,
        .buffer_id = id,
        .byte_offset = byte_offset,
    };
}

fn fakeFacts(shape: []const i32, dtype: DType, id: usize) ArgFacts {
    return fakeFactsOff(shape, dtype, id, 0);
}

fn okOf(res: anytype) bool {
    return if (res) |_| true else |_| false;
}

// ============================================================================
// 1. HC (5 Package D validators: HC21, HC22, HC23, HC8, HC3)
// ============================================================================

test "pkg-d-refusal-parity: HC21 smallm_norm_quant matches v1 refusal grid" {
    const lhc = hc.legacy_hc;
    {
        const Case = struct {
            name: []const u8,
            m: i32,
            hc_n: i32 = 4,
            hidden: i32 = 2048,
            off: usize = 0,
        };
        const cases = [_]Case{
            .{ .name = "hc21_m0_under", .m = 0 },
            .{ .name = "hc21_m1_at", .m = 1 },
            .{ .name = "hc21_m128_at", .m = 128 },
            .{ .name = "hc21_m512_tsv", .m = 512 },
            .{ .name = "hc21_m1024_at_cap", .m = 1024 },
            .{ .name = "hc21_m1025_over_cap", .m = 1025 },
            .{ .name = "hc21_hc3_pinned", .m = 32, .hc_n = 3 },
            .{ .name = "hc21_hc5_pinned", .m = 32, .hc_n = 5 },
            .{ .name = "hc21_hc9_over", .m = 32, .hc_n = 9 },
            .{ .name = "hc21_hid1792_pinned", .m = 32, .hidden = 1792 },
            .{ .name = "hc21_hid2304_pinned", .m = 32, .hidden = 2304 },
            .{ .name = "hc21_hid255_unaligned", .m = 32, .hidden = 255 },
            .{ .name = "hc21_misaligned_off2", .m = 32, .off = 2 },
        };
        var out: [cases.len]GridOutcome = undefined;
        for (cases, 0..) |c, i| {
            const k_dim: i32 = @max(@as(i32, 1), c.hc_n) * @max(@as(i32, 1), c.hidden);
            const nb: i32 = @max(@as(i32, 1), @divTrunc(k_dim, 256));
            const f = op_contract.Facts(lhc.SmallMNormQuantArg).init(.{
                .h_in = fakeFactsOff(&.{ c.m, c.hc_n, c.hidden }, .bfloat16, 1, c.off),
                .norm_w = fakeFacts(&.{ c.hc_n, c.hidden }, .bfloat16, 2),
                .inj_w = null,
                .prev_out = null,
                .prev_inj = null,
                .h_next = null,
                .inv_rms = fakeFacts(&.{ c.m, c.hc_n }, .float32, 3),
                .xq = fakeFacts(&.{ c.m, k_dim }, .int8, 4),
                .xs = fakeFacts(&.{ nb, c.m }, .float32, 5),
                .inj_part = null,
            });
            out[i] = .{
                .name = c.name,
                .v1_ok = v1.canUseHcSmallMNaxCore(c.hc_n, c.hidden, 256, c.m, 1024) and v1.hcSmallMNormQuantOk(c.hc_n, c.hidden, c.m),
                .v2_ok = okOf(op_contract.validate(&lhc.SMALLM_NORM_QUANT_CONTRACT, .metal, &f, {})),
            };
        }
        const allowed = [_]AllowedDiff{
            .{ .name = "hc21_hc3_pinned", .v1_ok = true, .v2_ok = false, .reason = "v2 pins HC=4 for Qwen4 served graph" },
            .{ .name = "hc21_hc5_pinned", .v1_ok = true, .v2_ok = false, .reason = "v2 pins HC=4 for Qwen4 served graph" },
            .{ .name = "hc21_hid1792_pinned", .v1_ok = true, .v2_ok = false, .reason = "v2 pins HIDDEN=2048 for Qwen4 served graph" },
            .{ .name = "hc21_hid2304_pinned", .v1_ok = true, .v2_ok = false, .reason = "v2 pins HIDDEN=2048 for Qwen4 served graph" },
            .{ .name = "hc21_misaligned_off2", .v1_ok = true, .v2_ok = false, .reason = "v2 enforces 16B alignment on h_in" },
        };
        try rg.checkRefusalGrid(&out, &allowed);
    }
}

test "pkg-d-refusal-parity: HC22 smallm_down_splitk matches v1 refusal grid" {
    const lhc = hc.legacy_hc;
    {
        const Case = struct {
            name: []const u8,
            m: i32,
            k_tot: i32 = 8192,
            sk: i32 = 16,
            bm: u32 = 64,
            off: usize = 0,
        };
        const cases = [_]Case{
            .{ .name = "hc22_m0_under", .m = 0 },
            .{ .name = "hc22_m1_at", .m = 1 },
            .{ .name = "hc22_m512_tsv", .m = 512, .sk = 8 },
            .{ .name = "hc22_m1024_at_cap", .m = 1024, .sk = 8 },
            .{ .name = "hc22_m1025_over_cap", .m = 1025, .sk = 8 },
            .{ .name = "hc22_sk0_under", .m = 64, .sk = 0 },
            .{ .name = "hc22_sk1_ok", .m = 64, .sk = 1 },
            .{ .name = "hc22_sk2_unsupported", .m = 64, .sk = 2 },
            .{ .name = "hc22_sk4_ok", .m = 64, .sk = 4 },
            .{ .name = "hc22_sk6_unsupported", .m = 64, .sk = 6 },
            .{ .name = "hc22_sk8_ok", .m = 64, .sk = 8 },
            .{ .name = "hc22_sk16_ok", .m = 64, .sk = 16 },
            .{ .name = "hc22_sk17_unsupported", .m = 64, .sk = 17 },
            .{ .name = "hc22_sk32_unsupported", .m = 64, .sk = 32 },
            .{ .name = "hc22_sk33_over", .m = 64, .sk = 33 },
            .{ .name = "hc22_k7936_pinned", .m = 64, .k_tot = 7936 },
            .{ .name = "hc22_k8448_pinned", .m = 64, .k_tot = 8448 },
            .{ .name = "hc22_k255_unaligned", .m = 64, .k_tot = 255 },
            .{ .name = "hc22_bm16_bad", .m = 64, .bm = 16 },
            .{ .name = "hc22_bm32_ok", .m = 32, .bm = 32 },
            .{ .name = "hc22_misaligned_off2", .m = 64, .off = 2 },
        };
        var out: [cases.len]GridOutcome = undefined;
        for (cases, 0..) |c, i| {
            const nb: i32 = @max(@as(i32, 1), @divTrunc(c.k_tot, 256));
            const f = op_contract.Facts(lhc.SmallMDownArg).init(.{
                .xq = fakeFactsOff(&.{ c.m, c.k_tot }, .int8, 1, c.off),
                .xs = fakeFacts(&.{ nb, c.m }, .float32, 2),
                .down_q = fakeFacts(&.{ 256, c.k_tot }, .int8, 3),
                .down_s = fakeFacts(&.{ nb, 256 }, .float32, 4),
                .down_part = fakeFacts(&.{ c.sk, c.m, 256 }, .float16, 5),
            });
            out[i] = .{
                .name = c.name,
                .v1_ok = v1.hcSmallMDownSplitKOk(c.k_tot, c.m) and
                    c.m <= 1024 and
                    v1.hcSmallMDownSplitKSupportedSk(c.sk) and
                    (c.bm == 32 or c.bm == 64),
                .v2_ok = okOf(op_contract.validate(&lhc.SMALLM_DOWN_SPLITK_F16_CONTRACT, .metal, &f, c.bm)),
            };
        }
        const allowed = [_]AllowedDiff{
            .{ .name = "hc22_k7936_pinned", .v1_ok = true, .v2_ok = false, .reason = "v2 pins K_DIM=8192 for Qwen4 served graph" },
            .{ .name = "hc22_k8448_pinned", .v1_ok = true, .v2_ok = false, .reason = "v2 pins K_DIM=8192 for Qwen4 served graph" },
            .{ .name = "hc22_misaligned_off2", .v1_ok = true, .v2_ok = false, .reason = "v2 enforces 16B alignment on xq" },
        };
        try rg.checkRefusalGrid(&out, &allowed);
    }
}

test "pkg-d-refusal-parity: HC23 smallm_silu_quant_rf matches v1 refusal grid" {
    const lhc = hc.legacy_hc;
    {
        const Case = struct {
            name: []const u8,
            m: i32,
            sk: i32 = 16,
            off: usize = 0,
        };
        const cases = [_]Case{
            .{ .name = "hc23_m0_under", .m = 0 },
            .{ .name = "hc23_m1_at", .m = 1 },
            .{ .name = "hc23_m512_tsv", .m = 512, .sk = 8 },
            .{ .name = "hc23_m1024_at_cap", .m = 1024, .sk = 8 },
            .{ .name = "hc23_m1025_over_cap", .m = 1025, .sk = 8 },
            .{ .name = "hc23_sk0_under", .m = 64, .sk = 0 },
            .{ .name = "hc23_sk6_ok", .m = 17, .sk = 6 },
            .{ .name = "hc23_misaligned_off2", .m = 64, .off = 2 },
        };
        var out: [cases.len]GridOutcome = undefined;
        for (cases, 0..) |c, i| {
            const f = op_contract.Facts(lhc.SmallMSiluArg).init(.{
                .down_part = fakeFactsOff(&.{ c.sk, c.m, 256 }, .float16, 1, c.off),
                .inj_part = null,
                .act_q = fakeFacts(&.{ c.m, 256 }, .int8, 2),
                .act_s = fakeFacts(&.{c.m}, .float32, 3),
                .inj = null,
            });
            out[i] = .{
                .name = c.name,
                .v1_ok = v1.hcSmallMSiluQuantRfOk(4, c.m, true) and c.m <= 1024 and c.sk >= 1,
                .v2_ok = okOf(op_contract.validate(&lhc.SMALLM_SILU_QUANT_RF_F16_CONTRACT, .metal, &f, {})),
            };
        }
        const allowed = [_]AllowedDiff{
            .{ .name = "hc23_misaligned_off2", .v1_ok = true, .v2_ok = false, .reason = "v2 enforces 16B alignment on down_part" },
        };
        try rg.checkRefusalGrid(&out, &allowed);
    }
}

test "pkg-d-refusal-parity: HC8 norm_rot_down matches v1 refusal grid" {
    const lhc = hc.legacy_hc;
    {
        const Case = struct {
            name: []const u8,
            m: i32,
            bm: u32 = 1,
            hc_n: i32 = 4,
            hidden: i32 = 2048,
            n_down: i32 = 256,
            off: usize = 0,
        };
        const cases = [_]Case{
            .{ .name = "hc8_m0_under", .m = 0 },
            .{ .name = "hc8_m1_at", .m = 1 },
            .{ .name = "hc8_m64_at_max", .m = 64 },
            .{ .name = "hc8_m65_over_max", .m = 65 },
            .{ .name = "hc8_bm2_m64_ok", .m = 64, .bm = 2 },
            .{ .name = "hc8_bm2_m66_over", .m = 66, .bm = 2 },
            .{ .name = "hc8_bm2_m3_odd", .m = 3, .bm = 2 },
            .{ .name = "hc8_bm4_bad", .m = 4, .bm = 4 },
            .{ .name = "hc8_hc3_pinned", .m = 8, .hc_n = 3 },
            .{ .name = "hc8_hid1792_pinned", .m = 8, .hidden = 1792 },
            .{ .name = "hc8_ndown248_pinned", .m = 8, .n_down = 248 },
            .{ .name = "hc8_misaligned_off2", .m = 8, .off = 2 },
        };
        var out: [cases.len]GridOutcome = undefined;
        for (cases, 0..) |c, i| {
            const k_dim: i32 = @max(@as(i32, 1), c.hc_n) * @max(@as(i32, 1), c.hidden);
            const nb: i32 = @max(@as(i32, 1), @divTrunc(k_dim, 256));
            const f = op_contract.Facts(lhc.NormRotDownArg).init(.{
                .h_in = fakeFactsOff(&.{ c.m, c.hc_n, c.hidden }, .bfloat16, 1, c.off),
                .norm_w = fakeFacts(&.{ c.hc_n, c.hidden }, .bfloat16, 2),
                .down_q = fakeFacts(&.{ c.n_down, k_dim }, .int8, 3),
                .down_s = fakeFacts(&.{ nb, c.n_down }, .float32, 4),
                .inj_w = fakeFacts(&.{ k_dim, c.hc_n }, .bfloat16, 5),
                .prev_out = null,
                .prev_inj = null,
                .h_next = null,
                .n4 = fakeFacts(&.{ c.m, c.hc_n, c.hidden }, .bfloat16, 6),
                .down_part = fakeFacts(&.{ c.m, c.hc_n, c.n_down }, .float32, 7),
                .inj_part = fakeFacts(&.{ c.m, c.hc_n, c.hc_n }, .float32, 8),
            });
            const bm_ok = (c.bm == 1 or c.bm == 2) and (c.m > 0 and @rem(c.m, @as(i32, @intCast(c.bm))) == 0);
            out[i] = .{
                .name = c.name,
                .v1_ok = v1.hcNormRotDownOk(c.hc_n, c.hidden, c.n_down, c.m) and bm_ok,
                .v2_ok = okOf(op_contract.validate(&lhc.NORM_ROT_DOWN_CONTRACT, .metal, &f, c.bm)),
            };
        }
        const allowed = [_]AllowedDiff{
            .{ .name = "hc8_hc3_pinned", .v1_ok = true, .v2_ok = false, .reason = "v2 pins HC=4 for Qwen4 served graph" },
            .{ .name = "hc8_hid1792_pinned", .v1_ok = true, .v2_ok = false, .reason = "v2 pins HIDDEN=2048 for Qwen4 served graph" },
            .{ .name = "hc8_ndown248_pinned", .v1_ok = true, .v2_ok = false, .reason = "v2 pins N_DOWN=256 for Qwen4 served graph" },
            .{ .name = "hc8_misaligned_off2", .v1_ok = true, .v2_ok = false, .reason = "v2 enforces 16B alignment on h_in" },
        };
        try rg.checkRefusalGrid(&out, &allowed);
    }
}

test "pkg-d-refusal-parity: HC3 silu_rot_up_mix2 matches v1 refusal grid" {
    const lhc = hc.legacy_hc;
    {
        const Case = struct {
            name: []const u8,
            m: i32,
            bm: u32 = 1,
            hc_n: i32 = 4,
            hidden: i32 = 2048,
            off: usize = 0,
        };
        const cases = [_]Case{
            .{ .name = "hc3_m0_under", .m = 0 },
            .{ .name = "hc3_m1_at", .m = 1 },
            .{ .name = "hc3_m64_at_max", .m = 64 },
            .{ .name = "hc3_m65_over_max", .m = 65 },
            .{ .name = "hc3_bm4_m64_ok", .m = 64, .bm = 4 },
            .{ .name = "hc3_bm4_m68_over", .m = 68, .bm = 4 },
            .{ .name = "hc3_bm4_m5_rem", .m = 5, .bm = 4 },
            .{ .name = "hc3_bm2_bad", .m = 4, .bm = 2 },
            .{ .name = "hc3_hc3_pinned", .m = 8, .hc_n = 3 },
            .{ .name = "hc3_hid1792_pinned", .m = 8, .hidden = 1792 },
            .{ .name = "hc3_misaligned_off4", .m = 8, .off = 4 },
        };
        var out: [cases.len]GridOutcome = undefined;
        for (cases, 0..) |c, i| {
            const k_dim: i32 = @max(@as(i32, 1), c.hc_n) * @max(@as(i32, 1), c.hidden);
            const f = op_contract.Facts(lhc.SiluRotUpMix2Arg).init(.{
                .down_part = fakeFactsOff(&.{ c.m, c.hc_n, 256 }, .float32, 1, c.off),
                .up_q = fakeFacts(&.{ k_dim, 256 }, .int8, 2),
                .up_s = fakeFacts(&.{k_dim}, .float32, 3),
                .n4 = fakeFacts(&.{ c.m, c.hc_n, c.hidden }, .bfloat16, 4),
                .inj_part = null,
                .mixed = fakeFacts(&.{ 1, c.m, c.hidden }, .bfloat16, 5),
                .inj = null,
            });
            const bm_ok = (c.bm == 1 or c.bm == 4) and (c.m > 0 and @rem(c.m, @as(i32, @intCast(c.bm))) == 0);
            out[i] = .{
                .name = c.name,
                .v1_ok = v1.hcSiluRotUpMix2Ok(c.hc_n, c.hidden, c.m, 0, false, true) and bm_ok,
                .v2_ok = okOf(op_contract.validate(&lhc.SILU_ROT_UP_MIX2_CONTRACT, .metal, &f, c.bm)),
            };
        }
        const allowed = [_]AllowedDiff{
            .{ .name = "hc3_hc3_pinned", .v1_ok = true, .v2_ok = false, .reason = "v2 pins HC=4 for Qwen4 served graph" },
            .{ .name = "hc3_hid1792_pinned", .v1_ok = true, .v2_ok = false, .reason = "v2 pins HIDDEN=2048 for Qwen4 served graph" },
            .{ .name = "hc3_misaligned_off4", .v1_ok = true, .v2_ok = false, .reason = "v2 enforces 16B alignment on down_part" },
        };
        try rg.checkRefusalGrid(&out, &allowed);
    }
}

// ============================================================================
// 2. MoE (6 Package D validators: L366, L368, L370, L367, L277, L278)
// ============================================================================

test "pkg-d-refusal-parity: MoE 6 validators match v1 refusal grid" {
    const lm = nax_int8.legacy_moe;

    // 2a. L366: ADD_SHARED_CONTRACT
    {
        const Case = struct { name: []const u8, m: i32, k: i32 = 2048, off: usize = 0 };
        const cases = [_]Case{
            .{ .name = "l366_m0_under", .m = 0 },
            .{ .name = "l366_m1_at", .m = 1 },
            .{ .name = "l366_m8_tsv", .m = 8 },
            .{ .name = "l366_k2_under", .m = 8, .k = 2 },
            .{ .name = "l366_k2044_pinned", .m = 8, .k = 2044 },
            .{ .name = "l366_k2052_pinned", .m = 8, .k = 2052 },
            .{ .name = "l366_misaligned_off4", .m = 8, .off = 4 },
        };
        var out: [cases.len]GridOutcome = undefined;
        for (cases, 0..) |c, i| {
            const f = op_contract.Facts(lm.AddSharedArg).init(.{
                .routed = fakeFactsOff(&.{ c.m, c.k }, .float32, 1, c.off),
                .shared = fakeFacts(&.{ c.m, c.k }, .bfloat16, 2),
                .gate = fakeFacts(&.{c.m}, .bfloat16, 3),
                .out = fakeFacts(&.{ c.m, c.k }, .bfloat16, 4),
            });
            out[i] = .{
                .name = c.name,
                .v1_ok = v1.moeAddSharedGateOk(c.m, c.k, true),
                .v2_ok = okOf(op_contract.validate(&lm.ADD_SHARED_CONTRACT, .metal, &f, {})),
            };
        }
        const allowed = [_]AllowedDiff{
            .{ .name = "l366_k2044_pinned", .v1_ok = true, .v2_ok = false, .reason = "v2 pins K=2048 for Qwen4 served graph" },
            .{ .name = "l366_k2052_pinned", .v1_ok = true, .v2_ok = false, .reason = "v2 pins K=2048 for Qwen4 served graph" },
            .{ .name = "l366_misaligned_off4", .v1_ok = true, .v2_ok = false, .reason = "v2 enforces 16B alignment on routed" },
        };
        try rg.checkRefusalGrid(&out, &allowed);
    }

    // 2b. L368: GATHER_X_CONTRACT
    {
        const Case = struct { name: []const u8, p: i32, m: i32 = 8, xs_m: i32 = 8, k: i32 = 2048, off: usize = 0 };
        const cases = [_]Case{
            .{ .name = "l368_p0_under", .p = 0 },
            .{ .name = "l368_p1_at", .p = 1 },
            .{ .name = "l368_p64_tsv", .p = 64 },
            .{ .name = "l368_m0_under", .p = 64, .m = 0, .xs_m = 0 },
            .{ .name = "l368_xsm_mismatch", .p = 64, .m = 8, .xs_m = 7 },
            .{ .name = "l368_k1792_pinned", .p = 64, .k = 1792 },
            .{ .name = "l368_k255_unaligned", .p = 64, .k = 255 },
            .{ .name = "l368_misaligned_off2", .p = 64, .off = 2 },
        };
        var out: [cases.len]GridOutcome = undefined;
        for (cases, 0..) |c, i| {
            const kg: i32 = @max(@as(i32, 1), @divTrunc(c.k, 256));
            const f = op_contract.Facts(lm.GatherXArg).init(.{
                .xq = fakeFactsOff(&.{ c.m, c.k }, .int8, 1, c.off),
                .xs = fakeFacts(&.{ kg, c.xs_m }, .float32, 2),
                .rmap = fakeFacts(&.{c.p}, .uint32, 3),
                .xq_s = fakeFacts(&.{ c.p, c.k }, .int8, 4),
                .xs_s = fakeFacts(&.{ kg, c.p }, .float32, 5),
            });
            out[i] = .{
                .name = c.name,
                .v1_ok = v1.moeGatherXOk(c.p, c.k, c.m, c.xs_m),
                .v2_ok = okOf(op_contract.validate(&lm.GATHER_X_CONTRACT, .metal, &f, {})),
            };
        }
        const allowed = [_]AllowedDiff{
            .{ .name = "l368_k1792_pinned", .v1_ok = true, .v2_ok = false, .reason = "v2 pins K=2048 for Qwen4 served graph" },
            .{ .name = "l368_misaligned_off2", .v1_ok = true, .v2_ok = false, .reason = "v2 enforces 16B alignment on xq" },
        };
        try rg.checkRefusalGrid(&out, &allowed);
    }

    // 2c. L370: SWIGLU_QUANT_CONTRACT
    {
        const Case = struct { name: []const u8, r: i32, inter: i32 = 512, off: usize = 0 };
        const cases = [_]Case{
            .{ .name = "l370_r0_under", .r = 0 },
            .{ .name = "l370_r1_at", .r = 1 },
            .{ .name = "l370_r64_tsv", .r = 64 },
            .{ .name = "l370_inter31_under", .r = 64, .inter = 31 },
            .{ .name = "l370_inter256_pinned", .r = 64, .inter = 256 },
            .{ .name = "l370_inter768_pinned", .r = 64, .inter = 768 },
            .{ .name = "l370_misaligned_off2", .r = 64, .off = 2 },
        };
        var out: [cases.len]GridOutcome = undefined;
        for (cases, 0..) |c, i| {
            const nb: i32 = @max(@as(i32, 1), @divTrunc(c.inter, 256));
            const y1_sh = [_]c_int{ c.r, c.inter * 2 };
            const f = op_contract.Facts(lm.SwigluQuantArg).init(.{
                .y1 = fakeFactsOff(&.{ c.r, c.inter * 2 }, .bfloat16, 1, c.off),
                .act_q = fakeFacts(&.{ c.r, c.inter }, .int8, 2),
                .act_s = fakeFacts(&.{ nb, c.r }, .float32, 3),
            });
            const fmt_ok = c.inter >= 256 and @rem(c.inter, 256) == 0;
            out[i] = .{
                .name = c.name,
                .v1_ok = v1.moeSwigluQuantOk(&y1_sh, true, fmt_ok),
                .v2_ok = okOf(op_contract.validate(&lm.SWIGLU_QUANT_CONTRACT, .metal, &f, {})),
            };
        }
        const allowed = [_]AllowedDiff{
            .{ .name = "l370_inter256_pinned", .v1_ok = true, .v2_ok = false, .reason = "v2 pins INTER=512 for Qwen4 served graph" },
            .{ .name = "l370_inter768_pinned", .v1_ok = true, .v2_ok = false, .reason = "v2 pins INTER=512 for Qwen4 served graph" },
            .{ .name = "l370_misaligned_off2", .v1_ok = true, .v2_ok = false, .reason = "v2 enforces 16B alignment on y1" },
        };
        try rg.checkRefusalGrid(&out, &allowed);
    }

    // 2d. L367: COOP_S1_PRE_CONTRACT
    {
        const Case = struct { name: []const u8, p: i32, mt: u32 = 65, inter: i32 = 512, k: i32 = 2048, off: usize = 0 };
        const cases = [_]Case{
            .{ .name = "l367_p0_under", .p = 0 },
            .{ .name = "l367_p1_at", .p = 1 },
            .{ .name = "l367_p64_tsv", .p = 64 },
            .{ .name = "l367_mt0_under", .p = 64, .mt = 0 },
            .{ .name = "l367_inter256_pinned", .p = 64, .inter = 256 },
            .{ .name = "l367_k1792_pinned", .p = 64, .k = 1792 },
            .{ .name = "l367_misaligned_off2", .p = 64, .off = 2 },
        };
        var out: [cases.len]GridOutcome = undefined;
        for (cases, 0..) |c, i| {
            const kg: i32 = @max(@as(i32, 1), @divTrunc(c.k, 256));
            const nb_i: i32 = @max(@as(i32, 1), @divTrunc(c.inter, 256));
            const f = op_contract.Facts(lm.CoopS1PreArg).init(.{
                .xq = fakeFactsOff(&.{ c.p, c.k }, .int8, 1, c.off),
                .w_gu = fakeFacts(&.{ 8, c.inter * 2, c.k }, .int8, 2),
                .xs = fakeFacts(&.{ kg, c.p }, .float32, 3),
                .ws_gu = fakeFacts(&.{ 8, c.inter * 2, kg }, .float32, 4),
                .tiles = fakeFacts(&.{ @intCast(@max(c.mt, 1)), 4 }, .uint32, 5),
                .tcount = fakeFacts(&.{1}, .uint32, 6),
                .act_q = fakeFacts(&.{ c.p, c.inter }, .int8, 7),
                .act_s = fakeFacts(&.{ nb_i, c.p }, .float32, 8),
            });
            out[i] = .{
                .name = c.name,
                .v1_ok = v1.moeCoopStage1PreOk(c.p, @intCast(c.mt), c.inter, c.k, 64),
                .v2_ok = okOf(op_contract.validate(&lm.COOP_S1_PRE_CONTRACT, .metal, &f, c.mt)),
            };
        }
        const allowed = [_]AllowedDiff{
            .{ .name = "l367_inter256_pinned", .v1_ok = true, .v2_ok = false, .reason = "v2 pins INTER=512 for Qwen4 served graph" },
            .{ .name = "l367_k1792_pinned", .v1_ok = true, .v2_ok = false, .reason = "v2 pins K=2048 for Qwen4 served graph" },
            .{ .name = "l367_misaligned_off2", .v1_ok = true, .v2_ok = false, .reason = "v2 enforces 16B alignment on xq" },
        };
        try rg.checkRefusalGrid(&out, &allowed);
    }

    // 2e. L277: REGDIR_S1_CONTRACT
    {
        const Case = struct {
            name: []const u8,
            p: i32,
            mt: u32 = 16,
            e: i32 = 8,
            inter: i32 = 512,
            k: i32 = 2048,
            rmap_len: i32 = 224,
            off: usize = 0,
        };
        const cases = [_]Case{
            .{ .name = "l277_p0_under", .p = 0, .rmap_len = 0 },
            .{ .name = "l277_p1_at", .p = 1, .rmap_len = 1 },
            .{ .name = "l277_p224_tsv", .p = 224, .rmap_len = 224 },
            .{ .name = "l277_mt0_under", .p = 224, .mt = 0 },
            .{ .name = "l277_e0_under", .p = 224, .e = 0 },
            .{ .name = "l277_rmap_mismatch", .p = 224, .rmap_len = 223 },
            .{ .name = "l277_inter256_pinned", .p = 224, .inter = 256 },
            .{ .name = "l277_k1792_pinned", .p = 224, .k = 1792 },
            .{ .name = "l277_misaligned_off2", .p = 224, .off = 2 },
        };
        var out: [cases.len]GridOutcome = undefined;
        for (cases, 0..) |c, i| {
            const kg: i32 = @max(@as(i32, 1), @divTrunc(c.k, 256));
            const wq_sh = [_]c_int{ c.e, c.inter * 2, @divTrunc(c.k, 2) };
            const wm_sh = [_]c_int{ c.e, c.inter * 2, kg };
            const ws_sh = [_]c_int{ c.e, c.inter * 2, kg };
            const xq_sh = [_]c_int{ 28, c.k };
            const xs_sh = [_]c_int{ kg, 28 };
            const rmap_sh = [_]c_int{c.rmap_len};
            const f = op_contract.Facts(lm.RegdirS1Arg).init(.{
                .xq = fakeFactsOff(&.{ 28, c.k }, .int8, 1, c.off),
                .w_q = fakeFacts(&.{ c.e, c.inter * 2, @divTrunc(c.k, 2) }, .uint8, 2),
                .w_m = fakeFacts(&.{ c.e, c.inter * 2, kg }, .uint64, 3),
                .xs = fakeFacts(&.{ kg, 28 }, .float32, 4),
                .ws = fakeFacts(&.{ c.e, c.inter * 2, kg }, .float32, 5),
                .tiles = fakeFacts(&.{ @intCast(@max(c.mt, 1)), 4 }, .uint32, 6),
                .tile_meta = fakeFacts(&.{4}, .uint32, 7),
                .rmap = fakeFacts(&.{c.rmap_len}, .uint32, 8),
                .act_sw = fakeFacts(&.{ c.p, c.inter }, .bfloat16, 9),
            });
            out[i] = .{
                .name = c.name,
                .v1_ok = v1.hint4lRegDirectS1Ok(c.p, @intCast(c.mt), 32, c.inter, c.k, 8, 16, &wq_sh, &wm_sh, &ws_sh, &xq_sh, &xs_sh, &rmap_sh),
                .v2_ok = okOf(op_contract.validate(&lm.REGDIR_S1_CONTRACT, .metal, &f, c.mt)),
            };
        }
        const allowed = [_]AllowedDiff{
            .{ .name = "l277_inter256_pinned", .v1_ok = true, .v2_ok = false, .reason = "v2 pins INTER=512 for Qwen4 served graph" },
            .{ .name = "l277_k1792_pinned", .v1_ok = true, .v2_ok = false, .reason = "v2 pins K=2048 for Qwen4 served graph" },
            .{ .name = "l277_misaligned_off2", .v1_ok = true, .v2_ok = false, .reason = "v2 enforces 4B alignment on xq" },
        };
        try rg.checkRefusalGrid(&out, &allowed);
    }

    // 2f. L278: REGDIR_S2_CONTRACT
    {
        const Case = struct {
            name: []const u8,
            p: i32,
            mt: u32 = 16,
            e: i32 = 8,
            k: i32 = 2048,
            inter: i32 = 512,
            sc_len: i32 = 224,
            off: usize = 0,
        };
        const cases = [_]Case{
            .{ .name = "l278_p0_under", .p = 0, .sc_len = 0 },
            .{ .name = "l278_p1_at", .p = 1, .sc_len = 1 },
            .{ .name = "l278_p224_tsv", .p = 224, .sc_len = 224 },
            .{ .name = "l278_mt0_under", .p = 224, .mt = 0 },
            .{ .name = "l278_e0_under", .p = 224, .e = 0 },
            .{ .name = "l278_scores_mismatch", .p = 224, .sc_len = 223 },
            .{ .name = "l278_k1792_pinned", .p = 224, .k = 1792 },
            .{ .name = "l278_inter256_pinned", .p = 224, .inter = 256 },
            .{ .name = "l278_p_over_u32_act_off", .p = 8_388_608, .sc_len = 8_388_608 },
            .{ .name = "l278_misaligned_off2", .p = 224, .off = 2 },
        };
        var out: [cases.len]GridOutcome = undefined;
        for (cases, 0..) |c, i| {
            const kg_dn: i32 = @max(@as(i32, 1), @divTrunc(c.inter, 256));
            const wq_sh = [_]c_int{ c.e, c.k, @divTrunc(c.inter, 2) };
            const wm_sh = [_]c_int{ c.e, c.k, kg_dn };
            const ws_sh = [_]c_int{ c.e, c.k, kg_dn };
            const aq_sh = [_]c_int{ c.p, c.inter };
            const as_sh = [_]c_int{ kg_dn, c.p };
            const f = op_contract.Facts(lm.RegdirS2Arg).init(.{
                .act_q = fakeFactsOff(&.{ c.p, c.inter }, .int8, 1, c.off),
                .w_dn_q = fakeFacts(&.{ c.e, c.k, @divTrunc(c.inter, 2) }, .uint8, 2),
                .w_dn_m = fakeFacts(&.{ c.e, c.k, kg_dn }, .uint64, 3),
                .act_s = fakeFacts(&.{ kg_dn, c.p }, .float32, 4),
                .ws_dn = fakeFacts(&.{ c.e, c.k, kg_dn }, .float32, 5),
                .tiles = fakeFacts(&.{ @intCast(@max(c.mt, 1)), 4 }, .uint32, 6),
                .tile_meta = fakeFacts(&.{4}, .uint32, 7),
                .sorted_pair = fakeFacts(&.{c.p}, .uint32, 8),
                .scores = fakeFacts(&.{c.sc_len}, .bfloat16, 9),
                .y2_sorted = fakeFacts(&.{ c.p, c.k }, .bfloat16, 10),
            });
            out[i] = .{
                .name = c.name,
                .v1_ok = v1.hint4lRegDirectS2Ok(
                    c.p,
                    @intCast(c.mt),
                    32,
                    c.k,
                    c.inter,
                    8,
                    16,
                    &wq_sh,
                    &wm_sh,
                    &ws_sh,
                    &aq_sh,
                    &as_sh,
                    @intCast(@max(c.p, 0)),
                    @intCast(@max(c.sc_len, 0)),
                ),
                .v2_ok = okOf(op_contract.validate(&lm.REGDIR_S2_CONTRACT, .metal, &f, c.mt)),
            };
        }
        const allowed = [_]AllowedDiff{
            .{ .name = "l278_k1792_pinned", .v1_ok = true, .v2_ok = false, .reason = "v2 pins K=2048 for Qwen4 served graph" },
            .{ .name = "l278_inter256_pinned", .v1_ok = true, .v2_ok = false, .reason = "v2 pins INTER=512 for Qwen4 served graph" },
            .{ .name = "l278_p_over_u32_act_off", .v1_ok = true, .v2_ok = false, .reason = "v2 enforces 32-bit act_q byte offset bound (pairs * K_IN <= UINT32_MAX)" },
            .{ .name = "l278_misaligned_off2", .v1_ok = true, .v2_ok = false, .reason = "v2 enforces 4B alignment on act_q" },
        };
        try rg.checkRefusalGrid(&out, &allowed);
    }
}

// ============================================================================
// 3. QSA (4 Package D validators: L222, L353, L275, L760)
// ============================================================================

test "pkg-d-refusal-parity: QSA L222 qkv_prep matches v1 refusal grid" {
    const lq = qsa.legacy_qsa;
    {
        const Case = struct {
            name: []const u8,
            seq: i32 = 49,
            hq: i32 = 16,
            hk: i32 = 2,
            rope_dim: u32 = 64,
            q_cols: i32 = 16 * 512,
            qw_len: i32 = 256,
            off: usize = 0,
        };
        const cases = [_]Case{
            .{ .name = "l222_seq0_under", .seq = 0 },
            .{ .name = "l222_seq1_at", .seq = 1 },
            .{ .name = "l222_seq49_tsv", .seq = 49 },
            .{ .name = "l222_hq0_under", .hq = 0, .q_cols = 512 },
            .{ .name = "l222_hk0_under", .hk = 0 },
            .{ .name = "l222_rd0_at", .rope_dim = 0 },
            .{ .name = "l222_rd63_odd", .rope_dim = 63 },
            .{ .name = "l222_rd256_at_max", .rope_dim = 256 },
            .{ .name = "l222_rd258_over_max", .rope_dim = 258 },
            .{ .name = "l222_qcols_short", .q_cols = 16 * 512 - 1 },
            .{ .name = "l222_qw255_bad", .qw_len = 255 },
            .{ .name = "l222_misaligned_off1", .off = 1 },
        };
        var out: [cases.len]GridOutcome = undefined;
        for (cases, 0..) |c, i| {
            const qs_sh = [_]c_int{ 1, c.seq, c.q_cols };
            const ks_sh = [_]c_int{ 1, c.seq, @max(c.hk, 1) * 256 };
            const vs_sh = [_]c_int{ 1, c.seq, @max(c.hk, 1) * 256 };
            const f = op_contract.Facts(lq.QkvPrepArg).init(.{
                .q_proj = fakeFactsOff(&.{ 1, c.seq, c.q_cols }, .bfloat16, 1, c.off),
                .k_proj = fakeFacts(&.{ 1, c.seq, @max(c.hk, 1) * 256 }, .bfloat16, 2),
                .v_proj = fakeFacts(&.{ 1, c.seq, @max(c.hk, 1) * 256 }, .bfloat16, 3),
                .qw = fakeFacts(&.{c.qw_len}, .bfloat16, 4),
                .kw = fakeFacts(&.{256}, .bfloat16, 5),
                .oq = fakeFacts(&.{ 1, c.hq, c.seq, 256 }, .bfloat16, 6),
                .ok = fakeFacts(&.{ 1, c.hk, c.seq, 256 }, .bfloat16, 7),
                .ov = fakeFacts(&.{ 1, c.hk, c.seq, 256 }, .bfloat16, 8),
            });
            out[i] = .{
                .name = c.name,
                .v1_ok = v1.qsaPrefillQkvPrepOk(c.hq, c.hk, c.seq, @intCast(c.rope_dim), &qs_sh, &ks_sh, &vs_sh, 1, @intCast(@max(c.qw_len, 0)), 1, 256),
                .v2_ok = okOf(op_contract.validate(&lq.QKV_PREP_BF16_CONTRACT, .metal, &f, .{ .rope_dim = c.rope_dim, .rope_theta = 10000.0, .eps = 1e-6 })),
            };
        }
        const allowed = [_]AllowedDiff{
            .{ .name = "l222_misaligned_off1", .v1_ok = true, .v2_ok = false, .reason = "v2 enforces 2B bfloat16 alignment on q_proj" },
        };
        try rg.checkRefusalGrid(&out, &allowed);
    }
}

test "pkg-d-refusal-parity: QSA L353 small_s_parts matches v1 refusal grid" {
    const lq = qsa.legacy_qsa;
    {
        const Case = struct {
            name: []const u8,
            q_len: i32 = 3,
            k_len: i32 = 64,
            kb: i32 = 16,
            ratio: u32 = 4,
            hq: i32 = 16,
            hk: i32 = 2,
            offset: i32 = 61,
            off: usize = 0,
        };
        const cases = [_]Case{
            .{ .name = "l353_q0_under", .q_len = 0, .offset = 64 },
            .{ .name = "l353_q1_at", .q_len = 1, .offset = 63 },
            .{ .name = "l353_q3_tsv", .q_len = 3, .offset = 61 },
            .{ .name = "l353_q16_at_max", .q_len = 16, .offset = 48 },
            .{ .name = "l353_q17_over_max", .q_len = 17, .offset = 47 },
            .{ .name = "l353_offset_mismatch", .q_len = 3, .k_len = 64, .offset = 0 },
            .{ .name = "l353_klen_lt_qlen", .q_len = 4, .k_len = 3, .offset = -1 },
            .{ .name = "l353_ratio0_bad", .q_len = 3, .ratio = 0, .offset = 61 },
            .{ .name = "l353_kb0_bad", .q_len = 3, .kb = 0, .offset = 61 },
            .{ .name = "l353_gqa16_nsg1_cap", .q_len = 3, .hq = 16, .hk = 1, .offset = 61 },
            .{ .name = "l353_misaligned_off1", .q_len = 3, .offset = 61, .off = 1 },
        };
        var out: [cases.len]GridOutcome = undefined;
        for (cases, 0..) |c, i| {
            const qs_sh = [_]c_int{ 1, c.hq, c.q_len, 256 };
            const ks_sh = [_]c_int{ 1, c.hk, c.k_len, 256 };
            const vs_sh = [_]c_int{ 1, c.hk, c.k_len, 256 };
            const bs_sh = [_]c_int{ 1, c.q_len, c.kb };
            const f = op_contract.Facts(lq.SmallSPartsArg).init(.{
                .q = fakeFactsOff(&.{ 1, c.hq, c.q_len, 256 }, .bfloat16, 1, c.off),
                .k = fakeFacts(&.{ 1, c.hk, c.k_len, 256 }, .bfloat16, 2),
                .v = fakeFacts(&.{ 1, c.hk, c.k_len, 256 }, .bfloat16, 3),
                .blocks = fakeFacts(&.{ 1, c.q_len, c.kb }, .int32, 4),
                .pacc = fakeFacts(&.{ c.hq, c.q_len, 16, 256 }, .float32, 5),
                .pml = fakeFacts(&.{ c.hq, c.q_len, 16, 2 }, .float32, 6),
            });
            out[i] = .{
                .name = c.name,
                .v1_ok = v1.qsaSmallSPartsKernelOk(&qs_sh, &ks_sh, &vs_sh, &bs_sh, c.k_len, @intCast(c.ratio), c.offset),
                .v2_ok = okOf(op_contract.validate(&lq.SMALL_S_PARTS_CONTRACT, .metal, &f, .{
                    .offset = c.offset,
                    .ratio = c.ratio,
                    .scale = 0.0625,
                })),
            };
        }
        const allowed = [_]AllowedDiff{
            .{ .name = "l353_klen_lt_qlen", .v1_ok = true, .v2_ok = false, .reason = "v2 stricter, bounds (v1 does not refuse kv < seq_len / negative offset)" },
            .{ .name = "l353_gqa16_nsg1_cap", .v1_ok = true, .v2_ok = false, .reason = "v2 pins NSG=1 (GQA <= 8) for Qwen4 served graph" },
            .{ .name = "l353_misaligned_off1", .v1_ok = true, .v2_ok = false, .reason = "v2 enforces 2B bfloat16 alignment on q" },
        };
        try rg.checkRefusalGrid(&out, &allowed);
    }
}

test "pkg-d-refusal-parity: QSA L275 tree_decode_parts matches v1 refusal grid" {
    const lq = qsa.legacy_qsa;
    {
        const Case = struct {
            name: []const u8,
            q_len: i32 = 1,
            nk_len: i32 = 1,
            hk_len: i32 = 8192,
            hv_len: i32 = 8192,
            p0: i32 = 8192,
            ratio: u32 = 4,
            kb: i32 = 512,
            nb_blk_limit: i32 = 0,
            ns: u32 = 65,
            ch: u32 = 32,
            tree_mode: bool = true,
            check_ch: bool = false,
            off: usize = 0,
        };
        const cases = [_]Case{
            .{ .name = "l275_q0_under", .q_len = 0, .nk_len = 1 },
            .{ .name = "l275_q1_p8192_ns65_ok", .q_len = 1, .nk_len = 1, .p0 = 8192, .kb = 512, .ns = 65 },
            .{ .name = "l275_q1_p8192_ns1_under", .q_len = 1, .nk_len = 1, .p0 = 8192, .kb = 512, .ns = 1 },
            .{ .name = "l275_q1_p8192_ns64_under", .q_len = 1, .nk_len = 1, .p0 = 8192, .kb = 512, .ns = 64 },
            .{ .name = "l275_ns4096_at_max", .q_len = 1, .nk_len = 1, .p0 = 8192, .kb = 512, .ns = 4096 },
            .{ .name = "l275_ns4097_over_max", .q_len = 1, .nk_len = 1, .p0 = 8192, .kb = 512, .ns = 4097 },
            .{ .name = "l275_q5_tree_nk4_under", .q_len = 5, .nk_len = 4, .p0 = 256, .hk_len = 256, .hv_len = 256, .kb = 64, .ns = 65, .tree_mode = true },
            .{ .name = "l275_q5_tree_nk5_at", .q_len = 5, .nk_len = 5, .p0 = 256, .hk_len = 256, .hv_len = 256, .kb = 64, .ns = 65, .tree_mode = true },
            .{ .name = "l275_q5_tree_nk16_at", .q_len = 5, .nk_len = 16, .p0 = 256, .hk_len = 256, .hv_len = 256, .kb = 64, .ns = 65, .tree_mode = true },
            .{ .name = "l275_q5_tree_nk17_over", .q_len = 5, .nk_len = 17, .p0 = 256, .hk_len = 256, .hv_len = 256, .kb = 64, .ns = 65, .tree_mode = true },
            .{ .name = "l275_q4_linear_nk1_mismatch", .q_len = 4, .nk_len = 1, .p0 = 256, .hk_len = 256, .hv_len = 256, .kb = 64, .ns = 65, .tree_mode = false },
            .{ .name = "l275_q4_linear_nk4_ok", .q_len = 4, .nk_len = 4, .p0 = 256, .hk_len = 256, .hv_len = 256, .kb = 64, .ns = 65, .tree_mode = false },
            .{ .name = "l275_q4_linear_nk5_mismatch", .q_len = 4, .nk_len = 5, .p0 = 256, .hk_len = 256, .hv_len = 256, .kb = 64, .ns = 65, .tree_mode = false },
            .{ .name = "l275_q16_at_max", .q_len = 16, .nk_len = 16, .p0 = 256, .hk_len = 256, .hv_len = 256, .kb = 64, .ns = 65, .tree_mode = true },
            .{ .name = "l275_q17_over_max", .q_len = 17, .nk_len = 17, .p0 = 256, .hk_len = 256, .hv_len = 256, .kb = 64, .ns = 65, .tree_mode = true },
            .{ .name = "l275_hk_lt_p0_bounds", .q_len = 1, .nk_len = 1, .p0 = 64, .hk_len = 63, .hv_len = 64, .kb = 16, .ns = 65 },
            .{ .name = "l275_hv_lt_p0_bounds", .q_len = 1, .nk_len = 1, .p0 = 64, .hk_len = 64, .hv_len = 63, .kb = 16, .ns = 65 },
            .{ .name = "l275_q5_ch64_v1_uses_64", .q_len = 5, .nk_len = 5, .p0 = 256, .hk_len = 256, .hv_len = 256, .kb = 64, .ns = 65, .ch = 64, .check_ch = true },
            .{ .name = "l275_misaligned_pacc_off4", .q_len = 1, .nk_len = 1, .p0 = 64, .hk_len = 64, .hv_len = 64, .kb = 16, .ns = 65, .off = 4 },
        };
        var out: [cases.len]GridOutcome = undefined;
        for (cases, 0..) |c, i| {
            const qs_sh = [_]c_int{ 1, 16, c.q_len, 256 };
            const nks_sh = [_]c_int{ 1, 2, c.nk_len, 256 };
            const nvs_sh = [_]c_int{ 1, 2, c.nk_len, 256 };
            const bs_sh = [_]c_int{ 1, c.q_len, c.kb };
            const f = op_contract.Facts(lq.TreeDecArg).init(.{
                .q = fakeFacts(&.{ 1, 16, c.q_len, 256 }, .bfloat16, 1),
                .hk = fakeFacts(&.{ 1, 2, c.hk_len, 256 }, .bfloat16, 2),
                .hv = fakeFacts(&.{ 1, 2, c.hv_len, 256 }, .bfloat16, 3),
                .nk = fakeFacts(&.{ 1, 2, c.nk_len, 256 }, .bfloat16, 4),
                .nv = fakeFacts(&.{ 1, 2, c.nk_len, 256 }, .bfloat16, 5),
                .blocks = fakeFacts(&.{ 1, c.q_len, c.kb }, .int32, 6),
                .anc_mask = fakeFacts(&.{@max(c.q_len, 1)}, .uint32, 7),
                .pacc = fakeFactsOff(&.{ 16, c.q_len, @intCast(c.ns), 256 }, .float32, 8, c.off),
                .pml = fakeFacts(&.{ 16, c.q_len, @intCast(c.ns), 2 }, .float32, 9),
            });
            out[i] = .{
                .name = c.name,
                .v1_ok = v1.qsaTreeDecodeKernelOk(
                    &qs_sh,
                    &nks_sh,
                    &nvs_sh,
                    &bs_sh,
                    c.tree_mode,
                    @intCast(c.ratio),
                    c.p0,
                    c.nb_blk_limit,
                    @intCast(c.ns),
                    if (c.check_ch) @as(c_int, @intCast(c.ch)) else null,
                ),
                .v2_ok = okOf(op_contract.validate(&lq.TREE_DEC_PARTS_CONTRACT, .metal, &f, .{
                    .p0 = c.p0,
                    .ratio = c.ratio,
                    .scale = 0.0625,
                    .nb_blk_limit = c.nb_blk_limit,
                    .ns = c.ns,
                    .ch = c.ch,
                    .tree_mode = c.tree_mode,
                })),
            };
        }
        const allowed = [_]AllowedDiff{
            .{ .name = "l275_hk_lt_p0_bounds", .v1_ok = true, .v2_ok = false, .reason = "v2 stricter, bounds (v1 lacks hk.shape[2] >= p0 check)" },
            .{ .name = "l275_hv_lt_p0_bounds", .v1_ok = true, .v2_ok = false, .reason = "v2 stricter, bounds (v1 lacks hv.shape[2] >= p0 check)" },
            .{ .name = "l275_q5_ch64_v1_uses_64", .v1_ok = true, .v2_ok = false, .reason = "v2 pins CH=32; v1 selects CH=64 for q_len 2..16" },
            .{ .name = "l275_misaligned_pacc_off4", .v1_ok = true, .v2_ok = false, .reason = "v2 enforces 16B float4 alignment on pacc" },
        };
        try rg.checkRefusalGrid(&out, &allowed);
    }
}

test "pkg-d-refusal-parity: QSA L760 dense_causal_nax_i8_paired matches v1 refusal grid" {
    const lq = qsa.legacy_qsa;
    {
        const Case = struct {
            name: []const u8,
            q_len: i32 = 64,
            k_len: i32 = 64,
            offset: i32 = 0,
            hq: i32 = 16,
            hkv: i32 = 2,
            off: usize = 0,
        };
        const cases = [_]Case{
            .{ .name = "l760_q0_under", .q_len = 0 },
            .{ .name = "l760_q1_under_pair", .q_len = 1 },
            .{ .name = "l760_q2_at_min", .q_len = 2 },
            .{ .name = "l760_q64_tsv", .q_len = 64 },
            .{ .name = "l760_offset_neg1", .q_len = 64, .offset = -1 },
            .{ .name = "l760_offset_over", .q_len = 64, .k_len = 64, .offset = 1 },
            .{ .name = "l760_gqa_bad", .q_len = 64, .hq = 8, .hkv = 2 },
            .{ .name = "l760_misaligned_off2", .q_len = 64, .off = 2 },
        };
        var out: [cases.len]GridOutcome = undefined;
        for (cases, 0..) |c, i| {
            const qs_sh = [_]c_int{ 1, c.hq, c.q_len, 256 };
            const ks_sh = [_]c_int{ 1, c.hkv, c.k_len, 256 };
            const vs_sh = [_]c_int{ 1, c.hkv, c.k_len, 256 };
            const f = op_contract.Facts(lq.DenseCausalArg).init(.{
                .q_q = fakeFactsOff(&.{ 1, c.hq, c.q_len, 256 }, .int8, 1, c.off),
                .q_s = fakeFacts(&.{c.hq * @max(c.q_len, 0)}, .float32, 2),
                .k_q = fakeFacts(&.{ 1, c.hkv, c.k_len, 256 }, .int8, 3),
                .k_s = fakeFacts(&.{c.hkv * @max(c.k_len, 0)}, .float32, 4),
                .v_q = fakeFacts(&.{ 1, c.hkv, c.k_len, 256 }, .int8, 5),
                .vm = fakeFacts(&.{ 1, c.hkv, 256 }, .float32, 6),
                .out = fakeFacts(&.{ 1, c.hq, c.q_len, 256 }, .bfloat16, 7),
            });
            out[i] = .{
                .name = c.name,
                .v1_ok = v1.qsaDenseCausalNaxI8PairedOk(&qs_sh, &ks_sh, &vs_sh, @intCast(@max(c.hq * c.q_len, 0)), c.offset),
                .v2_ok = okOf(op_contract.validate(&lq.DENSE_CAUSAL_CONTRACT, .metal, &f, .{ .offset = c.offset, .scale = 0.0625 })),
            };
        }
        const allowed = [_]AllowedDiff{
            .{ .name = "l760_misaligned_off2", .v1_ok = true, .v2_ok = false, .reason = "v2 enforces 16B uint4 alignment on q_q" },
        };
        try rg.checkRefusalGrid(&out, &allowed);
    }
}

test "pkg-d-refusal-parity: writeFrozenTable emits valid Zig rows directly from v1" {
    const qs_sh_ok = [_]c_int{ 1, 16, 2, 256 };
    const qs_sh_bad = [_]c_int{ 1, 16, 1, 256 };
    const ks_sh = [_]c_int{ 1, 2, 64, 256 };
    const outcomes = [_]GridOutcome{
        .{ .name = "l760_q1_under_pair", .v1_ok = v1.qsaDenseCausalNaxI8PairedOk(&qs_sh_bad, &ks_sh, &ks_sh, 16, 0), .v2_ok = false },
        .{ .name = "l760_q2_at_min", .v1_ok = v1.qsaDenseCausalNaxI8PairedOk(&qs_sh_ok, &ks_sh, &ks_sh, 32, 0), .v2_ok = true },
    };
    var buf: [512]u8 = undefined;
    var w: std.Io.Writer = .fixed(&buf);
    try rg.writeFrozenTable(&w, "PKG_D_FROZEN_SAMPLE", &outcomes);
    const emitted = w.buffered();
    try std.testing.expect(std.mem.indexOf(u8, emitted, "pub const PKG_D_FROZEN_SAMPLE = [_]refusal_grid.FrozenRow{") != null);
    try std.testing.expect(std.mem.indexOf(u8, emitted, ".name = \"l760_q1_under_pair\", .v1_ok = false") != null);
    try std.testing.expect(std.mem.indexOf(u8, emitted, ".name = \"l760_q2_at_min\", .v1_ok = true") != null);
}
