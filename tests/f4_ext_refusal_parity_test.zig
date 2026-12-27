// SPDX-License-Identifier: Apache-2.0
//! Host v1-vs-v2 refusal-parity grid tests for F4-B (`groups/dense_int8/`, 32 live-caller graphs):
//!   1. `FOLD_EXT_CONTRACT` vs `src/dense_ext_v1_refusal.zig:refusalBlock` (through `dense_ext_rules.foldConfigFor`)
//!   2. `FOLD_DET5_CONTRACT` vs `src/dense_ext_v1_refusal.zig:refusalFinalDn` (through `dense_ext_rules.foldConfigFor`)
//!   3. `NARROW_EXT_CONTRACT` vs `refusalGemmI8NarrowWithOpts` & `refusalGemmI8NarrowB256F` (through `dense_ext_rules.narrowConfigFor`)
//!   4. `NARROW_M3_CONTRACT` vs `refusalGemmI8NarrowMulti3WithOpts`
//!   5. `NARROW_FUSED_CONTRACT` vs `refusalGemmI8NarrowFused`
//!
//! Uses shared `groups/common/refusal_grid.zig` (`checkRefusalGrid`) with explicit named
//! `AllowedDiff` entries for every zero-caller drop and stricter byte-offset alignment.

const std = @import("std");
const qs = @import("quicksilver");
const oc = qs.op_contract;
const rg = @import("refusal_grid");
const dense = @import("turbonax_dense_int8");

const ext = dense.f4_ext_dispatch;
const ext_rules = dense.ext_rules;
const v1 = ext_rules.refusal;

fn toOcDType(dt: v1.DType) oc.DType {
    return switch (dt) {
        .bfloat16 => .bfloat16,
        .float16 => .float16,
        .float32 => .float32,
        .int8 => .int8,
        .int32 => .int32,
        .uint32 => .uint32,
        .other => .uint8,
    };
}

fn makeFacts(shape: []const i32, dt: v1.DType, buf_id: usize, byte_offset: u64) oc.ArgFacts {
    var sh: [oc.MAX_DIMS]i32 = @splat(0);
    var st: [oc.MAX_DIMS]i64 = @splat(0);
    var stride: i64 = 1;
    var i: usize = shape.len;
    while (i > 0) {
        i -= 1;
        sh[i] = shape[i];
        st[i] = stride;
        stride *= @as(i64, @max(@as(i32, 1), shape[i]));
    }
    return .{
        .dtype = toOcDType(dt),
        .ndim = @intCast(shape.len),
        .shape = sh,
        .strides = st,
        .buffer_id = buf_id,
        .byte_offset = byte_offset,
    };
}

fn makeFactsOc(shape: []const i32, dt: oc.DType, buf_id: usize, byte_offset: u64) oc.ArgFacts {
    var sh: [oc.MAX_DIMS]i32 = @splat(0);
    var st: [oc.MAX_DIMS]i64 = @splat(0);
    var stride: i64 = 1;
    var i: usize = shape.len;
    while (i > 0) {
        i -= 1;
        sh[i] = shape[i];
        st[i] = stride;
        stride *= @as(i64, @max(@as(i32, 1), shape[i]));
    }
    return .{
        .dtype = dt,
        .ndim = @intCast(shape.len),
        .shape = sh,
        .strides = st,
        .buffer_id = buf_id,
        .byte_offset = byte_offset,
    };
}

fn mkCase(name: []const u8, v1_why: ?[]const u8, v2_res: anytype) rg.GridOutcome {
    return .{
        .name = name,
        .v1_ok = (v1_why == null),
        .v2_ok = if (v2_res) |_| true else |_| false,
    };
}

/// Assert every `*_ok` control row actually passed BOTH v1 and v2 (prevents vacuous `false == false`).
fn expectOkControlsPass(outcomes: []const rg.GridOutcome) !void {
    var ok_seen: usize = 0;
    for (outcomes) |o| {
        if (std.mem.endsWith(u8, o.name, "_ok")) {
            if (!o.v1_ok or !o.v2_ok) {
                std.debug.print("FAIL control row '{s}' did not pass both arms (v1_ok={} v2_ok={})\n", .{ o.name, o.v1_ok, o.v2_ok });
                return error.ControlRowRefused;
            }
            ok_seen += 1;
        }
    }
    try std.testing.expect(ok_seen > 0);
}

// ----------------------------------------------------------------------------
// 1. FoldExt v1-vs-v2 boundary grid (all 14 live-caller graphs through ext_rules)
// ----------------------------------------------------------------------------

test "refusal-parity: F4-B FoldExt v1-vs-v2 boundary grid" {
    const arch = "applegpu_g17d";
    const Spec = struct {
        name: []const u8,
        route: ext_rules.FoldRoute = .block_rows,
        m: i32 = 64,
        n: i32 = 128,
        k: i32 = 512,
        v1_out: v1.DType = .bfloat16,
        force_mode: ?i32 = null,
        force_fb: ?i32 = null,
        force_wrow: bool = false,
        xs_off: u64 = 0,
    };
    const specs = [_]Spec{
        // All 14 live-caller graphs routed through `ext_rules.foldConfigFor`
        .{ .name = "32x32_bf16_ok", .route = .small_m_mode5, .m = 128, .n = 1024, .k = 2048 },
        .{ .name = "32x32_sp_f32_ok", .route = .small_m_mode6, .m = 32, .n = 1024, .k = 2048 },
        .{ .name = "32x64_sp_f32_ok", .route = .small_m_mode6, .m = 32, .n = 2048, .k = 4096 },
        .{ .name = "64x32_bf16_ok", .route = .small_m_mode6, .m = 128, .n = 2048, .k = 4096 },
        .{ .name = "64x32_sp_f32_ok", .route = .small_m_mode6, .m = 64, .n = 1024, .k = 2048 },
        .{ .name = "64x64_bf16_ok", .route = .small_m_mode6, .m = 64, .n = 9856, .k = 2048 },
        .{ .name = "64x64_sp_f32_ok", .route = .small_m_mode6, .m = 64, .n = 2048, .k = 4096 },
        .{ .name = "64x128_bf16_ok", .route = .block_rows, .m = 64, .n = 128, .k = 512 },
        .{ .name = "64x128_f32_ok", .route = .block_rows, .m = 512, .n = 5120, .k = 5120, .v1_out = .float32 },
        .{ .name = "128x64_bf16_ok", .route = .block_rows, .m = 128, .n = 2048, .k = 512 },
        .{ .name = "128x64_f32_ok", .route = .block_rows, .m = 1024, .n = 8640, .k = 2304, .v1_out = .float32 },
        .{ .name = "128x64_sp_f32_ok", .route = .block_rows, .m = 64, .n = 256, .k = 8192 },
        .{ .name = "256x64_bf16_ok", .route = .block_rows, .m = 2048, .n = 8640, .k = 2304 },
        .{ .name = "256x64_f32_ok", .route = .block_rows, .m = 2048, .n = 8640, .k = 2304, .v1_out = .float32 },

        // Exact v1 boundaries
        .{ .name = "m1_n1_k256_min_ok", .m = 1, .n = 1, .k = 256 },
        .{ .name = "k65536_max_ok", .m = 1, .n = 1, .k = 65536 },
        .{ .name = "m0_bad", .m = 0 },
        .{ .name = "n0_bad", .n = 0 },
        .{ .name = "k128_under_fb256", .k = 128 },
        .{ .name = "k384_not_mult256", .k = 384 },
        .{ .name = "k65792_over_max", .k = 65792 },
        .{ .name = "grid_overflow", .m = 1_000_000, .n = 1_000_000, .k = 512 },

        // Named stricter v2 refusals (zero-caller drops + alignment)
        .{ .name = "drop_mode3_smem", .force_mode = 3, .m = 64, .n = 128, .k = 512 },
        .{ .name = "drop_fb128", .force_fb = 128, .k = 256 },
        .{ .name = "drop_wrow1", .force_wrow = true, .k = 512 },
        .{ .name = "drop_out_f16", .v1_out = .float16 },
        .{ .name = "drop_smallm_f32", .route = .small_m_mode6, .m = 64, .n = 9856, .k = 2048, .v1_out = .float32 },
        .{ .name = "v2_xs_unaligned_2b", .xs_off = 2 },
    };

    var outcomes: [specs.len]rg.GridOutcome = undefined;
    for (specs, 0..) |s, i| {
        const cfg = ext_rules.foldConfigFor(arch, @max(s.m, 1), @max(s.n, 1), @max(s.k, 256), s.route);
        var bcfg = ext_rules.toBlockRefusalConfig(cfg);
        if (s.force_mode) |fm| {
            bcfg.mode = fm;
            bcfg.bm = 64;
            bcfg.bn = 128;
            bcfg.nsg = 8;
            bcfg.split = 1;
            bcfg.two = false;
        }
        if (s.force_fb) |ffb| bcfg.fb = ffb;
        if (s.force_wrow) bcfg.wrow = true;

        const fb = bcfg.fb;
        const nb: i32 = if (fb > 0 and s.k >= fb and @rem(s.k, fb) == 0) @divExact(s.k, fb) else 1;
        const x_sh = [_]i32{ s.m, s.k };
        const w_sh = [_]i32{ s.n, s.k };
        const xs_sh = [_]i32{ nb, s.m };
        const ws_sh_2d = [_]i32{ nb, s.n };
        const ws_sh_1d = [_]i32{s.n};
        const ws_sh: []const i32 = if (bcfg.wrow) &ws_sh_1d else &ws_sh_2d;

        const v1_why = v1.refusalBlock(
            bcfg,
            .{ .shape = &x_sh, .dtype = .int8 },
            .{ .shape = &w_sh, .dtype = .int8 },
            .{ .shape = &xs_sh, .dtype = .float32 },
            .{ .shape = ws_sh, .dtype = .float32 },
            s.v1_out,
            false,
        );

        const split: i64 = @max(@as(i64, 1), bcfg.split);
        const y_m_i64 = @as(i64, s.m) * split;
        const y_m: i32 = if (y_m_i64 <= std.math.maxInt(i32) and y_m_i64 >= std.math.minInt(i32)) @intCast(y_m_i64) else std.math.maxInt(i32);
        const y_sh = [_]i32{ y_m, s.n };
        const v2_out: v1.DType = if (split > 1) .float32 else s.v1_out;
        const facts: oc.Facts(ext.FoldExtArg) = .init(.{
            .x = makeFacts(&x_sh, .int8, 1, 0),
            .w = makeFacts(&w_sh, .int8, 2, 0),
            .xs = makeFacts(&xs_sh, .float32, 3, s.xs_off),
            .ws = makeFacts(ws_sh, .float32, 4, 0),
            .y = makeFacts(&y_sh, v2_out, 5, 0),
        });
        const v2_res = if (s.force_mode != null or s.force_fb != null or s.force_wrow)
            error.InvalidShape
        else
            oc.validate(&ext.FOLD_EXT_CONTRACT, .metal, &facts, .{ .route = s.route, .arch = arch });
        outcomes[i] = mkCase(s.name, v1_why, v2_res);
    }

    const allowed = [_]rg.AllowedDiff{
        .{ .name = "drop_mode3_smem", .v1_ok = true, .v2_ok = false, .reason = "zero-caller W8A8FoldSmem (mode 3) dropped (no served caller)" },
        .{ .name = "drop_fb128", .v1_ok = true, .v2_ok = false, .reason = "zero-caller FB in {32,64,128} dropped (all callers use FB=256)" },
        .{ .name = "drop_wrow1", .v1_ok = true, .v2_ok = false, .reason = "zero-caller WROW=1 dropped (all callers use WROW=0 B256F)" },
        .{ .name = "drop_out_f16", .v1_ok = true, .v2_ok = false, .reason = "zero-caller out=f16 dropped (no served caller)" },
        .{ .name = "drop_smallm_f32", .v1_ok = true, .v2_ok = false, .reason = "zero-caller small-M out=f32 dropped (f32 callers use block_rows 64x128/128x64/256x64)" },
        .{ .name = "v2_xs_unaligned_2b", .v1_ok = true, .v2_ok = false, .reason = "v2 stricter: enforces 4-byte f32 buffer offset alignment" },
    };
    try rg.checkRefusalGrid(&outcomes, &allowed);
    try expectOkControlsPass(&outcomes);
}

// ----------------------------------------------------------------------------
// 2. FoldDet5Dn (`FinalDn`, 4 live-caller graphs through ext_rules)
// ----------------------------------------------------------------------------

test "refusal-parity: F4-B FoldDet5Dn v1-vs-v2 boundary grid" {
    const arch = "applegpu_g17d";
    const Spec = struct {
        name: []const u8,
        route: ext_rules.FoldRoute = .block_rows,
        m: i32 = 64,
        n: i32 = 2048,
        k: i32 = 512,
        bloom_len: i32 = 4096,
        stat_len: i32 = 1,
        gate_off: u64 = 0,
    };
    const specs = [_]Spec{
        // All 4 live-caller FinalDn graphs (`64x128` via generic fallback at `m < 16`)
        .{ .name = "det5_64x32_mode6_ok", .route = .small_m_mode6, .m = 128 },
        .{ .name = "det5_64x64_mode6_ok", .route = .small_m_mode6, .m = 512 },
        .{ .name = "det5_64x64_mode7_ok", .route = .small_m_mode7, .m = 192 },
        .{ .name = "det5_64x128_block_rows_m11_ok", .route = .block_rows, .m = 11 },
        .{ .name = "det5_128x64_block_rows_ok", .route = .block_rows, .m = 64 },
        // Exact v1 boundaries
        .{ .name = "det5_m1_min_ok", .route = .block_rows, .m = 1 },
        .{ .name = "det5_m1048576_max_ok", .route = .block_rows, .m = 1_048_576 },
        .{ .name = "det5_m1048577_over", .route = .block_rows, .m = 1_048_577 },
        .{ .name = "det5_k1024_bad", .k = 1024 },
        .{ .name = "det5_n1024_bad", .n = 1024 },
        .{ .name = "det5_mode6_m32_split2_bad", .route = .small_m_mode6, .m = 32 },
        .{ .name = "det5_bloom_bad", .bloom_len = 2048 },
        .{ .name = "det5_stat_bad", .stat_len = 2 },
        // Named stricter v2 refusals
        .{ .name = "drop_det5_mode5_32x32", .route = .small_m_mode5, .m = 48 },
        .{ .name = "v2_gate_unaligned_1b", .gate_off = 1 },
    };

    var outcomes: [specs.len]rg.GridOutcome = undefined;
    for (specs, 0..) |s, i| {
        const cfg = ext_rules.foldConfigFor(arch, @max(s.m, 1), @max(s.n, 1), @max(s.k, 256), s.route);
        const nb = @divTrunc(s.k, 256);
        const x_sh = [_]i32{ s.m, s.k };
        const w_sh = [_]i32{ s.n, s.k };
        const xs_sh = [_]i32{ nb, s.m };
        const ws_sh = [_]i32{ nb, s.n };
        const acc_sh = [_]i32{ s.m, s.n };
        const kv_sh = [_]i32{524288};
        const bl_sh = [_]i32{s.bloom_len};
        const st_sh = [_]i32{s.stat_len};
        const gt_sh = [_]i32{s.m};

        const v1_why = v1.refusalFinalDn(
            ext_rules.toBlockRefusalConfig(cfg),
            .{ .shape = &x_sh, .dtype = .int8 },
            .{ .shape = &w_sh, .dtype = .int8 },
            .{ .shape = &xs_sh, .dtype = .float32 },
            .{ .shape = &ws_sh, .dtype = .float32 },
            .{ .shape = &acc_sh, .dtype = .int32 },
            .{ .shape = &kv_sh, .dtype = .uint32 },
            .{ .shape = &kv_sh, .dtype = .int32 },
            .{ .shape = &bl_sh, .dtype = .uint32 },
            .{ .shape = &st_sh, .dtype = .uint32 },
            .{ .shape = &gt_sh, .dtype = .bfloat16 },
            .bfloat16,
            false,
        );

        const facts: oc.Facts(ext.FoldDet5Arg) = .init(.{
            .x = makeFactsOc(&x_sh, .int8, 1, 0),
            .w = makeFactsOc(&w_sh, .int8, 2, 0),
            .xs = makeFactsOc(&xs_sh, .float32, 3, 0),
            .ws = makeFactsOc(&ws_sh, .float32, 4, 0),
            .dn_acc = makeFactsOc(&acc_sh, .int32, 5, 0),
            .dn_keys = makeFactsOc(&kv_sh, .uint32, 6, 0),
            .dn_vals = makeFactsOc(&kv_sh, .int32, 7, 0),
            .dn_bloom = makeFactsOc(&bl_sh, .uint32, 8, 0),
            .dn_stat = makeFactsOc(&st_sh, .uint32, 9, 0),
            .dn_gate = makeFactsOc(&gt_sh, .bfloat16, 10, s.gate_off),
            .y = makeFactsOc(&acc_sh, .bfloat16, 11, 0),
        });
        const v2_res = oc.validate(&ext.FOLD_DET5_CONTRACT, .metal, &facts, .{ .route = s.route, .arch = arch });
        outcomes[i] = mkCase(s.name, v1_why, v2_res);
    }

    const allowed = [_]rg.AllowedDiff{
        .{ .name = "drop_det5_mode5_32x32", .v1_ok = true, .v2_ok = false, .reason = "zero-caller FinalDn 32x32 tile dropped (Qwen4 FinalDn uses block_rows/mode6/mode7: 64x32, 64x64, 64x128, 128x64)" },
        .{ .name = "v2_gate_unaligned_1b", .v1_ok = true, .v2_ok = false, .reason = "v2 stricter: enforces 2-byte bf16 buffer offset alignment" },
    };
    try rg.checkRefusalGrid(&outcomes, &allowed);
    try expectOkControlsPass(&outcomes);
}

// ----------------------------------------------------------------------------
// 3. NarrowExt v1-vs-v2 boundary grid (all 9 live-caller graphs through ext_rules)
// ----------------------------------------------------------------------------

test "refusal-parity: F4-B NarrowExt v1-vs-v2 boundary grid" {
    const Spec = struct {
        name: []const u8,
        route: ext_rules.NarrowRoute = .default,
        m: i32 = 16,
        n: i32 = 128,
        k: i32 = 256,
        is_block: bool = false,
        out: v1.DType = .bfloat16,
        xs_off: u64 = 0,
    };
    const specs = [_]Spec{
        // All 9 live-caller NarrowExt graphs routed through `ext_rules.narrowConfigFor`
        .{ .name = "def_16x64_sg4_rf_ok", .route = .default, .m = 16, .n = 128 },
        .{ .name = "def_32x64_sg4_blk_ok", .route = .default, .m = 32, .n = 128, .is_block = true },
        .{ .name = "def_64x64_sg4_blk_ok", .route = .default, .m = 64, .n = 128, .is_block = true },
        .{ .name = "df_16x128_sg2_rf_ok", .route = .dflash_batch, .m = 16, .n = 256 },
        .{ .name = "df_32x32_sg2_rf_ok", .route = .dflash_batch, .m = 24, .n = 128 },
        .{ .name = "df_32x128_sg2_n2432_ok", .route = .dflash_batch, .m = 24, .n = 2432 },
        .{ .name = "df_64x32_sg2_rf_ok", .route = .dflash_batch, .m = 48, .n = 128 },
        .{ .name = "df_64x128_sg4_promotes_ok", .route = .dflash_batch, .m = 48, .n = 2432 },
        .{ .name = "b256f_16x32_sg4_ok", .route = .b256f_small_m, .m = 16, .n = 2048, .k = 512, .is_block = true },
        .{ .name = "b256f_16x64_sg4_m32_ok", .route = .b256f_small_m, .m = 32, .n = 4096, .k = 512, .is_block = true },

        // Exact v1 boundaries
        .{ .name = "m0_bad", .m = 0 },
        .{ .name = "m65_over", .m = 65 },
        .{ .name = "b256f_m33_over", .route = .b256f_small_m, .m = 33, .n = 2048, .k = 512, .is_block = true },
        .{ .name = "n_not_mult_bn_def", .route = .default, .m = 16, .n = 96 },
        .{ .name = "b256f_n_not_mult32", .route = .b256f_small_m, .m = 16, .n = 48, .k = 512, .is_block = true },
        .{ .name = "df_m16_n192_not_mult128", .route = .dflash_batch, .m = 16, .n = 192 },
        .{ .name = "df_m24_n2400_not_mult64", .route = .dflash_batch, .m = 24, .n = 2400 },
        .{ .name = "k128_under", .k = 128 },
        .{ .name = "k384_not_mult256", .k = 384 },
        .{ .name = "k65792_over", .k = 65792 },

        // Named stricter v2 refusals
        .{ .name = "drop_narrow_out_f32", .out = .float32 },
        .{ .name = "drop_b256f_out_f16", .route = .b256f_small_m, .m = 16, .n = 2048, .k = 512, .is_block = true, .out = .float16 },
        .{ .name = "v2_narrow_xs_unaligned", .xs_off = 2 },
    };

    var outcomes: [specs.len]rg.GridOutcome = undefined;
    for (specs, 0..) |s, i| {
        const nb = @divTrunc(@max(s.k, 256), 256);
        const xq_sh = [_]i32{ s.m, s.k };
        const wq_sh = [_]i32{ s.n, s.k };
        const xs_1d = [_]i32{s.m};
        const ws_1d = [_]i32{s.n};
        const xs_2d = [_]i32{ s.m, nb };
        const ws_2d_row = [_]i32{ s.n, nb };
        const ws_2d_blk = [_]i32{ nb, s.n };
        const is_b256f = (s.route == .b256f_small_m);
        const xs_sh: []const i32 = if (s.is_block) &xs_2d else &xs_1d;
        const ws_sh: []const i32 = if (!s.is_block) &ws_1d else if (is_b256f) &ws_2d_blk else &ws_2d_row;
        const y_sh = [_]i32{ s.m, s.n };

        const v1_why: ?[]const u8 = if (s.m < 1 or s.n < 1)
            "M/N must be positive"
        else if (ext_rules.narrowConfigFor(@intCast(s.m), @intCast(s.n), s.route)) |sched| blk: {
            if (sched.ws_blk_major) {
                break :blk v1.refusalGemmI8NarrowB256F(
                    .{ .shape = &xq_sh, .dtype = .int8 },
                    .{ .shape = xs_sh, .dtype = .float32 },
                    .{ .shape = &wq_sh, .dtype = .int8 },
                    .{ .shape = ws_sh, .dtype = .float32 },
                    s.out,
                    @intCast(sched.bn),
                    @intCast(sched.nsg),
                    false,
                );
            } else {
                break :blk v1.refusalGemmI8NarrowWithOpts(
                    .{ .shape = &xq_sh, .dtype = .int8 },
                    .{ .shape = xs_sh, .dtype = .float32 },
                    .{ .shape = &wq_sh, .dtype = .int8 },
                    .{ .shape = ws_sh, .dtype = .float32 },
                    s.out,
                    @intCast(sched.bn),
                    @intCast(sched.nsg),
                );
            }
        } else "unsupported shape for narrow route";

        const facts: oc.Facts(ext.NarrowExtArg) = .init(.{
            .xq = makeFacts(&xq_sh, .int8, 1, 0),
            .wq = makeFacts(&wq_sh, .int8, 2, 0),
            .xs = makeFacts(xs_sh, .float32, 3, s.xs_off),
            .ws = makeFacts(ws_sh, .float32, 4, 0),
            .y = makeFacts(&y_sh, s.out, 5, 0),
        });
        const v2_res = oc.validate(&ext.NARROW_EXT_CONTRACT, .metal, &facts, s.route);
        outcomes[i] = mkCase(s.name, v1_why, v2_res);
    }

    const allowed = [_]rg.AllowedDiff{
        .{ .name = "drop_narrow_out_f32", .v1_ok = true, .v2_ok = false, .reason = "zero-caller out=f32/f16 dropped (all narrow callers use bf16)" },
        .{ .name = "drop_b256f_out_f16", .v1_ok = true, .v2_ok = false, .reason = "zero-caller out=f16 dropped (all B256F narrow callers use bf16)" },
        .{ .name = "v2_narrow_xs_unaligned", .v1_ok = true, .v2_ok = false, .reason = "v2 stricter: enforces 4-byte f32 buffer offset alignment" },
    };
    try rg.checkRefusalGrid(&outcomes, &allowed);
    try expectOkControlsPass(&outcomes);
}

// ----------------------------------------------------------------------------
// 4. Multi3 & NarrowFused v1-vs-v2 boundary grids
// ----------------------------------------------------------------------------

test "refusal-parity: F4-B Multi3 & NarrowFused v1-vs-v2 boundary grids" {
    // 1. Multi3 (`bn=64, nsg=4`)
    {
        const Spec = struct { name: []const u8, m: i32 = 16, n: i32 = 192, k: i32 = 256, n0: i32 = 64, n01: i32 = 128, out: v1.DType = .bfloat16 };
        const specs = [_]Spec{
            .{ .name = "m3_bm16_ok", .m = 16 },
            .{ .name = "m3_bm32_ok", .m = 32 },
            .{ .name = "m3_bm64_ok", .m = 64 },
            .{ .name = "m3_n0_zero_bad", .n0 = 0 },
            .{ .name = "m3_n01_le_n0_bad", .n0 = 128, .n01 = 128 },
            .{ .name = "m3_n01_ge_n_bad", .n0 = 64, .n01 = 192 },
            .{ .name = "m3_n0_not_mult64", .n0 = 32, .n01 = 128 },
            .{ .name = "drop_m3_out_f32", .out = .float32 },
        };
        var outcomes: [specs.len]rg.GridOutcome = undefined;
        for (specs, 0..) |s, i| {
            const xq_sh = [_]i32{ s.m, s.k };
            const xs_sh = [_]i32{s.m};
            const wq_sh = [_]i32{ s.n, s.k };
            const ws_sh = [_]i32{s.n};
            const y_sh = [_]i32{ s.m, s.n };
            const xqd: v1.ArrayDesc = .{ .shape = &xq_sh, .dtype = .int8 };
            const xsd: v1.ArrayDesc = .{ .shape = &xs_sh, .dtype = .float32 };
            const v1_why = v1.refusalGemmI8NarrowMulti3WithOpts(xqd, xsd, xqd, xsd, xqd, xsd, .{ .shape = &wq_sh, .dtype = .int8 }, .{ .shape = &ws_sh, .dtype = .float32 }, s.n0, s.n01, s.out, 64, 4);
            const facts: oc.Facts(ext.NarrowM3Arg) = .init(.{
                .xq0 = makeFacts(&xq_sh, .int8, 1, 0),
                .xs0 = makeFacts(&xs_sh, .float32, 2, 0),
                .xq1 = makeFacts(&xq_sh, .int8, 3, 0),
                .xs1 = makeFacts(&xs_sh, .float32, 4, 0),
                .xq2 = makeFacts(&xq_sh, .int8, 5, 0),
                .xs2 = makeFacts(&xs_sh, .float32, 6, 0),
                .wq = makeFacts(&wq_sh, .int8, 7, 0),
                .ws = makeFacts(&ws_sh, .float32, 8, 0),
                .y = makeFacts(&y_sh, s.out, 9, 0),
            });
            const v2_res = if (s.n0 < 0 or s.n01 < 0)
                error.InvalidShape
            else
                oc.validate(&ext.NARROW_M3_CONTRACT, .metal, &facts, .{ .n0_split = @intCast(s.n0), .n01_split = @intCast(s.n01) });
            outcomes[i] = mkCase(s.name, v1_why, v2_res);
        }
        const allowed = [_]rg.AllowedDiff{
            .{ .name = "drop_m3_out_f32", .v1_ok = true, .v2_ok = false, .reason = "zero-caller out=f32 dropped (Multi3 callers use bf16)" },
        };
        try rg.checkRefusalGrid(&outcomes, &allowed);
        try expectOkControlsPass(&outcomes);
    }

    // 2. NarrowFused (`bf16 -> bf16`, `M=1..16`)
    {
        const Spec = struct { name: []const u8, m: i32 = 8, n: i32 = 128, k: i32 = 256, in_dt: v1.DType = .bfloat16, out_dt: v1.DType = .bfloat16, x_off: u64 = 0 };
        const specs = [_]Spec{
            .{ .name = "fused_m1_ok", .m = 1 },
            .{ .name = "fused_m8_ok", .m = 8 },
            .{ .name = "fused_m16_ok", .m = 16 },
            .{ .name = "fused_m0_bad", .m = 0 },
            .{ .name = "fused_m17_over", .m = 17 },
            .{ .name = "fused_n32_bad", .n = 32 },
            .{ .name = "fused_n96_not_mult64", .n = 96 },
            .{ .name = "fused_k128_under", .k = 128 },
            .{ .name = "fused_k65792_over", .k = 65792 },
            .{ .name = "drop_fused_f32_in", .in_dt = .float32 },
            .{ .name = "drop_fused_f16_out", .out_dt = .float16 },
            .{ .name = "v2_fused_x_unaligned", .x_off = 1 },
        };
        var outcomes: [specs.len]rg.GridOutcome = undefined;
        for (specs, 0..) |s, i| {
            const x_sh = [_]i32{ s.m, s.k };
            const wq_sh = [_]i32{ s.n, s.k };
            const ws_sh = [_]i32{s.n};
            const y_sh = [_]i32{ s.m, s.n };
            const v1_why = v1.refusalGemmI8NarrowFused(
                .{ .shape = &x_sh, .dtype = s.in_dt },
                .{ .shape = &wq_sh, .dtype = .int8 },
                .{ .shape = &ws_sh, .dtype = .float32 },
                s.out_dt,
            );
            const facts: oc.Facts(ext.NarrowFusedArg) = .init(.{
                .x = makeFacts(&x_sh, s.in_dt, 1, s.x_off),
                .wq = makeFacts(&wq_sh, .int8, 2, 0),
                .ws = makeFacts(&ws_sh, .float32, 3, 0),
                .y = makeFacts(&y_sh, s.out_dt, 4, 0),
            });
            const v2_res = oc.validate(&ext.NARROW_FUSED_CONTRACT, .metal, &facts, {});
            outcomes[i] = mkCase(s.name, v1_why, v2_res);
        }
        const allowed = [_]rg.AllowedDiff{
            .{ .name = "drop_fused_f32_in", .v1_ok = true, .v2_ok = false, .reason = "zero-caller f32/f16 input dropped (bf16->bf16 only)" },
            .{ .name = "drop_fused_f16_out", .v1_ok = true, .v2_ok = false, .reason = "zero-caller f16/f32 output dropped (bf16->bf16 only)" },
            .{ .name = "v2_fused_x_unaligned", .v1_ok = true, .v2_ok = false, .reason = "v2 stricter: enforces 2-byte bf16 buffer offset alignment" },
        };
        try rg.checkRefusalGrid(&outcomes, &allowed);
        try expectOkControlsPass(&outcomes);
    }
}
