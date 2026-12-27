// SPDX-License-Identifier: Apache-2.0
//! Host v1-vs-v2 refusal-parity grid test for F4-A (`DenseInt8RfGemmCore`, `gemm.metal` MODE 0/1).
//!
//! Calls the real v1 host predicate (`src/dense_rf_v1_refusal.zig`, delegated directly by
//! `src/root.zig:refusal`) with schedules derived from the single shared owner
//! (`src/dense_rf_rules.zig:rfConfigFor`), and checks every boundary against
//! `GEMM_MODE01_CONTRACT` (paired with `DENSE_SPLITK_REDUCE_CONTRACT` on split-K rows so
//! `xs`/`ws` are validated end-to-end) using the shared `groups/common/refusal_grid.zig`
//! helper. Every control row asserts `v1_ok and v2_ok`, and every zero-caller dropped
//! GLM shape, dropped `no_dead_tg` setting, or stricter v2 check is named in `AllowedDiff`.

const std = @import("std");
const qs = @import("quicksilver");
const oc = qs.op_contract;
const rg = @import("refusal_grid");
const dense = @import("turbonax_dense_int8");

const rf = dense.rf_dispatch;
const rules = dense.rf_rules;
const v1 = rules.refusal;
const splitk = dense.dense_splitk;

fn toOcDType(dt: v1.DType) oc.DType {
    return switch (dt) {
        .bfloat16 => .bfloat16,
        .float16 => .float16,
        .float32 => .float32,
        .int8 => .int8,
        .int32 => .int32,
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

const CaseSpec = struct {
    name: []const u8,
    kind: rules.tune.Kind = .int8,
    route: rules.RfRoute = .default,
    arch: []const u8 = "applegpu_g17d",
    m: i32 = 64,
    n: i32 = 128,
    k: i32 = 256,
    v1_no_dead_tg: bool = false,
    v1_out: v1.DType = .bfloat16,
    v2_out: ?v1.DType = null,
    x_dt: ?v1.DType = null,
    w_dt: ?v1.DType = null,
    xs_len: ?i32 = null,
    ws_len: ?i32 = null,
    xs_dt: v1.DType = .float32,
    ws_dt: v1.DType = .float32,
    omit_scales: bool = false,
    pass_scales_on_bf16: bool = false,
    xs_offset: u64 = 0,
};

fn evalCase(s: CaseSpec) rg.GridOutcome {
    const cfg_opt = rules.rfConfigFor(s.arch, s.kind, @intCast(s.m), @intCast(s.n), @intCast(s.k), s.route);
    const cfg = cfg_opt orelse rules.tune.fallback;
    const x_dt = s.x_dt orelse (if (s.kind == .int8) v1.DType.int8 else v1.DType.bfloat16);
    const w_dt = s.w_dt orelse (if (s.kind == .int8) v1.DType.int8 else v1.DType.bfloat16);
    const x_sh = [_]i32{ s.m, s.k };
    const w_sh = [_]i32{ s.n, s.k };
    const xs_sh = [_]i32{s.xs_len orelse s.m};
    const ws_sh = [_]i32{s.ws_len orelse s.n};

    const give_scales = (s.kind == .int8 and !s.omit_scales) or (s.kind == .bf16 and s.pass_scales_on_bf16);
    const v1_xs: ?v1.ArrayDesc = if (give_scales) .{ .shape = &xs_sh, .dtype = s.xs_dt } else null;
    const v1_ws: ?v1.ArrayDesc = if (give_scales) .{ .shape = &ws_sh, .dtype = s.ws_dt } else null;
    const v1_ok = if (cfg_opt == null) false else (v1.refusalGemmMode01(
        if (s.kind == .int8) .int8 else .bf16,
        rules.toRefusalConfig(cfg),
        .{ .shape = &x_sh, .dtype = x_dt },
        .{ .shape = &w_sh, .dtype = w_dt },
        v1_xs,
        v1_ws,
        s.v1_out,
        s.v1_no_dead_tg,
    ) == null);

    const split_u8: u8 = @intCast(cfg.split);
    const v2_stage1_out_dt = s.v2_out orelse (if (cfg.split > 1)
        (if (s.kind == .int8) v1.DType.int32 else v1.DType.float32)
    else
        s.v1_out);
    const y_m_i64 = @as(i64, s.m) * @as(i64, cfg.split);
    const y_m: i32 = if (y_m_i64 <= std.math.maxInt(i32) and y_m_i64 >= std.math.minInt(i32)) @intCast(y_m_i64) else std.math.maxInt(i32);
    const stage1_y_sh = [_]i32{ y_m, s.n };
    const final_y_sh = [_]i32{ s.m, s.n };

    const stage1_has_scales = ((s.kind == .int8) and (cfg.split == 1) and !s.omit_scales) or
        ((s.kind == .bf16) and s.pass_scales_on_bf16);

    const facts: oc.Facts(rf.GemmMode01Arg) = .init(.{
        .x = makeFacts(&x_sh, x_dt, 1, 0),
        .w = makeFacts(&w_sh, w_dt, 2, 0),
        .xs = if (stage1_has_scales) makeFacts(&xs_sh, s.xs_dt, 3, s.xs_offset) else null,
        .ws = if (stage1_has_scales) makeFacts(&ws_sh, s.ws_dt, 4, 0) else null,
        .y = makeFacts(&stage1_y_sh, v2_stage1_out_dt, 5, 0),
    });
    const stage1_ok = if (oc.validate(&rf.GEMM_MODE01_CONTRACT, .metal, &facts, .{
        .route = s.route,
        .arch = s.arch,
    })) |_| true else |_| false;

    // For split-K calls, pair GEMM_MODE01_CONTRACT with DENSE_SPLITK_REDUCE_CONTRACT so
    // `xs`/`ws` (on int8) and final output dtype (`bf16`/`f16`/`f32`) are validated together.
    var v2_ok = stage1_ok;
    if (v2_ok and cfg.split > 1) {
        const red_mode: splitk.SplitKReduceMode = if (s.kind == .int8) .i32_scale else .plain_f32;
        const red_has_scales = (s.kind == .int8 and !s.omit_scales);
        const red_facts: oc.Facts(splitk.DenseSplitKReduceArg) = .init(.{
            .part = makeFacts(&stage1_y_sh, v2_stage1_out_dt, 5, 0),
            .xs = if (red_has_scales) makeFacts(&xs_sh, s.xs_dt, 3, s.xs_offset) else null,
            .ws = if (red_has_scales) makeFacts(&ws_sh, s.ws_dt, 4, 0) else null,
            .y = makeFacts(&final_y_sh, s.v1_out, 6, 0),
        });
        v2_ok = if (oc.validate(&splitk.DENSE_SPLITK_REDUCE_CONTRACT, .metal, &red_facts, .{
            .mode = red_mode,
            .n_splits = split_u8,
        })) |_| true else |_| false;
    }

    return .{
        .name = s.name,
        .v1_ok = v1_ok,
        .v2_ok = v2_ok,
    };
}

test "refusal-parity: F4-A GemmMode01 v1-vs-v2 boundary grid" {
    const specs = [_]CaseSpec{
        // Accepted live-caller INT8 RF tiles via rfConfigFor (all 8 unsplit tiles x {bf16,f16,f32} + 3 split-K)
        .{ .name = "i8_32x128_bf16_ok", .route = .dflash_batch, .m = 24, .n = 40960, .k = 256 },
        .{ .name = "i8_32x128_f16_ok", .route = .dflash_batch, .m = 24, .n = 40960, .k = 256, .v1_out = .float16 },
        .{ .name = "i8_32x128_f32_ok", .route = .dflash_batch, .m = 24, .n = 40960, .k = 256, .v1_out = .float32 },
        .{ .name = "i8_32x128_sp4_ok", .route = .dflash_batch, .m = 24, .n = 2304, .k = 4096 },
        .{ .name = "i8_64x128_sg4_bf16_ok", .m = 73, .n = 8640, .k = 2304 },
        .{ .name = "i8_64x128_sg4_f16_ok", .m = 73, .n = 8640, .k = 2304, .v1_out = .float16 },
        .{ .name = "i8_64x128_sg4_f32_ok", .m = 73, .n = 8640, .k = 2304, .v1_out = .float32 },
        .{ .name = "i8_64x128_sg4_sp4_m1_ok", .m = 16, .n = 64, .k = 2304 },
        .{ .name = "i8_64x128_sg4_sp2_bf16_ok", .m = 16, .n = 1024, .k = 2304 },
        .{ .name = "i8_64x128_sg4_sp2_f16_ok", .m = 16, .n = 1024, .k = 2304, .v1_out = .float16 },
        .{ .name = "i8_64x128_sg4_sp2_f32_ok", .m = 16, .n = 1024, .k = 2304, .v1_out = .float32 },
        .{ .name = "i8_64x128_sg8_bf16_ok", .m = 256, .n = 2048, .k = 2304 },
        .{ .name = "i8_64x128_sg8_f16_ok", .m = 256, .n = 2048, .k = 2304, .v1_out = .float16 },
        .{ .name = "i8_64x128_sg8_f32_ok", .m = 256, .n = 2048, .k = 2304, .v1_out = .float32 },
        .{ .name = "i8_128x64_sg8_bf16_ok", .m = 256, .n = 2304, .k = 3072 },
        .{ .name = "i8_128x64_sg8_f16_ok", .m = 256, .n = 2304, .k = 3072, .v1_out = .float16 },
        .{ .name = "i8_128x64_sg8_f32_ok", .m = 256, .n = 2304, .k = 3072, .v1_out = .float32 },
        .{ .name = "i8_128x64_sg8_sp2_ok", .m = 256, .n = 2304, .k = 9216 },
        .{ .name = "i8_128x128_sg8_bf16_ok", .m = 512, .n = 8640, .k = 2304 },
        .{ .name = "i8_128x128_sg8_f16_ok", .m = 512, .n = 8640, .k = 2304, .v1_out = .float16 },
        .{ .name = "i8_128x128_sg8_f32_ok", .m = 512, .n = 8640, .k = 2304, .v1_out = .float32 },
        .{ .name = "i8_128x128_fallback_ok", .arch = "", .m = 64, .n = 128, .k = 256 },
        .{ .name = "i8_256x64_sg8_bf16_ok", .m = 1024, .n = 4608, .k = 5120 },
        .{ .name = "i8_256x64_sg8_f16_ok", .m = 1024, .n = 4608, .k = 5120, .v1_out = .float16 },
        .{ .name = "i8_256x64_sg8_f32_ok", .m = 1024, .n = 4608, .k = 5120, .v1_out = .float32 },
        .{ .name = "i8_256x128_sg16_bf16_ok", .m = 2048, .n = 5120, .k = 8192 },
        .{ .name = "i8_256x128_sg16_f16_ok", .m = 2048, .n = 5120, .k = 8192, .v1_out = .float16 },
        .{ .name = "i8_256x128_sg16_f32_ok", .m = 2048, .n = 5120, .k = 8192, .v1_out = .float32 },
        .{ .name = "i8_128x256_sg16_bf16_ok", .m = 4096, .n = 1088, .k = 2304 },
        .{ .name = "i8_128x256_sg16_f16_ok", .m = 4096, .n = 1088, .k = 2304, .v1_out = .float16 },
        .{ .name = "i8_128x256_sg16_f32_ok", .m = 4096, .n = 1088, .k = 2304, .v1_out = .float32 },

        // Accepted live-caller BF16 -> F32 router tiles via rfConfigFor
        .{ .name = "bf16_32x32_sp9_router_ok", .kind = .bf16, .route = .router_small_m, .m = 16, .n = 128, .k = 2304, .v1_out = .float32 },
        .{ .name = "bf16_64x128_f32_ok", .kind = .bf16, .m = 512, .n = 128, .k = 2304, .v1_out = .float32 },
        .{ .name = "bf16_64x128_sp2_m1_ok", .kind = .bf16, .m = 1024, .n = 128, .k = 2304, .v1_out = .float32 },

        // Exact v1 boundary checks (at, under, over)
        .{ .name = "m1_n1_k64_min_ok", .m = 1, .n = 1, .k = 64 },
        .{ .name = "k65536_max_ok", .m = 1, .n = 1, .k = 65536 },
        // Crossing 65535 / 65536 threadgroups (bf16 default 64x128_sg4, m>=8192 -> swz=3, two=false)
        .{ .name = "tgs_65408_ok", .kind = .bf16, .m = 8192, .n = 128 * 511, .k = 64, .v1_out = .float32 },
        .{ .name = "tgs_65536_ok", .kind = .bf16, .m = 8192, .n = 128 * 512, .k = 64, .v1_out = .float32 },
        // Exact thread-count boundary (bf16 default 64x128_sg4, swz=3, two=true):
        // m=192 -> tm=3, g=3; n=715_827_200 -> tn=5_592_400 (divisible by gc=8) -> tg=16_777_200 -> 2_147_481_600 <= maxInt(i32) OK;
        // n=715_827_201 -> tn=5_592_401 -> padded to 5_592_408 -> tg=16_777_224 -> 2_147_484_672 > maxInt(i32) REFUSED.
        .{ .name = "threads_at_limit_ok", .kind = .bf16, .m = 192, .n = 715_827_200, .k = 64, .v1_out = .float32 },
        .{ .name = "threads_over_limit_bad", .kind = .bf16, .m = 192, .n = 715_827_201, .k = 64, .v1_out = .float32 },
        // Exact split M*N limit (bf16 router n=128, k=2304, m>=1024 -> split=2, mode=1):
        // 16_777_213 * 128 = 2_147_483_264 <= maxInt(i32)-256 (2_147_483_391) OK;
        // 16_777_214 * 128 = 2_147_483_392 > 2_147_483_391 REFUSED.
        .{ .name = "split_mn_at_limit_ok", .kind = .bf16, .m = 16_777_213, .n = 128, .k = 2304, .v1_out = .float32 },
        .{ .name = "split_mn_over_limit_bad", .kind = .bf16, .m = 16_777_214, .n = 128, .k = 2304, .v1_out = .float32 },

        .{ .name = "m0_bad", .m = 0 },
        .{ .name = "n0_bad", .n = 0 },
        .{ .name = "k63_under", .k = 63 },
        .{ .name = "k96_not_mult64", .k = 96 },
        .{ .name = "k65600_over_max", .k = 65600 },
        .{ .name = "k_not_div_split", .kind = .bf16, .route = .router_small_m, .m = 16, .n = 128, .k = 256, .v1_out = .float32 },
        .{ .name = "k_div_split_not_mult64", .route = .dflash_batch, .m = 24, .n = 128, .k = 4160 },
        .{ .name = "route_kind_mismatch_router", .kind = .int8, .route = .router_small_m, .m = 16, .n = 128, .k = 2304 },
        .{ .name = "route_kind_mismatch_dflash", .kind = .bf16, .route = .dflash_batch, .m = 24, .n = 2304, .k = 4096, .v1_out = .float32 },
        .{ .name = "grid_overflow", .m = 1_000_000, .n = 1_000_000, .k = 256 },
        .{ .name = "x_w_dtype_mismatch", .x_dt = .int8, .w_dt = .bfloat16 },
        .{ .name = "i8_missing_scales", .omit_scales = true },
        .{ .name = "i8_bad_xs_len", .xs_len = 63 },
        .{ .name = "i8_bad_ws_len", .ws_len = 127 },
        .{ .name = "i8_bad_xs_dtype", .xs_dt = .bfloat16 },
        .{ .name = "i8_bad_ws_dtype", .ws_dt = .float16 },
        // Split-K int8 xs/ws validation (paired with DENSE_SPLITK_REDUCE_CONTRACT)
        .{ .name = "split_i8_missing_scales", .m = 16, .n = 1024, .k = 2304, .omit_scales = true },
        .{ .name = "split_i8_bad_xs_len", .m = 16, .n = 1024, .k = 2304, .xs_len = 15 },
        .{ .name = "split_i8_bad_ws_len", .m = 16, .n = 1024, .k = 2304, .ws_len = 1023 },
        .{ .name = "split_i8_bad_xs_dtype", .m = 16, .n = 1024, .k = 2304, .xs_dt = .bfloat16 },
        .{ .name = "split_i8_bad_ws_dtype", .m = 16, .n = 1024, .k = 2304, .ws_dt = .float16 },

        // Named stricter v2 refusals: zero-caller GLM rows (`tune.zig:75-124`, `:135-136`, `:147-148`),
        // dropped `no_dead_tg` setting, bf16 non-f32 outputs, bf16 extra scales, and alignment.
        .{ .name = "drop_glm_bf16_qa_256x64", .kind = .bf16, .m = 8192, .n = 2048, .k = 6144, .v1_out = .float32 },
        .{ .name = "drop_glm_bf16_qb_128x256", .kind = .bf16, .m = 2048, .n = 16384, .k = 2048, .v1_out = .float32 },
        .{ .name = "drop_glm_bf16_kva_128x128_sg16", .kind = .bf16, .m = 2048, .n = 576, .k = 6144, .v1_out = .float32 },
        .{ .name = "drop_glm_bf16_wk_256x128_sp4", .kind = .bf16, .m = 4096, .n = 128, .k = 6144, .v1_out = .float32 },
        .{ .name = "drop_glm_bf16_dn_128x128_sp2", .kind = .bf16, .m = 1024, .n = 6144, .k = 12288, .v1_out = .float32 },
        .{ .name = "drop_glm_i8_kva_256x128_sp4", .kind = .int8, .m = 1024, .n = 576, .k = 6144, .v1_out = .bfloat16 },
        .{ .name = "drop_glm_i8_kva_128x128_sg16", .kind = .int8, .m = 2048, .n = 576, .k = 6144, .v1_out = .bfloat16 },
        .{ .name = "drop_glm_i8_wk_128x128_sp2", .kind = .int8, .m = 8192, .n = 128, .k = 6144, .v1_out = .bfloat16 },
        .{ .name = "drop_no_dead_tg_grid_diff", .kind = .bf16, .m = 192, .n = 715_827_201, .k = 64, .v1_no_dead_tg = true, .v1_out = .float32 },
        .{ .name = "drop_bf16_bf16_out", .kind = .bf16, .m = 64, .n = 128, .k = 2304, .v1_out = .bfloat16 },
        .{ .name = "drop_bf16_f16_out", .kind = .bf16, .m = 64, .n = 128, .k = 2304, .v1_out = .float16 },
        .{ .name = "bf16_extra_scales_refused", .kind = .bf16, .m = 64, .n = 128, .k = 2304, .v1_out = .float32, .pass_scales_on_bf16 = true },
        .{ .name = "bf16_32x32_sp9_n_not_128_bad", .kind = .bf16, .route = .router_small_m, .m = 16, .n = 64, .k = 2304, .v1_out = .float32 },
        .{ .name = "v2_xs_unaligned_2b", .xs_offset = 2 },
    };

    var outcomes: [specs.len]rg.GridOutcome = undefined;
    for (specs, 0..) |s, i| {
        const o = evalCase(s);
        outcomes[i] = o;
        if (std.mem.endsWith(u8, s.name, "_ok")) {
            if (!o.v1_ok or !o.v2_ok) {
                std.debug.print("FAIL control row {s} not accepted by both sides: v1_ok={} v2_ok={}\n", .{
                    s.name, o.v1_ok, o.v2_ok,
                });
                return error.ControlRowRejected;
            }
        }
    }

    const allowed = [_]rg.AllowedDiff{
        .{ .name = "drop_glm_bf16_qa_256x64", .v1_ok = true, .v2_ok = false, .reason = "zero-caller GLM bf16 tune.zig:78 dropped (v1 stays in tag v1.0.1)" },
        .{ .name = "drop_glm_bf16_qb_128x256", .v1_ok = true, .v2_ok = false, .reason = "zero-caller GLM bf16 tune.zig:81 dropped (v1 stays in tag v1.0.1)" },
        .{ .name = "drop_glm_bf16_kva_128x128_sg16", .v1_ok = true, .v2_ok = false, .reason = "zero-caller GLM bf16 tune.zig:86 dropped (v1 stays in tag v1.0.1)" },
        .{ .name = "drop_glm_bf16_wk_256x128_sp4", .v1_ok = true, .v2_ok = false, .reason = "zero-caller GLM bf16 tune.zig:97 dropped (v1 stays in tag v1.0.1)" },
        .{ .name = "drop_glm_bf16_dn_128x128_sp2", .v1_ok = true, .v2_ok = false, .reason = "zero-caller GLM bf16 tune.zig:115 dropped (v1 stays in tag v1.0.1)" },
        .{ .name = "drop_glm_i8_kva_256x128_sp4", .v1_ok = true, .v2_ok = false, .reason = "zero-caller GLM int8 tune.zig:135 256x128_sp dropped (v1 stays in tag v1.0.1)" },
        .{ .name = "drop_glm_i8_kva_128x128_sg16", .v1_ok = true, .v2_ok = false, .reason = "zero-caller GLM int8 tune.zig:136 128x128_sg16 dropped (v1 stays in tag v1.0.1)" },
        .{ .name = "drop_glm_i8_wk_128x128_sp2", .v1_ok = true, .v2_ok = false, .reason = "zero-caller GLM int8 tune.zig:148 128x128_sp dropped (v1 stays in tag v1.0.1)" },
        .{ .name = "drop_no_dead_tg_grid_diff", .v1_ok = true, .v2_ok = false, .reason = "no_dead_tg dropped from v2 (no served engine/plugin sets TNX_GEMM_NO_DEAD_TG)" },
        .{ .name = "drop_bf16_bf16_out", .v1_ok = true, .v2_ok = false, .reason = "zero-caller bf16->bf16 dropped (router uses f32 only)" },
        .{ .name = "drop_bf16_f16_out", .v1_ok = true, .v2_ok = false, .reason = "zero-caller bf16->f16 dropped (router uses f32 only)" },
        .{ .name = "bf16_extra_scales_refused", .v1_ok = true, .v2_ok = false, .reason = "v2 stricter: refuses non-null xs/ws on bf16 calls (v1 ignores them)" },
        .{ .name = "bf16_32x32_sp9_n_not_128_bad", .v1_ok = true, .v2_ok = false, .reason = "g_gemm_bf16_32x32_sp fixes N=128 at compile time for its only caller (Inkling 2 step router)" },
        .{ .name = "v2_xs_unaligned_2b", .v1_ok = true, .v2_ok = false, .reason = "v2 stricter: enforces 4-byte f32 buffer offset alignment" },
    };

    try rg.checkRefusalGrid(&outcomes, &allowed);
}

test "refusal-parity: F4-A rf_dispatch fc_pipeline mismatch and cache-miss refusals" {
    var dummy_vt: std.meta.Child(@FieldType(qs.Encoder, "vt")) = undefined;
    var dummy_raw: u8 = 0;
    var dummy_storage: [16]u8 = @splat(0);

    const cfg_right = rules.rfConfigFor("applegpu_g17d", .int8, 64, 2048, 256, .default).?;
    const ridx = rf.lookupRowIndex(true, rf.tileFromConfig(cfg_right).?, false, .bfloat16).?;
    const row = &rf.GEMM_MODE01_TABLE[ridx];
    const bundle = row.bundle;
    const fc_wrong_n = try rf.makeGemmMode01FnConstants(row, 4096, 256, cfg_right);
    const fc_right_n = try rf.makeGemmMode01FnConstants(row, 2048, 256, cfg_right);

    const pso_wrong_n: qs.Pipeline = .{
        .vt = &dummy_vt,
        .raw = &dummy_raw,
        .max_tg_threads = 256,
        .simd_width = 32,
        .static_tg_memory_bytes = 0,
        .math_mode = .mlx_safe,
        .kernel_id = oc.kernelId(bundle.fn_name_z),
        .has_fn_consts = true,
        .fn_consts_hash = qs.PipelineCache.hashFnConstants(&fc_wrong_n),
        .fn_consts = &fc_wrong_n,
    };
    const pso_right_n: qs.Pipeline = .{
        .vt = &dummy_vt,
        .raw = &dummy_raw,
        .max_tg_threads = 256,
        .simd_width = 32,
        .static_tg_memory_bytes = 0,
        .math_mode = .mlx_safe,
        .kernel_id = oc.kernelId(bundle.fn_name_z),
        .has_fn_consts = true,
        .fn_consts_hash = qs.PipelineCache.hashFnConstants(&fc_right_n),
        .fn_consts = &fc_right_n,
    };

    var graph = qs.ReplayGraph.init(std.testing.allocator);
    defer graph.deinit();
    var enc: qs.Encoder = .{ .vt = &dummy_vt, .raw = null };
    try enc.attachRecorder(&graph);
    defer enc.end();

    const spec: rf.GemmMode01Spec = .{
        .x = try qs.Tensor.initContiguous(@ptrFromInt(0x1000), 0, &dummy_storage, &.{ 64, 256 }, .int8),
        .w = try qs.Tensor.initContiguous(@ptrFromInt(0x2000), 0, &dummy_storage, &.{ 2048, 256 }, .int8),
        .xs = try qs.Tensor.initContiguous(@ptrFromInt(0x3000), 0, &dummy_storage, &.{64}, .float32),
        .ws = try qs.Tensor.initContiguous(@ptrFromInt(0x4000), 0, &dummy_storage, &.{2048}, .float32),
        .y = try qs.Tensor.initContiguous(@ptrFromInt(0x5000), 0, &dummy_storage, &.{ 64, 2048 }, .bfloat16),
    };

    var dev_vt: std.meta.Child(@FieldType(qs.Device, "vt")) = undefined;
    dev_vt.kind = .metal;
    var dev_info: qs.DeviceInfo = .{};
    const dev_arch = "applegpu_g17d";
    @memcpy(dev_info.arch_name_buf[0..dev_arch.len], dev_arch);
    dev_info.arch_name_len = dev_arch.len;
    const dummy_dev: qs.Device = .{ .vt = &dev_vt, .raw = &dummy_raw, .info = dev_info, .env = undefined };

    try std.testing.expectError(error.FnConstParamMismatch, rf.encodeGemmMode01WithPso(dummy_dev, &enc, pso_wrong_n, spec));
    _ = try rf.encodeGemmMode01WithPso(dummy_dev, &enc, pso_right_n, spec);

    var cache = qs.PipelineCache.init(std.testing.allocator);
    defer cache.deinit();
    try std.testing.expectError(error.PipelineNotPrepared, rf.encodeGemmMode01Fc(dummy_dev, &cache, &enc, spec));
}
