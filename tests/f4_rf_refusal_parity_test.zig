// SPDX-License-Identifier: Apache-2.0
//! Host v1-vs-v2 refusal-parity grid test for F4-A (`DenseInt8RfGemmCore`, `gemm.metal` MODE 0/1).
//!
//! Calls the real v1 host predicate (`src/dense_rf_v1_refusal.zig`, delegated directly by
//! `src/root.zig:refusal`) and checks every boundary against `GEMM_MODE01_CONTRACT` (paired with
//! `DENSE_SPLITK_REDUCE_CONTRACT` on split-K rows so `xs`/`ws` are validated end-to-end) using
//! the shared `groups/common/refusal_grid.zig` helper. Every control row asserts `v1_ok and v2_ok`,
//! and every zero-caller dropped or stricter v2 variant is named explicitly in `AllowedDiff`.

const std = @import("std");
const qs = @import("quicksilver");
const oc = qs.op_contract;
const rg = @import("refusal_grid");
const v1 = @import("dense_rf_v1_refusal");
const dense = @import("turbonax_dense_int8");

const rf = dense.rf_dispatch;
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

fn tileDims(tile: rf.GemmMode01Tile) struct { bm: i32, bn: i32, nsg: i32 } {
    return switch (tile) {
        .t32x32_sg4 => .{ .bm = 32, .bn = 32, .nsg = 4 },
        .t32x128_sg4 => .{ .bm = 32, .bn = 128, .nsg = 4 },
        .t64x128_sg4 => .{ .bm = 64, .bn = 128, .nsg = 4 },
        .t64x128_sg8 => .{ .bm = 64, .bn = 128, .nsg = 8 },
        .t128x64_sg8 => .{ .bm = 128, .bn = 64, .nsg = 8 },
        .t128x128_sg8 => .{ .bm = 128, .bn = 128, .nsg = 8 },
        .t256x64_sg8 => .{ .bm = 256, .bn = 64, .nsg = 8 },
        .t256x128_sg16 => .{ .bm = 256, .bn = 128, .nsg = 16 },
        .t128x256_sg16 => .{ .bm = 128, .bn = 256, .nsg = 16 },
    };
}

const CaseSpec = struct {
    name: []const u8,
    kind: v1.GemmKind = .int8,
    tile: rf.GemmMode01Tile = .t64x128_sg4,
    mode: u8 = 0,
    m: i32 = 64,
    n: i32 = 128,
    k: i32 = 256,
    swz: u8 = 3,
    order2d: bool = false,
    no_dead_tg: bool = false,
    split: u8 = 1,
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
    const td = tileDims(s.tile);
    const x_dt = s.x_dt orelse (if (s.kind == .int8) v1.DType.int8 else v1.DType.bfloat16);
    const w_dt = s.w_dt orelse (if (s.kind == .int8) v1.DType.int8 else v1.DType.bfloat16);
    const x_sh = [_]i32{ s.m, s.k };
    const w_sh = [_]i32{ s.n, s.k };
    const xs_sh = [_]i32{s.xs_len orelse s.m};
    const ws_sh = [_]i32{s.ws_len orelse s.n};

    const cfg: v1.GemmConfig = .{
        .mode = s.mode,
        .fold = 0,
        .bm = td.bm,
        .bn = td.bn,
        .nsg = td.nsg,
        .bk = 64,
        .swz = s.swz,
        .two = s.order2d,
        .split = s.split,
    };
    const give_scales = (s.kind == .int8 and !s.omit_scales) or (s.kind == .bf16 and s.pass_scales_on_bf16);
    const v1_xs: ?v1.ArrayDesc = if (give_scales) .{ .shape = &xs_sh, .dtype = s.xs_dt } else null;
    const v1_ws: ?v1.ArrayDesc = if (give_scales) .{ .shape = &ws_sh, .dtype = s.ws_dt } else null;
    const v1_why = v1.refusalGemmMode01(
        s.kind,
        cfg,
        .{ .shape = &x_sh, .dtype = x_dt },
        .{ .shape = &w_sh, .dtype = w_dt },
        v1_xs,
        v1_ws,
        s.v1_out,
        s.no_dead_tg,
    );

    const v2_stage1_out_dt = s.v2_out orelse (if (s.split > 1)
        (if (s.kind == .int8) v1.DType.int32 else v1.DType.float32)
    else
        s.v1_out);
    const y_m_i64 = @as(i64, s.m) * @as(i64, s.split);
    const y_m: i32 = if (y_m_i64 <= std.math.maxInt(i32) and y_m_i64 >= std.math.minInt(i32)) @intCast(y_m_i64) else std.math.maxInt(i32);
    const stage1_y_sh = [_]i32{ y_m, s.n };
    const final_y_sh = [_]i32{ s.m, s.n };

    const stage1_has_scales = ((s.kind == .int8) and (s.split == 1) and !s.omit_scales) or
        ((s.kind == .bf16) and s.pass_scales_on_bf16);

    const facts: oc.Facts(rf.GemmMode01Arg) = .init(.{
        .x = makeFacts(&x_sh, x_dt, 1, 0),
        .w = makeFacts(&w_sh, w_dt, 2, 0),
        .xs = if (stage1_has_scales) makeFacts(&xs_sh, s.xs_dt, 3, s.xs_offset) else null,
        .ws = if (stage1_has_scales) makeFacts(&ws_sh, s.ws_dt, 4, 0) else null,
        .y = makeFacts(&stage1_y_sh, v2_stage1_out_dt, 5, 0),
    });
    const stage1_ok = if (oc.validate(&rf.GEMM_MODE01_CONTRACT, .metal, &facts, .{
        .mode = s.mode,
        .tile = s.tile,
        .swz = s.swz,
        .order2d = s.order2d,
        .no_dead_tg = s.no_dead_tg,
        .split = s.split,
    })) |_| true else |_| false;

    // For split-K calls, pair GEMM_MODE01_CONTRACT with DENSE_SPLITK_REDUCE_CONTRACT so
    // `xs`/`ws` (on int8) and final output dtype (`bf16`/`f16`/`f32`) are validated together.
    var v2_ok = stage1_ok;
    if (v2_ok and s.split > 1) {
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
            .n_splits = s.split,
        })) |_| true else |_| false;
    }

    return .{
        .name = s.name,
        .v1_ok = (v1_why == null),
        .v2_ok = v2_ok,
    };
}

test "refusal-parity: F4-A GemmMode01 v1-vs-v2 boundary grid" {
    const specs = [_]CaseSpec{
        // Accepted caller-backed INT8 RF tiles (unsplit bf16/f16/f32 + split)
        .{ .name = "i8_32x128_ok", .tile = .t32x128_sg4 },
        .{ .name = "i8_32x128_f16_ok", .tile = .t32x128_sg4, .v1_out = .float16 },
        .{ .name = "i8_32x128_f32_ok", .tile = .t32x128_sg4, .v1_out = .float32 },
        .{ .name = "i8_32x128_sp4_ok", .tile = .t32x128_sg4, .k = 4096, .split = 4 },
        .{ .name = "i8_64x128_sg4_ok", .tile = .t64x128_sg4 },
        .{ .name = "i8_64x128_sg4_f16_ok", .tile = .t64x128_sg4, .v1_out = .float16 },
        .{ .name = "i8_64x128_sg4_f32_ok", .tile = .t64x128_sg4, .v1_out = .float32 },
        .{ .name = "i8_64x128_sg4_m1_ok", .tile = .t64x128_sg4, .mode = 1, .k = 512 },
        .{ .name = "i8_64x128_sg4_sp2_ok", .tile = .t64x128_sg4, .k = 256, .split = 2 },
        .{ .name = "i8_64x128_sg4_sp2_f16_ok", .tile = .t64x128_sg4, .k = 256, .split = 2, .v1_out = .float16 },
        .{ .name = "i8_64x128_sg4_sp2_f32_ok", .tile = .t64x128_sg4, .k = 256, .split = 2, .v1_out = .float32 },
        .{ .name = "i8_64x128_sg8_ok", .tile = .t64x128_sg8 },
        .{ .name = "i8_64x128_sg8_f16_ok", .tile = .t64x128_sg8, .v1_out = .float16 },
        .{ .name = "i8_64x128_sg8_f32_ok", .tile = .t64x128_sg8, .v1_out = .float32 },
        .{ .name = "i8_128x64_sg8_ok", .tile = .t128x64_sg8 },
        .{ .name = "i8_128x64_sg8_f16_ok", .tile = .t128x64_sg8, .v1_out = .float16 },
        .{ .name = "i8_128x64_sg8_f32_ok", .tile = .t128x64_sg8, .v1_out = .float32 },
        .{ .name = "i8_128x64_sg8_sp4_ok", .tile = .t128x64_sg8, .k = 512, .split = 4 },
        .{ .name = "i8_128x128_sg8_ok", .tile = .t128x128_sg8 },
        .{ .name = "i8_128x128_sg8_f16_ok", .tile = .t128x128_sg8, .v1_out = .float16 },
        .{ .name = "i8_128x128_sg8_f32_ok", .tile = .t128x128_sg8, .v1_out = .float32 },
        .{ .name = "i8_128x128_sg8_sp2_ok", .tile = .t128x128_sg8, .k = 256, .split = 2 },
        .{ .name = "i8_256x64_sg8_ok", .tile = .t256x64_sg8, .k = 5120, .n = 4608 },
        .{ .name = "i8_256x64_sg8_f16_ok", .tile = .t256x64_sg8, .k = 5120, .n = 4608, .v1_out = .float16 },
        .{ .name = "i8_256x64_sg8_f32_ok", .tile = .t256x64_sg8, .k = 5120, .n = 4608, .v1_out = .float32 },
        .{ .name = "i8_256x128_sg16_ok", .tile = .t256x128_sg16, .k = 8192, .n = 5120 },
        .{ .name = "i8_256x128_sg16_f16_ok", .tile = .t256x128_sg16, .k = 8192, .n = 5120, .v1_out = .float16 },
        .{ .name = "i8_256x128_sg16_f32_ok", .tile = .t256x128_sg16, .k = 8192, .n = 5120, .v1_out = .float32 },
        .{ .name = "i8_256x128_sg16_sp2_ok", .tile = .t256x128_sg16, .k = 6144, .split = 2 },
        .{ .name = "i8_128x256_sg16_ok", .tile = .t128x256_sg16, .k = 2304, .n = 1088 },
        .{ .name = "i8_128x256_sg16_f16_ok", .tile = .t128x256_sg16, .k = 2304, .n = 1088, .v1_out = .float16 },
        .{ .name = "i8_128x256_sg16_f32_ok", .tile = .t128x256_sg16, .k = 2304, .n = 1088, .v1_out = .float32 },

        // Accepted caller-backed BF16 -> F32 router tiles
        .{ .name = "bf16_32x32_sp9_router_ok", .kind = .bf16, .tile = .t32x32_sg4, .m = 16, .n = 128, .k = 2304, .swz = 0, .split = 9, .v1_out = .float32 },
        .{ .name = "bf16_64x128_f32_ok", .kind = .bf16, .tile = .t64x128_sg4, .m = 512, .n = 128, .k = 2304, .swz = 3, .order2d = true, .v1_out = .float32 },
        .{ .name = "bf16_64x128_sp2_m1_ok", .kind = .bf16, .tile = .t64x128_sg4, .mode = 1, .m = 1024, .n = 128, .k = 2304, .swz = 3, .split = 2, .v1_out = .float32 },

        // Exact v1 boundary checks (at, under, over)
        .{ .name = "m1_n1_k64_min_ok", .m = 1, .n = 1, .k = 64, .swz = 0 },
        .{ .name = "k65536_max_ok", .m = 1, .n = 1, .k = 65536, .swz = 0 },
        .{ .name = "swz8_max_ok", .m = 64, .n = 128, .k = 64, .swz = 8 },
        .{ .name = "split16_max_ok", .tile = .t64x128_sg4, .m = 64, .n = 128, .k = 1024, .split = 16 },
        // Crossing 65535 / 65536 threadgroups (64x128_sg4, swz=0, split=1)
        .{ .name = "tgs_65535_ok", .tile = .t64x128_sg4, .m = 64 * 255, .n = 128 * 257, .k = 64, .swz = 0, .split = 1 },
        .{ .name = "tgs_65536_ok", .tile = .t64x128_sg4, .m = 64 * 256, .n = 128 * 256, .k = 64, .swz = 0, .split = 1 },
        // Exact thread-count boundary: 3 * 5592405 = 16777215 TGs -> 2147483520 <= maxInt(i32) OK;
        // n+1 -> tn=5592406 -> 3 * 5592406 = 16777218 TGs -> 2147483904 > maxInt(i32) REFUSED.
        .{ .name = "threads_at_limit_ok", .tile = .t64x128_sg4, .m = 192, .n = 715_827_840, .k = 64, .swz = 0, .split = 1 },
        .{ .name = "threads_over_limit_bad", .tile = .t64x128_sg4, .m = 192, .n = 715_827_841, .k = 64, .swz = 0, .split = 1 },
        // Exact split M*N limit: maxInt(i32) - 256 = 2147483391 -> 3 * 715827797 == 2147483391 OK;
        // 3 * 715827798 == 2147483394 > 2147483391 REFUSED.
        .{ .name = "split_mn_at_limit_ok", .tile = .t64x128_sg4, .m = 3, .n = 715_827_797, .k = 128, .swz = 0, .split = 2 },
        .{ .name = "split_mn_over_limit_bad", .tile = .t64x128_sg4, .m = 3, .n = 715_827_798, .k = 128, .swz = 0, .split = 2 },

        .{ .name = "m0_bad", .m = 0 },
        .{ .name = "n0_bad", .n = 0 },
        .{ .name = "k63_under", .k = 63 },
        .{ .name = "k96_not_mult64", .k = 96 },
        .{ .name = "k65600_over_max", .k = 65600 },
        .{ .name = "mode2_bad", .mode = 2 },
        .{ .name = "swz9_over_max", .swz = 9 },
        .{ .name = "split0_under", .split = 0 },
        .{ .name = "split17_over_max", .split = 17 },
        .{ .name = "k_not_div_split", .k = 192, .split = 2 },
        .{ .name = "k_div_split_not_mult64", .k = 128, .split = 4 },
        .{ .name = "grid_overflow", .m = 1_000_000, .n = 1_000_000, .k = 256, .swz = 0, .split = 1 },
        .{ .name = "x_w_dtype_mismatch", .x_dt = .int8, .w_dt = .bfloat16 },
        .{ .name = "i8_missing_scales", .omit_scales = true },
        .{ .name = "i8_bad_xs_len", .xs_len = 63 },
        .{ .name = "i8_bad_ws_len", .ws_len = 127 },
        .{ .name = "i8_bad_xs_dtype", .xs_dt = .bfloat16 },
        .{ .name = "i8_bad_ws_dtype", .ws_dt = .float16 },
        // Split-K int8 xs/ws validation (paired with DENSE_SPLITK_REDUCE_CONTRACT)
        .{ .name = "split_i8_missing_scales", .k = 256, .split = 2, .omit_scales = true },
        .{ .name = "split_i8_bad_xs_len", .k = 256, .split = 2, .xs_len = 63 },
        .{ .name = "split_i8_bad_ws_len", .k = 256, .split = 2, .ws_len = 127 },
        .{ .name = "split_i8_bad_xs_dtype", .k = 256, .split = 2, .xs_dt = .bfloat16 },
        .{ .name = "split_i8_bad_ws_dtype", .k = 256, .split = 2, .ws_dt = .float16 },

        // Named stricter v2 refusals (zero-caller dropped variants + byte-offset alignment + bf16 extra scales)
        .{ .name = "drop_bf16_bf16_out", .kind = .bf16, .tile = .t64x128_sg4, .v1_out = .bfloat16 },
        .{ .name = "drop_bf16_f16_out", .kind = .bf16, .tile = .t64x128_sg4, .v1_out = .float16 },
        .{ .name = "drop_bf16_128x64_f32", .kind = .bf16, .tile = .t128x64_sg8, .v1_out = .float32 },
        .{ .name = "drop_bf16_32x32_unsplit", .kind = .bf16, .tile = .t32x32_sg4, .v1_out = .float32 },
        .{ .name = "drop_i8_256x64_sp", .tile = .t256x64_sg8, .k = 256, .split = 2 },
        .{ .name = "drop_i8_64x128_sg8_sp", .tile = .t64x128_sg8, .k = 256, .split = 2 },
        .{ .name = "drop_i8_128x256_sp", .tile = .t128x256_sg16, .k = 256, .split = 2 },
        .{ .name = "bf16_extra_scales_refused", .kind = .bf16, .tile = .t64x128_sg4, .v1_out = .float32, .pass_scales_on_bf16 = true },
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
        .{ .name = "drop_bf16_bf16_out", .v1_ok = true, .v2_ok = false, .reason = "zero-caller bf16->bf16 dropped under Option B (router uses f32 only)" },
        .{ .name = "drop_bf16_f16_out", .v1_ok = true, .v2_ok = false, .reason = "zero-caller bf16->f16 dropped under Option B (router uses f32 only)" },
        .{ .name = "drop_bf16_128x64_f32", .v1_ok = true, .v2_ok = false, .reason = "zero-caller bf16 128x64 tile dropped under Option B" },
        .{ .name = "drop_bf16_32x32_unsplit", .v1_ok = true, .v2_ok = false, .reason = "zero-caller bf16 32x32 unsplit dropped (router_small_m uses split=9 only)" },
        .{ .name = "drop_i8_256x64_sp", .v1_ok = true, .v2_ok = false, .reason = "zero-caller int8 256x64 split-K dropped (tune.rows never splits 256x64)" },
        .{ .name = "drop_i8_64x128_sg8_sp", .v1_ok = true, .v2_ok = false, .reason = "zero-caller int8 64x128_sg8 split-K dropped (tune.rows default is split=1)" },
        .{ .name = "drop_i8_128x256_sp", .v1_ok = true, .v2_ok = false, .reason = "zero-caller int8 128x256 split-K dropped (tune.rows never splits 128x256)" },
        .{ .name = "bf16_extra_scales_refused", .v1_ok = true, .v2_ok = false, .reason = "v2 stricter: refuses non-null xs/ws on bf16 calls (v1 ignores them)" },
        .{ .name = "v2_xs_unaligned_2b", .v1_ok = true, .v2_ok = false, .reason = "v2 stricter: enforces 4-byte f32 buffer offset alignment" },
    };

    try rg.checkRefusalGrid(&outcomes, &allowed);
}

test "refusal-parity: F4-A rf_dispatch fc_pipeline mismatch and cache-miss refusals" {
    var dummy_vt: std.meta.Child(@FieldType(qs.Encoder, "vt")) = undefined;
    var dummy_raw: u8 = 0;
    var dummy_storage: [16]u8 = @splat(0);

    const meta: rf.GemmMode01Meta = .{ .tile = .t64x128_sg4 };
    const ridx = rf.lookupRowIndex(true, .t64x128_sg4, false, .bfloat16).?;
    const bundle = rf.GEMM_MODE01_TABLE[ridx].bundle;
    const fc_wrong_n = try rf.makeGemmMode01FnConstants(4096, 256, meta);
    const fc_right_n = try rf.makeGemmMode01FnConstants(2048, 256, meta);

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
        .meta = meta,
    };

    try std.testing.expectError(error.FnConstParamMismatch, rf.encodeGemmMode01WithPso(&enc, pso_wrong_n, spec));
    _ = try rf.encodeGemmMode01WithPso(&enc, pso_right_n, spec);

    var dev_vt: std.meta.Child(@FieldType(qs.Device, "vt")) = undefined;
    dev_vt.kind = .metal;
    const dummy_dev: qs.Device = .{ .vt = &dev_vt, .raw = &dummy_raw, .info = undefined, .env = undefined };
    var cache = qs.PipelineCache.init(std.testing.allocator);
    defer cache.deinit();
    try std.testing.expectError(error.PipelineNotPrepared, rf.encodeGemmMode01Fc(dummy_dev, &cache, &enc, spec));
}
