// SPDX-License-Identifier: Apache-2.0
//! Host v1-vs-v2 refusal-parity grid test for F4-A (`DenseInt8RfGemmCore`, `gemm.metal` MODE 0/1).
//!
//! Calls the real v1 host predicate (`src/dense_rf_v1_refusal.zig`, delegated directly by
//! `src/root.zig:refusal`) and checks every boundary against `GEMM_MODE01_CONTRACT` using the
//! shared `groups/common/refusal_grid.zig` helper. Every zero-caller dropped variant is named
//! explicitly in `AllowedDiff`.

const std = @import("std");
const qs = @import("quicksilver");
const oc = qs.op_contract;
const rg = @import("refusal_grid");
const v1 = @import("dense_rf_v1_refusal");
const dense = @import("turbonax_dense_int8");

const rf = dense.rf_dispatch;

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

fn mkCase(name: []const u8, v1_why: ?[]const u8, v2_res: anytype) rg.GridOutcome {
    return .{
        .name = name,
        .v1_ok = (v1_why == null),
        .v2_ok = if (v2_res) |_| true else |_| false,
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
    omit_scales: bool = false,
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
    const v1_xs: ?v1.ArrayDesc = if (s.kind == .int8 and !s.omit_scales) .{ .shape = &xs_sh, .dtype = .float32 } else null;
    const v1_ws: ?v1.ArrayDesc = if (s.kind == .int8 and !s.omit_scales) .{ .shape = &ws_sh, .dtype = .float32 } else null;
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

    const v2_out_dt = s.v2_out orelse (if (s.split > 1)
        (if (s.kind == .int8) v1.DType.int32 else v1.DType.float32)
    else
        s.v1_out);
    const y_m_i64 = @as(i64, s.m) * @as(i64, s.split);
    const y_m: i32 = if (y_m_i64 <= std.math.maxInt(i32) and y_m_i64 >= std.math.minInt(i32)) @intCast(y_m_i64) else std.math.maxInt(i32);
    const y_sh = [_]i32{ y_m, s.n };
    const v2_has_scales = (s.kind == .int8) and (s.split == 1) and !s.omit_scales;

    const facts: oc.Facts(rf.GemmMode01Arg) = .init(.{
        .x = makeFacts(&x_sh, x_dt, 1, 0),
        .w = makeFacts(&w_sh, w_dt, 2, 0),
        .xs = if (v2_has_scales) makeFacts(&xs_sh, .float32, 3, s.xs_offset) else null,
        .ws = if (v2_has_scales) makeFacts(&ws_sh, .float32, 4, 0) else null,
        .y = makeFacts(&y_sh, v2_out_dt, 5, 0),
    });
    const v2_res = oc.validate(&rf.GEMM_MODE01_CONTRACT, .metal, &facts, .{
        .mode = s.mode,
        .tile = s.tile,
        .swz = s.swz,
        .order2d = s.order2d,
        .no_dead_tg = s.no_dead_tg,
        .split = s.split,
    });
    return mkCase(s.name, v1_why, v2_res);
}

test "refusal-parity: F4-A GemmMode01 v1-vs-v2 boundary grid" {
    const specs = [_]CaseSpec{
        // Accepted caller-backed INT8 RF tiles (unsplit + split)
        .{ .name = "i8_32x128_ok", .tile = .t32x128_sg4 },
        .{ .name = "i8_32x128_sp4_ok", .tile = .t32x128_sg4, .k = 4096, .split = 4 },
        .{ .name = "i8_64x128_sg4_ok", .tile = .t64x128_sg4 },
        .{ .name = "i8_64x128_sg4_m1_ok", .tile = .t64x128_sg4, .mode = 1, .k = 512 },
        .{ .name = "i8_64x128_sg4_sp2_ok", .tile = .t64x128_sg4, .k = 256, .split = 2 },
        .{ .name = "i8_64x128_sg8_ok", .tile = .t64x128_sg8 },
        .{ .name = "i8_128x64_sg8_ok", .tile = .t128x64_sg8 },
        .{ .name = "i8_128x64_sg8_sp4_ok", .tile = .t128x64_sg8, .k = 512, .split = 4 },
        .{ .name = "i8_128x128_sg8_ok", .tile = .t128x128_sg8 },
        .{ .name = "i8_128x128_sg8_sp2_ok", .tile = .t128x128_sg8, .k = 256, .split = 2 },
        .{ .name = "i8_256x64_sg8_ok", .tile = .t256x64_sg8, .k = 5120, .n = 4608 },
        .{ .name = "i8_256x128_sg16_ok", .tile = .t256x128_sg16, .k = 8192, .n = 5120 },
        .{ .name = "i8_256x128_sg16_sp2_ok", .tile = .t256x128_sg16, .k = 6144, .split = 2 },
        .{ .name = "i8_128x256_sg16_ok", .tile = .t128x256_sg16, .k = 2304, .n = 1088 },

        // Accepted caller-backed BF16 -> F32 router tiles
        .{ .name = "bf16_32x32_sp9_router_ok", .kind = .bf16, .tile = .t32x32_sg4, .m = 16, .n = 128, .k = 2304, .swz = 0, .split = 9, .v1_out = .float32 },
        .{ .name = "bf16_64x128_f32_ok", .kind = .bf16, .tile = .t64x128_sg4, .m = 512, .n = 128, .k = 2304, .swz = 3, .order2d = true, .v1_out = .float32 },
        .{ .name = "bf16_64x128_sp2_m1_ok", .kind = .bf16, .tile = .t64x128_sg4, .mode = 1, .m = 1024, .n = 128, .k = 2304, .swz = 3, .split = 2, .v1_out = .float32 },

        // Exact v1 boundary checks (at, under, over)
        .{ .name = "m1_n1_k64_min_ok", .m = 1, .n = 1, .k = 64, .swz = 0 },
        .{ .name = "k65536_max_ok", .m = 1, .n = 1, .k = 65536, .swz = 0 },
        .{ .name = "swz8_max_ok", .m = 64, .n = 128, .k = 64, .swz = 8 },
        .{ .name = "split16_max_ok", .tile = .t64x128_sg4, .m = 64, .n = 128, .k = 1024, .split = 16 },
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
        .{ .name = "split_mn_just_under", .m = 65536, .n = 32767, .k = 256, .split = 2 },
        .{ .name = "split_mn_overflow", .m = 65536, .n = 32768, .k = 256, .split = 2 },
        .{ .name = "grid_overflow", .m = 1_000_000, .n = 1_000_000, .k = 256, .swz = 0, .split = 1 },
        .{ .name = "x_w_dtype_mismatch", .x_dt = .int8, .w_dt = .bfloat16 },
        .{ .name = "i8_missing_scales", .omit_scales = true },
        .{ .name = "i8_bad_xs_len", .xs_len = 63 },
        .{ .name = "i8_bad_ws_len", .ws_len = 127 },

        // Named stricter v2 refusals (zero-caller dropped variants + byte-offset alignment)
        .{ .name = "drop_i8_f16_out", .v1_out = .float16 },
        .{ .name = "drop_i8_f32_out", .v1_out = .float32 },
        .{ .name = "drop_bf16_bf16_out", .kind = .bf16, .tile = .t64x128_sg4, .v1_out = .bfloat16 },
        .{ .name = "drop_bf16_f16_out", .kind = .bf16, .tile = .t64x128_sg4, .v1_out = .float16 },
        .{ .name = "drop_bf16_128x64_f32", .kind = .bf16, .tile = .t128x64_sg8, .v1_out = .float32 },
        .{ .name = "drop_bf16_32x32_unsplit", .kind = .bf16, .tile = .t32x32_sg4, .v1_out = .float32 },
        .{ .name = "drop_i8_256x64_sp", .tile = .t256x64_sg8, .k = 256, .split = 2 },
        .{ .name = "drop_i8_64x128_sg8_sp", .tile = .t64x128_sg8, .k = 256, .split = 2 },
        .{ .name = "drop_i8_128x256_sp", .tile = .t128x256_sg16, .k = 256, .split = 2 },
        .{ .name = "v2_xs_unaligned_2b", .xs_offset = 2 },
    };

    var outcomes: [specs.len]rg.GridOutcome = undefined;
    for (specs, 0..) |s, i| outcomes[i] = evalCase(s);

    const allowed = [_]rg.AllowedDiff{
        .{ .name = "drop_i8_f16_out", .v1_ok = true, .v2_ok = false, .reason = "zero-caller out=f16 dropped under Option B (all int8 RF callers use bf16)" },
        .{ .name = "drop_i8_f32_out", .v1_ok = true, .v2_ok = false, .reason = "zero-caller out=f32 dropped under Option B (all int8 RF callers use bf16)" },
        .{ .name = "drop_bf16_bf16_out", .v1_ok = true, .v2_ok = false, .reason = "zero-caller bf16->bf16 dropped under Option B (router uses f32 only)" },
        .{ .name = "drop_bf16_f16_out", .v1_ok = true, .v2_ok = false, .reason = "zero-caller bf16->f16 dropped under Option B (router uses f32 only)" },
        .{ .name = "drop_bf16_128x64_f32", .v1_ok = true, .v2_ok = false, .reason = "zero-caller bf16 128x64 tile dropped under Option B" },
        .{ .name = "drop_bf16_32x32_unsplit", .v1_ok = true, .v2_ok = false, .reason = "zero-caller bf16 32x32 unsplit dropped (router_small_m uses split=9 only)" },
        .{ .name = "drop_i8_256x64_sp", .v1_ok = true, .v2_ok = false, .reason = "zero-caller int8 256x64 split-K dropped (tune.rows never splits 256x64)" },
        .{ .name = "drop_i8_64x128_sg8_sp", .v1_ok = true, .v2_ok = false, .reason = "zero-caller int8 64x128_sg8 split-K dropped (tune.rows default is split=1)" },
        .{ .name = "drop_i8_128x256_sp", .v1_ok = true, .v2_ok = false, .reason = "zero-caller int8 128x256 split-K dropped (tune.rows never splits 128x256)" },
        .{ .name = "v2_xs_unaligned_2b", .v1_ok = true, .v2_ok = false, .reason = "v2 stricter: enforces 4-byte f32 buffer offset alignment" },
    };

    try rg.checkRefusalGrid(&outcomes, &allowed);
}
