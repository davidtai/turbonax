// SPDX-License-Identifier: Apache-2.0
//! PLE Extended (`ple_ext`) v1-vs-v2 Refusal Parity Host Test (`tests/ple_ext_refusal_test.zig`).
//!
//! Runs v1's split pure-Zig refusal functions (`src/qwen4/ple_refusal.zig`, delegated
//! directly by `src/qwen4/ple.zig`) and v2's `op_contract.validate()` over identical
//! boundary grids across all 5 F2 contracts (`GN_SEP`, `GN_V2`, `C2`, `C4`, `C6`)
//! using the shared `groups/common/refusal_grid.zig` helper.

const std = @import("std");
const qs = @import("quicksilver");
const oc = qs.op_contract;
const v1 = @import("v1_ple_refusal");
const rg = @import("refusal_grid");
const hc = @import("turbonax_hc");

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

test "refusal-parity: family 2 ple_ext (17 served graphs) boundary grid" {
    const pe = hc.ple_ext;
    var cases: [80]rg.GridOutcome = undefined;
    var n: usize = 0;

    // 1. Mode 1 GateNorm unjoined (`GN_SEP_CONTRACT`):
    //    hc in {0,1,8,9}, hidden in {255,256,257,2048,2304(uncalled C_BLK=2),4096(uncalled C_BLK=2),4352}, m in {65535,65536}
    const gn_specs = [_]struct { name: []const u8, m: i32, hc: i32, h: i32 }{
        .{ .name = "gn_min_ok", .m = 1, .hc = 1, .h = 256 },
        .{ .name = "gn_served_h2048_ok", .m = 2, .hc = 4, .h = 2048 },
        .{ .name = "gn_hc8_h2048_ok", .m = 2, .hc = 8, .h = 2048 },
        .{ .name = "gn_hc0_under", .m = 1, .hc = 0, .h = 256 },
        .{ .name = "gn_hc9_over", .m = 1, .hc = 9, .h = 256 },
        .{ .name = "gn_h255_under", .m = 1, .hc = 4, .h = 255 },
        .{ .name = "gn_h257_bad", .m = 1, .hc = 4, .h = 257 },
        .{ .name = "gn_h2304_cblk2_uncalled", .m = 1, .hc = 4, .h = 2304 },
        .{ .name = "gn_h4096_cblk2_uncalled", .m = 1, .hc = 4, .h = 4096 },
        .{ .name = "gn_h4352_over", .m = 1, .hc = 4, .h = 4352 },
        .{ .name = "gn_m_65535_ok", .m = 65535, .hc = 4, .h = 2048 },
        .{ .name = "gn_m_65536_grid_y_limit", .m = 65536, .hc = 4, .h = 2048 },
    };
    for (gn_specs) |s| {
        const c_tot = @max(s.hc, 1) * @max(s.h, 1);
        const v1_why = v1.refusalGateNorm(s.m, s.hc, s.h);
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
        cases[n] = mkCase(s.name, v1_why, oc.validate(&pe.GN_SEP_CONTRACT, .metal, &f, .{
            .hc = @intCast(@max(s.hc, 0)), .hidden = @intCast(@max(s.h, 0)), .eps = 1e-6,
        }));
        n += 1;
    }

    // Stricter 8-byte byte_offset alignment check (`bfloat4` loads)
    {
        var key_unaligned = makeFacts(&.{ 1, 1024 }, .bfloat16, 1);
        key_unaligned.byte_offset = 2;
        const f: oc.Facts(pe.GnSepArg) = .init(.{
            .key_in = key_unaligned,
            .val_in = makeFacts(&.{ 1, 256 }, .bfloat16, 2),
            .stream_in = makeFacts(&.{ 1, 1024 }, .bfloat16, 3),
            .norm_key = makeFacts(&.{ 4, 256 }, .bfloat16, 4),
            .norm_query = makeFacts(&.{ 4, 256 }, .bfloat16, 5),
            .norm_conv = makeFacts(&.{ 4, 256 }, .bfloat16, 6),
            .gv = makeFacts(&.{ 1, 1024 }, .bfloat16, 7),
            .gvn = makeFacts(&.{ 1, 1024 }, .bfloat16, 8),
        });
        cases[n] = mkCase("gn_unaligned_key_offset2", v1.refusalGateNorm(1, 4, 256), oc.validate(&pe.GN_SEP_CONTRACT, .metal, &f, .{
            .hc = 4, .hidden = 256, .eps = 1e-6,
        }));
        n += 1;
    }

    // 2. Mode 3 GateNorm V2 (`GN_V2_CONTRACT`):
    //    hc, hidden (incl. C_BLK=2 uncalled), paired prev_out/prev_inj, m=65535/65536
    const gnv2_specs = [_]struct { name: []const u8, m: i32, hc: i32, h: i32, has_w: bool, half_w: bool }{
        .{ .name = "gnv2_nw_min_ok", .m = 1, .hc = 1, .h = 256, .has_w = false, .half_w = false },
        .{ .name = "gnv2_wr_served_ok", .m = 2, .hc = 4, .h = 2048, .has_w = true, .half_w = false },
        .{ .name = "gnv2_hc0_under", .m = 1, .hc = 0, .h = 256, .has_w = false, .half_w = false },
        .{ .name = "gnv2_hc9_over", .m = 1, .hc = 9, .h = 256, .has_w = true, .half_w = false },
        .{ .name = "gnv2_h255_under", .m = 1, .hc = 4, .h = 255, .has_w = false, .half_w = false },
        .{ .name = "gnv2_h2304_cblk2_uncalled", .m = 1, .hc = 4, .h = 2304, .has_w = false, .half_w = false },
        .{ .name = "gnv2_wr_h4096_cblk2_uncalled", .m = 1, .hc = 4, .h = 4096, .has_w = true, .half_w = false },
        .{ .name = "gnv2_h4352_over", .m = 1, .hc = 4, .h = 4352, .has_w = true, .half_w = false },
        .{ .name = "gnv2_half_prev_bad", .m = 1, .hc = 4, .h = 256, .has_w = true, .half_w = true },
        .{ .name = "gnv2_m_65535_ok", .m = 65535, .hc = 4, .h = 2048, .has_w = false, .half_w = false },
        .{ .name = "gnv2_m_65536_grid_y_limit", .m = 65536, .hc = 4, .h = 2048, .has_w = false, .half_w = false },
    };
    for (gnv2_specs) |s| {
        const c_tot = @max(s.hc, 1) * @max(s.h, 1);
        const j_cols = (@max(s.hc, 1) + 1) * @max(s.h, 1);
        const v1_why = v1.refusalGateNormV2(s.m, s.hc, s.h, s.has_w, s.has_w and !s.half_w);
        const f: oc.Facts(pe.GnV2Arg) = .init(.{
            .j_out = makeFacts(&.{ s.m, j_cols }, .bfloat16, 1),
            .stream_in = makeFacts(&.{ s.m, c_tot }, .bfloat16, 2),
            .norm_key = makeFacts(&.{ @max(s.hc, 1), @max(s.h, 1) }, .bfloat16, 3),
            .norm_query = makeFacts(&.{ @max(s.hc, 1), @max(s.h, 1) }, .bfloat16, 4),
            .norm_conv = makeFacts(&.{ @max(s.hc, 1), @max(s.h, 1) }, .bfloat16, 5),
            .prev_out = if (s.has_w) makeFacts(&.{ s.m, @max(s.h, 1) }, .bfloat16, 6) else null,
            .prev_inj = if (s.has_w and !s.half_w) makeFacts(&.{ s.m, @max(s.hc, 1) }, .bfloat16, 7) else null,
            .stream_gv = makeFacts(&.{ s.m, c_tot }, .bfloat16, 8),
            .gvn = makeFacts(&.{ s.m, c_tot }, .bfloat16, 9),
        });
        cases[n] = mkCase(s.name, v1_why, oc.validate(&pe.GN_V2_CONTRACT, .metal, &f, .{
            .hc = @intCast(@max(s.hc, 0)), .hidden = @intCast(@max(s.h, 0)), .eps = 1e-6,
        }));
        n += 1;
    }

    // 3. Mode 2 OutOnly / ForkTree (`C2_CONTRACT`):
    //    k in {0,1,8,9}, c in {3,4,5}, fork seq_len in {4,5}, noprev+row_map (uncalled), grid-y seq_len=65535/65536
    const c2_specs = [_]struct { name: []const u8, b: i32, s: i32, c: i32, k: i32, d: i32, prev: bool, map: bool, fork: bool }{
        .{ .name = "c2_k1_fork_ok", .b = 2, .s = 4, .c = 4, .k = 1, .d = 1, .prev = false, .map = false, .fork = true },
        .{ .name = "c2_k8_prev_map_ok", .b = 2, .s = 5, .c = 16, .k = 8, .d = 2, .prev = true, .map = true, .fork = false },
        .{ .name = "c2_noprev_map_lin_uncalled", .b = 2, .s = 4, .c = 16, .k = 4, .d = 3, .prev = false, .map = true, .fork = false },
        .{ .name = "c2_noprev_map_fork_uncalled", .b = 2, .s = 4, .c = 16, .k = 4, .d = 3, .prev = false, .map = true, .fork = true },
        .{ .name = "c2_k0_under", .b = 2, .s = 4, .c = 16, .k = 0, .d = 1, .prev = false, .map = false, .fork = false },
        .{ .name = "c2_k9_over", .b = 2, .s = 4, .c = 16, .k = 9, .d = 1, .prev = false, .map = false, .fork = false },
        .{ .name = "c2_c3_under", .b = 2, .s = 4, .c = 3, .k = 4, .d = 1, .prev = false, .map = false, .fork = false },
        .{ .name = "c2_c5_bad", .b = 2, .s = 4, .c = 5, .k = 4, .d = 1, .prev = false, .map = false, .fork = false },
        .{ .name = "c2_fork_s5_over", .b = 2, .s = 5, .c = 16, .k = 4, .d = 1, .prev = false, .map = false, .fork = true },
        .{ .name = "c2_s_65535_ok", .b = 1, .s = 65535, .c = 16, .k = 4, .d = 3, .prev = false, .map = false, .fork = false },
        .{ .name = "c2_s_65536_grid_y_limit", .b = 1, .s = 65536, .c = 16, .k = 4, .d = 3, .prev = false, .map = false, .fork = false },
        .{ .name = "c2_b_65535_ok", .b = 65535, .s = 2, .c = 16, .k = 4, .d = 3, .prev = false, .map = false, .fork = false },
        .{ .name = "c2_b_65536_grid_z_limit", .b = 65536, .s = 2, .c = 16, .k = 4, .d = 3, .prev = false, .map = false, .fork = false },
    };
    for (c2_specs) |s| {
        const sl = @max((s.k - 1) * s.d, 1);
        const rm_sh = [_]i32{s.b};
        const lm_sh = [_]i32{s.b};
        const v1_why = v1.refusalDilatedConvOutOnly(
            s.b, s.s, s.c, s.k, s.d,
            if (s.map) .{ .shape = &rm_sh, .dtype = .int32 } else null,
            if (s.fork) .{ .shape = &lm_sh, .dtype = .int32 } else null,
        );
        const f: oc.Facts(pe.C2Arg) = .init(.{
            .prev_state = if (s.prev) makeFacts(&.{ s.b + 2, sl, @max(s.c, 1) }, .bfloat16, 10) else null,
            .gvn = makeFacts(&.{ s.b, s.s, @max(s.c, 1) }, .bfloat16, 1),
            .gv = makeFacts(&.{ s.b, s.s, @max(s.c, 1) }, .bfloat16, 2),
            .stream_in = makeFacts(&.{ s.b, s.s, @max(s.c, 1) }, .bfloat16, 3),
            .conv_w = makeFacts(&.{ @max(s.c, 1), @max(s.k, 1) }, .bfloat16, 4),
            .row_map = if (s.map) makeFacts(&rm_sh, .int32, 11) else null,
            .lane_modes = if (s.fork) makeFacts(&lm_sh, .int32, 5) else null,
            .out = makeFacts(&.{ s.b, s.s, @max(s.c, 1) }, .bfloat16, 6),
        });
        cases[n] = mkCase(s.name, v1_why, oc.validate(&pe.C2_CONTRACT, .metal, &f, .{
            .k_size = @intCast(@max(s.k, 0)), .dilation = @intCast(@max(s.d, 0)),
        }));
        n += 1;
    }

    // 4. Mode 4 V2 DilatedConv (`C4_CONTRACT`):
    //    k_size in {1,2,4,5(uncalled),8(uncalled),9}, seq_len vs state_len=(k-1)*d,
    //    grid-y dilation*n_blk at 65535/65536, grid-z batch at 65535/65536
    const c4_specs = [_]struct { name: []const u8, b: i32, s: i32, c: i32, k: i32, d: i32 }{
        .{ .name = "c4_k2_at_sl_ok", .b = 1, .s = 3, .c = 4, .k = 2, .d = 3 },
        .{ .name = "c4_k4_at_sl_ok", .b = 1, .s = 9, .c = 16, .k = 4, .d = 3 },
        .{ .name = "c4_k5_uncalled", .b = 1, .s = 12, .c = 16, .k = 5, .d = 3 },
        .{ .name = "c4_k8_uncalled", .b = 1, .s = 14, .c = 16, .k = 8, .d = 2 },
        .{ .name = "c4_k1_under", .b = 1, .s = 4, .c = 16, .k = 1, .d = 1 },
        .{ .name = "c4_k9_over", .b = 1, .s = 20, .c = 16, .k = 9, .d = 1 },
        .{ .name = "c4_s_under_sl", .b = 1, .s = 8, .c = 16, .k = 4, .d = 3 },
        .{ .name = "c4_gy_65535_ok", .b = 1, .s = 65535 * 32, .c = 16, .k = 4, .d = 1 },
        .{ .name = "c4_gy_65536_grid_y_limit", .b = 1, .s = 65536 * 32, .c = 16, .k = 4, .d = 1 },
        .{ .name = "c4_b_65535_ok", .b = 65535, .s = 10, .c = 16, .k = 4, .d = 3 },
        .{ .name = "c4_b_65536_grid_z_limit", .b = 65536, .s = 10, .c = 16, .k = 4, .d = 3 },
    };
    for (c4_specs) |s| {
        const sl = @max((s.k - 1) * s.d, 1);
        const v1_why = v1.refusalDilatedConvV2(s.b, s.s, s.c, s.k, s.d);
        const f: oc.Facts(pe.C4Arg) = .init(.{
            .prev_state = null,
            .gvn = makeFacts(&.{ s.b, s.s, s.c }, .bfloat16, 1),
            .stream_gv = makeFacts(&.{ s.b, s.s, s.c }, .bfloat16, 2),
            .conv_w = makeFacts(&.{ s.c, @max(s.k, 1) }, .bfloat16, 3),
            .out = makeFacts(&.{ s.b, s.s, s.c }, .bfloat16, 4),
            .new_state = makeFacts(&.{ s.b, sl, s.c }, .bfloat16, 5),
        });
        cases[n] = mkCase(s.name, v1_why, oc.validate(&pe.C4_CONTRACT, .metal, &f, .{
            .k_size = @intCast(@max(s.k, 0)), .dilation = @intCast(@max(s.d, 0)),
        }));
        n += 1;
    }

    // 5. Mode 6 CommitBatch / PathPack (`C6_CONTRACT`):
    //    state_cap in 1..256, state_len in 1..64, batch <= state_cap, noprev+row_map (uncalled), c_tot % 4 == 0
    const c6_specs = [_]struct { name: []const u8, b: i32, scap: i32, sl: i32, c: i32, w: i32, prev: bool, mapped: bool, pack: bool }{
        .{ .name = "c6_nomap_noprev_ok", .b = 2, .scap = 2, .sl = 6, .c = 4, .w = 4, .prev = false, .mapped = false, .pack = false },
        .{ .name = "c6_map_prev_ok", .b = 2, .scap = 8, .sl = 9, .c = 16, .w = 4, .prev = true, .mapped = true, .pack = true },
        .{ .name = "c6_noprev_map_lin_uncalled", .b = 2, .scap = 8, .sl = 9, .c = 16, .w = 4, .prev = false, .mapped = true, .pack = false },
        .{ .name = "c6_noprev_map_pack_uncalled", .b = 2, .scap = 8, .sl = 9, .c = 16, .w = 4, .prev = false, .mapped = true, .pack = true },
        .{ .name = "c6_scap256_sl64_ok", .b = 2, .scap = 256, .sl = 64, .c = 16, .w = 4, .prev = true, .mapped = true, .pack = false },
        .{ .name = "c6_scap257_over", .b = 2, .scap = 257, .sl = 6, .c = 16, .w = 4, .prev = true, .mapped = true, .pack = false },
        .{ .name = "c6_sl65_over", .b = 2, .scap = 8, .sl = 65, .c = 16, .w = 4, .prev = true, .mapped = true, .pack = false },
        .{ .name = "c6_b_gt_scap_bad", .b = 4, .scap = 2, .sl = 6, .c = 16, .w = 4, .prev = true, .mapped = true, .pack = false },
        .{ .name = "c6_nomap_ne_bad", .b = 2, .scap = 4, .sl = 6, .c = 16, .w = 4, .prev = true, .mapped = false, .pack = false },
        .{ .name = "c6_c3_bad", .b = 2, .scap = 2, .sl = 6, .c = 3, .w = 4, .prev = true, .mapped = false, .pack = false },
    };
    for (c6_specs) |s| {
        const rm_sh = [_]i32{s.b};
        const prev_sh = [_]i32{ s.scap, s.sl, s.c };
        const gvn_sh = [_]i32{ s.b, s.w, s.c };
        const pl_sh = [_]i32{s.b};
        const v1_why = v1.refusalCommitBatch(
            if (s.prev) .{ .shape = &prev_sh, .dtype = .bfloat16 } else null,
            .{ .shape = &gvn_sh, .dtype = .bfloat16 },
            .{ .shape = &pl_sh, .dtype = .int32 },
            if (s.mapped) .{ .shape = &rm_sh, .dtype = .int32 } else null,
            s.scap,
            s.sl,
            s.c,
        );
        const f: oc.Facts(pe.C6Arg) = .init(.{
            .prev_conv = if (s.prev) makeFacts(&prev_sh, .bfloat16, 1) else null,
            .gvn = makeFacts(&gvn_sh, .bfloat16, 2),
            .path_lens = makeFacts(&pl_sh, .int32, 3),
            .row_map = if (s.mapped) makeFacts(&rm_sh, .int32, 4) else null,
            .next_conv = makeFacts(&prev_sh, .bfloat16, 5),
        });
        cases[n] = mkCase(s.name, v1_why, oc.validate(&pe.C6_CONTRACT, .metal, &f, .{ .path_pack = s.pack }));
        n += 1;
    }

    const allowed = [_]rg.AllowedDiff{
        .{
            .name = "gn_unaligned_key_offset2",
            .v1_ok = true,
            .v2_ok = false,
            .reason = "v2 enforces 8-byte byte_offset alignment for bfloat4 device loads in PLE GateNorm",
        },
        .{
            .name = "gn_h2304_cblk2_uncalled",
            .v1_ok = true,
            .v2_ok = false,
            .reason = "v1 accepts hidden > 2048 (C_BLK=2), but all callers (plugins/qwen4_hint8) use hidden=2048 (C_BLK=1); C_BLK=2 graphs omitted",
        },
        .{
            .name = "gn_h4096_cblk2_uncalled",
            .v1_ok = true,
            .v2_ok = false,
            .reason = "v1 accepts hidden > 2048 (C_BLK=2), but all callers (plugins/qwen4_hint8) use hidden=2048 (C_BLK=1); C_BLK=2 graphs omitted",
        },
        .{
            .name = "gn_m_65536_grid_y_limit",
            .v1_ok = true,
            .v2_ok = false,
            .reason = "v2 caps GateNorm grid.y (m_rows) at 65535; v1 has no explicit grid-y cap",
        },
        .{
            .name = "gnv2_h2304_cblk2_uncalled",
            .v1_ok = true,
            .v2_ok = false,
            .reason = "v1 accepts hidden > 2048 (C_BLK=2), but all callers (plugins/qwen4_hint8) use hidden=2048 (C_BLK=1); C_BLK=2 graphs omitted",
        },
        .{
            .name = "gnv2_wr_h4096_cblk2_uncalled",
            .v1_ok = true,
            .v2_ok = false,
            .reason = "v1 accepts hidden > 2048 (C_BLK=2), but all callers (plugins/qwen4_hint8) use hidden=2048 (C_BLK=1); C_BLK=2 graphs omitted",
        },
        .{
            .name = "gnv2_m_65536_grid_y_limit",
            .v1_ok = true,
            .v2_ok = false,
            .reason = "v2 caps GateNorm V2 grid.y (m_rows) at 65535; v1 has no explicit grid-y cap",
        },
        .{
            .name = "c2_noprev_map_lin_uncalled",
            .v1_ok = true,
            .v2_ok = false,
            .reason = "v1 accepts noprev + row_map, but caller (plugins/qwen4_hint8/src/mtp.zig:19253-19254) only passes row_map when prev_state is non-null",
        },
        .{
            .name = "c2_noprev_map_fork_uncalled",
            .v1_ok = true,
            .v2_ok = false,
            .reason = "v1 accepts noprev + row_map + fork, but caller (plugins/qwen4_hint8/src/mtp.zig:19253-19254) only passes row_map when prev_state is non-null",
        },
        .{
            .name = "c2_s_65536_grid_y_limit",
            .v1_ok = true,
            .v2_ok = false,
            .reason = "v2 caps C2 grid.y (seq_len) at 65535; v1 has no explicit grid-y cap",
        },
        .{
            .name = "c2_b_65536_grid_z_limit",
            .v1_ok = true,
            .v2_ok = false,
            .reason = "v2 caps C2 grid.z (batch) at 65535; v1 has no explicit grid-z cap",
        },
        .{
            .name = "c4_k5_uncalled",
            .v1_ok = true,
            .v2_ok = false,
            .reason = "v1 accepts C4 K=5..8, but all callers (plugins/qwen4_hint8/src/ple.zig:587,719) use K=4; C4 k8 graphs omitted",
        },
        .{
            .name = "c4_k8_uncalled",
            .v1_ok = true,
            .v2_ok = false,
            .reason = "v1 accepts C4 K=5..8, but all callers (plugins/qwen4_hint8/src/ple.zig:587,719) use K=4; C4 k8 graphs omitted",
        },
        .{
            .name = "c4_gy_65536_grid_y_limit",
            .v1_ok = true,
            .v2_ok = false,
            .reason = "v2 caps C4 grid.y (dilation * n_blk) at 65535; v1 has no explicit grid-y cap",
        },
        .{
            .name = "c4_b_65536_grid_z_limit",
            .v1_ok = true,
            .v2_ok = false,
            .reason = "v2 caps C4 grid.z (batch) at 65535; v1 has no explicit grid-z cap",
        },
        .{
            .name = "c6_noprev_map_lin_uncalled",
            .v1_ok = true,
            .v2_ok = false,
            .reason = "v1 accepts noprev + row_map, but caller (plugins/qwen4_hint8/src/mtp.zig:27238-27255) only passes row_map when prev_conv is non-null",
        },
        .{
            .name = "c6_noprev_map_pack_uncalled",
            .v1_ok = true,
            .v2_ok = false,
            .reason = "v1 accepts noprev + row_map + path_pack, but caller (plugins/qwen4_hint8/src/mtp.zig:27238-27255) only passes row_map when prev_conv is non-null",
        },
    };
    try rg.checkRefusalGrid(cases[0..n], &allowed);

    // Deterministic frozen table generation from live v1 answers for #79.
    var aw: std.Io.Writer.Allocating = .init(std.testing.allocator);
    defer aw.deinit();
    try rg.writeFrozenTable(&aw.writer, "PLE_EXT_FROZEN", cases[0..n]);
    const rendered = aw.written();
    try std.testing.expect(std.mem.indexOf(u8, rendered, "gn_h255_under") != null);
    try std.testing.expect(std.mem.indexOf(u8, rendered, "c6_scap257_over") != null);
}
