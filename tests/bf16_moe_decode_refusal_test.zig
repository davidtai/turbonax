// SPDX-License-Identifier: Apache-2.0
//! BF16 MoE Decode v1-vs-v2 Refusal Parity Host Test (`tests/bf16_moe_decode_refusal_test.zig`).
//!
//! Compares v2's `op_contract.validate()` against v1's frozen refusal answers (captured from
//! `src/w8a8/bf16_moe_refusal.zig` at `main` `82634d5c` via `refusal_grid.writeFrozenTable`)
//! over identical boundary grids using the shared `groups/common/refusal_grid.zig` helper.

const std = @import("std");
const qs = @import("quicksilver");
const oc = qs.op_contract;
const rg = @import("refusal_grid");
const nax_bf16 = @import("turbonax_nax_bf16");

/// Frozen live answers of `src/w8a8/bf16_moe_refusal.zig` at `main` `82634d5c`.
/// Never edit a row to make a test pass: deliberate v2 differences belong in `allowed` below.
const BF16_MOE_DECODE_FROZEN = [_]rg.FrozenRow{
    .{ .name = "s1_k256_ok", .v1_ok = true },
    .{ .name = "s1_k255_under", .v1_ok = false },
    .{ .name = "s1_k257_over", .v1_ok = false },
    .{ .name = "s1_k512_u32_ok", .v1_ok = true },
    .{ .name = "s1_ind_i32_uncalled", .v1_ok = true },
    .{ .name = "s1_inter0_under", .v1_ok = false },
    .{ .name = "s1_ind_i8_bad", .v1_ok = false },
    .{ .name = "s1_pairs_65535_ok", .v1_ok = true },
    .{ .name = "s1_pairs_65536_grid_y_limit", .v1_ok = true },
    .{ .name = "s2_inter256_ok", .v1_ok = true },
    .{ .name = "s2_topk17_shared_ok", .v1_ok = true },
    .{ .name = "s2_inter255_under", .v1_ok = false },
    .{ .name = "s2_inter257_over", .v1_ok = false },
    .{ .name = "s2_ko0_under", .v1_ok = false },
    .{ .name = "s2_half_shared_bad", .v1_ok = false },
    .{ .name = "s2_sc_i32_bad", .v1_ok = false },
    .{ .name = "s2_ind_i32_uncalled", .v1_ok = true },
    .{ .name = "s2_sc_f32_uncalled", .v1_ok = true },
    .{ .name = "s2_sc_f16_uncalled", .v1_ok = true },
    .{ .name = "s2_gate_f32_uncalled", .v1_ok = true },
    .{ .name = "s2_gate_f16_uncalled", .v1_ok = true },
    .{ .name = "s2_m_65535_ok", .v1_ok = true },
    .{ .name = "s2_m_65536_grid_y_limit", .v1_ok = true },
    .{ .name = "s1_unaligned_x_offset2", .v1_ok = true },
};

fn frozenV1Ok(name: []const u8) bool {
    for (BF16_MOE_DECODE_FROZEN) |row| {
        if (std.mem.eql(u8, row.name, name)) return row.v1_ok;
    }
    @panic("missing frozen v1 refusal row");
}

fn makeFacts(shape: []const i32, dt: oc.DType, handle: usize) oc.ArgFacts {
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
        .dtype = dt,
        .ndim = @intCast(shape.len),
        .shape = dims,
        .strides = strides,
        .buffer_id = handle,
        .byte_offset = 0,
    };
}

fn mkCase(name: []const u8, v2_res: anytype) rg.GridOutcome {
    const v2_ok = if (v2_res) |_| true else |_| false;
    return .{ .name = name, .v1_ok = frozenV1Ok(name), .v2_ok = v2_ok };
}

test "refusal-parity: bf16_moe S1 & S2 boundary grid" {
    const bm = nax_bf16.bf16_moe_decode;
    var cases: [32]rg.GridOutcome = undefined;
    var n: usize = 0;

    // S1: K at/under/over 256 multiple, inter=1/0, inds u32/i32(uncalled)/i8, grid-y 65535/65536
    const s1_specs = [_]struct { name: []const u8, m: i32, k: i32, inter: i32, topk: i32, ind_dt: oc.DType }{
        .{ .name = "s1_k256_ok", .m = 1, .k = 256, .inter = 1, .topk = 1, .ind_dt = .uint32 },
        .{ .name = "s1_k255_under", .m = 1, .k = 255, .inter = 8, .topk = 2, .ind_dt = .uint32 },
        .{ .name = "s1_k257_over", .m = 1, .k = 257, .inter = 8, .topk = 2, .ind_dt = .uint32 },
        .{ .name = "s1_k512_u32_ok", .m = 2, .k = 512, .inter = 261, .topk = 4, .ind_dt = .uint32 },
        .{ .name = "s1_ind_i32_uncalled", .m = 2, .k = 512, .inter = 261, .topk = 4, .ind_dt = .int32 },
        .{ .name = "s1_inter0_under", .m = 1, .k = 256, .inter = 0, .topk = 2, .ind_dt = .uint32 },
        .{ .name = "s1_ind_i8_bad", .m = 1, .k = 256, .inter = 8, .topk = 2, .ind_dt = .int8 },
        .{ .name = "s1_pairs_65535_ok", .m = 65535, .k = 256, .inter = 8, .topk = 1, .ind_dt = .uint32 },
        .{ .name = "s1_pairs_65536_grid_y_limit", .m = 65536, .k = 256, .inter = 8, .topk = 1, .ind_dt = .uint32 },
    };
    for (s1_specs) |s| {
        const x_sh = [_]i32{ s.m, s.k };
        const w_sh = [_]i32{ 4, s.inter * 2, s.k };
        const i_sh = [_]i32{ s.m, s.topk };
        const a_sh = [_]i32{ s.m * s.topk, s.inter };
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
        cases[n] = mkCase(s.name, v2_res);
        n += 1;
    }

    // S2: inter at/under/over 256 multiple, shared/gate pairing, k_out=1/0, topk=16/17,
    //     uncalled i32/f32/f16 dtypes, and grid-y M=65535/65536
    const s2_specs = [_]struct { name: []const u8, m: i32, ko: i32, inter: i32, topk: i32, sh: bool, gt: bool, ind_dt: oc.DType, sc_dt: oc.DType, gt_dt: oc.DType }{
        .{ .name = "s2_inter256_ok", .m = 1, .ko = 1, .inter = 256, .topk = 16, .sh = false, .gt = false, .ind_dt = .uint32, .sc_dt = .bfloat16, .gt_dt = .bfloat16 },
        .{ .name = "s2_topk17_shared_ok", .m = 2, .ko = 64, .inter = 256, .topk = 17, .sh = true, .gt = true, .ind_dt = .uint32, .sc_dt = .bfloat16, .gt_dt = .bfloat16 },
        .{ .name = "s2_inter255_under", .m = 1, .ko = 64, .inter = 255, .topk = 4, .sh = false, .gt = false, .ind_dt = .uint32, .sc_dt = .bfloat16, .gt_dt = .bfloat16 },
        .{ .name = "s2_inter257_over", .m = 1, .ko = 64, .inter = 257, .topk = 4, .sh = false, .gt = false, .ind_dt = .uint32, .sc_dt = .bfloat16, .gt_dt = .bfloat16 },
        .{ .name = "s2_ko0_under", .m = 1, .ko = 0, .inter = 256, .topk = 4, .sh = false, .gt = false, .ind_dt = .uint32, .sc_dt = .bfloat16, .gt_dt = .bfloat16 },
        .{ .name = "s2_half_shared_bad", .m = 1, .ko = 64, .inter = 256, .topk = 4, .sh = true, .gt = false, .ind_dt = .uint32, .sc_dt = .bfloat16, .gt_dt = .bfloat16 },
        .{ .name = "s2_sc_i32_bad", .m = 1, .ko = 64, .inter = 256, .topk = 4, .sh = false, .gt = false, .ind_dt = .uint32, .sc_dt = .int32, .gt_dt = .bfloat16 },
        .{ .name = "s2_ind_i32_uncalled", .m = 1, .ko = 64, .inter = 256, .topk = 4, .sh = false, .gt = false, .ind_dt = .int32, .sc_dt = .bfloat16, .gt_dt = .bfloat16 },
        .{ .name = "s2_sc_f32_uncalled", .m = 1, .ko = 64, .inter = 256, .topk = 4, .sh = false, .gt = false, .ind_dt = .uint32, .sc_dt = .float32, .gt_dt = .bfloat16 },
        .{ .name = "s2_sc_f16_uncalled", .m = 1, .ko = 64, .inter = 256, .topk = 4, .sh = false, .gt = false, .ind_dt = .uint32, .sc_dt = .float16, .gt_dt = .bfloat16 },
        .{ .name = "s2_gate_f32_uncalled", .m = 1, .ko = 64, .inter = 256, .topk = 4, .sh = true, .gt = true, .ind_dt = .uint32, .sc_dt = .bfloat16, .gt_dt = .float32 },
        .{ .name = "s2_gate_f16_uncalled", .m = 1, .ko = 64, .inter = 256, .topk = 4, .sh = true, .gt = true, .ind_dt = .uint32, .sc_dt = .bfloat16, .gt_dt = .float16 },
        .{ .name = "s2_m_65535_ok", .m = 65535, .ko = 64, .inter = 256, .topk = 1, .sh = false, .gt = false, .ind_dt = .uint32, .sc_dt = .bfloat16, .gt_dt = .bfloat16 },
        .{ .name = "s2_m_65536_grid_y_limit", .m = 65536, .ko = 64, .inter = 256, .topk = 1, .sh = false, .gt = false, .ind_dt = .uint32, .sc_dt = .bfloat16, .gt_dt = .bfloat16 },
    };
    for (s2_specs) |s| {
        const p = s.m * s.topk;
        const act_sh = [_]i32{ p, s.inter };
        const w_sh = [_]i32{ 20, s.ko, s.inter };
        const i_sh = [_]i32{p};
        const sc_sh = [_]i32{p};
        const sh_sh = [_]i32{ s.m, s.ko };
        const gt_sh = [_]i32{s.m};
        const f: oc.Facts(bm.S2Arg) = .init(.{
            .act = makeFacts(&act_sh, .bfloat16, 1),
            .w_dn = makeFacts(&w_sh, .bfloat16, 2),
            .inds = makeFacts(&i_sh, s.ind_dt, 3),
            .scores = makeFacts(&sc_sh, s.sc_dt, 4),
            .shared = if (s.sh) makeFacts(&sh_sh, .bfloat16, 5) else null,
            .gate = if (s.gt) makeFacts(&gt_sh, s.gt_dt, 6) else null,
            .out = makeFacts(&sh_sh, .bfloat16, 7),
        });
        const v2_res = oc.validate(&bm.S2_CONTRACT, .metal, &f, .{
            .num_experts = 20,
            .topk = @intCast(@max(s.topk, 0)),
        });
        cases[n] = mkCase(s.name, v2_res);
        n += 1;
    }

    // Named stricter-alignment exception: checkS1 (`bf16_moe_decode.zig:206`) enforces 8-byte byte_offset alignment on x/w (`bfloat4` loads).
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
        cases[n] = mkCase("s1_unaligned_x_offset2", oc.validate(&bm.S1_CONTRACT, .metal, &f, .{
            .num_experts = 4,
            .inter = 8,
            .topk = 2,
        }));
        n += 1;
    }

    try std.testing.expectEqual(BF16_MOE_DECODE_FROZEN.len, n);

    const allowed = [_]rg.AllowedDiff{
        .{
            .name = "s1_unaligned_x_offset2",
            .v1_ok = true,
            .v2_ok = false,
            .reason = "v2 enforces 8-byte byte_offset alignment for bfloat4 device loads in bf16_moe S1",
        },
        .{
            .name = "s1_ind_i32_uncalled",
            .v1_ok = true,
            .v2_ok = false,
            .reason = "v1 accepts i32 indices, but the only caller (plugins/qwen4_hint8/src/hint8_moe.zig:flattenIndsU32) always passes u32",
        },
        .{
            .name = "s2_ind_i32_uncalled",
            .v1_ok = true,
            .v2_ok = false,
            .reason = "v1 accepts i32 indices, but the only caller (plugins/qwen4_hint8/src/hint8_moe.zig:flattenIndsU32) always passes u32",
        },
        .{
            .name = "s2_sc_f32_uncalled",
            .v1_ok = true,
            .v2_ok = false,
            .reason = "v1 accepts f32 scores, but the only caller (plugins/qwen4_hint8/src/hint8_moe.zig) always passes out_dt=bf16",
        },
        .{
            .name = "s2_sc_f16_uncalled",
            .v1_ok = true,
            .v2_ok = false,
            .reason = "v1 accepts f16 scores, but the only caller (plugins/qwen4_hint8/src/hint8_moe.zig) always passes out_dt=bf16",
        },
        .{
            .name = "s2_gate_f32_uncalled",
            .v1_ok = true,
            .v2_ok = false,
            .reason = "v1 accepts f32 gate, but the only caller (plugins/qwen4_hint8/src/hint8_moe.zig) always passes out_dt=bf16",
        },
        .{
            .name = "s2_gate_f16_uncalled",
            .v1_ok = true,
            .v2_ok = false,
            .reason = "v1 accepts f16 gate, but the only caller (plugins/qwen4_hint8/src/hint8_moe.zig) always passes out_dt=bf16",
        },
        .{
            .name = "s1_pairs_65536_grid_y_limit",
            .v1_ok = true,
            .v2_ok = false,
            .reason = "v2 caps S1 grid.y (total_pairs) at MAX_GRID_Y=65535; v1 has no explicit grid-y cap (served caller uses M<=4)",
        },
        .{
            .name = "s2_m_65536_grid_y_limit",
            .v1_ok = true,
            .v2_ok = false,
            .reason = "v2 caps S2 grid.y (M) at MAX_GRID_Y=65535; v1 has no explicit grid-y cap (served caller uses M<=4)",
        },
    };
    try rg.checkRefusalGrid(cases[0..n], &allowed);
}
