// SPDX-License-Identifier: Apache-2.0
//! Live GPU 0-ULP Parity, Red-First, Row-Invariance (`M = 1..16`), 6 Compiled GPU Mutants,
//! AOT `rt_jit == 0`, and Standard Speed Gate for MLX-Exact Two-Launch
//! oQ4e MoE Decode (`turbonax_nax_bf16.moe_decode`).
//!
//! Reference oracle: Apple MLX 0.33.0's own vendored Metal kernels (`qs.metal_units`:
//! `affine_qmv_fast` / `affine_qmv` + `qs.ops.bf16GemmNt(..., .mlx)` + exact BF16 `SwiGLU`
//! & `col_reduce_small` combine) executed on the EXACT same `MTLBuffer`s.

const std = @import("std");
const qs = @import("quicksilver");
const bf16 = @import("turbonax_nax_bf16");
const int8 = @import("turbonax_nax_int8");
const stock_fx = @import("oq4e_decode_fixture.zig");
const harness = @import("gpu_gate_harness.zig");

const moe_dec = bf16.moe_decode;
const sigtab = bf16.sigtab_gates;

fn splitmix64(x_in: u64) u64 {
    var z = x_in +% 0x9E3779B97F4A7C15;
    z = (z ^ (z >> 30)) *% 0xBF58476D1CE4E5B9;
    z = (z ^ (z >> 27)) *% 0x94D049BB133111EB;
    return z ^ (z >> 31);
}

fn f32FromBf16(bits: u16) f32 {
    return @bitCast(@as(u32, bits) << 16);
}

fn bf16FromF32Rne(x: f32) u16 {
    const u: u32 = @bitCast(x);
    if ((u & 0x7FFF_FFFF) > 0x7F80_0000) return 0x7FC0;
    const lsb: u32 = (u >> 16) & 1;
    const rounded: u32 = u +% 0x7FFF +% lsb;
    return @intCast(rounded >> 16);
}

fn bf16Mul(a: u16, b: u16) u16 {
    return bf16FromF32Rne(f32FromBf16(a) * f32FromBf16(b));
}

fn bf16Add(a: u16, b: u16) u16 {
    return bf16FromF32Rne(f32FromBf16(a) + f32FromBf16(b));
}

fn bf16Swiglu(g_bits: u16, u_bits: u16) u16 {
    const sg = sigtab.bf16SigmoidBits(g_bits);
    const t = bf16Mul(g_bits, sg);
    return bf16Mul(t, u_bits);
}

fn fillRandomBf16(dst: []u16, seed: u64, scale: f32) void {
    var x = seed;
    for (dst) |*v| {
        x = splitmix64(x);
        const u: f32 = @as(f32, @floatFromInt((x >> 40) & 0xFFFF)) / 32768.0 - 1.0;
        v.* = bf16FromF32Rne(u * scale);
    }
}

fn fillRandomU32(dst: []u32, seed: u64) void {
    var x = seed;
    for (dst) |*v| {
        x = splitmix64(x);
        v.* = @truncate(x);
    }
}

fn countDiffU16(a: []const u16, b: []const u16, label: []const u8) usize {
    var mis: usize = 0;
    for (a, b, 0..) |va, vb, idx| {
        if (va != vb) {
            if (mis < 4) {
                std.debug.print("  [MISMATCH {s}] idx={d} ref=0x{x:0>4} ({d:.5}) got=0x{x:0>4} ({d:.5})\n", .{
                    label, idx, va, f32FromBf16(va), vb, f32FromBf16(vb),
                });
            }
            mis += 1;
        }
    }
    return mis;
}

fn patchMslExact(alloc: std.mem.Allocator, src: []const u8, needle: []const u8, repl: []const u8, expected_count: usize) ![:0]u8 {
    var count: usize = 0;
    var scan: usize = 0;
    while (std.mem.indexOfPos(u8, src, scan, needle)) |p| {
        count += 1;
        scan = p + needle.len;
    }
    if (count == 0) return error.PatchMarkerNotFound;
    if (count != expected_count) return error.PatchMarkerAmbiguous;
    const out_len = src.len - count * needle.len + count * repl.len;
    var out = try alloc.allocSentinel(u8, out_len, 0);
    var src_i: usize = 0;
    var dst_i: usize = 0;
    while (std.mem.indexOfPos(u8, src, src_i, needle)) |p| {
        const prefix = p - src_i;
        @memcpy(out[dst_i .. dst_i + prefix], src[src_i..p]);
        dst_i += prefix;
        @memcpy(out[dst_i .. dst_i + repl.len], repl);
        dst_i += repl.len;
        src_i = p + needle.len;
    }
    const tail = src.len - src_i;
    @memcpy(out[dst_i .. dst_i + tail], src[src_i..]);
    return out;
}

fn sliceRow(t: qs.Tensor, row: usize, row_elems: usize, new_shape: []const i32) !qs.Tensor {
    const off = row * row_elems * t.dtype.byteSize();
    const adv = try t.advanceBytes(off);
    var v = try qs.Tensor.initContiguous(adv.mtlBuf(), adv.byteOffset(), adv.hostPtr(), new_shape, t.dtype);
    v.owner = t.owner;
    return v;
}

const StockQmvArg = bf16.affine_matmul.MatmulArg;
const StockQmvRoute = enum { metal };
const STOCK_QMV_1ROW_CONTRACT: qs.op_contract.OpContract(StockQmvArg, StockQmvRoute, void, void) = .{
    .args = .init(.{
        .x_in = .{ .role = .buffer_ro, .required = true, .rank = qs.op_contract.Rank.exact(2), .dtypes = qs.op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .at_least, .in_place_with = null },
        .w_q = .{ .role = .buffer_ro, .required = true, .rank = qs.op_contract.Rank.exact(2), .dtypes = qs.op_contract.DTypeSet.only(.uint32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .at_least, .in_place_with = null },
        .w_scales = .{ .role = .buffer_ro, .required = true, .rank = qs.op_contract.Rank.exact(2), .dtypes = qs.op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .at_least, .in_place_with = null },
        .w_biases = .{ .role = .buffer_ro, .required = true, .rank = qs.op_contract.Rank.exact(2), .dtypes = qs.op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .at_least, .in_place_with = null },
        .y_out = .{ .role = .buffer_wo, .required = true, .rank = qs.op_contract.Rank.exact(2), .dtypes = qs.op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .at_least, .in_place_with = null },
    }),
    .kernels = .init(.{ .metal = &.{
        "affine_qmv_fast_bfloat16_t_gs_64_b_4_hgs_0_batch_0_pr_0_r_4",
        "affine_qmv_bfloat16_t_gs_64_b_4_hgs_0_batch_0_pr_0_r_4",
        "affine_qmv_fast_bfloat16_t_gs_128_b_8_hgs_0_batch_0_pr_0_r_4",
        "affine_qmv_fast_bfloat16_t_gs_64_b_8_hgs_0_batch_0_pr_1_r_4",
    } }),
    .dims = struct {
        fn run(facts: *const qs.op_contract.Facts(StockQmvArg), _: void) qs.op_contract.Error!qs.op_contract.Need(StockQmvArg, void) {
            var elems: std.EnumArray(StockQmvArg, u64) = std.EnumArray(StockQmvArg, u64).initFill(0);
            inline for (std.enums.values(StockQmvArg)) |tag| {
                const af = facts.get(tag) orelse return error.InvalidShape;
                var n: u64 = 1;
                for (0..af.ndim) |di| n = try qs.op_contract.checkedMulU64(n, try qs.op_contract.checkedPosDimU32(af.shape[di]));
                elems.set(tag, n);
            }
            return .{ .dims = {}, .elems = elems };
        }
    }.run,
};

/// Dispatch Apple MLX 0.33.0's own vendored `affine_qmv_fast` / `affine_qmv` kernel for 1 row.
fn encodeStockQmv1Row(
    enc: *qs.Encoder,
    pso: qs.Pipeline,
    w_q: qs.Tensor,
    w_s: qs.Tensor,
    w_b: qs.Tensor,
    x: qs.Tensor,
    y: qs.Tensor,
    k: u32,
    n: u32,
) !void {
    const facts: qs.op_contract.Facts(StockQmvArg) = .init(.{
        .x_in = x.facts(),
        .w_q = w_q.facts(),
        .w_scales = w_s.facts(),
        .w_biases = w_b.facts(),
        .y_out = y.facts(),
    });
    const v = try qs.op_contract.validate(&STOCK_QMV_1ROW_CONTRACT, .metal, &facts, {});
    const k_i32: i32 = @intCast(k);
    const n_i32: i32 = @intCast(n);
    const grid_y: u32 = (n + 7) / 8;
    try enc.bindPipeline(v.ticket(), pso);
    try enc.setTensorReadOnly(w_q, 0);
    try enc.setTensorReadOnly(w_s, 1);
    try enc.setTensorReadOnly(w_b, 2);
    try enc.setTensorReadOnly(x, 3);
    try enc.setTensor(y, 4);
    try enc.setValue(i32, &k_i32, 5);
    try enc.setValue(i32, &n_i32, 6);
    try enc.launchThreadgroups(v.ticket(), .{ 1, grid_y, 1 }, .{ 32, 2, 1 });
}

const StockQmvPsos = struct {
    q4_g64_fast: qs.Pipeline,
    q4_g64_gen: qs.Pipeline,
    q8_g128_fast: qs.Pipeline,
    q8_g64_fast_pr1: qs.Pipeline,

    fn init(ctx: *qs.Context) !StockQmvPsos {
        const src = qs.metal_units.get(.kg_gather_quantized_qmv_bf16).source;
        return .{
            .q4_g64_fast = try ctx.pipelines.getOrCompile(ctx.dev, src, "affine_qmv_fast_bfloat16_t_gs_64_b_4_hgs_0_batch_0_pr_0_r_4", .mlx_safe),
            .q4_g64_gen = try ctx.pipelines.getOrCompile(ctx.dev, src, "affine_qmv_bfloat16_t_gs_64_b_4_hgs_0_batch_0_pr_0_r_4", .mlx_safe),
            .q8_g128_fast = try ctx.pipelines.getOrCompile(ctx.dev, src, "affine_qmv_fast_bfloat16_t_gs_128_b_8_hgs_0_batch_0_pr_0_r_4", .mlx_safe),
            .q8_g64_fast_pr1 = try ctx.pipelines.getOrCompile(ctx.dev, src, "affine_qmv_fast_bfloat16_t_gs_64_b_8_hgs_0_batch_0_pr_1_r_4", .mlx_safe),
        };
    }
};

const MoeFixture = struct {
    e: u32,
    h: u32,
    ni: u32,
    ns: u32,
    topk: u32,
    w_gu_q: qs.Tensor,
    w_gu_s: qs.Tensor,
    w_gu_b: qs.Tensor,
    w_dn_q: qs.Tensor,
    w_dn_s: qs.Tensor,
    w_dn_b: qs.Tensor,
    sg_q: qs.Tensor,
    sg_s: qs.Tensor,
    sg_b: qs.Tensor,
    su_q: qs.Tensor,
    su_s: qs.Tensor,
    su_b: qs.Tensor,
    sd_q: qs.Tensor,
    sd_s: qs.Tensor,
    sd_b: qs.Tensor,
    g_q: qs.Tensor,
    g_s: qs.Tensor,
    g_b: qs.Tensor,
    g_bf16: qs.Tensor,

    fn alloc(arena: *qs.Arena, e: u32, h: u32, ni: u32, ns: u32, seed: u64) !MoeFixture {
        var f: MoeFixture = .{
            .e = e,
            .h = h,
            .ni = ni,
            .ns = ns,
            .topk = 8,
            .w_gu_q = try arena.allocTensor(&.{ @intCast(e), @intCast(2 * ni), @intCast(h / 8) }, .uint32),
            .w_gu_s = try arena.allocTensor(&.{ @intCast(e), @intCast(2 * ni), @intCast(h / 64) }, .bfloat16),
            .w_gu_b = try arena.allocTensor(&.{ @intCast(e), @intCast(2 * ni), @intCast(h / 64) }, .bfloat16),
            .w_dn_q = try arena.allocTensor(&.{ @intCast(e), @intCast(h), @intCast(ni / 8) }, .uint32),
            .w_dn_s = try arena.allocTensor(&.{ @intCast(e), @intCast(h), @intCast(ni / 64) }, .bfloat16),
            .w_dn_b = try arena.allocTensor(&.{ @intCast(e), @intCast(h), @intCast(ni / 64) }, .bfloat16),
            .sg_q = try arena.allocTensor(&.{ @intCast(ns), @intCast(h / 4) }, .uint32),
            .sg_s = try arena.allocTensor(&.{ @intCast(ns), @intCast(h / 128) }, .bfloat16),
            .sg_b = try arena.allocTensor(&.{ @intCast(ns), @intCast(h / 128) }, .bfloat16),
            .su_q = try arena.allocTensor(&.{ @intCast(ns), @intCast(h / 4) }, .uint32),
            .su_s = try arena.allocTensor(&.{ @intCast(ns), @intCast(h / 128) }, .bfloat16),
            .su_b = try arena.allocTensor(&.{ @intCast(ns), @intCast(h / 128) }, .bfloat16),
            .sd_q = try arena.allocTensor(&.{ @intCast(h), @intCast(ns / 4) }, .uint32),
            .sd_s = try arena.allocTensor(&.{ @intCast(h), @intCast(ns / 128) }, .bfloat16),
            .sd_b = try arena.allocTensor(&.{ @intCast(h), @intCast(ns / 128) }, .bfloat16),
            .g_q = try arena.allocTensor(&.{ 1, @intCast(h / 4) }, .uint32),
            .g_s = try arena.allocTensor(&.{ 1, @intCast(h / 64) }, .bfloat16),
            .g_b = try arena.allocTensor(&.{ 1, @intCast(h / 64) }, .bfloat16),
            .g_bf16 = try arena.allocTensor(&.{ 1, @intCast(h) }, .bfloat16),
        };
        fillRandomU32(f.w_gu_q.hostSlice(u32).?, seed ^ 0x101);
        fillRandomBf16(f.w_gu_s.hostSlice(u16).?, seed ^ 0x102, 0.02);
        fillRandomBf16(f.w_gu_b.hostSlice(u16).?, seed ^ 0x103, 0.05);
        fillRandomU32(f.w_dn_q.hostSlice(u32).?, seed ^ 0x104);
        fillRandomBf16(f.w_dn_s.hostSlice(u16).?, seed ^ 0x105, 0.02);
        fillRandomBf16(f.w_dn_b.hostSlice(u16).?, seed ^ 0x106, 0.05);
        fillRandomU32(f.sg_q.hostSlice(u32).?, seed ^ 0x201);
        fillRandomBf16(f.sg_s.hostSlice(u16).?, seed ^ 0x202, 0.005);
        fillRandomBf16(f.sg_b.hostSlice(u16).?, seed ^ 0x203, 0.04);
        fillRandomU32(f.su_q.hostSlice(u32).?, seed ^ 0x204);
        fillRandomBf16(f.su_s.hostSlice(u16).?, seed ^ 0x205, 0.005);
        fillRandomBf16(f.su_b.hostSlice(u16).?, seed ^ 0x206, 0.04);
        fillRandomU32(f.sd_q.hostSlice(u32).?, seed ^ 0x207);
        fillRandomBf16(f.sd_s.hostSlice(u16).?, seed ^ 0x208, 0.005);
        fillRandomBf16(f.sd_b.hostSlice(u16).?, seed ^ 0x209, 0.04);
        fillRandomU32(f.g_q.hostSlice(u32).?, seed ^ 0x301);
        fillRandomBf16(f.g_s.hostSlice(u16).?, seed ^ 0x302, 0.005);
        fillRandomBf16(f.g_b.hostSlice(u16).?, seed ^ 0x303, 0.04);
        fillRandomBf16(f.g_bf16.hostSlice(u16).?, seed ^ 0x304, 0.15);
        return f;
    }
};

const GateMode = enum { q8_g64, bf16_split8 };

/// Runs Apple MLX 0.33.0's exact normal path (`affine_qmv_fast`/`affine_qmv` + `SwiGLU` +
/// `col_reduce_small` + `sigmoid(gate) * shared`) for rows `0..m-1`.
fn runStockMlxReference(
    ctx: *qs.Context,
    scratch: *qs.Arena,
    psos: StockQmvPsos,
    fix: MoeFixture,
    x: qs.Tensor,
    rhs: qs.Tensor,
    scores: qs.Tensor,
    m: u32,
    gate_mode: GateMode,
    h_ref_out: []u16,
    sh_down_out: []u16,
    sg_logit_out: []u16,
    y_ref_out: []u16,
) !void {
    const topk = fix.topk;
    const h = fix.h;
    const ni = fix.ni;
    const ns = fix.ns;
    const stride = moe_dec.scratchStride(topk, ni, ns, true);
    const dn_pso = if ((ni % 512) == 0) psos.q4_g64_fast else psos.q4_g64_gen;

    try scratch.reset();
    const gu_tmp = try scratch.allocTensor(&.{ @intCast(topk), @intCast(2 * ni) }, .bfloat16);
    const sh_g_tmp = try scratch.allocTensor(&.{ 1, @intCast(ns) }, .bfloat16);
    const sh_u_tmp = try scratch.allocTensor(&.{ 1, @intCast(ns) }, .bfloat16);
    const g_tmp = try scratch.allocTensor(&.{ 1, 1 }, .bfloat16);
    const act_tmp = try scratch.allocTensor(&.{ @intCast(topk), @intCast(ni) }, .bfloat16);
    const sh_act_tmp = try scratch.allocTensor(&.{ 1, @intCast(ns) }, .bfloat16);
    const dn_tmp = try scratch.allocTensor(&.{ @intCast(topk), @intCast(h) }, .bfloat16);
    const sh_dn_tmp = try scratch.allocTensor(&.{ 1, @intCast(h) }, .bfloat16);

    const rhs_s = rhs.hostSlice(u32).?;
    const sc_s = scores.hostSlice(u16).?;

    for (0..m) |r| {
        const x_row = try sliceRow(x, r, h, &.{ 1, @intCast(h) });

        // Wave 1 (MLX vendored QMV): routed gate_up (8 experts) + shared gate/up + shared_expert_gate
        {
            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            for (0..topk) |slot| {
                const ex = rhs_s[r * topk + slot];
                const w_q_e = try sliceRow(fix.w_gu_q, ex, 2 * ni * (h / 8), &.{ @intCast(2 * ni), @intCast(h / 8) });
                const w_s_e = try sliceRow(fix.w_gu_s, ex, 2 * ni * (h / 64), &.{ @intCast(2 * ni), @intCast(h / 64) });
                const w_b_e = try sliceRow(fix.w_gu_b, ex, 2 * ni * (h / 64), &.{ @intCast(2 * ni), @intCast(h / 64) });
                const y_e = try sliceRow(gu_tmp, slot, 2 * ni, &.{ 1, @intCast(2 * ni) });
                try encodeStockQmv1Row(&enc, psos.q4_g64_fast, w_q_e, w_s_e, w_b_e, x_row, y_e, h, 2 * ni);
            }
            try encodeStockQmv1Row(&enc, psos.q8_g128_fast, fix.sg_q, fix.sg_s, fix.sg_b, x_row, sh_g_tmp, h, ns);
            try encodeStockQmv1Row(&enc, psos.q8_g128_fast, fix.su_q, fix.su_s, fix.su_b, x_row, sh_u_tmp, h, ns);
            switch (gate_mode) {
                .q8_g64 => try encodeStockQmv1Row(&enc, psos.q8_g64_fast_pr1, fix.g_q, fix.g_s, fix.g_b, x_row, g_tmp, h, 1),
                .bf16_split8 => try qs.ops.bf16GemmNt(ctx.dev, &ctx.pipelines, &enc, x_row, fix.g_bf16, g_tmp, .mlx),
            }
            enc.end();
            _ = try cb.commitAndWait();
        }

        // Exact compiled BF16 SwiGLU
        const gu_s = gu_tmp.hostSlice(u16).?;
        const act_s = act_tmp.hostSlice(u16).?;
        for (0..topk) |slot| {
            for (0..ni) |col| {
                const g_v = gu_s[slot * (2 * ni) + col];
                const u_v = gu_s[slot * (2 * ni) + ni + col];
                const sw = bf16Swiglu(g_v, u_v);
                act_s[slot * ni + col] = sw;
                h_ref_out[r * stride + slot * ni + col] = sw;
            }
        }
        const sh_g_s = sh_g_tmp.hostSlice(u16).?;
        const sh_u_s = sh_u_tmp.hostSlice(u16).?;
        const sh_act_s = sh_act_tmp.hostSlice(u16).?;
        for (0..ns) |col| {
            const sw = bf16Swiglu(sh_g_s[col], sh_u_s[col]);
            sh_act_s[col] = sw;
            h_ref_out[r * stride + topk * ni + col] = sw;
        }
        const gate_val = g_tmp.hostSlice(u16).?[0];
        h_ref_out[r * stride + topk * ni + ns] = gate_val;
        sg_logit_out[r] = gate_val;

        // Wave 2 (MLX vendored QMV): routed down (8 experts) + shared down
        {
            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            for (0..topk) |slot| {
                const ex = rhs_s[r * topk + slot];
                const w_q_e = try sliceRow(fix.w_dn_q, ex, h * (ni / 8), &.{ @intCast(h), @intCast(ni / 8) });
                const w_s_e = try sliceRow(fix.w_dn_s, ex, h * (ni / 64), &.{ @intCast(h), @intCast(ni / 64) });
                const w_b_e = try sliceRow(fix.w_dn_b, ex, h * (ni / 64), &.{ @intCast(h), @intCast(ni / 64) });
                const a_e = try sliceRow(act_tmp, slot, ni, &.{ 1, @intCast(ni) });
                const y_e = try sliceRow(dn_tmp, slot, h, &.{ 1, @intCast(h) });
                try encodeStockQmv1Row(&enc, dn_pso, w_q_e, w_s_e, w_b_e, a_e, y_e, ni, h);
            }
            try encodeStockQmv1Row(&enc, psos.q8_g128_fast, fix.sd_q, fix.sd_s, fix.sd_b, sh_act_tmp, sh_dn_tmp, ns, h);
            enc.end();
            _ = try cb.commitAndWait();
        }

        // Exact MLX col_reduce_small + sigmoid(gate) * shared combine
        const dn_s = dn_tmp.hostSlice(u16).?;
        const sd_s = sh_dn_tmp.hostSlice(u16).?;
        @memcpy(sh_down_out[r * h .. (r + 1) * h], sd_s[0..h]);
        const sg_w = sigtab.bf16SigmoidBits(gate_val);
        for (0..h) |col| {
            var lane: [8]u16 = @splat(0);
            for (0..topk) |j| {
                const p_val = bf16Mul(dn_s[j * h + col], sc_s[r * topk + j]);
                lane[j & 7] = bf16Add(p_val, lane[j & 7]);
            }
            var acc = lane[0];
            for (1..8) |l| {
                acc = bf16Add(lane[l], acc);
            }
            const sh = bf16Mul(sg_w, sd_s[col]);
            y_ref_out[r * h + col] = bf16Add(acc, sh);
        }
    }
}

fn fillRouting(rhs: []u32, scores: []u16, m: u32, e: u32, topk: u32, seed: u64) void {
    var x = seed;
    for (0..m) |r| {
        if (r == 0 and e >= 256 and topk == 8) {
            // Exercise high expert indices (past 256 MiB weight stack offset)
            const hi = [_]u32{ 255, 0, 240, 128, 1, 254, 7, 200 };
            for (0..8) |j| rhs[r * topk + j] = hi[j];
        } else if (r == 1 and e >= 256 and topk == 8) {
            for (0..8) |j| rhs[r * topk + j] = 248 + @as(u32, @intCast(j));
        } else {
            var picked: [8]u32 = undefined;
            for (0..topk) |j| {
                var cand: u32 = 0;
                while (true) {
                    x = splitmix64(x);
                    cand = @intCast((x >> 16) % e);
                    var dup = false;
                    for (0..j) |k| {
                        if (picked[k] == cand) {
                            dup = true;
                            break;
                        }
                    }
                    if (!dup) break;
                }
                picked[j] = cand;
                rhs[r * topk + j] = cand;
            }
        }
        var sum: f32 = 0.0;
        var raw: [8]f32 = undefined;
        for (0..topk) |j| {
            x = splitmix64(x);
            raw[j] = 0.05 + (@as(f32, @floatFromInt((x >> 40) & 0xFFFF)) / 65536.0) * 0.25;
            sum += raw[j];
        }
        for (0..topk) |j| {
            scores[r * topk + j] = bf16FromF32Rne(raw[j] / sum);
        }
    }
}

test "oq4e moe decode parity: 0-ULP vs stock MLX 0.33.0, red-first, row invariance M=1..16, all modes, 6 mutants, rt_jit==0" {
    const alloc = std.testing.allocator;
    var ctx = try qs.Context.init(alloc);
    defer ctx.deinit();
    if (ctx.dev.vt.kind != .metal) return error.SkipZigTest;

    // Precompile all 9 served AOT bundles; subsequent served dispatches must have rt_jit == 0.
    for (moe_dec.allServedBundles()) |b| {
        _ = try ctx.pipelines.getOrCompileBundle(ctx.dev, b);
    }

    const psos = try StockQmvPsos.init(&ctx);

    // 1. Real oQ4e geometry: E=256, H=2048, NI=512, NS=512, TOPK=8
    {
        var w_arena = try ctx.createArena(640 * 1024 * 1024);
        defer w_arena.deinit();
        var s_arena = try ctx.createArena(64 * 1024 * 1024);
        defer s_arena.deinit();
        var ref_arena = try ctx.createArena(16 * 1024 * 1024);
        defer ref_arena.deinit();

        const fix = try MoeFixture.alloc(&w_arena, 256, 2048, 512, 512, 0x0E4E_2560);
        const max_m: u32 = 16;
        const stride = moe_dec.scratchStride(8, 512, 512, true);

        const x_all = try s_arena.allocTensor(&.{ max_m, 2048 }, .bfloat16);
        const rhs_all = try s_arena.allocTensor(&.{max_m * 8}, .uint32);
        const sc_all = try s_arena.allocTensor(&.{max_m * 8}, .bfloat16);
        const h_got = try s_arena.allocTensor(&.{ max_m, @intCast(stride) }, .bfloat16);
        const y_got = try s_arena.allocTensor(&.{ max_m, 2048 }, .bfloat16);
        const sh_ext_t = try s_arena.allocTensor(&.{ max_m, 2048 }, .bfloat16);
        const sg_ext_t = try s_arena.allocTensor(&.{max_m}, .bfloat16);
        const h_ext_got = try s_arena.allocTensor(&.{ max_m, 8 * 512 }, .bfloat16);

        fillRandomBf16(x_all.hostSlice(u16).?, 0xA110_0001, 0.8);
        fillRouting(rhs_all.hostSlice(u32).?, sc_all.hostSlice(u16).?, max_m, 256, 8, 0xA110_0002);

        const h_ref = try alloc.alloc(u16, max_m * stride);
        defer alloc.free(h_ref);
        const sh_dn_ref = try alloc.alloc(u16, max_m * 2048);
        defer alloc.free(sh_dn_ref);
        const sg_ref = try alloc.alloc(u16, max_m);
        defer alloc.free(sg_ref);
        const y_ref = try alloc.alloc(u16, max_m * 2048);
        defer alloc.free(y_ref);

        try runStockMlxReference(&ctx, &ref_arena, psos, fix, x_all, rhs_all, sc_all, max_m, .q8_g64, h_ref, sh_dn_ref, sg_ref, y_ref);
        @memcpy(sh_ext_t.hostSlice(u16).?, sh_dn_ref);
        @memcpy(sg_ext_t.hostSlice(u16).?, sg_ref);

        // 1a. Red-first proof (on NAX devices): old NAX BF16 MoE grouped GEMM + DET_I32 does NOT match stock MLX bits!
        if (ctx.dev.info.supportsNax()) {
            try ref_arena.reset();
            const offs = try ref_arena.allocTensor(&.{257}, .uint32);
            const toks = try ref_arena.allocTensor(&.{8}, .uint32);
            const id_toks = try ref_arena.allocTensor(&.{8}, .uint32);
            const rws = try ref_arena.allocTensor(&.{8}, .float32);
            const y1_old = try ref_arena.allocTensor(&.{ 8, 1024 }, .bfloat16);
            const mid_old = try ref_arena.allocTensor(&.{ 8, 512 }, .bfloat16);
            const y2_acc = try ref_arena.allocTensor(&.{ 1, 2048 }, .int32);
            const y2_hi = try ref_arena.allocTensor(&.{ 1, 2048 }, .int32);
            const y2_ovf = try ref_arena.allocTensor(&.{1}, .uint32);
            const y2_rovf = try ref_arena.allocTensor(&.{1}, .uint32);
            const y2_bf16 = try ref_arena.allocTensor(&.{ 1, 2048 }, .bfloat16);
            const sigtab_t = try ref_arena.allocTensor(&.{sigtab.SIGTAB_LEN}, .bfloat16);
            sigtab.buildSigtabHostBf16(@ptrCast(sigtab_t.hostSlice(u16).?.ptr));

            // Build CSR for row 0
            var counts: [256]u32 = @splat(0);
            const r0 = rhs_all.hostSlice(u32).?[0..8];
            const s0 = sc_all.hostSlice(u16).?[0..8];
            for (r0) |e| counts[e] += 1;
            var acc_c: u32 = 0;
            for (0..256) |e| {
                offs.hostSlice(u32).?[e] = acc_c;
                acc_c += counts[e];
            }
            offs.hostSlice(u32).?[256] = acc_c;
            const cur = offs.hostSlice(u32).?[0..256];
            var cur_copy: [256]u32 = undefined;
            @memcpy(&cur_copy, cur);
            for (0..8) |j| {
                const pos = cur_copy[r0[j]];
                cur_copy[r0[j]] = pos + 1;
                toks.hostSlice(u32).?[pos] = 0;
                id_toks.hostSlice(u32).?[pos] = pos;
                rws.hostSlice(f32).?[pos] = f32FromBf16(s0[j]);
            }
            @memset(y2_acc.hostSlice(i32).?, 0);
            @memset(y2_hi.hostSlice(i32).?, 0);
            y2_ovf.hostSlice(u32).?[0] = 0;
            y2_rovf.hostSlice(u32).?[0] = 0;

            const x1 = try sliceRow(x_all, 0, 2048, &.{ 1, 2048 });
            const w1_flat = try sliceRow(fix.w_gu_q, 0, 0, &.{ 256 * 1024, 256 });
            const s1_flat = try sliceRow(fix.w_gu_s, 0, 0, &.{ 256 * 1024, 32 });
            const b1_flat = try sliceRow(fix.w_gu_b, 0, 0, &.{ 256 * 1024, 32 });
            const w2_flat = try sliceRow(fix.w_dn_q, 0, 0, &.{ 256 * 2048, 64 });
            const s2_flat = try sliceRow(fix.w_dn_s, 0, 0, &.{ 256 * 2048, 8 });
            const b2_flat = try sliceRow(fix.w_dn_b, 0, 0, &.{ 256 * 2048, 8 });

            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            _ = try bf16.moe_dispatch.encodeMoe(ctx.dev, &ctx.pipelines, &enc, .{ .expert_offsets = offs, .token_indices = toks }, x1, .{ .mlx_q4_g64 = .{ .qweight = w1_flat, .scales = s1_flat, .biases = b1_flat } }, .grouped_bf16, y1_old, 1);
            enc.memoryBarrierBuffers();
            _ = try sigtab.encodeSwigluJoined(ctx.dev, &ctx.pipelines, &enc, .{ .both = y1_old, .sigtab = sigtab_t, .y_out = mid_old });
            enc.memoryBarrierBuffers();
            _ = try bf16.moe_dispatch.encodeMoe(ctx.dev, &ctx.pipelines, &enc, .{ .expert_offsets = offs, .token_indices = id_toks }, mid_old, .{ .mlx_q4_g64 = .{ .qweight = w2_flat, .scales = s2_flat, .biases = b2_flat } }, .{ .det_i32_scatter = .{
                .scatter_indices = toks,
                .route_weights = rws,
                .y_hi = y2_hi,
                .y_ovf = y2_ovf,
                .y_row_ovf = y2_rovf,
            } }, y2_acc, 1);
            enc.memoryBarrierBuffers();
            _ = try int8.moe_det_i32.encodeDetI32FinalizePlain(ctx.dev, &ctx.pipelines, &enc, .{
                .y_acc = y2_acc,
                .y_hi = y2_hi,
                .y_ovf = y2_ovf,
                .y_row_ovf = y2_rovf,
                .y_out = y2_bf16,
            });
            enc.end();
            _ = try cb.commitAndWait();

            const sg_w0 = sigtab.bf16SigmoidBits(sg_ref[0]);
            var old_mis: usize = 0;
            for (0..2048) |col| {
                const combined = bf16Add(y2_bf16.hostSlice(u16).?[col], bf16Mul(sg_w0, sh_dn_ref[col]));
                if (combined != y_ref[col]) old_mis += 1;
            }
            std.debug.print("[RED-FIRST] old NAX BF16 MoE vs stock MLX 0.33.0 (M=1): {d}/2048 mismatches\n", .{old_mis});
            try std.testing.expect(old_mis > 0);
        }

        // 1b. Folded Q8-G128 shared + Q8-G64 gate across M = 1, 2, 3, 4, 8, 12, 16 (0-ULP + row invariance!)
        const rt_before_1b = ctx.dev.runtimeCompileCount();
        var row0_m1_bits: [2048]u16 = undefined;
        for ([_]u32{ 1, 2, 3, 4, 8, 12, 16 }) |m| {
            const x_m = try sliceRow(x_all, 0, 0, &.{ @intCast(m), 2048 });
            const rhs_m = try sliceRow(rhs_all, 0, 0, &.{@intCast(m * 8)});
            const sc_m = try sliceRow(sc_all, 0, 0, &.{@intCast(m * 8)});
            const h_m = try sliceRow(h_got, 0, 0, &.{ @intCast(m), @intCast(stride) });
            const y_m = try sliceRow(y_got, 0, 0, &.{ @intCast(m), 2048 });
            @memset(h_m.hostSlice(u16).?, 0xDEAD);
            @memset(y_m.hostSlice(u16).?, 0xBEEF);

            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            _ = try moe_dec.encodeGateUp(ctx.dev, &ctx.pipelines, &enc, .{
                .x_in = x_m,
                .rhs = rhs_m,
                .routed_gu = .{ .w_q = fix.w_gu_q, .scales = fix.w_gu_s, .biases = fix.w_gu_b },
                .shared = .{ .folded_q8g128_gate_q8g64 = .{
                    .shared_gate = .{ .w_q = fix.sg_q, .scales = fix.sg_s, .biases = fix.sg_b },
                    .shared_up = .{ .w_q = fix.su_q, .scales = fix.su_s, .biases = fix.su_b },
                    .shared_expert_gate = .{ .w_q = fix.g_q, .scales = fix.g_s, .biases = fix.g_b },
                } },
                .y_out = h_m,
                .num_experts = 256,
                .ni_dim = 512,
                .ns_dim = 512,
                .topk = 8,
            });
            enc.memoryBarrierBuffers();
            const dn_res = try moe_dec.encodeDownCombine(ctx.dev, &ctx.pipelines, &enc, .{
                .x_in = h_m,
                .rhs = rhs_m,
                .scores = sc_m,
                .routed_dn = .{ .w_q = fix.w_dn_q, .scales = fix.w_dn_s, .biases = fix.w_dn_b },
                .shared = .{ .folded_q8g128 = .{ .w_q = fix.sd_q, .scales = fix.sd_s, .biases = fix.sd_b } },
                .y_out = y_m,
                .num_experts = 256,
                .ni_dim = 512,
                .ns_dim = 512,
                .topk = 8,
            });
            enc.end();
            _ = try cb.commitAndWait();

            try std.testing.expectEqual(@as(u32, 2), dn_res.rps);
            const h_bad = countDiffU16(h_ref[0 .. m * stride], h_m.hostSlice(u16).?, "folded_q8g64_stage1");
            const y_bad = countDiffU16(y_ref[0 .. m * 2048], y_m.hostSlice(u16).?, "folded_q8g64_stage2");
            std.debug.print("[0-ULP] folded_q8g64 M={d} (RPS={d}): stage1_bad={d} stage2_bad={d}\n", .{ m, dn_res.rps, h_bad, y_bad });
            try std.testing.expectEqual(@as(usize, 0), h_bad);
            try std.testing.expectEqual(@as(usize, 0), y_bad);

            if (m == 1) {
                @memcpy(&row0_m1_bits, y_m.hostSlice(u16).?[0..2048]);
            } else {
                const inv_bad = countDiffU16(&row0_m1_bits, y_m.hostSlice(u16).?[0..2048], "row_invariance");
                try std.testing.expectEqual(@as(usize, 0), inv_bad);
            }
        }
        try std.testing.expectEqual(rt_before_1b, ctx.dev.runtimeCompileCount());

        // 1b-dedup. Heavy colliding-expert M=2..8 (and M=9) 0-ULP parity vs M=1 per-row dispatch!
        // Exercises rotated all-row collisions (every expert collides Mx across different slots),
        // mixed hot/unique experts, intra-row duplicates, and out-of-range expert IDs (>= E).
        {
            const rhs_col = try s_arena.allocTensor(&.{9 * 8}, .uint32);
            const sc_col = try s_arena.allocTensor(&.{9 * 8}, .bfloat16);
            @memcpy(sc_col.hostSlice(u16).?, sc_all.hostSlice(u16).?[0 .. 9 * 8]);

            // Build colliding routing across 9 rows:
            // - Rows 0..7 share a hot core of 4 experts (rotated across slots so slot indices differ!)
            //   plus 2 pairwise-colliding experts and 2 unique/mixed experts; row 6 has an intra-row
            //   duplicate; row 7 includes an out-of-range expert id (256 >= E) to match M=1 behavior.
            const hot = [_]u32{ 255, 17, 240, 3 };
            for (0..9) |r| {
                const dst = rhs_col.hostSlice(u32).?[r * 8 ..][0..8];
                for (0..4) |j| {
                    dst[(j + r) & 7] = hot[j];
                }
                dst[(4 + r) & 7] = 100 + @as(u32, @intCast(r & 1));
                dst[(5 + r) & 7] = 120 + @as(u32, @intCast(r / 3));
                dst[(6 + r) & 7] = 150 + @as(u32, @intCast(r));
                dst[(7 + r) & 7] = if (r == 6) hot[0] else if (r == 7) 256 else (200 + @as(u32, @intCast(r)));
            }

            // Compute exact M=1 per-row oracle using the untouched M=1 kernels on the exact same buffers!
            const h_m1_oracle = try alloc.alloc(u16, 9 * stride);
            defer alloc.free(h_m1_oracle);
            const y_m1_oracle = try alloc.alloc(u16, 9 * 2048);
            defer alloc.free(y_m1_oracle);
            const h_bf16_m1_oracle = try alloc.alloc(u16, 8 * stride);
            defer alloc.free(h_bf16_m1_oracle);
            const y_bf16_m1_oracle = try alloc.alloc(u16, 8 * 2048);
            defer alloc.free(y_bf16_m1_oracle);

            const rt_before_dedup = ctx.dev.runtimeCompileCount();
            for (0..9) |r| {
                const xr = try sliceRow(x_all, r, 2048, &.{ 1, 2048 });
                const rr = try sliceRow(rhs_col, r, 8, &.{8});
                const sr = try sliceRow(sc_col, r, 8, &.{8});
                const hr = try sliceRow(h_got, 0, 0, &.{ 1, @intCast(stride) });
                const yr = try sliceRow(y_got, 0, 0, &.{ 1, 2048 });
                @memset(hr.hostSlice(u16).?, 0xDEAD);
                @memset(yr.hostSlice(u16).?, 0xBEEF);

                var cb = try ctx.beginCommandBuffer(true);
                var enc = try cb.beginCompute();
                _ = try moe_dec.encodeGateUp(ctx.dev, &ctx.pipelines, &enc, .{
                    .x_in = xr,
                    .rhs = rr,
                    .routed_gu = .{ .w_q = fix.w_gu_q, .scales = fix.w_gu_s, .biases = fix.w_gu_b },
                    .shared = .{ .folded_q8g128_gate_q8g64 = .{
                        .shared_gate = .{ .w_q = fix.sg_q, .scales = fix.sg_s, .biases = fix.sg_b },
                        .shared_up = .{ .w_q = fix.su_q, .scales = fix.su_s, .biases = fix.su_b },
                        .shared_expert_gate = .{ .w_q = fix.g_q, .scales = fix.g_s, .biases = fix.g_b },
                    } },
                    .y_out = hr,
                    .num_experts = 256,
                    .ni_dim = 512,
                    .ns_dim = 512,
                    .topk = 8,
                });
                enc.memoryBarrierBuffers();
                _ = try moe_dec.encodeDownCombine(ctx.dev, &ctx.pipelines, &enc, .{
                    .x_in = hr,
                    .rhs = rr,
                    .scores = sr,
                    .routed_dn = .{ .w_q = fix.w_dn_q, .scales = fix.w_dn_s, .biases = fix.w_dn_b },
                    .shared = .{ .folded_q8g128 = .{ .w_q = fix.sd_q, .scales = fix.sd_s, .biases = fix.sd_b } },
                    .y_out = yr,
                    .num_experts = 256,
                    .ni_dim = 512,
                    .ns_dim = 512,
                    .topk = 8,
                });
                enc.end();
                _ = try cb.commitAndWait();
                @memcpy(h_m1_oracle[r * stride ..][0..stride], hr.hostSlice(u16).?);
                @memcpy(y_m1_oracle[r * 2048 ..][0..2048], yr.hostSlice(u16).?);

                if (r < 8) {
                    @memset(hr.hostSlice(u16).?, 0xDEAD);
                    @memset(yr.hostSlice(u16).?, 0xBEEF);
                    var cb2 = try ctx.beginCommandBuffer(true);
                    var enc2 = try cb2.beginCompute();
                    _ = try moe_dec.encodeGateUp(ctx.dev, &ctx.pipelines, &enc2, .{
                        .x_in = xr,
                        .rhs = rr,
                        .routed_gu = .{ .w_q = fix.w_gu_q, .scales = fix.w_gu_s, .biases = fix.w_gu_b },
                        .shared = .{ .folded_q8g128_gate_bf16 = .{
                            .shared_gate = .{ .w_q = fix.sg_q, .scales = fix.sg_s, .biases = fix.sg_b },
                            .shared_up = .{ .w_q = fix.su_q, .scales = fix.su_s, .biases = fix.su_b },
                            .shared_expert_gate_bf16 = fix.g_bf16,
                        } },
                        .y_out = hr,
                        .num_experts = 256,
                        .ni_dim = 512,
                        .ns_dim = 512,
                        .topk = 8,
                    });
                    enc2.memoryBarrierBuffers();
                    _ = try moe_dec.encodeDownCombine(ctx.dev, &ctx.pipelines, &enc2, .{
                        .x_in = hr,
                        .rhs = rr,
                        .scores = sr,
                        .routed_dn = .{ .w_q = fix.w_dn_q, .scales = fix.w_dn_s, .biases = fix.w_dn_b },
                        .shared = .{ .folded_q8g128 = .{ .w_q = fix.sd_q, .scales = fix.sd_s, .biases = fix.sd_b } },
                        .y_out = yr,
                        .num_experts = 256,
                        .ni_dim = 512,
                        .ns_dim = 512,
                        .topk = 8,
                    });
                    enc2.end();
                    _ = try cb2.commitAndWait();
                    @memcpy(h_bf16_m1_oracle[r * stride ..][0..stride], hr.hostSlice(u16).?);
                    @memcpy(y_bf16_m1_oracle[r * 2048 ..][0..2048], yr.hostSlice(u16).?);
                }
            }

            // Verify every M in 2..9 matches M=1 bit-for-bit (0-ULP) with heavy collisions!
            for ([_]u32{ 2, 3, 4, 5, 6, 7, 8, 9 }) |m| {
                const x_m = try sliceRow(x_all, 0, 0, &.{ @intCast(m), 2048 });
                const rhs_m = try sliceRow(rhs_col, 0, 0, &.{@intCast(m * 8)});
                const sc_m = try sliceRow(sc_col, 0, 0, &.{@intCast(m * 8)});
                const h_m = try sliceRow(h_got, 0, 0, &.{ @intCast(m), @intCast(stride) });
                const y_m = try sliceRow(y_got, 0, 0, &.{ @intCast(m), 2048 });
                @memset(h_m.hostSlice(u16).?, 0xDEAD);
                @memset(y_m.hostSlice(u16).?, 0xBEEF);

                var cb = try ctx.beginCommandBuffer(true);
                var enc = try cb.beginCompute();
                _ = try moe_dec.encodeGateUp(ctx.dev, &ctx.pipelines, &enc, .{
                    .x_in = x_m,
                    .rhs = rhs_m,
                    .routed_gu = .{ .w_q = fix.w_gu_q, .scales = fix.w_gu_s, .biases = fix.w_gu_b },
                    .shared = .{ .folded_q8g128_gate_q8g64 = .{
                        .shared_gate = .{ .w_q = fix.sg_q, .scales = fix.sg_s, .biases = fix.sg_b },
                        .shared_up = .{ .w_q = fix.su_q, .scales = fix.su_s, .biases = fix.su_b },
                        .shared_expert_gate = .{ .w_q = fix.g_q, .scales = fix.g_s, .biases = fix.g_b },
                    } },
                    .y_out = h_m,
                    .num_experts = 256,
                    .ni_dim = 512,
                    .ns_dim = 512,
                    .topk = 8,
                });
                enc.memoryBarrierBuffers();
                _ = try moe_dec.encodeDownCombine(ctx.dev, &ctx.pipelines, &enc, .{
                    .x_in = h_m,
                    .rhs = rhs_m,
                    .scores = sc_m,
                    .routed_dn = .{ .w_q = fix.w_dn_q, .scales = fix.w_dn_s, .biases = fix.w_dn_b },
                    .shared = .{ .folded_q8g128 = .{ .w_q = fix.sd_q, .scales = fix.sd_s, .biases = fix.sd_b } },
                    .y_out = y_m,
                    .num_experts = 256,
                    .ni_dim = 512,
                    .ns_dim = 512,
                    .topk = 8,
                });
                enc.end();
                _ = try cb.commitAndWait();

                // Note: for out-of-range expert (row 7 slot (7+7)&7 = 6), Stage-1 does not write that
                // slot in either M=1 or dedup (both leave 0xDEAD untouched); compare full output y_m
                // and every valid Stage-1 slot!
                const h_bad = countDiffU16(h_m1_oracle[0 .. m * stride], h_m.hostSlice(u16).?, "dedup_colliding_stage1");
                const y_bad = countDiffU16(y_m1_oracle[0 .. m * 2048], y_m.hostSlice(u16).?, "dedup_colliding_stage2");
                std.debug.print("[0-ULP DEDUP-COLLIDING] M={d} vs M=1: stage1_bad={d} stage2_bad={d}\n", .{ m, h_bad, y_bad });
                try std.testing.expectEqual(@as(usize, 0), h_bad);
                try std.testing.expectEqual(@as(usize, 0), y_bad);
            }

            // BF16 split-8 gate dedup at M=2, 5, 8 (exercises both 1-SG and 2-SG gate dedup!)
            for ([_]u32{ 2, 5, 8 }) |m| {
                const x_m = try sliceRow(x_all, 0, 0, &.{ @intCast(m), 2048 });
                const rhs_m = try sliceRow(rhs_col, 0, 0, &.{@intCast(m * 8)});
                const sc_m = try sliceRow(sc_col, 0, 0, &.{@intCast(m * 8)});
                const h_m = try sliceRow(h_got, 0, 0, &.{ @intCast(m), @intCast(stride) });
                const y_m = try sliceRow(y_got, 0, 0, &.{ @intCast(m), 2048 });
                @memset(h_m.hostSlice(u16).?, 0xDEAD);
                @memset(y_m.hostSlice(u16).?, 0xBEEF);

                var cb = try ctx.beginCommandBuffer(true);
                var enc = try cb.beginCompute();
                _ = try moe_dec.encodeGateUp(ctx.dev, &ctx.pipelines, &enc, .{
                    .x_in = x_m,
                    .rhs = rhs_m,
                    .routed_gu = .{ .w_q = fix.w_gu_q, .scales = fix.w_gu_s, .biases = fix.w_gu_b },
                    .shared = .{ .folded_q8g128_gate_bf16 = .{
                        .shared_gate = .{ .w_q = fix.sg_q, .scales = fix.sg_s, .biases = fix.sg_b },
                        .shared_up = .{ .w_q = fix.su_q, .scales = fix.su_s, .biases = fix.su_b },
                        .shared_expert_gate_bf16 = fix.g_bf16,
                    } },
                    .y_out = h_m,
                    .num_experts = 256,
                    .ni_dim = 512,
                    .ns_dim = 512,
                    .topk = 8,
                });
                enc.memoryBarrierBuffers();
                _ = try moe_dec.encodeDownCombine(ctx.dev, &ctx.pipelines, &enc, .{
                    .x_in = h_m,
                    .rhs = rhs_m,
                    .scores = sc_m,
                    .routed_dn = .{ .w_q = fix.w_dn_q, .scales = fix.w_dn_s, .biases = fix.w_dn_b },
                    .shared = .{ .folded_q8g128 = .{ .w_q = fix.sd_q, .scales = fix.sd_s, .biases = fix.sd_b } },
                    .y_out = y_m,
                    .num_experts = 256,
                    .ni_dim = 512,
                    .ns_dim = 512,
                    .topk = 8,
                });
                enc.end();
                _ = try cb.commitAndWait();

                const h_bad = countDiffU16(h_bf16_m1_oracle[0 .. m * stride], h_m.hostSlice(u16).?, "dedup_bf16gate_stage1");
                const y_bad = countDiffU16(y_bf16_m1_oracle[0 .. m * 2048], y_m.hostSlice(u16).?, "dedup_bf16gate_stage2");
                std.debug.print("[0-ULP DEDUP-BF16GATE] M={d} vs M=1: stage1_bad={d} stage2_bad={d}\n", .{ m, h_bad, y_bad });
                try std.testing.expectEqual(@as(usize, 0), h_bad);
                try std.testing.expectEqual(@as(usize, 0), y_bad);
            }
            try std.testing.expectEqual(rt_before_dedup, ctx.dev.runtimeCompileCount());

            // 4 Live Compiled GPU Dedup Mutants at M=4 with colliding experts (every mutant MUST be caught!)
            {
                const m_mut: u32 = 4;
                const x_m = try sliceRow(x_all, 0, 0, &.{ @intCast(m_mut), 2048 });
                const rhs_m = try sliceRow(rhs_col, 0, 0, &.{@intCast(m_mut * 8)});
                const sc_m = try sliceRow(sc_col, 0, 0, &.{@intCast(m_mut * 8)});
                const h_m = try sliceRow(h_got, 0, 0, &.{ @intCast(m_mut), @intCast(stride) });
                const y_m = try sliceRow(y_got, 0, 0, &.{ @intCast(m_mut), 2048 });

                const gu_dedup_spec: moe_dec.GateUpSpec = .{
                    .x_in = x_m,
                    .rhs = rhs_m,
                    .routed_gu = .{ .w_q = fix.w_gu_q, .scales = fix.w_gu_s, .biases = fix.w_gu_b },
                    .shared = .{ .folded_q8g128_gate_q8g64 = .{
                        .shared_gate = .{ .w_q = fix.sg_q, .scales = fix.sg_s, .biases = fix.sg_b },
                        .shared_up = .{ .w_q = fix.su_q, .scales = fix.su_s, .biases = fix.su_b },
                        .shared_expert_gate = .{ .w_q = fix.g_q, .scales = fix.g_s, .biases = fix.g_b },
                    } },
                    .y_out = h_m,
                    .num_experts = 256,
                    .ni_dim = 512,
                    .ns_dim = 512,
                    .topk = 8,
                };
                const dn_dedup_spec: moe_dec.DownCombineSpec = .{
                    .x_in = h_m,
                    .rhs = rhs_m,
                    .scores = sc_m,
                    .routed_dn = .{ .w_q = fix.w_dn_q, .scales = fix.w_dn_s, .biases = fix.w_dn_b },
                    .shared = .{ .folded_q8g128 = .{ .w_q = fix.sd_q, .scales = fix.sd_s, .biases = fix.sd_b } },
                    .y_out = y_m,
                    .num_experts = 256,
                    .ni_dim = 512,
                    .ns_dim = 512,
                    .topk = 8,
                };

                const gu_dedup_mutants = [_]struct { name: []const u8, needle: []const u8, repl: []const u8 }{
                    .{
                        .name = "M7_dedup_gu_shared_row1",
                        .needle = "if (row_mask & 0x02u) store_swiglu<RPS>(res.m1, y_win + 1u * y_stride, 0u);",
                        .repl = "if (row_mask & 0x02u) store_swiglu<RPS>(res.m0, y_win + 1u * y_stride, 0u);",
                    },
                    .{
                        .name = "M8_dedup_gu_routed_collision_mask",
                        .needle = "if ((mm_lo & 0x0000FF00u) != 0u) row_mask |= 0x02u;",
                        .repl = "if ((mm_lo & 0x0000FF00u) != 0u) row_mask |= 0x00u;",
                    },
                };
                for (gu_dedup_mutants) |mut| {
                    @memset(h_m.hostSlice(u16).?, 0xDEAD);
                    const m_src = try patchMslExact(alloc, moe_dec.bundle_gu_dedup_q8g128_g_q8g64.msl_source.?, mut.needle, mut.repl, 1);
                    defer alloc.free(m_src);
                    const m_pso = try ctx.pipelines.getOrCompile(ctx.dev, m_src, moe_dec.bundle_gu_dedup_q8g128_g_q8g64.fn_name_z, .mlx_safe);
                    var cb = try ctx.beginCommandBuffer(true);
                    var enc = try cb.beginCompute();
                    _ = try moe_dec.encodeGateUpWithPso(&enc, m_pso, gu_dedup_spec);
                    enc.end();
                    _ = try cb.commitAndWait();
                    var mis: usize = 0;
                    for (h_m1_oracle[0 .. m_mut * stride], h_m.hostSlice(u16).?) |a, b| {
                        if (a != b) mis += 1;
                    }
                    std.debug.print("[MUTANT {s}] caught: {d}/{d} diffs\n", .{ mut.name, mis, m_mut * stride });
                    try std.testing.expect(mis > 0);
                }

                const dn_dedup_mutants = [_]struct { name: []const u8, needle: []const u8, repl: []const u8 }{
                    .{
                        .name = "M9_dedup_dn_routed_collision_pair1",
                        .needle = "if (cnt > 1u) store_part_slot<RPS>(part, p1 >> 3, NPART, static_cast<int>(p1 & 7u), mres.m1);",
                        .repl = "if (cnt > 1u) store_part_slot<RPS>(part, p1 >> 3, NPART, static_cast<int>(p1 & 7u), mres.m0);",
                    },
                    .{
                        .name = "M10_dedup_dn_shared_row1",
                        .needle = "if (win_m > 1u) store_part_slot<RPS>(part, 1u, NPART, TOPK, sres.m1);",
                        .repl = "if (win_m > 1u) store_part_slot<RPS>(part, 1u, NPART, TOPK, sres.m0);",
                    },
                };
                for (dn_dedup_mutants) |mut| {
                    @memcpy(h_m.hostSlice(u16).?, h_m1_oracle[0 .. m_mut * stride]);
                    @memset(y_m.hostSlice(u16).?, 0xBEEF);
                    const m_src = try patchMslExact(alloc, moe_dec.bundle_dn_dedup_fast_sh_rps2.msl_source.?, mut.needle, mut.repl, 1);
                    defer alloc.free(m_src);
                    const m_pso = try ctx.pipelines.getOrCompile(ctx.dev, m_src, moe_dec.bundle_dn_dedup_fast_sh_rps2.fn_name_z, .mlx_safe);
                    var cb = try ctx.beginCommandBuffer(true);
                    var enc = try cb.beginCompute();
                    _ = try moe_dec.encodeDownCombineWithPso(&enc, m_pso, dn_dedup_spec);
                    enc.end();
                    _ = try cb.commitAndWait();
                    var mis: usize = 0;
                    for (y_m1_oracle[0 .. m_mut * 2048], y_m.hostSlice(u16).?) |a, b| {
                        if (a != b) mis += 1;
                    }
                    std.debug.print("[MUTANT {s}] caught: {d}/{d} diffs\n", .{ mut.name, mis, m_mut * 2048 });
                    try std.testing.expect(mis > 0);
                }
            }
        }

        // 1c. Folded Q8-G128 shared + BF16 split-8 gate (parity test Run 2/3 layout) at M=1 and M=4
        {
            try runStockMlxReference(&ctx, &ref_arena, psos, fix, x_all, rhs_all, sc_all, 4, .bf16_split8, h_ref, sh_dn_ref, sg_ref, y_ref);
            for ([_]u32{ 1, 4 }) |m| {
                const x_m = try sliceRow(x_all, 0, 0, &.{ @intCast(m), 2048 });
                const rhs_m = try sliceRow(rhs_all, 0, 0, &.{@intCast(m * 8)});
                const sc_m = try sliceRow(sc_all, 0, 0, &.{@intCast(m * 8)});
                const h_m = try sliceRow(h_got, 0, 0, &.{ @intCast(m), @intCast(stride) });
                const y_m = try sliceRow(y_got, 0, 0, &.{ @intCast(m), 2048 });
                @memset(h_m.hostSlice(u16).?, 0xDEAD);
                @memset(y_m.hostSlice(u16).?, 0xBEEF);

                var cb = try ctx.beginCommandBuffer(true);
                var enc = try cb.beginCompute();
                _ = try moe_dec.encodeGateUp(ctx.dev, &ctx.pipelines, &enc, .{
                    .x_in = x_m,
                    .rhs = rhs_m,
                    .routed_gu = .{ .w_q = fix.w_gu_q, .scales = fix.w_gu_s, .biases = fix.w_gu_b },
                    .shared = .{ .folded_q8g128_gate_bf16 = .{
                        .shared_gate = .{ .w_q = fix.sg_q, .scales = fix.sg_s, .biases = fix.sg_b },
                        .shared_up = .{ .w_q = fix.su_q, .scales = fix.su_s, .biases = fix.su_b },
                        .shared_expert_gate_bf16 = fix.g_bf16,
                    } },
                    .y_out = h_m,
                    .num_experts = 256,
                    .ni_dim = 512,
                    .ns_dim = 512,
                    .topk = 8,
                });
                enc.memoryBarrierBuffers();
                _ = try moe_dec.encodeDownCombine(ctx.dev, &ctx.pipelines, &enc, .{
                    .x_in = h_m,
                    .rhs = rhs_m,
                    .scores = sc_m,
                    .routed_dn = .{ .w_q = fix.w_dn_q, .scales = fix.w_dn_s, .biases = fix.w_dn_b },
                    .shared = .{ .folded_q8g128 = .{ .w_q = fix.sd_q, .scales = fix.sd_s, .biases = fix.sd_b } },
                    .y_out = y_m,
                    .num_experts = 256,
                    .ni_dim = 512,
                    .ns_dim = 512,
                    .topk = 8,
                });
                enc.end();
                _ = try cb.commitAndWait();

                const h_bad = countDiffU16(h_ref[0 .. m * stride], h_m.hostSlice(u16).?, "folded_bf16gate_stage1");
                const y_bad = countDiffU16(y_ref[0 .. m * 2048], y_m.hostSlice(u16).?, "folded_bf16gate_stage2");
                std.debug.print("[0-ULP] folded_bf16gate M={d}: stage1_bad={d} stage2_bad={d}\n", .{ m, h_bad, y_bad });
                try std.testing.expectEqual(@as(usize, 0), h_bad);
                try std.testing.expectEqual(@as(usize, 0), y_bad);
            }
        }

        // 1d. Unfolded external shared + gate mode at M=1 and M=4
        {
            try runStockMlxReference(&ctx, &ref_arena, psos, fix, x_all, rhs_all, sc_all, 4, .q8_g64, h_ref, sh_dn_ref, sg_ref, y_ref);
            @memcpy(sh_ext_t.hostSlice(u16).?[0 .. 4 * 2048], sh_dn_ref[0 .. 4 * 2048]);
            @memcpy(sg_ext_t.hostSlice(u16).?[0..4], sg_ref[0..4]);
            for ([_]u32{ 1, 4 }) |m| {
                const x_m = try sliceRow(x_all, 0, 0, &.{ @intCast(m), 2048 });
                const rhs_m = try sliceRow(rhs_all, 0, 0, &.{@intCast(m * 8)});
                const sc_m = try sliceRow(sc_all, 0, 0, &.{@intCast(m * 8)});
                const h_m = try sliceRow(h_ext_got, 0, 0, &.{ @intCast(m), 8 * 512 });
                const sh_m = try sliceRow(sh_ext_t, 0, 0, &.{ @intCast(m), 2048 });
                const sg_m = try sliceRow(sg_ext_t, 0, 0, &.{@intCast(m)});
                const y_m = try sliceRow(y_got, 0, 0, &.{ @intCast(m), 2048 });
                @memset(y_m.hostSlice(u16).?, 0xBEEF);

                var cb = try ctx.beginCommandBuffer(true);
                var enc = try cb.beginCompute();
                _ = try moe_dec.encodeGateUp(ctx.dev, &ctx.pipelines, &enc, .{
                    .x_in = x_m,
                    .rhs = rhs_m,
                    .routed_gu = .{ .w_q = fix.w_gu_q, .scales = fix.w_gu_s, .biases = fix.w_gu_b },
                    .shared = .external,
                    .y_out = h_m,
                    .num_experts = 256,
                    .ni_dim = 512,
                    .ns_dim = 0,
                    .topk = 8,
                });
                enc.memoryBarrierBuffers();
                _ = try moe_dec.encodeDownCombine(ctx.dev, &ctx.pipelines, &enc, .{
                    .x_in = h_m,
                    .rhs = rhs_m,
                    .scores = sc_m,
                    .routed_dn = .{ .w_q = fix.w_dn_q, .scales = fix.w_dn_s, .biases = fix.w_dn_b },
                    .shared = .{ .external = .{ .sh_in = sh_m, .sg_logit = sg_m } },
                    .y_out = y_m,
                    .num_experts = 256,
                    .ni_dim = 512,
                    .ns_dim = 0,
                    .topk = 8,
                });
                enc.end();
                _ = try cb.commitAndWait();

                const y_bad = countDiffU16(y_ref[0 .. m * 2048], y_m.hostSlice(u16).?, "external_shared");
                std.debug.print("[0-ULP] external_shared M={d}: stage2_bad={d}\n", .{ m, y_bad });
                try std.testing.expectEqual(@as(usize, 0), y_bad);
            }
        }

        // 1e. 10x repeatability check + rt_jit == 0 at M=1
        const rt_before_1e = ctx.dev.runtimeCompileCount();
        for (0..10) |_| {
            const x1 = try sliceRow(x_all, 0, 0, &.{ 1, 2048 });
            const rhs1 = try sliceRow(rhs_all, 0, 0, &.{8});
            const sc1 = try sliceRow(sc_all, 0, 0, &.{8});
            const h1 = try sliceRow(h_got, 0, 0, &.{ 1, @intCast(stride) });
            const y1 = try sliceRow(y_got, 0, 0, &.{ 1, 2048 });
            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            _ = try moe_dec.encodeGateUp(ctx.dev, &ctx.pipelines, &enc, .{
                .x_in = x1,
                .rhs = rhs1,
                .routed_gu = .{ .w_q = fix.w_gu_q, .scales = fix.w_gu_s, .biases = fix.w_gu_b },
                .shared = .{ .folded_q8g128_gate_q8g64 = .{
                    .shared_gate = .{ .w_q = fix.sg_q, .scales = fix.sg_s, .biases = fix.sg_b },
                    .shared_up = .{ .w_q = fix.su_q, .scales = fix.su_s, .biases = fix.su_b },
                    .shared_expert_gate = .{ .w_q = fix.g_q, .scales = fix.g_s, .biases = fix.g_b },
                } },
                .y_out = h1,
                .num_experts = 256,
                .ni_dim = 512,
                .ns_dim = 512,
                .topk = 8,
            });
            enc.memoryBarrierBuffers();
            _ = try moe_dec.encodeDownCombine(ctx.dev, &ctx.pipelines, &enc, .{
                .x_in = h1,
                .rhs = rhs1,
                .scores = sc1,
                .routed_dn = .{ .w_q = fix.w_dn_q, .scales = fix.w_dn_s, .biases = fix.w_dn_b },
                .shared = .{ .folded_q8g128 = .{ .w_q = fix.sd_q, .scales = fix.sd_s, .biases = fix.sd_b } },
                .y_out = y1,
                .num_experts = 256,
                .ni_dim = 512,
                .ns_dim = 512,
                .topk = 8,
            });
            enc.end();
            _ = try cb.commitAndWait();
            try std.testing.expectEqual(@as(usize, 0), countDiffU16(&row0_m1_bits, y1.hostSlice(u16).?, "repeat10"));
        }

        // Verify zero runtime JIT during served runs!
        try std.testing.expectEqual(rt_before_1e, ctx.dev.runtimeCompileCount());

        // 1f. 6 Compiled GPU Mutants (every mutant MUST produce mismatches > 0!)
        {
            const x1 = try sliceRow(x_all, 0, 0, &.{ 1, 2048 });
            const rhs1 = try sliceRow(rhs_all, 0, 0, &.{8});
            const sc1 = try sliceRow(sc_all, 0, 0, &.{8});
            const h1 = try sliceRow(h_got, 0, 0, &.{ 1, @intCast(stride) });
            const y1 = try sliceRow(y_got, 0, 0, &.{ 1, 2048 });

            const gu_spec: moe_dec.GateUpSpec = .{
                .x_in = x1,
                .rhs = rhs1,
                .routed_gu = .{ .w_q = fix.w_gu_q, .scales = fix.w_gu_s, .biases = fix.w_gu_b },
                .shared = .{ .folded_q8g128_gate_q8g64 = .{
                    .shared_gate = .{ .w_q = fix.sg_q, .scales = fix.sg_s, .biases = fix.sg_b },
                    .shared_up = .{ .w_q = fix.su_q, .scales = fix.su_s, .biases = fix.su_b },
                    .shared_expert_gate = .{ .w_q = fix.g_q, .scales = fix.g_s, .biases = fix.g_b },
                } },
                .y_out = h1,
                .num_experts = 256,
                .ni_dim = 512,
                .ns_dim = 512,
                .topk = 8,
            };
            const dn_spec: moe_dec.DownCombineSpec = .{
                .x_in = h1,
                .rhs = rhs1,
                .scores = sc1,
                .routed_dn = .{ .w_q = fix.w_dn_q, .scales = fix.w_dn_s, .biases = fix.w_dn_b },
                .shared = .{ .folded_q8g128 = .{ .w_q = fix.sd_q, .scales = fix.sd_s, .biases = fix.sd_b } },
                .y_out = y1,
                .num_experts = 256,
                .ni_dim = 512,
                .ns_dim = 512,
                .topk = 8,
            };

            const gu_mutants = [_]struct { name: []const u8, needle: []const u8, repl: []const u8, matches: usize }{
                .{ .name = "M1_q4_mask", .needle = "(w0 & 0x0f00u)", .repl = "(w0 & 0x0700u)", .matches = 2 },
                .{ .name = "M2_swiglu_no_bf16_round", .needle = "const bfloat t = bfloat(float(g) * float(sigmoid_bf16(g)));\n        return bfloat(float(t) * float(u));", .repl = "return bfloat((gate_f32 / (1.0f + metal::exp(-gate_f32))) * up_f32);", .matches = 1 },
                .{ .name = "M3_gate_scalar_perturb", .needle = "yp[0] = static_cast<bfloat>(val);", .repl = "yp[0] = static_cast<bfloat>(val + 0.25f);", .matches = 1 },
            };
            for (gu_mutants) |mut| {
                const m_src = try patchMslExact(alloc, moe_dec.bundle_gu_q8g128_g_q8g64.msl_source.?, mut.needle, mut.repl, mut.matches);
                defer alloc.free(m_src);
                const m_pso = try ctx.pipelines.getOrCompile(ctx.dev, m_src, moe_dec.bundle_gu_q8g128_g_q8g64.fn_name_z, .mlx_safe);
                var cb = try ctx.beginCommandBuffer(true);
                var enc = try cb.beginCompute();
                _ = try moe_dec.encodeGateUpWithPso(&enc, m_pso, gu_spec);
                enc.end();
                _ = try cb.commitAndWait();
                var mis: usize = 0;
                for (h_ref[0..stride], h1.hostSlice(u16).?) |a, b| {
                    if (a != b) mis += 1;
                }
                std.debug.print("[MUTANT {s}] caught: {d}/{d} diffs\n", .{ mut.name, mis, stride });
                try std.testing.expect(mis > 0);
            }

            // Prepare clean h1 for Launch 2 mutants
            @memcpy(h1.hostSlice(u16).?, h_ref[0..stride]);
            // For M6 (naive FP32 sigmoid), put known 1-ULP difference BF16 pattern 0x3C01 at gate slot!
            const dn_mutants = [_]struct { name: []const u8, needle: []const u8, repl: []const u8, gate_override: ?u16 }{
                .{ .name = "M4_part_perturb", .needle = "part[slot * RPS + 0] = static_cast<bfloat>(result.x);", .repl = "part[slot * RPS + 0] = static_cast<bfloat>(result.x + 0.0625f);", .gate_override = null },
                .{ .name = "M5_col_reduce_reverse", .needle = "bfloat acc = l0;\n        acc = bfloat(float(l1) + float(acc));\n        acc = bfloat(float(l2) + float(acc));\n        acc = bfloat(float(l3) + float(acc));\n        acc = bfloat(float(l4) + float(acc));\n        acc = bfloat(float(l5) + float(acc));\n        acc = bfloat(float(l6) + float(acc));\n        acc = bfloat(float(l7) + float(acc));", .repl = "bfloat acc = l7;\n        acc = bfloat(float(l6) + float(acc));\n        acc = bfloat(float(l5) + float(acc));\n        acc = bfloat(float(l4) + float(acc));\n        acc = bfloat(float(l3) + float(acc));\n        acc = bfloat(float(l2) + float(acc));\n        acc = bfloat(float(l1) + float(acc));\n        acc = bfloat(float(l0) + float(acc));", .gate_override = null },
                .{ .name = "M6_naive_f32_sigmoid", .needle = "const bfloat shared_val = part[TOPK * RPS + static_cast<int>(simd_lid)];\n        const bfloat sg = ::qs_moe_dec_detail::MlxMath::sigmoid_bf16(gate_val);", .repl = "const bfloat shared_val = part[TOPK * RPS + static_cast<int>(simd_lid)];\n        const bfloat sg = bfloat(1.0f / (1.0f + metal::exp(-float(gate_val))));", .gate_override = 0x3C01 },
            };
            for (dn_mutants) |mut| {
                @memcpy(h1.hostSlice(u16).?, h_ref[0..stride]);
                var expected_y: [2048]u16 = undefined;
                if (mut.gate_override) |gv| {
                    h1.hostSlice(u16).?[8 * 512 + 512] = gv;
                    // Run clean kernel first to get exact expected output for this gate override
                    var cb0 = try ctx.beginCommandBuffer(true);
                    var enc0 = try cb0.beginCompute();
                    _ = try moe_dec.encodeDownCombine(ctx.dev, &ctx.pipelines, &enc0, dn_spec);
                    enc0.end();
                    _ = try cb0.commitAndWait();
                    @memcpy(&expected_y, y1.hostSlice(u16).?);
                } else {
                    @memcpy(&expected_y, y_ref[0..2048]);
                }

                const m_src = try patchMslExact(alloc, moe_dec.bundle_dn_fast_sh_rps2.msl_source.?, mut.needle, mut.repl, 1);
                defer alloc.free(m_src);
                const m_pso = try ctx.pipelines.getOrCompile(ctx.dev, m_src, moe_dec.bundle_dn_fast_sh_rps2.fn_name_z, .mlx_safe);
                var cb = try ctx.beginCommandBuffer(true);
                var enc = try cb.beginCompute();
                _ = try moe_dec.encodeDownCombineWithPso(&enc, m_pso, dn_spec);
                enc.end();
                _ = try cb.commitAndWait();
                var mis: usize = 0;
                for (&expected_y, y1.hostSlice(u16).?) |a, b| {
                    if (a != b) mis += 1;
                }
                std.debug.print("[MUTANT {s}] caught: {d}/2048 diffs\n", .{ mut.name, mis });
                try std.testing.expect(mis > 0);
            }
        }
    }

    // 2. Non-512 intermediate (NI=384, general QMV Down path): E=32, H=1024, NI=384, NS=512, TOPK=8
    {
        var w_arena = try ctx.createArena(64 * 1024 * 1024);
        defer w_arena.deinit();
        var s_arena = try ctx.createArena(8 * 1024 * 1024);
        defer s_arena.deinit();
        var ref_arena = try ctx.createArena(8 * 1024 * 1024);
        defer ref_arena.deinit();

        const fix = try MoeFixture.alloc(&w_arena, 32, 1024, 384, 512, 0x0E4E_3840);
        const stride = moe_dec.scratchStride(8, 384, 512, true);

        const x_all = try s_arena.allocTensor(&.{ 4, 1024 }, .bfloat16);
        const rhs_all = try s_arena.allocTensor(&.{4 * 8}, .uint32);
        const sc_all = try s_arena.allocTensor(&.{4 * 8}, .bfloat16);
        const h_got = try s_arena.allocTensor(&.{ 4, @intCast(stride) }, .bfloat16);
        const y_got = try s_arena.allocTensor(&.{ 4, 1024 }, .bfloat16);
        fillRandomBf16(x_all.hostSlice(u16).?, 0xB384_0001, 0.8);
        fillRouting(rhs_all.hostSlice(u32).?, sc_all.hostSlice(u16).?, 4, 32, 8, 0xB384_0002);

        const h_ref = try alloc.alloc(u16, 4 * stride);
        defer alloc.free(h_ref);
        const sh_dn_ref = try alloc.alloc(u16, 4 * 1024);
        defer alloc.free(sh_dn_ref);
        const sg_ref = try alloc.alloc(u16, 4);
        defer alloc.free(sg_ref);
        const y_ref = try alloc.alloc(u16, 4 * 1024);
        defer alloc.free(y_ref);

        try runStockMlxReference(&ctx, &ref_arena, psos, fix, x_all, rhs_all, sc_all, 4, .q8_g64, h_ref, sh_dn_ref, sg_ref, y_ref);

        for ([_]u32{ 1, 4 }) |m| {
            const x_m = try sliceRow(x_all, 0, 0, &.{ @intCast(m), 1024 });
            const rhs_m = try sliceRow(rhs_all, 0, 0, &.{@intCast(m * 8)});
            const sc_m = try sliceRow(sc_all, 0, 0, &.{@intCast(m * 8)});
            const h_m = try sliceRow(h_got, 0, 0, &.{ @intCast(m), @intCast(stride) });
            const y_m = try sliceRow(y_got, 0, 0, &.{ @intCast(m), 1024 });

            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            _ = try moe_dec.encodeGateUp(ctx.dev, &ctx.pipelines, &enc, .{
                .x_in = x_m,
                .rhs = rhs_m,
                .routed_gu = .{ .w_q = fix.w_gu_q, .scales = fix.w_gu_s, .biases = fix.w_gu_b },
                .shared = .{ .folded_q8g128_gate_q8g64 = .{
                    .shared_gate = .{ .w_q = fix.sg_q, .scales = fix.sg_s, .biases = fix.sg_b },
                    .shared_up = .{ .w_q = fix.su_q, .scales = fix.su_s, .biases = fix.su_b },
                    .shared_expert_gate = .{ .w_q = fix.g_q, .scales = fix.g_s, .biases = fix.g_b },
                } },
                .y_out = h_m,
                .num_experts = 32,
                .ni_dim = 384,
                .ns_dim = 512,
                .topk = 8,
            });
            enc.memoryBarrierBuffers();
            _ = try moe_dec.encodeDownCombine(ctx.dev, &ctx.pipelines, &enc, .{
                .x_in = h_m,
                .rhs = rhs_m,
                .scores = sc_m,
                .routed_dn = .{ .w_q = fix.w_dn_q, .scales = fix.w_dn_s, .biases = fix.w_dn_b },
                .shared = .{ .folded_q8g128 = .{ .w_q = fix.sd_q, .scales = fix.sd_s, .biases = fix.sd_b } },
                .y_out = y_m,
                .num_experts = 32,
                .ni_dim = 384,
                .ns_dim = 512,
                .topk = 8,
            });
            enc.end();
            _ = try cb.commitAndWait();

            const h_bad = countDiffU16(h_ref[0 .. m * stride], h_m.hostSlice(u16).?, "gen_ni384_stage1");
            const y_bad = countDiffU16(y_ref[0 .. m * 1024], y_m.hostSlice(u16).?, "gen_ni384_stage2");
            std.debug.print("[0-ULP] gen_ni384 M={d}: stage1_bad={d} stage2_bad={d}\n", .{ m, h_bad, y_bad });
            try std.testing.expectEqual(@as(usize, 0), h_bad);
            try std.testing.expectEqual(@as(usize, 0), y_bad);
        }
    }

    // 3. Independent Stock MLX 0.33.0 reference fixture (`tests/data/oq4e_decode_moe.bin`, E=16, H=2048, I=512, TOPK=8)
    // Verifies all intermediate and final outputs (`routed_act`, `shared_act`, `gate_logit`, `output`)
    // at every row count M in {1, 2, 3, 4, 8, 15, 16} with 0 differing bits and rt_jit == 0.
    {
        var fx_arena = try ctx.createArena(160 * 1024 * 1024);
        defer fx_arena.deinit();

        const allocAffine = struct {
            fn go(arena: *qs.Arena, a: stock_fx.Affine) !moe_dec.AffineWeight {
                const n: i32 = @intCast(a.n);
                const k: i32 = @intCast(a.k);
                const w = try arena.allocTensor(&.{ n, @divExact(k * @as(i32, @intCast(a.bits)), 32) }, .uint32);
                const s = try arena.allocTensor(&.{ n, @divExact(k, @as(i32, @intCast(a.group))) }, .bfloat16);
                const b = try arena.allocTensor(&.{ n, @divExact(k, @as(i32, @intCast(a.group))) }, .bfloat16);
                a.fill(w.hostSlice(u32).?, s.hostSlice(u16).?, b.hostSlice(u16).?);
                return .{ .w_q = w, .scales = s, .biases = b };
            }
        }.go;

        const shape3 = struct {
            fn f(t: qs.Tensor, a: i32, b: i32, c: i32) !qs.Tensor {
                var v = try qs.Tensor.initContiguous(t.mtlBuf(), t.byteOffset(), t.hostPtr(), &.{ a, b, c }, t.dtype);
                v.owner = t.owner;
                return v;
            }
        }.f;

        const gu_2d = try allocAffine(&fx_arena, stock_fx.moe.gate_up);
        const dn_2d = try allocAffine(&fx_arena, stock_fx.moe.down);
        const sh_g = try allocAffine(&fx_arena, stock_fx.moe.shared_gate);
        const sh_u = try allocAffine(&fx_arena, stock_fx.moe.shared_up);
        const sh_d = try allocAffine(&fx_arena, stock_fx.moe.shared_down);
        const sh_gate = try allocAffine(&fx_arena, stock_fx.moe.shared_expert_gate);

        const E: i32 = stock_fx.EXPERTS;
        const I: i32 = stock_fx.I;
        const H: i32 = stock_fx.H;
        const gu_3d: moe_dec.AffineWeight = .{
            .w_q = try shape3(gu_2d.w_q, E, 2 * I, @divExact(H, 8)),
            .scales = try shape3(gu_2d.scales, E, 2 * I, @divExact(H, 64)),
            .biases = try shape3(gu_2d.biases, E, 2 * I, @divExact(H, 64)),
        };
        const dn_3d: moe_dec.AffineWeight = .{
            .w_q = try shape3(dn_2d.w_q, E, H, @divExact(I, 8)),
            .scales = try shape3(dn_2d.scales, E, H, @divExact(I, 64)),
            .biases = try shape3(dn_2d.biases, E, H, @divExact(I, 64)),
        };

        const x_in = try fx_arena.allocTensor(&.{ stock_fx.ROWS, H }, .bfloat16);
        stock_fx.moe.input(x_in.hostSlice(u16).?[0 .. stock_fx.ROWS * stock_fx.H]);
        const rhs_u32 = try fx_arena.allocTensor(&.{stock_fx.ROWS * stock_fx.TOPK}, .uint32);
        for (stock_fx.moe.experts, rhs_u32.hostSlice(u32).?) |e_u16, *dst| dst.* = e_u16;
        const sc_bf16 = try fx_arena.allocTensor(&.{stock_fx.ROWS * stock_fx.TOPK}, .bfloat16);
        @memcpy(sc_bf16.hostSlice(u16).?, stock_fx.moe.scores);

        const stride = moe_dec.scratchStride(stock_fx.TOPK, stock_fx.I, stock_fx.I, true);
        const h_out = try fx_arena.allocTensor(&.{ stock_fx.ROWS, @intCast(stride) }, .bfloat16);
        const y_out = try fx_arena.allocTensor(&.{ stock_fx.ROWS, H }, .bfloat16);

        const rt_before_fx = ctx.dev.runtimeCompileCount();
        for ([_]u32{ 1, 2, 3, 4, 8, 15, 16 }) |m| {
            const x_m = try sliceRow(x_in, 0, 0, &.{ @intCast(m), H });
            const rhs_m = try sliceRow(rhs_u32, 0, 0, &.{@intCast(m * stock_fx.TOPK)});
            const sc_m = try sliceRow(sc_bf16, 0, 0, &.{@intCast(m * stock_fx.TOPK)});
            const h_m = try sliceRow(h_out, 0, 0, &.{ @intCast(m), @intCast(stride) });
            const y_m = try sliceRow(y_out, 0, 0, &.{ @intCast(m), H });
            @memset(h_m.hostSlice(u16).?, 0xDEAD);
            @memset(y_m.hostSlice(u16).?, 0xDEAD);

            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            _ = try moe_dec.encodeGateUp(ctx.dev, &ctx.pipelines, &enc, .{
                .x_in = x_m,
                .rhs = rhs_m,
                .routed_gu = gu_3d,
                .shared = .{ .folded_q8g128_gate_q8g64 = .{
                    .shared_gate = sh_g,
                    .shared_up = sh_u,
                    .shared_expert_gate = sh_gate,
                } },
                .y_out = h_m,
                .num_experts = stock_fx.EXPERTS,
                .ni_dim = stock_fx.I,
                .ns_dim = stock_fx.I,
                .topk = stock_fx.TOPK,
            });
            enc.memoryBarrierBuffers();
            _ = try moe_dec.encodeDownCombine(ctx.dev, &ctx.pipelines, &enc, .{
                .x_in = h_m,
                .rhs = rhs_m,
                .scores = sc_m,
                .routed_dn = dn_3d,
                .shared = .{ .folded_q8g128 = sh_d },
                .y_out = y_m,
                .num_experts = stock_fx.EXPERTS,
                .ni_dim = stock_fx.I,
                .ns_dim = stock_fx.I,
                .topk = stock_fx.TOPK,
            });
            enc.end();
            _ = try cb.commitAndWait();

            var routed_bad: usize = 0;
            var shared_bad: usize = 0;
            var gate_bad: usize = 0;
            const h_sl = h_m.hostSlice(u16).?;
            for (0..m) |r| {
                const row_h = h_sl[r * stride ..][0..stride];
                routed_bad += stock_fx.differing(row_h[0 .. stock_fx.TOPK * stock_fx.I], stock_fx.moe.routed_act[r * stock_fx.TOPK * stock_fx.I ..][0 .. stock_fx.TOPK * stock_fx.I]);
                shared_bad += stock_fx.differing(row_h[stock_fx.TOPK * stock_fx.I ..][0..stock_fx.I], stock_fx.moe.shared_act[r * stock_fx.I ..][0..stock_fx.I]);
                if (row_h[stock_fx.TOPK * stock_fx.I + stock_fx.I] != stock_fx.moe.gate_logit[r]) gate_bad += 1;
            }
            const out_bad = stock_fx.differing(y_m.hostSlice(u16).?[0 .. m * stock_fx.H], stock_fx.moe.output[0 .. m * stock_fx.H]);
            std.debug.print("[STOCK-MLX-FIXTURE] M={d}: routed_act_bad={d} shared_act_bad={d} gate_logit_bad={d} output_bad={d}\n", .{ m, routed_bad, shared_bad, gate_bad, out_bad });
            try std.testing.expectEqual(@as(usize, 0), routed_bad);
            try std.testing.expectEqual(@as(usize, 0), shared_bad);
            try std.testing.expectEqual(@as(usize, 0), gate_bad);
            try std.testing.expectEqual(@as(usize, 0), out_bad);
        }
        try std.testing.expectEqual(rt_before_fx, ctx.dev.runtimeCompileCount());
    }
}

test "oq4e moe decode speed: standard speed gate M=1..16 vs old NAX BF16 MoE path" {
    const alloc = std.testing.allocator;
    var ctx = try qs.Context.init(alloc);
    defer ctx.deinit();
    if (ctx.dev.vt.kind != .metal or !ctx.dev.info.supportsNax()) return error.SkipZigTest;
    try harness.initSpeedGate();
    var speed_done = false;
    defer if (!speed_done) harness.unwindSpeedGate();

    var w_arena = try ctx.createArena(640 * 1024 * 1024);
    defer w_arena.deinit();
    var s_arena = try ctx.createArena(64 * 1024 * 1024);
    defer s_arena.deinit();

    const fix = try MoeFixture.alloc(&w_arena, 256, 2048, 512, 512, 0x59EE_D001);
    const max_m: u32 = 16;
    const stride = moe_dec.scratchStride(8, 512, 512, true);

    const x_all = try s_arena.allocTensor(&.{ max_m, 2048 }, .bfloat16);
    const rhs_all = try s_arena.allocTensor(&.{max_m * 8}, .uint32);
    const sc_all = try s_arena.allocTensor(&.{max_m * 8}, .bfloat16);
    const h_buf = try s_arena.allocTensor(&.{ max_m, @intCast(stride) }, .bfloat16);
    const y_new = try s_arena.allocTensor(&.{ max_m, 2048 }, .bfloat16);

    // Old baseline buffers
    const offs = try s_arena.allocTensor(&.{257}, .uint32);
    const toks = try s_arena.allocTensor(&.{max_m * 8}, .uint32);
    const id_toks = try s_arena.allocTensor(&.{max_m * 8}, .uint32);
    const rws = try s_arena.allocTensor(&.{max_m * 8}, .float32);
    const y1_old = try s_arena.allocTensor(&.{ max_m * 8, 1024 }, .bfloat16);
    const mid_old = try s_arena.allocTensor(&.{ max_m * 8, 512 }, .bfloat16);
    const y2_acc = try s_arena.allocTensor(&.{ max_m, 2048 }, .int32);
    const y2_hi = try s_arena.allocTensor(&.{ max_m, 2048 }, .int32);
    const y2_ovf = try s_arena.allocTensor(&.{1}, .uint32);
    const y2_rovf = try s_arena.allocTensor(&.{1}, .uint32);
    const y2_bf16 = try s_arena.allocTensor(&.{ max_m, 2048 }, .bfloat16);
    const sh_g = try s_arena.allocTensor(&.{ max_m, 512 }, .bfloat16);
    const sh_u = try s_arena.allocTensor(&.{ max_m, 512 }, .bfloat16);
    const sh_act = try s_arena.allocTensor(&.{ max_m, 512 }, .bfloat16);
    const sh_dn = try s_arena.allocTensor(&.{ max_m, 2048 }, .bfloat16);
    const sg_t = try s_arena.allocTensor(&.{ max_m, 1 }, .bfloat16);
    const sg_sig = try s_arena.allocTensor(&.{max_m}, .bfloat16);
    const sh_gated = try s_arena.allocTensor(&.{ max_m, 2048 }, .bfloat16);
    const y_old = try s_arena.allocTensor(&.{ max_m, 2048 }, .bfloat16);
    const splitk_sc = try s_arena.allocTensor(&.{2 * 1024 * 1024}, .float32);
    const sigtab_t = try s_arena.allocTensor(&.{sigtab.SIGTAB_LEN}, .bfloat16);
    sigtab.buildSigtabHostBf16(@ptrCast(sigtab_t.hostSlice(u16).?.ptr));

    fillRandomBf16(x_all.hostSlice(u16).?, 0x59EE_D002, 0.8);
    fillRouting(rhs_all.hostSlice(u32).?, sc_all.hostSlice(u16).?, max_m, 256, 8, 0x59EE_D003);

    const w1_flat = try sliceRow(fix.w_gu_q, 0, 0, &.{ 256 * 1024, 256 });
    const s1_flat = try sliceRow(fix.w_gu_s, 0, 0, &.{ 256 * 1024, 32 });
    const b1_flat = try sliceRow(fix.w_gu_b, 0, 0, &.{ 256 * 1024, 32 });
    const w2_flat = try sliceRow(fix.w_dn_q, 0, 0, &.{ 256 * 2048, 64 });
    const s2_flat = try sliceRow(fix.w_dn_s, 0, 0, &.{ 256 * 2048, 8 });
    const b2_flat = try sliceRow(fix.w_dn_b, 0, 0, &.{ 256 * 2048, 8 });
    const q8_g128: bf16.AffineFormat = .{ .bits = 8, .group_size = 128 };
    const q8_g64: bf16.AffineFormat = .{ .bits = 8, .group_size = 64 };

    var gate: harness.SpeedGate = .{};
    for (1..17) |m_usize| {
        const m: u32 = @intCast(m_usize);
        const ta: u32 = m * 8;
        const x_m = try sliceRow(x_all, 0, 0, &.{ @intCast(m), 2048 });
        const rhs_m = try sliceRow(rhs_all, 0, 0, &.{@intCast(ta)});
        const sc_m = try sliceRow(sc_all, 0, 0, &.{@intCast(ta)});
        const h_m = try sliceRow(h_buf, 0, 0, &.{ @intCast(m), @intCast(stride) });
        const y_new_m = try sliceRow(y_new, 0, 0, &.{ @intCast(m), 2048 });

        // Build CSR for old baseline
        var counts: [256]u32 = @splat(0);
        for (0..ta) |i| counts[rhs_all.hostSlice(u32).?[i]] += 1;
        var acc_c: u32 = 0;
        var max_cnt: u32 = 1;
        for (0..256) |e| {
            offs.hostSlice(u32).?[e] = acc_c;
            acc_c += counts[e];
            if (counts[e] > max_cnt) max_cnt = counts[e];
        }
        offs.hostSlice(u32).?[256] = acc_c;
        var cur_copy: [256]u32 = undefined;
        @memcpy(&cur_copy, offs.hostSlice(u32).?[0..256]);
        for (0..m) |r| {
            for (0..8) |j| {
                const ex = rhs_all.hostSlice(u32).?[r * 8 + j];
                const pos = cur_copy[ex];
                cur_copy[ex] = pos + 1;
                toks.hostSlice(u32).?[pos] = @intCast(r);
                id_toks.hostSlice(u32).?[pos] = pos;
                rws.hostSlice(f32).?[pos] = f32FromBf16(sc_all.hostSlice(u16).?[r * 8 + j]);
            }
        }
        const max_tiles = @max((max_cnt + 31) / 32, 1);

        const toks_m = try sliceRow(toks, 0, 0, &.{@intCast(ta)});
        const id_toks_m = try sliceRow(id_toks, 0, 0, &.{@intCast(ta)});
        const rws_m = try sliceRow(rws, 0, 0, &.{@intCast(ta)});
        const y1_m = try sliceRow(y1_old, 0, 0, &.{ @intCast(ta), 1024 });
        const mid_m = try sliceRow(mid_old, 0, 0, &.{ @intCast(ta), 512 });
        const y2_acc_m = try sliceRow(y2_acc, 0, 0, &.{ @intCast(m), 2048 });
        const y2_hi_m = try sliceRow(y2_hi, 0, 0, &.{ @intCast(m), 2048 });
        const y2_bf16_m = try sliceRow(y2_bf16, 0, 0, &.{ @intCast(m), 2048 });
        const sh_g_m = try sliceRow(sh_g, 0, 0, &.{ @intCast(m), 512 });
        const sh_u_m = try sliceRow(sh_u, 0, 0, &.{ @intCast(m), 512 });
        const sh_act_m = try sliceRow(sh_act, 0, 0, &.{ @intCast(m), 512 });
        const sh_dn_m = try sliceRow(sh_dn, 0, 0, &.{ @intCast(m), 2048 });
        const sg_m = try sliceRow(sg_t, 0, 0, &.{ @intCast(m), 1 });
        const sg_1d_m = try sliceRow(sg_t, 0, 0, &.{@intCast(m)});
        const sg_sig_m = try sliceRow(sg_sig, 0, 0, &.{@intCast(m)});
        const sg_sig_2d = try sliceRow(sg_sig, 0, 0, &.{ @intCast(m), 1 });
        const sh_gated_m = try sliceRow(sh_gated, 0, 0, &.{ @intCast(m), 2048 });
        const y_old_m = try sliceRow(y_old, 0, 0, &.{ @intCast(m), 2048 });
        const y2_acc_u32 = try qs.Tensor.initContiguous(y2_acc.mtlBuf(), y2_acc.byteOffset(), y2_acc.hostPtr(), &.{@intCast(m * 2048)}, .uint32);
        const y2_hi_u32 = try qs.Tensor.initContiguous(y2_hi.mtlBuf(), y2_hi.byteOffset(), y2_hi.hostPtr(), &.{@intCast(m * 2048)}, .uint32);

        const MoeDecodeTimingCtx = struct {
            ctx: *qs.Context,
            fx: MoeFixture,
            xm: qs.Tensor,
            rhsm: qs.Tensor,
            scm: qs.Tensor,
            hm: qs.Tensor,
            ym: qs.Tensor,
            of: qs.Tensor,
            tk: qs.Tensor,
            itk: qs.Tensor,
            rw: qs.Tensor,
            w1f: qs.Tensor,
            s1f: qs.Tensor,
            b1f: qs.Tensor,
            w2f: qs.Tensor,
            s2f: qs.Tensor,
            b2f: qs.Tensor,
            y1m: qs.Tensor,
            midm: qs.Tensor,
            y2a: qs.Tensor,
            y2h: qs.Tensor,
            y2au: qs.Tensor,
            y2hu: qs.Tensor,
            y2o: qs.Tensor,
            y2ro: qs.Tensor,
            y2b: qs.Tensor,
            shgm: qs.Tensor,
            shum: qs.Tensor,
            sham: qs.Tensor,
            shdm: qs.Tensor,
            sgm: qs.Tensor,
            sg1m: qs.Tensor,
            sgsig: qs.Tensor,
            sgsig2: qs.Tensor,
            shgat: qs.Tensor,
            yom: qs.Tensor,
            sksc: qs.Tensor,
            st: qs.Tensor,
            mt: u32,
            q8_g128: bf16.AffineFormat,
            q8_g64: bf16.AffineFormat,

            fn runOld(self: *const @This(), enc: *qs.Encoder) anyerror!void {
                _ = try bf16.affine_matmul.encodeAffineMatmul(&self.ctx.dev, &self.ctx.pipelines, enc, self.q8_g64, self.xm, self.fx.g_q, self.fx.g_s, self.fx.g_b, self.sgm, self.sksc);
                _ = try bf16.affine_matmul.encodeAffineMatmul(&self.ctx.dev, &self.ctx.pipelines, enc, self.q8_g128, self.xm, self.fx.sg_q, self.fx.sg_s, self.fx.sg_b, self.shgm, self.sksc);
                _ = try bf16.affine_matmul.encodeAffineMatmul(&self.ctx.dev, &self.ctx.pipelines, enc, self.q8_g128, self.xm, self.fx.su_q, self.fx.su_s, self.fx.su_b, self.shum, self.sksc);
                enc.memoryBarrierBuffers();
                try qs.ops.elemwiseBf16(self.ctx.dev, &self.ctx.pipelines, enc, self.shgm, self.shum, self.sham, .silu_mul);
                enc.memoryBarrierBuffers();
                _ = try bf16.affine_matmul.encodeAffineMatmul(&self.ctx.dev, &self.ctx.pipelines, enc, self.q8_g128, self.sham, self.fx.sd_q, self.fx.sd_s, self.fx.sd_b, self.shdm, self.sksc);
                _ = try bf16.moe_dispatch.encodeMoe(self.ctx.dev, &self.ctx.pipelines, enc, .{ .expert_offsets = self.of, .token_indices = self.tk }, self.xm, .{ .mlx_q4_g64 = .{ .qweight = self.w1f, .scales = self.s1f, .biases = self.b1f } }, .grouped_bf16, self.y1m, self.mt);
                enc.memoryBarrierBuffers();
                _ = try sigtab.encodeSwigluJoined(self.ctx.dev, &self.ctx.pipelines, enc, .{ .both = self.y1m, .sigtab = self.st, .y_out = self.midm });
                try qs.ops.fillU32(self.ctx.dev, &self.ctx.pipelines, enc, self.y2au, 0);
                try qs.ops.fillU32(self.ctx.dev, &self.ctx.pipelines, enc, self.y2hu, 0);
                try qs.ops.fillU32(self.ctx.dev, &self.ctx.pipelines, enc, self.y2o, 0);
                try qs.ops.fillU32(self.ctx.dev, &self.ctx.pipelines, enc, self.y2ro, 0);
                enc.memoryBarrierBuffers();
                _ = try bf16.moe_dispatch.encodeMoe(self.ctx.dev, &self.ctx.pipelines, enc, .{ .expert_offsets = self.of, .token_indices = self.itk }, self.midm, .{ .mlx_q4_g64 = .{ .qweight = self.w2f, .scales = self.s2f, .biases = self.b2f } }, .{ .det_i32_scatter = .{
                    .scatter_indices = self.tk,
                    .route_weights = self.rw,
                    .y_hi = self.y2h,
                    .y_ovf = self.y2o,
                    .y_row_ovf = self.y2ro,
                } }, self.y2a, self.mt);
                enc.memoryBarrierBuffers();
                _ = try int8.moe_det_i32.encodeDetI32FinalizePlain(self.ctx.dev, &self.ctx.pipelines, enc, .{
                    .y_acc = self.y2a,
                    .y_hi = self.y2h,
                    .y_ovf = self.y2o,
                    .y_row_ovf = self.y2ro,
                    .y_out = self.y2b,
                });
                try qs.ops.sigmoid(self.ctx.dev, &self.ctx.pipelines, enc, self.sg1m, self.sgsig, .mlx);
                enc.memoryBarrierBuffers();
                try qs.ops.elemwiseBroadcast(self.ctx.dev, &self.ctx.pipelines, enc, self.shdm, self.sgsig2, self.shgat, .mul);
                enc.memoryBarrierBuffers();
                try qs.ops.elemwiseBf16(self.ctx.dev, &self.ctx.pipelines, enc, self.y2b, self.shgat, self.yom, .add);
            }
            fn runNew(self: *const @This(), enc: *qs.Encoder) anyerror!void {
                _ = try moe_dec.encodeGateUp(self.ctx.dev, &self.ctx.pipelines, enc, .{
                    .x_in = self.xm,
                    .rhs = self.rhsm,
                    .routed_gu = .{ .w_q = self.fx.w_gu_q, .scales = self.fx.w_gu_s, .biases = self.fx.w_gu_b },
                    .shared = .{ .folded_q8g128_gate_q8g64 = .{
                        .shared_gate = .{ .w_q = self.fx.sg_q, .scales = self.fx.sg_s, .biases = self.fx.sg_b },
                        .shared_up = .{ .w_q = self.fx.su_q, .scales = self.fx.su_s, .biases = self.fx.su_b },
                        .shared_expert_gate = .{ .w_q = self.fx.g_q, .scales = self.fx.g_s, .biases = self.fx.g_b },
                    } },
                    .y_out = self.hm,
                    .num_experts = 256,
                    .ni_dim = 512,
                    .ns_dim = 512,
                    .topk = 8,
                });
                enc.memoryBarrierBuffers();
                _ = try moe_dec.encodeDownCombine(self.ctx.dev, &self.ctx.pipelines, enc, .{
                    .x_in = self.hm,
                    .rhs = self.rhsm,
                    .scores = self.scm,
                    .routed_dn = .{ .w_q = self.fx.w_dn_q, .scales = self.fx.w_dn_s, .biases = self.fx.w_dn_b },
                    .shared = .{ .folded_q8g128 = .{ .w_q = self.fx.sd_q, .scales = self.fx.sd_s, .biases = self.fx.sd_b } },
                    .y_out = self.ym,
                    .num_experts = 256,
                    .ni_dim = 512,
                    .ns_dim = 512,
                    .topk = 8,
                });
            }
        };
        const tctx: MoeDecodeTimingCtx = .{
            .ctx = &ctx, .fx = fix, .xm = x_m, .rhsm = rhs_m, .scm = sc_m, .hm = h_m, .ym = y_new_m,
            .of = offs, .tk = toks_m, .itk = id_toks_m, .rw = rws_m,
            .w1f = w1_flat, .s1f = s1_flat, .b1f = b1_flat, .w2f = w2_flat, .s2f = s2_flat, .b2f = b2_flat,
            .y1m = y1_m, .midm = mid_m, .y2a = y2_acc_m, .y2h = y2_hi_m, .y2au = y2_acc_u32, .y2hu = y2_hi_u32,
            .y2o = y2_ovf, .y2ro = y2_rovf, .y2b = y2_bf16_m,
            .shgm = sh_g_m, .shum = sh_u_m, .sham = sh_act_m, .shdm = sh_dn_m,
            .sgm = sg_m, .sg1m = sg_1d_m, .sgsig = sg_sig_m, .sgsig2 = sg_sig_2d, .shgat = sh_gated_m,
            .yom = y_old_m, .sksc = splitk_sc, .st = sigtab_t, .mt = max_tiles,
            .q8_g128 = q8_g128, .q8_g64 = q8_g64,
        };
        var lbuf: [64]u8 = undefined;
        const lbl = std.fmt.bufPrint(&lbuf, "oq4e_moe_decode_M{d}", .{m}) catch "oq4e_moe_decode";
        _ = try harness.runStandardSpeedRow(alloc, &gate, &ctx, lbl, &tctx, MoeDecodeTimingCtx.runOld, MoeDecodeTimingCtx.runNew, &.{}, .{});
    }
    try gate.finish(16, "oq4e_moe_decode");
    try harness.doneSpeedGate();
    speed_done = true;
}

test "host: STOCK_QMV_1ROW_CONTRACT authorizes all 4 stock MLX kernels and rejects others" {
    const src = qs.metal_units.get(.kg_gather_quantized_qmv_bf16).source;
    try std.testing.expect(std.mem.indexOf(u8, src, "instantiate_qmv_fast") != null or std.mem.indexOf(u8, src, "affine_qmv_fast") != null);
    var a: harness.HostArena = .{};
    const good: qs.op_contract.Facts(StockQmvArg) = .init(.{
        .x_in = a.allocFacts(&.{ 1, 2048 }, .bfloat16),
        .w_q = a.allocFacts(&.{ 1024, 256 }, .uint32),
        .w_scales = a.allocFacts(&.{ 1024, 32 }, .bfloat16),
        .w_biases = a.allocFacts(&.{ 1024, 32 }, .bfloat16),
        .y_out = a.allocFacts(&.{ 1, 1024 }, .bfloat16),
    });
    const v = try qs.op_contract.validate(&STOCK_QMV_1ROW_CONTRACT, .metal, &good, {});
    for ([_][]const u8{
        "affine_qmv_fast_bfloat16_t_gs_64_b_4_hgs_0_batch_0_pr_0_r_4",
        "affine_qmv_bfloat16_t_gs_64_b_4_hgs_0_batch_0_pr_0_r_4",
        "affine_qmv_fast_bfloat16_t_gs_128_b_8_hgs_0_batch_0_pr_0_r_4",
        "affine_qmv_fast_bfloat16_t_gs_64_b_8_hgs_0_batch_0_pr_1_r_4",
    }) |fn_name| {
        try qs.op_contract.checkBind(v.ticket(), qs.op_contract.kernelId(fn_name));
    }
    try std.testing.expectError(
        error.UnvalidatedDispatch,
        qs.op_contract.checkBind(v.ticket(), qs.op_contract.kernelId("unknown_stock_qmv_kernel")),
    );
    var bad_dt = good;
    bad_dt.set(.w_q, a.allocFacts(&.{ 1024, 256 }, .uint8));
    try std.testing.expectError(error.InvalidDType, qs.op_contract.validate(&STOCK_QMV_1ROW_CONTRACT, .metal, &bad_dt, {}));
}
