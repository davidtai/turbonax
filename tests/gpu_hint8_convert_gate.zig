// SPDX-License-Identifier: Apache-2.0
//! GPU 0-ULP Parity, Mutant, and Paired A/B/B/A Speed Gate for `turbonax_quant` Retrofit HINT8
//! Weight Converters (`encodeConvertBank` & `encodeConvertLinear`).
//!
//! Verifies:
//!   1. All 3 bank sources (`nvfp4`, `mxfp8`, `affine8` bf16/f16 with & without bias) across
//!      `H in {64, 128, 256}` and all `K` regimes (`K == H`, `K <= 512`, `K == 1024`, `K == 2048`,
//!      `K == 4096`, `K == 8192`, non-power-of-2 `K = 384/768/1152/1536`, partial tail TGs) —
//!      0-ULP bit-exact against BOTH `tests/ref/retrofit.zig` + `w8a8_block_f64.quantize` AND
//!      verbatim v1 `src/w8a8/hint8_convert_bank.metal`.
//!   2. Both linear sources (`mxfp8`, `affine8` bf16/f16 with & without bias) across `.block`
//!      (`I8-H<H>-B<H>F`) and `.row` (`I8-H<H>-RF`) and all `K` regimes — 0-ULP bit-exact against
//!      BOTH `tests/ref/retrofit.zig` + `w8a8_block_f64.quantize` AND verbatim v1
//!      `src/w8a8/hint8_convert_linear.metal`, plus zero-row `FLOOR_S=1e-20f`.
//!   3. Compiled core-math GPU mutants killed (9/9) via `harness.runGpuMutantSuite` (with
//!      dual-sentinel unmutated positive controls and strict non-sentinel kill counts) plus
//!      explicit dropped-row verification for the bank block-core grid stride (`* 8u -> * 4u`).
//!   4. Paired `A/B/B/A` speed gate vs verbatim v1 `hint8_convert_{bank,linear}.metal` via
//!      `harness.SpeedGate` (standard `microbench_core` timer; requires `-Dmicrobench=<dir>`).

const std = @import("std");
const qs = @import("quicksilver");
const qmlx = @import("quickmlx");
const quant = @import("turbonax_quant");
const fusion_gen = @import("turbonax_fusion_generated");
const harness = @import("gpu_gate_harness.zig");
const f64_ref = @import("w8a8_block_f64");
const retrofit = @import("retrofit");
const v1_convert_bank_src = @embedFile("v1_convert_bank_metal");
const v1_convert_linear_src = @embedFile("v1_convert_linear_metal");

const E2M1_HEADER =
    "constant constexpr float k_h8m_e2m1[16] = { 0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f, -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f };\n";

fn f32ToBf16U16(x: f32) u16 {
    const bits: u32 = @bitCast(x);
    if ((bits & 0x7f800000) == 0x7f800000) return @intCast(bits >> 16);
    const lsb: u32 = (bits >> 16) & 1;
    return @truncate((bits +% (0x7fff + lsb)) >> 16);
}

fn bf16U16ToF32(v: u16) f32 {
    return @bitCast(@as(u32, v) << 16);
}

fn f32ToF16U16(x: f32) u16 {
    const h: f16 = @floatCast(x);
    return @bitCast(h);
}

fn f16U16ToF32(v: u16) f32 {
    const h: f16 = @bitCast(v);
    return @floatCast(h);
}

fn randNonNanE4M3(rnd: std.Random) u8 {
    var b = rnd.int(u8);
    if ((b & 0x7f) == 0x7f) b ^= 1;
    return b;
}

const V1Compiled = struct {
    gen: qmlx.custom_kernel.GeneratedKernel,
    pso: qs.Pipeline,

    fn deinit(self: *V1Compiled, allocator: std.mem.Allocator) void {
        self.gen.deinit(allocator);
    }
};

fn compileV1ConvertBank(
    allocator: std.mem.Allocator,
    ctx: *qs.Context,
    src: quant.ConvertBankSource,
    k_dim: u32,
    h_dim: u32,
    row_nsg: u32,
    g_dim: u32,
    sc_dt: qs.DType,
    has_bias: bool,
    ins: []const qs.Tensor,
    outs: []const qs.Tensor,
) !V1Compiled {
    const mode_def = switch (src) {
        .nvfp4 => "#define KERNEL_MODE 1\n",
        .mxfp8 => "#define KERNEL_MODE 2\n",
        .affine8 => "#define KERNEL_MODE 4\n",
    };
    const full_src = try std.fmt.allocPrint(allocator, "{s}{s}", .{ mode_def, v1_convert_bank_src });
    defer allocator.free(full_src);

    const in_nv = [_][]const u8{ "W", "SC", "GS", "SIGNS" };
    const in_mx = [_][]const u8{ "W", "SC" };
    const in_a8 = [_][]const u8{ "W", "SC", "BI" };
    const out_names = [_][]const u8{ "Q", "S" };
    const in_names: []const []const u8 = switch (src) {
        .nvfp4 => &in_nv,
        .mxfp8 => &in_mx,
        .affine8 => &in_a8,
    };

    const invb_bits: i32 = @bitCast(f64_ref.invSqrt(h_dim));
    var targs_buf: [9]qmlx.custom_kernel.TemplateBinding = undefined;
    var n_targs: usize = 0;
    targs_buf[n_targs] = .{ .name = "K", .value = .{ .int = @intCast(k_dim) } };
    n_targs += 1;
    targs_buf[n_targs] = .{ .name = "H", .value = .{ .int = @intCast(h_dim) } };
    n_targs += 1;
    targs_buf[n_targs] = .{ .name = "B", .value = .{ .int = @intCast(h_dim) } };
    n_targs += 1;
    targs_buf[n_targs] = .{ .name = "ROW_NSG", .value = .{ .int = @intCast(row_nsg) } };
    n_targs += 1;
    targs_buf[n_targs] = .{ .name = "INVB", .value = .{ .int = invb_bits } };
    n_targs += 1;
    switch (src) {
        .nvfp4 => {
            targs_buf[n_targs] = .{ .name = "HAS_GS", .value = .{ .int = 0 } };
            n_targs += 1;
        },
        .mxfp8 => {},
        .affine8 => {
            targs_buf[n_targs] = .{ .name = "T", .value = .{ .dtype = sc_dt } };
            n_targs += 1;
            targs_buf[n_targs] = .{ .name = "G", .value = .{ .int = @intCast(g_dim) } };
            n_targs += 1;
            targs_buf[n_targs] = .{ .name = "HAS_BIAS", .value = .{ .int = @intFromBool(has_bias) } };
            n_targs += 1;
        },
    }

    const desc: qmlx.custom_kernel.KernelDesc = .{
        .name = switch (src) {
            .nvfp4 => "tnx_h8_nvfp4_to_rf",
            .mxfp8 => "tnx_h8_mxfp8_to_rf",
            .affine8 => "tnx_h8_affine8_to_rf",
        },
        .input_names = in_names,
        .output_names = &out_names,
        .source = full_src,
        .header = if (src == .nvfp4) E2M1_HEADER else "",
        .atomic_outputs = false,
        .math_mode = .mlx_safe,
    };
    var gen = try qmlx.custom_kernel.generateSource(allocator, desc, ins, outs, targs_buf[0..n_targs]);
    errdefer gen.deinit(allocator);
    const pso = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{
        .fn_name_z = gen.fn_name_z,
        .msl_source = gen.source,
        .math_mode = .mlx_safe,
    });
    return .{ .gen = gen, .pso = pso };
}

fn compileV1ConvertLinear(
    allocator: std.mem.Allocator,
    ctx: *qs.Context,
    is_mxfp8: bool,
    row_flag: u32,
    rot_smem: bool,
    n_rows: u32,
    k_dim: u32,
    g_dim: u32,
    h_dim: u32,
    sc_dt: qs.DType,
    has_bias: bool,
    ins: []const qs.Tensor,
    outs: []const qs.Tensor,
) !V1Compiled {
    const hdr = try std.fmt.allocPrint(
        allocator,
        "#define IS_MXFP8_MODE {d}\n#define IS_ROW_MODE {d}\n#define USE_ROT_SMEM {d}\n",
        .{ @intFromBool(is_mxfp8), row_flag, @intFromBool(rot_smem) },
    );
    defer allocator.free(hdr);

    const in_names = [_][]const u8{ "W", "S", "BI" };
    const out_names = [_][]const u8{ "Q", "WS" };
    const invb_bits: i32 = @bitCast(f64_ref.invSqrt(h_dim));
    const targs = [_]qmlx.custom_kernel.TemplateBinding{
        .{ .name = "T", .value = .{ .dtype = if (is_mxfp8) .uint8 else sc_dt } },
        .{ .name = "N", .value = .{ .int = @intCast(n_rows) } },
        .{ .name = "K", .value = .{ .int = @intCast(k_dim) } },
        .{ .name = "G", .value = .{ .int = @intCast(g_dim) } },
        .{ .name = "H", .value = .{ .int = @intCast(h_dim) } },
        .{ .name = "B", .value = .{ .int = @intCast(h_dim) } },
        .{ .name = "HAS_BIAS", .value = .{ .int = @intFromBool(has_bias) } },
        .{ .name = "INVB", .value = .{ .int = invb_bits } },
    };
    const row_slot: usize = if (row_flag == 2) (if (rot_smem) 3 else 2) else @intCast(row_flag);
    const name_idx: usize = (if (is_mxfp8) @as(usize, 4) else 0) + row_slot;
    const linear_ref_names = [8][]const u8{
        "tnx_linear8_to_hint8_v1ref_v0",
        "tnx_linear8_to_hint8_v1ref_v1",
        "tnx_linear8_to_hint8_v1ref_v2",
        "tnx_linear8_to_hint8_v1ref_v3",
        "tnx_linear8_to_hint8_v1ref_v4",
        "tnx_linear8_to_hint8_v1ref_v5",
        "tnx_linear8_to_hint8_v1ref_v6",
        "tnx_linear8_to_hint8_v1ref_v7",
    };
    const desc: qmlx.custom_kernel.KernelDesc = .{
        .name = linear_ref_names[name_idx],
        .input_names = &in_names,
        .output_names = &out_names,
        .source = v1_convert_linear_src,
        .header = hdr,
        .atomic_outputs = false,
        .math_mode = .mlx_safe,
    };
    var gen = try qmlx.custom_kernel.generateSource(allocator, desc, ins, outs, &targs);
    errdefer gen.deinit(allocator);
    const pso = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{
        .fn_name_z = gen.fn_name_z,
        .msl_source = gen.source,
        .math_mode = .mlx_safe,
    });
    return .{ .gen = gen, .pso = pso };
}

fn verifyBankCase(
    allocator: std.mem.Allocator,
    ctx: *qs.Context,
    arena: *qs.Arena,
    rnd: std.Random,
    src: quant.ConvertBankSource,
    e: u32,
    n: u32,
    k: u32,
    h: u32,
    g_dim: u32,
    sc_dt: qs.DType,
    has_bias: bool,
) !void {
    try arena.reset();
    const total_rows: usize = @as(usize, e) * @as(usize, n);
    const w_cols: u32 = if (src == .nvfp4) k / 8 else k / 4;
    const sc_cols: u32 = k / g_dim;

    const w_t = try arena.allocTensor(&.{ @intCast(e), @intCast(n), @intCast(w_cols) }, .uint32);
    const sc_t = try arena.allocTensor(&.{ @intCast(e), @intCast(n), @intCast(sc_cols) }, sc_dt);
    const bi_t: ?qs.Tensor = if (has_bias) try arena.allocTensor(&.{ @intCast(e), @intCast(n), @intCast(sc_cols) }, sc_dt) else null;

    const q_v1 = try harness.allocGuardedTensor(arena, &.{ @intCast(e), @intCast(n), @intCast(k) }, .int8, false);
    const s_v1 = try harness.allocGuardedTensor(arena, &.{ @intCast(e), @intCast(n) }, .float32, false);
    const q_v2 = try harness.allocGuardedTensor(arena, &.{ @intCast(e), @intCast(n), @intCast(k) }, .int8, true);
    const s_v2 = try harness.allocGuardedTensor(arena, &.{ @intCast(e), @intCast(n) }, .float32, true);

    const w_sl = w_t.hostSlice(u32).?;
    switch (src) {
        .nvfp4 => {
            for (w_sl) |*x| x.* = rnd.int(u32);
            const sc_sl = sc_t.hostSlice(u8).?;
            for (sc_sl) |*x| x.* = randNonNanE4M3(rnd);
        },
        .mxfp8 => {
            for (w_sl) |*x| {
                const b0 = randNonNanE4M3(rnd);
                const b1 = randNonNanE4M3(rnd);
                const b2 = randNonNanE4M3(rnd);
                const b3 = randNonNanE4M3(rnd);
                x.* = @as(u32, b0) | (@as(u32, b1) << 8) | (@as(u32, b2) << 16) | (@as(u32, b3) << 24);
            }
            const sc_sl = sc_t.hostSlice(u8).?;
            for (sc_sl) |*x| {
                const pick = rnd.uintLessThan(u32, 32);
                x.* = if (pick == 0) 0 else @intCast(120 + (pick % 14));
            }
        },
        .affine8 => {
            for (w_sl) |*x| x.* = rnd.int(u32);
            const sc_sl = sc_t.hostSlice(u16).?;
            for (sc_sl) |*x| {
                const fv = (rnd.float(f32) - 0.5) * 0.25;
                x.* = if (sc_dt == .bfloat16) f32ToBf16U16(fv) else f32ToF16U16(fv);
            }
            if (bi_t) |bt| {
                const bi_sl = bt.hostSlice(u16).?;
                for (bi_sl) |*x| {
                    const fv = (rnd.float(f32) - 0.5) * 4.0;
                    x.* = if (sc_dt == .bfloat16) f32ToBf16U16(fv) else f32ToF16U16(fv);
                }
            }
        },
    }

    // 1. Run v2 KGDAG kernel
    {
        var cb = try ctx.beginCommandBuffer(false);
        var enc = try cb.beginCompute();
        _ = try quant.encodeConvertBank(ctx.dev, &ctx.pipelines, &enc, .{
            .source = src,
            .w = w_t,
            .sc = sc_t,
            .bi = bi_t,
            .q = q_v2.view,
            .s = s_v2.view,
            .h = h,
        });
        enc.end();
        _ = try cb.commitAndWait();
    }

    // 2. CPU golden oracle (`tests/ref/retrofit.zig` + `w8a8_block_f64.quantize`)
    const deq_f32 = try allocator.alloc(f32, total_rows * k);
    defer allocator.free(deq_f32);
    const sc_f32_tmp = try allocator.alloc(f32, sc_cols);
    defer allocator.free(sc_f32_tmp);
    const bi_f32_tmp = try allocator.alloc(f32, sc_cols);
    defer allocator.free(bi_f32_tmp);

    for (0..total_rows) |r| {
        const w_row = w_sl[r * w_cols ..][0..w_cols];
        const out_row = deq_f32[r * k ..][0..k];
        switch (src) {
            .nvfp4 => {
                const sc_sl = sc_t.hostSlice(u8).?;
                try retrofit.nvfp4Row(w_row, sc_sl[r * sc_cols ..][0..sc_cols], out_row);
            },
            .mxfp8 => {
                const sc_sl = sc_t.hostSlice(u8).?;
                try retrofit.mxfp8Row(w_row, sc_sl[r * sc_cols ..][0..sc_cols], out_row);
            },
            .affine8 => {
                const sc_sl = sc_t.hostSlice(u16).?;
                for (0..sc_cols) |gi| {
                    const raw = sc_sl[r * sc_cols + gi];
                    sc_f32_tmp[gi] = if (sc_dt == .bfloat16) bf16U16ToF32(raw) else f16U16ToF32(raw);
                }
                if (bi_t) |bt| {
                    const bi_sl = bt.hostSlice(u16).?;
                    for (0..sc_cols) |gi| {
                        const raw = bi_sl[r * sc_cols + gi];
                        bi_f32_tmp[gi] = if (sc_dt == .bfloat16) bf16U16ToF32(raw) else f16U16ToF32(raw);
                    }
                    try retrofit.affine8Row(w_row, sc_f32_tmp, bi_f32_tmp, g_dim, out_row);
                } else {
                    try retrofit.affine8Row(w_row, sc_f32_tmp, null, g_dim, out_row);
                }
            },
        }
    }

    var ref_q = try retrofit.reference(allocator, deq_f32, total_rows, k, h);
    defer ref_q.deinit(allocator);

    const got_q = q_v2.view.hostSlice(i8).?;
    const got_s = s_v2.view.hostSlice(u32).?;
    for (0..total_rows * k) |i| {
        if (got_q[i] != @as(i8, @intCast(ref_q.q[i]))) {
            std.debug.print("[CONVERT-BANK] Q mismatch vs oracle src={s} H={d} K={d} idx={d} got={d} want={d}\n", .{ @tagName(src), h, k, i, got_q[i], ref_q.q[i] });
            return error.ParityMismatch;
        }
    }
    for (0..total_rows) |r| {
        const want_bits: u32 = @bitCast(ref_q.s[r]);
        if (got_s[r] != want_bits) {
            std.debug.print("[CONVERT-BANK] S mismatch vs oracle src={s} H={d} K={d} row={d} got=0x{x:0>8} want=0x{x:0>8}\n", .{ @tagName(src), h, k, r, got_s[r], want_bits });
            return error.ParityMismatch;
        }
    }

    // 3. Verbatim v1 `hint8_convert_bank.metal` 0-ULP comparison + guard tail check on both arms
    const nseg_rr = k / 32;
    const row_nsg: u32 = if (nseg_rr > 36 and k <= 4096) @max(@as(u32, 1), @min(@as(u32, 8), 32768 / (k * 4))) else 8;
    const n_tgs: u32 = (@as(u32, @intCast(total_rows)) + row_nsg - 1) / row_nsg;
    const tg_threads: u32 = row_nsg * 32;

    var ins_buf: [4]qs.Tensor = undefined;
    var n_ins: usize = 0;
    ins_buf[0] = w_t;
    ins_buf[1] = sc_t;
    switch (src) {
        .nvfp4 => {
            const gs_t = try arena.allocTensor(&.{16}, .float32);
            @memset(gs_t.hostSlice(f32).?, 1.0);
            const sgn_t = try arena.allocTensor(&.{@intCast(k)}, .float32);
            for (sgn_t.hostSlice(f32).?, 0..) |*sv, ki| sv.* = f64_ref.sign(ki);
            ins_buf[2] = gs_t;
            ins_buf[3] = sgn_t;
            n_ins = 4;
        },
        .mxfp8 => n_ins = 2,
        .affine8 => {
            ins_buf[2] = bi_t orelse sc_t;
            n_ins = 3;
        },
    }
    const outs_v1 = [_]qs.Tensor{ q_v1.view, s_v1.view };
    var v1 = try compileV1ConvertBank(allocator, ctx, src, k, h, row_nsg, g_dim, sc_dt, has_bias, ins_buf[0..n_ins], &outs_v1);
    defer v1.deinit(allocator);
    {
        var cb = try ctx.beginCommandBuffer(false);
        var enc = try cb.beginCompute();
        try qmlx.custom_kernel.dispatchPsoRw(ctx.dev, &ctx.pipelines, &enc, v1.pso, v1.gen.shape_infos, ins_buf[0..n_ins], &outs_v1, .{ n_tgs * tg_threads, 1, 1 }, .{ tg_threads, 1, 1 }, null);
        enc.end();
        _ = try cb.commitAndWait();
    }
    try std.testing.expectEqual(@as(usize, 0), try harness.assertGuardedEqualAndUntouched(q_v1, q_v2, "bank.q"));
    try std.testing.expectEqual(@as(usize, 0), try harness.assertGuardedEqualAndUntouched(s_v1, s_v2, "bank.s"));
}

fn verifyLinearCase(
    allocator: std.mem.Allocator,
    ctx: *qs.Context,
    arena: *qs.Arena,
    rnd: std.Random,
    src: quant.ConvertLinearSource,
    layout: quant.ConvertLayout,
    n: u32,
    k: u32,
    g_dim: u32,
    sc_dt: qs.DType,
    has_bias: bool,
    force_zero_row0: bool,
) !void {
    try arena.reset();
    const fmt = quant.linearFormat(k, layout) orelse return error.InvalidShape;
    const h = fmt.h;
    const w_cols: u32 = k / 4;
    const sc_cols: u32 = k / g_dim;

    const w_t = try arena.allocTensor(&.{ @intCast(n), @intCast(w_cols) }, .uint32);
    const sc_t = try arena.allocTensor(&.{ @intCast(n), @intCast(sc_cols) }, sc_dt);
    const bi_t: ?qs.Tensor = if (has_bias) try arena.allocTensor(&.{ @intCast(n), @intCast(sc_cols) }, sc_dt) else null;

    const q_v1 = try harness.allocGuardedTensor(arena, &.{ @intCast(n), @intCast(k) }, .int8, false);
    const s_v1 = if (fmt.scale == .row)
        try harness.allocGuardedTensor(arena, &.{@intCast(n)}, .float32, false)
    else
        try harness.allocGuardedTensor(arena, &.{ @intCast(k / h), @intCast(n) }, .float32, false);
    const q_v2 = try harness.allocGuardedTensor(arena, &.{ @intCast(n), @intCast(k) }, .int8, true);
    const s_v2 = if (fmt.scale == .row)
        try harness.allocGuardedTensor(arena, &.{@intCast(n)}, .float32, true)
    else
        try harness.allocGuardedTensor(arena, &.{ @intCast(k / h), @intCast(n) }, .float32, true);

    const w_sl = w_t.hostSlice(u32).?;
    switch (src) {
        .mxfp8 => {
            for (w_sl) |*x| {
                const b0 = randNonNanE4M3(rnd);
                const b1 = randNonNanE4M3(rnd);
                const b2 = randNonNanE4M3(rnd);
                const b3 = randNonNanE4M3(rnd);
                x.* = @as(u32, b0) | (@as(u32, b1) << 8) | (@as(u32, b2) << 16) | (@as(u32, b3) << 24);
            }
            const sc_sl = sc_t.hostSlice(u8).?;
            for (sc_sl) |*x| {
                const pick = rnd.uintLessThan(u32, 32);
                x.* = if (pick == 0) 0 else @intCast(120 + (pick % 14));
            }
            if (force_zero_row0) {
                @memset(w_sl[0..w_cols], 0);
            }
        },
        .affine8 => {
            for (w_sl) |*x| x.* = rnd.int(u32);
            const sc_sl = sc_t.hostSlice(u16).?;
            for (sc_sl) |*x| {
                const fv = (rnd.float(f32) - 0.5) * 0.25;
                x.* = if (sc_dt == .bfloat16) f32ToBf16U16(fv) else f32ToF16U16(fv);
            }
            if (bi_t) |bt| {
                const bi_sl = bt.hostSlice(u16).?;
                for (bi_sl) |*x| {
                    const fv = (rnd.float(f32) - 0.5) * 4.0;
                    x.* = if (sc_dt == .bfloat16) f32ToBf16U16(fv) else f32ToF16U16(fv);
                }
            }
            if (force_zero_row0) {
                @memset(w_sl[0..w_cols], 0);
                @memset(sc_sl[0..sc_cols], 0);
                if (bi_t) |bt| {
                    @memset(bt.hostSlice(u16).?[0..sc_cols], 0);
                }
            }
        },
    }

    // 1. Run v2 KGDAG kernel
    {
        var cb = try ctx.beginCommandBuffer(false);
        var enc = try cb.beginCompute();
        _ = try quant.encodeConvertLinear(ctx.dev, &ctx.pipelines, &enc, .{
            .source = src,
            .layout = layout,
            .w = w_t,
            .sc = sc_t,
            .bi = bi_t,
            .q = q_v2.view,
            .s = s_v2.view,
            .group_size = g_dim,
        });
        enc.end();
        _ = try cb.commitAndWait();
    }

    // 2. CPU golden oracle (`tests/ref/retrofit.zig` + `w8a8_block_f64.quantize`)
    const deq_f32 = try allocator.alloc(f32, @as(usize, n) * k);
    defer allocator.free(deq_f32);
    const sc_f32_tmp = try allocator.alloc(f32, sc_cols);
    defer allocator.free(sc_f32_tmp);
    const bi_f32_tmp = try allocator.alloc(f32, sc_cols);
    defer allocator.free(bi_f32_tmp);

    for (0..n) |r| {
        const w_row = w_sl[r * w_cols ..][0..w_cols];
        const out_row = deq_f32[r * k ..][0..k];
        switch (src) {
            .mxfp8 => {
                const sc_sl = sc_t.hostSlice(u8).?;
                try retrofit.mxfp8Row(w_row, sc_sl[r * sc_cols ..][0..sc_cols], out_row);
            },
            .affine8 => {
                const sc_sl = sc_t.hostSlice(u16).?;
                for (0..sc_cols) |gi| {
                    const raw = sc_sl[r * sc_cols + gi];
                    sc_f32_tmp[gi] = if (sc_dt == .bfloat16) bf16U16ToF32(raw) else f16U16ToF32(raw);
                }
                if (bi_t) |bt| {
                    const bi_sl = bt.hostSlice(u16).?;
                    for (0..sc_cols) |gi| {
                        const raw = bi_sl[r * sc_cols + gi];
                        bi_f32_tmp[gi] = if (sc_dt == .bfloat16) bf16U16ToF32(raw) else f16U16ToF32(raw);
                    }
                    try retrofit.affine8Row(w_row, sc_f32_tmp, bi_f32_tmp, g_dim, out_row);
                } else {
                    try retrofit.affine8Row(w_row, sc_f32_tmp, null, g_dim, out_row);
                }
            },
        }
    }

    const bf64_fmt: f64_ref.Format = if (fmt.scale == .row)
        .{ .h = h, .scale = .row }
    else
        .{ .h = h, .scale = .block, .b = h };
    var ref_q = try f64_ref.quantize(allocator, bf64_fmt, .w, deq_f32, n, k, true);
    defer ref_q.deinit(allocator);

    const got_q = q_v2.view.hostSlice(i8).?;
    const got_s = s_v2.view.hostSlice(u32).?;
    for (0..@as(usize, n) * k) |i| {
        if (got_q[i] != @as(i8, @intCast(ref_q.q[i]))) {
            std.debug.print("[CONVERT-LIN] Q mismatch vs oracle src={s} lay={s} H={d} K={d} idx={d} got={d} want={d}\n", .{ @tagName(src), @tagName(layout), h, k, i, got_q[i], ref_q.q[i] });
            return error.ParityMismatch;
        }
    }
    const n_scales: usize = if (fmt.scale == .row) n else (k / h) * n;
    for (0..n_scales) |i| {
        const want_bits: u32 = @bitCast(ref_q.s[i]);
        if (got_s[i] != want_bits) {
            std.debug.print("[CONVERT-LIN] S mismatch vs oracle src={s} lay={s} H={d} K={d} idx={d} got=0x{x:0>8} want=0x{x:0>8}\n", .{ @tagName(src), @tagName(layout), h, k, i, got_s[i], want_bits });
            return error.ParityMismatch;
        }
    }
    if (force_zero_row0) {
        const floor_bits: u32 = @bitCast(@as(f32, 1e-20));
        try std.testing.expectEqual(floor_bits, got_s[0]);
    }

    // 3. Verbatim v1 `hint8_convert_linear.metal` 0-ULP comparison + guard tail check
    const row_flag: u32 = if (fmt.scale == .row) (if (k > h) 2 else 1) else 0;
    const rot_smem = (row_flag == 2 and k <= 4096);
    const nseg = k / h;
    const n_tgs: u32 = if (row_flag == 2) n else (n * nseg + 7) / 8;

    const ins_v1 = [_]qs.Tensor{ w_t, sc_t, bi_t orelse sc_t };
    const outs_v1 = [_]qs.Tensor{ q_v1.view, s_v1.view };
    var v1 = try compileV1ConvertLinear(allocator, ctx, src == .mxfp8, row_flag, rot_smem, n, k, g_dim, h, sc_dt, has_bias, &ins_v1, &outs_v1);
    defer v1.deinit(allocator);
    {
        var cb = try ctx.beginCommandBuffer(false);
        var enc = try cb.beginCompute();
        try qmlx.custom_kernel.dispatchPsoRw(ctx.dev, &ctx.pipelines, &enc, v1.pso, v1.gen.shape_infos, &ins_v1, &outs_v1, .{ n_tgs * 256, 1, 1 }, .{ 256, 1, 1 }, null);
        enc.end();
        _ = try cb.commitAndWait();
    }
    try std.testing.expectEqual(@as(usize, 0), try harness.assertGuardedEqualAndUntouched(q_v1, q_v2, "lin.q"));
    try std.testing.expectEqual(@as(usize, 0), try harness.assertGuardedEqualAndUntouched(s_v1, s_v2, "lin.s"));
}

test "gpu-hint8-convert-parity: 1/3 bank converters (NVFP4, MXFP8, affine8 bf16/f16) 0-ULP vs oracle and v1" {
    const allocator = std.testing.allocator;
    var ctx = try qs.Context.init(allocator);
    defer ctx.deinit();
    var arena = try ctx.createArena(64 * 1024 * 1024);
    defer arena.deinit();

    var prng = std.Random.DefaultPrng.init(0x7480_c0a1_1001);
    const rnd = prng.random();

    const BankCase = struct {
        src: quant.ConvertBankSource,
        e: u32,
        n: u32,
        k: u32,
        h: u32,
        g: u32,
        dt: qs.DType,
        bias: bool,
    };
    const cases = [_]BankCase{
        .{ .src = .nvfp4, .e = 2, .n = 3, .k = 64, .h = 64, .g = 16, .dt = .uint8, .bias = false },
        .{ .src = .nvfp4, .e = 2, .n = 5, .k = 256, .h = 256, .g = 16, .dt = .uint8, .bias = false },
        .{ .src = .nvfp4, .e = 2, .n = 5, .k = 512, .h = 256, .g = 16, .dt = .uint8, .bias = false },
        .{ .src = .nvfp4, .e = 2, .n = 3, .k = 256, .h = 64, .g = 16, .dt = .uint8, .bias = false },
        .{ .src = .nvfp4, .e = 1, .n = 5, .k = 384, .h = 128, .g = 16, .dt = .uint8, .bias = false },
        .{ .src = .nvfp4, .e = 2, .n = 3, .k = 512, .h = 128, .g = 16, .dt = .uint8, .bias = false },
        .{ .src = .nvfp4, .e = 3, .n = 5, .k = 256, .h = 256, .g = 16, .dt = .uint8, .bias = false },
        .{ .src = .nvfp4, .e = 1, .n = 5, .k = 768, .h = 256, .g = 16, .dt = .uint8, .bias = false },
        .{ .src = .nvfp4, .e = 2, .n = 3, .k = 1024, .h = 256, .g = 16, .dt = .uint8, .bias = false },
        .{ .src = .nvfp4, .e = 1, .n = 3, .k = 1536, .h = 256, .g = 16, .dt = .uint8, .bias = false },
        .{ .src = .nvfp4, .e = 2, .n = 3, .k = 2048, .h = 256, .g = 16, .dt = .uint8, .bias = false },
        .{ .src = .nvfp4, .e = 1, .n = 3, .k = 4096, .h = 256, .g = 16, .dt = .uint8, .bias = false },
        .{ .src = .nvfp4, .e = 1, .n = 2, .k = 4352, .h = 256, .g = 16, .dt = .uint8, .bias = false },
        .{ .src = .nvfp4, .e = 1, .n = 2, .k = 8192, .h = 256, .g = 16, .dt = .uint8, .bias = false },
        .{ .src = .nvfp4, .e = 1, .n = 2, .k = 16640, .h = 256, .g = 16, .dt = .uint8, .bias = false },
        .{ .src = .mxfp8, .e = 2, .n = 3, .k = 192, .h = 64, .g = 32, .dt = .uint8, .bias = false },
        .{ .src = .mxfp8, .e = 2, .n = 3, .k = 1024, .h = 128, .g = 32, .dt = .uint8, .bias = false },
        .{ .src = .mxfp8, .e = 2, .n = 3, .k = 1152, .h = 128, .g = 32, .dt = .uint8, .bias = false },
        .{ .src = .mxfp8, .e = 2, .n = 5, .k = 512, .h = 256, .g = 32, .dt = .uint8, .bias = false },
        .{ .src = .mxfp8, .e = 2, .n = 3, .k = 2048, .h = 256, .g = 32, .dt = .uint8, .bias = false },
        .{ .src = .mxfp8, .e = 1, .n = 2, .k = 8192, .h = 256, .g = 32, .dt = .uint8, .bias = false },
        .{ .src = .affine8, .e = 2, .n = 3, .k = 256, .h = 64, .g = 16, .dt = .bfloat16, .bias = false },
        .{ .src = .affine8, .e = 4, .n = 5, .k = 128, .h = 128, .g = 32, .dt = .bfloat16, .bias = true },
        .{ .src = .affine8, .e = 2, .n = 3, .k = 512, .h = 128, .g = 32, .dt = .bfloat16, .bias = true },
        .{ .src = .affine8, .e = 2, .n = 3, .k = 1024, .h = 128, .g = 64, .dt = .float16, .bias = false },
        .{ .src = .affine8, .e = 2, .n = 5, .k = 512, .h = 256, .g = 64, .dt = .bfloat16, .bias = true },
        .{ .src = .affine8, .e = 2, .n = 3, .k = 768, .h = 256, .g = 48, .dt = .bfloat16, .bias = true },
        .{ .src = .affine8, .e = 2, .n = 3, .k = 768, .h = 256, .g = 96, .dt = .float16, .bias = true },
        .{ .src = .affine8, .e = 2, .n = 3, .k = 1152, .h = 128, .g = 32, .dt = .bfloat16, .bias = true },
        .{ .src = .affine8, .e = 1, .n = 3, .k = 2048, .h = 256, .g = 128, .dt = .float16, .bias = false },
        .{ .src = .affine8, .e = 1, .n = 3, .k = 4096, .h = 256, .g = 64, .dt = .float16, .bias = true },
        .{ .src = .affine8, .e = 1, .n = 2, .k = 8192, .h = 256, .g = 64, .dt = .bfloat16, .bias = true },
    };
    for (cases) |tc| {
        try verifyBankCase(allocator, &ctx, &arena, rnd, tc.src, tc.e, tc.n, tc.k, tc.h, tc.g, tc.dt, tc.bias);
    }
    std.debug.print("[HINT8-CONVERT] 1/3 bank converters ({d} cases across NVFP4/MXFP8/affine8 x H={{64,128,256}} x K=64..8192): PASS\n", .{cases.len});
}

test "gpu-hint8-convert-parity: 2/3 linear converters (MXFP8, affine8 bf16/f16 x block/row) 0-ULP vs oracle and v1" {
    const allocator = std.testing.allocator;
    var ctx = try qs.Context.init(allocator);
    defer ctx.deinit();
    var arena = try ctx.createArena(64 * 1024 * 1024);
    defer arena.deinit();

    var prng = std.Random.DefaultPrng.init(0x7480_c0a1_2002);
    const rnd = prng.random();

    const LinCase = struct {
        src: quant.ConvertLinearSource,
        lay: quant.ConvertLayout,
        n: u32,
        k: u32,
        g: u32,
        dt: qs.DType,
        bias: bool,
        zero0: bool,
    };
    const cases = [_]LinCase{
        .{ .src = .mxfp8, .lay = .block, .n = 13, .k = 64, .g = 32, .dt = .uint8, .bias = false, .zero0 = false },
        .{ .src = .mxfp8, .lay = .block, .n = 13, .k = 192, .g = 32, .dt = .uint8, .bias = false, .zero0 = false },
        .{ .src = .mxfp8, .lay = .block, .n = 11, .k = 1152, .g = 32, .dt = .uint8, .bias = false, .zero0 = true },
        .{ .src = .mxfp8, .lay = .block, .n = 17, .k = 2048, .g = 32, .dt = .uint8, .bias = false, .zero0 = false },
        .{ .src = .mxfp8, .lay = .row, .n = 13, .k = 192, .g = 32, .dt = .uint8, .bias = false, .zero0 = false },
        .{ .src = .mxfp8, .lay = .row, .n = 7, .k = 896, .g = 32, .dt = .uint8, .bias = false, .zero0 = false },
        .{ .src = .mxfp8, .lay = .row, .n = 9, .k = 1152, .g = 32, .dt = .uint8, .bias = false, .zero0 = true },
        .{ .src = .mxfp8, .lay = .row, .n = 7, .k = 2048, .g = 32, .dt = .uint8, .bias = false, .zero0 = false },
        .{ .src = .mxfp8, .lay = .row, .n = 3, .k = 8192, .g = 32, .dt = .uint8, .bias = false, .zero0 = false },
        .{ .src = .affine8, .lay = .block, .n = 13, .k = 128, .g = 32, .dt = .bfloat16, .bias = true, .zero0 = false },
        .{ .src = .affine8, .lay = .block, .n = 11, .k = 256, .g = 64, .dt = .bfloat16, .bias = false, .zero0 = false },
        .{ .src = .affine8, .lay = .block, .n = 15, .k = 384, .g = 32, .dt = .float16, .bias = true, .zero0 = true },
        .{ .src = .affine8, .lay = .block, .n = 11, .k = 768, .g = 48, .dt = .bfloat16, .bias = true, .zero0 = false },
        .{ .src = .affine8, .lay = .block, .n = 17, .k = 2048, .g = 64, .dt = .bfloat16, .bias = true, .zero0 = false },
        .{ .src = .affine8, .lay = .block, .n = 9, .k = 4096, .g = 128, .dt = .float16, .bias = false, .zero0 = false },
        .{ .src = .affine8, .lay = .row, .n = 13, .k = 512, .g = 64, .dt = .bfloat16, .bias = true, .zero0 = true },
        .{ .src = .affine8, .lay = .row, .n = 9, .k = 768, .g = 96, .dt = .float16, .bias = true, .zero0 = false },
        .{ .src = .affine8, .lay = .row, .n = 9, .k = 1024, .g = 32, .dt = .float16, .bias = true, .zero0 = false },
        .{ .src = .affine8, .lay = .row, .n = 7, .k = 1664, .g = 32, .dt = .bfloat16, .bias = true, .zero0 = false },
        .{ .src = .affine8, .lay = .row, .n = 7, .k = 2048, .g = 64, .dt = .bfloat16, .bias = false, .zero0 = false },
        .{ .src = .affine8, .lay = .row, .n = 5, .k = 4096, .g = 64, .dt = .float16, .bias = true, .zero0 = false },
        .{ .src = .affine8, .lay = .row, .n = 3, .k = 4352, .g = 64, .dt = .bfloat16, .bias = true, .zero0 = false },
        .{ .src = .affine8, .lay = .row, .n = 3, .k = 8192, .g = 64, .dt = .bfloat16, .bias = true, .zero0 = false },
        .{ .src = .mxfp8, .lay = .block, .n = 3, .k = 16640, .g = 32, .dt = .uint8, .bias = false, .zero0 = false },
    };
    for (cases) |tc| {
        try verifyLinearCase(allocator, &ctx, &arena, rnd, tc.src, tc.lay, tc.n, tc.k, tc.g, tc.dt, tc.bias, tc.zero0);
    }
    std.debug.print("[HINT8-CONVERT] 2/3 linear converters ({d} cases across MXFP8/affine8 x block/row x K=64..16640 + zero-row): PASS\n", .{cases.len});
}

/// Rows of the non-finite test: 1 NaN group, 2 +Inf group, 3 -Inf group, 4 all groups NaN; 0 and 5 stay finite.
const NF_ROWS = 6;

/// Converts `[NF_ROWS, k]` twice, clean and with a NaN or an Inf in the scale of the last group of a row. The scale of
/// every block that holds such a group must not be finite; all other scales and codes must stay as they are.
fn checkNonFiniteLinear(ctx: *qs.Context, arena: *qs.Arena, rnd: std.Random, layout: quant.ConvertLayout, k: u32) !void {
    errdefer std.debug.print("[HINT8-CONVERT] non-finite scale, {s} K={d} FAIL\n", .{ @tagName(layout), k });
    try arena.reset();
    const n: usize = NF_ROWS;
    const ki: i32 = @intCast(k);
    const fmt = quant.linearFormat(k, layout) orelse return error.InvalidShape;
    const g_dim: u32 = 32;
    const groups: usize = k / g_dim;
    const nseg: usize = if (fmt.scale == .row) 1 else k / fmt.h;
    const width: usize = k / nseg;

    const w = try arena.allocTensor(&.{ NF_ROWS, @divExact(ki, 4) }, .uint32);
    for (w.hostSlice(u32).?) |*x| x.* = rnd.int(u32);
    var sc: [2]qs.Tensor = undefined;
    for (&sc) |*t| t.* = try arena.allocTensor(&.{ NF_ROWS, @intCast(groups) }, .bfloat16);
    for (sc[0].hostSlice(u16).?) |*x| x.* = f32ToBf16U16(0.01 + 0.1 * rnd.float(f32));
    @memcpy(sc[1].hostSlice(u16).?, sc[0].hostSlice(u16).?);
    const planted = sc[1].hostSlice(u16).?;
    planted[1 * groups + groups - 1] = 0x7FC0;
    planted[2 * groups + groups - 1] = 0x7F80;
    planted[3 * groups + groups - 1] = 0xFF80;
    @memset(planted[4 * groups ..][0..groups], 0x7FC0);

    var q: [2][]const i8 = undefined;
    var s: [2][]const f32 = undefined;
    for (0..2) |i| {
        const q_g = try harness.allocGuardedTensor(arena, &.{ NF_ROWS, ki }, .int8, true);
        const s_g = if (fmt.scale == .row)
            try harness.allocGuardedTensor(arena, &.{NF_ROWS}, .float32, true)
        else
            try harness.allocGuardedTensor(arena, &.{ @intCast(nseg), NF_ROWS }, .float32, true);
        var cb = try ctx.beginCommandBuffer(false);
        var enc = try cb.beginCompute();
        _ = try quant.encodeConvertLinear(ctx.dev, &ctx.pipelines, &enc, .{ .source = .affine8, .layout = layout, .w = w, .sc = sc[i], .q = q_g.view, .s = s_g.view, .group_size = g_dim });
        enc.end();
        _ = try cb.commitAndWait();
        q[i] = q_g.view.hostSlice(i8).?;
        s[i] = s_g.view.hostSlice(f32).?;
    }
    for (0..n) |r| for (0..nseg) |seg| {
        const at = seg * n + r;
        errdefer std.debug.print("[HINT8-CONVERT] row {d} block {d}: scale {e}, without the plant {e}\n", .{ r, seg, s[1][at], s[0][at] });
        try std.testing.expect(std.math.isFinite(s[0][at]));
        if (r == 4 or (r >= 1 and r <= 3 and seg == nseg - 1)) {
            if (r == 1 or r == 4) try std.testing.expect(std.math.isNan(s[1][at])) else try std.testing.expect(!std.math.isFinite(s[1][at]));
            continue;
        }
        try std.testing.expectEqual(@as(u32, @bitCast(s[0][at])), @as(u32, @bitCast(s[1][at])));
        const col = r * k + seg * width;
        try std.testing.expectEqualSlices(i8, q[0][col..][0..width], q[1][col..][0..width]);
    };
}

test "gpu-hint8-convert-parity: a NaN or Inf in one block stays in the int8 scale" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    var arena = try ctx.createArena(16 * 1024 * 1024);
    defer arena.deinit();
    var prng = std.Random.DefaultPrng.init(0x7480_c0a1_4004);
    const rnd = prng.random();
    // Row scales: every number of simdgroups per row (1, 2, 4, 8), H of 64, 128 and 256, and the two-pass path.
    const row_ks = [_]u32{ 192, 512, 896, 1664, 2048, 4096, 8192 };
    const block_ks = [_]u32{ 192, 384, 2048 };
    for (row_ks) |k| try checkNonFiniteLinear(&ctx, &arena, rnd, .row, k);
    for (block_ks) |k| try checkNonFiniteLinear(&ctx, &arena, rnd, .block, k);
    std.debug.print("[HINT8-CONVERT] NaN and Inf stay in the scale ({d} row and {d} block layouts): PASS\n", .{ row_ks.len, block_ks.len });
}

test "gpu-hint8-convert-parity: 3/3 compiled core-math GPU mutants killed (9/9)" {
    const allocator = std.testing.allocator;
    var ctx = try qs.Context.init(allocator);
    defer ctx.deinit();
    var arena = try ctx.createArena(16 * 1024 * 1024);
    defer arena.deinit();

    var prng = std.Random.DefaultPrng.init(0x7480_c0a1_3003);
    const rnd = prng.random();

    const MutCtx = struct {
        is_bank: bool,
        bank_src: quant.ConvertBankSource,
        bank_h: u32,
        lin_src: quant.ConvertLinearSource,
        lin_lay: quant.ConvertLayout,
        group_size: u32,
        grid: [3]u32,
        w: qs.Tensor,
        sc: qs.Tensor,
        bi: ?qs.Tensor,
        q: qs.Tensor,
        s: qs.Tensor,
        w_slot: u32,
        sc_slot: u32,
        bi_slot: ?u32,
        q_slot: u32,
        s_slot: u32,
        p_slot: u32,
        params: quant.graphs.ConvertParams,
    };
    const dispatchMut = struct {
        fn run(c: *qs.Context, pso: qs.Pipeline, u: MutCtx) anyerror!void {
            const facts: qs.op_contract.Facts(quant.hint8_convert.ConvertArg) = .init(.{
                .w = u.w.facts(),
                .sc = u.sc.facts(),
                .bi = if (u.bi) |b| b.facts() else null,
                .q = u.q.facts(),
                .s = u.s.facts(),
            });
            const ticket = if (u.is_bank)
                (try qs.op_contract.validate(&quant.hint8_convert.CONVERT_BANK_CONTRACT, .metal, &facts, .{ .source = u.bank_src, .h = u.bank_h })).ticket()
            else
                (try qs.op_contract.validate(&quant.hint8_convert.CONVERT_LINEAR_CONTRACT, .metal, &facts, .{ .source = u.lin_src, .layout = u.lin_lay, .group_size = u.group_size })).ticket();
            var cb = try c.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            try enc.bindPipeline(ticket, pso);
            try enc.setTensorReadOnly(u.w, u.w_slot);
            try enc.setTensorReadOnly(u.sc, u.sc_slot);
            if (u.bi_slot) |bs| try enc.setTensorReadOnly(u.bi orelse u.sc, bs);
            try enc.setTensor(u.q, u.q_slot);
            try enc.setTensor(u.s, u.s_slot);
            try enc.setValue(quant.graphs.ConvertParams, &u.params, u.p_slot);
            try enc.launchThreadgroups(ticket, u.grid, .{ 256, 1, 1 });
            enc.end();
            _ = try cb.commitAndWait();
        }
    }.run;

    // A. NVFP4 row H=256 (K=512): kills scale, sign, FWHT, and quant-div mutants (4 mutants).
    {
        try arena.reset();
        const n_rows: u32 = 4;
        const k: u32 = 512;
        const w_t = try arena.allocTensor(&.{ 1, @intCast(n_rows), @intCast(k / 8) }, .uint32);
        const sc_t = try arena.allocTensor(&.{ 1, @intCast(n_rows), @intCast(k / 16) }, .uint8);
        for (w_t.hostSlice(u32).?) |*x| x.* = rnd.int(u32);
        for (sc_t.hostSlice(u8).?) |*x| x.* = randNonNanE4M3(rnd);

        const q_ref = try harness.allocGuardedTensor(&arena, &.{ 1, @intCast(n_rows), @intCast(k) }, .int8, false);
        const s_ref = try harness.allocGuardedTensor(&arena, &.{ 1, @intCast(n_rows) }, .float32, false);
        const q_mut = try harness.allocGuardedTensor(&arena, &.{ 1, @intCast(n_rows), @intCast(k) }, .int8, true);
        const s_mut = try harness.allocGuardedTensor(&arena, &.{ 1, @intCast(n_rows) }, .float32, true);
        {
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            _ = try quant.encodeConvertBank(ctx.dev, &ctx.pipelines, &enc, .{ .source = .nvfp4, .w = w_t, .sc = sc_t, .q = q_ref.view, .s = s_ref.view, .h = 256 });
            enc.end();
            _ = try cb.commitAndWait();
        }
        const root = quant.graphs.graph_quant_convert_nvfp4_row_h256.single;
        const outputs = [_]harness.OutputPair{
            .{ .name = "q", .v1 = q_ref, .v2 = q_mut },
            .{ .name = "s", .v1 = s_ref, .v2 = s_mut },
        };
        const cases = [_]harness.MutantExpectation{
            .{
                .patch = .{ .name = "nvfp4_e4m3_scale", .site_class = .sign_or_scale, .needle = "return float(as_type<half>(su)) * 256.0f;", .replacement = "return float(as_type<half>(su)) * 128.0f;" },
                .killed_outputs = &.{.{ .output_idx = 1, .min_kills = 1 }},
            },
            .{
                .patch = .{ .name = "sign_mask_flip", .site_class = .indexing, .needle = "return (((smask >> r) & 1u) != 0u) ? -x : x;", .replacement = "return (((smask >> r) & 1u) != 0u) ? x : -x;" },
                .killed_outputs = &.{.{ .output_idx = 0, .min_kills = 1 }},
            },
            .{
                .patch = .{ .name = "fwht_butterfly", .site_class = .reduction, .needle = "a = p + q;\n        b = p - q;", .replacement = "a = p + q;\n        b = p + q;" },
                .killed_outputs = &.{.{ .output_idx = 0, .min_kills = 1 }},
            },
            .{
                .patch = .{ .name = "quant_scale_div", .site_class = .quantization, .needle = "metal::precise::divide(amax, 127.0f)", .replacement = "metal::precise::divide(amax, 63.0f)" },
                .killed_outputs = &.{.{ .output_idx = 1, .min_kills = 1 }},
            },
        };
        try harness.runGpuMutantSuite(
            MutCtx,
            allocator,
            &ctx,
            "convert_nvfp4_row_h256",
            fusion_gen.quant_convert_nvfp4_row_h256_metal_fn,
            fusion_gen.quant_convert_nvfp4_row_h256_metal_msl,
            .mlx_safe,
            &outputs,
            &cases,
            .{
                .is_bank = true,
                .bank_src = .nvfp4,
                .bank_h = 256,
                .lin_src = .mxfp8,
                .lin_lay = .row,
                .group_size = 16,
                .grid = .{ 1, 1, 1 },
                .w = w_t,
                .sc = sc_t,
                .bi = null,
                .q = q_mut.view,
                .s = s_mut.view,
                .w_slot = comptime quant.common.bufSlot(root, "w"),
                .sc_slot = comptime quant.common.bufSlot(root, "sc"),
                .bi_slot = null,
                .q_slot = comptime quant.common.bufSlot(root, "q"),
                .s_slot = comptime quant.common.bufSlot(root, "s"),
                .p_slot = comptime quant.common.paramsSlot(root),
                .params = .{ .n_rows = n_rows, .k_dim = k, .g_mul = quant.hint8_convert.computeGroupDivMul(16), .n_groups = k / 16, .has_bias = 0 },
            },
            dispatchMut,
        );
    }

    // B. MXFP8 block H=256 (K=512): kills ue8m0 exponent decode mutant (1 mutant).
    {
        try arena.reset();
        const n_rows: u32 = 4;
        const k: u32 = 512;
        const w_t = try arena.allocTensor(&.{ @intCast(n_rows), @intCast(k / 4) }, .uint32);
        const sc_t = try arena.allocTensor(&.{ @intCast(n_rows), @intCast(k / 32) }, .uint8);
        for (w_t.hostSlice(u32).?) |*x| x.* = 0x38383838;
        for (sc_t.hostSlice(u8).?) |*x| x.* = 127;

        const q_ref = try harness.allocGuardedTensor(&arena, &.{ @intCast(n_rows), @intCast(k) }, .int8, false);
        const s_ref = try harness.allocGuardedTensor(&arena, &.{ @intCast(k / 256), @intCast(n_rows) }, .float32, false);
        const q_mut = try harness.allocGuardedTensor(&arena, &.{ @intCast(n_rows), @intCast(k) }, .int8, true);
        const s_mut = try harness.allocGuardedTensor(&arena, &.{ @intCast(k / 256), @intCast(n_rows) }, .float32, true);
        {
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            _ = try quant.encodeConvertLinear(ctx.dev, &ctx.pipelines, &enc, .{ .source = .mxfp8, .layout = .block, .w = w_t, .sc = sc_t, .q = q_ref.view, .s = s_ref.view, .group_size = 32 });
            enc.end();
            _ = try cb.commitAndWait();
        }
        const root = quant.graphs.graph_quant_convert_mxfp8_block_h256.single;
        const outputs = [_]harness.OutputPair{
            .{ .name = "q", .v1 = q_ref, .v2 = q_mut },
            .{ .name = "s", .v1 = s_ref, .v2 = s_mut },
        };
        const cases = [_]harness.MutantExpectation{
            .{
                .patch = .{ .name = "mxfp8_ue8m0_shift", .site_class = .sign_or_scale, .needle = "return as_type<float>((eb == 0u) ? 0x400000u : (eb << 23));", .replacement = "return as_type<float>((eb == 0u) ? 0x400000u : ((eb + 1u) << 23));" },
                .killed_outputs = &.{.{ .output_idx = 1, .min_kills = 1 }},
            },
        };
        try harness.runGpuMutantSuite(
            MutCtx,
            allocator,
            &ctx,
            "convert_mxfp8_block_h256",
            fusion_gen.quant_convert_mxfp8_block_h256_metal_fn,
            fusion_gen.quant_convert_mxfp8_block_h256_metal_msl,
            .mlx_safe,
            &outputs,
            &cases,
            .{
                .is_bank = false,
                .bank_src = .mxfp8,
                .bank_h = 256,
                .lin_src = .mxfp8,
                .lin_lay = .block,
                .group_size = 32,
                .grid = .{ k / 256, 1, 1 },
                .w = w_t,
                .sc = sc_t,
                .bi = null,
                .q = q_mut.view,
                .s = s_mut.view,
                .w_slot = comptime quant.common.bufSlot(root, "w"),
                .sc_slot = comptime quant.common.bufSlot(root, "sc"),
                .bi_slot = null,
                .q_slot = comptime quant.common.bufSlot(root, "q"),
                .s_slot = comptime quant.common.bufSlot(root, "s"),
                .p_slot = comptime quant.common.paramsSlot(root),
                .params = .{ .n_rows = n_rows, .k_dim = k, .g_mul = quant.hint8_convert.computeGroupDivMul(32), .n_groups = k / 32, .has_bias = 0 },
            },
            dispatchMut,
        );
    }

    // C. Affine-8 bf16 block H=256 (K=512, has_bias=1): kills bias-drop mutant (1 mutant).
    {
        try arena.reset();
        const n_rows: u32 = 4;
        const k: u32 = 512;
        const w_t = try arena.allocTensor(&.{ @intCast(n_rows), @intCast(k / 4) }, .uint32);
        const sc_t = try arena.allocTensor(&.{ @intCast(n_rows), @intCast(k / 32) }, .bfloat16);
        const bi_t = try arena.allocTensor(&.{ @intCast(n_rows), @intCast(k / 32) }, .bfloat16);
        for (w_t.hostSlice(u32).?) |*x| x.* = rnd.int(u32);
        for (sc_t.hostSlice(u16).?) |*x| x.* = f32ToBf16U16(0.05);
        for (bi_t.hostSlice(u16).?) |*x| x.* = f32ToBf16U16(-3.5);

        const q_ref = try harness.allocGuardedTensor(&arena, &.{ @intCast(n_rows), @intCast(k) }, .int8, false);
        const s_ref = try harness.allocGuardedTensor(&arena, &.{ @intCast(k / 256), @intCast(n_rows) }, .float32, false);
        const q_mut = try harness.allocGuardedTensor(&arena, &.{ @intCast(n_rows), @intCast(k) }, .int8, true);
        const s_mut = try harness.allocGuardedTensor(&arena, &.{ @intCast(k / 256), @intCast(n_rows) }, .float32, true);
        {
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            _ = try quant.encodeConvertLinear(ctx.dev, &ctx.pipelines, &enc, .{ .source = .affine8, .layout = .block, .w = w_t, .sc = sc_t, .bi = bi_t, .q = q_ref.view, .s = s_ref.view, .group_size = 32 });
            enc.end();
            _ = try cb.commitAndWait();
        }
        const root = quant.graphs.graph_quant_convert_affine8_bf16_block_h256.single;
        const outputs = [_]harness.OutputPair{
            .{ .name = "q", .v1 = q_ref, .v2 = q_mut },
            .{ .name = "s", .v1 = s_ref, .v2 = s_mut },
        };
        const cases = [_]harness.MutantExpectation{
            .{
                .patch = .{
                    .name = "affine8_drop_bias",
                    .site_class = .rounding,
                    .needle = "const device bfloat* bi_p = reinterpret_cast<const device bfloat*>(b.qs__op_bi);\n            sa = float(sc_p[sb]);\n            ba = (p.qs__op_has_bias != 0u) ? float(bi_p[sb]) : 0.0f;",
                    .replacement = "const device bfloat* bi_p = reinterpret_cast<const device bfloat*>(b.qs__op_bi);\n            sa = float(sc_p[sb]);\n            ba = 0.0f;",
                },
                .killed_outputs = &.{ .{ .output_idx = 0, .min_kills = 1 }, .{ .output_idx = 1, .min_kills = 1 } },
            },
        };
        try harness.runGpuMutantSuite(
            MutCtx,
            allocator,
            &ctx,
            "convert_affine8_bf16_block_h256",
            fusion_gen.quant_convert_affine8_bf16_block_h256_metal_fn,
            fusion_gen.quant_convert_affine8_bf16_block_h256_metal_msl,
            .mlx_safe,
            &outputs,
            &cases,
            .{
                .is_bank = false,
                .bank_src = .affine8,
                .bank_h = 256,
                .lin_src = .affine8,
                .lin_lay = .block,
                .group_size = 32,
                .grid = .{ k / 256, 1, 1 },
                .w = w_t,
                .sc = sc_t,
                .bi = bi_t,
                .q = q_mut.view,
                .s = s_mut.view,
                .w_slot = comptime quant.common.bufSlot(root, "w"),
                .sc_slot = comptime quant.common.bufSlot(root, "sc"),
                .bi_slot = comptime quant.common.bufSlot(root, "bi"),
                .q_slot = comptime quant.common.bufSlot(root, "q"),
                .s_slot = comptime quant.common.bufSlot(root, "s"),
                .p_slot = comptime quant.common.paramsSlot(root),
                .params = .{ .n_rows = n_rows, .k_dim = k, .g_mul = quant.hint8_convert.computeGroupDivMul(32), .n_groups = k / 32, .has_bias = 1 },
            },
            dispatchMut,
        );
    }

    // D. NVFP4 row H=128 (K=512, nseg=4, sgs_per_row=1 -> s3=3 live): kills RR==4 s3 drop mutant (1 mutant).
    {
        try arena.reset();
        const n_rows: u32 = 4;
        const k: u32 = 512;
        const w_t = try arena.allocTensor(&.{ 1, @intCast(n_rows), @intCast(k / 8) }, .uint32);
        const sc_t = try arena.allocTensor(&.{ 1, @intCast(n_rows), @intCast(k / 16) }, .uint8);
        for (w_t.hostSlice(u32).?) |*x| x.* = rnd.int(u32);
        for (sc_t.hostSlice(u8).?) |*x| x.* = randNonNanE4M3(rnd);

        const q_ref = try harness.allocGuardedTensor(&arena, &.{ 1, @intCast(n_rows), @intCast(k) }, .int8, false);
        const s_ref = try harness.allocGuardedTensor(&arena, &.{ 1, @intCast(n_rows) }, .float32, false);
        const q_mut = try harness.allocGuardedTensor(&arena, &.{ 1, @intCast(n_rows), @intCast(k) }, .int8, true);
        const s_mut = try harness.allocGuardedTensor(&arena, &.{ 1, @intCast(n_rows) }, .float32, true);
        {
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            _ = try quant.encodeConvertBank(ctx.dev, &ctx.pipelines, &enc, .{ .source = .nvfp4, .w = w_t, .sc = sc_t, .q = q_ref.view, .s = s_ref.view, .h = 128 });
            enc.end();
            _ = try cb.commitAndWait();
        }
        const root = quant.graphs.graph_quant_convert_nvfp4_row_h128.single;
        const outputs = [_]harness.OutputPair{
            .{ .name = "q", .v1 = q_ref, .v2 = q_mut },
            .{ .name = "s", .v1 = s_ref, .v2 = s_mut },
        };
        const cases = [_]harness.MutantExpectation{
            .{
                .patch = .{
                    .name = "row_h128_rr4_drop_s3",
                    .site_class = .bounds,
                    .needle = "if (s3 < nseg) eval_seg_rr4<Loader>(b, p, row, s3, lane, d0, d1, d2, d3, local_max);",
                    .replacement = "if (false && s3 < nseg) eval_seg_rr4<Loader>(b, p, row, s3, lane, d0, d1, d2, d3, local_max);",
                },
                .killed_outputs = &.{.{ .output_idx = 0, .min_kills = 1 }},
            },
        };
        try harness.runGpuMutantSuite(
            MutCtx,
            allocator,
            &ctx,
            "convert_nvfp4_row_h128",
            fusion_gen.quant_convert_nvfp4_row_h128_metal_fn,
            fusion_gen.quant_convert_nvfp4_row_h128_metal_msl,
            .mlx_safe,
            &outputs,
            &cases,
            .{
                .is_bank = true,
                .bank_src = .nvfp4,
                .bank_h = 128,
                .lin_src = .mxfp8,
                .lin_lay = .row,
                .group_size = 16,
                .grid = .{ 1, 1, 1 },
                .w = w_t,
                .sc = sc_t,
                .bi = null,
                .q = q_mut.view,
                .s = s_mut.view,
                .w_slot = comptime quant.common.bufSlot(root, "w"),
                .sc_slot = comptime quant.common.bufSlot(root, "sc"),
                .bi_slot = null,
                .q_slot = comptime quant.common.bufSlot(root, "q"),
                .s_slot = comptime quant.common.bufSlot(root, "s"),
                .p_slot = comptime quant.common.paramsSlot(root),
                .params = .{ .n_rows = n_rows, .k_dim = k, .g_mul = quant.hint8_convert.computeGroupDivMul(16), .n_groups = k / 16, .has_bias = 0 },
            },
            dispatchMut,
        );
    }

    // E. NVFP4 bank block H=256 (E=3, N=5 -> total_rows=15 > 12, grid.y=2): kills block grid-stride `* 8u -> * 4u` mutant (1 mutant).
    {
        try arena.reset();
        const e_dim: u32 = 3;
        const n_dim: u32 = 5;
        const total_rows: u32 = e_dim * n_dim;
        const k: u32 = 256;
        const w_t = try arena.allocTensor(&.{ @intCast(e_dim), @intCast(n_dim), @intCast(k / 8) }, .uint32);
        const sc_t = try arena.allocTensor(&.{ @intCast(e_dim), @intCast(n_dim), @intCast(k / 16) }, .uint8);
        for (w_t.hostSlice(u32).?) |*x| x.* = rnd.int(u32);
        for (sc_t.hostSlice(u8).?) |*x| x.* = randNonNanE4M3(rnd);

        const q_ref = try harness.allocGuardedTensor(&arena, &.{ @intCast(e_dim), @intCast(n_dim), @intCast(k) }, .int8, false);
        const s_ref = try harness.allocGuardedTensor(&arena, &.{ @intCast(e_dim), @intCast(n_dim) }, .float32, false);
        const q_mut = try harness.allocGuardedTensor(&arena, &.{ @intCast(e_dim), @intCast(n_dim), @intCast(k) }, .int8, true);
        const s_mut = try harness.allocGuardedTensor(&arena, &.{ @intCast(e_dim), @intCast(n_dim) }, .float32, true);
        {
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            _ = try quant.encodeConvertBank(ctx.dev, &ctx.pipelines, &enc, .{ .source = .nvfp4, .w = w_t, .sc = sc_t, .q = q_ref.view, .s = s_ref.view, .h = 256 });
            enc.end();
            _ = try cb.commitAndWait();
        }
        const root = quant.graphs.graph_quant_convert_nvfp4_block_h256.single;
        const outputs = [_]harness.OutputPair{
            .{ .name = "q", .v1 = q_ref, .v2 = q_mut },
            .{ .name = "s", .v1 = s_ref, .v2 = s_mut },
        };
        const m_ctx: MutCtx = .{
            .is_bank = true,
            .bank_src = .nvfp4,
            .bank_h = 256,
            .lin_src = .mxfp8,
            .lin_lay = .block,
            .group_size = 16,
            .grid = .{ 1, (total_rows + 7) / 8, 1 },
            .w = w_t,
            .sc = sc_t,
            .bi = null,
            .q = q_mut.view,
            .s = s_mut.view,
            .w_slot = comptime quant.common.bufSlot(root, "w"),
            .sc_slot = comptime quant.common.bufSlot(root, "sc"),
            .bi_slot = null,
            .q_slot = comptime quant.common.bufSlot(root, "q"),
            .s_slot = comptime quant.common.bufSlot(root, "s"),
            .p_slot = comptime quant.common.paramsSlot(root),
            .params = .{ .n_rows = total_rows, .k_dim = k, .g_mul = quant.hint8_convert.computeGroupDivMul(16), .n_groups = k / 16, .has_bias = 0 },
        };
        // Positive control: unmutated PSO writes all 15 rows bit-exact.
        const ctrl_pso = try ctx.pipelines.getOrCompile(
            ctx.dev,
            fusion_gen.quant_convert_nvfp4_block_h256_metal_msl,
            fusion_gen.quant_convert_nvfp4_block_h256_metal_fn,
            .mlx_safe,
        );
        try q_mut.resetSentinelWith(.primary);
        try s_mut.resetSentinelWith(.primary);
        try dispatchMut(&ctx, ctrl_pso, m_ctx);
        try harness.verifyAllOutputsExact(&outputs, "convert_nvfp4_block_h256_ctrl");

        // Mutant: `* 8u -> * 4u` leaves rows 12..14 unwritten while writing rows 0..11 identically.
        // Verify unique needle match, live writes on rows 0..11, exact sentinel drop on rows 12..14
        // under BOTH primary and alt sentinels, untouched guard tails, and exact parity failure.
        const src_msl = fusion_gen.quant_convert_nvfp4_block_h256_metal_msl;
        const needle = "const size_t row = size_t(QS_BLOCK_IDX_Y()) * 8u + size_t(QS_HW_WARP_ID());";
        const replacement = "const size_t row = size_t(QS_BLOCK_IDX_Y()) * 4u + size_t(QS_HW_WARP_ID());";
        const pos = std.mem.indexOf(u8, src_msl, needle) orelse return error.MutantNeedleNotFound;
        if (std.mem.indexOfPos(u8, src_msl, pos + 1, needle) != null) return error.MutantNeedleAmbiguous;
        const mutated_msl = try allocator.alloc(u8, src_msl.len - needle.len + replacement.len);
        defer allocator.free(mutated_msl);
        @memcpy(mutated_msl[0..pos], src_msl[0..pos]);
        @memcpy(mutated_msl[pos .. pos + replacement.len], replacement);
        @memcpy(mutated_msl[pos + replacement.len ..], src_msl[pos + needle.len ..]);
        const mut_pso = try ctx.pipelines.getOrCompile(
            ctx.dev,
            mutated_msl,
            fusion_gen.quant_convert_nvfp4_block_h256_metal_fn,
            .mlx_safe,
        );

        const q_ref_sl = q_ref.raw.hostSlice(i8).?;
        const s_ref_sl = s_ref.raw.hostSlice(u32).?;
        const q_mut_sl = q_mut.raw.hostSlice(i8).?;
        const s_mut_sl = s_mut.raw.hostSlice(u32).?;
        const live_rows: usize = 12;
        const tot_rows: usize = total_rows;
        const k_us: usize = k;
        for ([_]harness.SentinelKind{ .primary, .alt }) |skind| {
            try q_mut.resetSentinelWith(skind);
            try s_mut.resetSentinelWith(skind);
            try dispatchMut(&ctx, mut_pso, m_ctx);

            const q_sent: i8 = if (skind == .alt) harness.SENTINEL_I8_V2_ALT else harness.SENTINEL_I8_V2;
            const s_sent: u32 = if (skind == .alt) harness.SENTINEL_F32_BITS_V2_ALT else harness.SENTINEL_F32_BITS_V2;
            try std.testing.expectEqualSlices(i8, q_ref_sl[0 .. live_rows * k_us], q_mut_sl[0 .. live_rows * k_us]);
            try std.testing.expectEqualSlices(u32, s_ref_sl[0..live_rows], s_mut_sl[0..live_rows]);
            for (q_mut_sl[live_rows * k_us .. tot_rows * k_us]) |v| try std.testing.expectEqual(q_sent, v);
            for (s_mut_sl[live_rows..tot_rows]) |v| try std.testing.expectEqual(s_sent, v);
            for (q_mut_sl[tot_rows * k_us .. tot_rows * k_us + harness.GUARD_ELEMS]) |v| try std.testing.expectEqual(q_sent, v);
            for (s_mut_sl[tot_rows .. tot_rows + harness.GUARD_ELEMS]) |v| try std.testing.expectEqual(s_sent, v);
            if (skind == .primary) {
                try std.testing.expectError(error.PositiveControlMismatch, harness.verifyAllOutputsExact(&outputs, "bank_block_grid_stride_4"));
            }
        }
    }

    // F. Affine-8 bf16 block H=256 (K=768, g=48 non-power-of-two): kills floor vs ceil `g_mul` mutant (1 mutant).
    {
        try arena.reset();
        const n_rows: u32 = 4;
        const k: u32 = 768;
        const g: u32 = 48;
        const w_t = try arena.allocTensor(&.{ @intCast(n_rows), @intCast(k / 4) }, .uint32);
        const sc_t = try arena.allocTensor(&.{ @intCast(n_rows), @intCast(k / g) }, .bfloat16);
        const bi_t = try arena.allocTensor(&.{ @intCast(n_rows), @intCast(k / g) }, .bfloat16);
        for (w_t.hostSlice(u32).?) |*x| x.* = rnd.int(u32);
        for (sc_t.hostSlice(u16).?, 0..) |*x, i| {
            const fv: f32 = 0.02 + 0.015 * @as(f32, @floatFromInt(i % 16));
            x.* = f32ToBf16U16(fv);
        }
        for (bi_t.hostSlice(u16).?, 0..) |*x, i| {
            const fv: f32 = -2.0 + 0.35 * @as(f32, @floatFromInt(i % 16));
            x.* = f32ToBf16U16(fv);
        }

        const q_ref = try harness.allocGuardedTensor(&arena, &.{ @intCast(n_rows), @intCast(k) }, .int8, false);
        const s_ref = try harness.allocGuardedTensor(&arena, &.{ @intCast(k / 256), @intCast(n_rows) }, .float32, false);
        const q_mut = try harness.allocGuardedTensor(&arena, &.{ @intCast(n_rows), @intCast(k) }, .int8, true);
        const s_mut = try harness.allocGuardedTensor(&arena, &.{ @intCast(k / 256), @intCast(n_rows) }, .float32, true);
        {
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            _ = try quant.encodeConvertLinear(ctx.dev, &ctx.pipelines, &enc, .{ .source = .affine8, .layout = .block, .w = w_t, .sc = sc_t, .bi = bi_t, .q = q_ref.view, .s = s_ref.view, .group_size = g });
            enc.end();
            _ = try cb.commitAndWait();
        }
        const root = quant.graphs.graph_quant_convert_affine8_bf16_block_h256.single;
        const outputs = [_]harness.OutputPair{
            .{ .name = "q", .v1 = q_ref, .v2 = q_mut },
            .{ .name = "s", .v1 = s_ref, .v2 = s_mut },
        };
        const cases = [_]harness.MutantExpectation{
            .{
                .patch = .{
                    .name = "affine8_g48_floor_div_mul",
                    .site_class = .indexing,
                    .needle = "const uint gi = metal::mulhi(k0, p.qs__op_g_mul);",
                    .replacement = "const uint gi = metal::mulhi(k0, p.qs__op_g_mul - 1u);",
                },
                .killed_outputs = &.{ .{ .output_idx = 0, .min_kills = 1 }, .{ .output_idx = 1, .min_kills = 1 } },
            },
        };
        try harness.runGpuMutantSuite(
            MutCtx,
            allocator,
            &ctx,
            "convert_affine8_bf16_block_h256_g48",
            fusion_gen.quant_convert_affine8_bf16_block_h256_metal_fn,
            fusion_gen.quant_convert_affine8_bf16_block_h256_metal_msl,
            .mlx_safe,
            &outputs,
            &cases,
            .{
                .is_bank = false,
                .bank_src = .affine8,
                .bank_h = 256,
                .lin_src = .affine8,
                .lin_lay = .block,
                .group_size = g,
                .grid = .{ k / 256, 1, 1 },
                .w = w_t,
                .sc = sc_t,
                .bi = bi_t,
                .q = q_mut.view,
                .s = s_mut.view,
                .w_slot = comptime quant.common.bufSlot(root, "w"),
                .sc_slot = comptime quant.common.bufSlot(root, "sc"),
                .bi_slot = comptime quant.common.bufSlot(root, "bi"),
                .q_slot = comptime quant.common.bufSlot(root, "q"),
                .s_slot = comptime quant.common.bufSlot(root, "s"),
                .p_slot = comptime quant.common.paramsSlot(root),
                .params = .{ .n_rows = n_rows, .k_dim = k, .g_mul = quant.hint8_convert.computeGroupDivMul(g), .n_groups = k / g, .has_bias = 1 },
            },
            dispatchMut,
        );
    }

    std.debug.print("[HINT8-CONVERT] 3/3 compiled core-math GPU mutants killed (9/9): PASS\n", .{});
}

test "gpu-hint8-convert-abba: standard speed gate vs v1 convert_bank and convert_linear" {
    const allocator = std.testing.allocator;
    var ctx = try qs.Context.init(allocator);
    defer ctx.deinit();
    try harness.initSpeedGate();
    var speed_done = false;
    defer if (!speed_done) harness.unwindSpeedGate();

    var arena = try ctx.createArena(512 * 1024 * 1024);
    defer arena.deinit();

    var prng = std.Random.DefaultPrng.init(0x7480_c0a1_abba);
    const rnd = prng.random();
    var gate: harness.SpeedGate = .{};

    // 1..3: Expert bank shapes `[64, 512, 2048]` (32,768 rows x K=2048, H=256)
    const bank_cases = [_]struct {
        name: []const u8,
        src: quant.ConvertBankSource,
        g: u32,
        dt: qs.DType,
        bias: bool,
    }{
        .{ .name = "bank_nvfp4_64x512x2048", .src = .nvfp4, .g = 16, .dt = .uint8, .bias = false },
        .{ .name = "bank_mxfp8_64x512x2048", .src = .mxfp8, .g = 32, .dt = .uint8, .bias = false },
        .{ .name = "bank_a8bf16_64x512x2048", .src = .affine8, .g = 64, .dt = .bfloat16, .bias = true },
    };

    for (bank_cases) |bc| {
        try arena.reset();
        const e: u32 = 64;
        const n: u32 = 512;
        const k: u32 = 2048;
        const h: u32 = 256;
        const w_cols: u32 = if (bc.src == .nvfp4) k / 8 else k / 4;
        const sc_cols: u32 = k / bc.g;

        const w_t = try arena.allocTensor(&.{ @intCast(e), @intCast(n), @intCast(w_cols) }, .uint32);
        const sc_t = try arena.allocTensor(&.{ @intCast(e), @intCast(n), @intCast(sc_cols) }, bc.dt);
        const bi_t: ?qs.Tensor = if (bc.bias) try arena.allocTensor(&.{ @intCast(e), @intCast(n), @intCast(sc_cols) }, bc.dt) else null;
        const q_out = try arena.allocTensor(&.{ @intCast(e), @intCast(n), @intCast(k) }, .int8);
        const s_out = try arena.allocTensor(&.{ @intCast(e), @intCast(n) }, .float32);

        for (w_t.hostSlice(u32).?) |*x| x.* = if (bc.src == .mxfp8) 0x38B838B8 else rnd.int(u32);
        if (bc.dt == .uint8) {
            for (sc_t.hostSlice(u8).?) |*x| x.* = if (bc.src == .nvfp4) 0x38 else 127;
        } else {
            for (sc_t.hostSlice(u16).?) |*x| x.* = f32ToBf16U16(0.02);
            if (bi_t) |bt| for (bt.hostSlice(u16).?) |*x| {
                x.* = f32ToBf16U16(-0.5);
            };
        }

        const total_rows: u32 = e * n;
        const row_nsg: u32 = 4; // 32768 / (2048 * 4) = 4 (exact v1 rule)
        const n_tgs: u32 = (total_rows + row_nsg - 1) / row_nsg;
        const tg_threads: u32 = row_nsg * 32;

        var ins_buf: [4]qs.Tensor = undefined;
        var n_ins: usize = 0;
        ins_buf[0] = w_t;
        ins_buf[1] = sc_t;
        switch (bc.src) {
            .nvfp4 => {
                const gs_t = try arena.allocTensor(&.{16}, .float32);
                @memset(gs_t.hostSlice(f32).?, 1.0);
                const sgn_t = try arena.allocTensor(&.{@intCast(k)}, .float32);
                for (sgn_t.hostSlice(f32).?, 0..) |*sv, ki| sv.* = f64_ref.sign(ki);
                ins_buf[2] = gs_t;
                ins_buf[3] = sgn_t;
                n_ins = 4;
            },
            .mxfp8 => n_ins = 2,
            .affine8 => {
                ins_buf[2] = bi_t orelse sc_t;
                n_ins = 3;
            },
        }
        const outs = [_]qs.Tensor{ q_out, s_out };
        var v1 = try compileV1ConvertBank(allocator, &ctx, bc.src, k, h, row_nsg, bc.g, bc.dt, bc.bias, ins_buf[0..n_ins], &outs);
        defer v1.deinit(allocator);

        const v2_spec: quant.ConvertBankSpec = .{ .source = bc.src, .w = w_t, .sc = sc_t, .bi = bi_t, .q = q_out, .s = s_out, .h = h };
        const BankTimingCtx = struct {
            ctx: *qs.Context,
            v1p: *const V1Compiled,
            ins_: []const qs.Tensor,
            outs_: []const qs.Tensor,
            grid: [3]u32,
            tg: [3]u32,
            v2s: quant.ConvertBankSpec,

            fn runOld(self: *const @This(), enc: *qs.Encoder) anyerror!void {
                try qmlx.custom_kernel.dispatchPsoRw(self.ctx.dev, &self.ctx.pipelines, enc, self.v1p.pso, self.v1p.gen.shape_infos, self.ins_, self.outs_, self.grid, self.tg, null);
            }
            fn runNew(self: *const @This(), enc: *qs.Encoder) anyerror!void {
                _ = try quant.encodeConvertBank(self.ctx.dev, &self.ctx.pipelines, enc, self.v2s);
            }
        };
        const tctx: BankTimingCtx = .{
            .ctx = &ctx,
            .v1p = &v1,
            .ins_ = ins_buf[0..n_ins],
            .outs_ = &outs,
            .grid = .{ n_tgs * tg_threads, 1, 1 },
            .tg = .{ tg_threads, 1, 1 },
            .v2s = v2_spec,
        };
        const parity_bufs = [_]harness.ParityBuffer{
            harness.parityBuffer("q", q_out),
            harness.parityBuffer("s", s_out),
        };
        _ = try harness.runStandardSpeedRow(allocator, &gate, &ctx, bc.name, &tctx, BankTimingCtx.runOld, BankTimingCtx.runNew, &parity_bufs, .{});
    }

    // 4..7: Linear shapes (`[4096, 2048]` block/row, `[4096, 4096]` block/row, `[2048, 8192]` row)
    const lin_cases = [_]struct {
        name: []const u8,
        src: quant.ConvertLinearSource,
        lay: quant.ConvertLayout,
        n: u32,
        k: u32,
        g: u32,
        dt: qs.DType,
        bias: bool,
    }{
        .{ .name = "lin_mxfp8_blk_4096x2048", .src = .mxfp8, .lay = .block, .n = 4096, .k = 2048, .g = 32, .dt = .uint8, .bias = false },
        .{ .name = "lin_mxfp8_row_4096x2048", .src = .mxfp8, .lay = .row, .n = 4096, .k = 2048, .g = 32, .dt = .uint8, .bias = false },
        .{ .name = "lin_a8bf16_blk_4096x4096", .src = .affine8, .lay = .block, .n = 4096, .k = 4096, .g = 64, .dt = .bfloat16, .bias = true },
        .{ .name = "lin_a8f16_row_2048x8192", .src = .affine8, .lay = .row, .n = 2048, .k = 8192, .g = 64, .dt = .float16, .bias = true },
    };

    for (lin_cases) |lc| {
        try arena.reset();
        const w_cols: u32 = lc.k / 4;
        const sc_cols: u32 = lc.k / lc.g;
        const w_t = try arena.allocTensor(&.{ @intCast(lc.n), @intCast(w_cols) }, .uint32);
        const sc_t = try arena.allocTensor(&.{ @intCast(lc.n), @intCast(sc_cols) }, lc.dt);
        const bi_t: ?qs.Tensor = if (lc.bias) try arena.allocTensor(&.{ @intCast(lc.n), @intCast(sc_cols) }, lc.dt) else null;
        const q_out = try arena.allocTensor(&.{ @intCast(lc.n), @intCast(lc.k) }, .int8);
        const s_out = if (lc.lay == .row)
            try arena.allocTensor(&.{@intCast(lc.n)}, .float32)
        else
            try arena.allocTensor(&.{ @intCast(lc.k / 256), @intCast(lc.n) }, .float32);

        for (w_t.hostSlice(u32).?) |*x| x.* = if (lc.src == .mxfp8) 0x38B838B8 else rnd.int(u32);
        if (lc.dt == .uint8) {
            for (sc_t.hostSlice(u8).?) |*x| x.* = 127;
        } else {
            for (sc_t.hostSlice(u16).?) |*x| x.* = if (lc.dt == .bfloat16) f32ToBf16U16(0.02) else f32ToF16U16(0.02);
            if (bi_t) |bt| for (bt.hostSlice(u16).?) |*x| {
                x.* = if (lc.dt == .bfloat16) f32ToBf16U16(-0.5) else f32ToF16U16(-0.5);
            };
        }

        const row_flag: u32 = if (lc.lay == .row) 2 else 0;
        const rot_smem = (row_flag == 2 and lc.k <= 4096);
        const n_tgs: u32 = if (row_flag == 2) lc.n else (lc.n * (lc.k / 256) + 7) / 8;
        const ins_v1 = [_]qs.Tensor{ w_t, sc_t, bi_t orelse sc_t };
        const outs = [_]qs.Tensor{ q_out, s_out };
        var v1 = try compileV1ConvertLinear(allocator, &ctx, lc.src == .mxfp8, row_flag, rot_smem, lc.n, lc.k, lc.g, 256, lc.dt, lc.bias, &ins_v1, &outs);
        defer v1.deinit(allocator);

        const v2_spec: quant.ConvertLinearSpec = .{ .source = lc.src, .layout = lc.lay, .w = w_t, .sc = sc_t, .bi = bi_t, .q = q_out, .s = s_out, .group_size = lc.g };
        const LinTimingCtx = struct {
            ctx: *qs.Context,
            v1p: *const V1Compiled,
            ins_: []const qs.Tensor,
            outs_: []const qs.Tensor,
            grid: [3]u32,
            v2s: quant.ConvertLinearSpec,

            fn runOld(self: *const @This(), enc: *qs.Encoder) anyerror!void {
                try qmlx.custom_kernel.dispatchPsoRw(self.ctx.dev, &self.ctx.pipelines, enc, self.v1p.pso, self.v1p.gen.shape_infos, self.ins_, self.outs_, self.grid, .{ 256, 1, 1 }, null);
            }
            fn runNew(self: *const @This(), enc: *qs.Encoder) anyerror!void {
                _ = try quant.encodeConvertLinear(self.ctx.dev, &self.ctx.pipelines, enc, self.v2s);
            }
        };
        const tctx: LinTimingCtx = .{
            .ctx = &ctx,
            .v1p = &v1,
            .ins_ = &ins_v1,
            .outs_ = &outs,
            .grid = .{ n_tgs * 256, 1, 1 },
            .v2s = v2_spec,
        };
        const parity_bufs = [_]harness.ParityBuffer{
            harness.parityBuffer("q", q_out),
            harness.parityBuffer("s", s_out),
        };
        _ = try harness.runStandardSpeedRow(allocator, &gate, &ctx, lc.name, &tctx, LinTimingCtx.runOld, LinTimingCtx.runNew, &parity_bufs, .{});
    }

    try gate.finish(7, "hint8_convert");
    try harness.doneSpeedGate();
    speed_done = true;
}
