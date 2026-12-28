// SPDX-License-Identifier: Apache-2.0
//! GPU 0-ULP Parity, Independent f64 Oracle, Compiled GPU Mutants, AOT `rt_jit == 0` Check,
//! and Standard Speed Gate for `turbonax_nax_bf16`
//! against Apple MLX 0.33.0's own vendored affine kernels (`quickgroup_catalog.metal_units`).

const std = @import("std");
const qs = @import("quicksilver");
const catalog = @import("quickgroup_catalog");
const qs_ops = @import("quickgroup_ops_host");
const nax_bf16 = @import("turbonax_nax_bf16");
const harness = @import("gpu_gate_harness.zig");

const AffineFormat = nax_bf16.AffineFormat;
const affine_matmul = nax_bf16.affine_matmul;
const affine_dequant = nax_bf16.affine_dequant;
const embed_gather = nax_bf16.embed_gather;

fn ceilDiv(a: u32, b: u32) u32 {
    return (a + b - 1) / b;
}

fn fillDeterministicU32(dst: []u32, seed: u64) void {
    for (dst, 0..) |*slot, i| {
        slot.* = @truncate(harness.splitmix64(seed +% @as(u64, @intCast(i))));
    }
}

const OwnedGuarded = struct {
    buf: qs.Buffer,
    gt: harness.GuardedTensor,
    t: qs.Tensor,

    fn slice(self: OwnedGuarded, comptime T: type) []T {
        return self.buf.sliceAs(T, self.gt.elems).?;
    }

    fn deinit(self: *OwnedGuarded) void {
        self.buf.deinit();
    }
};

fn allocGuarded(ctx: *qs.Context, shape: []const i32, dt: qs.DType, is_v2: bool) !OwnedGuarded {
    var elems: usize = 1;
    for (shape) |d| {
        if (d < 0) return error.InvalidShape;
        elems *= @intCast(d);
    }
    const total = elems + harness.GUARD_ELEMS;
    const total_bytes = @max(@as(usize, 16), total * dt.byteSize());
    var buf = try ctx.allocBuffer(total_bytes);
    errdefer buf.deinit();
    const raw = try buf.asTensor(&.{@intCast(total)}, dt);
    var view = try qs.Tensor.initContiguous(raw.mtlBuf(), raw.byteOffset(), raw.hostPtr(), shape, dt);
    view.owner = raw.owner;
    const gt: harness.GuardedTensor = .{
        .raw = raw,
        .view = view,
        .elems = elems,
        .dtype = dt,
        .is_v2 = is_v2,
    };
    try gt.resetSentinel();
    return .{ .buf = buf, .gt = gt, .t = view };
}

fn allocInput(ctx: *qs.Context, shape: []const i32, dt: qs.DType) !OwnedGuarded {
    return allocGuarded(ctx, shape, dt, false);
}

fn assertBf16AltSentinelEqual(v1: harness.GuardedTensor, v2: harness.GuardedTensor, label: []const u8) !void {
    const a = v1.raw.hostSlice(u16).?;
    const b = v2.raw.hostSlice(u16).?;
    if (v1.elems != v2.elems) return error.GuardedShapeMismatch;
    var mis: usize = 0;
    for (0..v1.elems) |idx| {
        if (a[idx] != b[idx]) {
            if (mis < 3) {
                std.debug.print("  [ALT-MISMATCH {s}] idx={d} v1=0x{x:0>4} v2=0x{x:0>4}\n", .{ label, idx, a[idx], b[idx] });
            }
            mis += 1;
        }
    }
    if (mis != 0) return error.ParityMismatch;
    for (a[v1.elems..]) |v| {
        if (v != harness.SENTINEL_BF16_V1) return error.GuardTailCorrupted;
    }
    for (b[v2.elems..]) |v| {
        if (v != harness.SENTINEL_BF16_V2_ALT) return error.GuardTailCorrupted;
    }
}

// ── Stock MLX 0.33.0 Reference Arm (`catalog.metal_units`, `.mlx_safe`) ──

const StockSplitKAccumParams = if (@hasDecl(qs_ops.mlx_nax_gemm, "QsMlxSplitKAccumParams"))
    qs_ops.mlx_nax_gemm.QsMlxSplitKAccumParams
else
    extern struct {
        k_partitions: i32,
        partition_stride: i32,
        ldd: i32,
        M: i32,
    };

const StockKernelSpec = struct {
    unit: catalog.metal_units.UnitId,
    fn_name_buf: [128]u8 = undefined,
    fn_name_len: usize = 0,
    takes_m: bool = true,
    split_k: u32 = 1,
    grid: [3]u32,
    tg: [3]u32,

    fn fnNameZ(self: *const StockKernelSpec) [:0]const u8 {
        return self.fn_name_buf[0..self.fn_name_len :0];
    }
};

/// Stock dispatch for the kernel `stockKernelName(plan)` names. Parity cases first check that name
/// against the one written out by hand from `quantized.cpp`.
fn stockSpecForPlan(plan: affine_matmul.AffineMatmulPlan) StockKernelSpec {
    var spec: StockKernelSpec = .{
        .unit = .kg_gather_quantized_qmm_nax,
        .takes_m = true,
        .split_k = plan.split_k,
        .grid = plan.grid,
        .tg = plan.tg,
    };
    spec.fn_name_len = affine_matmul.stockKernelName(plan, &spec.fn_name_buf).len;
    switch (plan.kind) {
        .qmv_fast, .qmv_general => {
            spec.unit = .kg_gather_quantized_qmv_bf16;
            spec.takes_m = false;
        },
        .qmv_wide => spec.unit = .kg_gather_quantized_qmv_bf16,
        .qmv_nax, .qmm_tgp_bm64, .qmm_tgp_bm32 => {},
        .qmm_staged, .qmm_splitk => spec.tg = .{ 128, 1, 1 },
        .qmm_splitk_stock => spec.unit = .kg_gather_quantized_qmm,
        .qmm_dq_thin => unreachable,
    }
    return spec;
}

fn getBlockDims2d(dim0: u32, dim1: u32, max_threads: u32) [3]u32 {
    var tx: u32 = 32;
    while (tx < dim0 and tx < max_threads and tx < 256) tx *= 2;
    if (tx > dim0) tx = dim0;
    if (tx == 0) tx = 1;
    var ty: u32 = max_threads / tx;
    if (ty > dim1) ty = dim1;
    if (ty == 0) ty = 1;
    return .{ tx, ty, 1 };
}

fn encodeStockMatmulWithPso(
    enc: *qs.Encoder,
    spec: *const StockKernelSpec,
    pso: qs.Pipeline,
    accum_pso: ?qs.Pipeline,
    x: qs.Tensor,
    w_q: qs.Tensor,
    w_scales: qs.Tensor,
    w_biases: qs.Tensor,
    y_out: qs.Tensor,
    partials: ?qs.Tensor,
    m: u32,
    n: u32,
    k: u32,
) !void {
    const dst = if (spec.split_k > 1) partials.? else y_out;
    const k_i32: i32 = @intCast(k);
    const n_i32: i32 = @intCast(n);
    const m_i32: i32 = @intCast(m);
    const facts: qs.op_contract.Facts(affine_matmul.MatmulArg) = .init(.{
        .x_in = x.facts(),
        .w_q = w_q.facts(),
        .w_scales = w_scales.facts(),
        .w_biases = w_biases.facts(),
        .y_out = dst.facts(),
    });
    const v = if (spec.split_k > 1)
        try qs.op_contract.validate(&affine_matmul.MATMUL_SPLITK_CONTRACT, .metal, &facts, {})
    else
        try qs.op_contract.validate(&affine_matmul.MATMUL_BF16_CONTRACT, .metal, &facts, {});

    try enc.bindPipeline(v.ticket(), pso);
    try enc.setTensorReadOnly(w_q, 0);
    try enc.setTensorReadOnly(w_scales, 1);
    try enc.setTensorReadOnly(w_biases, 2);
    try enc.setTensorReadOnly(x, 3);
    try enc.setTensor(dst, 4);
    try enc.setValue(i32, &k_i32, 5);
    try enc.setValue(i32, &n_i32, 6);
    if (spec.takes_m) try enc.setValue(i32, &m_i32, 7);
    if (spec.split_k > 1) {
        const k_part: i32 = @intCast(k / spec.split_k);
        const p_stride: i32 = @intCast(m * n);
        try enc.setValue(i32, &k_part, 8);
        try enc.setValue(i32, &p_stride, 9);
    }
    try enc.launchThreadgroups(v.ticket(), spec.grid, spec.tg);

    if (spec.split_k > 1) {
        enc.memoryBarrierBuffers();
        const apso = accum_pso.?;
        const acc_facts: qs.op_contract.Facts(affine_matmul.SplitKAccumArg) = .init(.{
            .c_split = dst.facts(),
            .y_out = y_out.facts(),
        });
        const va = try qs.op_contract.validate(&affine_matmul.SPLITK_ACCUM_CONTRACT, .metal, &acc_facts, {});
        const ap: StockSplitKAccumParams = .{
            .k_partitions = @intCast(spec.split_k),
            .partition_stride = @intCast(m * n),
            .ldd = @intCast(n),
            .M = @intCast(m),
        };
        try enc.bindPipeline(va.ticket(), apso);
        try enc.setTensorReadOnly(dst, 0);
        try enc.setTensor(y_out, 1);
        try enc.setValue(StockSplitKAccumParams, &ap, 2);
        try enc.launchThreads(va.ticket(), .{ n, m, 1 }, getBlockDims2d(n, m, apso.max_tg_threads));
    }
}

fn compileStockMatmulPso(ctx: *qs.Context, spec: *const StockKernelSpec) !qs.Pipeline {
    const src = catalog.metal_units.get(spec.unit).source;
    return catalog.precompiled_catalog.compileUnit(&ctx.pipelines, ctx.dev, .msl, src, spec.fnNameZ(), .mlx_safe) catch |err| {
        std.debug.print("[STOCK-COMPILE-FAIL] unit={s} fn={s}: {s}\n", .{ @tagName(spec.unit), spec.fnNameZ(), qs.lastError() });
        return err;
    };
}

fn compileStockAccumPso(ctx: *qs.Context) !qs.Pipeline {
    const src = catalog.metal_units.get(.qs_mlx_nax_splitk_accum).source;
    return catalog.precompiled_catalog.compileUnit(&ctx.pipelines, ctx.dev, .msl, src, "qs_mlx_gemm_splitk_accum_bf16_f32", .mlx_safe) catch |err| {
        std.debug.print("[STOCK-ACCUM-COMPILE-FAIL]: {s}\n", .{qs.lastError()});
        return err;
    };
}

const STOCK_DEQUANT_FN_FMT = "affine_dequantize_bfloat16_t_gs_{d}_b_{d}_hgs_0";

const STOCK_DEQUANT_FN_NAMES = names: {
    @setEvalBranchQuota(100_000);
    const group_sizes = [_]u32{ 32, 64, 128 };
    const bit_widths = [_]u32{ 2, 3, 4, 5, 6, 8 };
    var out: [group_sizes.len * bit_widths.len][:0]const u8 = undefined;
    for (group_sizes, 0..) |gs, i| {
        for (bit_widths, 0..) |bits, j| {
            out[i * bit_widths.len + j] = std.fmt.comptimePrint(STOCK_DEQUANT_FN_FMT, .{ gs, bits });
        }
    }
    break :names out;
};

fn stockDequantFnName(fmt: AffineFormat, buf: *[96]u8) [:0]const u8 {
    const s = std.fmt.bufPrint(buf[0 .. buf.len - 1], STOCK_DEQUANT_FN_FMT, .{ fmt.group_size, fmt.bits }) catch unreachable;
    buf[s.len] = 0;
    return buf[0..s.len :0];
}

fn compileStockDequantPso(ctx: *qs.Context, fmt: AffineFormat) !qs.Pipeline {
    var buf: [96]u8 = undefined;
    const fn_z = stockDequantFnName(fmt, &buf);
    const src = catalog.metal_units.get(.kg_ops_dequantize_mlx).source;
    return catalog.precompiled_catalog.compileUnit(&ctx.pipelines, ctx.dev, .msl, src, fn_z, .mlx_safe) catch |err| {
        std.debug.print("[STOCK-DEQUANT-COMPILE-FAIL] fn={s}: {s}\n", .{ fn_z, qs.lastError() });
        return err;
    };
}

const StockDequantArg = enum { w_q, w_scales, w_biases, out };
const StockDequantLaunch = struct { fmt: AffineFormat, rows: u32, k: u32 };

fn stockDequantElems(_: *const qs.op_contract.Facts(StockDequantArg), p: StockDequantLaunch) qs.op_contract.Error!std.EnumArray(StockDequantArg, u64) {
    if (p.rows == 0 or p.k == 0 or p.k % p.fmt.group_size != 0) return error.InvalidShape;
    const groups = @as(u64, p.rows) * (p.k / p.fmt.group_size);
    return .init(.{
        .w_q = groups * (p.fmt.group_size * p.fmt.bits / 32),
        .w_scales = groups,
        .w_biases = groups,
        .out = @as(u64, p.rows) * p.k,
    });
}

const StockDequant = harness.RefLauncher(StockDequantArg, StockDequantLaunch, &STOCK_DEQUANT_FN_NAMES, .init(.{
    .w_q = .{ .slot = 0, .ro = true, .rank = 2, .dtype = .uint32, .metal_type = "uint32_t" },
    .w_scales = .{ .slot = 1, .ro = true, .rank = 2, .dtype = .bfloat16, .metal_type = "bfloat16_t" },
    .w_biases = .{ .slot = 2, .ro = true, .rank = 2, .dtype = .bfloat16, .metal_type = "bfloat16_t" },
    .out = .{ .slot = 3, .ro = false, .rank = 2, .dtype = .bfloat16, .metal_type = "bfloat16_t" },
}), stockDequantElems);

fn encodeStockDequantWithPso(
    enc: *qs.Encoder,
    pso: qs.Pipeline,
    fmt: AffineFormat,
    w_q: qs.Tensor,
    w_scales: qs.Tensor,
    w_biases: qs.Tensor,
    out: qs.Tensor,
    rows: u32,
    k: u32,
) !void {
    const tensors: StockDequant.Tensors = .init(.{ .w_q = w_q, .w_scales = w_scales, .w_biases = w_biases, .out = out });
    const ticket = try StockDequant.ticketForTensors(tensors, .{ .fmt = fmt, .rows = rows, .k = k });
    const pf: u32 = fmt.packFactor8();
    const nt_total: u64 = (@as(u64, rows) * @as(u64, k)) / pf;
    const gx: u32 = k / pf;
    try enc.bindPipeline(ticket, pso);
    try StockDequant.bindTensors(enc, tensors);
    if (nt_total <= std.math.maxInt(u32)) {
        const nt: u32 = @intCast(nt_total);
        const tg_x: u32 = @min(pso.max_tg_threads, nt);
        try enc.launchThreads(ticket, .{ nt, 1, 1 }, .{ tg_x, 1, 1 });
    } else {
        const tg_x: u32 = @min(pso.max_tg_threads, gx);
        try enc.launchThreads(ticket, .{ gx, rows, 1 }, .{ tg_x, 1, 1 });
    }
}

// ── Independent f64 Reference Oracle (zero shared unpack code with GPU) ──

fn unpackQValF64(w_row: []const u32, k_idx: usize, bits: u32) f64 {
    const bit_off = k_idx * @as(usize, bits);
    const wi = bit_off >> 5;
    const sh: u5 = @intCast(bit_off & 31);
    var q: u32 = w_row[wi] >> sh;
    if (@as(u32, sh) + bits > 32) {
        const rem: u5 = @intCast(32 - @as(u32, sh));
        q |= w_row[wi + 1] << rem;
    }
    q &= (@as(u32, 1) << @intCast(bits)) - 1;
    return @floatFromInt(q);
}

fn verifyMatmulF64Oracle(
    fmt: AffineFormat,
    x_bf16: []const u16,
    w_q: []const u32,
    w_s: []const u16,
    w_b: []const u16,
    y_gpu: []const u16,
    m: u32,
    n: u32,
    k: u32,
) !void {
    const w_cols: usize = fmt.packedWordsPerRow(k);
    const g_cols: usize = fmt.groupsPerRow(k);
    const gs: usize = fmt.group_size;
    const sample_m = @min(m, 4);
    const sample_n = @min(n, 32);
    for (0..sample_m) |mi| {
        const x_row = x_bf16[mi * k .. (mi + 1) * k];
        for (0..sample_n) |ni| {
            const w_row = w_q[ni * w_cols .. (ni + 1) * w_cols];
            const s_row = w_s[ni * g_cols .. (ni + 1) * g_cols];
            const b_row = w_b[ni * g_cols .. (ni + 1) * g_cols];
            var acc: f64 = 0.0;
            var abs_sum: f64 = 0.0;
            for (0..k) |ki| {
                const g = ki / gs;
                const s: f64 = @floatCast(harness.bf16BitsToF32(s_row[g]));
                const bv: f64 = @floatCast(harness.bf16BitsToF32(b_row[g]));
                const q = unpackQValF64(w_row, ki, fmt.bits);
                const w_val = q * s + bv;
                const x_val: f64 = @floatCast(harness.bf16BitsToF32(x_row[ki]));
                acc += x_val * w_val;
                abs_sum += @abs(x_val * w_val);
            }
            const got: f64 = @floatCast(harness.bf16BitsToF32(y_gpu[mi * n + ni]));
            const err = @abs(got - acc);
            // BF16 has 7-bit mantissa (~0.78% ULP); NAX kernels also round dequantized weights to bf16
            // before MMA, so cancellation over K terms admits O(sqrt(K) * bf16_eps * rms) error.
            const tol = @abs(acc) * 0.02 + abs_sum * 0.004 + 1e-3;
            if (err > tol) {
                std.debug.print(
                    "[F64-ORACLE FAIL] Q{d}-G{d} ({d}x{d}x{d}) [{d},{d}] got={d:.6} f64={d:.6} err={d:.5} tol={d:.5}\n",
                    .{ fmt.bits, fmt.group_size, m, n, k, mi, ni, got, acc, err, tol },
                );
                return error.F64OracleDivergence;
            }
        }
    }
}

// ── Parity Runner Helpers ──

const MatmulCase = struct {
    label: []const u8,
    fmt: AffineFormat,
    m: u32,
    n: u32,
    k: u32,
    /// The kernel MLX 0.33.0 runs for this call, written out by hand from `quantized.cpp`
    /// (same on M5 Max g17s and M5 Ultra g17d for every case below).
    stock: []const u8,
    check_f64: bool = false,
};

fn runMatmulParityCase(ctx: *qs.Context, tc: MatmulCase, seed: u64) !void {
    const w_cols = tc.fmt.packedWordsPerRow(tc.k);
    const g_cols = tc.fmt.groupsPerRow(tc.k);

    var x = try allocInput(ctx, &.{ @intCast(tc.m), @intCast(tc.k) }, .bfloat16);
    defer x.deinit();
    var w_q = try allocInput(ctx, &.{ @intCast(tc.n), @intCast(w_cols) }, .uint32);
    defer w_q.deinit();
    var w_s = try allocInput(ctx, &.{ @intCast(tc.n), @intCast(g_cols) }, .bfloat16);
    defer w_s.deinit();
    var w_b = try allocInput(ctx, &.{ @intCast(tc.n), @intCast(g_cols) }, .bfloat16);
    defer w_b.deinit();

    harness.fillDeterministicBf16(x.slice(u16), seed ^ 0x1111, 0.5);
    fillDeterministicU32(w_q.slice(u32), seed ^ 0x2222);
    harness.fillDeterministicBf16(w_s.slice(u16), seed ^ 0x3333, 0.02);
    harness.fillDeterministicBf16(w_b.slice(u16), seed ^ 0x4444, 0.05);

    var y_v1 = try allocGuarded(ctx, &.{ @intCast(tc.m), @intCast(tc.n) }, .bfloat16, false);
    defer y_v1.deinit();
    var y_v2 = try allocGuarded(ctx, &.{ @intCast(tc.m), @intCast(tc.n) }, .bfloat16, true);
    defer y_v2.deinit();

    const plan = try affine_matmul.planAffineMatmul(
        affine_matmul.DeviceProfile.fromDevice(&ctx.dev),
        tc.fmt,
        tc.m,
        tc.n,
        tc.k,
        x.t.byteOffset(),
        w_q.t.byteOffset(),
    );
    const stock_spec = stockSpecForPlan(plan);
    if (!std.mem.eql(u8, stock_spec.fnNameZ(), tc.stock)) {
        std.debug.print(
            "[ROUTE-MISMATCH] {s}: MLX runs {s}, plan reproduces {s} ({s})\n",
            .{ tc.label, tc.stock, stock_spec.fnNameZ(), @tagName(plan.kind) },
        );
        return error.UnexpectedScheduleKind;
    }

    var scratch_v1: ?OwnedGuarded = null;
    var scratch_v2: ?OwnedGuarded = null;
    defer if (scratch_v1) |*s| s.deinit();
    defer if (scratch_v2) |*s| s.deinit();
    if (plan.scratch_bytes > 0) {
        const sc_elems: i32 = @intCast(plan.scratch_bytes / @sizeOf(f32));
        scratch_v1 = try allocInput(ctx, &.{sc_elems}, .float32);
        scratch_v2 = try allocInput(ctx, &.{sc_elems}, .float32);
    }

    // 1. Stock MLX 0.33.0 Reference Arm
    const stock_pso = try compileStockMatmulPso(ctx, &stock_spec);
    const stock_accum_pso: ?qs.Pipeline = if (stock_spec.split_k > 1) try compileStockAccumPso(ctx) else null;
    {
        try y_v1.gt.resetSentinel();
        var cb = try ctx.beginCommandBuffer(false);
        var enc = try cb.beginCompute();
        try encodeStockMatmulWithPso(
            &enc,
            &stock_spec,
            stock_pso,
            stock_accum_pso,
            x.t,
            w_q.t,
            w_s.t,
            w_b.t,
            y_v1.t,
            if (scratch_v1) |s| s.t else null,
            tc.m,
            tc.n,
            tc.k,
        );
        enc.end();
        _ = try cb.commitAndWait();
    }

    // 2. Composable v2 Arm (primary & alt sentinels; assert rt_jit == 0)
    const jit_before = ctx.dev.runtimeCompileCount();
    {
        try y_v2.gt.resetSentinelWith(.primary);
        var cb = try ctx.beginCommandBuffer(false);
        var enc = try cb.beginCompute();
        _ = try affine_matmul.encodeAffineMatmul(&ctx.dev, &ctx.pipelines, &enc, tc.fmt, x.t, w_q.t, w_s.t, w_b.t, y_v2.t, if (scratch_v2) |s| s.t else null);
        enc.end();
        _ = try cb.commitAndWait();
        const mis = try harness.assertGuardedEqualAndUntouched(y_v1.gt, y_v2.gt, tc.label);
        if (mis != 0) {
            std.debug.print("[PARITY FAIL] {s} (Q{d}-G{d} {d}x{d}x{d} {s}): {d} mismatches\n", .{
                tc.label, tc.fmt.bits, tc.fmt.group_size, tc.m, tc.n, tc.k, @tagName(plan.kind), mis,
            });
            return error.ParityMismatch;
        }
    }
    {
        try y_v2.gt.resetSentinelWith(.alt);
        var cb = try ctx.beginCommandBuffer(false);
        var enc = try cb.beginCompute();
        _ = try affine_matmul.encodeAffineMatmul(&ctx.dev, &ctx.pipelines, &enc, tc.fmt, x.t, w_q.t, w_s.t, w_b.t, y_v2.t, if (scratch_v2) |s| s.t else null);
        enc.end();
        _ = try cb.commitAndWait();
        try assertBf16AltSentinelEqual(y_v1.gt, y_v2.gt, tc.label);
    }
    const jit_after = ctx.dev.runtimeCompileCount();
    if (jit_after != jit_before) {
        std.debug.print("[RT-JIT FAIL] {s}: runtimeCompileCount grew {d} -> {d}\n", .{ tc.label, jit_before, jit_after });
        return error.UnexpectedRuntimeJit;
    }

    if (tc.check_f64) {
        try verifyMatmulF64Oracle(tc.fmt, x.slice(u16), w_q.slice(u32), w_s.slice(u16), w_b.slice(u16), y_v2.slice(u16), tc.m, tc.n, tc.k);
    }

    std.debug.print("  [PARITY PASS] {s} (Q{d}-G{d} M={d} N={d} K={d} {s} sk={d}): 0-ULP ({d} elems)\n", .{
        tc.label, tc.fmt.bits, tc.fmt.group_size, tc.m, tc.n, tc.k, @tagName(plan.kind), plan.split_k, y_v2.gt.elems,
    });
}

fn runEmbedGatherParityCase(ctx: *qs.Context, fmt: AffineFormat, vocab: u32, m: u32, k: u32, test_oob: bool, seed: u64) !void {
    const w_cols = fmt.packedWordsPerRow(k);
    const g_cols = fmt.groupsPerRow(k);

    var toks = try allocInput(ctx, &.{@intCast(m)}, .uint32);
    defer toks.deinit();
    var w_q = try allocInput(ctx, &.{ @intCast(vocab), @intCast(w_cols) }, .uint32);
    defer w_q.deinit();
    var w_s = try allocInput(ctx, &.{ @intCast(vocab), @intCast(g_cols) }, .bfloat16);
    defer w_s.deinit();
    var w_b = try allocInput(ctx, &.{ @intCast(vocab), @intCast(g_cols) }, .bfloat16);
    defer w_b.deinit();

    const tok_s = toks.slice(u32);
    for (tok_s, 0..) |*slot, i| {
        if (i == 0) {
            slot.* = 0;
        } else if (i == 1) {
            slot.* = vocab - 1;
        } else if (i == 2 and m >= 3) {
            slot.* = vocab - 1; // duplicate boundary token
        } else if (test_oob and i == m - 1) {
            slot.* = vocab; // OOB token -> fail-safe 0
        } else {
            slot.* = @intCast(harness.splitmix64(seed +% @as(u64, @intCast(i))) % vocab);
        }
    }

    const w_q_h = w_q.slice(u32);
    const w_s_h = w_s.slice(u16);
    const w_b_h = w_b.slice(u16);
    if (vocab <= 2048) {
        fillDeterministicU32(w_q_h, seed ^ 0xA1);
        harness.fillDeterministicBf16(w_s_h, seed ^ 0xB2, 0.03);
        harness.fillDeterministicBf16(w_b_h, seed ^ 0xC3, 0.04);
    } else {
        for (tok_s) |t| {
            if (t >= vocab) continue;
            fillDeterministicU32(w_q_h[t * w_cols .. (t + 1) * w_cols], seed ^ (@as(u64, t) * 131));
            harness.fillDeterministicBf16(w_s_h[t * g_cols .. (t + 1) * g_cols], seed ^ (@as(u64, t) * 257), 0.03);
            harness.fillDeterministicBf16(w_b_h[t * g_cols .. (t + 1) * g_cols], seed ^ (@as(u64, t) * 521), 0.04);
        }
    }

    var sub_wq = try allocInput(ctx, &.{ @intCast(m), @intCast(w_cols) }, .uint32);
    defer sub_wq.deinit();
    var sub_ws = try allocInput(ctx, &.{ @intCast(m), @intCast(g_cols) }, .bfloat16);
    defer sub_ws.deinit();
    var sub_wb = try allocInput(ctx, &.{ @intCast(m), @intCast(g_cols) }, .bfloat16);
    defer sub_wb.deinit();
    const sub_wq_h = sub_wq.slice(u32);
    const sub_ws_h = sub_ws.slice(u16);
    const sub_wb_h = sub_wb.slice(u16);
    for (tok_s, 0..) |t, mi| {
        if (t < vocab) {
            @memcpy(sub_wq_h[mi * w_cols .. (mi + 1) * w_cols], w_q_h[t * w_cols .. (t + 1) * w_cols]);
            @memcpy(sub_ws_h[mi * g_cols .. (mi + 1) * g_cols], w_s_h[t * g_cols .. (t + 1) * g_cols]);
            @memcpy(sub_wb_h[mi * g_cols .. (mi + 1) * g_cols], w_b_h[t * g_cols .. (t + 1) * g_cols]);
        } else {
            @memset(sub_wq_h[mi * w_cols .. (mi + 1) * w_cols], 0);
            @memset(sub_ws_h[mi * g_cols .. (mi + 1) * g_cols], 0);
            @memset(sub_wb_h[mi * g_cols .. (mi + 1) * g_cols], 0);
        }
    }

    var out_v1 = try allocGuarded(ctx, &.{ @intCast(m), @intCast(k) }, .bfloat16, false);
    defer out_v1.deinit();
    var out_v2 = try allocGuarded(ctx, &.{ @intCast(m), @intCast(k) }, .bfloat16, true);
    defer out_v2.deinit();

    const dq_pso = try compileStockDequantPso(ctx, fmt);
    {
        try out_v1.gt.resetSentinel();
        var cb = try ctx.beginCommandBuffer(false);
        var enc = try cb.beginCompute();
        try encodeStockDequantWithPso(&enc, dq_pso, fmt, sub_wq.t, sub_ws.t, sub_wb.t, out_v1.t, m, k);
        enc.end();
        _ = try cb.commitAndWait();
    }

    const jit_before = ctx.dev.runtimeCompileCount();
    {
        try out_v2.gt.resetSentinelWith(.primary);
        var cb = try ctx.beginCommandBuffer(false);
        var enc = try cb.beginCompute();
        _ = try embed_gather.encodeAffineEmbedGather(&ctx.dev, &ctx.pipelines, &enc, fmt, toks.t, w_q.t, w_s.t, w_b.t, out_v2.t);
        enc.end();
        _ = try cb.commitAndWait();
        const mis = try harness.assertGuardedEqualAndUntouched(out_v1.gt, out_v2.gt, "embed_gather");
        if (mis != 0) return error.ParityMismatch;
    }
    {
        try out_v2.gt.resetSentinelWith(.alt);
        var cb = try ctx.beginCommandBuffer(false);
        var enc = try cb.beginCompute();
        _ = try embed_gather.encodeAffineEmbedGather(&ctx.dev, &ctx.pipelines, &enc, fmt, toks.t, w_q.t, w_s.t, w_b.t, out_v2.t);
        enc.end();
        _ = try cb.commitAndWait();
        try assertBf16AltSentinelEqual(out_v1.gt, out_v2.gt, "embed_gather");
    }
    if (ctx.dev.runtimeCompileCount() != jit_before) return error.UnexpectedRuntimeJit;

    // Independent f64 oracle on gathered rows
    const got_h = out_v2.slice(u16);
    for (tok_s, 0..) |t, mi| {
        for (0..@min(k, 128)) |ki| {
            const got_f: f64 = @floatCast(harness.bf16BitsToF32(got_h[mi * k + ki]));
            if (t >= vocab) {
                try std.testing.expectEqual(@as(u16, 0), got_h[mi * k + ki]);
                continue;
            }
            const g = ki / fmt.group_size;
            const s: f64 = @floatCast(harness.bf16BitsToF32(w_s_h[t * g_cols + g]));
            const bv: f64 = @floatCast(harness.bf16BitsToF32(w_b_h[t * g_cols + g]));
            const q = unpackQValF64(w_q_h[t * w_cols .. (t + 1) * w_cols], ki, fmt.bits);
            const want = q * s + bv;
            if (@abs(got_f - want) > 0.02 * (@abs(want) + 1.0)) return error.F64OracleDivergence;
        }
    }

    std.debug.print("  [EMBED PARITY PASS] Q{d}-G{d} V={d} M={d} K={d} oob={any}: 0-ULP ({d} elems)\n", .{
        fmt.bits, fmt.group_size, vocab, m, k, test_oob, out_v2.gt.elems,
    });
}

// ── Compiled GPU Source Mutants (MlxAffineEmbedGatherCore: Q8-G64 + Q6-G64) ──

fn runCoreMutants(allocator: std.mem.Allocator, ctx: *qs.Context) !void {
    const q8_g64: AffineFormat = .{ .bits = 8, .group_size = 64 };
    const q6_g64: AffineFormat = .{ .bits = 6, .group_size = 64 };

    const runEmbedMutant = struct {
        fn go(
            alloc: std.mem.Allocator,
            c: *qs.Context,
            label: []const u8,
            fmt: AffineFormat,
            patch: harness.MutantPatch,
        ) !void {
            const vocab: u32 = 256;
            const m: u32 = 8;
            const k: u32 = 256;
            const w_cols = fmt.packedWordsPerRow(k);
            const g_cols = fmt.groupsPerRow(k);
            var toks = try allocInput(c, &.{@intCast(m)}, .uint32);
            defer toks.deinit();
            var w_q = try allocInput(c, &.{ @intCast(vocab), @intCast(w_cols) }, .uint32);
            defer w_q.deinit();
            var w_s = try allocInput(c, &.{ @intCast(vocab), @intCast(g_cols) }, .bfloat16);
            defer w_s.deinit();
            var w_b = try allocInput(c, &.{ @intCast(vocab), @intCast(g_cols) }, .bfloat16);
            defer w_b.deinit();
            for (toks.slice(u32), 0..) |*slot, i| slot.* = @intCast((i * 19 + 3) % vocab);
            fillDeterministicU32(w_q.slice(u32), 0x601);
            harness.fillDeterministicBf16(w_s.slice(u16), 0x602, 0.03);
            harness.fillDeterministicBf16(w_b.slice(u16), 0x603, 0.05);

            var sub_wq = try allocInput(c, &.{ @intCast(m), @intCast(w_cols) }, .uint32);
            defer sub_wq.deinit();
            var sub_ws = try allocInput(c, &.{ @intCast(m), @intCast(g_cols) }, .bfloat16);
            defer sub_ws.deinit();
            var sub_wb = try allocInput(c, &.{ @intCast(m), @intCast(g_cols) }, .bfloat16);
            defer sub_wb.deinit();
            for (toks.slice(u32), 0..) |t, mi| {
                @memcpy(sub_wq.slice(u32)[mi * w_cols .. (mi + 1) * w_cols], w_q.slice(u32)[t * w_cols .. (t + 1) * w_cols]);
                @memcpy(sub_ws.slice(u16)[mi * g_cols .. (mi + 1) * g_cols], w_s.slice(u16)[t * g_cols .. (t + 1) * g_cols]);
                @memcpy(sub_wb.slice(u16)[mi * g_cols .. (mi + 1) * g_cols], w_b.slice(u16)[t * g_cols .. (t + 1) * g_cols]);
            }

            var o1 = try allocGuarded(c, &.{ @intCast(m), @intCast(k) }, .bfloat16, false);
            defer o1.deinit();
            var o2 = try allocGuarded(c, &.{ @intCast(m), @intCast(k) }, .bfloat16, true);
            defer o2.deinit();
            const dq_pso = try compileStockDequantPso(c, fmt);
            try o1.gt.resetSentinel();
            {
                var cb = try c.beginCommandBuffer(false);
                var enc = try cb.beginCompute();
                try encodeStockDequantWithPso(&enc, dq_pso, fmt, sub_wq.t, sub_ws.t, sub_wb.t, o1.t, m, k);
                enc.end();
                _ = try cb.commitAndWait();
            }

            const Ctx = struct { fmt: AffineFormat, toks: qs.Tensor, w_q: qs.Tensor, w_s: qs.Tensor, w_b: qs.Tensor, out: qs.Tensor };
            const dispatch = struct {
                fn run(cx: *qs.Context, pso: qs.Pipeline, u: Ctx) !void {
                    var cb = try cx.beginCommandBuffer(false);
                    var enc = try cb.beginCompute();
                    _ = try embed_gather.encodeAffineEmbedGatherWithPso(&enc, pso, u.fmt, u.toks, u.w_q, u.w_s, u.w_b, u.out);
                    enc.end();
                    _ = try cb.commitAndWait();
                }
            }.run;
            const bundle = try embed_gather.bundleForFormat(fmt);
            const outputs = [_]harness.OutputPair{.{ .name = "out", .v1 = o1.gt, .v2 = o2.gt }};
            try harness.runGpuMutantSuite(
                Ctx,
                alloc,
                c,
                label,
                bundle.fn_name_z,
                bundle.msl_source.?,
                bundle.math_mode,
                &outputs,
                &.{.{
                    .patch = patch,
                    .killed_outputs = &.{.{ .output_idx = 0, .min_kills = 1 }},
                }},
                .{ .fmt = fmt, .toks = toks.t, .w_q = w_q.t, .w_s = w_s.t, .w_b = w_b.t, .out = o2.t },
                dispatch,
            );
            std.debug.print("  [MUTANT PASS] {s} killed\n", .{label});
        }
    }.go;

    // 1. MlxAffineEmbedGatherCore Q8-G64 (4-byte uint32 unpack branch)
    try runEmbedMutant(allocator, ctx, "nax_bf16_embed_gather_core_q8_g64", q8_g64, .{
        .name = "embed_gather_q8_bias_sign",
        .site_class = .sign_or_scale,
        .needle = "out[0] = scale * d.x + bias;",
        .replacement = "out[0] = scale * d.x - bias;",
    });

    // 2. MlxAffineEmbedGatherCore Q6-G64 (3-byte 4-value unpack branch)
    try runEmbedMutant(allocator, ctx, "nax_bf16_embed_gather_core_q6_g64", q6_g64, .{
        .name = "embed_gather_q6_bias_sign",
        .site_class = .sign_or_scale,
        .needle = "out[0] = (b0 & 0x3fu) * scale + bias;",
        .replacement = "out[0] = (b0 & 0x3fu) * scale - bias;",
    });

    // 3. MlxAffineDequantCore Q8-G64 (16-elem uint4 unpack branch)
    {
        const n: u32 = 32;
        const k: u32 = 2048;
        var w_q = try allocInput(ctx, &.{ @intCast(n), @intCast(q8_g64.packedWordsPerRow(k)) }, .uint32);
        defer w_q.deinit();
        var w_s = try allocInput(ctx, &.{ @intCast(n), @intCast(q8_g64.groupsPerRow(k)) }, .bfloat16);
        defer w_s.deinit();
        var w_b = try allocInput(ctx, &.{ @intCast(n), @intCast(q8_g64.groupsPerRow(k)) }, .bfloat16);
        defer w_b.deinit();
        fillDeterministicU32(w_q.slice(u32), 0x8901);
        harness.fillDeterministicBf16(w_s.slice(u16), 0x8902, 0.02);
        harness.fillDeterministicBf16(w_b.slice(u16), 0x8903, 0.05);

        var o1 = try allocGuarded(ctx, &.{ @intCast(n), @intCast(k) }, .bfloat16, false);
        defer o1.deinit();
        var o2 = try allocGuarded(ctx, &.{ @intCast(n), @intCast(k) }, .bfloat16, true);
        defer o2.deinit();

        const dq_pso = try compileStockDequantPso(ctx, q8_g64);
        {
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            try encodeStockDequantWithPso(&enc, dq_pso, q8_g64, w_q.t, w_s.t, w_b.t, o1.t, n, k);
            enc.end();
            _ = try cb.commitAndWait();
        }

        const Ctx = struct { fmt: AffineFormat, w_q: qs.Tensor, w_s: qs.Tensor, w_b: qs.Tensor, out: qs.Tensor };
        const dispatch = struct {
            fn run(cx: *qs.Context, pso: qs.Pipeline, u: Ctx) !void {
                var cb = try cx.beginCommandBuffer(false);
                var enc = try cb.beginCompute();
                _ = try affine_dequant.encodeAffineDequantWithPso(&enc, pso, u.fmt, u.w_q, u.w_s, u.w_b, u.out);
                enc.end();
                _ = try cb.commitAndWait();
            }
        }.run;
        const bundle = try affine_dequant.bundleForFormat(q8_g64);
        const outputs = [_]harness.OutputPair{.{ .name = "out", .v1 = o1.gt, .v2 = o2.gt }};
        try harness.runGpuMutantSuite(
            Ctx,
            allocator,
            ctx,
            "nax_bf16_affine_dequant_core_q8_g64",
            bundle.fn_name_z,
            bundle.msl_source.?,
            bundle.math_mode,
            &outputs,
            &.{.{
                .patch = .{
                    .name = "affine_dequant_q8_bias_sign",
                    .site_class = .sign_or_scale,
                    .needle = "scale * d0.x + bias,",
                    .replacement = "scale * d0.x - bias,",
                },
                .killed_outputs = &.{.{ .output_idx = 0, .min_kills = 1 }},
            }},
            .{ .fmt = q8_g64, .w_q = w_q.t, .w_s = w_s.t, .w_b = w_b.t, .out = o2.t },
            dispatch,
        );
        std.debug.print("  [MUTANT PASS] nax_bf16_affine_dequant_core_q8_g64 killed\n", .{});
    }
}

fn runDqThinParityCase(ctx: *qs.Context, label: []const u8, fmt: AffineFormat, m: u32, n: u32, k: u32, seed: u64) !void {
    const w_cols = fmt.packedWordsPerRow(k);
    const g_cols = fmt.groupsPerRow(k);

    var x = try allocInput(ctx, &.{ @intCast(m), @intCast(k) }, .bfloat16);
    defer x.deinit();
    var w_q = try allocInput(ctx, &.{ @intCast(n), @intCast(w_cols) }, .uint32);
    defer w_q.deinit();
    var w_s = try allocInput(ctx, &.{ @intCast(n), @intCast(g_cols) }, .bfloat16);
    defer w_s.deinit();
    var w_b = try allocInput(ctx, &.{ @intCast(n), @intCast(g_cols) }, .bfloat16);
    defer w_b.deinit();

    harness.fillDeterministicBf16(x.slice(u16), seed ^ 0x1111, 0.5);
    fillDeterministicU32(w_q.slice(u32), seed ^ 0x2222);
    harness.fillDeterministicBf16(w_s.slice(u16), seed ^ 0x3333, 0.02);
    harness.fillDeterministicBf16(w_b.slice(u16), seed ^ 0x4444, 0.05);

    var dq_ref = try allocGuarded(ctx, &.{ @intCast(n), @intCast(k) }, .bfloat16, false);
    defer dq_ref.deinit();
    var sc_f32 = try allocGuarded(ctx, &.{@intCast((@as(usize, n) * @as(usize, k) + 1) / 2)}, .float32, true);
    defer sc_f32.deinit();
    var y_v1 = try allocGuarded(ctx, &.{ @intCast(m), @intCast(n) }, .bfloat16, false);
    defer y_v1.deinit();
    var y_v2 = try allocGuarded(ctx, &.{ @intCast(m), @intCast(n) }, .bfloat16, true);
    defer y_v2.deinit();

    // Reference arm: Stock MLX affine_dequantize + Stock MLX thin NAX BF16 GEMM (`prefillDqGemm`)
    const dq_pso = try compileStockDequantPso(ctx, fmt);
    {
        var cb = try ctx.beginCommandBuffer(false);
        var enc = try cb.beginCompute();
        try encodeStockDequantWithPso(&enc, dq_pso, fmt, w_q.t, w_s.t, w_b.t, dq_ref.t, n, k);
        enc.memoryBarrierBuffers();
        try qs_ops.mlx_nax_gemm.bf16GemmMlxNax(ctx.dev, &ctx.pipelines, &enc, x.t, dq_ref.t, y_v1.t, null, true, .mlx);
        enc.end();
        _ = try cb.commitAndWait();
    }

    // Production arm: `affine_matmul.encodeAffineMatmul` selecting `.qmm_dq_thin` with `rt_jit == 0`
    const jit_before = ctx.dev.runtimeCompileCount();
    var plan: affine_matmul.AffineMatmulPlan = undefined;
    {
        var cb = try ctx.beginCommandBuffer(false);
        var enc = try cb.beginCompute();
        plan = try affine_matmul.encodeAffineMatmul(&ctx.dev, &ctx.pipelines, &enc, fmt, x.t, w_q.t, w_s.t, w_b.t, y_v2.t, sc_f32.t);
        enc.end();
        _ = try cb.commitAndWait();
    }
    const jit_after = ctx.dev.runtimeCompileCount();
    if (plan.kind != .qmm_dq_thin) return error.UnexpectedScheduleKind;
    if (jit_after != jit_before) return error.UnexpectedRuntimeJit;

    const mis = try harness.assertGuardedEqualAndUntouched(y_v1.gt, y_v2.gt, label);
    if (mis != 0) return error.ParityMismatch;
    try verifyMatmulF64Oracle(fmt, x.slice(u16), w_q.slice(u32), w_s.slice(u16), w_b.slice(u16), y_v2.slice(u16), m, n, k);
    std.debug.print("  [DQ-THIN PARITY OK] {s}: 0-ULP vs stock prefillDqGemm, f64=OK, rt_jit=0\n", .{label});
}

// ── Standard Per-Row Speed Gate (microbench_core via gpu_gate_harness.zig) ──

const GateMatmulRow = struct {
    row_line: u32,
    name: []const u8,
    fmt: AffineFormat,
    m: u32,
    n: u32,
    k: u32,
    calls: f64,
};

fn runGateMatmulRow(allocator: std.mem.Allocator, ctx: *qs.Context, row: GateMatmulRow, gate: *harness.SpeedGate, seed: u64) !void {
    const w_cols = row.fmt.packedWordsPerRow(row.k);
    const g_cols = row.fmt.groupsPerRow(row.k);

    var x = try allocInput(ctx, &.{ @intCast(row.m), @intCast(row.k) }, .bfloat16);
    defer x.deinit();
    var w_q = try allocInput(ctx, &.{ @intCast(row.n), @intCast(w_cols) }, .uint32);
    defer w_q.deinit();
    var w_s = try allocInput(ctx, &.{ @intCast(row.n), @intCast(g_cols) }, .bfloat16);
    defer w_s.deinit();
    var w_b = try allocInput(ctx, &.{ @intCast(row.n), @intCast(g_cols) }, .bfloat16);
    defer w_b.deinit();
    harness.fillDeterministicBf16(x.slice(u16), seed ^ 0x11, 0.5);
    fillDeterministicU32(w_q.slice(u32), seed ^ 0x22);
    harness.fillDeterministicBf16(w_s.slice(u16), seed ^ 0x33, 0.02);
    harness.fillDeterministicBf16(w_b.slice(u16), seed ^ 0x44, 0.05);

    var y1 = try allocGuarded(ctx, &.{ @intCast(row.m), @intCast(row.n) }, .bfloat16, false);
    defer y1.deinit();
    var y2 = try allocGuarded(ctx, &.{ @intCast(row.m), @intCast(row.n) }, .bfloat16, true);
    defer y2.deinit();

    const plan = try affine_matmul.planAffineMatmul(
        affine_matmul.DeviceProfile.fromDevice(&ctx.dev),
        row.fmt,
        row.m,
        row.n,
        row.k,
        0,
        0,
    );
    var sc1: ?OwnedGuarded = null;
    var sc2: ?OwnedGuarded = null;
    defer if (sc1) |*s| s.deinit();
    defer if (sc2) |*s| s.deinit();
    if (plan.scratch_bytes > 0) {
        const sc_elems: i32 = @intCast(plan.scratch_bytes / @sizeOf(f32));
        sc1 = try allocInput(ctx, &.{sc_elems}, .float32);
        sc2 = try allocInput(ctx, &.{sc_elems}, .float32);
    }

    const stock_spec = stockSpecForPlan(plan);
    const stock_pso = try compileStockMatmulPso(ctx, &stock_spec);
    const stock_acc: ?qs.Pipeline = if (stock_spec.split_k > 1) try compileStockAccumPso(ctx) else null;
    const v2_pso = try ctx.pipelines.getOrCompileBundle(ctx.dev, plan.bundle);
    const v2_acc: ?qs.Pipeline = if (plan.accum_bundle) |ab| try ctx.pipelines.getOrCompileBundle(ctx.dev, ab) else null;

    // 0-ULP parity first
    try y1.gt.resetSentinel();
    try y2.gt.resetSentinel();
    {
        var cb = try ctx.beginCommandBuffer(false);
        var enc = try cb.beginCompute();
        try encodeStockMatmulWithPso(&enc, &stock_spec, stock_pso, stock_acc, x.t, w_q.t, w_s.t, w_b.t, y1.t, if (sc1) |s| s.t else null, row.m, row.n, row.k);
        enc.end();
        _ = try cb.commitAndWait();
    }
    {
        var cb = try ctx.beginCommandBuffer(false);
        var enc = try cb.beginCompute();
        try affine_matmul.encodeAffineMatmulWithPlanAndPso(&enc, plan, v2_pso, v2_acc, x.t, w_q.t, w_s.t, w_b.t, y2.t, if (sc2) |s| s.t else null);
        enc.end();
        _ = try cb.commitAndWait();
    }
    const mis = try harness.assertGuardedEqualAndUntouched(y1.gt, y2.gt, row.name);
    if (mis != 0) return error.ParityMismatch;

    const MatmulTimingCtx = struct {
        spec: *const StockKernelSpec,
        stock_pso: qs.Pipeline,
        stock_acc: ?qs.Pipeline,
        plan: affine_matmul.AffineMatmulPlan,
        v2_pso: qs.Pipeline,
        v2_acc: ?qs.Pipeline,
        x: qs.Tensor,
        wq: qs.Tensor,
        ws: qs.Tensor,
        wb: qs.Tensor,
        y: qs.Tensor,
        sc: ?qs.Tensor,
        m: u32,
        n: u32,
        k: u32,

        fn runOld(self: *const @This(), enc: *qs.Encoder) anyerror!void {
            try encodeStockMatmulWithPso(enc, self.spec, self.stock_pso, self.stock_acc, self.x, self.wq, self.ws, self.wb, self.y, self.sc, self.m, self.n, self.k);
        }
        fn runNew(self: *const @This(), enc: *qs.Encoder) anyerror!void {
            try affine_matmul.encodeAffineMatmulWithPlanAndPso(enc, self.plan, self.v2_pso, self.v2_acc, self.x, self.wq, self.ws, self.wb, self.y, self.sc);
        }
    };
    const tctx: MatmulTimingCtx = .{
        .spec = &stock_spec,
        .stock_pso = stock_pso,
        .stock_acc = stock_acc,
        .plan = plan,
        .v2_pso = v2_pso,
        .v2_acc = v2_acc,
        .x = x.t,
        .wq = w_q.t,
        .ws = w_s.t,
        .wb = w_b.t,
        .y = y2.t,
        .sc = if (sc2) |s| s.t else null,
        .m = row.m,
        .n = row.n,
        .k = row.k,
    };
    const parity_bufs = [_]harness.ParityBuffer{harness.parityBuffer("y", y2.t)};
    _ = try harness.runStandardSpeedRow(allocator, gate, ctx, row.name, &tctx, MatmulTimingCtx.runOld, MatmulTimingCtx.runNew, &parity_bufs, .{});
}

fn runGateEmbedRow(allocator: std.mem.Allocator, ctx: *qs.Context, name: []const u8, fmt: AffineFormat, vocab: u32, m: u32, k: u32, gate: *harness.SpeedGate, seed: u64) !void {
    const w_cols = fmt.packedWordsPerRow(k);
    const g_cols = fmt.groupsPerRow(k);

    var toks = try allocInput(ctx, &.{@intCast(m)}, .uint32);
    defer toks.deinit();
    var w_q = try allocInput(ctx, &.{ @intCast(vocab), @intCast(w_cols) }, .uint32);
    defer w_q.deinit();
    var w_s = try allocInput(ctx, &.{ @intCast(vocab), @intCast(g_cols) }, .bfloat16);
    defer w_s.deinit();
    var w_b = try allocInput(ctx, &.{ @intCast(vocab), @intCast(g_cols) }, .bfloat16);
    defer w_b.deinit();
    var sub_wq = try allocInput(ctx, &.{ @intCast(m), @intCast(w_cols) }, .uint32);
    defer sub_wq.deinit();
    var sub_ws = try allocInput(ctx, &.{ @intCast(m), @intCast(g_cols) }, .bfloat16);
    defer sub_ws.deinit();
    var sub_wb = try allocInput(ctx, &.{ @intCast(m), @intCast(g_cols) }, .bfloat16);
    defer sub_wb.deinit();

    const tok_s = toks.slice(u32);
    for (tok_s, 0..) |*slot, i| {
        const t: u32 = @intCast(harness.splitmix64(seed +% @as(u64, @intCast(i))) % vocab);
        slot.* = t;
        fillDeterministicU32(w_q.slice(u32)[t * w_cols .. (t + 1) * w_cols], seed ^ (@as(u64, t) * 31));
        harness.fillDeterministicBf16(w_s.slice(u16)[t * g_cols .. (t + 1) * g_cols], seed ^ (@as(u64, t) * 59), 0.03);
        harness.fillDeterministicBf16(w_b.slice(u16)[t * g_cols .. (t + 1) * g_cols], seed ^ (@as(u64, t) * 97), 0.04);
        @memcpy(sub_wq.slice(u32)[i * w_cols .. (i + 1) * w_cols], w_q.slice(u32)[t * w_cols .. (t + 1) * w_cols]);
        @memcpy(sub_ws.slice(u16)[i * g_cols .. (i + 1) * g_cols], w_s.slice(u16)[t * g_cols .. (t + 1) * g_cols]);
        @memcpy(sub_wb.slice(u16)[i * g_cols .. (i + 1) * g_cols], w_b.slice(u16)[t * g_cols .. (t + 1) * g_cols]);
    }

    var o1 = try allocGuarded(ctx, &.{ @intCast(m), @intCast(k) }, .bfloat16, false);
    defer o1.deinit();
    var o2 = try allocGuarded(ctx, &.{ @intCast(m), @intCast(k) }, .bfloat16, true);
    defer o2.deinit();

    const dq_pso = try compileStockDequantPso(ctx, fmt);
    const emb_bundle = try embed_gather.bundleForFormat(fmt);
    const v2_pso = try ctx.pipelines.getOrCompileBundle(ctx.dev, emb_bundle);

    // 0-ULP parity check first
    try o1.gt.resetSentinel();
    try o2.gt.resetSentinel();
    {
        var cb = try ctx.beginCommandBuffer(false);
        var enc = try cb.beginCompute();
        try encodeStockDequantWithPso(&enc, dq_pso, fmt, sub_wq.t, sub_ws.t, sub_wb.t, o1.t, m, k);
        enc.end();
        _ = try cb.commitAndWait();
    }
    {
        var cb = try ctx.beginCommandBuffer(false);
        var enc = try cb.beginCompute();
        _ = try embed_gather.encodeAffineEmbedGatherWithPso(&enc, v2_pso, fmt, toks.t, w_q.t, w_s.t, w_b.t, o2.t);
        enc.end();
        _ = try cb.commitAndWait();
    }
    const mis = try harness.assertGuardedEqualAndUntouched(o1.gt, o2.gt, name);
    if (mis != 0) return error.ParityMismatch;

    const EmbedTimingCtx = struct {
        dq_pso: qs.Pipeline,
        v2_pso: qs.Pipeline,
        fmt: AffineFormat,
        toks: qs.Tensor,
        sub_wq: qs.Tensor,
        sub_ws: qs.Tensor,
        sub_wb: qs.Tensor,
        wq: qs.Tensor,
        ws: qs.Tensor,
        wb: qs.Tensor,
        out: qs.Tensor,
        m: u32,
        k: u32,

        fn runOld(self: *const @This(), enc: *qs.Encoder) anyerror!void {
            try encodeStockDequantWithPso(enc, self.dq_pso, self.fmt, self.sub_wq, self.sub_ws, self.sub_wb, self.out, self.m, self.k);
        }
        fn runNew(self: *const @This(), enc: *qs.Encoder) anyerror!void {
            _ = try embed_gather.encodeAffineEmbedGatherWithPso(enc, self.v2_pso, self.fmt, self.toks, self.wq, self.ws, self.wb, self.out);
        }
    };
    const tctx: EmbedTimingCtx = .{
        .dq_pso = dq_pso,
        .v2_pso = v2_pso,
        .fmt = fmt,
        .toks = toks.t,
        .sub_wq = sub_wq.t,
        .sub_ws = sub_ws.t,
        .sub_wb = sub_wb.t,
        .wq = w_q.t,
        .ws = w_s.t,
        .wb = w_b.t,
        .out = o2.t,
        .m = m,
        .k = k,
    };
    const parity_bufs = [_]harness.ParityBuffer{harness.parityBuffer("out", o2.t)};
    _ = try harness.runStandardSpeedRow(allocator, gate, ctx, name, &tctx, EmbedTimingCtx.runOld, EmbedTimingCtx.runNew, &parity_bufs, .{});
}

// ============================================================================
// GPU Test Entry Points
// ============================================================================

test "gpu-nax-bf16-affine-parity: 0-ULP vs MLX 0.33.0, f64 oracle, rt_jit==0, and embed GPU mutants" {
    const allocator = std.testing.allocator;
    var ctx = try qs.Context.init(allocator);
    defer ctx.deinit();
    if (!ctx.dev.info.supportsNax()) return error.SkipZigTest;

    // Precompile ALL served bundles upfront so every parity dispatch runs with rt_jit == 0.
    for (nax_bf16.allServedBundles()) |b| {
        _ = ctx.pipelines.getOrCompileBundle(ctx.dev, b) catch |err| {
            std.debug.print("[V2-BUNDLE-COMPILE-FAIL] fn={s}: {s}\n", .{ b.fn_name_z, qs.lastError() });
            return err;
        };
    }

    const q8_g64: AffineFormat = .{ .bits = 8, .group_size = 64 };
    const q8_g128: AffineFormat = .{ .bits = 8, .group_size = 128 };
    const q6_g64: AffineFormat = .{ .bits = 6, .group_size = 64 };
    const q4_g32: AffineFormat = .{ .bits = 4, .group_size = 32 };

    const matmul_cases = [_]MatmulCase{
        // Q8-G64 across every schedule & oQ4e shape boundary
        .{ .label = "q8_g64_m1_fast_4096x2048", .fmt = q8_g64, .m = 1, .n = 4096, .k = 2048, .stock = "affine_qmv_fast_bfloat16_t_gs_64_b_8_hgs_0_batch_0_pr_0_r_4", .check_f64 = true },
        .{ .label = "q8_g64_m1_fast_n32", .fmt = q8_g64, .m = 1, .n = 32, .k = 2048, .stock = "affine_qmv_fast_bfloat16_t_gs_64_b_8_hgs_0_batch_0_pr_0_r_4" },
        .{ .label = "q8_g64_m1_fast_n4", .fmt = q8_g64, .m = 1, .n = 4, .k = 2048, .stock = "affine_qmv_fast_bfloat16_t_gs_64_b_8_hgs_0_batch_0_pr_1_r_4" },
        .{ .label = "q8_g64_m1_fast_n1", .fmt = q8_g64, .m = 1, .n = 1, .k = 2048, .stock = "affine_qmv_fast_bfloat16_t_gs_64_b_8_hgs_0_batch_0_pr_1_r_4" },
        .{ .label = "q8_g64_m2_wide", .fmt = q8_g64, .m = 2, .n = 2048, .k = 2048, .stock = "affine_qmv_wide_bfloat16_t_gs_64_b_8_hgs_0_nv_2_kl_8_batch_0" },
        .{ .label = "q8_g64_m3_wide", .fmt = q8_g64, .m = 3, .n = 2048, .k = 2048, .stock = "affine_qmv_wide_bfloat16_t_gs_64_b_8_hgs_0_nv_3_kl_8_batch_0" },
        .{ .label = "q8_g64_m4_wide", .fmt = q8_g64, .m = 4, .n = 2048, .k = 2048, .stock = "affine_qmv_wide_bfloat16_t_gs_64_b_8_hgs_0_nv_4_kl_8_batch_0", .check_f64 = true },
        .{ .label = "q8_g64_m5_wide", .fmt = q8_g64, .m = 5, .n = 2048, .k = 2048, .stock = "affine_qmv_wide_bfloat16_t_gs_64_b_8_hgs_0_nv_5_kl_8_batch_0" },
        .{ .label = "q8_g64_m6_wide_n64", .fmt = q8_g64, .m = 6, .n = 64, .k = 2048, .stock = "affine_qmv_wide_bfloat16_t_gs_64_b_8_hgs_0_nv_6_kl_8_batch_0" },
        .{ .label = "q8_g64_m7_wide_n64", .fmt = q8_g64, .m = 7, .n = 64, .k = 2048, .stock = "affine_qmv_wide_bfloat16_t_gs_64_b_8_hgs_0_nv_7_kl_8_batch_0" },
        .{ .label = "q8_g64_m8_wide_n64", .fmt = q8_g64, .m = 8, .n = 64, .k = 2048, .stock = "affine_qmv_wide_bfloat16_t_gs_64_b_8_hgs_0_nv_8_kl_8_batch_0" },
        .{ .label = "q8_g64_m6_nax", .fmt = q8_g64, .m = 6, .n = 2048, .k = 2048, .stock = "affine_qmv_nax_bfloat16_t_gs_64_b_8_hgs_0_wk_8_bn_32" },
        .{ .label = "q8_g64_m8_nax", .fmt = q8_g64, .m = 8, .n = 2048, .k = 2048, .stock = "affine_qmv_nax_bfloat16_t_gs_64_b_8_hgs_0_wk_8_bn_32", .check_f64 = true },
        .{ .label = "q8_g64_m16_nax", .fmt = q8_g64, .m = 16, .n = 2048, .k = 2048, .stock = "affine_qmv_nax_bfloat16_t_gs_64_b_8_hgs_0_wk_8_bn_32" },
        .{ .label = "q8_g64_m64_nax_splitk", .fmt = q8_g64, .m = 64, .n = 512, .k = 2048, .stock = "affine_qmm_t_nax_splitk_bfloat16_t_gs_64_b_8_hgs_0_alN_1_batch_0_bm_64_bn_64_wm_4_wn_1", .check_f64 = true },
        .{ .label = "q8_g64_m129_nax_splitk_n640", .fmt = q8_g64, .m = 129, .n = 640, .k = 2048, .stock = "affine_qmm_t_nax_splitk_bfloat16_t_gs_64_b_8_hgs_0_alN_1_batch_0_bm_64_bn_64_wm_4_wn_1", .check_f64 = true },
        .{ .label = "q8_g64_m512_staged", .fmt = q8_g64, .m = 512, .n = 2048, .k = 2048, .stock = "affine_qmm_t_nax_bfloat16_t_gs_64_b_8_hgs_0_alN_1_batch_0_bm_64_bn_64_wm_4_wn_1" },
        // Stock's non-NAX split-K (N % 64 != 0): the served in_proj_a_b, hc_block_inject and shared_expert_gate shapes
        .{ .label = "q8_g64_m512_splitk_stock_in_proj_a_b", .fmt = q8_g64, .m = 512, .n = 32, .k = 2048, .stock = "affine_qmm_t_splitk_bfloat16_t_gs_64_b_8_hgs_0_alN_1_batch_0_bm_32_bn_32", .check_f64 = true },
        .{ .label = "q8_g64_m16_splitk_stock_hc_block_inject", .fmt = q8_g64, .m = 16, .n = 4, .k = 8192, .stock = "affine_qmm_t_splitk_bfloat16_t_gs_64_b_8_hgs_0_alN_0_batch_0_bm_32_bn_32", .check_f64 = true },
        .{ .label = "q8_g64_m512_splitk_stock_hc_block_inject", .fmt = q8_g64, .m = 512, .n = 4, .k = 8192, .stock = "affine_qmm_t_splitk_bfloat16_t_gs_64_b_8_hgs_0_alN_0_batch_0_bm_32_bn_32" },
        .{ .label = "q8_g64_m512_splitk_stock_shared_expert_gate", .fmt = q8_g64, .m = 512, .n = 1, .k = 2048, .stock = "affine_qmm_t_splitk_bfloat16_t_gs_64_b_8_hgs_0_alN_0_batch_0_bm_32_bn_32" },
        .{ .label = "q8_g64_m65_splitk_stock_n32", .fmt = q8_g64, .m = 65, .n = 32, .k = 2048, .stock = "affine_qmm_t_splitk_bfloat16_t_gs_64_b_8_hgs_0_alN_1_batch_0_bm_32_bn_32" },
        .{ .label = "q8_g64_m28_splitk_stock_n32_k4096", .fmt = q8_g64, .m = 28, .n = 32, .k = 4096, .stock = "affine_qmm_t_splitk_bfloat16_t_gs_64_b_8_hgs_0_alN_1_batch_0_bm_32_bn_32" },
        // N % 64 != 0 with one partition left (513 column tiles): the TGP NAX kernels
        .{ .label = "q8_g64_m65_tgp_bm64_n16416", .fmt = q8_g64, .m = 65, .n = 16416, .k = 2048, .stock = "affine_qmm_t_nax_bfloat16_t_gs_64_b_8_hgs_0_alN_0_batch_0_bm_64_bn_64_wm_2_wn_2" },
        .{ .label = "q8_g64_m24_tgp_bm32_n16416", .fmt = q8_g64, .m = 24, .n = 16416, .k = 2048, .stock = "affine_qmm_t_nax_bfloat16_t_gs_64_b_8_hgs_0_alN_0_batch_0_bm_32_bn_64_wm_2_wn_2" },
        // Q8-G128 (shared expert shapes)
        .{ .label = "q8_g128_m1_fast_512x2048", .fmt = q8_g128, .m = 1, .n = 512, .k = 2048, .stock = "affine_qmv_fast_bfloat16_t_gs_128_b_8_hgs_0_batch_0_pr_0_r_4", .check_f64 = true },
        .{ .label = "q8_g128_m4_wide_512x2048", .fmt = q8_g128, .m = 4, .n = 512, .k = 2048, .stock = "affine_qmv_wide_bfloat16_t_gs_128_b_8_hgs_0_nv_4_kl_8_batch_0" },
        .{ .label = "q8_g128_m7_wide_2048x512", .fmt = q8_g128, .m = 7, .n = 2048, .k = 512, .stock = "affine_qmv_wide_bfloat16_t_gs_128_b_8_hgs_0_nv_7_kl_8_batch_0", .check_f64 = true },
        .{ .label = "q8_g128_m8_nax_512x2048", .fmt = q8_g128, .m = 8, .n = 512, .k = 2048, .stock = "affine_qmv_nax_bfloat16_t_gs_128_b_8_hgs_0_wk_8_bn_32", .check_f64 = true },
        .{ .label = "q8_g128_m8_nax_splitk_2048x512", .fmt = q8_g128, .m = 8, .n = 2048, .k = 512, .stock = "affine_qmm_t_nax_splitk_bfloat16_t_gs_128_b_8_hgs_0_alN_1_batch_0_bm_64_bn_64_wm_4_wn_1" },
        .{ .label = "q8_g128_m64_nax_splitk_512x2048", .fmt = q8_g128, .m = 64, .n = 512, .k = 2048, .stock = "affine_qmm_t_nax_splitk_bfloat16_t_gs_128_b_8_hgs_0_alN_1_batch_0_bm_64_bn_64_wm_4_wn_1" },
        .{ .label = "q8_g128_m512_nax_splitk_512x2048", .fmt = q8_g128, .m = 512, .n = 512, .k = 2048, .stock = "affine_qmm_t_nax_splitk_bfloat16_t_gs_128_b_8_hgs_0_alN_1_batch_0_bm_64_bn_64_wm_4_wn_1" },
        .{ .label = "q8_g128_m512_staged_2048x512", .fmt = q8_g128, .m = 512, .n = 2048, .k = 512, .stock = "affine_qmm_t_nax_bfloat16_t_gs_128_b_8_hgs_0_alN_1_batch_0_bm_64_bn_64_wm_4_wn_1", .check_f64 = true },
        .{ .label = "q8_g128_m65_splitk_stock_n32", .fmt = q8_g128, .m = 65, .n = 32, .k = 2048, .stock = "affine_qmm_t_splitk_bfloat16_t_gs_128_b_8_hgs_0_alN_1_batch_0_bm_32_bn_32" },
        // Q6-G64 (lm_head M=1..8 + prefill)
        .{ .label = "q6_g64_m1_fast_lm_head", .fmt = q6_g64, .m = 1, .n = 248320, .k = 2048, .stock = "affine_qmv_fast_bfloat16_t_gs_64_b_6_hgs_0_batch_0_pr_0_r_4", .check_f64 = true },
        .{ .label = "q6_g64_m2_wide", .fmt = q6_g64, .m = 2, .n = 4096, .k = 2048, .stock = "affine_qmv_wide_bfloat16_t_gs_64_b_6_hgs_0_nv_2_kl_8_batch_0" },
        .{ .label = "q6_g64_m3_wide", .fmt = q6_g64, .m = 3, .n = 4096, .k = 2048, .stock = "affine_qmv_wide_bfloat16_t_gs_64_b_6_hgs_0_nv_3_kl_8_batch_0" },
        .{ .label = "q6_g64_m4_wide_lm_head", .fmt = q6_g64, .m = 4, .n = 248320, .k = 2048, .stock = "affine_qmv_wide_bfloat16_t_gs_64_b_6_hgs_0_nv_4_kl_8_batch_0", .check_f64 = true },
        .{ .label = "q6_g64_m5_wide", .fmt = q6_g64, .m = 5, .n = 4096, .k = 2048, .stock = "affine_qmv_wide_bfloat16_t_gs_64_b_6_hgs_0_nv_5_kl_8_batch_0" },
        .{ .label = "q6_g64_m6_nax", .fmt = q6_g64, .m = 6, .n = 4096, .k = 2048, .stock = "affine_qmv_nax_bfloat16_t_gs_64_b_6_hgs_0_wk_8_bn_32" },
        .{ .label = "q6_g64_m7_nax", .fmt = q6_g64, .m = 7, .n = 4096, .k = 2048, .stock = "affine_qmv_nax_bfloat16_t_gs_64_b_6_hgs_0_wk_8_bn_32" },
        .{ .label = "q6_g64_m8_nax_lm_head", .fmt = q6_g64, .m = 8, .n = 248320, .k = 2048, .stock = "affine_qmv_nax_bfloat16_t_gs_64_b_6_hgs_0_wk_8_bn_32", .check_f64 = true },
        .{ .label = "q6_g64_m64_nax_splitk", .fmt = q6_g64, .m = 64, .n = 512, .k = 2048, .stock = "affine_qmm_t_nax_splitk_bfloat16_t_gs_64_b_6_hgs_0_alN_1_batch_0_bm_64_bn_64_wm_4_wn_1", .check_f64 = true },
        .{ .label = "q6_g64_m512_staged", .fmt = q6_g64, .m = 512, .n = 2048, .k = 2048, .stock = "affine_qmm_t_nax_bfloat16_t_gs_64_b_6_hgs_0_alN_1_batch_0_bm_64_bn_64_wm_4_wn_1" },
        .{ .label = "q6_g64_m65_splitk_stock_n32", .fmt = q6_g64, .m = 65, .n = 32, .k = 2048, .stock = "affine_qmm_t_splitk_bfloat16_t_gs_64_b_6_hgs_0_alN_1_batch_0_bm_32_bn_32" },
        // Q4-G32 (proves bits=4, group_size=32 on the exact same parameterized loader)
        .{ .label = "q4_g32_m1_fast", .fmt = q4_g32, .m = 1, .n = 256, .k = 512, .stock = "affine_qmv_fast_bfloat16_t_gs_32_b_4_hgs_0_batch_0_pr_0_r_4", .check_f64 = true },
        .{ .label = "q4_g32_m4_wide", .fmt = q4_g32, .m = 4, .n = 256, .k = 512, .stock = "affine_qmv_wide_bfloat16_t_gs_32_b_4_hgs_0_nv_4_kl_8_batch_0", .check_f64 = true },
        .{ .label = "q4_g32_m4_nax", .fmt = q4_g32, .m = 4, .n = 512, .k = 1024, .stock = "affine_qmv_nax_bfloat16_t_gs_32_b_4_hgs_0_wk_8_bn_32", .check_f64 = true },
        .{ .label = "q4_g32_m512_staged", .fmt = q4_g32, .m = 512, .n = 2048, .k = 512, .stock = "affine_qmm_t_nax_bfloat16_t_gs_32_b_4_hgs_0_alN_1_batch_0_bm_64_bn_64_wm_4_wn_1", .check_f64 = true },
    };

    for (matmul_cases, 0..) |tc, idx| {
        try runMatmulParityCase(&ctx, tc, 0x9000 + @as(u64, idx) * 17);
    }

    // Retired odd-alignment bundles must fail closed with `error.UnsupportedFormat`.
    const prof = affine_matmul.DeviceProfile.fromDevice(&ctx.dev);
    try std.testing.expectError(error.UnsupportedFormat, affine_matmul.planAffineMatmul(prof, q8_g64, 1, 256, 192, 0, 0));
    try std.testing.expectError(error.UnsupportedFormat, affine_matmul.planAffineMatmul(prof, q8_g128, 1, 256, 384, 0, 0));
    try std.testing.expectError(error.UnsupportedFormat, affine_matmul.planAffineMatmul(prof, q6_g64, 1, 256, 192, 0, 0));
    try std.testing.expectError(error.UnsupportedFormat, affine_matmul.planAffineMatmul(prof, q6_g64, 65, 16416, 2048, 0, 0));

    // Row-selective embedding gather parity across all 4 formats + full V=248320 + OOB safety
    try runEmbedGatherParityCase(&ctx, q8_g64, 1024, 1, 2048, false, 0xE001);
    try runEmbedGatherParityCase(&ctx, q8_g64, 1024, 8, 2048, true, 0xE002);
    try runEmbedGatherParityCase(&ctx, q8_g64, 1024, 64, 2048, false, 0xE003);
    try runEmbedGatherParityCase(&ctx, q8_g64, 248320, 8, 2048, true, 0xE004);
    try runEmbedGatherParityCase(&ctx, q8_g128, 1024, 8, 2048, true, 0xE005);
    try runEmbedGatherParityCase(&ctx, q6_g64, 1024, 8, 2048, true, 0xE006);
    try runEmbedGatherParityCase(&ctx, q4_g32, 1024, 8, 2048, true, 0xE007);

    // Small-N long-prefill `.qmm_dq_thin` switch rows (0-ULP vs stock affine_dequantize + bf16GemmMlxNax)
    try runDqThinParityCase(&ctx, "q8_g64_in_proj_ab_m4096", q8_g64, 4096, 32, 2048, 0xD001);
    try runDqThinParityCase(&ctx, "q8_g64_hc_block_inject_m4096", q8_g64, 4096, 4, 8192, 0xD002);
    try runDqThinParityCase(&ctx, "q8_g64_shared_exp_gate_m4096", q8_g64, 4096, 1, 2048, 0xD003);
    try runDqThinParityCase(&ctx, "q8_g128_tiny_n32_m4096", q8_g128, 4096, 32, 2048, 0xD004);

    // Compiled GPU source mutants for MlxAffineEmbedGatherCore (Q8-G64 + Q6-G64) & MlxAffineDequantCore (Q8-G64)
    try runCoreMutants(allocator, &ctx);

    std.debug.print("[NAX-BF16 AFFINE PARITY] ALL {d} matmul + 4 dq_thin + 7 embed_gather + 3 GPU mutants PASS (0-ULP, rt_jit=0)\n", .{matmul_cases.len});
}

/// oQ4e affine linears (Qwen4-35B-A3B-oQ4e pack safetensors headers): `(N, K)` and the number of
/// tensors of that shape in one forward pass of the main model. Each tensor is one dispatch per
/// forward, so that count is the row weight. Routed experts (`switch_mlp`) are not affine linears.
const OQ4E_LINEARS = [_]struct { name: []const u8, fmt: AffineFormat, n: u32, k: u32, per_forward: f64 }{
    .{ .name = "qkv_q_ple_key", .fmt = .{ .bits = 8, .group_size = 64 }, .n = 8192, .k = 2048, .per_forward = 41 },
    .{ .name = "in_proj_z", .fmt = .{ .bits = 8, .group_size = 64 }, .n = 4096, .k = 2048, .per_forward = 30 },
    .{ .name = "out_o_proj", .fmt = .{ .bits = 8, .group_size = 64 }, .n = 2048, .k = 4096, .per_forward = 40 },
    .{ .name = "ple_value", .fmt = .{ .bits = 8, .group_size = 64 }, .n = 2048, .k = 2048, .per_forward = 1 },
    .{ .name = "index_qk", .fmt = .{ .bits = 8, .group_size = 64 }, .n = 640, .k = 2048, .per_forward = 10 },
    .{ .name = "k_v_proj", .fmt = .{ .bits = 8, .group_size = 64 }, .n = 512, .k = 2048, .per_forward = 20 },
    .{ .name = "hc_mix_down", .fmt = .{ .bits = 8, .group_size = 64 }, .n = 256, .k = 8192, .per_forward = 81 },
    .{ .name = "hc_mix_up", .fmt = .{ .bits = 8, .group_size = 64 }, .n = 8192, .k = 256, .per_forward = 81 },
    .{ .name = "in_proj_a_b", .fmt = .{ .bits = 8, .group_size = 64 }, .n = 32, .k = 2048, .per_forward = 60 },
    .{ .name = "hc_block_inject", .fmt = .{ .bits = 8, .group_size = 64 }, .n = 4, .k = 8192, .per_forward = 80 },
    .{ .name = "shared_expert_gate", .fmt = .{ .bits = 8, .group_size = 64 }, .n = 1, .k = 2048, .per_forward = 40 },
    .{ .name = "shared_gate_up", .fmt = .{ .bits = 8, .group_size = 128 }, .n = 512, .k = 2048, .per_forward = 80 },
    .{ .name = "shared_down", .fmt = .{ .bits = 8, .group_size = 128 }, .n = 2048, .k = 512, .per_forward = 40 },
};
/// Row counts: decode (1), verify widths (4, 8, 16) and one prefill chunk (512).
const OQ4E_GATE_M = [_]u32{ 1, 4, 8, 16, 512 };
/// lm_head (Q6-G64, 248320 x 2048) runs once per forward on 1 to 8 rows.
const OQ4E_LM_HEAD_M = [_]u32{ 1, 4, 8 };
/// embed_tokens (Q8-G64, 248320 x 2048) gathers once per forward.
const OQ4E_EMBED_M = [_]u32{ 1, 8, 512 };

test "gpu-nax-bf16-affine-abba: standard speed gate vs MLX 0.33.0" {
    const allocator = std.testing.allocator;
    var ctx = try qs.Context.init(allocator);
    defer ctx.deinit();
    if (!ctx.dev.info.supportsNax()) return error.SkipZigTest;
    try harness.initSpeedGate();
    var speed_done = false;
    defer if (!speed_done) harness.unwindSpeedGate();

    for (nax_bf16.allServedBundles()) |b| {
        _ = try ctx.pipelines.getOrCompileBundle(ctx.dev, b);
    }

    var gate: harness.SpeedGate = .{};
    var parity_failures: usize = 0;
    var row_line: u32 = 0;
    var name_buf: [96]u8 = undefined;

    for (OQ4E_LINEARS) |lin| {
        for (OQ4E_GATE_M) |m| {
            row_line += 1;
            const name = try std.fmt.bufPrint(&name_buf, "q{d}_g{d}_{s}_m{d}_{d}x{d}", .{ lin.fmt.bits, lin.fmt.group_size, lin.name, m, lin.n, lin.k });
            runGateMatmulRow(allocator, &ctx, .{ .row_line = row_line, .name = name, .fmt = lin.fmt, .m = m, .n = lin.n, .k = lin.k, .calls = lin.per_forward }, &gate, 0xA000 + @as(u64, row_line) * 29) catch |err| switch (err) {
                error.ParityMismatch => {
                    std.debug.print("  [GATE-PARITY-FAIL] L{d} {s}\n", .{ row_line, name });
                    _ = gate.recordParityFailure(name);
                    parity_failures += 1;
                },
                else => return err,
            };
        }
    }
    const q6_g64: AffineFormat = .{ .bits = 6, .group_size = 64 };
    for (OQ4E_LM_HEAD_M) |m| {
        row_line += 1;
        const name = try std.fmt.bufPrint(&name_buf, "q6_g64_lm_head_m{d}_248320x2048", .{m});
        runGateMatmulRow(allocator, &ctx, .{ .row_line = row_line, .name = name, .fmt = q6_g64, .m = m, .n = 248320, .k = 2048, .calls = 1 }, &gate, 0xA000 + @as(u64, row_line) * 29) catch |err| switch (err) {
            error.ParityMismatch => {
                std.debug.print("  [GATE-PARITY-FAIL] L{d} {s}\n", .{ row_line, name });
                _ = gate.recordParityFailure(name);
                parity_failures += 1;
            },
            else => return err,
        };
    }

    // Row-selective embed_gather against stock MLX affine_dequantize of the same M rows, already
    // gathered (stock's separate row gather is not timed, which favors the reference arm).
    const q8_g64: AffineFormat = .{ .bits = 8, .group_size = 64 };
    for (OQ4E_EMBED_M) |m| {
        row_line += 1;
        const name = try std.fmt.bufPrint(&name_buf, "q8_g64_embed_m{d}_248320x2048", .{m});
        runGateEmbedRow(allocator, &ctx, name, q8_g64, 248320, m, 2048, &gate, 0xB000 + @as(u64, m)) catch |err| switch (err) {
            error.ParityMismatch => {
                std.debug.print("  [GATE-PARITY-FAIL] L{d} {s}\n", .{ row_line, name });
                _ = gate.recordParityFailure(name);
                parity_failures += 1;
            },
            else => return err,
        };
    }

    const EXPECTED_ROWS: usize = OQ4E_LINEARS.len * OQ4E_GATE_M.len + OQ4E_LM_HEAD_M.len + OQ4E_EMBED_M.len;
    try harness.expectVisitedShapes(EXPECTED_ROWS, @as(usize, row_line));
    std.debug.print("[GATE-PARITY-SUMMARY] rows={d} parity_failures={d}\n", .{ row_line, parity_failures });
    const speed_result = gate.finish(EXPECTED_ROWS, "nax_bf16_oq4e_affine_vs_mlx");
    try harness.doneSpeedGate();
    speed_done = true;
    if (parity_failures != 0) return error.ParityMismatch;
    try speed_result;
}

test "host: StockDequant authorizes all 18 affine_dequantize kernels and refuses wrong dtype, kernel or launch dims" {
    const src = catalog.metal_units.get(.kg_ops_dequantize_mlx).source;
    try std.testing.expect(std.mem.indexOf(u8, src, "affine_dequantize") != null);
    var a: harness.HostArena = .{};
    for ([_]u32{ 32, 64, 128 }) |gs| {
        for ([_]u32{ 2, 3, 4, 5, 6, 8 }) |bits| {
            const fmt: AffineFormat = .{ .group_size = gs, .bits = bits };
            const words: i32 = @intCast(2048 * bits / 32);
            const groups: i32 = @intCast(2048 / gs);
            const good: StockDequant.Facts = .init(.{
                .w_q = a.allocFacts(&.{ 512, words }, .uint32),
                .w_scales = a.allocFacts(&.{ 512, groups }, .bfloat16),
                .w_biases = a.allocFacts(&.{ 512, groups }, .bfloat16),
                .out = a.allocFacts(&.{ 512, 2048 }, .bfloat16),
            });
            const launch: StockDequantLaunch = .{ .fmt = fmt, .rows = 512, .k = 2048 };
            const ticket = try StockDequant.ticketFor(&good, launch);
            var buf: [96]u8 = undefined;
            try qs.op_contract.checkBind(ticket, qs.op_contract.kernelId(stockDequantFnName(fmt, &buf)));
            try std.testing.expectError(
                error.UnvalidatedDispatch,
                qs.op_contract.checkBind(ticket, qs.op_contract.kernelId("affine_dequantize_unknown")),
            );

            for ([_]StockDequantLaunch{
                .{ .fmt = fmt, .rows = 513, .k = 2048 },
                .{ .fmt = fmt, .rows = 512, .k = 2048 + gs },
                .{ .fmt = fmt, .rows = 512, .k = 2047 },
                .{ .fmt = fmt, .rows = 0, .k = 2048 },
            }) |bad_launch| {
                try std.testing.expectError(error.InvalidShape, StockDequant.ticketFor(&good, bad_launch));
            }
            // Each buffer one row short on its own.
            for ([_]struct { arg: StockDequantArg, width: i32, dtype: qs.DType }{
                .{ .arg = .w_q, .width = words, .dtype = .uint32 },
                .{ .arg = .w_scales, .width = groups, .dtype = .bfloat16 },
                .{ .arg = .w_biases, .width = groups, .dtype = .bfloat16 },
                .{ .arg = .out, .width = 2048, .dtype = .bfloat16 },
            }) |c| {
                var short = good;
                short.set(c.arg, a.allocFacts(&.{ 511, c.width }, c.dtype));
                try std.testing.expectError(error.InvalidShape, StockDequant.ticketFor(&short, launch));
            }

            var bad_dt = good;
            bad_dt.set(.w_scales, a.allocFacts(&.{ 512, groups }, .float32));
            try std.testing.expectError(error.InvalidDType, StockDequant.ticketFor(&bad_dt, launch));
        }
    }
}
