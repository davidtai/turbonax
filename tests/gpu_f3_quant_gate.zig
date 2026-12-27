// SPDX-License-Identifier: Apache-2.0
//! Option-B F3 (`turbonax_quant`) GPU 0-ULP Parity, f64 Oracle, GPU Mutant & Speed Gate.
//!
//! Covers all 29 Option-B F3 graphs + `quant_b256_generic_bf16` against verbatim v1 Metal sources
//! (`w8a8_quant.metal`, `hint8_nax_narrow.metal`, `hint8_gemv.metal`) and `w8a8_block_f64`:
//!   1. `gpu-f3-quant-parity:` — 0-ULP bit-exact parity across all 29 graphs (incl. K=16384 for
//!      every graph, all-NaN lanes for `r0_b256`, partial tails, zero-row `FLOOR_S = 1e-20f`,
//!      negative zeros, RNE ties, fail-closed `encode*Fc` cache-miss guard, independent
//!      `w8a8_block_f64` oracle, and live GPU core-math mutants).
//!   2. `gpu-f3-quant-speed:` — standard `-Dmicrobench` paired A/B/B/A speed gate on real
//!      caller shapes from DeepSeek (`ds41_hint8`), Qwen4 (`qwen4_hint8`), and Inkling 2
//!      (`inkling2_hint8`).

const std = @import("std");
const qs = @import("quicksilver");
const qmlx = @import("quickmlx");
const quant = @import("turbonax_quant");
const f3 = quant.f3_dispatch;
const f3g = quant.f3_graphs;
const f3_rules = quant.f3_rules;
const fusion_gen = @import("turbonax_fusion_generated");
const harness = @import("gpu_gate_harness.zig");
const bf64 = @import("w8a8_block_f64");

const ScopedQuantFast = struct {
    prev_buf: [32]u8 = undefined,
    had_prev: bool = false,

    const c_env = struct {
        extern "c" fn setenv(name: [*:0]const u8, value: [*:0]const u8, overwrite: c_int) c_int;
        extern "c" fn unsetenv(name: [*:0]const u8) c_int;
    };

    fn set(val: [*:0]const u8) ScopedQuantFast {
        var self: ScopedQuantFast = .{};
        if (std.c.getenv("TNX_QUANT_FAST")) |p| {
            const s = std.mem.span(p);
            const n = @min(s.len, self.prev_buf.len - 1);
            @memcpy(self.prev_buf[0..n], s[0..n]);
            self.prev_buf[n] = 0;
            self.had_prev = true;
        }
        _ = c_env.setenv("TNX_QUANT_FAST", val, 1);
        return self;
    }

    fn deinit(self: *ScopedQuantFast) void {
        if (self.had_prev) {
            _ = c_env.setenv("TNX_QUANT_FAST", @ptrCast(&self.prev_buf), 1);
        } else {
            _ = c_env.unsetenv("TNX_QUANT_FAST");
        }
    }
};

const v1_w8a8_quant_src = @embedFile("v1_w8a8_quant_metal");
const v1_hint8_nax_narrow_src = @embedFile("v1_hint8_nax_narrow_metal");
const v1_hint8_gemv_src = @embedFile("v1_hint8_gemv_metal");
const v1_mpp_header = @embedFile("v1_mpp_metal");

const V1Compiled = struct {
    gen: qmlx.custom_kernel.GeneratedKernel,
    pso: qs.Pipeline,

    fn deinit(self: *V1Compiled, allocator: std.mem.Allocator) void {
        self.gen.deinit(allocator);
    }
};

fn fillSignTable(dst: []f32) void {
    for (dst, 0..) |*slot, k| {
        slot.* = bf64.sign(k);
    }
}

fn fillDeterministicF32(dst: []f32, seed: u64, scale: f32) void {
    var s: u64 = seed ^ 0x9E3779B97F4A7C15;
    for (dst) |*slot| {
        s = (s ^ (s >> 30)) *% 0xBF58476D1CE4E5B9;
        s = (s ^ (s >> 27)) *% 0x94D049BB133111EB;
        s = s ^ (s >> 31);
        const u: f32 = @as(f32, @floatFromInt(s & 0xFFFF)) / 32767.5 - 1.0;
        slot.* = u * scale;
    }
}

fn fillInput(x: qs.Tensor, seed: u64, scale: f32, zero_first_row: bool, k: u32) void {
    switch (x.dtype) {
        .bfloat16 => {
            const sl = x.hostSlice(u16).?;
            harness.fillDeterministicBf16(sl, seed, scale);
            if (zero_first_row) @memset(sl[0..k], 0);
        },
        .float16 => {
            const sl = x.hostSlice(u16).?;
            var s: u64 = seed ^ 0x9E3779B97F4A7C15;
            for (sl) |*slot| {
                s = (s ^ (s >> 30)) *% 0xBF58476D1CE4E5B9;
                s = (s ^ (s >> 27)) *% 0x94D049BB133111EB;
                s = s ^ (s >> 31);
                const u: f32 = (@as(f32, @floatFromInt(s & 0xFFFF)) / 32767.5 - 1.0) * scale;
                const h: f16 = @floatCast(u);
                slot.* = @bitCast(h);
            }
            if (zero_first_row) @memset(sl[0..k], 0);
        },
        .float32 => {
            const sl = x.hostSlice(f32).?;
            fillDeterministicF32(sl, seed, scale);
            if (zero_first_row) @memset(sl[0..k], 0.0);
            if (sl.len >= k + 4 and !zero_first_row) {
                sl[0] = -0.0;
                sl[1] = 1e-24;
            }
        },
        else => unreachable,
    }
}

fn plantAllNanLane(x: qs.Tensor, row: u32, k: u32, lane: u32) void {
    const base: usize = @as(usize, row) * @as(usize, k) + @as(usize, lane) * 8;
    switch (x.dtype) {
        .bfloat16 => {
            const sl = x.hostSlice(u16).?;
            for (0..8) |i| sl[base + i] = 0x7FC0; // canonical quiet NaN bf16
        },
        .float32 => {
            const sl = x.hostSlice(f32).?;
            for (0..8) |i| sl[base + i] = std.math.nan(f32);
        },
        else => unreachable,
    }
}

/// Rows of the non-finite test: 0 and 7 stay finite, 1 to 6 get one kind of plant each.
const NF_ROWS = 8;

/// Plants the kind of row `row` into the 256 values from `col`.
fn plantNonFinite(x: qs.Tensor, row: u32, k: u32, col: u32) void {
    const nan = std.math.nan(f32);
    const inf = std.math.inf(f32);
    const base = @as(usize, row) * k + col;
    switch (row) {
        1 => setValue(x, base + 37, nan),
        2 => setValue(x, base + 255, nan),
        3 => for (0..256) |i| setValue(x, base + i, nan),
        4 => setValue(x, base, inf),
        5 => setValue(x, base + 130, -inf),
        6 => {
            setValue(x, base + 3, inf);
            setValue(x, base + 200, -inf);
        },
        else => {},
    }
}

fn setValue(x: qs.Tensor, at: usize, v: f32) void {
    switch (x.dtype) {
        .bfloat16 => x.hostSlice(u16).?[at] = @intCast(@as(u32, @bitCast(v)) >> 16),
        .float32 => x.hostSlice(f32).?[at] = v,
        else => unreachable,
    }
}

/// Every quantizer: a block (or a row, for row scales) with a NaN gets a NaN scale, one with an Inf a non-finite
/// scale. All other scales and codes keep the bits of the same call without the plants.
fn checkNonFinite(ctx: *qs.Context, arena: *qs.Arena) !void {
    const Scales = enum { block_major, row_major, per_row };
    const Call = union(enum) { b256: quant.QuantB256Variant, smallm_b256, smallm_rf, i8: quant.f3_rules.Format };
    const Case = struct { name: []const u8, call: Call, dt: qs.DType = .bfloat16, k: u32, scales: Scales };
    const cases = [_]Case{
        .{ .name = "r1 K=2048", .call = .{ .b256 = .r1 }, .k = 2048, .scales = .block_major },
        .{ .name = "r1 K=1024", .call = .{ .b256 = .r1 }, .k = 1024, .scales = .block_major },
        .{ .name = "fast K=2048", .call = .{ .b256 = .fast }, .k = 2048, .scales = .block_major },
        .{ .name = "moe_fast2 K=512", .call = .{ .b256 = .moe_fast2 }, .k = 512, .scales = .block_major },
        .{ .name = "generic K=512", .call = .{ .b256 = .generic }, .k = 512, .scales = .block_major },
        .{ .name = "smallm b256 K=2048", .call = .smallm_b256, .k = 2048, .scales = .row_major },
        .{ .name = "smallm rf K=2304", .call = .smallm_rf, .k = 2304, .scales = .per_row },
        .{ .name = "h256 b256 f32 K=2048", .call = .{ .i8 = .{ .h = 256, .scale = .block, .b = 256 } }, .dt = .float32, .k = 2048, .scales = .block_major },
        .{ .name = "h0 b256 bf16 K=512", .call = .{ .i8 = .{ .h = 0, .scale = .block, .b = 256 } }, .k = 512, .scales = .block_major },
        .{ .name = "h0 b256 f32 K=512", .call = .{ .i8 = .{ .h = 0, .scale = .block, .b = 256 } }, .dt = .float32, .k = 512, .scales = .block_major },
        .{ .name = "h256 rf bf16 K=5120", .call = .{ .i8 = .{ .h = 256, .scale = .row } }, .k = 5120, .scales = .per_row },
        .{ .name = "h64 rf f32 K=1152", .call = .{ .i8 = .{ .h = 64, .scale = .row } }, .dt = .float32, .k = 1152, .scales = .per_row },
        .{ .name = "h0 rf bf16 K=2048", .call = .{ .i8 = .{ .h = 0, .scale = .row } }, .k = 2048, .scales = .per_row },
    };
    const m = NF_ROWS;
    for (cases, 0..) |c, ci| {
        errdefer std.debug.print("[F3-NONFINITE] {s} FAIL\n", .{c.name});
        try arena.reset();
        const nb = if (c.scales == .per_row) 1 else c.k / 256;
        const s_dims: [2]i32 = switch (c.scales) {
            .block_major => .{ @intCast(nb), m },
            .row_major => .{ m, @intCast(nb) },
            .per_row => .{ m, 1 },
        };
        const s_shape = s_dims[0..if (c.scales == .per_row) 1 else 2];
        // The last 256 values of the row: for a block scale all other blocks of the row must stay as they are.
        const col = c.k - 256;
        var q: [2]qs.Tensor = undefined;
        var s: [2]qs.Tensor = undefined;
        for (0..2) |planted| {
            const x = try arena.allocTensor(&.{ m, @intCast(c.k) }, c.dt);
            fillInput(x, 0x0F17 + ci, 1.5, false, c.k);
            if (planted == 1) for (0..m) |r| plantNonFinite(x, @intCast(r), c.k, col);
            q[planted] = (try harness.allocGuardedTensor(arena, &.{ m, @intCast(c.k) }, .int8, planted == 1)).view;
            s[planted] = (try harness.allocGuardedTensor(arena, s_shape, .float32, planted == 1)).view;
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            _ = switch (c.call) {
                .b256 => |v| try quant.encodeQuantB256(ctx.dev, &ctx.pipelines, &enc, .{ .x = x, .q = q[planted], .s = s[planted], .variant = v }),
                .smallm_b256 => try f3.encodeQuantSmallMB256Generic(ctx.dev, &ctx.pipelines, &enc, .{ .x = x, .q = q[planted], .s = s[planted] }),
                .smallm_rf => try f3.encodeQuantSmallMRf(ctx.dev, &ctx.pipelines, &enc, .{ .x = x, .q = q[planted], .s = s[planted] }),
                .i8 => |f| try f3.encodeQuantI8(ctx.dev, &ctx.pipelines, &enc, .{ .x = x, .q = q[planted], .s = s[planted], .format = f }),
            };
            enc.end();
            _ = try cb.commitAndWait();
        }
        const clean_s = s[0].hostSlice(f32).?;
        const got_s = s[1].hostSlice(f32).?;
        const width: usize = c.k / nb;
        for (0..m) |r| for (0..nb) |b| {
            const i = if (c.scales == .block_major) b * m + r else r * nb + b;
            errdefer std.debug.print("[F3-NONFINITE] row {d} block {d}: scale {e}, without the plant {e}\n", .{ r, b, got_s[i], clean_s[i] });
            try std.testing.expect(std.math.isFinite(clean_s[i]));
            if (b == nb - 1 and r >= 1 and r <= 6) {
                if (r <= 3) try std.testing.expect(std.math.isNan(got_s[i])) else try std.testing.expect(!std.math.isFinite(got_s[i]));
                continue;
            }
            try std.testing.expectEqual(@as(u32, @bitCast(clean_s[i])), @as(u32, @bitCast(got_s[i])));
            const at = r * c.k + b * width;
            try std.testing.expectEqualSlices(i8, q[0].hostSlice(i8).?[at..][0..width], q[1].hostSlice(i8).?[at..][0..width]);
        };
    }
    std.debug.print("[F3-NONFINITE] {d} quantizers keep NaN and Inf in the scale PASS\n", .{cases.len});
}

fn compileV1SmallM(
    allocator: std.mem.Allocator,
    ctx: *qs.Context,
    is_block: bool,
    k_dim: u32,
    ins: []const qs.Tensor,
    outs: []const qs.Tensor,
) !V1Compiled {
    const in_names = [_][]const u8{"x"};
    const out_names = [_][]const u8{ "xq", "xs" };
    const defs = if (is_block)
        "#define NARROW_OP 2\n#define IS_BLOCK 1\n#define IN_F32 0\n"
    else
        "#define NARROW_OP 2\n#define IS_BLOCK 0\n#define IN_F32 0\n";
    const desc: qmlx.custom_kernel.KernelDesc = .{
        .name = if (is_block) "tnx_quant_smallm_b256f_bf16" else "tnx_quant_smallm_rf_bf16",
        .input_names = &in_names,
        .output_names = &out_names,
        .source = v1_hint8_nax_narrow_src,
        .header = defs,
        .atomic_outputs = false,
        .math_mode = .mlx_safe,
    };
    const nb: u32 = k_dim / 256;
    const nsg_q: u32 = if (nb <= 16) nb else 16;
    const rf_targs = [_]qmlx.custom_kernel.TemplateBinding{
        .{ .name = "K", .value = .{ .int = @intCast(k_dim) } },
        .{ .name = "NSG_Q", .value = .{ .int = @intCast(nsg_q) } },
    };
    var gen = try qmlx.custom_kernel.generateSource(
        allocator,
        desc,
        ins,
        outs,
        if (is_block) &.{} else &rf_targs,
    );
    errdefer gen.deinit(allocator);
    const pso = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{
        .fn_name_z = gen.fn_name_z,
        .msl_source = gen.source,
        .math_mode = .mlx_safe,
    });
    return .{ .gen = gen, .pso = pso };
}

fn compileV1Quant(
    allocator: std.mem.Allocator,
    ctx: *qs.Context,
    k_dim: u32,
    h_val: u32,
    b_val: u32,
    fast_mode: u8,
    x_dt: qs.DType,
    rot_dt: ?qs.DType,
    ins: []const qs.Tensor,
    outs: []const qs.Tensor,
) !V1Compiled {
    const in_names = [_][]const u8{ "x", "sgn" };
    const out_names_2 = [_][]const u8{ "q", "s" };
    const out_names_3 = [_][]const u8{ "q", "s", "x_rot" };
    const hdr = try std.fmt.allocPrint(
        allocator,
        "#define EMIT_ROT {d}\n#define QUANT_FAST {d}\n{s}",
        .{ @intFromBool(rot_dt != null), fast_mode, v1_mpp_header },
    );
    defer allocator.free(hdr);
    const kname = if (rot_dt != null)
        (if (fast_mode == 1) "turbonax_quant_rot_fast_bf16" else "turbonax_quant_rot_bf16")
    else if (fast_mode == 1)
        (if (x_dt == .float32) "turbonax_quant_fast_f32" else "turbonax_quant_fast_bf16")
    else if (x_dt == .float32)
        "turbonax_quant_f32"
    else
        "turbonax_quant_bf16";
    const desc: qmlx.custom_kernel.KernelDesc = .{
        .name = kname,
        .input_names = &in_names,
        .output_names = if (rot_dt != null) &out_names_3 else &out_names_2,
        .source = v1_w8a8_quant_src,
        .header = hdr,
        .atomic_outputs = false,
        .math_mode = .mlx_safe,
    };
    const invb_u32: u32 = if (h_val == 0) 0 else @bitCast(bf64.invSqrt(h_val));
    const t4 = [_]qmlx.custom_kernel.TemplateBinding{
        .{ .name = "K", .value = .{ .int = @intCast(k_dim) } },
        .{ .name = "H", .value = .{ .int = @intCast(h_val) } },
        .{ .name = "B", .value = .{ .int = @intCast(b_val) } },
        .{ .name = "INVB", .value = .{ .int = @as(i32, @bitCast(invb_u32)) } },
    };
    const t5 = [_]qmlx.custom_kernel.TemplateBinding{
        t4[0],
        t4[1],
        t4[2],
        t4[3],
        .{ .name = "ROT_T", .value = .{ .dtype = rot_dt orelse .bfloat16 } },
    };
    var gen = try qmlx.custom_kernel.generateSource(
        allocator,
        desc,
        ins,
        outs,
        if (rot_dt != null) &t5 else &t4,
    );
    errdefer gen.deinit(allocator);
    const pso = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{
        .fn_name_z = gen.fn_name_z,
        .msl_source = gen.source,
        .math_mode = .mlx_safe,
    });
    return .{ .gen = gen, .pso = pso };
}

fn compileV1Rotate(
    allocator: std.mem.Allocator,
    ctx: *qs.Context,
    h_blk: u32,
    in_dt: qs.DType,
    out_dt: qs.DType,
    ins: []const qs.Tensor,
    outs: []const qs.Tensor,
) !V1Compiled {
    const in_names = [_][]const u8{"x"};
    const out_names = [_][]const u8{"x_rot"};
    const kname = switch (in_dt) {
        .bfloat16 => "tnx_hint8_rot_bf16",
        .float16 => "tnx_hint8_rot_f16",
        .float32 => "tnx_hint8_rot_f32",
        else => unreachable,
    };
    const desc: qmlx.custom_kernel.KernelDesc = .{
        .name = kname,
        .input_names = &in_names,
        .output_names = &out_names,
        .source = v1_hint8_gemv_src,
        .header = "#define HINT8_STEP 1\n",
        .atomic_outputs = false,
        .math_mode = .mlx_safe,
    };
    const invb_u32: u32 = @bitCast(bf64.invSqrt(h_blk));
    const targs = [_]qmlx.custom_kernel.TemplateBinding{
        .{ .name = "H_BLK", .value = .{ .int = @intCast(h_blk) } },
        .{ .name = "INVB", .value = .{ .int = @as(i32, @bitCast(invb_u32)) } },
        .{ .name = "OT", .value = .{ .dtype = out_dt } },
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

fn checkSmallMPair(
    allocator: std.mem.Allocator,
    ctx: *qs.Context,
    arena: *qs.Arena,
    label: []const u8,
    is_block: bool,
    m: u32,
    k: u32,
    seed: u64,
    zero_first_row: bool,
    gate: ?*harness.SpeedGate,
) !void {
    try arena.reset();
    const m_i: i32 = @intCast(m);
    const k_i: i32 = @intCast(k);
    const nb: u32 = k / 256;
    const nb_i: i32 = @intCast(nb);
    const x = try arena.allocTensor(&.{ m_i, k_i }, .bfloat16);
    fillInput(x, seed, 1.75, zero_first_row, k);

    const q1 = try harness.allocGuardedTensor(arena, &.{ m_i, k_i }, .int8, false);
    const q2 = try harness.allocGuardedTensor(arena, &.{ m_i, k_i }, .int8, true);
    const s_sh_rf = [_]i32{m_i};
    const s_sh_blk = [_]i32{ m_i, nb_i };
    const s_sh: []const i32 = if (is_block) &s_sh_blk else &s_sh_rf;
    const s1 = try harness.allocGuardedTensor(arena, s_sh, .float32, false);
    const s2 = try harness.allocGuardedTensor(arena, s_sh, .float32, true);

    var v1 = try compileV1SmallM(allocator, ctx, is_block, k, &.{x}, &.{ q1.view, s1.view });
    defer v1.deinit(allocator);
    const nsg_q: u32 = if (nb <= 16) nb else 16;
    const v1_grid: [3]u32 = if (is_block) .{ nb * 32, m, 1 } else .{ m * nsg_q * 32, 1, 1 };
    const v1_tg: [3]u32 = if (is_block) .{ 32, 1, 1 } else .{ nsg_q * 32, 1, 1 };

    {
        var cb = try ctx.beginCommandBuffer(false);
        var enc = try cb.beginCompute();
        try qmlx.custom_kernel.dispatchPsoRw(ctx.dev, &ctx.pipelines, &enc, v1.pso, v1.gen.shape_infos, &.{x}, &.{ q1.view, s1.view }, v1_grid, v1_tg, null);
        if (is_block) {
            _ = try f3.encodeQuantSmallMB256Generic(ctx.dev, &ctx.pipelines, &enc, .{ .x = x, .q = q2.view, .s = s2.view });
        } else {
            _ = try f3.encodeQuantSmallMRf(ctx.dev, &ctx.pipelines, &enc, .{ .x = x, .q = q2.view, .s = s2.view });
        }
        enc.end();
        _ = try cb.commitAndWait();
    }
    try harness.verifyAllOutputsExact(&.{
        .{ .name = "q", .v1 = q1, .v2 = q2 },
        .{ .name = "s", .v1 = s1, .v2 = s2 },
    }, label);

    if (zero_first_row) {
        const s_sl = s2.view.hostSlice(f32).?;
        const n_chk: usize = if (is_block) nb else 1;
        for (0..n_chk) |i| try std.testing.expectEqual(@as(f32, 1e-20), s_sl[i]);
    }

    const g = gate orelse return;
    const Ctx = struct {
        ctx: *qs.Context,
        v1: *const V1Compiled,
        x: qs.Tensor,
        q: qs.Tensor,
        s: qs.Tensor,
        grid: [3]u32,
        tg: [3]u32,
        is_block: bool,
    };
    var rc: Ctx = .{ .ctx = ctx, .v1 = &v1, .x = x, .q = q2.view, .s = s2.view, .grid = v1_grid, .tg = v1_tg, .is_block = is_block };
    const encOld = struct {
        fn run(c: *Ctx, enc: *qs.Encoder) anyerror!void {
            try qmlx.custom_kernel.dispatchPsoRw(c.ctx.dev, &c.ctx.pipelines, enc, c.v1.pso, c.v1.gen.shape_infos, &.{c.x}, &.{ c.q, c.s }, c.grid, c.tg, null);
        }
    }.run;
    const encNew = struct {
        fn run(c: *Ctx, enc: *qs.Encoder) anyerror!void {
            if (c.is_block) {
                _ = try f3.encodeQuantSmallMB256GenericFc(c.ctx.dev, &c.ctx.pipelines, enc, .{ .x = c.x, .q = c.q, .s = c.s });
            } else {
                _ = try f3.encodeQuantSmallMRfFc(c.ctx.dev, &c.ctx.pipelines, enc, .{ .x = c.x, .q = c.q, .s = c.s });
            }
        }
    }.run;
    const parity = [_]harness.ParityBuffer{ harness.parityBuffer("q", q2.view), harness.parityBuffer("s", s2.view) };
    const gate_cfg: harness.GateConfig = if (m <= 16) .{ .min_cb_ns = 3_000_000.0, .rounds = 9, .max_noise_retries = 4 } else .{};
    _ = try harness.runStandardSpeedRow(allocator, g, ctx, label, &rc, encOld, encNew, &parity, gate_cfg);
}

fn checkQuantPair(
    allocator: std.mem.Allocator,
    ctx: *qs.Context,
    arena: *qs.Arena,
    label: []const u8,
    m: u32,
    k: u32,
    h_val: u32,
    b_val: u32,
    fast_mode: u8,
    x_dt: qs.DType,
    rot_dt: ?qs.DType,
    seed: u64,
    zero_first_row: bool,
    gate: ?*harness.SpeedGate,
) !void {
    try arena.reset();
    const m_i: i32 = @intCast(m);
    const k_i: i32 = @intCast(k);
    const x = try arena.allocTensor(&.{ m_i, k_i }, x_dt);
    fillInput(x, seed, 1.75, zero_first_row, k);
    const sgn = try arena.allocTensor(&.{k_i}, .float32);
    fillSignTable(sgn.hostSlice(f32).?);

    const q1 = try harness.allocGuardedTensor(arena, &.{ m_i, k_i }, .int8, false);
    const q2 = try harness.allocGuardedTensor(arena, &.{ m_i, k_i }, .int8, true);
    const s_sh_rf = [_]i32{m_i};
    const nb: u32 = if (b_val == 0) 1 else k / b_val;
    const s_sh_blk = [_]i32{ @intCast(nb), m_i };
    const s_sh: []const i32 = if (b_val == 0) &s_sh_rf else &s_sh_blk;
    const s1 = try harness.allocGuardedTensor(arena, s_sh, .float32, false);
    const s2 = try harness.allocGuardedTensor(arena, s_sh, .float32, true);
    const xr1: ?harness.GuardedTensor = if (rot_dt) |rdt| try harness.allocGuardedTensor(arena, &.{ m_i, k_i }, rdt, false) else null;
    const xr2: ?harness.GuardedTensor = if (rot_dt) |rdt| try harness.allocGuardedTensor(arena, &.{ m_i, k_i }, rdt, true) else null;

    var outs1_buf: [3]qs.Tensor = undefined;
    const outs1: []const qs.Tensor = if (xr1) |r1| blk: {
        outs1_buf = .{ q1.view, s1.view, r1.view };
        break :blk outs1_buf[0..3];
    } else blk: {
        outs1_buf[0] = q1.view;
        outs1_buf[1] = s1.view;
        break :blk outs1_buf[0..2];
    };

    var v1 = try compileV1Quant(allocator, ctx, k, h_val, b_val, fast_mode, x_dt, rot_dt, &.{ x, sgn }, outs1);
    defer v1.deinit(allocator);

    const fmt: f3.Format = .{
        .h = h_val,
        .scale = if (b_val == 0) .row else .block,
        .b = b_val,
    };
    var env_guard = ScopedQuantFast.set(if (fast_mode == 1) "1" else "0");
    defer env_guard.deinit();

    const plan = f3_rules.resolveQuantPlan(m, k, fmt, .x) orelse return error.InvalidShape;
    try std.testing.expectEqual(fast_mode, plan.fast_mode);
    const v1_grid: [3]u32 = plan.v1_grid_threads;
    const v1_tg: [3]u32 = .{ plan.tg_threads, 1, 1 };

    {
        var cb = try ctx.beginCommandBuffer(false);
        var enc = try cb.beginCompute();
        try qmlx.custom_kernel.dispatchPsoRw(ctx.dev, &ctx.pipelines, &enc, v1.pso, v1.gen.shape_infos, &.{ x, sgn }, outs1, v1_grid, v1_tg, null);
        const dr = try f3.encodeQuantI8(ctx.dev, &ctx.pipelines, &enc, .{
            .x = x,
            .q = q2.view,
            .s = s2.view,
            .x_rot = if (xr2) |r2| r2.view else null,
            .format = fmt,
            .side = .x,
        });
        if (fast_mode == 1) {
            try std.testing.expect(std.mem.indexOf(u8, dr.graph_name, "_fast_") != null);
        }
        enc.end();
        _ = try cb.commitAndWait();
    }

    if (xr1) |r1| {
        try harness.verifyAllOutputsExact(&.{
            .{ .name = "q", .v1 = q1, .v2 = q2 },
            .{ .name = "s", .v1 = s1, .v2 = s2 },
            .{ .name = "x_rot", .v1 = r1, .v2 = xr2.? },
        }, label);
    } else {
        try harness.verifyAllOutputsExact(&.{
            .{ .name = "q", .v1 = q1, .v2 = q2 },
            .{ .name = "s", .v1 = s1, .v2 = s2 },
        }, label);
    }

    if (zero_first_row) {
        const s_sl = s2.view.hostSlice(f32).?;
        if (b_val == 0) {
            try std.testing.expectEqual(@as(f32, 1e-20), s_sl[0]);
        } else {
            for (0..nb) |bi| try std.testing.expectEqual(@as(f32, 1e-20), s_sl[bi * m]);
        }
    }

    const g = gate orelse return;
    const Ctx = struct {
        ctx: *qs.Context,
        v1: *const V1Compiled,
        x: qs.Tensor,
        sgn: qs.Tensor,
        q: qs.Tensor,
        s: qs.Tensor,
        xr: ?qs.Tensor,
        format: f3.Format,
        grid: [3]u32,
        tg: [3]u32,
    };
    var rc: Ctx = .{
        .ctx = ctx,
        .v1 = &v1,
        .x = x,
        .sgn = sgn,
        .q = q2.view,
        .s = s2.view,
        .xr = if (xr2) |r2| r2.view else null,
        .format = fmt,
        .grid = v1_grid,
        .tg = v1_tg,
    };
    const encOld = struct {
        fn run(c: *Ctx, enc: *qs.Encoder) anyerror!void {
            var ob: [3]qs.Tensor = undefined;
            const os: []const qs.Tensor = if (c.xr) |r| blk: {
                ob = .{ c.q, c.s, r };
                break :blk ob[0..3];
            } else blk: {
                ob[0] = c.q;
                ob[1] = c.s;
                break :blk ob[0..2];
            };
            try qmlx.custom_kernel.dispatchPsoRw(c.ctx.dev, &c.ctx.pipelines, enc, c.v1.pso, c.v1.gen.shape_infos, &.{ c.x, c.sgn }, os, c.grid, c.tg, null);
        }
    }.run;
    const encNew = struct {
        fn run(c: *Ctx, enc: *qs.Encoder) anyerror!void {
            _ = try f3.encodeQuantI8Fc(c.ctx.dev, &c.ctx.pipelines, enc, .{
                .x = c.x,
                .q = c.q,
                .s = c.s,
                .x_rot = c.xr,
                .format = c.format,
                .side = .x,
            });
        }
    }.run;
    var pbuf: [3]harness.ParityBuffer = undefined;
    const parity: []const harness.ParityBuffer = if (xr2) |r2| blk: {
        pbuf = .{ harness.parityBuffer("q", q2.view), harness.parityBuffer("s", s2.view), harness.parityBuffer("x_rot", r2.view) };
        break :blk pbuf[0..3];
    } else blk: {
        pbuf[0] = harness.parityBuffer("q", q2.view);
        pbuf[1] = harness.parityBuffer("s", s2.view);
        break :blk pbuf[0..2];
    };
    _ = try harness.runStandardSpeedRow(allocator, g, ctx, label, &rc, encOld, encNew, parity, .{});
}

fn checkRotPair(
    allocator: std.mem.Allocator,
    ctx: *qs.Context,
    arena: *qs.Arena,
    label: []const u8,
    m: u32,
    k: u32,
    h_blk: u32,
    in_dt: qs.DType,
    out_dt: qs.DType,
    seed: u64,
    gate: ?*harness.SpeedGate,
) !void {
    try arena.reset();
    const m_i: i32 = @intCast(m);
    const k_i: i32 = @intCast(k);
    const x = try arena.allocTensor(&.{ m_i, k_i }, in_dt);
    fillInput(x, seed, 1.75, false, k);
    const y1 = try harness.allocGuardedTensor(arena, &.{ m_i, k_i }, out_dt, false);
    const y2 = try harness.allocGuardedTensor(arena, &.{ m_i, k_i }, out_dt, true);

    var v1 = try compileV1Rotate(allocator, ctx, h_blk, in_dt, out_dt, &.{x}, &.{y1.view});
    defer v1.deinit(allocator);
    const auto_h: u32 = if (f3.Format.hint8(k)) |hf| hf.h else 0;
    const rot_fmt: ?f3.Format = if (auto_h == h_blk) null else .{ .h = h_blk, .scale = .row };
    const plan = f3_rules.resolveRotatePlan(m, k, rot_fmt) orelse return error.InvalidShape;
    try std.testing.expectEqual(h_blk, plan.h_blk);
    const v1_grid: [3]u32 = plan.v1_grid_threads;
    const v1_tg: [3]u32 = .{ plan.tg_threads, 1, 1 };

    {
        var cb = try ctx.beginCommandBuffer(false);
        var enc = try cb.beginCompute();
        try qmlx.custom_kernel.dispatchPsoRw(ctx.dev, &ctx.pipelines, &enc, v1.pso, v1.gen.shape_infos, &.{x}, &.{y1.view}, v1_grid, v1_tg, null);
        _ = try f3.encodeHint8RotH(ctx.dev, &ctx.pipelines, &enc, .{ .x = x, .x_rot = y2.view, .format = rot_fmt });
        enc.end();
        _ = try cb.commitAndWait();
    }
    try harness.verifyAllOutputsExact(&.{.{ .name = "x_rot", .v1 = y1, .v2 = y2 }}, label);

    const g = gate orelse return;
    const Ctx = struct {
        ctx: *qs.Context,
        v1: *const V1Compiled,
        x: qs.Tensor,
        y: qs.Tensor,
        format: ?f3.Format,
        grid: [3]u32,
        tg: [3]u32,
    };
    var rc: Ctx = .{ .ctx = ctx, .v1 = &v1, .x = x, .y = y2.view, .format = rot_fmt, .grid = v1_grid, .tg = v1_tg };
    const encOld = struct {
        fn run(c: *Ctx, enc: *qs.Encoder) anyerror!void {
            try qmlx.custom_kernel.dispatchPsoRw(c.ctx.dev, &c.ctx.pipelines, enc, c.v1.pso, c.v1.gen.shape_infos, &.{c.x}, &.{c.y}, c.grid, c.tg, null);
        }
    }.run;
    const encNew = struct {
        fn run(c: *Ctx, enc: *qs.Encoder) anyerror!void {
            _ = try f3.encodeHint8RotHFc(c.ctx.dev, &c.ctx.pipelines, enc, .{ .x = c.x, .x_rot = c.y, .format = c.format });
        }
    }.run;
    const parity = [_]harness.ParityBuffer{harness.parityBuffer("x_rot", y2.view)};
    const gate_cfg: harness.GateConfig = if (m <= 16) .{ .min_cb_ns = 3_000_000.0, .rounds = 9, .max_noise_retries = 4 } else .{};
    _ = try harness.runStandardSpeedRow(allocator, g, ctx, label, &rc, encOld, encNew, &parity, gate_cfg);
}

fn runF3Mutants(allocator: std.mem.Allocator, ctx: *qs.Context, arena: *qs.Arena) !void {
    const MutCtx = struct {
        x: qs.Tensor,
        out0: qs.Tensor,
        out1: ?qs.Tensor,
        k_dim: u32,
        m_rows: u32,
        x_slot: u32,
        o0_slot: u32,
        o1_slot: ?u32,
        p_slot: u32,
        grid: [3]u32,
        tg: [3]u32,
        is_rot64: bool,
    };
    const dispatchMut = struct {
        fn run(c: *qs.Context, pso: qs.Pipeline, u: MutCtx) anyerror!void {
            var cb = try c.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            const p: f3g.F3QuantParams = .{ .m_rows = u.m_rows, .k_dim = u.k_dim };
            if (u.is_rot64) {
                const facts: qs.op_contract.Facts(f3.RotHArg) = .init(.{
                    .x = u.x.facts(),
                    .x_rot = u.out0.facts(),
                });
                const v = try qs.op_contract.validate(&f3.HINT8_ROT_H_CONTRACT, .metal, &facts, .{ .h = 64, .scale = .row });
                try enc.bindPipeline(v.ticket(), pso);
                try enc.setTensorReadOnly(u.x, u.x_slot);
                try enc.setTensor(u.out0, u.o0_slot);
                try enc.setValue(f3g.F3QuantParams, &p, u.p_slot);
                try enc.launchThreadgroups(v.ticket(), u.grid, u.tg);
            } else {
                const facts: qs.op_contract.Facts(f3.QuantF3Arg) = .init(.{
                    .x = u.x.facts(),
                    .q = u.out0.facts(),
                    .s = u.out1.?.facts(),
                    .x_rot = null,
                });
                const v = try qs.op_contract.validate(&f3.QUANT_F3_CONTRACT, .metal, &facts, .{ .format = .{ .h = 256, .scale = .row } });
                try enc.bindPipeline(v.ticket(), pso);
                try enc.setTensorReadOnly(u.x, u.x_slot);
                try enc.setTensor(u.out0, u.o0_slot);
                try enc.setTensor(u.out1.?, u.o1_slot.?);
                try enc.setValue(f3g.F3QuantParams, &p, u.p_slot);
                try enc.launchThreadgroups(v.ticket(), u.grid, u.tg);
            }
            enc.end();
            _ = try cb.commitAndWait();
        }
    }.run;

    // 1. QuantRowRfCore mutant (scale divisor + butterfly stage at DeepSeek K=5120)
    {
        try arena.reset();
        const m: u32 = 8;
        const k: u32 = 5120;
        const x = try arena.allocTensor(&.{ @intCast(m), @intCast(k) }, .bfloat16);
        fillInput(x, 0xF3A1, 1.5, false, k);
        const sgn = try arena.allocTensor(&.{@intCast(k)}, .float32);
        fillSignTable(sgn.hostSlice(f32).?);
        const q1 = try harness.allocGuardedTensor(arena, &.{ @intCast(m), @intCast(k) }, .int8, false);
        const q2 = try harness.allocGuardedTensor(arena, &.{ @intCast(m), @intCast(k) }, .int8, true);
        const s1 = try harness.allocGuardedTensor(arena, &.{@intCast(m)}, .float32, false);
        const s2 = try harness.allocGuardedTensor(arena, &.{@intCast(m)}, .float32, true);
        var v1 = try compileV1Quant(allocator, ctx, k, 256, 0, 0, .bfloat16, null, &.{ x, sgn }, &.{ q1.view, s1.view });
        defer v1.deinit(allocator);
        {
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            try qmlx.custom_kernel.dispatchPsoRw(ctx.dev, &ctx.pipelines, &enc, v1.pso, v1.gen.shape_infos, &.{ x, sgn }, &.{ q1.view, s1.view }, .{ m * 256, 1, 1 }, .{ 256, 1, 1 }, null);
            enc.end();
            _ = try cb.commitAndWait();
        }
        const root = f3g.graph_quant_rf_h256_bf16.single;
        const outputs = [_]harness.OutputPair{
            .{ .name = "q", .v1 = q1, .v2 = q2 },
            .{ .name = "s", .v1 = s1, .v2 = s2 },
        };
        const cases = [_]harness.MutantExpectation{
            .{
                .patch = .{
                    .name = "rf_h256_scale_div_126",
                    .site_class = .sign_or_scale,
                    .needle = "out.sv = qs_floor_scale_f32(metal::precise::divide(a, 127.0f), floor_s);",
                    .replacement = "out.sv = qs_floor_scale_f32(metal::precise::divide(a, 126.0f), floor_s);",
                },
                .killed_outputs = &.{ .{ .output_idx = 0, .min_kills = 100 }, .{ .output_idx = 1, .min_kills = 4 } },
                .min_total_kills = 104,
            },
            .{
                .patch = .{
                    .name = "rf_h256_shuf16_to_8",
                    .site_class = .reduction,
                    .needle = "if ((kFixedH >= RR * 32) || (RR * 16 < H)) shuf(16u);",
                    .replacement = "if ((kFixedH >= RR * 32) || (RR * 16 < H)) shuf(8u);",
                },
                .killed_outputs = &.{.{ .output_idx = 0, .min_kills = 1000 }},
                .min_total_kills = 1000,
            },
        };
        try harness.runGpuMutantSuite(
            MutCtx,
            allocator,
            ctx,
            "QuantRowRfCore_H256",
            fusion_gen.quant_rf_h256_bf16_metal_fn,
            fusion_gen.quant_rf_h256_bf16_metal_msl,
            fusion_gen.quant_rf_h256_bf16_metal_math_mode,
            &outputs,
            &cases,
            .{
                .x = x,
                .out0 = q2.view,
                .out1 = s2.view,
                .k_dim = k,
                .m_rows = m,
                .x_slot = comptime quant.common.bufSlot(root, "x"),
                .o0_slot = comptime quant.common.bufSlot(root, "q"),
                .o1_slot = comptime quant.common.bufSlot(root, "s"),
                .p_slot = comptime quant.common.paramsSlot(root),
                .grid = .{ m, 1, 1 },
                .tg = .{ 256, 1, 1 },
                .is_rot64 = false,
            },
            dispatchMut,
        );
        std.debug.print("[F3-MUTANT 1/2] QuantRowRfCore H=256 K=5120 (2/2 mutants + dual controls) PASS\n", .{});

        // The two places where v1 loses a NaN. The reference is this kernel's own output, which `checkNonFinite`
        // checks; v1 has no right answer here.
        for (0..NF_ROWS) |r| plantNonFinite(x, @intCast(r), k, k - 256);
        {
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            _ = try f3.encodeQuantI8(ctx.dev, &ctx.pipelines, &enc, .{ .x = x, .q = q1.view, .s = s1.view, .format = .{ .h = 256, .scale = .row } });
            enc.end();
            _ = try cb.commitAndWait();
        }
        const nan_cases = [_]harness.MutantExpectation{
            .{
                .patch = .{
                    .name = "rf_h256_float_floor_drops_nan",
                    .site_class = .sign_or_scale,
                    .needle = "out.sv = qs_floor_scale_f32(metal::precise::divide(a, 127.0f), floor_s);",
                    .replacement = "out.sv = metal::max(metal::precise::divide(a, 127.0f), floor_s);",
                },
                .killed_outputs = &.{.{ .output_idx = 1, .min_kills = 3 }},
                .min_total_kills = 3,
            },
            .{
                .patch = .{
                    .name = "rf_h256_max_drops_nan",
                    .site_class = .reduction,
                    .needle = "return metal::max(acc, u);",
                    .replacement = "return (u > 0x7F800000u) ? acc : metal::max(acc, u);",
                },
                .killed_outputs = &.{.{ .output_idx = 1, .min_kills = 3 }},
                .min_total_kills = 3,
            },
        };
        try harness.runGpuMutantSuite(
            MutCtx,
            allocator,
            ctx,
            "QuantRowRfCore_H256_NaN",
            fusion_gen.quant_rf_h256_bf16_metal_fn,
            fusion_gen.quant_rf_h256_bf16_metal_msl,
            fusion_gen.quant_rf_h256_bf16_metal_math_mode,
            &outputs,
            &nan_cases,
            .{
                .x = x,
                .out0 = q2.view,
                .out1 = s2.view,
                .k_dim = k,
                .m_rows = m,
                .x_slot = comptime quant.common.bufSlot(root, "x"),
                .o0_slot = comptime quant.common.bufSlot(root, "q"),
                .o1_slot = comptime quant.common.bufSlot(root, "s"),
                .p_slot = comptime quant.common.paramsSlot(root),
                .grid = .{ m, 1, 1 },
                .tg = .{ 256, 1, 1 },
                .is_rot64 = false,
            },
            dispatchMut,
        );
        std.debug.print("[F3-MUTANT NaN] QuantRowRfCore H=256 K=5120 (2/2 NaN-dropping mutants) PASS\n", .{});
    }

    // 2. Hint8RotCore H=64 mutant (`inv_s64` scale at Inkling 2 K=1152)
    {
        try arena.reset();
        const m: u32 = 4;
        const k: u32 = 1152;
        const x = try arena.allocTensor(&.{ @intCast(m), @intCast(k) }, .bfloat16);
        fillInput(x, 0xF3B2, 1.5, false, k);
        const y1 = try harness.allocGuardedTensor(arena, &.{ @intCast(m), @intCast(k) }, .bfloat16, false);
        const y2 = try harness.allocGuardedTensor(arena, &.{ @intCast(m), @intCast(k) }, .bfloat16, true);
        var v1 = try compileV1Rotate(allocator, ctx, 64, .bfloat16, .bfloat16, &.{x}, &.{y1.view});
        defer v1.deinit(allocator);
        {
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            try qmlx.custom_kernel.dispatchPsoRw(ctx.dev, &ctx.pipelines, &enc, v1.pso, v1.gen.shape_infos, &.{x}, &.{y1.view}, .{ ((k / 64 + 3) / 4) * 128, m, 1 }, .{ 128, 1, 1 }, null);
            enc.end();
            _ = try cb.commitAndWait();
        }
        const root = f3g.graph_quant_hint8_rot_h64_bf16.single;
        const outputs = [_]harness.OutputPair{.{ .name = "x_rot", .v1 = y1, .v2 = y2 }};
        const cases = [_]harness.MutantExpectation{
            .{
                .patch = .{
                    .name = "rot_h64_inv_scale",
                    .site_class = .sign_or_scale,
                    .needle = "::qs_fwht::scale_vec2(v0, v1, as_type<float>(0x3E000000u));",
                    .replacement = "::qs_fwht::scale_vec2(v0, v1, as_type<float>(0x3D800000u));",
                },
                .killed_outputs = &.{.{ .output_idx = 0, .min_kills = 1000 }},
                .min_total_kills = 1000,
            },
        };
        try harness.runGpuMutantSuite(
            MutCtx,
            allocator,
            ctx,
            "Hint8RotCore_H64",
            fusion_gen.quant_hint8_rot_h64_bf16_metal_fn,
            fusion_gen.quant_hint8_rot_h64_bf16_metal_msl,
            fusion_gen.quant_hint8_rot_h64_bf16_metal_math_mode,
            &outputs,
            &cases,
            .{
                .x = x,
                .out0 = y2.view,
                .out1 = null,
                .k_dim = k,
                .m_rows = m,
                .x_slot = comptime quant.common.bufSlot(root, "x"),
                .o0_slot = comptime quant.common.bufSlot(root, "x_rot"),
                .o1_slot = null,
                .p_slot = comptime quant.common.paramsSlot(root),
                .grid = .{ (k / 64 + 3) / 4, m, 1 },
                .tg = .{ 128, 1, 1 },
                .is_rot64 = true,
            },
            dispatchMut,
        );
        std.debug.print("[F3-MUTANT 2/2] Hint8RotCore H=64 K=1152 (1/1 mutant + dual controls) PASS\n", .{});
    }
}

test "gpu-f3-quant-parity: all 23 Option-B quant/rot graphs 0-ULP + tails + f64 oracle + Fc guard + mutants" {
    const allocator = std.testing.allocator;
    var ctx = try qs.Context.init(allocator);
    defer ctx.deinit();
    var arena = try ctx.createArena(160 * 1024 * 1024);
    defer arena.deinit();

    // 0. Verify fail-closed encode*Fc refuses un-prewarmed pipeline (error.PipelineNotPrepared)
    {
        try arena.reset();
        const x = try arena.allocTensor(&.{ 4, 768 }, .bfloat16);
        const q = try arena.allocTensor(&.{ 4, 768 }, .int8);
        const s = try arena.allocTensor(&.{4}, .float32);
        var cb = try ctx.beginCommandBuffer(false);
        var enc = try cb.beginCompute();
        try std.testing.expectError(error.PipelineNotPrepared, f3.encodeQuantSmallMRfFc(ctx.dev, &ctx.pipelines, &enc, .{ .x = x, .q = q, .s = s }));
        enc.end();
        _ = try cb.commitAndWait();
        _ = try f3.prewarmQuantSmallMRfFc(ctx.dev, &ctx.pipelines, 768);
        var cb2 = try ctx.beginCommandBuffer(false);
        var enc2 = try cb2.beginCompute();
        _ = try f3.encodeQuantSmallMRfFc(ctx.dev, &ctx.pipelines, &enc2, .{ .x = x, .q = q, .s = s });
        enc2.end();
        _ = try cb2.commitAndWait();
    }

    // 1. Small-M (B256F generic + RF across M tails and K <= 16384)
    try checkSmallMPair(allocator, &ctx, &arena, "smallm_b256_m1_k512", true, 1, 512, 0x101, true, null);
    try checkSmallMPair(allocator, &ctx, &arena, "smallm_b256_m17_k1024", true, 17, 1024, 0x102, false, null);
    try checkSmallMPair(allocator, &ctx, &arena, "smallm_b256_m64_k4096", true, 64, 4096, 0x103, true, null);
    try checkSmallMPair(allocator, &ctx, &arena, "smallm_b256_m5_k16384", true, 5, 16384, 0x108, false, null);
    try checkSmallMPair(allocator, &ctx, &arena, "smallm_rf_m1_k256", false, 1, 256, 0x104, true, null);
    try checkSmallMPair(allocator, &ctx, &arena, "smallm_rf_m8_k2304", false, 8, 2304, 0x105, true, null);
    try checkSmallMPair(allocator, &ctx, &arena, "smallm_rf_m33_k6912", false, 33, 6912, 0x106, false, null);
    try checkSmallMPair(allocator, &ctx, &arena, "smallm_rf_m7_k16384", false, 7, 16384, 0x107, true, null);

    // 2. General B=256 (all 9 new B=256 graphs + existing `quant_b256_generic_bf16` + K=16384 + tails)
    try checkQuantPair(allocator, &ctx, &arena, "b256_generic_bf16_k512", 19, 512, 256, 256, 0, .bfloat16, null, 0x201, true, null);
    try checkQuantPair(allocator, &ctx, &arena, "b256_generic_bf16_k16384", 5, 16384, 256, 256, 0, .bfloat16, null, 0x202, false, null);
    try checkQuantPair(allocator, &ctx, &arena, "b256_r1_gen_f32_k2048", 17, 2048, 256, 256, 0, .float32, null, 0x203, true, null);
    try checkQuantPair(allocator, &ctx, &arena, "b256_r1_gen_f32_k16384", 5, 16384, 256, 256, 0, .float32, null, 0x213, false, null);
    try checkQuantPair(allocator, &ctx, &arena, "b256_fast_gen_bf16_m515_k512", 515, 512, 256, 256, 1, .bfloat16, null, 0x204, true, null);
    try checkQuantPair(allocator, &ctx, &arena, "b256_fast_gen_bf16_m515_k16384", 515, 16384, 256, 256, 1, .bfloat16, null, 0x214, false, null);
    try checkQuantPair(allocator, &ctx, &arena, "b256_fast_gen_f32_m515_k2048", 515, 2048, 256, 256, 1, .float32, null, 0x20B, true, null);
    try checkQuantPair(allocator, &ctx, &arena, "b256_fast_gen_f32_m515_k16384", 515, 16384, 256, 256, 1, .float32, null, 0x21B, false, null);
    try checkQuantPair(allocator, &ctx, &arena, "b256_r1_rot_bf16_bf16_k2048", 17, 2048, 256, 256, 0, .bfloat16, .bfloat16, 0x205, true, null);
    try checkQuantPair(allocator, &ctx, &arena, "b256_r1_rot_bf16_bf16_k16384", 5, 16384, 256, 256, 0, .bfloat16, .bfloat16, 0x215, false, null);
    try checkQuantPair(allocator, &ctx, &arena, "b256_r1_rot_bf16_f32_k2048", 17, 2048, 256, 256, 0, .bfloat16, .float32, 0x206, false, null);
    try checkQuantPair(allocator, &ctx, &arena, "b256_r1_rot_bf16_f32_k16384", 5, 16384, 256, 256, 0, .bfloat16, .float32, 0x216, false, null);
    try checkQuantPair(allocator, &ctx, &arena, "b256_fast_rot_bf16_bf16_m515", 515, 2048, 256, 256, 1, .bfloat16, .bfloat16, 0x207, true, null);
    try checkQuantPair(allocator, &ctx, &arena, "b256_fast_rot_bf16_bf16_k16384", 515, 16384, 256, 256, 1, .bfloat16, .bfloat16, 0x217, false, null);
    try checkQuantPair(allocator, &ctx, &arena, "b256_fast_rot_bf16_f32_m515", 515, 2048, 256, 256, 1, .bfloat16, .float32, 0x208, false, null);
    try checkQuantPair(allocator, &ctx, &arena, "b256_fast_rot_bf16_f32_k16384", 515, 16384, 256, 256, 1, .bfloat16, .float32, 0x218, false, null);
    try checkQuantPair(allocator, &ctx, &arena, "r0_b256_r1_bf16_k2048", 17, 2048, 0, 256, 0, .bfloat16, null, 0x209, true, null);
    try checkQuantPair(allocator, &ctx, &arena, "r0_b256_r1_bf16_k16384", 5, 16384, 0, 256, 0, .bfloat16, null, 0x219, false, null);
    try checkQuantPair(allocator, &ctx, &arena, "r0_b256_r1_f32_k2048", 17, 2048, 0, 256, 0, .float32, null, 0x20A, true, null);
    try checkQuantPair(allocator, &ctx, &arena, "r0_b256_r1_f32_k16384", 5, 16384, 0, 256, 0, .float32, null, 0x21A, false, null);

    // 2b. Non-finite input: every quantizer keeps it in the scale
    try checkNonFinite(&ctx, &arena);
    // v1 gives a NaN block a finite scale: the wrong result that these kernels must not have. Its other blocks match.
    for ([_]qs.DType{ .bfloat16, .float32 }) |dt| {
        try arena.reset();
        const m: u32 = 4;
        const k: u32 = 512;
        const x = try arena.allocTensor(&.{ @intCast(m), @intCast(k) }, dt);
        fillInput(x, 0x2AA1, 1.5, false, k);
        // Row 1, lane 3 (8 elements all NaN); row 2, entire 256-element block all NaN
        plantAllNanLane(x, 1, k, 3);
        for (0..32) |ln| plantAllNanLane(x, 2, k, @intCast(ln));
        const sgn = try arena.allocTensor(&.{@intCast(k)}, .float32);
        fillSignTable(sgn.hostSlice(f32).?);
        const q1 = try harness.allocGuardedTensor(&arena, &.{ @intCast(m), @intCast(k) }, .int8, false);
        const q2 = try harness.allocGuardedTensor(&arena, &.{ @intCast(m), @intCast(k) }, .int8, true);
        const s1 = try harness.allocGuardedTensor(&arena, &.{ 2, @intCast(m) }, .float32, false);
        const s2 = try harness.allocGuardedTensor(&arena, &.{ 2, @intCast(m) }, .float32, true);
        var v1 = try compileV1Quant(allocator, &ctx, k, 0, 256, 0, dt, null, &.{ x, sgn }, &.{ q1.view, s1.view });
        defer v1.deinit(allocator);
        var cb = try ctx.beginCommandBuffer(false);
        var enc = try cb.beginCompute();
        try qmlx.custom_kernel.dispatchPsoRw(ctx.dev, &ctx.pipelines, &enc, v1.pso, v1.gen.shape_infos, &.{ x, sgn }, &.{ q1.view, s1.view }, .{ m * 256, 1, 1 }, .{ 256, 1, 1 }, null);
        _ = try f3.encodeQuantI8(ctx.dev, &ctx.pipelines, &enc, .{ .x = x, .q = q2.view, .s = s2.view, .format = .{ .h = 0, .scale = .block, .b = 256 } });
        enc.end();
        _ = try cb.commitAndWait();
        const v1_s = s1.view.hostSlice(f32).?;
        const v2_s = s2.view.hostSlice(f32).?;
        for (0..2 * m) |i| {
            const planted = i == 1 or i == 2; // block 0 of rows 1 and 2 (scales are [K / 256, M])
            if (planted) {
                try std.testing.expect(std.math.isFinite(v1_s[i]));
                try std.testing.expect(std.math.isNan(v2_s[i]));
                continue;
            }
            try std.testing.expectEqual(@as(u32, @bitCast(v1_s[i])), @as(u32, @bitCast(v2_s[i])));
            const row = i % m;
            const at = row * k + (i / m) * 256;
            try std.testing.expectEqualSlices(i8, q1.view.hostSlice(i8).?[at..][0..256], q2.view.hostSlice(i8).?[at..][0..256]);
        }
    }

    // 3. General B=0 RF (all 7 new RF graphs, incl. K=16384 for EVERY graph)
    try checkQuantPair(allocator, &ctx, &arena, "rf_h256_bf16_k1280", 13, 1280, 256, 0, 0, .bfloat16, null, 0x301, true, null);
    try checkQuantPair(allocator, &ctx, &arena, "rf_h256_bf16_k2304", 15, 2304, 256, 0, 0, .bfloat16, null, 0x302, false, null);
    try checkQuantPair(allocator, &ctx, &arena, "rf_h256_bf16_k5120", 17, 5120, 256, 0, 0, .bfloat16, null, 0x303, true, null);
    try checkQuantPair(allocator, &ctx, &arena, "rf_h256_bf16_k8192", 11, 8192, 256, 0, 0, .bfloat16, null, 0x304, false, null);
    try checkQuantPair(allocator, &ctx, &arena, "rf_h256_bf16_k16384", 9, 16384, 256, 0, 0, .bfloat16, null, 0x305, true, null);
    try checkQuantPair(allocator, &ctx, &arena, "rf_h256_f32_k2304", 11, 2304, 256, 0, 0, .float32, null, 0x306, true, null);
    try checkQuantPair(allocator, &ctx, &arena, "rf_h256_f32_k16384", 5, 16384, 256, 0, 0, .float32, null, 0x316, false, null);
    try checkQuantPair(allocator, &ctx, &arena, "rf_h256_rot_bf16_bf16_k2048", 17, 2048, 256, 0, 0, .bfloat16, .bfloat16, 0x307, true, null);
    try checkQuantPair(allocator, &ctx, &arena, "rf_h256_rot_bf16_bf16_k16384", 5, 16384, 256, 0, 0, .bfloat16, .bfloat16, 0x317, false, null);
    try checkQuantPair(allocator, &ctx, &arena, "rf_h256_rot_bf16_f32_k2048", 17, 2048, 256, 0, 0, .bfloat16, .float32, 0x308, false, null);
    try checkQuantPair(allocator, &ctx, &arena, "rf_h256_rot_bf16_f32_k16384", 5, 16384, 256, 0, 0, .bfloat16, .float32, 0x318, false, null);
    try checkQuantPair(allocator, &ctx, &arena, "rf_h64_f32_k64", 7, 64, 64, 0, 0, .float32, null, 0x309, true, null);
    try checkQuantPair(allocator, &ctx, &arena, "rf_h64_f32_k1152", 19, 1152, 64, 0, 0, .float32, null, 0x30A, true, null);
    try checkQuantPair(allocator, &ctx, &arena, "rf_h64_f32_k16384", 5, 16384, 64, 0, 0, .float32, null, 0x30B, false, null);
    try checkQuantPair(allocator, &ctx, &arena, "rf_r0_bf16_rr8_k2048", 17, 2048, 0, 0, 0, .bfloat16, null, 0x30C, true, null);
    try checkQuantPair(allocator, &ctx, &arena, "rf_r0_bf16_rr8_k16384", 5, 16384, 0, 0, 0, .bfloat16, null, 0x31C, false, null);
    try checkQuantPair(allocator, &ctx, &arena, "rf_r0_f32_rr8_k2048", 17, 2048, 0, 0, 0, .float32, null, 0x30E, true, null);
    try checkQuantPair(allocator, &ctx, &arena, "rf_r0_f32_rr8_k16384", 5, 16384, 0, 0, 0, .float32, null, 0x31E, false, null);

    // 4. STEP 1 Rotate H=64 & H=256 (all 11 new rotate graphs + H=256 generic + K=16384)
    try checkRotPair(allocator, &ctx, &arena, "rot_h64_bf16_k1152", 16, 1152, 64, .bfloat16, .bfloat16, 0x401, null);
    try checkRotPair(allocator, &ctx, &arena, "rot_h64_f16_k1152", 16, 1152, 64, .bfloat16, .float16, 0x402, null);
    try checkRotPair(allocator, &ctx, &arena, "rot_h64_f32_k1152", 16, 1152, 64, .bfloat16, .float32, 0x403, null);
    try checkRotPair(allocator, &ctx, &arena, "rot_h64_bf16_k64", 3, 64, 64, .bfloat16, .bfloat16, 0x404, null);
    try checkRotPair(allocator, &ctx, &arena, "rot_h64_bf16_k16384", 4, 16384, 64, .bfloat16, .bfloat16, 0x414, null);
    try checkRotPair(allocator, &ctx, &arena, "rot_h64_f16_f16_k1152", 16, 1152, 64, .float16, .float16, 0x406, null);
    try checkRotPair(allocator, &ctx, &arena, "rot_h64_f16_f16_k16384", 4, 16384, 64, .float16, .float16, 0x416, null);
    try checkRotPair(allocator, &ctx, &arena, "rot_h64_f32_f32_k1152", 16, 1152, 64, .float32, .float32, 0x407, null);
    try checkRotPair(allocator, &ctx, &arena, "rot_h64_f32_f32_k16384", 4, 16384, 64, .float32, .float32, 0x417, null);
    try checkRotPair(allocator, &ctx, &arena, "rot_h256_bf16_k2304", 9, 2304, 256, .bfloat16, .bfloat16, 0x405, null);
    try checkRotPair(allocator, &ctx, &arena, "rot_h256_f16_bf16_k2048", 16, 2048, 256, .float16, .bfloat16, 0x40A, null);
    try checkRotPair(allocator, &ctx, &arena, "rot_h256_f16_bf16_k16384", 4, 16384, 256, .float16, .bfloat16, 0x41A, null);
    try checkRotPair(allocator, &ctx, &arena, "rot_h256_f16_f16_k2304", 16, 2304, 256, .float16, .float16, 0x408, null);
    try checkRotPair(allocator, &ctx, &arena, "rot_h256_f16_f16_k16384", 4, 16384, 256, .float16, .float16, 0x418, null);
    try checkRotPair(allocator, &ctx, &arena, "rot_h256_f16_f32_k2048", 16, 2048, 256, .float16, .float32, 0x40B, null);
    try checkRotPair(allocator, &ctx, &arena, "rot_h256_f16_f32_k16384", 4, 16384, 256, .float16, .float32, 0x41B, null);
    try checkRotPair(allocator, &ctx, &arena, "rot_h256_f32_bf16_k2048", 16, 2048, 256, .float32, .bfloat16, 0x40C, null);
    try checkRotPair(allocator, &ctx, &arena, "rot_h256_f32_bf16_k16384", 4, 16384, 256, .float32, .bfloat16, 0x41C, null);
    try checkRotPair(allocator, &ctx, &arena, "rot_h256_f32_f16_k2048", 16, 2048, 256, .float32, .float16, 0x40D, null);
    try checkRotPair(allocator, &ctx, &arena, "rot_h256_f32_f16_k16384", 4, 16384, 256, .float32, .float16, 0x41D, null);
    try checkRotPair(allocator, &ctx, &arena, "rot_h256_f32_f32_k2304", 16, 2304, 256, .float32, .float32, 0x409, null);
    try checkRotPair(allocator, &ctx, &arena, "rot_h256_f32_f32_k16384", 4, 16384, 256, .float32, .float32, 0x419, null);

    // 5. Independent f64 oracle (`w8a8_block_f64`) on DeepSeek K=5120 H256 RF and Inkling2 K=1152 H64 RF
    {
        try arena.reset();
        const m: usize = 7;
        const k: usize = 5120;
        const x = try arena.allocTensor(&.{ @intCast(m), @intCast(k) }, .bfloat16);
        fillInput(x, 0xF64A, 2.0, true, k);
        const x_f32 = try allocator.alloc(f32, m * k);
        defer allocator.free(x_f32);
        for (x.hostSlice(u16).?, 0..) |b, i| x_f32[i] = harness.bf16BitsToF32(b);
        var qref = try bf64.quantize(allocator, .{ .h = 256, .scale = .row, .b = 0, .wrow = false }, .x, x_f32, m, k, true);
        defer qref.deinit(allocator);
        const qg = try harness.allocGuardedTensor(&arena, &.{ @intCast(m), @intCast(k) }, .int8, true);
        const sg = try harness.allocGuardedTensor(&arena, &.{@intCast(m)}, .float32, true);
        var cb = try ctx.beginCommandBuffer(false);
        var enc = try cb.beginCompute();
        _ = try f3.encodeQuantI8(ctx.dev, &ctx.pipelines, &enc, .{ .x = x, .q = qg.view, .s = sg.view, .format = .{ .h = 256, .scale = .row } });
        enc.end();
        _ = try cb.commitAndWait();
        try std.testing.expectEqualSlices(i8, qref.q, qg.view.hostSlice(i8).?);
        try std.testing.expectEqualSlices(f32, qref.s, sg.view.hostSlice(f32).?);
    }
    {
        try arena.reset();
        const m: usize = 7;
        const k: usize = 1152;
        const x = try arena.allocTensor(&.{ @intCast(m), @intCast(k) }, .float32);
        fillInput(x, 0xF64B, 2.0, true, k);
        var qref = try bf64.quantize(allocator, .{ .h = 64, .scale = .row, .b = 0, .wrow = false }, .w, x.hostSlice(f32).?, m, k, true);
        defer qref.deinit(allocator);
        const qg = try harness.allocGuardedTensor(&arena, &.{ @intCast(m), @intCast(k) }, .int8, true);
        const sg = try harness.allocGuardedTensor(&arena, &.{@intCast(m)}, .float32, true);
        var cb = try ctx.beginCommandBuffer(false);
        var enc = try cb.beginCompute();
        _ = try f3.encodeQuantI8(ctx.dev, &ctx.pipelines, &enc, .{ .x = x, .q = qg.view, .s = sg.view, .format = .{ .h = 64, .scale = .row } });
        enc.end();
        _ = try cb.commitAndWait();
        try std.testing.expectEqualSlices(i8, qref.q, qg.view.hostSlice(i8).?);
        try std.testing.expectEqualSlices(f32, qref.s, sg.view.hostSlice(f32).?);
    }

    // 6. GPU core-math mutants
    try runF3Mutants(allocator, &ctx, &arena);
    std.debug.print("[F3-PARITY] All 29 Option-B quant/rot graphs + K=16384 + NaN-lane + f64 oracles + Fc guard + mutants PASS\n", .{});
}

test "gpu-f3-quant-speed: Option-B caller-shape M5 Ultra speed gate" {
    try harness.initSpeedGate();
    var speed_done = false;
    defer if (!speed_done) harness.unwindSpeedGate();

    const allocator = std.testing.allocator;
    var ctx = try qs.Context.init(allocator);
    defer ctx.deinit();
    var arena = try ctx.createArena(256 * 1024 * 1024);
    defer arena.deinit();
    var gate: harness.SpeedGate = .{};

    // DeepSeek (`ds41_hint8`) I8-H256-RF bf16 wide prefill (`pf_int8.zig` TRUNK_ROWS=1024 for K=5120/8192/16384;
    // `deepseek_v41.zig` wide prompt prefill wo_a & Engram wkv_h8 for K=1280/2048; decode M=1/4 never calls quantizeI8 RF) (5 rows)
    try checkQuantPair(allocator, &ctx, &arena, "ds41_rf_h256_bf16_m512_k5120", 512, 5120, 256, 0, 0, .bfloat16, null, 0x503, false, &gate);
    try checkQuantPair(allocator, &ctx, &arena, "ds41_rf_h256_bf16_m512_k8192", 512, 8192, 256, 0, 0, .bfloat16, null, 0x506, false, &gate);
    try checkQuantPair(allocator, &ctx, &arena, "ds41_rf_h256_bf16_m256_k16384", 256, 16384, 256, 0, 0, .bfloat16, null, 0x509, false, &gate);
    try checkQuantPair(allocator, &ctx, &arena, "ds41_rf_h256_bf16_m256_k2048", 256, 2048, 256, 0, 0, .bfloat16, null, 0x50C, false, &gate);
    try checkQuantPair(allocator, &ctx, &arena, "ds41_rf_h256_bf16_m512_k1280", 512, 1280, 256, 0, 0, .bfloat16, null, 0x50D, false, &gate);

    // Non-2048 B=256 prefill & head.w f32 under served TNX_QUANT_FAST=1 (qwen4 ple/moe K=1024, ds41 K=5120) (4 rows)
    try checkQuantPair(allocator, &ctx, &arena, "ds41_b256_generic_bf16_m64_k5120", 64, 5120, 256, 256, 0, .bfloat16, null, 0x50E, false, &gate);
    try checkQuantPair(allocator, &ctx, &arena, "ds41_b256_fast_bf16_m512_k5120", 512, 5120, 256, 256, 1, .bfloat16, null, 0x50F, false, &gate);
    try checkQuantPair(allocator, &ctx, &arena, "qwen4_b256_fast_bf16_m512_k1024", 512, 1024, 256, 256, 1, .bfloat16, null, 0x534, false, &gate);
    try checkQuantPair(allocator, &ctx, &arena, "ds41_head_b256_fast_f32_m4096_k5120", 4096, 5120, 256, 256, 1, .float32, null, 0x510, false, &gate);

    // Qwen4 (`qwen4_hint8`) shapes under served TNX_QUANT_FAST=1 & MOE_QUANT_WITH_ROT=1
    // (`hint8_moe.zig:4388` requires m > 16 for quantizeI8WithRot; DEC_MAX_M=512; M=1 never reaches quantizeI8WithRot) (21 rows)
    try checkSmallMPair(allocator, &ctx, &arena, "qwen4_smallm_b256_bf16_m16_k512", true, 16, 512, 0x511, false, &gate);
    try checkQuantPair(allocator, &ctx, &arena, "qwen4_b256_r1_f32_m64_k2048", 64, 2048, 256, 256, 0, .float32, null, 0x512, false, &gate);
    try checkQuantPair(allocator, &ctx, &arena, "qwen4_b256_fast_f32_m512_k2048", 512, 2048, 256, 256, 1, .float32, null, 0x513, false, &gate);
    try checkQuantPair(allocator, &ctx, &arena, "qwen4_b256_r1_rot_bf16_bf16_m32_k2048", 32, 2048, 256, 256, 0, .bfloat16, .bfloat16, 0x514, false, &gate);
    try checkQuantPair(allocator, &ctx, &arena, "qwen4_b256_r1_rot_bf16_bf16_m64_k2048", 64, 2048, 256, 256, 0, .bfloat16, .bfloat16, 0x515, false, &gate);
    try checkQuantPair(allocator, &ctx, &arena, "qwen4_b256_r1_rot_bf16_f32_m32_k2048", 32, 2048, 256, 256, 0, .bfloat16, .float32, 0x516, false, &gate);
    try checkQuantPair(allocator, &ctx, &arena, "qwen4_b256_r1_rot_bf16_f32_m64_k2048", 64, 2048, 256, 256, 0, .bfloat16, .float32, 0x517, false, &gate);
    try checkQuantPair(allocator, &ctx, &arena, "qwen4_b256_fast_rot_bf16_bf16_m512_k2048", 512, 2048, 256, 256, 1, .bfloat16, .bfloat16, 0x535, false, &gate);
    try checkQuantPair(allocator, &ctx, &arena, "qwen4_b256_fast_rot_bf16_bf16_m2048_k2048", 2048, 2048, 256, 256, 1, .bfloat16, .bfloat16, 0x518, false, &gate);
    try checkQuantPair(allocator, &ctx, &arena, "qwen4_b256_fast_rot_bf16_f32_m512_k2048", 512, 2048, 256, 256, 1, .bfloat16, .float32, 0x536, false, &gate);
    try checkQuantPair(allocator, &ctx, &arena, "qwen4_b256_fast_rot_bf16_f32_m2048_k2048", 2048, 2048, 256, 256, 1, .bfloat16, .float32, 0x519, false, &gate);
    try checkQuantPair(allocator, &ctx, &arena, "qwen4_rf_h256_rot_bf16_bf16_m64_k2048", 64, 2048, 256, 0, 0, .bfloat16, .bfloat16, 0x51A, false, &gate);
    try checkQuantPair(allocator, &ctx, &arena, "qwen4_rf_h256_rot_bf16_f32_m64_k2048", 64, 2048, 256, 0, 0, .bfloat16, .float32, 0x51B, false, &gate);
    try checkQuantPair(allocator, &ctx, &arena, "qwen4_r0_b256_bf16_m512_k2048", 512, 2048, 0, 256, 0, .bfloat16, null, 0x51C, false, &gate);
    try checkQuantPair(allocator, &ctx, &arena, "qwen4_r0_b256_f32_m512_k2048", 512, 2048, 0, 256, 0, .float32, null, 0x51D, false, &gate);
    try checkQuantPair(allocator, &ctx, &arena, "qwen4_rf_r0_bf16_rr8_m64_k4096", 64, 4096, 0, 0, 0, .bfloat16, null, 0x51E, false, &gate);
    try checkQuantPair(allocator, &ctx, &arena, "qwen4_rf_r0_f32_rr8_m256_k4096", 256, 4096, 0, 0, 0, .float32, null, 0x520, false, &gate);
    try checkRotPair(allocator, &ctx, &arena, "qwen4_rot_h256_f16_bf16_m16_k2048", 16, 2048, 256, .float16, .bfloat16, 0x530, &gate);
    try checkRotPair(allocator, &ctx, &arena, "qwen4_rot_h256_f16_f32_m16_k2048", 16, 2048, 256, .float16, .float32, 0x531, &gate);
    try checkRotPair(allocator, &ctx, &arena, "qwen4_rot_h256_f32_bf16_m16_k2048", 16, 2048, 256, .float32, .bfloat16, 0x532, &gate);
    try checkRotPair(allocator, &ctx, &arena, "qwen4_rot_h256_f32_f16_m16_k2048", 16, 2048, 256, .float32, .float16, 0x533, &gate);

    // Inkling 2 (`inkling2_hint8`) shapes (10 rows)
    try checkSmallMPair(allocator, &ctx, &arena, "inkling2_smallm_rf_bf16_m8_k2304", false, 8, 2304, 0x522, false, &gate);
    try checkQuantPair(allocator, &ctx, &arena, "inkling2_rf_h256_f32_m256_k2304", 256, 2304, 256, 0, 0, .float32, null, 0x523, false, &gate);
    try checkQuantPair(allocator, &ctx, &arena, "inkling2_rf_h64_f32_m512_k1152", 512, 1152, 64, 0, 0, .float32, null, 0x524, false, &gate);
    try checkRotPair(allocator, &ctx, &arena, "inkling2_rot_h64_bf16_m16_k1152", 16, 1152, 64, .bfloat16, .bfloat16, 0x525, &gate);
    try checkRotPair(allocator, &ctx, &arena, "inkling2_rot_h64_f16_m16_k1152", 16, 1152, 64, .bfloat16, .float16, 0x526, &gate);
    try checkRotPair(allocator, &ctx, &arena, "inkling2_rot_h64_f32_m16_k1152", 16, 1152, 64, .bfloat16, .float32, 0x527, &gate);
    try checkRotPair(allocator, &ctx, &arena, "inkling2_rot_h64_f16_f16_m16_k1152", 16, 1152, 64, .float16, .float16, 0x528, &gate);
    try checkRotPair(allocator, &ctx, &arena, "inkling2_rot_h64_f32_f32_m16_k1152", 16, 1152, 64, .float32, .float32, 0x529, &gate);
    try checkRotPair(allocator, &ctx, &arena, "inkling2_rot_h256_f16_f16_m16_k2304", 16, 2304, 256, .float16, .float16, 0x52A, &gate);
    try checkRotPair(allocator, &ctx, &arena, "inkling2_rot_h256_f32_f32_m16_k2304", 16, 2304, 256, .float32, .float32, 0x52B, &gate);

    try gate.finish(40, "f3_quant_option_b");
    try harness.doneSpeedGate();
    speed_done = true;
}

test "gpu-f3-quant-speed-changed: Option-B changed H=256 and noisy H=64 M5 Ultra re-gate" {
    try harness.initSpeedGate();
    var speed_done = false;
    defer if (!speed_done) harness.unwindSpeedGate();

    const allocator = std.testing.allocator;
    var ctx = try qs.Context.init(allocator);
    defer ctx.deinit();
    var arena = try ctx.createArena(256 * 1024 * 1024);
    defer arena.deinit();
    var gate: harness.SpeedGate = .{};

    // Changed H=256 F3 graphs (`QuantFwht256LutRuntimeKHook` + `QuantRowRfCore` active_nsg) (29 rows)
    try checkQuantPair(allocator, &ctx, &arena, "ds41_rf_h256_bf16_m512_k5120", 512, 5120, 256, 0, 0, .bfloat16, null, 0x503, false, &gate);
    try checkQuantPair(allocator, &ctx, &arena, "ds41_rf_h256_bf16_m512_k8192", 512, 8192, 256, 0, 0, .bfloat16, null, 0x506, false, &gate);
    try checkQuantPair(allocator, &ctx, &arena, "ds41_rf_h256_bf16_m256_k16384", 256, 16384, 256, 0, 0, .bfloat16, null, 0x509, false, &gate);
    try checkQuantPair(allocator, &ctx, &arena, "ds41_rf_h256_bf16_m256_k2048", 256, 2048, 256, 0, 0, .bfloat16, null, 0x50C, false, &gate);
    try checkQuantPair(allocator, &ctx, &arena, "ds41_rf_h256_bf16_m512_k1280", 512, 1280, 256, 0, 0, .bfloat16, null, 0x50D, false, &gate);
    try checkQuantPair(allocator, &ctx, &arena, "ds41_b256_fast_bf16_m512_k5120", 512, 5120, 256, 256, 1, .bfloat16, null, 0x50F, false, &gate);
    try checkQuantPair(allocator, &ctx, &arena, "qwen4_b256_fast_bf16_m512_k1024", 512, 1024, 256, 256, 1, .bfloat16, null, 0x534, false, &gate);
    try checkQuantPair(allocator, &ctx, &arena, "ds41_head_b256_fast_f32_m4096_k5120", 4096, 5120, 256, 256, 1, .float32, null, 0x510, false, &gate);
    try checkSmallMPair(allocator, &ctx, &arena, "qwen4_smallm_b256_bf16_m16_k512", true, 16, 512, 0x511, false, &gate);
    try checkQuantPair(allocator, &ctx, &arena, "qwen4_b256_r1_f32_m64_k2048", 64, 2048, 256, 256, 0, .float32, null, 0x512, false, &gate);
    try checkQuantPair(allocator, &ctx, &arena, "qwen4_b256_fast_f32_m512_k2048", 512, 2048, 256, 256, 1, .float32, null, 0x513, false, &gate);
    try checkQuantPair(allocator, &ctx, &arena, "qwen4_b256_r1_rot_bf16_bf16_m32_k2048", 32, 2048, 256, 256, 0, .bfloat16, .bfloat16, 0x514, false, &gate);
    try checkQuantPair(allocator, &ctx, &arena, "qwen4_b256_r1_rot_bf16_bf16_m64_k2048", 64, 2048, 256, 256, 0, .bfloat16, .bfloat16, 0x515, false, &gate);
    try checkQuantPair(allocator, &ctx, &arena, "qwen4_b256_r1_rot_bf16_f32_m32_k2048", 32, 2048, 256, 256, 0, .bfloat16, .float32, 0x516, false, &gate);
    try checkQuantPair(allocator, &ctx, &arena, "qwen4_b256_r1_rot_bf16_f32_m64_k2048", 64, 2048, 256, 256, 0, .bfloat16, .float32, 0x517, false, &gate);
    try checkQuantPair(allocator, &ctx, &arena, "qwen4_b256_fast_rot_bf16_bf16_m512_k2048", 512, 2048, 256, 256, 1, .bfloat16, .bfloat16, 0x535, false, &gate);
    try checkQuantPair(allocator, &ctx, &arena, "qwen4_b256_fast_rot_bf16_bf16_m2048_k2048", 2048, 2048, 256, 256, 1, .bfloat16, .bfloat16, 0x518, false, &gate);
    try checkQuantPair(allocator, &ctx, &arena, "qwen4_b256_fast_rot_bf16_f32_m512_k2048", 512, 2048, 256, 256, 1, .bfloat16, .float32, 0x536, false, &gate);
    try checkQuantPair(allocator, &ctx, &arena, "qwen4_b256_fast_rot_bf16_f32_m2048_k2048", 2048, 2048, 256, 256, 1, .bfloat16, .float32, 0x519, false, &gate);
    try checkQuantPair(allocator, &ctx, &arena, "qwen4_rf_h256_rot_bf16_bf16_m64_k2048", 64, 2048, 256, 0, 0, .bfloat16, .bfloat16, 0x51A, false, &gate);
    try checkQuantPair(allocator, &ctx, &arena, "qwen4_rf_h256_rot_bf16_f32_m64_k2048", 64, 2048, 256, 0, 0, .bfloat16, .float32, 0x51B, false, &gate);
    try checkRotPair(allocator, &ctx, &arena, "qwen4_rot_h256_f16_bf16_m16_k2048", 16, 2048, 256, .float16, .bfloat16, 0x530, &gate);
    try checkRotPair(allocator, &ctx, &arena, "qwen4_rot_h256_f16_f32_m16_k2048", 16, 2048, 256, .float16, .float32, 0x531, &gate);
    try checkRotPair(allocator, &ctx, &arena, "qwen4_rot_h256_f32_bf16_m16_k2048", 16, 2048, 256, .float32, .bfloat16, 0x532, &gate);
    try checkRotPair(allocator, &ctx, &arena, "qwen4_rot_h256_f32_f16_m16_k2048", 16, 2048, 256, .float32, .float16, 0x533, &gate);
    try checkSmallMPair(allocator, &ctx, &arena, "inkling2_smallm_rf_bf16_m8_k2304", false, 8, 2304, 0x522, false, &gate);
    try checkQuantPair(allocator, &ctx, &arena, "inkling2_rf_h256_f32_m256_k2304", 256, 2304, 256, 0, 0, .float32, null, 0x523, false, &gate);
    try checkRotPair(allocator, &ctx, &arena, "inkling2_rot_h256_f16_f16_m16_k2304", 16, 2304, 256, .float16, .float16, 0x52A, &gate);
    try checkRotPair(allocator, &ctx, &arena, "inkling2_rot_h256_f32_f32_m16_k2304", 16, 2304, 256, .float32, .float32, 0x52B, &gate);

    // Changed QuantRowRfCore H=0/H=64 rows (`active_nsg` guard) (3 rows)
    try checkQuantPair(allocator, &ctx, &arena, "qwen4_rf_r0_bf16_rr8_m64_k4096", 64, 4096, 0, 0, 0, .bfloat16, null, 0x51E, false, &gate);
    try checkQuantPair(allocator, &ctx, &arena, "qwen4_rf_r0_f32_rr8_m256_k4096", 256, 4096, 0, 0, 0, .float32, null, 0x520, false, &gate);
    try checkQuantPair(allocator, &ctx, &arena, "inkling2_rf_h64_f32_m512_k1152", 512, 1152, 64, 0, 0, .float32, null, 0x524, false, &gate);

    // Previously noisy H=64 rows from 1095582b (unchanged kernel, -9.7% / -10.4% faster) (2 rows)
    try checkRotPair(allocator, &ctx, &arena, "inkling2_rot_h64_f16_m16_k1152", 16, 1152, 64, .bfloat16, .float16, 0x526, &gate);
    try checkRotPair(allocator, &ctx, &arena, "inkling2_rot_h64_f16_f16_m16_k1152", 16, 1152, 64, .float16, .float16, 0x528, &gate);

    try gate.finish(34, "f3_quant_option_b_changed");
    try harness.doneSpeedGate();
    speed_done = true;
}

test "gpu-f3-quant-speed-fast: Option-B QuantB256FastCore 8-row re-gate" {
    try harness.initSpeedGate();
    var speed_done = false;
    defer if (!speed_done) harness.unwindSpeedGate();

    const allocator = std.testing.allocator;
    var ctx = try qs.Context.init(allocator);
    defer ctx.deinit();
    var arena = try ctx.createArena(256 * 1024 * 1024);
    defer arena.deinit();
    var gate: harness.SpeedGate = .{};

    // All 8 QuantB256FastCore F3 rows (the 4 previously-slower bf16 rows + their 4 neighbours;
    // all 30 other passing F3 rows and all 12 existing served shaders have 0 AIR diffs).
    try checkQuantPair(allocator, &ctx, &arena, "ds41_b256_fast_bf16_m512_k5120", 512, 5120, 256, 256, 1, .bfloat16, null, 0x50F, false, &gate);
    try checkQuantPair(allocator, &ctx, &arena, "qwen4_b256_fast_bf16_m512_k1024", 512, 1024, 256, 256, 1, .bfloat16, null, 0x534, false, &gate);
    try checkQuantPair(allocator, &ctx, &arena, "ds41_head_b256_fast_f32_m4096_k5120", 4096, 5120, 256, 256, 1, .float32, null, 0x510, false, &gate);
    try checkQuantPair(allocator, &ctx, &arena, "qwen4_b256_fast_f32_m512_k2048", 512, 2048, 256, 256, 1, .float32, null, 0x513, false, &gate);
    try checkQuantPair(allocator, &ctx, &arena, "qwen4_b256_fast_rot_bf16_bf16_m512_k2048", 512, 2048, 256, 256, 1, .bfloat16, .bfloat16, 0x535, false, &gate);
    try checkQuantPair(allocator, &ctx, &arena, "qwen4_b256_fast_rot_bf16_bf16_m2048_k2048", 2048, 2048, 256, 256, 1, .bfloat16, .bfloat16, 0x518, false, &gate);
    try checkQuantPair(allocator, &ctx, &arena, "qwen4_b256_fast_rot_bf16_f32_m512_k2048", 512, 2048, 256, 256, 1, .bfloat16, .float32, 0x536, false, &gate);
    try checkQuantPair(allocator, &ctx, &arena, "qwen4_b256_fast_rot_bf16_f32_m2048_k2048", 2048, 2048, 256, 256, 1, .bfloat16, .float32, 0x519, false, &gate);

    try gate.finish(8, "f3_quant_option_b_fast");
    try harness.doneSpeedGate();
    speed_done = true;
}
