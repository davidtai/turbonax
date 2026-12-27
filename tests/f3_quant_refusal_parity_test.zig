// SPDX-License-Identifier: Apache-2.0
//! Option-(a) v1-vs-v2 Refusal Parity Host Test for F3 (`turbonax_quant`).
//!
//! Calls v1's host-only refusal predicates (`src/w8a8/quant_refusal.zig`, delegated verbatim
//! from `src/root.zig` and `src/w8a8/hint8_gemv.zig`) and v2's `op_contract.validate()`
//! over identical boundary shape grids (at, just under, and just over every limit, including
//! `65535`/`65536` and `16384`/`16448`/`16640`), verified via `groups/common/refusal_grid.zig`.
//!
//! Every dropped Option-B variant, `K > 16384` cap, and strict alignment rule is declared as
//! an explicit named `AllowedDiff` with direction and reason; positive control rows explicitly
//! assert both sides accept.

const std = @import("std");
const qs = @import("quicksilver");
const oc = qs.op_contract;
const bf64 = @import("w8a8_block_f64");
const v1 = @import("v1_quant_refusal");
const rg = @import("refusal_grid");
const quant = @import("turbonax_quant");
const f3 = quant.f3_dispatch;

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

fn makeFacts(shape: []const i32, dt: v1.DType, handle: usize, byte_offset: usize) oc.ArgFacts {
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
        .byte_offset = byte_offset,
    };
}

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

fn mkCase(name: []const u8, v1_why: ?[]const u8, v2_res: anytype) rg.GridOutcome {
    const v2_ok = if (v2_res) |_| true else |_| false;
    return .{ .name = name, .v1_ok = (v1_why == null), .v2_ok = v2_ok };
}

test "refusal-parity F3: SmallM RF and B256F boundary grid" {
    const Case = struct {
        name: []const u8,
        m: i32,
        k: i32,
        dt: v1.DType,
        is_block: bool,
        x_off: usize = 0,
        expect_both_ok: bool = false,
    };
    const specs = [_]Case{
        // Control rows (both sides must accept)
        .{ .name = "sm_rf_m1_k256_ok", .m = 1, .k = 256, .dt = .bfloat16, .is_block = false, .expect_both_ok = true },
        .{ .name = "sm_rf_m64_k2304_ok", .m = 64, .k = 2304, .dt = .bfloat16, .is_block = false, .expect_both_ok = true },
        .{ .name = "sm_rf_m8_k16384_ok", .m = 8, .k = 16384, .dt = .bfloat16, .is_block = false, .expect_both_ok = true },
        .{ .name = "sm_b256_m1_k512_ok", .m = 1, .k = 512, .dt = .bfloat16, .is_block = true, .expect_both_ok = true },
        .{ .name = "sm_b256_m64_k16384_ok", .m = 64, .k = 16384, .dt = .bfloat16, .is_block = true, .expect_both_ok = true },
        // Shared refusals (at/under/over limits)
        .{ .name = "sm_rf_m0_bad", .m = 0, .k = 256, .dt = .bfloat16, .is_block = false },
        .{ .name = "sm_rf_m65_over", .m = 65, .k = 256, .dt = .bfloat16, .is_block = false },
        .{ .name = "sm_b256_m65_over", .m = 65, .k = 2048, .dt = .bfloat16, .is_block = true },
        .{ .name = "sm_rf_k128_under", .m = 4, .k = 128, .dt = .bfloat16, .is_block = false },
        .{ .name = "sm_rf_k255_under", .m = 4, .k = 255, .dt = .bfloat16, .is_block = false },
        .{ .name = "sm_rf_k384_nonmul", .m = 4, .k = 384, .dt = .bfloat16, .is_block = false },
        .{ .name = "sm_rf_k65535_nonmul", .m = 1, .k = 65535, .dt = .bfloat16, .is_block = false },
        .{ .name = "sm_rf_k65792_over", .m = 1, .k = 65792, .dt = .bfloat16, .is_block = false },
        .{ .name = "sm_rf_f16_bad", .m = 4, .k = 256, .dt = .float16, .is_block = false },
        // Deliberate Option-B / K<=16384 / alignment differences
        .{ .name = "sm_rf_f32_dropped", .m = 4, .k = 256, .dt = .float32, .is_block = false },
        .{ .name = "sm_b256_f32_dropped", .m = 4, .k = 256, .dt = .float32, .is_block = true },
        .{ .name = "sm_rf_k16640_over_16k", .m = 4, .k = 16640, .dt = .bfloat16, .is_block = false },
        .{ .name = "sm_rf_k65536_over_16k", .m = 1, .k = 65536, .dt = .bfloat16, .is_block = false },
        .{ .name = "sm_b256_k16640_over_16k", .m = 4, .k = 16640, .dt = .bfloat16, .is_block = true },
        .{ .name = "sm_b256_k65536_over_16k", .m = 1, .k = 65536, .dt = .bfloat16, .is_block = true },
        .{ .name = "sm_rf_unaligned_x", .m = 4, .k = 256, .dt = .bfloat16, .is_block = false, .x_off = 2 },
    };

    var outcomes: [specs.len]rg.GridOutcome = undefined;
    for (specs, 0..) |s, idx| {
        const x_sh = [_]i32{ s.m, s.k };
        const v1_why = v1.refusalQuantActSmallM(&x_sh, s.dt);
        const nb: i32 = @max(@divTrunc(s.k, 256), 1);
        const s_sh_rf = [_]i32{s.m};
        const s_sh_blk = [_]i32{ s.m, nb };
        const facts: oc.Facts(f3.SmallMArg) = .init(.{
            .x = makeFacts(&x_sh, s.dt, 1, s.x_off),
            .q = makeFacts(&x_sh, .int8, 2, 0),
            .s = makeFacts(if (s.is_block) &s_sh_blk else &s_sh_rf, .float32, 3, 0),
        });
        const v2_ok: bool = if (s.is_block)
            (if (oc.validate(&f3.SMALLM_B256_GENERIC_CONTRACT, .metal, &facts, {})) |_| true else |_| false)
        else
            (if (oc.validate(&f3.SMALLM_RF_CONTRACT, .metal, &facts, {})) |_| true else |_| false);
        outcomes[idx] = .{ .name = s.name, .v1_ok = (v1_why == null), .v2_ok = v2_ok };
        if (s.expect_both_ok) {
            try std.testing.expect(outcomes[idx].v1_ok and outcomes[idx].v2_ok);
        }
    }

    const allowed = [_]rg.AllowedDiff{
        .{ .name = "sm_rf_f32_dropped", .v1_ok = true, .v2_ok = false, .reason = "Option B: zero callers pass f32 to quantizeActSmallM RF" },
        .{ .name = "sm_b256_f32_dropped", .v1_ok = true, .v2_ok = false, .reason = "Option B: zero callers pass f32 to quantizeActSmallM B256F" },
        .{ .name = "sm_rf_k16640_over_16k", .v1_ok = true, .v2_ok = false, .reason = "K > 16384 refused (0 callers; single-pass 0-alloca register cap)" },
        .{ .name = "sm_rf_k65536_over_16k", .v1_ok = true, .v2_ok = false, .reason = "K > 16384 refused (0 callers; single-pass 0-alloca register cap)" },
        .{ .name = "sm_b256_k16640_over_16k", .v1_ok = true, .v2_ok = false, .reason = "K > 16384 refused (0 callers; constant sign LUT domain)" },
        .{ .name = "sm_b256_k65536_over_16k", .v1_ok = true, .v2_ok = false, .reason = "K > 16384 refused (0 callers; constant sign LUT domain)" },
        .{ .name = "sm_rf_unaligned_x", .v1_ok = true, .v2_ok = false, .reason = "v2 enforces 16-byte alignment for vectorized uint4 load" },
    };
    try rg.checkRefusalGrid(&outcomes, &allowed);
}

test "refusal-parity F3: QuantI8 and QuantI8WithRot boundary grid" {
    const Case = struct {
        name: []const u8,
        m: i32,
        k: i32,
        h: u32,
        b: u32,
        dt: v1.DType,
        rot_dt: ?v1.DType = null,
        side: bf64.Side = .x,
        wrow: bool = false,
        fast_env: u8 = 0,
        expect_fast: ?u8 = null,
        x_off: usize = 0,
        expect_both_ok: bool = false,
    };
    const specs = [_]Case{
        // Control rows (every Option-B caller-backed combo accepted by both v1 and v2)
        .{ .name = "q_h256_b256_bf16_k2048_ok", .m = 64, .k = 2048, .h = 256, .b = 256, .dt = .bfloat16, .expect_both_ok = true },
        .{ .name = "q_h256_b256_bf16_k16384_ok", .m = 8, .k = 16384, .h = 256, .b = 256, .dt = .bfloat16, .expect_both_ok = true },
        .{ .name = "q_h256_b256_bf16_fast_m511_r1_ok", .m = 511, .k = 2048, .h = 256, .b = 256, .dt = .bfloat16, .fast_env = 1, .expect_fast = 0, .expect_both_ok = true },
        .{ .name = "q_h256_b256_bf16_fast_ok", .m = 2048, .k = 2048, .h = 256, .b = 256, .dt = .bfloat16, .fast_env = 1, .expect_fast = 1, .expect_both_ok = true },
        .{ .name = "q_h256_b256_f32_fast_ok", .m = 512, .k = 5120, .h = 256, .b = 256, .dt = .float32, .fast_env = 1, .expect_fast = 1, .expect_both_ok = true },
        .{ .name = "q_h256_b256_f32_k2048_ok", .m = 64, .k = 2048, .h = 256, .b = 256, .dt = .float32, .expect_both_ok = true },
        .{ .name = "q_split_wrow_w_side_ok", .m = 64, .k = 2048, .h = 256, .b = 256, .dt = .bfloat16, .side = .w, .wrow = true, .expect_both_ok = true },
        .{ .name = "q_r0_b256_bf16_k2048_ok", .m = 64, .k = 2048, .h = 0, .b = 256, .dt = .bfloat16, .expect_both_ok = true },
        .{ .name = "q_r0_b256_f32_k2048_ok", .m = 64, .k = 2048, .h = 0, .b = 256, .dt = .float32, .expect_both_ok = true },
        .{ .name = "q_h256_rf_bf16_k5120_ok", .m = 512, .k = 5120, .h = 256, .b = 0, .dt = .bfloat16, .expect_both_ok = true },
        .{ .name = "q_h256_rf_bf16_k16384_ok", .m = 64, .k = 16384, .h = 256, .b = 0, .dt = .bfloat16, .expect_both_ok = true },
        .{ .name = "q_h256_rf_f32_k2304_ok", .m = 16, .k = 2304, .h = 256, .b = 0, .dt = .float32, .expect_both_ok = true },
        .{ .name = "q_h64_rf_f32_k1152_ok", .m = 16, .k = 1152, .h = 64, .b = 0, .dt = .float32, .expect_both_ok = true },
        .{ .name = "q_r0_rf_bf16_k256_ok", .m = 16, .k = 256, .h = 0, .b = 0, .dt = .bfloat16, .expect_both_ok = true },
        .{ .name = "q_r0_rf_f32_k2048_ok", .m = 16, .k = 2048, .h = 0, .b = 0, .dt = .float32, .expect_both_ok = true },
        .{ .name = "q_rot_b256_bf16_bf16_ok", .m = 64, .k = 2048, .h = 256, .b = 256, .dt = .bfloat16, .rot_dt = .bfloat16, .expect_both_ok = true },
        .{ .name = "q_rot_b256_bf16_f32_ok", .m = 64, .k = 2048, .h = 256, .b = 256, .dt = .bfloat16, .rot_dt = .float32, .expect_both_ok = true },
        .{ .name = "q_rot_rf_bf16_bf16_ok", .m = 64, .k = 2048, .h = 256, .b = 0, .dt = .bfloat16, .rot_dt = .bfloat16, .expect_both_ok = true },
        .{ .name = "q_rot_rf_bf16_f32_ok", .m = 64, .k = 2048, .h = 256, .b = 0, .dt = .bfloat16, .rot_dt = .float32, .expect_both_ok = true },
        // M = 65535 / 65536 and exact M limit 8,388,607 (accepted) / 8,388,608 (refused) at K=256
        .{ .name = "q_m65535_k256_ok", .m = 65535, .k = 256, .h = 256, .b = 256, .dt = .bfloat16, .expect_both_ok = true },
        .{ .name = "q_m65536_k256_ok", .m = 65536, .k = 256, .h = 256, .b = 256, .dt = .bfloat16, .expect_both_ok = true },
        .{ .name = "q_m_at_max_ok", .m = 8_388_607, .k = 256, .h = 256, .b = 256, .dt = .bfloat16, .expect_both_ok = true },
        // Shared refusals
        .{ .name = "q_m0_bad", .m = 0, .k = 256, .h = 256, .b = 256, .dt = .bfloat16 },
        .{ .name = "q_m_over_max_bad", .m = 8_388_608, .k = 256, .h = 256, .b = 256, .dt = .bfloat16 },
        .{ .name = "q_k63_under", .m = 4, .k = 63, .h = 0, .b = 0, .dt = .bfloat16 },
        .{ .name = "q_k128_h256_bad", .m = 4, .k = 128, .h = 256, .b = 0, .dt = .bfloat16 },
        .{ .name = "q_k65535_nonmul", .m = 1, .k = 65535, .h = 0, .b = 0, .dt = .bfloat16 },
        .{ .name = "q_k65600_over", .m = 1, .k = 65600, .h = 0, .b = 0, .dt = .bfloat16 },
        .{ .name = "q_h512_over", .m = 4, .k = 512, .h = 512, .b = 0, .dt = .bfloat16 },
        .{ .name = "q_f16_in_bad", .m = 4, .k = 256, .h = 256, .b = 256, .dt = .float16 },
        .{ .name = "q_rot_f16_out_bad", .m = 4, .k = 256, .h = 256, .b = 256, .dt = .bfloat16, .rot_dt = .float16 },
        // Deliberate Option-B / K<=16384 / alignment differences
        .{ .name = "q_h128_rf_dropped", .m = 4, .k = 256, .h = 128, .b = 0, .dt = .bfloat16 },
        .{ .name = "q_h32_rf_dropped", .m = 4, .k = 256, .h = 32, .b = 0, .dt = .bfloat16 },
        .{ .name = "q_h64_b64_dropped", .m = 4, .k = 256, .h = 64, .b = 64, .dt = .bfloat16 },
        .{ .name = "q_h256_b128_dropped", .m = 4, .k = 256, .h = 256, .b = 128, .dt = .bfloat16 },
        .{ .name = "q_h64_rf_bf16_dropped", .m = 4, .k = 256, .h = 64, .b = 0, .dt = .bfloat16 },
        .{ .name = "q_r0_rf_k64_non256_dropped", .m = 16, .k = 64, .h = 0, .b = 0, .dt = .bfloat16 },
        .{ .name = "q_r0_rf_f32_k192_non256_dropped", .m = 16, .k = 192, .h = 0, .b = 0, .dt = .float32 },
        .{ .name = "q_rot_f32_in_dropped", .m = 4, .k = 256, .h = 256, .b = 256, .dt = .float32, .rot_dt = .bfloat16 },
        .{ .name = "q_rot_h0_dropped", .m = 4, .k = 256, .h = 0, .b = 256, .dt = .bfloat16, .rot_dt = .bfloat16 },
        .{ .name = "q_rot_h64_rf_dropped", .m = 4, .k = 256, .h = 64, .b = 0, .dt = .bfloat16, .rot_dt = .bfloat16 },
        .{ .name = "q_rot_h64_b256_dropped", .m = 4, .k = 256, .h = 64, .b = 256, .dt = .bfloat16, .rot_dt = .bfloat16 },
        .{ .name = "q_k16448_over_16k", .m = 1, .k = 16448, .h = 0, .b = 0, .dt = .bfloat16 },
        .{ .name = "q_k16640_over_16k", .m = 1, .k = 16640, .h = 256, .b = 0, .dt = .bfloat16 },
        .{ .name = "q_k65536_over_16k", .m = 1, .k = 65536, .h = 256, .b = 0, .dt = .bfloat16 },
        .{ .name = "q_mk_over_u32", .m = 8_388_607, .k = 1024, .h = 256, .b = 256, .dt = .bfloat16 },
        .{ .name = "q_unaligned_x_rr8", .m = 4, .k = 256, .h = 256, .b = 256, .dt = .bfloat16, .x_off = 2 },
    };

    var outcomes: [specs.len]rg.GridOutcome = undefined;
    for (specs, 0..) |s, idx| {
        var env_guard = ScopedQuantFast.set(if (s.fast_env == 1) "1" else "0");
        defer env_guard.deinit();

        const x_sh = [_]i32{ s.m, s.k };
        const fmt: bf64.Format = .{
            .h = s.h,
            .scale = if (s.b == 0) .row else .block,
            .b = s.b,
            .wrow = s.wrow,
        };
        const v1_why = if (s.rot_dt) |rdt|
            v1.refusalQuantWithRot(&x_sh, s.dt, fmt, rdt)
        else
            v1.refusalQuant(&x_sh, s.dt, fmt);
        const per_row = fmt.scale == .row or (fmt.scale == .block and fmt.wrow and s.side == .w);
        const s_sh_rf = [_]i32{s.m};
        const nb: i32 = if (per_row) 1 else @max(@divTrunc(s.k, @as(i32, @intCast(s.b))), 1);
        const s_sh_blk = [_]i32{ nb, s.m };
        const facts: oc.Facts(f3.QuantF3Arg) = .init(.{
            .x = makeFacts(&x_sh, s.dt, 1, s.x_off),
            .q = makeFacts(&x_sh, .int8, 2, 0),
            .s = makeFacts(if (per_row) &s_sh_rf else &s_sh_blk, .float32, 3, 0),
            .x_rot = if (s.rot_dt) |rdt| makeFacts(&x_sh, rdt, 4, 0) else null,
        });
        const v2_res = oc.validate(&f3.QUANT_F3_CONTRACT, .metal, &facts, .{
            .format = fmt,
            .side = s.side,
        });
        if (s.expect_fast) |ef| {
            const v2_ok = try v2_res;
            try std.testing.expectEqual(ef, v2_ok.dims.plan.fast_mode);
        }
        outcomes[idx] = mkCase(s.name, v1_why, v2_res);
        if (s.expect_both_ok) {
            try std.testing.expect(outcomes[idx].v1_ok and outcomes[idx].v2_ok);
        }
    }

    const allowed = [_]rg.AllowedDiff{
        .{ .name = "q_h128_rf_dropped", .v1_ok = true, .v2_ok = false, .reason = "Option B: H=128 has zero callers across Qwen4/DeepSeek/Inkling2" },
        .{ .name = "q_h32_rf_dropped", .v1_ok = true, .v2_ok = false, .reason = "Option B: H=32 has zero callers" },
        .{ .name = "q_h64_b64_dropped", .v1_ok = true, .v2_ok = false, .reason = "Option B: B=64 has zero runtime quantizeI8 callers" },
        .{ .name = "q_h256_b128_dropped", .v1_ok = true, .v2_ok = false, .reason = "Option B: B=128 has zero callers" },
        .{ .name = "q_h64_rf_bf16_dropped", .v1_ok = true, .v2_ok = false, .reason = "Option B: Inkling2 I8-H64-RF calls quantizeI8 with f32 weights only" },
        .{ .name = "q_r0_rf_k64_non256_dropped", .v1_ok = true, .v2_ok = false, .reason = "Option B: zero served callers pass I8-R0-RF with K % 256 != 0 (Qwen4 matmulWithPreRotatedNax2d uses K % 256 == 0; Inkling2 K=128 is a test only)" },
        .{ .name = "q_r0_rf_f32_k192_non256_dropped", .v1_ok = true, .v2_ok = false, .reason = "Option B: zero served callers pass I8-R0-RF f32 with K % 256 != 0" },
        .{ .name = "q_rot_f32_in_dropped", .v1_ok = true, .v2_ok = false, .reason = "Option B: quantizeI8WithRot callers pass bf16 activations only" },
        .{ .name = "q_rot_h0_dropped", .v1_ok = true, .v2_ok = false, .reason = "Option B: quantizeI8WithRot callers use H=256 only" },
        .{ .name = "q_rot_h64_rf_dropped", .v1_ok = true, .v2_ok = false, .reason = "Option B: sole quantizeI8WithRot callers (qwen4_hint8 hint8_linear.zig:919/933, hint8_moe.zig:4419/4432) use H=256 only" },
        .{ .name = "q_rot_h64_b256_dropped", .v1_ok = true, .v2_ok = false, .reason = "Option B: sole quantizeI8WithRot callers (qwen4_hint8 hint8_linear.zig:919/933, hint8_moe.zig:4419/4432) use H=256 only" },
        .{ .name = "q_k16448_over_16k", .v1_ok = true, .v2_ok = false, .reason = "K > 16384 refused (0 callers; single-pass 0-alloca register cap)" },
        .{ .name = "q_k16640_over_16k", .v1_ok = true, .v2_ok = false, .reason = "K > 16384 refused (0 callers; single-pass 0-alloca register cap)" },
        .{ .name = "q_k65536_over_16k", .v1_ok = true, .v2_ok = false, .reason = "K > 16384 refused (0 callers; single-pass 0-alloca register cap)" },
        .{ .name = "q_mk_over_u32", .v1_ok = true, .v2_ok = false, .reason = "v2 enforces M*K <= maxInt(u32) to prevent 32-bit element index overflow" },
        .{ .name = "q_unaligned_x_rr8", .v1_ok = true, .v2_ok = false, .reason = "v2 enforces 16-byte alignment for vectorized uint4 load" },
    };
    try rg.checkRefusalGrid(&outcomes, &allowed);
}

test "refusal-parity F3: RotateHint8 H=64 and H=256 boundary grid + frozen table emitter" {
    const Case = struct {
        name: []const u8,
        m: i32,
        k: i32,
        h: i32,
        x_dt: v1.DType,
        o_dt: v1.DType,
        use_auto_x: bool = false,
        x_off: usize = 0,
        expect_both_ok: bool = false,
    };
    const specs = [_]Case{
        // Control rows (explicit weight Format + auto Format.hint8(K) via format==null)
        .{ .name = "rot_h64_k64_bf16_ok", .m = 1, .k = 64, .h = 64, .x_dt = .bfloat16, .o_dt = .bfloat16, .expect_both_ok = true },
        .{ .name = "rot_h64_k1152_f16_ok", .m = 16, .k = 1152, .h = 64, .x_dt = .bfloat16, .o_dt = .float16, .expect_both_ok = true },
        .{ .name = "rot_h64_k16384_f32_ok", .m = 4, .k = 16384, .h = 64, .x_dt = .bfloat16, .o_dt = .float32, .expect_both_ok = true },
        .{ .name = "rot_h64_f16_f16_ok", .m = 16, .k = 1152, .h = 64, .x_dt = .float16, .o_dt = .float16, .expect_both_ok = true },
        .{ .name = "rot_h64_f32_f32_ok", .m = 16, .k = 1152, .h = 64, .x_dt = .float32, .o_dt = .float32, .expect_both_ok = true },
        .{ .name = "rot_x_auto_k2048_ok", .m = 16, .k = 2048, .h = 256, .x_dt = .bfloat16, .o_dt = .bfloat16, .use_auto_x = true, .expect_both_ok = true },
        .{ .name = "rot_x_auto_k64_ok", .m = 4, .k = 64, .h = 64, .x_dt = .bfloat16, .o_dt = .bfloat16, .use_auto_x = true, .expect_both_ok = true },
        .{ .name = "rot_h256_k2048_bf16_ok", .m = 16, .k = 2048, .h = 256, .x_dt = .bfloat16, .o_dt = .bfloat16, .expect_both_ok = true },
        .{ .name = "rot_h256_f16_bf16_ok", .m = 16, .k = 2048, .h = 256, .x_dt = .float16, .o_dt = .bfloat16, .expect_both_ok = true },
        .{ .name = "rot_h256_f16_f16_ok", .m = 16, .k = 2304, .h = 256, .x_dt = .float16, .o_dt = .float16, .expect_both_ok = true },
        .{ .name = "rot_h256_f16_f32_ok", .m = 16, .k = 2048, .h = 256, .x_dt = .float16, .o_dt = .float32, .expect_both_ok = true },
        .{ .name = "rot_h256_f32_bf16_ok", .m = 16, .k = 2048, .h = 256, .x_dt = .float32, .o_dt = .bfloat16, .expect_both_ok = true },
        .{ .name = "rot_h256_f32_f16_ok", .m = 16, .k = 2048, .h = 256, .x_dt = .float32, .o_dt = .float16, .expect_both_ok = true },
        .{ .name = "rot_h256_f32_f32_ok", .m = 16, .k = 2304, .h = 256, .x_dt = .float32, .o_dt = .float32, .expect_both_ok = true },
        .{ .name = "rot_h256_m65535_k256_ok", .m = 65535, .k = 256, .h = 256, .x_dt = .bfloat16, .o_dt = .bfloat16, .expect_both_ok = true },
        .{ .name = "rot_h256_m65536_k256_ok", .m = 65536, .k = 256, .h = 256, .x_dt = .bfloat16, .o_dt = .bfloat16, .expect_both_ok = true },
        // Shared refusals
        .{ .name = "rot_m0_bad", .m = 0, .k = 64, .h = 64, .x_dt = .bfloat16, .o_dt = .bfloat16 },
        .{ .name = "rot_h32_under", .m = 1, .k = 64, .h = 32, .x_dt = .bfloat16, .o_dt = .bfloat16 },
        .{ .name = "rot_h512_over", .m = 1, .k = 512, .h = 512, .x_dt = .bfloat16, .o_dt = .bfloat16 },
        .{ .name = "rot_k63_under", .m = 1, .k = 63, .h = 64, .x_dt = .bfloat16, .o_dt = .bfloat16 },
        .{ .name = "rot_k65535_nonmul", .m = 1, .k = 65535, .h = 64, .x_dt = .bfloat16, .o_dt = .bfloat16 },
        .{ .name = "rot_k65600_over", .m = 1, .k = 65600, .h = 64, .x_dt = .bfloat16, .o_dt = .bfloat16 },
        .{ .name = "rot_i8_out_bad", .m = 1, .k = 64, .h = 64, .x_dt = .bfloat16, .o_dt = .int8 },
        .{ .name = "rot_x_auto_i8_out_bad", .m = 1, .k = 256, .h = 256, .x_dt = .bfloat16, .o_dt = .int8, .use_auto_x = true },
        .{ .name = "rot_x_auto_k63_bad", .m = 1, .k = 63, .h = 64, .x_dt = .bfloat16, .o_dt = .bfloat16, .use_auto_x = true },
        // Deliberate Option-B / K<=16384 / alignment differences
        .{ .name = "rot_h128_dropped", .m = 1, .k = 128, .h = 128, .x_dt = .bfloat16, .o_dt = .bfloat16 },
        .{ .name = "rot_x_auto_k1152_h128_dropped", .m = 1, .k = 1152, .h = 128, .x_dt = .bfloat16, .o_dt = .bfloat16, .use_auto_x = true },
        .{ .name = "rot_h64_f16_bf16_dropped", .m = 1, .k = 64, .h = 64, .x_dt = .float16, .o_dt = .bfloat16 },
        .{ .name = "rot_h64_f16_f32_dropped", .m = 1, .k = 64, .h = 64, .x_dt = .float16, .o_dt = .float32 },
        .{ .name = "rot_h64_f32_bf16_dropped", .m = 1, .k = 64, .h = 64, .x_dt = .float32, .o_dt = .bfloat16 },
        .{ .name = "rot_h64_f32_f16_dropped", .m = 1, .k = 64, .h = 64, .x_dt = .float32, .o_dt = .float16 },
        .{ .name = "rot_h64_k16448_over_16k", .m = 1, .k = 16448, .h = 64, .x_dt = .bfloat16, .o_dt = .bfloat16 },
        .{ .name = "rot_h256_k65536_over_16k", .m = 1, .k = 65536, .h = 256, .x_dt = .bfloat16, .o_dt = .bfloat16 },
        .{ .name = "rot_h64_unaligned_x", .m = 1, .k = 64, .h = 64, .x_dt = .bfloat16, .o_dt = .bfloat16, .x_off = 2 },
        .{ .name = "rot_h64_unaligned_f16", .m = 1, .k = 64, .h = 64, .x_dt = .float16, .o_dt = .float16, .x_off = 2 },
        .{ .name = "rot_h64_unaligned_f32", .m = 1, .k = 64, .h = 64, .x_dt = .float32, .o_dt = .float32, .x_off = 4 },
        .{ .name = "rot_h256_unaligned_f16", .m = 1, .k = 256, .h = 256, .x_dt = .float16, .o_dt = .float16, .x_off = 8 },
        .{ .name = "rot_h256_unaligned_f32", .m = 1, .k = 256, .h = 256, .x_dt = .float32, .o_dt = .float32, .x_off = 8 },
    };

    var outcomes: [specs.len]rg.GridOutcome = undefined;
    for (specs, 0..) |s, idx| {
        const x_sh = [_]i32{ s.m, s.k };
        const v1_why = if (s.use_auto_x)
            v1.refusalRotate(&x_sh, s.x_dt, s.o_dt)
        else
            v1.refusalRotateHint8(&x_sh, s.x_dt, s.h, s.o_dt);
        const facts: oc.Facts(f3.RotHArg) = .init(.{
            .x = makeFacts(&x_sh, s.x_dt, 1, s.x_off),
            .x_rot = makeFacts(&x_sh, s.o_dt, 2, 0),
        });
        const v2_fmt: ?bf64.Format = if (s.use_auto_x) null else .{ .h = @intCast(s.h), .scale = .row };
        const v2_res = oc.validate(&f3.HINT8_ROT_H_CONTRACT, .metal, &facts, v2_fmt);
        outcomes[idx] = mkCase(s.name, v1_why, v2_res);
        if (s.expect_both_ok) {
            try std.testing.expect(outcomes[idx].v1_ok and outcomes[idx].v2_ok);
        }
    }

    const allowed = [_]rg.AllowedDiff{
        .{ .name = "rot_h128_dropped", .v1_ok = true, .v2_ok = false, .reason = "Option B: H=128 has zero rotateHint8 callers" },
        .{ .name = "rot_x_auto_k1152_h128_dropped", .v1_ok = true, .v2_ok = false, .reason = "Option B: Format.hint8(1152) derives H=128 which has zero callers (Inkling 2 passes explicit I8-H64-RF)" },
        .{ .name = "rot_h64_f16_bf16_dropped", .v1_ok = true, .v2_ok = false, .reason = "Option B: sole H=64 caller Inkling2 rotateHint8Arr (kernels.zig:4870-4880, 6 call sites :4936/:5493/:5531/:5695/:5697/:5814) passes out_dt == ops.dtype(x)" },
        .{ .name = "rot_h64_f16_f32_dropped", .v1_ok = true, .v2_ok = false, .reason = "Option B: sole H=64 caller Inkling2 rotateHint8Arr passes out_dt == ops.dtype(x)" },
        .{ .name = "rot_h64_f32_bf16_dropped", .v1_ok = true, .v2_ok = false, .reason = "Option B: sole H=64 caller Inkling2 rotateHint8Arr passes out_dt == ops.dtype(x)" },
        .{ .name = "rot_h64_f32_f16_dropped", .v1_ok = true, .v2_ok = false, .reason = "Option B: sole H=64 caller Inkling2 rotateHint8Arr passes out_dt == ops.dtype(x)" },
        .{ .name = "rot_h64_k16448_over_16k", .v1_ok = true, .v2_ok = false, .reason = "K > 16384 refused (0 callers; constant sign LUT domain)" },
        .{ .name = "rot_h256_k65536_over_16k", .v1_ok = true, .v2_ok = false, .reason = "K > 16384 refused (0 callers; constant sign LUT domain)" },
        .{ .name = "rot_h64_unaligned_x", .v1_ok = true, .v2_ok = false, .reason = "v2 enforces 4-byte alignment for vec<bfloat,2> load" },
        .{ .name = "rot_h64_unaligned_f16", .v1_ok = true, .v2_ok = false, .reason = "v2 enforces 4-byte alignment for half2 load" },
        .{ .name = "rot_h64_unaligned_f32", .v1_ok = true, .v2_ok = false, .reason = "v2 enforces 8-byte alignment for float2 load" },
        .{ .name = "rot_h256_unaligned_f16", .v1_ok = true, .v2_ok = false, .reason = "v2 enforces 16-byte alignment for H=256 vectorized uint4 load" },
        .{ .name = "rot_h256_unaligned_f32", .v1_ok = true, .v2_ok = false, .reason = "v2 enforces 16-byte alignment for H=256 vectorized float4 load" },
    };
    try rg.checkRefusalGrid(&outcomes, &allowed);

    // Verify frozen-table emission from live v1 outcomes
    var aw: std.Io.Writer.Allocating = .init(std.testing.allocator);
    defer aw.deinit();
    try rg.writeFrozenTable(&aw.writer, "F3_ROTATE_FROZEN", &outcomes);
    try std.testing.expect(std.mem.indexOf(u8, aw.written(), "rot_h64_k1152_f16_ok") != null);
}
