// SPDX-License-Identifier: Apache-2.0
//! TurboNAX v2 — Live Apple10 M5 Max GPU f64 Parity Unit Tests (Extra Coverage).
//!
//! Covers ALL remaining TurboNAX v2 AOT-compiled (`85/85`) DAG-validated graphs not yet
//! exercised in `tests/gpu_parity_tests.zig`:
//!   1. `turbonax_nax_bf16`:
//!      - Remaining swappable weight loaders: MLX Q8_G64, MLX Q2_G64, FP8-E4M3,
//!        GGUF Q4_0, GGUF Q8_0
//!      - Dense BF16 NT + Bias epilogue on non-aligned multi-tile shape (M=67, N=71, K=256)
//!   2. `turbonax_attn` (NAX Prefill):
//!      - NAX Prefill BF16 across all 4 variants (`dk128_wn1`, `dk128_wn2`, `dk192_wn1`, `dk192_wn2`):
//!        causal + GQA + partial Q/K tail tiles, sliding window + learned sinks, non-causal,
//!        and multi-pass fp32 state handoff (verified with `turbonax.oracles.nax_attention_f64`)
//!      - NAX Prefill INT8 (`nax_prefill_int8_dk256_wn2`) driven by `encodeNaxAttnQ8Quant`
//!        (causal + mean-subtracted K + GQA + partial tail tiles, and non-causal)
//!   3. `turbonax_attn` (Lane Decode & QSA Gather/Tree):
//!      - Lane Decode Attention (`lane_attn_partial_bf16`, `lane_attn_tail_bf16`, `lane_attn_merge_bf16`)
//!        across both chain and branching-tree decode windows with multi-chunk prefix + partial-chunk
//!        resume (verified with `turbonax.oracles.lane_attn_f64`)
//!      - QSA Gathered Prefill (`qsa_gather_prefill_bf16`), Split-KV Decode (`qsa_gather_decode_partial_bf16`
//!        + `qsa_gather_decode_merge_bf16`), and Multi-Lane Batched Tree Decode
//!        (`qsa_tree_decode_batch_bf16` + `qsa_gather_decode_merge_bf16`)
//!   4. `turbonax_qwen4` & `turbonax_ds41`:
//!      - Remaining Qwen4 graphs: `qwen4_bf16_gdn_norm_gate`, `qwen4_int8_attn_gate_rot_quant`
//!      - Remaining DS4.1 graphs: `ds41_bf16_mla_kv_absorb`, `ds41_int8_mla_index_quant`

const std = @import("std");
const qs = @import("quicksilver");
const turbonax = @import("turbonax");
const bf16 = @import("turbonax_nax_bf16");
const attn = @import("turbonax_attn");
const qwen4 = @import("turbonax_qwen4");
const ds41 = @import("turbonax_ds41");

const nax_attn_oracle = turbonax.oracles.nax_attention_f64;
const lane_attn_oracle = turbonax.oracles.lane_attn_f64;

fn requireNaxDevice(ctx: *qs.Context) bool {
    return ctx.dev.vt.kind == .metal and ctx.dev.info.supportsNax();
}

fn decodeFp8E4m3F64(bits: u8) f64 {
    const sign: f64 = if ((bits & 0x80) != 0) -1.0 else 1.0;
    const exp: u32 = (bits >> 3) & 0x0F;
    const mant: u32 = bits & 0x07;
    if (exp == 0x0F and mant == 0x07) return std.math.nan(f64);
    if (exp == 0) return sign * @as(f64, @floatFromInt(mant)) * 0.001953125;
    const e: i32 = @as(i32, @intCast(exp)) - 7;
    return sign * (1.0 + @as(f64, @floatFromInt(mant)) / 8.0) * std.math.ldexp(@as(f64, 1.0), e);
}

fn f16BitsToF64(bits: u16) f64 {
    const h: f16 = @bitCast(bits);
    return @as(f64, @floatCast(h));
}

fn f32ToF16Bits(v: f32) u16 {
    const h: f16 = @floatCast(v);
    return @bitCast(h);
}

fn fillRandomBf16(slice: []u16, seed: u64, scale: f32) void {
    var prng = std.Random.DefaultPrng.init(seed);
    const r = prng.random();
    for (slice) |*dst| {
        const v = (r.float(f32) * 2.0 - 1.0) * scale;
        dst.* = qs.f32ToBf16(v);
    }
}

fn fillRandomPosF32(slice: []f32, seed: u64, lo: f32, hi: f32) void {
    var prng = std.Random.DefaultPrng.init(seed);
    const r = prng.random();
    for (slice) |*dst| {
        dst.* = lo + r.float(f32) * (hi - lo);
    }
}

fn rintF64(x: f64) f64 {
    const f = @floor(x);
    const frac = x - f;
    if (frac > 0.5) return f + 1.0;
    if (frac < 0.5) return f;
    const fi: i64 = @intFromFloat(f);
    return if ((fi & 1) == 0) f else f + 1.0;
}

fn quantI8RneF64(x: f64) i8 {
    const r = rintF64(x);
    const c = @min(@max(r, -127.0), 127.0);
    return @intFromFloat(c);
}

fn splitmix64SignF64(k_global: u64) f64 {
    var z: u64 = k_global +% 0x9E3779B97F4A7C15;
    z = (z ^ (z >> 30)) *% 0xBF58476D1CE4E5B9;
    z = (z ^ (z >> 27)) *% 0x94D049BB133111EB;
    z = z ^ (z >> 31);
    return if ((z & 1) != 0) -1.0 else 1.0;
}

fn fwht256F64(buf: *[256]f64) void {
    var step: usize = 1;
    while (step < 256) : (step <<= 1) {
        var i: usize = 0;
        while (i < 256) : (i += step * 2) {
            for (0..step) |j| {
                const a = buf[i + j];
                const b = buf[i + j + step];
                buf[i + j] = a + b;
                buf[i + j + step] = a - b;
            }
        }
    }
    for (buf) |*x| x.* *= 0.0625;
}

fn copyF32ToBf16Tensor(dst: []u16, src: []const f32) void {
    for (dst, src) |*d, s| d.* = qs.f32ToBf16(s);
}

fn copyBf16TensorToF32(dst: []f32, src: []const u16) void {
    for (dst, src) |*d, s| d.* = qs.bf16ToF32(s);
}

fn writePrefillCfg(cfg_tensor: qs.Tensor, cfg: attn.bf16.NaxPrefillCfg) void {
    const dst = cfg_tensor.hostSlice(i32).?;
    @memcpy(std.mem.sliceAsBytes(dst[0..28]), std.mem.asBytes(&cfg));
}

fn ceilDivU32(a: u32, b: u32) u32 {
    return (a + b - 1) / b;
}

// ============================================================================
// 1. Standard BF16 NAX (`turbonax_nax_bf16`) Remaining Loaders & Bias Epilogue
// ============================================================================

test "gpu-parity-extra nax_bf16: MLX Q8_G64, MLX Q2_G64, FP8-E4M3, GGUF Q4_0, GGUF Q8_0, and Bias epilogue" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    if (!requireNaxDevice(&ctx)) return error.SkipZigTest;
    var arena = try ctx.createArena(16 * 1024 * 1024);
    defer arena.deinit();

    const M: usize = 67; // > BM=64 multi-tile + partial M edge
    const N: usize = 71; // > BN=64 multi-tile + partial N edge
    const K: usize = 256; // divisible by 64 & 32
    const N_GRP64: usize = K / 64;
    const NB32: usize = K / 32;

    const x = try arena.allocTensor(&.{ M, K }, .bfloat16);
    fillRandomBf16(x.hostSlice(u16).?, 0xE100_0001, 0.4);
    const x_h = x.hostSlice(u16).?;

    // 1. MLX Q8_G64 (`nax_bf16_gemm_q8_g64_bf16`)
    {
        const wq = try arena.allocTensor(&.{ N, K / 4 }, .uint32);
        const ws = try arena.allocTensor(&.{ N, N_GRP64 }, .bfloat16);
        const wb = try arena.allocTensor(&.{ N, N_GRP64 }, .bfloat16);
        const y = try arena.allocTensor(&.{ M, N }, .bfloat16);

        var prng = std.Random.DefaultPrng.init(0xE101_0001);
        for (wq.hostSlice(u32).?) |*v| v.* = prng.random().int(u32);
        fillRandomBf16(ws.hostSlice(u16).?, 0xE101_0002, 0.004);
        fillRandomBf16(wb.hostSlice(u16).?, 0xE101_0003, 0.25);

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        _ = try bf16.dispatch.encode(
            ctx.dev,
            &ctx.pipelines,
            &enc,
            x,
            .{ .mlx_q8_g64 = .{ .qweight = wq, .scales = ws, .biases = wb } },
            .none,
            y,
        );
        enc.end();
        _ = try cb.commitAndWait();

        const wqh = wq.hostSlice(u32).?;
        const wsh = ws.hostSlice(u16).?;
        const wbh = wb.hostSlice(u16).?;
        const yh = y.hostSlice(u16).?;
        var max_err: f64 = 0.0;
        for (0..M) |m| {
            for (0..N) |n| {
                var acc: f64 = 0.0;
                for (0..K) |k| {
                    const g = k / 64;
                    const word = wqh[n * (K / 4) + (k / 4)];
                    const qv: u32 = (word >> @intCast((k % 4) * 8)) & 0xFF;
                    const wf = @as(f64, qs.bf16ToF32(wsh[n * N_GRP64 + g])) * @as(f64, @floatFromInt(qv)) +
                        @as(f64, qs.bf16ToF32(wbh[n * N_GRP64 + g]));
                    const wv = @as(f64, qs.bf16ToF32(qs.f32ToBf16(@floatCast(wf))));
                    acc += @as(f64, qs.bf16ToF32(x_h[m * K + k])) * wv;
                }
                const err = @abs(@as(f64, qs.bf16ToF32(yh[m * N + n])) - acc);
                if (err > max_err) max_err = err;
                try std.testing.expect(err <= @max(0.10, 0.03 * @abs(acc)));
            }
        }
        std.debug.print("[turbonax gpu-parity-extra nax_bf16] mlx_q8_g64 (67x71x256) max_f64_err={e:.3}\n", .{max_err});
    }

    // 2. MLX Q2_G64 (`nax_bf16_gemm_q2_g64_bf16`)
    {
        const wq = try arena.allocTensor(&.{ N, K / 16 }, .uint32);
        const ws = try arena.allocTensor(&.{ N, N_GRP64 }, .bfloat16);
        const wb = try arena.allocTensor(&.{ N, N_GRP64 }, .bfloat16);
        const y = try arena.allocTensor(&.{ M, N }, .bfloat16);

        var prng = std.Random.DefaultPrng.init(0xE102_0001);
        for (wq.hostSlice(u32).?) |*v| v.* = prng.random().int(u32);
        fillRandomBf16(ws.hostSlice(u16).?, 0xE102_0002, 0.2);
        fillRandomBf16(wb.hostSlice(u16).?, 0xE102_0003, 0.3);

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        _ = try bf16.dispatch.encode(
            ctx.dev,
            &ctx.pipelines,
            &enc,
            x,
            .{ .mlx_q2_g64 = .{ .qweight = wq, .scales = ws, .biases = wb } },
            .none,
            y,
        );
        enc.end();
        _ = try cb.commitAndWait();

        const wqh = wq.hostSlice(u32).?;
        const wsh = ws.hostSlice(u16).?;
        const wbh = wb.hostSlice(u16).?;
        const yh = y.hostSlice(u16).?;
        var max_err: f64 = 0.0;
        for (0..M) |m| {
            for (0..N) |n| {
                var acc: f64 = 0.0;
                for (0..K) |k| {
                    const g = k / 64;
                    const word = wqh[n * (K / 16) + (k / 16)];
                    const qv: u32 = (word >> @intCast((k % 16) * 2)) & 0x3;
                    const wf = @as(f64, qs.bf16ToF32(wsh[n * N_GRP64 + g])) * @as(f64, @floatFromInt(qv)) +
                        @as(f64, qs.bf16ToF32(wbh[n * N_GRP64 + g]));
                    const wv = @as(f64, qs.bf16ToF32(qs.f32ToBf16(@floatCast(wf))));
                    acc += @as(f64, qs.bf16ToF32(x_h[m * K + k])) * wv;
                }
                const err = @abs(@as(f64, qs.bf16ToF32(yh[m * N + n])) - acc);
                if (err > max_err) max_err = err;
                try std.testing.expect(err <= @max(0.10, 0.03 * @abs(acc)));
            }
        }
        std.debug.print("[turbonax gpu-parity-extra nax_bf16] mlx_q2_g64 (67x71x256) max_f64_err={e:.3}\n", .{max_err});
    }

    // 3. FP8-E4M3 per-row scale (`nax_bf16_gemm_fp8_e4m3_bf16`)
    {
        const w_fp8 = try arena.allocTensor(&.{ N, K }, .uint8);
        const w_s = try arena.allocTensor(&.{N}, .float32);
        const y = try arena.allocTensor(&.{ M, N }, .bfloat16);

        var prng = std.Random.DefaultPrng.init(0xE103_0001);
        const r = prng.random();
        const wf = w_fp8.hostSlice(u8).?;
        for (wf) |*b| {
            var v = r.int(u8);
            if ((v & 0x7F) == 0x7F) v = 0x38; // avoid FP8 NaN
            b.* = v;
        }
        // Explicitly exercise FP8 +/-0, subnormals, and max finite values on row 0.
        const special = [_]u8{ 0x00, 0x80, 0x01, 0x07, 0x81, 0x87, 0x7E, 0xFE };
        @memcpy(wf[0..special.len], &special);
        fillRandomPosF32(w_s.hostSlice(f32).?, 0xE103_0002, 0.001, 0.004);

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        _ = try bf16.dispatch.encode(
            ctx.dev,
            &ctx.pipelines,
            &enc,
            x,
            .{ .fp8_e4m3 = .{ .qweight = w_fp8, .scales = w_s } },
            .none,
            y,
        );
        enc.end();
        _ = try cb.commitAndWait();

        const ws = w_s.hostSlice(f32).?;
        const yh = y.hostSlice(u16).?;
        var max_err: f64 = 0.0;
        for (0..M) |m| {
            for (0..N) |n| {
                const sc = @as(f64, ws[n]);
                var acc: f64 = 0.0;
                for (0..K) |k| {
                    const wv = @as(f64, qs.bf16ToF32(qs.f32ToBf16(@floatCast(decodeFp8E4m3F64(wf[n * K + k]) * sc))));
                    acc += @as(f64, qs.bf16ToF32(x_h[m * K + k])) * wv;
                }
                const err = @abs(@as(f64, qs.bf16ToF32(yh[m * N + n])) - acc);
                if (err > max_err) max_err = err;
                try std.testing.expect(err <= @max(0.08, 0.03 * @abs(acc)));
            }
        }
        std.debug.print("[turbonax gpu-parity-extra nax_bf16] fp8_e4m3 (67x71x256) max_f64_err={e:.3}\n", .{max_err});
    }

    // 4. GGUF Q4_0 (`nax_bf16_gemm_q4_0_bf16`: 18B = f16 d + 16B split-half nibbles)
    {
        const w_q40 = try arena.allocTensor(&.{ N * NB32 * 18 }, .uint8);
        const y = try arena.allocTensor(&.{ M, N }, .bfloat16);

        var prng = std.Random.DefaultPrng.init(0xE104_0001);
        const r = prng.random();
        const wb = w_q40.hostSlice(u8).?;
        for (0..N) |n| {
            for (0..NB32) |b| {
                const off = (n * NB32 + b) * 18;
                const d_bits = f32ToF16Bits(0.02 + r.float(f32) * 0.06);
                std.mem.writeInt(u16, wb[off..][0..2], d_bits, .little);
                for (0..16) |i| wb[off + 2 + i] = r.int(u8);
            }
        }

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        _ = try bf16.dispatch.encode(
            ctx.dev,
            &ctx.pipelines,
            &enc,
            x,
            .{ .gguf_q4_0 = .{ .blocks = w_q40 } },
            .none,
            y,
        );
        enc.end();
        _ = try cb.commitAndWait();

        const yh = y.hostSlice(u16).?;
        var max_err: f64 = 0.0;
        for (0..M) |m| {
            for (0..N) |n| {
                var acc: f64 = 0.0;
                for (0..NB32) |b| {
                    const off = (n * NB32 + b) * 18;
                    const d = f16BitsToF64(std.mem.readInt(u16, wb[off..][0..2], .little));
                    for (0..32) |e| {
                        const packed_byte = wb[off + 2 + (e & 15)];
                        const nib: i32 = if (e < 16)
                            @as(i32, packed_byte & 0x0F)
                        else
                            @as(i32, (packed_byte >> 4) & 0x0F);
                        const wv = @as(f64, qs.bf16ToF32(qs.f32ToBf16(@floatCast(@as(f64, @floatFromInt(nib - 8)) * d))));
                        acc += @as(f64, qs.bf16ToF32(x_h[m * K + b * 32 + e])) * wv;
                    }
                }
                const err = @abs(@as(f64, qs.bf16ToF32(yh[m * N + n])) - acc);
                if (err > max_err) max_err = err;
                try std.testing.expect(err <= @max(0.08, 0.03 * @abs(acc)));
            }
        }
        std.debug.print("[turbonax gpu-parity-extra nax_bf16] gguf_q4_0 (67x71x256) max_f64_err={e:.3}\n", .{max_err});
    }

    // 5. GGUF Q8_0 (`nax_bf16_gemm_q8_0_bf16`: 34B = f16 d + 32B signed i8)
    {
        const w_q80 = try arena.allocTensor(&.{ N * NB32 * 34 }, .uint8);
        const y = try arena.allocTensor(&.{ M, N }, .bfloat16);

        var prng = std.Random.DefaultPrng.init(0xE105_0001);
        const r = prng.random();
        const wb = w_q80.hostSlice(u8).?;
        for (0..N) |n| {
            for (0..NB32) |b| {
                const off = (n * NB32 + b) * 34;
                const d_bits = f32ToF16Bits(0.004 + r.float(f32) * 0.01);
                std.mem.writeInt(u16, wb[off..][0..2], d_bits, .little);
                for (0..32) |i| wb[off + 2 + i] = @bitCast(r.intRangeAtMost(i8, -63, 63));
            }
        }

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        _ = try bf16.dispatch.encode(
            ctx.dev,
            &ctx.pipelines,
            &enc,
            x,
            .{ .gguf_q8_0 = .{ .blocks = w_q80 } },
            .none,
            y,
        );
        enc.end();
        _ = try cb.commitAndWait();

        const yh = y.hostSlice(u16).?;
        var max_err: f64 = 0.0;
        for (0..M) |m| {
            for (0..N) |n| {
                var acc: f64 = 0.0;
                for (0..NB32) |b| {
                    const off = (n * NB32 + b) * 34;
                    const d = f16BitsToF64(std.mem.readInt(u16, wb[off..][0..2], .little));
                    for (0..32) |e| {
                        const qv: i8 = @bitCast(wb[off + 2 + e]);
                        const wv = @as(f64, qs.bf16ToF32(qs.f32ToBf16(@floatCast(@as(f64, @floatFromInt(qv)) * d))));
                        acc += @as(f64, qs.bf16ToF32(x_h[m * K + b * 32 + e])) * wv;
                    }
                }
                const err = @abs(@as(f64, qs.bf16ToF32(yh[m * N + n])) - acc);
                if (err > max_err) max_err = err;
                try std.testing.expect(err <= @max(0.08, 0.03 * @abs(acc)));
            }
        }
        std.debug.print("[turbonax gpu-parity-extra nax_bf16] gguf_q8_0 (67x71x256) max_f64_err={e:.3}\n", .{max_err});
    }

    // 6. Dense BF16 NT + Bias epilogue (`nax_bf16_gemm_nt_bias_bf16`)
    {
        const w = try arena.allocTensor(&.{ N, K }, .bfloat16);
        const bias = try arena.allocTensor(&.{N}, .bfloat16);
        const y = try arena.allocTensor(&.{ M, N }, .bfloat16);
        fillRandomBf16(w.hostSlice(u16).?, 0xE106_0001, 0.45);
        fillRandomBf16(bias.hostSlice(u16).?, 0xE106_0002, 0.75);

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        _ = try bf16.dispatch.encode(
            ctx.dev,
            &ctx.pipelines,
            &enc,
            x,
            .{ .dense_bf16_nt = .{ .weight = w } },
            .{ .bias_add = .{ .bias = bias } },
            y,
        );
        enc.end();
        _ = try cb.commitAndWait();

        const wh = w.hostSlice(u16).?;
        const bh = bias.hostSlice(u16).?;
        const yh = y.hostSlice(u16).?;
        var max_err: f64 = 0.0;
        for (0..M) |m| {
            for (0..N) |n| {
                var acc: f64 = 0.0;
                for (0..K) |k| {
                    acc += @as(f64, qs.bf16ToF32(x_h[m * K + k])) * @as(f64, qs.bf16ToF32(wh[n * K + k]));
                }
                acc += @as(f64, qs.bf16ToF32(bh[n]));
                const err = @abs(@as(f64, qs.bf16ToF32(yh[m * N + n])) - acc);
                if (err > max_err) max_err = err;
                try std.testing.expect(err <= @max(0.08, 0.03 * @abs(acc)));
            }
        }
        std.debug.print("[turbonax gpu-parity-extra nax_bf16] dense_nt+bias (67x71x256) max_f64_err={e:.3}\n", .{max_err});
    }
}

// ============================================================================
// 2. NAX Prefill Attention BF16 (4 variants) & INT8 (dk256_wn2)
// ============================================================================

test "gpu-parity-extra attn: NAX Prefill BF16 (dk128/dk192 wn1/wn2) & NAX Prefill INT8 (dk256 wn2)" {
    const alloc = std.testing.allocator;
    var ctx = try qs.Context.init(alloc);
    defer ctx.deinit();
    if (!requireNaxDevice(&ctx)) return error.SkipZigTest;
    var arena = try ctx.createArena(16 * 1024 * 1024);
    defer arena.deinit();

    // 1. All 4 BF16 NAX Prefill variants (causal + GQA + partial Q/K tail tiles, window + sinks,
    //    multi-pass fp32 state handoff, and non-causal)
    {
        const Bf16Case = struct {
            variant: attn.bf16.NaxPrefillVariant,
            h: usize,
            hk: usize,
            ql: usize,
            kl: usize,
            window: usize,
            causal: bool,
            sinks: bool,
            two_pass: bool,
            seed: u64,
        };
        const cases = [_]Bf16Case{
            // Causal + GQA + partial Q (70 % 64 != 0, 70 % 32 != 0) & partial K (100 % 32 != 0)
            .{ .variant = .dk128_wn1, .h = 4, .hk = 2, .ql = 70, .kl = 100, .window = 0, .causal = true, .sinks = false, .two_pass = false, .seed = 0xE201 },
            // Sliding window + learned sinks + partial tiles
            .{ .variant = .dk128_wn1, .h = 4, .hk = 2, .ql = 70, .kl = 100, .window = 40, .causal = true, .sinks = true, .two_pass = false, .seed = 0xE202 },
            // dk128_wn2 causal + GQA + partial tiles
            .{ .variant = .dk128_wn2, .h = 4, .hk = 2, .ql = 70, .kl = 100, .window = 0, .causal = true, .sinks = false, .two_pass = false, .seed = 0xE203 },
            // dk128_wn2 non-causal + GQA + partial tiles
            .{ .variant = .dk128_wn2, .h = 4, .hk = 2, .ql = 38, .kl = 70, .window = 0, .causal = false, .sinks = false, .two_pass = false, .seed = 0xE204 },
            // dk192_wn1 causal + GQA + multi-pass fp32 state handoff across key tiles
            .{ .variant = .dk192_wn1, .h = 4, .hk = 2, .ql = 70, .kl = 100, .window = 0, .causal = true, .sinks = false, .two_pass = true, .seed = 0xE205 },
            // dk192_wn2 causal + GQA + window + sinks
            .{ .variant = .dk192_wn2, .h = 4, .hk = 2, .ql = 70, .kl = 100, .window = 48, .causal = true, .sinks = true, .two_pass = false, .seed = 0xE206 },
            // dk192_wn2 non-causal + GQA + partial tiles
            .{ .variant = .dk192_wn2, .h = 4, .hk = 2, .ql = 38, .kl = 70, .window = 0, .causal = false, .sinks = false, .two_pass = false, .seed = 0xE207 },
        };

        for (cases) |tc| {
            try arena.reset();
            const dk: usize = tc.variant.dk();
            const dv: usize = tc.variant.dv();
            const bq: usize = tc.variant.bq();
            const nq: usize = ceilDivU32(@intCast(tc.ql), @intCast(bq));
            const nk: u32 = ceilDivU32(@intCast(tc.kl), attn.bf16.NAX_PREFILL_BK);
            const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(dk)));

            const q_f32 = try alloc.alloc(f32, tc.h * tc.ql * dk);
            defer alloc.free(q_f32);
            const k_f32 = try alloc.alloc(f32, tc.hk * tc.kl * dk);
            defer alloc.free(k_f32);
            const v_f32 = try alloc.alloc(f32, tc.hk * tc.kl * dv);
            defer alloc.free(v_f32);
            const s_f32 = try alloc.alloc(f32, if (tc.sinks) tc.h else 0);
            defer alloc.free(s_f32);
            const y_f32 = try alloc.alloc(f32, tc.h * tc.ql * dv);
            defer alloc.free(y_f32);

            nax_attn_oracle.fillNormalBf16(q_f32, 0.0, 0.5, tc.seed);
            nax_attn_oracle.fillNormalBf16(k_f32, 0.0, 0.5, tc.seed + 10);
            nax_attn_oracle.fillNormalBf16(v_f32, 0.0, 0.5, tc.seed + 20);
            if (tc.sinks) nax_attn_oracle.fillNormalBf16(s_f32, 0.8, 0.4, tc.seed + 30);

            const q_t = try arena.allocTensor(&.{ 1, @intCast(tc.h), @intCast(tc.ql), @intCast(dk) }, .bfloat16);
            const k_t = try arena.allocTensor(&.{ 1, @intCast(tc.hk), @intCast(tc.kl), @intCast(dk) }, .bfloat16);
            const v_t = try arena.allocTensor(&.{ 1, @intCast(tc.hk), @intCast(tc.kl), @intCast(dv) }, .bfloat16);
            const sink_len: usize = if (tc.sinks) tc.h else 1;
            const sinks_t = try arena.allocTensor(&.{@intCast(sink_len)}, .bfloat16);
            const out_t = try arena.allocTensor(&.{ 1, @intCast(tc.h), @intCast(tc.ql), @intCast(dv) }, .bfloat16);

            copyF32ToBf16Tensor(q_t.hostSlice(u16).?, q_f32);
            copyF32ToBf16Tensor(k_t.hostSlice(u16).?, k_f32);
            copyF32ToBf16Tensor(v_t.hostSlice(u16).?, v_f32);
            if (tc.sinks) {
                copyF32ToBf16Tensor(sinks_t.hostSlice(u16).?, s_f32);
            } else {
                sinks_t.hostSlice(u16).?[0] = 0;
            }

            if (tc.two_pass) {
                const kb_mid: u32 = nk / 2;
                const state_elems: usize = tc.h * nq * bq * (dv + 2);
                const dummy_state_in = try arena.allocTensor(&.{1}, .float32);
                const dummy_state_out = try arena.allocTensor(&.{1}, .float32);
                const dummy_out = try arena.allocTensor(&.{1}, .bfloat16);
                const mid_state = try arena.allocTensor(&.{@intCast(state_elems)}, .float32);
                const cfg1_t = try arena.allocTensor(&.{28}, .int32);
                const cfg2_t = try arena.allocTensor(&.{28}, .int32);

                const opts1: attn.bf16.NaxPrefillOptions = .{
                    .scale = scale,
                    .window = @intCast(tc.window),
                    .causal = tc.causal,
                    .has_sinks = tc.sinks,
                    .first_pass = true,
                    .last_pass = false,
                    .kb_begin = 0,
                    .kb_end = kb_mid,
                };
                const opts2: attn.bf16.NaxPrefillOptions = .{
                    .scale = scale,
                    .window = @intCast(tc.window),
                    .causal = tc.causal,
                    .has_sinks = tc.sinks,
                    .first_pass = false,
                    .last_pass = true,
                    .kb_begin = kb_mid,
                    .kb_end = nk,
                };
                writePrefillCfg(cfg1_t, try attn.bf16.packNaxPrefillCfg(tc.variant, q_t.facts(), k_t.facts(), v_t.facts(), opts1));
                writePrefillCfg(cfg2_t, try attn.bf16.packNaxPrefillCfg(tc.variant, q_t.facts(), k_t.facts(), v_t.facts(), opts2));

                {
                    var cb = try ctx.beginCommandBuffer(true);
                    var enc = try cb.beginCompute();
                    _ = try attn.bf16.encodeNaxPrefill(ctx.dev, &ctx.pipelines, &enc, tc.variant, .{
                        .q = q_t,
                        .k = k_t,
                        .v = v_t,
                        .sinks = sinks_t,
                        .state_in = dummy_state_in,
                        .cfg = cfg1_t,
                        .out = dummy_out,
                        .state_out = mid_state,
                    }, opts1);
                    enc.end();
                    _ = try cb.commitAndWait();
                }
                {
                    var cb = try ctx.beginCommandBuffer(true);
                    var enc = try cb.beginCompute();
                    _ = try attn.bf16.encodeNaxPrefill(ctx.dev, &ctx.pipelines, &enc, tc.variant, .{
                        .q = q_t,
                        .k = k_t,
                        .v = v_t,
                        .sinks = sinks_t,
                        .state_in = mid_state,
                        .cfg = cfg2_t,
                        .out = out_t,
                        .state_out = dummy_state_out,
                    }, opts2);
                    enc.end();
                    _ = try cb.commitAndWait();
                }
            } else {
                const dummy_state_in = try arena.allocTensor(&.{1}, .float32);
                const dummy_state_out = try arena.allocTensor(&.{1}, .float32);
                const cfg_t = try arena.allocTensor(&.{28}, .int32);
                const opts: attn.bf16.NaxPrefillOptions = .{
                    .scale = scale,
                    .window = @intCast(tc.window),
                    .causal = tc.causal,
                    .has_sinks = tc.sinks,
                    .first_pass = true,
                    .last_pass = true,
                    .kb_begin = 0,
                    .kb_end = nk,
                };
                writePrefillCfg(cfg_t, try attn.bf16.packNaxPrefillCfg(tc.variant, q_t.facts(), k_t.facts(), v_t.facts(), opts));

                var cb = try ctx.beginCommandBuffer(true);
                var enc = try cb.beginCompute();
                _ = try attn.bf16.encodeNaxPrefill(ctx.dev, &ctx.pipelines, &enc, tc.variant, .{
                    .q = q_t,
                    .k = k_t,
                    .v = v_t,
                    .sinks = sinks_t,
                    .state_in = dummy_state_in,
                    .cfg = cfg_t,
                    .out = out_t,
                    .state_out = dummy_state_out,
                }, opts);
                enc.end();
                _ = try cb.commitAndWait();
            }

            copyBf16TensorToF32(y_f32, out_t.hostSlice(u16).?);

            if (tc.causal) {
                const oracle_case: nax_attn_oracle.Case = .{
                    .dk = dk,
                    .h = tc.h,
                    .hk = tc.hk,
                    .ql = tc.ql,
                    .kl = tc.kl,
                    .window = tc.window,
                    .sinks = tc.sinks,
                };
                const host: nax_attn_oracle.Host = .{
                    .q = q_f32,
                    .k = k_f32,
                    .v = v_f32,
                    .sinks = s_f32,
                };
                const t = try nax_attn_oracle.tally(alloc, oracle_case, &host, y_f32, .none);
                try std.testing.expect(t.changed == tc.h * tc.ql * dv);
                try std.testing.expectEqual(@as(usize, 0), t.miss);
            } else {
                // Exact f64 non-causal attention reference (attends all 0..kl keys).
                const gqa = tc.h / tc.hk;
                const scale64: f64 = 1.0 / @sqrt(@as(f64, @floatFromInt(dk)));
                const sc = try alloc.alloc(f64, tc.kl);
                defer alloc.free(sc);
                var ref: [128]f64 = undefined;
                var max_err: f64 = 0.0;
                for (0..tc.h) |h| {
                    const hk = h / gqa;
                    for (0..tc.ql) |i| {
                        const qr = q_f32[(h * tc.ql + i) * dk ..][0..dk];
                        var mx: f64 = -std.math.inf(f64);
                        for (0..tc.kl) |j| {
                            const kr = k_f32[(hk * tc.kl + j) * dk ..][0..dk];
                            var acc: f64 = 0.0;
                            for (qr, kr) |a, b| acc += @as(f64, a) * @as(f64, b);
                            sc[j] = acc * scale64;
                            mx = @max(mx, sc[j]);
                        }
                        var z: f64 = 0.0;
                        @memset(&ref, 0.0);
                        for (0..tc.kl) |j| {
                            const pj = @exp(sc[j] - mx);
                            z += pj;
                            const vr = v_f32[(hk * tc.kl + j) * dv ..][0..dv];
                            for (vr, &ref) |vv, *o| o.* += pj * @as(f64, vv);
                        }
                        const got = y_f32[(h * tc.ql + i) * dv ..][0..dv];
                        for (got, ref) |gval, oval| {
                            const r = oval / z;
                            const err = @abs(@as(f64, gval) - r);
                            if (err > max_err) max_err = err;
                            try std.testing.expect(err <= @max(0.025, 0.025 * @abs(r)));
                        }
                    }
                }
                std.debug.print("[turbonax gpu-parity-extra attn] nax_prefill_bf16_{s} non-causal max_err={e:.3}\n", .{ @tagName(tc.variant), max_err });
            }
            std.debug.print(
                "[turbonax gpu-parity-extra attn] nax_prefill_bf16_{s} causal={} win={d} sinks={} two_pass={} PASS\n",
                .{ @tagName(tc.variant), tc.causal, tc.window, tc.sinks, tc.two_pass },
            );
        }
    }

    // 2. NAX Prefill INT8 (`nax_prefill_int8_dk256_wn2`, DK=DV=256, WM=4, WN=2)
    //    End-to-end with `encodeNaxAttnQ8Quant` (per-tile Q + mean-subtracted K).
    {
        const Q8Case = struct {
            h: usize,
            hk: usize,
            ql: usize,
            kl: usize,
            causal: bool,
            subtract_mean_k: bool,
            seed: u64,
        };
        const cases = [_]Q8Case{
            .{ .h = 4, .hk = 2, .ql = 70, .kl = 100, .causal = true, .subtract_mean_k = true, .seed = 0xE210 },
            .{ .h = 4, .hk = 2, .ql = 40, .kl = 70, .causal = false, .subtract_mean_k = false, .seed = 0xE211 },
        };

        for (cases) |tc| {
            try arena.reset();
            const D: usize = 256;
            const nq: usize = ceilDivU32(@intCast(tc.ql), attn.int8.NAX_Q8_BQ);
            const nk: u32 = ceilDivU32(@intCast(tc.kl), attn.int8.NAX_Q8_BK);
            const scale: f32 = 1.0 / 16.0; // 1 / sqrt(256)

            const q_t = try arena.allocTensor(&.{ 1, @intCast(tc.h), @intCast(tc.ql), D }, .bfloat16);
            const k_t = try arena.allocTensor(&.{ 1, @intCast(tc.hk), @intCast(tc.kl), D }, .bfloat16);
            const v_t = try arena.allocTensor(&.{ 1, @intCast(tc.hk), @intCast(tc.kl), D }, .bfloat16);
            const qi_t = try arena.allocTensor(&.{ 1, @intCast(tc.h), @intCast(tc.ql), D }, .int8);
            const ki_t = try arena.allocTensor(&.{ 1, @intCast(tc.hk), @intCast(tc.kl), D }, .int8);
            const qs_t = try arena.allocTensor(&.{ 1, @intCast(tc.h), @intCast(nq) }, .float32);
            const ks_t = try arena.allocTensor(&.{ 1, @intCast(tc.hk), @intCast(nk) }, .float32);
            const sinks_t = try arena.allocTensor(&.{1}, .bfloat16);
            const state_in = try arena.allocTensor(&.{1}, .float32);
            const state_out = try arena.allocTensor(&.{1}, .float32);
            const cfg_t = try arena.allocTensor(&.{28}, .int32);
            const out_t = try arena.allocTensor(&.{ 1, @intCast(tc.h), @intCast(tc.ql), D }, .bfloat16);

            fillRandomBf16(q_t.hostSlice(u16).?, tc.seed, 0.45);
            fillRandomBf16(k_t.hostSlice(u16).?, tc.seed + 10, 0.45);
            fillRandomBf16(v_t.hostSlice(u16).?, tc.seed + 20, 0.5);
            sinks_t.hostSlice(u16).?[0] = 0;

            // Inject channel DC bias into K when testing subtract_mean_k to verify shift invariance!
            if (tc.subtract_mean_k) {
                const kh = k_t.hostSlice(u16).?;
                for (0..tc.hk) |hk| {
                    for (0..tc.kl) |t| {
                        for (0..D) |d| {
                            const idx = (hk * tc.kl + t) * D + d;
                            const dc: f32 = if ((d & 1) == 0) 1.5 else -1.25;
                            kh[idx] = qs.f32ToBf16(qs.bf16ToF32(kh[idx]) + dc);
                        }
                    }
                }
            }

            // Stage 1: Quantize Q (tile_rows = 64) and K (tile_rows = 32, optional subtract_mean)
            {
                var cb = try ctx.beginCommandBuffer(true);
                var enc = try cb.beginCompute();
                _ = try attn.int8.encodeNaxAttnQ8Quant(ctx.dev, &ctx.pipelines, &enc, .{
                    .src = q_t,
                    .q_out = qi_t,
                    .s_out = qs_t,
                }, .{ .tile_rows = attn.int8.NAX_Q8_BQ, .subtract_mean = false });
                _ = try attn.int8.encodeNaxAttnQ8Quant(ctx.dev, &ctx.pipelines, &enc, .{
                    .src = k_t,
                    .q_out = ki_t,
                    .s_out = ks_t,
                }, .{ .tile_rows = attn.int8.NAX_Q8_BK, .subtract_mean = tc.subtract_mean_k });
                enc.end();
                _ = try cb.commitAndWait();
            }

            // Stage 2: Run NAX Prefill INT8 DK=DV=256 WN=2
            const opts: attn.int8.NaxPrefillQ8Options = .{
                .scale = scale,
                .window = 0,
                .causal = tc.causal,
                .has_sinks = false,
                .first_pass = true,
                .last_pass = true,
                .kb_begin = 0,
                .kb_end = nk,
            };
            writePrefillCfg(cfg_t, try attn.int8.packNaxPrefillQ8Cfg(q_t.facts(), k_t.facts(), v_t.facts(), opts));
            {
                var cb = try ctx.beginCommandBuffer(true);
                var enc = try cb.beginCompute();
                _ = try attn.int8.encodeNaxPrefillQ8(ctx.dev, &ctx.pipelines, &enc, .{
                    .q = q_t,
                    .k = k_t,
                    .v = v_t,
                    .sinks = sinks_t,
                    .state_in = state_in,
                    .cfg = cfg_t,
                    .qi = qi_t,
                    .ki = ki_t,
                    .qs = qs_t,
                    .ks = ks_t,
                    .out = out_t,
                    .state_out = state_out,
                }, opts);
                enc.end();
                _ = try cb.commitAndWait();
            }

            // Verify against BOTH (a) exact f64 attention over quantized (qi, qs, ki, ks) + BF16 V,
            // and (b) exact f64 attention over original BF16 (Q, K, V).
            const qh = q_t.hostSlice(u16).?;
            const kh = k_t.hostSlice(u16).?;
            const vh = v_t.hostSlice(u16).?;
            const qih = qi_t.hostSlice(i8).?;
            const kih = ki_t.hostSlice(i8).?;
            const qsh = qs_t.hostSlice(f32).?;
            const ksh = ks_t.hostSlice(f32).?;
            const oh = out_t.hostSlice(u16).?;

            const gqa = tc.h / tc.hk;
            const scale64: f64 = @as(f64, scale);
            const sc_q = try alloc.alloc(f64, tc.kl);
            defer alloc.free(sc_q);
            const sc_bf = try alloc.alloc(f64, tc.kl);
            defer alloc.free(sc_bf);
            var ref_q: [D]f64 = undefined;
            var ref_bf: [D]f64 = undefined;
            var max_q_err: f64 = 0.0;
            var max_bf_err: f64 = 0.0;

            for (0..tc.h) |h| {
                const hk = h / gqa;
                for (0..tc.ql) |i| {
                    const k_lim = if (tc.causal) (i + tc.kl - tc.ql + 1) else tc.kl;
                    const q_tile = i / attn.int8.NAX_Q8_BQ;
                    const q_sc = @as(f64, qsh[h * nq + q_tile]);
                    var mx_q: f64 = -std.math.inf(f64);
                    var mx_bf: f64 = -std.math.inf(f64);
                    for (0..k_lim) |j| {
                        const k_tile = j / attn.int8.NAX_Q8_BK;
                        const k_sc = @as(f64, ksh[hk * @as(usize, nk) + k_tile]);
                        var idot: i64 = 0;
                        var fdot: f64 = 0.0;
                        const q_base = (h * tc.ql + i) * D;
                        const k_base = (hk * tc.kl + j) * D;
                        for (0..D) |d| {
                            idot += @as(i64, qih[q_base + d]) * @as(i64, kih[k_base + d]);
                            fdot += @as(f64, qs.bf16ToF32(qh[q_base + d])) * @as(f64, qs.bf16ToF32(kh[k_base + d]));
                        }
                        sc_q[j] = @as(f64, @floatFromInt(idot)) * q_sc * k_sc * scale64;
                        sc_bf[j] = fdot * scale64;
                        mx_q = @max(mx_q, sc_q[j]);
                        mx_bf = @max(mx_bf, sc_bf[j]);
                    }
                    var z_q: f64 = 0.0;
                    var z_bf: f64 = 0.0;
                    @memset(&ref_q, 0.0);
                    @memset(&ref_bf, 0.0);
                    for (0..k_lim) |j| {
                        const pq = @exp(sc_q[j] - mx_q);
                        const pbf = @exp(sc_bf[j] - mx_bf);
                        z_q += pq;
                        z_bf += pbf;
                        const v_base = (hk * tc.kl + j) * D;
                        for (0..D) |d| {
                            const vv = @as(f64, qs.bf16ToF32(vh[v_base + d]));
                            ref_q[d] += pq * vv;
                            ref_bf[d] += pbf * vv;
                        }
                    }
                    const o_base = (h * tc.ql + i) * D;
                    for (0..D) |d| {
                        const got = @as(f64, qs.bf16ToF32(oh[o_base + d]));
                        const rq = ref_q[d] / z_q;
                        const rbf = ref_bf[d] / z_bf;
                        const eq = @abs(got - rq);
                        const ebf = @abs(got - rbf);
                        if (eq > max_q_err) max_q_err = eq;
                        if (ebf > max_bf_err) max_bf_err = ebf;
                        try std.testing.expect(eq <= @max(0.025, 0.025 * @abs(rq)));
                        try std.testing.expect(ebf <= @max(0.08, 0.06 * @abs(rbf)));
                    }
                }
            }
            std.debug.print(
                "[turbonax gpu-parity-extra attn] nax_prefill_int8_dk256_wn2 causal={} sub_mean={} q8_err={e:.3} bf16_err={e:.3} PASS\n",
                .{ tc.causal, tc.subtract_mean_k, max_q_err, max_bf_err },
            );
        }
    }
}

// ============================================================================
// 3. Lane Decode Attention (partial + tail + merge) & QSA Gather/Tree
// ============================================================================

test "gpu-parity-extra attn: Lane Decode Attention (partial + tail + merge) & QSA gather/tree" {
    const alloc = std.testing.allocator;
    var ctx = try qs.Context.init(alloc);
    defer ctx.deinit();
    if (!requireNaxDevice(&ctx)) return error.SkipZigTest;
    var arena = try ctx.createArena(16 * 1024 * 1024);
    defer arena.deinit();

    // 1. Lane Decode Attention (`lane_attn_partial_bf16` -> `lane_attn_tail_bf16` -> `lane_attn_merge_bf16`)
    //    Verified against `turbonax.oracles.lane_attn_f64` for BOTH chain and branching-tree windows,
    //    with multi-chunk prefix (CT=1 finished chunk) + partial-chunk resume (PT=960 > 512) + NCB=2 tail chunks!
    {
        const H: usize = 8;
        const HKV: usize = 2;
        const G: u32 = H / HKV;
        const W: usize = 6;
        const D: usize = lane_attn_oracle.D; // 256
        const SCALE: f32 = 1.0 / 16.0;

        // Mode 0: chain window (P=1020, PT=960, LK=1026 -> CA=2, CT=1, NCB=2)
        // Mode 1: branching tree window (P=1022, PT=960, LK=1028, parents={-1,0,0,1,2,3} -> CA=2, CT=1, NCB=2)
        for ([_]bool{ true, false }) |is_chain| {
            try arena.reset();
            const committed: usize = if (is_chain) 1020 else 1022;
            const pt: u32 = @intCast((committed / 64) * 64); // 960
            const lk: usize = committed + W;
            const maxd: usize = if (is_chain) W else 4;
            const ca: u32 = ceilDivU32(pt, attn.bf16.LANE_CHUNK_KEYS); // 2
            const c0: u32 = pt / attn.bf16.LANE_CHUNK_KEYS; // 1
            const max_depth: usize = if (is_chain) (W - 1) else 3;
            const total_chunks: u32 = ceilDivU32(@intCast(committed + max_depth + 1), attn.bf16.LANE_CHUNK_KEYS); // 3
            const ncb: u32 = total_chunks - c0; // 2
            const sga: u32 = ceilDivU32(G * @as(u32, @intCast(W)), 16); // ceil(24/16) = 2
            const rpa: u32 = sga * 16; // 32
            const sg: u32 = sga; // 2

            const q_f32 = try alloc.alloc(f32, H * W * D);
            defer alloc.free(q_f32);
            const k_f32 = try alloc.alloc(f32, HKV * lk * D);
            defer alloc.free(k_f32);
            const v_f32 = try alloc.alloc(f32, HKV * lk * D);
            defer alloc.free(v_f32);
            const y_f32 = try alloc.alloc(f32, H * W * D);
            defer alloc.free(y_f32);

            const seed: u64 = if (is_chain) 0xE301 else 0xE302;
            lane_attn_oracle.fillNormalBf16(q_f32, seed);
            lane_attn_oracle.fillNormalBf16(k_f32, seed + 10);
            lane_attn_oracle.fillNormalBf16(v_f32, seed + 20);

            const q_t = try arena.allocTensor(&.{ 1, H, W, D }, .bfloat16);
            const k_t = try arena.allocTensor(&.{ 1, HKV, @intCast(lk), D }, .bfloat16);
            const v_t = try arena.allocTensor(&.{ 1, HKV, @intCast(lk), D }, .bfloat16);
            const paths_t = try arena.allocTensor(&.{ W, @intCast(maxd) }, .int32);
            const depths_t = try arena.allocTensor(&.{W}, .int32);
            const poa_t = try arena.allocTensor(&.{ HKV, @intCast(ca), @intCast(rpa), D }, .float32);
            const pma_t = try arena.allocTensor(&.{ HKV, @intCast(ca), @intCast(rpa) }, .float32);
            const pla_t = try arena.allocTensor(&.{ HKV, @intCast(ca), @intCast(rpa) }, .float32);
            const pob_t = try arena.allocTensor(&.{ @intCast(HKV * @as(usize, ncb) * W * 16), D }, .float32);
            const pmb_t = try arena.allocTensor(&.{ HKV, @intCast(ncb), W, 16 }, .float32);
            const plb_t = try arena.allocTensor(&.{ HKV, @intCast(ncb), W, 16 }, .float32);
            const out_t = try arena.allocTensor(&.{ 1, H, W, D }, .bfloat16);

            copyF32ToBf16Tensor(q_t.hostSlice(u16).?, q_f32);
            copyF32ToBf16Tensor(k_t.hostSlice(u16).?, k_f32);
            copyF32ToBf16Tensor(v_t.hostSlice(u16).?, v_f32);

            const paths_h = paths_t.hostSlice(i32).?;
            const depths_h = depths_t.hostSlice(i32).?;
            @memset(paths_h, 0);
            if (is_chain) {
                for (0..W) |r| {
                    depths_h[r] = @intCast(r);
                    for (0..r + 1) |i| paths_h[r * maxd + i] = @intCast(i);
                }
            } else {
                const parents = [_]i32{ -1, 0, 0, 1, 2, 3 };
                for (0..W) |r| {
                    depths_h[r] = if (parents[r] < 0) 0 else depths_h[@intCast(parents[r])] + 1;
                    var cur: i32 = @intCast(r);
                    var dep = depths_h[r];
                    while (cur >= 0) : (dep -= 1) {
                        paths_h[r * maxd + @as(usize, @intCast(dep))] = cur;
                        cur = parents[@intCast(cur)];
                    }
                }
            }

            // Stage 1: Partial over committed prefix tiles [0, PT)
            {
                var cb = try ctx.beginCommandBuffer(true);
                var enc = try cb.beginCompute();
                _ = try attn.bf16.encodeLanePartial(ctx.dev, &ctx.pipelines, &enc, .{
                    .q = q_t,
                    .k = k_t,
                    .v = v_t,
                    .po = poa_t,
                    .pm = pma_t,
                    .pl = pla_t,
                }, .{
                    .prefix_tiles = pt,
                    .n_chunks = ca,
                    .sg = sg,
                    .scale = SCALE,
                });
                enc.end();
                _ = try cb.commitAndWait();
            }

            // Stage 2: Tail over [PT, committed) + window path keys (resuming chunk c0 from partial)
            {
                var cb = try ctx.beginCommandBuffer(true);
                var enc = try cb.beginCompute();
                _ = try attn.bf16.encodeLaneTail(ctx.dev, &ctx.pipelines, &enc, .{
                    .q = q_t,
                    .k = k_t,
                    .v = v_t,
                    .paths = paths_t,
                    .depths = depths_t,
                    .poa = poa_t,
                    .pma = pma_t,
                    .pla = pla_t,
                    .po = pob_t,
                    .pm = pmb_t,
                    .pl = plb_t,
                }, .{
                    .prefix_len = @intCast(committed),
                    .prefix_tiles = pt,
                    .ncb = ncb,
                    .ca = ca,
                    .rpa = rpa,
                    .maxd = @intCast(maxd),
                    .scale = SCALE,
                });
                enc.end();
                _ = try cb.commitAndWait();
            }

            // Stage 3: Merge finished prefix chunks + tail chunks -> BF16 [1, H, W, 256]
            {
                var cb = try ctx.beginCommandBuffer(true);
                var enc = try cb.beginCompute();
                _ = try attn.bf16.encodeLaneMerge(ctx.dev, &ctx.pipelines, &enc, .{
                    .poa = poa_t,
                    .pma = pma_t,
                    .pla = pla_t,
                    .pob = pob_t,
                    .pmb = pmb_t,
                    .plb = plb_t,
                    .out = out_t,
                }, .{
                    .gqa = G,
                    .prefix_tiles = pt,
                    .ncb = ncb,
                    .ca = ca,
                    .rpa = rpa,
                });
                enc.end();
                _ = try cb.commitAndWait();
            }

            copyBf16TensorToF32(y_f32, out_t.hostSlice(u16).?);
            const host: lane_attn_oracle.Host = .{
                .q = q_f32,
                .k = k_f32,
                .v = v_f32,
                .h = H,
                .hkv = HKV,
                .w = W,
                .lk = lk,
            };
            const rows: lane_attn_oracle.Rows = .{
                .chain = is_chain,
                .committed = committed,
                .depth = depths_h,
                .path = paths_h,
                .maxd = maxd,
            };
            const t = try lane_attn_oracle.tally(alloc, &host, rows, y_f32, .none);
            try std.testing.expectEqual(H * W * D, t.changed);
            try std.testing.expectEqual(@as(usize, 0), t.miss);
            std.debug.print(
                "[turbonax gpu-parity-extra attn] LaneDecode (partial+tail+merge, chain={}) checked={d} miss=0 PASS\n",
                .{ is_chain, t.changed },
            );
        }
    }

    // 2. QSA Gather Prefill (`qsa_gather_prefill_bf16`) AND Split-KV Decode
    //    (`qsa_gather_decode_partial_bf16` + `qsa_gather_decode_merge_bf16`)
    {
        try arena.reset();
        const HQ: usize = 4;
        const HKV: usize = 2;
        const S_LEN: usize = 5;
        const KV_LEN: usize = 45;
        const D_HEAD: usize = 128;
        const BLK_SIZE: u32 = 8;
        const Q_OFFSET: u32 = 40; // q_pos in 40..44 -> tail_start = 40
        const KTOP: usize = 4;
        const N_SPLITS: u32 = 3; // split 0: [0,2), split 1: [2,4), split 2: empty blocks + local_tail
        const SCALE: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(D_HEAD)));

        const q_t = try arena.allocTensor(&.{ 1, HQ, S_LEN, D_HEAD }, .bfloat16);
        const k_t = try arena.allocTensor(&.{ 1, HKV, KV_LEN, D_HEAD }, .bfloat16);
        const v_t = try arena.allocTensor(&.{ 1, HKV, KV_LEN, D_HEAD }, .bfloat16);
        const blk_t = try arena.allocTensor(&.{ S_LEN, KTOP }, .int32);
        const out_prefill = try arena.allocTensor(&.{ 1, HQ, S_LEN, D_HEAD }, .bfloat16);
        const pacc_t = try arena.allocTensor(&.{ S_LEN, HQ, @intCast(N_SPLITS), D_HEAD }, .float32);
        const pml_t = try arena.allocTensor(&.{ S_LEN, HQ, @intCast(N_SPLITS), 2 }, .float32);
        const out_decode = try arena.allocTensor(&.{ 1, HQ, S_LEN, D_HEAD }, .bfloat16);

        fillRandomBf16(q_t.hostSlice(u16).?, 0xE310_0001, 0.5);
        fillRandomBf16(k_t.hostSlice(u16).?, 0xE310_0002, 0.5);
        fillRandomBf16(v_t.hostSlice(u16).?, 0xE310_0003, 0.5);

        // Distinct block IDs per row including -1 sentinel and block 5 (>= tail_start=40) to test dedup!
        const blk_rows = [S_LEN][KTOP]i32{
            .{ 0, 2, 5, -1 },
            .{ 1, 3, 4, -1 },
            .{ 0, 4, 2, 5 },
            .{ 3, 1, -1, -1 },
            .{ 0, 1, 2, 3 },
        };
        const blkh = blk_t.hostSlice(i32).?;
        for (0..S_LEN) |s| {
            for (0..KTOP) |bi| blkh[s * KTOP + bi] = blk_rows[s][bi];
        }

        {
            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            _ = try attn.bf16.encodeQsaGatherPrefill(ctx.dev, &ctx.pipelines, &enc, .{
                .q = q_t,
                .k = k_t,
                .v = v_t,
                .blk_ids = blk_t,
                .out = out_prefill,
            }, .{
                .blk_size = BLK_SIZE,
                .q_offset = Q_OFFSET,
                .local_tail = true,
                .scale = SCALE,
            });
            _ = try attn.bf16.encodeQsaGatherDecodePartial(ctx.dev, &ctx.pipelines, &enc, .{
                .q = q_t,
                .k = k_t,
                .v = v_t,
                .blk_ids = blk_t,
                .pacc = pacc_t,
                .pml = pml_t,
            }, .{
                .n_splits = N_SPLITS,
                .blk_size = BLK_SIZE,
                .q_offset = Q_OFFSET,
                .local_tail = true,
                .scale = SCALE,
            });
            enc.end();
            _ = try cb.commitAndWait();
        }
        {
            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            _ = try attn.bf16.encodeQsaGatherDecodeMerge(ctx.dev, &ctx.pipelines, &enc, .{
                .pacc = pacc_t,
                .pml = pml_t,
                .out = out_decode,
            }, .{ .n_splits = N_SPLITS });
            enc.end();
            _ = try cb.commitAndWait();
        }

        const qh = q_t.hostSlice(u16).?;
        const kh = k_t.hostSlice(u16).?;
        const vh = v_t.hostSlice(u16).?;
        const op = out_prefill.hostSlice(u16).?;
        const od = out_decode.hostSlice(u16).?;

        const gqa = HQ / HKV;
        var keys_buf: [KV_LEN]usize = undefined;
        var sc_buf: [KV_LEN]f64 = undefined;
        var ref_o: [D_HEAD]f64 = undefined;
        var max_pf_err: f64 = 0.0;
        var max_dc_err: f64 = 0.0;

        for (0..S_LEN) |s| {
            const q_pos: usize = @as(usize, Q_OFFSET) + s;
            const tail_start: usize = (q_pos / BLK_SIZE) * BLK_SIZE;
            var n_keys: usize = 0;
            for (0..KTOP) |bi| {
                const bid = blkh[s * KTOP + bi];
                if (bid < 0) continue;
                const kb: usize = @as(usize, @intCast(bid)) * BLK_SIZE;
                const ke: usize = @min(kb + BLK_SIZE, @min(q_pos + 1, KV_LEN));
                for (kb..ke) |kp| {
                    if (kp >= tail_start) continue;
                    keys_buf[n_keys] = kp;
                    n_keys += 1;
                }
            }
            const t_end = @min(q_pos + 1, KV_LEN);
            for (tail_start..t_end) |kp| {
                keys_buf[n_keys] = kp;
                n_keys += 1;
            }
            const vis = keys_buf[0..n_keys];

            for (0..HQ) |hq| {
                const hk = hq / gqa;
                const q_base = (hq * S_LEN + s) * D_HEAD;
                var mx: f64 = -std.math.inf(f64);
                for (vis, 0..) |kp, ki| {
                    const k_base = (hk * KV_LEN + kp) * D_HEAD;
                    var dot: f64 = 0.0;
                    for (0..D_HEAD) |d| {
                        dot += @as(f64, qs.bf16ToF32(qh[q_base + d])) * @as(f64, qs.bf16ToF32(kh[k_base + d]));
                    }
                    sc_buf[ki] = dot * @as(f64, SCALE);
                    mx = @max(mx, sc_buf[ki]);
                }
                var z: f64 = 0.0;
                @memset(&ref_o, 0.0);
                for (vis, 0..) |kp, ki| {
                    const p = @exp(sc_buf[ki] - mx);
                    z += p;
                    const v_base = (hk * KV_LEN + kp) * D_HEAD;
                    for (0..D_HEAD) |d| ref_o[d] += p * @as(f64, qs.bf16ToF32(vh[v_base + d]));
                }
                for (0..D_HEAD) |d| {
                    const r = ref_o[d] / z;
                    const ep = @abs(@as(f64, qs.bf16ToF32(op[q_base + d])) - r);
                    const ed = @abs(@as(f64, qs.bf16ToF32(od[q_base + d])) - r);
                    if (ep > max_pf_err) max_pf_err = ep;
                    if (ed > max_dc_err) max_dc_err = ed;
                    const tol = @max(0.02, 0.02 * @abs(r));
                    try std.testing.expect(ep <= tol);
                    try std.testing.expect(ed <= tol);
                }
            }
        }
        std.debug.print(
            "[turbonax gpu-parity-extra attn] QsaGather (prefill err={e:.3}, split-decode+merge err={e:.3}) PASS\n",
            .{ max_pf_err, max_dc_err },
        );
    }

    // 3. QSA Tree Decode Batch (`qsa_tree_decode_batch_bf16` + `qsa_gather_decode_merge_bf16`)
    //    3 heterogeneous lanes in one batch:
    //    - Lane 0: dense history (kv_hist=19, ktop=0) + causal chain new tokens (n_q=2, n_new=2, anc=0)
    //    - Lane 1: sparse history (kv_hist=30, ktop=3, blk_size=8, with -1 sentinel) + branching tree (n_q=3, n_new=3, anc=0x531)
    //    - Lane 2: sparse history (kv_hist=25, ktop=2, blk_size=8) + no new tokens (n_q=1, n_new=0)
    {
        try arena.reset();
        const N_LANES: usize = 3;
        const N_SPLITS: u32 = 3;
        const HQ: usize = 4;
        const HKV: usize = 2;
        const D_HEAD: usize = 128;
        const TOTAL_Q: usize = 6; // 2 + 3 + 1
        const SCALE: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(D_HEAD)));

        const hist_lens = [N_LANES]usize{ 19, 30, 25 };
        const q_t = try arena.allocTensor(&.{ 1, HQ, TOTAL_Q, D_HEAD }, .bfloat16);
        const nk_t = try arena.allocTensor(&.{ 1, HKV, TOTAL_Q, D_HEAD }, .bfloat16);
        const nv_t = try arena.allocTensor(&.{ 1, HKV, TOTAL_Q, D_HEAD }, .bfloat16);
        const blk_t = try arena.allocTensor(&.{11}, .int32); // lane1: 3*3=9 + lane2: 1*2=2
        const meta_t = try arena.allocTensor(&.{ 8 + N_LANES * 8 }, .int32);
        var tk: [attn.bf16.QSA_MAX_TREE_LANES]qs.Tensor = undefined;
        var tv: [attn.bf16.QSA_MAX_TREE_LANES]qs.Tensor = undefined;
        for (0..attn.bf16.QSA_MAX_TREE_LANES) |li| {
            if (li < N_LANES) {
                tk[li] = try arena.allocTensor(&.{ 1, HKV, @intCast(hist_lens[li]), D_HEAD }, .bfloat16);
                tv[li] = try arena.allocTensor(&.{ 1, HKV, @intCast(hist_lens[li]), D_HEAD }, .bfloat16);
                fillRandomBf16(tk[li].hostSlice(u16).?, 0xE320_1000 + @as(u64, @intCast(li)) * 2, 0.5);
                fillRandomBf16(tv[li].hostSlice(u16).?, 0xE320_1001 + @as(u64, @intCast(li)) * 2, 0.5);
            } else {
                tk[li] = try arena.allocTensor(&.{1}, .bfloat16);
                tv[li] = try arena.allocTensor(&.{1}, .bfloat16);
                tk[li].hostSlice(u16).?[0] = 0;
                tv[li].hostSlice(u16).?[0] = 0;
            }
        }
        const pacc_t = try arena.allocTensor(&.{ TOTAL_Q, HQ, @intCast(N_SPLITS), D_HEAD }, .float32);
        const pml_t = try arena.allocTensor(&.{ TOTAL_Q, HQ, @intCast(N_SPLITS), 2 }, .float32);
        const out_t = try arena.allocTensor(&.{ 1, HQ, TOTAL_Q, D_HEAD }, .bfloat16);

        fillRandomBf16(q_t.hostSlice(u16).?, 0xE320_0001, 0.5);
        fillRandomBf16(nk_t.hostSlice(u16).?, 0xE320_0002, 0.5);
        fillRandomBf16(nv_t.hostSlice(u16).?, 0xE320_0003, 0.5);

        const blk_vals = [_]i32{
            // Lane 1 (3 queries x ktop=3, kv_hist=30, blk_size=8 -> blocks 0..3; block 3 is partial [24..30))
            0, 2, 3,
            1, 3, -1,
            0, 1, 2,
            // Lane 2 (1 query x ktop=2, kv_hist=25, blk_size=8 -> block 3 is partial [24..25))
            1, 3,
        };
        @memcpy(blk_t.hostSlice(i32).?, &blk_vals);

        // Branching tree for Lane 1 (3 nodes):
        //   node 0 (root): sees {0}       -> 0b0001 << 0
        //   node 1 (child of 0): {0, 1}   -> 0b0011 << 4
        //   node 2 (child of 0): {0, 2}   -> 0b0101 << 8
        const tree_anc: i32 = 0x531;
        const lane_metas = [N_LANES]attn.bf16.QsaTreeDecodeLaneMeta{
            .{ .q_row_off = 0, .n_q = 2, .kv_hist_len = 19, .n_new_kv = 2, .blk_row_off = 0, .ktop = 0, .blk_size = 0, .anc_mask_packed = 0 },
            .{ .q_row_off = 2, .n_q = 3, .kv_hist_len = 30, .n_new_kv = 3, .blk_row_off = 0, .ktop = 3, .blk_size = 8, .anc_mask_packed = tree_anc },
            .{ .q_row_off = 5, .n_q = 1, .kv_hist_len = 25, .n_new_kv = 0, .blk_row_off = 9, .ktop = 2, .blk_size = 8, .anc_mask_packed = 0 },
        };
        const hdr: attn.bf16.QsaTreeDecodeMetaHeader = .{
            .b_cnt = N_LANES,
            .n_splits = @intCast(N_SPLITS),
            .hq_cnt = HQ,
            .hkv_cnt = HKV,
            .d_head = D_HEAD,
            .total_q = TOTAL_Q,
            .scale_bits = @bitCast(SCALE),
            .pad = 0,
        };
        const metah = meta_t.hostSlice(i32).?;
        @memcpy(std.mem.sliceAsBytes(metah[0..8]), std.mem.asBytes(&hdr));
        for (lane_metas, 0..) |lm, li| {
            @memcpy(std.mem.sliceAsBytes(metah[8 + li * 8 ..][0..8]), std.mem.asBytes(&lm));
        }

        {
            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            _ = try attn.bf16.encodeQsaTreeDecodeBatch(ctx.dev, &ctx.pipelines, &enc, .{
                .q = q_t,
                .nk = nk_t,
                .nv = nv_t,
                .blk = blk_t,
                .meta = meta_t,
                .tk = tk,
                .tv = tv,
                .pacc = pacc_t,
                .pml = pml_t,
            }, .{
                .n_lanes = N_LANES,
                .n_splits = N_SPLITS,
                .hq = HQ,
                .total_q = TOTAL_Q,
                .d_head = D_HEAD,
            });
            enc.end();
            _ = try cb.commitAndWait();
        }
        {
            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            _ = try attn.bf16.encodeQsaGatherDecodeMerge(ctx.dev, &ctx.pipelines, &enc, .{
                .pacc = pacc_t,
                .pml = pml_t,
                .out = out_t,
            }, .{ .n_splits = N_SPLITS });
            enc.end();
            _ = try cb.commitAndWait();
        }

        const qh = q_t.hostSlice(u16).?;
        const nkh = nk_t.hostSlice(u16).?;
        const nvh = nv_t.hostSlice(u16).?;
        const oh = out_t.hostSlice(u16).?;
        const gqa = HQ / HKV;
        var max_tree_err: f64 = 0.0;

        for (lane_metas, 0..) |lm, li| {
            const tkh = tk[li].hostSlice(u16).?;
            const tvh = tv[li].hostSlice(u16).?;
            const q_off: usize = @intCast(lm.q_row_off);
            const n_q: usize = @intCast(lm.n_q);
            const kv_hist: usize = @intCast(lm.kv_hist_len);
            const n_new: usize = @intCast(lm.n_new_kv);
            const blk_off: usize = @intCast(lm.blk_row_off);
            const ktop: usize = @intCast(lm.ktop);
            const blk_size: usize = @intCast(lm.blk_size);
            const anc_bits: u32 = @bitCast(lm.anc_mask_packed);

            for (0..n_q) |lq| {
                const global_q = q_off + lq;
                for (0..HQ) |hq| {
                    const hk = hq / gqa;
                    const q_base = (hq * TOTAL_Q + global_q) * D_HEAD;

                    // Collect exact visible (is_new, idx) key list
                    const KeyRef = struct { is_new: bool, pos: usize };
                    var keys: [64]KeyRef = undefined;
                    var nk_vis: usize = 0;
                    if (ktop == 0) {
                        for (0..kv_hist) |kp| {
                            keys[nk_vis] = .{ .is_new = false, .pos = kp };
                            nk_vis += 1;
                        }
                    } else {
                        for (0..ktop) |bi| {
                            const bid = blk_vals[blk_off + lq * ktop + bi];
                            if (bid < 0) continue;
                            const kb: usize = @as(usize, @intCast(bid)) * blk_size;
                            const ke: usize = @min(kb + blk_size, kv_hist);
                            for (kb..ke) |kp| {
                                keys[nk_vis] = .{ .is_new = false, .pos = kp };
                                nk_vis += 1;
                            }
                        }
                    }
                    for (0..n_new) |j| {
                        const visible = if (anc_bits == 0)
                            (j <= lq)
                        else
                            (((anc_bits >> @intCast(lq * 4 + j)) & 1) != 0);
                        if (!visible) continue;
                        keys[nk_vis] = .{ .is_new = true, .pos = q_off + j };
                        nk_vis += 1;
                    }

                    var scores: [64]f64 = undefined;
                    var mx: f64 = -std.math.inf(f64);
                    for (keys[0..nk_vis], 0..) |kr, ki| {
                        const k_slice = if (kr.is_new) nkh else tkh;
                        const k_stride = if (kr.is_new) TOTAL_Q else kv_hist;
                        const k_base = (hk * k_stride + kr.pos) * D_HEAD;
                        var dot: f64 = 0.0;
                        for (0..D_HEAD) |d| {
                            dot += @as(f64, qs.bf16ToF32(qh[q_base + d])) * @as(f64, qs.bf16ToF32(k_slice[k_base + d]));
                        }
                        scores[ki] = dot * @as(f64, SCALE);
                        mx = @max(mx, scores[ki]);
                    }
                    var z: f64 = 0.0;
                    var ref_o: [D_HEAD]f64 = @splat(0.0);
                    for (keys[0..nk_vis], 0..) |kr, ki| {
                        const p = @exp(scores[ki] - mx);
                        z += p;
                        const v_slice = if (kr.is_new) nvh else tvh;
                        const v_stride = if (kr.is_new) TOTAL_Q else kv_hist;
                        const v_base = (hk * v_stride + kr.pos) * D_HEAD;
                        for (0..D_HEAD) |d| ref_o[d] += p * @as(f64, qs.bf16ToF32(v_slice[v_base + d]));
                    }
                    for (0..D_HEAD) |d| {
                        const r = ref_o[d] / z;
                        const err = @abs(@as(f64, qs.bf16ToF32(oh[q_base + d])) - r);
                        if (err > max_tree_err) max_tree_err = err;
                        try std.testing.expect(err <= @max(0.02, 0.02 * @abs(r)));
                    }
                }
            }
        }
        std.debug.print(
            "[turbonax gpu-parity-extra attn] QsaTreeDecodeBatch (3 lanes: dense+sparse+tree) max_err={e:.3} PASS\n",
            .{max_tree_err},
        );
    }
}

// ============================================================================
// 4. Qwen4 & DS4.1 Remaining Model Kernels
// ============================================================================

test "gpu-parity-extra qwen4 & ds41: remaining model kernels (gdn_norm_gate, attn_gate_rot_quant, mla_kv_absorb, mla_index_quant)" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    if (!requireNaxDevice(&ctx)) return error.SkipZigTest;
    var arena = try ctx.createArena(16 * 1024 * 1024);
    defer arena.deinit();

    // 1. Qwen4 BF16 GDN per-head RMSNorm + sigmoid gate (`qwen4_bf16_gdn_norm_gate`)
    {
        try arena.reset();
        const M: usize = 5;
        const HV: usize = 6;
        const HEAD_DIM: usize = 135; // non-multiple of 32 lanes
        const EPS: f32 = 1e-5;

        const y_in = try arena.allocTensor(&.{ M, HV, HEAD_DIM }, .bfloat16);
        const z_in = try arena.allocTensor(&.{ M, HV, HEAD_DIM }, .bfloat16);
        const norm_w = try arena.allocTensor(&.{HEAD_DIM}, .bfloat16);
        const y_out = try arena.allocTensor(&.{ M, HV, HEAD_DIM }, .bfloat16);

        const yh = y_in.hostSlice(u16).?;
        const zh = z_in.hostSlice(u16).?;
        const nwh = norm_w.hostSlice(u16).?;
        fillRandomBf16(yh, 0xE401_0001, 0.7);
        fillRandomBf16(zh, 0xE401_0002, 1.5);
        fillRandomBf16(nwh, 0xE401_0003, 1.2);
        // Zero last (m, h) slice to verify eps stability.
        const zero_off = ((M - 1) * HV + (HV - 1)) * HEAD_DIM;
        @memset(yh[zero_off .. zero_off + HEAD_DIM], 0);

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        _ = try qwen4.bf16.encodeBf16GdnNormGate(ctx.dev, &ctx.pipelines, &enc, .{
            .y_in = y_in,
            .z_in = z_in,
            .norm_w = norm_w,
            .y_out = y_out,
            .eps = EPS,
        });
        enc.end();
        _ = try cb.commitAndWait();

        const yoh = y_out.hostSlice(u16).?;
        var max_err: f64 = 0.0;
        for (0..M) |m| {
            for (0..HV) |h| {
                const off = (m * HV + h) * HEAD_DIM;
                var sum_sq: f64 = 0.0;
                for (0..HEAD_DIM) |d| {
                    const yv = @as(f64, qs.bf16ToF32(yh[off + d]));
                    sum_sq += yv * yv;
                }
                const inv_rms = 1.0 / @sqrt(sum_sq / @as(f64, @floatFromInt(HEAD_DIM)) + @as(f64, EPS));
                for (0..HEAD_DIM) |d| {
                    const yv = @as(f64, qs.bf16ToF32(yh[off + d]));
                    const zv = @as(f64, qs.bf16ToF32(zh[off + d]));
                    const nw = @as(f64, qs.bf16ToF32(nwh[d]));
                    const sig = 1.0 / (1.0 + @exp(-zv));
                    const want = (yv * inv_rms * nw) * sig;
                    const got = @as(f64, qs.bf16ToF32(yoh[off + d]));
                    const err = @abs(got - want);
                    if (err > max_err) max_err = err;
                    try std.testing.expect(err <= @max(0.02, 0.02 * @abs(want)));
                }
            }
        }
        // Zero slice must produce exact zeros (+/-0.0 depending on norm_w sign).
        for (0..HEAD_DIM) |d| try std.testing.expectEqual(@as(f32, 0.0), qs.bf16ToF32(yoh[zero_off + d]));
        std.debug.print("[turbonax gpu-parity-extra qwen4] Bf16GdnNormGate (5x6x135) max_err={e:.3} PASS\n", .{max_err});
    }

    // 2. Qwen4 INT8 fused SDPA Gate*Mul + SplitMix64 + FWHT-256 + B256F Quant (`qwen4_int8_attn_gate_rot_quant`)
    {
        try arena.reset();
        const H: usize = 3;
        const M: usize = 5; // non-multiple of 4 simdgroups
        const HD: usize = 256;
        const FLOOR_S: f32 = 1e-5;

        const attn_out = try arena.allocTensor(&.{ H, M, HD }, .bfloat16);
        const gate_in = try arena.allocTensor(&.{ M, H * HD }, .bfloat16);
        const q_out = try arena.allocTensor(&.{ M, H * HD }, .int8);
        const s_out = try arena.allocTensor(&.{ H, M }, .float32);

        const ah = attn_out.hostSlice(u16).?;
        const gh = gate_in.hostSlice(u16).?;
        fillRandomBf16(ah, 0xE402_0001, 0.9);
        fillRandomBf16(gh, 0xE402_0002, 1.5);
        // Zero (h=2, m=4) to verify floor_s clamp.
        const zero_a_off = (2 * M + 4) * HD;
        @memset(ah[zero_a_off .. zero_a_off + HD], 0);

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        _ = try qwen4.int8.encodeAttnGateRotQuant(ctx.dev, &ctx.pipelines, &enc, .{
            .attn_out = attn_out,
            .gate_in = gate_in,
            .q_out = q_out,
            .s_out = s_out,
            .floor_s = FLOOR_S,
        });
        enc.end();
        _ = try cb.commitAndWait();

        const qh = q_out.hostSlice(i8).?;
        const sh = s_out.hostSlice(f32).?;
        var max_deq_err: f64 = 0.0;
        for (0..H) |h| {
            for (0..M) |m| {
                var rot: [256]f64 = undefined;
                var gated_norm_sq: f64 = 0.0;
                for (0..HD) |k_local| {
                    const k_global = h * HD + k_local;
                    const av = @as(f64, qs.bf16ToF32(ah[(h * M + m) * HD + k_local]));
                    const gv = @as(f64, qs.bf16ToF32(gh[m * (H * HD) + k_global]));
                    const sig = 1.0 / (1.0 + @exp(-gv));
                    const prod = av * sig;
                    gated_norm_sq += prod * prod;
                    rot[k_local] = prod * splitmix64SignF64(@intCast(k_global));
                }
                fwht256F64(&rot);
                var rot_norm_sq: f64 = 0.0;
                var amax: f64 = 0.0;
                for (&rot) |rv| {
                    rot_norm_sq += rv * rv;
                    amax = @max(amax, @abs(rv));
                }
                // Verify orthonormality ||H256(a * sigmoid(g))||_2 == ||a * sigmoid(g)||_2
                try std.testing.expect(@abs(@sqrt(rot_norm_sq) - @sqrt(gated_norm_sq)) <= 1e-11 * @max(1.0, @sqrt(gated_norm_sq)));

                const scale_ref = @max(amax / 127.0, @as(f64, FLOOR_S));
                const scale_got = @as(f64, sh[h * M + m]);
                try std.testing.expect(@abs(scale_got - scale_ref) <= @max(1e-6, 1e-4 * scale_ref));

                for (0..HD) |k_local| {
                    const k_global = h * HD + k_local;
                    const q_got = qh[m * (H * HD) + k_global];
                    const scaled = rot[k_local] / scale_ref;
                    const q_ref = quantI8RneF64(scaled);
                    if (@abs(@abs(scaled - @floor(scaled)) - 0.5) > 1e-2) {
                        try std.testing.expectEqual(q_ref, q_got);
                    } else {
                        try std.testing.expect(@abs(@as(i32, q_got) - @as(i32, q_ref)) <= 1);
                    }
                    const deq = @as(f64, @floatFromInt(q_got)) * scale_got;
                    const err = @abs(deq - rot[k_local]);
                    if (err > max_deq_err) max_deq_err = err;
                    try std.testing.expect(err <= 0.6 * scale_ref + 1e-4);
                }
            }
        }
        try std.testing.expect(@abs(@as(f64, sh[2 * M + 4]) - @as(f64, FLOOR_S)) <= 1e-9);
        std.debug.print("[turbonax gpu-parity-extra qwen4] AttnGateRotQuant (H=3, M=5) deq_err={e:.3} PASS\n", .{max_deq_err});
    }

    // 3. DS4.1 BF16 MLA KV-absorb contraction (`ds41_bf16_mla_kv_absorb`)
    {
        try arena.reset();
        const L: usize = 5;
        const H: usize = 3;
        const D_NOPE: usize = 73; // non-multiple of 32 lanes
        const D_LAT: usize = 131; // non-multiple of 4 simdgroups

        const q_nope = try arena.allocTensor(&.{ L, H, D_NOPE }, .bfloat16);
        const w_uk = try arena.allocTensor(&.{ H, D_NOPE, D_LAT }, .bfloat16);
        const q_absorb = try arena.allocTensor(&.{ L, H, D_LAT }, .bfloat16);

        const qh = q_nope.hostSlice(u16).?;
        const wh = w_uk.hostSlice(u16).?;
        fillRandomBf16(qh, 0xE403_0001, 0.5);
        fillRandomBf16(wh, 0xE403_0002, 0.5);

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        _ = try ds41.bf16.encodeBf16MlaKvAbsorb(ctx.dev, &ctx.pipelines, &enc, .{
            .q_nope = q_nope,
            .w_uk = w_uk,
            .q_absorb = q_absorb,
        });
        enc.end();
        _ = try cb.commitAndWait();

        const oh = q_absorb.hostSlice(u16).?;
        var max_err: f64 = 0.0;
        for (0..L) |l| {
            for (0..H) |h| {
                const q_row = (l * H + h) * D_NOPE;
                const w_head = h * D_NOPE * D_LAT;
                for (0..D_LAT) |c| {
                    var acc: f64 = 0.0;
                    for (0..D_NOPE) |d| {
                        acc += @as(f64, qs.bf16ToF32(qh[q_row + d])) * @as(f64, qs.bf16ToF32(wh[w_head + d * D_LAT + c]));
                    }
                    const got = @as(f64, qs.bf16ToF32(oh[(l * H + h) * D_LAT + c]));
                    const err = @abs(got - acc);
                    if (err > max_err) max_err = err;
                    try std.testing.expect(err <= @max(0.05, 0.025 * @abs(acc)));
                }
            }
        }
        std.debug.print("[turbonax gpu-parity-extra ds41] Bf16MlaKvAbsorb (5x3x73->131) max_err={e:.3} PASS\n", .{max_err});
    }

    // 4. DS4.1 INT8 MLA/DSA per-row index quantizer (`ds41_int8_mla_index_quant`)
    {
        try arena.reset();
        const N_ROWS: usize = 11; // non-multiple of 4 simdgroups
        const D_DIM: usize = 96; // multiple of 32, non-power-of-two (3 iterations/lane)
        const FLOOR_S: f32 = 1e-5;

        const x_in = try arena.allocTensor(&.{ N_ROWS, D_DIM }, .bfloat16);
        const q_out = try arena.allocTensor(&.{ N_ROWS, D_DIM }, .int8);
        const s_out = try arena.allocTensor(&.{N_ROWS}, .float32);

        const xh = x_in.hostSlice(u16).?;
        fillRandomBf16(xh, 0xE404_0001, 1.2);
        // Zero final row to verify floor_s clamp.
        @memset(xh[(N_ROWS - 1) * D_DIM .. N_ROWS * D_DIM], 0);

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        _ = try ds41.int8.encodeInt8MlaIndexQuant(ctx.dev, &ctx.pipelines, &enc, .{
            .x_in = x_in,
            .q_out = q_out,
            .s_out = s_out,
            .floor_s = FLOOR_S,
        });
        enc.end();
        _ = try cb.commitAndWait();

        const qh = q_out.hostSlice(i8).?;
        const sh = s_out.hostSlice(f32).?;
        var max_deq_err: f64 = 0.0;
        for (0..N_ROWS) |row| {
            var amax: f64 = 0.0;
            for (0..D_DIM) |d| {
                amax = @max(amax, @abs(@as(f64, qs.bf16ToF32(xh[row * D_DIM + d]))));
            }
            const scale_ref = @max(amax / 127.0, @as(f64, FLOOR_S));
            const scale_got = @as(f64, sh[row]);
            try std.testing.expect(@abs(scale_got - scale_ref) <= @max(1e-7, 1e-5 * scale_ref));

            for (0..D_DIM) |d| {
                const xv = @as(f64, qs.bf16ToF32(xh[row * D_DIM + d]));
                const scaled = xv / scale_ref;
                const q_ref = quantI8RneF64(scaled);
                const q_got = qh[row * D_DIM + d];
                if (@abs(@abs(scaled - @floor(scaled)) - 0.5) > 1e-3) {
                    try std.testing.expectEqual(q_ref, q_got);
                } else {
                    try std.testing.expect(@abs(@as(i32, q_got) - @as(i32, q_ref)) <= 1);
                }
                const deq = @as(f64, @floatFromInt(q_got)) * scale_got;
                const err = @abs(deq - xv);
                if (err > max_deq_err) max_deq_err = err;
                try std.testing.expect(err <= 0.6 * scale_ref + 1e-5);
            }
        }
        try std.testing.expect(@abs(@as(f64, sh[N_ROWS - 1]) - @as(f64, FLOOR_S)) <= 1e-9);
        std.debug.print("[turbonax gpu-parity-extra ds41] Int8MlaIndexQuant (11x96) deq_err={e:.3} PASS\n", .{max_deq_err});
    }
}
