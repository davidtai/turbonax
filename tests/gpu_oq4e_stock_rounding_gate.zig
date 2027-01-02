// SPDX-License-Identifier: Apache-2.0
//! Stock MLX 0.33.0 / oMLX `5c302a1f` 0-ULP bit-exact parity gate for `qwen4#146`
//! stock-rounding changes (`feat/stock-rounding`) across rows
//! `{1, 2, 8, 16, 17, 64, 65, 512}`:
//!   1. Fixture inputs checksum (SplitMix64 mirror proof).
//!   2. Exhaustive 65,536-entry GPU BF16 sigmoid tables (`buildSigtabOnceHostBf16` vs
//!      GPU `sigtab_f32_once`, `buildSigtabHostBf16` vs GPU `sigtab_bf16_steps`).
//!   3. PLE gate + 3 norms (`hc.encodePleGateNormStock`, `.norm_add = 1.0`, rows 1..512).
//!   4. Full-attention Q/K norm + MRoPE + gate sigmoid (`qsa.oq4e_attn_decode.encodeOq4ePrepQk`,
//!      `pos` starts `65`, odd `18431`, and near `2^20` crossing `1048576`, rows 1..512).
//!   5. Index Q (`QsaPrepIdxQCore`, offsets `0` and `2048`): CPU stock-`inv` rounding
//!      rule 0-ULP + GPU stock-`inv`-fed production MSL 0-ULP + unmodified production
//!      GPU own-`inv` diff counts per row count and 0-ULP row-invariance. Without rotation the
//!      unmodified kernel has stock's bits in all rows.
//!   6. Index K pool (`QsaPoolKPrepWithTailCore`, norm-only and rotated at `pos_base` `0`
//!      and `2048`, tail-concat and 512-block pool): CPU stock-`inv` rounding rule 0-ULP +
//!      GPU stock-`inv`-fed production MSL 0-ULP + own-`inv` diff counts and row-invariance.
//!   7. Index K score-decode extra (`QsaScoreDecodeCore` extra blocks, `rope_dims` `0` and
//!      `64` at `abs_blk0` `0` and `2048`): GPU stock-`inv`-fed 0-ULP vs `QsaScoreDecode`
//!      reference + own-`inv` score diff counts.
//!   8. HC prefill norm (`HcAffineQ8G64PrefillNormCore`, `no_write` & `write`, `.norm_add = 1.0`):
//!      CPU stock-`inv` rounding rule 0-ULP + GPU stock-`inv`-fed production MSL 0-ULP +
//!      unmodified production GPU own-`inv` diff counts per row count and 0-ULP row-invariance.
//!      HC decode norm (`HcL1UnifiedCore`, rows 1..16) 0-ULP vs stock's fused norm.
//!   9. GDN output gate (`GdnNormGateUnifiedCore` BF16, contiguous & strided `z`, rows 1..512).

const std = @import("std");
const qs = @import("quicksilver");
const fusion_gen = @import("turbonax_fusion_generated");
const hc = @import("turbonax_hc");
const qsa = @import("turbonax_qsa");
const gdn = @import("turbonax_gdn");
const nax_bf16 = @import("turbonax_nax_bf16");
const fx = @import("oq4e_stock_rounding_fixture.zig");
const harness = @import("gpu_gate_harness.zig");

fn firstRows(t: qs.Tensor, count: usize) qs.Tensor {
    var v = t;
    v.shape[0] = @intCast(count);
    return v;
}

fn firstAxis1(t: qs.Tensor, count: usize) qs.Tensor {
    var v = t;
    v.shape[1] = @intCast(count);
    v.strides[0] = @as(i64, @intCast(count)) * v.strides[1];
    return v;
}

fn replaceOnceAlloc(alloc: std.mem.Allocator, src: []const u8, needle: []const u8, replacement: []const u8) ![]u8 {
    const count = std.mem.count(u8, src, needle);
    if (count != 1) return error.NeedleNotUnique;
    const out = try alloc.alloc(u8, src.len - needle.len + replacement.len);
    _ = std.mem.replace(u8, src, needle, replacement, out);
    return out;
}

fn replaceAllAlloc(alloc: std.mem.Allocator, src: []const u8, needle: []const u8, replacement: []const u8) ![]u8 {
    const count = std.mem.count(u8, src, needle);
    if (count == 0) return error.NeedleMissing;
    const out = try alloc.alloc(u8, src.len - count * needle.len + count * replacement.len);
    _ = std.mem.replace(u8, src, needle, replacement, out);
    return out;
}

/// Stock rounding rule on CPU: `bf16((x * inv) * (add + w))` (matches `QsStockRounding::norm`).
fn cpuStockNorm(x_bf16: u16, inv: f32, w_bf16: u16, add: f32) u16 {
    return fx.bf16((fx.toF32(x_bf16) * inv) * (add + fx.toF32(w_bf16)));
}

/// Instrument a generated KGDAG Metal shader to accept an additional read-only `float*` buffer
/// `qs__op_stock_inv` at `inv_slot` and substitute ONLY the single `inv_needle` expression.
fn injectStockInvMsl(
    alloc: std.mem.Allocator,
    orig_msl: []const u8,
    orig_fn: [:0]const u8,
    new_fn: [:0]const u8,
    rid: []const u8,
    params_slot: u32,
    inv_slot: u32,
    last_buf_name: []const u8,
    inv_needle: []const u8,
    inv_repl: []const u8,
) ![]u8 {
    const m1 = try replaceAllAlloc(alloc, orig_msl, orig_fn, new_fn);
    defer alloc.free(m1);

    const bind_needle = try std.fmt.allocPrint(alloc, " qs__op_{s};\n}};\n\nstruct Coord {{", .{last_buf_name});
    defer alloc.free(bind_needle);
    const bind_repl = try std.fmt.allocPrint(alloc, " qs__op_{s};\n    QS_GLOBAL_CONST_PTR(float) qs__op_stock_inv;\n}};\n\nstruct Coord {{", .{last_buf_name});
    defer alloc.free(bind_repl);
    const m2 = try replaceOnceAlloc(alloc, m1, bind_needle, bind_repl);
    defer alloc.free(m2);

    const param_needle = try std.fmt.allocPrint(
        alloc,
        "    QS_PARAM(::qs_gen__{s}__metal::Params, qs__params, {d})",
        .{ rid, params_slot },
    );
    defer alloc.free(param_needle);
    const param_repl = try std.fmt.allocPrint(
        alloc,
        "    QS_BUF_IN(float, qs__op_stock_inv, {d}), \\\n    QS_PARAM(::qs_gen__{s}__metal::Params, qs__params, {d})",
        .{ inv_slot, rid, params_slot },
    );
    defer alloc.free(param_repl);
    const m3 = try replaceOnceAlloc(alloc, m2, param_needle, param_repl);
    defer alloc.free(m3);

    const init_needle = try std.fmt.allocPrint(alloc, "qs__op_{s} }};", .{last_buf_name});
    defer alloc.free(init_needle);
    const init_repl = try std.fmt.allocPrint(alloc, "qs__op_{s}, qs__op_stock_inv }};", .{last_buf_name});
    defer alloc.free(init_repl);
    const m4 = try replaceOnceAlloc(alloc, m3, init_needle, init_repl);
    defer alloc.free(m4);

    return replaceOnceAlloc(alloc, m4, inv_needle, inv_repl);
}

fn checkSha256(label: []const u8, m: usize, got: []const u16, want_sha: *const [32]u8) bool {
    const got_sha = fx.sha256U16(got);
    if (!std.mem.eql(u8, &got_sha, want_sha)) {
        const got_hex = std.fmt.bytesToHex(got_sha, .lower);
        const want_hex = std.fmt.bytesToHex(want_sha.*, .lower);
        std.debug.print(
            "[stock-rounding] FAIL {s} (M={d}): sha256 mismatch (got {s}, want {s})\n",
            .{ label, m, &got_hex, &want_hex },
        );
        return false;
    }
    return true;
}

fn expectSha256(label: []const u8, m: usize, got: []const u16, want_sha: *const [32]u8) !void {
    if (!checkSha256(label, m, got, want_sha)) return error.StockRoundingMismatch;
}

// ── 1. Fixture checksum ──────────────────────────────────────────────────────

/// The index keys and queries are rotated with other angles than stock's (quicksilver-ai/qwen4#146). Set this to true
/// with the kernels that use stock's rule: until then a rotation that matches fails too.
const ROTATION_MATCHES_STOCK = false;

fn expectRotation(differs: bool) !void {
    if (differs == ROTATION_MATCHES_STOCK) {
        std.debug.print("[stock-rounding] rotation differs from stock: {}\n", .{differs});
        return error.StockRoundingMismatch;
    }
}

test "gpu-oq4e-stock-rounding: fixture inputs checksum matches generator" {
    const alloc = std.testing.allocator;
    const Sum = struct {
        fn ofU16(values: []const u16) u64 {
            var s: u64 = 0;
            for (values, 1..) |v, i| s +%= @as(u64, v) *% i;
            return s;
        }
    };

    var got: u64 = 0;
    {
        const key = try alloc.alloc(u16, fx.ROWS * fx.K);
        defer alloc.free(key);
        fx.ple.key(key[0 .. fx.ROWS * fx.K]);
        got +%= Sum.ofU16(key);

        const val = try alloc.alloc(u16, fx.ROWS * fx.H);
        defer alloc.free(val);
        fx.ple.value(val[0 .. fx.ROWS * fx.H]);
        got +%= Sum.ofU16(val);

        const st = try alloc.alloc(u16, fx.ROWS * fx.K);
        defer alloc.free(st);
        fx.ple.streamIn(st[0 .. fx.ROWS * fx.K]);
        got +%= Sum.ofU16(st);

        const nw = try alloc.alloc(u16, fx.K);
        defer alloc.free(nw);
        fx.ple.normKeyDelta(nw[0..fx.K]);
        got +%= Sum.ofU16(nw);
        fx.ple.normQueryDelta(nw[0..fx.K]);
        got +%= Sum.ofU16(nw);
        fx.ple.normConvDelta(nw[0..fx.K]);
        got +%= Sum.ofU16(nw);
    }
    {
        const qp = try alloc.alloc(u16, fx.ROWS * fx.ATTN_HQ * 2 * fx.ATTN_HD);
        defer alloc.free(qp);
        fx.attn.qProj(qp[0 .. fx.ROWS * fx.ATTN_HQ * 2 * fx.ATTN_HD]);
        got +%= Sum.ofU16(qp);

        const kp = try alloc.alloc(u16, fx.ROWS * fx.ATTN_HKV * fx.ATTN_HD);
        defer alloc.free(kp);
        fx.attn.kProj(kp[0 .. fx.ROWS * fx.ATTN_HKV * fx.ATTN_HD]);
        got +%= Sum.ofU16(kp);

        fx.attn.vProj(kp[0 .. fx.ROWS * fx.ATTN_HKV * fx.ATTN_HD]);
        got +%= Sum.ofU16(kp);

        var dn: [fx.ATTN_HD]u16 = undefined;
        fx.attn.qNormDelta(&dn);
        got +%= Sum.ofU16(&dn);
        fx.attn.kNormDelta(&dn);
        got +%= Sum.ofU16(&dn);
    }
    {
        const qk = try alloc.alloc(u16, fx.ROWS * fx.IDX_C);
        defer alloc.free(qk);
        fx.indexer.qk(qk[0 .. fx.ROWS * fx.IDX_C]);
        got +%= Sum.ofU16(qk);

        var qn: [fx.IDX_HD]u16 = undefined;
        fx.indexer.idxQNormDelta(&qn);
        got +%= Sum.ofU16(&qn);

        var rt: [fx.IDX_TAIL_LEN * fx.IDX_HD]u16 = undefined;
        fx.indexer.rawTail(&rt);
        got +%= Sum.ofU16(&rt);

        const kr = try alloc.alloc(u16, fx.ROWS * fx.IDX_HD);
        defer alloc.free(kr);
        fx.indexer.kRaw(kr[0 .. fx.ROWS * fx.IDX_HD]);
        got +%= Sum.ofU16(kr);

        var kn: [fx.IDX_HD]u16 = undefined;
        fx.indexer.idxKNormDelta(&kn);
        got +%= Sum.ofU16(&kn);

        const kb = try alloc.alloc(u16, fx.IDX_BLK_COUNT * fx.IDX_RATIO * fx.IDX_HD);
        defer alloc.free(kb);
        fx.indexer.kBlksRaw(kb[0 .. fx.IDX_BLK_COUNT * fx.IDX_RATIO * fx.IDX_HD]);
        got +%= Sum.ofU16(kb);
    }
    {
        const hi = try alloc.alloc(u16, fx.ROWS * fx.K);
        defer alloc.free(hi);
        fx.hc.hIn(hi[0 .. fx.ROWS * fx.K]);
        got +%= Sum.ofU16(hi);

        const nw = try alloc.alloc(u16, fx.K);
        defer alloc.free(nw);
        fx.hc.normWDelta(nw[0..fx.K]);
        got +%= Sum.ofU16(nw);

        const po = try alloc.alloc(u16, fx.ROWS * fx.H);
        defer alloc.free(po);
        fx.hc.prevOut(po[0 .. fx.ROWS * fx.H]);
        got +%= Sum.ofU16(po);

        const pi = try alloc.alloc(u16, fx.ROWS * fx.HC);
        defer alloc.free(pi);
        fx.hc.prevInj(pi[0 .. fx.ROWS * fx.HC]);
        got +%= Sum.ofU16(pi);
    }
    {
        const y = try alloc.alloc(u16, fx.ROWS * fx.GDN_HV * fx.GDN_DV);
        defer alloc.free(y);
        fx.gdn.yIn(y[0 .. fx.ROWS * fx.GDN_HV * fx.GDN_DV]);
        got +%= Sum.ofU16(y);

        fx.gdn.zIn(y[0 .. fx.ROWS * fx.GDN_HV * fx.GDN_DV]);
        got +%= Sum.ofU16(y);

        var nw: [fx.GDN_DV]u16 = undefined;
        fx.gdn.normW(&nw);
        got +%= Sum.ofU16(&nw);
    }

    try std.testing.expectEqual(fx.inputs_sum, got);
}

// ── 2. Step E: 65,536-entry GPU BF16 Sigmoid Tables ─────────────────────────

test "gpu-oq4e-stock-rounding: 65,536-entry GPU sigmoid table (Step E)" {
    const alloc = std.testing.allocator;
    const steps_tab = try alloc.create([fx.SIGTAB_LEN]u16);
    defer alloc.destroy(steps_tab);
    const once_tab = try alloc.create([fx.SIGTAB_LEN]u16);
    defer alloc.destroy(once_tab);

    nax_bf16.sigtab_gates.buildSigtabHostBf16(steps_tab);
    nax_bf16.sigtab_gates.buildSigtabOnceHostBf16(once_tab);

    // 1. Existing MLX step-by-step table vs GPU-recorded `mx.sigmoid(x)` (all non-NaN entries).
    var steps_diffs: usize = 0;
    var steps_printed: usize = 0;
    for (0..fx.SIGTAB_LEN) |raw| {
        const bits: u16 = @intCast(raw);
        if ((bits & 0x7FFF) > 0x7F80) continue;
        if (steps_tab[raw] != fx.sigtab.bf16_steps[raw]) {
            steps_diffs += 1;
            if (steps_printed < 10) {
                std.debug.print(
                    "[stock-rounding] sigtab_steps diff at 0x{x:0>4}: host=0x{x:0>4} gpu_steps=0x{x:0>4}\n",
                    .{ bits, steps_tab[raw], fx.sigtab.bf16_steps[raw] },
                );
                steps_printed += 1;
            }
        }
    }
    std.debug.print("[stock-rounding] sigtab_steps vs GPU mx.sigmoid(bf16): {d}/65536 non-NaN diffs\n", .{steps_diffs});

    // 2. New `buildSigtabOnceHostBf16` vs GPU-recorded stock HC `bfloat(1/(1+metal::exp(-x)))`.
    var once_diffs: usize = 0;
    var printed: usize = 0;
    for (0..fx.SIGTAB_LEN) |raw| {
        const bits: u16 = @intCast(raw);
        if ((bits & 0x7FFF) > 0x7F80) continue;
        if (once_tab[raw] != fx.sigtab.f32_once[raw]) {
            once_diffs += 1;
            if (printed < 10) {
                std.debug.print(
                    "[stock-rounding] sigtab_once diff at 0x{x:0>4}: host=0x{x:0>4} gpu_hc=0x{x:0>4} gpu_f32mlx=0x{x:0>4}\n",
                    .{ bits, once_tab[raw], fx.sigtab.f32_once[raw], fx.sigtab.f32_mlx[raw] },
                );
                printed += 1;
            }
        }
    }
    std.debug.print("[stock-rounding] sigtab_once vs GPU hc_fused: {d}/65536 non-NaN diffs\n", .{once_diffs});
    try std.testing.expectEqual(@as(usize, 0), steps_diffs);
    try std.testing.expectEqual(@as(usize, 0), once_diffs);
}

// ── 3. Step B: PLE gate + 3 norms (`PleGateNormStockCore`) ──────────────────

test "gpu-oq4e-stock-rounding: PLE gate and 3 norms (Step B, rows 1..512)" {
    const alloc = std.testing.allocator;
    var ctx = try qs.Context.init(alloc);
    defer ctx.deinit();
    if (ctx.dev.vt.kind != .metal) return error.SkipZigTest;

    var arena = try ctx.createArena(64 * 1024 * 1024);
    defer arena.deinit();

    const key = try arena.allocTensor(&.{ fx.ROWS, fx.K }, .bfloat16);
    const val = try arena.allocTensor(&.{ fx.ROWS, fx.H }, .bfloat16);
    const stream_in = try arena.allocTensor(&.{ fx.ROWS, fx.K }, .bfloat16);
    const nk = try arena.allocTensor(&.{fx.K}, .bfloat16);
    const nq = try arena.allocTensor(&.{fx.K}, .bfloat16);
    const nc = try arena.allocTensor(&.{fx.K}, .bfloat16);
    const gv = try arena.allocTensor(&.{ fx.ROWS, fx.K }, .bfloat16);
    const gvn = try arena.allocTensor(&.{ fx.ROWS, fx.K }, .bfloat16);

    fx.ple.key(key.hostSlice(u16).?[0 .. fx.ROWS * fx.K]);
    fx.ple.value(val.hostSlice(u16).?[0 .. fx.ROWS * fx.H]);
    fx.ple.streamIn(stream_in.hostSlice(u16).?[0 .. fx.ROWS * fx.K]);
    fx.ple.normKeyDelta(nk.hostSlice(u16).?[0..fx.K]);
    fx.ple.normQueryDelta(nq.hostSlice(u16).?[0..fx.K]);
    fx.ple.normConvDelta(nc.hostSlice(u16).?[0..fx.K]);

    var gv_m1: [fx.K]u16 = undefined;
    var gvn_m1: [fx.K]u16 = undefined;

    for (fx.ROW_COUNTS, 0..) |m, idx| {
        @memset(gv.hostSlice(u16).?[0 .. m * fx.K], 0);
        @memset(gvn.hostSlice(u16).?[0 .. m * fx.K], 0);
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        _ = try hc.encodePleGateNormStock(ctx.dev, &ctx.pipelines, &enc, .{
            .key = firstRows(key, m),
            .value = firstRows(val, m),
            .stream_in = firstRows(stream_in, m),
            .norm_key = nk,
            .norm_query = nq,
            .norm_conv = nc,
            .norm_add = 1.0,
            .gv = firstRows(gv, m),
            .gvn = firstRows(gvn, m),
            .eps = fx.EPS,
        });
        enc.end();
        _ = try cb.commitAndWait();

        const gv_sl = gv.hostSlice(u16).?[0 .. m * fx.K];
        const gvn_sl = gvn.hostSlice(u16).?[0 .. m * fx.K];
        if (m == 1) {
            @memcpy(&gv_m1, gv_sl);
            @memcpy(&gvn_m1, gvn_sl);
        } else {
            try std.testing.expectEqualSlices(u16, &gv_m1, gv_sl[0..fx.K]);
            try std.testing.expectEqualSlices(u16, &gvn_m1, gvn_sl[0..fx.K]);
        }

        if (m == fx.ROWS) {
            for (fx.SAMPLE_ROWS, 0..) |r, si| {
                const dg = fx.differing(gv_sl[r * fx.K .. (r + 1) * fx.K], fx.ple.gvSample(si));
                const dn = fx.differing(gvn_sl[r * fx.K .. (r + 1) * fx.K], fx.ple.gvnSample(si));
                if (dg > 0 or dn > 0) {
                    std.debug.print("[stock-rounding] PLE sample row={d}: gv_diffs={d} gvn_diffs={d}\n", .{ r, dg, dn });
                }
            }
        }
        try expectSha256("ple.stock.gv", m, gv_sl, fx.ple.gvSha256(idx));
        try expectSha256("ple.stock.gvn", m, gvn_sl, fx.ple.gvnSha256(idx));
    }
    std.debug.print("[stock-rounding] PASS PLE PleGateNormStockCore 0-ULP across M=1..512\n", .{});
}

// ── 4. Step C: Q and K norm + RoPE (pos 65, 18431, near 2^20) ────────────────

test "gpu-oq4e-stock-rounding: Q and K norm + RoPE (Step C, rows 1..512, pos 65 / 18431 / 2^20)" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    if (ctx.dev.vt.kind != .metal) return error.SkipZigTest;

    var arena = try ctx.createArena(64 * 1024 * 1024);
    defer arena.deinit();

    const q_proj = try arena.allocTensor(&.{ fx.ROWS, fx.ATTN_HQ * 2 * fx.ATTN_HD }, .bfloat16);
    const k_proj = try arena.allocTensor(&.{ fx.ROWS, fx.ATTN_HKV * fx.ATTN_HD }, .bfloat16);
    const v_proj = try arena.allocTensor(&.{ fx.ROWS, fx.ATTN_HKV * fx.ATTN_HD }, .bfloat16);
    const q_scale = try arena.allocTensor(&.{fx.ATTN_HD}, .float32);
    const k_scale = try arena.allocTensor(&.{fx.ATTN_HD}, .float32);
    const inv_freq = try arena.allocTensor(&.{fx.ATTN_ROT / 2}, .float32);
    const gate_sig = try arena.allocTensor(&.{ fx.ROWS, fx.ATTN_HQ * fx.ATTN_HD }, .bfloat16);

    fx.attn.qProj(q_proj.hostSlice(u16).?[0 .. fx.ROWS * fx.ATTN_HQ * 2 * fx.ATTN_HD]);
    fx.attn.kProj(k_proj.hostSlice(u16).?[0 .. fx.ROWS * fx.ATTN_HKV * fx.ATTN_HD]);
    fx.attn.vProj(v_proj.hostSlice(u16).?[0 .. fx.ROWS * fx.ATTN_HKV * fx.ATTN_HD]);
    fx.attn.qScaleF32(q_scale.hostSlice(f32).?[0..fx.ATTN_HD]);
    fx.attn.kScaleF32(k_scale.hostSlice(f32).?[0..fx.ATTN_HD]);
    fx.attn.invFreq(inv_freq.hostSlice(f32).?[0 .. fx.ATTN_ROT / 2]);

    for (fx.POS_STARTS, 0..) |pos0, pos_idx| {
        var q_row0_m1: [fx.ATTN_HQ * fx.ATTN_HD]u16 = undefined;
        var k_row0_m1: [fx.ATTN_HKV * fx.ATTN_HD]u16 = undefined;

        for (fx.ROW_COUNTS, 0..) |m, row_idx| {
            const m_i: i32 = @intCast(m);
            const queries = try arena.allocTensor(&.{ 1, fx.ATTN_HQ, m_i, fx.ATTN_HD }, .bfloat16);
            const kv_k = try arena.allocTensor(&.{ 1, fx.ATTN_HKV, m_i, fx.ATTN_HD }, .bfloat16);
            const kv_v = try arena.allocTensor(&.{ 1, fx.ATTN_HKV, m_i, fx.ATTN_HD }, .bfloat16);
            @memset(queries.hostSlice(u16).?, 0);
            @memset(kv_k.hostSlice(u16).?, 0);
            @memset(kv_v.hostSlice(u16).?, 0);
            @memset(gate_sig.hostSlice(u16).?[0 .. m * fx.ATTN_HQ * fx.ATTN_HD], 0);

            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            _ = try qsa.oq4e_attn_decode.encodeOq4ePrepQk(ctx.dev, &ctx.pipelines, &enc, .{
                .q_proj = firstRows(q_proj, m),
                .k_proj = firstRows(k_proj, m),
                .v_proj = firstRows(v_proj, m),
                .q_scale = q_scale,
                .k_scale = k_scale,
                .inv_freq = inv_freq,
                .queries = queries,
                .kv_k_cache = kv_k,
                .kv_v_cache = kv_v,
                .gate_sig = firstRows(gate_sig, m),
                .kv_pos = pos0,
                .kv_write_pos = 0,
                .eps = fx.EPS,
            });
            enc.end();
            _ = try cb.commitAndWait();

            const q_sl = queries.hostSlice(u16).?[0 .. fx.ATTN_HQ * m * fx.ATTN_HD];
            const k_sl = kv_k.hostSlice(u16).?[0 .. fx.ATTN_HKV * m * fx.ATTN_HD];
            if (m == 1) {
                @memcpy(&q_row0_m1, q_sl);
                @memcpy(&k_row0_m1, k_sl);
            } else {
                for (0..fx.ATTN_HQ) |h| {
                    try std.testing.expectEqualSlices(
                        u16,
                        q_row0_m1[h * fx.ATTN_HD .. (h + 1) * fx.ATTN_HD],
                        q_sl[(h * m) * fx.ATTN_HD .. (h * m + 1) * fx.ATTN_HD],
                    );
                }
                for (0..fx.ATTN_HKV) |h| {
                    try std.testing.expectEqualSlices(
                        u16,
                        k_row0_m1[h * fx.ATTN_HD .. (h + 1) * fx.ATTN_HD],
                        k_sl[(h * m) * fx.ATTN_HD .. (h * m + 1) * fx.ATTN_HD],
                    );
                }
            }

            try expectSha256("attn.queries", m, q_sl, fx.attn.queriesSha256(pos_idx, row_idx));
            try expectSha256("attn.keys", m, k_sl, fx.attn.keysSha256(pos_idx, row_idx));
            if (pos_idx == 0) {
                try expectSha256("attn.gate_sig", m, gate_sig.hostSlice(u16).?[0 .. m * fx.ATTN_HQ * fx.ATTN_HD], fx.attn.gateSigSha256(row_idx));
            }
        }
        std.debug.print("[stock-rounding] PASS AttnOq4ePrepQk pos0={d} 0-ULP across M=1..512\n", .{pos0});
    }
}

// ── 5. Step D: Index Q & Index K (CPU + GPU stock inv 0-ULP + own-inv counts) ─

const IdxQInvArg = enum { qk, q_norm, pos, out, stock_inv };
const IDXQ_INV_FN: [:0]const u8 = "qs_stockinv__qsa_prep_idx_q_bf16";
const IDXQ_ROOT = qsa.graphs.graph_qsa_prep_idx_q_bf16.single;
const IDXQ_PARAMS_SLOT: u32 = qsa.prep.paramsSlot(IDXQ_ROOT);
const IDXQ_INV_SLOT: u32 = IDXQ_PARAMS_SLOT + 1;

fn idxQInvElems(_: *const qs.op_contract.Facts(IdxQInvArg), m: u32) qs.op_contract.Error!std.EnumArray(IdxQInvArg, u64) {
    return .init(.{
        .qk = @as(u64, m) * fx.IDX_C,
        .q_norm = fx.IDX_HD,
        .pos = 1,
        .out = @as(u64, m) * fx.IDX_NH * fx.IDX_HD,
        .stock_inv = @as(u64, m) * fx.IDX_NH,
    });
}

const IdxQInvLaunch = harness.RefLauncher(IdxQInvArg, u32, &.{IDXQ_INV_FN}, .init(.{
    .qk = .{ .slot = qsa.prep.bufSlot(IDXQ_ROOT, "qk"), .ro = true, .rank = 3, .dtype = .bfloat16, .metal_type = "bfloat" },
    .q_norm = .{ .slot = qsa.prep.bufSlot(IDXQ_ROOT, "q_norm"), .ro = true, .rank = 1, .dtype = .bfloat16, .metal_type = "bfloat" },
    .pos = .{ .slot = qsa.prep.bufSlot(IDXQ_ROOT, "pos"), .ro = true, .rank = 1, .dtype = .int32, .metal_type = "int" },
    .out = .{ .slot = qsa.prep.bufSlot(IDXQ_ROOT, "out"), .ro = false, .rank = 4, .dtype = .bfloat16, .metal_type = "bfloat" },
    .stock_inv = .{ .slot = IDXQ_INV_SLOT, .ro = true, .rank = 2, .dtype = .float32, .metal_type = "float" },
}), idxQInvElems);

const IdxKInvArg = enum { raw_tail, k_raw, norm_w, k_pool, stock_inv };
const IDXK_INV_FN: [:0]const u8 = "qs_stockinv__qsa_pool_k_prep_with_tail_bf16";
const IDXK_ROOT = qsa.unified_graphs.graph_qsa_pool_k_prep_with_tail_bf16.single;
const IDXK_PARAMS_SLOT: u32 = qsa.prep.paramsSlot(IDXK_ROOT);
const IDXK_INV_SLOT: u32 = IDXK_PARAMS_SLOT + 1;

const IdxKInvLaunchMeta = struct { k_commit: u32, n_blocks: u32 };
fn idxKInvElems(_: *const qs.op_contract.Facts(IdxKInvArg), meta: IdxKInvLaunchMeta) qs.op_contract.Error!std.EnumArray(IdxKInvArg, u64) {
    return .init(.{
        .raw_tail = fx.IDX_RATIO * fx.IDX_HD,
        .k_raw = @as(u64, meta.k_commit) * fx.IDX_HD,
        .norm_w = fx.IDX_HD,
        .k_pool = @as(u64, meta.n_blocks) * fx.IDX_HD,
        .stock_inv = meta.n_blocks,
    });
}

const IdxKInvLaunch = harness.RefLauncher(IdxKInvArg, IdxKInvLaunchMeta, &.{IDXK_INV_FN}, .init(.{
    .raw_tail = .{ .slot = qsa.prep.bufSlot(IDXK_ROOT, "raw_tail"), .ro = false, .rank = 2, .dtype = .bfloat16, .metal_type = "bfloat" },
    .k_raw = .{ .slot = qsa.prep.bufSlot(IDXK_ROOT, "k_raw"), .ro = true, .rank = 2, .dtype = .bfloat16, .metal_type = "bfloat" },
    .norm_w = .{ .slot = qsa.prep.bufSlot(IDXK_ROOT, "norm_w"), .ro = true, .rank = 1, .dtype = .bfloat16, .metal_type = "bfloat" },
    .k_pool = .{ .slot = qsa.prep.bufSlot(IDXK_ROOT, "k_pool"), .ro = false, .rank = 2, .dtype = .bfloat16, .metal_type = "bfloat" },
    .stock_inv = .{ .slot = IDXK_INV_SLOT, .ro = true, .rank = 1, .dtype = .float32, .metal_type = "float" },
}), idxKInvElems);

const ScoreExtraInvArg = enum { q, pool, tail, kraw, knorm, gids, vflags, out, stock_inv };
const SCORE_EXTRA_INV_FN: [:0]const u8 = "qs_stockinv__qsa_score_decode_extra_bf16";
const SE_ROOT = qsa.graphs.graph_qsa_score_decode_extra_bf16.single;
const SE_PARAMS_SLOT: u32 = qsa.prep.paramsSlot(SE_ROOT);
const SE_INV_SLOT: u32 = SE_PARAMS_SLOT + 1;
const SE_N_Q: u32 = 8;
const SE_NB_HIST: u32 = 4;
const SE_N_EXTRA: u32 = 8;
const SE_NB_TOT: u32 = SE_NB_HIST + SE_N_EXTRA;

fn scoreExtraInvElems(_: *const qs.op_contract.Facts(ScoreExtraInvArg), _: void) qs.op_contract.Error!std.EnumArray(ScoreExtraInvArg, u64) {
    return .init(.{
        .q = SE_N_Q * fx.IDX_NH * fx.IDX_HD,
        .pool = SE_NB_HIST * fx.IDX_HD,
        .tail = fx.IDX_RATIO * fx.IDX_HD,
        .kraw = fx.ROWS * fx.IDX_HD,
        .knorm = fx.IDX_HD,
        .gids = SE_N_EXTRA * SE_N_Q * fx.IDX_RATIO,
        .vflags = SE_N_EXTRA * SE_N_Q,
        .out = SE_N_Q * SE_NB_TOT,
        .stock_inv = SE_N_EXTRA,
    });
}

const ScoreExtraInvLaunch = harness.RefLauncher(ScoreExtraInvArg, void, &.{SCORE_EXTRA_INV_FN}, .init(.{
    .q = .{ .slot = qsa.prep.bufSlot(SE_ROOT, "q"), .ro = true, .rank = 4, .dtype = .bfloat16, .metal_type = "bfloat" },
    .pool = .{ .slot = qsa.prep.bufSlot(SE_ROOT, "pool"), .ro = true, .rank = 2, .dtype = .bfloat16, .metal_type = "bfloat" },
    .tail = .{ .slot = qsa.prep.bufSlot(SE_ROOT, "tail"), .ro = true, .rank = 2, .dtype = .bfloat16, .metal_type = "bfloat" },
    .kraw = .{ .slot = qsa.prep.bufSlot(SE_ROOT, "kraw"), .ro = true, .rank = 2, .dtype = .bfloat16, .metal_type = "bfloat" },
    .knorm = .{ .slot = qsa.prep.bufSlot(SE_ROOT, "knorm"), .ro = true, .rank = 1, .dtype = .bfloat16, .metal_type = "bfloat" },
    .gids = .{ .slot = qsa.prep.bufSlot(SE_ROOT, "gids"), .ro = true, .rank = 1, .dtype = .int32, .metal_type = "int" },
    .vflags = .{ .slot = qsa.prep.bufSlot(SE_ROOT, "vflags"), .ro = true, .rank = 1, .dtype = .int32, .metal_type = "int" },
    .out = .{ .slot = qsa.prep.bufSlot(SE_ROOT, "out"), .ro = false, .rank = 2, .dtype = .float32, .metal_type = "float" },
    .stock_inv = .{ .slot = SE_INV_SLOT, .ro = true, .rank = 1, .dtype = .float32, .metal_type = "float" },
}), scoreExtraInvElems);

test "gpu-oq4e-stock-rounding: Index Q norm + RoPE (Step D, rows 1..512, offset 0 & 2048)" {
    const alloc = std.testing.allocator;
    var ctx = try qs.Context.init(alloc);
    defer ctx.deinit();
    if (ctx.dev.vt.kind != .metal) return error.SkipZigTest;

    var arena = try ctx.createArena(64 * 1024 * 1024);
    defer arena.deinit();

    const qk = try arena.allocTensor(&.{ 1, fx.ROWS, fx.IDX_C }, .bfloat16);
    const q_norm = try arena.allocTensor(&.{fx.IDX_HD}, .bfloat16);
    const pos = try arena.allocTensor(&.{1}, .int32);
    const inv_iq = try arena.allocTensor(&.{ fx.ROWS, fx.IDX_NH }, .float32);

    fx.indexer.qk(qk.hostSlice(u16).?[0 .. fx.ROWS * fx.IDX_C]);
    fx.indexer.idxQNormDelta(q_norm.hostSlice(u16).?[0..fx.IDX_HD]);
    pos.hostSlice(i32).?[0] = 0;
    @memcpy(inv_iq.hostSlice(f32).?[0 .. fx.ROWS * fx.IDX_NH], fx.indexer.inv_iq);

    // 1. CPU rounding-rule 0-ULP proof on first 17 rows using recorded stock `inv`.
    {
        const qk_sl = qk.hostSlice(u16).?;
        const qn_sl = q_norm.hostSlice(u16).?;
        var cpu_diffs: usize = 0;
        for (0..fx.IDX_NH) |h| {
            for (0..17) |r| {
                const inv = fx.indexer.inv_iq[r * fx.IDX_NH + h];
                for (0..fx.IDX_HD) |d| {
                    const got_v = cpuStockNorm(qk_sl[r * fx.IDX_C + h * fx.IDX_HD + d], inv, qn_sl[d], 1.0);
                    const want_v = fx.indexer.iq_normed_head17[(h * 17 + r) * fx.IDX_HD + d];
                    if (got_v != want_v) cpu_diffs += 1;
                }
            }
        }
        try std.testing.expectEqual(@as(usize, 0), cpu_diffs);
    }

    // 2. GPU stock-`inv`-fed exact production MSL 0-ULP + unmodified production GPU own-`inv` counts.
    const orig_bundle = qsa.prep.PREP_IDX_Q_BUNDLE;
    const inv_msl_base = try injectStockInvMsl(
        alloc,
        orig_bundle.msl_source.?,
        orig_bundle.fn_name_z,
        IDXQ_INV_FN,
        "qsa_prep_idx_q_bf16",
        IDXQ_PARAMS_SLOT,
        IDXQ_INV_SLOT,
        "out",
        "const float inv_rms = metal::precise::rsqrt(ss * (1.0f / 128.0f) + eps);",
        "const float inv_rms = b.qs__op_stock_inv[size_t(r) * 4u + size_t(h)];",
    );
    defer alloc.free(inv_msl_base);
    const inv_msl_sig = try replaceOnceAlloc(
        alloc,
        inv_msl_base,
        "        uint r,\n        uint lane,\n        uint rope_dims,",
        "        uint r,\n        uint h,\n        uint lane,\n        uint rope_dims,",
    );
    defer alloc.free(inv_msl_sig);
    const inv_msl = try replaceOnceAlloc(
        alloc,
        inv_msl_sig,
        "            b, r, lane, p.qs__op_rope_dims,",
        "            b, r, h, lane, p.qs__op_rope_dims,",
    );
    defer alloc.free(inv_msl);

    var inv_cache = qs.PipelineCache.init(alloc);
    defer inv_cache.deinit();
    const inv_pso = try harness.compileRuntimeMslWithCache(
        ctx.dev,
        &inv_cache,
        inv_msl,
        IDXQ_INV_FN,
        orig_bundle.math_mode,
        &.none,
    );

    var rot_failed = false;
    for ([_]i32{ 0, 2048 }) |off| {
        var prod_row0_m1: [fx.IDX_NH * fx.IDX_HD]u16 = undefined;
        for (fx.ROW_COUNTS, 0..) |m, row_idx| {
            const m_u: u32 = @intCast(m);
            const m_i: i32 = @intCast(m);
            const out_inv = try arena.allocTensor(&.{ 1, fx.IDX_NH, m_i, fx.IDX_HD }, .bfloat16);
            const out_prod = try arena.allocTensor(&.{ 1, fx.IDX_NH, m_i, fx.IDX_HD }, .bfloat16);
            @memset(out_inv.hostSlice(u16).?, 0);
            @memset(out_prod.hostSlice(u16).?, 0);

            const tensors = IdxQInvLaunch.Tensors.init(.{
                .qk = firstAxis1(qk, m),
                .q_norm = q_norm,
                .pos = pos,
                .out = out_inv,
                .stock_inv = firstRows(inv_iq, m),
            });
            const ticket = try IdxQInvLaunch.ticketForTensors(tensors, m_u);
            const p: qsa.graphs.PrepIdxQParams = .{
                .n_q = m_u,
                .rope_dims = 64,
                .rope_theta = fx.ROPE_THETA,
                .eps = fx.EPS,
                .use_offset = 1,
                .offset = off,
                .qk_s1 = fx.IDX_C,
                .qk_s2 = 1,
                .pos_s0 = 1,
                .norm_add = 1.0,
            };
            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            try enc.bindPipeline(ticket, inv_pso);
            try IdxQInvLaunch.bindTensors(&enc, tensors);
            try enc.setValue(qsa.graphs.PrepIdxQParams, &p, IDXQ_PARAMS_SLOT);
            try enc.launchThreadgroups(ticket, .{ m_u, 1, 1 }, .{ 128, 1, 1 });
            _ = try qsa.prep.encodePrepIdxQ(ctx.dev, &ctx.pipelines, &enc, .{
                .qk = firstAxis1(qk, m),
                .q_norm = q_norm,
                .norm_add = 1.0,
                .pos = pos,
                .out = out_prod,
                .rope_dims = 64,
                .rope_theta = fx.ROPE_THETA,
                .eps = fx.EPS,
                .use_offset = true,
                .offset = off,
            });
            enc.end();
            _ = try cb.commitAndWait();

            const inv_sl = out_inv.hostSlice(u16).?[0 .. fx.IDX_NH * m * fx.IDX_HD];
            const prod_sl = out_prod.hostSlice(u16).?[0 .. fx.IDX_NH * m * fx.IDX_HD];

            // Unrotated pass-through channels [64..128) (and row 0 at off=0 all 128) prove pure norm 0-ULP.
            if (m <= 17) {
                var norm_pass_diffs: usize = 0;
                for (0..fx.IDX_NH) |h| {
                    for (0..m) |r| {
                        const got_row = inv_sl[(h * m + r) * fx.IDX_HD .. (h * m + r + 1) * fx.IDX_HD];
                        const want_row = fx.indexer.iq_normed_head17[(h * 17 + r) * fx.IDX_HD .. (h * 17 + r + 1) * fx.IDX_HD];
                        norm_pass_diffs += fx.differing(got_row[64..128], want_row[64..128]);
                        if (off == 0 and r == 0) norm_pass_diffs += fx.differing(got_row[0..64], want_row[0..64]);
                    }
                }
                try std.testing.expectEqual(@as(usize, 0), norm_pass_diffs);
            }

            // Full rotated output with stock inv fed vs stock `iqRot0Sha256` / `iqRot2048Sha256`.
            const label = if (off == 0) "idx_q.stock_inv.off0" else "idx_q.stock_inv.off2048";
            const want_sha = if (off == 0) fx.indexer.iqRot0Sha256(row_idx) else fx.indexer.iqRot2048Sha256(row_idx);
            if (!checkSha256(label, m, inv_sl, want_sha)) {
                rot_failed = true;
                if (off == 0 and m <= 17) {
                    var r0_diffs: usize = 0;
                    for (0..fx.IDX_NH) |h| {
                        for (0..m) |r| {
                            r0_diffs += fx.differing(
                                inv_sl[(h * m + r) * fx.IDX_HD .. (h * m + r + 1) * fx.IDX_HD],
                                fx.indexer.iq_rot0_head17[(h * 17 + r) * fx.IDX_HD .. (h * 17 + r + 1) * fx.IDX_HD],
                            );
                        }
                    }
                    std.debug.print("[stock-rounding]   idx_q off=0 M={d} head17 diffs={d}/{d}\n", .{ m, r0_diffs, inv_sl.len });
                }
            }

            // Report unmodified production kernel own-`inv` diff count vs stock-`inv` output & verify row-invariance.
            const own_inv_diffs = fx.differing(prod_sl, inv_sl);
            std.debug.print(
                "[stock-rounding] idx_q own_inv off={d} M={d}: {d}/{d} ({e:.4}) diffs vs stock_inv\n",
                .{ off, m, own_inv_diffs, inv_sl.len, @as(f64, @floatFromInt(own_inv_diffs)) / @as(f64, @floatFromInt(inv_sl.len)) },
            );
            if (m == 1) {
                @memcpy(&prod_row0_m1, prod_sl);
            } else {
                for (0..fx.IDX_NH) |h| {
                    try std.testing.expectEqualSlices(
                        u16,
                        prod_row0_m1[h * fx.IDX_HD .. (h + 1) * fx.IDX_HD],
                        prod_sl[(h * m) * fx.IDX_HD .. (h * m + 1) * fx.IDX_HD],
                    );
                }
            }
        }
    }
    try expectRotation(rot_failed);
}

const IdxQNormArg = enum { qk, q_norm, pos, out };

fn idxQNormElems(_: *const qs.op_contract.Facts(IdxQNormArg), m: u32) qs.op_contract.Error!std.EnumArray(IdxQNormArg, u64) {
    return .init(.{
        .qk = @as(u64, m) * fx.IDX_C,
        .q_norm = fx.IDX_HD,
        .pos = 1,
        .out = @as(u64, m) * fx.IDX_NH * fx.IDX_HD,
    });
}

const IdxQNormLaunch = harness.RefLauncher(IdxQNormArg, u32, &.{qsa.prep.PREP_IDX_Q_BUNDLE.fn_name_z}, .init(.{
    .qk = .{ .slot = qsa.prep.bufSlot(IDXQ_ROOT, "qk"), .ro = true, .rank = 3, .dtype = .bfloat16, .metal_type = "bfloat" },
    .q_norm = .{ .slot = qsa.prep.bufSlot(IDXQ_ROOT, "q_norm"), .ro = true, .rank = 1, .dtype = .bfloat16, .metal_type = "bfloat" },
    .pos = .{ .slot = qsa.prep.bufSlot(IDXQ_ROOT, "pos"), .ro = true, .rank = 1, .dtype = .int32, .metal_type = "int" },
    .out = .{ .slot = qsa.prep.bufSlot(IDXQ_ROOT, "out"), .ro = false, .rank = 4, .dtype = .bfloat16, .metal_type = "bfloat" },
}), idxQNormElems);

// The dispatcher takes only `rope_dims` 64, so this test launches the unchanged kernel itself.
test "gpu-oq4e-stock-rounding: Index Q norm without rotation has stock's bits in all rows (Step D, rows 1..512)" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    if (ctx.dev.vt.kind != .metal) return error.SkipZigTest;
    var arena = try ctx.createArena(16 * 1024 * 1024);
    defer arena.deinit();

    const qk = try arena.allocTensor(&.{ 1, fx.ROWS, fx.IDX_C }, .bfloat16);
    const q_norm = try arena.allocTensor(&.{fx.IDX_HD}, .bfloat16);
    const pos = try arena.allocTensor(&.{1}, .int32);
    fx.indexer.qk(qk.hostSlice(u16).?[0 .. fx.ROWS * fx.IDX_C]);
    fx.indexer.idxQNormDelta(q_norm.hostSlice(u16).?[0..fx.IDX_HD]);
    pos.hostSlice(i32).?[0] = 0;

    const pso = try ctx.pipelines.getOrCompileBundle(ctx.dev, qsa.prep.PREP_IDX_Q_BUNDLE);
    for (fx.ROW_COUNTS, 0..) |m, row_idx| {
        const m_u: u32 = @intCast(m);
        const m_i: i32 = @intCast(m);
        const out = try arena.allocTensor(&.{ 1, fx.IDX_NH, m_i, fx.IDX_HD }, .bfloat16);
        @memset(out.hostSlice(u16).?, 0);
        const tensors = IdxQNormLaunch.Tensors.init(.{ .qk = firstAxis1(qk, m), .q_norm = q_norm, .pos = pos, .out = out });
        const ticket = try IdxQNormLaunch.ticketForTensors(tensors, m_u);
        const p: qsa.graphs.PrepIdxQParams = .{
            .n_q = m_u,
            .rope_dims = 0,
            .rope_theta = fx.ROPE_THETA,
            .eps = fx.EPS,
            .use_offset = 1,
            .offset = 0,
            .qk_s1 = fx.IDX_C,
            .qk_s2 = 1,
            .pos_s0 = 1,
            .norm_add = 1.0,
        };
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try enc.bindPipeline(ticket, pso);
        try IdxQNormLaunch.bindTensors(&enc, tensors);
        try enc.setValue(qsa.graphs.PrepIdxQParams, &p, IDXQ_PARAMS_SLOT);
        try enc.launchThreadgroups(ticket, .{ m_u, 1, 1 }, .{ 128, 1, 1 });
        enc.end();
        _ = try cb.commitAndWait();
        try expectSha256("idx_q.norm", m, out.hostSlice(u16).?[0 .. fx.IDX_NH * m * fx.IDX_HD], fx.indexer.iqNormedSha256(row_idx));
    }
    std.debug.print("[stock-rounding] PASS QsaPrepIdxQ norm-only (rope=0) 0-ULP in all rows across M=1..512\n", .{});
}

test "gpu-oq4e-stock-rounding: Index K pool norm + RoPE (Step D, rows 1..512, offset 0 & 2048)" {
    const alloc = std.testing.allocator;
    var ctx = try qs.Context.init(alloc);
    defer ctx.deinit();
    if (ctx.dev.vt.kind != .metal) return error.SkipZigTest;

    var arena = try ctx.createArena(64 * 1024 * 1024);
    defer arena.deinit();

    const raw_tail = try arena.allocTensor(&.{ fx.IDX_RATIO, fx.IDX_HD }, .bfloat16);
    const raw_tail_prod = try arena.allocTensor(&.{ fx.IDX_RATIO, fx.IDX_HD }, .bfloat16);
    const k_raw = try arena.allocTensor(&.{ fx.ROWS, fx.IDX_HD }, .bfloat16);
    const k_blks = try arena.allocTensor(&.{ fx.IDX_BLK_COUNT * fx.IDX_RATIO, fx.IDX_HD }, .bfloat16);
    const norm_w = try arena.allocTensor(&.{fx.IDX_HD}, .bfloat16);
    const k_pool_tail = try arena.allocTensor(&.{ fx.IDX_TAIL_BLOCKS, fx.IDX_HD }, .bfloat16);
    const k_pool_tail_prod = try arena.allocTensor(&.{ fx.IDX_TAIL_BLOCKS, fx.IDX_HD }, .bfloat16);
    const k_pool_blks = try arena.allocTensor(&.{ fx.IDX_BLK_COUNT, fx.IDX_HD }, .bfloat16);
    const k_pool_blks_prod = try arena.allocTensor(&.{ fx.IDX_BLK_COUNT, fx.IDX_HD }, .bfloat16);
    const inv_tail = try arena.allocTensor(&.{fx.IDX_TAIL_BLOCKS}, .float32);
    const inv_blks = try arena.allocTensor(&.{fx.IDX_BLK_COUNT}, .float32);

    fx.indexer.kRaw(k_raw.hostSlice(u16).?[0 .. fx.ROWS * fx.IDX_HD]);
    fx.indexer.kBlksRaw(k_blks.hostSlice(u16).?[0 .. fx.IDX_BLK_COUNT * fx.IDX_RATIO * fx.IDX_HD]);
    fx.indexer.idxKNormDelta(norm_w.hostSlice(u16).?[0..fx.IDX_HD]);
    @memcpy(inv_tail.hostSlice(f32).?[0..fx.IDX_TAIL_BLOCKS], fx.indexer.inv_ik_tail);
    @memcpy(inv_blks.hostSlice(f32).?[0..fx.IDX_BLK_COUNT], fx.indexer.inv_ik_blks);

    // 1. CPU rounding-rule 0-ULP proof on all 128 tail-concat blocks using recorded stock `inv`.
    {
        var rt_cpu: [fx.IDX_TAIL_LEN * fx.IDX_HD]u16 = undefined;
        fx.indexer.rawTail(&rt_cpu);
        const kr_sl = k_raw.hostSlice(u16).?;
        const kn_sl = norm_w.hostSlice(u16).?;
        var cpu_diffs: usize = 0;
        for (0..fx.IDX_TAIL_BLOCKS) |b| {
            const inv = fx.indexer.inv_ik_tail[b];
            for (0..fx.IDX_HD) |d| {
                var sum: f32 = 0.0;
                for (0..fx.IDX_RATIO) |r| {
                    const vr = b * fx.IDX_RATIO + r;
                    const elem = if (vr < fx.IDX_TAIL_LEN)
                        rt_cpu[vr * fx.IDX_HD + d]
                    else
                        kr_sl[(vr - fx.IDX_TAIL_LEN) * fx.IDX_HD + d];
                    sum += fx.toF32(elem);
                }
                const mean_bf = fx.bf16(sum * 0.25);
                const got_v = cpuStockNorm(mean_bf, inv, kn_sl[d], 1.0);
                if (got_v != fx.indexer.ik_tail_normed[b * fx.IDX_HD + d]) cpu_diffs += 1;
            }
        }
        try std.testing.expectEqual(@as(usize, 0), cpu_diffs);
    }

    // 2. GPU stock-`inv`-fed production MSL (`rope_dims=0` & `rope_dims=64`) + own-`inv` counts.
    const orig_bundle = qsa.qsa_unified.POOL_K_TAIL_BUNDLE;
    const inv_msl = try injectStockInvMsl(
        alloc,
        orig_bundle.msl_source.?,
        orig_bundle.fn_name_z,
        IDXK_INV_FN,
        "qsa_pool_k_prep_with_tail_bf16",
        IDXK_PARAMS_SLOT,
        IDXK_INV_SLOT,
        "k_pool",
        "const float inv_rms = metal::rsqrt(ss / 128.0f + eps);",
        "const float inv_rms = b.qs__op_stock_inv[size_t(b_idx)];",
    );
    defer alloc.free(inv_msl);

    var inv_cache = qs.PipelineCache.init(alloc);
    defer inv_cache.deinit();
    const fc_norm = try qsa.qsa_unified.makePoolKPrepFnConstants(fx.IDX_RATIO, 0);
    const inv_pso_norm = try harness.compileRuntimeMslWithCache(
        ctx.dev,
        &inv_cache,
        inv_msl,
        IDXK_INV_FN,
        orig_bundle.math_mode,
        &fc_norm,
    );
    const fc_rot64 = try qsa.qsa_unified.makePoolKPrepFnConstants(fx.IDX_RATIO, fx.IDX_ROT);
    const inv_pso_rot64 = try harness.compileRuntimeMslWithCache(
        ctx.dev,
        &inv_cache,
        inv_msl,
        IDXK_INV_FN,
        orig_bundle.math_mode,
        &fc_rot64,
    );

    // 2a. Norm-only (`rope_dims=0`): t_len=3 + k_commit in ROW_COUNTS
    {
        var tail_blk0_m1: [fx.IDX_HD]u16 = undefined;
        for (fx.ROW_COUNTS) |m| {
            @memset(raw_tail.hostSlice(u16).?, 0);
            @memset(raw_tail_prod.hostSlice(u16).?, 0);
            fx.indexer.rawTail(raw_tail.hostSlice(u16).?[0 .. fx.IDX_TAIL_LEN * fx.IDX_HD]);
            fx.indexer.rawTail(raw_tail_prod.hostSlice(u16).?[0 .. fx.IDX_TAIL_LEN * fx.IDX_HD]);
            const total = fx.IDX_TAIL_LEN + m;
            const nb: u32 = @intCast(total / fx.IDX_RATIO);
            const rem: u32 = @intCast(total - nb * fx.IDX_RATIO);
            @memset(k_pool_tail.hostSlice(u16).?[0 .. nb * fx.IDX_HD], 0);
            @memset(k_pool_tail_prod.hostSlice(u16).?[0 .. nb * fx.IDX_HD], 0);

            const tensors = IdxKInvLaunch.Tensors.init(.{
                .raw_tail = raw_tail,
                .k_raw = firstRows(k_raw, m),
                .norm_w = norm_w,
                .k_pool = firstRows(k_pool_tail, nb),
                .stock_inv = firstRows(inv_tail, nb),
            });
            const ticket = try IdxKInvLaunch.ticketForTensors(tensors, .{ .k_commit = @intCast(m), .n_blocks = nb });
            const p: qsa.unified_graphs.PoolKPrepWithTailParams = .{
                .t_len = fx.IDX_TAIL_LEN,
                .k_commit = @intCast(m),
                .n_blocks = nb,
                .rem = rem,
                .nb_cached = 0,
                .pos_base = 0,
                .eps_bits = @bitCast(fx.EPS),
                .log2_base_bits = @bitCast(std.math.log2(fx.ROPE_THETA)),
                .norm_add = 1.0,
            };
            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            try enc.bindSpecializedPipeline(ticket, inv_pso_norm, &fc_norm);
            try IdxKInvLaunch.bindTensors(&enc, tensors);
            try enc.setValue(qsa.unified_graphs.PoolKPrepWithTailParams, &p, IDXK_PARAMS_SLOT);
            try enc.launchThreadgroups(ticket, .{ nb, 1, 1 }, .{ 32, 1, 1 });
            _ = try qsa.qsa_unified.encodePoolKPrepWithTail(ctx.dev, &ctx.pipelines, &enc, .{
                .raw_tail = raw_tail_prod,
                .k_raw = firstRows(k_raw, m),
                .norm_w = norm_w,
                .norm_add = 1.0,
                .k_pool = firstRows(k_pool_tail_prod, nb),
                .t_len = fx.IDX_TAIL_LEN,
                .k_commit = @intCast(m),
                .ratio = fx.IDX_RATIO,
                .nb_cached = 0,
                .rope_dims = 0,
                .pos_base = 0,
                .eps = fx.EPS,
                .rope_theta = fx.ROPE_THETA,
            });
            enc.end();
            _ = try cb.commitAndWait();

            const got_inv = k_pool_tail.hostSlice(u16).?[0 .. nb * fx.IDX_HD];
            const got_prod = k_pool_tail_prod.hostSlice(u16).?[0 .. nb * fx.IDX_HD];
            try std.testing.expectEqual(@as(usize, 0), fx.differing(got_inv, fx.indexer.ik_tail_normed[0 .. nb * fx.IDX_HD]));

            const own_diffs = fx.differing(got_prod, got_inv);
            std.debug.print(
                "[stock-rounding] idx_k_tail norm own_inv M={d} (nb={d}): {d}/{d} ({e:.4}) diffs\n",
                .{ m, nb, own_diffs, got_inv.len, @as(f64, @floatFromInt(own_diffs)) / @as(f64, @floatFromInt(got_inv.len)) },
            );
            if (m == 1) {
                @memcpy(&tail_blk0_m1, got_prod[0..fx.IDX_HD]);
            } else {
                try std.testing.expectEqualSlices(u16, &tail_blk0_m1, got_prod[0..fx.IDX_HD]);
            }
        }
    }

    // 2b. Norm-only (`rope_dims=0`): 512-block pool (t_len=0, nb in ROW_COUNTS)
    {
        var blk0_m1: [fx.IDX_HD]u16 = undefined;
        for (fx.ROW_COUNTS, 0..) |nb_s, row_idx| {
            const nb: u32 = @intCast(nb_s);
            const kc: u32 = @intCast(nb_s * fx.IDX_RATIO);
            @memset(k_pool_blks.hostSlice(u16).?[0 .. nb_s * fx.IDX_HD], 0);
            @memset(k_pool_blks_prod.hostSlice(u16).?[0 .. nb_s * fx.IDX_HD], 0);
            const tensors = IdxKInvLaunch.Tensors.init(.{
                .raw_tail = raw_tail,
                .k_raw = firstRows(k_blks, kc),
                .norm_w = norm_w,
                .k_pool = firstRows(k_pool_blks, nb_s),
                .stock_inv = firstRows(inv_blks, nb_s),
            });
            const ticket = try IdxKInvLaunch.ticketForTensors(tensors, .{ .k_commit = kc, .n_blocks = nb });
            const p: qsa.unified_graphs.PoolKPrepWithTailParams = .{
                .t_len = 0,
                .k_commit = kc,
                .n_blocks = nb,
                .rem = 0,
                .nb_cached = 0,
                .pos_base = 0,
                .eps_bits = @bitCast(fx.EPS),
                .log2_base_bits = @bitCast(std.math.log2(fx.ROPE_THETA)),
                .norm_add = 1.0,
            };
            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            try enc.bindSpecializedPipeline(ticket, inv_pso_norm, &fc_norm);
            try IdxKInvLaunch.bindTensors(&enc, tensors);
            try enc.setValue(qsa.unified_graphs.PoolKPrepWithTailParams, &p, IDXK_PARAMS_SLOT);
            try enc.launchThreadgroups(ticket, .{ nb, 1, 1 }, .{ 32, 1, 1 });
            _ = try qsa.qsa_unified.encodePoolKPrepWithTail(ctx.dev, &ctx.pipelines, &enc, .{
                .raw_tail = raw_tail_prod,
                .k_raw = firstRows(k_blks, kc),
                .norm_w = norm_w,
                .norm_add = 1.0,
                .k_pool = firstRows(k_pool_blks_prod, nb_s),
                .t_len = 0,
                .k_commit = kc,
                .ratio = fx.IDX_RATIO,
                .nb_cached = 0,
                .rope_dims = 0,
                .pos_base = 0,
                .eps = fx.EPS,
                .rope_theta = fx.ROPE_THETA,
            });
            enc.end();
            _ = try cb.commitAndWait();

            const got_inv = k_pool_blks.hostSlice(u16).?[0 .. nb_s * fx.IDX_HD];
            const got_prod = k_pool_blks_prod.hostSlice(u16).?[0 .. nb_s * fx.IDX_HD];
            try expectSha256("idx_k.blks.norm.stock_inv", nb_s, got_inv, fx.indexer.ikBlksNormedSha256(row_idx));
            const own_diffs = fx.differing(got_prod, got_inv);
            std.debug.print(
                "[stock-rounding] idx_k_blks norm own_inv nb={d}: {d}/{d} ({e:.4}) diffs\n",
                .{ nb_s, own_diffs, got_inv.len, @as(f64, @floatFromInt(own_diffs)) / @as(f64, @floatFromInt(got_inv.len)) },
            );
            if (nb_s == 1) {
                @memcpy(&blk0_m1, got_prod[0..fx.IDX_HD]);
            } else {
                try std.testing.expectEqualSlices(u16, &blk0_m1, got_prod[0..fx.IDX_HD]);
            }
        }
    }
    std.debug.print("[stock-rounding] PASS Index K pool norm-only (rope=0) 0-ULP across M=1..512\n", .{});

    // 2c. Rotated (`rope_dims=64`): `ik_tail_rot0` (`pos_base=0`) & `ik_tail_rot2048` (`pos_base=2048`)
    var rot_failed = false;
    for ([_]u32{ 0, 2048 }) |pos_base| {
        const want_rot: []const u16 = if (pos_base == 0) fx.indexer.ik_tail_rot0 else fx.indexer.ik_tail_rot2048;
        var tail_rot_blk0_m1: [fx.IDX_HD]u16 = undefined;
        for (fx.ROW_COUNTS) |m| {
            @memset(raw_tail.hostSlice(u16).?, 0);
            @memset(raw_tail_prod.hostSlice(u16).?, 0);
            fx.indexer.rawTail(raw_tail.hostSlice(u16).?[0 .. fx.IDX_TAIL_LEN * fx.IDX_HD]);
            fx.indexer.rawTail(raw_tail_prod.hostSlice(u16).?[0 .. fx.IDX_TAIL_LEN * fx.IDX_HD]);
            const total = fx.IDX_TAIL_LEN + m;
            const nb: u32 = @intCast(total / fx.IDX_RATIO);
            const rem: u32 = @intCast(total - nb * fx.IDX_RATIO);
            @memset(k_pool_tail.hostSlice(u16).?[0 .. nb * fx.IDX_HD], 0);
            @memset(k_pool_tail_prod.hostSlice(u16).?[0 .. nb * fx.IDX_HD], 0);

            const tensors = IdxKInvLaunch.Tensors.init(.{
                .raw_tail = raw_tail,
                .k_raw = firstRows(k_raw, m),
                .norm_w = norm_w,
                .k_pool = firstRows(k_pool_tail, nb),
                .stock_inv = firstRows(inv_tail, nb),
            });
            const ticket = try IdxKInvLaunch.ticketForTensors(tensors, .{ .k_commit = @intCast(m), .n_blocks = nb });
            const p: qsa.unified_graphs.PoolKPrepWithTailParams = .{
                .t_len = fx.IDX_TAIL_LEN,
                .k_commit = @intCast(m),
                .n_blocks = nb,
                .rem = rem,
                .nb_cached = 0,
                .pos_base = pos_base,
                .eps_bits = @bitCast(fx.EPS),
                .log2_base_bits = @bitCast(std.math.log2(fx.ROPE_THETA)),
                .norm_add = 1.0,
            };
            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            try enc.bindSpecializedPipeline(ticket, inv_pso_rot64, &fc_rot64);
            try IdxKInvLaunch.bindTensors(&enc, tensors);
            try enc.setValue(qsa.unified_graphs.PoolKPrepWithTailParams, &p, IDXK_PARAMS_SLOT);
            try enc.launchThreadgroups(ticket, .{ nb, 1, 1 }, .{ 32, 1, 1 });
            _ = try qsa.qsa_unified.encodePoolKPrepWithTail(ctx.dev, &ctx.pipelines, &enc, .{
                .raw_tail = raw_tail_prod,
                .k_raw = firstRows(k_raw, m),
                .norm_w = norm_w,
                .norm_add = 1.0,
                .k_pool = firstRows(k_pool_tail_prod, nb),
                .t_len = fx.IDX_TAIL_LEN,
                .k_commit = @intCast(m),
                .ratio = fx.IDX_RATIO,
                .nb_cached = 0,
                .rope_dims = fx.IDX_ROT,
                .pos_base = pos_base,
                .eps = fx.EPS,
                .rope_theta = fx.ROPE_THETA,
            });
            enc.end();
            _ = try cb.commitAndWait();

            const got_inv = k_pool_tail.hostSlice(u16).?[0 .. nb * fx.IDX_HD];
            const got_prod = k_pool_tail_prod.hostSlice(u16).?[0 .. nb * fx.IDX_HD];
            const rot_diffs = fx.differing(got_inv, want_rot[0 .. nb * fx.IDX_HD]);
            if (rot_diffs > 0) {
                rot_failed = true;
                std.debug.print(
                    "[stock-rounding] FAIL idx_k_tail.rot{d}.stock_inv M={d} (nb={d}): {d}/{d} ({e:.4}) diffs\n",
                    .{ pos_base, m, nb, rot_diffs, got_inv.len, @as(f64, @floatFromInt(rot_diffs)) / @as(f64, @floatFromInt(got_inv.len)) },
                );
            }
            const own_diffs = fx.differing(got_prod, got_inv);
            std.debug.print(
                "[stock-rounding] idx_k_tail rot{d} own_inv M={d} (nb={d}): {d}/{d} ({e:.4}) diffs\n",
                .{ pos_base, m, nb, own_diffs, got_inv.len, @as(f64, @floatFromInt(own_diffs)) / @as(f64, @floatFromInt(got_inv.len)) },
            );
            if (m == 1) {
                @memcpy(&tail_rot_blk0_m1, got_prod[0..fx.IDX_HD]);
            } else {
                try std.testing.expectEqualSlices(u16, &tail_rot_blk0_m1, got_prod[0..fx.IDX_HD]);
            }
        }
    }

    // 2d. Rotated (`rope_dims=64`): 512-block pool (`ikBlksRot0Sha256`, `pos_base=0`)
    {
        var blk_rot0_m1: [fx.IDX_HD]u16 = undefined;
        for (fx.ROW_COUNTS, 0..) |nb_s, row_idx| {
            const nb: u32 = @intCast(nb_s);
            const kc: u32 = @intCast(nb_s * fx.IDX_RATIO);
            @memset(k_pool_blks.hostSlice(u16).?[0 .. nb_s * fx.IDX_HD], 0);
            @memset(k_pool_blks_prod.hostSlice(u16).?[0 .. nb_s * fx.IDX_HD], 0);
            const tensors = IdxKInvLaunch.Tensors.init(.{
                .raw_tail = raw_tail,
                .k_raw = firstRows(k_blks, kc),
                .norm_w = norm_w,
                .k_pool = firstRows(k_pool_blks, nb_s),
                .stock_inv = firstRows(inv_blks, nb_s),
            });
            const ticket = try IdxKInvLaunch.ticketForTensors(tensors, .{ .k_commit = kc, .n_blocks = nb });
            const p: qsa.unified_graphs.PoolKPrepWithTailParams = .{
                .t_len = 0,
                .k_commit = kc,
                .n_blocks = nb,
                .rem = 0,
                .nb_cached = 0,
                .pos_base = 0,
                .eps_bits = @bitCast(fx.EPS),
                .log2_base_bits = @bitCast(std.math.log2(fx.ROPE_THETA)),
                .norm_add = 1.0,
            };
            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            try enc.bindSpecializedPipeline(ticket, inv_pso_rot64, &fc_rot64);
            try IdxKInvLaunch.bindTensors(&enc, tensors);
            try enc.setValue(qsa.unified_graphs.PoolKPrepWithTailParams, &p, IDXK_PARAMS_SLOT);
            try enc.launchThreadgroups(ticket, .{ nb, 1, 1 }, .{ 32, 1, 1 });
            _ = try qsa.qsa_unified.encodePoolKPrepWithTail(ctx.dev, &ctx.pipelines, &enc, .{
                .raw_tail = raw_tail_prod,
                .k_raw = firstRows(k_blks, kc),
                .norm_w = norm_w,
                .norm_add = 1.0,
                .k_pool = firstRows(k_pool_blks_prod, nb_s),
                .t_len = 0,
                .k_commit = kc,
                .ratio = fx.IDX_RATIO,
                .nb_cached = 0,
                .rope_dims = fx.IDX_ROT,
                .pos_base = 0,
                .eps = fx.EPS,
                .rope_theta = fx.ROPE_THETA,
            });
            enc.end();
            _ = try cb.commitAndWait();

            const got_inv = k_pool_blks.hostSlice(u16).?[0 .. nb_s * fx.IDX_HD];
            const got_prod = k_pool_blks_prod.hostSlice(u16).?[0 .. nb_s * fx.IDX_HD];
            if (!checkSha256("idx_k.blks.rot0.stock_inv", nb_s, got_inv, fx.indexer.ikBlksRot0Sha256(row_idx))) {
                rot_failed = true;
            }
            const own_diffs = fx.differing(got_prod, got_inv);
            std.debug.print(
                "[stock-rounding] idx_k_blks rot0 own_inv nb={d}: {d}/{d} ({e:.4}) diffs\n",
                .{ nb_s, own_diffs, got_inv.len, @as(f64, @floatFromInt(own_diffs)) / @as(f64, @floatFromInt(got_inv.len)) },
            );
            if (nb_s == 1) {
                @memcpy(&blk_rot0_m1, got_prod[0..fx.IDX_HD]);
            } else {
                try std.testing.expectEqualSlices(u16, &blk_rot0_m1, got_prod[0..fx.IDX_HD]);
            }
        }
    }

    try expectRotation(rot_failed);
}

test "gpu-oq4e-stock-rounding: Index K score-decode extra (Step D, 128 blks, rope 0 & 64 at 0 / 2048)" {
    const alloc = std.testing.allocator;
    var ctx = try qs.Context.init(alloc);
    defer ctx.deinit();
    if (ctx.dev.vt.kind != .metal) return error.SkipZigTest;

    var arena = try ctx.createArena(32 * 1024 * 1024);
    defer arena.deinit();

    const q_t = try arena.allocTensor(&.{ 1, fx.IDX_NH, SE_N_Q, fx.IDX_HD }, .bfloat16);
    const pool_all = try arena.allocTensor(&.{ SE_NB_TOT, fx.IDX_HD }, .bfloat16);
    const tail_t = try arena.allocTensor(&.{ fx.IDX_RATIO, fx.IDX_HD }, .bfloat16);
    const kraw_t = try arena.allocTensor(&.{ fx.ROWS, fx.IDX_HD }, .bfloat16);
    const knorm_t = try arena.allocTensor(&.{fx.IDX_HD}, .bfloat16);
    const gids_t = try arena.allocTensor(&.{SE_N_EXTRA * SE_N_Q * fx.IDX_RATIO}, .int32);
    const vflags_t = try arena.allocTensor(&.{SE_N_EXTRA * SE_N_Q}, .int32);
    const out_ref = try arena.allocTensor(&.{ SE_N_Q, SE_NB_TOT }, .float32);
    const out_extra = try arena.allocTensor(&.{ SE_N_Q, SE_NB_TOT }, .float32);
    const out_extra_prod = try arena.allocTensor(&.{ SE_N_Q, SE_NB_TOT }, .float32);
    const inv_se = try arena.allocTensor(&.{SE_N_EXTRA}, .float32);

    @memset(tail_t.hostSlice(u16).?, 0);
    fx.indexer.rawTail(tail_t.hostSlice(u16).?[0 .. fx.IDX_TAIL_LEN * fx.IDX_HD]);
    fx.indexer.kRaw(kraw_t.hostSlice(u16).?[0 .. fx.ROWS * fx.IDX_HD]);
    fx.indexer.idxKNormDelta(knorm_t.hostSlice(u16).?[0..fx.IDX_HD]);
    @memset(vflags_t.hostSlice(i32).?, 1);

    const orig_se = qsa.verify_score_decode.SCORE_DECODE_EXTRA_BUNDLE;
    const se_msl = try injectStockInvMsl(
        alloc,
        orig_se.msl_source.?,
        orig_se.fn_name_z,
        SCORE_EXTRA_INV_FN,
        "qsa_score_decode_extra_bf16",
        SE_PARAMS_SLOT,
        SE_INV_SLOT,
        "out",
        "const float inv_rms = rsqrt(ss / 128.0f + eps);",
        "const float inv_rms = b.qs__op_stock_inv[size_t(b_idx)];",
    );
    defer alloc.free(se_msl);

    var se_cache = qs.PipelineCache.init(alloc);
    defer se_cache.deinit();
    const se_pso = try harness.compileRuntimeMslWithCache(
        ctx.dev,
        &se_cache,
        se_msl,
        SCORE_EXTRA_INV_FN,
        orig_se.math_mode,
        &.none,
    );

    const se_tensors = ScoreExtraInvLaunch.Tensors.init(.{
        .q = q_t,
        .pool = firstRows(pool_all, SE_NB_HIST),
        .tail = tail_t,
        .kraw = kraw_t,
        .knorm = knorm_t,
        .gids = gids_t,
        .vflags = vflags_t,
        .out = out_extra,
        .stock_inv = inv_se,
    });
    const se_ticket = try ScoreExtraInvLaunch.ticketForTensors(se_tensors, {});

    const Case = struct {
        label: []const u8,
        rope_dims: u32,
        abs_blk0: i32,
        q_head17: []const u16,
        k_tail: []const u16,
    };
    const cases = [_]Case{
        .{ .label = "rope0", .rope_dims = 0, .abs_blk0 = 0, .q_head17 = fx.indexer.iq_normed_head17, .k_tail = fx.indexer.ik_tail_normed },
        .{ .label = "rot0", .rope_dims = fx.IDX_ROT, .abs_blk0 = 0, .q_head17 = fx.indexer.iq_rot0_head17, .k_tail = fx.indexer.ik_tail_rot0 },
        .{ .label = "rot2048", .rope_dims = fx.IDX_ROT, .abs_blk0 = 2048, .q_head17 = fx.indexer.iq_rot0_head17, .k_tail = fx.indexer.ik_tail_rot2048 },
    };

    const gids_sl = gids_t.hostSlice(i32).?;
    const se_extra_s: usize = SE_N_EXTRA;
    var rot_failed = false;
    for (cases) |c| {
        for (0..fx.IDX_NH) |h| {
            const src_off = (h * 17) * fx.IDX_HD;
            const dst_off = (h * SE_N_Q) * fx.IDX_HD;
            @memcpy(
                q_t.hostSlice(u16).?[dst_off .. dst_off + SE_N_Q * fx.IDX_HD],
                c.q_head17[src_off .. src_off + SE_N_Q * fx.IDX_HD],
            );
        }
        @memcpy(pool_all.hostSlice(u16).?[0 .. SE_NB_HIST * fx.IDX_HD], c.k_tail[0 .. SE_NB_HIST * fx.IDX_HD]);

        var case_diffs: usize = 0;
        var case_own_diffs: usize = 0;
        var case_total: usize = 0;
        var diff_windows: usize = 0;

        var blk_start: usize = 0;
        while (blk_start < fx.IDX_TAIL_BLOCKS) : (blk_start += se_extra_s) {
            for (0..se_extra_s) |b| {
                for (0..SE_N_Q) |r| {
                    const vis = b * SE_N_Q + r;
                    for (0..fx.IDX_RATIO) |k| {
                        gids_sl[vis * fx.IDX_RATIO + k] = @intCast((blk_start + b) * fx.IDX_RATIO + k);
                    }
                }
            }
            @memcpy(inv_se.hostSlice(f32).?, fx.indexer.inv_ik_tail[blk_start .. blk_start + se_extra_s]);
            @memcpy(
                pool_all.hostSlice(u16).?[SE_NB_HIST * fx.IDX_HD .. SE_NB_TOT * fx.IDX_HD],
                c.k_tail[blk_start * fx.IDX_HD .. (blk_start + se_extra_s) * fx.IDX_HD],
            );
            @memset(out_ref.hostSlice(f32).?, 0.0);
            @memset(out_extra.hostSlice(f32).?, 0.0);
            @memset(out_extra_prod.hostSlice(f32).?, 0.0);

            {
                var cb = try ctx.beginCommandBuffer(true);
                var enc = try cb.beginCompute();
                _ = try qsa.verify_score_decode.encodeScoreDecode(ctx.dev, &ctx.pipelines, &enc, .{
                    .q = q_t,
                    .pool = pool_all,
                    .out = out_ref,
                });
                enc.end();
                _ = try cb.commitAndWait();
            }

            const win_abs_blk0: i32 = c.abs_blk0 + @as(i32, @intCast(blk_start * fx.IDX_RATIO));
            const se_p: qsa.graphs.ScoreDecodeExtraParams = .{
                .n_q = SE_N_Q,
                .nb_hist = SE_NB_HIST,
                .n_extra = SE_N_EXTRA,
                .ratio = fx.IDX_RATIO,
                .n_htail = fx.IDX_TAIL_LEN,
                .rope_dims = c.rope_dims,
                .abs_blk0 = win_abs_blk0,
                .rope_theta_bits = @bitCast(fx.ROPE_THETA),
                .eps_bits = @bitCast(fx.EPS),
                .norm_add = 1.0,
            };
            {
                var cb = try ctx.beginCommandBuffer(true);
                var enc = try cb.beginCompute();
                try enc.bindPipeline(se_ticket, se_pso);
                try ScoreExtraInvLaunch.bindTensors(&enc, se_tensors);
                try enc.setValue(qsa.graphs.ScoreDecodeExtraParams, &se_p, SE_PARAMS_SLOT);
                try enc.launchThreadgroups(se_ticket, .{ qsa.prep.ceilDiv(SE_NB_HIST, 16) + SE_N_EXTRA, 1, 1 }, .{ 256, 1, 1 });
                _ = try qsa.verify_score_decode.encodeScoreDecodeExtra(ctx.dev, &ctx.pipelines, &enc, .{
                    .q = q_t,
                    .pool = firstRows(pool_all, SE_NB_HIST),
                    .tail = tail_t,
                    .kraw = kraw_t,
                    .knorm = knorm_t,
                    .norm_add = 1.0,
                    .gids = gids_t,
                    .vflags = vflags_t,
                    .out = out_extra_prod,
                    .nb_hist = SE_NB_HIST,
                    .n_extra = SE_N_EXTRA,
                    .ratio = fx.IDX_RATIO,
                    .n_htail = fx.IDX_TAIL_LEN,
                    .rope_dims = c.rope_dims,
                    .abs_blk0 = win_abs_blk0,
                    .rope_theta = fx.ROPE_THETA,
                    .eps = fx.EPS,
                });
                enc.end();
                _ = try cb.commitAndWait();
            }

            const ref_s = out_ref.hostSlice(f32).?;
            const got_s = out_extra.hostSlice(f32).?;
            const prod_s = out_extra_prod.hostSlice(f32).?;
            var win_diffs: usize = 0;
            for (ref_s, got_s, prod_s) |a, b, d| {
                if (@as(u32, @bitCast(a)) != @as(u32, @bitCast(b))) win_diffs += 1;
                if (@as(u32, @bitCast(b)) != @as(u32, @bitCast(d))) case_own_diffs += 1;
            }
            if (win_diffs > 0) diff_windows += 1;
            case_diffs += win_diffs;
            case_total += got_s.len;
        }

        if (c.rope_dims == 0) {
            try std.testing.expectEqual(@as(usize, 0), case_diffs);
            std.debug.print(
                "[stock-rounding] PASS QsaScoreDecodeExtra {s} (128 blks) stock_inv 0-ULP; own_inv score diffs={d}/{d}\n",
                .{ c.label, case_own_diffs, case_total },
            );
        } else if (case_diffs > 0) {
            rot_failed = true;
            std.debug.print(
                "[stock-rounding] FAIL QsaScoreDecodeExtra {s} (128 blks) stock_inv: {d}/{d} score diffs ({d}/16 windows); own_inv score diffs={d}/{d}\n",
                .{ c.label, case_diffs, case_total, diff_windows, case_own_diffs, case_total },
            );
        } else {
            std.debug.print(
                "[stock-rounding] PASS QsaScoreDecodeExtra {s} (128 blks) stock_inv 0-ULP; own_inv score diffs={d}/{d}\n",
                .{ c.label, case_own_diffs, case_total },
            );
        }
    }
    try expectRotation(rot_failed);
}

// ── 6. Step E: HC prefill norm (no_write & write, stock inv 0-ULP + own-inv) ─

const HcNwInvArg = enum { h_in, norm_w, xn, stock_inv };
const HC_NW_INV_FN: [:0]const u8 = "qs_stockinv__hc_affine_q8g64_prefill_norm_noinj";
const HC_NW_ROOT = hc.graphs.graph_hc_affine_q8g64_prefill_norm_noinj.single;
const HC_NW_PARAMS_SLOT: u32 = hc.common.paramsSlot(HC_NW_ROOT);
const HC_NW_INV_SLOT: u32 = HC_NW_PARAMS_SLOT + 1;

fn hcNwInvElems(_: *const qs.op_contract.Facts(HcNwInvArg), m: u32) qs.op_contract.Error!std.EnumArray(HcNwInvArg, u64) {
    return .init(.{
        .h_in = @as(u64, m) * fx.K,
        .norm_w = fx.K,
        .xn = @as(u64, m) * fx.K,
        .stock_inv = @as(u64, m) * fx.HC,
    });
}

const HcNwInvLaunch = harness.RefLauncher(HcNwInvArg, u32, &.{HC_NW_INV_FN}, .init(.{
    .h_in = .{ .slot = hc.common.bufSlot(HC_NW_ROOT, "h_in"), .ro = true, .rank = 2, .dtype = .bfloat16, .metal_type = "bfloat" },
    .norm_w = .{ .slot = hc.common.bufSlot(HC_NW_ROOT, "norm_w"), .ro = true, .rank = 1, .dtype = .bfloat16, .metal_type = "bfloat" },
    .xn = .{ .slot = hc.common.bufSlot(HC_NW_ROOT, "xn"), .ro = false, .rank = 2, .dtype = .bfloat16, .metal_type = "bfloat" },
    .stock_inv = .{ .slot = HC_NW_INV_SLOT, .ro = true, .rank = 2, .dtype = .float32, .metal_type = "float" },
}), hcNwInvElems);

const HcWInvArg = enum { h_in, norm_w, prev_out, prev_inj, xn, h_next, stock_inv };
const HC_W_INV_FN: [:0]const u8 = "qs_stockinv__hc_affine_q8g64_prefill_norm_write_noinj";
const HC_W_ROOT = hc.graphs.graph_hc_affine_q8g64_prefill_norm_write_noinj.single;
const HC_W_PARAMS_SLOT: u32 = hc.common.paramsSlot(HC_W_ROOT);
const HC_W_INV_SLOT: u32 = HC_W_PARAMS_SLOT + 1;

fn hcWInvElems(_: *const qs.op_contract.Facts(HcWInvArg), m: u32) qs.op_contract.Error!std.EnumArray(HcWInvArg, u64) {
    return .init(.{
        .h_in = @as(u64, m) * fx.K,
        .norm_w = fx.K,
        .prev_out = @as(u64, m) * fx.H,
        .prev_inj = @as(u64, m) * fx.HC,
        .xn = @as(u64, m) * fx.K,
        .h_next = @as(u64, m) * fx.K,
        .stock_inv = @as(u64, m) * fx.HC,
    });
}

const HcWInvLaunch = harness.RefLauncher(HcWInvArg, u32, &.{HC_W_INV_FN}, .init(.{
    .h_in = .{ .slot = hc.common.bufSlot(HC_W_ROOT, "h_in"), .ro = true, .rank = 2, .dtype = .bfloat16, .metal_type = "bfloat" },
    .norm_w = .{ .slot = hc.common.bufSlot(HC_W_ROOT, "norm_w"), .ro = true, .rank = 1, .dtype = .bfloat16, .metal_type = "bfloat" },
    .prev_out = .{ .slot = hc.common.bufSlot(HC_W_ROOT, "prev_out"), .ro = true, .rank = 2, .dtype = .bfloat16, .metal_type = "bfloat" },
    .prev_inj = .{ .slot = hc.common.bufSlot(HC_W_ROOT, "prev_inj"), .ro = true, .rank = 2, .dtype = .bfloat16, .metal_type = "bfloat" },
    .xn = .{ .slot = hc.common.bufSlot(HC_W_ROOT, "xn"), .ro = false, .rank = 2, .dtype = .bfloat16, .metal_type = "bfloat" },
    .h_next = .{ .slot = hc.common.bufSlot(HC_W_ROOT, "h_next"), .ro = false, .rank = 2, .dtype = .bfloat16, .metal_type = "bfloat" },
    .stock_inv = .{ .slot = HC_W_INV_SLOT, .ro = true, .rank = 2, .dtype = .float32, .metal_type = "float" },
}), hcWInvElems);

test "gpu-oq4e-stock-rounding: HC prefill norm (Step E, rows 1..512, stock inv 0-ULP)" {
    const alloc = std.testing.allocator;
    var ctx = try qs.Context.init(alloc);
    defer ctx.deinit();
    if (ctx.dev.vt.kind != .metal) return error.SkipZigTest;

    var arena = try ctx.createArena(128 * 1024 * 1024);
    defer arena.deinit();

    const h_in = try arena.allocTensor(&.{ fx.ROWS, fx.K }, .bfloat16);
    const norm_w = try arena.allocTensor(&.{fx.K}, .bfloat16);
    const prev_out = try arena.allocTensor(&.{ fx.ROWS, fx.H }, .bfloat16);
    const prev_inj = try arena.allocTensor(&.{ fx.ROWS, fx.HC }, .bfloat16);
    const xn = try arena.allocTensor(&.{ fx.ROWS, fx.K }, .bfloat16);
    const xn_prod = try arena.allocTensor(&.{ fx.ROWS, fx.K }, .bfloat16);
    const h_next = try arena.allocTensor(&.{ fx.ROWS, fx.K }, .bfloat16);
    const h_next_prod = try arena.allocTensor(&.{ fx.ROWS, fx.K }, .bfloat16);
    const inv_fused_nw = try arena.allocTensor(&.{ fx.ROWS, fx.HC }, .float32);
    const inv_fused_w = try arena.allocTensor(&.{ fx.ROWS, fx.HC }, .float32);

    fx.hc.hIn(h_in.hostSlice(u16).?[0 .. fx.ROWS * fx.K]);
    fx.hc.normWDelta(norm_w.hostSlice(u16).?[0..fx.K]);
    fx.hc.prevOut(prev_out.hostSlice(u16).?[0 .. fx.ROWS * fx.H]);
    fx.hc.prevInj(prev_inj.hostSlice(u16).?[0 .. fx.ROWS * fx.HC]);
    @memcpy(inv_fused_nw.hostSlice(f32).?[0 .. fx.ROWS * fx.HC], fx.hc.inv_fused_nw);
    @memcpy(inv_fused_w.hostSlice(f32).?[0 .. fx.ROWS * fx.HC], fx.hc.inv_fused_w);

    // 1. CPU rounding-rule 0-ULP proof on SAMPLE_ROWS using recorded stock `inv`.
    {
        const hi_sl = h_in.hostSlice(u16).?;
        const nw_sl = norm_w.hostSlice(u16).?;
        var cpu_diffs: usize = 0;
        for (fx.SAMPLE_ROWS, 0..) |r, si| {
            const want_c = fx.hc.canonNwSample(si);
            const want_f = fx.hc.fusedNwSample(si);
            for (0..fx.HC) |s| {
                const inv_c = fx.hc.inv_canon_nw[r * fx.HC + s];
                const inv_f = fx.hc.inv_fused_nw[r * fx.HC + s];
                for (0..fx.H) |d| {
                    const col = s * fx.H + d;
                    const x = hi_sl[r * fx.K + col];
                    if (cpuStockNorm(x, inv_c, nw_sl[col], 1.0) != want_c[col]) cpu_diffs += 1;
                    if (cpuStockNorm(x, inv_f, nw_sl[col], 1.0) != want_f[col]) cpu_diffs += 1;
                }
            }
        }
        try std.testing.expectEqual(@as(usize, 0), cpu_diffs);
    }

    var inv_cache = qs.PipelineCache.init(alloc);
    defer inv_cache.deinit();

    // 2. noinj: GPU stock-`inv`-fed 0-ULP + unmodified production GPU own-`inv` check & counts.
    {
        const inv_msl = try injectStockInvMsl(
            alloc,
            fusion_gen.hc_affine_q8g64_prefill_norm_noinj_metal_msl,
            fusion_gen.hc_affine_q8g64_prefill_norm_noinj_metal_fn,
            HC_NW_INV_FN,
            "hc_affine_q8g64_prefill_norm_noinj",
            HC_NW_PARAMS_SLOT,
            HC_NW_INV_SLOT,
            "xn",
            "const float inv = partial[NSG];",
            "const float inv = b.qs__op_stock_inv[size_t(token) * 4u + size_t(h)];",
        );
        defer alloc.free(inv_msl);
        const inv_pso = try harness.compileRuntimeMslWithCache(
            ctx.dev,
            &inv_cache,
            inv_msl,
            HC_NW_INV_FN,
            fusion_gen.hc_affine_q8g64_prefill_norm_noinj_metal_math_mode,
            &.none,
        );

        var prod_row0_m1: [fx.K]u16 = undefined;
        for (fx.ROW_COUNTS, 0..) |m, row_idx| {
            const m_u: u32 = @intCast(m);
            @memset(xn.hostSlice(u16).?[0 .. m * fx.K], 0);
            @memset(xn_prod.hostSlice(u16).?[0 .. m * fx.K], 0);
            const tensors = HcNwInvLaunch.Tensors.init(.{
                .h_in = firstRows(h_in, m),
                .norm_w = norm_w,
                .xn = firstRows(xn, m),
                .stock_inv = firstRows(inv_fused_nw, m),
            });
            const ticket = try HcNwInvLaunch.ticketForTensors(tensors, m_u);
            const p: hc.graphs.HcAffineQ8G64PrefillNormParams = .{ .eps = fx.EPS, .norm_add = 1.0 };
            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            try enc.bindPipeline(ticket, inv_pso);
            try HcNwInvLaunch.bindTensors(&enc, tensors);
            try enc.setValue(hc.graphs.HcAffineQ8G64PrefillNormParams, &p, HC_NW_PARAMS_SLOT);
            try enc.launchThreadgroups(ticket, .{ m_u, 1, 1 }, .{ hc.affine_q8g64_prefill_norm.TG_THREADS, 1, 1 });
            _ = try hc.encodeHcAffineQ8G64PrefillNorm(ctx.dev, &ctx.pipelines, &enc, .{
                .h_in = firstRows(h_in, m),
                .norm_w = norm_w,
                .norm_add = 1.0,
                .xn = firstRows(xn_prod, m),
                .eps = fx.EPS,
            });
            enc.end();
            _ = try cb.commitAndWait();

            const inv_sl = xn.hostSlice(u16).?[0 .. m * fx.K];
            const prod_sl = xn_prod.hostSlice(u16).?[0 .. m * fx.K];
            try expectSha256("hc.prefill_norm.nw.stock_inv", m, inv_sl, fx.hc.fusedNwSha256(row_idx));
            // Production 512x4 also matches canonical `Qwen4ExpRMSNorm` 0-ULP!
            try expectSha256("hc.prefill_norm.nw.canon512x4", m, prod_sl, fx.hc.canonNwSha256(row_idx));

            const own_diffs = fx.differing(prod_sl, inv_sl);
            std.debug.print(
                "[stock-rounding] hc_nw own_inv(512x4) vs hc_fused(256x8) M={d}: {d}/{d} ({e:.4}) diffs\n",
                .{ m, own_diffs, inv_sl.len, @as(f64, @floatFromInt(own_diffs)) / @as(f64, @floatFromInt(inv_sl.len)) },
            );
            if (m == 1) {
                @memcpy(&prod_row0_m1, prod_sl);
            } else {
                try std.testing.expectEqualSlices(u16, &prod_row0_m1, prod_sl[0..fx.K]);
            }
        }
    }

    // 3. write_noinj: GPU stock-`inv`-fed 0-ULP + unmodified production GPU own-`inv` check & counts.
    {
        const inv_msl = try injectStockInvMsl(
            alloc,
            fusion_gen.hc_affine_q8g64_prefill_norm_write_noinj_metal_msl,
            fusion_gen.hc_affine_q8g64_prefill_norm_write_noinj_metal_fn,
            HC_W_INV_FN,
            "hc_affine_q8g64_prefill_norm_write_noinj",
            HC_W_PARAMS_SLOT,
            HC_W_INV_SLOT,
            "h_next",
            "const float inv = partial[NSG];",
            "const float inv = b.qs__op_stock_inv[size_t(token) * 4u + size_t(h)];",
        );
        defer alloc.free(inv_msl);
        const inv_pso = try harness.compileRuntimeMslWithCache(
            ctx.dev,
            &inv_cache,
            inv_msl,
            HC_W_INV_FN,
            fusion_gen.hc_affine_q8g64_prefill_norm_write_noinj_metal_math_mode,
            &.none,
        );

        var prod_w_row0_m1: [fx.K]u16 = undefined;
        for (fx.ROW_COUNTS, 0..) |m, row_idx| {
            const m_u: u32 = @intCast(m);
            @memset(xn.hostSlice(u16).?[0 .. m * fx.K], 0);
            @memset(h_next.hostSlice(u16).?[0 .. m * fx.K], 0);
            @memset(xn_prod.hostSlice(u16).?[0 .. m * fx.K], 0);
            @memset(h_next_prod.hostSlice(u16).?[0 .. m * fx.K], 0);
            const tensors = HcWInvLaunch.Tensors.init(.{
                .h_in = firstRows(h_in, m),
                .norm_w = norm_w,
                .prev_out = firstRows(prev_out, m),
                .prev_inj = firstRows(prev_inj, m),
                .xn = firstRows(xn, m),
                .h_next = firstRows(h_next, m),
                .stock_inv = firstRows(inv_fused_w, m),
            });
            const ticket = try HcWInvLaunch.ticketForTensors(tensors, m_u);
            const p: hc.graphs.HcAffineQ8G64PrefillNormParams = .{ .eps = fx.EPS, .norm_add = 1.0 };
            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            try enc.bindPipeline(ticket, inv_pso);
            try HcWInvLaunch.bindTensors(&enc, tensors);
            try enc.setValue(hc.graphs.HcAffineQ8G64PrefillNormParams, &p, HC_W_PARAMS_SLOT);
            try enc.launchThreadgroups(ticket, .{ m_u, 1, 1 }, .{ hc.affine_q8g64_prefill_norm.TG_THREADS, 1, 1 });
            _ = try hc.encodeHcAffineQ8G64PrefillNorm(ctx.dev, &ctx.pipelines, &enc, .{
                .h_in = firstRows(h_in, m),
                .norm_w = norm_w,
                .norm_add = 1.0,
                .prev_out = firstRows(prev_out, m),
                .prev_inj = firstRows(prev_inj, m),
                .xn = firstRows(xn_prod, m),
                .h_next = firstRows(h_next_prod, m),
                .eps = fx.EPS,
            });
            enc.end();
            _ = try cb.commitAndWait();

            const inv_w_sl = xn.hostSlice(u16).?[0 .. m * fx.K];
            const prod_w_sl = xn_prod.hostSlice(u16).?[0 .. m * fx.K];
            try expectSha256("hc.prefill_norm.w.h_next", m, h_next.hostSlice(u16).?[0 .. m * fx.K], fx.hc.hNextSha256(row_idx));
            try expectSha256("hc.prefill_norm.w.prod_h_next", m, h_next_prod.hostSlice(u16).?[0 .. m * fx.K], fx.hc.hNextSha256(row_idx));
            try expectSha256("hc.prefill_norm.w.stock_inv", m, inv_w_sl, fx.hc.fusedWSha256(row_idx));
            try expectSha256("hc.prefill_norm.w.canon512x4", m, prod_w_sl, fx.hc.canonWSha256(row_idx));

            const own_w_diffs = fx.differing(prod_w_sl, inv_w_sl);
            std.debug.print(
                "[stock-rounding] hc_w own_inv(512x4) vs hc_fused(256x8) M={d}: {d}/{d} ({e:.4}) diffs\n",
                .{ m, own_w_diffs, inv_w_sl.len, @as(f64, @floatFromInt(own_w_diffs)) / @as(f64, @floatFromInt(inv_w_sl.len)) },
            );
            if (m == 1) {
                @memcpy(&prod_w_row0_m1, prod_w_sl);
            } else {
                try std.testing.expectEqualSlices(u16, &prod_w_row0_m1, prod_w_sl[0..fx.K]);
            }
        }
    }
}

// The kernel of the short steps computes `inv` in the order of stock's fused kernel. The test above feeds the same
// `inv` to the prefill kernel, so both are held to one reference across the border at 16 rows.
test "gpu-oq4e-stock-rounding: HC decode norm (Step E, rows 1..16) has the bits of stock's fused norm" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    if (ctx.dev.vt.kind != .metal) return error.SkipZigTest;
    var arena = try ctx.createArena(32 * 1024 * 1024);
    defer arena.deinit();

    const h_in = try arena.allocTensor(&.{ fx.ROWS, fx.K }, .bfloat16);
    const norm_w = try arena.allocTensor(&.{fx.K}, .bfloat16);
    const prev_out = try arena.allocTensor(&.{ fx.ROWS, fx.H }, .bfloat16);
    const prev_inj = try arena.allocTensor(&.{ fx.ROWS, fx.HC }, .bfloat16);
    fx.hc.hIn(h_in.hostSlice(u16).?[0 .. fx.ROWS * fx.K]);
    fx.hc.normWDelta(norm_w.hostSlice(u16).?[0..fx.K]);
    fx.hc.prevOut(prev_out.hostSlice(u16).?[0 .. fx.ROWS * fx.H]);
    fx.hc.prevInj(prev_inj.hostSlice(u16).?[0 .. fx.ROWS * fx.HC]);

    const max_m = hc.graphs.AFFINE_Q8G64_MAX_M;
    const down_w = try arena.allocTensor(&.{ 256, 2048 }, .uint32);
    const down_s = try arena.allocTensor(&.{ 256, 128 }, .bfloat16);
    const down_b = try arena.allocTensor(&.{ 256, 128 }, .bfloat16);
    @memset(down_w.hostSlice(u32).?, 0);
    @memset(down_s.hostSlice(u16).?, 0);
    @memset(down_b.hostSlice(u16).?, 0);
    const down_part = try arena.allocTensor(&.{ max_m, fx.HC, hc.graphs.AFFINE_Q8G64_PARTS_COLS }, .float32);
    const xn = try arena.allocTensor(&.{ max_m, fx.K }, .bfloat16);
    const h_next = try arena.allocTensor(&.{ max_m, fx.K }, .bfloat16);

    for (fx.ROW_COUNTS, 0..) |m, row_idx| {
        if (m > max_m) break;
        for ([_]bool{ false, true }) |write| {
            @memset(xn.hostSlice(u16).?, 0);
            @memset(h_next.hostSlice(u16).?, 0);
            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            _ = try hc.encodeHcL1Unified(ctx.dev, &ctx.pipelines, &enc, .{
                .quant = .q8g64,
                .h_in = firstRows(h_in, m),
                .norm_w = norm_w,
                .norm_add = 1.0,
                .down_w = down_w,
                .down_s = down_s,
                .down_b = down_b,
                .prev_out = if (write) firstRows(prev_out, m) else null,
                .prev_inj = if (write) firstRows(prev_inj, m) else null,
                .h_next = if (write) firstRows(h_next, m) else null,
                .n4_out = firstRows(xn, m),
                .down_part = firstRows(down_part, m),
                .eps = fx.EPS,
            });
            enc.end();
            _ = try cb.commitAndWait();

            const got = xn.hostSlice(u16).?[0 .. m * fx.K];
            if (write) {
                try expectSha256("hc.decode_norm.w.h_next", m, h_next.hostSlice(u16).?[0 .. m * fx.K], fx.hc.hNextSha256(row_idx));
                try expectSha256("hc.decode_norm.w", m, got, fx.hc.fusedWSha256(row_idx));
            } else {
                try expectSha256("hc.decode_norm.nw", m, got, fx.hc.fusedNwSha256(row_idx));
            }
        }
    }
    std.debug.print("[stock-rounding] PASS HcL1Unified norm 0-ULP across M=1..16\n", .{});
}

// ── 7. Step F: GDN output gate BF16 ──────────────────────────────────────────

test "gpu-oq4e-stock-rounding: GDN output gate BF16 (Step F, rows 1..512)" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    if (ctx.dev.vt.kind != .metal) return error.SkipZigTest;

    var arena = try ctx.createArena(96 * 1024 * 1024);
    defer arena.deinit();

    const row_dim = fx.GDN_HV * fx.GDN_DV;
    const z_stride = 12288;
    const z_off = 8192;
    const y_in = try arena.allocTensor(&.{ fx.ROWS, fx.GDN_HV, fx.GDN_DV }, .bfloat16);
    const z_in = try arena.allocTensor(&.{ fx.ROWS, fx.GDN_HV, fx.GDN_DV }, .bfloat16);
    const z_joined = try arena.allocTensor(&.{ fx.ROWS, z_stride }, .bfloat16);
    const norm_w = try arena.allocTensor(&.{fx.GDN_DV}, .bfloat16);
    const y_out = try arena.allocTensor(&.{ fx.ROWS, fx.GDN_HV, fx.GDN_DV }, .bfloat16);
    const y_out_strided = try arena.allocTensor(&.{ fx.ROWS, fx.GDN_HV, fx.GDN_DV }, .bfloat16);

    fx.gdn.yIn(y_in.hostSlice(u16).?[0 .. fx.ROWS * row_dim]);
    fx.gdn.zIn(z_in.hostSlice(u16).?[0 .. fx.ROWS * row_dim]);
    fx.gdn.normW(norm_w.hostSlice(u16).?[0..fx.GDN_DV]);

    @memset(z_joined.hostSlice(u16).?, 0x3C00);
    const z_sl = z_in.hostSlice(u16).?;
    const zj_sl = z_joined.hostSlice(u16).?;
    for (0..fx.ROWS) |r| {
        @memcpy(zj_sl[r * z_stride + z_off .. r * z_stride + z_off + row_dim], z_sl[r * row_dim .. (r + 1) * row_dim]);
    }

    var row0_m1: [row_dim]u16 = undefined;
    for (fx.ROW_COUNTS, 0..) |m, row_idx| {
        @memset(y_out.hostSlice(u16).?[0 .. m * row_dim], 0);
        @memset(y_out_strided.hostSlice(u16).?[0 .. m * row_dim], 0);
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        _ = try gdn.encodeNormGateUnifiedBf16(ctx.dev, &ctx.pipelines, &enc, .{
            .y_in = firstRows(y_in, m),
            .z_buf = firstRows(z_in, m),
            .norm_w = norm_w,
            .y_out = firstRows(y_out, m),
            .z_off = 0,
            .eps = fx.EPS,
        });
        _ = try gdn.encodeNormGateUnifiedBf16(ctx.dev, &ctx.pipelines, &enc, .{
            .y_in = firstRows(y_in, m),
            .z_buf = firstRows(z_joined, m),
            .norm_w = norm_w,
            .y_out = firstRows(y_out_strided, m),
            .z_off = z_off,
            .eps = fx.EPS,
        });
        enc.end();
        _ = try cb.commitAndWait();

        const out_sl = y_out.hostSlice(u16).?[0 .. m * row_dim];
        const str_sl = y_out_strided.hostSlice(u16).?[0 .. m * row_dim];
        if (m == 1) {
            @memcpy(&row0_m1, out_sl);
        } else {
            try std.testing.expectEqualSlices(u16, &row0_m1, out_sl[0..row_dim]);
        }
        try expectSha256("gdn.norm_gate_bf16.contig", m, out_sl, fx.gdn.outSha256(row_idx));
        try expectSha256("gdn.norm_gate_bf16.strided", m, str_sl, fx.gdn.outSha256(row_idx));
    }
    std.debug.print("[stock-rounding] PASS GdnNormGateUnified BF16 0-ULP (contig & strided) across M=1..512\n", .{});
}
