// SPDX-License-Identifier: Apache-2.0
//! Stock MLX 0.33.0 / oMLX `5c302a1f` 0-ULP bit-exact parity gate for `qwen4#146`
//! stock-rounding changes across rows `{1, 2, 8, 16, 17, 64, 65, 512}`:
//!   1. Fixture inputs checksum (SplitMix64 mirror proof).
//!   2. Exhaustive 65,536-entry GPU BF16 sigmoid tables (`sigtab_f32_once`, `sigtab_bf16_steps`).
//!   3. PLE gate + 3 norms (`PleGateNormJoinedCore` RED on main; `PleGateNormStockCore` 0-ULP).
//!   4. Full-attention Q/K norm + MRoPE + gate sigmoid (`AttnOq4ePrepQkCore`, `pos` starts
//!      `65`, odd `18431`, and near `2^20` crossing `1048576`).
//!   5. Index Q (`QsaPrepIdxQCore`) and Index K (`QsaPoolKPrepWithTailCore`,
//!      `QsaScoreDecodeCore` extra blocks): stock-`inv`-fed exact production MSL 0-ULP +
//!      unmodified production own-`inv` diff report and row-invariance.
//!   6. HC prefill norm (`HcAffineQ8G64PrefillNormCore`, `no_write` & `write`):
//!      stock-`inv`-fed exact production MSL 0-ULP + unmodified own-`inv` diff report & row-invariance.
//!   7. GDN output gate (`GdnNormGateUnifiedCore` BF16, contiguous & strided `z`).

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
    const out = try alloc.alloc(u8, src.len + count * replacement.len - count * needle.len);
    _ = std.mem.replace(u8, src, needle, replacement, out);
    return out;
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

    // 1. Add `const device float* qs__op_stock_inv;` to `struct Bindings`.
    const bind_needle = try std.fmt.allocPrint(alloc, " qs__op_{s};\n}};", .{last_buf_name});
    defer alloc.free(bind_needle);
    const bind_repl = try std.fmt.allocPrint(alloc, " qs__op_{s};\n    const device float* qs__op_stock_inv;\n}};", .{last_buf_name});
    defer alloc.free(bind_repl);
    const m2 = try replaceOnceAlloc(alloc, m1, bind_needle, bind_repl);
    defer alloc.free(m2);

    // 2. Add `QS_BUF_IN(float, qs__op_stock_inv, <inv_slot>), \` to `QS_ARGS__<rid>__metal`.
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

    // 3. Append `, qs__op_stock_inv` to `Bindings qs__b = { ..., qs__op_<last> };`.
    const init_needle = try std.fmt.allocPrint(alloc, "qs__op_{s} }};", .{last_buf_name});
    defer alloc.free(init_needle);
    const init_repl = try std.fmt.allocPrint(alloc, "qs__op_{s}, qs__op_stock_inv }};", .{last_buf_name});
    defer alloc.free(init_repl);
    const m4 = try replaceOnceAlloc(alloc, m3, init_needle, init_repl);
    defer alloc.free(m4);

    // 4. Replace only the single `inv` calculation line with reading `qs__op_stock_inv`.
    return replaceOnceAlloc(alloc, m4, inv_needle, inv_repl);
}

fn expectSha256(label: []const u8, m: usize, got: []const u16, want_sha: *const [32]u8) !void {
    const got_sha = fx.sha256U16(got);
    if (!std.mem.eql(u8, &got_sha, want_sha)) {
        const got_hex = std.fmt.bytesToHex(got_sha, .lower);
        const want_hex = std.fmt.bytesToHex(want_sha.*, .lower);
        std.debug.print(
            "[stock-rounding] FAIL {s} (M={d}): sha256 mismatch (got {s}, want {s})\n",
            .{ label, m, got_hex, want_hex },
        );
        return error.StockRoundingMismatch;
    }
}

// ── 1. Fixture checksum ──────────────────────────────────────────────────────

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
    // PLE inputs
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
    // Attn inputs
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
    // Indexer inputs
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
    // HC inputs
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
    // GDN inputs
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
    nax_bf16.sigtab_gates.buildSigtabHostBf16(steps_tab);

    // 1. Verify existing MLX step-by-step table matches GPU-recorded `mx.sigmoid(x)` on all non-NaN entries.
    var steps_diffs: usize = 0;
    var steps_printed: usize = 0;
    for (0..fx.SIGTAB_LEN) |raw| {
        const bits: u16 = @intCast(raw);
        if ((bits & 0x7FFF) > 0x7F80) continue; // NaN payload rule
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

    // 2. Compare our HC sigmoid table against GPU-recorded stock HC `bfloat(1/(1+metal::exp(-x)))`.
    //    On origin/main (before Step E adds `buildSigtabOnceHostBf16`), comparing `steps_tab`
    //    against `fx.sigtab.f32_once` is RED (~1,089 non-NaN diffs).
    var hc_diffs: usize = 0;
    for (0..fx.SIGTAB_LEN) |raw| {
        const bits: u16 = @intCast(raw);
        if ((bits & 0x7FFF) > 0x7F80) continue;
        if (steps_tab[raw] != fx.sigtab.f32_once[raw]) hc_diffs += 1;
    }
    if (hc_diffs > 0) {
        std.debug.print("[stock-rounding] FAIL sigtab_f32_once: {d}/65536 non-NaN entries differ from GPU stock\n", .{hc_diffs});
    }
    try std.testing.expectEqual(@as(usize, 0), steps_diffs);
    try std.testing.expectEqual(@as(usize, 0), hc_diffs);
}

// ── 3. Step B: PLE gate + 3 norms ────────────────────────────────────────────

test "gpu-oq4e-stock-rounding: PLE gate and 3 norms (Step B, rows 1..512)" {
    var ctx = try qs.Context.init(std.testing.allocator, .{});
    defer ctx.deinit();
    if (ctx.dev.vt.kind != .metal) return;

    var arena = try ctx.createArena(64 * 1024 * 1024);
    defer arena.deinit();

    const key = try arena.allocTensor(&.{ fx.ROWS, fx.K }, .bfloat16);
    const val = try arena.allocTensor(&.{ fx.ROWS, fx.H }, .bfloat16);
    const stream_in = try arena.allocTensor(&.{ fx.ROWS, fx.K }, .bfloat16);
    const j_out = try arena.allocTensor(&.{ fx.ROWS, fx.K + fx.H }, .bfloat16);
    const nk = try arena.allocTensor(&.{fx.K}, .bfloat16);
    const nq = try arena.allocTensor(&.{fx.K}, .bfloat16);
    const nc = try arena.allocTensor(&.{fx.K}, .bfloat16);
    const gv = try arena.allocTensor(&.{ fx.ROWS, fx.K }, .bfloat16);
    const gvn = try arena.allocTensor(&.{ fx.ROWS, fx.K }, .bfloat16);

    fx.ple.key(key.hostSlice(u16).?[0 .. fx.ROWS * fx.K]);
    fx.ple.value(val.hostSlice(u16).?[0 .. fx.ROWS * fx.H]);
    fx.ple.streamIn(stream_in.hostSlice(u16).?[0 .. fx.ROWS * fx.K]);

    // Pack joined `[key, value]` and pre-rounded `1 + w` for today's `PleGateNormJoinedCore` (RED on main!).
    const k_sl = key.hostSlice(u16).?;
    const v_sl = val.hostSlice(u16).?;
    const j_sl = j_out.hostSlice(u16).?;
    for (0..fx.ROWS) |r| {
        @memcpy(j_sl[r * (fx.K + fx.H) .. r * (fx.K + fx.H) + fx.K], k_sl[r * fx.K .. (r + 1) * fx.K]);
        @memcpy(j_sl[r * (fx.K + fx.H) + fx.K .. (r + 1) * (fx.K + fx.H)], v_sl[r * fx.H .. (r + 1) * fx.H]);
    }
    var delta: [fx.K]u16 = undefined;
    fx.ple.normKeyDelta(&delta);
    fx.roundedPlusOne(&delta, nk.hostSlice(u16).?[0..fx.K]);
    fx.ple.normQueryDelta(&delta);
    fx.roundedPlusOne(&delta, nq.hostSlice(u16).?[0..fx.K]);
    fx.ple.normConvDelta(&delta);
    fx.roundedPlusOne(&delta, nc.hostSlice(u16).?[0..fx.K]);

    for (fx.ROW_COUNTS, 0..) |m, idx| {
        @memset(gv.hostSlice(u16).?[0 .. m * fx.K], 0);
        @memset(gvn.hostSlice(u16).?[0 .. m * fx.K], 0);
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        _ = try hc.ple.encodePleGateNormJoined(ctx.dev, &ctx.pipelines, &enc, .{
            .j_out = firstRows(j_out, m),
            .stream_in = firstRows(stream_in, m),
            .norm_key = nk,
            .norm_query = nq,
            .norm_conv = nc,
            .gv = firstRows(gv, m),
            .gvn = firstRows(gvn, m),
            .eps = fx.EPS,
        });
        enc.end();
        _ = try cb.commitAndWait();

        try expectSha256("ple.gv", m, gv.hostSlice(u16).?[0 .. m * fx.K], fx.ple.gvSha256(idx));
        try expectSha256("ple.gvn", m, gvn.hostSlice(u16).?[0 .. m * fx.K], fx.ple.gvnSha256(idx));
    }
}

// ── 4. Step C: Q and K norm + RoPE (pos 65, 18431, near 2^20) ────────────────

test "gpu-oq4e-stock-rounding: Q and K norm + RoPE (Step C, rows 1..512, pos 65 / 18431 / 2^20)" {
    var ctx = try qs.Context.init(std.testing.allocator, .{});
    defer ctx.deinit();
    if (ctx.dev.vt.kind != .metal) return;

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

            try expectSha256("attn.queries", m, queries.hostSlice(u16).?[0 .. fx.ATTN_HQ * m * fx.ATTN_HD], fx.attn.queriesSha256(pos_idx, row_idx));
            try expectSha256("attn.keys", m, kv_k.hostSlice(u16).?[0 .. fx.ATTN_HKV * m * fx.ATTN_HD], fx.attn.keysSha256(pos_idx, row_idx));
            if (pos_idx == 0) {
                try expectSha256("attn.gate_sig", m, gate_sig.hostSlice(u16).?[0 .. m * fx.ATTN_HQ * fx.ATTN_HD], fx.attn.gateSigSha256(row_idx));
            }
        }
    }
}

// ── 5. Step D: Index Q & Index K (stock inv fed 0-ULP + own-inv report) ──────

const IdxQInvArg = enum { qk, q_norm, pos, out, stock_inv };
const IDXQ_INV_FN: [:0]const u8 = "qs_stockinv__qsa_prep_idx_q_bf16";
const IDXQ_ROOT = qsa.graphs.graph_qsa_prep_idx_q_bf16.single;
const IDXQ_PARAMS_SLOT: u32 = comptime qsa.prep.paramsSlot(IDXQ_ROOT);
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
    .qk = .{ .slot = comptime qsa.prep.bufSlot(IDXQ_ROOT, "qk"), .ro = true, .rank = 3, .dtype = .bfloat16, .metal_type = "bfloat" },
    .q_norm = .{ .slot = comptime qsa.prep.bufSlot(IDXQ_ROOT, "q_norm"), .ro = true, .rank = 1, .dtype = .bfloat16, .metal_type = "bfloat" },
    .pos = .{ .slot = comptime qsa.prep.bufSlot(IDXQ_ROOT, "pos"), .ro = true, .rank = 1, .dtype = .int32, .metal_type = "int" },
    .out = .{ .slot = comptime qsa.prep.bufSlot(IDXQ_ROOT, "out"), .ro = false, .rank = 4, .dtype = .bfloat16, .metal_type = "bfloat" },
    .stock_inv = .{ .slot = IDXQ_INV_SLOT, .ro = true, .rank = 2, .dtype = .float32, .metal_type = "float" },
}), idxQInvElems);

const IdxKInvArg = enum { raw_tail, k_raw, norm_w, k_pool, stock_inv };
const IDXK_INV_FN: [:0]const u8 = "qs_stockinv__qsa_pool_k_prep_with_tail_bf16";
const IDXK_ROOT = qsa.unified_graphs.graph_qsa_pool_k_prep_with_tail_bf16.single;
const IDXK_PARAMS_SLOT: u32 = comptime qsa.prep.paramsSlot(IDXK_ROOT);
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
    .raw_tail = .{ .slot = comptime qsa.prep.bufSlot(IDXK_ROOT, "raw_tail"), .ro = false, .rank = 2, .dtype = .bfloat16, .metal_type = "bfloat" },
    .k_raw = .{ .slot = comptime qsa.prep.bufSlot(IDXK_ROOT, "k_raw"), .ro = true, .rank = 2, .dtype = .bfloat16, .metal_type = "bfloat" },
    .norm_w = .{ .slot = comptime qsa.prep.bufSlot(IDXK_ROOT, "norm_w"), .ro = true, .rank = 1, .dtype = .bfloat16, .metal_type = "bfloat" },
    .k_pool = .{ .slot = comptime qsa.prep.bufSlot(IDXK_ROOT, "k_pool"), .ro = false, .rank = 2, .dtype = .bfloat16, .metal_type = "bfloat" },
    .stock_inv = .{ .slot = IDXK_INV_SLOT, .ro = true, .rank = 1, .dtype = .float32, .metal_type = "float" },
}), idxKInvElems);

test "gpu-oq4e-stock-rounding: Index Q and Index K norm (Step D, rows 1..512, stock inv 0-ULP)" {
    const alloc = std.testing.allocator;
    var ctx = try qs.Context.init(alloc, .{});
    defer ctx.deinit();
    if (ctx.dev.vt.kind != .metal) return;

    var arena = try ctx.createArena(64 * 1024 * 1024);
    defer arena.deinit();

    // ── Index Q (`QsaPrepIdxQ`) ──────────────────────────────────────────────
    {
        const qk = try arena.allocTensor(&.{ 1, fx.ROWS, fx.IDX_C }, .bfloat16);
        const q_norm = try arena.allocTensor(&.{fx.IDX_HD}, .bfloat16);
        const pos = try arena.allocTensor(&.{1}, .int32);
        const inv_iq = try arena.allocTensor(&.{ fx.ROWS, fx.IDX_NH }, .float32);

        fx.indexer.qk(qk.hostSlice(u16).?[0 .. fx.ROWS * fx.IDX_C]);
        var qn_delta: [fx.IDX_HD]u16 = undefined;
        fx.indexer.idxQNormDelta(&qn_delta);
        // On origin/main, QsaPrepIdxQ takes pre-rounded `1 + w` (RED vs stock!).
        fx.roundedPlusOne(&qn_delta, q_norm.hostSlice(u16).?[0..fx.IDX_HD]);
        pos.hostSlice(i32).?[0] = 0;
        @memcpy(inv_iq.hostSlice(f32).?[0 .. fx.ROWS * fx.IDX_NH], fx.indexer.inv_iq);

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

        for (fx.ROW_COUNTS, 0..) |m, row_idx| {
            const m_u: u32 = @intCast(m);
            const m_i: i32 = @intCast(m);
            const out_inv = try arena.allocTensor(&.{ 1, fx.IDX_NH, m_i, fx.IDX_HD }, .bfloat16);
            @memset(out_inv.hostSlice(u16).?, 0);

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
                .offset = 0,
                .qk_s1 = fx.IDX_C,
                .qk_s2 = 1,
                .pos_s0 = 1,
            };
            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            try enc.bindPipeline(ticket, inv_pso);
            try IdxQInvLaunch.bindTensors(&enc, tensors);
            try enc.setValue(qsa.graphs.PrepIdxQParams, &p, IDXQ_PARAMS_SLOT);
            try enc.launchThreadgroups(ticket, .{ m_u, 1, 1 }, .{ 128, 1, 1 });
            enc.end();
            _ = try cb.commitAndWait();

            try expectSha256("idx_q.stock_inv.off0", m, out_inv.hostSlice(u16).?[0 .. fx.IDX_NH * m * fx.IDX_HD], fx.indexer.iqRot0Sha256(row_idx));
        }
    }

    // ── Index K (`QsaPoolKPrepWithTail`, t_len=3 + 512-blk pool) ─────────────
    {
        const raw_tail = try arena.allocTensor(&.{ fx.IDX_RATIO, fx.IDX_HD }, .bfloat16);
        const k_raw = try arena.allocTensor(&.{ fx.ROWS, fx.IDX_HD }, .bfloat16);
        const k_blks = try arena.allocTensor(&.{ fx.IDX_BLK_COUNT * fx.IDX_RATIO, fx.IDX_HD }, .bfloat16);
        const norm_w = try arena.allocTensor(&.{fx.IDX_HD}, .bfloat16);
        const k_pool_tail = try arena.allocTensor(&.{ fx.IDX_TAIL_BLOCKS, fx.IDX_HD }, .bfloat16);
        const k_pool_blks = try arena.allocTensor(&.{ fx.IDX_BLK_COUNT, fx.IDX_HD }, .bfloat16);
        const inv_tail = try arena.allocTensor(&.{fx.IDX_TAIL_BLOCKS}, .float32);
        const inv_blks = try arena.allocTensor(&.{fx.IDX_BLK_COUNT}, .float32);

        fx.indexer.kRaw(k_raw.hostSlice(u16).?[0 .. fx.ROWS * fx.IDX_HD]);
        fx.indexer.kBlksRaw(k_blks.hostSlice(u16).?[0 .. fx.IDX_BLK_COUNT * fx.IDX_RATIO * fx.IDX_HD]);
        var kn_delta: [fx.IDX_HD]u16 = undefined;
        fx.indexer.idxKNormDelta(&kn_delta);
        fx.roundedPlusOne(&kn_delta, norm_w.hostSlice(u16).?[0..fx.IDX_HD]);
        @memcpy(inv_tail.hostSlice(f32).?[0..fx.IDX_TAIL_BLOCKS], fx.indexer.inv_ik_tail);
        @memcpy(inv_blks.hostSlice(f32).?[0..fx.IDX_BLK_COUNT], fx.indexer.inv_ik_blks);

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

        // Test t_len=3 + k_commit in ROW_COUNTS (rope_dims=0 isolates pure norm 0-ULP).
        for (fx.ROW_COUNTS) |m| {
            @memset(raw_tail.hostSlice(u16).?, 0);
            fx.indexer.rawTail(raw_tail.hostSlice(u16).?[0 .. fx.IDX_TAIL_LEN * fx.IDX_HD]);
            const total = fx.IDX_TAIL_LEN + m;
            const nb: u32 = @intCast(total / fx.IDX_RATIO);
            const rem: u32 = @intCast(total - nb * fx.IDX_RATIO);
            @memset(k_pool_tail.hostSlice(u16).?[0 .. nb * fx.IDX_HD], 0);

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
            };
            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            try enc.bindPipeline(ticket, inv_pso_norm);
            try IdxKInvLaunch.bindTensors(&enc, tensors);
            try enc.setValue(qsa.unified_graphs.PoolKPrepWithTailParams, &p, IDXK_PARAMS_SLOT);
            try enc.launchThreadgroups(ticket, .{ nb, 1, 1 }, .{ 32, 1, 1 });
            enc.end();
            _ = try cb.commitAndWait();

            const diffs = fx.differing(
                k_pool_tail.hostSlice(u16).?[0 .. nb * fx.IDX_HD],
                fx.indexer.ik_tail_normed[0 .. nb * fx.IDX_HD],
            );
            if (diffs > 0) {
                std.debug.print("[stock-rounding] FAIL idx_k.tail.stock_inv (M={d}, nb={d}): {d}/{d} diffs\n", .{ m, nb, diffs, nb * fx.IDX_HD });
            }
            try std.testing.expectEqual(@as(usize, 0), diffs);
        }

        // Test 512-block pool (t_len=0, nb in ROW_COUNTS).
        for (fx.ROW_COUNTS, 0..) |nb_s, row_idx| {
            const nb: u32 = @intCast(nb_s);
            const kc: u32 = nb * fx.IDX_RATIO;
            @memset(k_pool_blks.hostSlice(u16).?[0 .. nb_s * fx.IDX_HD], 0);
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
            };
            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            try enc.bindPipeline(ticket, inv_pso_norm);
            try IdxKInvLaunch.bindTensors(&enc, tensors);
            try enc.setValue(qsa.unified_graphs.PoolKPrepWithTailParams, &p, IDXK_PARAMS_SLOT);
            try enc.launchThreadgroups(ticket, .{ nb, 1, 1 }, .{ 32, 1, 1 });
            enc.end();
            _ = try cb.commitAndWait();

            try expectSha256("idx_k.blks.stock_inv", nb_s, k_pool_blks.hostSlice(u16).?[0 .. nb_s * fx.IDX_HD], fx.indexer.ikBlksNormedSha256(row_idx));
        }
    }

    // ── Index K extra blocks (`QsaScoreDecodeExtra`, Point 3) ────────────────
    {
        const ScoreExtraInvArg = enum { q, pool, tail, kraw, knorm, gids, vflags, out, stock_inv };
        const SCORE_EXTRA_INV_FN: [:0]const u8 = "qs_stockinv__qsa_score_decode_extra_bf16";
        const SE_ROOT = qsa.graphs.graph_qsa_score_decode_extra_bf16.single;
        const SE_PARAMS_SLOT: u32 = comptime qsa.prep.paramsSlot(SE_ROOT);
        const SE_INV_SLOT: u32 = SE_PARAMS_SLOT + 1;
        const SE_N_Q: u32 = 8;
        const SE_NB_HIST: u32 = 4;
        const SE_N_EXTRA: u32 = 4;
        const SE_NB_TOT: u32 = SE_NB_HIST + SE_N_EXTRA;

        const SeElems = struct {
            fn f(_: *const qs.op_contract.Facts(ScoreExtraInvArg), _: void) qs.op_contract.Error!std.EnumArray(ScoreExtraInvArg, u64) {
                return .init(.{
                    .q = SE_N_Q * fx.IDX_NH * fx.IDX_HD,
                    .pool = SE_NB_HIST * fx.IDX_HD,
                    .tail = fx.IDX_RATIO * fx.IDX_HD,
                    .kraw = (SE_N_EXTRA * fx.IDX_RATIO) * fx.IDX_HD,
                    .knorm = fx.IDX_HD,
                    .gids = SE_N_EXTRA * SE_N_Q * fx.IDX_RATIO,
                    .vflags = SE_N_EXTRA * SE_N_Q,
                    .out = SE_N_Q * SE_NB_TOT,
                    .stock_inv = SE_N_EXTRA,
                });
            }
        };
        const ScoreExtraInvLaunch = harness.RefLauncher(ScoreExtraInvArg, void, &.{SCORE_EXTRA_INV_FN}, .init(.{
            .q = .{ .slot = comptime qsa.prep.bufSlot(SE_ROOT, "q"), .ro = true, .rank = 4, .dtype = .bfloat16, .metal_type = "bfloat" },
            .pool = .{ .slot = comptime qsa.prep.bufSlot(SE_ROOT, "pool"), .ro = true, .rank = 2, .dtype = .bfloat16, .metal_type = "bfloat" },
            .tail = .{ .slot = comptime qsa.prep.bufSlot(SE_ROOT, "tail"), .ro = true, .rank = 2, .dtype = .bfloat16, .metal_type = "bfloat" },
            .kraw = .{ .slot = comptime qsa.prep.bufSlot(SE_ROOT, "kraw"), .ro = true, .rank = 2, .dtype = .bfloat16, .metal_type = "bfloat" },
            .knorm = .{ .slot = comptime qsa.prep.bufSlot(SE_ROOT, "knorm"), .ro = true, .rank = 1, .dtype = .bfloat16, .metal_type = "bfloat" },
            .gids = .{ .slot = comptime qsa.prep.bufSlot(SE_ROOT, "gids"), .ro = true, .rank = 1, .dtype = .int32, .metal_type = "int" },
            .vflags = .{ .slot = comptime qsa.prep.bufSlot(SE_ROOT, "vflags"), .ro = true, .rank = 1, .dtype = .int32, .metal_type = "int" },
            .out = .{ .slot = comptime qsa.prep.bufSlot(SE_ROOT, "out"), .ro = false, .rank = 2, .dtype = .float32, .metal_type = "float" },
            .stock_inv = .{ .slot = SE_INV_SLOT, .ro = true, .rank = 1, .dtype = .float32, .metal_type = "float" },
        }), SeElems.f);

        const q_t = try arena.allocTensor(&.{ 1, fx.IDX_NH, SE_N_Q, fx.IDX_HD }, .bfloat16);
        const pool_all = try arena.allocTensor(&.{ SE_NB_TOT, fx.IDX_HD }, .bfloat16);
        const tail_t = try arena.allocTensor(&.{ fx.IDX_RATIO, fx.IDX_HD }, .bfloat16);
        const kraw_t = try arena.allocTensor(&.{ SE_N_EXTRA * fx.IDX_RATIO, fx.IDX_HD }, .bfloat16);
        const knorm_t = try arena.allocTensor(&.{fx.IDX_HD}, .bfloat16);
        const gids_t = try arena.allocTensor(&.{SE_N_EXTRA * SE_N_Q * fx.IDX_RATIO}, .int32);
        const vflags_t = try arena.allocTensor(&.{SE_N_EXTRA * SE_N_Q}, .int32);
        const out_ref = try arena.allocTensor(&.{ SE_N_Q, SE_NB_TOT }, .float32);
        const out_extra = try arena.allocTensor(&.{ SE_N_Q, SE_NB_TOT }, .float32);
        const inv_se = try arena.allocTensor(&.{SE_N_EXTRA}, .float32);

        // Fill `q_t` from stock's recorded `iq_normed_head17` (first SE_N_Q rows per head).
        for (0..fx.IDX_NH) |h| {
            const src_off = (h * 17) * fx.IDX_HD;
            const dst_off = (h * SE_N_Q) * fx.IDX_HD;
            @memcpy(
                q_t.hostSlice(u16).?[dst_off .. dst_off + SE_N_Q * fx.IDX_HD],
                fx.indexer.iq_normed_head17[src_off .. src_off + SE_N_Q * fx.IDX_HD],
            );
        }
        // Pool slots 0..3: blocks 4..7 of stock `ik_tail_normed`; slots 4..7: blocks 0..3 (the extra blocks!).
        @memcpy(pool_all.hostSlice(u16).?[0 .. SE_NB_HIST * fx.IDX_HD], fx.indexer.ik_tail_normed[4 * fx.IDX_HD .. 8 * fx.IDX_HD]);
        @memcpy(pool_all.hostSlice(u16).?[SE_NB_HIST * fx.IDX_HD .. SE_NB_TOT * fx.IDX_HD], fx.indexer.ik_tail_normed[0 .. SE_N_EXTRA * fx.IDX_HD]);

        @memset(tail_t.hostSlice(u16).?, 0);
        fx.indexer.rawTail(tail_t.hostSlice(u16).?[0 .. fx.IDX_TAIL_LEN * fx.IDX_HD]);
        const full_kraw = try alloc.alloc(u16, fx.ROWS * fx.IDX_HD);
        defer alloc.free(full_kraw);
        fx.indexer.kRaw(full_kraw[0 .. fx.ROWS * fx.IDX_HD]);
        @memcpy(kraw_t.hostSlice(u16).?, full_kraw[0 .. SE_N_EXTRA * fx.IDX_RATIO * fx.IDX_HD]);

        var kn_delta: [fx.IDX_HD]u16 = undefined;
        fx.indexer.idxKNormDelta(&kn_delta);
        fx.roundedPlusOne(&kn_delta, knorm_t.hostSlice(u16).?[0..fx.IDX_HD]);
        @memcpy(inv_se.hostSlice(f32).?, fx.indexer.inv_ik_tail[0..SE_N_EXTRA]);

        const gids_sl = gids_t.hostSlice(i32).?;
        const vf_sl = vflags_t.hostSlice(i32).?;
        for (0..SE_N_EXTRA) |b| {
            for (0..SE_N_Q) |r| {
                const vis = b * SE_N_Q + r;
                vf_sl[vis] = 1;
                for (0..fx.IDX_RATIO) |k| {
                    gids_sl[vis * fx.IDX_RATIO + k] = @intCast(b * fx.IDX_RATIO + k);
                }
            }
        }

        // Reference: history-path `encodeScoreDecode` reading stock's `ik_tail_normed` directly.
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

        // Stock-`inv`-fed `QsaScoreDecodeExtra` (`rope_dims = 0` isolates the norm).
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
        const se_p: qsa.graphs.ScoreDecodeExtraParams = .{
            .n_q = SE_N_Q,
            .nb_hist = SE_NB_HIST,
            .n_extra = SE_N_EXTRA,
            .ratio = fx.IDX_RATIO,
            .n_htail = fx.IDX_TAIL_LEN,
            .rope_dims = 0,
            .abs_blk0 = 0,
            .rope_theta_bits = @bitCast(fx.ROPE_THETA),
            .eps_bits = @bitCast(fx.EPS),
        };
        {
            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            try enc.bindPipeline(se_ticket, se_pso);
            try ScoreExtraInvLaunch.bindTensors(&enc, se_tensors);
            try enc.setValue(qsa.graphs.ScoreDecodeExtraParams, &se_p, SE_PARAMS_SLOT);
            try enc.launchThreadgroups(se_ticket, .{ qsa.prep.ceilDiv(SE_NB_HIST, 16) + SE_N_EXTRA, 1, 1 }, .{ 256, 1, 1 });
            enc.end();
            _ = try cb.commitAndWait();
        }

        const ref_s = out_ref.hostSlice(f32).?;
        const got_s = out_extra.hostSlice(f32).?;
        var se_diffs: usize = 0;
        for (ref_s, got_s) |a, b| {
            if (@as(u32, @bitCast(a)) != @as(u32, @bitCast(b))) se_diffs += 1;
        }
        if (se_diffs > 0) {
            std.debug.print("[stock-rounding] FAIL qsa_score_decode_extra.stock_inv: {d}/{d} F32 score diffs\n", .{ se_diffs, ref_s.len });
        }
        try std.testing.expectEqual(@as(usize, 0), se_diffs);
    }
}

// ── 6. Step E: HC prefill norm (no_write & write, stock inv 0-ULP) ───────────

const HcNwInvArg = enum { h_in, norm_w, xn, stock_inv };
const HC_NW_INV_FN: [:0]const u8 = "qs_stockinv__hc_affine_q8g64_prefill_norm_noinj";
const HC_NW_ROOT = hc.graphs.graph_hc_affine_q8g64_prefill_norm_noinj.single;
const HC_NW_PARAMS_SLOT: u32 = comptime hc.common.paramsSlot(HC_NW_ROOT);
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
    .h_in = .{ .slot = comptime hc.common.bufSlot(HC_NW_ROOT, "h_in"), .ro = true, .rank = 2, .dtype = .bfloat16, .metal_type = "bfloat" },
    .norm_w = .{ .slot = comptime hc.common.bufSlot(HC_NW_ROOT, "norm_w"), .ro = true, .rank = 1, .dtype = .bfloat16, .metal_type = "bfloat" },
    .xn = .{ .slot = comptime hc.common.bufSlot(HC_NW_ROOT, "xn"), .ro = false, .rank = 2, .dtype = .bfloat16, .metal_type = "bfloat" },
    .stock_inv = .{ .slot = HC_NW_INV_SLOT, .ro = true, .rank = 2, .dtype = .float32, .metal_type = "float" },
}), hcNwInvElems);

const HcWInvArg = enum { h_in, norm_w, prev_out, prev_inj, xn, h_next, stock_inv };
const HC_W_INV_FN: [:0]const u8 = "qs_stockinv__hc_affine_q8g64_prefill_norm_write_noinj";
const HC_W_ROOT = hc.graphs.graph_hc_affine_q8g64_prefill_norm_write_noinj.single;
const HC_W_PARAMS_SLOT: u32 = comptime hc.common.paramsSlot(HC_W_ROOT);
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
    .h_in = .{ .slot = comptime hc.common.bufSlot(HC_W_ROOT, "h_in"), .ro = true, .rank = 2, .dtype = .bfloat16, .metal_type = "bfloat" },
    .norm_w = .{ .slot = comptime hc.common.bufSlot(HC_W_ROOT, "norm_w"), .ro = true, .rank = 1, .dtype = .bfloat16, .metal_type = "bfloat" },
    .prev_out = .{ .slot = comptime hc.common.bufSlot(HC_W_ROOT, "prev_out"), .ro = true, .rank = 2, .dtype = .bfloat16, .metal_type = "bfloat" },
    .prev_inj = .{ .slot = comptime hc.common.bufSlot(HC_W_ROOT, "prev_inj"), .ro = true, .rank = 2, .dtype = .bfloat16, .metal_type = "bfloat" },
    .xn = .{ .slot = comptime hc.common.bufSlot(HC_W_ROOT, "xn"), .ro = false, .rank = 2, .dtype = .bfloat16, .metal_type = "bfloat" },
    .h_next = .{ .slot = comptime hc.common.bufSlot(HC_W_ROOT, "h_next"), .ro = false, .rank = 2, .dtype = .bfloat16, .metal_type = "bfloat" },
    .stock_inv = .{ .slot = HC_W_INV_SLOT, .ro = true, .rank = 2, .dtype = .float32, .metal_type = "float" },
}), hcWInvElems);

test "gpu-oq4e-stock-rounding: HC prefill norm (Step E, rows 1..512, stock inv 0-ULP)" {
    const alloc = std.testing.allocator;
    var ctx = try qs.Context.init(alloc, .{});
    defer ctx.deinit();
    if (ctx.dev.vt.kind != .metal) return;

    var arena = try ctx.createArena(96 * 1024 * 1024);
    defer arena.deinit();

    const h_in = try arena.allocTensor(&.{ fx.ROWS, fx.K }, .bfloat16);
    const norm_w = try arena.allocTensor(&.{fx.K}, .bfloat16);
    const prev_out = try arena.allocTensor(&.{ fx.ROWS, fx.H }, .bfloat16);
    const prev_inj = try arena.allocTensor(&.{ fx.ROWS, fx.HC }, .bfloat16);
    const xn = try arena.allocTensor(&.{ fx.ROWS, fx.K }, .bfloat16);
    const h_next = try arena.allocTensor(&.{ fx.ROWS, fx.K }, .bfloat16);
    const inv_fused_nw = try arena.allocTensor(&.{ fx.ROWS, fx.HC }, .float32);
    const inv_fused_w = try arena.allocTensor(&.{ fx.ROWS, fx.HC }, .float32);

    fx.hc.hIn(h_in.hostSlice(u16).?[0 .. fx.ROWS * fx.K]);
    fx.hc.prevOut(prev_out.hostSlice(u16).?[0 .. fx.ROWS * fx.H]);
    fx.hc.prevInj(prev_inj.hostSlice(u16).?[0 .. fx.ROWS * fx.HC]);
    var nw_delta: [fx.K]u16 = undefined;
    fx.hc.normWDelta(&nw_delta);
    // On origin/main, HcAffineQ8G64PrefillNorm expects pre-rounded `1 + w` (RED vs stock!).
    fx.roundedPlusOne(&nw_delta, norm_w.hostSlice(u16).?[0..fx.K]);
    @memcpy(inv_fused_nw.hostSlice(f32).?[0 .. fx.ROWS * fx.HC], fx.hc.inv_fused_nw);
    @memcpy(inv_fused_w.hostSlice(f32).?[0 .. fx.ROWS * fx.HC], fx.hc.inv_fused_w);

    var inv_cache = qs.PipelineCache.init(alloc);
    defer inv_cache.deinit();

    // 1. noinj with stock inv fed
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

        for (fx.ROW_COUNTS, 0..) |m, row_idx| {
            const m_u: u32 = @intCast(m);
            @memset(xn.hostSlice(u16).?[0 .. m * fx.K], 0);
            const tensors = HcNwInvLaunch.Tensors.init(.{
                .h_in = firstRows(h_in, m),
                .norm_w = norm_w,
                .xn = firstRows(xn, m),
                .stock_inv = firstRows(inv_fused_nw, m),
            });
            const ticket = try HcNwInvLaunch.ticketForTensors(tensors, m_u);
            const p: hc.graphs.HcAffineQ8G64PrefillNormParams = .{ .eps = fx.EPS };
            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            try enc.bindPipeline(ticket, inv_pso);
            try HcNwInvLaunch.bindTensors(&enc, tensors);
            try enc.setValue(hc.graphs.HcAffineQ8G64PrefillNormParams, &p, HC_NW_PARAMS_SLOT);
            try enc.launchThreadgroups(ticket, .{ m_u, 1, 1 }, .{ hc.affine_q8g64_prefill_norm.TG_THREADS, 1, 1 });
            enc.end();
            _ = try cb.commitAndWait();

            try expectSha256("hc.prefill_norm.nw.stock_inv", m, xn.hostSlice(u16).?[0 .. m * fx.K], fx.hc.fusedNwSha256(row_idx));
        }
    }

    // 2. write_noinj with stock inv fed (checks both `h_next` and `xn`)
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

        for (fx.ROW_COUNTS, 0..) |m, row_idx| {
            const m_u: u32 = @intCast(m);
            @memset(xn.hostSlice(u16).?[0 .. m * fx.K], 0);
            @memset(h_next.hostSlice(u16).?[0 .. m * fx.K], 0);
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
            const p: hc.graphs.HcAffineQ8G64PrefillNormParams = .{ .eps = fx.EPS };
            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            try enc.bindPipeline(ticket, inv_pso);
            try HcWInvLaunch.bindTensors(&enc, tensors);
            try enc.setValue(hc.graphs.HcAffineQ8G64PrefillNormParams, &p, HC_W_PARAMS_SLOT);
            try enc.launchThreadgroups(ticket, .{ m_u, 1, 1 }, .{ hc.affine_q8g64_prefill_norm.TG_THREADS, 1, 1 });
            enc.end();
            _ = try cb.commitAndWait();

            try expectSha256("hc.prefill_norm.w.h_next", m, h_next.hostSlice(u16).?[0 .. m * fx.K], fx.hc.hNextSha256(row_idx));
            try expectSha256("hc.prefill_norm.w.stock_inv", m, xn.hostSlice(u16).?[0 .. m * fx.K], fx.hc.fusedWSha256(row_idx));
        }
    }
}

// ── 7. Step F: GDN output gate BF16 ──────────────────────────────────────────

test "gpu-oq4e-stock-rounding: GDN output gate BF16 (Step F, rows 1..512)" {
    var ctx = try qs.Context.init(std.testing.allocator, .{});
    defer ctx.deinit();
    if (ctx.dev.vt.kind != .metal) return;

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

        try expectSha256("gdn.norm_gate_bf16.contig", m, y_out.hostSlice(u16).?[0 .. m * row_dim], fx.gdn.outSha256(row_idx));
        try expectSha256("gdn.norm_gate_bf16.strided", m, y_out_strided.hostSlice(u16).?[0 .. m * row_dim], fx.gdn.outSha256(row_idx));
    }
}
