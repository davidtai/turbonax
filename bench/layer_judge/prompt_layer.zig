// SPDX-License-Identifier: Apache-2.0
//! Served Prompt-Prefill MoE Coop B256 Judge (`M = 512`, `M = 4096`) for `layer_judge`:
//!   - `M = 512`:  Coop Stage-1 (`ko32_f2`) + Coop Stage-2 DET5 (`bm32`)
//!   - `M = 4096`: Coop Stage-1 (`ko64_f1`) + Coop Stage-2 DET5 (`bm64`)
//! Runs over `2` cold `E = 256` expert weight banks (`> 500 MiB >> 96 MiB` SLC) with 3 arms
//! (`base`, `copy`, `cand`), 0-ULP parity, disjoint MSL+PSO control, and exact AGX code sizes.

const std = @import("std");
const qs = @import("quicksilver");
const mb = @import("microbench_core");
const pc = @import("pack_config.zig");
const cs = @import("codesize.zig");

const base_nax = @import("base_nax_int8");
const cand_nax = @import("cand_nax_int8");

const PackId = pc.PackId;
const JudgeConfig = pc.JudgeConfig;

const ArmKind = enum { base, copy, cand };

const N_BANKS: usize = 2;
const S1_N: u32 = 2 * pc.INTER; // 1024
const S2_N: u32 = pc.HIDDEN; // 2048
const S1_NB: u32 = pc.HIDDEN / 256; // 8
const S2_NB: u32 = pc.INTER / 256; // 2
const S2_MAX_OVF: u32 = 262144;

const MoePromptBank = struct {
    w_gu: qs.Tensor,
    ms_gu: qs.Tensor,
    ws_gu: qs.Tensor,
    w_dn: qs.Tensor,
    ms_dn: qs.Tensor,
    ws_dn: qs.Tensor,
};

fn TreeApi(comptime nax: type) type {
    return struct {
        const hyb = nax.hint4l_moe_hybrid;
        const coop = nax.moe_coop_b256;

        fn promptFmt(pack: PackId) hyb.HintPromptFormat {
            return switch (pack) {
                .hint8, .hint6 => .hint4v2_s16d16,
                .hint8e5 => .hint5v2_s16d16,
                .hint8e6 => .hint6v2_s16d16,
                .hint5 => .hint3v2_s16d16,
                .hint4 => .hint2v2_g8m5,
            };
        }

        fn s1Variant(m: u32) coop.Stage1Hint4lVariant {
            return coop.selectStage1Hint4lVariant(m);
        }

        fn s2Variant(m: u32) coop.Stage2BmVariant {
            return coop.selectStage2Hint4lVariant(m);
        }

        fn s1Bundle(pack: PackId, m: u32) qs.KernelBundle {
            return coop.stage1Hint4Bundle(promptFmt(pack), s1Variant(m));
        }

        fn s2Bundle(pack: PackId, m: u32) qs.KernelBundle {
            return coop.stage2Hint4Bundle(promptFmt(pack), s2Variant(m));
        }

        fn encodeS1WithPso(
            enc: *qs.Encoder,
            pso: qs.Pipeline,
            pack: PackId,
            m: u32,
            xq: qs.Tensor,
            xs: qs.Tensor,
            bank: *const MoePromptBank,
            tiles: qs.Tensor,
            tcount: qs.Tensor,
            rmap: qs.Tensor,
            act_sw: qs.Tensor,
        ) !void {
            _ = try coop.encodeMoeCoopStage1Hint4lB256VariantWithPso(enc, pso, .{
                .format = promptFmt(pack),
                .xq = xq,
                .w_gu_pack = bank.w_gu,
                .ms_gu = bank.ms_gu,
                .xs = xs,
                .ws_gu = bank.ws_gu,
                .tiles = tiles,
                .tcount = tcount,
                .rmap = rmap,
                .act_sw = act_sw,
            }, s1Variant(m));
        }

        fn encodeS2WithPso(
            enc: *qs.Encoder,
            pso: qs.Pipeline,
            pack: PackId,
            m: u32,
            act_q: qs.Tensor,
            act_s: qs.Tensor,
            bank: *const MoePromptBank,
            tiles: qs.Tensor,
            tcount: qs.Tensor,
            order: qs.Tensor,
            scores: qs.Tensor,
            y: qs.Tensor,
            ovf_idx: qs.Tensor,
            ovf_val: qs.Tensor,
            ovf_cnt: qs.Tensor,
        ) !void {
            _ = try coop.encodeMoeCoopStage2Det5Hint4lB256WithPso(enc, pso, .{
                .format = promptFmt(pack),
                .variant = s2Variant(m),
                .act_q = act_q,
                .w_dn_pack = bank.w_dn,
                .ms_dn = bank.ms_dn,
                .act_s = act_s,
                .ws_dn = bank.ws_dn,
                .tiles = tiles,
                .tcount = tcount,
                .order = order,
                .scores = scores,
                .y = y,
                .ovf_idx = ovf_idx,
                .ovf_val = ovf_val,
                .ovf_cnt = ovf_cnt,
            });
        }
    };
}

const BaseApi = TreeApi(base_nax);
const CandApi = TreeApi(cand_nax);

fn tagCopyMsl(allocator: std.mem.Allocator, src: []const u8, tag: []const u8) ![]u8 {
    return std.fmt.allocPrint(allocator, "{s}\nstruct _judge_prompt_copy_{s} {{}};\n", .{ src, tag });
}

fn copyBundleAlloc(allocator: std.mem.Allocator, base: qs.KernelBundle, tag: []const u8) !qs.KernelBundle {
    const src = base.msl_source orelse return error.UnsupportedOperation;
    return .{
        .fn_name_z = base.fn_name_z,
        .msl_source = try tagCopyMsl(allocator, src, tag),
        .math_mode = base.math_mode,
    };
}

fn splitmix64(x: u64) u64 {
    var z = x +% 0x9E3779B97F4A7C15;
    z = (z ^ (z >> 30)) *% 0xBF58476D1CE4E5B9;
    z = (z ^ (z >> 27)) *% 0x94D049BB133111EB;
    return z ^ (z >> 31);
}

fn fillZipfInds(inds: []u32, e_cnt: usize, seed: u64) void {
    var rng = seed;
    const m_rows = (inds.len + pc.TOPK - 1) / pc.TOPK;
    for (0..m_rows) |tok| {
        var used: [pc.TOPK]u32 = undefined;
        const k_lim = @min(pc.TOPK, inds.len - tok * pc.TOPK);
        for (0..k_lim) |k| {
            var ex: u32 = 0;
            while (true) {
                rng = splitmix64(rng +% 0x9E3779B97F4A7C15);
                if ((rng >> 32) % 100 < 45 and e_cnt >= 24) {
                    ex = @intCast((rng >> 48) % 24);
                } else {
                    ex = @intCast((rng >> 48) % e_cnt);
                }
                var dup = false;
                for (0..k) |j| if (used[j] == ex) {
                    dup = true;
                    break;
                };
                if (!dup) break;
            }
            used[k] = ex;
            inds[tok * pc.TOPK + k] = ex;
        }
    }
}

fn buildTiles(
    allocator: std.mem.Allocator,
    inds: []const u32,
    e_cnt: usize,
    tile_bm: u32,
    tiles_out: []u32,
    tcount_out: []u32,
    rmap_out: []u32,
    order_out: []u32,
) !u32 {
    const counts = try allocator.alloc(u32, e_cnt);
    defer allocator.free(counts);
    @memset(counts, 0);
    for (inds) |ex| if (ex < e_cnt) {
        counts[ex] += 1;
    };

    const offs = try allocator.alloc(u32, e_cnt + 1);
    defer allocator.free(offs);
    var cur: u32 = 0;
    for (0..e_cnt) |e| {
        offs[e] = cur;
        cur += counts[e];
    }
    offs[e_cnt] = cur;

    const curs = try allocator.alloc(u32, e_cnt);
    defer allocator.free(curs);
    @memcpy(curs, offs[0..e_cnt]);

    for (inds, 0..) |ex, p| {
        if (ex >= e_cnt) continue;
        const pos = curs[ex];
        curs[ex] += 1;
        rmap_out[pos] = @intCast(p / pc.TOPK);
        order_out[pos] = @intCast(p);
    }

    var n_tiles: u32 = 0;
    for (0..e_cnt) |e| {
        const cnt = counts[e];
        if (cnt == 0) continue;
        var st: u32 = 0;
        while (st < cnt) : (st += tile_bm) {
            const len = @min(tile_bm, cnt - st);
            const base = @as(usize, n_tiles) * 4;
            if (base + 4 > tiles_out.len) return error.TileOverflow;
            tiles_out[base + 0] = offs[e] + st;
            tiles_out[base + 1] = @intCast(e);
            tiles_out[base + 2] = len;
            tiles_out[base + 3] = 0;
            n_tiles += 1;
        }
    }
    tcount_out[0] = n_tiles;
    return n_tiles;
}

const ArmPsos = struct {
    s1: qs.Pipeline = undefined,
    s2: qs.Pipeline = undefined,
};

const Bench = struct {
    allocator: std.mem.Allocator,
    cfg: JudgeConfig,
    m_rows: u32,
    s1_changed: bool,
    s2_changed: bool,

    ctx: *qs.Context,
    arena: *qs.Arena,
    pc_shared: *qs.PipelineCache,
    pc_base: *qs.PipelineCache,
    pc_copy: *qs.PipelineCache,
    pc_cand: *qs.PipelineCache,
    owned_msls: std.ArrayList([]u8) = .empty,

    banks: [N_BANKS]MoePromptBank = undefined,
    xq: qs.Tensor = undefined,
    xs: qs.Tensor = undefined,
    tiles: qs.Tensor = undefined,
    tcount: qs.Tensor = undefined,
    rmap: qs.Tensor = undefined,
    order: qs.Tensor = undefined,
    act_sw: qs.Tensor = undefined,
    act_q: qs.Tensor = undefined,
    act_s: qs.Tensor = undefined,
    scores: qs.Tensor = undefined,
    y: qs.Tensor = undefined,
    ovf_idx: qs.Tensor = undefined,
    ovf_val: qs.Tensor = undefined,
    ovf_cnt: qs.Tensor = undefined,

    shared_psos: ArmPsos = .{},
    base_psos: ArmPsos = .{},
    copy_psos: ArmPsos = .{},
    cand_psos: ArmPsos = .{},

    fn setup(allocator: std.mem.Allocator, cfg: JudgeConfig) !Bench {
        const m_rows = cfg.verify_m;
        const base_s1 = BaseApi.s1Bundle(cfg.pack, m_rows);
        const cand_s1 = CandApi.s1Bundle(cfg.pack, m_rows);
        const base_s2 = BaseApi.s2Bundle(cfg.pack, m_rows);
        const cand_s2 = CandApi.s2Bundle(cfg.pack, m_rows);
        var s1_changed = !pc.bundlesEqual(base_s1, cand_s1);
        const s2_changed = !pc.bundlesEqual(base_s2, cand_s2);
        if (!s1_changed and !s2_changed) {
            if (!cfg.allow_identical) return error.NoChangedPromptKernelsInPack;
            s1_changed = true;
        }

        const ctx = try allocator.create(qs.Context);
        errdefer allocator.destroy(ctx);
        ctx.* = try qs.Context.init(allocator);
        errdefer ctx.deinit();
        const arena = try allocator.create(qs.Arena);
        errdefer allocator.destroy(arena);
        arena.* = try ctx.createArena(1536 * 1024 * 1024);
        errdefer arena.deinit();
        const pc_shared = try allocator.create(qs.PipelineCache);
        errdefer allocator.destroy(pc_shared);
        pc_shared.* = qs.PipelineCache.init(allocator);
        const pc_base = try allocator.create(qs.PipelineCache);
        errdefer allocator.destroy(pc_base);
        pc_base.* = qs.PipelineCache.init(allocator);
        const pc_copy = try allocator.create(qs.PipelineCache);
        errdefer allocator.destroy(pc_copy);
        pc_copy.* = qs.PipelineCache.init(allocator);
        const pc_cand = try allocator.create(qs.PipelineCache);
        errdefer allocator.destroy(pc_cand);
        pc_cand.* = qs.PipelineCache.init(allocator);

        var b: Bench = .{
            .allocator = allocator,
            .cfg = cfg,
            .m_rows = m_rows,
            .s1_changed = s1_changed,
            .s2_changed = s2_changed,
            .ctx = ctx,
            .arena = arena,
            .pc_shared = pc_shared,
            .pc_base = pc_base,
            .pc_copy = pc_copy,
            .pc_cand = pc_cand,
        };
        try b.initData();
        return b;
    }

    fn initData(p: *Bench) !void {
        const fmt = BaseApi.promptFmt(p.cfg.pack);
        const w1_rb: i32 = @intCast(fmt.weightBytesPerRow(pc.HIDDEN));
        const ms1_d: i32 = @intCast(fmt.msLastDim(pc.HIDDEN));
        const w2_rb: i32 = @intCast(fmt.weightBytesPerRow(pc.INTER));
        const ms2_d: i32 = @intCast(fmt.msLastDim(pc.INTER));

        for (0..N_BANKS) |bi| {
            const sb: u64 = 0xD100_0000 +% @as(u64, bi) * 0x10_0000;
            const bank: MoePromptBank = .{
                .w_gu = try p.arena.allocTensor(&.{ pc.E_DIM, S1_N, w1_rb }, .uint8),
                .ms_gu = try p.arena.allocTensor(&.{ pc.E_DIM, S1_N, ms1_d }, .uint8),
                .ws_gu = try p.arena.allocTensor(&.{ pc.E_DIM, S1_N, S1_NB }, .float32),
                .w_dn = try p.arena.allocTensor(&.{ pc.E_DIM, S2_N, w2_rb }, .uint8),
                .ms_dn = try p.arena.allocTensor(&.{ pc.E_DIM, S2_N, ms2_d }, .uint8),
                .ws_dn = try p.arena.allocTensor(&.{ pc.E_DIM, S2_N, S2_NB }, .float32),
            };
            pc.fillU8Fast(bank.w_gu.hostSlice(u8).?, sb + 1);
            pc.fillU8Fast(bank.ms_gu.hostSlice(u8).?, sb + 2);
            pc.fillF32Range(bank.ws_gu.hostSlice(f32).?, sb + 3, 0.0004, 0.004);
            pc.fillU8Fast(bank.w_dn.hostSlice(u8).?, sb + 4);
            pc.fillU8Fast(bank.ms_dn.hostSlice(u8).?, sb + 5);
            pc.fillF32Range(bank.ws_dn.hostSlice(f32).?, sb + 6, 0.0004, 0.004);
            p.banks[bi] = bank;
        }

        const m_i32: i32 = @intCast(p.m_rows);
        const tp: usize = @as(usize, p.m_rows) * pc.TOPK;
        const tp_i32: i32 = @intCast(tp);
        const mt: usize = (tp + 63) / 64 + pc.E_DIM;
        const mt_i32: i32 = @intCast(mt);

        p.xq = try p.arena.allocTensor(&.{ m_i32, pc.HIDDEN }, .int8);
        p.xs = try p.arena.allocTensor(&.{ S1_NB, m_i32 }, .float32);
        p.tiles = try p.arena.allocTensor(&.{ mt_i32, 4 }, .uint32);
        p.tcount = try p.arena.allocTensor(&.{1}, .uint32);
        p.rmap = try p.arena.allocTensor(&.{tp_i32}, .uint32);
        p.order = try p.arena.allocTensor(&.{tp_i32}, .uint32);
        p.act_sw = try p.arena.allocTensor(&.{ tp_i32, pc.INTER }, .bfloat16);
        p.act_q = try p.arena.allocTensor(&.{ tp_i32, pc.INTER }, .int8);
        p.act_s = try p.arena.allocTensor(&.{ S2_NB, tp_i32 }, .float32);
        p.scores = try p.arena.allocTensor(&.{tp_i32}, .bfloat16);
        p.y = try p.arena.allocTensor(&.{ m_i32, S2_N }, .int32);
        p.ovf_idx = try p.arena.allocTensor(&.{S2_MAX_OVF}, .uint32);
        p.ovf_val = try p.arena.allocTensor(&.{S2_MAX_OVF}, .int32);
        p.ovf_cnt = try p.arena.allocTensor(&.{1}, .uint32);

        pc.fillI8Fast(p.xq.hostSlice(i8).?, 0x8100 +% p.m_rows);
        pc.fillF32Range(p.xs.hostSlice(f32).?, 0x8200 +% p.m_rows, 0.005, 0.02);
        pc.fillI8Fast(p.act_q.hostSlice(i8).?, 0x9100 +% p.m_rows);
        pc.fillF32Range(p.act_s.hostSlice(f32).?, 0x9200 +% p.m_rows, 0.005, 0.02);
        pc.fillBf16Range(p.scores.hostSlice(u16).?, 0x9300 +% p.m_rows, 0.25);

        const inds = try p.allocator.alloc(u32, tp);
        defer p.allocator.free(inds);
        fillZipfInds(inds, pc.E_DIM, 0x8300 +% p.m_rows);
        _ = try buildTiles(
            p.allocator,
            inds,
            pc.E_DIM,
            64,
            p.tiles.hostSlice(u32).?,
            p.tcount.hostSlice(u32).?,
            p.rmap.hostSlice(u32).?,
            p.order.hostSlice(u32).?,
        );
        @memset(p.y.hostSlice(i32).?, 0);
        p.ovf_cnt.hostSlice(u32).?[0] = 0;
    }

    fn deinit(p: *Bench) void {
        for (p.owned_msls.items) |s| p.allocator.free(s);
        p.owned_msls.deinit(p.allocator);
        p.pc_cand.deinit();
        p.pc_copy.deinit();
        p.pc_base.deinit();
        p.pc_shared.deinit();
        p.allocator.destroy(p.pc_cand);
        p.allocator.destroy(p.pc_copy);
        p.allocator.destroy(p.pc_base);
        p.allocator.destroy(p.pc_shared);
        p.arena.deinit();
        p.allocator.destroy(p.arena);
        p.ctx.deinit();
        p.allocator.destroy(p.ctx);
    }

    fn makeTaggedBundle(p: *Bench, base: qs.KernelBundle, tag: []const u8) !qs.KernelBundle {
        const b = try copyBundleAlloc(p.allocator, base, tag);
        try p.owned_msls.append(p.allocator, @constCast(b.msl_source.?));
        return b;
    }

    fn prewarmShared(p: *Bench) !void {
        if (!p.s1_changed) {
            p.shared_psos.s1 = try pc.compileBundleStaticFc(p.ctx.dev, p.pc_shared, BaseApi.s1Bundle(p.cfg.pack, p.m_rows), null);
        }
        if (!p.s2_changed) {
            p.shared_psos.s2 = try pc.compileBundleStaticFc(p.ctx.dev, p.pc_shared, BaseApi.s2Bundle(p.cfg.pack, p.m_rows), null);
        }
        p.base_psos = p.shared_psos;
        p.copy_psos = p.shared_psos;
        p.cand_psos = p.shared_psos;
    }

    fn makeBase(p: *Bench) !void {
        if (p.s1_changed) p.base_psos.s1 = try pc.compileBundleStaticFc(p.ctx.dev, p.pc_base, BaseApi.s1Bundle(p.cfg.pack, p.m_rows), null);
        if (p.s2_changed) p.base_psos.s2 = try pc.compileBundleStaticFc(p.ctx.dev, p.pc_base, BaseApi.s2Bundle(p.cfg.pack, p.m_rows), null);
    }

    fn makeCopy(p: *Bench) !void {
        if (p.s1_changed) {
            const b = try p.makeTaggedBundle(BaseApi.s1Bundle(p.cfg.pack, p.m_rows), "copy_s1");
            p.copy_psos.s1 = try pc.compileBundleStaticFc(p.ctx.dev, p.pc_copy, b, null);
        }
        if (p.s2_changed) {
            const b = try p.makeTaggedBundle(BaseApi.s2Bundle(p.cfg.pack, p.m_rows), "copy_s2");
            p.copy_psos.s2 = try pc.compileBundleStaticFc(p.ctx.dev, p.pc_copy, b, null);
        }
    }

    fn makeCand(p: *Bench) !void {
        if (p.s1_changed) {
            const base_b = BaseApi.s1Bundle(p.cfg.pack, p.m_rows);
            const cb = CandApi.s1Bundle(p.cfg.pack, p.m_rows);
            const b = if (pc.bundlesEqual(base_b, cb)) try p.makeTaggedBundle(cb, "cand_s1") else cb;
            p.cand_psos.s1 = try pc.compileBundleStaticFc(p.ctx.dev, p.pc_cand, b, null);
        }
        if (p.s2_changed) {
            const base_b = BaseApi.s2Bundle(p.cfg.pack, p.m_rows);
            const cb = CandApi.s2Bundle(p.cfg.pack, p.m_rows);
            const b = if (pc.bundlesEqual(base_b, cb)) try p.makeTaggedBundle(cb, "cand_s2") else cb;
            p.cand_psos.s2 = try pc.compileBundleStaticFc(p.ctx.dev, p.pc_cand, b, null);
        }
    }

    fn armPsos(p: *const Bench, arm: ArmKind) *const ArmPsos {
        return switch (arm) {
            .base => &p.base_psos,
            .copy => &p.copy_psos,
            .cand => &p.cand_psos,
        };
    }

    fn runS1Batch(p: *Bench, arm: ArmKind, n_slots: usize) !void {
        const psos = p.armPsos(arm);
        var cb = try p.ctx.beginCommandBuffer(true);
        var enc = try cb.beginComputeConcurrent();
        for (0..n_slots) |step| {
            const bank = &p.banks[step % N_BANKS];
            if (arm == .cand and p.s1_changed) {
                try CandApi.encodeS1WithPso(&enc, psos.s1, p.cfg.pack, p.m_rows, p.xq, p.xs, bank, p.tiles, p.tcount, p.rmap, p.act_sw);
            } else {
                try BaseApi.encodeS1WithPso(&enc, psos.s1, p.cfg.pack, p.m_rows, p.xq, p.xs, bank, p.tiles, p.tcount, p.rmap, p.act_sw);
            }
            enc.memoryBarrierBuffers();
        }
        enc.end();
        _ = try cb.commitAndWait();
    }

    fn runS2Batch(p: *Bench, arm: ArmKind, n_slots: usize) !void {
        @memset(p.y.hostSlice(i32).?, 0);
        p.ovf_cnt.hostSlice(u32).?[0] = 0;
        const psos = p.armPsos(arm);
        var cb = try p.ctx.beginCommandBuffer(true);
        var enc = try cb.beginComputeConcurrent();
        for (0..n_slots) |step| {
            const bank = &p.banks[step % N_BANKS];
            if (arm == .cand and p.s2_changed) {
                try CandApi.encodeS2WithPso(&enc, psos.s2, p.cfg.pack, p.m_rows, p.act_q, p.act_s, bank, p.tiles, p.tcount, p.order, p.scores, p.y, p.ovf_idx, p.ovf_val, p.ovf_cnt);
            } else {
                try BaseApi.encodeS2WithPso(&enc, psos.s2, p.cfg.pack, p.m_rows, p.act_q, p.act_s, bank, p.tiles, p.tcount, p.order, p.scores, p.y, p.ovf_idx, p.ovf_val, p.ovf_cnt);
            }
            enc.memoryBarrierBuffers();
        }
        enc.end();
        _ = try cb.commitAndWait();
    }

    fn subS1Base(p: *Bench, n: usize) !void {
        try p.runS1Batch(.base, n);
    }
    fn subS1Copy(p: *Bench, n: usize) !void {
        try p.runS1Batch(.copy, n);
    }
    fn subS1Cand(p: *Bench, n: usize) !void {
        try p.runS1Batch(.cand, n);
    }
    fn subS2Base(p: *Bench, n: usize) !void {
        try p.runS2Batch(.base, n);
    }
    fn subS2Copy(p: *Bench, n: usize) !void {
        try p.runS2Batch(.copy, n);
    }
    fn subS2Cand(p: *Bench, n: usize) !void {
        try p.runS2Batch(.cand, n);
    }

    fn s1Outputs(p: *const Bench) [1]mb.ParityBuffer {
        return .{.{ .name = "act_sw", .bytes = pc.bytes(p.act_sw) }};
    }

    fn s2Outputs(p: *const Bench) [2]mb.ParityBuffer {
        return .{
            .{ .name = "y", .bytes = pc.bytes(p.y) },
            .{ .name = "ovf_cnt", .bytes = pc.bytes(p.ovf_cnt) },
        };
    }
};

pub fn runCodeSize() !void {
    const allocator = std.testing.allocator;
    const io = std.testing.io;
    const cfg = try JudgeConfig.fromEnv();
    var b = try Bench.setup(allocator, cfg);
    defer b.deinit();

    var dev_buf: [128]u8 = undefined;
    const dev_name = cs.deviceName(&dev_buf);
    std.debug.print("\n[LAYER-JUDGE-CODESIZE] mode=prompt m={d} pack={s} device=\"{s}\"\n", .{ b.m_rows, cfg.pack.name(), dev_name });
    std.debug.print("  {s:<12} {s:<58} {s:>8} {s:>8} {s:>8} {s:>6} {s}\n", .{ "role", "kernel", "base_B", "cand_B", "delta_B", "maxTG", "status" });

    const entries = [_]struct { label: []const u8, base_b: qs.KernelBundle, cand_b: qs.KernelBundle }{
        .{ .label = "coop_s1", .base_b = BaseApi.s1Bundle(cfg.pack, b.m_rows), .cand_b = CandApi.s1Bundle(cfg.pack, b.m_rows) },
        .{ .label = "coop_s2", .base_b = BaseApi.s2Bundle(cfg.pack, b.m_rows), .cand_b = CandApi.s2Bundle(cfg.pack, b.m_rows) },
    };
    var total_base: u64 = 0;
    var total_cand: u64 = 0;
    var changed_count: usize = 0;
    for (entries) |e| {
        const sb = try cs.measureBundle(allocator, io, e.base_b, null);
        const same_src = pc.bundlesEqual(e.base_b, e.cand_b);
        const sc = if (same_src) sb else try cs.measureBundle(allocator, io, e.cand_b, null);
        total_base += sb.text_bytes;
        total_cand += sc.text_bytes;
        const delta: i64 = @as(i64, @intCast(sc.text_bytes)) - @as(i64, @intCast(sb.text_bytes));
        const status: []const u8 = if (same_src) "same" else blk: {
            changed_count += 1;
            break :blk if (delta < 0) "SMALLER" else if (delta > 0) "LARGER" else "CHANGED_EQ";
        };
        var dbuf: [24]u8 = undefined;
        const dstr = if (delta >= 0) try std.fmt.bufPrint(&dbuf, "+{d}", .{delta}) else try std.fmt.bufPrint(&dbuf, "{d}", .{delta});
        std.debug.print("  {s:<12} {s:<58} {d:>8} {d:>8} {s:>8} {d:>6} {s}\n", .{ e.label, e.cand_b.fn_name_z, sb.text_bytes, sc.text_bytes, dstr, sc.max_tg_threads, status });
    }
    const td: i64 = @as(i64, @intCast(total_cand)) - @as(i64, @intCast(total_base));
    const pct: f64 = if (total_base > 0) (@as(f64, @floatFromInt(td)) * 100.0) / @as(f64, @floatFromInt(total_base)) else 0.0;
    std.debug.print(
        "[LAYER-JUDGE-CODESIZE-TOTAL] mode=prompt m={d} pack={s} pipelines=2 changed={d} base_B={d} cand_B={d} delta_B={s}{d} delta_pct={s}{d:.2}%\n",
        .{ b.m_rows, cfg.pack.name(), changed_count, total_base, total_cand, if (td >= 0) "+" else "", td, if (pct >= 0.0) "+" else "", pct },
    );
}

pub fn runBits() !void {
    const allocator = std.testing.allocator;
    const cfg = try JudgeConfig.fromEnv();
    var b = try Bench.setup(allocator, cfg);
    defer b.deinit();

    try b.prewarmShared();
    try b.makeBase();
    try b.makeCopy();
    try b.makeCand();

    var total_bytes: usize = 0;
    if (b.s1_changed) {
        const s1o = b.s1Outputs();
        @memset(s1o[0].bytes, 0xAA);
        try b.runS1Batch(.base, N_BANKS);
        try pc.expectFiniteNonZeroBf16(s1o[0].bytes);
        const ref = try allocator.dupe(u8, s1o[0].bytes);
        defer allocator.free(ref);
        total_bytes += ref.len;
        inline for ([_]struct { arm: ArmKind, sent: u8 }{ .{ .arm = .copy, .sent = 0x55 }, .{ .arm = .cand, .sent = 0x3C } }) |e| {
            @memset(s1o[0].bytes, e.sent);
            try b.runS1Batch(e.arm, N_BANKS);
            try std.testing.expectEqualSlices(u8, ref, s1o[0].bytes);
        }
    }
    if (b.s2_changed) {
        const s2o = b.s2Outputs();
        try b.runS2Batch(.base, N_BANKS);
        try std.testing.expectEqual(@as(u32, 0), b.ovf_cnt.hostSlice(u32).?[0]);
        const ref_y = try allocator.dupe(u8, s2o[0].bytes);
        defer allocator.free(ref_y);
        total_bytes += ref_y.len + s2o[1].bytes.len;
        inline for ([_]ArmKind{ .copy, .cand }) |arm| {
            try b.runS2Batch(arm, N_BANKS);
            try std.testing.expectEqual(@as(u32, 0), b.ovf_cnt.hostSlice(u32).?[0]);
            try std.testing.expectEqualSlices(u8, ref_y, s2o[0].bytes);
        }
    }
    std.debug.print(
        "[LAYER-JUDGE-BITS] mode=prompt m={d} pack={s} s1={} s2={} 3 arms (base, copy, cand; {d} cold banks), {d} bytes checked, 0 differ\n",
        .{ b.m_rows, cfg.pack.name(), b.s1_changed, b.s2_changed, N_BANKS, total_bytes },
    );
}

pub fn runControl() !void {
    const allocator = std.testing.allocator;
    const cfg = try JudgeConfig.fromEnv();
    var b = try Bench.setup(allocator, cfg);
    defer b.deinit();

    try b.prewarmShared();
    const c0 = b.ctx.dev.runtimeCompileCount();
    try b.makeBase();
    const c1 = b.ctx.dev.runtimeCompileCount();
    try b.makeCopy();
    const c2 = b.ctx.dev.runtimeCompileCount();
    try b.makeCand();
    const c3 = b.ctx.dev.runtimeCompileCount();
    try std.testing.expect(c1 > c0 and c2 > c1 and c3 > c2);
    try std.testing.expectEqual(c1 - c0, c2 - c1);

    if (b.s1_changed) {
        try b.runS1Batch(.base, N_BANKS);
        try b.runS1Batch(.copy, N_BANKS);
        try b.runS1Batch(.cand, N_BANKS);
    }
    if (b.s2_changed) {
        try b.runS2Batch(.base, N_BANKS);
        try b.runS2Batch(.copy, N_BANKS);
        try b.runS2Batch(.cand, N_BANKS);
    }
    try std.testing.expectEqual(@as(u64, 0), b.ctx.dev.runtimeCompileCount() - c3);
    const n_launches: usize = @as(usize, @intFromBool(b.s1_changed)) + @as(usize, @intFromBool(b.s2_changed));
    std.debug.print(
        "[LAYER-JUDGE-LAUNCHES] mode=prompt m={d} pack={s} matched {d} served launches (coop s1/s2)\n",
        .{ b.m_rows, cfg.pack.name(), n_launches },
    );
    std.debug.print(
        "[LAYER-JUDGE-CONTROL] mode=prompt m={d} pack={s} disjoint MSL+PSOs (shared={d} base={d} copy={d} cand={d}), rt_jit=0\n",
        .{ b.m_rows, cfg.pack.name(), c0, c1 - c0, c2 - c1, c3 - c2 },
    );
}

pub fn runPaired() !void {
    const allocator = std.testing.allocator;
    const cfg = try JudgeConfig.fromEnv();
    if (!mb.init()) return error.NoMetalGpuTimestamps;

    var b = try Bench.setup(allocator, cfg);
    defer b.deinit();

    try b.prewarmShared();
    var gate: mb.PairedGate = .{};
    try gate.build(&b, &.{
        .{ .name = "base", .make = Bench.makeBase },
        .{ .name = "copy", .make = Bench.makeCopy },
        .{ .name = "cand", .make = Bench.makeCand },
    });

    var s1o = b.s1Outputs();
    var s2o = b.s2Outputs();
    if (pc.envFlag("JUDGE_BUILD_ONLY")) {
        const jit0 = b.ctx.dev.runtimeCompileCount();
        const Sub = struct {
            fn s1b(c: *Bench) anyerror!void {
                try c.subS1Base(1);
            }
            fn s1c(c: *Bench) anyerror!void {
                try c.subS1Copy(1);
            }
            fn s1k(c: *Bench) anyerror!void {
                try c.subS1Cand(1);
            }
            fn s2b(c: *Bench) anyerror!void {
                try c.subS2Base(1);
            }
            fn s2c(c: *Bench) anyerror!void {
                try c.subS2Copy(1);
            }
            fn s2k(c: *Bench) anyerror!void {
                try c.subS2Cand(1);
            }
        };
        if (b.s1_changed) {
            try mb.verifySameBufferParitySubmit(allocator, &b, Sub.s1b, Sub.s1c, &s1o, "build_only_s1_ctrl", .{});
            try mb.verifySameBufferParitySubmit(allocator, &b, Sub.s1b, Sub.s1k, &s1o, "build_only_s1_cand", .{});
        }
        if (b.s2_changed) {
            try mb.verifySameBufferParitySubmit(allocator, &b, Sub.s2b, Sub.s2c, &s2o, "build_only_s2_ctrl", .{});
            try mb.verifySameBufferParitySubmit(allocator, &b, Sub.s2b, Sub.s2k, &s2o, "build_only_s2_cand", .{});
        }
        try std.testing.expectEqual(jit0, b.ctx.dev.runtimeCompileCount());
        mb.count(.candidate);
        try mb.done();
        std.debug.print(
            "[LAYER-JUDGE-BUILD-ONLY] mode=prompt m={d} pack={s} PairedGate.build + untimed parity OK (no timing, rt_jit=0)\n",
            .{ b.m_rows, cfg.pack.name() },
        );
        return;
    }

    const prompt_cfg: mb.GateConfig = .{
        .rounds = 5,
        .min_cb_ns = 1_500_000.0,
        .initial_batch = N_BANKS,
        .max_batch = 8,
        .max_noise_retries = 0,
    };

    const jit0 = b.ctx.dev.runtimeCompileCount();
    var expected_pairs: usize = 0;
    if (b.s1_changed) {
        var c_buf: [64]u8 = undefined;
        var p_buf: [64]u8 = undefined;
        const c_lbl = try std.fmt.bufPrint(&c_buf, "base vs copy (prompt_s1_m{d}_{s})", .{ b.m_rows, cfg.pack.name() });
        const p_lbl = try std.fmt.bufPrint(&p_buf, "prompt_s1_m{d}_{s}_cand_vs_base", .{ b.m_rows, cfg.pack.name() });
        _ = try gate.time(allocator, .control, c_lbl, &b, Bench.subS1Base, Bench.subS1Copy, &s1o, prompt_cfg);
        _ = try gate.time(allocator, .pair, p_lbl, &b, Bench.subS1Base, Bench.subS1Cand, &s1o, prompt_cfg);
        expected_pairs += 1;
    }
    if (b.s2_changed) {
        var c_buf: [64]u8 = undefined;
        var p_buf: [64]u8 = undefined;
        const c_lbl = try std.fmt.bufPrint(&c_buf, "base vs copy (prompt_s2_m{d}_{s})", .{ b.m_rows, cfg.pack.name() });
        const p_lbl = try std.fmt.bufPrint(&p_buf, "prompt_s2_m{d}_{s}_cand_vs_base", .{ b.m_rows, cfg.pack.name() });
        _ = try gate.time(allocator, .control, c_lbl, &b, Bench.subS2Base, Bench.subS2Copy, &s2o, prompt_cfg);
        _ = try gate.time(allocator, .pair, p_lbl, &b, Bench.subS2Base, Bench.subS2Cand, &s2o, prompt_cfg);
        expected_pairs += 1;
    }
    try gate.finish(expected_pairs, "layer_judge_prompt");
    try std.testing.expectEqual(jit0, b.ctx.dev.runtimeCompileCount());
    try mb.done();
}
