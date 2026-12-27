// SPDX-License-Identifier: Apache-2.0
//! Served-Dispatch Per-Row Verification & Paired A/B/B/A Gate for Decode Router/Sort (PR #7):
//!   - `L12` `mlxserve_moe_router_softmax_gate` -> `nax_int8_moe_router_softmax_gate_k2048_e256_k8_bf16`
//!   - `L29` `mlxserve_moe_router_softmax`      -> `nax_int8_moe_router_softmax_e256_k8_bf16`
//!   - `L164` `hint4l_moe_group_small_m_hybrid` -> `nax_int8_moe_group_small_m_hybrid_e256_th4`
//!
//! For every covered row:
//!   1. Compiles verbatim v1 Metal sources via `qmlx.custom_kernel.generateSource` (`L12`/`L29`
//!      from SHA-256 verified kit `26.11.4` `router*.metal` files; `L164` from verbatim
//!      `src/hint4l/moe.metal`) and asserts `gen.fn_name_z == row.pipeline` on every row.
//!   2. Enforces 0-ULP bit-exact parity vs v1 with distinct sentinels and untouched guard tails.
//!   3. Covers all recorded shapes plus full contract domain (`M = 1..16` for both L29 and L12,
//!      exact logit ties, extreme negative logits, `-inf` and `NaN` selection paths; `total_pairs in
//!      {1, 2, 31, 99, 255, 256, 392, 512, 513, 1024, 8192}`, full expert range `0..255`, all-256-active,
//!      expert 255 hot, 1/2/3-tile hot experts `c in {64, 65, 135}`, `c = 3 vs 4`, count ties, and OOB
//!      IDs at both small `P < 100` and large `P`).
//!   4. Checks independent pure-Zig CPU oracles (`f64` for router softmax + gate, exact integer
//!      oracle for all 7 outputs of hybrid grouping) and verifies unwritten logical slots + guard tails.
//!   5. Runs unmutated all-output positive controls (0 mismatches) + real compiled core-math GPU v2
//!      kernel mutants (asserting needle uniqueness `count == 1` and counting kills strictly on
//!      v1-written non-sentinel cells across ALL 3 graphs).
//!   6. Paired interleaved A/B/B/A timing: hard-fails only below `0.95x`, reports `WARN(<0.98x)`
//!      counts without aborting Process 2.

const std = @import("std");
const qs = @import("quicksilver");
const qmlx = @import("quickmlx");
const nax_int8 = @import("turbonax_nax_int8");
const fusion_gen = @import("turbonax_fusion_generated");
const table = @import("generated_served_dispatch_table.zig");
const harness = @import("gpu_gate_harness.zig");

const GuardedTensor = harness.GuardedTensor;
const allocGuardedTensor = harness.allocGuardedTensor;
const assertGuardedEqualAndUntouched = harness.assertGuardedEqualAndUntouched;
const f32ToBf16Bits = harness.f32ToBf16Bits;
const bf16BitsToF32 = harness.bf16BitsToF32;
const fillDeterministicBf16 = harness.fillDeterministicBf16;

const v1_hint4l_moe_src = @embedFile("v1_hint4l_moe_metal");
const v1_router_fmt_src = @embedFile("v1_router_fmt_metal");
const v1_router_gate_dot_src = @embedFile("v1_router_gate_dot_metal");
const v1_router_softmax_sum_src = @embedFile("v1_router_softmax_sum_metal");
const v1_router_gate_store_src = @embedFile("v1_router_gate_store_metal");
const v1_kit_digests_txt = @embedFile("v1_kit_digests_txt");

// Pinned SHA-256 digests from mlx_serve_kit 26.11.4 `src/kernels/digests.txt`.
const PINNED_ROUTER_FMT_SHA256 = "8f19498a00398764cebccf0f08e9af93628a7de85d7d8be1b56a891e7f7b2066";
const PINNED_ROUTER_GATE_DOT_SHA256 = "4696a902160fa2b3946bc87e0aba85b2c96de58a16357e1c39f79199855b5260";
const PINNED_ROUTER_SOFTMAX_SUM_SHA256 = "9661db81b6cc8a20f4a4752b35a4a4086a80eceba96a4df3819843c4203da78b";
const PINNED_ROUTER_GATE_STORE_SHA256 = "5d1c1c10ff9e63ef82866b1f12eb822668cee241f783d34feff9ec832c5ea6d5";
// Pinned SHA-256 digests of the assembled v1 sources produced by kit 26.11.4
// `src/sdk/blocks/moe/router_kernel.zig:70-150` (`moeRouterSource`), so no edit to the 10
// comptimePrint format arguments can silently drift from v1.
const PINNED_ROUTER_ASSEMBLED_PLAIN_SHA256 = "c86a3799253495a62c66a461de6e4bd81d7cc02186ee749cb1fdf0771cc886dd";
const PINNED_ROUTER_ASSEMBLED_GATE_SHA256 = "da38303a3ff7409008e43fa6915e7ce30bf977c1396a98361483112467830d27";

fn bf16Ulp(x: f64) f64 {
    const ax = @abs(x);
    const min_subnormal = std.math.ldexp(@as(f64, 1.0), -133);
    if (ax <= std.math.ldexp(@as(f64, 1.0), -126)) return min_subnormal;
    const exp: i32 = @intFromFloat(@floor(@log2(ax)));
    return std.math.ldexp(@as(f64, 1.0), exp - 7);
}

fn toQsMathMode(m: table.MathMode) qs.MathMode {
    return switch (m) {
        .mlx_safe => .mlx_safe,
        .fast => .fast,
        .precise => .precise,
    };
}

fn assertPipelineMatches(expected: []const u8, actual_z: [:0]const u8) !void {
    try std.testing.expectEqualStrings(expected, actual_z);
}

fn verifyKitKernelDigest(
    digests_txt: []const u8,
    rel_path: []const u8,
    content: []const u8,
    pinned_hex: []const u8,
) !void {
    if (content.len == 0 or digests_txt.len == 0) {
        std.debug.print("[RS-GATE] FAIL: MissingV1RouterSource ({s}) — pass -Dv1-kit=<mlx_serve_kit dir> or -Dsuite\n", .{rel_path});
        return error.MissingV1RouterSource;
    }
    var hash: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(content, &hash, .{});
    const actual_hex = std.fmt.bytesToHex(hash, .lower);
    if (!std.mem.eql(u8, &actual_hex, pinned_hex)) return error.KitKernelDigestMismatch;
    var it = std.mem.splitScalar(u8, digests_txt, '\n');
    var found = false;
    while (it.next()) |raw_line| {
        const line = std.mem.trimEnd(u8, raw_line, "\r");
        if (line.len < 66) continue;
        const hex_part = line[0..64];
        const path_part = std.mem.trimStart(u8, line[64..], " \t");
        if (std.mem.eql(u8, path_part, rel_path)) {
            if (!std.mem.eql(u8, hex_part, &actual_hex)) return error.KitKernelDigestMismatch;
            found = true;
            break;
        }
    }
    if (!found) return error.KitKernelDigestMismatch;
}

fn verifyAllKitRouterSources() !void {
    try verifyKitKernelDigest(v1_kit_digests_txt, "kernels/moe/router.fmt.metal", v1_router_fmt_src, PINNED_ROUTER_FMT_SHA256);
    try verifyKitKernelDigest(v1_kit_digests_txt, "kernels/moe/router_gate_dot.metal", v1_router_gate_dot_src, PINNED_ROUTER_GATE_DOT_SHA256);
    try verifyKitKernelDigest(v1_kit_digests_txt, "kernels/moe/router_softmax_sum.metal", v1_router_softmax_sum_src, PINNED_ROUTER_SOFTMAX_SUM_SHA256);
    try verifyKitKernelDigest(v1_kit_digests_txt, "kernels/moe/router_gate_store.metal", v1_router_gate_store_src, PINNED_ROUTER_GATE_STORE_SHA256);
}

/// Reproduces `mlx_serve_kit/src/sdk/blocks/moe/router_kernel.zig` `moeRouterSource` formatting
/// (`std.fmt.comptimePrint` over verbatim `router.fmt.metal` with 10 `{s}` placeholders and `{{`/`}}`).
fn formatV1RouterSource(allocator: std.mem.Allocator, has_gate: bool) ![]u8 {
    try verifyAllKitRouterSources();
    const args = [10][]const u8{
        "",
        if (has_gate) "threadgroup float gp[TG / 32];" else "",
        "  rk[e] = float(logits[rbase + e]);",
        if (has_gate) v1_router_gate_dot_src else "",
        "",
        v1_router_softmax_sum_src,
        "    w = float(TOUT(fast::exp(float(logits[rbase + myidx]) - smax) * snorm));",
        "  for (int j = 0; j < NK; ++j) tot = float(TOUT(simd_shuffle(w, ushort(j)) + tot));",
        "  w = w / float(TOUT(tot));",
        if (has_gate) v1_router_gate_store_src else "",
    };
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(allocator);
    var i: usize = 0;
    var arg_idx: usize = 0;
    while (i < v1_router_fmt_src.len) {
        if (i + 2 < v1_router_fmt_src.len and std.mem.eql(u8, v1_router_fmt_src[i .. i + 3], "{s}")) {
            if (arg_idx >= args.len) return error.RouterTemplateFormatError;
            try out.appendSlice(allocator, args[arg_idx]);
            arg_idx += 1;
            i += 3;
        } else if (i + 1 < v1_router_fmt_src.len and v1_router_fmt_src[i] == '{' and v1_router_fmt_src[i + 1] == '{') {
            try out.append(allocator, '{');
            i += 2;
        } else if (i + 1 < v1_router_fmt_src.len and v1_router_fmt_src[i] == '}' and v1_router_fmt_src[i + 1] == '}') {
            try out.append(allocator, '}');
            i += 2;
        } else {
            try out.append(allocator, v1_router_fmt_src[i]);
            i += 1;
        }
    }
    if (arg_idx != args.len) return error.RouterTemplateFormatError;
    const assembled = try out.toOwnedSlice(allocator);
    errdefer allocator.free(assembled);
    var hash: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(assembled, &hash, .{});
    const actual_hex = std.fmt.bytesToHex(hash, .lower);
    const expected_hex: []const u8 = if (has_gate) PINNED_ROUTER_ASSEMBLED_GATE_SHA256 else PINNED_ROUTER_ASSEMBLED_PLAIN_SHA256;
    if (!std.mem.eql(u8, &actual_hex, expected_hex)) return error.RouterAssembledDigestMismatch;
    return assembled;
}

const V1Compiled = struct {
    gen: qmlx.custom_kernel.GeneratedKernel,
    pso: qs.Pipeline,

    fn deinit(self: *V1Compiled, allocator: std.mem.Allocator) void {
        self.gen.deinit(allocator);
    }
};

// ============================================================================
// Host-only contract & digest verification (0 GPU calls)
// ============================================================================

pub fn runRouterSortHostContractTests() !void {
    const rg = nax_int8.moe_route_gate;
    const dispatch = nax_int8.dispatch;
    var rs_rows: usize = 0;
    var hyb_rows: usize = 0;

    for (table.ROWS) |row| {
        if (row.family == .moe_router_softmax) {
            const sp = row.router_softmax orelse return error.MissingRouterSoftmaxSpec;
            try std.testing.expect(row.v2_graph != null);
            rs_rows += 1;
            for (row.shapes) |sh| {
                const m: usize = sh.n_dim;
                if (sp.has_gate) {
                    const facts: qs.op_contract.Facts(rg.RouterSoftmaxGateArg) = .init(.{
                        .logits = dispatch.makeFakeFacts(&.{ m, sp.ne }, .bfloat16, 1),
                        .gx = dispatch.makeFakeFacts(&.{ m, sp.gate_k }, .bfloat16, 2),
                        .gw = dispatch.makeFakeFacts(&.{ sp.gate_k, 1 }, .bfloat16, 3),
                        .inds = dispatch.makeFakeFacts(&.{ m, sp.nk }, .uint32, 4),
                        .scores = dispatch.makeFakeFacts(&.{ m, sp.nk }, .bfloat16, 5),
                        .glogit = dispatch.makeFakeFacts(&.{m}, .bfloat16, 6),
                    });
                    const v = try qs.op_contract.validate(&rg.ROUTER_SOFTMAX_GATE_CONTRACT, .metal, &facts, {});
                    try std.testing.expectEqual(@as(u32, @intCast(m)), v.dims.m_rows);
                } else {
                    const facts: qs.op_contract.Facts(rg.RouterSoftmaxArg) = .init(.{
                        .logits = dispatch.makeFakeFacts(&.{ m, sp.ne }, .bfloat16, 1),
                        .inds = dispatch.makeFakeFacts(&.{ m, sp.nk }, .uint32, 2),
                        .scores = dispatch.makeFakeFacts(&.{ m, sp.nk }, .bfloat16, 3),
                    });
                    const v = try qs.op_contract.validate(&rg.ROUTER_SOFTMAX_CONTRACT, .metal, &facts, {});
                    try std.testing.expectEqual(@as(u32, @intCast(m)), v.dims.m_rows);
                }
            }
        } else if (row.family == .moe_group_small_m_hybrid) {
            const sp = row.group_small_m_hybrid orelse return error.MissingGroupSmallMHybridSpec;
            try std.testing.expect(row.v2_graph != null);
            hyb_rows += 1;
            for (row.shapes) |sh| {
                const pairs: u32 = sh.n_dim;
                const max_u: usize = @min(sp.e_cnt, pairs);
                const max_ht: usize = rg.hybridMaxHotTiles(pairs);
                const facts: qs.op_contract.Facts(rg.GroupSmallMHybridArg) = .init(.{
                    .inds = dispatch.makeFakeFacts(&.{pairs}, .uint32, 1),
                    .active_exp = dispatch.makeFakeFacts(&.{max_u}, .uint32, 2),
                    .exp_off = dispatch.makeFakeFacts(&.{max_u + 1}, .uint32, 3),
                    .num_active = dispatch.makeFakeFacts(&.{1}, .uint32, 4),
                    .sorted_pair = dispatch.makeFakeFacts(&.{pairs}, .uint32, 5),
                    .inv_pair = dispatch.makeFakeFacts(&.{pairs}, .uint32, 6),
                    .hot_tiles = dispatch.makeFakeFacts(&.{ max_ht, 4 }, .uint32, 7),
                    .hot_meta = dispatch.makeFakeFacts(&.{2}, .uint32, 8),
                });
                const v = try qs.op_contract.validate(&rg.GROUP_SMALL_M_HYBRID_CONTRACT, .metal, &facts, {});
                try std.testing.expectEqual(pairs, v.dims.total_pairs);
            }
        }
    }
    try std.testing.expectEqual(@as(usize, 2), rs_rows);
    try std.testing.expectEqual(@as(usize, 1), hyb_rows);

    // Host proof that kit digest verifier fails closed on empty/tampered router sources.
    try std.testing.expectError(
        error.MissingV1RouterSource,
        verifyKitKernelDigest("", "kernels/moe/router.fmt.metal", "", PINNED_ROUTER_FMT_SHA256),
    );
    const fake_src = "kernel void fake_router() {}";
    var fake_h: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(fake_src, &fake_h, .{});
    const fake_hex = std.fmt.bytesToHex(fake_h, .lower);
    const fake_dig = fake_hex ++ "  kernels/moe/router.fmt.metal\n";
    try verifyKitKernelDigest(fake_dig, "kernels/moe/router.fmt.metal", fake_src, &fake_hex);
    try std.testing.expectError(
        error.KitKernelDigestMismatch,
        verifyKitKernelDigest(fake_dig, "kernels/moe/router.fmt.metal", "kernel void bad() {}", &fake_hex),
    );
    if (v1_router_fmt_src.len > 0) {
        try verifyAllKitRouterSources();
    }
}

// ============================================================================
// 1. L29 (`mlxserve_moe_router_softmax`) & L12 (`mlxserve_moe_router_softmax_gate`)
// ============================================================================

/// The kit's router ranks logits with lowest-index tie-break. TurboNAX and stock MLX 0.33.0 rank
/// BF16-rounded probabilities with highest-index tie-break (`qwen4#31`), so the 0-ULP reference
/// is the verified kit source with only that ranking rule changed.
fn tiesToHighestIndex(allocator: std.mem.Allocator, src: []const u8) ![:0]u8 {
    const edits = [_][2][]const u8{
        .{ "mine[i] = (e < NE) ? rk[e] : -INFINITY;", "mine[i] = (e < NE) ? float(bfloat(fast::exp(rk[e] - smax) * snorm)) : -INFINITY;" },
        .{ "if (mine[i] > best)", "if (mine[i] >= best)" },
        .{ "(best == gmax) ? lane + 32 * bslot : 0xFFFFFFFFu", "(best == gmax) ? lane + 32 * bslot : 0u" },
        .{ "metal::min(simd_min(cand), uint(NE - 1))", "metal::min(simd_max(cand), uint(NE - 1))" },
    };
    var cur = try allocator.dupe(u8, src);
    defer allocator.free(cur);
    for (edits) |e| {
        if (std.mem.count(u8, cur, e[0]) != 1) return error.RouterTieRuleNotFound;
        const next = try std.mem.replaceOwned(u8, allocator, cur, e[0], e[1]);
        allocator.free(cur);
        cur = next;
    }
    return allocator.dupeSentinel(u8, cur, 0);
}

/// Experts of stock MLX 0.33.0 on synthetic rows, most of them with equal probabilities at the 8th place.
/// A row is 256 BF16 logits, then stock's 8 experts and 8 scores.
/// Both stock MLX and TurboNAX rank BF16-rounded probabilities with highest-index tie-break (`qwen4#31`),
/// so ALL 500 rows (including the `ROUNDED = 29` rows where unequal BF16 logits round to the same BF16
/// probability) must match stock MLX, plus an explicit neighbouring BF16 logit row in (0.5, 1.0).
fn verifyStockTies(ctx: *qs.Context) !void {
    const data = @embedFile("data/router_ties_mlx_0_33_0.bin");
    const row_bytes = (256 + 8 + 8) * 2;
    const rows = data.len / row_bytes;
    try std.testing.expect(rows >= 100 and data.len == rows * row_bytes);
    var arena = try ctx.createArena(1 << 20);
    defer arena.deinit();
    const ROUNDED = 29;
    var rounded: usize = 0;
    var wrong: usize = 0;
    var at: usize = 0;
    while (at < rows) {
        const m = @min(rows - at, nax_int8.graphs.ROUTER_MAX_M);
        try arena.reset();
        const logits = try arena.allocTensor(&.{ @intCast(m), 256 }, .bfloat16);
        const inds = try arena.allocTensor(&.{ @intCast(m), 8 }, .uint32);
        const scores = try arena.allocTensor(&.{ @intCast(m), 8 }, .bfloat16);
        for (0..m) |r| @memcpy(std.mem.sliceAsBytes(logits.hostSlice(u16).?[r * 256 ..][0..256]), data[(at + r) * row_bytes ..][0..512]);
        var cb = try ctx.beginCommandBuffer(false);
        var enc = try cb.beginCompute();
        _ = try nax_int8.encodeMoeRouterSoftmax(ctx.dev, &ctx.pipelines, &enc, .{ .logits = logits, .inds = inds, .scores = scores });
        enc.end();
        _ = try cb.commitAndWait();
        for (0..m) |r| {
            var stock: [256]bool = @splat(false);
            for (0..8) |j| stock[std.mem.readInt(u16, data[(at + r) * row_bytes + 512 + 2 * j ..][0..2], .little)] = true;
            // Count rows where raw-logit ranking differs from stock MLX's BF16-prob ranking.
            var ranked: [256]bool = @splat(false);
            const row = logits.hostSlice(u16).?[r * 256 ..][0..256];
            for (0..8) |_| {
                var best: usize = 256;
                for (row, 0..) |bits, e| {
                    if (!ranked[e] and (best == 256 or bf16BitsToF32(bits) >= bf16BitsToF32(row[best]))) best = e;
                }
                ranked[best] = true;
            }
            if (!std.mem.eql(bool, &stock, &ranked)) rounded += 1;
            var got: [256]bool = @splat(false);
            for (inds.hostSlice(u32).?[r * 8 ..][0..8]) |e| got[e] = true;
            if (!std.mem.eql(bool, &stock, &got)) wrong += 1;
        }
        at += m;
    }
    std.debug.print("[RS-STOCK-TIES] rows with other experts than stock MLX: {d} of {d} (incl. {d} BF16-rounded rows)\n", .{ wrong, rows, rounded });
    try std.testing.expectEqual(@as(usize, ROUNDED), rounded);
    try std.testing.expectEqual(@as(usize, 0), wrong);

    // Explicit `#31` acceptance row: neighbouring BF16 logits in (0.5, 1.0) at the 8th place:
    // expert 10 has 0x3F02 (0.5078125) and expert 200 has 0x3F01 (0.50390625); both round to
    // identical BF16 softmax probability 0x3B8D (~0.004303), so highest index (200) must win.
    try arena.reset();
    const nb_logits = try arena.allocTensor(&.{ 1, 256 }, .bfloat16);
    const nb_inds = try arena.allocTensor(&.{ 1, 8 }, .uint32);
    const nb_scores = try arena.allocTensor(&.{ 1, 8 }, .bfloat16);
    const nb_row = nb_logits.hostSlice(u16).?;
    @memset(nb_row, 0xC120); // -10.0f
    for (0..7) |e| nb_row[e] = 0x4080; // 4.0f
    nb_row[10] = 0x3F02; // 0.5078125f (larger logit, lower expert index)
    nb_row[200] = 0x3F01; // 0.50390625f (neighbouring BF16 logit, higher expert index -> wins tie!)
    {
        var cb = try ctx.beginCommandBuffer(false);
        var enc = try cb.beginCompute();
        _ = try nax_int8.encodeMoeRouterSoftmax(ctx.dev, &ctx.pipelines, &enc, .{ .logits = nb_logits, .inds = nb_inds, .scores = nb_scores });
        enc.end();
        _ = try cb.commitAndWait();
    }
    const nb_got = nb_inds.hostSlice(u32).?[0..8];
    try std.testing.expectEqual(@as(u32, 200), nb_got[7]);
}

fn compileV1RouterSoftmax(
    allocator: std.mem.Allocator,
    ctx: *qs.Context,
    row: table.DispatchRow,
    ins: []const qs.Tensor,
    outs: []const qs.Tensor,
    check_pipeline_name: bool,
) !V1Compiled {
    const sp = row.router_softmax orelse return error.MissingRouterSoftmaxSpec;
    const v1_src = try formatV1RouterSource(allocator, sp.has_gate);
    defer allocator.free(v1_src);

    const plain_in = [_][]const u8{"logits"};
    const gate_in = [_][]const u8{ "logits", "gx", "gw" };
    const plain_out = [_][]const u8{ "inds", "scores" };
    const gate_out = [_][]const u8{ "inds", "scores", "glogit" };
    const desc: qmlx.custom_kernel.KernelDesc = .{
        .name = row.base_name,
        .input_names = if (sp.has_gate) &gate_in else &plain_in,
        .output_names = if (sp.has_gate) &gate_out else &plain_out,
        .source = v1_src,
        .header = "",
        .atomic_outputs = false,
        .math_mode = toQsMathMode(row.math_mode),
    };
    const plain_targs = [_]qmlx.custom_kernel.TemplateBinding{
        .{ .name = "TOUT", .value = .{ .dtype = .bfloat16 } },
        .{ .name = "NE", .value = .{ .int = @intCast(sp.ne) } },
        .{ .name = "NK", .value = .{ .int = @intCast(sp.nk) } },
        .{ .name = "TG", .value = .{ .int = @intCast(sp.tg) } },
        .{ .name = "NORM", .value = .{ .int = @intFromBool(sp.norm) } },
    };
    const gate_targs = [_]qmlx.custom_kernel.TemplateBinding{
        .{ .name = "GK", .value = .{ .int = @intCast(sp.gate_k) } },
        .{ .name = "TOUT", .value = .{ .dtype = .bfloat16 } },
        .{ .name = "NE", .value = .{ .int = @intCast(sp.ne) } },
        .{ .name = "NK", .value = .{ .int = @intCast(sp.nk) } },
        .{ .name = "TG", .value = .{ .int = @intCast(sp.tg) } },
        .{ .name = "NORM", .value = .{ .int = @intFromBool(sp.norm) } },
    };
    var gen = try qmlx.custom_kernel.generateSource(
        allocator,
        desc,
        ins,
        outs,
        if (sp.has_gate) &gate_targs else &plain_targs,
    );
    errdefer gen.deinit(allocator);
    if (check_pipeline_name) try assertPipelineMatches(row.pipeline, gen.fn_name_z);
    const msl = try tiesToHighestIndex(allocator, gen.source);
    defer allocator.free(msl);
    const pso = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{
        .fn_name_z = gen.fn_name_z,
        .msl_source = msl,
        .math_mode = desc.math_mode,
    });
    return .{ .gen = gen, .pso = pso };
}

fn verifyRouterCpuOracle(
    m_rows: usize,
    ne: usize,
    nk: usize,
    logits_bits: []const u16,
    got_inds: []const u32,
    got_scores_bits: []const u16,
    gx_bits: ?[]const u16,
    gw_bits: ?[]const u16,
    got_glogit_bits: ?[]const u16,
) !void {
    for (0..m_rows) |r| {
        const rbase = r * ne;
        var vals: [256]f64 = undefined;
        var smax: f64 = -std.math.inf(f64);
        for (0..ne) |e| {
            const v: f64 = @floatCast(bf16BitsToF32(logits_bits[rbase + e]));
            vals[e] = v;
            if (v > smax) smax = v;
        }
        var sum_exp: f64 = 0.0;
        for (0..ne) |e| sum_exp += @exp(vals[e] - smax);
        const inv_sum = 1.0 / sum_exp;

        // Exact top-K on BF16-rounded probabilities; equal probabilities go to the highest index, as in stock MLX.
        var probs_bf: [256]f32 = undefined;
        for (0..ne) |e| {
            // Metal `fast::exp` flushes subnormal f32 (< 2^-126) to 0.0f on Apple GPUs.
            const p_f32: f32 = @floatCast(@exp(vals[e] - smax) * inv_sum);
            var bits = harness.f32ToBf16Bits(p_f32);
            if ((bits & 0x7F80) == 0) bits = 0;
            probs_bf[e] = bf16BitsToF32(bits);
        }
        var used: [256]bool = @splat(false);
        var want_inds: [8]u32 = undefined;
        var want_raw_w: [8]f64 = undefined;
        var w_tot: f64 = 0.0;
        for (0..nk) |k| {
            var best_v: f32 = -std.math.inf(f32);
            var best_i: usize = ne - 1;
            for (0..ne) |e| {
                if (used[e]) continue;
                if (probs_bf[e] >= best_v) {
                    best_v = probs_bf[e];
                    best_i = e;
                }
            }
            used[best_i] = true;
            want_inds[k] = @intCast(best_i);
            const p_f64 = @exp(vals[best_i] - smax) * inv_sum;
            want_raw_w[k] = p_f64;
            w_tot += p_f64;
        }
        for (0..nk) |k| {
            try std.testing.expectEqual(want_inds[k], got_inds[r * nk + k]);
            const want_w = want_raw_w[k] / w_tot;
            const got_w: f64 = @floatCast(bf16BitsToF32(got_scores_bits[r * nk + k]));
            // Derived bound: bf16 rounding of each probability + ascending bf16 sum (up to 8x bf16 ULP) + fast::exp (~2^-20).
            const bound = 16.0 * bf16Ulp(want_w) + 1e-4;
            try std.testing.expect(@abs(got_w - want_w) <= bound);
        }
        if (gx_bits) |gx| {
            const gw = gw_bits.?;
            const gl = got_glogit_bits.?;
            const gk = gw.len;
            var dot: f64 = 0.0;
            var abs_dot: f64 = 0.0;
            for (0..gk) |k| {
                const prod = @as(f64, @floatCast(bf16BitsToF32(gx[r * gk + k]))) *
                    @as(f64, @floatCast(bf16BitsToF32(gw[k])));
                dot += prod;
                abs_dot += @abs(prod);
            }
            const got_g: f64 = @floatCast(bf16BitsToF32(gl[r]));
            const f32_u = std.math.ldexp(@as(f64, 1.0), -24);
            const g_bound = 0.5 * bf16Ulp(dot) + (2048.0 + 16.0) * f32_u * abs_dot + 1e-6;
            try std.testing.expect(@abs(got_g - dot) <= g_bound);
        }
    }
}

fn dispatchMutatedRouterSoftmax(
    ctx: *qs.Context,
    pso: qs.Pipeline,
    has_gate: bool,
    logits: qs.Tensor,
    gx: ?qs.Tensor,
    gw: ?qs.Tensor,
    inds: qs.Tensor,
    scores: qs.Tensor,
    glogit: ?qs.Tensor,
) !void {
    const rg = nax_int8.moe_route_gate;
    var cb = try ctx.beginCommandBuffer(false);
    var enc = try cb.beginCompute();
    if (has_gate) {
        const facts: qs.op_contract.Facts(rg.RouterSoftmaxGateArg) = .init(.{
            .logits = logits.facts(),
            .gx = gx.?.facts(),
            .gw = gw.?.facts(),
            .inds = inds.facts(),
            .scores = scores.facts(),
            .glogit = glogit.?.facts(),
        });
        const v = try qs.op_contract.validate(&rg.ROUTER_SOFTMAX_GATE_CONTRACT, .metal, &facts, {});
        const root = nax_int8.graphs.graph_nax_int8_moe_router_softmax_gate_k2048_e256_k8_bf16.single;
        try enc.bindPipeline(v.ticket(), pso);
        try enc.setTensorReadOnly(logits, comptime nax_int8.dispatch.bufSlot(root, "logits"));
        try enc.setTensorReadOnly(gx.?, comptime nax_int8.dispatch.bufSlot(root, "gx"));
        try enc.setTensorReadOnly(gw.?, comptime nax_int8.dispatch.bufSlot(root, "gw"));
        try enc.setTensor(inds, comptime nax_int8.dispatch.bufSlot(root, "inds"));
        try enc.setTensor(scores, comptime nax_int8.dispatch.bufSlot(root, "scores"));
        try enc.setTensor(glogit.?, comptime nax_int8.dispatch.bufSlot(root, "glogit"));
        try enc.launchThreadgroups(v.ticket(), .{ 1, v.dims.m_rows, 1 }, .{ 256, 1, 1 });
    } else {
        const facts: qs.op_contract.Facts(rg.RouterSoftmaxArg) = .init(.{
            .logits = logits.facts(),
            .inds = inds.facts(),
            .scores = scores.facts(),
        });
        const v = try qs.op_contract.validate(&rg.ROUTER_SOFTMAX_CONTRACT, .metal, &facts, {});
        try enc.bindPipeline(v.ticket(), pso);
        const root = nax_int8.graphs.graph_nax_int8_moe_router_softmax_e256_k8_bf16.single;
        try enc.setTensorReadOnly(logits, comptime nax_int8.dispatch.bufSlot(root, "logits"));
        try enc.setTensor(inds, comptime nax_int8.dispatch.bufSlot(root, "inds"));
        try enc.setTensor(scores, comptime nax_int8.dispatch.bufSlot(root, "scores"));
        try enc.launchThreadgroups(v.ticket(), .{ 1, v.dims.m_rows, 1 }, .{ 256, 1, 1 });
    }
    enc.end();
    _ = try cb.commitAndWait();
}

const RouterMutantCtx = struct {
    has_gate: bool,
    logits: qs.Tensor,
    gx: ?qs.Tensor,
    gw: ?qs.Tensor,
    inds: qs.Tensor,
    scores: qs.Tensor,
    glogit: ?qs.Tensor,
};

fn dispatchRouterMutantCtx(ctx: *qs.Context, pso: qs.Pipeline, u: RouterMutantCtx) !void {
    try dispatchMutatedRouterSoftmax(ctx, pso, u.has_gate, u.logits, u.gx, u.gw, u.inds, u.scores, u.glogit);
}

fn verifyRouterSoftmaxRow(
    allocator: std.mem.Allocator,
    ctx: *qs.Context,
    row: table.DispatchRow,
    comptime run_timing: bool,
    speed_gate: *harness.SpeedGate,
) !void {
    try verifyAllKitRouterSources();
    const sp = row.router_softmax orelse return error.MissingRouterSoftmaxSpec;
    const v2_id = row.v2_graph orelse return error.MissingV2Graph;
    var arena = try ctx.createArena(32 * 1024 * 1024);
    defer arena.deinit();

    var mut_done = false;
    var router_branches: harness.BranchTracker(harness.RouterLogitBranch) = .{};

    for (row.shapes) |shape| {
        const m_rows: usize = shape.n_dim;
        try arena.reset();

        const logits = try arena.allocTensor(&.{ @intCast(m_rows), @intCast(sp.ne) }, .bfloat16);
        const gx: ?qs.Tensor = if (sp.has_gate) try arena.allocTensor(&.{ @intCast(m_rows), @intCast(sp.gate_k) }, .bfloat16) else null;
        const gw: ?qs.Tensor = if (sp.has_gate) try arena.allocTensor(&.{ @intCast(sp.gate_k), 1 }, .bfloat16) else null;

        const inds1 = try allocGuardedTensor(&arena, &.{ @intCast(m_rows), @intCast(sp.nk) }, .uint32, false);
        const scores1 = try allocGuardedTensor(&arena, &.{ @intCast(m_rows), @intCast(sp.nk) }, .bfloat16, false);
        const glogit1: ?GuardedTensor = if (sp.has_gate) try allocGuardedTensor(&arena, &.{@intCast(m_rows)}, .bfloat16, false) else null;

        const inds2 = try allocGuardedTensor(&arena, &.{ @intCast(m_rows), @intCast(sp.nk) }, .uint32, true);
        const scores2 = try allocGuardedTensor(&arena, &.{ @intCast(m_rows), @intCast(sp.nk) }, .bfloat16, true);
        const glogit2: ?GuardedTensor = if (sp.has_gate) try allocGuardedTensor(&arena, &.{@intCast(m_rows)}, .bfloat16, true) else null;

        const seed = @as(u64, row.record_line) * 131 + m_rows * 17;
        harness.fillRouterLogitsBf16(logits.hostSlice(u16).?, m_rows, sp.ne, sp.nk, seed + 1, .recorded_with_ties, &router_branches);
        if (gx) |gxt| fillDeterministicBf16(gxt.hostSlice(u16).?, seed + 2, 0.5);
        if (gw) |gwt| fillDeterministicBf16(gwt.hostSlice(u16).?, seed + 3, 0.5);

        const v1_ins_gate = if (sp.has_gate) [_]qs.Tensor{ logits, gx.?, gw.? } else undefined;
        const v1_ins_plain = [_]qs.Tensor{logits};
        const v1_ins: []const qs.Tensor = if (sp.has_gate) &v1_ins_gate else &v1_ins_plain;
        const v1_outs_gate = if (sp.has_gate) [_]qs.Tensor{ inds1.view, scores1.view, glogit1.?.view } else undefined;
        const v1_outs_plain = [_]qs.Tensor{ inds1.view, scores1.view };
        const v1_outs: []const qs.Tensor = if (sp.has_gate) &v1_outs_gate else &v1_outs_plain;

        var v1 = try compileV1RouterSoftmax(allocator, ctx, row, v1_ins, v1_outs, true);
        defer v1.deinit(allocator);

        {
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            try qmlx.custom_kernel.dispatchPsoRw(ctx.dev, &ctx.pipelines, &enc, v1.pso, v1.gen.shape_infos, v1_ins, v1_outs, shape.grid, shape.tg, null);
            const res = if (sp.has_gate)
                try nax_int8.encodeMoeRouterSoftmaxGate(ctx.dev, &ctx.pipelines, &enc, .{
                    .logits = logits,
                    .gx = gx.?,
                    .gw = gw.?,
                    .inds = inds2.view,
                    .scores = scores2.view,
                    .glogit = glogit2.?.view,
                })
            else
                try nax_int8.encodeMoeRouterSoftmax(ctx.dev, &ctx.pipelines, &enc, .{
                    .logits = logits,
                    .inds = inds2.view,
                    .scores = scores2.view,
                });
            try std.testing.expectEqualStrings(v2_id, res.graph_name);
            try std.testing.expectEqual([3]u32{ shape.grid[0] / shape.tg[0], shape.grid[1], 1 }, res.grid);
            try std.testing.expectEqual(shape.tg, res.tg);
            enc.end();
            _ = try cb.commitAndWait();
        }

        var mis = (try assertGuardedEqualAndUntouched(inds1, inds2, "router.inds")) +
            (try assertGuardedEqualAndUntouched(scores1, scores2, "router.scores"));
        if (sp.has_gate) {
            mis += try assertGuardedEqualAndUntouched(glogit1.?, glogit2.?, "router.glogit");
        }
        try std.testing.expectEqual(@as(usize, 0), mis);

        // Verify independent CPU f64 oracle (exact indices incl. highest-id ties, weights, and gate dot).
        try verifyRouterCpuOracle(
            m_rows,
            sp.ne,
            sp.nk,
            logits.hostSlice(u16).?,
            inds2.view.hostSlice(u32).?,
            scores2.view.hostSlice(u16).?,
            if (gx) |gxt| gxt.hostSlice(u16).? else null,
            if (gw) |gwt| gwt.hostSlice(u16).? else null,
            if (glogit2) |gl2| gl2.view.hostSlice(u16).? else null,
        );

        if (!mut_done) {
            mut_done = true;
            const msl = if (sp.has_gate)
                fusion_gen.nax_int8_moe_router_softmax_gate_k2048_e256_k8_bf16_metal_msl
            else
                fusion_gen.nax_int8_moe_router_softmax_e256_k8_bf16_metal_msl;
            const fn_z = if (sp.has_gate)
                fusion_gen.nax_int8_moe_router_softmax_gate_k2048_e256_k8_bf16_metal_fn
            else
                fusion_gen.nax_int8_moe_router_softmax_e256_k8_bf16_metal_fn;
            const mm = if (sp.has_gate)
                fusion_gen.nax_int8_moe_router_softmax_gate_k2048_e256_k8_bf16_metal_math_mode
            else
                fusion_gen.nax_int8_moe_router_softmax_e256_k8_bf16_metal_math_mode;

            const mut_ctx: RouterMutantCtx = .{
                .has_gate = sp.has_gate,
                .logits = logits,
                .gx = gx,
                .gw = gw,
                .inds = inds2.view,
                .scores = scores2.view,
                .glogit = if (glogit2) |gl2| gl2.view else null,
            };
            const gate_outputs = if (sp.has_gate) [_]harness.OutputPair{
                .{ .name = "router.inds", .v1 = inds1, .v2 = inds2 },
                .{ .name = "router.scores", .v1 = scores1, .v2 = scores2 },
                .{ .name = "router.glogit", .v1 = glogit1.?, .v2 = glogit2.? },
            } else undefined;
            const plain_outputs = [_]harness.OutputPair{
                .{ .name = "router.inds", .v1 = inds1, .v2 = inds2 },
                .{ .name = "router.scores", .v1 = scores1, .v2 = scores2 },
            };
            const outputs: []const harness.OutputPair = if (sp.has_gate) &gate_outputs else &plain_outputs;

            const gate_mutants = [_]harness.MutantExpectation{
                .{
                    .patch = .{
                        .name = "router_tie_break",
                        .site_class = .tie_break,
                        .needle = "const uint best = metal::simd_max(metal::max(metal::max(m.x, m.y), metal::max(m.z, m.w)));",
                        .replacement = "const uint best_hi = metal::simd_max(metal::max(metal::max(m.x, m.y), metal::max(m.z, m.w))) & ~255u; const uint4 m_lo = metal::min(metal::select(uint4(0xFFFFFFFFu), k0, (k0 & ~255u) == best_hi), metal::select(uint4(0xFFFFFFFFu), k1, (k1 & ~255u) == best_hi)); const uint best = metal::simd_min(metal::min(metal::min(m_lo.x, m_lo.y), metal::min(m_lo.z, m_lo.w)));",
                    },
                    .killed_outputs = &.{.{ .output_idx = 0, .min_kills = 1 }},
                    .unchanged_outputs = &.{2},
                },
                .{
                    .patch = .{
                        .name = "router_softmax_reduction",
                        .site_class = .reduction,
                        .needle = "const float lane_sum = (lane == 0u) ? pg0 : ((lane == 1u) ? pg1 : 0.0f);",
                        .replacement = "const float lane_sum = (lane == 0u) ? pg0 : 0.0f;",
                    },
                    .killed_outputs = &.{.{ .output_idx = 1, .min_kills = 1 }},
                    .unchanged_outputs = &.{ 0, 2 },
                },
                .{
                    .patch = .{
                        .name = "router_bf16_round_sum",
                        .site_class = .rounding,
                        .needle = "tot = float(static_cast<bfloat>(metal::simd_shuffle(w, ushort(j)) + tot));",
                        .replacement = "tot = metal::simd_shuffle(w, ushort(j)) + tot;",
                    },
                    .killed_outputs = &.{.{ .output_idx = 1, .min_kills = 1 }},
                    .unchanged_outputs = &.{ 0, 2 },
                },
                .{
                    .patch = .{
                        .name = "router_gate_dot_stride",
                        .site_class = .stride,
                        .needle = "for (uint k = tid - 32u; k < GK; k += (TG - 32u)) {",
                        .replacement = "for (uint k = tid - 32u; k < GK; k += (TG - 32u) * 2u) {",
                    },
                    .killed_outputs = &.{.{ .output_idx = 2, .min_kills = 1 }},
                    .unchanged_outputs = &.{ 0, 1 },
                },
            };
            const plain_mutants = [_]harness.MutantExpectation{
                .{
                    .patch = gate_mutants[0].patch,
                    .killed_outputs = &.{.{ .output_idx = 0, .min_kills = 1 }},
                },
                .{
                    .patch = gate_mutants[1].patch,
                    .killed_outputs = &.{.{ .output_idx = 1, .min_kills = 1 }},
                    .unchanged_outputs = &.{0},
                },
                .{
                    .patch = gate_mutants[2].patch,
                    .killed_outputs = &.{.{ .output_idx = 1, .min_kills = 1 }},
                    .unchanged_outputs = &.{0},
                },
            };
            try harness.runGpuMutantSuite(
                RouterMutantCtx,
                allocator,
                ctx,
                if (sp.has_gate) "L12.router_softmax_gate" else "L29.router_softmax",
                fn_z,
                msl,
                mm,
                outputs,
                if (sp.has_gate) &gate_mutants else &plain_mutants,
                mut_ctx,
                dispatchRouterMutantCtx,
            );
        }

        if (run_timing) {
            var lbl_buf: [160]u8 = undefined;
            const row_label = std.fmt.bufPrint(&lbl_buf, "L{d}:{s}:M{d}", .{ row.record_line, v2_id, m_rows }) catch v2_id;
            const Arm = struct {
                ctx: *qs.Context,
                v1: *const V1Compiled,
                has_gate: bool,
                v1_ins: []const qs.Tensor,
                v1_outs: []const qs.Tensor,
                logits: qs.Tensor,
                gx: ?qs.Tensor,
                gw: ?qs.Tensor,
                inds: qs.Tensor,
                scores: qs.Tensor,
                glogit: ?qs.Tensor,
                grid: [3]u32,
                tg: [3]u32,
                fn encOld(a: @This(), enc: *qs.Encoder) anyerror!void {
                    try qmlx.custom_kernel.dispatchPsoRw(a.ctx.dev, &a.ctx.pipelines, enc, a.v1.pso, a.v1.gen.shape_infos, a.v1_ins, a.v1_outs, a.grid, a.tg, null);
                }
                fn encNew(a: @This(), enc: *qs.Encoder) anyerror!void {
                    if (a.has_gate) {
                        _ = try nax_int8.encodeMoeRouterSoftmaxGate(a.ctx.dev, &a.ctx.pipelines, enc, .{
                            .logits = a.logits,
                            .gx = a.gx.?,
                            .gw = a.gw.?,
                            .inds = a.inds,
                            .scores = a.scores,
                            .glogit = a.glogit.?,
                        });
                    } else {
                        _ = try nax_int8.encodeMoeRouterSoftmax(a.ctx.dev, &a.ctx.pipelines, enc, .{
                            .logits = a.logits,
                            .inds = a.inds,
                            .scores = a.scores,
                        });
                    }
                }
            };
            _ = try harness.runStandardSpeedRow(allocator, speed_gate, ctx, row_label, Arm{
                .ctx = ctx,
                .v1 = &v1,
                .has_gate = sp.has_gate,
                .v1_ins = v1_ins,
                .v1_outs = v1_outs,
                .logits = logits,
                .gx = gx,
                .gw = gw,
                .inds = inds2.view,
                .scores = scores2.view,
                .glogit = if (glogit2) |g| g.view else null,
                .grid = shape.grid,
                .tg = shape.tg,
            }, Arm.encOld, Arm.encNew, &.{}, .{});
        } else {
            std.debug.print(
                "  [RS-0ULP] L{d:<4} {s:<38} M={d:<3} cnt={d:<5} oracle=OK guard=OK mismatches=0 PASS\n",
                .{ row.record_line, row.base_name, m_rows, shape.count },
            );
        }
    }
    try std.testing.expect(mut_done);

    // Full contract-domain comparison vs v1: EVERY M in 1..ROUTER_MAX_M (1..16) for BOTH L29 and L12!
    // Covers:
    //   - Row 0: 256-way exact tie at extreme negative -50.0 -> highest IDs 255..248
    //   - Row 1 (when M >= 2): 250 experts at -inf + 6 finite experts -> slots 6..7 clamp to NE-1 (255)
    //   - Row 2 (when M >= 3): all 256 experts NaN (0x7FC0) -> slots 0..7 clamp to NE-1 (255)
    //   - Alternate rank-1 gw / rank-2 glogit shapes on L12
    for (1..nax_int8.graphs.ROUTER_MAX_M + 1) |sm| {
        try arena.reset();
        const logits = try arena.allocTensor(&.{ @intCast(sm), @intCast(sp.ne) }, .bfloat16);
        const gx: ?qs.Tensor = if (sp.has_gate) try arena.allocTensor(&.{ @intCast(sm), @intCast(sp.gate_k) }, .bfloat16) else null;
        const gw: ?qs.Tensor = if (sp.has_gate) try arena.allocTensor(&.{@intCast(sp.gate_k)}, .bfloat16) else null;
        const inds1 = try allocGuardedTensor(&arena, &.{ @intCast(sm), @intCast(sp.nk) }, .uint32, false);
        const scores1 = try allocGuardedTensor(&arena, &.{ @intCast(sm), @intCast(sp.nk) }, .bfloat16, false);
        const glogit1: ?GuardedTensor = if (sp.has_gate) try allocGuardedTensor(&arena, &.{ @intCast(sm), 1 }, .bfloat16, false) else null;
        const inds2 = try allocGuardedTensor(&arena, &.{ @intCast(sm), @intCast(sp.nk) }, .uint32, true);
        const scores2 = try allocGuardedTensor(&arena, &.{ @intCast(sm), @intCast(sp.nk) }, .bfloat16, true);
        const glogit2: ?GuardedTensor = if (sp.has_gate) try allocGuardedTensor(&arena, &.{ @intCast(sm), 1 }, .bfloat16, true) else null;

        harness.fillRouterLogitsBf16(logits.hostSlice(u16).?, sm, sp.ne, sp.nk, 77700 + sm, .adversarial_all_edges, &router_branches);
        if (gx) |gxt| fillDeterministicBf16(gxt.hostSlice(u16).?, 77800 + sm, 0.5);
        if (gw) |gwt| fillDeterministicBf16(gwt.hostSlice(u16).?, 77900 + sm, 0.5);

        const v1_ins_g = if (sp.has_gate) [_]qs.Tensor{ logits, gx.?, gw.? } else undefined;
        const v1_ins_p = [_]qs.Tensor{logits};
        const v1_ins: []const qs.Tensor = if (sp.has_gate) &v1_ins_g else &v1_ins_p;
        const v1_outs_g = if (sp.has_gate) [_]qs.Tensor{ inds1.view, scores1.view, glogit1.?.view } else undefined;
        const v1_outs_p = [_]qs.Tensor{ inds1.view, scores1.view };
        const v1_outs: []const qs.Tensor = if (sp.has_gate) &v1_outs_g else &v1_outs_p;

        var v1 = try compileV1RouterSoftmax(allocator, ctx, row, v1_ins, v1_outs, false);
        defer v1.deinit(allocator);
        {
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            try qmlx.custom_kernel.dispatchPsoRw(ctx.dev, &ctx.pipelines, &enc, v1.pso, v1.gen.shape_infos, v1_ins, v1_outs, .{ 256, @intCast(sm), 1 }, .{ 256, 1, 1 }, null);
            if (sp.has_gate) {
                _ = try nax_int8.encodeMoeRouterSoftmaxGate(ctx.dev, &ctx.pipelines, &enc, .{
                    .logits = logits,
                    .gx = gx.?,
                    .gw = gw.?,
                    .inds = inds2.view,
                    .scores = scores2.view,
                    .glogit = glogit2.?.view,
                });
            } else {
                _ = try nax_int8.encodeMoeRouterSoftmax(ctx.dev, &ctx.pipelines, &enc, .{
                    .logits = logits,
                    .inds = inds2.view,
                    .scores = scores2.view,
                });
            }
            enc.end();
            _ = try cb.commitAndWait();
        }
        try std.testing.expectEqual(@as(usize, 0), try assertGuardedEqualAndUntouched(inds1, inds2, "router.synth.inds"));
        try std.testing.expectEqual(@as(usize, 0), try assertGuardedEqualAndUntouched(scores1, scores2, "router.synth.scores"));
        if (sp.has_gate) {
            try std.testing.expectEqual(@as(usize, 0), try assertGuardedEqualAndUntouched(glogit1.?, glogit2.?, "router.synth.glogit"));
        }
        // Row 0 all-equal tie must select exact expert IDs 0..7.
        for (0..sp.nk) |k| {
            try std.testing.expectEqual(@as(u32, @intCast(255 - k)), inds2.view.hostSlice(u32).?[k]);
        }
        // Row 1 (-inf with 6 finite): BF16 softmax gives 0.0 for all -inf experts, so highest-index
        // tie-break selects distinct experts {254, 200, 150, 100, 40, 5, 255, 253} (matching stock MLX).
        if (sm >= 2) {
            const want_r1 = [8]u32{ 254, 200, 150, 100, 40, 5, 255, 253 };
            for (0..sp.nk) |k| {
                try std.testing.expectEqual(want_r1[k], inds2.view.hostSlice(u32).?[sp.nk + k]);
            }
        }
        // Row 2 (all NaN) must clamp every slot to 255.
        if (sm >= 3) {
            for (0..sp.nk) |k| {
                try std.testing.expectEqual(@as(u32, 255), inds2.view.hostSlice(u32).?[2 * sp.nk + k]);
            }
        }
    }
    try router_branches.assertAllReached(if (sp.has_gate) "L12.router_softmax_gate" else "L29.router_softmax");
}

// ============================================================================
// 2. L164 (`hint4l_moe_group_small_m_hybrid`, E=256, T_HOT=4)
// ============================================================================

fn compileV1GroupSmallMHybrid(
    allocator: std.mem.Allocator,
    ctx: *qs.Context,
    row: table.DispatchRow,
    ins: []const qs.Tensor,
    outs: []const qs.Tensor,
    assert_pipeline: bool,
) !V1Compiled {
    const sp = row.group_small_m_hybrid orelse return error.MissingGroupSmallMHybridSpec;
    const in_names = [_][]const u8{"INDS"};
    const out_names = [_][]const u8{ "ACTIVE_EXP", "EXP_OFF", "NUM_ACTIVE", "SORTED_PAIR", "INV_PAIR", "HOT_TILES", "HOT_META" };
    const desc: qmlx.custom_kernel.KernelDesc = .{
        .name = row.base_name,
        .input_names = &in_names,
        .output_names = &out_names,
        .source = v1_hint4l_moe_src,
        .header = sp.v1_defines,
        .atomic_outputs = false,
        .math_mode = toQsMathMode(row.math_mode),
    };
    const targs = [_]qmlx.custom_kernel.TemplateBinding{
        .{ .name = "E", .value = .{ .int = @intCast(sp.e_cnt) } },
        .{ .name = "T_HOT", .value = .{ .int = @intCast(sp.t_hot) } },
    };
    var gen = try qmlx.custom_kernel.generateSource(allocator, desc, ins, outs, &targs);
    errdefer gen.deinit(allocator);
    if (assert_pipeline) try assertPipelineMatches(row.pipeline, gen.fn_name_z);
    const pso = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{
        .fn_name_z = gen.fn_name_z,
        .msl_source = gen.source,
        .math_mode = desc.math_mode,
    });
    return .{ .gen = gen, .pso = pso };
}

fn verifyHybridCpuOracle(
    inds: []const u32,
    e_cnt: u32,
    t_hot: u32,
    active_exp: []const u32,
    exp_off: []const u32,
    num_active: []const u32,
    sorted_pair: []const u32,
    inv_pair: []const u32,
    hot_tiles: []const u32,
    hot_meta: []const u32,
) !void {
    const Entry = struct { cnt: u32, ex: u32 };
    var entries: [256]Entry = undefined;
    for (0..256) |e| entries[e] = .{ .cnt = 0, .ex = @intCast(e) };
    for (inds) |ex| {
        if (ex < e_cnt) entries[ex].cnt += 1;
    }
    std.mem.sort(Entry, &entries, {}, struct {
        fn lt(_: void, a: Entry, b: Entry) bool {
            return (a.cnt > b.cnt) or (a.cnt == b.cnt and a.ex < b.ex);
        }
    }.lt);

    var want_u: u32 = 0;
    var want_p: u32 = 0;
    var want_hot: u32 = 0;
    var want_ht: u32 = 0;
    var off_by_ex: [256]u32 = @splat(0);
    for (entries) |ent| {
        if (ent.cnt == 0) break;
        try std.testing.expectEqual(ent.ex, active_exp[want_u]);
        try std.testing.expectEqual(want_p, exp_off[want_u]);
        off_by_ex[ent.ex] = want_p;
        if (ent.cnt >= t_hot) {
            want_hot += 1;
            const n_tiles = (ent.cnt + 63) >> 6;
            for (0..n_tiles) |t| {
                const dst = (want_ht + @as(u32, @intCast(t))) * 4;
                const p_t = want_p + @as(u32, @intCast(t)) * 64;
                const cnt_t = @min(@as(u32, 64), ent.cnt - @as(u32, @intCast(t)) * 64);
                try std.testing.expectEqual(ent.ex, hot_tiles[dst + 0]);
                try std.testing.expectEqual(p_t, hot_tiles[dst + 1]);
                try std.testing.expectEqual(cnt_t, hot_tiles[dst + 2]);
                try std.testing.expectEqual(@as(u32, 0), hot_tiles[dst + 3]);
            }
            want_ht += n_tiles;
        }
        want_u += 1;
        want_p += ent.cnt;
    }
    try std.testing.expectEqual(want_u, num_active[0]);
    try std.testing.expectEqual(want_p, exp_off[want_u]);
    try std.testing.expectEqual(want_hot, hot_meta[0]);
    try std.testing.expectEqual(want_ht, hot_meta[1]);

    // Verify ascending-pair sorted_pair & inv_pair (and OOB inv_pair == 0).
    for (inds, 0..) |ex, p| {
        if (ex >= e_cnt) {
            try std.testing.expectEqual(@as(u32, 0), inv_pair[p]);
        } else {
            const wp = off_by_ex[ex];
            off_by_ex[ex] = wp + 1;
            try std.testing.expectEqual(@as(u32, @intCast(p)), sorted_pair[wp]);
            try std.testing.expectEqual(wp, inv_pair[p]);
        }
    }
}

fn dispatchMutatedGroupHybrid(
    ctx: *qs.Context,
    pso: qs.Pipeline,
    spec: nax_int8.GroupSmallMHybridSpec,
) !void {
    const rg = nax_int8.moe_route_gate;
    const facts: qs.op_contract.Facts(rg.GroupSmallMHybridArg) = .init(.{
        .inds = spec.inds.facts(),
        .active_exp = spec.active_exp.facts(),
        .exp_off = spec.exp_off.facts(),
        .num_active = spec.num_active.facts(),
        .sorted_pair = spec.sorted_pair.facts(),
        .inv_pair = spec.inv_pair.facts(),
        .hot_tiles = spec.hot_tiles.facts(),
        .hot_meta = spec.hot_meta.facts(),
    });
    const v = try qs.op_contract.validate(&rg.GROUP_SMALL_M_HYBRID_CONTRACT, .metal, &facts, {});
    const p: nax_int8.graphs.MoeGroupSmallMParams = .{ .total_pairs = v.dims.total_pairs };
    var cb = try ctx.beginCommandBuffer(false);
    var enc = try cb.beginCompute();
    try enc.bindPipeline(v.ticket(), pso);
    const root = nax_int8.graphs.graph_nax_int8_moe_group_small_m_hybrid_e256_th4.single;
    try enc.setTensorReadOnly(spec.inds, comptime nax_int8.dispatch.bufSlot(root, "inds"));
    try enc.setTensor(spec.active_exp, comptime nax_int8.dispatch.bufSlot(root, "active_exp"));
    try enc.setTensor(spec.exp_off, comptime nax_int8.dispatch.bufSlot(root, "exp_off"));
    try enc.setTensor(spec.num_active, comptime nax_int8.dispatch.bufSlot(root, "num_active"));
    try enc.setTensor(spec.sorted_pair, comptime nax_int8.dispatch.bufSlot(root, "sorted_pair"));
    try enc.setTensor(spec.inv_pair, comptime nax_int8.dispatch.bufSlot(root, "inv_pair"));
    try enc.setTensor(spec.hot_tiles, comptime nax_int8.dispatch.bufSlot(root, "hot_tiles"));
    try enc.setTensor(spec.hot_meta, comptime nax_int8.dispatch.bufSlot(root, "hot_meta"));
    try enc.setValue(nax_int8.graphs.MoeGroupSmallMParams, &p, comptime nax_int8.dispatch.paramsSlot(root));
    try enc.launchThreadgroups(v.ticket(), .{ 1, 1, 1 }, .{ 256, 1, 1 });
    enc.end();
    _ = try cb.commitAndWait();
}

fn verifyHybridHotThresholdExact(outputs: []const harness.OutputPair) !void {
    const ht1 = outputs[5].v1.view.hostSlice(u32).?;
    const ht2 = outputs[5].v2.view.hostSlice(u32).?;
    const hm1 = outputs[6].v1.view.hostSlice(u32).?;
    const hm2 = outputs[6].v2.view.hostSlice(u32).?;
    const tot_hot = hm1[0];
    const tot_ht = hm1[1];
    // Expert 11 (c == 4 == T_HOT) is deterministically the sole smallest hot expert, so
    // mutating `c >= T_HOT` -> `c > T_HOT` drops both counts by exactly 1, preserves all
    // preceding tiles, and leaves expert 11's final tile slot untouched at SENTINEL_U32_V2.
    try std.testing.expectEqual(tot_hot - 1, hm2[0]);
    try std.testing.expectEqual(tot_ht - 1, hm2[1]);
    for (0..(tot_ht - 1) * 4) |k| try std.testing.expectEqual(ht1[k], ht2[k]);
    try std.testing.expectEqual(harness.PLANTED_EXP_HOT_EXACT, ht1[(tot_ht - 1) * 4]);
    try std.testing.expectEqual(harness.SENTINEL_U32_V2, ht2[(tot_ht - 1) * 4]);
}

fn dispatchGroupHybridMutantCtx(ctx: *qs.Context, pso: qs.Pipeline, spec: nax_int8.GroupSmallMHybridSpec) !void {
    try dispatchMutatedGroupHybrid(ctx, pso, spec);
}

fn verifyGroupSmallMHybridCase(
    allocator: std.mem.Allocator,
    ctx: *qs.Context,
    arena: *qs.Arena,
    row: table.DispatchRow,
    total_pairs: u32,
    shape_count: u32,
    run_mutant: bool,
    comptime run_timing: bool,
    speed_gate: ?*harness.SpeedGate,
    label: []const u8,
    route_branches: *harness.BranchTracker(harness.RouteIndsBranch),
) !void {
    const sp = row.group_small_m_hybrid orelse return error.MissingGroupSmallMHybridSpec;
    const v2_id = row.v2_graph orelse return error.MissingV2Graph;
    const rg = nax_int8.moe_route_gate;
    const max_u: u32 = @min(sp.e_cnt, total_pairs);
    const max_ht: u32 = rg.hybridMaxHotTiles(total_pairs);
    try arena.reset();

    const inds = try arena.allocTensor(&.{@intCast(total_pairs)}, .uint32);
    const ae1 = try allocGuardedTensor(arena, &.{@intCast(max_u)}, .uint32, false);
    const eo1 = try allocGuardedTensor(arena, &.{@intCast(max_u + 1)}, .uint32, false);
    const na1 = try allocGuardedTensor(arena, &.{1}, .uint32, false);
    const sp1 = try allocGuardedTensor(arena, &.{@intCast(total_pairs)}, .uint32, false);
    const ip1 = try allocGuardedTensor(arena, &.{@intCast(total_pairs)}, .uint32, false);
    const ht1 = try allocGuardedTensor(arena, &.{ @intCast(max_ht), 4 }, .uint32, false);
    const hm1 = try allocGuardedTensor(arena, &.{2}, .uint32, false);

    const ae2 = try allocGuardedTensor(arena, &.{@intCast(max_u)}, .uint32, true);
    const eo2 = try allocGuardedTensor(arena, &.{@intCast(max_u + 1)}, .uint32, true);
    const na2 = try allocGuardedTensor(arena, &.{1}, .uint32, true);
    const sp2 = try allocGuardedTensor(arena, &.{@intCast(total_pairs)}, .uint32, true);
    const ip2 = try allocGuardedTensor(arena, &.{@intCast(total_pairs)}, .uint32, true);
    const ht2 = try allocGuardedTensor(arena, &.{ @intCast(max_ht), 4 }, .uint32, true);
    const hm2 = try allocGuardedTensor(arena, &.{2}, .uint32, true);

    const ind_s = inds.hostSlice(u32).?;
    harness.fillRouteInds(ind_s, .{
        .e_cnt = sp.e_cnt,
        .hot_thresh = sp.t_hot,
        .tile_bm = 64,
        .seed = @as(u64, row.record_line) * 193 +% @as(u64, total_pairs),
    }, route_branches);

    const v1_ins = [_]qs.Tensor{inds};
    const v1_outs = [_]qs.Tensor{ ae1.view, eo1.view, na1.view, sp1.view, ip1.view, ht1.view, hm1.view };
    const v2_spec: nax_int8.GroupSmallMHybridSpec = .{
        .inds = inds,
        .active_exp = ae2.view,
        .exp_off = eo2.view,
        .num_active = na2.view,
        .sorted_pair = sp2.view,
        .inv_pair = ip2.view,
        .hot_tiles = ht2.view,
        .hot_meta = hm2.view,
    };

    var v1 = try compileV1GroupSmallMHybrid(allocator, ctx, row, &v1_ins, &v1_outs, shape_count > 0);
    defer v1.deinit(allocator);

    const grid: [3]u32 = .{ 256, 1, 1 };
    const tg: [3]u32 = .{ 256, 1, 1 };
    {
        var cb = try ctx.beginCommandBuffer(false);
        var enc = try cb.beginCompute();
        try qmlx.custom_kernel.dispatchPsoRw(ctx.dev, &ctx.pipelines, &enc, v1.pso, v1.gen.shape_infos, &v1_ins, &v1_outs, grid, tg, null);
        const res = try nax_int8.encodeMoeGroupSmallMHybrid(ctx.dev, &ctx.pipelines, &enc, v2_spec);
        try std.testing.expectEqualStrings(v2_id, res.graph_name);
        try std.testing.expectEqual([3]u32{ 1, 1, 1 }, res.grid);
        try std.testing.expectEqual(tg, res.tg);
        enc.end();
        _ = try cb.commitAndWait();
    }

    // Compare scalar totals FIRST before indexing, then verify EVERY written prefix,
    // EVERY unwritten logical slot (distinct sentinel), and EVERY guard tail on all 7 outputs.
    const tot_u = na1.view.hostSlice(u32).?[0];
    try std.testing.expectEqual(tot_u, na2.view.hostSlice(u32).?[0]);
    try std.testing.expect(tot_u <= max_u);
    if (total_pairs >= 512) try std.testing.expectEqual(@as(u32, 256), tot_u);
    const tot_hot = hm1.view.hostSlice(u32).?[0];
    const tot_ht = hm1.view.hostSlice(u32).?[1];
    try std.testing.expectEqual(tot_hot, hm2.view.hostSlice(u32).?[0]);
    try std.testing.expectEqual(tot_ht, hm2.view.hostSlice(u32).?[1]);
    try std.testing.expect(tot_ht <= max_ht);
    const tot_p = eo1.view.hostSlice(u32).?[tot_u];
    try std.testing.expectEqual(tot_p, eo2.view.hostSlice(u32).?[tot_u]);
    try std.testing.expect(tot_p <= total_pairs);

    const all_outputs = [_]harness.OutputPair{
        .{ .name = "hybrid.active_exp", .v1 = ae1, .v2 = ae2, .written_elems = tot_u },
        .{ .name = "hybrid.exp_off", .v1 = eo1, .v2 = eo2, .written_elems = tot_u + 1 },
        .{ .name = "hybrid.num_active", .v1 = na1, .v2 = na2, .written_elems = 1 },
        .{ .name = "hybrid.sorted_pair", .v1 = sp1, .v2 = sp2, .written_elems = tot_p },
        .{ .name = "hybrid.inv_pair", .v1 = ip1, .v2 = ip2 },
        .{ .name = "hybrid.hot_tiles", .v1 = ht1, .v2 = ht2, .written_elems = tot_ht * 4 },
        .{ .name = "hybrid.hot_meta", .v1 = hm1, .v2 = hm2, .written_elems = 2 },
    };
    try harness.verifyAllOutputsExact(&all_outputs, "L164.v1_vs_v2");

    // Independent pure-Zig exact integer oracle on ALL 7 outputs.
    try verifyHybridCpuOracle(
        ind_s,
        sp.e_cnt,
        sp.t_hot,
        ae2.view.hostSlice(u32).?,
        eo2.view.hostSlice(u32).?,
        na2.view.hostSlice(u32).?,
        sp2.view.hostSlice(u32).?,
        ip2.view.hostSlice(u32).?,
        ht2.view.hostSlice(u32).?,
        hm2.view.hostSlice(u32).?,
    );

    if (run_mutant) {
        const msl = fusion_gen.nax_int8_moe_group_small_m_hybrid_e256_th4_metal_msl;
        const fn_z = fusion_gen.nax_int8_moe_group_small_m_hybrid_e256_th4_metal_fn;
        const mm = fusion_gen.nax_int8_moe_group_small_m_hybrid_e256_th4_metal_math_mode;

        const hybrid_mutants = [_]harness.MutantExpectation{
            .{
                .patch = .{
                    .name = "hybrid_e_upper_bound",
                    .site_class = .bounds,
                    .needle = "if (ex < E) {\n                metal::atomic_fetch_add_explicit(&smem.hist.cnt[ex], 1u, metal::memory_order_relaxed);",
                    .replacement = "if (ex < E - 1u) {\n                metal::atomic_fetch_add_explicit(&smem.hist.cnt[ex], 1u, metal::memory_order_relaxed);",
                },
                .killed_outputs = &.{
                    .{ .output_idx = 0, .min_kills = 1 },
                    .{ .output_idx = 1, .min_kills = 1 },
                    .{ .output_idx = 2, .min_kills = 1 },
                    .{ .output_idx = 5, .min_kills = 1 },
                    .{ .output_idx = 6, .min_kills = 2 },
                },
                .min_total_kills = 6,
            },
            .{
                .patch = .{
                    .name = "hybrid_hot_threshold",
                    .site_class = .threshold,
                    .needle = "const uint is_hot = (c >= T_HOT) ? 1u : 0u;",
                    .replacement = "const uint is_hot = (c > T_HOT) ? 1u : 0u;",
                },
                .killed_outputs = &.{.{ .output_idx = 6, .min_kills = 2 }},
                .min_total_kills = 2,
                .unchanged_outputs = &.{ 0, 1, 2, 3, 4 },
                .extra_check = verifyHybridHotThresholdExact,
            },
            .{
                .patch = .{
                    .name = "hybrid_tie_break",
                    .site_class = .tie_break,
                    .needle = "const bool a_before_b = (ca > cb) || (ca == cb && ea < eb);",
                    .replacement = "const bool a_before_b = (ca > cb) || (ca == cb && ea > eb);",
                },
                .killed_outputs = &.{
                    .{ .output_idx = 0, .min_kills = 1 },
                    .{ .output_idx = 3, .min_kills = 1 },
                },
                .min_total_kills = 2,
            },
        };
        try harness.runGpuMutantSuite(
            nax_int8.GroupSmallMHybridSpec,
            allocator,
            ctx,
            "L164.group_small_m_hybrid",
            fn_z,
            msl,
            mm,
            &all_outputs,
            &hybrid_mutants,
            v2_spec,
            dispatchGroupHybridMutantCtx,
        );
    }

    if (run_timing and shape_count > 0) {
        var lbl_buf: [160]u8 = undefined;
        const row_label = std.fmt.bufPrint(&lbl_buf, "L{d}:{s}:P{d}", .{ row.record_line, v2_id, total_pairs }) catch v2_id;
        const Arm = struct {
            ctx: *qs.Context,
            v1: *const V1Compiled,
            v1_ins: []const qs.Tensor,
            v1_outs: []const qs.Tensor,
            v2_spec: nax_int8.GroupSmallMHybridSpec,
            grid: [3]u32,
            tg: [3]u32,
            fn encOld(a: @This(), enc: *qs.Encoder) anyerror!void {
                try qmlx.custom_kernel.dispatchPsoRw(a.ctx.dev, &a.ctx.pipelines, enc, a.v1.pso, a.v1.gen.shape_infos, a.v1_ins, a.v1_outs, a.grid, a.tg, null);
            }
            fn encNew(a: @This(), enc: *qs.Encoder) anyerror!void {
                _ = try nax_int8.encodeMoeGroupSmallMHybrid(a.ctx.dev, &a.ctx.pipelines, enc, a.v2_spec);
            }
        };
        _ = try harness.runStandardSpeedRow(allocator, speed_gate.?, ctx, row_label, Arm{
            .ctx = ctx,
            .v1 = &v1,
            .v1_ins = &v1_ins,
            .v1_outs = &v1_outs,
            .v2_spec = v2_spec,
            .grid = grid,
            .tg = tg,
        }, Arm.encOld, Arm.encNew, &.{}, .{});
    } else {
        std.debug.print(
            "  [RS-0ULP] L{d:<4} {s:<38} {s:<9} P={d:<4} active={d:<3} hot={d:<2}/{d:<2} oracle=OK guard=OK mis=0 PASS\n",
            .{ row.record_line, row.base_name, label, total_pairs, tot_u, hm2.view.hostSlice(u32).?[0], tot_ht },
        );
    }
}

fn verifyGroupSmallMHybridRow(
    allocator: std.mem.Allocator,
    ctx: *qs.Context,
    row: table.DispatchRow,
    comptime run_timing: bool,
    speed_gate: *harness.SpeedGate,
) !void {
    _ = row.v2_graph orelse return error.MissingV2Graph;
    var arena = try ctx.createArena(16 * 1024 * 1024);
    defer arena.deinit();

    var mut_done = false;
    var route_branches: harness.BranchTracker(harness.RouteIndsBranch) = .{};

    for (row.shapes) |shape| {
        try verifyGroupSmallMHybridCase(
            allocator,
            ctx,
            &arena,
            row,
            shape.n_dim,
            shape.count,
            !mut_done,
            run_timing,
            if (run_timing) speed_gate else null,
            "recorded",
            &route_branches,
        );
        mut_done = true;
    }
    try std.testing.expect(mut_done);

    // Synthetic full-contract domain coverage across small P (< 256, max_u = P < E),
    // chunk boundaries (512, 513), max_ht saturation (1024), and max (8192) with full 0..255 IDs,
    // all-256-active, 1/2/3-tile hot experts, and OOB IDs at small & large P.
    const synth_ps = [_]u32{ 1, 2, 31, 99, 255, 512, 513, 1024, nax_int8.graphs.ROUTE_HYBRID_MAX_PAIRS };
    for (synth_ps) |sp_p| {
        try verifyGroupSmallMHybridCase(
            allocator,
            ctx,
            &arena,
            row,
            sp_p,
            0,
            false,
            false,
            null,
            "synth",
            &route_branches,
        );
    }
    try route_branches.assertAllReached("L164.group_small_m_hybrid");
}

pub fn runRouterSortPerRowVerification(comptime run_timing: bool) !void {
    if (run_timing) try harness.initSpeedGate();
    var speed_done = false;
    defer if (run_timing and !speed_done) harness.unwindSpeedGate();

    const allocator = std.testing.allocator;
    var ctx = try qs.Context.init(allocator);
    defer ctx.deinit();
    if (ctx.dev.vt.kind != .metal) return error.SkipZigTest;

    const mode_label: []const u8 = if (run_timing) "0-ULP + standard per-row speed gate" else "0-ULP Parity + Oracle + Mutants Only";
    std.debug.print("\n=== TurboNAX PR #7 Decode Router/Sort Served-Dispatch Verification ({s}) ===\n", .{mode_label});

    try verifyStockTies(&ctx);

    var checked: usize = 0;
    var visited_timed_shapes: usize = 0;
    var speed_gate: harness.SpeedGate = .{};
    for (table.ROWS) |row| {
        if (row.v2_graph == null) continue;
        switch (row.family) {
            .moe_router_softmax => {
                try verifyRouterSoftmaxRow(allocator, &ctx, row, run_timing, &speed_gate);
                visited_timed_shapes += row.shapes.len;
                checked += 1;
            },
            .moe_group_small_m_hybrid => {
                try verifyGroupSmallMHybridRow(allocator, &ctx, row, run_timing, &speed_gate);
                for (row.shapes) |sh| {
                    if (sh.count > 0) visited_timed_shapes += 1;
                }
                checked += 1;
            },
            else => {},
        }
    }
    const EXPECTED_ROUTER_SORT_ROWS: usize = comptime blk: {
        @setEvalBranchQuota(200_000);
        var n: usize = 0;
        for (table.ROWS) |row| {
            if (row.v2_graph == null) continue;
            switch (row.family) {
                .moe_router_softmax => n += row.shapes.len,
                .moe_group_small_m_hybrid => {
                    for (row.shapes) |sh| {
                        if (sh.count > 0) n += 1;
                    }
                },
                else => {},
            }
        }
        break :blk n;
    };
    try std.testing.expectEqual(@as(usize, 3), checked);
    try harness.expectVisitedShapes(EXPECTED_ROUTER_SORT_ROWS, visited_timed_shapes);
    if (run_timing) {
        try speed_gate.finish(EXPECTED_ROUTER_SORT_ROWS, "router_sort");
        try harness.doneSpeedGate();
        speed_done = true;
    } else {
        std.debug.print("[RS-GATE-SUMMARY] router_sort_rows_verified={d}/3 PASS\n", .{checked});
    }
}
