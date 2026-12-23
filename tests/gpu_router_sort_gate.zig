// SPDX-License-Identifier: Apache-2.0
//! Served-Dispatch Per-Row Verification & Paired A/B/B/A Gate for Decode Router/Sort (PR #7):
//!   - `L12` `mlxserve_moe_router_softmax_gate` -> `nax_int8_moe_router_softmax_gate_k2048_e256_k8_bf16`
//!   - `L29` `mlxserve_moe_router_softmax`      -> `nax_int8_moe_router_softmax_e256_k8_bf16`
//!   - `L164` `hint4l_moe_group_small_m_hybrid` -> `nax_int8_moe_group_small_m_hybrid_e256_th4`
//!
//! For every covered row:
//!   1. Compiles verbatim v1 Metal sources via `qs.custom_kernel.generateSource` (`L12`/`L29`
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
const nax_int8 = @import("turbonax_nax_int8");
const fusion_gen = @import("turbonax_fusion_generated");
const table = @import("generated_served_dispatch_table.zig");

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

const GUARD_ELEMS: usize = 256;
const SENTINEL_BF16_V1: u16 = 0x5A5A;
const SENTINEL_BF16_V2: u16 = 0xA5A5;
const SENTINEL_U32_V1: u32 = 0x5A5A5A5A;
const SENTINEL_U32_V2: u32 = 0xA5A5A5A5;

const ABBA_WARMUP: usize = 2;
const ABBA_ROUNDS: usize = 3;
const ABBA_ITERS_PER_ROUND: usize = 7;
const ABBA_CALLS_PER_ARM: usize = ABBA_ROUNDS * ABBA_ITERS_PER_ROUND * 2; // 42 calls/arm

fn f32ToBf16Bits(x: f32) u16 {
    const bits: u32 = @bitCast(x);
    const lsb: u32 = (bits >> 16) & 1;
    const rounded: u32 = bits +% 0x7fff +% lsb;
    return @intCast(rounded >> 16);
}

fn bf16BitsToF32(b: u16) f32 {
    return @bitCast(@as(u32, b) << 16);
}

fn bf16Ulp(x: f64) f64 {
    const ax = @abs(x);
    const min_subnormal = std.math.ldexp(@as(f64, 1.0), -133);
    if (ax <= std.math.ldexp(@as(f64, 1.0), -126)) return min_subnormal;
    const exp: i32 = @intFromFloat(@floor(@log2(ax)));
    return std.math.ldexp(@as(f64, 1.0), exp - 7);
}

fn splitmix64(x: u64) u64 {
    var z = x +% 0x9e3779b97f4a7c15;
    z = (z ^ (z >> 30)) *% 0xbf58476d1ce4e5b9;
    z = (z ^ (z >> 27)) *% 0x94d049bb133111eb;
    return z ^ (z >> 31);
}

fn fillDeterministicBf16(dst: []u16, seed: u64, scale: f32) void {
    for (dst, 0..) |*slot, i| {
        const r = splitmix64(seed +% @as(u64, @intCast(i)));
        const u: f32 = @as(f32, @floatFromInt(r & 0xFFFF)) / 32768.0 - 1.0;
        slot.* = f32ToBf16Bits(u * scale);
    }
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

const GuardedTensor = struct {
    raw: qs.Tensor,
    view: qs.Tensor,
    elems: usize,
};

fn allocGuardedTensor(
    arena: *qs.Arena,
    logical_shape: []const i32,
    dtype: qs.DType,
    is_v2: bool,
) !GuardedTensor {
    var elems: usize = 1;
    for (logical_shape) |d| elems *= @intCast(d);
    const total = elems + GUARD_ELEMS;
    const raw = try arena.allocTensor(&.{@intCast(total)}, dtype);
    switch (dtype) {
        .bfloat16 => @memset(raw.hostSlice(u16).?, if (is_v2) SENTINEL_BF16_V2 else SENTINEL_BF16_V1),
        .uint32 => @memset(raw.hostSlice(u32).?, if (is_v2) SENTINEL_U32_V2 else SENTINEL_U32_V1),
        else => return error.UnsupportedDType,
    }
    var view = try qs.Tensor.initContiguous(raw.mtlBuf(), raw.byteOffset(), raw.hostPtr(), logical_shape, dtype);
    view.owner = raw.owner;
    return .{ .raw = raw, .view = view, .elems = elems };
}

fn assertGuardedEqualAndUntouched(
    a: GuardedTensor,
    b: GuardedTensor,
    dtype: qs.DType,
    label: []const u8,
) !usize {
    try std.testing.expectEqual(a.elems, b.elems);
    var mis: usize = 0;
    switch (dtype) {
        .bfloat16 => {
            const sa = a.view.hostSlice(u16).?;
            const sb = b.view.hostSlice(u16).?;
            for (sa, sb, 0..) |va, vb, idx| {
                if (va != vb) {
                    if (mis < 3) {
                        std.debug.print("  [MISMATCH {s}] idx={d} v1=0x{x:0>4} v2=0x{x:0>4}\n", .{ label, idx, va, vb });
                    }
                    mis += 1;
                }
            }
            for (a.raw.hostSlice(u16).?[a.elems..]) |v| try std.testing.expectEqual(SENTINEL_BF16_V1, v);
            for (b.raw.hostSlice(u16).?[b.elems..]) |v| try std.testing.expectEqual(SENTINEL_BF16_V2, v);
        },
        .uint32 => {
            const sa = a.view.hostSlice(u32).?;
            const sb = b.view.hostSlice(u32).?;
            for (sa, sb, 0..) |va, vb, idx| {
                if (va != vb) {
                    if (mis < 3) {
                        std.debug.print("  [MISMATCH {s}] idx={d} v1={d} (0x{x:0>8}) v2={d} (0x{x:0>8})\n", .{ label, idx, va, va, vb, vb });
                    }
                    mis += 1;
                }
            }
            for (a.raw.hostSlice(u32).?[a.elems..]) |v| try std.testing.expectEqual(SENTINEL_U32_V1, v);
            for (b.raw.hostSlice(u32).?[b.elems..]) |v| try std.testing.expectEqual(SENTINEL_U32_V2, v);
        },
        else => return error.UnsupportedDType,
    }
    return mis;
}

/// Counts kills strictly on cells written by v1 (ignoring V1 sentinel) where the mutant wrote
/// a distinct non-sentinel value (never counting unwritten V2 sentinel bytes as kills), while
/// still verifying guard tails remain untouched.
fn countNonSentinelMutantKills(
    v1_out: GuardedTensor,
    mut_out: GuardedTensor,
    dtype: qs.DType,
) !usize {
    try std.testing.expectEqual(v1_out.elems, mut_out.elems);
    var kills: usize = 0;
    switch (dtype) {
        .bfloat16 => {
            const sa = v1_out.view.hostSlice(u16).?;
            const sb = mut_out.view.hostSlice(u16).?;
            for (sa, sb) |va, vb| {
                if (va != SENTINEL_BF16_V1 and vb != SENTINEL_BF16_V2 and va != vb) kills += 1;
            }
            for (v1_out.raw.hostSlice(u16).?[v1_out.elems..]) |v| try std.testing.expectEqual(SENTINEL_BF16_V1, v);
            for (mut_out.raw.hostSlice(u16).?[mut_out.elems..]) |v| try std.testing.expectEqual(SENTINEL_BF16_V2, v);
        },
        .uint32 => {
            const sa = v1_out.view.hostSlice(u32).?;
            const sb = mut_out.view.hostSlice(u32).?;
            for (sa, sb) |va, vb| {
                if (va != SENTINEL_U32_V1 and vb != SENTINEL_U32_V2 and va != vb) kills += 1;
            }
            for (v1_out.raw.hostSlice(u32).?[v1_out.elems..]) |v| try std.testing.expectEqual(SENTINEL_U32_V1, v);
            for (mut_out.raw.hostSlice(u32).?[mut_out.elems..]) |v| try std.testing.expectEqual(SENTINEL_U32_V2, v);
        },
        else => return error.UnsupportedDType,
    }
    return kills;
}

fn compileMutatedV2Pso(
    allocator: std.mem.Allocator,
    ctx: *qs.Context,
    fn_name_z: [:0]const u8,
    msl_source: []const u8,
    math_mode: qs.MathMode,
    needle: []const u8,
    replacement: []const u8,
) !qs.Pipeline {
    const hits = std.mem.count(u8, msl_source, needle);
    if (hits == 0) return error.MutantNeedleNotFound;
    if (hits != 1) return error.MutantNeedleAmbiguous;
    const pos = std.mem.indexOf(u8, msl_source, needle).?;
    const mut_src = try allocator.alloc(u8, msl_source.len - needle.len + replacement.len);
    defer allocator.free(mut_src);
    @memcpy(mut_src[0..pos], msl_source[0..pos]);
    @memcpy(mut_src[pos .. pos + replacement.len], replacement);
    @memcpy(mut_src[pos + replacement.len ..], msl_source[pos + needle.len ..]);
    return ctx.pipelines.getOrCompile(ctx.dev, mut_src, fn_name_z, math_mode);
}

fn medianUs(samples: []f64) f64 {
    std.mem.sort(f64, samples, {}, std.sort.asc(f64));
    const n = samples.len;
    return if ((n & 1) == 1) samples[n / 2] else 0.5 * (samples[n / 2 - 1] + samples[n / 2]);
}

const V1Compiled = struct {
    gen: qs.custom_kernel.GeneratedKernel,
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
    const desc: qs.custom_kernel.KernelDesc = .{
        .name = row.base_name,
        .input_names = if (sp.has_gate) &gate_in else &plain_in,
        .output_names = if (sp.has_gate) &gate_out else &plain_out,
        .source = v1_src,
        .header = "",
        .atomic_outputs = false,
        .math_mode = toQsMathMode(row.math_mode),
    };
    const plain_targs = [_]qs.custom_kernel.TemplateBinding{
        .{ .name = "TOUT", .value = .{ .dtype = .bfloat16 } },
        .{ .name = "NE", .value = .{ .int = @intCast(sp.ne) } },
        .{ .name = "NK", .value = .{ .int = @intCast(sp.nk) } },
        .{ .name = "TG", .value = .{ .int = @intCast(sp.tg) } },
        .{ .name = "NORM", .value = .{ .int = @intFromBool(sp.norm) } },
    };
    const gate_targs = [_]qs.custom_kernel.TemplateBinding{
        .{ .name = "GK", .value = .{ .int = @intCast(sp.gate_k) } },
        .{ .name = "TOUT", .value = .{ .dtype = .bfloat16 } },
        .{ .name = "NE", .value = .{ .int = @intCast(sp.ne) } },
        .{ .name = "NK", .value = .{ .int = @intCast(sp.nk) } },
        .{ .name = "TG", .value = .{ .int = @intCast(sp.tg) } },
        .{ .name = "NORM", .value = .{ .int = @intFromBool(sp.norm) } },
    };
    var gen = try qs.custom_kernel.generateSource(
        allocator,
        desc,
        ins,
        outs,
        if (sp.has_gate) &gate_targs else &plain_targs,
    );
    errdefer gen.deinit(allocator);
    if (check_pipeline_name) try assertPipelineMatches(row.pipeline, gen.fn_name_z);
    const pso = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{
        .fn_name_z = gen.fn_name_z,
        .msl_source = gen.source,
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

        // Exact top-K with lowest-index tie-break.
        var used: [256]bool = @splat(false);
        var want_inds: [8]u32 = undefined;
        var want_raw_w: [8]f64 = undefined;
        var w_tot: f64 = 0.0;
        for (0..nk) |k| {
            var best_v: f64 = -std.math.inf(f64);
            var best_i: usize = ne - 1;
            for (0..ne) |e| {
                if (used[e]) continue;
                if (vals[e] > best_v) {
                    best_v = vals[e];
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

fn timeRouterSoftmaxUs(
    ctx: *qs.Context,
    comptime is_v2: bool,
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
) !f64 {
    var cb = try ctx.beginCommandBuffer(true);
    var enc = try cb.beginCompute();
    if (is_v2) {
        if (has_gate) {
            _ = try nax_int8.encodeMoeRouterSoftmaxGate(ctx.dev, &ctx.pipelines, &enc, .{
                .logits = logits,
                .gx = gx.?,
                .gw = gw.?,
                .inds = inds,
                .scores = scores,
                .glogit = glogit.?,
            });
        } else {
            _ = try nax_int8.encodeMoeRouterSoftmax(ctx.dev, &ctx.pipelines, &enc, .{
                .logits = logits,
                .inds = inds,
                .scores = scores,
            });
        }
    } else {
        try qs.custom_kernel.dispatchPsoRw(ctx.dev, &ctx.pipelines, &enc, v1.pso, v1.gen.shape_infos, v1_ins, v1_outs, grid, tg, null);
    }
    enc.end();
    return (try cb.commitAndWait()).elapsedMs() * 1000.0;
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
        try enc.setTensorReadOnly(logits, 0);
        try enc.setTensorReadOnly(gx.?, 1);
        try enc.setTensorReadOnly(gw.?, 2);
        try enc.setTensor(inds, 3);
        try enc.setTensor(scores, 4);
        try enc.setTensor(glogit.?, 5);
        _ = root;
        try enc.launchThreadgroups(v.ticket(), .{ 1, v.dims.m_rows, 1 }, .{ 256, 1, 1 });
    } else {
        const facts: qs.op_contract.Facts(rg.RouterSoftmaxArg) = .init(.{
            .logits = logits.facts(),
            .inds = inds.facts(),
            .scores = scores.facts(),
        });
        const v = try qs.op_contract.validate(&rg.ROUTER_SOFTMAX_CONTRACT, .metal, &facts, {});
        try enc.bindPipeline(v.ticket(), pso);
        try enc.setTensorReadOnly(logits, 0);
        try enc.setTensor(inds, 1);
        try enc.setTensor(scores, 2);
        try enc.launchThreadgroups(v.ticket(), .{ 1, v.dims.m_rows, 1 }, .{ 256, 1, 1 });
    }
    enc.end();
    _ = try cb.commitAndWait();
}

fn verifyRouterSoftmaxRow(
    allocator: std.mem.Allocator,
    ctx: *qs.Context,
    row: table.DispatchRow,
    comptime run_timing: bool,
    failed_rows: *usize,
    warn_rows: *usize,
) !void {
    try verifyAllKitRouterSources();
    const sp = row.router_softmax orelse return error.MissingRouterSoftmaxSpec;
    const v2_id = row.v2_graph orelse return error.MissingV2Graph;
    var arena = try ctx.createArena(32 * 1024 * 1024);
    defer arena.deinit();

    var row_w_v1: f64 = 0.0;
    var row_w_v2: f64 = 0.0;
    var row_w_sum: f64 = 0.0;
    var mut_done = false;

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
        fillDeterministicBf16(logits.hostSlice(u16).?, seed + 1, 4.0);
        // Inject exact duplicate top logits on row 0 to stress lowest-index tie-breaking!
        const l_s = logits.hostSlice(u16).?;
        const tie_val = f32ToBf16Bits(7.5);
        l_s[7] = tie_val;
        l_s[39] = tie_val;
        l_s[103] = tie_val;
        l_s[200] = tie_val;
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
            try qs.custom_kernel.dispatchPsoRw(ctx.dev, &ctx.pipelines, &enc, v1.pso, v1.gen.shape_infos, v1_ins, v1_outs, shape.grid, shape.tg, null);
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

        var mis = (try assertGuardedEqualAndUntouched(inds1, inds2, .uint32, "router.inds")) +
            (try assertGuardedEqualAndUntouched(scores1, scores2, .bfloat16, "router.scores"));
        if (sp.has_gate) {
            mis += try assertGuardedEqualAndUntouched(glogit1.?, glogit2.?, .bfloat16, "router.glogit");
        }
        try std.testing.expectEqual(@as(usize, 0), mis);

        // Verify independent CPU f64 oracle (exact indices incl. lowest-id ties, weights, and gate dot).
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

            // 1. Positive control: unmutated v2 PSO through mutant dispatcher -> 0 mismatches on all outputs.
            const ctrl_pso = try ctx.pipelines.getOrCompile(ctx.dev, msl, fn_z, mm);
            @memset(inds2.raw.hostSlice(u32).?, SENTINEL_U32_V2);
            @memset(scores2.raw.hostSlice(u16).?, SENTINEL_BF16_V2);
            if (glogit2) |gl2| @memset(gl2.raw.hostSlice(u16).?, SENTINEL_BF16_V2);
            try dispatchMutatedRouterSoftmax(
                ctx,
                ctrl_pso,
                sp.has_gate,
                logits,
                gx,
                gw,
                inds2.view,
                scores2.view,
                if (glogit2) |gl2| gl2.view else null,
            );
            try std.testing.expectEqual(@as(usize, 0), try assertGuardedEqualAndUntouched(inds1, inds2, .uint32, "router.ctrl.inds"));
            try std.testing.expectEqual(@as(usize, 0), try assertGuardedEqualAndUntouched(scores1, scores2, .bfloat16, "router.ctrl.scores"));
            if (sp.has_gate) {
                try std.testing.expectEqual(@as(usize, 0), try assertGuardedEqualAndUntouched(glogit1.?, glogit2.?, .bfloat16, "router.ctrl.glogit"));
            }

            // 2. Real compiled core-math GPU kernel mutants (each needle asserted unique: count == 1):
            //   (a) Top-K tie-break comparator (`simd_min` -> `simd_max` over tied candidates): MUST kill `inds` on row 0's 4-way tie!
            const mut_tie_pso = try compileMutatedV2Pso(
                allocator,
                ctx,
                fn_z,
                msl,
                mm,
                "const uint gidx = metal::min(metal::simd_min(cand), NE - 1u);",
                "const uint gidx = metal::min(metal::simd_max((best == gmax) ? bidx : 0u), NE - 1u);",
            );
            @memset(inds2.raw.hostSlice(u32).?, SENTINEL_U32_V2);
            @memset(scores2.raw.hostSlice(u16).?, SENTINEL_BF16_V2);
            if (glogit2) |gl2| @memset(gl2.raw.hostSlice(u16).?, SENTINEL_BF16_V2);
            try dispatchMutatedRouterSoftmax(ctx, mut_tie_pso, sp.has_gate, logits, gx, gw, inds2.view, scores2.view, if (glogit2) |gl2| gl2.view else null);
            const tie_ind_kills = try countNonSentinelMutantKills(inds1, inds2, .uint32);
            try std.testing.expect(tie_ind_kills > 0);
            if (glogit2) |gl2| {
                try std.testing.expectEqual(@as(usize, 0), try assertGuardedEqualAndUntouched(glogit1.?, gl2, .bfloat16, "router.mut_tie.glogit"));
            }

            //   (b) Softmax reduction tree (drop second half `pg1` from `lane_sum`): MUST kill `scores` while leaving `inds` untouched!
            const mut_red_pso = try compileMutatedV2Pso(
                allocator,
                ctx,
                fn_z,
                msl,
                mm,
                "const float lane_sum = (lane == 0u) ? pg0 : ((lane == 1u) ? pg1 : 0.0f);",
                "const float lane_sum = (lane == 0u) ? pg0 : 0.0f;",
            );
            @memset(inds2.raw.hostSlice(u32).?, SENTINEL_U32_V2);
            @memset(scores2.raw.hostSlice(u16).?, SENTINEL_BF16_V2);
            if (glogit2) |gl2| @memset(gl2.raw.hostSlice(u16).?, SENTINEL_BF16_V2);
            try dispatchMutatedRouterSoftmax(ctx, mut_red_pso, sp.has_gate, logits, gx, gw, inds2.view, scores2.view, if (glogit2) |gl2| gl2.view else null);
            try std.testing.expectEqual(@as(usize, 0), try assertGuardedEqualAndUntouched(inds1, inds2, .uint32, "router.mut_red.inds"));
            const red_kills = try countNonSentinelMutantKills(scores1, scores2, .bfloat16);
            try std.testing.expect(red_kills > 0);

            //   (c) Ascending bf16-rounded sum (drop per-step bf16 rounding in `tot`): MUST kill `scores`!
            const mut_bfsum_pso = try compileMutatedV2Pso(
                allocator,
                ctx,
                fn_z,
                msl,
                mm,
                "tot = float(static_cast<bfloat>(metal::simd_shuffle(w, ushort(j)) + tot));",
                "tot = metal::simd_shuffle(w, ushort(j)) + tot;",
            );
            @memset(inds2.raw.hostSlice(u32).?, SENTINEL_U32_V2);
            @memset(scores2.raw.hostSlice(u16).?, SENTINEL_BF16_V2);
            if (glogit2) |gl2| @memset(gl2.raw.hostSlice(u16).?, SENTINEL_BF16_V2);
            try dispatchMutatedRouterSoftmax(ctx, mut_bfsum_pso, sp.has_gate, logits, gx, gw, inds2.view, scores2.view, if (glogit2) |gl2| gl2.view else null);
            try std.testing.expectEqual(@as(usize, 0), try assertGuardedEqualAndUntouched(inds1, inds2, .uint32, "router.mut_bfsum.inds"));
            const bfsum_kills = try countNonSentinelMutantKills(scores1, scores2, .bfloat16);
            try std.testing.expect(bfsum_kills > 0);

            //   (d) L12 gate-dot loop core (double k-stride, skipping half the dot product): MUST kill `glogit`!
            if (sp.has_gate) {
                try std.testing.expectEqual(@as(usize, 0), try assertGuardedEqualAndUntouched(glogit1.?, glogit2.?, .bfloat16, "router.mut_bfsum.glogit"));
                const mut_g_pso = try compileMutatedV2Pso(
                    allocator,
                    ctx,
                    fn_z,
                    msl,
                    mm,
                    "for (uint k = tid - 32u; k < GK; k += (TG - 32u)) {",
                    "for (uint k = tid - 32u; k < GK; k += (TG - 32u) * 2u) {",
                );
                @memset(inds2.raw.hostSlice(u32).?, SENTINEL_U32_V2);
                @memset(scores2.raw.hostSlice(u16).?, SENTINEL_BF16_V2);
                @memset(glogit2.?.raw.hostSlice(u16).?, SENTINEL_BF16_V2);
                try dispatchMutatedRouterSoftmax(ctx, mut_g_pso, true, logits, gx, gw, inds2.view, scores2.view, glogit2.?.view);
                try std.testing.expectEqual(@as(usize, 0), try assertGuardedEqualAndUntouched(inds1, inds2, .uint32, "router.mut_g.inds"));
                try std.testing.expectEqual(@as(usize, 0), try assertGuardedEqualAndUntouched(scores1, scores2, .bfloat16, "router.mut_g.scores"));
                const g_kills = try countNonSentinelMutantKills(glogit1.?, glogit2.?, .bfloat16);
                try std.testing.expect(g_kills > 0);
            }
        }

        if (run_timing) {
            for (0..ABBA_WARMUP) |_| {
                _ = try timeRouterSoftmaxUs(ctx, false, &v1, sp.has_gate, v1_ins, v1_outs, logits, gx, gw, inds1.view, scores1.view, if (glogit1) |g| g.view else null, shape.grid, shape.tg);
                _ = try timeRouterSoftmaxUs(ctx, true, &v1, sp.has_gate, v1_ins, v1_outs, logits, gx, gw, inds2.view, scores2.view, if (glogit2) |g| g.view else null, shape.grid, shape.tg);
            }
            var s_v1: [ABBA_CALLS_PER_ARM]f64 = @splat(0.0);
            var s_v2: [ABBA_CALLS_PER_ARM]f64 = @splat(0.0);
            var si: usize = 0;
            for (0..ABBA_ROUNDS) |_| {
                for (0..ABBA_ITERS_PER_ROUND) |_| {
                    s_v1[si] = try timeRouterSoftmaxUs(ctx, false, &v1, sp.has_gate, v1_ins, v1_outs, logits, gx, gw, inds1.view, scores1.view, if (glogit1) |g| g.view else null, shape.grid, shape.tg);
                    s_v2[si] = try timeRouterSoftmaxUs(ctx, true, &v1, sp.has_gate, v1_ins, v1_outs, logits, gx, gw, inds2.view, scores2.view, if (glogit2) |g| g.view else null, shape.grid, shape.tg);
                    s_v2[si + 1] = try timeRouterSoftmaxUs(ctx, true, &v1, sp.has_gate, v1_ins, v1_outs, logits, gx, gw, inds2.view, scores2.view, if (glogit2) |g| g.view else null, shape.grid, shape.tg);
                    s_v1[si + 1] = try timeRouterSoftmaxUs(ctx, false, &v1, sp.has_gate, v1_ins, v1_outs, logits, gx, gw, inds1.view, scores1.view, if (glogit1) |g| g.view else null, shape.grid, shape.tg);
                    si += 2;
                }
            }
            const v1_us = medianUs(&s_v1);
            const v2_us = medianUs(&s_v2);
            const wt: f64 = @floatFromInt(shape.count);
            row_w_v1 += v1_us * wt;
            row_w_v2 += v2_us * wt;
            row_w_sum += wt;
            std.debug.print(
                "  [RS-ABBA] L{d:<4} {s:<38} M={d:<3} cnt={d:<5} v1={d:>7.2}us v2={d:>7.2}us ratio={d:.3}x mis=0\n",
                .{ row.record_line, row.base_name, m_rows, shape.count, v1_us, v2_us, v1_us / v2_us },
            );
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
    //   - Row 0: 256-way exact tie at extreme negative -50.0 -> lowest IDs 0..7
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

        const l_syn = logits.hostSlice(u16).?;
        fillDeterministicBf16(l_syn, 77700 + sm, 3.0);
        // Row 0: all equal -50.0 (extreme negative, 256-way tie -> lowest IDs 0..7 must win!).
        @memset(l_syn[0..sp.ne], f32ToBf16Bits(-50.0));
        // Row 1 (when M >= 2): 250 -inf + 6 finite experts -> drives bslot sentinel & NE-1 (255) clamp!
        if (sm >= 2) {
            const neg_inf_bf16: u16 = 0xFF80;
            @memset(l_syn[sp.ne .. 2 * sp.ne], neg_inf_bf16);
            l_syn[sp.ne + 5] = f32ToBf16Bits(1.0);
            l_syn[sp.ne + 40] = f32ToBf16Bits(2.0);
            l_syn[sp.ne + 100] = f32ToBf16Bits(3.0);
            l_syn[sp.ne + 150] = f32ToBf16Bits(4.0);
            l_syn[sp.ne + 200] = f32ToBf16Bits(5.0);
            l_syn[sp.ne + 254] = f32ToBf16Bits(6.0);
        }
        // Row 2 (when M >= 3): all NaN (0x7FC0) -> drives NaN selection clamp to 255!
        if (sm >= 3) {
            const qnan_bf16: u16 = 0x7FC0;
            @memset(l_syn[2 * sp.ne .. 3 * sp.ne], qnan_bf16);
        }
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
            try qs.custom_kernel.dispatchPsoRw(ctx.dev, &ctx.pipelines, &enc, v1.pso, v1.gen.shape_infos, v1_ins, v1_outs, .{ 256, @intCast(sm), 1 }, .{ 256, 1, 1 }, null);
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
        try std.testing.expectEqual(@as(usize, 0), try assertGuardedEqualAndUntouched(inds1, inds2, .uint32, "router.synth.inds"));
        try std.testing.expectEqual(@as(usize, 0), try assertGuardedEqualAndUntouched(scores1, scores2, .bfloat16, "router.synth.scores"));
        if (sp.has_gate) {
            try std.testing.expectEqual(@as(usize, 0), try assertGuardedEqualAndUntouched(glogit1.?, glogit2.?, .bfloat16, "router.synth.glogit"));
        }
        // Row 0 all-equal tie must select exact expert IDs 0..7.
        for (0..sp.nk) |k| {
            try std.testing.expectEqual(@as(u32, @intCast(k)), inds2.view.hostSlice(u32).?[k]);
        }
        // Row 1 (-inf with 6 finite) must select {254, 200, 150, 100, 40, 5, 255, 255}.
        if (sm >= 2) {
            const want_r1 = [8]u32{ 254, 200, 150, 100, 40, 5, 255, 255 };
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

    if (run_timing and row_w_sum > 0.0) {
        const avg1 = row_w_v1 / row_w_sum;
        const avg2 = row_w_v2 / row_w_sum;
        const ratio = avg1 / avg2;
        if (ratio < 0.95) {
            failed_rows.* += 1;
        } else if (ratio < 0.98) {
            warn_rows.* += 1;
        }
        std.debug.print(
            "  [RS-ROW] L{d} {s} ({s}) calls={d:.0} | v1={d:.2}us v2={d:.2}us ratio={d:.3}x | {s} (0-ULP)\n",
            .{ row.record_line, row.base_name, v2_id, row_w_sum, avg1, avg2, ratio, if (ratio >= 0.98) "PASS" else if (ratio >= 0.95) "WARN(<0.98x)" else "FAIL(<0.95x)" },
        );
    }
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
    const desc: qs.custom_kernel.KernelDesc = .{
        .name = row.base_name,
        .input_names = &in_names,
        .output_names = &out_names,
        .source = v1_hint4l_moe_src,
        .header = sp.v1_defines,
        .atomic_outputs = false,
        .math_mode = toQsMathMode(row.math_mode),
    };
    const targs = [_]qs.custom_kernel.TemplateBinding{
        .{ .name = "E", .value = .{ .int = @intCast(sp.e_cnt) } },
        .{ .name = "T_HOT", .value = .{ .int = @intCast(sp.t_hot) } },
    };
    var gen = try qs.custom_kernel.generateSource(allocator, desc, ins, outs, &targs);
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

fn timeGroupSmallMHybridUs(
    ctx: *qs.Context,
    comptime is_v2: bool,
    v1: *const V1Compiled,
    v1_ins: []const qs.Tensor,
    v1_outs: []const qs.Tensor,
    v2_spec: nax_int8.GroupSmallMHybridSpec,
    grid: [3]u32,
    tg: [3]u32,
) !f64 {
    var cb = try ctx.beginCommandBuffer(true);
    var enc = try cb.beginCompute();
    if (is_v2) {
        _ = try nax_int8.encodeMoeGroupSmallMHybrid(ctx.dev, &ctx.pipelines, &enc, v2_spec);
    } else {
        try qs.custom_kernel.dispatchPsoRw(ctx.dev, &ctx.pipelines, &enc, v1.pso, v1.gen.shape_infos, v1_ins, v1_outs, grid, tg, null);
    }
    enc.end();
    return (try cb.commitAndWait()).elapsedMs() * 1000.0;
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
    try enc.setTensorReadOnly(spec.inds, 0);
    try enc.setTensor(spec.active_exp, 1);
    try enc.setTensor(spec.exp_off, 2);
    try enc.setTensor(spec.num_active, 3);
    try enc.setTensor(spec.sorted_pair, 4);
    try enc.setTensor(spec.inv_pair, 5);
    try enc.setTensor(spec.hot_tiles, 6);
    try enc.setTensor(spec.hot_meta, 7);
    try enc.setValue(nax_int8.graphs.MoeGroupSmallMParams, &p, 8);
    try enc.launchThreadgroups(v.ticket(), .{ 1, 1, 1 }, .{ 256, 1, 1 });
    enc.end();
    _ = try cb.commitAndWait();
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
    row_w_v1: *f64,
    row_w_v2: *f64,
    row_w_sum: *f64,
    label: []const u8,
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
    // Full-range realistic + adversarial expert distribution across 0..255:
    //   - Covers full 0..255 valid ID range (never omitting 0..31 or 232..255)
    //   - Plants expert 255 hot (upper valid boundary)
    //   - Plants exact T_HOT = 4 (hot) vs T_HOT - 1 = 3 (cold) and exact count ties
    //   - Plants OOB IDs (256, 9999) at both small P (< 100) and large P
    //   - At P >= 512: covers ALL 256 active experts (`tot_u == 256`), plus 1-tile (c=64),
    //     2-tile (c=65), and at P >= 1024 a 3-tile hot expert (c=135 -> 64+64+7)!
    if (total_pairs == 1) {
        ind_s[0] = 255; // single valid pair at upper boundary E - 1
    } else if (total_pairs == 2) {
        ind_s[0] = 255; // valid upper boundary
        ind_s[1] = 256; // OOB lower boundary
    } else if (total_pairs < 256) {
        // Small-P (< 256, max_u = P < E): hot expert 255 (c=5), exact T_HOT=4 (expert 11),
        // cold (c=3, expert 13), count tie (c=2 each on experts 0 & 254), OOB (256, 9999),
        // and random fills across full 0..255 (excluding planted IDs so boundary counts stay exact).
        for (ind_s, 0..) |*slot, i| {
            var cand: u32 = @intCast(splitmix64(@as(u64, total_pairs) * 101 +% @as(u64, @intCast(i))) % 256);
            while (cand == 0 or cand == 11 or cand == 13 or cand == 254 or cand == 255) {
                cand = (cand + 1) % 256;
            }
            slot.* = cand;
        }
        if (total_pairs >= 20) {
            for (0..5) |i| ind_s[i] = 255; // hot expert 255
            for (5..9) |i| ind_s[i] = 11; // exact T_HOT = 4
            for (9..12) |i| ind_s[i] = 13; // exact T_HOT - 1 = 3
            ind_s[12] = 254;
            ind_s[13] = 254;
            ind_s[14] = 0;
            ind_s[15] = 0;
            ind_s[total_pairs - 2] = 9999; // OOB
            ind_s[total_pairs - 1] = 256; // OOB
        }
    } else if (total_pairs < 512) {
        // Recorded P=256 and P=392: exact planted boundary experts so every mutant is guaranteed killed!
        //   - expert 255: c = 65 (2 tiles: 64 + 1, upper valid boundary!)
        //   - expert 11:  c = 4  (exact T_HOT = 4 boundary: hot)
        //   - expert 13:  c = 3  (exact T_HOT - 1 = 3: cold)
        //   - experts 20 & 25: c = 6 each (exact count tie -> ascending expert ID)
        //   - 2 OOB IDs (256, 9999)
        //   - Remaining slots draw across full 0..255 (excluding planted 11, 13, 20, 25, 255).
        for (ind_s, 0..) |*slot, i| {
            var cand: u32 = @intCast(splitmix64(@as(u64, total_pairs) * 97 +% @as(u64, @intCast(i))) % 256);
            while (cand == 11 or cand == 13 or cand == 20 or cand == 25 or cand == 255) {
                cand = (cand + 1) % 256;
            }
            slot.* = cand;
        }
        for (0..65) |i| ind_s[i] = 255;
        for (65..69) |i| ind_s[i] = 11;
        for (69..72) |i| ind_s[i] = 13;
        for (72..78) |i| ind_s[i] = 25;
        for (78..84) |i| ind_s[i] = 20;
        ind_s[total_pairs - 2] = 9999;
        ind_s[total_pairs - 1] = 256;
    } else {
        // Large P (512, 513, 1024, 8192): EVERY expert 0..255 active (tot_u == 256 == max_u)!
        // First 256 slots seed 0..255 once each; then plant multi-tile hot experts:
        //   - expert 255: +134 => c = 135 (3 tiles: 64 + 64 + 7) when P >= 1024, else +64 => c = 65 (2 tiles)
        //   - expert 7:   +63  => c = 64  (exact 1 full tile)
        //   - expert 0:   +64  => c = 65  (2 tiles: 64 + 1)
        //   - 2 OOB IDs (256, 9999)
        for (0..256) |e| ind_s[e] = @intCast(e);
        var pos: usize = 256;
        const e255_extra: usize = if (total_pairs >= 1024) 134 else 64;
        for (0..e255_extra) |_| {
            ind_s[pos] = 255;
            pos += 1;
        }
        for (0..63) |_| {
            ind_s[pos] = 7;
            pos += 1;
        }
        for (0..64) |_| {
            ind_s[pos] = 0;
            pos += 1;
        }
        while (pos + 2 < total_pairs) : (pos += 1) {
            var cand: u32 = @intCast(splitmix64(@as(u64, total_pairs) * 131 +% @as(u64, @intCast(pos))) % 256);
            while (cand == 0 or cand == 7 or cand == 255) {
                cand = (cand + 1) % 256;
            }
            ind_s[pos] = cand;
        }
        ind_s[total_pairs - 2] = 9999;
        ind_s[total_pairs - 1] = 256;
    }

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
        try qs.custom_kernel.dispatchPsoRw(ctx.dev, &ctx.pipelines, &enc, v1.pso, v1.gen.shape_infos, &v1_ins, &v1_outs, grid, tg, null);
        const res = try nax_int8.encodeMoeGroupSmallMHybrid(ctx.dev, &ctx.pipelines, &enc, v2_spec);
        try std.testing.expectEqualStrings(v2_id, res.graph_name);
        try std.testing.expectEqual([3]u32{ 1, 1, 1 }, res.grid);
        try std.testing.expectEqual(tg, res.tg);
        enc.end();
        _ = try cb.commitAndWait();
    }

    // Compare scalar totals FIRST before indexing, then compare written prefixes AND verify
    // every unwritten logical slot stays untouched at its distinct sentinel (plus guard tails).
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

    for (0..tot_u) |u| {
        try std.testing.expectEqual(ae1.view.hostSlice(u32).?[u], ae2.view.hostSlice(u32).?[u]);
        try std.testing.expectEqual(eo1.view.hostSlice(u32).?[u], eo2.view.hostSlice(u32).?[u]);
    }
    for (tot_u..max_u) |u| {
        try std.testing.expectEqual(SENTINEL_U32_V1, ae1.view.hostSlice(u32).?[u]);
        try std.testing.expectEqual(SENTINEL_U32_V2, ae2.view.hostSlice(u32).?[u]);
    }
    for (tot_u + 1..max_u + 1) |u| {
        try std.testing.expectEqual(SENTINEL_U32_V1, eo1.view.hostSlice(u32).?[u]);
        try std.testing.expectEqual(SENTINEL_U32_V2, eo2.view.hostSlice(u32).?[u]);
    }
    for (0..tot_p) |p| try std.testing.expectEqual(sp1.view.hostSlice(u32).?[p], sp2.view.hostSlice(u32).?[p]);
    for (tot_p..total_pairs) |p| {
        try std.testing.expectEqual(SENTINEL_U32_V1, sp1.view.hostSlice(u32).?[p]);
        try std.testing.expectEqual(SENTINEL_U32_V2, sp2.view.hostSlice(u32).?[p]);
    }
    try std.testing.expectEqual(@as(usize, 0), try assertGuardedEqualAndUntouched(ip1, ip2, .uint32, "hybrid.inv_pair"));
    for (0..tot_ht * 4) |k| try std.testing.expectEqual(ht1.view.hostSlice(u32).?[k], ht2.view.hostSlice(u32).?[k]);
    for (tot_ht * 4..max_ht * 4) |k| {
        try std.testing.expectEqual(SENTINEL_U32_V1, ht1.view.hostSlice(u32).?[k]);
        try std.testing.expectEqual(SENTINEL_U32_V2, ht2.view.hostSlice(u32).?[k]);
    }
    // Verify guard tails on ALL 7 outputs (both v1 and v2).
    inline for (.{ ae1, eo1, na1, sp1, ip1, ht1, hm1 }) |g1| {
        for (g1.raw.hostSlice(u32).?[g1.elems..]) |v| try std.testing.expectEqual(SENTINEL_U32_V1, v);
    }
    inline for (.{ ae2, eo2, na2, sp2, ip2, ht2, hm2 }) |g2| {
        for (g2.raw.hostSlice(u32).?[g2.elems..]) |v| try std.testing.expectEqual(SENTINEL_U32_V2, v);
    }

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

        // 1. All-7-output positive control: reset ALL 7 outputs to V2 sentinel, dispatch unmutated PSO,
        //    and assert 0 mismatches on ALL 7 outputs (including unwritten logical slots & guard tails).
        const ctrl_pso = try ctx.pipelines.getOrCompile(ctx.dev, msl, fn_z, mm);
        inline for (.{ ae2, eo2, na2, sp2, ip2, ht2, hm2 }) |g2| {
            @memset(g2.raw.hostSlice(u32).?, SENTINEL_U32_V2);
        }
        try dispatchMutatedGroupHybrid(ctx, ctrl_pso, v2_spec);
        try std.testing.expectEqual(tot_u, na2.view.hostSlice(u32).?[0]);
        try std.testing.expectEqual(tot_hot, hm2.view.hostSlice(u32).?[0]);
        try std.testing.expectEqual(tot_ht, hm2.view.hostSlice(u32).?[1]);
        try std.testing.expectEqual(tot_p, eo2.view.hostSlice(u32).?[tot_u]);
        for (0..tot_u) |u| {
            try std.testing.expectEqual(ae1.view.hostSlice(u32).?[u], ae2.view.hostSlice(u32).?[u]);
            try std.testing.expectEqual(eo1.view.hostSlice(u32).?[u], eo2.view.hostSlice(u32).?[u]);
        }
        for (0..tot_p) |p| try std.testing.expectEqual(sp1.view.hostSlice(u32).?[p], sp2.view.hostSlice(u32).?[p]);
        try std.testing.expectEqual(@as(usize, 0), try assertGuardedEqualAndUntouched(ip1, ip2, .uint32, "hybrid.ctrl.inv_pair"));
        for (0..tot_ht * 4) |k| try std.testing.expectEqual(ht1.view.hostSlice(u32).?[k], ht2.view.hostSlice(u32).?[k]);

        // 2. Core-math GPU mutants (each needle asserted unique: count == 1; kills counted across all 7 outputs):
        //   (a) E boundary check (`ex < E` -> `ex < E - 1u`): killed by planted hot expert 255!
        const mut_e_pso = try compileMutatedV2Pso(
            allocator,
            ctx,
            fn_z,
            msl,
            mm,
            "if (ex < E) {\n                metal::atomic_fetch_add_explicit(&smem.hist.cnt[ex], 1u, metal::memory_order_relaxed);",
            "if (ex < E - 1u) {\n                metal::atomic_fetch_add_explicit(&smem.hist.cnt[ex], 1u, metal::memory_order_relaxed);",
        );
        inline for (.{ ae2, eo2, na2, sp2, ip2, ht2, hm2 }) |g2| {
            @memset(g2.raw.hostSlice(u32).?, SENTINEL_U32_V2);
        }
        try dispatchMutatedGroupHybrid(ctx, mut_e_pso, v2_spec);
        const e_kills = (try countNonSentinelMutantKills(na1, na2, .uint32)) +
            (try countNonSentinelMutantKills(ae1, ae2, .uint32)) +
            (try countNonSentinelMutantKills(eo1, eo2, .uint32)) +
            (try countNonSentinelMutantKills(hm1, hm2, .uint32)) +
            (try countNonSentinelMutantKills(ht1, ht2, .uint32));
        try std.testing.expect(e_kills > 0);

        //   (b) Hot threshold (`c >= T_HOT` -> `c > T_HOT`): killed by planted expert 11 (c == 4 == T_HOT)!
        const mut_hot_pso = try compileMutatedV2Pso(
            allocator,
            ctx,
            fn_z,
            msl,
            mm,
            "const uint is_hot = (c >= T_HOT) ? 1u : 0u;",
            "const uint is_hot = (c > T_HOT) ? 1u : 0u;",
        );
        inline for (.{ ae2, eo2, na2, sp2, ip2, ht2, hm2 }) |g2| {
            @memset(g2.raw.hostSlice(u32).?, SENTINEL_U32_V2);
        }
        try dispatchMutatedGroupHybrid(ctx, mut_hot_pso, v2_spec);
        const hot_meta_kills = try countNonSentinelMutantKills(hm1, hm2, .uint32);
        try std.testing.expectEqual(@as(usize, 2), hot_meta_kills);
        // Expert 11 (c == 4 == T_HOT) is the smallest hot expert, so dropping it reduces
        // num_hot_experts and num_hot_tiles by 1 and leaves the dropped final tile untouched.
        try std.testing.expectEqual(tot_hot - 1, hm2.view.hostSlice(u32).?[0]);
        try std.testing.expectEqual(tot_ht - 1, hm2.view.hostSlice(u32).?[1]);
        try std.testing.expectEqual(@as(u32, 11), ht1.view.hostSlice(u32).?[(tot_ht - 1) * 4]);
        try std.testing.expectEqual(SENTINEL_U32_V2, ht2.view.hostSlice(u32).?[(tot_ht - 1) * 4]);

        //   (c) Bitonic comparator tie-break (`ea < eb` -> `ea > eb`): killed by planted count-tie experts 20 & 25 (c == 6)!
        const mut_tie_pso = try compileMutatedV2Pso(
            allocator,
            ctx,
            fn_z,
            msl,
            mm,
            "const bool a_before_b = (ca > cb) || (ca == cb && ea < eb);",
            "const bool a_before_b = (ca > cb) || (ca == cb && ea > eb);",
        );
        inline for (.{ ae2, eo2, na2, sp2, ip2, ht2, hm2 }) |g2| {
            @memset(g2.raw.hostSlice(u32).?, SENTINEL_U32_V2);
        }
        try dispatchMutatedGroupHybrid(ctx, mut_tie_pso, v2_spec);
        const tie_ae_kills = try countNonSentinelMutantKills(ae1, ae2, .uint32);
        const tie_sp_kills = try countNonSentinelMutantKills(sp1, sp2, .uint32);
        try std.testing.expect(tie_ae_kills > 0 and tie_sp_kills > 0);
    }

    if (run_timing and shape_count > 0) {
        for (0..ABBA_WARMUP) |_| {
            _ = try timeGroupSmallMHybridUs(ctx, false, &v1, &v1_ins, &v1_outs, v2_spec, grid, tg);
            _ = try timeGroupSmallMHybridUs(ctx, true, &v1, &v1_ins, &v1_outs, v2_spec, grid, tg);
        }
        var s_v1: [ABBA_CALLS_PER_ARM]f64 = @splat(0.0);
        var s_v2: [ABBA_CALLS_PER_ARM]f64 = @splat(0.0);
        var si: usize = 0;
        for (0..ABBA_ROUNDS) |_| {
            for (0..ABBA_ITERS_PER_ROUND) |_| {
                s_v1[si] = try timeGroupSmallMHybridUs(ctx, false, &v1, &v1_ins, &v1_outs, v2_spec, grid, tg);
                s_v2[si] = try timeGroupSmallMHybridUs(ctx, true, &v1, &v1_ins, &v1_outs, v2_spec, grid, tg);
                s_v2[si + 1] = try timeGroupSmallMHybridUs(ctx, true, &v1, &v1_ins, &v1_outs, v2_spec, grid, tg);
                s_v1[si + 1] = try timeGroupSmallMHybridUs(ctx, false, &v1, &v1_ins, &v1_outs, v2_spec, grid, tg);
                si += 2;
            }
        }
        const v1_us = medianUs(&s_v1);
        const v2_us = medianUs(&s_v2);
        const wt: f64 = @floatFromInt(shape_count);
        row_w_v1.* += v1_us * wt;
        row_w_v2.* += v2_us * wt;
        row_w_sum.* += wt;
        std.debug.print(
            "  [RS-ABBA] L{d:<4} {s:<38} P={d:<4} cnt={d:<5} v1={d:>7.2}us v2={d:>7.2}us ratio={d:.3}x mis=0\n",
            .{ row.record_line, row.base_name, total_pairs, shape_count, v1_us, v2_us, v1_us / v2_us },
        );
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
    failed_rows: *usize,
    warn_rows: *usize,
) !void {
    const v2_id = row.v2_graph orelse return error.MissingV2Graph;
    var arena = try ctx.createArena(16 * 1024 * 1024);
    defer arena.deinit();

    var row_w_v1: f64 = 0.0;
    var row_w_v2: f64 = 0.0;
    var row_w_sum: f64 = 0.0;
    var mut_done = false;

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
            &row_w_v1,
            &row_w_v2,
            &row_w_sum,
            "recorded",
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
            &row_w_v1,
            &row_w_v2,
            &row_w_sum,
            "synth",
        );
    }

    if (run_timing and row_w_sum > 0.0) {
        const avg1 = row_w_v1 / row_w_sum;
        const avg2 = row_w_v2 / row_w_sum;
        const ratio = avg1 / avg2;
        if (ratio < 0.95) {
            failed_rows.* += 1;
        } else if (ratio < 0.98) {
            warn_rows.* += 1;
        }
        std.debug.print(
            "  [RS-ROW] L{d} {s} ({s}) calls={d:.0} | v1={d:.2}us v2={d:.2}us ratio={d:.3}x | {s} (0-ULP)\n",
            .{ row.record_line, row.base_name, v2_id, row_w_sum, avg1, avg2, ratio, if (ratio >= 0.98) "PASS" else if (ratio >= 0.95) "WARN(<0.98x)" else "FAIL(<0.95x)" },
        );
    }
}

pub fn runRouterSortPerRowVerification(comptime run_timing: bool) !void {
    const allocator = std.testing.allocator;
    var ctx = try qs.Context.init(allocator);
    defer ctx.deinit();
    if (ctx.dev.vt.kind != .metal) return error.SkipZigTest;

    const mode_label: []const u8 = if (run_timing) "0-ULP + Paired A/B/B/A" else "0-ULP Parity + Oracle + Mutants Only";
    std.debug.print("\n=== TurboNAX PR #7 Decode Router/Sort Served-Dispatch Verification ({s}) ===\n", .{mode_label});

    var checked: usize = 0;
    var failed_rows: usize = 0;
    var warn_rows: usize = 0;
    for (table.ROWS) |row| {
        if (row.v2_graph == null) continue;
        switch (row.family) {
            .moe_router_softmax => {
                try verifyRouterSoftmaxRow(allocator, &ctx, row, run_timing, &failed_rows, &warn_rows);
                checked += 1;
            },
            .moe_group_small_m_hybrid => {
                try verifyGroupSmallMHybridRow(allocator, &ctx, row, run_timing, &failed_rows, &warn_rows);
                checked += 1;
            },
            else => {},
        }
    }
    try std.testing.expectEqual(@as(usize, 3), checked);
    try std.testing.expectEqual(@as(usize, 0), failed_rows);
    std.debug.print("[RS-GATE-SUMMARY] router_sort_rows_verified={d}/3 failed_rows={d} warn_rows_under_098={d} PASS\n", .{ checked, failed_rows, warn_rows });
}
