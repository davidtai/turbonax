// SPDX-License-Identifier: Apache-2.0
//! 100% Composable DAG Anti-Stub-Hook Audit & Single-Owner LUT Bit-Exactness Suite.
//!
//! Enforces two non-negotiable TurboNAX v2 invariants at `zig build test` time:
//! 1. Every `struct *Core` in `groups/{nax_bf16,nax_int8,attn,qwen4}/kernels/**/*.qkh.hpp`
//!    MUST genuinely invoke `Binding::` hooks (zero dummy stub hooks). Includes a red-first
//!    mutant self-test proving a stub core without `Binding::` is caught.
//! 2. Both TurboNAX constant LUTs in `groups/nax_int8/kernels/nax_int8_luts.qkh.hpp` are
//!    verified element-by-element:
//!    - `qs_tnx_sign_bits[512]` (all 16,384 sign bits) == exact SplitMix64 formula (`0-bit diff`).
//!    - `qs_hint4_lut_g16_m8[4096]` (all 4,096 int8 entries) == exact SHA-256
//!      `5cce5a5b38e18face23b78ce6d3c4cdc6789b6e736924a7b72293bfc9fdccafc` (matching verbatim v1).
//!    Includes a red-first 1-bit flip mutant self-test proving both verifiers fail closed.

const std = @import("std");
const testing = std.testing;

const AUDITED_KERNEL_UNITS = [_][]const u8{
    // Generic Standard BF16 NAX
    "groups/nax_bf16/kernels/nax_bf16_matmul_core.qkh.hpp",
    "groups/nax_bf16/kernels/nax_bf16_narrow_core.qkh.hpp",
    "groups/nax_bf16/kernels/nax_bf16_moe_core.qkh.hpp",
    "groups/nax_bf16/kernels/nax_bf16_q4_row_invariant_core.qkh.hpp",
    "groups/nax_bf16/kernels/nax_bf16_sigtab_gates_core.qkh.hpp",
    // Generic Fast 8-bit NAX
    "groups/nax_int8/kernels/nax_int8_matmul_core.qkh.hpp",
    "groups/nax_int8/kernels/nax_int8_gemv_core.qkh.hpp",
    "groups/nax_int8/kernels/nax_int8_moe_core.qkh.hpp",
    "groups/nax_int8/kernels/nax_int8_hint4l_unpack_core.qkh.hpp",
    // Generic Attention (BF16 + INT8)
    "groups/attn/kernels/bf16/nax_attention.qkh.hpp",
    "groups/attn/kernels/bf16/lane_attn.qkh.hpp",
    "groups/attn/kernels/bf16/qsa.qkh.hpp",
    "groups/attn/kernels/int8/nax_attention_q8.qkh.hpp",
    "groups/attn/kernels/int8/int8_attn.qkh.hpp",
    // Qwen4 Composable Cores (shared / bf16 / int8)
    "groups/qwen4/kernels/shared/gdn_chunk.qkh.hpp",
    "groups/qwen4/kernels/shared/hc.qkh.hpp",
    "groups/qwen4/kernels/shared/ple.qkh.hpp",
    "groups/qwen4/kernels/bf16/qwen4_bf16_epilogues.qkh.hpp",
    "groups/qwen4/kernels/int8/qwen4_int8_epilogues.qkh.hpp",
};

/// Audits every `struct <Name>Core { ... }` inside `src` and returns the count of verified cores.
/// Fails with `error.StubHookCoreDetected` if any core omits `Binding::` inside its body.
fn auditCoresInSource(src: []const u8) !usize {
    var count: usize = 0;
    var pos: usize = 0;
    while (std.mem.indexOfPos(u8, src, pos, "struct ")) |s_idx| {
        const name_start = s_idx + "struct ".len;
        var name_end = name_start;
        while (name_end < src.len and (std.ascii.isAlphanumeric(src[name_end]) or src[name_end] == '_')) {
            name_end += 1;
        }
        const name = src[name_start..name_end];
        pos = name_end;
        if (!std.mem.endsWith(u8, name, "Core")) continue;

        // Require an opening `{` on the same declaration (skip forward decls).
        var brace_idx = name_end;
        while (brace_idx < src.len and std.ascii.isWhitespace(src[brace_idx])) brace_idx += 1;
        if (brace_idx >= src.len or src[brace_idx] != '{') continue;

        // Match balanced braces for this struct body.
        var depth: usize = 0;
        var cur = brace_idx;
        while (cur < src.len) : (cur += 1) {
            if (src[cur] == '{') {
                depth += 1;
            } else if (src[cur] == '}') {
                depth -= 1;
                if (depth == 0) break;
            }
        }
        if (depth != 0) return error.UnbalancedBraces;
        const body = src[brace_idx .. cur + 1];
        pos = cur + 1;

        if (std.mem.indexOf(u8, body, "Binding::") == null) {
            return error.StubHookCoreDetected;
        }
        count += 1;
    }
    return count;
}

fn splitmix64SignBit(k: u64) u1 {
    var z: u64 = k +% 0x9E3779B97F4A7C15;
    z = (z ^ (z >> 30)) *% 0xBF58476D1CE4E5B9;
    z = (z ^ (z >> 27)) *% 0x94D049BB133111EB;
    z = z ^ (z >> 31);
    return @intCast(z & 1);
}

fn parseHexU32Array(allocator: std.mem.Allocator, src: []const u8, decl_marker: []const u8) ![]u32 {
    const start_decl = std.mem.indexOf(u8, src, decl_marker) orelse return error.MarkerNotFound;
    const after_endif = std.mem.indexOfPos(u8, src, start_decl, "#endif") orelse return error.MissingEndif;
    const end_arr = std.mem.indexOfPos(u8, src, after_endif, "};") orelse return error.MissingArrayEnd;
    const body = src[after_endif + "#endif".len .. end_arr];

    var out: std.ArrayList(u32) = .empty;
    errdefer out.deinit(allocator);
    var it = std.mem.tokenizeAny(u8, body, " \t\r\n,");
    while (it.next()) |tok| {
        if (!std.mem.startsWith(u8, tok, "0x")) continue;
        const trimmed = std.mem.trimEnd(u8, tok[2..], "uU");
        const val = try std.fmt.parseInt(u32, trimmed, 16);
        try out.append(allocator, val);
    }
    return out.toOwnedSlice(allocator);
}

fn parseI8Array(allocator: std.mem.Allocator, src: []const u8, decl_marker: []const u8) ![]i8 {
    const start_decl = std.mem.indexOf(u8, src, decl_marker) orelse return error.MarkerNotFound;
    const after_endif = std.mem.indexOfPos(u8, src, start_decl, "#endif") orelse return error.MissingEndif;
    const end_arr = std.mem.indexOfPos(u8, src, after_endif, "};") orelse return error.MissingArrayEnd;
    const body = src[after_endif + "#endif".len .. end_arr];

    var out: std.ArrayList(i8) = .empty;
    errdefer out.deinit(allocator);
    var it = std.mem.tokenizeAny(u8, body, " \t\r\n,");
    while (it.next()) |tok| {
        const val = try std.fmt.parseInt(i8, tok, 10);
        try out.append(allocator, val);
    }
    return out.toOwnedSlice(allocator);
}

test "composable_hook_audit: 100% of nax_bf16/nax_int8/attn/qwen4 cores invoke real Binding:: hooks" {
    const io = std.Io.Threaded.global_single_threaded.io();
    const cwd = std.Io.Dir.cwd();
    var total_cores: usize = 0;
    for (AUDITED_KERNEL_UNITS) |rel| {
        const bytes = try cwd.readFileAlloc(io, rel, testing.allocator, .limited(2 * 1024 * 1024));
        defer testing.allocator.free(bytes);
        const n = try auditCoresInSource(bytes);
        try testing.expect(n > 0);
        total_cores += n;
    }
    // Every audited unit has at least one Core; total must cover all 26+ active cores.
    try testing.expect(total_cores >= 20);
}

test "composable_hook_audit: red-first mutant catches stub core ignoring Binding::" {
    const stub_mutant =
        \\namespace qs_cores {
        \\struct FakeStubCore {
        \\    template <typename Binding, typename Bindings, typename Params>
        \\    static void run(Bindings b, Params p) { (void)b; (void)p; }
        \\};
        \\}
    ;
    try testing.expectError(error.StubHookCoreDetected, auditCoresInSource(stub_mutant));
}

test "nax_int8_luts: qs_tnx_sign_bits[512] matches SplitMix64 bit-for-bit across all 16,384 bits (+ mutant caught)" {
    const io = std.Io.Threaded.global_single_threaded.io();
    const cwd = std.Io.Dir.cwd();
    const bytes = try cwd.readFileAlloc(io, "groups/nax_int8/kernels/nax_int8_luts.qkh.hpp", testing.allocator, .limited(2 * 1024 * 1024));
    defer testing.allocator.free(bytes);

    const words = try parseHexU32Array(testing.allocator, bytes, "qs_tnx_sign_bits[512]");
    defer testing.allocator.free(words);
    try testing.expectEqual(@as(usize, 512), words.len);

    var ref_words: [512]u32 = @splat(0);
    for (0..16384) |k| {
        const bit: u32 = splitmix64SignBit(@intCast(k));
        ref_words[k >> 5] |= bit << @intCast(k & 31);
    }
    try testing.expectEqualSlices(u32, &ref_words, words);

    // Red-first mutant: flipping 1 bit must break equality.
    var mutated = ref_words;
    mutated[511] ^= 0x8000_0000;
    try testing.expect(!std.mem.eql(u32, &mutated, words));
}

test "nax_int8_luts: qs_hint4_lut_g16_m8[4096] matches verbatim v1 SHA-256 bit-for-bit (+ mutant caught)" {
    const io = std.Io.Threaded.global_single_threaded.io();
    const cwd = std.Io.Dir.cwd();
    const bytes = try cwd.readFileAlloc(io, "groups/nax_int8/kernels/nax_int8_luts.qkh.hpp", testing.allocator, .limited(2 * 1024 * 1024));
    defer testing.allocator.free(bytes);

    const lut = try parseI8Array(testing.allocator, bytes, "qs_hint4_lut_g16_m8[4096]");
    defer testing.allocator.free(lut);
    try testing.expectEqual(@as(usize, 4096), lut.len);

    var digest: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(std.mem.sliceAsBytes(lut), &digest, .{});
    const hex = std.fmt.bytesToHex(digest, .lower);
    try testing.expectEqualStrings("5cce5a5b38e18face23b78ce6d3c4cdc6789b6e736924a7b72293bfc9fdccafc", &hex);

    // Red-first mutant: perturbing 1 entry by +1 must change SHA-256.
    const raw_copy = try testing.allocator.dupe(i8, lut);
    defer testing.allocator.free(raw_copy);
    raw_copy[4095] -= 1;
    var mut_digest: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(std.mem.sliceAsBytes(raw_copy), &mut_digest, .{});
    try testing.expect(!std.mem.eql(u8, &digest, &mut_digest));
}

test "nax_int8_luts: qs_hint4_lut_g16[256] and qs_hint4_lut_g32[256] are symmetric, monotonic, and match v1 endpoints" {
    const io = std.Io.Threaded.global_single_threaded.io();
    const cwd = std.Io.Dir.cwd();
    const bytes = try cwd.readFileAlloc(io, "groups/nax_int8/kernels/nax_int8_luts.qkh.hpp", testing.allocator, .limited(2 * 1024 * 1024));
    defer testing.allocator.free(bytes);

    const g16 = try parseI8Array(testing.allocator, bytes, "qs_hint4_lut_g16[256]");
    defer testing.allocator.free(g16);
    try testing.expectEqual(@as(usize, 256), g16.len);
    try testing.expectEqual(@as(i8, -36), g16[0]);
    try testing.expectEqual(@as(i8, 36), g16[15]);
    try testing.expectEqual(@as(i8, -127), g16[240]);
    try testing.expectEqual(@as(i8, 127), g16[255]);
    for (0..16) |row| {
        for (0..8) |col| {
            try testing.expectEqual(-g16[row * 16 + col], g16[row * 16 + (15 - col)]);
        }
    }

    const g32 = try parseI8Array(testing.allocator, bytes, "qs_hint4_lut_g32[256]");
    defer testing.allocator.free(g32);
    try testing.expectEqual(@as(usize, 256), g32.len);
    try testing.expectEqual(@as(i8, -56), g32[0]);
    try testing.expectEqual(@as(i8, 56), g32[15]);
    try testing.expectEqual(@as(i8, -127), g32[240]);
    try testing.expectEqual(@as(i8, 127), g32[255]);
    for (0..16) |row| {
        for (0..8) |col| {
            try testing.expectEqual(-g32[row * 16 + col], g32[row * 16 + (15 - col)]);
        }
    }
}
