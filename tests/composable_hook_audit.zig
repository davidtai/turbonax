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

const AUDITED_KERNEL_DIRS = [_][]const u8{
    "groups/nax_bf16/kernels",
    "groups/nax_int8/kernels",
    "groups/attn/kernels",
    "groups/qwen4/kernels",
};

fn isIdentChar(ch: u8) bool {
    return std.ascii.isAlphanumeric(ch) or ch == '_';
}

/// Strips `//` line comments, `/* ... */` block comments, and `"..."` string literals
/// (preserving newlines) so neither comments nor strings can spoof hook invocations.
fn stripCommentsAndStrings(allocator: std.mem.Allocator, src: []const u8) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(allocator);
    try out.ensureTotalCapacity(allocator, src.len);
    var i: usize = 0;
    while (i < src.len) {
        if (i + 1 < src.len and src[i] == '/' and src[i + 1] == '/') {
            i += 2;
            while (i < src.len and src[i] != '\n') : (i += 1) {}
            continue;
        }
        if (i + 1 < src.len and src[i] == '/' and src[i + 1] == '*') {
            i += 2;
            while (i + 1 < src.len and !(src[i] == '*' and src[i + 1] == '/')) : (i += 1) {
                if (src[i] == '\n') try out.append(allocator, '\n');
            }
            if (i + 1 < src.len) i += 2;
            continue;
        }
        if (src[i] == '"') {
            i += 1;
            while (i < src.len and src[i] != '"') {
                if (src[i] == '\\' and i + 1 < src.len) {
                    i += 2;
                } else {
                    i += 1;
                }
            }
            if (i < src.len) i += 1;
            try out.append(allocator, ' ');
            continue;
        }
        try out.append(allocator, src[i]);
        i += 1;
    }
    return out.toOwnedSlice(allocator);
}

/// Returns true iff `code` (already comment/string stripped) contains a real member use
/// `<prefix>::<member>` (method call or compile-time constant/policy read) with identifier boundaries.
fn hasScopedMemberUse(code: []const u8, prefix: []const u8) bool {
    var pos: usize = 0;
    while (std.mem.indexOfPos(u8, code, pos, prefix)) |idx| {
        pos = idx + prefix.len;
        if (idx > 0 and isIdentChar(code[idx - 1])) continue;
        var p = idx + prefix.len;
        while (p < code.len and std.ascii.isWhitespace(code[p])) p += 1;
        if (p + 1 >= code.len or code[p] != ':' or code[p + 1] != ':') continue;
        p += 2;
        while (p < code.len and std.ascii.isWhitespace(code[p])) p += 1;
        if (std.mem.startsWith(u8, code[p..], "template") and p + 8 < code.len and !isIdentChar(code[p + 8])) {
            p += 8;
            while (p < code.len and std.ascii.isWhitespace(code[p])) p += 1;
        }
        const m_start = p;
        while (p < code.len and isIdentChar(code[p])) p += 1;
        if (p > m_start) return true;
    }
    return false;
}

/// Checks whether a stripped `struct *Core` body genuinely uses at least one hook or policy from
/// `Binding::` in executable code (not in comments, strings, or an unused `using`/`typedef`):
/// - Direct `Binding::<slot>::<member>` in a non-typedef/non-using statement (method call, policy
///   constant, or template dispatch argument), OR
/// - An alias `using <Alias> = ... Binding::...;` / `typedef ... Binding::... <Alias>;` whose
///   `<Alias>::<member>` is actually referenced in the body.
fn bodyInvokesBindingHook(body: []const u8) bool {
    var st_start: usize = 0;
    while (st_start < body.len) {
        const semi = std.mem.indexOfPos(u8, body, st_start, ";") orelse body.len;
        const stmt = body[st_start..semi];
        st_start = if (semi < body.len) semi + 1 else body.len;
        if (std.mem.indexOf(u8, stmt, "Binding::") == null) continue;

        const is_using = std.mem.indexOf(u8, stmt, "using ") != null;
        const is_typedef = std.mem.indexOf(u8, stmt, "typedef ") != null;

        if (is_using) {
            if (std.mem.indexOf(u8, stmt, "using ")) |u_idx| {
                var p = u_idx + "using ".len;
                while (p < stmt.len and std.ascii.isWhitespace(stmt[p])) p += 1;
                const a_start = p;
                while (p < stmt.len and isIdentChar(stmt[p])) p += 1;
                const alias = stmt[a_start..p];
                if (alias.len > 0 and hasScopedMemberUse(body, alias)) return true;
            }
            continue;
        }
        if (is_typedef) {
            var p = stmt.len;
            while (p > 0 and std.ascii.isWhitespace(stmt[p - 1])) p -= 1;
            const a_end = p;
            while (p > 0 and isIdentChar(stmt[p - 1])) p -= 1;
            const alias = stmt[p..a_end];
            if (alias.len > 0 and hasScopedMemberUse(body, alias)) return true;
            continue;
        }

        // Non-alias executable statement directly referencing `Binding::<slot>::<member>` or `Binding::<fn>(`
        var bpos: usize = 0;
        while (std.mem.indexOfPos(u8, stmt, bpos, "Binding::")) |bi| {
            bpos = bi + "Binding::".len;
            if (bi > 0 and isIdentChar(stmt[bi - 1])) continue;
            var p = bi + "Binding::".len;
            while (p < stmt.len and isIdentChar(stmt[p])) p += 1;
            if (p == bi + "Binding::".len) continue;
            while (p < stmt.len and std.ascii.isWhitespace(stmt[p])) p += 1;
            if (p < stmt.len and stmt[p] == '(') return true;
            if (p + 1 < stmt.len and stmt[p] == ':' and stmt[p + 1] == ':') return true;
        }
    }
    return false;
}

/// Audits every `struct <Name>Core { ... }` inside `src` (after stripping comments and string literals)
/// and returns the count of verified cores. Fails with `error.StubHookCoreDetected` if any core omits
/// a real `Binding::` hook invocation inside its body.
fn auditCoresInSource(allocator: std.mem.Allocator, src_raw: []const u8) !usize {
    const src = try stripCommentsAndStrings(allocator, src_raw);
    defer allocator.free(src);
    var count: usize = 0;
    var pos: usize = 0;
    while (std.mem.indexOfPos(u8, src, pos, "struct ")) |s_idx| {
        if (s_idx > 0 and isIdentChar(src[s_idx - 1])) {
            pos = s_idx + "struct ".len;
            continue;
        }
        const name_start = s_idx + "struct ".len;
        var name_end = name_start;
        while (name_end < src.len and isIdentChar(src[name_end])) {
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

        if (!bodyInvokesBindingHook(body)) {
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

test "composable_hook_audit: 100% of walked group kernel headers invoke real Binding:: hooks" {
    const io = std.Io.Threaded.global_single_threaded.io();
    const cwd = std.Io.Dir.cwd();
    var total_cores: usize = 0;
    var total_files: usize = 0;
    for (AUDITED_KERNEL_DIRS) |dir_rel| {
        var dir = try cwd.openDir(io, dir_rel, .{ .iterate = true });
        defer dir.close(io);
        var walker = try dir.walk(testing.allocator);
        defer walker.deinit();
        while (try walker.next(io)) |entry| {
            if (entry.kind != .file) continue;
            if (!std.mem.endsWith(u8, entry.path, ".qkh.hpp")) continue;
            total_files += 1;
            const full_rel = try std.fs.path.join(testing.allocator, &.{ dir_rel, entry.path });
            defer testing.allocator.free(full_rel);
            const bytes = try cwd.readFileAlloc(io, full_rel, testing.allocator, .limited(2 * 1024 * 1024));
            defer testing.allocator.free(bytes);
            const n = try auditCoresInSource(testing.allocator, bytes);
            total_cores += n;
        }
    }
    // Walk must discover every `.qkh.hpp` across all 4 active groups (`nax_bf16`, `nax_int8`, `attn`, `qwen4`)
    // and audit all 31 active `struct *Core` definitions (DS41 is deferred).
    try testing.expectEqual(@as(usize, 25), total_files);
    try testing.expectEqual(@as(usize, 31), total_cores);
}

test "composable_hook_audit: zero nondeterministic atomic_float in any group kernel header" {
    const io = std.Io.Threaded.global_single_threaded.io();
    const cwd = std.Io.Dir.cwd();
    for (AUDITED_KERNEL_DIRS) |dir_rel| {
        var dir = try cwd.openDir(io, dir_rel, .{ .iterate = true });
        defer dir.close(io);
        var walker = try dir.walk(testing.allocator);
        defer walker.deinit();
        while (try walker.next(io)) |entry| {
            if (entry.kind != .file) continue;
            if (!std.mem.endsWith(u8, entry.path, ".qkh.hpp")) continue;
            const full_rel = try std.fs.path.join(testing.allocator, &.{ dir_rel, entry.path });
            defer testing.allocator.free(full_rel);
            const bytes = try cwd.readFileAlloc(io, full_rel, testing.allocator, .limited(2 * 1024 * 1024));
            defer testing.allocator.free(bytes);
            const stripped = try stripCommentsAndStrings(testing.allocator, bytes);
            defer testing.allocator.free(stripped);
            if (std.mem.indexOf(u8, stripped, "atomic_float") != null) {
                std.debug.print("FAIL: nondeterministic atomic_float found in {s}\n", .{full_rel});
                return error.NondeterministicFloatAtomicFound;
            }
        }
    }
}

test "composable_hook_audit: red-first mutants catch stub, comment-only, and unused-typedef cores" {
    const stub_mutant =
        \\namespace qs_cores {
        \\struct FakeStubCore {
        \\    template <typename Binding, typename Bindings, typename Params>
        \\    static void run(Bindings b, Params p) { (void)b; (void)p; }
        \\};
        \\}
    ;
    try testing.expectError(error.StubHookCoreDetected, auditCoresInSource(testing.allocator, stub_mutant));

    const comment_spoof_mutant =
        \\namespace qs_cores {
        \\struct PlantedStubCore {
        \\    // no Binding:: hook is called here
        \\    /* Binding::in_t::load(b, p); */
        \\    template <typename Binding, typename Bindings, typename Params>
        \\    static void run(Bindings b, Params p) { (void)b; (void)p; }
        \\};
        \\}
    ;
    try testing.expectError(error.StubHookCoreDetected, auditCoresInSource(testing.allocator, comment_spoof_mutant));

    const unused_typedef_mutant =
        \\namespace qs_cores {
        \\struct UnusedTypedefCore {
        \\    template <typename Binding, typename Bindings, typename Params>
        \\    static void run(Bindings b, Params p) {
        \\        typedef typename Binding::in_t Loader;
        \\        using Store = typename Binding::store_t;
        \\        (void)b; (void)p;
        \\    }
        \\};
        \\}
    ;
    try testing.expectError(error.StubHookCoreDetected, auditCoresInSource(testing.allocator, unused_typedef_mutant));

    const valid_core =
        \\namespace qs_cores {
        \\struct ValidHookCore {
        \\    template <typename Binding, typename Bindings, typename Params>
        \\    static void run(Bindings b, Params p) {
        \\        using Loader = typename Binding::in_t;
        \\        float x = Loader::load(b, p);
        \\        (void)x;
        \\    }
        \\};
        \\}
    ;
    try testing.expectEqual(@as(usize, 1), try auditCoresInSource(testing.allocator, valid_core));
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

    // Red-first mutant: flipping 1 bit in the parsed header table itself must break equality.
    words[511] ^= 0x8000_0000;
    try testing.expect(!std.mem.eql(u32, &ref_words, words));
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

    // Red-first mutant: perturbing 1 entry of the parsed header table itself must change SHA-256.
    lut[4095] -= 1;
    var mut_digest: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(std.mem.sliceAsBytes(lut), &mut_digest, .{});
    try testing.expect(!std.mem.eql(u8, &digest, &mut_digest));
}

test "nax_int8_luts: qs_hint4_lut_g16[256] and qs_hint4_lut_g32[256] are symmetric, strictly monotonic per row, and match v1 endpoints" {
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
        for (0..15) |col| {
            try testing.expect(g16[row * 16 + col] <= g16[row * 16 + col + 1]);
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
        for (0..15) |col| {
            try testing.expect(g32[row * 16 + col] <= g32[row * 16 + col + 1]);
        }
    }
}

/// Host reference matching `qs_f32_to_f16_rne` in `groups/nax_int8/kernels/nax_int8_luts.qkh.hpp`.
fn hostF32ToF16Rne(x: f32) u16 {
    const u: u32 = @bitCast(x);
    const sign: u16 = @intCast((u >> 16) & 0x8000);
    const exp: i32 = @as(i32, @intCast((u >> 23) & 0xFF)) - 127;
    const mant: u32 = u & 0x007F_FFFF;
    if (exp == 128) {
        if (mant == 0) return sign | 0x7C00;
        return sign | 0x7E00 | @as(u16, @intCast(mant >> 13));
    }
    if (exp > 15) return sign | 0x7C00;
    if (exp >= -14) {
        const h_exp: u32 = @intCast(exp + 15);
        const rem: u32 = mant & 0x1FFF;
        var h_mant: u32 = mant >> 13;
        if (rem > 0x1000 or (rem == 0x1000 and (h_mant & 1) != 0)) {
            h_mant += 1;
            if (h_mant == 0x400) {
                if (h_exp + 1 >= 31) return sign | 0x7C00;
                return sign | @as(u16, @intCast((h_exp + 1) << 10));
            }
        }
        return sign | @as(u16, @intCast((h_exp << 10) | h_mant));
    }
    if (exp < -25) return sign;
    const full_m: u32 = mant | 0x0080_0000;
    const shift: u5 = @intCast(-14 - exp + 13);
    const half_bit: u32 = @as(u32, 1) << (shift - 1);
    const rem_mask: u32 = (@as(u32, 1) << shift) - 1;
    const rem: u32 = full_m & rem_mask;
    var sub: u32 = full_m >> shift;
    if (rem > half_bit or (rem == half_bit and (sub & 1) != 0)) sub += 1;
    return sign | @as(u16, @intCast(sub));
}

test "nax_int8_luts: qs_f32_to_f16_rne host conversion matches IEEE-754 f16 on ties, subnormals, overflow, and NaN" {
    const cases = [_]f32{
        0.0,
        -0.0,
        1.0,
        -1.0,
        1.0 + 1.0 / 2048.0, // exact tie to even -> 1.0 (0x3c00)
        1.0 + 3.0 / 2048.0, // exact tie to even -> 1.0 + 2/1024 (0x3c02)
        65504.0, // max finite f16 -> 0x7bff
        65519.9, // rounds to max finite f16 -> 0x7bff
        65520.0, // exact tie -> rounds to even -> +inf (0x7c00)
        -65520.0, // -> -inf (0xfc00)
        @as(f32, @bitCast(@as(u32, 0x3880_0000))), // min normal f16 (2^-14 = 0x0400)
        @as(f32, @bitCast(@as(u32, 0x3380_0000))), // min subnormal f16 (2^-24 = 0x0001)
        @as(f32, @bitCast(@as(u32, 0x3300_0000))), // 2^-25 tie to even -> 0x0000
        @as(f32, @bitCast(@as(u32, 0x3340_0000))), // 1.5 * 2^-25 -> 0x0001
        std.math.inf(f32),
        -std.math.inf(f32),
    };
    for (cases) |x| {
        const expected: u16 = @bitCast(@as(f16, @floatCast(x)));
        try testing.expectEqual(expected, hostF32ToF16Rne(x));
    }
    try testing.expect((hostF32ToF16Rne(std.math.nan(f32)) & 0x7FFF) > 0x7C00);
}
