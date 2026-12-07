//! A `hint8-rf` pack's reader (the HINT8 standard's row-scaled form, `I8-H<h>-RF`): its marker and the one rule that
//! tells its tensors from the source's. MLX-free; `zig build test` runs its tests.
//!
//! - Marker (rules 21, 22): the top-level `hint8_quant` block with `format` "hint8-rf", `hadamard` the default h and
//!   `hadamard_by_suffix` for the tensors whose h differs; a tensor's h is the value of the longest key that ends its
//!   base name at a `.` boundary, else `hadamard`. h is 256 or 64; a `block_size` is refused.
//! - Recognition (Schema v1, rule 24): a HINT8-RF tensor is an I8 `<base>.weight` ([N, K] or [E, N, K]) with an F32
//!   `<base>.scales` of [N] or [E, N] and no other sibling. Every other tensor keeps its source form and is read by
//!   its source format.
//! - Rows (rule 23): a HINT8-RF tensor holds the source's N rows, unpadded; the loader pads where its kernels tile.
const std = @import("std");

pub const format = "hint8-rf";
/// The most suffix keys a marker may name, and the longest key.
pub const max_suffixes = 8;
pub const max_suffix_len = 96;
/// K's upper bound for the form.
pub const max_k: u64 = 133_144;

pub const Marker = struct {
    h: u32 = 256,
    n: usize = 0,
    keys: [max_suffixes][max_suffix_len]u8 = undefined,
    key_len: [max_suffixes]usize = @splat(0),
    key_h: [max_suffixes]u32 = @splat(0),

    pub fn key(m: *const Marker, i: usize) []const u8 {
        return m.keys[i][0..m.key_len[i]];
    }

    /// A base name's h: the longest key that ends `base` at a `.` boundary (or is all of it), else the default.
    pub fn hFor(m: *const Marker, base: []const u8) u32 {
        var best: usize = 0;
        var h = m.h;
        for (0..m.n) |i| {
            const k = m.key(i);
            if (k.len <= best or !endsAtBoundary(base, k)) continue;
            best = k.len;
            h = m.key_h[i];
        }
        return h;
    }
};

fn endsAtBoundary(base: []const u8, suffix: []const u8) bool {
    if (!std.mem.endsWith(u8, base, suffix)) return false;
    return base.len == suffix.len or base[base.len - suffix.len - 1] == '.';
}

fn validH(v: std.json.Value) ?u32 {
    if (v != .integer) return null;
    return if (v.integer == 256 or v.integer == 64) @intCast(v.integer) else null;
}

pub const Parsed = union(enum) {
    /// No `hint8-rf` block: not a `hint8-rf` pack.
    none,
    ok: Marker,
    refused: []const u8,
};

/// The marker of a pack's config.json root (rules 21, 22).
pub fn parse(root: std.json.ObjectMap) Parsed {
    const q = root.get("hint8_quant") orelse return .none;
    if (q != .object) return .none;
    const f = q.object.get("format") orelse return .none;
    if (f != .string or !std.mem.eql(u8, f.string, format)) return .none;
    if (q.object.get("block_size") != null) return .{ .refused = "hint8_quant: a hint8-rf marker has no block_size" };
    var m: Marker = .{};
    if (q.object.get("hadamard")) |v| m.h = validH(v) orelse return .{ .refused = "hint8_quant: hadamard must be 256 or 64" } else return .{ .refused = "hint8_quant: a hint8-rf marker names its default hadamard" };
    if (q.object.get("hadamard_by_suffix")) |bs| {
        if (bs != .object) return .{ .refused = "hint8_quant: hadamard_by_suffix must be an object" };
        if (bs.object.count() > max_suffixes) return .{ .refused = "hint8_quant: too many hadamard_by_suffix keys" };
        var it = bs.object.iterator();
        while (it.next()) |e| {
            const k = e.key_ptr.*;
            if (k.len == 0 or k.len > max_suffix_len) return .{ .refused = "hint8_quant: a hadamard_by_suffix key is empty or too long" };
            const h = validH(e.value_ptr.*) orelse return .{ .refused = "hint8_quant: a hadamard_by_suffix value must be 256 or 64" };
            @memcpy(m.keys[m.n][0..k.len], k);
            m.key_len[m.n] = k.len;
            m.key_h[m.n] = h;
            m.n += 1;
        }
    }
    return .{ .ok = m };
}

/// A tensor's dtype and shape, as a safetensors header or a loaded array names them.
pub const Facts = struct {
    int8: bool = false,
    float32: bool = false,
    shape: []const i64,
};

pub const Kind = enum { linear, bank };

pub const Checked = union(enum) {
    /// Not a HINT8-RF tensor: the source's form (its `.weight` is not I8).
    source,
    rf: Kind,
    refused: []const u8,
};

/// Rule 24's recognition and rules 22, 23's checks on one base: `w` its `.weight`, `s` its `.scales` (null = absent),
/// `other` = it has another sibling (`.biases`), `h` its marker h.
pub fn check(w: Facts, s: ?Facts, other: bool, h: u32) Checked {
    if (!w.int8) return .source;
    const kind: Kind = switch (w.shape.len) {
        2 => .linear,
        3 => .bank,
        else => return .{ .refused = "a hint8-rf weight is not [N, K] or [E, N, K]" },
    };
    const sc = s orelse return .{ .refused = "a hint8-rf weight has no .scales" };
    if (!sc.float32) return .{ .refused = "a hint8-rf .scales is not F32" };
    if (other) return .{ .refused = "a hint8-rf weight has a sibling other than .scales" };
    if (sc.shape.len != w.shape.len - 1) return .{ .refused = "a hint8-rf .scales is not [N] or [E, N]" };
    for (sc.shape, w.shape[0 .. w.shape.len - 1]) |a, b| if (a != b) return .{ .refused = "a hint8-rf .scales does not match its weight's rows" };
    const k = w.shape[w.shape.len - 1];
    if (h != 256 and h != 64) return .{ .refused = "a hint8-rf tensor's h is not 256 or 64" };
    if (k <= 0 or @rem(k, @as(i64, h)) != 0) return .{ .refused = "a hint8-rf tensor's h does not divide K" };
    if (@as(u64, @intCast(k)) > max_k) return .{ .refused = "a hint8-rf tensor's K is past 133,144" };
    return .{ .rf = kind };
}

const testing = std.testing;

fn markerOf(json: []const u8) !Parsed {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const doc = try std.json.parseFromSliceLeaky(std.json.Value, arena.allocator(), json, .{});
    return parse(doc.object);
}

test "pack rf: the marker gives each base its h by the longest suffix at a dot boundary, and refuses bad keys" {
    const p = try markerOf("{\"hint8_quant\":{\"format\":\"hint8-rf\",\"hadamard\":256,\"hadamard_by_suffix\":{\"mlp.experts.w2\":64,\"experts.w2\":256},\"quantized_tensors\":3}}");
    const m = p.ok;
    try testing.expectEqual(@as(u32, 64), m.hFor("model.llm.layers.3.mlp.experts.w2"));
    try testing.expectEqual(@as(u32, 256), m.hFor("model.llm.layers.3.mlp.experts.w13"));
    try testing.expectEqual(@as(u32, 256), m.hFor("model.llm.layers.3.mlp.xexperts.w2"));
    try testing.expectEqual(@as(u32, 256), m.hFor("model.llm.unembed"));
    try testing.expect((try markerOf("{\"hint8_quant\":{\"format\":\"hint8\",\"block_size\":256}}")) == .none);
    try testing.expect((try markerOf("{\"model_type\":\"inkling2_loop\"}")) == .none);
    for ([_][]const u8{
        "{\"hint8_quant\":{\"format\":\"hint8-rf\",\"hadamard\":256,\"block_size\":256}}",
        "{\"hint8_quant\":{\"format\":\"hint8-rf\",\"hadamard\":128}}",
        "{\"hint8_quant\":{\"format\":\"hint8-rf\"}}",
        "{\"hint8_quant\":{\"format\":\"hint8-rf\",\"hadamard\":256,\"hadamard_by_suffix\":{\"mlp.experts.w2\":32}}}",
        "{\"hint8_quant\":{\"format\":\"hint8-rf\",\"hadamard\":256,\"hadamard_by_suffix\":[64]}}",
    }) |bad| try testing.expect((try markerOf(bad)) == .refused);
}

test "pack rf: a HINT8-RF base and a source-quantized base side by side, and the refusals" {
    // A HINT8-RF bank (I8 codes, F32 row scales) beside a source-quantized bank (U32 words with U8 scales).
    const rf_w: Facts = .{ .int8 = true, .shape = &.{ 128, 2304, 1152 } };
    const rf_s: Facts = .{ .float32 = true, .shape = &.{ 128, 2304 } };
    try testing.expectEqual(Checked{ .rf = .bank }, check(rf_w, rf_s, false, 64));
    const src_w: Facts = .{ .shape = &.{ 128, 2304, 144 } };
    const src_s: Facts = .{ .shape = &.{ 128, 2304, 72 } };
    try testing.expectEqual(Checked.source, check(src_w, src_s, true, 64));
    // A linear at h 256.
    try testing.expectEqual(Checked{ .rf = .linear }, check(.{ .int8 = true, .shape = &.{ 6552, 2304 } }, .{ .float32 = true, .shape = &.{6552} }, false, 256));
    // Refusals: no scales, F16 scales, a biases sibling, block-scaled scales, mismatched rows, h not dividing K, a bad h.
    try testing.expect(check(.{ .int8 = true, .shape = &.{ 64, 256 } }, null, false, 256) == .refused);
    try testing.expect(check(.{ .int8 = true, .shape = &.{ 64, 256 } }, .{ .shape = &.{64} }, false, 256) == .refused);
    try testing.expect(check(.{ .int8 = true, .shape = &.{ 64, 256 } }, .{ .float32 = true, .shape = &.{64} }, true, 256) == .refused);
    try testing.expect(check(.{ .int8 = true, .shape = &.{ 64, 256 } }, .{ .float32 = true, .shape = &.{ 64, 1 } }, false, 256) == .refused);
    try testing.expect(check(.{ .int8 = true, .shape = &.{ 64, 256 } }, .{ .float32 = true, .shape = &.{65} }, false, 256) == .refused);
    try testing.expect(check(.{ .int8 = true, .shape = &.{ 64, 320 } }, .{ .float32 = true, .shape = &.{64} }, false, 256) == .refused);
    try testing.expect(check(.{ .int8 = true, .shape = &.{ 64, 256 } }, .{ .float32 = true, .shape = &.{64} }, false, 128) == .refused);
}
