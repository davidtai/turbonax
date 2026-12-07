//! A `hint8-rf` pack's files (the HINT8 standard's rules 21, 23 and 24), MLX-free: the caller gives each HINT8-RF
//! tensor's bytes. `zig build test` runs its tests.
//! - Source shards are rewritten without the tensors the HINT8-RF tensors replace; every other tensor's dtype, shape
//!   and bytes are copied unchanged, with the shard's `__metadata__`.
//! - HINT8-RF tensors go in shards of their own: `<base>.weight` I8 and `<base>.scales` F32, the source's rows.
//! - `config.json` is the source's text with the `hint8_quant` marker added after its last member; the index maps
//!   every tensor to its shard.
const std = @import("std");
const hint8_rf = @import("rf.zig");

pub const Error = error{ Hint8PackBadHeader, Hint8PackRead, Hint8PackWrite, Hint8PackBadTensor, Hint8PackConfig };

/// One tensor of a safetensors header.
pub const Entry = struct {
    name: []const u8,
    dtype: []const u8,
    shape: []const u64,
    /// The byte range in the shard's data section.
    begin: u64 = 0,
    end: u64 = 0,
};

pub const Header = struct {
    entries: []const Entry = &.{},
    /// `__metadata__`'s pairs, in order.
    meta: []const [2][]const u8 = &.{},
};

/// A tensor the writer adds, with its bytes (row-major).
pub const Add = struct {
    name: []const u8,
    dtype: []const u8,
    shape: []const u64,
    bytes: []const u8,
};

fn dtypeBytes(dt: []const u8) ?u64 {
    const table = [_]struct { []const u8, u64 }{
        .{ "I8", 1 }, .{ "U8", 1 }, .{ "BOOL", 1 }, .{ "F8_E4M3", 1 }, .{ "F8_E5M2", 1 }, .{ "I16", 2 }, .{ "U16", 2 },
        .{ "F16", 2 }, .{ "BF16", 2 }, .{ "I32", 4 },  .{ "U32", 4 },   .{ "F32", 4 },     .{ "I64", 8 },     .{ "U64", 8 },
        .{ "F64", 8 },
    };
    for (table) |t| if (std.mem.eql(u8, t[0], dt)) return t[1];
    return null;
}

fn elems(shape: []const u64) u64 {
    var n: u64 = 1;
    for (shape) |d| n *= d;
    return n;
}

/// A safetensors header's JSON, every allocation in `a` (an arena).
pub fn parseHeader(a: std.mem.Allocator, json: []const u8) !Header {
    const doc = std.json.parseFromSliceLeaky(std.json.Value, a, json, .{}) catch return error.Hint8PackBadHeader;
    if (doc != .object) return error.Hint8PackBadHeader;
    var entries: std.ArrayList(Entry) = .empty;
    var meta: std.ArrayList([2][]const u8) = .empty;
    var it = doc.object.iterator();
    while (it.next()) |e| {
        const k = e.key_ptr.*;
        const v = e.value_ptr.*;
        if (v != .object) return error.Hint8PackBadHeader;
        if (std.mem.eql(u8, k, "__metadata__")) {
            var mi = v.object.iterator();
            while (mi.next()) |m| {
                if (m.value_ptr.* != .string) return error.Hint8PackBadHeader;
                try meta.append(a, .{ m.key_ptr.*, m.value_ptr.*.string });
            }
            continue;
        }
        const dt = v.object.get("dtype") orelse return error.Hint8PackBadHeader;
        const sh = v.object.get("shape") orelse return error.Hint8PackBadHeader;
        const offs = v.object.get("data_offsets") orelse return error.Hint8PackBadHeader;
        if (dt != .string or sh != .array or offs != .array or offs.array.items.len != 2) return error.Hint8PackBadHeader;
        const shape = try a.alloc(u64, sh.array.items.len);
        for (sh.array.items, shape) |d, *o| {
            if (d != .integer or d.integer < 0) return error.Hint8PackBadHeader;
            o.* = @intCast(d.integer);
        }
        const lo = offs.array.items[0];
        const hi = offs.array.items[1];
        if (lo != .integer or hi != .integer or lo.integer < 0 or hi.integer < lo.integer) return error.Hint8PackBadHeader;
        const ent: Entry = .{ .name = k, .dtype = dt.string, .shape = shape, .begin = @intCast(lo.integer), .end = @intCast(hi.integer) };
        const size = dtypeBytes(ent.dtype) orelse return error.Hint8PackBadHeader;
        if (ent.end - ent.begin != size * elems(ent.shape)) return error.Hint8PackBadHeader;
        try entries.append(a, ent);
    }
    return .{ .entries = entries.items, .meta = meta.items };
}

/// `s` as a JSON string.
pub fn jsonStr(out: *std.ArrayList(u8), a: std.mem.Allocator, s: []const u8) !void {
    try out.append(a, '"');
    for (s) |ch| switch (ch) {
        '"' => try out.appendSlice(a, "\\\""),
        '\\' => try out.appendSlice(a, "\\\\"),
        0...0x1f => try out.print(a, "\\u{x:0>4}", .{ch}),
        else => try out.append(a, ch),
    };
    try out.append(a, '"');
}

fn entryJson(out: *std.ArrayList(u8), a: std.mem.Allocator, name: []const u8, dtype: []const u8, shape: []const u64, begin: u64, end: u64) !void {
    try jsonStr(out, a, name);
    try out.appendSlice(a, ":{\"dtype\":");
    try jsonStr(out, a, dtype);
    try out.appendSlice(a, ",\"shape\":[");
    for (shape, 0..) |d, i| try out.print(a, "{s}{d}", .{ if (i == 0) "" else ",", d });
    try out.print(a, "],\"data_offsets\":[{d},{d}]}}", .{ begin, end });
}

/// What one shard holds after the rewrite.
pub const Written = struct {
    /// The tensors kept from the source, and the tensors added.
    kept: []const []const u8 = &.{},
    added: []const []const u8 = &.{},
    /// The data section's bytes.
    data_bytes: u64 = 0,
};

/// Writes one shard to `out` (`writeAll`): the entries of `src` not in `drop`, their bytes read from `in` (`readAt` over
/// the source file, `data_start` its data section) unchanged, then `adds`. `in` may be null when `src` is empty.
pub fn writeShard(a: std.mem.Allocator, in: anytype, data_start: u64, src: Header, drop: *const std.StringHashMapUnmanaged(void), adds: []const Add, out: anytype) !Written {
    var kept: std.ArrayList([]const u8) = .empty;
    var added: std.ArrayList([]const u8) = .empty;
    var hdr: std.ArrayList(u8) = .empty;
    try hdr.append(a, '{');
    var first = true;
    if (src.meta.len > 0) {
        try hdr.appendSlice(a, "\"__metadata__\":{");
        for (src.meta, 0..) |m, i| {
            if (i > 0) try hdr.append(a, ',');
            try jsonStr(&hdr, a, m[0]);
            try hdr.append(a, ':');
            try jsonStr(&hdr, a, m[1]);
        }
        try hdr.append(a, '}');
        first = false;
    }
    var at: u64 = 0;
    for (src.entries) |e| {
        if (drop.contains(e.name)) continue;
        if (!first) try hdr.append(a, ',');
        first = false;
        try entryJson(&hdr, a, e.name, e.dtype, e.shape, at, at + (e.end - e.begin));
        at += e.end - e.begin;
        try kept.append(a, e.name);
    }
    for (adds) |t| {
        const size = dtypeBytes(t.dtype) orelse return error.Hint8PackBadTensor;
        if (t.bytes.len != size * elems(t.shape)) return error.Hint8PackBadTensor;
        for (kept.items) |k| if (std.mem.eql(u8, k, t.name)) return error.Hint8PackBadTensor;
        if (!first) try hdr.append(a, ',');
        first = false;
        try entryJson(&hdr, a, t.name, t.dtype, t.shape, at, at + t.bytes.len);
        at += t.bytes.len;
        try added.append(a, t.name);
    }
    try hdr.append(a, '}');
    // The data section starts 8-aligned (the header padded with spaces).
    while ((8 + hdr.items.len) % 8 != 0) try hdr.append(a, ' ');
    var len8: [8]u8 = undefined;
    std.mem.writeInt(u64, &len8, hdr.items.len, .little);
    try out.writeAll(&len8);
    try out.writeAll(hdr.items);
    if (kept.items.len > 0) {
        // One copy buffer, outside the caller's arena (a pack's shards would each leave theirs there).
        const buf = try std.heap.page_allocator.alloc(u8, 64 << 20);
        defer std.heap.page_allocator.free(buf);
        for (src.entries) |e| {
            if (drop.contains(e.name)) continue;
            var off = e.begin;
            while (off < e.end) {
                const n: usize = @intCast(@min(e.end - off, buf.len));
                try in.?.readAt(buf[0..n], data_start + off);
                try out.writeAll(buf[0..n]);
                off += n;
            }
        }
    }
    for (adds) |t| try out.writeAll(t.bytes);
    return .{ .kept = kept.items, .added = added.items, .data_bytes = at };
}

/// A `hadamard_by_suffix` entry: the tensors whose base name ends with `suffix` at a `.` boundary take h `h`.
pub const Suffix = struct { suffix: []const u8, h: u32 };

/// The `hint8-rf` marker (rule 21): the default h `h` and the suffixes whose h differs.
pub fn markerJson(a: std.mem.Allocator, h: u32, suffixes: []const Suffix, quantized: u64, source: []const u8) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    try out.appendSlice(a, "{ \"format\": ");
    try jsonStr(&out, a, hint8_rf.format);
    try out.print(a, ", \"hadamard\": {d}", .{h});
    if (suffixes.len > 0) {
        try out.appendSlice(a, ", \"hadamard_by_suffix\": { ");
        for (suffixes, 0..) |sf, i| {
            if (i > 0) try out.appendSlice(a, ", ");
            try jsonStr(&out, a, sf.suffix);
            try out.print(a, ": {d}", .{sf.h});
        }
        try out.appendSlice(a, " }");
    }
    try out.print(a, ", \"quantized_tensors\": {d}, \"source\": ", .{quantized});
    try jsonStr(&out, a, source);
    try out.appendSlice(a, " }");
    return out.items;
}

/// `config` (the source's config.json) with `"hint8_quant": marker` added after its last member; every other byte,
/// `quantization_config` included, as it was. Refuses a config that is not an object or already has `hint8_quant`.
pub fn withMarker(a: std.mem.Allocator, config: []const u8, marker: []const u8) ![]u8 {
    const doc = std.json.parseFromSliceLeaky(std.json.Value, a, config, .{}) catch return error.Hint8PackConfig;
    if (doc != .object or doc.object.get("hint8_quant") != null) return error.Hint8PackConfig;
    const trimmed = std.mem.trimEnd(u8, config, " \t\r\n");
    if (trimmed.len == 0 or trimmed[trimmed.len - 1] != '}') return error.Hint8PackConfig;
    const body = std.mem.trimEnd(u8, trimmed[0 .. trimmed.len - 1], " \t\r\n");
    const empty = body.len > 0 and body[body.len - 1] == '{';
    var out: std.ArrayList(u8) = .empty;
    try out.appendSlice(a, body);
    try out.appendSlice(a, if (empty) "\n  \"hint8_quant\": " else ",\n  \"hint8_quant\": ");
    try out.appendSlice(a, marker);
    try out.appendSlice(a, config[body.len..]);
    return out.items;
}

/// The index: every tensor to its shard, and the data bytes.
pub fn indexJson(a: std.mem.Allocator, names: []const []const u8, shards: []const []const u8, total: u64) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    try out.print(a, "{{\n  \"metadata\": {{ \"total_size\": {d} }},\n  \"weight_map\": {{", .{total});
    for (names, shards, 0..) |n, s, i| {
        try out.appendSlice(a, if (i == 0) "\n    " else ",\n    ");
        try jsonStr(&out, a, n);
        try out.appendSlice(a, ": ");
        try jsonStr(&out, a, s);
    }
    try out.appendSlice(a, "\n  }\n}\n");
    return out.items;
}

// ── files on disk (libc) ──

extern "c" fn fseeko(stream: *std.c.FILE, offset: i64, whence: c_int) c_int;

pub const FileIn = struct {
    f: *std.c.FILE,

    pub fn readAt(self: FileIn, buf: []u8, off: u64) !void {
        if (fseeko(self.f, @intCast(off), 0) != 0) return error.Hint8PackRead;
        if (std.c.fread(buf.ptr, 1, buf.len, self.f) != buf.len) return error.Hint8PackRead;
    }
};

pub const FileOut = struct {
    f: *std.c.FILE,

    pub fn writeAll(self: FileOut, bytes: []const u8) !void {
        if (bytes.len == 0) return;
        if (std.c.fwrite(bytes.ptr, 1, bytes.len, self.f) != bytes.len) return error.Hint8PackWrite;
    }
};

/// `dir/name` as a C string in `a`.
pub fn pathZ(a: std.mem.Allocator, dir: []const u8, name: []const u8) ![:0]u8 {
    return std.fmt.allocPrintSentinel(a, "{s}/{s}", .{ dir, name }, 0);
}

/// Opens `dir/name` for reading.
pub fn openIn(a: std.mem.Allocator, dir: []const u8, name: []const u8) !FileIn {
    const p = try pathZ(a, dir, name);
    return .{ .f = std.c.fopen(p.ptr, "rb") orelse return error.Hint8PackRead };
}

/// Creates `dir/name` for writing; an existing file is never replaced (`x`).
pub fn createOut(a: std.mem.Allocator, dir: []const u8, name: []const u8) !FileOut {
    const p = try pathZ(a, dir, name);
    return .{ .f = std.c.fopen(p.ptr, "wbx") orelse return error.Hint8PackWrite };
}

/// A shard's header and where its data starts.
pub fn readHeader(a: std.mem.Allocator, in: FileIn) !struct { hdr: Header, data_start: u64 } {
    var len8: [8]u8 = undefined;
    try in.readAt(&len8, 0);
    const n = std.mem.readInt(u64, &len8, .little);
    if (n > 512 << 20) return error.Hint8PackBadHeader;
    const json = try a.alloc(u8, @intCast(n));
    try in.readAt(json, 8);
    return .{ .hdr = try parseHeader(a, std.mem.trimEnd(u8, json, " ")), .data_start = 8 + n };
}

// ── tests ──

const testing = std.testing;

const MemIn = struct {
    bytes: []const u8,

    pub fn readAt(self: MemIn, buf: []u8, off: u64) !void {
        if (off + buf.len > self.bytes.len) return error.Hint8PackRead;
        @memcpy(buf, self.bytes[@intCast(off)..][0..buf.len]);
    }
};

const MemOut = struct {
    list: *std.ArrayList(u8),
    a: std.mem.Allocator,

    pub fn writeAll(self: MemOut, bytes: []const u8) !void {
        try self.list.appendSlice(self.a, bytes);
    }
};

fn shardOf(a: std.mem.Allocator, file: []const u8) !struct { hdr: Header, data: []const u8 } {
    const n = std.mem.readInt(u64, file[0..8], .little);
    try testing.expect((8 + n) % 8 == 0);
    return .{ .hdr = try parseHeader(a, std.mem.trimEnd(u8, file[8..][0..@intCast(n)], " ")), .data = file[@intCast(8 + n)..] };
}

fn bytesOf(sh: anytype, name: []const u8) ?[]const u8 {
    for (sh.hdr.entries) |e| if (std.mem.eql(u8, e.name, name)) return sh.data[@intCast(e.begin)..@intCast(e.end)];
    return null;
}

fn entryOf(hdr: Header, name: []const u8) ?Entry {
    for (hdr.entries) |e| if (std.mem.eql(u8, e.name, name)) return e;
    return null;
}

test "pack files: a shard keeps every other tensor's bytes, drops the replaced ones, and its HINT8-RF tensors read back as HINT8-RF" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    // A source shard: a quantized linear (U32 codes, BF16 scales and biases), a norm, and a source bank's codes, block
    // scales and its kept per-expert amax.
    const wq: [16]u8 = @splat(7);
    const sc: [8]u8 = .{ 1, 2, 3, 4, 5, 6, 7, 8 };
    const bi: [8]u8 = .{ 9, 9, 9, 9, 8, 8, 8, 8 };
    const nrm: [6]u8 = .{ 0xAA, 0xBB, 0xCC, 0xDD, 0xEE, 0xFF };
    const bw: [8]u8 = .{ 0x10, 0x20, 0x30, 0x40, 0x50, 0x60, 0x70, 0x80 };
    const bs: [4]u8 = .{ 0x11, 0x22, 0x33, 0x44 };
    const amax: [8]u8 = .{ 0, 0, 0x80, 0x3F, 0, 0, 0, 0x40 };
    const src_adds = [_]Add{
        .{ .name = "model.llm.layers.0.attn.wq_du.weight", .dtype = "U32", .shape = &.{ 2, 2 }, .bytes = &wq },
        .{ .name = "model.llm.layers.0.attn.wq_du.scales", .dtype = "BF16", .shape = &.{ 2, 2 }, .bytes = &sc },
        .{ .name = "model.llm.layers.0.attn.wq_du.biases", .dtype = "BF16", .shape = &.{ 2, 2 }, .bytes = &bi },
        .{ .name = "model.llm.layers.0.attn_norm.weight", .dtype = "BF16", .shape = &.{3}, .bytes = &nrm },
        .{ .name = "model.llm.layers.0.mlp.experts.w2_weight", .dtype = "U8", .shape = &.{ 2, 2, 2 }, .bytes = &bw },
        .{ .name = "model.llm.layers.0.mlp.experts.w2_weight_scale", .dtype = "F8_E4M3", .shape = &.{ 2, 2, 1 }, .bytes = &bs },
        .{ .name = "model.llm.layers.0.mlp.experts.w2_weight_amax", .dtype = "F32", .shape = &.{2}, .bytes = &amax },
    };
    const meta = [_][2][]const u8{.{ "format", "pt" }};
    var src_file: std.ArrayList(u8) = .empty;
    const none: std.StringHashMapUnmanaged(void) = .empty;
    _ = try writeShard(a, @as(?MemIn, null), 0, .{ .meta = &meta }, &none, &src_adds, MemOut{ .list = &src_file, .a = a });
    const src = try shardOf(a, src_file.items);
    try testing.expectEqual(@as(usize, 7), src.hdr.entries.len);

    // The rewrite: the linear and the bank's codes and block scales become HINT8-RF tensors (N 2, K 256 / 128).
    var drop: std.StringHashMapUnmanaged(void) = .empty;
    for ([_][]const u8{ "model.llm.layers.0.attn.wq_du.weight", "model.llm.layers.0.attn.wq_du.scales", "model.llm.layers.0.attn.wq_du.biases", "model.llm.layers.0.mlp.experts.w2_weight", "model.llm.layers.0.mlp.experts.w2_weight_scale" }) |n| try drop.put(a, n, {});
    const lin_q = try a.alloc(u8, 2 * 256);
    for (lin_q, 0..) |*b, i| b.* = @truncate(i *% 37);
    const lin_s: [8]u8 = .{ 0, 0, 0x80, 0x3C, 0, 0, 0, 0x3D };
    const bank_q = try a.alloc(u8, 2 * 2 * 128);
    for (bank_q, 0..) |*b, i| b.* = @truncate(i *% 11);
    const bank_s: [16]u8 = @splat(0x3C);
    const adds = [_]Add{
        .{ .name = "model.llm.layers.0.attn.wq_du.weight", .dtype = "I8", .shape = &.{ 2, 256 }, .bytes = lin_q },
        .{ .name = "model.llm.layers.0.attn.wq_du.scales", .dtype = "F32", .shape = &.{2}, .bytes = &lin_s },
        .{ .name = "model.llm.layers.0.mlp.experts.w2.weight", .dtype = "I8", .shape = &.{ 2, 2, 128 }, .bytes = bank_q },
        .{ .name = "model.llm.layers.0.mlp.experts.w2.scales", .dtype = "F32", .shape = &.{ 2, 2 }, .bytes = &bank_s },
    };
    var out_file: std.ArrayList(u8) = .empty;
    const w = try writeShard(a, @as(?MemIn, MemIn{ .bytes = src_file.items }), 8 + std.mem.readInt(u64, src_file.items[0..8], .little), src.hdr, &drop, &adds, MemOut{ .list = &out_file, .a = a });
    try testing.expectEqual(@as(usize, 2), w.kept.len);
    try testing.expectEqual(@as(usize, 4), w.added.len);
    const out = try shardOf(a, out_file.items);
    try testing.expectEqualStrings("pt", out.hdr.meta[0][1]);
    // Kept: the same dtype, shape and bytes.
    for ([_][]const u8{ "model.llm.layers.0.attn_norm.weight", "model.llm.layers.0.mlp.experts.w2_weight_amax" }) |n| {
        const e0 = entryOf(src.hdr, n).?;
        const e1 = entryOf(out.hdr, n).?;
        try testing.expectEqualStrings(e0.dtype, e1.dtype);
        try testing.expectEqualSlices(u64, e0.shape, e1.shape);
        try testing.expectEqualSlices(u8, bytesOf(src, n).?, bytesOf(out, n).?);
    }
    // Dropped: absent.
    for ([_][]const u8{ "model.llm.layers.0.attn.wq_du.biases", "model.llm.layers.0.mlp.experts.w2_weight", "model.llm.layers.0.mlp.experts.w2_weight_scale" }) |n| try testing.expect(entryOf(out.hdr, n) == null);
    // Added: their bytes, and rule 24's recognition reads them as HINT8-RF (the marker's h: 256, the down bank 64).
    try testing.expectEqualSlices(u8, lin_q, bytesOf(out, "model.llm.layers.0.attn.wq_du.weight").?);
    try testing.expectEqualSlices(u8, &bank_s, bytesOf(out, "model.llm.layers.0.mlp.experts.w2.scales").?);
    const cfg = try withMarker(a, "{\n  \"model_type\": \"inkling2_loop\",\n  \"quantization_config\": {\"quant_algo\": \"NVFP4\"}\n}\n", try markerJson(a, 256, &.{.{ .suffix = "mlp.experts.w2", .h = 64 }}, 2, "org/release@abc"));
    const doc = try std.json.parseFromSliceLeaky(std.json.Value, a, cfg, .{});
    const m = hint8_rf.parse(doc.object).ok;
    for ([_]struct { []const u8, hint8_rf.Kind, u32 }{
        .{ "model.llm.layers.0.attn.wq_du", .linear, 256 },
        .{ "model.llm.layers.0.mlp.experts.w2", .bank, 64 },
    }) |t| {
        const we = entryOf(out.hdr, try std.fmt.allocPrint(a, "{s}.weight", .{t[0]})).?;
        const se = entryOf(out.hdr, try std.fmt.allocPrint(a, "{s}.scales", .{t[0]})).?;
        const ws = try a.alloc(i64, we.shape.len);
        for (we.shape, ws) |d, *o| o.* = @intCast(d);
        const ss = try a.alloc(i64, se.shape.len);
        for (se.shape, ss) |d, *o| o.* = @intCast(d);
        const h = m.hFor(t[0]);
        try testing.expectEqual(t[2], h);
        try testing.expectEqual(hint8_rf.Checked{ .rf = t[1] }, hint8_rf.check(.{ .int8 = true, .shape = ws }, .{ .float32 = true, .shape = ss }, false, h));
    }
    // The source's quantization_config is kept as it was; a config that already has a marker is refused.
    try testing.expect(std.mem.indexOf(u8, cfg, "\"quantization_config\": {\"quant_algo\": \"NVFP4\"}") != null);
    try testing.expectError(error.Hint8PackConfig, withMarker(a, cfg, "{}"));
    // A tensor whose bytes do not fill its shape is refused.
    const bad = [_]Add{.{ .name = "x.weight", .dtype = "I8", .shape = &.{ 2, 256 }, .bytes = lin_q[0..10] }};
    var sink: std.ArrayList(u8) = .empty;
    try testing.expectError(error.Hint8PackBadTensor, writeShard(a, @as(?MemIn, null), 0, .{}, &none, &bad, MemOut{ .list = &sink, .a = a }));
}
