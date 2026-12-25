// SPDX-License-Identifier: Apache-2.0
//! MLX-free Zig reader and aligned shard writer for the unified HINT v2 packed streaming container
//! (`hint-packed-streaming-v2`, docs/formats/hint8.md & docs/formats/hint4.md).
//!
//! Covers the entire HINT family:
//!   - HINT8      (`I8-H<h>-B<b>F`: I8 codes + separate F32 block scales)
//!   - HINT8-RF   (`I8-H<h>-RF`: I8 codes + separate F32 row scales)
//!   - HINT4M     (`L4G32-H256-B256F`: U8 codes + U32 mscales + separate F32 block scales)
//!   - HINT4L     (`L4G16-H256-B256F`, `L4G8-H256-B256F`, `L4G16B-H256-B256F` w/ `.mbiases`)
//!   - HINT4XL    (`L4G16M8-H<b>-B<b>F`: U8 codes + U8 mscales + separate F32 block scales)
//!   - Mixed / rate-grouped / MTP packs
//!
//! Enforces the experts-only repack rule (#122):
//!   - Pure non-expert shards preserved untouched from v1 (no `hint_version` stamp, no routed expert tensors)
//!     are accepted cleanly while still validating safetensors zero-gap integrity and `total_size`.
//!   - Routed streaming shards (`model-[mtp-]layer-LL.safetensors`) strictly require `hint_version == "2"`,
//!     `hint_layout == "packed_streaming"`, 16 KiB `data_start` and tensor alignment, zero-filled `__pad__.`
//!     tensors excluded from `total_size`, valid `packed_record_schema`, and `record_align`-aligned expert spans.

const std = @import("std");

/// HINT v2 packed streaming container constants (`hint-packed-streaming-v2`).
pub const page_bytes: u64 = 16384;
pub const min_record_align: u64 = 4096;
pub const segment_align: u64 = 64;
pub const pad_prefix = "__pad__.";
pub const streaming_format_v2 = "hint-packed-streaming-v2";

pub const Error = error{
    PackBadHeader,
    PackRead,
    PackWrite,
    PackBadTensor,
    PackConfig,
};

pub const StreamingError = error{
    StreamingBadConfig,
    StreamingBadVersion,
    StreamingUnaligned,
    StreamingMissingSchema,
    StreamingBadSchema,
    StreamingCorruptedPad,
    StreamingMixedVersion,
    StreamingDataGap,
    StreamingBadTensor,
    StreamingTotalSizeMismatch,
    StreamingNotFound,
};

/// True when `name` is a zero-fill alignment pad tensor (`__pad__.<shard>.<i>`).
pub fn isPadKey(name: []const u8) bool {
    return std.mem.startsWith(u8, name, pad_prefix);
}

/// True when `name` matches `model-layer-<digits>.safetensors` or `model-mtp-layer-<digits>.safetensors`.
pub fn isRoutedShardName(name: []const u8) bool {
    const suffix = ".safetensors";
    if (!std.mem.endsWith(u8, name, suffix)) return false;
    const stem = name[0 .. name.len - suffix.len];
    const digits = if (std.mem.startsWith(u8, stem, "model-mtp-layer-"))
        stem["model-mtp-layer-".len..]
    else if (std.mem.startsWith(u8, stem, "model-layer-"))
        stem["model-layer-".len..]
    else
        return false;
    if (digits.len == 0) return false;
    for (digits) |c| {
        if (c < '0' or c > '9') return false;
    }
    return true;
}

/// True when `name` is an MTP routed layer shard (`model-mtp-layer-LL.safetensors`).
pub fn isMtpShardName(name: []const u8) bool {
    return isRoutedShardName(name) and std.mem.startsWith(u8, name, "model-mtp-layer-");
}

/// True when a tensor key belongs to a routed MoE expert bank.
pub fn isRoutedTensorName(name: []const u8) bool {
    return std.mem.indexOf(u8, name, ".mlp.switch_mlp.") != null or
        std.mem.indexOf(u8, name, ".mlp.experts.") != null or
        std.mem.indexOf(u8, name, ".block_sparse_moe.experts.") != null or
        std.mem.endsWith(u8, name, ".packed_experts");
}

/// Parsed `streaming` block from a HINT v2 `config.json` marker (`quantization_config`, `hint8_quant`, or `hint4l_quant`).
pub const StreamingConfig = struct {
    version: u32 = 2,
    page_bytes: u64 = page_bytes,
    record_align: u64 = page_bytes,
    segment_align: u64 = segment_align,
    scales_separate: bool = true,
};

pub const ParsedStreaming = union(enum) {
    /// No HINT v2 streaming marker (e.g. a v1 pack).
    none,
    ok: StreamingConfig,
    refused: []const u8,
};

/// One streamed component slice inside a single expert's packed record (`codes`, `mscales`, or `mbiases`).
pub const SegmentDesc = struct {
    projection: []const u8,
    component: []const u8,
    format: []const u8,
    hint_format: []const u8,
    dtype: []const u8,
    shape: []const u64,
    offset: u64,
    length: u64,
};

/// One separate resident `F32` `.scales` tensor paired with a packed expert bank.
pub const ScaleDesc = struct {
    projection: []const u8,
    format: []const u8,
    hint_format: []const u8,
    tensor: []const u8,
    dtype: []const u8,
    shape: []const u64,
};

/// Self-describing per-expert packed record layout from a routed shard's `__metadata__["packed_record_schema"]`.
pub const PackedRecordSchema = struct {
    layer: u32,
    group: ?u32 = null,
    tensor: []const u8,
    num_experts: u32,
    record_align: u64,
    segment_align: u64,
    logical_bytes: u64,
    record_bytes: u64,
    scales_separate: bool = true,
    segments: []const SegmentDesc,
    scales: []const ScaleDesc,
};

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

/// What one shard holds after writing.
pub const Written = struct {
    kept: []const []const u8 = &.{},
    added: []const []const u8 = &.{},
    pads: []const []const u8 = &.{},
    /// The real (non-`__pad__.`) data bytes.
    data_bytes: u64 = 0,
    /// Where the data section starts in the shard (`8 + header_len`).
    data_start: u64 = 0,
};

pub fn dtypeBytes(dt: []const u8) ?u64 {
    const table = [_]struct { []const u8, u64 }{
        .{ "I8", 1 },  .{ "U8", 1 },  .{ "BOOL", 1 }, .{ "F8_E4M3", 1 }, .{ "F8_E5M2", 1 },
        .{ "I16", 2 }, .{ "U16", 2 }, .{ "F16", 2 },  .{ "BF16", 2 },    .{ "I32", 4 },
        .{ "U32", 4 }, .{ "F32", 4 }, .{ "I64", 8 },  .{ "U64", 8 },     .{ "F64", 8 },
    };
    for (table) |t| if (std.mem.eql(u8, t[0], dt)) return t[1];
    return null;
}

pub fn elems(shape: []const u64) !u64 {
    var n: u64 = 1;
    for (shape) |d| {
        n = std.math.mul(u64, n, d) catch return error.PackBadHeader;
    }
    return n;
}

// ── config.json & packed_record_schema parsers ──

fn parseStreamingObj(obj: std.json.ObjectMap) union(enum) { ok: StreamingConfig, refused: []const u8 } {
    const fmt = obj.get("format") orelse return .{ .refused = "streaming: missing format" };
    if (fmt != .string or !std.mem.eql(u8, fmt.string, streaming_format_v2))
        return .{ .refused = "streaming: format must be 'hint-packed-streaming-v2'" };
    const pb = obj.get("page_bytes") orelse return .{ .refused = "streaming: missing page_bytes" };
    if (pb != .integer or pb.integer != @as(i64, @intCast(page_bytes)))
        return .{ .refused = "streaming: page_bytes must be 16384" };
    const ra = obj.get("record_align") orelse return .{ .refused = "streaming: missing record_align" };
    if (ra != .integer or ra.integer < @as(i64, @intCast(min_record_align)) or @rem(ra.integer, @as(i64, @intCast(min_record_align))) != 0)
        return .{ .refused = "streaming: record_align must be a multiple of 4096 (>= 4096)" };
    const sl = obj.get("shard_layout") orelse return .{ .refused = "streaming: missing shard_layout" };
    if (sl != .string or !std.mem.eql(u8, sl.string, "per_layer"))
        return .{ .refused = "streaming: shard_layout must be 'per_layer'" };
    const ss = obj.get("scales_separate") orelse return .{ .refused = "streaming: missing scales_separate" };
    if (ss != .bool or !ss.bool)
        return .{ .refused = "streaming: scales_separate must be true" };
    const pp = obj.get("pad_prefix") orelse return .{ .refused = "streaming: missing pad_prefix" };
    if (pp != .string or !std.mem.eql(u8, pp.string, pad_prefix))
        return .{ .refused = "streaming: pad_prefix must be '__pad__.'" };
    var seg_a: u64 = segment_align;
    if (obj.get("segment_align")) |sa| {
        if (sa != .integer or sa.integer <= 0) return .{ .refused = "streaming: segment_align must be a positive power of two" };
        const u: u64 = @intCast(sa.integer);
        if ((u & (u - 1)) != 0) return .{ .refused = "streaming: segment_align must be a power of two" };
        seg_a = u;
    }
    return .{ .ok = .{
        .version = 2,
        .page_bytes = @intCast(pb.integer),
        .record_align = @intCast(ra.integer),
        .segment_align = seg_a,
        .scales_separate = true,
    } };
}

/// Parses a HINT v2 packed streaming config from any HINT marker (`quantization_config`, `hint8_quant`, or
/// `hint4l_quant`), covering the entire HINT family (HINT8, HINT8-RF, HINT4M, HINT4L, HINT4XL, mixed).
pub fn parseStreaming(root: std.json.ObjectMap) ParsedStreaming {
    var marker_obj: ?std.json.ObjectMap = null;
    var found: usize = 0;
    if (root.get("quantization_config")) |qc| {
        if (qc == .object) {
            if (qc.object.get("quant_method")) |qm| {
                if (qm == .string and std.mem.eql(u8, qm.string, "hint")) {
                    marker_obj = qc.object;
                    found += 1;
                }
            }
        }
    }
    for ([_][]const u8{ "hint8_quant", "hint4l_quant" }) |key| {
        if (root.get(key)) |v| {
            if (v == .object) {
                marker_obj = v.object;
                found += 1;
            }
        }
    }
    if (found == 0) return .none;
    if (found > 1) return .{ .refused = "config.json: multiple HINT marker blocks" };
    const mk = marker_obj.?;
    const vv = mk.get("version") orelse {
        if (mk.get("streaming") != null) return .{ .refused = "config.json: streaming block requires version 2" };
        return .none;
    };
    if (vv != .integer) return .{ .refused = "config.json: HINT version must be an integer" };
    if (vv.integer == 1) {
        if (mk.get("streaming") != null) return .{ .refused = "config.json: streaming block requires version 2" };
        return .none;
    }
    if (vv.integer != 2) return .{ .refused = "config.json: unsupported HINT version (expected 1 or 2)" };
    const sv = mk.get("streaming") orelse return .{ .refused = "config.json: version 2 requires a streaming block" };
    if (sv != .object) return .{ .refused = "config.json: streaming must be an object" };
    return switch (parseStreamingObj(sv.object)) {
        .ok => |sc| .{ .ok = sc },
        .refused => |why| .{ .refused = why },
    };
}

fn jsonU64(obj: std.json.ObjectMap, key: []const u8) !u64 {
    const v = obj.get(key) orelse return error.InvalidPackedRecordSchema;
    if (v != .integer or v.integer < 0) return error.InvalidPackedRecordSchema;
    return @intCast(v.integer);
}

fn jsonStrField(obj: std.json.ObjectMap, key: []const u8) ![]const u8 {
    const v = obj.get(key) orelse return error.InvalidPackedRecordSchema;
    if (v != .string or v.string.len == 0) return error.InvalidPackedRecordSchema;
    return v.string;
}

fn parseOnePackedSchema(a: std.mem.Allocator, obj: std.json.ObjectMap) !PackedRecordSchema {
    if (obj.get("version")) |vv| {
        if (vv != .integer or vv.integer != 2) return error.InvalidPackedRecordSchema;
    }
    if (obj.get("format")) |fv| {
        if (fv != .string or !std.mem.eql(u8, fv.string, streaming_format_v2)) return error.InvalidPackedRecordSchema;
    }
    const layer = try jsonU64(obj, "layer");
    const group: ?u32 = if (obj.get("group")) |gv| blk: {
        if (gv == .null) break :blk null;
        if (gv != .integer or gv.integer < 0) return error.InvalidPackedRecordSchema;
        break :blk @intCast(gv.integer);
    } else null;
    const tensor = try jsonStrField(obj, "tensor");
    const num_experts = try jsonU64(obj, "num_experts");
    if (num_experts == 0) return error.InvalidPackedRecordSchema;
    const rec_align = try jsonU64(obj, "record_align");
    if (rec_align < min_record_align or rec_align % min_record_align != 0) return error.InvalidPackedRecordSchema;
    const seg_align = if (obj.get("segment_align") != null) try jsonU64(obj, "segment_align") else segment_align;
    if (seg_align == 0 or (seg_align & (seg_align - 1)) != 0) return error.InvalidPackedRecordSchema;
    const logical_bytes = try jsonU64(obj, "logical_bytes");
    const record_bytes = try jsonU64(obj, "record_bytes");
    if (record_bytes == 0 or record_bytes % rec_align != 0) return error.InvalidPackedRecordSchema;
    if (logical_bytes == 0 or logical_bytes > record_bytes) return error.InvalidPackedRecordSchema;

    const segs_val = obj.get("segments") orelse return error.InvalidPackedRecordSchema;
    if (segs_val != .array or segs_val.array.items.len == 0) return error.InvalidPackedRecordSchema;
    const segs = try a.alloc(SegmentDesc, segs_val.array.items.len);
    var prev_end: u64 = 0;
    for (segs_val.array.items, segs) |item, *dst| {
        if (item != .object) return error.InvalidPackedRecordSchema;
        const so = item.object;
        const proj = try jsonStrField(so, "projection");
        const comp = try jsonStrField(so, "component");
        if (!std.mem.eql(u8, comp, "codes") and !std.mem.eql(u8, comp, "mscales") and !std.mem.eql(u8, comp, "mbiases"))
            return error.InvalidPackedRecordSchema;
        const fmt = try jsonStrField(so, "format");
        const hfmt = try jsonStrField(so, "hint_format");
        const dt = try jsonStrField(so, "dtype");
        const db = dtypeBytes(dt) orelse return error.InvalidPackedRecordSchema;
        const sh_val = so.get("shape") orelse return error.InvalidPackedRecordSchema;
        if (sh_val != .array or sh_val.array.items.len == 0) return error.InvalidPackedRecordSchema;
        const shape = try a.alloc(u64, sh_val.array.items.len);
        var prod: u64 = 1;
        for (sh_val.array.items, shape) |dv, *o| {
            if (dv != .integer or dv.integer <= 0) return error.InvalidPackedRecordSchema;
            o.* = @intCast(dv.integer);
            prod = std.math.mul(u64, prod, o.*) catch return error.InvalidPackedRecordSchema;
        }
        const off = try jsonU64(so, "offset");
        const len = try jsonU64(so, "length");
        const want_len = std.math.mul(u64, prod, db) catch return error.InvalidPackedRecordSchema;
        if (len != want_len) return error.InvalidPackedRecordSchema;
        if (off % seg_align != 0 or off < prev_end) return error.InvalidPackedRecordSchema;
        prev_end = std.math.add(u64, off, len) catch return error.InvalidPackedRecordSchema;
        dst.* = .{
            .projection = proj,
            .component = comp,
            .format = fmt,
            .hint_format = hfmt,
            .dtype = dt,
            .shape = shape,
            .offset = off,
            .length = len,
        };
    }
    if (prev_end != logical_bytes) return error.InvalidPackedRecordSchema;

    const scales_val = obj.get("scales") orelse return error.InvalidPackedRecordSchema;
    if (scales_val != .array) return error.InvalidPackedRecordSchema;
    const scales = try a.alloc(ScaleDesc, scales_val.array.items.len);
    for (scales_val.array.items, scales) |item, *dst| {
        if (item != .object) return error.InvalidPackedRecordSchema;
        const sc = item.object;
        const proj = try jsonStrField(sc, "projection");
        const fmt = try jsonStrField(sc, "format");
        const hfmt = try jsonStrField(sc, "hint_format");
        const stensor = try jsonStrField(sc, "tensor");
        const dt = try jsonStrField(sc, "dtype");
        if (!std.mem.eql(u8, dt, "F32")) return error.InvalidPackedRecordSchema;
        const sh_val = sc.get("shape") orelse return error.InvalidPackedRecordSchema;
        if (sh_val != .array or sh_val.array.items.len == 0) return error.InvalidPackedRecordSchema;
        const shape = try a.alloc(u64, sh_val.array.items.len);
        for (sh_val.array.items, shape) |dv, *o| {
            if (dv != .integer or dv.integer <= 0) return error.InvalidPackedRecordSchema;
            o.* = @intCast(dv.integer);
        }
        if (shape[0] != num_experts) return error.InvalidPackedRecordSchema;
        dst.* = .{
            .projection = proj,
            .format = fmt,
            .hint_format = hfmt,
            .tensor = stensor,
            .dtype = dt,
            .shape = shape,
        };
    }

    return .{
        .layer = @intCast(layer),
        .group = group,
        .tensor = tensor,
        .num_experts = @intCast(num_experts),
        .record_align = rec_align,
        .segment_align = seg_align,
        .logical_bytes = logical_bytes,
        .record_bytes = record_bytes,
        .scales_separate = true,
        .segments = segs,
        .scales = scales,
    };
}

/// Parses a routed shard's `__metadata__["packed_record_schema"]` JSON (single-group or multi-group).
/// Every allocation lives in `a` (an arena).
pub fn parsePackedRecordSchemas(a: std.mem.Allocator, json_str: []const u8) ![]const PackedRecordSchema {
    const doc = std.json.parseFromSliceLeaky(std.json.Value, a, json_str, .{}) catch return error.InvalidPackedRecordSchema;
    if (doc != .object) return error.InvalidPackedRecordSchema;
    if (doc.object.get("groups")) |gv| {
        if (gv != .array or gv.array.items.len == 0) return error.InvalidPackedRecordSchema;
        const out = try a.alloc(PackedRecordSchema, gv.array.items.len);
        for (gv.array.items, out) |item, *dst| {
            if (item != .object) return error.InvalidPackedRecordSchema;
            dst.* = try parseOnePackedSchema(a, item.object);
        }
        return out;
    }
    const out = try a.alloc(PackedRecordSchema, 1);
    out[0] = try parseOnePackedSchema(a, doc.object);
    return out;
}

// ── safetensors header & JSON serialization helpers ──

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

/// Parses a safetensors header JSON object; every allocation lives in `a` (an arena).
pub fn parseHeader(a: std.mem.Allocator, json: []const u8) !Header {
    const doc = std.json.parseFromSliceLeaky(std.json.Value, a, json, .{}) catch return error.PackBadHeader;
    if (doc != .object) return error.PackBadHeader;
    var entries: std.ArrayList(Entry) = .empty;
    var meta: std.ArrayList([2][]const u8) = .empty;
    var it = doc.object.iterator();
    while (it.next()) |e| {
        const k = e.key_ptr.*;
        const v = e.value_ptr.*;
        if (v != .object) return error.PackBadHeader;
        if (std.mem.eql(u8, k, "__metadata__")) {
            var mi = v.object.iterator();
            while (mi.next()) |m| {
                if (m.value_ptr.* != .string) return error.PackBadHeader;
                try meta.append(a, .{ m.key_ptr.*, m.value_ptr.*.string });
            }
            continue;
        }
        const dt = v.object.get("dtype") orelse return error.PackBadHeader;
        const sh = v.object.get("shape") orelse return error.PackBadHeader;
        const offs = v.object.get("data_offsets") orelse return error.PackBadHeader;
        if (dt != .string or sh != .array or offs != .array or offs.array.items.len != 2) return error.PackBadHeader;
        const shape = try a.alloc(u64, sh.array.items.len);
        for (sh.array.items, shape) |d, *o| {
            if (d != .integer or d.integer < 0) return error.PackBadHeader;
            o.* = @intCast(d.integer);
        }
        const lo = offs.array.items[0];
        const hi = offs.array.items[1];
        if (lo != .integer or hi != .integer or lo.integer < 0 or hi.integer < lo.integer) return error.PackBadHeader;
        const ent: Entry = .{ .name = k, .dtype = dt.string, .shape = shape, .begin = @intCast(lo.integer), .end = @intCast(hi.integer) };
        const size = dtypeBytes(ent.dtype) orelse return error.PackBadHeader;
        const n_elems = try elems(ent.shape);
        const want_bytes = std.math.mul(u64, size, n_elems) catch return error.PackBadHeader;
        if (ent.end - ent.begin != want_bytes) return error.PackBadHeader;
        try entries.append(a, ent);
    }
    return .{ .entries = entries.items, .meta = meta.items };
}

/// Serializes one `PackedRecordSchema` to the compact JSON stored in a routed shard's
/// `__metadata__["packed_record_schema"]`.
pub fn packedRecordSchemaJson(a: std.mem.Allocator, schema: PackedRecordSchema) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    try out.appendSlice(a, "{\"version\":2,\"format\":");
    try jsonStr(&out, a, streaming_format_v2);
    try out.print(a, ",\"layer\":{d}", .{schema.layer});
    if (schema.group) |g| try out.print(a, ",\"group\":{d}", .{g});
    try out.appendSlice(a, ",\"tensor\":");
    try jsonStr(&out, a, schema.tensor);
    try out.print(a, ",\"num_experts\":{d},\"record_align\":{d},\"segment_align\":{d},\"logical_bytes\":{d},\"record_bytes\":{d},\"scales_separate\":true,\"segments\":[", .{
        schema.num_experts,
        schema.record_align,
        schema.segment_align,
        schema.logical_bytes,
        schema.record_bytes,
    });
    for (schema.segments, 0..) |seg, i| {
        if (i > 0) try out.append(a, ',');
        try out.appendSlice(a, "{\"projection\":");
        try jsonStr(&out, a, seg.projection);
        try out.appendSlice(a, ",\"component\":");
        try jsonStr(&out, a, seg.component);
        try out.appendSlice(a, ",\"format\":");
        try jsonStr(&out, a, seg.format);
        try out.appendSlice(a, ",\"hint_format\":");
        try jsonStr(&out, a, seg.hint_format);
        try out.appendSlice(a, ",\"dtype\":");
        try jsonStr(&out, a, seg.dtype);
        try out.appendSlice(a, ",\"shape\":[");
        for (seg.shape, 0..) |d, j| try out.print(a, "{s}{d}", .{ if (j == 0) "" else ",", d });
        try out.print(a, "],\"offset\":{d},\"length\":{d}}}", .{ seg.offset, seg.length });
    }
    try out.appendSlice(a, "],\"scales\":[");
    for (schema.scales, 0..) |sc, i| {
        if (i > 0) try out.append(a, ',');
        try out.appendSlice(a, "{\"projection\":");
        try jsonStr(&out, a, sc.projection);
        try out.appendSlice(a, ",\"format\":");
        try jsonStr(&out, a, sc.format);
        try out.appendSlice(a, ",\"hint_format\":");
        try jsonStr(&out, a, sc.hint_format);
        try out.appendSlice(a, ",\"tensor\":");
        try jsonStr(&out, a, sc.tensor);
        try out.appendSlice(a, ",\"dtype\":");
        try jsonStr(&out, a, sc.dtype);
        try out.appendSlice(a, ",\"shape\":[");
        for (sc.shape, 0..) |d, j| try out.print(a, "{s}{d}", .{ if (j == 0) "" else ",", d });
        try out.appendSlice(a, "]}");
    }
    try out.appendSlice(a, "]}");
    return out.items;
}

/// Serializes `model.safetensors.index.json` mapping every tensor to its shard with `metadata.total_size`.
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

// ── files on disk (libc, MLX-free) ──

extern "c" fn fseeko(stream: *std.c.FILE, offset: i64, whence: c_int) c_int;
extern "c" fn ftello(stream: *std.c.FILE) i64;

pub const FileIn = struct {
    f: *std.c.FILE,

    pub fn readAt(self: FileIn, buf: []u8, off: u64) !void {
        if (fseeko(self.f, @intCast(off), 0) != 0) return error.PackRead;
        if (buf.len > 0 and std.c.fread(buf.ptr, 1, buf.len, self.f) != buf.len) return error.PackRead;
    }

    pub fn size(self: FileIn) !u64 {
        if (fseeko(self.f, 0, 2) != 0) return error.PackRead;
        const pos = ftello(self.f);
        if (pos < 0) return error.PackRead;
        return @intCast(pos);
    }
};

pub const FileOut = struct {
    f: *std.c.FILE,

    pub fn writeAll(self: FileOut, bytes: []const u8) !void {
        if (bytes.len == 0) return;
        if (std.c.fwrite(bytes.ptr, 1, bytes.len, self.f) != bytes.len) return error.PackWrite;
    }
};

/// `dir/name` as a C string in `a`.
pub fn pathZ(a: std.mem.Allocator, dir: []const u8, name: []const u8) ![:0]u8 {
    return std.fmt.allocPrintSentinel(a, "{s}/{s}", .{ dir, name }, 0);
}

/// Opens `dir/name` for reading.
pub fn openIn(a: std.mem.Allocator, dir: []const u8, name: []const u8) !FileIn {
    const p = try pathZ(a, dir, name);
    return .{ .f = std.c.fopen(p.ptr, "rb") orelse return error.PackRead };
}

/// Creates `dir/name` for writing; an existing file is never replaced (`x`).
pub fn createOut(a: std.mem.Allocator, dir: []const u8, name: []const u8) !FileOut {
    const p = try pathZ(a, dir, name);
    return .{ .f = std.c.fopen(p.ptr, "wbx") orelse return error.PackWrite };
}

/// Reads a safetensors shard header and where its data section starts (`8 + header_len`).
pub fn readHeader(a: std.mem.Allocator, in: FileIn) !struct { hdr: Header, data_start: u64, hdr_raw: []const u8 } {
    var len8: [8]u8 = undefined;
    try in.readAt(&len8, 0);
    const n = std.mem.readInt(u64, &len8, .little);
    if (n > 512 << 20) return error.PackBadHeader;
    const json = try a.alloc(u8, @intCast(n));
    try in.readAt(json, 8);
    return .{ .hdr = try parseHeader(a, std.mem.trimEnd(u8, json, " ")), .data_start = 8 + n, .hdr_raw = json };
}

// ── aligned shard writer helpers ──

/// Writes one shard to `out` (`writeAll`) with header space-padded to `page_bytes_align`
/// (`data_start % page_bytes_align == 0`). When `align_tensors` is true, inserts zero-filled
/// `__pad__.<shard_stem>.<i>` (`U8`, 1-D, `< page_bytes_align`) before any added tensor that does not start
/// on a `page_bytes_align` boundary. `data_bytes` counts real tensors only (never `__pad__.`).
pub fn writeShardAligned(
    a: std.mem.Allocator,
    in: anytype,
    data_start: u64,
    src: Header,
    drop: *const std.StringHashMapUnmanaged(void),
    adds: []const Add,
    out: anytype,
    page_bytes_align: u64,
    align_tensors: bool,
    shard_stem: []const u8,
) !Written {
    if (page_bytes_align == 0 or page_bytes_align % 8 != 0) return error.PackBadHeader;
    var kept: std.ArrayList([]const u8) = .empty;
    var added: std.ArrayList([]const u8) = .empty;
    var pads: std.ArrayList([]const u8) = .empty;
    var pad_lens: std.ArrayList(u64) = .empty;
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
    var logical_bytes: u64 = 0;
    for (src.entries) |e| {
        if (drop.contains(e.name)) continue;
        if (!first) try hdr.append(a, ',');
        first = false;
        const sz = e.end - e.begin;
        try entryJson(&hdr, a, e.name, e.dtype, e.shape, at, at + sz);
        at += sz;
        if (!isPadKey(e.name)) logical_bytes += sz;
        try kept.append(a, e.name);
    }
    for (adds) |t| {
        if (isPadKey(t.name)) return error.PackBadTensor;
        const size = dtypeBytes(t.dtype) orelse return error.PackBadTensor;
        const n_elems = elems(t.shape) catch return error.PackBadTensor;
        const want_bytes = std.math.mul(u64, size, n_elems) catch return error.PackBadTensor;
        if (t.bytes.len != want_bytes) return error.PackBadTensor;
        for (kept.items) |k| if (std.mem.eql(u8, k, t.name)) return error.PackBadTensor;
        if (align_tensors and (at % page_bytes_align) != 0) {
            const pad_len = page_bytes_align - (at % page_bytes_align);
            const pad_name = try std.fmt.allocPrint(a, "{s}{s}.{d}", .{ pad_prefix, shard_stem, pads.items.len });
            if (!first) try hdr.append(a, ',');
            first = false;
            const pad_shape = [_]u64{pad_len};
            try entryJson(&hdr, a, pad_name, "U8", &pad_shape, at, at + pad_len);
            at += pad_len;
            try pads.append(a, pad_name);
            try pad_lens.append(a, pad_len);
        } else {
            try pad_lens.append(a, 0);
        }
        if (!first) try hdr.append(a, ',');
        first = false;
        try entryJson(&hdr, a, t.name, t.dtype, t.shape, at, at + t.bytes.len);
        at += t.bytes.len;
        logical_bytes += t.bytes.len;
        try added.append(a, t.name);
    }
    try hdr.append(a, '}');
    while ((8 + hdr.items.len) % page_bytes_align != 0) try hdr.append(a, ' ');
    var len8: [8]u8 = undefined;
    std.mem.writeInt(u64, &len8, hdr.items.len, .little);
    try out.writeAll(&len8);
    try out.writeAll(hdr.items);
    if (kept.items.len > 0) {
        const buf = try std.heap.page_allocator.alloc(u8, 64 << 20);
        defer std.heap.page_allocator.free(buf);
        for (src.entries) |e| {
            if (drop.contains(e.name)) continue;
            var left = e.end - e.begin;
            var off = data_start + e.begin;
            while (left > 0) {
                const n: usize = @intCast(@min(left, buf.len));
                try in.?.readAt(buf[0..n], off);
                try out.writeAll(buf[0..n]);
                off += n;
                left -= n;
            }
        }
    }
    const zeros: [16384]u8 = @splat(0);
    for (adds, pad_lens.items) |t, plen| {
        var rem = plen;
        while (rem > 0) {
            const chunk: usize = @intCast(@min(rem, zeros.len));
            try out.writeAll(zeros[0..chunk]);
            rem -= chunk;
        }
        try out.writeAll(t.bytes);
    }
    return .{
        .kept = kept.items,
        .added = added.items,
        .pads = pads.items,
        .data_bytes = logical_bytes,
        .data_start = 8 + hdr.items.len,
    };
}

/// Writes one 16 KiB-aligned HINT v2 routed layer shard (`model-[mtp-]layer-LL.safetensors`):
/// `packed_experts` first, then separate `.scales` tensors, with `__metadata__` stamped
/// (`hint_version=2`, `hint_layout=packed_streaming`, `page_bytes=16384`, `record_align`, `packed_record_schema`)
/// and zero-filled `__pad__.<stem>.<i>` tensors ensuring every tensor starts on a 16 KiB page.
pub fn writeStreamingLayerShard(
    a: std.mem.Allocator,
    out_dir: []const u8,
    shard_name: []const u8,
    schema: PackedRecordSchema,
    packed_bytes: []const u8,
    scale_tensors: []const Add,
) !Written {
    if (packed_bytes.len != @as(usize, schema.num_experts) * @as(usize, @intCast(schema.record_bytes)))
        return error.PackBadTensor;
    const schema_json = try packedRecordSchemaJson(a, schema);
    const ra_str = try std.fmt.allocPrint(a, "{d}", .{schema.record_align});
    const meta = [_][2][]const u8{
        .{ "hint_version", "2" },
        .{ "hint_layout", "packed_streaming" },
        .{ "page_bytes", "16384" },
        .{ "record_align", ra_str },
        .{ "packed_record_schema", schema_json },
    };
    const adds = try a.alloc(Add, 1 + scale_tensors.len);
    const pe_shape = try a.dupe(u64, &.{ schema.num_experts, schema.record_bytes });
    adds[0] = .{ .name = schema.tensor, .dtype = "U8", .shape = pe_shape, .bytes = packed_bytes };
    for (scale_tensors, 0..) |st, i| adds[1 + i] = st;

    const stem = if (std.mem.endsWith(u8, shard_name, ".safetensors"))
        shard_name[0 .. shard_name.len - ".safetensors".len]
    else
        shard_name;
    const f = try createOut(a, out_dir, shard_name);
    var closed = false;
    defer if (!closed) {
        _ = std.c.fclose(f.f);
    };
    const none: std.StringHashMapUnmanaged(void) = .empty;
    const wr = try writeShardAligned(a, @as(?FileIn, null), 0, .{ .meta = &meta }, &none, adds, f, page_bytes, true, stem);
    closed = true;
    if (std.c.fclose(f.f) != 0) return error.PackWrite;
    return wr;
}

/// Writes one 16 KiB-aligned HINT v2 resident shard (`model-globals.safetensors` or `model-trunk[-LL].safetensors`).
pub fn writeStreamingResidentShard(
    a: std.mem.Allocator,
    out_dir: []const u8,
    shard_name: []const u8,
    tensors: []const Add,
) !Written {
    const meta = [_][2][]const u8{
        .{ "hint_version", "2" },
        .{ "hint_layout", "resident" },
        .{ "page_bytes", "16384" },
    };
    const f = try createOut(a, out_dir, shard_name);
    var closed = false;
    defer if (!closed) {
        _ = std.c.fclose(f.f);
    };
    const none: std.StringHashMapUnmanaged(void) = .empty;
    const wr = try writeShardAligned(a, @as(?FileIn, null), 0, .{ .meta = &meta }, &none, tensors, f, page_bytes, false, "");
    closed = true;
    if (std.c.fclose(f.f) != 0) return error.PackWrite;
    return wr;
}

// ── HINT v2 packed streaming pack reader (`StreamingPack`) ──

/// Direct zero-copy I/O span for one `(layer[, group], expert)` record in a HINT v2 packed streaming shard.
/// `file_offset` and `record_bytes` are guaranteed multiples of `record_align` (default 16 KiB, min 4 KiB).
pub const ExpertSpan = struct {
    shard_path: []const u8,
    shard_name: []const u8,
    tensor_name: []const u8,
    layer: u32,
    group: ?u32,
    is_mtp: bool,
    expert: u32,
    file_offset: u64,
    record_bytes: u64,
    logical_bytes: u64,
    segments: []const SegmentDesc,
    scales: []const ScaleDesc,
};

pub const LayerRecord = struct {
    shard_path: []const u8,
    shard_name: []const u8,
    data_start: u64,
    tensor_begin: u64,
    is_mtp: bool,
    schema: PackedRecordSchema,
};

fn metaGet(meta: []const [2][]const u8, key: []const u8) ?[]const u8 {
    for (meta) |m| if (std.mem.eql(u8, m[0], key)) return m[1];
    return null;
}

fn findEntry(entries: []const Entry, name: []const u8) ?Entry {
    for (entries) |e| if (std.mem.eql(u8, e.name, name)) return e;
    return null;
}

fn readWholeFile(a: std.mem.Allocator, dir: []const u8, name: []const u8) ![]u8 {
    const fin = try openIn(a, dir, name);
    defer _ = std.c.fclose(fin.f);
    const sz = try fin.size();
    if (sz > 256 << 20) return error.PackRead;
    const buf = try a.alloc(u8, @intCast(sz));
    if (sz > 0) try fin.readAt(buf, 0);
    return buf;
}

fn entryLessThan(_: void, a: Entry, b: Entry) bool {
    return a.begin < b.begin;
}

/// Validated HINT v2 packed streaming pack directory (supports the entire HINT family: HINT8, HINT8-RF,
/// HINT4M, HINT4L, HINT4-G8, HINT4-G16B, HINT4XL, mixed/rate-grouped/MTP packs, and preserved pure
/// non-expert v1 shards under the experts-only repack rule #122).
pub const StreamingPack = struct {
    arena: std.heap.ArenaAllocator,
    config: StreamingConfig,
    layers: []const LayerRecord,
    preserved_shards: usize,
    total_size: u64,

    pub fn open(gpa: std.mem.Allocator, pack_dir: []const u8) !StreamingPack {
        var arena = std.heap.ArenaAllocator.init(gpa);
        errdefer arena.deinit();
        const a = arena.allocator();

        // 1. Parse and validate `config.json` v2 streaming marker.
        const cfg_bytes = readWholeFile(a, pack_dir, "config.json") catch return error.StreamingBadConfig;
        const cfg_doc = std.json.parseFromSliceLeaky(std.json.Value, a, cfg_bytes, .{}) catch return error.StreamingBadConfig;
        if (cfg_doc != .object) return error.StreamingBadConfig;
        const st_cfg: StreamingConfig = switch (parseStreaming(cfg_doc.object)) {
            .ok => |c| c,
            .none => return error.StreamingBadVersion,
            .refused => return error.StreamingBadConfig,
        };

        // 2. Parse `model.safetensors.index.json`.
        const idx_bytes = readWholeFile(a, pack_dir, "model.safetensors.index.json") catch return error.StreamingBadConfig;
        const idx_doc = std.json.parseFromSliceLeaky(std.json.Value, a, idx_bytes, .{}) catch return error.StreamingBadConfig;
        if (idx_doc != .object) return error.StreamingBadConfig;
        const idx_meta = idx_doc.object.get("metadata") orelse return error.StreamingBadConfig;
        if (idx_meta != .object) return error.StreamingBadConfig;
        const ts_val = idx_meta.object.get("total_size") orelse return error.StreamingBadConfig;
        if (ts_val != .integer or ts_val.integer < 0) return error.StreamingBadConfig;
        const want_total_size: u64 = @intCast(ts_val.integer);
        const wm_val = idx_doc.object.get("weight_map") orelse return error.StreamingBadConfig;
        if (wm_val != .object) return error.StreamingBadConfig;

        var shard_set: std.StringArrayHashMapUnmanaged(void) = .empty;
        var wm_it = wm_val.object.iterator();
        while (wm_it.next()) |e| {
            if (e.value_ptr.* != .string) return error.StreamingBadConfig;
            try shard_set.put(a, e.value_ptr.*.string, {});
        }

        // 3. Validate every shard header, zero gaps, __pad__. zero bytes, alignment, and packed_record_schema.
        var layer_recs: std.ArrayList(LayerRecord) = .empty;
        var logical_total: u64 = 0;
        var preserved_count: usize = 0;
        var pad_buf: [16384]u8 = undefined;
        const want_pb_str = try std.fmt.allocPrint(a, "{d}", .{st_cfg.page_bytes});
        const want_ra_str = try std.fmt.allocPrint(a, "{d}", .{st_cfg.record_align});

        for (shard_set.keys()) |shard_name| {
            const fin = try openIn(a, pack_dir, shard_name);
            defer _ = std.c.fclose(fin.f);
            const fsize = try fin.size();
            const hd = try readHeader(a, fin);

            // Sort entries by data offset to verify zero gaps, exact file size, and __pad__. zero bytes.
            const sorted = try a.dupe(Entry, hd.hdr.entries);
            std.mem.sort(Entry, sorted, {}, entryLessThan);
            var cursor: u64 = 0;
            var has_routed_key = false;
            var non_pad_count: usize = 0;
            for (sorted) |ent| {
                if (ent.begin != cursor) return error.StreamingDataGap;
                const sz = ent.end - ent.begin;
                cursor = ent.end;
                if (isPadKey(ent.name)) {
                    if (!std.mem.eql(u8, ent.dtype, "U8") or ent.shape.len != 1 or sz == 0 or sz >= st_cfg.page_bytes)
                        return error.StreamingCorruptedPad;
                    try fin.readAt(pad_buf[0..@intCast(sz)], hd.data_start + ent.begin);
                    for (pad_buf[0..@intCast(sz)]) |b| if (b != 0) return error.StreamingCorruptedPad;
                } else {
                    logical_total += sz;
                    non_pad_count += 1;
                    if (isRoutedTensorName(ent.name)) has_routed_key = true;
                }
            }
            if (hd.data_start + cursor != fsize) return error.StreamingDataGap;

            const hv = metaGet(hd.hdr.meta, "hint_version");
            const hl = metaGet(hd.hdr.meta, "hint_layout");
            const routed_name = isRoutedShardName(shard_name);

            if (hv) |v| {
                if (!std.mem.eql(u8, v, "2")) return error.StreamingMixedVersion;
            }
            if (hl != null and hv == null) return error.StreamingMixedVersion;

            // Preserved pure non-expert shard (experts-only repack rule #122):
            // no `hint_version` / `hint_layout` stamp, non-routed filename, and zero routed expert tensors.
            if (hv == null and hl == null) {
                if (routed_name or has_routed_key) return error.StreamingMixedVersion;
                preserved_count += 1;
                continue;
            }

            // Explicit v2 shard (`hint_version == "2"`): 16 KiB header alignment and stamps are mandatory.
            if (hd.data_start % st_cfg.page_bytes != 0) return error.StreamingUnaligned;
            const pb_str = metaGet(hd.hdr.meta, "page_bytes") orelse return error.StreamingUnaligned;
            if (!std.mem.eql(u8, pb_str, want_pb_str)) return error.StreamingUnaligned;
            const layout_kind = hl orelse return error.StreamingMixedVersion;
            const is_routed = std.mem.eql(u8, layout_kind, "packed_streaming");
            if (!is_routed and !std.mem.eql(u8, layout_kind, "resident")) return error.StreamingMixedVersion;

            if (!is_routed) {
                // Emitted v2 resident shard: must not use a routed shard name or contain routed expert tensors.
                if (routed_name) return error.StreamingMixedVersion;
                if (has_routed_key) return error.StreamingBadTensor;
                continue;
            }

            // Routed streaming shard (`packed_streaming`).
            if (!routed_name) return error.StreamingMixedVersion;
            const ra_str = metaGet(hd.hdr.meta, "record_align") orelse return error.StreamingBadSchema;
            if (!std.mem.eql(u8, ra_str, want_ra_str)) return error.StreamingBadSchema;
            const raw_schema = metaGet(hd.hdr.meta, "packed_record_schema") orelse return error.StreamingMissingSchema;
            const schemas = parsePackedRecordSchemas(a, raw_schema) catch return error.StreamingBadSchema;
            const shard_path = try std.fmt.allocPrint(a, "{s}/{s}", .{ pack_dir, shard_name });
            const mtp = isMtpShardName(shard_name);

            var expected_non_pad: usize = 0;
            var max_packed_end: u64 = 0;
            for (schemas) |sc| {
                if (sc.record_align != st_cfg.record_align) return error.StreamingBadSchema;
                const pe = findEntry(hd.hdr.entries, sc.tensor) orelse return error.StreamingBadTensor;
                if (!std.mem.eql(u8, pe.dtype, "U8") or pe.shape.len != 2 or pe.shape[0] != sc.num_experts or pe.shape[1] != sc.record_bytes)
                    return error.StreamingBadTensor;
                const file_off = hd.data_start + pe.begin;
                if (file_off % st_cfg.page_bytes != 0) return error.StreamingUnaligned;
                if (sc.record_bytes % st_cfg.record_align != 0) return error.StreamingUnaligned;
                if (pe.end > max_packed_end) max_packed_end = pe.end;
                expected_non_pad += 1;
                try layer_recs.append(a, .{
                    .shard_path = shard_path,
                    .shard_name = shard_name,
                    .data_start = hd.data_start,
                    .tensor_begin = pe.begin,
                    .is_mtp = mtp,
                    .schema = sc,
                });
            }
            for (schemas) |sc| {
                for (sc.scales) |sd| {
                    const se = findEntry(hd.hdr.entries, sd.tensor) orelse return error.StreamingBadTensor;
                    if (se.begin < max_packed_end) return error.StreamingBadTensor;
                    if ((hd.data_start + se.begin) % st_cfg.page_bytes != 0) return error.StreamingUnaligned;
                    if (!std.mem.eql(u8, se.dtype, "F32") or se.shape.len != sd.shape.len) return error.StreamingBadTensor;
                    for (se.shape, sd.shape) |d0, d1| if (d0 != d1) return error.StreamingBadTensor;
                    expected_non_pad += 1;
                }
            }
            if (expected_non_pad != non_pad_count) return error.StreamingBadTensor;
        }

        if (logical_total != want_total_size) return error.StreamingTotalSizeMismatch;

        return .{
            .arena = arena,
            .config = st_cfg,
            .layers = layer_recs.items,
            .preserved_shards = preserved_count,
            .total_size = logical_total,
        };
    }

    pub fn deinit(self: *StreamingPack) void {
        self.arena.deinit();
    }

    /// Returns the exact direct-I/O file span for main-trunk `(layer, expert)` (single-group layer, or group 0).
    pub fn expertSpan(self: *const StreamingPack, layer: u32, expert: u32) !ExpertSpan {
        return self.expertSpanEx(layer, null, expert, false);
    }

    /// Returns the exact direct-I/O file span for main-trunk `(layer, group, expert)`.
    pub fn expertSpanGroup(self: *const StreamingPack, layer: u32, group: ?u32, expert: u32) !ExpertSpan {
        return self.expertSpanEx(layer, group, expert, false);
    }

    /// Returns the exact direct-I/O file span for MTP `(layer, group, expert)`.
    pub fn expertSpanMtp(self: *const StreamingPack, layer: u32, group: ?u32, expert: u32) !ExpertSpan {
        return self.expertSpanEx(layer, group, expert, true);
    }

    fn expertSpanEx(self: *const StreamingPack, layer: u32, group: ?u32, expert: u32, is_mtp: bool) !ExpertSpan {
        for (self.layers) |rec| {
            if (rec.is_mtp != is_mtp) continue;
            if (rec.schema.layer != layer) continue;
            if (group != null and rec.schema.group != group) continue;
            if (group == null and rec.schema.group != null and rec.schema.group.? != 0) continue;
            if (expert >= rec.schema.num_experts) return error.StreamingNotFound;
            const file_offset = rec.data_start + rec.tensor_begin + @as(u64, expert) * rec.schema.record_bytes;
            return .{
                .shard_path = rec.shard_path,
                .shard_name = rec.shard_name,
                .tensor_name = rec.schema.tensor,
                .layer = layer,
                .group = rec.schema.group,
                .is_mtp = is_mtp,
                .expert = expert,
                .file_offset = file_offset,
                .record_bytes = rec.schema.record_bytes,
                .logical_bytes = rec.schema.logical_bytes,
                .segments = rec.schema.segments,
                .scales = rec.schema.scales,
            };
        }
        return error.StreamingNotFound;
    }
};
