//! A `hint8-rf` pack's writer (docs/int8-formats.md, "The `hint8-rf` pack"), MLX-free: the caller converts each tensor (its
//! codes and row scales, the source's rows) and names the source tensors each replaces; the writer does the rest.
//!
//!     var w = try Writer.init(gpa, src_dir, out_dir);       // reads the source's tensor list; checks out_dir
//!     defer w.deinit();
//!     try w.replaceLinear("model.layers.0.attn.q");          // drops .weight, .scales, .biases; refuses another sibling
//!     try w.addShard("hint8-rf-000.safetensors", &tensors, &marker); // the converted tensors, `<base>.weight` I8, `.scales` F32
//!     const done = try w.finish(256, &suffixes, source);     // copies every other tensor, writes the index, config.json
//!
//! - Never replaces or removes a file: every output is created new (`wbx`); an output folder inside the source, or one
//!   that already holds a pack, is refused.
//! - Every source tensor not replaced is copied byte for byte with its shard's `__metadata__`; config.json is
//!   the source's with the `hint8_quant` marker added after its last member (its `quantization_config` untouched).
//! - The pack is whole only once its config.json is written (last).
//! - A refusal returns `error.Hint8PackRefused` and prints why (`turbonax: pack writer: ...`).
const std = @import("std");
const files = @import("files.zig");
const rf = @import("rf.zig");

/// One converted tensor: `<base>.weight` I8 codes and `<base>.scales` F32 row scales, row-major, the source's rows.
pub const RfTensor = struct {
    base: []const u8,
    codes: []const u8,
    /// [N, K] or [E, N, K].
    codes_shape: []const u64,
    scales: []const u8,
    /// [N] or [E, N].
    scales_shape: []const u64,
};

pub const Written = struct {
    /// HINT8-RF tensors written: the marker's `quantized_tensors`.
    quantized: u32 = 0,
    /// Source tensors copied byte for byte, and those the HINT8-RF tensors replace.
    kept: u32 = 0,
    dropped: u32 = 0,
    shards: u32 = 0,
    bytes: u64 = 0,
};

fn refuse(comptime why: []const u8, args: anytype) error{Hint8PackRefused} {
    std.debug.print("turbonax: pack writer: " ++ why ++ "\n", args);
    return error.Hint8PackRefused;
}

pub const Writer = struct {
    arena: std.heap.ArenaAllocator,
    src_dir: []const u8,
    out_dir: []const u8,
    /// Every source tensor and its shard (the index, else `model.safetensors`'s header).
    names: std.StringArrayHashMapUnmanaged([]const u8) = .empty,
    /// The source tensors the HINT8-RF tensors replace.
    drop: std.StringHashMapUnmanaged(void) = .empty,
    /// The HINT8-RF tensor names `addShard` has written.
    added: std.StringHashMapUnmanaged(void) = .empty,
    out_names: std.ArrayList([]const u8) = .empty,
    out_shards: std.ArrayList([]const u8) = .empty,
    done: Written = .{},

    /// Reads the source's tensor list and checks `out_dir` (created if absent; never the source or inside it, nor one
    /// that already holds a pack). Refuses a source that is already a `hint8-rf` pack.
    pub fn init(gpa: std.mem.Allocator, src_dir: []const u8, out_dir: []const u8) !Writer {
        var w: Writer = .{ .arena = std.heap.ArenaAllocator.init(gpa), .src_dir = src_dir, .out_dir = out_dir };
        errdefer w.arena.deinit();
        const a = w.arena.allocator();
        try outDir(a, src_dir, out_dir);
        const cfg = try readWhole(a, src_dir, "config.json");
        const doc = std.json.parseFromSliceLeaky(std.json.Value, a, cfg, .{}) catch return refuse("the source's config.json is not JSON", .{});
        if (doc != .object) return refuse("the source's config.json is not an object", .{});
        if (rf.parse(doc.object) != .none) return refuse("{s} is already a hint8-rf pack", .{src_dir});
        w.names = try sourceNames(a, src_dir);
        return w;
    }

    pub fn deinit(w: *Writer) void {
        w.arena.deinit();
    }

    pub fn allocator(w: *Writer) std.mem.Allocator {
        return w.arena.allocator();
    }

    /// Whether the source has tensor `name`.
    pub fn has(w: *const Writer, name: []const u8) bool {
        return w.names.contains(name);
    }

    /// Marks the source tensors a HINT8-RF linear at `base` replaces: `.weight` (which must exist), `.scales`,
    /// `.biases`; another `<base>.` sibling is refused by name (the writer would not know to keep or replace it).
    pub fn replaceLinear(w: *Writer, base: []const u8) !void {
        const a = w.allocator();
        var known: u32 = 0;
        for ([_][]const u8{ ".weight", ".scales", ".biases" }, 0..) |sfx, i| {
            const n = try std.fmt.allocPrint(a, "{s}{s}", .{ base, sfx });
            if (w.names.contains(n)) {
                try w.drop.put(a, n, {});
                known += 1;
            } else if (i == 0) return refuse("{s}: the source has no {s}", .{ base, n });
        }
        try w.noOtherSibling(base, known);
    }

    /// Marks the source tensors exactly named `full` (each must exist).
    pub fn replaceExact(w: *Writer, full: []const []const u8) !void {
        for (full) |n| {
            if (!w.names.contains(n)) return refuse("the source has no {s}", .{n});
            try w.drop.put(w.allocator(), n, {});
        }
    }

    /// Refuses unless the source has exactly `known` tensors named `<base>.*` (0: the pack's own names for `base` are
    /// free in the source).
    pub fn noOtherSibling(w: *const Writer, base: []const u8, known: u32) !void {
        var seen: u32 = 0;
        for (w.names.keys()) |k| {
            if (k.len > base.len and std.mem.startsWith(u8, k, base) and k[base.len] == '.') seen += 1;
        }
        if (seen != known) return refuse("{s}: the source has a sibling the writer does not know", .{base});
    }

    /// Writes `tensors` as the new shard `out_dir/name` (I8 `.weight`, F32 `.scales`), each checked as HINT8-RF by
    /// the pack's recognition rule at its marker h. Refuses a name that the source keeps (name what the tensor replaces
    /// first: `replaceLinear` or `replaceExact`) or that an earlier shard wrote, so the index names each tensor once.
    pub fn addShard(w: *Writer, name: []const u8, tensors: []const RfTensor, marker: *const rf.Marker) !void {
        const a = w.allocator();
        const adds = try a.alloc(files.Add, 2 * tensors.len);
        for (tensors, 0..) |t, i| {
            const ws = try a.alloc(i64, t.codes_shape.len);
            for (t.codes_shape, ws) |d, *o| o.* = @intCast(d);
            const ss = try a.alloc(i64, t.scales_shape.len);
            for (t.scales_shape, ss) |d, *o| o.* = @intCast(d);
            switch (rf.check(.{ .int8 = true, .shape = ws }, .{ .float32 = true, .shape = ss }, false, marker.hFor(t.base))) {
                .rf => {},
                .source => unreachable,
                .refused => |why| return refuse("{s}: {s}", .{ t.base, why }),
            }
            adds[2 * i] = .{ .name = try std.fmt.allocPrint(a, "{s}.weight", .{t.base}), .dtype = "I8", .shape = t.codes_shape, .bytes = t.codes };
            adds[2 * i + 1] = .{ .name = try std.fmt.allocPrint(a, "{s}.scales", .{t.base}), .dtype = "F32", .shape = t.scales_shape, .bytes = t.scales };
            for (adds[2 * i .. 2 * i + 2]) |ad| {
                if (w.names.contains(ad.name) and !w.drop.contains(ad.name)) return refuse("{s}: the source keeps it; name what it replaces first", .{ad.name});
                if (w.added.contains(ad.name)) return refuse("{s}: written twice", .{ad.name});
                for (adds[0 .. 2 * i]) |prev| if (std.mem.eql(u8, prev.name, ad.name)) return refuse("{s}: written twice", .{ad.name});
            }
        }
        const f = try files.createOut(a, w.out_dir, name);
        var closed = false;
        defer if (!closed) {
            _ = std.c.fclose(f.f);
        };
        const none: std.StringHashMapUnmanaged(void) = .empty;
        const wr = try files.writeShard(a, @as(?files.FileIn, null), 0, .{}, &none, adds, f);
        closed = true;
        if (std.c.fclose(f.f) != 0) return error.Hint8PackWrite;
        for (adds) |ad| try w.added.put(a, ad.name, {});
        const shard = try a.dupe(u8, name);
        for (wr.added) |n| {
            try w.out_names.append(a, n);
            try w.out_shards.append(a, shard);
        }
        w.done.quantized += @intCast(tensors.len);
        w.done.shards += 1;
        w.done.bytes += wr.data_bytes;
    }

    /// Copies every source shard without the tensors replaced, writes the index and then config.json with the marker
    /// (default h `h`, `suffixes`, `source` = `<repo>@<revision>`). Refuses when the index and the shards disagree.
    pub fn finish(w: *Writer, h: u32, suffixes: []const files.Suffix, source: []const u8) !Written {
        const a = w.allocator();
        var shards: std.StringArrayHashMapUnmanaged(void) = .empty;
        for (w.names.values()) |s| try shards.put(a, s, {});
        for (shards.keys()) |shard| {
            const fin = try files.openIn(a, w.src_dir, shard);
            defer _ = std.c.fclose(fin.f);
            const hd = try files.readHeader(a, fin);
            const fout = try files.createOut(a, w.out_dir, shard);
            var closed = false;
            defer if (!closed) {
                _ = std.c.fclose(fout.f);
            };
            const wr = try files.writeShard(a, @as(?files.FileIn, fin), hd.data_start, hd.hdr, &w.drop, &.{}, fout);
            closed = true;
            if (std.c.fclose(fout.f) != 0) return error.Hint8PackWrite;
            for (wr.kept) |n| {
                try w.out_names.append(a, n);
                try w.out_shards.append(a, shard);
            }
            w.done.kept += @intCast(wr.kept.len);
            w.done.dropped += @intCast(hd.hdr.entries.len - wr.kept.len);
            w.done.shards += 1;
            w.done.bytes += wr.data_bytes;
        }
        if (w.done.dropped != w.drop.count()) return refuse("the source's index and its shards' headers disagree ({d} tensors replaced of {d})", .{ w.done.dropped, w.drop.count() });
        if (w.done.kept + w.done.dropped != w.names.count()) return refuse("the source's shards hold {d} tensors; its index names {d}", .{ w.done.kept + w.done.dropped, w.names.count() });
        try writeWhole(a, w.out_dir, "model.safetensors.index.json", try files.indexJson(a, w.out_names.items, w.out_shards.items, w.done.bytes));
        const cfg = try readWhole(a, w.src_dir, "config.json");
        const marker = try files.markerJson(a, h, suffixes, w.done.quantized, source);
        const out_cfg = files.withMarker(a, cfg, marker) catch return refuse("the source's config.json is not an object, or already has hint8_quant", .{});
        try writeWhole(a, w.out_dir, "config.json", out_cfg);
        return w.done;
    }
};

/// The marker `finish` writes, parsed back, for `addShard`'s checks before it is written.
pub fn markerOf(a: std.mem.Allocator, h: u32, suffixes: []const files.Suffix) !rf.Marker {
    const json = try std.fmt.allocPrint(a, "{{\"hint8_quant\":{s}}}", .{try files.markerJson(a, h, suffixes, 0, "")});
    const doc = try std.json.parseFromSliceLeaky(std.json.Value, a, json, .{});
    return switch (rf.parse(doc.object)) {
        .ok => |m| m,
        .refused => |why| refuse("the marker: {s}", .{why}),
        .none => unreachable,
    };
}

fn readWhole(a: std.mem.Allocator, dir: []const u8, name: []const u8) ![]u8 {
    const fin = files.openIn(a, dir, name) catch return refuse("cannot read {s}/{s}", .{ dir, name });
    defer _ = std.c.fclose(fin.f);
    var bytes: std.ArrayList(u8) = .empty;
    var buf: [1 << 16]u8 = undefined;
    while (true) {
        const n = std.c.fread(&buf, 1, buf.len, fin.f);
        try bytes.appendSlice(a, buf[0..n]);
        if (n < buf.len) break;
    }
    return bytes.items;
}

fn writeWhole(a: std.mem.Allocator, dir: []const u8, name: []const u8, bytes: []const u8) !void {
    const f = try files.createOut(a, dir, name);
    f.writeAll(bytes) catch |e| {
        _ = std.c.fclose(f.f);
        return e;
    };
    if (std.c.fclose(f.f) != 0) return error.Hint8PackWrite;
}

fn sourceNames(a: std.mem.Allocator, dir: []const u8) !std.StringArrayHashMapUnmanaged([]const u8) {
    var names: std.StringArrayHashMapUnmanaged([]const u8) = .empty;
    if (files.openIn(a, dir, "model.safetensors.index.json")) |fin| {
        _ = std.c.fclose(fin.f);
        const bytes = try readWhole(a, dir, "model.safetensors.index.json");
        const doc = std.json.parseFromSliceLeaky(std.json.Value, a, bytes, .{}) catch return refuse("the source's index is not JSON", .{});
        const wm = if (doc == .object) doc.object.get("weight_map") else null;
        if (wm == null or wm.? != .object) return refuse("the source's index has no weight_map", .{});
        var it = wm.?.object.iterator();
        while (it.next()) |e| {
            if (e.value_ptr.* != .string) return refuse("the source's index names a shard that is not a string", .{});
            try names.put(a, e.key_ptr.*, e.value_ptr.*.string);
        }
        return names;
    } else |_| {}
    const fin = files.openIn(a, dir, "model.safetensors") catch return refuse("the source has no index and no model.safetensors", .{});
    defer _ = std.c.fclose(fin.f);
    const h = try files.readHeader(a, fin);
    for (h.hdr.entries) |e| try names.put(a, e.name, "model.safetensors");
    return names;
}

fn outDir(a: std.mem.Allocator, src_dir: []const u8, out_dir: []const u8) !void {
    // The output's place is checked before anything is created: its parent resolved, plus its own name.
    var rs: [std.c.PATH_MAX]u8 = undefined;
    var rp: [std.c.PATH_MAX]u8 = undefined;
    const src_z = try a.dupeSentinel(u8, src_dir, 0);
    const sr = std.mem.span(std.c.realpath(src_z.ptr, &rs) orelse return refuse("cannot resolve {s}", .{src_dir}));
    const trimmed = std.mem.trimEnd(u8, out_dir, "/");
    const parent = std.fs.path.dirname(trimmed) orelse ".";
    const parent_z = try a.dupeSentinel(u8, parent, 0);
    const pr = std.mem.span(std.c.realpath(parent_z.ptr, &rp) orelse return refuse("cannot resolve {s}", .{parent}));
    const orr = try std.fmt.allocPrint(a, "{s}/{s}", .{ pr, std.fs.path.basename(trimmed) });
    if (std.mem.eql(u8, sr, orr) or (std.mem.startsWith(u8, orr, sr) and orr.len > sr.len and orr[sr.len] == '/'))
        return refuse("the output folder {s} is the source or inside it", .{out_dir});
    const out_z = try a.dupeSentinel(u8, out_dir, 0);
    if (std.c.mkdir(out_z.ptr, 0o755) != 0 and std.c.errno(@as(c_int, -1)) != .EXIST) return refuse("cannot create {s}", .{out_dir});
    for ([_][]const u8{ "config.json", "model.safetensors.index.json" }) |f| {
        const p = try files.pathZ(a, out_dir, f);
        if (std.c.access(p.ptr, 0) == 0) return refuse("{s} already holds {s}: the writer never replaces a file", .{ out_dir, f });
    }
}

// ── tests (MLX-free: a tiny source on disk under the test's own folder) ──

const testing = std.testing;

fn writeFile(a: std.mem.Allocator, dir: []const u8, name: []const u8, bytes: []const u8) !void {
    const f = try files.createOut(a, dir, name);
    try f.writeAll(bytes);
    _ = std.c.fclose(f.f);
}

test "pack writer: a source written as a hint8-rf pack and read back: every kept tensor's bytes, the converted tensors as HINT8-RF, the marker, and the refusals" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    // A fresh folder for this run (nothing is removed; a later run takes another folder).
    var stamp: [32]u8 = undefined;
    const root = try std.fmt.allocPrint(a, ".zig-cache/tnx-v2-pack-writer-test-{s}", .{try std.fmt.bufPrint(&stamp, "{d}", .{std.c.getpid()})});
    _ = std.c.mkdir((try a.dupeSentinel(u8, ".zig-cache", 0)).ptr, 0o755);
    const src = try std.fmt.allocPrint(a, "{s}-src", .{root});
    const out = try std.fmt.allocPrint(a, "{s}-out", .{root});
    try testing.expect(std.c.mkdir((try a.dupeSentinel(u8, src, 0)).ptr, 0o755) == 0);
    // The source: one shard with a quantized linear (U32 codes, BF16 scales and biases) and a norm, and config.json.
    const wq: [16]u8 = @splat(7);
    const sc: [8]u8 = .{ 1, 2, 3, 4, 5, 6, 7, 8 };
    const nrm: [6]u8 = .{ 0xAA, 0xBB, 0xCC, 0xDD, 0xEE, 0xFF };
    const src_adds = [_]files.Add{
        .{ .name = "m.l0.q.weight", .dtype = "U32", .shape = &.{ 2, 2 }, .bytes = &wq },
        .{ .name = "m.l0.q.scales", .dtype = "BF16", .shape = &.{ 2, 2 }, .bytes = &sc },
        .{ .name = "m.l0.q.biases", .dtype = "BF16", .shape = &.{ 2, 2 }, .bytes = &sc },
        .{ .name = "m.l0.norm.weight", .dtype = "BF16", .shape = &.{3}, .bytes = &nrm },
    };
    {
        const f = try files.createOut(a, src, "model.safetensors");
        const none: std.StringHashMapUnmanaged(void) = .empty;
        _ = try files.writeShard(a, @as(?files.FileIn, null), 0, .{}, &none, &src_adds, f);
        _ = std.c.fclose(f.f);
    }
    try writeFile(a, src, "config.json", "{\n  \"model_type\": \"toy\",\n  \"quantization_config\": {\"bits\": 8}\n}\n");

    var w = try Writer.init(testing.allocator, src, out);
    defer w.deinit();
    const suffixes = [_]files.Suffix{.{ .suffix = "q", .h = 64 }};
    const mk = try markerOf(a, 256, &suffixes);
    try w.replaceLinear("m.l0.q");
    const codes = try a.alloc(u8, 2 * 128);
    for (codes, 0..) |*b, i| b.* = @truncate(i *% 37);
    const scales: [8]u8 = .{ 0, 0, 0x80, 0x3C, 0, 0, 0, 0x3D };
    try w.addShard("hint8-rf-000.safetensors", &.{.{ .base = "m.l0.q", .codes = codes, .codes_shape = &.{ 2, 128 }, .scales = &scales, .scales_shape = &.{2} }}, &mk);
    const done = try w.finish(256, &suffixes, "org/toy@abc");
    try testing.expectEqual(@as(u32, 1), done.quantized);
    try testing.expectEqual(@as(u32, 1), done.kept);
    try testing.expectEqual(@as(u32, 3), done.dropped);

    // Read back: config.json has the marker beside the untouched quantization_config, h 64 for `q`.
    const cfg = try readWhole(a, out, "config.json");
    try testing.expect(std.mem.indexOf(u8, cfg, "\"quantization_config\": {\"bits\": 8}") != null);
    const doc = try std.json.parseFromSliceLeaky(std.json.Value, a, cfg, .{});
    const m = rf.parse(doc.object).ok;
    try testing.expectEqual(@as(u32, 64), m.hFor("m.l0.q"));
    // The kept norm's bytes, and the converted tensor's bytes in its own shard.
    const kept = try files.openIn(a, out, "model.safetensors");
    defer _ = std.c.fclose(kept.f);
    const kh = try files.readHeader(a, kept);
    try testing.expectEqual(@as(usize, 1), kh.hdr.entries.len);
    var nb: [6]u8 = undefined;
    try kept.readAt(&nb, kh.data_start + kh.hdr.entries[0].begin);
    try testing.expectEqualSlices(u8, &nrm, &nb);
    const rfin = try files.openIn(a, out, "hint8-rf-000.safetensors");
    defer _ = std.c.fclose(rfin.f);
    const rh = try files.readHeader(a, rfin);
    const cb = try a.alloc(u8, codes.len);
    try rfin.readAt(cb, rh.data_start + rh.hdr.entries[0].begin);
    try testing.expectEqualSlices(u8, codes, cb);

    // Refusals: the source is a pack now (writing it again), an output folder inside the source, an occupied output.
    try testing.expectError(error.Hint8PackRefused, Writer.init(testing.allocator, out, try std.fmt.allocPrint(a, "{s}-again", .{root})));
    try testing.expectError(error.Hint8PackRefused, Writer.init(testing.allocator, src, try std.fmt.allocPrint(a, "{s}/inside", .{src})));
    try testing.expectError(error.Hint8PackRefused, Writer.init(testing.allocator, src, out));
    // A converted tensor whose h does not divide its K (h 64 on `q`, K 96) is refused before it is written.
    var w2 = try Writer.init(testing.allocator, src, try std.fmt.allocPrint(a, "{s}-out2", .{root}));
    defer w2.deinit();
    try testing.expectError(error.Hint8PackRefused, w2.addShard("x.safetensors", &.{.{ .base = "m.l0.q", .codes = codes[0..192], .codes_shape = &.{ 2, 96 }, .scales = &scales, .scales_shape = &.{2} }}, &mk));
    // A source tensor that does not exist is refused.
    try testing.expectError(error.Hint8PackRefused, w2.replaceExact(&.{"m.l0.nope"}));
    // A converted tensor whose source tensors are still kept is refused; once replaced, a second shard with the same
    // tensor is refused, so the index names each tensor once.
    const q_t = [_]RfTensor{.{ .base = "m.l0.q", .codes = codes, .codes_shape = &.{ 2, 128 }, .scales = &scales, .scales_shape = &.{2} }};
    try testing.expectError(error.Hint8PackRefused, w2.addShard("y.safetensors", &q_t, &mk));
    try w2.replaceLinear("m.l0.q");
    try w2.addShard("y.safetensors", &q_t, &mk);
    try testing.expectError(error.Hint8PackRefused, w2.addShard("z.safetensors", &q_t, &mk));
}
