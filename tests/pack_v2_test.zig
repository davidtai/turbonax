// SPDX-License-Identifier: Apache-2.0
//! MLX-free unit and conformance tests for `src/pack/streaming_v2.zig` (`hint-packed-streaming-v2`, #122 & #123).
//!
//! Covers:
//!   - `parseStreaming` across `quantization_config`, `hint8_quant`, and `hint4l_quant` (v1 .none, v2 .ok, refusals)
//!   - All 5 HINT families (`HINT8`, `HINT8-RF`, `HINT4M`, `HINT4L` + `G8`/`G16B` w/ `.mbiases`, `HINT4XL`)
//!   - Rate-grouped multi-group layers (`expertSpanGroup`) and MTP layers (`expertSpanMtp`)
//!   - Experts-only repack rule (#122): preserved untouched non-expert shards (no `hint_version` stamp, 8 B alignment)
//!   - Direct file reads at `span.file_offset` matching exact packed record bytes
//!   - All structural, alignment, metadata, mixed v1/v2, corrupted `__pad__.`, and `total_size` refusals
//!   - Cross-language conformance hook (`TURBONAX_V2_CONFORMANCE_PACK`) for Python `repack_hint_v2.py` -> Zig verification

const std = @import("std");
const sv2 = @import("streaming_v2");
const testing = std.testing;

fn parseStreamingJson(json_str: []const u8) !sv2.ParsedStreaming {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const doc = try std.json.parseFromSliceLeaky(std.json.Value, arena.allocator(), json_str, .{});
    return sv2.parseStreaming(doc.object);
}

fn writeTestFile(a: std.mem.Allocator, dir: []const u8, name: []const u8, bytes: []const u8) !void {
    const f = try sv2.createOut(a, dir, name);
    try f.writeAll(bytes);
    if (std.c.fclose(f.f) != 0) return error.PackWrite;
}

fn overwriteTestFile(a: std.mem.Allocator, dir: []const u8, name: []const u8, bytes: []const u8) !void {
    const p = try sv2.pathZ(a, dir, name);
    const f = std.c.fopen(p.ptr, "wb") orelse return error.PackWrite;
    defer _ = std.c.fclose(f);
    if (bytes.len > 0 and std.c.fwrite(bytes.ptr, 1, bytes.len, f) != bytes.len) return error.PackWrite;
}

fn makePattern(a: std.mem.Allocator, len: usize, seed: u8) ![]u8 {
    const out = try a.alloc(u8, len);
    for (out, 0..) |*b, i| b.* = @truncate((i *% 31 +% seed) ^ 0x5A);
    return out;
}

fn makeScales(a: std.mem.Allocator, count: usize) ![]u8 {
    const out = try a.alloc(u8, count * 4);
    const floats = std.mem.bytesAsSlice(f32, out);
    for (floats, 0..) |*v, i| v.* = 0.05 + @as(f32, @floatFromInt(i % 17)) * 0.01;
    return out;
}

var test_seq: u32 = 0;

fn nextTempDir(a: std.mem.Allocator, tag: []const u8) ![]u8 {
    test_seq += 1;
    _ = std.c.mkdir((try a.dupeSentinel(u8, ".zig-cache", 0)).ptr, 0o755);
    const dir = try std.fmt.allocPrint(a, ".zig-cache/tnx-pack-v2-{s}-{d}-{d}", .{ tag, std.c.getpid(), test_seq });
    _ = std.c.mkdir((try a.dupeSentinel(u8, dir, 0)).ptr, 0o755);
    return dir;
}

test "pack v2: parseStreaming accepts quantization_config, hint8_quant, and hint4l_quant and refuses bad configs" {
    const valid_stream =
        "\"version\":2,\"streaming\":{\"format\":\"hint-packed-streaming-v2\",\"page_bytes\":16384,\"record_align\":16384,\"shard_layout\":\"per_layer\",\"scales_separate\":true,\"pad_prefix\":\"__pad__.\"}";
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();

    for ([_][]const u8{
        try std.fmt.allocPrint(a, "{{\"quantization_config\":{{\"quant_method\":\"hint\",{s}}}}}", .{valid_stream}),
        try std.fmt.allocPrint(a, "{{\"hint8_quant\":{{\"format\":\"hint8-rf\",\"hadamard\":256,{s}}}}}", .{valid_stream}),
        try std.fmt.allocPrint(a, "{{\"hint4l_quant\":{{\"trunk_format\":\"hint8\",\"expert_format\":\"hint4l-g16-m8\",{s}}}}}", .{valid_stream}),
    }) |ok_json| {
        const res = try parseStreamingJson(ok_json);
        try testing.expect(res == .ok);
        try testing.expectEqual(@as(u64, 16384), res.ok.page_bytes);
        try testing.expectEqual(@as(u64, 16384), res.ok.record_align);
    }

    // v1 packs return .none (backward compatible).
    try testing.expect((try parseStreamingJson("{\"hint8_quant\":{\"format\":\"hint8\",\"hadamard\":256,\"block_size\":256}}")) == .none);
    try testing.expect((try parseStreamingJson("{\"quantization_config\":{\"quant_method\":\"hint\",\"version\":1}}")) == .none);

    // Refusals: multiple markers, version 3, version 2 without streaming, bad page_bytes, bad record_align, bad format, scales_separate=false.
    for ([_][]const u8{
        try std.fmt.allocPrint(a, "{{\"hint8_quant\":{{{s}}},\"hint4l_quant\":{{{s}}}}}", .{ valid_stream, valid_stream }),
        "{\"hint8_quant\":{\"format\":\"hint8\",\"version\":3}}",
        "{\"hint8_quant\":{\"format\":\"hint8\",\"version\":2}}",
        "{\"hint4l_quant\":{\"version\":2,\"streaming\":{\"format\":\"wrong\",\"page_bytes\":16384,\"record_align\":16384,\"shard_layout\":\"per_layer\",\"scales_separate\":true,\"pad_prefix\":\"__pad__.\"}}}",
        "{\"hint4l_quant\":{\"version\":2,\"streaming\":{\"format\":\"hint-packed-streaming-v2\",\"page_bytes\":4096,\"record_align\":16384,\"shard_layout\":\"per_layer\",\"scales_separate\":true,\"pad_prefix\":\"__pad__.\"}}}",
        "{\"hint4l_quant\":{\"version\":2,\"streaming\":{\"format\":\"hint-packed-streaming-v2\",\"page_bytes\":16384,\"record_align\":2048,\"shard_layout\":\"per_layer\",\"scales_separate\":true,\"pad_prefix\":\"__pad__.\"}}}",
        "{\"hint4l_quant\":{\"version\":2,\"streaming\":{\"format\":\"hint-packed-streaming-v2\",\"page_bytes\":16384,\"record_align\":16384,\"shard_layout\":\"per_layer\",\"scales_separate\":false,\"pad_prefix\":\"__pad__.\"}}}",
    }) |bad| {
        try testing.expect((try parseStreamingJson(bad)) == .refused);
    }
}

test "pack v2: all 5 HINT families + G8/G16B + preserved non-expert shard + expertSpan + refusals" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();

    const ok_dir = try nextTempDir(a, "families");

    var wm_names: std.ArrayList([]const u8) = .empty;
    var wm_shards: std.ArrayList([]const u8) = .empty;
    var total_logical: u64 = 0;

    // 1. Preserved untouched pure non-expert shard from v1: NO hint_version stamp, 8-byte header alignment!
    const pure_shard = "model-00001-of-00003.safetensors";
    const emb = try makePattern(a, 64, 1);
    {
        const f = try sv2.createOut(a, ok_dir, pure_shard);
        const none: std.StringHashMapUnmanaged(void) = .empty;
        const v1_meta = [_][2][]const u8{.{ "format", "pt" }};
        const pwr = try sv2.writeShardAligned(a, @as(?sv2.FileIn, null), 0, .{ .meta = &v1_meta }, &none, &.{
            .{ .name = "model.embed_tokens.weight", .dtype = "BF16", .shape = &.{ 8, 4 }, .bytes = emb },
        }, f, 8, false, "");
        try testing.expect(std.c.fclose(f.f) == 0);
        try testing.expect(pwr.data_start % 16384 != 0); // genuine unaligned v1 non-expert shard!
        for (pwr.added) |n| {
            try wm_names.append(a, n);
            try wm_shards.append(a, pure_shard);
        }
        total_logical += pwr.data_bytes;
    }

    // 2. Emitted 16 KiB-aligned v2 resident shard (e.g. trunk split from a mixed shard).
    const trunk_w = try makePattern(a, 64, 2);
    const t_wr = try sv2.writeStreamingResidentShard(a, ok_dir, "model-trunk.safetensors", &.{
        .{ .name = "model.layers.0.input_layernorm.weight", .dtype = "BF16", .shape = &.{ 8, 4 }, .bytes = trunk_w },
    });
    try testing.expect(t_wr.data_start % 16384 == 0);
    for (t_wr.added) |n| {
        try wm_names.append(a, n);
        try wm_shards.append(a, "model-trunk.safetensors");
    }
    total_logical += t_wr.data_bytes;

    // 3. Seven routed layers covering ALL HINT families and variants:
    //    L0: HINT8      (I8-H256-B256F)
    //    L1: HINT8-RF   (I8-H64-RF)
    //    L2: HINT4M     (L4G32-H256-B256F: U8 codes + U32 mscales)
    //    L3: HINT4L     (L4G16-H256-B256F: U8 codes + U64 mscales)
    //    L4: HINT4-G8   (L4G8-H256-B256F: U8 codes + U64 mscales)
    //    L5: HINT4-G16B (L4G16B-H256-B256F: U8 codes + U64 mscales + U32 mbiases)
    //    L6: HINT4XL    (L4G16M8-H256-B256F: U8 codes + U8 mscales)
    const E: u32 = 3;
    const LayerCfg = struct {
        layer: u32,
        hint_fmt: []const u8,
        canon_fmt: []const u8,
        codes_dt: []const u8,
        codes_shape: []const u64,
        ms_dt: ?[]const u8,
        ms_shape: ?[]const u64,
        mb_dt: ?[]const u8,
        mb_shape: ?[]const u64,
        sc_shape: []const u64,
        seed: u8,
    };
    const layer_cfgs = [_]LayerCfg{
        .{ .layer = 0, .hint_fmt = "hint8", .canon_fmt = "I8-H256-B256F", .codes_dt = "I8", .codes_shape = &.{ 16, 512 }, .ms_dt = null, .ms_shape = null, .mb_dt = null, .mb_shape = null, .sc_shape = &.{ E, 16, 2 }, .seed = 10 },
        .{ .layer = 1, .hint_fmt = "hint8-rf", .canon_fmt = "I8-H64-RF", .codes_dt = "I8", .codes_shape = &.{ 16, 128 }, .ms_dt = null, .ms_shape = null, .mb_dt = null, .mb_shape = null, .sc_shape = &.{ E, 16 }, .seed = 20 },
        .{ .layer = 2, .hint_fmt = "hint4l-g32", .canon_fmt = "L4G32-H256-B256F", .codes_dt = "U8", .codes_shape = &.{ 16, 256 }, .ms_dt = "U32", .ms_shape = &.{ 16, 2 }, .mb_dt = null, .mb_shape = null, .sc_shape = &.{ E, 16, 2 }, .seed = 30 },
        .{ .layer = 3, .hint_fmt = "hint4l-g16", .canon_fmt = "L4G16-H256-B256F", .codes_dt = "U8", .codes_shape = &.{ 16, 256 }, .ms_dt = "U64", .ms_shape = &.{ 16, 2 }, .mb_dt = null, .mb_shape = null, .sc_shape = &.{ E, 16, 2 }, .seed = 40 },
        .{ .layer = 4, .hint_fmt = "hint4l-g8", .canon_fmt = "L4G8-H256-B256F", .codes_dt = "U8", .codes_shape = &.{ 16, 256 }, .ms_dt = "U64", .ms_shape = &.{ 16, 4 }, .mb_dt = null, .mb_shape = null, .sc_shape = &.{ E, 16, 2 }, .seed = 50 },
        .{ .layer = 5, .hint_fmt = "hint4l-g16b", .canon_fmt = "L4G16B-H256-B256F", .codes_dt = "U8", .codes_shape = &.{ 16, 256 }, .ms_dt = "U64", .ms_shape = &.{ 16, 2 }, .mb_dt = "U32", .mb_shape = &.{ 16, 2 }, .sc_shape = &.{ E, 16, 2 }, .seed = 60 },
        .{ .layer = 6, .hint_fmt = "hint4l-g16-m8", .canon_fmt = "L4G16M8-H256-B256F", .codes_dt = "U8", .codes_shape = &.{ 16, 256 }, .ms_dt = "U8", .ms_shape = &.{ 16, 32 }, .mb_dt = null, .mb_shape = null, .sc_shape = &.{ E, 16, 2 }, .seed = 70 },
    };

    var expected_packed: [layer_cfgs.len][]u8 = undefined;
    for (layer_cfgs, 0..) |lc, li| {
        const shard_name = try std.fmt.allocPrint(a, "model-layer-0{d}.safetensors", .{lc.layer});
        const pe_name = try std.fmt.allocPrint(a, "model.layers.{d}.mlp.switch_mlp.packed_experts", .{lc.layer});
        const sc_name = try std.fmt.allocPrint(a, "model.layers.{d}.mlp.switch_mlp.gate_up_proj.scales", .{lc.layer});

        const c_bytes: u64 = lc.codes_shape[0] * lc.codes_shape[1];
        var segs_list: std.ArrayList(sv2.SegmentDesc) = .empty;
        try segs_list.append(a, .{
            .projection = "gate_up_proj",
            .component = "codes",
            .format = lc.canon_fmt,
            .hint_format = lc.hint_fmt,
            .dtype = lc.codes_dt,
            .shape = lc.codes_shape,
            .offset = 0,
            .length = c_bytes,
        });
        var cursor: u64 = c_bytes;
        if (lc.ms_dt) |mdt| {
            cursor = (cursor + 63) & ~@as(u64, 63);
            const msh = lc.ms_shape.?;
            const db = sv2.dtypeBytes(mdt).?;
            const m_bytes = msh[0] * msh[1] * db;
            try segs_list.append(a, .{
                .projection = "gate_up_proj",
                .component = "mscales",
                .format = lc.canon_fmt,
                .hint_format = lc.hint_fmt,
                .dtype = mdt,
                .shape = msh,
                .offset = cursor,
                .length = m_bytes,
            });
            cursor += m_bytes;
        }
        if (lc.mb_dt) |bdt| {
            cursor = (cursor + 63) & ~@as(u64, 63);
            const bsh = lc.mb_shape.?;
            const db = sv2.dtypeBytes(bdt).?;
            const b_bytes = bsh[0] * bsh[1] * db;
            try segs_list.append(a, .{
                .projection = "gate_up_proj",
                .component = "mbiases",
                .format = lc.canon_fmt,
                .hint_format = lc.hint_fmt,
                .dtype = bdt,
                .shape = bsh,
                .offset = cursor,
                .length = b_bytes,
            });
            cursor += b_bytes;
        }
        const rec_bytes: u64 = (cursor + 16383) & ~@as(u64, 16383);
        const packed_buf = try a.alloc(u8, @as(usize, E) * @as(usize, @intCast(rec_bytes)));
        @memset(packed_buf, 0);
        for (0..E) |e| {
            const rec_slice = packed_buf[e * @as(usize, @intCast(rec_bytes)) ..][0..@intCast(rec_bytes)];
            for (segs_list.items, 0..) |seg, si| {
                const pat = try makePattern(a, @intCast(seg.length), lc.seed +% @as(u8, @intCast(e * 7 + si)));
                @memcpy(rec_slice[@intCast(seg.offset)..][0..@intCast(seg.length)], pat);
            }
        }
        expected_packed[li] = packed_buf;

        const sc_elems: usize = @intCast(try sv2.elems(lc.sc_shape));
        const sc_bytes = try makeScales(a, sc_elems);
        const sc_desc = [_]sv2.ScaleDesc{.{
            .projection = "gate_up_proj",
            .format = lc.canon_fmt,
            .hint_format = lc.hint_fmt,
            .tensor = sc_name,
            .dtype = "F32",
            .shape = lc.sc_shape,
        }};
        const schema: sv2.PackedRecordSchema = .{
            .layer = lc.layer,
            .tensor = pe_name,
            .num_experts = E,
            .record_align = 16384,
            .segment_align = 64,
            .logical_bytes = cursor,
            .record_bytes = rec_bytes,
            .segments = segs_list.items,
            .scales = &sc_desc,
        };
        const wr = try sv2.writeStreamingLayerShard(a, ok_dir, shard_name, schema, packed_buf, &.{
            .{ .name = sc_name, .dtype = "F32", .shape = lc.sc_shape, .bytes = sc_bytes },
        });
        try testing.expect(wr.data_start % 16384 == 0);
        for (wr.added) |n| {
            try wm_names.append(a, n);
            try wm_shards.append(a, shard_name);
        }
        for (wr.pads) |n| {
            try wm_names.append(a, n);
            try wm_shards.append(a, shard_name);
        }
        total_logical += wr.data_bytes;
    }

    try writeTestFile(a, ok_dir, "model.safetensors.index.json", try sv2.indexJson(a, wm_names.items, wm_shards.items, total_logical));
    const ok_cfg =
        \\{
        \\  "model_type": "qwen4_moe",
        \\  "hint4l_quant": {
        \\    "version": 2,
        \\    "trunk_format": "hint8",
        \\    "expert_format": "hint4l-g16-m8",
        \\    "streaming": {
        \\      "format": "hint-packed-streaming-v2",
        \\      "page_bytes": 16384,
        \\      "record_align": 16384,
        \\      "shard_layout": "per_layer",
        \\      "scales_separate": true,
        \\      "pad_prefix": "__pad__."
        \\    }
        \\  }
        \\}
    ;
    try writeTestFile(a, ok_dir, "config.json", ok_cfg);

    // 4. Open with StreamingPack and verify preserved shard + expertSpan(layer, expert) across all 7 variants!
    var sp = try sv2.StreamingPack.open(testing.allocator, ok_dir);
    defer sp.deinit();
    try testing.expectEqual(total_logical, sp.total_size);
    try testing.expectEqual(@as(usize, 1), sp.preserved_shards);
    try testing.expectEqual(@as(usize, layer_cfgs.len), sp.layers.len);

    for (layer_cfgs, 0..) |lc, li| {
        for (0..E) |e| {
            const span = try sp.expertSpan(lc.layer, @intCast(e));
            try testing.expect(span.file_offset % 16384 == 0);
            try testing.expect(span.record_bytes % 16384 == 0);
            try testing.expectEqualStrings(lc.canon_fmt, span.segments[0].format);
            if (lc.mb_dt != null) {
                try testing.expectEqual(@as(usize, 3), span.segments.len);
                try testing.expectEqualStrings("mbiases", span.segments[2].component);
            }
            const fin = try sv2.openIn(a, ok_dir, span.shard_name);
            defer _ = std.c.fclose(fin.f);
            const got = try a.alloc(u8, @intCast(span.record_bytes));
            try fin.readAt(got, span.file_offset);
            const want = expected_packed[li][e * @as(usize, @intCast(span.record_bytes)) ..][0..@intCast(span.record_bytes)];
            try testing.expectEqualSlices(u8, want, got);
        }
    }
    try testing.expectError(error.StreamingNotFound, sp.expertSpan(99, 0));
    try testing.expectError(error.StreamingNotFound, sp.expertSpan(0, E));

    // 5. Refusals:
    // (a) Wrong version in config.json (version=1 -> StreamingBadVersion).
    try overwriteTestFile(a, ok_dir, "config.json", "{\"hint4l_quant\":{\"version\":1}}");
    try testing.expectError(error.StreamingBadVersion, sv2.StreamingPack.open(testing.allocator, ok_dir));
    try overwriteTestFile(a, ok_dir, "config.json", ok_cfg);

    // (b) Corrupt total_size -> StreamingTotalSizeMismatch.
    try overwriteTestFile(a, ok_dir, "model.safetensors.index.json", try sv2.indexJson(a, wm_names.items, wm_shards.items, total_logical + 32));
    try testing.expectError(error.StreamingTotalSizeMismatch, sv2.StreamingPack.open(testing.allocator, ok_dir));
    try overwriteTestFile(a, ok_dir, "model.safetensors.index.json", try sv2.indexJson(a, wm_names.items, wm_shards.items, total_logical));

    // (c) Unaligned emitted v2 resident shard (hint_version=2, 8-byte alignment) -> StreamingUnaligned.
    {
        const p = try sv2.pathZ(a, ok_dir, "model-trunk.safetensors");
        const f = std.c.fopen(p.ptr, "wb") orelse return error.PackWrite;
        defer _ = std.c.fclose(f);
        const none: std.StringHashMapUnmanaged(void) = .empty;
        const meta = [_][2][]const u8{ .{ "hint_version", "2" }, .{ "hint_layout", "resident" }, .{ "page_bytes", "16384" } };
        _ = try sv2.writeShardAligned(a, @as(?sv2.FileIn, null), 0, .{ .meta = &meta }, &none, &.{
            .{ .name = "model.layers.0.input_layernorm.weight", .dtype = "BF16", .shape = &.{ 8, 4 }, .bytes = trunk_w },
        }, sv2.FileOut{ .f = f }, 8, false, "");
    }
    try testing.expectError(error.StreamingUnaligned, sv2.StreamingPack.open(testing.allocator, ok_dir));

    // (d) Mixed v1/v2 shard (hint_version="1") -> StreamingMixedVersion.
    {
        const p = try sv2.pathZ(a, ok_dir, "model-trunk.safetensors");
        const f = std.c.fopen(p.ptr, "wb") orelse return error.PackWrite;
        defer _ = std.c.fclose(f);
        const none: std.StringHashMapUnmanaged(void) = .empty;
        const meta = [_][2][]const u8{ .{ "hint_version", "1" }, .{ "hint_layout", "resident" }, .{ "page_bytes", "16384" } };
        _ = try sv2.writeShardAligned(a, @as(?sv2.FileIn, null), 0, .{ .meta = &meta }, &none, &.{
            .{ .name = "model.layers.0.input_layernorm.weight", .dtype = "BF16", .shape = &.{ 8, 4 }, .bytes = trunk_w },
        }, sv2.FileOut{ .f = f }, 16384, false, "");
    }
    try testing.expectError(error.StreamingMixedVersion, sv2.StreamingPack.open(testing.allocator, ok_dir));

    // (e) Unstamped non-expert shard containing a routed expert tensor -> StreamingMixedVersion.
    {
        const p = try sv2.pathZ(a, ok_dir, "model-trunk.safetensors");
        const f = std.c.fopen(p.ptr, "wb") orelse return error.PackWrite;
        defer _ = std.c.fclose(f);
        const none: std.StringHashMapUnmanaged(void) = .empty;
        const meta = [_][2][]const u8{ .{ "hint_version", "2" }, .{ "hint_layout", "resident" }, .{ "page_bytes", "16384" } };
        _ = try sv2.writeShardAligned(a, @as(?sv2.FileIn, null), 0, .{ .meta = &meta }, &none, &.{
            .{ .name = "model.layers.0.input_layernorm.weight", .dtype = "BF16", .shape = &.{ 8, 4 }, .bytes = trunk_w },
        }, sv2.FileOut{ .f = f }, 16384, false, "");
    }
    {
        const p = try sv2.pathZ(a, ok_dir, pure_shard);
        const f = std.c.fopen(p.ptr, "wb") orelse return error.PackWrite;
        defer _ = std.c.fclose(f);
        const none: std.StringHashMapUnmanaged(void) = .empty;
        _ = try sv2.writeShardAligned(a, @as(?sv2.FileIn, null), 0, .{}, &none, &.{
            .{ .name = "model.layers.9.mlp.switch_mlp.gate_proj.weight", .dtype = "BF16", .shape = &.{ 8, 4 }, .bytes = emb },
        }, sv2.FileOut{ .f = f }, 8, false, "");
    }
    try testing.expectError(error.StreamingMixedVersion, sv2.StreamingPack.open(testing.allocator, ok_dir));
}

test "pack v2: corrupted __pad__ bytes and missing packed_record_schema refused" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();

    const pad_dir = try nextTempDir(a, "pad");
    const sc1 = try makeScales(a, 32); // 128 B (< 16384 -> triggers __pad__. before sc2!)
    const sc2 = try makeScales(a, 32);
    const pe0 = try a.alloc(u8, 16384);
    @memset(pe0, 0);
    const sc_descs = [_]sv2.ScaleDesc{
        .{ .projection = "gate_proj", .format = "I8-H256-RF", .hint_format = "hint8", .tensor = "m.layers.0.mlp.switch_mlp.gate_proj.scales", .dtype = "F32", .shape = &.{ 1, 32 } },
        .{ .projection = "up_proj", .format = "I8-H256-RF", .hint_format = "hint8", .tensor = "m.layers.0.mlp.switch_mlp.up_proj.scales", .dtype = "F32", .shape = &.{ 1, 32 } },
    };
    const seg_descs = [_]sv2.SegmentDesc{
        .{ .projection = "gate_proj", .component = "codes", .format = "I8-H256-RF", .hint_format = "hint8", .dtype = "I8", .shape = &.{ 32, 256 }, .offset = 0, .length = 8192 },
        .{ .projection = "up_proj", .component = "codes", .format = "I8-H256-RF", .hint_format = "hint8", .dtype = "I8", .shape = &.{ 32, 256 }, .offset = 8192, .length = 8192 },
    };
    const pad_schema: sv2.PackedRecordSchema = .{
        .layer = 0,
        .tensor = "m.layers.0.mlp.switch_mlp.packed_experts",
        .num_experts = 1,
        .record_align = 16384,
        .segment_align = 64,
        .logical_bytes = 16384,
        .record_bytes = 16384,
        .segments = &seg_descs,
        .scales = &sc_descs,
    };
    const pwr = try sv2.writeStreamingLayerShard(a, pad_dir, "model-layer-00.safetensors", pad_schema, pe0, &.{
        .{ .name = sc_descs[0].tensor, .dtype = "F32", .shape = &.{ 1, 32 }, .bytes = sc1 },
        .{ .name = sc_descs[1].tensor, .dtype = "F32", .shape = &.{ 1, 32 }, .bytes = sc2 },
    });
    try testing.expectEqual(@as(usize, 1), pwr.pads.len);
    var pnames: std.ArrayList([]const u8) = .empty;
    var pshards: std.ArrayList([]const u8) = .empty;
    for (pwr.added) |n| {
        try pnames.append(a, n);
        try pshards.append(a, "model-layer-00.safetensors");
    }
    for (pwr.pads) |n| {
        try pnames.append(a, n);
        try pshards.append(a, "model-layer-00.safetensors");
    }
    try writeTestFile(a, pad_dir, "model.safetensors.index.json", try sv2.indexJson(a, pnames.items, pshards.items, pwr.data_bytes));
    const ok_cfg =
        \\{"hint8_quant":{"format":"hint8","version":2,"streaming":{"format":"hint-packed-streaming-v2","page_bytes":16384,"record_align":16384,"shard_layout":"per_layer","scales_separate":true,"pad_prefix":"__pad__."}}}
    ;
    try writeTestFile(a, pad_dir, "config.json", ok_cfg);

    // Clean pad opens fine:
    var sp_pad = try sv2.StreamingPack.open(testing.allocator, pad_dir);
    sp_pad.deinit();

    // Flip 1 byte inside `__pad__.model-layer-00.0` (which starts at data_start + 16384 + 128):
    {
        const p = try sv2.pathZ(a, pad_dir, "model-layer-00.safetensors");
        const fin = try sv2.openIn(a, pad_dir, "model-layer-00.safetensors");
        const sz = try fin.size();
        const raw = try a.alloc(u8, @intCast(sz));
        try fin.readAt(raw, 0);
        _ = std.c.fclose(fin.f);
        raw[@intCast(pwr.data_start + 16384 + 128)] = 0x01;
        const fout = std.c.fopen(p.ptr, "wb") orelse return error.PackWrite;
        defer _ = std.c.fclose(fout);
        _ = std.c.fwrite(raw.ptr, 1, raw.len, fout);
    }
    try testing.expectError(error.StreamingCorruptedPad, sv2.StreamingPack.open(testing.allocator, pad_dir));

    // Missing `packed_record_schema` on a routed shard -> StreamingMissingSchema.
    {
        const p = try sv2.pathZ(a, pad_dir, "model-layer-00.safetensors");
        const f = std.c.fopen(p.ptr, "wb") orelse return error.PackWrite;
        defer _ = std.c.fclose(f);
        const none: std.StringHashMapUnmanaged(void) = .empty;
        const meta = [_][2][]const u8{
            .{ "hint_version", "2" },
            .{ "hint_layout", "packed_streaming" },
            .{ "page_bytes", "16384" },
            .{ "record_align", "16384" },
        };
        _ = try sv2.writeShardAligned(a, @as(?sv2.FileIn, null), 0, .{ .meta = &meta }, &none, &.{
            .{ .name = pad_schema.tensor, .dtype = "U8", .shape = &.{ 1, 16384 }, .bytes = pe0 },
            .{ .name = sc_descs[0].tensor, .dtype = "F32", .shape = &.{ 1, 32 }, .bytes = sc1 },
            .{ .name = sc_descs[1].tensor, .dtype = "F32", .shape = &.{ 1, 32 }, .bytes = sc2 },
        }, sv2.FileOut{ .f = f }, 16384, true, "model-layer-00");
    }
    try testing.expectError(error.StreamingMissingSchema, sv2.StreamingPack.open(testing.allocator, pad_dir));
}

test "pack v2: multi-group rate-grouped layer, MTP layer, and cross-language conformance hook" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();

    // If `TURBONAX_V2_CONFORMANCE_PACK` is provided (e.g. by Python `repack_hint_v2.py` conformance test),
    // open and verify that real Python-emitted v2 pack end-to-end, including exact SHA-256 of every expert record!
    if (std.c.getenv("TURBONAX_V2_CONFORMANCE_PACK")) |env_z| {
        const pack_dir = std.mem.span(env_z);
        var sp = try sv2.StreamingPack.open(testing.allocator, pack_dir);
        defer sp.deinit();
        try testing.expect(sp.layers.len >= 1);
        try testing.expect(sp.total_size > 0);
        // Optional JSON manifest of expected counts + per-(shard,tensor,expert) SHA-256 hashes from Python.
        if (std.c.getenv("TURBONAX_V2_CONFORMANCE_EXPECT")) |exp_z| {
            const exp_path = std.mem.span(exp_z);
            const exp_f = std.c.fopen(exp_path.ptr, "rb") orelse return error.PackRead;
            defer _ = std.c.fclose(exp_f);
            const fin_exp = sv2.FileIn{ .f = exp_f };
            const esz = try fin_exp.size();
            const ebuf = try a.alloc(u8, @intCast(esz));
            try fin_exp.readAt(ebuf, 0);
            const edoc = try std.json.parseFromSliceLeaky(std.json.Value, a, ebuf, .{});
            const eo = edoc.object;
            try testing.expectEqual(@as(usize, @intCast(eo.get("preserved_shards").?.integer)), sp.preserved_shards);
            try testing.expectEqual(@as(usize, @intCast(eo.get("layer_records").?.integer)), sp.layers.len);
            try testing.expectEqual(@as(u64, @intCast(eo.get("total_size").?.integer)), sp.total_size);
            const checks = eo.get("experts").?.array.items;
            for (checks) |item| {
                const co = item.object;
                const layer: u32 = @intCast(co.get("layer").?.integer);
                const group: ?u32 = if (co.get("group")) |gv| (if (gv == .null) null else @as(u32, @intCast(gv.integer))) else null;
                const is_mtp: bool = co.get("is_mtp").?.bool;
                const expert: u32 = @intCast(co.get("expert").?.integer);
                const want_off: u64 = @intCast(co.get("file_offset").?.integer);
                const want_bytes: u64 = @intCast(co.get("record_bytes").?.integer);
                const want_sha: []const u8 = co.get("sha256").?.string;

                const span = if (is_mtp)
                    try sp.expertSpanMtp(layer, group, expert)
                else
                    try sp.expertSpanGroup(layer, group, expert);
                try testing.expectEqual(want_off, span.file_offset);
                try testing.expectEqual(want_bytes, span.record_bytes);
                try testing.expect(span.file_offset % sp.config.record_align == 0);
                try testing.expect(span.record_bytes % sp.config.record_align == 0);

                const fin = try sv2.openIn(a, pack_dir, span.shard_name);
                defer _ = std.c.fclose(fin.f);
                const buf = try a.alloc(u8, @intCast(span.record_bytes));
                try fin.readAt(buf, span.file_offset);
                for (buf[@intCast(span.logical_bytes)..]) |b| try testing.expectEqual(@as(u8, 0), b);
                var digest: [32]u8 = undefined;
                std.crypto.hash.sha2.Sha256.hash(buf, &digest, .{});
                const got_hex = std.fmt.bytesToHex(digest, .lower);
                try testing.expectEqualStrings(want_sha, &got_hex);
            }
            return;
        }
        // Fallback when no expectation manifest was given: verify every span is aligned and zero-tail-padded.
        for (sp.layers) |rec| {
            for (0..rec.schema.num_experts) |e| {
                const span = if (rec.is_mtp)
                    try sp.expertSpanMtp(rec.schema.layer, rec.schema.group, @intCast(e))
                else
                    try sp.expertSpanGroup(rec.schema.layer, rec.schema.group, @intCast(e));
                try testing.expect(span.file_offset % sp.config.record_align == 0);
                try testing.expect(span.record_bytes % sp.config.record_align == 0);
                try testing.expect(span.segments.len >= 1);
                const fin = try sv2.openIn(a, pack_dir, span.shard_name);
                defer _ = std.c.fclose(fin.f);
                const buf = try a.alloc(u8, @intCast(span.record_bytes));
                try fin.readAt(buf, span.file_offset);
                for (buf[@intCast(span.logical_bytes)..]) |b| try testing.expectEqual(@as(u8, 0), b);
            }
        }
        return;
    }

    // Standalone Zig test for multi-group `parsePackedRecordSchemas` + `expertSpanGroup` + `expertSpanMtp`.
    const dir = try nextTempDir(a, "multigroup-mtp");
    const sc_g0_bytes = try makeScales(a, 2 * 16 * 2);
    const sc_g1_bytes = try makeScales(a, 3 * 16 * 2);
    const pe_g0 = try makePattern(a, 2 * 16384, 11);
    const pe_g1 = try makePattern(a, 3 * 16384, 22);
    // Zero out tail bytes beyond logical_bytes.
    @memset(pe_g0[8192..16384], 0);
    @memset(pe_g0[16384 + 8192 .. 32768], 0);
    @memset(pe_g1[4608..16384], 0);
    @memset(pe_g1[16384 + 4608 .. 32768], 0);
    @memset(pe_g1[32768 + 4608 .. 49152], 0);

    const g0_schema: sv2.PackedRecordSchema = .{
        .layer = 0,
        .group = 0,
        .tensor = "model.layers.0.mlp.switch_mlp.g0.packed_experts",
        .num_experts = 2,
        .record_align = 16384,
        .segment_align = 64,
        .logical_bytes = 8192,
        .record_bytes = 16384,
        .segments = &.{.{
            .projection = "gate_up_proj",
            .component = "codes",
            .format = "I8-H256-B256F",
            .hint_format = "hint8",
            .dtype = "I8",
            .shape = &.{ 16, 512 },
            .offset = 0,
            .length = 8192,
        }},
        .scales = &.{.{
            .projection = "gate_up_proj",
            .format = "I8-H256-B256F",
            .hint_format = "hint8",
            .tensor = "model.layers.0.mlp.switch_mlp.gate_up_proj.g0.scales",
            .dtype = "F32",
            .shape = &.{ 2, 16, 2 },
        }},
    };
    const g1_schema: sv2.PackedRecordSchema = .{
        .layer = 0,
        .group = 1,
        .tensor = "model.layers.0.mlp.switch_mlp.g1.packed_experts",
        .num_experts = 3,
        .record_align = 16384,
        .segment_align = 64,
        .logical_bytes = 4608,
        .record_bytes = 16384,
        .segments = &.{
            .{ .projection = "gate_up_proj", .component = "codes", .format = "L4G16M8-H256-B256F", .hint_format = "hint4l-g16-m8", .dtype = "U8", .shape = &.{ 16, 256 }, .offset = 0, .length = 4096 },
            .{ .projection = "gate_up_proj", .component = "mscales", .format = "L4G16M8-H256-B256F", .hint_format = "hint4l-g16-m8", .dtype = "U8", .shape = &.{ 16, 32 }, .offset = 4096, .length = 512 },
        },
        .scales = &.{.{
            .projection = "gate_up_proj",
            .format = "L4G16M8-H256-B256F",
            .hint_format = "hint4l-g16-m8",
            .tensor = "model.layers.0.mlp.switch_mlp.gate_up_proj.g1.scales",
            .dtype = "F32",
            .shape = &.{ 3, 16, 2 },
        }},
    };
    const multi_json = try std.fmt.allocPrint(a, "{{\"version\":2,\"format\":\"hint-packed-streaming-v2\",\"layer\":0,\"groups\":[{s},{s}]}}", .{
        try sv2.packedRecordSchemaJson(a, g0_schema),
        try sv2.packedRecordSchemaJson(a, g1_schema),
    });
    const multi_meta = [_][2][]const u8{
        .{ "hint_version", "2" },
        .{ "hint_layout", "packed_streaming" },
        .{ "page_bytes", "16384" },
        .{ "record_align", "16384" },
        .{ "packed_record_schema", multi_json },
    };
    var wm_names: std.ArrayList([]const u8) = .empty;
    var wm_shards: std.ArrayList([]const u8) = .empty;
    var total_logical: u64 = 0;

    {
        const f = try sv2.createOut(a, dir, "model-layer-00.safetensors");
        const none: std.StringHashMapUnmanaged(void) = .empty;
        const wr = try sv2.writeShardAligned(a, @as(?sv2.FileIn, null), 0, .{ .meta = &multi_meta }, &none, &.{
            .{ .name = g0_schema.tensor, .dtype = "U8", .shape = &.{ 2, 16384 }, .bytes = pe_g0 },
            .{ .name = g1_schema.tensor, .dtype = "U8", .shape = &.{ 3, 16384 }, .bytes = pe_g1 },
            .{ .name = g0_schema.scales[0].tensor, .dtype = "F32", .shape = &.{ 2, 16, 2 }, .bytes = sc_g0_bytes },
            .{ .name = g1_schema.scales[0].tensor, .dtype = "F32", .shape = &.{ 3, 16, 2 }, .bytes = sc_g1_bytes },
        }, f, 16384, true, "model-layer-00");
        try testing.expect(std.c.fclose(f.f) == 0);
        for (wr.added) |n| {
            try wm_names.append(a, n);
            try wm_shards.append(a, "model-layer-00.safetensors");
        }
        for (wr.pads) |n| {
            try wm_names.append(a, n);
            try wm_shards.append(a, "model-layer-00.safetensors");
        }
        total_logical += wr.data_bytes;
    }

    // Also add MTP layer 0 (must not collide with main layer 0!).
    const pe_mtp = try makePattern(a, 16384, 99);
    @memset(pe_mtp[8192..16384], 0);
    const sc_mtp = try makeScales(a, 1 * 16 * 2);
    const mtp_schema: sv2.PackedRecordSchema = .{
        .layer = 0,
        .tensor = "mtp.layers.0.mlp.switch_mlp.packed_experts",
        .num_experts = 1,
        .record_align = 16384,
        .segment_align = 64,
        .logical_bytes = 8192,
        .record_bytes = 16384,
        .segments = &.{.{
            .projection = "gate_up_proj",
            .component = "codes",
            .format = "I8-H256-B256F",
            .hint_format = "hint8",
            .dtype = "I8",
            .shape = &.{ 16, 512 },
            .offset = 0,
            .length = 8192,
        }},
        .scales = &.{.{
            .projection = "gate_up_proj",
            .format = "I8-H256-B256F",
            .hint_format = "hint8",
            .tensor = "mtp.layers.0.mlp.switch_mlp.gate_up_proj.scales",
            .dtype = "F32",
            .shape = &.{ 1, 16, 2 },
        }},
    };
    const mwr = try sv2.writeStreamingLayerShard(a, dir, "model-mtp-layer-00.safetensors", mtp_schema, pe_mtp, &.{
        .{ .name = mtp_schema.scales[0].tensor, .dtype = "F32", .shape = &.{ 1, 16, 2 }, .bytes = sc_mtp },
    });
    for (mwr.added) |n| {
        try wm_names.append(a, n);
        try wm_shards.append(a, "model-mtp-layer-00.safetensors");
    }
    for (mwr.pads) |n| {
        try wm_names.append(a, n);
        try wm_shards.append(a, "model-mtp-layer-00.safetensors");
    }
    total_logical += mwr.data_bytes;

    try writeTestFile(a, dir, "model.safetensors.index.json", try sv2.indexJson(a, wm_names.items, wm_shards.items, total_logical));
    try writeTestFile(a, dir, "config.json", "{\"quantization_config\":{\"quant_method\":\"hint\",\"version\":2,\"streaming\":{\"format\":\"hint-packed-streaming-v2\",\"page_bytes\":16384,\"record_align\":16384,\"shard_layout\":\"per_layer\",\"scales_separate\":true,\"pad_prefix\":\"__pad__.\"}}}");

    var sp = try sv2.StreamingPack.open(testing.allocator, dir);
    defer sp.deinit();
    const s_g0 = try sp.expertSpanGroup(0, 0, 1);
    const s_g1 = try sp.expertSpanGroup(0, 1, 2);
    const s_mtp = try sp.expertSpanMtp(0, null, 0);
    try testing.expectEqualStrings("I8-H256-B256F", s_g0.segments[0].format);
    try testing.expectEqualStrings("L4G16M8-H256-B256F", s_g1.segments[0].format);
    try testing.expect(s_mtp.is_mtp);
    try testing.expectEqualStrings("model-mtp-layer-00.safetensors", s_mtp.shard_name);
    try testing.expect(s_g0.file_offset % 16384 == 0 and s_g1.file_offset % 16384 == 0 and s_mtp.file_offset % 16384 == 0);
}
