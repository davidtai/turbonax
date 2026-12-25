//! The Metal texts' digests: `src/digests.txt` holds the sha256 of every .metal file under src/ (`shasum -a 256`
//! format, paths from src/), so a consumer can name the exact kernel bytes a pin ships, and a text cannot change
//! without its line changing in the same commit. MLX-free; `zig build test` runs it.

const std = @import("std");

const Listed = struct { path: []const u8, digest: []const u8, text: []const u8 };

const listed: []const Listed = blk: {
    @setEvalBranchQuota(1_000_000);
    var out: []const Listed = &.{};
    var lines = std.mem.tokenizeScalar(u8, @embedFile("digests.txt"), '\n');
    while (lines.next()) |line| out = out ++ [_]Listed{.{ .path = line[66..], .digest = line[0..64], .text = @embedFile(line[66..]) }};
    const final = out[0..out.len].*;
    break :blk &final;
};

test "every kernel file still has the bytes digests.txt records" {
    for (listed) |f| {
        var h: [32]u8 = undefined;
        std.crypto.hash.sha2.Sha256.hash(f.text, &h, .{});
        const hex = std.fmt.bytesToHex(h, .lower);
        if (!std.mem.eql(u8, &hex, f.digest)) {
            std.debug.print("kernel text changed; its digests.txt line is now:\n{s}  {s}\n", .{ &hex, f.path });
            return error.KernelDigestMismatch;
        }
    }
}

test "every .metal file under src/ is in digests.txt" {
    const io = std.testing.io;
    var dir = try std.Io.Dir.cwd().openDir(io, "src", .{ .iterate = true });
    defer dir.close(io);
    var walker = try dir.walk(std.testing.allocator);
    defer walker.deinit();
    while (try walker.next(io)) |e| {
        if (e.kind != .file or !std.mem.endsWith(u8, e.path, ".metal")) continue;
        for (listed) |f| {
            if (std.mem.eql(u8, f.path, e.path)) break;
        } else {
            std.debug.print("src/{s} is missing from src/digests.txt\n", .{e.path});
            return error.KernelFileUnlisted;
        }
    }
}

fn hasMlxAttributionHeader(src: []const u8) bool {
    var lines = std.mem.splitScalar(u8, src, '\n');
    var seen_copyright = false;
    var seen_mit = false;
    var n: usize = 0;
    while (lines.next()) |line| : (n += 1) {
        if (n >= 12) break;
        if (std.mem.indexOf(u8, line, "Apple Inc.") != null and
            (std.mem.indexOf(u8, line, "Copyright") != null))
        {
            seen_copyright = true;
        }
        if (std.mem.indexOf(u8, line, "MIT") != null) {
            seen_mit = true;
        }
    }
    return seen_copyright and seen_mit;
}

fn requiresMlxAttribution(path: []const u8, src: []const u8) bool {
    const mlx_derived_markers = [_][]const u8{
        "namespace mlx",
        "MLX steel's",
        "steel_gemm_fused_nax.h",
        "gemm_nax.h",
        "steel_attention_nax.h",
        "steel/{attn,gemm}/nax.h",
        "steel/gemm/nax.h",
        "fp_qmm_t_nax_staged_impl",
        "quantized_nax.h",
        "affine_qmm_t_int_nax",
        "QuantizedBlockLoaderInt",
        "affine_quantize_rows",
    };
    if (std.mem.startsWith(u8, path, "mlx_gemm/")) return true;
    for (mlx_derived_markers) |m| {
        if (std.mem.indexOf(u8, src, m) != null) return true;
    }
    return false;
}

test "MLX-derived .metal files carry Apple Inc. MIT attribution headers" {
    var checked: usize = 0;
    for (listed) |f| {
        if (!requiresMlxAttribution(f.path, f.text)) continue;
        checked += 1;
        if (!hasMlxAttributionHeader(f.text)) {
            std.debug.print("src/{s} derives from MLX but lacks Apple Inc. MIT attribution header\n", .{f.path});
            return error.MissingMlxAttributionHeader;
        }
    }
    // At least the 10 audited MLX-derived files under src/ must be covered.
    try std.testing.expect(checked >= 10);

    // Red-first mutant: an MLX-derived file without an Apple Inc. MIT header fails closed.
    const missing_hdr = "// MLX's affine_quantize_rows (quantized_nax.h)\nkernel void k() {}\n";
    try std.testing.expect(requiresMlxAttribution("qmm/fake.metal", missing_hdr));
    try std.testing.expect(!hasMlxAttributionHeader(missing_hdr));
}

test "build.zig.zon ships LICENSE, LICENSE-MIT, and NOTICE with MLX attribution" {
    const io = std.testing.io;
    const cwd = std.Io.Dir.cwd();
    const zon = try cwd.readFileAlloc(io, "build.zig.zon", std.testing.allocator, .limited(256 * 1024));
    defer std.testing.allocator.free(zon);
    const notice = try cwd.readFileAlloc(io, "NOTICE", std.testing.allocator, .limited(256 * 1024));
    defer std.testing.allocator.free(notice);
    const mit = try cwd.readFileAlloc(io, "LICENSE-MIT", std.testing.allocator, .limited(256 * 1024));
    defer std.testing.allocator.free(mit);

    try std.testing.expect(std.mem.indexOf(u8, zon, "\"LICENSE\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, zon, "\"LICENSE-MIT\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, zon, "\"NOTICE\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, notice, "Apple Inc.") != null);
    try std.testing.expect(std.mem.indexOf(u8, notice, "https://github.com/ml-explore/mlx") != null);
    try std.testing.expect(std.mem.indexOf(u8, mit, "Permission is hereby granted, free of charge") != null);
}
