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
        if (n >= 14) break;
        if (std.mem.indexOf(u8, line, "Apple Inc.") != null and
            std.mem.indexOf(u8, line, "Copyright") != null)
        {
            seen_copyright = true;
        }
        if (std.mem.indexOf(u8, line, "MIT") != null) {
            seen_mit = true;
        }
    }
    return seen_copyright and seen_mit;
}

const MlxClassification = enum {
    /// Incorporates or adapts MLX Metal kernel code; must carry Apple Inc. MIT header and appear in NOTICE.
    mlx_derived,
    /// Original kernel referencing MLX only for math mode (`.mlx_safe`), binding/packing contract, or matching order.
    original_matches_order,
};

const MlxClassEntry = struct {
    path: []const u8,
    class: MlxClassification,
};

/// Single-owner classification table across BOTH `src/` and `groups/`.
/// Any `.metal` or `.qkh.hpp` file naming MLX code/concepts must be classified here.
const mlx_classification_table = [_]MlxClassEntry{
    // MLX-derived files under src/ (7 files)
    .{ .path = "src/mlx_gemm/mlx_gemm_loop.metal", .class = .mlx_derived },
    .{ .path = "src/mlx_gemm/mlx_gemm_nt.metal", .class = .mlx_derived },
    .{ .path = "src/attention/nax_attention.metal", .class = .mlx_derived },
    .{ .path = "src/attention/nax_tiles.metal", .class = .mlx_derived },
    .{ .path = "src/gather/gather_qmm_nax_header.metal", .class = .mlx_derived },
    .{ .path = "src/gather/gather_qmm_nax_mapped_header.metal", .class = .mlx_derived },
    .{ .path = "src/gather/gather_qmm_nax_staged_header.metal", .class = .mlx_derived },
    // MLX-derived files under groups/ (9 files)
    .{ .path = "groups/attn/kernels/attn_dense_nax_256q8_core.qkh.hpp", .class = .mlx_derived },
    .{ .path = "groups/attn/kernels/attn_dense_nax_core.qkh.hpp", .class = .mlx_derived },
    .{ .path = "groups/attn/kernels/attn_tiles.qkh.hpp", .class = .mlx_derived },
    .{ .path = "groups/nax_bf16/kernels/nax_bf16_mlx_affine_loaders.qkh.hpp", .class = .mlx_derived },
    .{ .path = "groups/nax_bf16/kernels/nax_bf16_row_exact_qmv_core.qkh.hpp", .class = .mlx_derived },
    .{ .path = "groups/nax_bf16/kernels/nax_bf16_moe_decode_core.qkh.hpp", .class = .mlx_derived },
    .{ .path = "groups/gemm_gather/kernels/gemm_gather_nax_common.qkh.hpp", .class = .mlx_derived },
    .{ .path = "groups/gemm_gather/kernels/mlx_gemm_nt_core.qkh.hpp", .class = .mlx_derived },
    .{ .path = "groups/gemm_gather/kernels/gather_qmm_nax_core.qkh.hpp", .class = .mlx_derived },
    // Original kernels under src/ mentioning MLX only for runtime binding, oMLX namespace, or matching order
    .{ .path = "src/attention/nax_attention_256q8_entry.metal", .class = .original_matches_order },
    .{ .path = "src/attention/nax_attention_entry.metal", .class = .original_matches_order },
    .{ .path = "src/attention/qsa.metal", .class = .original_matches_order },
    .{ .path = "src/dit/int8_attn.metal", .class = .original_matches_order },
    .{ .path = "src/gather/gather_qmm_nax.metal", .class = .original_matches_order },
    .{ .path = "src/gather/gather_qmm_nax_mapped.metal", .class = .original_matches_order },
    .{ .path = "src/gather/gather_qmm_nax_scan.metal", .class = .original_matches_order },
    .{ .path = "src/gather/gather_qmm_nax_staged.metal", .class = .original_matches_order },
    .{ .path = "src/gather/swiglu_ref.metal", .class = .original_matches_order },
    .{ .path = "src/hint4l/moe.metal", .class = .original_matches_order },
    .{ .path = "src/kernels/gemm.metal", .class = .original_matches_order },
    .{ .path = "src/qwen4/q4_gemv.metal", .class = .original_matches_order },
    .{ .path = "src/w8a8/hint8_decode.metal", .class = .original_matches_order },
    .{ .path = "src/w8a8/hint8_decode_narrow.metal", .class = .original_matches_order },
    .{ .path = "src/w8a8/hint8_gemv.metal", .class = .original_matches_order },
    .{ .path = "src/w8a8/hint8_moe_fused.metal", .class = .original_matches_order },
    .{ .path = "src/w8a8/w8a8_fold.metal", .class = .original_matches_order },
    // Original kernels under groups/ mentioning MLX only for `.mlx_safe`, packing format, or matching order
    .{ .path = "groups/attn/kernels/attn_flash_int8_d128_core.qkh.hpp", .class = .original_matches_order },
    .{ .path = "groups/attn/kernels/attn_int8_quant_core.qkh.hpp", .class = .original_matches_order },
    .{ .path = "groups/attn/kernels/attn_int8_vprep_core.qkh.hpp", .class = .original_matches_order },
    .{ .path = "groups/attn/kernels/attn_lane_bf16_core.qkh.hpp", .class = .original_matches_order },
    .{ .path = "groups/attn/kernels/attn_qkv_mpp_core.qkh.hpp", .class = .original_matches_order },
    .{ .path = "groups/dense_int8/kernels/dense_splitk_reduce_core.qkh.hpp", .class = .original_matches_order },
    .{ .path = "groups/gdn/kernels/gdn_bf16_norm_gate_core.qkh.hpp", .class = .original_matches_order },
    .{ .path = "groups/gdn/kernels/gdn_oq4e_decode_step_core.qkh.hpp", .class = .original_matches_order },
    .{ .path = "groups/hc/kernels/ple_conv_core.qkh.hpp", .class = .original_matches_order },
    .{ .path = "groups/nax_bf16/kernels/nax_bf16_affine_dequant_core.qkh.hpp", .class = .original_matches_order },
    .{ .path = "groups/nax_bf16/kernels/nax_bf16_embed_gather_core.qkh.hpp", .class = .original_matches_order },
    .{ .path = "groups/nax_bf16/kernels/nax_bf16_row_exact_bf16_gemv_core.qkh.hpp", .class = .original_matches_order },
    .{ .path = "groups/nax_bf16/kernels/nax_bf16_sigtab_gates_core.qkh.hpp", .class = .original_matches_order },
    .{ .path = "groups/nax_int8/kernels/fwht256_row_core.qkh.hpp", .class = .original_matches_order },
    .{ .path = "groups/nax_int8/kernels/hint4l_moe_regdirect_s1_core.qkh.hpp", .class = .original_matches_order },
    .{ .path = "groups/nax_int8/kernels/hint4l_moe_regdirect_s2_core.qkh.hpp", .class = .original_matches_order },
    .{ .path = "groups/nax_int8/kernels/moe_add_shared_gate_core.qkh.hpp", .class = .original_matches_order },
    .{ .path = "groups/nax_int8/kernels/moe_coop_stage1_pre_b256_core.qkh.hpp", .class = .original_matches_order },
    .{ .path = "groups/nax_int8/kernels/moe_dense_stage1_b256_core.qkh.hpp", .class = .original_matches_order },
    .{ .path = "groups/nax_int8/kernels/moe_gather_x_core.qkh.hpp", .class = .original_matches_order },
    .{ .path = "groups/nax_int8/kernels/moe_group_small_m_core.qkh.hpp", .class = .original_matches_order },
    .{ .path = "groups/nax_int8/kernels/moe_group_small_m_hybrid_core.qkh.hpp", .class = .original_matches_order },
    .{ .path = "groups/nax_int8/kernels/moe_rot_router_gate_core.qkh.hpp", .class = .original_matches_order },
    .{ .path = "groups/nax_int8/kernels/moe_router_softmax_core.qkh.hpp", .class = .original_matches_order },
    .{ .path = "groups/nax_int8/kernels/moe_swiglu_quant_core.qkh.hpp", .class = .original_matches_order },
    .{ .path = "groups/nax_int8/kernels/nax_w8a16_core.qkh.hpp", .class = .original_matches_order },
    .{ .path = "groups/qsa/kernels/qsa_attn_gate_mul_quant_core.qkh.hpp", .class = .original_matches_order },
    .{ .path = "groups/qsa/kernels/qsa_attn_prefill_qkv_prep_bf16_core.qkh.hpp", .class = .original_matches_order },
    .{ .path = "groups/qsa/kernels/qsa_attn_prefill_qkv_prep_core.qkh.hpp", .class = .original_matches_order },
    .{ .path = "groups/qsa/kernels/qsa_decode_core.qkh.hpp", .class = .original_matches_order },
    .{ .path = "groups/qsa/kernels/qsa_dense_causal_nax_i8_paired_core.qkh.hpp", .class = .original_matches_order },
    .{ .path = "groups/qsa/kernels/qsa_kvprep_core.qkh.hpp", .class = .original_matches_order },
    .{ .path = "groups/qsa/kernels/qsa_oq4e_attn_decode_core.qkh.hpp", .class = .original_matches_order },
    .{ .path = "groups/qsa/kernels/qsa_prefill_nax_i8_paired_core.qkh.hpp", .class = .original_matches_order },
    .{ .path = "groups/qsa/kernels/qsa_prep_idx_q_core.qkh.hpp", .class = .original_matches_order },
    .{ .path = "groups/qsa/kernels/qsa_qk_norm_rope_256_core.qkh.hpp", .class = .original_matches_order },
    .{ .path = "groups/qsa/kernels/qsa_score_i8_core.qkh.hpp", .class = .original_matches_order },
    .{ .path = "groups/qsa/kernels/qsa_select_packed_core.qkh.hpp", .class = .original_matches_order },
    .{ .path = "groups/qsa/kernels/qsa_select_split_core.qkh.hpp", .class = .original_matches_order },
    .{ .path = "groups/qsa/kernels/qsa_small_s_parts_core.qkh.hpp", .class = .original_matches_order },
    .{ .path = "groups/qsa/kernels/qsa_tree_decode_parts_core.qkh.hpp", .class = .original_matches_order },
};

fn lookupMlxClass(rel_path: []const u8) ?MlxClassification {
    for (mlx_classification_table) |entry| {
        if (std.mem.eql(u8, entry.path, rel_path)) return entry.class;
    }
    return null;
}

fn containsAsciiIgnoreCase(haystack: []const u8, needle: []const u8) bool {
    if (needle.len == 0 or needle.len > haystack.len) return false;
    var i: usize = 0;
    while (i + needle.len <= haystack.len) : (i += 1) {
        if (std.ascii.eqlIgnoreCase(haystack[i .. i + needle.len], needle)) return true;
    }
    return false;
}

/// Non-circular detector: flags any kernel file that mentions MLX or known MLX kernel
/// idioms (`mlx`, `steel/`, `quantized.h`, `quantized_nax.h`, `qmv_fast`, `0x00f0`,
/// `NAXTile`, `STEEL_PRAGMA_UNROLL`).
fn namesMlxCode(rel_path: []const u8, src: []const u8) bool {
    if (containsAsciiIgnoreCase(rel_path, "mlx")) return true;
    const patterns = [_][]const u8{
        "mlx",
        "steel/",
        "quantized.h",
        "quantized_nax.h",
        "qmv_fast",
        "0x00f0",
        "NAXTile",
        "STEEL_PRAGMA_UNROLL",
    };
    for (patterns) |pat| {
        if (containsAsciiIgnoreCase(src, pat)) return true;
    }
    return false;
}

fn checkKernelMlxAttribution(rel_path: []const u8, src: []const u8, notice: []const u8) !void {
    if (lookupMlxClass(rel_path)) |cls| {
        switch (cls) {
            .mlx_derived => {
                if (!hasMlxAttributionHeader(src)) return error.MissingMlxAttributionHeader;
                if (std.mem.indexOf(u8, notice, rel_path) == null) return error.MissingNoticeEntry;
            },
            .original_matches_order => {},
        }
        return;
    }
    if (namesMlxCode(rel_path, src)) return error.UnclassifiedMlxReference;
}

test "src/ and groups/ kernels obey single MLX attribution classification table" {
    const io = std.testing.io;
    const alloc = std.testing.allocator;
    const cwd = std.Io.Dir.cwd();

    const notice = try cwd.readFileAlloc(io, "NOTICE", alloc, .limited(256 * 1024));
    defer alloc.free(notice);

    // Every table entry must exist on disk (no stale paths).
    for (mlx_classification_table) |entry| {
        const bytes = try cwd.readFileAlloc(io, entry.path, alloc, .limited(4 * 1024 * 1024));
        defer alloc.free(bytes);
        checkKernelMlxAttribution(entry.path, bytes, notice) catch |err| {
            std.debug.print("MLX attribution check failed for {s}: {s}\n", .{ entry.path, @errorName(err) });
            return err;
        };
    }

    // Walk every `.metal` and `.qkh.hpp` under both `src/` and `groups/` so any new file
    // mentioning MLX code without being classified fails closed.
    for ([_][]const u8{ "src", "groups" }) |root_name| {
        var dir = try cwd.openDir(io, root_name, .{ .iterate = true });
        defer dir.close(io);
        var walker = try dir.walk(alloc);
        defer walker.deinit();
        while (try walker.next(io)) |e| {
            if (e.kind != .file) continue;
            if (!std.mem.endsWith(u8, e.path, ".metal") and !std.mem.endsWith(u8, e.path, ".qkh.hpp")) continue;
            const rel = try std.fmt.allocPrint(alloc, "{s}/{s}", .{ root_name, e.path });
            defer alloc.free(rel);
            for (rel) |*ch| {
                if (ch.* == '\\') ch.* = '/';
            }
            const bytes = try cwd.readFileAlloc(io, rel, alloc, .limited(4 * 1024 * 1024));
            defer alloc.free(bytes);
            checkKernelMlxAttribution(rel, bytes, notice) catch |err| {
                std.debug.print("MLX attribution check failed for {s}: {s}\n", .{ rel, @errorName(err) });
                return err;
            };
        }
    }

    // Red-first mutant 1: removing the Apple Inc. MIT header from a classified mlx_derived file fails per-file.
    try std.testing.expectError(
        error.MissingMlxAttributionHeader,
        checkKernelMlxAttribution("src/mlx_gemm/mlx_gemm_nt.metal", "kernel void k() {}\n", notice),
    );
    try std.testing.expectError(
        error.MissingMlxAttributionHeader,
        checkKernelMlxAttribution("groups/nax_bf16/kernels/nax_bf16_mlx_affine_loaders.qkh.hpp", "struct S {};\n", notice),
    );
    // Red-first mutant 2: adding a new unclassified file under groups/ or src/ mentioning MLX fails closed.
    try std.testing.expectError(
        error.UnclassifiedMlxReference,
        checkKernelMlxAttribution("groups/new_group/kernels/unlisted.qkh.hpp", "// port of qmv_fast_impl with 0x00f0 mask\n", notice),
    );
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
