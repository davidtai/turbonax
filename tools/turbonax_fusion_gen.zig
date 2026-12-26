// SPDX-License-Identifier: Apache-2.0
//! Build-time DAG -> Metal 4.0 device shader & Zig bundle generator (`turbonax-fusion-gen`).
//!
//! Imports Quicksilver's `quickgroup_fusion` DAG compiler directly and emits self-contained
//! Metal 4.0 `.metal` shaders plus `turbonax_fusion_generated.zig` for all registered v2 graphs
//! across all TurboNAX kernel groups (`nax_int8`, `qsa`, ...).
//!
//! CLI:
//!   turbonax-fusion-gen <out_dir> <qs_kernel.h> <mpp.metal> <unit.qkh.hpp...>

const std = @import("std");
const fusion = @import("quickgroup_fusion");
const nax_int8_graphs = @import("nax_int8_graphs");
const qsa_graphs = @import("qsa_graphs");
const gdn_graphs = @import("gdn_graphs");
const hc_graphs = @import("hc_graphs");
const dense_int8_graphs = @import("dense_int8_graphs");
const quant_graphs = @import("quant_graphs");
const dflash2_graphs = @import("dflash2_graphs");
const nax_bf16_graphs = @import("nax_bf16_graphs");
const bmm_graphs = @import("bmm_graphs");
const qmm_nax_graphs = @import("qmm_nax_graphs");
const attn_graphs = @import("attn_graphs");
const sign_lut = @import("sign_lut");
const served_table = @import("served_dispatch_table");

/// Resolve the served `MATH_MODE` for a v2 graph exclusively from the TSV-generated
/// `tests/generated_served_dispatch_table.zig` (zero hand-written per-graph modes).
/// Unserved helper/boundary graphs not recorded in the TSV default to `.mlx_safe`.
noinline fn resolveGraphMathMode(rid: []const u8, entry: anytype) !served_table.MathMode {
    const by_v2 = try served_table.mathModeForV2Graph(rid);
    var resolved: ?served_table.MathMode = by_v2;
    if (@hasField(@TypeOf(entry), "served_base_name")) {
        if (entry.served_base_name) |bn| {
            const by_bn = try served_table.mathModeForBaseName(bn);
            if (resolved) |prev| {
                if (prev != by_bn) return error.ConflictingServedMathMode;
            } else {
                resolved = by_bn;
            }
        }
    }
    if (@hasField(@TypeOf(entry), "served_pipeline_prefix")) {
        if (entry.served_pipeline_prefix) |pfx| {
            const by_pfx = try served_table.mathModeForPipelinePrefix(pfx);
            if (resolved) |prev| {
                if (prev != by_pfx) return error.ConflictingServedMathMode;
            } else {
                resolved = by_pfx;
            }
        }
    }
    if (@hasField(@TypeOf(entry), "unserved_math_mode")) {
        if (entry.unserved_math_mode) |um| {
            if (resolved != null) return error.ConflictingServedMathMode;
            if (std.mem.eql(u8, um, "fast")) return .fast;
            if (std.mem.eql(u8, um, "mlx_safe")) return .mlx_safe;
            if (std.mem.eql(u8, um, "precise")) return .precise;
            return error.InvalidUnservedMathMode;
        }
    }
    return resolved orelse .mlx_safe;
}

const tree = fusion.tree;
const params = fusion.params;
const codegen = fusion.codegen;

const MAX_UNIT_BYTES = 8 * 1024 * 1024;

const LoadedUnit = struct {
    include_name: []u8,
    content: []u8,
};

fn unitIncludeName(allocator: std.mem.Allocator, raw_path: []const u8) ![]u8 {
    if (std.mem.indexOf(u8, raw_path, "/groups/")) |pos| {
        const tail = raw_path[pos + "/groups/".len ..];
        if (std.mem.indexOf(u8, tail, "/kernels/")) |kpos| {
            const grp = tail[0..kpos];
            const rel = tail[kpos + "/kernels/".len ..];
            return std.fmt.allocPrint(allocator, "{s}/{s}", .{ grp, rel });
        }
    }
    if (std.mem.startsWith(u8, raw_path, "groups/")) {
        const tail = raw_path["groups/".len..];
        if (std.mem.indexOf(u8, tail, "/kernels/")) |kpos| {
            const grp = tail[0..kpos];
            const rel = tail[kpos + "/kernels/".len ..];
            return std.fmt.allocPrint(allocator, "{s}/{s}", .{ grp, rel });
        }
    }
    return allocator.dupe(u8, std.fs.path.basename(raw_path));
}

fn resolveLocalIncludes(
    allocator: std.mem.Allocator,
    src: []const u8,
    units: []const LoadedUnit,
    emitted: *std.ArrayList([]const u8),
) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(allocator);
    var it = std.mem.splitScalar(u8, src, '\n');
    while (it.next()) |line| {
        const trimmed = std.mem.trim(u8, line, " \t\r");
        if (std.mem.startsWith(u8, trimmed, "#include \"")) {
            const rest = trimmed["#include \"".len..];
            if (std.mem.indexOfScalar(u8, rest, '"')) |end_q| {
                const inc = rest[0..end_q];
                if (findUnit(units, inc)) |inc_src| {
                    var seen = false;
                    for (emitted.items) |prev| {
                        if (std.mem.eql(u8, prev, inc)) {
                            seen = true;
                            break;
                        }
                    }
                    if (!seen) {
                        try emitted.append(allocator, inc);
                        const nested = try resolveLocalIncludes(allocator, inc_src, units, emitted);
                        defer allocator.free(nested);
                        try out.appendSlice(allocator, nested);
                        try out.append(allocator, '\n');
                    }
                }
            }
            continue;
        }
        try out.appendSlice(allocator, line);
        try out.append(allocator, '\n');
    }
    return out.toOwnedSlice(allocator);
}

fn injectBf16TileLayout(
    allocator: std.mem.Allocator,
    hdr: []const u8,
    layout: nax_bf16_graphs.Bf16TileLayout,
) ![]u8 {
    if (std.mem.indexOf(u8, hdr, "TRANSPOSE_B") != null) {
        return allocator.dupe(u8, hdr);
    }
    const anchor = "    struct Tile {\n";
    const start = std.mem.indexOf(u8, hdr, anchor) orelse return error.MissingTileStruct;
    const end_rel = std.mem.indexOf(u8, hdr[start..], "    };\n") orelse return error.MissingTileStructEnd;
    const insert_at = start + end_rel;

    var aw: std.Io.Writer.Allocating = .init(allocator);
    errdefer aw.deinit();
    const w = &aw.writer;
    try w.writeAll(hdr[0..insert_at]);
    try w.print(
        "        QS_STATIC_CONSTEXPR bool TRANSPOSE_B = {s};\n" ++
            "        QS_STATIC_CONSTEXPR bool ALIGN_M = {s};\n" ++
            "        QS_STATIC_CONSTEXPR bool ALIGN_N = {s};\n" ++
            "        QS_STATIC_CONSTEXPR bool ALIGN_K = {s};\n" ++
            "        QS_STATIC_CONSTEXPR qs_u32 WM = {d}u;\n" ++
            "        QS_STATIC_CONSTEXPR qs_u32 WN = {d}u;\n",
        .{
            if (layout.transpose_b) "true" else "false",
            if (layout.align_m) "true" else "false",
            if (layout.align_n) "true" else "false",
            if (layout.align_k) "true" else "false",
            layout.wm,
            layout.wn,
        },
    );
    try w.writeAll(hdr[insert_at..]);
    return aw.toOwnedSlice();
}

fn injectGemvTile(
    allocator: std.mem.Allocator,
    hdr: []const u8,
    gt: nax_int8_graphs.GemvTileSpec,
    is_generic_gemv: bool,
) ![]u8 {
    if (std.mem.indexOf(u8, hdr, "struct Tile {\n") != null) {
        return allocator.dupe(u8, hdr);
    }
    const anchor = "struct Binding {\n";
    const start = std.mem.indexOf(u8, hdr, anchor) orelse return error.MissingBindingStruct;
    const insert_at = start + anchor.len;
    var aw: std.Io.Writer.Allocating = .init(allocator);
    errdefer aw.deinit();
    const w = &aw.writer;
    try w.writeAll(hdr[0..insert_at]);
    if (is_generic_gemv) {
        try w.print(
            "    struct Tile {{\n" ++
                "        QS_STATIC_CONSTEXPR qs_u32 BM = {d}u;\n" ++
                "        QS_STATIC_CONSTEXPR qs_u32 BN = {d}u;\n" ++
                "        QS_STATIC_CONSTEXPR qs_u32 FG = {d}u;\n" ++
                "        QS_STATIC_CONSTEXPR qs_u32 NSG = {d}u;\n" ++
                "        QS_STATIC_CONSTEXPR qs_u32 COMPTIME_N = 0u;\n" ++
                "        QS_STATIC_CONSTEXPR qs_u32 COMPTIME_K = 0u;\n" ++
                "    }};\n",
            .{ gt.bm, gt.bn, gt.fg, gt.nsg },
        );
    } else {
        try w.print(
            "    struct Tile {{\n" ++
                "        QS_STATIC_CONSTEXPR qs_u32 BM = {d}u;\n" ++
                "        QS_STATIC_CONSTEXPR qs_u32 BN = {d}u;\n" ++
                "        QS_STATIC_CONSTEXPR qs_u32 FG = {d}u;\n" ++
                "        QS_STATIC_CONSTEXPR qs_u32 NSG = {d}u;\n" ++
                "        QS_STATIC_CONSTEXPR qs_u32 RPT = {d}u;\n" ++
                "        QS_STATIC_CONSTEXPR bool PAIR = {s};\n" ++
                "    }};\n",
            .{ gt.bm, gt.bn, gt.fg, gt.nsg, gt.rpt, if (gt.pair) "true" else "false" },
        );
    }
    try w.writeAll(hdr[insert_at..]);
    return aw.toOwnedSlice();
}

fn findUnit(units: []const LoadedUnit, include_name: []const u8) ?[]const u8 {
    for (units) |u| {
        if (std.mem.eql(u8, u.include_name, include_name)) return u.content;
    }
    return null;
}

// Instantiated once per graph inside an unrolled loop in `main`; `noinline` keeps LLVM
// from merging 400+ graph writers into one huge function.
noinline fn emitOneGraph(
    allocator: std.mem.Allocator,
    io: std.Io,
    cwd: std.Io.Dir,
    out_dir: []const u8,
    zig_w: *std.Io.Writer,
    qs_kernel_h: []const u8,
    mpp_metal: []const u8,
    units: []const LoadedUnit,
    comptime entry: anytype,
) !void {
    const root = entry.graph.single;
    const abi = comptime blk: {
        @setEvalBranchQuota(200_000);
        break :blk params.deriveRootAbiLayout(root, .metal);
    };
    const hdr_raw = try codegen.emitRootHeaderBody(allocator, root, abi, .fast_lossless, .metal);
    defer allocator.free(hdr_raw);
    const hdr = if (comptime @hasField(@TypeOf(entry), "layout")) blk_lay: {
        if (entry.layout) |lay| {
            break :blk_lay try injectBf16TileLayout(allocator, hdr_raw, lay);
        }
        break :blk_lay try allocator.dupe(u8, hdr_raw);
    } else if (comptime @hasField(@TypeOf(entry), "gemv_tile")) blk_hdr: {
        if (entry.gemv_tile) |gt| {
            const is_generic_gemv = comptime (root == .gemv and std.mem.eql(u8, root.gemv.contract.cpp_symbol, "NaxInt8GenericGemvCore"));
            break :blk_hdr try injectGemvTile(allocator, hdr_raw, gt, is_generic_gemv);
        }
        break :blk_hdr try allocator.dupe(u8, hdr_raw);
    } else try allocator.dupe(u8, hdr_raw);
    defer allocator.free(hdr);

    const kbody_raw = try codegen.emitDeviceKernelBody(allocator, root, abi, .fast_lossless, .metal);
    defer allocator.free(kbody_raw);
    const use_min_u16 = comptime (@hasField(@TypeOf(entry), "metal_min_u16") and entry.metal_min_u16);
    const kbody = if (root == .map) blk_map_kbody: {
        if (use_min_u16) {
            const k1 = try std.mem.replaceOwned(u8, allocator, kbody_raw, "QS_METAL_MIN_ATTRS", "QS_METAL_MIN_U16_ATTRS");
            defer allocator.free(k1);
            break :blk_map_kbody try std.mem.replaceOwned(u8, allocator, k1, "QS_METAL_MIN_PASS_ATTRS", "QS_METAL_MIN_U16_PASS_ATTRS");
        }
        break :blk_map_kbody try allocator.dupe(u8, kbody_raw);
    } else blk_kbody: {
        const kbody_min = try std.mem.replaceOwned(u8, allocator, kbody_raw, "QS_METAL_ATTRS", "QS_METAL_MIN_ATTRS");
        defer allocator.free(kbody_min);
        const kbody_pass = try std.mem.replaceOwned(u8, allocator, kbody_min, "QS_METAL_PASS_ATTRS", "QS_METAL_MIN_PASS_ATTRS");
        if (comptime root == .gemv and std.mem.eql(u8, root.gemv.contract.cpp_symbol, "NaxInt8GenericGemvCore")) {
            defer allocator.free(kbody_pass);
            const rid_local = root.id();
            const needle = try std.fmt.allocPrint(
                allocator,
                "    ::qs_cores::NaxInt8GenericGemvCore::template run<::qs_gen__{s}__metal::Binding>(qs__b, qs__params QS_METAL_MIN_PASS_ATTRS);\n",
                .{rid_local},
            );
            defer allocator.free(needle);
            const repl = try std.fmt.allocPrint(
                allocator,
                "    QS_SHARED(qs_u8, qs__tg_smem, ::qs_cores::NaxInt8GenericGemvCore::template smem_bytes<::qs_gen__{s}__metal::Binding>()) __attribute__((aligned(16)));\n" ++
                    "    ::qs_cores::NaxInt8GenericGemvCore::template run<::qs_gen__{s}__metal::Binding>(qs__b, qs__params, qs__tg_smem QS_METAL_MIN_PASS_ATTRS);\n",
                .{ rid_local, rid_local },
            );
            defer allocator.free(repl);
            if (std.mem.indexOf(u8, kbody_pass, needle) == null) return error.GenericGemvSmemInjectFailed;
            break :blk_kbody try std.mem.replaceOwned(u8, allocator, kbody_pass, needle, repl);
        }
        break :blk_kbody kbody_pass;
    };
    defer allocator.free(kbody);

    const unique_headers = comptime blk: {
        var hdrs: [16][]const u8 = undefined;
        var count: usize = 0;
        const Helper = struct {
            fn add(arr: *[16][]const u8, n: *usize, h: []const u8) void {
                for (arr[0..n.*]) |existing| {
                    if (std.mem.eql(u8, existing, h)) return;
                }
                arr[n.*] = h;
                n.* += 1;
            }
            fn addNode(arr: *[16][]const u8, n: *usize, node: *const tree.KernelNode) void {
                if (node.prologue) |p| addNode(arr, n, p);
                if (node.epilogue) |e| addNode(arr, n, e);
                add(arr, n, node.contract.cpp_header);
            }
        };
        switch (root) {
            .matmul => |m| {
                if (m.slots.act_prepass) |n| Helper.addNode(&hdrs, &count, n);
                if (m.slots.act) |n| Helper.addNode(&hdrs, &count, n);
                Helper.addNode(&hdrs, &count, m.slots.weight);
                if (m.slots.k_fold) |n| Helper.addNode(&hdrs, &count, n);
                Helper.addNode(&hdrs, &count, m.slots.store);
            },
            .gemv => |g| {
                if (g.slots.act_prepass) |n| Helper.addNode(&hdrs, &count, n);
                if (g.slots.act) |n| Helper.addNode(&hdrs, &count, n);
                Helper.addNode(&hdrs, &count, g.slots.weight);
                if (g.slots.k_fold) |n| Helper.addNode(&hdrs, &count, n);
                Helper.addNode(&hdrs, &count, g.slots.store);
            },
            .map => |m| {
                Helper.addNode(&hdrs, &count, m.slots.in);
                Helper.addNode(&hdrs, &count, m.slots.store);
            },
            else => @compileError("unsupported root kind in turbonax-fusion-gen"),
        }
        // Emit root core header after slot/hook headers so cross-header hook declarations
        // (e.g. `Fwht256TransformHook` used by `MoeRotRouterGateCore`) are always visible first.
        Helper.add(&hdrs, &count, root.contract().cpp_header);
        var out: [count][]const u8 = undefined;
        @memcpy(&out, hdrs[0..count]);
        break :blk out;
    };

    var needs_sign_lut = false;
    var needs_mpp = false;
    inline for (unique_headers) |hname| {
        if (findUnit(units, hname)) |unit_src| {
            if (std.mem.indexOf(u8, unit_src, "tnx_splitmix_sign") != null or
                std.mem.indexOf(u8, unit_src, "TNX_SIGN_BITS") != null or
                std.mem.indexOf(u8, unit_src, "tnx_sign_mask8") != null)
            {
                needs_sign_lut = true;
            }
            if (std.mem.indexOf(u8, unit_src, "mpp::tensor_ops") != null or
                std.mem.indexOf(u8, unit_src, "TNX_FOR_HELD") != null or
                std.mem.indexOf(u8, unit_src, "matmul2d") != null)
            {
                needs_mpp = true;
            }
        }
    }

    var msl: std.ArrayList(u8) = .empty;
    defer msl.deinit(allocator);
    try msl.appendSlice(allocator, "// SPDX-License-Identifier: Apache-2.0\n");
    try msl.appendSlice(allocator, "// AUTO-GENERATED TurboNAX v2 Metal 4.0 fused kernel unit.\n");
    const nax_qsa_defs = try std.fmt.allocPrint(
        allocator,
        "#define TNX_SUPPORTED_INTER {d}\n" ++
            "#define TNX_SUPPORTED_K_OUT {d}\n" ++
            "#define TNX_SUPPORTED_EXPERTS {d}\n" ++
            "#define TNX_SUPPORTED_TOPK {d}\n" ++
            "#define TNX_ROUTE_SMALL_M_MAX_PAIRS {d}\n" ++
            "#define TNX_ROUTE_HYBRID_MAX_PAIRS {d}\n" ++
            "#define TNX_ROUTE_HYBRID_T_HOT {d}\n" ++
            "#define TNX_ROUTE_HYBRID_SMEM_BYTES {d}u\n" ++
            "#define TNX_PREFILL_ROUTER_TOPK {d}\n" ++
            "#define TNX_PREFILL_ROUTER_FG {d}\n" ++
            "#define TNX_ROUTE_B256_BM {d}\n" ++
            "#define TNX_ROUTE_B256_NTG {d}\n" ++
            "#define TNX_ROUTE_PAR_TILE_BM {d}\n" ++
            "#define TNX_ROUTE_PAR_HOT_MIN_M {d}\n" ++
            "#define TNX_DET5_HT_SIZE {d}u\n" ++
            "#define TNX_DET5_MAX_OVF {d}u\n" ++
            "#define TNX_DET5_BLOOM_WORDS {d}u\n" ++
            "#define TNX_DET5_MAX_PROBE {d}u\n" ++
            "#define TNX_DET5_HASH_MUL {d}u\n" ++
            "#define TNX_DET5_K_OUT {d}u\n" ++
            "#define TNX_DET5_VEC_W {d}u\n" ++
            "#define TNX_QSA_IDX_HEADS {d}\n" ++
            "#define TNX_QSA_IDX_DIM {d}\n" ++
            "#define TNX_QSA_HEAD_DIM {d}\n" ++
            "#define TNX_QSA_GQA_SERVED {d}\n" ++
            "#define TNX_QSA_RATIO_SERVED {d}\n" ++
            "#define TNX_QSA_DECODE_CH {d}\n" ++
            "#define TNX_QSA_DECODE_NS_64 {d}\n" ++
            "#define TNX_QSA_DECODE_NS_65 {d}\n" ++
            "#define TNX_QSA_PREFILL_TOPK_CAP {d}\n" ++
            "#define TNX_QSA_PREFILL_CAP_R {d}\n",
        .{
            nax_int8_graphs.SUPPORTED_INTER,
            nax_int8_graphs.SUPPORTED_K_OUT,
            nax_int8_graphs.SUPPORTED_EXPERTS,
            nax_int8_graphs.SUPPORTED_TOPK,
            nax_int8_graphs.ROUTE_SMALL_M_MAX_PAIRS,
            nax_int8_graphs.ROUTE_HYBRID_MAX_PAIRS,
            nax_int8_graphs.ROUTE_HYBRID_T_HOT,
            nax_int8_graphs.ROUTE_HYBRID_SMEM_BYTES,
            nax_int8_graphs.PREFILL_ROUTER_TOPK,
            nax_int8_graphs.PREFILL_ROUTER_FG,
            nax_int8_graphs.ROUTE_B256_BM,
            nax_int8_graphs.ROUTE_B256_NTG,
            nax_int8_graphs.ROUTE_PAR_TILE_BM,
            nax_int8_graphs.ROUTE_PAR_HOT_MIN_M,
            nax_int8_graphs.DET5_HT_SIZE,
            nax_int8_graphs.DET5_MAX_OVF,
            nax_int8_graphs.DET5_BLOOM_WORDS,
            nax_int8_graphs.DET5_MAX_PROBE,
            nax_int8_graphs.DET5_HASH_MUL,
            nax_int8_graphs.DET5_K_OUT,
            nax_int8_graphs.DET5_VEC_W,
            qsa_graphs.IDX_HEADS,
            qsa_graphs.IDX_DIM,
            qsa_graphs.HEAD_DIM,
            qsa_graphs.GQA_SERVED,
            qsa_graphs.RATIO_SERVED,
            qsa_graphs.DECODE_CH,
            qsa_graphs.DECODE_NS_64,
            qsa_graphs.DECODE_NS_65,
            qsa_graphs.PREFILL_TOPK_CAP,
            qsa_graphs.PREFILL_CAP_R,
        },
    );
    defer allocator.free(nax_qsa_defs);
    try msl.appendSlice(allocator, nax_qsa_defs);
    const coop_defs = try std.fmt.allocPrint(
        allocator,
        "#define TNX_COOP_S1_BM {d}\n" ++
            "#define TNX_COOP_S1_BN {d}\n" ++
            "#define TNX_COOP_S1_NSG {d}\n" ++
            "#define TNX_COOP_S1_FG {d}\n" ++
            "#define TNX_COOP_S1_BK {d}\n" ++
            "#define TNX_COOP_S2_BM_IN {d}\n" ++
            "#define TNX_COOP_S2_BN {d}\n" ++
            "#define TNX_COOP_S2_NSG {d}\n" ++
            "#define TNX_COOP_S2_OT_ROWS {d}\n" ++
            "#define TNX_COOP_S2_FG {d}\n" ++
            "#define TNX_COOP_S2_MAX_OVF {d}\n",
        .{
            nax_int8_graphs.COOP_S1_BM,
            nax_int8_graphs.COOP_S1_BN,
            nax_int8_graphs.COOP_S1_NSG,
            nax_int8_graphs.COOP_S1_FG,
            nax_int8_graphs.COOP_S1_BK,
            nax_int8_graphs.COOP_S2_BM_IN,
            nax_int8_graphs.COOP_S2_BN,
            nax_int8_graphs.COOP_S2_NSG,
            nax_int8_graphs.COOP_S2_OT_ROWS,
            nax_int8_graphs.COOP_S2_FG,
            nax_int8_graphs.COOP_S2_MAX_OVF,
        },
    );
    defer allocator.free(coop_defs);
    try msl.appendSlice(allocator, coop_defs);
    const gdn_defs = try std.fmt.allocPrint(
        allocator,
        "#define TNX_GDN_HK {d}\n" ++
            "#define TNX_GDN_HV {d}\n" ++
            "#define TNX_GDN_DK {d}\n" ++
            "#define TNX_GDN_DV {d}\n" ++
            "#define TNX_GDN_CONV_DIM {d}\n" ++
            "#define TNX_GDN_CONV_TAPS {d}\n" ++
            "#define TNX_GDN_CONV_STATE_ROWS {d}\n" ++
            "#define TNX_GDN_CHUNK_BT {d}\n" ++
            "#define TNX_GDN_DV_SPLIT {d}\n" ++
            "#define TNX_GDN_SERIAL_NSG {d}\n" ++
            "#define TNX_GDN_QKV_STRIDE {d}\n" ++
            "#define TNX_GDN_QKV_OFF {d}\n" ++
            "#define TNX_GDN_Z_OFF {d}\n" ++
            "#define TNX_GDN_Z_STRIDE {d}\n" ++
            "#define TNX_GDN_AB_STRIDE {d}\n" ++
            "#define TNX_GDN_A_OFF {d}\n" ++
            "#define TNX_GDN_B_OFF {d}\n" ++
            "#define TNX_GDN_EPS_BITS {d}u\n" ++
            "#define TNX_GDN_ROT_K {d}\n" ++
            "#define TNX_GDN_FWHT_BLOCK {d}\n" ++
            "#define TNX_GDN_ROT_SMEM_BYTES {d}u\n" ++
            "#define TNX_GDN_WY_PREP_SMEM_BYTES {d}u\n" ++
            "#define TNX_GDN_WY_SO_SMEM_BYTES {d}u\n",
        .{
            gdn_graphs.SUPPORTED_HK,
            gdn_graphs.SUPPORTED_HV,
            gdn_graphs.SUPPORTED_DK,
            gdn_graphs.SUPPORTED_DV,
            gdn_graphs.SUPPORTED_CONV_DIM,
            gdn_graphs.SUPPORTED_CONV_TAPS,
            gdn_graphs.SUPPORTED_CONV_STATE_ROWS,
            gdn_graphs.SUPPORTED_CHUNK_BT,
            gdn_graphs.SUPPORTED_DV_SPLIT,
            gdn_graphs.SUPPORTED_SERIAL_NSG,
            gdn_graphs.SUPPORTED_QKV_STRIDE,
            gdn_graphs.SUPPORTED_QKV_OFF,
            gdn_graphs.SUPPORTED_Z_OFF,
            gdn_graphs.SUPPORTED_Z_STRIDE,
            gdn_graphs.SUPPORTED_AB_STRIDE,
            gdn_graphs.SUPPORTED_A_OFF,
            gdn_graphs.SUPPORTED_B_OFF,
            gdn_graphs.SUPPORTED_EPS_BITS,
            gdn_graphs.SUPPORTED_ROT_K,
            gdn_graphs.SUPPORTED_FWHT_BLOCK,
            gdn_graphs.ROT_AND_AB_SMEM_BYTES,
            gdn_graphs.WY_PREP_SMEM_BYTES,
            gdn_graphs.WY_STATE_OUT_SMEM_BYTES,
        },
    );
    defer allocator.free(gdn_defs);
    try msl.appendSlice(allocator, gdn_defs);
    const hc_defs = try std.fmt.allocPrint(
        allocator,
        "#define TNX_HC_COUNT {d}\n" ++
            "#define TNX_HC_HIDDEN {d}\n" ++
            "#define TNX_HC_N_DOWN {d}\n" ++
            "#define TNX_HC_EPS_BITS {d}u\n",
        .{
            hc_graphs.SUPPORTED_HC,
            hc_graphs.SUPPORTED_HIDDEN,
            hc_graphs.SUPPORTED_N_DOWN,
            hc_graphs.SUPPORTED_EPS_BITS,
        },
    );
    defer allocator.free(hc_defs);
    try msl.appendSlice(allocator, hc_defs);
    // Emit GDN decode_1disp / verify_1disp defines only for units that consume them so unrelated shaders stay byte-identical.
    const needs_gdn_d1d_defs = comptime blk_d1d: {
        for (unique_headers) |hname| {
            if (std.mem.eql(u8, hname, "gdn/gdn_decode_1disp_core.qkh.hpp")) {
                break :blk_d1d true;
            }
        }
        break :blk_d1d false;
    };
    const needs_gdn_v1d_defs = comptime blk_v1d: {
        for (unique_headers) |hname| {
            if (std.mem.eql(u8, hname, "gdn/gdn_verify_1disp_core.qkh.hpp")) {
                break :blk_v1d true;
            }
        }
        break :blk_v1d false;
    };
    if (needs_gdn_d1d_defs) {
        const d1d_defs = try std.fmt.allocPrint(
            allocator,
            "#define TNX_GDN_DECODE_1DISP_ROW_SMEM_BYTES {d}u\n",
            .{gdn_graphs.DECODE_1DISP_ROW_SMEM_BYTES},
        );
        defer allocator.free(d1d_defs);
        try msl.appendSlice(allocator, d1d_defs);
    }
    if (needs_gdn_v1d_defs) {
        const v1d_defs = try std.fmt.allocPrint(
            allocator,
            "#define TNX_GDN_DECODE_1DISP_ROW_SMEM_BYTES {d}u\n" ++
                "#define TNX_GDN_VERIFY_AB_SMEM_BYTES {d}u\n",
            .{
                gdn_graphs.DECODE_1DISP_ROW_SMEM_BYTES,
                gdn_graphs.VERIFY_1DISP_AB_SMEM_BYTES,
            },
        );
        defer allocator.free(v1d_defs);
        try msl.appendSlice(allocator, v1d_defs);
    }
    // Emit HINT4L decode MoE defines only for units that consume them so unrelated shaders stay byte-identical.
    const needs_h4_decode_defs = comptime blk_h4: {
        for (unique_headers) |hname| {
            if (std.mem.eql(u8, hname, "nax_int8/hint4l_moe_decode_s1_core.qkh.hpp") or
                std.mem.eql(u8, hname, "nax_int8/hint4l_moe_decode_s2_core.qkh.hpp") or
                std.mem.eql(u8, hname, "nax_int8/hint4l_moe_grouped_s1_core.qkh.hpp") or
                std.mem.eql(u8, hname, "nax_int8/hint4l_moe_grouped_s2_core.qkh.hpp") or
                std.mem.eql(u8, hname, "nax_int8/hint4l_moe_hot_s1_ws_bf16_core.qkh.hpp") or
                std.mem.eql(u8, hname, "nax_int8/hint4l_moe_hot_s2_ws_bf16_core.qkh.hpp"))
            {
                break :blk_h4 true;
            }
        }
        break :blk_h4 false;
    };
    if (needs_h4_decode_defs) {
        const h4_defs = try std.fmt.allocPrint(
            allocator,
            "#define TNX_H4_DECODE_S1_K {d}\n" ++
                "#define TNX_H4_DECODE_S1_N {d}\n" ++
                "#define TNX_H4_DECODE_S1_TOPK {d}\n" ++
                "#define TNX_H4_DECODE_S1_FAST_ROWS_SG {d}\n" ++
                "#define TNX_H4_DECODE_S1_SGS {d}\n" ++
                "#define TNX_H4_DECODE_S2_K_OUT {d}\n" ++
                "#define TNX_H4_DECODE_S2_INTER {d}\n" ++
                "#define TNX_H4_DECODE_S2_TOPK {d}\n" ++
                "#define TNX_H4_DECODE_S2_SMEM_BYTES {d}u\n",
            .{
                nax_int8_graphs.H4_DECODE_S1_K,
                nax_int8_graphs.H4_DECODE_S1_N,
                nax_int8_graphs.H4_DECODE_S1_TOPK,
                nax_int8_graphs.H4_DECODE_S1_FAST_ROWS_SG,
                nax_int8_graphs.H4_DECODE_S1_SGS,
                nax_int8_graphs.H4_DECODE_S2_K_OUT,
                nax_int8_graphs.H4_DECODE_S2_INTER,
                nax_int8_graphs.H4_DECODE_S2_TOPK,
                nax_int8_graphs.H4_DECODE_S2_SMEM_BYTES,
            },
        );
        defer allocator.free(h4_defs);
        try msl.appendSlice(allocator, h4_defs);
    }
    // Emit QK-norm-RoPE-256 and PLE Layer-2 defines only for units that consume them
    // so unrelated shaders stay byte-identical.
    const needs_qk256_defs = comptime blk_qk256: {
        for (unique_headers) |hname| {
            if (std.mem.eql(u8, hname, "qsa/qsa_qk_norm_rope_256_core.qkh.hpp")) {
                break :blk_qk256 true;
            }
        }
        break :blk_qk256 false;
    };
    if (needs_qk256_defs) {
        const qk256_defs = try std.fmt.allocPrint(
            allocator,
            "#define TNX_QSA_QK256_HQ {d}\n" ++
                "#define TNX_QSA_QK256_HK {d}\n" ++
                "#define TNX_QSA_QK256_HD {d}\n" ++
                "#define TNX_QSA_QK256_RD {d}\n",
            .{
                qsa_graphs.QK256_HQ,
                qsa_graphs.QK256_HK,
                qsa_graphs.QK256_HEAD_DIM,
                qsa_graphs.QK256_ROPE_DIMS,
            },
        );
        defer allocator.free(qk256_defs);
        try msl.appendSlice(allocator, qk256_defs);
    }
    const needs_ple_defs = comptime blk_ple: {
        for (unique_headers) |hname| {
            if (std.mem.eql(u8, hname, "hc/ple_core.qkh.hpp")) {
                break :blk_ple true;
            }
        }
        break :blk_ple false;
    };
    if (needs_ple_defs) {
        const ple_defs = try std.fmt.allocPrint(
            allocator,
            "#define TNX_PLE_K_SIZE {d}\n" ++
                "#define TNX_PLE_DILATION {d}\n" ++
                "#define TNX_PLE_STATE_LEN {d}\n" ++
                "#define TNX_PLE_T_TILE {d}\n" ++
                "#define TNX_PLE_NSG {d}\n",
            .{
                hc_graphs.PLE_K_SIZE,
                hc_graphs.PLE_DILATION,
                hc_graphs.PLE_STATE_LEN,
                hc_graphs.PLE_T_TILE,
                hc_graphs.PLE_NSG,
            },
        );
        defer allocator.free(ple_defs);
        try msl.appendSlice(allocator, ple_defs);
    }
    const rid = root.id();
    const resolved_mode = try resolveGraphMathMode(rid, entry);
    const mode_name = served_table.mathModeName(resolved_mode);
    if (resolved_mode == .fast) {
        try msl.appendSlice(allocator, "#define QS_FAST_MATH 1\n");
    }
    try msl.appendSlice(allocator, qs_kernel_h);
    try msl.append(allocator, '\n');
    if (std.mem.indexOf(u8, qs_kernel_h, "QS_METAL_MIN_U16_ATTRS") == null) {
        try msl.appendSlice(allocator,
            \\#ifndef QS_METAL_MIN_U16_ATTRS
            \\#if defined(__METAL_VERSION__)
            \\#define QS_METAL_MIN_U16_ATTRS \
            \\    , uint3 qs_tgid3 [[threadgroup_position_in_grid]] \
            \\    , ushort qs_lane [[thread_index_in_simdgroup]] \
            \\    , ushort qs_sgi [[simdgroup_index_in_threadgroup]]
            \\#define QS_METAL_MIN_U16_PASS_ATTRS , qs_tgid3, qs_lane, qs_sgi
            \\#else
            \\#define QS_METAL_MIN_U16_ATTRS
            \\#define QS_METAL_MIN_U16_PASS_ATTRS
            \\#endif
            \\#endif
            \\
        );
    }
    if (needs_mpp) {
        try msl.appendSlice(allocator, "#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400\n");
        try msl.appendSlice(allocator, mpp_metal);
        try msl.appendSlice(allocator, "\n#endif\n");
    }
    if (needs_sign_lut) {
        try msl.appendSlice(allocator, sign_lut.SIGN_LUT_HEADER);
        try msl.append(allocator, '\n');
    }
    var emitted_includes: std.ArrayList([]const u8) = .empty;
    defer emitted_includes.deinit(allocator);
    inline for (unique_headers) |hname| {
        const unit_src = findUnit(units, hname) orelse {
            std.debug.print("turbonax-fusion-gen: missing kernel header '{s}'\n", .{hname});
            return error.MissingKernelHeader;
        };
        const resolved = try resolveLocalIncludes(allocator, unit_src, units, &emitted_includes);
        defer allocator.free(resolved);
        try msl.appendSlice(allocator, resolved);
        try msl.append(allocator, '\n');
    }
    try msl.appendSlice(allocator, hdr);
    try msl.append(allocator, '\n');
    try msl.appendSlice(allocator, kbody);
    try msl.append(allocator, '\n');

    const fname = try std.fmt.allocPrint(allocator, "{s}_metal.metal", .{rid});
    defer allocator.free(fname);
    const full_path = try std.fs.path.join(allocator, &.{ out_dir, fname });
    defer allocator.free(full_path);
    try cwd.writeFile(io, .{ .sub_path = full_path, .data = msl.items });

    try zig_w.print(
        "pub const {s}_metal_fn: [:0]const u8 = \"qs_fus__{s}\";\n" ++
            "pub const {s}_metal_msl: []const u8 = @embedFile(\"{s}\");\n" ++
            "pub const {s}_metal_math_mode: qs.types.MathMode = .{s};\n",
        .{ rid, rid, rid, fname, rid, mode_name },
    );
}

noinline fn emitBmmGroup(
    allocator: std.mem.Allocator,
    io: std.Io,
    cwd: std.Io.Dir,
    out_dir: []const u8,
    zw: *std.Io.Writer,
    qs_kernel_h: []const u8,
    mpp_metal: []const u8,
    units: []const LoadedUnit,
) !void {
    inline for (bmm_graphs.GRAPHS) |entry| {
        try emitOneGraph(allocator, io, cwd, out_dir, zw, qs_kernel_h, mpp_metal, units, entry);
    }
}

noinline fn emitQmmNaxSlice(
    comptime start: usize,
    comptime end: usize,
    allocator: std.mem.Allocator,
    io: std.Io,
    cwd: std.Io.Dir,
    out_dir: []const u8,
    zw: *std.Io.Writer,
    qs_kernel_h: []const u8,
    mpp_metal: []const u8,
    units: []const LoadedUnit,
) !void {
    inline for (qmm_nax_graphs.GRAPHS[start..end]) |entry| {
        try emitOneGraph(allocator, io, cwd, out_dir, zw, qs_kernel_h, mpp_metal, units, entry);
    }
}

noinline fn emitQmmNaxGroup(
    allocator: std.mem.Allocator,
    io: std.Io,
    cwd: std.Io.Dir,
    out_dir: []const u8,
    zw: *std.Io.Writer,
    qs_kernel_h: []const u8,
    mpp_metal: []const u8,
    units: []const LoadedUnit,
) !void {
    const mid = qmm_nax_graphs.GRAPHS.len / 2;
    try emitQmmNaxSlice(0, mid, allocator, io, cwd, out_dir, zw, qs_kernel_h, mpp_metal, units);
    try emitQmmNaxSlice(mid, qmm_nax_graphs.GRAPHS.len, allocator, io, cwd, out_dir, zw, qs_kernel_h, mpp_metal, units);
}

pub fn main(init: std.process.Init) !void {
    @setEvalBranchQuota(200_000);
    const allocator = init.gpa;
    const io = init.io;
    const args = try init.minimal.args.toSlice(allocator);
    defer allocator.free(args);

    if (args.len < 5) {
        std.debug.print("usage: turbonax-fusion-gen <out_dir> <qs_kernel.h> <mpp.metal> <unit.qkh.hpp...>\n", .{});
        return error.InvalidArguments;
    }

    const out_dir = args[1];
    const qs_kernel_h_path = args[2];
    const mpp_metal_path = args[3];
    const unit_paths = args[4..];
    const cwd = std.Io.Dir.cwd();
    try cwd.createDirPath(io, out_dir);

    const qs_kernel_h = try cwd.readFileAlloc(io, qs_kernel_h_path, allocator, .limited(MAX_UNIT_BYTES));
    defer allocator.free(qs_kernel_h);
    const mpp_metal = try cwd.readFileAlloc(io, mpp_metal_path, allocator, .limited(MAX_UNIT_BYTES));
    defer allocator.free(mpp_metal);

    var units: std.ArrayList(LoadedUnit) = .empty;
    defer {
        for (units.items) |u| {
            allocator.free(u.include_name);
            allocator.free(u.content);
        }
        units.deinit(allocator);
    }

    for (unit_paths) |p| {
        const inc = try unitIncludeName(allocator, p);
        const content = try cwd.readFileAlloc(io, p, allocator, .limited(MAX_UNIT_BYTES));
        try units.append(allocator, .{ .include_name = inc, .content = content });
    }

    var zig_aw: std.Io.Writer.Allocating = .init(allocator);
    defer zig_aw.deinit();
    const zw = &zig_aw.writer;
    try zw.writeAll(
        "// SPDX-License-Identifier: Apache-2.0\n" ++
            "// AUTO-GENERATED by turbonax-fusion-gen (build-time artifact).\n" ++
            "const std = @import(\"std\");\n" ++
            "const qs = @import(\"quicksilver\");\n\n",
    );

    inline for (nax_int8_graphs.GRAPHS) |entry| {
        try emitOneGraph(allocator, io, cwd, out_dir, zw, qs_kernel_h, mpp_metal, units.items, entry);
    }
    inline for (qsa_graphs.GRAPHS) |entry| {
        try emitOneGraph(allocator, io, cwd, out_dir, zw, qs_kernel_h, mpp_metal, units.items, entry);
    }
    inline for (gdn_graphs.GRAPHS) |entry| {
        try emitOneGraph(allocator, io, cwd, out_dir, zw, qs_kernel_h, mpp_metal, units.items, entry);
    }
    inline for (hc_graphs.GRAPHS) |entry| {
        try emitOneGraph(allocator, io, cwd, out_dir, zw, qs_kernel_h, mpp_metal, units.items, entry);
    }
    inline for (dense_int8_graphs.GRAPHS) |entry| {
        try emitOneGraph(allocator, io, cwd, out_dir, zw, qs_kernel_h, mpp_metal, units.items, entry);
    }
    inline for (quant_graphs.GRAPHS) |entry| {
        try emitOneGraph(allocator, io, cwd, out_dir, zw, qs_kernel_h, mpp_metal, units.items, entry);
    }
    inline for (dflash2_graphs.GRAPHS) |entry| {
        try emitOneGraph(allocator, io, cwd, out_dir, zw, qs_kernel_h, mpp_metal, units.items, entry);
    }
    inline for (nax_bf16_graphs.GRAPHS) |entry| {
        try emitOneGraph(allocator, io, cwd, out_dir, zw, qs_kernel_h, mpp_metal, units.items, entry);
    }
    try emitBmmGroup(allocator, io, cwd, out_dir, zw, qs_kernel_h, mpp_metal, units.items);
    try emitQmmNaxGroup(allocator, io, cwd, out_dir, zw, qs_kernel_h, mpp_metal, units.items);
    inline for (attn_graphs.GRAPHS) |entry| {
        try emitOneGraph(allocator, io, cwd, out_dir, zw, qs_kernel_h, mpp_metal, units.items, entry);
    }

    try zw.writeAll(
        "\nconst GraphMathModeEntry = struct {\n" ++
            "    id: []const u8,\n" ++
            "    math_mode: qs.types.MathMode,\n" ++
            "};\n" ++
            "const GRAPH_MATH_MODES = [_]GraphMathModeEntry{\n",
    );
    @setEvalBranchQuota(100_000);
    inline for (.{
        nax_int8_graphs.GRAPHS,
        qsa_graphs.GRAPHS,
        gdn_graphs.GRAPHS,
        hc_graphs.GRAPHS,
        dense_int8_graphs.GRAPHS,
        quant_graphs.GRAPHS,
        dflash2_graphs.GRAPHS,
        nax_bf16_graphs.GRAPHS,
        bmm_graphs.GRAPHS,
        qmm_nax_graphs.GRAPHS,
        attn_graphs.GRAPHS,
    }) |group_graphs| {
        inline for (group_graphs) |entry| {
            const rid = entry.graph.single.id();
            const m = try resolveGraphMathMode(rid, entry);
            try zw.print("    .{{ .id = \"{s}\", .math_mode = .{s} }},\n", .{ rid, served_table.mathModeName(m) });
        }
    }
    try zw.writeAll(
        "};\n\n" ++
            "pub fn mathModeForGraph(id: []const u8) ?qs.types.MathMode {\n" ++
            "    for (GRAPH_MATH_MODES) |entry| {\n" ++
            "        if (std.mem.eql(u8, entry.id, id)) return entry.math_mode;\n" ++
            "    }\n" ++
            "    return null;\n" ++
            "}\n",
    );

    const zig_path = try std.fs.path.join(allocator, &.{ out_dir, "turbonax_fusion_generated.zig" });
    defer allocator.free(zig_path);
    try cwd.writeFile(io, .{ .sub_path = zig_path, .data = zig_aw.written() });
}
