// SPDX-License-Identifier: Apache-2.0
//! Build-time DAG -> Metal 4.0 device shader & Zig bundle generator (`turbonax-fusion-gen`).
//!
//! Imports Quicksilver's `quickgroup_fusion` DAG compiler directly (zero fork, zero MLX)
//! and emits self-contained Metal 4.0 `.metal` shaders plus `turbonax_fusion_generated.zig`
//! for every composable TurboNAX v2 kernel group (`nax_bf16`, `nax_int8`, and upcoming groups).

const std = @import("std");
const fusion = @import("quickgroup_fusion");
const nax_bf16_graphs = @import("nax_bf16_graphs");
const nax_int8_graphs = @import("nax_int8_graphs");
const attn_graphs = @import("attn_graphs");
const qwen4_graphs = @import("qwen4_graphs");

const c = fusion.contract;
const tree = fusion.tree;
const params = fusion.params;
const codegen = fusion.codegen;

const MAX_UNIT_BYTES = 8 * 1024 * 1024;

const LoadedUnit = struct {
    include_name: []u8,
    content: []u8,
};

fn unitIncludeName(allocator: std.mem.Allocator, raw_path: []const u8) ![]u8 {
    // Normalize `.../groups/<group>/kernels/<rel>` -> `<group>/<rel>`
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

fn stripSystemMetalIncludes(allocator: std.mem.Allocator, src: []const u8) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(allocator);
    var it = std.mem.splitScalar(u8, src, '\n');
    while (it.next()) |line| {
        const trimmed = std.mem.trim(u8, line, " \t\r");
        if (std.mem.startsWith(u8, trimmed, "#include \"")) continue;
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
    // If upstream quickgroup_fusion already emitted TRANSPOSE_B, return unmodified.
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
    try w.writeAll(hdr[insert_at..]);
    return aw.toOwnedSlice();
}

fn findUnit(units: []const LoadedUnit, include_name: []const u8) ?[]const u8 {
    for (units) |u| {
        if (std.mem.eql(u8, u.include_name, include_name)) return u.content;
    }
    return null;
}

fn emitOneGraph(
    allocator: std.mem.Allocator,
    io: std.Io,
    cwd: std.Io.Dir,
    out_dir: []const u8,
    zig_w: *std.Io.Writer,
    qs_kernel_h: []const u8,
    extra_preamble: []const u8,
    units: []const LoadedUnit,
    comptime root: tree.Root,
    comptime bf16_layout: ?nax_bf16_graphs.Bf16TileLayout,
    comptime gemv_tile: ?nax_int8_graphs.GemvTileSpec,
    comptime math_mode_ident: []const u8,
) !void {
    const abi = comptime blk: {
        @setEvalBranchQuota(200_000);
        break :blk params.deriveRootAbiLayout(root, .metal);
    };
    const hdr_raw = try codegen.emitRootHeaderBody(allocator, root, abi, .fast_lossless, .metal);
    defer allocator.free(hdr_raw);
    const hdr = if (bf16_layout) |lay|
        try injectBf16TileLayout(allocator, hdr_raw, lay)
    else if (gemv_tile) |gt|
        try injectGemvTile(allocator, hdr_raw, gt)
    else
        try allocator.dupe(u8, hdr_raw);
    defer allocator.free(hdr);

    const kbody_raw = try codegen.emitDeviceKernelBody(allocator, root, abi, .fast_lossless, .metal);
    defer allocator.free(kbody_raw);
    const kbody = if (gemv_tile != null) blk_kb: {
        const rid_local = root.id();
        const kbody_min = try std.mem.replaceOwned(u8, allocator, kbody_raw, "QS_METAL_ATTRS", "QS_METAL_MIN_ATTRS");
        defer allocator.free(kbody_min);
        const needle = try std.fmt.allocPrint(
            allocator,
            "    ::qs_cores::NaxInt8GemvCore::template run<::qs_gen__{s}__metal::Binding>(qs__b, qs__params QS_METAL_PASS_ATTRS);\n",
            .{rid_local},
        );
        defer allocator.free(needle);
        const repl = try std.fmt.allocPrint(
            allocator,
            "    QS_SHARED(qs_u8, qs__tg_smem, ::qs_cores::NaxInt8GemvCore::template smem_bytes<::qs_gen__{s}__metal::Binding>()) __attribute__((aligned(16)));\n" ++
                "    ::qs_cores::NaxInt8GemvCore::template run<::qs_gen__{s}__metal::Binding>(qs__b, qs__params, qs__tg_smem QS_METAL_MIN_PASS_ATTRS);\n",
            .{ rid_local, rid_local },
        );
        defer allocator.free(repl);
        break :blk_kb try std.mem.replaceOwned(u8, allocator, kbody_min, needle, repl);
    } else try allocator.dupe(u8, kbody_raw);
    defer allocator.free(kbody);

    const unique_headers = comptime blk: {
        var hdrs: [24][]const u8 = undefined;
        var count: usize = 0;
        const Helper = struct {
            fn add(arr: *[24][]const u8, n: *usize, h: []const u8) void {
                for (arr[0..n.*]) |existing| {
                    if (std.mem.eql(u8, existing, h)) return;
                }
                arr[n.*] = h;
                n.* += 1;
            }
            fn addNode(arr: *[24][]const u8, n: *usize, node: *const tree.KernelNode) void {
                if (node.prologue) |p| addNode(arr, n, p);
                add(arr, n, node.contract.cpp_header);
                if (node.epilogue) |e| addNode(arr, n, e);
            }
        };
        Helper.add(&hdrs, &count, root.contract().cpp_header);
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
            .map => |mp| {
                Helper.addNode(&hdrs, &count, mp.slots.in);
                Helper.addNode(&hdrs, &count, mp.slots.store);
            },
            .rope => |rp| {
                if (rp.slots.epilogue) |n| Helper.addNode(&hdrs, &count, n);
            },
        }
        var out: [count][]const u8 = undefined;
        @memcpy(&out, hdrs[0..count]);
        break :blk out;
    };

    var msl: std.ArrayList(u8) = .empty;
    defer msl.deinit(allocator);
    try msl.appendSlice(allocator, "// SPDX-License-Identifier: Apache-2.0\n");
    try msl.appendSlice(allocator, "// AUTO-GENERATED TurboNAX v2 Metal 4.0 fused kernel unit.\n");
    if (std.mem.eql(u8, math_mode_ident, "fast")) {
        try msl.appendSlice(allocator, "#define QS_FAST_MATH 1\n");
    }
    try msl.appendSlice(allocator, qs_kernel_h);
    try msl.append(allocator, '\n');
    if (std.mem.indexOf(u8, qs_kernel_h, "qs_hint4_lut_g16") != null) {
        try msl.appendSlice(allocator, "#define QS_HINT4_LUT_G16_DEFINED 1\n#define QS_HINT4_LUT_G32_DEFINED 1\n#define QS_MXFP4_E2M1_X2_I8_DEFINED 1\n#define QS_MXFP4_BYTE_TO_I8X2_DEFINED 1\n");
    }
    if (extra_preamble.len > 0) {
        try msl.appendSlice(allocator, extra_preamble);
        try msl.append(allocator, '\n');
    }
    inline for (unique_headers) |hname| {
        const unit_src = findUnit(units, hname) orelse {
            std.debug.print("turbonax-fusion-gen: missing kernel header '{s}'\n", .{hname});
            return error.MissingKernelHeader;
        };
        const stripped = try stripSystemMetalIncludes(allocator, unit_src);
        defer allocator.free(stripped);
        try msl.appendSlice(allocator, stripped);
        try msl.append(allocator, '\n');
    }
    try msl.appendSlice(allocator, hdr);
    try msl.append(allocator, '\n');
    try msl.appendSlice(allocator, kbody);
    try msl.append(allocator, '\n');

    const rid = root.id();
    const fname = try std.fmt.allocPrint(allocator, "{s}_metal.metal", .{rid});
    defer allocator.free(fname);
    const full_path = try std.fs.path.join(allocator, &.{ out_dir, fname });
    defer allocator.free(full_path);
    try cwd.writeFile(io, .{ .sub_path = full_path, .data = msl.items });

    try zig_w.print(
        "pub const {s}_metal_fn: [:0]const u8 = \"qs_fus__{s}\";\n" ++
            "pub const {s}_metal_msl: []const u8 = @embedFile(\"{s}\");\n" ++
            "pub const {s}_metal_math_mode: qs.types.MathMode = .{s};\n",
        .{ rid, rid, rid, fname, rid, math_mode_ident },
    );
}

pub fn main(init: std.process.Init) !void {
    const allocator = init.gpa;
    const io = init.io;
    const args = try init.minimal.args.toSlice(allocator);
    defer allocator.free(args);

    if (args.len < 4) {
        std.debug.print("usage: turbonax-fusion-gen <out_dir> <qs_kernel.h> <unit.qkh.hpp...>\n", .{});
        return error.InvalidArguments;
    }

    const out_dir = args[1];
    const qs_kernel_h_path = args[2];
    const unit_paths = args[3..];
    const cwd = std.Io.Dir.cwd();
    try cwd.createDirPath(io, out_dir);

    const qs_kernel_h = try cwd.readFileAlloc(io, qs_kernel_h_path, allocator, .limited(MAX_UNIT_BYTES));
    defer allocator.free(qs_kernel_h);

    var units: std.ArrayList(LoadedUnit) = .empty;
    defer {
        for (units.items) |u| {
            allocator.free(u.include_name);
            allocator.free(u.content);
        }
        units.deinit(allocator);
    }

    var extra_luts: []const u8 = "";
    for (unit_paths) |p| {
        const inc = try unitIncludeName(allocator, p);
        const content = try cwd.readFileAlloc(io, p, allocator, .limited(MAX_UNIT_BYTES));
        if (std.mem.eql(u8, inc, "nax_int8/nax_int8_luts.qkh.hpp")) {
            extra_luts = content;
        }
        try units.append(allocator, .{ .include_name = inc, .content = content });
    }

    var zig_aw: std.Io.Writer.Allocating = .init(allocator);
    defer zig_aw.deinit();
    const zw = &zig_aw.writer;
    try zw.writeAll(
        "// SPDX-License-Identifier: Apache-2.0\n" ++
            "// AUTO-GENERATED by turbonax-fusion-gen (build-time artifact).\n" ++
            "const qs = @import(\"quicksilver\");\n\n",
    );

    inline for (nax_bf16_graphs.GRAPHS) |entry| {
        try emitOneGraph(
            allocator,
            io,
            cwd,
            out_dir,
            zw,
            qs_kernel_h,
            extra_luts,
            units.items,
            entry.graph.single,
            entry.layout,
            null,
            entry.math_mode,
        );
    }

    inline for (nax_int8_graphs.GRAPHS) |entry| {
        try emitOneGraph(
            allocator,
            io,
            cwd,
            out_dir,
            zw,
            qs_kernel_h,
            extra_luts,
            units.items,
            entry.graph.single,
            null,
            entry.gemv_tile,
            entry.math_mode,
        );
    }

    inline for (attn_graphs.GRAPHS) |entry| {
        try emitOneGraph(
            allocator,
            io,
            cwd,
            out_dir,
            zw,
            qs_kernel_h,
            extra_luts,
            units.items,
            entry.graph.single,
            null,
            null,
            entry.math_mode,
        );
    }

    inline for (qwen4_graphs.GRAPHS) |entry| {
        try emitOneGraph(
            allocator,
            io,
            cwd,
            out_dir,
            zw,
            qs_kernel_h,
            extra_luts,
            units.items,
            entry.graph.single,
            null,
            null,
            entry.math_mode,
        );
    }

    const zig_path = try std.fs.path.join(allocator, &.{ out_dir, "turbonax_fusion_generated.zig" });
    defer allocator.free(zig_path);
    try cwd.writeFile(io, .{ .sub_path = zig_path, .data = zig_aw.written() });
}
