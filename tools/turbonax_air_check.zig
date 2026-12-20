// SPDX-License-Identifier: Apache-2.0
//! Metal 4.0 AIR Zero-Overhead Proof Tool (`turbonax-air-check`).
//!
//! Continuously proves that TurboNAX v2's `quickgroup_fusion` KGDAG abstraction compiles
//! to byte-for-byte identical Apple Metal 4.0 AIR (LLVM IR function body + all referenced
//! function attribute groups) compared to hand-written direct core instantiations, and
//! verifies that a `+1.0f` mutant is caught by the IR diff for 3 representative kernels:
//!   1. `nax_bf16_gemm_nt_bf16_metal.metal`       (`NaxBf16MatmulCore`, Standard BF16 Dense NT)
//!   2. `nax_int8_gemm_hint8_packed_bf16_metal.metal` (`NaxMatmulCore` + `Hint8PackedTgpWeightLoader`, Fast 8-bit Dense)
//!   3. `nax_int8_gemv_i8_b256f_m1_bf16_metal.metal`  (`NaxInt8GemvCore` + `Int8TileWeightLoader`, Wave-31B Decode GEMV)
//!
//! Usage:
//!   turbonax-air-check [--require-metal4] <generated_dir> [out_ok_path]

const std = @import("std");
const builtin = @import("builtin");

const MAX_SRC_BYTES: usize = 8 * 1024 * 1024;
const MAX_IR_BYTES: usize = 16 * 1024 * 1024;
const MAX_CMD_IO_BYTES: usize = 4 * 1024 * 1024;

const MetalToolchain = struct {
    metal_bin: []u8,
    /// Optional `DEVELOPER_DIR` override when discovered outside the caller's environment.
    developer_dir: ?[]u8,

    fn deinit(self: *MetalToolchain, allocator: std.mem.Allocator) void {
        allocator.free(self.metal_bin);
        if (self.developer_dir) |d| allocator.free(d);
    }
};

const AirProof = struct {
    name: []const u8,
    filename: []const u8,
    k_marker: []const u8,
    gen_fn: []const u8,
    dir_fn: []const u8,
    direct_tail: []const u8,
    mut_needle: []const u8,
    mut_replacement: []const u8,
    file_gen: []const u8,
    file_dir: []const u8,
    file_mut: []const u8,
    ll_gen: []const u8,
    ll_dir: []const u8,
    ll_mut: []const u8,
};

const TURBONAX_AIR_PROOFS = [_]AirProof{
    // Proof 1: Standard BF16 Dense NT (`NaxBf16MatmulCore`, empty k_fold + direct BF16 store).
    .{
        .name = "nax_bf16_gemm_nt_bf16",
        .filename = "nax_bf16_gemm_nt_bf16_metal.metal",
        .k_marker = "QS_KERNEL qs_fus__nax_bf16_gemm_nt_bf16(",
        .gen_fn = "qs_fus__nax_bf16_gemm_nt_bf16",
        .dir_fn = "qs_direct__nax_bf16_gemm_nt_bf16",
        .direct_tail =
        \\struct QsDirectNaxBf16NtBinding {
        \\    typedef ::qs_gen__nax_bf16_gemm_nt_bf16__metal::Binding::Tile Tile;
        \\    typedef ::qs_hooks::NaxBf16ActLoader act_t;
        \\    typedef ::qs_hooks::Bf16DenseWeightLoader weight_t;
        \\    typedef ::QsIdentityHook k_fold_t;
        \\    typedef ::qs_hooks::NaxBf16StoreBf16 store_t;
        \\};
        \\QS_KERNEL qs_direct__nax_bf16_gemm_nt_bf16(
        \\    QS_BUF_IN(qs_bf16, qs__op_x_in, 0),
        \\    QS_BUF_IN(qs_bf16, qs__op_w_in, 1),
        \\    QS_BUF_OUT(qs_bf16, qs__op_y_out, 2),
        \\    QS_PARAM(::qs_gen__nax_bf16_gemm_nt_bf16__metal::Params, qs__params, 3)
        \\    QS_METAL_MIN_ATTRS
        \\) {
        \\    ::qs_gen__nax_bf16_gemm_nt_bf16__metal::Bindings qs__b = { qs__op_x_in, qs__op_w_in, qs__op_y_out };
        \\    QS_SHARED(qs_u8, qs__tg_smem, ::qs_cores::NaxBf16MatmulCore::template smem_bytes<QsDirectNaxBf16NtBinding>()) __attribute__((aligned(16)));
        \\    ::qs_cores::NaxBf16MatmulCore::template run<QsDirectNaxBf16NtBinding>(qs__b, qs__params, qs__tg_smem QS_METAL_MIN_PASS_ATTRS);
        \\}
        \\
        ,
        .mut_needle = "dT[i] = bfloat(cT[i]);",
        .mut_replacement = "dT[i] = bfloat(cT[i] + 1.0f);",
        .file_gen = "air_bf16_nt_gen.metal",
        .file_dir = "air_bf16_nt_dir.metal",
        .file_mut = "air_bf16_nt_mut.metal",
        .ll_gen = "air_bf16_nt_gen.ll",
        .ll_dir = "air_bf16_nt_dir.ll",
        .ll_mut = "air_bf16_nt_mut.ll",
    },
    // Proof 2: Fast 8-bit Dense Hint8 (`NaxMatmulCore` + `Hint8PackedTgpWeightLoader` + `Hint8InlineScaleFold`).
    .{
        .name = "nax_int8_gemm_hint8_packed_bf16",
        .filename = "nax_int8_gemm_hint8_packed_bf16_metal.metal",
        .k_marker = "QS_KERNEL qs_fus__nax_int8_gemm_hint8_packed_bf16(",
        .gen_fn = "qs_fus__nax_int8_gemm_hint8_packed_bf16",
        .dir_fn = "qs_direct__nax_int8_gemm_hint8_packed_bf16",
        .direct_tail =
        \\struct QsDirectNaxInt8Hint8Binding {
        \\    typedef ::qs_gen__nax_int8_gemm_hint8_packed_bf16__metal::Binding::Tile Tile;
        \\    typedef ::qs_hooks::Int8DenseActLoader act_t;
        \\    typedef ::qs_hooks::Hint8PackedTgpWeightLoader weight_t;
        \\    typedef ::qs_hooks::Hint8InlineScaleFold k_fold_t;
        \\    typedef ::qs_hooks::NaxStoreBf16 store_t;
        \\};
        \\QS_KERNEL qs_direct__nax_int8_gemm_hint8_packed_bf16(
        \\    QS_BUF_IN(qs_i8, qs__op_x_in, 0),
        \\    QS_BUF_IN(qs_i8, qs__op_w_packed, 1),
        \\    QS_BUF_IN(float, qs__op_x_s, 2),
        \\    QS_BUF_OUT(qs_bf16, qs__op_y_out, 3),
        \\    QS_PARAM(::qs_gen__nax_int8_gemm_hint8_packed_bf16__metal::Params, qs__params, 4)
        \\    QS_METAL_MIN_ATTRS
        \\) {
        \\    ::qs_gen__nax_int8_gemm_hint8_packed_bf16__metal::Bindings qs__b = { qs__op_x_in, qs__op_w_packed, qs__op_x_s, qs__op_y_out };
        \\    QS_SHARED(qs_u8, qs__tg_smem, ::qs_cores::NaxMatmulCore::template smem_bytes<QsDirectNaxInt8Hint8Binding>()) __attribute__((aligned(16)));
        \\    ::qs_cores::NaxMatmulCore::template run<QsDirectNaxInt8Hint8Binding>(qs__b, qs__params, qs__tg_smem QS_METAL_MIN_PASS_ATTRS);
        \\}
        \\
        ,
        .mut_needle = "return metal::fma(c_val, sxb[r] * swb[n], acc);",
        .mut_replacement = "return metal::fma(c_val, sxb[r] * swb[n], acc) + 1.0f;",
        .file_gen = "air_int8_hint8_gen.metal",
        .file_dir = "air_int8_hint8_dir.metal",
        .file_mut = "air_int8_hint8_mut.metal",
        .ll_gen = "air_int8_hint8_gen.ll",
        .ll_dir = "air_int8_hint8_dir.ll",
        .ll_mut = "air_int8_hint8_mut.ll",
    },
    // Proof 3: Wave-31B Decode GEMV (`NaxInt8GemvCore` + `Int8TileWeightLoader` + `W8a16B256fScaleFold`).
    .{
        .name = "nax_int8_gemv_i8_b256f_m1_bf16",
        .filename = "nax_int8_gemv_i8_b256f_m1_bf16_metal.metal",
        .k_marker = "QS_KERNEL qs_fus__nax_int8_gemv_i8_b256f_m1_bf16(",
        .gen_fn = "qs_fus__nax_int8_gemv_i8_b256f_m1_bf16",
        .dir_fn = "qs_direct__nax_int8_gemv_i8_b256f_m1_bf16",
        .direct_tail =
        \\struct QsDirectNaxInt8GemvB256fBinding {
        \\    typedef ::qs_gen__nax_int8_gemv_i8_b256f_m1_bf16__metal::Binding::Tile Tile;
        \\    typedef ::qs_hooks::Bf16DenseActLoader act_t;
        \\    typedef ::qs_hooks::Int8TileWeightLoader weight_t;
        \\    typedef ::qs_hooks::W8a16B256fScaleFold k_fold_t;
        \\    typedef ::qs_hooks::NaxStoreBf16 store_t;
        \\};
        \\QS_KERNEL qs_direct__nax_int8_gemv_i8_b256f_m1_bf16(
        \\    QS_BUF_IN(qs_bf16, qs__op_x_in, 0),
        \\    QS_BUF_IN(qs_i8, qs__op_w_q, 1),
        \\    QS_BUF_IN(float, qs__op_w_s, 2),
        \\    QS_BUF_OUT(qs_bf16, qs__op_y_out, 3),
        \\    QS_PARAM(::qs_gen__nax_int8_gemv_i8_b256f_m1_bf16__metal::Params, qs__params, 4)
        \\    QS_METAL_ATTRS
        \\) {
        \\    ::qs_gen__nax_int8_gemv_i8_b256f_m1_bf16__metal::Bindings qs__b = { qs__op_x_in, qs__op_w_q, qs__op_w_s, qs__op_y_out };
        \\    QS_SHARED(qs_u8, qs__tg_smem, ::qs_cores::NaxInt8GemvCore::template smem_bytes<QsDirectNaxInt8GemvB256fBinding>()) __attribute__((aligned(16)));
        \\    ::qs_cores::NaxInt8GemvCore::template run<QsDirectNaxInt8GemvB256fBinding>(qs__b, qs__params, qs__tg_smem QS_METAL_PASS_ATTRS);
        \\}
        \\
        ,
        .mut_needle = "y_out[(size_t)m * (size_t)N + (size_t)n] = bfloat(val);",
        .mut_replacement = "y_out[(size_t)m * (size_t)N + (size_t)n] = bfloat(val + 1.0f);",
        .file_gen = "air_int8_gemv_b256f_gen.metal",
        .file_dir = "air_int8_gemv_b256f_dir.metal",
        .file_mut = "air_int8_gemv_b256f_mut.metal",
        .ll_gen = "air_int8_gemv_b256f_gen.ll",
        .ll_dir = "air_int8_gemv_b256f_dir.ll",
        .ll_mut = "air_int8_gemv_b256f_mut.ll",
    },
};

fn isAsciiDigit(ch: u8) bool {
    return ch >= '0' and ch <= '9';
}

/// Replace `#<digits>` attribute tokens only on numeric token boundaries so `#1` never
/// corrupts `#10`.
fn replaceAttrTokenOwned(
    allocator: std.mem.Allocator,
    input: []const u8,
    old_attr: []const u8,
    new_attr: []const u8,
) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(allocator);
    var pos: usize = 0;
    while (std.mem.indexOfPos(u8, input, pos, old_attr)) |hit| {
        const after = hit + old_attr.len;
        const boundary_ok = (after == input.len) or !isAsciiDigit(input[after]);
        if (boundary_ok) {
            try out.appendSlice(allocator, input[pos..hit]);
            try out.appendSlice(allocator, new_attr);
            pos = after;
        } else {
            try out.appendSlice(allocator, input[pos .. hit + 1]);
            pos = hit + 1;
        }
    }
    try out.appendSlice(allocator, input[pos..]);
    return out.toOwnedSlice(allocator);
}

/// Extract the Metal AIR (LLVM IR) function definition `define ... @<fn_name>(...) ... #K { ... }`
/// PLUS every `attributes #K = { ... }` group referenced on the function header line, normalizing
/// only the function symbol (`@<fn_name>` -> `@__NORM_FN__`, `@_ZZ<len><fn_name>` -> `@_ZZ__NORM_FN__`)
/// and attribute-group numbers (`#K` -> `#__ATTR_0__`, ...).
/// Matches Quicksilver's proven `zero_overhead_check.zig` comparison method verbatim: all instructions,
/// types, barriers, tensor ops, and attribute bodies stay intact.
fn extractNormalizedFnAndAttrsIr(
    allocator: std.mem.Allocator,
    ir_text: []const u8,
    fn_name: []const u8,
) ![]u8 {
    const needle = try std.fmt.allocPrint(allocator, "@{s}(", .{fn_name});
    defer allocator.free(needle);

    var pos: usize = 0;
    var fn_start: ?usize = null;
    var header_end: usize = 0;
    while (std.mem.indexOfPos(u8, ir_text, pos, "define ")) |dpos| {
        const line_end = std.mem.indexOfScalarPos(u8, ir_text, dpos, '\n') orelse ir_text.len;
        if (std.mem.indexOf(u8, ir_text[dpos..line_end], needle) != null) {
            fn_start = dpos;
            header_end = line_end;
            break;
        }
        pos = line_end;
    }
    const start = fn_start orelse {
        if (!builtin.is_test) {
            std.debug.print("[turbonax-air-check] missing AIR definition for @{s}\n", .{fn_name});
        }
        return error.MissingFunctionInIr;
    };
    const end_marker = std.mem.indexOfPos(u8, ir_text, start, "\n}\n") orelse
        return error.MalformedFunctionInIr;
    const raw_fn = ir_text[start .. end_marker + 3];
    const header_line = ir_text[start..header_end];

    // Collect every `#<digits>` attribute group referenced on the function header line.
    var attr_ids: [8][]const u8 = undefined;
    var attr_count: usize = 0;
    var scan: usize = 0;
    while (std.mem.indexOfScalarPos(u8, header_line, scan, '#')) |hpos| {
        var j = hpos + 1;
        while (j < header_line.len and isAsciiDigit(header_line[j])) : (j += 1) {}
        if (j > hpos + 1 and attr_count < attr_ids.len) {
            attr_ids[attr_count] = header_line[hpos..j];
            attr_count += 1;
        }
        scan = j;
    }

    const sym_pat = try std.fmt.allocPrint(allocator, "@{s}", .{fn_name});
    defer allocator.free(sym_pat);
    var norm_fn = try std.mem.replaceOwned(u8, allocator, raw_fn, sym_pat, "@__NORM_FN__");
    defer allocator.free(norm_fn);

    // Normalize C++ mangled function-local static/threadgroup symbol prefixes (`@_ZZ<len><fn_name>`).
    const local_pat = try std.fmt.allocPrint(allocator, "@_ZZ{d}{s}", .{ fn_name.len, fn_name });
    defer allocator.free(local_pat);
    if (std.mem.indexOf(u8, norm_fn, local_pat) != null) {
        const next_local = try std.mem.replaceOwned(u8, allocator, norm_fn, local_pat, "@_ZZ__NORM_FN__");
        allocator.free(norm_fn);
        norm_fn = next_local;
    }

    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(allocator);

    var attr_lines: std.ArrayList(u8) = .empty;
    defer attr_lines.deinit(allocator);
    for (attr_ids[0..attr_count], 0..) |aid, idx| {
        const norm_id = try std.fmt.allocPrint(allocator, "#__ATTR_{d}__", .{idx});
        defer allocator.free(norm_id);

        const next_fn = try replaceAttrTokenOwned(allocator, norm_fn, aid, norm_id);
        allocator.free(norm_fn);
        norm_fn = next_fn;

        const attr_prefix = try std.fmt.allocPrint(allocator, "attributes {s} = ", .{aid});
        defer allocator.free(attr_prefix);
        if (std.mem.indexOf(u8, ir_text, attr_prefix)) |apos| {
            const aline_end = std.mem.indexOfScalarPos(u8, ir_text, apos, '\n') orelse ir_text.len;
            const body = ir_text[apos + attr_prefix.len .. aline_end];
            try attr_lines.appendSlice(allocator, "attributes ");
            try attr_lines.appendSlice(allocator, norm_id);
            try attr_lines.appendSlice(allocator, " = ");
            try attr_lines.appendSlice(allocator, body);
            try attr_lines.append(allocator, '\n');
        }
    }

    try out.appendSlice(allocator, norm_fn);
    try out.appendSlice(allocator, attr_lines.items);
    return out.toOwnedSlice(allocator);
}

fn printFirstDiffLine(ir_gen: []const u8, ir_direct: []const u8) void {
    var it_g = std.mem.splitScalar(u8, ir_gen, '\n');
    var it_d = std.mem.splitScalar(u8, ir_direct, '\n');
    var line_no: usize = 1;
    while (true) : (line_no += 1) {
        const lg = it_g.next();
        const ld = it_d.next();
        if (lg == null and ld == null) break;
        if (lg == null or ld == null or !std.mem.eql(u8, lg.?, ld.?)) {
            std.debug.print(
                "  first diff at line {d}:\n  - dag:    {s}\n  + direct: {s}\n",
                .{ line_no, lg orelse "<EOF>", ld orelse "<EOF>" },
            );
            return;
        }
    }
}

fn checkMutantDiffers(label: []const u8, ir_gen: []const u8, ir_mutant: []const u8) !void {
    if (std.mem.eql(u8, ir_gen, ir_mutant)) {
        if (!builtin.is_test) {
            std.debug.print(
                "[turbonax-air-check] FAIL ({s}): +1.0f mutant produced identical Metal 4.0 AIR (diff did not catch it)!\n",
                .{label},
            );
        }
        return error.MutantSurvived;
    }
}

fn checkPairAndMutant(
    label: []const u8,
    ir_gen: []const u8,
    ir_direct: []const u8,
    ir_mutant: []const u8,
) !void {
    if (!std.mem.eql(u8, ir_gen, ir_direct)) {
        if (!builtin.is_test) {
            std.debug.print(
                "[turbonax-air-check] FAIL ({s}): generated Metal 4.0 AIR differs from direct kernel ({d} vs {d} bytes)!\n",
                .{ label, ir_gen.len, ir_direct.len },
            );
            printFirstDiffLine(ir_gen, ir_direct);
        }
        return error.DagOverheadDetected;
    }
    try checkMutantDiffers(label, ir_gen, ir_mutant);
    if (!builtin.is_test) {
        std.debug.print(
            "[turbonax-air-check] PASS ({s}): dag == direct ({d} bytes), +1.0f mutant caught ({d} bytes)\n",
            .{ label, ir_gen.len, ir_mutant.len },
        );
    }
}

fn compileMetal4TextAir(
    allocator: std.mem.Allocator,
    io: std.Io,
    tc: MetalToolchain,
    src_path: []const u8,
    out_ll_path: []const u8,
    quiet_on_error: bool,
) !void {
    var env_assign: ?[]u8 = null;
    defer if (env_assign) |e| allocator.free(e);

    var argv: std.ArrayList([]const u8) = .empty;
    defer argv.deinit(allocator);

    if (tc.developer_dir) |dev_dir| {
        env_assign = try std.fmt.allocPrint(allocator, "DEVELOPER_DIR={s}", .{dev_dir});
        try argv.appendSlice(allocator, &.{ "/usr/bin/env", env_assign.? });
    }
    try argv.appendSlice(allocator, &.{
        "/usr/bin/xcrun",
        "-sdk",
        "macosx",
        "metal",
        "-std=metal4.0",
        "-O2",
        "-fmetal-math-mode=fast",
        "-S",
        "-emit-llvm",
        src_path,
        "-o",
        out_ll_path,
    });

    const res = std.process.run(allocator, io, .{
        .argv = argv.items,
        .stdout_limit = .limited(MAX_CMD_IO_BYTES),
        .stderr_limit = .limited(MAX_CMD_IO_BYTES),
    }) catch |err| {
        if (!quiet_on_error) {
            std.debug.print("[turbonax-air-check] failed to spawn metal compiler '{s}': {s}\n", .{ tc.metal_bin, @errorName(err) });
        }
        return error.MetalCompileFailed;
    };
    defer allocator.free(res.stdout);
    defer allocator.free(res.stderr);

    switch (res.term) {
        .exited => |code| if (code != 0) {
            if (!quiet_on_error) {
                std.debug.print(
                    "[turbonax-air-check] metal4.0 compile failed (rc={d}) for {s}:\n{s}\n",
                    .{ code, src_path, res.stderr },
                );
            }
            return error.MetalCompileFailed;
        },
        else => {
            if (!quiet_on_error) {
                std.debug.print("[turbonax-air-check] metal4.0 compile terminated abnormally for {s}\n", .{src_path});
            }
            return error.MetalCompileFailed;
        },
    }
}

fn findMetalViaXcrun(
    allocator: std.mem.Allocator,
    io: std.Io,
    dev_dir_override: ?[]const u8,
) !?[]u8 {
    var env_assign: ?[]u8 = null;
    defer if (env_assign) |e| allocator.free(e);

    var argv: std.ArrayList([]const u8) = .empty;
    defer argv.deinit(allocator);

    if (dev_dir_override) |dev_dir| {
        env_assign = try std.fmt.allocPrint(allocator, "DEVELOPER_DIR={s}", .{dev_dir});
        try argv.appendSlice(allocator, &.{ "/usr/bin/env", env_assign.?, "/usr/bin/xcrun", "-sdk", "macosx", "--find", "metal" });
    } else {
        try argv.appendSlice(allocator, &.{ "/usr/bin/xcrun", "-sdk", "macosx", "--find", "metal" });
    }

    const res = std.process.run(allocator, io, .{
        .argv = argv.items,
        .stdout_limit = .limited(8192),
        .stderr_limit = .limited(64 * 1024),
    }) catch return null;
    defer allocator.free(res.stdout);
    defer allocator.free(res.stderr);

    if (res.term != .exited or res.term.exited != 0) return null;
    const trimmed = std.mem.trim(u8, res.stdout, " \t\r\n");
    if (trimmed.len == 0) return null;
    return try allocator.dupe(u8, trimmed);
}

fn probeMetal4Toolchain(
    allocator: std.mem.Allocator,
    io: std.Io,
    cwd: std.Io.Dir,
    work_dir: []const u8,
    tc: MetalToolchain,
) !bool {
    const probe_src =
        \\#include <metal_stdlib>
        \\#include <metal_tensor>
        \\#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
        \\using namespace metal;
        \\kernel void _turbonax_metal4_probe(device float* out [[buffer(0)]]) {
        \\    out[0] = 1.0f;
        \\}
        \\
    ;
    const probe_path = try std.fs.path.join(allocator, &.{ work_dir, "air_metal4_probe.metal" });
    defer allocator.free(probe_path);
    const probe_ll = try std.fs.path.join(allocator, &.{ work_dir, "air_metal4_probe.ll" });
    defer allocator.free(probe_ll);

    try cwd.writeFile(io, .{ .sub_path = probe_path, .data = probe_src });
    compileMetal4TextAir(allocator, io, tc, probe_path, probe_ll, true) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        else => return false,
    };
    return true;
}

/// Discover an Apple Metal 4.0 compiler (`metal -std=metal4.0 -S -emit-llvm`):
///   1. If `DEVELOPER_DIR` is set in the environment, resolve strictly via that `DEVELOPER_DIR`.
///   2. Otherwise, try the default `xcrun -sdk macosx --find metal`.
///   3. If the default toolchain lacks Metal 4.0 (e.g. `xcode-select` points to CommandLineTools),
///      probe `/Applications/Xcode*.app/Contents/Developer` (newest first).
fn discoverMetal4Toolchain(
    allocator: std.mem.Allocator,
    io: std.Io,
    cwd: std.Io.Dir,
    work_dir: []const u8,
    env_dev_dir: ?[]const u8,
) !?MetalToolchain {
    if (env_dev_dir) |dev_dir| {
        if (dev_dir.len > 0) {
            if (try findMetalViaXcrun(allocator, io, dev_dir)) |metal_bin| {
                var tc: MetalToolchain = .{
                    .metal_bin = metal_bin,
                    .developer_dir = try allocator.dupe(u8, dev_dir),
                };
                if (try probeMetal4Toolchain(allocator, io, cwd, work_dir, tc)) {
                    return tc;
                }
                tc.deinit(allocator);
            }
            return null;
        }
    }

    // Try default `xcrun -sdk macosx --find metal`.
    if (try findMetalViaXcrun(allocator, io, null)) |metal_bin| {
        var tc: MetalToolchain = .{ .metal_bin = metal_bin, .developer_dir = null };
        if (try probeMetal4Toolchain(allocator, io, cwd, work_dir, tc)) {
            return tc;
        }
        tc.deinit(allocator);
    }

    // Fallback: discover Xcode bundles under /Applications/Xcode*.app/Contents/Developer.
    const scan = std.process.run(allocator, io, .{
        .argv = &.{
            "/bin/sh",
            "-c",
            "for d in /Applications/Xcode*.app/Contents/Developer; do [ -d \"$d\" ] && printf '%s\\n' \"$d\"; done | LC_ALL=C sort -r",
        },
        .stdout_limit = .limited(64 * 1024),
        .stderr_limit = .limited(64 * 1024),
    }) catch return null;
    defer allocator.free(scan.stdout);
    defer allocator.free(scan.stderr);

    if (scan.term != .exited or scan.term.exited != 0) return null;
    var lines = std.mem.splitScalar(u8, scan.stdout, '\n');
    while (lines.next()) |raw_line| {
        const cand = std.mem.trim(u8, raw_line, " \t\r");
        if (cand.len == 0) continue;
        if (try findMetalViaXcrun(allocator, io, cand)) |metal_bin| {
            const owned_dev = try allocator.dupe(u8, cand);
            var tc: MetalToolchain = .{ .metal_bin = metal_bin, .developer_dir = owned_dev };
            if (try probeMetal4Toolchain(allocator, io, cwd, work_dir, tc)) {
                return tc;
            }
            tc.deinit(allocator);
        }
    }
    return null;
}

fn runProof(
    allocator: std.mem.Allocator,
    io: std.Io,
    cwd: std.Io.Dir,
    tc: MetalToolchain,
    generated_dir: []const u8,
    work_dir: []const u8,
    proof: AirProof,
) !void {
    const src_path = try std.fs.path.join(allocator, &.{ generated_dir, proof.filename });
    defer allocator.free(src_path);

    const src = cwd.readFileAlloc(io, src_path, allocator, .limited(MAX_SRC_BYTES)) catch |err| {
        std.debug.print(
            "[turbonax-air-check] FAIL ({s}): cannot read generated shader '{s}': {s}\n",
            .{ proof.name, src_path, @errorName(err) },
        );
        return err;
    };
    defer allocator.free(src);

    const k_pos = std.mem.indexOf(u8, src, proof.k_marker) orelse {
        std.debug.print(
            "[turbonax-air-check] FAIL ({s}): missing generated kernel marker '{s}' in {s}\n",
            .{ proof.name, proof.k_marker, src_path },
        );
        return error.MissingGeneratedKernelMarker;
    };
    const dir_src = try std.mem.concat(allocator, u8, &.{ src[0..k_pos], proof.direct_tail });
    defer allocator.free(dir_src);

    if (std.mem.indexOf(u8, src, proof.mut_needle) == null) {
        std.debug.print(
            "[turbonax-air-check] FAIL ({s}): missing +1.0f mutant anchor '{s}' in {s}\n",
            .{ proof.name, proof.mut_needle, src_path },
        );
        return error.MissingMutantAnchor;
    }
    const mut_src = try std.mem.replaceOwned(u8, allocator, src, proof.mut_needle, proof.mut_replacement);
    defer allocator.free(mut_src);

    const p_gen = try std.fs.path.join(allocator, &.{ work_dir, proof.file_gen });
    defer allocator.free(p_gen);
    const p_dir = try std.fs.path.join(allocator, &.{ work_dir, proof.file_dir });
    defer allocator.free(p_dir);
    const p_mut = try std.fs.path.join(allocator, &.{ work_dir, proof.file_mut });
    defer allocator.free(p_mut);

    try cwd.writeFile(io, .{ .sub_path = p_gen, .data = src });
    try cwd.writeFile(io, .{ .sub_path = p_dir, .data = dir_src });
    try cwd.writeFile(io, .{ .sub_path = p_mut, .data = mut_src });

    const ll_gen = try std.fs.path.join(allocator, &.{ work_dir, proof.ll_gen });
    defer allocator.free(ll_gen);
    const ll_dir = try std.fs.path.join(allocator, &.{ work_dir, proof.ll_dir });
    defer allocator.free(ll_dir);
    const ll_mut = try std.fs.path.join(allocator, &.{ work_dir, proof.ll_mut });
    defer allocator.free(ll_mut);

    try compileMetal4TextAir(allocator, io, tc, p_gen, ll_gen, false);
    try compileMetal4TextAir(allocator, io, tc, p_dir, ll_dir, false);
    try compileMetal4TextAir(allocator, io, tc, p_mut, ll_mut, false);

    const ir_g = try cwd.readFileAlloc(io, ll_gen, allocator, .limited(MAX_IR_BYTES));
    defer allocator.free(ir_g);
    const ir_d = try cwd.readFileAlloc(io, ll_dir, allocator, .limited(MAX_IR_BYTES));
    defer allocator.free(ir_d);
    const ir_m = try cwd.readFileAlloc(io, ll_mut, allocator, .limited(MAX_IR_BYTES));
    defer allocator.free(ir_m);

    const ng = try extractNormalizedFnAndAttrsIr(allocator, ir_g, proof.gen_fn);
    defer allocator.free(ng);
    const nd = try extractNormalizedFnAndAttrsIr(allocator, ir_d, proof.dir_fn);
    defer allocator.free(nd);
    const nm = try extractNormalizedFnAndAttrsIr(allocator, ir_m, proof.gen_fn);
    defer allocator.free(nm);

    try checkPairAndMutant(proof.name, ng, nd, nm);
}

pub fn main(init: std.process.Init) !void {
    const allocator = init.gpa;
    const io = init.io;
    const args = try init.minimal.args.toSlice(allocator);
    defer allocator.free(args);

    var require_metal4 = false;
    var generated_dir: ?[]const u8 = null;
    var out_ok_path: ?[]const u8 = null;

    for (args[1..]) |arg| {
        if (std.mem.eql(u8, arg, "--require-metal4")) {
            require_metal4 = true;
        } else if (std.mem.startsWith(u8, arg, "-")) {
            std.debug.print("usage: turbonax-air-check [--require-metal4] <generated_dir> [out_ok_path]\n", .{});
            std.process.exit(2);
        } else if (generated_dir == null) {
            generated_dir = arg;
        } else if (out_ok_path == null) {
            out_ok_path = arg;
        } else {
            std.debug.print("usage: turbonax-air-check [--require-metal4] <generated_dir> [out_ok_path]\n", .{});
            std.process.exit(2);
        }
    }

    const gen_dir = generated_dir orelse {
        std.debug.print("usage: turbonax-air-check [--require-metal4] <generated_dir> [out_ok_path]\n", .{});
        std.process.exit(2);
    };

    const cwd = std.Io.Dir.cwd();
    const tmp_root = init.environ_map.get("TMPDIR") orelse "/tmp";
    const owned_work_dir: ?[]u8 = if (out_ok_path == null)
        try std.fs.path.join(allocator, &.{ tmp_root, "turbonax-air-check" })
    else
        null;
    defer if (owned_work_dir) |d| allocator.free(d);

    const work_dir: []const u8 = if (out_ok_path) |ok_p|
        (std.fs.path.dirname(ok_p) orelse ".")
    else
        owned_work_dir.?;
    try cwd.createDirPath(io, work_dir);

    const ci_val = init.environ_map.get("CI");
    const in_ci = (ci_val != null and ci_val.?.len > 0);

    if (builtin.os.tag != .macos) {
        if (require_metal4) {
            std.debug.print("[turbonax-air-check] FAIL (metal4-air): --require-metal4 set on non-macOS host\n", .{});
            return error.Metal4ToolchainUnavailable;
        }
        std.debug.print("[turbonax-air-check] SKIP (metal4-air): non-macOS host\n", .{});
        if (out_ok_path) |ok_p| {
            try cwd.writeFile(io, .{ .sub_path = ok_p, .data = "skip-non-macos\n" });
        }
        return;
    }

    const env_dev_dir = init.environ_map.get("DEVELOPER_DIR");
    var maybe_tc = try discoverMetal4Toolchain(allocator, io, cwd, work_dir, env_dev_dir);
    if (maybe_tc == null) {
        if (in_ci or require_metal4) {
            std.debug.print(
                "[turbonax-air-check] FAIL (metal4-air): Metal 4.0 toolchain unavailable (DEVELOPER_DIR='{s}')\n",
                .{env_dev_dir orelse ""},
            );
            return error.Metal4ToolchainUnavailable;
        }
        std.debug.print(
            "[turbonax-air-check] SKIP (metal4-air): Metal 4.0 toolchain unavailable outside CI (set DEVELOPER_DIR or pass --require-metal4)\n",
            .{},
        );
        if (out_ok_path) |ok_p| {
            try cwd.writeFile(io, .{ .sub_path = ok_p, .data = "skip-no-metal4\n" });
        }
        return;
    }
    defer maybe_tc.?.deinit(allocator);
    const tc = maybe_tc.?;

    for (TURBONAX_AIR_PROOFS) |proof| {
        try runProof(allocator, io, cwd, tc, gen_dir, work_dir, proof);
    }

    if (out_ok_path) |ok_p| {
        try cwd.writeFile(io, .{ .sub_path = ok_p, .data = "ok\n" });
    }
}

test "turbonax-air-check: normalizer strips only function symbol and attribute numbering" {
    const a = std.testing.allocator;
    const ir_a =
        \\; ModuleID = 'air_gen.metal'
        \\define void @qs_fus__demo(ptr addrspace(1) %x) #0 {
        \\  %p = getelementptr [16 x i8], ptr addrspace(3) @qs_fus__demo.qs__tg_smem, i32 0, i32 0
        \\  call void @helper() #10
        \\  ret void
        \\}
        \\attributes #0 = { nounwind "air-max-device-buffers"="8" }
        \\attributes #10 = { convergent }
        \\
    ;
    const ir_b =
        \\; ModuleID = 'air_dir.metal'
        \\define void @qs_direct__demo(ptr addrspace(1) %x) #1 {
        \\  %p = getelementptr [16 x i8], ptr addrspace(3) @qs_direct__demo.qs__tg_smem, i32 0, i32 0
        \\  call void @helper() #10
        \\  ret void
        \\}
        \\attributes #1 = { nounwind "air-max-device-buffers"="8" }
        \\attributes #10 = { convergent }
        \\
    ;
    const na = try extractNormalizedFnAndAttrsIr(a, ir_a, "qs_fus__demo");
    defer a.free(na);
    const nb = try extractNormalizedFnAndAttrsIr(a, ir_b, "qs_direct__demo");
    defer a.free(nb);
    try std.testing.expectEqualStrings(na, nb);
    try std.testing.expect(std.mem.indexOf(u8, na, "call void @helper() #10") != null);
}

test "turbonax-air-check: mutant detector catches identical AIR and detects overhead" {
    const base_ir = "define void @__NORM_FN__() #__ATTR_0__ {\n  ret void\n}\n";
    const diff_ir = "define void @__NORM_FN__() #__ATTR_0__ {\n  %1 = fadd float 0.0, 1.0\n  ret void\n}\n";

    try std.testing.expectError(error.MutantSurvived, checkMutantDiffers("unit-eq", base_ir, base_ir));
    try std.testing.expectError(error.MutantSurvived, checkPairAndMutant("unit-eq-pair", base_ir, base_ir, base_ir));
    try std.testing.expectError(error.DagOverheadDetected, checkPairAndMutant("unit-overhead", base_ir, diff_ir, diff_ir));

    try checkMutantDiffers("unit-diff", base_ir, diff_ir);
    try checkPairAndMutant("unit-ok", base_ir, base_ir, diff_ir);
}
