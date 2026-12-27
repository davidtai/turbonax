// SPDX-License-Identifier: Apache-2.0
//! Every function constant a graph declares through `withFnConstParams` must survive Metal compilation.
//!
//! Metal removes a constant whose value no code reads, for example when its only use sits in a discarded
//! `if constexpr` branch. Setting such a constant at specialization fails with `PipelineCompileFailed`.
//! In AIR, a surviving value is loaded from `<name>.MTL_FC_INIT_<index>_<type>`. A constant that is only
//! passed to `is_function_constant_defined` keeps that symbol but is never loaded, so it counts as removed.

const std = @import("std");

const NAME_PREFIX = "qs__fc__";
const MAX_MSL_BYTES = 16 * 1024 * 1024;

pub const Error = error{ FnConstRemovedByCompiler, FnConstDeclarationUnreadable };

/// Reads the generated shader at `src_path` and checks its declared constants against `ir`.
pub fn checkShader(allocator: std.mem.Allocator, io: std.Io, src_path: []const u8, ir: []const u8) !void {
    const msl = try std.Io.Dir.cwd().readFileAlloc(io, src_path, allocator, .limited(MAX_MSL_BYTES));
    defer allocator.free(msl);
    const removed = findRemoved(msl, ir) catch |err| {
        std.debug.print("[turbonax-air-check] {s}: uses " ++ NAME_PREFIX ++ " names but declares none this check can read\n", .{src_path});
        return err;
    };
    if (removed) |name| {
        std.debug.print("[turbonax-air-check] {s}: the compiler removed function constant {s}; drop it from withFnConstParams for this graph\n", .{ src_path, name });
        return error.FnConstRemovedByCompiler;
    }
}

/// First declared constant whose value `ir` never loads, or null when all survive.
fn findRemoved(msl: []const u8, ir: []const u8) Error!?[]const u8 {
    var declared: usize = 0;
    var lines = std.mem.splitScalar(u8, msl, '\n');
    while (lines.next()) |line| {
        const name = declaredName(line) orelse continue;
        declared += 1;
        if (!valueIsLoaded(ir, name)) return name;
    }
    if (declared == 0 and std.mem.indexOf(u8, msl, NAME_PREFIX) != null) return error.FnConstDeclarationUnreadable;
    return null;
}

/// `constant <type> qs__fc__<graph>__<param> [[function_constant(<index>)]];`
fn declaredName(line: []const u8) ?[]const u8 {
    if (!std.mem.startsWith(u8, line, "constant ")) return null;
    const attr = std.mem.indexOf(u8, line, " [[function_constant(") orelse return null;
    const start = std.mem.indexOf(u8, line[0..attr], NAME_PREFIX) orelse return null;
    return line[start..attr];
}

fn valueIsLoaded(ir: []const u8, name: []const u8) bool {
    var lines = std.mem.splitScalar(u8, ir, '\n');
    while (lines.next()) |line| {
        if (std.mem.indexOf(u8, line, " = load ") == null) continue;
        const at = std.mem.indexOf(u8, line, name) orelse continue;
        if (std.mem.startsWith(u8, line[at + name.len ..], ".MTL_FC_INIT_")) return true;
    }
    return false;
}

// AIR lines as `metal -std=metal4.0 -O2 -S -emit-llvm` writes them.
const TEST_IR =
    \\@_ZL18qs__fc__demo__n_dim = internal unnamed_addr addrspace(2) global i32 undef, align 4
    \\@_Z18qs__fc__demo__n_dim.MTL_FC_INIT_0_j = linkonce_odr hidden addrspace(2) externally_initialized constant i32 undef, section "air.fc_initializer", align 4
    \\@_Z20qs__fc__demo__only_if.MTL_FC_INIT_2_j = linkonce_odr hidden addrspace(2) externally_initialized constant i32 undef, section "air.fc_initializer", align 4
    \\  %4 = tail call i1 @air.is_function_constant_defined(i8 addrspace(2)* nocapture bitcast (i32 addrspace(2)* @_Z20qs__fc__demo__only_if.MTL_FC_INIT_2_j to i8 addrspace(2)*)) #3
    \\  %1 = load i32, i32 addrspace(2)* @_Z18qs__fc__demo__n_dim.MTL_FC_INIT_0_j, align 4, !tbaa !25
;

test "turbonax-air-check: declared function constant that survives compilation passes" {
    const msl = "constant qs_u32 qs__fc__demo__n_dim [[function_constant(0)]];\n";
    try std.testing.expectEqual(null, try findRemoved(msl, TEST_IR));
}

test "turbonax-air-check: function constant removed by the compiler is reported" {
    const kept = "constant qs_u32 qs__fc__demo__n_dim [[function_constant(0)]];\n";
    // Absent from the IR, only tested for being defined, and a name that is a prefix of a surviving one.
    for ([_][]const u8{ "qs__fc__demo__inj_dim2", "qs__fc__demo__only_if", "qs__fc__demo__n" }) |name| {
        var buf: [256]u8 = undefined;
        const msl = try std.fmt.bufPrint(&buf, "{s}constant qs_u32 {s} [[function_constant(1)]];\n", .{ kept, name });
        try std.testing.expectEqualStrings(name, (try findRemoved(msl, TEST_IR)).?);
    }
}

test "turbonax-air-check: unreadable function constant declaration fails closed" {
    try std.testing.expectError(
        error.FnConstDeclarationUnreadable,
        findRemoved("constexpr constant qs_u32 qs__fc__demo__n_dim = 4;\n", TEST_IR),
    );
    try std.testing.expectEqual(null, try findRemoved("constant bool tnx_fc_align_q [[function_constant(0)]];\n", TEST_IR));
}
