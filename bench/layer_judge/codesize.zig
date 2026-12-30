// SPDX-License-Identifier: Apache-2.0
//! Exact Apple Silicon AGX GPU machine-code (`__TEXT,__text`) byte measurement via
//! `MTLBinaryArchive` + Mach-O 64-bit section parsing (Metal 4.0, matching Quicksilver
//! `MTLCompileOptions` math mode, FP functions, preprocessor macros, and `FnConstants`).

const std = @import("std");
const qs = @import("quicksilver");

const Id = ?*anyopaque;
const Sel = ?*anyopaque;
const RTLD_DEFAULT: ?*anyopaque = @ptrFromInt(@as(usize, @bitCast(@as(isize, -2))));

pub const PipeCodeStats = struct {
    text_bytes: u64,
    max_tg_threads: u32,
    simd_width: u32,
    static_tg_bytes: u32,
};

const Rt = struct {
    sel: *const fn ([*:0]const u8) callconv(.c) Sel,
    get_class: *const fn ([*:0]const u8) callconv(.c) Id,
    send: *const anyopaque,
    create_dev: *const fn () callconv(.c) Id,
    pool_push: *const fn () callconv(.c) Id,
    pool_pop: *const fn (Id) callconv(.c) void,
};

var g_rt: ?Rt = null;
var g_seq: u64 = 0;

fn sym(comptime T: type, name: [*:0]const u8) !T {
    const p = std.c.dlsym(RTLD_DEFAULT, name) orelse return error.MissingObjCRuntime;
    return @ptrCast(@alignCast(p));
}

fn runtime() !Rt {
    if (g_rt) |r| return r;
    const r: Rt = .{
        .sel = try sym(*const fn ([*:0]const u8) callconv(.c) Sel, "sel_registerName"),
        .get_class = try sym(*const fn ([*:0]const u8) callconv(.c) Id, "objc_getClass"),
        .send = try sym(*const anyopaque, "objc_msgSend"),
        .create_dev = try sym(*const fn () callconv(.c) Id, "MTLCreateSystemDefaultDevice"),
        .pool_push = try sym(*const fn () callconv(.c) Id, "objc_autoreleasePoolPush"),
        .pool_pop = try sym(*const fn (Id) callconv(.c) void, "objc_autoreleasePoolPop"),
    };
    g_rt = r;
    return r;
}

fn msg(r: Rt, comptime T: type) T {
    return @ptrCast(@alignCast(r.send));
}

fn nsString(r: Rt, bytes: []const u8) !Id {
    const cls = r.get_class("NSString") orelse return error.MissingClass;
    const alloc_obj = msg(r, *const fn (Id, Sel) callconv(.c) Id)(cls, r.sel("alloc"));
    const init_fn = msg(r, *const fn (Id, Sel, [*]const u8, usize, usize) callconv(.c) Id);
    // NSUTF8StringEncoding = 4
    const obj = init_fn(alloc_obj, r.sel("initWithBytes:length:encoding:"), bytes.ptr, bytes.len, 4);
    if (obj == null) return error.NSStringFailed;
    return obj;
}

fn nsNumberOne(r: Rt) !Id {
    const cls = r.get_class("NSNumber") orelse return error.MissingClass;
    return msg(r, *const fn (Id, Sel, c_int) callconv(.c) Id)(cls, r.sel("numberWithInt:"), 1) orelse error.NSNumberFailed;
}

fn release(r: Rt, obj: Id) void {
    if (obj != null) msg(r, *const fn (Id, Sel) callconv(.c) void)(obj, r.sel("release"));
}

pub fn deviceName(buf: []u8) []const u8 {
    const r = runtime() catch return "unknown";
    const pool = r.pool_push();
    defer r.pool_pop(pool);
    const dev = r.create_dev() orelse return "unknown";
    defer release(r, dev);
    const name_ns = msg(r, *const fn (Id, Sel) callconv(.c) Id)(dev, r.sel("name")) orelse return "unknown";
    const cstr = msg(r, *const fn (Id, Sel) callconv(.c) ?[*:0]const u8)(name_ns, r.sel("UTF8String")) orelse return "unknown";
    const s = std.mem.span(cstr);
    const n = @min(s.len, buf.len);
    @memcpy(buf[0..n], s[0..n]);
    return buf[0..n];
}

fn mathOpts(mode: qs.MathMode) struct { math_mode: usize, fp_funcs: usize, macro_mask: u32 } {
    return switch (mode) {
        .precise => .{ .math_mode = 0, .fp_funcs = 1, .macro_mask = 1 << 0 },
        .mlx_safe => .{ .math_mode = 0, .fp_funcs = 0, .macro_mask = (1 << 0) | (1 << 1) },
        .mlx_stock => .{ .math_mode = 0, .fp_funcs = 1, .macro_mask = (1 << 0) | (1 << 1) },
        .fast => .{ .math_mode = 2, .fp_funcs = 0, .macro_mask = 1 << 2 },
    };
}

/// Parses an Apple Silicon `MTLBinaryArchive` buffer and extracts the exact AGX Mach-O
/// `__TEXT,__text` section byte size from the embedded `MH_OBJECT` (`filetype == 1`) image.
pub fn parseArchiveTextBytes(data: []const u8) !u64 {
    const MH_MAGIC_64: u32 = 0xFEEDFACF;
    const MH_OBJECT: u32 = 1;
    const LC_SEGMENT_64: u32 = 0x19;

    var found: ?u64 = null;
    var off: usize = 0;
    while (off + 32 <= data.len) : (off += 4) {
        const magic = std.mem.readInt(u32, data[off..][0..4], .little);
        if (magic != MH_MAGIC_64) continue;
        const filetype = std.mem.readInt(u32, data[off + 12 ..][0..4], .little);
        const ncmds = std.mem.readInt(u32, data[off + 16 ..][0..4], .little);
        const sizeofcmds = std.mem.readInt(u32, data[off + 20 ..][0..4], .little);
        if (filetype != MH_OBJECT or ncmds == 0 or ncmds > 64) continue;
        if (off + 32 + sizeofcmds > data.len) continue;

        var cur = off + 32;
        var ci: u32 = 0;
        while (ci < ncmds) : (ci += 1) {
            if (cur + 8 > data.len) break;
            const cmd = std.mem.readInt(u32, data[cur..][0..4], .little);
            const cmdsize = std.mem.readInt(u32, data[cur + 4 ..][0..4], .little);
            if (cmdsize < 8 or cur + cmdsize > data.len) break;
            if (cmd == LC_SEGMENT_64 and cmdsize >= 72) {
                const nsects = std.mem.readInt(u32, data[cur + 64 ..][0..4], .little);
                var soff = cur + 72;
                var si: u32 = 0;
                while (si < nsects and soff + 80 <= cur + cmdsize) : ({
                    si += 1;
                    soff += 80;
                }) {
                    const sectname = std.mem.sliceTo(data[soff..][0..16], 0);
                    const segname = std.mem.sliceTo(data[soff + 16 ..][0..16], 0);
                    if (std.mem.eql(u8, segname, "__TEXT") and std.mem.eql(u8, sectname, "__text")) {
                        const sz = std.mem.readInt(u64, data[soff + 40 ..][0..8], .little);
                        if (found != null) return error.MultipleTextSections;
                        found = sz;
                    }
                }
            }
            cur += cmdsize;
        }
    }
    return found orelse error.MissingTextSection;
}

/// Compiles `bundle` specialized with `fc` via `MTLBinaryArchive` (Metal 4.0) and returns its exact
/// AGX `__TEXT,__text` machine-code size and live pipeline occupancy metrics.
pub fn measureBundle(
    allocator: std.mem.Allocator,
    io: std.Io,
    bundle: qs.KernelBundle,
    fc: ?*const qs.FnConstants,
) !PipeCodeStats {
    const r = try runtime();
    const pool = r.pool_push();
    defer r.pool_pop(pool);

    const target = bundle.sourceFor(.metal) orelse return error.UnsupportedOperation;
    const dev = r.create_dev() orelse return error.MetalDeviceUnavailable;
    defer release(r, dev);

    const src_ns = try nsString(r, target.src);
    defer release(r, src_ns);

    const opts_cls = r.get_class("MTLCompileOptions") orelse return error.MissingClass;
    const opts = msg(r, *const fn (Id, Sel) callconv(.c) Id)(opts_cls, r.sel("new")) orelse return error.AllocFailed;
    defer release(r, opts);

    // MTLLanguageVersion4_0 = 0x00040000
    msg(r, *const fn (Id, Sel, usize) callconv(.c) void)(opts, r.sel("setLanguageVersion:"), 0x00040000);
    const mo = mathOpts(bundle.math_mode);
    msg(r, *const fn (Id, Sel, usize) callconv(.c) void)(opts, r.sel("setMathMode:"), mo.math_mode);
    msg(r, *const fn (Id, Sel, usize) callconv(.c) void)(opts, r.sel("setMathFloatingPointFunctions:"), mo.fp_funcs);

    if (mo.macro_mask != 0) {
        const dict_cls = r.get_class("NSMutableDictionary") orelse return error.MissingClass;
        const dict = msg(r, *const fn (Id, Sel, usize) callconv(.c) Id)(dict_cls, r.sel("dictionaryWithCapacity:"), 3) orelse return error.AllocFailed;
        const one = try nsNumberOne(r);
        const set_obj = msg(r, *const fn (Id, Sel, Id, Id) callconv(.c) void);
        if ((mo.macro_mask & (1 << 0)) != 0) {
            const k = try nsString(r, "QS_REQUIRE_PRECISE");
            defer release(r, k);
            set_obj(dict, r.sel("setObject:forKey:"), one, k);
        }
        if ((mo.macro_mask & (1 << 1)) != 0) {
            const k = try nsString(r, "QS_FP_CONTRACT_ON");
            defer release(r, k);
            set_obj(dict, r.sel("setObject:forKey:"), one, k);
        }
        if ((mo.macro_mask & (1 << 2)) != 0) {
            const k = try nsString(r, "QS_FAST_MATH");
            defer release(r, k);
            set_obj(dict, r.sel("setObject:forKey:"), one, k);
        }
        msg(r, *const fn (Id, Sel, Id) callconv(.c) void)(opts, r.sel("setPreprocessorMacros:"), dict);
    }

    var err_obj: Id = null;
    const lib = msg(r, *const fn (Id, Sel, Id, Id, *Id) callconv(.c) Id)(
        dev,
        r.sel("newLibraryWithSource:options:error:"),
        src_ns,
        opts,
        &err_obj,
    ) orelse return error.MetalCompileFailed;
    defer release(r, lib);

    const fn_ns = try nsString(r, bundle.fn_name_z);
    defer release(r, fn_ns);

    const mtl_fn: Id = blk: {
        const base_fn = msg(r, *const fn (Id, Sel, Id) callconv(.c) Id)(lib, r.sel("newFunctionWithName:"), fn_ns) orelse
            return error.MetalFunctionNotFound;
        const decl_dict = msg(r, *const fn (Id, Sel) callconv(.c) Id)(base_fn, r.sel("functionConstantsDictionary"));
        const decl_cnt: usize = if (decl_dict != null)
            msg(r, *const fn (Id, Sel) callconv(.c) usize)(decl_dict, r.sel("count"))
        else
            0;
        if (decl_cnt == 0 and (fc == null or fc.?.len == 0)) {
            break :blk base_fn;
        }
        defer release(r, base_fn);

        const fcv_cls = r.get_class("MTLFunctionConstantValues") orelse return error.MissingClass;
        const fcv = msg(r, *const fn (Id, Sel) callconv(.c) Id)(fcv_cls, r.sel("new")) orelse return error.AllocFailed;
        defer release(r, fcv);

        const set_fc = msg(r, *const fn (Id, Sel, *const anyopaque, usize, usize) callconv(.c) void);
        if (fc) |f| {
            for (f.slice()) |item| {
                switch (item.kind) {
                    .bool => {
                        const b: bool = item.value != 0;
                        set_fc(fcv, r.sel("setConstantValue:type:atIndex:"), &b, 53, item.index);
                    },
                    .int32 => {
                        const v: u32 = item.value;
                        set_fc(fcv, r.sel("setConstantValue:type:atIndex:"), &v, 29, item.index);
                    },
                    .uint32 => {
                        const v: u32 = item.value;
                        set_fc(fcv, r.sel("setConstantValue:type:atIndex:"), &v, 33, item.index);
                    },
                }
            }
        }
        err_obj = null;
        break :blk msg(r, *const fn (Id, Sel, Id, Id, *Id) callconv(.c) Id)(
            lib,
            r.sel("newFunctionWithName:constantValues:error:"),
            fn_ns,
            fcv,
            &err_obj,
        ) orelse return error.MetalSpecializeFailed;
    };
    defer release(r, mtl_fn);

    const pdesc_cls = r.get_class("MTLComputePipelineDescriptor") orelse return error.MissingClass;
    const pdesc = msg(r, *const fn (Id, Sel) callconv(.c) Id)(pdesc_cls, r.sel("new")) orelse return error.AllocFailed;
    defer release(r, pdesc);
    msg(r, *const fn (Id, Sel, Id) callconv(.c) void)(pdesc, r.sel("setComputeFunction:"), mtl_fn);

    err_obj = null;
    const pso = msg(r, *const fn (Id, Sel, Id, usize, ?*Id, *Id) callconv(.c) Id)(
        dev,
        r.sel("newComputePipelineStateWithDescriptor:options:reflection:error:"),
        pdesc,
        0,
        null,
        &err_obj,
    ) orelse return error.MetalPipelineFailed;
    defer release(r, pso);

    const max_tg: u32 = @intCast(msg(r, *const fn (Id, Sel) callconv(.c) usize)(pso, r.sel("maxTotalThreadsPerThreadgroup")));
    const simd_w: u32 = @intCast(msg(r, *const fn (Id, Sel) callconv(.c) usize)(pso, r.sel("threadExecutionWidth")));
    const static_tg: u32 = @intCast(msg(r, *const fn (Id, Sel) callconv(.c) usize)(pso, r.sel("staticThreadgroupMemoryLength")));

    const bdesc_cls = r.get_class("MTLBinaryArchiveDescriptor") orelse return error.MissingClass;
    const bdesc = msg(r, *const fn (Id, Sel) callconv(.c) Id)(bdesc_cls, r.sel("new")) orelse return error.AllocFailed;
    defer release(r, bdesc);

    err_obj = null;
    const arch = msg(r, *const fn (Id, Sel, Id, *Id) callconv(.c) Id)(
        dev,
        r.sel("newBinaryArchiveWithDescriptor:error:"),
        bdesc,
        &err_obj,
    ) orelse return error.MetalArchiveCreateFailed;
    defer release(r, arch);

    err_obj = null;
    const added = msg(r, *const fn (Id, Sel, Id, *Id) callconv(.c) bool)(
        arch,
        r.sel("addComputePipelineFunctionsWithDescriptor:error:"),
        pdesc,
        &err_obj,
    );
    if (!added) return error.MetalArchiveAddFailed;

    g_seq +%= 1;
    const tmp_dir = if (std.c.getenv("TMPDIR")) |p| std.mem.trimEnd(u8, std.mem.span(p), "/") else "/tmp";
    const pid = std.c.getpid();
    const tmp_path = try std.fmt.allocPrint(allocator, "{s}/tnx_judge_cs_{d}_{d}.metallib", .{ tmp_dir, pid, g_seq });
    defer allocator.free(tmp_path);

    const path_ns = try nsString(r, tmp_path);
    defer release(r, path_ns);
    const url_cls = r.get_class("NSURL") orelse return error.MissingClass;
    const url = msg(r, *const fn (Id, Sel, Id) callconv(.c) Id)(url_cls, r.sel("fileURLWithPath:"), path_ns) orelse return error.NSURLFailed;

    err_obj = null;
    const serialized = msg(r, *const fn (Id, Sel, Id, *Id) callconv(.c) bool)(arch, r.sel("serializeToURL:error:"), url, &err_obj);
    if (!serialized) return error.MetalArchiveSerializeFailed;
    defer std.Io.Dir.deleteFileAbsolute(io, tmp_path) catch {};

    const file_bytes = try std.Io.Dir.cwd().readFileAlloc(io, tmp_path, allocator, .limited(64 * 1024 * 1024));
    defer allocator.free(file_bytes);

    return .{
        .text_bytes = try parseArchiveTextBytes(file_bytes),
        .max_tg_threads = max_tg,
        .simd_width = simd_w,
        .static_tg_bytes = static_tg,
    };
}
