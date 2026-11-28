//! GPU time from Metal's own timestamps, for the benches and tests only (never a served path). `install` swaps in a
//! counting version of the command buffer's `commit` (once a process) that keeps each committed buffer; `read` waits
//! for the buffers kept since the last read, takes each one's GPUStartTime and GPUEndTime, releases them, and returns
//! the time the GPU was busy (the union of their intervals) in ns. Every call is handed on to Metal unchanged, so the
//! results are the bits of an uncounted run. One thread commits (the caller's), so the record takes no lock.

const std = @import("std");

const Id = ?*anyopaque;
const Sel = ?*anyopaque;

const RTLD_DEFAULT: ?*anyopaque = @ptrFromInt(@as(usize, @bitCast(@as(isize, -2))));

fn sym(comptime T: type, name: [*:0]const u8) ?T {
    const p = std.c.dlsym(RTLD_DEFAULT, name) orelse return null;
    return @ptrCast(@alignCast(p));
}

const Rt = struct {
    sel: *const fn ([*:0]const u8) callconv(.c) Sel,
    class_of: *const fn (Id) callconv(.c) Id,
    method: *const fn (Id, Sel) callconv(.c) Id,
    set_imp: *const fn (Id, *const anyopaque) callconv(.c) ?*const anyopaque,
    send: *const anyopaque,
};
var rt: ?Rt = null;

fn msg(comptime T: type) T {
    return @ptrCast(@alignCast(rt.?.send));
}

fn send0(o: Id, name: [*:0]const u8) Id {
    return msg(*const fn (Id, Sel) callconv(.c) Id)(o, rt.?.sel(name));
}

const max_cbuf = 1 << 14;
var cbufs: [max_cbuf]Id = undefined;
var n_cbuf: usize = 0;
/// Buffers committed while the record was full (their time is not counted).
pub var lost: u64 = 0;

var installed = false;
var ok = false;
var o_commit: ?*const fn (Id, Sel) callconv(.c) void = null;

fn commit(self: Id, s: Sel) callconv(.c) void {
    if (n_cbuf < max_cbuf) {
        cbufs[n_cbuf] = send0(self, "retain");
        n_cbuf += 1;
    } else lost += 1;
    o_commit.?(self, s);
}

/// Swaps the counting `commit` in (once). False where the runtime or the method is missing (`read` then returns 0).
pub fn install() bool {
    if (installed) return ok;
    installed = true;
    rt = .{
        .sel = sym(*const fn ([*:0]const u8) callconv(.c) Sel, "sel_registerName") orelse return false,
        .class_of = sym(*const fn (Id) callconv(.c) Id, "object_getClass") orelse return false,
        .method = sym(*const fn (Id, Sel) callconv(.c) Id, "class_getInstanceMethod") orelse return false,
        .set_imp = sym(*const fn (Id, *const anyopaque) callconv(.c) ?*const anyopaque, "method_setImplementation") orelse return false,
        .send = sym(*const anyopaque, "objc_msgSend") orelse return false,
    };
    const create = sym(*const fn () callconv(.c) Id, "MTLCreateSystemDefaultDevice") orelse return false;
    const dev = create();
    if (dev == null) return false;
    const q = send0(dev, "newCommandQueue");
    if (q == null) return false;
    // MLX's buffers are of the class this queue hands out.
    const cb = send0(q, "commandBufferWithUnretainedReferences");
    if (cb == null) return false;
    const m = rt.?.method(rt.?.class_of(cb), rt.?.sel("commit"));
    if (m == null) return false;
    const prev = rt.?.set_imp(m, @ptrCast(&commit)) orelse return false;
    o_commit = @ptrCast(@alignCast(prev));
    ok = true;
    return true;
}

const Iv = struct { a: f64, b: f64 };
var ivs: [max_cbuf]Iv = undefined;

/// The GPU's busy ns over the buffers committed since the last read (each waited on, read and released).
pub fn read() f64 {
    if (!ok) return 0;
    const nc = n_cbuf;
    n_cbuf = 0;
    if (nc == 0) return 0;
    const t_of = msg(*const fn (Id, Sel) callconv(.c) f64);
    for (cbufs[0..nc], 0..) |c, i| {
        _ = send0(c, "waitUntilCompleted");
        const a = t_of(c, rt.?.sel("GPUStartTime")) * 1e9;
        const b = t_of(c, rt.?.sel("GPUEndTime")) * 1e9;
        _ = send0(c, "release");
        ivs[i] = .{ .a = a, .b = @max(a, b) };
    }
    std.mem.sort(Iv, ivs[0..nc], {}, struct {
        fn lt(_: void, x: Iv, y: Iv) bool {
            return x.a < y.a;
        }
    }.lt);
    var busy: f64 = 0;
    var cur = ivs[0];
    for (ivs[1..nc]) |v| {
        if (v.a <= cur.b) {
            cur.b = @max(cur.b, v.b);
        } else {
            busy += cur.b - cur.a;
            cur = v;
        }
    }
    busy += cur.b - cur.a;
    return busy;
}
