//! The MPP layout test: this OS's MPP map of every matmul2d op a TurboNAX kernel launches, against what the kernels
//! assume (src/mpp.metal's rule). MPP's library decides which elements of a cooperative destination a thread holds and
//! which of them are outputs, from the descriptor, the element types and the thread count. A macOS update can change
//! it, so the test runs on each OS, not once.
//!
//! For each launched (descriptor, simdgroups, types), one threadgroup of the op's threads records every element's
//! capacity, validity and coordinates (src/mpp_layout.metal, through the header's own TNX_FOR_HELD), and the host
//! checks:
//!   1. the used elements are exactly the op's BM x BN outputs, each once (unused elements below the capacity are
//!      allowed and counted as spare: the 32-simdgroup int8 ops have them at some heights);
//!   2. the capacity fits the kernel's CAP-sized arrays where it has them (else the kernel would poison its outputs);
//!   3. a second destination of another element type of the same op (the kernels' T or f32 copy of the int32 sums,
//!      indexed by the same i) has the same map;
//!   4. the hand-coded layouts are MPP's: w8a8's SwiGLU epilogue (elements 4j .. 4j + 3 are four adjacent columns of
//!      one row from a multiple of 4), and the one-simdgroup 16 x 32 x 16 fragments (BaseNAXFrag's map, which the
//!      sparse attention and the int8 MoE kernels of the glm53 plugin hard-code: left, right and destination, bf16 and
//!      int8);
//! and four plants must fail: a duplicated coordinate, a capacity bound one too small, the SwiGLU layout one column
//! late, and the fragment layout with its row and column lane bits swapped.
//!
//! The ops: the 40 gemm candidates (int8 and bf16; tune.candidates), the block-fold tiles (tune.block_candidates at
//! b 32, 64, 128, 256), the batched GEMM's (tune.candidates and tune.bmm_rows, both weight layouts), w8a8's two tiles,
//! hint8_nax_narrow's 16x32 / 16x64 single-simdgroup tiles, lane_qmm's COOP tile (16 and 32 rows, groups 32, 64, 128),
//! and mlx-serve core's int8 expert and trunk GEMMs (w8a8_gqmm_coop's 8-, 16- and 32-simdgroup run heights,
//! w8a8_ik's two tiles), with their CAP.

const std = @import("std");
const sdk = @import("sdk");
const mlx = sdk.mlx;
const lib = @import("root.zig");
const tune = @import("tune.zig");

pub const HEADER = @embedFile("mpp.metal");
pub const SOURCE = @embedFile("mpp_layout.metal");

const CMAX = 128;
const REC = 1 + CMAX;
const gpa = std.heap.c_allocator;

/// The operand and destination element types of an op.
pub const Types = enum {
    i8_i32,
    bf16_f32,
    /// lane_qmm: bf16 rows times 4-bit codes.
    bf16_u4_f32,
    /// the sparse attention's PV: half P times bf16 V.
    half_bf16_f32,

    fn lt(t: Types) []const u8 {
        return switch (t) {
            .i8_i32 => "int8_t",
            .bf16_f32, .bf16_u4_f32 => "bfloat",
            .half_bf16_f32 => "half",
        };
    }
    fn rt(t: Types) []const u8 {
        return switch (t) {
            .i8_i32 => "int8_t",
            .bf16_f32, .half_bf16_f32 => "bfloat",
            .bf16_u4_f32 => "uint4b_format",
        };
    }
    fn rpt(t: Types) []const u8 {
        return if (t == .bf16_u4_f32) "uchar" else rt(t);
    }
    fn dt(t: Types) []const u8 {
        return if (t == .i8_i32) "int32_t" else "float";
    }
};

pub const Hand = enum { none, swiglu4 };

/// One launched op: its descriptor, scope and types, the kernel's CAP (0: no per-element arrays) and hand layout.
pub const Op = struct {
    who: []const u8,
    bm: c_int,
    bn: c_int,
    /// The descriptor's K (0: dynamic, the kernels' whole-K run).
    bk: c_int,
    nsg: c_int,
    trans_r: bool = true,
    relaxed: bool = false,
    macc: bool = false,
    types: Types,
    /// A second destination of the same op the kernel indexes like the first ("bfloat", "half", "float"), or none.
    dt2: ?[]const u8 = null,
    cap: c_int = 0,
    hand: Hand = .none,

    fn same(a: Op, b: Op) bool {
        return a.bm == b.bm and a.bn == b.bn and a.bk == b.bk and a.nsg == b.nsg and a.trans_r == b.trans_r and
            a.relaxed == b.relaxed and a.macc == b.macc and a.types == b.types and a.cap == b.cap and a.hand == b.hand and
            std.mem.eql(u8, a.dt2 orelse "", b.dt2 orelse "");
    }
};

pub const List = struct {
    ops: [512]Op = undefined,
    n: usize = 0,
    configs: usize = 0,

    fn add(l: *List, op: Op) void {
        l.configs += 1;
        for (l.ops[0..l.n]) |o| if (o.same(op)) return;
        if (l.n == l.ops.len) @panic("mpp layout: more distinct ops than the list holds");
        l.ops[l.n] = op;
        l.n += 1;
    }
    /// A gemm.metal or bmm.metal tile with each output type the kernels write through a second destination.
    fn tile(l: *List, who: []const u8, cfg: tune.Config, types: Types, trans_r: bool) void {
        const bk: c_int = if (cfg.mode == 0) 0 else cfg.bk;
        for ([_][]const u8{ "bfloat", "half", "float" }) |t2|
            l.add(.{ .who = who, .bm = cfg.bm, .bn = cfg.bn, .bk = bk, .nsg = cfg.nsg, .trans_r = trans_r, .macc = cfg.mode == 1, .types = types, .dt2 = t2 });
    }
};

/// Every op the kernels launch (see the file comment).
pub fn launched(l: *List) void {
    for (tune.candidates) |c| l.tile("gemm int8", c, .i8_i32, true);
    for (tune.candidates) |c| l.tile("gemm bf16", c, .bf16_f32, true);
    for (tune.rows) |r| l.tile("gemm table", r.cfg, if (r.kind == .int8) .i8_i32 else .bf16_f32, true);
    for (tune.block_candidates) |c| {
        if (c.mode != 2) continue; // mode 3 (w8a8_fold) runs one-simdgroup 16 x 64 x 32 ops at hand coordinates
        for ([_]c_int{ 32, 64, 128, 256 }) |fb| for ([_][]const u8{ "float", "bfloat", "half" }) |t2|
            l.add(.{ .who = "gemm block fold", .bm = c.bm, .bn = c.bn, .bk = fb, .nsg = c.nsg, .types = .i8_i32, .dt2 = t2, .cap = @divExact(c.bm * c.bn, 32 * c.nsg) });
    }
    for ([_]bool{ true, false }) |tr| {
        for (tune.candidates) |c| if (c.split == 1) l.tile("bmm", c, .bf16_f32, tr);
        for (tune.bmm_rows) |r| l.tile("bmm table", r.cfg, .bf16_f32, tr);
    }
    for ([_]c_int{ 128, 64 }) |bm| for ([_][]const u8{ "bfloat", "half", "float" }) |t2|
        l.add(.{ .who = "w8a8", .bm = bm, .bn = @divExact(8192, bm), .bk = 64, .nsg = 4, .macc = true, .types = .i8_i32, .dt2 = t2, .cap = 64, .hand = .swiglu4 });
    for ([_]c_int{ 1, 2 }) |tmr| for ([_]c_int{ 32, 64, 128 }) |gs|
        l.add(.{ .who = "lane_qmm coop", .bm = 16 * tmr, .bn = 64, .bk = gs, .nsg = 2, .types = .bf16_u4_f32, .cap = 16 * tmr });
    // mlx-serve core's int8 GEMMs (w8a8_gqmm_coop.metal, w8a8_ik_gemm.metal): int8 x int8 -> int32, multiply.
    var mr: c_int = 64;
    while (mr <= 512) : (mr += 64) {
        if (mr <= 256) l.add(.{ .who = "core coop R form (BM 256)", .bm = mr, .bn = 128, .bk = 64, .nsg = 32, .types = .i8_i32, .cap = 32 });
        l.add(.{ .who = "core coop R form (BM 512)", .bm = mr, .bn = 128, .bk = 32, .nsg = 32, .types = .i8_i32, .cap = 64 });
    }
    for ([_]c_int{ 32, 64, 96, 128 }) |h| l.add(.{ .who = "core coop G90", .bm = h, .bn = 128, .bk = 64, .nsg = 16, .types = .i8_i32, .cap = 32 });
    for ([_]c_int{ 64, 128 }) |bm| for ([_]c_int{ 64, 128 }) |fg|
        l.add(.{ .who = "core coop 8 SG", .bm = bm, .bn = 128, .bk = fg, .nsg = 8, .types = .i8_i32, .cap = @divExact(bm * 128, 256) });
    l.add(.{ .who = "core w8a8_ik TBN 64", .bm = 256, .bn = 64, .bk = 128, .nsg = 16, .types = .i8_i32, .cap = 32 });
    l.add(.{ .who = "core w8a8_ik TBN 128", .bm = 256, .bn = 128, .bk = 128, .nsg = 32, .types = .i8_i32, .cap = 32 });
    for ([_]c_int{ 32, 64, 128 }) |bn| {
        l.add(.{ .who = "hint8_nax_narrow", .bm = 16, .bn = bn, .bk = 32, .nsg = 0, .macc = true, .types = .i8_i32, .cap = @divExact(16 * bn, 32) });
    }
    for ([_]c_int{ 32, 64 }) |bm| {
        for ([_]c_int{ 32, 64, 128 }) |bn| {
            for ([_]c_int{ 2, 4 }) |nsg| {
                if (bm == 64 and bn == 128 and nsg == 2) continue;
                const cap = @divExact(bm * bn, nsg * 32);
                l.add(.{ .who = "hint8_nax_narrow b256f", .bm = bm, .bn = bn, .bk = 256, .nsg = nsg, .macc = false, .types = .i8_i32, .cap = cap });
                for ([_][]const u8{ "bfloat", "half", "float" }) |t2| {
                    l.add(.{ .who = "hint8_nax_narrow rf", .bm = bm, .bn = bn, .bk = 0, .nsg = nsg, .macc = false, .types = .i8_i32, .dt2 = t2, .cap = cap });
                }
            }
        }
    }
    // w8a8_gather.metal (WG_OP=1/2/3 across WG_BM 16, 32, 64)
    for ([_]c_int{ 32, 64 }) |bm| {
        for ([_]c_int{ 64, 128 }) |bk| {
            l.add(.{ .who = "w8a8_gather gu", .bm = bm, .bn = 128, .bk = bk, .nsg = 4, .macc = true, .types = .i8_i32, .cap = @divExact(bm * 128, 4 * 32) });
        }
    }
    for ([_]bool{ false, true }) |macc| {
        l.add(.{ .who = "w8a8_gather dn b64f/rf", .bm = 16, .bn = 64, .bk = 32, .nsg = 0, .macc = macc, .types = .i8_i32, .cap = 32 });
    }
    for ([_]c_int{ 32, 64 }) |bm| {
        const cap = @divExact(bm * 64, 4 * 32);
        l.add(.{ .who = "w8a8_gather dn b64f", .bm = bm, .bn = 64, .bk = 64, .nsg = 4, .macc = false, .types = .i8_i32, .cap = cap });
        l.add(.{ .who = "w8a8_gather dn rf", .bm = bm, .bn = 64, .bk = 0, .nsg = 4, .macc = false, .types = .i8_i32, .cap = cap });
    }
}

fn errHandler(text: [*:0]const u8, _: ?*anyopaque) callconv(.c) void {
    std.debug.print("[mlx] {s}\n", .{std.mem.span(text)});
}

fn threadsOf(op: Op) usize {
    return @intCast(if (op.nsg == 0) 32 else op.nsg * 32);
}

/// Runs the probe of `op` (oper 0: destinations; 1: a one-simdgroup op's inputs and destination); the records, freed by
/// the caller.
fn probe(op: Op, oper: u1, s: mlx.mlx_stream) ![]i32 {
    const a = gpa;
    const defs = try std.fmt.allocPrint(a, "#define OPER {d}\n#define BM {d}\n#define BN {d}\n#define BK {d}\n#define NSG {d}\n#define TRANS_R {d}\n#define RELAXED {d}\n#define MACC {d}\n#define LT {s}\n#define RT {s}\n#define LPT {s}\n#define RPT {s}\n#define DT {s}\n#define DT2 {s}\n#define DT2_ON {d}\n", .{
        oper, op.bm, op.bn, op.bk, op.nsg, @intFromBool(op.trans_r), @intFromBool(op.relaxed), @intFromBool(op.macc), op.types.lt(), op.types.rt(), op.types.lt(), op.types.rpt(), op.types.dt(), op.dt2 orelse "float", @intFromBool(op.dt2 != null),
    });
    defer a.free(defs);
    const src = try std.fmt.allocPrintSentinel(a, "{s}{s}", .{ defs, SOURCE }, 0);
    defer a.free(src);
    const name = try std.fmt.allocPrintSentinel(a, "tnx_mpp_layout_o{d}_{d}x{d}x{d}_sg{d}_t{d}r{d}m{d}_{s}_{s}", .{ oper, op.bm, op.bn, op.bk, op.nsg, @intFromBool(op.trans_r), @intFromBool(op.relaxed), @intFromBool(op.macc), @tagName(op.types), op.dt2 orelse "none" }, 0);
    defer a.free(name);
    const ins = [_][*:0]const u8{"x"};
    const outs = [_][*:0]const u8{"out"};
    const iv = mlx.mlx_vector_string_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_string_free(iv);
    const ov = mlx.mlx_vector_string_new_data(&outs, outs.len);
    defer _ = mlx.mlx_vector_string_free(ov);
    const kern = mlx.mlx_fast_metal_kernel_new(name.ptr, iv, ov, src.ptr, HEADER, true, false);
    if (kern.ctx == null) return error.MetalKernelCompileFailed;
    defer _ = mlx.mlx_fast_metal_kernel_free(kern);
    const th = threadsOf(op);
    const n: c_int = @intCast(th * 3 * REC);
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{n}, 1, .int32));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, @intCast(th), 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, @intCast(th), 1, 1));
    // Operand bytes for the tensors' views (never read: no op runs): 512 x 256 int32.
    const zeros = try a.alloc(i32, 512 * 256);
    defer a.free(zeros);
    @memset(zeros, 0);
    const xa = mlx.mlx_array_new_data(zeros.ptr, &[_]c_int{@intCast(zeros.len)}, 1, .int32);
    defer _ = mlx.mlx_array_free(xa);
    const in_v = mlx.mlx_vector_array_new_data(&[_]mlx.mlx_array{xa}, 1);
    defer _ = mlx.mlx_vector_array_free(in_v);
    var out_v = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(out_v);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&out_v, kern, in_v, cfg, s));
    var y = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(y);
    try mlx.check(mlx.mlx_vector_array_get(&y, out_v, 0));
    try mlx.check(mlx.mlx_array_eval(y));
    const p = (mlx.mlx_array_data_int32(y) orelse return error.NoHostData)[0..@intCast(n)];
    return try a.dupe(i32, p);
}

fn rec(p: []const i32, tid: usize, r: usize) []const i32 {
    const at = (tid * 3 + r) * REC;
    return p[at .. at + REC];
}

/// What one destination record holds over the op's threads.
const Count = struct {
    cap_min: i32 = std.math.maxInt(i32),
    cap_max: i32 = -1,
    used: usize = 0,
    spare: usize = 0,
    outside: usize = 0,
    dups: usize = 0,
    over_cmax: bool = false,

    fn bijective(c: Count, bm: c_int, bn: c_int) bool {
        return !c.over_cmax and c.outside == 0 and c.dups == 0 and c.used == @as(usize, @intCast(bm * bn));
    }
};

/// The capacity bound: every thread's capacity within the kernel's CAP (0: no CAP).
fn fitsCap(c: Count, cap: c_int) bool {
    return cap == 0 or c.cap_max <= cap;
}

fn count(p: []const i32, threads: usize, r: usize, bm: c_int, bn: c_int) !Count {
    var c: Count = .{};
    const seen = try gpa.alloc(bool, @intCast(bm * bn));
    defer gpa.free(seen);
    @memset(seen, false);
    for (0..threads) |t| {
        const e = rec(p, t, r);
        c.cap_min = @min(c.cap_min, e[0]);
        c.cap_max = @max(c.cap_max, e[0]);
        if (e[0] > CMAX) c.over_cmax = true;
        const lim: usize = @intCast(@max(0, @min(e[0], CMAX)));
        for (e[1 .. 1 + lim]) |v| {
            if (v == -1) {
                c.spare += 1;
                continue;
            }
            const row = v >> 16;
            const col = v & 0xffff;
            if (v < 0 or row >= bm or col >= bn) {
                c.outside += 1;
                continue;
            }
            const at: usize = @intCast(row * bn + col);
            if (seen[at]) c.dups += 1;
            seen[at] = true;
            c.used += 1;
        }
    }
    return c;
}

/// Records r0 and r1 equal for every thread (capacity, validity, coordinates).
fn sameMap(p: []const i32, threads: usize, r0: usize, r1: usize) bool {
    for (0..threads) |t| if (!std.mem.eql(i32, rec(p, t, r0), rec(p, t, r1))) return false;
    return true;
}

/// w8a8_epi_swiglu's hand layout: every run of four elements from a multiple of 4 is used, in one row, at columns c,
/// c + 1, c + 2, c + 3 with c a multiple of 4. `late` moves the hand layout one column on (the plant).
fn swiglu4(p: []const i32, threads: usize, late: bool) bool {
    for (0..threads) |t| {
        const e = rec(p, t, 0);
        const cap: usize = @intCast(@max(0, @min(e[0], CMAX)));
        if (cap % 4 != 0) return false;
        var j: usize = 0;
        while (j < cap) : (j += 4) {
            const v0 = e[1 + j];
            if (v0 < 0) return false;
            // The hand layout's first column of the run.
            const h0 = (v0 & 0xffff) + @as(i32, @intFromBool(late));
            if (@rem(h0, 4) != 0) return false;
            for (0..4) |q| {
                const v = e[1 + j + q];
                if (v < 0 or (v >> 16) != (v0 >> 16) or (v & 0xffff) != h0 + @as(i32, @intCast(q))) return false;
            }
        }
    }
    return true;
}

/// BaseNAXFrag's 16 x 32 x 16 map (glm53's dsa_sparse_nax.metal and moe_i8 kernels): for lane `lane`, slot `s` of
/// record `o` (0 left, 1 right, 2 destination), the (row, column) of the operand as the kernel reads it: left (m, k);
/// right transposed (QK: n key, k dim) or not (PV: k key, n dim); destination (m, n). `swap` exchanges the lane's row
/// and column bits (the plant).
fn fragHand(pv: bool, o: usize, lane: usize, s: usize, swap: bool) [2]i32 {
    const qid: i32 = @intCast(lane >> 2);
    const l: i32 = @intCast(lane);
    const fm0: i32 = (qid & 4) | ((l >> 1) & 3);
    const fn0: i32 = ((qid & 2) | (l & 1)) * 4;
    const fm = if (swap) @divTrunc(fn0, 4) | (fm0 & 4) else fm0;
    const fnn = if (swap) (fm0 & 3) * 4 else fn0;
    const si: i32 = @intCast(s);
    return switch (o) {
        0 => .{ fm + @divTrunc(si, 4) * 8, fnn + @rem(si, 4) },
        1 => if (!pv)
            .{ @divTrunc(si, 8) * 16 + fm + @rem(@divTrunc(si, 4), 2) * 8, fnn + @rem(si, 4) }
        else
            .{ fm + @rem(@divTrunc(si, 4), 2) * 8, @divTrunc(si, 8) * 16 + fnn + @rem(si, 4) },
        else => .{ fm + @rem(@divTrunc(si, 4), 2) * 8, @divTrunc(si, 8) * 16 + fnn + @rem(si, 4) },
    };
}

/// Each record of a one-simdgroup probe against fragHand, in either coordinate order (the same for every lane and slot
/// of a record).
fn fragMatches(p: []const i32, pv: bool, swap: bool, which: []const usize) bool {
    for (which) |o| {
        var rowcol = true;
        var colrow = true;
        for (0..32) |lane| {
            const e = rec(p, lane, o);
            const cap: usize = @intCast(@max(0, @min(e[0], CMAX)));
            for (0..cap) |si| {
                const v = e[1 + si];
                if (v < 0) return false;
                const c0 = v & 0xffff; // get_multidimensional_index [0]
                const c1 = v >> 16; // [1]
                const h = fragHand(pv, o, lane, si, swap);
                if (!(c0 == h[0] and c1 == h[1])) rowcol = false;
                if (!(c0 == h[1] and c1 == h[0])) colrow = false;
            }
        }
        if (!(rowcol or colrow)) return false;
    }
    return true;
}

fn yes(b: bool) []const u8 {
    return if (b) "ok" else "FAIL";
}

/// The test (see the file comment). Prints one line an op and fails on any check or uncaught plant.
pub fn testLayouts() !void {
    if (!lib.nax()) return error.SkipZigTest;
    mlx.mlx_set_error_handler(errHandler, null, null);
    const s = mlx.mlx_default_gpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    std.debug.print("gpu-nax mpp layout: machine {s}\n", .{lib.machine()});
    var l: List = .{};
    launched(&l);
    std.debug.print("gpu-nax mpp layout: {d} launched configs, {d} distinct ops\n", .{ l.configs, l.n });
    var ok = true;
    var bad: usize = 0;
    var spare_ops: usize = 0;
    var w8a8_rec: ?[]i32 = null;
    defer if (w8a8_rec) |r| gpa.free(r);
    var w8a8_op: Op = undefined;
    for (l.ops[0..l.n]) |op| {
        const p = probe(op, 0, s) catch |e| {
            std.debug.print("gpu-nax mpp layout {s} {d}x{d}x{d} sg{d} {s}: FAILED to run ({s})\n", .{ op.who, op.bm, op.bn, op.bk, op.nsg, @tagName(op.types), @errorName(e) });
            ok = false;
            bad += 1;
            continue;
        };
        var keep = false;
        defer if (!keep) gpa.free(p);
        const th = threadsOf(op);
        const c = try count(p, th, 0, op.bm, op.bn);
        const bij = c.bijective(op.bm, op.bn);
        const fits = fitsCap(c, op.cap);
        const map2 = if (op.dt2 != null) sameMap(p, th, 0, 1) else true;
        const hand = if (op.hand == .swiglu4) swiglu4(p, th, false) else true;
        const good = bij and fits and map2 and hand;
        if (c.spare > 0) spare_ops += 1;
        std.debug.print("gpu-nax mpp layout {s} {d}x{d}x{d} sg{d} {s}{s}{s}{s}{s}: capacity {d}..{d} (CAP {d}), {d} used of {d}, {d} spare, {d} outside, {d} twice: outputs {s}, CAP {s}{s}{s}{s}{s} -> {s}\n", .{
            op.who,                                       op.bm,                   op.bn,         op.bk,     op.nsg,  @tagName(op.types), if (op.trans_r) "" else " w[k,n]", if (op.macc) " macc" else "", if (op.dt2 != null) " +" else "", op.dt2 orelse "",
            c.cap_min,                                    c.cap_max,               op.cap,        c.used,    @as(usize, @intCast(op.bm * op.bn)), c.spare, c.outside, c.dups, yes(bij), yes(fits),
            if (op.dt2 != null) ", second map " else "", if (op.dt2 != null) yes(map2) else "", if (op.hand == .swiglu4) ", SwiGLU runs of 4 " else "", if (op.hand == .swiglu4) yes(hand) else "", if (good) "ok" else "FAIL",
        });
        if (!good) {
            ok = false;
            bad += 1;
        }
        if (op.hand == .swiglu4 and w8a8_rec == null) {
            w8a8_rec = p;
            w8a8_op = op;
            keep = true;
        }
    }

    // The one-simdgroup 16 x 32 x 16 fragments (BaseNAXFrag; glm53's served QK and PV, its int8 MoE): left, right and
    // destination against the hand map; the int8 map equals the bf16 one; the wider forms' destinations counted.
    const qk: Op = .{ .who = "1-SG QK", .bm = 16, .bn = 32, .bk = 16, .nsg = 0, .trans_r = true, .relaxed = true, .macc = true, .types = .bf16_f32 };
    const pv: Op = .{ .who = "1-SG PV", .bm = 16, .bn = 32, .bk = 16, .nsg = 0, .trans_r = false, .relaxed = true, .macc = true, .types = .half_bf16_f32 };
    const qi: Op = .{ .who = "1-SG int8", .bm = 16, .bn = 32, .bk = 16, .nsg = 0, .trans_r = true, .relaxed = true, .macc = true, .types = .i8_i32 };
    const pq = try probe(qk, 1, s);
    defer gpa.free(pq);
    const pp = try probe(pv, 1, s);
    defer gpa.free(pp);
    const pi = try probe(qi, 1, s);
    defer gpa.free(pi);
    const all3 = [_]usize{ 0, 1, 2 };
    for ([_]struct { op: Op, p: []const i32, pv: bool }{ .{ .op = qk, .p = pq, .pv = false }, .{ .op = pv, .p = pp, .pv = true }, .{ .op = qi, .p = pi, .pv = false } }) |f| {
        const c = try count(f.p, 32, 2, 16, 32);
        const m = fragMatches(f.p, f.pv, false, &all3);
        const good = c.bijective(16, 32) and m;
        std.debug.print("gpu-nax mpp layout {s} 16x32x16 {s}: destination {d} used of 512, {d} spare: outputs {s}; left, right and destination = the hand map {s} -> {s}\n", .{ f.op.who, @tagName(f.op.types), c.used, c.spare, yes(c.bijective(16, 32)), yes(m), if (good) "ok" else "FAIL" });
        if (!good) {
            ok = false;
            bad += 1;
        }
    }
    const i8same = blk: {
        for (0..32) |t| for (0..3) |r| if (!std.mem.eql(i32, rec(pq, t, r), rec(pi, t, r))) break :blk false;
        break :blk true;
    };
    std.debug.print("gpu-nax mpp layout 1-SG 16x32x16: the int8 map = the bf16 map {s}\n", .{yes(i8same)});
    if (!i8same) {
        ok = false;
        bad += 1;
    }
    for ([_]Op{
        .{ .who = "1-SG QK k32", .bm = 16, .bn = 32, .bk = 32, .nsg = 0, .trans_r = true, .relaxed = true, .macc = true, .types = .bf16_f32 },
        .{ .who = "1-SG PV n64", .bm = 16, .bn = 64, .bk = 16, .nsg = 0, .trans_r = false, .relaxed = true, .macc = true, .types = .half_bf16_f32 },
        .{ .who = "1-SG PV k32", .bm = 16, .bn = 32, .bk = 32, .nsg = 0, .trans_r = false, .relaxed = true, .macc = true, .types = .half_bf16_f32 },
    }) |op| {
        const p = try probe(op, 1, s);
        defer gpa.free(p);
        const c = try count(p, 32, 2, op.bm, op.bn);
        const dest = [_]usize{2};
        std.debug.print("gpu-nax mpp layout {s} {d}x{d}x{d}: destination {d} used of {d}, {d} spare: outputs {s}; destination = the hand map: {s} (not served; printed)\n", .{ op.who, op.bm, op.bn, op.bk, c.used, @as(usize, @intCast(op.bm * op.bn)), c.spare, yes(c.bijective(op.bm, op.bn)), if (fragMatches(p, op.types == .half_bf16_f32, false, &dest)) "yes" else "no" });
        if (!c.bijective(op.bm, op.bn)) {
            ok = false;
            bad += 1;
        }
    }

    // The plants: each must fail its check.
    const wr = w8a8_rec orelse return error.NoW8a8Op;
    const wth = threadsOf(w8a8_op);
    const dup = try gpa.dupe(i32, wr);
    defer gpa.free(dup);
    {
        // Thread 1's first element given thread 0's first element's coordinates.
        dup[1 * 3 * REC + 1] = dup[1];
    }
    const pc = try count(dup, wth, 0, w8a8_op.bm, w8a8_op.bn);
    const caught_dup = !pc.bijective(w8a8_op.bm, w8a8_op.bn);
    const wc = try count(wr, wth, 0, w8a8_op.bm, w8a8_op.bn);
    const caught_cap = !fitsCap(wc, wc.cap_max - 1);
    const caught_late = !swiglu4(wr, wth, true);
    const caught_swap = !fragMatches(pq, false, true, &all3);
    std.debug.print("gpu-nax mpp layout plants: a duplicated coordinate {s}; CAP one under the capacity {s}; SwiGLU runs one column late {s}; the fragment map's lane row and column bits swapped {s}\n", .{
        if (caught_dup) "caught" else "MISSED", if (caught_cap) "caught" else "MISSED", if (caught_late) "caught" else "MISSED", if (caught_swap) "caught" else "MISSED",
    });
    std.debug.print("gpu-nax mpp layout: {d} ops with spare (unused) elements; {d} failed\n", .{ spare_ops, bad });
    try std.testing.expect(caught_dup and caught_cap and caught_late and caught_swap);
    try std.testing.expect(ok);
}
