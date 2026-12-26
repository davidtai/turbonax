// SPDX-License-Identifier: Apache-2.0
//! Pure-Quicksilver host layout helpers + fail-closed OpContract dispatchers for `lane_qmm`:
//!   - `packScalesHost` / `tileWeightHost` / `splitK` / `coopFor`
//!   - `encodeLaneQmmPlain` / `encodeLaneQmmTiled` (routes `LaneQmmNarrowCore` / `LaneQmmCoopCore`)
//!   - `encodeLaneQmmTiledPrefill` (`LaneQmmTiledPrefillCore`)
//!   - `encodeLaneQmmInt8Quant` (`LaneQmmInt8QuantCore`)
//!   - `encodeLaneQmmInt8Prefill` (`LaneQmmInt8PrefillCore`)

const std = @import("std");
const qs = @import("quicksilver");
const fusion = @import("quickgroup_fusion");
const gen = @import("turbonax_fusion_generated");
const graphs = @import("graphs.zig");

const op_contract = qs.op_contract;

pub const MAX_ROWS: u32 = 128;
pub const LaneQmmParams = graphs.LaneQmmParams;
pub const LanePrefillParams = graphs.LanePrefillParams;
pub const LaneInt8QuantParams = graphs.LaneInt8QuantParams;

pub const DispatchResult = struct {
    grid: [3]u32,
    tg: [3]u32,
    max_tg_threads: u32,
    bundle_index: usize,
};

pub const DispatchError = error{
    OccupancyFloorViolated,
} || op_contract.Error || qs.Error;

const Route = enum(u8) { metal };

/// K slices for an `(n, k)` weight: fixed by the shape only, matching v1 `lane_qmm.splitK`.
pub fn splitK(n: u32, k: u32) u32 {
    const tiles = (n + 31) / 32;
    var sk: u32 = 1;
    while (sk < 8 and tiles * sk < 1024 and (k / 64) / (sk * 2) >= 8) {
        sk *= 2;
    }
    return sk;
}

pub fn skShift(sk: u32) u32 {
    return switch (sk) {
        1 => 0,
        2 => 1,
        4 => 2,
        8 => 3,
        else => unreachable,
    };
}

pub fn coopFor(bits: u32, n: u32) bool {
    return bits == 4 and (n % 64) == 0;
}

/// Host helper: packs `[N, KG]` scales and `[N, KG]` biases (raw u16 bf16 bits) into
/// group-major interleaved `sb_t [KG, N, 2]` (`2 * KG * N` u16 elements).
pub fn packScalesHost(scales: []const u16, biases: []const u16, sb_t: []u16, n: usize, kg: usize) void {
    std.debug.assert(scales.len == n * kg and biases.len == n * kg and sb_t.len == 2 * n * kg);
    for (0..kg) |g| {
        for (0..n) |row| {
            const idx = (g * n + row) * 2;
            sb_t[idx + 0] = scales[row * kg + g];
            sb_t[idx + 1] = biases[row * kg + g];
        }
    }
}

/// Host helper: reorders `[N, KW]` weight + `[N, KG]` scales/biases (`GS = 64`, `KG % 2 == 0`,
/// `N % 32 == 0`) into v1 `tileInPlace` layout:
///   - `w_tiled`: `[N/nt, KG, nt, 2*bits]` u32 words (`nt = 64` if `bits == 4 and N % 64 == 0` else `32`)
///   - `st_out`: first `KG/2` groups of interleaved `(s, b)` bf16 pairs (`[KG/2, N, 2]`)
///   - `bt_out`: second `KG/2` groups of interleaved `(s, b)` bf16 pairs (`[KG/2, N, 2]`)
pub fn tileWeightHost(
    w_src: []const u32,
    scales: []const u16,
    biases: []const u16,
    w_tiled: []u32,
    st_out: []u16,
    bt_out: []u16,
    n: usize,
    k: usize,
    bits: u32,
) u32 {
    const kg = k / 64;
    const wpg: usize = @intCast(2 * bits);
    const kw = kg * wpg;
    const nt: usize = if (bits == 4 and (n % 64) == 0) 64 else 32;
    std.debug.assert((n % nt) == 0 and (kg % 2) == 0);
    std.debug.assert(w_src.len == n * kw and w_tiled.len == n * kw);
    std.debug.assert(scales.len == n * kg and biases.len == n * kg);
    std.debug.assert(st_out.len == n * kg and bt_out.len == n * kg);

    const n_tiles = n / nt;
    for (0..n_tiles) |ti| {
        for (0..kg) |g| {
            for (0..nt) |c| {
                const row = ti * nt + c;
                const src_off = row * kw + g * wpg;
                const dst_off = ((ti * kg + g) * nt + c) * wpg;
                @memcpy(w_tiled[dst_off..][0..wpg], w_src[src_off..][0..wpg]);
            }
        }
    }
    const half_kg = kg / 2;
    for (0..half_kg) |g| {
        for (0..n) |row| {
            const idx = (g * n + row) * 2;
            st_out[idx + 0] = scales[row * kg + g];
            st_out[idx + 1] = biases[row * kg + g];
            bt_out[idx + 0] = scales[row * kg + half_kg + g];
            bt_out[idx + 1] = biases[row * kg + half_kg + g];
        }
    }
    return @intCast(nt);
}

fn slotIndex(comptime root: fusion.tree.Root, comptime name: []const u8) u32 {
    return comptime blk: {
        const abi = fusion.params.deriveRootAbiLayout(root, .metal);
        for (abi.buffers) |b| if (std.mem.eql(u8, b.name, name)) break :blk b.index;
        @compileError("missing buffer slot: " ++ name);
    };
}

fn paramsSlot(comptime root: fusion.tree.Root) u32 {
    return comptime fusion.params.deriveRootAbiLayout(root, .metal).params_buffer_index;
}

fn makeBundle(comptime name: []const u8) qs.KernelBundle {
    return .{
        .fn_name_z = @field(gen, name ++ "_metal_fn"),
        .msl_source = @field(gen, name ++ "_metal_msl"),
        .math_mode = @field(gen, name ++ "_metal_math_mode"),
    };
}

pub fn allServedBundles() []const qs.KernelBundle {
    const S = struct {
        const list = [_]qs.KernelBundle{
            // 0..15: narrow plain (bits 4,5,6,8 x gs 32,64 x tmr 1,2)
            makeBundle("lane_narrow_plain_b4_g32_t1"),
            makeBundle("lane_narrow_plain_b4_g32_t2"),
            makeBundle("lane_narrow_plain_b4_g64_t1"),
            makeBundle("lane_narrow_plain_b4_g64_t2"),
            makeBundle("lane_narrow_plain_b5_g32_t1"),
            makeBundle("lane_narrow_plain_b5_g32_t2"),
            makeBundle("lane_narrow_plain_b5_g64_t1"),
            makeBundle("lane_narrow_plain_b5_g64_t2"),
            makeBundle("lane_narrow_plain_b6_g32_t1"),
            makeBundle("lane_narrow_plain_b6_g32_t2"),
            makeBundle("lane_narrow_plain_b6_g64_t1"),
            makeBundle("lane_narrow_plain_b6_g64_t2"),
            makeBundle("lane_narrow_plain_b8_g32_t1"),
            makeBundle("lane_narrow_plain_b8_g32_t2"),
            makeBundle("lane_narrow_plain_b8_g64_t1"),
            makeBundle("lane_narrow_plain_b8_g64_t2"),
            // 16..23: narrow tiled (bits 4,5,6,8 x tmr 1,2)
            makeBundle("lane_narrow_tiled_b4_g64_t1"),
            makeBundle("lane_narrow_tiled_b4_g64_t2"),
            makeBundle("lane_narrow_tiled_b5_g64_t1"),
            makeBundle("lane_narrow_tiled_b5_g64_t2"),
            makeBundle("lane_narrow_tiled_b6_g64_t1"),
            makeBundle("lane_narrow_tiled_b6_g64_t2"),
            makeBundle("lane_narrow_tiled_b8_g64_t1"),
            makeBundle("lane_narrow_tiled_b8_g64_t2"),
            // 24..31: coop plain (sk4: g32t1,g32t2,g64t1,g64t2; sk8: g32t1,g32t2,g64t1,g64t2)
            makeBundle("lane_coop_plain_g32_t1_sk4"),
            makeBundle("lane_coop_plain_g32_t2_sk4"),
            makeBundle("lane_coop_plain_g64_t1_sk4"),
            makeBundle("lane_coop_plain_g64_t2_sk4"),
            makeBundle("lane_coop_plain_g32_t1_sk8"),
            makeBundle("lane_coop_plain_g32_t2_sk8"),
            makeBundle("lane_coop_plain_g64_t1_sk8"),
            makeBundle("lane_coop_plain_g64_t2_sk8"),
            // 32..35: coop tiled (sk4: t1,t2; sk8: t1,t2)
            makeBundle("lane_coop_tiled_g64_t1_sk4"),
            makeBundle("lane_coop_tiled_g64_t2_sk4"),
            makeBundle("lane_coop_tiled_g64_t1_sk8"),
            makeBundle("lane_coop_tiled_g64_t2_sk8"),
            // 36..43: tiled prefill (bits 4,5,6,8 x bm 32,64)
            makeBundle("lane_prefill_b4_bm32"),
            makeBundle("lane_prefill_b4_bm64"),
            makeBundle("lane_prefill_b5_bm32"),
            makeBundle("lane_prefill_b5_bm64"),
            makeBundle("lane_prefill_b6_bm32"),
            makeBundle("lane_prefill_b6_bm64"),
            makeBundle("lane_prefill_b8_bm32"),
            makeBundle("lane_prefill_b8_bm64"),
            // 44..48: int8 quant (2) + int8 prefill (3)
            makeBundle("lane_int8_quant_b4"),
            makeBundle("lane_int8_quant_b68"),
            makeBundle("lane_int8_prefill_b4"),
            makeBundle("lane_int8_prefill_b6"),
            makeBundle("lane_int8_prefill_b8"),
        };
    };
    return &S.list;
}

fn bitsIdx(bits: u32) usize {
    return switch (bits) {
        4 => 0,
        5 => 1,
        6 => 2,
        8 => 3,
        else => unreachable,
    };
}

fn selectPlainBundleIdx(bits: u32, gs: u32, tmr_is_2: bool, coop: bool, sk: u32) usize {
    const tmr_idx: usize = if (tmr_is_2) 1 else 0;
    const gs_idx: usize = if (gs == 32) 0 else 1;
    return if (coop)
        24 + (if (sk > 4) @as(usize, 4) else @as(usize, 0)) + gs_idx * 2 + tmr_idx
    else
        bitsIdx(bits) * 4 + gs_idx * 2 + tmr_idx;
}

fn selectPlainBundle(bits: u32, gs: u32, tmr_is_2: bool, coop: bool, sk: u32) qs.KernelBundle {
    return allServedBundles()[selectPlainBundleIdx(bits, gs, tmr_is_2, coop, sk)];
}

fn selectTiledLaneBundleIdx(bits: u32, tmr_is_2: bool, coop: bool, sk: u32) usize {
    const tmr_idx: usize = if (tmr_is_2) 1 else 0;
    return if (coop)
        32 + (if (sk > 4) @as(usize, 2) else @as(usize, 0)) + tmr_idx
    else
        16 + bitsIdx(bits) * 2 + tmr_idx;
}

fn selectTiledLaneBundle(bits: u32, tmr_is_2: bool, coop: bool, sk: u32) qs.KernelBundle {
    return allServedBundles()[selectTiledLaneBundleIdx(bits, tmr_is_2, coop, sk)];
}

fn selectPrefillBundleIdx(bits: u32, bm64: bool) usize {
    const bm_idx: usize = if (bm64) 1 else 0;
    return 36 + bitsIdx(bits) * 2 + bm_idx;
}

fn selectPrefillBundle(bits: u32, bm64: bool) qs.KernelBundle {
    return allServedBundles()[selectPrefillBundleIdx(bits, bm64)];
}

fn selectInt8QuantBundleIdx(bits: u32) usize {
    return if (bits == 4) 44 else 45;
}

fn selectInt8QuantBundle(bits: u32) qs.KernelBundle {
    return allServedBundles()[selectInt8QuantBundleIdx(bits)];
}

fn selectInt8PrefillBundleIdx(bits: u32) usize {
    return switch (bits) {
        4 => 46,
        6 => 47,
        8 => 48,
        else => unreachable,
    };
}

fn selectInt8PrefillBundle(bits: u32) qs.KernelBundle {
    return allServedBundles()[selectInt8PrefillBundleIdx(bits)];
}

comptime {
    @setEvalBranchQuota(50_000);
    const bits_all = [_]u32{ 4, 5, 6, 8 };
    const bits_tags = [_][]const u8{ "_b4_", "_b5_", "_b6_", "_b8_" };
    const gs_all = [_]u32{ 32, 64 };
    const gs_tags = [_][]const u8{ "_g32_", "_g64_" };
    for (bits_all, bits_tags) |b, bt| {
        for (gs_all, gs_tags) |g, gt| {
            for ([_]bool{ false, true }) |t2| {
                const tt = if (t2) "_t2" else "_t1";
                const bn = selectPlainBundle(b, g, t2, false, 1).fn_name_z;
                if (std.mem.indexOf(u8, bn, "lane_narrow_plain") == null or
                    std.mem.indexOf(u8, bn, bt) == null or
                    std.mem.indexOf(u8, bn, gt) == null or
                    std.mem.indexOf(u8, bn, tt) == null)
                {
                    @compileError("lane_narrow_plain bundle mismatch: " ++ bn);
                }
            }
        }
        for ([_]bool{ false, true }) |t2| {
            const tt = if (t2) "_t2" else "_t1";
            const btiled = selectTiledLaneBundle(b, t2, false, 1).fn_name_z;
            if (std.mem.indexOf(u8, btiled, "lane_narrow_tiled") == null or
                std.mem.indexOf(u8, btiled, bt) == null or
                std.mem.indexOf(u8, btiled, tt) == null)
            {
                @compileError("lane_narrow_tiled bundle mismatch: " ++ btiled);
            }
        }
        for ([_]bool{ false, true }) |bm64| {
            const bmt = if (bm64) "_bm64" else "_bm32";
            const bp = selectPrefillBundle(b, bm64).fn_name_z;
            if (std.mem.indexOf(u8, bp, "lane_prefill") == null or
                std.mem.indexOf(u8, bp, bt) == null or
                std.mem.indexOf(u8, bp, bmt) == null)
            {
                @compileError("lane_prefill bundle mismatch: " ++ bp);
            }
        }
    }
    for (gs_all, gs_tags) |g, gt| {
        for ([_]bool{ false, true }) |t2| {
            const tt = if (t2) "_t2_" else "_t1_";
            for ([_]u32{ 4, 8 }) |sk| {
                const skt = if (sk > 4) "_sk8" else "_sk4";
                const bc = selectPlainBundle(4, g, t2, true, sk).fn_name_z;
                if (std.mem.indexOf(u8, bc, "lane_coop_plain") == null or
                    std.mem.indexOf(u8, bc, gt) == null or
                    std.mem.indexOf(u8, bc, tt) == null or
                    std.mem.indexOf(u8, bc, skt) == null)
                {
                    @compileError("lane_coop_plain bundle mismatch: " ++ bc);
                }
            }
        }
    }
    for ([_]bool{ false, true }) |t2| {
        const tt = if (t2) "_t2_" else "_t1_";
        for ([_]u32{ 4, 8 }) |sk| {
            const skt = if (sk > 4) "_sk8" else "_sk4";
            const bct = selectTiledLaneBundle(4, t2, true, sk).fn_name_z;
            if (std.mem.indexOf(u8, bct, "lane_coop_tiled") == null or
                std.mem.indexOf(u8, bct, tt) == null or
                std.mem.indexOf(u8, bct, skt) == null)
            {
                @compileError("lane_coop_tiled bundle mismatch: " ++ bct);
            }
        }
    }
    if (std.mem.indexOf(u8, selectInt8QuantBundle(4).fn_name_z, "lane_int8_quant_b4") == null)
        @compileError("lane_int8_quant_b4 mismatch");
    if (std.mem.indexOf(u8, selectInt8QuantBundle(6).fn_name_z, "lane_int8_quant_b68") == null)
        @compileError("lane_int8_quant_b68 mismatch");
    if (std.mem.indexOf(u8, selectInt8PrefillBundle(4).fn_name_z, "lane_int8_prefill_b4") == null)
        @compileError("lane_int8_prefill_b4 mismatch");
    if (std.mem.indexOf(u8, selectInt8PrefillBundle(6).fn_name_z, "lane_int8_prefill_b6") == null)
        @compileError("lane_int8_prefill_b6 mismatch");
    if (std.mem.indexOf(u8, selectInt8PrefillBundle(8).fn_name_z, "lane_int8_prefill_b8") == null)
        @compileError("lane_int8_prefill_b8 mismatch");
}

// ── 1. Plain Lane QMM (narrow or coop) ──────────────────────────────────────

pub const PlainSpec = struct {
    x_in: qs.Tensor,
    w_q: qs.Tensor,
    /// Interleaved group-major `(s, b)` bf16 pairs `[K/GS, N, 2]` (or `[K/GS, 2*N]` / flat `2*N*K/GS`).
    sb_t: qs.Tensor,
    y_out: qs.Tensor,
    bits: u32,
    group_size: u32,
    /// Optional explicit override for narrow vs coop (null = automatic `bits == 4 and N % 64 == 0`).
    force_narrow: bool = false,
};

const PlainArg = enum(u8) { x_in, w_q, sb_t, y_out };
const PlainMeta = struct { bits: u32, group_size: u32, force_narrow: bool };
const LaneDims = struct { m: u32, n: u32, k: u32, bits: u32, gs: u32, sk: u32, coop: bool };

fn validatePlain(facts: *const op_contract.Facts(PlainArg), meta: PlainMeta) op_contract.Error!op_contract.Need(PlainArg, LaneDims) {
    if (meta.bits != 4 and meta.bits != 5 and meta.bits != 6 and meta.bits != 8) return error.InvalidShape;
    if (meta.group_size != 32 and meta.group_size != 64) return error.InvalidShape;
    const xf = facts.get(.x_in) orelse return error.InvalidShape;
    const wf = facts.get(.w_q) orelse return error.InvalidShape;
    const sbf = facts.get(.sb_t) orelse return error.InvalidShape;
    const yf = facts.get(.y_out) orelse return error.InvalidShape;

    const m = try op_contract.checkedPosDimU32(xf.shape[0]);
    const k = try op_contract.checkedPosDimU32(xf.shape[1]);
    const n = try op_contract.checkedPosDimU32(wf.shape[0]);
    if (m > MAX_ROWS or (k % 64) != 0 or (n % 4) != 0) return error.InvalidShape;
    const kw = (k * meta.bits) / 32;
    const kg = k / meta.group_size;
    if (wf.shape[1] != kw) return error.InvalidShape;
    if (yf.shape[0] != m or yf.shape[1] != n) return error.InvalidShape;
    const sb_elems = try op_contract.checkedMulU64(try op_contract.checkedMulU64(kg, n), 2);
    const coop = !meta.force_narrow and coopFor(meta.bits, n);
    // Narrow reads `sb_t` via `device uint4*` (16 B) and writes `y_out` via `vec<bfloat,4>` (8 B);
    // coop reads `sb_t` via `device uint32_t*` (4 B) and writes scalar `bfloat` (2 B).
    const sb_align: usize = if (coop) 4 else 16;
    const y_align: usize = if (coop) 2 else 8;
    if (!op_contract.isByteOffsetAligned(xf, 2) or
        !op_contract.isByteOffsetAligned(wf, 4) or
        !op_contract.isByteOffsetAligned(sbf, sb_align) or
        !op_contract.isByteOffsetAligned(yf, y_align))
    {
        return error.InvalidShape;
    }

    return .{
        .dims = .{
            .m = m,
            .n = n,
            .k = k,
            .bits = meta.bits,
            .gs = meta.group_size,
            .sk = splitK(n, k),
            .coop = coop,
        },
        .elems = .init(.{
            .x_in = try op_contract.checkedMulU64(m, k),
            .w_q = try op_contract.checkedMulU64(n, kw),
            .sb_t = sb_elems,
            .y_out = try op_contract.checkedMulU64(m, n),
        }),
    };
}

const PLAIN_CONTRACT: op_contract.OpContract(PlainArg, Route, PlainMeta, LaneDims) = .{
    .args = .init(.{
        .x_in = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .w_q = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.uint32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .sb_t = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.range(1, 3), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .at_least, .in_place_with = null },
        .y_out = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
    }),
    .kernels = .init(.{ .metal = &.{
        gen.lane_narrow_plain_b4_g32_t1_metal_fn,
        gen.lane_narrow_plain_b4_g32_t2_metal_fn,
        gen.lane_narrow_plain_b4_g64_t1_metal_fn,
        gen.lane_narrow_plain_b4_g64_t2_metal_fn,
        gen.lane_narrow_plain_b5_g32_t1_metal_fn,
        gen.lane_narrow_plain_b5_g32_t2_metal_fn,
        gen.lane_narrow_plain_b5_g64_t1_metal_fn,
        gen.lane_narrow_plain_b5_g64_t2_metal_fn,
        gen.lane_narrow_plain_b6_g32_t1_metal_fn,
        gen.lane_narrow_plain_b6_g32_t2_metal_fn,
        gen.lane_narrow_plain_b6_g64_t1_metal_fn,
        gen.lane_narrow_plain_b6_g64_t2_metal_fn,
        gen.lane_narrow_plain_b8_g32_t1_metal_fn,
        gen.lane_narrow_plain_b8_g32_t2_metal_fn,
        gen.lane_narrow_plain_b8_g64_t1_metal_fn,
        gen.lane_narrow_plain_b8_g64_t2_metal_fn,
        gen.lane_coop_plain_g32_t1_sk4_metal_fn,
        gen.lane_coop_plain_g32_t2_sk4_metal_fn,
        gen.lane_coop_plain_g64_t1_sk4_metal_fn,
        gen.lane_coop_plain_g64_t2_sk4_metal_fn,
        gen.lane_coop_plain_g32_t1_sk8_metal_fn,
        gen.lane_coop_plain_g32_t2_sk8_metal_fn,
        gen.lane_coop_plain_g64_t1_sk8_metal_fn,
        gen.lane_coop_plain_g64_t2_sk8_metal_fn,
    } }),
    .dims = validatePlain,
};

fn compilePipelineFc(
    dev: qs.Device,
    pcache: *qs.PipelineCache,
    bundle: qs.KernelBundle,
    fc: *const qs.FnConstants,
) DispatchError!qs.Pipeline {
    if (dev.vt.kind != .metal) return error.UnsupportedOperation;
    const target = bundle.sourceFor(dev.vt.kind) orelse return error.UnsupportedOperation;
    return pcache.getOrCompileStaticFc(dev, target.lang, target.src, bundle.fn_name_z, bundle.math_mode, fc);
}

pub fn encodeLaneQmmPlain(
    dev: qs.Device,
    pcache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: PlainSpec,
) DispatchError!DispatchResult {
    const facts: op_contract.Facts(PlainArg) = .init(.{
        .x_in = spec.x_in.facts(),
        .w_q = spec.w_q.facts(),
        .sb_t = spec.sb_t.facts(),
        .y_out = spec.y_out.facts(),
    });
    const v = try op_contract.validate(&PLAIN_CONTRACT, .metal, &facts, .{
        .bits = spec.bits,
        .group_size = spec.group_size,
        .force_narrow = spec.force_narrow,
    });
    const d = v.dims;
    const bundle_idx = selectPlainBundleIdx(d.bits, d.gs, d.m > 16, d.coop, d.sk);
    const fc_base: u16 = if (d.coop) 6 else 0;
    var fc: qs.FnConstants = .none;
    try fc.putInt32(fc_base + 0, @intCast(d.n));
    try fc.putInt32(fc_base + 1, @intCast(d.k));
    try fc.putUint32(fc_base + 2, d.sk);
    try fc.putUint32(fc_base + 3, skShift(d.sk));
    const pso = try compilePipelineFc(dev, pcache, allServedBundles()[bundle_idx], &fc);
    const width: u32 = if (d.coop) 64 else 32;
    const tg_x = width * d.sk;
    if (pso.max_tg_threads < tg_x) return error.OccupancyFloorViolated;

    const root = graphs.graph_lane_narrow_plain_b4_g32_t1.single;
    const block: u32 = if (d.m <= 16) 16 else 32;
    const p: LaneQmmParams = .{ .m_dim = d.m };
    const grid: [3]u32 = .{ (d.n + width - 1) / width, (d.m + block - 1) / block, 1 };
    const tg: [3]u32 = .{ tg_x, 1, 1 };

    try enc.bindPipeline(v.ticket(), pso);
    try enc.setTensorReadOnly(spec.x_in, comptime slotIndex(root, "x_in"));
    try enc.setTensorReadOnly(spec.w_q, comptime slotIndex(root, "w_q"));
    try enc.setTensorReadOnly(spec.sb_t, comptime slotIndex(root, "sb_t"));
    try enc.setTensor(spec.y_out, comptime slotIndex(root, "y_out"));
    try enc.setValue(LaneQmmParams, &p, comptime paramsSlot(root));
    try enc.launchThreadgroups(v.ticket(), grid, tg);
    return .{ .grid = grid, .tg = tg, .max_tg_threads = pso.max_tg_threads, .bundle_index = bundle_idx };
}

// ── 2. Tiled Lane QMM (1..128 rows, GS=64) & Tiled BF16 Prefill ─────────────

pub const TiledSpec = struct {
    x_in: qs.Tensor,
    w_q: qs.Tensor,
    st_in: qs.Tensor,
    bt_in: qs.Tensor,
    y_out: qs.Tensor,
    bits: u32,
    n_tot: u32,
    r0: u32 = 0,
    /// Tile column width used by `tileWeightHost` (`32` or `64`).
    nt: u32,
};

const TiledArg = enum(u8) { x_in, w_q, st_in, bt_in, y_out };
const TiledMeta = struct { bits: u32, n_tot: u32, r0: u32, nt: u32, allow_prefill: bool, force_prefill: bool = false };
const TiledDims = struct { m: u32, n: u32, k: u32, bits: u32, n_tot: u32, r0: u32, nt: u32, sk: u32, lane_mode: bool, coop: bool };

fn validateTiled(facts: *const op_contract.Facts(TiledArg), meta: TiledMeta) op_contract.Error!op_contract.Need(TiledArg, TiledDims) {
    if (meta.bits != 4 and meta.bits != 5 and meta.bits != 6 and meta.bits != 8) return error.InvalidShape;
    if (meta.nt != 32 and meta.nt != 64) return error.InvalidShape;
    const xf = facts.get(.x_in) orelse return error.InvalidShape;
    const wf = facts.get(.w_q) orelse return error.InvalidShape;
    const stf = facts.get(.st_in) orelse return error.InvalidShape;
    const btf = facts.get(.bt_in) orelse return error.InvalidShape;
    const yf = facts.get(.y_out) orelse return error.InvalidShape;

    const m = try op_contract.checkedPosDimU32(xf.shape[0]);
    const k = try op_contract.checkedPosDimU32(xf.shape[1]);
    const n = try op_contract.checkedPosDimU32(yf.shape[1]);
    if (yf.shape[0] != m) return error.InvalidShape;
    if ((k % 128) != 0 or (n % 4) != 0) return error.InvalidShape;
    if (meta.n_tot < meta.r0 + n or (meta.n_tot % meta.nt) != 0) return error.InvalidShape;

    const kw = (k * meta.bits) / 32;
    const kg = k / 64;
    const coop = meta.nt == 64;
    const lane_mode = !meta.force_prefill and m <= MAX_ROWS and (meta.r0 % meta.nt) == 0 and (!coop or (n % 64) == 0);
    if (!meta.allow_prefill and !lane_mode) return error.InvalidShape;

    // Narrow tiled reads `st_in`/`bt_in` via `device uint4*` (16 B) and writes `y_out` via `vec<bfloat,4>` (8 B);
    // coop tiled reads `st_in`/`bt_in` via `device uint32_t*` (4 B) and writes scalar `bfloat` (2 B);
    // tiled prefill reads/writes scalar `bfloat` (2 B).
    const sb_align: usize = if (lane_mode) (if (coop) 4 else 16) else 2;
    const y_align: usize = if (lane_mode and !coop) 8 else 2;
    if (!op_contract.isByteOffsetAligned(xf, 2) or
        !op_contract.isByteOffsetAligned(wf, 4) or
        !op_contract.isByteOffsetAligned(stf, sb_align) or
        !op_contract.isByteOffsetAligned(btf, sb_align) or
        !op_contract.isByteOffsetAligned(yf, y_align))
    {
        return error.InvalidShape;
    }

    return .{
        .dims = .{
            .m = m,
            .n = n,
            .k = k,
            .bits = meta.bits,
            .n_tot = meta.n_tot,
            .r0 = meta.r0,
            .nt = meta.nt,
            .sk = splitK(n, k),
            .lane_mode = lane_mode,
            .coop = coop,
        },
        .elems = .init(.{
            .x_in = try op_contract.checkedMulU64(m, k),
            .w_q = try op_contract.checkedMulU64(meta.n_tot, kw),
            .st_in = try op_contract.checkedMulU64(meta.n_tot, kg),
            .bt_in = try op_contract.checkedMulU64(meta.n_tot, kg),
            .y_out = try op_contract.checkedMulU64(m, n),
        }),
    };
}

const TILED_CONTRACT: op_contract.OpContract(TiledArg, Route, TiledMeta, TiledDims) = .{
    .args = .init(.{
        .x_in = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .w_q = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.range(1, 2), .dtypes = op_contract.DTypeSet.only(.uint32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .at_least, .in_place_with = null },
        .st_in = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.range(1, 3), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .at_least, .in_place_with = null },
        .bt_in = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.range(1, 3), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .at_least, .in_place_with = null },
        .y_out = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
    }),
    .kernels = .init(.{ .metal = &.{
        gen.lane_narrow_tiled_b4_g64_t1_metal_fn,
        gen.lane_narrow_tiled_b4_g64_t2_metal_fn,
        gen.lane_narrow_tiled_b5_g64_t1_metal_fn,
        gen.lane_narrow_tiled_b5_g64_t2_metal_fn,
        gen.lane_narrow_tiled_b6_g64_t1_metal_fn,
        gen.lane_narrow_tiled_b6_g64_t2_metal_fn,
        gen.lane_narrow_tiled_b8_g64_t1_metal_fn,
        gen.lane_narrow_tiled_b8_g64_t2_metal_fn,
        gen.lane_coop_tiled_g64_t1_sk4_metal_fn,
        gen.lane_coop_tiled_g64_t2_sk4_metal_fn,
        gen.lane_coop_tiled_g64_t1_sk8_metal_fn,
        gen.lane_coop_tiled_g64_t2_sk8_metal_fn,
        gen.lane_prefill_b4_bm32_metal_fn,
        gen.lane_prefill_b4_bm64_metal_fn,
        gen.lane_prefill_b5_bm32_metal_fn,
        gen.lane_prefill_b5_bm64_metal_fn,
        gen.lane_prefill_b6_bm32_metal_fn,
        gen.lane_prefill_b6_bm64_metal_fn,
        gen.lane_prefill_b8_bm32_metal_fn,
        gen.lane_prefill_b8_bm64_metal_fn,
    } }),
    .dims = validateTiled,
};

/// Encodes tiled weight QMM at any row count: row-exact lane core (`1..128` aligned) or BF16 prefill.
pub fn encodeLaneQmmTiled(
    dev: qs.Device,
    pcache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: TiledSpec,
) DispatchError!DispatchResult {
    const facts: op_contract.Facts(TiledArg) = .init(.{
        .x_in = spec.x_in.facts(),
        .w_q = spec.w_q.facts(),
        .st_in = spec.st_in.facts(),
        .bt_in = spec.bt_in.facts(),
        .y_out = spec.y_out.facts(),
    });
    const v = try op_contract.validate(&TILED_CONTRACT, .metal, &facts, .{
        .bits = spec.bits,
        .n_tot = spec.n_tot,
        .r0 = spec.r0,
        .nt = spec.nt,
        .allow_prefill = true,
    });
    const d = v.dims;
    if (d.lane_mode) {
        const bundle_idx = selectTiledLaneBundleIdx(d.bits, d.m > 16, d.coop, d.sk);
        const fc_base: u16 = if (d.coop) 6 else 0;
        var fc: qs.FnConstants = .none;
        try fc.putInt32(fc_base + 0, @intCast(d.n));
        try fc.putInt32(fc_base + 1, @intCast(d.k));
        try fc.putUint32(fc_base + 2, d.sk);
        try fc.putUint32(fc_base + 3, skShift(d.sk));
        try fc.putInt32(fc_base + 4, @intCast(d.n_tot));
        try fc.putInt32(fc_base + 5, @intCast(d.r0));
        const pso = try compilePipelineFc(dev, pcache, allServedBundles()[bundle_idx], &fc);
        const width: u32 = if (d.coop) 64 else 32;
        const tg_x = width * d.sk;
        if (pso.max_tg_threads < tg_x) return error.OccupancyFloorViolated;

        const root = graphs.graph_lane_narrow_tiled_b4_g64_t1.single;
        const block: u32 = if (d.m <= 16) 16 else 32;
        const p: LaneQmmParams = .{ .m_dim = d.m };
        const grid: [3]u32 = .{ (d.n + width - 1) / width, (d.m + block - 1) / block, 1 };
        const tg: [3]u32 = .{ tg_x, 1, 1 };

        try enc.bindPipeline(v.ticket(), pso);
        try enc.setTensorReadOnly(spec.x_in, comptime slotIndex(root, "x_in"));
        try enc.setTensorReadOnly(spec.w_q, comptime slotIndex(root, "w_q"));
        try enc.setTensorReadOnly(spec.st_in, comptime slotIndex(root, "st_in"));
        try enc.setTensorReadOnly(spec.bt_in, comptime slotIndex(root, "bt_in"));
        try enc.setTensor(spec.y_out, comptime slotIndex(root, "y_out"));
        try enc.setValue(LaneQmmParams, &p, comptime paramsSlot(root));
        try enc.launchThreadgroups(v.ticket(), grid, tg);
        return .{ .grid = grid, .tg = tg, .max_tg_threads = pso.max_tg_threads, .bundle_index = bundle_idx };
    }
    return encodePrefillWithTicket(dev, pcache, enc, v, spec);
}

/// Directly encodes `LaneQmmTiledPrefillCore` regardless of row count (matches v1 `PREFILL` kernel).
pub fn encodeLaneQmmTiledPrefill(
    dev: qs.Device,
    pcache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: TiledSpec,
) DispatchError!DispatchResult {
    const facts: op_contract.Facts(TiledArg) = .init(.{
        .x_in = spec.x_in.facts(),
        .w_q = spec.w_q.facts(),
        .st_in = spec.st_in.facts(),
        .bt_in = spec.bt_in.facts(),
        .y_out = spec.y_out.facts(),
    });
    const v = try op_contract.validate(&TILED_CONTRACT, .metal, &facts, .{
        .bits = spec.bits,
        .n_tot = spec.n_tot,
        .r0 = spec.r0,
        .nt = spec.nt,
        .allow_prefill = true,
        .force_prefill = true,
    });
    return encodePrefillWithTicket(dev, pcache, enc, v, spec);
}

fn encodePrefillWithTicket(
    dev: qs.Device,
    pcache: *qs.PipelineCache,
    enc: *qs.Encoder,
    v: anytype,
    spec: TiledSpec,
) DispatchError!DispatchResult {
    const d = v.dims;
    const bm: u32 = if (d.m <= 32) 32 else 64;
    const bundle_idx = selectPrefillBundleIdx(d.bits, bm == 64);
    var fc: qs.FnConstants = .none;
    try fc.putInt32(12, @intCast(d.n));
    try fc.putInt32(13, @intCast(d.k));
    try fc.putInt32(14, @intCast(d.n_tot));
    try fc.putInt32(15, @intCast(d.r0));
    try fc.putUint32(16, if (d.nt == 64) 6 else 5);
    const pso = try compilePipelineFc(dev, pcache, allServedBundles()[bundle_idx], &fc);
    if (pso.max_tg_threads < 128) return error.OccupancyFloorViolated;

    const root = graphs.graph_lane_prefill_b4_bm32.single;
    const p: LanePrefillParams = .{ .m_dim = d.m };
    const grid: [3]u32 = .{ (d.n + 63) / 64, (d.m + bm - 1) / bm, 1 };
    const tg: [3]u32 = .{ 128, 1, 1 };

    try enc.bindPipeline(v.ticket(), pso);
    try enc.setTensorReadOnly(spec.x_in, comptime slotIndex(root, "x_in"));
    try enc.setTensorReadOnly(spec.w_q, comptime slotIndex(root, "w_q"));
    try enc.setTensorReadOnly(spec.st_in, comptime slotIndex(root, "st_in"));
    try enc.setTensorReadOnly(spec.bt_in, comptime slotIndex(root, "bt_in"));
    try enc.setTensor(spec.y_out, comptime slotIndex(root, "y_out"));
    try enc.setValue(LanePrefillParams, &p, comptime paramsSlot(root));
    try enc.launchThreadgroups(v.ticket(), grid, tg);
    return .{ .grid = grid, .tg = tg, .max_tg_threads = pso.max_tg_threads, .bundle_index = bundle_idx };
}

// ── 3. Lossy INT8 Quant + Prefill over tiled weights ────────────────────────

pub const Int8QuantSpec = struct {
    x_in: qs.Tensor,
    xq_out: qs.Tensor,
    xs_out: qs.Tensor,
    bits: u32,
};

const Int8QuantArg = enum(u8) { x_in, xq_out, xs_out };
const Int8QuantMeta = struct { bits: u32 };
const Int8QuantDims = struct { m_live: u32, m_pad: u32, k: u32, tx: u32, tg_x: u32, bits: u32 };

fn validateInt8Quant(facts: *const op_contract.Facts(Int8QuantArg), meta: Int8QuantMeta) op_contract.Error!op_contract.Need(Int8QuantArg, Int8QuantDims) {
    if (meta.bits != 4 and meta.bits != 6 and meta.bits != 8) return error.InvalidShape;
    const xf = facts.get(.x_in) orelse return error.InvalidShape;
    const xqf = facts.get(.xq_out) orelse return error.InvalidShape;
    const xsf = facts.get(.xs_out) orelse return error.InvalidShape;

    // `x_in` is loaded via `device metal::vec<bfloat, 8>*` (16 B); `xq_out` via `device uint2*` (8 B); `xs_out` via `device float*` (4 B).
    if (!op_contract.isByteOffsetAligned(xf, 16) or
        !op_contract.isByteOffsetAligned(xqf, 8) or
        !op_contract.isByteOffsetAligned(xsf, 4))
    {
        return error.InvalidShape;
    }

    const m_live = try op_contract.checkedPosDimU32(xf.shape[0]);
    const k = try op_contract.checkedPosDimU32(xf.shape[1]);
    const m_pad = try op_contract.checkedPosDimU32(xqf.shape[0]);
    if ((k % 64) != 0 or m_pad < m_live or (m_pad % 64) != 0) return error.InvalidShape;
    const kg = k / 64;
    if (xqf.shape[1] != k) return error.InvalidShape;
    if (xsf.shape[0] != m_pad or xsf.shape[1] != 2 * kg) return error.InvalidShape;

    const tx = (((k / 8) + 31) / 32) * 32;
    const tg_x = @min(tx, 256);
    if ((tx % tg_x) != 0) return error.InvalidShape;

    return .{
        .dims = .{ .m_live = m_live, .m_pad = m_pad, .k = k, .tx = tx, .tg_x = tg_x, .bits = meta.bits },
        .elems = .init(.{
            .x_in = try op_contract.checkedMulU64(m_live, k),
            .xq_out = try op_contract.checkedMulU64(m_pad, k),
            .xs_out = try op_contract.checkedMulU64(m_pad, 2 * kg),
        }),
    };
}

const INT8_QUANT_CONTRACT: op_contract.OpContract(Int8QuantArg, Route, Int8QuantMeta, Int8QuantDims) = .{
    .args = .init(.{
        .x_in = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .xq_out = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.int8), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .xs_out = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
    }),
    .kernels = .init(.{ .metal = &.{
        gen.lane_int8_quant_b4_metal_fn,
        gen.lane_int8_quant_b68_metal_fn,
    } }),
    .dims = validateInt8Quant,
};

pub fn encodeLaneQmmInt8Quant(
    dev: qs.Device,
    pcache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: Int8QuantSpec,
) DispatchError!DispatchResult {
    const facts: op_contract.Facts(Int8QuantArg) = .init(.{
        .x_in = spec.x_in.facts(),
        .xq_out = spec.xq_out.facts(),
        .xs_out = spec.xs_out.facts(),
    });
    const v = try op_contract.validate(&INT8_QUANT_CONTRACT, .metal, &facts, .{ .bits = spec.bits });
    const d = v.dims;
    const bundle_idx = selectInt8QuantBundleIdx(d.bits);
    var fc: qs.FnConstants = .none;
    try fc.putInt32(17, @intCast(d.k));
    try fc.putUint32(18, d.tg_x);
    const pso = try compilePipelineFc(dev, pcache, allServedBundles()[bundle_idx], &fc);
    if (pso.max_tg_threads < d.tg_x) return error.OccupancyFloorViolated;

    const root = graphs.graph_lane_int8_quant_b4.single;
    const p: LaneInt8QuantParams = .{ .m_live = d.m_live };
    const grid: [3]u32 = .{ d.tx / d.tg_x, d.m_pad, 1 };
    const tg: [3]u32 = .{ d.tg_x, 1, 1 };

    try enc.bindPipeline(v.ticket(), pso);
    try enc.setTensorReadOnly(spec.x_in, comptime slotIndex(root, "x_in"));
    try enc.setTensor(spec.xq_out, comptime slotIndex(root, "xq_out"));
    try enc.setTensor(spec.xs_out, comptime slotIndex(root, "xs_out"));
    try enc.setValue(LaneInt8QuantParams, &p, comptime paramsSlot(root));
    try enc.launchThreadgroups(v.ticket(), grid, tg);
    return .{ .grid = grid, .tg = tg, .max_tg_threads = pso.max_tg_threads, .bundle_index = bundle_idx };
}

pub const Int8PrefillSpec = struct {
    xq_in: qs.Tensor,
    xs_in: qs.Tensor,
    w_q: qs.Tensor,
    st_in: qs.Tensor,
    bt_in: qs.Tensor,
    y_out: qs.Tensor,
    bits: u32,
    n_tot: u32,
    r0: u32 = 0,
    nt: u32,
};

const Int8PrefillArg = enum(u8) { xq_in, xs_in, w_q, st_in, bt_in, y_out };
const Int8PrefillMeta = struct { bits: u32, n_tot: u32, r0: u32, nt: u32 };
const Int8PrefillDims = struct { m: u32, m_pad: u32, n: u32, k: u32, bits: u32, n_tot: u32, r0: u32, nt: u32 };

fn validateInt8Prefill(facts: *const op_contract.Facts(Int8PrefillArg), meta: Int8PrefillMeta) op_contract.Error!op_contract.Need(Int8PrefillArg, Int8PrefillDims) {
    if (meta.bits != 4 and meta.bits != 6 and meta.bits != 8) return error.InvalidShape;
    if (meta.nt != 32 and meta.nt != 64) return error.InvalidShape;
    const xqf = facts.get(.xq_in) orelse return error.InvalidShape;
    const xsf = facts.get(.xs_in) orelse return error.InvalidShape;
    const wf = facts.get(.w_q) orelse return error.InvalidShape;
    const stf = facts.get(.st_in) orelse return error.InvalidShape;
    const btf = facts.get(.bt_in) orelse return error.InvalidShape;
    const yf = facts.get(.y_out) orelse return error.InvalidShape;

    // `xq_in` is loaded via `device uint2*` (8 B); `w_q` via `device uint32_t*` (4 B); `y_out` written via `vec<bfloat, 4>` (8 B).
    if (!op_contract.isByteOffsetAligned(xqf, 8) or
        !op_contract.isByteOffsetAligned(xsf, 4) or
        !op_contract.isByteOffsetAligned(wf, 4) or
        !op_contract.isByteOffsetAligned(stf, 2) or
        !op_contract.isByteOffsetAligned(btf, 2) or
        !op_contract.isByteOffsetAligned(yf, 8))
    {
        return error.InvalidShape;
    }

    const m = try op_contract.checkedPosDimU32(yf.shape[0]);
    const n = try op_contract.checkedPosDimU32(yf.shape[1]);
    const m_pad = try op_contract.checkedPosDimU32(xqf.shape[0]);
    const k = try op_contract.checkedPosDimU32(xqf.shape[1]);
    const expected_mpad = ((m + 63) / 64) * 64;
    if (m_pad != expected_mpad or (n % 64) != 0 or (k % 128) != 0) return error.InvalidShape;
    if (meta.n_tot < meta.r0 + n or (meta.n_tot % meta.nt) != 0) return error.InvalidShape;
    const kg = k / 64;
    if (xsf.shape[0] != m_pad or xsf.shape[1] != 2 * kg) return error.InvalidShape;
    const kw = (k * meta.bits) / 32;

    return .{
        .dims = .{ .m = m, .m_pad = m_pad, .n = n, .k = k, .bits = meta.bits, .n_tot = meta.n_tot, .r0 = meta.r0, .nt = meta.nt },
        .elems = .init(.{
            .xq_in = try op_contract.checkedMulU64(m_pad, k),
            .xs_in = try op_contract.checkedMulU64(m_pad, 2 * kg),
            .w_q = try op_contract.checkedMulU64(meta.n_tot, kw),
            .st_in = try op_contract.checkedMulU64(meta.n_tot, kg),
            .bt_in = try op_contract.checkedMulU64(meta.n_tot, kg),
            .y_out = try op_contract.checkedMulU64(m, n),
        }),
    };
}

const INT8_PREFILL_CONTRACT: op_contract.OpContract(Int8PrefillArg, Route, Int8PrefillMeta, Int8PrefillDims) = .{
    .args = .init(.{
        .xq_in = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.int8), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .xs_in = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .w_q = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.range(1, 2), .dtypes = op_contract.DTypeSet.only(.uint32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .at_least, .in_place_with = null },
        .st_in = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.range(1, 3), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .at_least, .in_place_with = null },
        .bt_in = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.range(1, 3), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .at_least, .in_place_with = null },
        .y_out = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
    }),
    .kernels = .init(.{ .metal = &.{
        gen.lane_int8_prefill_b4_metal_fn,
        gen.lane_int8_prefill_b6_metal_fn,
        gen.lane_int8_prefill_b8_metal_fn,
    } }),
    .dims = validateInt8Prefill,
};

pub fn encodeLaneQmmInt8Prefill(
    dev: qs.Device,
    pcache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: Int8PrefillSpec,
) DispatchError!DispatchResult {
    const facts: op_contract.Facts(Int8PrefillArg) = .init(.{
        .xq_in = spec.xq_in.facts(),
        .xs_in = spec.xs_in.facts(),
        .w_q = spec.w_q.facts(),
        .st_in = spec.st_in.facts(),
        .bt_in = spec.bt_in.facts(),
        .y_out = spec.y_out.facts(),
    });
    const v = try op_contract.validate(&INT8_PREFILL_CONTRACT, .metal, &facts, .{
        .bits = spec.bits,
        .n_tot = spec.n_tot,
        .r0 = spec.r0,
        .nt = spec.nt,
    });
    const d = v.dims;
    const bundle_idx = selectInt8PrefillBundleIdx(d.bits);
    var fc: qs.FnConstants = .none;
    try fc.putInt32(19, @intCast(d.n));
    try fc.putInt32(20, @intCast(d.k));
    try fc.putInt32(21, @intCast(d.n_tot));
    try fc.putInt32(22, @intCast(d.r0));
    try fc.putUint32(23, if (d.nt == 64) 6 else 5);
    const pso = try compilePipelineFc(dev, pcache, allServedBundles()[bundle_idx], &fc);
    if (pso.max_tg_threads < 128) return error.OccupancyFloorViolated;

    const root = graphs.graph_lane_int8_prefill_b4.single;
    const p: LanePrefillParams = .{ .m_dim = d.m };
    const grid: [3]u32 = .{ d.n / 64, d.m_pad / 64, 1 };
    const tg: [3]u32 = .{ 128, 1, 1 };

    try enc.bindPipeline(v.ticket(), pso);
    try enc.setTensorReadOnly(spec.xq_in, comptime slotIndex(root, "xq_in"));
    try enc.setTensorReadOnly(spec.xs_in, comptime slotIndex(root, "xs_in"));
    try enc.setTensorReadOnly(spec.w_q, comptime slotIndex(root, "w_q"));
    try enc.setTensorReadOnly(spec.st_in, comptime slotIndex(root, "st_in"));
    try enc.setTensorReadOnly(spec.bt_in, comptime slotIndex(root, "bt_in"));
    try enc.setTensor(spec.y_out, comptime slotIndex(root, "y_out"));
    try enc.setValue(LanePrefillParams, &p, comptime paramsSlot(root));
    try enc.launchThreadgroups(v.ticket(), grid, tg);
    return .{ .grid = grid, .tg = tg, .max_tg_threads = pso.max_tg_threads, .bundle_index = bundle_idx };
}

test "host: lane_qmm splitK, bundle count, and tileWeightHost" {
    try std.testing.expectEqual(@as(usize, 49), allServedBundles().len);
    try std.testing.expectEqual(@as(u32, 8), splitK(48, 5120));
    try std.testing.expectEqual(@as(u32, 4), splitK(48, 2048));
    try std.testing.expectEqual(@as(u32, 2), splitK(5120, 1024));
    try std.testing.expectEqual(@as(u32, 1), splitK(32768, 5120));
    try std.testing.expectEqual(@as(u32, 8), splitK(1024, 8192));

    // Verify tileWeightHost preserves every word and (s,b) pair.
    const n = 64;
    const k = 128;
    const kg = k / 64;
    const wpg = 8; // 4-bit
    var w_src: [n * kg * wpg]u32 = undefined;
    for (&w_src, 0..) |*v, i| v.* = @intCast(i + 1);
    var sc: [n * kg]u16 = undefined;
    var bi: [n * kg]u16 = undefined;
    for (&sc, 0..) |*v, i| v.* = @intCast(0x3f00 + (i % 128));
    for (&bi, 0..) |*v, i| v.* = @intCast(0xbf00 + (i % 128));
    var w_tiled: [n * kg * wpg]u32 = undefined;
    var st_out: [n * kg]u16 = undefined;
    var bt_out: [n * kg]u16 = undefined;
    const nt = tileWeightHost(&w_src, &sc, &bi, &w_tiled, &st_out, &bt_out, n, k, 4);
    try std.testing.expectEqual(@as(u32, 64), nt);
    // Row 5, group 1, word 3 -> tile 0, g=1, c=5, word 3.
    try std.testing.expectEqual(w_src[5 * (kg * wpg) + 1 * wpg + 3], w_tiled[(1 * 64 + 5) * wpg + 3]);
    try std.testing.expectEqual(sc[5 * kg + 0], st_out[5 * 2 + 0]);
    try std.testing.expectEqual(bi[5 * kg + 1], bt_out[5 * 2 + 1]);

    // Vector-access alignment refusals across all 4 LaneQmm contracts.
    const x_bf16 = op_contract.ArgFacts{ .buffer_id = 1, .byte_offset = 0, .dtype = .bfloat16, .ndim = 2, .shape = .{ 16, 128, 0, 0, 0, 0, 0, 0 }, .strides = .{ 128, 1, 0, 0, 0, 0, 0, 0 } };
    const w_u32 = op_contract.ArgFacts{ .buffer_id = 2, .byte_offset = 0, .dtype = .uint32, .ndim = 2, .shape = .{ 64, 16, 0, 0, 0, 0, 0, 0 }, .strides = .{ 16, 1, 0, 0, 0, 0, 0, 0 } };
    const sb_bf16 = op_contract.ArgFacts{ .buffer_id = 3, .byte_offset = 0, .dtype = .bfloat16, .ndim = 3, .shape = .{ 2, 64, 2, 0, 0, 0, 0, 0 }, .strides = .{ 128, 2, 1, 0, 0, 0, 0, 0 } };
    const st_bf16 = op_contract.ArgFacts{ .buffer_id = 3, .byte_offset = 0, .dtype = .bfloat16, .ndim = 3, .shape = .{ 1, 64, 2, 0, 0, 0, 0, 0 }, .strides = .{ 128, 2, 1, 0, 0, 0, 0, 0 } };
    const bt_bf16 = op_contract.ArgFacts{ .buffer_id = 4, .byte_offset = 0, .dtype = .bfloat16, .ndim = 3, .shape = .{ 1, 64, 2, 0, 0, 0, 0, 0 }, .strides = .{ 128, 2, 1, 0, 0, 0, 0, 0 } };
    const y_bf16 = op_contract.ArgFacts{ .buffer_id = 5, .byte_offset = 0, .dtype = .bfloat16, .ndim = 2, .shape = .{ 16, 64, 0, 0, 0, 0, 0, 0 }, .strides = .{ 64, 1, 0, 0, 0, 0, 0, 0 } };

    // 1. Plain narrow: sb_t requires 16 B (`uint4*`), y_out requires 8 B (`vec<bfloat,4>`).
    const plain_narrow_meta: PlainMeta = .{ .bits = 4, .group_size = 64, .force_narrow = true };
    _ = try op_contract.validate(&PLAIN_CONTRACT, .metal, &.init(.{ .x_in = x_bf16, .w_q = w_u32, .sb_t = sb_bf16, .y_out = y_bf16 }), plain_narrow_meta);
    var sb_bad = sb_bf16;
    sb_bad.byte_offset = 8;
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&PLAIN_CONTRACT, .metal, &.init(.{ .x_in = x_bf16, .w_q = w_u32, .sb_t = sb_bad, .y_out = y_bf16 }), plain_narrow_meta));
    var y_bad = y_bf16;
    y_bad.byte_offset = 4;
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&PLAIN_CONTRACT, .metal, &.init(.{ .x_in = x_bf16, .w_q = w_u32, .sb_t = sb_bf16, .y_out = y_bad }), plain_narrow_meta));
    sb_bad.byte_offset = 16;
    y_bad.byte_offset = 8;
    _ = try op_contract.validate(&PLAIN_CONTRACT, .metal, &.init(.{ .x_in = x_bf16, .w_q = w_u32, .sb_t = sb_bad, .y_out = y_bad }), plain_narrow_meta);

    // 2. Tiled narrow: st_in/bt_in require 16 B (`uint4*`), y_out requires 8 B (`vec<bfloat,4>`).
    const tiled_narrow_meta: TiledMeta = .{ .bits = 4, .n_tot = 64, .r0 = 0, .nt = 32, .allow_prefill = false };
    _ = try op_contract.validate(&TILED_CONTRACT, .metal, &.init(.{ .x_in = x_bf16, .w_q = w_u32, .st_in = st_bf16, .bt_in = bt_bf16, .y_out = y_bf16 }), tiled_narrow_meta);
    var st_bad = st_bf16;
    st_bad.byte_offset = 8;
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&TILED_CONTRACT, .metal, &.init(.{ .x_in = x_bf16, .w_q = w_u32, .st_in = st_bad, .bt_in = bt_bf16, .y_out = y_bf16 }), tiled_narrow_meta));
    var bt_bad = bt_bf16;
    bt_bad.byte_offset = 4;
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&TILED_CONTRACT, .metal, &.init(.{ .x_in = x_bf16, .w_q = w_u32, .st_in = st_bf16, .bt_in = bt_bad, .y_out = y_bf16 }), tiled_narrow_meta));
    var yt_bad = y_bf16;
    yt_bad.byte_offset = 2;
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&TILED_CONTRACT, .metal, &.init(.{ .x_in = x_bf16, .w_q = w_u32, .st_in = st_bf16, .bt_in = bt_bf16, .y_out = yt_bad }), tiled_narrow_meta));

    // 3. Int8Quant: x_in requires 16 B (`vec<bfloat,8>`), xq_out requires 8 B (`uint2*`), xs_out requires 4 B.
    const xq_i8 = op_contract.ArgFacts{ .buffer_id = 6, .byte_offset = 0, .dtype = .int8, .ndim = 2, .shape = .{ 64, 128, 0, 0, 0, 0, 0, 0 }, .strides = .{ 128, 1, 0, 0, 0, 0, 0, 0 } };
    const xs_f32 = op_contract.ArgFacts{ .buffer_id = 7, .byte_offset = 0, .dtype = .float32, .ndim = 2, .shape = .{ 64, 4, 0, 0, 0, 0, 0, 0 }, .strides = .{ 4, 1, 0, 0, 0, 0, 0, 0 } };
    _ = try op_contract.validate(&INT8_QUANT_CONTRACT, .metal, &.init(.{ .x_in = x_bf16, .xq_out = xq_i8, .xs_out = xs_f32 }), .{ .bits = 4 });
    var xq_in_bad = x_bf16;
    xq_in_bad.byte_offset = 8;
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&INT8_QUANT_CONTRACT, .metal, &.init(.{ .x_in = xq_in_bad, .xq_out = xq_i8, .xs_out = xs_f32 }), .{ .bits = 4 }));
    var xq_out_bad = xq_i8;
    xq_out_bad.byte_offset = 4;
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&INT8_QUANT_CONTRACT, .metal, &.init(.{ .x_in = x_bf16, .xq_out = xq_out_bad, .xs_out = xs_f32 }), .{ .bits = 4 }));
    xq_in_bad.byte_offset = 16;
    xq_out_bad.byte_offset = 8;
    _ = try op_contract.validate(&INT8_QUANT_CONTRACT, .metal, &.init(.{ .x_in = xq_in_bad, .xq_out = xq_out_bad, .xs_out = xs_f32 }), .{ .bits = 4 });

    // 4. Int8Prefill: xq_in requires 8 B (`uint2*`), y_out requires 8 B (`vec<bfloat,4>`).
    const i8p_meta: Int8PrefillMeta = .{ .bits = 4, .n_tot = 64, .r0 = 0, .nt = 64 };
    _ = try op_contract.validate(&INT8_PREFILL_CONTRACT, .metal, &.init(.{ .xq_in = xq_i8, .xs_in = xs_f32, .w_q = w_u32, .st_in = st_bf16, .bt_in = bt_bf16, .y_out = y_bf16 }), i8p_meta);
    var i8p_xq_bad = xq_i8;
    i8p_xq_bad.byte_offset = 4;
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&INT8_PREFILL_CONTRACT, .metal, &.init(.{ .xq_in = i8p_xq_bad, .xs_in = xs_f32, .w_q = w_u32, .st_in = st_bf16, .bt_in = bt_bf16, .y_out = y_bf16 }), i8p_meta));
    var i8p_y_bad = y_bf16;
    i8p_y_bad.byte_offset = 4;
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&INT8_PREFILL_CONTRACT, .metal, &.init(.{ .xq_in = xq_i8, .xs_in = xs_f32, .w_q = w_u32, .st_in = st_bf16, .bt_in = bt_bf16, .y_out = i8p_y_bad }), i8p_meta));
    i8p_xq_bad.byte_offset = 8;
    i8p_y_bad.byte_offset = 8;
    _ = try op_contract.validate(&INT8_PREFILL_CONTRACT, .metal, &.init(.{ .xq_in = i8p_xq_bad, .xs_in = xs_f32, .w_q = w_u32, .st_in = st_bf16, .bt_in = bt_bf16, .y_out = i8p_y_bad }), i8p_meta);
}
