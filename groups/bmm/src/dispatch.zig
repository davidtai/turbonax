// SPDX-License-Identifier: Apache-2.0
//! Fail-closed OpContract dispatcher for `BmmBf16Core` (batched BF16 NAX GEMM over strided views).

const std = @import("std");
const qs = @import("quicksilver");
const fusion = @import("quickgroup_fusion");
const gen = @import("turbonax_fusion_generated");
const graphs = @import("graphs.zig");

const op_contract = qs.op_contract;

pub const BmmBf16Params = graphs.BmmBf16Params;
pub const MAX_BATCHES: u32 = 1024;
pub const MAX_K: u32 = 65536;

pub const WLayout = enum { nk, kn };
pub const OutLayout = enum { bmn, mbn };

pub const Schedule = enum {
    m0_128x128_sg16,
    m0_256x128_sg16,
    m0_64x128_sg4,
    m0_128x128_sg8,
    m1_64x128_sg4,

    pub fn bm(self: Schedule) u32 {
        return switch (self) {
            .m0_64x128_sg4, .m1_64x128_sg4 => 64,
            .m0_128x128_sg16, .m0_128x128_sg8 => 128,
            .m0_256x128_sg16 => 256,
        };
    }
    pub fn bn(self: Schedule) u32 {
        _ = self;
        return 128;
    }
    pub fn nsg(self: Schedule) u32 {
        return switch (self) {
            .m0_64x128_sg4, .m1_64x128_sg4 => 4,
            .m0_128x128_sg8 => 8,
            .m0_128x128_sg16, .m0_256x128_sg16 => 16,
        };
    }
};

pub const Config = struct {
    schedule: Schedule,
    swz: u32 = 0,
    order_2d: bool = false,
};

/// Table-selected config matching v1 `tune.pick` + `tune.machineKey` (`bmm_rows`):
/// maps every `applegpu_g17*` GPU (`g17g`, `g17c`, `g17s`, `g17d`) to the `g17d`
/// tuning rows, and returns the fallback (`m0_128x128_sg8`, `swz = 3`) on other GPUs.
pub fn configForArch(arch: []const u8, m: u32, n: u32, k: u32) Config {
    if (std.mem.startsWith(u8, arch, "applegpu_g17")) {
        if (n == 512 and k == 192 and m >= 1024) {
            return .{ .schedule = .m0_128x128_sg16, .swz = 0, .order_2d = false };
        }
        if (n == 256 and k == 512) {
            if (m >= 16384) return .{ .schedule = .m0_64x128_sg4, .swz = 3, .order_2d = false };
            if (m >= 8192) return .{ .schedule = .m0_64x128_sg4, .swz = 3, .order_2d = true };
            if (m >= 4096) return .{ .schedule = .m0_64x128_sg4, .swz = 3, .order_2d = false };
            if (m >= 2048) return .{ .schedule = .m0_256x128_sg16, .swz = 0, .order_2d = false };
            if (m >= 1024) return .{ .schedule = .m0_128x128_sg16, .swz = 0, .order_2d = false };
        }
    }
    return .{ .schedule = .m0_128x128_sg8, .swz = 3, .order_2d = false };
}

/// Convenience wrapper for the `applegpu_g17d` tuning table.
pub fn configFor(m: u32, n: u32, k: u32) Config {
    return configForArch("applegpu_g17d", m, n, k);
}

pub const BmmSpec = struct {
    /// Base buffer for `x` (bf16). Strides are in elements.
    x_in: qs.Tensor,
    /// Base buffer for `w` (bf16). Strides are in elements.
    w_in: qs.Tensor,
    /// Contiguous output buffer (`bf16`, `f16`, or `f32`).
    y_out: qs.Tensor,
    b_dim: u32,
    m_dim: u32,
    n_dim: u32,
    k_dim: u32,
    x_batch_stride: u64,
    x_row_stride: u32,
    x_col_stride: u32,
    w_batch_stride: u64,
    w_stride1: u32,
    w_stride2: u32,
    w_layout: WLayout,
    out_layout: OutLayout,
    config: ?Config = null,
};

pub const DispatchResult = struct {
    grid: [3]u32,
    tg: [3]u32,
    max_tg_threads: u32,
    bundle_index: usize,
};

pub const DispatchError = error{
    InvalidConfig,
    OccupancyFloorViolated,
    GridTooLarge,
} || op_contract.Error || qs.Error;

const Arg = enum(u8) { x_in, w_in, y_out };
const Route = enum(u8) { metal };
const Meta = struct {
    b_dim: u32,
    m_dim: u32,
    n_dim: u32,
    k_dim: u32,
    x_batch_stride: u64,
    x_row_stride: u32,
    x_col_stride: u32,
    w_batch_stride: u64,
    w_stride1: u32,
    w_stride2: u32,
    w_layout: WLayout,
    out_layout: OutLayout,
    cfg: Config,
};
const Dims = struct {
    b: u32,
    m: u32,
    n: u32,
    k: u32,
    y_sb: u64,
    y_sr: u32,
    tgs_x: u32,
    cfg: Config,
};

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
            makeBundle("bmm_bf16_m0_128x128_sg16_nk_bf16"),
            makeBundle("bmm_bf16_m0_128x128_sg16_nk_f16"),
            makeBundle("bmm_bf16_m0_128x128_sg16_nk_f32"),
            makeBundle("bmm_bf16_m0_128x128_sg16_kn_bf16"),
            makeBundle("bmm_bf16_m0_128x128_sg16_kn_f16"),
            makeBundle("bmm_bf16_m0_128x128_sg16_kn_f32"),
            makeBundle("bmm_bf16_m0_256x128_sg16_nk_bf16"),
            makeBundle("bmm_bf16_m0_256x128_sg16_nk_f16"),
            makeBundle("bmm_bf16_m0_256x128_sg16_nk_f32"),
            makeBundle("bmm_bf16_m0_256x128_sg16_kn_bf16"),
            makeBundle("bmm_bf16_m0_256x128_sg16_kn_f16"),
            makeBundle("bmm_bf16_m0_256x128_sg16_kn_f32"),
            makeBundle("bmm_bf16_m0_64x128_sg4_nk_bf16"),
            makeBundle("bmm_bf16_m0_64x128_sg4_nk_f16"),
            makeBundle("bmm_bf16_m0_64x128_sg4_nk_f32"),
            makeBundle("bmm_bf16_m0_64x128_sg4_kn_bf16"),
            makeBundle("bmm_bf16_m0_64x128_sg4_kn_f16"),
            makeBundle("bmm_bf16_m0_64x128_sg4_kn_f32"),
            makeBundle("bmm_bf16_m0_128x128_sg8_nk_bf16"),
            makeBundle("bmm_bf16_m0_128x128_sg8_nk_f16"),
            makeBundle("bmm_bf16_m0_128x128_sg8_nk_f32"),
            makeBundle("bmm_bf16_m0_128x128_sg8_kn_bf16"),
            makeBundle("bmm_bf16_m0_128x128_sg8_kn_f16"),
            makeBundle("bmm_bf16_m0_128x128_sg8_kn_f32"),
            makeBundle("bmm_bf16_m1_64x128_sg4_nk_bf16"),
            makeBundle("bmm_bf16_m1_64x128_sg4_nk_f16"),
            makeBundle("bmm_bf16_m1_64x128_sg4_nk_f32"),
            makeBundle("bmm_bf16_m1_64x128_sg4_kn_bf16"),
            makeBundle("bmm_bf16_m1_64x128_sg4_kn_f16"),
            makeBundle("bmm_bf16_m1_64x128_sg4_kn_f32"),
        };
    };
    return &S.list;
}

pub fn threadgroupsX(cfg: Config, m: u32, n: u32) u64 {
    const bm = cfg.schedule.bm();
    const bn = cfg.schedule.bn();
    const tm: u64 = (m + bm - 1) / bm;
    const tn: u64 = (n + bn - 1) / bn;
    const swz_cap: u64 = @as(u64, 1) << @intCast(cfg.swz);
    const grp = @min(swz_cap, tm);
    const bg = (tm + grp - 1) / grp;
    if (cfg.order_2d) {
        const gc = @min(swz_cap, tn);
        const bc = (tn + gc - 1) / gc;
        return bg * bc * grp * gc;
    }
    return bg * grp * tn;
}

fn validateDims(facts: *const op_contract.Facts(Arg), meta: Meta) op_contract.Error!op_contract.Need(Arg, Dims) {
    const xf = facts.get(.x_in) orelse return error.InvalidShape;
    const wf = facts.get(.w_in) orelse return error.InvalidShape;
    const yf = facts.get(.y_out) orelse return error.InvalidShape;
    const y_align: usize = if (yf.dtype == .float32) 4 else 2;
    if (!op_contract.isByteOffsetAligned(xf, 2) or
        !op_contract.isByteOffsetAligned(wf, 2) or
        !op_contract.isByteOffsetAligned(yf, y_align))
    {
        return error.InvalidShape;
    }

    if (meta.b_dim < 1 or meta.b_dim > MAX_BATCHES) return error.InvalidShape;
    if (meta.m_dim < 1 or meta.n_dim < 1) return error.InvalidShape;
    if (meta.k_dim < 64 or meta.k_dim > MAX_K or (meta.k_dim % 64) != 0) return error.InvalidShape;
    if (meta.x_row_stride > std.math.maxInt(i32) or meta.x_col_stride > std.math.maxInt(i32)) return error.InvalidShape;
    if (meta.w_stride1 > std.math.maxInt(i32) or meta.w_stride2 > std.math.maxInt(i32)) return error.InvalidShape;
    if (meta.cfg.swz > 8) return error.InvalidShape;

    const total_out = try op_contract.checkedMulU64(try op_contract.checkedMulU64(meta.b_dim, meta.m_dim), meta.n_dim);
    if (total_out > std.math.maxInt(i32)) return error.InvalidShape;

    const tgs_x64 = threadgroupsX(meta.cfg, meta.m_dim, meta.n_dim);
    if (tgs_x64 * @as(u64, meta.cfg.schedule.nsg()) * 32 > std.math.maxInt(i32)) return error.InvalidShape;

    const x_b = try op_contract.checkedMulU64(meta.b_dim - 1, meta.x_batch_stride);
    const x_m = try op_contract.checkedMulU64(meta.m_dim - 1, meta.x_row_stride);
    const x_k = try op_contract.checkedMulU64(meta.k_dim - 1, meta.x_col_stride);
    const x_max = try op_contract.checkedAddU64(try op_contract.checkedAddU64(x_b, x_m), try op_contract.checkedAddU64(x_k, 1));

    const w_d1: u64 = if (meta.w_layout == .nk) meta.n_dim else meta.k_dim;
    const w_d2: u64 = if (meta.w_layout == .nk) meta.k_dim else meta.n_dim;
    const w_b = try op_contract.checkedMulU64(meta.b_dim - 1, meta.w_batch_stride);
    const w_1 = try op_contract.checkedMulU64(w_d1 - 1, meta.w_stride1);
    const w_2 = try op_contract.checkedMulU64(w_d2 - 1, meta.w_stride2);
    const w_max = try op_contract.checkedAddU64(try op_contract.checkedAddU64(w_b, w_1), try op_contract.checkedAddU64(w_2, 1));

    const y_sb: u64 = if (meta.out_layout == .bmn) @as(u64, meta.m_dim) * @as(u64, meta.n_dim) else @as(u64, meta.n_dim);
    const y_sr: u32 = if (meta.out_layout == .bmn) meta.n_dim else meta.b_dim * meta.n_dim;

    return .{
        .dims = .{
            .b = meta.b_dim,
            .m = meta.m_dim,
            .n = meta.n_dim,
            .k = meta.k_dim,
            .y_sb = y_sb,
            .y_sr = y_sr,
            .tgs_x = @intCast(tgs_x64),
            .cfg = meta.cfg,
        },
        .elems = .init(.{
            .x_in = x_max,
            .w_in = w_max,
            .y_out = total_out,
        }),
    };
}

const OUT_DTYPES = op_contract.DTypeSet.fromSlice(&.{ .bfloat16, .float16, .float32 });
const ANY_RANK = op_contract.Rank.range(1, 4);

const BMM_CONTRACT: op_contract.OpContract(Arg, Route, Meta, Dims) = .{
    .args = .init(.{
        .x_in = .{ .role = .buffer_ro, .required = true, .rank = ANY_RANK, .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .strided }), .extent = .at_least, .in_place_with = null },
        .w_in = .{ .role = .buffer_ro, .required = true, .rank = ANY_RANK, .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .strided }), .extent = .at_least, .in_place_with = null },
        .y_out = .{ .role = .buffer_wo, .required = true, .rank = ANY_RANK, .dtypes = OUT_DTYPES, .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .at_least, .in_place_with = null },
    }),
    .kernels = .init(.{ .metal = &.{
        gen.bmm_bf16_m0_128x128_sg16_nk_bf16_metal_fn,
        gen.bmm_bf16_m0_128x128_sg16_nk_f16_metal_fn,
        gen.bmm_bf16_m0_128x128_sg16_nk_f32_metal_fn,
        gen.bmm_bf16_m0_128x128_sg16_kn_bf16_metal_fn,
        gen.bmm_bf16_m0_128x128_sg16_kn_f16_metal_fn,
        gen.bmm_bf16_m0_128x128_sg16_kn_f32_metal_fn,
        gen.bmm_bf16_m0_256x128_sg16_nk_bf16_metal_fn,
        gen.bmm_bf16_m0_256x128_sg16_nk_f16_metal_fn,
        gen.bmm_bf16_m0_256x128_sg16_nk_f32_metal_fn,
        gen.bmm_bf16_m0_256x128_sg16_kn_bf16_metal_fn,
        gen.bmm_bf16_m0_256x128_sg16_kn_f16_metal_fn,
        gen.bmm_bf16_m0_256x128_sg16_kn_f32_metal_fn,
        gen.bmm_bf16_m0_64x128_sg4_nk_bf16_metal_fn,
        gen.bmm_bf16_m0_64x128_sg4_nk_f16_metal_fn,
        gen.bmm_bf16_m0_64x128_sg4_nk_f32_metal_fn,
        gen.bmm_bf16_m0_64x128_sg4_kn_bf16_metal_fn,
        gen.bmm_bf16_m0_64x128_sg4_kn_f16_metal_fn,
        gen.bmm_bf16_m0_64x128_sg4_kn_f32_metal_fn,
        gen.bmm_bf16_m0_128x128_sg8_nk_bf16_metal_fn,
        gen.bmm_bf16_m0_128x128_sg8_nk_f16_metal_fn,
        gen.bmm_bf16_m0_128x128_sg8_nk_f32_metal_fn,
        gen.bmm_bf16_m0_128x128_sg8_kn_bf16_metal_fn,
        gen.bmm_bf16_m0_128x128_sg8_kn_f16_metal_fn,
        gen.bmm_bf16_m0_128x128_sg8_kn_f32_metal_fn,
        gen.bmm_bf16_m1_64x128_sg4_nk_bf16_metal_fn,
        gen.bmm_bf16_m1_64x128_sg4_nk_f16_metal_fn,
        gen.bmm_bf16_m1_64x128_sg4_nk_f32_metal_fn,
        gen.bmm_bf16_m1_64x128_sg4_kn_bf16_metal_fn,
        gen.bmm_bf16_m1_64x128_sg4_kn_f16_metal_fn,
        gen.bmm_bf16_m1_64x128_sg4_kn_f32_metal_fn,
    } }),
    .dims = validateDims,
};

fn selectBundleIdx(sched: Schedule, wl: WLayout, out_dt: qs.DType) usize {
    return (@as(usize, @intFromEnum(sched)) * 6) +
        (@as(usize, @intFromEnum(wl)) * 3) +
        switch (out_dt) {
            .bfloat16 => @as(usize, 0),
            .float16 => @as(usize, 1),
            .float32 => @as(usize, 2),
            else => unreachable,
        };
}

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

pub fn encodeBmmBf16(
    dev: qs.Device,
    pcache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: BmmSpec,
) DispatchError!DispatchResult {
    const arch = dev.info.arch_name_buf[0..dev.info.arch_name_len];
    const cfg = spec.config orelse configForArch(arch, spec.m_dim, spec.n_dim, spec.k_dim);
    const meta: Meta = .{
        .b_dim = spec.b_dim,
        .m_dim = spec.m_dim,
        .n_dim = spec.n_dim,
        .k_dim = spec.k_dim,
        .x_batch_stride = spec.x_batch_stride,
        .x_row_stride = spec.x_row_stride,
        .x_col_stride = spec.x_col_stride,
        .w_batch_stride = spec.w_batch_stride,
        .w_stride1 = spec.w_stride1,
        .w_stride2 = spec.w_stride2,
        .w_layout = spec.w_layout,
        .out_layout = spec.out_layout,
        .cfg = cfg,
    };
    const facts: op_contract.Facts(Arg) = .init(.{
        .x_in = spec.x_in.facts(),
        .w_in = spec.w_in.facts(),
        .y_out = spec.y_out.facts(),
    });
    const v = try op_contract.validate(&BMM_CONTRACT, .metal, &facts, meta);
    const d = v.dims;
    const bundle_idx = selectBundleIdx(d.cfg.schedule, spec.w_layout, spec.y_out.dtype);
    var fc: qs.FnConstants = .none;
    try fc.putInt32(0, @intCast(d.n));
    try fc.putInt32(1, @intCast(d.k));
    try fc.putInt32(2, @intCast(spec.x_row_stride));
    try fc.putInt32(3, @intCast(spec.x_col_stride));
    try fc.putUint32(4, @truncate(spec.w_batch_stride));
    try fc.putUint32(5, @truncate(spec.w_batch_stride >> 32));
    try fc.putInt32(6, @intCast(spec.w_stride1));
    try fc.putInt32(7, @intCast(spec.w_stride2));
    try fc.putInt32(8, @intCast(d.y_sr));
    try fc.putUint32(9, d.cfg.swz);
    try fc.putBool(10, d.cfg.order_2d);
    try fc.putBool(11, spec.out_layout == .mbn);
    const pso = try compilePipelineFc(dev, pcache, allServedBundles()[bundle_idx], &fc);
    const tg_x = d.cfg.schedule.nsg() * 32;
    if (pso.max_tg_threads < tg_x) return error.OccupancyFloorViolated;

    const root = graphs.graph_m0_128x128_sg16_nk_bf16.single;
    const p: BmmBf16Params = .{
        .m_dim = d.m,
        .x_sb_lo = @truncate(spec.x_batch_stride),
        .x_sb_hi = @truncate(spec.x_batch_stride >> 32),
    };
    const grid: [3]u32 = .{ d.tgs_x, 1, d.b };
    const tg: [3]u32 = .{ tg_x, 1, 1 };

    try enc.bindPipeline(v.ticket(), pso);
    try enc.setTensorReadOnly(spec.x_in, comptime slotIndex(root, "x_in"));
    try enc.setTensorReadOnly(spec.w_in, comptime slotIndex(root, "w_in"));
    try enc.setTensor(spec.y_out, comptime slotIndex(root, "y_out"));
    try enc.setValue(BmmBf16Params, &p, comptime paramsSlot(root));
    try enc.launchThreadgroups(v.ticket(), grid, tg);
    return .{ .grid = grid, .tg = tg, .max_tg_threads = pso.max_tg_threads, .bundle_index = bundle_idx };
}

comptime {
    const root = graphs.graph_m0_128x128_sg16_nk_bf16.single;
    if (slotIndex(root, "x_in") != 0 or slotIndex(root, "w_in") != 1 or slotIndex(root, "y_out") != 2) {
        @compileError("BmmBf16Core buffer slot mismatch");
    }
    if (paramsSlot(root) != 3) @compileError("BmmBf16Core params slot mismatch");
}

test "host: bmm config selection, threadgroups, and fail-closed refusals" {
    const ExpectCase = struct {
        m: u32,
        n: u32,
        k: u32,
        want: Config,
    };
    const default_cfg = Config{ .schedule = .m0_128x128_sg8, .swz = 3, .order_2d = false };
    const wk_cfg = Config{ .schedule = .m0_128x128_sg16, .swz = 0, .order_2d = false };
    const wv_1k = Config{ .schedule = .m0_128x128_sg16, .swz = 0, .order_2d = false };
    const wv_2k = Config{ .schedule = .m0_256x128_sg16, .swz = 0, .order_2d = false };
    const wv_4k = Config{ .schedule = .m0_64x128_sg4, .swz = 3, .order_2d = false };
    const wv_8k = Config{ .schedule = .m0_64x128_sg4, .swz = 3, .order_2d = true };
    const wv_16k = Config{ .schedule = .m0_64x128_sg4, .swz = 3, .order_2d = false };

    // Every tuned `bmm_rows` threshold and `threshold - 1`, asserting schedule, swz, and order_2d.
    const g17_cases = [_]ExpectCase{
        // attend_wk (N=512, K=192): below threshold and every m_min in {1024, 2048, 4096, 8192, 16384}
        .{ .m = 1, .n = 512, .k = 192, .want = default_cfg },
        .{ .m = 1023, .n = 512, .k = 192, .want = default_cfg },
        .{ .m = 1024, .n = 512, .k = 192, .want = wk_cfg },
        .{ .m = 2047, .n = 512, .k = 192, .want = wk_cfg },
        .{ .m = 2048, .n = 512, .k = 192, .want = wk_cfg },
        .{ .m = 4095, .n = 512, .k = 192, .want = wk_cfg },
        .{ .m = 4096, .n = 512, .k = 192, .want = wk_cfg },
        .{ .m = 8191, .n = 512, .k = 192, .want = wk_cfg },
        .{ .m = 8192, .n = 512, .k = 192, .want = wk_cfg },
        .{ .m = 16383, .n = 512, .k = 192, .want = wk_cfg },
        .{ .m = 16384, .n = 512, .k = 192, .want = wk_cfg },
        // w_v (N=256, K=512): every threshold and threshold - 1
        .{ .m = 1, .n = 256, .k = 512, .want = default_cfg },
        .{ .m = 1023, .n = 256, .k = 512, .want = default_cfg },
        .{ .m = 1024, .n = 256, .k = 512, .want = wv_1k },
        .{ .m = 2047, .n = 256, .k = 512, .want = wv_1k },
        .{ .m = 2048, .n = 256, .k = 512, .want = wv_2k },
        .{ .m = 4095, .n = 256, .k = 512, .want = wv_2k },
        .{ .m = 4096, .n = 256, .k = 512, .want = wv_4k },
        .{ .m = 8191, .n = 256, .k = 512, .want = wv_4k },
        .{ .m = 8192, .n = 256, .k = 512, .want = wv_8k },
        .{ .m = 16383, .n = 256, .k = 512, .want = wv_8k },
        .{ .m = 16384, .n = 256, .k = 512, .want = wv_16k },
        // Unmapped shapes fall back to default on g17 too
        .{ .m = 8192, .n = 200, .k = 512, .want = default_cfg },
        .{ .m = 8192, .n = 256, .k = 192, .want = default_cfg },
    };
    for (g17_cases) |tc| {
        const c = configFor(tc.m, tc.n, tc.k);
        try std.testing.expectEqual(tc.want.schedule, c.schedule);
        try std.testing.expectEqual(tc.want.swz, c.swz);
        try std.testing.expectEqual(tc.want.order_2d, c.order_2d);
        for ([_][]const u8{ "applegpu_g17g", "applegpu_g17c", "applegpu_g17s", "applegpu_g17d" }) |arch| {
            const ca = configForArch(arch, tc.m, tc.n, tc.k);
            try std.testing.expectEqual(tc.want.schedule, ca.schedule);
            try std.testing.expectEqual(tc.want.swz, ca.swz);
            try std.testing.expectEqual(tc.want.order_2d, ca.order_2d);
        }
        for ([_][]const u8{ "applegpu_g16s", "applegpu_g18g", "paravirtual", "" }) |arch| {
            const cf = configForArch(arch, tc.m, tc.n, tc.k);
            try std.testing.expectEqual(default_cfg.schedule, cf.schedule);
            try std.testing.expectEqual(default_cfg.swz, cf.swz);
            try std.testing.expectEqual(default_cfg.order_2d, cf.order_2d);
        }
    }
    try std.testing.expectEqual(@as(usize, 30), allServedBundles().len);

    const tx = op_contract.ArgFacts{ .buffer_id = 1, .byte_offset = 0, .dtype = .bfloat16, .ndim = 3, .shape = .{ 1, 4, 64, 0, 0, 0, 0, 0 }, .strides = .{ 256, 64, 1, 0, 0, 0, 0, 0 } };
    const tw = op_contract.ArgFacts{ .buffer_id = 2, .byte_offset = 0, .dtype = .bfloat16, .ndim = 3, .shape = .{ 1, 8, 64, 0, 0, 0, 0, 0 }, .strides = .{ 512, 64, 1, 0, 0, 0, 0, 0 } };
    const ty = op_contract.ArgFacts{ .buffer_id = 3, .byte_offset = 0, .dtype = .bfloat16, .ndim = 3, .shape = .{ 1, 4, 8, 0, 0, 0, 0, 0 }, .strides = .{ 32, 8, 1, 0, 0, 0, 0, 0 } };
    const ty_i32 = op_contract.ArgFacts{ .buffer_id = 3, .byte_offset = 0, .dtype = .int32, .ndim = 3, .shape = .{ 1, 4, 8, 0, 0, 0, 0, 0 }, .strides = .{ 32, 8, 1, 0, 0, 0, 0, 0 } };

    const base_meta: Meta = .{
        .b_dim = 1,
        .m_dim = 4,
        .n_dim = 8,
        .k_dim = 64,
        .x_batch_stride = 256,
        .x_row_stride = 64,
        .x_col_stride = 1,
        .w_batch_stride = 512,
        .w_stride1 = 64,
        .w_stride2 = 1,
        .w_layout = .nk,
        .out_layout = .bmn,
        .cfg = configFor(4, 8, 64),
    };
    const ok_facts: op_contract.Facts(Arg) = .init(.{ .x_in = tx, .w_in = tw, .y_out = ty });
    _ = try op_contract.validate(&BMM_CONTRACT, .metal, &ok_facts, base_meta);

    var bad_k = base_meta;
    bad_k.k_dim = 48;
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&BMM_CONTRACT, .metal, &ok_facts, bad_k));

    var bad_b = base_meta;
    bad_b.b_dim = 1025;
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&BMM_CONTRACT, .metal, &ok_facts, bad_b));

    const bad_dt_facts: op_contract.Facts(Arg) = .init(.{ .x_in = tx, .w_in = tw, .y_out = ty_i32 });
    try std.testing.expectError(error.InvalidDType, op_contract.validate(&BMM_CONTRACT, .metal, &bad_dt_facts, base_meta));

    const ty_alias = op_contract.ArgFacts{ .buffer_id = 1, .byte_offset = 0, .dtype = .bfloat16, .ndim = 3, .shape = .{ 1, 4, 8, 0, 0, 0, 0, 0 }, .strides = .{ 32, 8, 1, 0, 0, 0, 0, 0 } };
    const aliased_facts: op_contract.Facts(Arg) = .init(.{ .x_in = tx, .w_in = tw, .y_out = ty_alias });
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&BMM_CONTRACT, .metal, &aliased_facts, base_meta));

    // Alignment refusals: bf16 x/w/y require 2-byte alignment; f32 y requires 4-byte alignment.
    var tx_unaligned = tx;
    tx_unaligned.byte_offset = 1;
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&BMM_CONTRACT, .metal, &.init(.{ .x_in = tx_unaligned, .w_in = tw, .y_out = ty }), base_meta));
    var tw_unaligned = tw;
    tw_unaligned.byte_offset = 1;
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&BMM_CONTRACT, .metal, &.init(.{ .x_in = tx, .w_in = tw_unaligned, .y_out = ty }), base_meta));
    var ty_f32_unaligned = ty;
    ty_f32_unaligned.dtype = .float32;
    ty_f32_unaligned.byte_offset = 2;
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&BMM_CONTRACT, .metal, &.init(.{ .x_in = tx, .w_in = tw, .y_out = ty_f32_unaligned }), base_meta));
    ty_f32_unaligned.byte_offset = 4;
    _ = try op_contract.validate(&BMM_CONTRACT, .metal, &.init(.{ .x_in = tx, .w_in = tw, .y_out = ty_f32_unaligned }), base_meta);
}
