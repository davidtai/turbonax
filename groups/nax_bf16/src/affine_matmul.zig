// SPDX-License-Identifier: Apache-2.0
//! Fail-closed Quicksilver Metal 4.0 OpContract dispatcher for parameterized MLX affine
//! quantized BF16 matmul (`groups/nax_bf16/`).
//!
//! Routes `(format, m, n, k, x_offset, w_offset, dev)` using Apple MLX 0.33.0's exact
//! dispatch rules (`quantized.cpp:89-149, 481-694, 1022-1555, 2409-2560`):
//!   - `M <= 16` & `useQmvMma` -> `MlxAffineQmvNaxCore` (`WK=8, BN=32`, weights unpacked once)
//!   - `M = 2..vector_limit-1` -> `MlxAffineQmvWideCore` (`VECS_PER_TG in {2..8}`, weights unpacked once)
//!   - `M = 1`                 -> `MlxAffineQmvFastCore` (`K % qmvFastKAlignment == 0`) or `MlxAffineQmvGeneralCore`
//!   - Prefill (`M >= vector_limit` or `mid_rows`):
//!       * `useQmmNaxSplitK` & `split_k > 1` -> `NaxBf16MatmulCore` (split-K `f32` partials) + `NaxBf16SplitKAccumCore`
//!       * no NAX split-K & stock's `qmm_splitk` picks `split_k > 1` (`N % 64 != 0`, e.g. `N = 1, 4, 32`) ->
//!         MLX's own `affine_qmm_t_splitk` (vendored in Quicksilver, called, not ported) + `NaxBf16SplitKAccumCore`
//!       * `N % 64 == 0 && x_offset % 8 == 0` -> `NaxBf16MatmulCore` (staged double-buffered, `WM=4, WN=1`)
//!       * else (`N % 64 != 0` with one partition, or unaligned `x`) -> `NaxBf16MatmulCore` (TGP `BM=32/64, WM=2, WN=2`)
//!
//! Every bundle is precompiled at build time (`allServedBundles()`), zero runtime JIT.

const std = @import("std");
const qs = @import("quicksilver");
const fusion = @import("quickgroup_fusion");
const gen = @import("turbonax_fusion_generated");
const graphs = @import("graphs.zig");

const op_contract = qs.op_contract;
const Tensor = qs.Tensor;

pub const AffineFormat = graphs.AffineFormat;

pub const Route = enum { metal };

pub const Error = error{
    UnsupportedFormat,
    UnsupportedDtype,
    InvalidShape,
    BufferTooSmall,
    UnalignedBuffer,
    AliasedOutput,
    InsufficientScratch,
    InvalidKernelId,
    UnsupportedSimdWidth,
    ThreadgroupTooLarge,
    UnvalidatedDispatch,
} || op_contract.Error || qs.Error;

pub const ScheduleKind = enum {
    qmv_fast,
    qmv_general,
    qmv_wide,
    qmv_nax,
    qmm_staged,
    qmm_splitk,
    qmm_splitk_stock,
    qmm_tgp_bm64,
    qmm_tgp_bm32,
};

pub const DeviceProfile = struct {
    supports_nax: bool = true,
    arch_gen: u32 = 17,
    arch_size: u8 = 'd',
    gpu_cores: u32 = 80,

    pub fn fromDevice(dev: *const qs.Device) DeviceProfile {
        const arch = dev.info.archName();
        var gen_num: u32 = if (dev.info.supportsNax()) 17 else 15;
        var size_ch: u8 = 's';
        if (std.mem.indexOfScalar(u8, arch, 'g')) |g_pos| {
            var i = g_pos + 1;
            var acc: u32 = 0;
            var digits: usize = 0;
            while (i < arch.len and arch[i] >= '0' and arch[i] <= '9') : (i += 1) {
                acc = acc * 10 + (arch[i] - '0');
                digits += 1;
            }
            if (digits > 0) {
                gen_num = acc;
                if (i < arch.len) size_ch = arch[i];
            }
        }
        return .{
            .supports_nax = dev.info.supportsNax(),
            .arch_gen = gen_num,
            .arch_size = size_ch,
            .gpu_cores = dev.info.gpu_core_count,
        };
    }
};

pub const AffineMatmulPlan = struct {
    format: AffineFormat,
    kind: ScheduleKind,
    m: u32,
    n: u32,
    k: u32,
    vecs_per_tg: u32 = 1,
    split_k: u32 = 1,
    k_partition_size: u32 = 0,
    bundle: qs.KernelBundle,
    accum_bundle: ?qs.KernelBundle = null,
    grid: [3]u32,
    tg: [3]u32,
    smem_bytes: u32,
    scratch_bytes: usize,
};

fn ceilDiv(a: u32, b: u32) u32 {
    return (a + b - 1) / b;
}

// ── Bundle Lookup Table (single-owner generated Metal 4.0 units) ──

fn bundleFor(comptime id: []const u8) qs.KernelBundle {
    return .{
        .fn_name_z = @field(gen, id ++ "_metal_fn"),
        .msl_source = @field(gen, id ++ "_metal_msl"),
        .math_mode = @field(gen, id ++ "_metal_math_mode"),
    };
}

pub const splitk_accum_bundle: qs.KernelBundle = bundleFor("nax_bf16_qmm_splitk_accum_bf16");

/// MLX 0.33.0's own non-NAX split-K kernel (`quantized.h` `affine_qmm_t_splitk`, BM = BN = BK = 32),
/// vendored in Quicksilver's `qs_mlx_quantized_qmm.metal`. Stock runs it when no NAX split-K applies
/// and it picks more than one partition (`quantized.cpp:1749-1826`); this route calls it rather than
/// porting it, so its bits are stock's by construction.
fn stockQmmSplitKBundle(comptime fmt: AffineFormat, comptime aligned_n: u1) qs.KernelBundle {
    @setEvalBranchQuota(100_000);
    return .{
        .fn_name_z = std.fmt.comptimePrint(
            "affine_qmm_t_splitk_bfloat16_t_gs_{d}_b_{d}_hgs_0_alN_{d}_batch_0_bm_32_bn_32",
            .{ fmt.group_size, fmt.bits, aligned_n },
        ),
        .msl_source = qs.metal_units.get(.kg_gather_quantized_qmm).source,
        .math_mode = .mlx_safe,
    };
}

pub const STOCK_QMM_SPLITK_BM: u32 = 32;
pub const STOCK_QMM_SPLITK_BN: u32 = 32;

const FormatBundleSet = struct {
    staged: qs.KernelBundle,
    splitk: ?qs.KernelBundle,
    splitk_stock: [2]?qs.KernelBundle, // index `aligned_n` (`N % 32 == 0`)
    tgp_bm64: ?qs.KernelBundle,
    tgp_bm32: ?qs.KernelBundle,
    qmv_fast: qs.KernelBundle,
    qmv_general: ?qs.KernelBundle,
    qmv_wide: [7]?qs.KernelBundle, // index v - 2 for v in 2..8
    qmv_nax: qs.KernelBundle,
};

fn makeFullFormatBundles(comptime tag: []const u8, comptime fmt: AffineFormat) FormatBundleSet {
    return .{
        .staged = bundleFor("nax_bf16_qmm_" ++ tag ++ "_staged_bf16"),
        .splitk = bundleFor("nax_bf16_qmm_" ++ tag ++ "_splitk_f32"),
        .splitk_stock = .{ stockQmmSplitKBundle(fmt, 0), stockQmmSplitKBundle(fmt, 1) },
        .tgp_bm64 = bundleFor("nax_bf16_qmm_" ++ tag ++ "_tgp_bm64_bf16"),
        .tgp_bm32 = bundleFor("nax_bf16_qmm_" ++ tag ++ "_tgp_bm32_bf16"),
        .qmv_fast = bundleFor("nax_bf16_qmv_fast_" ++ tag ++ "_bf16"),
        .qmv_general = bundleFor("nax_bf16_qmv_" ++ tag ++ "_bf16"),
        .qmv_wide = .{
            bundleFor("nax_bf16_qmv_wide_" ++ tag ++ "_v2_bf16"),
            bundleFor("nax_bf16_qmv_wide_" ++ tag ++ "_v3_bf16"),
            bundleFor("nax_bf16_qmv_wide_" ++ tag ++ "_v4_bf16"),
            bundleFor("nax_bf16_qmv_wide_" ++ tag ++ "_v5_bf16"),
            bundleFor("nax_bf16_qmv_wide_" ++ tag ++ "_v6_bf16"),
            bundleFor("nax_bf16_qmv_wide_" ++ tag ++ "_v7_bf16"),
            bundleFor("nax_bf16_qmv_wide_" ++ tag ++ "_v8_bf16"),
        },
        .qmv_nax = bundleFor("nax_bf16_qmv_nax_" ++ tag ++ "_bf16"),
    };
}

const BUNDLES_Q8_G64 = makeFullFormatBundles("q8_g64", .{ .bits = 8, .group_size = 64 });
const BUNDLES_Q8_G128 = makeFullFormatBundles("q8_g128", .{ .bits = 8, .group_size = 128 });
const BUNDLES_Q6_G64 = makeFullFormatBundles("q6_g64", .{ .bits = 6, .group_size = 64 });
const BUNDLES_Q4_G32: FormatBundleSet = .{
    .staged = bundleFor("nax_bf16_qmm_q4_g32_staged_bf16"),
    .splitk = null,
    .splitk_stock = .{ null, null },
    .tgp_bm64 = null,
    .tgp_bm32 = null,
    .qmv_fast = bundleFor("nax_bf16_qmv_fast_q4_g32_bf16"),
    .qmv_general = null,
    .qmv_wide = .{ null, null, bundleFor("nax_bf16_qmv_wide_q4_g32_v4_bf16"), null, null, null, null },
    .qmv_nax = bundleFor("nax_bf16_qmv_nax_q4_g32_bf16"),
};

fn formatBundles(fmt: AffineFormat) Error!*const FormatBundleSet {
    if (!fmt.isSupportedParameter()) return error.UnsupportedFormat;
    if (fmt.bits == 8 and fmt.group_size == 64) return &BUNDLES_Q8_G64;
    if (fmt.bits == 8 and fmt.group_size == 128) return &BUNDLES_Q8_G128;
    if (fmt.bits == 6 and fmt.group_size == 64) return &BUNDLES_Q6_G64;
    if (fmt.bits == 4 and fmt.group_size == 32) return &BUNDLES_Q4_G32;
    return error.UnsupportedFormat;
}

/// Complete AOT bundle list for build-time precompilation (`rt_jit == 0`).
pub fn allServedBundles() []const qs.KernelBundle {
    const S = struct {
        const list = [_]qs.KernelBundle{
            BUNDLES_Q8_G64.staged,
            BUNDLES_Q8_G64.splitk.?,
            BUNDLES_Q8_G64.tgp_bm64.?,
            BUNDLES_Q8_G64.tgp_bm32.?,
            BUNDLES_Q8_G64.qmv_fast,
            BUNDLES_Q8_G64.qmv_general.?,
            BUNDLES_Q8_G64.qmv_wide[0].?,
            BUNDLES_Q8_G64.qmv_wide[1].?,
            BUNDLES_Q8_G64.qmv_wide[2].?,
            BUNDLES_Q8_G64.qmv_wide[3].?,
            BUNDLES_Q8_G64.qmv_wide[4].?,
            BUNDLES_Q8_G64.qmv_wide[5].?,
            BUNDLES_Q8_G64.qmv_wide[6].?,
            BUNDLES_Q8_G64.qmv_nax,
            BUNDLES_Q8_G128.staged,
            BUNDLES_Q8_G128.splitk.?,
            BUNDLES_Q8_G128.tgp_bm64.?,
            BUNDLES_Q8_G128.tgp_bm32.?,
            BUNDLES_Q8_G128.qmv_fast,
            BUNDLES_Q8_G128.qmv_general.?,
            BUNDLES_Q8_G128.qmv_wide[0].?,
            BUNDLES_Q8_G128.qmv_wide[1].?,
            BUNDLES_Q8_G128.qmv_wide[2].?,
            BUNDLES_Q8_G128.qmv_wide[3].?,
            BUNDLES_Q8_G128.qmv_wide[4].?,
            BUNDLES_Q8_G128.qmv_wide[5].?,
            BUNDLES_Q8_G128.qmv_wide[6].?,
            BUNDLES_Q8_G128.qmv_nax,
            BUNDLES_Q6_G64.staged,
            BUNDLES_Q6_G64.splitk.?,
            BUNDLES_Q6_G64.tgp_bm64.?,
            BUNDLES_Q6_G64.tgp_bm32.?,
            BUNDLES_Q6_G64.qmv_fast,
            BUNDLES_Q6_G64.qmv_general.?,
            BUNDLES_Q6_G64.qmv_wide[0].?,
            BUNDLES_Q6_G64.qmv_wide[1].?,
            BUNDLES_Q6_G64.qmv_wide[2].?,
            BUNDLES_Q6_G64.qmv_wide[3].?,
            BUNDLES_Q6_G64.qmv_wide[4].?,
            BUNDLES_Q6_G64.qmv_wide[5].?,
            BUNDLES_Q6_G64.qmv_wide[6].?,
            BUNDLES_Q6_G64.qmv_nax,
            BUNDLES_Q4_G32.staged,
            BUNDLES_Q4_G32.qmv_fast,
            BUNDLES_Q4_G32.qmv_wide[2].?,
            BUNDLES_Q4_G32.qmv_nax,
            splitk_accum_bundle,
            BUNDLES_Q8_G64.splitk_stock[0].?,
            BUNDLES_Q8_G64.splitk_stock[1].?,
            BUNDLES_Q8_G128.splitk_stock[0].?,
            BUNDLES_Q8_G128.splitk_stock[1].?,
            BUNDLES_Q6_G64.splitk_stock[0].?,
            BUNDLES_Q6_G64.splitk_stock[1].?,
        };
    };
    return &S.list;
}

// ── OpContract Declarations (fail-closed ticketed dispatch) ──

const MatmulArg = enum { x_in, w_q, w_scales, w_biases, y_out };
const SplitKAccumArg = enum { c_split, y_out };

fn roArg(comptime dt: op_contract.DType) op_contract.ArgContract(Route) {
    return .{
        .role = .buffer_ro,
        .required = true,
        .rank = op_contract.Rank.range(1, 4),
        .dtypes = op_contract.DTypeSet.only(dt),
        .dtype_as = null,
        .layout = .init(.{ .metal = .row_contiguous }),
        .extent = .at_least,
        .in_place_with = null,
    };
}

fn woArg(comptime dt: op_contract.DType) op_contract.ArgContract(Route) {
    return .{
        .role = .buffer_wo,
        .required = true,
        .rank = op_contract.Rank.range(1, 4),
        .dtypes = op_contract.DTypeSet.only(dt),
        .dtype_as = null,
        .layout = .init(.{ .metal = .row_contiguous }),
        .extent = .at_least,
        .in_place_with = null,
    };
}

fn makeAllServedKernelNames() []const [:0]const u8 {
    const S = struct {
        const bundles = allServedBundles();
        const names = blk: {
            var arr: [bundles.len][:0]const u8 = undefined;
            for (bundles, 0..) |b, i| arr[i] = b.fn_name_z;
            break :blk arr;
        };
    };
    return &S.names;
}

fn validateArgElems(comptime Arg: type) fn (*const op_contract.Facts(Arg), void) op_contract.Error!op_contract.Need(Arg, void) {
    return struct {
        fn run(facts: *const op_contract.Facts(Arg), _: void) op_contract.Error!op_contract.Need(Arg, void) {
            var elems: std.EnumArray(Arg, u64) = std.EnumArray(Arg, u64).initFill(0);
            inline for (std.enums.values(Arg)) |tag| {
                const af = facts.get(tag) orelse return error.InvalidShape;
                var n: u64 = 1;
                for (0..af.ndim) |di| n = try op_contract.checkedMulU64(n, try op_contract.checkedPosDimU32(af.shape[di]));
                elems.set(tag, n);
            }
            return .{ .dims = {}, .elems = elems };
        }
    }.run;
}

const MATMUL_BF16_CONTRACT: op_contract.OpContract(MatmulArg, Route, void, void) = .{
    .args = .init(.{
        .x_in = roArg(.bfloat16),
        .w_q = roArg(.uint32),
        .w_scales = roArg(.bfloat16),
        .w_biases = roArg(.bfloat16),
        .y_out = woArg(.bfloat16),
    }),
    .kernels = .init(.{ .metal = makeAllServedKernelNames() }),
    .dims = validateArgElems(MatmulArg),
};

const MATMUL_SPLITK_CONTRACT: op_contract.OpContract(MatmulArg, Route, void, void) = .{
    .args = .init(.{
        .x_in = roArg(.bfloat16),
        .w_q = roArg(.uint32),
        .w_scales = roArg(.bfloat16),
        .w_biases = roArg(.bfloat16),
        .y_out = woArg(.float32),
    }),
    .kernels = .init(.{ .metal = makeAllServedKernelNames() }),
    .dims = validateArgElems(MatmulArg),
};

const SPLITK_ACCUM_CONTRACT: op_contract.OpContract(SplitKAccumArg, Route, void, void) = .{
    .args = .init(.{
        .c_split = roArg(.float32),
        .y_out = woArg(.bfloat16),
    }),
    .kernels = .init(.{ .metal = &.{gen.nax_bf16_qmm_splitk_accum_bf16_metal_fn} }),
    .dims = validateArgElems(SplitKAccumArg),
};

// ── Exact Stock MLX 0.33.0 Routing Helpers (`quantized.cpp`) ──

fn useQmvMma(prof: DeviceProfile, fmt: AffineFormat, m: u32, n: u32, k: u32, x_offset: usize, w_offset: usize) bool {
    if (!prof.supports_nax) return false;
    const min_rows: u32 = if (fmt.bits == 4) 4 else 6;
    if (m < min_rows or m > graphs.QMV_NAX_MAX_M) return false;
    if ((k % 128) != 0 or n < 512 or k < 1024 or (n % 32) != 0) return false;
    if ((x_offset % 16) != 0 or (w_offset % 16) != 0) return false;
    return true;
}

fn getQmvBatchLimit(prof: DeviceProfile, n: u32, k: u32) u32 {
    const size: usize = if (k <= 2048 and n <= 2048) 0 else if (k <= 4096 and n <= 4096) 1 else 2;
    if (prof.arch_size == 'd') return ([_]u32{ 32, 18, 12 })[size];
    if (prof.arch_gen >= 17) return ([_]u32{ 33, 25, 13 })[size];
    if (prof.arch_gen >= 15) return ([_]u32{ 13, 15, 13 })[size];
    return ([_]u32{ 18, 12, 10 })[size];
}

fn useQmmNaxSplitK(prof: DeviceProfile, m: u32, n: u32, k: u32, group_size: u32) bool {
    if (!prof.supports_nax or (n % 64) != 0 or (k % 64) != 0 or (k % group_size) != 0) return false;
    const bm: u32 = if (m <= 32) 32 else 64;
    const tiles: u64 = (@as(u64, n) / 64) * @as(u64, ceilDiv(m, bm));
    return (tiles * 2 <= 256) and ((k % (2 * @max(@as(u32, 64), group_size))) == 0);
}

fn qmmNaxKPartitions(prof: DeviceProfile, m: u32, n: u32, k: u32, group_size: u32) u32 {
    const tiles: u64 = (@as(u64, n) / 64) * @as(u64, ceilDiv(m, 64));
    const k_align: u32 = @max(@as(u32, 64), group_size);
    var max_tgs: u64 = 256;
    if (prof.gpu_cores > 0) {
        max_tgs = @min(@as(u64, 256), (6 * @as(u64, prof.gpu_cores) * @max(@as(u64, k), 2048)) / 2048);
    }
    var split_k: u32 = 1;
    while (split_k < 4 and
        tiles * @as(u64, split_k) * 2 <= max_tgs and
        (k % (split_k * 2 * k_align)) == 0 and
        (k / (split_k * 2)) >= 256)
    {
        split_k *= 2;
    }
    return split_k;
}

/// Stock's non-NAX `qmm_splitk` partition count (`quantized.cpp:1749-1772`).
fn qmmSplitKPartitions(m: u32, n: u32, k: u32, group_size: u32) u32 {
    const tgs: u64 = @as(u64, ceilDiv(n, STOCK_QMM_SPLITK_BN)) * ceilDiv(m, STOCK_QMM_SPLITK_BM);
    const k_align: u32 = @max(group_size, 32);
    var split_k: u64 = @min(@max(1, 512 / tgs), k / k_align);
    while (split_k > 1 and k % (split_k * k_align) != 0) split_k -= 1;
    return @intCast(split_k);
}

fn splitKScratchBytes(split_k: u32, m: u32, n: u32) Error!usize {
    const mn = std.math.mul(usize, @as(usize, m), @as(usize, n)) catch return error.InvalidShape;
    const elems = std.math.mul(usize, @as(usize, split_k), mn) catch return error.InvalidShape;
    return std.math.mul(usize, elems, @sizeOf(f32)) catch return error.InvalidShape;
}

fn planQmv(bset: *const FormatBundleSet, fmt: AffineFormat, m: u32, n: u32, k: u32) Error!AffineMatmulPlan {
    if (m >= 2) {
        const n_tiles = ceilDiv(m, 8);
        const vecs_per_tg = ceilDiv(m, n_tiles);
        std.debug.assert(vecs_per_tg >= graphs.QMV_WIDE_MIN_VECS and vecs_per_tg <= graphs.QMV_WIDE_MAX_VECS);
        const bundle = bset.qmv_wide[vecs_per_tg - 2] orelse return error.UnsupportedFormat;
        return .{
            .format = fmt,
            .kind = .qmv_wide,
            .m = m,
            .n = n,
            .k = k,
            .vecs_per_tg = vecs_per_tg,
            .bundle = bundle,
            .grid = .{ ceilDiv(m, vecs_per_tg), ceilDiv(n, 8), 1 },
            .tg = .{ 32, 2, 1 },
            .smem_bytes = 0,
            .scratch_bytes = 0,
        };
    }
    if ((k % fmt.qmvFastKAlignment()) == 0) {
        return .{
            .format = fmt,
            .kind = .qmv_fast,
            .m = m,
            .n = n,
            .k = k,
            .bundle = bset.qmv_fast,
            .grid = .{ m, ceilDiv(n, 8), 1 },
            .tg = .{ 32, 2, 1 },
            .smem_bytes = 0,
            .scratch_bytes = 0,
        };
    }
    const gen_bundle = bset.qmv_general orelse return error.UnsupportedFormat;
    return .{
        .format = fmt,
        .kind = .qmv_general,
        .m = m,
        .n = n,
        .k = k,
        .bundle = gen_bundle,
        .grid = .{ m, ceilDiv(n, 8), 1 },
        .tg = .{ 32, 2, 1 },
        .smem_bytes = 0,
        .scratch_bytes = 0,
    };
}

/// Deterministic, fail-closed schedule planner matching Apple MLX 0.33.0's `chooseQmm`
/// for `bfloat16` transposed affine quantized matmul (`y[M, N] = x[M, K] @ dequant(W[N, K])^T`).
pub fn planAffineMatmul(
    prof: DeviceProfile,
    fmt: AffineFormat,
    m: u32,
    n: u32,
    k: u32,
    x_offset: usize,
    w_offset: usize,
) Error!AffineMatmulPlan {
    if (!prof.supports_nax) return error.UnsupportedFormat;
    if (m == 0 or n == 0 or k == 0) return error.InvalidShape;
    const bset = try formatBundles(fmt);
    if ((k % fmt.group_size) != 0) return error.InvalidShape;
    if ((k * fmt.bits) % 32 != 0) return error.InvalidShape;

    // 1. `M <= 16` NAX small-M (`affine_qmv_nax`): weights unpacked once across up to 16 rows.
    if (useQmvMma(prof, fmt, m, n, k, x_offset, w_offset)) {
        return .{
            .format = fmt,
            .kind = .qmv_nax,
            .m = m,
            .n = n,
            .k = k,
            .bundle = bset.qmv_nax,
            .grid = .{ n / graphs.QMV_NAX_BN, 1, 1 },
            .tg = .{ 32, graphs.QMV_NAX_WK, 1 },
            .smem_bytes = graphs.QMV_NAX_SMEM_BYTES,
            .scratch_bytes = 0,
        };
    }

    const vector_limit = getQmvBatchLimit(prof, n, k);
    const nax_splitk = useQmmNaxSplitK(prof, m, n, k, fmt.group_size);
    const mid_rows = m >= 8 and m < vector_limit and (@as(u64, m) * @as(u64, n) >= 16384) and nax_splitk;

    // 2. Small-M vector/wide route (`M < vector_limit` and not `mid_rows`), or `K % 64 != 0`.
    if ((m < vector_limit and !mid_rows) or (k % 64) != 0) {
        return planQmv(bset, fmt, m, n, k);
    }

    // 3. NAX Split-K route (`split_k > 1`, `N % 64 == 0`, `x_offset % 8 == 0`, staged schedule).
    if (nax_splitk and (x_offset % 8) == 0) {
        const split_k = qmmNaxKPartitions(prof, m, n, k, fmt.group_size);
        if (split_k > 1) {
            if (bset.splitk) |sk_bundle| {
                return .{
                    .format = fmt,
                    .kind = .qmm_splitk,
                    .m = m,
                    .n = n,
                    .k = k,
                    .split_k = split_k,
                    .k_partition_size = k / split_k,
                    .bundle = sk_bundle,
                    .accum_bundle = splitk_accum_bundle,
                    .grid = .{ ceilDiv(n, graphs.QMM_NAX_BN), ceilDiv(m, graphs.QMM_NAX_BM), split_k },
                    .tg = .{ 128, 1, 1 },
                    .smem_bytes = graphs.QMM_NAX_STAGED_SMEM_BYTES,
                    .scratch_bytes = try splitKScratchBytes(split_k, m, n),
                };
            }
        }
    }

    // 4. Stock's non-NAX split-K (`quantized.cpp:1749-1826`): reached only without NAX split-K.
    if (!nax_splitk) {
        const split_k = qmmSplitKPartitions(m, n, k, fmt.group_size);
        if (split_k > 1) {
            const aligned_n: usize = @intFromBool((n % STOCK_QMM_SPLITK_BN) == 0);
            const sk_bundle = bset.splitk_stock[aligned_n] orelse return error.UnsupportedFormat;
            return .{
                .format = fmt,
                .kind = .qmm_splitk_stock,
                .m = m,
                .n = n,
                .k = k,
                .split_k = split_k,
                .k_partition_size = k / split_k,
                .bundle = sk_bundle,
                .accum_bundle = splitk_accum_bundle,
                .grid = .{ ceilDiv(n, STOCK_QMM_SPLITK_BN), ceilDiv(m, STOCK_QMM_SPLITK_BM), split_k },
                .tg = .{ 32, 2, 2 },
                .smem_bytes = 0,
                .scratch_bytes = try splitKScratchBytes(split_k, m, n),
            };
        }
    }

    // 5. Staged double-buffered NAX (`N % 64 == 0`, `x_offset % 8 == 0`).
    if ((n % 64) == 0 and (x_offset % 8) == 0) {
        return .{
            .format = fmt,
            .kind = .qmm_staged,
            .m = m,
            .n = n,
            .k = k,
            .bundle = bset.staged,
            .grid = .{ ceilDiv(n, graphs.QMM_NAX_BN), ceilDiv(m, graphs.QMM_NAX_BM), 1 },
            .tg = .{ 128, 1, 1 },
            .smem_bytes = graphs.QMM_NAX_STAGED_SMEM_BYTES,
            .scratch_bytes = 0,
        };
    }

    // 6. General TGP NAX (`N % 64 != 0` with one partition, or unaligned `x`).
    if (m <= 32) {
        const bm32_bundle = bset.tgp_bm32 orelse return error.UnsupportedFormat;
        return .{
            .format = fmt,
            .kind = .qmm_tgp_bm32,
            .m = m,
            .n = n,
            .k = k,
            .bundle = bm32_bundle,
            .grid = .{ ceilDiv(n, graphs.QMM_NAX_BN), ceilDiv(m, graphs.QMM_NAX_BM32), 1 },
            .tg = .{ 32, 2, 2 },
            .smem_bytes = graphs.QMM_NAX_TGP_SMEM_BYTES,
            .scratch_bytes = 0,
        };
    }
    const bm64_bundle = bset.tgp_bm64 orelse return error.UnsupportedFormat;
    return .{
        .format = fmt,
        .kind = .qmm_tgp_bm64,
        .m = m,
        .n = n,
        .k = k,
        .bundle = bm64_bundle,
        .grid = .{ ceilDiv(n, graphs.QMM_NAX_BN), ceilDiv(m, graphs.QMM_NAX_BM), 1 },
        .tg = .{ 32, 2, 2 },
        .smem_bytes = graphs.QMM_NAX_TGP_SMEM_BYTES,
        .scratch_bytes = 0,
    };
}

/// Name of the MLX 0.33.0 kernel (`quantized.metal`) whose bits `plan` reproduces: the kernel stock
/// itself runs for this call. Tests compare it with names written out by hand from `quantized.cpp`.
pub fn stockKernelName(plan: AffineMatmulPlan, buf: []u8) [:0]const u8 {
    const gs = plan.format.group_size;
    const b = plan.format.bits;
    const s = switch (plan.kind) {
        .qmv_fast => std.fmt.bufPrintSentinel(buf, "affine_qmv_fast_bfloat16_t_gs_{d}_b_{d}_hgs_0_batch_0_pr_{d}_r_4", .{ gs, b, @intFromBool((plan.n % 8) != 0) }, 0),
        .qmv_general => std.fmt.bufPrintSentinel(buf, "affine_qmv_bfloat16_t_gs_{d}_b_{d}_hgs_0_batch_0_pr_0_r_4", .{ gs, b }, 0),
        .qmv_wide => std.fmt.bufPrintSentinel(buf, "affine_qmv_wide_bfloat16_t_gs_{d}_b_{d}_hgs_0_nv_{d}_kl_8_batch_0", .{ gs, b, plan.vecs_per_tg }, 0),
        .qmv_nax => std.fmt.bufPrintSentinel(buf, "affine_qmv_nax_bfloat16_t_gs_{d}_b_{d}_hgs_0_wk_8_bn_32", .{ gs, b }, 0),
        .qmm_staged => std.fmt.bufPrintSentinel(buf, "affine_qmm_t_nax_bfloat16_t_gs_{d}_b_{d}_hgs_0_alN_1_batch_0_bm_64_bn_64_wm_4_wn_1", .{ gs, b }, 0),
        .qmm_splitk => std.fmt.bufPrintSentinel(buf, "affine_qmm_t_nax_splitk_bfloat16_t_gs_{d}_b_{d}_hgs_0_alN_1_batch_0_bm_64_bn_64_wm_4_wn_1", .{ gs, b }, 0),
        .qmm_splitk_stock => std.fmt.bufPrintSentinel(buf, "{s}", .{plan.bundle.fn_name_z}, 0),
        .qmm_tgp_bm64, .qmm_tgp_bm32 => std.fmt.bufPrintSentinel(buf, "affine_qmm_t_nax_bfloat16_t_gs_{d}_b_{d}_hgs_0_alN_{d}_batch_0_bm_{d}_bn_64_wm_2_wn_2", .{
            gs,
            b,
            @intFromBool((plan.n % 64) == 0),
            @as(u32, if (plan.kind == .qmm_tgp_bm64) 64 else 32),
        }, 0),
    };
    return s catch unreachable;
}

/// Scratch bytes required by `encodeAffineMatmul` (`0` for non-split-K routes; `split_k * M * N * 4` for split-K).
pub fn scratchBytesNeeded(
    dev: *const qs.Device,
    fmt: AffineFormat,
    m: u32,
    n: u32,
    k: u32,
    x_offset: usize,
    w_offset: usize,
) Error!usize {
    const plan = try planAffineMatmul(DeviceProfile.fromDevice(dev), fmt, m, n, k, x_offset, w_offset);
    return plan.scratch_bytes;
}

fn checkNoAlias(out_t: Tensor, out_bytes: usize, inputs: []const Tensor) Error!void {
    const o_lo = out_t.byteOffset();
    const o_hi = o_lo + out_bytes;
    for (inputs) |inp| {
        if (inp.mtlBuf() == out_t.mtlBuf()) {
            const i_lo = inp.byteOffset();
            const i_hi = i_lo + inp.nbytes();
            if (o_lo < i_hi and i_lo < o_hi) return error.AliasedOutput;
        }
    }
}

fn checkPso(pso: qs.Pipeline, bundle: qs.KernelBundle, tg_threads: u32) Error!void {
    if (pso.kernel_id != op_contract.kernelId(bundle.fn_name_z)) return error.InvalidKernelId;
    if (pso.simd_width != 32) return error.UnsupportedSimdWidth;
    if (pso.max_tg_threads < tg_threads) return error.ThreadgroupTooLarge;
}

fn validateOperands(
    fmt: AffineFormat,
    x: Tensor,
    w_q: Tensor,
    w_scales: Tensor,
    w_biases: Tensor,
    y: Tensor,
) Error!struct { m: u32, n: u32, k: u32 } {
    if (!fmt.isSupportedParameter()) return error.UnsupportedFormat;
    if (x.dtype != .bfloat16 or w_q.dtype != .uint32 or w_scales.dtype != .bfloat16 or w_biases.dtype != .bfloat16 or y.dtype != .bfloat16) {
        return error.UnsupportedDtype;
    }
    if (x.ndim != 2 or w_q.ndim != 2 or w_scales.ndim != 2 or w_biases.ndim != 2 or y.ndim != 2) {
        return error.InvalidShape;
    }
    if (x.shape[0] <= 0 or x.shape[1] <= 0 or w_q.shape[0] <= 0) return error.InvalidShape;
    const m: u32 = @intCast(x.shape[0]);
    const k: u32 = @intCast(x.shape[1]);
    const n: u32 = @intCast(w_q.shape[0]);
    if ((k % fmt.group_size) != 0) return error.InvalidShape;
    if ((k * fmt.bits) % 32 != 0) return error.InvalidShape;

    const want_w_cols: i32 = @intCast(fmt.packedWordsPerRow(k));
    const want_g_cols: i32 = @intCast(fmt.groupsPerRow(k));
    if (w_q.shape[1] != want_w_cols) return error.InvalidShape;
    if (w_scales.shape[0] != w_q.shape[0] or w_scales.shape[1] != want_g_cols) return error.InvalidShape;
    if (w_biases.shape[0] != w_q.shape[0] or w_biases.shape[1] != want_g_cols) return error.InvalidShape;
    if (y.shape[0] != x.shape[0] or y.shape[1] != w_q.shape[0]) return error.InvalidShape;

    if ((x.byteOffset() % 2) != 0 or (w_q.byteOffset() % 4) != 0 or (w_scales.byteOffset() % 2) != 0 or (w_biases.byteOffset() % 2) != 0 or (y.byteOffset() % 2) != 0) {
        return error.UnalignedBuffer;
    }

    const x_bytes = @as(usize, m) * @as(usize, k) * 2;
    const w_bytes = @as(usize, n) * @as(usize, fmt.packedWordsPerRow(k)) * 4;
    const g_bytes = @as(usize, n) * @as(usize, fmt.groupsPerRow(k)) * 2;
    const y_bytes = @as(usize, m) * @as(usize, n) * 2;
    if (x.nbytes() < x_bytes or w_q.nbytes() < w_bytes or w_scales.nbytes() < g_bytes or w_biases.nbytes() < g_bytes or y.nbytes() < y_bytes) {
        return error.BufferTooSmall;
    }

    try checkNoAlias(y, y_bytes, &.{ x, w_q, w_scales, w_biases });
    return .{ .m = m, .n = n, .k = k };
}

fn validatePlanAndScratch(
    plan: AffineMatmulPlan,
    x: Tensor,
    w_q: Tensor,
    w_scales: Tensor,
    w_biases: Tensor,
    y: Tensor,
    scratch: ?Tensor,
) Error!void {
    if (plan.scratch_bytes > 0) {
        const sc = scratch orelse return error.InsufficientScratch;
        if (sc.dtype != .float32) return error.UnsupportedDtype;
        if ((sc.byteOffset() % 4) != 0) return error.UnalignedBuffer;
        if (sc.nbytes() < plan.scratch_bytes) return error.InsufficientScratch;
        try checkNoAlias(sc, plan.scratch_bytes, &.{ x, w_q, w_scales, w_biases, y });
    }
}

/// Sums the `split_k` f32 partials in partition order (stock's `gemm_splitk_accum`) into bf16 `y`.
fn encodeSplitKAccum(enc: *qs.Encoder, plan: AffineMatmulPlan, apso: qs.Pipeline, sc: Tensor, y: Tensor) Error!void {
    enc.memoryBarrierBuffers();
    const acc_facts: op_contract.Facts(SplitKAccumArg) = .init(.{
        .c_split = sc.facts(),
        .y_out = y.facts(),
    });
    const va = try op_contract.validate(&SPLITK_ACCUM_CONTRACT, .metal, &acc_facts, {});
    try enc.bindPipeline(va.ticket(), apso);
    try enc.setTensorReadOnly(sc, 0);
    try enc.setTensor(y, 1);
    const p_acc: graphs.SplitKAccumParams = .{
        .m_dim = plan.m,
        .n_dim = plan.n,
        .k_partitions = plan.split_k,
    };
    try enc.setValue(graphs.SplitKAccumParams, &p_acc, 2);
    try enc.launchThreadgroups(va.ticket(), .{ ceilDiv(plan.n, 32), ceilDiv(plan.m, 8), 1 }, .{ 32, 8, 1 });
}

fn dispatchPlanWithPso(
    enc: *qs.Encoder,
    plan: AffineMatmulPlan,
    pso: qs.Pipeline,
    accum_pso: ?qs.Pipeline,
    x: Tensor,
    w_q: Tensor,
    w_scales: Tensor,
    w_biases: Tensor,
    y: Tensor,
    scratch: ?Tensor,
) Error!void {
    const tg_threads: u32 = plan.tg[0] * plan.tg[1] * plan.tg[2];
    try checkPso(pso, plan.bundle, tg_threads);

    switch (plan.kind) {
        .qmm_splitk => {
            const sc = scratch orelse return error.InsufficientScratch;
            const apso = accum_pso orelse return error.InvalidKernelId;
            try checkPso(apso, splitk_accum_bundle, 256);

            const facts: op_contract.Facts(MatmulArg) = .init(.{
                .x_in = x.facts(),
                .w_q = w_q.facts(),
                .w_scales = w_scales.facts(),
                .w_biases = w_biases.facts(),
                .y_out = sc.facts(),
            });
            const v = try op_contract.validate(&MATMUL_SPLITK_CONTRACT, .metal, &facts, {});
            try enc.bindPipeline(v.ticket(), pso);
            try enc.setTensorReadOnly(x, 0);
            try enc.setTensorReadOnly(w_q, 1);
            try enc.setTensorReadOnly(w_scales, 2);
            try enc.setTensorReadOnly(w_biases, 3);
            try enc.setTensor(sc, 4);
            const p_sk: graphs.MatmulSplitKParams = .{
                .m_dim = plan.m,
                .n_dim = plan.n,
                .k_dim = plan.k,
                .k_partition_size = plan.k_partition_size,
            };
            try enc.setValue(graphs.MatmulSplitKParams, &p_sk, 5);
            try enc.setThreadgroupMemory(plan.smem_bytes, 0);
            try enc.launchThreadgroups(v.ticket(), plan.grid, plan.tg);

            try encodeSplitKAccum(enc, plan, apso, sc, y);
        },
        .qmm_splitk_stock => {
            const sc = scratch orelse return error.InsufficientScratch;
            const apso = accum_pso orelse return error.InvalidKernelId;
            try checkPso(apso, splitk_accum_bundle, 256);

            const facts: op_contract.Facts(MatmulArg) = .init(.{
                .x_in = x.facts(),
                .w_q = w_q.facts(),
                .w_scales = w_scales.facts(),
                .w_biases = w_biases.facts(),
                .y_out = sc.facts(),
            });
            const v = try op_contract.validate(&MATMUL_SPLITK_CONTRACT, .metal, &facts, {});
            try enc.bindPipeline(v.ticket(), pso);
            // `affine_qmm_t_splitk` argument table (`quantized.h`).
            try enc.setTensorReadOnly(w_q, 0);
            try enc.setTensorReadOnly(w_scales, 1);
            try enc.setTensorReadOnly(w_biases, 2);
            try enc.setTensorReadOnly(x, 3);
            try enc.setTensor(sc, 4);
            const k_i: i32 = @intCast(plan.k);
            const n_i: i32 = @intCast(plan.n);
            const m_i: i32 = @intCast(plan.m);
            const k_part: i32 = @intCast(plan.k_partition_size);
            const p_stride: i32 = std.math.cast(i32, @as(u64, plan.m) * plan.n) orelse return error.InvalidShape;
            try enc.setValue(i32, &k_i, 5);
            try enc.setValue(i32, &n_i, 6);
            try enc.setValue(i32, &m_i, 7);
            try enc.setValue(i32, &k_part, 8);
            try enc.setValue(i32, &p_stride, 9);
            try enc.launchThreadgroups(v.ticket(), plan.grid, plan.tg);

            try encodeSplitKAccum(enc, plan, apso, sc, y);
        },
        .qmm_staged, .qmm_tgp_bm64, .qmm_tgp_bm32 => {
            const facts: op_contract.Facts(MatmulArg) = .init(.{
                .x_in = x.facts(),
                .w_q = w_q.facts(),
                .w_scales = w_scales.facts(),
                .w_biases = w_biases.facts(),
                .y_out = y.facts(),
            });
            const v = try op_contract.validate(&MATMUL_BF16_CONTRACT, .metal, &facts, {});
            try enc.bindPipeline(v.ticket(), pso);
            try enc.setTensorReadOnly(x, 0);
            try enc.setTensorReadOnly(w_q, 1);
            try enc.setTensorReadOnly(w_scales, 2);
            try enc.setTensorReadOnly(w_biases, 3);
            try enc.setTensor(y, 4);
            const p_mm: graphs.MatmulParams = .{
                .m_dim = plan.m,
                .n_dim = plan.n,
                .k_dim = plan.k,
            };
            try enc.setValue(graphs.MatmulParams, &p_mm, 5);
            try enc.setThreadgroupMemory(plan.smem_bytes, 0);
            try enc.launchThreadgroups(v.ticket(), plan.grid, plan.tg);
        },
        .qmv_fast, .qmv_general, .qmv_wide, .qmv_nax => {
            const facts: op_contract.Facts(MatmulArg) = .init(.{
                .x_in = x.facts(),
                .w_q = w_q.facts(),
                .w_scales = w_scales.facts(),
                .w_biases = w_biases.facts(),
                .y_out = y.facts(),
            });
            const v = try op_contract.validate(&MATMUL_BF16_CONTRACT, .metal, &facts, {});
            try enc.bindPipeline(v.ticket(), pso);
            try enc.setTensorReadOnly(x, 0);
            try enc.setTensorReadOnly(w_q, 1);
            try enc.setTensorReadOnly(w_scales, 2);
            try enc.setTensorReadOnly(w_biases, 3);
            try enc.setTensor(y, 4);
            const p_qmv: graphs.QmvParams = .{
                .m_dim = plan.m,
                .n_dim = plan.n,
                .k_dim = plan.k,
            };
            try enc.setValue(graphs.QmvParams, &p_qmv, 5);
            if (plan.smem_bytes > 0) {
                try enc.setThreadgroupMemory(plan.smem_bytes, 0);
            }
            try enc.launchThreadgroups(v.ticket(), plan.grid, plan.tg);
        },
    }
}

/// Encode a parameterized MLX affine quantized BF16 matmul into an existing compute encoder.
/// Resolves pipelines from `pipelines` (zero runtime JIT when precompiled via `allServedBundles()`).
pub fn encodeAffineMatmul(
    dev: *const qs.Device,
    pipelines: *qs.PipelineCache,
    enc: *qs.Encoder,
    fmt: AffineFormat,
    x: Tensor,
    w_q: Tensor,
    w_scales: Tensor,
    w_biases: Tensor,
    y: Tensor,
    scratch: ?Tensor,
) Error!AffineMatmulPlan {
    const dims = try validateOperands(fmt, x, w_q, w_scales, w_biases, y);
    const plan = try planAffineMatmul(DeviceProfile.fromDevice(dev), fmt, dims.m, dims.n, dims.k, x.byteOffset(), w_q.byteOffset());
    try validatePlanAndScratch(plan, x, w_q, w_scales, w_biases, y, scratch);
    const pso = try pipelines.getOrCompileBundle(dev.*, plan.bundle);
    const accum_pso: ?qs.Pipeline = if (plan.accum_bundle) |ab| try pipelines.getOrCompileBundle(dev.*, ab) else null;
    try dispatchPlanWithPso(enc, plan, pso, accum_pso, x, w_q, w_scales, w_biases, y, scratch);
    return plan;
}

/// Encode with caller-supplied pipelines (for fresh-pipeline A/B/B/A retries and compiled GPU mutants).
pub fn encodeAffineMatmulWithPlanAndPso(
    enc: *qs.Encoder,
    plan: AffineMatmulPlan,
    pso: qs.Pipeline,
    accum_pso: ?qs.Pipeline,
    x: Tensor,
    w_q: Tensor,
    w_scales: Tensor,
    w_biases: Tensor,
    y: Tensor,
    scratch: ?Tensor,
) Error!void {
    const dims = try validateOperands(plan.format, x, w_q, w_scales, w_biases, y);
    if (dims.m != plan.m or dims.n != plan.n or dims.k != plan.k) return error.InvalidShape;
    try validatePlanAndScratch(plan, x, w_q, w_scales, w_biases, y, scratch);
    try dispatchPlanWithPso(enc, plan, pso, accum_pso, x, w_q, w_scales, w_biases, y, scratch);
}

// ── Comptime ABI Verification (pins every buffer slot & Params layout against KGDAG) ──

comptime {
    @setEvalBranchQuota(400_000);
    // 1. Staged MatmulCore ABI: x_in=0, w_q=1, w_scales=2, w_biases=3, y_out=4, Params=5.
    const staged_abi = fusion.params.deriveRootAbiLayout(graphs.Q8_G64_SUITE[0].graph.single, .metal);
    if (staged_abi.buffers.len != 5) @compileError("NaxBf16MatmulCore staged expects 5 buffers");
    if (!std.mem.eql(u8, staged_abi.buffers[0].name, "x_in")) @compileError("slot 0 must be x_in");
    if (!std.mem.eql(u8, staged_abi.buffers[1].name, "w_q")) @compileError("slot 1 must be w_q");
    if (!std.mem.eql(u8, staged_abi.buffers[2].name, "w_scales")) @compileError("slot 2 must be w_scales");
    if (!std.mem.eql(u8, staged_abi.buffers[3].name, "w_biases")) @compileError("slot 3 must be w_biases");
    if (!std.mem.eql(u8, staged_abi.buffers[4].name, "y_out")) @compileError("slot 4 must be y_out");
    if (staged_abi.params_buffer_index != 5) @compileError("MatmulCore params slot must be 5");
    if (staged_abi.params_size != @sizeOf(graphs.MatmulParams)) @compileError("MatmulParams size mismatch");
    if (!std.mem.eql(u8, staged_abi.param_fields[0].name, "m_dim") or
        !std.mem.eql(u8, staged_abi.param_fields[1].name, "n_dim") or
        !std.mem.eql(u8, staged_abi.param_fields[2].name, "k_dim"))
        @compileError("MatmulParams scalar field order mismatch");

    // 2. Split-K MatmulCore ABI: same 5 buffers + {m_dim, n_dim, k_dim, k_partition_size}.
    const sk_abi = fusion.params.deriveRootAbiLayout(graphs.Q8_G64_SUITE[1].graph.single, .metal);
    if (sk_abi.buffers.len != 5 or sk_abi.params_buffer_index != 5) @compileError("SplitK MatmulCore buffer layout mismatch");
    if (sk_abi.params_size != @sizeOf(graphs.MatmulSplitKParams)) @compileError("MatmulSplitKParams size mismatch");
    if (!std.mem.eql(u8, sk_abi.param_fields[0].name, "m_dim") or
        !std.mem.eql(u8, sk_abi.param_fields[1].name, "n_dim") or
        !std.mem.eql(u8, sk_abi.param_fields[2].name, "k_dim") or
        !std.mem.eql(u8, sk_abi.param_fields[3].name, "k_partition_size"))
        @compileError("MatmulSplitKParams scalar field order mismatch");

    // 3. QMV MapCore ABI (fast, general, wide, nax): x_in=0, w_q=1, w_scales=2, w_biases=3, y_out=4, Params=5.
    for ([_]usize{ 4, 5, 6, 13 }) |idx| {
        const qmv_abi = fusion.params.deriveRootAbiLayout(graphs.Q8_G64_SUITE[idx].graph.single, .metal);
        if (qmv_abi.buffers.len != 5 or qmv_abi.params_buffer_index != 5) @compileError("QMV buffer layout mismatch");
        if (!std.mem.eql(u8, qmv_abi.buffers[0].name, "x_in")) @compileError("QMV slot 0 must be x_in");
        if (!std.mem.eql(u8, qmv_abi.buffers[1].name, "w_q")) @compileError("QMV slot 1 must be w_q");
        if (!std.mem.eql(u8, qmv_abi.buffers[2].name, "w_scales")) @compileError("QMV slot 2 must be w_scales");
        if (!std.mem.eql(u8, qmv_abi.buffers[3].name, "w_biases")) @compileError("QMV slot 3 must be w_biases");
        if (!std.mem.eql(u8, qmv_abi.buffers[4].name, "y_out")) @compileError("QMV slot 4 must be y_out");
        if (qmv_abi.params_size != @sizeOf(graphs.QmvParams)) @compileError("QmvParams size mismatch");
    }

    // 4. Split-K Accumulator ABI: c_split=0, y_out=1, Params=2.
    const acc_abi = fusion.params.deriveRootAbiLayout(graphs.graph_splitk_accum_bf16.single, .metal);
    if (acc_abi.buffers.len != 2 or acc_abi.params_buffer_index != 2) @compileError("SplitKAccum buffer layout mismatch");
    if (!std.mem.eql(u8, acc_abi.buffers[0].name, "c_split") or !std.mem.eql(u8, acc_abi.buffers[1].name, "y_out"))
        @compileError("SplitKAccum slot names mismatch");
    if (acc_abi.params_size != @sizeOf(graphs.SplitKAccumParams)) @compileError("SplitKAccumParams size mismatch");
}

// ── Host Contract & Routing Unit Tests ──

fn dummyTensor2d(buf_id: usize, byte_offset: usize, r: i32, c_dim: i32, dt: qs.DType) Tensor {
    const shape = [_]i32{ r, c_dim };
    return Tensor.initContiguous(@ptrFromInt(buf_id * 0x10000), byte_offset, null, &shape, dt) catch unreachable;
}

test "host: affine_matmul MLX 0.33.0 routing covers all oQ4e shapes & regimes" {
    const m5_ultra: DeviceProfile = .{ .supports_nax = true, .arch_gen = 17, .arch_size = 'd', .gpu_cores = 80 };
    const q8_g64: AffineFormat = .{ .bits = 8, .group_size = 64 };
    const q8_g128: AffineFormat = .{ .bits = 8, .group_size = 128 };
    const q6_g64: AffineFormat = .{ .bits = 6, .group_size = 64 };
    const q4_g32: AffineFormat = .{ .bits = 4, .group_size = 32 };

    // M = 1 fast QMV
    const p1 = try planAffineMatmul(m5_ultra, q8_g64, 1, 4096, 2048, 0, 0);
    try std.testing.expectEqual(ScheduleKind.qmv_fast, p1.kind);
    try std.testing.expectEqual(@as(usize, 0), p1.scratch_bytes);

    // M = 1 general QMV (K=192 not divisible by 256)
    const p1g = try planAffineMatmul(m5_ultra, q8_g64, 1, 4096, 192, 0, 0);
    try std.testing.expectEqual(ScheduleKind.qmv_general, p1g.kind);

    // M = 2..5 Q8-G64 -> qmv_wide (weights unpacked once)
    const p4 = try planAffineMatmul(m5_ultra, q8_g64, 4, 4096, 2048, 0, 0);
    try std.testing.expectEqual(ScheduleKind.qmv_wide, p4.kind);
    try std.testing.expectEqual(@as(u32, 4), p4.vecs_per_tg);

    // M = 6..16 Q8-G64 (N>=512, K>=1024, aligned) -> qmv_nax
    const p8 = try planAffineMatmul(m5_ultra, q8_g64, 8, 4096, 2048, 0, 0);
    try std.testing.expectEqual(ScheduleKind.qmv_nax, p8.kind);
    try std.testing.expectEqual(graphs.QMV_NAX_SMEM_BYTES, p8.smem_bytes);

    // M = 8 Q8-G128 (512x2048) -> qmv_nax; (2048x512, K<1024): M=7 -> qmv_wide v7, M=8 (mid_rows, M*N>=16384) -> qmm_splitk
    const p8_g128_a = try planAffineMatmul(m5_ultra, q8_g128, 8, 512, 2048, 0, 0);
    try std.testing.expectEqual(ScheduleKind.qmv_nax, p8_g128_a.kind);
    const p7_g128_b = try planAffineMatmul(m5_ultra, q8_g128, 7, 2048, 512, 0, 0);
    try std.testing.expectEqual(ScheduleKind.qmv_wide, p7_g128_b.kind);
    try std.testing.expectEqual(@as(u32, 7), p7_g128_b.vecs_per_tg);
    const p8_g128_b = try planAffineMatmul(m5_ultra, q8_g128, 8, 2048, 512, 0, 0);
    try std.testing.expectEqual(ScheduleKind.qmm_splitk, p8_g128_b.kind);

    // Q6-G64 lm_head (N=248320, K=2048): M=1 -> qmv_fast, M=2..5 -> qmv_wide, M=6..8 -> qmv_nax
    const lm1 = try planAffineMatmul(m5_ultra, q6_g64, 1, 248320, 2048, 0, 0);
    try std.testing.expectEqual(ScheduleKind.qmv_fast, lm1.kind);
    const lm4 = try planAffineMatmul(m5_ultra, q6_g64, 4, 248320, 2048, 0, 0);
    try std.testing.expectEqual(ScheduleKind.qmv_wide, lm4.kind);
    const lm8 = try planAffineMatmul(m5_ultra, q6_g64, 8, 248320, 2048, 0, 0);
    try std.testing.expectEqual(ScheduleKind.qmv_nax, lm8.kind);

    // Prefill NAX split-K (M=64, N=512, K=2048 -> tiles=8, split_k=4)
    const p_sk = try planAffineMatmul(m5_ultra, q8_g64, 64, 512, 2048, 0, 0);
    try std.testing.expectEqual(ScheduleKind.qmm_splitk, p_sk.kind);
    try std.testing.expect(p_sk.split_k > 1);
    try std.testing.expectEqual(@as(usize, p_sk.split_k) * 64 * 512 * 4, p_sk.scratch_bytes);

    // Prefill NAX staged (M=512, N=4096, K=2048 -> tiles=512 > 128, split_k=1)
    const p_st = try planAffineMatmul(m5_ultra, q8_g64, 512, 4096, 2048, 0, 0);
    try std.testing.expectEqual(ScheduleKind.qmm_staged, p_st.kind);
    try std.testing.expectEqual(@as(usize, 0), p_st.scratch_bytes);

    // Prefill unaligned N (oQ4e N=1, 4, 32): stock's non-NAX split-K, then the TGP kernel once one partition is left
    const p_n32 = try planAffineMatmul(m5_ultra, q8_g64, 512, 32, 2048, 0, 0);
    try std.testing.expectEqual(ScheduleKind.qmm_splitk_stock, p_n32.kind);
    try std.testing.expectEqual(@as(u32, 32), p_n32.split_k);
    try std.testing.expectEqual(@as(usize, 32) * 512 * 32 * 4, p_n32.scratch_bytes);
    const p_n4 = try planAffineMatmul(m5_ultra, q8_g64, 16, 4, 8192, 0, 0);
    try std.testing.expectEqual(ScheduleKind.qmm_splitk_stock, p_n4.kind);
    try std.testing.expectEqual(@as(u32, 128), p_n4.split_k);
    const p_n1 = try planAffineMatmul(m5_ultra, q8_g64, 16, 1, 2048, 0, 0);
    try std.testing.expectEqual(ScheduleKind.qmv_wide, p_n1.kind);
    const p_tgp64 = try planAffineMatmul(m5_ultra, q8_g64, 65, 16416, 2048, 0, 0);
    try std.testing.expectEqual(ScheduleKind.qmm_tgp_bm64, p_tgp64.kind);
    const p_tgp32 = try planAffineMatmul(m5_ultra, q8_g64, 24, 16416, 2048, 0, 0);
    try std.testing.expectEqual(ScheduleKind.qmm_tgp_bm32, p_tgp32.kind);

    // Q4-G32 proof routes (M=4 -> qmv_nax since bits==4 min_rows=4; M=512 -> qmm_staged)
    const p_q4_4 = try planAffineMatmul(m5_ultra, q4_g32, 4, 512, 2048, 0, 0);
    try std.testing.expectEqual(ScheduleKind.qmv_nax, p_q4_4.kind);
    const p_q4_512 = try planAffineMatmul(m5_ultra, q4_g32, 512, 4096, 2048, 0, 0);
    try std.testing.expectEqual(ScheduleKind.qmm_staged, p_q4_512.kind);
}

/// Every oQ4e linear at M = 1, 4, 8, 16, 512 (lm_head at 1, 4, 8) with the kernel MLX 0.33.0 runs for
/// it, worked out by hand from `quantized.cpp` (`QuantizedMatmul::eval_gpu`, `dispatch_qmv`,
/// `dispatch_qmm_t`, `qmm_splitk`). Same names on the M5 Ultra box (g17d, 80 cores) and the M5 Max
/// laptop (g17s, 40 cores): the split counts differ there, the kernels do not.
const OQ4E_STOCK_ROUTES = [_]struct { label: []const u8, fmt: AffineFormat, m: u32, n: u32, k: u32, stock: []const u8 }{
    .{ .label = "qkv_q_ple_key m1", .fmt = .{ .bits = 8, .group_size = 64 }, .m = 1, .n = 8192, .k = 2048, .stock = "affine_qmv_fast_bfloat16_t_gs_64_b_8_hgs_0_batch_0_pr_0_r_4" },
    .{ .label = "qkv_q_ple_key m4", .fmt = .{ .bits = 8, .group_size = 64 }, .m = 4, .n = 8192, .k = 2048, .stock = "affine_qmv_wide_bfloat16_t_gs_64_b_8_hgs_0_nv_4_kl_8_batch_0" },
    .{ .label = "qkv_q_ple_key m8", .fmt = .{ .bits = 8, .group_size = 64 }, .m = 8, .n = 8192, .k = 2048, .stock = "affine_qmv_nax_bfloat16_t_gs_64_b_8_hgs_0_wk_8_bn_32" },
    .{ .label = "qkv_q_ple_key m16", .fmt = .{ .bits = 8, .group_size = 64 }, .m = 16, .n = 8192, .k = 2048, .stock = "affine_qmv_nax_bfloat16_t_gs_64_b_8_hgs_0_wk_8_bn_32" },
    .{ .label = "qkv_q_ple_key m512", .fmt = .{ .bits = 8, .group_size = 64 }, .m = 512, .n = 8192, .k = 2048, .stock = "affine_qmm_t_nax_bfloat16_t_gs_64_b_8_hgs_0_alN_1_batch_0_bm_64_bn_64_wm_4_wn_1" },
    .{ .label = "in_proj_z m1", .fmt = .{ .bits = 8, .group_size = 64 }, .m = 1, .n = 4096, .k = 2048, .stock = "affine_qmv_fast_bfloat16_t_gs_64_b_8_hgs_0_batch_0_pr_0_r_4" },
    .{ .label = "in_proj_z m4", .fmt = .{ .bits = 8, .group_size = 64 }, .m = 4, .n = 4096, .k = 2048, .stock = "affine_qmv_wide_bfloat16_t_gs_64_b_8_hgs_0_nv_4_kl_8_batch_0" },
    .{ .label = "in_proj_z m8", .fmt = .{ .bits = 8, .group_size = 64 }, .m = 8, .n = 4096, .k = 2048, .stock = "affine_qmv_nax_bfloat16_t_gs_64_b_8_hgs_0_wk_8_bn_32" },
    .{ .label = "in_proj_z m16", .fmt = .{ .bits = 8, .group_size = 64 }, .m = 16, .n = 4096, .k = 2048, .stock = "affine_qmv_nax_bfloat16_t_gs_64_b_8_hgs_0_wk_8_bn_32" },
    .{ .label = "in_proj_z m512", .fmt = .{ .bits = 8, .group_size = 64 }, .m = 512, .n = 4096, .k = 2048, .stock = "affine_qmm_t_nax_bfloat16_t_gs_64_b_8_hgs_0_alN_1_batch_0_bm_64_bn_64_wm_4_wn_1" },
    .{ .label = "out_o_proj m1", .fmt = .{ .bits = 8, .group_size = 64 }, .m = 1, .n = 2048, .k = 4096, .stock = "affine_qmv_fast_bfloat16_t_gs_64_b_8_hgs_0_batch_0_pr_0_r_4" },
    .{ .label = "out_o_proj m4", .fmt = .{ .bits = 8, .group_size = 64 }, .m = 4, .n = 2048, .k = 4096, .stock = "affine_qmv_wide_bfloat16_t_gs_64_b_8_hgs_0_nv_4_kl_8_batch_0" },
    .{ .label = "out_o_proj m8", .fmt = .{ .bits = 8, .group_size = 64 }, .m = 8, .n = 2048, .k = 4096, .stock = "affine_qmv_nax_bfloat16_t_gs_64_b_8_hgs_0_wk_8_bn_32" },
    .{ .label = "out_o_proj m16", .fmt = .{ .bits = 8, .group_size = 64 }, .m = 16, .n = 2048, .k = 4096, .stock = "affine_qmv_nax_bfloat16_t_gs_64_b_8_hgs_0_wk_8_bn_32" },
    .{ .label = "out_o_proj m512", .fmt = .{ .bits = 8, .group_size = 64 }, .m = 512, .n = 2048, .k = 4096, .stock = "affine_qmm_t_nax_bfloat16_t_gs_64_b_8_hgs_0_alN_1_batch_0_bm_64_bn_64_wm_4_wn_1" },
    .{ .label = "ple_value m1", .fmt = .{ .bits = 8, .group_size = 64 }, .m = 1, .n = 2048, .k = 2048, .stock = "affine_qmv_fast_bfloat16_t_gs_64_b_8_hgs_0_batch_0_pr_0_r_4" },
    .{ .label = "ple_value m4", .fmt = .{ .bits = 8, .group_size = 64 }, .m = 4, .n = 2048, .k = 2048, .stock = "affine_qmv_wide_bfloat16_t_gs_64_b_8_hgs_0_nv_4_kl_8_batch_0" },
    .{ .label = "ple_value m8", .fmt = .{ .bits = 8, .group_size = 64 }, .m = 8, .n = 2048, .k = 2048, .stock = "affine_qmv_nax_bfloat16_t_gs_64_b_8_hgs_0_wk_8_bn_32" },
    .{ .label = "ple_value m16", .fmt = .{ .bits = 8, .group_size = 64 }, .m = 16, .n = 2048, .k = 2048, .stock = "affine_qmv_nax_bfloat16_t_gs_64_b_8_hgs_0_wk_8_bn_32" },
    .{ .label = "ple_value m512", .fmt = .{ .bits = 8, .group_size = 64 }, .m = 512, .n = 2048, .k = 2048, .stock = "affine_qmm_t_nax_bfloat16_t_gs_64_b_8_hgs_0_alN_1_batch_0_bm_64_bn_64_wm_4_wn_1" },
    .{ .label = "index_qk m1", .fmt = .{ .bits = 8, .group_size = 64 }, .m = 1, .n = 640, .k = 2048, .stock = "affine_qmv_fast_bfloat16_t_gs_64_b_8_hgs_0_batch_0_pr_0_r_4" },
    .{ .label = "index_qk m4", .fmt = .{ .bits = 8, .group_size = 64 }, .m = 4, .n = 640, .k = 2048, .stock = "affine_qmv_wide_bfloat16_t_gs_64_b_8_hgs_0_nv_4_kl_8_batch_0" },
    .{ .label = "index_qk m8", .fmt = .{ .bits = 8, .group_size = 64 }, .m = 8, .n = 640, .k = 2048, .stock = "affine_qmv_nax_bfloat16_t_gs_64_b_8_hgs_0_wk_8_bn_32" },
    .{ .label = "index_qk m16", .fmt = .{ .bits = 8, .group_size = 64 }, .m = 16, .n = 640, .k = 2048, .stock = "affine_qmv_nax_bfloat16_t_gs_64_b_8_hgs_0_wk_8_bn_32" },
    .{ .label = "index_qk m512", .fmt = .{ .bits = 8, .group_size = 64 }, .m = 512, .n = 640, .k = 2048, .stock = "affine_qmm_t_nax_splitk_bfloat16_t_gs_64_b_8_hgs_0_alN_1_batch_0_bm_64_bn_64_wm_4_wn_1" },
    .{ .label = "k_v_proj m1", .fmt = .{ .bits = 8, .group_size = 64 }, .m = 1, .n = 512, .k = 2048, .stock = "affine_qmv_fast_bfloat16_t_gs_64_b_8_hgs_0_batch_0_pr_0_r_4" },
    .{ .label = "k_v_proj m4", .fmt = .{ .bits = 8, .group_size = 64 }, .m = 4, .n = 512, .k = 2048, .stock = "affine_qmv_wide_bfloat16_t_gs_64_b_8_hgs_0_nv_4_kl_8_batch_0" },
    .{ .label = "k_v_proj m8", .fmt = .{ .bits = 8, .group_size = 64 }, .m = 8, .n = 512, .k = 2048, .stock = "affine_qmv_nax_bfloat16_t_gs_64_b_8_hgs_0_wk_8_bn_32" },
    .{ .label = "k_v_proj m16", .fmt = .{ .bits = 8, .group_size = 64 }, .m = 16, .n = 512, .k = 2048, .stock = "affine_qmv_nax_bfloat16_t_gs_64_b_8_hgs_0_wk_8_bn_32" },
    .{ .label = "k_v_proj m512", .fmt = .{ .bits = 8, .group_size = 64 }, .m = 512, .n = 512, .k = 2048, .stock = "affine_qmm_t_nax_splitk_bfloat16_t_gs_64_b_8_hgs_0_alN_1_batch_0_bm_64_bn_64_wm_4_wn_1" },
    .{ .label = "hc_mix_down m1", .fmt = .{ .bits = 8, .group_size = 64 }, .m = 1, .n = 256, .k = 8192, .stock = "affine_qmv_fast_bfloat16_t_gs_64_b_8_hgs_0_batch_0_pr_0_r_4" },
    .{ .label = "hc_mix_down m4", .fmt = .{ .bits = 8, .group_size = 64 }, .m = 4, .n = 256, .k = 8192, .stock = "affine_qmv_wide_bfloat16_t_gs_64_b_8_hgs_0_nv_4_kl_8_batch_0" },
    .{ .label = "hc_mix_down m8", .fmt = .{ .bits = 8, .group_size = 64 }, .m = 8, .n = 256, .k = 8192, .stock = "affine_qmv_wide_bfloat16_t_gs_64_b_8_hgs_0_nv_8_kl_8_batch_0" },
    .{ .label = "hc_mix_down m16", .fmt = .{ .bits = 8, .group_size = 64 }, .m = 16, .n = 256, .k = 8192, .stock = "affine_qmm_t_nax_splitk_bfloat16_t_gs_64_b_8_hgs_0_alN_1_batch_0_bm_64_bn_64_wm_4_wn_1" },
    .{ .label = "hc_mix_down m512", .fmt = .{ .bits = 8, .group_size = 64 }, .m = 512, .n = 256, .k = 8192, .stock = "affine_qmm_t_nax_splitk_bfloat16_t_gs_64_b_8_hgs_0_alN_1_batch_0_bm_64_bn_64_wm_4_wn_1" },
    .{ .label = "hc_mix_up m1", .fmt = .{ .bits = 8, .group_size = 64 }, .m = 1, .n = 8192, .k = 256, .stock = "affine_qmv_fast_bfloat16_t_gs_64_b_8_hgs_0_batch_0_pr_0_r_4" },
    .{ .label = "hc_mix_up m4", .fmt = .{ .bits = 8, .group_size = 64 }, .m = 4, .n = 8192, .k = 256, .stock = "affine_qmv_wide_bfloat16_t_gs_64_b_8_hgs_0_nv_4_kl_8_batch_0" },
    .{ .label = "hc_mix_up m8", .fmt = .{ .bits = 8, .group_size = 64 }, .m = 8, .n = 8192, .k = 256, .stock = "affine_qmm_t_nax_bfloat16_t_gs_64_b_8_hgs_0_alN_1_batch_0_bm_64_bn_64_wm_4_wn_1" },
    .{ .label = "hc_mix_up m16", .fmt = .{ .bits = 8, .group_size = 64 }, .m = 16, .n = 8192, .k = 256, .stock = "affine_qmm_t_nax_bfloat16_t_gs_64_b_8_hgs_0_alN_1_batch_0_bm_64_bn_64_wm_4_wn_1" },
    .{ .label = "hc_mix_up m512", .fmt = .{ .bits = 8, .group_size = 64 }, .m = 512, .n = 8192, .k = 256, .stock = "affine_qmm_t_nax_bfloat16_t_gs_64_b_8_hgs_0_alN_1_batch_0_bm_64_bn_64_wm_4_wn_1" },
    .{ .label = "in_proj_a_b m1", .fmt = .{ .bits = 8, .group_size = 64 }, .m = 1, .n = 32, .k = 2048, .stock = "affine_qmv_fast_bfloat16_t_gs_64_b_8_hgs_0_batch_0_pr_0_r_4" },
    .{ .label = "in_proj_a_b m4", .fmt = .{ .bits = 8, .group_size = 64 }, .m = 4, .n = 32, .k = 2048, .stock = "affine_qmv_wide_bfloat16_t_gs_64_b_8_hgs_0_nv_4_kl_8_batch_0" },
    .{ .label = "in_proj_a_b m8", .fmt = .{ .bits = 8, .group_size = 64 }, .m = 8, .n = 32, .k = 2048, .stock = "affine_qmv_wide_bfloat16_t_gs_64_b_8_hgs_0_nv_8_kl_8_batch_0" },
    .{ .label = "in_proj_a_b m16", .fmt = .{ .bits = 8, .group_size = 64 }, .m = 16, .n = 32, .k = 2048, .stock = "affine_qmv_wide_bfloat16_t_gs_64_b_8_hgs_0_nv_8_kl_8_batch_0" },
    .{ .label = "in_proj_a_b m512", .fmt = .{ .bits = 8, .group_size = 64 }, .m = 512, .n = 32, .k = 2048, .stock = "affine_qmm_t_splitk_bfloat16_t_gs_64_b_8_hgs_0_alN_1_batch_0_bm_32_bn_32" },
    .{ .label = "hc_block_inject m1", .fmt = .{ .bits = 8, .group_size = 64 }, .m = 1, .n = 4, .k = 8192, .stock = "affine_qmv_fast_bfloat16_t_gs_64_b_8_hgs_0_batch_0_pr_1_r_4" },
    .{ .label = "hc_block_inject m4", .fmt = .{ .bits = 8, .group_size = 64 }, .m = 4, .n = 4, .k = 8192, .stock = "affine_qmv_wide_bfloat16_t_gs_64_b_8_hgs_0_nv_4_kl_8_batch_0" },
    .{ .label = "hc_block_inject m8", .fmt = .{ .bits = 8, .group_size = 64 }, .m = 8, .n = 4, .k = 8192, .stock = "affine_qmv_wide_bfloat16_t_gs_64_b_8_hgs_0_nv_8_kl_8_batch_0" },
    .{ .label = "hc_block_inject m16", .fmt = .{ .bits = 8, .group_size = 64 }, .m = 16, .n = 4, .k = 8192, .stock = "affine_qmm_t_splitk_bfloat16_t_gs_64_b_8_hgs_0_alN_0_batch_0_bm_32_bn_32" },
    .{ .label = "hc_block_inject m512", .fmt = .{ .bits = 8, .group_size = 64 }, .m = 512, .n = 4, .k = 8192, .stock = "affine_qmm_t_splitk_bfloat16_t_gs_64_b_8_hgs_0_alN_0_batch_0_bm_32_bn_32" },
    .{ .label = "shared_expert_gate m1", .fmt = .{ .bits = 8, .group_size = 64 }, .m = 1, .n = 1, .k = 2048, .stock = "affine_qmv_fast_bfloat16_t_gs_64_b_8_hgs_0_batch_0_pr_1_r_4" },
    .{ .label = "shared_expert_gate m4", .fmt = .{ .bits = 8, .group_size = 64 }, .m = 4, .n = 1, .k = 2048, .stock = "affine_qmv_wide_bfloat16_t_gs_64_b_8_hgs_0_nv_4_kl_8_batch_0" },
    .{ .label = "shared_expert_gate m8", .fmt = .{ .bits = 8, .group_size = 64 }, .m = 8, .n = 1, .k = 2048, .stock = "affine_qmv_wide_bfloat16_t_gs_64_b_8_hgs_0_nv_8_kl_8_batch_0" },
    .{ .label = "shared_expert_gate m16", .fmt = .{ .bits = 8, .group_size = 64 }, .m = 16, .n = 1, .k = 2048, .stock = "affine_qmv_wide_bfloat16_t_gs_64_b_8_hgs_0_nv_8_kl_8_batch_0" },
    .{ .label = "shared_expert_gate m512", .fmt = .{ .bits = 8, .group_size = 64 }, .m = 512, .n = 1, .k = 2048, .stock = "affine_qmm_t_splitk_bfloat16_t_gs_64_b_8_hgs_0_alN_0_batch_0_bm_32_bn_32" },
    .{ .label = "shared_gate_up m1", .fmt = .{ .bits = 8, .group_size = 128 }, .m = 1, .n = 512, .k = 2048, .stock = "affine_qmv_fast_bfloat16_t_gs_128_b_8_hgs_0_batch_0_pr_0_r_4" },
    .{ .label = "shared_gate_up m4", .fmt = .{ .bits = 8, .group_size = 128 }, .m = 4, .n = 512, .k = 2048, .stock = "affine_qmv_wide_bfloat16_t_gs_128_b_8_hgs_0_nv_4_kl_8_batch_0" },
    .{ .label = "shared_gate_up m8", .fmt = .{ .bits = 8, .group_size = 128 }, .m = 8, .n = 512, .k = 2048, .stock = "affine_qmv_nax_bfloat16_t_gs_128_b_8_hgs_0_wk_8_bn_32" },
    .{ .label = "shared_gate_up m16", .fmt = .{ .bits = 8, .group_size = 128 }, .m = 16, .n = 512, .k = 2048, .stock = "affine_qmv_nax_bfloat16_t_gs_128_b_8_hgs_0_wk_8_bn_32" },
    .{ .label = "shared_gate_up m512", .fmt = .{ .bits = 8, .group_size = 128 }, .m = 512, .n = 512, .k = 2048, .stock = "affine_qmm_t_nax_splitk_bfloat16_t_gs_128_b_8_hgs_0_alN_1_batch_0_bm_64_bn_64_wm_4_wn_1" },
    .{ .label = "shared_down m1", .fmt = .{ .bits = 8, .group_size = 128 }, .m = 1, .n = 2048, .k = 512, .stock = "affine_qmv_fast_bfloat16_t_gs_128_b_8_hgs_0_batch_0_pr_0_r_4" },
    .{ .label = "shared_down m4", .fmt = .{ .bits = 8, .group_size = 128 }, .m = 4, .n = 2048, .k = 512, .stock = "affine_qmv_wide_bfloat16_t_gs_128_b_8_hgs_0_nv_4_kl_8_batch_0" },
    .{ .label = "shared_down m8", .fmt = .{ .bits = 8, .group_size = 128 }, .m = 8, .n = 2048, .k = 512, .stock = "affine_qmm_t_nax_splitk_bfloat16_t_gs_128_b_8_hgs_0_alN_1_batch_0_bm_64_bn_64_wm_4_wn_1" },
    .{ .label = "shared_down m16", .fmt = .{ .bits = 8, .group_size = 128 }, .m = 16, .n = 2048, .k = 512, .stock = "affine_qmm_t_nax_splitk_bfloat16_t_gs_128_b_8_hgs_0_alN_1_batch_0_bm_64_bn_64_wm_4_wn_1" },
    .{ .label = "shared_down m512", .fmt = .{ .bits = 8, .group_size = 128 }, .m = 512, .n = 2048, .k = 512, .stock = "affine_qmm_t_nax_bfloat16_t_gs_128_b_8_hgs_0_alN_1_batch_0_bm_64_bn_64_wm_4_wn_1" },
    .{ .label = "lm_head m1", .fmt = .{ .bits = 6, .group_size = 64 }, .m = 1, .n = 248320, .k = 2048, .stock = "affine_qmv_fast_bfloat16_t_gs_64_b_6_hgs_0_batch_0_pr_0_r_4" },
    .{ .label = "lm_head m4", .fmt = .{ .bits = 6, .group_size = 64 }, .m = 4, .n = 248320, .k = 2048, .stock = "affine_qmv_wide_bfloat16_t_gs_64_b_6_hgs_0_nv_4_kl_8_batch_0" },
    .{ .label = "lm_head m8", .fmt = .{ .bits = 6, .group_size = 64 }, .m = 8, .n = 248320, .k = 2048, .stock = "affine_qmv_nax_bfloat16_t_gs_64_b_6_hgs_0_wk_8_bn_32" },
};

test "host: every oQ4e linear x M runs the kernel MLX 0.33.0 runs (hand-written table)" {
    const profiles = [_]DeviceProfile{
        .{ .supports_nax = true, .arch_gen = 17, .arch_size = 'd', .gpu_cores = 80 },
        .{ .supports_nax = true, .arch_gen = 17, .arch_size = 's', .gpu_cores = 40 },
    };
    var mismatches: usize = 0;
    for (profiles) |prof| {
        for (OQ4E_STOCK_ROUTES) |row| {
            const plan = try planAffineMatmul(prof, row.fmt, row.m, row.n, row.k, 0, 0);
            var buf: [160]u8 = undefined;
            const got = stockKernelName(plan, &buf);
            if (!std.mem.eql(u8, got, row.stock)) {
                std.debug.print("[OQ4E-ROUTE] {s} (g{d}{c}): want {s}, got {s} ({s})\n", .{ row.label, prof.arch_gen, prof.arch_size, row.stock, got, @tagName(plan.kind) });
                mismatches += 1;
            }
        }
    }
    try std.testing.expectEqual(@as(usize, 0), mismatches);
}

test "host: affine_matmul fail-closed refusals (format, shape, dtype, alignment, aliasing, scratch)" {
    const m5_ultra: DeviceProfile = .{ .supports_nax = true, .arch_gen = 17, .arch_size = 'd', .gpu_cores = 80 };
    const q8_g64: AffineFormat = .{ .bits = 8, .group_size = 64 };

    // Unsupported bits / group_size / non-NAX device
    try std.testing.expectError(error.UnsupportedFormat, planAffineMatmul(m5_ultra, .{ .bits = 3, .group_size = 64 }, 1, 256, 256, 0, 0));
    try std.testing.expectError(error.UnsupportedFormat, planAffineMatmul(m5_ultra, .{ .bits = 8, .group_size = 16 }, 1, 256, 256, 0, 0));
    try std.testing.expectError(error.UnsupportedFormat, planAffineMatmul(.{ .supports_nax = false }, q8_g64, 1, 256, 256, 0, 0));

    // Invalid shapes (M=0, K not divisible by group_size)
    try std.testing.expectError(error.InvalidShape, planAffineMatmul(m5_ultra, q8_g64, 0, 256, 256, 0, 0));
    try std.testing.expectError(error.InvalidShape, planAffineMatmul(m5_ultra, q8_g64, 1, 256, 96, 0, 0));

    // Operand validation refusals
    const x = dummyTensor2d(1, 0, 64, 256, .bfloat16);
    const w_q = dummyTensor2d(2, 0, 128, 64, .uint32);
    const w_s = dummyTensor2d(3, 0, 128, 4, .bfloat16);
    const w_b = dummyTensor2d(4, 0, 128, 4, .bfloat16);
    const y = dummyTensor2d(5, 0, 64, 128, .bfloat16);

    _ = try validateOperands(q8_g64, x, w_q, w_s, w_b, y);

    // Wrong dtype
    const bad_x = dummyTensor2d(1, 0, 64, 256, .float16);
    try std.testing.expectError(error.UnsupportedDtype, validateOperands(q8_g64, bad_x, w_q, w_s, w_b, y));

    // Wrong w_q cols
    const bad_w = dummyTensor2d(2, 0, 128, 32, .uint32);
    try std.testing.expectError(error.InvalidShape, validateOperands(q8_g64, x, bad_w, w_s, w_b, y));

    // Wrong scale cols
    const bad_s = dummyTensor2d(3, 0, 128, 2, .bfloat16);
    try std.testing.expectError(error.InvalidShape, validateOperands(q8_g64, x, w_q, bad_s, w_b, y));

    // Unaligned w_q offset
    const unal_w = dummyTensor2d(2, 2, 128, 64, .uint32);
    try std.testing.expectError(error.UnalignedBuffer, validateOperands(q8_g64, x, unal_w, w_s, w_b, y));

    // Output aliases input
    const alias_y = dummyTensor2d(1, 0, 64, 128, .bfloat16);
    try std.testing.expectError(error.AliasedOutput, validateOperands(q8_g64, x, w_q, w_s, w_b, alias_y));

    // Missing / too-small scratch for split-K plan
    const sk_plan = try planAffineMatmul(m5_ultra, q8_g64, 64, 512, 2048, 0, 0);
    try std.testing.expectEqual(ScheduleKind.qmm_splitk, sk_plan.kind);
    try std.testing.expectError(error.InsufficientScratch, validatePlanAndScratch(sk_plan, x, w_q, w_s, w_b, y, null));
    const tiny_sc = dummyTensor2d(6, 0, 1, 32, .float32);
    try std.testing.expectError(error.InsufficientScratch, validatePlanAndScratch(sk_plan, x, w_q, w_s, w_b, y, tiny_sc));
}
