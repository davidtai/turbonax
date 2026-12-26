// SPDX-License-Identifier: Apache-2.0
//! Fail-closed Quicksilver Metal OpContract dispatcher for parameterized MLX affine
//! quantized BF16 matmul (`groups/nax_bf16/`).
//!
//! Routes `(format, m, n, k, x_offset, w_offset, dev)` using Apple MLX 0.33.0's exact
//! dispatch rules (`quantized.cpp:89-149, 481-694, 1022-1555, 1749-1826, 2409-2560`)
//! directly to MLX 0.33.0's own vendored Metal kernels (`qs.metal_units`):
//!   - `M <= 16` & `useQmvMma` -> `affine_qmv_nax` (`WK=8, BN=32`)
//!   - `M = 2..vector_limit-1` -> `affine_qmv_wide` (`VECS_PER_TG in {2..8}`)
//!   - `M = 1`                 -> `affine_qmv_fast` (`K % qmvFastKAlignment == 0`) or `affine_qmv`
//!   - Prefill (`M >= vector_limit` or `mid_rows`):
//!       * `useQmmNaxSplitK` & `split_k > 1` -> `affine_qmm_t_nax_splitk` + `qs_mlx_gemm_splitk_accum_bf16_f32`
//!       * no NAX split-K & `qmm_splitk` picks `split_k > 1` (`N % 64 != 0`, e.g. `N = 1, 4, 32`) ->
//!         `affine_qmm_t_splitk` (`BM=BN=BK=32`) + `qs_mlx_gemm_splitk_accum_bf16_f32`
//!       * `N % 64 == 0 && x_offset % 8 == 0` -> `affine_qmm_t_nax` (staged, `BM=64, BN=64, WM=4, WN=1`)
//!       * else (`N % 64 != 0` with one partition, or unaligned `x`) ->
//!         `affine_qmm_t_nax` (`BM=32/64, BN=64, WM=2, WN=2`)
//!
//! Every bundle is precompiled at build time (`allServedBundles()`), zero runtime JIT.

const std = @import("std");
const qs = @import("quicksilver");
const graphs = @import("graphs.zig");
const affine_dequant = @import("affine_dequant.zig");

const op_contract = qs.op_contract;
const Tensor = qs.Tensor;

pub const AffineFormat = graphs.AffineFormat;

/// Switch thresholds for `.qmm_dq_fused` (generalized `prefillDqGemm` across Q4/Q6/Q8):
/// - Wide prefill (`M >= 2048` when `min(N, K) < 4096` or `K >= 3*N`, else `max(2048, min(N, K) * 9 / 10)`
///   on dual-die Ultra NAX, matching `mlx-serve` `prefillDqGemmRowFloor`): dequantizes `[N, K]` once into
///   transient BF16 scratch (`MlxAffineDequantCore`) and dispatches dense NAX BF16 GEMM (`bf16GemmMlxNax`,
///   selecting `qs_mlx_gemm_fused_nax` / `splitk` / `thin`).
/// - Tiny-N (`N <= 4`, `M >= 64`): eliminates non-NAX `affine_qmm_t_splitk` (`split_k = 16..128`) on
///   `shared_expert_gate` `[1, 2048]` and `hc_block_inject` `[4, 8192]` via `qs_mlx_gemm_thin_nax`.
/// Falls back cleanly to stock `affine_qmm_t_*` whenever caller scratch is `null` or too small.
pub const DQ_FUSED_MIN_M: u32 = 2048;
pub const DQ_FUSED_TINY_N_MIN_M: u32 = 64;
pub const DQ_FUSED_TINY_N_MAX_N: u32 = 4;
pub const DQ_FUSED_MAX_SCRATCH_BYTES: usize = 256 * 1024 * 1024;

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
    qmm_dq_fused,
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
    dq_w_bytes: usize = 0,
    gemm_splitk_elems: usize = 0,
};

fn ceilDiv(a: u32, b: u32) u32 {
    return (a + b - 1) / b;
}

// ── Vendored MLX 0.33.0 Kernel Bundle Builders (`qs.metal_units`, `.mlx_safe`) ──

pub const splitk_accum_bundle: qs.KernelBundle = .{
    .fn_name_z = "qs_mlx_gemm_splitk_accum_bf16_f32",
    .msl_source = qs.metal_units.get(.qs_mlx_nax_splitk_accum).source,
    .math_mode = .mlx_safe,
};

const StockSplitKAccumParams = if (@hasDecl(qs.mlx_nax_gemm, "QsMlxSplitKAccumParams"))
    qs.mlx_nax_gemm.QsMlxSplitKAccumParams
else
    extern struct {
        k_partitions: i32,
        partition_stride: i32,
        ldd: i32,
        M: i32,
    };

fn stockQmvFastBundle(comptime fmt: AffineFormat, comptime partial_rows: u1) qs.KernelBundle {
    @setEvalBranchQuota(100_000);
    return .{
        .fn_name_z = std.fmt.comptimePrint(
            "affine_qmv_fast_bfloat16_t_gs_{d}_b_{d}_hgs_0_batch_0_pr_{d}_r_4",
            .{ fmt.group_size, fmt.bits, partial_rows },
        ),
        .msl_source = qs.metal_units.get(.kg_gather_quantized_qmv_bf16).source,
        .math_mode = .mlx_safe,
    };
}

fn stockQmvGeneralBundle(comptime fmt: AffineFormat) qs.KernelBundle {
    @setEvalBranchQuota(100_000);
    return .{
        .fn_name_z = std.fmt.comptimePrint(
            "affine_qmv_bfloat16_t_gs_{d}_b_{d}_hgs_0_batch_0_pr_0_r_4",
            .{ fmt.group_size, fmt.bits },
        ),
        .msl_source = qs.metal_units.get(.kg_gather_quantized_qmv_bf16).source,
        .math_mode = .mlx_safe,
    };
}

fn stockQmvWideBundle(comptime fmt: AffineFormat, comptime vecs: u32) qs.KernelBundle {
    @setEvalBranchQuota(100_000);
    return .{
        .fn_name_z = std.fmt.comptimePrint(
            "affine_qmv_wide_bfloat16_t_gs_{d}_b_{d}_hgs_0_nv_{d}_kl_8_batch_0",
            .{ fmt.group_size, fmt.bits, vecs },
        ),
        .msl_source = qs.metal_units.get(.kg_gather_quantized_qmv_bf16).source,
        .math_mode = .mlx_safe,
    };
}

fn stockQmvNaxBundle(comptime fmt: AffineFormat) qs.KernelBundle {
    @setEvalBranchQuota(100_000);
    return .{
        .fn_name_z = std.fmt.comptimePrint(
            "affine_qmv_nax_bfloat16_t_gs_{d}_b_{d}_hgs_0_wk_8_bn_32",
            .{ fmt.group_size, fmt.bits },
        ),
        .msl_source = qs.metal_units.get(.kg_gather_quantized_qmm_nax).source,
        .math_mode = .mlx_safe,
    };
}

fn stockQmmNaxStagedBundle(comptime fmt: AffineFormat) qs.KernelBundle {
    @setEvalBranchQuota(100_000);
    return .{
        .fn_name_z = std.fmt.comptimePrint(
            "affine_qmm_t_nax_bfloat16_t_gs_{d}_b_{d}_hgs_0_alN_1_batch_0_bm_64_bn_64_wm_4_wn_1",
            .{ fmt.group_size, fmt.bits },
        ),
        .msl_source = qs.metal_units.get(.kg_gather_quantized_qmm_nax).source,
        .math_mode = .mlx_safe,
    };
}

fn stockQmmNaxSplitKBundle(comptime fmt: AffineFormat) qs.KernelBundle {
    @setEvalBranchQuota(100_000);
    return .{
        .fn_name_z = std.fmt.comptimePrint(
            "affine_qmm_t_nax_splitk_bfloat16_t_gs_{d}_b_{d}_hgs_0_alN_1_batch_0_bm_64_bn_64_wm_4_wn_1",
            .{ fmt.group_size, fmt.bits },
        ),
        .msl_source = qs.metal_units.get(.kg_gather_quantized_qmm_nax).source,
        .math_mode = .mlx_safe,
    };
}

fn stockQmmNaxTgpBundle(comptime fmt: AffineFormat, comptime bm: u32, comptime aligned_n: u1) qs.KernelBundle {
    @setEvalBranchQuota(100_000);
    return .{
        .fn_name_z = std.fmt.comptimePrint(
            "affine_qmm_t_nax_bfloat16_t_gs_{d}_b_{d}_hgs_0_alN_{d}_batch_0_bm_{d}_bn_64_wm_2_wn_2",
            .{ fmt.group_size, fmt.bits, aligned_n, bm },
        ),
        .msl_source = qs.metal_units.get(.kg_gather_quantized_qmm_nax).source,
        .math_mode = .mlx_safe,
    };
}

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
    tgp_bm64: [2]?qs.KernelBundle, // index `aligned_n` (`N % 64 == 0`)
    tgp_bm32: [2]?qs.KernelBundle, // index `aligned_n` (`N % 64 == 0`)
    qmv_fast: [2]?qs.KernelBundle, // index `partial_rows` (`N % 8 != 0`)
    qmv_general: ?qs.KernelBundle,
    qmv_wide: [7]?qs.KernelBundle, // index v - 2 for v in 2..8
    qmv_nax: qs.KernelBundle,
};

fn makeFullFormatBundles(comptime fmt: AffineFormat) FormatBundleSet {
    return .{
        .staged = stockQmmNaxStagedBundle(fmt),
        .splitk = stockQmmNaxSplitKBundle(fmt),
        .splitk_stock = .{ stockQmmSplitKBundle(fmt, 0), stockQmmSplitKBundle(fmt, 1) },
        .tgp_bm64 = .{ stockQmmNaxTgpBundle(fmt, 64, 0), stockQmmNaxTgpBundle(fmt, 64, 1) },
        .tgp_bm32 = .{ stockQmmNaxTgpBundle(fmt, 32, 0), stockQmmNaxTgpBundle(fmt, 32, 1) },
        .qmv_fast = .{ stockQmvFastBundle(fmt, 0), stockQmvFastBundle(fmt, 1) },
        .qmv_general = stockQmvGeneralBundle(fmt),
        .qmv_wide = .{
            stockQmvWideBundle(fmt, 2),
            stockQmvWideBundle(fmt, 3),
            stockQmvWideBundle(fmt, 4),
            stockQmvWideBundle(fmt, 5),
            stockQmvWideBundle(fmt, 6),
            stockQmvWideBundle(fmt, 7),
            stockQmvWideBundle(fmt, 8),
        },
        .qmv_nax = stockQmvNaxBundle(fmt),
    };
}

const BUNDLES_Q8_G32 = makeFullFormatBundles(.{ .bits = 8, .group_size = 32 });
const BUNDLES_Q8_G64 = makeFullFormatBundles(.{ .bits = 8, .group_size = 64 });
const BUNDLES_Q8_G128 = makeFullFormatBundles(.{ .bits = 8, .group_size = 128 });
const BUNDLES_Q6_G32 = makeFullFormatBundles(.{ .bits = 6, .group_size = 32 });
const BUNDLES_Q6_G64 = makeFullFormatBundles(.{ .bits = 6, .group_size = 64 });
const BUNDLES_Q6_G128 = makeFullFormatBundles(.{ .bits = 6, .group_size = 128 });
const BUNDLES_Q4_G32 = makeFullFormatBundles(.{ .bits = 4, .group_size = 32 });
const BUNDLES_Q4_G64 = makeFullFormatBundles(.{ .bits = 4, .group_size = 64 });
const BUNDLES_Q4_G128 = makeFullFormatBundles(.{ .bits = 4, .group_size = 128 });

const ALL_FORMAT_BUNDLES = [_]*const FormatBundleSet{
    &BUNDLES_Q8_G32,
    &BUNDLES_Q8_G64,
    &BUNDLES_Q8_G128,
    &BUNDLES_Q6_G32,
    &BUNDLES_Q6_G64,
    &BUNDLES_Q6_G128,
    &BUNDLES_Q4_G32,
    &BUNDLES_Q4_G64,
    &BUNDLES_Q4_G128,
};

fn formatBundles(fmt: AffineFormat) Error!*const FormatBundleSet {
    if (!fmt.isSupportedParameter()) return error.UnsupportedFormat;
    if (fmt.bits == 8 and fmt.group_size == 32) return &BUNDLES_Q8_G32;
    if (fmt.bits == 8 and fmt.group_size == 64) return &BUNDLES_Q8_G64;
    if (fmt.bits == 8 and fmt.group_size == 128) return &BUNDLES_Q8_G128;
    if (fmt.bits == 6 and fmt.group_size == 32) return &BUNDLES_Q6_G32;
    if (fmt.bits == 6 and fmt.group_size == 64) return &BUNDLES_Q6_G64;
    if (fmt.bits == 6 and fmt.group_size == 128) return &BUNDLES_Q6_G128;
    if (fmt.bits == 4 and fmt.group_size == 32) return &BUNDLES_Q4_G32;
    if (fmt.bits == 4 and fmt.group_size == 64) return &BUNDLES_Q4_G64;
    if (fmt.bits == 4 and fmt.group_size == 128) return &BUNDLES_Q4_G128;
    return error.UnsupportedFormat;
}

fn formatBundleSlice(comptime bset: *const FormatBundleSet) [19]qs.KernelBundle {
    return .{
        bset.staged,
        bset.splitk.?,
        bset.splitk_stock[0].?,
        bset.splitk_stock[1].?,
        bset.tgp_bm64[0].?,
        bset.tgp_bm64[1].?,
        bset.tgp_bm32[0].?,
        bset.tgp_bm32[1].?,
        bset.qmv_fast[0].?,
        bset.qmv_fast[1].?,
        bset.qmv_general.?,
        bset.qmv_wide[0].?,
        bset.qmv_wide[1].?,
        bset.qmv_wide[2].?,
        bset.qmv_wide[3].?,
        bset.qmv_wide[4].?,
        bset.qmv_wide[5].?,
        bset.qmv_wide[6].?,
        bset.qmv_nax,
    };
}

fn countNtKernelNames(comptime names: []const [:0]const u8) usize {
    @setEvalBranchQuota(100_000);
    var n: usize = 0;
    for (names) |nm| {
        if (std.mem.indexOf(u8, nm, "_nt_") != null) n += 1;
    }
    return n;
}

const DQ_FUSED_NT_BUNDLES = blk: {
    @setEvalBranchQuota(500_000);
    const n_fused = countNtKernelNames(&qs.mlx_nax_gemm.FUSED_KERNEL_NAMES);
    const n_splitk = countNtKernelNames(&qs.mlx_nax_gemm.SPLITK_KERNEL_NAMES);
    var arr: [4 + n_fused + n_splitk + 1]qs.KernelBundle = undefined;
    var i: usize = 0;
    // Thin NT (sn1 for M < 2048, sn2 for M >= 2048, general & aligned_nk)
    for ([_][:0]const u8{
        "qs_mlx_gemm_thin_nax_nt_sn1_bf16",
        "qs_mlx_gemm_thin_nax_nt_sn1_ank_bf16",
        "qs_mlx_gemm_thin_nax_nt_sn2_bf16",
        "qs_mlx_gemm_thin_nax_nt_sn2_ank_bf16",
    }) |nm| {
        arr[i] = qs.mlx_nax_gemm.bundle(qs.mlx_nax_gemm.THIN_SOURCE, nm, .mlx, .native);
        i += 1;
    }
    // Fused NT (all tile configs x am/an)
    for (qs.mlx_nax_gemm.FUSED_KERNEL_NAMES) |nm| {
        if (std.mem.indexOf(u8, nm, "_nt_") != null) {
            arr[i] = qs.mlx_nax_gemm.bundle(qs.mlx_nax_gemm.FUSED_SOURCE, nm, .mlx, .native);
            i += 1;
        }
    }
    // Split-K NT (all tile configs x am/an) + split-K accum in mlx_nax_gemm's primary mode
    for (qs.mlx_nax_gemm.SPLITK_KERNEL_NAMES) |nm| {
        if (std.mem.indexOf(u8, nm, "_nt_") != null) {
            arr[i] = qs.mlx_nax_gemm.bundle(qs.mlx_nax_gemm.SPLITK_SOURCE, nm, .mlx, .native);
            i += 1;
        }
    }
    arr[i] = qs.mlx_nax_gemm.bundle(qs.mlx_nax_gemm.SPLITK_ACCUM_SOURCE, "qs_mlx_gemm_splitk_accum_bf16_f32", .mlx, .native);
    i += 1;
    std.debug.assert(i == arr.len);
    break :blk arr;
};

/// Complete AOT bundle list for build-time precompilation (`rt_jit == 0`).
pub fn allServedBundles() []const qs.KernelBundle {
    const S = struct {
        const list = blk: {
            @setEvalBranchQuota(1_000_000);
            const per_fmt = 19;
            const total = ALL_FORMAT_BUNDLES.len * per_fmt + 1 + DQ_FUSED_NT_BUNDLES.len;
            var arr: [total]qs.KernelBundle = undefined;
            var idx: usize = 0;
            for (ALL_FORMAT_BUNDLES) |bset| {
                const slice = formatBundleSlice(bset);
                @memcpy(arr[idx .. idx + per_fmt], &slice);
                idx += per_fmt;
            }
            arr[idx] = splitk_accum_bundle;
            idx += 1;
            @memcpy(arr[idx .. idx + DQ_FUSED_NT_BUNDLES.len], &DQ_FUSED_NT_BUNDLES);
            idx += DQ_FUSED_NT_BUNDLES.len;
            std.debug.assert(idx == total);
            break :blk arr;
        };
    };
    return &S.list;
}

// ── OpContract Declarations (fail-closed ticketed dispatch) ──

pub const MatmulArg = enum { x_in, w_q, w_scales, w_biases, y_out };
pub const SplitKAccumArg = enum { c_split, y_out };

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
        const names = blk: {
            @setEvalBranchQuota(1_000_000);
            const per_fmt = 19;
            var arr: [ALL_FORMAT_BUNDLES.len * per_fmt][:0]const u8 = undefined;
            var idx: usize = 0;
            for (ALL_FORMAT_BUNDLES) |bset| {
                const slice = formatBundleSlice(bset);
                for (slice) |b| {
                    arr[idx] = b.fn_name_z;
                    idx += 1;
                }
            }
            std.debug.assert(idx == arr.len);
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

pub const MATMUL_BF16_CONTRACT: op_contract.OpContract(MatmulArg, Route, void, void) = .{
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

pub const MATMUL_SPLITK_CONTRACT: op_contract.OpContract(MatmulArg, Route, void, void) = .{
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

pub const SPLITK_ACCUM_CONTRACT: op_contract.OpContract(SplitKAccumArg, Route, void, void) = .{
    .args = .init(.{
        .c_split = roArg(.float32),
        .y_out = woArg(.bfloat16),
    }),
    .kernels = .init(.{ .metal = &.{splitk_accum_bundle.fn_name_z} }),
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
        const pr: usize = @intFromBool((n % 8) != 0);
        const fast_bundle = bset.qmv_fast[pr] orelse return error.UnsupportedFormat;
        return .{
            .format = fmt,
            .kind = .qmv_fast,
            .m = m,
            .n = n,
            .k = k,
            .bundle = fast_bundle,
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

/// Minimum row count `M` from which `.qmm_dq_fused` takes over from stock `affine_qmm_t_*`.
/// Matches `mlx-serve` `prefillDqGemmRowFloor` (`prefill_dq_gemm.zig:39-46`) for wide prefill
/// (`M >= 2048` when `min(N, K) < 4096` or `K >= 3*N`, else `max(2048, min(N, K) * 9 / 10)` on
/// dual-die Ultra NAX), plus `M >= 64` for tiny-N (`N <= 4`) projections where stock falls back
/// to non-NAX `affine_qmm_t_splitk` (`split_k = 16..128` on `shared_expert_gate` and `hc_block_inject`).
pub fn dqFusedRowFloor(prof: DeviceProfile, n: u32, k: u32) u32 {
    if (n <= DQ_FUSED_TINY_N_MAX_N) return DQ_FUSED_TINY_N_MIN_M;
    const is_ultra = prof.supports_nax and prof.arch_size == 'd';
    const min_nk = @min(n, k);
    if (!is_ultra or min_nk < 4096 or @as(u64, k) >= 3 * @as(u64, n)) {
        return DQ_FUSED_MIN_M;
    }
    return @max(DQ_FUSED_MIN_M, @as(u32, @intCast((@as(u64, min_nk) * 9) / 10)));
}

pub const DqFusedScratchLayout = struct {
    w_bytes: usize,
    gemm_splitk_elems: usize,
    total_bytes: usize,
};

/// Exact transient scratch bytes required by `.qmm_dq_fused` for `(m, n, k)`:
/// `N * K * 2` bytes for dequantized BF16 weights (`16B` aligned), plus `split_k * M * N * 4`
/// bytes only when `qs.mlx_nax_gemm.selectKind(m, n, k, true) == .splitk` (e.g. `K >= 3 * max(M, N)`).
pub fn dqFusedScratchLayout(m: u32, n: u32, k: u32) Error!DqFusedScratchLayout {
    const w_elems = std.math.mul(usize, @as(usize, n), @as(usize, k)) catch return error.InvalidShape;
    const w_bytes = std.math.mul(usize, w_elems, 2) catch return error.InvalidShape;
    const gemm_splitk_elems = qs.mlx_nax_gemm.splitKScratchElemsFor(m, n, k, true);
    const gemm_splitk_bytes = std.math.mul(usize, gemm_splitk_elems, @sizeOf(f32)) catch return error.InvalidShape;
    const total_bytes = std.math.add(usize, w_bytes, gemm_splitk_bytes) catch return error.InvalidShape;
    return .{
        .w_bytes = w_bytes,
        .gemm_splitk_elems = gemm_splitk_elems,
        .total_bytes = total_bytes,
    };
}

/// Deterministic, fail-closed schedule planner matching Apple MLX 0.33.0's `chooseQmm`
/// for `bfloat16` transposed affine quantized matmul (`y[M, N] = x[M, K] @ dequant(W[N, K])^T`),
/// with generalized `.qmm_dq_fused` (`prefillDqGemm`) when `available_scratch_bytes` fits.
/// Passing `available_scratch_bytes = null` (or too small for `dqFusedScratchLayout`) falls back
/// cleanly to Apple MLX's stock `affine_qmm_t_*` route.
pub fn planAffineMatmul(
    prof: DeviceProfile,
    fmt: AffineFormat,
    m: u32,
    n: u32,
    k: u32,
    x_offset: usize,
    w_offset: usize,
    available_scratch_bytes: ?usize,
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
            .smem_bytes = 0,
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

    // 2b. Generalized `prefillDqGemm` (`.qmm_dq_fused`) across Q4/Q6/Q8 (`group_size in {32, 64, 128}`):
    // dequantize weights once via `MlxAffineDequantCore` into transient 16B-aligned BF16 scratch and
    // dispatch Apple MLX's dense BF16 NAX GEMM (`bf16GemmMlxNax`: `fused` 64x128x512 / 128x64x512,
    // `splitk`, or `thin`). Placed before stock `nax_splitk` so shapes like `hc_mix_down` `[256, 8192]`
    // at `M = 2048` and `in_proj_ab` `[64, 2048]` take `.qmm_dq_fused` when scratch fits; falls back
    // cleanly to stock `affine_qmm_t_*` whenever caller scratch is `null` or too small.
    if (available_scratch_bytes) |avail| {
        if (m >= dqFusedRowFloor(prof, n, k) and (w_offset % 16) == 0 and
            m <= std.math.maxInt(i32) and n <= std.math.maxInt(i32) and k <= std.math.maxInt(i32))
        {
            const layout = try dqFusedScratchLayout(m, n, k);
            const total_packs16_u64 = (@as(u64, n) * @as(u64, k)) / 16;
            const mn_u64 = @as(u64, m) * @as(u64, n);
            const splitk_ok = layout.gemm_splitk_elems == 0 or
                (layout.gemm_splitk_elems <= std.math.maxInt(i32) and mn_u64 <= std.math.maxInt(i32));
            if ((layout.w_bytes % 16) == 0 and
                layout.total_bytes <= @min(avail, DQ_FUSED_MAX_SCRATCH_BYTES) and
                total_packs16_u64 > 0 and total_packs16_u64 <= std.math.maxInt(u32) and
                splitk_ok)
            {
                const dq_bundle = try affine_dequant.bundleForFormat(fmt);
                return .{
                    .format = fmt,
                    .kind = .qmm_dq_fused,
                    .m = m,
                    .n = n,
                    .k = k,
                    .bundle = dq_bundle,
                    .grid = .{ ceilDiv(@intCast(total_packs16_u64), graphs.DEQUANT_TG_THREADS), 1, 1 },
                    .tg = .{ graphs.DEQUANT_TG_THREADS, 1, 1 },
                    .smem_bytes = 0,
                    .scratch_bytes = layout.total_bytes,
                    .dq_w_bytes = layout.w_bytes,
                    .gemm_splitk_elems = layout.gemm_splitk_elems,
                };
            }
        }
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
                    .smem_bytes = 0,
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
            .smem_bytes = 0,
            .scratch_bytes = 0,
        };
    }

    // 6. General TGP NAX (`N % 64 != 0` with one partition, or unaligned `x`).
    const aligned_n: usize = @intFromBool((n % 64) == 0);
    if (m <= 32) {
        const bm32_bundle = bset.tgp_bm32[aligned_n] orelse return error.UnsupportedFormat;
        return .{
            .format = fmt,
            .kind = .qmm_tgp_bm32,
            .m = m,
            .n = n,
            .k = k,
            .bundle = bm32_bundle,
            .grid = .{ ceilDiv(n, graphs.QMM_NAX_BN), ceilDiv(m, graphs.QMM_NAX_BM32), 1 },
            .tg = .{ 32, 2, 2 },
            .smem_bytes = 0,
            .scratch_bytes = 0,
        };
    }
    const bm64_bundle = bset.tgp_bm64[aligned_n] orelse return error.UnsupportedFormat;
    return .{
        .format = fmt,
        .kind = .qmm_tgp_bm64,
        .m = m,
        .n = n,
        .k = k,
        .bundle = bm64_bundle,
        .grid = .{ ceilDiv(n, graphs.QMM_NAX_BN), ceilDiv(m, graphs.QMM_NAX_BM), 1 },
        .tg = .{ 32, 2, 2 },
        .smem_bytes = 0,
        .scratch_bytes = 0,
    };
}

/// Name of the MLX 0.33.0 kernel (`quantized.metal`) that `plan` dispatches.
/// Tests compare it with names written out by hand from `quantized.cpp`.
pub fn stockKernelName(plan: AffineMatmulPlan, buf: []u8) [:0]const u8 {
    return std.fmt.bufPrintSentinel(buf, "{s}", .{plan.bundle.fn_name_z}, 0) catch unreachable;
}

/// Scratch bytes required by `encodeAffineMatmul` given an optional caller scratch budget
/// `available_scratch_bytes` (`null` disables optional `.qmm_dq_fused` and reports stock split-K bytes only).
pub fn scratchBytesNeeded(
    dev: *const qs.Device,
    fmt: AffineFormat,
    m: u32,
    n: u32,
    k: u32,
    x_offset: usize,
    w_offset: usize,
    available_scratch_bytes: ?usize,
) Error!usize {
    const plan = try planAffineMatmul(DeviceProfile.fromDevice(dev), fmt, m, n, k, x_offset, w_offset, available_scratch_bytes);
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
        if (plan.kind == .qmm_dq_fused) {
            if (sc.dtype != .float32 and sc.dtype != .bfloat16) return error.UnsupportedDtype;
            if ((sc.byteOffset() % 16) != 0) return error.UnalignedBuffer;
        } else {
            if (sc.dtype != .float32) return error.UnsupportedDtype;
            if ((sc.byteOffset() % 4) != 0) return error.UnalignedBuffer;
        }
        if (sc.nbytes() < plan.scratch_bytes) return error.InsufficientScratch;
        try checkNoAlias(sc, plan.scratch_bytes, &.{ x, w_q, w_scales, w_biases, y });
    }
}

fn getBlockDims2d(dim0: u32, dim1: u32, max_threads: u32) [3]u32 {
    var tx: u32 = 32;
    while (tx < dim0 and tx < max_threads and tx < 256) tx *= 2;
    if (tx > dim0) tx = dim0;
    if (tx == 0) tx = 1;
    var ty: u32 = max_threads / tx;
    if (ty > dim1) ty = dim1;
    if (ty == 0) ty = 1;
    return .{ tx, ty, 1 };
}

/// Sums the `split_k` f32 partials in partition order via MLX's vendored `qs_mlx_gemm_splitk_accum_bf16_f32`.
fn encodeSplitKAccum(enc: *qs.Encoder, plan: AffineMatmulPlan, apso: qs.Pipeline, sc: Tensor, y: Tensor) Error!void {
    enc.memoryBarrierBuffers();
    const acc_facts: op_contract.Facts(SplitKAccumArg) = .init(.{
        .c_split = sc.facts(),
        .y_out = y.facts(),
    });
    const va = try op_contract.validate(&SPLITK_ACCUM_CONTRACT, .metal, &acc_facts, {});
    const p_stride: i32 = std.math.cast(i32, @as(u64, plan.m) * plan.n) orelse return error.InvalidShape;
    const p_acc: StockSplitKAccumParams = .{
        .k_partitions = std.math.cast(i32, plan.split_k) orelse return error.InvalidShape,
        .partition_stride = p_stride,
        .ldd = std.math.cast(i32, plan.n) orelse return error.InvalidShape,
        .M = std.math.cast(i32, plan.m) orelse return error.InvalidShape,
    };
    try enc.bindPipeline(va.ticket(), apso);
    try enc.setTensorReadOnly(sc, 0);
    try enc.setTensor(y, 1);
    try enc.setValue(StockSplitKAccumParams, &p_acc, 2);
    const tg = getBlockDims2d(plan.n, plan.m, apso.max_tg_threads);
    try enc.launchThreads(va.ticket(), .{ plan.n, plan.m, 1 }, tg);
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

    const k_i: i32 = std.math.cast(i32, plan.k) orelse return error.InvalidShape;
    const n_i: i32 = std.math.cast(i32, plan.n) orelse return error.InvalidShape;
    const m_i: i32 = std.math.cast(i32, plan.m) orelse return error.InvalidShape;

    if (plan.split_k > 1) {
        const sc = scratch orelse return error.InsufficientScratch;
        const apso = accum_pso orelse return error.InvalidKernelId;
        try checkPso(apso, splitk_accum_bundle, 32);

        const facts: op_contract.Facts(MatmulArg) = .init(.{
            .x_in = x.facts(),
            .w_q = w_q.facts(),
            .w_scales = w_scales.facts(),
            .w_biases = w_biases.facts(),
            .y_out = sc.facts(),
        });
        const v = try op_contract.validate(&MATMUL_SPLITK_CONTRACT, .metal, &facts, {});
        const k_part: i32 = std.math.cast(i32, plan.k_partition_size) orelse return error.InvalidShape;
        const p_stride: i32 = std.math.cast(i32, @as(u64, plan.m) * plan.n) orelse return error.InvalidShape;
        try enc.bindPipeline(v.ticket(), pso);
        try enc.setTensorReadOnly(w_q, 0);
        try enc.setTensorReadOnly(w_scales, 1);
        try enc.setTensorReadOnly(w_biases, 2);
        try enc.setTensorReadOnly(x, 3);
        try enc.setTensor(sc, 4);
        try enc.setValue(i32, &k_i, 5);
        try enc.setValue(i32, &n_i, 6);
        try enc.setValue(i32, &m_i, 7);
        try enc.setValue(i32, &k_part, 8);
        try enc.setValue(i32, &p_stride, 9);
        try enc.launchThreadgroups(v.ticket(), plan.grid, plan.tg);

        try encodeSplitKAccum(enc, plan, apso, sc, y);
        return;
    }

    const facts: op_contract.Facts(MatmulArg) = .init(.{
        .x_in = x.facts(),
        .w_q = w_q.facts(),
        .w_scales = w_scales.facts(),
        .w_biases = w_biases.facts(),
        .y_out = y.facts(),
    });
    const v = try op_contract.validate(&MATMUL_BF16_CONTRACT, .metal, &facts, {});
    try enc.bindPipeline(v.ticket(), pso);
    try enc.setTensorReadOnly(w_q, 0);
    try enc.setTensorReadOnly(w_scales, 1);
    try enc.setTensorReadOnly(w_biases, 2);
    try enc.setTensorReadOnly(x, 3);
    try enc.setTensor(y, 4);
    try enc.setValue(i32, &k_i, 5);
    try enc.setValue(i32, &n_i, 6);
    if (plan.kind != .qmv_fast and plan.kind != .qmv_general) {
        try enc.setValue(i32, &m_i, 7);
    }
    try enc.launchThreadgroups(v.ticket(), plan.grid, plan.tg);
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
    const avail_dq_scratch: ?usize = blk: {
        const sc = scratch orelse break :blk null;
        if (sc.dtype != .float32 and sc.dtype != .bfloat16) break :blk null;
        if ((sc.byteOffset() % 16) != 0) break :blk null;
        checkNoAlias(sc, sc.nbytes(), &.{ x, w_q, w_scales, w_biases, y }) catch break :blk null;
        break :blk sc.nbytes();
    };
    const plan = try planAffineMatmul(
        DeviceProfile.fromDevice(dev),
        fmt,
        dims.m,
        dims.n,
        dims.k,
        x.byteOffset(),
        w_q.byteOffset(),
        avail_dq_scratch,
    );
    try validatePlanAndScratch(plan, x, w_q, w_scales, w_biases, y, scratch);
    const pso = try pipelines.getOrCompileBundle(dev.*, plan.bundle);
    if (plan.kind == .qmm_dq_fused) {
        const sc = scratch orelse return error.InsufficientScratch;
        var w_bf16 = try Tensor.initContiguous(
            sc.mtlBuf(),
            sc.byteOffset(),
            sc.hostPtr(),
            &.{ @intCast(plan.n), @intCast(plan.k) },
            .bfloat16,
        );
        w_bf16.owner = sc.owner;
        _ = try affine_dequant.encodeAffineDequantWithPso(enc, pso, plan.format, w_q, w_scales, w_biases, w_bf16);
        enc.memoryBarrierBuffers();
        const gemm_sc: ?Tensor = if (plan.gemm_splitk_elems > 0) blk: {
            const hp: ?[*]u8 = if (sc.hostPtr()) |p| p + plan.dq_w_bytes else null;
            var t = try Tensor.initContiguous(
                sc.mtlBuf(),
                sc.byteOffset() + plan.dq_w_bytes,
                hp,
                &.{@intCast(plan.gemm_splitk_elems)},
                .float32,
            );
            t.owner = sc.owner;
            break :blk t;
        } else null;
        try qs.mlx_nax_gemm.bf16GemmMlxNax(dev.*, pipelines, enc, x, w_bf16, y, gemm_sc, true, .mlx);
        return plan;
    }
    const accum_pso: ?qs.Pipeline = if (plan.accum_bundle) |ab| try pipelines.getOrCompileBundle(dev.*, ab) else null;
    try dispatchPlanWithPso(enc, plan, pso, accum_pso, x, w_q, w_scales, w_biases, y, scratch);
    return plan;
}

/// Encode with caller-supplied pipelines (for fresh-pipeline A/B/B/A retries).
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
    if (plan.kind == .qmm_dq_fused) return error.UnsupportedFormat;
    const dims = try validateOperands(plan.format, x, w_q, w_scales, w_biases, y);
    if (dims.m != plan.m or dims.n != plan.n or dims.k != plan.k) return error.InvalidShape;
    try validatePlanAndScratch(plan, x, w_q, w_scales, w_biases, y, scratch);
    try dispatchPlanWithPso(enc, plan, pso, accum_pso, x, w_q, w_scales, w_biases, y, scratch);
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
    const p1 = try planAffineMatmul(m5_ultra, q8_g64, 1, 4096, 2048, 0, 0, null);
    try std.testing.expectEqual(ScheduleKind.qmv_fast, p1.kind);
    try std.testing.expectEqual(@as(usize, 0), p1.scratch_bytes);

    // M = 1 general QMV (K=192 not divisible by 256)
    const p1g = try planAffineMatmul(m5_ultra, q8_g64, 1, 4096, 192, 0, 0, null);
    try std.testing.expectEqual(ScheduleKind.qmv_general, p1g.kind);

    // M = 2..5 Q8-G64 -> qmv_wide (weights unpacked once)
    const p4 = try planAffineMatmul(m5_ultra, q8_g64, 4, 4096, 2048, 0, 0, null);
    try std.testing.expectEqual(ScheduleKind.qmv_wide, p4.kind);
    try std.testing.expectEqual(@as(u32, 4), p4.vecs_per_tg);

    // M = 6..16 Q8-G64 (N>=512, K>=1024, aligned) -> qmv_nax
    const p8 = try planAffineMatmul(m5_ultra, q8_g64, 8, 4096, 2048, 0, 0, null);
    try std.testing.expectEqual(ScheduleKind.qmv_nax, p8.kind);
    try std.testing.expectEqual(@as(u32, 0), p8.smem_bytes);

    // M = 8 Q8-G128 (512x2048) -> qmv_nax; (2048x512, K<1024): M=7 -> qmv_wide v7, M=8 (mid_rows, M*N>=16384) -> qmm_splitk
    const p8_g128_a = try planAffineMatmul(m5_ultra, q8_g128, 8, 512, 2048, 0, 0, null);
    try std.testing.expectEqual(ScheduleKind.qmv_nax, p8_g128_a.kind);
    const p7_g128_b = try planAffineMatmul(m5_ultra, q8_g128, 7, 2048, 512, 0, 0, null);
    try std.testing.expectEqual(ScheduleKind.qmv_wide, p7_g128_b.kind);
    try std.testing.expectEqual(@as(u32, 7), p7_g128_b.vecs_per_tg);
    const p8_g128_b = try planAffineMatmul(m5_ultra, q8_g128, 8, 2048, 512, 0, 0, null);
    try std.testing.expectEqual(ScheduleKind.qmm_splitk, p8_g128_b.kind);

    // Q6-G64 lm_head (N=248320, K=2048): M=1 -> qmv_fast, M=2..5 -> qmv_wide, M=6..8 -> qmv_nax
    const lm1 = try planAffineMatmul(m5_ultra, q6_g64, 1, 248320, 2048, 0, 0, null);
    try std.testing.expectEqual(ScheduleKind.qmv_fast, lm1.kind);
    const lm4 = try planAffineMatmul(m5_ultra, q6_g64, 4, 248320, 2048, 0, 0, null);
    try std.testing.expectEqual(ScheduleKind.qmv_wide, lm4.kind);
    const lm8 = try planAffineMatmul(m5_ultra, q6_g64, 8, 248320, 2048, 0, 0, null);
    try std.testing.expectEqual(ScheduleKind.qmv_nax, lm8.kind);

    // Prefill NAX split-K (M=64, N=512, K=2048 -> tiles=8, split_k=4)
    const p_sk = try planAffineMatmul(m5_ultra, q8_g64, 64, 512, 2048, 0, 0, null);
    try std.testing.expectEqual(ScheduleKind.qmm_splitk, p_sk.kind);
    try std.testing.expect(p_sk.split_k > 1);
    try std.testing.expectEqual(@as(usize, p_sk.split_k) * 64 * 512 * 4, p_sk.scratch_bytes);

    // Prefill NAX staged (M=512, N=4096, K=2048 -> tiles=512 > 128, split_k=1)
    const p_st = try planAffineMatmul(m5_ultra, q8_g64, 512, 4096, 2048, 0, 0, null);
    try std.testing.expectEqual(ScheduleKind.qmm_staged, p_st.kind);
    try std.testing.expectEqual(@as(usize, 0), p_st.scratch_bytes);

    // Prefill unaligned N (oQ4e N=1, 4, 32): stock's non-NAX split-K, then the TGP kernel once one partition is left
    const p_n32 = try planAffineMatmul(m5_ultra, q8_g64, 512, 32, 2048, 0, 0, null);
    try std.testing.expectEqual(ScheduleKind.qmm_splitk_stock, p_n32.kind);
    try std.testing.expectEqual(@as(u32, 32), p_n32.split_k);
    try std.testing.expectEqual(@as(usize, 32) * 512 * 32 * 4, p_n32.scratch_bytes);
    const p_n4 = try planAffineMatmul(m5_ultra, q8_g64, 16, 4, 8192, 0, 0, null);
    try std.testing.expectEqual(ScheduleKind.qmm_splitk_stock, p_n4.kind);
    try std.testing.expectEqual(@as(u32, 128), p_n4.split_k);
    const p_n1 = try planAffineMatmul(m5_ultra, q8_g64, 16, 1, 2048, 0, 0, null);
    try std.testing.expectEqual(ScheduleKind.qmv_wide, p_n1.kind);
    const p_tgp64 = try planAffineMatmul(m5_ultra, q8_g64, 65, 16416, 2048, 0, 0, null);
    try std.testing.expectEqual(ScheduleKind.qmm_tgp_bm64, p_tgp64.kind);
    const p_tgp32 = try planAffineMatmul(m5_ultra, q8_g64, 24, 16416, 2048, 0, 0, null);
    try std.testing.expectEqual(ScheduleKind.qmm_tgp_bm32, p_tgp32.kind);

    // Q4-G32 proof routes (M=4 -> qmv_nax since bits==4 min_rows=4; M=512 -> qmm_staged)
    const p_q4_4 = try planAffineMatmul(m5_ultra, q4_g32, 4, 512, 2048, 0, 0, null);
    try std.testing.expectEqual(ScheduleKind.qmv_nax, p_q4_4.kind);
    const p_q4_512 = try planAffineMatmul(m5_ultra, q4_g32, 512, 4096, 2048, 0, 0, null);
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
            const plan = try planAffineMatmul(prof, row.fmt, row.m, row.n, row.k, 0, 0, null);
            var buf: [160]u8 = undefined;
            const got = stockKernelName(plan, &buf);
            if (!std.mem.eql(u8, got, row.stock) or !std.mem.eql(u8, plan.bundle.fn_name_z, row.stock)) {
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
    try std.testing.expectError(error.UnsupportedFormat, planAffineMatmul(m5_ultra, .{ .bits = 3, .group_size = 64 }, 1, 256, 256, 0, 0, null));
    try std.testing.expectError(error.UnsupportedFormat, planAffineMatmul(m5_ultra, .{ .bits = 8, .group_size = 16 }, 1, 256, 256, 0, 0, null));
    try std.testing.expectError(error.UnsupportedFormat, planAffineMatmul(.{ .supports_nax = false }, q8_g64, 1, 256, 256, 0, 0, null));

    // Invalid shapes (M=0, K not divisible by group_size)
    try std.testing.expectError(error.InvalidShape, planAffineMatmul(m5_ultra, q8_g64, 0, 256, 256, 0, 0, null));
    try std.testing.expectError(error.InvalidShape, planAffineMatmul(m5_ultra, q8_g64, 1, 256, 96, 0, 0, null));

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
    const sk_plan = try planAffineMatmul(m5_ultra, q8_g64, 64, 512, 2048, 0, 0, null);
    try std.testing.expectEqual(ScheduleKind.qmm_splitk, sk_plan.kind);
    try std.testing.expectError(error.InsufficientScratch, validatePlanAndScratch(sk_plan, x, w_q, w_s, w_b, y, null));
    const tiny_sc = dummyTensor2d(6, 0, 1, 32, .float32);
    try std.testing.expectError(error.InsufficientScratch, validatePlanAndScratch(sk_plan, x, w_q, w_s, w_b, y, tiny_sc));
}

test "host: affine_matmul qmm_dq_fused generalizes prefillDqGemm (Q8/Q6/Q4 + N<=4) and falls back cleanly" {
    const m5_ultra: DeviceProfile = .{ .supports_nax = true, .arch_gen = 17, .arch_size = 'd', .gpu_cores = 80 };
    const m5_max: DeviceProfile = .{ .supports_nax = true, .arch_gen = 17, .arch_size = 's', .gpu_cores = 40 };
    const q8_g64: AffineFormat = .{ .bits = 8, .group_size = 64 };
    const q8_g128: AffineFormat = .{ .bits = 8, .group_size = 128 };
    const q6_g64: AffineFormat = .{ .bits = 6, .group_size = 64 };
    const q4_g64: AffineFormat = .{ .bits = 4, .group_size = 64 };
    const q4_g32: AffineFormat = .{ .bits = 4, .group_size = 32 };

    const BIG_SCRATCH: usize = 64 * 1024 * 1024; // 64 MiB
    const TRUNK_32M: usize = 32 * 1024 * 1024; // current qwen4 TRUNK_SPLITK_FLOATS = 8M f32

    // 1. Row floor matches mlx-serve prefillDqGemmRowFloor + N <= 4 -> 64
    try std.testing.expectEqual(@as(u32, 64), dqFusedRowFloor(m5_ultra, 1, 2048));
    try std.testing.expectEqual(@as(u32, 64), dqFusedRowFloor(m5_ultra, 4, 8192));
    try std.testing.expectEqual(@as(u32, 2048), dqFusedRowFloor(m5_ultra, 32, 2048));
    try std.testing.expectEqual(@as(u32, 2048), dqFusedRowFloor(m5_ultra, 12288, 2048));
    try std.testing.expectEqual(@as(u32, 2048), dqFusedRowFloor(m5_ultra, 256, 8192));
    try std.testing.expectEqual(@as(u32, 2048), dqFusedRowFloor(m5_ultra, 5120, 17408)); // K >= 3N -> base 2048
    try std.testing.expectEqual(@as(u32, 4608), dqFusedRowFloor(m5_ultra, 17408, 5120)); // Ultra min(N,K)>=4096 -> 0.9*5120
    try std.testing.expectEqual(@as(u32, 2048), dqFusedRowFloor(m5_max, 17408, 5120)); // non-Ultra -> base 2048

    // 2. Qwen4 oQ4e key shapes engage .qmm_dq_fused when scratch fits and fall back cleanly when null/too small
    //    (a) in_proj_qkvz: M=16384, K=2048, N=12288 -> 48 MiB BF16 weight
    const qkvz_ok = try planAffineMatmul(m5_ultra, q8_g64, 16384, 12288, 2048, 0, 0, 48 * 1024 * 1024);
    try std.testing.expectEqual(ScheduleKind.qmm_dq_fused, qkvz_ok.kind);
    try std.testing.expectEqual(@as(usize, 48 * 1024 * 1024), qkvz_ok.dq_w_bytes);
    try std.testing.expectEqual(@as(usize, 0), qkvz_ok.gemm_splitk_elems);
    try std.testing.expectEqual(@as(usize, 48 * 1024 * 1024), qkvz_ok.scratch_bytes);
    //        32 MiB (too small) and null -> clean fallback to qmm_staged
    try std.testing.expectEqual(ScheduleKind.qmm_staged, (try planAffineMatmul(m5_ultra, q8_g64, 16384, 12288, 2048, 0, 0, TRUNK_32M)).kind);
    try std.testing.expectEqual(ScheduleKind.qmm_staged, (try planAffineMatmul(m5_ultra, q8_g64, 16384, 12288, 2048, 0, 0, null)).kind);

    //    (b) hc_mix_down: M=16384, K=8192, N=256 -> 4 MiB BF16 weight (fused BF16 GEMM, 0 splitk)
    const hcd_16k = try planAffineMatmul(m5_ultra, q8_g64, 16384, 256, 8192, 0, 0, TRUNK_32M);
    try std.testing.expectEqual(ScheduleKind.qmm_dq_fused, hcd_16k.kind);
    try std.testing.expectEqual(@as(usize, 4 * 1024 * 1024), hcd_16k.dq_w_bytes);
    try std.testing.expectEqual(@as(usize, 0), hcd_16k.gemm_splitk_elems);
    try std.testing.expectEqual(@as(usize, 4 * 1024 * 1024), hcd_16k.scratch_bytes);
    try std.testing.expectEqual(ScheduleKind.qmm_staged, (try planAffineMatmul(m5_ultra, q8_g64, 16384, 256, 8192, 0, 0, 4 * 1024 * 1024 - 1)).kind);
    try std.testing.expectEqual(ScheduleKind.qmm_staged, (try planAffineMatmul(m5_ultra, q8_g64, 16384, 256, 8192, 0, 0, null)).kind);

    //        hc_mix_down at M=2048: K=8192 >= 3*max(2048,256) -> bf16GemmMlxNax runs .splitk (4 MiB W + 8 MiB splitk = 12 MiB)
    const hcd_2k = try planAffineMatmul(m5_ultra, q8_g64, 2048, 256, 8192, 0, 0, TRUNK_32M);
    try std.testing.expectEqual(ScheduleKind.qmm_dq_fused, hcd_2k.kind);
    try std.testing.expectEqual(@as(usize, 4 * 1024 * 1024), hcd_2k.dq_w_bytes);
    try std.testing.expectEqual(@as(usize, 4 * 2048 * 256), hcd_2k.gemm_splitk_elems);
    try std.testing.expectEqual(@as(usize, 12 * 1024 * 1024), hcd_2k.scratch_bytes);
    //        8 MiB scratch (too small for 12 MiB) -> falls back to stock qmm_splitk
    try std.testing.expectEqual(ScheduleKind.qmm_splitk, (try planAffineMatmul(m5_ultra, q8_g64, 2048, 256, 8192, 0, 0, 8 * 1024 * 1024)).kind);

    //    (c) shared_expert_gate: M=1024, K=2048, N=1 -> 4 KiB BF16 weight (kills non-NAX split_k=16!)
    const seg_1k = try planAffineMatmul(m5_ultra, q8_g64, 1024, 1, 2048, 0, 0, TRUNK_32M);
    try std.testing.expectEqual(ScheduleKind.qmm_dq_fused, seg_1k.kind);
    try std.testing.expectEqual(@as(usize, 4096), seg_1k.scratch_bytes);
    //        Verify stock fallback at M=1024 was indeed non-NAX split_k=16
    const seg_1k_stock = try planAffineMatmul(m5_ultra, q8_g64, 1024, 1, 2048, 0, 0, null);
    try std.testing.expectEqual(ScheduleKind.qmm_splitk_stock, seg_1k_stock.kind);
    try std.testing.expectEqual(@as(u32, 16), seg_1k_stock.split_k);
    //        Boundary: M=63 stays stock, M=64 switches to .qmm_dq_fused
    try std.testing.expectEqual(ScheduleKind.qmm_splitk_stock, (try planAffineMatmul(m5_ultra, q8_g64, 63, 1, 2048, 0, 0, TRUNK_32M)).kind);
    try std.testing.expectEqual(ScheduleKind.qmm_dq_fused, (try planAffineMatmul(m5_ultra, q8_g64, 64, 1, 2048, 0, 0, TRUNK_32M)).kind);
    try std.testing.expectEqual(ScheduleKind.qmm_splitk_stock, (try planAffineMatmul(m5_ultra, q8_g64, 64, 1, 2048, 0, 0, 2048)).kind);

    //    (d) hc_block_inject: N=4, K=8192 -> M=63 stock, M=64..16384 .qmm_dq_fused (64 KiB)
    try std.testing.expectEqual(ScheduleKind.qmm_splitk_stock, (try planAffineMatmul(m5_ultra, q8_g64, 63, 4, 8192, 0, 0, TRUNK_32M)).kind);
    const hbi_64 = try planAffineMatmul(m5_ultra, q8_g64, 64, 4, 8192, 0, 0, TRUNK_32M);
    try std.testing.expectEqual(ScheduleKind.qmm_dq_fused, hbi_64.kind);
    try std.testing.expectEqual(@as(usize, 65536), hbi_64.scratch_bytes);

    //    (e) in_proj_a_b (N=32) and wide Q8/Q6/Q4 linears: M=2047 stays stock, M=2048 switches to .qmm_dq_fused
    for ([_]AffineFormat{ q8_g64, q8_g128, q6_g64, q4_g64, q4_g32 }) |fmt| {
        try std.testing.expect((try planAffineMatmul(m5_ultra, fmt, 2047, 4096, 2048, 0, 0, BIG_SCRATCH)).kind != .qmm_dq_fused);
        const p2k = try planAffineMatmul(m5_ultra, fmt, 2048, 4096, 2048, 0, 0, BIG_SCRATCH);
        try std.testing.expectEqual(ScheduleKind.qmm_dq_fused, p2k.kind);
        try std.testing.expectEqual(@as(usize, 16 * 1024 * 1024), p2k.scratch_bytes);
    }

    //    (f) Unaligned w_offset (not 16B aligned) and oversized lm_head stay on stock
    try std.testing.expect((try planAffineMatmul(m5_ultra, q8_g64, 4096, 32, 2048, 0, 4, BIG_SCRATCH)).kind != .qmm_dq_fused);
    try std.testing.expectEqual(ScheduleKind.qmm_staged, (try planAffineMatmul(m5_ultra, q6_g64, 2048, 248320, 2048, 0, 0, BIG_SCRATCH)).kind);

    // 3. Scratch validation for qmm_dq_fused: accepts f32 or bf16 16B-aligned, refuses null/small/unaligned/wrong-dtype/alias
    const dq_plan = try planAffineMatmul(m5_ultra, q8_g64, 4096, 32, 2048, 0, 0, BIG_SCRATCH);
    const x = dummyTensor2d(1, 0, 4096, 2048, .bfloat16);
    const w_q = dummyTensor2d(2, 0, 32, 512, .uint32);
    const w_s = dummyTensor2d(3, 0, 32, 32, .bfloat16);
    const w_b = dummyTensor2d(4, 0, 32, 32, .bfloat16);
    const y = dummyTensor2d(5, 0, 4096, 32, .bfloat16);
    const sc_f32 = dummyTensor2d(6, 0, 1, 32 * 1024, .float32); // 128 KiB f32 (like qwen4 affine_splitk_scratch)
    const sc_bf16 = dummyTensor2d(7, 0, 32, 2048, .bfloat16); // 128 KiB bf16
    try validatePlanAndScratch(dq_plan, x, w_q, w_s, w_b, y, sc_f32);
    try validatePlanAndScratch(dq_plan, x, w_q, w_s, w_b, y, sc_bf16);
    try std.testing.expectError(error.InsufficientScratch, validatePlanAndScratch(dq_plan, x, w_q, w_s, w_b, y, null));
    try std.testing.expectError(error.InsufficientScratch, validatePlanAndScratch(dq_plan, x, w_q, w_s, w_b, y, dummyTensor2d(6, 0, 1, 1024, .float32)));
    try std.testing.expectError(error.UnalignedBuffer, validatePlanAndScratch(dq_plan, x, w_q, w_s, w_b, y, dummyTensor2d(6, 8, 1, 32 * 1024, .float32)));
    try std.testing.expectError(error.UnsupportedDtype, validatePlanAndScratch(dq_plan, x, w_q, w_s, w_b, y, dummyTensor2d(6, 0, 1, 128 * 1024, .int8)));
    try std.testing.expectError(error.AliasedOutput, validatePlanAndScratch(dq_plan, x, w_q, w_s, w_b, y, dummyTensor2d(5, 0, 1, 32 * 1024, .float32)));
}
