// SPDX-License-Identifier: Apache-2.0
//! Fail-closed Quicksilver Metal 4.0 OpContract dispatchers for Q2-G64 LM-Head + HINT8 Top-32 Rerank (`groups/nax_int8/`).
//!
//! Mirrors every host refusal in `src/w8a8/hint8_decode.zig`:
//!   - `hint8_to_q2_g64` (`L750`): `K % 256 == 0, K >= 256, N >= 1`
//!   - `q2_g64_nax_smallm_lse{0,1}_f16` (`L116`, `L126`, `L291`, `L292`): `M in 1..8` (`lse1`) or `M in 1..12` (`lse0`), `K % 256 == 0, BN=64, NUM_TGS=ceil(VOCAB/64)`
//!   - `q2_g64_gemv_top32_bm1_lse{0,1}_f16` (`L173`, `L177`, `L260`, `L261`, ...): `M == 1, K in 256..2048, K % 256 == 0, BN=128, NUM_TGS=ceil(VOCAB/128)`
//!   - `q2_top32_rerank_blk_{lse,nolse_k16}_f16` (`L115`, `L124`, `L153`, `L155`): `M >= 1, K % 256 == 0, TOPK in 1..32 (lse), vocab <= n_tot`

const std = @import("std");
const qs = @import("quicksilver");
const fusion = @import("quickgroup_fusion");
const gen = @import("turbonax_fusion_generated");
const graphs = @import("graphs.zig");
const hint_fmt = @import("hint4l_moe_hybrid.zig");
pub const HintPromptFormat = hint_fmt.HintPromptFormat;

const op_contract = qs.op_contract;
const Tensor = qs.Tensor;

pub const Route = enum { metal };

pub const Error = error{
    UnsupportedDtype,
    InvalidShape,
    BufferTooSmall,
    UnalignedBuffer,
    AliasedOutput,
    InvalidKernelId,
    UnsupportedSimdWidth,
    ThreadgroupTooLarge,
} || op_contract.Error || qs.Error;

pub const hint8_to_q2_bundle: qs.KernelBundle = .{
    .fn_name_z = gen.nax_int8_hint8_to_q2_g64_metal_fn,
    .msl_source = gen.nax_int8_hint8_to_q2_g64_metal_msl,
    .math_mode = gen.nax_int8_hint8_to_q2_g64_metal_math_mode,
};
pub const q2_nax_smallm_lse0_bundle: qs.KernelBundle = .{
    .fn_name_z = gen.nax_int8_q2_g64_nax_smallm_lse0_f16_metal_fn,
    .msl_source = gen.nax_int8_q2_g64_nax_smallm_lse0_f16_metal_msl,
    .math_mode = gen.nax_int8_q2_g64_nax_smallm_lse0_f16_metal_math_mode,
};
pub const q2_nax_smallm_lse1_bundle: qs.KernelBundle = .{
    .fn_name_z = gen.nax_int8_q2_g64_nax_smallm_lse1_f16_metal_fn,
    .msl_source = gen.nax_int8_q2_g64_nax_smallm_lse1_f16_metal_msl,
    .math_mode = gen.nax_int8_q2_g64_nax_smallm_lse1_f16_metal_math_mode,
};
pub const q2_wide_nax_lse0_bundle = makeGenBundle("nax_int8_q2_g64_wide_nax_lse0_f16");
pub const q2_wide_nax_lse1_bundle = makeGenBundle("nax_int8_q2_g64_wide_nax_lse1_f16");
pub const q2_wide_nax_m128_bn64_lse0_bundle = makeGenBundle("nax_int8_q2_g64_wide_nax_m128_bn64_lse0_f16");
pub const q2_wide_nax_m128_bn64_lse1_bundle = makeGenBundle("nax_int8_q2_g64_wide_nax_m128_bn64_lse1_f16");
pub const q2_gemv_bm1_lse0_bundle: qs.KernelBundle = .{
    .fn_name_z = gen.nax_int8_q2_g64_gemv_top32_bm1_lse0_f16_metal_fn,
    .msl_source = gen.nax_int8_q2_g64_gemv_top32_bm1_lse0_f16_metal_msl,
    .math_mode = gen.nax_int8_q2_g64_gemv_top32_bm1_lse0_f16_metal_math_mode,
};
pub const q2_gemv_bm1_lse1_bundle: qs.KernelBundle = .{
    .fn_name_z = gen.nax_int8_q2_g64_gemv_top32_bm1_lse1_f16_metal_fn,
    .msl_source = gen.nax_int8_q2_g64_gemv_top32_bm1_lse1_f16_metal_msl,
    .math_mode = gen.nax_int8_q2_g64_gemv_top32_bm1_lse1_f16_metal_math_mode,
};
pub const q2_rerank_blk_lse_bundle: qs.KernelBundle = .{
    .fn_name_z = gen.nax_int8_q2_top32_rerank_blk_lse_f16_metal_fn,
    .msl_source = gen.nax_int8_q2_top32_rerank_blk_lse_f16_metal_msl,
    .math_mode = gen.nax_int8_q2_top32_rerank_blk_lse_f16_metal_math_mode,
};
pub const q2_rerank_blk_nolse_k16_bundle: qs.KernelBundle = .{
    .fn_name_z = gen.nax_int8_q2_top32_rerank_blk_nolse_k16_f16_metal_fn,
    .msl_source = gen.nax_int8_q2_top32_rerank_blk_nolse_k16_f16_metal_msl,
    .math_mode = gen.nax_int8_q2_top32_rerank_blk_nolse_k16_f16_metal_math_mode,
};
pub const q2_rerank_blk_lse_bf16_bundle: qs.KernelBundle = .{
    .fn_name_z = gen.nax_int8_q2_top32_rerank_blk_lse_bf16_metal_fn,
    .msl_source = gen.nax_int8_q2_top32_rerank_blk_lse_bf16_metal_msl,
    .math_mode = gen.nax_int8_q2_top32_rerank_blk_lse_bf16_metal_math_mode,
};
pub const q2_rerank_blk_nolse_k16_bf16_bundle: qs.KernelBundle = .{
    .fn_name_z = gen.nax_int8_q2_top32_rerank_blk_nolse_k16_bf16_metal_fn,
    .msl_source = gen.nax_int8_q2_top32_rerank_blk_nolse_k16_bf16_metal_msl,
    .math_mode = gen.nax_int8_q2_top32_rerank_blk_nolse_k16_bf16_metal_math_mode,
};

fn makeGenBundle(comptime rid: []const u8) qs.KernelBundle {
    return .{
        .fn_name_z = @field(gen, rid ++ "_metal_fn"),
        .msl_source = @field(gen, rid ++ "_metal_msl"),
        .math_mode = @field(gen, rid ++ "_metal_math_mode"),
    };
}

pub const hint4v2_to_q2_bundle = makeGenBundle("nax_int8_hint4v2_to_q2_g64");
pub const hint5v2_to_q2_bundle = makeGenBundle("nax_int8_hint5v2_to_q2_g64");
pub const hint6v2_to_q2_bundle = makeGenBundle("nax_int8_hint6v2_to_q2_g64");

pub const q2_rerank_blk_hint4v2_lse_f16_bundle = makeGenBundle("nax_int8_q2_top32_rerank_blk_hint4v2_lse_f16");
pub const q2_rerank_blk_hint4v2_nolse_k16_f16_bundle = makeGenBundle("nax_int8_q2_top32_rerank_blk_hint4v2_nolse_k16_f16");
pub const q2_rerank_blk_hint4v2_lse_bf16_bundle = makeGenBundle("nax_int8_q2_top32_rerank_blk_hint4v2_lse_bf16");
pub const q2_rerank_blk_hint4v2_nolse_k16_bf16_bundle = makeGenBundle("nax_int8_q2_top32_rerank_blk_hint4v2_nolse_k16_bf16");

pub const q2_rerank_blk_hint5v2_lse_f16_bundle = makeGenBundle("nax_int8_q2_top32_rerank_blk_hint5v2_lse_f16");
pub const q2_rerank_blk_hint5v2_nolse_k16_f16_bundle = makeGenBundle("nax_int8_q2_top32_rerank_blk_hint5v2_nolse_k16_f16");
pub const q2_rerank_blk_hint5v2_lse_bf16_bundle = makeGenBundle("nax_int8_q2_top32_rerank_blk_hint5v2_lse_bf16");
pub const q2_rerank_blk_hint5v2_nolse_k16_bf16_bundle = makeGenBundle("nax_int8_q2_top32_rerank_blk_hint5v2_nolse_k16_bf16");

pub const q2_rerank_blk_hint6v2_lse_f16_bundle = makeGenBundle("nax_int8_q2_top32_rerank_blk_hint6v2_lse_f16");
pub const q2_rerank_blk_hint6v2_nolse_k16_f16_bundle = makeGenBundle("nax_int8_q2_top32_rerank_blk_hint6v2_nolse_k16_f16");
pub const q2_rerank_blk_hint6v2_lse_bf16_bundle = makeGenBundle("nax_int8_q2_top32_rerank_blk_hint6v2_lse_bf16");
pub const q2_rerank_blk_hint6v2_nolse_k16_bf16_bundle = makeGenBundle("nax_int8_q2_top32_rerank_blk_hint6v2_nolse_k16_bf16");

pub fn hintV2ToQ2BundleFor(fmt: HintPromptFormat) Error!qs.KernelBundle {
    try hint_fmt.requireServedTrunkDecodeFormat(fmt);
    return switch (fmt) {
        .hint4v2_s16d16 => hint4v2_to_q2_bundle,
        .hint5v2_s16d16 => hint5v2_to_q2_bundle,
        .hint6v2_s16d16 => hint6v2_to_q2_bundle,
        .hint4l, .hint3v2_s16d16, .hint2v2_g8m5 => error.InvalidDType,
    };
}

pub fn q2RerankBlkHintV2BundleFor(fmt: HintPromptFormat, need_lse: bool, x_dtype: qs.DType) Error!qs.KernelBundle {
    try hint_fmt.requireServedTrunkDecodeFormat(fmt);
    return switch (fmt) {
        .hint4v2_s16d16 => switch (x_dtype) {
            .float16 => if (need_lse) q2_rerank_blk_hint4v2_lse_f16_bundle else q2_rerank_blk_hint4v2_nolse_k16_f16_bundle,
            .bfloat16 => if (need_lse) q2_rerank_blk_hint4v2_lse_bf16_bundle else q2_rerank_blk_hint4v2_nolse_k16_bf16_bundle,
            else => error.UnsupportedDtype,
        },
        .hint5v2_s16d16 => switch (x_dtype) {
            .float16 => if (need_lse) q2_rerank_blk_hint5v2_lse_f16_bundle else q2_rerank_blk_hint5v2_nolse_k16_f16_bundle,
            .bfloat16 => if (need_lse) q2_rerank_blk_hint5v2_lse_bf16_bundle else q2_rerank_blk_hint5v2_nolse_k16_bf16_bundle,
            else => error.UnsupportedDtype,
        },
        .hint6v2_s16d16 => switch (x_dtype) {
            .float16 => if (need_lse) q2_rerank_blk_hint6v2_lse_f16_bundle else q2_rerank_blk_hint6v2_nolse_k16_f16_bundle,
            .bfloat16 => if (need_lse) q2_rerank_blk_hint6v2_lse_bf16_bundle else q2_rerank_blk_hint6v2_nolse_k16_bf16_bundle,
            else => error.UnsupportedDtype,
        },
        .hint4l, .hint3v2_s16d16, .hint2v2_g8m5 => error.InvalidDType,
    };
}

/// All 15 served 2D trunk HINT4v2/5v2/6v2 Q2 LM-head bundles (3 quantizers + 12 Pass-2 reranks).
pub fn allServedHintV2Q2Bundles() []const qs.KernelBundle {
    const list = [_]qs.KernelBundle{
        hint4v2_to_q2_bundle,
        hint5v2_to_q2_bundle,
        hint6v2_to_q2_bundle,
        q2_rerank_blk_hint4v2_lse_f16_bundle,
        q2_rerank_blk_hint4v2_nolse_k16_f16_bundle,
        q2_rerank_blk_hint4v2_lse_bf16_bundle,
        q2_rerank_blk_hint4v2_nolse_k16_bf16_bundle,
        q2_rerank_blk_hint5v2_lse_f16_bundle,
        q2_rerank_blk_hint5v2_nolse_k16_f16_bundle,
        q2_rerank_blk_hint5v2_lse_bf16_bundle,
        q2_rerank_blk_hint5v2_nolse_k16_bf16_bundle,
        q2_rerank_blk_hint6v2_lse_f16_bundle,
        q2_rerank_blk_hint6v2_nolse_k16_f16_bundle,
        q2_rerank_blk_hint6v2_lse_bf16_bundle,
        q2_rerank_blk_hint6v2_nolse_k16_bf16_bundle,
    };
    return &list;
}

pub fn q2RerankBlkBundleFor(need_lse: bool, x_dtype: qs.DType) Error!qs.KernelBundle {
    return switch (x_dtype) {
        .float16 => if (need_lse) q2_rerank_blk_lse_bundle else q2_rerank_blk_nolse_k16_bundle,
        .bfloat16 => if (need_lse) q2_rerank_blk_lse_bf16_bundle else q2_rerank_blk_nolse_k16_bf16_bundle,
        else => error.UnsupportedDtype,
    };
}

pub fn q2GemvBundleFor(bm: u32, need_lse: bool) Error!qs.KernelBundle {
    return switch (bm) {
        1 => if (need_lse) q2_gemv_bm1_lse1_bundle else q2_gemv_bm1_lse0_bundle,
        else => error.InvalidShape,
    };
}

fn bufSlot(comptime root: fusion.tree.Root, comptime name: []const u8) u32 {
    const abi = comptime blk: {
        @setEvalBranchQuota(200_000);
        break :blk fusion.params.deriveRootAbiLayout(root, .metal);
    };
    inline for (abi.buffers) |b| {
        if (std.mem.eql(u8, b.name, name)) return b.index;
    }
    @compileError("missing buffer slot: " ++ name);
}

fn paramsSlot(comptime root: fusion.tree.Root) u32 {
    const abi = comptime blk: {
        @setEvalBranchQuota(200_000);
        break :blk fusion.params.deriveRootAbiLayout(root, .metal);
    };
    return abi.params_buffer_index;
}

fn roArg(comptime dts: op_contract.DTypeSet) op_contract.ArgContract(Route) {
    return .{
        .role = .buffer_ro,
        .required = true,
        .rank = op_contract.Rank.range(1, 4),
        .dtypes = dts,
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

fn makeContract(comptime Arg: type, comptime fn_names: []const [:0]const u8, comptime args: std.EnumArray(Arg, op_contract.ArgContract(Route))) op_contract.OpContract(Arg, Route, void, void) {
    const Validate = struct {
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
    };
    return .{ .args = args, .kernels = .init(.{ .metal = fn_names }), .dims = Validate.run };
}

fn checkBuf(t: Tensor, dtype: qs.DType, min_bytes: usize, align_bytes: usize) Error!void {
    if (t.dtype != dtype) return error.UnsupportedDtype;
    if (t.byteOffset() % align_bytes != 0) return error.UnalignedBuffer;
    if (t.nbytes() < min_bytes) return error.BufferTooSmall;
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

fn checkPso(pso: qs.Pipeline, bundle: qs.KernelBundle, tg_x: u32) Error!void {
    if (pso.kernel_id != op_contract.kernelId(bundle.fn_name_z)) return error.InvalidKernelId;
    if (pso.simd_width != 32) return error.UnsupportedSimdWidth;
    if (pso.max_tg_threads < tg_x) return error.ThreadgroupTooLarge;
}

// ── 1. HINT8 -> Q2-G64 Quantizer (`L750`) ──

pub const Hint8ToQ2Spec = struct { n_rows: u32, k_dim: u32 };
const Hint8ToQ2Arg = enum { wq, ws, wq_q2, ws_q2, wb_q2 };
const HINT8_TO_Q2_CONTRACT = makeContract(Hint8ToQ2Arg, &.{gen.nax_int8_hint8_to_q2_g64_metal_fn}, .init(.{
    .wq = roArg(op_contract.DTypeSet.only(.int8)),
    .ws = roArg(op_contract.DTypeSet.only(.float32)),
    .wq_q2 = woArg(.uint8),
    .ws_q2 = woArg(.float16),
    .wb_q2 = woArg(.float16),
}));

pub fn validateHint8ToQ2(spec: Hint8ToQ2Spec, wq: Tensor, ws: Tensor, wq_q2: Tensor, ws_q2: Tensor, wb_q2: Tensor) Error!void {
    if (spec.n_rows == 0 or spec.k_dim < 256 or spec.k_dim % 256 != 0) return error.InvalidShape;
    const n: usize = spec.n_rows;
    const k: usize = spec.k_dim;
    const q2_bytes = n * (k / 4);
    const sb_bytes = n * (k / 64) * 2;
    try checkBuf(wq, .int8, n * k, 16);
    try checkBuf(ws, .float32, (k / 256) * n * 4, 4);
    try checkBuf(wq_q2, .uint8, q2_bytes, 16);
    try checkBuf(ws_q2, .float16, sb_bytes, 2);
    try checkBuf(wb_q2, .float16, sb_bytes, 2);
    try checkNoAlias(wq_q2, q2_bytes, &.{ wq, ws, ws_q2, wb_q2 });
    try checkNoAlias(ws_q2, sb_bytes, &.{ wq, ws, wq_q2, wb_q2 });
    try checkNoAlias(wb_q2, sb_bytes, &.{ wq, ws, wq_q2, ws_q2 });
}

pub fn encodeHint8ToQ2WithPso(enc: *qs.Encoder, pso: qs.Pipeline, spec: Hint8ToQ2Spec, wq: Tensor, ws: Tensor, wq_q2: Tensor, ws_q2: Tensor, wb_q2: Tensor) Error!void {
    try validateHint8ToQ2(spec, wq, ws, wq_q2, ws_q2, wb_q2);
    try checkPso(pso, hint8_to_q2_bundle, 256);
    const facts: op_contract.Facts(Hint8ToQ2Arg) = .init(.{ .wq = wq.facts(), .ws = ws.facts(), .wq_q2 = wq_q2.facts(), .ws_q2 = ws_q2.facts(), .wb_q2 = wb_q2.facts() });
    const v = try op_contract.validate(&HINT8_TO_Q2_CONTRACT, .metal, &facts, {});
    const p: graphs.Hint8ToQ2Params = .{ .n_rows = spec.n_rows, .k_dim = spec.k_dim };
    const total_g: u64 = @as(u64, spec.n_rows) * @as(u64, spec.k_dim / 64);
    const gx: u32 = @intCast((total_g + 255) / 256);
    const root = graphs.graph_nax_int8_hint8_to_q2_g64.single;
    try enc.bindPipeline(v.ticket(), pso);
    try enc.setTensorReadOnly(wq, comptime bufSlot(root, "wq"));
    try enc.setTensorReadOnly(ws, comptime bufSlot(root, "ws"));
    try enc.setTensor(wq_q2, comptime bufSlot(root, "wq_q2"));
    try enc.setTensor(ws_q2, comptime bufSlot(root, "ws_q2"));
    try enc.setTensor(wb_q2, comptime bufSlot(root, "wb_q2"));
    try enc.setValue(graphs.Hint8ToQ2Params, &p, comptime paramsSlot(root));
    try enc.launchThreadgroups(v.ticket(), .{ gx, 1, 1 }, .{ 256, 1, 1 });
}

// ── 2. Q2-G64 Pass 1: NAX Small-M (`M=1..8` lse1 / `M=1..12` lse0, `BN=64`) & GEMV (`M=1`, `BN=128`) ──

pub const Q2Pass1Spec = struct {
    m_rows: u32,
    k_dim: u32,
    n_tot: u32,
    vocab: u32,
    has_mask: bool,
    need_lse: bool,
};

pub const MIN_NUM_TGS: u32 = 8; // v1 `hint8_decode.zig:1887-1897` uses TOP_K_P1=4 strictly when NUM_TGS >= 8
pub const Q2_WIDE_NAX_MAX_M: u32 = 1024;
pub const Q2_WIDE_NAX_M128_BN64_MIN_M: u32 = 65;

pub fn numTgsForNaxSmallM(vocab: u32) u32 {
    return (vocab + 63) / 64;
}
pub fn numTgsForGemv(vocab: u32) u32 {
    return (vocab + 127) / 128;
}
pub fn numTgsForWideNax(vocab: u32) u32 {
    return (vocab + 127) / 128;
}
pub fn numTgsForWideNaxM128Bn64(vocab: u32) u32 {
    return (vocab + 63) / 64;
}

/// Single-owner Pass-1 kernel regime selector covering `M = 1..1024` across all HINT packs
/// (`HINT8`, `HINT4L`, `HINT4/5/6v2`, `HINT3/2v2`):
///   - `M == 1` (`k_dim <= 2048`): `Q2G64GemvTop32Core` (`BN=128`, `TG=256`)
///   - `M <= 8` (`need_lse=true`) or `M <= 12` (`need_lse=false`): `Q2G64NaxSmallMCore` (`BN=64`, `TG=128`)
///   - `M <= 64`: `Q2G64WideNaxCore` (`BM_CHUNK=64`, `BN=128`, `TG=128`, 18 KB SMEM)
///   - `65 <= M <= 1024`: `Q2G64WideNaxM128Bn64Core` (`BM_CHUNK=128`, `BN=64`, `TG=128`, 9 KB SMEM)
pub const Q2Pass1Kernel = enum(u8) {
    gemv_bm1,
    nax_smallm,
    wide_nax,
    wide_nax_m128_bn64,
};

pub fn selectQ2Pass1Kernel(m_rows: u32, k_dim: u32, need_lse: bool) Error!Q2Pass1Kernel {
    if (m_rows == 0 or m_rows > Q2_WIDE_NAX_MAX_M) return error.InvalidShape;
    if (k_dim < 256 or k_dim > 65536 or k_dim % 256 != 0) return error.InvalidShape;
    if (m_rows == 1 and k_dim <= 2048) return .gemv_bm1;
    const smallm_max: u32 = if (need_lse) 8 else 12;
    if (m_rows <= smallm_max) return .nax_smallm;
    if (m_rows < Q2_WIDE_NAX_M128_BN64_MIN_M) return .wide_nax;
    return .wide_nax_m128_bn64;
}

pub fn numTgsForPass1Kernel(kernel: Q2Pass1Kernel, vocab: u32) u32 {
    return switch (kernel) {
        .gemv_bm1 => numTgsForGemv(vocab),
        .nax_smallm => numTgsForNaxSmallM(vocab),
        .wide_nax => numTgsForWideNax(vocab),
        .wide_nax_m128_bn64 => numTgsForWideNaxM128Bn64(vocab),
    };
}

pub fn q2Pass1BundleFor(kernel: Q2Pass1Kernel, need_lse: bool) qs.KernelBundle {
    return switch (kernel) {
        .gemv_bm1 => if (need_lse) q2_gemv_bm1_lse1_bundle else q2_gemv_bm1_lse0_bundle,
        .nax_smallm => if (need_lse) q2_nax_smallm_lse1_bundle else q2_nax_smallm_lse0_bundle,
        .wide_nax => if (need_lse) q2_wide_nax_lse1_bundle else q2_wide_nax_lse0_bundle,
        .wide_nax_m128_bn64 => if (need_lse) q2_wide_nax_m128_bn64_lse1_bundle else q2_wide_nax_m128_bn64_lse0_bundle,
    };
}

/// All 4 wide-M Q2-G64 Pass-1 bundles (`Q2G64WideNaxCore` + `Q2G64WideNaxM128Bn64Core`, `lse0`/`lse1`).
pub fn allWideNaxPass1Bundles() []const qs.KernelBundle {
    const list = [_]qs.KernelBundle{
        q2_wide_nax_lse0_bundle,
        q2_wide_nax_lse1_bundle,
        q2_wide_nax_m128_bn64_lse0_bundle,
        q2_wide_nax_m128_bn64_lse1_bundle,
    };
    return &list;
}

const Q2P1Lse0Arg = enum { x_rot, wq_q2, ws_q2, wb_q2, mask, out_v, out_i };
const Q2P1Lse1Arg = enum { x_rot, wq_q2, ws_q2, wb_q2, mask, out_v, out_i, out_max, out_sum };
const MASK_DTS: op_contract.DTypeSet = op_contract.DTypeSet.fromSlice(&.{ .uint8, .bool_ });

const Q2_P1_LSE0_CONTRACT = makeContract(Q2P1Lse0Arg, &.{
    gen.nax_int8_q2_g64_nax_smallm_lse0_f16_metal_fn,
    gen.nax_int8_q2_g64_wide_nax_lse0_f16_metal_fn,
    gen.nax_int8_q2_g64_wide_nax_m128_bn64_lse0_f16_metal_fn,
    gen.nax_int8_q2_g64_gemv_top32_bm1_lse0_f16_metal_fn,
}, .init(.{
    .x_rot = roArg(op_contract.DTypeSet.only(.float16)),
    .wq_q2 = roArg(op_contract.DTypeSet.only(.uint8)),
    .ws_q2 = roArg(op_contract.DTypeSet.only(.float16)),
    .wb_q2 = roArg(op_contract.DTypeSet.only(.float16)),
    .mask = roArg(MASK_DTS),
    .out_v = woArg(.float32),
    .out_i = woArg(.int32),
}));

const Q2_P1_LSE1_CONTRACT = makeContract(Q2P1Lse1Arg, &.{
    gen.nax_int8_q2_g64_nax_smallm_lse1_f16_metal_fn,
    gen.nax_int8_q2_g64_wide_nax_lse1_f16_metal_fn,
    gen.nax_int8_q2_g64_wide_nax_m128_bn64_lse1_f16_metal_fn,
    gen.nax_int8_q2_g64_gemv_top32_bm1_lse1_f16_metal_fn,
}, .init(.{
    .x_rot = roArg(op_contract.DTypeSet.only(.float16)),
    .wq_q2 = roArg(op_contract.DTypeSet.only(.uint8)),
    .ws_q2 = roArg(op_contract.DTypeSet.only(.float16)),
    .wb_q2 = roArg(op_contract.DTypeSet.only(.float16)),
    .mask = roArg(MASK_DTS),
    .out_v = woArg(.float32),
    .out_i = woArg(.int32),
    .out_max = woArg(.float32),
    .out_sum = woArg(.float32),
}));

fn validateQ2Pass1Common(
    spec: Q2Pass1Spec,
    max_m: u32,
    max_k: u32,
    num_tgs: u32,
    x_rot: Tensor,
    wq_q2: Tensor,
    ws_q2: Tensor,
    wb_q2: Tensor,
    mask: Tensor,
    out_v: Tensor,
    out_i: Tensor,
    out_max_opt: ?Tensor,
    out_sum_opt: ?Tensor,
) Error!void {
    if (spec.m_rows == 0 or spec.m_rows > max_m) return error.InvalidShape;
    if (spec.k_dim < 256 or spec.k_dim > max_k or spec.k_dim % 256 != 0) return error.InvalidShape;
    if (spec.vocab == 0 or spec.vocab > spec.n_tot or num_tgs < MIN_NUM_TGS) return error.InvalidShape;
    const m: usize = spec.m_rows;
    const k: usize = spec.k_dim;
    const n_tot: usize = spec.n_tot;
    const out_k_bytes = m * @as(usize, num_tgs) * graphs.Q2_TOP_K_P1 * 4;
    const out_s_bytes = m * @as(usize, num_tgs) * 4;
    try checkBuf(x_rot, .float16, m * k * 2, 16);
    try checkBuf(wq_q2, .uint8, n_tot * (k / 4), 16);
    try checkBuf(ws_q2, .float16, n_tot * (k / 64) * 2, 2);
    try checkBuf(wb_q2, .float16, n_tot * (k / 64) * 2, 2);
    if (mask.dtype != .uint8 and mask.dtype != .bool_) return error.UnsupportedDtype;
    if (mask.nbytes() < (if (spec.has_mask) @as(usize, spec.vocab) else 1)) return error.BufferTooSmall;
    try checkBuf(out_v, .float32, out_k_bytes, 4);
    try checkBuf(out_i, .int32, out_k_bytes, 4);
    const ins = [_]Tensor{ x_rot, wq_q2, ws_q2, wb_q2, mask };
    try checkNoAlias(out_v, out_k_bytes, &ins);
    try checkNoAlias(out_v, out_k_bytes, &.{out_i});
    try checkNoAlias(out_i, out_k_bytes, &ins);
    if (spec.need_lse) {
        const om = out_max_opt orelse return error.InvalidShape;
        const os = out_sum_opt orelse return error.InvalidShape;
        try checkBuf(om, .float32, out_s_bytes, 4);
        try checkBuf(os, .float32, out_s_bytes, 4);
        try checkNoAlias(om, out_s_bytes, &ins);
        try checkNoAlias(om, out_s_bytes, &.{ out_v, out_i, os });
        try checkNoAlias(os, out_s_bytes, &ins);
        try checkNoAlias(os, out_s_bytes, &.{ out_v, out_i, om });
    }
}

pub fn validateQ2NaxSmallM(spec: Q2Pass1Spec, x_rot: Tensor, wq_q2: Tensor, ws_q2: Tensor, wb_q2: Tensor, mask: Tensor, out_v: Tensor, out_i: Tensor, out_max_opt: ?Tensor, out_sum_opt: ?Tensor) Error!void {
    const max_m: u32 = if (spec.need_lse) 8 else 12;
    try validateQ2Pass1Common(spec, max_m, 65536, numTgsForNaxSmallM(spec.vocab), x_rot, wq_q2, ws_q2, wb_q2, mask, out_v, out_i, out_max_opt, out_sum_opt);
}

pub fn encodeQ2NaxSmallMWithPso(enc: *qs.Encoder, pso: qs.Pipeline, spec: Q2Pass1Spec, x_rot: Tensor, wq_q2: Tensor, ws_q2: Tensor, wb_q2: Tensor, mask: Tensor, out_v: Tensor, out_i: Tensor, out_max_opt: ?Tensor, out_sum_opt: ?Tensor) Error!void {
    try validateQ2NaxSmallM(spec, x_rot, wq_q2, ws_q2, wb_q2, mask, out_v, out_i, out_max_opt, out_sum_opt);
    const num_tgs = numTgsForNaxSmallM(spec.vocab);
    const p: graphs.Q2NaxSmallMParams = .{ .m_rows = spec.m_rows, .k_dim = spec.k_dim, .vocab = spec.vocab, .num_tgs = num_tgs, .has_mask = @intFromBool(spec.has_mask) };
    if (spec.need_lse) {
        try checkPso(pso, q2_nax_smallm_lse1_bundle, 128);
        const om = out_max_opt.?;
        const os = out_sum_opt.?;
        const facts: op_contract.Facts(Q2P1Lse1Arg) = .init(.{ .x_rot = x_rot.facts(), .wq_q2 = wq_q2.facts(), .ws_q2 = ws_q2.facts(), .wb_q2 = wb_q2.facts(), .mask = mask.facts(), .out_v = out_v.facts(), .out_i = out_i.facts(), .out_max = om.facts(), .out_sum = os.facts() });
        const v = try op_contract.validate(&Q2_P1_LSE1_CONTRACT, .metal, &facts, {});
        const root = graphs.graph_nax_int8_q2_g64_nax_smallm_lse1_f16.single;
        try enc.bindPipeline(v.ticket(), pso);
        try enc.setTensorReadOnly(x_rot, comptime bufSlot(root, "x_rot"));
        try enc.setTensorReadOnly(wq_q2, comptime bufSlot(root, "wq_q2"));
        try enc.setTensorReadOnly(ws_q2, comptime bufSlot(root, "ws_q2"));
        try enc.setTensorReadOnly(wb_q2, comptime bufSlot(root, "wb_q2"));
        try enc.setTensorReadOnly(mask, comptime bufSlot(root, "mask"));
        try enc.setTensor(out_v, comptime bufSlot(root, "out_v"));
        try enc.setTensor(out_i, comptime bufSlot(root, "out_i"));
        try enc.setTensor(om, comptime bufSlot(root, "out_max"));
        try enc.setTensor(os, comptime bufSlot(root, "out_sum"));
        try enc.setValue(graphs.Q2NaxSmallMParams, &p, comptime paramsSlot(root));
        try enc.launchThreadgroups(v.ticket(), .{ num_tgs, 1, 1 }, .{ 128, 1, 1 });
    } else {
        try checkPso(pso, q2_nax_smallm_lse0_bundle, 128);
        const facts: op_contract.Facts(Q2P1Lse0Arg) = .init(.{ .x_rot = x_rot.facts(), .wq_q2 = wq_q2.facts(), .ws_q2 = ws_q2.facts(), .wb_q2 = wb_q2.facts(), .mask = mask.facts(), .out_v = out_v.facts(), .out_i = out_i.facts() });
        const v = try op_contract.validate(&Q2_P1_LSE0_CONTRACT, .metal, &facts, {});
        const root = graphs.graph_nax_int8_q2_g64_nax_smallm_lse0_f16.single;
        try enc.bindPipeline(v.ticket(), pso);
        try enc.setTensorReadOnly(x_rot, comptime bufSlot(root, "x_rot"));
        try enc.setTensorReadOnly(wq_q2, comptime bufSlot(root, "wq_q2"));
        try enc.setTensorReadOnly(ws_q2, comptime bufSlot(root, "ws_q2"));
        try enc.setTensorReadOnly(wb_q2, comptime bufSlot(root, "wb_q2"));
        try enc.setTensorReadOnly(mask, comptime bufSlot(root, "mask"));
        try enc.setTensor(out_v, comptime bufSlot(root, "out_v"));
        try enc.setTensor(out_i, comptime bufSlot(root, "out_i"));
        try enc.setValue(graphs.Q2NaxSmallMParams, &p, comptime paramsSlot(root));
        try enc.launchThreadgroups(v.ticket(), .{ num_tgs, 1, 1 }, .{ 128, 1, 1 });
    }
}

pub fn validateQ2WideNax(spec: Q2Pass1Spec, x_rot: Tensor, wq_q2: Tensor, ws_q2: Tensor, wb_q2: Tensor, mask: Tensor, out_v: Tensor, out_i: Tensor, out_max_opt: ?Tensor, out_sum_opt: ?Tensor) Error!void {
    try validateQ2Pass1Common(spec, Q2_WIDE_NAX_MAX_M, 65536, numTgsForWideNax(spec.vocab), x_rot, wq_q2, ws_q2, wb_q2, mask, out_v, out_i, out_max_opt, out_sum_opt);
}

pub fn encodeQ2WideNaxWithPso(enc: *qs.Encoder, pso: qs.Pipeline, spec: Q2Pass1Spec, x_rot: Tensor, wq_q2: Tensor, ws_q2: Tensor, wb_q2: Tensor, mask: Tensor, out_v: Tensor, out_i: Tensor, out_max_opt: ?Tensor, out_sum_opt: ?Tensor) Error!void {
    try validateQ2WideNax(spec, x_rot, wq_q2, ws_q2, wb_q2, mask, out_v, out_i, out_max_opt, out_sum_opt);
    const num_tgs = numTgsForWideNax(spec.vocab);
    const p: graphs.Q2NaxSmallMParams = .{ .m_rows = spec.m_rows, .k_dim = spec.k_dim, .vocab = spec.vocab, .num_tgs = num_tgs, .has_mask = @intFromBool(spec.has_mask) };
    if (spec.need_lse) {
        try checkPso(pso, q2_wide_nax_lse1_bundle, 128);
        const om = out_max_opt.?;
        const os = out_sum_opt.?;
        const facts: op_contract.Facts(Q2P1Lse1Arg) = .init(.{ .x_rot = x_rot.facts(), .wq_q2 = wq_q2.facts(), .ws_q2 = ws_q2.facts(), .wb_q2 = wb_q2.facts(), .mask = mask.facts(), .out_v = out_v.facts(), .out_i = out_i.facts(), .out_max = om.facts(), .out_sum = os.facts() });
        const v = try op_contract.validate(&Q2_P1_LSE1_CONTRACT, .metal, &facts, {});
        const root = graphs.graph_nax_int8_q2_g64_wide_nax_lse1_f16.single;
        try fusion.params.bindSpecialized(root, enc, v.ticket(), pso, &p);
        try enc.setTensorReadOnly(x_rot, comptime bufSlot(root, "x_rot"));
        try enc.setTensorReadOnly(wq_q2, comptime bufSlot(root, "wq_q2"));
        try enc.setTensorReadOnly(ws_q2, comptime bufSlot(root, "ws_q2"));
        try enc.setTensorReadOnly(wb_q2, comptime bufSlot(root, "wb_q2"));
        try enc.setTensorReadOnly(mask, comptime bufSlot(root, "mask"));
        try enc.setTensor(out_v, comptime bufSlot(root, "out_v"));
        try enc.setTensor(out_i, comptime bufSlot(root, "out_i"));
        try enc.setTensor(om, comptime bufSlot(root, "out_max"));
        try enc.setTensor(os, comptime bufSlot(root, "out_sum"));
        try enc.launchThreadgroups(v.ticket(), .{ num_tgs, 1, 1 }, .{ 128, 1, 1 });
    } else {
        try checkPso(pso, q2_wide_nax_lse0_bundle, 128);
        const facts: op_contract.Facts(Q2P1Lse0Arg) = .init(.{ .x_rot = x_rot.facts(), .wq_q2 = wq_q2.facts(), .ws_q2 = ws_q2.facts(), .wb_q2 = wb_q2.facts(), .mask = mask.facts(), .out_v = out_v.facts(), .out_i = out_i.facts() });
        const v = try op_contract.validate(&Q2_P1_LSE0_CONTRACT, .metal, &facts, {});
        const root = graphs.graph_nax_int8_q2_g64_wide_nax_lse0_f16.single;
        try fusion.params.bindSpecialized(root, enc, v.ticket(), pso, &p);
        try enc.setTensorReadOnly(x_rot, comptime bufSlot(root, "x_rot"));
        try enc.setTensorReadOnly(wq_q2, comptime bufSlot(root, "wq_q2"));
        try enc.setTensorReadOnly(ws_q2, comptime bufSlot(root, "ws_q2"));
        try enc.setTensorReadOnly(wb_q2, comptime bufSlot(root, "wb_q2"));
        try enc.setTensorReadOnly(mask, comptime bufSlot(root, "mask"));
        try enc.setTensor(out_v, comptime bufSlot(root, "out_v"));
        try enc.setTensor(out_i, comptime bufSlot(root, "out_i"));
        try enc.launchThreadgroups(v.ticket(), .{ num_tgs, 1, 1 }, .{ 128, 1, 1 });
    }
}

pub fn validateQ2WideNaxM128Bn64(spec: Q2Pass1Spec, x_rot: Tensor, wq_q2: Tensor, ws_q2: Tensor, wb_q2: Tensor, mask: Tensor, out_v: Tensor, out_i: Tensor, out_max_opt: ?Tensor, out_sum_opt: ?Tensor) Error!void {
    try validateQ2Pass1Common(spec, Q2_WIDE_NAX_MAX_M, 65536, numTgsForWideNaxM128Bn64(spec.vocab), x_rot, wq_q2, ws_q2, wb_q2, mask, out_v, out_i, out_max_opt, out_sum_opt);
}

pub fn encodeQ2WideNaxM128Bn64WithPso(enc: *qs.Encoder, pso: qs.Pipeline, spec: Q2Pass1Spec, x_rot: Tensor, wq_q2: Tensor, ws_q2: Tensor, wb_q2: Tensor, mask: Tensor, out_v: Tensor, out_i: Tensor, out_max_opt: ?Tensor, out_sum_opt: ?Tensor) Error!void {
    try validateQ2WideNaxM128Bn64(spec, x_rot, wq_q2, ws_q2, wb_q2, mask, out_v, out_i, out_max_opt, out_sum_opt);
    const num_tgs = numTgsForWideNaxM128Bn64(spec.vocab);
    const p: graphs.Q2NaxSmallMParams = .{ .m_rows = spec.m_rows, .k_dim = spec.k_dim, .vocab = spec.vocab, .num_tgs = num_tgs, .has_mask = @intFromBool(spec.has_mask) };
    if (spec.need_lse) {
        try checkPso(pso, q2_wide_nax_m128_bn64_lse1_bundle, 128);
        const om = out_max_opt.?;
        const os = out_sum_opt.?;
        const facts: op_contract.Facts(Q2P1Lse1Arg) = .init(.{ .x_rot = x_rot.facts(), .wq_q2 = wq_q2.facts(), .ws_q2 = ws_q2.facts(), .wb_q2 = wb_q2.facts(), .mask = mask.facts(), .out_v = out_v.facts(), .out_i = out_i.facts(), .out_max = om.facts(), .out_sum = os.facts() });
        const v = try op_contract.validate(&Q2_P1_LSE1_CONTRACT, .metal, &facts, {});
        const root = graphs.graph_nax_int8_q2_g64_wide_nax_m128_bn64_lse1_f16.single;
        try fusion.params.bindSpecialized(root, enc, v.ticket(), pso, &p);
        try enc.setTensorReadOnly(x_rot, comptime bufSlot(root, "x_rot"));
        try enc.setTensorReadOnly(wq_q2, comptime bufSlot(root, "wq_q2"));
        try enc.setTensorReadOnly(ws_q2, comptime bufSlot(root, "ws_q2"));
        try enc.setTensorReadOnly(wb_q2, comptime bufSlot(root, "wb_q2"));
        try enc.setTensorReadOnly(mask, comptime bufSlot(root, "mask"));
        try enc.setTensor(out_v, comptime bufSlot(root, "out_v"));
        try enc.setTensor(out_i, comptime bufSlot(root, "out_i"));
        try enc.setTensor(om, comptime bufSlot(root, "out_max"));
        try enc.setTensor(os, comptime bufSlot(root, "out_sum"));
        try enc.launchThreadgroups(v.ticket(), .{ num_tgs, 1, 1 }, .{ 128, 1, 1 });
    } else {
        try checkPso(pso, q2_wide_nax_m128_bn64_lse0_bundle, 128);
        const facts: op_contract.Facts(Q2P1Lse0Arg) = .init(.{ .x_rot = x_rot.facts(), .wq_q2 = wq_q2.facts(), .ws_q2 = ws_q2.facts(), .wb_q2 = wb_q2.facts(), .mask = mask.facts(), .out_v = out_v.facts(), .out_i = out_i.facts() });
        const v = try op_contract.validate(&Q2_P1_LSE0_CONTRACT, .metal, &facts, {});
        const root = graphs.graph_nax_int8_q2_g64_wide_nax_m128_bn64_lse0_f16.single;
        try fusion.params.bindSpecialized(root, enc, v.ticket(), pso, &p);
        try enc.setTensorReadOnly(x_rot, comptime bufSlot(root, "x_rot"));
        try enc.setTensorReadOnly(wq_q2, comptime bufSlot(root, "wq_q2"));
        try enc.setTensorReadOnly(ws_q2, comptime bufSlot(root, "ws_q2"));
        try enc.setTensorReadOnly(wb_q2, comptime bufSlot(root, "wb_q2"));
        try enc.setTensorReadOnly(mask, comptime bufSlot(root, "mask"));
        try enc.setTensor(out_v, comptime bufSlot(root, "out_v"));
        try enc.setTensor(out_i, comptime bufSlot(root, "out_i"));
        try enc.launchThreadgroups(v.ticket(), .{ num_tgs, 1, 1 }, .{ 128, 1, 1 });
    }
}

/// Single-owner Pass-1 dispatch matching `selectQ2Pass1Kernel(spec.m_rows, spec.k_dim, spec.need_lse)`.
pub fn encodeQ2Pass1WithPso(enc: *qs.Encoder, pso: qs.Pipeline, spec: Q2Pass1Spec, x_rot: Tensor, wq_q2: Tensor, ws_q2: Tensor, wb_q2: Tensor, mask: Tensor, out_v: Tensor, out_i: Tensor, out_max_opt: ?Tensor, out_sum_opt: ?Tensor) Error!void {
    return switch (try selectQ2Pass1Kernel(spec.m_rows, spec.k_dim, spec.need_lse)) {
        .gemv_bm1 => encodeQ2GemvTop32WithPso(enc, pso, spec, x_rot, wq_q2, ws_q2, wb_q2, mask, out_v, out_i, out_max_opt, out_sum_opt),
        .nax_smallm => encodeQ2NaxSmallMWithPso(enc, pso, spec, x_rot, wq_q2, ws_q2, wb_q2, mask, out_v, out_i, out_max_opt, out_sum_opt),
        .wide_nax => encodeQ2WideNaxWithPso(enc, pso, spec, x_rot, wq_q2, ws_q2, wb_q2, mask, out_v, out_i, out_max_opt, out_sum_opt),
        .wide_nax_m128_bn64 => encodeQ2WideNaxM128Bn64WithPso(enc, pso, spec, x_rot, wq_q2, ws_q2, wb_q2, mask, out_v, out_i, out_max_opt, out_sum_opt),
    };
}

pub fn validateQ2GemvTop32(spec: Q2Pass1Spec, x_rot: Tensor, wq_q2: Tensor, ws_q2: Tensor, wb_q2: Tensor, mask: Tensor, out_v: Tensor, out_i: Tensor, out_max_opt: ?Tensor, out_sum_opt: ?Tensor) Error!void {
    try validateQ2Pass1Common(spec, 1, 2048, numTgsForGemv(spec.vocab), x_rot, wq_q2, ws_q2, wb_q2, mask, out_v, out_i, out_max_opt, out_sum_opt);
}

pub fn encodeQ2GemvTop32WithPso(enc: *qs.Encoder, pso: qs.Pipeline, spec: Q2Pass1Spec, x_rot: Tensor, wq_q2: Tensor, ws_q2: Tensor, wb_q2: Tensor, mask: Tensor, out_v: Tensor, out_i: Tensor, out_max_opt: ?Tensor, out_sum_opt: ?Tensor) Error!void {
    try validateQ2GemvTop32(spec, x_rot, wq_q2, ws_q2, wb_q2, mask, out_v, out_i, out_max_opt, out_sum_opt);
    const bundle = try q2GemvBundleFor(spec.m_rows, spec.need_lse);
    try checkPso(pso, bundle, 256);
    const num_tgs = numTgsForGemv(spec.vocab);
    const p: graphs.Q2GemvTop32Params = .{ .k_dim = spec.k_dim, .vocab = spec.vocab, .num_tgs = num_tgs, .has_mask = @intFromBool(spec.has_mask) };
    if (spec.need_lse) {
        const om = out_max_opt.?;
        const os = out_sum_opt.?;
        const facts: op_contract.Facts(Q2P1Lse1Arg) = .init(.{ .x_rot = x_rot.facts(), .wq_q2 = wq_q2.facts(), .ws_q2 = ws_q2.facts(), .wb_q2 = wb_q2.facts(), .mask = mask.facts(), .out_v = out_v.facts(), .out_i = out_i.facts(), .out_max = om.facts(), .out_sum = os.facts() });
        const v = try op_contract.validate(&Q2_P1_LSE1_CONTRACT, .metal, &facts, {});
        const root = graphs.graph_nax_int8_q2_g64_gemv_top32_bm1_lse1_f16.single;
        try enc.bindPipeline(v.ticket(), pso);
        try enc.setTensorReadOnly(x_rot, comptime bufSlot(root, "x_rot"));
        try enc.setTensorReadOnly(wq_q2, comptime bufSlot(root, "wq_q2"));
        try enc.setTensorReadOnly(ws_q2, comptime bufSlot(root, "ws_q2"));
        try enc.setTensorReadOnly(wb_q2, comptime bufSlot(root, "wb_q2"));
        try enc.setTensorReadOnly(mask, comptime bufSlot(root, "mask"));
        try enc.setTensor(out_v, comptime bufSlot(root, "out_v"));
        try enc.setTensor(out_i, comptime bufSlot(root, "out_i"));
        try enc.setTensor(om, comptime bufSlot(root, "out_max"));
        try enc.setTensor(os, comptime bufSlot(root, "out_sum"));
        try enc.setValue(graphs.Q2GemvTop32Params, &p, comptime paramsSlot(root));
        try enc.launchThreadgroups(v.ticket(), .{ num_tgs, 1, 1 }, .{ 256, 1, 1 });
    } else {
        const facts: op_contract.Facts(Q2P1Lse0Arg) = .init(.{ .x_rot = x_rot.facts(), .wq_q2 = wq_q2.facts(), .ws_q2 = ws_q2.facts(), .wb_q2 = wb_q2.facts(), .mask = mask.facts(), .out_v = out_v.facts(), .out_i = out_i.facts() });
        const v = try op_contract.validate(&Q2_P1_LSE0_CONTRACT, .metal, &facts, {});
        const root = graphs.graph_nax_int8_q2_g64_gemv_top32_bm1_lse0_f16.single;
        try enc.bindPipeline(v.ticket(), pso);
        try enc.setTensorReadOnly(x_rot, comptime bufSlot(root, "x_rot"));
        try enc.setTensorReadOnly(wq_q2, comptime bufSlot(root, "wq_q2"));
        try enc.setTensorReadOnly(ws_q2, comptime bufSlot(root, "ws_q2"));
        try enc.setTensorReadOnly(wb_q2, comptime bufSlot(root, "wb_q2"));
        try enc.setTensorReadOnly(mask, comptime bufSlot(root, "mask"));
        try enc.setTensor(out_v, comptime bufSlot(root, "out_v"));
        try enc.setTensor(out_i, comptime bufSlot(root, "out_i"));
        try enc.setValue(graphs.Q2GemvTop32Params, &p, comptime paramsSlot(root));
        try enc.launchThreadgroups(v.ticket(), .{ num_tgs, 1, 1 }, .{ 256, 1, 1 });
    }
}

// ── 3. Q2 Top-32 / Top-16 HINT8 Block Rerank (`L115`, `L124`, `L153`, `L155`) ──

pub const Q2RerankBlkSpec = struct {
    m_rows: u32,
    k_dim: u32,
    n_tot: u32,
    vocab: u32,
    num_tgs: u32,
    topk: u32,
    need_lse: bool,
};

const Q2RerankLseArg = enum { x_rot, wq, ws, out_v, out_i, out_max, out_sum, top_ids, top_lps };
const Q2RerankNoLseArg = enum { x_rot, wq, ws, out_v, out_i, top_ids };

const RERANK_X_DTS: op_contract.DTypeSet = op_contract.DTypeSet.fromSlice(&.{ .float16, .bfloat16 });

const Q2_RERANK_LSE_CONTRACT = makeContract(Q2RerankLseArg, &.{
    gen.nax_int8_q2_top32_rerank_blk_lse_f16_metal_fn,
    gen.nax_int8_q2_top32_rerank_blk_lse_bf16_metal_fn,
}, .init(.{
    .x_rot = roArg(RERANK_X_DTS),
    .wq = roArg(op_contract.DTypeSet.only(.int8)),
    .ws = roArg(op_contract.DTypeSet.only(.float32)),
    .out_v = roArg(op_contract.DTypeSet.only(.float32)),
    .out_i = roArg(op_contract.DTypeSet.only(.int32)),
    .out_max = roArg(op_contract.DTypeSet.only(.float32)),
    .out_sum = roArg(op_contract.DTypeSet.only(.float32)),
    .top_ids = woArg(.int32),
    .top_lps = woArg(.float32),
}));

const Q2_RERANK_NOLSE_CONTRACT = makeContract(Q2RerankNoLseArg, &.{
    gen.nax_int8_q2_top32_rerank_blk_nolse_k16_f16_metal_fn,
    gen.nax_int8_q2_top32_rerank_blk_nolse_k16_bf16_metal_fn,
}, .init(.{
    .x_rot = roArg(RERANK_X_DTS),
    .wq = roArg(op_contract.DTypeSet.only(.int8)),
    .ws = roArg(op_contract.DTypeSet.only(.float32)),
    .out_v = roArg(op_contract.DTypeSet.only(.float32)),
    .out_i = roArg(op_contract.DTypeSet.only(.int32)),
    .top_ids = woArg(.int32),
}));

pub fn validateQ2RerankBlk(
    spec: Q2RerankBlkSpec,
    x_rot: Tensor,
    wq: Tensor,
    ws: Tensor,
    out_v: Tensor,
    out_i: Tensor,
    out_max_opt: ?Tensor,
    out_sum_opt: ?Tensor,
    top_ids: Tensor,
    top_lps_opt: ?Tensor,
) Error!void {
    if (spec.m_rows == 0 or spec.k_dim < 256 or spec.k_dim % 256 != 0) return error.InvalidShape;
    if (spec.vocab == 0 or spec.vocab > spec.n_tot or spec.num_tgs < MIN_NUM_TGS) return error.InvalidShape;
    if (spec.need_lse) {
        if (spec.topk == 0 or spec.topk > 32 or spec.topk > spec.vocab) return error.InvalidShape;
    } else {
        if (spec.topk != 1) return error.InvalidShape;
    }
    const m: usize = spec.m_rows;
    const k: usize = spec.k_dim;
    const n_tot: usize = spec.n_tot;
    const cand_bytes = m * @as(usize, spec.num_tgs) * graphs.Q2_TOP_K_P1 * 4;
    const ms_bytes = m * @as(usize, spec.num_tgs) * 4;
    const out_ids_bytes = m * (if (spec.need_lse) @as(usize, spec.topk) else 1) * 4;
    if (x_rot.dtype != .float16 and x_rot.dtype != .bfloat16) return error.UnsupportedDtype;
    try checkBuf(x_rot, x_rot.dtype, m * k * 2, 16);
    try checkBuf(wq, .int8, n_tot * k, 16);
    try checkBuf(ws, .float32, (k / 256) * n_tot * 4, 4);
    try checkBuf(out_v, .float32, cand_bytes, 4);
    try checkBuf(out_i, .int32, cand_bytes, 4);
    try checkBuf(top_ids, .int32, out_ids_bytes, 4);
    if (spec.need_lse) {
        const om = out_max_opt orelse return error.InvalidShape;
        const os = out_sum_opt orelse return error.InvalidShape;
        const tl = top_lps_opt orelse return error.InvalidShape;
        try checkBuf(om, .float32, ms_bytes, 4);
        try checkBuf(os, .float32, ms_bytes, 4);
        try checkBuf(tl, .float32, out_ids_bytes, 4);
        const ins = [_]Tensor{ x_rot, wq, ws, out_v, out_i, om, os };
        try checkNoAlias(top_ids, out_ids_bytes, &ins);
        try checkNoAlias(top_ids, out_ids_bytes, &.{tl});
        try checkNoAlias(tl, out_ids_bytes, &ins);
    } else {
        try checkNoAlias(top_ids, out_ids_bytes, &.{ x_rot, wq, ws, out_v, out_i });
    }
}

pub const Q2RerankBlkFcKey = struct {
    vocab: u32,
    num_tgs: u32,
    n_tot: u32,
    k_dim: u32,
    topk: u32,
};

pub fn buildQ2RerankBlkLseFnConstants(key: Q2RerankBlkFcKey) qs.Error!qs.FnConstants {
    const root = graphs.graph_nax_int8_q2_top32_rerank_blk_lse_f16.single;
    comptime {
        const bf16_root = graphs.graph_nax_int8_q2_top32_rerank_blk_lse_bf16.single;
        for ([_][]const u8{ "vocab", "num_tgs", "n_tot", "k_dim", "topk" }) |nm| {
            if (fusion.params.fnConstSlot(root, nm) != fusion.params.fnConstSlot(bf16_root, nm)) {
                @compileError("Q2Top32RerankBlk LSE fn_const_params slot mismatch for " ++ nm);
            }
        }
        if (fusion.params.hasFnConst(graphs.graph_nax_int8_q2_top32_rerank_blk_nolse_k16_f16.single, "vocab")) {
            @compileError("Q2Top32RerankBlk nolse_k16 must stay runtime params");
        }
    }
    var fc: qs.FnConstants = .{};
    try fusion.params.putFnConst(root, "vocab", &fc, key.vocab);
    try fusion.params.putFnConst(root, "num_tgs", &fc, key.num_tgs);
    try fusion.params.putFnConst(root, "n_tot", &fc, key.n_tot);
    try fusion.params.putFnConst(root, "k_dim", &fc, key.k_dim);
    try fusion.params.putFnConst(root, "topk", &fc, key.topk);
    return fc;
}

/// Pre-compiles and caches the model-fixed `(vocab, num_tgs, n_tot, k_dim, topk)`-specialized
/// `Q2Top32RerankBlkCore` LSE Metal pipeline at model load.
pub fn prewarmQ2RerankBlkLseFc(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    x_dtype: qs.DType,
    key: Q2RerankBlkFcKey,
) Error!qs.Pipeline {
    if (dev.vt.kind != .metal) return error.UnsupportedOperation;
    if (key.k_dim < 256 or (key.k_dim % 256) != 0) return error.InvalidShape;
    if (key.vocab == 0 or key.vocab > key.n_tot or key.num_tgs < MIN_NUM_TGS) return error.InvalidShape;
    if (key.topk == 0 or key.topk > 32 or key.topk > key.vocab) return error.InvalidShape;
    const bundle = try q2RerankBlkBundleFor(true, x_dtype);
    const fc = try buildQ2RerankBlkLseFnConstants(key);
    const pso = try cache.getOrCompileBundleFc(dev, bundle, &fc);
    try checkPso(pso, bundle, 256);
    return pso;
}

/// Fail-closed request-path dispatch for prewarmed `Q2Top32RerankBlkCore` LSE rerank.
/// Returns `Error.PipelineNotPrepared` if `prewarmQ2RerankBlkLseFc` was not called at load; never falls back.
pub fn encodeQ2RerankBlkLseFc(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: Q2RerankBlkSpec,
    x_rot: Tensor,
    wq: Tensor,
    ws: Tensor,
    out_v: Tensor,
    out_i: Tensor,
    out_max: Tensor,
    out_sum: Tensor,
    top_ids: Tensor,
    top_lps: Tensor,
) Error!void {
    if (!spec.need_lse) return error.InvalidShape;
    try validateQ2RerankBlk(spec, x_rot, wq, ws, out_v, out_i, out_max, out_sum, top_ids, top_lps);
    const bundle = try q2RerankBlkBundleFor(true, x_rot.dtype);
    const fc = try buildQ2RerankBlkLseFnConstants(.{
        .vocab = spec.vocab,
        .num_tgs = spec.num_tgs,
        .n_tot = spec.n_tot,
        .k_dim = spec.k_dim,
        .topk = spec.topk,
    });
    const pso = try cache.requireBundleFc(dev, bundle, &fc);
    return encodeQ2RerankBlkWithPso(enc, pso, spec, x_rot, wq, ws, out_v, out_i, out_max, out_sum, top_ids, top_lps);
}

pub fn encodeQ2RerankBlkWithPso(
    enc: *qs.Encoder,
    pso: qs.Pipeline,
    spec: Q2RerankBlkSpec,
    x_rot: Tensor,
    wq: Tensor,
    ws: Tensor,
    out_v: Tensor,
    out_i: Tensor,
    out_max_opt: ?Tensor,
    out_sum_opt: ?Tensor,
    top_ids: Tensor,
    top_lps_opt: ?Tensor,
) Error!void {
    try validateQ2RerankBlk(spec, x_rot, wq, ws, out_v, out_i, out_max_opt, out_sum_opt, top_ids, top_lps_opt);
    const p: graphs.Q2RerankBlkParams = .{ .vocab = spec.vocab, .num_tgs = spec.num_tgs, .n_tot = spec.n_tot, .k_dim = spec.k_dim, .topk = spec.topk };
    const bundle = try q2RerankBlkBundleFor(spec.need_lse, x_rot.dtype);
    try checkPso(pso, bundle, 256);
    if (spec.need_lse) {
        const om = out_max_opt.?;
        const os = out_sum_opt.?;
        const tl = top_lps_opt.?;
        const facts: op_contract.Facts(Q2RerankLseArg) = .init(.{ .x_rot = x_rot.facts(), .wq = wq.facts(), .ws = ws.facts(), .out_v = out_v.facts(), .out_i = out_i.facts(), .out_max = om.facts(), .out_sum = os.facts(), .top_ids = top_ids.facts(), .top_lps = tl.facts() });
        const v = try op_contract.validate(&Q2_RERANK_LSE_CONTRACT, .metal, &facts, {});
        const root = graphs.graph_nax_int8_q2_top32_rerank_blk_lse_f16.single;
        try fusion.params.bindSpecialized(root, enc, v.ticket(), pso, &p);
        try enc.setTensorReadOnly(x_rot, comptime bufSlot(root, "x_rot"));
        try enc.setTensorReadOnly(wq, comptime bufSlot(root, "wq"));
        try enc.setTensorReadOnly(ws, comptime bufSlot(root, "ws"));
        try enc.setTensorReadOnly(out_v, comptime bufSlot(root, "out_v"));
        try enc.setTensorReadOnly(out_i, comptime bufSlot(root, "out_i"));
        try enc.setTensorReadOnly(om, comptime bufSlot(root, "out_max"));
        try enc.setTensorReadOnly(os, comptime bufSlot(root, "out_sum"));
        try enc.setTensor(top_ids, comptime bufSlot(root, "top_ids"));
        try enc.setTensor(tl, comptime bufSlot(root, "top_lps"));
        try enc.launchThreadgroups(v.ticket(), .{ 1, spec.m_rows, 1 }, .{ 256, 1, 1 });
    } else {
        const facts: op_contract.Facts(Q2RerankNoLseArg) = .init(.{ .x_rot = x_rot.facts(), .wq = wq.facts(), .ws = ws.facts(), .out_v = out_v.facts(), .out_i = out_i.facts(), .top_ids = top_ids.facts() });
        const v = try op_contract.validate(&Q2_RERANK_NOLSE_CONTRACT, .metal, &facts, {});
        const root = graphs.graph_nax_int8_q2_top32_rerank_blk_nolse_k16_f16.single;
        try enc.bindPipeline(v.ticket(), pso);
        try enc.setTensorReadOnly(x_rot, comptime bufSlot(root, "x_rot"));
        try enc.setTensorReadOnly(wq, comptime bufSlot(root, "wq"));
        try enc.setTensorReadOnly(ws, comptime bufSlot(root, "ws"));
        try enc.setTensorReadOnly(out_v, comptime bufSlot(root, "out_v"));
        try enc.setTensorReadOnly(out_i, comptime bufSlot(root, "out_i"));
        try enc.setTensor(top_ids, comptime bufSlot(root, "top_ids"));
        try enc.setValue(graphs.Q2RerankBlkParams, &p, comptime paramsSlot(root));
        try enc.launchThreadgroups(v.ticket(), .{ 1, spec.m_rows, 1 }, .{ 256, 1, 1 });
    }
}

// ── 4. 2D Trunk HINT4v2 / HINT5v2 / HINT6v2 -> Q2-G64 Quantizer & Pass-2 Rerank ──

pub const HintV2ToQ2Spec = struct {
    format: HintPromptFormat,
    n_rows: u32,
    k_dim: u32,
};

const HintV2ToQ2Arg = enum { wq, w_ms, ws, wq_q2, ws_q2, wb_q2 };
const HINTV2_TO_Q2_CONTRACT = makeContract(HintV2ToQ2Arg, &.{
    gen.nax_int8_hint4v2_to_q2_g64_metal_fn,
    gen.nax_int8_hint5v2_to_q2_g64_metal_fn,
    gen.nax_int8_hint6v2_to_q2_g64_metal_fn,
}, .init(.{
    .wq = roArg(op_contract.DTypeSet.only(.uint8)),
    .w_ms = roArg(op_contract.DTypeSet.only(.uint8)),
    .ws = roArg(op_contract.DTypeSet.only(.float32)),
    .wq_q2 = woArg(.uint8),
    .ws_q2 = woArg(.float16),
    .wb_q2 = woArg(.float16),
}));

fn checkShapeIfRank2(t: Tensor, dim0: usize, dim1: usize) Error!void {
    if (t.ndim == 2) {
        if (t.shape[0] != @as(i32, @intCast(dim0)) or t.shape[1] != @as(i32, @intCast(dim1))) {
            return error.InvalidShape;
        }
    }
}

pub fn validateHintV2ToQ2(
    spec: HintV2ToQ2Spec,
    wq: Tensor,
    w_ms: Tensor,
    ws: Tensor,
    wq_q2: Tensor,
    ws_q2: Tensor,
    wb_q2: Tensor,
) Error!void {
    try hint_fmt.requireServedTrunkDecodeFormat(spec.format);
    const hf = spec.format.facts();
    if (spec.n_rows == 0 or spec.k_dim < 256 or spec.k_dim % 256 != 0) return error.InvalidShape;
    const n: usize = spec.n_rows;
    const k: usize = spec.k_dim;
    const w_row_bytes: usize = spec.format.weightBytesPerRow(spec.k_dim);
    const ms_cols: usize = spec.format.msLastDim(spec.k_dim);
    const w_bytes = n * w_row_bytes;
    const ms_bytes = n * ms_cols;
    const q2_bytes = n * (k / 4);
    const sb_bytes = n * (k / 64) * 2;
    try checkBuf(wq, .uint8, w_bytes, hf.w_align_bytes);
    try checkBuf(w_ms, .uint8, ms_bytes, hf.ms_align_bytes);
    try checkBuf(ws, .float32, (k / 256) * n * 4, 4);
    try checkShapeIfRank2(wq, n, w_row_bytes);
    try checkShapeIfRank2(w_ms, n, ms_cols);
    try checkShapeIfRank2(ws, k / 256, n);
    try checkBuf(wq_q2, .uint8, q2_bytes, 16);
    try checkBuf(ws_q2, .float16, sb_bytes, 2);
    try checkBuf(wb_q2, .float16, sb_bytes, 2);
    try checkNoAlias(wq_q2, q2_bytes, &.{ wq, w_ms, ws, ws_q2, wb_q2 });
    try checkNoAlias(ws_q2, sb_bytes, &.{ wq, w_ms, ws, wq_q2, wb_q2 });
    try checkNoAlias(wb_q2, sb_bytes, &.{ wq, w_ms, ws, wq_q2, ws_q2 });
}

pub fn encodeHintV2ToQ2WithPso(
    enc: *qs.Encoder,
    pso: qs.Pipeline,
    spec: HintV2ToQ2Spec,
    wq: Tensor,
    w_ms: Tensor,
    ws: Tensor,
    wq_q2: Tensor,
    ws_q2: Tensor,
    wb_q2: Tensor,
) Error!void {
    try validateHintV2ToQ2(spec, wq, w_ms, ws, wq_q2, ws_q2, wb_q2);
    const bundle = try hintV2ToQ2BundleFor(spec.format);
    try checkPso(pso, bundle, 256);
    const facts: op_contract.Facts(HintV2ToQ2Arg) = .init(.{
        .wq = wq.facts(),
        .w_ms = w_ms.facts(),
        .ws = ws.facts(),
        .wq_q2 = wq_q2.facts(),
        .ws_q2 = ws_q2.facts(),
        .wb_q2 = wb_q2.facts(),
    });
    const v = try op_contract.validate(&HINTV2_TO_Q2_CONTRACT, .metal, &facts, {});
    const p: graphs.Hint8ToQ2Params = .{ .n_rows = spec.n_rows, .k_dim = spec.k_dim };
    const total_g: u64 = @as(u64, spec.n_rows) * @as(u64, spec.k_dim / 64);
    const gx: u32 = @intCast((total_g + 255) / 256);
    const root = graphs.graph_nax_int8_hint4v2_to_q2_g64.single;
    comptime {
        for ([_]@TypeOf(root){
            graphs.graph_nax_int8_hint5v2_to_q2_g64.single,
            graphs.graph_nax_int8_hint6v2_to_q2_g64.single,
        }) |other| {
            for ([_][]const u8{ "wq", "w_ms", "ws", "wq_q2", "ws_q2", "wb_q2" }) |nm| {
                if (bufSlot(root, nm) != bufSlot(other, nm)) @compileError("HintV2ToQ2 buf slot mismatch: " ++ nm);
            }
            if (paramsSlot(root) != paramsSlot(other)) @compileError("HintV2ToQ2 params slot mismatch");
        }
    }
    try fusion.params.bindSpecialized(root, enc, v.ticket(), pso, &p);
    try enc.setTensorReadOnly(wq, comptime bufSlot(root, "wq"));
    try enc.setTensorReadOnly(w_ms, comptime bufSlot(root, "w_ms"));
    try enc.setTensorReadOnly(ws, comptime bufSlot(root, "ws"));
    try enc.setTensor(wq_q2, comptime bufSlot(root, "wq_q2"));
    try enc.setTensor(ws_q2, comptime bufSlot(root, "ws_q2"));
    try enc.setTensor(wb_q2, comptime bufSlot(root, "wb_q2"));
    try enc.launchThreadgroups(v.ticket(), .{ gx, 1, 1 }, .{ 256, 1, 1 });
}

pub const Q2RerankBlkHintV2Spec = struct {
    format: HintPromptFormat,
    m_rows: u32,
    k_dim: u32,
    n_tot: u32,
    vocab: u32,
    num_tgs: u32,
    topk: u32,
    need_lse: bool,
};

const Q2RerankHintV2LseArg = enum { x_rot, wq, w_ms, ws, out_v, out_i, out_max, out_sum, top_ids, top_lps };
const Q2RerankHintV2NoLseArg = enum { x_rot, wq, w_ms, ws, out_v, out_i, top_ids };

const Q2_RERANK_HINTV2_LSE_CONTRACT = makeContract(Q2RerankHintV2LseArg, &.{
    gen.nax_int8_q2_top32_rerank_blk_hint4v2_lse_f16_metal_fn,
    gen.nax_int8_q2_top32_rerank_blk_hint4v2_lse_bf16_metal_fn,
    gen.nax_int8_q2_top32_rerank_blk_hint5v2_lse_f16_metal_fn,
    gen.nax_int8_q2_top32_rerank_blk_hint5v2_lse_bf16_metal_fn,
    gen.nax_int8_q2_top32_rerank_blk_hint6v2_lse_f16_metal_fn,
    gen.nax_int8_q2_top32_rerank_blk_hint6v2_lse_bf16_metal_fn,
}, .init(.{
    .x_rot = roArg(RERANK_X_DTS),
    .wq = roArg(op_contract.DTypeSet.only(.uint8)),
    .w_ms = roArg(op_contract.DTypeSet.only(.uint8)),
    .ws = roArg(op_contract.DTypeSet.only(.float32)),
    .out_v = roArg(op_contract.DTypeSet.only(.float32)),
    .out_i = roArg(op_contract.DTypeSet.only(.int32)),
    .out_max = roArg(op_contract.DTypeSet.only(.float32)),
    .out_sum = roArg(op_contract.DTypeSet.only(.float32)),
    .top_ids = woArg(.int32),
    .top_lps = woArg(.float32),
}));

const Q2_RERANK_HINTV2_NOLSE_CONTRACT = makeContract(Q2RerankHintV2NoLseArg, &.{
    gen.nax_int8_q2_top32_rerank_blk_hint4v2_nolse_k16_f16_metal_fn,
    gen.nax_int8_q2_top32_rerank_blk_hint4v2_nolse_k16_bf16_metal_fn,
    gen.nax_int8_q2_top32_rerank_blk_hint5v2_nolse_k16_f16_metal_fn,
    gen.nax_int8_q2_top32_rerank_blk_hint5v2_nolse_k16_bf16_metal_fn,
    gen.nax_int8_q2_top32_rerank_blk_hint6v2_nolse_k16_f16_metal_fn,
    gen.nax_int8_q2_top32_rerank_blk_hint6v2_nolse_k16_bf16_metal_fn,
}, .init(.{
    .x_rot = roArg(RERANK_X_DTS),
    .wq = roArg(op_contract.DTypeSet.only(.uint8)),
    .w_ms = roArg(op_contract.DTypeSet.only(.uint8)),
    .ws = roArg(op_contract.DTypeSet.only(.float32)),
    .out_v = roArg(op_contract.DTypeSet.only(.float32)),
    .out_i = roArg(op_contract.DTypeSet.only(.int32)),
    .top_ids = woArg(.int32),
}));

pub fn validateQ2RerankBlkHintV2(
    spec: Q2RerankBlkHintV2Spec,
    x_rot: Tensor,
    wq: Tensor,
    w_ms: Tensor,
    ws: Tensor,
    out_v: Tensor,
    out_i: Tensor,
    out_max_opt: ?Tensor,
    out_sum_opt: ?Tensor,
    top_ids: Tensor,
    top_lps_opt: ?Tensor,
) Error!void {
    try hint_fmt.requireServedTrunkDecodeFormat(spec.format);
    const hf = spec.format.facts();
    if (spec.m_rows == 0 or spec.k_dim < 256 or spec.k_dim % 256 != 0) return error.InvalidShape;
    if (spec.vocab == 0 or spec.vocab > spec.n_tot or spec.num_tgs < MIN_NUM_TGS) return error.InvalidShape;
    if (spec.need_lse) {
        if (spec.topk == 0 or spec.topk > 32 or spec.topk > spec.vocab) return error.InvalidShape;
    } else {
        if (spec.topk != 1) return error.InvalidShape;
    }
    const m: usize = spec.m_rows;
    const k: usize = spec.k_dim;
    const n_tot: usize = spec.n_tot;
    const w_row_bytes: usize = spec.format.weightBytesPerRow(spec.k_dim);
    const ms_cols: usize = spec.format.msLastDim(spec.k_dim);
    const w_bytes = n_tot * w_row_bytes;
    const ms_bytes = n_tot * ms_cols;
    const cand_bytes = m * @as(usize, spec.num_tgs) * graphs.Q2_TOP_K_P1 * 4;
    const ms_lse_bytes = m * @as(usize, spec.num_tgs) * 4;
    const out_ids_bytes = m * (if (spec.need_lse) @as(usize, spec.topk) else 1) * 4;
    if (x_rot.dtype != .float16 and x_rot.dtype != .bfloat16) return error.UnsupportedDtype;
    try checkBuf(x_rot, x_rot.dtype, m * k * 2, 16);
    try checkBuf(wq, .uint8, w_bytes, hf.w_align_bytes);
    try checkBuf(w_ms, .uint8, ms_bytes, hf.ms_align_bytes);
    try checkBuf(ws, .float32, (k / 256) * n_tot * 4, 4);
    try checkShapeIfRank2(wq, n_tot, w_row_bytes);
    try checkShapeIfRank2(w_ms, n_tot, ms_cols);
    try checkShapeIfRank2(ws, k / 256, n_tot);
    try checkBuf(out_v, .float32, cand_bytes, 4);
    try checkBuf(out_i, .int32, cand_bytes, 4);
    try checkBuf(top_ids, .int32, out_ids_bytes, 4);
    if (spec.need_lse) {
        const om = out_max_opt orelse return error.InvalidShape;
        const os = out_sum_opt orelse return error.InvalidShape;
        const tl = top_lps_opt orelse return error.InvalidShape;
        try checkBuf(om, .float32, ms_lse_bytes, 4);
        try checkBuf(os, .float32, ms_lse_bytes, 4);
        try checkBuf(tl, .float32, out_ids_bytes, 4);
        const ins = [_]Tensor{ x_rot, wq, w_ms, ws, out_v, out_i, om, os };
        try checkNoAlias(top_ids, out_ids_bytes, &ins);
        try checkNoAlias(top_ids, out_ids_bytes, &.{tl});
        try checkNoAlias(tl, out_ids_bytes, &ins);
    } else {
        try checkNoAlias(top_ids, out_ids_bytes, &.{ x_rot, wq, w_ms, ws, out_v, out_i });
    }
}

pub fn buildQ2RerankBlkHintV2LseFnConstants(key: Q2RerankBlkFcKey) qs.Error!qs.FnConstants {
    const root = graphs.graph_nax_int8_q2_top32_rerank_blk_hint4v2_lse_f16.single;
    comptime {
        @setEvalBranchQuota(500_000);
        for ([_]@TypeOf(root){
            graphs.graph_nax_int8_q2_top32_rerank_blk_hint4v2_lse_bf16.single,
            graphs.graph_nax_int8_q2_top32_rerank_blk_hint5v2_lse_f16.single,
            graphs.graph_nax_int8_q2_top32_rerank_blk_hint5v2_lse_bf16.single,
            graphs.graph_nax_int8_q2_top32_rerank_blk_hint6v2_lse_f16.single,
            graphs.graph_nax_int8_q2_top32_rerank_blk_hint6v2_lse_bf16.single,
        }) |other| {
            for ([_][]const u8{ "vocab", "num_tgs", "n_tot", "k_dim", "topk" }) |nm| {
                if (fusion.params.fnConstSlot(root, nm) != fusion.params.fnConstSlot(other, nm)) {
                    @compileError("Q2RerankBlkHintV2 LSE fn_const_params slot mismatch for " ++ nm);
                }
            }
        }
    }
    var fc: qs.FnConstants = .{};
    try fusion.params.putFnConst(root, "vocab", &fc, key.vocab);
    try fusion.params.putFnConst(root, "num_tgs", &fc, key.num_tgs);
    try fusion.params.putFnConst(root, "n_tot", &fc, key.n_tot);
    try fusion.params.putFnConst(root, "k_dim", &fc, key.k_dim);
    try fusion.params.putFnConst(root, "topk", &fc, key.topk);
    return fc;
}

pub fn prewarmQ2RerankBlkHintV2LseFc(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    fmt: HintPromptFormat,
    x_dtype: qs.DType,
    key: Q2RerankBlkFcKey,
) Error!qs.Pipeline {
    if (dev.vt.kind != .metal) return error.UnsupportedOperation;
    try hint_fmt.requireServedTrunkDecodeFormat(fmt);
    if (key.k_dim < 256 or (key.k_dim % 256) != 0) return error.InvalidShape;
    if (key.vocab == 0 or key.vocab > key.n_tot or key.num_tgs < MIN_NUM_TGS) return error.InvalidShape;
    if (key.topk == 0 or key.topk > 32 or key.topk > key.vocab) return error.InvalidShape;
    const bundle = try q2RerankBlkHintV2BundleFor(fmt, true, x_dtype);
    const fc = try buildQ2RerankBlkHintV2LseFnConstants(key);
    const pso = try cache.getOrCompileBundleFc(dev, bundle, &fc);
    try checkPso(pso, bundle, 256);
    return pso;
}

pub fn encodeQ2RerankBlkHintV2LseFc(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: Q2RerankBlkHintV2Spec,
    x_rot: Tensor,
    wq: Tensor,
    w_ms: Tensor,
    ws: Tensor,
    out_v: Tensor,
    out_i: Tensor,
    out_max: Tensor,
    out_sum: Tensor,
    top_ids: Tensor,
    top_lps: Tensor,
) Error!void {
    if (!spec.need_lse) return error.InvalidShape;
    try validateQ2RerankBlkHintV2(spec, x_rot, wq, w_ms, ws, out_v, out_i, out_max, out_sum, top_ids, top_lps);
    const bundle = try q2RerankBlkHintV2BundleFor(spec.format, true, x_rot.dtype);
    const fc = try buildQ2RerankBlkHintV2LseFnConstants(.{
        .vocab = spec.vocab,
        .num_tgs = spec.num_tgs,
        .n_tot = spec.n_tot,
        .k_dim = spec.k_dim,
        .topk = spec.topk,
    });
    const pso = try cache.requireBundleFc(dev, bundle, &fc);
    return encodeQ2RerankBlkHintV2WithPso(enc, pso, spec, x_rot, wq, w_ms, ws, out_v, out_i, out_max, out_sum, top_ids, top_lps);
}

pub fn encodeQ2RerankBlkHintV2WithPso(
    enc: *qs.Encoder,
    pso: qs.Pipeline,
    spec: Q2RerankBlkHintV2Spec,
    x_rot: Tensor,
    wq: Tensor,
    w_ms: Tensor,
    ws: Tensor,
    out_v: Tensor,
    out_i: Tensor,
    out_max_opt: ?Tensor,
    out_sum_opt: ?Tensor,
    top_ids: Tensor,
    top_lps_opt: ?Tensor,
) Error!void {
    try validateQ2RerankBlkHintV2(spec, x_rot, wq, w_ms, ws, out_v, out_i, out_max_opt, out_sum_opt, top_ids, top_lps_opt);
    const p: graphs.Q2RerankBlkParams = .{ .vocab = spec.vocab, .num_tgs = spec.num_tgs, .n_tot = spec.n_tot, .k_dim = spec.k_dim, .topk = spec.topk };
    const bundle = try q2RerankBlkHintV2BundleFor(spec.format, spec.need_lse, x_rot.dtype);
    try checkPso(pso, bundle, 256);
    if (spec.need_lse) {
        const om = out_max_opt.?;
        const os = out_sum_opt.?;
        const tl = top_lps_opt.?;
        const facts: op_contract.Facts(Q2RerankHintV2LseArg) = .init(.{
            .x_rot = x_rot.facts(),
            .wq = wq.facts(),
            .w_ms = w_ms.facts(),
            .ws = ws.facts(),
            .out_v = out_v.facts(),
            .out_i = out_i.facts(),
            .out_max = om.facts(),
            .out_sum = os.facts(),
            .top_ids = top_ids.facts(),
            .top_lps = tl.facts(),
        });
        const v = try op_contract.validate(&Q2_RERANK_HINTV2_LSE_CONTRACT, .metal, &facts, {});
        const root = graphs.graph_nax_int8_q2_top32_rerank_blk_hint4v2_lse_f16.single;
        comptime {
            for ([_]@TypeOf(root){
                graphs.graph_nax_int8_q2_top32_rerank_blk_hint4v2_lse_bf16.single,
                graphs.graph_nax_int8_q2_top32_rerank_blk_hint5v2_lse_f16.single,
                graphs.graph_nax_int8_q2_top32_rerank_blk_hint5v2_lse_bf16.single,
                graphs.graph_nax_int8_q2_top32_rerank_blk_hint6v2_lse_f16.single,
                graphs.graph_nax_int8_q2_top32_rerank_blk_hint6v2_lse_bf16.single,
            }) |other| {
                for ([_][]const u8{ "x_rot", "wq", "w_ms", "ws", "out_v", "out_i", "out_max", "out_sum", "top_ids", "top_lps" }) |nm| {
                    if (bufSlot(root, nm) != bufSlot(other, nm)) @compileError("Q2RerankHintV2 LSE buf slot mismatch: " ++ nm);
                }
            }
        }
        try fusion.params.bindSpecialized(root, enc, v.ticket(), pso, &p);
        try enc.setTensorReadOnly(x_rot, comptime bufSlot(root, "x_rot"));
        try enc.setTensorReadOnly(wq, comptime bufSlot(root, "wq"));
        try enc.setTensorReadOnly(w_ms, comptime bufSlot(root, "w_ms"));
        try enc.setTensorReadOnly(ws, comptime bufSlot(root, "ws"));
        try enc.setTensorReadOnly(out_v, comptime bufSlot(root, "out_v"));
        try enc.setTensorReadOnly(out_i, comptime bufSlot(root, "out_i"));
        try enc.setTensorReadOnly(om, comptime bufSlot(root, "out_max"));
        try enc.setTensorReadOnly(os, comptime bufSlot(root, "out_sum"));
        try enc.setTensor(top_ids, comptime bufSlot(root, "top_ids"));
        try enc.setTensor(tl, comptime bufSlot(root, "top_lps"));
        try enc.launchThreadgroups(v.ticket(), .{ 1, spec.m_rows, 1 }, .{ 256, 1, 1 });
    } else {
        const facts: op_contract.Facts(Q2RerankHintV2NoLseArg) = .init(.{
            .x_rot = x_rot.facts(),
            .wq = wq.facts(),
            .w_ms = w_ms.facts(),
            .ws = ws.facts(),
            .out_v = out_v.facts(),
            .out_i = out_i.facts(),
            .top_ids = top_ids.facts(),
        });
        const v = try op_contract.validate(&Q2_RERANK_HINTV2_NOLSE_CONTRACT, .metal, &facts, {});
        const root = graphs.graph_nax_int8_q2_top32_rerank_blk_hint4v2_nolse_k16_f16.single;
        comptime {
            for ([_]@TypeOf(root){
                graphs.graph_nax_int8_q2_top32_rerank_blk_hint4v2_nolse_k16_bf16.single,
                graphs.graph_nax_int8_q2_top32_rerank_blk_hint5v2_nolse_k16_f16.single,
                graphs.graph_nax_int8_q2_top32_rerank_blk_hint5v2_nolse_k16_bf16.single,
                graphs.graph_nax_int8_q2_top32_rerank_blk_hint6v2_nolse_k16_f16.single,
                graphs.graph_nax_int8_q2_top32_rerank_blk_hint6v2_nolse_k16_bf16.single,
            }) |other| {
                for ([_][]const u8{ "x_rot", "wq", "w_ms", "ws", "out_v", "out_i", "top_ids" }) |nm| {
                    if (bufSlot(root, nm) != bufSlot(other, nm)) @compileError("Q2RerankHintV2 NoLSE buf slot mismatch: " ++ nm);
                }
                if (paramsSlot(root) != paramsSlot(other)) @compileError("Q2RerankHintV2 NoLSE params slot mismatch");
            }
        }
        try enc.bindPipeline(v.ticket(), pso);
        try enc.setTensorReadOnly(x_rot, comptime bufSlot(root, "x_rot"));
        try enc.setTensorReadOnly(wq, comptime bufSlot(root, "wq"));
        try enc.setTensorReadOnly(w_ms, comptime bufSlot(root, "w_ms"));
        try enc.setTensorReadOnly(ws, comptime bufSlot(root, "ws"));
        try enc.setTensorReadOnly(out_v, comptime bufSlot(root, "out_v"));
        try enc.setTensorReadOnly(out_i, comptime bufSlot(root, "out_i"));
        try enc.setTensor(top_ids, comptime bufSlot(root, "top_ids"));
        try enc.setValue(graphs.Q2RerankBlkParams, &p, comptime paramsSlot(root));
        try enc.launchThreadgroups(v.ticket(), .{ 1, spec.m_rows, 1 }, .{ 256, 1, 1 });
    }
}

// ── Host Unit Tests ──

fn dummyTensor(buf_id: usize, byte_offset: usize, elems: usize, dtype: qs.DType) Tensor {
    const shape = [_]i32{@intCast(elems)};
    return Tensor.initContiguous(@ptrFromInt(buf_id * 0x10000), byte_offset, null, &shape, dtype) catch unreachable;
}

fn dummyTensor2d(buf_id: usize, byte_offset: usize, d0: usize, d1: usize, dtype: qs.DType) Tensor {
    const shape = [_]i32{ @intCast(d0), @intCast(d1) };
    return Tensor.initContiguous(@ptrFromInt(buf_id * 0x10000), byte_offset, null, &shape, dtype) catch unreachable;
}

test "q2_lm_head: fail-closed domain, alignment, and alias checks" {
    const wq = dummyTensor(1, 0, 512 * 2048, .int8);
    const ws = dummyTensor(2, 0, 8 * 512, .float32);
    const wq_q2 = dummyTensor(3, 0, 512 * 512, .uint8);
    const ws_q2 = dummyTensor(4, 0, 512 * 32, .float16);
    const wb_q2 = dummyTensor(5, 0, 512 * 32, .float16);
    try validateHint8ToQ2(.{ .n_rows = 512, .k_dim = 2048 }, wq, ws, wq_q2, ws_q2, wb_q2);
    try std.testing.expectError(error.InvalidShape, validateHint8ToQ2(.{ .n_rows = 512, .k_dim = 128 }, wq, ws, wq_q2, ws_q2, wb_q2));
    try std.testing.expectError(error.UnalignedBuffer, validateHint8ToQ2(.{ .n_rows = 512, .k_dim = 2048 }, dummyTensor(1, 8, 512 * 2048, .int8), ws, wq_q2, ws_q2, wb_q2));
    try std.testing.expectError(error.AliasedOutput, validateHint8ToQ2(.{ .n_rows = 512, .k_dim = 2048 }, wq, ws, wq_q2, ws_q2, ws_q2));

    try std.testing.expectEqual(@as(u32, 3880), numTgsForNaxSmallM(248320));
    try std.testing.expectEqual(@as(u32, 1940), numTgsForGemv(248320));
    const x_rot = dummyTensor(10, 0, 13 * 2048, .float16);
    const mask = dummyTensor(11, 0, 512, .uint8);
    const out_v = dummyTensor(12, 0, 13 * 8 * 4, .float32);
    const out_i = dummyTensor(13, 0, 13 * 8 * 4, .int32);
    const out_m = dummyTensor(14, 0, 13 * 8, .float32);
    const out_s = dummyTensor(15, 0, 13 * 8, .float32);
    try validateQ2NaxSmallM(.{ .m_rows = 7, .k_dim = 2048, .n_tot = 512, .vocab = 512, .has_mask = true, .need_lse = true }, x_rot, wq_q2, ws_q2, wb_q2, mask, out_v, out_i, out_m, out_s);
    // Exact served domain boundaries: lse1 max_m = 8 (9 refused), lse0 max_m = 12 (13 refused).
    try validateQ2NaxSmallM(.{ .m_rows = 8, .k_dim = 2048, .n_tot = 512, .vocab = 512, .has_mask = true, .need_lse = true }, x_rot, wq_q2, ws_q2, wb_q2, mask, out_v, out_i, out_m, out_s);
    try std.testing.expectError(error.InvalidShape, validateQ2NaxSmallM(.{ .m_rows = 9, .k_dim = 2048, .n_tot = 512, .vocab = 512, .has_mask = true, .need_lse = true }, x_rot, wq_q2, ws_q2, wb_q2, mask, out_v, out_i, out_m, out_s));
    try validateQ2NaxSmallM(.{ .m_rows = 12, .k_dim = 2048, .n_tot = 512, .vocab = 512, .has_mask = true, .need_lse = false }, x_rot, wq_q2, ws_q2, wb_q2, mask, out_v, out_i, null, null);
    try std.testing.expectError(error.InvalidShape, validateQ2NaxSmallM(.{ .m_rows = 13, .k_dim = 2048, .n_tot = 512, .vocab = 512, .has_mask = true, .need_lse = false }, x_rot, wq_q2, ws_q2, wb_q2, mask, out_v, out_i, null, null));
    // Refuse NUM_TGS < 8 (v1 switches TOP_K_P1 from 4 to 32 below 8 TGs)
    try std.testing.expectError(error.InvalidShape, validateQ2NaxSmallM(.{ .m_rows = 7, .k_dim = 2048, .n_tot = 512, .vocab = 448, .has_mask = true, .need_lse = false }, x_rot, wq_q2, ws_q2, wb_q2, mask, out_v, out_i, null, null));
    try std.testing.expectError(error.InvalidShape, validateQ2GemvTop32(.{ .m_rows = 1, .k_dim = 2048, .n_tot = 1024, .vocab = 896, .has_mask = false, .need_lse = false }, x_rot, dummyTensor(3, 0, 1024 * 512, .uint8), dummyTensor(4, 0, 1024 * 32, .float16), dummyTensor(5, 0, 1024 * 32, .float16), mask, out_v, out_i, null, null));
    try validateQ2GemvTop32(.{ .m_rows = 1, .k_dim = 2048, .n_tot = 1024, .vocab = 1024, .has_mask = false, .need_lse = false }, x_rot, dummyTensor(3, 0, 1024 * 512, .uint8), dummyTensor(4, 0, 1024 * 32, .float16), dummyTensor(5, 0, 1024 * 32, .float16), mask, out_v, out_i, null, null);
    try std.testing.expectError(error.InvalidShape, validateQ2NaxSmallM(.{ .m_rows = 17, .k_dim = 2048, .n_tot = 512, .vocab = 512, .has_mask = true, .need_lse = false }, x_rot, wq_q2, ws_q2, wb_q2, mask, out_v, out_i, null, null));
    try std.testing.expectError(error.InvalidShape, validateQ2GemvTop32(.{ .m_rows = 2, .k_dim = 2048, .n_tot = 1024, .vocab = 1024, .has_mask = false, .need_lse = false }, x_rot, dummyTensor(3, 0, 1024 * 512, .uint8), dummyTensor(4, 0, 1024 * 32, .float16), dummyTensor(5, 0, 1024 * 32, .float16), mask, out_v, out_i, null, null));

    const top_ids = dummyTensor(20, 0, 7 * 16, .int32);
    const top_lps = dummyTensor(21, 0, 7 * 16, .float32);
    const x_rot_bf16 = dummyTensor(22, 0, 7 * 2048, .bfloat16);
    // Pass 1 has no BF16 kernel -> must fail closed on BF16 x_rot.
    try std.testing.expectError(error.UnsupportedDtype, validateQ2NaxSmallM(.{ .m_rows = 7, .k_dim = 2048, .n_tot = 512, .vocab = 512, .has_mask = true, .need_lse = false }, x_rot_bf16, wq_q2, ws_q2, wb_q2, mask, out_v, out_i, null, null));
    try std.testing.expectError(error.UnsupportedDtype, validateQ2GemvTop32(.{ .m_rows = 1, .k_dim = 2048, .n_tot = 1024, .vocab = 1024, .has_mask = false, .need_lse = false }, x_rot_bf16, dummyTensor(3, 0, 1024 * 512, .uint8), dummyTensor(4, 0, 1024 * 32, .float16), dummyTensor(5, 0, 1024 * 32, .float16), mask, out_v, out_i, null, null));
    // Pass 2 rerank accepts both F16 and BF16 x_rot.
    try validateQ2RerankBlk(.{ .m_rows = 7, .k_dim = 2048, .n_tot = 512, .vocab = 512, .num_tgs = 8, .topk = 16, .need_lse = true }, x_rot, wq, ws, out_v, out_i, out_m, out_s, top_ids, top_lps);
    try validateQ2RerankBlk(.{ .m_rows = 7, .k_dim = 2048, .n_tot = 512, .vocab = 512, .num_tgs = 8, .topk = 16, .need_lse = true }, x_rot_bf16, wq, ws, out_v, out_i, out_m, out_s, top_ids, top_lps);
    try validateQ2RerankBlk(.{ .m_rows = 7, .k_dim = 2048, .n_tot = 512, .vocab = 512, .num_tgs = 8, .topk = 1, .need_lse = false }, x_rot_bf16, wq, ws, out_v, out_i, null, null, top_ids, null);
    try std.testing.expectError(error.InvalidShape, validateQ2RerankBlk(.{ .m_rows = 7, .k_dim = 2048, .n_tot = 512, .vocab = 512, .num_tgs = 7, .topk = 16, .need_lse = true }, x_rot, wq, ws, out_v, out_i, out_m, out_s, top_ids, top_lps));
    try validateQ2RerankBlk(.{ .m_rows = 7, .k_dim = 2048, .n_tot = 512, .vocab = 512, .num_tgs = 8, .topk = 1, .need_lse = false }, x_rot, wq, ws, out_v, out_i, null, null, top_ids, null);
    try std.testing.expectError(error.InvalidShape, validateQ2RerankBlk(.{ .m_rows = 7, .k_dim = 2048, .n_tot = 512, .vocab = 512, .num_tgs = 8, .topk = 33, .need_lse = true }, x_rot, wq, ws, out_v, out_i, out_m, out_s, top_ids, top_lps));
    try std.testing.expectError(error.InvalidShape, validateQ2RerankBlk(.{ .m_rows = 7, .k_dim = 2048, .n_tot = 512, .vocab = 512, .num_tgs = 8, .topk = 16, .need_lse = false }, x_rot, wq, ws, out_v, out_i, null, null, top_ids, null));

    // 2D trunk HINT4/5/6 Q2 quantizer & rerank contracts + fail-closed refusals.
    try std.testing.expectEqual(@as(usize, 15), allServedHintV2Q2Bundles().len);
    for ([_]HintPromptFormat{ .hint4v2_s16d16, .hint5v2_s16d16, .hint6v2_s16d16 }) |fmt| {
        const w_row_b: usize = fmt.weightBytesPerRow(2048);
        const ms_cols: usize = fmt.msLastDim(2048);
        const wq_hv2 = dummyTensor(31, 0, 512 * w_row_b, .uint8);
        const wms_hv2 = dummyTensor(32, 0, 512 * ms_cols, .uint8);
        try validateHintV2ToQ2(.{ .format = fmt, .n_rows = 512, .k_dim = 2048 }, wq_hv2, wms_hv2, ws, wq_q2, ws_q2, wb_q2);
        try std.testing.expectError(error.UnalignedBuffer, validateHintV2ToQ2(.{ .format = fmt, .n_rows = 512, .k_dim = 2048 }, wq_hv2, dummyTensor(32, 8, 512 * ms_cols, .uint8), ws, wq_q2, ws_q2, wb_q2));
        try std.testing.expectError(error.AliasedOutput, validateHintV2ToQ2(.{ .format = fmt, .n_rows = 512, .k_dim = 2048 }, wq_hv2, wms_hv2, ws, dummyTensor(32, 0, 512 * 512, .uint8), ws_q2, wb_q2));
        try validateQ2RerankBlkHintV2(.{ .format = fmt, .m_rows = 7, .k_dim = 2048, .n_tot = 512, .vocab = 512, .num_tgs = 8, .topk = 16, .need_lse = true }, x_rot, wq_hv2, wms_hv2, ws, out_v, out_i, out_m, out_s, top_ids, top_lps);
        try validateQ2RerankBlkHintV2(.{ .format = fmt, .m_rows = 7, .k_dim = 2048, .n_tot = 512, .vocab = 512, .num_tgs = 8, .topk = 1, .need_lse = false }, x_rot_bf16, wq_hv2, wms_hv2, ws, out_v, out_i, null, null, top_ids, null);
        try std.testing.expectError(error.UnalignedBuffer, validateQ2RerankBlkHintV2(.{ .format = fmt, .m_rows = 7, .k_dim = 2048, .n_tot = 512, .vocab = 512, .num_tgs = 8, .topk = 1, .need_lse = false }, x_rot_bf16, wq_hv2, dummyTensor(32, 8, 512 * ms_cols, .uint8), ws, out_v, out_i, null, null, top_ids, null));
        // Rank-2 `w_ms` must be row-major `[N, K/16]`; transposed `[K/16, N]` (`512 != 128`) fails closed.
        const wq_2d = dummyTensor2d(31, 0, 512, w_row_b, .uint8);
        const wms_rm = dummyTensor2d(32, 0, 512, ms_cols, .uint8);
        const wms_bm = dummyTensor2d(32, 0, ms_cols, 512, .uint8);
        try validateHintV2ToQ2(.{ .format = fmt, .n_rows = 512, .k_dim = 2048 }, wq_2d, wms_rm, ws, wq_q2, ws_q2, wb_q2);
        try std.testing.expectError(error.InvalidShape, validateHintV2ToQ2(.{ .format = fmt, .n_rows = 512, .k_dim = 2048 }, wq_2d, wms_bm, ws, wq_q2, ws_q2, wb_q2));
        try validateQ2RerankBlkHintV2(.{ .format = fmt, .m_rows = 7, .k_dim = 2048, .n_tot = 512, .vocab = 512, .num_tgs = 8, .topk = 1, .need_lse = false }, x_rot_bf16, wq_2d, wms_rm, ws, out_v, out_i, null, null, top_ids, null);
        try std.testing.expectError(error.InvalidShape, validateQ2RerankBlkHintV2(.{ .format = fmt, .m_rows = 7, .k_dim = 2048, .n_tot = 512, .vocab = 512, .num_tgs = 8, .topk = 1, .need_lse = false }, x_rot_bf16, wq_2d, wms_bm, ws, out_v, out_i, null, null, top_ids, null));
    }
    try std.testing.expectError(error.InvalidDType, validateHintV2ToQ2(.{ .format = .hint4l, .n_rows = 512, .k_dim = 2048 }, dummyTensor(31, 0, 512 * 1024, .uint8), dummyTensor(32, 0, 512 * 128, .uint8), ws, wq_q2, ws_q2, wb_q2));
    try std.testing.expectError(error.InvalidDType, validateQ2RerankBlkHintV2(.{ .format = .hint4l, .m_rows = 7, .k_dim = 2048, .n_tot = 512, .vocab = 512, .num_tgs = 8, .topk = 1, .need_lse = false }, x_rot_bf16, dummyTensor(31, 0, 512 * 1024, .uint8), dummyTensor(32, 0, 512 * 128, .uint8), ws, out_v, out_i, null, null, top_ids, null));

    // Wide-M Q2-G64 Pass-1 (`Q2G64WideNaxCore` BN=128, `Q2G64WideNaxM128Bn64Core` BN=64) regime policy & contracts (M=1..1024).
    try std.testing.expectEqual(@as(usize, 4), allWideNaxPass1Bundles().len);
    try std.testing.expectEqual(@as(u32, 1940), numTgsForWideNax(248320));
    try std.testing.expectEqual(@as(u32, 3880), numTgsForWideNaxM128Bn64(248320));
    try std.testing.expectEqual(Q2Pass1Kernel.gemv_bm1, try selectQ2Pass1Kernel(1, 2048, false));
    try std.testing.expectEqual(Q2Pass1Kernel.gemv_bm1, try selectQ2Pass1Kernel(1, 2048, true));
    try std.testing.expectEqual(Q2Pass1Kernel.nax_smallm, try selectQ2Pass1Kernel(1, 4096, false));
    try std.testing.expectEqual(Q2Pass1Kernel.nax_smallm, try selectQ2Pass1Kernel(8, 2048, true));
    try std.testing.expectEqual(Q2Pass1Kernel.wide_nax, try selectQ2Pass1Kernel(9, 2048, true));
    try std.testing.expectEqual(Q2Pass1Kernel.nax_smallm, try selectQ2Pass1Kernel(12, 2048, false));
    try std.testing.expectEqual(Q2Pass1Kernel.wide_nax, try selectQ2Pass1Kernel(13, 2048, false));
    try std.testing.expectEqual(Q2Pass1Kernel.wide_nax, try selectQ2Pass1Kernel(32, 2048, true));
    try std.testing.expectEqual(Q2Pass1Kernel.wide_nax, try selectQ2Pass1Kernel(64, 2048, false));
    try std.testing.expectEqual(Q2Pass1Kernel.wide_nax_m128_bn64, try selectQ2Pass1Kernel(65, 2048, false));
    try std.testing.expectEqual(Q2Pass1Kernel.wide_nax_m128_bn64, try selectQ2Pass1Kernel(1024, 2048, true));
    try std.testing.expectError(error.InvalidShape, selectQ2Pass1Kernel(0, 2048, false));
    try std.testing.expectError(error.InvalidShape, selectQ2Pass1Kernel(1025, 2048, false));

    const w_wq_1024 = dummyTensor(40, 0, 1024 * 512, .uint8);
    const w_ws_1024 = dummyTensor(41, 0, 1024 * 32, .float16);
    const w_wb_1024 = dummyTensor(42, 0, 1024 * 32, .float16);
    const w_mask_1024 = dummyTensor(43, 0, 1024, .uint8);
    const w_x_1024 = dummyTensor(44, 0, 1024 * 2048, .float16);
    const w_ov = dummyTensor(45, 0, 1024 * 16 * 4, .float32);
    const w_oi = dummyTensor(46, 0, 1024 * 16 * 4, .int32);
    const w_om = dummyTensor(47, 0, 1024 * 16, .float32);
    const w_os = dummyTensor(48, 0, 1024 * 16, .float32);
    try validateQ2WideNax(.{ .m_rows = 32, .k_dim = 2048, .n_tot = 1024, .vocab = 1024, .has_mask = true, .need_lse = true }, w_x_1024, w_wq_1024, w_ws_1024, w_wb_1024, w_mask_1024, w_ov, w_oi, w_om, w_os);
    try validateQ2WideNax(.{ .m_rows = 64, .k_dim = 2048, .n_tot = 1024, .vocab = 1024, .has_mask = false, .need_lse = false }, w_x_1024, w_wq_1024, w_ws_1024, w_wb_1024, w_mask_1024, w_ov, w_oi, null, null);
    try std.testing.expectError(error.InvalidShape, validateQ2WideNax(.{ .m_rows = 1025, .k_dim = 2048, .n_tot = 1024, .vocab = 1024, .has_mask = false, .need_lse = false }, dummyTensor(44, 0, 1025 * 2048, .float16), w_wq_1024, w_ws_1024, w_wb_1024, w_mask_1024, w_ov, w_oi, null, null));
    try std.testing.expectError(error.InvalidShape, validateQ2WideNax(.{ .m_rows = 32, .k_dim = 2048, .n_tot = 1024, .vocab = 896, .has_mask = false, .need_lse = false }, w_x_1024, w_wq_1024, w_ws_1024, w_wb_1024, w_mask_1024, w_ov, w_oi, null, null));
    try validateQ2WideNaxM128Bn64(.{ .m_rows = 65, .k_dim = 2048, .n_tot = 1024, .vocab = 1024, .has_mask = true, .need_lse = true }, w_x_1024, w_wq_1024, w_ws_1024, w_wb_1024, w_mask_1024, w_ov, w_oi, w_om, w_os);
    try validateQ2WideNaxM128Bn64(.{ .m_rows = 1024, .k_dim = 2048, .n_tot = 1024, .vocab = 1024, .has_mask = false, .need_lse = false }, w_x_1024, w_wq_1024, w_ws_1024, w_wb_1024, w_mask_1024, w_ov, w_oi, null, null);
    try std.testing.expectError(error.InvalidShape, validateQ2WideNaxM128Bn64(.{ .m_rows = 1025, .k_dim = 2048, .n_tot = 1024, .vocab = 1024, .has_mask = false, .need_lse = false }, dummyTensor(44, 0, 1025 * 2048, .float16), w_wq_1024, w_ws_1024, w_wb_1024, w_mask_1024, w_ov, w_oi, null, null));
    try std.testing.expectError(error.InvalidShape, validateQ2WideNaxM128Bn64(.{ .m_rows = 65, .k_dim = 2048, .n_tot = 1024, .vocab = 448, .has_mask = false, .need_lse = false }, w_x_1024, w_wq_1024, w_ws_1024, w_wb_1024, w_mask_1024, w_ov, w_oi, null, null));
}
