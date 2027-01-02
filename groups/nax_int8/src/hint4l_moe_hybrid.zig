// SPDX-License-Identifier: Apache-2.0
//! Fail-closed OpContract dispatchers & single-owner Domains for Wave 11 Hybrid Hot/Cold
//! BF16 NAX HINT4L-G16 MoE (`17 <= M <= 511`, `E == 256`, `T_HOT = 4`, `total_pairs <= 4088`):
//!   - Cold Stage-1 (`L167`): `nax_int8_hint4l_moe_s1_sorted_out_cold_bf16`
//!     (`HINT4_MOE_MODE == 17`, `H4_COLD_OFFSET=1`, `H4_S1_OUT_SORTED=1`, `K=2048`, `N=1024`, `TG=(32,8,1)`)
//!   - Hot Stage-1 (`L165`):  `nax_int8_hint4l_moe_hot_s1_ws_bf16`
//!     (`HINT4_MOE_MODE == 24`, `BM_STEP=16`, `MAX_MSTEPS=4`, `BN=64`, `BK=64`, `NSG=4`, `SMEM=16384B`, `TG=(128,1,1)`)
//!   - Cold Stage-2 (`L168`): `nax_int8_hint4l_moe_s2_reuse2_sorted_io_cold_bf16`
//!     (`HINT4_MOE_MODE == 17`, `H4_COLD_OFFSET=1`, `H4_S2_REUSE=2`, `H4_S2_OUT_SORTED=1`, `H4_S2_SORTED_X=1`, `K=512`, `N=2048`, `TG=(32,8,1)`)
//!   - Hot Stage-2 (`L166`):  `nax_int8_hint4l_moe_hot_s2_ws_bf16`
//!     (`HINT4_MOE_MODE == 25`, `DIRECT_X`, `w_tg[2]`, `BM_STEP=16`, `MAX_MSTEPS=4`, `BN=64`, `BK=64`, `NSG=4`, `SMEM=16384B`, `TG=(128,1,1)`)
//!
//! Ordering contract (Quicksilver single-CommandBuffer encoder):
//!   1. Caller MUST issue `enc.memoryBarrierBuffers()` between `encodeMoeGroupSmallMHybrid`
//!      (producer of `active_exp`, `exp_off`, `num_active`, `sorted_pair`, `hot_tiles`, `hot_meta`)
//!      and Cold S1 / Hot S1 (and before reading `x_rot` if written earlier in the same encoder).
//!   2. Cold S1 writes sorted rows `[EXP_OFF[num_hot], P)` and Hot S1 writes disjoint sorted rows
//!      `[0, EXP_OFF[num_hot])` of the SAME `y1_sorted [P, 1024]` buffer, with zero dummy `SYNC`
//!      buffer (disjoint outputs allow either serial or concurrent dispatch without an intervening
//!      barrier); caller MUST place `enc.memoryBarrierBuffers()` after both S1 kernels before
//!      `encodeSwigluRot`.
//!   3. Same disjoint-row property holds for Cold S2 + Hot S2 -> `y2_sorted [P, 2048]`, with
//!      `enc.memoryBarrierBuffers()` after `encodeSwigluRot` and after both S2 kernels before
//!      `encodeSumTopkSharedInv`.

const std = @import("std");
const qs = @import("quicksilver");
const fusion = @import("quickgroup_fusion");
const graphs = @import("graphs.zig");
const dispatch = @import("dispatch.zig");
const moe_route_gate = @import("moe_route_gate.zig");
const fusion_gen = @import("turbonax_fusion_generated");

const op_contract = qs.op_contract;

pub const S1_K: u32 = graphs.H4_DECODE_S1_K; // 2048
pub const S1_N: u32 = graphs.H4_DECODE_S1_N; // 1024
pub const S1_TOPK: u32 = graphs.H4_DECODE_S1_TOPK; // 8
pub const S1_NB: u32 = S1_K / 256; // 8
pub const S1_COLD_SGS: u32 = 8;
pub const S1_COLD_N_BLOCKS: u32 = (S1_N + S1_COLD_SGS * 2 - 1) / (S1_COLD_SGS * 2); // 64
pub const S1_HOT_BN: u32 = 64;
pub const S1_HOT_N_TILES: u32 = S1_N / S1_HOT_BN; // 16
pub const HOT_TG_THREADS: u32 = 128; // 4 SGs/TG

pub const S2_K: u32 = graphs.H4_DECODE_S2_INTER; // 512
pub const S2_N: u32 = graphs.H4_DECODE_S2_K_OUT; // 2048
pub const S2_TOPK: u32 = graphs.H4_DECODE_S2_TOPK; // 8
pub const S2_NB: u32 = S2_K / 256; // 2
pub const S2_COLD_SGS: u32 = 8;
pub const S2_COLD_ITERS: u32 = 2;
pub const S2_COLD_N_BLOCKS: u32 = (S2_N + S2_COLD_SGS * (2 * S2_COLD_ITERS) - 1) / (S2_COLD_SGS * (2 * S2_COLD_ITERS)); // 64
pub const S2_HOT_BN: u32 = 64;
pub const S2_HOT_N_TILES: u32 = S2_N / S2_HOT_BN; // 32

pub const HYBRID_MIN_M: u32 = 17; // unified MoE decode (M=1) and verify (M=2..16) serve below 17
pub const HYBRID_MAX_M: u32 = 511; // covers all 17..511 (total_pairs <= 4088 <= ROUTE_HYBRID_MAX_PAIRS)
pub const HYBRID_T_HOT: u32 = graphs.ROUTE_HYBRID_T_HOT; // 4

pub const Hint4lHybridDomain = struct {
    min_m: u32 = HYBRID_MIN_M,
    max_m: u32 = HYBRID_MAX_M,
    min_e: u32 = graphs.SUPPORTED_EXPERTS, // 256 (pinned to match hybridMaxHotTiles)
    max_e: u32 = graphs.SUPPORTED_EXPERTS, // 256
    x_align_bytes: usize = 16,
    ws_align_bytes: usize = 4,
    hot_tiles_align_bytes: usize = 16,
};

pub const HINT4L_HYBRID_DOMAIN: Hint4lHybridDomain = .{};

/// Prompt MoE stage for single-owner regime selection (`selectHintPromptPath`).
pub const HintPromptStage = enum(u8) {
    stage1,
    stage2,
};

/// Single-owner HINT prompt expert execution path across Hybrid (`17..511`),
/// Inline Coop B256 (`S1: 512..5120`, `S2: 512..1004 bm32 / 1005..7168 bm64`), and
/// Large-Prefill Unpack+Direct (`S1: 5121..63488`, `S2: 7169..63488`, capped by `graphs.COOP_B256_MAX_TILES`).
pub const HintPromptPath = enum(u8) {
    hybrid,
    coop_s1_ko32_f2,
    coop_s1_ko64_f1,
    coop_s2_bm32,
    coop_s2_bm64,
    unpack_direct,
};

pub const HintPromptSelectError = op_contract.Error || error{UnservedPromptWidth};

/// Single-owner format facts matching `docs/formats/hint-v2.md` and `tools/quantize/formats/formula_lut.py:141-171` (#301).
/// Consumed by every nax_int8 contract (Unified, Hybrid, Coop, Unpack) and downstream engines (`qwen4`).
pub const HintFormatFacts = struct {
    bits: u8,
    /// Packed code bytes per 256-weight block (`32 * bits`).
    block_bytes: u16,
    /// Micro-scale selector bytes per 256-weight block (`8` for u64 HINT4L, `16` for u8 G16 v2, `20` for u8 G8M5 HINT2v2).
    m_bytes_per_256: u16,
    /// Micro-scale selector tensor element dtype (`.uint64` for HINT4L, `.uint8` for G16 / G8M5 v2).
    ms_dtype: op_contract.DType,
    /// Required byte alignment for packed weights (`w` / `w_q`) in S1 / Hybrid / Coop / Unpack.
    w_align_bytes: usize,
    /// Required byte alignment for packed weights (`w_q`) in Unified S2 (`8` for 4-bit `uint2`, `16` for 2/3/5/6-bit).
    s2_w_align_bytes: usize,
    /// Required byte alignment for micro-scale selectors (`ms` / `w_ms`).
    ms_align_bytes: usize,
    format_name: []const u8,
    layout_name: []const u8,
    /// 2-D trunk layout ID (row-major `[N, K/16]` `m_scales`, block-major `[K/256, N]` `scales`),
    /// matching `tools/quantize/hint_v2.py::trunk_layout_id` (#311); `null` when not a trunk format.
    trunk_layout_name: ?[]const u8,
    /// Kernel identifier tag for 2D trunk pipelines (`"hint4v2"`/`"hint5v2"`/`"hint6v2"`); `null` when not a trunk format.
    trunk_kernel_tag: ?[]const u8,
    packing_name: []const u8,
    table_name: []const u8,
    /// True once unified decode/verify (`M = 1..16`) kernels are served for this width.
    served_expert_decode: bool,
    /// True once prompt routes are proven and served for this width (`error.UnservedPromptWidth`
    /// stays active for any format with `served_expert_prompt = false`).
    served_expert_prompt: bool,
    /// True once 2D trunk decode/verify (`NaxInt8GemvCore`, Q2 LM-head, Unified `SharedDecoder`,
    /// row-major `[N, K/16]` `m_scales`) kernels are served for this width.
    served_trunk_decode: bool,
    /// True once batched-decode RegDirect S1/S2 (`24..128` rows) is cleared by server cell for this width.
    /// Off by default for HINT5v2/HINT6v2/HINT3v2/HINT2v2 until server cells pass.
    served_expert_regdirect: bool,
};

/// Single-owner HINT prompt expert weight format shared across Hybrid (`M = 17..511`),
/// Inline Coop B256, and G16 -> INT8 Unpack prompt expert kernels.
pub const HintPromptFormat = enum(u8) {
    /// HINT4L-G16 (4.375 bpw): 256-entry table, 4-bit packed `u64` selector `[E, N, K/256]`.
    hint4l,
    /// HINT4v2 16s x 16d (4.625 bpw, `b13-d18-abs`): 8-bit `u8` selector `[E, N, K/16]`.
    hint4v2_s16d16,
    /// HINT5v2 16s x 16d (5.625 bpw, `b256-plane`, `b17-d12-abs`): `w [E, N, K*5/8]`, `ms u8 [E, N, K/16]`.
    hint5v2_s16d16,
    /// HINT6v2 16s x 16d (6.625 bpw, `b256-plane`, `b18-d08-abs`): `w [E, N, K*6/8]`, `ms u8 [E, N, K/16]`.
    hint6v2_s16d16,
    /// HINT3v2 16s x 16d (3.625 bpw, `b256-plane`, `b10-d26-abs`): `w [E, N, K*3/8]`, `ms u8 [E, N, K/16]`.
    hint3v2_s16d16,
    /// HINT2v2 G8 4s x 8d (2.750 bpw, `b256-plane`, `b3-d44-abs`): `w [E, N, K/4]`, `ms u8 [E, N, (K/256)*20]`.
    hint2v2_g8m5,

    pub fn facts(self: HintPromptFormat) HintFormatFacts {
        return switch (self) {
            .hint4l => .{
                .bits = 4,
                .block_bytes = 128,
                .m_bytes_per_256 = 8,
                .ms_dtype = .uint64,
                .w_align_bytes = 16,
                .s2_w_align_bytes = 8,
                .ms_align_bytes = 8,
                .format_name = "hint4l-g16",
                .layout_name = "L4G16-H256-B256F",
                .trunk_layout_name = null,
                .trunk_kernel_tag = null,
                .packing_name = "b256-nibble",
                .table_name = "hint4l-g16-lut256",
                .served_expert_decode = true,
                .served_expert_prompt = true,
                .served_trunk_decode = false,
                .served_expert_regdirect = true,
            },
            .hint4v2_s16d16 => .{
                .bits = 4,
                .block_bytes = 128,
                .m_bytes_per_256 = 16,
                .ms_dtype = .uint8,
                .w_align_bytes = 16,
                .s2_w_align_bytes = 8,
                .ms_align_bytes = 16,
                .format_name = "hint4v2-g16-m8",
                .layout_name = "L4G16M8-H256-B256F-V2",
                .trunk_layout_name = "L4G16M8-H256-B256F-RM-V2",
                .trunk_kernel_tag = "hint4v2",
                .packing_name = "b256-plane",
                .table_name = "halfbits-s384-o192-ns16-nd16-b13-d18-abs",
                .served_expert_decode = true,
                .served_expert_prompt = true,
                .served_trunk_decode = true,
                .served_expert_regdirect = true,
            },
            .hint5v2_s16d16 => .{
                .bits = 5,
                .block_bytes = 160,
                .m_bytes_per_256 = 16,
                .ms_dtype = .uint8,
                .w_align_bytes = 16,
                .s2_w_align_bytes = 16,
                .ms_align_bytes = 16,
                .format_name = "hint5v2-g16-m8",
                .layout_name = "L5G16M8-H256-B256F-V2",
                .trunk_layout_name = "L5G16M8-H256-B256F-RM-V2",
                .trunk_kernel_tag = "hint5v2",
                .packing_name = "b256-plane",
                .table_name = "halfbits-w5-s212-o80-ns16-nd16-b17-d12-abs",
                .served_expert_decode = true,
                // Starting prompt borders copy HINT4v2 (not measured yet); short crossover gate locks per-width borders.
                .served_expert_prompt = true,
                .served_trunk_decode = true,
                .served_expert_regdirect = false,
            },
            .hint6v2_s16d16 => .{
                .bits = 6,
                .block_bytes = 192,
                .m_bytes_per_256 = 16,
                .ms_dtype = .uint8,
                .w_align_bytes = 16,
                .s2_w_align_bytes = 16,
                .ms_align_bytes = 16,
                .format_name = "hint6v2-g16-m8",
                .layout_name = "L6G16M8-H256-B256F-V2",
                .trunk_layout_name = "L6G16M8-H256-B256F-RM-V2",
                .trunk_kernel_tag = "hint6v2",
                .packing_name = "b256-plane",
                .table_name = "halfbits-w6-s104-o40-ns16-nd16-b18-d08-abs",
                .served_expert_decode = true,
                // Starting prompt borders copy HINT4v2 (not measured yet); short crossover gate locks per-width borders.
                .served_expert_prompt = true,
                .served_trunk_decode = true,
                .served_expert_regdirect = false,
            },
            .hint3v2_s16d16 => .{
                .bits = 3,
                .block_bytes = 96,
                .m_bytes_per_256 = 16,
                .ms_dtype = .uint8,
                .w_align_bytes = 16,
                .s2_w_align_bytes = 16,
                .ms_align_bytes = 16,
                .format_name = "hint3v2-g16-m8",
                .layout_name = "L3G16M8-H256-B256F-V2",
                .trunk_layout_name = null,
                .trunk_kernel_tag = null,
                .packing_name = "b256-plane",
                .table_name = "halfbits-w3-s672-o320-ns16-nd16-b10-d26-abs",
                .served_expert_decode = true,
                // Starting prompt borders copy HINT4v2 (not measured yet); short crossover gate locks per-width borders.
                .served_expert_prompt = true,
                .served_trunk_decode = false,
                .served_expert_regdirect = false,
            },
            .hint2v2_g8m5 => .{
                .bits = 2,
                .block_bytes = 64,
                .m_bytes_per_256 = 20,
                .ms_dtype = .uint8,
                .w_align_bytes = 16,
                .s2_w_align_bytes = 16,
                .ms_align_bytes = 4,
                .format_name = "hint2v2-g8-m5",
                .layout_name = "L2G8M5-H256-B256F-V2",
                .trunk_layout_name = null,
                .trunk_kernel_tag = null,
                .packing_name = "b256-plane",
                .table_name = "halfbits-w2-s1792-o1536-ns4-nd8-b3-d44-abs",
                .served_expert_decode = true,
                // Starting prompt borders copy HINT4v2 (borders not measured yet); short crossover gate locks per-width borders.
                .served_expert_prompt = true,
                .served_trunk_decode = false,
                .served_expert_regdirect = false,
            },
        };
    }

    pub fn bits(self: HintPromptFormat) u32 {
        return self.facts().bits;
    }

    pub fn isMs8Bit(self: HintPromptFormat) bool {
        return self.facts().ms_dtype == .uint8;
    }

    pub fn msAlignBytes(self: HintPromptFormat) usize {
        return self.facts().ms_align_bytes;
    }

    pub fn wAlignBytes(self: HintPromptFormat) usize {
        return self.facts().w_align_bytes;
    }

    pub fn s2WAlignBytes(self: HintPromptFormat) usize {
        return self.facts().s2_w_align_bytes;
    }

    /// Packed weight bytes per row for `k_dim` (`k_dim % 256 == 0`): `(k_dim / 256) * block_bytes == k_dim * bits / 8`.
    pub fn weightBytesPerRow(self: HintPromptFormat, k_dim: u32) u32 {
        return (k_dim / 256) * @as(u32, self.facts().block_bytes);
    }

    /// Micro-scale selector elements per row for `k_dim` (`k_dim % 256 == 0`), derived directly from `m_bytes_per_256` and `ms_dtype`.
    pub fn msLastDim(self: HintPromptFormat, k_dim: u32) u32 {
        const f = self.facts();
        const elem_bytes: u32 = @intCast(f.ms_dtype.byteSize());
        return (k_dim / 256) * (@as(u32, f.m_bytes_per_256) / elem_bytes);
    }

    /// Transient unpacked INT8 scratch size in bytes for `total_rows * k_dim` weights.
    pub fn unpackScratchBytes(self: HintPromptFormat, total_rows: u64, k_dim: u32) u64 {
        _ = self;
        return total_rows * @as(u64, k_dim);
    }
};

/// Single-owner fail-closed guard for public prompt encoders & `prewarm*`: returns the named
/// refusal `error.UnservedPromptWidth` for any format without a proven prompt route
/// (`!facts.served_expert_prompt`).
pub fn requireServedPromptFactsDispatch(facts: HintFormatFacts) error{UnservedPromptWidth}!void {
    if (!facts.served_expert_prompt) return error.UnservedPromptWidth;
}

pub fn requireServedPromptFormatDispatch(fmt: HintPromptFormat) error{UnservedPromptWidth}!void {
    return requireServedPromptFactsDispatch(fmt.facts());
}

/// Fail-closed backstop inside `op_contract` validators (`op_contract.Error` cannot carry
/// `error.UnservedPromptWidth`; public encoders and `prewarm*` call `requireServedPromptFormatDispatch`
/// first so callers observe `error.UnservedPromptWidth`).
pub fn requireServedPromptFacts(facts: HintFormatFacts) op_contract.Error!void {
    if (!facts.served_expert_prompt) return error.InvalidDType;
}

pub fn requireServedPromptFormat(fmt: HintPromptFormat) op_contract.Error!void {
    return requireServedPromptFacts(fmt.facts());
}

/// Single-owner fail-closed guard for 2D trunk decode/verify contracts & encoders (`NaxInt8GemvCore`,
/// Q2 LM-head, Unified `SharedDecoder`): refuses any format without served trunk decode kernels.
pub fn requireServedTrunkDecodeFormat(fmt: HintPromptFormat) op_contract.Error!void {
    if (!fmt.facts().served_trunk_decode) return error.InvalidDType;
}

pub fn hintFormatFacts(fmt: HintPromptFormat) HintFormatFacts {
    return fmt.facts();
}

/// Single-owner prompt regime picker across Hybrid, Inline Coop B256, and Unpack+Direct.
/// HINT2v2, HINT5v2, and HINT6v2 currently use HINT4v2's borders as starting values (borders not measured yet).
/// Returns `error.UnservedPromptWidth` for formats without a proven prompt route
/// (`!facts.served_expert_prompt`), and `error.InvalidShape` for `m_rows < 17` (`1..16` belongs
/// to `moe_unified`) or `m_rows > graphs.COOP_B256_MAX_M` (`63488`, the exact Direct B256 tile cap).
pub fn selectHintPromptPathForFacts(facts: HintFormatFacts, stage: HintPromptStage, m_rows: u32) HintPromptSelectError!HintPromptPath {
    if (!facts.served_expert_prompt) return error.UnservedPromptWidth;
    if (m_rows < HYBRID_MIN_M or m_rows > graphs.COOP_B256_MAX_M) return error.InvalidShape;
    if (m_rows <= HYBRID_MAX_M) return .hybrid;
    return switch (stage) {
        .stage1 => if (m_rows <= graphs.STAGE1_HINT4L_KO32_MAX_M)
            .coop_s1_ko32_f2
        else if (m_rows <= graphs.STAGE1_HINT4L_MAX_M)
            .coop_s1_ko64_f1
        else
            .unpack_direct,
        .stage2 => if (m_rows <= graphs.STAGE2_HINT4L_BM32_MAX_M)
            .coop_s2_bm32
        else if (m_rows <= graphs.STAGE2_HINT4L_MAX_M)
            .coop_s2_bm64
        else
            .unpack_direct,
    };
}

pub fn selectHintPromptPath(fmt: HintPromptFormat, stage: HintPromptStage, m_rows: u32) HintPromptSelectError!HintPromptPath {
    return selectHintPromptPathForFacts(fmt.facts(), stage, m_rows);
}

/// Single-owner validator for `ms` / `ms_gu` / `ms_dn` dtype, shape, and byte alignment
/// across all HINT prompt formats (`hint4l`, `hint2v2_g8m5`, `hint{3,4,5,6}v2_s16d16`).
pub fn validateHint4Ms(
    msf: op_contract.ArgFacts,
    e_cnt: u32,
    n_dim: u32,
    k_dim: u32,
    fmt: HintPromptFormat,
) op_contract.Error!u64 {
    try requireServedPromptFormat(fmt);
    const f = fmt.facts();
    if (msf.dtype != f.ms_dtype) return error.InvalidDType;
    const want_last: u32 = fmt.msLastDim(k_dim);
    if (try op_contract.checkedPosDimU32(msf.shape[0]) != e_cnt or
        try op_contract.checkedPosDimU32(msf.shape[1]) != n_dim or
        try op_contract.checkedPosDimU32(msf.shape[2]) != want_last)
        return error.InvalidShape;
    if (!op_contract.isByteOffsetAligned(msf, f.ms_align_bytes)) return error.InvalidShape;
    return @as(u64, e_cnt) * n_dim * want_last;
}

pub const COLD_S1_BUNDLE: qs.KernelBundle = .{
    .fn_name_z = fusion_gen.nax_int8_hint4l_moe_s1_sorted_out_cold_bf16_metal_fn,
    .msl_source = fusion_gen.nax_int8_hint4l_moe_s1_sorted_out_cold_bf16_metal_msl,
    .math_mode = fusion_gen.nax_int8_hint4l_moe_s1_sorted_out_cold_bf16_metal_math_mode,
};

pub const COLD_S1_S16D16_BUNDLE: qs.KernelBundle = .{
    .fn_name_z = fusion_gen.nax_int8_hint4v2_s16d16_moe_s1_sorted_out_cold_bf16_metal_fn,
    .msl_source = fusion_gen.nax_int8_hint4v2_s16d16_moe_s1_sorted_out_cold_bf16_metal_msl,
    .math_mode = fusion_gen.nax_int8_hint4v2_s16d16_moe_s1_sorted_out_cold_bf16_metal_math_mode,
};

pub const COLD_S1_HINT2_G8M5_BUNDLE: qs.KernelBundle = .{
    .fn_name_z = fusion_gen.nax_int8_hint2v2_g8m5_moe_s1_sorted_out_cold_bf16_metal_fn,
    .msl_source = fusion_gen.nax_int8_hint2v2_g8m5_moe_s1_sorted_out_cold_bf16_metal_msl,
    .math_mode = fusion_gen.nax_int8_hint2v2_g8m5_moe_s1_sorted_out_cold_bf16_metal_math_mode,
};

pub const COLD_S1_HINT5_S16D16_BUNDLE: qs.KernelBundle = .{
    .fn_name_z = fusion_gen.nax_int8_hint5v2_s16d16_moe_s1_sorted_out_cold_bf16_metal_fn,
    .msl_source = fusion_gen.nax_int8_hint5v2_s16d16_moe_s1_sorted_out_cold_bf16_metal_msl,
    .math_mode = fusion_gen.nax_int8_hint5v2_s16d16_moe_s1_sorted_out_cold_bf16_metal_math_mode,
};

pub const COLD_S1_HINT6_S16D16_BUNDLE: qs.KernelBundle = .{
    .fn_name_z = fusion_gen.nax_int8_hint6v2_s16d16_moe_s1_sorted_out_cold_bf16_metal_fn,
    .msl_source = fusion_gen.nax_int8_hint6v2_s16d16_moe_s1_sorted_out_cold_bf16_metal_msl,
    .math_mode = fusion_gen.nax_int8_hint6v2_s16d16_moe_s1_sorted_out_cold_bf16_metal_math_mode,
};

pub const COLD_S1_HINT3_S16D16_BUNDLE: qs.KernelBundle = .{
    .fn_name_z = fusion_gen.nax_int8_hint3v2_s16d16_moe_s1_sorted_out_cold_bf16_metal_fn,
    .msl_source = fusion_gen.nax_int8_hint3v2_s16d16_moe_s1_sorted_out_cold_bf16_metal_msl,
    .math_mode = fusion_gen.nax_int8_hint3v2_s16d16_moe_s1_sorted_out_cold_bf16_metal_math_mode,
};

pub const HOT_S1_BUNDLE: qs.KernelBundle = .{
    .fn_name_z = fusion_gen.nax_int8_hint4l_moe_hot_s1_ws_bf16_metal_fn,
    .msl_source = fusion_gen.nax_int8_hint4l_moe_hot_s1_ws_bf16_metal_msl,
    .math_mode = fusion_gen.nax_int8_hint4l_moe_hot_s1_ws_bf16_metal_math_mode,
};

pub const HOT_S1_S16D16_BUNDLE: qs.KernelBundle = .{
    .fn_name_z = fusion_gen.nax_int8_hint4v2_s16d16_moe_hot_s1_ws_bf16_metal_fn,
    .msl_source = fusion_gen.nax_int8_hint4v2_s16d16_moe_hot_s1_ws_bf16_metal_msl,
    .math_mode = fusion_gen.nax_int8_hint4v2_s16d16_moe_hot_s1_ws_bf16_metal_math_mode,
};

pub const HOT_S1_HINT2_G8M5_BUNDLE: qs.KernelBundle = .{
    .fn_name_z = fusion_gen.nax_int8_hint2v2_g8m5_moe_hot_s1_ws_bf16_metal_fn,
    .msl_source = fusion_gen.nax_int8_hint2v2_g8m5_moe_hot_s1_ws_bf16_metal_msl,
    .math_mode = fusion_gen.nax_int8_hint2v2_g8m5_moe_hot_s1_ws_bf16_metal_math_mode,
};

pub const HOT_S1_HINT5_S16D16_BUNDLE: qs.KernelBundle = .{
    .fn_name_z = fusion_gen.nax_int8_hint5v2_s16d16_moe_hot_s1_ws_bf16_metal_fn,
    .msl_source = fusion_gen.nax_int8_hint5v2_s16d16_moe_hot_s1_ws_bf16_metal_msl,
    .math_mode = fusion_gen.nax_int8_hint5v2_s16d16_moe_hot_s1_ws_bf16_metal_math_mode,
};

pub const HOT_S1_HINT6_S16D16_BUNDLE: qs.KernelBundle = .{
    .fn_name_z = fusion_gen.nax_int8_hint6v2_s16d16_moe_hot_s1_ws_bf16_metal_fn,
    .msl_source = fusion_gen.nax_int8_hint6v2_s16d16_moe_hot_s1_ws_bf16_metal_msl,
    .math_mode = fusion_gen.nax_int8_hint6v2_s16d16_moe_hot_s1_ws_bf16_metal_math_mode,
};

pub const HOT_S1_HINT3_S16D16_BUNDLE: qs.KernelBundle = .{
    .fn_name_z = fusion_gen.nax_int8_hint3v2_s16d16_moe_hot_s1_ws_bf16_metal_fn,
    .msl_source = fusion_gen.nax_int8_hint3v2_s16d16_moe_hot_s1_ws_bf16_metal_msl,
    .math_mode = fusion_gen.nax_int8_hint3v2_s16d16_moe_hot_s1_ws_bf16_metal_math_mode,
};

pub const COLD_S2_BUNDLE: qs.KernelBundle = .{
    .fn_name_z = fusion_gen.nax_int8_hint4l_moe_s2_reuse2_sorted_io_cold_bf16_metal_fn,
    .msl_source = fusion_gen.nax_int8_hint4l_moe_s2_reuse2_sorted_io_cold_bf16_metal_msl,
    .math_mode = fusion_gen.nax_int8_hint4l_moe_s2_reuse2_sorted_io_cold_bf16_metal_math_mode,
};

pub const COLD_S2_S16D16_BUNDLE: qs.KernelBundle = .{
    .fn_name_z = fusion_gen.nax_int8_hint4v2_s16d16_moe_s2_reuse2_sorted_io_cold_bf16_metal_fn,
    .msl_source = fusion_gen.nax_int8_hint4v2_s16d16_moe_s2_reuse2_sorted_io_cold_bf16_metal_msl,
    .math_mode = fusion_gen.nax_int8_hint4v2_s16d16_moe_s2_reuse2_sorted_io_cold_bf16_metal_math_mode,
};

pub const COLD_S2_HINT2_G8M5_BUNDLE: qs.KernelBundle = .{
    .fn_name_z = fusion_gen.nax_int8_hint2v2_g8m5_moe_s2_reuse2_sorted_io_cold_bf16_metal_fn,
    .msl_source = fusion_gen.nax_int8_hint2v2_g8m5_moe_s2_reuse2_sorted_io_cold_bf16_metal_msl,
    .math_mode = fusion_gen.nax_int8_hint2v2_g8m5_moe_s2_reuse2_sorted_io_cold_bf16_metal_math_mode,
};

pub const COLD_S2_HINT5_S16D16_BUNDLE: qs.KernelBundle = .{
    .fn_name_z = fusion_gen.nax_int8_hint5v2_s16d16_moe_s2_reuse2_sorted_io_cold_bf16_metal_fn,
    .msl_source = fusion_gen.nax_int8_hint5v2_s16d16_moe_s2_reuse2_sorted_io_cold_bf16_metal_msl,
    .math_mode = fusion_gen.nax_int8_hint5v2_s16d16_moe_s2_reuse2_sorted_io_cold_bf16_metal_math_mode,
};

pub const COLD_S2_HINT6_S16D16_BUNDLE: qs.KernelBundle = .{
    .fn_name_z = fusion_gen.nax_int8_hint6v2_s16d16_moe_s2_reuse2_sorted_io_cold_bf16_metal_fn,
    .msl_source = fusion_gen.nax_int8_hint6v2_s16d16_moe_s2_reuse2_sorted_io_cold_bf16_metal_msl,
    .math_mode = fusion_gen.nax_int8_hint6v2_s16d16_moe_s2_reuse2_sorted_io_cold_bf16_metal_math_mode,
};

pub const COLD_S2_HINT3_S16D16_BUNDLE: qs.KernelBundle = .{
    .fn_name_z = fusion_gen.nax_int8_hint3v2_s16d16_moe_s2_reuse2_sorted_io_cold_bf16_metal_fn,
    .msl_source = fusion_gen.nax_int8_hint3v2_s16d16_moe_s2_reuse2_sorted_io_cold_bf16_metal_msl,
    .math_mode = fusion_gen.nax_int8_hint3v2_s16d16_moe_s2_reuse2_sorted_io_cold_bf16_metal_math_mode,
};

pub const HOT_S2_BUNDLE: qs.KernelBundle = .{
    .fn_name_z = fusion_gen.nax_int8_hint4l_moe_hot_s2_ws_bf16_metal_fn,
    .msl_source = fusion_gen.nax_int8_hint4l_moe_hot_s2_ws_bf16_metal_msl,
    .math_mode = fusion_gen.nax_int8_hint4l_moe_hot_s2_ws_bf16_metal_math_mode,
};

pub const HOT_S2_S16D16_BUNDLE: qs.KernelBundle = .{
    .fn_name_z = fusion_gen.nax_int8_hint4v2_s16d16_moe_hot_s2_ws_bf16_metal_fn,
    .msl_source = fusion_gen.nax_int8_hint4v2_s16d16_moe_hot_s2_ws_bf16_metal_msl,
    .math_mode = fusion_gen.nax_int8_hint4v2_s16d16_moe_hot_s2_ws_bf16_metal_math_mode,
};

pub const HOT_S2_HINT2_G8M5_BUNDLE: qs.KernelBundle = .{
    .fn_name_z = fusion_gen.nax_int8_hint2v2_g8m5_moe_hot_s2_ws_bf16_metal_fn,
    .msl_source = fusion_gen.nax_int8_hint2v2_g8m5_moe_hot_s2_ws_bf16_metal_msl,
    .math_mode = fusion_gen.nax_int8_hint2v2_g8m5_moe_hot_s2_ws_bf16_metal_math_mode,
};

pub const HOT_S2_HINT5_S16D16_BUNDLE: qs.KernelBundle = .{
    .fn_name_z = fusion_gen.nax_int8_hint5v2_s16d16_moe_hot_s2_ws_bf16_metal_fn,
    .msl_source = fusion_gen.nax_int8_hint5v2_s16d16_moe_hot_s2_ws_bf16_metal_msl,
    .math_mode = fusion_gen.nax_int8_hint5v2_s16d16_moe_hot_s2_ws_bf16_metal_math_mode,
};

pub const HOT_S2_HINT6_S16D16_BUNDLE: qs.KernelBundle = .{
    .fn_name_z = fusion_gen.nax_int8_hint6v2_s16d16_moe_hot_s2_ws_bf16_metal_fn,
    .msl_source = fusion_gen.nax_int8_hint6v2_s16d16_moe_hot_s2_ws_bf16_metal_msl,
    .math_mode = fusion_gen.nax_int8_hint6v2_s16d16_moe_hot_s2_ws_bf16_metal_math_mode,
};

pub const HOT_S2_HINT3_S16D16_BUNDLE: qs.KernelBundle = .{
    .fn_name_z = fusion_gen.nax_int8_hint3v2_s16d16_moe_hot_s2_ws_bf16_metal_fn,
    .msl_source = fusion_gen.nax_int8_hint3v2_s16d16_moe_hot_s2_ws_bf16_metal_msl,
    .math_mode = fusion_gen.nax_int8_hint3v2_s16d16_moe_hot_s2_ws_bf16_metal_math_mode,
};

pub fn coldS1Bundle(fmt: HintPromptFormat) qs.KernelBundle {
    return switch (fmt) {
        .hint4l => COLD_S1_BUNDLE,
        .hint2v2_g8m5 => COLD_S1_HINT2_G8M5_BUNDLE,
        .hint4v2_s16d16 => COLD_S1_S16D16_BUNDLE,
        .hint5v2_s16d16 => COLD_S1_HINT5_S16D16_BUNDLE,
        .hint6v2_s16d16 => COLD_S1_HINT6_S16D16_BUNDLE,
        .hint3v2_s16d16 => COLD_S1_HINT3_S16D16_BUNDLE,
    };
}

pub fn hotS1Bundle(fmt: HintPromptFormat) qs.KernelBundle {
    return switch (fmt) {
        .hint4l => HOT_S1_BUNDLE,
        .hint2v2_g8m5 => HOT_S1_HINT2_G8M5_BUNDLE,
        .hint4v2_s16d16 => HOT_S1_S16D16_BUNDLE,
        .hint5v2_s16d16 => HOT_S1_HINT5_S16D16_BUNDLE,
        .hint6v2_s16d16 => HOT_S1_HINT6_S16D16_BUNDLE,
        .hint3v2_s16d16 => HOT_S1_HINT3_S16D16_BUNDLE,
    };
}

pub fn coldS2Bundle(fmt: HintPromptFormat) qs.KernelBundle {
    return switch (fmt) {
        .hint4l => COLD_S2_BUNDLE,
        .hint2v2_g8m5 => COLD_S2_HINT2_G8M5_BUNDLE,
        .hint4v2_s16d16 => COLD_S2_S16D16_BUNDLE,
        .hint5v2_s16d16 => COLD_S2_HINT5_S16D16_BUNDLE,
        .hint6v2_s16d16 => COLD_S2_HINT6_S16D16_BUNDLE,
        .hint3v2_s16d16 => COLD_S2_HINT3_S16D16_BUNDLE,
    };
}

pub fn hotS2Bundle(fmt: HintPromptFormat) qs.KernelBundle {
    return switch (fmt) {
        .hint4l => HOT_S2_BUNDLE,
        .hint2v2_g8m5 => HOT_S2_HINT2_G8M5_BUNDLE,
        .hint4v2_s16d16 => HOT_S2_S16D16_BUNDLE,
        .hint5v2_s16d16 => HOT_S2_HINT5_S16D16_BUNDLE,
        .hint6v2_s16d16 => HOT_S2_HINT6_S16D16_BUNDLE,
        .hint3v2_s16d16 => HOT_S2_HINT3_S16D16_BUNDLE,
    };
}

/// The kernel names of one hybrid stage for every format, taken from the switch that picks the
/// bundle, so a contract cannot miss the kernel of a format that the switch knows.
fn stageKernelNames(comptime bundleOf: fn (HintPromptFormat) qs.KernelBundle) []const [:0]const u8 {
    const names = comptime blk: {
        const fmts = std.enums.values(HintPromptFormat);
        var out: [fmts.len][:0]const u8 = undefined;
        for (fmts, &out) |fmt, *name| name.* = bundleOf(fmt).fn_name_z;
        break :blk out;
    };
    return &names;
}

/// All 4 hybrid prompt bundles (`ColdS1`, `HotS1`, `ColdS2`, `HotS2`) for one format.
pub fn hybridPromptBundles(fmt: HintPromptFormat) [4]qs.KernelBundle {
    return .{
        coldS1Bundle(fmt),
        hotS1Bundle(fmt),
        coldS2Bundle(fmt),
        hotS2Bundle(fmt),
    };
}

/// Prewarm all 4 hybrid prompt PSOs for `fmt` at load (`rt_jit == 0`).
pub fn prewarmHybridPrompt(dev: qs.Device, cache: *qs.PipelineCache, fmt: HintPromptFormat) dispatch.DispatchError!void {
    if (dev.vt.kind != .metal) return error.UnsupportedOperation;
    try requireServedPromptFormatDispatch(fmt);
    for (hybridPromptBundles(fmt)) |b| {
        _ = try cache.getOrCompileBundle(dev, b);
    }
}

fn graphNameFromBundle(bundle: qs.KernelBundle) []const u8 {
    const raw: []const u8 = bundle.fn_name_z;
    return if (std.mem.startsWith(u8, raw, "qs_fus__")) raw[8..] else if (std.mem.startsWith(u8, raw, "qs_")) raw[3..] else raw;
}

fn assertHybridSlotsMatch(
    comptime r0: fusion.tree.Root,
    comptime r1: fusion.tree.Root,
    comptime names: []const []const u8,
) void {
    assertZeroParams(r0);
    assertZeroParams(r1);
    inline for (names) |nm| {
        if (bufSlot(r1, nm) != bufSlot(r0, nm)) {
            @compileError("hybrid format buffer slot mismatch: " ++ nm);
        }
    }
}

fn bufSlot(comptime root: fusion.tree.Root, comptime name: []const u8) u32 {
    const abi = comptime blk: {
        @setEvalBranchQuota(200_000);
        break :blk fusion.params.deriveRootAbiLayout(root, .metal);
    };
    inline for (abi.buffers) |buf| {
        if (std.mem.eql(u8, buf.name, name)) return buf.index;
    }
    @compileError("missing buffer slot: " ++ name);
}

fn assertZeroParams(comptime root: fusion.tree.Root) void {
    const abi = comptime blk: {
        @setEvalBranchQuota(200_000);
        break :blk fusion.params.deriveRootAbiLayout(root, .metal);
    };
    if (abi.hasParamsBinding()) @compileError("expected zero scalar params on Wave 11 Hybrid HINT4L MoE graph");
}

fn roArg(comptime rank: op_contract.Rank, comptime dtypes: op_contract.DTypeSet) op_contract.ArgContract(dispatch.Route) {
    return .{
        .role = .buffer_ro,
        .required = true,
        .rank = rank,
        .dtypes = dtypes,
        .dtype_as = null,
        .layout = .init(.{ .metal = .row_contiguous }),
        .extent = .exact,
        .in_place_with = null,
    };
}

fn woArg(comptime rank: op_contract.Rank, comptime dtypes: op_contract.DTypeSet) op_contract.ArgContract(dispatch.Route) {
    return .{
        .role = .buffer_wo,
        .required = true,
        .rank = rank,
        .dtypes = dtypes,
        .dtype_as = null,
        .layout = .init(.{ .metal = .row_contiguous }),
        .extent = .exact,
        .in_place_with = null,
    };
}

const DT_BF16 = op_contract.DTypeSet.only(.bfloat16);
const DT_U8 = op_contract.DTypeSet.only(.uint8);
const DT_U32 = op_contract.DTypeSet.only(.uint32);
const DT_U64_OR_U8 = op_contract.DTypeSet.fromSlice(&.{ .uint64, .uint8 });
const DT_F32 = op_contract.DTypeSet.only(.float32);

// ── 1. Cold Stage-1 (`MODE 17`, `H4_COLD_OFFSET=1`, `H4_S1_OUT_SORTED=1`) ────

pub const Hint4lColdS1Spec = struct {
    /// `[M, 2048]` bf16, 16B aligned.
    x_rot: qs.Tensor,
    /// `[E, 1024, 1024]` u8, 16B aligned.
    w: qs.Tensor,
    /// `[E, 1024, 8]` u64 (8B aligned, HINT4L) or `[E, 1024, 128]` u8 (16B aligned, HINT4v2).
    ms: qs.Tensor,
    /// `[E, 1024, 8]` f32, 4B aligned.
    ws: qs.Tensor,
    /// `[max_u]` u32 (`max_u == min(M * 8, E)`).
    active_exp: qs.Tensor,
    /// `[max_u + 1]` u32.
    exp_off: qs.Tensor,
    /// `[1]` u32.
    num_active: qs.Tensor,
    /// `[M * 8]` u32.
    sorted_pair: qs.Tensor,
    /// `[2]` u32 (`hot_meta[0] = num_hot`, `hot_meta[1] = num_ht`).
    hot_meta: qs.Tensor,
    /// `[M * 8, 1024]` bf16 (sorted rows `[EXP_OFF[num_hot]..P)` written).
    y: qs.Tensor,
    format: HintPromptFormat = .hint4l,
};

pub const Hint4lColdS1Arg = enum(u8) { x_rot, w, ms, ws, active_exp, exp_off, num_active, sorted_pair, hot_meta, y };

pub const Hint4lColdDims = struct {
    m_tok: u32,
    e_cnt: u32,
    total_pairs: u32,
    max_u: u32,
};

fn validateHint4lColdS1Dims(
    facts: *const op_contract.Facts(Hint4lColdS1Arg),
    fmt: HintPromptFormat,
) op_contract.Error!op_contract.Need(Hint4lColdS1Arg, Hint4lColdDims) {
    const dom = HINT4L_HYBRID_DOMAIN;
    const xf = facts.get(.x_rot) orelse return error.InvalidShape;
    const wf = facts.get(.w) orelse return error.InvalidShape;
    const msf = facts.get(.ms) orelse return error.InvalidShape;
    const wsf = facts.get(.ws) orelse return error.InvalidShape;
    const aef = facts.get(.active_exp) orelse return error.InvalidShape;
    const eof = facts.get(.exp_off) orelse return error.InvalidShape;
    const naf = facts.get(.num_active) orelse return error.InvalidShape;
    const spf = facts.get(.sorted_pair) orelse return error.InvalidShape;
    const hmf = facts.get(.hot_meta) orelse return error.InvalidShape;
    const yf = facts.get(.y) orelse return error.InvalidShape;

    const m = try op_contract.checkedPosDimU32(xf.shape[0]);
    if (m < dom.min_m or m > dom.max_m) return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(xf.shape[1]) != S1_K) return error.InvalidShape;

    const e_cnt = try op_contract.checkedPosDimU32(wf.shape[0]);
    if (e_cnt < dom.min_e or e_cnt > dom.max_e) return error.InvalidShape;
    const w_row_bytes: u32 = fmt.weightBytesPerRow(S1_K);
    if (try op_contract.checkedPosDimU32(wf.shape[1]) != S1_N or
        try op_contract.checkedPosDimU32(wf.shape[2]) != w_row_bytes)
        return error.InvalidShape;
    const ms_elems = try validateHint4Ms(msf, e_cnt, S1_N, S1_K, fmt);
    if (try op_contract.checkedPosDimU32(wsf.shape[0]) != e_cnt or
        try op_contract.checkedPosDimU32(wsf.shape[1]) != S1_N or
        try op_contract.checkedPosDimU32(wsf.shape[2]) != S1_NB)
        return error.InvalidShape;

    const total_pairs: u32 = m * S1_TOPK;
    const max_u: u32 = @min(total_pairs, e_cnt);
    if (try op_contract.checkedPosDimU32(aef.shape[0]) != max_u) return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(eof.shape[0]) != max_u + 1) return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(naf.shape[0]) != 1) return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(spf.shape[0]) != total_pairs) return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(hmf.shape[0]) != 2) return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(yf.shape[0]) != total_pairs or
        try op_contract.checkedPosDimU32(yf.shape[1]) != S1_N)
        return error.InvalidShape;

    if (!op_contract.isByteOffsetAligned(xf, dom.x_align_bytes)) return error.InvalidShape;
    if (!op_contract.isByteOffsetAligned(wf, fmt.wAlignBytes())) return error.InvalidShape;
    if (!op_contract.isByteOffsetAligned(wsf, dom.ws_align_bytes)) return error.InvalidShape;

    return .{
        .dims = .{ .m_tok = m, .e_cnt = e_cnt, .total_pairs = total_pairs, .max_u = max_u },
        .elems = .init(.{
            .x_rot = @as(u64, m) * S1_K,
            .w = @as(u64, e_cnt) * S1_N * w_row_bytes,
            .ms = ms_elems,
            .ws = @as(u64, e_cnt) * S1_N * S1_NB,
            .active_exp = max_u,
            .exp_off = max_u + 1,
            .num_active = 1,
            .sorted_pair = total_pairs,
            .hot_meta = 2,
            .y = @as(u64, total_pairs) * S1_N,
        }),
    };
}

pub const HINT4L_COLD_S1_CONTRACT: op_contract.OpContract(Hint4lColdS1Arg, dispatch.Route, HintPromptFormat, Hint4lColdDims) = .{
    .args = .init(.{
        .x_rot = roArg(op_contract.Rank.exact(2), DT_BF16),
        .w = roArg(op_contract.Rank.exact(3), DT_U8),
        .ms = roArg(op_contract.Rank.exact(3), DT_U64_OR_U8),
        .ws = roArg(op_contract.Rank.exact(3), DT_F32),
        .active_exp = roArg(op_contract.Rank.exact(1), DT_U32),
        .exp_off = roArg(op_contract.Rank.exact(1), DT_U32),
        .num_active = roArg(op_contract.Rank.exact(1), DT_U32),
        .sorted_pair = roArg(op_contract.Rank.exact(1), DT_U32),
        .hot_meta = roArg(op_contract.Rank.exact(1), DT_U32),
        .y = woArg(op_contract.Rank.exact(2), DT_BF16),
    }),
    .kernels = .init(.{ .metal = stageKernelNames(coldS1Bundle) }),
    .dims = validateHint4lColdS1Dims,
};

pub fn encodeHint4lMoeColdS1WithPso(
    enc: *qs.Encoder,
    pso: qs.Pipeline,
    spec: Hint4lColdS1Spec,
) dispatch.DispatchError!dispatch.DispatchResult {
    try requireServedPromptFormatDispatch(spec.format);
    const facts: op_contract.Facts(Hint4lColdS1Arg) = .init(.{
        .x_rot = spec.x_rot.facts(),
        .w = spec.w.facts(),
        .ms = spec.ms.facts(),
        .ws = spec.ws.facts(),
        .active_exp = spec.active_exp.facts(),
        .exp_off = spec.exp_off.facts(),
        .num_active = spec.num_active.facts(),
        .sorted_pair = spec.sorted_pair.facts(),
        .hot_meta = spec.hot_meta.facts(),
        .y = spec.y.facts(),
    });
    const v = try op_contract.validate(&HINT4L_COLD_S1_CONTRACT, .metal, &facts, spec.format);
    const bundle = coldS1Bundle(spec.format);
    if (pso.kernel_id != op_contract.kernelId(bundle.fn_name_z)) return error.UnvalidatedDispatch;
    if (pso.simd_width != 32) return error.OccupancyFloorFailed;
    if (pso.max_tg_threads < 32 * S1_COLD_SGS) return error.OccupancyFloorFailed;

    const root = graphs.graph_nax_int8_hint4l_moe_s1_sorted_out_cold_bf16.single;
    comptime {
        const names = &.{ "x_rot", "w", "ms", "ws", "active_exp", "exp_off", "num_active", "sorted_pair", "hot_meta", "y" };
        assertHybridSlotsMatch(root, graphs.graph_nax_int8_hint4v2_s16d16_moe_s1_sorted_out_cold_bf16.single, names);
        assertHybridSlotsMatch(root, graphs.graph_nax_int8_hint2v2_g8m5_moe_s1_sorted_out_cold_bf16.single, names);
        assertHybridSlotsMatch(root, graphs.graph_nax_int8_hint5v2_s16d16_moe_s1_sorted_out_cold_bf16.single, names);
        assertHybridSlotsMatch(root, graphs.graph_nax_int8_hint6v2_s16d16_moe_s1_sorted_out_cold_bf16.single, names);
        assertHybridSlotsMatch(root, graphs.graph_nax_int8_hint3v2_s16d16_moe_s1_sorted_out_cold_bf16.single, names);
    }

    try enc.bindPipeline(v.ticket(), pso);
    try enc.setTensorReadOnly(spec.x_rot, comptime bufSlot(root, "x_rot"));
    try enc.setTensorReadOnly(spec.w, comptime bufSlot(root, "w"));
    try enc.setTensorReadOnly(spec.ms, comptime bufSlot(root, "ms"));
    try enc.setTensorReadOnly(spec.ws, comptime bufSlot(root, "ws"));
    try enc.setTensorReadOnly(spec.active_exp, comptime bufSlot(root, "active_exp"));
    try enc.setTensorReadOnly(spec.exp_off, comptime bufSlot(root, "exp_off"));
    try enc.setTensorReadOnly(spec.num_active, comptime bufSlot(root, "num_active"));
    try enc.setTensorReadOnly(spec.sorted_pair, comptime bufSlot(root, "sorted_pair"));
    try enc.setTensorReadOnly(spec.hot_meta, comptime bufSlot(root, "hot_meta"));
    try enc.setTensor(spec.y, comptime bufSlot(root, "y"));

    const grid: [3]u32 = .{ 1, S1_COLD_N_BLOCKS, v.dims.max_u };
    const tg: [3]u32 = .{ 32, S1_COLD_SGS, 1 };
    try enc.launchThreadgroups(v.ticket(), grid, tg);
    return .{
        .graph_name = graphNameFromBundle(bundle),
        .grid = grid,
        .tg = tg,
        .metrics = .{
            .max_total_threads_per_threadgroup = pso.max_tg_threads,
            .thread_execution_width = pso.simd_width,
            .static_tg_memory_bytes = 0,
        },
    };
}

pub fn encodeHint4lMoeColdS1(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: Hint4lColdS1Spec,
) dispatch.DispatchError!dispatch.DispatchResult {
    try requireServedPromptFormatDispatch(spec.format);
    const pso = try cache.getOrCompileBundle(dev, coldS1Bundle(spec.format));
    return encodeHint4lMoeColdS1WithPso(enc, pso, spec);
}

// ── 2. Hot Stage-1 (`MODE 24`, BF16 NAX WS, SMEM = 16,384 B) ────────────────

pub const Hint4lHotS1Spec = struct {
    /// `[M, 2048]` bf16, 16B aligned.
    x_rot: qs.Tensor,
    /// `[E, 1024, 1024]` u8, 16B aligned.
    w: qs.Tensor,
    /// `[E, 1024, 8]` u64 (8B aligned, HINT4L) or `[E, 1024, 128]` u8 (16B aligned, HINT4v2).
    ms: qs.Tensor,
    /// `[E, 1024, 8]` f32, 4B aligned.
    ws: qs.Tensor,
    /// `[max_hot_tiles, 4]` u32, 16B aligned.
    hot_tiles: qs.Tensor,
    /// `[2]` u32 (`hot_meta[0] = num_hot`, `hot_meta[1] = num_ht`).
    hot_meta: qs.Tensor,
    /// `[M * 8]` u32.
    sorted_pair: qs.Tensor,
    /// `[M * 8, 1024]` bf16 (disjoint sorted rows `[0..EXP_OFF[num_hot])` written).
    y: qs.Tensor,
    format: HintPromptFormat = .hint4l,
};

pub const Hint4lHotS1Arg = enum(u8) { x_rot, w, ms, ws, hot_tiles, hot_meta, sorted_pair, y };

pub const Hint4lHotDims = struct {
    m_tok: u32,
    e_cnt: u32,
    total_pairs: u32,
    max_hot_tiles: u32,
};

fn validateHint4lHotS1Dims(
    facts: *const op_contract.Facts(Hint4lHotS1Arg),
    fmt: HintPromptFormat,
) op_contract.Error!op_contract.Need(Hint4lHotS1Arg, Hint4lHotDims) {
    const dom = HINT4L_HYBRID_DOMAIN;
    const xf = facts.get(.x_rot) orelse return error.InvalidShape;
    const wf = facts.get(.w) orelse return error.InvalidShape;
    const msf = facts.get(.ms) orelse return error.InvalidShape;
    const wsf = facts.get(.ws) orelse return error.InvalidShape;
    const htf = facts.get(.hot_tiles) orelse return error.InvalidShape;
    const hmf = facts.get(.hot_meta) orelse return error.InvalidShape;
    const spf = facts.get(.sorted_pair) orelse return error.InvalidShape;
    const yf = facts.get(.y) orelse return error.InvalidShape;

    const m = try op_contract.checkedPosDimU32(xf.shape[0]);
    if (m < dom.min_m or m > dom.max_m) return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(xf.shape[1]) != S1_K) return error.InvalidShape;

    const e_cnt = try op_contract.checkedPosDimU32(wf.shape[0]);
    if (e_cnt < dom.min_e or e_cnt > dom.max_e) return error.InvalidShape;
    const w_row_bytes: u32 = fmt.weightBytesPerRow(S1_K);
    if (try op_contract.checkedPosDimU32(wf.shape[1]) != S1_N or
        try op_contract.checkedPosDimU32(wf.shape[2]) != w_row_bytes)
        return error.InvalidShape;
    const ms_elems = try validateHint4Ms(msf, e_cnt, S1_N, S1_K, fmt);
    if (try op_contract.checkedPosDimU32(wsf.shape[0]) != e_cnt or
        try op_contract.checkedPosDimU32(wsf.shape[1]) != S1_N or
        try op_contract.checkedPosDimU32(wsf.shape[2]) != S1_NB)
        return error.InvalidShape;

    const total_pairs: u32 = m * S1_TOPK;
    const max_ht: u32 = moe_route_gate.hybridMaxHotTiles(total_pairs);
    if (try op_contract.checkedPosDimU32(htf.shape[0]) != max_ht or
        try op_contract.checkedPosDimU32(htf.shape[1]) != 4)
        return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(hmf.shape[0]) != 2) return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(spf.shape[0]) != total_pairs) return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(yf.shape[0]) != total_pairs or
        try op_contract.checkedPosDimU32(yf.shape[1]) != S1_N)
        return error.InvalidShape;

    if (!op_contract.isByteOffsetAligned(xf, dom.x_align_bytes)) return error.InvalidShape;
    if (!op_contract.isByteOffsetAligned(wf, fmt.wAlignBytes())) return error.InvalidShape;
    if (!op_contract.isByteOffsetAligned(wsf, dom.ws_align_bytes)) return error.InvalidShape;
    if (!op_contract.isByteOffsetAligned(htf, dom.hot_tiles_align_bytes)) return error.InvalidShape;
    if (!op_contract.isByteOffsetAligned(yf, 16)) return error.InvalidShape;

    return .{
        .dims = .{ .m_tok = m, .e_cnt = e_cnt, .total_pairs = total_pairs, .max_hot_tiles = max_ht },
        .elems = .init(.{
            .x_rot = @as(u64, m) * S1_K,
            .w = @as(u64, e_cnt) * S1_N * w_row_bytes,
            .ms = ms_elems,
            .ws = @as(u64, e_cnt) * S1_N * S1_NB,
            .hot_tiles = @as(u64, max_ht) * 4,
            .hot_meta = 2,
            .sorted_pair = total_pairs,
            .y = @as(u64, total_pairs) * S1_N,
        }),
    };
}

pub const HINT4L_HOT_S1_CONTRACT: op_contract.OpContract(Hint4lHotS1Arg, dispatch.Route, HintPromptFormat, Hint4lHotDims) = .{
    .args = .init(.{
        .x_rot = roArg(op_contract.Rank.exact(2), DT_BF16),
        .w = roArg(op_contract.Rank.exact(3), DT_U8),
        .ms = roArg(op_contract.Rank.exact(3), DT_U64_OR_U8),
        .ws = roArg(op_contract.Rank.exact(3), DT_F32),
        .hot_tiles = roArg(op_contract.Rank.exact(2), DT_U32),
        .hot_meta = roArg(op_contract.Rank.exact(1), DT_U32),
        .sorted_pair = roArg(op_contract.Rank.exact(1), DT_U32),
        .y = woArg(op_contract.Rank.exact(2), DT_BF16),
    }),
    .kernels = .init(.{ .metal = stageKernelNames(hotS1Bundle) }),
    .dims = validateHint4lHotS1Dims,
};

pub fn encodeHint4lMoeHotS1WithPso(
    enc: *qs.Encoder,
    pso: qs.Pipeline,
    spec: Hint4lHotS1Spec,
) dispatch.DispatchError!dispatch.DispatchResult {
    try requireServedPromptFormatDispatch(spec.format);
    const facts: op_contract.Facts(Hint4lHotS1Arg) = .init(.{
        .x_rot = spec.x_rot.facts(),
        .w = spec.w.facts(),
        .ms = spec.ms.facts(),
        .ws = spec.ws.facts(),
        .hot_tiles = spec.hot_tiles.facts(),
        .hot_meta = spec.hot_meta.facts(),
        .sorted_pair = spec.sorted_pair.facts(),
        .y = spec.y.facts(),
    });
    const v = try op_contract.validate(&HINT4L_HOT_S1_CONTRACT, .metal, &facts, spec.format);
    const bundle = hotS1Bundle(spec.format);
    if (pso.kernel_id != op_contract.kernelId(bundle.fn_name_z)) return error.UnvalidatedDispatch;
    if (pso.simd_width != 32) return error.OccupancyFloorFailed;
    if (pso.max_tg_threads < HOT_TG_THREADS) return error.OccupancyFloorFailed;

    const root = graphs.graph_nax_int8_hint4l_moe_hot_s1_ws_bf16.single;
    comptime {
        const names = &.{ "x_rot", "w", "ms", "ws", "hot_tiles", "hot_meta", "sorted_pair", "y" };
        assertHybridSlotsMatch(root, graphs.graph_nax_int8_hint4v2_s16d16_moe_hot_s1_ws_bf16.single, names);
        assertHybridSlotsMatch(root, graphs.graph_nax_int8_hint2v2_g8m5_moe_hot_s1_ws_bf16.single, names);
        assertHybridSlotsMatch(root, graphs.graph_nax_int8_hint5v2_s16d16_moe_hot_s1_ws_bf16.single, names);
        assertHybridSlotsMatch(root, graphs.graph_nax_int8_hint6v2_s16d16_moe_hot_s1_ws_bf16.single, names);
        assertHybridSlotsMatch(root, graphs.graph_nax_int8_hint3v2_s16d16_moe_hot_s1_ws_bf16.single, names);
    }

    try enc.bindPipeline(v.ticket(), pso);
    try enc.setTensorReadOnly(spec.x_rot, comptime bufSlot(root, "x_rot"));
    try enc.setTensorReadOnly(spec.w, comptime bufSlot(root, "w"));
    try enc.setTensorReadOnly(spec.ms, comptime bufSlot(root, "ms"));
    try enc.setTensorReadOnly(spec.ws, comptime bufSlot(root, "ws"));
    try enc.setTensorReadOnly(spec.hot_tiles, comptime bufSlot(root, "hot_tiles"));
    try enc.setTensorReadOnly(spec.hot_meta, comptime bufSlot(root, "hot_meta"));
    try enc.setTensorReadOnly(spec.sorted_pair, comptime bufSlot(root, "sorted_pair"));
    try enc.setTensor(spec.y, comptime bufSlot(root, "y"));

    const grid: [3]u32 = .{ S1_HOT_N_TILES, v.dims.max_hot_tiles, 1 };
    const tg: [3]u32 = .{ HOT_TG_THREADS, 1, 1 };
    try enc.launchThreadgroups(v.ticket(), grid, tg);
    return .{
        .graph_name = graphNameFromBundle(bundle),
        .grid = grid,
        .tg = tg,
        .metrics = .{
            .max_total_threads_per_threadgroup = pso.max_tg_threads,
            .thread_execution_width = pso.simd_width,
            .static_tg_memory_bytes = graphs.H4_HOT_WS_SMEM_BYTES,
        },
    };
}

pub fn encodeHint4lMoeHotS1(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: Hint4lHotS1Spec,
) dispatch.DispatchError!dispatch.DispatchResult {
    try requireServedPromptFormatDispatch(spec.format);
    const pso = try cache.getOrCompileBundle(dev, hotS1Bundle(spec.format));
    return encodeHint4lMoeHotS1WithPso(enc, pso, spec);
}

// ── 3. Cold Stage-2 (`MODE 17`, `H4_COLD_OFFSET=1`, `H4_S2_REUSE=2`, sorted I/O) ─

pub const Hint4lColdS2Spec = struct {
    /// `[M * 8, 512]` bf16 (sorted order), 16B aligned.
    x_rot: qs.Tensor,
    /// `[E, 2048, 256]` u8, 16B aligned.
    w: qs.Tensor,
    /// `[E, 2048, 2]` u64 (8B aligned, HINT4L) or `[E, 2048, 32]` u8 (16B aligned, HINT4v2).
    ms: qs.Tensor,
    /// `[E, 2048, 2]` f32, 4B aligned.
    ws: qs.Tensor,
    /// `[max_u]` u32.
    active_exp: qs.Tensor,
    /// `[max_u + 1]` u32.
    exp_off: qs.Tensor,
    /// `[1]` u32.
    num_active: qs.Tensor,
    /// `[M * 8]` u32.
    sorted_pair: qs.Tensor,
    /// `[M * 8]` or `[M, 8]` bf16.
    scores: qs.Tensor,
    /// `[2]` u32.
    hot_meta: qs.Tensor,
    /// `[M * 8, 2048]` bf16 (sorted rows `[EXP_OFF[num_hot]..P)` written).
    y: qs.Tensor,
    format: HintPromptFormat = .hint4l,
};

pub const Hint4lColdS2Arg = enum(u8) { x_rot, w, ms, ws, active_exp, exp_off, num_active, sorted_pair, scores, hot_meta, y };

fn validateHint4lColdS2Dims(
    facts: *const op_contract.Facts(Hint4lColdS2Arg),
    fmt: HintPromptFormat,
) op_contract.Error!op_contract.Need(Hint4lColdS2Arg, Hint4lColdDims) {
    const dom = HINT4L_HYBRID_DOMAIN;
    const xf = facts.get(.x_rot) orelse return error.InvalidShape;
    const wf = facts.get(.w) orelse return error.InvalidShape;
    const msf = facts.get(.ms) orelse return error.InvalidShape;
    const wsf = facts.get(.ws) orelse return error.InvalidShape;
    const aef = facts.get(.active_exp) orelse return error.InvalidShape;
    const eof = facts.get(.exp_off) orelse return error.InvalidShape;
    const naf = facts.get(.num_active) orelse return error.InvalidShape;
    const spf = facts.get(.sorted_pair) orelse return error.InvalidShape;
    const scf = facts.get(.scores) orelse return error.InvalidShape;
    const hmf = facts.get(.hot_meta) orelse return error.InvalidShape;
    const yf = facts.get(.y) orelse return error.InvalidShape;

    const total_pairs = try op_contract.checkedPosDimU32(xf.shape[0]);
    if ((total_pairs % S2_TOPK) != 0) return error.InvalidShape;
    const m = total_pairs / S2_TOPK;
    if (m < dom.min_m or m > dom.max_m) return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(xf.shape[1]) != S2_K) return error.InvalidShape;

    const e_cnt = try op_contract.checkedPosDimU32(wf.shape[0]);
    if (e_cnt < dom.min_e or e_cnt > dom.max_e) return error.InvalidShape;
    const w_row_bytes: u32 = fmt.weightBytesPerRow(S2_K);
    if (try op_contract.checkedPosDimU32(wf.shape[1]) != S2_N or
        try op_contract.checkedPosDimU32(wf.shape[2]) != w_row_bytes)
        return error.InvalidShape;
    const ms_elems = try validateHint4Ms(msf, e_cnt, S2_N, S2_K, fmt);
    if (try op_contract.checkedPosDimU32(wsf.shape[0]) != e_cnt or
        try op_contract.checkedPosDimU32(wsf.shape[1]) != S2_N or
        try op_contract.checkedPosDimU32(wsf.shape[2]) != S2_NB)
        return error.InvalidShape;

    const max_u: u32 = @min(total_pairs, e_cnt);
    if (try op_contract.checkedPosDimU32(aef.shape[0]) != max_u) return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(eof.shape[0]) != max_u + 1) return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(naf.shape[0]) != 1) return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(spf.shape[0]) != total_pairs) return error.InvalidShape;
    if (scf.ndim == 1) {
        if (try op_contract.checkedPosDimU32(scf.shape[0]) != total_pairs) return error.InvalidShape;
    } else {
        if (try op_contract.checkedPosDimU32(scf.shape[0]) != m or
            try op_contract.checkedPosDimU32(scf.shape[1]) != S2_TOPK)
            return error.InvalidShape;
    }
    if (try op_contract.checkedPosDimU32(hmf.shape[0]) != 2) return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(yf.shape[0]) != total_pairs or
        try op_contract.checkedPosDimU32(yf.shape[1]) != S2_N)
        return error.InvalidShape;

    if (!op_contract.isByteOffsetAligned(xf, dom.x_align_bytes)) return error.InvalidShape;
    if (!op_contract.isByteOffsetAligned(wf, fmt.wAlignBytes())) return error.InvalidShape;
    if (!op_contract.isByteOffsetAligned(wsf, dom.ws_align_bytes)) return error.InvalidShape;
    if (!op_contract.isByteOffsetAligned(yf, 4)) return error.InvalidShape;

    return .{
        .dims = .{ .m_tok = m, .e_cnt = e_cnt, .total_pairs = total_pairs, .max_u = max_u },
        .elems = .init(.{
            .x_rot = @as(u64, total_pairs) * S2_K,
            .w = @as(u64, e_cnt) * S2_N * w_row_bytes,
            .ms = ms_elems,
            .ws = @as(u64, e_cnt) * S2_N * S2_NB,
            .active_exp = max_u,
            .exp_off = max_u + 1,
            .num_active = 1,
            .sorted_pair = total_pairs,
            .scores = total_pairs,
            .hot_meta = 2,
            .y = @as(u64, total_pairs) * S2_N,
        }),
    };
}

pub const HINT4L_COLD_S2_CONTRACT: op_contract.OpContract(Hint4lColdS2Arg, dispatch.Route, HintPromptFormat, Hint4lColdDims) = .{
    .args = .init(.{
        .x_rot = roArg(op_contract.Rank.exact(2), DT_BF16),
        .w = roArg(op_contract.Rank.exact(3), DT_U8),
        .ms = roArg(op_contract.Rank.exact(3), DT_U64_OR_U8),
        .ws = roArg(op_contract.Rank.exact(3), DT_F32),
        .active_exp = roArg(op_contract.Rank.exact(1), DT_U32),
        .exp_off = roArg(op_contract.Rank.exact(1), DT_U32),
        .num_active = roArg(op_contract.Rank.exact(1), DT_U32),
        .sorted_pair = roArg(op_contract.Rank.exact(1), DT_U32),
        .scores = roArg(op_contract.Rank.range(1, 2), DT_BF16),
        .hot_meta = roArg(op_contract.Rank.exact(1), DT_U32),
        .y = woArg(op_contract.Rank.exact(2), DT_BF16),
    }),
    .kernels = .init(.{ .metal = stageKernelNames(coldS2Bundle) }),
    .dims = validateHint4lColdS2Dims,
};

pub fn encodeHint4lMoeColdS2WithPso(
    enc: *qs.Encoder,
    pso: qs.Pipeline,
    spec: Hint4lColdS2Spec,
) dispatch.DispatchError!dispatch.DispatchResult {
    try requireServedPromptFormatDispatch(spec.format);
    const facts: op_contract.Facts(Hint4lColdS2Arg) = .init(.{
        .x_rot = spec.x_rot.facts(),
        .w = spec.w.facts(),
        .ms = spec.ms.facts(),
        .ws = spec.ws.facts(),
        .active_exp = spec.active_exp.facts(),
        .exp_off = spec.exp_off.facts(),
        .num_active = spec.num_active.facts(),
        .sorted_pair = spec.sorted_pair.facts(),
        .scores = spec.scores.facts(),
        .hot_meta = spec.hot_meta.facts(),
        .y = spec.y.facts(),
    });
    const v = try op_contract.validate(&HINT4L_COLD_S2_CONTRACT, .metal, &facts, spec.format);
    const bundle = coldS2Bundle(spec.format);
    if (pso.kernel_id != op_contract.kernelId(bundle.fn_name_z)) return error.UnvalidatedDispatch;
    if (pso.simd_width != 32) return error.OccupancyFloorFailed;
    if (pso.max_tg_threads < 32 * S2_COLD_SGS) return error.OccupancyFloorFailed;

    const root = graphs.graph_nax_int8_hint4l_moe_s2_reuse2_sorted_io_cold_bf16.single;
    comptime {
        const names = &.{ "x_rot", "w", "ms", "ws", "active_exp", "exp_off", "num_active", "sorted_pair", "scores", "hot_meta", "y" };
        assertHybridSlotsMatch(root, graphs.graph_nax_int8_hint4v2_s16d16_moe_s2_reuse2_sorted_io_cold_bf16.single, names);
        assertHybridSlotsMatch(root, graphs.graph_nax_int8_hint2v2_g8m5_moe_s2_reuse2_sorted_io_cold_bf16.single, names);
        assertHybridSlotsMatch(root, graphs.graph_nax_int8_hint5v2_s16d16_moe_s2_reuse2_sorted_io_cold_bf16.single, names);
        assertHybridSlotsMatch(root, graphs.graph_nax_int8_hint6v2_s16d16_moe_s2_reuse2_sorted_io_cold_bf16.single, names);
        assertHybridSlotsMatch(root, graphs.graph_nax_int8_hint3v2_s16d16_moe_s2_reuse2_sorted_io_cold_bf16.single, names);
    }

    try enc.bindPipeline(v.ticket(), pso);
    try enc.setTensorReadOnly(spec.x_rot, comptime bufSlot(root, "x_rot"));
    try enc.setTensorReadOnly(spec.w, comptime bufSlot(root, "w"));
    try enc.setTensorReadOnly(spec.ms, comptime bufSlot(root, "ms"));
    try enc.setTensorReadOnly(spec.ws, comptime bufSlot(root, "ws"));
    try enc.setTensorReadOnly(spec.active_exp, comptime bufSlot(root, "active_exp"));
    try enc.setTensorReadOnly(spec.exp_off, comptime bufSlot(root, "exp_off"));
    try enc.setTensorReadOnly(spec.num_active, comptime bufSlot(root, "num_active"));
    try enc.setTensorReadOnly(spec.sorted_pair, comptime bufSlot(root, "sorted_pair"));
    try enc.setTensorReadOnly(spec.scores, comptime bufSlot(root, "scores"));
    try enc.setTensorReadOnly(spec.hot_meta, comptime bufSlot(root, "hot_meta"));
    try enc.setTensor(spec.y, comptime bufSlot(root, "y"));

    const grid: [3]u32 = .{ 1, S2_COLD_N_BLOCKS, v.dims.max_u };
    const tg: [3]u32 = .{ 32, S2_COLD_SGS, 1 };
    try enc.launchThreadgroups(v.ticket(), grid, tg);
    return .{
        .graph_name = graphNameFromBundle(bundle),
        .grid = grid,
        .tg = tg,
        .metrics = .{
            .max_total_threads_per_threadgroup = pso.max_tg_threads,
            .thread_execution_width = pso.simd_width,
            .static_tg_memory_bytes = 0,
        },
    };
}

pub fn encodeHint4lMoeColdS2(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: Hint4lColdS2Spec,
) dispatch.DispatchError!dispatch.DispatchResult {
    try requireServedPromptFormatDispatch(spec.format);
    const pso = try cache.getOrCompileBundle(dev, coldS2Bundle(spec.format));
    return encodeHint4lMoeColdS2WithPso(enc, pso, spec);
}

// ── 4. Hot Stage-2 (`MODE 25`, DIRECT_X + double-buffered W, SMEM = 16,384 B) ─

pub const Hint4lHotS2Spec = struct {
    /// `[M * 8, 512]` bf16 (sorted order), 16B aligned.
    act_rot: qs.Tensor,
    /// `[E, 2048, 256]` u8, 16B aligned.
    w: qs.Tensor,
    /// `[E, 2048, 2]` u64 (8B aligned, HINT4L) or `[E, 2048, 32]` u8 (16B aligned, HINT4v2).
    ms: qs.Tensor,
    /// `[E, 2048, 2]` f32, 4B aligned.
    ws: qs.Tensor,
    /// `[max_hot_tiles, 4]` u32, 16B aligned.
    hot_tiles: qs.Tensor,
    /// `[2]` u32.
    hot_meta: qs.Tensor,
    /// `[M * 8]` u32.
    sorted_pair: qs.Tensor,
    /// `[M * 8]` or `[M, 8]` bf16.
    scores: qs.Tensor,
    /// `[M * 8, 2048]` bf16 (disjoint sorted rows `[0..EXP_OFF[num_hot])` written).
    y: qs.Tensor,
    format: HintPromptFormat = .hint4l,
};

pub const Hint4lHotS2Arg = enum(u8) { act_rot, w, ms, ws, hot_tiles, hot_meta, sorted_pair, scores, y };

fn validateHint4lHotS2Dims(
    facts: *const op_contract.Facts(Hint4lHotS2Arg),
    fmt: HintPromptFormat,
) op_contract.Error!op_contract.Need(Hint4lHotS2Arg, Hint4lHotDims) {
    const dom = HINT4L_HYBRID_DOMAIN;
    const xf = facts.get(.act_rot) orelse return error.InvalidShape;
    const wf = facts.get(.w) orelse return error.InvalidShape;
    const msf = facts.get(.ms) orelse return error.InvalidShape;
    const wsf = facts.get(.ws) orelse return error.InvalidShape;
    const htf = facts.get(.hot_tiles) orelse return error.InvalidShape;
    const hmf = facts.get(.hot_meta) orelse return error.InvalidShape;
    const spf = facts.get(.sorted_pair) orelse return error.InvalidShape;
    const scf = facts.get(.scores) orelse return error.InvalidShape;
    const yf = facts.get(.y) orelse return error.InvalidShape;

    const total_pairs = try op_contract.checkedPosDimU32(xf.shape[0]);
    if ((total_pairs % S2_TOPK) != 0) return error.InvalidShape;
    const m = total_pairs / S2_TOPK;
    if (m < dom.min_m or m > dom.max_m) return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(xf.shape[1]) != S2_K) return error.InvalidShape;

    const e_cnt = try op_contract.checkedPosDimU32(wf.shape[0]);
    if (e_cnt < dom.min_e or e_cnt > dom.max_e) return error.InvalidShape;
    const w_row_bytes: u32 = fmt.weightBytesPerRow(S2_K);
    if (try op_contract.checkedPosDimU32(wf.shape[1]) != S2_N or
        try op_contract.checkedPosDimU32(wf.shape[2]) != w_row_bytes)
        return error.InvalidShape;
    const ms_elems = try validateHint4Ms(msf, e_cnt, S2_N, S2_K, fmt);
    if (try op_contract.checkedPosDimU32(wsf.shape[0]) != e_cnt or
        try op_contract.checkedPosDimU32(wsf.shape[1]) != S2_N or
        try op_contract.checkedPosDimU32(wsf.shape[2]) != S2_NB)
        return error.InvalidShape;

    const max_ht: u32 = moe_route_gate.hybridMaxHotTiles(total_pairs);
    if (try op_contract.checkedPosDimU32(htf.shape[0]) != max_ht or
        try op_contract.checkedPosDimU32(htf.shape[1]) != 4)
        return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(hmf.shape[0]) != 2) return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(spf.shape[0]) != total_pairs) return error.InvalidShape;
    if (scf.ndim == 1) {
        if (try op_contract.checkedPosDimU32(scf.shape[0]) != total_pairs) return error.InvalidShape;
    } else {
        if (try op_contract.checkedPosDimU32(scf.shape[0]) != m or
            try op_contract.checkedPosDimU32(scf.shape[1]) != S2_TOPK)
            return error.InvalidShape;
    }
    if (try op_contract.checkedPosDimU32(yf.shape[0]) != total_pairs or
        try op_contract.checkedPosDimU32(yf.shape[1]) != S2_N)
        return error.InvalidShape;

    if (!op_contract.isByteOffsetAligned(xf, dom.x_align_bytes)) return error.InvalidShape;
    if (!op_contract.isByteOffsetAligned(wf, fmt.wAlignBytes())) return error.InvalidShape;
    if (!op_contract.isByteOffsetAligned(wsf, dom.ws_align_bytes)) return error.InvalidShape;
    if (!op_contract.isByteOffsetAligned(htf, dom.hot_tiles_align_bytes)) return error.InvalidShape;
    if (!op_contract.isByteOffsetAligned(yf, 16)) return error.InvalidShape;

    return .{
        .dims = .{ .m_tok = m, .e_cnt = e_cnt, .total_pairs = total_pairs, .max_hot_tiles = max_ht },
        .elems = .init(.{
            .act_rot = @as(u64, total_pairs) * S2_K,
            .w = @as(u64, e_cnt) * S2_N * w_row_bytes,
            .ms = ms_elems,
            .ws = @as(u64, e_cnt) * S2_N * S2_NB,
            .hot_tiles = @as(u64, max_ht) * 4,
            .hot_meta = 2,
            .sorted_pair = total_pairs,
            .scores = total_pairs,
            .y = @as(u64, total_pairs) * S2_N,
        }),
    };
}

pub const HINT4L_HOT_S2_CONTRACT: op_contract.OpContract(Hint4lHotS2Arg, dispatch.Route, HintPromptFormat, Hint4lHotDims) = .{
    .args = .init(.{
        .act_rot = roArg(op_contract.Rank.exact(2), DT_BF16),
        .w = roArg(op_contract.Rank.exact(3), DT_U8),
        .ms = roArg(op_contract.Rank.exact(3), DT_U64_OR_U8),
        .ws = roArg(op_contract.Rank.exact(3), DT_F32),
        .hot_tiles = roArg(op_contract.Rank.exact(2), DT_U32),
        .hot_meta = roArg(op_contract.Rank.exact(1), DT_U32),
        .sorted_pair = roArg(op_contract.Rank.exact(1), DT_U32),
        .scores = roArg(op_contract.Rank.range(1, 2), DT_BF16),
        .y = woArg(op_contract.Rank.exact(2), DT_BF16),
    }),
    .kernels = .init(.{ .metal = stageKernelNames(hotS2Bundle) }),
    .dims = validateHint4lHotS2Dims,
};

pub fn encodeHint4lMoeHotS2WithPso(
    enc: *qs.Encoder,
    pso: qs.Pipeline,
    spec: Hint4lHotS2Spec,
) dispatch.DispatchError!dispatch.DispatchResult {
    try requireServedPromptFormatDispatch(spec.format);
    const facts: op_contract.Facts(Hint4lHotS2Arg) = .init(.{
        .act_rot = spec.act_rot.facts(),
        .w = spec.w.facts(),
        .ms = spec.ms.facts(),
        .ws = spec.ws.facts(),
        .hot_tiles = spec.hot_tiles.facts(),
        .hot_meta = spec.hot_meta.facts(),
        .sorted_pair = spec.sorted_pair.facts(),
        .scores = spec.scores.facts(),
        .y = spec.y.facts(),
    });
    const v = try op_contract.validate(&HINT4L_HOT_S2_CONTRACT, .metal, &facts, spec.format);
    const bundle = hotS2Bundle(spec.format);
    if (pso.kernel_id != op_contract.kernelId(bundle.fn_name_z)) return error.UnvalidatedDispatch;
    if (pso.simd_width != 32) return error.OccupancyFloorFailed;
    if (pso.max_tg_threads < HOT_TG_THREADS) return error.OccupancyFloorFailed;

    const root = graphs.graph_nax_int8_hint4l_moe_hot_s2_ws_bf16.single;
    comptime {
        const names = &.{ "act_rot", "w", "ms", "ws", "hot_tiles", "hot_meta", "sorted_pair", "scores", "y" };
        assertHybridSlotsMatch(root, graphs.graph_nax_int8_hint4v2_s16d16_moe_hot_s2_ws_bf16.single, names);
        assertHybridSlotsMatch(root, graphs.graph_nax_int8_hint2v2_g8m5_moe_hot_s2_ws_bf16.single, names);
        assertHybridSlotsMatch(root, graphs.graph_nax_int8_hint5v2_s16d16_moe_hot_s2_ws_bf16.single, names);
        assertHybridSlotsMatch(root, graphs.graph_nax_int8_hint6v2_s16d16_moe_hot_s2_ws_bf16.single, names);
        assertHybridSlotsMatch(root, graphs.graph_nax_int8_hint3v2_s16d16_moe_hot_s2_ws_bf16.single, names);
    }

    try enc.bindPipeline(v.ticket(), pso);
    try enc.setTensorReadOnly(spec.act_rot, comptime bufSlot(root, "act_rot"));
    try enc.setTensorReadOnly(spec.w, comptime bufSlot(root, "w"));
    try enc.setTensorReadOnly(spec.ms, comptime bufSlot(root, "ms"));
    try enc.setTensorReadOnly(spec.ws, comptime bufSlot(root, "ws"));
    try enc.setTensorReadOnly(spec.hot_tiles, comptime bufSlot(root, "hot_tiles"));
    try enc.setTensorReadOnly(spec.hot_meta, comptime bufSlot(root, "hot_meta"));
    try enc.setTensorReadOnly(spec.sorted_pair, comptime bufSlot(root, "sorted_pair"));
    try enc.setTensorReadOnly(spec.scores, comptime bufSlot(root, "scores"));
    try enc.setTensor(spec.y, comptime bufSlot(root, "y"));

    const grid: [3]u32 = .{ S2_HOT_N_TILES, v.dims.max_hot_tiles, 1 };
    const tg: [3]u32 = .{ HOT_TG_THREADS, 1, 1 };
    try enc.launchThreadgroups(v.ticket(), grid, tg);
    return .{
        .graph_name = graphNameFromBundle(bundle),
        .grid = grid,
        .tg = tg,
        .metrics = .{
            .max_total_threads_per_threadgroup = pso.max_tg_threads,
            .thread_execution_width = pso.simd_width,
            .static_tg_memory_bytes = graphs.H4_HOT_WS_SMEM_BYTES,
        },
    };
}

pub fn encodeHint4lMoeHotS2(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: Hint4lHotS2Spec,
) dispatch.DispatchError!dispatch.DispatchResult {
    try requireServedPromptFormatDispatch(spec.format);
    const pso = try cache.getOrCompileBundle(dev, hotS2Bundle(spec.format));
    return encodeHint4lMoeHotS2WithPso(enc, pso, spec);
}

fn fakeFacts(shape: []const i32, dtype: op_contract.DType, buf_id: usize, byte_offset: usize) op_contract.ArgFacts {
    var dims_buf: [8]usize = undefined;
    for (shape, 0..) |d, i| dims_buf[i] = @intCast(d);
    var f = dispatch.makeFakeFacts(dims_buf[0..shape.len], dtype, buf_id);
    f.byte_offset = byte_offset;
    return f;
}

test "nax_int8/hint4l_moe_hybrid: each contract accepts the kernel its bundle switch picks, for every format" {
    const lists = [4][]const [:0]const u8{
        HINT4L_COLD_S1_CONTRACT.kernels.get(.metal),
        HINT4L_HOT_S1_CONTRACT.kernels.get(.metal),
        HINT4L_COLD_S2_CONTRACT.kernels.get(.metal),
        HINT4L_HOT_S2_CONTRACT.kernels.get(.metal),
    };
    var missing: usize = 0;
    for (std.enums.values(HintPromptFormat)) |fmt| {
        for (hybridPromptBundles(fmt), lists) |bundle, list| {
            const listed = for (list) |name| {
                if (std.mem.eql(u8, name, bundle.fn_name_z)) break true;
            } else false;
            if (!listed) {
                std.debug.print("not in its contract: {s}\n", .{bundle.fn_name_z});
                missing += 1;
            }
        }
    }
    try std.testing.expectEqual(@as(usize, 0), missing);
}

test "nax_int8/hint4l_moe_hybrid: Cold/Hot S1 & S2 contracts, boundaries, alignment, and aliasing" {
    for ([_]i32{ 17, 32, 49, 62, 67, 187, 305, 511 }) |m| {
        const tp: i32 = m * 8;
        const mu: i32 = @min(tp, 256);
        const mht: i32 = @intCast(moe_route_gate.hybridMaxHotTiles(@intCast(tp)));

        const f_cs1: op_contract.Facts(Hint4lColdS1Arg) = .init(.{
            .x_rot = fakeFacts(&.{ m, S1_K }, .bfloat16, 1, 0),
            .w = fakeFacts(&.{ 256, S1_N, S1_K / 2 }, .uint8, 2, 0),
            .ms = fakeFacts(&.{ 256, S1_N, S1_NB }, .uint64, 3, 0),
            .ws = fakeFacts(&.{ 256, S1_N, S1_NB }, .float32, 4, 0),
            .active_exp = fakeFacts(&.{mu}, .uint32, 5, 0),
            .exp_off = fakeFacts(&.{mu + 1}, .uint32, 6, 0),
            .num_active = fakeFacts(&.{1}, .uint32, 7, 0),
            .sorted_pair = fakeFacts(&.{tp}, .uint32, 8, 0),
            .hot_meta = fakeFacts(&.{2}, .uint32, 9, 0),
            .y = fakeFacts(&.{ tp, S1_N }, .bfloat16, 10, 0),
        });
        const v_cs1 = try op_contract.validate(&HINT4L_COLD_S1_CONTRACT, .metal, &f_cs1, .hint4l);
        try std.testing.expectEqual(@as(u32, @intCast(m)), v_cs1.dims.m_tok);

        const f_hs1: op_contract.Facts(Hint4lHotS1Arg) = .init(.{
            .x_rot = fakeFacts(&.{ m, S1_K }, .bfloat16, 1, 0),
            .w = fakeFacts(&.{ 256, S1_N, S1_K / 2 }, .uint8, 2, 0),
            .ms = fakeFacts(&.{ 256, S1_N, S1_NB }, .uint64, 3, 0),
            .ws = fakeFacts(&.{ 256, S1_N, S1_NB }, .float32, 4, 0),
            .hot_tiles = fakeFacts(&.{ mht, 4 }, .uint32, 5, 0),
            .hot_meta = fakeFacts(&.{2}, .uint32, 6, 0),
            .sorted_pair = fakeFacts(&.{tp}, .uint32, 7, 0),
            .y = fakeFacts(&.{ tp, S1_N }, .bfloat16, 8, 0),
        });
        const v_hs1 = try op_contract.validate(&HINT4L_HOT_S1_CONTRACT, .metal, &f_hs1, .hint4l);
        try std.testing.expectEqual(@as(u32, @intCast(mht)), v_hs1.dims.max_hot_tiles);

        const f_cs2: op_contract.Facts(Hint4lColdS2Arg) = .init(.{
            .x_rot = fakeFacts(&.{ tp, S2_K }, .bfloat16, 1, 0),
            .w = fakeFacts(&.{ 256, S2_N, S2_K / 2 }, .uint8, 2, 0),
            .ms = fakeFacts(&.{ 256, S2_N, S2_NB }, .uint64, 3, 0),
            .ws = fakeFacts(&.{ 256, S2_N, S2_NB }, .float32, 4, 0),
            .active_exp = fakeFacts(&.{mu}, .uint32, 5, 0),
            .exp_off = fakeFacts(&.{mu + 1}, .uint32, 6, 0),
            .num_active = fakeFacts(&.{1}, .uint32, 7, 0),
            .sorted_pair = fakeFacts(&.{tp}, .uint32, 8, 0),
            .scores = fakeFacts(&.{ m, 8 }, .bfloat16, 9, 0),
            .hot_meta = fakeFacts(&.{2}, .uint32, 10, 0),
            .y = fakeFacts(&.{ tp, S2_N }, .bfloat16, 11, 0),
        });
        _ = try op_contract.validate(&HINT4L_COLD_S2_CONTRACT, .metal, &f_cs2, .hint4l);

        const f_hs2: op_contract.Facts(Hint4lHotS2Arg) = .init(.{
            .act_rot = fakeFacts(&.{ tp, S2_K }, .bfloat16, 1, 0),
            .w = fakeFacts(&.{ 256, S2_N, S2_K / 2 }, .uint8, 2, 0),
            .ms = fakeFacts(&.{ 256, S2_N, S2_NB }, .uint64, 3, 0),
            .ws = fakeFacts(&.{ 256, S2_N, S2_NB }, .float32, 4, 0),
            .hot_tiles = fakeFacts(&.{ mht, 4 }, .uint32, 5, 0),
            .hot_meta = fakeFacts(&.{2}, .uint32, 6, 0),
            .sorted_pair = fakeFacts(&.{tp}, .uint32, 7, 0),
            .scores = fakeFacts(&.{ m, 8 }, .bfloat16, 8, 0),
            .y = fakeFacts(&.{ tp, S2_N }, .bfloat16, 9, 0),
        });
        _ = try op_contract.validate(&HINT4L_HOT_S2_CONTRACT, .metal, &f_hs2, .hint4l);
    }

    // Positive & negative format checks for HINT4v2 s16d16 (u8, 16B) vs HINT4L (u64, 8B).
    {
        const m: i32 = 64;
        const tp: i32 = m * 8;
        const mu: i32 = @min(tp, 256);
        const mht: i32 = @intCast(moe_route_gate.hybridMaxHotTiles(@intCast(tp)));
        const f_u64_cs1: op_contract.Facts(Hint4lColdS1Arg) = .init(.{
            .x_rot = fakeFacts(&.{ m, S1_K }, .bfloat16, 1, 0),
            .w = fakeFacts(&.{ 256, S1_N, S1_K / 2 }, .uint8, 2, 0),
            .ms = fakeFacts(&.{ 256, S1_N, S1_NB }, .uint64, 3, 0),
            .ws = fakeFacts(&.{ 256, S1_N, S1_NB }, .float32, 4, 0),
            .active_exp = fakeFacts(&.{mu}, .uint32, 5, 0),
            .exp_off = fakeFacts(&.{mu + 1}, .uint32, 6, 0),
            .num_active = fakeFacts(&.{1}, .uint32, 7, 0),
            .sorted_pair = fakeFacts(&.{tp}, .uint32, 8, 0),
            .hot_meta = fakeFacts(&.{2}, .uint32, 9, 0),
            .y = fakeFacts(&.{ tp, S1_N }, .bfloat16, 10, 0),
        });
        // u64 ms refused for s16d16
        try std.testing.expectError(error.InvalidDType, op_contract.validate(&HINT4L_COLD_S1_CONTRACT, .metal, &f_u64_cs1, .hint4v2_s16d16));

        const f_s16_cs1: op_contract.Facts(Hint4lColdS1Arg) = .init(.{
            .x_rot = fakeFacts(&.{ m, S1_K }, .bfloat16, 1, 0),
            .w = fakeFacts(&.{ 256, S1_N, S1_K / 2 }, .uint8, 2, 0),
            .ms = fakeFacts(&.{ 256, S1_N, S1_K / 16 }, .uint8, 3, 0),
            .ws = fakeFacts(&.{ 256, S1_N, S1_NB }, .float32, 4, 0),
            .active_exp = fakeFacts(&.{mu}, .uint32, 5, 0),
            .exp_off = fakeFacts(&.{mu + 1}, .uint32, 6, 0),
            .num_active = fakeFacts(&.{1}, .uint32, 7, 0),
            .sorted_pair = fakeFacts(&.{tp}, .uint32, 8, 0),
            .hot_meta = fakeFacts(&.{2}, .uint32, 9, 0),
            .y = fakeFacts(&.{ tp, S1_N }, .bfloat16, 10, 0),
        });
        _ = try op_contract.validate(&HINT4L_COLD_S1_CONTRACT, .metal, &f_s16_cs1, .hint4v2_s16d16);
        // u8 ms refused for hint4l
        try std.testing.expectError(error.InvalidDType, op_contract.validate(&HINT4L_COLD_S1_CONTRACT, .metal, &f_s16_cs1, .hint4l));

        // 8-byte offset refused for s16d16 (requires 16B alignment)
        const f_s16_misalign: op_contract.Facts(Hint4lHotS1Arg) = .init(.{
            .x_rot = fakeFacts(&.{ m, S1_K }, .bfloat16, 1, 0),
            .w = fakeFacts(&.{ 256, S1_N, S1_K / 2 }, .uint8, 2, 0),
            .ms = fakeFacts(&.{ 256, S1_N, S1_K / 16 }, .uint8, 3, 8),
            .ws = fakeFacts(&.{ 256, S1_N, S1_NB }, .float32, 4, 0),
            .hot_tiles = fakeFacts(&.{ mht, 4 }, .uint32, 5, 0),
            .hot_meta = fakeFacts(&.{2}, .uint32, 6, 0),
            .sorted_pair = fakeFacts(&.{tp}, .uint32, 7, 0),
            .y = fakeFacts(&.{ tp, S1_N }, .bfloat16, 8, 0),
        });
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&HINT4L_HOT_S1_CONTRACT, .metal, &f_s16_misalign, .hint4v2_s16d16));

        const f_s16_hs2: op_contract.Facts(Hint4lHotS2Arg) = .init(.{
            .act_rot = fakeFacts(&.{ tp, S2_K }, .bfloat16, 1, 0),
            .w = fakeFacts(&.{ 256, S2_N, S2_K / 2 }, .uint8, 2, 0),
            .ms = fakeFacts(&.{ 256, S2_N, S2_K / 16 }, .uint8, 3, 0),
            .ws = fakeFacts(&.{ 256, S2_N, S2_NB }, .float32, 4, 0),
            .hot_tiles = fakeFacts(&.{ mht, 4 }, .uint32, 5, 0),
            .hot_meta = fakeFacts(&.{2}, .uint32, 6, 0),
            .sorted_pair = fakeFacts(&.{tp}, .uint32, 7, 0),
            .scores = fakeFacts(&.{ m, 8 }, .bfloat16, 8, 0),
            .y = fakeFacts(&.{ tp, S2_N }, .bfloat16, 9, 0),
        });
        _ = try op_contract.validate(&HINT4L_HOT_S2_CONTRACT, .metal, &f_s16_hs2, .hint4v2_s16d16);
        try std.testing.expectError(error.InvalidDType, op_contract.validate(&HINT4L_HOT_S2_CONTRACT, .metal, &f_s16_hs2, .hint4l));

        // Negative: 8-byte misaligned `ms` rejected under `.hint4v2_s16d16` (16B vector loads) across all 4 Hybrid contracts
        // (Hot S1 already tested above via `f_s16_misalign`).
        var bad_ms_cs1 = f_s16_cs1;
        bad_ms_cs1.set(.ms, fakeFacts(&.{ 256, S1_N, S1_K / 16 }, .uint8, 3, 8));
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&HINT4L_COLD_S1_CONTRACT, .metal, &bad_ms_cs1, .hint4v2_s16d16));

        const f_s16_cs2: op_contract.Facts(Hint4lColdS2Arg) = .init(.{
            .x_rot = fakeFacts(&.{ tp, S2_K }, .bfloat16, 1, 0),
            .w = fakeFacts(&.{ 256, S2_N, S2_K / 2 }, .uint8, 2, 0),
            .ms = fakeFacts(&.{ 256, S2_N, S2_K / 16 }, .uint8, 3, 0),
            .ws = fakeFacts(&.{ 256, S2_N, S2_NB }, .float32, 4, 0),
            .active_exp = fakeFacts(&.{mu}, .uint32, 5, 0),
            .exp_off = fakeFacts(&.{mu + 1}, .uint32, 6, 0),
            .num_active = fakeFacts(&.{1}, .uint32, 7, 0),
            .sorted_pair = fakeFacts(&.{tp}, .uint32, 8, 0),
            .scores = fakeFacts(&.{ m, 8 }, .bfloat16, 9, 0),
            .hot_meta = fakeFacts(&.{2}, .uint32, 10, 0),
            .y = fakeFacts(&.{ tp, S2_N }, .bfloat16, 11, 0),
        });
        _ = try op_contract.validate(&HINT4L_COLD_S2_CONTRACT, .metal, &f_s16_cs2, .hint4v2_s16d16);
        var bad_ms_cs2 = f_s16_cs2;
        bad_ms_cs2.set(.ms, fakeFacts(&.{ 256, S2_N, S2_K / 16 }, .uint8, 3, 8));
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&HINT4L_COLD_S2_CONTRACT, .metal, &bad_ms_cs2, .hint4v2_s16d16));

        var bad_ms_hs2 = f_s16_hs2;
        bad_ms_hs2.set(.ms, fakeFacts(&.{ 256, S2_N, S2_K / 16 }, .uint8, 3, 8));
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&HINT4L_HOT_S2_CONTRACT, .metal, &bad_ms_hs2, .hint4v2_s16d16));

        // Served HINT2v2, HINT3v2, HINT5v2 & HINT6v2 prompt widths accept exact `K*B/8` width and refuse
        // wrong width, misaligned `w`/`ms` (including HINT2's 4 B `ms` accept / 2 B `ms` refuse), and 2 B
        // misaligned `ws` across all 4 live Hybrid contracts.
        for ([_]HintPromptFormat{ .hint2v2_g8m5, .hint3v2_s16d16, .hint5v2_s16d16, .hint6v2_s16d16 }) |fmt| {
            try requireServedPromptFormatDispatch(fmt);
            const w1_b: i32 = @intCast(fmt.weightBytesPerRow(S1_K));
            const w2_b: i32 = @intCast(fmt.weightBytesPerRow(S2_K));
            const m1_b: i32 = @intCast(fmt.msLastDim(S1_K));
            const m2_b: i32 = @intCast(fmt.msLastDim(S2_K));
            const bad_ms_al: usize = fmt.facts().ms_align_bytes / 2;

            var cs1_ok = f_s16_cs1;
            cs1_ok.set(.w, fakeFacts(&.{ 256, S1_N, w1_b }, .uint8, 2, 0));
            cs1_ok.set(.ms, fakeFacts(&.{ 256, S1_N, m1_b }, .uint8, 3, 0));
            _ = try op_contract.validate(&HINT4L_COLD_S1_CONTRACT, .metal, &cs1_ok, fmt);
            try std.testing.expectError(error.InvalidShape, op_contract.validate(&HINT4L_COLD_S1_CONTRACT, .metal, &f_s16_cs1, fmt));
            var cs1_w8 = cs1_ok;
            cs1_w8.set(.w, fakeFacts(&.{ 256, S1_N, w1_b }, .uint8, 2, 8));
            try std.testing.expectError(error.InvalidShape, op_contract.validate(&HINT4L_COLD_S1_CONTRACT, .metal, &cs1_w8, fmt));
            var cs1_m_bad = cs1_ok;
            cs1_m_bad.set(.ms, fakeFacts(&.{ 256, S1_N, m1_b }, .uint8, 3, bad_ms_al));
            try std.testing.expectError(error.InvalidShape, op_contract.validate(&HINT4L_COLD_S1_CONTRACT, .metal, &cs1_m_bad, fmt));
            var cs1_ws2 = cs1_ok;
            cs1_ws2.set(.ws, fakeFacts(&.{ 256, S1_N, S1_NB }, .float32, 4, 2));
            try std.testing.expectError(error.InvalidShape, op_contract.validate(&HINT4L_COLD_S1_CONTRACT, .metal, &cs1_ws2, fmt));
            if (fmt == .hint2v2_g8m5) {
                var cs1_m4 = cs1_ok;
                cs1_m4.set(.ms, fakeFacts(&.{ 256, S1_N, m1_b }, .uint8, 3, 4));
                _ = try op_contract.validate(&HINT4L_COLD_S1_CONTRACT, .metal, &cs1_m4, fmt);
            }

            var hs1_ok = f_s16_misalign;
            hs1_ok.set(.w, fakeFacts(&.{ 256, S1_N, w1_b }, .uint8, 2, 0));
            hs1_ok.set(.ms, fakeFacts(&.{ 256, S1_N, m1_b }, .uint8, 3, 0));
            _ = try op_contract.validate(&HINT4L_HOT_S1_CONTRACT, .metal, &hs1_ok, fmt);
            var hs1_w4 = hs1_ok;
            hs1_w4.set(.w, fakeFacts(&.{ 256, S1_N, S1_K / 2 }, .uint8, 2, 0));
            try std.testing.expectError(error.InvalidShape, op_contract.validate(&HINT4L_HOT_S1_CONTRACT, .metal, &hs1_w4, fmt));
            var hs1_w8 = hs1_ok;
            hs1_w8.set(.w, fakeFacts(&.{ 256, S1_N, w1_b }, .uint8, 2, 8));
            try std.testing.expectError(error.InvalidShape, op_contract.validate(&HINT4L_HOT_S1_CONTRACT, .metal, &hs1_w8, fmt));
            var hs1_m_bad = hs1_ok;
            hs1_m_bad.set(.ms, fakeFacts(&.{ 256, S1_N, m1_b }, .uint8, 3, bad_ms_al));
            try std.testing.expectError(error.InvalidShape, op_contract.validate(&HINT4L_HOT_S1_CONTRACT, .metal, &hs1_m_bad, fmt));
            var hs1_ws2 = hs1_ok;
            hs1_ws2.set(.ws, fakeFacts(&.{ 256, S1_N, S1_NB }, .float32, 4, 2));
            try std.testing.expectError(error.InvalidShape, op_contract.validate(&HINT4L_HOT_S1_CONTRACT, .metal, &hs1_ws2, fmt));
            if (fmt == .hint2v2_g8m5) {
                var hs1_m4 = hs1_ok;
                hs1_m4.set(.ms, fakeFacts(&.{ 256, S1_N, m1_b }, .uint8, 3, 4));
                _ = try op_contract.validate(&HINT4L_HOT_S1_CONTRACT, .metal, &hs1_m4, fmt);
            }

            var cs2_ok = f_s16_cs2;
            cs2_ok.set(.w, fakeFacts(&.{ 256, S2_N, w2_b }, .uint8, 2, 0));
            cs2_ok.set(.ms, fakeFacts(&.{ 256, S2_N, m2_b }, .uint8, 3, 0));
            _ = try op_contract.validate(&HINT4L_COLD_S2_CONTRACT, .metal, &cs2_ok, fmt);
            try std.testing.expectError(error.InvalidShape, op_contract.validate(&HINT4L_COLD_S2_CONTRACT, .metal, &f_s16_cs2, fmt));
            var cs2_w8 = cs2_ok;
            cs2_w8.set(.w, fakeFacts(&.{ 256, S2_N, w2_b }, .uint8, 2, 8));
            try std.testing.expectError(error.InvalidShape, op_contract.validate(&HINT4L_COLD_S2_CONTRACT, .metal, &cs2_w8, fmt));
            var cs2_m_bad = cs2_ok;
            cs2_m_bad.set(.ms, fakeFacts(&.{ 256, S2_N, m2_b }, .uint8, 3, bad_ms_al));
            try std.testing.expectError(error.InvalidShape, op_contract.validate(&HINT4L_COLD_S2_CONTRACT, .metal, &cs2_m_bad, fmt));
            var cs2_ws2 = cs2_ok;
            cs2_ws2.set(.ws, fakeFacts(&.{ 256, S2_N, S2_NB }, .float32, 4, 2));
            try std.testing.expectError(error.InvalidShape, op_contract.validate(&HINT4L_COLD_S2_CONTRACT, .metal, &cs2_ws2, fmt));
            if (fmt == .hint2v2_g8m5) {
                var cs2_m4 = cs2_ok;
                cs2_m4.set(.ms, fakeFacts(&.{ 256, S2_N, m2_b }, .uint8, 3, 4));
                _ = try op_contract.validate(&HINT4L_COLD_S2_CONTRACT, .metal, &cs2_m4, fmt);
            }

            var hs2_ok = f_s16_hs2;
            hs2_ok.set(.w, fakeFacts(&.{ 256, S2_N, w2_b }, .uint8, 2, 0));
            hs2_ok.set(.ms, fakeFacts(&.{ 256, S2_N, m2_b }, .uint8, 3, 0));
            _ = try op_contract.validate(&HINT4L_HOT_S2_CONTRACT, .metal, &hs2_ok, fmt);
            try std.testing.expectError(error.InvalidShape, op_contract.validate(&HINT4L_HOT_S2_CONTRACT, .metal, &f_s16_hs2, fmt));
            var hs2_w8 = hs2_ok;
            hs2_w8.set(.w, fakeFacts(&.{ 256, S2_N, w2_b }, .uint8, 2, 8));
            try std.testing.expectError(error.InvalidShape, op_contract.validate(&HINT4L_HOT_S2_CONTRACT, .metal, &hs2_w8, fmt));
            var hs2_m_bad = hs2_ok;
            hs2_m_bad.set(.ms, fakeFacts(&.{ 256, S2_N, m2_b }, .uint8, 3, bad_ms_al));
            try std.testing.expectError(error.InvalidShape, op_contract.validate(&HINT4L_HOT_S2_CONTRACT, .metal, &hs2_m_bad, fmt));
            var hs2_ws2 = hs2_ok;
            hs2_ws2.set(.ws, fakeFacts(&.{ 256, S2_N, S2_NB }, .float32, 4, 2));
            try std.testing.expectError(error.InvalidShape, op_contract.validate(&HINT4L_HOT_S2_CONTRACT, .metal, &hs2_ws2, fmt));
            if (fmt == .hint2v2_g8m5) {
                var hs2_m4 = hs2_ok;
                hs2_m4.set(.ms, fakeFacts(&.{ 256, S2_N, m2_b }, .uint8, 3, 4));
                _ = try op_contract.validate(&HINT4L_HOT_S2_CONTRACT, .metal, &hs2_m4, fmt);
            }
        }

        // Negative: 2-byte misaligned `ws` (float* requires 4B alignment) rejected across all 4 Hybrid contracts
        // for both `.hint4l` and `.hint4v2_s16d16`.
        for ([_]HintPromptFormat{ .hint4l, .hint4v2_s16d16 }) |fmt| {
            const ms_dt: op_contract.DType = if (fmt.isMs8Bit()) .uint8 else .uint64;
            const ms1_last: i32 = @intCast(fmt.msLastDim(S1_K));
            const ms2_last: i32 = @intCast(fmt.msLastDim(S2_K));

            const bad_ws_cs1: op_contract.Facts(Hint4lColdS1Arg) = .init(.{
                .x_rot = fakeFacts(&.{ m, S1_K }, .bfloat16, 1, 0),
                .w = fakeFacts(&.{ 256, S1_N, S1_K / 2 }, .uint8, 2, 0),
                .ms = fakeFacts(&.{ 256, S1_N, ms1_last }, ms_dt, 3, 0),
                .ws = fakeFacts(&.{ 256, S1_N, S1_NB }, .float32, 4, 2),
                .active_exp = fakeFacts(&.{mu}, .uint32, 5, 0),
                .exp_off = fakeFacts(&.{mu + 1}, .uint32, 6, 0),
                .num_active = fakeFacts(&.{1}, .uint32, 7, 0),
                .sorted_pair = fakeFacts(&.{tp}, .uint32, 8, 0),
                .hot_meta = fakeFacts(&.{2}, .uint32, 9, 0),
                .y = fakeFacts(&.{ tp, S1_N }, .bfloat16, 10, 0),
            });
            try std.testing.expectError(error.InvalidShape, op_contract.validate(&HINT4L_COLD_S1_CONTRACT, .metal, &bad_ws_cs1, fmt));

            const bad_ws_hs1: op_contract.Facts(Hint4lHotS1Arg) = .init(.{
                .x_rot = fakeFacts(&.{ m, S1_K }, .bfloat16, 1, 0),
                .w = fakeFacts(&.{ 256, S1_N, S1_K / 2 }, .uint8, 2, 0),
                .ms = fakeFacts(&.{ 256, S1_N, ms1_last }, ms_dt, 3, 0),
                .ws = fakeFacts(&.{ 256, S1_N, S1_NB }, .float32, 4, 2),
                .hot_tiles = fakeFacts(&.{ mht, 4 }, .uint32, 5, 0),
                .hot_meta = fakeFacts(&.{2}, .uint32, 6, 0),
                .sorted_pair = fakeFacts(&.{tp}, .uint32, 7, 0),
                .y = fakeFacts(&.{ tp, S1_N }, .bfloat16, 8, 0),
            });
            try std.testing.expectError(error.InvalidShape, op_contract.validate(&HINT4L_HOT_S1_CONTRACT, .metal, &bad_ws_hs1, fmt));

            const bad_ws_cs2: op_contract.Facts(Hint4lColdS2Arg) = .init(.{
                .x_rot = fakeFacts(&.{ tp, S2_K }, .bfloat16, 1, 0),
                .w = fakeFacts(&.{ 256, S2_N, S2_K / 2 }, .uint8, 2, 0),
                .ms = fakeFacts(&.{ 256, S2_N, ms2_last }, ms_dt, 3, 0),
                .ws = fakeFacts(&.{ 256, S2_N, S2_NB }, .float32, 4, 2),
                .active_exp = fakeFacts(&.{mu}, .uint32, 5, 0),
                .exp_off = fakeFacts(&.{mu + 1}, .uint32, 6, 0),
                .num_active = fakeFacts(&.{1}, .uint32, 7, 0),
                .sorted_pair = fakeFacts(&.{tp}, .uint32, 8, 0),
                .scores = fakeFacts(&.{ m, 8 }, .bfloat16, 9, 0),
                .hot_meta = fakeFacts(&.{2}, .uint32, 10, 0),
                .y = fakeFacts(&.{ tp, S2_N }, .bfloat16, 11, 0),
            });
            try std.testing.expectError(error.InvalidShape, op_contract.validate(&HINT4L_COLD_S2_CONTRACT, .metal, &bad_ws_cs2, fmt));

            const bad_ws_hs2: op_contract.Facts(Hint4lHotS2Arg) = .init(.{
                .act_rot = fakeFacts(&.{ tp, S2_K }, .bfloat16, 1, 0),
                .w = fakeFacts(&.{ 256, S2_N, S2_K / 2 }, .uint8, 2, 0),
                .ms = fakeFacts(&.{ 256, S2_N, ms2_last }, ms_dt, 3, 0),
                .ws = fakeFacts(&.{ 256, S2_N, S2_NB }, .float32, 4, 2),
                .hot_tiles = fakeFacts(&.{ mht, 4 }, .uint32, 5, 0),
                .hot_meta = fakeFacts(&.{2}, .uint32, 6, 0),
                .sorted_pair = fakeFacts(&.{tp}, .uint32, 7, 0),
                .scores = fakeFacts(&.{ m, 8 }, .bfloat16, 8, 0),
                .y = fakeFacts(&.{ tp, S2_N }, .bfloat16, 9, 0),
            });
            try std.testing.expectError(error.InvalidShape, op_contract.validate(&HINT4L_HOT_S2_CONTRACT, .metal, &bad_ws_hs2, fmt));
        }
    }

    // Negative: M=16 below min_m=17 rejected on all 4 contracts
    {
        const tp16: i32 = 16 * 8;
        const mu16: i32 = @min(tp16, 256);
        const mht16: i32 = @intCast(moe_route_gate.hybridMaxHotTiles(@intCast(tp16)));
        const low_cs1: op_contract.Facts(Hint4lColdS1Arg) = .init(.{
            .x_rot = fakeFacts(&.{ 16, S1_K }, .bfloat16, 1, 0),
            .w = fakeFacts(&.{ 256, S1_N, S1_K / 2 }, .uint8, 2, 0),
            .ms = fakeFacts(&.{ 256, S1_N, S1_NB }, .uint64, 3, 0),
            .ws = fakeFacts(&.{ 256, S1_N, S1_NB }, .float32, 4, 0),
            .active_exp = fakeFacts(&.{mu16}, .uint32, 5, 0),
            .exp_off = fakeFacts(&.{mu16 + 1}, .uint32, 6, 0),
            .num_active = fakeFacts(&.{1}, .uint32, 7, 0),
            .sorted_pair = fakeFacts(&.{tp16}, .uint32, 8, 0),
            .hot_meta = fakeFacts(&.{2}, .uint32, 9, 0),
            .y = fakeFacts(&.{ tp16, S1_N }, .bfloat16, 10, 0),
        });
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&HINT4L_COLD_S1_CONTRACT, .metal, &low_cs1, .hint4l));

        const low_hs1: op_contract.Facts(Hint4lHotS1Arg) = .init(.{
            .x_rot = fakeFacts(&.{ 16, S1_K }, .bfloat16, 1, 0),
            .w = fakeFacts(&.{ 256, S1_N, S1_K / 2 }, .uint8, 2, 0),
            .ms = fakeFacts(&.{ 256, S1_N, S1_NB }, .uint64, 3, 0),
            .ws = fakeFacts(&.{ 256, S1_N, S1_NB }, .float32, 4, 0),
            .hot_tiles = fakeFacts(&.{ mht16, 4 }, .uint32, 5, 0),
            .hot_meta = fakeFacts(&.{2}, .uint32, 6, 0),
            .sorted_pair = fakeFacts(&.{tp16}, .uint32, 7, 0),
            .y = fakeFacts(&.{ tp16, S1_N }, .bfloat16, 8, 0),
        });
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&HINT4L_HOT_S1_CONTRACT, .metal, &low_hs1, .hint4l));

        const low_cs2: op_contract.Facts(Hint4lColdS2Arg) = .init(.{
            .x_rot = fakeFacts(&.{ tp16, S2_K }, .bfloat16, 1, 0),
            .w = fakeFacts(&.{ 256, S2_N, S2_K / 2 }, .uint8, 2, 0),
            .ms = fakeFacts(&.{ 256, S2_N, S2_NB }, .uint64, 3, 0),
            .ws = fakeFacts(&.{ 256, S2_N, S2_NB }, .float32, 4, 0),
            .active_exp = fakeFacts(&.{mu16}, .uint32, 5, 0),
            .exp_off = fakeFacts(&.{mu16 + 1}, .uint32, 6, 0),
            .num_active = fakeFacts(&.{1}, .uint32, 7, 0),
            .sorted_pair = fakeFacts(&.{tp16}, .uint32, 8, 0),
            .scores = fakeFacts(&.{ 16, 8 }, .bfloat16, 9, 0),
            .hot_meta = fakeFacts(&.{2}, .uint32, 10, 0),
            .y = fakeFacts(&.{ tp16, S2_N }, .bfloat16, 11, 0),
        });
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&HINT4L_COLD_S2_CONTRACT, .metal, &low_cs2, .hint4l));

        const low_hs2: op_contract.Facts(Hint4lHotS2Arg) = .init(.{
            .act_rot = fakeFacts(&.{ tp16, S2_K }, .bfloat16, 1, 0),
            .w = fakeFacts(&.{ 256, S2_N, S2_K / 2 }, .uint8, 2, 0),
            .ms = fakeFacts(&.{ 256, S2_N, S2_NB }, .uint64, 3, 0),
            .ws = fakeFacts(&.{ 256, S2_N, S2_NB }, .float32, 4, 0),
            .hot_tiles = fakeFacts(&.{ mht16, 4 }, .uint32, 5, 0),
            .hot_meta = fakeFacts(&.{2}, .uint32, 6, 0),
            .sorted_pair = fakeFacts(&.{tp16}, .uint32, 7, 0),
            .scores = fakeFacts(&.{ 16, 8 }, .bfloat16, 8, 0),
            .y = fakeFacts(&.{ tp16, S2_N }, .bfloat16, 9, 0),
        });
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&HINT4L_HOT_S2_CONTRACT, .metal, &low_hs2, .hint4l));
    }

    // Negative: E != 256 rejected (pinned to match hybridMaxHotTiles)
    {
        const tp32: i32 = 32 * 8;
        const bad_e: op_contract.Facts(Hint4lHotS1Arg) = .init(.{
            .x_rot = fakeFacts(&.{ 32, S1_K }, .bfloat16, 1, 0),
            .w = fakeFacts(&.{ 128, S1_N, S1_K / 2 }, .uint8, 2, 0),
            .ms = fakeFacts(&.{ 128, S1_N, S1_NB }, .uint64, 3, 0),
            .ws = fakeFacts(&.{ 128, S1_N, S1_NB }, .float32, 4, 0),
            .hot_tiles = fakeFacts(&.{ @intCast(moe_route_gate.hybridMaxHotTiles(@intCast(tp32))), 4 }, .uint32, 5, 0),
            .hot_meta = fakeFacts(&.{2}, .uint32, 6, 0),
            .sorted_pair = fakeFacts(&.{tp32}, .uint32, 7, 0),
            .y = fakeFacts(&.{ tp32, S1_N }, .bfloat16, 8, 0),
        });
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&HINT4L_HOT_S1_CONTRACT, .metal, &bad_e, .hint4l));
    }

    // Negative: M=512 out of domain, unaligned hot_tiles, aliased y (all 4 contracts)
    const bad_hs1: op_contract.Facts(Hint4lHotS1Arg) = .init(.{
        .x_rot = fakeFacts(&.{ 512, S1_K }, .bfloat16, 1, 0),
        .w = fakeFacts(&.{ 256, S1_N, S1_K / 2 }, .uint8, 2, 0),
        .ms = fakeFacts(&.{ 256, S1_N, S1_NB }, .uint64, 3, 0),
        .ws = fakeFacts(&.{ 256, S1_N, S1_NB }, .float32, 4, 0),
        .hot_tiles = fakeFacts(&.{ @intCast(moe_route_gate.hybridMaxHotTiles(512 * 8)), 4 }, .uint32, 5, 0),
        .hot_meta = fakeFacts(&.{2}, .uint32, 6, 0),
        .sorted_pair = fakeFacts(&.{512 * 8}, .uint32, 7, 0),
        .y = fakeFacts(&.{ 512 * 8, S1_N }, .bfloat16, 8, 0),
    });
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&HINT4L_HOT_S1_CONTRACT, .metal, &bad_hs1, .hint4l));

    const bad_align: op_contract.Facts(Hint4lHotS1Arg) = .init(.{
        .x_rot = fakeFacts(&.{ 62, S1_K }, .bfloat16, 1, 0),
        .w = fakeFacts(&.{ 256, S1_N, S1_K / 2 }, .uint8, 2, 0),
        .ms = fakeFacts(&.{ 256, S1_N, S1_NB }, .uint64, 3, 0),
        .ws = fakeFacts(&.{ 256, S1_N, S1_NB }, .float32, 4, 0),
        .hot_tiles = fakeFacts(&.{ @intCast(moe_route_gate.hybridMaxHotTiles(62 * 8)), 4 }, .uint32, 5, 8),
        .hot_meta = fakeFacts(&.{2}, .uint32, 6, 0),
        .sorted_pair = fakeFacts(&.{62 * 8}, .uint32, 7, 0),
        .y = fakeFacts(&.{ 62 * 8, S1_N }, .bfloat16, 8, 0),
    });
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&HINT4L_HOT_S1_CONTRACT, .metal, &bad_align, .hint4l));

    const bad_alias_cs1: op_contract.Facts(Hint4lColdS1Arg) = .init(.{
        .x_rot = fakeFacts(&.{ 62, S1_K }, .bfloat16, 1, 0),
        .w = fakeFacts(&.{ 256, S1_N, S1_K / 2 }, .uint8, 2, 0),
        .ms = fakeFacts(&.{ 256, S1_N, S1_NB }, .uint64, 3, 0),
        .ws = fakeFacts(&.{ 256, S1_N, S1_NB }, .float32, 4, 0),
        .active_exp = fakeFacts(&.{256}, .uint32, 5, 0),
        .exp_off = fakeFacts(&.{257}, .uint32, 6, 0),
        .num_active = fakeFacts(&.{1}, .uint32, 7, 0),
        .sorted_pair = fakeFacts(&.{62 * 8}, .uint32, 8, 0),
        .hot_meta = fakeFacts(&.{2}, .uint32, 9, 0),
        .y = fakeFacts(&.{ 62 * 8, S1_N }, .bfloat16, 1, 0),
    });
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&HINT4L_COLD_S1_CONTRACT, .metal, &bad_alias_cs1, .hint4l));

    const bad_alias_hs1: op_contract.Facts(Hint4lHotS1Arg) = .init(.{
        .x_rot = fakeFacts(&.{ 62, S1_K }, .bfloat16, 1, 0),
        .w = fakeFacts(&.{ 256, S1_N, S1_K / 2 }, .uint8, 2, 0),
        .ms = fakeFacts(&.{ 256, S1_N, S1_NB }, .uint64, 3, 0),
        .ws = fakeFacts(&.{ 256, S1_N, S1_NB }, .float32, 4, 0),
        .hot_tiles = fakeFacts(&.{ @intCast(moe_route_gate.hybridMaxHotTiles(62 * 8)), 4 }, .uint32, 5, 0),
        .hot_meta = fakeFacts(&.{2}, .uint32, 6, 0),
        .sorted_pair = fakeFacts(&.{62 * 8}, .uint32, 7, 0),
        .y = fakeFacts(&.{ 62 * 8, S1_N }, .bfloat16, 1, 0),
    });
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&HINT4L_HOT_S1_CONTRACT, .metal, &bad_alias_hs1, .hint4l));

    const bad_alias_cs2: op_contract.Facts(Hint4lColdS2Arg) = .init(.{
        .x_rot = fakeFacts(&.{ 62 * 8, S2_K }, .bfloat16, 1, 0),
        .w = fakeFacts(&.{ 256, S2_N, S2_K / 2 }, .uint8, 2, 0),
        .ms = fakeFacts(&.{ 256, S2_N, S2_NB }, .uint64, 3, 0),
        .ws = fakeFacts(&.{ 256, S2_N, S2_NB }, .float32, 4, 0),
        .active_exp = fakeFacts(&.{256}, .uint32, 5, 0),
        .exp_off = fakeFacts(&.{257}, .uint32, 6, 0),
        .num_active = fakeFacts(&.{1}, .uint32, 7, 0),
        .sorted_pair = fakeFacts(&.{62 * 8}, .uint32, 8, 0),
        .scores = fakeFacts(&.{ 62, 8 }, .bfloat16, 9, 0),
        .hot_meta = fakeFacts(&.{2}, .uint32, 10, 0),
        .y = fakeFacts(&.{ 62 * 8, S2_N }, .bfloat16, 1, 0),
    });
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&HINT4L_COLD_S2_CONTRACT, .metal, &bad_alias_cs2, .hint4l));

    const bad_alias: op_contract.Facts(Hint4lHotS2Arg) = .init(.{
        .act_rot = fakeFacts(&.{ 62 * 8, S2_K }, .bfloat16, 1, 0),
        .w = fakeFacts(&.{ 256, S2_N, S2_K / 2 }, .uint8, 2, 0),
        .ms = fakeFacts(&.{ 256, S2_N, S2_NB }, .uint64, 3, 0),
        .ws = fakeFacts(&.{ 256, S2_N, S2_NB }, .float32, 4, 0),
        .hot_tiles = fakeFacts(&.{ @intCast(moe_route_gate.hybridMaxHotTiles(62 * 8)), 4 }, .uint32, 5, 0),
        .hot_meta = fakeFacts(&.{2}, .uint32, 6, 0),
        .sorted_pair = fakeFacts(&.{62 * 8}, .uint32, 7, 0),
        .scores = fakeFacts(&.{ 62, 8 }, .bfloat16, 8, 0),
        .y = fakeFacts(&.{ 62 * 8, S2_N }, .bfloat16, 1, 0),
    });
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&HINT4L_HOT_S2_CONTRACT, .metal, &bad_alias, .hint4l));
}

test "nax_int8/hint4l_moe_hybrid: selectHintPromptPath covers every border fail-closed" {
    for ([_]HintPromptFormat{ .hint4l, .hint2v2_g8m5, .hint3v2_s16d16, .hint4v2_s16d16, .hint5v2_s16d16, .hint6v2_s16d16 }) |fmt| {
        // Out-of-domain borders fail closed (below 17 or above Direct B256 tile cap 63488).
        for ([_]HintPromptStage{ .stage1, .stage2 }) |st| {
            try std.testing.expectError(error.InvalidShape, selectHintPromptPath(fmt, st, 0));
            try std.testing.expectError(error.InvalidShape, selectHintPromptPath(fmt, st, 1));
            try std.testing.expectError(error.InvalidShape, selectHintPromptPath(fmt, st, 16));
            try std.testing.expectError(error.InvalidShape, selectHintPromptPath(fmt, st, graphs.COOP_B256_MAX_M + 1));
            try std.testing.expectError(error.InvalidShape, selectHintPromptPath(fmt, st, graphs.DET5_MAX_M));
        }

        // Hybrid borders: 17..511 -> .hybrid for both stages.
        for ([_]HintPromptStage{ .stage1, .stage2 }) |st| {
            try std.testing.expectEqual(HintPromptPath.hybrid, try selectHintPromptPath(fmt, st, 17));
            try std.testing.expectEqual(HintPromptPath.hybrid, try selectHintPromptPath(fmt, st, 511));
        }

        // Stage 1 borders: 512/2048 -> ko32_f2, 2049/5120 -> ko64_f1, 5121/18432/63488 -> unpack_direct.
        try std.testing.expectEqual(HintPromptPath.coop_s1_ko32_f2, try selectHintPromptPath(fmt, .stage1, 512));
        try std.testing.expectEqual(HintPromptPath.coop_s1_ko32_f2, try selectHintPromptPath(fmt, .stage1, 2048));
        try std.testing.expectEqual(HintPromptPath.coop_s1_ko64_f1, try selectHintPromptPath(fmt, .stage1, 2049));
        try std.testing.expectEqual(HintPromptPath.coop_s1_ko64_f1, try selectHintPromptPath(fmt, .stage1, 5120));
        try std.testing.expectEqual(HintPromptPath.unpack_direct, try selectHintPromptPath(fmt, .stage1, 5121));
        try std.testing.expectEqual(HintPromptPath.unpack_direct, try selectHintPromptPath(fmt, .stage1, 18432));
        try std.testing.expectEqual(HintPromptPath.unpack_direct, try selectHintPromptPath(fmt, .stage1, graphs.COOP_B256_MAX_M));

        // Stage 2 borders: 512/1004 -> bm32, 1005/7168 -> bm64, 7169/18432/63488 -> unpack_direct.
        try std.testing.expectEqual(HintPromptPath.coop_s2_bm32, try selectHintPromptPath(fmt, .stage2, 512));
        try std.testing.expectEqual(HintPromptPath.coop_s2_bm32, try selectHintPromptPath(fmt, .stage2, 1004));
        try std.testing.expectEqual(HintPromptPath.coop_s2_bm64, try selectHintPromptPath(fmt, .stage2, 1005));
        try std.testing.expectEqual(HintPromptPath.coop_s2_bm64, try selectHintPromptPath(fmt, .stage2, 7168));
        try std.testing.expectEqual(HintPromptPath.unpack_direct, try selectHintPromptPath(fmt, .stage2, 7169));
        try std.testing.expectEqual(HintPromptPath.unpack_direct, try selectHintPromptPath(fmt, .stage2, 18432));
        try std.testing.expectEqual(HintPromptPath.unpack_direct, try selectHintPromptPath(fmt, .stage2, graphs.COOP_B256_MAX_M));
    }

    // Formats without a proven prompt route (`served_expert_prompt = false`) still fail closed
    // with the named refusal `error.UnservedPromptWidth` (and `InvalidDType` on the contract backstop).
    for ([_]HintPromptFormat{ .hint2v2_g8m5, .hint3v2_s16d16, .hint5v2_s16d16, .hint6v2_s16d16 }) |fmt| {
        var unserved = fmt.facts();
        unserved.served_expert_prompt = false;
        try std.testing.expectError(error.UnservedPromptWidth, requireServedPromptFactsDispatch(unserved));
        try std.testing.expectError(error.InvalidDType, requireServedPromptFacts(unserved));
        for ([_]HintPromptStage{ .stage1, .stage2 }) |st| {
            for ([_]u32{ 17, 511, 512, 2048, 5120, 7168, 18432 }) |m| {
                try std.testing.expectError(error.UnservedPromptWidth, selectHintPromptPathForFacts(unserved, st, m));
            }
        }
    }
}
