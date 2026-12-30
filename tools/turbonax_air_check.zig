// SPDX-License-Identifier: Apache-2.0
//! Metal 4.0 AIR Zero-Overhead Proof & All-Shader Lint Tool (`turbonax-air-check`).
//!
//! Performs two fail-closed Metal 4.0 AIR verification phases:
//!
//! Phase 1 — Byte-for-byte Zero-Overhead DAG Proofs (`dag == direct` + `+1.0f` mutant caught):
//!   Proves that TurboNAX v2's `quickgroup_fusion` KGDAG abstraction compiles to
//!   byte-for-byte identical Apple Metal 4.0 AIR (LLVM IR function body + all referenced
//!   function attribute groups) compared to hand-written direct core instantiations, and
//!   verifies that a `+1.0f` mutant is caught by the IR diff for 3 representative kernels:
//!     1. `nax_bf16_gemm_nt_bf16_metal.metal`       (`NaxBf16MatmulCore`, Standard BF16 Dense NT)
//!     2. `nax_int8_gemm_i8_b256f_bf16_metal.metal` (`NaxMatmulCore` + `Int8TileWeightLoader`, Fast 8-bit Dense B256F)
//!     3. `nax_int8_gemv_i8_b256f_m1_bf16_metal.metal` (`NaxInt8GemvCore` + `Int8TileWeightLoader`, Wave-31B Decode GEMV)
//!
//! Phase 2 — Parallel All-Shader Metal 4.0 AIR Lint (every `*_metal.metal` in `turbonax_fusion_generated.zig`):
//!   Compiles every generated Metal shader directly via `metal -isysroot <sdk> -std=metal4.0 -O2`
//!   with its exact `<id>_metal_math_mode` flags across up to 16 worker threads (streaming AIR
//!   on stdout with zero temp files) and enforces fail-closed invariants:
//!     a) Exit code 0 and zero non-ignored compiler warnings (`"warning:"` in stderr fails).
//!     b) Exact kernel entry `define ... @<fn_name>(` present.
//!     c) Zero unintended outlined functions (reject any non-entry `define` outside Metal/MPP stdlib stubs).
//!     d) Allowlisted non-MPP stack `alloca` budget (default 0 for all clean & future shaders).
//!     e) Fast-math mode integrity (no `fast` FP ops in `.precise`/`.mlx_safe`; `.fast` must not emit `fp_fast == 0 && fp_nonfast > 2`).
//!
//! Usage:
//!   turbonax-air-check [--groups-dir <dir>] [--metal4-state <file>] <generated_dir> [out_ok_path]
//!   turbonax-air-check --probe-metal4 <state_file>

const std = @import("std");
const builtin = @import("builtin");
const nonfinite_lint = @import("qs_nonfinite_lint");
const fn_const_check = @import("air_fn_const_check.zig");

const MAX_SRC_BYTES: usize = 8 * 1024 * 1024;
const MAX_IR_BYTES: usize = 16 * 1024 * 1024;
const MAX_CMD_IO_BYTES: usize = 4 * 1024 * 1024;
const MAX_MANIFEST_BYTES: usize = 4 * 1024 * 1024;
const MAX_WORKERS: usize = 16;

const MetalToolchain = struct {
    metal_bin: []u8,
    sdk_path: []u8,
    /// Optional `DEVELOPER_DIR` override when discovered outside the caller's environment.
    developer_dir: ?[]u8,

    fn deinit(self: *MetalToolchain, allocator: std.mem.Allocator) void {
        allocator.free(self.metal_bin);
        allocator.free(self.sdk_path);
        if (self.developer_dir) |d| allocator.free(d);
    }
};

const MathMode = enum {
    fast,
    mlx_safe,
    precise,
    relaxed,

    fn parse(raw: []const u8) ?MathMode {
        if (std.mem.eql(u8, raw, "fast")) return .fast;
        if (std.mem.eql(u8, raw, "mlx_safe")) return .mlx_safe;
        if (std.mem.eql(u8, raw, "precise")) return .precise;
        if (std.mem.eql(u8, raw, "relaxed")) return .relaxed;
        return null;
    }

    fn name(self: MathMode) []const u8 {
        return switch (self) {
            .fast => ".fast",
            .mlx_safe => ".mlx_safe",
            .precise => ".precise",
            .relaxed => ".relaxed",
        };
    }

    fn compilerFlags(self: MathMode) []const []const u8 {
        return switch (self) {
            .fast => &.{"-fmetal-math-mode=fast"},
            .mlx_safe => &.{ "-fmetal-math-mode=safe", "-DQS_REQUIRE_PRECISE=1", "-DQS_FP_CONTRACT_ON=1" },
            .precise => &.{ "-fmetal-math-mode=safe", "-DQS_REQUIRE_PRECISE=1" },
            .relaxed => &.{"-fmetal-math-mode=relaxed"},
        };
    }
};

const ShaderSpec = struct {
    id: []u8,
    fn_name: []u8,
    msl_file: []u8,
    math_mode: MathMode,

    fn deinit(self: *ShaderSpec, allocator: std.mem.Allocator) void {
        allocator.free(self.id);
        allocator.free(self.fn_name);
        allocator.free(self.msl_file);
    }
};

const AirLintMetrics = struct {
    user_alloca_count: usize = 0,
    user_alloca_budget: usize = 0,
    stdlib_define_count: usize = 0,
    fp_fast: usize = 0,
    fp_nonfast: usize = 0,
    loop_coop_get_ptr_count: usize = 0,
    scratch_coop_loop_get_ptr_count: usize = 0,
};

const AirLintDiagnostic = struct {
    /// Short offending token (e.g. outlined function symbol or alloca line), sliced from IR or static.
    detail_buf: [256]u8 = undefined,
    detail_len: usize = 0,
    metrics: AirLintMetrics = .{},

    fn setDetail(self: *AirLintDiagnostic, msg: []const u8) void {
        const n = @min(msg.len, self.detail_buf.len);
        @memcpy(self.detail_buf[0..n], msg[0..n]);
        self.detail_len = n;
    }

    fn detail(self: *const AirLintDiagnostic) []const u8 {
        return self.detail_buf[0..self.detail_len];
    }
};

const AirLintError = error{
    MissingFunctionInIr,
    UnintendedOutlinedFunction,
    StackAllocaBudgetExceeded,
    StackAllocaTypeMismatch,
    ScratchCoopTensorInLoop,
    CoopTensorAnalysisCapacityExceeded,
    FastMathLeakInPreciseShader,
    FastMathMissingInFastShader,
};

/// Strict zero-spill ratchet: `BM=1..4` and all future shaders allow 0 stack allocas.
/// `BM=5..12` explicitly allow 1 `[BM x float]` AIR alloca matching verbatim v1 (`#pragma clang
/// loop unroll(full)` rolled in mid-end AIR and promoted by the AGX backend, avoiding mid-end LICM
/// hoisting `BM - 1` 64-bit row pointers across the K loop).
const STACK_ALLOCA_BUDGETS = std.StaticStringMap(usize).initComptime(.{
    .{ "nax_int8_gemv_i8_b256f_m5_bf16", 1 },
    .{ "nax_int8_gemv_i8_b256f_m6_bf16", 1 },
    .{ "nax_int8_gemv_i8_b256f_m7_bf16", 1 },
    .{ "nax_int8_gemv_i8_b256f_m8_bf16", 1 },
    .{ "nax_int8_gemv_i8_b256f_m9_bf16", 1 },
    .{ "nax_int8_gemv_i8_b256f_m10_bf16", 1 },
    .{ "nax_int8_gemv_i8_b256f_m11_bf16", 1 },
    .{ "nax_int8_gemv_i8_b256f_m12_bf16", 1 },
    .{ "nax_int8_gemv_i8_b256f_m7_f32", 1 },
    .{ "nax_int8_gemv_i8_b256f_m8_f32", 1 },
    // HINT4/5/6v2 2D trunk GEMV (`NaxInt8GemvCore`, `BM=5..12`): same single rolled `[BM x float]`
    // accumulator alloca as HINT8 (promoted by AGX); `BM=1..4` and all `fast1` stay strictly 0 allocas.
    .{ "nax_int8_gemv_hint4v2_b256f_m5_bf16", 1 },
    .{ "nax_int8_gemv_hint4v2_b256f_m6_bf16", 1 },
    .{ "nax_int8_gemv_hint4v2_b256f_m7_bf16", 1 },
    .{ "nax_int8_gemv_hint4v2_b256f_m8_bf16", 1 },
    .{ "nax_int8_gemv_hint4v2_b256f_m9_bf16", 1 },
    .{ "nax_int8_gemv_hint4v2_b256f_m10_bf16", 1 },
    .{ "nax_int8_gemv_hint4v2_b256f_m11_bf16", 1 },
    .{ "nax_int8_gemv_hint4v2_b256f_m12_bf16", 1 },
    .{ "nax_int8_gemv_hint4v2_b256f_m7_f32", 1 },
    .{ "nax_int8_gemv_hint4v2_b256f_m8_f32", 1 },
    .{ "nax_int8_gemv_hint5v2_b256f_m5_bf16", 1 },
    .{ "nax_int8_gemv_hint5v2_b256f_m6_bf16", 1 },
    .{ "nax_int8_gemv_hint5v2_b256f_m7_bf16", 1 },
    .{ "nax_int8_gemv_hint5v2_b256f_m8_bf16", 1 },
    .{ "nax_int8_gemv_hint5v2_b256f_m9_bf16", 1 },
    .{ "nax_int8_gemv_hint5v2_b256f_m10_bf16", 1 },
    .{ "nax_int8_gemv_hint5v2_b256f_m11_bf16", 1 },
    .{ "nax_int8_gemv_hint5v2_b256f_m12_bf16", 1 },
    .{ "nax_int8_gemv_hint5v2_b256f_m7_f32", 1 },
    .{ "nax_int8_gemv_hint5v2_b256f_m8_f32", 1 },
    .{ "nax_int8_gemv_hint6v2_b256f_m5_bf16", 1 },
    .{ "nax_int8_gemv_hint6v2_b256f_m6_bf16", 1 },
    .{ "nax_int8_gemv_hint6v2_b256f_m7_bf16", 1 },
    .{ "nax_int8_gemv_hint6v2_b256f_m8_bf16", 1 },
    .{ "nax_int8_gemv_hint6v2_b256f_m9_bf16", 1 },
    .{ "nax_int8_gemv_hint6v2_b256f_m10_bf16", 1 },
    .{ "nax_int8_gemv_hint6v2_b256f_m11_bf16", 1 },
    .{ "nax_int8_gemv_hint6v2_b256f_m12_bf16", 1 },
    .{ "nax_int8_gemv_hint6v2_b256f_m7_f32", 1 },
    .{ "nax_int8_gemv_hint6v2_b256f_m8_f32", 1 },
    // F5b STEP 15 DeepSeek SIMT GEMV `bm2..bm8` & `wide` (`nolse`, `M=2..1024`): verbatim-v1-matched
    // rolled `[BM x float]` accumulators with `#pragma clang loop unroll(full)` promoted by the AGX
    // backend into registers (`bm1_nolse` and `s17_rerank_f16_greedy_k32` stay 0 allocas; dead
    // `best_v/best_i/s_grp` allocas are eliminated at FC specialization).
    .{ "nax_int8_f5b_s15_gemv_bm2_nolse", 5 },
    .{ "nax_int8_f5b_s15_gemv_bm3_nolse", 5 },
    .{ "nax_int8_f5b_s15_gemv_bm4_nolse", 5 },
    .{ "nax_int8_f5b_s15_gemv_bm5_nolse", 5 },
    .{ "nax_int8_f5b_s15_gemv_bm6_nolse", 5 },
    .{ "nax_int8_f5b_s15_gemv_bm7_nolse", 5 },
    .{ "nax_int8_f5b_s15_gemv_bm8_nolse", 5 },
    .{ "nax_int8_f5b_s15_gemv_wide_nolse", 6 },
    // QSA verbatim-v1-matched single mid-end array allocas (promoted by AGX backend):
    // - `select_packed` (4 served policies): 1 `OrdT u_fast[ITEMS_THR]` register cache (same as v1; all 5 other temp arrays eliminated).
    // - `prefill_nax_i8_paired_m11`: 1 `int cached_lowA[5]` for runtime merge loop (all 7 other arrays including `of[32]` eliminated).
    // All other 9 QSA shaders (`prep_idx_q`, `kvstats_part`, `kvstats_merge`, `kvprep_256_blk`,
    // `kvprep_256_flat`, `score_i8`, `decode_parts`, `decode_merge_ns65`, `decode_merge_ns64`) enforce 0 allocas.
    .{ "qsa_select_packed_f16_t512_k512_d8", 1 },
    .{ "qsa_select_packed_f32_t512_k512_d11", 1 },
    .{ "qsa_select_packed_f16_t128_k512_d8", 1 },
    .{ "qsa_select_packed_f16_t512_k512_d11", 1 },
    .{ "qsa_prefill_nax_i8_paired_m11_bf16", 1 },
    // Prefill NAX i8 router verbatim-v1-matched single mid-end `float acc[CAP]` allocas
    // (indexed inside `TNX_FOR_ALL_IN`/`TNX_FOR_HELD_IN`, promoted by AGX backend;
    // `ot_mask[2]` eliminated into 2 scalar SSA registers; all 9 other prefill router/sort
    // shaders enforce 0 stack allocas).
    .{ "nax_int8_moe_router_topk_gate_prefill_i8_k2048_e256_k8_bf16", 1 },
    .{ "nax_int8_moe_router_splitn_gemm_i8_k2048_e256_sk4", 1 },
    .{ "nax_int8_moe_router_splitn_gemm_i8_k2048_e256_sk1", 1 },
    // DET5 overflow hash-table builder (`L154` & generic runtime-K `hash_build`): MSL
    // `metal::atomic_compare_exchange_weak_explicit` takes `thread uint* expected` by pointer,
    // emitting 1 scalar 4-byte `alloca i32` (exact match with v1 `FUSED_MOE_MODE == 46`; promoted
    // to a register by AGX). All DET5 finalize shaders (`L158`, `L316`, generic) enforce 0 allocas.
    .{ "nax_int8_moe_det5_build_table", 1 },
    .{ "nax_int8_moe_det5_hash_build", 1 },
    // Prefill Coop B256 Stage-1 (`acc_g[16]`, `acc_u[16]`; `xq_row_off[2]` scalar-unrolled to 0 allocas)
    // and Stage-2 DET5 (`acc[16]` BM=32 / `acc[32]` BM=64), verbatim-v1-matched MPP accumulators.
    .{ "nax_int8_moe_coop_stage1_direct_b256_bf16", 2 },
    .{ "nax_int8_moe_coop_stage1_direct_b256_splitw_bf16", 2 },
    .{ "nax_int8_moe_coop_stage1_hint4l_ko32_f2_b256_bf16", 4 },
    .{ "nax_int8_moe_coop_stage1_hint4l_ko64_f1_b256_bf16", 2 },
    .{ "nax_int8_moe_coop_stage1_hint4v2_s16d16_ko32_f2_b256_bf16", 4 },
    .{ "nax_int8_moe_coop_stage1_hint4v2_s16d16_ko64_f1_b256_bf16", 2 },
    .{ "nax_int8_moe_coop_stage1_hint2v2_g8m5_ko32_f2_b256_bf16", 4 },
    .{ "nax_int8_moe_coop_stage1_hint2v2_g8m5_ko64_f1_b256_bf16", 2 },
    .{ "nax_int8_moe_coop_stage1_hint5v2_s16d16_ko32_f2_b256_bf16", 4 },
    .{ "nax_int8_moe_coop_stage1_hint5v2_s16d16_ko64_f1_b256_bf16", 2 },
    .{ "nax_int8_moe_coop_stage1_hint6v2_s16d16_ko32_f2_b256_bf16", 4 },
    .{ "nax_int8_moe_coop_stage1_hint6v2_s16d16_ko64_f1_b256_bf16", 2 },
    .{ "nax_int8_moe_coop_stage1_hint3v2_s16d16_ko32_f2_b256_bf16", 4 },
    .{ "nax_int8_moe_coop_stage1_hint3v2_s16d16_ko64_f1_b256_bf16", 2 },
    .{ "nax_int8_moe_coop_stage2_det5_rc_b256_bm32", 1 },
    .{ "nax_int8_moe_coop_stage2_det5_rc_b256_bm64", 1 },
    .{ "nax_int8_moe_coop_stage2_det5_rc_b256_hint4l_bm32", 1 },
    .{ "nax_int8_moe_coop_stage2_det5_rc_b256_hint4l_bm64", 1 },
    .{ "nax_int8_moe_coop_stage2_det5_rc_b256_hint4v2_s16d16_bm32", 1 },
    .{ "nax_int8_moe_coop_stage2_det5_rc_b256_hint4v2_s16d16_bm64", 1 },
    .{ "nax_int8_moe_coop_stage2_det5_rc_b256_hint2v2_g8m5_bm32", 1 },
    .{ "nax_int8_moe_coop_stage2_det5_rc_b256_hint2v2_g8m5_bm64", 1 },
    .{ "nax_int8_moe_coop_stage2_det5_rc_b256_hint5v2_s16d16_bm32", 1 },
    .{ "nax_int8_moe_coop_stage2_det5_rc_b256_hint5v2_s16d16_bm64", 1 },
    .{ "nax_int8_moe_coop_stage2_det5_rc_b256_hint6v2_s16d16_bm32", 1 },
    .{ "nax_int8_moe_coop_stage2_det5_rc_b256_hint6v2_s16d16_bm64", 1 },
    .{ "nax_int8_moe_coop_stage2_det5_rc_b256_hint3v2_s16d16_bm32", 1 },
    .{ "nax_int8_moe_coop_stage2_det5_rc_b256_hint3v2_s16d16_bm64", 1 },
    // Prefill Dense Stage-1 SwiGLU+Quant (`L129`, `FUSED_MOE_MODE==18`) & Pre-allocated Coop
    // Stage-1 (`L367`, `FUSED_MOE_MODE==20`): verbatim-v1-matched MPP accumulators
    // (`BM=32, BN=256, NSG=8 -> CAP=32`).
    .{ "nax_int8_moe_dense_stage1_swiglu_quant_b256_k2048_i512", 2 },
    .{ "nax_int8_moe_coop_stage1_pre_b256", 1 },
    // Cold HINT4L / HINTv2 MoE Stage-1 (`L167`, `HINT4_MOE_MODE==17`): verbatim-v1-matched
    // lane-0 store arrays (`ids_o[8]`, `v0_o[8]`, `v1_o[8]`, `src/hint4l/moe.metal:6699-6701`).
    .{ "nax_int8_hint4l_moe_s1_sorted_out_cold_bf16", 3 },
    .{ "nax_int8_hint4v2_s16d16_moe_s1_sorted_out_cold_bf16", 3 },
    .{ "nax_int8_hint2v2_g8m5_moe_s1_sorted_out_cold_bf16", 3 },
    .{ "nax_int8_hint5v2_s16d16_moe_s1_sorted_out_cold_bf16", 3 },
    .{ "nax_int8_hint6v2_s16d16_moe_s1_sorted_out_cold_bf16", 3 },
    .{ "nax_int8_hint3v2_s16d16_moe_s1_sorted_out_cold_bf16", 3 },
    // Wave 11 Hot BF16 NAX MoE Stage-1 (`MODE 24`) & Stage-2 (`MODE 25`): verbatim-v1-matched
    // MPP accumulators (`acc0..acc3[8]`, `BM_STEP=16, BN=64, NSG=4 -> CAP=8`; `tok_r0..3` scalarized to 0 allocas).
    .{ "nax_int8_hint4l_moe_hot_s1_ws_bf16", 4 },
    .{ "nax_int8_hint4v2_s16d16_moe_hot_s1_ws_bf16", 4 },
    .{ "nax_int8_hint2v2_g8m5_moe_hot_s1_ws_bf16", 4 },
    .{ "nax_int8_hint5v2_s16d16_moe_hot_s1_ws_bf16", 4 },
    .{ "nax_int8_hint6v2_s16d16_moe_hot_s1_ws_bf16", 4 },
    .{ "nax_int8_hint3v2_s16d16_moe_hot_s1_ws_bf16", 4 },
    .{ "nax_int8_hint4l_moe_hot_s2_ws_bf16", 4 },
    .{ "nax_int8_hint4v2_s16d16_moe_hot_s2_ws_bf16", 4 },
    .{ "nax_int8_hint2v2_g8m5_moe_hot_s2_ws_bf16", 4 },
    .{ "nax_int8_hint5v2_s16d16_moe_hot_s2_ws_bf16", 4 },
    .{ "nax_int8_hint6v2_s16d16_moe_hot_s2_ws_bf16", 4 },
    .{ "nax_int8_hint3v2_s16d16_moe_hot_s2_ws_bf16", 4 },
    // L278 (`HINT4_MOE_MODE == 37`, `hint4l_moe_regdirect_s2_sorted`): verbatim v1 kernel body
    // (`acc[8]`, `acc0[8]`, `acc1[8]`) kept untouched for identical AIR/speed; KGDAG refactor in #189.
    .{ "nax_int8_hint4l_moe_regdirect_s2_sorted_bf16", 3 },
    // Fixed float arrays, as v1 keeps them (the AIR keeps the alloca; a `cooperative_tensor<float>`
    // instead costs an opaque `get_element_pointer` call per access):
    // - `hc_prefill_write_down_split_inj_f16`: restored baseline (8 allocas; tracked in #187).
    // - `hc_prefill_down_split_{inj,noinj}_f16`: only the single MPP `float acc[32]` accumulator
    //   (all per-row arrays and FWHT256 `rot_v[8]` scalarized to 0 allocas).
    // - `hc_silu_quant_rf_part_*`: 0 allocas (scalarized FWHT256).
    // - `hc_smallm_down_splitk_f16_bm{32,64}` (`L268/L269/L307`, `HC_MODE==22`): 1 verbatim-v1-matched
    //   MPP `cooperative_tensor` `float acc[CAP]` accumulator array (`src/qwen4/hc.metal`).
    // - `hc_up_mix_prefill_from_h_*`: 2 (`float mix_acc[CAP]` + tail `bfloat h_reg[CAP]`).
    // - `dense_i8_fold_*`: 2 `qs_dense_i8_acc<32>` (full-tile and edge-tile bodies, `src/kernels/gemm.metal`).
    // - `dense_i8_narrow_*`: 1 `qs_dense_i8_acc<32>` (`src/w8a8/hint8_decode_narrow.metal`).
    .{ "hc_prefill_write_down_split_inj_f16", 8 },
    .{ "hc_prefill_down_split_inj_f16", 1 },
    .{ "hc_prefill_down_split_noinj_f16", 1 },
    .{ "hc_smallm_down_splitk_f16_bm32", 1 },
    .{ "hc_smallm_down_splitk_f16_bm64", 1 },
    .{ "hc_smallm_down_splitk_f16_bm32_sk16", 1 },
    .{ "hc_smallm_down_splitk_f16_bm64_sk16", 1 },
    .{ "hc_smallm_down_splitk_f16_bm64_sk8", 1 },
    .{ "hc_up_mix_prefill_from_h_bn128_swz1", 2 },
    .{ "dense_i8_fold_128x64_sg8_s3_k512_bf16", 2 },
    .{ "dense_i8_fold_128x64_sg8_s3_k2048_bf16", 2 },
    .{ "dense_i8_fold_128x64_sg8_s3_k4096_bf16", 2 },
    .{ "dense_i8_fold_64x128_sg8_s3_2d_k512_bf16", 2 },
    .{ "dense_i8_fold_64x128_sg8_s3_2d_k1024_bf16", 2 },
    .{ "dense_i8_fold_64x128_sg8_s3_2d_k2048_bf16", 2 },
    .{ "dense_i8_fold_64x128_sg8_s3_2d_k4096_bf16", 2 },
    .{ "dense_i8_fold_64x128_sg8_s4_2d_k2048_bf16", 2 },
    .{ "dense_i8_fold_64x128_sg8_s0_k1024_bf16", 2 },
    .{ "dense_i8_fold_64x128_sg8_s0_k2048_bf16", 2 },
    .{ "dense_i8_narrow_16x64_sg4_bf16", 1 },
    .{ "dense_i8_narrow_16x64_sg4_xsbm_bf16", 1 },
    // Migrated oQ4e / generic NAX BF16, BF16 QSA, and generic NAX INT8 kernels from
    // `feat/v2-composable-qwen4` (exact measured AGX-deferred mid-end allocas; all other
    // migrated kernels — including `nax_bf16_gemm_nt_bf16`, `nax_bf16_narrow_nt_bf16`,
    // `nax_bf16_moe_nt_*`, `nax_bf16_q4_row_inv_*`, `nax_bf16_sigtab_*`, `qsa_score_bf16`,
    // `qsa_int8_row_quant*`, `nax_int8_gemv_hint4l_g16_m1_bf16`, `nax_int8_moe_det_i32_finalize*`
    // — enforce 0 stack allocas).
    .{ "nax_bf16_gemm_q4_g64_bf16", 4 },
    .{ "nax_bf16_moe_q4_g64_bf16", 7 },
    .{ "nax_bf16_moe_q4_g64_scatter_det_i32", 4 },
    .{ "nax_int8_gemm_hint4l_g16_bf16", 2 },
    .{ "nax_int8_gemm_i8_b256f_bf16", 2 },
    .{ "nax_int8_moe_hint4l_g16_bf16", 2 },
    .{ "nax_int8_moe_hint4l_g16_scatter_det5", 2 },
    .{ "nax_int8_moe_hint4l_g16_scatter_det_i32", 2 },
    .{ "nax_int8_moe_i8_b256f_bf16", 2 },
    .{ "nax_int8_moe_i8_b256f_scatter_det5", 2 },
    .{ "nax_int8_moe_i8_b256f_scatter_det_i32", 2 },
    .{ "nax_int8_narrow_m16_bn64_bf16", 1 },
    .{ "qsa_gather_decode_merge_bf16", 3 },
    .{ "qsa_gather_decode_partial_bf16", 12 },
    .{ "qsa_gather_prefill_bf16", 2 },
    .{ "qsa_select_topk", 6 },
    // Package A NAX dense attention (`nax_attention.metal` verbatim MLX `NAXTile` + `<2 x float>`
    // mid-end AIR allocas; exact measured count per shader: 7 for all 8 dense NAX variants and
    // 8 for both 256-Q8 variants). All other 47 Package A shaders (`lane_*`, `qkv_mpp_*`,
    // `int8_quant_*`, `int8_vprep_*`, `flash_int8_*`) enforce 0 stack allocas.
    .{ "attn_dense_nax_dk128_dv128_wn1_bf16", 7 },
    .{ "attn_dense_nax_dk128_dv128_wn2_bf16", 7 },
    .{ "attn_dense_nax_dk192_dv128_wn1_bf16", 7 },
    .{ "attn_dense_nax_dk192_dv128_wn2_bf16", 7 },
    .{ "attn_dense_nax_dk128_dv128_wn1_f16", 7 },
    .{ "attn_dense_nax_dk128_dv128_wn2_f16", 7 },
    .{ "attn_dense_nax_dk192_dv128_wn1_f16", 7 },
    .{ "attn_dense_nax_dk192_dv128_wn2_f16", 7 },
    .{ "attn_dense_nax_256q8_wm4_bf16", 8 },
    .{ "attn_dense_nax_256q8_wm4_f16", 8 },
    // Package E F5a (`nax_int8` GEMV & MoE, 17 shipped graphs): 8 graphs enforce 0 allocas;
    // the 9 multi-M/MPP graphs below pin exact v1-matched accumulator arrays.
    .{ "nax_int8_f5a_moe_coop_map_bf16", 1 },
    .{ "nax_int8_f5a_gemv_s2_bf16_bf16_bm16", 2 },
    .{ "nax_int8_f5a_gemv_s2_bf16_f32_bm16", 2 },
    .{ "nax_int8_f5a_gemv_s2_f32_bf16_bm16", 2 },
    .{ "nax_int8_f5a_gemv_s2_f32_f32_bm16", 2 },
    .{ "nax_int8_f5a_gemv_smemx_bf16_f32_bm8", 1 },
    .{ "nax_int8_f5a_gemv_m3_bf16_bf16_bm16", 1 },
    .{ "nax_int8_f5a_s3_frot_bf16_bf16_bm16", 1 },
    .{ "nax_int8_f5a_s18_q4aff_stg_bf16_bf16_bf16", 1 },
    // DFlash2 sampled_select keeps the 4 verbatim-v1 `tid == 0` thread-local `[64]` sort/filter
    // staging arrays (`ord`, `sv`, `sp_e`, `kept`) off threadgroup SRAM.
    .{ "dflash2_sampled_select_bf16", 4 },
});

/// Optional exact LLVM IR alloca type pin (`= alloca <type>,`) for allowlisted shaders so a
/// silent size growth (e.g. `[32 x float]` -> `[64 x float]`) fails closed even at count == 1.
const STACK_ALLOCA_PINNED_TYPES = std.StaticStringMap([]const u8).initComptime(.{
    .{ "nax_int8_moe_router_topk_gate_prefill_i8_k2048_e256_k8_bf16", " = alloca [32 x float]," },
    .{ "nax_int8_moe_router_splitn_gemm_i8_k2048_e256_sk4", " = alloca [8 x float]," },
    .{ "nax_int8_moe_router_splitn_gemm_i8_k2048_e256_sk1", " = alloca [8 x float]," },
    .{ "nax_int8_moe_det5_build_table", " = alloca i32," },
    .{ "nax_int8_moe_det5_hash_build", " = alloca i32," },
    .{ "nax_int8_hint4l_moe_hot_s1_ws_bf16", " = alloca [8 x float]," },
    .{ "nax_int8_hint4v2_s16d16_moe_hot_s1_ws_bf16", " = alloca [8 x float]," },
    .{ "nax_int8_hint2v2_g8m5_moe_hot_s1_ws_bf16", " = alloca [8 x float]," },
    .{ "nax_int8_hint5v2_s16d16_moe_hot_s1_ws_bf16", " = alloca [8 x float]," },
    .{ "nax_int8_hint6v2_s16d16_moe_hot_s1_ws_bf16", " = alloca [8 x float]," },
    .{ "nax_int8_hint3v2_s16d16_moe_hot_s1_ws_bf16", " = alloca [8 x float]," },
    .{ "nax_int8_hint4l_moe_hot_s2_ws_bf16", " = alloca [8 x float]," },
    .{ "nax_int8_hint4v2_s16d16_moe_hot_s2_ws_bf16", " = alloca [8 x float]," },
    .{ "nax_int8_hint2v2_g8m5_moe_hot_s2_ws_bf16", " = alloca [8 x float]," },
    .{ "nax_int8_hint5v2_s16d16_moe_hot_s2_ws_bf16", " = alloca [8 x float]," },
    .{ "nax_int8_hint6v2_s16d16_moe_hot_s2_ws_bf16", " = alloca [8 x float]," },
    .{ "nax_int8_hint3v2_s16d16_moe_hot_s2_ws_bf16", " = alloca [8 x float]," },
    .{ "nax_int8_hint4l_moe_regdirect_s2_sorted_bf16", " = alloca [8 x float]," },
    .{ "nax_int8_moe_coop_stage1_direct_b256_bf16", " = alloca [16 x float]," },
    .{ "nax_int8_moe_coop_stage1_direct_b256_splitw_bf16", " = alloca [16 x float]," },
    .{ "nax_int8_moe_coop_stage1_hint4l_ko32_f2_b256_bf16", " = alloca [8 x float]," },
    .{ "nax_int8_moe_coop_stage1_hint4l_ko64_f1_b256_bf16", " = alloca [16 x float]," },
    .{ "nax_int8_moe_coop_stage1_hint4v2_s16d16_ko32_f2_b256_bf16", " = alloca [8 x float]," },
    .{ "nax_int8_moe_coop_stage1_hint4v2_s16d16_ko64_f1_b256_bf16", " = alloca [16 x float]," },
    .{ "nax_int8_moe_coop_stage1_hint2v2_g8m5_ko32_f2_b256_bf16", " = alloca [8 x float]," },
    .{ "nax_int8_moe_coop_stage1_hint2v2_g8m5_ko64_f1_b256_bf16", " = alloca [16 x float]," },
    .{ "nax_int8_moe_coop_stage1_hint5v2_s16d16_ko32_f2_b256_bf16", " = alloca [8 x float]," },
    .{ "nax_int8_moe_coop_stage1_hint5v2_s16d16_ko64_f1_b256_bf16", " = alloca [16 x float]," },
    .{ "nax_int8_moe_coop_stage1_hint6v2_s16d16_ko32_f2_b256_bf16", " = alloca [8 x float]," },
    .{ "nax_int8_moe_coop_stage1_hint6v2_s16d16_ko64_f1_b256_bf16", " = alloca [16 x float]," },
    .{ "nax_int8_moe_coop_stage1_hint3v2_s16d16_ko32_f2_b256_bf16", " = alloca [8 x float]," },
    .{ "nax_int8_moe_coop_stage1_hint3v2_s16d16_ko64_f1_b256_bf16", " = alloca [16 x float]," },
    .{ "nax_int8_moe_coop_stage2_det5_rc_b256_bm32", " = alloca [16 x float]," },
    .{ "nax_int8_moe_coop_stage2_det5_rc_b256_bm64", " = alloca [32 x float]," },
    .{ "nax_int8_moe_coop_stage2_det5_rc_b256_hint4l_bm32", " = alloca [16 x float]," },
    .{ "nax_int8_moe_coop_stage2_det5_rc_b256_hint4l_bm64", " = alloca [32 x float]," },
    .{ "nax_int8_moe_coop_stage2_det5_rc_b256_hint4v2_s16d16_bm32", " = alloca [16 x float]," },
    .{ "nax_int8_moe_coop_stage2_det5_rc_b256_hint4v2_s16d16_bm64", " = alloca [32 x float]," },
    .{ "nax_int8_moe_coop_stage2_det5_rc_b256_hint2v2_g8m5_bm32", " = alloca [16 x float]," },
    .{ "nax_int8_moe_coop_stage2_det5_rc_b256_hint2v2_g8m5_bm64", " = alloca [32 x float]," },
    .{ "nax_int8_moe_coop_stage2_det5_rc_b256_hint5v2_s16d16_bm32", " = alloca [16 x float]," },
    .{ "nax_int8_moe_coop_stage2_det5_rc_b256_hint5v2_s16d16_bm64", " = alloca [32 x float]," },
    .{ "nax_int8_moe_coop_stage2_det5_rc_b256_hint6v2_s16d16_bm32", " = alloca [16 x float]," },
    .{ "nax_int8_moe_coop_stage2_det5_rc_b256_hint6v2_s16d16_bm64", " = alloca [32 x float]," },
    .{ "nax_int8_moe_coop_stage2_det5_rc_b256_hint3v2_s16d16_bm32", " = alloca [16 x float]," },
    .{ "nax_int8_moe_coop_stage2_det5_rc_b256_hint3v2_s16d16_bm64", " = alloca [32 x float]," },
    .{ "nax_int8_moe_dense_stage1_swiglu_quant_b256_k2048_i512", " = alloca [32 x float]," },
    .{ "hc_prefill_down_split_inj_f16", " = alloca [32 x float]," },
    .{ "hc_prefill_down_split_noinj_f16", " = alloca [32 x float]," },
    .{ "dense_i8_fold_128x64_sg8_s3_k512_bf16", " = alloca [32 x float]," },
    .{ "dense_i8_fold_128x64_sg8_s3_k2048_bf16", " = alloca [32 x float]," },
    .{ "dense_i8_fold_128x64_sg8_s3_k4096_bf16", " = alloca [32 x float]," },
    .{ "dense_i8_fold_64x128_sg8_s3_2d_k512_bf16", " = alloca [32 x float]," },
    .{ "dense_i8_fold_64x128_sg8_s3_2d_k1024_bf16", " = alloca [32 x float]," },
    .{ "dense_i8_fold_64x128_sg8_s3_2d_k2048_bf16", " = alloca [32 x float]," },
    .{ "dense_i8_fold_64x128_sg8_s3_2d_k4096_bf16", " = alloca [32 x float]," },
    .{ "dense_i8_fold_64x128_sg8_s4_2d_k2048_bf16", " = alloca [32 x float]," },
    .{ "dense_i8_fold_64x128_sg8_s0_k1024_bf16", " = alloca [32 x float]," },
    .{ "dense_i8_fold_64x128_sg8_s0_k2048_bf16", " = alloca [32 x float]," },
    .{ "dense_i8_narrow_16x64_sg4_bf16", " = alloca [32 x float]," },
    .{ "dense_i8_narrow_16x64_sg4_xsbm_bf16", " = alloca [32 x float]," },
    .{ "nax_int8_f5a_moe_coop_map_bf16", " = alloca [32 x float]," },
    .{ "nax_int8_f5a_gemv_s2_bf16_bf16_bm16", " = alloca [16 x float]," },
    .{ "nax_int8_f5a_gemv_s2_bf16_f32_bm16", " = alloca [16 x float]," },
    .{ "nax_int8_f5a_gemv_s2_f32_bf16_bm16", " = alloca [16 x float]," },
    .{ "nax_int8_f5a_gemv_s2_f32_f32_bm16", " = alloca [16 x float]," },
    .{ "nax_int8_f5a_gemv_smemx_bf16_f32_bm8", " = alloca [8 x float]," },
    .{ "nax_int8_f5a_gemv_m3_bf16_bf16_bm16", " = alloca [16 x float]," },
    .{ "nax_int8_f5a_s3_frot_bf16_bf16_bm16", " = alloca [16 x float]," },
    .{ "nax_int8_f5a_s18_q4aff_stg_bf16_bf16_bf16", " = alloca [16 x float]," },
});

/// Shader families whose every variant keeps the same array.
const PrefixAllocaBudget = struct { prefix: []const u8, count: usize, pinned_type: []const u8 };
const PREFIX_ALLOCA_BUDGETS = [_]PrefixAllocaBudget{
    // Split-K DenseInt8FoldCore producers keep the exact 2 `float[32]` fold accumulators (full + edge) as SPLIT=1.
    .{ .prefix = "dense_i8_fold_", .count = 2, .pinned_type = " = alloca [32 x float]," },
    // NaxW8A16Core B256F keeps the exact 1 `float[16]` accumulator matching v1 `hint8_w8a16_b256.metal`
    // (HW RF row-scale variants `nax_int8_w8a16_hw_*` and `dense_splitk_reduce_*` enforce 0 allocas).
    .{ .prefix = "nax_int8_w8a16_b256_", .count = 1, .pinned_type = " = alloca [16 x float]," },
    .{ .prefix = "nax_int8_w8a16_rot_", .count = 1, .pinned_type = " = alloca [16 x float]," },
};

fn prefixAllocaBudget(id: []const u8) ?PrefixAllocaBudget {
    for (PREFIX_ALLOCA_BUDGETS) |p| {
        if (std.mem.startsWith(u8, id, p.prefix)) return p;
    }
    return null;
}

fn stackAllocaBudget(id: []const u8) usize {
    if (prefixAllocaBudget(id)) |p| return p.count;
    return STACK_ALLOCA_BUDGETS.get(id) orelse 0;
}

fn stackAllocaPinnedType(id: []const u8) ?[]const u8 {
    if (prefixAllocaBudget(id)) |p| return p.pinned_type;
    return STACK_ALLOCA_PINNED_TYPES.get(id);
}

/// Served QSA kernels whose #146 nondeterministic stack-spill fix is proven statically by
/// Metal 4.0 AIR having zero stack `alloca`s (must stay in the compiled manifest and never
/// enter `STACK_ALLOCA_BUDGETS` / `PREFIX_ALLOCA_BUDGETS`).
const REQUIRED_ZERO_ALLOCA_SHADERS = [_][]const u8{
    "qsa_tree_dec_solo_multiq_w2_bf16",
    "qsa_tree_dec_solo_multiq_w3_bf16",
    "qsa_tree_dec_solo_multiq_w4_bf16",
    "qsa_tree_dec_solo_multiq_w5_bf16",
    "qsa_tree_dec_solo_multiq_w6_bf16",
    "qsa_tree_dec_solo_multiq_w8_bf16",
    "qsa_decode_parts_tree_gqa8_ch32_bf16",
};

fn verifyRequiredZeroAllocaShaders(specs: []const ShaderSpec) !void {
    for (REQUIRED_ZERO_ALLOCA_SHADERS) |req| {
        if (stackAllocaBudget(req) != 0) {
            std.debug.print(
                "[turbonax-air-check] FAIL (required-zero-alloca): '{s}' must have budget 0 (got {d})\n",
                .{ req, stackAllocaBudget(req) },
            );
            return error.RequiredZeroAllocaShaderAllowlisted;
        }
        var found = false;
        for (specs) |s| {
            if (std.mem.eql(u8, s.id, req)) {
                found = true;
                break;
            }
        }
        if (!found) {
            std.debug.print(
                "[turbonax-air-check] FAIL (required-zero-alloca): '{s}' missing from generated shader manifest\n",
                .{req},
            );
            return error.RequiredZeroAllocaShaderMissing;
        }
    }
}

const AirProof = struct {
    name: []const u8,
    filename: []const u8,
    k_marker: []const u8,
    gen_fn: []const u8,
    dir_fn: []const u8,
    direct_tail: []const u8,
    mut_needle: []const u8,
    mut_replacement: []const u8,
    file_gen: []const u8,
    file_dir: []const u8,
    file_mut: []const u8,
};

const TURBONAX_AIR_PROOFS = [_]AirProof{
    // Proof 1: HINT8 Decode GEMV BM=1 (`PAIR=true`, `tnx_hint8_gemv_blk_fast3` counterpart).
    .{
        .name = "nax_int8_gemv_i8_b256f_m1_bf16",
        .filename = "nax_int8_gemv_i8_b256f_m1_bf16_metal.metal",
        .k_marker = "QS_KERNEL qs_fus__nax_int8_gemv_i8_b256f_m1_bf16(",
        .gen_fn = "qs_fus__nax_int8_gemv_i8_b256f_m1_bf16",
        .dir_fn = "qs_direct__nax_int8_gemv_i8_b256f_m1_bf16",
        .direct_tail =
        \\struct QsDirectNaxInt8GemvM1Binding {
        \\    typedef ::qs_gen__nax_int8_gemv_i8_b256f_m1_bf16__metal::Binding::Tile Tile;
        \\    typedef ::qs_hooks::Bf16DenseActLoader act_t;
        \\    typedef ::qs_hooks::Int8TileWeightLoader weight_t;
        \\    typedef ::qs_hooks::W8a16B256fScaleFold k_fold_t;
        \\    typedef ::qs_hooks::NaxStoreBf16 store_t;
        \\};
        \\QS_KERNEL qs_direct__nax_int8_gemv_i8_b256f_m1_bf16(
        \\    QS_BUF_IN(qs_bf16, qs__op_x_in, 0),
        \\    QS_BUF_IN(qs_i8, qs__op_w_q, 1),
        \\    QS_BUF_IN(float, qs__op_w_s, 2),
        \\    QS_BUF_OUT(qs_bf16, qs__op_y_out, 3),
        \\    QS_PARAM(::qs_gen__nax_int8_gemv_i8_b256f_m1_bf16__metal::Params, qs__params, 4)
        \\    QS_METAL_MIN_ATTRS
        \\) {
        \\    ::qs_gen__nax_int8_gemv_i8_b256f_m1_bf16__metal::Bindings qs__b = { qs__op_x_in, qs__op_w_q, qs__op_w_s, qs__op_y_out };
        \\    const ::qs_gen__nax_int8_gemv_i8_b256f_m1_bf16__metal::Params qs__p_eff = {
        \\        qs__params.qs__op_m_dim,
        \\        is_function_constant_defined(qs__fc__nax_int8_gemv_i8_b256f_m1_bf16__n_dim) ? qs__fc__nax_int8_gemv_i8_b256f_m1_bf16__n_dim : qs__params.qs__op_n_dim,
        \\        is_function_constant_defined(qs__fc__nax_int8_gemv_i8_b256f_m1_bf16__k_dim) ? qs__fc__nax_int8_gemv_i8_b256f_m1_bf16__k_dim : qs__params.qs__op_k_dim
        \\    };
        \\    ::qs_cores::NaxInt8GemvCore::template run<QsDirectNaxInt8GemvM1Binding>(qs__b, qs__p_eff QS_METAL_MIN_PASS_ATTRS);
        \\}
        \\
        ,
        .mut_needle = "bfloat(val);",
        .mut_replacement = "bfloat(val + 1.0f);",
        .file_gen = "air_int8_gemv_m1_gen.metal",
        .file_dir = "air_int8_gemv_m1_dir.metal",
        .file_mut = "air_int8_gemv_m1_mut.metal",
    },
    // Proof 2: HINT8 Decode GEMV BM=4 (`PAIR=false`, `tnx_hint8_gemv_blk_nsg4` counterpart).
    .{
        .name = "nax_int8_gemv_i8_b256f_m4_bf16",
        .filename = "nax_int8_gemv_i8_b256f_m4_bf16_metal.metal",
        .k_marker = "QS_KERNEL qs_fus__nax_int8_gemv_i8_b256f_m4_bf16(",
        .gen_fn = "qs_fus__nax_int8_gemv_i8_b256f_m4_bf16",
        .dir_fn = "qs_direct__nax_int8_gemv_i8_b256f_m4_bf16",
        .direct_tail =
        \\struct QsDirectNaxInt8GemvM4Binding {
        \\    typedef ::qs_gen__nax_int8_gemv_i8_b256f_m4_bf16__metal::Binding::Tile Tile;
        \\    typedef ::qs_hooks::Bf16DenseActLoader act_t;
        \\    typedef ::qs_hooks::Int8TileWeightLoader weight_t;
        \\    typedef ::qs_hooks::W8a16B256fScaleFold k_fold_t;
        \\    typedef ::qs_hooks::NaxStoreBf16 store_t;
        \\};
        \\QS_KERNEL qs_direct__nax_int8_gemv_i8_b256f_m4_bf16(
        \\    QS_BUF_IN(qs_bf16, qs__op_x_in, 0),
        \\    QS_BUF_IN(qs_i8, qs__op_w_q, 1),
        \\    QS_BUF_IN(float, qs__op_w_s, 2),
        \\    QS_BUF_OUT(qs_bf16, qs__op_y_out, 3),
        \\    QS_PARAM(::qs_gen__nax_int8_gemv_i8_b256f_m4_bf16__metal::Params, qs__params, 4)
        \\    QS_METAL_MIN_ATTRS
        \\) {
        \\    ::qs_gen__nax_int8_gemv_i8_b256f_m4_bf16__metal::Bindings qs__b = { qs__op_x_in, qs__op_w_q, qs__op_w_s, qs__op_y_out };
        \\    const ::qs_gen__nax_int8_gemv_i8_b256f_m4_bf16__metal::Params qs__p_eff = {
        \\        qs__params.qs__op_m_dim,
        \\        is_function_constant_defined(qs__fc__nax_int8_gemv_i8_b256f_m4_bf16__n_dim) ? qs__fc__nax_int8_gemv_i8_b256f_m4_bf16__n_dim : qs__params.qs__op_n_dim,
        \\        is_function_constant_defined(qs__fc__nax_int8_gemv_i8_b256f_m4_bf16__k_dim) ? qs__fc__nax_int8_gemv_i8_b256f_m4_bf16__k_dim : qs__params.qs__op_k_dim
        \\    };
        \\    ::qs_cores::NaxInt8GemvCore::template run<QsDirectNaxInt8GemvM4Binding>(qs__b, qs__p_eff QS_METAL_MIN_PASS_ATTRS);
        \\}
        \\
        ,
        .mut_needle = "bfloat(val);",
        .mut_replacement = "bfloat(val + 1.0f);",
        .file_gen = "air_int8_gemv_m4_gen.metal",
        .file_dir = "air_int8_gemv_m4_dir.metal",
        .file_mut = "air_int8_gemv_m4_mut.metal",
    },
    // Proof 3: HINT8 Decode GEMV BM=12 (`PAIR=false`, max verify BM `tnx_hint8_gemv_blk_nsg4` counterpart).
    .{
        .name = "nax_int8_gemv_i8_b256f_m12_bf16",
        .filename = "nax_int8_gemv_i8_b256f_m12_bf16_metal.metal",
        .k_marker = "QS_KERNEL qs_fus__nax_int8_gemv_i8_b256f_m12_bf16(",
        .gen_fn = "qs_fus__nax_int8_gemv_i8_b256f_m12_bf16",
        .dir_fn = "qs_direct__nax_int8_gemv_i8_b256f_m12_bf16",
        .direct_tail =
        \\struct QsDirectNaxInt8GemvM12Binding {
        \\    typedef ::qs_gen__nax_int8_gemv_i8_b256f_m12_bf16__metal::Binding::Tile Tile;
        \\    typedef ::qs_hooks::Bf16DenseActLoader act_t;
        \\    typedef ::qs_hooks::Int8TileWeightLoader weight_t;
        \\    typedef ::qs_hooks::W8a16B256fScaleFold k_fold_t;
        \\    typedef ::qs_hooks::NaxStoreBf16 store_t;
        \\};
        \\QS_KERNEL qs_direct__nax_int8_gemv_i8_b256f_m12_bf16(
        \\    QS_BUF_IN(qs_bf16, qs__op_x_in, 0),
        \\    QS_BUF_IN(qs_i8, qs__op_w_q, 1),
        \\    QS_BUF_IN(float, qs__op_w_s, 2),
        \\    QS_BUF_OUT(qs_bf16, qs__op_y_out, 3),
        \\    QS_PARAM(::qs_gen__nax_int8_gemv_i8_b256f_m12_bf16__metal::Params, qs__params, 4)
        \\    QS_METAL_MIN_ATTRS
        \\) {
        \\    ::qs_gen__nax_int8_gemv_i8_b256f_m12_bf16__metal::Bindings qs__b = { qs__op_x_in, qs__op_w_q, qs__op_w_s, qs__op_y_out };
        \\    const ::qs_gen__nax_int8_gemv_i8_b256f_m12_bf16__metal::Params qs__p_eff = {
        \\        qs__params.qs__op_m_dim,
        \\        is_function_constant_defined(qs__fc__nax_int8_gemv_i8_b256f_m12_bf16__n_dim) ? qs__fc__nax_int8_gemv_i8_b256f_m12_bf16__n_dim : qs__params.qs__op_n_dim,
        \\        is_function_constant_defined(qs__fc__nax_int8_gemv_i8_b256f_m12_bf16__k_dim) ? qs__fc__nax_int8_gemv_i8_b256f_m12_bf16__k_dim : qs__params.qs__op_k_dim
        \\    };
        \\    ::qs_cores::NaxInt8GemvCore::template run<QsDirectNaxInt8GemvM12Binding>(qs__b, qs__p_eff QS_METAL_MIN_PASS_ATTRS);
        \\}
        \\
        ,
        .mut_needle = "bfloat(val);",
        .mut_replacement = "bfloat(val + 1.0f);",
        .file_gen = "air_int8_gemv_m12_gen.metal",
        .file_dir = "air_int8_gemv_m12_dir.metal",
        .file_mut = "air_int8_gemv_m12_mut.metal",
    },
    // Proof 4: MoE SwiGLU + FWHT-256 Row Transform (`Fwht256RowCore`, `hint8_moe_swiglu_rot` counterpart).
    .{
        .name = "nax_int8_moe_swiglu_rot_512_bf16",
        .filename = "nax_int8_moe_swiglu_rot_512_bf16_metal.metal",
        .k_marker = "QS_KERNEL qs_fus__nax_int8_moe_swiglu_rot_512_bf16(",
        .gen_fn = "qs_fus__nax_int8_moe_swiglu_rot_512_bf16",
        .dir_fn = "qs_direct__nax_int8_moe_swiglu_rot_512_bf16",
        .direct_tail =
        \\struct QsDirectFwht256SwigluRotBinding {
        \\    typedef ::qs_hooks::SwigluBf16PairLoader in_t;
        \\    typedef ::qs_hooks::Bf16Vec4PairStore store_t;
        \\};
        \\QS_KERNEL qs_direct__nax_int8_moe_swiglu_rot_512_bf16(
        \\    QS_BUF_IN(qs_bf16, qs__op_y1, 0),
        \\    QS_BUF_OUT(qs_bf16, qs__op_act_rot, 1),
        \\    QS_PARAM(::qs_gen__nax_int8_moe_swiglu_rot_512_bf16__metal::Params, qs__params, 2)
        \\    QS_METAL_MIN_ATTRS
        \\) {
        \\    ::qs_gen__nax_int8_moe_swiglu_rot_512_bf16__metal::Bindings qs__b = { qs__op_y1, qs__op_act_rot };
        \\    ::qs_cores::Fwht256RowCore::template run<QsDirectFwht256SwigluRotBinding>(qs__b, qs__params QS_METAL_MIN_PASS_ATTRS);
        \\}
        \\
        ,
        .mut_needle = "bfloat(v0), bfloat(v1), bfloat(v2), bfloat(v3)",
        .mut_replacement = "bfloat(v0 + 1.0f), bfloat(v1), bfloat(v2), bfloat(v3)",
        .file_gen = "air_moe_swiglu_rot_gen.metal",
        .file_dir = "air_moe_swiglu_rot_dir.metal",
        .file_mut = "air_moe_swiglu_rot_mut.metal",
    },
    // Proof 7: Fused MoE Prologue (`MoeRotRouterGateCore` + chained `Fwht256TransformHook` + `RouterGateLogitsStoreHook`).
    .{
        .name = "nax_int8_moe_rot_router_gate_k2048_e256_bf16",
        .filename = "nax_int8_moe_rot_router_gate_k2048_e256_bf16_metal.metal",
        .k_marker = "QS_KERNEL qs_fus__nax_int8_moe_rot_router_gate_k2048_e256_bf16(",
        .gen_fn = "qs_fus__nax_int8_moe_rot_router_gate_k2048_e256_bf16",
        .dir_fn = "qs_direct__nax_int8_moe_rot_router_gate_k2048_e256_bf16",
        .direct_tail =
        \\struct QsDirectMoeRotRouterGateBinding {
        \\    typedef ::QsChain<::QsIdentityHook, ::qs_hooks::RotRouterGateInputLoader, ::qs_hooks::Fwht256TransformHook> in_t;
        \\    typedef ::QsChain<::qs_hooks::RouterGateLogitsStoreHook, ::qs_hooks::XRotBf16Vec8Store, ::QsIdentityHook> store_t;
        \\};
        \\QS_KERNEL qs_direct__nax_int8_moe_rot_router_gate_k2048_e256_bf16(
        \\    QS_BUF_IN(qs_bf16, qs__op_x_in, 0),
        \\    QS_BUF_IN(qs_bf16, qs__op_w_r, 1),
        \\    QS_BUF_IN(qs_bf16, qs__op_w_sg, 2),
        \\    QS_BUF_OUT(qs_bf16, qs__op_r_logits, 3),
        \\    QS_BUF_OUT(qs_bf16, qs__op_sg_logit, 4),
        \\    QS_BUF_OUT(qs_bf16, qs__op_x_rot, 5),
        \\    QS_PARAM(::qs_gen__nax_int8_moe_rot_router_gate_k2048_e256_bf16__metal::Params, qs__params, 6)
        \\    QS_METAL_MIN_ATTRS
        \\) {
        \\    alignas(16) threadgroup qs_u8 qs__tg_smem[::qs_cores::MoeRotRouterGateCore::template smem_bytes<QsDirectMoeRotRouterGateBinding>()];
        \\    ::qs_gen__nax_int8_moe_rot_router_gate_k2048_e256_bf16__metal::Bindings qs__b = { qs__op_x_in, qs__op_w_r, qs__op_w_sg, qs__op_r_logits, qs__op_sg_logit, qs__op_x_rot };
        \\    ::qs_cores::MoeRotRouterGateCore::template run<QsDirectMoeRotRouterGateBinding>(qs__b, qs__params, qs__tg_smem QS_METAL_MIN_PASS_ATTRS);
        \\}
        \\
        ,
        .mut_needle = "sg[m] = bfloat(val);",
        .mut_replacement = "sg[m] = bfloat(val + 1.0f);",
        .file_gen = "air_moe_rot_router_gate_gen.metal",
        .file_dir = "air_moe_rot_router_gate_dir.metal",
        .file_mut = "air_moe_rot_router_gate_mut.metal",
    },
    // Proof 7b: Fused MoE Prologue on the stored `[E, K]` router matrix (`MoeRotRouterGateEkCore`).
    .{
        .name = "nax_int8_moe_rot_router_gate_ek_e256_k2048_bf16",
        .filename = "nax_int8_moe_rot_router_gate_ek_e256_k2048_bf16_metal.metal",
        .k_marker = "QS_KERNEL qs_fus__nax_int8_moe_rot_router_gate_ek_e256_k2048_bf16(",
        .gen_fn = "qs_fus__nax_int8_moe_rot_router_gate_ek_e256_k2048_bf16",
        .dir_fn = "qs_direct__nax_int8_moe_rot_router_gate_ek_e256_k2048_bf16",
        .direct_tail =
        \\struct QsDirectMoeRotRouterGateEkBinding {
        \\    typedef ::QsChain<::QsIdentityHook, ::qs_hooks::RotRouterGateEkInputLoader, ::qs_hooks::Fwht256TransformHook> in_t;
        \\    typedef ::QsChain<::qs_hooks::RouterGateLogitsStoreHook, ::qs_hooks::XRotBf16Vec8Store, ::QsIdentityHook> store_t;
        \\};
        \\constant constexpr ::qs_gen__nax_int8_moe_rot_router_gate_ek_e256_k2048_bf16__metal::Params qs__direct_empty_params__rot_router_gate_ek = { 0u };
        \\QS_KERNEL qs_direct__nax_int8_moe_rot_router_gate_ek_e256_k2048_bf16(
        \\    QS_BUF_IN(qs_bf16, qs__op_x_in, 0),
        \\    QS_BUF_IN(qs_bf16, qs__op_w_r, 1),
        \\    QS_BUF_IN(qs_bf16, qs__op_w_sg, 2),
        \\    QS_BUF_OUT(qs_bf16, qs__op_r_logits, 3),
        \\    QS_BUF_OUT(qs_bf16, qs__op_sg_logit, 4),
        \\    QS_BUF_OUT(qs_bf16, qs__op_x_rot, 5)
        \\    QS_METAL_MIN_ATTRS
        \\) {
        \\    ::qs_gen__nax_int8_moe_rot_router_gate_ek_e256_k2048_bf16__metal::Bindings qs__b = { qs__op_x_in, qs__op_w_r, qs__op_w_sg, qs__op_r_logits, qs__op_sg_logit, qs__op_x_rot };
        \\    ::qs_cores::MoeRotRouterGateEkCore::template run<QsDirectMoeRotRouterGateEkBinding>(qs__b, qs__direct_empty_params__rot_router_gate_ek QS_METAL_MIN_PASS_ATTRS);
        \\}
        \\
        ,
        .mut_needle = "sum += metal::simd_broadcast(acc, g);",
        .mut_replacement = "sum += metal::simd_broadcast(acc, g) + 1.0f;",
        .file_gen = "air_moe_rot_router_gate_ek_gen.metal",
        .file_dir = "air_moe_rot_router_gate_ek_dir.metal",
        .file_mut = "air_moe_rot_router_gate_ek_mut.metal",
    },
    // Proof 8: QSA Prep Indexer Q (`QsaPrepIdxQCore` + chained `QsaIdxQSliceLoader` -> `QsaRmsNormRope64Hook`).
    .{
        .name = "qsa_prep_idx_q_bf16",
        .filename = "qsa_prep_idx_q_bf16_metal.metal",
        .k_marker = "QS_KERNEL qs_fus__qsa_prep_idx_q_bf16(",
        .gen_fn = "qs_fus__qsa_prep_idx_q_bf16",
        .dir_fn = "qs_direct__qsa_prep_idx_q_bf16",
        .direct_tail =
        \\struct QsDirectQsaPrepIdxQBinding {
        \\    typedef ::QsChain<::QsIdentityHook, ::qs_hooks::QsaIdxQSliceLoader, ::qs_hooks::QsaRmsNormRope64Hook> in_t;
        \\    typedef ::qs_hooks::QsaIdxQTransposeStore store_t;
        \\};
        \\QS_KERNEL qs_direct__qsa_prep_idx_q_bf16(
        \\    QS_BUF_IN(qs_bf16, qs__op_qk, 0),
        \\    QS_BUF_IN(qs_bf16, qs__op_q_norm, 1),
        \\    QS_BUF_IN(qs_i32, qs__op_pos, 2),
        \\    QS_BUF_OUT(qs_bf16, qs__op_out, 3),
        \\    QS_PARAM(::qs_gen__qsa_prep_idx_q_bf16__metal::Params, qs__params, 4)
        \\    QS_METAL_MIN_ATTRS
        \\) {
        \\    ::qs_gen__qsa_prep_idx_q_bf16__metal::Bindings qs__b = { qs__op_qk, qs__op_q_norm, qs__op_pos, qs__op_out };
        \\    const ::qs_gen__qsa_prep_idx_q_bf16__metal::Params qs__p_eff = {
        \\        qs__params.qs__op_n_q,
        \\        is_function_constant_defined(qs__fc__qsa_prep_idx_q_bf16__rope_dims) ? qs__fc__qsa_prep_idx_q_bf16__rope_dims : qs__params.qs__op_rope_dims,
        \\        qs__params.qs__op_rope_theta,
        \\        qs__params.qs__op_eps,
        \\        is_function_constant_defined(qs__fc__qsa_prep_idx_q_bf16__use_offset) ? qs__fc__qsa_prep_idx_q_bf16__use_offset : qs__params.qs__op_use_offset,
        \\        qs__params.qs__op_offset,
        \\        is_function_constant_defined(qs__fc__qsa_prep_idx_q_bf16__qk_s1) ? qs__fc__qsa_prep_idx_q_bf16__qk_s1 : qs__params.qs__op_qk_s1,
        \\        is_function_constant_defined(qs__fc__qsa_prep_idx_q_bf16__qk_s2) ? qs__fc__qsa_prep_idx_q_bf16__qk_s2 : qs__params.qs__op_qk_s2,
        \\        is_function_constant_defined(qs__fc__qsa_prep_idx_q_bf16__pos_s0) ? qs__fc__qsa_prep_idx_q_bf16__pos_s0 : qs__params.qs__op_pos_s0
        \\    };
        \\    ::qs_cores::QsaPrepIdxQCore::template run<QsDirectQsaPrepIdxQBinding>(qs__b, qs__p_eff QS_METAL_MIN_PASS_ATTRS);
        \\}
        \\
        ,
        .mut_needle = "out[out_base + lane] = bfloat(v0);",
        .mut_replacement = "out[out_base + lane] = bfloat(v0 + 1.0f);",
        .file_gen = "air_qsa_prep_idx_q_gen.metal",
        .file_dir = "air_qsa_prep_idx_q_dir.metal",
        .file_mut = "air_qsa_prep_idx_q_mut.metal",
    },
    // Proof 9: QSA KV Prep 256 Block-Packed (`QsaKvPrep256Core` + `QsaKvBlockPackedStore`).
    .{
        .name = "qsa_kvprep_256_blk_bf16",
        .filename = "qsa_kvprep_256_blk_bf16_metal.metal",
        .k_marker = "QS_KERNEL qs_fus__qsa_kvprep_256_blk_bf16(",
        .gen_fn = "qs_fus__qsa_kvprep_256_blk_bf16",
        .dir_fn = "qs_direct__qsa_kvprep_256_blk_bf16",
        .direct_tail =
        \\struct QsDirectQsaKvPrep256BlkBinding {
        \\    typedef ::qs_hooks::QsaKvPrepBf16Loader in_t;
        \\    typedef ::qs_hooks::QsaKvBlockPackedStore store_t;
        \\};
        \\QS_KERNEL qs_direct__qsa_kvprep_256_blk_bf16(
        \\    QS_BUF_IN(qs_bf16, qs__op_k, 0),
        \\    QS_BUF_IN(qs_bf16, qs__op_v, 1),
        \\    QS_BUF_IN(float, qs__op_k_mu, 2),
        \\    QS_BUF_IN(float, qs__op_vm, 3),
        \\    QS_BUF_OUT(qs_i8, qs__op_kq, 4),
        \\    QS_BUF_OUT(float, qs__op_ks, 5),
        \\    QS_BUF_OUT(qs_i8, qs__op_vq, 6),
        \\    QS_PARAM(::qs_gen__qsa_kvprep_256_blk_bf16__metal::Params, qs__params, 7)
        \\    QS_METAL_MIN_ATTRS
        \\) {
        \\    ::qs_gen__qsa_kvprep_256_blk_bf16__metal::Bindings qs__b = { qs__op_k, qs__op_v, qs__op_k_mu, qs__op_vm, qs__op_kq, qs__op_ks, qs__op_vq };
        \\    ::qs_cores::QsaKvPrep256Core::template run<QsDirectQsaKvPrep256BlkBinding>(qs__b, qs__params QS_METAL_MIN_PASS_ATTRS);
        \\}
        \\
        ,
        .mut_needle = "const float ksc = qs_floor_scale_f32(amax, 1e-20f) / 127.0f;",
        .mut_replacement = "const float ksc = qs_floor_scale_f32(amax, 1e-20f) / 63.0f;",
        .file_gen = "air_qsa_kvprep_blk_gen.metal",
        .file_dir = "air_qsa_kvprep_blk_dir.metal",
        .file_mut = "air_qsa_kvprep_blk_mut.metal",
    },
    // Proof 10: QSA NAX INT8 Block Scorer (`QsaScoreI8NaxCore`, `groups/common/mpp.metal`).
    .{
        .name = "qsa_score_i8_nax_nsg4_f16",
        .filename = "qsa_score_i8_nax_nsg4_f16_metal.metal",
        .k_marker = "QS_KERNEL qs_fus__qsa_score_i8_nax_nsg4_f16(",
        .gen_fn = "qs_fus__qsa_score_i8_nax_nsg4_f16",
        .dir_fn = "qs_direct__qsa_score_i8_nax_nsg4_f16",
        .direct_tail =
        \\struct QsDirectQsaScoreI8Binding {
        \\    typedef ::qs_hooks::QsaScoreI8Loader in_t;
        \\    typedef ::qs_hooks::QsaScoreHalfStore store_t;
        \\};
        \\QS_KERNEL qs_direct__qsa_score_i8_nax_nsg4_f16(
        \\    QS_BUF_IN(qs_i8, qs__op_q_q, 0),
        \\    QS_BUF_IN(float, qs__op_q_s, 1),
        \\    QS_BUF_IN(qs_i8, qs__op_pool_q, 2),
        \\    QS_BUF_IN(float, qs__op_pool_s, 3),
        \\    QS_BUF_OUT(qs_f16, qs__op_out, 4),
        \\    QS_PARAM(::qs_gen__qsa_score_i8_nax_nsg4_f16__metal::Params, qs__params, 5)
        \\    QS_METAL_MIN_ATTRS
        \\) {
        \\    alignas(16) threadgroup qs_u8 qs__tg_smem[::qs_cores::QsaScoreI8NaxCore::template smem_bytes<QsDirectQsaScoreI8Binding>()];
        \\    ::qs_gen__qsa_score_i8_nax_nsg4_f16__metal::Bindings qs__b = { qs__op_q_q, qs__op_q_s, qs__op_pool_q, qs__op_pool_s, qs__op_out };
        \\    ::qs_cores::QsaScoreI8NaxCore::template run<QsDirectQsaScoreI8Binding>(qs__b, qs__params, qs__tg_smem QS_METAL_MIN_PASS_ATTRS);
        \\}
        \\
        ,
        .mut_needle = "metal::vec<half, 4>(half(acc0.x), half(acc0.y), half(acc0.z), half(acc0.w));",
        .mut_replacement = "metal::vec<half, 4>(half(acc0.x + 1.0f), half(acc0.y), half(acc0.z), half(acc0.w));",
        .file_gen = "air_qsa_score_i8_gen.metal",
        .file_dir = "air_qsa_score_i8_dir.metal",
        .file_mut = "air_qsa_score_i8_mut.metal",
    },
    // Proof 11: QSA Packed MSD-Radix Top-K Selector (`QsaSelectPackedCore` + `QsaSelectHalf512K512D8Loader`).
    .{
        .name = "qsa_select_packed_f16_t512_k512_d8",
        .filename = "qsa_select_packed_f16_t512_k512_d8_metal.metal",
        .k_marker = "QS_KERNEL qs_fus__qsa_select_packed_f16_t512_k512_d8(",
        .gen_fn = "qs_fus__qsa_select_packed_f16_t512_k512_d8",
        .dir_fn = "qs_direct__qsa_select_packed_f16_t512_k512_d8",
        .direct_tail =
        \\struct QsDirectQsaSelectPackedBinding {
        \\    typedef ::qs_hooks::QsaSelectHalf512K512D8Loader in_t;
        \\    typedef ::qs_hooks::QsaSelectIdStore store_t;
        \\};
        \\QS_KERNEL qs_direct__qsa_select_packed_f16_t512_k512_d8(
        \\    QS_BUF_IN(qs_f16, qs__op_scores, 0),
        \\    QS_BUF_OUT(qs_i32, qs__op_ids, 1),
        \\    QS_PARAM(::qs_gen__qsa_select_packed_f16_t512_k512_d8__metal::Params, qs__params, 2)
        \\    QS_METAL_MIN_ATTRS
        \\) {
        \\    alignas(16) threadgroup qs_u8 qs__tg_smem[::qs_cores::QsaSelectPackedCore::template smem_bytes<QsDirectQsaSelectPackedBinding>()];
        \\    ::qs_gen__qsa_select_packed_f16_t512_k512_d8__metal::Bindings qs__b = { qs__op_scores, qs__op_ids };
        \\    const ::qs_gen__qsa_select_packed_f16_t512_k512_d8__metal::Params qs__p_eff = {
        \\        qs__params.qs__op_seq_len,
        \\        qs__params.qs__op_nb,
        \\        qs__params.qs__op_q_offset,
        \\        is_function_constant_defined(qs__fc__qsa_select_packed_f16_t512_k512_d8__ratio) ? qs__fc__qsa_select_packed_f16_t512_k512_d8__ratio : qs__params.qs__op_ratio
        \\    };
        \\    ::qs_cores::QsaSelectPackedCore::template run<QsDirectQsaSelectPackedBinding>(qs__b, qs__p_eff, qs__tg_smem QS_METAL_MIN_PASS_ATTRS);
        \\}
        \\
        ,
        .mut_needle = "outp[pos] = val;",
        .mut_replacement = "outp[pos] = val + 1;",
        .file_gen = "air_qsa_select_packed_gen.metal",
        .file_dir = "air_qsa_select_packed_dir.metal",
        .file_mut = "air_qsa_select_packed_mut.metal",
    },
    // Proof 11b: QSA 16-Way Split Select Local (`QsaSelectSplitLocalCore`, 0 stack allocas).
    .{
        .name = "qsa_select_split_local_f32_g16_t512_k512_d8",
        .filename = "qsa_select_split_local_f32_g16_t512_k512_d8_metal.metal",
        .k_marker = "QS_KERNEL qs_fus__qsa_select_split_local_f32_g16_t512_k512_d8(",
        .gen_fn = "qs_fus__qsa_select_split_local_f32_g16_t512_k512_d8",
        .dir_fn = "qs_direct__qsa_select_split_local_f32_g16_t512_k512_d8",
        .direct_tail =
        \\struct QsDirectQsaSelectSplitLocalBinding {
        \\    typedef ::qs_hooks::QsaSelectSplitLocalF32G16T512K512D8Loader in_t;
        \\    typedef ::qs_hooks::QsaSelectSplitLocalStore store_t;
        \\};
        \\QS_KERNEL qs_direct__qsa_select_split_local_f32_g16_t512_k512_d8(
        \\    QS_BUF_IN(float, qs__op_scores, 0),
        \\    QS_BUF_OUT(qs_i32, qs__op_local_ids, 1),
        \\    QS_PARAM(::qs_gen__qsa_select_split_local_f32_g16_t512_k512_d8__metal::Params, qs__params, 2)
        \\    QS_METAL_MIN_ATTRS
        \\) {
        \\    alignas(16) threadgroup qs_u8 qs__tg_smem[::qs_cores::QsaSelectSplitLocalCore::template smem_bytes<QsDirectQsaSelectSplitLocalBinding>()];
        \\    ::qs_gen__qsa_select_split_local_f32_g16_t512_k512_d8__metal::Bindings qs__b = { qs__op_scores, qs__op_local_ids };
        \\    ::qs_cores::QsaSelectSplitLocalCore::template run<QsDirectQsaSelectSplitLocalBinding>(qs__b, qs__params, qs__tg_smem QS_METAL_MIN_PASS_ATTRS);
        \\}
        \\
        ,
        .mut_needle = "Store::write_id(outp, pos, int(base_t + k));",
        .mut_replacement = "Store::write_id(outp, pos, int(base_t + k) + 1);",
        .file_gen = "air_qsa_select_split_local_gen.metal",
        .file_dir = "air_qsa_select_split_local_dir.metal",
        .file_mut = "air_qsa_select_split_local_mut.metal",
    },
    // Proof 11c: QSA 16-Way Split Select Merge (`QsaSelectSplitMergeCore`, 0 stack allocas).
    .{
        .name = "qsa_select_split_merge_f32_g16_t1024_k512_d8",
        .filename = "qsa_select_split_merge_f32_g16_t1024_k512_d8_metal.metal",
        .k_marker = "QS_KERNEL qs_fus__qsa_select_split_merge_f32_g16_t1024_k512_d8(",
        .gen_fn = "qs_fus__qsa_select_split_merge_f32_g16_t1024_k512_d8",
        .dir_fn = "qs_direct__qsa_select_split_merge_f32_g16_t1024_k512_d8",
        .direct_tail =
        \\struct QsDirectQsaSelectSplitMergeBinding {
        \\    typedef ::qs_hooks::QsaSelectSplitMergeF32G16T1024K512D8Loader in_t;
        \\    typedef ::qs_hooks::QsaSelectSplitMergeStore store_t;
        \\};
        \\QS_KERNEL qs_direct__qsa_select_split_merge_f32_g16_t1024_k512_d8(
        \\    QS_BUF_IN(float, qs__op_scores, 0),
        \\    QS_BUF_IN(qs_i32, qs__op_local_ids, 1),
        \\    QS_BUF_OUT(qs_i32, qs__op_ids, 2),
        \\    QS_PARAM(::qs_gen__qsa_select_split_merge_f32_g16_t1024_k512_d8__metal::Params, qs__params, 3)
        \\    QS_METAL_MIN_ATTRS
        \\) {
        \\    alignas(16) threadgroup qs_u8 qs__tg_smem[::qs_cores::QsaSelectSplitMergeCore::template smem_bytes<QsDirectQsaSelectSplitMergeBinding>()];
        \\    ::qs_gen__qsa_select_split_merge_f32_g16_t1024_k512_d8__metal::Bindings qs__b = { qs__op_scores, qs__op_local_ids, qs__op_ids };
        \\    ::qs_cores::QsaSelectSplitMergeCore::template run<QsDirectQsaSelectSplitMergeBinding>(qs__b, qs__params, qs__tg_smem QS_METAL_MIN_PASS_ATTRS);
        \\}
        \\
        ,
        .mut_needle = "Store::write_id(outp, pos, bid);",
        .mut_replacement = "Store::write_id(outp, pos, bid + 1);",
        .file_gen = "air_qsa_select_split_merge_gen.metal",
        .file_dir = "air_qsa_select_split_merge_dir.metal",
        .file_mut = "air_qsa_select_split_merge_mut.metal",
    },
    // Proof 12: QSA Paired NAX INT8 Prefill (`QsaPrefillNaxI8PairedCore`, `K21_MODE=11`, `groups/common/mpp.metal`).
    .{
        .name = "qsa_prefill_nax_i8_paired_m11_bf16",
        .filename = "qsa_prefill_nax_i8_paired_m11_bf16_metal.metal",
        .k_marker = "QS_KERNEL qs_fus__qsa_prefill_nax_i8_paired_m11_bf16(",
        .gen_fn = "qs_fus__qsa_prefill_nax_i8_paired_m11_bf16",
        .dir_fn = "qs_direct__qsa_prefill_nax_i8_paired_m11_bf16",
        .direct_tail =
        \\struct QsDirectQsaPrefillPairedBinding {
        \\    typedef ::qs_hooks::QsaPairedBlkKvI8Loader in_t;
        \\    typedef ::qs_hooks::QsaPrefillVmScaleBf16Store store_t;
        \\};
        \\QS_KERNEL qs_direct__qsa_prefill_nax_i8_paired_m11_bf16(
        \\    QS_BUF_IN(qs_i8, qs__op_q_q, 0),
        \\    QS_BUF_IN(float, qs__op_q_s, 1),
        \\    QS_BUF_IN(qs_i8, qs__op_k_q, 2),
        \\    QS_BUF_IN(float, qs__op_k_s, 3),
        \\    QS_BUF_IN(qs_i8, qs__op_v_q, 4),
        \\    QS_BUF_IN(qs_i32, qs__op_blocks, 5),
        \\    QS_BUF_IN(float, qs__op_vm, 6),
        \\    QS_BUF_OUT(qs_bf16, qs__op_out, 7),
        \\    QS_PARAM(::qs_gen__qsa_prefill_nax_i8_paired_m11_bf16__metal::Params, qs__params, 8)
        \\    QS_METAL_MIN_ATTRS
        \\) {
        \\    alignas(16) threadgroup qs_u8 qs__tg_smem[::qs_cores::QsaPrefillNaxI8PairedCore::template smem_bytes<QsDirectQsaPrefillPairedBinding>()];
        \\    ::qs_gen__qsa_prefill_nax_i8_paired_m11_bf16__metal::Bindings qs__b = { qs__op_q_q, qs__op_q_s, qs__op_k_q, qs__op_k_s, qs__op_v_q, qs__op_blocks, qs__op_vm, qs__op_out };
        \\    const ::qs_gen__qsa_prefill_nax_i8_paired_m11_bf16__metal::Params qs__p_eff = {
        \\        qs__params.qs__op_q_len,
        \\        qs__params.qs__op_offset,
        \\        qs__params.qs__op_k_len,
        \\        is_function_constant_defined(qs__fc__qsa_prefill_nax_i8_paired_m11_bf16__kb) ? qs__fc__qsa_prefill_nax_i8_paired_m11_bf16__kb : qs__params.qs__op_kb,
        \\        qs__params.qs__op_scale,
        \\        qs__params.qs__op_h_blk_stride,
        \\        is_function_constant_defined(qs__fc__qsa_prefill_nax_i8_paired_m11_bf16__bl_s1) ? qs__fc__qsa_prefill_nax_i8_paired_m11_bf16__bl_s1 : qs__params.qs__op_bl_s1,
        \\        is_function_constant_defined(qs__fc__qsa_prefill_nax_i8_paired_m11_bf16__bl_s2) ? qs__fc__qsa_prefill_nax_i8_paired_m11_bf16__bl_s2 : qs__params.qs__op_bl_s2,
        \\        is_function_constant_defined(qs__fc__qsa_prefill_nax_i8_paired_m11_bf16__vm_s1) ? qs__fc__qsa_prefill_nax_i8_paired_m11_bf16__vm_s1 : qs__params.qs__op_vm_s1,
        \\        is_function_constant_defined(qs__fc__qsa_prefill_nax_i8_paired_m11_bf16__vm_s2) ? qs__fc__qsa_prefill_nax_i8_paired_m11_bf16__vm_s2 : qs__params.qs__op_vm_s2
        \\    };
        \\    ::qs_cores::QsaPrefillNaxI8PairedCore::template run<QsDirectQsaPrefillPairedBinding>(qs__b, qs__p_eff, qs__tg_smem QS_METAL_MIN_PASS_ATTRS);
        \\}
        \\
        ,
        .mut_needle = "const float4 scaled = vals * (vm4 * rr);",
        .mut_replacement = "const float4 scaled = vals * (vm4 * rr) + 1.0f;",
        .file_gen = "air_qsa_prefill_paired_gen.metal",
        .file_dir = "air_qsa_prefill_paired_dir.metal",
        .file_mut = "air_qsa_prefill_paired_mut.metal",
    },
    // Proof 13: QSA S=1 Split-KV Decode Parts (`QsaDecodePartsCore`).
    .{
        .name = "qsa_decode_parts_gqa8_ch32_bf16",
        .filename = "qsa_decode_parts_gqa8_ch32_bf16_metal.metal",
        .k_marker = "QS_KERNEL qs_fus__qsa_decode_parts_gqa8_ch32_bf16(",
        .gen_fn = "qs_fus__qsa_decode_parts_gqa8_ch32_bf16",
        .dir_fn = "qs_direct__qsa_decode_parts_gqa8_ch32_bf16",
        .direct_tail =
        \\struct QsDirectQsaDecodePartsBinding {
        \\    typedef ::qs_hooks::QsaDecodeKvBf16Loader in_t;
        \\    typedef ::qs_hooks::QsaDecodePartialStore store_t;
        \\};
        \\QS_KERNEL qs_direct__qsa_decode_parts_gqa8_ch32_bf16(
        \\    QS_BUF_IN(qs_bf16, qs__op_q, 0),
        \\    QS_BUF_IN(qs_bf16, qs__op_k, 1),
        \\    QS_BUF_IN(qs_bf16, qs__op_v, 2),
        \\    QS_BUF_IN(qs_i32, qs__op_blocks, 3),
        \\    QS_BUF_OUT(float, qs__op_pacc, 4),
        \\    QS_BUF_OUT(float, qs__op_pml, 5),
        \\    QS_PARAM(::qs_gen__qsa_decode_parts_gqa8_ch32_bf16__metal::Params, qs__params, 6)
        \\    QS_METAL_MIN_ATTRS
        \\) {
        \\    ::qs_gen__qsa_decode_parts_gqa8_ch32_bf16__metal::Bindings qs__b = { qs__op_q, qs__op_k, qs__op_v, qs__op_blocks, qs__op_pacc, qs__op_pml };
        \\    const ::qs_gen__qsa_decode_parts_gqa8_ch32_bf16__metal::Params qs__p_eff = {
        \\        is_function_constant_defined(qs__fc__qsa_decode_parts_gqa8_ch32_bf16__ratio) ? qs__fc__qsa_decode_parts_gqa8_ch32_bf16__ratio : qs__params.qs__op_ratio,
        \\        qs__params.qs__op_k_len,
        \\        is_function_constant_defined(qs__fc__qsa_decode_parts_gqa8_ch32_bf16__kb) ? qs__fc__qsa_decode_parts_gqa8_ch32_bf16__kb : qs__params.qs__op_kb,
        \\        qs__params.qs__op_scale,
        \\        qs__params.qs__op_ns,
        \\        is_function_constant_defined(qs__fc__qsa_decode_parts_gqa8_ch32_bf16__bl_s2) ? qs__fc__qsa_decode_parts_gqa8_ch32_bf16__bl_s2 : qs__params.qs__op_bl_s2,
        \\        is_function_constant_defined(qs__fc__qsa_decode_parts_gqa8_ch32_bf16__q_s1) ? qs__fc__qsa_decode_parts_gqa8_ch32_bf16__q_s1 : qs__params.qs__op_q_s1,
        \\        is_function_constant_defined(qs__fc__qsa_decode_parts_gqa8_ch32_bf16__q_s3) ? qs__fc__qsa_decode_parts_gqa8_ch32_bf16__q_s3 : qs__params.qs__op_q_s3,
        \\        qs__params.qs__op_k_s1,
        \\        is_function_constant_defined(qs__fc__qsa_decode_parts_gqa8_ch32_bf16__k_s2) ? qs__fc__qsa_decode_parts_gqa8_ch32_bf16__k_s2 : qs__params.qs__op_k_s2,
        \\        is_function_constant_defined(qs__fc__qsa_decode_parts_gqa8_ch32_bf16__k_s3) ? qs__fc__qsa_decode_parts_gqa8_ch32_bf16__k_s3 : qs__params.qs__op_k_s3,
        \\        qs__params.qs__op_v_s1,
        \\        is_function_constant_defined(qs__fc__qsa_decode_parts_gqa8_ch32_bf16__v_s2) ? qs__fc__qsa_decode_parts_gqa8_ch32_bf16__v_s2 : qs__params.qs__op_v_s2,
        \\        is_function_constant_defined(qs__fc__qsa_decode_parts_gqa8_ch32_bf16__v_s3) ? qs__fc__qsa_decode_parts_gqa8_ch32_bf16__v_s3 : qs__params.qs__op_v_s3
        \\    };
        \\    ::qs_cores::QsaDecodePartsCore::template run<QsDirectQsaDecodePartsBinding>(qs__b, qs__p_eff QS_METAL_MIN_PASS_ATTRS);
        \\}
        \\
        ,
        .mut_needle = "*reinterpret_cast<device float4*>(pa) = acc_lo;",
        .mut_replacement = "*reinterpret_cast<device float4*>(pa) = acc_lo + 1.0f;",
        .file_gen = "air_qsa_decode_parts_gen.metal",
        .file_dir = "air_qsa_decode_parts_dir.metal",
        .file_mut = "air_qsa_decode_parts_mut.metal",
    },
    // Proof 14: QSA S=1 Split-KV Decode Merge (`QsaDecodeMergeCore` + `QsaDecodeMergeNs65Loader`).
    .{
        .name = "qsa_decode_merge_ns65_bf16",
        .filename = "qsa_decode_merge_ns65_bf16_metal.metal",
        .k_marker = "QS_KERNEL qs_fus__qsa_decode_merge_ns65_bf16(",
        .gen_fn = "qs_fus__qsa_decode_merge_ns65_bf16",
        .dir_fn = "qs_direct__qsa_decode_merge_ns65_bf16",
        .direct_tail =
        \\struct QsDirectQsaDecodeMergeBinding {
        \\    typedef ::qs_hooks::QsaDecodeMergeNs65Loader in_t;
        \\    typedef ::qs_hooks::QsaDecodeMergeBf16Store store_t;
        \\};
        \\QS_KERNEL qs_direct__qsa_decode_merge_ns65_bf16(
        \\    QS_BUF_IN(float, qs__op_pacc, 0),
        \\    QS_BUF_IN(float, qs__op_pml, 1),
        \\    QS_BUF_OUT(qs_bf16, qs__op_out, 2),
        \\    QS_PARAM(::qs_gen__qsa_decode_merge_ns65_bf16__metal::Params, qs__params, 3)
        \\    QS_METAL_MIN_ATTRS
        \\) {
        \\    alignas(16) threadgroup qs_u8 qs__tg_smem[::qs_cores::QsaDecodeMergeCore::template smem_bytes<QsDirectQsaDecodeMergeBinding>()];
        \\    ::qs_gen__qsa_decode_merge_ns65_bf16__metal::Bindings qs__b = { qs__op_pacc, qs__op_pml, qs__op_out };
        \\    ::qs_cores::QsaDecodeMergeCore::template run<QsDirectQsaDecodeMergeBinding>(qs__b, qs__params, qs__tg_smem QS_METAL_MIN_PASS_ATTRS);
        \\}
        \\
        ,
        .mut_needle = "reinterpret_cast<device bfloat*>(b.qs__op_out)[idx] = bfloat(val);",
        .mut_replacement = "reinterpret_cast<device bfloat*>(b.qs__op_out)[idx] = bfloat(val + 1.0f);",
        .file_gen = "air_qsa_decode_merge_gen.metal",
        .file_dir = "air_qsa_decode_merge_dir.metal",
        .file_mut = "air_qsa_decode_merge_mut.metal",
    },
    // Proof 15: GDN Decode Replay (`GdnDecodeReplayCore`, `msv_gdn_decode_replay` counterpart).
    .{
        .name = "gdn_decode_replay_bf16",
        .filename = "gdn_decode_replay_bf16_metal.metal",
        .k_marker = "QS_KERNEL qs_fus__gdn_decode_replay_bf16(",
        .gen_fn = "qs_fus__gdn_decode_replay_bf16",
        .dir_fn = "qs_direct__gdn_decode_replay_bf16",
        .direct_tail =
        \\struct QsDirectGdnDecodeReplayBinding {
        \\    typedef ::qs_hooks::GdnReplayBf16Loader in_t;
        \\    typedef ::qs_hooks::GdnReplayBf16Store store_t;
        \\};
        \\constant constexpr ::qs_gen__gdn_decode_replay_bf16__metal::Params qs__direct_empty_params__gdn_decode_replay_bf16 = { 0u };
        \\QS_KERNEL qs_direct__gdn_decode_replay_bf16(
        \\    QS_BUF_IN(qs_bf16, qs__op_state_in, 0),
        \\    QS_BUF_IN(float, qs__op_pk, 1),
        \\    QS_BUF_IN(float, qs__op_pv, 2),
        \\    QS_BUF_IN(float, qs__op_pg, 3),
        \\    QS_BUF_CONST(qs_i32, qs__op_path, 4),
        \\    QS_BUF_CONST(qs_i32, qs__op_n_path, 5),
        \\    QS_BUF_IN(qs_bf16, qs__op_conv_in, 6),
        \\    QS_BUF_CONST(qs_i32, qs__op_conv_rows, 7),
        \\    QS_BUF_OUT(qs_bf16, qs__op_state_out, 8),
        \\    QS_BUF_OUT(qs_bf16, qs__op_conv_out, 9)
        \\    QS_METAL_MIN_ATTRS
        \\) {
        \\    ::qs_gen__gdn_decode_replay_bf16__metal::Bindings qs__b = { qs__op_state_in, qs__op_pk, qs__op_pv, qs__op_pg, qs__op_path, qs__op_n_path, qs__op_conv_in, qs__op_conv_rows, qs__op_state_out, qs__op_conv_out };
        \\    ::qs_cores::GdnDecodeReplayCore::template run<QsDirectGdnDecodeReplayBinding>(qs__b, qs__direct_empty_params__gdn_decode_replay_bf16 QS_METAL_MIN_PASS_ATTRS);
        \\}
        \\
        ,
        .mut_needle = "state_out[base + 0u] = static_cast<bfloat>(st0);",
        .mut_replacement = "state_out[base + 0u] = static_cast<bfloat>(st0 + 1.0f);",
        .file_gen = "air_gdn_decode_replay_gen.metal",
        .file_dir = "air_gdn_decode_replay_dir.metal",
        .file_mut = "air_gdn_decode_replay_mut.metal",
    },
    // Proof 16: GDN Prologue Rot + AB (`GdnRotAndAbCore`, `tnx_gdn_rot_and_ab` counterpart).
    .{
        .name = "gdn_rot_and_ab_2048_32_bf16",
        .filename = "gdn_rot_and_ab_2048_32_bf16_metal.metal",
        .k_marker = "QS_KERNEL qs_fus__gdn_rot_and_ab_2048_32_bf16(",
        .gen_fn = "qs_fus__gdn_rot_and_ab_2048_32_bf16",
        .dir_fn = "qs_direct__gdn_rot_and_ab_2048_32_bf16",
        .direct_tail =
        \\struct QsDirectGdnRotAndAbBinding {
        \\    typedef ::qs_hooks::GdnRotAbBf16Loader in_t;
        \\    typedef ::qs_hooks::GdnRotAbBf16Store store_t;
        \\};
        \\QS_KERNEL qs_direct__gdn_rot_and_ab_2048_32_bf16(
        \\    QS_BUF_IN(qs_bf16, qs__op_x, 0),
        \\    QS_BUF_IN(qs_bf16, qs__op_w_ab, 1),
        \\    QS_BUF_OUT(qs_bf16, qs__op_x_rot, 2),
        \\    QS_BUF_OUT(qs_bf16, qs__op_a_out, 3),
        \\    QS_BUF_OUT(qs_bf16, qs__op_b_out, 4),
        \\    QS_PARAM(::qs_gen__gdn_rot_and_ab_2048_32_bf16__metal::Params, qs__params, 5)
        \\    QS_METAL_MIN_ATTRS
        \\) {
        \\    ::qs_gen__gdn_rot_and_ab_2048_32_bf16__metal::Bindings qs__b = { qs__op_x, qs__op_w_ab, qs__op_x_rot, qs__op_a_out, qs__op_b_out };
        \\    QS_SHARED(qs_u8, qs__tg_smem, ::qs_cores::GdnRotAndAbCore::template smem_bytes<QsDirectGdnRotAndAbBinding>()) __attribute__((aligned(16)));
        \\    ::qs_cores::GdnRotAndAbCore::template run<QsDirectGdnRotAndAbBinding>(qs__b, qs__params, qs__tg_smem QS_METAL_MIN_PASS_ATTRS);
        \\}
        \\
        ,
        .mut_needle = "bfloat(v0), bfloat(v1), bfloat(v2), bfloat(v3)",
        .mut_replacement = "bfloat(v0 + 1.0f), bfloat(v1), bfloat(v2), bfloat(v3)",
        .file_gen = "air_gdn_rot_and_ab_gen.metal",
        .file_dir = "air_gdn_rot_and_ab_dir.metal",
        .file_mut = "air_gdn_rot_and_ab_mut.metal",
    },
    // Proof 18: GDN Prefill Stage 1 WY-Prep v6 (`GdnWyPrepV6Core`, `tnx_gdn_wy_prep_prework_fused_v6` counterpart).
    .{
        .name = "gdn_wy_prep_v6_bf16",
        .filename = "gdn_wy_prep_v6_bf16_metal.metal",
        .k_marker = "QS_KERNEL qs_fus__gdn_wy_prep_v6_bf16(",
        .gen_fn = "qs_fus__gdn_wy_prep_v6_bf16",
        .dir_fn = "qs_direct__gdn_wy_prep_v6_bf16",
        .direct_tail =
        \\struct QsDirectGdnWyPrepBf16Binding {
        \\    typedef ::qs_hooks::GdnWyPrepBf16NoInitLoader in_t;
        \\    typedef ::qs_hooks::GdnWyPrepStore store_t;
        \\};
        \\QS_KERNEL qs_direct__gdn_wy_prep_v6_bf16(
        \\    QS_BUF_IN(qs_bf16, qs__op_qkv, 0),
        \\    QS_BUF_IN(qs_bf16, qs__op_conv_w, 1),
        \\    QS_BUF_IN(qs_bf16, qs__op_a_in, 2),
        \\    QS_BUF_IN(qs_bf16, qs__op_b_in, 3),
        \\    QS_BUF_IN(qs_bf16, qs__op_a_log, 4),
        \\    QS_BUF_IN(qs_bf16, qs__op_dt_bias, 5),
        \\    QS_BUF_IN(qs_bf16, qs__op_q_scale, 6),
        \\    QS_BUF_IN(qs_bf16, qs__op_k_scale, 7),
        \\    QS_BUF_OUT(qs_bf16, qs__op_w, 8),
        \\    QS_BUF_OUT(qs_bf16, qs__op_u, 9),
        \\    QS_BUF_OUT(qs_bf16, qs__op_a, 10),
        \\    QS_BUF_OUT(float, qs__op_g_cum, 11),
        \\    QS_BUF_OUT(qs_bf16, qs__op_q_out, 12),
        \\    QS_BUF_OUT(qs_bf16, qs__op_k_out, 13),
        \\    QS_BUF_OUT(qs_bf16, qs__op_conv_out, 14),
        \\    QS_PARAM(::qs_gen__gdn_wy_prep_v6_bf16__metal::Params, qs__params, 15)
        \\    QS_METAL_MIN_ATTRS
        \\) {
        \\    ::qs_gen__gdn_wy_prep_v6_bf16__metal::Bindings qs__b = { qs__op_qkv, qs__op_conv_w, qs__op_a_in, qs__op_b_in, qs__op_a_log, qs__op_dt_bias, qs__op_q_scale, qs__op_k_scale, qs__op_w, qs__op_u, qs__op_a, qs__op_g_cum, qs__op_q_out, qs__op_k_out, qs__op_conv_out };
        \\    QS_SHARED(qs_u8, qs__tg_smem, ::qs_cores::GdnWyPrepV6Core::template smem_bytes<QsDirectGdnWyPrepBf16Binding>()) __attribute__((aligned(16)));
        \\    ::qs_cores::GdnWyPrepV6Core::template run<QsDirectGdnWyPrepBf16Binding>(qs__b, qs__params, qs__tg_smem QS_METAL_MIN_PASS_ATTRS);
        \\}
        \\
        ,
        .mut_needle = "d_u[i] = bfloat(c_u[i]);",
        .mut_replacement = "d_u[i] = bfloat(c_u[i] + 1.0f);",
        .file_gen = "air_gdn_wy_prep_gen.metal",
        .file_dir = "air_gdn_wy_prep_dir.metal",
        .file_mut = "air_gdn_wy_prep_mut.metal",
    },
    // Proof 19: GDN Prefill Stage 2 WY State-Out v6 dv8 smem (`GdnWyStateOutV6Dv8Core`).
    .{
        .name = "gdn_wy_state_out_v6_dv8_bf16_tail",
        .filename = "gdn_wy_state_out_v6_dv8_bf16_tail_metal.metal",
        .k_marker = "QS_KERNEL qs_fus__gdn_wy_state_out_v6_dv8_bf16_tail(",
        .gen_fn = "qs_fus__gdn_wy_state_out_v6_dv8_bf16_tail",
        .dir_fn = "qs_direct__gdn_wy_state_out_v6_dv8_bf16_tail",
        .direct_tail =
        \\struct QsDirectGdnWyStateOutBf16Binding {
        \\    typedef ::qs_hooks::GdnWyStateOutBf16NoInitLoader in_t;
        \\    typedef ::qs_hooks::GdnWyStateOutBf16TailStore store_t;
        \\};
        \\QS_KERNEL qs_direct__gdn_wy_state_out_v6_dv8_bf16_tail(
        \\    QS_BUF_IN(qs_bf16, qs__op_q, 0),
        \\    QS_BUF_IN(qs_bf16, qs__op_k, 1),
        \\    QS_BUF_IN(qs_bf16, qs__op_w, 2),
        \\    QS_BUF_IN(qs_bf16, qs__op_u, 3),
        \\    QS_BUF_IN(qs_bf16, qs__op_a, 4),
        \\    QS_BUF_IN(float, qs__op_g_cum, 5),
        \\    QS_BUF_OUT(qs_bf16, qs__op_y, 6),
        \\    QS_BUF_OUT(qs_bf16, qs__op_state_out, 7),
        \\    QS_PARAM(::qs_gen__gdn_wy_state_out_v6_dv8_bf16_tail__metal::Params, qs__params, 8)
        \\    QS_METAL_MIN_ATTRS
        \\) {
        \\    ::qs_gen__gdn_wy_state_out_v6_dv8_bf16_tail__metal::Bindings qs__b = { qs__op_q, qs__op_k, qs__op_w, qs__op_u, qs__op_a, qs__op_g_cum, qs__op_y, qs__op_state_out };
        \\    QS_SHARED(qs_u8, qs__tg_smem, ::qs_cores::GdnWyStateOutV6Dv8Core::template smem_bytes<QsDirectGdnWyStateOutBf16Binding>()) __attribute__((aligned(16)));
        \\    ::qs_cores::GdnWyStateOutV6Dv8Core::template run<QsDirectGdnWyStateOutBf16Binding>(qs__b, qs__params, qs__tg_smem QS_METAL_MIN_PASS_ATTRS);
        \\}
        \\
        ,
        .mut_needle = "d_y[i] = bfloat(c_av_ref[i]);",
        .mut_replacement = "d_y[i] = bfloat(c_av_ref[i] + 1.0f);",
        .file_gen = "air_gdn_wy_state_out_gen.metal",
        .file_dir = "air_gdn_wy_state_out_dir.metal",
        .file_mut = "air_gdn_wy_state_out_mut.metal",
    },
    // Proof 20: Decode Router Softmax (`MoeRouterSoftmaxCore` + `NoSharedGateHook`, L29).
    .{
        .name = "nax_int8_moe_router_softmax_e256_k8_bf16",
        .filename = "nax_int8_moe_router_softmax_e256_k8_bf16_metal.metal",
        .k_marker = "QS_KERNEL qs_fus__nax_int8_moe_router_softmax_e256_k8_bf16(",
        .gen_fn = "qs_fus__nax_int8_moe_router_softmax_e256_k8_bf16",
        .dir_fn = "qs_direct__nax_int8_moe_router_softmax_e256_k8_bf16",
        .direct_tail =
        \\struct QsDirectMoeRouterSoftmaxBinding {
        \\    typedef ::QsChain<::QsIdentityPrologue, ::qs_hooks::RouterLogitsBf16Loader, ::qs_hooks::NoSharedGateHook> in_t;
        \\    typedef ::qs_hooks::RouterTopkStore store_t;
        \\};
        \\constant constexpr ::qs_gen__nax_int8_moe_router_softmax_e256_k8_bf16__metal::Params qs__direct_empty_params__router_softmax = { 0u };
        \\QS_KERNEL qs_direct__nax_int8_moe_router_softmax_e256_k8_bf16(
        \\    QS_BUF_CONST(qs_bf16, qs__op_logits, 0),
        \\    QS_BUF_OUT(qs_u32, qs__op_inds, 1),
        \\    QS_BUF_OUT(qs_bf16, qs__op_scores, 2)
        \\    QS_METAL_MIN_ATTRS
        \\) {
        \\    ::qs_gen__nax_int8_moe_router_softmax_e256_k8_bf16__metal::Bindings qs__b = { qs__op_logits, qs__op_inds, qs__op_scores };
        \\    QS_SHARED(qs_u8, qs__tg_smem, ::qs_cores::MoeRouterSoftmaxCore::template smem_bytes<QsDirectMoeRouterSoftmaxBinding>()) __attribute__((aligned(16)));
        \\    ::qs_cores::MoeRouterSoftmaxCore::template run<QsDirectMoeRouterSoftmaxBinding>(qs__b, qs__direct_empty_params__router_softmax, qs__tg_smem QS_METAL_MIN_PASS_ATTRS);
        \\}
        \\
        ,
        .mut_needle = "w = w / float(static_cast<bfloat>(tot));",
        .mut_replacement = "w = (w + 1.0f) / float(static_cast<bfloat>(tot));",
        .file_gen = "air_moe_router_softmax_gen.metal",
        .file_dir = "air_moe_router_softmax_dir.metal",
        .file_mut = "air_moe_router_softmax_mut.metal",
    },
    // Proof 21: Decode Router Softmax + Shared Gate (`MoeRouterSoftmaxCore` + `SharedGateDotHook`, L12).
    .{
        .name = "nax_int8_moe_router_softmax_gate_k2048_e256_k8_bf16",
        .filename = "nax_int8_moe_router_softmax_gate_k2048_e256_k8_bf16_metal.metal",
        .k_marker = "QS_KERNEL qs_fus__nax_int8_moe_router_softmax_gate_k2048_e256_k8_bf16(",
        .gen_fn = "qs_fus__nax_int8_moe_router_softmax_gate_k2048_e256_k8_bf16",
        .dir_fn = "qs_direct__nax_int8_moe_router_softmax_gate_k2048_e256_k8_bf16",
        .direct_tail =
        \\struct QsDirectMoeRouterSoftmaxGateBinding {
        \\    typedef ::QsChain<::QsIdentityPrologue, ::qs_hooks::RouterLogitsAndGateBf16Loader, ::qs_hooks::SharedGateDotHook> in_t;
        \\    typedef ::qs_hooks::RouterTopkGateStore store_t;
        \\};
        \\constant constexpr ::qs_gen__nax_int8_moe_router_softmax_gate_k2048_e256_k8_bf16__metal::Params qs__direct_empty_params__router_softmax_gate = { 0u };
        \\QS_KERNEL qs_direct__nax_int8_moe_router_softmax_gate_k2048_e256_k8_bf16(
        \\    QS_BUF_CONST(qs_bf16, qs__op_logits, 0),
        \\    QS_BUF_IN(qs_bf16, qs__op_gx, 1),
        \\    QS_BUF_CONST(qs_bf16, qs__op_gw, 2),
        \\    QS_BUF_OUT(qs_u32, qs__op_inds, 3),
        \\    QS_BUF_OUT(qs_bf16, qs__op_scores, 4),
        \\    QS_BUF_OUT(qs_bf16, qs__op_glogit, 5)
        \\    QS_METAL_MIN_ATTRS
        \\) {
        \\    ::qs_gen__nax_int8_moe_router_softmax_gate_k2048_e256_k8_bf16__metal::Bindings qs__b = { qs__op_logits, qs__op_gx, qs__op_gw, qs__op_inds, qs__op_scores, qs__op_glogit };
        \\    QS_SHARED(qs_u8, qs__tg_smem, ::qs_cores::MoeRouterSoftmaxCore::template smem_bytes<QsDirectMoeRouterSoftmaxGateBinding>()) __attribute__((aligned(16)));
        \\    ::qs_cores::MoeRouterSoftmaxCore::template run<QsDirectMoeRouterSoftmaxGateBinding>(qs__b, qs__direct_empty_params__router_softmax_gate, qs__tg_smem QS_METAL_MIN_PASS_ATTRS);
        \\}
        \\
        ,
        .mut_needle = "Store::store_gate(b, row, static_cast<bfloat>(gt));",
        .mut_replacement = "Store::store_gate(b, row, static_cast<bfloat>(gt + 1.0f));",
        .file_gen = "air_moe_router_softmax_gate_gen.metal",
        .file_dir = "air_moe_router_softmax_gate_dir.metal",
        .file_mut = "air_moe_router_softmax_gate_mut.metal",
    },
    // Proof 22: Small-M Hybrid Grouping (`MoeGroupSmallMHybridCore`, L164).
    .{
        .name = "nax_int8_moe_group_small_m_hybrid_e256_th4",
        .filename = "nax_int8_moe_group_small_m_hybrid_e256_th4_metal.metal",
        .k_marker = "QS_KERNEL qs_fus__nax_int8_moe_group_small_m_hybrid_e256_th4(",
        .gen_fn = "qs_fus__nax_int8_moe_group_small_m_hybrid_e256_th4",
        .dir_fn = "qs_direct__nax_int8_moe_group_small_m_hybrid_e256_th4",
        .direct_tail =
        \\struct QsDirectMoeGroupSmallMHybridBinding {
        \\    typedef ::qs_hooks::RouteIndsU32Loader in_t;
        \\    typedef ::qs_hooks::RouteHybridStore store_t;
        \\};
        \\QS_KERNEL qs_direct__nax_int8_moe_group_small_m_hybrid_e256_th4(
        \\    QS_BUF_IN(qs_u32, qs__op_inds, 0),
        \\    QS_BUF_OUT(qs_u32, qs__op_active_exp, 1),
        \\    QS_BUF_OUT(qs_u32, qs__op_exp_off, 2),
        \\    QS_BUF_OUT(qs_u32, qs__op_num_active, 3),
        \\    QS_BUF_OUT(qs_u32, qs__op_sorted_pair, 4),
        \\    QS_BUF_OUT(qs_u32, qs__op_inv_pair, 5),
        \\    QS_BUF_OUT(qs_u32, qs__op_hot_tiles, 6),
        \\    QS_BUF_OUT(qs_u32, qs__op_hot_meta, 7),
        \\    QS_PARAM(::qs_gen__nax_int8_moe_group_small_m_hybrid_e256_th4__metal::Params, qs__params, 8)
        \\    QS_METAL_MIN_ATTRS
        \\) {
        \\    ::qs_gen__nax_int8_moe_group_small_m_hybrid_e256_th4__metal::Bindings qs__b = { qs__op_inds, qs__op_active_exp, qs__op_exp_off, qs__op_num_active, qs__op_sorted_pair, qs__op_inv_pair, qs__op_hot_tiles, qs__op_hot_meta };
        \\    QS_SHARED(qs_u8, qs__tg_smem, ::qs_cores::MoeGroupSmallMHybridCore::template smem_bytes<QsDirectMoeGroupSmallMHybridBinding>()) __attribute__((aligned(16)));
        \\    ::qs_cores::MoeGroupSmallMHybridCore::template run<QsDirectMoeGroupSmallMHybridBinding>(qs__b, qs__params, qs__tg_smem QS_METAL_MIN_PASS_ATTRS);
        \\}
        \\
        ,
        .mut_needle = "Store::emit_pair_and_inv(b, wp++, pi);",
        .mut_replacement = "Store::emit_pair_and_inv(b, wp++, pi ^ 1u);",
        .file_gen = "air_moe_group_small_m_hybrid_gen.metal",
        .file_dir = "air_moe_group_small_m_hybrid_dir.metal",
        .file_mut = "air_moe_group_small_m_hybrid_mut.metal",
    },
    // Proof 25: HC Prefill Mega-Down Split-K FP16 (`HcPrefillDownCore`, `HC_MODE 15` counterpart).
    .{
        .name = "hc_prefill_down_split_noinj_f16",
        .filename = "hc_prefill_down_split_noinj_f16_metal.metal",
        .k_marker = "QS_KERNEL qs_fus__hc_prefill_down_split_noinj_f16(",
        .gen_fn = "qs_fus__hc_prefill_down_split_noinj_f16",
        .dir_fn = "qs_direct__hc_prefill_down_split_noinj_f16",
        .direct_tail =
        \\struct QsDirectHcPrefillDownBinding {
        \\    typedef ::qs_hooks::HcPrefillDownNoWriteNoInjLoader in_t;
        \\    typedef ::qs_hooks::HcPrefillDownNoWriteNoInjStore store_t;
        \\};
        \\QS_KERNEL qs_direct__hc_prefill_down_split_noinj_f16(
        \\    QS_BUF_IN(qs_bf16, qs__op_h_in, 0),
        \\    QS_BUF_IN(qs_bf16, qs__op_norm_w, 1),
        \\    QS_BUF_IN(qs_i8, qs__op_down_q, 2),
        \\    QS_BUF_IN(float, qs__op_down_s, 3),
        \\    QS_BUF_OUT(float, qs__op_inv_rms, 4),
        \\    QS_BUF_OUT(qs_f16, qs__op_down_part, 5),
        \\    QS_PARAM(::qs_gen__hc_prefill_down_split_noinj_f16__metal::Params, qs__params, 6)
        \\    QS_METAL_MIN_ATTRS
        \\) {
        \\    ::qs_gen__hc_prefill_down_split_noinj_f16__metal::Bindings qs__b = { qs__op_h_in, qs__op_norm_w, qs__op_down_q, qs__op_down_s, qs__op_inv_rms, qs__op_down_part };
        \\    QS_SHARED(qs_u8, qs__tg_smem, 9984u) __attribute__((aligned(16)));
        \\    ::qs_cores::HcPrefillDownCore::template run<QsDirectHcPrefillDownBinding>(qs__b, qs__params, qs__tg_smem QS_METAL_MIN_PASS_ATTRS);
        \\}
        \\
        ,
        .mut_needle = "dT[i_] = half(acc[i_]);",
        .mut_replacement = "dT[i_] = half(acc[i_] + 1.0f);",
        .file_gen = "air_hc_prefill_down_gen.metal",
        .file_dir = "air_hc_prefill_down_dir.metal",
        .file_mut = "air_hc_prefill_down_mut.metal",
    },
    // Proof 26: HC Prefill SiLU+FWHT256+INT8-RF Reduce (`HcSiluQuantRfPartCore`, `HC_MODE 5` counterpart).
    .{
        .name = "hc_silu_quant_rf_part_f16",
        .filename = "hc_silu_quant_rf_part_f16_metal.metal",
        .k_marker = "QS_KERNEL qs_fus__hc_silu_quant_rf_part_f16(",
        .gen_fn = "qs_fus__hc_silu_quant_rf_part_f16",
        .dir_fn = "qs_direct__hc_silu_quant_rf_part_f16",
        .direct_tail =
        \\struct QsDirectHcSiluQuantRfPartBinding {
        \\    typedef ::qs_hooks::HcSiluQuantRfPartNoInjLoader in_t;
        \\    typedef ::qs_hooks::HcSiluQuantRfPartNoInjStore store_t;
        \\};
        \\QS_KERNEL qs_direct__hc_silu_quant_rf_part_f16(
        \\    QS_BUF_IN(qs_f16, qs__op_down_part, 0),
        \\    QS_BUF_OUT(qs_i8, qs__op_act_q, 1),
        \\    QS_BUF_OUT(float, qs__op_act_s, 2),
        \\    QS_PARAM(::qs_gen__hc_silu_quant_rf_part_f16__metal::Params, qs__params, 3)
        \\    QS_METAL_MIN_ATTRS
        \\) {
        \\    ::qs_gen__hc_silu_quant_rf_part_f16__metal::Bindings qs__b = { qs__op_down_part, qs__op_act_q, qs__op_act_s };
        \\    const ::qs_gen__hc_silu_quant_rf_part_f16__metal::Params qs__p_eff = {
        \\        qs__params.qs__op_m_rows,
        \\        is_function_constant_defined(qs__fc__hc_silu_quant_rf_part_f16__sk_cnt) ? qs__fc__hc_silu_quant_rf_part_f16__sk_cnt : qs__params.qs__op_sk_cnt
        \\    };
        \\    ::qs_cores::HcSiluQuantRfPartCore::template run<QsDirectHcSiluQuantRfPartBinding>(qs__b, qs__p_eff QS_METAL_MIN_PASS_ATTRS);
        \\}
        \\
        ,
        .mut_needle = "metal::precise::divide(a, 127.0f)",
        .mut_replacement = "metal::precise::divide(a + 1.0f, 127.0f)",
        .file_gen = "air_hc_silu_quant_gen.metal",
        .file_dir = "air_hc_silu_quant_dir.metal",
        .file_mut = "air_hc_silu_quant_mut.metal",
    },
    // Proof 27: HC Prefill Up-Mix From-H (`HcUpMixPrefillFromHCore`, `HC_MODE 6` counterpart).
    .{
        .name = "hc_up_mix_prefill_from_h_bn128_swz1",
        .filename = "hc_up_mix_prefill_from_h_bn128_swz1_metal.metal",
        .k_marker = "QS_KERNEL qs_fus__hc_up_mix_prefill_from_h_bn128_swz1(",
        .gen_fn = "qs_fus__hc_up_mix_prefill_from_h_bn128_swz1",
        .dir_fn = "qs_direct__hc_up_mix_prefill_from_h_bn128_swz1",
        .direct_tail =
        \\struct QsDirectHcUpMixPrefillBinding {
        \\    typedef ::qs_hooks::HcUpMixPrefillBn128Swz1Loader in_t;
        \\    typedef ::qs_hooks::HcUpMixPrefillBn128Store store_t;
        \\};
        \\QS_KERNEL qs_direct__hc_up_mix_prefill_from_h_bn128_swz1(
        \\    QS_BUF_IN(qs_i8, qs__op_act_q, 0),
        \\    QS_BUF_IN(float, qs__op_act_s, 1),
        \\    QS_BUF_IN(qs_i8, qs__op_up_q, 2),
        \\    QS_BUF_IN(float, qs__op_up_s, 3),
        \\    QS_BUF_IN(qs_bf16, qs__op_h_cur, 4),
        \\    QS_BUF_IN(qs_bf16, qs__op_norm_w, 5),
        \\    QS_BUF_IN(float, qs__op_inv_rms, 6),
        \\    QS_BUF_OUT(qs_bf16, qs__op_mixed, 7),
        \\    QS_PARAM(::qs_gen__hc_up_mix_prefill_from_h_bn128_swz1__metal::Params, qs__params, 8)
        \\    QS_METAL_MIN_ATTRS
        \\) {
        \\    ::qs_gen__hc_up_mix_prefill_from_h_bn128_swz1__metal::Bindings qs__b = { qs__op_act_q, qs__op_act_s, qs__op_up_q, qs__op_up_s, qs__op_h_cur, qs__op_norm_w, qs__op_inv_rms, qs__op_mixed };
        \\    QS_SHARED(qs_u8, qs__tg_smem, 3712u) __attribute__((aligned(16)));
        \\    ::qs_cores::HcUpMixPrefillFromHCore::template run<QsDirectHcUpMixPrefillBinding>(qs__b, qs__params, qs__tg_smem QS_METAL_MIN_PASS_ATTRS);
        \\}
        \\
        ,
        .mut_needle = "dT[i] = bfloat(mix_acc[i]);",
        .mut_replacement = "dT[i] = bfloat(mix_acc[i] + 1.0f);",
        .file_gen = "air_hc_up_mix_gen.metal",
        .file_dir = "air_hc_up_mix_dir.metal",
        .file_mut = "air_hc_up_mix_mut.metal",
    },
    // Proof 28: HINT8 MoE DET5 Overflow Table Build (`MoeDet5BuildTableCore`, L154, zero params).
    .{
        .name = "nax_int8_moe_det5_build_table",
        .filename = "nax_int8_moe_det5_build_table_metal.metal",
        .k_marker = "QS_KERNEL qs_fus__nax_int8_moe_det5_build_table(",
        .gen_fn = "qs_fus__nax_int8_moe_det5_build_table",
        .dir_fn = "qs_direct__nax_int8_moe_det5_build_table",
        .direct_tail =
        \\struct QsDirectMoeDet5BuildTableBinding {
        \\    typedef ::qs_hooks::Det5OvfLogLoader in_t;
        \\    typedef ::qs_hooks::Det5TableStore store_t;
        \\};
        \\constant constexpr ::qs_gen__nax_int8_moe_det5_build_table__metal::Params qs__direct_empty_params__nax_int8_moe_det5_build_table = { 0u };
        \\QS_KERNEL qs_direct__nax_int8_moe_det5_build_table(
        \\    QS_BUF_IN(qs_u32, qs__op_ovf_idx, 0),
        \\    QS_BUF_IN(qs_i32, qs__op_ovf_val, 1),
        \\    QS_BUF_CONST(qs_u32, qs__op_ovf_cnt, 2),
        \\    QS_BUF_OUT(qs_u32, qs__op_ht_key, 3),
        \\    QS_BUF_OUT(qs_i32, qs__op_ht_val, 4),
        \\    QS_BUF_OUT(qs_u32, qs__op_ovf_bloom, 5),
        \\    QS_BUF_OUT(qs_u32, qs__op_ht_stat, 6)
        \\    QS_METAL_MIN_ATTRS
        \\) {
        \\    ::qs_gen__nax_int8_moe_det5_build_table__metal::Bindings qs__b = { qs__op_ovf_idx, qs__op_ovf_val, qs__op_ovf_cnt, qs__op_ht_key, qs__op_ht_val, qs__op_ovf_bloom, qs__op_ht_stat };
        \\    ::qs_cores::MoeDet5BuildTableCore::template run<QsDirectMoeDet5BuildTableBinding>(qs__b, qs__direct_empty_params__nax_int8_moe_det5_build_table QS_METAL_MIN_PASS_ATTRS);
        \\}
        \\
        ,
        .mut_needle = "uint slot = (key * HASH_MUL) & HT_MASK;",
        .mut_replacement = "uint slot = ((key * HASH_MUL) + 1u) & HT_MASK;",
        .file_gen = "air_moe_det5_build_table_gen.metal",
        .file_dir = "air_moe_det5_build_table_dir.metal",
        .file_mut = "air_moe_det5_build_table_mut.metal",
    },
    // Proof 29: HINT8 MoE DET5 Finalize Shared BF16 (`MoeDetI32FinDet5Core`, L158).
    .{
        .name = "nax_int8_moe_det_i32_fin_det5_shared_k2048_v8_bf16",
        .filename = "nax_int8_moe_det_i32_fin_det5_shared_k2048_v8_bf16_metal.metal",
        .k_marker = "QS_KERNEL qs_fus__nax_int8_moe_det_i32_fin_det5_shared_k2048_v8_bf16(",
        .gen_fn = "qs_fus__nax_int8_moe_det_i32_fin_det5_shared_k2048_v8_bf16",
        .dir_fn = "qs_direct__nax_int8_moe_det_i32_fin_det5_shared_k2048_v8_bf16",
        .direct_tail =
        \\struct QsDirectMoeDet5FinSharedBf16Binding {
        \\    typedef ::QsChain<::QsIdentityHook, ::qs_hooks::Det5AccLoader, ::qs_hooks::Det5SharedBf16PolicyHook> in_t;
        \\    typedef ::qs_hooks::Det5OutBf16Store store_t;
        \\};
        \\QS_KERNEL qs_direct__nax_int8_moe_det_i32_fin_det5_shared_k2048_v8_bf16(
        \\    QS_BUF_IN(qs_i32, qs__op_y_acc, 0),
        \\    QS_BUF_IN(qs_u32, qs__op_ht_key, 1),
        \\    QS_BUF_IN(qs_i32, qs__op_ht_val, 2),
        \\    QS_BUF_IN(qs_u32, qs__op_ovf_bloom, 3),
        \\    QS_BUF_CONST(qs_u32, qs__op_ht_stat, 4),
        \\    QS_BUF_IN(qs_bf16, qs__op_shared, 5),
        \\    QS_BUF_IN(qs_bf16, qs__op_gate, 6),
        \\    QS_BUF_OUT(qs_bf16, qs__op_y, 7),
        \\    QS_PARAM(::qs_gen__nax_int8_moe_det_i32_fin_det5_shared_k2048_v8_bf16__metal::Params, qs__params, 8)
        \\    QS_METAL_MIN_ATTRS
        \\) {
        \\    ::qs_gen__nax_int8_moe_det_i32_fin_det5_shared_k2048_v8_bf16__metal::Bindings qs__b = { qs__op_y_acc, qs__op_ht_key, qs__op_ht_val, qs__op_ovf_bloom, qs__op_ht_stat, qs__op_shared, qs__op_gate, qs__op_y };
        \\    ::qs_cores::MoeDetI32FinDet5Core::template run<QsDirectMoeDet5FinSharedBf16Binding>(qs__b, qs__params QS_METAL_MIN_PASS_ATTRS);
        \\}
        \\
        ,
        .mut_needle = "float4 f0 = float4(a0) * INV_Q22;",
        .mut_replacement = "float4 f0 = float4(a0) * INV_Q22 + 1.0f;",
        .file_gen = "air_moe_det5_fin_shared_gen.metal",
        .file_dir = "air_moe_det5_fin_shared_dir.metal",
        .file_mut = "air_moe_det5_fin_shared_mut.metal",
    },
    // Proof 28: H=256 FWHT Rotation BF16 (`Hint8RotCore` + `QuantBf16Vec8Loader` -> `QuantFwht256Hook` -> `RotOutBf16Store`).
    .{
        .name = "quant_hint8_rot_bf16",
        .filename = "quant_hint8_rot_bf16_metal.metal",
        .k_marker = "QS_KERNEL qs_fus__quant_hint8_rot_bf16(",
        .gen_fn = "qs_fus__quant_hint8_rot_bf16",
        .dir_fn = "qs_direct__quant_hint8_rot_bf16",
        .direct_tail =
        \\struct QsDirectQuantHint8RotBf16Binding {
        \\    typedef ::QsChain<::QsIdentityHook, ::qs_hooks::QuantBf16Vec8Loader, ::qs_hooks::QuantFwht256K2048Hook> in_t;
        \\    typedef ::qs_hooks::RotOutBf16Store store_t;
        \\};
        \\QS_KERNEL qs_direct__quant_hint8_rot_bf16(
        \\    QS_BUF_IN(qs_bf16, qs__op_x, 0),
        \\    QS_BUF_OUT(qs_bf16, qs__op_x_rot, 1),
        \\    QS_PARAM(::qs_gen__quant_hint8_rot_bf16__metal::Params, qs__params, 2)
        \\    QS_METAL_MIN_ATTRS
        \\) {
        \\    ::qs_gen__quant_hint8_rot_bf16__metal::Bindings qs__b = { qs__op_x, qs__op_x_rot };
        \\    ::qs_cores::Hint8RotCore::template run<QsDirectQuantHint8RotBf16Binding>(qs__b, qs__params QS_METAL_MIN_PASS_ATTRS);
        \\}
        \\
        ,
        .mut_needle = "metal::vec<bfloat, 2>(bfloat(v0), bfloat(v1));",
        .mut_replacement = "metal::vec<bfloat, 2>(bfloat(v0 + 1.0f), bfloat(v1));",
        .file_gen = "air_quant_hint8_rot_gen.metal",
        .file_dir = "air_quant_hint8_rot_dir.metal",
        .file_mut = "air_quant_hint8_rot_mut.metal",
    },
    // Proof 29: H=256 Block-256 Pipelined Int8 Quantizer (`QuantB256FastCore` + `QuantBf16Vec8Loader` -> `QuantFwht256Hook` -> `QuantBlockMajorStore`).
    .{
        .name = "quant_b256_fast_bf16",
        .filename = "quant_b256_fast_bf16_metal.metal",
        .k_marker = "QS_KERNEL qs_fus__quant_b256_fast_bf16(",
        .gen_fn = "qs_fus__quant_b256_fast_bf16",
        .dir_fn = "qs_direct__quant_b256_fast_bf16",
        .direct_tail =
        \\struct QsDirectQuantB256FastBinding {
        \\    typedef ::QsChain<::QsIdentityHook, ::qs_hooks::QuantBf16Vec8Loader, ::qs_hooks::QuantFwht256K2048Hook> in_t;
        \\    typedef ::qs_hooks::QuantBlockMajorStore store_t;
        \\};
        \\QS_KERNEL qs_direct__quant_b256_fast_bf16(
        \\    QS_BUF_IN(qs_bf16, qs__op_x, 0),
        \\    QS_BUF_OUT(qs_i8, qs__op_q, 1),
        \\    QS_BUF_OUT(float, qs__op_s, 2),
        \\    QS_PARAM(::qs_gen__quant_b256_fast_bf16__metal::Params, qs__params, 3)
        \\    QS_METAL_MIN_ATTRS
        \\) {
        \\    ::qs_gen__quant_b256_fast_bf16__metal::Bindings qs__b = { qs__op_x, qs__op_q, qs__op_s };
        \\    ::qs_cores::QuantB256FastCore::template run<QsDirectQuantB256FastBinding>(qs__b, qs__params QS_METAL_MIN_PASS_ATTRS);
        \\}
        \\
        ,
        .mut_needle = "metal::clamp(metal::rint(v * inv), -127.0f, 127.0f)",
        .mut_replacement = "metal::clamp(metal::rint((v + 1.0f) * inv), -127.0f, 127.0f)",
        .file_gen = "air_quant_b256_fast_gen.metal",
        .file_dir = "air_quant_b256_fast_dir.metal",
        .file_mut = "air_quant_b256_fast_mut.metal",
    },
    // Proof 30: Prefill INT8 NAX Router + Gate (`MoeRouterTopkGatePrefillI8Core`, L132).
    .{
        .name = "nax_int8_moe_router_topk_gate_prefill_i8_k2048_e256_k8_bf16",
        .filename = "nax_int8_moe_router_topk_gate_prefill_i8_k2048_e256_k8_bf16_metal.metal",
        .k_marker = "QS_KERNEL qs_fus__nax_int8_moe_router_topk_gate_prefill_i8_k2048_e256_k8_bf16(",
        .gen_fn = "qs_fus__nax_int8_moe_router_topk_gate_prefill_i8_k2048_e256_k8_bf16",
        .dir_fn = "qs_direct__nax_int8_moe_router_topk_gate_prefill_i8_k2048_e256_k8_bf16",
        .direct_tail =
        \\struct QsDirectPrefillRouterI8Binding {
        \\    typedef ::qs_hooks::RouterPrefillI8Loader in_t;
        \\    typedef ::qs_hooks::RouterPrefillTopkGateStore store_t;
        \\};
        \\QS_KERNEL qs_direct__nax_int8_moe_router_topk_gate_prefill_i8_k2048_e256_k8_bf16(
        \\    QS_BUF_IN(qs_i8, qs__op_xq, 0),
        \\    QS_BUF_IN(float, qs__op_xs, 1),
        \\    QS_BUF_IN(qs_i8, qs__op_wr_q, 2),
        \\    QS_BUF_IN(float, qs__op_wr_s, 3),
        \\    QS_BUF_IN(float, qs__op_wsg_rot, 4),
        \\    QS_BUF_OUT(qs_u32, qs__op_inds, 5),
        \\    QS_BUF_OUT(qs_bf16, qs__op_scores, 6),
        \\    QS_BUF_OUT(qs_bf16, qs__op_sg_logit, 7),
        \\    QS_PARAM(::qs_gen__nax_int8_moe_router_topk_gate_prefill_i8_k2048_e256_k8_bf16__metal::Params, qs__params, 8)
        \\    QS_METAL_MIN_ATTRS
        \\) {
        \\    ::qs_gen__nax_int8_moe_router_topk_gate_prefill_i8_k2048_e256_k8_bf16__metal::Bindings qs__b = { qs__op_xq, qs__op_xs, qs__op_wr_q, qs__op_wr_s, qs__op_wsg_rot, qs__op_inds, qs__op_scores, qs__op_sg_logit };
        \\    QS_SHARED(qs_u8, qs__tg_smem, ::qs_cores::MoeRouterTopkGatePrefillI8Core::template smem_bytes<QsDirectPrefillRouterI8Binding>()) __attribute__((aligned(16)));
        \\    ::qs_cores::MoeRouterTopkGatePrefillI8Core::template run<QsDirectPrefillRouterI8Binding>(qs__b, qs__params, qs__tg_smem QS_METAL_MIN_PASS_ATTRS);
        \\}
        \\
        ,
        .mut_needle = "w = w / tot;",
        .mut_replacement = "w = (w + 1.0f) / tot;",
        .file_gen = "air_prefill_router_i8_gen.metal",
        .file_dir = "air_prefill_router_i8_dir.metal",
        .file_mut = "air_prefill_router_i8_mut.metal",
    },
    // Proof 29: Prefill INT8 Split-N/Split-K Router GEMM SK=4 (`MoeRouterSplitNGemmI8Core`, L300).
    .{
        .name = "nax_int8_moe_router_splitn_gemm_i8_k2048_e256_sk4",
        .filename = "nax_int8_moe_router_splitn_gemm_i8_k2048_e256_sk4_metal.metal",
        .k_marker = "QS_KERNEL qs_fus__nax_int8_moe_router_splitn_gemm_i8_k2048_e256_sk4(",
        .gen_fn = "qs_fus__nax_int8_moe_router_splitn_gemm_i8_k2048_e256_sk4",
        .dir_fn = "qs_direct__nax_int8_moe_router_splitn_gemm_i8_k2048_e256_sk4",
        .direct_tail =
        \\struct QsDirectSplitNGemmSk4Binding {
        \\    typedef ::QsChain<::QsIdentityHook, ::qs_hooks::RouterSplitNGemmI8Loader, ::qs_hooks::SplitK4PolicyHook> in_t;
        \\    typedef ::qs_hooks::RouterLogitsF32Store store_t;
        \\};
        \\QS_KERNEL qs_direct__nax_int8_moe_router_splitn_gemm_i8_k2048_e256_sk4(
        \\    QS_BUF_IN(qs_i8, qs__op_xq, 0),
        \\    QS_BUF_IN(float, qs__op_xs, 1),
        \\    QS_BUF_IN(qs_i8, qs__op_wr_q, 2),
        \\    QS_BUF_IN(float, qs__op_wr_s, 3),
        \\    QS_BUF_OUT(float, qs__op_logits, 4),
        \\    QS_PARAM(::qs_gen__nax_int8_moe_router_splitn_gemm_i8_k2048_e256_sk4__metal::Params, qs__params, 5)
        \\    QS_METAL_MIN_ATTRS
        \\) {
        \\    ::qs_gen__nax_int8_moe_router_splitn_gemm_i8_k2048_e256_sk4__metal::Bindings qs__b = { qs__op_xq, qs__op_xs, qs__op_wr_q, qs__op_wr_s, qs__op_logits };
        \\    QS_SHARED(qs_u8, qs__tg_smem, ::qs_cores::MoeRouterSplitNGemmI8Core::template smem_bytes<QsDirectSplitNGemmSk4Binding>()) __attribute__((aligned(16)));
        \\    ::qs_cores::MoeRouterSplitNGemmI8Core::template run<QsDirectSplitNGemmSk4Binding>(qs__b, qs__params, qs__tg_smem QS_METAL_MIN_PASS_ATTRS);
        \\}
        \\
        ,
        .mut_needle = "b.qs__op_logits[off] = v;",
        .mut_replacement = "b.qs__op_logits[off] = v + 1.0f;",
        .file_gen = "air_splitn_gemm_sk4_gen.metal",
        .file_dir = "air_splitn_gemm_sk4_dir.metal",
        .file_mut = "air_splitn_gemm_sk4_mut.metal",
    },
    // Proof 30: Prefill INT8 Split-N/Split-K Router Softmax SK=4 (`MoeRouterSplitNSoftmaxI8Core`, L301).
    .{
        .name = "nax_int8_moe_router_splitn_softmax_i8_k2048_e256_k8_sk4_bf16",
        .filename = "nax_int8_moe_router_splitn_softmax_i8_k2048_e256_k8_sk4_bf16_metal.metal",
        .k_marker = "QS_KERNEL qs_fus__nax_int8_moe_router_splitn_softmax_i8_k2048_e256_k8_sk4_bf16(",
        .gen_fn = "qs_fus__nax_int8_moe_router_splitn_softmax_i8_k2048_e256_k8_sk4_bf16",
        .dir_fn = "qs_direct__nax_int8_moe_router_splitn_softmax_i8_k2048_e256_k8_sk4_bf16",
        .direct_tail =
        \\struct QsDirectSplitNSoftmaxSk4Binding {
        \\    typedef ::QsChain<::QsIdentityHook, ::qs_hooks::RouterSplitNSoftmaxI8Loader, ::qs_hooks::SplitK4PolicyHook> in_t;
        \\    typedef ::qs_hooks::RouterPrefillTopkGateStore store_t;
        \\};
        \\QS_KERNEL qs_direct__nax_int8_moe_router_splitn_softmax_i8_k2048_e256_k8_sk4_bf16(
        \\    QS_BUF_IN(float, qs__op_logits, 0),
        \\    QS_BUF_IN(qs_i8, qs__op_xq, 1),
        \\    QS_BUF_IN(float, qs__op_xs, 2),
        \\    QS_BUF_IN(float, qs__op_wsg_rot, 3),
        \\    QS_BUF_OUT(qs_u32, qs__op_inds, 4),
        \\    QS_BUF_OUT(qs_bf16, qs__op_scores, 5),
        \\    QS_BUF_OUT(qs_bf16, qs__op_sg_logit, 6),
        \\    QS_PARAM(::qs_gen__nax_int8_moe_router_splitn_softmax_i8_k2048_e256_k8_sk4_bf16__metal::Params, qs__params, 7)
        \\    QS_METAL_MIN_ATTRS
        \\) {
        \\    ::qs_gen__nax_int8_moe_router_splitn_softmax_i8_k2048_e256_k8_sk4_bf16__metal::Bindings qs__b = { qs__op_logits, qs__op_xq, qs__op_xs, qs__op_wsg_rot, qs__op_inds, qs__op_scores, qs__op_sg_logit };
        \\    ::qs_cores::MoeRouterSplitNSoftmaxI8Core::template run<QsDirectSplitNSoftmaxSk4Binding>(qs__b, qs__params QS_METAL_MIN_PASS_ATTRS);
        \\}
        \\
        ,
        .mut_needle = "w = w / tot;",
        .mut_replacement = "w = (w + 1.0f) / tot;",
        .file_gen = "air_splitn_softmax_sk4_gen.metal",
        .file_dir = "air_splitn_softmax_sk4_dir.metal",
        .file_mut = "air_splitn_softmax_sk4_mut.metal",
    },
    // Proof 31: HINT8 Route Tiles B256 (`MoeRouteTilesB256Core`, L369).
    .{
        .name = "nax_int8_moe_route_tiles_b256_e256_k8_bm64",
        .filename = "nax_int8_moe_route_tiles_b256_e256_k8_bm64_metal.metal",
        .k_marker = "QS_KERNEL qs_fus__nax_int8_moe_route_tiles_b256_e256_k8_bm64(",
        .gen_fn = "qs_fus__nax_int8_moe_route_tiles_b256_e256_k8_bm64",
        .dir_fn = "qs_direct__nax_int8_moe_route_tiles_b256_e256_k8_bm64",
        .direct_tail =
        \\struct QsDirectRouteTilesB256Binding {
        \\    typedef ::qs_hooks::RouteB256IndsLoader in_t;
        \\    typedef ::qs_hooks::RouteTilesB256Store store_t;
        \\};
        \\QS_KERNEL qs_direct__nax_int8_moe_route_tiles_b256_e256_k8_bm64(
        \\    QS_BUF_IN(qs_u32, qs__op_inds, 0),
        \\    QS_BUF_OUT(qs_u32, qs__op_tiles, 1),
        \\    QS_BUF_OUT(qs_u32, qs__op_tcount, 2),
        \\    QS_BUF_OUT(qs_u32, qs__op_rmap, 3),
        \\    QS_BUF_OUT(qs_u32, qs__op_order, 4),
        \\    QS_PARAM(::qs_gen__nax_int8_moe_route_tiles_b256_e256_k8_bm64__metal::Params, qs__params, 5)
        \\    QS_METAL_MIN_TIDX_ATTRS
        \\) {
        \\    ::qs_gen__nax_int8_moe_route_tiles_b256_e256_k8_bm64__metal::Bindings qs__b = { qs__op_inds, qs__op_tiles, qs__op_tcount, qs__op_rmap, qs__op_order };
        \\    QS_SHARED(qs_atomic_u32, qs__tg_sg_cnt, 4096u) __attribute__((aligned(16)));
        \\    QS_SHARED(qs_u32, qs__tg_sort_cnt, 256u) __attribute__((aligned(16)));
        \\    QS_SHARED(qs_u32, qs__tg_sort_ex, 256u) __attribute__((aligned(16)));
        \\    QS_SHARED(qs_u32, qs__tg_warp_e, 8u) __attribute__((aligned(16)));
        \\    QS_SHARED(qs_u32, qs__tg_warp_t, 8u) __attribute__((aligned(16)));
        \\    ::qs_cores::MoeRouteTilesB256Core::template run<QsDirectRouteTilesB256Binding>(qs__b, qs__params, qs__tg_sg_cnt, qs__tg_sort_cnt, qs__tg_sort_ex, qs__tg_warp_e, qs__tg_warp_t QS_METAL_MIN_TIDX_PASS_ATTRS);
        \\}
        \\
        ,
        .mut_needle = "b.qs__op_order[pos] = uint(i);",
        .mut_replacement = "b.qs__op_order[pos] = uint(i) ^ 1u;",
        .file_gen = "air_route_tiles_b256_gen.metal",
        .file_dir = "air_route_tiles_b256_dir.metal",
        .file_mut = "air_route_tiles_b256_mut.metal",
    },
    // Proof 32: HINT8 Route Scan B256 (`MoeRouteScanB256Core`, L160, zero params).
    .{
        .name = "nax_int8_moe_route_scan_b256_e256_bm64_ntg16",
        .filename = "nax_int8_moe_route_scan_b256_e256_bm64_ntg16_metal.metal",
        .k_marker = "QS_KERNEL qs_fus__nax_int8_moe_route_scan_b256_e256_bm64_ntg16(",
        .gen_fn = "qs_fus__nax_int8_moe_route_scan_b256_e256_bm64_ntg16",
        .dir_fn = "qs_direct__nax_int8_moe_route_scan_b256_e256_bm64_ntg16",
        .direct_tail =
        \\struct QsDirectRouteScanB256Binding {
        \\    typedef ::qs_hooks::RouteB256TgCntLoader in_t;
        \\    typedef ::qs_hooks::RouteScanB256Store store_t;
        \\};
        \\constant constexpr ::qs_gen__nax_int8_moe_route_scan_b256_e256_bm64_ntg16__metal::Params qs__direct_empty_params__nax_int8_moe_route_scan_b256_e256_bm64_ntg16 = { 0u };
        \\QS_KERNEL qs_direct__nax_int8_moe_route_scan_b256_e256_bm64_ntg16(
        \\    QS_BUF_IN(qs_u32, qs__op_tg_cnt, 0),
        \\    QS_BUF_OUT(qs_u32, qs__op_tiles, 1),
        \\    QS_BUF_OUT(qs_u32, qs__op_tcount, 2),
        \\    QS_BUF_OUT(qs_u32, qs__op_tg_base, 3)
        \\    QS_METAL_MIN_TIDX_ATTRS
        \\) {
        \\    ::qs_gen__nax_int8_moe_route_scan_b256_e256_bm64_ntg16__metal::Bindings qs__b = { qs__op_tg_cnt, qs__op_tiles, qs__op_tcount, qs__op_tg_base };
        \\    QS_SHARED(qs_u32, qs__tg_sort_cnt, 256u) __attribute__((aligned(16)));
        \\    QS_SHARED(qs_u32, qs__tg_sort_ex, 256u) __attribute__((aligned(16)));
        \\    QS_SHARED(qs_u32, qs__tg_warp_e, 8u) __attribute__((aligned(16)));
        \\    QS_SHARED(qs_u32, qs__tg_warp_t, 8u) __attribute__((aligned(16)));
        \\    ::qs_cores::MoeRouteScanB256Core::template run<QsDirectRouteScanB256Binding>(qs__b, qs__direct_empty_params__nax_int8_moe_route_scan_b256_e256_bm64_ntg16, qs__tg_sort_cnt, qs__tg_sort_ex, qs__tg_warp_e, qs__tg_warp_t QS_METAL_MIN_TIDX_PASS_ATTRS);
        \\}
        \\
        ,
        .mut_needle = "if (int(tid) == E - 1) b.qs__op_tcount[0] = base_t + my_nt;",
        .mut_replacement = "if (int(tid) == E - 1) b.qs__op_tcount[0] = (base_t + my_nt) ^ 1u;",
        .file_gen = "air_route_scan_b256_gen.metal",
        .file_dir = "air_route_scan_b256_dir.metal",
        .file_mut = "air_route_scan_b256_mut.metal",
    },
    // Proof 33: HINT4L Parallel Route Pass 1 (`MoeRouteParPass1Core`, L313).
    .{
        .name = "nax_int8_moe_route_par_pass1_e256",
        .filename = "nax_int8_moe_route_par_pass1_e256_metal.metal",
        .k_marker = "QS_KERNEL qs_fus__nax_int8_moe_route_par_pass1_e256(",
        .gen_fn = "qs_fus__nax_int8_moe_route_par_pass1_e256",
        .dir_fn = "qs_direct__nax_int8_moe_route_par_pass1_e256",
        .direct_tail =
        \\struct QsDirectRouteParPass1Binding {
        \\    typedef ::qs_hooks::RouteParIndsLoader in_t;
        \\    typedef ::qs_hooks::RouteParPass1Store store_t;
        \\};
        \\QS_KERNEL qs_direct__nax_int8_moe_route_par_pass1_e256(
        \\    QS_BUF_IN(qs_u32, qs__op_inds, 0),
        \\    QS_BUF_OUT(qs_u8, qs__op_local_rank, 1),
        \\    QS_BUF_OUT(qs_u32, qs__op_block_hist, 2),
        \\    QS_PARAM(::qs_gen__nax_int8_moe_route_par_pass1_e256__metal::Params, qs__params, 3)
        \\    QS_METAL_MIN_ATTRS
        \\) {
        \\    ::qs_gen__nax_int8_moe_route_par_pass1_e256__metal::Bindings qs__b = { qs__op_inds, qs__op_local_rank, qs__op_block_hist };
        \\    QS_SHARED(qs_u8, qs__tg_smem, ::qs_cores::MoeRouteParPass1Core::template smem_bytes<QsDirectRouteParPass1Binding>()) __attribute__((aligned(16)));
        \\    ::qs_cores::MoeRouteParPass1Core::template run<QsDirectRouteParPass1Binding>(qs__b, qs__params, qs__tg_smem QS_METAL_MIN_PASS_ATTRS);
        \\}
        \\
        ,
        .mut_needle = "b.qs__op_local_rank[pair] = uchar(rank);",
        .mut_replacement = "b.qs__op_local_rank[pair] = uchar(rank ^ 1u);",
        .file_gen = "air_route_par_pass1_gen.metal",
        .file_dir = "air_route_par_pass1_dir.metal",
        .file_mut = "air_route_par_pass1_mut.metal",
    },
    // Proof 34: HINT4L Parallel Route Pass 2 Inv (`MoeRouteParCore` + `RouteParTwoPassHook`, L314).
    .{
        .name = "nax_int8_moe_route_par_pass2_inv_e256_bm32_k8_h17",
        .filename = "nax_int8_moe_route_par_pass2_inv_e256_bm32_k8_h17_metal.metal",
        .k_marker = "QS_KERNEL qs_fus__nax_int8_moe_route_par_pass2_inv_e256_bm32_k8_h17(",
        .gen_fn = "qs_fus__nax_int8_moe_route_par_pass2_inv_e256_bm32_k8_h17",
        .dir_fn = "qs_direct__nax_int8_moe_route_par_pass2_inv_e256_bm32_k8_h17",
        .direct_tail =
        \\struct QsDirectRouteParPass2Binding {
        \\    typedef ::QsChain<::QsIdentityHook, ::qs_hooks::RouteParPass2Loader, ::qs_hooks::RouteParTwoPassHook> in_t;
        \\    typedef ::qs_hooks::RouteParInvStore store_t;
        \\};
        \\QS_KERNEL qs_direct__nax_int8_moe_route_par_pass2_inv_e256_bm32_k8_h17(
        \\    QS_BUF_IN(qs_u32, qs__op_inds, 0),
        \\    QS_BUF_IN(qs_u8, qs__op_local_rank, 1),
        \\    QS_BUF_IN(qs_u32, qs__op_block_hist, 2),
        \\    QS_BUF_OUT(qs_u32, qs__op_sorted_pair, 3),
        \\    QS_BUF_OUT(qs_u32, qs__op_rmap, 4),
        \\    QS_BUF_OUT(qs_u32, qs__op_tiles, 5),
        \\    QS_BUF_OUT(qs_u32, qs__op_tile_meta, 6),
        \\    QS_BUF_OUT(qs_u32, qs__op_inv_pair, 7),
        \\    QS_PARAM(::qs_gen__nax_int8_moe_route_par_pass2_inv_e256_bm32_k8_h17__metal::Params, qs__params, 8)
        \\    QS_METAL_MIN_ATTRS
        \\) {
        \\    ::qs_gen__nax_int8_moe_route_par_pass2_inv_e256_bm32_k8_h17__metal::Bindings qs__b = { qs__op_inds, qs__op_local_rank, qs__op_block_hist, qs__op_sorted_pair, qs__op_rmap, qs__op_tiles, qs__op_tile_meta, qs__op_inv_pair };
        \\    QS_SHARED(qs_u8, qs__tg_smem, ::qs_cores::MoeRouteParCore::template smem_bytes<QsDirectRouteParPass2Binding>()) __attribute__((aligned(16)));
        \\    ::qs_cores::MoeRouteParCore::template run<QsDirectRouteParPass2Binding>(qs__b, qs__params, qs__tg_smem QS_METAL_MIN_PASS_ATTRS);
        \\}
        \\
        ,
        .mut_needle = "b.qs__op_inv_pair[pair] = wp;",
        .mut_replacement = "b.qs__op_inv_pair[pair] = wp ^ 1u;",
        .file_gen = "air_route_par_pass2_gen.metal",
        .file_dir = "air_route_par_pass2_dir.metal",
        .file_mut = "air_route_par_pass2_mut.metal",
    },
    // Proof 35: Dense Stage-1 SwiGLU + FWHT-256 + INT8 Quant (`MoeDenseStage1SwigluQuantB256Core`, L129).
    .{
        .name = "nax_int8_moe_dense_stage1_swiglu_quant_b256_k2048_i512",
        .filename = "nax_int8_moe_dense_stage1_swiglu_quant_b256_k2048_i512_metal.metal",
        .k_marker = "QS_KERNEL qs_fus__nax_int8_moe_dense_stage1_swiglu_quant_b256_k2048_i512(",
        .gen_fn = "qs_fus__nax_int8_moe_dense_stage1_swiglu_quant_b256_k2048_i512",
        .dir_fn = "qs_direct__nax_int8_moe_dense_stage1_swiglu_quant_b256_k2048_i512",
        .direct_tail =
        \\struct QsDirectDenseS1Binding {
        \\    typedef ::QsChain<::QsIdentityHook, ::qs_hooks::MoeDenseStage1Loader, ::qs_hooks::Fwht256TransformHook> in_t;
        \\    typedef ::qs_hooks::MoeDenseStage1QuantStore store_t;
        \\};
        \\QS_KERNEL qs_direct__nax_int8_moe_dense_stage1_swiglu_quant_b256_k2048_i512(
        \\    QS_BUF_IN(qs_i8, qs__op_xq, 0),
        \\    QS_BUF_IN(qs_i8, qs__op_w_gu, 1),
        \\    QS_BUF_IN(float, qs__op_xs, 2),
        \\    QS_BUF_IN(float, qs__op_ws_gu, 3),
        \\    QS_BUF_OUT(qs_i8, qs__op_act_q, 4),
        \\    QS_BUF_OUT(float, qs__op_act_s, 5),
        \\    QS_PARAM(::qs_gen__nax_int8_moe_dense_stage1_swiglu_quant_b256_k2048_i512__metal::Params, qs__params, 6)
        \\    QS_METAL_MIN_ATTRS
        \\) {
        \\    ::qs_gen__nax_int8_moe_dense_stage1_swiglu_quant_b256_k2048_i512__metal::Bindings qs__b = { qs__op_xq, qs__op_w_gu, qs__op_xs, qs__op_ws_gu, qs__op_act_q, qs__op_act_s };
        \\    QS_SHARED(qs_u8, qs__tg_smem, 8704u) __attribute__((aligned(16)));
        \\    ::qs_cores::MoeDenseStage1SwigluQuantB256Core::template run<QsDirectDenseS1Binding>(qs__b, qs__params, qs__tg_smem QS_METAL_MIN_PASS_ATTRS);
        \\}
        \\
        ,
        .mut_needle = "((g_val / (1.0f + metal::exp(-g_val))) * acc_u[i_])",
        .mut_replacement = "((g_val / (1.0f + metal::exp(g_val))) * acc_u[i_])",
        .file_gen = "air_dense_s1_gen.metal",
        .file_dir = "air_dense_s1_dir.metal",
        .file_mut = "air_dense_s1_mut.metal",
    },
    // Proof 36: Prefill Attention Gate-Mul + FWHT-256 + INT8 Quant (`QsaAttnGateMulQuantPrefillCore`, L215/L729).
    .{
        .name = "qsa_attn_gate_mul_quant_prefill_bf16",
        .filename = "qsa_attn_gate_mul_quant_prefill_bf16_metal.metal",
        .k_marker = "QS_KERNEL qs_fus__qsa_attn_gate_mul_quant_prefill_bf16(",
        .gen_fn = "qs_fus__qsa_attn_gate_mul_quant_prefill_bf16",
        .dir_fn = "qs_direct__qsa_attn_gate_mul_quant_prefill_bf16",
        .direct_tail =
        \\struct QsDirectAttnEpi4Binding {
        \\    typedef ::QsChain<::QsIdentityHook, ::qs_hooks::AttnGateMulLoader, ::qs_hooks::Fwht256TransformHook> in_t;
        \\    typedef ::qs_hooks::AttnQuantI8Store store_t;
        \\};
        \\QS_KERNEL qs_direct__qsa_attn_gate_mul_quant_prefill_bf16(
        \\    QS_BUF_IN(qs_bf16, qs__op_attn_out, 0),
        \\    QS_BUF_IN(qs_bf16, qs__op_q_proj, 1),
        \\    QS_BUF_OUT(qs_i8, qs__op_xq, 2),
        \\    QS_BUF_OUT(float, qs__op_xs, 3),
        \\    QS_PARAM(::qs_gen__qsa_attn_gate_mul_quant_prefill_bf16__metal::Params, qs__params, 4)
        \\    QS_METAL_MIN_ATTRS
        \\) {
        \\    ::qs_gen__qsa_attn_gate_mul_quant_prefill_bf16__metal::Bindings qs__b = { qs__op_attn_out, qs__op_q_proj, qs__op_xq, qs__op_xs };
        \\    ::qs_cores::QsaAttnGateMulQuantPrefillCore::template run<QsDirectAttnEpi4Binding>(qs__b, qs__params QS_METAL_MIN_PASS_ATTRS);
        \\}
        \\
        ,
        .mut_needle = "metal::fast::divide(1.0f, 1.0f + metal::fast::exp(-float(g0[0])))",
        .mut_replacement = "metal::fast::divide(1.0f, 1.0f + metal::fast::exp(float(g0[0])))",
        .file_gen = "air_attn_epi4_gen.metal",
        .file_dir = "air_attn_epi4_dir.metal",
        .file_mut = "air_attn_epi4_mut.metal",
    },
    // Proof 37: Prefill Attention Q/K/V Prep + Q INT8 Quant (`QsaAttnPrefillQkvPrepQuantCore`, L267).
    .{
        .name = "qsa_attn_prefill_qkv_prep_quant_bf16",
        .filename = "qsa_attn_prefill_qkv_prep_quant_bf16_metal.metal",
        .k_marker = "QS_KERNEL qs_fus__qsa_attn_prefill_qkv_prep_quant_bf16(",
        .gen_fn = "qs_fus__qsa_attn_prefill_qkv_prep_quant_bf16",
        .dir_fn = "qs_direct__qsa_attn_prefill_qkv_prep_quant_bf16",
        .direct_tail =
        \\struct QsDirectAttnQkvPrepBinding {
        \\    typedef ::QsChain<::QsIdentityHook, ::qs_hooks::AttnQkvStridedLoader, ::qs_hooks::AttnRmsNormRope64Hook> in_t;
        \\    typedef ::qs_hooks::AttnQkvPrepStore store_t;
        \\};
        \\QS_KERNEL qs_direct__qsa_attn_prefill_qkv_prep_quant_bf16(
        \\    QS_BUF_IN(qs_bf16, qs__op_q_proj, 0),
        \\    QS_BUF_IN(qs_bf16, qs__op_k_proj, 1),
        \\    QS_BUF_IN(qs_bf16, qs__op_v_proj, 2),
        \\    QS_BUF_IN(qs_bf16, qs__op_q_norm, 3),
        \\    QS_BUF_IN(qs_bf16, qs__op_k_norm, 4),
        \\    QS_BUF_OUT(qs_i8, qs__op_q_q, 5),
        \\    QS_BUF_OUT(float, qs__op_q_s, 6),
        \\    QS_BUF_OUT(qs_bf16, qs__op_ok, 7),
        \\    QS_BUF_OUT(qs_bf16, qs__op_ov, 8),
        \\    QS_PARAM(::qs_gen__qsa_attn_prefill_qkv_prep_quant_bf16__metal::Params, qs__params, 9)
        \\    QS_METAL_MIN_ATTRS
        \\) {
        \\    ::qs_gen__qsa_attn_prefill_qkv_prep_quant_bf16__metal::Bindings qs__b = { qs__op_q_proj, qs__op_k_proj, qs__op_v_proj, qs__op_q_norm, qs__op_k_norm, qs__op_q_q, qs__op_q_s, qs__op_ok, qs__op_ov };
        \\    QS_SHARED(qs_u8, qs__tg_smem, 512u) __attribute__((aligned(16)));
        \\    ::qs_cores::QsaAttnPrefillQkvPrepQuantCore::template run<QsDirectAttnQkvPrepBinding>(qs__b, qs__params, qs__tg_smem QS_METAL_MIN_PASS_ATTRS);
        \\}
        \\
        ,
        .mut_needle = "const float qsc = qs_floor_scale_f32(amax, 1e-20f) / 127.0f;",
        .mut_replacement = "const float qsc = (qs_floor_scale_f32(amax, 1e-20f) + 1.0f) / 127.0f;",
        .file_gen = "air_attn_qkv_prep_gen.metal",
        .file_dir = "air_attn_qkv_prep_dir.metal",
        .file_mut = "air_attn_qkv_prep_mut.metal",
    },
    // Proof 40: Split-K Dense Reduction (`DenseSplitKReduceCore`, `src/kernels/reduce.metal` counterpart).
    .{
        .name = "dense_splitk_reduce_f32_bf16",
        .filename = "dense_splitk_reduce_f32_bf16_metal.metal",
        .k_marker = "QS_KERNEL qs_fus__dense_splitk_reduce_f32_bf16(",
        .gen_fn = "qs_fus__dense_splitk_reduce_f32_bf16",
        .dir_fn = "qs_direct__dense_splitk_reduce_f32_bf16",
        .direct_tail =
        \\struct QsDirectSplitKReduceBinding {
        \\    typedef ::qs_hooks::SplitKPartF32Loader in_t;
        \\    typedef ::qs_hooks::SplitKReducePlainBf16Store store_t;
        \\};
        \\QS_KERNEL qs_direct__dense_splitk_reduce_f32_bf16(
        \\    QS_BUF_IN(float, qs__op_part, 0),
        \\    QS_BUF_OUT(qs_bf16, qs__op_y, 1),
        \\    QS_PARAM(::qs_gen__dense_splitk_reduce_f32_bf16__metal::Params, qs__params, 2)
        \\    QS_METAL_MIN_ATTRS
        \\) {
        \\    ::qs_gen__dense_splitk_reduce_f32_bf16__metal::Bindings qs__b = { qs__op_part, qs__op_y };
        \\    ::qs_cores::DenseSplitKReduceCore::template run<QsDirectSplitKReduceBinding>(qs__b, qs__params QS_METAL_MIN_PASS_ATTRS);
        \\}
        \\
        ,
        .mut_needle = "acc += b.qs__op_part[size_t(s) * total + size_t(idx)];",
        .mut_replacement = "acc += b.qs__op_part[size_t(s) * total + size_t(idx)] + 1.0f;",
        .file_gen = "air_splitk_reduce_gen.metal",
        .file_dir = "air_splitk_reduce_dir.metal",
        .file_mut = "air_splitk_reduce_mut.metal",
    },
    // Proof 41: Hardware NAX W8A16 B256F (`NaxW8A16Core`, served TSV row L248 `tnx_hint8_w8a16_b256_bn32_ks4`).
    .{
        .name = "nax_int8_w8a16_b256_bm16_bn32_ks4_bf16",
        .filename = "nax_int8_w8a16_b256_bm16_bn32_ks4_bf16_metal.metal",
        .k_marker = "QS_KERNEL qs_fus__nax_int8_w8a16_b256_bm16_bn32_ks4_bf16(",
        .gen_fn = "qs_fus__nax_int8_w8a16_b256_bm16_bn32_ks4_bf16",
        .dir_fn = "qs_direct__nax_int8_w8a16_b256_bm16_bn32_ks4_bf16",
        .direct_tail =
        \\struct QsDirectW8A16B256Binding {
        \\    typedef ::qs_hooks::W8A16B256Bm16Bn32Ks4Loader in_t;
        \\    typedef ::qs_hooks::W8A16Bf16Store store_t;
        \\};
        \\QS_KERNEL qs_direct__nax_int8_w8a16_b256_bm16_bn32_ks4_bf16(
        \\    QS_BUF_IN(qs_bf16, qs__op_x_rot, 0),
        \\    QS_BUF_IN(qs_i8, qs__op_wq, 1),
        \\    QS_BUF_IN(float, qs__op_ws, 2),
        \\    QS_BUF_OUT(qs_bf16, qs__op_y, 3),
        \\    QS_PARAM(::qs_gen__nax_int8_w8a16_b256_bm16_bn32_ks4_bf16__metal::Params, qs__params, 4)
        \\    QS_METAL_MIN_ATTRS
        \\) {
        \\    ::qs_gen__nax_int8_w8a16_b256_bm16_bn32_ks4_bf16__metal::Bindings qs__b = { qs__op_x_rot, qs__op_wq, qs__op_ws, qs__op_y };
        \\    QS_SHARED(qs_u8, qs__tg_smem, ::qs_cores::NaxW8A16Core::template smem_bytes<QsDirectW8A16B256Binding>()) __attribute__((aligned(16)));
        \\    ::qs_cores::NaxW8A16Core::template run<QsDirectW8A16B256Binding>(qs__b, qs__params, qs__tg_smem QS_METAL_MIN_PASS_ATTRS);
        \\}
        \\
        ,
        .mut_needle = "acc[idx_] = metal::fma(ct_c[idx_], wsv, acc[idx_]);",
        .mut_replacement = "acc[idx_] = metal::fma(ct_c[idx_], wsv, acc[idx_] + 1.0f);",
        .file_gen = "air_w8a16_b256_gen.metal",
        .file_dir = "air_w8a16_b256_dir.metal",
        .file_mut = "air_w8a16_b256_mut.metal",
    },
    // Proof 42: Hardware NAX W8A16 HW RF (`NaxW8A16Core`, `hint8_w8a16_hw.metal` counterpart, 0 allocas).
    .{
        .name = "nax_int8_w8a16_hw_bn64_ks2_bf16",
        .filename = "nax_int8_w8a16_hw_bn64_ks2_bf16_metal.metal",
        .k_marker = "QS_KERNEL qs_fus__nax_int8_w8a16_hw_bn64_ks2_bf16(",
        .gen_fn = "qs_fus__nax_int8_w8a16_hw_bn64_ks2_bf16",
        .dir_fn = "qs_direct__nax_int8_w8a16_hw_bn64_ks2_bf16",
        .direct_tail =
        \\struct QsDirectW8A16HwBinding {
        \\    typedef ::qs_hooks::W8A16HwBn64Ks2Loader in_t;
        \\    typedef ::qs_hooks::W8A16Bf16Store store_t;
        \\};
        \\QS_KERNEL qs_direct__nax_int8_w8a16_hw_bn64_ks2_bf16(
        \\    QS_BUF_IN(qs_bf16, qs__op_x_rot, 0),
        \\    QS_BUF_IN(qs_i8, qs__op_wq, 1),
        \\    QS_BUF_IN(float, qs__op_ws, 2),
        \\    QS_BUF_OUT(qs_bf16, qs__op_y, 3),
        \\    QS_PARAM(::qs_gen__nax_int8_w8a16_hw_bn64_ks2_bf16__metal::Params, qs__params, 4)
        \\    QS_METAL_MIN_ATTRS
        \\) {
        \\    ::qs_gen__nax_int8_w8a16_hw_bn64_ks2_bf16__metal::Bindings qs__b = { qs__op_x_rot, qs__op_wq, qs__op_ws, qs__op_y };
        \\    QS_SHARED(qs_u8, qs__tg_smem, ::qs_cores::NaxW8A16Core::template smem_bytes<QsDirectW8A16HwBinding>()) __attribute__((aligned(16)));
        \\    ::qs_cores::NaxW8A16Core::template run<QsDirectW8A16HwBinding>(qs__b, qs__params, qs__tg_smem QS_METAL_MIN_PASS_ATTRS);
        \\}
        \\
        ,
        .mut_needle = "ct_c[idx_] += red[base + int(idx_) * 32 + int(lane)];",
        .mut_replacement = "ct_c[idx_] += red[base + int(idx_) * 32 + int(lane)] + 1.0f;",
        .file_gen = "air_w8a16_hw_gen.metal",
        .file_dir = "air_w8a16_hw_dir.metal",
        .file_mut = "air_w8a16_hw_mut.metal",
    },
    // Proof 42: HC Affine Q8-G64 Prefill Norm + Inject (`HcAffineQ8G64PrefillNormCore`).
    .{
        .name = "hc_affine_q8g64_prefill_norm_write_inj",
        .filename = "hc_affine_q8g64_prefill_norm_write_inj_metal.metal",
        .k_marker = "QS_KERNEL qs_fus__hc_affine_q8g64_prefill_norm_write_inj(",
        .gen_fn = "qs_fus__hc_affine_q8g64_prefill_norm_write_inj",
        .dir_fn = "qs_direct__hc_affine_q8g64_prefill_norm_write_inj",
        .direct_tail =
        \\struct QsDirectHcAffineQ8G64PrefillNormBinding {
        \\    typedef ::qs_hooks::HcAffinePrefillNormWriteWithInjLoader in_t;
        \\    typedef ::qs_hooks::HcAffinePrefillNormWriteWithInjStore store_t;
        \\};
        \\QS_KERNEL qs_direct__hc_affine_q8g64_prefill_norm_write_inj(
        \\    QS_BUF_IN(qs_bf16, qs__op_h_in, 0),
        \\    QS_BUF_IN(qs_bf16, qs__op_norm_w, 1),
        \\    QS_BUF_IN(qs_u32, qs__op_inject_w, 2),
        \\    QS_BUF_IN(qs_bf16, qs__op_inject_s, 3),
        \\    QS_BUF_IN(qs_bf16, qs__op_inject_b, 4),
        \\    QS_BUF_IN(qs_bf16, qs__op_sigtab, 5),
        \\    QS_BUF_IN(qs_bf16, qs__op_prev_out, 6),
        \\    QS_BUF_IN(qs_bf16, qs__op_prev_inj, 7),
        \\    QS_BUF_OUT(qs_bf16, qs__op_xn, 8),
        \\    QS_BUF_OUT(qs_bf16, qs__op_h_next, 9),
        \\    QS_BUF_OUT(qs_bf16, qs__op_inj, 10),
        \\    QS_PARAM(::qs_gen__hc_affine_q8g64_prefill_norm_write_inj__metal::Params, qs__params, 11)
        \\    QS_METAL_MIN_TIDX_ATTRS
        \\) {
        \\    ::qs_gen__hc_affine_q8g64_prefill_norm_write_inj__metal::Bindings qs__b = { qs__op_h_in, qs__op_norm_w, qs__op_inject_w, qs__op_inject_s, qs__op_inject_b, qs__op_sigtab, qs__op_prev_out, qs__op_prev_inj, qs__op_xn, qs__op_h_next, qs__op_inj };
        \\    QS_SHARED(float, qs__tg_partial, 32u) __attribute__((aligned(16)));
        \\    QS_SHARED(float, qs__tg_ipart, 64u) __attribute__((aligned(16)));
        \\    ::qs_cores::HcAffineQ8G64PrefillNormCore::template run<QsDirectHcAffineQ8G64PrefillNormBinding>(qs__b, qs__params, qs__tg_partial, qs__tg_ipart QS_METAL_MIN_TIDX_PASS_ATTRS);
        \\}
        \\
        ,
        .mut_needle = "const bfloat two = bfloat(2.0f);",
        .mut_replacement = "const bfloat two = bfloat(3.0f);",
        .file_gen = "air_hc_affine_q8g64_pf_norm_gen.metal",
        .file_dir = "air_hc_affine_q8g64_pf_norm_dir.metal",
        .file_mut = "air_hc_affine_q8g64_pf_norm_mut.metal",
    },
    // Proof 41: HC Affine Q8-G64 Prefill Up+Mix NAX (`HcAffineQ8G64PrefillUpMixCore`).
    .{
        .name = "hc_affine_q8g64_prefill_upmix",
        .filename = "hc_affine_q8g64_prefill_upmix_metal.metal",
        .k_marker = "QS_KERNEL qs_fus__hc_affine_q8g64_prefill_upmix(",
        .gen_fn = "qs_fus__hc_affine_q8g64_prefill_upmix",
        .dir_fn = "qs_direct__hc_affine_q8g64_prefill_upmix",
        .direct_tail =
        \\struct QsDirectHcAffineQ8G64PrefillUpMixBinding {
        \\    typedef ::qs_hooks::HcAffineQ8PrefillUpMixLoader in_t;
        \\    typedef ::qs_hooks::HcAffineQ8PrefillUpMixStore store_t;
        \\};
        \\QS_KERNEL qs_direct__hc_affine_q8g64_prefill_upmix(
        \\    QS_BUF_IN(qs_bf16, qs__op_act, 0),
        \\    QS_BUF_IN(qs_u32, qs__op_up_w, 1),
        \\    QS_BUF_IN(qs_bf16, qs__op_up_s, 2),
        \\    QS_BUF_IN(qs_bf16, qs__op_up_b, 3),
        \\    QS_BUF_IN(qs_bf16, qs__op_xn, 4),
        \\    QS_BUF_IN(qs_bf16, qs__op_sigtab, 5),
        \\    QS_BUF_OUT(qs_bf16, qs__op_mixed, 6),
        \\    QS_PARAM(::qs_gen__hc_affine_q8g64_prefill_upmix__metal::Params, qs__params, 7)
        \\    QS_METAL_MIN_TIDX_ATTRS
        \\) {
        \\    ::qs_gen__hc_affine_q8g64_prefill_upmix__metal::Bindings qs__b = { qs__op_act, qs__op_up_w, qs__op_up_s, qs__op_up_b, qs__op_xn, qs__op_sigtab, qs__op_mixed };
        \\    QS_SHARED(qs_native_bf16, qs__tg_ws, 4608u) __attribute__((aligned(16)));
        \\    QS_SHARED(qs_native_bf16, qs__tg_half01, 1024u) __attribute__((aligned(16)));
        \\    ::qs_cores::HcAffineQ8G64PrefillUpMixCore::template run<QsDirectHcAffineQ8G64PrefillUpMixBinding>(qs__b, qs__params, qs__tg_ws, qs__tg_half01 QS_METAL_MIN_TIDX_PASS_ATTRS);
        \\}
        \\
        ,
        .mut_needle = " * 0.25f",
        .mut_replacement = " * 0.50f",
        .file_gen = "air_hc_affine_q8g64_pf_upmix_gen.metal",
        .file_dir = "air_hc_affine_q8g64_pf_upmix_dir.metal",
        .file_mut = "air_hc_affine_q8g64_pf_upmix_mut.metal",
    },
    // Proof 44: MoE Prefill Route Scan + Active-Tile Builder BM=64 (`NaxBf16MoePrefillRouteScanTilesCore`, verbatim main).
    .{
        .name = "nax_bf16_moe_prefill_route_scan_tiles",
        .filename = "nax_bf16_moe_prefill_route_scan_tiles_metal.metal",
        .k_marker = "QS_KERNEL qs_fus__nax_bf16_moe_prefill_route_scan_tiles(",
        .gen_fn = "qs_fus__nax_bf16_moe_prefill_route_scan_tiles",
        .dir_fn = "qs_direct__nax_bf16_moe_prefill_route_scan_tiles",
        .direct_tail =
        \\struct QsDirectMoeRouteScanTilesBinding {
        \\    typedef ::qs_hooks::NaxBf16MoeRouteScanTilesLoader in_t;
        \\    typedef ::qs_hooks::NaxBf16MoeRouteScanTilesStore store_t;
        \\};
        \\QS_KERNEL qs_direct__nax_bf16_moe_prefill_route_scan_tiles(
        \\    QS_BUF_IN(qs_u32, qs__op_counts, 0),
        \\    QS_BUF_OUT(qs_u32, qs__op_offsets, 1),
        \\    QS_BUF_OUT(qs_u32, qs__op_tiles, 2),
        \\    QS_BUF_OUT(qs_u32, qs__op_tile_count, 3),
        \\    QS_PARAM(::qs_gen__nax_bf16_moe_prefill_route_scan_tiles__metal::Params, qs__params, 4)
        \\    QS_METAL_MIN_TIDX_ATTRS
        \\) {
        \\    ::qs_gen__nax_bf16_moe_prefill_route_scan_tiles__metal::Bindings qs__b = { qs__op_counts, qs__op_offsets, qs__op_tiles, qs__op_tile_count };
        \\    QS_SHARED(qs_u32, qs__tg_totals, 256u) __attribute__((aligned(16)));
        \\    QS_SHARED(qs_u32, qs__tg_ntiles, 256u) __attribute__((aligned(16)));
        \\    ::qs_cores::NaxBf16MoePrefillRouteScanTilesCore::template run<QsDirectMoeRouteScanTilesBinding>(qs__b, qs__params, qs__tg_totals, qs__tg_ntiles QS_METAL_MIN_TIDX_PASS_ATTRS);
        \\}
        \\
        ,
        .mut_needle = "Store::storeTileCount(b, total_tiles);",
        .mut_replacement = "Store::storeTileCount(b, total_tiles + 1u);",
        .file_gen = "air_moe_pf_scan_gen.metal",
        .file_dir = "air_moe_pf_scan_dir.metal",
        .file_mut = "air_moe_pf_scan_mut.metal",
    },
    // Proof 44b: MoE Prefill Route Scan + Active-Tile Builder BM=128 (`NaxBf16MoePrefillRouteScanTilesCore`).
    .{
        .name = "nax_bf16_moe_prefill_route_scan_tiles_bm128",
        .filename = "nax_bf16_moe_prefill_route_scan_tiles_bm128_metal.metal",
        .k_marker = "QS_KERNEL qs_fus__nax_bf16_moe_prefill_route_scan_tiles_bm128(",
        .gen_fn = "qs_fus__nax_bf16_moe_prefill_route_scan_tiles_bm128",
        .dir_fn = "qs_direct__nax_bf16_moe_prefill_route_scan_tiles_bm128",
        .direct_tail =
        \\struct QsDirectMoeRouteScanTilesBm128Binding {
        \\    typedef ::qs_hooks::NaxBf16MoeRouteScanTilesBm128Loader in_t;
        \\    typedef ::qs_hooks::NaxBf16MoeRouteScanTilesStore store_t;
        \\};
        \\QS_KERNEL qs_direct__nax_bf16_moe_prefill_route_scan_tiles_bm128(
        \\    QS_BUF_IN(qs_u32, qs__op_counts, 0),
        \\    QS_BUF_OUT(qs_u32, qs__op_offsets, 1),
        \\    QS_BUF_OUT(qs_u32, qs__op_tiles, 2),
        \\    QS_BUF_OUT(qs_u32, qs__op_tile_count, 3),
        \\    QS_PARAM(::qs_gen__nax_bf16_moe_prefill_route_scan_tiles_bm128__metal::Params, qs__params, 4)
        \\    QS_METAL_MIN_TIDX_ATTRS
        \\) {
        \\    ::qs_gen__nax_bf16_moe_prefill_route_scan_tiles_bm128__metal::Bindings qs__b = { qs__op_counts, qs__op_offsets, qs__op_tiles, qs__op_tile_count };
        \\    QS_SHARED(qs_u32, qs__tg_totals, 256u) __attribute__((aligned(16)));
        \\    QS_SHARED(qs_u32, qs__tg_ntiles, 256u) __attribute__((aligned(16)));
        \\    ::qs_cores::NaxBf16MoePrefillRouteScanTilesCore::template run<QsDirectMoeRouteScanTilesBm128Binding>(qs__b, qs__params, qs__tg_totals, qs__tg_ntiles QS_METAL_MIN_TIDX_PASS_ATTRS);
        \\}
        \\
        ,
        .mut_needle = "Store::storeTileCount(b, total_tiles);",
        .mut_replacement = "Store::storeTileCount(b, total_tiles + 1u);",
        .file_gen = "air_moe_pf_scan128_gen.metal",
        .file_dir = "air_moe_pf_scan128_dir.metal",
        .file_mut = "air_moe_pf_scan128_mut.metal",
    },
    // Proof 41: MoE Compact Active-Tile Q4-G64 Gate+Up SwiGLU BM=64 (`NaxBf16MoeCompactQ4G64Core`, verbatim main).
    .{
        .name = "nax_bf16_moe_compact_q4_g64_gateup_swiglu",
        .filename = "nax_bf16_moe_compact_q4_g64_gateup_swiglu_metal.metal",
        .k_marker = "QS_KERNEL qs_fus__nax_bf16_moe_compact_q4_g64_gateup_swiglu(",
        .gen_fn = "qs_fus__nax_bf16_moe_compact_q4_g64_gateup_swiglu",
        .dir_fn = "qs_direct__nax_bf16_moe_compact_q4_g64_gateup_swiglu",
        .direct_tail =
        \\struct QsDirectMoeCompactQ4GateUpBinding {
        \\    typedef ::qs_hooks::NaxBf16MoeCompactQ4GateUpSwigluLoader in_t;
        \\    typedef ::qs_hooks::NaxBf16MoeCompactQ4GateUpSwigluStore store_t;
        \\};
        \\QS_KERNEL qs_direct__nax_bf16_moe_compact_q4_g64_gateup_swiglu(
        \\    QS_BUF_IN(qs_bf16, qs__op_x, 0),
        \\    QS_BUF_IN(qs_u32, qs__op_w_q, 1),
        \\    QS_BUF_IN(qs_bf16, qs__op_w_s, 2),
        \\    QS_BUF_IN(qs_bf16, qs__op_w_b, 3),
        \\    QS_BUF_IN(qs_u32, qs__op_tiles, 4),
        \\    QS_BUF_IN(qs_u32, qs__op_tile_count, 5),
        \\    QS_BUF_IN(qs_u32, qs__op_row_map, 6),
        \\    QS_BUF_IN(qs_bf16, qs__op_sigtab, 7),
        \\    QS_BUF_OUT(qs_bf16, qs__op_y, 8),
        \\    QS_PARAM(::qs_gen__nax_bf16_moe_compact_q4_g64_gateup_swiglu__metal::Params, qs__params, 9)
        \\    QS_METAL_MIN_TIDX_ATTRS
        \\) {
        \\    ::qs_gen__nax_bf16_moe_compact_q4_g64_gateup_swiglu__metal::Bindings qs__b = { qs__op_x, qs__op_w_q, qs__op_w_s, qs__op_w_b, qs__op_tiles, qs__op_tile_count, qs__op_row_map, qs__op_sigtab, qs__op_y };
        \\    QS_SHARED(qs_native_bf16, qs__tg_ws, 4608u) __attribute__((aligned(16)));
        \\    ::qs_cores::NaxBf16MoeCompactQ4G64Core::template run<QsDirectMoeCompactQ4GateUpBinding>(qs__b, qs__params, qs__tg_ws QS_METAL_MIN_TIDX_PASS_ATTRS);
        \\}
        \\
        ,
        .mut_needle = "bfloat(a0 * bfloat(u4[0]))",
        .mut_replacement = "bfloat(a0 * bfloat(u4[0]) + bfloat(1.0f))",
        .file_gen = "air_moe_pf_gu_gen.metal",
        .file_dir = "air_moe_pf_gu_dir.metal",
        .file_mut = "air_moe_pf_gu_mut.metal",
    },
    // Proof 41b: MoE Compact Active-Tile Q4-G64 Gate+Up SwiGLU BM=128 (`NaxBf16MoeCompactQ4G64Core`).
    .{
        .name = "nax_bf16_moe_compact_q4_g64_gateup_swiglu_bm128",
        .filename = "nax_bf16_moe_compact_q4_g64_gateup_swiglu_bm128_metal.metal",
        .k_marker = "QS_KERNEL qs_fus__nax_bf16_moe_compact_q4_g64_gateup_swiglu_bm128(",
        .gen_fn = "qs_fus__nax_bf16_moe_compact_q4_g64_gateup_swiglu_bm128",
        .dir_fn = "qs_direct__nax_bf16_moe_compact_q4_g64_gateup_swiglu_bm128",
        .direct_tail =
        \\struct QsDirectMoeCompactQ4GateUpBm128Binding {
        \\    typedef ::qs_hooks::NaxBf16MoeCompactQ4GateUpSwigluBm128Loader in_t;
        \\    typedef ::qs_hooks::NaxBf16MoeCompactQ4GateUpSwigluStore store_t;
        \\};
        \\QS_KERNEL qs_direct__nax_bf16_moe_compact_q4_g64_gateup_swiglu_bm128(
        \\    QS_BUF_IN(qs_bf16, qs__op_x, 0),
        \\    QS_BUF_IN(qs_u32, qs__op_w_q, 1),
        \\    QS_BUF_IN(qs_bf16, qs__op_w_s, 2),
        \\    QS_BUF_IN(qs_bf16, qs__op_w_b, 3),
        \\    QS_BUF_IN(qs_u32, qs__op_tiles, 4),
        \\    QS_BUF_IN(qs_u32, qs__op_tile_count, 5),
        \\    QS_BUF_IN(qs_u32, qs__op_row_map, 6),
        \\    QS_BUF_IN(qs_bf16, qs__op_sigtab, 7),
        \\    QS_BUF_OUT(qs_bf16, qs__op_y, 8),
        \\    QS_PARAM(::qs_gen__nax_bf16_moe_compact_q4_g64_gateup_swiglu_bm128__metal::Params, qs__params, 9)
        \\    QS_METAL_MIN_TIDX_ATTRS
        \\) {
        \\    ::qs_gen__nax_bf16_moe_compact_q4_g64_gateup_swiglu_bm128__metal::Bindings qs__b = { qs__op_x, qs__op_w_q, qs__op_w_s, qs__op_w_b, qs__op_tiles, qs__op_tile_count, qs__op_row_map, qs__op_sigtab, qs__op_y };
        \\    QS_SHARED(qs_native_bf16, qs__tg_ws, 9216u) __attribute__((aligned(16)));
        \\    ::qs_cores::NaxBf16MoeCompactQ4G64Core::template run<QsDirectMoeCompactQ4GateUpBm128Binding>(qs__b, qs__params, qs__tg_ws QS_METAL_MIN_TIDX_PASS_ATTRS);
        \\}
        \\
        ,
        .mut_needle = "bfloat(a0 * bfloat(u4[0]))",
        .mut_replacement = "bfloat(a0 * bfloat(u4[0]) + bfloat(1.0f))",
        .file_gen = "air_moe_pf_gu128_gen.metal",
        .file_dir = "air_moe_pf_gu128_dir.metal",
        .file_mut = "air_moe_pf_gu128_mut.metal",
    },
    // Proof 42: MoE Compact Active-Tile Q4-G64 Down BM=64 (`NaxBf16MoeCompactQ4G64Core`, verbatim main).
    .{
        .name = "nax_bf16_moe_compact_q4_g64_down",
        .filename = "nax_bf16_moe_compact_q4_g64_down_metal.metal",
        .k_marker = "QS_KERNEL qs_fus__nax_bf16_moe_compact_q4_g64_down(",
        .gen_fn = "qs_fus__nax_bf16_moe_compact_q4_g64_down",
        .dir_fn = "qs_direct__nax_bf16_moe_compact_q4_g64_down",
        .direct_tail =
        \\struct QsDirectMoeCompactQ4DownBinding {
        \\    typedef ::qs_hooks::NaxBf16MoeCompactQ4DownLoader in_t;
        \\    typedef ::qs_hooks::NaxBf16MoeCompactQ4DownStore store_t;
        \\};
        \\QS_KERNEL qs_direct__nax_bf16_moe_compact_q4_g64_down(
        \\    QS_BUF_IN(qs_bf16, qs__op_x, 0),
        \\    QS_BUF_IN(qs_u32, qs__op_w_q, 1),
        \\    QS_BUF_IN(qs_bf16, qs__op_w_s, 2),
        \\    QS_BUF_IN(qs_bf16, qs__op_w_b, 3),
        \\    QS_BUF_IN(qs_u32, qs__op_tiles, 4),
        \\    QS_BUF_IN(qs_u32, qs__op_tile_count, 5),
        \\    QS_BUF_OUT(qs_bf16, qs__op_y, 6),
        \\    QS_PARAM(::qs_gen__nax_bf16_moe_compact_q4_g64_down__metal::Params, qs__params, 7)
        \\    QS_METAL_MIN_TIDX_ATTRS
        \\) {
        \\    ::qs_gen__nax_bf16_moe_compact_q4_g64_down__metal::Bindings qs__b = { qs__op_x, qs__op_w_q, qs__op_w_s, qs__op_w_b, qs__op_tiles, qs__op_tile_count, qs__op_y };
        \\    QS_SHARED(qs_native_bf16, qs__tg_ws, 4608u) __attribute__((aligned(16)));
        \\    ::qs_cores::NaxBf16MoeCompactQ4G64Core::template run<QsDirectMoeCompactQ4DownBinding>(qs__b, qs__params, qs__tg_ws QS_METAL_MIN_TIDX_PASS_ATTRS);
        \\}
        \\
        ,
        .mut_needle = "bfloat(v0[0])",
        .mut_replacement = "bfloat(v0[0] + 1.0f)",
        .file_gen = "air_moe_pf_dn_gen.metal",
        .file_dir = "air_moe_pf_dn_dir.metal",
        .file_mut = "air_moe_pf_dn_mut.metal",
    },
    // Proof 42b: MoE Compact Active-Tile Q4-G64 Down BM=128 (`NaxBf16MoeCompactQ4G64Core`).
    .{
        .name = "nax_bf16_moe_compact_q4_g64_down_bm128",
        .filename = "nax_bf16_moe_compact_q4_g64_down_bm128_metal.metal",
        .k_marker = "QS_KERNEL qs_fus__nax_bf16_moe_compact_q4_g64_down_bm128(",
        .gen_fn = "qs_fus__nax_bf16_moe_compact_q4_g64_down_bm128",
        .dir_fn = "qs_direct__nax_bf16_moe_compact_q4_g64_down_bm128",
        .direct_tail =
        \\struct QsDirectMoeCompactQ4DownBm128Binding {
        \\    typedef ::qs_hooks::NaxBf16MoeCompactQ4DownBm128Loader in_t;
        \\    typedef ::qs_hooks::NaxBf16MoeCompactQ4DownStore store_t;
        \\};
        \\QS_KERNEL qs_direct__nax_bf16_moe_compact_q4_g64_down_bm128(
        \\    QS_BUF_IN(qs_bf16, qs__op_x, 0),
        \\    QS_BUF_IN(qs_u32, qs__op_w_q, 1),
        \\    QS_BUF_IN(qs_bf16, qs__op_w_s, 2),
        \\    QS_BUF_IN(qs_bf16, qs__op_w_b, 3),
        \\    QS_BUF_IN(qs_u32, qs__op_tiles, 4),
        \\    QS_BUF_IN(qs_u32, qs__op_tile_count, 5),
        \\    QS_BUF_OUT(qs_bf16, qs__op_y, 6),
        \\    QS_PARAM(::qs_gen__nax_bf16_moe_compact_q4_g64_down_bm128__metal::Params, qs__params, 7)
        \\    QS_METAL_MIN_TIDX_ATTRS
        \\) {
        \\    ::qs_gen__nax_bf16_moe_compact_q4_g64_down_bm128__metal::Bindings qs__b = { qs__op_x, qs__op_w_q, qs__op_w_s, qs__op_w_b, qs__op_tiles, qs__op_tile_count, qs__op_y };
        \\    QS_SHARED(qs_native_bf16, qs__tg_ws, 9216u) __attribute__((aligned(16)));
        \\    ::qs_cores::NaxBf16MoeCompactQ4G64Core::template run<QsDirectMoeCompactQ4DownBm128Binding>(qs__b, qs__params, qs__tg_ws QS_METAL_MIN_TIDX_PASS_ATTRS);
        \\}
        \\
        ,
        .mut_needle = "bfloat(v0[0])",
        .mut_replacement = "bfloat(v0[0] + 1.0f)",
        .file_gen = "air_moe_pf_dn128_gen.metal",
        .file_dir = "air_moe_pf_dn128_dir.metal",
        .file_mut = "air_moe_pf_dn128_mut.metal",
    },
    // Proof 43: MoE Deterministic Gather-Reduce + Shared Gate (`NaxBf16MoeGatherReduceCore`).
    .{
        .name = "nax_bf16_moe_gather_reduce_shared_bf16",
        .filename = "nax_bf16_moe_gather_reduce_shared_bf16_metal.metal",
        .k_marker = "QS_KERNEL qs_fus__nax_bf16_moe_gather_reduce_shared_bf16(",
        .gen_fn = "qs_fus__nax_bf16_moe_gather_reduce_shared_bf16",
        .dir_fn = "qs_direct__nax_bf16_moe_gather_reduce_shared_bf16",
        .direct_tail =
        \\struct QsDirectMoeGatherReduceSharedBinding {
        \\    typedef ::qs_hooks::NaxBf16MoeGatherReduceSharedLoader in_t;
        \\    typedef ::qs_hooks::NaxBf16MoeGatherReduceStore store_t;
        \\};
        \\QS_KERNEL qs_direct__nax_bf16_moe_gather_reduce_shared_bf16(
        \\    QS_BUF_IN(qs_bf16, qs__op_down_out, 0),
        \\    QS_BUF_IN(qs_u32, qs__op_inv_order, 1),
        \\    QS_BUF_IN(qs_bf16, qs__op_scores, 2),
        \\    QS_BUF_IN(qs_bf16, qs__op_shared_down, 3),
        \\    QS_BUF_IN(qs_bf16, qs__op_gate_logit, 4),
        \\    QS_BUF_IN(qs_bf16, qs__op_sigtab, 5),
        \\    QS_BUF_OUT(qs_bf16, qs__op_y_out, 6),
        \\    QS_PARAM(::qs_gen__nax_bf16_moe_gather_reduce_shared_bf16__metal::Params, qs__params, 7)
        \\    QS_METAL_MIN_TIDX_ATTRS
        \\) {
        \\    ::qs_gen__nax_bf16_moe_gather_reduce_shared_bf16__metal::Bindings qs__b = { qs__op_down_out, qs__op_inv_order, qs__op_scores, qs__op_shared_down, qs__op_gate_logit, qs__op_sigtab, qs__op_y_out };
        \\    ::qs_cores::NaxBf16MoeGatherReduceCore::template run<QsDirectMoeGatherReduceSharedBinding>(qs__b, qs__params QS_METAL_MIN_TIDX_PASS_ATTRS);
        \\}
        \\
        ,
        .mut_needle = "bfloat(acc[0] + bfloat(g * s4[0]))",
        .mut_replacement = "bfloat(acc[0] + bfloat(g * s4[0]) + bfloat(1.0f))",
        .file_gen = "air_moe_pf_red_gen.metal",
        .file_dir = "air_moe_pf_red_dir.metal",
        .file_mut = "air_moe_pf_red_mut.metal",
    },
    // Proof 46: Dense Prefill Attention Q/K/V Prep BF16 Store (`QsaAttnPrefillQkvPrepQuantCore` + `AttnQkvPrepBf16Store`).
    .{
        .name = "qsa_attn_prefill_qkv_prep_kv_bf16",
        .filename = "qsa_attn_prefill_qkv_prep_kv_bf16_metal.metal",
        .k_marker = "QS_KERNEL qs_fus__qsa_attn_prefill_qkv_prep_kv_bf16(",
        .gen_fn = "qs_fus__qsa_attn_prefill_qkv_prep_kv_bf16",
        .dir_fn = "qs_direct__qsa_attn_prefill_qkv_prep_kv_bf16",
        .direct_tail =
        \\struct QsDirectAttnQkvPrepBf16Binding {
        \\    typedef ::QsChain<::QsIdentityHook, ::qs_hooks::AttnQkvStridedLoader, ::qs_hooks::AttnRmsNormRope64Hook> in_t;
        \\    typedef ::qs_hooks::AttnQkvPrepBf16Store store_t;
        \\};
        \\QS_KERNEL qs_direct__qsa_attn_prefill_qkv_prep_kv_bf16(
        \\    QS_BUF_IN(qs_bf16, qs__op_q_proj, 0),
        \\    QS_BUF_IN(qs_bf16, qs__op_k_proj, 1),
        \\    QS_BUF_IN(qs_bf16, qs__op_v_proj, 2),
        \\    QS_BUF_IN(qs_bf16, qs__op_q_norm, 3),
        \\    QS_BUF_IN(qs_bf16, qs__op_k_norm, 4),
        \\    QS_BUF_OUT(qs_bf16, qs__op_oq, 5),
        \\    QS_BUF_OUT(qs_bf16, qs__op_ok, 6),
        \\    QS_BUF_OUT(qs_bf16, qs__op_ov, 7),
        \\    QS_PARAM(::qs_gen__qsa_attn_prefill_qkv_prep_kv_bf16__metal::Params, qs__params, 8)
        \\    QS_METAL_MIN_ATTRS
        \\) {
        \\    ::qs_gen__qsa_attn_prefill_qkv_prep_kv_bf16__metal::Bindings qs__b = { qs__op_q_proj, qs__op_k_proj, qs__op_v_proj, qs__op_q_norm, qs__op_k_norm, qs__op_oq, qs__op_ok, qs__op_ov };
        \\    QS_SHARED(qs_u8, qs__tg_smem, 512u) __attribute__((aligned(16)));
        \\    ::qs_cores::QsaAttnPrefillQkvPrepQuantCore::template run<QsDirectAttnQkvPrepBf16Binding>(qs__b, qs__params, qs__tg_smem QS_METAL_MIN_PASS_ATTRS);
        \\}
        \\
        ,
        .mut_needle = "*(device uint4*)(q_bf_dst + base) = q8_bf;",
        .mut_replacement = "*(device uint4*)(q_bf_dst + base) = q8_bf + uint4(1u);",
        .file_gen = "air_attn_qkv_prep_bf16_gen.metal",
        .file_dir = "air_attn_qkv_prep_bf16_dir.metal",
        .file_mut = "air_attn_qkv_prep_bf16_mut.metal",
    },
    // Proof 47: DFlash2 KV Norm+RoPE Contiguous Store (`Dflash2KvNormRopeCore` + `Dflash2KvNormRopeStore`).
    .{
        .name = "dflash2_kv_norm_rope_bf16",
        .filename = "dflash2_kv_norm_rope_bf16_metal.metal",
        .k_marker = "QS_KERNEL qs_fus__dflash2_kv_norm_rope_bf16(",
        .gen_fn = "qs_fus__dflash2_kv_norm_rope_bf16",
        .dir_fn = "qs_direct__dflash2_kv_norm_rope_bf16",
        .direct_tail =
        \\struct QsDirectDflash2KvNormRopeBinding {
        \\    typedef ::qs_hooks::Dflash2KvNormRopeLoader in_t;
        \\    typedef ::qs_hooks::Dflash2KvNormRopeStore store_t;
        \\};
        \\QS_KERNEL qs_direct__dflash2_kv_norm_rope_bf16(
        \\    QS_BUF_IN(qs_bf16, qs__op_kv, 0),
        \\    QS_BUF_IN(qs_bf16, qs__op_k_norm, 1),
        \\    QS_BUF_IN(qs_i32, qs__op_pos_arr, 2),
        \\    QS_BUF_OUT(qs_bf16, qs__op_k_out, 3),
        \\    QS_BUF_OUT(qs_bf16, qs__op_v_out, 4),
        \\    QS_PARAM(::qs_gen__dflash2_kv_norm_rope_bf16__metal::Params, qs__params, 5)
        \\    QS_METAL_MIN_ATTRS
        \\) {
        \\    ::qs_gen__dflash2_kv_norm_rope_bf16__metal::Bindings qs__b = { qs__op_kv, qs__op_k_norm, qs__op_pos_arr, qs__op_k_out, qs__op_v_out };
        \\    ::qs_cores::Dflash2KvNormRopeCore::template run<QsDirectDflash2KvNormRopeBinding>(qs__b, qs__params QS_METAL_MIN_PASS_ATTRS);
        \\}
        \\
        ,
        .mut_needle = "dst[i] = bfloat(a * ca - bv * sa);",
        .mut_replacement = "dst[i] = bfloat(a * ca - bv * sa + 1.0f);",
        .file_gen = "air_df2_kv_norm_rope_gen.metal",
        .file_dir = "air_df2_kv_norm_rope_dir.metal",
        .file_mut = "air_df2_kv_norm_rope_mut.metal",
    },
    // Proof 48: DFlash2 KV Norm+RoPE Circular Ring Store (`Dflash2KvNormRopeCore` + `Dflash2KvNormRopeRingStore`).
    .{
        .name = "dflash2_kv_norm_rope_ring_bf16",
        .filename = "dflash2_kv_norm_rope_ring_bf16_metal.metal",
        .k_marker = "QS_KERNEL qs_fus__dflash2_kv_norm_rope_ring_bf16(",
        .gen_fn = "qs_fus__dflash2_kv_norm_rope_ring_bf16",
        .dir_fn = "qs_direct__dflash2_kv_norm_rope_ring_bf16",
        .direct_tail =
        \\struct QsDirectDflash2KvNormRopeRingBinding {
        \\    typedef ::qs_hooks::Dflash2KvNormRopeLoader in_t;
        \\    typedef ::qs_hooks::Dflash2KvNormRopeRingStore store_t;
        \\};
        \\QS_KERNEL qs_direct__dflash2_kv_norm_rope_ring_bf16(
        \\    QS_BUF_IN(qs_bf16, qs__op_kv, 0),
        \\    QS_BUF_IN(qs_bf16, qs__op_k_norm, 1),
        \\    QS_BUF_IN(qs_i32, qs__op_pos_arr, 2),
        \\    QS_BUF_OUT(qs_bf16, qs__op_k_ring, 3),
        \\    QS_BUF_OUT(qs_bf16, qs__op_v_ring, 4),
        \\    QS_PARAM(::qs_gen__dflash2_kv_norm_rope_ring_bf16__metal::Params, qs__params, 5)
        \\    QS_METAL_MIN_ATTRS
        \\) {
        \\    ::qs_gen__dflash2_kv_norm_rope_ring_bf16__metal::Bindings qs__b = { qs__op_kv, qs__op_k_norm, qs__op_pos_arr, qs__op_k_ring, qs__op_v_ring };
        \\    ::qs_cores::Dflash2KvNormRopeCore::template run<QsDirectDflash2KvNormRopeRingBinding>(qs__b, qs__params QS_METAL_MIN_PASS_ATTRS);
        \\}
        \\
        ,
        .mut_needle = "const uint dst_row = (raw >= ring_cap) ? (raw - ring_cap) : raw;",
        .mut_replacement = "const uint dst_row = ((raw >= ring_cap) ? (raw - ring_cap) : raw) ^ 1u;",
        .file_gen = "air_df2_kv_norm_rope_ring_gen.metal",
        .file_dir = "air_df2_kv_norm_rope_ring_dir.metal",
        .file_mut = "air_df2_kv_norm_rope_ring_mut.metal",
    },
    // Proof 49: Wide-Row RowExactAffineQmvCore ROWS=8, RPS=2 (`nax_bf16_row_exact_q6_g64_r8_rps2_f32`, 0 allocas).
    .{
        .name = "nax_bf16_row_exact_q6_g64_r8_rps2_f32",
        .filename = "nax_bf16_row_exact_q6_g64_r8_rps2_f32_metal.metal",
        .k_marker = "QS_KERNEL qs_fus__nax_bf16_row_exact_q6_g64_r8_rps2_f32(",
        .gen_fn = "qs_fus__nax_bf16_row_exact_q6_g64_r8_rps2_f32",
        .dir_fn = "qs_direct__nax_bf16_row_exact_q6_g64_r8_rps2_f32",
        .direct_tail =
        \\struct QsDirectRowExactQ6R8F32Binding {
        \\    typedef ::qs_hooks::RowExactQ6G64R8Rps2Loader in_t;
        \\    typedef ::qs_hooks::RowExactStoreBf16AsF32 store_t;
        \\};
        \\QS_KERNEL qs_direct__nax_bf16_row_exact_q6_g64_r8_rps2_f32(
        \\    QS_BUF_IN(qs_u32, qs__op_w_q, 0),
        \\    QS_BUF_IN(qs_bf16, qs__op_x_in, 1),
        \\    QS_BUF_IN(qs_bf16, qs__op_scales, 2),
        \\    QS_BUF_IN(qs_bf16, qs__op_biases, 3),
        \\    QS_BUF_OUT(float, qs__op_y_out, 4),
        \\    QS_PARAM(::qs_gen__nax_bf16_row_exact_q6_g64_r8_rps2_f32__metal::Params, qs__params, 5)
        \\    QS_METAL_MIN_ATTRS
        \\) {
        \\    ::qs_gen__nax_bf16_row_exact_q6_g64_r8_rps2_f32__metal::Bindings qs__b = { qs__op_w_q, qs__op_x_in, qs__op_scales, qs__op_biases, qs__op_y_out };
        \\    ::qs_cores::RowExactAffineQmvCore::template run<QsDirectRowExactQ6R8F32Binding>(qs__b, qs__params QS_METAL_MIN_PASS_ATTRS);
        \\}
        \\
        ,
        .mut_needle = "a0 += sv0 * Traits::wdot6(wq0, xr) + sum * bv0;",
        .mut_replacement = "a0 += sv0 * Traits::wdot6(wq0, xr) + sum * bv0 + 1.0f;",
        .file_gen = "air_row_exact_q6_r8_f32_gen.metal",
        .file_dir = "air_row_exact_q6_r8_f32_dir.metal",
        .file_mut = "air_row_exact_q6_r8_f32_mut.metal",
    },
};

fn isAsciiDigit(ch: u8) bool {
    return ch >= '0' and ch <= '9';
}

/// Replace `#<digits>` attribute tokens only on numeric token boundaries so `#1` never
/// corrupts `#10`.
fn replaceAttrTokenOwned(
    allocator: std.mem.Allocator,
    input: []const u8,
    old_attr: []const u8,
    new_attr: []const u8,
) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(allocator);
    var pos: usize = 0;
    while (std.mem.indexOfPos(u8, input, pos, old_attr)) |hit| {
        const after = hit + old_attr.len;
        const boundary_ok = (after == input.len) or !isAsciiDigit(input[after]);
        if (boundary_ok) {
            try out.appendSlice(allocator, input[pos..hit]);
            try out.appendSlice(allocator, new_attr);
            pos = after;
        } else {
            try out.appendSlice(allocator, input[pos .. hit + 1]);
            pos = hit + 1;
        }
    }
    try out.appendSlice(allocator, input[pos..]);
    return out.toOwnedSlice(allocator);
}

/// Extract the Metal AIR (LLVM IR) function definition `define ... @<fn_name>(...) ... #K { ... }`
/// PLUS every `attributes #K = { ... }` group referenced on the function header line, normalizing
/// only the function symbol (`@<fn_name>` -> `@__NORM_FN__`, `@_ZZ<len><fn_name>` -> `@_ZZ__NORM_FN__`)
/// and attribute-group numbers (`#K` -> `#__ATTR_0__`, ...).
/// Matches Quicksilver's proven `zero_overhead_check.zig` comparison method verbatim: all instructions,
/// types, barriers, tensor ops, and attribute bodies stay intact.
fn extractNormalizedFnAndAttrsIr(
    allocator: std.mem.Allocator,
    ir_text: []const u8,
    fn_name: []const u8,
) ![]u8 {
    const needle = try std.fmt.allocPrint(allocator, "@{s}(", .{fn_name});
    defer allocator.free(needle);

    var pos: usize = 0;
    var fn_start: ?usize = null;
    var header_end: usize = 0;
    while (std.mem.indexOfPos(u8, ir_text, pos, "define ")) |dpos| {
        const line_end = std.mem.indexOfScalarPos(u8, ir_text, dpos, '\n') orelse ir_text.len;
        if (std.mem.indexOf(u8, ir_text[dpos..line_end], needle) != null) {
            fn_start = dpos;
            header_end = line_end;
            break;
        }
        pos = line_end;
    }
    const start = fn_start orelse {
        if (!builtin.is_test) {
            std.debug.print("[turbonax-air-check] missing AIR definition for @{s}\n", .{fn_name});
        }
        return error.MissingFunctionInIr;
    };
    const end_marker = std.mem.indexOfPos(u8, ir_text, start, "\n}\n") orelse
        return error.MalformedFunctionInIr;
    const raw_fn = ir_text[start .. end_marker + 3];
    const header_line = ir_text[start..header_end];

    // Collect every `#<digits>` attribute group referenced on the function header line.
    var attr_ids: [8][]const u8 = undefined;
    var attr_count: usize = 0;
    var scan: usize = 0;
    while (std.mem.indexOfScalarPos(u8, header_line, scan, '#')) |hpos| {
        var j = hpos + 1;
        while (j < header_line.len and isAsciiDigit(header_line[j])) : (j += 1) {}
        if (j > hpos + 1 and attr_count < attr_ids.len) {
            attr_ids[attr_count] = header_line[hpos..j];
            attr_count += 1;
        }
        scan = j;
    }

    const sym_pat = try std.fmt.allocPrint(allocator, "@{s}", .{fn_name});
    defer allocator.free(sym_pat);
    var norm_fn = try std.mem.replaceOwned(u8, allocator, raw_fn, sym_pat, "@__NORM_FN__");
    defer allocator.free(norm_fn);

    // Normalize C++ mangled function-local static/threadgroup symbol prefixes (`@_ZZ<len><fn_name>`).
    const local_pat = try std.fmt.allocPrint(allocator, "@_ZZ{d}{s}", .{ fn_name.len, fn_name });
    defer allocator.free(local_pat);
    if (std.mem.indexOf(u8, norm_fn, local_pat) != null) {
        const next_local = try std.mem.replaceOwned(u8, allocator, norm_fn, local_pat, "@_ZZ__NORM_FN__");
        allocator.free(norm_fn);
        norm_fn = next_local;
    }

    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(allocator);

    var attr_lines: std.ArrayList(u8) = .empty;
    defer attr_lines.deinit(allocator);
    for (attr_ids[0..attr_count], 0..) |aid, idx| {
        const norm_id = try std.fmt.allocPrint(allocator, "#__ATTR_{d}__", .{idx});
        defer allocator.free(norm_id);

        const next_fn = try replaceAttrTokenOwned(allocator, norm_fn, aid, norm_id);
        allocator.free(norm_fn);
        norm_fn = next_fn;

        const attr_prefix = try std.fmt.allocPrint(allocator, "attributes {s} = ", .{aid});
        defer allocator.free(attr_prefix);
        if (std.mem.indexOf(u8, ir_text, attr_prefix)) |apos| {
            const aline_end = std.mem.indexOfScalarPos(u8, ir_text, apos, '\n') orelse ir_text.len;
            const body = ir_text[apos + attr_prefix.len .. aline_end];
            try attr_lines.appendSlice(allocator, "attributes ");
            try attr_lines.appendSlice(allocator, norm_id);
            try attr_lines.appendSlice(allocator, " = ");
            try attr_lines.appendSlice(allocator, body);
            try attr_lines.append(allocator, '\n');
        }
    }

    try out.appendSlice(allocator, norm_fn);
    try out.appendSlice(allocator, attr_lines.items);
    return out.toOwnedSlice(allocator);
}

/// Resolve a named LLVM metadata list (`!<name> = !{!A, !B, ...}`) to each referenced node's
/// `= !{...}` payload in order, stripping volatile metadata slot numbers (`!A`, `!B`).
fn appendResolvedNamedMetadata(
    allocator: std.mem.Allocator,
    out: *std.ArrayList(u8),
    ir_text: []const u8,
    md_name: []const u8,
) !void {
    const prefix = try std.fmt.allocPrint(allocator, "!{s} = !{{", .{md_name});
    defer allocator.free(prefix);
    const pos = std.mem.indexOf(u8, ir_text, prefix) orelse return;
    const line_end = std.mem.indexOfScalarPos(u8, ir_text, pos, '\n') orelse ir_text.len;
    const list_body = ir_text[pos + prefix.len .. line_end];

    var scan: usize = 0;
    var idx: usize = 0;
    while (std.mem.indexOfScalarPos(u8, list_body, scan, '!')) |npos| {
        var j = npos + 1;
        while (j < list_body.len and isAsciiDigit(list_body[j])) : (j += 1) {}
        if (j > npos + 1) {
            const node_id = list_body[npos..j];
            const node_hdr = try std.fmt.allocPrint(allocator, "\n{s} = ", .{node_id});
            defer allocator.free(node_hdr);
            if (std.mem.indexOf(u8, ir_text, node_hdr)) |dpos| {
                const body_start = dpos + node_hdr.len;
                const body_end = std.mem.indexOfScalarPos(u8, ir_text, body_start, '\n') orelse ir_text.len;
                const hdr_line = try std.fmt.allocPrint(allocator, "!{s}[{d}] = ", .{ md_name, idx });
                defer allocator.free(hdr_line);
                try out.appendSlice(allocator, hdr_line);
                try out.appendSlice(allocator, ir_text[body_start..body_end]);
                try out.append(allocator, '\n');
                idx += 1;
            }
        }
        scan = j;
    }
}

/// Extract normalized function body + attribute groups PLUS every module global (`@... = ...`)
/// referenced by the function or carrying `section "air.fc_initializer"` (constant LUTs,
/// matmul2d descriptors, TG statics, FC globals; excluding `@llvm.global_ctors` which embeds temp
/// filenames) PLUS resolved `!air.function_constants` and `!air.compile_options` metadata.
fn extractNormalizedKernelModuleIr(
    allocator: std.mem.Allocator,
    ir_text: []const u8,
    fn_name: []const u8,
) ![]u8 {
    const fn_and_attrs = try extractNormalizedFnAndAttrsIr(allocator, ir_text, fn_name);
    defer allocator.free(fn_and_attrs);

    const local_pat = try std.fmt.allocPrint(allocator, "@_ZZ{d}{s}", .{ fn_name.len, fn_name });
    defer allocator.free(local_pat);

    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(allocator);

    // 1. Referenced module globals & function-constant initializer globals.
    var line_it = std.mem.splitScalar(u8, ir_text, '\n');
    while (line_it.next()) |line| {
        if (line.len < 4 or line[0] != '@') continue;
        if (std.mem.startsWith(u8, line, "@llvm.global_ctors")) continue;
        const eq_pos = std.mem.indexOf(u8, line, " = ") orelse continue;
        const sym = line[0..eq_pos];
        const norm_sym = if (std.mem.indexOf(u8, sym, local_pat) != null)
            try std.mem.replaceOwned(u8, allocator, sym, local_pat, "@_ZZ__NORM_FN__")
        else
            null;
        defer if (norm_sym) |ns| allocator.free(ns);

        const lookup = norm_sym orelse sym;
        const is_fc_init = std.mem.indexOf(u8, line, "section \"air.fc_initializer\"") != null;
        if (is_fc_init or std.mem.indexOf(u8, fn_and_attrs, lookup) != null) {
            if (std.mem.indexOf(u8, line, local_pat) != null) {
                const norm_line = try std.mem.replaceOwned(u8, allocator, line, local_pat, "@_ZZ__NORM_FN__");
                defer allocator.free(norm_line);
                try out.appendSlice(allocator, norm_line);
            } else {
                try out.appendSlice(allocator, line);
            }
            try out.append(allocator, '\n');
        }
    }

    // 2. Normalized function body + attribute groups.
    try out.appendSlice(allocator, fn_and_attrs);

    // 3. Resolved function-constant bindings & compile options metadata.
    try appendResolvedNamedMetadata(allocator, &out, ir_text, "air.function_constants");
    try appendResolvedNamedMetadata(allocator, &out, ir_text, "air.compile_options");

    return out.toOwnedSlice(allocator);
}

fn printFirstDiffLine(ir_gen: []const u8, ir_direct: []const u8) void {
    var it_g = std.mem.splitScalar(u8, ir_gen, '\n');
    var it_d = std.mem.splitScalar(u8, ir_direct, '\n');
    var line_no: usize = 1;
    while (true) : (line_no += 1) {
        const lg = it_g.next();
        const ld = it_d.next();
        if (lg == null and ld == null) break;
        if (lg == null or ld == null or !std.mem.eql(u8, lg.?, ld.?)) {
            std.debug.print(
                "  first diff at line {d}:\n  - dag:    {s}\n  + direct: {s}\n",
                .{ line_no, lg orelse "<EOF>", ld orelse "<EOF>" },
            );
            return;
        }
    }
}

fn checkMutantDiffers(label: []const u8, ir_gen: []const u8, ir_mutant: []const u8) !void {
    if (std.mem.eql(u8, ir_gen, ir_mutant)) {
        if (!builtin.is_test) {
            std.debug.print(
                "[turbonax-air-check] FAIL ({s}): +1.0f mutant produced identical Metal 4.0 AIR (diff did not catch it)!\n",
                .{label},
            );
        }
        return error.MutantSurvived;
    }
}

fn checkPairAndMutant(
    label: []const u8,
    ir_gen: []const u8,
    ir_direct: []const u8,
    ir_mutant: []const u8,
) !void {
    if (!std.mem.eql(u8, ir_gen, ir_direct)) {
        if (!builtin.is_test) {
            std.debug.print(
                "[turbonax-air-check] FAIL ({s}): generated Metal 4.0 AIR differs from direct kernel ({d} vs {d} bytes)!\n",
                .{ label, ir_gen.len, ir_direct.len },
            );
            printFirstDiffLine(ir_gen, ir_direct);
        }
        return error.DagOverheadDetected;
    }
    try checkMutantDiffers(label, ir_gen, ir_mutant);
    if (!builtin.is_test) {
        std.debug.print(
            "[turbonax-air-check] PASS ({s}): dag == direct ({d} bytes), +1.0f mutant caught ({d} bytes)\n",
            .{ label, ir_gen.len, ir_mutant.len },
        );
    }
}

// ---------------------------------------------------------------------------
// All-Shader Manifest Parsing & Metal 4.0 AIR Linting
// ---------------------------------------------------------------------------

fn parseQuotedLiteral(s: []const u8) ?[]const u8 {
    const q1 = std.mem.indexOfScalar(u8, s, '"') orelse return null;
    const q2 = std.mem.indexOfScalarPos(u8, s, q1 + 1, '"') orelse return null;
    return s[q1 + 1 .. q2];
}

/// Parse all `*_metal_fn`, `*_metal_msl`, and `*_metal_math_mode` declarations from
/// `<generated_dir>/turbonax_fusion_generated.zig`. Fails closed if any shader entry is
/// partial, duplicated, has an unknown math mode, or if the catalog is empty.
fn parseGeneratedManifest(
    allocator: std.mem.Allocator,
    manifest_src: []const u8,
) ![]ShaderSpec {
    const Partial = struct {
        id: []const u8,
        fn_name: ?[]const u8 = null,
        msl_file: ?[]const u8 = null,
        math_mode: ?MathMode = null,
    };

    var partials: std.ArrayList(Partial) = .empty;
    defer partials.deinit(allocator);
    var id_to_idx: std.StringHashMapUnmanaged(usize) = .empty;
    defer id_to_idx.deinit(allocator);

    var lines = std.mem.splitScalar(u8, manifest_src, '\n');
    while (lines.next()) |raw_line| {
        const line = std.mem.trim(u8, raw_line, " \t\r");
        if (!std.mem.startsWith(u8, line, "pub const ")) continue;
        const rest = line["pub const ".len..];
        const colon = std.mem.indexOfScalar(u8, rest, ':') orelse continue;
        const const_name = std.mem.trim(u8, rest[0..colon], " \t");
        const rhs_eq = std.mem.indexOfScalarPos(u8, rest, colon, '=') orelse return error.MalformedManifest;
        const rhs = std.mem.trim(u8, rest[rhs_eq + 1 ..], " \t;");

        const Kind = enum { fn_name, msl_file, math_mode };
        var id: []const u8 = undefined;
        var kind: Kind = undefined;
        if (std.mem.endsWith(u8, const_name, "_metal_fn")) {
            id = const_name[0 .. const_name.len - "_metal_fn".len];
            kind = .fn_name;
        } else if (std.mem.endsWith(u8, const_name, "_metal_msl")) {
            id = const_name[0 .. const_name.len - "_metal_msl".len];
            kind = .msl_file;
        } else if (std.mem.endsWith(u8, const_name, "_metal_math_mode")) {
            id = const_name[0 .. const_name.len - "_metal_math_mode".len];
            kind = .math_mode;
        } else {
            continue;
        }
        if (id.len == 0) return error.MalformedManifest;

        const gop = try id_to_idx.getOrPut(allocator, id);
        if (!gop.found_existing) {
            gop.value_ptr.* = partials.items.len;
            try partials.append(allocator, .{ .id = id });
        }
        const entry = &partials.items[gop.value_ptr.*];

        switch (kind) {
            .fn_name => {
                if (entry.fn_name != null) return error.DuplicateManifestField;
                entry.fn_name = parseQuotedLiteral(rhs) orelse return error.MalformedManifest;
            },
            .msl_file => {
                if (entry.msl_file != null) return error.DuplicateManifestField;
                if (!std.mem.startsWith(u8, rhs, "@embedFile(")) return error.MalformedManifest;
                entry.msl_file = parseQuotedLiteral(rhs) orelse return error.MalformedManifest;
            },
            .math_mode => {
                if (entry.math_mode != null) return error.DuplicateManifestField;
                if (!std.mem.startsWith(u8, rhs, ".")) return error.MalformedManifest;
                entry.math_mode = MathMode.parse(rhs[1..]) orelse return error.UnknownMathMode;
            },
        }
    }

    if (partials.items.len == 0) return error.EmptyManifest;

    var specs = try allocator.alloc(ShaderSpec, partials.items.len);
    var initialized: usize = 0;
    errdefer {
        for (specs[0..initialized]) |*s| s.deinit(allocator);
        allocator.free(specs);
    }

    for (partials.items) |p| {
        const fn_name = p.fn_name orelse return error.IncompleteManifestEntry;
        const msl_file = p.msl_file orelse return error.IncompleteManifestEntry;
        const math_mode = p.math_mode orelse return error.IncompleteManifestEntry;
        specs[initialized] = .{
            .id = try allocator.dupe(u8, p.id),
            .fn_name = try allocator.dupe(u8, fn_name),
            .msl_file = try allocator.dupe(u8, msl_file),
            .math_mode = math_mode,
        };
        initialized += 1;
    }

    return specs;
}

/// Extract the defined LLVM IR symbol name from a `define ... @<sym>(...)` line.
/// Handles both unquoted `@foo(` and quoted `@"foo"(`.
fn extractDefinedSymbol(define_line: []const u8) ?[]const u8 {
    const at = std.mem.indexOfScalar(u8, define_line, '@') orelse return null;
    const after_at = define_line[at + 1 ..];
    if (after_at.len == 0) return null;
    if (after_at[0] == '"') {
        const end_q = std.mem.indexOfScalarPos(u8, after_at, 1, '"') orelse return null;
        if (end_q + 1 < after_at.len and after_at[end_q + 1] == '(') {
            return after_at[1..end_q];
        }
        return null;
    }
    const paren = std.mem.indexOfScalar(u8, after_at, '(') orelse return null;
    if (paren == 0) return null;
    return after_at[0..paren];
}

/// Allow only Apple Metal / MPP stdlib stub defines (plus Metal's `air.static_init`
/// function-constant initializer stub) besides the kernel entry function.
fn isAllowedStdlibDefine(sym: []const u8, def_line: []const u8) bool {
    if (std.mem.indexOf(u8, sym, ".MTL_SIZEAS") != null) return true;
    if (std.mem.startsWith(u8, sym, "_GLOBAL__sub_I_") and
        std.mem.indexOf(u8, def_line, "section \"air.static_init\"") != null)
    {
        return true;
    }
    const prefixes = [_][]const u8{
        "_ZN3mpp",
        "_ZNK3mpp",
        "_ZZN3mpp",
        "_ZN5metal",
        "_ZNK5metal",
        "_ZZN5metal",
    };
    for (prefixes) |pref| {
        if (std.mem.startsWith(u8, sym, pref)) return true;
    }
    return false;
}

/// Ignore Apple MPP / Metal tensor descriptor scaffolding allocas.
fn isIgnoredMppAlloca(line: []const u8) bool {
    return std.mem.indexOf(u8, line, "alloca i8, i64 %") != null or
        std.mem.indexOf(u8, line, "matmul2d_descriptor") != null or
        std.mem.indexOf(u8, line, "metal::array") != null or
        std.mem.indexOf(u8, line, "[2 x i32]") != null;
}

fn isFastMathFlagToken(tok: []const u8) bool {
    return std.mem.eql(u8, tok, "fast") or
        std.mem.eql(u8, tok, "nnan") or
        std.mem.eql(u8, tok, "ninf") or
        std.mem.eql(u8, tok, "nsz") or
        std.mem.eql(u8, tok, "arcp") or
        std.mem.eql(u8, tok, "contract") or
        std.mem.eql(u8, tok, "afn") or
        std.mem.eql(u8, tok, "reassoc");
}

fn leadingFlagsContainFast(rest: []const u8) bool {
    var it = std.mem.tokenizeScalar(u8, rest, ' ');
    while (it.next()) |tok| {
        if (!isFastMathFlagToken(tok)) return false;
        if (std.mem.eql(u8, tok, "fast")) return true;
    }
    return false;
}

const FpOpClass = enum {
    none,
    fast,
    nonfast,
};

fn classifyFpInstruction(raw_line: []const u8) FpOpClass {
    const trimmed = std.mem.trimStart(u8, raw_line, " \t");
    if (trimmed.len == 0 or trimmed[0] == ';') return .none;
    const rhs = if (std.mem.indexOf(u8, trimmed, " = ")) |eq|
        trimmed[eq + 3 ..]
    else
        trimmed;

    const fp_ops = [_][]const u8{
        "fadd ",
        "fsub ",
        "fmul ",
        "fdiv ",
        "frem ",
        "fcmp ",
        "fneg ",
    };
    for (fp_ops) |op| {
        if (std.mem.startsWith(u8, rhs, op)) {
            return if (leadingFlagsContainFast(rhs[op.len..])) .fast else .nonfast;
        }
    }

    const flagged_ops = [_][]const u8{
        "call ",
        "tail call ",
        "musttail call ",
        "notail call ",
        "select ",
        "phi ",
    };
    for (flagged_ops) |op| {
        if (std.mem.startsWith(u8, rhs, op)) {
            return if (leadingFlagsContainFast(rhs[op.len..])) .fast else .none;
        }
    }
    return .none;
}

fn isSsaNameChar(ch: u8) bool {
    return (ch >= 'a' and ch <= 'z') or (ch >= 'A' and ch <= 'Z') or (ch >= '0' and ch <= '9') or ch == '_' or ch == '.' or ch == '-';
}

fn extractLeadingSsaDef(line: []const u8) ?[]const u8 {
    const trimmed = std.mem.trimStart(u8, line, " \t");
    if (trimmed.len < 2 or trimmed[0] != '%') return null;
    var i: usize = 1;
    while (i < trimmed.len and isSsaNameChar(trimmed[i])) : (i += 1) {}
    if (i == 1) return null;
    const after = std.mem.trimStart(u8, trimmed[i..], " \t");
    if (!std.mem.startsWith(u8, after, "=")) return null;
    return trimmed[0..i];
}

fn extractBbLabel(line: []const u8) ?[]const u8 {
    if (line.len < 2) return null;
    if (line[0] == ' ' or line[0] == '\t' or line[0] == ';' or line[0] == '%') return null;
    const colon = std.mem.indexOfScalar(u8, line, ':') orelse return null;
    if (colon == 0) return null;
    for (line[0..colon]) |ch| {
        if (!isSsaNameChar(ch)) return null;
    }
    return line[0..colon];
}

/// Extracts the first pointer SSA operand (`i8* ... %var` or `ptr ... %var`) inside a call's argument list.
fn extractFirstPtrSsaArg(line: []const u8, after_marker: []const u8) ?[]const u8 {
    const start_pos = std.mem.indexOf(u8, line, after_marker) orelse return null;
    const args = line[start_pos + after_marker.len ..];
    const ptr_markers = [_][]const u8{ "i8* ", "ptr " };
    for (ptr_markers) |pm| {
        if (std.mem.indexOf(u8, args, pm)) |pidx| {
            var rest = args[pidx + pm.len ..];
            while (rest.len > 0) {
                rest = std.mem.trimStart(u8, rest, " \t");
                if (rest.len == 0) break;
                if (rest[0] == '%') {
                    var i: usize = 1;
                    while (i < rest.len and isSsaNameChar(rest[i])) : (i += 1) {}
                    if (i > 1) return rest[0..i];
                    break;
                }
                if (rest[0] == ',' or rest[0] == ')') break;
                var end: usize = 0;
                while (end < rest.len and rest[end] != ' ' and rest[end] != ',' and rest[end] != ')') : (end += 1) {}
                rest = rest[end..];
            }
        }
    }
    return null;
}

fn extractBitcastSrcSsa(line: []const u8) ?[]const u8 {
    const bc = std.mem.indexOf(u8, line, " = bitcast ") orelse return null;
    const rest = line[bc + " = bitcast ".len ..];
    const pct = std.mem.indexOfScalar(u8, rest, '%') orelse return null;
    var i: usize = pct + 1;
    while (i < rest.len and isSsaNameChar(rest[i])) : (i += 1) {}
    if (i <= pct + 1) return null;
    return rest[pct..i];
}

fn analyzeCoopTensorsInEntry(
    entry_body: []const u8,
    metrics: *AirLintMetrics,
    first_scratch_out: *[]const u8,
    overflow_detail_out: *[]const u8,
) AirLintError!void {
    const MAX_BBS = 2048;
    const MAX_CTS = 512;
    const MAX_HW_TOKENS = 2048;

    var bb_labels: [MAX_BBS][]const u8 = undefined;
    var bb_in_loop: [MAX_BBS]bool = @splat(false);
    var bb_count: usize = 1;
    bb_labels[0] = "entry";

    var ct_vars: [MAX_CTS][]const u8 = undefined;
    var ct_is_hw: [MAX_CTS]bool = @splat(false);
    var ct_count: usize = 0;

    // Track only SSA tokens consumed by hardware NAX ops (`run_cooperative`,
    // `cooperative_tensor_load`, `cooperative_tensor_store`) plus any bitcast sources feeding
    // them, so unrolled NAX GEMMs with thousands of element `get_element_pointer` calls do not
    // overflow before the whole-tensor `-1` operand pointers are reached.
    // Every fixed table fails closed with `CoopTensorAnalysisCapacityExceeded` on overflow.
    var hw_tokens: [MAX_HW_TOKENS][]const u8 = undefined;
    var hw_token_count: usize = 0;

    // Pass 1: discover BBs, backedges (loops), cooperative_tensor_init vars, and HW op tokens.
    var cur_bb: usize = 0;
    var it1 = std.mem.splitScalar(u8, entry_body, '\n');
    while (it1.next()) |raw_line| {
        const line = std.mem.trimEnd(u8, raw_line, "\r");
        if (extractBbLabel(line)) |lbl| {
            if (bb_count >= MAX_BBS) {
                overflow_detail_out.* = "MAX_BBS";
                return error.CoopTensorAnalysisCapacityExceeded;
            }
            cur_bb = bb_count;
            bb_labels[bb_count] = lbl;
            bb_count += 1;
            continue;
        }
        const trimmed = std.mem.trimStart(u8, line, " \t");
        if (std.mem.startsWith(u8, trimmed, "br ")) {
            var pos: usize = 0;
            while (std.mem.indexOfPos(u8, trimmed, pos, "label %")) |lidx| {
                const start = lidx + "label %".len;
                var end = start;
                while (end < trimmed.len and isSsaNameChar(trimmed[end])) : (end += 1) {}
                const tgt = trimmed[start..end];
                for (bb_labels[0..bb_count], 0..) |bl, bi| {
                    if (bi <= cur_bb and std.mem.eql(u8, bl, tgt)) {
                        for (bi..cur_bb + 1) |k| bb_in_loop[k] = true;
                        break;
                    }
                }
                pos = end;
            }
        }
        if (std.mem.indexOf(u8, line, "cooperative_tensor_init(") != null) {
            if (extractFirstPtrSsaArg(line, "cooperative_tensor_init(")) |ct| {
                var found = false;
                for (ct_vars[0..ct_count]) |v| {
                    if (std.mem.eql(u8, v, ct)) {
                        found = true;
                        break;
                    }
                }
                if (!found) {
                    if (ct_count >= MAX_CTS) {
                        overflow_detail_out.* = "MAX_CTS";
                        return error.CoopTensorAnalysisCapacityExceeded;
                    }
                    ct_vars[ct_count] = ct;
                    ct_count += 1;
                }
            }
        } else if (std.mem.indexOf(u8, line, "run_cooperative") != null or
            std.mem.indexOf(u8, line, "cooperative_tensor_load") != null or
            std.mem.indexOf(u8, line, "cooperative_tensor_store") != null)
        {
            var pos: usize = 0;
            while (std.mem.indexOfScalarPos(u8, line, pos, '%')) |pidx| {
                var end = pidx + 1;
                while (end < line.len and isSsaNameChar(line[end])) : (end += 1) {}
                const tok = line[pidx..end];
                var seen = false;
                for (hw_tokens[0..hw_token_count]) |ht| {
                    if (std.mem.eql(u8, ht, tok)) {
                        seen = true;
                        break;
                    }
                }
                if (!seen) {
                    if (hw_token_count >= MAX_HW_TOKENS) {
                        overflow_detail_out.* = "MAX_HW_TOKENS";
                        return error.CoopTensorAnalysisCapacityExceeded;
                    }
                    hw_tokens[hw_token_count] = tok;
                    hw_token_count += 1;
                }
                pos = end;
            }
        }
    }

    if (ct_count == 0) return;

    // Pass 2a: propagate hardware-op tokens backward through bitcasts (bounded chain depth).
    var round: usize = 0;
    while (round < 4) : (round += 1) {
        var added = false;
        var it_bc = std.mem.splitScalar(u8, entry_body, '\n');
        while (it_bc.next()) |raw_line| {
            const line = std.mem.trimEnd(u8, raw_line, "\r");
            if (extractBitcastSrcSsa(line)) |src| {
                if (extractLeadingSsaDef(line)) |dst| {
                    var dst_is_hw = false;
                    for (hw_tokens[0..hw_token_count]) |ht| {
                        if (std.mem.eql(u8, ht, dst)) {
                            dst_is_hw = true;
                            break;
                        }
                    }
                    if (dst_is_hw) {
                        var src_seen = false;
                        for (hw_tokens[0..hw_token_count]) |ht| {
                            if (std.mem.eql(u8, ht, src)) {
                                src_seen = true;
                                break;
                            }
                        }
                        if (!src_seen) {
                            if (hw_token_count >= MAX_HW_TOKENS) {
                                overflow_detail_out.* = "MAX_HW_TOKENS";
                                return error.CoopTensorAnalysisCapacityExceeded;
                            }
                            hw_tokens[hw_token_count] = src;
                            hw_token_count += 1;
                            added = true;
                        }
                    }
                }
            }
        }
        if (!added) break;
    }

    // Pass 2b: mark any cooperative_tensor used by a hardware NAX op directly or via get_element_pointer.
    for (ct_vars[0..ct_count], 0..) |v, ci| {
        for (hw_tokens[0..hw_token_count]) |ht| {
            if (std.mem.eql(u8, v, ht)) {
                ct_is_hw[ci] = true;
                break;
            }
        }
    }
    var it2 = std.mem.splitScalar(u8, entry_body, '\n');
    while (it2.next()) |raw_line| {
        const line = std.mem.trimEnd(u8, raw_line, "\r");
        if (std.mem.indexOf(u8, line, "cooperative_tensor_get_element_pointer(") != null) {
            if (extractLeadingSsaDef(line)) |ret_var| {
                var ret_is_hw = false;
                for (hw_tokens[0..hw_token_count]) |ht| {
                    if (std.mem.eql(u8, ht, ret_var)) {
                        ret_is_hw = true;
                        break;
                    }
                }
                if (ret_is_hw) {
                    if (extractFirstPtrSsaArg(line, "cooperative_tensor_get_element_pointer(")) |ct| {
                        for (ct_vars[0..ct_count], 0..) |v, ci| {
                            if (std.mem.eql(u8, v, ct)) {
                                ct_is_hw[ci] = true;
                                break;
                            }
                        }
                    }
                }
            }
        }
    }

    // Pass 3: count get_element_pointer calls inside loops (total and scratch-only).
    cur_bb = 0;
    var bb_cursor: usize = 1;
    var it3 = std.mem.splitScalar(u8, entry_body, '\n');
    while (it3.next()) |raw_line| {
        const line = std.mem.trimEnd(u8, raw_line, "\r");
        if (extractBbLabel(line) != null) {
            if (bb_cursor < bb_count) {
                cur_bb = bb_cursor;
                bb_cursor += 1;
            }
            continue;
        }
        if (!bb_in_loop[cur_bb]) continue;
        if (std.mem.indexOf(u8, line, "cooperative_tensor_get_element_pointer(") != null) {
            metrics.loop_coop_get_ptr_count += 1;
            if (extractFirstPtrSsaArg(line, "cooperative_tensor_get_element_pointer(")) |ct| {
                for (ct_vars[0..ct_count], 0..) |v, ci| {
                    if (std.mem.eql(u8, v, ct) and !ct_is_hw[ci]) {
                        metrics.scratch_coop_loop_get_ptr_count += 1;
                        if (first_scratch_out.*.len == 0) {
                            first_scratch_out.* = ct;
                        }
                        break;
                    }
                }
            }
        }
    }
}

/// Pure, allocation-free Metal 4.0 AIR linter for a single shader.
/// Enforces:
///   - Exact kernel entry `@<fn_name>(` present.
///   - Zero unintended outlined functions outside Metal/MPP stdlib stubs.
///   - Non-MPP stack `alloca` count <= `stackAllocaBudget(id)` (default 0).
///   - Zero scratch-only `cooperative_tensor_get_element_pointer` calls in loops (no allowlist).
///   - Fast-math integrity for `.precise`/`.mlx_safe` (zero `fast` FP ops) and `.fast`
///     (reject `fp_fast == 0 && fp_nonfast > 2`).
fn lintShaderAir(
    id: []const u8,
    fn_name: []const u8,
    math_mode: MathMode,
    ir_text: []const u8,
    diag_out: ?*AirLintDiagnostic,
) AirLintError!AirLintMetrics {
    var metrics: AirLintMetrics = .{
        .user_alloca_budget = stackAllocaBudget(id),
    };
    var has_entry = false;
    var in_entry = false;
    var entry_start: usize = 0;
    var entry_end: usize = 0;
    var first_user_alloca: []const u8 = "";
    var first_alloca_type_mismatch: []const u8 = "";
    var first_scratch_coop: []const u8 = "";
    var first_fast_leak: []const u8 = "";
    const pinned_alloca_type = stackAllocaPinnedType(id);

    var line_offset: usize = 0;
    var lines = std.mem.splitScalar(u8, ir_text, '\n');
    while (lines.next()) |raw_line| {
        const cur_offset = line_offset;
        line_offset += raw_line.len + 1;
        const line = std.mem.trimEnd(u8, raw_line, "\r");
        if (std.mem.startsWith(u8, line, "define ")) {
            const sym = extractDefinedSymbol(line) orelse {
                in_entry = false;
                continue;
            };
            if (std.mem.eql(u8, sym, fn_name)) {
                has_entry = true;
                in_entry = true;
                entry_start = @min(line_offset, ir_text.len);
                entry_end = ir_text.len;
            } else {
                in_entry = false;
                if (!isAllowedStdlibDefine(sym, line)) {
                    if (diag_out) |d| {
                        d.metrics = metrics;
                        d.setDetail(sym);
                    }
                    return error.UnintendedOutlinedFunction;
                }
                metrics.stdlib_define_count += 1;
            }
            continue;
        }
        if (std.mem.eql(u8, line, "}")) {
            if (in_entry) {
                entry_end = cur_offset;
            }
            in_entry = false;
            continue;
        }
        if (!in_entry) continue;

        if (std.mem.indexOf(u8, line, " = alloca ") != null) {
            if (!isIgnoredMppAlloca(line)) {
                const trimmed = std.mem.trim(u8, line, " \t");
                if (first_user_alloca.len == 0) {
                    first_user_alloca = trimmed;
                }
                if (pinned_alloca_type) |want_pat| {
                    if (std.mem.indexOf(u8, line, want_pat) == null and first_alloca_type_mismatch.len == 0) {
                        first_alloca_type_mismatch = trimmed;
                    }
                }
                metrics.user_alloca_count += 1;
            }
            continue;
        }

        switch (classifyFpInstruction(line)) {
            .fast => {
                if (first_fast_leak.len == 0) {
                    first_fast_leak = std.mem.trim(u8, line, " \t");
                }
                metrics.fp_fast += 1;
            },
            .nonfast => metrics.fp_nonfast += 1,
            .none => {},
        }
    }

    if (!has_entry) {
        if (diag_out) |d| {
            d.metrics = metrics;
            d.setDetail(fn_name);
        }
        return error.MissingFunctionInIr;
    }

    if (entry_start < entry_end) {
        var overflow_detail: []const u8 = "";
        analyzeCoopTensorsInEntry(ir_text[entry_start..entry_end], &metrics, &first_scratch_coop, &overflow_detail) catch |err| {
            if (diag_out) |d| {
                d.metrics = metrics;
                d.setDetail(overflow_detail);
            }
            return err;
        };
    }

    if (metrics.user_alloca_count > metrics.user_alloca_budget) {
        if (diag_out) |d| {
            d.metrics = metrics;
            d.setDetail(first_user_alloca);
        }
        return error.StackAllocaBudgetExceeded;
    }

    if (first_alloca_type_mismatch.len > 0) {
        if (diag_out) |d| {
            d.metrics = metrics;
            d.setDetail(first_alloca_type_mismatch);
        }
        return error.StackAllocaTypeMismatch;
    }

    if (metrics.scratch_coop_loop_get_ptr_count > 0) {
        if (diag_out) |d| {
            d.metrics = metrics;
            d.setDetail(first_scratch_coop);
        }
        return error.ScratchCoopTensorInLoop;
    }

    switch (math_mode) {
        .precise, .mlx_safe => {
            if (metrics.fp_fast > 0) {
                if (diag_out) |d| {
                    d.metrics = metrics;
                    d.setDetail(first_fast_leak);
                }
                return error.FastMathLeakInPreciseShader;
            }
        },
        .fast => {
            if (metrics.fp_fast == 0 and metrics.fp_nonfast > 2) {
                if (diag_out) |d| {
                    d.metrics = metrics;
                    d.setDetail("fp_fast == 0 && fp_nonfast > 2");
                }
                return error.FastMathMissingInFastShader;
            }
        },
        .relaxed => {},
    }

    if (diag_out) |d| d.metrics = metrics;
    return metrics;
}

// ---------------------------------------------------------------------------
// Metal 4.0 Compiler Invocation & Xcode Discovery
// ---------------------------------------------------------------------------

const MetalCompileOutput = struct {
    stdout: []u8,
    stderr: []u8,

    fn deinit(self: *MetalCompileOutput, allocator: std.mem.Allocator) void {
        allocator.free(self.stdout);
        allocator.free(self.stderr);
    }
};

/// Invoke `metal_bin -isysroot <sdk_path> -std=metal4.0 -O2 <math_flags...> ... -S -emit-llvm <src> -o -`
/// streaming LLVM AIR text directly on stdout with zero temporary `.ll` files on disk.
fn compileMetal4TextAirStdout(
    allocator: std.mem.Allocator,
    io: std.Io,
    tc: MetalToolchain,
    src_path: []const u8,
    math_mode: MathMode,
    suppress_benign_warnings: bool,
    fail_on_warning: bool,
    quiet_on_error: bool,
) !MetalCompileOutput {
    var argv: std.ArrayList([]const u8) = .empty;
    defer argv.deinit(allocator);

    try argv.appendSlice(allocator, &.{
        tc.metal_bin,
        "-isysroot",
        tc.sdk_path,
        "-std=metal4.0",
        "-O2",
    });
    try argv.appendSlice(allocator, math_mode.compilerFlags());
    if (suppress_benign_warnings) {
        try argv.appendSlice(allocator, &.{
            "-Wno-unused-function",
            "-Wno-unused-const-variable",
            "-Wno-unneeded-internal-declaration",
        });
    }
    try argv.appendSlice(allocator, &.{
        "-S",
        "-emit-llvm",
        src_path,
        "-o",
        "-",
    });

    const res = std.process.run(allocator, io, .{
        .argv = argv.items,
        .stdout_limit = .limited(MAX_IR_BYTES),
        .stderr_limit = .limited(MAX_CMD_IO_BYTES),
    }) catch |err| {
        if (!quiet_on_error) {
            std.debug.print("[turbonax-air-check] failed to spawn metal compiler '{s}': {s}\n", .{ tc.metal_bin, @errorName(err) });
        }
        return error.MetalCompileFailed;
    };
    errdefer allocator.free(res.stdout);
    errdefer allocator.free(res.stderr);

    switch (res.term) {
        .exited => |code| if (code != 0) {
            if (!quiet_on_error) {
                std.debug.print(
                    "[turbonax-air-check] metal4.0 compile failed (rc={d}) for {s}:\n{s}\n",
                    .{ code, src_path, res.stderr },
                );
            }
            return error.MetalCompileFailed;
        },
        else => {
            if (!quiet_on_error) {
                std.debug.print("[turbonax-air-check] metal4.0 compile terminated abnormally for {s}\n", .{src_path});
            }
            return error.MetalCompileFailed;
        },
    }

    if (fail_on_warning and std.mem.indexOf(u8, res.stderr, "warning:") != null) {
        if (!quiet_on_error) {
            std.debug.print(
                "[turbonax-air-check] FAIL ({s}): compiler emitted warning(s):\n{s}\n",
                .{ src_path, res.stderr },
            );
        }
        return error.CompilerWarningDetected;
    }

    return .{ .stdout = res.stdout, .stderr = res.stderr };
}

fn runXcrunQuery(
    allocator: std.mem.Allocator,
    io: std.Io,
    dev_dir_override: ?[]const u8,
    xcrun_args: []const []const u8,
) !?[]u8 {
    var env_assign: ?[]u8 = null;
    defer if (env_assign) |e| allocator.free(e);

    var argv: std.ArrayList([]const u8) = .empty;
    defer argv.deinit(allocator);

    if (dev_dir_override) |dev_dir| {
        env_assign = try std.fmt.allocPrint(allocator, "DEVELOPER_DIR={s}", .{dev_dir});
        try argv.appendSlice(allocator, &.{ "/usr/bin/env", env_assign.? });
    }
    try argv.append(allocator, "/usr/bin/xcrun");
    try argv.appendSlice(allocator, xcrun_args);

    const res = std.process.run(allocator, io, .{
        .argv = argv.items,
        .stdout_limit = .limited(8192),
        .stderr_limit = .limited(64 * 1024),
    }) catch return null;
    defer allocator.free(res.stdout);
    defer allocator.free(res.stderr);

    if (res.term != .exited or res.term.exited != 0) return null;
    const trimmed = std.mem.trim(u8, res.stdout, " \t\r\n");
    if (trimmed.len == 0) return null;
    return try allocator.dupe(u8, trimmed);
}

fn resolveToolchainViaXcrun(
    allocator: std.mem.Allocator,
    io: std.Io,
    dev_dir_override: ?[]const u8,
) !?MetalToolchain {
    const metal_bin = (try runXcrunQuery(allocator, io, dev_dir_override, &.{ "-sdk", "macosx", "--find", "metal" })) orelse
        return null;
    errdefer allocator.free(metal_bin);

    const sdk_path = (try runXcrunQuery(allocator, io, dev_dir_override, &.{ "-sdk", "macosx", "--show-sdk-path" })) orelse
        return null;
    errdefer allocator.free(sdk_path);

    const owned_dev: ?[]u8 = if (dev_dir_override) |d| try allocator.dupe(u8, d) else null;
    return .{
        .metal_bin = metal_bin,
        .sdk_path = sdk_path,
        .developer_dir = owned_dev,
    };
}

fn probeMetal4Toolchain(
    allocator: std.mem.Allocator,
    io: std.Io,
    cwd: std.Io.Dir,
    work_dir: []const u8,
    tc: MetalToolchain,
) !bool {
    const probe_src =
        \\#include <metal_stdlib>
        \\#include <metal_tensor>
        \\#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
        \\using namespace metal;
        \\kernel void _turbonax_metal4_probe(device float* out [[buffer(0)]]) {
        \\    out[0] = 1.0f;
        \\}
        \\
    ;
    const probe_path = try std.fs.path.join(allocator, &.{ work_dir, "air_metal4_probe.metal" });
    defer allocator.free(probe_path);

    try cwd.writeFile(io, .{ .sub_path = probe_path, .data = probe_src });
    var out = compileMetal4TextAirStdout(allocator, io, tc, probe_path, .fast, false, false, true) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        else => return false,
    };
    out.deinit(allocator);
    return true;
}

fn collectXcodeCandidatesInDir(
    allocator: std.mem.Allocator,
    io: std.Io,
    apps_dir_path: []const u8,
    candidates: *std.ArrayList([]u8),
) !void {
    var dir = std.Io.Dir.openDirAbsolute(io, apps_dir_path, .{ .iterate = true }) catch return;
    defer dir.close(io);

    var it = dir.iterate();
    while (try it.next(io)) |entry| {
        if (entry.kind != .directory and entry.kind != .sym_link) continue;
        if (!std.mem.startsWith(u8, entry.name, "Xcode")) continue;
        if (!std.mem.endsWith(u8, entry.name, ".app")) continue;

        const dev_path = try std.fs.path.join(allocator, &.{ apps_dir_path, entry.name, "Contents", "Developer" });
        errdefer allocator.free(dev_path);

        var check_dir = std.Io.Dir.openDirAbsolute(io, dev_path, .{}) catch {
            allocator.free(dev_path);
            continue;
        };
        check_dir.close(io);
        try candidates.append(allocator, dev_path);
    }
}

fn descStringLessThan(_: void, a: []u8, b: []u8) bool {
    // Compare by Xcode app basename first (newest version first), breaking ties by full path.
    const a_app = std.fs.path.dirname(std.fs.path.dirname(a) orelse a) orelse a;
    const b_app = std.fs.path.dirname(std.fs.path.dirname(b) orelse b) orelse b;
    const a_base = std.fs.path.basename(a_app);
    const b_base = std.fs.path.basename(b_app);
    const cmp = std.mem.order(u8, a_base, b_base);
    if (cmp != .eq) return cmp == .gt;
    return std.mem.order(u8, a, b) == .gt;
}

/// Discover an Apple Metal 4.0 compiler (`metal -std=metal4.0 -S -emit-llvm`):
///   1. If `DEVELOPER_DIR` is set in the environment, resolve strictly via that `DEVELOPER_DIR`.
///   2. Otherwise, try the default `xcrun -sdk macosx --find metal`.
///   3. If the default toolchain lacks Metal 4.0 (e.g. `xcode-select` points to CommandLineTools),
///      probe `/Applications/Xcode*.app/Contents/Developer` AND
///      `$HOME/Applications/Xcode*.app/Contents/Developer` (newest first).
fn discoverMetal4Toolchain(
    allocator: std.mem.Allocator,
    io: std.Io,
    cwd: std.Io.Dir,
    work_dir: []const u8,
    env_dev_dir: ?[]const u8,
    env_home: ?[]const u8,
) !?MetalToolchain {
    if (env_dev_dir) |dev_dir| {
        if (dev_dir.len > 0) {
            if (try resolveToolchainViaXcrun(allocator, io, dev_dir)) |tc_val| {
                var tc = tc_val;
                if (try probeMetal4Toolchain(allocator, io, cwd, work_dir, tc)) {
                    return tc;
                }
                tc.deinit(allocator);
            }
            return null;
        }
    }

    // Try default `xcrun -sdk macosx --find metal`.
    if (try resolveToolchainViaXcrun(allocator, io, null)) |tc_val| {
        var tc = tc_val;
        if (try probeMetal4Toolchain(allocator, io, cwd, work_dir, tc)) {
            return tc;
        }
        tc.deinit(allocator);
    }

    // Fallback: discover Xcode bundles under /Applications/Xcode*.app and $HOME/Applications/Xcode*.app.
    var candidates: std.ArrayList([]u8) = .empty;
    defer {
        for (candidates.items) |c| allocator.free(c);
        candidates.deinit(allocator);
    }

    try collectXcodeCandidatesInDir(allocator, io, "/Applications", &candidates);
    if (env_home) |home| {
        if (home.len > 0) {
            const home_apps = try std.fs.path.join(allocator, &.{ home, "Applications" });
            defer allocator.free(home_apps);
            try collectXcodeCandidatesInDir(allocator, io, home_apps, &candidates);
        }
    }

    std.mem.sort([]u8, candidates.items, {}, descStringLessThan);

    for (candidates.items) |cand| {
        if (try resolveToolchainViaXcrun(allocator, io, cand)) |tc_val| {
            var tc = tc_val;
            if (try probeMetal4Toolchain(allocator, io, cwd, work_dir, tc)) {
                return tc;
            }
            tc.deinit(allocator);
        }
    }
    return null;
}

// ---------------------------------------------------------------------------
// Phase 1: Existing 3 DAG == Direct + Mutant Proofs
// ---------------------------------------------------------------------------

fn runProof(
    allocator: std.mem.Allocator,
    io: std.Io,
    cwd: std.Io.Dir,
    tc: MetalToolchain,
    generated_dir: []const u8,
    work_dir: []const u8,
    proof: AirProof,
) !void {
    const src_path = try std.fs.path.join(allocator, &.{ generated_dir, proof.filename });
    defer allocator.free(src_path);

    const src = cwd.readFileAlloc(io, src_path, allocator, .limited(MAX_SRC_BYTES)) catch |err| {
        std.debug.print(
            "[turbonax-air-check] FAIL ({s}): cannot read generated shader '{s}': {s}\n",
            .{ proof.name, src_path, @errorName(err) },
        );
        return err;
    };
    defer allocator.free(src);

    const k_pos = std.mem.indexOf(u8, src, proof.k_marker) orelse {
        std.debug.print(
            "[turbonax-air-check] FAIL ({s}): missing generated kernel marker '{s}' in {s}\n",
            .{ proof.name, proof.k_marker, src_path },
        );
        return error.MissingGeneratedKernelMarker;
    };
    const dir_src = try std.mem.concat(allocator, u8, &.{ src[0..k_pos], proof.direct_tail });
    defer allocator.free(dir_src);

    if (std.mem.indexOf(u8, src, proof.mut_needle) == null) {
        std.debug.print(
            "[turbonax-air-check] FAIL ({s}): missing +1.0f mutant anchor '{s}' in {s}\n",
            .{ proof.name, proof.mut_needle, src_path },
        );
        return error.MissingMutantAnchor;
    }
    const mut_src = try std.mem.replaceOwned(u8, allocator, src, proof.mut_needle, proof.mut_replacement);
    defer allocator.free(mut_src);

    const p_gen = try std.fs.path.join(allocator, &.{ work_dir, proof.file_gen });
    defer allocator.free(p_gen);
    const p_dir = try std.fs.path.join(allocator, &.{ work_dir, proof.file_dir });
    defer allocator.free(p_dir);
    const p_mut = try std.fs.path.join(allocator, &.{ work_dir, proof.file_mut });
    defer allocator.free(p_mut);

    try cwd.writeFile(io, .{ .sub_path = p_gen, .data = src });
    try cwd.writeFile(io, .{ .sub_path = p_dir, .data = dir_src });
    try cwd.writeFile(io, .{ .sub_path = p_mut, .data = mut_src });

    var out_g = try compileMetal4TextAirStdout(allocator, io, tc, p_gen, .fast, false, false, false);
    defer out_g.deinit(allocator);
    var out_d = try compileMetal4TextAirStdout(allocator, io, tc, p_dir, .fast, false, false, false);
    defer out_d.deinit(allocator);
    var out_m = try compileMetal4TextAirStdout(allocator, io, tc, p_mut, .fast, false, false, false);
    defer out_m.deinit(allocator);

    const ng = try extractNormalizedFnAndAttrsIr(allocator, out_g.stdout, proof.gen_fn);
    defer allocator.free(ng);
    const nd = try extractNormalizedFnAndAttrsIr(allocator, out_d.stdout, proof.dir_fn);
    defer allocator.free(nd);
    const nm = try extractNormalizedFnAndAttrsIr(allocator, out_m.stdout, proof.gen_fn);
    defer allocator.free(nm);

    try checkPairAndMutant(proof.name, ng, nd, nm);
}

// ---------------------------------------------------------------------------
// Phase 1b: 0-Byte Verbatim-Main Metal 4.0 AIR Proofs for MoE Prefill (>1024)
// ---------------------------------------------------------------------------
// Compares all 5 served kernels above 1,024 rows (hist, scan_tiles, scatter,
// gateup_swiglu, down) directly against verbatim `main` (9dbc4e5b) generated
// `.metal` sources — covering core, hooks, graph definitions, SMEM, signatures,
// and codegen wrappers — plus a live mutant per kernel.

const VerbatimMainAirProof = struct {
    name: []const u8,
    filename: []const u8,
    fn_name: []const u8,
    ref_body: []const u8,
    expected_full_sha256: [64]u8,
    mut_needle: []const u8,
    mut_replacement: []const u8,
    file_gen: []const u8,
    file_ref: []const u8,
    file_mut: []const u8,
};

const MAIN_9DBC4E5B_QS_KERNEL_PREFIX = @embedFile("air_refs/main_9dbc4e5b_qs_kernel_prefix.h");
const MAIN_E0F2F941_GDN_PREFIX = @embedFile("air_refs/base_8bdc9f06_prefix_0.metal.inc") ++ "\n";

const MOE_BM64_VERBATIM_MAIN_PROOFS = [_]VerbatimMainAirProof{
    .{
        .name = "main_9dbc4e5b_verbatim_moe_route_hist",
        .filename = "nax_bf16_moe_prefill_route_hist_metal.metal",
        .fn_name = "qs_fus__nax_bf16_moe_prefill_route_hist",
        .ref_body = @embedFile("air_refs/main_9dbc4e5b_nax_bf16_moe_prefill_route_hist.metal.inc"),
        .expected_full_sha256 = "48bde0883c47e8ceabd738c6a9d974c77b502f6cfc8bafd289564d42f854aca6".*,
        .mut_needle = "Store::storeCount(b, block * E + lane, c);",
        .mut_replacement = "Store::storeCount(b, block * E + lane, c + 1u);",
        .file_gen = "air_moe_main_hist_gen.metal",
        .file_ref = "air_moe_main_hist_ref.metal",
        .file_mut = "air_moe_main_hist_mut.metal",
    },
    .{
        .name = "main_9dbc4e5b_verbatim_moe_route_scan_tiles_bm64",
        .filename = "nax_bf16_moe_prefill_route_scan_tiles_metal.metal",
        .fn_name = "qs_fus__nax_bf16_moe_prefill_route_scan_tiles",
        .ref_body = @embedFile("air_refs/main_9dbc4e5b_nax_bf16_moe_prefill_route_scan_tiles.metal.inc"),
        .expected_full_sha256 = "8b364984427eafbce0e2866c4fecebcbf4028f5fe8a2ce6e9d4c4b5b5b5d753c".*,
        .mut_needle = "Store::storeTileCount(b, total_tiles);",
        .mut_replacement = "Store::storeTileCount(b, total_tiles + 1u);",
        .file_gen = "air_moe_main_scan64_gen.metal",
        .file_ref = "air_moe_main_scan64_ref.metal",
        .file_mut = "air_moe_main_scan64_mut.metal",
    },
    .{
        .name = "main_9dbc4e5b_verbatim_moe_route_scatter",
        .filename = "nax_bf16_moe_prefill_route_scatter_metal.metal",
        .fn_name = "qs_fus__nax_bf16_moe_prefill_route_scatter",
        .ref_body = @embedFile("air_refs/main_9dbc4e5b_nax_bf16_moe_prefill_route_scatter.metal.inc"),
        .expected_full_sha256 = "1ff6be76dcc0143771c52dd230a0b0bcb5590e33a19ccadc97575c9d5a05aab9".*,
        .mut_needle = "Store::storePair(b, i, pos, i / topk);",
        .mut_replacement = "Store::storePair(b, i, pos + 1u, i / topk);",
        .file_gen = "air_moe_main_scat_gen.metal",
        .file_ref = "air_moe_main_scat_ref.metal",
        .file_mut = "air_moe_main_scat_mut.metal",
    },
    .{
        .name = "main_9dbc4e5b_verbatim_moe_compact_gateup_swiglu_bm64",
        .filename = "nax_bf16_moe_compact_q4_g64_gateup_swiglu_metal.metal",
        .fn_name = "qs_fus__nax_bf16_moe_compact_q4_g64_gateup_swiglu",
        .ref_body = @embedFile("air_refs/main_9dbc4e5b_nax_bf16_moe_compact_q4_g64_gateup_swiglu.metal.inc"),
        .expected_full_sha256 = "89041d4cde342fc6af009ed9a8b8ed5681848e38f4fc3a79d88a348aa5c6105f".*,
        .mut_needle = "bfloat(a0 * bfloat(u4[0]))",
        .mut_replacement = "bfloat(a0 * bfloat(u4[0]) + bfloat(1.0f))",
        .file_gen = "air_moe_main_gu64_gen.metal",
        .file_ref = "air_moe_main_gu64_ref.metal",
        .file_mut = "air_moe_main_gu64_mut.metal",
    },
    .{
        .name = "main_9dbc4e5b_verbatim_moe_compact_down_bm64",
        .filename = "nax_bf16_moe_compact_q4_g64_down_metal.metal",
        .fn_name = "qs_fus__nax_bf16_moe_compact_q4_g64_down",
        .ref_body = @embedFile("air_refs/main_9dbc4e5b_nax_bf16_moe_compact_q4_g64_down.metal.inc"),
        .expected_full_sha256 = "5cbd230fa4c08a9b284e1012f8051423a16869c5746e4af188e6d5c956d91c58".*,
        .mut_needle = "bfloat(v0[0])",
        .mut_replacement = "bfloat(v0[0] + 1.0f)",
        .file_gen = "air_moe_main_dn64_gen.metal",
        .file_ref = "air_moe_main_dn64_ref.metal",
        .file_mut = "air_moe_main_dn64_mut.metal",
    },
};

fn buildVerbatimMainMetal(allocator: std.mem.Allocator, prefix: []const u8, ref_body: []const u8) ![]u8 {
    return std.mem.concat(allocator, u8, &.{ prefix, ref_body });
}

// Permanent 0-byte verbatim-main (e0f2f941) Metal 4.0 AIR identity proofs for all 19 pre-existing
// unified GDN graphs (4 NormGate + 15 StepSplit4). Captured from unmodified origin/main e0f2f941
// via `zig build gpu-gdn-unified-compile -Dprecompile-metal=false`.
const GDN_UNIFIED_VERBATIM_MAIN_PROOFS = [_]VerbatimMainAirProof{
    .{
        .name = "main_e0f2f941_verbatim_gdn_norm_gate_unified_bf16",
        .filename = "gdn_norm_gate_unified_bf16_metal.metal",
        .fn_name = "qs_fus__gdn_norm_gate_unified_bf16",
        .ref_body = @embedFile("air_refs/main_e0f2f941_gdn_norm_gate_unified_bf16.metal.inc"),
        .expected_full_sha256 = "9bf2540ec765d4deb260a3bc5bab2407f7b31a09ad5e27dffa6989bbaa1ee12b".*,
        .mut_needle = "const float inv_rms = metal::precise::rsqrt(sum_sq * (1.0f / 128.0f) + eps);",
        .mut_replacement = "const float inv_rms = metal::precise::rsqrt(sum_sq * (1.0f / 128.0f) + eps) * 0.5f;",
        .file_gen = "air_gdn_gdn_norm_gate_unified_bf16_gen.metal",
        .file_ref = "air_gdn_gdn_norm_gate_unified_bf16_ref.metal",
        .file_mut = "air_gdn_gdn_norm_gate_unified_bf16_mut.metal",
    },
    .{
        .name = "main_e0f2f941_verbatim_gdn_norm_gate_unified_fwht256_rot_bf16",
        .filename = "gdn_norm_gate_unified_fwht256_rot_bf16_metal.metal",
        .fn_name = "qs_fus__gdn_norm_gate_unified_fwht256_rot_bf16",
        .ref_body = @embedFile("air_refs/main_e0f2f941_gdn_norm_gate_unified_fwht256_rot_bf16.metal.inc"),
        .expected_full_sha256 = "6308a39bfe7f79befcf4f839f6c43bf5e775ec92c682610754722855466af844".*,
        .mut_needle = "Store::storeFwhtOut8(b, p, m, 0u, blk, hv, col_off, lane, v0, v1, v2, v3, v4, v5, v6, v7);",
        .mut_replacement = "Store::storeFwhtOut8(b, p, m, 0u, blk, hv, col_off, lane, v0 + 1.0f, v1, v2, v3, v4, v5, v6, v7);",
        .file_gen = "air_gdn_gdn_norm_gate_unified_fwht256_rot_bf16_gen.metal",
        .file_ref = "air_gdn_gdn_norm_gate_unified_fwht256_rot_bf16_ref.metal",
        .file_mut = "air_gdn_gdn_norm_gate_unified_fwht256_rot_bf16_mut.metal",
    },
    .{
        .name = "main_e0f2f941_verbatim_gdn_norm_gate_unified_fwht256_quant_rps1_bf16",
        .filename = "gdn_norm_gate_unified_fwht256_quant_rps1_bf16_metal.metal",
        .fn_name = "qs_fus__gdn_norm_gate_unified_fwht256_quant_rps1_bf16",
        .ref_body = @embedFile("air_refs/main_e0f2f941_gdn_norm_gate_unified_fwht256_quant_rps1_bf16.metal.inc"),
        .expected_full_sha256 = "78bba5fb952189b1ee42d9321f87ec02e7bfff112c350ae125ef781e27f4eb25".*,
        .mut_needle = "Store::storeFwhtOut8(b, p, m, m_rows, blk, hv, col_off, lane, v0, v1, v2, v3, v4, v5, v6, v7);",
        .mut_replacement = "Store::storeFwhtOut8(b, p, m, m_rows, blk, hv, col_off, lane, v0 + 1.0f, v1, v2, v3, v4, v5, v6, v7);",
        .file_gen = "air_gdn_gdn_norm_gate_unified_fwht256_quant_rps1_bf16_gen.metal",
        .file_ref = "air_gdn_gdn_norm_gate_unified_fwht256_quant_rps1_bf16_ref.metal",
        .file_mut = "air_gdn_gdn_norm_gate_unified_fwht256_quant_rps1_bf16_mut.metal",
    },
    .{
        .name = "main_e0f2f941_verbatim_gdn_norm_gate_unified_fwht256_quant_rps4_bf16",
        .filename = "gdn_norm_gate_unified_fwht256_quant_rps4_bf16_metal.metal",
        .fn_name = "qs_fus__gdn_norm_gate_unified_fwht256_quant_rps4_bf16",
        .ref_body = @embedFile("air_refs/main_e0f2f941_gdn_norm_gate_unified_fwht256_quant_rps4_bf16.metal.inc"),
        .expected_full_sha256 = "b2680d5175ad4fb6ef3a6e74caecf8afe6d13f658379986df2b030c5dd16fb38".*,
        .mut_needle = "Store::storeFwhtOut8(b, p, m, m_rows, blk, hv, col_off, lane, v0, v1, v2, v3, v4, v5, v6, v7);",
        .mut_replacement = "Store::storeFwhtOut8(b, p, m, m_rows, blk, hv, col_off, lane, v0 + 1.0f, v1, v2, v3, v4, v5, v6, v7);",
        .file_gen = "air_gdn_gdn_norm_gate_unified_fwht256_quant_rps4_bf16_gen.metal",
        .file_ref = "air_gdn_gdn_norm_gate_unified_fwht256_quant_rps4_bf16_ref.metal",
        .file_mut = "air_gdn_gdn_norm_gate_unified_fwht256_quant_rps4_bf16_mut.metal",
    },
    .{
        .name = "main_e0f2f941_verbatim_gdn_step_split4_dec_bf16_tl1",
        .filename = "gdn_step_split4_dec_bf16_tl1_metal.metal",
        .fn_name = "qs_fus__gdn_step_split4_dec_bf16_tl1",
        .ref_body = @embedFile("air_refs/main_e0f2f941_gdn_step_split4_dec_bf16_tl1.metal.inc"),
        .expected_full_sha256 = "7f0f8e574a5d233755d9bb6f3f70e7cdb48d2535186d78757e000181b0183cff".*,
        .mut_needle = "const float delta = (vt_r - kv_mem) * beta;",
        .mut_replacement = "const float delta = (vt_r - kv_mem) * beta * 0.5f;",
        .file_gen = "air_gdn_gdn_step_split4_dec_bf16_tl1_gen.metal",
        .file_ref = "air_gdn_gdn_step_split4_dec_bf16_tl1_ref.metal",
        .file_mut = "air_gdn_gdn_step_split4_dec_bf16_tl1_mut.metal",
    },
    .{
        .name = "main_e0f2f941_verbatim_gdn_step_split4_dec_bf16_tl8",
        .filename = "gdn_step_split4_dec_bf16_tl8_metal.metal",
        .fn_name = "qs_fus__gdn_step_split4_dec_bf16_tl8",
        .ref_body = @embedFile("air_refs/main_e0f2f941_gdn_step_split4_dec_bf16_tl8.metal.inc"),
        .expected_full_sha256 = "a504c94971a2df2cfb62d55fff63d0ff2d48e969ddada8ef7e8c0b86394962c9".*,
        .mut_needle = "const float delta = (vt_r - kv_mem) * beta;",
        .mut_replacement = "const float delta = (vt_r - kv_mem) * beta * 0.5f;",
        .file_gen = "air_gdn_gdn_step_split4_dec_bf16_tl8_gen.metal",
        .file_ref = "air_gdn_gdn_step_split4_dec_bf16_tl8_ref.metal",
        .file_mut = "air_gdn_gdn_step_split4_dec_bf16_tl8_mut.metal",
    },
    .{
        .name = "main_e0f2f941_verbatim_gdn_step_split4_ver_lin_bf16_tl2",
        .filename = "gdn_step_split4_ver_lin_bf16_tl2_metal.metal",
        .fn_name = "qs_fus__gdn_step_split4_ver_lin_bf16_tl2",
        .ref_body = @embedFile("air_refs/main_e0f2f941_gdn_step_split4_ver_lin_bf16_tl2.metal.inc"),
        .expected_full_sha256 = "b7588834fd1a312085bdc3cd37e8fc458baf4e69a71805ac25f482e09f0f2aac".*,
        .mut_needle = "const float delta = (vt_r - kv_mem) * beta;",
        .mut_replacement = "const float delta = (vt_r - kv_mem) * beta * 0.5f;",
        .file_gen = "air_gdn_gdn_step_split4_ver_lin_bf16_tl2_gen.metal",
        .file_ref = "air_gdn_gdn_step_split4_ver_lin_bf16_tl2_ref.metal",
        .file_mut = "air_gdn_gdn_step_split4_ver_lin_bf16_tl2_mut.metal",
    },
    .{
        .name = "main_e0f2f941_verbatim_gdn_step_split4_ver_lin_bf16_tl3",
        .filename = "gdn_step_split4_ver_lin_bf16_tl3_metal.metal",
        .fn_name = "qs_fus__gdn_step_split4_ver_lin_bf16_tl3",
        .ref_body = @embedFile("air_refs/main_e0f2f941_gdn_step_split4_ver_lin_bf16_tl3.metal.inc"),
        .expected_full_sha256 = "3a577df57791865d0bf7263b6cd2e435dc0aa2323018f68425c9c8ae6cc93a22".*,
        .mut_needle = "const float delta = (vt_r - kv_mem) * beta;",
        .mut_replacement = "const float delta = (vt_r - kv_mem) * beta * 0.5f;",
        .file_gen = "air_gdn_gdn_step_split4_ver_lin_bf16_tl3_gen.metal",
        .file_ref = "air_gdn_gdn_step_split4_ver_lin_bf16_tl3_ref.metal",
        .file_mut = "air_gdn_gdn_step_split4_ver_lin_bf16_tl3_mut.metal",
    },
    .{
        .name = "main_e0f2f941_verbatim_gdn_step_split4_ver_lin_bf16_tl4",
        .filename = "gdn_step_split4_ver_lin_bf16_tl4_metal.metal",
        .fn_name = "qs_fus__gdn_step_split4_ver_lin_bf16_tl4",
        .ref_body = @embedFile("air_refs/main_e0f2f941_gdn_step_split4_ver_lin_bf16_tl4.metal.inc"),
        .expected_full_sha256 = "229643e631633936e662493e14c20008eec5c121eed5ee52a4036f53e27daf55".*,
        .mut_needle = "const float delta = (vt_r - kv_mem) * beta;",
        .mut_replacement = "const float delta = (vt_r - kv_mem) * beta * 0.5f;",
        .file_gen = "air_gdn_gdn_step_split4_ver_lin_bf16_tl4_gen.metal",
        .file_ref = "air_gdn_gdn_step_split4_ver_lin_bf16_tl4_ref.metal",
        .file_mut = "air_gdn_gdn_step_split4_ver_lin_bf16_tl4_mut.metal",
    },
    .{
        .name = "main_e0f2f941_verbatim_gdn_step_split4_ver_lin_bf16_tl5",
        .filename = "gdn_step_split4_ver_lin_bf16_tl5_metal.metal",
        .fn_name = "qs_fus__gdn_step_split4_ver_lin_bf16_tl5",
        .ref_body = @embedFile("air_refs/main_e0f2f941_gdn_step_split4_ver_lin_bf16_tl5.metal.inc"),
        .expected_full_sha256 = "2eed2e85141245d5a19526328ab28978ff4d2bd2d081747a4ad924bb881a8530".*,
        .mut_needle = "const float delta = (vt_r - kv_mem) * beta;",
        .mut_replacement = "const float delta = (vt_r - kv_mem) * beta * 0.5f;",
        .file_gen = "air_gdn_gdn_step_split4_ver_lin_bf16_tl5_gen.metal",
        .file_ref = "air_gdn_gdn_step_split4_ver_lin_bf16_tl5_ref.metal",
        .file_mut = "air_gdn_gdn_step_split4_ver_lin_bf16_tl5_mut.metal",
    },
    .{
        .name = "main_e0f2f941_verbatim_gdn_step_split4_ver_lin_bf16_tl6",
        .filename = "gdn_step_split4_ver_lin_bf16_tl6_metal.metal",
        .fn_name = "qs_fus__gdn_step_split4_ver_lin_bf16_tl6",
        .ref_body = @embedFile("air_refs/main_e0f2f941_gdn_step_split4_ver_lin_bf16_tl6.metal.inc"),
        .expected_full_sha256 = "0be773796b6acaa9ffeb18c3124698db410a40fbe91522f677cbc7210100b328".*,
        .mut_needle = "const float delta = (vt_r - kv_mem) * beta;",
        .mut_replacement = "const float delta = (vt_r - kv_mem) * beta * 0.5f;",
        .file_gen = "air_gdn_gdn_step_split4_ver_lin_bf16_tl6_gen.metal",
        .file_ref = "air_gdn_gdn_step_split4_ver_lin_bf16_tl6_ref.metal",
        .file_mut = "air_gdn_gdn_step_split4_ver_lin_bf16_tl6_mut.metal",
    },
    .{
        .name = "main_e0f2f941_verbatim_gdn_step_split4_ver_lin_bf16_tl7",
        .filename = "gdn_step_split4_ver_lin_bf16_tl7_metal.metal",
        .fn_name = "qs_fus__gdn_step_split4_ver_lin_bf16_tl7",
        .ref_body = @embedFile("air_refs/main_e0f2f941_gdn_step_split4_ver_lin_bf16_tl7.metal.inc"),
        .expected_full_sha256 = "846dc9b7c3798c7d0d2bee0068adcaedbe8d8653817d716753c185df1c1945c5".*,
        .mut_needle = "const float delta = (vt_r - kv_mem) * beta;",
        .mut_replacement = "const float delta = (vt_r - kv_mem) * beta * 0.5f;",
        .file_gen = "air_gdn_gdn_step_split4_ver_lin_bf16_tl7_gen.metal",
        .file_ref = "air_gdn_gdn_step_split4_ver_lin_bf16_tl7_ref.metal",
        .file_mut = "air_gdn_gdn_step_split4_ver_lin_bf16_tl7_mut.metal",
    },
    .{
        .name = "main_e0f2f941_verbatim_gdn_step_split4_ver_lin_bf16_tl8",
        .filename = "gdn_step_split4_ver_lin_bf16_tl8_metal.metal",
        .fn_name = "qs_fus__gdn_step_split4_ver_lin_bf16_tl8",
        .ref_body = @embedFile("air_refs/main_e0f2f941_gdn_step_split4_ver_lin_bf16_tl8.metal.inc"),
        .expected_full_sha256 = "1aa6e32747640d82ab1f9f566577f5f5c8e986baae48d77d75341ddd702e4171".*,
        .mut_needle = "const float delta = (vt_r - kv_mem) * beta;",
        .mut_replacement = "const float delta = (vt_r - kv_mem) * beta * 0.5f;",
        .file_gen = "air_gdn_gdn_step_split4_ver_lin_bf16_tl8_gen.metal",
        .file_ref = "air_gdn_gdn_step_split4_ver_lin_bf16_tl8_ref.metal",
        .file_mut = "air_gdn_gdn_step_split4_ver_lin_bf16_tl8_mut.metal",
    },
    .{
        .name = "main_e0f2f941_verbatim_gdn_step_split4_ver_tree_bf16_tl3",
        .filename = "gdn_step_split4_ver_tree_bf16_tl3_metal.metal",
        .fn_name = "qs_fus__gdn_step_split4_ver_tree_bf16_tl3",
        .ref_body = @embedFile("air_refs/main_e0f2f941_gdn_step_split4_ver_tree_bf16_tl3.metal.inc"),
        .expected_full_sha256 = "ff395d906da435cc2b001d5ad3f739cfd60547f22fd5eee0692709db50fdc32a".*,
        .mut_needle = "const float delta = (vt_r - kv_mem) * beta;",
        .mut_replacement = "const float delta = (vt_r - kv_mem) * beta * 0.5f;",
        .file_gen = "air_gdn_gdn_step_split4_ver_tree_bf16_tl3_gen.metal",
        .file_ref = "air_gdn_gdn_step_split4_ver_tree_bf16_tl3_ref.metal",
        .file_mut = "air_gdn_gdn_step_split4_ver_tree_bf16_tl3_mut.metal",
    },
    .{
        .name = "main_e0f2f941_verbatim_gdn_step_split4_ver_tree_bf16_tl4",
        .filename = "gdn_step_split4_ver_tree_bf16_tl4_metal.metal",
        .fn_name = "qs_fus__gdn_step_split4_ver_tree_bf16_tl4",
        .ref_body = @embedFile("air_refs/main_e0f2f941_gdn_step_split4_ver_tree_bf16_tl4.metal.inc"),
        .expected_full_sha256 = "84e8a20a7222e8eb93dea1aa15618717af85838b771fbfdbbae34636bdda1c32".*,
        .mut_needle = "const float delta = (vt_r - kv_mem) * beta;",
        .mut_replacement = "const float delta = (vt_r - kv_mem) * beta * 0.5f;",
        .file_gen = "air_gdn_gdn_step_split4_ver_tree_bf16_tl4_gen.metal",
        .file_ref = "air_gdn_gdn_step_split4_ver_tree_bf16_tl4_ref.metal",
        .file_mut = "air_gdn_gdn_step_split4_ver_tree_bf16_tl4_mut.metal",
    },
    .{
        .name = "main_e0f2f941_verbatim_gdn_step_split4_ver_tree_bf16_tl5",
        .filename = "gdn_step_split4_ver_tree_bf16_tl5_metal.metal",
        .fn_name = "qs_fus__gdn_step_split4_ver_tree_bf16_tl5",
        .ref_body = @embedFile("air_refs/main_e0f2f941_gdn_step_split4_ver_tree_bf16_tl5.metal.inc"),
        .expected_full_sha256 = "fc5ae9bd028ff285f309bd31225a02f6e3773332753ad3b877f02cb01dfa3011".*,
        .mut_needle = "const float delta = (vt_r - kv_mem) * beta;",
        .mut_replacement = "const float delta = (vt_r - kv_mem) * beta * 0.5f;",
        .file_gen = "air_gdn_gdn_step_split4_ver_tree_bf16_tl5_gen.metal",
        .file_ref = "air_gdn_gdn_step_split4_ver_tree_bf16_tl5_ref.metal",
        .file_mut = "air_gdn_gdn_step_split4_ver_tree_bf16_tl5_mut.metal",
    },
    .{
        .name = "main_e0f2f941_verbatim_gdn_step_split4_ver_tree_bf16_tl6",
        .filename = "gdn_step_split4_ver_tree_bf16_tl6_metal.metal",
        .fn_name = "qs_fus__gdn_step_split4_ver_tree_bf16_tl6",
        .ref_body = @embedFile("air_refs/main_e0f2f941_gdn_step_split4_ver_tree_bf16_tl6.metal.inc"),
        .expected_full_sha256 = "4d5362432e952c4375d10426503139cc3ecdda515c4de0072405b8182b33bea7".*,
        .mut_needle = "const float delta = (vt_r - kv_mem) * beta;",
        .mut_replacement = "const float delta = (vt_r - kv_mem) * beta * 0.5f;",
        .file_gen = "air_gdn_gdn_step_split4_ver_tree_bf16_tl6_gen.metal",
        .file_ref = "air_gdn_gdn_step_split4_ver_tree_bf16_tl6_ref.metal",
        .file_mut = "air_gdn_gdn_step_split4_ver_tree_bf16_tl6_mut.metal",
    },
    .{
        .name = "main_e0f2f941_verbatim_gdn_step_split4_ver_tree_bf16_tl7",
        .filename = "gdn_step_split4_ver_tree_bf16_tl7_metal.metal",
        .fn_name = "qs_fus__gdn_step_split4_ver_tree_bf16_tl7",
        .ref_body = @embedFile("air_refs/main_e0f2f941_gdn_step_split4_ver_tree_bf16_tl7.metal.inc"),
        .expected_full_sha256 = "f5dfc4be3baa5e3aaed838391d34a8b61843a72d7e3905fe26267cd093d33a44".*,
        .mut_needle = "const float delta = (vt_r - kv_mem) * beta;",
        .mut_replacement = "const float delta = (vt_r - kv_mem) * beta * 0.5f;",
        .file_gen = "air_gdn_gdn_step_split4_ver_tree_bf16_tl7_gen.metal",
        .file_ref = "air_gdn_gdn_step_split4_ver_tree_bf16_tl7_ref.metal",
        .file_mut = "air_gdn_gdn_step_split4_ver_tree_bf16_tl7_mut.metal",
    },
    .{
        .name = "main_e0f2f941_verbatim_gdn_step_split4_ver_tree_bf16_tl8",
        .filename = "gdn_step_split4_ver_tree_bf16_tl8_metal.metal",
        .fn_name = "qs_fus__gdn_step_split4_ver_tree_bf16_tl8",
        .ref_body = @embedFile("air_refs/main_e0f2f941_gdn_step_split4_ver_tree_bf16_tl8.metal.inc"),
        .expected_full_sha256 = "7c7d6469449095e0e1d154ac6c5a44ca49a2f1b066e8ed832bc269a73b5ded93".*,
        .mut_needle = "const float delta = (vt_r - kv_mem) * beta;",
        .mut_replacement = "const float delta = (vt_r - kv_mem) * beta * 0.5f;",
        .file_gen = "air_gdn_gdn_step_split4_ver_tree_bf16_tl8_gen.metal",
        .file_ref = "air_gdn_gdn_step_split4_ver_tree_bf16_tl8_ref.metal",
        .file_mut = "air_gdn_gdn_step_split4_ver_tree_bf16_tl8_mut.metal",
    },
};

fn runVerbatimMainAirProof(
    allocator: std.mem.Allocator,
    io: std.Io,
    cwd: std.Io.Dir,
    tc: MetalToolchain,
    generated_dir: []const u8,
    work_dir: []const u8,
    prefix: []const u8,
    proof: VerbatimMainAirProof,
) !void {
    const src_path = try std.fs.path.join(allocator, &.{ generated_dir, proof.filename });
    defer allocator.free(src_path);

    const src = cwd.readFileAlloc(io, src_path, allocator, .limited(MAX_SRC_BYTES)) catch |err| {
        std.debug.print(
            "[turbonax-air-check] FAIL ({s}): cannot read generated shader '{s}': {s}\n",
            .{ proof.name, src_path, @errorName(err) },
        );
        return err;
    };
    defer allocator.free(src);

    const ref_src = try buildVerbatimMainMetal(allocator, prefix, proof.ref_body);
    defer allocator.free(ref_src);

    if (std.mem.indexOf(u8, proof.ref_body, proof.mut_needle) == null) {
        std.debug.print(
            "[turbonax-air-check] FAIL ({s}): missing mutant anchor '{s}' in embedded main generated .metal\n",
            .{ proof.name, proof.mut_needle },
        );
        return error.MissingMutantAnchor;
    }
    const mut_body = try std.mem.replaceOwned(u8, allocator, proof.ref_body, proof.mut_needle, proof.mut_replacement);
    defer allocator.free(mut_body);
    const mut_src = try buildVerbatimMainMetal(allocator, prefix, mut_body);
    defer allocator.free(mut_src);

    const p_gen = try std.fs.path.join(allocator, &.{ work_dir, proof.file_gen });
    defer allocator.free(p_gen);
    const p_ref = try std.fs.path.join(allocator, &.{ work_dir, proof.file_ref });
    defer allocator.free(p_ref);
    const p_mut = try std.fs.path.join(allocator, &.{ work_dir, proof.file_mut });
    defer allocator.free(p_mut);

    try cwd.writeFile(io, .{ .sub_path = p_gen, .data = src });
    try cwd.writeFile(io, .{ .sub_path = p_ref, .data = ref_src });
    try cwd.writeFile(io, .{ .sub_path = p_mut, .data = mut_src });

    var out_g = try compileMetal4TextAirStdout(allocator, io, tc, p_gen, .mlx_safe, false, false, false);
    defer out_g.deinit(allocator);
    var out_r = try compileMetal4TextAirStdout(allocator, io, tc, p_ref, .mlx_safe, false, false, false);
    defer out_r.deinit(allocator);
    var out_m = try compileMetal4TextAirStdout(allocator, io, tc, p_mut, .mlx_safe, false, false, false);
    defer out_m.deinit(allocator);

    const ng = try extractNormalizedFnAndAttrsIr(allocator, out_g.stdout, proof.fn_name);
    defer allocator.free(ng);
    const nr = try extractNormalizedFnAndAttrsIr(allocator, out_r.stdout, proof.fn_name);
    defer allocator.free(nr);
    const nm = try extractNormalizedFnAndAttrsIr(allocator, out_m.stdout, proof.fn_name);
    defer allocator.free(nm);

    try checkPairAndMutant(proof.name, ng, nr, nm);
}

// ---------------------------------------------------------------------------
// Phase 2: Parallel All-Shader Metal 4.0 AIR Lint
// ---------------------------------------------------------------------------

const ShaderLintOutcome = struct {
    err: ?anyerror = null,
    diag: AirLintDiagnostic = .{},
    stderr_snippet: ?[]u8 = null,

    fn deinit(self: *ShaderLintOutcome, allocator: std.mem.Allocator) void {
        if (self.stderr_snippet) |s| allocator.free(s);
    }
};

const ParallelLintCtx = struct {
    allocator: std.mem.Allocator,
    io: std.Io,
    tc: MetalToolchain,
    gen_dir: []const u8,
    specs: []const ShaderSpec,
    outcomes: []ShaderLintOutcome,
    next_idx: std.atomic.Value(usize),
};

fn compileAndCaptureForLint(
    allocator: std.mem.Allocator,
    io: std.Io,
    tc: MetalToolchain,
    src_path: []const u8,
    math_mode: MathMode,
    outcome: *ShaderLintOutcome,
) ?[]u8 {
    var argv: std.ArrayList([]const u8) = .empty;
    defer argv.deinit(allocator);

    argv.appendSlice(allocator, &.{
        tc.metal_bin,
        "-isysroot",
        tc.sdk_path,
        "-std=metal4.0",
        "-O2",
    }) catch |err| {
        outcome.err = err;
        return null;
    };
    argv.appendSlice(allocator, math_mode.compilerFlags()) catch |err| {
        outcome.err = err;
        return null;
    };
    argv.appendSlice(allocator, &.{
        "-Wno-unused-function",
        "-Wno-unused-const-variable",
        "-Wno-unneeded-internal-declaration",
        "-S",
        "-emit-llvm",
        src_path,
        "-o",
        "-",
    }) catch |err| {
        outcome.err = err;
        return null;
    };

    const res = std.process.run(allocator, io, .{
        .argv = argv.items,
        .stdout_limit = .limited(MAX_IR_BYTES),
        .stderr_limit = .limited(MAX_CMD_IO_BYTES),
    }) catch |err| {
        outcome.err = err;
        return null;
    };
    defer allocator.free(res.stderr);

    const exit_ok = switch (res.term) {
        .exited => |code| code == 0,
        else => false,
    };
    if (!exit_ok) {
        allocator.free(res.stdout);
        outcome.err = error.MetalCompileFailed;
        const snip = res.stderr[0..@min(res.stderr.len, 1024)];
        outcome.stderr_snippet = allocator.dupe(u8, snip) catch null;
        return null;
    }

    if (std.mem.indexOf(u8, res.stderr, "warning:") != null) {
        allocator.free(res.stdout);
        outcome.err = error.CompilerWarningDetected;
        const snip = res.stderr[0..@min(res.stderr.len, 1024)];
        outcome.stderr_snippet = allocator.dupe(u8, snip) catch null;
        return null;
    }

    return res.stdout;
}

fn lintWorkerCaptured(ctx: *ParallelLintCtx) void {
    while (true) {
        const idx = ctx.next_idx.fetchAdd(1, .monotonic);
        if (idx >= ctx.specs.len) break;

        const spec = ctx.specs[idx];
        var outcome: ShaderLintOutcome = .{};

        const src_path = std.fs.path.join(ctx.allocator, &.{ ctx.gen_dir, spec.msl_file }) catch |err| {
            outcome.err = err;
            ctx.outcomes[idx] = outcome;
            continue;
        };
        defer ctx.allocator.free(src_path);

        const ir_stdout = compileAndCaptureForLint(
            ctx.allocator,
            ctx.io,
            ctx.tc,
            src_path,
            spec.math_mode,
            &outcome,
        ) orelse {
            ctx.outcomes[idx] = outcome;
            continue;
        };
        defer ctx.allocator.free(ir_stdout);

        _ = lintShaderAir(spec.id, spec.fn_name, spec.math_mode, ir_stdout, &outcome.diag) catch |err| {
            outcome.err = err;
            ctx.outcomes[idx] = outcome;
            continue;
        };
        checkDecodeScaleShiftSafeMathFile(ctx.allocator, ctx.io, src_path, spec.math_mode, ir_stdout) catch |err| {
            outcome.err = err;
            ctx.outcomes[idx] = outcome;
            continue;
        };
        fn_const_check.checkShader(ctx.allocator, ctx.io, src_path, ir_stdout) catch |err| {
            outcome.err = err;
        };

        ctx.outcomes[idx] = outcome;
    }
}

fn runAllShaderAirLint(
    allocator: std.mem.Allocator,
    io: std.Io,
    cwd: std.Io.Dir,
    tc: MetalToolchain,
    gen_dir: []const u8,
) !void {
    const manifest_path = try std.fs.path.join(allocator, &.{ gen_dir, "turbonax_fusion_generated.zig" });
    defer allocator.free(manifest_path);

    const manifest_src = cwd.readFileAlloc(io, manifest_path, allocator, .limited(MAX_MANIFEST_BYTES)) catch |err| {
        std.debug.print(
            "[turbonax-air-check] FAIL (all-shaders): cannot read manifest '{s}': {s}\n",
            .{ manifest_path, @errorName(err) },
        );
        return err;
    };
    defer allocator.free(manifest_src);

    const specs = try parseGeneratedManifest(allocator, manifest_src);
    defer {
        for (specs) |*s| s.deinit(allocator);
        allocator.free(specs);
    }
    try verifyRequiredZeroAllocaShaders(specs);

    const outcomes = try allocator.alloc(ShaderLintOutcome, specs.len);
    for (outcomes) |*o| o.* = .{};
    defer {
        for (outcomes) |*o| o.deinit(allocator);
        allocator.free(outcomes);
    }

    const t0 = std.Io.Clock.awake.now(io);

    const cpu_count = std.Thread.getCpuCount() catch MAX_WORKERS;
    const num_workers = @min(MAX_WORKERS, @max(@as(usize, 1), @min(specs.len, cpu_count)));

    var ctx: ParallelLintCtx = .{
        .allocator = allocator,
        .io = io,
        .tc = tc,
        .gen_dir = gen_dir,
        .specs = specs,
        .outcomes = outcomes,
        .next_idx = std.atomic.Value(usize).init(0),
    };

    var threads: [MAX_WORKERS]?std.Thread = @splat(null);
    var spawned: usize = 0;
    for (0..num_workers) |w| {
        threads[w] = std.Thread.spawn(.{}, lintWorkerCaptured, .{&ctx}) catch |err| {
            // If thread spawn fails partway, drain remaining work on current thread after joining spawned ones.
            if (w == 0) {
                std.debug.print("[turbonax-air-check] warn: worker spawn failed ({s}), running serially\n", .{@errorName(err)});
                lintWorkerCaptured(&ctx);
                break;
            }
            break;
        };
        spawned += 1;
    }
    for (threads[0..spawned]) |maybe_t| {
        if (maybe_t) |t| t.join();
    }

    const t1 = std.Io.Clock.awake.now(io);
    const elapsed_ns = t0.durationTo(t1).toNanoseconds();
    const elapsed_ms: f64 = @as(f64, @floatFromInt(elapsed_ns)) / 1_000_000.0;

    var failed: usize = 0;
    var first_err: ?anyerror = null;
    var shaders_with_allocas: usize = 0;
    var total_user_allocas: usize = 0;
    var total_stdlib_defs: usize = 0;
    var total_loop_coop_get_ptr: usize = 0;

    for (specs, outcomes) |spec, outcome| {
        if (outcome.err) |err| {
            failed += 1;
            if (first_err == null) first_err = err;
            switch (err) {
                error.UnintendedOutlinedFunction => std.debug.print(
                    "[turbonax-air-check] FAIL ({s}, {s}): unintended outlined function @{s}\n",
                    .{ spec.id, spec.math_mode.name(), outcome.diag.detail() },
                ),
                error.StackAllocaBudgetExceeded => std.debug.print(
                    "[turbonax-air-check] FAIL ({s}, {s}): user stack alloca count {d} exceeds budget {d} (first: {s})\n",
                    .{
                        spec.id,
                        spec.math_mode.name(),
                        outcome.diag.metrics.user_alloca_count,
                        outcome.diag.metrics.user_alloca_budget,
                        outcome.diag.detail(),
                    },
                ),
                error.StackAllocaTypeMismatch => std.debug.print(
                    "[turbonax-air-check] FAIL ({s}, {s}): allowlisted stack alloca type drifted (got: {s})\n",
                    .{ spec.id, spec.math_mode.name(), outcome.diag.detail() },
                ),
                error.ScratchCoopTensorInLoop => std.debug.print(
                    "[turbonax-air-check] FAIL ({s}, {s}): {d} scratch cooperative_tensor_get_element_pointer calls in loops (first: {s}; keep the values in a float[CAP] array instead of a cooperative_tensor that no NAX op uses)\n",
                    .{
                        spec.id,
                        spec.math_mode.name(),
                        outcome.diag.metrics.scratch_coop_loop_get_ptr_count,
                        outcome.diag.detail(),
                    },
                ),
                error.CoopTensorAnalysisCapacityExceeded => std.debug.print(
                    "[turbonax-air-check] FAIL ({s}, {s}): cooperative_tensor analysis exceeded fixed cap {s} (fail-closed; raise cap before skipping blocks/tensors)\n",
                    .{ spec.id, spec.math_mode.name(), outcome.diag.detail() },
                ),
                error.FastMathLeakInPreciseShader => std.debug.print(
                    "[turbonax-air-check] FAIL ({s}, {s}): fast-math op leaked into precise/safe shader (fp_fast={d}, first: {s})\n",
                    .{ spec.id, spec.math_mode.name(), outcome.diag.metrics.fp_fast, outcome.diag.detail() },
                ),
                error.DecodeScaleShiftRequiresSafeMath => std.debug.print(
                    "[turbonax-air-check] FAIL ({s}, {s}): shader calling decode8_scale_shift/decode16_scale_shift/decode8_scale_shift_bf16_u4 must compile without fast math (.mlx_safe or .precise)\n",
                    .{ spec.id, spec.math_mode.name() },
                ),
                error.DecodeScaleShiftZeroAddEliminated => std.debug.print(
                    "[turbonax-air-check] FAIL ({s}, {s}): active Hint4v2 decode8_scale_shift shader lost its +0.0f canonicalization (fadd <4 x float> ..., zeroinitializer) in LLVM AIR\n",
                    .{ spec.id, spec.math_mode.name() },
                ),
                error.FastMathMissingInFastShader => std.debug.print(
                    "[turbonax-air-check] FAIL ({s}, {s}): .fast shader emitted fp_fast=0 with fp_nonfast={d}\n",
                    .{ spec.id, spec.math_mode.name(), outcome.diag.metrics.fp_nonfast },
                ),
                error.MissingFunctionInIr => std.debug.print(
                    "[turbonax-air-check] FAIL ({s}, {s}): missing kernel entry @{s}(\n",
                    .{ spec.id, spec.math_mode.name(), spec.fn_name },
                ),
                error.CompilerWarningDetected => std.debug.print(
                    "[turbonax-air-check] FAIL ({s}, {s}): compiler warning(s):\n{s}\n",
                    .{ spec.id, spec.math_mode.name(), outcome.stderr_snippet orelse "" },
                ),
                error.MetalCompileFailed => std.debug.print(
                    "[turbonax-air-check] FAIL ({s}, {s}): metal4.0 compile failed:\n{s}\n",
                    .{ spec.id, spec.math_mode.name(), outcome.stderr_snippet orelse "" },
                ),
                else => std.debug.print(
                    "[turbonax-air-check] FAIL ({s}, {s}): {s}\n",
                    .{ spec.id, spec.math_mode.name(), @errorName(err) },
                ),
            }
        } else {
            if (outcome.diag.metrics.user_alloca_count > 0) {
                shaders_with_allocas += 1;
                total_user_allocas += outcome.diag.metrics.user_alloca_count;
            }
            total_stdlib_defs += outcome.diag.metrics.stdlib_define_count;
            total_loop_coop_get_ptr += outcome.diag.metrics.loop_coop_get_ptr_count;
        }
    }

    if (failed > 0) {
        std.debug.print(
            "[turbonax-air-check] FAIL (all-shaders): {d}/{d} shaders failed Metal 4.0 AIR lint ({d} workers, {d:.1} ms)\n",
            .{ failed, specs.len, num_workers, elapsed_ms },
        );
        return first_err.?;
    }

    std.debug.print(
        "[turbonax-air-check] PASS (all-shaders): {d}/{d} shaders clean (0 warnings, 0 unintended outlines, {d} stdlib stubs, {d}/{d} shaders within allowlisted alloca budget [total={d}], loop_coop_get_ptr={d} [scratch=0], fast-math verified; {d} workers, {d:.1} ms)\n",
        .{
            specs.len,
            specs.len,
            total_stdlib_defs,
            shaders_with_allocas,
            specs.len,
            total_user_allocas,
            total_loop_coop_get_ptr,
            num_workers,
            elapsed_ms,
        },
    );
}

fn ensureDirExists(cwd: std.Io.Dir, io: std.Io, path: []const u8) !void {
    if (cwd.openDir(io, path, .{})) |opened| {
        var dir = opened;
        dir.close(io);
        return;
    } else |_| {}
    try cwd.createDirPath(io, path);
}

/// Explicit, monotonically shrinking non-finite source lint allowlist for `groups/` kernel files.
/// Enforced via Quicksilver's shared `qs_nonfinite_lint` scanner (`src/metal/nonfinite_lint.zig`)
/// with `check_stale = true` so migrating any family strictly shrinks or deletes its entry.
pub const NONFINITE_ALLOWLIST = [_]nonfinite_lint.AllowlistEntry{
    .{ .rel_path = "groups/attn/kernels/attn_dense_nax_256q8_core.qkh.hpp", .max_calls = 9, .reason = "existing integer/float min/max/clamp; migrate per kernel-nonfinite" },
    .{ .rel_path = "groups/attn/kernels/attn_dense_nax_core.qkh.hpp", .max_calls = 9, .reason = "Family 4 fixed (QsSplitAttnRule): integer/float min/max in online softmax + canonical_ml/merge_denom/finish_rcp" },
    .{ .rel_path = "groups/attn/kernels/attn_flash_int8_d128_core.qkh.hpp", .max_calls = 8, .reason = "6 integer max + 2 softmax max that lose a NaN of the q/k scales; migrate per kernel-nonfinite" },
    .{ .rel_path = "groups/attn/kernels/attn_int8_quant_core.qkh.hpp", .max_calls = 5, .reason = "Family 6 fixed: 1 integer min + 4 clamps of the int8 codes" },
    .{ .rel_path = "groups/attn/kernels/attn_lane_bf16_core.qkh.hpp", .max_calls = 24, .reason = "Family 4 fixed (QsSplitAttnRule): integer/float min/max in online softmax; unconditional l/m update closes F3; canonical_ml/ml_ok/merge_denom/finish" },
    .{ .rel_path = "groups/attn/kernels/attn_qkv_mpp_core.qkh.hpp", .max_calls = 5, .reason = "existing integer min/max; migrate per kernel-nonfinite" },
    .{ .rel_path = "groups/attn/kernels/attn_tiles.qkh.hpp", .max_calls = 1, .reason = "existing float max; migrate per kernel-nonfinite" },
    .{ .rel_path = "groups/dense_int8/kernels/dense_int8_fold_core.qkh.hpp", .max_calls = 4, .reason = "existing integer min/max; migrate per kernel-nonfinite" },
    .{ .rel_path = "groups/dense_int8/kernels/dense_int8_hooks.qkh.hpp", .max_calls = 10, .reason = "existing integer min/max; migrate per kernel-nonfinite" },
    .{ .rel_path = "groups/dense_int8/kernels/dense_int8_narrow_core.qkh.hpp", .max_calls = 1, .reason = "existing integer min; migrate per kernel-nonfinite" },
    .{ .rel_path = "groups/dense_int8/kernels/dense_int8_rf_core.qkh.hpp", .max_calls = 1, .reason = "integer-only int rf_imin over metal::min (no float overloads); emits @air.min.s.i32 instead of @llvm.smin.i32" },
    .{ .rel_path = "groups/dflash2/kernels/dflash2_attn_core.qkh.hpp", .max_calls = 5, .reason = "Family 4 fixed: 1 int min + 4 softmax max guarded by per-row poison" },
    .{ .rel_path = "groups/dflash2/kernels/dflash2_selector_core.qkh.hpp", .max_calls = 15, .reason = "existing selector isfinite/max/min; migrate per kernel-nonfinite" },
    .{ .rel_path = "groups/gdn/kernels/gdn_wy_prep_v6_core.qkh.hpp", .max_calls = 7, .reason = "existing integer min/clamp; migrate per kernel-nonfinite" },
    .{ .rel_path = "groups/gemm_gather/kernels/decoded_gather_core.qkh.hpp", .max_calls = 10, .reason = "8 integer min + 2 mlx_safe v1-exact SwiGLU clip min/clamp; migrate per kernel-nonfinite" },
    .{ .rel_path = "groups/gemm_gather/kernels/gather_qmm_nax_core.qkh.hpp", .max_calls = 29, .reason = "27 integer min/max + 2 mlx_safe v1-exact moe_act clip min/clamp; migrate per kernel-nonfinite" },
    .{ .rel_path = "groups/gemm_gather/kernels/mlx_gemm_nt_core.qkh.hpp", .max_calls = 3, .reason = "existing integer min/max; migrate per kernel-nonfinite" },
    .{ .rel_path = "groups/gemm_gather/kernels/narrow_gemm_n32_core.qkh.hpp", .max_calls = 2, .reason = "existing integer min; migrate per kernel-nonfinite" },
    .{ .rel_path = "groups/hc/kernels/hc_prefill_down_core.qkh.hpp", .max_calls = 2, .reason = "Family 6 fixed: 1 clamp of the int8 codes + 1 integer min" },
    .{ .rel_path = "groups/hc/kernels/hc_silu_quant_rf_part_core.qkh.hpp", .max_calls = 1, .reason = "Family 6 fixed: the clamp of the int8 codes" },
    .{ .rel_path = "groups/hc/kernels/hc_smallm_down_splitk_core.qkh.hpp", .max_calls = 3, .reason = "Package D v1-exact port (integer min on tile bounds); migrate per kernel-nonfinite" },
    .{ .rel_path = "groups/hc/kernels/hc_smallm_norm_quant_core.qkh.hpp", .max_calls = 2, .reason = "Family 6 fixed: 2 clamps of the int8 codes" },
    .{ .rel_path = "groups/hc/kernels/hc_smallm_silu_quant_rf_core.qkh.hpp", .max_calls = 2, .reason = "Family 6 fixed: 2 clamps of the int8 codes" },
    .{ .rel_path = "groups/hc/kernels/hc_up_mix_prefill_from_h_core.qkh.hpp", .max_calls = 3, .reason = "existing integer min; migrate per kernel-nonfinite" },
    .{ .rel_path = "groups/hc/kernels/ple_core.qkh.hpp", .max_calls = 2, .reason = "Family 1: PLE gate/norm" },
    .{ .rel_path = "groups/nax_bf16/kernels/nax_bf16_q4_row_invariant_core.qkh.hpp", .max_calls = 1, .reason = "existing integer min; migrate per kernel-nonfinite" },
    .{ .rel_path = "groups/nax_bf16/kernels/nax_bf16_row_exact_bf16_gemv_core.qkh.hpp", .max_calls = 1, .reason = "existing integer max; migrate per kernel-nonfinite" },
    .{ .rel_path = "groups/nax_int8/kernels/hint4l_moe_grouped_s1_core.qkh.hpp", .max_calls = 1, .reason = "existing integer min; migrate per kernel-nonfinite" },
    .{ .rel_path = "groups/nax_int8/kernels/hint4l_moe_hot_s1_ws_bf16_core.qkh.hpp", .max_calls = 1, .reason = "existing integer min; migrate per kernel-nonfinite" },
    .{ .rel_path = "groups/nax_int8/kernels/hint4l_moe_regdirect_s1_core.qkh.hpp", .max_calls = 4, .reason = "Package D v1-exact port (integer min on row clamps); migrate per kernel-nonfinite" },
    .{ .rel_path = "groups/nax_int8/kernels/hint4l_moe_regdirect_s2_core.qkh.hpp", .max_calls = 4, .reason = "Package D v1-exact port (integer min on row clamps); migrate per kernel-nonfinite" },
    .{ .rel_path = "groups/nax_int8/kernels/moe_coop_stage1_b256_core.qkh.hpp", .max_calls = 4, .reason = "existing integer min; migrate per kernel-nonfinite" },
    .{ .rel_path = "groups/nax_int8/kernels/moe_coop_stage1_pre_b256_core.qkh.hpp", .max_calls = 4, .reason = "Family 6 fixed: 2 integer min + 2 clamps of the int8 codes" },
    .{ .rel_path = "groups/nax_int8/kernels/moe_coop_stage2_det5_b256_core.qkh.hpp", .max_calls = 12, .reason = "Family 2: DET_I32=2 / DET5 MoE scatter" },
    .{ .rel_path = "groups/nax_int8/kernels/moe_dense_stage1_b256_core.qkh.hpp", .max_calls = 8, .reason = "Family 6 fixed: 8 clamps of the int8 codes" },
    .{ .rel_path = "groups/nax_int8/kernels/moe_group_small_m_hybrid_core.qkh.hpp", .max_calls = 6, .reason = "existing integer min; migrate per kernel-nonfinite" },
    .{ .rel_path = "groups/nax_int8/kernels/moe_route_b256_core.qkh.hpp", .max_calls = 9, .reason = "existing integer min; migrate per kernel-nonfinite" },
    .{ .rel_path = "groups/nax_int8/kernels/moe_route_par_core.qkh.hpp", .max_calls = 11, .reason = "integer-only uint tile/count min/max (5 added in #153 at :139/:148/:158/:268-269/:402-403, no float logits)" },
    .{ .rel_path = "groups/nax_int8/kernels/moe_router_prefill_i8_core.qkh.hpp", .max_calls = 26, .reason = "Family 7: router top-K" },
    .{ .rel_path = "groups/nax_int8/kernels/moe_router_softmax_core.qkh.hpp", .max_calls = 17, .reason = "Family 7: router top-K" },
    .{ .rel_path = "groups/nax_int8/kernels/moe_swiglu_quant_core.qkh.hpp", .max_calls = 2, .reason = "Family 6 fixed: 2 clamps of the int8 codes" },
    .{ .rel_path = "groups/nax_int8/kernels/nax_int8_epilogues.qkh.hpp", .max_calls = 2, .reason = "existing integer min; migrate per kernel-nonfinite" },
    .{ .rel_path = "groups/nax_int8/kernels/nax_int8_gemv_core.qkh.hpp", .max_calls = 3, .reason = "existing integer min; migrate per kernel-nonfinite" },
    .{ .rel_path = "groups/nax_int8/kernels/nax_int8_hint_loaders.qkh.hpp", .max_calls = 3, .reason = "existing integer min; migrate per kernel-nonfinite" },
    .{ .rel_path = "groups/nax_int8/kernels/nax_int8_k_fold_hooks.qkh.hpp", .max_calls = 9, .reason = "existing integer min; migrate per kernel-nonfinite" },
    .{ .rel_path = "groups/nax_int8/kernels/nax_int8_moe_core.qkh.hpp", .max_calls = 3, .reason = "Family 2: DET_I32=2 / DET5 MoE scatter" },
    .{ .rel_path = "groups/nax_int8/kernels/nax_w8a16_core.qkh.hpp", .max_calls = 6, .reason = "existing integer/float min/max; migrate per kernel-nonfinite" },
    .{ .rel_path = "groups/nax_int8/kernels/q2_lm_head_core.qkh.hpp", .max_calls = 64, .reason = "existing q2_lm_head (#131); migrate per kernel-nonfinite" },
    .{ .rel_path = "groups/qsa/kernels/qsa_attn_gate_mul_quant_core.qkh.hpp", .max_calls = 8, .reason = "Family 6 fixed: 8 clamps of the int8 codes" },
    .{ .rel_path = "groups/qsa/kernels/qsa_attn_prefill_qkv_prep_core.qkh.hpp", .max_calls = 2, .reason = "Family 6 fixed: 2 clamps of the int8 codes" },
    .{ .rel_path = "groups/qsa/kernels/qsa_bf16_core.qkh.hpp", .max_calls = 4, .reason = "Family 4 fixed (exp propagates NaN/+Inf into l; 1 softmax max kept in loop); Family 5 fixed (ReLU -> qs_relu_nan_f32); 3 int min remaining" },
    .{ .rel_path = "groups/qsa/kernels/qsa_bf16_decode_select_core.qkh.hpp", .max_calls = 14, .reason = "Family 4 fixed: 8 int min/clamp + 4 partial softmax max + 2 merge max/simd_max guarded by canonical_ml + Z" },
    .{ .rel_path = "groups/qsa/kernels/qsa_decode_core.qkh.hpp", .max_calls = 30, .reason = "Family 4 fixed: 12 int min/clamp + 16 partial softmax max + 2 merge max/simd_max guarded by canonical_ml + Z" },
    .{ .rel_path = "groups/qsa/kernels/qsa_dense_causal_nax_i8_paired_core.qkh.hpp", .max_calls = 36, .reason = "Package D v1-exact port (integer min/max + Family 4 softmax); migrate per kernel-nonfinite" },
    .{ .rel_path = "groups/qsa/kernels/qsa_dense_sdpa_unified_core.qkh.hpp", .max_calls = 1, .reason = "online softmax max in K-loop (exp(score - new_max) propagates NaN into sum_e and o)" },
    .{ .rel_path = "groups/qsa/kernels/qsa_int8_row_quant_core.qkh.hpp", .max_calls = 3, .reason = "Family 6 fixed: 3 clamps of the int8 codes" },
    .{ .rel_path = "groups/qsa/kernels/qsa_kvprep_core.qkh.hpp", .max_calls = 6, .reason = "Family 6 fixed: 4 clamps of the int8 codes + 1 integer min + 1 integer max" },
    .{ .rel_path = "groups/qsa/kernels/qsa_prefill_nax_i8_paired_core.qkh.hpp", .max_calls = 39, .reason = "Family 3 fixed: 29 int min/max/clamp/simd_max (incl. u32 ks_hi scan) + 10 softmax max guarded by per-row poison_0/1" },
    .{ .rel_path = "groups/qsa/kernels/qsa_score_i8_core.qkh.hpp", .max_calls = 4, .reason = "existing integer/float max/min; migrate per kernel-nonfinite" },
    .{ .rel_path = "groups/qsa/kernels/qsa_select_packed_core.qkh.hpp", .max_calls = 6, .reason = "existing select isnan/min/max; migrate per kernel-nonfinite" },
    .{ .rel_path = "groups/qsa/kernels/qsa_select_split_core.qkh.hpp", .max_calls = 7, .reason = "existing select isnan/min/max; migrate per kernel-nonfinite" },
    .{ .rel_path = "groups/qsa/kernels/qsa_small_s_merge_core.qkh.hpp", .max_calls = 5, .reason = "Family 4 fixed: 4 merge max + 1 simd_max in NS<=128 fast path guarded by Z/m_ok" },
    .{ .rel_path = "groups/qsa/kernels/qsa_small_s_parts_core.qkh.hpp", .max_calls = 10, .reason = "Family 4 fixed (QsSplitAttnRule): integer min/max + -INFINITY online softmax + canonical_ml" },
    .{ .rel_path = "groups/qsa/kernels/qsa_tree_dec_solo_multiq_core.qkh.hpp", .max_calls = 15, .reason = "Family 4 fixed (QsSplitAttnRule): integer min/max + -INFINITY online softmax + canonical_ml" },
    .{ .rel_path = "groups/qsa/kernels/qsa_tree_decode_parts_core.qkh.hpp", .max_calls = 8, .reason = "Family 4 fixed (QsSplitAttnRule): integer min/max + -INFINITY online softmax + canonical_ml" },
    .{ .rel_path = "groups/quant/kernels/fwht_butterfly.qkh.hpp", .max_calls = 8, .reason = "Family 6 fixed: 7 float max after the rotation, where one NaN makes every value NaN, + the clamp of the int8 codes" },
    .{ .rel_path = "groups/quant/kernels/hint8_convert_core.qkh.hpp", .max_calls = 18, .reason = "Family 6 fixed: 7 float max inside one rotated block + 6 uint max over the bits of |x| between blocks + 5 clamps of the int8 codes" },
    .{ .rel_path = "groups/quant/kernels/quant_b256_core.qkh.hpp", .max_calls = 3, .reason = "Family 6 fixed: 1 integer min + 1 uint max over the bits of |x| + 1 float max after the rotation" },
};

const SPLIT_ATTN_OWNER_REL = "groups/common/kernels/split_attn_nonfinite.qkh.hpp";
const SPLIT_ATTN_INCLUDE = "common/split_attn_nonfinite.qkh.hpp";

/// Returns the 1-based line number of the first non-comment `qs_is_nonfinite_f32(` call
/// in a `QsSplitAttnRule` consumer (any kernel file including `common/split_attn_nonfinite.qkh.hpp`
/// other than the owner header itself), or `null` if clean.
fn findHandWrittenSplitAttnNonfiniteLine(rel: []const u8, bytes: []const u8) ?usize {
    if (std.mem.eql(u8, rel, SPLIT_ATTN_OWNER_REL)) return null;
    if (std.mem.indexOf(u8, bytes, SPLIT_ATTN_INCLUDE) == null) return null;

    var i: usize = 0;
    var line: usize = 1;
    var in_block_comment = false;
    var in_line_comment = false;
    const needle = "qs_is_nonfinite_f32";
    while (i < bytes.len) {
        const c = bytes[i];
        if (c == '\n') {
            line += 1;
            in_line_comment = false;
            i += 1;
            continue;
        }
        if (in_line_comment) {
            i += 1;
            continue;
        }
        if (in_block_comment) {
            if (c == '*' and i + 1 < bytes.len and bytes[i + 1] == '/') {
                in_block_comment = false;
                i += 2;
            } else {
                i += 1;
            }
            continue;
        }
        if (c == '/' and i + 1 < bytes.len and bytes[i + 1] == '/') {
            in_line_comment = true;
            i += 2;
            continue;
        }
        if (c == '/' and i + 1 < bytes.len and bytes[i + 1] == '*') {
            in_block_comment = true;
            i += 2;
            continue;
        }
        if (std.mem.startsWith(u8, bytes[i..], needle)) {
            const prev_ok = (i == 0) or !(std.ascii.isAlphanumeric(bytes[i - 1]) or bytes[i - 1] == '_');
            const end_idx = i + needle.len;
            const next_ok = (end_idx < bytes.len) and (bytes[end_idx] == '(' or bytes[end_idx] == ' ');
            if (prev_ok and next_ok) return line;
        }
        i += 1;
    }
    return null;
}

const NonFiniteLintSummary = struct {
    files_scanned: usize = 0,
    total_allowlisted_calls: usize = 0,
};

fn runNonFiniteSourceLint(
    allocator: std.mem.Allocator,
    io: std.Io,
    cwd: std.Io.Dir,
    groups_dir_path: []const u8,
    allowlist: []const nonfinite_lint.AllowlistEntry,
    check_stale: bool,
    quiet: bool,
) !NonFiniteLintSummary {
    var dir = try cwd.openDir(io, groups_dir_path, .{ .iterate = true });
    defer dir.close(io);

    var walker = try dir.walk(allocator);
    defer walker.deinit();

    var rel_paths: std.ArrayList([]u8) = .empty;
    defer {
        for (rel_paths.items) |p| allocator.free(p);
        rel_paths.deinit(allocator);
    }

    while (try walker.next(io)) |entry| {
        if (entry.kind != .file) continue;
        if (!nonfinite_lint.isKernelSourcePath(entry.basename)) continue;
        const rel = try std.fmt.allocPrint(allocator, "groups/{s}", .{entry.path});
        try rel_paths.append(allocator, rel);
    }
    std.mem.sort([]u8, rel_paths.items, {}, struct {
        fn lessThan(_: void, a: []u8, b: []u8) bool {
            return std.mem.order(u8, a, b) == .lt;
        }
    }.lessThan);

    const hits = try allocator.alloc(usize, allowlist.len);
    defer allocator.free(hits);
    @memset(hits, 0);

    var summary: NonFiniteLintSummary = .{};
    var first_err: ?anyerror = null;

    for (rel_paths.items) |rel| {
        const sub = rel["groups/".len..];
        const bytes = try dir.readFileAlloc(io, sub, allocator, .limited(MAX_SRC_BYTES));
        defer allocator.free(bytes);
        summary.files_scanned += 1;

        if (findHandWrittenSplitAttnNonfiniteLine(rel, bytes)) |bad_line| {
            if (!quiet) {
                std.debug.print(
                    "[turbonax-air-check] NONFINITE FAIL {s}:{d}: hand-written qs_is_nonfinite_f32 in split-attention kernel; route through QsSplitAttnRule\n",
                    .{ rel, bad_line },
                );
            }
            if (first_err == null) first_err = error.HandWrittenSplitAttnNonfiniteCheck;
        }

        const verdict = try nonfinite_lint.checkFile(allocator, rel, bytes, allowlist, check_stale);
        switch (verdict) {
            .skipped_owner_header => {},
            .ok => |ok| {
                summary.total_allowlisted_calls += ok.count;
                if (ok.allowlist_idx) |idx| hits[idx] += 1;
            },
            .exceeded_allowlist => |ex| {
                hits[ex.allowlist_idx] += 1;
                if (!quiet) {
                    std.debug.print(
                        "[turbonax-air-check] NONFINITE FAIL {s}:{d}: unsafe calls={d} exceeds allowlist ({d}); first '{s}'; use qs_nonfinite.h\n",
                        .{ rel, ex.scan.first_line, ex.observed, ex.allowed, ex.scan.firstIdent() },
                    );
                }
                if (first_err == null) first_err = error.ForbiddenNonfiniteUnsafeCall;
            },
            .stale_allowlist => |st| {
                hits[st.allowlist_idx] += 1;
                if (!quiet) {
                    std.debug.print(
                        "[turbonax-air-check] NONFINITE FAIL stale allowlist '{s}': observed={d} < allowlist ({d}); shrink NONFINITE_ALLOWLIST\n",
                        .{ rel, st.observed, st.allowed },
                    );
                }
                if (first_err == null) first_err = error.StaleNonfiniteAllowlist;
            },
            .unallowlisted => |u| {
                if (!quiet) {
                    std.debug.print(
                        "[turbonax-air-check] NONFINITE FAIL {s}:{d}: forbidden non-finite-unsafe {s} call '{s}' (count={d}); use qs_nonfinite.h\n",
                        .{ rel, u.scan.first_line, @tagName(u.scan.first_kind), u.scan.firstIdent(), u.scan.total },
                    );
                }
                if (first_err == null) first_err = error.ForbiddenNonfiniteUnsafeCall;
            },
        }
    }

    if (check_stale) {
        for (allowlist, 0..) |entry, idx| {
            if (hits[idx] == 0) {
                if (!quiet) {
                    std.debug.print(
                        "[turbonax-air-check] NONFINITE FAIL stale allowlist '{s}': file not found or 0 matches\n",
                        .{entry.rel_path},
                    );
                }
                if (first_err == null) first_err = error.StaleNonfiniteAllowlist;
            }
        }
    }

    if (first_err) |e| return e;
    if (!quiet) {
        std.debug.print(
            "[turbonax-air-check] PASS (nonfinite-lint): {d} kernel files scanned ({d} allowlisted files, {d} tracked calls)\n",
            .{ summary.files_scanned, allowlist.len, summary.total_allowlisted_calls },
        );
    }
    return summary;
}

fn usageExit() noreturn {
    std.debug.print(
        \\usage: turbonax-air-check [--groups-dir <dir>] [--metal4-state <file>] <generated_dir> [out_ok_path]
        \\       turbonax-air-check --probe-metal4 <state_file>
        \\
    , .{});
    std.process.exit(2);
}

const METAL4_FOUND = "found\n";
const METAL4_NONE = "none\n";

/// Writes whether this machine has a Metal 4.0 compiler. The build runs this every time and gives the file to the
/// cached check as an input, so a skip without the compiler is never reused once there is one.
fn writeMetal4State(init: std.process.Init, state_path: []const u8) !void {
    const allocator = init.gpa;
    const cwd = std.Io.Dir.cwd();
    const is_macos = builtin.os.tag == .macos;
    const dev_dir = init.environ_map.get("DEVELOPER_DIR");
    var found = false;
    if (is_macos) {
        const work_dir = std.fs.path.dirname(state_path) orelse ".";
        if (try discoverMetal4Toolchain(allocator, init.io, cwd, work_dir, dev_dir, init.environ_map.get("HOME"))) |tc_val| {
            var tc = tc_val;
            tc.deinit(allocator);
            found = true;
        }
    }
    if (!found) {
        const ci = init.environ_map.get("CI") orelse "";
        if (is_macos and ci.len > 0) {
            std.debug.print(
                "[turbonax-air-check] FAIL (metal4-air): Metal 4.0 toolchain unavailable (DEVELOPER_DIR='{s}')\n",
                .{dev_dir orelse ""},
            );
            return error.Metal4ToolchainUnavailable;
        }
        std.debug.print("[turbonax-air-check] SKIP (metal4-air): no Metal 4.0 toolchain; the shader checks do not run\n", .{});
    }
    const state = if (found) METAL4_FOUND else METAL4_NONE;
    // Zig runs a step again when an input file was rewritten, even with the same text. Keep the file if it is right.
    const old: ?[]u8 = cwd.readFileAlloc(init.io, state_path, allocator, .limited(64)) catch |err| switch (err) {
        error.FileNotFound => null,
        else => return err,
    };
    defer if (old) |text| allocator.free(text);
    if (old != null and std.mem.eql(u8, old.?, state)) return;
    try cwd.writeFile(init.io, .{ .sub_path = state_path, .data = state });
}

pub fn main(init: std.process.Init) !void {
    const allocator = init.gpa;
    const io = init.io;
    const args = try init.minimal.args.toSlice(allocator);
    defer allocator.free(args);

    var groups_dir: ?[]const u8 = null;
    var metal4_state: ?[]const u8 = null;
    var generated_dir: ?[]const u8 = null;
    var out_ok_path: ?[]const u8 = null;

    if (args.len == 3 and std.mem.eql(u8, args[1], "--probe-metal4")) return writeMetal4State(init, args[2]);

    var arg_i: usize = 1;
    while (arg_i < args.len) : (arg_i += 1) {
        const arg = args[arg_i];
        if (std.mem.eql(u8, arg, "--groups-dir")) {
            arg_i += 1;
            if (arg_i >= args.len) usageExit();
            groups_dir = args[arg_i];
        } else if (std.mem.eql(u8, arg, "--metal4-state")) {
            arg_i += 1;
            if (arg_i >= args.len) usageExit();
            metal4_state = args[arg_i];
        } else if (std.mem.startsWith(u8, arg, "-")) {
            usageExit();
        } else if (generated_dir == null) {
            generated_dir = arg;
        } else if (out_ok_path == null) {
            out_ok_path = arg;
        } else {
            usageExit();
        }
    }

    const gen_dir = generated_dir orelse usageExit();

    const cwd = std.Io.Dir.cwd();

    // Phase 0 (cross-platform): enforce non-finite source lint over `groups/` kernel headers.
    if (groups_dir) |gdir| {
        _ = try runNonFiniteSourceLint(allocator, io, cwd, gdir, &NONFINITE_ALLOWLIST, true, false);
    }
    const tmp_root = init.environ_map.get("TMPDIR") orelse "/tmp";
    const owned_work_dir: ?[]u8 = if (out_ok_path == null)
        try std.fs.path.join(allocator, &.{ tmp_root, "turbonax-air-check" })
    else
        null;
    defer if (owned_work_dir) |d| allocator.free(d);

    const work_dir: []const u8 = if (out_ok_path) |ok_p|
        (std.fs.path.dirname(ok_p) orelse ".")
    else
        owned_work_dir.?;
    try ensureDirExists(cwd, io, work_dir);

    if (metal4_state) |path| {
        const state = try cwd.readFileAlloc(io, path, allocator, .limited(64));
        defer allocator.free(state);
        if (std.mem.eql(u8, state, METAL4_NONE)) {
            if (out_ok_path) |ok_p| {
                try cwd.writeFile(io, .{ .sub_path = ok_p, .data = "skip-no-metal4\n" });
            }
            return;
        }
        if (!std.mem.eql(u8, state, METAL4_FOUND)) return error.InvalidMetal4State;
    }

    const env_dev_dir = init.environ_map.get("DEVELOPER_DIR");
    var maybe_tc: ?MetalToolchain = if (builtin.os.tag == .macos)
        try discoverMetal4Toolchain(allocator, io, cwd, work_dir, env_dev_dir, init.environ_map.get("HOME"))
    else
        null;
    if (maybe_tc == null) {
        std.debug.print(
            "[turbonax-air-check] FAIL (metal4-air): Metal 4.0 toolchain unavailable (DEVELOPER_DIR='{s}')\n",
            .{env_dev_dir orelse ""},
        );
        return error.Metal4ToolchainUnavailable;
    }
    defer maybe_tc.?.deinit(allocator);
    const tc = maybe_tc.?;

    // Phase 1: byte-for-byte DAG == direct + mutant proofs.
    for (TURBONAX_AIR_PROOFS) |proof| {
        try runProof(allocator, io, cwd, tc, gen_dir, work_dir, proof);
    }

    // Phase 1b: 0-byte verbatim-main (9dbc4e5b) Metal 4.0 AIR proofs for MoE prefill BM=64 (>1024 rows)
    // and verbatim-main (e0f2f941) Metal 4.0 AIR proofs for all 19 pre-existing unified GDN graphs.
    for (MOE_BM64_VERBATIM_MAIN_PROOFS) |vproof| {
        try runVerbatimMainAirProof(allocator, io, cwd, tc, gen_dir, work_dir, MAIN_9DBC4E5B_QS_KERNEL_PREFIX, vproof);
    }
    for (GDN_UNIFIED_VERBATIM_MAIN_PROOFS) |vproof| {
        try runVerbatimMainAirProof(allocator, io, cwd, tc, gen_dir, work_dir, MAIN_E0F2F941_GDN_PREFIX, vproof);
    }

    // Phase 1c: permanent byte-for-byte AIR identity proof for all pre-existing pipelines of
    // the extended cores against pinned generated .metal references + live mutants.
    try runBase8bdc9f06AirProofs(allocator, io, cwd, tc, gen_dir, work_dir);
    try runBase9b7f0490AirProofs(allocator, io, cwd, tc, gen_dir, work_dir);
    try runBaseF1d35b94HcAirProofs(allocator, io, cwd, tc, gen_dir, work_dir);
    try runBase7c88bba0GdnRotAbAirProofs(allocator, io, cwd, tc, gen_dir, work_dir);

    // Phase 2: Parallel all-shader Metal 4.0 AIR lint across every shader in turbonax_fusion_generated.zig.
    try runAllShaderAirLint(allocator, io, cwd, tc, gen_dir);

    if (out_ok_path) |ok_p| {
        try cwd.writeFile(io, .{ .sub_path = ok_p, .data = "ok\n" });
    }
}

// ---------------------------------------------------------------------------
// Unit Tests (including red-first synthetic AIR mutants)
// ---------------------------------------------------------------------------

test "turbonax-air-check: normalizer strips only function symbol and attribute numbering" {
    const a = std.testing.allocator;
    const ir_a =
        \\; ModuleID = 'air_gen.metal'
        \\define void @qs_fus__demo(ptr addrspace(1) %x) #0 {
        \\  %p = getelementptr [16 x i8], ptr addrspace(3) @qs_fus__demo.qs__tg_smem, i32 0, i32 0
        \\  call void @helper() #10
        \\  ret void
        \\}
        \\attributes #0 = { nounwind "air-max-device-buffers"="8" }
        \\attributes #10 = { convergent }
        \\
    ;
    const ir_b =
        \\; ModuleID = 'air_dir.metal'
        \\define void @qs_direct__demo(ptr addrspace(1) %x) #1 {
        \\  %p = getelementptr [16 x i8], ptr addrspace(3) @qs_direct__demo.qs__tg_smem, i32 0, i32 0
        \\  call void @helper() #10
        \\  ret void
        \\}
        \\attributes #1 = { nounwind "air-max-device-buffers"="8" }
        \\attributes #10 = { convergent }
        \\
    ;
    const na = try extractNormalizedFnAndAttrsIr(a, ir_a, "qs_fus__demo");
    defer a.free(na);
    const nb = try extractNormalizedFnAndAttrsIr(a, ir_b, "qs_direct__demo");
    defer a.free(nb);
    try std.testing.expectEqualStrings(na, nb);
    try std.testing.expect(std.mem.indexOf(u8, na, "call void @helper() #10") != null);
}

test "turbonax-air-check: mutant detector catches identical AIR and detects overhead" {
    const base_ir = "define void @__NORM_FN__() #__ATTR_0__ {\n  ret void\n}\n";
    const diff_ir = "define void @__NORM_FN__() #__ATTR_0__ {\n  %1 = fadd float 0.0, 1.0\n  ret void\n}\n";

    try std.testing.expectError(error.MutantSurvived, checkMutantDiffers("unit-eq", base_ir, base_ir));
    try std.testing.expectError(error.MutantSurvived, checkPairAndMutant("unit-eq-pair", base_ir, base_ir, base_ir));
    try std.testing.expectError(error.DagOverheadDetected, checkPairAndMutant("unit-overhead", base_ir, diff_ir, diff_ir));

    try checkMutantDiffers("unit-diff", base_ir, diff_ir);
    try checkPairAndMutant("unit-ok", base_ir, base_ir, diff_ir);
}

test "turbonax-air-check: manifest parser extracts fn, msl, and all math modes" {
    const a = std.testing.allocator;
    const manifest =
        \\// AUTO-GENERATED
        \\const qs = @import("quicksilver");
        \\pub const k_fast_metal_fn: [:0]const u8 = "qs_fus__k_fast";
        \\pub const k_fast_metal_msl: []const u8 = @embedFile("k_fast_metal.metal");
        \\pub const k_fast_metal_math_mode: qs.types.MathMode = .fast;
        \\pub const k_safe_metal_fn: [:0]const u8 = "qs_fus__k_safe";
        \\pub const k_safe_metal_msl: []const u8 = @embedFile("k_safe_metal.metal");
        \\pub const k_safe_metal_math_mode: qs.types.MathMode = .mlx_safe;
        \\pub const k_prec_metal_fn: [:0]const u8 = "qs_fus__k_prec";
        \\pub const k_prec_metal_msl: []const u8 = @embedFile("k_prec_metal.metal");
        \\pub const k_prec_metal_math_mode: qs.types.MathMode = .precise;
        \\pub const k_rel_metal_fn: [:0]const u8 = "qs_fus__k_rel";
        \\pub const k_rel_metal_msl: []const u8 = @embedFile("k_rel_metal.metal");
        \\pub const k_rel_metal_math_mode: qs.types.MathMode = .relaxed;
        \\
    ;
    const specs = try parseGeneratedManifest(a, manifest);
    defer {
        for (specs) |*s| s.deinit(a);
        a.free(specs);
    }
    try std.testing.expectEqual(@as(usize, 4), specs.len);
    try std.testing.expectEqualStrings("k_fast", specs[0].id);
    try std.testing.expectEqualStrings("qs_fus__k_fast", specs[0].fn_name);
    try std.testing.expectEqualStrings("k_fast_metal.metal", specs[0].msl_file);
    try std.testing.expectEqual(MathMode.fast, specs[0].math_mode);
    try std.testing.expectEqual(MathMode.mlx_safe, specs[1].math_mode);
    try std.testing.expectEqual(MathMode.precise, specs[2].math_mode);
    try std.testing.expectEqual(MathMode.relaxed, specs[3].math_mode);
}

test "turbonax-air-check: red-first mutant catches unintended outlined helper" {
    const clean_ir =
        \\define void @qs_fus__demo_clean(ptr addrspace(1) %x) #0 {
        \\  %1 = fadd fast float 1.0, 2.0
        \\  ret void
        \\}
        \\define i64 @_ZN3mpp10tensor_ops17__mutmul2d_detail19thread_storage_sizeEv() #1 {
        \\  ret i64 64
        \\}
        \\define i64 @_ZNK3mpp10tensor_ops6helperEv() #1 {
        \\  ret i64 0
        \\}
        \\define void @_ZZN3mpp10tensor_ops4initEv() #1 {
        \\  ret void
        \\}
        \\define void @_ZN5metal6tensor4loadEv() #1 {
        \\  ret void
        \\}
        \\define void @_ZNK5metal6tensor5shapeEv() #1 {
        \\  ret void
        \\}
        \\define void @_ZZN5metal6tensor4metaEv() #1 {
        \\  ret void
        \\}
        \\define void @.MTL_SIZEAS_stub() #1 {
        \\  ret void
        \\}
        \\
    ;
    const m = try lintShaderAir("demo_clean", "qs_fus__demo_clean", .fast, clean_ir, null);
    try std.testing.expectEqual(@as(usize, 7), m.stdlib_define_count);

    // Mutant: unintended user helper / lambda outlined into AIR.
    const mutant_ir =
        \\define void @qs_fus__demo_clean(ptr addrspace(1) %x) #0 {
        \\  call void @_ZZN8qs_cores7QsaCore3runEvENK3$_0clEf(float 1.0)
        \\  ret void
        \\}
        \\define internal void @_ZZN8qs_cores7QsaCore3runEvENK3$_0clEf(float %v) #1 {
        \\  ret void
        \\}
        \\
    ;
    var diag: AirLintDiagnostic = .{};
    try std.testing.expectError(
        error.UnintendedOutlinedFunction,
        lintShaderAir("demo_clean", "qs_fus__demo_clean", .fast, mutant_ir, &diag),
    );
    try std.testing.expectEqualStrings("_ZZN8qs_cores7QsaCore3runEvENK3$_0clEf", diag.detail());
}

test "turbonax-air-check: #146 served QSA tree/decode kernels are named zero-alloca and fail if missing or spilled" {
    var specs: [REQUIRED_ZERO_ALLOCA_SHADERS.len]ShaderSpec = undefined;
    for (REQUIRED_ZERO_ALLOCA_SHADERS, 0..) |id, i| {
        try std.testing.expectEqual(@as(usize, 0), stackAllocaBudget(id));
        specs[i] = .{
            .id = @constCast(id),
            .fn_name = @constCast(""),
            .msl_file = @constCast(""),
            .math_mode = .mlx_safe,
        };
        const spilled_ir =
            \\define void @qs_fus__qsa_146_probe(ptr addrspace(1) %x) #0 {
            \\  %1 = alloca [16 x float], align 4
            \\  %2 = fadd contract float 1.0, 2.0
            \\  ret void
            \\}
            \\
        ;
        try std.testing.expectError(
            error.StackAllocaBudgetExceeded,
            lintShaderAir(id, "qs_fus__qsa_146_probe", .mlx_safe, spilled_ir, null),
        );
    }
    try verifyRequiredZeroAllocaShaders(&specs);
    try std.testing.expectError(
        error.RequiredZeroAllocaShaderMissing,
        verifyRequiredZeroAllocaShaders(specs[0 .. specs.len - 1]),
    );
}

test "turbonax-air-check: red-first mutant catches unallowlisted stack alloca" {
    // MPP/tensor scaffolding allocas must be ignored even for budget-0 shaders.
    const clean_mpp_ir =
        \\define void @qs_fus__demo_zero_budget(ptr addrspace(1) %x) #0 {
        \\  %1 = alloca i8, i64 %n, align 16
        \\  %2 = alloca %"struct.mpp::tensor_ops::matmul2d_descriptor", align 4
        \\  %3 = alloca %"struct.metal::array", align 4
        \\  %4 = alloca [2 x i32], align 4
        \\  %5 = fadd fast float 1.0, 2.0
        \\  ret void
        \\}
        \\
    ;
    const m = try lintShaderAir("demo_zero_budget", "qs_fus__demo_zero_budget", .fast, clean_mpp_ir, null);
    try std.testing.expectEqual(@as(usize, 0), m.user_alloca_count);

    // Mutant 1: unallowlisted user stack alloca in a default-0 shader fails.
    const mutant_zero_ir =
        \\define void @qs_fus__demo_zero_budget(ptr addrspace(1) %x) #0 {
        \\  %1 = alloca [16 x float], align 4
        \\  %2 = fadd fast float 1.0, 2.0
        \\  ret void
        \\}
        \\
    ;
    var diag: AirLintDiagnostic = .{};
    try std.testing.expectError(
        error.StackAllocaBudgetExceeded,
        lintShaderAir("demo_zero_budget", "qs_fus__demo_zero_budget", .fast, mutant_zero_ir, &diag),
    );
    try std.testing.expectEqual(@as(usize, 1), diag.metrics.user_alloca_count);
    try std.testing.expectEqual(@as(usize, 0), diag.metrics.user_alloca_budget);

    // Pass case for allowlisted shader (`nax_int8_gemv_i8_b256f_m5_bf16`, budget=1): exactly 1 alloca passes.
    const clean_allowlisted_ir =
        \\define void @qs_fus__nax_int8_gemv_i8_b256f_m5_bf16(ptr addrspace(1) %x) #0 {
        \\  %1 = alloca [8 x float], align 4
        \\  %2 = fadd contract float 1.0, 2.0
        \\  ret void
        \\}
        \\
    ;
    const allow_m = try lintShaderAir("nax_int8_gemv_i8_b256f_m5_bf16", "qs_fus__nax_int8_gemv_i8_b256f_m5_bf16", .mlx_safe, clean_allowlisted_ir, null);
    try std.testing.expectEqual(@as(usize, 1), allow_m.user_alloca_count);
    try std.testing.expectEqual(@as(usize, 1), allow_m.user_alloca_budget);

    // Mutant 2: allowlisted shader (`nax_int8_gemv_i8_b256f_m5_bf16`, budget=1) exceeding its exact budget by +1 fails.
    const mutant_over_budget_ir =
        \\define void @qs_fus__nax_int8_gemv_i8_b256f_m5_bf16(ptr addrspace(1) %x) #0 {
        \\  %1 = alloca [8 x float], align 4
        \\  %2 = alloca [8 x float], align 4
        \\  %3 = fadd float 1.0, 2.0
        \\  ret void
        \\}
        \\
    ;
    try std.testing.expectError(
        error.StackAllocaBudgetExceeded,
        lintShaderAir("nax_int8_gemv_i8_b256f_m5_bf16", "qs_fus__nax_int8_gemv_i8_b256f_m5_bf16", .mlx_safe, mutant_over_budget_ir, null),
    );

    // Type-pinned allowlist: prefill router L132 allows `[32 x float]` and refuses `[64 x float]`.
    const clean_pinned_ir =
        \\define void @qs_fus__nax_int8_moe_router_topk_gate_prefill_i8_k2048_e256_k8_bf16(ptr addrspace(1) %x) #0 {
        \\  %1 = alloca [32 x float], align 4
        \\  %2 = fadd contract float 1.0, 2.0
        \\  ret void
        \\}
        \\
    ;
    _ = try lintShaderAir("nax_int8_moe_router_topk_gate_prefill_i8_k2048_e256_k8_bf16", "qs_fus__nax_int8_moe_router_topk_gate_prefill_i8_k2048_e256_k8_bf16", .mlx_safe, clean_pinned_ir, null);
    const bad_pinned_ir =
        \\define void @qs_fus__nax_int8_moe_router_topk_gate_prefill_i8_k2048_e256_k8_bf16(ptr addrspace(1) %x) #0 {
        \\  %1 = alloca [64 x float], align 4
        \\  %2 = fadd contract float 1.0, 2.0
        \\  ret void
        \\}
        \\
    ;
    try std.testing.expectError(
        error.StackAllocaTypeMismatch,
        lintShaderAir("nax_int8_moe_router_topk_gate_prefill_i8_k2048_e256_k8_bf16", "qs_fus__nax_int8_moe_router_topk_gate_prefill_i8_k2048_e256_k8_bf16", .mlx_safe, bad_pinned_ir, &diag),
    );
}

test "turbonax-air-check: red-first mutant catches fast-math leak in precise and mlx_safe shaders" {
    // Clean .mlx_safe shader with `contract` (FMA contraction) and non-fast FP ops must pass.
    const clean_safe_ir =
        \\define void @qs_fus__demo_safe(ptr addrspace(1) %x) #0 {
        \\  %1 = fmul contract float 1.0, 2.0
        \\  %2 = fadd contract float %1, 3.0
        \\  %3 = fcmp ogt float %2, 0.0
        \\  ret void
        \\}
        \\
    ;
    _ = try lintShaderAir("demo_safe", "qs_fus__demo_safe", .mlx_safe, clean_safe_ir, null);
    _ = try lintShaderAir("demo_safe", "qs_fus__demo_safe", .precise, clean_safe_ir, null);

    // Mutant 1: `fadd fast` leaked into `.precise` shader -> fails.
    const mutant_precise_ir =
        \\define void @qs_fus__demo_safe(ptr addrspace(1) %x) #0 {
        \\  %1 = fadd fast float 1.0, 2.0
        \\  ret void
        \\}
        \\
    ;
    try std.testing.expectError(
        error.FastMathLeakInPreciseShader,
        lintShaderAir("demo_safe", "qs_fus__demo_safe", .precise, mutant_precise_ir, null),
    );

    // Mutant 2: `call fast` leaked into `.mlx_safe` shader -> fails.
    const mutant_mlx_safe_ir =
        \\define void @qs_fus__demo_safe(ptr addrspace(1) %x) #0 {
        \\  %1 = tail call fast float @air.fast_exp2.f32(float 1.0)
        \\  ret void
        \\}
        \\
    ;
    try std.testing.expectError(
        error.FastMathLeakInPreciseShader,
        lintShaderAir("demo_safe", "qs_fus__demo_safe", .mlx_safe, mutant_mlx_safe_ir, null),
    );

    // Mutant 3: `.fast` shader missing fast-math flags (`fp_fast == 0 && fp_nonfast > 2`) -> fails.
    const mutant_fast_missing_ir =
        \\define void @qs_fus__demo_fast(ptr addrspace(1) %x) #0 {
        \\  %1 = fadd float 1.0, 2.0
        \\  %2 = fmul float %1, 3.0
        \\  %3 = fsub float %2, 1.0
        \\  ret void
        \\}
        \\
    ;
    try std.testing.expectError(
        error.FastMathMissingInFastShader,
        lintShaderAir("demo_fast", "qs_fus__demo_fast", .fast, mutant_fast_missing_ir, null),
    );

    // Edge case: `.fast` shader with <= 2 non-fast ops and 0 fast ops (e.g. pure NAX matmul) passes.
    const clean_nax_only_ir =
        \\define void @qs_fus__demo_fast(ptr addrspace(1) %x) #0 {
        \\  %1 = fadd float 1.0, 2.0
        \\  ret void
        \\}
        \\
    ;
    _ = try lintShaderAir("demo_fast", "qs_fus__demo_fast", .fast, clean_nax_only_ir, null);
}

test "turbonax-air-check: missing kernel entry fails closed" {
    const ir =
        \\define void @qs_fus__other_kernel(ptr addrspace(1) %x) #0 {
        \\  ret void
        \\}
        \\
    ;
    try std.testing.expectError(
        error.UnintendedOutlinedFunction,
        lintShaderAir("demo", "qs_fus__demo", .fast, ir, null),
    );

    const only_stdlib_ir =
        \\define i64 @_ZN3mpp10tensor_ops4sizeEv() #0 {
        \\  ret i64 0
        \\}
        \\
    ;
    try std.testing.expectError(
        error.MissingFunctionInIr,
        lintShaderAir("demo", "qs_fus__demo", .fast, only_stdlib_ir, null),
    );
}

test "turbonax-air-check: red-first mutant catches scratch cooperative_tensor_get_element_pointer in loops" {
    // Clean case: %ct_hw is passed to run_cooperative via %p0 -> get_element_pointer inside loop is allowed.
    const clean_hw_ir =
        \\define void @qs_fus__demo_nax(i8 addrspace(1)* %x) #0 {
        \\  %ct_hw = alloca i8, i64 %sz, align 4
        \\  call void @__tensorops_impl_matmul2d_op_cooperative_tensor_init(i32 2, i32 32, i32 128, i32 256, i8 0, i8 1, i8 0, i32 0, i8* nonnull %ct_hw)
        \\  %p0 = call i8* @__tensorops_impl_matmul2d_op_cooperative_tensor_get_element_pointer(i32 2, i32 32, i32 128, i32 256, i8 0, i8 1, i8 0, i32 0, i8* nonnull %ct_hw, i16 0)
        \\  call void @__tensorops_impl_matmul2d_op_run_cooperative_dv_i8_dv_i8_i32_v2(i8* %p0)
        \\  br label %loop
        \\loop:
        \\  %i = phi i16 [ 0, %entry ], [ %next, %loop ]
        \\  %pe = call i8* @__tensorops_impl_matmul2d_op_cooperative_tensor_get_element_pointer(i32 2, i32 32, i32 128, i32 256, i8 0, i8 1, i8 0, i32 0, i8* nonnull %ct_hw, i16 %i)
        \\  %next = add i16 %i, 1
        \\  %done = icmp eq i16 %next, 32
        \\  br i1 %done, label %exit, label %loop
        \\exit:
        \\  ret void
        \\}
        \\
    ;
    const ok_m = try lintShaderAir("demo_nax", "qs_fus__demo_nax", .mlx_safe, clean_hw_ir, null);
    try std.testing.expectEqual(@as(usize, 1), ok_m.loop_coop_get_ptr_count);
    try std.testing.expectEqual(@as(usize, 0), ok_m.scratch_coop_loop_get_ptr_count);

    // Mutant 1: %ct_acc is initialized as cooperative_tensor<float> and indexed in a loop,
    // NEVER passed to run_cooperative / load / store -> fails closed with ScratchCoopTensorInLoop.
    const mutant_scratch_ir =
        \\define void @qs_fus__demo_nax(i8 addrspace(1)* %x) #0 {
        \\  %ct_acc = alloca i8, i64 %sz, align 4
        \\  call void @__tensorops_impl_matmul2d_op_cooperative_tensor_init(i32 2, i32 32, i32 128, i32 256, i8 0, i8 1, i8 0, i32 0, i8* nonnull %ct_acc)
        \\  br label %loop
        \\loop:
        \\  %i = phi i16 [ 0, %entry ], [ %next, %loop ]
        \\  %pa = call i8* @__tensorops_impl_matmul2d_op_cooperative_tensor_get_element_pointer(i32 2, i32 32, i32 128, i32 256, i8 0, i8 1, i8 0, i32 0, i8* nonnull %ct_acc, i16 %i)
        \\  %pb = call i8* @__tensorops_impl_matmul2d_op_cooperative_tensor_get_element_pointer(i32 2, i32 32, i32 128, i32 256, i8 0, i8 1, i8 0, i32 0, i8* nonnull %ct_acc, i16 %i)
        \\  %next = add i16 %i, 1
        \\  %done = icmp eq i16 %next, 32
        \\  br i1 %done, label %exit, label %loop
        \\exit:
        \\  ret void
        \\}
        \\
    ;
    var diag: AirLintDiagnostic = .{};
    try std.testing.expectError(
        error.ScratchCoopTensorInLoop,
        lintShaderAir("demo_nax", "qs_fus__demo_nax", .mlx_safe, mutant_scratch_ir, &diag),
    );
    try std.testing.expectEqual(@as(usize, 2), diag.metrics.scratch_coop_loop_get_ptr_count);
    try std.testing.expectEqualStrings("%ct_acc", diag.detail());

    // Mutant 2: no shader has an allowlist, including the dense_int8 shaders that once carried the
    // pattern: one scratch access in a loop fails.
    const former_pin_ir =
        \\define void @qs_fus__dense_i8_narrow_16x64_sg4_bf16(i8 addrspace(1)* %x) #0 {
        \\  %ct_acc = alloca i8, i64 %sz, align 4
        \\  call void @__tensorops_impl_matmul2d_op_cooperative_tensor_init(i32 2, i32 16, i32 64, i32 256, i8 0, i8 1, i8 0, i32 0, i8* nonnull %ct_acc)
        \\  br label %loop
        \\loop:
        \\  %p1 = call i8* @__tensorops_impl_matmul2d_op_cooperative_tensor_get_element_pointer(i32 2, i32 16, i32 64, i32 256, i8 0, i8 1, i8 0, i32 0, i8* nonnull %ct_acc, i16 0)
        \\  br label %loop
        \\}
        \\
    ;
    try std.testing.expectError(
        error.ScratchCoopTensorInLoop,
        lintShaderAir("dense_i8_narrow_16x64_sg4_bf16", "qs_fus__dense_i8_narrow_16x64_sg4_bf16", .mlx_safe, former_pin_ir, null),
    );
}

test "turbonax-air-check: high-unroll cooperative_tensor matmul2d::run_cooperative does not overflow ptr tracking" {
    const allocator = std.testing.allocator;
    var buf: std.ArrayList(u8) = .empty;
    defer buf.deinit(allocator);

    try buf.appendSlice(allocator, "define void @qs_fus__demo_unrolled_nax(i8 addrspace(1)* %x) #0 {\n");
    try buf.appendSlice(allocator, "  call void @__tensorops_impl_matmul2d_op_cooperative_tensor_init(i32 0, i32 16, i32 32, i32 16, i8 0, i8 1, i8 1, i32 1, i8* nonnull %ct_a)\n");
    try buf.appendSlice(allocator, "  call void @__tensorops_impl_matmul2d_op_cooperative_tensor_init(i32 1, i32 16, i32 32, i32 16, i8 0, i8 1, i8 1, i32 1, i8* nonnull %ct_b)\n");
    try buf.appendSlice(allocator, "  call void @__tensorops_impl_matmul2d_op_cooperative_tensor_init(i32 2, i32 16, i32 32, i32 16, i8 0, i8 1, i8 1, i32 1, i8* nonnull %ct_c)\n");
    try buf.appendSlice(allocator, "  br label %loop\nloop:\n");
    // Emit >300 element pointer lookups before the `-1` whole-tensor operands fed to run_cooperative.
    for (0..320) |i| {
        try buf.print(
            allocator,
            "  %e{d} = call i8* @__tensorops_impl_matmul2d_op_cooperative_tensor_get_element_pointer(i32 0, i32 16, i32 32, i32 16, i8 0, i8 1, i8 1, i32 1, i8* nonnull %ct_a, i16 {d})\n",
            .{ i, i % 8 },
        );
    }
    try buf.appendSlice(allocator, "  %pa = call i8* @__tensorops_impl_matmul2d_op_cooperative_tensor_get_element_pointer(i32 0, i32 16, i32 32, i32 16, i8 0, i8 1, i8 1, i32 1, i8* nonnull %ct_a, i16 -1)\n");
    try buf.appendSlice(allocator, "  %pb = call i8* @__tensorops_impl_matmul2d_op_cooperative_tensor_get_element_pointer(i32 1, i32 16, i32 32, i32 16, i8 0, i8 1, i8 1, i32 1, i8* nonnull %ct_b, i16 -1)\n");
    try buf.appendSlice(allocator, "  %pc = call i8* @__tensorops_impl_matmul2d_op_cooperative_tensor_get_element_pointer(i32 2, i32 16, i32 32, i32 16, i8 0, i8 1, i8 1, i32 1, i8* nonnull %ct_c, i16 -1)\n");
    try buf.appendSlice(allocator, "  call void @__tensorops_impl_matmul2d_op_run_cooperative_b16_b16_f32_v2(i8* %pa, i8* %pb, i8* %pc)\n");
    try buf.appendSlice(allocator, "  br label %loop\n}\n");

    const ok_m = try lintShaderAir("demo_unrolled_nax", "qs_fus__demo_unrolled_nax", .mlx_safe, buf.items, null);
    try std.testing.expectEqual(@as(usize, 0), ok_m.scratch_coop_loop_get_ptr_count);

    // Adding an unused scratch cooperative_tensor in the same high-unroll loop must still fail closed.
    var bad: std.ArrayList(u8) = .empty;
    defer bad.deinit(allocator);
    try bad.appendSlice(allocator, "define void @qs_fus__demo_unrolled_nax(i8 addrspace(1)* %x) #0 {\n");
    try bad.appendSlice(allocator, "  call void @__tensorops_impl_matmul2d_op_cooperative_tensor_init(i32 0, i32 16, i32 32, i32 16, i8 0, i8 1, i8 1, i32 1, i8* nonnull %ct_a)\n");
    try bad.appendSlice(allocator, "  call void @__tensorops_impl_matmul2d_op_cooperative_tensor_init(i32 2, i32 16, i32 32, i32 16, i8 0, i8 1, i8 1, i32 1, i8* nonnull %ct_scratch)\n");
    try bad.appendSlice(allocator, "  br label %loop\nloop:\n");
    for (0..300) |i| {
        try bad.print(
            allocator,
            "  %e{d} = call i8* @__tensorops_impl_matmul2d_op_cooperative_tensor_get_element_pointer(i32 0, i32 16, i32 32, i32 16, i8 0, i8 1, i8 1, i32 1, i8* nonnull %ct_a, i16 {d})\n",
            .{ i, i % 8 },
        );
    }
    try bad.appendSlice(allocator, "  %ps = call i8* @__tensorops_impl_matmul2d_op_cooperative_tensor_get_element_pointer(i32 2, i32 16, i32 32, i32 16, i8 0, i8 1, i8 1, i32 1, i8* nonnull %ct_scratch, i16 0)\n");
    try bad.appendSlice(allocator, "  %pa = call i8* @__tensorops_impl_matmul2d_op_cooperative_tensor_get_element_pointer(i32 0, i32 16, i32 32, i32 16, i8 0, i8 1, i8 1, i32 1, i8* nonnull %ct_a, i16 -1)\n");
    try bad.appendSlice(allocator, "  call void @__tensorops_impl_matmul2d_op_run_cooperative_b16_b16_f32_v2(i8* %pa)\n");
    try bad.appendSlice(allocator, "  br label %loop\n}\n");

    var diag: AirLintDiagnostic = .{};
    try std.testing.expectError(
        error.ScratchCoopTensorInLoop,
        lintShaderAir("demo_unrolled_nax", "qs_fus__demo_unrolled_nax", .mlx_safe, bad.items, &diag),
    );
    try std.testing.expectEqualStrings("%ct_scratch", diag.detail());
}

test "turbonax-air-check: cooperative_tensor analysis fails closed on MAX_CTS, MAX_BBS, and MAX_HW_TOKENS overflow" {
    const allocator = std.testing.allocator;

    // Control: the same scratch tensor inside a small function is rejected as ScratchCoopTensorInLoop.
    {
        const ctrl_ir =
            \\define void @qs_fus__demo_cap_ctrl(i8 addrspace(1)* %x) #0 {
            \\  call void @__tensorops_impl_matmul2d_op_cooperative_tensor_init(i32 2, i32 16, i32 32, i32 16, i8 0, i8 1, i8 1, i32 1, i8* nonnull %ct_scratch)
            \\  br label %loop
            \\loop:
            \\  %ps = call i8* @__tensorops_impl_matmul2d_op_cooperative_tensor_get_element_pointer(i32 2, i32 16, i32 32, i32 16, i8 0, i8 1, i8 1, i32 1, i8* nonnull %ct_scratch, i16 0)
            \\  br label %loop
            \\}
            \\
        ;
        try std.testing.expectError(
            error.ScratchCoopTensorInLoop,
            lintShaderAir("demo_cap_ctrl", "qs_fus__demo_cap_ctrl", .mlx_safe, ctrl_ir, null),
        );
    }

    // 1. 513th cooperative_tensor (> MAX_CTS = 512) with an in-loop scratch access must fail closed.
    {
        var ir: std.ArrayList(u8) = .empty;
        defer ir.deinit(allocator);
        try ir.appendSlice(allocator, "define void @qs_fus__demo_ct_cap(i8 addrspace(1)* %x) #0 {\n");
        for (0..513) |i| {
            try ir.print(
                allocator,
                "  call void @__tensorops_impl_matmul2d_op_cooperative_tensor_init(i32 2, i32 16, i32 32, i32 16, i8 0, i8 1, i8 1, i32 1, i8* nonnull %ct_{d})\n",
                .{i},
            );
        }
        try ir.appendSlice(allocator, "  br label %loop\nloop:\n");
        try ir.appendSlice(allocator, "  %ps = call i8* @__tensorops_impl_matmul2d_op_cooperative_tensor_get_element_pointer(i32 2, i32 16, i32 32, i32 16, i8 0, i8 1, i8 1, i32 1, i8* nonnull %ct_512, i16 0)\n");
        try ir.appendSlice(allocator, "  br label %loop\n}\n");

        var diag: AirLintDiagnostic = .{};
        try std.testing.expectError(
            error.CoopTensorAnalysisCapacityExceeded,
            lintShaderAir("demo_ct_cap", "qs_fus__demo_ct_cap", .mlx_safe, ir.items, &diag),
        );
        try std.testing.expectEqualStrings("MAX_CTS", diag.detail());
    }

    // 2. Loop placed after 2048 basic blocks (> MAX_BBS = 2048) with a scratch tensor must fail closed.
    {
        var ir: std.ArrayList(u8) = .empty;
        defer ir.deinit(allocator);
        try ir.appendSlice(allocator, "define void @qs_fus__demo_bb_cap(i8 addrspace(1)* %x) #0 {\n");
        try ir.appendSlice(allocator, "  call void @__tensorops_impl_matmul2d_op_cooperative_tensor_init(i32 2, i32 16, i32 32, i32 16, i8 0, i8 1, i8 1, i32 1, i8* nonnull %ct_scratch)\n");
        try ir.appendSlice(allocator, "  br label %bb0\n");
        for (0..2048) |i| {
            try ir.print(allocator, "bb{d}:\n  br label %bb{d}\n", .{ i, i + 1 });
        }
        try ir.appendSlice(allocator, "bb2048:\n");
        try ir.appendSlice(allocator, "  %ps = call i8* @__tensorops_impl_matmul2d_op_cooperative_tensor_get_element_pointer(i32 2, i32 16, i32 32, i32 16, i8 0, i8 1, i8 1, i32 1, i8* nonnull %ct_scratch, i16 0)\n");
        try ir.appendSlice(allocator, "  br label %bb2048\n}\n");

        var diag: AirLintDiagnostic = .{};
        try std.testing.expectError(
            error.CoopTensorAnalysisCapacityExceeded,
            lintShaderAir("demo_bb_cap", "qs_fus__demo_bb_cap", .mlx_safe, ir.items, &diag),
        );
        try std.testing.expectEqualStrings("MAX_BBS", diag.detail());
    }

    // 3. > MAX_HW_TOKENS (2048) distinct SSA operands on run_cooperative lines must fail closed.
    {
        var ir: std.ArrayList(u8) = .empty;
        defer ir.deinit(allocator);
        try ir.appendSlice(allocator, "define void @qs_fus__demo_hw_cap(i8 addrspace(1)* %x) #0 {\n");
        try ir.appendSlice(allocator, "  call void @__tensorops_impl_matmul2d_op_cooperative_tensor_init(i32 2, i32 16, i32 32, i32 16, i8 0, i8 1, i8 1, i32 1, i8* nonnull %ct_0)\n");
        for (0..2049) |i| {
            try ir.print(
                allocator,
                "  call void @__tensorops_impl_matmul2d_op_run_cooperative_b16_b16_f32_v2(i8* %hw_{d})\n",
                .{i},
            );
        }
        try ir.appendSlice(allocator, "  ret void\n}\n");

        var diag: AirLintDiagnostic = .{};
        try std.testing.expectError(
            error.CoopTensorAnalysisCapacityExceeded,
            lintShaderAir("demo_hw_cap", "qs_fus__demo_hw_cap", .mlx_safe, ir.items, &diag),
        );
        try std.testing.expectEqualStrings("MAX_HW_TOKENS", diag.detail());
    }
}

test "turbonax-air-check: allows Metal function_constant air.static_init stub and rejects non-static-init _GLOBAL__sub_I_" {
    const ok_fc_ir =
        \\define void @qs_fus__demo_fc(i8 addrspace(1)* %x) #0 {
        \\  ret void
        \\}
        \\define internal void @_GLOBAL__sub_I_demo_fc_metal.metal() #3 section "air.static_init" {
        \\  ret void
        \\}
        \\
    ;
    const m = try lintShaderAir("demo_fc", "qs_fus__demo_fc", .mlx_safe, ok_fc_ir, null);
    try std.testing.expectEqual(@as(usize, 1), m.stdlib_define_count);

    const bad_outlined_ir =
        \\define void @qs_fus__demo_fc(i8 addrspace(1)* %x) #0 {
        \\  ret void
        \\}
        \\define internal void @_GLOBAL__sub_I_demo_fc_metal.metal() #3 {
        \\  ret void
        \\}
        \\
    ;
    try std.testing.expectError(
        error.UnintendedOutlinedFunction,
        lintShaderAir("demo_fc", "qs_fus__demo_fc", .mlx_safe, bad_outlined_ir, null),
    );
}

test {
    _ = fn_const_check;
}

test "turbonax-air-check: NONFINITE_ALLOWLIST is sorted, unique, and enforces red-first lint" {
    for (1..NONFINITE_ALLOWLIST.len) |i| {
        try std.testing.expect(std.mem.order(u8, NONFINITE_ALLOWLIST[i - 1].rel_path, NONFINITE_ALLOWLIST[i].rel_path) == .lt);
        try std.testing.expect(NONFINITE_ALLOWLIST[i].max_calls > 0);
        try std.testing.expect(NONFINITE_ALLOWLIST[i].reason.len > 0);
    }

    const a = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const io = std.testing.io;

    try tmp.dir.createDirPath(io, "demo/kernels");
    try tmp.dir.writeFile(io, .{
        .sub_path = "demo/kernels/clean.qkh.hpp",
        .data = "float f(float a, float b) { return qs_max_nan_f32(a, b); }\n",
    });

    const tmp_path = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(tmp_path);

    const cwd = std.Io.Dir.cwd();
    const empty_allow = [_]nonfinite_lint.AllowlistEntry{};
    const ok_sum = try runNonFiniteSourceLint(a, io, cwd, tmp_path, &empty_allow, true, true);
    try std.testing.expectEqual(@as(usize, 1), ok_sum.files_scanned);
    try std.testing.expectEqual(@as(usize, 0), ok_sum.total_allowlisted_calls);

    // Unallowlisted raw metal::max fails closed.
    try tmp.dir.writeFile(io, .{
        .sub_path = "demo/kernels/bad.qkh.hpp",
        .data = "float f(float a, float b) { return metal::max(a, b); }\n",
    });
    try std.testing.expectError(
        error.ForbiddenNonfiniteUnsafeCall,
        runNonFiniteSourceLint(a, io, cwd, tmp_path, &empty_allow, true, true),
    );

    // Exact allowlist passes; exceeded allowlist fails; stale allowlist (higher max_calls or missing file) fails.
    const exact_allow = [_]nonfinite_lint.AllowlistEntry{
        .{ .rel_path = "groups/demo/kernels/bad.qkh.hpp", .max_calls = 1, .reason = "unit test" },
    };
    const exact_sum = try runNonFiniteSourceLint(a, io, cwd, tmp_path, &exact_allow, true, true);
    try std.testing.expectEqual(@as(usize, 1), exact_sum.total_allowlisted_calls);

    const stale_high = [_]nonfinite_lint.AllowlistEntry{
        .{ .rel_path = "groups/demo/kernels/bad.qkh.hpp", .max_calls = 2, .reason = "unit test" },
    };
    try std.testing.expectError(
        error.StaleNonfiniteAllowlist,
        runNonFiniteSourceLint(a, io, cwd, tmp_path, &stale_high, true, true),
    );

    const stale_missing = [_]nonfinite_lint.AllowlistEntry{
        .{ .rel_path = "groups/demo/kernels/bad.qkh.hpp", .max_calls = 1, .reason = "unit test" },
        .{ .rel_path = "groups/demo/kernels/deleted.qkh.hpp", .max_calls = 1, .reason = "unit test" },
    };
    try std.testing.expectError(
        error.StaleNonfiniteAllowlist,
        runNonFiniteSourceLint(a, io, cwd, tmp_path, &stale_missing, true, true),
    );
}

test "turbonax-air-check: refuses hand-written qs_is_nonfinite_f32 in QsSplitAttnRule producers" {
    const a = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const io = std.testing.io;

    try tmp.dir.createDirPath(io, "common/kernels");
    try tmp.dir.createDirPath(io, "qsa/kernels");
    try tmp.dir.writeFile(io, .{
        .sub_path = "common/kernels/split_attn_nonfinite.qkh.hpp",
        .data = "bool ok(float x) { return !qs_is_nonfinite_f32(x); }\n",
    });
    try tmp.dir.writeFile(io, .{
        .sub_path = "qsa/kernels/clean_producer.qkh.hpp",
        .data =
        \\#include "common/split_attn_nonfinite.qkh.hpp"
        \\// comment mentioning qs_is_nonfinite_f32(x) is ignored
        \\auto ml = QsSplitAttnRule::canonical_ml_simd(r, vis, fn);
        \\
        ,
    });

    const tmp_path = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(tmp_path);
    const cwd = std.Io.Dir.cwd();
    const empty_allow = [_]nonfinite_lint.AllowlistEntry{};

    const clean_sum = try runNonFiniteSourceLint(a, io, cwd, tmp_path, &empty_allow, true, true);
    try std.testing.expectEqual(@as(usize, 2), clean_sum.files_scanned);

    // Negative check: planting a hand-written qs_is_nonfinite_f32 query scan in a producer must fail closed.
    try tmp.dir.writeFile(io, .{
        .sub_path = "qsa/kernels/planted_producer.qkh.hpp",
        .data =
        \\#include "common/split_attn_nonfinite.qkh.hpp"
        \\bool q_nf = qs_is_nonfinite_f32(qf.lo.x);
        \\
        ,
    });
    try std.testing.expectError(
        error.HandWrittenSplitAttnNonfiniteCheck,
        runNonFiniteSourceLint(a, io, cwd, tmp_path, &empty_allow, true, true),
    );
}

const DECODE_SCALE_SHIFT_HDR_BEGIN = "#ifndef TNX_HINT4V2_HALFBITS_DECODE_QKH_HPP";
const DECODE_SCALE_SHIFT_HDR_END = "#endif // TNX_HINT4V2_HALFBITS_DECODE_QKH_HPP";
const DECODE_SCALE_SHIFT_CALLS_4B = [_][]const u8{
    "decode8_scale_shift(",
    "decode16_scale_shift(",
    "decode8_scale_shift_bf16_u4(",
};
const DECODE_SCALE_SHIFT_CALLS_PLANE = [_][]const u8{
    "decode16_canonical(",
    "decode32_bf16_u4(",
};
const DECODE_SCALE_SHIFT_CALLS_RAW = [_][]const u8{
    "decode8_scale_shift_raw(",
    "decode16_raw(",
    "unpack16_i8(",
};

fn sliceContainsAny(haystack: []const u8, needles: []const []const u8) bool {
    for (needles) |needle| {
        if (std.mem.indexOf(u8, haystack, needle) != null) return true;
    }
    return false;
}

fn mslCallsOutsideHeader(msl: []const u8, needles: []const []const u8) bool {
    if (std.mem.indexOf(u8, msl, DECODE_SCALE_SHIFT_HDR_BEGIN)) |hdr_start| {
        if (std.mem.indexOfPos(u8, msl, hdr_start, DECODE_SCALE_SHIFT_HDR_END)) |hdr_end| {
            const after = hdr_end + DECODE_SCALE_SHIFT_HDR_END.len;
            return sliceContainsAny(msl[0..hdr_start], needles) or
                sliceContainsAny(msl[after..], needles);
        }
    }
    return sliceContainsAny(msl, needles);
}

const CANONICAL_PLANE_HOOK_TAGS = [_][]const u8{
    "Hint3v2",
    "Hint5v2S16D16Cold",
    "Hint6v2S16D16Cold",
    "Hint5v2S16D16Hot",
    "Hint6v2S16D16Hot",
    "Hint4v2GemvWeightLoader",
    "Hint5v2GemvWeightLoader",
    "Hint6v2GemvWeightLoader",
    "Q2Top32RerankBlkHint4v2",
    "Q2Top32RerankBlkHint5v2",
    "Q2Top32RerankBlkHint6v2",
    "MoeHint4v2S16D16SharedDecoder",
    "MoeHint5v2S16D16SharedDecoder",
    "MoeHint6v2S16D16SharedDecoder",
};

/// True when the generated `namespace qs_gen__` binding block instantiates an active
/// Hint3v2 / Hint4v2 / Hint5v2 / Hint6v2 hook whose canonical `+0.0f` decode helper is referenced.
fn mslActiveCanonicalDecode(msl: []const u8, calls_4b: bool, calls_plane: bool) bool {
    const gen_idx = std.mem.indexOf(u8, msl, "namespace qs_gen__") orelse return false;
    const tail = msl[gen_idx..];
    if (calls_4b and std.mem.indexOf(u8, tail, "Hint4v2") != null) return true;
    if (calls_plane and sliceContainsAny(tail, &CANONICAL_PLANE_HOOK_TAGS)) return true;
    return false;
}

// ---------------------------------------------------------------------------
// Phase 1b: Permanent Base-8bdc9f06 Byte-for-Byte AIR Identity Proofs (34 Pipelines)
// ---------------------------------------------------------------------------
// Every pre-existing pipeline across the 10 expert cores reused for HINT5/HINT6 must compile to
// byte-for-byte identical normalized LLVM AIR (function body + attributes + referenced module
// globals / constant LUTs + `!air.function_constants` + `!air.compile_options`) against its pinned
// base-8bdc9f06 generated `.metal` reference (`tools/air_refs/base_8bdc9f06_*.metal.inc`, SHA-256
// verified before compilation) AND catch live core, constant-LUT, and function-constant mutants.
//
// Exact base-reference capture receipt (`base = 8bdc9f067a177fa551872da5641c785de1a89dbd`):
//   1. Checkout `8bdc9f067a177fa551872da5641c785de1a89dbd` and run
//      `zig build -Dprecompile-metal=false` (materializing `turbonax_fusion_generated` `.metal`
//      files under `.zig-cache/o/*/turbonax_fusion_generated/`).
//   2. Split each of the 34 pre-existing expert `*_metal.metal` files at its common prelude into
//      `tools/air_refs/base_8bdc9f06_prefix_{0,1}.metal.inc` + `base_8bdc9f06_<id>.metal.inc`
//      such that `sha256(prefix + ref_body) == expected_full_sha256` matches the exact generated
//      `.metal` file from `8bdc9f06` byte for byte.

const BASE_8BDC9F06_PREFIXES = [2][]const u8{
    @embedFile("air_refs/base_8bdc9f06_prefix_0.metal.inc"),
    @embedFile("air_refs/base_8bdc9f06_prefix_1.metal.inc"),
};

const BaseAirIdentityProof = struct {
    id: []const u8,
    prefix_idx: u1,
    math_mode: MathMode,
    ref_body: []const u8,
    expected_full_sha256: [64]u8,
    mut_needle: []const u8,
    mut_replacement: []const u8,
};

const MUT_HOT_S1_N = "bfloat(src[0]), bfloat(src[1])";
const MUT_HOT_S1_R = "bfloat(src[0] + 1.0f), bfloat(src[1])";
const MUT_HOT_S2_N = "bfloat(src[0] * sc), bfloat(src[1] * sc)";
const MUT_HOT_S2_R = "bfloat(src[0] * sc + 1.0f), bfloat(src[1] * sc)";
const MUT_COLD_S1_N = "Y[y0] = bfloat(t00);";
const MUT_COLD_S1_R = "Y[y0] = bfloat(t00 + 1.0f);";
const MUT_COLD_S2_N = "bfloat(o0), bfloat(o1)";
const MUT_COLD_S2_R = "bfloat(o0 + 1.0f), bfloat(o1)";
const MUT_UNPACK_N = "const uint ms_bsh = (lane & 3u) << 3u;";
const MUT_UNPACK_R = "const uint ms_bsh = ((lane & 3u) << 3u) ^ 1u;";
const MUT_COOP_S1_DIR_N = "bfloat(qs_coop_s1_silu_exact(gv) * acc_u[i])";
const MUT_COOP_S1_DIR_R = "bfloat(qs_coop_s1_silu_exact(gv) * acc_u[i] + 1.0f)";
const MUT_COOP_S1_H4_N = "qs_coop_s1_silu_exact(gv) * (ACC_U)[i]";
const MUT_COOP_S1_H4_R = "qs_coop_s1_silu_exact(gv) * (ACC_U)[i] + 1.0f";
const MUT_COOP_S2_N = "int(metal::rint(v0 * 4194304.0f))";
const MUT_COOP_S2_R = "int(metal::rint(v0 * 4194304.0f)) + 1";
const MUT_COOP_S2_H4_N = "int(metal::rint(vh0 * 4194304.0f))";
const MUT_COOP_S2_H4_R = "int(metal::rint(vh0 * 4194304.0f)) + 1";
const MUT_UNIFIED_S1_N = "float acc_g = 0.0f;";
const MUT_UNIFIED_S1_R = "float acc_g = 1.0f;";
const MUT_UNIFIED_S1_OQ4E_N = "float rg0 = 0.0f, rg1 = 0.0f, ru0 = 0.0f, ru1 = 0.0f;";
const MUT_UNIFIED_S1_OQ4E_R = "float rg0 = 1.0f, rg1 = 0.0f, ru0 = 0.0f, ru1 = 0.0f;";
const MUT_UNIFIED_S2_N = "float acc = 0.0f;";
const MUT_UNIFIED_S2_R = "float acc = 1.0f;";
const MUT_UNIFIED_S2_H4_N = "bfloat(metal::fma(float(bfloat(sh_tot)), sg_w, total));";
const MUT_UNIFIED_S2_H4_R = "bfloat(metal::fma(float(bfloat(sh_tot)), sg_w, total + 1.0f));";
const MUT_UNIFIED_S2_OQ4E_N = "out[out_row + lane] = bfloat(float(acc) + float(sh));";
const MUT_UNIFIED_S2_OQ4E_R = "out[out_row + lane] = bfloat(float(acc) + float(sh) + 1.0f);";
const MUT_UNIFIED_MID_N = "a0.x, a0.y, a0.z, a0.w,";
const MUT_UNIFIED_MID_R = "a0.x + 1.0f, a0.y, a0.z, a0.w,";
const MUT_GEMV_N = "const int n_tg = (int)QS_BLOCK_IDX_X() * (int)BN;";
const MUT_GEMV_R = "const int n_tg = (int)QS_BLOCK_IDX_X() * (int)BN + 1;";
const MUT_Q2_QUANT_N = "const half qs_h = half((span > 0.0f) ? (span / 3.0f) : 0.0f);";
const MUT_Q2_QUANT_R = "const half qs_h = half((span > 0.0f) ? (span / 4.0f) : 0.0f);";
const MUT_Q2_RERANK_N = "const float4 w0 = float4(float(c0.x), float(c0.y), float(c0.z), float(c0.w));";
const MUT_Q2_RERANK_R = "const float4 w0 = float4(float(c0.x) + 1.0f, float(c0.y), float(c0.z), float(c0.w));";
const MUT_F5B_S15_N = "acc[ml] = fma(d, qs_f, fma(sx, qb_f, acc[ml]));";
const MUT_F5B_S15_R = "acc[ml] = fma(d, qs_f, fma(sx, qb_f, acc[ml])) + 1.0f;";
const MUT_HC_L1_N = "down_part[(((m_idx << 2u) + s_idx) << 8u) + n] = val;";
const MUT_HC_L1_R = "down_part[(((m_idx << 2u) + s_idx) << 8u) + n] = val + 1.0f;";
const MUT_HC_L1_Q8_N = "pp[idx] = val;";
const MUT_HC_L1_Q8_R = "pp[idx] = val + 1.0f;";
const MUT_HC_L2_N = "mixed[(m_row << 11u) + j] = val;";
const MUT_HC_L2_R = "mixed[(m_row << 11u) + j] = bfloat(float(val) + 1.0f);";

const HINT_EXPERT_BASE_8BDC9F06_PROOFS = [_]BaseAirIdentityProof{
    .{ .id = "nax_int8_hint4l_moe_hot_s1_ws_bf16", .prefix_idx = 1, .math_mode = .mlx_safe, .ref_body = @embedFile("air_refs/base_8bdc9f06_nax_int8_hint4l_moe_hot_s1_ws_bf16.metal.inc"), .expected_full_sha256 = "9b887ac9a9de4360ff51a7e7047072608a2f071e7dda86bcc5a6bd7632d93a22".*, .mut_needle = MUT_HOT_S1_N, .mut_replacement = MUT_HOT_S1_R },
    .{ .id = "nax_int8_hint4l_moe_hot_s2_ws_bf16", .prefix_idx = 1, .math_mode = .mlx_safe, .ref_body = @embedFile("air_refs/base_8bdc9f06_nax_int8_hint4l_moe_hot_s2_ws_bf16.metal.inc"), .expected_full_sha256 = "a4cfb047d82ccfd22685ba05bb66d6c26e37ddeaf07eb39ef4708fff5ac20b35".*, .mut_needle = MUT_HOT_S2_N, .mut_replacement = MUT_HOT_S2_R },
    .{ .id = "nax_int8_hint4l_moe_s1_sorted_out_cold_bf16", .prefix_idx = 1, .math_mode = .mlx_safe, .ref_body = @embedFile("air_refs/base_8bdc9f06_nax_int8_hint4l_moe_s1_sorted_out_cold_bf16.metal.inc"), .expected_full_sha256 = "5cf2d6661df03402cc33d6bcc715a377882015c9feddc91ab5918898f7f9afcc".*, .mut_needle = MUT_COLD_S1_N, .mut_replacement = MUT_COLD_S1_R },
    .{ .id = "nax_int8_hint4l_moe_s2_reuse2_sorted_io_cold_bf16", .prefix_idx = 1, .math_mode = .mlx_safe, .ref_body = @embedFile("air_refs/base_8bdc9f06_nax_int8_hint4l_moe_s2_reuse2_sorted_io_cold_bf16.metal.inc"), .expected_full_sha256 = "9c931b87e3ebecdca8db801ee37efb57fe6a9087c37e05579271fd107288b9bf".*, .mut_needle = MUT_COLD_S2_N, .mut_replacement = MUT_COLD_S2_R },
    .{ .id = "nax_int8_hint4v2_s16d16_moe_hot_s1_ws_bf16", .prefix_idx = 1, .math_mode = .mlx_safe, .ref_body = @embedFile("air_refs/base_8bdc9f06_nax_int8_hint4v2_s16d16_moe_hot_s1_ws_bf16.metal.inc"), .expected_full_sha256 = "6633775d357344c0d9986747d9711f3c98a834aed0ba6d779301cbed8d19d547".*, .mut_needle = MUT_HOT_S1_N, .mut_replacement = MUT_HOT_S1_R },
    .{ .id = "nax_int8_hint4v2_s16d16_moe_hot_s2_ws_bf16", .prefix_idx = 1, .math_mode = .mlx_safe, .ref_body = @embedFile("air_refs/base_8bdc9f06_nax_int8_hint4v2_s16d16_moe_hot_s2_ws_bf16.metal.inc"), .expected_full_sha256 = "0d69a81d36f0ced5e88020f38fd74baea4575bad796c5a2f953c6d4c976f13be".*, .mut_needle = MUT_HOT_S2_N, .mut_replacement = MUT_HOT_S2_R },
    .{ .id = "nax_int8_hint4v2_s16d16_moe_s1_sorted_out_cold_bf16", .prefix_idx = 1, .math_mode = .mlx_safe, .ref_body = @embedFile("air_refs/base_8bdc9f06_nax_int8_hint4v2_s16d16_moe_s1_sorted_out_cold_bf16.metal.inc"), .expected_full_sha256 = "940e8be6d8aefb72e2d97c4bca47e2a0262325dcdee54ee98d8c2cebecff1abc".*, .mut_needle = MUT_COLD_S1_N, .mut_replacement = MUT_COLD_S1_R },
    .{ .id = "nax_int8_hint4v2_s16d16_moe_s2_reuse2_sorted_io_cold_bf16", .prefix_idx = 1, .math_mode = .mlx_safe, .ref_body = @embedFile("air_refs/base_8bdc9f06_nax_int8_hint4v2_s16d16_moe_s2_reuse2_sorted_io_cold_bf16.metal.inc"), .expected_full_sha256 = "f902343b78d70b92446f4891c115e14eab3fbd030252f5b2ae6a369a40c0f266".*, .mut_needle = MUT_COLD_S2_N, .mut_replacement = MUT_COLD_S2_R },
    .{ .id = "nax_int8_hint4v2_s16d16_unpack_g16_i8", .prefix_idx = 0, .math_mode = .mlx_safe, .ref_body = @embedFile("air_refs/base_8bdc9f06_nax_int8_hint4v2_s16d16_unpack_g16_i8.metal.inc"), .expected_full_sha256 = "3462b8a5e7375f10297509b5b7398ff8a7658eb80f3c43271a876248de6912cf".*, .mut_needle = MUT_UNPACK_N, .mut_replacement = MUT_UNPACK_R },
    .{ .id = "nax_int8_moe_coop_stage1_direct_b256_bf16", .prefix_idx = 0, .math_mode = .mlx_safe, .ref_body = @embedFile("air_refs/base_8bdc9f06_nax_int8_moe_coop_stage1_direct_b256_bf16.metal.inc"), .expected_full_sha256 = "eb7408919db05a26fc5b0795b8fd52e9756e86985607a241b5a8c06f68e2d2e9".*, .mut_needle = MUT_COOP_S1_DIR_N, .mut_replacement = MUT_COOP_S1_DIR_R },
    .{ .id = "nax_int8_moe_coop_stage1_direct_b256_splitw_bf16", .prefix_idx = 0, .math_mode = .mlx_safe, .ref_body = @embedFile("air_refs/base_8bdc9f06_nax_int8_moe_coop_stage1_direct_b256_splitw_bf16.metal.inc"), .expected_full_sha256 = "50ffa0a4a6a33d307568bca740f81f3a59fccc0c50ba859f9e301b1c75652413".*, .mut_needle = MUT_COOP_S1_DIR_N, .mut_replacement = MUT_COOP_S1_DIR_R },
    .{ .id = "nax_int8_moe_coop_stage1_hint4l_ko32_f2_b256_bf16", .prefix_idx = 0, .math_mode = .mlx_safe, .ref_body = @embedFile("air_refs/base_8bdc9f06_nax_int8_moe_coop_stage1_hint4l_ko32_f2_b256_bf16.metal.inc"), .expected_full_sha256 = "722fc357526b77c2200b9e1d3650d1ddd4c0d897ac65b9253ea3ff69c8a291e5".*, .mut_needle = MUT_COOP_S1_H4_N, .mut_replacement = MUT_COOP_S1_H4_R },
    .{ .id = "nax_int8_moe_coop_stage1_hint4l_ko64_f1_b256_bf16", .prefix_idx = 0, .math_mode = .mlx_safe, .ref_body = @embedFile("air_refs/base_8bdc9f06_nax_int8_moe_coop_stage1_hint4l_ko64_f1_b256_bf16.metal.inc"), .expected_full_sha256 = "04355962e5e29f8b85471d96c561c514220d32ae3f198815b837b1635f710315".*, .mut_needle = MUT_COOP_S1_H4_N, .mut_replacement = MUT_COOP_S1_H4_R },
    .{ .id = "nax_int8_moe_coop_stage1_hint4v2_s16d16_ko32_f2_b256_bf16", .prefix_idx = 0, .math_mode = .mlx_safe, .ref_body = @embedFile("air_refs/base_8bdc9f06_nax_int8_moe_coop_stage1_hint4v2_s16d16_ko32_f2_b256_bf16.metal.inc"), .expected_full_sha256 = "9b2b057ee2b2165b678c4bcb0d80f351ca46067bfb93037886573c9815eb48da".*, .mut_needle = MUT_COOP_S1_H4_N, .mut_replacement = MUT_COOP_S1_H4_R },
    .{ .id = "nax_int8_moe_coop_stage1_hint4v2_s16d16_ko64_f1_b256_bf16", .prefix_idx = 0, .math_mode = .mlx_safe, .ref_body = @embedFile("air_refs/base_8bdc9f06_nax_int8_moe_coop_stage1_hint4v2_s16d16_ko64_f1_b256_bf16.metal.inc"), .expected_full_sha256 = "4b5a9b5e5a9ec65f9a7b6f71a54b36859c019018059ee15080e33b77e0bc67f0".*, .mut_needle = MUT_COOP_S1_H4_N, .mut_replacement = MUT_COOP_S1_H4_R },
    .{ .id = "nax_int8_moe_coop_stage2_det5_rc_b256_bm32", .prefix_idx = 0, .math_mode = .mlx_safe, .ref_body = @embedFile("air_refs/base_8bdc9f06_nax_int8_moe_coop_stage2_det5_rc_b256_bm32.metal.inc"), .expected_full_sha256 = "5b5e555243d7662404842c23eca8165a54f0becb44b86590d9aab2b6165bf83d".*, .mut_needle = MUT_COOP_S2_N, .mut_replacement = MUT_COOP_S2_R },
    .{ .id = "nax_int8_moe_coop_stage2_det5_rc_b256_bm64", .prefix_idx = 0, .math_mode = .mlx_safe, .ref_body = @embedFile("air_refs/base_8bdc9f06_nax_int8_moe_coop_stage2_det5_rc_b256_bm64.metal.inc"), .expected_full_sha256 = "ddb9a48f6c193db31ffe2ae9c0940ef78a1f2d8f3b153c666016fbb798d00487".*, .mut_needle = MUT_COOP_S2_N, .mut_replacement = MUT_COOP_S2_R },
    .{ .id = "nax_int8_moe_coop_stage2_det5_rc_b256_hint4l_bm32", .prefix_idx = 0, .math_mode = .mlx_safe, .ref_body = @embedFile("air_refs/base_8bdc9f06_nax_int8_moe_coop_stage2_det5_rc_b256_hint4l_bm32.metal.inc"), .expected_full_sha256 = "e54e9d6d8a6c460b4148e04141de0fa8f39d3625fea808b07a21b05de79aebab".*, .mut_needle = MUT_COOP_S2_H4_N, .mut_replacement = MUT_COOP_S2_H4_R },
    .{ .id = "nax_int8_moe_coop_stage2_det5_rc_b256_hint4l_bm64", .prefix_idx = 0, .math_mode = .mlx_safe, .ref_body = @embedFile("air_refs/base_8bdc9f06_nax_int8_moe_coop_stage2_det5_rc_b256_hint4l_bm64.metal.inc"), .expected_full_sha256 = "634e35674a0e69f6d0a859b1b5d9b78bb39fefec91e00920eac73c60aca99461".*, .mut_needle = MUT_COOP_S2_H4_N, .mut_replacement = MUT_COOP_S2_H4_R },
    .{ .id = "nax_int8_moe_coop_stage2_det5_rc_b256_hint4v2_s16d16_bm32", .prefix_idx = 0, .math_mode = .mlx_safe, .ref_body = @embedFile("air_refs/base_8bdc9f06_nax_int8_moe_coop_stage2_det5_rc_b256_hint4v2_s16d16_bm32.metal.inc"), .expected_full_sha256 = "b16b317b614c26e6c02b44415f736bf6a8ea178a40ff0ca5d02e39ba894fd6d2".*, .mut_needle = MUT_COOP_S2_H4_N, .mut_replacement = MUT_COOP_S2_H4_R },
    .{ .id = "nax_int8_moe_coop_stage2_det5_rc_b256_hint4v2_s16d16_bm64", .prefix_idx = 0, .math_mode = .mlx_safe, .ref_body = @embedFile("air_refs/base_8bdc9f06_nax_int8_moe_coop_stage2_det5_rc_b256_hint4v2_s16d16_bm64.metal.inc"), .expected_full_sha256 = "c9f2308dd1bcbed78b757dc3fb13a7e3487c0609b92179069411b019791ddd72".*, .mut_needle = MUT_COOP_S2_H4_N, .mut_replacement = MUT_COOP_S2_H4_R },
    .{ .id = "nax_int8_moe_unified_decode_s1_hint4l_bf16", .prefix_idx = 0, .math_mode = .mlx_safe, .ref_body = @embedFile("air_refs/base_8bdc9f06_nax_int8_moe_unified_decode_s1_hint4l_bf16.metal.inc"), .expected_full_sha256 = "20f947a94c17a8e422c1383dead3e437e6774bec0021f9d25a578fc660cfb824".*, .mut_needle = MUT_UNIFIED_S1_N, .mut_replacement = MUT_UNIFIED_S1_R },
    .{ .id = "nax_int8_moe_unified_decode_s1_hint4v2_s16d16_bf16", .prefix_idx = 0, .math_mode = .mlx_safe, .ref_body = @embedFile("air_refs/base_8bdc9f06_nax_int8_moe_unified_decode_s1_hint4v2_s16d16_bf16.metal.inc"), .expected_full_sha256 = "8925a1f06596231ef20c6c1379513451068c6858314e43fa0b13d16cbce235b3".*, .mut_needle = MUT_UNIFIED_S1_N, .mut_replacement = MUT_UNIFIED_S1_R },
    .{ .id = "nax_int8_moe_unified_decode_s1_hint8_bf16", .prefix_idx = 0, .math_mode = .mlx_safe, .ref_body = @embedFile("air_refs/base_8bdc9f06_nax_int8_moe_unified_decode_s1_hint8_bf16.metal.inc"), .expected_full_sha256 = "d82eab02744ebe4d817e823b5f8214848200ecc4c2613fe53b9236fd769e8f5b".*, .mut_needle = MUT_UNIFIED_S1_N, .mut_replacement = MUT_UNIFIED_S1_R },
    .{ .id = "nax_int8_moe_unified_decode_s1_oq4e_bf16", .prefix_idx = 0, .math_mode = .mlx_safe, .ref_body = @embedFile("air_refs/base_8bdc9f06_nax_int8_moe_unified_decode_s1_oq4e_bf16.metal.inc"), .expected_full_sha256 = "c233894073568936448b40741e5c73782310c971af3a9cb2e533f20166a9c545".*, .mut_needle = MUT_UNIFIED_S1_OQ4E_N, .mut_replacement = MUT_UNIFIED_S1_OQ4E_R },
    .{ .id = "nax_int8_moe_unified_decode_s1_router_hint4l_bf16", .prefix_idx = 0, .math_mode = .mlx_safe, .ref_body = @embedFile("air_refs/base_8bdc9f06_nax_int8_moe_unified_decode_s1_router_hint4l_bf16.metal.inc"), .expected_full_sha256 = "14e013dab51fd841c8a17dabaabf8624d7618b60d37fc8dd993119f1a8b8709f".*, .mut_needle = MUT_UNIFIED_S1_N, .mut_replacement = MUT_UNIFIED_S1_R },
    .{ .id = "nax_int8_moe_unified_decode_s1_router_hint4v2_s16d16_bf16", .prefix_idx = 0, .math_mode = .mlx_safe, .ref_body = @embedFile("air_refs/base_8bdc9f06_nax_int8_moe_unified_decode_s1_router_hint4v2_s16d16_bf16.metal.inc"), .expected_full_sha256 = "a37f81c5250ba3871fb2166ee4a92546f51a05692200fd706ac5769b6c55a264".*, .mut_needle = MUT_UNIFIED_S1_N, .mut_replacement = MUT_UNIFIED_S1_R },
    .{ .id = "nax_int8_moe_unified_decode_s1_router_hint8_bf16", .prefix_idx = 0, .math_mode = .mlx_safe, .ref_body = @embedFile("air_refs/base_8bdc9f06_nax_int8_moe_unified_decode_s1_router_hint8_bf16.metal.inc"), .expected_full_sha256 = "3c458526939870f1d7d0887f70f40d57470a60296930bd7ea931e2c3c7bd5c99".*, .mut_needle = MUT_UNIFIED_S1_N, .mut_replacement = MUT_UNIFIED_S1_R },
    .{ .id = "nax_int8_moe_unified_decode_s1_router_oq4e_bf16", .prefix_idx = 0, .math_mode = .mlx_safe, .ref_body = @embedFile("air_refs/base_8bdc9f06_nax_int8_moe_unified_decode_s1_router_oq4e_bf16.metal.inc"), .expected_full_sha256 = "b2e7d7736b934c08e5a05645e692cebf311e543146c5887fc45de7e6f6e8a5e2".*, .mut_needle = MUT_UNIFIED_S1_OQ4E_N, .mut_replacement = MUT_UNIFIED_S1_OQ4E_R },
    .{ .id = "nax_int8_moe_unified_decode_s2_hint4l_bf16", .prefix_idx = 0, .math_mode = .mlx_safe, .ref_body = @embedFile("air_refs/base_8bdc9f06_nax_int8_moe_unified_decode_s2_hint4l_bf16.metal.inc"), .expected_full_sha256 = "bccb8d2efd69e570ad363cf4948d71e4e21bcc89cf80f19d98088e4bfc3fbe28".*, .mut_needle = MUT_UNIFIED_S2_H4_N, .mut_replacement = MUT_UNIFIED_S2_H4_R },
    .{ .id = "nax_int8_moe_unified_decode_s2_hint4v2_s16d16_bf16", .prefix_idx = 0, .math_mode = .mlx_safe, .ref_body = @embedFile("air_refs/base_8bdc9f06_nax_int8_moe_unified_decode_s2_hint4v2_s16d16_bf16.metal.inc"), .expected_full_sha256 = "d650442c5df35ac92d43e685ab35fc7e994c728e424750f8aad81be886d5da1c".*, .mut_needle = MUT_UNIFIED_S2_H4_N, .mut_replacement = MUT_UNIFIED_S2_H4_R },
    .{ .id = "nax_int8_moe_unified_decode_s2_hint8_bf16", .prefix_idx = 0, .math_mode = .mlx_safe, .ref_body = @embedFile("air_refs/base_8bdc9f06_nax_int8_moe_unified_decode_s2_hint8_bf16.metal.inc"), .expected_full_sha256 = "603236f61ee6f3ef3990a2a2bbbb0c4ef45d0031f4645209f7d11d9171c50ea0".*, .mut_needle = MUT_UNIFIED_S2_N, .mut_replacement = MUT_UNIFIED_S2_R },
    .{ .id = "nax_int8_moe_unified_decode_s2_oq4e_bf16", .prefix_idx = 0, .math_mode = .mlx_safe, .ref_body = @embedFile("air_refs/base_8bdc9f06_nax_int8_moe_unified_decode_s2_oq4e_bf16.metal.inc"), .expected_full_sha256 = "cdba1880d964c6dc7c72b8c47086a96680f464004e136e505005d5f16b999d95".*, .mut_needle = MUT_UNIFIED_S2_OQ4E_N, .mut_replacement = MUT_UNIFIED_S2_OQ4E_R },
    .{ .id = "nax_int8_moe_unified_mid_fwht256_bf16", .prefix_idx = 0, .math_mode = .mlx_safe, .ref_body = @embedFile("air_refs/base_8bdc9f06_nax_int8_moe_unified_mid_fwht256_bf16.metal.inc"), .expected_full_sha256 = "b3dff60cc31a30be48a159316f4ea1c06f02554168844e72ac5a3ffab7e6efce".*, .mut_needle = MUT_UNIFIED_MID_N, .mut_replacement = MUT_UNIFIED_MID_R },
    // Pinned HINT5v2 & HINT6v2 expert pipelines from #310 (`9b7f0490fe4c8c210e0f0d1beb02113c41efd5fe`),
    // captured via the same `zig build -Dprecompile-metal=false` + prefix split receipt:
    .{ .id = "nax_int8_hint5v2_s16d16_moe_hot_s1_ws_bf16", .prefix_idx = 1, .math_mode = .mlx_safe, .ref_body = @embedFile("air_refs/base_9b7f0490_nax_int8_hint5v2_s16d16_moe_hot_s1_ws_bf16.metal.inc"), .expected_full_sha256 = "bfbc0ce379f829b905f3308e5730cbe7d1ef36a089eb050e5c78abd342bd710d".*, .mut_needle = MUT_HOT_S1_N, .mut_replacement = MUT_HOT_S1_R },
    .{ .id = "nax_int8_hint5v2_s16d16_moe_hot_s2_ws_bf16", .prefix_idx = 1, .math_mode = .mlx_safe, .ref_body = @embedFile("air_refs/base_9b7f0490_nax_int8_hint5v2_s16d16_moe_hot_s2_ws_bf16.metal.inc"), .expected_full_sha256 = "faf11d9c6e060fe0832f80d08b7249b1befb2eb75dd38bc6612a8add047e0ab4".*, .mut_needle = MUT_HOT_S2_N, .mut_replacement = MUT_HOT_S2_R },
    .{ .id = "nax_int8_hint5v2_s16d16_moe_s1_sorted_out_cold_bf16", .prefix_idx = 1, .math_mode = .mlx_safe, .ref_body = @embedFile("air_refs/base_9b7f0490_nax_int8_hint5v2_s16d16_moe_s1_sorted_out_cold_bf16.metal.inc"), .expected_full_sha256 = "8d5980304c2c7f97d6c365aa922705d1d847268092538c13de24def698ca5d8e".*, .mut_needle = MUT_COLD_S1_N, .mut_replacement = MUT_COLD_S1_R },
    .{ .id = "nax_int8_hint5v2_s16d16_moe_s2_reuse2_sorted_io_cold_bf16", .prefix_idx = 1, .math_mode = .mlx_safe, .ref_body = @embedFile("air_refs/base_9b7f0490_nax_int8_hint5v2_s16d16_moe_s2_reuse2_sorted_io_cold_bf16.metal.inc"), .expected_full_sha256 = "ccde7cf83937433f01f414533e62b86390bf86535d96a67669af56a1318e17d2".*, .mut_needle = MUT_COLD_S2_N, .mut_replacement = MUT_COLD_S2_R },
    .{ .id = "nax_int8_hint5v2_s16d16_unpack_g16_i8", .prefix_idx = 0, .math_mode = .mlx_safe, .ref_body = @embedFile("air_refs/base_9b7f0490_nax_int8_hint5v2_s16d16_unpack_g16_i8.metal.inc"), .expected_full_sha256 = "c5bcd620c7e959c617910e3ca1cab26d71a301c61748a15d114115db05b9cce8".*, .mut_needle = MUT_UNPACK_N, .mut_replacement = MUT_UNPACK_R },
    .{ .id = "nax_int8_hint6v2_s16d16_moe_hot_s1_ws_bf16", .prefix_idx = 1, .math_mode = .mlx_safe, .ref_body = @embedFile("air_refs/base_9b7f0490_nax_int8_hint6v2_s16d16_moe_hot_s1_ws_bf16.metal.inc"), .expected_full_sha256 = "5df76c7dec071573f1e26490a05b0635aa5407c8f25167bbb01d7ea77e23c2c7".*, .mut_needle = MUT_HOT_S1_N, .mut_replacement = MUT_HOT_S1_R },
    .{ .id = "nax_int8_hint6v2_s16d16_moe_hot_s2_ws_bf16", .prefix_idx = 1, .math_mode = .mlx_safe, .ref_body = @embedFile("air_refs/base_9b7f0490_nax_int8_hint6v2_s16d16_moe_hot_s2_ws_bf16.metal.inc"), .expected_full_sha256 = "fbbb795efddba1054ce7f6c72b2550458dab40237d22b55dba57ca3718cb8cb9".*, .mut_needle = MUT_HOT_S2_N, .mut_replacement = MUT_HOT_S2_R },
    .{ .id = "nax_int8_hint6v2_s16d16_moe_s1_sorted_out_cold_bf16", .prefix_idx = 1, .math_mode = .mlx_safe, .ref_body = @embedFile("air_refs/base_9b7f0490_nax_int8_hint6v2_s16d16_moe_s1_sorted_out_cold_bf16.metal.inc"), .expected_full_sha256 = "ccaeb4e78ec5017c65de6adffccab284117bc2cfb6060290d17e8a729b99ce64".*, .mut_needle = MUT_COLD_S1_N, .mut_replacement = MUT_COLD_S1_R },
    .{ .id = "nax_int8_hint6v2_s16d16_moe_s2_reuse2_sorted_io_cold_bf16", .prefix_idx = 1, .math_mode = .mlx_safe, .ref_body = @embedFile("air_refs/base_9b7f0490_nax_int8_hint6v2_s16d16_moe_s2_reuse2_sorted_io_cold_bf16.metal.inc"), .expected_full_sha256 = "bf8ec7c5f6d08e3fa2e7b8e33d07880fbcc7a2446a37d3cc01ecf404a1350825".*, .mut_needle = MUT_COLD_S2_N, .mut_replacement = MUT_COLD_S2_R },
    .{ .id = "nax_int8_hint6v2_s16d16_unpack_g16_i8", .prefix_idx = 0, .math_mode = .mlx_safe, .ref_body = @embedFile("air_refs/base_9b7f0490_nax_int8_hint6v2_s16d16_unpack_g16_i8.metal.inc"), .expected_full_sha256 = "54aa95cb6c0aae7bf93f37aa29306406c7f9d591ee3a37cb5fccbd6112993c62".*, .mut_needle = MUT_UNPACK_N, .mut_replacement = MUT_UNPACK_R },
    .{ .id = "nax_int8_moe_coop_stage1_hint5v2_s16d16_ko32_f2_b256_bf16", .prefix_idx = 0, .math_mode = .mlx_safe, .ref_body = @embedFile("air_refs/base_9b7f0490_nax_int8_moe_coop_stage1_hint5v2_s16d16_ko32_f2_b256_bf16.metal.inc"), .expected_full_sha256 = "ffd36114ea1c248fb59fb92d316daba5fab143407c459d3b43234c2c0d1b1c2b".*, .mut_needle = MUT_COOP_S1_H4_N, .mut_replacement = MUT_COOP_S1_H4_R },
    .{ .id = "nax_int8_moe_coop_stage1_hint5v2_s16d16_ko64_f1_b256_bf16", .prefix_idx = 0, .math_mode = .mlx_safe, .ref_body = @embedFile("air_refs/base_9b7f0490_nax_int8_moe_coop_stage1_hint5v2_s16d16_ko64_f1_b256_bf16.metal.inc"), .expected_full_sha256 = "ca8dcd1e6a68258af9d8bc1417ae3bd423abbeab23acf5bda06be921c72dddb3".*, .mut_needle = MUT_COOP_S1_H4_N, .mut_replacement = MUT_COOP_S1_H4_R },
    .{ .id = "nax_int8_moe_coop_stage1_hint6v2_s16d16_ko32_f2_b256_bf16", .prefix_idx = 0, .math_mode = .mlx_safe, .ref_body = @embedFile("air_refs/base_9b7f0490_nax_int8_moe_coop_stage1_hint6v2_s16d16_ko32_f2_b256_bf16.metal.inc"), .expected_full_sha256 = "39e1208268dbaee5073c83e0400b9be248c2d3c6f9e235d9a8fa3eef315607ad".*, .mut_needle = MUT_COOP_S1_H4_N, .mut_replacement = MUT_COOP_S1_H4_R },
    .{ .id = "nax_int8_moe_coop_stage1_hint6v2_s16d16_ko64_f1_b256_bf16", .prefix_idx = 0, .math_mode = .mlx_safe, .ref_body = @embedFile("air_refs/base_9b7f0490_nax_int8_moe_coop_stage1_hint6v2_s16d16_ko64_f1_b256_bf16.metal.inc"), .expected_full_sha256 = "be6165e5705e7c85559f9823009b21831a0192359bcf0957959c7bb5e20c8601".*, .mut_needle = MUT_COOP_S1_H4_N, .mut_replacement = MUT_COOP_S1_H4_R },
    .{ .id = "nax_int8_moe_coop_stage2_det5_rc_b256_hint5v2_s16d16_bm32", .prefix_idx = 0, .math_mode = .mlx_safe, .ref_body = @embedFile("air_refs/base_9b7f0490_nax_int8_moe_coop_stage2_det5_rc_b256_hint5v2_s16d16_bm32.metal.inc"), .expected_full_sha256 = "bf750e46b31b09ff42a322ed5a354baebeb42ac17a4f67096f2a9f8b04e6189e".*, .mut_needle = MUT_COOP_S2_H4_N, .mut_replacement = MUT_COOP_S2_H4_R },
    .{ .id = "nax_int8_moe_coop_stage2_det5_rc_b256_hint5v2_s16d16_bm64", .prefix_idx = 0, .math_mode = .mlx_safe, .ref_body = @embedFile("air_refs/base_9b7f0490_nax_int8_moe_coop_stage2_det5_rc_b256_hint5v2_s16d16_bm64.metal.inc"), .expected_full_sha256 = "ea7245de0faf4801e0897892600385af95afa2004ae5d45de6e2c40416a6826c".*, .mut_needle = MUT_COOP_S2_H4_N, .mut_replacement = MUT_COOP_S2_H4_R },
    .{ .id = "nax_int8_moe_coop_stage2_det5_rc_b256_hint6v2_s16d16_bm32", .prefix_idx = 0, .math_mode = .mlx_safe, .ref_body = @embedFile("air_refs/base_9b7f0490_nax_int8_moe_coop_stage2_det5_rc_b256_hint6v2_s16d16_bm32.metal.inc"), .expected_full_sha256 = "2f9e874a2e699921642d200e2a91f28d6cc5e8bf82cafb99b4c08f43297cc093".*, .mut_needle = MUT_COOP_S2_H4_N, .mut_replacement = MUT_COOP_S2_H4_R },
    .{ .id = "nax_int8_moe_coop_stage2_det5_rc_b256_hint6v2_s16d16_bm64", .prefix_idx = 0, .math_mode = .mlx_safe, .ref_body = @embedFile("air_refs/base_9b7f0490_nax_int8_moe_coop_stage2_det5_rc_b256_hint6v2_s16d16_bm64.metal.inc"), .expected_full_sha256 = "f47e59d4e2ff1852d431fbc4589437d63f2cd6004527d526ffb52b45850cb811".*, .mut_needle = MUT_COOP_S2_H4_N, .mut_replacement = MUT_COOP_S2_H4_R },
    .{ .id = "nax_int8_moe_unified_decode_s1_hint5v2_s16d16_bf16", .prefix_idx = 0, .math_mode = .mlx_safe, .ref_body = @embedFile("air_refs/base_9b7f0490_nax_int8_moe_unified_decode_s1_hint5v2_s16d16_bf16.metal.inc"), .expected_full_sha256 = "54698deffd4528b3ffff9067e2c4cf24e4b42470eabc9acca69ac7eb0cb59410".*, .mut_needle = MUT_UNIFIED_S1_N, .mut_replacement = MUT_UNIFIED_S1_R },
    .{ .id = "nax_int8_moe_unified_decode_s1_hint6v2_s16d16_bf16", .prefix_idx = 0, .math_mode = .mlx_safe, .ref_body = @embedFile("air_refs/base_9b7f0490_nax_int8_moe_unified_decode_s1_hint6v2_s16d16_bf16.metal.inc"), .expected_full_sha256 = "0a766797811a1b2d225d180a253c8441b36faef38c99a2c25b306107ddef3f6c".*, .mut_needle = MUT_UNIFIED_S1_N, .mut_replacement = MUT_UNIFIED_S1_R },
    .{ .id = "nax_int8_moe_unified_decode_s1_router_hint5v2_s16d16_bf16", .prefix_idx = 0, .math_mode = .mlx_safe, .ref_body = @embedFile("air_refs/base_9b7f0490_nax_int8_moe_unified_decode_s1_router_hint5v2_s16d16_bf16.metal.inc"), .expected_full_sha256 = "c0ab2f8a9354cdb05612bbb60badeab7bc24a7519bfe75ed3b58e68773de1460".*, .mut_needle = MUT_UNIFIED_S1_N, .mut_replacement = MUT_UNIFIED_S1_R },
    .{ .id = "nax_int8_moe_unified_decode_s1_router_hint6v2_s16d16_bf16", .prefix_idx = 0, .math_mode = .mlx_safe, .ref_body = @embedFile("air_refs/base_9b7f0490_nax_int8_moe_unified_decode_s1_router_hint6v2_s16d16_bf16.metal.inc"), .expected_full_sha256 = "5ef15b60f9c2c6547cac8255fa5e69324d4a0a92f8a45bc9de5f800f9f77e810".*, .mut_needle = MUT_UNIFIED_S1_N, .mut_replacement = MUT_UNIFIED_S1_R },
    .{ .id = "nax_int8_moe_unified_decode_s2_hint5v2_s16d16_bf16", .prefix_idx = 0, .math_mode = .mlx_safe, .ref_body = @embedFile("air_refs/base_9b7f0490_nax_int8_moe_unified_decode_s2_hint5v2_s16d16_bf16.metal.inc"), .expected_full_sha256 = "b45414fb5dc4769bf570ab562b268091f04fd0271cf74b4bb5f67d08e01b983b".*, .mut_needle = MUT_UNIFIED_S2_H4_N, .mut_replacement = MUT_UNIFIED_S2_H4_R },
    .{ .id = "nax_int8_moe_unified_decode_s2_hint6v2_s16d16_bf16", .prefix_idx = 0, .math_mode = .mlx_safe, .ref_body = @embedFile("air_refs/base_9b7f0490_nax_int8_moe_unified_decode_s2_hint6v2_s16d16_bf16.metal.inc"), .expected_full_sha256 = "64f4ca542eb56ac61c720399c3d28717caeb709a28b68e289ce9779501030d6e".*, .mut_needle = MUT_UNIFIED_S2_H4_N, .mut_replacement = MUT_UNIFIED_S2_H4_R },
};

fn verifyRefSha256(prefix: []const u8, body: []const u8, expected_hex: [64]u8) !void {
    var hasher = std.crypto.hash.sha2.Sha256.init(.{});
    hasher.update(prefix);
    hasher.update(body);
    var digest: [32]u8 = undefined;
    hasher.final(&digest);
    const got_hex = std.fmt.bytesToHex(digest, .lower);
    if (!std.mem.eql(u8, &got_hex, &expected_hex)) return error.AirRefShaMismatch;
}

const BaseAirProofCtx = struct {
    allocator: std.mem.Allocator,
    io: std.Io,
    cwd: std.Io.Dir,
    tc: MetalToolchain,
    gen_dir: []const u8,
    work_dir: []const u8,
    label: []const u8,
    tmp_prefix: []const u8,
    proofs: []const BaseAirIdentityProof,
    outcomes: []?anyerror,
    next_idx: std.atomic.Value(usize),
};

fn baseAirProofWorker(ctx: *BaseAirProofCtx) void {
    while (true) {
        const idx = ctx.next_idx.fetchAdd(1, .monotonic);
        if (idx >= ctx.proofs.len) break;
        const entry = ctx.proofs[idx];
        ctx.outcomes[idx] = runOneBaseAirProof(
            ctx.allocator,
            ctx.io,
            ctx.cwd,
            ctx.tc,
            ctx.gen_dir,
            ctx.work_dir,
            ctx.label,
            ctx.tmp_prefix,
            idx,
            entry,
        ) catch |err| err;
    }
}

fn runOneBaseAirProof(
    allocator: std.mem.Allocator,
    io: std.Io,
    cwd: std.Io.Dir,
    tc: MetalToolchain,
    gen_dir: []const u8,
    work_dir: []const u8,
    label: []const u8,
    tmp_prefix: []const u8,
    idx: usize,
    entry: BaseAirIdentityProof,
) !?anyerror {
    const prefix = BASE_8BDC9F06_PREFIXES[entry.prefix_idx];
    try verifyRefSha256(prefix, entry.ref_body, entry.expected_full_sha256);

    const ref_src = try std.mem.concat(allocator, u8, &.{ prefix, entry.ref_body });
    defer allocator.free(ref_src);

    const cur_file = try std.fmt.allocPrint(allocator, "{s}_metal.metal", .{entry.id});
    defer allocator.free(cur_file);
    const cur_path = try std.fs.path.join(allocator, &.{ gen_dir, cur_file });
    defer allocator.free(cur_path);

    const cur_src = try cwd.readFileAlloc(io, cur_path, allocator, .limited(MAX_SRC_BYTES));
    defer allocator.free(cur_src);

    if (std.mem.indexOf(u8, cur_src, entry.mut_needle) == null) {
        std.debug.print("[turbonax-air-check] FAIL ({s} {s}): missing mutant anchor '{s}'\n", .{ label, entry.id, entry.mut_needle });
        return error.MissingMutantAnchor;
    }
    const mut_src = try std.mem.replaceOwned(u8, allocator, cur_src, entry.mut_needle, entry.mut_replacement);
    defer allocator.free(mut_src);

    const ref_name = try std.fmt.allocPrint(allocator, "{s}_{d}_ref.metal", .{ tmp_prefix, idx });
    defer allocator.free(ref_name);
    const mut_name = try std.fmt.allocPrint(allocator, "{s}_{d}_mut.metal", .{ tmp_prefix, idx });
    defer allocator.free(mut_name);
    const ref_path = try std.fs.path.join(allocator, &.{ work_dir, ref_name });
    defer allocator.free(ref_path);
    const mut_path = try std.fs.path.join(allocator, &.{ work_dir, mut_name });
    defer allocator.free(mut_path);

    try cwd.writeFile(io, .{ .sub_path = ref_path, .data = ref_src });
    try cwd.writeFile(io, .{ .sub_path = mut_path, .data = mut_src });

    var out_ref = try compileMetal4TextAirStdout(allocator, io, tc, ref_path, entry.math_mode, true, false, false);
    defer out_ref.deinit(allocator);
    var out_cur = try compileMetal4TextAirStdout(allocator, io, tc, cur_path, entry.math_mode, true, false, false);
    defer out_cur.deinit(allocator);
    var out_mut = try compileMetal4TextAirStdout(allocator, io, tc, mut_path, entry.math_mode, true, false, false);
    defer out_mut.deinit(allocator);

    const fn_name = try std.fmt.allocPrint(allocator, "qs_fus__{s}", .{entry.id});
    defer allocator.free(fn_name);

    const norm_ref = try extractNormalizedKernelModuleIr(allocator, out_ref.stdout, fn_name);
    defer allocator.free(norm_ref);
    const norm_cur = try extractNormalizedKernelModuleIr(allocator, out_cur.stdout, fn_name);
    defer allocator.free(norm_cur);
    const norm_mut = try extractNormalizedKernelModuleIr(allocator, out_mut.stdout, fn_name);
    defer allocator.free(norm_mut);

    if (!std.mem.eql(u8, norm_ref, norm_cur)) {
        std.debug.print(
            "[turbonax-air-check] FAIL ({s} {s}): normalized LLVM AIR drifted vs pinned reference (ref={d} B, cur={d} B)\n",
            .{ label, entry.id, norm_ref.len, norm_cur.len },
        );
        return error.DagOverheadDetected;
    }
    try checkMutantDiffers(entry.id, norm_cur, norm_mut);
    return null;
}

fn runBaseAirProofSuite(
    allocator: std.mem.Allocator,
    io: std.Io,
    cwd: std.Io.Dir,
    tc: MetalToolchain,
    gen_dir: []const u8,
    work_dir: []const u8,
    label: []const u8,
    tmp_prefix: []const u8,
    proofs: []const BaseAirIdentityProof,
) !struct { num_workers: usize, elapsed_ms: f64 } {
    const t0 = std.Io.Clock.awake.now(io);
    const outcomes = try allocator.alloc(?anyerror, proofs.len);
    defer allocator.free(outcomes);
    @memset(outcomes, null);

    const cpu_count = std.Thread.getCpuCount() catch MAX_WORKERS;
    const num_workers = @min(MAX_WORKERS, @max(@as(usize, 1), @min(proofs.len, cpu_count)));

    var ctx: BaseAirProofCtx = .{
        .allocator = allocator,
        .io = io,
        .cwd = cwd,
        .tc = tc,
        .gen_dir = gen_dir,
        .work_dir = work_dir,
        .label = label,
        .tmp_prefix = tmp_prefix,
        .proofs = proofs,
        .outcomes = outcomes,
        .next_idx = std.atomic.Value(usize).init(0),
    };

    var threads: [MAX_WORKERS]?std.Thread = @splat(null);
    var spawned: usize = 0;
    for (0..num_workers) |w| {
        threads[w] = std.Thread.spawn(.{}, baseAirProofWorker, .{&ctx}) catch {
            if (w == 0) {
                baseAirProofWorker(&ctx);
                break;
            }
            break;
        };
        spawned += 1;
    }
    for (threads[0..spawned]) |maybe_t| {
        if (maybe_t) |t| t.join();
    }

    const t1 = std.Io.Clock.awake.now(io);
    const elapsed_ms: f64 = @as(f64, @floatFromInt(t0.durationTo(t1).toNanoseconds())) / 1_000_000.0;

    var failed: usize = 0;
    var first_err: ?anyerror = null;
    for (proofs, outcomes) |entry, err_opt| {
        if (err_opt) |err| {
            failed += 1;
            if (first_err == null) first_err = err;
            std.debug.print("[turbonax-air-check] FAIL ({s} {s}): {s}\n", .{ label, entry.id, @errorName(err) });
        }
    }
    if (failed > 0) return first_err.?;
    return .{ .num_workers = num_workers, .elapsed_ms = elapsed_ms };
}

fn runBase8bdc9f06AirProofs(
    allocator: std.mem.Allocator,
    io: std.Io,
    cwd: std.Io.Dir,
    tc: MetalToolchain,
    gen_dir: []const u8,
    work_dir: []const u8,
) !void {
    const stats = try runBaseAirProofSuite(
        allocator,
        io,
        cwd,
        tc,
        gen_dir,
        work_dir,
        "base-8bdc9f06",
        "air_base8bdc",
        &HINT_EXPERT_BASE_8BDC9F06_PROOFS,
    );

    // Live module-level mutant proofs on `nax_int8_moe_unified_decode_s1_hint4l_bf16`:
    // 1. Constant LUT global mutation (`TNX_MOEU_HINT4_LUT_G16_F32` first entry `-36.0f` -> `-37.0f`)
    // 2. Function-constant index mutation (`tnx_fc_moeu_s1_k` `function_constant(0)` -> `function_constant(99)`)
    {
        const s1_id = "nax_int8_moe_unified_decode_s1_hint4l_bf16";
        const s1_fn = "qs_fus__nax_int8_moe_unified_decode_s1_hint4l_bf16";
        const cur_path = try std.fs.path.join(allocator, &.{ gen_dir, s1_id ++ "_metal.metal" });
        defer allocator.free(cur_path);
        const cur_src = try cwd.readFileAlloc(io, cur_path, allocator, .limited(MAX_SRC_BYTES));
        defer allocator.free(cur_src);

        var out_cur = try compileMetal4TextAirStdout(allocator, io, tc, cur_path, .mlx_safe, true, false, false);
        defer out_cur.deinit(allocator);
        const norm_cur = try extractNormalizedKernelModuleIr(allocator, out_cur.stdout, s1_fn);
        defer allocator.free(norm_cur);

        const lut_needle = "TNX_MOEU_HINT4_LUT_G16_F32[256] = {\n  -36.0f,";
        const lut_repl = "TNX_MOEU_HINT4_LUT_G16_F32[256] = {\n  -37.0f,";
        if (std.mem.indexOf(u8, cur_src, lut_needle) == null) return error.MissingMutantAnchor;
        const lut_mut_src = try std.mem.replaceOwned(u8, allocator, cur_src, lut_needle, lut_repl);
        defer allocator.free(lut_mut_src);
        const lut_mut_path = try std.fs.path.join(allocator, &.{ work_dir, "air_base8bdc_lut_mut.metal" });
        defer allocator.free(lut_mut_path);
        try cwd.writeFile(io, .{ .sub_path = lut_mut_path, .data = lut_mut_src });
        var out_lut = try compileMetal4TextAirStdout(allocator, io, tc, lut_mut_path, .mlx_safe, true, false, false);
        defer out_lut.deinit(allocator);
        const norm_lut = try extractNormalizedKernelModuleIr(allocator, out_lut.stdout, s1_fn);
        defer allocator.free(norm_lut);
        try checkMutantDiffers("base-8bdc9f06-lut-global-mutant", norm_cur, norm_lut);

        const fc_needle = "tnx_fc_moeu_s1_k       [[function_constant(0)]]";
        const fc_repl = "tnx_fc_moeu_s1_k       [[function_constant(99)]]";
        if (std.mem.indexOf(u8, cur_src, fc_needle) == null) return error.MissingMutantAnchor;
        const fc_mut_src = try std.mem.replaceOwned(u8, allocator, cur_src, fc_needle, fc_repl);
        defer allocator.free(fc_mut_src);
        const fc_mut_path = try std.fs.path.join(allocator, &.{ work_dir, "air_base8bdc_fc_mut.metal" });
        defer allocator.free(fc_mut_path);
        try cwd.writeFile(io, .{ .sub_path = fc_mut_path, .data = fc_mut_src });
        var out_fc = try compileMetal4TextAirStdout(allocator, io, tc, fc_mut_path, .mlx_safe, true, false, false);
        defer out_fc.deinit(allocator);
        const norm_fc = try extractNormalizedKernelModuleIr(allocator, out_fc.stdout, s1_fn);
        defer allocator.free(norm_fc);
        try checkMutantDiffers("base-8bdc9f06-fc-metadata-mutant", norm_cur, norm_fc);
    }

    std.debug.print(
        "[turbonax-air-check] PASS (base-8bdc9f06-air-identity): {d}/{d} pre-existing expert pipelines byte-for-byte identical (body+attrs+globals+FC metadata) + {d}/{d} core & 2/2 LUT/FC mutants caught ({d} workers, {d:.1} ms)\n",
        .{
            HINT_EXPERT_BASE_8BDC9F06_PROOFS.len,
            HINT_EXPERT_BASE_8BDC9F06_PROOFS.len,
            HINT_EXPERT_BASE_8BDC9F06_PROOFS.len,
            HINT_EXPERT_BASE_8BDC9F06_PROOFS.len,
            stats.num_workers,
            stats.elapsed_ms,
        },
    );
}

// ---------------------------------------------------------------------------
// Phase 1c: Permanent Base-9b7f0490 Byte-for-Byte AIR Identity Proofs (45 Pipelines)
// ---------------------------------------------------------------------------
// Every pre-existing pipeline across the cores extended for 2D HINT4/5/6v2 trunk decode
// (`NaxInt8GemvCore` x24, `Hint8ToQ2G64Core` x1, `Q2Top32RerankBlkCore` x4,
// `MoeUnifiedDecodeS1/S2` HINT5/6 x6, and F5b Q2 LM-head pass-1 + rerank x10) must compile to
// byte-for-byte identical normalized LLVM AIR against its pinned base-9b7f0490 generated `.metal`
// reference (`tools/air_refs/base_9b7f0490_*.metal.inc`, sharing `base_8bdc9f06_prefix_0.metal.inc`)
// AND catch live core mutants.
//
// Exact base-reference capture receipt (`base = 9b7f0490fe4c8c210e0f0d1beb02113c41efd5fe`):
//   1. Checkout `9b7f0490fe4c8c210e0f0d1beb02113c41efd5fe` (`davidtai/turbonax#310` fix head) and run
//      `zig build gpu-generic-gemv-compile -Dprecompile-metal=false` (materializing `turbonax_fusion_generated/*_metal.metal`).
//   2. Strip `base_8bdc9f06_prefix_0.metal.inc` from each of the 45 `*_metal.metal` files into
//      `tools/air_refs/base_9b7f0490_<id>.metal.inc` such that `sha256(prefix_0 + ref_body) == expected_full_sha256`.

const HINT_TRUNK_BASE_9B7F0490_PROOFS = [_]BaseAirIdentityProof{
    .{ .id = "nax_int8_gemv_i8_b256f_fast1_m1_bf16", .prefix_idx = 0, .math_mode = .mlx_safe, .ref_body = @embedFile("air_refs/base_9b7f0490_nax_int8_gemv_i8_b256f_fast1_m1_bf16.metal.inc"), .expected_full_sha256 = "9160db5be8eb92f21745c0a06913ddf9ab5889c1ebb861abc69ca2f512c549b3".*, .mut_needle = MUT_GEMV_N, .mut_replacement = MUT_GEMV_R },
    .{ .id = "nax_int8_gemv_i8_b256f_fast1_m1_f32", .prefix_idx = 0, .math_mode = .mlx_safe, .ref_body = @embedFile("air_refs/base_9b7f0490_nax_int8_gemv_i8_b256f_fast1_m1_f32.metal.inc"), .expected_full_sha256 = "d6f215eba760614cdfebe48977d1cabfafa2895e2209ffd72e7cdf3a741c6303".*, .mut_needle = MUT_GEMV_N, .mut_replacement = MUT_GEMV_R },
    .{ .id = "nax_int8_gemv_i8_b256f_fast1_m2_f32", .prefix_idx = 0, .math_mode = .mlx_safe, .ref_body = @embedFile("air_refs/base_9b7f0490_nax_int8_gemv_i8_b256f_fast1_m2_f32.metal.inc"), .expected_full_sha256 = "bfec563fa60c0c14aeca3147a442187eeb1b780f180389ef96d0cafdccfbcaf1".*, .mut_needle = MUT_GEMV_N, .mut_replacement = MUT_GEMV_R },
    .{ .id = "nax_int8_gemv_i8_b256f_fast1_m3_f32", .prefix_idx = 0, .math_mode = .mlx_safe, .ref_body = @embedFile("air_refs/base_9b7f0490_nax_int8_gemv_i8_b256f_fast1_m3_f32.metal.inc"), .expected_full_sha256 = "325d09483d225b49f0950f721c8515c024f44ef5d4951031701dac0a7070c7cb".*, .mut_needle = MUT_GEMV_N, .mut_replacement = MUT_GEMV_R },
    .{ .id = "nax_int8_gemv_i8_b256f_fast1_m4_bf16", .prefix_idx = 0, .math_mode = .mlx_safe, .ref_body = @embedFile("air_refs/base_9b7f0490_nax_int8_gemv_i8_b256f_fast1_m4_bf16.metal.inc"), .expected_full_sha256 = "b400dc355d221f58eb0d388c4cb93ec873c81d5bd743ec72d30e1be6793ef436".*, .mut_needle = MUT_GEMV_N, .mut_replacement = MUT_GEMV_R },
    .{ .id = "nax_int8_gemv_i8_b256f_fast1_m4_f32", .prefix_idx = 0, .math_mode = .mlx_safe, .ref_body = @embedFile("air_refs/base_9b7f0490_nax_int8_gemv_i8_b256f_fast1_m4_f32.metal.inc"), .expected_full_sha256 = "05ca89dc20e75621478abbbb873af170d1db85abbaaf4f35490cc4dce6710bc0".*, .mut_needle = MUT_GEMV_N, .mut_replacement = MUT_GEMV_R },
    .{ .id = "nax_int8_gemv_i8_b256f_fast1_m5_bf16", .prefix_idx = 0, .math_mode = .mlx_safe, .ref_body = @embedFile("air_refs/base_9b7f0490_nax_int8_gemv_i8_b256f_fast1_m5_bf16.metal.inc"), .expected_full_sha256 = "1321502f81ba4de358bee034cf12e3b76c70318a7ffe26aa3b22738c74cb15e6".*, .mut_needle = MUT_GEMV_N, .mut_replacement = MUT_GEMV_R },
    .{ .id = "nax_int8_gemv_i8_b256f_fast1_m5_f32", .prefix_idx = 0, .math_mode = .mlx_safe, .ref_body = @embedFile("air_refs/base_9b7f0490_nax_int8_gemv_i8_b256f_fast1_m5_f32.metal.inc"), .expected_full_sha256 = "4dd0f8ea239883204fb1e9f9f5c4ee97dbe58c487f03d0784fa349d917d27b4d".*, .mut_needle = MUT_GEMV_N, .mut_replacement = MUT_GEMV_R },
    .{ .id = "nax_int8_gemv_i8_b256f_fast1_m6_bf16", .prefix_idx = 0, .math_mode = .mlx_safe, .ref_body = @embedFile("air_refs/base_9b7f0490_nax_int8_gemv_i8_b256f_fast1_m6_bf16.metal.inc"), .expected_full_sha256 = "f0cccdd2c465fe1f45d627cec90a8045ee44f609d26c8169049230f67ff9b8d9".*, .mut_needle = MUT_GEMV_N, .mut_replacement = MUT_GEMV_R },
    .{ .id = "nax_int8_gemv_i8_b256f_fast1_m6_f32", .prefix_idx = 0, .math_mode = .mlx_safe, .ref_body = @embedFile("air_refs/base_9b7f0490_nax_int8_gemv_i8_b256f_fast1_m6_f32.metal.inc"), .expected_full_sha256 = "0806a089ab15a853c95d4a60f1f935c9cacf301a6eeec9614d414cea5d4e81a4".*, .mut_needle = MUT_GEMV_N, .mut_replacement = MUT_GEMV_R },
    .{ .id = "nax_int8_gemv_i8_b256f_m10_bf16", .prefix_idx = 0, .math_mode = .mlx_safe, .ref_body = @embedFile("air_refs/base_9b7f0490_nax_int8_gemv_i8_b256f_m10_bf16.metal.inc"), .expected_full_sha256 = "b9e9b7855b70d173037de7597b6f9fb3ebc37ddddcfb75a544e9f6bfa9b6cfee".*, .mut_needle = MUT_GEMV_N, .mut_replacement = MUT_GEMV_R },
    .{ .id = "nax_int8_gemv_i8_b256f_m11_bf16", .prefix_idx = 0, .math_mode = .mlx_safe, .ref_body = @embedFile("air_refs/base_9b7f0490_nax_int8_gemv_i8_b256f_m11_bf16.metal.inc"), .expected_full_sha256 = "b3bcec811892ea7ec00dfa7dc795c9aaf6e7694f89b6a520a0e6419c56f76a23".*, .mut_needle = MUT_GEMV_N, .mut_replacement = MUT_GEMV_R },
    .{ .id = "nax_int8_gemv_i8_b256f_m12_bf16", .prefix_idx = 0, .math_mode = .mlx_safe, .ref_body = @embedFile("air_refs/base_9b7f0490_nax_int8_gemv_i8_b256f_m12_bf16.metal.inc"), .expected_full_sha256 = "a05f4e6cab829ef83322fac89aee7df8fbbd5e97cbbbec1afc791adf0697410d".*, .mut_needle = MUT_GEMV_N, .mut_replacement = MUT_GEMV_R },
    .{ .id = "nax_int8_gemv_i8_b256f_m1_bf16", .prefix_idx = 0, .math_mode = .mlx_safe, .ref_body = @embedFile("air_refs/base_9b7f0490_nax_int8_gemv_i8_b256f_m1_bf16.metal.inc"), .expected_full_sha256 = "e2cfc0839e6cf64ba9a4003a42fbcd1e24bba587dafd85d93cfb3766bbb979ea".*, .mut_needle = MUT_GEMV_N, .mut_replacement = MUT_GEMV_R },
    .{ .id = "nax_int8_gemv_i8_b256f_m2_bf16", .prefix_idx = 0, .math_mode = .mlx_safe, .ref_body = @embedFile("air_refs/base_9b7f0490_nax_int8_gemv_i8_b256f_m2_bf16.metal.inc"), .expected_full_sha256 = "d40e7fcd8984f0270fb59133b5277442c493267faf7aabb58ecdff0dbf73ff00".*, .mut_needle = MUT_GEMV_N, .mut_replacement = MUT_GEMV_R },
    .{ .id = "nax_int8_gemv_i8_b256f_m3_bf16", .prefix_idx = 0, .math_mode = .mlx_safe, .ref_body = @embedFile("air_refs/base_9b7f0490_nax_int8_gemv_i8_b256f_m3_bf16.metal.inc"), .expected_full_sha256 = "e404e56af2bd9f454de2c1d1f7f3e96499279b16a0baadbd522c24e13028610c".*, .mut_needle = MUT_GEMV_N, .mut_replacement = MUT_GEMV_R },
    .{ .id = "nax_int8_gemv_i8_b256f_m4_bf16", .prefix_idx = 0, .math_mode = .mlx_safe, .ref_body = @embedFile("air_refs/base_9b7f0490_nax_int8_gemv_i8_b256f_m4_bf16.metal.inc"), .expected_full_sha256 = "246627026d9d9e7110468c5037c8a763e1d9a994260bfc30b189df43e1910549".*, .mut_needle = MUT_GEMV_N, .mut_replacement = MUT_GEMV_R },
    .{ .id = "nax_int8_gemv_i8_b256f_m5_bf16", .prefix_idx = 0, .math_mode = .mlx_safe, .ref_body = @embedFile("air_refs/base_9b7f0490_nax_int8_gemv_i8_b256f_m5_bf16.metal.inc"), .expected_full_sha256 = "97f51c0efa807e22691bace12a1d20622dc3a6ec46f3f4da87db502fd95508fa".*, .mut_needle = MUT_GEMV_N, .mut_replacement = MUT_GEMV_R },
    .{ .id = "nax_int8_gemv_i8_b256f_m6_bf16", .prefix_idx = 0, .math_mode = .mlx_safe, .ref_body = @embedFile("air_refs/base_9b7f0490_nax_int8_gemv_i8_b256f_m6_bf16.metal.inc"), .expected_full_sha256 = "fff53b8575bb36ef6c169b98ba55a15f44e9c63b064599a69d9f6e7c051cad85".*, .mut_needle = MUT_GEMV_N, .mut_replacement = MUT_GEMV_R },
    .{ .id = "nax_int8_gemv_i8_b256f_m7_bf16", .prefix_idx = 0, .math_mode = .mlx_safe, .ref_body = @embedFile("air_refs/base_9b7f0490_nax_int8_gemv_i8_b256f_m7_bf16.metal.inc"), .expected_full_sha256 = "4b72ecd708ec043c72121eec7765eb701086aab31215798b62a8925fa5c4a063".*, .mut_needle = MUT_GEMV_N, .mut_replacement = MUT_GEMV_R },
    .{ .id = "nax_int8_gemv_i8_b256f_m7_f32", .prefix_idx = 0, .math_mode = .mlx_safe, .ref_body = @embedFile("air_refs/base_9b7f0490_nax_int8_gemv_i8_b256f_m7_f32.metal.inc"), .expected_full_sha256 = "e56dd8c4624ba20064ce4187a2e15e3deee27fa8b36fae628300b5c50e65efe9".*, .mut_needle = MUT_GEMV_N, .mut_replacement = MUT_GEMV_R },
    .{ .id = "nax_int8_gemv_i8_b256f_m8_bf16", .prefix_idx = 0, .math_mode = .mlx_safe, .ref_body = @embedFile("air_refs/base_9b7f0490_nax_int8_gemv_i8_b256f_m8_bf16.metal.inc"), .expected_full_sha256 = "d7ab71d927180f2c4694fc2e6258ce09a4e69db925762be4a4a5276f35a1d6b4".*, .mut_needle = MUT_GEMV_N, .mut_replacement = MUT_GEMV_R },
    .{ .id = "nax_int8_gemv_i8_b256f_m8_f32", .prefix_idx = 0, .math_mode = .mlx_safe, .ref_body = @embedFile("air_refs/base_9b7f0490_nax_int8_gemv_i8_b256f_m8_f32.metal.inc"), .expected_full_sha256 = "6483305a66c0c45dd0dec60f5ecaab8af307debc6c2727deee07e8c06478a08a".*, .mut_needle = MUT_GEMV_N, .mut_replacement = MUT_GEMV_R },
    .{ .id = "nax_int8_gemv_i8_b256f_m9_bf16", .prefix_idx = 0, .math_mode = .mlx_safe, .ref_body = @embedFile("air_refs/base_9b7f0490_nax_int8_gemv_i8_b256f_m9_bf16.metal.inc"), .expected_full_sha256 = "44bd959aa88b907aa97a936ee6e17d17a2ede0867498effa091f857dd49a0cd3".*, .mut_needle = MUT_GEMV_N, .mut_replacement = MUT_GEMV_R },
    .{ .id = "nax_int8_hint8_to_q2_g64", .prefix_idx = 0, .math_mode = .mlx_safe, .ref_body = @embedFile("air_refs/base_9b7f0490_nax_int8_hint8_to_q2_g64.metal.inc"), .expected_full_sha256 = "fa8c95ec580b4e5bbc9fe492627c518d95c4b1c8277dbbd82abcc31f731095db".*, .mut_needle = MUT_Q2_QUANT_N, .mut_replacement = MUT_Q2_QUANT_R },
    .{ .id = "nax_int8_moe_unified_decode_s1_hint5v2_s16d16_bf16", .prefix_idx = 0, .math_mode = .mlx_safe, .ref_body = @embedFile("air_refs/base_9b7f0490_nax_int8_moe_unified_decode_s1_hint5v2_s16d16_bf16.metal.inc"), .expected_full_sha256 = "54698deffd4528b3ffff9067e2c4cf24e4b42470eabc9acca69ac7eb0cb59410".*, .mut_needle = MUT_UNIFIED_S1_N, .mut_replacement = MUT_UNIFIED_S1_R },
    .{ .id = "nax_int8_moe_unified_decode_s1_hint6v2_s16d16_bf16", .prefix_idx = 0, .math_mode = .mlx_safe, .ref_body = @embedFile("air_refs/base_9b7f0490_nax_int8_moe_unified_decode_s1_hint6v2_s16d16_bf16.metal.inc"), .expected_full_sha256 = "0a766797811a1b2d225d180a253c8441b36faef38c99a2c25b306107ddef3f6c".*, .mut_needle = MUT_UNIFIED_S1_N, .mut_replacement = MUT_UNIFIED_S1_R },
    .{ .id = "nax_int8_moe_unified_decode_s1_router_hint5v2_s16d16_bf16", .prefix_idx = 0, .math_mode = .mlx_safe, .ref_body = @embedFile("air_refs/base_9b7f0490_nax_int8_moe_unified_decode_s1_router_hint5v2_s16d16_bf16.metal.inc"), .expected_full_sha256 = "c0ab2f8a9354cdb05612bbb60badeab7bc24a7519bfe75ed3b58e68773de1460".*, .mut_needle = MUT_UNIFIED_S1_N, .mut_replacement = MUT_UNIFIED_S1_R },
    .{ .id = "nax_int8_moe_unified_decode_s1_router_hint6v2_s16d16_bf16", .prefix_idx = 0, .math_mode = .mlx_safe, .ref_body = @embedFile("air_refs/base_9b7f0490_nax_int8_moe_unified_decode_s1_router_hint6v2_s16d16_bf16.metal.inc"), .expected_full_sha256 = "5ef15b60f9c2c6547cac8255fa5e69324d4a0a92f8a45bc9de5f800f9f77e810".*, .mut_needle = MUT_UNIFIED_S1_N, .mut_replacement = MUT_UNIFIED_S1_R },
    .{ .id = "nax_int8_moe_unified_decode_s2_hint5v2_s16d16_bf16", .prefix_idx = 0, .math_mode = .mlx_safe, .ref_body = @embedFile("air_refs/base_9b7f0490_nax_int8_moe_unified_decode_s2_hint5v2_s16d16_bf16.metal.inc"), .expected_full_sha256 = "b45414fb5dc4769bf570ab562b268091f04fd0271cf74b4bb5f67d08e01b983b".*, .mut_needle = MUT_UNIFIED_S2_H4_N, .mut_replacement = MUT_UNIFIED_S2_H4_R },
    .{ .id = "nax_int8_moe_unified_decode_s2_hint6v2_s16d16_bf16", .prefix_idx = 0, .math_mode = .mlx_safe, .ref_body = @embedFile("air_refs/base_9b7f0490_nax_int8_moe_unified_decode_s2_hint6v2_s16d16_bf16.metal.inc"), .expected_full_sha256 = "64f4ca542eb56ac61c720399c3d28717caeb709a28b68e289ce9779501030d6e".*, .mut_needle = MUT_UNIFIED_S2_H4_N, .mut_replacement = MUT_UNIFIED_S2_H4_R },
    .{ .id = "nax_int8_q2_top32_rerank_blk_lse_bf16", .prefix_idx = 0, .math_mode = .mlx_safe, .ref_body = @embedFile("air_refs/base_9b7f0490_nax_int8_q2_top32_rerank_blk_lse_bf16.metal.inc"), .expected_full_sha256 = "a386e7a74741ed4aab410a31de8afa1186dd1483eb3fac191aa6d01f0a0a6059".*, .mut_needle = MUT_Q2_RERANK_N, .mut_replacement = MUT_Q2_RERANK_R },
    .{ .id = "nax_int8_q2_top32_rerank_blk_lse_f16", .prefix_idx = 0, .math_mode = .mlx_safe, .ref_body = @embedFile("air_refs/base_9b7f0490_nax_int8_q2_top32_rerank_blk_lse_f16.metal.inc"), .expected_full_sha256 = "911194340284c16c050e1df27ded2cc62b08df223162d7df445973821f27da57".*, .mut_needle = MUT_Q2_RERANK_N, .mut_replacement = MUT_Q2_RERANK_R },
    .{ .id = "nax_int8_q2_top32_rerank_blk_nolse_k16_bf16", .prefix_idx = 0, .math_mode = .mlx_safe, .ref_body = @embedFile("air_refs/base_9b7f0490_nax_int8_q2_top32_rerank_blk_nolse_k16_bf16.metal.inc"), .expected_full_sha256 = "6b36bb5b2a032d1a45c3aecbcc83cbd147739a3ab275bb4c091dbaa2e7b6ea5a".*, .mut_needle = MUT_Q2_RERANK_N, .mut_replacement = MUT_Q2_RERANK_R },
    .{ .id = "nax_int8_q2_top32_rerank_blk_nolse_k16_f16", .prefix_idx = 0, .math_mode = .mlx_safe, .ref_body = @embedFile("air_refs/base_9b7f0490_nax_int8_q2_top32_rerank_blk_nolse_k16_f16.metal.inc"), .expected_full_sha256 = "bf31ee2460afcb74b6cabe5d71cb9ae512c549fcdd38b62b60892ad825b49d2b".*, .mut_needle = MUT_Q2_RERANK_N, .mut_replacement = MUT_Q2_RERANK_R },
    .{ .id = "nax_int8_f5b_s15_gemv_bm1_nolse", .prefix_idx = 0, .math_mode = .mlx_safe, .ref_body = @embedFile("air_refs/base_9b7f0490_nax_int8_f5b_s15_gemv_bm1_nolse.metal.inc"), .expected_full_sha256 = "f4137ed8fe193fa3e31634787741920a557099629d46352e8badcefb74f136d3".*, .mut_needle = MUT_F5B_S15_N, .mut_replacement = MUT_F5B_S15_R },
    .{ .id = "nax_int8_f5b_s15_gemv_bm2_nolse", .prefix_idx = 0, .math_mode = .mlx_safe, .ref_body = @embedFile("air_refs/base_9b7f0490_nax_int8_f5b_s15_gemv_bm2_nolse.metal.inc"), .expected_full_sha256 = "fea1dba989a46eb10f6852f659d7b9e68faacafde7d3282edbe8b0d0d347a6ea".*, .mut_needle = MUT_F5B_S15_N, .mut_replacement = MUT_F5B_S15_R },
    .{ .id = "nax_int8_f5b_s15_gemv_bm3_nolse", .prefix_idx = 0, .math_mode = .mlx_safe, .ref_body = @embedFile("air_refs/base_9b7f0490_nax_int8_f5b_s15_gemv_bm3_nolse.metal.inc"), .expected_full_sha256 = "d3eaea33d606bf060d9c094a3da2c30db387b46a39262cd384f50020789a9a8d".*, .mut_needle = MUT_F5B_S15_N, .mut_replacement = MUT_F5B_S15_R },
    .{ .id = "nax_int8_f5b_s15_gemv_bm4_nolse", .prefix_idx = 0, .math_mode = .mlx_safe, .ref_body = @embedFile("air_refs/base_9b7f0490_nax_int8_f5b_s15_gemv_bm4_nolse.metal.inc"), .expected_full_sha256 = "b756a5eaf508e94246a1a4e87c53277d0015cf7f73c5aef401e6c1db5d10ea3f".*, .mut_needle = MUT_F5B_S15_N, .mut_replacement = MUT_F5B_S15_R },
    .{ .id = "nax_int8_f5b_s15_gemv_bm5_nolse", .prefix_idx = 0, .math_mode = .mlx_safe, .ref_body = @embedFile("air_refs/base_9b7f0490_nax_int8_f5b_s15_gemv_bm5_nolse.metal.inc"), .expected_full_sha256 = "6a81cc569e46ee8af5c17f062ee8c6033ad17282e5403a7de7b5446e90056ae2".*, .mut_needle = MUT_F5B_S15_N, .mut_replacement = MUT_F5B_S15_R },
    .{ .id = "nax_int8_f5b_s15_gemv_bm6_nolse", .prefix_idx = 0, .math_mode = .mlx_safe, .ref_body = @embedFile("air_refs/base_9b7f0490_nax_int8_f5b_s15_gemv_bm6_nolse.metal.inc"), .expected_full_sha256 = "fc7c112b58b6437f21fcd3ab9781623d391888a49d6693ae345344ba2e86134b".*, .mut_needle = MUT_F5B_S15_N, .mut_replacement = MUT_F5B_S15_R },
    .{ .id = "nax_int8_f5b_s15_gemv_bm7_nolse", .prefix_idx = 0, .math_mode = .mlx_safe, .ref_body = @embedFile("air_refs/base_9b7f0490_nax_int8_f5b_s15_gemv_bm7_nolse.metal.inc"), .expected_full_sha256 = "f659ac427ffa218a5521c9d6439b9a10754ac59812fb5b6670238a93cee1400e".*, .mut_needle = MUT_F5B_S15_N, .mut_replacement = MUT_F5B_S15_R },
    .{ .id = "nax_int8_f5b_s15_gemv_bm8_nolse", .prefix_idx = 0, .math_mode = .mlx_safe, .ref_body = @embedFile("air_refs/base_9b7f0490_nax_int8_f5b_s15_gemv_bm8_nolse.metal.inc"), .expected_full_sha256 = "a7e1be235cd40e282cb3ded3c53689d24a24102a76dde9becf5589b93d5cd990".*, .mut_needle = MUT_F5B_S15_N, .mut_replacement = MUT_F5B_S15_R },
    .{ .id = "nax_int8_f5b_s15_gemv_wide_nolse", .prefix_idx = 0, .math_mode = .mlx_safe, .ref_body = @embedFile("air_refs/base_9b7f0490_nax_int8_f5b_s15_gemv_wide_nolse.metal.inc"), .expected_full_sha256 = "14df23f1f114df1ca91ace51c1a710cfb97fce5e9f6b68a4a849e9c0f341a553".*, .mut_needle = MUT_F5B_S15_N, .mut_replacement = MUT_F5B_S15_R },
    .{ .id = "nax_int8_f5b_s17_rerank_f16_greedy_k32", .prefix_idx = 0, .math_mode = .mlx_safe, .ref_body = @embedFile("air_refs/base_9b7f0490_nax_int8_f5b_s17_rerank_f16_greedy_k32.metal.inc"), .expected_full_sha256 = "98ba40ef9148c4ae62f1d48eb7c4b163ee2a44f7325038d48e82fd826880dc7c".*, .mut_needle = MUT_Q2_RERANK_N, .mut_replacement = MUT_Q2_RERANK_R },
};

fn runBase9b7f0490AirProofs(
    allocator: std.mem.Allocator,
    io: std.Io,
    cwd: std.Io.Dir,
    tc: MetalToolchain,
    gen_dir: []const u8,
    work_dir: []const u8,
) !void {
    const stats = try runBaseAirProofSuite(
        allocator,
        io,
        cwd,
        tc,
        gen_dir,
        work_dir,
        "base-9b7f0490",
        "air_base9b7f",
        &HINT_TRUNK_BASE_9B7F0490_PROOFS,
    );
    std.debug.print(
        "[turbonax-air-check] PASS (base-9b7f0490-air-identity): {d}/{d} pre-existing trunk/Q2/unified56 pipelines byte-for-byte identical (body+attrs+globals+FC metadata) + {d}/{d} core mutants caught ({d} workers, {d:.1} ms)\n",
        .{
            HINT_TRUNK_BASE_9B7F0490_PROOFS.len,
            HINT_TRUNK_BASE_9B7F0490_PROOFS.len,
            HINT_TRUNK_BASE_9B7F0490_PROOFS.len,
            HINT_TRUNK_BASE_9B7F0490_PROOFS.len,
            stats.num_workers,
            stats.elapsed_ms,
        },
    );
}

test "turbonax-air-check: Phase 1c 9b7f0490 reference SHA-256 pins verify and catch tamper" {
    try std.testing.expectEqual(@as(usize, 45), HINT_TRUNK_BASE_9B7F0490_PROOFS.len);
    for (HINT_TRUNK_BASE_9B7F0490_PROOFS) |entry| {
        const prefix = BASE_8BDC9F06_PREFIXES[entry.prefix_idx];
        try verifyRefSha256(prefix, entry.ref_body, entry.expected_full_sha256);
    }
    var bad_sha = HINT_TRUNK_BASE_9B7F0490_PROOFS[0].expected_full_sha256;
    bad_sha[0] = if (bad_sha[0] == '0') '1' else '0';
    try std.testing.expectError(
        error.AirRefShaMismatch,
        verifyRefSha256(
            BASE_8BDC9F06_PREFIXES[HINT_TRUNK_BASE_9B7F0490_PROOFS[0].prefix_idx],
            HINT_TRUNK_BASE_9B7F0490_PROOFS[0].ref_body,
            bad_sha,
        ),
    );
}

// ---------------------------------------------------------------------------
// Phase 1d: Permanent Base-f1d35b94 HC Unified Byte-for-Byte AIR Identity Proofs (14 Pipelines)
// ---------------------------------------------------------------------------
// Every pre-existing pipeline of `HcL1UnifiedCore` (8) and `HcL2UnifiedCore` (6) must compile to
// byte-for-byte identical normalized LLVM AIR against its pinned base-f1d35b94 generated `.metal`
// reference (`tools/air_refs/base_f1d35b94_hc_unified_*.metal.inc`, sharing `prefix_0`) AND catch
// live core store mutants.
//
// Exact base-reference capture receipt (`base = f1d35b9430ba326413e3d8425b5f30ab3d6ee371`):
//   1. Checkout `f1d35b9430ba326413e3d8425b5f30ab3d6ee371` (`davidtai/turbonax#320` head) and run
//      `zig build gpu-hc-unified-compile -Dprecompile-metal=false` (materializing `hc_unified_*_metal.metal`).
//   2. Strip `base_8bdc9f06_prefix_0.metal.inc` from each of the 14 `hc_unified_*_metal.metal` files into
//      `tools/air_refs/base_f1d35b94_<id>.metal.inc` such that `sha256(prefix_0 + ref_body) == expected_full_sha256`.

const HC_UNIFIED_BASE_F1D35B94_PROOFS = [_]BaseAirIdentityProof{
    .{ .id = "hc_unified_l1_hint8_noinj", .prefix_idx = 0, .math_mode = .mlx_safe, .ref_body = @embedFile("air_refs/base_f1d35b94_hc_unified_l1_hint8_noinj.metal.inc"), .expected_full_sha256 = "19f15b06cde83b103b8fa627d20d0d3cd6251293b756c0557e946ac63755e357".*, .mut_needle = MUT_HC_L1_N, .mut_replacement = MUT_HC_L1_R },
    .{ .id = "hc_unified_l1_hint8_inj", .prefix_idx = 0, .math_mode = .mlx_safe, .ref_body = @embedFile("air_refs/base_f1d35b94_hc_unified_l1_hint8_inj.metal.inc"), .expected_full_sha256 = "e52de781a33facbeeeddf5b89fc141e6b6abcda651ec89701815f6dbea24ab36".*, .mut_needle = MUT_HC_L1_N, .mut_replacement = MUT_HC_L1_R },
    .{ .id = "hc_unified_l1_hint8_write_noinj", .prefix_idx = 0, .math_mode = .mlx_safe, .ref_body = @embedFile("air_refs/base_f1d35b94_hc_unified_l1_hint8_write_noinj.metal.inc"), .expected_full_sha256 = "e105abf77d52e9663df044777efa5f728c6f5d97de017d732a50836ccdfa4f54".*, .mut_needle = MUT_HC_L1_N, .mut_replacement = MUT_HC_L1_R },
    .{ .id = "hc_unified_l1_hint8_write_inj", .prefix_idx = 0, .math_mode = .mlx_safe, .ref_body = @embedFile("air_refs/base_f1d35b94_hc_unified_l1_hint8_write_inj.metal.inc"), .expected_full_sha256 = "49b3ffb638601563b6e7cd342f193ba285d984fc8a97f53d9253c06f9a4178f5".*, .mut_needle = MUT_HC_L1_N, .mut_replacement = MUT_HC_L1_R },
    .{ .id = "hc_unified_l1_q8g64_noinj", .prefix_idx = 0, .math_mode = .mlx_safe, .ref_body = @embedFile("air_refs/base_f1d35b94_hc_unified_l1_q8g64_noinj.metal.inc"), .expected_full_sha256 = "478b0e2b478f21d23ea175a40f4fbabe7b8748621dec2ac1b3aa8511d56b55a1".*, .mut_needle = MUT_HC_L1_Q8_N, .mut_replacement = MUT_HC_L1_Q8_R },
    .{ .id = "hc_unified_l1_q8g64_inj", .prefix_idx = 0, .math_mode = .mlx_safe, .ref_body = @embedFile("air_refs/base_f1d35b94_hc_unified_l1_q8g64_inj.metal.inc"), .expected_full_sha256 = "abc17e69a328e0603c074c9e37618db6613dc22687feef402cd1a19ddc1ee2b6".*, .mut_needle = MUT_HC_L1_Q8_N, .mut_replacement = MUT_HC_L1_Q8_R },
    .{ .id = "hc_unified_l1_q8g64_write_noinj", .prefix_idx = 0, .math_mode = .mlx_safe, .ref_body = @embedFile("air_refs/base_f1d35b94_hc_unified_l1_q8g64_write_noinj.metal.inc"), .expected_full_sha256 = "822455e307fea929685fae6885b9c97a800061763ba174e8ba0c5b5295c1461b".*, .mut_needle = MUT_HC_L1_Q8_N, .mut_replacement = MUT_HC_L1_Q8_R },
    .{ .id = "hc_unified_l1_q8g64_write_inj", .prefix_idx = 0, .math_mode = .mlx_safe, .ref_body = @embedFile("air_refs/base_f1d35b94_hc_unified_l1_q8g64_write_inj.metal.inc"), .expected_full_sha256 = "7e5ee69044ffac9cf93da156ee159d4085477558b44a94272868cde13409b137".*, .mut_needle = MUT_HC_L1_Q8_N, .mut_replacement = MUT_HC_L1_Q8_R },
    .{ .id = "hc_unified_l2_hint8_noinj", .prefix_idx = 0, .math_mode = .mlx_safe, .ref_body = @embedFile("air_refs/base_f1d35b94_hc_unified_l2_hint8_noinj.metal.inc"), .expected_full_sha256 = "23d44491bf948ae9a3d64343ffcf1c04996409f48fc057292d030a8fcf79d932".*, .mut_needle = MUT_HC_L2_N, .mut_replacement = MUT_HC_L2_R },
    .{ .id = "hc_unified_l2_hint8_inj", .prefix_idx = 0, .math_mode = .mlx_safe, .ref_body = @embedFile("air_refs/base_f1d35b94_hc_unified_l2_hint8_inj.metal.inc"), .expected_full_sha256 = "f746e48097ee42cbf68eb6ba50a112799aa577d003193d2650711ed7434d925a".*, .mut_needle = MUT_HC_L2_N, .mut_replacement = MUT_HC_L2_R },
    .{ .id = "hc_unified_l2_q8g64_noinj", .prefix_idx = 0, .math_mode = .mlx_safe, .ref_body = @embedFile("air_refs/base_f1d35b94_hc_unified_l2_q8g64_noinj.metal.inc"), .expected_full_sha256 = "311d90ee6010815ad7a623ba4c7422b9e9603b5c2efa5662614861e6fe0672b6".*, .mut_needle = MUT_HC_L2_N, .mut_replacement = MUT_HC_L2_R },
    .{ .id = "hc_unified_l2_q8g64_inj", .prefix_idx = 0, .math_mode = .mlx_safe, .ref_body = @embedFile("air_refs/base_f1d35b94_hc_unified_l2_q8g64_inj.metal.inc"), .expected_full_sha256 = "386ce33a8d7b73d859ab9c06e0054ccc5f31dadab685b682e7d4c51705fdc575".*, .mut_needle = MUT_HC_L2_N, .mut_replacement = MUT_HC_L2_R },
    .{ .id = "hc_unified_l2_q8g64_pre243_noinj", .prefix_idx = 0, .math_mode = .mlx_safe, .ref_body = @embedFile("air_refs/base_f1d35b94_hc_unified_l2_q8g64_pre243_noinj.metal.inc"), .expected_full_sha256 = "f5c573fbe1a9fef4e2889e17e2feee7b1641bc22ea75ec4fe6e9cee0abfed05d".*, .mut_needle = MUT_HC_L2_N, .mut_replacement = MUT_HC_L2_R },
    .{ .id = "hc_unified_l2_q8g64_pre243_inj", .prefix_idx = 0, .math_mode = .mlx_safe, .ref_body = @embedFile("air_refs/base_f1d35b94_hc_unified_l2_q8g64_pre243_inj.metal.inc"), .expected_full_sha256 = "7a3ce80b6cb5e028ebe931200ebf920e3e571963be80be68736e4e3d6740f215".*, .mut_needle = MUT_HC_L2_N, .mut_replacement = MUT_HC_L2_R },
};

fn runBaseF1d35b94HcAirProofs(
    allocator: std.mem.Allocator,
    io: std.Io,
    cwd: std.Io.Dir,
    tc: MetalToolchain,
    gen_dir: []const u8,
    work_dir: []const u8,
) !void {
    const stats = try runBaseAirProofSuite(
        allocator,
        io,
        cwd,
        tc,
        gen_dir,
        work_dir,
        "base-f1d35b94-hc",
        "air_basef1d3hc",
        &HC_UNIFIED_BASE_F1D35B94_PROOFS,
    );
    std.debug.print(
        "[turbonax-air-check] PASS (base-f1d35b94-hc-air-identity): {d}/{d} pre-existing HC unified pipelines byte-for-byte identical (body+attrs+globals+FC metadata) + {d}/{d} core mutants caught ({d} workers, {d:.1} ms)\n",
        .{
            HC_UNIFIED_BASE_F1D35B94_PROOFS.len,
            HC_UNIFIED_BASE_F1D35B94_PROOFS.len,
            HC_UNIFIED_BASE_F1D35B94_PROOFS.len,
            HC_UNIFIED_BASE_F1D35B94_PROOFS.len,
            stats.num_workers,
            stats.elapsed_ms,
        },
    );
}

test "turbonax-air-check: Phase 1d f1d35b94 HC reference SHA-256 pins verify and catch tamper" {
    try std.testing.expectEqual(@as(usize, 14), HC_UNIFIED_BASE_F1D35B94_PROOFS.len);
    for (HC_UNIFIED_BASE_F1D35B94_PROOFS) |entry| {
        const prefix = BASE_8BDC9F06_PREFIXES[entry.prefix_idx];
        try verifyRefSha256(prefix, entry.ref_body, entry.expected_full_sha256);
    }
    var bad_sha = HC_UNIFIED_BASE_F1D35B94_PROOFS[0].expected_full_sha256;
    bad_sha[0] = if (bad_sha[0] == '0') '1' else '0';
    try std.testing.expectError(
        error.AirRefShaMismatch,
        verifyRefSha256(
            BASE_8BDC9F06_PREFIXES[HC_UNIFIED_BASE_F1D35B94_PROOFS[0].prefix_idx],
            HC_UNIFIED_BASE_F1D35B94_PROOFS[0].ref_body,
            bad_sha,
        ),
    );
}

// ---------------------------------------------------------------------------
// Phase 1e: Permanent Base-7c88bba0 GDN Rot+AB Byte-for-Byte AIR Identity Proofs (2 Pipelines)
// ---------------------------------------------------------------------------
// Both pre-existing `GdnRotAndAbCore` pipelines (`gdn_rot_and_ab_2048_32_bf16` and
// `gdn_rot_and_ab_parity_2048_32_bf16`) must compile to byte-for-byte identical normalized LLVM
// AIR against their pinned base-7c88bba0 generated `.metal` references AND catch live core mutants.
//
// Exact base-reference capture receipt (`base = 7c88bba0`, batch/34):
//   1. Checkout `7c88bba0` and run `zig build gpu-gdn-unified-compile -Dprecompile-metal=false`.
//   2. Strip `base_8bdc9f06_prefix_0.metal.inc` from both `gdn_rot_and_ab_*_metal.metal` files into
//      `tools/air_refs/base_7c88bba0_<id>.metal.inc` so `sha256(prefix_0 + ref_body) == expected_full_sha256`.

const MUT_GDN_ROTAB_N = "v0 *= 0.0625f;";
const MUT_GDN_ROTAB_R = "v0 *= 0.125f;";

const GDN_ROT_AB_BASE_7C88BBA0_PROOFS = [_]BaseAirIdentityProof{
    .{ .id = "gdn_rot_and_ab_2048_32_bf16", .prefix_idx = 0, .math_mode = .mlx_safe, .ref_body = @embedFile("air_refs/base_7c88bba0_gdn_rot_and_ab_2048_32_bf16.metal.inc"), .expected_full_sha256 = "dca1bb297b3ad60dbc966dea6e168cdfc2d9cb854f95a6658796c3289e902095".*, .mut_needle = MUT_GDN_ROTAB_N, .mut_replacement = MUT_GDN_ROTAB_R },
    .{ .id = "gdn_rot_and_ab_parity_2048_32_bf16", .prefix_idx = 0, .math_mode = .mlx_safe, .ref_body = @embedFile("air_refs/base_7c88bba0_gdn_rot_and_ab_parity_2048_32_bf16.metal.inc"), .expected_full_sha256 = "27bfa5ad46d7d18e044d65665cfa9b22ffb002d1107d422676634a1620af8f5e".*, .mut_needle = MUT_GDN_ROTAB_N, .mut_replacement = MUT_GDN_ROTAB_R },
};

fn runBase7c88bba0GdnRotAbAirProofs(
    allocator: std.mem.Allocator,
    io: std.Io,
    cwd: std.Io.Dir,
    tc: MetalToolchain,
    gen_dir: []const u8,
    work_dir: []const u8,
) !void {
    const stats = try runBaseAirProofSuite(
        allocator,
        io,
        cwd,
        tc,
        gen_dir,
        work_dir,
        "base-7c88bba0-gdn-rotab",
        "air_base7c88gdn",
        &GDN_ROT_AB_BASE_7C88BBA0_PROOFS,
    );
    std.debug.print(
        "[turbonax-air-check] PASS (base-7c88bba0-gdn-rotab-air-identity): {d}/{d} pre-existing GDN Rot+AB pipelines byte-for-byte identical (body+attrs+globals+FC metadata) + {d}/{d} core mutants caught ({d} workers, {d:.1} ms)\n",
        .{
            GDN_ROT_AB_BASE_7C88BBA0_PROOFS.len,
            GDN_ROT_AB_BASE_7C88BBA0_PROOFS.len,
            GDN_ROT_AB_BASE_7C88BBA0_PROOFS.len,
            GDN_ROT_AB_BASE_7C88BBA0_PROOFS.len,
            stats.num_workers,
            stats.elapsed_ms,
        },
    );
}

test "turbonax-air-check: Phase 1e 7c88bba0 GDN Rot+AB reference SHA-256 pins verify and catch tamper" {
    try std.testing.expectEqual(@as(usize, 2), GDN_ROT_AB_BASE_7C88BBA0_PROOFS.len);
    for (GDN_ROT_AB_BASE_7C88BBA0_PROOFS) |entry| {
        const prefix = BASE_8BDC9F06_PREFIXES[entry.prefix_idx];
        try verifyRefSha256(prefix, entry.ref_body, entry.expected_full_sha256);
    }
    var bad_sha = GDN_ROT_AB_BASE_7C88BBA0_PROOFS[0].expected_full_sha256;
    bad_sha[0] = if (bad_sha[0] == '0') '1' else '0';
    try std.testing.expectError(
        error.AirRefShaMismatch,
        verifyRefSha256(
            BASE_8BDC9F06_PREFIXES[GDN_ROT_AB_BASE_7C88BBA0_PROOFS[0].prefix_idx],
            GDN_ROT_AB_BASE_7C88BBA0_PROOFS[0].ref_body,
            bad_sha,
        ),
    );
}

test "turbonax-air-check: Phase 1b 8bdc9f06 + 9b7f0490 reference SHA-256 pins verify and catch tamper" {
    try std.testing.expectEqual(@as(usize, 58), HINT_EXPERT_BASE_8BDC9F06_PROOFS.len);
    for (HINT_EXPERT_BASE_8BDC9F06_PROOFS) |entry| {
        const prefix = BASE_8BDC9F06_PREFIXES[entry.prefix_idx];
        try verifyRefSha256(prefix, entry.ref_body, entry.expected_full_sha256);
    }
    var bad_sha = HINT_EXPERT_BASE_8BDC9F06_PROOFS[0].expected_full_sha256;
    bad_sha[0] = if (bad_sha[0] == '0') '1' else '0';
    try std.testing.expectError(
        error.AirRefShaMismatch,
        verifyRefSha256(
            BASE_8BDC9F06_PREFIXES[HINT_EXPERT_BASE_8BDC9F06_PROOFS[0].prefix_idx],
            HINT_EXPERT_BASE_8BDC9F06_PROOFS[0].ref_body,
            bad_sha,
        ),
    );
}

fn irHasZeroCanonicalFadd(ir: []const u8) bool {
    var lines = std.mem.splitScalar(u8, ir, '\n');
    while (lines.next()) |line| {
        if (std.mem.indexOf(u8, line, "fadd <4 x float> ") != null and
            std.mem.indexOf(u8, line, ", zeroinitializer") != null)
            return true;
    }
    return false;
}

/// Enforces that every shader referencing any HINTv2 formula decode (`decode8_scale_shift`,
/// `decode16_canonical`, `decode32_bf16_u4`, `decode8_scale_shift_raw`, `decode16_raw`,
/// `unpack16_i8`) compiles without fast math (`.mlx_safe` or `.precise`), and that every active
/// canonical `+0.0f` caller preserves `fadd <4 x float> ..., zeroinitializer` in AIR.
fn checkDecodeScaleShiftSafeMath(msl: []const u8, math_mode: MathMode, ir: []const u8) !void {
    const calls_4b = mslCallsOutsideHeader(msl, &DECODE_SCALE_SHIFT_CALLS_4B);
    const calls_plane = mslCallsOutsideHeader(msl, &DECODE_SCALE_SHIFT_CALLS_PLANE);
    const calls_raw = mslCallsOutsideHeader(msl, &DECODE_SCALE_SHIFT_CALLS_RAW);
    if (!calls_4b and !calls_plane and !calls_raw) return;
    if (math_mode != .mlx_safe and math_mode != .precise) {
        return error.DecodeScaleShiftRequiresSafeMath;
    }
    if (mslActiveCanonicalDecode(msl, calls_4b, calls_plane) and !irHasZeroCanonicalFadd(ir)) {
        return error.DecodeScaleShiftZeroAddEliminated;
    }
}

fn checkDecodeScaleShiftSafeMathFile(
    allocator: std.mem.Allocator,
    io: std.Io,
    src_path: []const u8,
    math_mode: MathMode,
    ir: []const u8,
) !void {
    const msl = try std.Io.Dir.cwd().readFileAlloc(io, src_path, allocator, .limited(MAX_SRC_BYTES));
    defer allocator.free(msl);
    try checkDecodeScaleShiftSafeMath(msl, math_mode, ir);
}

test "turbonax-air-check: decode8_scale_shift requires safe math mode and preserves +0.0f fadd" {
    const hdr_only_msl =
        \\#ifndef TNX_HINT4V2_HALFBITS_DECODE_QKH_HPP
        \\static void decode8_scale_shift(uint w, float s, float d, float4& wa, float4& wb) { wa += 0.0f; }
        \\#endif // TNX_HINT4V2_HALFBITS_DECODE_QKH_HPP
        \\void other_kernel() { }
        \\namespace qs_gen__demo { using L = OtherCore; }
    ;
    // Header definition alone with no outside call is allowed in any math mode.
    try checkDecodeScaleShiftSafeMath(hdr_only_msl, .fast, "define void @k() { ret void }");

    // `_raw` and `unpack16_i8` callers (Coop / Unpack for HINT4/5/6v2) MUST compile with safe math,
    // without requiring a `+0.0f` canonical fadd (their output is converted directly to int8).
    const raw_unpack_msl =
        \\#ifndef TNX_HINT4V2_HALFBITS_DECODE_QKH_HPP
        \\static void unpack16_i8(uint w, float s, float d) {}
        \\#endif // TNX_HINT4V2_HALFBITS_DECODE_QKH_HPP
        \\void unpack_kernel() { HalfBitsPlaneDecode<5u>::unpack16_i8(p, s, d); }
        \\namespace qs_gen__demo { using L = Hint5v2UnpackG16Core; }
    ;
    try checkDecodeScaleShiftSafeMath(raw_unpack_msl, .mlx_safe, "define void @k() { ret void }");
    try std.testing.expectError(error.DecodeScaleShiftRequiresSafeMath, checkDecodeScaleShiftSafeMath(raw_unpack_msl, .fast, "define void @k() { ret void }"));
    try std.testing.expectError(error.DecodeScaleShiftRequiresSafeMath, checkDecodeScaleShiftSafeMath(raw_unpack_msl, .relaxed, "define void @k() { ret void }"));

    const active_msl =
        \\#ifndef TNX_HINT4V2_HALFBITS_DECODE_QKH_HPP
        \\static void decode8_scale_shift(uint w, float s, float d, float4& wa, float4& wb) { wa += 0.0f; }
        \\#endif // TNX_HINT4V2_HALFBITS_DECODE_QKH_HPP
        \\void loader() { HalfBitsDecode::decode16_scale_shift(pw, s, d, w0, w1, w2, w3); }
        \\namespace qs_gen__demo { using L = Hint4v2ColdS1Loader; }
    ;
    const good_ir = "  %12 = fadd <4 x float> %11, zeroinitializer\n";
    const bad_ir = "  %12 = fmul <4 x float> %11, %10\n";

    // Safe math mode + preserved fadd passes.
    try checkDecodeScaleShiftSafeMath(active_msl, .mlx_safe, good_ir);
    try checkDecodeScaleShiftSafeMath(active_msl, .precise, good_ir);

    // Fast/relaxed math modes fail closed even if IR contains fadd.
    try std.testing.expectError(error.DecodeScaleShiftRequiresSafeMath, checkDecodeScaleShiftSafeMath(active_msl, .fast, good_ir));
    try std.testing.expectError(error.DecodeScaleShiftRequiresSafeMath, checkDecodeScaleShiftSafeMath(active_msl, .relaxed, good_ir));

    // Eliminated +0.0f fadd in active Hint4v2 caller fails closed.
    try std.testing.expectError(error.DecodeScaleShiftZeroAddEliminated, checkDecodeScaleShiftSafeMath(active_msl, .mlx_safe, bad_ir));

    // Active 2D trunk canonical callers (GEMV, Q2 Rerank, Unified SharedDecoder) enforce +0.0f fadd,
    // while raw int8 unpackers (`Hint4v2ToQ2G64Loader`) require safe math without dead +0.0f fadd.
    const trunk_gemv_msl =
        \\void loader() { HalfBitsPlaneDecode<4u>::decode16_canonical(pw, sel, w0, w1, w2, w3); }
        \\namespace qs_gen__demo { using W = Hint4v2GemvWeightLoader; }
    ;
    try checkDecodeScaleShiftSafeMath(trunk_gemv_msl, .mlx_safe, good_ir);
    try std.testing.expectError(error.DecodeScaleShiftZeroAddEliminated, checkDecodeScaleShiftSafeMath(trunk_gemv_msl, .mlx_safe, bad_ir));
    const trunk_shared_msl =
        \\void loader() { HalfBitsPlaneDecode<6u>::decode16_canonical(pw, sel, w0, w1, w2, w3); }
        \\namespace qs_gen__demo { using S = MoeHint6v2S16D16SharedDecoder; }
    ;
    try checkDecodeScaleShiftSafeMath(trunk_shared_msl, .mlx_safe, good_ir);
    try std.testing.expectError(error.DecodeScaleShiftZeroAddEliminated, checkDecodeScaleShiftSafeMath(trunk_shared_msl, .mlx_safe, bad_ir));
    const q2_unpack_msl =
        \\void rerank_unused() { HalfBitsPlaneDecode<4u>::decode16_canonical(pw, sel, w0, w1, w2, w3); }
        \\void quant_active() { HalfBitsPlaneDecode<4u>::unpack16_i8(pw, sel); }
        \\namespace qs_gen__demo { using L = Hint4v2ToQ2G64Loader; }
    ;
    try checkDecodeScaleShiftSafeMath(q2_unpack_msl, .mlx_safe, bad_ir);
    try std.testing.expectError(error.DecodeScaleShiftRequiresSafeMath, checkDecodeScaleShiftSafeMath(q2_unpack_msl, .fast, bad_ir));

    // Sibling non-Hint4v2 graph that includes the same header still requires safe math mode,
    // without requiring a dead +0.0f fadd in its AIR.
    const sibling_msl =
        \\void loader() { HalfBitsDecode::decode8_scale_shift_bf16_u4(w, s, d); }
        \\namespace qs_gen__demo { using L = Hint4lHotS1Loader; }
    ;
    try checkDecodeScaleShiftSafeMath(sibling_msl, .mlx_safe, bad_ir);
    try std.testing.expectError(error.DecodeScaleShiftRequiresSafeMath, checkDecodeScaleShiftSafeMath(sibling_msl, .fast, bad_ir));
}

test "turbonax-air-check: extractNormalizedKernelModuleIr catches LUT global and FC metadata mutations" {
    const a = std.testing.allocator;
    const base_ir =
        \\@_ZL26TNX_MOEU_HINT4_LUT_G16_F32 = internal addrspace(2) constant [2 x float] [float -3.600000e+01, float -2.700000e+01]
        \\@_Z16tnx_fc_moeu_s1_k.MTL_FC_INIT_0_j = constant i32 undef, section "air.fc_initializer", align 4
        \\@llvm.global_ctors = appending global [1 x { i32, void ()*, i8* }] [{ i32, void ()*, i8* } { i32 65535, void ()* @_GLOBAL__sub_I_a.metal, i8* null }]
        \\define void @qs_fus__demo() #0 {
        \\  %p = getelementptr [2 x float], [2 x float] addrspace(2)* @_ZL26TNX_MOEU_HINT4_LUT_G16_F32, i32 0, i32 0
        \\  ret void
        \\}
        \\attributes #0 = { nounwind }
        \\!air.compile_options = !{!1}
        \\!air.function_constants = !{!2}
        \\!1 = !{!"air.compile.fast_math_disable"}
        \\!2 = !{i32 addrspace(2)* @_Z16tnx_fc_moeu_s1_k.MTL_FC_INIT_0_j, !"uint", !"tnx_fc_moeu_s1_k", i32 0}
        \\
    ;
    const same_diff_tmp = try std.mem.replaceOwned(u8, a, base_ir, "_GLOBAL__sub_I_a.metal", "_GLOBAL__sub_I_b.metal");
    defer a.free(same_diff_tmp);
    const lut_mut = try std.mem.replaceOwned(u8, a, base_ir, "-3.600000e+01", "-3.700000e+01");
    defer a.free(lut_mut);
    const fc_mut = try std.mem.replaceOwned(u8, a, base_ir, "i32 0}", "i32 99}");
    defer a.free(fc_mut);

    const n0 = try extractNormalizedKernelModuleIr(a, base_ir, "qs_fus__demo");
    defer a.free(n0);
    const n_same = try extractNormalizedKernelModuleIr(a, same_diff_tmp, "qs_fus__demo");
    defer a.free(n_same);
    const n_lut = try extractNormalizedKernelModuleIr(a, lut_mut, "qs_fus__demo");
    defer a.free(n_lut);
    const n_fc = try extractNormalizedKernelModuleIr(a, fc_mut, "qs_fus__demo");
    defer a.free(n_fc);

    try std.testing.expectEqualStrings(n0, n_same);
    try std.testing.expect(!std.mem.eql(u8, n0, n_lut));
    try std.testing.expect(!std.mem.eql(u8, n0, n_fc));
}

test "turbonax-air-check: verbatim main 9dbc4e5b and e0f2f941 generated .metal references match pinned SHA-256s" {
    const a = std.testing.allocator;
    for (MOE_BM64_VERBATIM_MAIN_PROOFS) |proof| {
        const full = try buildVerbatimMainMetal(a, MAIN_9DBC4E5B_QS_KERNEL_PREFIX, proof.ref_body);
        defer a.free(full);
        var digest: [32]u8 = undefined;
        std.crypto.hash.sha2.Sha256.hash(full, &digest, .{});
        const hex = std.fmt.bytesToHex(digest, .lower);
        try std.testing.expectEqualStrings(&proof.expected_full_sha256, &hex);
        try std.testing.expect(std.mem.indexOf(u8, proof.ref_body, proof.mut_needle) != null);
    }
    for (GDN_UNIFIED_VERBATIM_MAIN_PROOFS) |proof| {
        const full = try buildVerbatimMainMetal(a, MAIN_E0F2F941_GDN_PREFIX, proof.ref_body);
        defer a.free(full);
        var digest: [32]u8 = undefined;
        std.crypto.hash.sha2.Sha256.hash(full, &digest, .{});
        const hex = std.fmt.bytesToHex(digest, .lower);
        try std.testing.expectEqualStrings(&proof.expected_full_sha256, &hex);
        try std.testing.expect(std.mem.indexOf(u8, proof.ref_body, proof.mut_needle) != null);
    }
}
