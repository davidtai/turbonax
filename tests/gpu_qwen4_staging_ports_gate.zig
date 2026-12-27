// SPDX-License-Identifier: Apache-2.0
//! GPU 0-ULP Parity (against SHA-256-pinned verbatim `b07cbc0f` v1 MSL & cross-encoder checks),
//! f64/CPU Oracles, Guarded Sentinels, & Core-Math/Precision/Order Mutant Gate for the Qwen4
//! staging-retirement ports across `turbonax_quant`, `turbonax_gdn`, `turbonax_hc`, and `turbonax_nax_int8`:
//!   0. SHA-256 verification of the 7 vendored verbatim `b07cbc0f` + `quicksilver@7f02a5b5` headers
//!   1. `turbonax_quant.encodeHint8Rot` (0-ULP bit-exact vs verbatim `b07cbc0f` + f64 oracle, `K=256..16640`, Qwen4 shapes, `{bf16,f16,f32}`)
//!   2. `turbonax_quant.encodeQuantB256` (`.generic` & `.auto`, arbitrary `K % 256 == 0`, custom `floor_s`, 0-ULP vs specialized)
//!   3. `turbonax_gdn.encodeNormGateRotGeneric` (arbitrary even `HV`, `M`, standalone & joined `z`, 0-ULP vs `encodeNormGateRot`)
//!   4. `turbonax_gdn.encodeNormGateQuant` (arbitrary even `HV`, `M`, `z_off`, `floor_s`, 0-ULP vs `encodeNormGateQuantPrefill`)
//!   5. `turbonax_gdn.encodeBf16GdnNormGate` (0-ULP Stock MLX F1/F8 across all 65,536 BF16 patterns + O3/O5 + Qwen4 `HV=32, D=128` + RED witness on buggy `b07cbc0f` v1)
//!   6. `turbonax_gdn.encodeGdnChunk` (0-ULP bit-exact `y` & `state` vs verbatim `b07cbc0f` + f64 oracle, `d_per_lane 1..8` & Qwen4 `T=1/8/64, HK=16, HV=32, d=64/128/256`)
//!   7. `turbonax_hc.encodePleConv` (0-ULP Stock MLX 4-round BF16 F1/F8 across all 65,536 BF16 patterns + `next_state` 0-ULP vs `b07cbc0f` + Qwen4 `C=2048` + RED witness on buggy `b07cbc0f` v1)
//!   8. `turbonax_hc.encodeHcMix` (0-ULP bit-exact `h_next` & `mixed_out` vs verbatim `b07cbc0f` + f64 oracle, `HC=2/4, H=193/2048`)
//!   9. Compiled GPU mutants (core-math + F1/F8 + 4 RNE-vs-truncation + 1 GdnChunk sum-order = 16 mutants killed)
//!  10. `turbonax_nax_int8.moe_det_i32` generic DET5 hash build (`cnt=0, 64, 200_000, overflow`) + plain/shared finalize vs exact CPU oracle.

const std = @import("std");
const qs = @import("quicksilver");
const quant = @import("turbonax_quant");
const gdn = @import("turbonax_gdn");
const hc = @import("turbonax_hc");
const nax_int8 = @import("turbonax_nax_int8");
const fusion_gen = @import("turbonax_fusion_generated");
const harness = @import("gpu_gate_harness.zig");
const f64_ref = @import("w8a8_block_f64");

fn checkGuardTail(gt: harness.GuardedTensor) !void {
    switch (gt.dtype) {
        .bfloat16, .float16 => {
            const want: u16 = if (gt.is_v2) harness.SENTINEL_BF16_V2 else harness.SENTINEL_BF16_V1;
            for (gt.raw.hostSlice(u16).?[gt.elems..]) |v| if (v != want) return error.GuardTailCorrupted;
        },
        .float32 => {
            const want: u32 = if (gt.is_v2) harness.SENTINEL_F32_BITS_V2 else harness.SENTINEL_F32_BITS_V1;
            for (gt.raw.hostSlice(u32).?[gt.elems..]) |v| if (v != want) return error.GuardTailCorrupted;
        },
        .int8 => {
            const want: i8 = if (gt.is_v2) harness.SENTINEL_I8_V2 else harness.SENTINEL_I8_V1;
            for (gt.raw.hostSlice(i8).?[gt.elems..]) |v| if (v != want) return error.GuardTailCorrupted;
        },
        else => return error.UnsupportedDType,
    }
}

fn f32ToF16Bits(x: f32) u16 {
    const h: f16 = @floatCast(x);
    return @bitCast(h);
}

fn bf16UlpDiff(a: u16, b: u16) u16 {
    if (a == b) return 0;
    const sa = a >> 15;
    const sb = b >> 15;
    if (sa != sb) {
        const ma = a & 0x7FFF;
        const mb = b & 0x7FFF;
        return ma +| mb;
    }
    return if (a > b) a - b else b - a;
}

fn f32UlpDiff(a: f32, b: f32) u32 {
    const ua: u32 = @bitCast(a);
    const ub: u32 = @bitCast(b);
    if (ua == ub) return 0;
    const sa = ua >> 31;
    const sb = ub >> 31;
    if (sa != sb) {
        return (ua & 0x7FFFFFFF) +| (ub & 0x7FFFFFFF);
    }
    return if (ua > ub) ua - ub else ub - ua;
}

/// Apple Silicon Metal GPU FP32/BF16 arithmetic executes in DAZ/FTZ mode:
/// non-zero subnormals (`0 < |x| < 2^-126`) flush to signed zero on input and output.
fn metalFtzF32(x: f32) f32 {
    const bits: u32 = @bitCast(x);
    const abs_bits = bits & 0x7FFF_FFFF;
    if (abs_bits > 0 and abs_bits < 0x0080_0000) {
        return @bitCast(bits & 0x8000_0000);
    }
    return x;
}

fn f32ToBf16BitsMetalFtz(x: f32) u16 {
    return harness.f32ToBf16Bits(metalFtzF32(x));
}

/// Exact stock MLX `Sigmoid<bfloat>` step-by-step rounding on Apple Silicon Metal GPU (DAZ/FTZ).
/// Matches `sigtab[65536]` on all 65,533 non-subnormal-output patterns (all 1,089 F8 normal diffs)
/// and flushes the 3 subnormal outputs (`0xC2AF..0xC2B1`, `1/den < 2^-126`) to `0.0` matching AGX hardware.
fn mlxSigmoidBf16Bits(bits: u16) u16 {
    if ((bits & 0x7FFF) > 0x7F80) return 0x7FC0;
    const x = metalFtzF32(harness.bf16BitsToF32(bits));
    const ex = harness.bf16BitsToF32(f32ToBf16BitsMetalFtz(@exp(@abs(x))));
    const den = harness.bf16BitsToF32(f32ToBf16BitsMetalFtz(1.0 + ex));
    const sy = f32ToBf16BitsMetalFtz(1.0 / den);
    if (x < 0.0) return sy;
    return f32ToBf16BitsMetalFtz(1.0 - harness.bf16BitsToF32(sy));
}

fn pleEpilogueStockBf16(acc: f32, gv_bits: u16, stm_bits: u16) u16 {
    const conv_bits = f32ToBf16BitsMetalFtz(acc);
    const sig_bits = mlxSigmoidBf16Bits(conv_bits);
    const conv_act = f32ToBf16BitsMetalFtz(metalFtzF32(harness.bf16BitsToF32(conv_bits)) * metalFtzF32(harness.bf16BitsToF32(sig_bits)));
    const addend = f32ToBf16BitsMetalFtz(metalFtzF32(harness.bf16BitsToF32(gv_bits)) + metalFtzF32(harness.bf16BitsToF32(conv_act)));
    return f32ToBf16BitsMetalFtz(metalFtzF32(harness.bf16BitsToF32(stm_bits)) + metalFtzF32(harness.bf16BitsToF32(addend)));
}

fn gdnNormGateStockBf16(yv: f32, inv_rms: f32, nw_bits: u16, z_bits: u16) u16 {
    const y_scaled = f32ToBf16BitsMetalFtz(metalFtzF32(yv) * metalFtzF32(inv_rms));
    const y_norm = f32ToBf16BitsMetalFtz(metalFtzF32(harness.bf16BitsToF32(nw_bits)) * metalFtzF32(harness.bf16BitsToF32(y_scaled)));
    const sig_bits = mlxSigmoidBf16Bits(z_bits);
    return f32ToBf16BitsMetalFtz(metalFtzF32(harness.bf16BitsToF32(y_norm)) * metalFtzF32(harness.bf16BitsToF32(sig_bits)));
}

fn fwht256F64(buf: *[256]f64) void {
    var len: usize = 1;
    while (len < 256) : (len <<= 1) {
        var i: usize = 0;
        while (i < 256) : (i += len * 2) {
            for (0..len) |j| {
                const u = buf[i + j];
                const v = buf[i + j + len];
                buf[i + j] = u + v;
                buf[i + j + len] = u - v;
            }
        }
    }
    for (buf) |*x| x.* *= 0.0625;
}

fn runMutatedPatch(
    allocator: std.mem.Allocator,
    src: []const u8,
    needle: []const u8,
    repl: []const u8,
) ![]u8 {
    const first = std.mem.indexOf(u8, src, needle) orelse return error.MutantNeedleNotFound;
    if (std.mem.indexOfPos(u8, src, first + 1, needle) != null) return error.MutantNeedleNotUnique;
    return std.mem.replaceOwned(u8, allocator, src, needle, repl);
}

// ============================================================================
// Verbatim `b07cbc0f` v1 MSL Anchor (SHA-256 pinned, zero module dependency)
// ============================================================================

const V1Pin = struct {
    name: []const u8,
    bytes: []const u8,
    sha256_hex: [64]u8,
};

const V1_QS_KERNEL_H = @embedFile("data/v1_b07cbc0f/qs_kernel.h");
const V1_NAX_INT8_LUTS_H = @embedFile("data/v1_b07cbc0f/nax_int8_luts.qkh.hpp");
const V1_QWEN4_INT8_EPI_H = @embedFile("data/v1_b07cbc0f/qwen4_int8_epilogues.qkh.hpp");
const V1_QWEN4_BF16_EPI_H = @embedFile("data/v1_b07cbc0f/qwen4_bf16_epilogues.qkh.hpp");
const V1_GDN_CHUNK_H = @embedFile("data/v1_b07cbc0f/gdn_chunk.qkh.hpp");
const V1_PLE_H = @embedFile("data/v1_b07cbc0f/ple.qkh.hpp");
const V1_HC_H = @embedFile("data/v1_b07cbc0f/hc.qkh.hpp");

const V1_B07CBC0F_PINS = [_]V1Pin{
    .{
        .name = "quicksilver@7f02a5b5:packages/groups/common/include/qs_kernel.h",
        .bytes = V1_QS_KERNEL_H,
        .sha256_hex = "587b72b8b506395c98cd4bdaab9f901fb754dfdef9fc22c30711bb1c2e16a7dc".*,
    },
    .{
        .name = "turbonax@b07cbc0f:groups/nax_int8/kernels/nax_int8_luts.qkh.hpp",
        .bytes = V1_NAX_INT8_LUTS_H,
        .sha256_hex = "60f2753756a86e6743d43729eb2cc12c7cd75fc9217b9365fb8bd4473c879fd6".*,
    },
    .{
        .name = "turbonax@b07cbc0f:groups/qwen4/kernels/int8/qwen4_int8_epilogues.qkh.hpp",
        .bytes = V1_QWEN4_INT8_EPI_H,
        .sha256_hex = "6ff7ded7997a77ae2c7bec293307c0ff58016dec5773d77913993a6f216f1950".*,
    },
    .{
        .name = "turbonax@b07cbc0f:groups/qwen4/kernels/bf16/qwen4_bf16_epilogues.qkh.hpp",
        .bytes = V1_QWEN4_BF16_EPI_H,
        .sha256_hex = "eca1405497603e944dc8975c45036736cd37df5af7dbcf4accd1e8962a8a9b96".*,
    },
    .{
        .name = "turbonax@b07cbc0f:groups/qwen4/kernels/shared/gdn_chunk.qkh.hpp",
        .bytes = V1_GDN_CHUNK_H,
        .sha256_hex = "04d9c42a7ee1bdea78949204645c2019390b6ae0d8f441e66a6acf993f600538".*,
    },
    .{
        .name = "turbonax@b07cbc0f:groups/qwen4/kernels/shared/ple.qkh.hpp",
        .bytes = V1_PLE_H,
        .sha256_hex = "7b2fb52001e99bd891d9a6bc5c1bfba8abb39176cacb898465c09e43888232a5".*,
    },
    .{
        .name = "turbonax@b07cbc0f:groups/qwen4/kernels/shared/hc.qkh.hpp",
        .bytes = V1_HC_H,
        .sha256_hex = "2f2ce84ffb2e05c1ddd6d94f60e553ef93acfb3dff9ced4382782973e99b08ba".*,
    },
};

fn verifyV1B07cbc0fPins() !void {
    for (V1_B07CBC0F_PINS) |pin| {
        var digest: [32]u8 = undefined;
        std.crypto.hash.sha2.Sha256.hash(pin.bytes, &digest, .{});
        const got = std.fmt.bytesToHex(digest, .lower);
        if (!std.mem.eql(u8, &got, &pin.sha256_hex)) {
            std.debug.print("[V1-PIN FAIL] {s}: got={s} want={s}\n", .{ pin.name, &got, &pin.sha256_hex });
            return error.V1SourceDigestMismatch;
        }
    }
}

const V1Hint8RotMsl = V1_QS_KERNEL_H ++
    \\
    \\#define QS_HINT4_LUT_G16_DEFINED 1
    \\#define QS_HINT4_LUT_G32_DEFINED 1
    \\#define QS_MXFP4_E2M1_X2_I8_DEFINED 1
    \\#define QS_MXFP4_BYTE_TO_I8X2_DEFINED 1
    \\#define QS_HINT4_LUT_G16_M8_DEFINED 1
    \\
++ V1_NAX_INT8_LUTS_H ++ "\n" ++ V1_QWEN4_INT8_EPI_H ++
    \\
    \\struct V1H256RotParams { qs_u32 qs__op_m_rows; qs_u32 qs__op_k_dim; };
    \\template <typename OutT>
    \\struct V1H256RotBindings { const device qs_bf16* qs__op_x_in; device OutT* qs__op_x_rot_out; };
    \\template <typename OutT, typename StoreT>
    \\struct V1H256RotBinding {
    \\    typedef ::qs_hooks::H256ActLoader in_t;
    \\    typedef StoreT store_t;
    \\    typedef V1H256RotBindings<OutT> BindingsT;
    \\    struct Coord { qs_u32 row_idx; qs_u32 col_idx; };
    \\    struct StoreCtx { device OutT* qs__op_x_rot_out; qs_u32 row_idx; qs_u32 col_idx; };
    \\    static QS_DEVICE QS_FORCEINLINE OutT eval_store(float v, QS_CONST_REF(BindingsT) b, QS_PARAM_REF(V1H256RotParams), Coord c) {
    \\        StoreCtx ctx = { b.qs__op_x_rot_out, c.row_idx, c.col_idx };
    \\        return store_t::apply(v, ctx);
    \\    }
    \\};
    \\QS_KERNEL v1_b07cbc0f_hint8_rot_bf16(
    \\    QS_BUF_IN(qs_bf16, x, 0),
    \\    QS_BUF_OUT(qs_bf16, y, 1),
    \\    QS_PARAM(V1H256RotParams, p, 2)
    \\    QS_METAL_MIN_ATTRS
    \\) {
    \\    V1H256RotBindings<qs_bf16> b = { x, y };
    \\    ::qs_cores::Fwht256BlockCore::template run<V1H256RotBinding<qs_bf16, ::qs_hooks::Fwht256StoreBf16>>(b, p QS_METAL_MIN_PASS_ATTRS);
    \\}
    \\QS_KERNEL v1_b07cbc0f_hint8_rot_f16(
    \\    QS_BUF_IN(qs_bf16, x, 0),
    \\    QS_BUF_OUT(qs_f16, y, 1),
    \\    QS_PARAM(V1H256RotParams, p, 2)
    \\    QS_METAL_MIN_ATTRS
    \\) {
    \\    V1H256RotBindings<qs_f16> b = { x, y };
    \\    ::qs_cores::Fwht256BlockCore::template run<V1H256RotBinding<qs_f16, ::qs_hooks::Fwht256StoreF16>>(b, p QS_METAL_MIN_PASS_ATTRS);
    \\}
    \\QS_KERNEL v1_b07cbc0f_hint8_rot_f32(
    \\    QS_BUF_IN(qs_bf16, x, 0),
    \\    QS_BUF_OUT(float, y, 1),
    \\    QS_PARAM(V1H256RotParams, p, 2)
    \\    QS_METAL_MIN_ATTRS
    \\) {
    \\    V1H256RotBindings<float> b = { x, y };
    \\    ::qs_cores::Fwht256BlockCore::template run<V1H256RotBinding<float, ::qs_hooks::Fwht256StoreF32>>(b, p QS_METAL_MIN_PASS_ATTRS);
    \\}
    \\
;

const V1Bf16GdnNormGateMsl = V1_QS_KERNEL_H ++ "\n" ++ V1_QWEN4_BF16_EPI_H ++
    \\
    \\struct V1Bf16GdnParams { qs_u32 qs__op_m_rows; qs_u32 qs__op_hv; qs_u32 qs__op_head_dim; float qs__op_eps; };
    \\struct V1Bf16GdnBindings { const device qs_bf16* qs__op_y_in; const device qs_bf16* qs__op_z_in; const device qs_bf16* qs__op_norm_w; device qs_bf16* qs__op_y_out; };
    \\struct V1Bf16GdnBinding {
    \\    typedef ::qs_hooks::Qwen4Bf16GdnLoader in_t;
    \\    typedef ::qs_hooks::Qwen4Bf16GdnStore store_t;
    \\    struct Coord { qs_u32 col_idx; };
    \\    struct InCtx { const device qs_bf16* qs__op_y_in; qs_u32 col_idx; };
    \\    struct StoreCtx { device qs_bf16* qs__op_y_out; qs_u32 col_idx; };
    \\    static QS_DEVICE QS_FORCEINLINE qs_bf16 eval_in(QS_CONST_REF(V1Bf16GdnBindings) b, QS_PARAM_REF(V1Bf16GdnParams), Coord c) {
    \\        InCtx ctx = { b.qs__op_y_in, c.col_idx };
    \\        return in_t::apply(ctx);
    \\    }
    \\    static QS_DEVICE QS_FORCEINLINE qs_bf16 eval_store(float v, QS_CONST_REF(V1Bf16GdnBindings) b, QS_PARAM_REF(V1Bf16GdnParams), Coord c) {
    \\        StoreCtx ctx = { b.qs__op_y_out, c.col_idx };
    \\        return store_t::apply(v, ctx);
    \\    }
    \\};
    \\QS_KERNEL v1_b07cbc0f_bf16_gdn_norm_gate(
    \\    QS_BUF_IN(qs_bf16, qs__op_y_in, 0),
    \\    QS_BUF_IN(qs_bf16, qs__op_z_in, 1),
    \\    QS_BUF_IN(qs_bf16, qs__op_norm_w, 2),
    \\    QS_BUF_OUT(qs_bf16, qs__op_y_out, 3),
    \\    QS_PARAM(V1Bf16GdnParams, qs__params, 4)
    \\    QS_METAL_MIN_ATTRS
    \\) {
    \\    V1Bf16GdnBindings qs__b = { qs__op_y_in, qs__op_z_in, qs__op_norm_w, qs__op_y_out };
    \\    ::qs_cores::Qwen4Bf16GdnNormGateCore::template run<V1Bf16GdnBinding>(qs__b, qs__params QS_METAL_MIN_PASS_ATTRS);
    \\}
    \\
;

const V1GdnChunkMsl = V1_QS_KERNEL_H ++ "\n" ++ V1_GDN_CHUNK_H ++
    \\
    \\struct V1GdnChunkParams { qs_u32 qs__op_b_cnt; qs_u32 qs__op_seq_len; qs_u32 qs__op_hk; qs_u32 qs__op_hv; qs_u32 qs__op_dk; qs_u32 qs__op_dv; };
    \\struct V1GdnChunkBindings { const device qs_bf16* qs__op_q_in; const device qs_bf16* qs__op_k_in; const device qs_bf16* qs__op_v_in; const device float* qs__op_g_in; const device float* qs__op_beta_in; device float* qs__op_state_io; device qs_bf16* qs__op_y_out; };
    \\struct V1GdnChunkBinding {
    \\    typedef ::qs_hooks::GdnChunkLoader in_t;
    \\    typedef ::qs_hooks::GdnChunkStateStore store_t;
    \\    struct Coord { qs_u32 col_idx; };
    \\    struct InCtx { const device qs_bf16* qs__op_q_in; qs_u32 col_idx; };
    \\    static QS_DEVICE QS_FORCEINLINE qs_bf16 eval_in(QS_CONST_REF(V1GdnChunkBindings) b, QS_PARAM_REF(V1GdnChunkParams), Coord c) {
    \\        InCtx ctx = { b.qs__op_q_in, c.col_idx };
    \\        return in_t::apply(ctx);
    \\    }
    \\};
    \\QS_KERNEL v1_b07cbc0f_gdn_chunk_inplace(
    \\    QS_BUF_IN(qs_bf16, qs__op_q_in, 0),
    \\    QS_BUF_IN(qs_bf16, qs__op_k_in, 1),
    \\    QS_BUF_IN(qs_bf16, qs__op_v_in, 2),
    \\    QS_BUF_IN(float, qs__op_g_in, 3),
    \\    QS_BUF_IN(float, qs__op_beta_in, 4),
    \\    QS_BUF_OUT(float, qs__op_state_io, 5),
    \\    QS_BUF_OUT(qs_bf16, qs__op_y_out, 6),
    \\    QS_PARAM(V1GdnChunkParams, qs__params, 7)
    \\    QS_METAL_MIN_ATTRS
    \\) {
    \\    V1GdnChunkBindings qs__b = { qs__op_q_in, qs__op_k_in, qs__op_v_in, qs__op_g_in, qs__op_beta_in, qs__op_state_io, qs__op_y_out };
    \\    ::qs_cores::GdnChunkInplaceCore::template run<V1GdnChunkBinding>(qs__b, qs__params QS_METAL_MIN_PASS_ATTRS);
    \\}
    \\
;

const V1PleConvMsl = V1_QS_KERNEL_H ++ "\n" ++ V1_PLE_H ++
    \\
    \\struct V1PleConvParams { qs_u32 qs__op_b_cnt; qs_u32 qs__op_seq_len; qs_u32 qs__op_c_tot; qs_u32 qs__op_k_size; qs_u32 qs__op_dilation; qs_u32 qs__op_has_prev; };
    \\struct V1PleConvBindings { const device qs_bf16* qs__op_gvn_in; const device qs_bf16* qs__op_prev_state; const device qs_bf16* qs__op_conv_w; const device qs_bf16* qs__op_gv_in; const device qs_bf16* qs__op_stream_in; device qs_bf16* qs__op_out; device qs_bf16* qs__op_next_state; };
    \\struct V1PleConvBinding {
    \\    typedef ::qs_hooks::PleConvLoader in_t;
    \\    typedef ::qs_hooks::PleConvStore store_t;
    \\    struct Coord { qs_u32 col_idx; };
    \\    struct InCtx { const device qs_bf16* qs__op_gvn_in; qs_u32 col_idx; };
    \\    static QS_DEVICE QS_FORCEINLINE qs_bf16 eval_in(QS_CONST_REF(V1PleConvBindings) b, QS_PARAM_REF(V1PleConvParams), Coord c) {
    \\        InCtx ctx = { b.qs__op_gvn_in, c.col_idx };
    \\        return in_t::apply(ctx);
    \\    }
    \\};
    \\QS_KERNEL v1_b07cbc0f_ple_conv(
    \\    QS_BUF_IN(qs_bf16, qs__op_gvn_in, 0),
    \\    QS_BUF_IN(qs_bf16, qs__op_prev_state, 1),
    \\    QS_BUF_IN(qs_bf16, qs__op_conv_w, 2),
    \\    QS_BUF_IN(qs_bf16, qs__op_gv_in, 3),
    \\    QS_BUF_IN(qs_bf16, qs__op_stream_in, 4),
    \\    QS_BUF_OUT(qs_bf16, qs__op_out, 5),
    \\    QS_BUF_OUT(qs_bf16, qs__op_next_state, 6),
    \\    QS_PARAM(V1PleConvParams, qs__params, 7)
    \\    QS_METAL_MIN_ATTRS
    \\) {
    \\    V1PleConvBindings qs__b = { qs__op_gvn_in, qs__op_prev_state, qs__op_conv_w, qs__op_gv_in, qs__op_stream_in, qs__op_out, qs__op_next_state };
    \\    ::qs_cores::PleConvCore::template run<V1PleConvBinding>(qs__b, qs__params QS_METAL_MIN_PASS_ATTRS);
    \\}
    \\
;

const V1HcMixMsl = V1_QS_KERNEL_H ++ "\n" ++ V1_HC_H ++
    \\
    \\struct V1HcMixParams { qs_u32 qs__op_m_rows; qs_u32 qs__op_hc; qs_u32 qs__op_hidden; float qs__op_eps; };
    \\struct V1HcMixBindings { const device qs_bf16* qs__op_h_in; const device qs_bf16* qs__op_branch_out; const device qs_bf16* qs__op_inj_w; const device float* qs__op_mix_w; const device qs_bf16* qs__op_norm_w; device qs_bf16* qs__op_h_next; device qs_bf16* qs__op_mixed_out; };
    \\struct V1HcMixBinding {
    \\    typedef ::qs_hooks::HcMixLoader in_t;
    \\    typedef ::qs_hooks::HcMixStore store_t;
    \\    struct Coord { qs_u32 col_idx; };
    \\    struct InCtx { const device qs_bf16* qs__op_h_in; qs_u32 col_idx; };
    \\    static QS_DEVICE QS_FORCEINLINE qs_bf16 eval_in(QS_CONST_REF(V1HcMixBindings) b, QS_PARAM_REF(V1HcMixParams), Coord c) {
    \\        InCtx ctx = { b.qs__op_h_in, c.col_idx };
    \\        return in_t::apply(ctx);
    \\    }
    \\};
    \\QS_KERNEL v1_b07cbc0f_hc_mix(
    \\    QS_BUF_IN(qs_bf16, qs__op_h_in, 0),
    \\    QS_BUF_IN(qs_bf16, qs__op_branch_out, 1),
    \\    QS_BUF_IN(qs_bf16, qs__op_inj_w, 2),
    \\    QS_BUF_IN(float, qs__op_mix_w, 3),
    \\    QS_BUF_IN(qs_bf16, qs__op_norm_w, 4),
    \\    QS_BUF_OUT(qs_bf16, qs__op_h_next, 5),
    \\    QS_BUF_OUT(qs_bf16, qs__op_mixed_out, 6),
    \\    QS_PARAM(V1HcMixParams, qs__params, 7)
    \\    QS_METAL_MIN_ATTRS
    \\) {
    \\    V1HcMixBindings qs__b = { qs__op_h_in, qs__op_branch_out, qs__op_inj_w, qs__op_mix_w, qs__op_norm_w, qs__op_h_next, qs__op_mixed_out };
    \\    QS_SHARED(qs_u8, qs__tg_smem, 64u) __attribute__((aligned(16)));
    \\    ::qs_cores::HcMixCore::template run<V1HcMixBinding>(qs__b, qs__params, qs__tg_smem QS_METAL_MIN_PASS_ATTRS);
    \\}
    \\
;

const V1AnchorArg = enum(u8) { x };
const V1AnchorRoute = enum(u8) { metal };

fn validateV1AnchorDims(
    facts: *const qs.op_contract.Facts(V1AnchorArg),
    _: void,
) qs.op_contract.Error!qs.op_contract.Need(V1AnchorArg, void) {
    const xf = facts.get(.x) orelse return error.InvalidShape;
    var n: usize = 1;
    for (xf.shape[0..xf.ndim]) |dim| {
        n = try qs.op_contract.checkedMulU64(n, try qs.op_contract.checkedPosDimU32(dim));
    }
    return .{ .dims = {}, .elems = .init(.{ .x = n }) };
}

const V1_B07CBC0F_CONTRACT: qs.op_contract.OpContract(V1AnchorArg, V1AnchorRoute, void, void) = .{
    .args = .init(.{
        .x = .{
            .role = .buffer_ro,
            .required = true,
            .rank = qs.op_contract.Rank.range(1, 4),
            .dtypes = qs.op_contract.DTypeSet.only(.bfloat16),
            .dtype_as = null,
            .layout = .init(.{ .metal = .row_contiguous }),
            .extent = .exact,
            .in_place_with = null,
        },
    }),
    .kernels = .init(.{ .metal = &.{
        "v1_b07cbc0f_hint8_rot_bf16",
        "v1_b07cbc0f_hint8_rot_f16",
        "v1_b07cbc0f_hint8_rot_f32",
        "v1_b07cbc0f_bf16_gdn_norm_gate",
        "v1_b07cbc0f_gdn_chunk_inplace",
        "v1_b07cbc0f_ple_conv",
        "v1_b07cbc0f_hc_mix",
    } }),
    .dims = validateV1AnchorDims,
};

fn v1AnchorTicket(anchor_bf16: qs.Tensor) !qs.op_contract.DispatchTicket {
    const facts: qs.op_contract.Facts(V1AnchorArg) = .init(.{ .x = anchor_bf16.facts() });
    const v = try qs.op_contract.validate(&V1_B07CBC0F_CONTRACT, .metal, &facts, {});
    return v.ticket();
}

// ----------------------------------------------------------------------------
// Real vendored Stock MLX 0.33.0 GPU A/B reference kernels (`.mlx_stock`):
// - `rmsbfloat16`: verbatim `qs.metal_units.get(.kg_ops_rms_norm_mlx).source` (`rms_norm.metal`)
// - `mlx_stock_{sigmoid,mul,add,ple_conv1d}_bf16`: verbatim `qs.metal_units.COMPILED_JIT_PREAMBLE_MSL`
//   (`utils.h`, `bf16.h`, `bf16_math.h`, `unary_ops.h::Sigmoid`, `binary_ops.h::{Multiply,Add}`)
// ----------------------------------------------------------------------------

const STOCK_MLX_REF_CONTRACT: qs.op_contract.OpContract(V1AnchorArg, V1AnchorRoute, void, void) = .{
    .args = .init(.{
        .x = .{
            .role = .buffer_ro,
            .required = true,
            .rank = qs.op_contract.Rank.range(1, 4),
            .dtypes = qs.op_contract.DTypeSet.only(.bfloat16),
            .dtype_as = null,
            .layout = .init(.{ .metal = .row_contiguous }),
            .extent = .exact,
            .in_place_with = null,
        },
    }),
    .kernels = .init(.{ .metal = &.{
        "rmsbfloat16",
        "mlx_stock_sigmoid_bf16",
        "mlx_stock_mul_bf16",
        "mlx_stock_add_bf16",
        "mlx_stock_ple_conv1d_bf16",
    } }),
    .dims = validateV1AnchorDims,
};

fn stockMlxRefTicket(anchor_bf16: qs.Tensor) !qs.op_contract.DispatchTicket {
    const facts: qs.op_contract.Facts(V1AnchorArg) = .init(.{ .x = anchor_bf16.facts() });
    const v = try qs.op_contract.validate(&STOCK_MLX_REF_CONTRACT, .metal, &facts, {});
    return v.ticket();
}

const StockMlxPleConvParams = hc.graphs.PleConvParams;

const StockMlxRefMsl: []const u8 = qs.metal_units.COMPILED_JIT_PREAMBLE_MSL ++
    \\struct StockMlxPleConvParams {
    \\    uint b_cnt;
    \\    uint seq_len;
    \\    uint c_tot;
    \\    uint k_size;
    \\    uint dilation;
    \\    uint has_prev;
    \\};
    \\
    \\[[kernel]] void mlx_stock_sigmoid_bf16(
    \\    const device bfloat16_t* x [[buffer(0)]],
    \\    device bfloat16_t* out [[buffer(1)]],
    \\    constant uint& n [[buffer(2)]],
    \\    uint gid [[thread_position_in_grid]]) {
    \\    if (gid < n) out[gid] = Sigmoid()(x[gid]);
    \\}
    \\
    \\[[kernel]] void mlx_stock_mul_bf16(
    \\    const device bfloat16_t* a [[buffer(0)]],
    \\    const device bfloat16_t* b [[buffer(1)]],
    \\    device bfloat16_t* out [[buffer(2)]],
    \\    constant uint& n [[buffer(3)]],
    \\    uint gid [[thread_position_in_grid]]) {
    \\    if (gid < n) out[gid] = Multiply()(a[gid], b[gid]);
    \\}
    \\
    \\[[kernel]] void mlx_stock_add_bf16(
    \\    const device bfloat16_t* a [[buffer(0)]],
    \\    const device bfloat16_t* b [[buffer(1)]],
    \\    device bfloat16_t* out [[buffer(2)]],
    \\    constant uint& n [[buffer(3)]],
    \\    uint gid [[thread_position_in_grid]]) {
    \\    if (gid < n) out[gid] = Add()(a[gid], b[gid]);
    \\}
    \\
    \\[[kernel]] void mlx_stock_ple_conv1d_bf16(
    \\    const device bfloat16_t* gvn_in [[buffer(0)]],
    \\    const device bfloat16_t* prev_state [[buffer(1)]],
    \\    const device bfloat16_t* conv_w [[buffer(2)]],
    \\    device bfloat16_t* conv_out [[buffer(3)]],
    \\    constant StockMlxPleConvParams& p [[buffer(4)]],
    \\    uint3 gid [[thread_position_in_grid]]) {
    \\    const uint c = gid.x;
    \\    const uint t = gid.y;
    \\    const uint b = gid.z;
    \\    if (b >= p.b_cnt || t >= p.seq_len || c >= p.c_tot) return;
    \\    const uint state_len = (p.k_size - 1u) * p.dilation;
    \\    float acc = 0.0f;
    \\    for (uint k = 0u; k < p.k_size; ++k) {
    \\        const uint idx = t + k * p.dilation;
    \\        float xv = 0.0f;
    \\        if (idx < state_len) {
    \\            if (p.has_prev != 0u) {
    \\                xv = static_cast<float>(prev_state[(size_t(b) * size_t(state_len) + size_t(idx)) * size_t(p.c_tot) + size_t(c)]);
    \\            }
    \\        } else {
    \\            xv = static_cast<float>(gvn_in[(size_t(b) * size_t(p.seq_len) + size_t(idx - state_len)) * size_t(p.c_tot) + size_t(c)]);
    \\        }
    \\        const float wv = static_cast<float>(conv_w[size_t(c) * size_t(p.k_size) + size_t(k)]);
    \\        acc += xv * wv;
    \\    }
    \\    conv_out[(size_t(b) * size_t(p.seq_len) + size_t(t)) * size_t(p.c_tot) + size_t(c)] = static_cast<bfloat16_t>(acc);
    \\}
;

const V1H256RotParams = quant.graphs.QuantRotGenericParams;
const V1Bf16GdnParams = gdn.graphs.Bf16GdnNormGateParams;
const V1GdnChunkParams = gdn.graphs.GdnChunkParams;
const V1PleConvParams = hc.graphs.PleConvParams;
const V1HcMixParams = hc.graphs.HcMixParams;

comptime {
    // Pin exact ABI layout between KGDAG HostParamsType and the verbatim b07cbc0f Metal structs.
    std.debug.assert(@sizeOf(V1H256RotParams) == 8 and @offsetOf(V1H256RotParams, "m_rows") == 0 and @offsetOf(V1H256RotParams, "k_dim") == 4);
    std.debug.assert(@sizeOf(V1Bf16GdnParams) == 16 and @offsetOf(V1Bf16GdnParams, "m_rows") == 0 and @offsetOf(V1Bf16GdnParams, "hv") == 4 and @offsetOf(V1Bf16GdnParams, "head_dim") == 8 and @offsetOf(V1Bf16GdnParams, "eps") == 12);
    std.debug.assert(@sizeOf(V1GdnChunkParams) == 24 and @offsetOf(V1GdnChunkParams, "b_cnt") == 0 and @offsetOf(V1GdnChunkParams, "seq_len") == 4 and @offsetOf(V1GdnChunkParams, "hk") == 8 and @offsetOf(V1GdnChunkParams, "hv") == 12 and @offsetOf(V1GdnChunkParams, "dk") == 16 and @offsetOf(V1GdnChunkParams, "dv") == 20);
    std.debug.assert(@sizeOf(V1PleConvParams) == 24 and @offsetOf(V1PleConvParams, "b_cnt") == 0 and @offsetOf(V1PleConvParams, "seq_len") == 4 and @offsetOf(V1PleConvParams, "c_tot") == 8 and @offsetOf(V1PleConvParams, "k_size") == 12 and @offsetOf(V1PleConvParams, "dilation") == 16 and @offsetOf(V1PleConvParams, "has_prev") == 20);
    std.debug.assert(@sizeOf(V1HcMixParams) == 16 and @offsetOf(V1HcMixParams, "m_rows") == 0 and @offsetOf(V1HcMixParams, "hc") == 4 and @offsetOf(V1HcMixParams, "hidden") == 8 and @offsetOf(V1HcMixParams, "eps") == 12);
}

fn expectBitsExactU16(label: []const u8, v1: []const u16, v2: []const u16) !void {
    try std.testing.expectEqual(v1.len, v2.len);
    for (v1, v2, 0..) |a, b, idx| {
        if (a != b) {
            std.debug.print(
                "[V1-ANCHOR MISMATCH] {s} idx={d}/{d}: v1=0x{x:0>4} ({d:.6}) vs v2=0x{x:0>4} ({d:.6}) ulp={d}\n",
                .{ label, idx, v1.len, a, harness.bf16BitsToF32(a), b, harness.bf16BitsToF32(b), bf16UlpDiff(a, b) },
            );
            return error.BitExactMismatch;
        }
    }
}

fn expectBitsExactU32(label: []const u8, v1: []const u32, v2: []const u32) !void {
    try std.testing.expectEqual(v1.len, v2.len);
    for (v1, v2, 0..) |a, b, idx| {
        if (a != b) {
            const fa: f32 = @bitCast(a);
            const fb: f32 = @bitCast(b);
            std.debug.print(
                "[V1-ANCHOR MISMATCH] {s} idx={d}/{d}: v1=0x{x:0>8} ({d:.6}) vs v2=0x{x:0>8} ({d:.6}) ulp={d}\n",
                .{ label, idx, v1.len, a, fa, b, fb, f32UlpDiff(fa, fb) },
            );
            return error.BitExactMismatch;
        }
    }
}

test "gpu-qwen4-staging-ports-parity: b07cbc0f vendored v1 SHA-256 pins verified" {
    try verifyV1B07cbc0fPins();
    std.debug.print("[STAGING-PORTS] 0/10 b07cbc0f vendored v1 SHA-256 pins (7/7 files): PASS\n", .{});
}

// ============================================================================
// 1. turbonax_quant: encodeHint8Rot (generic runtime-K + K=2048 fast path)
// ============================================================================

test "gpu-qwen4-staging-ports-parity: quant encodeHint8Rot generic K (256..16640) & Qwen4 shapes x {bf16,f16,f32} 0-ULP vs b07cbc0f + f64 oracle" {
    try verifyV1B07cbc0fPins();
    const allocator = std.testing.allocator;
    var ctx = try qs.Context.init(allocator);
    defer ctx.deinit();

    const pso_v1_bf16 = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{ .fn_name_z = "v1_b07cbc0f_hint8_rot_bf16", .msl_source = V1Hint8RotMsl, .math_mode = .mlx_safe });
    const pso_v1_f16 = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{ .fn_name_z = "v1_b07cbc0f_hint8_rot_f16", .msl_source = V1Hint8RotMsl, .math_mode = .mlx_safe });
    const pso_v1_f32 = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{ .fn_name_z = "v1_b07cbc0f_hint8_rot_f32", .msl_source = V1Hint8RotMsl, .math_mode = .mlx_safe });

    const shapes = [_]struct { m: u32, k: u32 }{
        .{ .m = 1, .k = 256 },
        .{ .m = 5, .k = 512 },
        .{ .m = 3, .k = 1024 },
        .{ .m = 1, .k = 2048 }, // Qwen4 decode
        .{ .m = 4, .k = 2048 },
        .{ .m = 32, .k = 2048 }, // Qwen4 prefill
        .{ .m = 2, .k = 4096 },
        .{ .m = 8, .k = 4096 }, // Qwen4 GDN out_proj width
        .{ .m = 2, .k = 16640 }, // exercises SplitMix64 fallback beyond 16384 LUT
    };
    const out_dtypes = [_]qs.DType{ .bfloat16, .float16, .float32 };

    for (shapes) |sh| {
        var arena = try ctx.createArena(16 * 1024 * 1024);
        defer arena.deinit();
        const x = try arena.allocTensor(&.{ @intCast(sh.m), @intCast(sh.k) }, .bfloat16);
        harness.fillDeterministicBf16(x.hostSlice(u16).?, 0x1001 +% sh.k +% sh.m, 1.5);

        for (out_dtypes) |dt| {
            const out_v1 = try harness.allocGuardedTensor(&arena, &.{ @intCast(sh.m), @intCast(sh.k) }, dt, false);
            const out_g = try harness.allocGuardedTensor(&arena, &.{ @intCast(sh.m), @intCast(sh.k) }, dt, true);
            const v1_ticket = try v1AnchorTicket(x);
            const v1_pso = switch (dt) {
                .bfloat16 => pso_v1_bf16,
                .float16 => pso_v1_f16,
                .float32 => pso_v1_f32,
                else => unreachable,
            };
            const v1_p: V1H256RotParams = .{ .m_rows = sh.m, .k_dim = sh.k };

            var cb_enc = try ctx.beginCommandBuffer(false);
            var enc = try cb_enc.beginCompute();
            try enc.bindPipeline(v1_ticket, v1_pso);
            try enc.setTensorReadOnly(x, 0);
            try enc.setTensor(out_v1.view, 1);
            try enc.setValue(V1H256RotParams, &v1_p, 2);
            try enc.launchThreadgroups(v1_ticket, .{ sh.k / 256, (sh.m + 3) / 4, 1 }, .{ 128, 1, 1 });
            const res = try quant.encodeHint8Rot(ctx.dev, &ctx.pipelines, &enc, .{ .x = x, .x_rot = out_g.view });
            enc.end();
            _ = try cb_enc.commitAndWait();
            try checkGuardTail(out_v1);
            try checkGuardTail(out_g);

            if (sh.k == 2048) {
                try std.testing.expect(!std.mem.containsAtLeast(u8, res.graph_name, 1, "generic"));
            } else {
                try std.testing.expect(std.mem.containsAtLeast(u8, res.graph_name, 1, "generic"));
            }

            // 0-ULP bit-exact check against verbatim b07cbc0f v1
            switch (dt) {
                .bfloat16 => try expectBitsExactU16("Hint8Rot.bf16", out_v1.view.hostSlice(u16).?, out_g.view.hostSlice(u16).?),
                .float16 => try expectBitsExactU16("Hint8Rot.f16", out_v1.view.hostSlice(u16).?, out_g.view.hostSlice(u16).?),
                .float32 => try expectBitsExactU32("Hint8Rot.f32", out_v1.view.hostSlice(u32).?, out_g.view.hostSlice(u32).?),
                else => unreachable,
            }

            // Independent f64 oracle check
            const x_bits = x.hostSlice(u16).?;
            for (0..sh.m) |row| {
                const nb = sh.k / 256;
                for (0..nb) |blk| {
                    var v: [256]f64 = undefined;
                    for (0..256) |j| {
                        const col = blk * 256 + j;
                        v[j] = @as(f64, harness.bf16BitsToF32(x_bits[row * sh.k + col])) * @as(f64, f64_ref.sign(col));
                    }
                    fwht256F64(&v);
                    for (0..256) |j| {
                        const idx = row * sh.k + blk * 256 + j;
                        const ref_f32: f32 = @floatCast(v[j]);
                        switch (dt) {
                            .bfloat16 => try std.testing.expectEqual(harness.f32ToBf16Bits(ref_f32), out_g.view.hostSlice(u16).?[idx]),
                            .float16 => try std.testing.expectEqual(f32ToF16Bits(ref_f32), out_g.view.hostSlice(u16).?[idx]),
                            .float32 => try std.testing.expect(f32UlpDiff(ref_f32, out_g.view.hostSlice(f32).?[idx]) <= 1),
                            else => unreachable,
                        }
                    }
                }
            }
        }
    }
    std.debug.print("[STAGING-PORTS] 1/10 quant encodeHint8Rot K=256..16640 & Qwen4 shapes x {{bf16,f16,f32}} 0-ULP vs b07cbc0f: PASS\n", .{});
}

// ============================================================================
// 2. turbonax_quant: encodeQuantB256 (.generic & .auto, 0-ULP vs specialized)
// ============================================================================

test "gpu-qwen4-staging-ports-parity: quant encodeQuantB256 generic K (256..16640), custom floor_s, and 0-ULP vs specialized" {
    const allocator = std.testing.allocator;
    var ctx = try qs.Context.init(allocator);
    defer ctx.deinit();

    // 0-ULP cross-check: .generic == .r1 (K=1024, 2048), .fast (K=2048 M=513), .moe_fast2 (K=512 M=65)
    const cross_cases = [_]struct { m: u32, k: u32, spec_var: quant.QuantB256Variant }{
        .{ .m = 65, .k = 512, .spec_var = .moe_fast2 },
        .{ .m = 7, .k = 1024, .spec_var = .r1 },
        .{ .m = 9, .k = 2048, .spec_var = .r1 },
        .{ .m = 513, .k = 2048, .spec_var = .fast },
    };
    for (cross_cases) |cc| {
        var arena = try ctx.createArena(16 * 1024 * 1024);
        defer arena.deinit();
        const nb = cc.k / 256;
        const x = try arena.allocTensor(&.{ @intCast(cc.m), @intCast(cc.k) }, .bfloat16);
        const xs_c = x.hostSlice(u16).?;
        harness.fillDeterministicBf16(xs_c, 0x2002 +% cc.k +% cc.m, 2.0);
        // Row 0: exact zero (exercises FLOOR_S); rows 1-2: tiny/subnormal-boundary values (0-ULP GPU FTZ parity)
        @memset(xs_c[0..cc.k], 0);
        if (cc.m >= 3) {
            const tiny_pos = harness.f32ToBf16Bits(std.math.ldexp(@as(f32, 1.0), -120));
            const tiny_neg = harness.f32ToBf16Bits(-std.math.ldexp(@as(f32, 1.5), -120));
            for (0..cc.k) |c| xs_c[1 * cc.k + c] = if ((c & 1) == 0) tiny_pos else tiny_neg;
            const sub_pos = harness.f32ToBf16Bits(std.math.ldexp(@as(f32, 1.0), -125));
            for (0..cc.k) |c| xs_c[2 * cc.k + c] = if ((c & 3) == 0) sub_pos else 0;
        }

        const q_spec = try harness.allocGuardedTensor(&arena, &.{ @intCast(cc.m), @intCast(cc.k) }, .int8, false);
        const s_spec = try harness.allocGuardedTensor(&arena, &.{ @intCast(nb), @intCast(cc.m) }, .float32, false);
        const q_gen = try harness.allocGuardedTensor(&arena, &.{ @intCast(cc.m), @intCast(cc.k) }, .int8, true);
        const s_gen = try harness.allocGuardedTensor(&arena, &.{ @intCast(nb), @intCast(cc.m) }, .float32, true);

        var cb_enc = try ctx.beginCommandBuffer(false);
            var enc = try cb_enc.beginCompute();
        _ = try quant.encodeQuantB256(ctx.dev, &ctx.pipelines, &enc, .{ .x = x, .q = q_spec.view, .s = s_spec.view, .variant = cc.spec_var });
        _ = try quant.encodeQuantB256(ctx.dev, &ctx.pipelines, &enc, .{ .x = x, .q = q_gen.view, .s = s_gen.view, .variant = .generic });
        enc.end();
            _ = try cb_enc.commitAndWait();

        try checkGuardTail(q_spec);
        try checkGuardTail(s_spec);
        try checkGuardTail(q_gen);
        try checkGuardTail(s_gen);
        try std.testing.expectEqualSlices(i8, q_spec.view.hostSlice(i8).?, q_gen.view.hostSlice(i8).?);
        try std.testing.expectEqualSlices(u32, s_spec.view.hostSlice(u32).?, s_gen.view.hostSlice(u32).?);
    }

    // Generic-only shapes (K=256, K=512 M=5, K=4096, K=16640) + custom floor_s=1e-4 vs f64 oracle
    const gen_cases = [_]struct { m: u32, k: u32, floor_s: f32 }{
        .{ .m = 3, .k = 256, .floor_s = 1e-4 },
        .{ .m = 5, .k = 512, .floor_s = 1e-20 },
        .{ .m = 2, .k = 4096, .floor_s = 1e-12 },
        .{ .m = 2, .k = 16640, .floor_s = 1e-20 },
    };
    for (gen_cases) |gc| {
        var arena = try ctx.createArena(8 * 1024 * 1024);
        defer arena.deinit();
        const nb = gc.k / 256;
        const x = try arena.allocTensor(&.{ @intCast(gc.m), @intCast(gc.k) }, .bfloat16);
        harness.fillDeterministicBf16(x.hostSlice(u16).?, 0x2099 +% gc.k, 1.5);
        @memset(x.hostSlice(u16).?[0..gc.k], 0); // row 0 exercises floor_s

        const q_g = try harness.allocGuardedTensor(&arena, &.{ @intCast(gc.m), @intCast(gc.k) }, .int8, true);
        const s_g = try harness.allocGuardedTensor(&arena, &.{ @intCast(nb), @intCast(gc.m) }, .float32, true);
        var cb_enc = try ctx.beginCommandBuffer(false);
            var enc = try cb_enc.beginCompute();
        const res = try quant.encodeQuantB256(ctx.dev, &ctx.pipelines, &enc, .{
            .x = x,
            .q = q_g.view,
            .s = s_g.view,
            .variant = .auto,
            .floor_s = gc.floor_s,
        });
        enc.end();
            _ = try cb_enc.commitAndWait();
        try checkGuardTail(q_g);
        try checkGuardTail(s_g);
        try std.testing.expectEqualStrings("quant_b256_generic_bf16", res.graph_name);

        // Verify zero-row scale == exact floor_s
        for (0..nb) |blk| {
            try std.testing.expectEqual(@as(u32, @bitCast(gc.floor_s)), s_g.view.hostSlice(u32).?[blk * gc.m + 0]);
        }
        // Verify non-zero rows against f64 oracle
        const x_bits = x.hostSlice(u16).?;
        for (1..gc.m) |row| {
            for (0..nb) |blk| {
                var v: [256]f64 = undefined;
                for (0..256) |j| {
                    const col = blk * 256 + j;
                    v[j] = @as(f64, harness.bf16BitsToF32(x_bits[row * gc.k + col])) * @as(f64, f64_ref.sign(col));
                }
                fwht256F64(&v);
                var amax: f64 = 0.0;
                for (v) |vv| amax = @max(amax, @abs(vv));
                const sv: f32 = @max(@as(f32, @floatCast(amax / 127.0)), gc.floor_s);
                try std.testing.expect(f32UlpDiff(sv, s_g.view.hostSlice(f32).?[blk * gc.m + row]) <= 1);
                for (0..256) |j| {
                    const q_ref: i8 = @intFromFloat(std.math.clamp(@round(@as(f32, @floatCast(v[j])) / sv), -127.0, 127.0));
                    const q_got = q_g.view.hostSlice(i8).?[row * gc.k + blk * 256 + j];
                    try std.testing.expect(@abs(@as(i16, q_ref) - @as(i16, q_got)) <= 1);
                }
            }
        }
    }
    std.debug.print("[STAGING-PORTS] 2/9 quant encodeQuantB256 generic K & 0-ULP vs specialized: PASS\n", .{});
}

// ============================================================================
// 3. turbonax_gdn: encodeNormGateRotGeneric (0-ULP vs served + arbitrary HV/M)
// ============================================================================

test "gpu-qwen4-staging-ports-parity: gdn encodeNormGateRotGeneric (HV=2,4,8,32, M=1,17, standalone & joined z)" {
    const allocator = std.testing.allocator;
    var ctx = try qs.Context.init(allocator);
    defer ctx.deinit();

    // 0-ULP bit-exact check against served encodeNormGateRot at HV=32, M=5, joined z
    {
        var arena = try ctx.createArena(8 * 1024 * 1024);
        defer arena.deinit();
        const m: u32 = 5;
        const hv: u32 = 32;
        const y = try arena.allocTensor(&.{ m, hv, 128 }, .bfloat16);
        const z = try arena.allocTensor(&.{ m, 12288 }, .bfloat16);
        const nw = try arena.allocTensor(&.{128}, .bfloat16);
        harness.fillDeterministicBf16(y.hostSlice(u16).?, 0x3001, 1.0);
        harness.fillDeterministicBf16(z.hostSlice(u16).?, 0x3002, 1.5);
        harness.fillDeterministicBf16(nw.hostSlice(u16).?, 0x3003, 0.8);

        const out_srv = try harness.allocGuardedTensor(&arena, &.{ m, hv * 128 }, .bfloat16, false);
        const out_gen = try harness.allocGuardedTensor(&arena, &.{ m, hv * 128 }, .bfloat16, true);
        var cb_enc = try ctx.beginCommandBuffer(false);
            var enc = try cb_enc.beginCompute();
        _ = try gdn.encodeNormGateRot(ctx.dev, &ctx.pipelines, &enc, .{ .y_in = y, .z_buf = z, .norm_w = nw, .x_rot_out = out_srv.view, .z_off = 8192 });
        _ = try gdn.encodeNormGateRotGeneric(ctx.dev, &ctx.pipelines, &enc, .{ .y_in = y, .z_buf = z, .norm_w = nw, .x_rot_out = out_gen.view, .z_off = 8192 });
        enc.end();
            _ = try cb_enc.commitAndWait();
        try checkGuardTail(out_srv);
        try checkGuardTail(out_gen);
        try std.testing.expectEqualSlices(u16, out_srv.view.hostSlice(u16).?, out_gen.view.hostSlice(u16).?);
    }

    // Small/non-served HV & M > 12 vs f64 oracle
    const cases = [_]struct { m: u32, hv: u32 }{
        .{ .m = 1, .hv = 2 },
        .{ .m = 17, .hv = 4 },
        .{ .m = 15, .hv = 8 },
    };
    for (cases) |tc| {
        var arena = try ctx.createArena(8 * 1024 * 1024);
        defer arena.deinit();
        const k_tot = tc.hv * 128;
        const y = try arena.allocTensor(&.{ @intCast(tc.m), @intCast(tc.hv), 128 }, .bfloat16);
        const z = try arena.allocTensor(&.{ @intCast(tc.m), @intCast(k_tot) }, .bfloat16);
        const nw = try arena.allocTensor(&.{128}, .bfloat16);
        harness.fillDeterministicBf16(y.hostSlice(u16).?, 0x3100 +% tc.hv, 1.0);
        harness.fillDeterministicBf16(z.hostSlice(u16).?, 0x3200 +% tc.hv, 1.5);
        harness.fillDeterministicBf16(nw.hostSlice(u16).?, 0x3300 +% tc.hv, 0.8);

        const out_g = try harness.allocGuardedTensor(&arena, &.{ @intCast(tc.m), @intCast(k_tot) }, .bfloat16, true);
        var cb_enc = try ctx.beginCommandBuffer(false);
            var enc = try cb_enc.beginCompute();
        _ = try gdn.encodeNormGateRotGeneric(ctx.dev, &ctx.pipelines, &enc, .{ .y_in = y, .z_buf = z, .norm_w = nw, .x_rot_out = out_g.view, .z_off = 0, .eps = 1e-6 });
        enc.end();
            _ = try cb_enc.commitAndWait();
        try checkGuardTail(out_g);

        const y_b = y.hostSlice(u16).?;
        const z_b = z.hostSlice(u16).?;
        const nw_b = nw.hostSlice(u16).?;
        const got_b = out_g.view.hostSlice(u16).?;
        for (0..tc.m) |row| {
            for (0..(tc.hv / 2)) |blk| {
                var v: [256]f64 = undefined;
                for (0..2) |half| {
                    const h = blk * 2 + half;
                    var ssq: f64 = 0.0;
                    for (0..128) |d| {
                        const yf: f64 = harness.bf16BitsToF32(y_b[(row * tc.hv + h) * 128 + d]);
                        ssq += yf * yf;
                    }
                    const inv_rms = 1.0 / @sqrt(ssq / 128.0 + 1e-6);
                    for (0..128) |d| {
                        const yf: f64 = harness.bf16BitsToF32(y_b[(row * tc.hv + h) * 128 + d]);
                        const zf: f64 = harness.bf16BitsToF32(z_b[row * k_tot + h * 128 + d]);
                        const wf: f64 = harness.bf16BitsToF32(nw_b[d]);
                        const yn_bf: f64 = harness.bf16BitsToF32(harness.f32ToBf16Bits(@floatCast(yf * inv_rms)));
                        const sig = 1.0 / (1.0 + @exp(-zf));
                        const prod_bf: f64 = harness.bf16BitsToF32(harness.f32ToBf16Bits(@floatCast(yn_bf * wf * sig)));
                        const k_idx = blk * 256 + half * 128 + d;
                        v[half * 128 + d] = prod_bf * @as(f64, f64_ref.sign(k_idx));
                    }
                }
                fwht256F64(&v);
                for (0..256) |j| {
                    const ref_u16 = harness.f32ToBf16Bits(@floatCast(v[j]));
                    try std.testing.expect(bf16UlpDiff(ref_u16, got_b[row * k_tot + blk * 256 + j]) <= 1);
                }
            }
        }
    }
    std.debug.print("[STAGING-PORTS] 3/9 gdn encodeNormGateRotGeneric: PASS\n", .{});
}

// ============================================================================
// 4. turbonax_gdn: encodeNormGateQuant (0-ULP vs encodeNormGateQuantPrefill + generic)
// ============================================================================

test "gpu-qwen4-staging-ports-parity: gdn encodeNormGateQuant 0-ULP vs prefill + standalone z & custom floor_s" {
    const allocator = std.testing.allocator;
    var ctx = try qs.Context.init(allocator);
    defer ctx.deinit();

    // 0-ULP bit-exact cross-check against served encodeNormGateQuantPrefill (M=17 & M=70)
    for ([_]u32{ 17, 70 }) |m| {
        var arena = try ctx.createArena(16 * 1024 * 1024);
        defer arena.deinit();
        const hv: u32 = 32;
        const y4 = try arena.allocTensor(&.{ 1, @intCast(m), hv, 128 }, .bfloat16);
        const z = try arena.allocTensor(&.{ 1, @intCast(m), 12288 }, .bfloat16);
        const nw = try arena.allocTensor(&.{128}, .bfloat16);
        harness.fillDeterministicBf16(y4.hostSlice(u16).?, 0x4001 +% m, 1.0);
        harness.fillDeterministicBf16(z.hostSlice(u16).?, 0x4002 +% m, 1.5);
        harness.fillDeterministicBf16(nw.hostSlice(u16).?, 0x4003, 0.8);

        const q_srv = try harness.allocGuardedTensor(&arena, &.{ @intCast(m), hv * 128 }, .int8, false);
        const s_srv = try harness.allocGuardedTensor(&arena, &.{ hv / 2, @intCast(m) }, .float32, false);
        const q_gen = try harness.allocGuardedTensor(&arena, &.{ @intCast(m), hv * 128 }, .int8, true);
        const s_gen = try harness.allocGuardedTensor(&arena, &.{ hv / 2, @intCast(m) }, .float32, true);

        var cb_enc = try ctx.beginCommandBuffer(false);
            var enc = try cb_enc.beginCompute();
        _ = try gdn.encodeNormGateQuantPrefill(ctx.dev, &ctx.pipelines, &enc, .{ .y = y4, .z_buf = z, .norm_w = nw, .xq = q_srv.view, .xs = s_srv.view });
        _ = try gdn.encodeNormGateQuant(ctx.dev, &ctx.pipelines, &enc, .{ .y_in = y4, .z_buf = z, .norm_w = nw, .q_out = q_gen.view, .s_out = s_gen.view, .z_off = 8192, .eps = 1e-6, .floor_s = 1e-20 });
        enc.end();
            _ = try cb_enc.commitAndWait();

        try checkGuardTail(q_srv);
        try checkGuardTail(s_srv);
        try checkGuardTail(q_gen);
        try checkGuardTail(s_gen);
        try std.testing.expectEqualSlices(i8, q_srv.view.hostSlice(i8).?, q_gen.view.hostSlice(i8).?);
        try std.testing.expectEqualSlices(u32, s_srv.view.hostSlice(u32).?, s_gen.view.hostSlice(u32).?);
    }

    // Standalone z (z_off=0) + HV=4 + custom floor_s=1e-4 + zero row 0
    {
        var arena = try ctx.createArena(4 * 1024 * 1024);
        defer arena.deinit();
        const m: u32 = 9;
        const hv: u32 = 4;
        const k_tot = hv * 128;
        const y = try arena.allocTensor(&.{ m, hv, 128 }, .bfloat16);
        const z = try arena.allocTensor(&.{ m, k_tot }, .bfloat16);
        const nw = try arena.allocTensor(&.{128}, .bfloat16);
        harness.fillDeterministicBf16(y.hostSlice(u16).?, 0x4100, 1.0);
        harness.fillDeterministicBf16(z.hostSlice(u16).?, 0x4200, 1.5);
        harness.fillDeterministicBf16(nw.hostSlice(u16).?, 0x4300, 0.8);
        @memset(y.hostSlice(u16).?[0..k_tot], 0);

        const q_g = try harness.allocGuardedTensor(&arena, &.{ m, k_tot }, .int8, true);
        const s_g = try harness.allocGuardedTensor(&arena, &.{ hv / 2, m }, .float32, true);
        var cb_enc = try ctx.beginCommandBuffer(false);
            var enc = try cb_enc.beginCompute();
        _ = try gdn.encodeNormGateQuant(ctx.dev, &ctx.pipelines, &enc, .{ .y_in = y, .z_buf = z, .norm_w = nw, .q_out = q_g.view, .s_out = s_g.view, .z_off = 0, .eps = 1e-6, .floor_s = 1e-4 });
        enc.end();
            _ = try cb_enc.commitAndWait();
        try checkGuardTail(q_g);
        try checkGuardTail(s_g);
        // Zero row 0 hits floor_s exactly
        for (0..(hv / 2)) |blk| {
            try std.testing.expectEqual(@as(u32, @bitCast(@as(f32, 1e-4))), s_g.view.hostSlice(u32).?[blk * m + 0]);
        }
    }
    std.debug.print("[STAGING-PORTS] 4/9 gdn encodeNormGateQuant (0-ULP vs prefill + generic): PASS\n", .{});
}

// ============================================================================
// 5. turbonax_gdn: encodeBf16GdnNormGate (Stock MLX 0-ULP F1/F8 65536, O3/O5, M=1 vs M=4, Qwen4 HV=32 D=128 + b07cbc0f RED witness)
// ============================================================================

test "gpu-qwen4-staging-ports-parity: gdn encodeBf16GdnNormGate Stock MLX F1/F8 (all 65536 BF16), O3/O5, Qwen4 HV=32 D=128, and M=1 vs M=4" {
    try verifyV1B07cbc0fPins();
    const allocator = std.testing.allocator;
    var ctx = try qs.Context.init(allocator);
    defer ctx.deinit();

    // Compile verbatim vendored Stock MLX 0.33.0 GPU reference kernels in `.mlx_stock` mode:
    // `rmsbfloat16` (`rms_norm.metal`), `Sigmoid`, and `Multiply` (`COMPILED_JIT_PREAMBLE_MSL`).
    const pso_mlx_rms = try ctx.pipelines.getOrCompileStaticFc(
        ctx.dev,
        .msl,
        qs.metal_units.get(.kg_ops_rms_norm_mlx).source,
        "rmsbfloat16",
        .mlx_stock,
        &.none,
    );
    const pso_mlx_sig = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{
        .fn_name_z = "mlx_stock_sigmoid_bf16",
        .msl_source = StockMlxRefMsl,
        .math_mode = .mlx_stock,
    });
    const pso_mlx_mul = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{
        .fn_name_z = "mlx_stock_mul_bf16",
        .msl_source = StockMlxRefMsl,
        .math_mode = .mlx_stock,
    });

    // (a) Live GPU A/B: 0-ULP bit-exact vs real vendored Stock MLX 0.33.0
    //     (`rmsbfloat16(y, nw, eps)` -> `Sigmoid(z)` -> `Multiply(y_norm, sig)`) across
    //     D=128 (1-pass float4 + vec<bfloat,4> fast path, incl. Qwen4 HV=32 M=1/8/32) and
    //     D in {64, 193, 256} (2-level simd_sum fallback matching Stock MLX `rms_single_row`).
    const cases = [_]struct { m: u32, hv: u32, d: u32 }{
        .{ .m = 1, .hv = 4, .d = 64 },
        .{ .m = 2, .hv = 1, .d = 128 }, // non-multiple-of-4 HV on 4-heads/TG fast path
        .{ .m = 7, .hv = 8, .d = 128 },
        .{ .m = 3, .hv = 3, .d = 193 }, // non-multiple-of-4 HV on 4-heads/TG fallback
        .{ .m = 5, .hv = 16, .d = 256 },
        .{ .m = 1, .hv = 32, .d = 128 }, // Qwen4 decode
        .{ .m = 8, .hv = 32, .d = 128 }, // Qwen4 verify
        .{ .m = 32, .hv = 32, .d = 128 }, // Qwen4 prefill
    };
    for (cases) |tc| {
        var arena = try ctx.createArena(16 * 1024 * 1024);
        defer arena.deinit();
        const y = try arena.allocTensor(&.{ @intCast(tc.m), @intCast(tc.hv), @intCast(tc.d) }, .bfloat16);
        const z = try arena.allocTensor(&.{ @intCast(tc.m), @intCast(tc.hv), @intCast(tc.d) }, .bfloat16);
        const nw = try arena.allocTensor(&.{@intCast(tc.d)}, .bfloat16);
        harness.fillDeterministicBf16(y.hostSlice(u16).?, 0x5001 +% tc.d +% tc.m, 1.2);
        harness.fillDeterministicBf16(z.hostSlice(u16).?, 0x5002 +% tc.d +% tc.m, 1.8);
        harness.fillDeterministicBf16(nw.hostSlice(u16).?, 0x5003 +% tc.d, 0.9);

        const out_g = try harness.allocGuardedTensor(&arena, &.{ @intCast(tc.m), @intCast(tc.hv), @intCast(tc.d) }, .bfloat16, true);
        const mlx_ynorm = try arena.allocTensor(&.{ @intCast(tc.m), @intCast(tc.hv), @intCast(tc.d) }, .bfloat16);
        const mlx_sig = try arena.allocTensor(&.{ @intCast(tc.m), @intCast(tc.hv), @intCast(tc.d) }, .bfloat16);
        const mlx_out = try arena.allocTensor(&.{ @intCast(tc.m), @intCast(tc.hv), @intCast(tc.d) }, .bfloat16);

        const mlx_ticket = try stockMlxRefTicket(y);
        // Stock MLX `rms_single_row` threadgroup sizing (`RMS_N_READS=4`, `SIMD_SIZE=32`):
        // D=64->32, D=128->32, D=193->64, D=256->64.
        const rms_tg_size: u32 = @min(pso_mlx_rms.max_tg_threads, ((((tc.d + 3) / 4) + 31) / 32) * 32);
        const n_rows: u32 = tc.m * tc.hv;
        const n_elems: u32 = n_rows * tc.d;
        const eps_val: f32 = 1e-6;
        const axis_sz: u32 = tc.d;
        const w_stride: u32 = 1;

        var cb_enc = try ctx.beginCommandBuffer(false);
        var enc = try cb_enc.beginCompute();
        // Stock MLX 0.33.0 arm: rmsbfloat16 -> Sigmoid -> Multiply
        try enc.bindPipeline(mlx_ticket, pso_mlx_rms);
        try enc.setTensorReadOnly(y, 0);
        try enc.setTensorReadOnly(nw, 1);
        try enc.setTensor(mlx_ynorm, 2);
        try enc.setValue(f32, &eps_val, 3);
        try enc.setValue(u32, &axis_sz, 4);
        try enc.setValue(u32, &w_stride, 5);
        try enc.launchThreadgroups(mlx_ticket, .{ n_rows, 1, 1 }, .{ rms_tg_size, 1, 1 });

        try enc.bindPipeline(mlx_ticket, pso_mlx_sig);
        try enc.setTensorReadOnly(z, 0);
        try enc.setTensor(mlx_sig, 1);
        try enc.setValue(u32, &n_elems, 2);
        try enc.launchThreads(mlx_ticket, .{ n_elems, 1, 1 }, .{ @min(n_elems, 256), 1, 1 });

        try enc.bindPipeline(mlx_ticket, pso_mlx_mul);
        try enc.setTensorReadOnly(mlx_ynorm, 0);
        try enc.setTensorReadOnly(mlx_sig, 1);
        try enc.setTensor(mlx_out, 2);
        try enc.setValue(u32, &n_elems, 3);
        try enc.launchThreads(mlx_ticket, .{ n_elems, 1, 1 }, .{ @min(n_elems, 256), 1, 1 });

        // TurboNAX fused arm: GdnBf16NormGateCore
        _ = try gdn.encodeBf16GdnNormGate(ctx.dev, &ctx.pipelines, &enc, .{ .y_in = y, .z_in = z, .norm_w = nw, .y_out = out_g.view, .eps = 1e-6 });
        enc.end();
        _ = try cb_enc.commitAndWait();
        try checkGuardTail(out_g);

        try expectBitsExactU16("GdnBf16NormGate vs Stock MLX 0.33.0 GPU", mlx_out.hostSlice(u16).?, out_g.view.hostSlice(u16).?);
    }

    // (b) Live GPU A/B on ALL 65,536 BF16 z_in patterns on D=128 fast path (2x repeatability):
    //     y_in = 1.0, norm_w = 1.0, eps = 1e-6 -> y_scaled_bf = bfloat(1.0 * rsqrt(1 + 1e-6)) = 0x3F80
    //     (exact 1.0) and y_norm_bf == 1.0 identically, so y_out == sig_bf directly with zero
    //     y_norm * sig rounding masking any diff. Verifies run1 == run2 == Stock MLX 0.33.0 `.mlx_stock`
    //     across all 65,536 patterns including GPU DAZ/FTZ on `0xC2AF..0xC2B1` and O3/O5 edge cases.
    {
        var arena = try ctx.createArena(8 * 1024 * 1024);
        defer arena.deinit();
        const hv: u32 = 512; // 512 * 128 = 65536
        const d: u32 = 128;
        const n_all: u32 = 65536;
        const y = try arena.allocTensor(&.{ 1, hv, d }, .bfloat16);
        const z = try arena.allocTensor(&.{ 1, hv, d }, .bfloat16);
        const nw = try arena.allocTensor(&.{d}, .bfloat16);
        const out_g = try harness.allocGuardedTensor(&arena, &.{ 1, hv, d }, .bfloat16, true);
        const out_g2 = try harness.allocGuardedTensor(&arena, &.{ 1, hv, d }, .bfloat16, false);
        const mlx_sig_all = try arena.allocTensor(&.{ 1, hv, d }, .bfloat16);
        @memset(y.hostSlice(u16).?, 0x3F80); // 1.0 -> y_norm_bf = 1.0 (0x3F80) exact at eps=1e-6
        @memset(nw.hostSlice(u16).?, 0x3F80);
        for (z.hostSlice(u16).?, 0..) |*slot, raw| slot.* = @intCast(raw);

        const mlx_ticket = try stockMlxRefTicket(z);
        var cb_enc = try ctx.beginCommandBuffer(false);
        var enc = try cb_enc.beginCompute();
        try enc.bindPipeline(mlx_ticket, pso_mlx_sig);
        try enc.setTensorReadOnly(z, 0);
        try enc.setTensor(mlx_sig_all, 1);
        try enc.setValue(u32, &n_all, 2);
        try enc.launchThreads(mlx_ticket, .{ n_all, 1, 1 }, .{ 256, 1, 1 });

        _ = try gdn.encodeBf16GdnNormGate(ctx.dev, &ctx.pipelines, &enc, .{ .y_in = y, .z_in = z, .norm_w = nw, .y_out = out_g.view, .eps = 1e-6 });
        _ = try gdn.encodeBf16GdnNormGate(ctx.dev, &ctx.pipelines, &enc, .{ .y_in = y, .z_in = z, .norm_w = nw, .y_out = out_g2.view, .eps = 1e-6 });
        enc.end();
        _ = try cb_enc.commitAndWait();
        try checkGuardTail(out_g);
        try checkGuardTail(out_g2);

        const got = out_g.view.hostSlice(u16).?;
        const got2 = out_g2.view.hostSlice(u16).?;
        try std.testing.expectEqualSlices(u16, got, got2);
        const mlx_got = mlx_sig_all.hostSlice(u16).?;
        for (0..65536) |raw| {
            const bits: u16 = @intCast(raw);
            if ((bits & 0x7FFF) > 0x7F80) {
                try std.testing.expect(std.math.isNan(harness.bf16BitsToF32(got[raw])));
                try std.testing.expect(std.math.isNan(harness.bf16BitsToF32(mlx_got[raw])));
            } else {
                // Exact 0-ULP bit match against live Stock MLX 0.33.0 GPU Sigmoid<bfloat16_t>
                try std.testing.expectEqual(mlx_got[raw], got[raw]);
                // Cross-check against host FTZ model
                try std.testing.expectEqual(mlxSigmoidBf16Bits(bits), got[raw]);
            }
        }
        // Spot-check F8 landmarks, GPU DAZ/FTZ subnormal tail (0xC2AF..0xC2B1 -> 0x0000 on BOTH), and O5 saturation
        try std.testing.expectEqual(@as(u16, 0x3F00), got[0x3C01]); // MLX = 0x3F00 vs naive F32 = 0x3F01
        try std.testing.expectEqual(@as(u16, 0x3DDA), got[0xC008]); // -2.125
        try std.testing.expectEqual(@as(u16, 0x3EC3), got[0xBEFC]); // -0.4921875
        try std.testing.expectEqual(@as(u16, 0x0000), mlx_got[0xC2AF]); // -87.5: GPU FTZ on Stock MLX 0.33.0
        try std.testing.expectEqual(@as(u16, 0x0000), got[0xC2AF]);
        try std.testing.expectEqual(@as(u16, 0x0000), mlx_got[0xC2B0]); // -88.0: GPU FTZ on Stock MLX 0.33.0
        try std.testing.expectEqual(@as(u16, 0x0000), got[0xC2B0]);
        try std.testing.expectEqual(@as(u16, 0x0000), mlx_got[0xC2B1]); // -88.5: GPU FTZ on Stock MLX 0.33.0
        try std.testing.expectEqual(@as(u16, 0x0000), got[0xC2B1]);
        try std.testing.expectEqual(@as(u16, 0x3F80), got[harness.f32ToBf16Bits(100.0)]); // +100 -> 1.0
        try std.testing.expectEqual(@as(u16, 0x0000), got[harness.f32ToBf16Bits(-100.0)]); // -100 -> 0.0
        try std.testing.expectEqual(@as(u16, 0x3F80), got[harness.f32ToBf16Bits(1000.0)]); // +1000 -> 1.0
        try std.testing.expectEqual(@as(u16, 0x0000), got[harness.f32ToBf16Bits(-1000.0)]); // -1000 -> 0.0
    }

    // (c) F1 intermediate BF16 round trap + O3/O5 on BOTH D=128 fast path and D=64 scalar fallback,
    //     PLUS live RED-first witness confirming legacy `b07cbc0f` v1 (.fast, F1/F8-buggy) fails on F1!
    //     y = 1.0, eps = 8.0 -> inv_rms = 1/3; nw = 0x3F82 (1.015625), z = 0x3F80 (1.0)
    //     Stock MLX (with y_scaled_bf & y_norm_bf rounds) = 0x3E7E; legacy b07cbc0f v1 = 0x3E7D.
    const pso_v1_red = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{
        .fn_name_z = "v1_b07cbc0f_bf16_gdn_norm_gate",
        .msl_source = V1Bf16GdnNormGateMsl,
        .math_mode = .fast,
    });
    for ([_]u32{ 128, 64 }) |d| {
        var arena = try ctx.createArena(4 * 1024 * 1024);
        defer arena.deinit();
        const y = try arena.allocTensor(&.{ 1, 2, @intCast(d) }, .bfloat16);
        const z = try arena.allocTensor(&.{ 1, 2, @intCast(d) }, .bfloat16);
        const nw = try arena.allocTensor(&.{@intCast(d)}, .bfloat16);
        const out_g = try harness.allocGuardedTensor(&arena, &.{ 1, 2, @intCast(d) }, .bfloat16, true);
        const out_v1 = try harness.allocGuardedTensor(&arena, &.{ 1, 2, @intCast(d) }, .bfloat16, false);
        @memset(y.hostSlice(u16).?, 0x3F80); // 1.0
        @memset(nw.hostSlice(u16).?, 0x3F82); // 1.015625
        const z_s = z.hostSlice(u16).?;
        @memset(z_s[0..d], 0x3F80); // head 0: F1 trap
        for (0..d) |i| {
            z_s[d + i] = switch (i & 3) {
                0 => harness.f32ToBf16Bits(100.0),
                1 => harness.f32ToBf16Bits(-100.0),
                2 => 0x7FC1, // qNaN with payload
                else => 0x3C01, // F8 landmark
            };
        }

        const v1_ticket = try v1AnchorTicket(y);
        const v1_p: V1Bf16GdnParams = .{ .m_rows = 1, .hv = 2, .head_dim = d, .eps = 8.0 };

        var cb_enc = try ctx.beginCommandBuffer(false);
        var enc = try cb_enc.beginCompute();
        try enc.bindPipeline(v1_ticket, pso_v1_red);
        try enc.setTensorReadOnly(y, 0);
        try enc.setTensorReadOnly(z, 1);
        try enc.setTensorReadOnly(nw, 2);
        try enc.setTensor(out_v1.view, 3);
        try enc.setValue(V1Bf16GdnParams, &v1_p, 4);
        try enc.launchThreadgroups(v1_ticket, .{ 2, 1, 1 }, .{ 32, 1, 1 });
        _ = try gdn.encodeBf16GdnNormGate(ctx.dev, &ctx.pipelines, &enc, .{ .y_in = y, .z_in = z, .norm_w = nw, .y_out = out_g.view, .eps = 8.0 });
        enc.end();
        _ = try cb_enc.commitAndWait();
        try checkGuardTail(out_v1);
        try checkGuardTail(out_g);

        const got = out_g.view.hostSlice(u16).?;
        const v1_got = out_v1.view.hostSlice(u16).?;
        // RED witness: legacy b07cbc0f v1 dropped intermediate BF16 rounds -> 0x3E7D != Stock MLX 0x3E7E
        try std.testing.expectEqual(@as(u16, 0x3E7D), v1_got[0]);
        for (0..d) |i| {
            try std.testing.expectEqual(@as(u16, 0x3E7E), got[i]);
            switch (i & 3) {
                0 => try std.testing.expectEqual(gdnNormGateStockBf16(1.0, 1.0 / 3.0, 0x3F82, harness.f32ToBf16Bits(100.0)), got[d + i]),
                1 => try std.testing.expectEqual(@as(u16, 0x0000), got[d + i]),
                2 => try std.testing.expect(std.math.isNan(harness.bf16BitsToF32(got[d + i]))),
                else => try std.testing.expectEqual(gdnNormGateStockBf16(1.0, 1.0 / 3.0, 0x3F82, 0x3C01), got[d + i]),
            }
        }
    }

    // (d) Row invariance: M=1 solo equals row 0 of M=4 (0-ULP)
    {
        var arena = try ctx.createArena(4 * 1024 * 1024);
        defer arena.deinit();
        const y4 = try arena.allocTensor(&.{ 4, 8, 128 }, .bfloat16);
        const z4 = try arena.allocTensor(&.{ 4, 8, 128 }, .bfloat16);
        const nw = try arena.allocTensor(&.{128}, .bfloat16);
        harness.fillDeterministicBf16(y4.hostSlice(u16).?, 0x5501, 1.3);
        harness.fillDeterministicBf16(z4.hostSlice(u16).?, 0x5502, 2.0);
        harness.fillDeterministicBf16(nw.hostSlice(u16).?, 0x5503, 0.9);
        const y1 = try arena.allocTensor(&.{ 1, 8, 128 }, .bfloat16);
        const z1 = try arena.allocTensor(&.{ 1, 8, 128 }, .bfloat16);
        @memcpy(y1.hostSlice(u16).?, y4.hostSlice(u16).?[0 .. 8 * 128]);
        @memcpy(z1.hostSlice(u16).?, z4.hostSlice(u16).?[0 .. 8 * 128]);
        const out4 = try arena.allocTensor(&.{ 4, 8, 128 }, .bfloat16);
        const out1 = try arena.allocTensor(&.{ 1, 8, 128 }, .bfloat16);

        var cb_enc = try ctx.beginCommandBuffer(false);
        var enc = try cb_enc.beginCompute();
        _ = try gdn.encodeBf16GdnNormGate(ctx.dev, &ctx.pipelines, &enc, .{ .y_in = y4, .z_in = z4, .norm_w = nw, .y_out = out4, .eps = 1e-6 });
        _ = try gdn.encodeBf16GdnNormGate(ctx.dev, &ctx.pipelines, &enc, .{ .y_in = y1, .z_in = z1, .norm_w = nw, .y_out = out1, .eps = 1e-6 });
        enc.end();
        _ = try cb_enc.commitAndWait();
        try std.testing.expectEqualSlices(u16, out1.hostSlice(u16).?, out4.hostSlice(u16).?[0 .. 8 * 128]);
    }

    // (e) Misaligned 2-byte-offset fallback views (D=64, D=256): exercises runtime `uintptr_t`
    //     alignment guard in Pass-1 fallback (`vec4_aligned == false`) and verifies 0-ULP bit-exact
    //     match against 8-byte-aligned fallback.
    for ([_]u32{ 64, 256 }) |d| {
        var arena = try ctx.createArena(4 * 1024 * 1024);
        defer arena.deinit();
        const m: u32 = 2;
        const hv: u32 = 5; // non-multiple of 4
        const n_elems: usize = @as(usize, m) * hv * d;
        const y_aligned = try arena.allocTensor(&.{ @intCast(m), @intCast(hv), @intCast(d) }, .bfloat16);
        const y_pad = try arena.allocTensor(&.{@intCast(n_elems + 1)}, .bfloat16);
        const z = try arena.allocTensor(&.{ @intCast(m), @intCast(hv), @intCast(d) }, .bfloat16);
        const nw = try arena.allocTensor(&.{@intCast(d)}, .bfloat16);
        harness.fillDeterministicBf16(y_aligned.hostSlice(u16).?, 0x5601 +% d, 1.3);
        harness.fillDeterministicBf16(z.hostSlice(u16).?, 0x5602 +% d, 2.0);
        harness.fillDeterministicBf16(nw.hostSlice(u16).?, 0x5603 +% d, 0.9);
        const y_pad_s = y_pad.hostSlice(u16).?;
        y_pad_s[0] = 0x7FC0; // canary before offset +2B
        @memcpy(y_pad_s[1 .. n_elems + 1], y_aligned.hostSlice(u16).?);
        const y_misaligned = try qs.Tensor.initContiguous(
            y_pad.mtlBuf(),
            y_pad.byteOffset() + 2,
            @ptrFromInt(@intFromPtr(y_pad.hostPtr().?) + 2),
            &.{ @intCast(m), @intCast(hv), @intCast(d) },
            .bfloat16,
        );
        try std.testing.expectEqual(@as(usize, 2), y_misaligned.byteOffset() & 7);

        const out_aligned = try harness.allocGuardedTensor(&arena, &.{ @intCast(m), @intCast(hv), @intCast(d) }, .bfloat16, false);
        const out_misaligned = try harness.allocGuardedTensor(&arena, &.{ @intCast(m), @intCast(hv), @intCast(d) }, .bfloat16, true);

        var cb_enc = try ctx.beginCommandBuffer(false);
        var enc = try cb_enc.beginCompute();
        _ = try gdn.encodeBf16GdnNormGate(ctx.dev, &ctx.pipelines, &enc, .{ .y_in = y_aligned, .z_in = z, .norm_w = nw, .y_out = out_aligned.view, .eps = 1e-6 });
        _ = try gdn.encodeBf16GdnNormGate(ctx.dev, &ctx.pipelines, &enc, .{ .y_in = y_misaligned, .z_in = z, .norm_w = nw, .y_out = out_misaligned.view, .eps = 1e-6 });
        enc.end();
        _ = try cb_enc.commitAndWait();
        try checkGuardTail(out_aligned);
        try checkGuardTail(out_misaligned);
        try expectBitsExactU16("GdnBf16NormGate 2B-misaligned fallback", out_aligned.view.hostSlice(u16).?, out_misaligned.view.hostSlice(u16).?);
    }
    std.debug.print("[STAGING-PORTS] 5/10 gdn encodeBf16GdnNormGate (0-ULP live A/B vs Stock MLX 0.33.0 GPU rmsbfloat16+Sigmoid+Multiply D=64/128/193/256 + 2x 65536 BF16 + 2B-misaligned fallback + O3/O5 + Qwen4 HV=32 D=128 + b07cbc0f RED witness): PASS\n", .{});
}

// ============================================================================
// 6. turbonax_gdn: encodeGdnChunk 0-ULP vs verbatim b07cbc0f (d_per_lane 1..8 + Qwen4 shapes)
// ============================================================================

test "gpu-qwen4-staging-ports-parity: gdn encodeGdnChunk all d_per_lane 1..8 & Qwen4 shapes 0-ULP vs b07cbc0f + f64 oracle" {
    try verifyV1B07cbc0fPins();
    const allocator = std.testing.allocator;
    var ctx = try qs.Context.init(allocator);
    defer ctx.deinit();

    const pso_v1 = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{
        .fn_name_z = "v1_b07cbc0f_gdn_chunk_inplace",
        .msl_source = V1GdnChunkMsl,
        .math_mode = .fast,
    });

    const GdnCase = struct { b: u32, s: u32, hk: u32, hv: u32, dk: u32, dv: u32, check_f64: bool };
    const cases = [_]GdnCase{
        // All d_per_lane 1..8 switch branches (GQA=2, non-multiple-of-4 DV)
        .{ .b = 1, .s = 3, .hk = 2, .hv = 4, .dk = 32, .dv = 7, .check_f64 = true },
        .{ .b = 1, .s = 3, .hk = 2, .hv = 4, .dk = 64, .dv = 7, .check_f64 = true },
        .{ .b = 1, .s = 3, .hk = 2, .hv = 4, .dk = 96, .dv = 7, .check_f64 = true },
        .{ .b = 2, .s = 5, .hk = 2, .hv = 4, .dk = 128, .dv = 13, .check_f64 = true },
        .{ .b = 1, .s = 3, .hk = 2, .hv = 4, .dk = 160, .dv = 7, .check_f64 = true },
        .{ .b = 1, .s = 3, .hk = 2, .hv = 4, .dk = 192, .dv = 7, .check_f64 = true },
        .{ .b = 1, .s = 3, .hk = 2, .hv = 4, .dk = 224, .dv = 7, .check_f64 = true },
        .{ .b = 1, .s = 3, .hk = 2, .hv = 4, .dk = 256, .dv = 7, .check_f64 = true },
        // Qwen4 call shapes: T=1/8/64, HK=16, HV=32, DK/DV=128 + d=64 and d=256 rows (y & state bit-exact)
        .{ .b = 1, .s = 1, .hk = 16, .hv = 32, .dk = 128, .dv = 128, .check_f64 = false },
        .{ .b = 1, .s = 8, .hk = 16, .hv = 32, .dk = 128, .dv = 128, .check_f64 = false },
        .{ .b = 1, .s = 64, .hk = 16, .hv = 32, .dk = 128, .dv = 128, .check_f64 = false },
        .{ .b = 1, .s = 8, .hk = 16, .hv = 32, .dk = 64, .dv = 64, .check_f64 = false },
        .{ .b = 1, .s = 8, .hk = 16, .hv = 32, .dk = 256, .dv = 128, .check_f64 = false },
    };

    for (cases, 0..) |tc, ci| {
        const b = tc.b;
        const s = tc.s;
        const hk = tc.hk;
        const hv = tc.hv;
        const dk = tc.dk;
        const dv = tc.dv;

        var arena = try ctx.createArena(32 * 1024 * 1024);
        defer arena.deinit();

        const q = try arena.allocTensor(&.{ @intCast(b), @intCast(s), @intCast(hk), @intCast(dk) }, .bfloat16);
        const k = try arena.allocTensor(&.{ @intCast(b), @intCast(s), @intCast(hk), @intCast(dk) }, .bfloat16);
        const v = try arena.allocTensor(&.{ @intCast(b), @intCast(s), @intCast(hv), @intCast(dv) }, .bfloat16);
        const g = try arena.allocTensor(&.{ @intCast(b), @intCast(s), @intCast(hv) }, .float32);
        const beta = try arena.allocTensor(&.{ @intCast(b), @intCast(s), @intCast(hv) }, .float32);
        const state_v1 = try harness.allocGuardedTensor(&arena, &.{ @intCast(b), @intCast(hv), @intCast(dv), @intCast(dk) }, .float32, false);
        const state_g = try harness.allocGuardedTensor(&arena, &.{ @intCast(b), @intCast(hv), @intCast(dv), @intCast(dk) }, .float32, true);
        const y_v1 = try harness.allocGuardedTensor(&arena, &.{ @intCast(b), @intCast(s), @intCast(hv), @intCast(dv) }, .bfloat16, false);
        const y_g = try harness.allocGuardedTensor(&arena, &.{ @intCast(b), @intCast(s), @intCast(hv), @intCast(dv) }, .bfloat16, true);

        const seed_off: u64 = @intCast(dk +% s * 17 +% ci * 97);
        harness.fillDeterministicBf16(q.hostSlice(u16).?, 0x6001 +% seed_off, 0.3);
        harness.fillDeterministicBf16(k.hostSlice(u16).?, 0x6002 +% seed_off, 0.3);
        harness.fillDeterministicBf16(v.hostSlice(u16).?, 0x6003 +% seed_off, 0.5);
        harness.fillDeterministicF32(g.hostSlice(f32).?, 0x6004 +% seed_off, 0.4);
        for (g.hostSlice(f32).?) |*gv| gv.* = -@abs(gv.*); // decay <= 1
        harness.fillDeterministicF32(beta.hostSlice(f32).?, 0x6005 +% seed_off, 0.4);
        for (beta.hostSlice(f32).?) |*bv| bv.* = 0.5 + 0.5 * bv.*;
        harness.fillDeterministicF32(state_g.view.hostSlice(f32).?, 0x6006 +% seed_off, 0.2);
        @memcpy(state_v1.view.hostSlice(u32).?, state_g.view.hostSlice(u32).?);

        const state_ref: ?[]f64 = if (tc.check_f64) blk: {
            const sr = try allocator.alloc(f64, @as(usize, b) * hv * dv * dk);
            for (state_g.view.hostSlice(f32).?, 0..) |sv, idx| sr[idx] = sv;
            break :blk sr;
        } else null;
        defer if (state_ref) |sr| allocator.free(sr);

        const v1_ticket = try v1AnchorTicket(q);
        const v1_p: V1GdnChunkParams = .{ .b_cnt = b, .seq_len = s, .hk = hk, .hv = hv, .dk = dk, .dv = dv };

        var cb_enc = try ctx.beginCommandBuffer(false);
        var enc = try cb_enc.beginCompute();
        try enc.bindPipeline(v1_ticket, pso_v1);
        try enc.setTensorReadOnly(q, 0);
        try enc.setTensorReadOnly(k, 1);
        try enc.setTensorReadOnly(v, 2);
        try enc.setTensorReadOnly(g, 3);
        try enc.setTensorReadOnly(beta, 4);
        try enc.setTensor(state_v1.view, 5);
        try enc.setTensor(y_v1.view, 6);
        try enc.setValue(V1GdnChunkParams, &v1_p, 7);
        try enc.launchThreadgroups(v1_ticket, .{ (dv + 3) / 4, hv, b }, .{ 128, 1, 1 });
        _ = try gdn.encodeGdnChunk(ctx.dev, &ctx.pipelines, &enc, .{
            .q_in = q,
            .k_in = k,
            .v_in = v,
            .g_in = g,
            .beta_in = beta,
            .state_io = state_g.view,
            .y_out = y_g.view,
        });
        enc.end();
        _ = try cb_enc.commitAndWait();
        try checkGuardTail(state_v1);
        try checkGuardTail(state_g);
        try checkGuardTail(y_v1);
        try checkGuardTail(y_g);

        // 0-ULP bit-exact check on BOTH y_out (u16) and state_io (u32) against verbatim b07cbc0f v1
        try expectBitsExactU16("GdnChunk.y_out", y_v1.view.hostSlice(u16).?, y_g.view.hostSlice(u16).?);
        try expectBitsExactU32("GdnChunk.state_io", state_v1.view.hostSlice(u32).?, state_g.view.hostSlice(u32).?);

        if (state_ref) |sr| {
            const q_b = q.hostSlice(u16).?;
            const k_b = k.hostSlice(u16).?;
            const v_b = v.hostSlice(u16).?;
            const g_f = g.hostSlice(f32).?;
            const beta_f = beta.hostSlice(f32).?;
            const y_got = y_g.view.hostSlice(u16).?;
            const st_got = state_g.view.hostSlice(f32).?;

            for (0..b) |bi| {
                for (0..hv) |hi| {
                    const hki = hi / (hv / hk);
                    for (0..dv) |ji| {
                        const st_base = ((bi * hv + hi) * dv + ji) * dk;
                        for (0..s) |ti| {
                            const gb_off = (bi * s + ti) * hv + hi;
                            const decay = @exp(@as(f64, g_f[gb_off]));
                            const bt: f64 = beta_f[gb_off];
                            const qk_base = ((bi * s + ti) * hk + hki) * dk;
                            const v_off = ((bi * s + ti) * hv + hi) * dv + ji;
                            var v_pred: f64 = 0.0;
                            for (0..dk) |ii| {
                                sr[st_base + ii] *= decay;
                                v_pred += @as(f64, harness.bf16BitsToF32(k_b[qk_base + ii])) * sr[st_base + ii];
                            }
                            const delta = bt * (@as(f64, harness.bf16BitsToF32(v_b[v_off])) - v_pred);
                            var y_acc: f64 = 0.0;
                            for (0..dk) |ii| {
                                sr[st_base + ii] += @as(f64, harness.bf16BitsToF32(k_b[qk_base + ii])) * delta;
                                y_acc += @as(f64, harness.bf16BitsToF32(q_b[qk_base + ii])) * sr[st_base + ii];
                            }
                            const ref_y: f32 = @floatCast(y_acc);
                            const got_y = harness.bf16BitsToF32(y_got[v_off]);
                            try std.testing.expect(@abs(ref_y - got_y) <= 2e-2 * @max(1.0, @abs(ref_y)));
                        }
                        for (0..dk) |ii| {
                            const ref_s: f32 = @floatCast(sr[st_base + ii]);
                            const got_s = st_got[st_base + ii];
                            try std.testing.expect(@abs(ref_s - got_s) <= 1e-4 * @max(1.0, @abs(ref_s)));
                        }
                    }
                }
            }
        }
    }
    std.debug.print("[STAGING-PORTS] 6/10 gdn encodeGdnChunk (d_per_lane 1..8 + Qwen4 T=1/8/64 HK=16 HV=32 d=64/128/256) 0-ULP vs b07cbc0f: PASS\n", .{});
}

// ============================================================================
// 7. turbonax_hc: encodePleConv (0-ULP Stock MLX F1/F8 65536, vec4 & scalar, Qwen4 C=2048, next_state 0-ULP vs b07cbc0f + RED witness)
// ============================================================================

test "gpu-qwen4-staging-ports-parity: hc encodePleConv 0-ULP Stock MLX (vec4 & scalar, Qwen4 C=2048, all 65536 BF16, F1/O3/O5)" {
    try verifyV1B07cbc0fPins();
    const allocator = std.testing.allocator;
    var ctx = try qs.Context.init(allocator);
    defer ctx.deinit();

    const pso_v1 = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{
        .fn_name_z = "v1_b07cbc0f_ple_conv",
        .msl_source = V1PleConvMsl,
        .math_mode = .fast,
    });
    // Real vendored Stock MLX 0.33.0 GPU reference kernels (`.mlx_stock`, `COMPILED_JIT_PREAMBLE_MSL`)
    const pso_mlx_conv = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{
        .fn_name_z = "mlx_stock_ple_conv1d_bf16",
        .msl_source = StockMlxRefMsl,
        .math_mode = .mlx_stock,
    });
    const pso_mlx_sig = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{
        .fn_name_z = "mlx_stock_sigmoid_bf16",
        .msl_source = StockMlxRefMsl,
        .math_mode = .mlx_stock,
    });
    const pso_mlx_mul = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{
        .fn_name_z = "mlx_stock_mul_bf16",
        .msl_source = StockMlxRefMsl,
        .math_mode = .mlx_stock,
    });
    const pso_mlx_add = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{
        .fn_name_z = "mlx_stock_add_bf16",
        .msl_source = StockMlxRefMsl,
        .math_mode = .mlx_stock,
    });

    const encodeStockMlxPleTail = struct {
        fn run(
            enc: *qs.Encoder,
            ticket: qs.op_contract.DispatchTicket,
            pso_conv: qs.Pipeline,
            pso_sig: qs.Pipeline,
            pso_mul: qs.Pipeline,
            pso_add: qs.Pipeline,
            gvn_in: qs.Tensor,
            prev_in: qs.Tensor,
            conv_w: qs.Tensor,
            gv_in: qs.Tensor,
            stream_in: qs.Tensor,
            tmp_conv: qs.Tensor,
            tmp_sig: qs.Tensor,
            tmp_act: qs.Tensor,
            tmp_addend: qs.Tensor,
            out_ref: qs.Tensor,
            params: StockMlxPleConvParams,
        ) !void {
            const n_elems: u32 = params.b_cnt * params.seq_len * params.c_tot;
            // 1. F32 depthwise conv1d -> bfloat16_t
            try enc.bindPipeline(ticket, pso_conv);
            try enc.setTensorReadOnly(gvn_in, 0);
            try enc.setTensorReadOnly(prev_in, 1);
            try enc.setTensorReadOnly(conv_w, 2);
            try enc.setTensor(tmp_conv, 3);
            try enc.setValue(StockMlxPleConvParams, &params, 4);
            try enc.launchThreads(ticket, .{ params.c_tot, params.seq_len, params.b_cnt }, .{ @min(params.c_tot, 128), 1, 1 });
            // 2. Stock MLX Sigmoid<bfloat16_t>(conv)
            try enc.bindPipeline(ticket, pso_sig);
            try enc.setTensorReadOnly(tmp_conv, 0);
            try enc.setTensor(tmp_sig, 1);
            try enc.setValue(u32, &n_elems, 2);
            try enc.launchThreads(ticket, .{ n_elems, 1, 1 }, .{ @min(n_elems, 256), 1, 1 });
            // 3. Stock MLX Multiply<bfloat16_t>(conv, sig)
            try enc.bindPipeline(ticket, pso_mul);
            try enc.setTensorReadOnly(tmp_conv, 0);
            try enc.setTensorReadOnly(tmp_sig, 1);
            try enc.setTensor(tmp_act, 2);
            try enc.setValue(u32, &n_elems, 3);
            try enc.launchThreads(ticket, .{ n_elems, 1, 1 }, .{ @min(n_elems, 256), 1, 1 });
            // 4. Stock MLX Add<bfloat16_t>(gv, conv_act)
            try enc.bindPipeline(ticket, pso_add);
            try enc.setTensorReadOnly(gv_in, 0);
            try enc.setTensorReadOnly(tmp_act, 1);
            try enc.setTensor(tmp_addend, 2);
            try enc.setValue(u32, &n_elems, 3);
            try enc.launchThreads(ticket, .{ n_elems, 1, 1 }, .{ @min(n_elems, 256), 1, 1 });
            // 5. Stock MLX Add<bfloat16_t>(stream, addend)
            try enc.bindPipeline(ticket, pso_add);
            try enc.setTensorReadOnly(stream_in, 0);
            try enc.setTensorReadOnly(tmp_addend, 1);
            try enc.setTensor(out_ref, 2);
            try enc.setValue(u32, &n_elems, 3);
            try enc.launchThreads(ticket, .{ n_elems, 1, 1 }, .{ @min(n_elems, 256), 1, 1 });
        }
    }.run;

    const check_chunk = struct {
        fn verify(
            bb: u32,
            ss: u32,
            cc: u32,
            ks: u32,
            dil: u32,
            sl: u32,
            has_p: bool,
            prev_b: []const u16,
            gvn_b: []const u16,
            gv_b: []const u16,
            stm_b: []const u16,
            w_b: []const u16,
            out_got: []const u16,
            ns_got: []const u16,
        ) !void {
            for (0..bb) |bi| {
                for (0..cc) |ci| {
                    for (0..ss) |ti| {
                        var acc: f32 = 0.0;
                        for (0..ks) |ki| {
                            const idx = ti + ki * dil;
                            const xv: f32 = if (idx < sl)
                                (if (has_p) harness.bf16BitsToF32(prev_b[(bi * sl + idx) * cc + ci]) else 0.0)
                            else
                                harness.bf16BitsToF32(gvn_b[(bi * ss + (idx - sl)) * cc + ci]);
                            acc = metalFtzF32(@mulAdd(f32, metalFtzF32(xv), metalFtzF32(harness.bf16BitsToF32(w_b[ci * ks + ki])), metalFtzF32(acc)));
                        }
                        const off = (bi * ss + ti) * cc + ci;
                        const ref_u16 = pleEpilogueStockBf16(acc, gv_b[off], stm_b[off]);
                        try std.testing.expectEqual(ref_u16, out_got[off]);
                    }
                    for (0..sl) |ti| {
                        const idx = ss + ti;
                        const want: u16 = if (idx < sl)
                            (if (has_p) prev_b[(bi * sl + idx) * cc + ci] else 0)
                        else
                            gvn_b[(bi * ss + (idx - sl)) * cc + ci];
                        try std.testing.expectEqual(want, ns_got[(bi * sl + ti) * cc + ci]);
                    }
                }
            }
        }
    }.verify;

    // (a) Chunk continuity & strict 0-ULP Stock-MLX parity on:
    //     - C=256, K=4 (vec<bfloat,4> fast path)
    //     - C=193, K=4 (scalar fallback, non-mult-128 & non-mult-4)
    //     - C=128, K=3 (scalar fallback, K != 4)
    //     - Qwen4 C=2048 decode -> verify & prefill -> decode (vec<bfloat,4> fast path)
    //     Also checks `next_state` 0-ULP bit-exact against verbatim `b07cbc0f` v1 (`out` intentionally
    //     diverges from `b07cbc0f` v1 because #161 restored all 4 intermediate BF16 rounds + MLX Sigmoid<bfloat>).
    const PleCase = struct { b: u32, s1: u32, s2: u32, c_tot: u32, k_size: u32, dilation: u32 };
    const cases = [_]PleCase{
        .{ .b = 2, .s1 = 5, .s2 = 13, .c_tot = 256, .k_size = 4, .dilation = 3 },
        .{ .b = 2, .s1 = 5, .s2 = 13, .c_tot = 193, .k_size = 4, .dilation = 3 },
        .{ .b = 2, .s1 = 5, .s2 = 13, .c_tot = 128, .k_size = 3, .dilation = 2 },
        .{ .b = 1, .s1 = 1, .s2 = 8, .c_tot = 2048, .k_size = 4, .dilation = 1 }, // Qwen4 decode -> verify
        .{ .b = 1, .s1 = 32, .s2 = 1, .c_tot = 2048, .k_size = 4, .dilation = 1 }, // Qwen4 prefill -> decode
    };
    for (cases, 0..) |tc, ci| {
        const b = tc.b;
        const s1 = tc.s1;
        const s2 = tc.s2;
        const c_tot = tc.c_tot;
        const k_size = tc.k_size;
        const dilation = tc.dilation;
        const state_len: u32 = (k_size - 1) * dilation;

        var arena = try ctx.createArena(16 * 1024 * 1024);
        defer arena.deinit();

        const conv_w = try arena.allocTensor(&.{ @intCast(c_tot), @intCast(k_size) }, .bfloat16);
        harness.fillDeterministicBf16(conv_w.hostSlice(u16).?, 0x7001 +% ci * 31, 0.5);

        const prev_dummy = try arena.allocTensor(&.{ @intCast(b), @intCast(state_len), @intCast(c_tot) }, .bfloat16);
        harness.fillDeterministicBf16(prev_dummy.hostSlice(u16).?, 0x7002 +% ci * 31, 1.0); // must be ignored when has_prev=false

        // Chunk 1: has_prev=false
        const gvn1 = try arena.allocTensor(&.{ @intCast(b), @intCast(s1), @intCast(c_tot) }, .bfloat16);
        const gv1 = try arena.allocTensor(&.{ @intCast(b), @intCast(s1), @intCast(c_tot) }, .bfloat16);
        const st1 = try arena.allocTensor(&.{ @intCast(b), @intCast(s1), @intCast(c_tot) }, .bfloat16);
        harness.fillDeterministicBf16(gvn1.hostSlice(u16).?, 0x7010 +% ci * 31, 0.8);
        harness.fillDeterministicBf16(gv1.hostSlice(u16).?, 0x7011 +% ci * 31, 0.8);
        harness.fillDeterministicBf16(st1.hostSlice(u16).?, 0x7012 +% ci * 31, 0.8);

        const out1_v1 = try harness.allocGuardedTensor(&arena, &.{ @intCast(b), @intCast(s1), @intCast(c_tot) }, .bfloat16, false);
        const ns1_v1 = try harness.allocGuardedTensor(&arena, &.{ @intCast(b), @intCast(state_len), @intCast(c_tot) }, .bfloat16, false);
        const out1 = try harness.allocGuardedTensor(&arena, &.{ @intCast(b), @intCast(s1), @intCast(c_tot) }, .bfloat16, true);
        const ns1 = try harness.allocGuardedTensor(&arena, &.{ @intCast(b), @intCast(state_len), @intCast(c_tot) }, .bfloat16, true);
        const mlx1_conv = try arena.allocTensor(&.{ @intCast(b), @intCast(s1), @intCast(c_tot) }, .bfloat16);
        const mlx1_sig = try arena.allocTensor(&.{ @intCast(b), @intCast(s1), @intCast(c_tot) }, .bfloat16);
        const mlx1_act = try arena.allocTensor(&.{ @intCast(b), @intCast(s1), @intCast(c_tot) }, .bfloat16);
        const mlx1_add = try arena.allocTensor(&.{ @intCast(b), @intCast(s1), @intCast(c_tot) }, .bfloat16);
        const mlx1_out = try arena.allocTensor(&.{ @intCast(b), @intCast(s1), @intCast(c_tot) }, .bfloat16);

        const v1_ticket1 = try v1AnchorTicket(gvn1);
        const mlx_ticket1 = try stockMlxRefTicket(gvn1);
        const v1_p1: V1PleConvParams = .{ .b_cnt = b, .seq_len = s1, .c_tot = c_tot, .k_size = k_size, .dilation = dilation, .has_prev = 0 };
        const mlx_p1: StockMlxPleConvParams = .{ .b_cnt = b, .seq_len = s1, .c_tot = c_tot, .k_size = k_size, .dilation = dilation, .has_prev = 0 };

        var cb_enc1 = try ctx.beginCommandBuffer(false);
        var enc1 = try cb_enc1.beginCompute();
        try encodeStockMlxPleTail(&enc1, mlx_ticket1, pso_mlx_conv, pso_mlx_sig, pso_mlx_mul, pso_mlx_add, gvn1, prev_dummy, conv_w, gv1, st1, mlx1_conv, mlx1_sig, mlx1_act, mlx1_add, mlx1_out, mlx_p1);
        try enc1.bindPipeline(v1_ticket1, pso_v1);
        try enc1.setTensorReadOnly(gvn1, 0);
        try enc1.setTensorReadOnly(prev_dummy, 1);
        try enc1.setTensorReadOnly(conv_w, 2);
        try enc1.setTensorReadOnly(gv1, 3);
        try enc1.setTensorReadOnly(st1, 4);
        try enc1.setTensor(out1_v1.view, 5);
        try enc1.setTensor(ns1_v1.view, 6);
        try enc1.setValue(V1PleConvParams, &v1_p1, 7);
        try enc1.launchThreadgroups(v1_ticket1, .{ (c_tot + 127) / 128, @max(s1, state_len), b }, .{ 128, 1, 1 });
        _ = try hc.encodePleConv(ctx.dev, &ctx.pipelines, &enc1, .{
            .gvn_in = gvn1,
            .prev_state = prev_dummy,
            .conv_w = conv_w,
            .gv_in = gv1,
            .stream_in = st1,
            .out = out1.view,
            .next_state = ns1.view,
            .dilation = dilation,
            .has_prev = false,
        });
        enc1.end();
        _ = try cb_enc1.commitAndWait();
        try checkGuardTail(out1_v1);
        try checkGuardTail(ns1_v1);
        try checkGuardTail(out1);
        try checkGuardTail(ns1);
        try expectBitsExactU16("PleConv.chunk1.out vs Stock MLX 0.33.0 GPU", mlx1_out.hostSlice(u16).?, out1.view.hostSlice(u16).?);
        try expectBitsExactU16("PleConv.chunk1.next_state", ns1_v1.view.hostSlice(u16).?, ns1.view.hostSlice(u16).?);

        // Chunk 2: has_prev=true consuming ns1
        const gvn2 = try arena.allocTensor(&.{ @intCast(b), @intCast(s2), @intCast(c_tot) }, .bfloat16);
        const gv2 = try arena.allocTensor(&.{ @intCast(b), @intCast(s2), @intCast(c_tot) }, .bfloat16);
        const st2 = try arena.allocTensor(&.{ @intCast(b), @intCast(s2), @intCast(c_tot) }, .bfloat16);
        harness.fillDeterministicBf16(gvn2.hostSlice(u16).?, 0x7020 +% ci * 31, 0.8);
        harness.fillDeterministicBf16(gv2.hostSlice(u16).?, 0x7021 +% ci * 31, 0.8);
        harness.fillDeterministicBf16(st2.hostSlice(u16).?, 0x7022 +% ci * 31, 0.8);

        const out2_v1 = try harness.allocGuardedTensor(&arena, &.{ @intCast(b), @intCast(s2), @intCast(c_tot) }, .bfloat16, false);
        const ns2_v1 = try harness.allocGuardedTensor(&arena, &.{ @intCast(b), @intCast(state_len), @intCast(c_tot) }, .bfloat16, false);
        const out2 = try harness.allocGuardedTensor(&arena, &.{ @intCast(b), @intCast(s2), @intCast(c_tot) }, .bfloat16, true);
        const ns2 = try harness.allocGuardedTensor(&arena, &.{ @intCast(b), @intCast(state_len), @intCast(c_tot) }, .bfloat16, true);
        const mlx2_conv = try arena.allocTensor(&.{ @intCast(b), @intCast(s2), @intCast(c_tot) }, .bfloat16);
        const mlx2_sig = try arena.allocTensor(&.{ @intCast(b), @intCast(s2), @intCast(c_tot) }, .bfloat16);
        const mlx2_act = try arena.allocTensor(&.{ @intCast(b), @intCast(s2), @intCast(c_tot) }, .bfloat16);
        const mlx2_add = try arena.allocTensor(&.{ @intCast(b), @intCast(s2), @intCast(c_tot) }, .bfloat16);
        const mlx2_out = try arena.allocTensor(&.{ @intCast(b), @intCast(s2), @intCast(c_tot) }, .bfloat16);

        const v1_ticket2 = try v1AnchorTicket(gvn2);
        const mlx_ticket2 = try stockMlxRefTicket(gvn2);
        const v1_p2: V1PleConvParams = .{ .b_cnt = b, .seq_len = s2, .c_tot = c_tot, .k_size = k_size, .dilation = dilation, .has_prev = 1 };
        const mlx_p2: StockMlxPleConvParams = .{ .b_cnt = b, .seq_len = s2, .c_tot = c_tot, .k_size = k_size, .dilation = dilation, .has_prev = 1 };

        var cb_enc2 = try ctx.beginCommandBuffer(false);
        var enc2 = try cb_enc2.beginCompute();
        try encodeStockMlxPleTail(&enc2, mlx_ticket2, pso_mlx_conv, pso_mlx_sig, pso_mlx_mul, pso_mlx_add, gvn2, ns1.view, conv_w, gv2, st2, mlx2_conv, mlx2_sig, mlx2_act, mlx2_add, mlx2_out, mlx_p2);
        try enc2.bindPipeline(v1_ticket2, pso_v1);
        try enc2.setTensorReadOnly(gvn2, 0);
        try enc2.setTensorReadOnly(ns1_v1.view, 1);
        try enc2.setTensorReadOnly(conv_w, 2);
        try enc2.setTensorReadOnly(gv2, 3);
        try enc2.setTensorReadOnly(st2, 4);
        try enc2.setTensor(out2_v1.view, 5);
        try enc2.setTensor(ns2_v1.view, 6);
        try enc2.setValue(V1PleConvParams, &v1_p2, 7);
        try enc2.launchThreadgroups(v1_ticket2, .{ (c_tot + 127) / 128, @max(s2, state_len), b }, .{ 128, 1, 1 });
        _ = try hc.encodePleConv(ctx.dev, &ctx.pipelines, &enc2, .{
            .gvn_in = gvn2,
            .prev_state = ns1.view,
            .conv_w = conv_w,
            .gv_in = gv2,
            .stream_in = st2,
            .out = out2.view,
            .next_state = ns2.view,
            .dilation = dilation,
            .has_prev = true,
        });
        enc2.end();
        _ = try cb_enc2.commitAndWait();
        try checkGuardTail(out2_v1);
        try checkGuardTail(ns2_v1);
        try checkGuardTail(out2);
        try checkGuardTail(ns2);
        try expectBitsExactU16("PleConv.chunk2.out vs Stock MLX 0.33.0 GPU", mlx2_out.hostSlice(u16).?, out2.view.hostSlice(u16).?);
        try expectBitsExactU16("PleConv.chunk2.next_state", ns2_v1.view.hostSlice(u16).?, ns2.view.hostSlice(u16).?);

        const cw_b = conv_w.hostSlice(u16).?;
        try check_chunk(b, s1, c_tot, k_size, dilation, state_len, false, prev_dummy.hostSlice(u16).?, gvn1.hostSlice(u16).?, gv1.hostSlice(u16).?, st1.hostSlice(u16).?, cw_b, out1.view.hostSlice(u16).?, ns1.view.hostSlice(u16).?);
        try check_chunk(b, s2, c_tot, k_size, dilation, state_len, true, ns1.view.hostSlice(u16).?, gvn2.hostSlice(u16).?, gv2.hostSlice(u16).?, st2.hostSlice(u16).?, cw_b, out2.view.hostSlice(u16).?, ns2.view.hostSlice(u16).?);
    }

    // (b) Live GPU A/B on ALL 65,536 BF16 F8 sigmoid inputs + O3/O5 |x|>90 & NaN on C=65536, K=4:
    //     PleConvCore vs verbatim Stock MLX 0.33.0 GPU chain (`conv1d -> Sigmoid -> Multiply -> Add -> Add`)
    {
        var arena = try ctx.createArena(12 * 1024 * 1024);
        defer arena.deinit();
        const c_all: u32 = 65536;
        const gvn = try arena.allocTensor(&.{ 1, 1, c_all }, .bfloat16);
        const prev = try arena.allocTensor(&.{ 1, 3, c_all }, .bfloat16);
        const cw = try arena.allocTensor(&.{ c_all, 4 }, .bfloat16);
        const gv = try arena.allocTensor(&.{ 1, 1, c_all }, .bfloat16);
        const stm = try arena.allocTensor(&.{ 1, 1, c_all }, .bfloat16);
        const out_g = try harness.allocGuardedTensor(&arena, &.{ 1, 1, c_all }, .bfloat16, true);
        const ns_g = try harness.allocGuardedTensor(&arena, &.{ 1, 3, c_all }, .bfloat16, true);
        const mlx_conv = try arena.allocTensor(&.{ 1, 1, c_all }, .bfloat16);
        const mlx_sig = try arena.allocTensor(&.{ 1, 1, c_all }, .bfloat16);
        const mlx_act = try arena.allocTensor(&.{ 1, 1, c_all }, .bfloat16);
        const mlx_add = try arena.allocTensor(&.{ 1, 1, c_all }, .bfloat16);
        const mlx_out = try arena.allocTensor(&.{ 1, 1, c_all }, .bfloat16);

        for (gvn.hostSlice(u16).?, 0..) |*slot, raw| slot.* = @intCast(raw);
        @memset(prev.hostSlice(u16).?, 0);
        @memset(gv.hostSlice(u16).?, 0);
        @memset(stm.hostSlice(u16).?, 0);
        const cw_s = cw.hostSlice(u16).?;
        @memset(cw_s, 0);
        for (0..c_all) |ci| cw_s[ci * 4 + 3] = 0x3F80; // pass gvn[ci] verbatim into conv_bf

        const mlx_ticket = try stockMlxRefTicket(gvn);
        const mlx_p: StockMlxPleConvParams = .{ .b_cnt = 1, .seq_len = 1, .c_tot = c_all, .k_size = 4, .dilation = 1, .has_prev = 0 };

        var cb_enc = try ctx.beginCommandBuffer(false);
        var enc = try cb_enc.beginCompute();
        try encodeStockMlxPleTail(&enc, mlx_ticket, pso_mlx_conv, pso_mlx_sig, pso_mlx_mul, pso_mlx_add, gvn, prev, cw, gv, stm, mlx_conv, mlx_sig, mlx_act, mlx_add, mlx_out, mlx_p);
        _ = try hc.encodePleConv(ctx.dev, &ctx.pipelines, &enc, .{
            .gvn_in = gvn,
            .prev_state = prev,
            .conv_w = cw,
            .gv_in = gv,
            .stream_in = stm,
            .out = out_g.view,
            .next_state = ns_g.view,
            .dilation = 1,
            .has_prev = false,
        });
        enc.end();
        _ = try cb_enc.commitAndWait();
        try checkGuardTail(out_g);
        try checkGuardTail(ns_g);

        const got = out_g.view.hostSlice(u16).?;
        const mlx_got = mlx_out.hostSlice(u16).?;
        for (0..65536) |raw| {
            const bits: u16 = @intCast(raw);
            // GPU conv tap `fma(float(gvn), 1.0f, 0.0f)` flushes subnormal inputs and turns `-0.0` into `+0.0`.
            const acc = metalFtzF32(@mulAdd(f32, metalFtzF32(harness.bf16BitsToF32(bits)), 1.0, 0.0));
            const want = pleEpilogueStockBf16(acc, 0, 0);
            if ((want & 0x7FFF) > 0x7F80) {
                try std.testing.expect(std.math.isNan(harness.bf16BitsToF32(got[raw])));
                try std.testing.expect(std.math.isNan(harness.bf16BitsToF32(mlx_got[raw])));
            } else {
                // Exact 0-ULP bit match against live Stock MLX 0.33.0 GPU chain
                try std.testing.expectEqual(mlx_got[raw], got[raw]);
                try std.testing.expectEqual(want, got[raw]);
            }
        }
        // O5 saturation: +100 -> +100 * 1.0 = +100; -100 -> -100 * 0.0 = 0.0
        try std.testing.expectEqual(harness.f32ToBf16Bits(100.0), got[harness.f32ToBf16Bits(100.0)]);
        try std.testing.expectEqual(@as(f32, 0.0), harness.bf16BitsToF32(got[harness.f32ToBf16Bits(-100.0)]));
    }

    // (c) F1 intermediate BF16 `addend` round trap on BOTH vec4 fast path (C=128) and scalar path (C=193),
    //     PLUS live RED-first witness confirming legacy `b07cbc0f` v1 (.fast) fails (0x4031 != Stock MLX 0x4030)!
    for ([_]u32{ 128, 193 }) |cc| {
        var arena = try ctx.createArena(4 * 1024 * 1024);
        defer arena.deinit();
        const gvn = try arena.allocTensor(&.{ 1, 1, @intCast(cc) }, .bfloat16);
        const prev = try arena.allocTensor(&.{ 1, 3, @intCast(cc) }, .bfloat16);
        const cw = try arena.allocTensor(&.{ @intCast(cc), 4 }, .bfloat16);
        const gv = try arena.allocTensor(&.{ 1, 1, @intCast(cc) }, .bfloat16);
        const stm = try arena.allocTensor(&.{ 1, 1, @intCast(cc) }, .bfloat16);
        const out_g = try harness.allocGuardedTensor(&arena, &.{ 1, 1, @intCast(cc) }, .bfloat16, true);
        const ns_g = try harness.allocGuardedTensor(&arena, &.{ 1, 3, @intCast(cc) }, .bfloat16, true);
        const out_v1 = try harness.allocGuardedTensor(&arena, &.{ 1, 1, @intCast(cc) }, .bfloat16, false);
        const ns_v1 = try harness.allocGuardedTensor(&arena, &.{ 1, 3, @intCast(cc) }, .bfloat16, false);

        @memset(gvn.hostSlice(u16).?, 0x3F81);
        @memset(prev.hostSlice(u16).?, 0);
        @memset(gv.hostSlice(u16).?, 0x3F80);
        @memset(stm.hostSlice(u16).?, 0x3F83);
        const cw_s = cw.hostSlice(u16).?;
        @memset(cw_s, 0);
        for (0..cc) |ci| cw_s[ci * 4 + 3] = 0x3F80;

        const v1_ticket = try v1AnchorTicket(gvn);
        const v1_p: V1PleConvParams = .{ .b_cnt = 1, .seq_len = 1, .c_tot = cc, .k_size = 4, .dilation = 1, .has_prev = 0 };

        var cb_enc = try ctx.beginCommandBuffer(false);
        var enc = try cb_enc.beginCompute();
        try enc.bindPipeline(v1_ticket, pso_v1);
        try enc.setTensorReadOnly(gvn, 0);
        try enc.setTensorReadOnly(prev, 1);
        try enc.setTensorReadOnly(cw, 2);
        try enc.setTensorReadOnly(gv, 3);
        try enc.setTensorReadOnly(stm, 4);
        try enc.setTensor(out_v1.view, 5);
        try enc.setTensor(ns_v1.view, 6);
        try enc.setValue(V1PleConvParams, &v1_p, 7);
        try enc.launchThreadgroups(v1_ticket, .{ (cc + 127) / 128, 3, 1 }, .{ 128, 1, 1 });
        _ = try hc.encodePleConv(ctx.dev, &ctx.pipelines, &enc, .{
            .gvn_in = gvn,
            .prev_state = prev,
            .conv_w = cw,
            .gv_in = gv,
            .stream_in = stm,
            .out = out_g.view,
            .next_state = ns_g.view,
            .dilation = 1,
            .has_prev = false,
        });
        enc.end();
        _ = try cb_enc.commitAndWait();
        try checkGuardTail(out_v1);
        try checkGuardTail(ns_v1);
        try checkGuardTail(out_g);
        try checkGuardTail(ns_g);

        // RED witness: legacy b07cbc0f v1 dropped intermediate BF16 rounds -> 0x4031 != Stock MLX 0x4030
        try std.testing.expectEqual(@as(u16, 0x4031), out_v1.view.hostSlice(u16).?[0]);
        for (out_g.view.hostSlice(u16).?) |got_u16| {
            try std.testing.expectEqual(@as(u16, 0x4030), got_u16);
        }
    }

    // (d) Row invariance: S=1 solo equals row 0 of S=4 (0-ULP)
    {
        var arena = try ctx.createArena(4 * 1024 * 1024);
        defer arena.deinit();
        const cc: u32 = 256;
        const cw = try arena.allocTensor(&.{ cc, 4 }, .bfloat16);
        const prev = try arena.allocTensor(&.{ 1, 9, cc }, .bfloat16);
        const gvn4 = try arena.allocTensor(&.{ 1, 4, cc }, .bfloat16);
        const gv4 = try arena.allocTensor(&.{ 1, 4, cc }, .bfloat16);
        const st4 = try arena.allocTensor(&.{ 1, 4, cc }, .bfloat16);
        harness.fillDeterministicBf16(cw.hostSlice(u16).?, 0x7701, 0.5);
        harness.fillDeterministicBf16(prev.hostSlice(u16).?, 0x7702, 0.7);
        harness.fillDeterministicBf16(gvn4.hostSlice(u16).?, 0x7703, 0.8);
        harness.fillDeterministicBf16(gv4.hostSlice(u16).?, 0x7704, 0.8);
        harness.fillDeterministicBf16(st4.hostSlice(u16).?, 0x7705, 0.8);

        const gvn1 = try arena.allocTensor(&.{ 1, 1, cc }, .bfloat16);
        const gv1 = try arena.allocTensor(&.{ 1, 1, cc }, .bfloat16);
        const st1 = try arena.allocTensor(&.{ 1, 1, cc }, .bfloat16);
        @memcpy(gvn1.hostSlice(u16).?, gvn4.hostSlice(u16).?[0..cc]);
        @memcpy(gv1.hostSlice(u16).?, gv4.hostSlice(u16).?[0..cc]);
        @memcpy(st1.hostSlice(u16).?, st4.hostSlice(u16).?[0..cc]);

        const out4 = try arena.allocTensor(&.{ 1, 4, cc }, .bfloat16);
        const ns4 = try arena.allocTensor(&.{ 1, 9, cc }, .bfloat16);
        const out1 = try arena.allocTensor(&.{ 1, 1, cc }, .bfloat16);
        const ns1 = try arena.allocTensor(&.{ 1, 9, cc }, .bfloat16);

        var cb_enc = try ctx.beginCommandBuffer(false);
        var enc = try cb_enc.beginCompute();
        _ = try hc.encodePleConv(ctx.dev, &ctx.pipelines, &enc, .{ .gvn_in = gvn4, .prev_state = prev, .conv_w = cw, .gv_in = gv4, .stream_in = st4, .out = out4, .next_state = ns4, .dilation = 3, .has_prev = true });
        _ = try hc.encodePleConv(ctx.dev, &ctx.pipelines, &enc, .{ .gvn_in = gvn1, .prev_state = prev, .conv_w = cw, .gv_in = gv1, .stream_in = st1, .out = out1, .next_state = ns1, .dilation = 3, .has_prev = true });
        enc.end();
        _ = try cb_enc.commitAndWait();
        try std.testing.expectEqualSlices(u16, out1.hostSlice(u16).?, out4.hostSlice(u16).?[0..cc]);
    }
    std.debug.print("[STAGING-PORTS] 7/10 hc encodePleConv (0-ULP live A/B vs Stock MLX 0.33.0 GPU conv1d+Sigmoid+Mul+Add+Add vec4+scalar, Qwen4 C=2048, 65536 BF16, F1/O3/O5, b07cbc0f RED witness): PASS\n", .{});
}

// ============================================================================
// 8. turbonax_hc: encodeHcMix 0-ULP vs verbatim b07cbc0f (HC=2/4, H=193/2048)
// ============================================================================

test "gpu-qwen4-staging-ports-parity: hc encodeHcMix (HC=2/4, H=193/2048 & Qwen4 M=1/8/32) 0-ULP vs b07cbc0f + f64 oracle" {
    try verifyV1B07cbc0fPins();
    const allocator = std.testing.allocator;
    var ctx = try qs.Context.init(allocator);
    defer ctx.deinit();

    const pso_v1 = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{
        .fn_name_z = "v1_b07cbc0f_hc_mix",
        .msl_source = V1HcMixMsl,
        .math_mode = .fast,
    });

    const cases = [_]struct { m: u32, hc_cnt: u32, h: u32, check_f64: bool }{
        .{ .m = 3, .hc_cnt = 2, .h = 193, .check_f64 = true },
        .{ .m = 5, .hc_cnt = 4, .h = 2048, .check_f64 = true },
        .{ .m = 1, .hc_cnt = 4, .h = 2048, .check_f64 = false }, // Qwen4 decode
        .{ .m = 8, .hc_cnt = 4, .h = 2048, .check_f64 = false }, // Qwen4 verify
        .{ .m = 32, .hc_cnt = 4, .h = 2048, .check_f64 = false }, // Qwen4 prefill
    };
    for (cases) |tc| {
        var arena = try ctx.createArena(16 * 1024 * 1024);
        defer arena.deinit();
        const h_in = try arena.allocTensor(&.{ @intCast(tc.m), @intCast(tc.hc_cnt), @intCast(tc.h) }, .bfloat16);
        const br = try arena.allocTensor(&.{ @intCast(tc.m), @intCast(tc.h) }, .bfloat16);
        const inj = try arena.allocTensor(&.{ @intCast(tc.m), @intCast(tc.hc_cnt) }, .bfloat16);
        const mix = try arena.allocTensor(&.{ @intCast(tc.m), @intCast(tc.hc_cnt) }, .float32);
        const nw = try arena.allocTensor(&.{ @intCast(tc.hc_cnt), @intCast(tc.h) }, .bfloat16);
        harness.fillDeterministicBf16(h_in.hostSlice(u16).?, 0x8001 +% tc.h +% tc.m, 1.0);
        harness.fillDeterministicBf16(br.hostSlice(u16).?, 0x8002 +% tc.h +% tc.m, 0.7);
        harness.fillDeterministicBf16(inj.hostSlice(u16).?, 0x8003 +% tc.h +% tc.m, 0.5);
        harness.fillDeterministicF32(mix.hostSlice(f32).?, 0x8004 +% tc.h +% tc.m, 0.6);
        harness.fillDeterministicBf16(nw.hostSlice(u16).?, 0x8005 +% tc.h, 0.9);

        const h_next_v1 = try harness.allocGuardedTensor(&arena, &.{ @intCast(tc.m), @intCast(tc.hc_cnt), @intCast(tc.h) }, .bfloat16, false);
        const mixed_v1 = try harness.allocGuardedTensor(&arena, &.{ @intCast(tc.m), @intCast(tc.h) }, .bfloat16, false);
        const h_next = try harness.allocGuardedTensor(&arena, &.{ @intCast(tc.m), @intCast(tc.hc_cnt), @intCast(tc.h) }, .bfloat16, true);
        const mixed = try harness.allocGuardedTensor(&arena, &.{ @intCast(tc.m), @intCast(tc.h) }, .bfloat16, true);

        const v1_ticket = try v1AnchorTicket(h_in);
        const v1_p: V1HcMixParams = .{ .m_rows = tc.m, .hc = tc.hc_cnt, .hidden = tc.h, .eps = 1e-6 };

        var cb_enc = try ctx.beginCommandBuffer(false);
        var enc = try cb_enc.beginCompute();
        try enc.bindPipeline(v1_ticket, pso_v1);
        try enc.setTensorReadOnly(h_in, 0);
        try enc.setTensorReadOnly(br, 1);
        try enc.setTensorReadOnly(inj, 2);
        try enc.setTensorReadOnly(mix, 3);
        try enc.setTensorReadOnly(nw, 4);
        try enc.setTensor(h_next_v1.view, 5);
        try enc.setTensor(mixed_v1.view, 6);
        try enc.setValue(V1HcMixParams, &v1_p, 7);
        try enc.launchThreadgroups(v1_ticket, .{ tc.m, 1, 1 }, .{ 256, 1, 1 });
        _ = try hc.encodeHcMix(ctx.dev, &ctx.pipelines, &enc, .{
            .h_in = h_in,
            .branch_out = br,
            .inj_w = inj,
            .mix_w = mix,
            .norm_w = nw,
            .h_next = h_next.view,
            .mixed_out = mixed.view,
            .eps = 1e-6,
        });
        enc.end();
        _ = try cb_enc.commitAndWait();
        try checkGuardTail(h_next_v1);
        try checkGuardTail(mixed_v1);
        try checkGuardTail(h_next);
        try checkGuardTail(mixed);

        // 0-ULP bit-exact check on BOTH h_next and mixed_out against verbatim b07cbc0f v1
        try expectBitsExactU16("HcMix.h_next", h_next_v1.view.hostSlice(u16).?, h_next.view.hostSlice(u16).?);
        try expectBitsExactU16("HcMix.mixed_out", mixed_v1.view.hostSlice(u16).?, mixed.view.hostSlice(u16).?);

        if (tc.check_f64) {
            const hin_b = h_in.hostSlice(u16).?;
            const br_b = br.hostSlice(u16).?;
            const inj_b = inj.hostSlice(u16).?;
            const mix_f = mix.hostSlice(f32).?;
            const nw_b = nw.hostSlice(u16).?;
            const hn_got = h_next.view.hostSlice(u16).?;
            const mx_got = mixed.view.hostSlice(u16).?;

            for (0..tc.m) |mi| {
                var inv_rms: [8]f64 = undefined;
                for (0..tc.hc_cnt) |si| {
                    const inj_s: f64 = harness.bf16BitsToF32(inj_b[mi * tc.hc_cnt + si]);
                    var ssq: f64 = 0.0;
                    for (0..tc.h) |di| {
                        const hv: f64 = harness.bf16BitsToF32(hin_b[(mi * tc.hc_cnt + si) * tc.h + di]);
                        const bv: f64 = harness.bf16BitsToF32(br_b[mi * tc.h + di]);
                        const upd_u16 = harness.f32ToBf16Bits(@floatCast(bv * inj_s + hv));
                        try std.testing.expect(bf16UlpDiff(upd_u16, hn_got[(mi * tc.hc_cnt + si) * tc.h + di]) <= 1);
                        const uf: f64 = harness.bf16BitsToF32(upd_u16);
                        ssq += uf * uf;
                    }
                    inv_rms[si] = 1.0 / @sqrt(ssq / @as(f64, @floatFromInt(tc.h)) + 1e-6);
                }
                for (0..tc.h) |di| {
                    var acc: f64 = 0.0;
                    for (0..tc.hc_cnt) |si| {
                        const inj_s: f64 = harness.bf16BitsToF32(inj_b[mi * tc.hc_cnt + si]);
                        const hv: f64 = harness.bf16BitsToF32(hin_b[(mi * tc.hc_cnt + si) * tc.h + di]);
                        const bv: f64 = harness.bf16BitsToF32(br_b[mi * tc.h + di]);
                        const uf: f64 = harness.bf16BitsToF32(harness.f32ToBf16Bits(@floatCast(bv * inj_s + hv)));
                        const wv: f64 = harness.bf16BitsToF32(nw_b[si * tc.h + di]);
                        acc += @as(f64, mix_f[mi * tc.hc_cnt + si]) * (uf * inv_rms[si] * wv);
                    }
                    const ref_u16 = harness.f32ToBf16Bits(@floatCast(acc));
                    try std.testing.expect(bf16UlpDiff(ref_u16, mx_got[mi * tc.h + di]) <= 1);
                }
            }
        }
    }
    std.debug.print("[STAGING-PORTS] 8/10 hc encodeHcMix (HC=2/4, H=193/2048 & Qwen4 M=1/8/32) 0-ULP vs b07cbc0f: PASS\n", .{});
}

// ============================================================================
// 9. Core-Math GPU Mutant Verification across all 7 new kernels
// ============================================================================

test "gpu-qwen4-staging-ports-parity: 12 compiled GPU mutants killed (7 core-math + 4 RNE-vs-truncation + 1 GdnChunk sum-order)" {
    try verifyV1B07cbc0fPins();
    const allocator = std.testing.allocator;
    var ctx = try qs.Context.init(allocator);
    defer ctx.deinit();

    var arena = try ctx.createArena(16 * 1024 * 1024);
    defer arena.deinit();

    // 1) quant_hint8_rot_generic_bf16: drop sign flip
    {
        const x = try arena.allocTensor(&.{ 2, 512 }, .bfloat16);
        harness.fillDeterministicBf16(x.hostSlice(u16).?, 0x9001, 1.5);
        const y_ok = try arena.allocTensor(&.{ 2, 512 }, .bfloat16);
        const y_mut = try arena.allocTensor(&.{ 2, 512 }, .bfloat16);
        var cb_enc = try ctx.beginCommandBuffer(false);
            var enc = try cb_enc.beginCompute();
        _ = try quant.encodeHint8Rot(ctx.dev, &ctx.pipelines, &enc, .{ .x = x, .x_rot = y_ok });
        enc.end();
            _ = try cb_enc.commitAndWait();

        const mut_msl = try runMutatedPatch(allocator, fusion_gen.quant_hint8_rot_generic_bf16_metal_msl, "return tnx_sign_mask8((size_t)col_off);", "return 0u;");
        defer allocator.free(mut_msl);
        const pso = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{ .fn_name_z = fusion_gen.quant_hint8_rot_generic_bf16_metal_fn, .msl_source = mut_msl, .math_mode = fusion_gen.quant_hint8_rot_generic_bf16_metal_math_mode });
        const root = quant.graphs.graph_quant_hint8_rot_generic_bf16.single;
        const facts: qs.op_contract.Facts(quant.hint8_rot.Hint8RotArg) = .init(.{ .x = x.facts(), .x_rot = y_mut.facts() });
        const v = try qs.op_contract.validate(&quant.hint8_rot.HINT8_ROT_CONTRACT, .metal, &facts, {});
        const p: quant.graphs.QuantRotGenericParams = .{ .m_rows = 2, .k_dim = 512 };
        var cb_enc_m = try ctx.beginCommandBuffer(false);
            var enc_m = try cb_enc_m.beginCompute();
        try enc_m.bindPipeline(v.ticket(), pso);
        try enc_m.setTensorReadOnly(x, comptime quant.common.bufSlot(root, "x"));
        try enc_m.setTensor(y_mut, comptime quant.common.bufSlot(root, "x_rot"));
        try enc_m.setValue(quant.graphs.QuantRotGenericParams, &p, comptime quant.common.paramsSlot(root));
        try enc_m.launchThreadgroups(v.ticket(), .{ 1, 2, 1 }, .{ 128, 1, 1 });
        enc_m.end();
            _ = try cb_enc_m.commitAndWait();
        var diffs: usize = 0;
        for (y_ok.hostSlice(u16).?, y_mut.hostSlice(u16).?) |a, b| if (a != b) { diffs += 1; };
        if (diffs == 0) return error.MutantSurvived;
    }

    // 2) quant_b256_generic_bf16: perturb scale divisor 127.0f -> 63.0f
    {
        const x = try arena.allocTensor(&.{ 2, 512 }, .bfloat16);
        harness.fillDeterministicBf16(x.hostSlice(u16).?, 0x9002, 1.5);
        const q_ok = try arena.allocTensor(&.{ 2, 512 }, .int8);
        const s_ok = try arena.allocTensor(&.{ 2, 2 }, .float32);
        const q_mut = try arena.allocTensor(&.{ 2, 512 }, .int8);
        const s_mut = try arena.allocTensor(&.{ 2, 2 }, .float32);
        var cb_enc = try ctx.beginCommandBuffer(false);
            var enc = try cb_enc.beginCompute();
        _ = try quant.encodeQuantB256(ctx.dev, &ctx.pipelines, &enc, .{ .x = x, .q = q_ok, .s = s_ok, .variant = .generic });
        enc.end();
            _ = try cb_enc.commitAndWait();

        const mut_msl = try runMutatedPatch(allocator, fusion_gen.quant_b256_generic_bf16_metal_msl, "out.sv = qs_floor_scale_f32(metal::precise::divide(a, 127.0f), floor_s);", "out.sv = qs_floor_scale_f32(metal::precise::divide(a, 63.0f), floor_s);");
        defer allocator.free(mut_msl);
        const pso = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{ .fn_name_z = fusion_gen.quant_b256_generic_bf16_metal_fn, .msl_source = mut_msl, .math_mode = fusion_gen.quant_b256_generic_bf16_metal_math_mode });
        const root = quant.graphs.graph_quant_b256_generic_bf16.single;
        const facts: qs.op_contract.Facts(quant.quant_b256.QuantArg) = .init(.{ .x = x.facts(), .q = q_mut.facts(), .s = s_mut.facts() });
        const v = try qs.op_contract.validate(&quant.quant_b256.QUANT_B256_CONTRACT, .metal, &facts, .{ .variant = .generic, .floor_s = 1e-20 });
        const p: quant.graphs.QuantB256GenericParams = .{ .m_rows = 2, .k_dim = 512, .floor_s = 1e-20 };
        var cb_enc_m = try ctx.beginCommandBuffer(false);
            var enc_m = try cb_enc_m.beginCompute();
        try enc_m.bindPipeline(v.ticket(), pso);
        try enc_m.setTensorReadOnly(x, comptime quant.common.bufSlot(root, "x"));
        try enc_m.setTensor(q_mut, comptime quant.common.bufSlot(root, "q"));
        try enc_m.setTensor(s_mut, comptime quant.common.bufSlot(root, "s"));
        try enc_m.setValue(quant.graphs.QuantB256GenericParams, &p, comptime quant.common.paramsSlot(root));
        try enc_m.launchThreadgroups(v.ticket(), .{ 2, 1, 1 }, .{ 128, 1, 1 });
        enc_m.end();
            _ = try cb_enc_m.commitAndWait();
        var diffs: usize = 0;
        for (q_ok.hostSlice(i8).?, q_mut.hostSlice(i8).?) |a, b| if (a != b) { diffs += 1; };
        if (diffs == 0) return error.MutantSurvived;
    }

    // 3) gdn_norm_gate_quant_generic_bf16: perturb sigmoid sign -float(zv) -> +float(zv)
    {
        const y = try arena.allocTensor(&.{ 2, 4, 128 }, .bfloat16);
        const z = try arena.allocTensor(&.{ 2, 512 }, .bfloat16);
        const nw = try arena.allocTensor(&.{128}, .bfloat16);
        harness.fillDeterministicBf16(y.hostSlice(u16).?, 0x9003, 1.0);
        harness.fillDeterministicBf16(z.hostSlice(u16).?, 0x9004, 1.5);
        harness.fillDeterministicBf16(nw.hostSlice(u16).?, 0x9005, 0.8);
        const q_ok = try arena.allocTensor(&.{ 2, 512 }, .int8);
        const s_ok = try arena.allocTensor(&.{ 2, 2 }, .float32);
        const q_mut = try arena.allocTensor(&.{ 2, 512 }, .int8);
        const s_mut = try arena.allocTensor(&.{ 2, 2 }, .float32);
        var cb_enc = try ctx.beginCommandBuffer(false);
            var enc = try cb_enc.beginCompute();
        _ = try gdn.encodeNormGateQuant(ctx.dev, &ctx.pipelines, &enc, .{ .y_in = y, .z_buf = z, .norm_w = nw, .q_out = q_ok, .s_out = s_ok });
        enc.end();
            _ = try cb_enc.commitAndWait();

        const mut_msl = try runMutatedPatch(allocator, fusion_gen.gdn_norm_gate_quant_generic_bf16_metal_msl, "metal::fast::exp(-float(zv))", "metal::fast::exp(float(zv))");
        defer allocator.free(mut_msl);
        const pso = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{ .fn_name_z = fusion_gen.gdn_norm_gate_quant_generic_bf16_metal_fn, .msl_source = mut_msl, .math_mode = fusion_gen.gdn_norm_gate_quant_generic_bf16_metal_math_mode });
        const root = gdn.graphs.graph_gdn_norm_gate_quant_generic_bf16.single;
        const facts: qs.op_contract.Facts(gdn.norm_gate_quant.NormGateQuantGenericArg) = .init(.{ .y_in = y.facts(), .z_buf = z.facts(), .norm_w = nw.facts(), .q_out = q_mut.facts(), .s_out = s_mut.facts() });
        const v = try qs.op_contract.validate(&gdn.norm_gate_quant.NORM_GATE_QUANT_GENERIC_CONTRACT, .metal, &facts, .{});
        const p: gdn.graphs.NormGateQuantGenericParams = .{ .hv = 4, .m_rows = 2, .z_stride = 512, .z_off = 0, .eps_bits = @bitCast(@as(f32, 1e-6)), .floor_s = 1e-20 };
        var cb_enc_m = try ctx.beginCommandBuffer(false);
            var enc_m = try cb_enc_m.beginCompute();
        try enc_m.bindPipeline(v.ticket(), pso);
        try enc_m.setTensorReadOnly(y, comptime gdn.common.bufSlot(root, "y_in"));
        try enc_m.setTensorReadOnly(z, comptime gdn.common.bufSlot(root, "z_buf"));
        try enc_m.setTensorReadOnly(nw, comptime gdn.common.bufSlot(root, "norm_w"));
        try enc_m.setTensor(q_mut, comptime gdn.common.bufSlot(root, "q_out"));
        try enc_m.setTensor(s_mut, comptime gdn.common.bufSlot(root, "s_out"));
        try enc_m.setValue(gdn.graphs.NormGateQuantGenericParams, &p, comptime gdn.common.paramsSlot(root));
        try enc_m.launchThreadgroups(v.ticket(), .{ 2, 1, 1 }, .{ 128, 1, 1 });
        enc_m.end();
            _ = try cb_enc_m.commitAndWait();
        var diffs: usize = 0;
        for (q_ok.hostSlice(i8).?, q_mut.hostSlice(i8).?) |a, b| if (a != b) { diffs += 1; };
        if (diffs == 0) return error.MutantSurvived;
    }

    // 4) gdn_bf16_norm_gate_bf16: kill 3 mutants (sigmoid sign flip, F1 drop y_scaled_bf round, F8 naive F32 sigmoid)
    {
        const y = try arena.allocTensor(&.{ 2, 4, 128 }, .bfloat16);
        const z = try arena.allocTensor(&.{ 2, 4, 128 }, .bfloat16);
        const nw = try arena.allocTensor(&.{128}, .bfloat16);
        @memset(y.hostSlice(u16).?, 0x3F80); // 1.0 -> with eps=8.0, inv_rms=1/3 triggers F1 trap
        @memset(nw.hostSlice(u16).?, 0x3F82); // 1.015625
        for (z.hostSlice(u16).?, 0..) |*slot, i| {
            slot.* = switch (i & 3) {
                0 => 0x3F80, // F1 trap
                1 => 0x3C01, // F8 landmark (MLX=0x3F00 vs F32=0x3F01)
                2 => 0xC008, // F8 landmark (-2.125)
                else => 0xBEFC, // F8 landmark (-0.4921875)
            };
        }
        const out_ok = try arena.allocTensor(&.{ 2, 4, 128 }, .bfloat16);
        const out_mut = try arena.allocTensor(&.{ 2, 4, 128 }, .bfloat16);
        var cb_enc = try ctx.beginCommandBuffer(false);
        var enc = try cb_enc.beginCompute();
        _ = try gdn.encodeBf16GdnNormGate(ctx.dev, &ctx.pipelines, &enc, .{ .y_in = y, .z_in = z, .norm_w = nw, .y_out = out_ok, .eps = 8.0 });
        enc.end();
        _ = try cb_enc.commitAndWait();

        const gdn_mutants = [_]struct { needle: []const u8, repl: []const u8 }{
            .{ .needle = "(g < 0.0f) ? sy : bfloat(1.0f - float(sy))", .repl = "(g >= 0.0f) ? sy : bfloat(1.0f - float(sy))" },
            .{ .needle = "const bfloat y_scaled_bf = bfloat(yv * inv_rms);\n        const bfloat y_norm_bf = bfloat(float(nw_bf) * float(y_scaled_bf));", .repl = "const bfloat y_norm_bf = bfloat((yv * inv_rms) * float(nw_bf));" },
            .{ .needle = "const bfloat sig_bf = sigmoid_bf16_exact(zv_bf);", .repl = "const bfloat sig_bf = bfloat(1.0f / (1.0f + metal::precise::exp(-float(zv_bf))));" },
        };
        const root = gdn.graphs.graph_gdn_bf16_norm_gate_bf16.single;
        const facts: qs.op_contract.Facts(gdn.bf16_norm_gate.Bf16GdnNormGateArg) = .init(.{ .y_in = y.facts(), .z_in = z.facts(), .norm_w = nw.facts(), .y_out = out_mut.facts() });
        const v = try qs.op_contract.validate(&gdn.bf16_norm_gate.BF16_GDN_NORM_GATE_CONTRACT, .metal, &facts, 8.0);
        const p: gdn.graphs.Bf16GdnNormGateParams = .{ .m_rows = 2, .hv = 4, .head_dim = 128, .eps = 8.0 };
        for (gdn_mutants) |mut| {
            const mut_msl = try runMutatedPatch(allocator, fusion_gen.gdn_bf16_norm_gate_bf16_metal_msl, mut.needle, mut.repl);
            defer allocator.free(mut_msl);
            const pso = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{ .fn_name_z = fusion_gen.gdn_bf16_norm_gate_bf16_metal_fn, .msl_source = mut_msl, .math_mode = fusion_gen.gdn_bf16_norm_gate_bf16_metal_math_mode });
            var cb_enc_m = try ctx.beginCommandBuffer(false);
            var enc_m = try cb_enc_m.beginCompute();
            try enc_m.bindPipeline(v.ticket(), pso);
            try enc_m.setTensorReadOnly(y, comptime gdn.common.bufSlot(root, "y_in"));
            try enc_m.setTensorReadOnly(z, comptime gdn.common.bufSlot(root, "z_in"));
            try enc_m.setTensorReadOnly(nw, comptime gdn.common.bufSlot(root, "norm_w"));
            try enc_m.setTensor(out_mut, comptime gdn.common.bufSlot(root, "y_out"));
            try enc_m.setValue(gdn.graphs.Bf16GdnNormGateParams, &p, comptime gdn.common.paramsSlot(root));
            try enc_m.launchThreadgroups(
                v.ticket(),
                .{ gdn.common.ceilDiv(p.hv, gdn.bf16_norm_gate.HEADS_PER_TG), p.m_rows, 1 },
                .{ gdn.bf16_norm_gate.SIMD_WIDTH, gdn.bf16_norm_gate.HEADS_PER_TG, 1 },
            );
            enc_m.end();
            _ = try cb_enc_m.commitAndWait();
            var diffs: usize = 0;
            for (out_ok.hostSlice(u16).?, out_mut.hostSlice(u16).?) |a, b| if (a != b) { diffs += 1; };
            if (diffs == 0) return error.MutantSurvived;
        }
    }

    // 5) gdn_chunk_inplace_bf16: perturb delta sign (v_cur - v_pred) -> (v_cur + v_pred)
    {
        const q = try arena.allocTensor(&.{ 1, 3, 2, 64 }, .bfloat16);
        const k = try arena.allocTensor(&.{ 1, 3, 2, 64 }, .bfloat16);
        const v = try arena.allocTensor(&.{ 1, 3, 4, 8 }, .bfloat16);
        const g = try arena.allocTensor(&.{ 1, 3, 4 }, .float32);
        const beta = try arena.allocTensor(&.{ 1, 3, 4 }, .float32);
        const st_ok = try arena.allocTensor(&.{ 1, 4, 8, 64 }, .float32);
        const st_mut = try arena.allocTensor(&.{ 1, 4, 8, 64 }, .float32);
        const y_ok = try arena.allocTensor(&.{ 1, 3, 4, 8 }, .bfloat16);
        const y_mut = try arena.allocTensor(&.{ 1, 3, 4, 8 }, .bfloat16);
        harness.fillDeterministicBf16(q.hostSlice(u16).?, 0x9010, 0.5);
        harness.fillDeterministicBf16(k.hostSlice(u16).?, 0x9011, 0.5);
        harness.fillDeterministicBf16(v.hostSlice(u16).?, 0x9012, 0.5);
        harness.fillDeterministicF32(g.hostSlice(f32).?, 0x9013, 0.2);
        harness.fillDeterministicF32(beta.hostSlice(f32).?, 0x9014, 0.5);
        harness.fillDeterministicF32(st_ok.hostSlice(f32).?, 0x9015, 0.3);
        @memcpy(st_mut.hostSlice(f32).?, st_ok.hostSlice(f32).?);

        var cb_enc = try ctx.beginCommandBuffer(false);
            var enc = try cb_enc.beginCompute();
        _ = try gdn.encodeGdnChunk(ctx.dev, &ctx.pipelines, &enc, .{ .q_in = q, .k_in = k, .v_in = v, .g_in = g, .beta_in = beta, .state_io = st_ok, .y_out = y_ok });
        enc.end();
            _ = try cb_enc.commitAndWait();

        const mut_msl = try runMutatedPatch(allocator, fusion_gen.gdn_chunk_inplace_bf16_metal_msl, "beta * (v_cur - v_pred)", "beta * (v_cur + v_pred)");
        defer allocator.free(mut_msl);
        const pso = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{ .fn_name_z = fusion_gen.gdn_chunk_inplace_bf16_metal_fn, .msl_source = mut_msl, .math_mode = fusion_gen.gdn_chunk_inplace_bf16_metal_math_mode });
        const root = gdn.graphs.graph_gdn_chunk_inplace_bf16.single;
        const facts: qs.op_contract.Facts(gdn.chunk_inplace.GdnChunkArg) = .init(.{ .q_in = q.facts(), .k_in = k.facts(), .v_in = v.facts(), .g_in = g.facts(), .beta_in = beta.facts(), .state_io = st_mut.facts(), .y_out = y_mut.facts() });
        const v_c = try qs.op_contract.validate(&gdn.chunk_inplace.GDN_CHUNK_CONTRACT, .metal, &facts, {});
        const p: gdn.graphs.GdnChunkParams = .{ .b_cnt = 1, .seq_len = 3, .hk = 2, .hv = 4, .dk = 64, .dv = 8 };
        var cb_enc_m = try ctx.beginCommandBuffer(false);
            var enc_m = try cb_enc_m.beginCompute();
        try enc_m.bindPipeline(v_c.ticket(), pso);
        try enc_m.setTensorReadOnly(q, comptime gdn.common.bufSlot(root, "q_in"));
        try enc_m.setTensorReadOnly(k, comptime gdn.common.bufSlot(root, "k_in"));
        try enc_m.setTensorReadOnly(v, comptime gdn.common.bufSlot(root, "v_in"));
        try enc_m.setTensorReadOnly(g, comptime gdn.common.bufSlot(root, "g_in"));
        try enc_m.setTensorReadOnly(beta, comptime gdn.common.bufSlot(root, "beta_in"));
        try enc_m.setTensor(st_mut, comptime gdn.common.bufSlot(root, "state_io"));
        try enc_m.setTensor(y_mut, comptime gdn.common.bufSlot(root, "y_out"));
        try enc_m.setValue(gdn.graphs.GdnChunkParams, &p, comptime gdn.common.paramsSlot(root));
        try enc_m.launchThreadgroups(v_c.ticket(), .{ 2, 4, 1 }, .{ 128, 1, 1 });
        enc_m.end();
            _ = try cb_enc_m.commitAndWait();
        var diffs: usize = 0;
        for (y_ok.hostSlice(u16).?, y_mut.hostSlice(u16).?) |a, b| if (a != b) { diffs += 1; };
        if (diffs == 0) return error.MutantSurvived;
    }

    // 6) ple_conv_bf16: kill 3 mutants (flip silu residual sign, F1 drop addend BF16 round, F8 naive F32 sigmoid)
    {
        const gvn = try arena.allocTensor(&.{ 1, 4, 128 }, .bfloat16);
        const prev = try arena.allocTensor(&.{ 1, 9, 128 }, .bfloat16);
        const cw = try arena.allocTensor(&.{ 128, 4 }, .bfloat16);
        const gv = try arena.allocTensor(&.{ 1, 4, 128 }, .bfloat16);
        const stm = try arena.allocTensor(&.{ 1, 4, 128 }, .bfloat16);
        const out_ok = try arena.allocTensor(&.{ 1, 4, 128 }, .bfloat16);
        const ns_ok = try arena.allocTensor(&.{ 1, 9, 128 }, .bfloat16);
        const out_mut = try arena.allocTensor(&.{ 1, 4, 128 }, .bfloat16);
        const ns_mut = try arena.allocTensor(&.{ 1, 9, 128 }, .bfloat16);
        @memset(prev.hostSlice(u16).?, 0);
        const cw_s = cw.hostSlice(u16).?;
        @memset(cw_s, 0);
        for (0..128) |ci| cw_s[ci * 4 + 3] = 0x3F80;
        for (gvn.hostSlice(u16).?, 0..) |*slot, i| {
            slot.* = switch (i & 3) {
                0 => 0x3F81, // F1 addend trap
                1 => 0xC008, // F8 landmark (-2.125)
                2 => 0xBEFC, // F8 landmark (-0.4921875)
                else => 0x3C01, // F8 landmark
            };
        }
        for (gv.hostSlice(u16).?, 0..) |*slot, i| slot.* = if ((i & 3) == 0) 0x3F80 else 0x0000;
        for (stm.hostSlice(u16).?, 0..) |*slot, i| slot.* = if ((i & 3) == 0) 0x3F83 else 0x0000;
        var cb_enc = try ctx.beginCommandBuffer(false);
        var enc = try cb_enc.beginCompute();
        _ = try hc.encodePleConv(ctx.dev, &ctx.pipelines, &enc, .{ .gvn_in = gvn, .prev_state = prev, .conv_w = cw, .gv_in = gv, .stream_in = stm, .out = out_ok, .next_state = ns_ok, .dilation = 3, .has_prev = true });
        enc.end();
        _ = try cb_enc.commitAndWait();

        const ple_mutants = [_]struct { needle: []const u8, repl: []const u8 }{
            .{ .needle = "float(gv_bf) + float(conv_act)", .repl = "float(gv_bf) - float(conv_act)" },
            .{ .needle = "const bfloat addend = bfloat(float(gv_bf) + float(conv_act));\n        return bfloat(float(stream_bf) + float(addend));", .repl = "return bfloat(float(stream_bf) + float(gv_bf) + float(conv_act));" },
            .{ .needle = "const bfloat sig_bf = sigmoid_bf16_exact(conv_bf);", .repl = "const bfloat sig_bf = bfloat(1.0f / (1.0f + metal::precise::exp(-float(conv_bf))));" },
        };
        const root = hc.graphs.graph_ple_conv_bf16.single;
        const facts: qs.op_contract.Facts(hc.ple_conv.PleConvArg) = .init(.{ .gvn_in = gvn.facts(), .prev_state = prev.facts(), .conv_w = cw.facts(), .gv_in = gv.facts(), .stream_in = stm.facts(), .out = out_mut.facts(), .next_state = ns_mut.facts() });
        const v_p = try qs.op_contract.validate(&hc.ple_conv.PLE_CONV_CONTRACT, .metal, &facts, .{ .dilation = 3, .has_prev = true });
        const p: hc.graphs.PleConvParams = .{ .b_cnt = 1, .seq_len = 4, .c_tot = 128, .k_size = 4, .dilation = 3, .has_prev = 1 };
        for (ple_mutants) |mut| {
            const mut_msl = try runMutatedPatch(allocator, fusion_gen.ple_conv_bf16_metal_msl, mut.needle, mut.repl);
            defer allocator.free(mut_msl);
            const pso = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{ .fn_name_z = fusion_gen.ple_conv_bf16_metal_fn, .msl_source = mut_msl, .math_mode = fusion_gen.ple_conv_bf16_metal_math_mode });
            var cb_enc_m = try ctx.beginCommandBuffer(false);
            var enc_m = try cb_enc_m.beginCompute();
            try enc_m.bindPipeline(v_p.ticket(), pso);
            try enc_m.setTensorReadOnly(gvn, comptime hc.common.bufSlot(root, "gvn_in"));
            try enc_m.setTensorReadOnly(prev, comptime hc.common.bufSlot(root, "prev_state"));
            try enc_m.setTensorReadOnly(cw, comptime hc.common.bufSlot(root, "conv_w"));
            try enc_m.setTensorReadOnly(gv, comptime hc.common.bufSlot(root, "gv_in"));
            try enc_m.setTensorReadOnly(stm, comptime hc.common.bufSlot(root, "stream_in"));
            try enc_m.setTensor(out_mut, comptime hc.common.bufSlot(root, "out"));
            try enc_m.setTensor(ns_mut, comptime hc.common.bufSlot(root, "next_state"));
            try enc_m.setValue(hc.graphs.PleConvParams, &p, comptime hc.common.paramsSlot(root));
            try enc_m.launchThreadgroups(v_p.ticket(), .{ 1, 9, 1 }, .{ 128, 1, 1 });
            enc_m.end();
            _ = try cb_enc_m.commitAndWait();
            var diffs: usize = 0;
            for (out_ok.hostSlice(u16).?, out_mut.hostSlice(u16).?) |a, b| if (a != b) { diffs += 1; };
            if (diffs == 0) return error.MutantSurvived;
        }
    }

    // 7) hc_mix_bf16: perturb mix accumulate
    {
        const h_in = try arena.allocTensor(&.{ 2, 4, 256 }, .bfloat16);
        const br = try arena.allocTensor(&.{ 2, 256 }, .bfloat16);
        const inj = try arena.allocTensor(&.{ 2, 4 }, .bfloat16);
        const mix = try arena.allocTensor(&.{ 2, 4 }, .float32);
        const nw = try arena.allocTensor(&.{ 4, 256 }, .bfloat16);
        const hn_ok = try arena.allocTensor(&.{ 2, 4, 256 }, .bfloat16);
        const mx_ok = try arena.allocTensor(&.{ 2, 256 }, .bfloat16);
        const hn_mut = try arena.allocTensor(&.{ 2, 4, 256 }, .bfloat16);
        const mx_mut = try arena.allocTensor(&.{ 2, 256 }, .bfloat16);
        harness.fillDeterministicBf16(h_in.hostSlice(u16).?, 0x9030, 1.0);
        harness.fillDeterministicBf16(br.hostSlice(u16).?, 0x9031, 0.7);
        harness.fillDeterministicBf16(inj.hostSlice(u16).?, 0x9032, 0.5);
        harness.fillDeterministicF32(mix.hostSlice(f32).?, 0x9033, 0.6);
        harness.fillDeterministicBf16(nw.hostSlice(u16).?, 0x9034, 0.9);
        var cb_enc = try ctx.beginCommandBuffer(false);
            var enc = try cb_enc.beginCompute();
        _ = try hc.encodeHcMix(ctx.dev, &ctx.pipelines, &enc, .{ .h_in = h_in, .branch_out = br, .inj_w = inj, .mix_w = mix, .norm_w = nw, .h_next = hn_ok, .mixed_out = mx_ok, .eps = 1e-6 });
        enc.end();
            _ = try cb_enc.commitAndWait();

        const mut_msl = try runMutatedPatch(allocator, fusion_gen.hc_mix_bf16_metal_msl, "metal::fma(mw, normed, acc);", "metal::fma(-mw, normed, acc);");
        defer allocator.free(mut_msl);
        const pso = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{ .fn_name_z = fusion_gen.hc_mix_bf16_metal_fn, .msl_source = mut_msl, .math_mode = fusion_gen.hc_mix_bf16_metal_math_mode });
        const root = hc.graphs.graph_hc_mix_bf16.single;
        const facts: qs.op_contract.Facts(hc.hc_mix.HcMixArg) = .init(.{ .h_in = h_in.facts(), .branch_out = br.facts(), .inj_w = inj.facts(), .mix_w = mix.facts(), .norm_w = nw.facts(), .h_next = hn_mut.facts(), .mixed_out = mx_mut.facts() });
        const v_h = try qs.op_contract.validate(&hc.hc_mix.HC_MIX_CONTRACT, .metal, &facts, 1e-6);
        const p: hc.graphs.HcMixParams = .{ .m_rows = 2, .hc = 4, .hidden = 256, .eps = 1e-6 };
        var cb_enc_m = try ctx.beginCommandBuffer(false);
            var enc_m = try cb_enc_m.beginCompute();
        try enc_m.bindPipeline(v_h.ticket(), pso);
        try enc_m.setTensorReadOnly(h_in, comptime hc.common.bufSlot(root, "h_in"));
        try enc_m.setTensorReadOnly(br, comptime hc.common.bufSlot(root, "branch_out"));
        try enc_m.setTensorReadOnly(inj, comptime hc.common.bufSlot(root, "inj_w"));
        try enc_m.setTensorReadOnly(mix, comptime hc.common.bufSlot(root, "mix_w"));
        try enc_m.setTensorReadOnly(nw, comptime hc.common.bufSlot(root, "norm_w"));
        try enc_m.setTensor(hn_mut, comptime hc.common.bufSlot(root, "h_next"));
        try enc_m.setTensor(mx_mut, comptime hc.common.bufSlot(root, "mixed_out"));
        try enc_m.setValue(hc.graphs.HcMixParams, &p, comptime hc.common.paramsSlot(root));
        try enc_m.launchThreadgroups(v_h.ticket(), .{ 2, 1, 1 }, .{ 256, 1, 1 });
        enc_m.end();
            _ = try cb_enc_m.commitAndWait();
        var diffs: usize = 0;
        for (mx_ok.hostSlice(u16).?, mx_mut.hostSlice(u16).?) |a, b| if (a != b) { diffs += 1; };
        if (diffs == 0) return error.MutantSurvived;
    }

    // 8) Hint8Rot (R4 truncation instead of RNE): passes <= 1 bf16 ULP, killed by 0-ULP b07cbc0f v1 anchor
    {
        const x = try arena.allocTensor(&.{ 2, 512 }, .bfloat16);
        harness.fillDeterministicBf16(x.hostSlice(u16).?, 0x9041, 1.5);
        const y_v1 = try arena.allocTensor(&.{ 2, 512 }, .bfloat16);
        const y_mut = try arena.allocTensor(&.{ 2, 512 }, .bfloat16);
        const pso_v1 = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{ .fn_name_z = "v1_b07cbc0f_hint8_rot_bf16", .msl_source = V1Hint8RotMsl, .math_mode = .mlx_safe });
        const v1_ticket = try v1AnchorTicket(x);
        const v1_p: V1H256RotParams = .{ .m_rows = 2, .k_dim = 512 };

        const mut_msl = try runMutatedPatch(
            allocator,
            fusion_gen.quant_hint8_rot_generic_bf16_metal_msl,
            "(out + 0u) = metal::vec<bfloat, 2>(bfloat(v0), bfloat(v1));",
            "(out + 0u) = metal::vec<bfloat, 2>(as_type<bfloat>(ushort(as_type<uint>(v0) >> 16u)), as_type<bfloat>(ushort(as_type<uint>(v1) >> 16u)));",
        );
        defer allocator.free(mut_msl);
        const pso_m = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{ .fn_name_z = fusion_gen.quant_hint8_rot_generic_bf16_metal_fn, .msl_source = mut_msl, .math_mode = fusion_gen.quant_hint8_rot_generic_bf16_metal_math_mode });
        const root = quant.graphs.graph_quant_hint8_rot_generic_bf16.single;
        const facts: qs.op_contract.Facts(quant.hint8_rot.Hint8RotArg) = .init(.{ .x = x.facts(), .x_rot = y_mut.facts() });
        const v = try qs.op_contract.validate(&quant.hint8_rot.HINT8_ROT_CONTRACT, .metal, &facts, {});
        const p: quant.graphs.QuantRotGenericParams = .{ .m_rows = 2, .k_dim = 512 };

        var cb_m = try ctx.beginCommandBuffer(false);
        var enc_m = try cb_m.beginCompute();
        try enc_m.bindPipeline(v1_ticket, pso_v1);
        try enc_m.setTensorReadOnly(x, 0);
        try enc_m.setTensor(y_v1, 1);
        try enc_m.setValue(V1H256RotParams, &v1_p, 2);
        try enc_m.launchThreadgroups(v1_ticket, .{ 2, 1, 1 }, .{ 128, 1, 1 });
        try enc_m.bindPipeline(v.ticket(), pso_m);
        try enc_m.setTensorReadOnly(x, comptime quant.common.bufSlot(root, "x"));
        try enc_m.setTensor(y_mut, comptime quant.common.bufSlot(root, "x_rot"));
        try enc_m.setValue(quant.graphs.QuantRotGenericParams, &p, comptime quant.common.paramsSlot(root));
        try enc_m.launchThreadgroups(v.ticket(), .{ 1, 2, 1 }, .{ 128, 1, 1 });
        enc_m.end();
        _ = try cb_m.commitAndWait();

        var diffs: usize = 0;
        var max_ulp: u16 = 0;
        for (y_v1.hostSlice(u16).?, y_mut.hostSlice(u16).?) |a, b| {
            if (a != b) {
                diffs += 1;
                max_ulp = @max(max_ulp, bf16UlpDiff(a, b));
            }
        }
        if (diffs == 0) return error.MutantSurvived;
        try std.testing.expectEqual(@as(u16, 1), max_ulp);
    }

    // 9) Bf16GdnNormGate (R4 truncation instead of RNE): passes <= 1 bf16 ULP, killed by 0-ULP Stock-MLX parity
    {
        const y = try arena.allocTensor(&.{ 2, 4, 128 }, .bfloat16);
        const z = try arena.allocTensor(&.{ 2, 4, 128 }, .bfloat16);
        const nw = try arena.allocTensor(&.{128}, .bfloat16);
        harness.fillDeterministicBf16(y.hostSlice(u16).?, 0x9042, 1.2);
        harness.fillDeterministicBf16(z.hostSlice(u16).?, 0x9043, 1.8);
        harness.fillDeterministicBf16(nw.hostSlice(u16).?, 0x9044, 0.9);
        const out_ok = try arena.allocTensor(&.{ 2, 4, 128 }, .bfloat16);
        const out_mut = try arena.allocTensor(&.{ 2, 4, 128 }, .bfloat16);

        const mut_msl = try runMutatedPatch(
            allocator,
            fusion_gen.gdn_bf16_norm_gate_bf16_metal_msl,
            "return bfloat(float(y_norm_bf) * float(sig_bf));",
            "return as_type<bfloat>(ushort(as_type<uint>(float(y_norm_bf) * float(sig_bf)) >> 16u));",
        );
        defer allocator.free(mut_msl);
        const pso_m = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{ .fn_name_z = fusion_gen.gdn_bf16_norm_gate_bf16_metal_fn, .msl_source = mut_msl, .math_mode = fusion_gen.gdn_bf16_norm_gate_bf16_metal_math_mode });
        const root = gdn.graphs.graph_gdn_bf16_norm_gate_bf16.single;
        const facts: qs.op_contract.Facts(gdn.bf16_norm_gate.Bf16GdnNormGateArg) = .init(.{ .y_in = y.facts(), .z_in = z.facts(), .norm_w = nw.facts(), .y_out = out_mut.facts() });
        const v = try qs.op_contract.validate(&gdn.bf16_norm_gate.BF16_GDN_NORM_GATE_CONTRACT, .metal, &facts, 1e-6);
        const p: gdn.graphs.Bf16GdnNormGateParams = .{ .m_rows = 2, .hv = 4, .head_dim = 128, .eps = 1e-6 };

        var cb_m = try ctx.beginCommandBuffer(false);
        var enc_m = try cb_m.beginCompute();
        _ = try gdn.encodeBf16GdnNormGate(ctx.dev, &ctx.pipelines, &enc_m, .{ .y_in = y, .z_in = z, .norm_w = nw, .y_out = out_ok, .eps = 1e-6 });
        try enc_m.bindPipeline(v.ticket(), pso_m);
        try enc_m.setTensorReadOnly(y, comptime gdn.common.bufSlot(root, "y_in"));
        try enc_m.setTensorReadOnly(z, comptime gdn.common.bufSlot(root, "z_in"));
        try enc_m.setTensorReadOnly(nw, comptime gdn.common.bufSlot(root, "norm_w"));
        try enc_m.setTensor(out_mut, comptime gdn.common.bufSlot(root, "y_out"));
        try enc_m.setValue(gdn.graphs.Bf16GdnNormGateParams, &p, comptime gdn.common.paramsSlot(root));
        try enc_m.launchThreadgroups(
            v.ticket(),
            .{ gdn.common.ceilDiv(p.hv, gdn.bf16_norm_gate.HEADS_PER_TG), p.m_rows, 1 },
            .{ gdn.bf16_norm_gate.SIMD_WIDTH, gdn.bf16_norm_gate.HEADS_PER_TG, 1 },
        );
        enc_m.end();
        _ = try cb_m.commitAndWait();

        var diffs: usize = 0;
        var max_ulp: u16 = 0;
        for (out_ok.hostSlice(u16).?, out_mut.hostSlice(u16).?) |a, b| {
            if (a != b) {
                diffs += 1;
                max_ulp = @max(max_ulp, bf16UlpDiff(a, b));
            }
        }
        if (diffs == 0) return error.MutantSurvived;
        try std.testing.expectEqual(@as(u16, 1), max_ulp);
    }

    // 10) GdnChunk (O1 changed sum order): passes 2e-2 relative oracle, killed by 0-ULP b07cbc0f v1 anchor
    {
        const q = try arena.allocTensor(&.{ 1, 8, 2, 128 }, .bfloat16);
        const k = try arena.allocTensor(&.{ 1, 8, 2, 128 }, .bfloat16);
        const v = try arena.allocTensor(&.{ 1, 8, 4, 16 }, .bfloat16);
        const g = try arena.allocTensor(&.{ 1, 8, 4 }, .float32);
        const beta = try arena.allocTensor(&.{ 1, 8, 4 }, .float32);
        const st_v1 = try arena.allocTensor(&.{ 1, 4, 16, 128 }, .float32);
        const st_mut = try arena.allocTensor(&.{ 1, 4, 16, 128 }, .float32);
        const y_v1 = try arena.allocTensor(&.{ 1, 8, 4, 16 }, .bfloat16);
        const y_mut = try arena.allocTensor(&.{ 1, 8, 4, 16 }, .bfloat16);
        harness.fillDeterministicBf16(q.hostSlice(u16).?, 0x9050, 0.5);
        harness.fillDeterministicBf16(k.hostSlice(u16).?, 0x9051, 0.5);
        harness.fillDeterministicBf16(v.hostSlice(u16).?, 0x9052, 0.5);
        harness.fillDeterministicF32(g.hostSlice(f32).?, 0x9053, 0.4);
        for (g.hostSlice(f32).?) |*gv| gv.* = -@abs(gv.*);
        harness.fillDeterministicF32(beta.hostSlice(f32).?, 0x9054, 0.4);
        for (beta.hostSlice(f32).?) |*bv| bv.* = 0.5 + 0.5 * bv.*;
        harness.fillDeterministicF32(st_v1.hostSlice(f32).?, 0x9055, 0.3);
        @memcpy(st_mut.hostSlice(u32).?, st_v1.hostSlice(u32).?);

        const pso_v1 = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{ .fn_name_z = "v1_b07cbc0f_gdn_chunk_inplace", .msl_source = V1GdnChunkMsl, .math_mode = .fast });
        const v1_ticket = try v1AnchorTicket(q);
        const v1_p: V1GdnChunkParams = .{ .b_cnt = 1, .seq_len = 8, .hk = 2, .hv = 4, .dk = 128, .dv = 16 };

        const mut_msl = try runMutatedPatch(
            allocator,
            fusion_gen.gdn_chunk_inplace_bf16_metal_msl,
            "            if constexpr (D_PER_LANE > 0u) { s0 *= decay; k0 = Loader::loadK(b, qk_off + 0u); q0 = Loader::loadQ(b, qk_off + 0u); v_pred = metal::fma(k0, s0, v_pred); }\n" ++
                "            if constexpr (D_PER_LANE > 1u) { s1 *= decay; k1 = Loader::loadK(b, qk_off + 1u); q1 = Loader::loadQ(b, qk_off + 1u); v_pred = metal::fma(k1, s1, v_pred); }",
            "            if constexpr (D_PER_LANE > 1u) { s1 *= decay; k1 = Loader::loadK(b, qk_off + 1u); q1 = Loader::loadQ(b, qk_off + 1u); v_pred = metal::fma(k1, s1, v_pred); }\n" ++
                "            if constexpr (D_PER_LANE > 0u) { s0 *= decay; k0 = Loader::loadK(b, qk_off + 0u); q0 = Loader::loadQ(b, qk_off + 0u); v_pred = metal::fma(k0, s0, v_pred); }",
        );
        defer allocator.free(mut_msl);
        const pso_m = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{ .fn_name_z = fusion_gen.gdn_chunk_inplace_bf16_metal_fn, .msl_source = mut_msl, .math_mode = fusion_gen.gdn_chunk_inplace_bf16_metal_math_mode });
        const root = gdn.graphs.graph_gdn_chunk_inplace_bf16.single;
        const facts: qs.op_contract.Facts(gdn.chunk_inplace.GdnChunkArg) = .init(.{ .q_in = q.facts(), .k_in = k.facts(), .v_in = v.facts(), .g_in = g.facts(), .beta_in = beta.facts(), .state_io = st_mut.facts(), .y_out = y_mut.facts() });
        const v_c = try qs.op_contract.validate(&gdn.chunk_inplace.GDN_CHUNK_CONTRACT, .metal, &facts, {});
        const p: gdn.graphs.GdnChunkParams = .{ .b_cnt = 1, .seq_len = 8, .hk = 2, .hv = 4, .dk = 128, .dv = 16 };

        var cb_m = try ctx.beginCommandBuffer(false);
        var enc_m = try cb_m.beginCompute();
        try enc_m.bindPipeline(v1_ticket, pso_v1);
        try enc_m.setTensorReadOnly(q, 0);
        try enc_m.setTensorReadOnly(k, 1);
        try enc_m.setTensorReadOnly(v, 2);
        try enc_m.setTensorReadOnly(g, 3);
        try enc_m.setTensorReadOnly(beta, 4);
        try enc_m.setTensor(st_v1, 5);
        try enc_m.setTensor(y_v1, 6);
        try enc_m.setValue(V1GdnChunkParams, &v1_p, 7);
        try enc_m.launchThreadgroups(v1_ticket, .{ 4, 4, 1 }, .{ 128, 1, 1 });
        try enc_m.bindPipeline(v_c.ticket(), pso_m);
        try enc_m.setTensorReadOnly(q, comptime gdn.common.bufSlot(root, "q_in"));
        try enc_m.setTensorReadOnly(k, comptime gdn.common.bufSlot(root, "k_in"));
        try enc_m.setTensorReadOnly(v, comptime gdn.common.bufSlot(root, "v_in"));
        try enc_m.setTensorReadOnly(g, comptime gdn.common.bufSlot(root, "g_in"));
        try enc_m.setTensorReadOnly(beta, comptime gdn.common.bufSlot(root, "beta_in"));
        try enc_m.setTensor(st_mut, comptime gdn.common.bufSlot(root, "state_io"));
        try enc_m.setTensor(y_mut, comptime gdn.common.bufSlot(root, "y_out"));
        try enc_m.setValue(gdn.graphs.GdnChunkParams, &p, comptime gdn.common.paramsSlot(root));
        try enc_m.launchThreadgroups(v_c.ticket(), .{ 4, 4, 1 }, .{ 128, 1, 1 });
        enc_m.end();
        _ = try cb_m.commitAndWait();

        var st_diffs: usize = 0;
        for (st_v1.hostSlice(u32).?, st_mut.hostSlice(u32).?) |a, b| if (a != b) {
            st_diffs += 1;
        };
        if (st_diffs == 0) return error.MutantSurvived;
    }

    // 11) PleConv (R4 truncation instead of RNE): passes <= 1 bf16 ULP, killed by 0-ULP Stock-MLX parity
    {
        const gvn = try arena.allocTensor(&.{ 1, 4, 128 }, .bfloat16);
        const prev = try arena.allocTensor(&.{ 1, 9, 128 }, .bfloat16);
        const cw = try arena.allocTensor(&.{ 128, 4 }, .bfloat16);
        const gv = try arena.allocTensor(&.{ 1, 4, 128 }, .bfloat16);
        const stm = try arena.allocTensor(&.{ 1, 4, 128 }, .bfloat16);
        const out_ok = try arena.allocTensor(&.{ 1, 4, 128 }, .bfloat16);
        const ns_ok = try arena.allocTensor(&.{ 1, 9, 128 }, .bfloat16);
        const out_mut = try arena.allocTensor(&.{ 1, 4, 128 }, .bfloat16);
        const ns_mut = try arena.allocTensor(&.{ 1, 9, 128 }, .bfloat16);
        harness.fillDeterministicBf16(gvn.hostSlice(u16).?, 0x9060, 1.0);
        harness.fillDeterministicBf16(prev.hostSlice(u16).?, 0x9061, 1.0);
        harness.fillDeterministicBf16(cw.hostSlice(u16).?, 0x9062, 0.8);
        harness.fillDeterministicBf16(gv.hostSlice(u16).?, 0x9063, 0.5);
        harness.fillDeterministicBf16(stm.hostSlice(u16).?, 0x9064, 0.5);

        const mut_msl = try runMutatedPatch(
            allocator,
            fusion_gen.ple_conv_bf16_metal_msl,
            "return bfloat(float(stream_bf) + float(addend));",
            "return as_type<bfloat>(ushort(as_type<uint>(float(stream_bf) + float(addend)) >> 16u));",
        );
        defer allocator.free(mut_msl);
        const pso_m = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{ .fn_name_z = fusion_gen.ple_conv_bf16_metal_fn, .msl_source = mut_msl, .math_mode = fusion_gen.ple_conv_bf16_metal_math_mode });
        const root = hc.graphs.graph_ple_conv_bf16.single;
        const facts: qs.op_contract.Facts(hc.ple_conv.PleConvArg) = .init(.{ .gvn_in = gvn.facts(), .prev_state = prev.facts(), .conv_w = cw.facts(), .gv_in = gv.facts(), .stream_in = stm.facts(), .out = out_mut.facts(), .next_state = ns_mut.facts() });
        const v_p = try qs.op_contract.validate(&hc.ple_conv.PLE_CONV_CONTRACT, .metal, &facts, .{ .dilation = 3, .has_prev = true });
        const p: hc.graphs.PleConvParams = .{ .b_cnt = 1, .seq_len = 4, .c_tot = 128, .k_size = 4, .dilation = 3, .has_prev = 1 };

        var cb_m = try ctx.beginCommandBuffer(false);
        var enc_m = try cb_m.beginCompute();
        _ = try hc.encodePleConv(ctx.dev, &ctx.pipelines, &enc_m, .{ .gvn_in = gvn, .prev_state = prev, .conv_w = cw, .gv_in = gv, .stream_in = stm, .out = out_ok, .next_state = ns_ok, .dilation = 3, .has_prev = true });
        try enc_m.bindPipeline(v_p.ticket(), pso_m);
        try enc_m.setTensorReadOnly(gvn, comptime hc.common.bufSlot(root, "gvn_in"));
        try enc_m.setTensorReadOnly(prev, comptime hc.common.bufSlot(root, "prev_state"));
        try enc_m.setTensorReadOnly(cw, comptime hc.common.bufSlot(root, "conv_w"));
        try enc_m.setTensorReadOnly(gv, comptime hc.common.bufSlot(root, "gv_in"));
        try enc_m.setTensorReadOnly(stm, comptime hc.common.bufSlot(root, "stream_in"));
        try enc_m.setTensor(out_mut, comptime hc.common.bufSlot(root, "out"));
        try enc_m.setTensor(ns_mut, comptime hc.common.bufSlot(root, "next_state"));
        try enc_m.setValue(hc.graphs.PleConvParams, &p, comptime hc.common.paramsSlot(root));
        try enc_m.launchThreadgroups(v_p.ticket(), .{ 1, 9, 1 }, .{ 128, 1, 1 });
        enc_m.end();
        _ = try cb_m.commitAndWait();

        var diffs: usize = 0;
        var max_ulp: u16 = 0;
        for (out_ok.hostSlice(u16).?, out_mut.hostSlice(u16).?) |a, b| {
            if (a != b) {
                diffs += 1;
                max_ulp = @max(max_ulp, bf16UlpDiff(a, b));
            }
        }
        if (diffs == 0) return error.MutantSurvived;
        try std.testing.expectEqual(@as(u16, 1), max_ulp);
    }

    // 12) HcMix (R4 truncation instead of RNE): passes <= 1 bf16 ULP, killed by 0-ULP b07cbc0f v1 anchor
    {
        const h_in = try arena.allocTensor(&.{ 2, 4, 256 }, .bfloat16);
        const br = try arena.allocTensor(&.{ 2, 256 }, .bfloat16);
        const inj = try arena.allocTensor(&.{ 2, 4 }, .bfloat16);
        const mix = try arena.allocTensor(&.{ 2, 4 }, .float32);
        const nw = try arena.allocTensor(&.{ 4, 256 }, .bfloat16);
        const hn_v1 = try arena.allocTensor(&.{ 2, 4, 256 }, .bfloat16);
        const mx_v1 = try arena.allocTensor(&.{ 2, 256 }, .bfloat16);
        const hn_mut = try arena.allocTensor(&.{ 2, 4, 256 }, .bfloat16);
        const mx_mut = try arena.allocTensor(&.{ 2, 256 }, .bfloat16);
        harness.fillDeterministicBf16(h_in.hostSlice(u16).?, 0x9070, 1.0);
        harness.fillDeterministicBf16(br.hostSlice(u16).?, 0x9071, 0.7);
        harness.fillDeterministicBf16(inj.hostSlice(u16).?, 0x9072, 0.5);
        harness.fillDeterministicF32(mix.hostSlice(f32).?, 0x9073, 0.6);
        harness.fillDeterministicBf16(nw.hostSlice(u16).?, 0x9074, 0.9);

        const pso_v1 = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{ .fn_name_z = "v1_b07cbc0f_hc_mix", .msl_source = V1HcMixMsl, .math_mode = .fast });
        const v1_ticket = try v1AnchorTicket(h_in);
        const v1_p: V1HcMixParams = .{ .m_rows = 2, .hc = 4, .hidden = 256, .eps = 1e-6 };

        const mut_msl = try runMutatedPatch(
            allocator,
            fusion_gen.hc_mix_bf16_metal_msl,
            "reinterpret_cast<device bfloat*>(b.qs__op_mixed_out)[off] = bfloat(v);",
            "reinterpret_cast<device bfloat*>(b.qs__op_mixed_out)[off] = as_type<bfloat>(ushort(as_type<uint>(v) >> 16u));",
        );
        defer allocator.free(mut_msl);
        const pso_m = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{ .fn_name_z = fusion_gen.hc_mix_bf16_metal_fn, .msl_source = mut_msl, .math_mode = fusion_gen.hc_mix_bf16_metal_math_mode });
        const root = hc.graphs.graph_hc_mix_bf16.single;
        const facts: qs.op_contract.Facts(hc.hc_mix.HcMixArg) = .init(.{ .h_in = h_in.facts(), .branch_out = br.facts(), .inj_w = inj.facts(), .mix_w = mix.facts(), .norm_w = nw.facts(), .h_next = hn_mut.facts(), .mixed_out = mx_mut.facts() });
        const v_h = try qs.op_contract.validate(&hc.hc_mix.HC_MIX_CONTRACT, .metal, &facts, 1e-6);
        const p: hc.graphs.HcMixParams = .{ .m_rows = 2, .hc = 4, .hidden = 256, .eps = 1e-6 };

        var cb_m = try ctx.beginCommandBuffer(false);
        var enc_m = try cb_m.beginCompute();
        try enc_m.bindPipeline(v1_ticket, pso_v1);
        try enc_m.setTensorReadOnly(h_in, 0);
        try enc_m.setTensorReadOnly(br, 1);
        try enc_m.setTensorReadOnly(inj, 2);
        try enc_m.setTensorReadOnly(mix, 3);
        try enc_m.setTensorReadOnly(nw, 4);
        try enc_m.setTensor(hn_v1, 5);
        try enc_m.setTensor(mx_v1, 6);
        try enc_m.setValue(V1HcMixParams, &v1_p, 7);
        try enc_m.launchThreadgroups(v1_ticket, .{ 2, 1, 1 }, .{ 256, 1, 1 });
        try enc_m.bindPipeline(v_h.ticket(), pso_m);
        try enc_m.setTensorReadOnly(h_in, comptime hc.common.bufSlot(root, "h_in"));
        try enc_m.setTensorReadOnly(br, comptime hc.common.bufSlot(root, "branch_out"));
        try enc_m.setTensorReadOnly(inj, comptime hc.common.bufSlot(root, "inj_w"));
        try enc_m.setTensorReadOnly(mix, comptime hc.common.bufSlot(root, "mix_w"));
        try enc_m.setTensorReadOnly(nw, comptime hc.common.bufSlot(root, "norm_w"));
        try enc_m.setTensor(hn_mut, comptime hc.common.bufSlot(root, "h_next"));
        try enc_m.setTensor(mx_mut, comptime hc.common.bufSlot(root, "mixed_out"));
        try enc_m.setValue(hc.graphs.HcMixParams, &p, comptime hc.common.paramsSlot(root));
        try enc_m.launchThreadgroups(v_h.ticket(), .{ 2, 1, 1 }, .{ 256, 1, 1 });
        enc_m.end();
        _ = try cb_m.commitAndWait();

        var diffs: usize = 0;
        var max_ulp: u16 = 0;
        for (mx_v1.hostSlice(u16).?, mx_mut.hostSlice(u16).?) |a, b| {
            if (a != b) {
                diffs += 1;
                max_ulp = @max(max_ulp, bf16UlpDiff(a, b));
            }
        }
        if (diffs == 0) return error.MutantSurvived;
        try std.testing.expectEqual(@as(u16, 1), max_ulp);
    }

    std.debug.print("[STAGING-PORTS] 9/10 compiled GPU mutants killed (7 core-math + 4 RNE-vs-truncation + 1 GdnChunk sum-order = 12/12): PASS\n", .{});
}


// ============================================================================
// 10. turbonax_nax_int8: generic DET5 hash_build + finalize_{plain,shared}
// ============================================================================

test "gpu-qwen4-staging-ports-parity: nax_int8 generic DET5 hash_build (cnt=0,64,200000,overflow) + finalize_{plain,shared} vs CPU oracle" {
    const allocator = std.testing.allocator;
    var ctx = try qs.Context.init(allocator);
    defer ctx.deinit();
    var arena = try ctx.createArena(64 * 1024 * 1024);
    defer arena.deinit();

    const m: u32 = 8;
    const k_out: u32 = 256; // non-2048 runtime width exercised by Qwen4 E2E tests
    const mk: usize = @as(usize, m) * @as(usize, k_out);
    const log_cap: usize = nax_int8.moe_det_i32.DET5_LOG_CAP;
    const ht_sz: usize = nax_int8.moe_det_i32.DET5_HT_SIZE;
    const ht_mask: u32 = @intCast(ht_sz - 1);
    const bloom_w: usize = nax_int8.moe_det_i32.DET5_BLOOM_WORDS;
    const bloom_mask: u32 = @intCast(bloom_w * 32 - 1);
    const hash_mul: u32 = 2654435761;
    const inv_q22: f32 = 2.384185791015625e-7;

    const y_acc = try arena.allocTensor(&.{ @intCast(m), @intCast(k_out) }, .int32);
    const shared = try arena.allocTensor(&.{ @intCast(m), @intCast(k_out) }, .bfloat16);
    const gate = try arena.allocTensor(&.{@intCast(m)}, .bfloat16);
    const ovf_idx = try arena.allocTensor(&.{@intCast(log_cap)}, .uint32);
    const ovf_val = try arena.allocTensor(&.{@intCast(log_cap)}, .int32);
    const ovf_cnt = try arena.allocTensor(&.{1}, .uint32);

    const ht_key = try arena.allocTensor(&.{@intCast(ht_sz)}, .uint32);
    const ht_val = try arena.allocTensor(&.{@intCast(ht_sz)}, .int32);
    const bloom = try arena.allocTensor(&.{@intCast(bloom_w)}, .uint32);
    const stat = try arena.allocTensor(&.{1}, .uint32);
    const yp = try harness.allocGuardedTensor(&arena, &.{ @intCast(m), @intCast(k_out) }, .bfloat16, true);
    const ys = try harness.allocGuardedTensor(&arena, &.{ @intCast(m), @intCast(k_out) }, .bfloat16, true);

    const y_acc_s = y_acc.hostSlice(i32).?;
    for (y_acc_s, 0..) |*v, i| {
        v.* = @as(i32, @intCast((i * 1937) % 8388608)) - 4194304;
    }
    const shared_s = shared.hostSlice(u16).?;
    const gate_s = gate.hostSlice(u16).?;
    harness.fillDeterministicBf16(shared_s, 0xB07C_1101, 2.0);
    harness.fillDeterministicBf16(gate_s, 0xB07C_1102, 1.5);

    const ovf_idx_s = ovf_idx.hostSlice(u32).?;
    const ovf_val_s = ovf_val.hostSlice(i32).?;
    @memset(ovf_idx_s, 0);
    @memset(ovf_val_s, 0);
    // Populate 200,000 overflow entries spanning past DET5_LOG_CAP / 2 (131,072) so both
    // the hash-build grid size (DET5_LOG_CAP / 256) and max_log bound (DET5_LOG_CAP) are exercised.
    const n_ovf: u32 = 64;
    const n_ovf_high: u32 = 200_000;
    for (0..n_ovf) |i| {
        ovf_idx_s[i] = @intCast((i % 24) * 37);
        ovf_val_s[i] = if ((i & 1) == 0) @as(i32, @intCast(i + 3)) else -@as(i32, @intCast(i + 1));
    }
    for (n_ovf..n_ovf_high) |i| {
        ovf_idx_s[i] = @intCast((i % 32) * 31 + 5);
        ovf_val_s[i] = if ((i & 1) == 0) 7 else -3;
    }

    const exp_bloom = try allocator.alloc(u32, bloom_w);
    defer allocator.free(exp_bloom);
    const exp_hi = try allocator.alloc(i32, mk);
    defer allocator.free(exp_hi);
    const has_key = try allocator.alloc(bool, mk);
    defer allocator.free(has_key);

    for ([_]u32{ 0, n_ovf, n_ovf_high, nax_int8.moe_det_i32.DET5_LOG_CAP + 1 }) |cnt_val| {
        ovf_cnt.hostSlice(u32).?[0] = cnt_val;
        @memset(ht_key.hostSlice(u32).?, 0);
        @memset(ht_val.hostSlice(i32).?, 0);
        @memset(bloom.hostSlice(u32).?, 0);
        @memset(stat.hostSlice(u32).?, 0);
        @memset(yp.raw.hostSlice(u16).?, harness.SENTINEL_BF16_V2);
        @memset(ys.raw.hostSlice(u16).?, harness.SENTINEL_BF16_V2);

        var cb = try ctx.beginCommandBuffer(false);
        var enc = try cb.beginCompute();
        _ = try nax_int8.moe_det_i32.encodeDet5HashBuild(ctx.dev, &ctx.pipelines, &enc, .{
            .ovf_idx = ovf_idx,
            .ovf_val = ovf_val,
            .ovf_cnt = ovf_cnt,
            .ht_key = ht_key,
            .ht_val = ht_val,
            .ovf_bloom = bloom,
            .ht_stat = stat,
        });
        enc.memoryBarrierBuffers();
        _ = try nax_int8.moe_det_i32.encodeDet5FinalizePlain(ctx.dev, &ctx.pipelines, &enc, .{
            .y_acc = y_acc,
            .ht_key = ht_key,
            .ht_val = ht_val,
            .ovf_bloom = bloom,
            .ht_stat = stat,
            .y_out = yp.view,
        });
        _ = try nax_int8.moe_det_i32.encodeDet5FinalizeShared(ctx.dev, &ctx.pipelines, &enc, .{
            .y_acc = y_acc,
            .ht_key = ht_key,
            .ht_val = ht_val,
            .ovf_bloom = bloom,
            .ht_stat = stat,
            .shared = shared,
            .gate = gate,
            .y_out = ys.view,
        });
        enc.end();
        _ = try cb.commitAndWait();

        try checkGuardTail(yp);
        try checkGuardTail(ys);

        const got_key = ht_key.hostSlice(u32).?;
        const got_val = ht_val.hostSlice(i32).?;
        const got_bloom = bloom.hostSlice(u32).?;
        const got_stat = stat.hostSlice(u32).?[0];
        const got_yp = yp.view.hostSlice(u16).?;
        const got_ys = ys.view.hostSlice(u16).?;

        if (cnt_val > nax_int8.moe_det_i32.DET5_LOG_CAP) {
            try std.testing.expectEqual(@as(u32, 2), got_stat);
            for (got_yp) |v| try std.testing.expectEqual(@as(u16, 0x7fc0), v);
            for (got_ys) |v| try std.testing.expectEqual(@as(u16, 0x7fc0), v);
            continue;
        }

        const expected_stat: u32 = if (cnt_val == 0) 0 else 1;
        try std.testing.expectEqual(expected_stat, got_stat);

        @memset(exp_bloom, 0);
        @memset(exp_hi, 0);
        @memset(has_key, false);
        for (0..@as(usize, cnt_val)) |i| {
            const idx = ovf_idx_s[i];
            const hi = ovf_val_s[i];
            exp_hi[idx] += hi;
            has_key[idx] = true;
            const bbit: u32 = (idx >> 2) & bloom_mask;
            exp_bloom[bbit >> 5] |= (@as(u32, 1) << @intCast(bbit & 31));
        }
        try std.testing.expectEqualSlices(u32, exp_bloom, got_bloom);

        var expected_unique: usize = 0;
        for (0..mk) |idx| {
            if (!has_key[idx]) continue;
            expected_unique += 1;
            const key: u32 = @intCast(idx + 1);
            var slot: u32 = (key *% hash_mul) & ht_mask;
            var found = false;
            for (0..128) |_| {
                const cur = got_key[slot];
                if (cur == key) {
                    try std.testing.expectEqual(exp_hi[idx], got_val[slot]);
                    found = true;
                    break;
                }
                if (cur == 0) break;
                slot = (slot + 1) & ht_mask;
            }
            try std.testing.expect(found);
        }
        var nonzero_slots: usize = 0;
        for (got_key) |k| {
            if (k != 0) nonzero_slots += 1;
        }
        try std.testing.expectEqual(expected_unique, nonzero_slots);

        for (0..m) |row| {
            const g_f64: f64 = @floatCast(harness.bf16BitsToF32(gate_s[row]));
            const sg_f64: f64 = 1.0 / (1.0 + @exp(-g_f64));
            for (0..k_out) |col| {
                const off = row * k_out + col;
                var f_plain: f32 = @as(f32, @floatFromInt(y_acc_s[off])) * inv_q22;
                if (has_key[off]) {
                    f_plain = @mulAdd(f32, @floatFromInt(exp_hi[off]), 32.0, f_plain);
                }
                try std.testing.expectEqual(harness.f32ToBf16Bits(f_plain), got_yp[off]);

                const sh_f64: f64 = @floatCast(harness.bf16BitsToF32(shared_s[off]));
                const f_shared: f32 = @floatCast(sh_f64 * sg_f64 + @as(f64, f_plain));
                try std.testing.expect(bf16UlpDiff(harness.f32ToBf16Bits(f_shared), got_ys[off]) <= 1);
            }
        }
    }

    std.debug.print("[STAGING-PORTS] 10/10 generic DET5 hash_build (cnt=0,64,200000,overflow) + finalize_{{plain,shared}} vs CPU oracle: PASS\n", .{});
}
