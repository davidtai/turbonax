#if defined(__METAL_VERSION__) && !defined(QS__FC_PARAM_REF_PUSHED)
#define QS__FC_PARAM_REF_PUSHED 1
#pragma push_macro("QS_PARAM_REF")
#undef QS_PARAM_REF
#define QS_PARAM_REF(T) const thread T&
#endif

#ifndef TNX_SIGN_LUT_H
#define TNX_SIGN_LUT_H
constant uint32_t TNX_SIGN_BITS[512] = {
0x0223B88Bu,0xB345D63Du,0x714BA6E7u,0x58D4C22Fu,0x9496DB16u,0xE8EB43E4u,0x6EDC91BAu,0x68B4D767u,0xB7C0BBD1u,0x7BC502F1u,0x00AF1CE4u,0x7608539Bu,0x9871CD69u,0x1EEB53D8u,0x2A47363Bu,0x5A3C65E8u,0xE52D3222u,0x518DED68u,0xFF00AFB8u,0x8AD7897Du,0x814A9F04u,0x56BBA6CDu,0xA452943Eu,0xA74176B7u,0x7460592Fu,0x9821A7FEu,0x5B9A8CC8u,0xA6E19B0Bu,0x26C20B81u,0x5F74852Cu,0x34C7B8C0u,0xBAC4E425u,0xC64D06E6u,0x9EC1D159u,0x8695C01Eu,0x509881F9u,0xE7D1103Fu,0x3A9A07B3u,0x15761EE3u,0x31061D8Eu,0xE88DAE00u,0xB7333F1Fu,0x777C78B5u,0x3D4951C6u,0xD983E19Eu,0x574E894Cu,0x145ED575u,0xD4DE43F1u,0xA5FE70F9u,0xA6E164C6u,0x595C5C60u,0xD717A48Bu,0xFB8484F5u,0xB0335480u,0x87559864u,0x4C9BE7C5u,0x8A28F137u,0xA74D1E88u,0xA319EA39u,0x190BD0EAu,0xA8FE60A5u,0x1FC32580u,0xA1C9ED07u,0x1E79A7E3u,0x090553EEu,0x4477BDC3u,0xD363E33Fu,0x0739AEC5u,0x9BCD2298u,0x7DA01FBFu,0x059B10E5u,0x3B458DBFu,0x55CD63BEu,0xCF8520B0u,0x4BBD50A8u,0x44A2F1ABu,0x14557D71u,0xD25B0D1Bu,0xC35FBA0Eu,0xAFF0EC14u,0xC92D16DEu,0x065F662Fu,0x48CFF923u,0xCCFEC04Du,0x67A29D3Fu,0xCB123252u,0xA1F1309Bu,0x9D655BCAu,0xFEBE2F0Eu,0xA7CE524Cu,0xFC53FDD6u,0x14F7EB58u,0xF224EC05u,0xE68464BBu,0x1E71DC06u,0x3653C4CEu,0xE970B15Eu,0x342DC56Eu,0x519403B4u,0xE4857A92u,0x6F90CD42u,0x4422663Fu,0xD78B67C9u,0x08B1D0BFu,0x74B248C8u,0xA940173Du,0x7F77839Fu,0xDB3735FDu,0x5B198E36u,0x7F320268u,0x73C57B9Cu,0xAA40DAF2u,0x964675A7u,0xFC7CDD97u,0xF4B7636Du,0x8A7FAC8Du,0x1B37D418u,0x8EA1B0CAu,0x76CAE720u,0xA290965Au,0x661F1FE1u,0x29F030BDu,0xF9C508E8u,0xF24194C9u,0x85BD22DDu,0x22A6D7C2u,0xE3282858u,0xFE4451FAu,0xA3F8303Fu,0x8BA5E971u,0x38A73A91u,0xA3E91013u,0x9CCFBEC9u,0xEA5A4BA9u,0x6D5475ECu,0x985A240Du,0x1811FBBAu,0x3EA08A93u,0x1B917D47u,0x4A567E78u,0x0EB6A06Cu,0x77DF7662u,0x5924EE62u,0x2D99D78Du,0x92BEA232u,0x460472AFu,0x2ED57B39u,0x8E3F78BAu,0x91D2032Fu,0x60D473B6u,0x635B4841u,0xA0123E14u,0x88E2A0F8u,0xA9E6EFA3u,0x645B302Cu,0x54FF58D2u,0x005A6250u,0xE2CF9CD1u,0xFD582EE3u,0x413D5DEBu,0x38B468A7u,0xC161B48Bu,0x1D4FA1DDu,0xBEF2523Eu,0xEF888DEFu,0x49B6414Au,0xD37691CFu,0xDFB96946u,0x5085568Au,0x7FB1F89Fu,0x17871777u,0x8F3B41BDu,0x4F0662F2u,0x78697469u,0xACF9F7DFu,0xAC408CE0u,0x0D5A77A6u,0x00E67031u,0xD08D322Fu,0x67E54F05u,0x66CC0F3Fu,0x0A9548F1u,0xEDA640D4u,0xF9899E0Eu,0xEEE0B347u,0x1CABBEAEu,0x17AF59C2u,0xCA709D92u,0xC2389598u,0x2668DDF6u,0xE3673E3Fu,0x0D260DDEu,0x0DAFEFEBu,0x5D3E5308u,0xD81890DAu,0xB1808C43u,0x576A1620u,0x1EE8FBA4u,0x32C87668u,0xCAAAF535u,0x44466A53u,0xC166E714u,0xD372211Du,0x1A8FD2FFu,0x8E10A473u,0x5A6D0C39u,0x381DB687u,0xF0426C21u,0xE8C46EB0u,0xCA27E834u,0xC44815B6u,0xCDFDBE35u,0xD8E3FCB4u,0xE0DBE647u,0x0B52603Du,0xBF0379D7u,0x10984B81u,0xB4AF94EDu,0xFDB580B4u,0x22BD85F8u,0x4F563008u,0xF2AA116Cu,0x84DE2FA3u,0x93749A1Bu,0x6133F8C4u,0x376435FBu,0x8A00C4B2u,0x5F921A0Du,0x9C839907u,0xFCD4F7A7u,0xA7107C54u,0xE0943375u,0xC11ED819u,0xB8B77FECu,0x3721F92Du,0x0F02F6F8u,0xC575ECDBu,0x746F93B7u,0x9D16FA84u,0xF2B7A1D4u,0x1B3FC6E7u,0xB57CF32Du,0x96F4DF0Fu,0x950BA83Du,0xF8D5454Du,0x51A58779u,0x2A1D65A1u,0x063E5BDFu,0x320D3A03u,0x1A1857D6u,0x15D98C28u,0xC439DBE6u,0x0C53FC9Du,0x6DBEA0F4u,0xA838E96Au,0xC99486AAu,0xBB072F89u,0xB12093B9u,0xA8A6313Fu,0x93888664u,0x59EC3A6Bu,0xAF100F21u,0x9E2D286Du,0xE87DFBFBu,0x68E70603u,0xAD939F03u,0xABACE58Eu,0xF3E25D6Du,0x5EE2EF8Au,0x8B944760u,0x56E6487Cu,0x42538A50u,0x64AD1240u,0xFCC617E9u,0xE2A22898u,0x6B9FCEEFu,0x1A86425Eu,0x9B0AEFDEu,0x3AEEA7F8u,0x918EDFD4u,0x8C209199u,0x51190BB1u,0x5238E6F9u,0x47C0B025u,0x24D26064u,0x2AE94AADu,0xDB8183FAu,0x095CF83Au,0x9C150FA3u,0x04D25F12u,0x6071A407u,0x2BD85738u,0xB499C20Cu,0xD259F252u,0xF17CC5C0u,0xD760393Fu,0x04800A3Au,0xE86137F3u,0xA9B87346u,0x58142BA0u,0xA71BE0E8u,0x030465E8u,0xC1A42EBCu,0x7B3D50A0u,0xB94D48B8u,0xC1715CC6u,0x581C5D35u,0x9E8F8152u,0xC3B199F4u,0x0ABA5679u,0xF1D74C0Au,0x89DF8D1Bu,0x9554A82Au,0x4F06305Au,0xA46FE4DCu,0x3E09F931u,0x025BB127u,0x392113E2u,0x7FE562F8u,0x99F2881Du,0x7552E848u,0x24B763C1u,0x2AD2FAEEu,0x551B27DFu,0x8ECB06C8u,0x6DAFC2FCu,0x4E1E9B64u,0xD79FAFE8u,0xA392ABA8u,0xB78728ADu,0xF57E8727u,0x305762CBu,0x243C7B8Bu,0x28A4161Fu,0x7E2E2509u,0x4BC8F637u,0x273A2D99u,0x5B4A27DCu,0x569AD497u,0xB69F4642u,0xE476401Cu,0x8FA2FC0Du,0xB471734Au,0xBDBC5657u,0x6C55F0FAu,0xFC62D0FAu,0xF599C675u,0x9AF85E89u,0x5B50DE24u,0xB7F55197u,0xC5D380A0u,0x7E833A37u,0xCE632BABu,0xDB02828Fu,0x277C8089u,0xCDBE200Du,0x6483A717u,0xE43AC5DBu,0x41C584DDu,0x5AF2C5F3u,0xE05500FEu,0x3FF27E23u,0x351BACBBu,0xB9FE73E4u,0xA2A23B0Fu,0x37F1B543u,0x6CF60938u,0x25A6DDE7u,0x4CEAA9D7u,0xC9DA4919u,0xC597788Au,0x1DE32D6Fu,0x70F6B190u,0x5A68E0B4u,0xE8A6A164u,0xE5ECD177u,0x18220C99u,0x0E2075A6u,0x60EF5EC7u,0x4CA92130u,0x655AA0BFu,0x46BCDE91u,0xBC9AC63Bu,0x19016FDFu,0xD3B43B0Du,0xFCA2823Au,0xAF22D970u,0xB5E620D4u,0xF9AF1C5Cu,0xFE51C16Cu,0x9DA9E400u,0x0F96721Fu,0x2EE405FBu,0xB8FD5B1Fu,0xB7BED07Au,0x2E5E3D64u,0x6C94394Fu,0xD8F7B661u,0xFA17CB0Du,0xCC006C81u,0x9C7A5140u,0x1B9AD7B4u,0x88F0F05Eu,0x12179918u,0xE2F61227u,0x608E4FEDu,0x7ABCDF08u,0xDCEC1494u,0xA1D5AB18u,0xE0D6093Au,0x09822A16u,0x85EAA4C3u,0xE9E19DEFu,0x08C305DEu,0xE75C0DE3u,0xBAD6145Du,0xF7D58FBBu,0xDCC98E23u,0x422A4FC1u,0x49FE226Cu,0x1B3F5462u,0xB96E0520u,0x5C386C24u,0xFDAF0004u,0x2432D642u,0x4032FAC0u,0xB6964AE8u,0x5E025CD7u,0x56993A8Cu,0x8453B271u,0x5E01EFE4u,0xDEBA9337u,0xB89F909Cu,0xE9DFDE79u,0x069140EFu,0x9A169B75u,0xCC9C89ACu,0x4B0585EFu,0xB5326AE0u,0x433428F4u,0x83FEED6Du,0xD46081BBu,0x70B25116u,0xCE28A0ACu,0xDE10E353u,0x3A007B15u,0xA9FB47E0u,0xDD22480Au,0xDE8237FDu,0xE33E4162u,0x1591E984u,0x8B57E2AFu,0x9A537DBCu,0x39C2CB7Au,0x434DFBEBu,0xDB87A2D0u,0x2977FAFFu,0x7006606Eu,0x15002427u,0xCF65C082u,0xA13117FFu,0x4454AEE2u,0x208A4A51u,0xE545AE58u,0x2160EA96u,0x6297F7F8u,0xFCF3B448u,0x13D3CC35u,0xDDC921B0u,0xDBDD11A7u,0x6227BB8Au,0x571AF039u,0x8D4963A1u,0x0416952Bu,0xA02B5443u,0x7B0DECADu,0xD0524C02u,0xB671453Fu,0x69E9BAD4u,0xE1E757B7u,0x2C4FF33Eu,0x19FF8C9Fu,0x29C4BA15u,0x65DF4A24u,0x25EACA8Au,0x4E2C1E94u,0xC9F9C663u,0xCA17D351u,0x4F57495Eu,0x34990837u,0x7DF84983u,0x17E5BB35u,0xF24B63D3u,0xFC8AE67Du,0xC25A98E5u,0x32DD8DD7u,0x0BC7B1F8u,0xADD05ABAu,0x891049C6u,0xEA9C8F2Au,0xC5DB288Du,0x6DA34342u,0x300B6352u,0x0C29ED32u,0xA8A68DC8u,0x79EA99B5u,0xC89D1F30u,0xC461C85Du,0xD46DF2C1u,0xC4A7BE20u,0x1B8F4567u,0xA52091C7u
};

inline float tnx_splitmix_sign(size_t k_idx) {
  if (k_idx < 16384u) {
    return ((TNX_SIGN_BITS[k_idx >> 5] >> uint(k_idx & 31u)) & 1u) != 0u ? -1.0f : 1.0f;
  }
  ulong z = ulong(k_idx) + 0x9E3779B97F4A7C15ul;
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ul;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBul;
  z = z ^ (z >> 31);
  return (z & 1ul) == 0ul ? 1.0f : -1.0f;
}

inline uint tnx_sign_mask8_lut(size_t k_aligned8) {
  return (TNX_SIGN_BITS[k_aligned8 >> 5] >> uint(k_aligned8 & 31u)) & 0xFFu;
}

inline uint tnx_sign_mask8(size_t k_aligned8) {
  if (k_aligned8 + 8u <= 16384u) {
    return tnx_sign_mask8_lut(k_aligned8);
  }
  uint mask = 0u;
  for (uint r = 0u; r < 8u; ++r) {
    if (tnx_splitmix_sign(k_aligned8 + size_t(r)) < 0.0f) mask |= (1u << r);
  }
  return mask;
}

#define TNX_SPLITMIX_SIGN(k_idx_, out_sgn_) \
  do { (out_sgn_) = tnx_splitmix_sign(size_t(k_idx_)); } while (0)
#endif

// SPDX-License-Identifier: Apache-2.0
// Composable Apple Metal 4.0 Unified GDN Norm-Gate Core (`GdnNormGateUnifiedCore`) and Store Hooks.
//
// Single KGDAG core replacing 4 separate GDN norm-gate kernels (`GdnBf16NormGateCore`,
// `GdnNormGateRotCore`, `GdnNormGateQuantCore`, `GdnNormGateQuantGenericCore`) via
// `Binding::store_t`:
//   1. `GdnOutBf16Store` (oQ4e BF16 output):
//      - Exact 0-ULP vs `GdnBf16NormGateCore` / Stock MLX 0.33.0 `rms_norm(y, norm_w) * sigmoid(z)`
//        across all 65,536 BF16 bit patterns (including NaN -> `0x7FC0`, `|z| > 90` saturation,
//        GPU DAZ/FTZ on `0xC2AF..0xC2B1` -> `0.0`).
//      - Supports strided `z_buf` (`z_off`, `z_stride`, e.g. `z_off=8192, z_stride=12288` on joined
//        `gdn_qkvz`), eliminating 30x `stridedSliceCopyBf16` + 30 barriers/chunk on oQ4e prefill!
//      - Grid: `(ceilDiv(hv, 4), m_rows, 1)`, TG: `(32, 4, 1)` (4 heads/TG, 128 threads).
//   2. `GdnOutFwht256RotStore` (HINT8/HINT4L decode & verify rotated BF16):
//      - Exact 0-ULP vs `GdnNormGateRotCore` (`RMSNorm(128) * norm_w * sigmoid(z)` -> SplitMix64 ->
//        FWHT-256 -> `x_rot [M, HV*128] bf16`).
//      - Grid: `(hv / 2, m_rows, 1)`, TG: `(32, 1, 1)` (1 SG = 2 heads = 1 FWHT-256 block).
//   3. `GdnOutFwht256QuantI8Rps1Store` / `GdnOutFwht256QuantI8Rps4Store` (HINT8/HINT4L prefill +
//      generic runtime-shape FWHT-256 + B256F INT8 quant):
//      - Exact 0-ULP vs `GdnNormGateQuantCore` (with next-row prefetch overlapping DRAM fetch with
//        FWHT shuffles) and `GdnNormGateQuantGenericCore` on all finite inputs, while propagating
//        non-finite inputs cleanly via `qs_nonfinite.h` (zero raw `max`/`clamp`/`simd_max` calls).
//      - Grid: `(hv / 2, ceilDiv(m_rows, 8 * RowsPerSg), 1)`, TG: `(256, 1, 1)` (8 SGs/TG).
//
// Zero threadgroup memory (`smem_bytes() == 0`), zero barriers, zero private stack allocas,
// zero runtime `sdiv`/`srem`. All static model dims/strides/offsets/eps specialize cleanly via
// Metal function constants (`@import("fc_pipeline")`); `m_rows` is always runtime.

#ifndef QS_GDN_NORM_GATE_UNIFIED_CORE_QKH_HPP
#define QS_GDN_NORM_GATE_UNIFIED_CORE_QKH_HPP

// SPDX-License-Identifier: Apache-2.0 AND MIT
// Portions adapted from Apple MLX quantized.h, Copyright © 2023-2026 Apple Inc.
// (MIT License, see LICENSE-MIT).
//
// Unified Zero-Overhead Quant Decoder & Output Epilogue Hooks (`groups/quant/`).
//
// Epic `quicksilver-ai/qwen4#208` Slice 1: Single-owner stateless tag structs in `namespace qs_hooks`
// shared across Qwen4 unified block cores (`hc`, `gdn`, `qsa`, `moe`):
//   - Compile-time Reduction Order Contract (Rule 1 as code):
//       * `QsReductionOrder` + `QsAssertRowInvariantOrder<kM1Order, kMultiRowOrder>`
//         + `QS_ASSERT_ROW_INVARIANT_ORDER(M1Decoder, MultiRowDecoder)`
//   - Weight Decoder Primitives:
//       * `Hint8RowDecoder<kGroupSize, kBlockMajorScale>` (`decode_u4_to_f4`)
//   - Output Epilogue Hooks (`OutEpilogueHook`):
//       * `Bf16IdentityEpilogue`
//       * `Fwht256RotEpilogue` (`apply_and_store8_lut`, SplitMix64 LUT + FWHT-256 -> BF16, `M = 1..16`)
//
// Static invariants:
//   - Strictly zero stack allocas by default, zero runtime `sdiv`/`srem`, zero LLVM fast-FP flags,
//     zero `qs_nonfinite_lint` hits, zero outlined calls, zero compiler warnings.
//   - Per-kernel decode/verify tile max is `QS_QUANT_MAX_DECODE_VERIFY_M = 8u` for GDN/QSA/HC;
//     outer dispatchers and MoE Form-1/Form-2 serve `M = 1..16`.

#ifndef QS_QUANT_DECODER_HOOKS_QKH_HPP
#define QS_QUANT_DECODER_HOOKS_QKH_HPP

// SPDX-License-Identifier: Apache-2.0
// Single-owner Apple Metal 4.0 Radix-2 FWHT Butterfly & Symmetric Int8 Quant Helpers.
//
// Shared across `groups/nax_int8/` (`Fwht256RowCore`, `Hint8FusedRotGemvCore`) and `groups/quant/`.
// Supports `H in {32, 64, 128, 256}` with `RR = H / 32` scalar SSA registers (zero stack allocas):
//   - `qs_fwht::butterfly_unscaled<RR, kFixedH>`: 3 local + 5 shuffle stages.
//   - `qs_fwht::apply_sign_mask8` / `apply_sign_mask2`: sign-bit flips.
//   - `qs_fwht::scale_vec8` / `scale_vec2`: 1/sqrt(H) scaling loop (single owner).
//   - `qs_fwht::absmax8_bits`: lane max-abs reduction on the bits, keeps NaN and Inf (single owner).
//   - `qs_fwht::compute_quant_scale`: symmetric `sv = max(a/127, floor)` + `inv`.
//   - `qs_fwht::pack_q8_elem` / `pack_q8_u2`: symmetric `[-127, 127]` `rint` + `clamp`.
//
// Zero threadgroup memory, zero barriers, zero stack allocas.

#ifndef QS_QUANT_FWHT_BUTTERFLY_QKH_HPP
#define QS_QUANT_FWHT_BUTTERFLY_QKH_HPP

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
#include <metal_stdlib>

namespace qs_fwht {

QS_DEVICE QS_FORCEINLINE void apply_sign_mask2(
    uint mask2,
    thread float& v0,
    thread float& v1
) {
    v0 = as_type<float>(as_type<uint>(v0) ^ ((mask2 & 1u) << 31u));
    v1 = as_type<float>(as_type<uint>(v1) ^ (((mask2 >> 1u) & 1u) << 31u));
}

/// Negates the values whose bit is set in `mask8`. A select per value: an XOR of the shifted mask bits gives the same
/// result with 23 integer operations, which made the served 8-row quantizer 5 to 7 % slower.
QS_DEVICE QS_FORCEINLINE void apply_sign_mask8(
    uint mask8,
    thread float& v0,
    thread float& v1,
    thread float& v2,
    thread float& v3,
    thread float& v4,
    thread float& v5,
    thread float& v6,
    thread float& v7
) {
    if (mask8 & 1u) v0 = -v0;
    if (mask8 & 2u) v1 = -v1;
    if (mask8 & 4u) v2 = -v2;
    if (mask8 & 8u) v3 = -v3;
    if (mask8 & 16u) v4 = -v4;
    if (mask8 & 32u) v5 = -v5;
    if (mask8 & 64u) v6 = -v6;
    if (mask8 & 128u) v7 = -v7;
}

/// Single-owner radix-2 FWHT butterfly (`H in {32, 64, 128, 256}`, `RR = H / 32`, zero allocas).
template <int RR, int kFixedH = 0>
static QS_DEVICE QS_FORCEINLINE void butterfly_unscaled(
    thread float& v0,
    thread float& v1,
    thread float& v2,
    thread float& v3,
    thread float& v4,
    thread float& v5,
    thread float& v6,
    thread float& v7,
    qs_u32 lane,
    int h_val = kFixedH
) {
    static_assert(RR == 1 || RR == 2 || RR == 4 || RR == 8, "RR must be 1, 2, 4, or 8");
    const int H = (kFixedH > 0) ? kFixedH : h_val;

    // Local butterfly stages (bit = 1, 2, 4)
    if constexpr (RR >= 2) {
        if ((kFixedH >= 2) || (1 < H)) {
            const float t0 = v0 + v1; const float t1 = v0 - v1;
            v0 = t0; v1 = t1;
            if constexpr (RR >= 4) {
                const float t2 = v2 + v3; const float t3 = v2 - v3;
                v2 = t2; v3 = t3;
            }
            if constexpr (RR == 8) {
                const float t4 = v4 + v5; const float t5 = v4 - v5;
                const float t6 = v6 + v7; const float t7 = v6 - v7;
                v4 = t4; v5 = t5; v6 = t6; v7 = t7;
            }
        }
    }
    if constexpr (RR >= 4) {
        if ((kFixedH >= 4) || (2 < H)) {
            const float t0 = v0 + v2; const float t2 = v0 - v2;
            const float t1 = v1 + v3; const float t3 = v1 - v3;
            v0 = t0; v1 = t1; v2 = t2; v3 = t3;
            if constexpr (RR == 8) {
                const float t4 = v4 + v6; const float t6 = v4 - v6;
                const float t5 = v5 + v7; const float t7 = v5 - v7;
                v4 = t4; v5 = t5; v6 = t6; v7 = t7;
            }
        }
    }
    if constexpr (RR == 8) {
        if ((kFixedH >= 8) || (4 < H)) {
            const float t0 = v0 + v4; const float t4 = v0 - v4;
            const float t1 = v1 + v5; const float t5 = v1 - v5;
            const float t2 = v2 + v6; const float t6 = v2 - v6;
            const float t3 = v3 + v7; const float t7 = v3 - v7;
            v0 = t0; v1 = t1; v2 = t2; v3 = t3;
            v4 = t4; v5 = t5; v6 = t6; v7 = t7;
        }
    }

    // 5 simdgroup shuffle stages (lb = 1, 2, 4, 8, 16; stride = RR * lb)
    auto shuf = [&](ushort lb) __attribute__((always_inline)) {
        const bool hi = (lane & (qs_u32)lb) != 0u;
        { const float o0 = metal::simd_shuffle_xor(v0, lb); v0 = hi ? (o0 - v0) : (v0 + o0); }
        if constexpr (RR >= 2) { const float o1 = metal::simd_shuffle_xor(v1, lb); v1 = hi ? (o1 - v1) : (v1 + o1); }
        if constexpr (RR >= 4) {
            { const float o2 = metal::simd_shuffle_xor(v2, lb); v2 = hi ? (o2 - v2) : (v2 + o2); }
            { const float o3 = metal::simd_shuffle_xor(v3, lb); v3 = hi ? (o3 - v3) : (v3 + o3); }
        }
        if constexpr (RR == 8) {
            { const float o4 = metal::simd_shuffle_xor(v4, lb); v4 = hi ? (o4 - v4) : (v4 + o4); }
            { const float o5 = metal::simd_shuffle_xor(v5, lb); v5 = hi ? (o5 - v5) : (v5 + o5); }
            { const float o6 = metal::simd_shuffle_xor(v6, lb); v6 = hi ? (o6 - v6) : (v6 + o6); }
            { const float o7 = metal::simd_shuffle_xor(v7, lb); v7 = hi ? (o7 - v7) : (v7 + o7); }
        }
    };
    if ((kFixedH >= RR * 2)  || (RR * 1  < H)) shuf(1u);
    if ((kFixedH >= RR * 4)  || (RR * 2  < H)) shuf(2u);
    if ((kFixedH >= RR * 8)  || (RR * 4  < H)) shuf(4u);
    if ((kFixedH >= RR * 16) || (RR * 8  < H)) shuf(8u);
    if ((kFixedH >= RR * 32) || (RR * 16 < H)) shuf(16u);
}

template <int kFixedH>
QS_DEVICE QS_FORCEINLINE void butterfly_unscaled_r2(
    thread float& v0,
    thread float& v1,
    qs_u32 lane
) {
    float d = 0.0f;
    butterfly_unscaled<2, kFixedH>(v0, v1, d, d, d, d, d, d, lane);
}

QS_DEVICE QS_FORCEINLINE void scale_vec2(
    thread float& v0,
    thread float& v1,
    float s
) {
    v0 *= s;
    v1 *= s;
}

QS_DEVICE QS_FORCEINLINE void scale_vec8(
    thread float& v0,
    thread float& v1,
    thread float& v2,
    thread float& v3,
    thread float& v4,
    thread float& v5,
    thread float& v6,
    thread float& v7,
    float s
) {
    v0 *= s;
    v1 *= s;
    v2 *= s;
    v3 *= s;
    v4 *= s;
    v5 *= s;
    v6 *= s;
    v7 *= s;
}

/// Bits of `max |v|` over the lane's 8 values (`qs_nonfinite.h`): a NaN or an Inf in any of them wins.
/// `kRotated`: the values come out of the Hadamard rotation, which adds and subtracts every value of the block. One
/// NaN there makes all of them NaN, so the float max has nothing finite to prefer; it must not start at 0. An Inf
/// leaves only Inf and NaN. The float max takes `|v|` for free, the uint max needs a mask for each value.
template <bool kRotated>
QS_DEVICE QS_FORCEINLINE uint absmax8_bits(
    float v0, float v1, float v2, float v3,
    float v4, float v5, float v6, float v7
) {
    if constexpr (kRotated) {
        float f = metal::max(metal::abs(v0), metal::abs(v1));
        f = metal::max(f, metal::abs(v2));
        f = metal::max(f, metal::abs(v3));
        f = metal::max(f, metal::abs(v4));
        f = metal::max(f, metal::abs(v5));
        f = metal::max(f, metal::abs(v6));
        f = metal::max(f, metal::abs(v7));
        return as_type<uint>(f);
    }
    uint t = qs_abs_bits_f32(v0);
    t = qs_absmax_bits_f32(t, v1);
    t = qs_absmax_bits_f32(t, v2);
    t = qs_absmax_bits_f32(t, v3);
    t = qs_absmax_bits_f32(t, v4);
    t = qs_absmax_bits_f32(t, v5);
    t = qs_absmax_bits_f32(t, v6);
    t = qs_absmax_bits_f32(t, v7);
    return t;
}

struct ScaleInv {
    float sv;
    float inv;
};

/// Single-owner symmetric int8 scale + inverse (`sv = max(a / 127, floor_s)`, `inv = num / sv`).
/// A NaN or Inf in `a` stays in `sv`; the floor must be a positive normal number.
/// When `kRecipMul == true` and `num` is an exact power of 2 (e.g. `1/sqrt(256) = 0.0625f`),
/// computes `precise::divide(1.0f, sv) * num` (bit-identical for all `sv >= 1e-20f`, avoiding a
/// general software FP division in favor of reciprocal + power-of-2 exponent adjust).
template <bool kRecipMul = false>
QS_DEVICE QS_FORCEINLINE ScaleInv compute_quant_scale(float a, float floor_s, float num) {
    ScaleInv out;
    out.sv = qs_floor_scale_f32(metal::precise::divide(a, 127.0f), floor_s);
    if constexpr (kRecipMul) {
        const float r = metal::precise::divide(1.0f, out.sv);
        out.inv = (num == 1.0f) ? r : (r * num);
    } else {
        out.inv = metal::precise::divide(num, out.sv);
    }
    return out;
}

/// Single-owner scalar symmetric `[-127, 127]` `rint` + `clamp` to `int8_t`.
QS_DEVICE QS_FORCEINLINE char pack_q8_elem(float v, float inv) {
    return char(metal::clamp(metal::rint(v * inv), -127.0f, 127.0f));
}

/// Pack 8 floats quantized by `inv` into `uint2` (`char4, char4`, symmetric `[-127, 127]`).
QS_DEVICE QS_FORCEINLINE uint2 pack_q8_u2(
    float inv,
    float v0, float v1, float v2, float v3,
    float v4, float v5, float v6, float v7
) {
    const char4 q0(
        pack_q8_elem(v0, inv),
        pack_q8_elem(v1, inv),
        pack_q8_elem(v2, inv),
        pack_q8_elem(v3, inv)
    );
    const char4 q1(
        pack_q8_elem(v4, inv),
        pack_q8_elem(v5, inv),
        pack_q8_elem(v6, inv),
        pack_q8_elem(v7, inv)
    );
    return uint2(as_type<uint>(q0), as_type<uint>(q1));
}

} // namespace qs_fwht

#endif // defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
#endif // QS_QUANT_FWHT_BUTTERFLY_QKH_HPP



#if !defined(QS_KERNEL_H) && !defined(QS_HINT4_LUT_G16_DEFINED)
#error "quant_decoder_hooks.qkh.hpp requires qs_kernel.h (single owner of qs_hint4_lut_g16 and qs_nonfinite.h)"
#endif

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
#include <metal_stdlib>
#include <metal_simdgroup>
#endif

// Per-kernel decode / speculative-verify tile cap for GDN/QSA/HC (`M = 1..8`; outer dispatchers
// and MoE Form-1/Form-2 serve `M = 1..16`).
#ifndef QS_QUANT_MAX_DECODE_VERIFY_M
#define QS_QUANT_MAX_DECODE_VERIFY_M 8u
#endif

namespace qs_hooks {

// ── Compile-time Reduction Order Contract (Rule 1 as code, #84/#204) ─────────

enum class QsReductionOrder : qs_u32 {
    /// 16 lanes/row, sequential `blk = 0..NB-1` `fma(dot16, ws, acc)` + `xor(1, 2, 4, 8)` sum.
    kHint8B256Lane16F32 = 0u,
    /// 32 lanes/row, `blk4/chunk32` `fma(d0 + d1, ws, acc)` + `simd_sum`.
    kHint4lG16B256F32   = 1u,
    /// 32 lanes/row, `BLOCK=256` (`VPT=8, GS=64`), sequential `scale * wdot + sum * bias` + `simd_sum`.
    kAffineG64Quad32    = 2u,
    /// 32 lanes/row, `BLOCK=256` (`VPT=8, GS=128`), sequential `scale * wdot + sum * bias` + `simd_sum`.
    kAffineG128Quad32   = 3u,
    /// 8 lanes/row, sequential `blk = 0..NB-1` `fma(d0 + d1, ws, acc)` + `xor(1, 2, 4)` sum (HINT8 MoE).
    kHint8B256Lane8F32  = 4u,
    /// 32 lanes/row, `half_sg/sub` block-256 INT8 `fma(dot16, ws, acc)` + `simd_sum` (HINT4L shared MoE).
    kHint4lSharedI8SimdSum = 5u,
    /// 32 lanes/row, 4 contiguous elements/lane (`float4`) summed `x, y, z, w` + `simd_sum` (GDN recurrence).
    kGdn32LaneFloat4SimdSum = 6u,
    /// 32 lanes/row, 4-way FMA split-KV merge / per-SG gate + epilogue reduction (QSA MergeGate / GateEpi).
    kQsaMergeGateSimd32 = 7u,
    /// 32 lanes/row, ascending-key cooperative online-softmax recurrence (QSA DenseVerifyCoop).
    kQsaDenseVerifyCoopAsc = 8u,
    /// 32 lanes/row, block-256 FWHT+RMSNorm + HINT8/HINT4L dot + `simd_sum` (HC L1 HINT8/HINT4L).
    kHcHintL1B256Simd32 = 9u,
    /// 32 lanes/row, G64 affine Q8 dot + `simd_sum` (HC L1 oQ4e).
    kHcAffineL1G64Simd32 = 10u,
    /// 32 lanes/row, `u2v` register-shuffle `xor(1, 2)` / `xor(4, 8)` reduction (HC L2 HINT8/HINT4L).
    kHcHintL2U2vXor12Xor48 = 11u,
    /// 32 lanes/row, `u2v` left-to-right sequential `c = 0..31` + `xor(4, 8)` reduction (HC L2 oQ4e).
    kHcAffineL2U2vSeq32Xor48 = 12u,
};

/// Compile-time guard enforcing identical reduction order between `M=1` decode and multi-row
/// speculative-verify instantiations of any core.
template <QsReductionOrder kM1Order, QsReductionOrder kMultiRowOrder>
struct QsAssertRowInvariantOrder {
    static_assert(
        kM1Order == kMultiRowOrder,
        "Row invariance violation (#84/#204): M=1 and multi-row verify paths must share identical kReductionOrder"
    );
    QS_STATIC_CONSTEXPR bool value = true;
};

#define QS_ASSERT_ROW_INVARIANT_ORDER(M1Decoder, MultiRowDecoder) \
    static_assert( \
        ::qs_hooks::QsAssertRowInvariantOrder< \
            M1Decoder::kReductionOrder, \
            MultiRowDecoder::kReductionOrder \
        >::value, \
        "Row invariance violation (#84/#204): M=1 and multi-row verify paths must share identical kReductionOrder" \
    )

// =============================================================================
// 1. Weight Decoder Primitive
// =============================================================================

/// HINT8 row decoder (`w_q [N, K] i8` unpacked via `decode_u4_to_f4`).
template <int kGroupSizeVal = 256, bool kBlockMajorScaleVal = true>
struct Hint8RowDecoder {
    static_assert(
        kGroupSizeVal == 32 || kGroupSizeVal == 64 || kGroupSizeVal == 128 || kGroupSizeVal == 256,
        "Hint8RowDecoder requires kGroupSize in {32, 64, 128, 256}"
    );

    QS_STATIC_CONSTEXPR QsReductionOrder kReductionOrder = QsReductionOrder::kHint8B256Lane16F32;

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    static QS_DEVICE QS_FORCEINLINE void decode_u4_to_f4(
        uint4 wq,
        thread float4& w0,
        thread float4& w1,
        thread float4& w2,
        thread float4& w3
    ) {
        w0 = float4(as_type<char4>(wq.x));
        w1 = float4(as_type<char4>(wq.y));
        w2 = float4(as_type<char4>(wq.z));
        w3 = float4(as_type<char4>(wq.w));
    }
#endif
};

using Hint8B256RowDecoder = Hint8RowDecoder<256, true>;

// =============================================================================
// 2. Output Epilogue Hooks (`OutEpilogueHook`)
// =============================================================================

/// Direct BF16 identity store (`bfloat(v)`), used by affine / oQ4e BF16 blocks.
struct Bf16IdentityEpilogue {
    QS_STATIC_CONSTEXPR bool kNeedsRot = false;
    QS_STATIC_CONSTEXPR bool kEmitsScales = false;
    QS_STATIC_CONSTEXPR bool kIsF32Out = false;
    QS_STATIC_CONSTEXPR qs_u32 kFwhtBlock = 0u;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(float v, QS_CONST_REF(CtxT) ctx) {
        const qs_bf16 out = qs_f32_to_bf16_rne(v);
        ctx.qs__op_y_out[ctx.col_idx] = out;
        return out;
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    typedef bfloat OutElemT;

    static QS_DEVICE QS_FORCEINLINE void store8(
        device bfloat* dst,
        float v0, float v1, float v2, float v3,
        float v4, float v5, float v6, float v7
    ) {
        const metal::vec<bfloat, 4> r0 = metal::vec<bfloat, 4>(bfloat(v0), bfloat(v1), bfloat(v2), bfloat(v3));
        const metal::vec<bfloat, 4> r1 = metal::vec<bfloat, 4>(bfloat(v4), bfloat(v5), bfloat(v6), bfloat(v7));
        *reinterpret_cast<device uint4*>(dst) = uint4(as_type<uint2>(r0), as_type<uint2>(r1));
    }
#endif
};

/// Fused SplitMix64 LUT sign-flip + 256-point FWHT butterfly (`* 0.0625f`) -> BF16 store.
/// Used by HINT8/HINT4L decode & verify (`M = 1..16`) block epilogues (`HC`, `GDN`, `QSA`, `MoE`).
/// Directly reuses `groups/quant/kernels/fwht_butterfly.qkh.hpp`.
struct Fwht256RotEpilogue {
    QS_STATIC_CONSTEXPR bool kNeedsRot = true;
    QS_STATIC_CONSTEXPR bool kEmitsScales = false;
    QS_STATIC_CONSTEXPR bool kIsF32Out = false;
    QS_STATIC_CONSTEXPR qs_u32 kFwhtBlock = 256u;
    QS_STATIC_CONSTEXPR float kInvSqrtH = 0.0625f;

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400 && defined(TNX_SIGN_LUT_H)
    typedef bfloat OutElemT;

    /// Contract-bounded `col_off <= 16384` LUT path (S20: avoids inlining the 64-bit SplitMix64 fallback).
    static QS_DEVICE QS_FORCEINLINE void apply_and_store8_lut(
        device bfloat* dst,
        size_t row_off,
        qs_u32 col_off,
        qs_u32 lane,
        float v0, float v1, float v2, float v3,
        float v4, float v5, float v6, float v7
    ) {
        const uint mask8 = tnx_sign_mask8_lut((size_t)col_off);
        ::qs_fwht::apply_sign_mask8(mask8, v0, v1, v2, v3, v4, v5, v6, v7);
        ::qs_fwht::butterfly_unscaled<8, 256>(v0, v1, v2, v3, v4, v5, v6, v7, lane);
        ::qs_fwht::scale_vec8(v0, v1, v2, v3, v4, v5, v6, v7, as_type<float>(0x3D800000u));
        Bf16IdentityEpilogue::store8(dst + row_off + (size_t)col_off, v0, v1, v2, v3, v4, v5, v6, v7);
    }
#endif
};

} // namespace qs_hooks

#endif // QS_QUANT_DECODER_HOOKS_QKH_HPP



#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
#include <metal_stdlib>
#endif

#if !defined(TNX_GDN_DV) || !defined(TNX_GDN_FWHT_BLOCK)
#error "TNX_GDN_{DV,FWHT_BLOCK} must be defined by turbonax-fusion-gen from groups/gdn/src/graphs.zig"
#endif

static_assert(TNX_GDN_DV == 128 && TNX_GDN_FWHT_BLOCK == 256,
              "GdnNormGateUnifiedCore requires TNX_GDN_DV == 128 and TNX_GDN_FWHT_BLOCK == 256");

namespace qs_hooks {

struct GdnNormGateUnifiedLoader {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) {
        return qs_bf16_to_f32(ctx.qs__op_y_in[(size_t)ctx.row_idx * 128u + (size_t)ctx.col_idx]);
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE float loadYScalar(QS_CONST_REF(Bindings) b, size_t off) {
        return float(reinterpret_cast<const device bfloat*>(b.qs__op_y_in)[off]);
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE bfloat loadZScalar(QS_CONST_REF(Bindings) b, size_t off) {
        return reinterpret_cast<const device bfloat*>(b.qs__op_z_buf)[off];
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE bfloat loadNormWScalar(QS_CONST_REF(Bindings) b, uint d) {
        return reinterpret_cast<const device bfloat*>(b.qs__op_norm_w)[d];
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE metal::vec<bfloat, 4> loadY4(QS_CONST_REF(Bindings) b, size_t off) {
        return *reinterpret_cast<const device metal::vec<bfloat, 4>*>(
            reinterpret_cast<const device bfloat*>(b.qs__op_y_in) + off);
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE metal::vec<bfloat, 4> loadZ4(QS_CONST_REF(Bindings) b, size_t off) {
        return *reinterpret_cast<const device metal::vec<bfloat, 4>*>(
            reinterpret_cast<const device bfloat*>(b.qs__op_z_buf) + off);
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE metal::vec<bfloat, 4> loadNormW4(QS_CONST_REF(Bindings) b, uint d) {
        return *reinterpret_cast<const device metal::vec<bfloat, 4>*>(
            reinterpret_cast<const device bfloat*>(b.qs__op_norm_w) + size_t(d));
    }

    typedef uint4 qs_u4_a8 __attribute__((aligned(8)));

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void loadNormW8(
        QS_CONST_REF(Bindings) b,
        uint d_base,
        thread metal::vec<bfloat, 4>& nw0,
        thread metal::vec<bfloat, 4>& nw1
    ) {
        const device bfloat* norm_w = reinterpret_cast<const device bfloat*>(b.qs__op_norm_w);
        const uint4 nwu = *reinterpret_cast<const device qs_u4_a8*>(norm_w + d_base);
        nw0 = as_type<metal::vec<bfloat, 4>>(nwu.xy);
        nw1 = as_type<metal::vec<bfloat, 4>>(nwu.zw);
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void loadYZ8(
        QS_CONST_REF(Bindings) b,
        uint row,
        uint hv,
        uint h,
        uint z_off_base,
        uint z_stride,
        uint d_base,
        thread metal::vec<bfloat, 4>& y0,
        thread metal::vec<bfloat, 4>& y1,
        thread metal::vec<bfloat, 4>& z0,
        thread metal::vec<bfloat, 4>& z1
    ) {
        const device bfloat* y = reinterpret_cast<const device bfloat*>(b.qs__op_y_in);
        const device bfloat* z_buf = reinterpret_cast<const device bfloat*>(b.qs__op_z_buf);
        const size_t y_off = ((size_t(row) * size_t(hv) + size_t(h)) << 7u) + size_t(d_base);
        size_t z_off = y_off;
        if (z_off_base != 0u || z_stride != (hv << 7u)) {
            z_off = size_t(row) * size_t(z_stride) + size_t(z_off_base) + (size_t(h) << 7u) + size_t(d_base);
        }
        const uint4 yu = *reinterpret_cast<const device qs_u4_a8*>(y + y_off);
        y0 = as_type<metal::vec<bfloat, 4>>(yu.xy);
        y1 = as_type<metal::vec<bfloat, 4>>(yu.zw);
        const uint4 zu = *reinterpret_cast<const device qs_u4_a8*>(z_buf + z_off);
        z0 = as_type<metal::vec<bfloat, 4>>(zu.xy);
        z1 = as_type<metal::vec<bfloat, 4>>(zu.zw);
    }
#endif
};

// Mode 0: Direct BF16 gated output (oQ4e prefill & decode/verify; 0-ULP vs GdnBf16NormGateCore).
// Directly reuses Slice 1's single-owner `Bf16IdentityEpilogue`.
struct GdnOutBf16Store {
    typedef Bf16IdentityEpilogue Epilogue;
    QS_STATIC_CONSTEXPR int kMode = 0;
    QS_STATIC_CONSTEXPR int kRowsPerSg = 1;
    QS_STATIC_CONSTEXPR bool kUseFastRsqrtExp = false;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(float v, QS_CONST_REF(CtxT) ctx) {
        return Epilogue::apply(v, ctx);
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void storeYScalar(QS_CONST_REF(Bindings) b, size_t off, bfloat v) {
        reinterpret_cast<device bfloat*>(b.qs__op_y_out)[off] = v;
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void storeY4(
        QS_CONST_REF(Bindings) b,
        size_t off,
        metal::vec<bfloat, 4> v
    ) {
        *reinterpret_cast<device metal::vec<bfloat, 4>*>(
            reinterpret_cast<device bfloat*>(b.qs__op_y_out) + off) = v;
    }
#endif
};

// Mode 1: FWHT-256 rotated BF16 output (HINT8/HINT4L decode & verify; 0-ULP vs GdnNormGateRotCore).
// Directly reuses Slice 1's single-owner `Bf16IdentityEpilogue::store8` (16-byte `uint4` store).
struct GdnOutFwht256RotStore {
    typedef Fwht256RotEpilogue Epilogue;
    QS_STATIC_CONSTEXPR int kMode = 1;
    QS_STATIC_CONSTEXPR int kRowsPerSg = 1;
    QS_STATIC_CONSTEXPR bool kUseFastRsqrtExp = false;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(float v, QS_CONST_REF(CtxT) ctx) {
        const qs_bf16 out = qs_f32_to_bf16_rne(v);
        ctx.qs__op_x_rot[(size_t)ctx.row_idx * 128u + (size_t)ctx.col_idx] = out;
        return out;
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void storeFwhtOut8(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        uint m,
        uint m_rows,
        uint blk,
        uint hv,
        uint col_off,
        uint lane,
        float v0,
        float v1,
        float v2,
        float v3,
        float v4,
        float v5,
        float v6,
        float v7
    ) {
        (void)p;
        (void)m_rows;
        (void)blk;
        (void)lane;
        device bfloat* x_rot = reinterpret_cast<device bfloat*>(b.qs__op_x_rot);
        const size_t out_off = (size_t(m) * size_t(hv) << 7u) + size_t(col_off);
        Bf16IdentityEpilogue::store8(x_rot + out_off, v0, v1, v2, v3, v4, v5, v6, v7);
    }
#endif
};

// Mode 2: FWHT-256 + B256F symmetric INT8 quant output (HINT8/HINT4L prefill & generic;
// 0-ULP vs GdnNormGateQuantCore & GdnNormGateQuantGenericCore on all finite inputs,
// branchless NaN-propagating max-abs via `absmax8_bits<true>` + `qs_simd_absmax_f32` + `qs_floor_scale_f32`, 0 `nonfinite_lint` hits).
template <int RowsPerSg>
struct GdnOutFwht256QuantI8StoreImpl {
    static_assert(RowsPerSg >= 1 && RowsPerSg <= 8, "GdnOutFwht256QuantI8Store requires RowsPerSg in [1, 8]");
    QS_STATIC_CONSTEXPR int kMode = 2;
    QS_STATIC_CONSTEXPR int kRowsPerSg = RowsPerSg;
    QS_STATIC_CONSTEXPR bool kUseFastRsqrtExp = true;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_i8 apply(float v, QS_CONST_REF(CtxT) ctx) {
        const float r = (v >= 0.0f) ? (float)(int)(v + 0.5f) : (float)(int)(v - 0.5f);
        const float c = (r < -127.0f) ? -127.0f : ((r > 127.0f) ? 127.0f : r);
        const qs_i8 q = (qs_i8)(int)c;
        ctx.qs__op_xq[(size_t)ctx.row_idx * 128u + (size_t)ctx.col_idx] = q;
        return q;
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void storeFwhtOut8(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        uint m,
        uint m_rows,
        uint blk,
        uint hv,
        uint col_off,
        uint lane,
        float v0,
        float v1,
        float v2,
        float v3,
        float v4,
        float v5,
        float v6,
        float v7
    ) {
        // Rotated float max (`::qs_fwht::absmax8_bits<true>`): FWHT-256 adds and subtracts every
        // element in the block, so any NaN makes every element NaN (and any Inf leaves only
        // Inf/NaN), letting FP32 max take `|v|` for free while `qs_simd_absmax_f32` +
        // `qs_floor_scale_f32` preserve NaN and `+Inf` on the bits with 0 branches and 0 lint hits.
        const uint lane_bits = ::qs_fwht::absmax8_bits<true>(v0, v1, v2, v3, v4, v5, v6, v7);
        const float amax = qs_simd_absmax_f32(lane_bits);

        const float floor_s = as_type<float>(p.qs__op_floor_s_bits);
        const float raw_sv = metal::precise::divide(amax, 127.0f);
        const float sv = qs_floor_scale_f32(raw_sv, floor_s);
        const float inv = metal::precise::divide(1.0f, sv);

        device int8_t* xq = reinterpret_cast<device int8_t*>(b.qs__op_xq);
        device float* xs = reinterpret_cast<device float*>(b.qs__op_xs);
        const size_t out_off = (size_t(m) * size_t(hv) << 7u) + size_t(col_off);
        *reinterpret_cast<device uint2*>(xq + out_off) =
            ::qs_fwht::pack_q8_u2(inv, v0, v1, v2, v3, v4, v5, v6, v7);
        if (lane == 0u) {
            xs[size_t(blk) * size_t(m_rows) + size_t(m)] = sv;
        }
    }
#endif
};

struct GdnOutFwht256QuantI8Rps1Store {
    typedef GdnOutFwht256QuantI8StoreImpl<1> Impl;
    QS_STATIC_CONSTEXPR int kMode = Impl::kMode;
    QS_STATIC_CONSTEXPR int kRowsPerSg = Impl::kRowsPerSg;
    QS_STATIC_CONSTEXPR bool kUseFastRsqrtExp = Impl::kUseFastRsqrtExp;
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_i8 apply(float v, QS_CONST_REF(CtxT) ctx) { return Impl::apply(v, ctx); }
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void storeFwhtOut8(
        QS_CONST_REF(Bindings) b, QS_PARAM_REF(Params) p,
        uint m, uint m_rows, uint blk, uint hv, uint col_off, uint lane,
        float v0, float v1, float v2, float v3, float v4, float v5, float v6, float v7
    ) {
        Impl::storeFwhtOut8(b, p, m, m_rows, blk, hv, col_off, lane, v0, v1, v2, v3, v4, v5, v6, v7);
    }
#endif
};

struct GdnOutFwht256QuantI8Rps4Store {
    typedef GdnOutFwht256QuantI8StoreImpl<4> Impl;
    QS_STATIC_CONSTEXPR int kMode = Impl::kMode;
    QS_STATIC_CONSTEXPR int kRowsPerSg = Impl::kRowsPerSg;
    QS_STATIC_CONSTEXPR bool kUseFastRsqrtExp = Impl::kUseFastRsqrtExp;
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_i8 apply(float v, QS_CONST_REF(CtxT) ctx) { return Impl::apply(v, ctx); }
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void storeFwhtOut8(
        QS_CONST_REF(Bindings) b, QS_PARAM_REF(Params) p,
        uint m, uint m_rows, uint blk, uint hv, uint col_off, uint lane,
        float v0, float v1, float v2, float v3, float v4, float v5, float v6, float v7
    ) {
        Impl::storeFwhtOut8(b, p, m, m_rows, blk, hv, col_off, lane, v0, v1, v2, v3, v4, v5, v6, v7);
    }
#endif
};

} // namespace qs_hooks

namespace qs_cores {

template <typename StoreT>
struct qs_gdn_ngu_unwrap_store {
    typedef StoreT type;
};

template <typename Pro, typename Mid, typename Epi>
struct qs_gdn_ngu_unwrap_store<::QsChain<Pro, Mid, Epi>> {
    typedef Epi type;
};

struct GdnNormGateUnifiedCore {
    template <typename Binding>
    static constexpr qs_u32 smem_bytes() {
        return 0u;
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    // Exact Stock MLX 0.33.0 `Sigmoid<bfloat>` under `.mlx_safe` (0-ULP across all 65,536 BF16 bits).
    static QS_DEVICE QS_FORCEINLINE bfloat sigmoid_bf16_exact(bfloat z_bf) {
        const ushort bits = as_type<ushort>(z_bf);
        const ushort abs_bits = bits & 0x7FFFu;
        const bool is_nan = abs_bits > 0x7F80u;
        const float g = float(z_bf);
        const float ax = float(as_type<bfloat>(abs_bits));
        const bfloat ex = bfloat(metal::precise::exp(ax));
        const bfloat den = bfloat(1.0f + float(ex));
        const bfloat sy = bfloat(metal::fast::divide(1.0f, float(den)));
        const bfloat res = (g < 0.0f) ? sy : bfloat(1.0f - float(sy));
        return is_nan ? as_type<bfloat>(ushort(0x7FC0u)) : res;
    }

    static QS_DEVICE QS_FORCEINLINE bfloat norm_gate_bf16(float yv, float inv_rms, bfloat nw_bf, bfloat zv_bf) {
        const bfloat y_scaled_bf = bfloat(yv * inv_rms);
        const bfloat y_norm_bf = bfloat(float(nw_bf) * float(y_scaled_bf));
        const bfloat sig_bf = sigmoid_bf16_exact(zv_bf);
        return bfloat(float(y_norm_bf) * float(sig_bf));
    }

    // Verbatim `GdnNormGateRotCore` / `GdnNormGateQuantCore` per-head RMSNorm(128) * norm_w *
    // sigmoid(z) with inline predicated SplitMix64 sign-flip (`smask` from LUT, zero SplitMix64
    // fallback loop, zero 23-op bitcast/shift/and/xor).
    template <bool kUseFastRsqrtExp>
    static QS_DEVICE QS_FORCEINLINE void fwht256_block_norm_gate_sign(
        metal::vec<bfloat, 4> y0,
        metal::vec<bfloat, 4> y1,
        metal::vec<bfloat, 4> z0,
        metal::vec<bfloat, 4> z1,
        metal::vec<bfloat, 4> nw0,
        metal::vec<bfloat, 4> nw1,
        float eps,
        uint smask,
        thread float& v0,
        thread float& v1,
        thread float& v2,
        thread float& v3,
        thread float& v4,
        thread float& v5,
        thread float& v6,
        thread float& v7
    ) {
        const float yf0 = float(y0[0]); const float yf4 = float(y1[0]);
        const float yf1 = float(y0[1]); const float yf5 = float(y1[1]);
        const float yf2 = float(y0[2]); const float yf6 = float(y1[2]);
        const float yf3 = float(y0[3]); const float yf7 = float(y1[3]);

        float sum_sq = 0.0f;
        sum_sq = metal::fma(yf0, yf0, sum_sq);
        sum_sq = metal::fma(yf4, yf4, sum_sq);
        sum_sq = metal::fma(yf1, yf1, sum_sq);
        sum_sq = metal::fma(yf5, yf5, sum_sq);
        sum_sq = metal::fma(yf2, yf2, sum_sq);
        sum_sq = metal::fma(yf6, yf6, sum_sq);
        sum_sq = metal::fma(yf3, yf3, sum_sq);
        sum_sq = metal::fma(yf7, yf7, sum_sq);

        sum_sq += metal::simd_shuffle_xor(sum_sq, ushort(1));
        sum_sq += metal::simd_shuffle_xor(sum_sq, ushort(2));
        sum_sq += metal::simd_shuffle_xor(sum_sq, ushort(4));
        sum_sq += metal::simd_shuffle_xor(sum_sq, ushort(8));

        const float inv_rms = kUseFastRsqrtExp
            ? metal::fast::rsqrt(metal::fma(sum_sq, 0.0078125f, eps))
            : metal::rsqrt(sum_sq / 128.0f + eps);

        auto lane_val = [&](float yv, bfloat nwv, bfloat zv, uint bit) __attribute__((always_inline)) -> float {
            const float n = float(bfloat(yv * inv_rms)) * float(nwv);
            const float g = kUseFastRsqrtExp
                ? metal::fast::divide(1.0f, 1.0f + metal::fast::exp(-float(zv)))
                : (1.0f / (1.0f + metal::exp(-float(zv))));
            const float prod = float(bfloat(n * g));
            return (((smask >> bit) & 1u) != 0u) ? -prod : prod;
        };

        v0 = lane_val(yf0, nw0[0], z0[0], 0u);
        v4 = lane_val(yf4, nw1[0], z1[0], 4u);
        v1 = lane_val(yf1, nw0[1], z0[1], 1u);
        v5 = lane_val(yf5, nw1[1], z1[1], 5u);
        v2 = lane_val(yf2, nw0[2], z0[2], 2u);
        v6 = lane_val(yf6, nw1[2], z1[2], 6u);
        v3 = lane_val(yf3, nw0[3], z0[3], 3u);
        v7 = lane_val(yf7, nw1[3], z1[3], 7u);
    }
#endif

    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p
        QS_METAL_MIN_ATTRS
    ) {
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
        typedef typename Binding::in_t Loader;
        typedef typename qs_gdn_ngu_unwrap_store<typename Binding::store_t>::type Store;

        if constexpr (Store::kMode == 0) {
            // Mode 0: Direct BF16 gated output with strided `z_buf` (`z_off`, `z_stride`).
            // Verbatim `GdnBf16NormGateCore` body; standalone `z` (`z_off == 0 && z_stride == hv*128`)
            // folds `z_off` directly to `off` under FC specialization (zero extra `mul i64` / live regs).
            // Grid: `(ceilDiv(hv, 4), m_rows, 1)`, TG: `(32, 4, 1)` (4 heads/TG).
            const uint h = (QS_BLOCK_IDX_X() << 2u) + QS_HW_WARP_ID();
            const uint m = QS_BLOCK_IDX_Y();
            const uint lane = QS_HW_LANE_ID();

            const uint m_rows = p.qs__op_m_rows;
            const uint hv = p.qs__op_hv;
            const uint head_dim = p.qs__op_head_dim;
            const uint z_off_base = p.qs__op_z_off;
            const uint z_stride = p.qs__op_z_stride;
            const float eps = as_type<float>(p.qs__op_eps_bits);
            if (m >= m_rows || h >= hv || head_dim == 0u) return;

            const size_t head_idx = size_t(m) * size_t(hv) + size_t(h);

            if (head_dim == 128u) {
                const uint d_base = lane << 2u;
                const size_t off = (head_idx << 7u) + size_t(d_base);

                // Single-pass DRAM read of `y_in`; compute `z_off` and load `z_buf` & `norm_w`
                // AFTER `inv_rms` to minimize live registers across `simd_sum`.
                const metal::vec<bfloat, 4> y4 = Loader::loadY4(b, off);
                const float4 yv = float4(float(y4[0]), float(y4[1]), float(y4[2]), float(y4[3]));

                float sum_sq = 0.0f;
                sum_sq = metal::fma(yv.x, yv.x, sum_sq);
                sum_sq = metal::fma(yv.y, yv.y, sum_sq);
                sum_sq = metal::fma(yv.z, yv.z, sum_sq);
                sum_sq = metal::fma(yv.w, yv.w, sum_sq);
                sum_sq = metal::simd_sum(sum_sq);
                const float inv_rms = metal::precise::rsqrt(sum_sq * (1.0f / 128.0f) + eps);

                size_t z_off = off;
                if (z_off_base != 0u || z_stride != (hv << 7u)) {
                    z_off = size_t(m) * size_t(z_stride) + size_t(z_off_base) + (size_t(h) << 7u) + size_t(d_base);
                }
                const metal::vec<bfloat, 4> z4 = Loader::loadZ4(b, z_off);
                const metal::vec<bfloat, 4> nw4 = Loader::loadNormW4(b, d_base);

                const metal::vec<bfloat, 4> out4(
                    norm_gate_bf16(yv.x, inv_rms, nw4[0], z4[0]),
                    norm_gate_bf16(yv.y, inv_rms, nw4[1], z4[1]),
                    norm_gate_bf16(yv.z, inv_rms, nw4[2], z4[2]),
                    norm_gate_bf16(yv.w, inv_rms, nw4[3], z4[3])
                );
                Store::storeY4(b, off, out4);
            } else {
                const size_t y_base = head_idx * size_t(head_dim);
                const size_t z_base = size_t(m) * size_t(z_stride) + size_t(z_off_base) + size_t(h) * size_t(head_dim);
                const bool vec4_aligned =
                    ((head_dim & 3u) == 0u) && ((reinterpret_cast<uintptr_t>(b.qs__op_y_in) & 7u) == 0u);
                float sg_slot = 0.0f;
                uint g = 0u;
                for (uint base = 0u; base < head_dim; base += 128u, ++g) {
                    const uint d0 = base + (lane << 2u);
                    float lane_acc = 0.0f;
                    if (vec4_aligned && (d0 + 4u <= head_dim)) {
                        const metal::vec<bfloat, 4> y4 = Loader::loadY4(b, y_base + size_t(d0));
                        const float4 yv = float4(float(y4[0]), float(y4[1]), float(y4[2]), float(y4[3]));
                        lane_acc = metal::fma(yv.x, yv.x, lane_acc);
                        lane_acc = metal::fma(yv.y, yv.y, lane_acc);
                        lane_acc = metal::fma(yv.z, yv.z, lane_acc);
                        lane_acc = metal::fma(yv.w, yv.w, lane_acc);
                    } else {
#pragma clang loop unroll(full)
                        for (uint i = 0u; i < 4u; ++i) {
                            const uint d = d0 + i;
                            const float yv = (d < head_dim) ? Loader::loadYScalar(b, y_base + size_t(d)) : 0.0f;
                            lane_acc = metal::fma(yv, yv, lane_acc);
                        }
                    }
                    const float sg_sum = metal::simd_sum(lane_acc);
                    if (g < 32u) {
                        if (lane == g) sg_slot = sg_sum;
                    } else if (lane == 0u) {
                        sg_slot += sg_sum;
                    }
                }
                const float sum_sq = metal::simd_sum(sg_slot);
                const float inv_rms = metal::precise::rsqrt(sum_sq / float(head_dim) + eps);

                for (uint d = lane; d < head_dim; d += 32u) {
                    const float yv = Loader::loadYScalar(b, y_base + size_t(d));
                    const bfloat zv = Loader::loadZScalar(b, z_base + size_t(d));
                    const bfloat nw = Loader::loadNormWScalar(b, d);
                    Store::storeYScalar(b, y_base + size_t(d), norm_gate_bf16(yv, inv_rms, nw, zv));
                }
            }
        } else if constexpr (Store::kMode == 1) {
            // Mode 1: FWHT-256 rotated BF16 output (1 SG/TG = 32 threads, exact Grid `(hv / 2, m_rows, 1)`).
            // Verbatim `GdnNormGateRotCore` body + S20 contract-bounded `tnx_sign_mask8_lut` (OpContract
            // enforces `hv <= 128`, so `col_off + 8 <= 16384` always fits the LUT with zero fallback loop).
            const uint blk = QS_BLOCK_IDX_X();
            const uint m = QS_BLOCK_IDX_Y();
            const uint lane = QS_HW_LANE_ID();

            const uint hv = p.qs__op_hv;
            const uint half_sg = lane >> 4u;
            const uint sub = lane & 15u;
            const uint h = (blk << 1u) + half_sg;
            const uint d_base = sub << 3u;
            const uint col_off = (blk << 8u) + (lane << 3u);
            const float eps = as_type<float>(p.qs__op_eps_bits);

            metal::vec<bfloat, 4> y0, y1, z0, z1, nw0, nw1;
            Loader::loadYZ8(b, m, hv, h, p.qs__op_z_off, p.qs__op_z_stride, d_base, y0, y1, z0, z1);
            Loader::loadNormW8(b, d_base, nw0, nw1);
            const uint smask = tnx_sign_mask8_lut(size_t(col_off));

            float v0, v1, v2, v3, v4, v5, v6, v7;
            fwht256_block_norm_gate_sign<Store::kUseFastRsqrtExp>(
                y0, y1, z0, z1, nw0, nw1, eps, smask,
                v0, v1, v2, v3, v4, v5, v6, v7
            );
            ::qs_fwht::butterfly_unscaled<8, 256>(v0, v1, v2, v3, v4, v5, v6, v7, lane);
            ::qs_fwht::scale_vec8(v0, v1, v2, v3, v4, v5, v6, v7, as_type<float>(0x3D800000u));
            Store::storeFwhtOut8(b, p, m, 0u, blk, hv, col_off, lane, v0, v1, v2, v3, v4, v5, v6, v7);
        } else {
            // Mode 2: FWHT-256 + B256F INT8 quant output (8 SGs/TG = 256 threads,
            // exact X Grid `hv / 2`, Y Grid `ceilDiv(m_rows, 8 * RowsPerSg)`).
            // Verbatim `GdnNormGateQuantCore` body (hoisted LUT `smask`, next-row prefetch AFTER
            // norm+gate so DRAM fetch overlaps FWHT shuffles without doubling live registers).
            constexpr uint ROWS_PER_SG = uint(Store::kRowsPerSg);
            const uint blk = QS_BLOCK_IDX_X();
            const uint sgid = QS_HW_WARP_ID();
            const uint lane = QS_HW_LANE_ID();

            const uint m_rows = p.qs__op_m_rows;
            const uint m_base = QS_BLOCK_IDX_Y() * (8u * ROWS_PER_SG) + sgid;
            if (m_base >= m_rows) return;

            const uint hv = p.qs__op_hv;
            const uint z_off_base = p.qs__op_z_off;
            const uint z_stride = p.qs__op_z_stride;
            const uint half_sg = lane >> 4u;
            const uint sub = lane & 15u;
            const uint h = (blk << 1u) + half_sg;
            const uint d_base = sub << 3u;
            const uint col_off = (blk << 8u) + (lane << 3u);
            const float eps = as_type<float>(p.qs__op_eps_bits);
            const uint smask = tnx_sign_mask8_lut(size_t(col_off));

            metal::vec<bfloat, 4> nw0, nw1;
            Loader::loadNormW8(b, d_base, nw0, nw1);

            metal::vec<bfloat, 4> y0, y1, z0, z1;
            Loader::loadYZ8(b, m_base, hv, h, z_off_base, z_stride, d_base, y0, y1, z0, z1);

            for (uint rr = 0u; rr < ROWS_PER_SG; ++rr) {
                const uint m = m_base + (rr << 3u);
                if (m >= m_rows) break;

                float v0, v1, v2, v3, v4, v5, v6, v7;
                fwht256_block_norm_gate_sign<Store::kUseFastRsqrtExp>(
                    y0, y1, z0, z1, nw0, nw1, eps, smask,
                    v0, v1, v2, v3, v4, v5, v6, v7
                );

                // Prefetch next row AFTER norm+gate (killing y0..z1) so DRAM fetch overlaps FWHT shuffles.
                bool has_nxt = false;
                metal::vec<bfloat, 4> y0_nxt = metal::vec<bfloat, 4>(bfloat(0));
                metal::vec<bfloat, 4> y1_nxt = metal::vec<bfloat, 4>(bfloat(0));
                metal::vec<bfloat, 4> z0_nxt = metal::vec<bfloat, 4>(bfloat(0));
                metal::vec<bfloat, 4> z1_nxt = metal::vec<bfloat, 4>(bfloat(0));
                if constexpr (ROWS_PER_SG > 1u) {
                    has_nxt = (rr + 1u < ROWS_PER_SG) && (m + 8u < m_rows);
                    if (has_nxt) {
                        Loader::loadYZ8(b, m + 8u, hv, h, z_off_base, z_stride, d_base, y0_nxt, y1_nxt, z0_nxt, z1_nxt);
                    }
                }

                ::qs_fwht::butterfly_unscaled<8, 256>(v0, v1, v2, v3, v4, v5, v6, v7, lane);
                ::qs_fwht::scale_vec8(v0, v1, v2, v3, v4, v5, v6, v7, as_type<float>(0x3D800000u));
                Store::storeFwhtOut8(b, p, m, m_rows, blk, hv, col_off, lane, v0, v1, v2, v3, v4, v5, v6, v7);

                if constexpr (ROWS_PER_SG > 1u) {
                    if (has_nxt) {
                        y0 = y0_nxt;
                        y1 = y1_nxt;
                        z0 = z0_nxt;
                        z1 = z1_nxt;
                    }
                }
            }
        }
#else
        (void)b;
        (void)p;
#endif
    }
};

} // namespace qs_cores

#endif // QS_GDN_NORM_GATE_UNIFIED_CORE_QKH_HPP


// SPDX-License-Identifier: Apache-2.0
// AUTO-GENERATED by quickgroup-fusion from Zig comptime KernelNode graph `gdn_norm_gate_unified_fwht256_quant_rps4_bf16` (backend=metal).
// MathOrder selector: .fast_lossless (no precision or bit-exact claim).

#if defined(__METAL_VERSION__) && !defined(QS__FC_PARAM_REF_PUSHED)
#define QS__FC_PARAM_REF_PUSHED 1
#pragma push_macro("QS_PARAM_REF")
#undef QS_PARAM_REF
#define QS_PARAM_REF(T) const thread T&
#endif

namespace qs_hooks {
struct GdnNormGateUnifiedLoader;
#ifndef QS_NODE_CTX__GdnNormGateUnifiedLoader__DEFINED
#define QS_NODE_CTX__GdnNormGateUnifiedLoader__DEFINED
struct GdnNormGateUnifiedLoader__Ctx {
    qs_u32 row_idx;
    qs_u32 col_idx;
    QS_GLOBAL_CONST_PTR(qs_bf16) qs__op_y_in;
    QS_GLOBAL_CONST_PTR(qs_bf16) qs__op_z_buf;
    QS_GLOBAL_CONST_PTR(qs_bf16) qs__op_norm_w;
};
#endif
} // namespace qs_hooks
namespace qs_hooks {
struct GdnOutFwht256QuantI8Rps4Store;
#ifndef QS_NODE_CTX__GdnOutFwht256QuantI8Rps4Store__DEFINED
#define QS_NODE_CTX__GdnOutFwht256QuantI8Rps4Store__DEFINED
struct GdnOutFwht256QuantI8Rps4Store__Ctx {
    qs_u32 row_idx;
    qs_u32 col_idx;
    QS_GLOBAL_PTR(qs_i8) qs__op_xq;
    QS_GLOBAL_PTR(float) qs__op_xs;
};
#endif
} // namespace qs_hooks

namespace qs_gen__gdn_norm_gate_unified_fwht256_quant_rps4_bf16__metal {

struct Params {
    qs_u32 qs__op_m_rows;
    qs_u32 qs__op_hv;
    qs_u32 qs__op_z_off;
    qs_u32 qs__op_z_stride;
    qs_u32 qs__op_eps_bits;
    qs_u32 qs__op_floor_s_bits;
};
QS_STATIC_ASSERT(sizeof(Params) == 24u, "Params size mismatch vs Zig HostParams");
QS_STATIC_ASSERT(alignof(Params) == 4u, "Params align mismatch vs Zig HostParams");
QS_STATIC_ASSERT(QS_OFFSETOF(Params, qs__op_m_rows) == 0u, "Params.m_rows offset mismatch vs Zig HostParams");
QS_STATIC_ASSERT(QS_OFFSETOF(Params, qs__op_hv) == 4u, "Params.hv offset mismatch vs Zig HostParams");
QS_STATIC_ASSERT(QS_OFFSETOF(Params, qs__op_z_off) == 8u, "Params.z_off offset mismatch vs Zig HostParams");
QS_STATIC_ASSERT(QS_OFFSETOF(Params, qs__op_z_stride) == 12u, "Params.z_stride offset mismatch vs Zig HostParams");
QS_STATIC_ASSERT(QS_OFFSETOF(Params, qs__op_eps_bits) == 16u, "Params.eps_bits offset mismatch vs Zig HostParams");
QS_STATIC_ASSERT(QS_OFFSETOF(Params, qs__op_floor_s_bits) == 20u, "Params.floor_s_bits offset mismatch vs Zig HostParams");

struct BindingSlots {
    QS_STATIC_CONSTEXPR qs_u32 slot__y_in = 0u;
    QS_STATIC_CONSTEXPR qs_u32 slot__z_buf = 1u;
    QS_STATIC_CONSTEXPR qs_u32 slot__norm_w = 2u;
    QS_STATIC_CONSTEXPR qs_u32 slot__xq = 3u;
    QS_STATIC_CONSTEXPR qs_u32 slot__xs = 4u;
    QS_STATIC_CONSTEXPR qs_u32 slot_params = 5u;
    QS_STATIC_CONSTEXPR qs_u32 buffer_count = 5u;
};

struct FnConstSlots {
    QS_STATIC_CONSTEXPR qs_u32 fc__hv = 0u;
    QS_STATIC_CONSTEXPR qs_u32 fc__z_off = 1u;
    QS_STATIC_CONSTEXPR qs_u32 fc__z_stride = 2u;
    QS_STATIC_CONSTEXPR qs_u32 fc__eps_bits = 3u;
    QS_STATIC_CONSTEXPR qs_u32 fc__floor_s_bits = 4u;
    QS_STATIC_CONSTEXPR qs_u32 count = 5u;
};

struct Bindings {
    QS_GLOBAL_CONST_PTR(qs_bf16) qs__op_y_in;
    QS_GLOBAL_CONST_PTR(qs_bf16) qs__op_z_buf;
    QS_GLOBAL_CONST_PTR(qs_bf16) qs__op_norm_w;
    QS_GLOBAL_PTR(qs_i8) qs__op_xq;
    QS_GLOBAL_PTR(float) qs__op_xs;
};

struct Coord {
    qs_u32 row_idx;
    qs_u32 col_idx;
    qs_u32 k_idx;
    qs_u32 batch_idx;
    qs_u32 group_idx;
    qs_u32 lane_idx;
    qs_u32 warp_idx;
    qs_u32 row_len;
    qs_u32 head_idx;
};

#ifdef QS_HOST_ABI_CHECK
// Node: gdn_ng_unified_loader (granularity=.row_segment)
template <typename Qs__HookT>
struct GdnNormGateUnifiedLoader__CheckSig {
    typedef float (*qs__expected_fn_t)(const ::qs_hooks::GdnNormGateUnifiedLoader__Ctx&);
    template <typename Qs__H>
    static char qs__match_apply(decltype(static_cast<qs__expected_fn_t>(&Qs__H::apply))*);
    template <typename Qs__H>
    static int qs__match_apply(...);
    QS_STATIC_CONSTEXPR bool qs__sig_ok = (sizeof(qs__match_apply<Qs__HookT>(0)) == sizeof(char));
    struct Qs__ApplyFallback { int apply; };
    template <typename Qs__H> struct Qs__ApplyProbe : Qs__H, Qs__ApplyFallback {};
    template <typename Qs__H>
    static char qs__no_apply_member(decltype(&Qs__ApplyProbe<Qs__H>::apply)*);
    template <typename Qs__H>
    static int qs__no_apply_member(...);
    QS_STATIC_CONSTEXPR bool qs__has_apply = (sizeof(qs__no_apply_member<Qs__HookT>(0)) != sizeof(char));
    QS_STATIC_CONSTEXPR bool qs__complete = (sizeof(Qs__HookT) > 0u);
    QS_STATIC_ASSERT(qs__complete, "gdn_ng_unified_loader: non-element HookT must be a complete type");
    QS_STATIC_ASSERT(!qs__has_apply || qs__sig_ok, "gdn_ng_unified_loader: non-element HookT::apply signature mismatch vs matched TypePair");
    QS_STATIC_CONSTEXPR bool ok = qs__complete && (!qs__has_apply || qs__sig_ok);
};

// Node: gdn_out_fwht256_quant_rps4_store (granularity=.row_segment)
template <typename Qs__HookT>
struct GdnOutFwht256QuantI8Rps4Store__CheckSig {
    typedef qs_i8 (*qs__expected_fn_t)(float, const ::qs_hooks::GdnOutFwht256QuantI8Rps4Store__Ctx&);
    template <typename Qs__H>
    static char qs__match_apply(decltype(static_cast<qs__expected_fn_t>(&Qs__H::apply))*);
    template <typename Qs__H>
    static int qs__match_apply(...);
    QS_STATIC_CONSTEXPR bool qs__sig_ok = (sizeof(qs__match_apply<Qs__HookT>(0)) == sizeof(char));
    struct Qs__ApplyFallback { int apply; };
    template <typename Qs__H> struct Qs__ApplyProbe : Qs__H, Qs__ApplyFallback {};
    template <typename Qs__H>
    static char qs__no_apply_member(decltype(&Qs__ApplyProbe<Qs__H>::apply)*);
    template <typename Qs__H>
    static int qs__no_apply_member(...);
    QS_STATIC_CONSTEXPR bool qs__has_apply = (sizeof(qs__no_apply_member<Qs__HookT>(0)) != sizeof(char));
    QS_STATIC_CONSTEXPR bool qs__complete = (sizeof(Qs__HookT) > 0u);
    QS_STATIC_ASSERT(qs__complete, "gdn_out_fwht256_quant_rps4_store: non-element HookT must be a complete type");
    QS_STATIC_ASSERT(!qs__has_apply || qs__sig_ok, "gdn_out_fwht256_quant_rps4_store: non-element HookT::apply signature mismatch vs matched TypePair");
    QS_STATIC_CONSTEXPR bool ok = qs__complete && (!qs__has_apply || qs__sig_ok);
};

#endif // QS_HOST_ABI_CHECK

template <typename Slot__src_index, typename Slot__dst_index, typename Slot__in, typename Slot__store>
struct Inst {
    typedef Slot__src_index src_index_t;
    typedef Slot__dst_index dst_index_t;
    typedef Slot__in in_t;
    typedef Slot__store store_t;
};

typedef Inst<
    ::QsIdentityHook,
    ::QsIdentityHook,
    ::qs_hooks::GdnNormGateUnifiedLoader,
    ::qs_hooks::GdnOutFwht256QuantI8Rps4Store
> InstBinding;

struct Binding {
    typedef ::qs_gen__gdn_norm_gate_unified_fwht256_quant_rps4_bf16__metal::Coord Coord;
    typedef ::qs_gen__gdn_norm_gate_unified_fwht256_quant_rps4_bf16__metal::Bindings Bindings;
    typedef ::qs_gen__gdn_norm_gate_unified_fwht256_quant_rps4_bf16__metal::Params Params;
    typedef InstBinding::src_index_t src_index_t;
    typedef InstBinding::dst_index_t dst_index_t;
    typedef InstBinding::in_t in_t;
    typedef InstBinding::store_t store_t;
    template <typename Qs__T, typename> struct qs__defer { typedef Qs__T type; };
#ifdef QS_HOST_ABI_CHECK
    template <typename Qs__Dummy = void>
    struct VerifyHooks {
        QS_STATIC_CONSTEXPR bool ok =
            GdnNormGateUnifiedLoader__CheckSig<typename qs__defer<::qs_hooks::GdnNormGateUnifiedLoader, Qs__Dummy>::type>::ok &&
            GdnOutFwht256QuantI8Rps4Store__CheckSig<typename qs__defer<::qs_hooks::GdnOutFwht256QuantI8Rps4Store, Qs__Dummy>::type>::ok;
    };
#endif // QS_HOST_ABI_CHECK
    template <typename Qs__V, typename Qs__Params = Params>
    static QS_DEVICE QS_FORCEINLINE Qs__V eval_src_index(Qs__V qs__v, QS_CONST_REF(Bindings), QS_PARAM_REF(Qs__Params), QS_CONST_REF(Coord)) {
        return qs__v;
    }
    template <typename Qs__V, typename Qs__Params = Params>
    static QS_DEVICE QS_FORCEINLINE Qs__V eval_dst_index(Qs__V qs__v, QS_CONST_REF(Bindings), QS_PARAM_REF(Qs__Params), QS_CONST_REF(Coord)) {
        return qs__v;
    }
    template <typename Qs__Params = Params>
    static QS_DEVICE QS_FORCEINLINE float eval_in(QS_CONST_REF(Bindings) qs__b, QS_PARAM_REF(Qs__Params) qs__p, QS_CONST_REF(Coord) qs__c) {
        (void)qs__b;
        (void)qs__p;
        (void)qs__c;
        ::qs_hooks::GdnNormGateUnifiedLoader__Ctx qs__ctx_0;
        qs__ctx_0.row_idx = qs__c.row_idx;
        qs__ctx_0.col_idx = qs__c.col_idx;
        qs__ctx_0.qs__op_y_in = qs__b.qs__op_y_in;
        qs__ctx_0.qs__op_z_buf = qs__b.qs__op_z_buf;
        qs__ctx_0.qs__op_norm_w = qs__b.qs__op_norm_w;
        const float qs__v_0 = qs__defer<::qs_hooks::GdnNormGateUnifiedLoader, Qs__Params>::type::apply(qs__ctx_0);
        return qs__v_0;
    }
    template <typename Qs__Params = Params>
    static QS_DEVICE QS_FORCEINLINE qs_i8 eval_store(float qs__in, QS_CONST_REF(Bindings) qs__b, QS_PARAM_REF(Qs__Params) qs__p, QS_CONST_REF(Coord) qs__c) {
        (void)qs__b;
        (void)qs__p;
        (void)qs__c;
        ::qs_hooks::GdnOutFwht256QuantI8Rps4Store__Ctx qs__ctx_0;
        qs__ctx_0.row_idx = qs__c.row_idx;
        qs__ctx_0.col_idx = qs__c.col_idx;
        qs__ctx_0.qs__op_xq = qs__b.qs__op_xq;
        qs__ctx_0.qs__op_xs = qs__b.qs__op_xs;
        const qs_i8 qs__v_0 = qs__defer<::qs_hooks::GdnOutFwht256QuantI8Rps4Store, Qs__Params>::type::apply(qs__in, qs__ctx_0);
        return qs__v_0;
    }
    template <typename Qs__Params = Params, typename... Qs__Args>
    static QS_DEVICE QS_FORCEINLINE void call_store(QS_CONST_REF(Bindings) qs__b, QS_PARAM_REF(Qs__Params) qs__p, QS_CONST_REF(Coord) qs__c, Qs__Args... qs__args) {
        (void)qs__b;
        (void)qs__p;
        (void)qs__c;
        ::qs_hooks::GdnOutFwht256QuantI8Rps4Store__Ctx qs__ctx;
        qs__ctx.row_idx = qs__c.row_idx;
        qs__ctx.col_idx = qs__c.col_idx;
        qs__ctx.qs__op_xq = qs__b.qs__op_xq;
        qs__ctx.qs__op_xs = qs__b.qs__op_xs;
        qs__defer<::qs_hooks::GdnOutFwht256QuantI8Rps4Store, Qs__Params>::type::apply(qs__args..., qs__ctx);
    }
};

} // namespace qs_gen__gdn_norm_gate_unified_fwht256_quant_rps4_bf16__metal

#define QS_ARGS__gdn_norm_gate_unified_fwht256_quant_rps4_bf16__metal \
    QS_BUF_IN(qs_bf16, qs__op_y_in, 0), \
    QS_BUF_IN(qs_bf16, qs__op_z_buf, 1), \
    QS_BUF_IN(qs_bf16, qs__op_norm_w, 2), \
    QS_BUF_OUT(qs_i8, qs__op_xq, 3), \
    QS_BUF_OUT(float, qs__op_xs, 4), \
    QS_PARAM(::qs_gen__gdn_norm_gate_unified_fwht256_quant_rps4_bf16__metal::Params, qs__params, 5)

#ifdef QS_HOST_ABI_CHECK
namespace qs_gen__gdn_norm_gate_unified_fwht256_quant_rps4_bf16__metal {
static inline void verify_row_abi(QS_ARGS__gdn_norm_gate_unified_fwht256_quant_rps4_bf16__metal) {
    QS_STATIC_ASSERT((::qs_is_same<decltype(::qs_gen__gdn_norm_gate_unified_fwht256_quant_rps4_bf16__metal::Params::qs__op_m_rows), qs_u32>::value), "m_rows: scalar_u32 must be qs_u32");
    QS_STATIC_ASSERT((::qs_is_same<decltype(::qs_gen__gdn_norm_gate_unified_fwht256_quant_rps4_bf16__metal::Params::qs__op_hv), qs_u32>::value), "hv: scalar_u32 must be qs_u32");
    QS_STATIC_ASSERT((::qs_is_same<decltype(::qs_gen__gdn_norm_gate_unified_fwht256_quant_rps4_bf16__metal::Params::qs__op_z_off), qs_u32>::value), "z_off: scalar_u32 must be qs_u32");
    QS_STATIC_ASSERT((::qs_is_same<decltype(::qs_gen__gdn_norm_gate_unified_fwht256_quant_rps4_bf16__metal::Params::qs__op_z_stride), qs_u32>::value), "z_stride: scalar_u32 must be qs_u32");
    QS_STATIC_ASSERT((::qs_is_same<decltype(::qs_gen__gdn_norm_gate_unified_fwht256_quant_rps4_bf16__metal::Params::qs__op_eps_bits), qs_u32>::value), "eps_bits: scalar_u32 must be qs_u32");
    QS_STATIC_ASSERT((::qs_is_same<decltype(::qs_gen__gdn_norm_gate_unified_fwht256_quant_rps4_bf16__metal::Params::qs__op_floor_s_bits), qs_u32>::value), "floor_s_bits: scalar_u32 must be qs_u32");
    QS_STATIC_ASSERT((::qs_is_same<decltype(qs__op_y_in), const qs_bf16*>::value), "y_in: buffer_ro must be const");
    QS_STATIC_ASSERT(::qs_gen__gdn_norm_gate_unified_fwht256_quant_rps4_bf16__metal::BindingSlots::slot__y_in == 0u, "y_in: buffer_ro slot must be dense 0..N-1");
    (void)qs__op_y_in;
    QS_STATIC_ASSERT((::qs_is_same<decltype(qs__op_z_buf), const qs_bf16*>::value), "z_buf: buffer_ro must be const");
    QS_STATIC_ASSERT(::qs_gen__gdn_norm_gate_unified_fwht256_quant_rps4_bf16__metal::BindingSlots::slot__z_buf == 1u, "z_buf: buffer_ro slot must be dense 0..N-1");
    (void)qs__op_z_buf;
    QS_STATIC_ASSERT((::qs_is_same<decltype(qs__op_norm_w), const qs_bf16*>::value), "norm_w: buffer_ro must be const");
    QS_STATIC_ASSERT(::qs_gen__gdn_norm_gate_unified_fwht256_quant_rps4_bf16__metal::BindingSlots::slot__norm_w == 2u, "norm_w: buffer_ro slot must be dense 0..N-1");
    (void)qs__op_norm_w;
    QS_STATIC_ASSERT((::qs_is_same<decltype(qs__op_xq), qs_i8*>::value), "xq: buffer_wo must be writable");
    QS_STATIC_ASSERT(::qs_gen__gdn_norm_gate_unified_fwht256_quant_rps4_bf16__metal::BindingSlots::slot__xq == 3u, "xq: buffer_wo slot must be dense 0..N-1");
    (void)qs__op_xq;
    QS_STATIC_ASSERT((::qs_is_same<decltype(qs__op_xs), float*>::value), "xs: buffer_wo must be writable");
    QS_STATIC_ASSERT(::qs_gen__gdn_norm_gate_unified_fwht256_quant_rps4_bf16__metal::BindingSlots::slot__xs == 4u, "xs: buffer_wo slot must be dense 0..N-1");
    (void)qs__op_xs;
    QS_STATIC_ASSERT(::qs_gen__gdn_norm_gate_unified_fwht256_quant_rps4_bf16__metal::BindingSlots::slot_params == 5u, "Params slot must equal buffer_count");
    (void)qs__params;
}
} // namespace qs_gen__gdn_norm_gate_unified_fwht256_quant_rps4_bf16__metal
#endif // QS_HOST_ABI_CHECK

// SPDX-License-Identifier: Apache-2.0
// AUTO-GENERATED portable device kernel for `gdn_norm_gate_unified_fwht256_quant_rps4_bf16` (backend=metal, order=.fast_lossless).

#if defined(__METAL_VERSION__)
constant qs_u32 qs__fc__gdn_norm_gate_unified_fwht256_quant_rps4_bf16__hv [[function_constant(0)]];
constant qs_u32 qs__fc__gdn_norm_gate_unified_fwht256_quant_rps4_bf16__z_off [[function_constant(1)]];
constant qs_u32 qs__fc__gdn_norm_gate_unified_fwht256_quant_rps4_bf16__z_stride [[function_constant(2)]];
constant qs_u32 qs__fc__gdn_norm_gate_unified_fwht256_quant_rps4_bf16__eps_bits [[function_constant(3)]];
constant qs_u32 qs__fc__gdn_norm_gate_unified_fwht256_quant_rps4_bf16__floor_s_bits [[function_constant(4)]];
#endif

QS_KERNEL qs_fus__gdn_norm_gate_unified_fwht256_quant_rps4_bf16(
    QS_ARGS__gdn_norm_gate_unified_fwht256_quant_rps4_bf16__metal
    QS_METAL_MIN_ATTRS
) {
    ::qs_gen__gdn_norm_gate_unified_fwht256_quant_rps4_bf16__metal::Bindings qs__b = { qs__op_y_in, qs__op_z_buf, qs__op_norm_w, qs__op_xq, qs__op_xs };
#if defined(__METAL_VERSION__)
    const ::qs_gen__gdn_norm_gate_unified_fwht256_quant_rps4_bf16__metal::Params qs__p_eff = {
        qs__params.qs__op_m_rows,
        is_function_constant_defined(qs__fc__gdn_norm_gate_unified_fwht256_quant_rps4_bf16__hv) ? qs__fc__gdn_norm_gate_unified_fwht256_quant_rps4_bf16__hv : qs__params.qs__op_hv,
        is_function_constant_defined(qs__fc__gdn_norm_gate_unified_fwht256_quant_rps4_bf16__z_off) ? qs__fc__gdn_norm_gate_unified_fwht256_quant_rps4_bf16__z_off : qs__params.qs__op_z_off,
        is_function_constant_defined(qs__fc__gdn_norm_gate_unified_fwht256_quant_rps4_bf16__z_stride) ? qs__fc__gdn_norm_gate_unified_fwht256_quant_rps4_bf16__z_stride : qs__params.qs__op_z_stride,
        is_function_constant_defined(qs__fc__gdn_norm_gate_unified_fwht256_quant_rps4_bf16__eps_bits) ? qs__fc__gdn_norm_gate_unified_fwht256_quant_rps4_bf16__eps_bits : qs__params.qs__op_eps_bits,
        is_function_constant_defined(qs__fc__gdn_norm_gate_unified_fwht256_quant_rps4_bf16__floor_s_bits) ? qs__fc__gdn_norm_gate_unified_fwht256_quant_rps4_bf16__floor_s_bits : qs__params.qs__op_floor_s_bits
    };
#else
    const ::qs_gen__gdn_norm_gate_unified_fwht256_quant_rps4_bf16__metal::Params& qs__p_eff = qs__params;
#endif
    ::qs_cores::GdnNormGateUnifiedCore::template run<::qs_gen__gdn_norm_gate_unified_fwht256_quant_rps4_bf16__metal::Binding>(qs__b, qs__p_eff QS_METAL_MIN_PASS_ATTRS);
}
#if defined(__METAL_VERSION__) && defined(QS__FC_PARAM_REF_PUSHED)
#pragma pop_macro("QS_PARAM_REF")
#undef QS__FC_PARAM_REF_PUSHED
#endif

