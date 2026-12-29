// SPDX-License-Identifier: Apache-2.0
// Composable Apple Metal 4.0 GDN Prefill WY State-Out Core (`GdnWyStateOutV6Dv8Core`) and hooks.
//
// Fused prefill Stage 2 (`tnx_gdn_wy_state_out_fused_v6_dv8_smem`, `OutT=bfloat16, HK=16, HV=32,
// DV_SPLIT=8, SERIAL_NSG=4, QK_CHUNK=0, WY_FAST=1, WY_V6=1, WY_DV8_SMEM=1`):
//   Serial chunk scan over `c in 0 .. n_chunks - 1` fused with Y output via NAX `matmul2d`
//   (`op_wh` 64x16x128, `op_av` 64x16x64, `op_upd` 16x128x64) in <= 8 KB `StateOutSmem`
//   (4 TGs/core 1-wave occupancy) with `u_pref` software pipelining.
//
// Exact 0-ULP equivalence with verbatim `src/qwen4/gdn_chunk.metal` (`WY_KERNEL==2, WY_FAST==1,
// WY_V6==1, WY_DV8_SMEM==1`). Zero user stack allocas.
//
// Swappable KGDAG slots (zero direct buffer accesses in core):
//   - `Binding::in_t`:
//       * `GdnWyStateOutBf16NoInitLoader` (`StT=bfloat, HasSsmInit=false`, main served row)
//       * `GdnWyStateOutBf16InitLoader`   (`StT=bfloat, HasSsmInit=true`)
//       * `GdnWyStateOutF32NoInitLoader`  (`StT=float,  HasSsmInit=false`)
//       * `GdnWyStateOutF32InitLoader`    (`StT=float,  HasSsmInit=true`)
//   - `Binding::store_t`:
//       * `GdnWyStateOutBf16AlignedStore` (`StT=bfloat, SOutTail=false`)
//       * `GdnWyStateOutBf16TailStore`    (`StT=bfloat, SOutTail=true`,  main served row)
//       * `GdnWyStateOutF32AlignedStore`  (`StT=float,  SOutTail=false`)
//       * `GdnWyStateOutF32TailStore`     (`StT=float,  SOutTail=true`)
//
// Grid: `(HV * DV_SPLIT, B, 1)` = `(256, B, 1)` threadgroups, Threadgroup: `(128, 1, 1)`.
// Requires `qs_kernel.h` and `src/mpp.metal` prepended at build time.

#ifndef QS_GDN_WY_STATE_OUT_V6_DV8_CORE_QKH_HPP
#define QS_GDN_WY_STATE_OUT_V6_DV8_CORE_QKH_HPP

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
#include <metal_stdlib>
#endif

#if !defined(TNX_GDN_HK) || !defined(TNX_GDN_HV) || !defined(TNX_GDN_DK) || !defined(TNX_GDN_DV) || !defined(TNX_GDN_CHUNK_BT) || !defined(TNX_GDN_DV_SPLIT) || !defined(TNX_GDN_SERIAL_NSG) || !defined(TNX_GDN_WY_SO_SMEM_BYTES)
#error "TNX_GDN_{HK,HV,DK,DV,CHUNK_BT,DV_SPLIT,SERIAL_NSG,WY_SO_SMEM_BYTES} must be defined by turbonax-fusion-gen from groups/gdn/src/graphs.zig"
#endif

static_assert(TNX_GDN_DV_SPLIT == 8 && TNX_GDN_SERIAL_NSG == 4, "GdnWyStateOutV6Dv8Core base defines require DV_SPLIT == 8 and SERIAL_NSG == 4");
static_assert(TNX_GDN_DK == 128 && TNX_GDN_DV == 128 && TNX_GDN_CHUNK_BT == 64, "GdnWyStateOutV6Dv8Core requires DK == 128, DV == 128, CHUNK_BT == 64");
static_assert(TNX_GDN_HK >= 1 && TNX_GDN_HV >= TNX_GDN_HK && (TNX_GDN_HV % TNX_GDN_HK) == 0, "GdnWyStateOutV6Dv8Core requires HV >= HK >= 1 and HV % HK == 0");

namespace qs_hooks {

// UStageMode:
//   0 = direct cooperative tensor `d_u.load(tU)` (0 SMEM for `u`, 2 barriers/chunk)
//   1 = coalesced `uint4` `u_pref` into disjoint `tg_u` (+2 KB SMEM, 2 barriers/chunk)
template <bool StateIsF32, bool HasSsmInit, int DvSplitVal = TNX_GDN_DV_SPLIT, int SerialNsgVal = TNX_GDN_SERIAL_NSG, int UStageModeVal = 0>
struct GdnWyStateOutLoader {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;
    QS_STATIC_CONSTEXPR int kHk = TNX_GDN_HK;
    QS_STATIC_CONSTEXPR int kHv = TNX_GDN_HV;
    QS_STATIC_CONSTEXPR int kDvSplit = DvSplitVal;
    QS_STATIC_CONSTEXPR int kSerialNsg = SerialNsgVal;
    QS_STATIC_CONSTEXPR int kUStageMode = UStageModeVal;
    QS_STATIC_CONSTEXPR int kDvRows = TNX_GDN_DV / DvSplitVal;
    QS_STATIC_CONSTEXPR int kSmemBytes = (kDvRows * TNX_GDN_DK + ((UStageModeVal == 1) ? 3 : 2) * TNX_GDN_CHUNK_BT * kDvRows) * 2;
    QS_STATIC_CONSTEXPR bool kHasSsmInit = HasSsmInit;
    static_assert((DvSplitVal == 8 && SerialNsgVal == 4) || (DvSplitVal == 4 && SerialNsgVal == 8), "GdnWyStateOutLoader supports (DV_SPLIT=8,NSG=4) or (DV_SPLIT=4,NSG=8)");
    static_assert(UStageModeVal == 0 || (UStageModeVal == 1 && DvSplitVal == 8 && SerialNsgVal == 4), "UStageMode == 1 requires DV_SPLIT == 8 and SERIAL_NSG == 4");

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) {
        return qs_bf16_to_f32(ctx.qs__op_q[(size_t)ctx.row_idx * (size_t)(kHk * 128) + (size_t)ctx.col_idx]);
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE device bfloat* qPtr(QS_CONST_REF(Bindings) b) {
        return reinterpret_cast<device bfloat*>(const_cast<device qs_bf16*>(b.qs__op_q));
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE device bfloat* kPtr(QS_CONST_REF(Bindings) b) {
        return reinterpret_cast<device bfloat*>(const_cast<device qs_bf16*>(b.qs__op_k));
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE device bfloat* wPtr(QS_CONST_REF(Bindings) b) {
        return reinterpret_cast<device bfloat*>(const_cast<device qs_bf16*>(b.qs__op_w));
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE device bfloat* uPtr(QS_CONST_REF(Bindings) b) {
        return reinterpret_cast<device bfloat*>(const_cast<device qs_bf16*>(b.qs__op_u));
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE device bfloat* aPtr(QS_CONST_REF(Bindings) b) {
        return reinterpret_cast<device bfloat*>(const_cast<device qs_bf16*>(b.qs__op_a));
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE const device float* gCumPtr(QS_CONST_REF(Bindings) b) {
        return reinterpret_cast<const device float*>(b.qs__op_g_cum);
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE float loadStateIn(QS_CONST_REF(Bindings) b, size_t idx) {
        if constexpr (StateIsF32) {
            return reinterpret_cast<const device float*>(b.qs__op_state_in)[idx];
        } else {
            return float(reinterpret_cast<const device bfloat*>(b.qs__op_state_in)[idx]);
        }
    }
#endif
};

struct GdnWyStateOutBf16NoInitLoader {
    typedef GdnWyStateOutLoader<false, false, 8, 4, 0> Impl;
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) { return Impl::apply(ctx); }
};

struct GdnWyStateOutBf16InitLoader {
    typedef GdnWyStateOutLoader<false, true, 8, 4, 0> Impl;
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) { return Impl::apply(ctx); }
};

struct GdnWyStateOutF32NoInitLoader {
    typedef GdnWyStateOutLoader<true, false, 8, 4, 0> Impl;
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) { return Impl::apply(ctx); }
};

struct GdnWyStateOutF32InitLoader {
    typedef GdnWyStateOutLoader<true, true, 8, 4, 0> Impl;
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) { return Impl::apply(ctx); }
};

struct GdnWyStateOutF32NoInitSmem10kLoader {
    typedef GdnWyStateOutLoader<true, false, 8, 4, 1> Impl;
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) { return Impl::apply(ctx); }
};

struct GdnWyStateOutF32NoInitDv4Nsg8Loader {
    typedef GdnWyStateOutLoader<true, false, 4, 8, 0> Impl;
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) { return Impl::apply(ctx); }
};

template <bool StateIsF32, bool SOutTail>
struct GdnWyStateOutStore {
    QS_STATIC_CONSTEXPR bool kSOutTail = SOutTail;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(float v, QS_CONST_REF(CtxT) ctx) {
        const qs_bf16 out = qs_f32_to_bf16_rne(v);
        ctx.qs__op_y[(size_t)ctx.row_idx * 4096u + (size_t)ctx.col_idx] = out;
        return out;
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE device bfloat* yPtr(QS_CONST_REF(Bindings) b) {
        return reinterpret_cast<device bfloat*>(b.qs__op_y);
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void storeStateOut(QS_CONST_REF(Bindings) b, size_t idx, float val) {
        if constexpr (StateIsF32) {
            reinterpret_cast<device float*>(b.qs__op_state_out)[idx] = val;
        } else {
            reinterpret_cast<device bfloat*>(b.qs__op_state_out)[idx] = bfloat(val);
        }
    }
#endif
};

struct GdnWyStateOutBf16AlignedStore {
    typedef GdnWyStateOutStore<false, false> Impl;
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(float v, QS_CONST_REF(CtxT) ctx) { return Impl::apply(v, ctx); }
};

struct GdnWyStateOutBf16TailStore {
    typedef GdnWyStateOutStore<false, true> Impl;
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(float v, QS_CONST_REF(CtxT) ctx) { return Impl::apply(v, ctx); }
};

struct GdnWyStateOutF32AlignedStore {
    typedef GdnWyStateOutStore<true, false> Impl;
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(float v, QS_CONST_REF(CtxT) ctx) { return Impl::apply(v, ctx); }
};

struct GdnWyStateOutF32TailStore {
    typedef GdnWyStateOutStore<true, true> Impl;
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(float v, QS_CONST_REF(CtxT) ctx) { return Impl::apply(v, ctx); }
};

} // namespace qs_hooks

namespace qs_cores {

template <typename StoreT>
struct qs_gdn_wy_state_out_unwrap_store {
    typedef StoreT type;
};

template <typename Pro, typename Mid, typename Epi>
struct qs_gdn_wy_state_out_unwrap_store<::QsChain<Pro, Mid, Epi>> {
    typedef Epi type;
};

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
// Always-inline held-mask helper (mirrors src/mpp.metal::tnx_held_mask without modifying src/;
// Metal 4.0 AIR lint rejects unintended outlines when mpp.metal's non-always_inline wrapper outlines).
template <int CAP, typename C>
static QS_DEVICE QS_FORCEINLINE ulong qs_gdn_wy_so_held_mask(thread C& c, thread bool& over) {
    static_assert(CAP <= 64, "one bit an element");
    over = over || short(c.get_capacity()) > CAP;
    ulong m = 0;
#pragma clang loop unroll(full)
    for (short i = 0; i < CAP; i++) m |= tnx_held(c, i) ? (1ul << i) : 0ul;
    return m;
}
#endif

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
template <int DvRows, int UStageMode>
struct WyStateOutSmem {
    bfloat tg_h[DvRows * TNX_GDN_DK];
    bfloat tg_vn[TNX_GDN_CHUNK_BT * DvRows];
    bfloat tg_vn_dec[TNX_GDN_CHUNK_BT * DvRows];
};

template <int DvRows>
struct WyStateOutSmem<DvRows, 1> {
    bfloat tg_h[DvRows * TNX_GDN_DK];
    bfloat tg_vn[TNX_GDN_CHUNK_BT * DvRows];
    bfloat tg_vn_dec[TNX_GDN_CHUNK_BT * DvRows];
    bfloat tg_u[TNX_GDN_CHUNK_BT * DvRows];
};
#endif

struct GdnWyStateOutV6Dv8Core {
    template <typename Binding>
    static constexpr qs_u32 smem_bytes() {
        typedef typename Binding::in_t::Impl InLoader;
        return qs_u32(InLoader::kSmemBytes);
    }

    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b_args,
        QS_PARAM_REF(Params) p,
        QS_SHARED_PTR(qs_u8) qs__tg_smem
        QS_METAL_MIN_ATTRS
    ) {
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
        typedef typename Binding::in_t::Impl InLoader;
        typedef typename qs_gdn_wy_state_out_unwrap_store<typename Binding::store_t>::type::Impl Store;

        constexpr int HK = InLoader::kHk;
        constexpr int HV = InLoader::kHv;
        constexpr int DK = TNX_GDN_DK;
        constexpr int DV = TNX_GDN_DV;
        constexpr int BT = TNX_GDN_CHUNK_BT;
        constexpr int DV_SPLIT = InLoader::kDvSplit;
        constexpr int DV_ROWS = DV / DV_SPLIT; // 16 (DV_SPLIT=8) or 32 (DV_SPLIT=4)
        constexpr int NSG = InLoader::kSerialNsg; // 4 or 8
        constexpr int U_STAGE_MODE = InLoader::kUStageMode;
        constexpr int TG_THREADS = NSG * 32; // 128 or 256
        constexpr int QK_ROW_STRIDE = HK * DK;
        constexpr uint DV_SHIFT = (DV_SPLIT == 8) ? 3u : 2u;
        constexpr uint DV_MASK = uint(DV_SPLIT - 1);

        const uint gx = QS_BLOCK_IDX_X();
        const int b = (int)QS_BLOCK_IDX_Y();
        const uint sg = QS_HW_WARP_ID();
        const uint lane = QS_HW_LANE_ID();
        const uint tid = sg * 32u + lane;
        (void)tid;

        const int n_chunks = (int)p.qs__op_n_chunks;
        const int S_qk = n_chunks * BT;
        const int S_out = Store::kSOutTail ? (int)p.qs__op_seq_len : S_qk;

        const uint hv_u = gx >> DV_SHIFT;
        const uint dv_blk_u = gx & DV_MASK;
        const int hv = int(hv_u);
        const int dv0 = int(dv_blk_u) * DV_ROWS;
        const int hk = int(hv_u / uint(HV / HK));

        const size_t st_base = ((size_t(b) * size_t(HV) + size_t(hv)) * size_t(DV) + size_t(dv0)) * size_t(DK);
        const size_t wuk_head = (size_t(b) * size_t(HV) + size_t(hv)) * size_t(n_chunks) * size_t(BT) * size_t(DK);
        const size_t a_head = (size_t(b) * size_t(HV) + size_t(hv)) * size_t(n_chunks) * size_t(BT) * size_t(BT);
        const size_t gc_head = (size_t(b) * size_t(HV) + size_t(hv)) * size_t(n_chunks) * size_t(BT);

        typedef WyStateOutSmem<DV_ROWS, U_STAGE_MODE> StateOutSmem;
        static_assert(sizeof(StateOutSmem) == size_t(InLoader::kSmemBytes), "StateOutSmem must match InLoader::kSmemBytes");
        threadgroup StateOutSmem& smem = *reinterpret_cast<threadgroup StateOutSmem*>(qs__tg_smem);

        constexpr auto upd_desc = matmul2d_descriptor(DV_ROWS, 128, 64, true, false, false, matmul2d_descriptor::mode::multiply_accumulate);
        matmul2d<upd_desc, execution_simdgroups<NSG>> op_upd;
        constexpr auto wh_desc = matmul2d_descriptor(64, DV_ROWS, 128, false, true, false, matmul2d_descriptor::mode::multiply);
        matmul2d<wh_desc, execution_simdgroups<NSG>> op_wh;
        constexpr auto av_desc = matmul2d_descriptor(64, DV_ROWS, 64, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
        matmul2d<av_desc, execution_simdgroups<NSG>> op_av;

        threadgroup bfloat* const p_tg_h = smem.tg_h;
        threadgroup bfloat* const p_tg_vn = smem.tg_vn;
        threadgroup bfloat* const p_tg_vn_dec = smem.tg_vn_dec;

        device bfloat* const q = InLoader::qPtr(b_args);
        device bfloat* const k = InLoader::kPtr(b_args);
        device bfloat* const w = InLoader::wPtr(b_args);
        device bfloat* const u = InLoader::uPtr(b_args);
        device bfloat* const a = InLoader::aPtr(b_args);
        const device float* const g_cum = InLoader::gCumPtr(b_args);
        device bfloat* const y = Store::yPtr(b_args);

        metal::tensor<threadgroup bfloat, metal::dextents<int32_t, 2>, metal::tensor_inline> tH_tg(
            p_tg_h, metal::dextents<int32_t, 2>(128, DV_ROWS), metal::array<int32_t, 2>({1, 128}));
        metal::tensor<threadgroup bfloat, metal::dextents<int32_t, 2>, metal::tensor_inline> tVN_tg(
            p_tg_vn, metal::dextents<int32_t, 2>(DV_ROWS, 64), metal::array<int32_t, 2>({1, DV_ROWS}));
        metal::tensor<threadgroup bfloat, metal::dextents<int32_t, 2>, metal::tensor_inline> tVNdec_tg(
            p_tg_vn_dec, metal::dextents<int32_t, 2>(DV_ROWS, 64), metal::array<int32_t, 2>({1, DV_ROWS}));
        metal::tensor<device bfloat, metal::dextents<int32_t, 2>, metal::tensor_inline> tK_dummy(
            k, metal::dextents<int32_t, 2>(128, 64), metal::array<int32_t, 2>({1, QK_ROW_STRIDE}));
        metal::tensor<device bfloat, metal::dextents<int32_t, 2>, metal::tensor_inline> tW_dummy(
            w, metal::dextents<int32_t, 2>(128, 64), metal::array<int32_t, 2>({1, 128}));
        metal::tensor<device bfloat, metal::dextents<int32_t, 2>, metal::tensor_inline> tA_dummy(
            a, metal::dextents<int32_t, 2>(64, 64), metal::array<int32_t, 2>({1, 64}));

        auto c_H = op_upd.template get_destination_cooperative_tensor<decltype(tVNdec_tg), decltype(tK_dummy), float>();
        constexpr int H_CAP = (DV_ROWS * 128) / TG_THREADS;
        constexpr int WH_CAP = (64 * DV_ROWS) / TG_THREADS;
        bool over_h = false, over_wh = false, over_av = false;
        ulong hm_h = 0, hm_wh = 0, hm_av = 0;
        {
            auto c_wh_probe = op_wh.template get_destination_cooperative_tensor<decltype(tW_dummy), decltype(tH_tg), float>();
            auto c_av_probe = op_av.template get_destination_cooperative_tensor<decltype(tA_dummy), decltype(tVN_tg), float>();
            hm_h = qs_gdn_wy_so_held_mask<H_CAP>(c_H, over_h);
            hm_wh = qs_gdn_wy_so_held_mask<WH_CAP>(c_wh_probe, over_wh);
            hm_av = qs_gdn_wy_so_held_mask<WH_CAP>(c_av_probe, over_av);
        }

        if constexpr (!InLoader::kHasSsmInit) {
            TNX_FOR_HELD_V(c_H, i) c_H[i] = 0.0f;
        } else {
            TNX_FOR_HELD(c_H, i, row, col) {
                c_H[i] = InLoader::loadStateIn(b_args, st_base + size_t(row) * 128u + size_t(col));
            }
        }

        auto store_y = [&](int chunk_idx, size_t yb, thread auto& c_av_ref) __attribute__((always_inline)) {
            if (chunk_idx * 64 + 64 <= S_out) {
                auto d_y = op_av.template get_destination_cooperative_tensor<decltype(tA_dummy), decltype(tVN_tg), bfloat>();
                if (!over_av && hm_av == TNX_FULL_MASK(WH_CAP)) {
#pragma clang loop unroll(full)
                    for (short i = 0; i < short(WH_CAP); ++i) d_y[i] = bfloat(c_av_ref[i]);
                } else {
                    TNX_FOR_HELD_V(c_av_ref, i) d_y[i] = bfloat(c_av_ref[i]);
                }
                metal::tensor<device bfloat, metal::dextents<int32_t, 2>, metal::tensor_inline> outY(
                    y + yb, metal::dextents<int32_t, 2>(DV_ROWS, 64), metal::array<int32_t, 2>({1, HV * 128}));
                d_y.store(outY);
            } else {
                const int valid_rows = S_out - chunk_idx * 64;
                if (!over_av && hm_av == TNX_FULL_MASK(WH_CAP)) {
#pragma clang loop unroll(full)
                    TNX_FOR_ALL_IN(WH_CAP, c_av_ref, i, row, col) {
                        if (row < valid_rows) y[yb + size_t(row) * size_t(HV) * 128u + size_t(col)] = bfloat(c_av_ref[i]);
                    }
                } else {
                    TNX_FOR_HELD(c_av_ref, i, row, col) {
                        if (row < valid_rows) y[yb + size_t(row) * size_t(HV) * 128u + size_t(col)] = bfloat(c_av_ref[i]);
                    }
                }
            }
        };

        uint4 u_pref = uint4(0u);
        if constexpr (U_STAGE_MODE == 1) {
            const uint u_r = tid >> 1;
            const uint u_c8 = (tid & 1u) << 3;
            if (0 < n_chunks) {
                u_pref = *reinterpret_cast<const device uint4*>(u + wuk_head + size_t(u_r) * 128u + size_t(dv0) + size_t(u_c8));
            }
        } else {
            (void)u_pref;
        }

        // 2-barrier-per-chunk loop (disjoint tg_h, tg_vn, tg_vn_dec [and tg_u when U_STAGE_MODE==1]):
        //   - tg_h:      written before B1 -> read by op_wh between B1..B2 -> next written after B2 (c+1)
        //   - tg_u:      written before B1 -> read between B1..B2          -> next written after B2 (c+1)
        //   - tg_vn:     written between B1..B2 -> read by op_av after B2  -> next written after B1 (c+1)
        //   - tg_vn_dec: written between B1..B2 -> read by op_upd after B2 -> next written after B1 (c+1)
        for (int c = 0; c < n_chunks; ++c) {
            const size_t wuk_off = wuk_head + size_t(c) * 64u * 128u;
            const size_t a_off = a_head + size_t(c) * 64u * 64u;
            const size_t gc_off = gc_head + size_t(c) * 64u;
            const size_t qk_base = ((size_t(b) * size_t(S_qk) + size_t(c) * 64u) * size_t(HK) * 128u + size_t(hk) * 128u);
            const size_t y_base = (size_t(b) * size_t(S_out) + size_t(c) * 64u) * size_t(HV) * 128u + size_t(hv) * 128u + size_t(dv0);

            metal::tensor<device bfloat, metal::dextents<int32_t, 2>, metal::tensor_inline> tW(
                w + wuk_off, metal::dextents<int32_t, 2>(128, 64), metal::array<int32_t, 2>({1, 128}));
            metal::tensor<device bfloat, metal::dextents<int32_t, 2>, metal::tensor_inline> tQ(
                q + qk_base, metal::dextents<int32_t, 2>(128, 64), metal::array<int32_t, 2>({1, QK_ROW_STRIDE}));
            metal::tensor<device bfloat, metal::dextents<int32_t, 2>, metal::tensor_inline> tA(
                a + a_off, metal::dextents<int32_t, 2>(64, 64), metal::array<int32_t, 2>({1, 64}));

            {
                auto d_H = op_upd.template get_destination_cooperative_tensor<decltype(tVNdec_tg), decltype(tK_dummy), bfloat>();
                if (!over_h && hm_h == TNX_FULL_MASK(H_CAP)) {
#pragma clang loop unroll(full)
                    for (short i = 0; i < short(H_CAP); ++i) d_H[i] = bfloat(c_H[i]);
                } else {
                    TNX_FOR_HELD_V(c_H, i) d_H[i] = bfloat(c_H[i]);
                }
                d_H.store(tH_tg);
            }

            auto d_u = op_wh.template get_destination_cooperative_tensor<decltype(tW), decltype(tH_tg), bfloat>();
            if constexpr (U_STAGE_MODE == 1) {
                (void)d_u;
                const uint u_r = tid >> 1;
                const uint u_c8 = (tid & 1u) << 3;
                *reinterpret_cast<threadgroup uint4*>(smem.tg_u + size_t(u_r) * 16u + size_t(u_c8)) = u_pref;
            } else {
                metal::tensor<device bfloat, metal::dextents<int32_t, 2>, metal::tensor_inline> tU(
                    u + wuk_off + size_t(dv0), metal::dextents<int32_t, 2>(DV_ROWS, 64), metal::array<int32_t, 2>({1, 128}));
                d_u.load(tU);
            }

            const float gc0 = g_cum[gc_off + size_t(lane)];
            const float gc1 = g_cum[gc_off + 32u + size_t(lane)];
            const float gc_last = metal::simd_broadcast(gc1, ushort(31));
            constexpr float LOG2E_V6 = 1.4426950408889634f;
            const float gc0_l2 = gc0 * LOG2E_V6;
            const float gc1_l2 = gc1 * LOG2E_V6;
            const float gc_last_l2 = gc_last * LOG2E_V6;
            const float eg0 = metal::fast::exp2(gc0_l2);
            const float eg1 = metal::fast::exp2(gc1_l2);
            const float ed0 = metal::fast::exp2(gc_last_l2 - gc0_l2);
            const float ed1 = metal::fast::exp2(gc_last_l2 - gc1_l2);
            const float decay_last = metal::simd_broadcast(eg1, ushort(31));

            metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);

            auto c_av = op_av.template get_destination_cooperative_tensor<decltype(tA), decltype(tVN_tg), float>();
            {
                auto c_wh = op_wh.template get_destination_cooperative_tensor<decltype(tW), decltype(tH_tg), float>();
                auto c_qh = op_wh.template get_destination_cooperative_tensor<decltype(tQ), decltype(tH_tg), float>();
                op_wh.run(tW, tH_tg, c_wh);
                op_wh.run(tQ, tH_tg, c_qh);
                auto d_vn = op_wh.template get_destination_cooperative_tensor<decltype(tW), decltype(tH_tg), bfloat>();
                auto d_vn_dec = op_wh.template get_destination_cooperative_tensor<decltype(tW), decltype(tH_tg), bfloat>();
                if (metal::simd_all(!over_wh && hm_wh == TNX_FULL_MASK(WH_CAP))) {
#pragma clang loop unroll(full)
                    TNX_FOR_ALL_IN(WH_CAP, c_wh, i, row, col) {
                        const float ed_lo = metal::simd_shuffle(ed0, ushort(row & 31));
                        const float ed_hi = metal::simd_shuffle(ed1, ushort(row & 31));
                        const float dec = (row < 32) ? ed_lo : ed_hi;
                        float u_val;
                        if constexpr (U_STAGE_MODE == 1) {
                            u_val = float(smem.tg_u[row * DV_ROWS + col]);
                        } else {
                            (void)col;
                            u_val = float(d_u[i]);
                        }
                        const float vn_val = u_val - c_wh[i];
                        d_vn[i] = bfloat(vn_val);
                        d_vn_dec[i] = bfloat(vn_val * dec);
                    }
                } else {
                    TNX_FOR_HELD(c_wh, i, row, col) {
                        const float dec = metal::fast::exp2((gc_last - g_cum[gc_off + size_t(row)]) * 1.4426950408889634f);
                        float u_val;
                        if constexpr (U_STAGE_MODE == 1) {
                            u_val = float(smem.tg_u[row * DV_ROWS + col]);
                        } else {
                            (void)col;
                            u_val = float(d_u[i]);
                        }
                        const float vn_val = u_val - c_wh[i];
                        d_vn[i] = bfloat(vn_val);
                        d_vn_dec[i] = bfloat(vn_val * dec);
                    }
                }
                d_vn.store(tVN_tg);
                d_vn_dec.store(tVNdec_tg);
                if (metal::simd_all(!over_wh && hm_wh == TNX_FULL_MASK(WH_CAP) && !over_av && hm_av == TNX_FULL_MASK(WH_CAP))) {
#pragma clang loop unroll(full)
                    TNX_FOR_ALL_IN(WH_CAP, c_qh, i, row, col) {
                        (void)col;
                        const float eg_lo = metal::simd_shuffle(eg0, ushort(row & 31));
                        const float eg_hi = metal::simd_shuffle(eg1, ushort(row & 31));
                        const float eg = (row < 32) ? eg_lo : eg_hi;
                        c_av[i] = c_qh[i] * eg;
                    }
                } else {
                    TNX_FOR_HELD(c_qh, i, row, col) {
                        (void)col;
                        c_qh[i] *= metal::fast::exp2(g_cum[gc_off + size_t(row)] * 1.4426950408889634f);
                    }
                    TNX_FOR_HELD_V(c_av, i) c_av[i] = c_qh[i];
                }
            }
            metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);

            if constexpr (U_STAGE_MODE == 1) {
                if (c + 1 < n_chunks) {
                    const uint u_r = tid >> 1;
                    const uint u_c8 = (tid & 1u) << 3;
                    const int nc = c + 1;
                    u_pref = *reinterpret_cast<const device uint4*>(
                        u + wuk_head + size_t(nc) * 64u * 128u + size_t(u_r) * 128u + size_t(dv0) + size_t(u_c8));
                }
            }
            op_av.run(tA, tVN_tg, c_av);
            metal::tensor<device bfloat, metal::dextents<int32_t, 2>, metal::tensor_inline> tK(
                k + qk_base, metal::dextents<int32_t, 2>(128, 64), metal::array<int32_t, 2>({1, QK_ROW_STRIDE}));
            if (!over_h && hm_h == TNX_FULL_MASK(H_CAP)) {
#pragma clang loop unroll(full)
                for (short i = 0; i < short(H_CAP); ++i) c_H[i] *= decay_last;
            } else {
                TNX_FOR_HELD_V(c_H, i) c_H[i] *= decay_last;
            }
            op_upd.run(tVNdec_tg, tK, c_H);
            store_y(c, y_base, c_av);
        }

        TNX_FOR_HELD(c_H, i, row, col) {
            Store::storeStateOut(b_args, st_base + size_t(row) * 128u + size_t(col), c_H[i]);
        }
#else
        (void)b_args;
        (void)p;
        (void)qs__tg_smem;
#endif
    }
};

} // namespace qs_cores

#endif // QS_GDN_WY_STATE_OUT_V6_DV8_CORE_QKH_HPP
