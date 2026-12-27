// SPDX-License-Identifier: Apache-2.0
// Extended Dense B256F Block-Fold Int8 NAX GEMM Core (`DenseInt8FoldExtCore`, `groups/dense_int8/`):
//   - Covers all 18 live-caller `gemm.metal` MODE 2 (`WROW == 0, FB == 256`) graphs:
//       * Small-M tiles (`32x32/32x64/64x32/64x64_sg4`): bf16, split-K f32, + `FinalDn` (64x32/64x64)
//       * Main tiles (`64x128/128x64_sg8`): bf16, f32, split-K f32 (128x64), + `FinalDn` (64x128/128x64)
//       * Wide tile (`256x64_sg8`): bf16, f32
//   - Calls `DenseInt8FoldCore::run_fold_tile` directly (zero duplicated MMA/fold loop).
//   - Standalone header: served `dense_int8` and F4-A shaders do not include it, keeping their
//     Metal 4.0 LLVM AIR 100% byte-identical.

#ifndef QS_DENSE_INT8_FOLD_EXT_CORE_QKH_HPP
#define QS_DENSE_INT8_FOLD_EXT_CORE_QKH_HPP

#include "dense_int8/dense_int8_rf_core.qkh.hpp"
#include "dense_int8/dense_int8_fold_core.qkh.hpp"

namespace qs_hooks {

template <int BM_V, int BN_V, int NSG_V, bool SPLIT_GT1_V>
struct DenseFoldExtLoaderImpl {
    QS_STATIC_CONSTEXPR int kBm = BM_V;
    QS_STATIC_CONSTEXPR int kBn = BN_V;
    QS_STATIC_CONSTEXPR int kNsg = NSG_V;
    QS_STATIC_CONSTEXPR int kSgB = 16;
    QS_STATIC_CONSTEXPR bool kSplitGt1 = SPLIT_GT1_V;
};

#define QS_DEFINE_FOLD_EXT_LOADER(NAME, BM_V, BN_V, NSG_V, SP_GT1) \
struct NAME { \
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true; \
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = true; \
    typedef DenseFoldExtLoaderImpl<BM_V, BN_V, NSG_V, SP_GT1> Impl; \
    template <typename CtxT> \
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) { return float(ctx.qs__op_x[0]); } \
};

QS_DEFINE_FOLD_EXT_LOADER(DenseFoldExt32x32Sg4Loader,    32,  32, 4, false)
QS_DEFINE_FOLD_EXT_LOADER(DenseFoldExt32x32Sg4SpLoader,  32,  32, 4, true)
QS_DEFINE_FOLD_EXT_LOADER(DenseFoldExt32x64Sg4SpLoader,  32,  64, 4, true)
QS_DEFINE_FOLD_EXT_LOADER(DenseFoldExt64x32Sg4Loader,    64,  32, 4, false)
QS_DEFINE_FOLD_EXT_LOADER(DenseFoldExt64x32Sg4SpLoader,  64,  32, 4, true)
QS_DEFINE_FOLD_EXT_LOADER(DenseFoldExt64x64Sg4Loader,    64,  64, 4, false)
QS_DEFINE_FOLD_EXT_LOADER(DenseFoldExt64x64Sg4SpLoader,  64,  64, 4, true)
QS_DEFINE_FOLD_EXT_LOADER(DenseFoldExt64x128Sg8Loader,   64, 128, 8, false)
QS_DEFINE_FOLD_EXT_LOADER(DenseFoldExt128x64Sg8Loader,  128,  64, 8, false)
QS_DEFINE_FOLD_EXT_LOADER(DenseFoldExt128x64Sg8SpLoader,128,  64, 8, true)
QS_DEFINE_FOLD_EXT_LOADER(DenseFoldExt256x64Sg8Loader,  256,  64, 8, false)
#undef QS_DEFINE_FOLD_EXT_LOADER

/// F32 cooperative-tensor + edge-tile store for `DenseInt8FoldExtCore` (caller: `applyHint8Block` f32).
struct DenseFoldF32Store {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(float v, QS_CONST_REF(CtxT) ctx) {
        ctx.qs__op_y[0] = v;
        return v;
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <int BM_V, int BN_V, int CAP_V, typename OpT, typename AT, typename BT, typename AccT, typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void store_tile(
        QS_CONST_REF(Bindings) b,
        thread OpT& op,
        thread const AT& a0,
        thread const BT& b0,
        ulong hm,
        bool all_held,
        bool over,
        thread AccT& acc,
        int m0,
        int n0,
        int rows,
        int cols,
        int m_rows,
        int n_cols
    ) {
        using namespace mpp::tensor_ops;
        (void)a0;
        (void)b0;
        auto dT = op.template get_destination_cooperative_tensor<AT, BT, float>();
        device float* y = b.qs__op_y;
        if (rows == BM_V && cols == BN_V) {
            if (all_held) {
#pragma clang loop unroll(full)
                for (short i_ = 0; i_ < CAP_V; ++i_) dT[i_] = acc[i_];
            } else {
#pragma clang loop unroll(full)
                TNX_FOR_HELD_IN_V(hm, CAP_V, i_) dT[i_] = acc[i_];
            }
            if (over) {
                TNX_FOR_HELD_V(dT, i_) dT[i_] = TNX_NAN;
            }
            tensor<device float, extents<int32_t, BN_V, BM_V>, tensor_inline> tC(
                y + size_t(uint(m0)) * size_t(uint(n_cols)) + size_t(uint(n0)),
                extents<int32_t, BN_V, BM_V>(),
                array<int32_t, 2>({1, n_cols})
            );
            dT.store(tC);
        } else if (over) {
            TNX_FOR_HELD(dT, i_, r_, c_) {
                const int n = n0 + c_;
                const int m = m0 + r_;
                if (m < m_rows && n < n_cols) y[size_t(uint(m)) * size_t(uint(n_cols)) + size_t(uint(n))] = TNX_NAN;
            }
        } else {
#pragma clang loop unroll(full)
            TNX_FOR_HELD_IN(hm, CAP_V, dT, i_, r_, c_) {
                const int n = n0 + c_;
                const int m = m0 + r_;
                if (m < m_rows && n < n_cols) y[size_t(uint(m)) * size_t(uint(n_cols)) + size_t(uint(n))] = acc[i_];
            }
        }
    }
#endif
};

/// Fused DET5 deferred-overflow + sigmoid-gated shared-expert epilogue (`TNX_FINAL_DN`, `gemm.metal:289-325`).
struct DenseFoldDet5DnBf16Store {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(float v, QS_CONST_REF(CtxT) ctx) {
        const qs_bf16 out = qs_f32_to_bf16_rne(v);
        ctx.qs__op_y[0] = out;
        return out;
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <int BM_V, int BN_V, int CAP_V, typename OpT, typename AT, typename BT, typename AccT, typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void store_tile(
        QS_CONST_REF(Bindings) b,
        thread OpT& op,
        thread const AT& a0,
        thread const BT& b0,
        ulong hm,
        bool all_held,
        bool over,
        thread AccT& acc,
        int m0,
        int n0,
        int rows,
        int cols,
        int m_rows,
        int n_cols
    ) {
        using namespace mpp::tensor_ops;
        (void)a0;
        (void)b0;
        (void)all_held;
        auto dT = op.template get_destination_cooperative_tensor<AT, BT, bfloat>();
        const uint st_dn = b.qs__op_dn_stat[0];
        const device int32_t* dn_acc = b.qs__op_dn_acc;
        const device uint32_t* dn_keys = b.qs__op_dn_keys;
        const device int32_t* dn_vals = b.qs__op_dn_vals;
        const device uint32_t* dn_bloom = b.qs__op_dn_bloom;
        const device bfloat* dn_gate = reinterpret_cast<const device bfloat*>(b.qs__op_dn_gate);

#pragma clang loop unroll(full)
        TNX_FOR_HELD_IN(hm, CAP_V, dT, i_, r_, c_) {
            const int rr = m0 + r_;
            const int cc = n0 + c_;
            if (rr < m_rows && cc < n_cols) {
                const uint off_dn = uint(rr) * uint(n_cols) + uint(cc);
                float routed_dn = float(dn_acc[off_dn]) * 0x1p-22f;
                if ((st_dn & 2u) != 0u) {
                    routed_dn = TNX_NAN;
                } else if ((st_dn & 1u) != 0u) {
                    const uint bit_dn = (off_dn >> 2u) & 131071u;
                    if ((dn_bloom[bit_dn >> 5u] & (1u << (bit_dn & 31u))) != 0u) {
                        const uint key_dn = off_dn + 1u;
                        uint slot_dn = (key_dn * 2654435761u) & 524287u;
                        for (uint p_dn = 0u; p_dn < 128u; ++p_dn) {
                            const uint found_dn = dn_keys[slot_dn];
                            if (found_dn == key_dn) {
                                routed_dn = metal::fma(float(dn_vals[slot_dn]), 32.0f, routed_dn);
                                break;
                            }
                            if (found_dn == 0u) break;
                            slot_dn = (slot_dn + 1u) & 524287u;
                        }
                    }
                }
                const float gate_dn = 1.0f / (1.0f + metal::exp(-float(dn_gate[rr])));
                dT[i_] = bfloat(metal::fma(float(bfloat(acc[i_])), gate_dn, routed_dn));
            } else {
                dT[i_] = bfloat(0);
            }
        }
        if (over) {
            TNX_FOR_HELD_V(dT, i_) dT[i_] = bfloat(TNX_NAN);
        }
        device bfloat* y = reinterpret_cast<device bfloat*>(b.qs__op_y);
        if (rows == BM_V && cols == BN_V) {
            tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tC(
                y + size_t(uint(m0)) * size_t(uint(n_cols)) + size_t(uint(n0)),
                dextents<int32_t, 2>(BN_V, BM_V),
                array<int32_t, 2>({1, n_cols})
            );
            dT.store(tC);
        } else {
            TNX_FOR_HELD(dT, i_, r_, c_) {
                const int n = n0 + c_;
                const int m = m0 + r_;
                if (m < m_rows && n < n_cols) y[size_t(uint(m)) * size_t(uint(n_cols)) + size_t(uint(n))] = dT[i_];
            }
        }
    }
#endif
};

} // namespace qs_hooks

namespace qs_cores {

/// Extended B256F (`WROW=0, FB=256`) block-fold core delegating to `DenseInt8FoldCore::run_fold_tile`.
struct DenseInt8FoldExtCore {
    template <typename Binding>
    static constexpr qs_u32 smem_bytes() {
        typedef typename Binding::in_t::Impl Loader;
        return qs_u32(Loader::kSgB) * qs_u32(Loader::kBm + Loader::kBn) * 4u;
    }

    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        QS_SHARED_PTR(qs_u8) smem_raw
        QS_METAL_MIN_ATTRS
    ) {
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
        using namespace mpp::tensor_ops;
        typedef typename Binding::in_t::Impl Loader;
        typedef typename Binding::store_t Store;

        constexpr int BM = Loader::kBm;
        constexpr int BN = Loader::kBn;
        constexpr int NSG = Loader::kNsg;
        constexpr int FB = 256;
        constexpr int CAP = (BM * BN) / (NSG * 32);
        static_assert(CAP <= 64, "DenseInt8FoldExtCore CAP must fit 64-bit held mask");
        static_assert(DenseInt8FoldExtCore::template smem_bytes<Binding>() <= 32768u, "DenseInt8FoldExtCore SMEM > 32 KiB");

        const int m_rows = int(p.qs__op_m_rows);
        const int n_cols = tnx_fc_di8_n;
        const int k_dim = tnx_fc_di8_k;
        const int split = tnx_fc_di8_split;
        const int kl = k_dim / split;
        const int tn_tot = (n_cols + BN - 1) / BN;
        const int tm_tot = (m_rows + BM - 1) / BM;
        const int swz_span = 1 << tnx_fc_di8_swz;
        const int grp = DenseInt8RfGemmCore::rf_imin(swz_span, tm_tot);
        const int tg_x = int(QS_BLOCK_IDX_X());
        // Signed 1D tile decode matching `src/kernels/gemm.metal` (`NO_DEAD_TG == 0`):
        // inline with unconditional `per_slice`/`ks`/`t` so Metal 4.0 hoists reciprocals
        // into `_agc.main.constant_program` with zero prologue bloat.
        int ks = 0;
        int tm;
        int tn;
        if (tnx_fc_di8_order2d) {
            const int gc = DenseInt8RfGemmCore::rf_imin(swz_span, tn_tot);
            const int bc = (tn_tot + gc - 1) / gc;
            const int per_slice = ((tm_tot + grp - 1) / grp) * grp * bc * gc;
            ks = tg_x / per_slice;
            const int t = tg_x % per_slice;
            const int blk = t / (grp * gc);
            const int w_ = t % (grp * gc);
            tm = (blk / bc) * grp + (w_ % grp);
            tn = (blk % bc) * gc + (w_ / grp);
        } else {
            const int per_slice = ((tm_tot + grp - 1) / grp) * grp * tn_tot;
            ks = tg_x / per_slice;
            const int t = tg_x % per_slice;
            const int gi = t / (grp * tn_tot);
            const int rr = t % (grp * tn_tot);
            tm = gi * grp + (rr % grp);
            tn = rr / grp;
        }
        if ((Loader::kSplitGt1 && ks >= split) || tm >= tm_tot || tn >= tn_tot) return;

        const int m0 = tm * BM;
        const int n0 = tn * BN;
        const int rows = DenseInt8RfGemmCore::rf_imin(BM, m_rows - m0);
        const int cols = DenseInt8RfGemmCore::rf_imin(BN, n_cols - n0);
        const int nb = kl / FB;
        const int sg_b = (nb <= 16) ? nb : 8;
        const int tid = int(QS_HW_WARP_ID()) * 32 + int(QS_HW_LANE_ID());

        threadgroup float* sx = reinterpret_cast<threadgroup float*>(smem_raw);
        threadgroup float* sw = sx + sg_b * BM;
        typedef ::qs_hooks::TgStagedFoldScaleSrc<BM, BN> ScaleSrc;
        typename ScaleSrc::Ctx sctx = { sx, sw };

        device int8_t* x_ptr = const_cast<device int8_t*>(reinterpret_cast<const device int8_t*>(b.qs__op_x)) + size_t(m0) * size_t(k_dim) + size_t(ks) * size_t(kl);
        device int8_t* w_ptr = const_cast<device int8_t*>(reinterpret_cast<const device int8_t*>(b.qs__op_w)) + size_t(n0) * size_t(k_dim) + size_t(ks) * size_t(kl);
        tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tA(x_ptr, dextents<int32_t, 2>(kl, rows), array<int32_t, 2>({1, k_dim}));
        tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tB(w_ptr, dextents<int32_t, 2>(kl, cols), array<int32_t, 2>({1, k_dim}));

        constexpr auto desc = matmul2d_descriptor(BM, BN, FB, false, true, false, matmul2d_descriptor::mode::multiply);
        matmul2d<desc, execution_simdgroups<NSG>> op;

        DenseInt8FoldCore::template run_fold_tile<BM, BN, NSG, FB, Loader::kSplitGt1, 0, true, ScaleSrc, Store>(
            b, op, tA, tB, sctx, sx, sw, ks, m0, n0, rows, cols, m_rows, n_cols, nb, tid, false);
#else
        (void)b;
        (void)p;
        (void)smem_raw;
#endif
    }
};

} // namespace qs_cores

#endif // QS_DENSE_INT8_FOLD_EXT_CORE_QKH_HPP
