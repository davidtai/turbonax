// SPDX-License-Identifier: Apache-2.0
// Composable Apple Metal 4.0 QSA NAX 16x32x128 INT8 Block Scorer (`QsaScoreI8NaxCore`) and hooks.
//
// Exact 0-ULP equivalence with verbatim `src/attention/qsa.metal` (`QSA_KERNEL == 12`,
// `tnx_qsa_score_i8`, `NSGVAL = 4`, `K12_MODE = 3`, `OUT_T = half`, served L263).
// Handles arbitrary `nb` including odd / non-multiple-of-32 `nb = 4431` cleanly via the scalar
// bounds-checked fallback in `QsaScoreHalfStore`.
//
// Uses `src/mpp.metal` (auto-prepended by `turbonax-fusion-gen`) with `execution_simdgroup`
// `16x32x128` `matmul2d<int8_t, int8_t, int32_t>`.
//
// Grid: `(nsh, ceil(rows / 64), 1)` threadgroups, TG: `(128, 1, 1)` (4 SGs), `smem = 4224 B`.
// Zero direct buffer accesses in core, `.mlx_safe`.

#ifndef QS_QSA_SCORE_I8_CORE_QKH_HPP
#define QS_QSA_SCORE_I8_CORE_QKH_HPP

#ifndef TNX_QSA_IDX_HEADS
#error "TNX_QSA_IDX_HEADS must be defined by turbonax-fusion-gen from groups/qsa/src/graphs.zig"
#endif
#ifndef TNX_QSA_IDX_DIM
#error "TNX_QSA_IDX_DIM must be defined by turbonax-fusion-gen from groups/qsa/src/graphs.zig"
#endif

static_assert(TNX_QSA_IDX_HEADS == 4, "QsaScoreI8NaxCore requires IDX_HEADS == 4");
static_assert(TNX_QSA_IDX_DIM == 128, "QsaScoreI8NaxCore requires IDX_DIM == 128");

namespace qs_hooks {

struct QsaScoreI8Loader {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;
    QS_STATIC_CONSTEXPR qs_u32 kNsg = 4u;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_i8 apply(QS_CONST_REF(CtxT) ctx) {
        return ctx.qs__op_q_q[(size_t)ctx.col_idx];
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE float load_q_scale(
        QS_CONST_REF(Bindings) b, size_t idx
    ) {
        return reinterpret_cast<const device float*>(b.qs__op_q_s)[idx];
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE uint4 load_pool_q_vec16(
        QS_CONST_REF(Bindings) b, uint blk, uint k_off
    ) {
        const device int8_t* pool_q = reinterpret_cast<const device int8_t*>(b.qs__op_pool_q);
        return *reinterpret_cast<const device uint4*>(pool_q + (size_t)blk * 128ul + (size_t)k_off);
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE float load_pool_scale(
        QS_CONST_REF(Bindings) b, uint blk
    ) {
        return reinterpret_cast<const device float*>(b.qs__op_pool_s)[blk];
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE device int8_t* q_head_ptr(
        QS_CONST_REF(Bindings) b, short h, uint q_tot_rows, uint q_row_off, uint qrow0
    ) {
        return const_cast<device int8_t*>(reinterpret_cast<const device int8_t*>(b.qs__op_q_q))
            + ((size_t)h * (size_t)q_tot_rows + (size_t)(q_row_off + qrow0)) * 128ul;
    }
#endif
};

struct QsaScoreHalfStore {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_f16 apply(float v, QS_CONST_REF(CtxT) ctx) {
#if defined(__METAL_VERSION__)
        qs_f16 out;
        out.bits = as_type<ushort>(half(v));
        ctx.qs__op_out[(size_t)ctx.col_idx] = out;
        return out;
#else
        (void)v;
        qs_f16 out;
        out.bits = 0u;
        ctx.qs__op_out[(size_t)ctx.col_idx] = out;
        return out;
#endif
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void store_tile(
        QS_CONST_REF(Bindings) b,
        uint qr0,
        uint qr1,
        uint rows,
        uint nb,
        uint n0,
        uint c0,
        uint c1,
        float4 acc0,
        float4 acc1,
        float4 acc2,
        float4 acc3
    ) {
        device half* out = reinterpret_cast<device half*>(b.qs__op_out);
        const bool out_vec = (n0 + 32u <= nb) && ((nb & 3u) == 0u) &&
            ((reinterpret_cast<ulong>(out) & (sizeof(metal::vec<half, 4>) - 1ul)) == 0ul);
        if (qr0 < rows) {
            if (out_vec) {
                *reinterpret_cast<device metal::vec<half, 4>*>(out + (ulong)qr0 * (ulong)nb + c0) =
                    metal::vec<half, 4>(half(acc0.x), half(acc0.y), half(acc0.z), half(acc0.w));
                *reinterpret_cast<device metal::vec<half, 4>*>(out + (ulong)qr0 * (ulong)nb + c1) =
                    metal::vec<half, 4>(half(acc2.x), half(acc2.y), half(acc2.z), half(acc2.w));
            } else {
                if (c0 + 0u < nb) out[(ulong)qr0 * (ulong)nb + c0 + 0u] = half(acc0.x);
                if (c1 + 0u < nb) out[(ulong)qr0 * (ulong)nb + c1 + 0u] = half(acc2.x);
                if (c0 + 1u < nb) out[(ulong)qr0 * (ulong)nb + c0 + 1u] = half(acc0.y);
                if (c1 + 1u < nb) out[(ulong)qr0 * (ulong)nb + c1 + 1u] = half(acc2.y);
                if (c0 + 2u < nb) out[(ulong)qr0 * (ulong)nb + c0 + 2u] = half(acc0.z);
                if (c1 + 2u < nb) out[(ulong)qr0 * (ulong)nb + c1 + 2u] = half(acc2.z);
                if (c0 + 3u < nb) out[(ulong)qr0 * (ulong)nb + c0 + 3u] = half(acc0.w);
                if (c1 + 3u < nb) out[(ulong)qr0 * (ulong)nb + c1 + 3u] = half(acc2.w);
            }
        }
        if (qr1 < rows) {
            if (out_vec) {
                *reinterpret_cast<device metal::vec<half, 4>*>(out + (ulong)qr1 * (ulong)nb + c0) =
                    metal::vec<half, 4>(half(acc1.x), half(acc1.y), half(acc1.z), half(acc1.w));
                *reinterpret_cast<device metal::vec<half, 4>*>(out + (ulong)qr1 * (ulong)nb + c1) =
                    metal::vec<half, 4>(half(acc3.x), half(acc3.y), half(acc3.z), half(acc3.w));
            } else {
                if (c0 + 0u < nb) out[(ulong)qr1 * (ulong)nb + c0 + 0u] = half(acc1.x);
                if (c1 + 0u < nb) out[(ulong)qr1 * (ulong)nb + c1 + 0u] = half(acc3.x);
                if (c0 + 1u < nb) out[(ulong)qr1 * (ulong)nb + c0 + 1u] = half(acc1.y);
                if (c1 + 1u < nb) out[(ulong)qr1 * (ulong)nb + c1 + 1u] = half(acc3.y);
                if (c0 + 2u < nb) out[(ulong)qr1 * (ulong)nb + c0 + 2u] = half(acc1.z);
                if (c1 + 2u < nb) out[(ulong)qr1 * (ulong)nb + c1 + 2u] = half(acc3.z);
                if (c0 + 3u < nb) out[(ulong)qr1 * (ulong)nb + c0 + 3u] = half(acc1.w);
                if (c1 + 3u < nb) out[(ulong)qr1 * (ulong)nb + c1 + 3u] = half(acc3.w);
            }
        }
    }
#endif
};

} // namespace qs_hooks

namespace qs_cores {

struct QsaScoreI8NaxCore {
    template <typename Binding>
    static constexpr qs_u32 smem_bytes() {
        // tile[32 * 128] int8 (4096 B) + ps_tile[32] float (128 B) = 4224 B (16-B aligned).
        return 4096u + 128u;
    }

    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        QS_SHARED_PTR(qs_u8) smem
        QS_METAL_MIN_ATTRS
    ) {
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
        typedef typename Binding::in_t Loader;
        typedef typename Binding::store_t Store;

        constexpr uint NSG = Loader::kNsg;
        constexpr uint TGN = NSG * 32u;
        constexpr uint PREF_N = 256u / TGN;
        static_assert(256u % TGN == 0u, "QsaScoreI8NaxCore requires TGN dividing 256");

        constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
            16, 32, 128, false, true, false,
            mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
        mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;

        threadgroup int8_t* tile = reinterpret_cast<threadgroup int8_t*>(smem);
        threadgroup float* ps_tile = reinterpret_cast<threadgroup float*>(smem + 4096u);

        const uint q_tot_rows = p.qs__op_q_tot_rows;
        const uint q_row_off = p.qs__op_q_row_off;
        const uint nb = p.qs__op_nb;
        const uint rows = p.qs__op_rows;
        const uint nsh = p.qs__op_nsh;
        const long causal_off = (long)p.qs__op_causal_off;
        const long causal_ratio = (long)p.qs__op_causal_ratio;

        const uint sg = QS_HW_WARP_ID();
        const uint lane = QS_HW_LANE_ID();
        const uint tid = sg * 32u + lane;
        const uint rg = QS_BLOCK_IDX_Y();
        const uint gsh = QS_BLOCK_IDX_X();
        const uint nslab = (nb + 31u) / 32u;
        const uint tg_qrow0 = rg * (NSG * 16u);
        const uint qrow0 = tg_qrow0 + sg * 16u;
        const long tg_causal_lim = causal_off + (long)(tg_qrow0 + NSG * 16u);
        const long sg_causal_lim = causal_off + (long)(qrow0 + 16u);

        const short qid = short(lane >> 2u);
        const short fm = (qid & 4) | (short(lane >> 1u) & 3);
        const short fn = ((qid & 2) | short(lane & 1u)) * 4;
        const uint qr0 = qrow0 + uint(fm);
        const uint qr1 = qrow0 + uint(fm + 8);

        const float qs0_0 = (qr0 < rows) ? Loader::load_q_scale(b, 0ul * (size_t)q_tot_rows + (size_t)(q_row_off + qr0)) : 0.0f;
        const float qs0_1 = (qr1 < rows) ? Loader::load_q_scale(b, 0ul * (size_t)q_tot_rows + (size_t)(q_row_off + qr1)) : 0.0f;
        const float qs1_0 = (qr0 < rows) ? Loader::load_q_scale(b, 1ul * (size_t)q_tot_rows + (size_t)(q_row_off + qr0)) : 0.0f;
        const float qs1_1 = (qr1 < rows) ? Loader::load_q_scale(b, 1ul * (size_t)q_tot_rows + (size_t)(q_row_off + qr1)) : 0.0f;
        const float qs2_0 = (qr0 < rows) ? Loader::load_q_scale(b, 2ul * (size_t)q_tot_rows + (size_t)(q_row_off + qr0)) : 0.0f;
        const float qs2_1 = (qr1 < rows) ? Loader::load_q_scale(b, 2ul * (size_t)q_tot_rows + (size_t)(q_row_off + qr1)) : 0.0f;
        const float qs3_0 = (qr0 < rows) ? Loader::load_q_scale(b, 3ul * (size_t)q_tot_rows + (size_t)(q_row_off + qr0)) : 0.0f;
        const float qs3_1 = (qr1 < rows) ? Loader::load_q_scale(b, 3ul * (size_t)q_tot_rows + (size_t)(q_row_off + qr1)) : 0.0f;
        const float4 qs_r0 = float4(qs0_0, qs1_0, qs2_0, qs3_0);
        const float4 qs_r1 = float4(qs0_1, qs1_1, qs2_1, qs3_1);

        metal::tensor<threadgroup int8_t, metal::extents<int, 128, 32>, metal::tensor_inline> Pt0(
            tile, metal::extents<int, 128, 32>(), metal::array<int, 2>({1, 128}));
        auto p_sl0 = Pt0.template slice<128, 32>(0, 0);

        auto qA = op.template get_left_input_cooperative_tensor<int8_t, int8_t, int32_t>();
        auto ct_c = op.template get_destination_cooperative_tensor<
            metal::remove_addrspace_t<decltype(qA)>, decltype(p_sl0), int32_t>();
        const int rem_r = (qrow0 < rows) ? int(rows - qrow0) : 0;

        static_assert(PREF_N == 2u, "QsaScoreI8NaxCore expects NSG=4 (PREF_N=2)");
        uint4 pool_pref0 = uint4(0u);
        uint4 pool_pref1 = uint4(0u);
        float ps_pref = 0.0f;
        if (gsh < nslab) {
            const uint n0_init = gsh * 32u;
            if (!(causal_ratio > 0L && (long)n0_init * causal_ratio >= tg_causal_lim)) {
                const uint idx0 = tid;
                const uint idx1 = tid + TGN;
                pool_pref0 = ((n0_init + (idx0 >> 3u)) < nb)
                    ? Loader::load_pool_q_vec16(b, n0_init + (idx0 >> 3u), (idx0 & 7u) * 16u)
                    : uint4(0u);
                pool_pref1 = ((n0_init + (idx1 >> 3u)) < nb)
                    ? Loader::load_pool_q_vec16(b, n0_init + (idx1 >> 3u), (idx1 & 7u) * 16u)
                    : uint4(0u);
                if (tid < 32u) {
                    ps_pref = ((n0_init + tid) < nb) ? Loader::load_pool_scale(b, n0_init + tid) : 0.0f;
                }
            }
        }

        for (uint sl = gsh; sl < nslab; sl += nsh) {
            const uint n0 = sl * 32u;
            if (causal_ratio > 0L && (long)n0 * causal_ratio >= tg_causal_lim) break;

            if (sl != gsh) metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
            *reinterpret_cast<threadgroup uint4*>(tile + (tid >> 3u) * 128u + (tid & 7u) * 16u) = pool_pref0;
            *reinterpret_cast<threadgroup uint4*>(tile + ((tid + TGN) >> 3u) * 128u + ((tid + TGN) & 7u) * 16u) = pool_pref1;
            if (tid < 32u) {
                ps_tile[tid] = ps_pref;
            }
            metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);

            const uint next_sl = sl + nsh;
            if (next_sl < nslab) {
                const uint next_n0 = next_sl * 32u;
                if (!(causal_ratio > 0L && (long)next_n0 * causal_ratio >= tg_causal_lim)) {
                    const uint idx0 = tid;
                    const uint idx1 = tid + TGN;
                    pool_pref0 = ((next_n0 + (idx0 >> 3u)) < nb)
                        ? Loader::load_pool_q_vec16(b, next_n0 + (idx0 >> 3u), (idx0 & 7u) * 16u)
                        : uint4(0u);
                    pool_pref1 = ((next_n0 + (idx1 >> 3u)) < nb)
                        ? Loader::load_pool_q_vec16(b, next_n0 + (idx1 >> 3u), (idx1 & 7u) * 16u)
                        : uint4(0u);
                    if (tid < 32u) {
                        ps_pref = ((next_n0 + tid) < nb) ? Loader::load_pool_scale(b, next_n0 + tid) : 0.0f;
                    }
                }
            }

            if (qrow0 >= rows) continue;
            if (causal_ratio > 0L && (long)n0 * causal_ratio >= sg_causal_lim) continue;

            float4 acc0 = float4(0.0f);
            float4 acc1 = float4(0.0f);
            float4 acc2 = float4(0.0f);
            float4 acc3 = float4(0.0f);

            const uint c0_loc = (uint)fn;
            const uint c1_loc = c0_loc + 16u;
            const uint c0 = n0 + c0_loc;
            const uint c1 = n0 + c1_loc;
            const float4 ps0 = float4(ps_tile[c0_loc + 0u], ps_tile[c0_loc + 1u], ps_tile[c0_loc + 2u], ps_tile[c0_loc + 3u]);
            const float4 ps1 = float4(ps_tile[c1_loc + 0u], ps_tile[c1_loc + 1u], ps_tile[c1_loc + 2u], ps_tile[c1_loc + 3u]);

#pragma clang loop unroll(full)
            for (short h = 0; h < 4; ++h) {
                metal::tensor<device int8_t, metal::dextents<int, 2>, metal::tensor_inline> Qt(
                    Loader::q_head_ptr(b, h, q_tot_rows, q_row_off, qrow0),
                    metal::dextents<int, 2>(128, rem_r));
                auto q_sl = Qt.template slice<128, 16>(0, 0);
                qA.load(q_sl);
                op.run(qA, p_sl0, ct_c);
                const float qsh0 = qs_r0[h];
                const float qsh1 = qs_r1[h];
                const float4 c0_v = float4(float(metal::max(ct_c[0], 0)), float(metal::max(ct_c[1], 0)), float(metal::max(ct_c[2], 0)), float(metal::max(ct_c[3], 0)));
                const float4 c1_v = float4(float(metal::max(ct_c[4], 0)), float(metal::max(ct_c[5], 0)), float(metal::max(ct_c[6], 0)), float(metal::max(ct_c[7], 0)));
                const float4 c2_v = float4(float(metal::max(ct_c[8], 0)), float(metal::max(ct_c[9], 0)), float(metal::max(ct_c[10], 0)), float(metal::max(ct_c[11], 0)));
                const float4 c3_v = float4(float(metal::max(ct_c[12], 0)), float(metal::max(ct_c[13], 0)), float(metal::max(ct_c[14], 0)), float(metal::max(ct_c[15], 0)));
                acc0 = metal::fma(c0_v, qsh0 * ps0, acc0);
                acc1 = metal::fma(c1_v, qsh1 * ps0, acc1);
                acc2 = metal::fma(c2_v, qsh0 * ps1, acc2);
                acc3 = metal::fma(c3_v, qsh1 * ps1, acc3);
            }

            Store::store_tile(b, qr0, qr1, rows, nb, n0, c0, c1, acc0, acc1, acc2, acc3);
        }
#else
        (void)b;
        (void)p;
#endif
    }
};

} // namespace qs_cores

#endif // QS_QSA_SCORE_I8_CORE_QKH_HPP
