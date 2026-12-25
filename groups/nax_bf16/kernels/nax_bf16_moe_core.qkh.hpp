// SPDX-License-Identifier: Apache-2.0
// Composable Apple Metal 4.0 NAX MPP BF16 MoE Grouped-GEMM Core and weighted scatter-add epilogue
// for quickgroup-nax-bf16.
// - Grid: (ceil(N / BN), max_m_tiles_per_expert, num_experts), TG: (32, NSG, 1).
// - Uses CSR expert_offsets[num_experts + 1] + token_indices[total_assignments] gather into
//   double-buffered padded threadgroup smA (<= 5120B), paired with register ct_a x device tB
//   (direct BF16) or register ct_a x threadgroup smB (TGP-staged quant loaders, total <= 15360B <= 16384B).
// - Zero mixed device/threadgroup matmul2d operands.
// - Reuses all existing swappable WeightLoader hooks and cooperative Store epilogues unchanged.
// Requires `qs_kernel.h` to be concatenated/included before this unit.

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#endif

namespace qs_hooks {

/// Overflow-flag companion node (`VT_F32 -> VT_U32`) chained ahead of `NaxBf16MoeDetI32ScatterStore`
/// so `y_ovf` (`[1] u32`) and `y_row_ovf` (`[ceil(num_tokens / 32)] u32`) satisfy strict writable-buffer
/// dtype typing alongside `y_acc` / `y_hi` (`i32`).
struct NaxBf16MoeDetI32OvfFlags {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_u32 apply(float v, QS_CONST_REF(CtxT) ctx) {
#if defined(__METAL_VERSION__)
        const qs_u32 bits = as_type<qs_u32>(v);
#else
        qs_u32 bits = 0u;
        __builtin_memcpy(&bits, &v, sizeof(bits));
#endif
        const qs_u32 dst = ctx.qs__op_scatter_indices[ctx.row_idx];
        const float fv = v * ctx.qs__op_route_weights[ctx.row_idx];
        if (!(fv > -32.0f && fv < 32.0f)) {
            ctx.qs__op_y_ovf[0] = 1u;
            ctx.qs__op_y_row_ovf[dst >> 5u] |= (1u << (dst & 31u));
        }
        return bits;
    }
};

/// Unbounded deterministic Q31.22 (`DET_I32=2`, zero float atomics) cooperative-tensor scatter-add
/// store epilogue (`.store` slot on `NaxBf16MoeCore`, chained after `NaxBf16MoeDetI32OvfFlags`).
/// Uses native hardware 32-bit integer `atomic_fetch_add_explicit` (associative modulo 2^32,
/// 100% bit-identical across arbitrary GPU threadgroup scheduling orders):
///   - IEEE-754 integer bit-mask check (`(as_type<uint>(val) & 0x7FFFFFFFu) < 0x42000000u`),
///     immune to `-fmetal-math-mode=fast` NaN/Inf assumptions and avoiding per-element `simd_any`:
///   - Fast path (`|val| < 32.0f` finite):
///     `atomic_add(y_acc[off], int(rint(val * 4194304.0f)))`
///   - Cold overflow path (`|val| >= 32.0f` or non-finite):
///     splits `hi = int(trunc(fc * 0.03125f))` and `lo = int(rint((fc - float(hi) * 32.0f) * 4194304.0f))`,
///     accumulating into `y_acc`, `y_hi`, `y_ovf[0] = 1u`, and `y_row_ovf[dst_tok >> 5] |= 1u << (dst_tok & 31)`.
struct NaxBf16MoeDetI32ScatterStore {
    static QS_DEVICE QS_FORCEINLINE qs_i32 round_even_i32(float x) {
#if defined(__METAL_VERSION__)
        return (qs_i32)metal::rint(x);
#else
        return (qs_i32)__builtin_rintf(x);
#endif
    }

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_i32 apply(qs_u32 v_bits, QS_CONST_REF(CtxT) ctx) {
#if defined(__METAL_VERSION__)
        const float raw = as_type<float>(v_bits);
#else
        float raw = 0.0f;
        __builtin_memcpy(&raw, &v_bits, sizeof(raw));
#endif
        const qs_u32 dst = ctx.qs__op_scatter_indices[ctx.row_idx];
        const float fv = raw * ctx.qs__op_route_weights[ctx.row_idx];
        const qs_u64 off = (qs_u64)dst + (qs_u64)ctx.col_idx;
        if (fv > -32.0f && fv < 32.0f) {
            const qs_i32 lo = round_even_i32(fv * 4194304.0f);
            ctx.qs__op_y_acc[off] += lo;
            return lo;
        }
        const float fc = (fv < -2147483648.0f) ? -2147483648.0f : ((fv > 2147483648.0f) ? 2147483648.0f : fv);
        const qs_i32 hi = (qs_i32)(fc * 0.03125f);
        const qs_i32 lo = round_even_i32((fc - (float)hi * 32.0f) * 4194304.0f);
        ctx.qs__op_y_acc[off] += lo;
        ctx.qs__op_y_hi[off] += hi;
        return lo;
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <qs_u32 BM, qs_u32 BN, bool ALIGN_M, bool ALIGN_N, typename Op, typename TA, typename TB, typename CT, typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void store_coop_tile(
        thread Op&,
        thread TA&,
        thread TB&,
        const thread CT& cT,
        QS_CONST_REF(Bindings) b,
        int M,
        int N,
        int m0,
        int n0,
        int m_len,
        int n_len
    ) {
        device int* y_acc = reinterpret_cast<device int*>(b.qs__op_y_acc);
        for (ushort i = 0, cap = ushort(cT.get_capacity()); i < cap; ++i) {
            if (cT.is_valid_element(i)) {
                const auto ids = cT.get_multidimensional_index(i);
                const int col = (int)ids[0];
                const int row = (int)ids[1];
                if (row < m_len && col < n_len) {
                    const qs_u32 sorted_row = (qs_u32)(m0 + row);
                    const qs_u32 dst_tok = b.qs__op_scatter_indices[sorted_row];
                    const float rw = b.qs__op_route_weights[sorted_row];
                    const float val = cT[i] * rw;
                    const size_t off = (size_t)dst_tok * (size_t)N + (size_t)(n0 + col);
                    const uint bits = as_type<uint>(val);
                    const uint mag = bits & 0x7FFFFFFFu;
                    if (mag < 0x42000000u) {
                        atomic_fetch_add_explicit(
                            reinterpret_cast<device atomic_int*>(y_acc + off),
                            int(metal::rint(val * 4194304.0f)),
                            memory_order_relaxed
                        );
                    } else {
                        device int* y_hi = reinterpret_cast<device int*>(b.qs__op_y_hi);
                        device uint* y_ovf = reinterpret_cast<device uint*>(b.qs__op_y_ovf);
                        device uint* y_row_ovf = reinterpret_cast<device uint*>(b.qs__op_y_row_ovf);
                        const float fc = (mag >= 0x4F000000u)
                            ? ((bits & 0x80000000u) ? -2147483648.0f : 2147483648.0f)
                            : val;
                        const int hi = int(metal::trunc(fc * 0.03125f));
                        const int lo = int(metal::rint((fc - float(hi) * 32.0f) * 4194304.0f));
                        atomic_fetch_add_explicit(
                            reinterpret_cast<device atomic_int*>(y_acc + off),
                            lo,
                            memory_order_relaxed
                        );
                        atomic_fetch_add_explicit(
                            reinterpret_cast<device atomic_int*>(y_hi + off),
                            hi,
                            memory_order_relaxed
                        );
                        atomic_store_explicit(
                            reinterpret_cast<device atomic_uint*>(y_ovf),
                            1u,
                            memory_order_relaxed
                        );
                        atomic_fetch_or_explicit(
                            reinterpret_cast<device atomic_uint*>(y_row_ovf + (dst_tok >> 5u)),
                            1u << (dst_tok & 31u),
                            memory_order_relaxed
                        );
                    }
                }
            }
        }
        (void)M;
    }
#endif
};

} // namespace qs_hooks

namespace qs_cores {

template <typename KFoldT>
struct qs_moe_bf16_kfold_traits {
    QS_STATIC_CONSTEXPR bool is_identity = false;
};

template <>
struct qs_moe_bf16_kfold_traits<::QsIdentityHook> {
    QS_STATIC_CONSTEXPR bool is_identity = true;
};

template <typename StoreT>
struct qs_moe_bf16_unwrap_store {
    typedef StoreT type;
};

template <typename Pro, typename Mid, typename Epi>
struct qs_moe_bf16_unwrap_store<::QsChain<Pro, Mid, Epi>> {
    typedef Epi type;
};

/// Composable BF16 MoE Grouped-GEMM NAX Core (`BM=32, BN=64, BK=32, NSG=4, WM=2, WN=2`).
/// Reads `Binding::Tile`, `Binding::act_t`, `Binding::weight_t`, `Binding::k_fold_t`, and `Binding::store_t`.
/// - Gathers `x_in[token_indices[sorted_row], :]` into double-buffered padded `smA` (5,120B).
/// - Direct BF16 weights: loads `ct_a` from `smA` and runs `sg_op.run(ct_a, tB_device, cT)` (5,120B SMEM).
/// - TGP-staged quant weights: stages `smB` via `WeightLoader::{init,fetch,store_tgp}` (10,240B) and runs
///   `sg_op.run(ct_a, tB_tgp, cT)` (15,360B total SMEM <= 16,384B).
struct NaxBf16MoeCore {
    static constexpr qs_u32 sma_stride(qs_u32 bk) {
        return bk + 8u;
    }

    template <typename Binding>
    static constexpr qs_u32 smem_bytes() {
        return Binding::weight_t::uses_tgp_staging
            ? (((2u * Binding::Tile::BM * sma_stride(Binding::Tile::FG) * 2u +
                 2u * Binding::Tile::BN * Binding::weight_t::tgp_stride(Binding::Tile::FG) * 2u) +
                15u) &
               ~15u)
            : ((2u * Binding::Tile::BM * sma_stride(Binding::Tile::FG) * 2u + 15u) & ~15u);
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <qs_u32 BM, qs_u32 BK, qs_u32 SMA_STRIDE>
    static QS_DEVICE QS_FORCEINLINE void stage_gathered_a(
        const device bfloat* x_row_ptr,
        int a_row,
        int a_col,
        int k0,
        int K,
        bool a_valid_row,
        bool x_al16,
        threadgroup bfloat* dst_smA
    ) {
        threadgroup bfloat* dst = dst_smA + (size_t)a_row * (size_t)SMA_STRIDE + (size_t)a_col;
        if (a_valid_row && (k0 + a_col + 8 <= K)) {
            const device bfloat* src = x_row_ptr + k0;
            if (x_al16) {
                *reinterpret_cast<threadgroup uint4*>(dst) = *reinterpret_cast<const device uint4*>(src);
            } else {
#pragma clang loop unroll(full)
                for (int j = 0; j < 8; ++j) {
                    dst[j] = src[j];
                }
            }
        } else if (a_valid_row && (k0 + a_col < K)) {
            const device bfloat* src = x_row_ptr + k0;
            const int rem = K - (k0 + a_col);
#pragma clang loop unroll(full)
            for (int j = 0; j < 8; ++j) {
                dst[j] = (j < rem) ? src[j] : bfloat(0.0f);
            }
        } else {
            *reinterpret_cast<threadgroup uint4*>(dst) = uint4(0u);
        }
    }
#endif

    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        QS_SHARED_PTR(qs_u8) smem
        QS_METAL_MIN_ATTRS
    ) {
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
        using namespace mpp::tensor_ops;
        typedef typename Binding::Tile T;
        typedef typename Binding::weight_t WeightLoader;
        typedef typename Binding::k_fold_t KFold;
        typedef typename qs_moe_bf16_unwrap_store<typename Binding::store_t>::type Store;

        constexpr qs_u32 BM = T::BM;
        constexpr qs_u32 BN = T::BN;
        constexpr qs_u32 BK = T::FG;
        constexpr qs_u32 NSG = T::NSG;
        constexpr qs_u32 NT = NSG * 32u;
        constexpr qs_u32 CN = T::COMPTIME_N;
        constexpr qs_u32 CK = T::COMPTIME_K;
        constexpr bool TRANSPOSE_B = T::TRANSPOSE_B;
        constexpr bool ALIGN_M = T::ALIGN_M;
        constexpr bool ALIGN_N = T::ALIGN_N;
        constexpr bool ALIGN_K = T::ALIGN_K;
        constexpr qs_u32 WM = T::WM;
        constexpr qs_u32 WN = T::WN;
        constexpr bool IS_IDENTITY_KFOLD = qs_moe_bf16_kfold_traits<KFold>::is_identity;

        QS_STATIC_ASSERT(IS_IDENTITY_KFOLD, "NaxBf16MoeCore requires identity k_fold");
        QS_STATIC_ASSERT(TRANSPOSE_B, "NaxBf16MoeCore requires TRANSPOSE_B == true");
        QS_STATIC_ASSERT(WM * WN == NSG, "NaxBf16MoeCore requires WM * WN == NSG");
        QS_STATIC_ASSERT((BM % WM) == 0u && (BN % WN) == 0u, "NaxBf16MoeCore requires BM % WM == 0 and BN % WN == 0");
        QS_STATIC_ASSERT(BM == 32u && BK == 32u && NT == 128u, "NaxBf16MoeCore requires BM == 32, BK == 32, NT == 128");
        QS_STATIC_ASSERT(smem_bytes<Binding>() <= 16384u, "NaxBf16MoeCore static threadgroup memory must not exceed 16384 bytes");

        const int num_experts = (int)p.qs__op_num_experts;
        const int total_assignments = (int)p.qs__op_total_assignments;
        const int N = (CN > 0u) ? (int)CN : (int)p.qs__op_n_dim;
        const int K = (CK > 0u) ? (int)CK : (int)p.qs__op_k_dim;
        if (num_experts <= 0 || total_assignments <= 0 || N <= 0 || K <= 0) return;

        const int expert = (int)QS_BLOCK_IDX_Z();
        const int m_tile_off = (int)QS_BLOCK_IDX_Y() * (int)BM;
        const int n0_local = (int)QS_BLOCK_IDX_X() * (int)BN;
        if (expert >= num_experts || n0_local >= N) return;

        const int row_start = (int)b.qs__op_expert_offsets[expert];
        const int row_end = (int)b.qs__op_expert_offsets[expert + 1];
        const int expert_rows = (row_end > row_start) ? (row_end - row_start) : 0;
        if (m_tile_off >= expert_rows) return;

        const int tile_m_len = ((expert_rows - m_tile_off) < (int)BM) ? (expert_rows - m_tile_off) : (int)BM;

        constexpr qs_u32 SM = BM / WM;
        constexpr qs_u32 SN = BN / WN;
        constexpr qs_u32 SMA_STRIDE = sma_stride(BK);

        const qs_u32 sg = QS_HW_WARP_ID();
        const qs_u32 sg_m = sg / WN;
        const qs_u32 sg_n = sg % WN;
        const int sg_m_off = (int)(sg_m * SM);
        const int sg_n_off = (int)(sg_n * SN);
        const int sg_m_len = (sg_m_off < tile_m_len) ? (((tile_m_len - sg_m_off) < (int)SM) ? (tile_m_len - sg_m_off) : (int)SM) : 0;
        const int sg_n0 = n0_local + sg_n_off;
        const int sg_n_len = (sg_n0 < N) ? (((N - sg_n0) < (int)SN) ? (N - sg_n0) : (int)SN) : 0;
        const bool sg_active = (sg_m_len > 0 && sg_n_len > 0);
        const int sg_sorted_m0 = row_start + m_tile_off + sg_m_off;

        const int tid = (int)(sg * 32u + QS_HW_LANE_ID());
        const int a_row = tid >> 2;
        const int a_col = (tid & 3) << 3;
        const bool a_valid_row = (a_row < tile_m_len);
        const device bfloat* x_base = reinterpret_cast<const device bfloat*>(b.qs__op_x_in);
        const qs_u32 src_tok = a_valid_row ? b.qs__op_token_indices[row_start + m_tile_off + a_row] : 0u;
        const device bfloat* x_row_ptr = x_base + (size_t)src_tok * (size_t)K + (size_t)a_col;
        const bool x_al16 = ((reinterpret_cast<qs_u64>(x_base) & 15ull) == 0ull) && ((K & 7) == 0);

        threadgroup bfloat* smA0 = reinterpret_cast<threadgroup bfloat*>(smem);
        threadgroup bfloat* smA1 = smA0 + (size_t)BM * (size_t)SMA_STRIDE;
        const size_t sg_a_off = (size_t)sg_m_off * (size_t)SMA_STRIDE;

        constexpr auto sg_desc = matmul2d_descriptor(
            (int)SM,
            (int)SN,
            (int)BK,
            false,
            TRANSPOSE_B,
            false,
            matmul2d_descriptor::mode::multiply_accumulate
        );
        matmul2d<sg_desc, metal::execution_simdgroup> sg_op;
        auto ct_a = sg_op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();

        const int expert_n_base = expert * N;
        const int expert_n_end = (expert + 1) * N;

        if constexpr (WeightLoader::is_direct_tensor) {
            const int k0_len = ALIGN_K ? (int)BK : ((K < (int)BK) ? K : (int)BK);
            const int safe_n0 = (sg_n0 < N) ? (expert_n_base + sg_n0) : expert_n_base;
            const int safe_n_len = (sg_n_len > 0) ? sg_n_len : 1;
            auto tB0 = WeightLoader::template make_tensor<TRANSPOSE_B>(b, safe_n0, 0, safe_n_len, k0_len, expert_n_end, K);
            auto cT = sg_op.template get_destination_cooperative_tensor<
                metal::remove_addrspace_t<decltype(ct_a)>,
                decltype(tB0),
                float>();
            for (ushort i = 0, cap = ushort(cT.get_capacity()); i < cap; ++i) {
                if (cT.is_valid_element(i)) {
                    cT[i] = 0.0f;
                }
            }

            stage_gathered_a<BM, BK, SMA_STRIDE>(x_row_ptr, a_row, a_col, 0, K, a_valid_row, x_al16, smA0);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            int step = 0;
            for (int k0 = 0; k0 < K; k0 += (int)BK, ++step) {
                threadgroup bfloat* cur_smA = ((step & 1) == 0) ? smA0 : smA1;
                threadgroup bfloat* nxt_smA = ((step & 1) == 0) ? smA1 : smA0;
                const bool has_nxt = (k0 + (int)BK < K);

                if (has_nxt) {
                    stage_gathered_a<BM, BK, SMA_STRIDE>(x_row_ptr, a_row, a_col, k0 + (int)BK, K, a_valid_row, x_al16, nxt_smA);
                }

                if (sg_active) {
                    const int k_len = ALIGN_K ? (int)BK : (((K - k0) < (int)BK) ? (K - k0) : (int)BK);
                    metal::tensor<threadgroup bfloat, metal::dextents<int32_t, 2>, metal::tensor_inline> tA_tg(
                        cur_smA + sg_a_off,
                        metal::dextents<int32_t, 2>((int32_t)BK, (int32_t)SM),
                        metal::array<int32_t, 2>({1, (int32_t)SMA_STRIDE})
                    );
                    ct_a.load(tA_tg);
                    auto tB = WeightLoader::template make_tensor<TRANSPOSE_B>(
                        b, expert_n_base + sg_n0, k0, sg_n_len, k_len, expert_n_end, K
                    );
                    sg_op.run(ct_a, tB, cT);
                }

                if (has_nxt) {
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
            }

            if (sg_active) {
                Store::template store_coop_tile<SM, SN, ALIGN_M, ALIGN_N>(
                    sg_op, ct_a, tB0, cT, b, total_assignments, N, sg_sorted_m0, sg_n0, sg_m_len, sg_n_len
                );
            }
        } else if constexpr (WeightLoader::uses_tgp_staging) {
            if ((K % (int)WeightLoader::k_quantum) != 0) return;

            constexpr qs_u32 SMB_STRIDE = WeightLoader::tgp_stride(BK);
            QS_STATIC_ASSERT(SMB_STRIDE >= BK, "NaxBf16MoeCore TGP-staged WeightLoader tgp_stride(BK) must be >= BK");
            threadgroup bfloat* smB0 = smA1 + (size_t)BM * (size_t)SMA_STRIDE;
            threadgroup bfloat* smB1 = smB0 + (size_t)BN * (size_t)SMB_STRIDE;
            const size_t sg_b_off = (size_t)sg_n_off * (size_t)SMB_STRIDE;

            metal::tensor<threadgroup bfloat, metal::dextents<int32_t, 2>, metal::tensor_inline> tB0(
                smB0 + sg_b_off,
                metal::dextents<int32_t, 2>((int32_t)BK, (int32_t)SN),
                metal::array<int32_t, 2>({1, (int32_t)SMB_STRIDE})
            );
            auto cT = sg_op.template get_destination_cooperative_tensor<
                metal::remove_addrspace_t<decltype(ct_a)>,
                decltype(tB0),
                float>();
            for (ushort i = 0, cap = ushort(cT.get_capacity()); i < cap; ++i) {
                if (cT.is_valid_element(i)) {
                    cT[i] = 0.0f;
                }
            }

            auto w_state = WeightLoader::template init<BM, BN, BK, NT>(b, p, expert_n_base + n0_local, expert_n_end, K, tid);
            {
                auto w_reg0 = WeightLoader::template fetch<BM, BN, BK, NT>(w_state, b, 0);
                WeightLoader::template store_tgp<BM, BN, BK, SMB_STRIDE, NT>(w_state, w_reg0, smB0);
                stage_gathered_a<BM, BK, SMA_STRIDE>(x_row_ptr, a_row, a_col, 0, K, a_valid_row, x_al16, smA0);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            int step = 0;
            for (int k0 = 0; k0 < K; k0 += (int)BK, ++step) {
                threadgroup bfloat* cur_smA = ((step & 1) == 0) ? smA0 : smA1;
                threadgroup bfloat* nxt_smA = ((step & 1) == 0) ? smA1 : smA0;
                threadgroup bfloat* cur_smB = ((step & 1) == 0) ? smB0 : smB1;
                threadgroup bfloat* nxt_smB = ((step & 1) == 0) ? smB1 : smB0;
                const bool has_nxt = (k0 + (int)BK < K);

                if (has_nxt) {
                    auto w_nxt = WeightLoader::template fetch<BM, BN, BK, NT>(w_state, b, step + 1);
                    WeightLoader::template store_tgp<BM, BN, BK, SMB_STRIDE, NT>(w_state, w_nxt, nxt_smB);
                    stage_gathered_a<BM, BK, SMA_STRIDE>(x_row_ptr, a_row, a_col, k0 + (int)BK, K, a_valid_row, x_al16, nxt_smA);
                }

                if (sg_active) {
                    metal::tensor<threadgroup bfloat, metal::dextents<int32_t, 2>, metal::tensor_inline> tA_tg(
                        cur_smA + sg_a_off,
                        metal::dextents<int32_t, 2>((int32_t)BK, (int32_t)SM),
                        metal::array<int32_t, 2>({1, (int32_t)SMA_STRIDE})
                    );
                    ct_a.load(tA_tg);
                    metal::tensor<threadgroup bfloat, metal::dextents<int32_t, 2>, metal::tensor_inline> tB(
                        cur_smB + sg_b_off,
                        metal::dextents<int32_t, 2>((int32_t)BK, (int32_t)SN),
                        metal::array<int32_t, 2>({1, (int32_t)SMB_STRIDE})
                    );
                    sg_op.run(ct_a, tB, cT);
                }

                if (has_nxt) {
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
            }

            if (sg_active) {
                Store::template store_coop_tile<SM, SN, ALIGN_M, ALIGN_N>(
                    sg_op, ct_a, tB0, cT, b, total_assignments, N, sg_sorted_m0, sg_n0, sg_m_len, sg_n_len
                );
            }
        }
#else
        (void)b;
        (void)p;
        (void)smem;
#endif
    }
};

} // namespace qs_cores
