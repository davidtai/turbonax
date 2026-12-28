// SPDX-License-Identifier: Apache-2.0
// Composable Row-Exact Dense BF16 Mat-Vec Core (`RowExactBf16GemvCore`) and Hooks.
//
// Computes `Y[M, N] = X[M, K] @ W[N, K]^T` (all BF16, row-major) with exact 0-ULP parity
// (reached 40x on EVERY oQ4e plain decode `M=1` and MTP draft/verify `M=2..16` step across
// all 40 MoE layers of Qwen4-35B-A3B-oQ4e for `[M, 2048] @ [256, 2048]^T` MoE router and
// `[M, 2048] @ [1, 2048]^T` shared_expert_gate):
//   - Bit-identical across `M = 1..16` (every row executes identical lane loads, FMAs, and
//     reduction order regardless of batch size `M`).
//   - Bit-identical to Stock MLX 0.33.0 `bf16GemmNt(M = 1)` across ALL three stock regimes:
//       * `N == 1` (`kSplitK == 16`, e.g. `N = 1, K = 2048` shared_expert_gate): matches
//         `qs_bf16_mlx_dot_product_bf16` (64 B SMEM, 16 SGs, `ITEMS_PER_THREAD = 32`, `VEC = 8`).
//       * `N > 1 && K >= 16 * N` (`kSplitK == 8`): matches
//         `qs_bf16_mlx_gemv_bm1_bn8_sm1_sn32_tm{1,4}_tn4` (32 B SMEM, 8 SGs).
//       * `N > 1 && K < 16 * N` (`kSplitK == 1`, e.g. `N = 256, K = 2048` MoE router): matches
//         `qs_bf16_mlx_gemv_bm4_bn1_sm1_sn32_tm4_tn4` (0 B SMEM). `R1Rps1` (`M == 1 && N <= 512`,
//         `NSG = 1`, `TG = (32, 1, 1)`, `grid = (N, 1, 1)`) launches 256 TGs for `N = 256` with
//         coalesced `vec<bfloat, 4>` loads and identical 32-lane reduction order.
//
// Zero C arrays / zero LLVM AIR stack allocas: all row pointers, column pointers,
// and `ROWS x RPS` accumulators are scalar SSA registers.
//
// Requires `K % 128 == 0` (`SN = 32`, `TN = 4`, `BLOCK_K = 128`).

#ifndef QS_NAX_BF16_ROW_EXACT_BF16_GEMV_CORE_QKH_HPP
#define QS_NAX_BF16_ROW_EXACT_BF16_GEMV_CORE_QKH_HPP

#if defined(__METAL_VERSION__)
#include <metal_stdlib>
#endif

namespace qs_hooks {

#if defined(__METAL_VERSION__)
// 2-byte aligned 4x bfloat vector type: compiles to a single coalesced `load/store <4 x bfloat>, align 2`
// without triggering misaligned `align 8` UB on 2B-aligned `x_in`/`w_nk`/`y_out` slices.
typedef bfloat qs_packed_bf4 __attribute__((ext_vector_type(4), aligned(2)));

struct QsBf16F4 {
    float v0, v1, v2, v3;
};
#endif

template <int kRowsVal, int kRpsVal, int kSplitKVal = 1, int kNsgVal = 2>
struct RowExactBf16Traits {
    static_assert(kRowsVal >= 1 && kRowsVal <= 8, "RowExactBf16GemvCore requires ROWS in 1..8");
    static_assert(kRowsVal <= 4 || (kRpsVal == 2 && kSplitKVal == 1 && kNsgVal == 2), "ROWS in 5..8 requires RPS == 2, SPLIT_K == 1, NSG == 2");
    static_assert(kRpsVal == 1 || kRpsVal == 2 || kRpsVal == 4, "RowExactBf16GemvCore requires RPS in {1, 2, 4}");
    static_assert(kSplitKVal == 1 || kSplitKVal == 8 || kSplitKVal == 16, "RowExactBf16GemvCore requires SPLIT_K in {1, 8, 16}");
    static_assert(kNsgVal == 1 || kNsgVal == 2, "RowExactBf16GemvCore requires NSG in {1, 2}");
    static_assert(kRowsVal * kRpsVal <= 16, "RowExactBf16GemvCore register envelope ROWS * RPS <= 16");

    QS_STATIC_CONSTEXPR int kRows = kRowsVal;
    QS_STATIC_CONSTEXPR int kRps = kRpsVal;
    QS_STATIC_CONSTEXPR int kSplitK = kSplitKVal;
    QS_STATIC_CONSTEXPR int kNsg = kNsgVal;
    QS_STATIC_CONSTEXPR int kTn = 4;
    QS_STATIC_CONSTEXPR int kBlockK = 128; // 32 lanes * 4 elems/lane

#if defined(__METAL_VERSION__)
    static QS_DEVICE QS_FORCEINLINE QsBf16F4 load_x4(const device bfloat* xp) {
        const qs_packed_bf4 raw = *reinterpret_cast<const device qs_packed_bf4*>(xp);
        QsBf16F4 x;
        x.v0 = float(raw[0]);
        x.v1 = float(raw[1]);
        x.v2 = float(raw[2]);
        x.v3 = float(raw[3]);
        return x;
    }

    static QS_DEVICE QS_FORCEINLINE float mac4_w(float acc, QsBf16F4 wv, QsBf16F4 x) {
        acc += wv.v0 * x.v0;
        acc += wv.v1 * x.v1;
        acc += wv.v2 * x.v2;
        acc += wv.v3 * x.v3;
        return acc;
    }

    static QS_DEVICE QS_FORCEINLINE float mac4(float acc, const device bfloat* wp, QsBf16F4 x) {
        return mac4_w(acc, load_x4(wp), x);
    }

    static QS_DEVICE QS_FORCEINLINE float reduce_sg32(float v) {
        v += metal::simd_shuffle_down(v, 16);
        v += metal::simd_shuffle_down(v, 8);
        v += metal::simd_shuffle_down(v, 4);
        v += metal::simd_shuffle_down(v, 2);
        v += metal::simd_shuffle_down(v, 1);
        return v;
    }
#endif
};

#define QS_DEF_ROW_EXACT_BF16_LOADER(NAME, ROWS, RPS, SPLIT_K) \
    struct NAME { \
        typedef RowExactBf16Traits<ROWS, RPS, SPLIT_K> Traits; \
        template <typename CtxT> \
        static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(QS_CONST_REF(CtxT) ctx) { \
            return ctx.qs__op_x_in[ctx.col_idx]; \
        } \
    };

#define QS_DEF_ROW_EXACT_BF16_LOADER_NSG(NAME, ROWS, RPS, SPLIT_K, NSG) \
    struct NAME { \
        typedef RowExactBf16Traits<ROWS, RPS, SPLIT_K, NSG> Traits; \
        template <typename CtxT> \
        static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(QS_CONST_REF(CtxT) ctx) { \
            return ctx.qs__op_x_in[ctx.col_idx]; \
        } \
    };

QS_DEF_ROW_EXACT_BF16_LOADER(RowExactBf16Dot1Loader, 1, 1, 16)
QS_DEF_ROW_EXACT_BF16_LOADER(RowExactBf16SplitK8Loader, 1, 1, 8)
QS_DEF_ROW_EXACT_BF16_LOADER_NSG(RowExactBf16R1Rps1Loader, 1, 1, 1, 1)
QS_DEF_ROW_EXACT_BF16_LOADER(RowExactBf16R1Rps4Loader, 1, 4, 1)
QS_DEF_ROW_EXACT_BF16_LOADER(RowExactBf16R2Rps4Loader, 2, 4, 1)
QS_DEF_ROW_EXACT_BF16_LOADER(RowExactBf16R4Rps4Loader, 4, 4, 1)
QS_DEF_ROW_EXACT_BF16_LOADER(RowExactBf16R5Rps2Loader, 5, 2, 1)
QS_DEF_ROW_EXACT_BF16_LOADER(RowExactBf16R6Rps2Loader, 6, 2, 1)
QS_DEF_ROW_EXACT_BF16_LOADER(RowExactBf16R7Rps2Loader, 7, 2, 1)
QS_DEF_ROW_EXACT_BF16_LOADER(RowExactBf16R8Rps2Loader, 8, 2, 1)

#undef QS_DEF_ROW_EXACT_BF16_LOADER
#undef QS_DEF_ROW_EXACT_BF16_LOADER_NSG

struct RowExactBf16StoreBf16 {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(float v, QS_CONST_REF(CtxT) ctx) {
        (void)ctx;
        return qs_f32_to_bf16(v);
    }
};

} // namespace qs_hooks

namespace qs_cores {

struct RowExactBf16GemvCore {
#if defined(__METAL_VERSION__)
    template <typename Traits>
    static QS_DEVICE QS_FORCEINLINE void step_col(
        const device bfloat* wp,
        qs_hooks::QsBf16F4 x0, thread float& a0,
        qs_hooks::QsBf16F4 x1, thread float& a1,
        qs_hooks::QsBf16F4 x2, thread float& a2,
        qs_hooks::QsBf16F4 x3, thread float& a3
    ) {
        const qs_hooks::QsBf16F4 wv = Traits::load_x4(wp);
        a0 = Traits::mac4_w(a0, wv, x0);
        if constexpr (Traits::kRows > 1) a1 = Traits::mac4_w(a1, wv, x1);
        if constexpr (Traits::kRows > 2) a2 = Traits::mac4_w(a2, wv, x2);
        if constexpr (Traits::kRows > 3) a3 = Traits::mac4_w(a3, wv, x3);
    }

    template <typename Traits>
    static QS_DEVICE QS_FORCEINLINE void emit_row4(
        device bfloat* y_out,
        int row,
        int out_row,
        int m_dim,
        int n_out,
        uint simd_lid,
        float a0, float a1, float a2, float a3
    ) {
        const float v0 = Traits::reduce_sg32(a0);
        const float v1 = Traits::reduce_sg32(a1);
        const float v2 = Traits::reduce_sg32(a2);
        const float v3 = Traits::reduce_sg32(a3);
        if (simd_lid == 0u && row < m_dim) {
            device bfloat* dst = y_out + size_t(row) * size_t(n_out) + size_t(out_row);
            if (out_row + 4 <= n_out && (n_out & 3) == 0) {
                *reinterpret_cast<device qs_hooks::qs_packed_bf4*>(dst) = qs_hooks::qs_packed_bf4{
                    static_cast<bfloat>(v0), static_cast<bfloat>(v1),
                    static_cast<bfloat>(v2), static_cast<bfloat>(v3)};
            } else {
                dst[0] = static_cast<bfloat>(v0);
                if (out_row + 1 < n_out) dst[1] = static_cast<bfloat>(v1);
                if (out_row + 2 < n_out) dst[2] = static_cast<bfloat>(v2);
                if (out_row + 3 < n_out) dst[3] = static_cast<bfloat>(v3);
            }
        }
    }

    template <typename Traits>
    static QS_DEVICE QS_FORCEINLINE void emit_elem(
        device bfloat* y_out,
        int row,
        int col,
        int m_dim,
        int n_out,
        uint simd_lid,
        float acc
    ) {
        const float v = Traits::reduce_sg32(acc);
        if (simd_lid == 0u && row < m_dim && col < n_out) {
            y_out[size_t(row) * size_t(n_out) + size_t(col)] = static_cast<bfloat>(v);
        }
    }

    template <typename Traits>
    static QS_DEVICE QS_FORCEINLINE void step_row_2col(
        const device bfloat* xp,
        qs_hooks::QsBf16F4 w0,
        qs_hooks::QsBf16F4 w1,
        thread float& a0,
        thread float& a1
    ) {
        const qs_hooks::QsBf16F4 xr = Traits::load_x4(xp);
        a0 = Traits::mac4_w(a0, w0, xr);
        a1 = Traits::mac4_w(a1, w1, xr);
    }

    template <typename Traits>
    static QS_DEVICE QS_FORCEINLINE void emit_row2(
        device bfloat* y_out,
        int row,
        int out_row,
        int m_dim,
        int n_out,
        uint simd_lid,
        float a0, float a1
    ) {
        emit_elem<Traits>(y_out, row, out_row + 0, m_dim, n_out, simd_lid, a0);
        emit_elem<Traits>(y_out, row, out_row + 1, m_dim, n_out, simd_lid, a1);
    }

    // `ROWS in 5..8, RPS == 2`: reads 2 weight rows once per block and streams one activation row
    // at a time, so 4 activation values are live instead of `4 * ROWS`.
    template <typename Traits>
    static QS_DEVICE QS_FORCEINLINE void run_tile_wide_rows(
        const device bfloat* x,
        const device bfloat* w,
        device bfloat* y_out,
        int m_dim,
        int n_out,
        int k_dim,
        int row0,
        int out_row,
        uint simd_lid
    ) {
        constexpr int kRows = Traits::kRows;
        constexpr int kBlockK = Traits::kBlockK;

        const size_t x_off = size_t(simd_lid) * size_t(Traits::kTn);
        const device bfloat* xp = x + size_t(row0) * size_t(k_dim) + x_off;
        const int rem_rows = m_dim - row0;
        const int ro1 = (rem_rows > 1) ? k_dim : 0;
        const int ro2 = (rem_rows > 2) ? 2 * k_dim : 0;
        const int ro3 = (rem_rows > 3) ? 3 * k_dim : 0;
        const int ro4 = (rem_rows > 4) ? 4 * k_dim : 0;
        const int ro5 = (rem_rows > 5) ? 5 * k_dim : 0;
        const int ro6 = (rem_rows > 6) ? 6 * k_dim : 0;
        const int ro7 = (rem_rows > 7) ? 7 * k_dim : 0;

        const device bfloat* wp0 = w + size_t(out_row) * size_t(k_dim) + x_off;
        const device bfloat* wp1 = (out_row + 1 < n_out) ? (wp0 + k_dim) : wp0;

        float r00 = 0.0f, r01 = 0.0f, r10 = 0.0f, r11 = 0.0f;
        float r20 = 0.0f, r21 = 0.0f, r30 = 0.0f, r31 = 0.0f;
        float r40 = 0.0f, r41 = 0.0f, r50 = 0.0f, r51 = 0.0f;
        float r60 = 0.0f, r61 = 0.0f, r70 = 0.0f, r71 = 0.0f;

        for (int k = 0; k < k_dim; k += kBlockK) {
            const qs_hooks::QsBf16F4 w0 = Traits::load_x4(wp0);
            const qs_hooks::QsBf16F4 w1 = Traits::load_x4(wp1);
            step_row_2col<Traits>(xp, w0, w1, r00, r01);
            step_row_2col<Traits>(xp + ro1, w0, w1, r10, r11);
            step_row_2col<Traits>(xp + ro2, w0, w1, r20, r21);
            step_row_2col<Traits>(xp + ro3, w0, w1, r30, r31);
            step_row_2col<Traits>(xp + ro4, w0, w1, r40, r41);
            if constexpr (kRows > 5) step_row_2col<Traits>(xp + ro5, w0, w1, r50, r51);
            if constexpr (kRows > 6) step_row_2col<Traits>(xp + ro6, w0, w1, r60, r61);
            if constexpr (kRows > 7) step_row_2col<Traits>(xp + ro7, w0, w1, r70, r71);
            xp += kBlockK;
            wp0 += kBlockK;
            wp1 += kBlockK;
        }

        emit_row2<Traits>(y_out, row0 + 0, out_row, m_dim, n_out, simd_lid, r00, r01);
        emit_row2<Traits>(y_out, row0 + 1, out_row, m_dim, n_out, simd_lid, r10, r11);
        emit_row2<Traits>(y_out, row0 + 2, out_row, m_dim, n_out, simd_lid, r20, r21);
        emit_row2<Traits>(y_out, row0 + 3, out_row, m_dim, n_out, simd_lid, r30, r31);
        emit_row2<Traits>(y_out, row0 + 4, out_row, m_dim, n_out, simd_lid, r40, r41);
        if constexpr (kRows > 5) emit_row2<Traits>(y_out, row0 + 5, out_row, m_dim, n_out, simd_lid, r50, r51);
        if constexpr (kRows > 6) emit_row2<Traits>(y_out, row0 + 6, out_row, m_dim, n_out, simd_lid, r60, r61);
        if constexpr (kRows > 7) emit_row2<Traits>(y_out, row0 + 7, out_row, m_dim, n_out, simd_lid, r70, r71);
    }
#endif

    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p
        QS_METAL_MIN_ATTRS
    ) {
        runImpl<Binding>(b, p, static_cast<QS_SHARED_PTR(qs_u8)>(nullptr) QS_METAL_MIN_PASS_ATTRS);
    }

    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        QS_SHARED_PTR(qs_u8) qs_smem
        QS_METAL_MIN_ATTRS
    ) {
        runImpl<Binding>(b, p, qs_smem QS_METAL_MIN_PASS_ATTRS);
    }

    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void runImpl(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        QS_SHARED_PTR(qs_u8) qs_smem
        QS_METAL_MIN_ATTRS
    ) {
#if defined(__METAL_VERSION__)
        typedef typename Binding::in_t::Traits Traits;
        constexpr int kRows = Traits::kRows;
        constexpr int kRps = Traits::kRps;
        constexpr int kSplitK = Traits::kSplitK;
        constexpr int kNsg = Traits::kNsg;
        constexpr int kTn = Traits::kTn;
        constexpr int kBlockK = Traits::kBlockK;

        const uint simd_lid = QS_HW_LANE_ID();
        const uint simd_gid = QS_HW_WARP_ID();
        const int m_dim = int(p.qs__op_m_dim);
        const int n_out = int(p.qs__op_n_dim);
        const int k_dim = int(p.qs__op_k_dim);

        const device bfloat* x = reinterpret_cast<const device bfloat*>(b.qs__op_x_in);
        const device bfloat* w = reinterpret_cast<const device bfloat*>(b.qs__op_w_nk);
        device bfloat* y_out = reinterpret_cast<device bfloat*>(b.qs__op_y_out);

        if constexpr (kSplitK == 16) {
            // Exact Stock MLX `qs_bf16_mlx_dot_product_bf16` reduction order (`N == 1`, e.g.
            // `shared_expert_gate` `[M, 2048] @ [1, 2048]^T`). Grid: `(1, M, 1)`, TG: `(512, 1, 1)`.
            const int row = int(QS_BLOCK_IDX_Y());
            if (row >= m_dim) return; // threadgroup-uniform before barrier

            constexpr int ITEMS_PER_THREAD = 32;
            constexpr int TG_SIZE = 512;
            constexpr uint SIMD_GROUPS = 16u;
            constexpr int VEC = 8;

            const uint tid = simd_gid * 32u + simd_lid;
            const int threads = (k_dim + ITEMS_PER_THREAD - 1) / ITEMS_PER_THREAD;
            const int blocks = metal::max(1, (threads + TG_SIZE - 1) / TG_SIZE);
            const device bfloat* xr = x + size_t(row) * size_t(k_dim);
            const device bfloat* wr = w;
            threadgroup float* smem = reinterpret_cast<threadgroup float*>(qs_smem);
            float total = 0.0f;

            for (int blk = 0; blk < blocks; ++blk) {
                const int start = (blk * TG_SIZE + int(simd_gid) * 32) * ITEMS_PER_THREAD + int(simd_lid) * VEC;
                float4 c = float4(0.0f);
                #pragma clang loop unroll(full)
                for (int i = 0; i < ITEMS_PER_THREAD; i += VEC) {
                    const int idx = start + i * ITEMS_PER_THREAD;
                    if (idx + VEC <= k_dim) {
                        #pragma clang loop unroll(full)
                        for (int j = 0; j < VEC; j += 4) {
                            const qs_hooks::qs_packed_bf4 ra = *reinterpret_cast<const device qs_hooks::qs_packed_bf4*>(xr + idx + j);
                            const qs_hooks::qs_packed_bf4 rb = *reinterpret_cast<const device qs_hooks::qs_packed_bf4*>(wr + idx + j);
                            const float4 va = float4(float(ra[0]), float(ra[1]), float(ra[2]), float(ra[3]));
                            const float4 vb = float4(float(rb[0]), float(rb[1]), float(rb[2]), float(rb[3]));
                            c += va * vb;
                        }
                    } else {
                        #pragma clang loop unroll(full)
                        for (int j = 0; j < VEC; ++j) {
                            const int nidx = idx + j;
                            if (nidx < k_dim) {
                                c[j & 3] += float(xr[nidx]) * float(wr[nidx]);
                            }
                        }
                    }
                }
                float sum = c[0] + c[1] + c[2] + c[3];
                sum = metal::simd_sum(sum);
                if (simd_lid == 0u) {
                    smem[simd_gid] = sum;
                }
                metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
                if (tid < SIMD_GROUPS) {
                    sum = smem[tid];
                    sum = metal::simd_sum(sum);
                    if (tid == 0u) {
                        total = (blk == 0) ? sum : (total + sum);
                    }
                }
                if (blocks > 1) {
                    metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
                }
            }
            if (tid == 0u) {
                y_out[size_t(row)] = static_cast<bfloat>(total);
            }
            return;
        }

        if constexpr (kSplitK == 8) {
            // Exact Stock MLX `bm1_bn8_sm1_sn32_tm{1,4}_tn4` reduction order (`K >= 16 * N`,
            // e.g. `N = 1, K = 2048` shared_expert_gate). Grid: `(1, M, N)`, TG: `(32, 8, 1)`.
            const int row = int(QS_BLOCK_IDX_Y());
            const int col = int(QS_BLOCK_IDX_Z());
            if (row >= m_dim || col >= n_out) return; // threadgroup-uniform before barrier

            const int bn0 = (int(simd_gid) * 32 + int(simd_lid)) * kTn;
            const device bfloat* xr = x + size_t(row) * size_t(k_dim);
            const device bfloat* wr = w + size_t(col) * size_t(k_dim);
            float acc = 0.0f;
            for (int base = 0; base < k_dim; base += 8 * kBlockK) {
                const int k = base + bn0;
                if (k + kTn <= k_dim) {
                    const qs_hooks::QsBf16F4 x0 = Traits::load_x4(xr + size_t(k));
                    acc = Traits::mac4(acc, wr + size_t(k), x0);
                }
            }
            acc = Traits::reduce_sg32(acc);
            threadgroup float* tgp = reinterpret_cast<threadgroup float*>(qs_smem);
            if (simd_lid == 0u) {
                tgp[simd_gid] = acc;
            }
            metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
            if (simd_gid == 0u && simd_lid == 0u) {
                #pragma clang loop unroll(full)
                for (uint sgn = 1u; sgn < 8u; ++sgn) {
                    acc += tgp[sgn];
                }
                y_out[size_t(row) * size_t(n_out) + size_t(col)] = static_cast<bfloat>(acc);
            }
            return;
        }

        if constexpr (kSplitK == 1 && kRows == 1 && kRps == 1 && kNsg == 1) {
            // Single-SG (32-thread), 1 output row per TG (`M == 1`, `N <= 512`, e.g. `N = 256`
            // MoE router -> 256 TGs saturating 80-core GPUs vs 32 TGs under `R1Rps4`).
            // Exact 0-ULP reduction order vs `R1Rps4` and Stock MLX `bm4_bn1_sm1_sn32_tm4_tn4`:
            // lane `l` loads coalesced `vec<bfloat, 4>` chunks at `k + 4*l` (stride 128),
            // accumulates `acc += float(wb[i]) * float(xb[i])` for `i = 0..3`, and reduces via
            // `reduce_sg32`. Dispatcher guarantees 8B-aligned `x_in`/`w_nk` (`K % 128 == 0`).
            (void)qs_smem;
            (void)simd_gid;
            (void)m_dim;
            const uint col = QS_BLOCK_IDX_X();
            if (col >= uint(n_out)) return;

            const uint k_vec = uint(k_dim) >> 2u;
            const device metal::vec<bfloat, 4>* xv =
                reinterpret_cast<const device metal::vec<bfloat, 4>*>(x);
            const device metal::vec<bfloat, 4>* wv =
                reinterpret_cast<const device metal::vec<bfloat, 4>*>(w + size_t(col) * size_t(k_dim));

            float acc = 0.0f;
            for (uint j = simd_lid; j < k_vec; j += 32u) {
                const metal::vec<bfloat, 4> xb = xv[j];
                const metal::vec<bfloat, 4> wb = wv[j];
                acc += float(wb[0]) * float(xb[0]);
                acc += float(wb[1]) * float(xb[1]);
                acc += float(wb[2]) * float(xb[2]);
                acc += float(wb[3]) * float(xb[3]);
            }
            const float v = Traits::reduce_sg32(acc);
            if (simd_lid == 0u) {
                y_out[col] = static_cast<bfloat>(v);
            }
            return;
        }

        (void)qs_smem;
        const int row0 = int(QS_BLOCK_IDX_Y()) * kRows;
        const int tile = int(QS_BLOCK_IDX_Z());
        if (row0 >= m_dim) return;

        const int out_row = tile * (2 * kRps) + int(simd_gid) * kRps;
        if (out_row >= n_out) return;

        if constexpr (kRows > 4) {
            run_tile_wide_rows<Traits>(x, w, y_out, m_dim, n_out, k_dim, row0, out_row, simd_lid);
            return;
        }

        const size_t x_off = size_t(simd_lid) * size_t(kTn);
        const device bfloat* xp0 = x + size_t(row0) * size_t(k_dim) + x_off;
        const device bfloat* xp1 = (kRows > 1 && row0 + 1 < m_dim) ? (x + size_t(row0 + 1) * size_t(k_dim) + x_off) : xp0;
        const device bfloat* xp2 = (kRows > 2 && row0 + 2 < m_dim) ? (x + size_t(row0 + 2) * size_t(k_dim) + x_off) : xp0;
        const device bfloat* xp3 = (kRows > 3 && row0 + 3 < m_dim) ? (x + size_t(row0 + 3) * size_t(k_dim) + x_off) : xp0;

        const int c0 = out_row;
        const int c1 = (kRps > 1 && out_row + 1 < n_out) ? (out_row + 1) : (n_out - 1);
        const int c2 = (kRps > 2 && out_row + 2 < n_out) ? (out_row + 2) : (n_out - 1);
        const int c3 = (kRps > 3 && out_row + 3 < n_out) ? (out_row + 3) : (n_out - 1);

        const device bfloat* w0 = w + size_t(c0) * size_t(k_dim) + x_off;
        const device bfloat* w1 = w + size_t(c1) * size_t(k_dim) + x_off;
        const device bfloat* w2 = w + size_t(c2) * size_t(k_dim) + x_off;
        const device bfloat* w3 = w + size_t(c3) * size_t(k_dim) + x_off;

        float r00 = 0.0f, r01 = 0.0f, r02 = 0.0f, r03 = 0.0f;
        float r10 = 0.0f, r11 = 0.0f, r12 = 0.0f, r13 = 0.0f;
        float r20 = 0.0f, r21 = 0.0f, r22 = 0.0f, r23 = 0.0f;
        float r30 = 0.0f, r31 = 0.0f, r32 = 0.0f, r33 = 0.0f;

        for (int k = 0; k < k_dim; k += kBlockK) {
            const qs_hooks::QsBf16F4 x0 = Traits::load_x4(xp0);
            xp0 += kBlockK;
            qs_hooks::QsBf16F4 x1 = x0;
            qs_hooks::QsBf16F4 x2 = x0;
            qs_hooks::QsBf16F4 x3 = x0;
            if constexpr (kRows > 1) { x1 = Traits::load_x4(xp1); xp1 += kBlockK; }
            if constexpr (kRows > 2) { x2 = Traits::load_x4(xp2); xp2 += kBlockK; }
            if constexpr (kRows > 3) { x3 = Traits::load_x4(xp3); xp3 += kBlockK; }

            step_col<Traits>(w0, x0, r00, x1, r10, x2, r20, x3, r30);
            w0 += kBlockK;
            if constexpr (kRps > 1) {
                step_col<Traits>(w1, x0, r01, x1, r11, x2, r21, x3, r31);
                w1 += kBlockK;
            }
            if constexpr (kRps > 2) {
                step_col<Traits>(w2, x0, r02, x1, r12, x2, r22, x3, r32);
                w2 += kBlockK;
                step_col<Traits>(w3, x0, r03, x1, r13, x2, r23, x3, r33);
                w3 += kBlockK;
            }
        }

        if constexpr (kRps == 4) {
            emit_row4<Traits>(y_out, row0 + 0, out_row, m_dim, n_out, simd_lid, r00, r01, r02, r03);
            if constexpr (kRows > 1) emit_row4<Traits>(y_out, row0 + 1, out_row, m_dim, n_out, simd_lid, r10, r11, r12, r13);
            if constexpr (kRows > 2) emit_row4<Traits>(y_out, row0 + 2, out_row, m_dim, n_out, simd_lid, r20, r21, r22, r23);
            if constexpr (kRows > 3) emit_row4<Traits>(y_out, row0 + 3, out_row, m_dim, n_out, simd_lid, r30, r31, r32, r33);
        } else {
            emit_elem<Traits>(y_out, row0 + 0, out_row + 0, m_dim, n_out, simd_lid, r00);
            if constexpr (kRps > 1) emit_elem<Traits>(y_out, row0 + 0, out_row + 1, m_dim, n_out, simd_lid, r01);
            if constexpr (kRows > 1) {
                emit_elem<Traits>(y_out, row0 + 1, out_row + 0, m_dim, n_out, simd_lid, r10);
                if constexpr (kRps > 1) emit_elem<Traits>(y_out, row0 + 1, out_row + 1, m_dim, n_out, simd_lid, r11);
            }
            if constexpr (kRows > 2) {
                emit_elem<Traits>(y_out, row0 + 2, out_row + 0, m_dim, n_out, simd_lid, r20);
                if constexpr (kRps > 1) emit_elem<Traits>(y_out, row0 + 2, out_row + 1, m_dim, n_out, simd_lid, r21);
            }
            if constexpr (kRows > 3) {
                emit_elem<Traits>(y_out, row0 + 3, out_row + 0, m_dim, n_out, simd_lid, r30);
                if constexpr (kRps > 1) emit_elem<Traits>(y_out, row0 + 3, out_row + 1, m_dim, n_out, simd_lid, r31);
            }
        }
#else
        (void)b;
        (void)p;
        (void)qs_smem;
#endif
    }
};

} // namespace qs_cores

#endif // QS_NAX_BF16_ROW_EXACT_BF16_GEMV_CORE_QKH_HPP
