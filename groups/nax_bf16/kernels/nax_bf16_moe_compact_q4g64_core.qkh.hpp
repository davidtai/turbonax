// SPDX-License-Identifier: Apache-2.0
// Composable Apple Metal 4.0 NAX Compact Active-Tile Affine Q4-G64 MoE Prefill Core
// (`NaxBf16MoeCompactQ4G64Core`) and stateless KGDAG hooks.
//
// ONE core serving BOTH MoE prefill GEMMs via compile-time hook specialization:
//   1. `Mapped=true,  PairSwiglu=true`  (`nax_bf16_moe_compact_q4_g64_gateup_swiglu`):
//        Reads `x [M, K]` via `row_map` (zero `[TA, K]` token copy), interleaves gate+up
//        Q4-G64 weight rows (`32` gate + `32` up = `64` BN rows per TG), runs `16x32x16`
//        Metal 4.0 NAX `matmul2d` in exact `qmm_t_nax` K-order, fuses `sigtab` SwiGLU in
//        registers, and writes ONLY `[TA, I]` `act` (zero `[TA, 2*I]` intermediate!).
//   2. `Mapped=false, PairSwiglu=false` (`nax_bf16_moe_compact_q4_g64_down`):
//        Reads contiguous `act [TA, I]`, computes Q4-G64 `down [E, H, I]`, writes contiguous
//        `[TA, H]` `down_out` (zero `DET_I32` zero-fill, zero atomic scatter!).
//
// Tile geometry (parameterized by `Loader::kBm` = 64 or 128 in ONE core):
//   - `BM=128, BN=64, BK=64`: `TG=256` (8 simdgroups `4x2`), `BKP=72`, double-buffered weight
//     tile `SMEM = 2 * 64 * 72 * 2 = 18,432 B <= 32 KiB`, 1 `threadgroup_barrier` per K=64 step
//     (prefetch next Q4-G64 block overlapped with NAX MMA). Used for both `GateUpSwiglu` and
//     `Down` when `num_tokens <= COMPACT_BM128_MAX_TOKENS` (`1024`).
//   - `BM=64, BN=64, BK=64`: `TG=128` (4 simdgroups `2x2`), `BKP=72`, single-buffered weight
//     tile `SMEM = 64 * 72 * 2 = 9,216 B`, 2 `threadgroup_barrier`s per K=64 step (verbatim
//     main kernels for both `GateUpSwiglu` and `Down` when `num_tokens > COMPACT_BM128_MAX_TOKENS`,
//     verified 0-byte LLVM AIR diff vs main `9dbc4e5b`).
// All accumulators, fragments, and row offsets stay in explicit named SSA registers
// (0 LLVM AIR stack allocas across all graphs).
//
// Grid:
//   - Gate+Up SwiGLU: `(half_n / 32, max_active_tiles_for_bm, 1)`
//   - Down:           `(n_dim / 64,  max_active_tiles_for_bm, 1)`
//   Threadgroups with `gid.y >= tile_count[0]` exit immediately in 1 cycle.

#ifndef QS_NAX_BF16_MOE_COMPACT_Q4G64_CORE_QKH_HPP
#define QS_NAX_BF16_MOE_COMPACT_Q4G64_CORE_QKH_HPP

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
#include <metal_stdlib>
#include <metal_simdgroup>
#endif

namespace qs_hooks {

template <bool Mapped, bool PairSwiglu, int Bm>
struct NaxBf16MoeCompactQ4Loader {
    static_assert(Bm == 64 || Bm == 128, "NaxBf16MoeCompactQ4Loader Bm must be 64 or 128");
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = true;
    QS_STATIC_CONSTEXPR bool kMapped = Mapped;
    QS_STATIC_CONSTEXPR bool kPairSwiglu = PairSwiglu;
    QS_STATIC_CONSTEXPR int kBm = Bm;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) {
        return qs_bf16_to_f32(ctx.qs__op_x[ctx.row_idx]);
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    static QS_DEVICE QS_FORCEINLINE short2 fragCoord(ushort lane) {
        const short qid = short(lane >> 2);
        const short fm = (qid & 4) | ((short(lane) >> 1) & 3);
        const short fn = ((qid & 2) | (short(lane) & 1)) * 4;
        return short2(fn, fm);
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE uint32_t loadTileCount(QS_CONST_REF(Bindings) b) {
        return reinterpret_cast<const device uint32_t*>(b.qs__op_tile_count)[0];
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE uint4 loadTileDesc(QS_CONST_REF(Bindings) b, uint tile_idx) {
        return reinterpret_cast<const device uint4*>(b.qs__op_tiles)[tile_idx];
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void computeRowOffsets(
        QS_CONST_REF(Bindings) b,
        int row_start,
        int tile_rows,
        int tm,
        int K,
        short2 fc,
        thread uint64_t& off00,
        thread uint64_t& off01,
        thread uint64_t& off10,
        thread uint64_t& off11
    ) {
        const int r_max = tile_rows - 1;
        const int r00 = (tm + int(fc.y) + 0)  < r_max ? (tm + int(fc.y) + 0)  : r_max;
        const int r01 = (tm + int(fc.y) + 8)  < r_max ? (tm + int(fc.y) + 8)  : r_max;
        const int r10 = (tm + int(fc.y) + 16) < r_max ? (tm + int(fc.y) + 16) : r_max;
        const int r11 = (tm + int(fc.y) + 24) < r_max ? (tm + int(fc.y) + 24) : r_max;
        if constexpr (Mapped) {
            const device uint32_t* rmap = reinterpret_cast<const device uint32_t*>(b.qs__op_row_map);
            off00 = uint64_t(rmap[row_start + r00]) * uint64_t(K) + uint64_t(fc.x);
            off01 = uint64_t(rmap[row_start + r01]) * uint64_t(K) + uint64_t(fc.x);
            off10 = uint64_t(rmap[row_start + r10]) * uint64_t(K) + uint64_t(fc.x);
            off11 = uint64_t(rmap[row_start + r11]) * uint64_t(K) + uint64_t(fc.x);
        } else {
            off00 = uint64_t(row_start + r00) * uint64_t(K) + uint64_t(fc.x);
            off01 = uint64_t(row_start + r01) * uint64_t(K) + uint64_t(fc.x);
            off10 = uint64_t(row_start + r10) * uint64_t(K) + uint64_t(fc.x);
            off11 = uint64_t(row_start + r11) * uint64_t(K) + uint64_t(fc.x);
        }
    }

    static QS_DEVICE QS_FORCEINLINE void fetchWeightQ4G64(
        const device uint32_t* wsrc_base,
        const device bfloat* ws_base,
        const device bfloat* wb_base,
        int kb,
        thread uint2& wv_out,
        thread float& sc_out,
        thread float& bi_out
    ) {
        // Q4-G64: 8 nibbles/uint32 -> K/8 uint32 words/row, K/64 G64 groups/row.
        // Each of 256 threads loads 2 uint32 words (8 B uint2, 16 Q4 elements) in ONE G64 group.
        wv_out = *reinterpret_cast<const device uint2*>(wsrc_base + (uint64_t(kb) << 3));
        sc_out = float(ws_base[kb]);
        bi_out = float(wb_base[kb]);
    }

    static QS_DEVICE QS_FORCEINLINE void storeWeightQ4G64(
        uint2 wv,
        float sc,
        float bi,
        threadgroup qs_native_bf16* wdst
    ) {
        threadgroup metal::vec<bfloat, 4>* dst4 = reinterpret_cast<threadgroup metal::vec<bfloat, 4>*>(wdst);
        #pragma clang loop unroll(full)
        for (int i = 0; i < 2; ++i) {
            const uint32_t w = wv[i];
            dst4[2 * i + 0] = metal::vec<bfloat, 4>(
                bfloat(sc * float((w >> 0)  & 0xfu) + bi),
                bfloat(sc * float((w >> 4)  & 0xfu) + bi),
                bfloat(sc * float((w >> 8)  & 0xfu) + bi),
                bfloat(sc * float((w >> 12) & 0xfu) + bi)
            );
            dst4[2 * i + 1] = metal::vec<bfloat, 4>(
                bfloat(sc * float((w >> 16) & 0xfu) + bi),
                bfloat(sc * float((w >> 20) & 0xfu) + bi),
                bfloat(sc * float((w >> 24) & 0xfu) + bi),
                bfloat(sc * float((w >> 28) & 0xfu) + bi)
            );
        }
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void loadWeightTileQ4G64(
        QS_CONST_REF(Bindings) b,
        uint64_t wrow,
        int K,
        int k,
        int bj,
        threadgroup qs_native_bf16* wdst
    ) {
        // Verbatim main BM=64 (`TG=128`) Q4-G64 loader: 4 uint32 words (32 nibbles) per thread.
        const uint64_t kw_u32 = uint64_t(K >> 3);
        const uint64_t kg = uint64_t(K >> 6);
        const device uint32_t* wsrc = reinterpret_cast<const device uint32_t*>(b.qs__op_w_q)
            + wrow * kw_u32 + uint64_t(k >> 3) + uint64_t(bj >> 3);
        const uint64_t gi = wrow * kg + uint64_t(k >> 6);
        const float sc = float(reinterpret_cast<const device bfloat*>(b.qs__op_w_s)[gi]);
        const float bi = float(reinterpret_cast<const device bfloat*>(b.qs__op_w_b)[gi]);

        const uint4 wv = *reinterpret_cast<const device uint4*>(wsrc);
        threadgroup metal::vec<bfloat, 4>* dst4 = reinterpret_cast<threadgroup metal::vec<bfloat, 4>*>(wdst);

        #pragma clang loop unroll(full)
        for (int i = 0; i < 4; ++i) {
            const uint32_t w = wv[i];
            dst4[2 * i + 0] = metal::vec<bfloat, 4>(
                bfloat(sc * float((w >> 0)  & 0xfu) + bi),
                bfloat(sc * float((w >> 4)  & 0xfu) + bi),
                bfloat(sc * float((w >> 8)  & 0xfu) + bi),
                bfloat(sc * float((w >> 12) & 0xfu) + bi)
            );
            dst4[2 * i + 1] = metal::vec<bfloat, 4>(
                bfloat(sc * float((w >> 16) & 0xfu) + bi),
                bfloat(sc * float((w >> 20) & 0xfu) + bi),
                bfloat(sc * float((w >> 24) & 0xfu) + bi),
                bfloat(sc * float((w >> 28) & 0xfu) + bi)
            );
        }
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE metal::vec<bfloat, 8> loadAFragPair(
        QS_CONST_REF(Bindings) b,
        uint64_t off_lo,
        uint64_t off_hi,
        int k_col
    ) {
        const device bfloat* x = reinterpret_cast<const device bfloat*>(b.qs__op_x);
        const metal::vec<bfloat, 4> q0 = *reinterpret_cast<const device metal::vec<bfloat, 4>*>(x + off_lo + uint64_t(k_col));
        const metal::vec<bfloat, 4> q1 = *reinterpret_cast<const device metal::vec<bfloat, 4>*>(x + off_hi + uint64_t(k_col));
        metal::vec<bfloat, 8> out;
        out[0] = q0[0]; out[1] = q0[1]; out[2] = q0[2]; out[3] = q0[3];
        out[4] = q1[0]; out[5] = q1[1]; out[6] = q1[2]; out[7] = q1[3];
        return out;
    }

    static QS_DEVICE QS_FORCEINLINE metal::vec<bfloat, 8> loadAFragPairPtr(
        const device bfloat* x_lo,
        const device bfloat* x_hi,
        int k_col
    ) {
        const metal::vec<bfloat, 4> q0 = *reinterpret_cast<const device metal::vec<bfloat, 4>*>(x_lo + k_col);
        const metal::vec<bfloat, 4> q1 = *reinterpret_cast<const device metal::vec<bfloat, 4>*>(x_hi + k_col);
        metal::vec<bfloat, 8> out;
        out[0] = q0[0]; out[1] = q0[1]; out[2] = q0[2]; out[3] = q0[3];
        out[4] = q1[0]; out[5] = q1[1]; out[6] = q1[2]; out[7] = q1[3];
        return out;
    }

    static QS_DEVICE QS_FORCEINLINE metal::vec<bfloat, 8> loadBFrag(
        const threadgroup qs_native_bf16* src,
        short2 fc
    ) {
        constexpr int BKP = 72;
        const metal::vec<bfloat, 4> q0 = *reinterpret_cast<const threadgroup metal::vec<bfloat, 4>*>(
            src + int(fc.y) * BKP + int(fc.x)
        );
        const metal::vec<bfloat, 4> q1 = *reinterpret_cast<const threadgroup metal::vec<bfloat, 4>*>(
            src + (int(fc.y) + 8) * BKP + int(fc.x)
        );
        metal::vec<bfloat, 8> out;
        out[0] = q0[0]; out[1] = q0[1]; out[2] = q0[2]; out[3] = q0[3];
        out[4] = q1[0]; out[5] = q1[1]; out[6] = q1[2]; out[7] = q1[3];
        return out;
    }

    static QS_DEVICE QS_FORCEINLINE void mma16x32x16(
        thread metal::vec<float, 8>& c0,
        thread metal::vec<float, 8>& c1,
        metal::vec<bfloat, 8> a,
        metal::vec<bfloat, 8> b0,
        metal::vec<bfloat, 8> b1
    ) {
        constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
            16, 32, 16, false, true, true, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate
        );
        mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> gemm_op;
        auto ct_a = gemm_op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
        auto ct_b = gemm_op.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
        auto ct_c = gemm_op.template get_destination_cooperative_tensor<
            metal::remove_addrspace_t<decltype(ct_a)>,
            metal::remove_addrspace_t<decltype(ct_b)>,
            float
        >();
        #pragma clang loop unroll(full)
        for (short i = 0; i < 8; ++i) ct_a[i] = a[i];
        #pragma clang loop unroll(full)
        for (short i = 0; i < 8; ++i) {
            ct_b[i] = b0[i];
            ct_b[8 + i] = b1[i];
        }
        #pragma clang loop unroll(full)
        for (short i = 0; i < 8; ++i) {
            ct_c[i] = c0[i];
            ct_c[8 + i] = c1[i];
        }
        gemm_op.run(ct_a, ct_b, ct_c);
        #pragma clang loop unroll(full)
        for (short i = 0; i < 8; ++i) {
            c0[i] = ct_c[i];
            c1[i] = ct_c[8 + i];
        }
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE bfloat lookupSigmoid(QS_CONST_REF(Bindings) b, bfloat x) {
        if constexpr (PairSwiglu) {
            const device bfloat* sigtab = reinterpret_cast<const device bfloat*>(b.qs__op_sigtab);
            return sigtab[as_type<ushort>(x)];
        } else {
            (void)b;
            (void)x;
            return bfloat(0.0f);
        }
    }
#endif
};

template <bool PairSwiglu>
struct NaxBf16MoeCompactQ4Store {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool kPairSwiglu = PairSwiglu;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE void store(float v, QS_CONST_REF(CtxT) ctx) {
        ctx.qs__op_y[ctx.row_idx] = qs_f32_to_bf16(v);
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void storeVec4(
        QS_CONST_REF(Bindings) b,
        uint64_t row,
        uint64_t ld,
        uint64_t col,
        metal::vec<bfloat, 4> val
    ) {
        device bfloat* y = reinterpret_cast<device bfloat*>(b.qs__op_y);
        *reinterpret_cast<device metal::vec<bfloat, 4>*>(y + row * ld + col) = val;
    }
#endif
};

struct NaxBf16MoeCompactQ4GateUpSwigluLoader {
    typedef NaxBf16MoeCompactQ4Loader<true, true, 64> Impl;
    template <typename C> static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(C) ctx) { return Impl::apply(ctx); }
};
struct NaxBf16MoeCompactQ4GateUpSwigluBm128Loader {
    typedef NaxBf16MoeCompactQ4Loader<true, true, 128> Impl;
    template <typename C> static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(C) ctx) { return Impl::apply(ctx); }
};
struct NaxBf16MoeCompactQ4DownLoader {
    typedef NaxBf16MoeCompactQ4Loader<false, false, 64> Impl;
    template <typename C> static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(C) ctx) { return Impl::apply(ctx); }
};
struct NaxBf16MoeCompactQ4DownBm128Loader {
    typedef NaxBf16MoeCompactQ4Loader<false, false, 128> Impl;
    template <typename C> static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(C) ctx) { return Impl::apply(ctx); }
};
struct NaxBf16MoeCompactQ4GateUpSwigluStore {
    typedef NaxBf16MoeCompactQ4Store<true> Impl;
    template <typename C> static QS_DEVICE QS_FORCEINLINE void store(float v, QS_CONST_REF(C) ctx) { Impl::store(v, ctx); }
};
struct NaxBf16MoeCompactQ4DownStore {
    typedef NaxBf16MoeCompactQ4Store<false> Impl;
    template <typename C> static QS_DEVICE QS_FORCEINLINE void store(float v, QS_CONST_REF(C) ctx) { Impl::store(v, ctx); }
};

} // namespace qs_hooks

namespace qs_cores {

template <typename StoreT>
struct qs_nax_bf16_compact_q4_unwrap_store {
    typedef StoreT type;
};

template <typename Pro, typename Mid, typename Epi>
struct qs_nax_bf16_compact_q4_unwrap_store<::QsChain<Pro, Mid, Epi>> {
    typedef Epi type;
};

struct NaxBf16MoeCompactQ4G64Core {
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Loader, typename Store, typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void storeSwigluRow(
        QS_CONST_REF(Bindings) b,
        int row_start,
        int tm,
        int lr,
        int rows_left,
        int ldy,
        int out_col,
        metal::vec<float, 4> g4,
        metal::vec<float, 4> u4
    ) {
        if (lr >= rows_left) return;
        const bfloat g0 = bfloat(g4[0]);
        const bfloat g1 = bfloat(g4[1]);
        const bfloat g2 = bfloat(g4[2]);
        const bfloat g3 = bfloat(g4[3]);
        const bfloat a0 = bfloat(g0 * Loader::lookupSigmoid(b, g0));
        const bfloat a1 = bfloat(g1 * Loader::lookupSigmoid(b, g1));
        const bfloat a2 = bfloat(g2 * Loader::lookupSigmoid(b, g2));
        const bfloat a3 = bfloat(g3 * Loader::lookupSigmoid(b, g3));
        const metal::vec<bfloat, 4> out(
            bfloat(a0 * bfloat(u4[0])),
            bfloat(a1 * bfloat(u4[1])),
            bfloat(a2 * bfloat(u4[2])),
            bfloat(a3 * bfloat(u4[3]))
        );
        Store::storeVec4(b, uint64_t(row_start + tm + lr), uint64_t(ldy), uint64_t(out_col), out);
    }

    template <typename Store, typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void storeDownRow(
        QS_CONST_REF(Bindings) b,
        int row_start,
        int tm,
        int lr,
        int rows_left,
        int ldy,
        int out_col0,
        metal::vec<float, 4> v0,
        metal::vec<float, 4> v1
    ) {
        if (lr >= rows_left) return;
        const uint64_t r = uint64_t(row_start + tm + lr);
        Store::storeVec4(b, r, uint64_t(ldy), uint64_t(out_col0),      metal::vec<bfloat, 4>(bfloat(v0[0]), bfloat(v0[1]), bfloat(v0[2]), bfloat(v0[3])));
        Store::storeVec4(b, r, uint64_t(ldy), uint64_t(out_col0 + 16), metal::vec<bfloat, 4>(bfloat(v1[0]), bfloat(v1[1]), bfloat(v1[2]), bfloat(v1[3])));
    }

    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) params,
        QS_SHARED_PTR(qs_native_bf16) ws
        QS_METAL_MIN_TIDX_ATTRS
    ) {
        typedef typename Binding::in_t::Impl Loader;
        typedef typename qs_nax_bf16_compact_q4_unwrap_store<typename Binding::store_t>::type::Impl Store;

        constexpr int BKP = 72; // 64 + 16 / sizeof(bfloat)
        constexpr int kTile = 64 * BKP; // 4,608 bfloat = 9,216 B per buffer
        constexpr bool kDoubleBuf = (Loader::kBm == 128);

        const uint tile_idx = QS_BLOCK_IDX_Y();
        if (tile_idx >= Loader::loadTileCount(b)) return;
        const uint4 desc = Loader::loadTileDesc(b, tile_idx);
        const int row_start = int(desc.x);
        const uint32_t expert = desc.y;
        const int tile_rows = int(desc.z);
        if (tile_rows <= 0) return;

        const int N = int(params.qs__op_n_dim);
        const int K = int(params.qs__op_k_dim);
        const uint t = QS_THREAD_IDX_FLAT();
        const uint sg = QS_HW_WARP_ID();
        const ushort lane = ushort(QS_HW_LANE_ID());

        const int bi = kDoubleBuf ? (int(t) >> 2) : (int(t) >> 1);            // 0..63
        const int bj = kDoubleBuf ? ((int(t) & 3) << 4) : ((int(t) & 1) << 5); // 0,16,32,48 or 0,32
        threadgroup qs_native_bf16* wdst0 = ws + bi * BKP + bj;

        const int half_n = N >> 1;
        uint64_t wrow;
        int out_col_base;
        int ldy;
        if constexpr (Loader::kPairSwiglu) {
            // Fused [E, 2*half_n, K] gate_up bank: gate rows 0..half_n-1, up rows half_n..2*half_n-1.
            // Interleave 16-row blocks so each simdgroup holds (gate, up) in (c0, c1)!
            const int w_col = int(QS_BLOCK_IDX_X()) * 32;
            const int w_off = ((bi >> 5) << 4) + (bi & 15);
            const bool use_up = ((bi >> 4) & 1) != 0;
            wrow = uint64_t(expert) * uint64_t(N) + uint64_t(w_col + w_off + (use_up ? half_n : 0));
            out_col_base = w_col + 16 * int(sg & 1u);
            ldy = half_n;
        } else {
            const int y_col = int(QS_BLOCK_IDX_X()) * 64;
            wrow = uint64_t(expert) * uint64_t(N) + uint64_t(y_col + bi);
            out_col_base = y_col + 32 * int(sg & 1u);
            ldy = N;
        }

        const int tm = 32 * int(sg >> 1);    // BM=128: 0,32,64,96; BM=64: 0,32
        const int tn = 32 * int(sg & 1u);    // 0 or 32
        const short2 fc = Loader::fragCoord(lane);
        const int rows_left = tile_rows - tm;
        const bool sg_active = rows_left > 0;
        const bool has_hi_m = rows_left > 16;

        uint64_t off00 = 0u, off01 = 0u, off10 = 0u, off11 = 0u;
        if (sg_active) {
            Loader::computeRowOffsets(b, row_start, tile_rows, tm, K, fc, off00, off01, off10, off11);
        }

        metal::vec<float, 8> c00 = metal::vec<float, 8>(0.0f);
        metal::vec<float, 8> c01 = metal::vec<float, 8>(0.0f);
        metal::vec<float, 8> c10 = metal::vec<float, 8>(0.0f);
        metal::vec<float, 8> c11 = metal::vec<float, 8>(0.0f);

        const threadgroup qs_native_bf16* wt0 = ws + tn * BKP;

        if constexpr (kDoubleBuf) {
            const uint64_t kw_u32 = uint64_t(K >> 3);
            const uint64_t kg = uint64_t(K >> 6);
            const device uint32_t* wsrc_base = reinterpret_cast<const device uint32_t*>(b.qs__op_w_q)
                + wrow * kw_u32 + uint64_t(bj >> 3);
            const device bfloat* ws_base = reinterpret_cast<const device bfloat*>(b.qs__op_w_s) + wrow * kg;
            const device bfloat* wb_base = reinterpret_cast<const device bfloat*>(b.qs__op_w_b) + wrow * kg;
            const device bfloat* x_base = reinterpret_cast<const device bfloat*>(b.qs__op_x);
            const device bfloat* x00 = x_base + off00;
            const device bfloat* x01 = x_base + off01;
            const device bfloat* x10 = x_base + off10;
            const device bfloat* x11 = x_base + off11;

            threadgroup qs_native_bf16* wdst1 = wdst0 + kTile;
            const threadgroup qs_native_bf16* wt1 = wt0 + kTile;
            const int K_it = K >> 6;

            uint2 wv = uint2(0u);
            float sc = 0.0f;
            float bi_v = 0.0f;
            Loader::fetchWeightQ4G64(wsrc_base, ws_base, wb_base, 0, wv, sc, bi_v);
            Loader::storeWeightQ4G64(wv, sc, bi_v, wdst0);
            metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);

            for (int kb = 0; kb < K_it; ++kb) {
                const bool more = (kb + 1) < K_it;
                if (more) {
                    Loader::fetchWeightQ4G64(wsrc_base, ws_base, wb_base, kb + 1, wv, sc, bi_v);
                }

                if (sg_active) {
                    const threadgroup qs_native_bf16* wt = ((kb & 1) == 0) ? wt0 : wt1;
                    const int k = kb << 6;
                    #pragma clang loop unroll(full)
                    for (short kk1 = 0; kk1 < 64; kk1 += 32) {
                        const metal::vec<bfloat, 8> b00 = Loader::loadBFrag(wt + 0  * BKP + int(kk1) + 0,  fc);
                        const metal::vec<bfloat, 8> b01 = Loader::loadBFrag(wt + 0  * BKP + int(kk1) + 16, fc);
                        const metal::vec<bfloat, 8> b10 = Loader::loadBFrag(wt + 16 * BKP + int(kk1) + 0,  fc);
                        const metal::vec<bfloat, 8> b11 = Loader::loadBFrag(wt + 16 * BKP + int(kk1) + 16, fc);

                        const metal::vec<bfloat, 8> a00 = Loader::loadAFragPairPtr(x00, x01, k + int(kk1) + 0);
                        const metal::vec<bfloat, 8> a01 = Loader::loadAFragPairPtr(x00, x01, k + int(kk1) + 16);
                        Loader::mma16x32x16(c00, c01, a00, b00, b10);
                        Loader::mma16x32x16(c00, c01, a01, b01, b11);

                        if (has_hi_m) {
                            const metal::vec<bfloat, 8> a10 = Loader::loadAFragPairPtr(x10, x11, k + int(kk1) + 0);
                            const metal::vec<bfloat, 8> a11 = Loader::loadAFragPairPtr(x10, x11, k + int(kk1) + 16);
                            Loader::mma16x32x16(c10, c11, a10, b00, b10);
                            Loader::mma16x32x16(c10, c11, a11, b01, b11);
                        }
                    }
                }

                if (more) {
                    Loader::storeWeightQ4G64(wv, sc, bi_v, (((kb + 1) & 1) == 0) ? wdst0 : wdst1);
                    metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
                }
            }
        } else {
            // Verbatim main BM=64 2-barrier K-loop and load order (a00..a11 -> b00..b11 -> 4 MMAs).
            for (int k = 0; k < K; k += 64) {
                metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
                Loader::loadWeightTileQ4G64(b, wrow, K, k, bj, wdst0);
                metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);

                if (sg_active) {
                    #pragma clang loop unroll(disable)
                    for (short kk1 = 0; kk1 < 64; kk1 += 32) {
                        const metal::vec<bfloat, 8> a00 = Loader::loadAFragPair(b, off00, off01, k + int(kk1) + 0);
                        const metal::vec<bfloat, 8> a01 = Loader::loadAFragPair(b, off00, off01, k + int(kk1) + 16);
                        const metal::vec<bfloat, 8> a10 = Loader::loadAFragPair(b, off10, off11, k + int(kk1) + 0);
                        const metal::vec<bfloat, 8> a11 = Loader::loadAFragPair(b, off10, off11, k + int(kk1) + 16);

                        const metal::vec<bfloat, 8> b00 = Loader::loadBFrag(wt0 + 0  * BKP + int(kk1) + 0,  fc);
                        const metal::vec<bfloat, 8> b01 = Loader::loadBFrag(wt0 + 0  * BKP + int(kk1) + 16, fc);
                        const metal::vec<bfloat, 8> b10 = Loader::loadBFrag(wt0 + 16 * BKP + int(kk1) + 0,  fc);
                        const metal::vec<bfloat, 8> b11 = Loader::loadBFrag(wt0 + 16 * BKP + int(kk1) + 16, fc);

                        Loader::mma16x32x16(c00, c01, a00, b00, b10);
                        Loader::mma16x32x16(c00, c01, a01, b01, b11);
                        Loader::mma16x32x16(c10, c11, a10, b00, b10);
                        Loader::mma16x32x16(c10, c11, a11, b01, b11);
                    }
                }
            }
        }

        if (!sg_active) return;

        const metal::vec<float, 4> c00_lo(c00[0], c00[1], c00[2], c00[3]);
        const metal::vec<float, 4> c00_hi(c00[4], c00[5], c00[6], c00[7]);
        const metal::vec<float, 4> c01_lo(c01[0], c01[1], c01[2], c01[3]);
        const metal::vec<float, 4> c01_hi(c01[4], c01[5], c01[6], c01[7]);

        if constexpr (!kDoubleBuf) {
            const metal::vec<float, 4> c10_lo(c10[0], c10[1], c10[2], c10[3]);
            const metal::vec<float, 4> c10_hi(c10[4], c10[5], c10[6], c10[7]);
            const metal::vec<float, 4> c11_lo(c11[0], c11[1], c11[2], c11[3]);
            const metal::vec<float, 4> c11_hi(c11[4], c11[5], c11[6], c11[7]);

            const int lr00 = 0 + int(fc.y);
            const int lr01 = 8 + int(fc.y);
            const int lr10 = 16 + int(fc.y);
            const int lr11 = 24 + int(fc.y);
            const int out_col = out_col_base + int(fc.x);

            if constexpr (Loader::kPairSwiglu) {
                storeSwigluRow<Loader, Store>(b, row_start, tm, lr00, rows_left, ldy, out_col, c00_lo, c01_lo);
                storeSwigluRow<Loader, Store>(b, row_start, tm, lr01, rows_left, ldy, out_col, c00_hi, c01_hi);
                storeSwigluRow<Loader, Store>(b, row_start, tm, lr10, rows_left, ldy, out_col, c10_lo, c11_lo);
                storeSwigluRow<Loader, Store>(b, row_start, tm, lr11, rows_left, ldy, out_col, c10_hi, c11_hi);
            } else {
                storeDownRow<Store>(b, row_start, tm, lr00, rows_left, ldy, out_col, c00_lo, c01_lo);
                storeDownRow<Store>(b, row_start, tm, lr01, rows_left, ldy, out_col, c00_hi, c01_hi);
                storeDownRow<Store>(b, row_start, tm, lr10, rows_left, ldy, out_col, c10_lo, c11_lo);
                storeDownRow<Store>(b, row_start, tm, lr11, rows_left, ldy, out_col, c10_hi, c11_hi);
            }
            return;
        }

        const int lr00 = 0 + int(fc.y);
        const int lr01 = 8 + int(fc.y);
        const int lr10 = 16 + int(fc.y);
        const int lr11 = 24 + int(fc.y);
        const int out_col = out_col_base + int(fc.x);

        if constexpr (Loader::kPairSwiglu) {
            storeSwigluRow<Loader, Store>(b, row_start, tm, lr00, rows_left, ldy, out_col, c00_lo, c01_lo);
            storeSwigluRow<Loader, Store>(b, row_start, tm, lr01, rows_left, ldy, out_col, c00_hi, c01_hi);
            if (has_hi_m) {
                const metal::vec<float, 4> c10_lo(c10[0], c10[1], c10[2], c10[3]);
                const metal::vec<float, 4> c10_hi(c10[4], c10[5], c10[6], c10[7]);
                const metal::vec<float, 4> c11_lo(c11[0], c11[1], c11[2], c11[3]);
                const metal::vec<float, 4> c11_hi(c11[4], c11[5], c11[6], c11[7]);
                storeSwigluRow<Loader, Store>(b, row_start, tm, lr10, rows_left, ldy, out_col, c10_lo, c11_lo);
                storeSwigluRow<Loader, Store>(b, row_start, tm, lr11, rows_left, ldy, out_col, c10_hi, c11_hi);
            }
        } else {
            storeDownRow<Store>(b, row_start, tm, lr00, rows_left, ldy, out_col, c00_lo, c01_lo);
            storeDownRow<Store>(b, row_start, tm, lr01, rows_left, ldy, out_col, c00_hi, c01_hi);
            if (has_hi_m) {
                const metal::vec<float, 4> c10_lo(c10[0], c10[1], c10[2], c10[3]);
                const metal::vec<float, 4> c10_hi(c10[4], c10[5], c10[6], c10[7]);
                const metal::vec<float, 4> c11_lo(c11[0], c11[1], c11[2], c11[3]);
                const metal::vec<float, 4> c11_hi(c11[4], c11[5], c11[6], c11[7]);
                storeDownRow<Store>(b, row_start, tm, lr10, rows_left, ldy, out_col, c10_lo, c11_lo);
                storeDownRow<Store>(b, row_start, tm, lr11, rows_left, ldy, out_col, c10_hi, c11_hi);
            }
        }
    }
#endif
};

} // namespace qs_cores

#endif // QS_NAX_BF16_MOE_COMPACT_Q4G64_CORE_QKH_HPP
