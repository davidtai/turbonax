// SPDX-License-Identifier: Apache-2.0
// Composable Apple Metal 4.0 Prefill Coop B256 HINT8 MoE Stage-1 Core (`FUSED_MOE_MODE == 36`).
//
// Exact 0-ULP equivalence with v1 `src/w8a8/hint8_moe_fused.metal` (`FUSED_MOE_MODE == 36`):
//   - `L157`: `hint8_moe_coop_stage1_split_sw_direct_b256`
//       (`OUT_T=bfloat16, K=2048, INTER=512, BM_T=64, BN_T=64, NSG_T=8, TILE_X=1, FAST_SILU=0,
//        PIPE_T=0, M36_OPA=0, M36_OVERLAP_T=0`, single-buffer `W_GU`, `Stage1SingleWeightHook`)
//   - `L315`: `hint8_moe_coop_stage1_split_sw_direct_b256_splitw`
//       (same geometry + `SPLIT_W=1, E_HALF=1`, split `W_LO`/`W_HI`, `Stage1SplitWeightHook`)
//
// SMEM layout (`14,592 B <= 16,384 B`, 16-byte aligned):
//   [0, 8192)       : `xa` (`BM=64 x BK=128` int8 gathered activations)
//   [8192, 8448)    : `rmap_s` (`BM=64` u32 row indices)
//   [8448, 10496)   : `sw0` (`KG=8 x BN=64` f32 gate weight scales)
//   [10496, 12544)  : `sw1` (`KG=8 x BN=64` f32 up weight scales)
//   [12544, 14592)  : `sx` (`KG=8 x BM=64` f32 activation scales)

#ifndef QS_MOE_COOP_STAGE1_B256_CORE_QKH_HPP
#define QS_MOE_COOP_STAGE1_B256_CORE_QKH_HPP

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
#include <metal_stdlib>
#include <metal_simdgroup>
#endif

#ifndef TNX_SUPPORTED_K_OUT
#error "TNX_SUPPORTED_K_OUT must be defined by turbonax-fusion-gen from graphs.SUPPORTED_K_OUT"
#endif
#ifndef TNX_SUPPORTED_INTER
#error "TNX_SUPPORTED_INTER must be defined by turbonax-fusion-gen from graphs.SUPPORTED_INTER"
#endif
#ifndef TNX_COOP_S1_BM
#error "TNX_COOP_S1_BM must be defined by turbonax-fusion-gen from graphs.COOP_S1_BM"
#endif
#ifndef TNX_COOP_S1_BN
#error "TNX_COOP_S1_BN must be defined by turbonax-fusion-gen from graphs.COOP_S1_BN"
#endif
#ifndef TNX_COOP_S1_NSG
#error "TNX_COOP_S1_NSG must be defined by turbonax-fusion-gen from graphs.COOP_S1_NSG"
#endif
#ifndef TNX_COOP_S1_FG
#error "TNX_COOP_S1_FG must be defined by turbonax-fusion-gen from graphs.COOP_S1_FG"
#endif
#ifndef TNX_COOP_S1_BK
#error "TNX_COOP_S1_BK must be defined by turbonax-fusion-gen from graphs.COOP_S1_BK"
#endif

static_assert(TNX_COOP_S1_FG == 256, "Coop Stage-1 B256 requires FG == 256");
static_assert(TNX_COOP_S1_BK == 128, "Coop Stage-1 B256 requires BK == 128");
static_assert(
    TNX_SUPPORTED_K_OUT >= TNX_COOP_S1_FG && (TNX_SUPPORTED_K_OUT % TNX_COOP_S1_FG) == 0,
    "Coop Stage-1 B256 requires K >= 256 and K % 256 == 0"
);
static_assert(
    TNX_SUPPORTED_INTER >= TNX_COOP_S1_FG && (TNX_SUPPORTED_INTER % TNX_COOP_S1_FG) == 0,
    "Coop Stage-1 B256 requires INTER >= 256 and INTER % 256 == 0"
);
static_assert(TNX_COOP_S1_BM == 64 && TNX_COOP_S1_BN == 64 && TNX_COOP_S1_NSG == 8, "Served Coop Stage-1 B256 requires BM=64, BN=64, NSG=8");

namespace qs_hooks {

/// Swappable Stage-1 weight-source hook (`L157`): single contiguous `w_gu [E, 2*INTER, K]` int8.
struct Stage1SingleWeightHook {
    QS_STATIC_CONSTEXPR bool is_split_w = false;
    QS_STATIC_CONSTEXPR bool uses_tgp_b = false;
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE const device int8_t* weight_base_for_expert(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        uint ex,
        int inter,
        int k
    ) {
        (void)p;
        return b.qs__op_w_gu + (size_t(ex) * size_t(2 * inter)) * size_t(k);
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE device int8_t* weight_type_ptr(QS_CONST_REF(Bindings) b) {
        return const_cast<device int8_t*>(b.qs__op_w_gu);
    }
#endif
};

/// Swappable Stage-1 weight-source hook (`L315`): split `w_lo [E_HALF, 2*INTER, K]` and
/// `w_hi [E - E_HALF, 2*INTER, K]` int8 partitioned at `p.qs__op_e_half`.
struct Stage1SplitWeightHook {
    QS_STATIC_CONSTEXPR bool is_split_w = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_b = false;
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE const device int8_t* weight_base_for_expert(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        uint ex,
        int inter,
        int k
    ) {
        const uint eh = p.qs__op_e_half;
        const bool is_lo = (ex < eh);
        const device int8_t* base = is_lo ? b.qs__op_w_lo : b.qs__op_w_hi;
        const size_t local_ex = size_t(is_lo ? ex : (ex - eh));
        return base + (local_ex * size_t(2 * inter)) * size_t(k);
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE device int8_t* weight_type_ptr(QS_CONST_REF(Bindings) b) {
        return const_cast<device int8_t*>(b.qs__op_w_lo);
    }
#endif
};

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
static constant int8_t qs_s1_hint4l_lut_g16[256] = {
     -36,  -27,  -21,  -16,  -12,   -9,   -5,   -2,    2,    5,    9,   12,   16,   21,   27,   36,
     -42,  -32,  -25,  -19,  -14,  -10,   -6,   -2,    2,    6,   10,   14,   19,   25,   32,   42,
     -48,  -36,  -28,  -22,  -16,  -11,   -7,   -2,    2,    7,   11,   16,   22,   28,   36,   48,
     -54,  -41,  -32,  -25,  -19,  -13,   -8,   -3,    3,    8,   13,   19,   25,   32,   41,   54,
     -60,  -45,  -35,  -28,  -21,  -14,   -9,   -3,    3,    9,   14,   21,   28,   35,   45,   60,
     -66,  -50,  -39,  -30,  -23,  -16,   -9,   -3,    3,    9,   16,   23,   30,   39,   50,   66,
     -72,  -55,  -43,  -33,  -25,  -17,  -10,   -3,    3,   10,   17,   25,   33,   43,   55,   72,
     -78,  -59,  -46,  -36,  -27,  -19,  -11,   -4,    4,   11,   19,   27,   36,   46,   59,   78,
     -83,  -64,  -50,  -39,  -29,  -20,  -12,   -4,    4,   12,   20,   29,   39,   50,   64,   83,
     -90,  -68,  -54,  -42,  -31,  -22,  -13,   -4,    4,   13,   22,   31,   42,   54,   68,   90,
    -100,  -71,  -57,  -44,  -33,  -23,  -14,   -5,    5,   14,   23,   33,   44,   57,   71,  100,
     -94,  -78,  -61,  -47,  -35,  -25,  -15,   -5,    5,   15,   25,   35,   47,   61,   78,   94,
    -110,  -76,  -64,  -50,  -37,  -26,  -15,   -5,    5,   15,   26,   37,   50,   64,   76,  110,
    -104,  -84,  -68,  -53,  -40,  -28,  -16,   -5,    5,   16,   28,   40,   53,   68,   84,  104,
    -117,  -88,  -73,  -56,  -42,  -29,  -17,   -6,    6,   17,   29,   42,   56,   73,   88,  117,
    -127,  -91,  -75,  -58,  -44,  -31,  -18,   -6,    6,   18,   31,   44,   58,   75,   91,  127
};
#endif

/// Swappable Stage-1 weight-source hook (HINT4L-G16 inline unpack, f1): reads packed 4-bit
/// `w_gu_pack [E, 2*INTER, K/2] u8` + `ms_gu [E, 2*INTER, K/256] u64` and cooperatively unpacks
/// one `BN x BK` (`64 x 128` = 8 KiB) `int8_t` tile into threadgroup SRAM for `matmul2d`.
struct Stage1Hint4lWeightHook {
    QS_STATIC_CONSTEXPR bool is_split_w = false;
    QS_STATIC_CONSTEXPR bool uses_tgp_b = true;
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    static QS_DEVICE QS_FORCEINLINE uint4 unpack_chunk16(uint2 pw, uint m4) {
        const constant int8_t* lut = qs_s1_hint4l_lut_g16 + (m4 << 4);
        const uint a = pw.x;
        const uint b = pw.y;
        const uint p0 =
            uint(uchar(lut[a & 0xFu])) |
            (uint(uchar(lut[(a >> 4) & 0xFu])) << 8) |
            (uint(uchar(lut[(a >> 8) & 0xFu])) << 16) |
            (uint(uchar(lut[(a >> 12) & 0xFu])) << 24);
        const uint p1 =
            uint(uchar(lut[(a >> 16) & 0xFu])) |
            (uint(uchar(lut[(a >> 20) & 0xFu])) << 8) |
            (uint(uchar(lut[(a >> 24) & 0xFu])) << 16) |
            (uint(uchar(lut[(a >> 28) & 0xFu])) << 24);
        const uint p2 =
            uint(uchar(lut[b & 0xFu])) |
            (uint(uchar(lut[(b >> 4) & 0xFu])) << 8) |
            (uint(uchar(lut[(b >> 8) & 0xFu])) << 16) |
            (uint(uchar(lut[(b >> 12) & 0xFu])) << 24);
        const uint p3 =
            uint(uchar(lut[(b >> 16) & 0xFu])) |
            (uint(uchar(lut[(b >> 20) & 0xFu])) << 8) |
            (uint(uchar(lut[(b >> 24) & 0xFu])) << 16) |
            (uint(uchar(lut[(b >> 28) & 0xFu])) << 24);
        return uint4(p0, p1, p2, p3);
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void unpack_tile(
        QS_CONST_REF(Bindings) b,
        threadgroup int8_t* wb,
        size_t row0,
        size_t row1,
        uint c_in_row,
        int b_i,
        int hk,
        int k_dim,
        int kg,
        int bk
    ) {
        const size_t k_chunks16 = size_t(k_dim >> 4);
        const size_t chunk_off = size_t(b_i * 16 + hk * 8) + size_t(c_in_row);
        const uint sh = (uint(hk * 8) + c_in_row) << 2;
        const device uint2* w_pack2 = reinterpret_cast<const device uint2*>(b.qs__op_w_gu_pack);

        const uint2 pw0 = w_pack2[row0 * k_chunks16 + chunk_off];
        const ulong m64_0 = b.qs__op_ms_gu[row0 * size_t(kg) + size_t(b_i)];
        const uint m4_0 = uint((m64_0 >> sh) & 0xFul);

        const uint2 pw1 = w_pack2[row1 * k_chunks16 + chunk_off];
        const ulong m64_1 = b.qs__op_ms_gu[row1 * size_t(kg) + size_t(b_i)];
        const uint m4_1 = uint((m64_1 >> sh) & 0xFul);

        const size_t r0_local = size_t(row0 & 31u);
        *reinterpret_cast<threadgroup uint4*>(wb + r0_local * size_t(bk) + size_t(c_in_row) * 16u) =
            unpack_chunk16(pw0, m4_0);
        *reinterpret_cast<threadgroup uint4*>(wb + (r0_local + 32u) * size_t(bk) + size_t(c_in_row) * 16u) =
            unpack_chunk16(pw1, m4_1);
    }
#endif
};

/// Input loader for inline-unpack HINT4L-G16 Coop Stage-1 (f1).
struct MoeCoopStage1Hint4lLoader {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = false;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = true;
    QS_STATIC_CONSTEXPR int kK = TNX_SUPPORTED_K_OUT;
    QS_STATIC_CONSTEXPR int kInter = TNX_SUPPORTED_INTER;
    QS_STATIC_CONSTEXPR int kBM = TNX_COOP_S1_BM;
    QS_STATIC_CONSTEXPR int kBN = TNX_COOP_S1_BN;
    QS_STATIC_CONSTEXPR int kNSG = TNX_COOP_S1_NSG;
    QS_STATIC_CONSTEXPR int kFG = TNX_COOP_S1_FG;
    QS_STATIC_CONSTEXPR int kBK = TNX_COOP_S1_BK;
};

/// Input loader for single-weight Coop Stage-1 (`L157`).
struct MoeCoopStage1Loader {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;
    QS_STATIC_CONSTEXPR int kK = TNX_SUPPORTED_K_OUT;
    QS_STATIC_CONSTEXPR int kInter = TNX_SUPPORTED_INTER;
    QS_STATIC_CONSTEXPR int kBM = TNX_COOP_S1_BM;
    QS_STATIC_CONSTEXPR int kBN = TNX_COOP_S1_BN;
    QS_STATIC_CONSTEXPR int kNSG = TNX_COOP_S1_NSG;
    QS_STATIC_CONSTEXPR int kFG = TNX_COOP_S1_FG;
    QS_STATIC_CONSTEXPR int kBK = TNX_COOP_S1_BK;
};

/// Input loader for split-weight Coop Stage-1 (`L315`).
struct MoeCoopStage1SplitWLoader {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;
    QS_STATIC_CONSTEXPR int kK = TNX_SUPPORTED_K_OUT;
    QS_STATIC_CONSTEXPR int kInter = TNX_SUPPORTED_INTER;
    QS_STATIC_CONSTEXPR int kBM = TNX_COOP_S1_BM;
    QS_STATIC_CONSTEXPR int kBN = TNX_COOP_S1_BN;
    QS_STATIC_CONSTEXPR int kNSG = TNX_COOP_S1_NSG;
    QS_STATIC_CONSTEXPR int kFG = TNX_COOP_S1_FG;
    QS_STATIC_CONSTEXPR int kBK = TNX_COOP_S1_BK;
};

/// BF16 SwiGLU activation store (`act_sw [total_pairs, INTER] bf16`).
struct MoeCoopStage1Bf16Store {
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE device bfloat* act_sw_ptr(QS_CONST_REF(Bindings) b) {
        return reinterpret_cast<device bfloat*>(b.qs__op_act_sw);
    }
#endif
};

} // namespace qs_hooks

namespace qs_cores {

template <typename T>
struct qs_coop_s1_unwrap_in {
    typedef T loader_t;
    typedef ::qs_hooks::Stage1SingleWeightHook weight_t;
};

template <typename Pro, typename Mid, typename Epi>
struct qs_coop_s1_unwrap_in<::QsChain<Pro, Mid, Epi>> {
    typedef Mid loader_t;
    typedef Epi weight_t;
};

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400

// Always-inline held-mask helper (mirrors src/mpp.metal::tnx_held_mask without unintended outlining).
template <int CAP, typename C>
static QS_DEVICE QS_FORCEINLINE ulong qs_coop_s1_held_mask(thread C& c, thread bool& over) {
    static_assert(CAP <= 64, "one bit an element");
    over = over || short(c.get_capacity()) > CAP;
    ulong m = 0;
#pragma clang loop unroll(full)
    for (short i = 0; i < CAP; i++) m |= tnx_held(c, i) ? (1ul << i) : 0ul;
    return m;
}

static QS_DEVICE QS_FORCEINLINE float qs_coop_s1_silu_exact(float gv) {
    return gv / (1.0f + metal::exp(-gv));
}

#endif // __METAL_VERSION__ >= 400

/// Composable Prefill Coop B256 Direct-Gather Stage-1 + SwiGLU core (`L157` single-W, `L315` split-W).
struct MoeCoopStage1DirectB256Core {
    template <typename Binding>
    static constexpr qs_u32 smem_bytes() {
        typedef typename qs_coop_s1_unwrap_in<typename Binding::in_t>::weight_t WeightHook;
        constexpr int BM = TNX_COOP_S1_BM;
        constexpr int BN = TNX_COOP_S1_BN;
        constexpr int BK = TNX_COOP_S1_BK;
        constexpr int KG = TNX_SUPPORTED_K_OUT / TNX_COOP_S1_FG;
        constexpr qs_u32 base = qs_u32(BM * BK + BM * 4 + KG * (2 * BN + BM) * 4);
        return WeightHook::uses_tgp_b ? (base + qs_u32(BN * BK)) : base;
    }

    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        QS_SHARED_PTR(qs_u8) smem
        QS_METAL_MIN_ATTRS
    ) {
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
        using namespace mpp::tensor_ops;
        typedef typename qs_coop_s1_unwrap_in<typename Binding::in_t>::loader_t Loader;
        typedef typename qs_coop_s1_unwrap_in<typename Binding::in_t>::weight_t WeightHook;
        typedef typename Binding::store_t Store;

        constexpr int K = Loader::kK;
        constexpr int INTER = Loader::kInter;
        constexpr int BM = Loader::kBM;
        constexpr int BN = Loader::kBN;
        constexpr int NSG = Loader::kNSG;
        constexpr int NT = 32 * NSG;
        constexpr int FG = Loader::kFG;
        constexpr int BK = Loader::kBK;
        constexpr int KG = K / FG;
        constexpr int CAP = (BM * BN) / NT;

        constexpr int XA_BYTES = BM * BK;
        constexpr int RMAP_BYTES = BM * 4;
        constexpr bool USE_ALL_WS = ((2 * BN + BM) * KG * 4) <= 7680;
        static_assert(USE_ALL_WS, "Served Coop Stage-1 B256 expects USE_ALL_WS (6144 B <= 7680 B)");
        constexpr int SC_BYTES = KG * (2 * BN + BM) * 4;
        constexpr int SMEM = XA_BYTES + RMAP_BYTES + SC_BYTES;
        static_assert(SMEM <= 16384, "Coop Stage-1 B256 SMEM exceeds 16 KB");

        constexpr int VEC_PER_ROW = BK / 16;
        constexpr int ROWS_PER_PASS = NT / VEC_PER_ROW;
        constexpr int N_PASSES = BM / ROWS_PER_PASS;
        static_assert(N_PASSES >= 1 && (BM % ROWS_PER_PASS) == 0, "invalid Coop Stage-1 gather passes");

        const uint sgid = qs_sgi;
        const uint lane = qs_lane;
        const uint tid = sgid * 32u + lane;
        const uint tc = b.qs__op_tcount[0];
        const uint n_tiles = uint(INTER / BN);
        const uint nblk = qs_tgid3.y;
        const uint tile_i = qs_tgid3.x;
        if (tc == 0u || nblk >= n_tiles || tile_i >= tc) return;

        const uint4 td0 = reinterpret_cast<const device uint4*>(b.qs__op_tiles)[tile_i];
        const int row_s0 = int(td0.x);
        const uint ex = td0.y;
        const int tr0 = int(td0.z);
        if (tr0 <= 0) return;

        const int col_base = int(nblk) * BN;
        const size_t xs_rows = size_t(p.qs__op_m_rows);

        if constexpr (!WeightHook::uses_tgp_b) {
            const size_t wg_off = size_t(col_base) * size_t(K);
            const size_t wu_off = size_t(INTER + col_base) * size_t(K);

            threadgroup int8_t* xa = reinterpret_cast<threadgroup int8_t*>(smem);
            threadgroup uint* rmap_s = reinterpret_cast<threadgroup uint*>(smem + XA_BYTES);
            threadgroup float* sw0 = reinterpret_cast<threadgroup float*>(smem + XA_BYTES + RMAP_BYTES);
            threadgroup float* sw1 = sw0 + KG * BN;
            threadgroup float* sx = sw1 + KG * BN;

            const int r0_ld = int(tid) / VEC_PER_ROW;
            const int k_ld = (int(tid) % VEC_PER_ROW) * 16;

            using a_tensor = metal::tensor<threadgroup int8_t, metal::extents<int, BK, BM>, metal::tensor_inline>;
            using mat_i8_t = metal::tensor<device int8_t, metal::dextents<int32_t, 2>, metal::tensor_inline>;
            a_tensor sXa(xa, metal::extents<int, BK, BM>(), metal::array<int, 2>({1, BK}));
            mat_i8_t tWg_type(WeightHook::weight_type_ptr(b), metal::dextents<int32_t, 2>(K, BN), metal::array<int32_t, 2>({1, K}));

            constexpr auto desc_m = matmul2d_descriptor(BM, BN, BK, false, true, false, matmul2d_descriptor::mode::multiply);
            matmul2d<desc_m, execution_simdgroups<NSG>> op_m;
            auto c0 = op_m.template get_destination_cooperative_tensor<
                a_tensor,
                decltype(tWg_type.template slice<BK, BN>(0, 0)),
                int>();

            bool hover = false;
            const ulong hm = qs_coop_s1_held_mask<CAP>(c0, hover);
            const bool hfull = (hm == TNX_FULL_MASK(CAP));

            const device int8_t* w_ex_ptr = WeightHook::weight_base_for_expert(b, p, ex, INTER, K);
            if (int(tid) < BM) {
                rmap_s[tid] = b.qs__op_rmap[size_t(row_s0) + size_t(metal::min(int(tid), tr0 - 1))];
            }
            for (int i = int(tid); i < KG * BN; i += NT) {
                const int col = i / KG;
                const int g_idx = i % KG;
                const size_t ws_off = (size_t(ex) * size_t(2 * INTER) + size_t(col_base + col)) * size_t(KG) + size_t(g_idx);
                sw0[g_idx * BN + col] = b.qs__op_ws_gu[ws_off];
                sw1[g_idx * BN + col] = b.qs__op_ws_gu[ws_off + size_t(INTER) * size_t(KG)];
            }
            metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);

            static_assert(N_PASSES == 2, "Served Coop Stage-1 B256 (BM=64, BK=128, NT=256) uses 2 scalar-unrolled gather passes");
            const size_t xq_row_off0 = size_t(rmap_s[r0_ld]) * size_t(K) + size_t(k_ld);
            const size_t xq_row_off1 = size_t(rmap_s[ROWS_PER_PASS + r0_ld]) * size_t(K) + size_t(k_ld);

            mat_i8_t tWg(const_cast<device int8_t*>(w_ex_ptr) + wg_off, metal::dextents<int32_t, 2>(K, BN), metal::array<int32_t, 2>({1, K}));
            mat_i8_t tWu(const_cast<device int8_t*>(w_ex_ptr) + wu_off, metal::dextents<int32_t, 2>(K, BN), metal::array<int32_t, 2>({1, K}));

            float acc_g[CAP];
            float acc_u[CAP];

            for (int i = int(tid); i < KG * BM; i += NT) {
                const int b_i = i / BM;
                const int r = i % BM;
                sx[b_i * BM + r] = b.qs__op_xs[size_t(b_i) * xs_rows + size_t(rmap_s[r])];
            }
            *reinterpret_cast<threadgroup uint4*>(xa + size_t(r0_ld) * size_t(BK) + size_t(k_ld)) =
                *reinterpret_cast<const device uint4*>(b.qs__op_xq + xq_row_off0);
            *reinterpret_cast<threadgroup uint4*>(xa + size_t(ROWS_PER_PASS + r0_ld) * size_t(BK) + size_t(k_ld)) =
                *reinterpret_cast<const device uint4*>(b.qs__op_xq + xq_row_off1);
            metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);

            for (int b_i = 0; b_i < KG; ++b_i) {
                const threadgroup float* sxb = sx + b_i * BM;
                const threadgroup float* sw0b = sw0 + b_i * BN;
                const threadgroup float* sw1b = sw1 + b_i * BN;
#pragma clang loop unroll(full)
                for (int hk = 0; hk < 2; ++hk) {
                    const int k_off = b_i * FG + hk * BK;
                    if (b_i > 0 || hk > 0) {
                        metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
                        *reinterpret_cast<threadgroup uint4*>(xa + size_t(r0_ld) * size_t(BK) + size_t(k_ld)) =
                            *reinterpret_cast<const device uint4*>(b.qs__op_xq + xq_row_off0 + size_t(k_off));
                        *reinterpret_cast<threadgroup uint4*>(xa + size_t(ROWS_PER_PASS + r0_ld) * size_t(BK) + size_t(k_ld)) =
                            *reinterpret_cast<const device uint4*>(b.qs__op_xq + xq_row_off1 + size_t(k_off));
                        metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
                    }
                    auto sbg = tWg.template slice<BK, BN>(k_off, 0);
                    auto sbu = tWu.template slice<BK, BN>(k_off, 0);

                    op_m.run(sXa, sbg, c0);
                    if (b_i == 0 && hk == 0) {
                        if (hfull) {
#pragma clang loop unroll(full)
                            TNX_FOR_ALL_IN(CAP, c0, i, r_c, n_c) {
                                acc_g[i] = float(c0[i]) * (sxb[r_c] * sw0b[n_c]);
                            }
                        } else {
#pragma clang loop unroll(full)
                            TNX_FOR_HELD_IN(hm, CAP, c0, i, r_c, n_c) {
                                acc_g[i] = float(c0[i]) * (sxb[r_c] * sw0b[n_c]);
                            }
                        }
                    } else {
                        if (hfull) {
#pragma clang loop unroll(full)
                            TNX_FOR_ALL_IN(CAP, c0, i, r_c, n_c) {
                                acc_g[i] = metal::fma(float(c0[i]), sxb[r_c] * sw0b[n_c], acc_g[i]);
                            }
                        } else {
#pragma clang loop unroll(full)
                            TNX_FOR_HELD_IN(hm, CAP, c0, i, r_c, n_c) {
                                acc_g[i] = metal::fma(float(c0[i]), sxb[r_c] * sw0b[n_c], acc_g[i]);
                            }
                        }
                    }

                    op_m.run(sXa, sbu, c0);
                    if (b_i == 0 && hk == 0) {
                        if (hfull) {
#pragma clang loop unroll(full)
                            TNX_FOR_ALL_IN(CAP, c0, i, r_c, n_c) {
                                acc_u[i] = float(c0[i]) * (sxb[r_c] * sw1b[n_c]);
                            }
                        } else {
#pragma clang loop unroll(full)
                            TNX_FOR_HELD_IN(hm, CAP, c0, i, r_c, n_c) {
                                acc_u[i] = float(c0[i]) * (sxb[r_c] * sw1b[n_c]);
                            }
                        }
                    } else {
                        if (hfull) {
#pragma clang loop unroll(full)
                            TNX_FOR_ALL_IN(CAP, c0, i, r_c, n_c) {
                                acc_u[i] = metal::fma(float(c0[i]), sxb[r_c] * sw1b[n_c], acc_u[i]);
                            }
                        } else {
#pragma clang loop unroll(full)
                            TNX_FOR_HELD_IN(hm, CAP, c0, i, r_c, n_c) {
                                acc_u[i] = metal::fma(float(c0[i]), sxb[r_c] * sw1b[n_c], acc_u[i]);
                            }
                        }
                    }
                }
            }

            device bfloat* act_sw = Store::act_sw_ptr(b);
            if (tr0 == BM) {
                auto dT = op_m.template get_destination_cooperative_tensor<
                    a_tensor,
                    decltype(tWg.template slice<BK, BN>(0, 0)),
                    bfloat>();
#pragma clang loop unroll(full)
                TNX_FOR_HELD_IN_V(hm, CAP, i) {
                    const float gv = acc_g[i];
                    dT[i] = hover ? bfloat(TNX_NAN) : bfloat(qs_coop_s1_silu_exact(gv) * acc_u[i]);
                }
                metal::tensor<device bfloat, metal::dextents<int32_t, 2>, metal::tensor_inline> tY(
                    act_sw + size_t(row_s0) * size_t(INTER) + size_t(col_base),
                    metal::dextents<int32_t, 2>(BN, BM),
                    metal::array<int32_t, 2>({1, INTER}));
                dT.store(tY);
            } else {
                if (hfull) {
#pragma clang loop unroll(full)
                    TNX_FOR_ALL_IN(CAP, c0, i, r_c, n_c) {
                        if (r_c < tr0) {
                            const float gv = acc_g[i];
                            const float sv = hover ? TNX_NAN : (qs_coop_s1_silu_exact(gv) * acc_u[i]);
                            act_sw[size_t(row_s0 + r_c) * size_t(INTER) + size_t(col_base + n_c)] = bfloat(sv);
                        }
                    }
                } else {
#pragma clang loop unroll(full)
                    TNX_FOR_HELD_IN(hm, CAP, c0, i, r_c, n_c) {
                        if (r_c < tr0) {
                            const float gv = acc_g[i];
                            const float sv = hover ? TNX_NAN : (qs_coop_s1_silu_exact(gv) * acc_u[i]);
                            act_sw[size_t(row_s0 + r_c) * size_t(INTER) + size_t(col_base + n_c)] = bfloat(sv);
                        }
                    }
                }
            }
        } else {
            // Inline HINT4L-G16 -> threadgroup int8_t weight tile path (`Stage1Hint4lWeightHook`, f1).
            threadgroup int8_t* xa = reinterpret_cast<threadgroup int8_t*>(smem);
            threadgroup uint* rmap_s = reinterpret_cast<threadgroup uint*>(smem + XA_BYTES);
            threadgroup float* sw0 = reinterpret_cast<threadgroup float*>(smem + XA_BYTES + RMAP_BYTES);
            threadgroup float* sw1 = sw0 + KG * BN;
            threadgroup float* sx = sw1 + KG * BN;
            threadgroup int8_t* wb = reinterpret_cast<threadgroup int8_t*>(smem + SMEM);

            const int r0_ld = int(tid) / VEC_PER_ROW;
            const int k_ld = (int(tid) % VEC_PER_ROW) * 16;

            using a_tensor = metal::tensor<threadgroup int8_t, metal::extents<int, BK, BM>, metal::tensor_inline>;
            using b_tg_tensor = metal::tensor<threadgroup int8_t, metal::extents<int, BK, BN>, metal::tensor_inline>;
            a_tensor sXa(xa, metal::extents<int, BK, BM>(), metal::array<int, 2>({1, BK}));
            b_tg_tensor sWb(wb, metal::extents<int, BK, BN>(), metal::array<int, 2>({1, BK}));

            constexpr auto desc_m = matmul2d_descriptor(BM, BN, BK, false, true, false, matmul2d_descriptor::mode::multiply);
            matmul2d<desc_m, execution_simdgroups<NSG>> op_m;
            auto c0 = op_m.template get_destination_cooperative_tensor<a_tensor, b_tg_tensor, int>();

            bool hover = false;
            const ulong hm = qs_coop_s1_held_mask<CAP>(c0, hover);
            const bool hfull = (hm == TNX_FULL_MASK(CAP));

            if (int(tid) < BM) {
                rmap_s[tid] = b.qs__op_rmap[size_t(row_s0) + size_t(metal::min(int(tid), tr0 - 1))];
            }
            for (int i = int(tid); i < KG * BN; i += NT) {
                const int col = i / KG;
                const int g_idx = i % KG;
                const size_t ws_off = (size_t(ex) * size_t(2 * INTER) + size_t(col_base + col)) * size_t(KG) + size_t(g_idx);
                sw0[g_idx * BN + col] = b.qs__op_ws_gu[ws_off];
                sw1[g_idx * BN + col] = b.qs__op_ws_gu[ws_off + size_t(INTER) * size_t(KG)];
            }
            metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);

            static_assert(N_PASSES == 2, "Served Coop Stage-1 B256 (BM=64, BK=128, NT=256) uses 2 scalar-unrolled gather passes");
            const size_t xq_row_off0 = size_t(rmap_s[r0_ld]) * size_t(K) + size_t(k_ld);
            const size_t xq_row_off1 = size_t(rmap_s[ROWS_PER_PASS + r0_ld]) * size_t(K) + size_t(k_ld);

            const uint c_in_row = tid & 7u;
            const size_t r0_b = size_t(tid >> 3);
            const size_t ex_row_base = size_t(ex) * size_t(2 * INTER) + size_t(col_base);
            const size_t gate_row0 = ex_row_base + r0_b;
            const size_t gate_row1 = gate_row0 + 32u;
            const size_t up_row0 = gate_row0 + size_t(INTER);
            const size_t up_row1 = gate_row1 + size_t(INTER);

            float acc_g[CAP];
            float acc_u[CAP];

            for (int i = int(tid); i < KG * BM; i += NT) {
                const int b_i = i / BM;
                const int r = i % BM;
                sx[b_i * BM + r] = b.qs__op_xs[size_t(b_i) * xs_rows + size_t(rmap_s[r])];
            }
            *reinterpret_cast<threadgroup uint4*>(xa + size_t(r0_ld) * size_t(BK) + size_t(k_ld)) =
                *reinterpret_cast<const device uint4*>(b.qs__op_xq + xq_row_off0);
            *reinterpret_cast<threadgroup uint4*>(xa + size_t(ROWS_PER_PASS + r0_ld) * size_t(BK) + size_t(k_ld)) =
                *reinterpret_cast<const device uint4*>(b.qs__op_xq + xq_row_off1);
            WeightHook::unpack_tile(b, wb, gate_row0, gate_row1, c_in_row, 0, 0, K, KG, BK);
            metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);

            for (int b_i = 0; b_i < KG; ++b_i) {
                const threadgroup float* sxb = sx + b_i * BM;
                const threadgroup float* sw0b = sw0 + b_i * BN;
                const threadgroup float* sw1b = sw1 + b_i * BN;
#pragma clang loop unroll(full)
                for (int hk = 0; hk < 2; ++hk) {
                    const int k_off = b_i * FG + hk * BK;
                    if (b_i > 0 || hk > 0) {
                        metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
                        *reinterpret_cast<threadgroup uint4*>(xa + size_t(r0_ld) * size_t(BK) + size_t(k_ld)) =
                            *reinterpret_cast<const device uint4*>(b.qs__op_xq + xq_row_off0 + size_t(k_off));
                        *reinterpret_cast<threadgroup uint4*>(xa + size_t(ROWS_PER_PASS + r0_ld) * size_t(BK) + size_t(k_ld)) =
                            *reinterpret_cast<const device uint4*>(b.qs__op_xq + xq_row_off1 + size_t(k_off));
                        WeightHook::unpack_tile(b, wb, gate_row0, gate_row1, c_in_row, b_i, hk, K, KG, BK);
                        metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
                    }

                    op_m.run(sXa, sWb, c0);
                    if (b_i == 0 && hk == 0) {
                        if (hfull) {
#pragma clang loop unroll(full)
                            TNX_FOR_ALL_IN(CAP, c0, i, r_c, n_c) {
                                acc_g[i] = float(c0[i]) * (sxb[r_c] * sw0b[n_c]);
                            }
                        } else {
#pragma clang loop unroll(full)
                            TNX_FOR_HELD_IN(hm, CAP, c0, i, r_c, n_c) {
                                acc_g[i] = float(c0[i]) * (sxb[r_c] * sw0b[n_c]);
                            }
                        }
                    } else {
                        if (hfull) {
#pragma clang loop unroll(full)
                            TNX_FOR_ALL_IN(CAP, c0, i, r_c, n_c) {
                                acc_g[i] = metal::fma(float(c0[i]), sxb[r_c] * sw0b[n_c], acc_g[i]);
                            }
                        } else {
#pragma clang loop unroll(full)
                            TNX_FOR_HELD_IN(hm, CAP, c0, i, r_c, n_c) {
                                acc_g[i] = metal::fma(float(c0[i]), sxb[r_c] * sw0b[n_c], acc_g[i]);
                            }
                        }
                    }

                    metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
                    WeightHook::unpack_tile(b, wb, up_row0, up_row1, c_in_row, b_i, hk, K, KG, BK);
                    metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);

                    op_m.run(sXa, sWb, c0);
                    if (b_i == 0 && hk == 0) {
                        if (hfull) {
#pragma clang loop unroll(full)
                            TNX_FOR_ALL_IN(CAP, c0, i, r_c, n_c) {
                                acc_u[i] = float(c0[i]) * (sxb[r_c] * sw1b[n_c]);
                            }
                        } else {
#pragma clang loop unroll(full)
                            TNX_FOR_HELD_IN(hm, CAP, c0, i, r_c, n_c) {
                                acc_u[i] = float(c0[i]) * (sxb[r_c] * sw1b[n_c]);
                            }
                        }
                    } else {
                        if (hfull) {
#pragma clang loop unroll(full)
                            TNX_FOR_ALL_IN(CAP, c0, i, r_c, n_c) {
                                acc_u[i] = metal::fma(float(c0[i]), sxb[r_c] * sw1b[n_c], acc_u[i]);
                            }
                        } else {
#pragma clang loop unroll(full)
                            TNX_FOR_HELD_IN(hm, CAP, c0, i, r_c, n_c) {
                                acc_u[i] = metal::fma(float(c0[i]), sxb[r_c] * sw1b[n_c], acc_u[i]);
                            }
                        }
                    }
                }
            }

            device bfloat* act_sw = Store::act_sw_ptr(b);
            if (tr0 == BM) {
                auto dT = op_m.template get_destination_cooperative_tensor<a_tensor, b_tg_tensor, bfloat>();
#pragma clang loop unroll(full)
                TNX_FOR_HELD_IN_V(hm, CAP, i) {
                    const float gv = acc_g[i];
                    dT[i] = hover ? bfloat(TNX_NAN) : bfloat(qs_coop_s1_silu_exact(gv) * acc_u[i]);
                }
                metal::tensor<device bfloat, metal::dextents<int32_t, 2>, metal::tensor_inline> tY(
                    act_sw + size_t(row_s0) * size_t(INTER) + size_t(col_base),
                    metal::dextents<int32_t, 2>(BN, BM),
                    metal::array<int32_t, 2>({1, INTER}));
                dT.store(tY);
            } else {
                if (hfull) {
#pragma clang loop unroll(full)
                    TNX_FOR_ALL_IN(CAP, c0, i, r_c, n_c) {
                        if (r_c < tr0) {
                            const float gv = acc_g[i];
                            const float sv = hover ? TNX_NAN : (qs_coop_s1_silu_exact(gv) * acc_u[i]);
                            act_sw[size_t(row_s0 + r_c) * size_t(INTER) + size_t(col_base + n_c)] = bfloat(sv);
                        }
                    }
                } else {
#pragma clang loop unroll(full)
                    TNX_FOR_HELD_IN(hm, CAP, c0, i, r_c, n_c) {
                        if (r_c < tr0) {
                            const float gv = acc_g[i];
                            const float sv = hover ? TNX_NAN : (qs_coop_s1_silu_exact(gv) * acc_u[i]);
                            act_sw[size_t(row_s0 + r_c) * size_t(INTER) + size_t(col_base + n_c)] = bfloat(sv);
                        }
                    }
                }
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

#endif // QS_MOE_COOP_STAGE1_B256_CORE_QKH_HPP
