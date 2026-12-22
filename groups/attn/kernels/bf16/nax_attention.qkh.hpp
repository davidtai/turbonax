// SPDX-License-Identifier: Apache-2.0
// Generic Metal 4.0 NAX composable prefill attention core (`NaxPrefillAttnCore`) and BF16 policy hooks.
// Supports DK in {128, 192, 256}, DV in {128, 256}, head-dim split WN in {1, 2}, causal bottom-right mask,
// optional sliding window, optional learned sinks, arbitrary Q/K/V strides (contiguous head dim),
// and bit-identical multi-pass key-range splitting via fp32 row-state handoff.
// Both BF16 and Fast 8-bit (`nax_attention_q8.qkh.hpp`) share `NaxPrefillAttnCore` via `Binding::in_t`.

#ifndef QS_ATTN_NAX_PREFILL_QKH_HPP
#define QS_ATTN_NAX_PREFILL_QKH_HPP

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#endif

namespace qs_hooks {

struct NaxAttnBf16Dk128Wn1Policy {
    QS_STATIC_CONSTEXPR int kDK = 128;
    QS_STATIC_CONSTEXPR int kDV = 128;
    QS_STATIC_CONSTEXPR int kWM = 4;
    QS_STATIC_CONSTEXPR int kWN = 1;
    QS_STATIC_CONSTEXPR bool kQ8 = false;
    QS_STATIC_CONSTEXPR bool kFastAlignedCausal = false;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(QS_CONST_REF(CtxT) ctx) {
        return ctx.qs__op_q[ctx.col_idx];
    }
};

struct NaxAttnBf16Dk128Wn2Policy {
    QS_STATIC_CONSTEXPR int kDK = 128;
    QS_STATIC_CONSTEXPR int kDV = 128;
    QS_STATIC_CONSTEXPR int kWM = 2;
    QS_STATIC_CONSTEXPR int kWN = 2;
    QS_STATIC_CONSTEXPR bool kQ8 = false;
    QS_STATIC_CONSTEXPR bool kFastAlignedCausal = false;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(QS_CONST_REF(CtxT) ctx) {
        return ctx.qs__op_q[ctx.col_idx];
    }
};

struct NaxAttnBf16Dk192Wn1Policy {
    QS_STATIC_CONSTEXPR int kDK = 192;
    QS_STATIC_CONSTEXPR int kDV = 128;
    QS_STATIC_CONSTEXPR int kWM = 4;
    QS_STATIC_CONSTEXPR int kWN = 1;
    QS_STATIC_CONSTEXPR bool kQ8 = false;
    QS_STATIC_CONSTEXPR bool kFastAlignedCausal = false;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(QS_CONST_REF(CtxT) ctx) {
        return ctx.qs__op_q[ctx.col_idx];
    }
};

struct NaxAttnBf16Dk192Wn2Policy {
    QS_STATIC_CONSTEXPR int kDK = 192;
    QS_STATIC_CONSTEXPR int kDV = 128;
    QS_STATIC_CONSTEXPR int kWM = 2;
    QS_STATIC_CONSTEXPR int kWN = 2;
    QS_STATIC_CONSTEXPR bool kQ8 = false;
    QS_STATIC_CONSTEXPR bool kFastAlignedCausal = false;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(QS_CONST_REF(CtxT) ctx) {
        return ctx.qs__op_q[ctx.col_idx];
    }
};

struct NaxAttnBf16Store {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(qs_bf16 v, QS_CONST_REF(CtxT) ctx) {
        ctx.qs__op_out[ctx.col_idx] = v;
        return v;
    }
};

} // namespace qs_hooks

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
namespace qs_attn_nax {

using namespace metal;

#define QS_ANAX_CONST static constant constexpr const
#define QS_ANAX_UNROLL _Pragma("clang loop unroll(full)")

template <typename T>
struct ptr_elem {};
template <typename T>
struct ptr_elem<thread T*> { using type = remove_cv_t<T>; };
template <typename T>
struct ptr_elem<device T*> { using type = remove_cv_t<T>; };
template <typename T>
struct ptr_elem<constant T*> { using type = remove_cv_t<T>; };
template <typename T>
struct ptr_elem<threadgroup T*> { using type = remove_cv_t<T>; };
template <typename T>
using ptr_elem_t = typename ptr_elem<remove_cv_t<T>>::type;

template <typename T, T v>
struct ic_t {
    static constexpr constant T value = v;
    using value_type = T;
    METAL_FUNC constexpr operator value_type() const thread noexcept { return value; }
};
template <int val>
using Int = ic_t<int, val>;

template <int start, int stop, int step, typename F>
constexpr void const_for(F f) {
    if constexpr (start < stop) {
        f(Int<start>{});
        const_for<start + step, stop, step, F>(f);
    }
}

struct MaxOp {
    template <typename T>
    METAL_FUNC static constexpr T apply(T x, T y) { return metal::max(x, y); }
};
struct SumOp {
    template <typename T>
    METAL_FUNC static constexpr T apply(T x, T y) { return x + y; }
};
struct MulOp {
    template <typename T>
    METAL_FUNC static constexpr T apply(T x, T y) { return x * y; }
};
struct ExpSubOp {
    template <typename T>
    METAL_FUNC static constexpr T apply(T x, T y) {
        return (y <= T(-1e30f)) ? T(0) : fast::exp2(x - y);
    }
};

struct BaseNaxFrag {
    QS_ANAX_CONST short kFragRows = 16;
    QS_ANAX_CONST short kFragCols = 16;
    QS_ANAX_CONST short kElemsPerFrag = (kFragRows * kFragCols) / 32;
    QS_ANAX_CONST short kElemRows = 2;
    QS_ANAX_CONST short kElemCols = 4;
    QS_ANAX_CONST short kElemRowsJump = 8;

    template <typename U>
    using dtype_frag_t = typename metal::vec<U, kElemsPerFrag>;

    METAL_FUNC static short2 get_coord() {
        const ushort lane = __metal_get_thread_index_in_simdgroup(ushort());
        const short qid = lane >> 2;
        const short fm = ((qid & 4) | ((lane >> 1) & 3));
        const short fn = ((qid & 2) | (lane & 1)) * 4;
        return short2{fn, fm};
    }

    template <typename T, typename SrcPtr>
    METAL_FUNC static constexpr void load(
        thread dtype_frag_t<T>& dst, SrcPtr src, int str_x, short off_x, short off_y
    ) {
        const short2 sc = get_coord();
        src += sc.y * str_x + sc.x;
        QS_ANAX_UNROLL
        for (short i = 0; i < kElemRows; i++) {
            const short r = off_x + i * kElemRowsJump;
            QS_ANAX_UNROLL
            for (short j = 0; j < kElemCols; j++) {
                dst[i * kElemCols + j] = static_cast<T>(src[r * str_x + off_y + j]);
            }
        }
    }

    template <typename T, typename SrcPtr>
    METAL_FUNC static constexpr void load_rows(
        thread dtype_frag_t<T>& dst, SrcPtr src, int str_x, short lim_x, short off_x, short off_y
    ) {
        const short2 sc = get_coord();
        src += sc.y * str_x + sc.x;
        const short lx = lim_x - sc.y;
        QS_ANAX_UNROLL
        for (short i = 0; i < kElemRows; i++) {
            const short r = off_x + i * kElemRowsJump;
            if (r < lx) {
                QS_ANAX_UNROLL
                for (short j = 0; j < kElemCols; j++) {
                    dst[i * kElemCols + j] = static_cast<T>(src[r * str_x + off_y + j]);
                }
            } else {
                QS_ANAX_UNROLL
                for (short j = 0; j < kElemCols; j++) {
                    dst[i * kElemCols + j] = T(0);
                }
            }
        }
    }

    template <typename T, typename DstPtr>
    METAL_FUNC static constexpr void store(
        const thread dtype_frag_t<T>& src, DstPtr dst, int str_x, short off_x, short off_y
    ) {
        using U = ptr_elem_t<DstPtr>;
        const short2 sc = get_coord();
        dst += sc.y * str_x + sc.x;
        QS_ANAX_UNROLL
        for (short i = 0; i < kElemRows; i++) {
            const short r = off_x + i * kElemRowsJump;
            QS_ANAX_UNROLL
            for (short j = 0; j < kElemCols; j++) {
                dst[r * str_x + off_y + j] = static_cast<U>(src[i * kElemCols + j]);
            }
        }
    }

    template <typename T, typename DstPtr>
    METAL_FUNC static constexpr void store_rows(
        const thread dtype_frag_t<T>& src, DstPtr dst, int str_x, short lim_x, short off_x, short off_y
    ) {
        using U = ptr_elem_t<DstPtr>;
        const short2 sc = get_coord();
        dst += sc.y * str_x + sc.x;
        const short lx = lim_x - sc.y;
        QS_ANAX_UNROLL
        for (short i = 0; i < kElemRows; i++) {
            const short r = off_x + i * kElemRowsJump;
            if (r < lx) {
                QS_ANAX_UNROLL
                for (short j = 0; j < kElemCols; j++) {
                    dst[r * str_x + off_y + j] = static_cast<U>(src[i * kElemCols + j]);
                }
            }
        }
    }

    template <typename Op, typename T>
    METAL_FUNC static constexpr void row_reduce(
        thread const dtype_frag_t<T>& inp, thread T* out
    ) {
        QS_ANAX_UNROLL
        for (short i = 0; i < kElemRows; i++) {
            T t0 = Op::apply(
                Op::apply(inp[i * kElemCols + 0], inp[i * kElemCols + 1]),
                Op::apply(inp[i * kElemCols + 2], inp[i * kElemCols + 3]));
            T t1 = Op::apply(t0, simd_shuffle_xor(t0, ushort(1)));
            T t2 = Op::apply(t1, simd_shuffle_xor(t1, ushort(8)));
            out[i] = Op::apply(out[i], t2);
        }
    }

    template <typename Op, typename T>
    METAL_FUNC static constexpr void row_bin_op(
        thread dtype_frag_t<T>& inp, thread T* row_vals
    ) {
        QS_ANAX_UNROLL
        for (short i = 0; i < kElemRows; i++) {
            QS_ANAX_UNROLL
            for (short j = 0; j < kElemCols; j++) {
                inp[i * kElemCols + j] = Op::apply(inp[i * kElemCols + j], row_vals[i]);
            }
        }
    }

    template <typename CType, typename AType, typename BType, bool trans_a, bool trans_b>
    METAL_FUNC static constexpr void mma(
        thread dtype_frag_t<CType>& Cn0,
        thread dtype_frag_t<CType>& Cn1,
        const thread dtype_frag_t<AType>& A,
        metal::bool_constant<trans_a>,
        const thread dtype_frag_t<BType>& Bn0,
        const thread dtype_frag_t<BType>& Bn1,
        metal::bool_constant<trans_b>
    ) {
        constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
            16, 32, 16, trans_a, trans_b, true,
            mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
        mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;
        auto ct_a = op.template get_left_input_cooperative_tensor<AType, BType, CType>();
        auto ct_b = op.template get_right_input_cooperative_tensor<AType, BType, CType>();
        auto ct_c = op.template get_destination_cooperative_tensor<
            metal::remove_addrspace_t<decltype(ct_a)>,
            metal::remove_addrspace_t<decltype(ct_b)>,
            CType>();
        QS_ANAX_UNROLL
        for (short i = 0; i < kElemsPerFrag; i++) ct_a[i] = A[i];
        QS_ANAX_UNROLL
        for (short i = 0; i < kElemsPerFrag; i++) {
            ct_b[i] = Bn0[i];
            ct_b[kElemsPerFrag + i] = Bn1[i];
        }
        QS_ANAX_UNROLL
        for (short i = 0; i < kElemsPerFrag; i++) {
            ct_c[i] = Cn0[i];
            ct_c[kElemsPerFrag + i] = Cn1[i];
        }
        op.run(ct_a, ct_b, ct_c);
        QS_ANAX_UNROLL
        for (short i = 0; i < kElemsPerFrag; i++) {
            Cn0[i] = ct_c[i];
            Cn1[i] = ct_c[kElemsPerFrag + i];
        }
    }
};

template <typename T, short kTileRows_, short kTileCols_>
struct NaxTile {
    using Frag = BaseNaxFrag;
    QS_ANAX_CONST short kFragRows = Frag::kFragRows;
    QS_ANAX_CONST short kFragCols = Frag::kFragCols;
    QS_ANAX_CONST short kElemsPerFrag = Frag::kElemsPerFrag;
    QS_ANAX_CONST short kTileRows = kTileRows_;
    QS_ANAX_CONST short kTileCols = kTileCols_;
    QS_ANAX_CONST short kNumFrags = kTileRows * kTileCols;
    QS_ANAX_CONST short kElemsPerTile = kNumFrags * kElemsPerFrag;
    QS_ANAX_CONST short kFragThrRows = Frag::kElemRows;
    QS_ANAX_CONST short kFragThrCols = Frag::kElemCols;
    QS_ANAX_CONST short kFragRowsJump = Frag::kElemRowsJump;
    QS_ANAX_CONST short kRowsPerThread = kTileRows * Frag::kElemRows;

    typedef typename Frag::template dtype_frag_t<T> frag_type;
    frag_type val_frags[kNumFrags];

    METAL_FUNC NaxTile() thread {}
    METAL_FUNC constexpr void clear() thread {
        QS_ANAX_UNROLL
        for (short i = 0; i < kNumFrags; ++i) val_frags[i] = frag_type(0);
    }
    METAL_FUNC constexpr thread frag_type& frag_at(short i, short j) thread {
        return val_frags[i * kTileCols + j];
    }
    METAL_FUNC constexpr const thread frag_type& frag_at(short i, short j) const thread {
        return val_frags[i * kTileCols + j];
    }
    template <int i, int j>
    METAL_FUNC constexpr thread frag_type& frag_at() thread { return val_frags[i * kTileCols + j]; }
    template <int i, int j>
    METAL_FUNC constexpr const thread frag_type& frag_at() const thread { return val_frags[i * kTileCols + j]; }
    METAL_FUNC thread T* elems() thread { return reinterpret_cast<thread T*>(val_frags); }

    template <typename Op>
    METAL_FUNC void row_reduce(thread metal::vec<T, kRowsPerThread>& vals) const thread {
        auto vptr = (thread T*)(&vals);
        QS_ANAX_UNROLL
        for (short i = 0; i < kTileRows; ++i) {
            QS_ANAX_UNROLL
            for (short j = 0; j < kTileCols; ++j) {
                Frag::template row_reduce<Op>(frag_at(i, j), &vptr[i * kFragThrRows]);
            }
        }
    }
    template <typename Op>
    METAL_FUNC void row_bin_op(thread metal::vec<T, kRowsPerThread>& vals) thread {
        auto vptr = (thread T*)(&vals);
        QS_ANAX_UNROLL
        for (short i = 0; i < kTileRows; ++i) {
            QS_ANAX_UNROLL
            for (short j = 0; j < kTileCols; ++j) {
                Frag::template row_bin_op<Op>(frag_at(i, j), &vptr[i * kFragThrRows]);
            }
        }
    }
    template <typename U>
    METAL_FUNC void load(const device U* src, int ld) thread {
        QS_ANAX_UNROLL
        for (short ir = 0; ir < kTileRows; ++ir) {
            QS_ANAX_UNROLL
            for (short ic = 0; ic < kTileCols; ++ic) {
                Frag::load(frag_at(ir, ic), src, ld, ir * kFragRows, ic * kFragCols);
            }
        }
    }
    template <typename U>
    METAL_FUNC void load_rows(const device U* src, int ld, short n_rows) thread {
        QS_ANAX_UNROLL
        for (short ir = 0; ir < kTileRows; ++ir) {
            QS_ANAX_UNROLL
            for (short ic = 0; ic < kTileCols; ++ic) {
                Frag::load_rows(frag_at(ir, ic), src, ld, n_rows, ir * kFragRows, ic * kFragCols);
            }
        }
    }
    template <typename U>
    METAL_FUNC void store(device U* dst, int ld) const thread {
        QS_ANAX_UNROLL
        for (short ir = 0; ir < kTileRows; ++ir) {
            QS_ANAX_UNROLL
            for (short ic = 0; ic < kTileCols; ++ic) {
                Frag::store(frag_at(ir, ic), dst, ld, ir * kFragRows, ic * kFragCols);
            }
        }
    }
    template <typename U>
    METAL_FUNC void store_rows(device U* dst, int ld, short n_rows) const thread {
        QS_ANAX_UNROLL
        for (short ir = 0; ir < kTileRows; ++ir) {
            QS_ANAX_UNROLL
            for (short ic = 0; ic < kTileCols; ++ic) {
                Frag::store_rows(frag_at(ir, ic), dst, ld, n_rows, ir * kFragRows, ic * kFragCols);
            }
        }
    }
};

// Runtime descriptor read from device `cfg` int32 buffer (28 int32 words):
// [0..15]: B, H, D, qL, kL, gqa_factor, scale_bits, NQ, NK, NQ_aligned, NK_aligned,
//          qL_rem, kL_rem, qL_off, kb_begin, kb_end
// [16..18]: window, flags (bit0=causal, bit1=has_sinks, bit2=first_pass, bit3=last_pass, bit4=align_q, bit5=align_k), _pad
// [19..27]: q_s0, q_s1, q_s2, k_s0, k_s1, k_s2, v_s0, v_s1, v_s2 (signed int32 element strides)
template <int BD, int BDV, int WM, int WN, bool kQ8, bool kFastAlignedCausal>
METAL_FUNC void run_nax_prefill_impl(
    const device bfloat* Q,
    const device bfloat* K,
    const device bfloat* V,
    const device bfloat* sinks,
    const device float* Sin,
    const device int* cfg,
    device bfloat* O,
    device float* Sout,
    const device int8_t* Qq,
    const device int8_t* Kq,
    const device float* q_scale,
    const device float* k_scale,
    threadgroup float* xchg,
    uint simd_group_id,
    uint simd_lane_id,
    uint3 tid
) {
    constexpr int kU = 16;
    constexpr int BQ = WM * kU;
    constexpr int BK = 32;
    constexpr int TQ = 1;
    constexpr int TD = BD / kU / WN;
    constexpr int TDV = BDV / kU / WN;
    constexpr short TK = BK / kU;
    static_assert(TD * kU * WN == BD, "BD must divide evenly by 16 * WN");
    static_assert((TDV % 2) == 0, "P@V accumulates pairs");

    const int H = cfg[1];
    const int qL = cfg[3];
    const int kL = cfg[4];
    const int gqa_factor = cfg[5];
    const float scale_raw = as_type<float>(uint(cfg[6]));
    const int NQ = cfg[7];
    const int NK = cfg[8];
    const int NQ_aligned = cfg[9];
    const int NK_aligned = cfg[10];
    const int qL_rem = cfg[11];
    const int kL_rem = cfg[12];
    const int qL_off = cfg[13];
    const int kb_begin = cfg[14];
    const int kb_end = cfg[15];
    const int window = kFastAlignedCausal ? 0 : cfg[16];
    const uint flags = uint(cfg[17]);
    const bool do_causal = kFastAlignedCausal ? true : ((flags & 1u) != 0u);
    const bool has_sinks = kFastAlignedCausal ? false : ((flags & 2u) != 0u);
    const bool first_pass = kFastAlignedCausal ? true : ((flags & 4u) != 0u);
    const bool last_pass = kFastAlignedCausal ? true : ((flags & 8u) != 0u);
    const bool align_q = kFastAlignedCausal ? true : ((flags & 16u) != 0u);
    const bool align_k = kFastAlignedCausal ? true : ((flags & 32u) != 0u);

    const int64_t q_s0 = int64_t(cfg[19]);
    const int64_t q_s1 = int64_t(cfg[20]);
    const int64_t q_s2 = int64_t(cfg[21]);
    const int64_t k_s0 = int64_t(cfg[22]);
    const int64_t k_s1 = int64_t(cfg[23]);
    const int64_t k_s2 = int64_t(cfg[24]);
    const int64_t v_s0 = int64_t(cfg[25]);
    const int64_t v_s1 = int64_t(cfg[26]);
    const int64_t v_s2 = int64_t(cfg[27]);

    // Output layout: [B, H, qL, BDV] row-contiguous.
    const int64_t o_s0 = int64_t(H) * int64_t(qL) * int64_t(BDV);
    const int64_t o_s1 = int64_t(qL) * int64_t(BDV);
    const int64_t o_s2 = int64_t(BDV);

    const ulong3 tidl{tid.x, tid.y, tid.z};
    const ulong kv_head_idx = ulong(int(tid.y) / gqa_factor);
    const int hkv = H / gqa_factor;

    Q += tidl.z * q_s0 + tidl.y * q_s1 + tidl.x * BQ * q_s2;
    K += tidl.z * k_s0 + kv_head_idx * k_s1;
    V += tidl.z * v_s0 + kv_head_idx * v_s1;
    O += tidl.z * o_s0 + tidl.y * o_s1 + tidl.x * BQ * o_s2;

    const float scale2 = scale_raw * 1.44269504089f;
    using otile_t = NaxTile<float, TQ, TDV>;
    otile_t Otile;
    Otile.clear();

    const short row_group = short(simd_group_id / uint(WN));
    const short d_part = short(simd_group_id % uint(WN));
    const short tm = kU * TQ * row_group;
    Q += tm * int(q_s2) + d_part * (BD / WN);
    K += d_part * (BD / WN);
    V += d_part * (BDV / WN);
    O += d_part * (BDV / WN);

    const short2 sc = BaseNaxFrag::get_coord();
    const short sm = sc.y;
    const short sn = sc.x;
    constexpr short kRowsPT = otile_t::kRowsPerThread;
    constexpr float kNegInf = -3.402823466e+38f;
    constexpr float kLog2E = 1.44269504089f;

    metal::vec<float, kRowsPT> max_score;
    metal::vec<float, kRowsPT> sum_score{0.0f};
    constexpr int kSW = BDV + 2;
    const int64_t srow0 = (int64_t(tid.z) * H + int64_t(tid.y)) * (int64_t(NQ) * BQ) + int64_t(tid.x) * BQ + tm;

    if constexpr (kFastAlignedCausal) {
        QS_ANAX_UNROLL
        for (short i = 0; i < kRowsPT; ++i) max_score[i] = kNegInf;
    } else if (first_pass) {
        QS_ANAX_UNROLL
        for (short i = 0; i < kRowsPT; ++i) max_score[i] = kNegInf;
        if (has_sinks) {
            const float sv = kLog2E * float(sinks[tidl.y]);
            QS_ANAX_UNROLL
            for (short i = 0; i < kRowsPT; ++i) {
                max_score[i] = sv;
                sum_score[i] = 1.0f;
            }
        }
    } else {
        Otile.load(Sin + srow0 * kSW + d_part * (BDV / WN), kSW);
        QS_ANAX_UNROLL
        for (short i = 0; i < kRowsPT; ++i) {
            const int64_t r = srow0 + sm + i * otile_t::kFragRowsJump;
            max_score[i] = Sin[r * kSW + BDV];
            sum_score[i] = Sin[r * kSW + BDV + 1];
        }
    }

    int kb_lim = NK;
    int kb_min_causal = NK;
    if (kFastAlignedCausal || do_causal) {
        const int q_max = (int(tid.x) + 1) * BQ + qL_off;
        kb_lim = min(NK, (q_max + BK - 1) / BK);
        const int q_min = max(0, int(tid.x) * BQ + qL_off);
        kb_min_causal = q_min / BK;
    }
    const int kb_min_window = (!kFastAlignedCausal && window > 0) ? (max(0, int(tid.x) * BQ + qL_off - window + 1) / BK) : 0;
    const bool is_last_q = (int(tid.x) == NQ_aligned);
    const short lim_rows_q = short(qL_rem - tm);
    const short lim_rows_k = short(kL_rem);

    const int kb_lo = max(kb_begin, kb_min_window);
    const int kb_hi = min(kb_lim, kb_end);
    K += int64_t(kb_lo) * BK * k_s2;
    V += int64_t(kb_lo) * BK * v_s2;

    using QT = typename metal::conditional<kQ8, int8_t, bfloat>::type;
    const int q_ld = kQ8 ? BD : int(q_s2);
    const int k_ld = kQ8 ? BD : int(k_s2);
    const device QT* Qp = kQ8
        ? (const device QT*)(Qq + ((int64_t(tid.z) * H + int64_t(tid.y)) * qL + int64_t(tid.x) * BQ + tm) * BD + d_part * (BD / WN))
        : (const device QT*)Q;
    const device QT* Kp = kQ8
        ? (const device QT*)(Kq + ((int64_t(tid.z) * hkv + int64_t(kv_head_idx)) * kL + int64_t(kb_lo) * BK) * BD + d_part * (BD / WN))
        : (const device QT*)K;
    const int64_t ks_row = (int64_t(tid.z) * hkv + int64_t(kv_head_idx)) * NK;
    const float q_s = kQ8 ? q_scale[(int64_t(tid.z) * H + int64_t(tid.y)) * NQ + int64_t(tid.x)] : 1.0f;

    NaxTile<QT, TQ, TD> Qreg;
    if constexpr (kFastAlignedCausal) {
        Qreg.load(Qp, q_ld);
    } else if (!align_q && is_last_q) {
        Qreg.load_rows(Qp, q_ld, lim_rows_q);
    } else {
        Qreg.load(Qp, q_ld);
    }

    for (int kb = kb_lo; kb < kb_hi; ++kb) {
        const bool is_last_k = (!kFastAlignedCausal) && (kb == NK_aligned);
        const bool k_tail = (!kFastAlignedCausal) && (!align_k && is_last_k);
        using stile_t = NaxTile<float, TQ, TK>;
        stile_t Stile;
        Stile.clear();
        NaxTile<int, TQ, TK> Si;
        if constexpr (kQ8) Si.clear();
        const float qk_s = kQ8 ? (q_s * k_scale[ks_row + kb]) : 1.0f;

        QS_ANAX_UNROLL
        for (short iq = 0; iq < TQ; ++iq) {
            QS_ANAX_UNROLL
            for (short ik = 0; ik < TK; ik += 2) {
                if constexpr (WN == 2) {
                    QS_ANAX_UNROLL
                    for (short id = 0; id < TD; ++id) {
                        NaxTile<QT, 1, 1> Qtile;
                        NaxTile<QT, 2, 1> Ktile;
                        const int koff = ik * kU * k_ld + id * kU;
                        Qtile.frag_at(0, 0) = Qreg.frag_at(iq, id);
                        if constexpr (kFastAlignedCausal) {
                            Ktile.load(Kp + koff, k_ld);
                        } else if (k_tail) {
                            Ktile.load_rows(Kp + koff, k_ld, lim_rows_k - ik * kU);
                        } else {
                            Ktile.load(Kp + koff, k_ld);
                        }
                        if constexpr (kQ8) {
                            BaseNaxFrag::mma(
                                Si.frag_at(iq, ik), Si.frag_at(iq, ik + 1),
                                Qtile.frag_at(0, 0), metal::false_type{},
                                Ktile.frag_at(0, 0), Ktile.frag_at(1, 0), metal::true_type{});
                        } else {
                            BaseNaxFrag::mma(
                                Stile.frag_at(iq, ik), Stile.frag_at(iq, ik + 1),
                                Qtile.frag_at(0, 0), metal::false_type{},
                                Ktile.frag_at(0, 0), Ktile.frag_at(1, 0), metal::true_type{});
                        }
                    }
                } else {
#pragma clang loop unroll_count(4)
                    for (short id = 0; id < TD; ++id) {
                        NaxTile<QT, 1, 1> Qtile;
                        NaxTile<QT, 2, 1> Ktile;
                        const int koff = ik * kU * k_ld + id * kU;
                        Qtile.frag_at(0, 0) = Qreg.frag_at(iq, id);
                        if constexpr (kFastAlignedCausal) {
                            Ktile.load(Kp + koff, k_ld);
                        } else if (k_tail) {
                            Ktile.load_rows(Kp + koff, k_ld, lim_rows_k - ik * kU);
                        } else {
                            Ktile.load(Kp + koff, k_ld);
                        }
                        if constexpr (kQ8) {
                            BaseNaxFrag::mma(
                                Si.frag_at(iq, ik), Si.frag_at(iq, ik + 1),
                                Qtile.frag_at(0, 0), metal::false_type{},
                                Ktile.frag_at(0, 0), Ktile.frag_at(1, 0), metal::true_type{});
                        } else {
                            BaseNaxFrag::mma(
                                Stile.frag_at(iq, ik), Stile.frag_at(iq, ik + 1),
                                Qtile.frag_at(0, 0), metal::false_type{},
                                Ktile.frag_at(0, 0), Ktile.frag_at(1, 0), metal::true_type{});
                        }
                    }
                }

                if constexpr (kQ8) {
                    constexpr short kEPF = BaseNaxFrag::kElemsPerFrag;
                    QS_ANAX_UNROLL
                    for (short i = 0; i < kEPF; ++i) {
                        Stile.frag_at(iq, ik)[i] = float(Si.frag_at(iq, ik)[i]) * qk_s;
                        Stile.frag_at(iq, ik + 1)[i] = float(Si.frag_at(iq, ik + 1)[i]) * qk_s;
                    }
                }

                if constexpr (WN == 2) {
                    constexpr short kEPF = BaseNaxFrag::kElemsPerFrag;
                    threadgroup float* slot = xchg + (row_group * WN + d_part) * (2 * kEPF * 32);
                    const threadgroup float* peer = xchg + (row_group * WN + (1 - d_part)) * (2 * kEPF * 32);
                    thread auto& s0 = Stile.frag_at(iq, ik);
                    thread auto& s1 = Stile.frag_at(iq, ik + 1);
                    const short base = short(simd_lane_id) * (2 * kEPF);
                    QS_ANAX_UNROLL
                    for (short i = 0; i < kEPF; ++i) {
                        slot[base + i] = s0[i];
                        slot[base + kEPF + i] = s1[i];
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    QS_ANAX_UNROLL
                    for (short i = 0; i < kEPF; ++i) {
                        s0[i] += peer[base + i];
                        s1[i] += peer[base + kEPF + i];
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
            }
        }

        QS_ANAX_UNROLL
        for (short ii = 0; ii < stile_t::kElemsPerTile; ++ii) Stile.elems()[ii] *= scale2;

        if constexpr (!kFastAlignedCausal) {
            if (!align_k && is_last_k) {
                QS_ANAX_UNROLL
                for (short iq = 0; iq < TQ; ++iq) {
                    QS_ANAX_UNROLL
                    for (short ik = 0; ik < TK; ++ik) {
                        const short col_pos = ik * kU + sn;
                        thread auto& fg = Stile.frag_at(iq, ik);
                        QS_ANAX_UNROLL
                        for (short ii = 0; ii < stile_t::kFragThrRows; ++ii) {
                            QS_ANAX_UNROLL
                            for (short jj = 0; jj < stile_t::kFragThrCols; ++jj) {
                                const short loc = ii * stile_t::kFragThrCols + jj;
                                fg[loc] = ((col_pos + jj) < kL_rem) ? fg[loc] : kNegInf;
                            }
                        }
                    }
                }
            }
        }

        if ((kFastAlignedCausal || do_causal) && kb >= kb_min_causal) {
            const int base_row = int(tid.x) * BQ + qL_off + tm;
            const int base_col = kb * BK;
            QS_ANAX_UNROLL
            for (short iq = 0; iq < TQ; ++iq) {
                QS_ANAX_UNROLL
                for (short ik = 0; ik < TK; ++ik) {
                    thread auto& fg = Stile.frag_at(iq, ik);
                    QS_ANAX_UNROLL
                    for (short ii = 0; ii < stile_t::kFragThrRows; ++ii) {
                        QS_ANAX_UNROLL
                        for (short jj = 0; jj < stile_t::kFragThrCols; ++jj) {
                            const int r = base_row + iq * kU + ii * stile_t::kFragRowsJump + sm;
                            const int c = base_col + ik * kU + jj + sn;
                            const short loc = ii * stile_t::kFragThrCols + jj;
                            fg[loc] = (r < c) ? kNegInf : fg[loc];
                        }
                    }
                }
            }
        }

        if constexpr (!kFastAlignedCausal) {
            if (window > 0) {
                const int base_row = int(tid.x) * BQ + qL_off + tm;
                const int base_col = kb * BK;
                QS_ANAX_UNROLL
                for (short iq = 0; iq < TQ; ++iq) {
                    QS_ANAX_UNROLL
                    for (short ik = 0; ik < TK; ++ik) {
                        thread auto& fg = Stile.frag_at(iq, ik);
                        QS_ANAX_UNROLL
                        for (short ii = 0; ii < stile_t::kFragThrRows; ++ii) {
                            QS_ANAX_UNROLL
                            for (short jj = 0; jj < stile_t::kFragThrCols; ++jj) {
                                const int r = base_row + iq * kU + ii * stile_t::kFragRowsJump + sm;
                                const int c = base_col + ik * kU + jj + sn;
                                const short loc = ii * stile_t::kFragThrCols + jj;
                                fg[loc] = (c <= r - window) ? kNegInf : fg[loc];
                            }
                        }
                    }
                }
            }
        }

        metal::vec<float, kRowsPT> new_max;
        metal::vec<float, kRowsPT> factor;
        QS_ANAX_UNROLL
        for (short i = 0; i < kRowsPT; ++i) new_max[i] = max_score[i];

        QS_ANAX_UNROLL
        for (short iq = 0; iq < TQ; ++iq) {
            QS_ANAX_UNROLL
            for (short ii = 0; ii < stile_t::kFragThrRows; ++ii) {
                const short loc0 = ii * stile_t::kFragThrCols;
                float m = Stile.frag_at(iq, 0)[loc0];
                QS_ANAX_UNROLL
                for (short ik = 0; ik < TK; ++ik) {
                    QS_ANAX_UNROLL
                    for (short jj = 0; jj < stile_t::kFragThrCols; ++jj) {
                        m = metal::max(m, Stile.frag_at(iq, ik)[loc0 + jj]);
                    }
                }
                m = metal::max(m, simd_shuffle_xor(m, ushort(1)));
                m = metal::max(m, simd_shuffle_xor(m, ushort(8)));
                const short r = iq * stile_t::kFragThrRows + ii;
                new_max[r] = metal::max(new_max[r], m);
            }
        }

        Stile.template row_bin_op<ExpSubOp>(new_max);

        QS_ANAX_UNROLL
        for (short i = 0; i < kRowsPT; ++i) {
            if (new_max[i] <= -1e30f) {
                factor[i] = 1.0f;
            } else {
                factor[i] = fast::exp2(max_score[i] - new_max[i]);
                max_score[i] = new_max[i];
            }
        }
        QS_ANAX_UNROLL
        for (short i = 0; i < kRowsPT; ++i) sum_score[i] *= factor[i];

        Stile.template row_reduce<SumOp>(sum_score);
        Otile.template row_bin_op<MulOp>(factor);
        simdgroup_barrier(mem_flags::mem_none);

        QS_ANAX_UNROLL
        for (short iq = 0; iq < TQ; ++iq) {
            QS_ANAX_UNROLL
            for (short id = 0; id < TDV; id += 2) {
                if constexpr (BDV == 128 && WN == 1) {
                    if (id == 4) threadgroup_barrier(mem_flags::mem_none);
                }
                QS_ANAX_UNROLL
                for (short ik = 0; ik < TK; ++ik) {
                    NaxTile<bfloat, 1, 2> Vtile;
                    const int voff = ik * kU * int(v_s2) + id * kU;
                    if constexpr (kFastAlignedCausal) {
                        Vtile.load(V + voff, int(v_s2));
                    } else if (k_tail) {
                        Vtile.load_rows(V + voff, int(v_s2), lim_rows_k - ik * kU);
                    } else {
                        Vtile.load(V + voff, int(v_s2));
                    }
                    BaseNaxFrag::mma(
                        Otile.frag_at(iq, id), Otile.frag_at(iq, id + 1),
                        Stile.frag_at(iq, ik), metal::false_type{},
                        Vtile.frag_at(0, 0), Vtile.frag_at(0, 1), metal::false_type{});
                }
            }
        }

        K += BK * int(k_s2);
        Kp += BK * k_ld;
        V += BK * int(v_s2);
    }

    threadgroup_barrier(mem_flags::mem_none);

    if constexpr (!kFastAlignedCausal) {
        if (!last_pass) {
            Otile.store(Sout + srow0 * kSW + d_part * (BDV / WN), kSW);
            if (sn == 0 && d_part == 0) {
                QS_ANAX_UNROLL
                for (short i = 0; i < kRowsPT; ++i) {
                    const int64_t r = srow0 + sm + i * otile_t::kFragRowsJump;
                    Sout[r * kSW + BDV] = max_score[i];
                    Sout[r * kSW + BDV + 1] = sum_score[i];
                }
            }
            return;
        }
    }

    metal::vec<float, kRowsPT> rcp;
    QS_ANAX_UNROLL
    for (short i = 0; i < kRowsPT; ++i) {
        rcp[i] = (sum_score[i] > 0.0f) ? (1.0f / sum_score[i]) : 0.0f;
    }
    Otile.template row_bin_op<MulOp>(rcp);

    O += tm * int(o_s2);
    if constexpr (kFastAlignedCausal) {
        Otile.store(O, int(o_s2));
    } else if (!align_q && is_last_q) {
        if (lim_rows_q <= 0) return;
        Otile.store_rows(O, int(o_s2), lim_rows_q);
    } else {
        Otile.store(O, int(o_s2));
    }
}

template <int BD, int BDV, int WM, int WN, bool kQ8>
METAL_FUNC void run_nax_prefill(
    const device bfloat* Q,
    const device bfloat* K,
    const device bfloat* V,
    const device bfloat* sinks,
    const device float* Sin,
    const device int* cfg,
    device bfloat* O,
    device float* Sout,
    const device int8_t* Qq,
    const device int8_t* Kq,
    const device float* q_scale,
    const device float* k_scale,
    threadgroup float* xchg,
    uint simd_group_id,
    uint simd_lane_id,
    uint3 tid
) {
    run_nax_prefill_impl<BD, BDV, WM, WN, kQ8, false>(
        Q, K, V, sinks, Sin, cfg, O, Sout, Qq, Kq, q_scale, k_scale, xchg, simd_group_id, simd_lane_id, tid);
}

} // namespace qs_attn_nax
#endif // __METAL_VERSION__ >= 400

namespace qs_cores {

struct NaxPrefillAttnCore {
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run_impl(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        threadgroup float* xchg,
        uint simd_group_id,
        uint simd_lane_id,
        uint3 tgid3
    ) {
        typedef typename Binding::in_t Policy;
        constexpr int DK = Policy::kDK;
        constexpr int DV = Policy::kDV;
        constexpr int WM = Policy::kWM;
        constexpr int WN = Policy::kWN;
        constexpr bool kQ8 = Policy::kQ8;
        constexpr bool kFastAlignedCausal = Policy::kFastAlignedCausal;
        if constexpr (kQ8) {
            qs_attn_nax::run_nax_prefill_impl<DK, DV, WM, WN, true, kFastAlignedCausal>(
                reinterpret_cast<const device bfloat*>(b.qs__op_q),
                reinterpret_cast<const device bfloat*>(b.qs__op_k),
                reinterpret_cast<const device bfloat*>(b.qs__op_v),
                reinterpret_cast<const device bfloat*>(b.qs__op_sinks),
                reinterpret_cast<const device float*>(b.qs__op_state_in),
                reinterpret_cast<const device int*>(b.qs__op_cfg),
                reinterpret_cast<device bfloat*>(b.qs__op_out),
                reinterpret_cast<device float*>(b.qs__op_state_out),
                reinterpret_cast<const device int8_t*>(b.qs__op_qi),
                reinterpret_cast<const device int8_t*>(b.qs__op_ki),
                reinterpret_cast<const device float*>(b.qs__op_qs),
                reinterpret_cast<const device float*>(b.qs__op_ks),
                xchg,
                simd_group_id,
                simd_lane_id,
                tgid3);
        } else {
            qs_attn_nax::run_nax_prefill_impl<DK, DV, WM, WN, false, kFastAlignedCausal>(
                reinterpret_cast<const device bfloat*>(b.qs__op_q),
                reinterpret_cast<const device bfloat*>(b.qs__op_k),
                reinterpret_cast<const device bfloat*>(b.qs__op_v),
                reinterpret_cast<const device bfloat*>(b.qs__op_sinks),
                reinterpret_cast<const device float*>(b.qs__op_state_in),
                reinterpret_cast<const device int*>(b.qs__op_cfg),
                reinterpret_cast<device bfloat*>(b.qs__op_out),
                reinterpret_cast<device float*>(b.qs__op_state_out),
                (const device int8_t*)nullptr,
                (const device int8_t*)nullptr,
                (const device float*)nullptr,
                (const device float*)nullptr,
                xchg,
                simd_group_id,
                simd_lane_id,
                tgid3);
        }
        (void)p;
    }
#endif

    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p
        QS_METAL_MIN_ATTRS
    ) {
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
        static_assert(Binding::in_t::kWN == 1, "NaxPrefillAttnCore WN > 1 requires smem_bytes > 0");
        run_impl<Binding>(b, p, (threadgroup float*)nullptr, QS_HW_WARP_ID(), QS_HW_LANE_ID(), qs_tgid3);
#else
        (void)b;
        (void)p;
#endif
    }

    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        QS_SHARED_PTR(qs_u8) smem
        QS_METAL_MIN_ATTRS
    ) {
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
        run_impl<Binding>(b, p, reinterpret_cast<threadgroup float*>(smem), QS_HW_WARP_ID(), QS_HW_LANE_ID(), qs_tgid3);
#else
        (void)b;
        (void)p;
        (void)smem;
#endif
    }
};

} // namespace qs_cores

#endif // QS_ATTN_NAX_PREFILL_QKH_HPP
