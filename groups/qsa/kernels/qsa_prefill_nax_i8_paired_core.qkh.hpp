// SPDX-License-Identifier: Apache-2.0
// Composable Apple Metal 4.0 QSA Paired 2-Query NAX INT8 QK + INT8 PV Sparse FlashAttention Prefill
// (`QsaPrefillNaxI8PairedCore`) and hooks.
//
// Exact 0-ULP equivalence with verbatim `src/attention/qsa.metal` (`QSA_KERNEL == 21`,
// `tnx_qsa_prefill_nax_i8_paired`, `T = bfloat16, GQA = 8, TOPK_CAP = 512, K21_MODE = 11,
// ADAPTIVE_PAIR = 0, PAIR_THRESH = 5, BLK_KV_VEC = 0, K21_MIRROR = 0, XCHG_I16 = 0`, served L258):
//   - 4 simdgroups (`dh = 0..3`, each owning `DH_DIM = 64` of `D = 256`), `12,592 B <= 16 KB` SMEM
//   - `CAP_R = 514` single-pass parallel union merge for `KB <= 512` (multi-chunk capable for larger KB)
//   - Block-packed KV (`BLK_KV = 1, BLK_KV_VEC = 0`), double-buffered `half4` scaled QK exchange
//   - `16x32x32` NAX INT8 QK + `16x32x32` NAX INT8 PV via `src/mpp.metal` (`execution_simdgroup`)
//   - Enforces BOTH latent sparse-attention safety guards (0-ULP identical for all valid inputs):
//       1. Empty chunk / `k_len == 0` / `LA == 0 && LB == 0` / `U == 0`: skips KV/NAX loop cleanly
//          and writes deterministic `0.0f` (`rr = 0.0f`) with zero NaNs and zero KV reads.
//       2. Unsigned `blk_id` bounds check (`uint(x) < uint(n_blk_k)`): masks any negative or
//          `>= n_blk_k` block ID to `n0 = 0 / n1 = 0, bid_safe = 0u` before bit-packing into
//          `uni[]` and before reading `ks_base + pos4`, preventing negative OOB reads.
//
// Grid: `(ceil(qL / 2), hkv, 1)` threadgroups, TG: `(128, 1, 1)`, `.mlx_safe`.

#ifndef QS_QSA_PREFILL_NAX_I8_PAIRED_CORE_QKH_HPP
#define QS_QSA_PREFILL_NAX_I8_PAIRED_CORE_QKH_HPP

#ifndef TNX_QSA_HEAD_DIM
#error "TNX_QSA_HEAD_DIM must be defined by turbonax-fusion-gen from groups/qsa/src/graphs.zig"
#endif
#ifndef TNX_QSA_GQA_SERVED
#error "TNX_QSA_GQA_SERVED must be defined by turbonax-fusion-gen from groups/qsa/src/graphs.zig"
#endif
#ifndef TNX_QSA_PREFILL_TOPK_CAP
#error "TNX_QSA_PREFILL_TOPK_CAP must be defined by turbonax-fusion-gen from groups/qsa/src/graphs.zig"
#endif
#ifndef TNX_QSA_PREFILL_CAP_R
#error "TNX_QSA_PREFILL_CAP_R must be defined by turbonax-fusion-gen from groups/qsa/src/graphs.zig"
#endif

static_assert(TNX_QSA_HEAD_DIM == 256, "QsaPrefillNaxI8PairedCore requires HEAD_DIM == 256");
static_assert(TNX_QSA_GQA_SERVED == 8, "QsaPrefillNaxI8PairedCore requires GQA == 8");
static_assert(TNX_QSA_PREFILL_TOPK_CAP >= 1 && TNX_QSA_PREFILL_TOPK_CAP <= 2048, "TOPK_CAP out of range");
static_assert(TNX_QSA_PREFILL_CAP_R == 514, "K21_MODE=11 requires CAP_R == 514");

namespace qs_qsa_k21_detail {

struct QsaK21Smem11 {
    union {
        qs_u16 xchg_h[2][4][32 * 16];  // 8,192 B (4-SG double-buffered scaled fp16 xchg)
        qs_i8 q_stage[4 * 512];        // 2,048 B
        struct {
            qs_i32 blk_tmp[2][514];    // 4,112 B
            qs_u16 dpre[515];          // 1,030 B
        } merge;                       // 5,144 B
    };
    qs_u32 uni[2 * 514 + 4];           // 4,128 B (16-B aligned for ks_t float4 loads)
    float ks_t[2][32];                 //   256 B
    qs_i32 sg_tot[4];                  //    16 B
};
static_assert(sizeof(QsaK21Smem11) == 12592u, "QsaK21Smem11 size mismatch");
static_assert(sizeof(QsaK21Smem11) <= 16384u, "QsaK21Smem11 must stay <= 16 KB");

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
struct QsaK21OfTile {
    float4 c0_a0;
    float4 c0_a1;
    float4 c0_b0;
    float4 c0_b1;
    float4 c1_a0;
    float4 c1_a1;
    float4 c1_b0;
    float4 c1_b1;
};
#endif

} // namespace qs_qsa_k21_detail

namespace qs_hooks {

struct QsaPairedBlkKvI8Loader {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;
    QS_STATIC_CONSTEXPR int kGqa = TNX_QSA_GQA_SERVED;
    QS_STATIC_CONSTEXPR int kTopkCap = TNX_QSA_PREFILL_TOPK_CAP;
    QS_STATIC_CONSTEXPR int kCapR = TNX_QSA_PREFILL_CAP_R;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_i8 apply(QS_CONST_REF(CtxT) ctx) {
        return ctx.qs__op_q_q[(size_t)ctx.col_idx];
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE int load_block(QS_CONST_REF(Bindings) b, long idx) {
        return reinterpret_cast<const device int*>(b.qs__op_blocks)[idx];
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE float load_q_scale(QS_CONST_REF(Bindings) b, size_t idx) {
        return reinterpret_cast<const device float*>(b.qs__op_q_s)[idx];
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE uint4 load_q_vec16(QS_CONST_REF(Bindings) b, size_t off) {
        return *reinterpret_cast<const device uint4*>(reinterpret_cast<const device int8_t*>(b.qs__op_q_q) + off);
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE const device int8_t* kq_base_ptr(QS_CONST_REF(Bindings) b, size_t off) {
        return reinterpret_cast<const device int8_t*>(b.qs__op_k_q) + off;
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE const device int8_t* vq_base_ptr(QS_CONST_REF(Bindings) b, size_t off) {
        return reinterpret_cast<const device int8_t*>(b.qs__op_v_q) + off;
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE const device float* ks_base_ptr(QS_CONST_REF(Bindings) b, size_t off) {
        return reinterpret_cast<const device float*>(b.qs__op_k_s) + off;
    }
#endif
};

struct QsaPrefillVmScaleBf16Store {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(float v, QS_CONST_REF(CtxT) ctx) {
        const qs_bf16 out = qs_f32_to_bf16_rne(v);
        ctx.qs__op_out[(size_t)ctx.col_idx] = out;
        return out;
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void store_pair(
        QS_CONST_REF(Bindings) b,
        int kvh,
        int h0,
        int qL,
        int t0,
        int t1,
        bool has1,
        ushort dh,
        short fn,
        uint vm_s1,
        uint vm_s2,
        ::qs_qsa_k21_detail::QsaK21OfTile of,
        float2 sum_s
    ) {
        constexpr int D = 256;
        constexpr int DH_DIM_P = 64;
        const device float* vm_ptr = reinterpret_cast<const device float*>(b.qs__op_vm)
            + (size_t)kvh * (size_t)vm_s1 + (size_t)(dh * DH_DIM_P) * (size_t)vm_s2;
        device bfloat* out_base = reinterpret_cast<device bfloat*>(b.qs__op_out);
        auto load_vm = [&](int col) __attribute__((always_inline)) -> float {
            const float v = vm_ptr[(size_t)col * (size_t)vm_s2];
            return ((v > 1e-20f) || !(v >= -FLT_MAX)) ? v : 1e-20f;
        };
        auto write_ch = [&](device bfloat* o_ptr, int col, float4 vals, float rr) __attribute__((always_inline)) {
            const float4 vm4 = float4(
                load_vm(col + 0), load_vm(col + 1), load_vm(col + 2), load_vm(col + 3));
            const float4 scaled = vals * (vm4 * rr);
            *reinterpret_cast<device metal::vec<bfloat, 4>*>(o_ptr + col) =
                metal::vec<bfloat, 4>(bfloat(scaled.x), bfloat(scaled.y), bfloat(scaled.z), bfloat(scaled.w));
        };
        {
            const float rr0 = qs_is_nonfinite_f32(sum_s.x)
                ? qs_qnan_f32()
                : ((sum_s.x > 0.0f) ? (1.0f / (127.0f * sum_s.x)) : 0.0f);
            device bfloat* o_ptr0 = out_base + ((long)h0 * (long)qL + (long)t0) * D + dh * DH_DIM_P;
            write_ch(o_ptr0, 0 * 16 + int(fn), of.c0_a0, rr0);
            write_ch(o_ptr0, 1 * 16 + int(fn), of.c0_b0, rr0);
            write_ch(o_ptr0, 2 * 16 + int(fn), of.c1_a0, rr0);
            write_ch(o_ptr0, 3 * 16 + int(fn), of.c1_b0, rr0);
        }
        if (has1) {
            const float rr1 = qs_is_nonfinite_f32(sum_s.y)
                ? qs_qnan_f32()
                : ((sum_s.y > 0.0f) ? (1.0f / (127.0f * sum_s.y)) : 0.0f);
            device bfloat* o_ptr1 = out_base + ((long)h0 * (long)qL + (long)t1) * D + dh * DH_DIM_P;
            write_ch(o_ptr1, 0 * 16 + int(fn), of.c0_a1, rr1);
            write_ch(o_ptr1, 1 * 16 + int(fn), of.c0_b1, rr1);
            write_ch(o_ptr1, 2 * 16 + int(fn), of.c1_a1, rr1);
            write_ch(o_ptr1, 3 * 16 + int(fn), of.c1_b1, rr1);
        }
    }
#endif
};

} // namespace qs_hooks

namespace qs_cores {

struct QsaPrefillNaxI8PairedCore {
    template <typename Binding>
    static constexpr qs_u32 smem_bytes() {
        return (qs_u32)sizeof(::qs_qsa_k21_detail::QsaK21Smem11);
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

        constexpr int CAP_R = Loader::kCapR;
        constexpr int TOPK_CAP = Loader::kTopkCap;
        constexpr int K_SUB = 32;
        constexpr int K21_NT = 128;
        constexpr int DH_DIM_P = 64;
        constexpr int N_CH = 2;
        constexpr int SB = 8;
        constexpr int PV_N = 32;
        constexpr int PV_K = 32;
        constexpr float LOG127 = 6.98868468677f;
        constexpr float XCHG_SCALE = 1.0f / 64.0f;
        constexpr float XCHG_INV = 64.0f;

        threadgroup ::qs_qsa_k21_detail::QsaK21Smem11& s11 =
            *reinterpret_cast<threadgroup ::qs_qsa_k21_detail::QsaK21Smem11*>(smem);
        threadgroup half (*xchg4_h)[4][32 * 16] =
            reinterpret_cast<threadgroup half (*)[4][32 * 16]>(s11.xchg_h);

        const int tq = (int)QS_BLOCK_IDX_X();
        const int kvh = (int)QS_BLOCK_IDX_Y();
        const ushort dh = (ushort)QS_HW_WARP_ID();
        const ushort lane = (ushort)QS_HW_LANE_ID();
        const int tid = int(dh) * 32 + int(lane);

        const int qL = (int)p.qs__op_q_len;
        const int t0 = 2 * tq;
        if (t0 >= qL) return;
        const bool has1 = (t0 + 1) < qL;
        const int t1 = has1 ? (t0 + 1) : t0;

        // Instantiate MPP tensor ops up front so `fm`/`fn` are derived strictly through
        // `tnx_held_mask<16>` + `TNX_FOR_ALL_IN` (src/mpp.metal rules 1-3).
        constexpr auto qk_desc = mpp::tensor_ops::matmul2d_descriptor(
            16, 32, K_SUB, false, true, false,
            mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
        constexpr auto qk_acc_desc = mpp::tensor_ops::matmul2d_descriptor(
            16, 32, K_SUB, false, true, false,
            mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
        mpp::tensor_ops::matmul2d<qk_desc, metal::execution_simdgroup> qk_op;
        mpp::tensor_ops::matmul2d<qk_acc_desc, metal::execution_simdgroup> qk_op_acc;

        metal::tensor<threadgroup int8_t, metal::extents<int, K_SUB, 16>, metal::tensor_inline> Qt(
            reinterpret_cast<threadgroup int8_t*>(s11.q_stage) + dh * 512,
            metal::extents<int, K_SUB, 16>(),
            metal::array<int, 2>({1, K_SUB}));
        auto q_sl = Qt.template slice<K_SUB, 16>(0, 0);
        auto qa_ct0 = qk_op.template get_left_input_cooperative_tensor<int8_t, int8_t, int32_t>();
        auto qa_ct1 = qk_op.template get_left_input_cooperative_tensor<int8_t, int8_t, int32_t>();
        auto kb_ct = qk_op.template get_right_input_cooperative_tensor<int8_t, int8_t, int32_t>();

        constexpr auto pv_desc = mpp::tensor_ops::matmul2d_descriptor(
            16, PV_N, PV_K, false, false, false,
            mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
        mpp::tensor_ops::matmul2d<pv_desc, metal::execution_simdgroup> pv_op;
        auto pa_ct = pv_op.template get_left_input_cooperative_tensor<int8_t, int8_t, int32_t>();
        auto vb_ct = pv_op.template get_right_input_cooperative_tensor<int8_t, int8_t, int32_t>();

        auto s_ct_probe = qk_op.template get_destination_cooperative_tensor<
            metal::remove_addrspace_t<decltype(qa_ct0)>,
            metal::remove_addrspace_t<decltype(kb_ct)>, int32_t>();
        auto o_ct_probe = pv_op.template get_destination_cooperative_tensor<
            metal::remove_addrspace_t<decltype(pa_ct)>,
            metal::remove_addrspace_t<decltype(vb_ct)>, int32_t>();
        bool mpp_layout_ok = (short(s_ct_probe.get_capacity()) <= 16) && (short(o_ct_probe.get_capacity()) <= 16);
        uint s_cnt = 0u;
        uint o_cnt = 0u;
        short fm = 0;
        short fn = 0;
        TNX_FOR_HELD(s_ct_probe, i, r_loc, c_loc) {
            if (i == 0u) {
                fm = short(r_loc);
                fn = short(c_loc);
            }
            if (r_loc != int(fm) + ((i & 4u) ? 8 : 0) || c_loc != int(fn) + ((i & 8u) ? 16 : 0) + int(i & 3u)) {
                mpp_layout_ok = false;
            }
            s_cnt += 1u;
        }
        TNX_FOR_HELD(o_ct_probe, i, r_loc, c_loc) {
            if (r_loc != int(fm) + ((i & 4u) ? 8 : 0) || c_loc != int(fn) + ((i & 8u) ? 16 : 0) + int(i & 3u)) {
                mpp_layout_ok = false;
            }
            o_cnt += 1u;
        }
        if (s_cnt != 16u || o_cnt != 16u || (fn & 3) != 0 || fm < 0 || fm >= 8 || fn < 0 || fn >= 16) {
            mpp_layout_ok = false;
        }
        if (!mpp_layout_ok) {
            const float4 nan4 = float4(TNX_NAN);
            const ::qs_qsa_k21_detail::QsaK21OfTile of_nan = { nan4, nan4, nan4, nan4, nan4, nan4, nan4, nan4 };
            const int h_poison = kvh * 8 + int(lane & 7u);
            const short fn_poison = short((lane >> 3u) * 4u);
            Store::store_pair(b, kvh, h_poison, qL, t0, t1, has1, dh, fn_poison, p.qs__op_vm_s1, p.qs__op_vm_s2, of_nan, float2(1.0f, 1.0f));
            return;
        }

        const int offset = p.qs__op_offset;
        const int kL = (int)p.qs__op_k_len;
        const int KB = (int)p.qs__op_kb;
        const float scale2 = p.qs__op_scale * 1.44269504088896340736f;
        const int h_blk_stride_param = (int)p.qs__op_h_blk_stride;
        const long bl_s1 = (long)p.qs__op_bl_s1;
        const long bl_s2 = (long)p.qs__op_bl_s2;

        const int h0 = kvh * 8 + int(fm);

        const int p0 = offset + t0;
        const int c0 = (p0 + 1 > 0) ? ((p0 + 1) >> 2) : 0;
        const int tok_end0 = metal::min(p0 + 1, kL);
        const int ntail0 = (tok_end0 > (c0 << 2)) ? (tok_end0 - (c0 << 2)) : 0;

        const int p1 = p0 + 1;
        const int c1 = (p1 + 1 > 0) ? ((p1 + 1) >> 2) : 0;
        const int tok_end1 = metal::min(p1 + 1, kL);
        const int ntail1 = (has1 && tok_end1 > (c1 << 2)) ? (tok_end1 - (c1 << 2)) : 0;

        const long bl_off0 = (long)t0 * bl_s1;
        const long bl_off1 = (long)t1 * bl_s1;

        auto find_nsel = [&](long off) __attribute__((always_inline)) -> int {
            int lo_b = 0;
            int hi_b = KB;
            while (lo_b < hi_b) {
                const int mid_b = (lo_b + hi_b) >> 1;
                if (Loader::load_block(b, off + (long)mid_b * bl_s2) != 0x7fffffff) {
                    lo_b = mid_b + 1;
                } else {
                    hi_b = mid_b;
                }
            }
            return lo_b;
        };

        const int nsel0 = (tok_end0 > 0) ? find_nsel(bl_off0) : 0;
        const int nsel1 = (has1 && tok_end1 > 0) ? find_nsel(bl_off1) : 0;
        const int LA = (tok_end0 > 0) ? (nsel0 + (ntail0 > 0 ? 1 : 0)) : 0;
        const int LB = (has1 && tok_end1 > 0) ? (nsel1 + (ntail1 > 0 ? 1 : 0)) : 0;

        const float qs0_sc = Loader::load_q_scale(b, (size_t)h0 * (size_t)qL + (size_t)t0) * scale2;
        const float qs1_sc = has1 ? (Loader::load_q_scale(b, (size_t)h0 * (size_t)qL + (size_t)t1) * scale2) : 0.0f;

        ::qs_qsa_k21_detail::QsaK21OfTile of = {
            float4(0.0f), float4(0.0f), float4(0.0f), float4(0.0f),
            float4(0.0f), float4(0.0f), float4(0.0f), float4(0.0f)
        };
        float2 max_s = float2(-FLT_MAX, -FLT_MAX);
        float2 sum_s = float2(0.0f, 0.0f);

        const int n_blk_k = (kL > 0) ? ((kL + 3) >> 2) : 0;
        // Latent guard #1: empty KV / zero visible blocks (`LA == 0 && LB == 0` or `n_blk_k == 0`).
        // Clean rows write deterministic 0.0f; non-finite q_s or vm still propagate NaN.
        if (n_blk_k == 0 || (LA == 0 && LB == 0)) {
            const float2 empty_sum = float2(
                qs_is_nonfinite_f32(qs0_sc) ? qs_qnan_f32() : 0.0f,
                (has1 && qs_is_nonfinite_f32(qs1_sc)) ? qs_qnan_f32() : 0.0f);
            Store::store_pair(b, kvh, h0, qL, t0, t1, has1, dh, fn, p.qs__op_vm_s1, p.qs__op_vm_s2, of, empty_sum);
            return;
        }

        const int h_blk_stride = (h_blk_stride_param > 0) ? h_blk_stride_param : n_blk_k;
        const int L_pad_k = n_blk_k * 4;
        const size_t kq_blk_base_off = (size_t)kvh * (size_t)h_blk_stride * 1024ul
            + (size_t)(dh * DH_DIM_P * 4)
            + (size_t)((fm & 3) * 32 + fn);
        const size_t ks_head_base = (size_t)kvh * (size_t)h_blk_stride * 4ul;
        const device int8_t* kq_base_p = Loader::kq_base_ptr(b, kq_blk_base_off);
        const device int8_t* vq_base_p = Loader::vq_base_ptr(b, kq_blk_base_off);
        const device float* ks_base = Loader::ks_base_ptr(b, ks_head_base);

        auto load_k_dir = [&](const device int8_t* base, uint4 kr, short ch_k) __attribute__((always_inline)) {
#pragma clang loop unroll(full)
            for (short r = 0; r < 4; ++r) {
                const device int8_t* ptr = base + (size_t)kr[r] * 1024ul + (size_t)(ch_k * 128);
                const char4 v0 = *reinterpret_cast<const device char4*>(ptr);
                const char4 v1 = *reinterpret_cast<const device char4*>(ptr + 16);
                kb_ct[0 + r * 4 + 0] = v0[0]; kb_ct[0 + r * 4 + 1] = v0[1];
                kb_ct[0 + r * 4 + 2] = v0[2]; kb_ct[0 + r * 4 + 3] = v0[3];
                kb_ct[16 + r * 4 + 0] = v1[0]; kb_ct[16 + r * 4 + 1] = v1[1];
                kb_ct[16 + r * 4 + 2] = v1[2]; kb_ct[16 + r * 4 + 3] = v1[3];
            }
        };

        auto load_v_dir = [&](const device int8_t* base, uint4 kr, short ch_v) __attribute__((always_inline)) {
#pragma clang loop unroll(full)
            for (short r = 0; r < 4; ++r) {
                const device int8_t* ptr = base + (size_t)kr[r] * 1024ul + (size_t)(ch_v * 128);
                const int r_base = (r >> 1) * 16 + (r & 1) * 4;
                const char4 v0 = *reinterpret_cast<const device char4*>(ptr);
                const char4 v1 = *reinterpret_cast<const device char4*>(ptr + 16);
                vb_ct[r_base + 0] = v0[0]; vb_ct[r_base + 1] = v0[1];
                vb_ct[r_base + 2] = v0[2]; vb_ct[r_base + 3] = v0[3];
                vb_ct[r_base + 8] = v1[0]; vb_ct[r_base + 9] = v1[1];
                vb_ct[r_base + 10] = v1[2]; vb_ct[r_base + 11] = v1[3];
            }
        };

        // Stage Q (t0 rows 0..7, t1 rows 8..15) into qa_ct0 and qa_ct1.
        {
            const int qr = int(lane >> 1u);
            const int chunk = int(lane & 1u) * 16;
            const int hq_r = kvh * 8 + (qr & 7);
            const int q_tok = (qr < 8) ? t0 : t1;
#pragma clang loop unroll(full)
            for (int ch_q = 0; ch_q < N_CH; ++ch_q) {
                uint4 qv = uint4(0u);
                if (qr < 8 || has1) {
                    const size_t qoff = ((size_t)hq_r * (size_t)qL + (size_t)q_tok) * 256ul
                        + (size_t)(dh * DH_DIM_P + ch_q * K_SUB + chunk);
                    qv = Loader::load_q_vec16(b, qoff);
                }
                *reinterpret_cast<threadgroup uint4*>(
                    reinterpret_cast<threadgroup int8_t*>(s11.q_stage) + dh * 512 + qr * K_SUB + chunk) = qv;
                metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup);
                if (ch_q == 0) qa_ct0.load(q_sl);
                else qa_ct1.load(q_sl);
                metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup);
            }
            // Zero the 4 unused tail slots of `s11.uni[2*CAP_R .. 2*CAP_R+3]` (1 per SG) used to
            // record packed max(|k_s|) upper-16-bit magnitudes outside the K-loop.
            if (lane == 0u) s11.uni[2 * CAP_R + int(dh)] = 0u;
            metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        }

        auto run_merged_steps = [&](int U, bool has_more_chunks) __attribute__((always_inline)) {
            const int nsteps = (U + SB - 1) / SB;
            if (nsteps == 0) return;

            int b_id_lane = 0, n0_lane = 0, n1_lane = 0;
            auto fetch_step = [&](int u0) __attribute__((always_inline)) {
                b_id_lane = 0; n0_lane = 0; n1_lane = 0;
                if (lane < 8u) {
                    const int u = u0 + int(lane);
                    if (u < U) {
                        const uint e = s11.uni[u];
                        b_id_lane = int(e & 0xFFFFFFu);
                        n0_lane = int((e >> 24u) & 7u);
                        n1_lane = int((e >> 27u) & 7u);
                    }
                }
            };
            fetch_step(0);

            uint4 krow = uint4(0u);
            for (int step = 0; step < nsteps; ++step) {
                const int cur_sb = step & 1;
#pragma clang loop unroll(full)
                for (short r = 0; r < 4; ++r) {
                    const int bid = metal::simd_shuffle(b_id_lane, ushort((fm + 8 * r) >> 2));
                    krow[r] = (uint(bid) < uint(n_blk_k)) ? uint(bid) : 0u;
                }
                const ushort src_u0 = ushort(fn >> 2);
                const ushort src_u1 = ushort(4 + (fn >> 2));
                const int2 nvis0 = int2(metal::simd_shuffle(n0_lane, src_u0), metal::simd_shuffle(n0_lane, src_u1));
                const int2 nvis1 = has1
                    ? int2(metal::simd_shuffle(n1_lane, src_u0), metal::simd_shuffle(n1_lane, src_u1))
                    : int2(0, 0);
                const int cur_bid_lane = b_id_lane;
                if (step + 1 < nsteps) {
                    fetch_step((step + 1) * SB);
                }

                float2 fac = float2(1.0f, 1.0f);
                float2 bs = float2(0.0f, 0.0f);

                {
                    auto s_ct = qk_op.template get_destination_cooperative_tensor<
                        metal::remove_addrspace_t<decltype(qa_ct0)>,
                        metal::remove_addrspace_t<decltype(kb_ct)>, int32_t>();

                    load_k_dir(kq_base_p, krow, 0);
                    qk_op.run(qa_ct0, kb_ct, s_ct);
                    load_k_dir(kq_base_p, krow, 1);
                    qk_op_acc.run(qa_ct1, kb_ct, s_ct);

                    threadgroup half* mine = xchg4_h[cur_sb][dh] + lane * 16;
#pragma clang loop unroll(full)
                    for (short i = 0; i < 16; i += 4) {
                        *reinterpret_cast<threadgroup half4*>(mine + i) =
                            half4(float4(s_ct[i], s_ct[i + 1], s_ct[i + 2], s_ct[i + 3]) * XCHG_SCALE);
                    }

                    if (dh == 0u && lane < 8u) {
                        float4 kv4 = float4(0.0f);
                        // Latent guard #2: unsigned bounds check prevents negative-bid OOB read.
                        if (uint(cur_bid_lane) < uint(n_blk_k)) {
                            const int pos4 = cur_bid_lane * 4;
                            if (pos4 + 3 < L_pad_k && ((reinterpret_cast<ulong>(ks_base + pos4) & 15ul) == 0ul)) {
                                kv4 = *reinterpret_cast<const device float4*>(ks_base + pos4);
                            } else {
                                for (int jj = 0; jj < 4; ++jj) {
                                    if (pos4 + jj < kL) kv4[jj] = ks_base[pos4 + jj];
                                }
                            }
                        }
                        *reinterpret_cast<threadgroup float4*>(s11.ks_t[cur_sb] + int(lane) * 4) = kv4;
                    }
                    metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);

                    const threadgroup half* q0 = xchg4_h[cur_sb][0] + lane * 16;
                    const threadgroup half* q1 = xchg4_h[cur_sb][1] + lane * 16;
                    const threadgroup half* q2 = xchg4_h[cur_sb][2] + lane * 16;
                    const threadgroup half* q3 = xchg4_h[cur_sb][3] + lane * 16;

                    auto compute_sc = [&](short f, int nv0, int nv1, thread float4& s0_out, thread float4& s1_out) __attribute__((always_inline)) {
                        const float4 kv_v4 = *reinterpret_cast<const threadgroup float4*>(s11.ks_t[cur_sb] + 16 * f + int(fn));
                        const float4 sum0_v = ((float4(*reinterpret_cast<const threadgroup half4*>(q0 + 8 * f))
                            + float4(*reinterpret_cast<const threadgroup half4*>(q1 + 8 * f)))
                            + (float4(*reinterpret_cast<const threadgroup half4*>(q2 + 8 * f))
                            + float4(*reinterpret_cast<const threadgroup half4*>(q3 + 8 * f)))) * XCHG_INV;
                        const float4 sum1_v = ((float4(*reinterpret_cast<const threadgroup half4*>(q0 + 8 * f + 4))
                            + float4(*reinterpret_cast<const threadgroup half4*>(q1 + 8 * f + 4)))
                            + (float4(*reinterpret_cast<const threadgroup half4*>(q2 + 8 * f + 4))
                            + float4(*reinterpret_cast<const threadgroup half4*>(q3 + 8 * f + 4)))) * XCHG_INV;
                        const float4 sc0_base = qs0_sc * kv_v4;
                        const float4 sc1_base = qs1_sc * kv_v4;
                        s0_out = float4(
                            (0 < nv0) ? (sum0_v.x * sc0_base.x) : -INFINITY,
                            (1 < nv0) ? (sum0_v.y * sc0_base.y) : -INFINITY,
                            (2 < nv0) ? (sum0_v.z * sc0_base.z) : -INFINITY,
                            (3 < nv0) ? (sum0_v.w * sc0_base.w) : -INFINITY);
                        s1_out = float4(
                            (0 < nv1) ? (sum1_v.x * sc1_base.x) : -INFINITY,
                            (1 < nv1) ? (sum1_v.y * sc1_base.y) : -INFINITY,
                            (2 < nv1) ? (sum1_v.z * sc1_base.z) : -INFINITY,
                            (3 < nv1) ? (sum1_v.w * sc1_base.w) : -INFINITY);
                    };
                    float4 sc_f0_i0, sc_f0_i1, sc_f1_i0, sc_f1_i1;
                    compute_sc(0, nvis0.x, nvis1.x, sc_f0_i0, sc_f0_i1);
                    compute_sc(1, nvis0.y, nvis1.y, sc_f1_i0, sc_f1_i1);

#pragma clang loop unroll(full)
                    for (short i = 0; i < 2; ++i) {
                        const float4 s_a = (i == 0) ? sc_f0_i0 : sc_f0_i1;
                        const float4 s_b = (i == 0) ? sc_f1_i0 : sc_f1_i1;
                        float mb = metal::max(
                            metal::max(metal::max(s_a.x, s_a.y), metal::max(s_a.z, s_a.w)),
                            metal::max(metal::max(s_b.x, s_b.y), metal::max(s_b.z, s_b.w)));
                        mb = metal::max(mb, metal::simd_shuffle_xor(mb, ushort(1)));
                        mb = metal::max(mb, metal::simd_shuffle_xor(mb, ushort(8)));
                        const bool mb_ok = (mb > -1e30f);
                        const float mn = metal::max(max_s[i], mb);
                        fac[i] = (max_s[i] == -FLT_MAX || mn == -FLT_MAX) ? 0.0f : metal::fast::exp2(max_s[i] - mn);
                        bs[i] = (!mb_ok || mn == -FLT_MAX) ? 0.0f : metal::fast::exp2(mb - mn);
                        const float off = mb_ok ? (LOG127 - mb) : -100.0f;
                        const int nv_a = (i == 0) ? nvis0.x : nvis1.x;
                        const int nv_b = (i == 0) ? nvis0.y : nvis1.y;
                        const float4 f0 = mb_ok ? float4(
                            (0 < nv_a) ? metal::fast::exp2(s_a.x + off) : 0.0f,
                            (1 < nv_a) ? metal::fast::exp2(s_a.y + off) : 0.0f,
                            (2 < nv_a) ? metal::fast::exp2(s_a.z + off) : 0.0f,
                            (3 < nv_a) ? metal::fast::exp2(s_a.w + off) : 0.0f) : float4(0.0f);
                        const float4 f1 = mb_ok ? float4(
                            (0 < nv_b) ? metal::fast::exp2(s_b.x + off) : 0.0f,
                            (1 < nv_b) ? metal::fast::exp2(s_b.y + off) : 0.0f,
                            (2 < nv_b) ? metal::fast::exp2(s_b.z + off) : 0.0f,
                            (3 < nv_b) ? metal::fast::exp2(s_b.w + off) : 0.0f) : float4(0.0f);
                        const int4 iq0 = metal::min(int4(metal::rint(f0)), int4(127));
                        const int4 iq1 = metal::min(int4(metal::rint(f1)), int4(127));
#pragma clang loop unroll(full)
                        for (short j = 0; j < 4; ++j) {
                            pa_ct[0 + 4 * i + j] = int8_t(iq0[j]);
                            pa_ct[8 + 4 * i + j] = int8_t(iq1[j]);
                        }
                        const int4 r4 = iq0 + iq1;
                        int rs_i = (r4[0] + r4[1]) + (r4[2] + r4[3]);
                        rs_i += metal::simd_shuffle_xor(rs_i, ushort(1));
                        rs_i += metal::simd_shuffle_xor(rs_i, ushort(8));
                        max_s[i] = mn;
                        sum_s[i] = metal::fma(sum_s[i], fac[i], float(rs_i) * bs[i]);
                    }
                }

                {
                    auto o_ct = pv_op.template get_destination_cooperative_tensor<
                        metal::remove_addrspace_t<decltype(pa_ct)>,
                        metal::remove_addrspace_t<decltype(vb_ct)>, int32_t>();
                    load_v_dir(vq_base_p, krow, 0);
                    pv_op.run(pa_ct, vb_ct, o_ct);
                    of.c0_a0 = metal::fma(of.c0_a0, float4(fac.x), float4(float(o_ct[0]), float(o_ct[1]), float(o_ct[2]), float(o_ct[3])) * bs.x);
                    of.c0_a1 = metal::fma(of.c0_a1, float4(fac.y), float4(float(o_ct[4]), float(o_ct[5]), float(o_ct[6]), float(o_ct[7])) * bs.y);
                    of.c0_b0 = metal::fma(of.c0_b0, float4(fac.x), float4(float(o_ct[8]), float(o_ct[9]), float(o_ct[10]), float(o_ct[11])) * bs.x);
                    of.c0_b1 = metal::fma(of.c0_b1, float4(fac.y), float4(float(o_ct[12]), float(o_ct[13]), float(o_ct[14]), float(o_ct[15])) * bs.y);
                    load_v_dir(vq_base_p, krow, 1);
                    pv_op.run(pa_ct, vb_ct, o_ct);
                    of.c1_a0 = metal::fma(of.c1_a0, float4(fac.x), float4(float(o_ct[0]), float(o_ct[1]), float(o_ct[2]), float(o_ct[3])) * bs.x);
                    of.c1_a1 = metal::fma(of.c1_a1, float4(fac.y), float4(float(o_ct[4]), float(o_ct[5]), float(o_ct[6]), float(o_ct[7])) * bs.y);
                    of.c1_b0 = metal::fma(of.c1_b0, float4(fac.x), float4(float(o_ct[8]), float(o_ct[9]), float(o_ct[10]), float(o_ct[11])) * bs.x);
                    of.c1_b1 = metal::fma(of.c1_b1, float4(fac.y), float4(float(o_ct[12]), float(o_ct[13]), float(o_ct[14]), float(o_ct[15])) * bs.y);
                }
            }
            if (has_more_chunks) metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        };

        int ia = 0;
        int ib = 0;
        while (ia < LA || ib < LB) {
            const int nsel_a_rem = metal::max(0, nsel0 - ia);
            const int nsel_b_rem = metal::max(0, nsel1 - ib);
            const int nsel_a_load = metal::min(CAP_R, nsel_a_rem);
            const int nsel_b_load = metal::min(CAP_R, nsel_b_rem);
            const int na_max = metal::min(CAP_R, LA - ia);
            const int nb_max = metal::min(CAP_R, LB - ib);

            for (int i = tid; i < nsel_a_load; i += K21_NT) {
                s11.merge.blk_tmp[0][i] = Loader::load_block(b, bl_off0 + (long)(ia + i) * bl_s2);
            }
            for (int j = tid; j < nsel_b_load; j += K21_NT) {
                s11.merge.blk_tmp[1][j] = Loader::load_block(b, bl_off1 + (long)(ib + j) * bl_s2);
            }
            metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);

            auto ea = [&](int i) __attribute__((always_inline)) -> int {
                return (i < nsel_a_load) ? s11.merge.blk_tmp[0][i] : c0;
            };
            auto eb = [&](int j) __attribute__((always_inline)) -> int {
                return (j < nsel_b_load) ? s11.merge.blk_tmp[1][j] : c1;
            };

            int la_c = na_max;
            int lb_c = nb_max;
            if constexpr (TOPK_CAP > CAP_R) {
                const int next_a = (ia + CAP_R < LA)
                    ? ((ia + CAP_R < nsel0) ? Loader::load_block(b, bl_off0 + (long)(ia + CAP_R) * bl_s2) : c0)
                    : 0x7fffffff;
                const int next_b = (ib + CAP_R < LB)
                    ? ((ib + CAP_R < nsel1) ? Loader::load_block(b, bl_off1 + (long)(ib + CAP_R) * bl_s2) : c1)
                    : 0x7fffffff;
                const int cutoff = metal::min(next_a, next_b);
                if (cutoff < 0x7fffffff) {
                    int lo = 0, hi = na_max;
                    while (lo < hi) {
                        const int m = (lo + hi) >> 1;
                        if (ea(m) < cutoff) lo = m + 1; else hi = m;
                    }
                    la_c = lo;
                    lo = 0; hi = nb_max;
                    while (lo < hi) {
                        const int m = (lo + hi) >> 1;
                        if (eb(m) < cutoff) lo = m + 1; else hi = m;
                    }
                    lb_c = lo;
                }
            }

            auto lowA = [&](int x) __attribute__((always_inline)) -> int {
                int lo = 0, hi = la_c;
                while (lo < hi) {
                    const int m = (lo + hi) >> 1;
                    if (ea(m) < x) lo = m + 1; else hi = m;
                }
                return lo;
            };
            auto lowB = [&](int x) __attribute__((always_inline)) -> int {
                int lo = 0, hi = lb_c;
                while (lo < hi) {
                    const int m = (lo + hi) >> 1;
                    if (eb(m) < x) lo = m + 1; else hi = m;
                }
                return lo;
            };

            constexpr int RUN = (CAP_R + 1 + K21_NT - 1) / K21_NT;
            const int j0 = tid * RUN;
            uint dup = 0u;
            int cnt = 0;
            int cached_lowA[RUN];
            for (int r = 0; r < RUN && j0 + r < lb_c; ++r) {
                const int x = eb(j0 + r);
                const int l = lowA(x);
                cached_lowA[r] = l;
                if (l < la_c && ea(l) == x) {
                    dup |= (1u << r);
                    ++cnt;
                }
            }
            int pre = metal::simd_prefix_exclusive_sum(cnt);
            const int tot = metal::simd_sum(cnt);
            if (lane == 0u) s11.sg_tot[dh] = tot;
            metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
            for (int s_i = 0; s_i < int(dh); ++s_i) pre += s11.sg_tot[s_i];
            const int dups = s11.sg_tot[0] + s11.sg_tot[1] + s11.sg_tot[2] + s11.sg_tot[3];
            for (int r = 0; r < RUN && j0 + r < lb_c; ++r) {
                s11.merge.dpre[j0 + r] = ushort(pre);
                pre += int((dup >> r) & 1u);
            }
            if (tid == 0) s11.merge.dpre[lb_c] = ushort(dups);
            metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);

            for (int i = tid; i < la_c; i += K21_NT) {
                const int x = ea(i);
                const int l = lowB(x);
                const bool both = (l < lb_c) && (eb(l) == x);
                // Latent guard #2: unsigned bounds check masks out-of-range/negative `x` safely.
                const bool x_ok = (uint(x) < uint(n_blk_k));
                const uint n0 = x_ok ? uint(metal::clamp(tok_end0 - x * 4, 0, 4)) : 0u;
                const uint n1 = (both && x_ok) ? uint(metal::clamp(tok_end1 - x * 4, 0, 4)) : 0u;
                const uint bid_safe = x_ok ? uint(x) : 0u;
                const int out_u = i + l - int(s11.merge.dpre[l]);
                s11.uni[out_u] = bid_safe | (n0 << 24u) | (n1 << 27u);
            }
            for (int r = 0; r < RUN && j0 + r < lb_c; ++r) {
                if ((dup & (1u << r)) != 0u) continue;
                const int j = j0 + r;
                const int x = eb(j);
                const int l = cached_lowA[r];
                const bool x_ok = (uint(x) < uint(n_blk_k));
                const uint n1 = x_ok ? uint(metal::clamp(tok_end1 - x * 4, 0, 4)) : 0u;
                const uint bid_safe = x_ok ? uint(x) : 0u;
                const int out_u = j - int(s11.merge.dpre[j]) + l;
                s11.uni[out_u] = bid_safe | (n1 << 27u);
            }
            const int U = la_c + lb_c - dups;
            metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);

            ia += la_c;
            ib += lb_c;

            if (U == 0) {
                if (la_c == 0 && lb_c == 0) break;
                continue;
            }
            {
                auto umax_u32 = [](uint a, uint b) __attribute__((always_inline)) -> uint {
                    return (a > b) ? a : b;
                };
                uint ks_hi0_local = 0u;
                uint ks_hi1_local = 0u;
                const bool ks_aligned16 = ((reinterpret_cast<ulong>(ks_base) & 15ul) == 0ul);
                for (int u = tid; u < U; u += K21_NT) {
                    const uint e = s11.uni[u];
                    const uint n0_v = (e >> 24u) & 7u;
                    const uint n1_v = (e >> 27u) & 7u;
                    if ((n0_v | n1_v) == 0u) continue;
                    const int pos4 = int(e & 0xFFFFFFu) * 4;
                    float4 kv4 = float4(0.0f);
                    if (ks_aligned16 && pos4 + 3 < kL) {
                        kv4 = *reinterpret_cast<const device float4*>(ks_base + pos4);
                    } else {
                        for (int jj = 0; jj < 4; ++jj) {
                            if (pos4 + jj < kL) kv4[jj] = ks_base[pos4 + jj];
                        }
                    }
                    const uint b0 = (as_type<uint>(kv4.x) & 0x7FFFFFFFu) >> 16u;
                    const uint b1 = (as_type<uint>(kv4.y) & 0x7FFFFFFFu) >> 16u;
                    const uint b2 = (as_type<uint>(kv4.z) & 0x7FFFFFFFu) >> 16u;
                    const uint b3 = (as_type<uint>(kv4.w) & 0x7FFFFFFFu) >> 16u;
                    if (n0_v != 0u) {
                        uint m = b0;
                        if (n0_v > 1u) m = umax_u32(m, b1);
                        if (n0_v > 2u) m = umax_u32(m, b2);
                        if (n0_v > 3u) m = umax_u32(m, b3);
                        ks_hi0_local = umax_u32(ks_hi0_local, m);
                    }
                    if (n1_v != 0u) {
                        uint m = b0;
                        if (n1_v > 1u) m = umax_u32(m, b1);
                        if (n1_v > 2u) m = umax_u32(m, b2);
                        if (n1_v > 3u) m = umax_u32(m, b3);
                        ks_hi1_local = umax_u32(ks_hi1_local, m);
                    }
                }
                auto simd_umax_u32 = [&](uint v) __attribute__((always_inline)) -> uint {
                    v = umax_u32(v, metal::simd_shuffle_xor(v, ushort(16)));
                    v = umax_u32(v, metal::simd_shuffle_xor(v, ushort(8)));
                    v = umax_u32(v, metal::simd_shuffle_xor(v, ushort(4)));
                    v = umax_u32(v, metal::simd_shuffle_xor(v, ushort(2)));
                    v = umax_u32(v, metal::simd_shuffle_xor(v, ushort(1)));
                    return v;
                };
                const uint sg_hi0 = simd_umax_u32(ks_hi0_local);
                const uint sg_hi1 = simd_umax_u32(ks_hi1_local);
                if (lane == 0u) {
                    const uint prev = s11.uni[2 * CAP_R + int(dh)];
                    const uint merged_hi0 = umax_u32(prev & 0xFFFFu, sg_hi0);
                    const uint merged_hi1 = umax_u32(prev >> 16u, sg_hi1);
                    s11.uni[2 * CAP_R + int(dh)] = merged_hi0 | (merged_hi1 << 16u);
                }
            }
            run_merged_steps(U, (ia < LA || ib < LB));
        }

        const uint u0 = s11.uni[2 * CAP_R + 0];
        const uint u1 = s11.uni[2 * CAP_R + 1];
        const uint u2 = s11.uni[2 * CAP_R + 2];
        const uint u3 = s11.uni[2 * CAP_R + 3];
        auto umax4_u32 = [](uint a, uint b, uint c, uint d) __attribute__((always_inline)) -> uint {
            const uint ab = (a > b) ? a : b;
            const uint cd = (c > d) ? c : d;
            return (ab > cd) ? ab : cd;
        };
        const uint ks_hi0 = umax4_u32(u0 & 0xFFFFu, u1 & 0xFFFFu, u2 & 0xFFFFu, u3 & 0xFFFFu);
        const uint ks_hi1 = umax4_u32(u0 >> 16u, u1 >> 16u, u2 >> 16u, u3 >> 16u);
        const float ks_mag0 = as_type<float>(ks_hi0 << 16u);
        const float ks_mag1 = as_type<float>(ks_hi1 << 16u);
        if (qs_is_nonfinite_f32(qs0_sc * ks_mag0) || qs_is_nonfinite_f32(max_s.x)) sum_s.x = qs_qnan_f32();
        if (has1 && (qs_is_nonfinite_f32(qs1_sc * ks_mag1) || qs_is_nonfinite_f32(max_s.y))) sum_s.y = qs_qnan_f32();

        Store::store_pair(b, kvh, h0, qL, t0, t1, has1, dh, fn, p.qs__op_vm_s1, p.qs__op_vm_s2, of, sum_s);
#else
        (void)b;
        (void)p;
#endif
    }
};

} // namespace qs_cores

#endif // QS_QSA_PREFILL_NAX_I8_PAIRED_CORE_QKH_HPP
