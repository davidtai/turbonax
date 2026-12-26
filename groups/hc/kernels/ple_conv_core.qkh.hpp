// SPDX-License-Identifier: Apache-2.0
// Composable Apple Metal 4.0 Generic PLE Causal Dilated Depthwise Conv1D + SiLU + Residual Core (`PleConvCore`).
//
// Supports `k_size` in `2..8`, `dilation >= 1`, arbitrary `c_tot >= 1`, `seq_len >= 1`, `b_cnt >= 1`,
// and optional `prev_state` (`has_prev != 0`).
//
// Arithmetic contract (`.mlx_safe`, 0-ULP bit-exact against Stock MLX 0.33.0 on Metal GPU for
// `conv1d + silu + add + add` and `PleTreeConvAddCore` / `PleDilatedConvAddCore`):
//   1. `acc = sum_{k=0..K-1} fma(float(x[t + k * dilation, c]), float(w[c, k]), acc)` (F32, init `0.0f`)
//   2. `conv_bf = bfloat(acc)`
//   3. `sig_bf = Sigmoid<bfloat>(conv_bf)` (exact step-by-step MLX BF16 sigmoid, 0-ULP vs Stock MLX 0.33.0
//      on Metal GPU across all 65,536 BF16 bit patterns including GPU hardware DAZ/FTZ on `0xC2AF..0xC2B1`)
//   4. `conv_act = bfloat(float(conv_bf) * float(sig_bf))`
//   5. `addend = bfloat(float(gv_in) + float(conv_act))`
//   6. `out = bfloat(float(stream_in) + float(addend))`
//
// Vectorization (`S4`): when `(c_tot & 3u) == 0u && k_size == 4u` (with 8-byte aligned buffers enforced
// by `PLE_CONV_CONTRACT`), each thread processes 4 contiguous channels with coalesced `vec<bfloat, 4>`
// loads/stores across all 7 buffers and unrolled 4-tap FMA. Arbitrary `c_tot` / `k_size` falls back
// to the scalar path with identical BF16 rounding and hoisted base offsets (`S2`).
//
// Zero threadgroup memory (`smem_bytes() == 0`), zero barriers, zero private stack allocas.
// Grid: `(ceilDiv(c_tot, ((c_tot & 3) == 0 && k_size == 4) ? 512 : 128), max(seq_len, state_len), b_cnt)`,
// Threadgroup: `(128, 1, 1)`.

#ifndef QS_HC_PLE_CONV_CORE_QKH_HPP
#define QS_HC_PLE_CONV_CORE_QKH_HPP

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
#include <metal_stdlib>
#endif

namespace qs_hooks {

struct PleConvLoader {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(QS_CONST_REF(CtxT) ctx) {
        return ctx.qs__op_gvn_in[ctx.col_idx];
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE bfloat loadGvn(QS_CONST_REF(Bindings) b, size_t off) {
        return reinterpret_cast<const device bfloat*>(b.qs__op_gvn_in)[off];
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE bfloat loadPrevState(QS_CONST_REF(Bindings) b, size_t off) {
        return reinterpret_cast<const device bfloat*>(b.qs__op_prev_state)[off];
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE float loadConvW(QS_CONST_REF(Bindings) b, uint off) {
        return float(reinterpret_cast<const device bfloat*>(b.qs__op_conv_w)[off]);
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE bfloat loadGv(QS_CONST_REF(Bindings) b, size_t off) {
        return reinterpret_cast<const device bfloat*>(b.qs__op_gv_in)[off];
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE bfloat loadStream(QS_CONST_REF(Bindings) b, size_t off) {
        return reinterpret_cast<const device bfloat*>(b.qs__op_stream_in)[off];
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE metal::vec<bfloat, 4> loadGvn4(QS_CONST_REF(Bindings) b, size_t off) {
        return *reinterpret_cast<const device metal::vec<bfloat, 4>*>(
            reinterpret_cast<const device bfloat*>(b.qs__op_gvn_in) + off);
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE metal::vec<bfloat, 4> loadPrevState4(QS_CONST_REF(Bindings) b, size_t off) {
        return *reinterpret_cast<const device metal::vec<bfloat, 4>*>(
            reinterpret_cast<const device bfloat*>(b.qs__op_prev_state) + off);
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE metal::vec<bfloat, 4> loadConvW4(QS_CONST_REF(Bindings) b, uint off) {
        return *reinterpret_cast<const device metal::vec<bfloat, 4>*>(
            reinterpret_cast<const device bfloat*>(b.qs__op_conv_w) + off);
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE metal::vec<bfloat, 4> loadGv4(QS_CONST_REF(Bindings) b, size_t off) {
        return *reinterpret_cast<const device metal::vec<bfloat, 4>*>(
            reinterpret_cast<const device bfloat*>(b.qs__op_gv_in) + off);
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE metal::vec<bfloat, 4> loadStream4(QS_CONST_REF(Bindings) b, size_t off) {
        return *reinterpret_cast<const device metal::vec<bfloat, 4>*>(
            reinterpret_cast<const device bfloat*>(b.qs__op_stream_in) + off);
    }
#endif
};

struct PleConvStore {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(float v, QS_CONST_REF(CtxT) ctx) {
        const qs_bf16 out = qs_bf16_from_f32_hw(v);
        ctx.qs__op_out[ctx.col_idx] = out;
        ctx.qs__op_next_state[ctx.col_idx] = out;
        return out;
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void storeOut(QS_CONST_REF(Bindings) b, size_t off, bfloat v) {
        reinterpret_cast<device bfloat*>(b.qs__op_out)[off] = v;
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void storeNextState(QS_CONST_REF(Bindings) b, size_t off, bfloat v) {
        reinterpret_cast<device bfloat*>(b.qs__op_next_state)[off] = v;
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void storeOut4(QS_CONST_REF(Bindings) b, size_t off, metal::vec<bfloat, 4> v) {
        *reinterpret_cast<device metal::vec<bfloat, 4>*>(
            reinterpret_cast<device bfloat*>(b.qs__op_out) + off) = v;
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void storeNextState4(QS_CONST_REF(Bindings) b, size_t off, metal::vec<bfloat, 4> v) {
        *reinterpret_cast<device metal::vec<bfloat, 4>*>(
            reinterpret_cast<device bfloat*>(b.qs__op_next_state) + off) = v;
    }
#endif
};

} // namespace qs_hooks

namespace qs_cores {

struct PleConvCore {
    template <typename Binding>
    static constexpr qs_u32 smem_bytes() {
        return 0u;
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    // Exact Stock MLX 0.33.0 `Sigmoid<bfloat>` step-by-step rounding under `.mlx_safe`:
    // matches Stock MLX 0.33.0 on Metal GPU 0-ULP across all 65,536 BF16 bit patterns (including
    // Apple GPU hardware DAZ/FTZ flushing `0xC2AF..0xC2B1` subnormal outputs to `0.0`),
    // saturates `|x| > 90` cleanly to `1.0` / `0.0` (O5), and preserves NaN as `0x7FC0` (O3/F12).
    static QS_DEVICE QS_FORCEINLINE bfloat sigmoid_bf16_exact(bfloat x_bf) {
        const ushort bits = as_type<ushort>(x_bf);
        const ushort abs_bits = bits & 0x7FFFu;
        const bool is_nan = abs_bits > 0x7F80u;
        const float g = float(x_bf);
        const float ax = float(as_type<bfloat>(abs_bits));
        const bfloat ex = bfloat(metal::precise::exp(ax));
        const bfloat den = bfloat(1.0f + float(ex));
        const bfloat sy = bfloat(metal::precise::divide(1.0f, float(den)));
        const bfloat res = (g < 0.0f) ? sy : bfloat(1.0f - float(sy));
        return is_nan ? as_type<bfloat>(ushort(0x7FC0u)) : res;
    }

    // Exact 4-round BF16 PLE tail matching stock MLX (`ple.zig:576-580`) & `PleTreeConvAddCore`:
    //   conv_bf  = bf16(acc)
    //   sig_bf   = Sigmoid<bfloat>(conv_bf)
    //   conv_act = bf16(conv_bf * sig_bf)
    //   addend   = bf16(gv + conv_act)
    //   out      = bf16(stream + addend)
    static QS_DEVICE QS_FORCEINLINE bfloat ple_epilogue_bf16(float acc, bfloat gv_bf, bfloat stream_bf) {
        const bfloat conv_bf = bfloat(acc);
        const bfloat sig_bf = sigmoid_bf16_exact(conv_bf);
        const bfloat conv_act = bfloat(float(conv_bf) * float(sig_bf));
        const bfloat addend = bfloat(float(gv_bf) + float(conv_act));
        return bfloat(float(stream_bf) + float(addend));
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
        typedef typename Binding::store_t Store;

        const uint lane = QS_HW_LANE_ID();
        const uint sg = QS_HW_WARP_ID();
        const uint tid = sg * 32u + lane;

        const uint t = QS_BLOCK_IDX_Y();
        const uint batch = QS_BLOCK_IDX_Z();

        const uint b_cnt = p.qs__op_b_cnt;
        const uint seq_len = p.qs__op_seq_len;
        const uint c_tot = p.qs__op_c_tot;
        const uint k_size = p.qs__op_k_size;
        const uint dilation = p.qs__op_dilation;
        const uint has_prev = p.qs__op_has_prev;
        if (batch >= b_cnt || k_size == 0u || k_size > 8u || dilation == 0u) return;

        const uint state_len = (k_size - 1u) * dilation;
        const size_t c_tot_sz = size_t(c_tot);
        const size_t seq_span = size_t(seq_len) * c_tot_sz;
        const size_t state_span = size_t(state_len) * c_tot_sz;
        const size_t seq_batch_base = size_t(batch) * seq_span;
        const size_t st_batch_base = size_t(batch) * state_span;
        const size_t t_row_off = size_t(t) * c_tot_sz;
        const size_t step_off = size_t(dilation) * c_tot_sz;
        const size_t next_src_off = seq_span + t_row_off;

        if ((c_tot & 3u) == 0u && k_size == 4u) {
            const uint c0 = (QS_BLOCK_IDX_X() * 128u + tid) << 2;
            if (c0 >= c_tot) return;

            const size_t seq_batch_c = seq_batch_base + size_t(c0);
            const size_t st_batch_c = st_batch_base + size_t(c0);

            if (t < seq_len) {
                const size_t row_off = seq_batch_c + t_row_off;
                const metal::vec<bfloat, 4> gv4 = Loader::loadGv4(b, row_off);
                const metal::vec<bfloat, 4> st4 = Loader::loadStream4(b, row_off);

                const uint w_c0 = c0 << 2;
                const metal::vec<bfloat, 4> cw0 = Loader::loadConvW4(b, w_c0 + 0u);
                const metal::vec<bfloat, 4> cw1 = Loader::loadConvW4(b, w_c0 + 4u);
                const metal::vec<bfloat, 4> cw2 = Loader::loadConvW4(b, w_c0 + 8u);
                const metal::vec<bfloat, 4> cw3 = Loader::loadConvW4(b, w_c0 + 12u);

                float4 acc = float4(0.0f);
                size_t cur_off = t_row_off;
#pragma clang loop unroll(full)
                for (uint k = 0u; k < 4u; ++k) {
                    metal::vec<bfloat, 4> xv;
                    if (cur_off < state_span) {
                        xv = (has_prev != 0u)
                            ? Loader::loadPrevState4(b, st_batch_c + cur_off)
                            : metal::vec<bfloat, 4>(bfloat(0.0f));
                    } else {
                        xv = Loader::loadGvn4(b, seq_batch_c + (cur_off - state_span));
                    }
                    acc[0] = metal::fma(float(xv[0]), float(cw0[k]), acc[0]);
                    acc[1] = metal::fma(float(xv[1]), float(cw1[k]), acc[1]);
                    acc[2] = metal::fma(float(xv[2]), float(cw2[k]), acc[2]);
                    acc[3] = metal::fma(float(xv[3]), float(cw3[k]), acc[3]);
                    cur_off += step_off;
                }

                metal::vec<bfloat, 4> res4;
#pragma clang loop unroll(full)
                for (int r = 0; r < 4; ++r) {
                    res4[r] = ple_epilogue_bf16(acc[r], gv4[r], st4[r]);
                }
                Store::storeOut4(b, row_off, res4);
            }

            if (t < state_len) {
                metal::vec<bfloat, 4> sv4;
                if (next_src_off < state_span) {
                    sv4 = (has_prev != 0u)
                        ? Loader::loadPrevState4(b, st_batch_c + next_src_off)
                        : metal::vec<bfloat, 4>(bfloat(0.0f));
                } else {
                    sv4 = Loader::loadGvn4(b, seq_batch_c + (next_src_off - state_span));
                }
                Store::storeNextState4(b, st_batch_c + t_row_off, sv4);
            }
        } else {
            const uint c = QS_BLOCK_IDX_X() * 128u + tid;
            if (c >= c_tot) return;

            const size_t seq_batch_c = seq_batch_base + size_t(c);
            const size_t st_batch_c = st_batch_base + size_t(c);

            if (t < seq_len) {
                const size_t row_off = seq_batch_c + t_row_off;
                const bfloat gv_bf = Loader::loadGv(b, row_off);
                const bfloat st_bf = Loader::loadStream(b, row_off);

                float acc = 0.0f;
                const uint w_base = c * k_size;
                size_t cur_off = t_row_off;
                for (uint k = 0u; k < k_size; ++k) {
                    bfloat xv;
                    if (cur_off < state_span) {
                        xv = (has_prev != 0u)
                            ? Loader::loadPrevState(b, st_batch_c + cur_off)
                            : bfloat(0.0f);
                    } else {
                        xv = Loader::loadGvn(b, seq_batch_c + (cur_off - state_span));
                    }
                    acc = metal::fma(float(xv), Loader::loadConvW(b, w_base + k), acc);
                    cur_off += step_off;
                }
                Store::storeOut(b, row_off, ple_epilogue_bf16(acc, gv_bf, st_bf));
            }

            if (t < state_len) {
                bfloat sv;
                if (next_src_off < state_span) {
                    sv = (has_prev != 0u)
                        ? Loader::loadPrevState(b, st_batch_c + next_src_off)
                        : bfloat(0.0f);
                } else {
                    sv = Loader::loadGvn(b, seq_batch_c + (next_src_off - state_span));
                }
                Store::storeNextState(b, st_batch_c + t_row_off, sv);
            }
        }
#else
        (void)b;
        (void)p;
#endif
    }
};

} // namespace qs_cores

#endif // QS_HC_PLE_CONV_CORE_QKH_HPP
