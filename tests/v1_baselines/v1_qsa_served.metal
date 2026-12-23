// SPDX-License-Identifier: Apache-2.0
// Verbatim TurboNAX v1 (`25b193e:src/attention/qsa.metal`) Metal 4.0 reference baselines
// for the 5 served Qwen4 QSA kernels:
//   1. `v1_qsa_select_packed_f32_k512_d11`:
//      `QSA_KERNEL == 2`, `QSA_SELECT_PACKED == 1`, `QSA_SELECT_BATCH == 0`,
//      `T=float, TGS=512, K=512, DIGITS=11, K2_FAST=1, ITEMS_THR=16`
//   2. `v1_qsa_score_i8_nsg4_m3_f16`:
//      `QSA_KERNEL == 12`, `NSGVAL=4, K12_MODE=3, OUT_T=half`
//   3. `v1_qsa_decode_parts_gqa8_ch32`:
//      `QSA_KERNEL == 7`, `T=bfloat, GQA=8, CH=32, RATIO_DIV_CH=1`
//   4. `v1_qsa_decode_merge_ns65`:
//      `QSA_KERNEL == 8`, `T=bfloat, NS=65`
//   5. `v1_qsa_tree_dec_solo_multiq_w4_ns40`:
//      `QSA_KERNEL == 37`, `QSA_TREE_BATCH_NO_STRIDES=0, QSA_TREE_BATCH_SOLO=1, K37_ALLOW_W8=1`,
//      `T=bfloat, GQA=8, NS=40, MAX_W=4`
//
// Adapted ONLY in `kernel void` signatures and buffer bindings for Quicksilver launch.
// Zero MLX dependencies.

#include <metal_stdlib>
#include <metal_simdgroup>
#include <metal_atomic>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace metal;

// ── Verbatim Header Helpers from `25b193e:src/attention/qsa.metal` ───────────

static inline __attribute__((always_inline)) uint tnx_qsa_ord(float v) {
  if (metal::isnan(v)) return 0xFFFFFFFFu;
  if (v == 0.0f) return 0x80000000u;
  const uint u = as_type<uint>(v);
  return (u & 0x80000000u) ? (~u) : (u | 0x80000000u);
}

template <typename ElemT>
inline __attribute__((always_inline)) uint tnx_qsa_ord_val(ElemT v);

template <>
inline __attribute__((always_inline)) uint tnx_qsa_ord_val<float>(float v) {
  return tnx_qsa_ord(v);
}

template <>
inline __attribute__((always_inline)) uint tnx_qsa_ord_val<half>(half v) {
  const ushort h = as_type<ushort>(v);
  uint o;
  if ((h & 0x7FFFu) > 0x7C00u) {
    o = 0xFFFFu;
  } else if ((h & 0x7FFFu) == 0u) {
    o = 0x8000u;
  } else {
    o = (h & 0x8000u) ? (uint(~h) & 0xFFFFu) : (uint(h) | 0x8000u);
  }
  return o << 16;
}

template <>
inline __attribute__((always_inline)) uint tnx_qsa_ord_val<bfloat>(bfloat v) {
  const ushort b = as_type<ushort>(v);
  uint o;
  if ((b & 0x7FFFu) > 0x7F80u) {
    o = 0xFFFFu;
  } else if ((b & 0x7FFFu) == 0u) {
    o = 0x8000u;
  } else {
    o = (b & 0x8000u) ? (uint(~b) & 0xFFFFu) : (uint(b) | 0x8000u);
  }
  return o << 16;
}

static inline __attribute__((always_inline)) float tnx_bf_lo(uint w) { return as_type<float>(w << 16); }
static inline __attribute__((always_inline)) float tnx_bf_hi(uint w) { return as_type<float>(w & 0xffff0000u); }

static inline __attribute__((always_inline)) void tnx_unpack8_f32(uint4 r, thread float* f) {
  f[0] = tnx_bf_lo(r.x); f[1] = tnx_bf_hi(r.x);
  f[2] = tnx_bf_lo(r.y); f[3] = tnx_bf_hi(r.y);
  f[4] = tnx_bf_lo(r.z); f[5] = tnx_bf_hi(r.z);
  f[6] = tnx_bf_lo(r.w); f[7] = tnx_bf_hi(r.w);
}

template <typename ElemT>
static inline __attribute__((always_inline)) void tnx_unpack8_elem(uint4 w, thread ElemT* e) {
  #pragma clang loop unroll(full)
  for (int idx_u = 0; idx_u < 4; ++idx_u) {
    const vec<ElemT, 2> pr = as_type<vec<ElemT, 2>>(w[idx_u]);
    e[2 * idx_u] = pr.x;
    e[2 * idx_u + 1] = pr.y;
  }
}

template <typename ElemT>
static inline __attribute__((always_inline)) uint4 tnx_pack8_elem(thread const ElemT* e) {
  return uint4(
      as_type<uint>(vec<ElemT, 2>(e[0], e[1])),
      as_type<uint>(vec<ElemT, 2>(e[2], e[3])),
      as_type<uint>(vec<ElemT, 2>(e[4], e[5])),
      as_type<uint>(vec<ElemT, 2>(e[6], e[7])));
}

static inline __attribute__((always_inline)) float tnx_reduce8(thread float* v, ushort lane) {
  const bool b4 = (lane & 16) != 0;
  const bool b3 = (lane & 8) != 0;
  const bool b2 = (lane & 4) != 0;
  float w[4];
  #pragma clang loop unroll(full)
  for (int i = 0; i < 4; ++i) {
    w[i] = (b4 ? v[i + 4] : v[i]) + simd_shuffle_xor(b4 ? v[i] : v[i + 4], 16);
  }
  float x[2];
  #pragma clang loop unroll(full)
  for (int i = 0; i < 2; ++i) {
    x[i] = (b3 ? w[i + 2] : w[i]) + simd_shuffle_xor(b3 ? w[i] : w[i + 2], 8);
  }
  float y = (b2 ? x[1] : x[0]) + simd_shuffle_xor(b2 ? x[0] : x[1], 4);
  y += simd_shuffle_xor(y, 1);
  return y + simd_shuffle_xor(y, 2);
}

static inline __attribute__((always_inline)) uint2 tnx_qsa_scan_packed(
    uint gt, uint eq, uint lane, uint sg, uint nsg, threadgroup uint* sums) {
  const uint counts = gt | (eq << 16);
  const uint pre = metal::simd_prefix_exclusive_sum(counts);
  const uint total = metal::simd_sum(counts);
  if (lane == 0u) sums[sg] = total;
  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
  const uint group = (lane < nsg) ? sums[lane] : 0u;
  const uint off = metal::simd_shuffle(metal::simd_prefix_exclusive_sum(group), sg);
  return uint2(pre + off, metal::simd_sum(group));
}

// ── 1. `v1_qsa_select_packed_f32_k512_d11` ───────────────────────────────────
// QSA_KERNEL == 2, QSA_SELECT_PACKED == 1, QSA_SELECT_BATCH == 0,
// T = float, TGS = 512, K = 512, DIGITS = 11, K2_FAST = 1, ITEMS_THR = 16.
// Grid: (1, seq_len, 1), TG: (512, 1, 1).

struct V1QsaSelectPackedParams {
  uint seq_len;
  uint nb;
  int q_offset;
  int ratio;
};

kernel void v1_qsa_select_packed_f32_k512_d11(
    const device float* scores [[buffer(0)]],
    device int* ids [[buffer(1)]],
    constant V1QsaSelectPackedParams& p [[buffer(2)]],
    uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]],
    uint3 thread_position_in_threadgroup [[thread_position_in_threadgroup]],
    uint thread_index_in_simdgroup [[thread_index_in_simdgroup]],
    uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]]
) {
  using T = float;
  constexpr uint TGN = 512u;
  constexpr uint SIMDW = 32u;
  constexpr uint NSIMD = TGN / SIMDW;
  constexpr bool IS_HALF = (sizeof(T) == 2);
  constexpr uint DIGITS = 11u;
  constexpr uint BINS = 2048u;
  constexpr uint NBANKS = 1u;
  constexpr uint HIST_DB = 1u;
  constexpr uint HIST_TOTAL = HIST_DB * NBANKS * BINS;
  constexpr uint NLEV = 3u;
  constexpr uint MAX_BITS = 32u;
  constexpr uint KTOP = 512u;
  constexpr int SENTINEL = 2147483647;
  constexpr uint ITEMS_PER_THR = 16u;
  constexpr uint V4_PASSES = ITEMS_PER_THR / 4u;
  constexpr bool USE_K2_FAST = true;
  constexpr uint SGS_ROWS = 2u;
  constexpr uint SGS_COLS = NSIMD;

  threadgroup metal::atomic_uint hist[HIST_TOTAL];
  threadgroup uint sgs[SGS_ROWS][SGS_COLS];
  threadgroup uint sh[2][4];

  const uint row = threadgroup_position_in_grid.y;
  if (row >= p.seq_len) return;
  const uint tid = thread_position_in_threadgroup.x;
  const uint lane = thread_index_in_simdgroup;
  const uint sg = simdgroup_index_in_threadgroup;

  const uint nb = p.nb;
  const int q_pos = p.q_offset + int(row);
  const int ratio_v = p.ratio;
  const int vbi = (q_pos + 1 > 0) ? metal::min((q_pos + 1) / ratio_v, int(nb)) : 0;
  const uint vb = (vbi > 0) ? uint(vbi) : 0u;
  const device float* sc = scores + ulong(row) * ulong(nb);
  device int* outp = ids + ulong(row) * ulong(KTOP);

  if (vb <= KTOP) {
    for (uint i = tid; i < KTOP; i += TGN) outp[i] = (i < vb) ? int(i) : SENTINEL;
    return;
  }

  uint pref = 0u;
  uint fixed = 0u;
  uint need = KTOP;
  uint T_thresh = 0u;
  uint need_eq = 0u;

  const bool vec4_ok = ((reinterpret_cast<ulong>(sc) & (sizeof(vec<T, 4>) - 1ul)) == 0ul);

  if (vb <= TGN * ITEMS_PER_THR) {
    if constexpr (USE_K2_FAST) {
      using OrdT = uint;
      OrdT u_fast[ITEMS_PER_THR];
      const uint base_t = tid * ITEMS_PER_THR;
      const bool thr_active = (base_t < vb);
      const uint n_valid = thr_active ? metal::min(ITEMS_PER_THR, vb - base_t) : 0u;
      const bool vec16_ok = ((reinterpret_cast<ulong>(sc) & 15ul) == 0ul);
      if (thr_active) {
        if (vec16_ok && base_t + ITEMS_PER_THR <= vb) {
          #pragma clang loop unroll(full)
          for (uint vp = 0u; vp < V4_PASSES; ++vp) {
            const vec<T, 4> v4 = *(const device vec<T, 4>*)(sc + base_t + vp * 4u);
            #pragma clang loop unroll(full)
            for (uint k = 0u; k < 4u; ++k) u_fast[vp * 4u + k] = tnx_qsa_ord_val<T>(v4[k]);
          }
        } else {
          #pragma clang loop unroll(full)
          for (uint k = 0u; k < ITEMS_PER_THR; ++k) {
            u_fast[k] = (k < n_valid) ? tnx_qsa_ord_val<T>(sc[base_t + k]) : OrdT(0);
          }
        }
      }

      const uint my_bank = 0u;
      for (uint lv = 0u; lv < NLEV; ++lv) {
        const uint width = (DIGITS == 8u) ? 8u : (IS_HALF ? ((lv == 0u) ? 11u : 5u) : ((lv == 2u) ? 10u : 11u));
        const uint nbins = 1u << width;
        const uint shift = MAX_BITS - fixed - width;
        const uint hi_b = (fixed == 0u) ? (MAX_BITS - 1u) : (MAX_BITS - fixed);
        const uint sh_b = lv & 1u;
        const uint h_base = 0u;

        const uint clr_n = NBANKS * nbins;
        for (uint b = tid; b < clr_n; b += TGN) metal::atomic_store_explicit(&hist[b], 0u, metal::memory_order_relaxed);
        if (tid == 0u) { sh[sh_b][0] = 0u; sh[sh_b][1] = 0u; sh[sh_b][2] = 0u; }
        threadgroup_barrier(metal::mem_flags::mem_threadgroup);

        uint last_d = 0xFFFFFFFFu;
        uint run = 0u;
        if (thr_active) {
          #pragma clang loop unroll(full)
          for (uint k = 0u; k < ITEMS_PER_THR; ++k) {
            if (k < n_valid) {
              const uint u = uint(u_fast[k]);
              if (fixed == 0u || (u >> hi_b) == pref) {
                const uint d_bin = (u >> shift) & (nbins - 1u);
                if (d_bin == last_d) {
                  run += 1u;
                } else {
                  if (run != 0u) metal::atomic_fetch_add_explicit(&hist[h_base + my_bank + last_d], run, metal::memory_order_relaxed);
                  last_d = d_bin;
                  run = 1u;
                }
              }
            }
          }
        }
        const uint b0 = metal::simd_shuffle(last_d, 0);
        if (metal::simd_all(run != 0u && last_d == b0)) {
          const uint sg_sum = metal::simd_sum(run);
          if (lane == 0u) metal::atomic_fetch_add_explicit(&hist[h_base + my_bank + b0], sg_sum, metal::memory_order_relaxed);
        } else if (run != 0u) {
          metal::atomic_fetch_add_explicit(&hist[h_base + my_bank + last_d], run, metal::memory_order_relaxed);
        }
        threadgroup_barrier(metal::mem_flags::mem_threadgroup);

        if (HIST_DB == 1u && nbins >= TGN) {
          const uint chunk = nbins / TGN;
          const uint base_b = nbins - (tid + 1u) * chunk;
          uint tot = 0u;
          for (uint j = 0u; j < chunk; ++j) {
            uint c_b = 0u;
            for (uint bk = 0u; bk < NBANKS; ++bk) c_b += metal::atomic_load_explicit(&hist[h_base + bk * BINS + base_b + j], metal::memory_order_relaxed);
            tot += c_b;
          }
          const uint sg_pre_l = metal::simd_prefix_exclusive_sum(tot);
          const uint sg_tot = metal::simd_sum(tot);
          if (lane == 0u) sgs[0][sg] = sg_tot;
          threadgroup_barrier(metal::mem_flags::mem_threadgroup);
          const uint a = (lane < NSIMD) ? sgs[0][lane] : 0u;
          const uint pa = metal::simd_prefix_exclusive_sum(a);
          const uint pre = metal::simd_shuffle(pa, sg) + sg_pre_l;
          if (pre < need && need <= pre + tot) {
            uint acc = pre;
            for (uint jj = chunk; jj > 0u; --jj) {
              const uint bidx = base_b + jj - 1u;
              uint c_bin = 0u;
              for (uint bk = 0u; bk < NBANKS; ++bk) c_bin += metal::atomic_load_explicit(&hist[h_base + bk * BINS + bidx], metal::memory_order_relaxed);
              if (acc + c_bin >= need) { sh[sh_b][0] = bidx; sh[sh_b][1] = acc; sh[sh_b][2] = c_bin; break; }
              acc += c_bin;
            }
          }
        } else {
          if (sg == 0u) {
            const uint chunk = nbins / SIMDW;
            const uint base_b = nbins - (lane + 1u) * chunk;
            uint tot = 0u;
            for (uint j = 0u; j < chunk; ++j) {
              uint c_b = 0u;
              for (uint bk = 0u; bk < NBANKS; ++bk) c_b += metal::atomic_load_explicit(&hist[h_base + bk * BINS + base_b + j], metal::memory_order_relaxed);
              tot += c_b;
            }
            const uint pre = metal::simd_prefix_exclusive_sum(tot);
            if (pre < need && need <= pre + tot) {
              uint acc = pre;
              for (uint jj = chunk; jj > 0u; --jj) {
                const uint bidx = base_b + jj - 1u;
                uint c_bin = 0u;
                for (uint bk = 0u; bk < NBANKS; ++bk) c_bin += metal::atomic_load_explicit(&hist[h_base + bk * BINS + bidx], metal::memory_order_relaxed);
                if (acc + c_bin >= need) { sh[sh_b][0] = bidx; sh[sh_b][1] = acc; sh[sh_b][2] = c_bin; break; }
                acc += c_bin;
              }
            }
          }
        }
        threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        const uint d_sel = sh[sh_b][0];
        const uint above_w = sh[sh_b][1];
        const uint cnt_d = sh[sh_b][2];

        need = need - above_w;
        pref = (pref << width) | d_sel;
        fixed += width;
        if (cnt_d == need || fixed >= MAX_BITS) {
          T_thresh = (fixed >= MAX_BITS) ? pref : (pref << (MAX_BITS - fixed));
          need_eq = need;
          break;
        }
      }

      OrdT thresh_ord = OrdT(T_thresh);
      uint gt_mask = 0u;
      uint eq_mask = 0u;
      if (thr_active) {
        #pragma clang loop unroll(full)
        for (uint k = 0u; k < ITEMS_PER_THR; ++k) {
          if (k < n_valid) {
            const OrdT u = u_fast[k];
            gt_mask |= (u > thresh_ord) ? (1u << k) : 0u;
            eq_mask |= (u == thresh_ord) ? (1u << k) : 0u;
          }
        }
      }
      const uint tg = metal::popcount(gt_mask);
      const uint te = metal::popcount(eq_mask);
      const uint2 scan = tnx_qsa_scan_packed(tg, te, lane, sg, NSIMD, sgs[0]);
      uint gb = scan.x & 0xffffu;
      uint eb = scan.x >> 16;
      const uint tot_gt = scan.y & 0xffffu;
      uint sel_mask = gt_mask | ((eb < need_eq) ? eq_mask : 0u);
      while (sel_mask != 0u) {
        const uint k = metal::ctz(sel_mask);
        sel_mask &= (sel_mask - 1u);
        const uint bit = 1u << k;
        if ((gt_mask & bit) != 0u) {
          const uint pos = gb + metal::min(eb, need_eq);
          if (pos < KTOP) outp[pos] = int(base_t + k);
          gb += 1u;
        } else {
          if (eb < need_eq) {
            const uint pos = gb + eb;
            if (pos < KTOP) outp[pos] = int(base_t + k);
          }
          eb += 1u;
        }
      }
      (void)tot_gt;
    }
  } else {
    const uint my_bank_g = 0u;
    for (uint lv = 0u; lv < NLEV; ++lv) {
      const uint width = (DIGITS == 8u) ? 8u : (IS_HALF ? ((lv == 0u) ? 11u : 5u) : ((lv == 2u) ? 10u : 11u));
      const uint nbins = 1u << width;
      const uint shift = 32u - fixed - width;
      const uint hi_b = (fixed == 0u) ? 31u : (32u - fixed);
      const uint sh_b = lv & 1u;
      const uint h_base_g = 0u;

      const uint clr_n = NBANKS * nbins;
      for (uint b = tid; b < clr_n; b += TGN) metal::atomic_store_explicit(&hist[b], 0u, metal::memory_order_relaxed);
      if (tid == 0u) { sh[sh_b][0] = 0u; sh[sh_b][1] = 0u; sh[sh_b][2] = 0u; }
      threadgroup_barrier(metal::mem_flags::mem_threadgroup);

      uint last_d = 0xFFFFFFFFu;
      uint run = 0u;
      for (uint base = 0u; base < vb; base += TGN * 4u) {
        const uint i0 = base + tid * 4u;
        uint u_arr[4] = {0u, 0u, 0u, 0u};
        uint ok_arr[4] = {0u, 0u, 0u, 0u};
        if (vec4_ok && i0 + 4u <= vb) {
          const vec<T, 4> v4 = *(const device vec<T, 4>*)(sc + i0);
          #pragma clang loop unroll(full)
          for (uint k = 0u; k < 4u; ++k) { u_arr[k] = tnx_qsa_ord_val<T>(v4[k]); ok_arr[k] = 1u; }
        } else {
          #pragma clang loop unroll(full)
          for (uint k = 0u; k < 4u; ++k) {
            if (i0 + k < vb) { u_arr[k] = tnx_qsa_ord_val<T>(sc[i0 + k]); ok_arr[k] = 1u; }
          }
        }
        #pragma clang loop unroll(full)
        for (uint k = 0u; k < 4u; ++k) {
          if (ok_arr[k] != 0u) {
            const uint u = u_arr[k];
            if (!(fixed != 0u && (u >> hi_b) != pref)) {
              const uint d_bin = (u >> shift) & (nbins - 1u);
              if (d_bin == last_d) {
                run += 1u;
              } else {
                if (run != 0u) metal::atomic_fetch_add_explicit(&hist[h_base_g + my_bank_g + last_d], run, metal::memory_order_relaxed);
                last_d = d_bin;
                run = 1u;
              }
            }
          }
        }
      }
      {
        const uint b0 = metal::simd_shuffle(last_d, 0);
        if (metal::simd_all(run != 0u && last_d == b0)) {
          const uint sg_sum = metal::simd_sum(run);
          if (lane == 0u) metal::atomic_fetch_add_explicit(&hist[h_base_g + my_bank_g + b0], sg_sum, metal::memory_order_relaxed);
        } else if (run != 0u) {
          metal::atomic_fetch_add_explicit(&hist[h_base_g + my_bank_g + last_d], run, metal::memory_order_relaxed);
        }
      }
      threadgroup_barrier(metal::mem_flags::mem_threadgroup);

      if (sg == 0u) {
        const uint chunk = nbins / SIMDW;
        const uint base_b = nbins - (lane + 1u) * chunk;
        uint tot = 0u;
        for (uint j = 0u; j < chunk; ++j) {
          uint c_b = 0u;
          for (uint bk = 0u; bk < NBANKS; ++bk) c_b += metal::atomic_load_explicit(&hist[h_base_g + bk * BINS + base_b + j], metal::memory_order_relaxed);
          tot += c_b;
        }
        const uint pre = metal::simd_prefix_exclusive_sum(tot);
        if (pre < need && need <= pre + tot) {
          uint acc = pre;
          for (uint jj = chunk; jj > 0u; --jj) {
            const uint bidx = base_b + jj - 1u;
            uint c_bin = 0u;
            for (uint bk = 0u; bk < NBANKS; ++bk) c_bin += metal::atomic_load_explicit(&hist[h_base_g + bk * BINS + bidx], metal::memory_order_relaxed);
            if (acc + c_bin >= need) { sh[sh_b][0] = bidx; sh[sh_b][1] = acc; sh[sh_b][2] = c_bin; break; }
            acc += c_bin;
          }
        }
      }
      threadgroup_barrier(metal::mem_flags::mem_threadgroup);
      const uint d_sel = sh[sh_b][0];
      const uint above_w = sh[sh_b][1];
      const uint cnt_d = sh[sh_b][2];

      need = need - above_w;
      pref = (pref << width) | d_sel;
      fixed += width;
      if (cnt_d == need || fixed >= MAX_BITS) {
        T_thresh = (fixed >= 32u) ? pref : (pref << (32u - fixed));
        need_eq = need;
        break;
      }
    }

    uint run_gt = 0u;
    uint run_eq = 0u;
    uint iter_s = 0u;
    for (uint base = 0u; base < vb; base += TGN * 4u, ++iter_s) {
      const uint buf = iter_s & 1u;
      const uint i0 = base + tid * 4u;
      uint gtf[4] = {0u, 0u, 0u, 0u};
      uint eq_f[4] = {0u, 0u, 0u, 0u};
      int out_idx_arr[4] = {SENTINEL, SENTINEL, SENTINEL, SENTINEL};
      uint tg = 0u;
      uint te = 0u;
      if (vec4_ok && i0 + 4u <= vb) {
        const vec<T, 4> v4 = *(const device vec<T, 4>*)(sc + i0);
        #pragma clang loop unroll(full)
        for (uint k = 0u; k < 4u; ++k) {
          const uint u = tnx_qsa_ord_val<T>(v4[k]);
          out_idx_arr[k] = int(i0 + k);
          const uint g = (u > T_thresh) ? 1u : 0u;
          const uint e = (u == T_thresh) ? 1u : 0u;
          gtf[k] = g;
          eq_f[k] = e;
          tg += g;
          te += e;
        }
      } else {
        #pragma clang loop unroll(full)
        for (uint k = 0u; k < 4u; ++k) {
          if (i0 + k < vb) {
            const uint u = tnx_qsa_ord_val<T>(sc[i0 + k]);
            out_idx_arr[k] = int(i0 + k);
            const uint g = (u > T_thresh) ? 1u : 0u;
            const uint e = (u == T_thresh) ? 1u : 0u;
            gtf[k] = g;
            eq_f[k] = e;
            tg += g;
            te += e;
          }
        }
      }
      const uint2 scan = tnx_qsa_scan_packed(tg, te, lane, sg, NSIMD, sgs[buf]);
      uint gb = run_gt + (scan.x & 0xffffu);
      uint eb = run_eq + (scan.x >> 16);
      const uint tot_g = scan.y & 0xffffu;
      const uint tot_e = scan.y >> 16;
      #pragma clang loop unroll(full)
      for (uint k = 0u; k < 4u; ++k) {
        if (gtf[k] != 0u) {
          const uint pos = gb + metal::min(eb, need_eq);
          if (pos < KTOP) outp[pos] = out_idx_arr[k];
          gb += 1u;
        } else if (eq_f[k] != 0u) {
          if (eb < need_eq) {
            const uint pos = gb + eb;
            if (pos < KTOP) outp[pos] = out_idx_arr[k];
          }
          eb += 1u;
        }
      }
      run_gt += tot_g;
      run_eq += tot_e;
      if (run_gt + metal::min(run_eq, need_eq) >= KTOP) break;
    }
  }
}

// ── 2. `v1_qsa_score_i8_nsg4_m3_f16` ─────────────────────────────────────────
// QSA_KERNEL == 12, NSGVAL = 4, K12_MODE = 3 (K12_DB = false), OUT_T = half.
// Grid: (nsh, ceilDiv(rows, 64), 1), TG: (128, 1, 1).

struct V1QsaScoreI8Params {
  uint q_tot_rows;
  uint q_row_off;
  uint nb;
  uint rows;
  int causal_off;
  int causal_ratio;
  uint nsh;
};

kernel void v1_qsa_score_i8_nsg4_m3_f16(
    const device int8_t* Q_Q [[buffer(0)]],
    const device float* Q_S [[buffer(1)]],
    const device int8_t* POOL_Q [[buffer(2)]],
    const device float* POOL_S [[buffer(3)]],
    device half* OUT [[buffer(4)]],
    constant V1QsaScoreI8Params& p [[buffer(5)]],
    uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]],
    uint3 threadgroups_per_grid [[threadgroups_per_grid]],
    uint3 thread_position_in_threadgroup [[thread_position_in_threadgroup]]
) {
  using OUT_T = half;
  constexpr uint NSG = 4u;
  constexpr uint TGN = NSG * 32u;
  constexpr uint PREF_N = 256u / TGN;
  constexpr bool K12_DB = false; // K12_MODE == 3 != 2
  constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
      16, 32, 128, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
  mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;
  threadgroup int8_t tile[1][32 * 128];
  threadgroup float ps_tile[1][32];

  const uint q_tot_rows = p.q_tot_rows;
  const uint q_row_off = p.q_row_off;
  const uint nb = p.nb;
  const uint rows = p.rows;
  const uint tid = thread_position_in_threadgroup.x;
  const uint sg = tid / 32u;
  const uint lane = tid % 32u;
  const uint rg = threadgroup_position_in_grid.y;
  const uint gsh = threadgroup_position_in_grid.x;
  const uint NSH = (p.nsh != 0u) ? p.nsh : uint(threadgroups_per_grid.x);
  const uint nslab = (nb + 31u) / 32u;
  const uint tg_qrow0 = rg * (NSG * 16u);
  const uint qrow0 = tg_qrow0 + sg * 16u;
  const long causal_off = long(p.causal_off);
  const long causal_ratio = long(p.causal_ratio);
  const long tg_causal_lim = causal_off + long(tg_qrow0 + NSG * 16u);
  const long sg_causal_lim = causal_off + long(qrow0 + 16u);

  const short qid = lane >> 2;
  const short fm = (qid & 4) | ((lane >> 1) & 3);
  const short fn = ((qid & 2) | (lane & 1)) * 4;
  const uint qr0 = qrow0 + uint(fm);
  const uint qr1 = qrow0 + uint(fm + 8);

  float qs[4][2];
  #pragma clang loop unroll(full)
  for (short h = 0; h < 4; ++h) {
    qs[h][0] = (qr0 < rows) ? Q_S[size_t(h) * q_tot_rows + (q_row_off + qr0)] : 0.0f;
    qs[h][1] = (qr1 < rows) ? Q_S[size_t(h) * q_tot_rows + (q_row_off + qr1)] : 0.0f;
  }

  tensor<threadgroup int8_t, extents<int, 128, 32>, tensor_inline> Pt0(
      tile[0], extents<int, 128, 32>(), array<int, 2>({1, 128}));
  auto p_sl0 = Pt0.template slice<128, 32>(0, 0);

  auto qA = op.template get_left_input_cooperative_tensor<int8_t, int8_t, int32_t>();
  auto ct_c = op.template get_destination_cooperative_tensor<
      metal::remove_addrspace_t<decltype(qA)>, decltype(p_sl0), int32_t>();
  constexpr short SC = 16;
  const int rem_r = (qrow0 < rows) ? int(rows - qrow0) : 0;

  uint4 pool_pref[PREF_N];
  float ps_pref = 0.0f;
  if (gsh < nslab) {
    const uint n0_init = gsh * 32u;
    if (!(causal_ratio > 0L && long(n0_init) * causal_ratio >= tg_causal_lim)) {
      #pragma clang loop unroll(full)
      for (uint k = 0u; k < PREF_N; ++k) {
        const uint idx = tid + k * TGN;
        const uint n_idx = idx >> 3;
        const uint k_off = (idx & 7u) * 16u;
        pool_pref[k] = ((n0_init + n_idx) < nb)
            ? *(const device uint4*)(POOL_Q + size_t(n0_init + n_idx) * 128ul + k_off)
            : uint4(0);
      }
      if constexpr (!K12_DB) {
        if (tid < 32u) {
          ps_pref = ((n0_init + tid) < nb) ? POOL_S[n0_init + tid] : 0.0f;
        }
      }
    }
  }

  uint iter_sl = 0u;
  for (uint sl = gsh; sl < nslab; sl += NSH, ++iter_sl) {
    const uint n0 = sl * 32u;
    if (causal_ratio > 0L && long(n0) * causal_ratio >= tg_causal_lim) break;

    const uint sb = 0u;
    if constexpr (!K12_DB) {
      if (sl != gsh) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    #pragma clang loop unroll(full)
    for (uint k = 0u; k < PREF_N; ++k) {
      const uint idx = tid + k * TGN;
      const uint n_idx = idx >> 3;
      const uint k_off = (idx & 7u) * 16u;
      *(threadgroup uint4*)(tile[sb] + n_idx * 128u + k_off) = pool_pref[k];
    }
    if constexpr (!K12_DB) {
      if (tid < 32u) {
        ps_tile[0][tid] = ps_pref;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint next_sl = sl + NSH;
    if (next_sl < nslab) {
      const uint next_n0 = next_sl * 32u;
      if (!(causal_ratio > 0L && long(next_n0) * causal_ratio >= tg_causal_lim)) {
        #pragma clang loop unroll(full)
        for (uint k = 0u; k < PREF_N; ++k) {
          const uint idx = tid + k * TGN;
          const uint n_idx = idx >> 3;
          const uint k_off = (idx & 7u) * 16u;
          pool_pref[k] = ((next_n0 + n_idx) < nb)
              ? *(const device uint4*)(POOL_Q + size_t(next_n0 + n_idx) * 128ul + k_off)
              : uint4(0);
        }
        if constexpr (!K12_DB) {
          if (tid < 32u) {
            ps_pref = ((next_n0 + tid) < nb) ? POOL_S[next_n0 + tid] : 0.0f;
          }
        }
      }
    }

    if (qrow0 >= rows) continue;
    if (causal_ratio > 0L && long(n0) * causal_ratio >= sg_causal_lim) continue;

    float acc[SC];
    #pragma clang loop unroll(full)
    for (short e = 0; e < SC; ++e) acc[e] = 0.0f;

    const uint c0_loc = uint(fn);
    const uint c1_loc = c0_loc + 16u;
    const uint c0 = n0 + c0_loc;
    const uint c1 = n0 + c1_loc;
    float ps0[4], ps1[4];
    #pragma clang loop unroll(full)
    for (short j = 0; j < 4; ++j) {
      ps0[j] = ps_tile[0][c0_loc + uint(j)];
      ps1[j] = ps_tile[0][c1_loc + uint(j)];
    }

    #pragma clang loop unroll(full)
    for (short h = 0; h < 4; ++h) {
      tensor<device int8_t, dextents<int, 2>, tensor_inline> Qt(
          (device int8_t*)Q_Q + (size_t(h) * q_tot_rows + (q_row_off + qrow0)) * 128ul, dextents<int, 2>(128, rem_r));
      auto q_sl = Qt.template slice<128, 16>(0, 0);
      qA.load(q_sl);
      op.run(qA, p_sl0, ct_c);
      const float qsh0 = qs[h][0];
      const float qsh1 = qs[h][1];
      #pragma clang loop unroll(full)
      for (short j = 0; j < 4; ++j) {
        acc[j] = metal::fma(float(metal::max(ct_c[j], 0)), qsh0 * ps0[j], acc[j]);
        acc[4 + j] = metal::fma(float(metal::max(ct_c[4 + j], 0)), qsh1 * ps0[j], acc[4 + j]);
        acc[8 + j] = metal::fma(float(metal::max(ct_c[8 + j], 0)), qsh0 * ps1[j], acc[8 + j]);
        acc[12 + j] = metal::fma(float(metal::max(ct_c[12 + j], 0)), qsh1 * ps1[j], acc[12 + j]);
      }
    }

    const bool out_vec = (n0 + 32u <= nb) && ((nb & 3u) == 0u) &&
        ((reinterpret_cast<ulong>(OUT) & (sizeof(vec<OUT_T, 4>) - 1ul)) == 0ul);
    #pragma clang loop unroll(full)
    for (short i = 0; i < 2; ++i) {
      const uint qr = (i == 0) ? qr0 : qr1;
      if (qr < rows) {
        if (out_vec) {
          *(device vec<OUT_T, 4>*)(OUT + ulong(qr) * ulong(nb) + c0) = vec<OUT_T, 4>(
              OUT_T(acc[i * 4]), OUT_T(acc[i * 4 + 1]), OUT_T(acc[i * 4 + 2]), OUT_T(acc[i * 4 + 3]));
          *(device vec<OUT_T, 4>*)(OUT + ulong(qr) * ulong(nb) + c1) = vec<OUT_T, 4>(
              OUT_T(acc[8 + i * 4]), OUT_T(acc[8 + i * 4 + 1]), OUT_T(acc[8 + i * 4 + 2]), OUT_T(acc[8 + i * 4 + 3]));
        } else {
          #pragma clang loop unroll(full)
          for (short j = 0; j < 4; ++j) {
            if (c0 + uint(j) < nb) OUT[ulong(qr) * ulong(nb) + c0 + uint(j)] = OUT_T(acc[i * 4 + j]);
            if (c1 + uint(j) < nb) OUT[ulong(qr) * ulong(nb) + c1 + uint(j)] = OUT_T(acc[8 + i * 4 + j]);
          }
        }
      }
    }
  }
}

// ── 3. `v1_qsa_decode_parts_gqa8_ch32` ───────────────────────────────────────
// QSA_KERNEL == 7, T = bfloat, GQA = 8, CH = 32, RATIO_DIV_CH = 1.
// Grid: (ns, hkv, 1), TG: (256, 1, 1).

struct V1QsaDecodePartsParams {
  uint ratio;
  uint k_len;
  uint kb;
  float scale;
  uint ns;
  uint q_s1;
  uint q_s3;
  uint k_s1;
  uint k_s2;
  uint k_s3;
  uint v_s1;
  uint v_s2;
  uint v_s3;
  uint bl_s2;
};

kernel void v1_qsa_decode_parts_gqa8_ch32(
    const device bfloat* q [[buffer(0)]],
    const device bfloat* k [[buffer(1)]],
    const device bfloat* v [[buffer(2)]],
    const device int* blocks [[buffer(3)]],
    device float* pacc [[buffer(4)]],
    device float* pml [[buffer(5)]],
    constant V1QsaDecodePartsParams& p [[buffer(6)]],
    uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]],
    uint thread_index_in_simdgroup [[thread_index_in_simdgroup]],
    uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]]
) {
  using T = bfloat;
  constexpr int GQA = 8;
  constexpr int CH = 32;
  constexpr int RATIO_DIV_CH = 1;

  const int ratio_v = int(p.ratio);
  const int kL = int(p.k_len);
  const int KB = int(p.kb);
  const float scale_log2e = p.scale * 1.44269504088896340736f;
  const int NS = int(p.ns);

  const int split = int(threadgroup_position_in_grid.x);
  const int hk = int(threadgroup_position_in_grid.y);
  const ushort lane = ushort(thread_index_in_simdgroup);
  const int head = hk * GQA + int(simdgroup_index_in_threadgroup);

  const long q_s1 = long(p.q_s1);
  const long q_s3 = long(p.q_s3);
  const long k_s1 = long(p.k_s1);
  const long k_s2 = long(p.k_s2);
  const long k_s3 = long(p.k_s3);
  const long v_s1 = long(p.v_s1);
  const long v_s2 = long(p.v_s2);
  const long v_s3 = long(p.v_s3);
  const long bl_s2 = long(p.bl_s2);

  int lo_b = 0;
  int hi_b = KB;
  while (lo_b < hi_b) {
    const int mid_b = (lo_b + hi_b) >> 1;
    if (blocks[long(mid_b) * bl_s2] != 0x7fffffff) {
      lo_b = mid_b + 1;
    } else {
      hi_b = mid_b;
    }
  }
  const int nsel = lo_b;
  const int complete = (kL > 0) ? (kL / ratio_v) : 0;
  const int sel_len = nsel * ratio_v;
  const int tail_start = complete * ratio_v;
  const int L = sel_len + (kL - tail_start);
  const int j_lo = split * CH;
  const int j_hi = metal::min(j_lo + CH, L);

  const long q_base = long(head) * q_s1;
  const long k_base = long(hk) * k_s1;
  const long v_base = long(hk) * v_s1;
  const bool q_vec = (reinterpret_cast<ulong>(q) & 15ul) == 0ul && q_s3 == 1l && (q_s1 & 7l) == 0l;
  const bool k_vec = (reinterpret_cast<ulong>(k) & 15ul) == 0ul && k_s3 == 1l && (k_s1 & 7l) == 0l && (k_s2 & 7l) == 0l;
  const bool v_vec = (reinterpret_cast<ulong>(v) & 15ul) == 0ul && v_s3 == 1l && (v_s1 & 7l) == 0l && (v_s2 & 7l) == 0l;

  float qf[8];
  if (q_vec) {
    tnx_unpack8_f32(*((const device uint4*)(q + q_base) + lane), qf);
  } else {
    #pragma clang loop unroll(full)
    for (int d = 0; d < 8; ++d) qf[d] = float(q[q_base + long(lane * 8 + d) * q_s3]);
  }
  #pragma clang loop unroll(full)
  for (int d = 0; d < 8; ++d) qf[d] *= scale_log2e;

  float m_acc = -3.0e38f;
  float l_acc = 0.0f;
  float acc[8];
  #pragma clang loop unroll(full)
  for (int d = 0; d < 8; ++d) acc[d] = 0.0f;

  if (j_lo < j_hi) {
    int bp[CH];
    if (RATIO_DIV_CH != 0 && (j_lo % ratio_v) == 0) {
      const int nbp = CH / ratio_v;
      for (int i = 0; i < nbp; ++i) {
        const int b = j_lo / ratio_v + i;
        bp[i] = (b * ratio_v < sel_len) ? blocks[long(b) * bl_s2] * ratio_v : 0;
      }
    }

    for (int bi = 0; bi < CH / 8; ++bi) {
      const int jb = j_lo + bi * 8;
      if (jb >= j_hi) break;
      uint4 kr[8], vr[8];
      bool tok_ok[8];
      #pragma clang loop unroll(full)
      for (int i = 0; i < 8; ++i) {
        const int jj = bi * 8 + i;
        const int j = j_lo + jj;
        if (j < j_hi) {
          int pos_raw = 0;
          if (j < sel_len) {
            if (RATIO_DIV_CH != 0 && (j_lo % ratio_v) == 0) {
              pos_raw = bp[jj / ratio_v] + (jj % ratio_v);
            } else {
              const int b = j / ratio_v;
              pos_raw = blocks[long(b) * bl_s2] * ratio_v + (j - b * ratio_v);
            }
          } else {
            pos_raw = tail_start + (j - sel_len);
          }
          tok_ok[i] = (pos_raw >= 0 && pos_raw < kL);
          const int pos = (kL > 0) ? metal::clamp(pos_raw, 0, kL - 1) : 0;
          if (k_vec) {
            kr[i] = *((const device uint4*)(k + k_base + long(pos) * k_s2) + lane);
          } else {
            T ke[8];
            const long rb_k = k_base + long(pos) * k_s2;
            #pragma clang loop unroll(full)
            for (int d = 0; d < 8; ++d) ke[d] = T(k[rb_k + long(lane * 8 + d) * k_s3]);
            kr[i] = tnx_pack8_elem(ke);
          }
          if (v_vec) {
            vr[i] = *((const device uint4*)(v + v_base + long(pos) * v_s2) + lane);
          } else {
            T ve[8];
            const long rb_v = v_base + long(pos) * v_s2;
            #pragma clang loop unroll(full)
            for (int d = 0; d < 8; ++d) ve[d] = T(v[rb_v + long(lane * 8 + d) * v_s3]);
            vr[i] = tnx_pack8_elem(ve);
          }
        } else {
          tok_ok[i] = false;
          kr[i] = uint4(0);
          vr[i] = uint4(0);
        }
      }

      float part[8];
      #pragma clang loop unroll(full)
      for (int i = 0; i < 8; ++i) {
        float kf[8];
        tnx_unpack8_f32(kr[i], kf);
        float a0 = qf[0] * kf[0], a1 = qf[1] * kf[1];
        a0 = fma(qf[2], kf[2], a0); a1 = fma(qf[3], kf[3], a1);
        a0 = fma(qf[4], kf[4], a0); a1 = fma(qf[5], kf[5], a1);
        a0 = fma(qf[6], kf[6], a0); a1 = fma(qf[7], kf[7], a1);
        part[i] = a0 + a1;
      }
      const float total = tnx_reduce8(part, lane);
      const bool lane_valid = tok_ok[lane >> 2] && (jb + int(lane >> 2) < j_hi);
      const float y = lane_valid ? total : -INFINITY;
      float bm = metal::max(y, simd_shuffle_xor(y, 4));
      bm = metal::max(bm, simd_shuffle_xor(bm, 8));
      bm = metal::max(bm, simd_shuffle_xor(bm, 16));
      const float m_new = metal::max(m_acc, bm);
      const float factor = (m_acc == -3.0e38f) ? 0.0f : metal::exp2(m_acc - m_new);
      const float p_wt = (m_new == -INFINITY) ? 0.0f : metal::exp2(y - m_new);
      float lb = p_wt + simd_shuffle_xor(p_wt, 4);
      lb += simd_shuffle_xor(lb, 8);
      lb += simd_shuffle_xor(lb, 16);
      l_acc = l_acc * factor + lb;
      m_acc = m_new;
      #pragma clang loop unroll(full)
      for (int d = 0; d < 8; ++d) acc[d] *= factor;
      #pragma clang loop unroll(full)
      for (int i = 0; i < 8; ++i) {
        float vf[8];
        tnx_unpack8_f32(vr[i], vf);
        const float pi = simd_shuffle(p_wt, ushort(4 * i));
        #pragma clang loop unroll(full)
        for (int d = 0; d < 8; ++d) acc[d] = fma(pi, vf[d], acc[d]);
      }
    }
  }

  const long row_out = long(head) * NS + split;
  device float* pa = pacc + row_out * 256 + lane * 8;
  *((device float4*)pa) = float4(acc[0], acc[1], acc[2], acc[3]);
  *((device float4*)(pa + 4)) = float4(acc[4], acc[5], acc[6], acc[7]);
  if (lane == 0) {
    pml[row_out * 2] = (l_acc > 0.0f) ? m_acc : -INFINITY;
    pml[row_out * 2 + 1] = l_acc;
  }
}

// ── 4. `v1_qsa_decode_merge_ns65` ────────────────────────────────────────────
// QSA_KERNEL == 8, T = bfloat, NS = 65.
// Grid: (hq, 1, 1), TG: (256, 1, 1).

kernel void v1_qsa_decode_merge_ns65(
    const device float* pacc [[buffer(0)]],
    const device float* pml [[buffer(1)]],
    device bfloat* out [[buffer(2)]],
    uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]],
    uint3 thread_position_in_threadgroup [[thread_position_in_threadgroup]],
    uint thread_index_in_simdgroup [[thread_index_in_simdgroup]],
    uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]]
) {
  using T = bfloat;
  constexpr int NS = 65;

  const int head = int(threadgroup_position_in_grid.x);
  const int d = int(thread_position_in_threadgroup.x);
  const ushort lane = ushort(thread_index_in_simdgroup);
  threadgroup float wts[NS];
  threadgroup float zsum[1];
  if (simdgroup_index_in_threadgroup == 0) {
    constexpr int SLOTS = (NS + 31) / 32;
    float ms[SLOTS], ls[SLOTS];
    float M = -3.0e38f;
    #pragma clang loop unroll(full)
    for (int s_i = 0; s_i < SLOTS; ++s_i) {
      const int j = lane + s_i * 32;
      const long r_i = long(head) * NS + j;
      ms[s_i] = (j < NS) ? pml[r_i * 2] : -3.0e38f;
      ls[s_i] = (j < NS) ? pml[r_i * 2 + 1] : 0.0f;
      if (ls[s_i] > 0.0f) M = metal::max(M, ms[s_i]);
    }
    M = simd_max(M);
    float Z = 0.0f;
    #pragma clang loop unroll(full)
    for (int s_i = 0; s_i < SLOTS; ++s_i) {
      const int j = lane + s_i * 32;
      const float w = (ls[s_i] > 0.0f) ? metal::exp2(ms[s_i] - M) : 0.0f;
      if (j < NS) wts[j] = w;
      Z += w * ls[s_i];
    }
    Z = simd_sum(Z);
    if (lane == 0) zsum[0] = Z;
  }
  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
  const device float* pa = pacc + long(head) * NS * 256 + d;
  float a[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  #pragma clang loop unroll(full)
  for (int j = 0; j < NS; ++j) a[j & 3] = fma(wts[j], pa[long(j) * 256], a[j & 3]);
  const float denom = zsum[0];
  out[long(head) * 256 + d] = (denom > 0.0f) ? T(((a[0] + a[1]) + (a[2] + a[3])) / denom) : T(0.0f);
}

// ── 5. `v1_qsa_tree_dec_solo_multiq_w4_ns40` ─────────────────────────────────
// QSA_KERNEL == 37, QSA_TREE_BATCH_NO_STRIDES = 0, QSA_TREE_BATCH_SOLO = 1,
// K37_ALLOW_W8 = 1, K37_FAST_MODE = 0, T = bfloat, GQA = 8, NS = 40, MAX_W = 4.
// Grid: (40, hkv, 1), TG: (256, 1, 1).

struct V1QsaTreeDecSoloMultiQParams {
  uint q_st1;
  uint q_st2;
  uint q_st3;
  uint nk_st1;
  uint nk_st2;
  uint nk_st3;
  uint nv_st1;
  uint nv_st2;
  uint nv_st3;
  uint hk_st1;
  uint hk_st2;
  uint hk_st3;
  uint hv_st1;
  uint hv_st2;
  uint hv_st3;
};

template <int K37_MAX_W>
kernel void v1_qsa_tree_dec_solo_multiq_ns40_t(
    const device bfloat* qb [[buffer(0)]],
    const device bfloat* nkb [[buffer(1)]],
    const device bfloat* nvb [[buffer(2)]],
    const device int* blkb [[buffer(3)]],
    const device uint* ancb [[buffer(4)]],
    const device int* metab [[buffer(5)]],
    const device bfloat* hk0 [[buffer(6)]],
    const device bfloat* hv0 [[buffer(7)]],
    device float* pacc [[buffer(8)]],
    device float* pml [[buffer(9)]],
    constant V1QsaTreeDecSoloMultiQParams& p [[buffer(10)]],
    uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]],
    uint thread_index_in_threadgroup [[thread_index_in_threadgroup]],
    uint thread_index_in_simdgroup [[thread_index_in_simdgroup]],
    uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]]
) {
  using T = bfloat;
  constexpr int GQA = 8;
  constexpr int NS = 40;
  constexpr int B_CAP_TREE = 1;
  constexpr int META_LANE_STRIDE = 12;
  constexpr uint K37_WMASK_BITS = (K37_MAX_W <= 5) ? 5u : 8u;
  constexpr uint K37_WMASK_MASK = (1u << K37_WMASK_BITS) - 1u;
  constexpr int K37_MAX_KB = 512;
  constexpr int K37_SLICE_CAP = 640;

  const int hk_id = int(threadgroup_position_in_grid.y);
  const int b_id = int(threadgroup_position_in_grid.z);
  const int split = int(threadgroup_position_in_grid.x);
  const ushort lane = ushort(thread_index_in_simdgroup);
  const int sgid = int(simdgroup_index_in_threadgroup);
  const int tix = int(thread_index_in_threadgroup);
  const int head = hk_id * GQA + sgid;

  const int RATIO = metab[0];
  const float scale_log2e = as_type<float>(metab[1]) * 1.44269504088896340736f;
  const int M_chunk = metab[2];
  const long bl_s2 = long(metab[3]);
  const int n_act = metab[4];
  const int chunk_row0 = metab[5];
  const long M_tot_l = long(metab[6]);
  (void)M_tot_l;
  if (b_id < 0 || b_id >= n_act || b_id >= B_CAP_TREE) return;

  const int m_off = 8 + b_id * META_LANE_STRIDE;
  const int row_off = metab[m_off + 0];
  const int qL = metab[m_off + 1];
  const int p0 = metab[m_off + 2];
  const int nb_blk_limit = metab[m_off + 3];
  const int nk_len = metab[m_off + 8];
  const int tree_mode = metab[m_off + 9];
  const int KB = metab[m_off + 10];
  if (qL < 1 || qL > K37_MAX_W) return;

  const long q_st1 = long(p.q_st1);
  const long q_st2 = long(p.q_st2);
  const long q_st3 = long(p.q_st3);
  const long nk_st1 = long(p.nk_st1);
  const long nk_st2 = long(p.nk_st2);
  const long nk_st3 = long(p.nk_st3);
  const long nv_st1 = long(p.nv_st1);
  const long nv_st2 = long(p.nv_st2);
  const long nv_st3 = long(p.nv_st3);

  const device T* hk_ptr = hk0;
  const device T* hv_ptr = hv0;
  const long hk_st1 = long(p.hk_st1), hk_st2 = long(p.hk_st2), hk_st3 = long(p.hk_st3);
  const long hv_st1 = long(p.hv_st1), hv_st2 = long(p.hv_st2), hv_st3 = long(p.hv_st3);

  struct K37Smem {
    union {
      int b_sm[K37_MAX_W][K37_MAX_KB];
      struct {
        uint4 k_tg[8][32];
        uint4 v_tg[8][32];
      } kv;
    };
    uint slice_uni[K37_SLICE_CAP];
    int sg_tot[K37_MAX_W][8];
    uint diff_sg[8];
    int nsel_h[K37_MAX_W];
    int nsel_tot[K37_MAX_W];
    int anc_pos[K37_MAX_W][16];
    int n_anc[K37_MAX_W];
    uchar part2_mask[16];
    uchar tok_wmask[8];
  };
  static_assert(sizeof(K37Smem) <= 32768u, "K37Smem budget exceeded");
  threadgroup uint4 k37_sm_raw[(sizeof(K37Smem) + 15u) / 16u];
  threadgroup auto& sm = *(threadgroup K37Smem*)k37_sm_raw;

  const int hist_complete = (p0 > 0) ? (p0 / RATIO) : 0;
  const int tail_start_h = hist_complete * RATIO;
  const int n_htail = (p0 > tail_start_h) ? (p0 - tail_start_h) : 0;
  const int kL_tot = p0 + nk_len;

  // Step 1: per-query nsel_tot, nsel_h (< hist_complete), and tree ancestors.
  if (tix < qL) {
    const int w = tix;
    if (KB == 0) {
      sm.nsel_tot[w] = 0;
      sm.nsel_h[w] = hist_complete;
    } else {
      const long bl_off_w = long(row_off + w) * bl_s2;
      int lo_b = 0;
      int hi_b = KB;
      while (lo_b < hi_b) {
        const int mid_b = (lo_b + hi_b) >> 1;
        if (blkb[bl_off_w + long(mid_b)] != 0x7fffffff) {
          lo_b = mid_b + 1;
        } else {
          hi_b = mid_b;
        }
      }
      const int nt = lo_b;
      sm.nsel_tot[w] = nt;
      int lo_h = 0;
      int hi_h = nt;
      while (lo_h < hi_h) {
        const int mid_h = (lo_h + hi_h) >> 1;
        if (blkb[bl_off_w + long(mid_h)] < hist_complete) {
          lo_h = mid_h + 1;
        } else {
          hi_h = mid_h;
        }
      }
      sm.nsel_h[w] = lo_h;
    }
    if (tree_mode != 0) {
      const uint msk = ancb[row_off + w];
      int na = 0;
      const int lim = metal::min(nk_len, 16);
      for (int u = 0; u < lim; ++u) {
        if ((msk >> u) & 1u) sm.anc_pos[w][na++] = p0 + u;
      }
      sm.n_anc[w] = na;
    } else {
      sm.n_anc[w] = 0;
    }
  }
  if (tix < 16) sm.part2_mask[tix] = 0u;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Step 2: cooperatively cache sorted history block lists into SMEM + check identical fast path.
  const int n0 = sm.nsel_h[0];
  if (KB == 0) {
    if (lane == 0u) sm.diff_sg[sgid] = 0u;
    if (split == NS - 1 && tix == 0) {
      for (int w = 0; w < qL; ++w) {
        const uchar wbit = uchar(1u << w);
        for (int rel = 0; rel < n_htail; ++rel) {
          if (rel < 16) sm.part2_mask[rel] |= wbit;
        }
        if (tree_mode != 0) {
          const int n_anc_w = sm.n_anc[w];
          for (int ai = 0; ai < n_anc_w; ++ai) {
            const int pos_raw = sm.anc_pos[w][ai];
            if (pos_raw >= p0 && pos_raw < kL_tot) {
              const int rel = pos_raw - tail_start_h;
              if (rel >= 0 && rel < 16) sm.part2_mask[rel] |= wbit;
            }
          }
        } else {
          const int tok_end_w = metal::min(p0 + w + 1, p0 + qL);
          for (int pos_raw = p0; pos_raw < tok_end_w; ++pos_raw) {
            const int rel = pos_raw - tail_start_h;
            if (rel >= 0 && rel < 16) sm.part2_mask[rel] |= wbit;
          }
        }
      }
    }
  } else {
    bool lens_eq = true;
    for (int w = 1; w < qL; ++w) {
      if (sm.nsel_h[w] != n0) lens_eq = false;
    }
    uint any_diff = lens_eq ? 0u : 1u;
    const long bl_off0 = long(row_off) * bl_s2;
    int v0_0 = 0;
    int v0_1 = 0;
    if (tix < n0 && tix < K37_MAX_KB) {
      v0_0 = blkb[bl_off0 + long(tix)];
      sm.b_sm[0][tix] = v0_0;
    }
    if (tix + 256 < n0 && tix + 256 < K37_MAX_KB) {
      v0_1 = blkb[bl_off0 + long(tix + 256)];
      sm.b_sm[0][tix + 256] = v0_1;
    }
    for (int w = 1; w < qL; ++w) {
      const int nw = sm.nsel_h[w];
      const long bl_off_w = long(row_off + w) * bl_s2;
      if (tix < nw && tix < K37_MAX_KB) {
        const int vw = blkb[bl_off_w + long(tix)];
        sm.b_sm[w][tix] = vw;
        if (lens_eq && vw != v0_0) any_diff = 1u;
      }
      if (tix + 256 < nw && tix + 256 < K37_MAX_KB) {
        const int vw = blkb[bl_off_w + long(tix + 256)];
        sm.b_sm[w][tix + 256] = vw;
        if (lens_eq && vw != v0_1) any_diff = 1u;
      }
    }
    const uint sg_diff = simd_any(any_diff != 0u) ? 1u : 0u;
    if (lane == 0u) sm.diff_sg[sgid] = sg_diff;

    if (split == NS - 1 && tix == 0) {
      for (int w = 0; w < qL; ++w) {
        const long bl_off_w = long(row_off + w) * bl_s2;
        const int nsel_w = sm.nsel_tot[w];
        const int nsel_hw = sm.nsel_h[w];
        const int sel_len_w = nsel_w * RATIO;
        if (tree_mode != 0) {
          const int n_anc_w = sm.n_anc[w];
          const int n_extra_node_w = (nb_blk_limit > 0) ? ((n_htail + n_anc_w) / RATIO) : 0;
          const int n_anc_tail_off_w = (n_extra_node_w > 0) ? (n_extra_node_w * RATIO - n_htail) : 0;
          const int n_htail_eff_w = (n_extra_node_w > 0) ? 0 : n_htail;
          const int n_anc_tail_w = (n_anc_w > n_anc_tail_off_w) ? (n_anc_w - n_anc_tail_off_w) : 0;
          const int L_w = sel_len_w + n_htail_eff_w + n_anc_tail_w;
          for (int vi = nsel_hw * RATIO; vi < L_w; ++vi) {
            int pos_raw = 0;
            bool ok_t = false;
            if (vi < sel_len_w) {
              const int b_i = vi / RATIO;
              const int r_in_b = vi - b_i * RATIO;
              const int b_id_val = blkb[bl_off_w + long(b_i)];
              if (nb_blk_limit > 0 && b_id_val >= hist_complete) {
                if (b_id_val < hist_complete + n_extra_node_w) {
                  const int slot = (b_id_val - hist_complete) * RATIO + r_in_b;
                  if (slot < n_htail) {
                    pos_raw = tail_start_h + slot;
                    ok_t = (pos_raw >= 0 && pos_raw < p0);
                  } else {
                    const int ai = slot - n_htail;
                    pos_raw = (ai < n_anc_w) ? sm.anc_pos[w][ai] : 0;
                    ok_t = (ai < n_anc_w && pos_raw >= p0 && pos_raw < kL_tot);
                  }
                } else {
                  ok_t = false;
                }
              } else {
                pos_raw = b_id_val * RATIO + r_in_b;
                ok_t = (pos_raw >= 0 && pos_raw < p0);
              }
            } else if (vi < sel_len_w + n_htail_eff_w) {
              pos_raw = tail_start_h + (vi - sel_len_w);
              ok_t = (pos_raw >= 0 && pos_raw < p0);
            } else {
              const int ai = n_anc_tail_off_w + (vi - sel_len_w - n_htail_eff_w);
              pos_raw = (ai < n_anc_w) ? sm.anc_pos[w][ai] : 0;
              ok_t = (ai < n_anc_w && pos_raw >= p0 && pos_raw < kL_tot);
            }
            if (ok_t) {
              const int rel = pos_raw - tail_start_h;
              if (rel >= 0 && rel < 16) sm.part2_mask[rel] |= uchar(1u << w);
            }
          }
        } else {
          const int p_w = p0 + w;
          const int complete_w = (p_w + 1 > 0) ? ((p_w + 1) / RATIO) : 0;
          const int tail_start_w = complete_w * RATIO;
          const int tok_end_w = metal::min(p_w + 1, p0 + qL);
          const int ntail_w = (tok_end_w > tail_start_w) ? (tok_end_w - tail_start_w) : 0;
          const int L_w = (tok_end_w > 0) ? (sel_len_w + ntail_w) : 0;
          for (int vi = nsel_hw * RATIO; vi < L_w; ++vi) {
            int pos_raw = 0;
            if (vi < sel_len_w) {
              const int b_i = vi / RATIO;
              pos_raw = blkb[bl_off_w + long(b_i)] * RATIO + (vi - b_i * RATIO);
            } else {
              pos_raw = tail_start_w + (vi - sel_len_w);
            }
            const bool ok_t = (pos_raw >= 0 && pos_raw < tok_end_w);
            if (ok_t) {
              const int rel = pos_raw - tail_start_h;
              if (rel >= 0 && rel < 16) sm.part2_mask[rel] |= uchar(1u << w);
            }
          }
        }
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  uint tot_diff = 0u;
  #pragma clang loop unroll(full)
  for (int s_i = 0; s_i < 8; ++s_i) tot_diff |= sm.diff_sg[s_i];

  // Step 3: construct this split's union slice sm.slice_uni[0..n_u-1].
  int n_u = 0;
  if (KB == 0) {
    const int U = hist_complete;
    const int u_lo = (U * split) / NS;
    const int u_hi = (U * (split + 1)) / NS;
    n_u = metal::min(u_hi - u_lo, K37_SLICE_CAP);
    const uint full_mask = (1u << qL) - 1u;
    for (int u = tix; u < n_u; u += 256) {
      sm.slice_uni[u] = (uint(u_lo + u) << K37_WMASK_BITS) | full_mask;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  } else if (tot_diff == 0u) {
    const int U = metal::min(n0, K37_MAX_KB);
    const int u_lo = (U * split) / NS;
    const int u_hi = (U * (split + 1)) / NS;
    n_u = metal::min(u_hi - u_lo, K37_SLICE_CAP);
    const uint full_mask = (1u << qL) - 1u;
    for (int u = tix; u < n_u; u += 256) {
      const int bx = sm.b_sm[0][u_lo + u];
      sm.slice_uni[u] = (bx >= 0) ? ((uint(bx) << K37_WMASK_BITS) | full_mask) : 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  } else {
    auto has_blk = [&](int w_tgt, int x) __attribute__((always_inline)) -> bool {
      int lo = 0;
      int hi = metal::min(sm.nsel_h[w_tgt], K37_MAX_KB);
      while (lo < hi) {
        const int mid = (lo + hi) >> 1;
        const int mv = sm.b_sm[w_tgt][mid];
        if (mv < x) lo = mid + 1;
        else hi = mid;
      }
      return (lo < metal::min(sm.nsel_h[w_tgt], K37_MAX_KB)) && (sm.b_sm[w_tgt][lo] == x);
    };

    uint my_pack[K37_MAX_W][2];
    int my_sg_off[K37_MAX_W];
    #pragma clang loop unroll(full)
    for (int w = 0; w < K37_MAX_W; ++w) {
      my_pack[w][0] = 0u;
      my_pack[w][1] = 0u;
      int cnt = 0;
      if (w < qL) {
        const int nw = metal::min(sm.nsel_h[w], K37_MAX_KB);
        #pragma clang loop unroll(full)
        for (int k = 0; k < 2; ++k) {
          const int idx = 2 * tix + k;
          if (idx < nw) {
            const int x = sm.b_sm[w][idx];
            if (x >= 0) {
              bool dup = false;
              for (int v = 0; v < w; ++v) {
                if (has_blk(v, x)) {
                  dup = true;
                  break;
                }
              }
              if (!dup) {
                uint msk = (1u << w);
                for (int v = w + 1; v < qL; ++v) {
                  if (has_blk(v, x)) msk |= (1u << v);
                }
                my_pack[w][k] = (uint(x) << K37_WMASK_BITS) | msk;
                cnt += 1;
              }
            }
          }
        }
      }
      my_sg_off[w] = simd_prefix_exclusive_sum(cnt);
      const int sg_s = simd_sum(cnt);
      if (lane == 0u) sm.sg_tot[w][sgid] = sg_s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int sg_base[K37_MAX_W];
    int run_u = 0;
    #pragma clang loop unroll(full)
    for (int w = 0; w < K37_MAX_W; ++w) {
      int pref_sg = 0;
      const int w_start = run_u;
      #pragma clang loop unroll(full)
      for (int s_i = 0; s_i < 8; ++s_i) {
        if (s_i < sgid) pref_sg += sm.sg_tot[w][s_i];
        run_u += sm.sg_tot[w][s_i];
      }
      sg_base[w] = w_start + pref_sg;
    }
    const int U = run_u;
    const int u_lo = (U * split) / NS;
    const int u_hi = (U * (split + 1)) / NS;
    n_u = metal::min(u_hi - u_lo, K37_SLICE_CAP);
    #pragma clang loop unroll(full)
    for (int w = 0; w < K37_MAX_W; ++w) {
      int pos = sg_base[w] + my_sg_off[w];
      #pragma clang loop unroll(full)
      for (int k = 0; k < 2; ++k) {
        if (my_pack[w][k] != 0u) {
          if (pos >= u_lo && pos < u_lo + n_u) {
            sm.slice_uni[pos - u_lo] = my_pack[w][k];
          }
          pos += 1;
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  // Phase 2: b_sm is dead; sm.kv (k_tg, v_tg) is now live.
  const long q_base0 = long(head) * q_st1 + long(row_off) * q_st2;
  const long hk_base = long(hk_id) * hk_st1;
  const long hv_base = long(hk_id) * hv_st1;
  const long nk_base = long(hk_id) * nk_st1;
  const long nv_base = long(hk_id) * nv_st1;
  const bool q_vec = (reinterpret_cast<ulong>(qb + q_base0) & 15ul) == 0ul && q_st3 == 1l && (q_st2 & 7l) == 0l;
  const bool hk_vec = (p0 > 0) && (reinterpret_cast<ulong>(hk_ptr + hk_base) & 15ul) == 0ul && hk_st3 == 1l && (hk_st2 & 7l) == 0l;
  const bool hv_vec = (p0 > 0) && (reinterpret_cast<ulong>(hv_ptr + hv_base) & 15ul) == 0ul && hv_st3 == 1l && (hv_st2 & 7l) == 0l;
  const bool nk_vec = (reinterpret_cast<ulong>(nkb + nk_base) & 15ul) == 0ul && nk_st3 == 1l && (nk_st2 & 7l) == 0l;
  const bool nv_vec = (reinterpret_cast<ulong>(nvb + nv_base) & 15ul) == 0ul && nv_st3 == 1l && (nv_st2 & 7l) == 0l;

  float m_acc[K37_MAX_W];
  float l_acc[K37_MAX_W];
  float acc[K37_MAX_W][8];
  #pragma clang loop unroll(full)
  for (int w = 0; w < K37_MAX_W; ++w) {
    m_acc[w] = -3.0e38f;
    l_acc[w] = 0.0f;
    #pragma clang loop unroll(full)
    for (int d = 0; d < 8; ++d) acc[w][d] = 0.0f;
  }

  const int n_tok1 = n_u * RATIO;
  const int n_tiles1 = (n_tok1 + 7) / 8;
  const int n_p2_cand = (split == NS - 1) ? metal::min(n_htail + nk_len, 16) : 0;
  const int n_tiles2 = (n_p2_cand + 7) / 8;
  const int n_tiles_tot = n_tiles1 + n_tiles2;

  bool ran_tile = false;
  for (int ti = 0; ti < n_tiles_tot; ++ti) {
    const bool is_p1 = (ti < n_tiles1);
    if (!is_p1) {
      const int jb2 = (ti - n_tiles1) * 8;
      uchar any2 = 0u;
      for (int i = 0; i < 8; ++i) {
        if (jb2 + i < n_p2_cand) any2 |= sm.part2_mask[jb2 + i];
      }
      if (any2 == 0u) continue;
    }
    if (ran_tile) threadgroup_barrier(mem_flags::mem_threadgroup);

    // Cooperative 8-token K/V load across all 8 simdgroups (1 token per SG).
    const int i = sgid;
    uchar wm = 0u;
    int pos_load = 0;
    bool do_load = false;
    if (is_p1) {
      const int vi = ti * 8 + i;
      if (vi < n_tok1) {
        const int u_i = (RATIO == 4) ? (vi >> 2) : (vi / RATIO);
        const int r_in_b = (RATIO == 4) ? (vi & 3) : (vi - u_i * RATIO);
        const uint entry = sm.slice_uni[u_i];
        wm = uchar(entry & K37_WMASK_MASK);
        if (wm != 0u) {
          pos_load = int(entry >> K37_WMASK_BITS) * RATIO + r_in_b;
          do_load = (pos_load >= 0 && pos_load < p0);
          if (!do_load) wm = 0u;
        }
      }
    } else {
      const int rel = (ti - n_tiles1) * 8 + i;
      if (rel < n_p2_cand) {
        wm = sm.part2_mask[rel];
        if (wm != 0u) {
          pos_load = tail_start_h + rel;
          do_load = (pos_load >= 0 && pos_load < kL_tot);
          if (!do_load) wm = 0u;
        }
      }
    }

    if (do_load) {
      if (pos_load < p0) {
        const long rb_k = hk_base + long(pos_load) * hk_st2;
        if (hk_vec) {
          sm.kv.k_tg[i][lane] = *((const device uint4*)(hk_ptr + rb_k) + lane);
        } else {
          T ke[8];
          #pragma clang loop unroll(full)
          for (int d = 0; d < 8; ++d) ke[d] = T(hk_ptr[rb_k + long(lane * 8 + d) * hk_st3]);
          sm.kv.k_tg[i][lane] = tnx_pack8_elem(ke);
        }
        const long rb_v = hv_base + long(pos_load) * hv_st2;
        if (hv_vec) {
          sm.kv.v_tg[i][lane] = *((const device uint4*)(hv_ptr + rb_v) + lane);
        } else {
          T ve[8];
          #pragma clang loop unroll(full)
          for (int d = 0; d < 8; ++d) ve[d] = T(hv_ptr[rb_v + long(lane * 8 + d) * hv_st3]);
          sm.kv.v_tg[i][lane] = tnx_pack8_elem(ve);
        }
      } else {
        const long rb_k = nk_base + long(pos_load - p0) * nk_st2;
        if (nk_vec) {
          sm.kv.k_tg[i][lane] = *((const device uint4*)(nkb + rb_k) + lane);
        } else {
          T ke[8];
          #pragma clang loop unroll(full)
          for (int d = 0; d < 8; ++d) ke[d] = T(nkb[rb_k + long(lane * 8 + d) * nk_st3]);
          sm.kv.k_tg[i][lane] = tnx_pack8_elem(ke);
        }
        const long rb_v = nv_base + long(pos_load - p0) * nv_st2;
        if (nv_vec) {
          sm.kv.v_tg[i][lane] = *((const device uint4*)(nvb + rb_v) + lane);
        } else {
          T ve[8];
          #pragma clang loop unroll(full)
          for (int d = 0; d < 8; ++d) ve[d] = T(nvb[rb_v + long(lane * 8 + d) * nv_st3]);
          sm.kv.v_tg[i][lane] = tnx_pack8_elem(ve);
        }
      }
    } else {
      sm.kv.k_tg[i][lane] = uint4(0);
      sm.kv.v_tg[i][lane] = uint4(0);
    }
    if (lane == 0u) sm.tok_wmask[i] = wm;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    ran_tile = true;

    const uchar tile_any_w = sm.tok_wmask[0] | sm.tok_wmask[1] | sm.tok_wmask[2] | sm.tok_wmask[3]
                           | sm.tok_wmask[4] | sm.tok_wmask[5] | sm.tok_wmask[6] | sm.tok_wmask[7];
    const uchar lane_wm = sm.tok_wmask[lane >> 2];

    #pragma clang loop unroll(full)
    for (int w = 0; w < K37_MAX_W; ++w) {
      if (w >= qL) break;
      if (((tile_any_w >> w) & 1u) == 0u) continue;

      float qf[8];
      const long q_base_w = q_base0 + long(w) * q_st2;
      if (q_vec) {
        tnx_unpack8_f32(*((const device uint4*)(qb + q_base_w) + lane), qf);
      } else {
        #pragma clang loop unroll(full)
        for (int d = 0; d < 8; ++d) qf[d] = float(qb[q_base_w + long(lane * 8 + d) * q_st3]);
      }
      #pragma clang loop unroll(full)
      for (int d = 0; d < 8; ++d) qf[d] *= scale_log2e;

      float part[8];
      #pragma clang loop unroll(full)
      for (int k_i = 0; k_i < 8; ++k_i) {
        float kf[8];
        tnx_unpack8_f32(sm.kv.k_tg[k_i][lane], kf);
        float a0 = qf[0] * kf[0], a1 = qf[1] * kf[1];
        a0 = fma(qf[2], kf[2], a0); a1 = fma(qf[3], kf[3], a1);
        a0 = fma(qf[4], kf[4], a0); a1 = fma(qf[5], kf[5], a1);
        a0 = fma(qf[6], kf[6], a0); a1 = fma(qf[7], kf[7], a1);
        part[k_i] = a0 + a1;
      }
      const float total = tnx_reduce8(part, lane);
      const bool lane_valid = ((lane_wm >> w) & 1u) != 0u;
      const float y = lane_valid ? total : -INFINITY;
      float bm = metal::max(y, simd_shuffle_xor(y, 4));
      bm = metal::max(bm, simd_shuffle_xor(bm, 8));
      bm = metal::max(bm, simd_shuffle_xor(bm, 16));
      const float m_new = metal::max(m_acc[w], bm);
      const float factor = (m_acc[w] == -3.0e38f) ? 0.0f : metal::exp2(m_acc[w] - m_new);
      const float p_wt = (m_new == -INFINITY) ? 0.0f : metal::exp2(y - m_new);
      float lb = p_wt + simd_shuffle_xor(p_wt, 4);
      lb += simd_shuffle_xor(lb, 8);
      lb += simd_shuffle_xor(lb, 16);
      l_acc[w] = l_acc[w] * factor + lb;
      m_acc[w] = m_new;
      #pragma clang loop unroll(full)
      for (int d = 0; d < 8; ++d) acc[w][d] *= factor;
      #pragma clang loop unroll(full)
      for (int v_i = 0; v_i < 8; ++v_i) {
        float vf[8];
        tnx_unpack8_f32(sm.kv.v_tg[v_i][lane], vf);
        const float pi = simd_shuffle(p_wt, ushort(4 * v_i));
        #pragma clang loop unroll(full)
        for (int d = 0; d < 8; ++d) acc[w][d] = fma(pi, vf[d], acc[w][d]);
      }
    }
  }

  const int s_glob_base = row_off - chunk_row0;
  #pragma clang loop unroll(full)
  for (int w = 0; w < K37_MAX_W; ++w) {
    if (w >= qL) break;
    const int s_glob = s_glob_base + w;
    if (s_glob >= M_chunk) break;
    const long pidx = (long(head) * long(M_chunk) + long(s_glob)) * long(NS) + long(split);
    device float* pa = pacc + pidx * 256 + long(lane) * 8;
    *((device float4*)pa) = float4(acc[w][0], acc[w][1], acc[w][2], acc[w][3]);
    *((device float4*)(pa + 4)) = float4(acc[w][4], acc[w][5], acc[w][6], acc[w][7]);
    if (lane == 0u) {
      const bool empty = (l_acc[w] <= 0.0f);
      pml[pidx * 2] = empty ? -INFINITY : m_acc[w];
      pml[pidx * 2 + 1] = empty ? 0.0f : l_acc[w];
    }
  }
}

#define V1_QSA_TREE_SOLO_INST(W, NAME) \
  template [[host_name(NAME)]] \
  kernel void v1_qsa_tree_dec_solo_multiq_ns40_t<W>( \
      const device bfloat*, const device bfloat*, const device bfloat*, \
      const device int*, const device uint*, const device int*, \
      const device bfloat*, const device bfloat*, \
      device float*, device float*, constant V1QsaTreeDecSoloMultiQParams&, \
      uint3, uint, uint, uint)

V1_QSA_TREE_SOLO_INST(2, "v1_qsa_tree_dec_solo_multiq_w2_ns40");
V1_QSA_TREE_SOLO_INST(3, "v1_qsa_tree_dec_solo_multiq_w3_ns40");
V1_QSA_TREE_SOLO_INST(4, "v1_qsa_tree_dec_solo_multiq_w4_ns40");
V1_QSA_TREE_SOLO_INST(5, "v1_qsa_tree_dec_solo_multiq_w5_ns40");
V1_QSA_TREE_SOLO_INST(6, "v1_qsa_tree_dec_solo_multiq_w6_ns40");
V1_QSA_TREE_SOLO_INST(7, "v1_qsa_tree_dec_solo_multiq_w7_ns40");
V1_QSA_TREE_SOLO_INST(8, "v1_qsa_tree_dec_solo_multiq_w8_ns40");
#undef V1_QSA_TREE_SOLO_INST
