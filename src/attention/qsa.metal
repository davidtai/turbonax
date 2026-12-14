// TurboNAX QSA (Query-Sparse Attention) Metal kernels:
//   - QSA_HEADER_NAX / QSA_HEADER_STD: shared headers and helpers
//   - QSA_KERNEL == 1 (tnx_qsa_score): NAX 16x32x16 fused sum_h relu(Q_h @ pooled_K^T)
//   - QSA_KERNEL == 2 (tnx_qsa_select): MSD radix top-k block selection with causal bounds
//   - QSA_KERNEL == 3 (tnx_qsa_select_split_local): 16-way split radix select (local slice)
//   - QSA_KERNEL == 4 (tnx_qsa_select_split_merge): 16-way split radix select (merge)
//   - QSA_KERNEL == 5 (tnx_qsa_prefill_nax): NAX 16x32x32 sparse flash-attention prefill (hd=256, ratio=4)
//   - QSA_KERNEL == 6 (tnx_qsa_prefill_sg): simdgroup_float8x8 sparse flash-attention prefill (general ratio/gqa)
//   - QSA_KERNEL == 7 (tnx_qsa_decode_parts): S=1 split-KV decode attention partials
//   - QSA_KERNEL == 8 (tnx_qsa_decode_merge): S=1 split-KV decode merge
//   - QSA_KERNEL == 9 (tnx_qsa_small_s_parts): small-S (2..8) split-K sparse attention partials
//   - QSA_KERNEL == 10 (tnx_qsa_small_s_merge): small-S (2..8) split-K merge
//   - QSA_KERNEL == 12 (tnx_qsa_score_i8): NAX 16x32x128 int8 indexer block scoring
//   - QSA_KERNEL == 13 (tnx_qsa_vprep_256): strided V [1, KVH, L, 256] -> per-channel int8 [1, KVH, L, 256]
//   - QSA_KERNEL == 14 (tnx_qsa_prefill_nax_i8): NAX int8 QK + int8 PV sparse flash-attention prefill (hd=256, ratio=4)
//   - QSA_KERNEL == 15 (tnx_qsa_tree_parts): split-K sparse tree/chain verify partials over (hist + new) KV (hd=256)
//   - QSA_KERNEL == 16 (tnx_qsa_tree_decode_parts): TG-shared K/V S<=8 sparse tree/chain decode partials (hd=256)
//   - QSA_KERNEL == 17 (tnx_qsa_score_extra_blocks): fused extra-block pool+norm+RoPE+score for tree verify (hd=128, n_idx=4)
//   - QSA_KERNEL == 18 (tnx_qsa_score_decode): register-direct S=1..8 block score without NAX padding (hd=128, n_idx=4)
//   - QSA_KERNEL == 19 (tnx_qsa_prep_idx_q): fused slice+rmsNorm+transpose+RoPE for idx_q (hd=128, n_idx=4)
//   - QSA_KERNEL == 20 (tnx_qsa_prefill_nax_paired): paired 2-query NAX 16x32x32 sparse flash-attention prefill (hd=256, ratio=4, gqa=8)
//   - QSA_KERNEL == 21 (tnx_qsa_prefill_nax_i8_paired): paired 2-query NAX 16x32x128 int8 QK + int8 PV sparse flash-attention prefill (hd=256, ratio=4, gqa=8)
//   - QSA_KERNEL == 22 (tnx_qsa_kvstats_part): fused K-mean partial sum + V-absmax partial reduction (hd=256)
//   - QSA_KERNEL == 23 (tnx_qsa_kvstats_merge): merge kvstats partials into k_mu [1, KVH, 256] f32 and vm [1, KVH, 256] f32
//   - QSA_KERNEL == 24 (tnx_qsa_kvprep_256): fused strided K+V int8 quantize (hd=256) -> kq, ks, vq
//   - QSA_KERNEL == 25 (tnx_qsa_prefill_nax_i8_group4): 4-token grouped 32x32 NAX int8 QK + int8 PV sparse flash-attention prefill (hd=256, ratio=4, gqa=8)
//   - QSA_KERNEL == 26 (tnx_attn_prefill_qkv_prep): fused q_proj split + Q/K RMSNorm + partial RoPE + transpose + V transpose (hd=256)
//   - QSA_KERNEL == 27 (tnx_qsa_dense_causal_nax_i8_paired): paired 2-query dense causal NAX 16x32x32 int8 QK + int8 PV SDPA prefill (hd=256, gqa=8)
//   - QSA_KERNEL == 28 (tnx_qsa_prefill_nax_i8_wide): wide-KV (BN_K=64) paired 2-query NAX 16x32x32 int8 QK + PV-accumulate SDPA prefill (hd=256, ratio=4, gqa=8)
//   - QSA_KERNEL == 29 (tnx_qsa_dense_causal_nax_i8_v2): 4/8-SG dense causal native-tensor NAX 16x32x128 int8 QK + 16x128x32 int8 PV SDPA prefill (hd=256, gqa=8)
//   - QSA_KERNEL == 31 (tnx_attn_prefill_qkv_prep_quant_fast): 8-SG coalesced K26Q prefill QKV prep with shared RoPE trig + shuffle RoPE (bf16, hd=256, rd=64, hk=2)
//   - QSA_KERNEL == 32 (tnx_qsa_score_select_fused_i8): fused NAX 16x32x128 int8 block score + exact MSD radix top-K block select (zero [S, nb] DRAM write/read)
//   - QSA_KERNEL == 36 (tnx_qsa_pool_norm_rope_quant): fused 4-row key pool + rmsNorm + RoPE(rd=64, scale=4) + row-wise symmetric int8 quant (hd=128)
//   - QSA_KERNEL == 37 (tnx_qsa_tree_dec_batch_multiq): Multi-Q KV-sharing batched tree/chain verify split-KV sparse/dense SDPA partials (W=2..5, GQA=8, hd=256)
//   - QSA_KERNEL == 38 (tnx_qsa_tail_commit_batch): batched QSA tail + accepted raw-key block pack across up to 24 lanes (hd=128)
//   - QSA_KERNEL == 39 (tnx_qsa_ring_append_slots): batched QSA raw-key ring shift-and-append across up to 24 slots (S=1..8, hd=128)
//   - QSA_KERNEL == 40 (tnx_qsa_tree_dec_pooled): single-launch pooled GroupKvPool sparse+dense verify attention (B<=256, hd=256)
//   - QSA_KERNEL == 41 (tnx_qsa_kv_pool_append_batch): single-launch batched in-place KV pool append with DEP sync token (B<=256, hd=256)
//   - QSA_KERNEL == 42 (tnx_qsa_pool_commit_tails_blocks): single-launch batched in-place raw_tail + pooled_k block commit with DEP sync token (B<=256, hd=128)
//   - QSA_KERNEL == 43 (tnx_qsa_score_dec_pooled): single-launch pooled GroupKvPool QSA block score + on-the-fly extra blocks (B<=256, hd=128)

#if !defined(QSA_KERNEL) && (defined(QSA_HEADER_NAX) || defined(QSA_HEADER_STD))

#include <metal_stdlib>
#include <metal_simdgroup>
#include <metal_simdgroup_matrix>
#ifdef QSA_HEADER_NAX
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#endif
using namespace metal;

#ifndef TNX_QSA_HELPERS
#define TNX_QSA_HELPERS

inline uint tnx_qsa_ord(float v) {
  if (metal::isnan(v)) return 0xFFFFFFFFu;
  if (v == 0.0f) return 0x80000000u;
  const uint u = as_type<uint>(v);
  return (u & 0x80000000u) ? (~u) : (u | 0x80000000u);
}

template <typename ElemT>
inline uint tnx_qsa_ord_val(ElemT v);

template <>
inline uint tnx_qsa_ord_val<float>(float v) {
  return tnx_qsa_ord(v);
}

template <>
inline uint tnx_qsa_ord_val<half>(half v) {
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
inline uint tnx_qsa_ord_val<bfloat>(bfloat v) {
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

inline float tnx_bf_lo(uint w) { return as_type<float>(w << 16); }
inline float tnx_bf_hi(uint w) { return as_type<float>(w & 0xffff0000u); }

inline void tnx_unpack8_f32(uint4 r, thread float* f) {
  f[0] = tnx_bf_lo(r.x); f[1] = tnx_bf_hi(r.x);
  f[2] = tnx_bf_lo(r.y); f[3] = tnx_bf_hi(r.y);
  f[4] = tnx_bf_lo(r.z); f[5] = tnx_bf_hi(r.z);
  f[6] = tnx_bf_lo(r.w); f[7] = tnx_bf_hi(r.w);
}

template <typename ElemT>
inline void tnx_unpack8_elem(uint4 w, thread ElemT* e) {
  for (int idx_u = 0; idx_u < 4; ++idx_u) {
    const vec<ElemT, 2> pr = as_type<vec<ElemT, 2>>(w[idx_u]);
    e[2 * idx_u] = pr.x;
    e[2 * idx_u + 1] = pr.y;
  }
}

template <typename ElemT>
inline uint4 tnx_pack8_elem(thread const ElemT* e) {
  return uint4(
      as_type<uint>(vec<ElemT, 2>(e[0], e[1])),
      as_type<uint>(vec<ElemT, 2>(e[2], e[3])),
      as_type<uint>(vec<ElemT, 2>(e[4], e[5])),
      as_type<uint>(vec<ElemT, 2>(e[6], e[7])));
}

inline float tnx_reduce8(thread float* v, ushort lane) {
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

inline short2 tnx_sg_coord(ushort lane) {
  const short qid = lane / 4;
  const short fm = (qid & 4) + ((lane / 2) % 4);
  const short fn = (qid & 2) * 2 + (lane % 2) * 2;
  return short2(fn, fm);
}

inline void tnx_sg_mma(thread float2& d, float2 a, float2 b) {
  metal::simdgroup_float8x8 D, A, B, C;
  A.thread_elements()[0] = a.x;
  A.thread_elements()[1] = a.y;
  B.thread_elements()[0] = b.x;
  B.thread_elements()[1] = b.y;
  C.thread_elements()[0] = d.x;
  C.thread_elements()[1] = d.y;
  simdgroup_multiply_accumulate(D, A, B, C);
  d.x = D.thread_elements()[0];
  d.y = D.thread_elements()[1];
}

inline float tnx_sg_row_max(float2 v) {
  float t = metal::max(v.x, v.y);
  t = metal::max(t, metal::simd_shuffle_xor(t, ushort(1)));
  t = metal::max(t, metal::simd_shuffle_xor(t, ushort(8)));
  return t;
}

inline float tnx_sg_row_sum(float2 v) {
  float t = v.x + v.y;
  t += metal::simd_shuffle_xor(t, ushort(1));
  t += metal::simd_shuffle_xor(t, ushort(8));
  return t;
}

// Single-scan packed gt | (eq << 16) prefix sum for QSA radix select (#1751).
// Valid whenever total gt and total eq per scan are each < 65536 (TGN <= 1024, items <= 32).
inline uint2 tnx_qsa_scan_packed(uint gt, uint eq, uint lane, uint sg, uint nsg, threadgroup uint* sums) {
  const uint counts = gt | (eq << 16);
  const uint pre = metal::simd_prefix_exclusive_sum(counts);
  const uint total = metal::simd_sum(counts);
  if (lane == 0u) sums[sg] = total;
  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
  const uint group = (lane < nsg) ? sums[lane] : 0u;
  const uint off = metal::simd_shuffle(metal::simd_prefix_exclusive_sum(group), sg);
  return uint2(pre + off, metal::simd_sum(group));
}

#endif // TNX_QSA_HELPERS

#elif QSA_KERNEL == 1

// Fused QSA block score: Q [1, 4, rows, 128] bf16, POOL [1, nb, 128] bf16 -> OUT [1, rows, nb] f32.
constexpr uint NSG = (uint)NSGVAL;
constexpr uint TGN = NSG * 32u;
static_assert(4096u % TGN == 0);
constexpr uint USEH4 = (uint)USEH4VAL;
constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
    16, 32, 16, false, false, true,
    mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;
constexpr uint TILE_LD = 136u;
threadgroup bfloat tile[32u * TILE_LD];
const uint nb = (uint)POOL_shape[1];
const uint rows = (uint)Q_shape[2];
const uint tid = thread_position_in_threadgroup.x;
const uint sg = tid / 32u;
const uint lane = tid % 32u;
const uint rg = threadgroup_position_in_grid.y;
const uint gsh = threadgroup_position_in_grid.x;
const uint NSH = (uint)threadgroups_per_grid.x;
const short qid = lane >> 2;
const short fm = ((qid & 4) | ((lane >> 1) & 3));
const short fn = ((qid & 2) | (lane & 1)) * 4;
const uint nslab = (nb + 31u) / 32u;
auto ct_a = op.get_left_input_cooperative_tensor<bfloat, bfloat, float>();
auto ct_b = op.get_right_input_cooperative_tensor<bfloat, bfloat, float>();
auto ct_c = op.get_destination_cooperative_tensor<
    metal::remove_addrspace_t<decltype(ct_a)>,
    metal::remove_addrspace_t<decltype(ct_b)>, float>();

if (USEH4 != 0u) {
  constexpr auto desc32 = mpp::tensor_ops::matmul2d_descriptor(
      16, 32, 32, false, true, true,
      mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
  mpp::tensor_ops::matmul2d<desc32, metal::execution_simdgroup> op32;
  auto q_ct = op32.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
  auto k_ct = op32.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
  auto s_ct = op32.template get_destination_cooperative_tensor<
      metal::remove_addrspace_t<decltype(q_ct)>,
      metal::remove_addrspace_t<decltype(k_ct)>, float>();

  const uint qrow0 = rg * (NSG * 16u) + sg * 16u;
  const uint r0 = qrow0 + (uint)fm;
  const uint r1 = qrow0 + (uint)(fm + 8);
  const short fcol = 2 * fn;
  const bool q_aligned = (reinterpret_cast<ulong>(Q) & 15ul) == 0;
  const bool p_aligned = (reinterpret_cast<ulong>(POOL) & 15ul) == 0;
  const ulong q_h_stride = (ulong)rows * 128ul;

  vec<bfloat, 8> qa_reg[4][4];
  vec<bfloat, 8> qb_reg[4][4];
  #pragma clang loop unroll(full)
  for (short h = 0; h < 4; ++h) {
    const ulong qh_base = (ulong)h * q_h_stride;
    #pragma clang loop unroll(full)
    for (short jj = 0; jj < 4; ++jj) {
      const uint col0 = (uint)(32 * jj + fcol);
      vec<bfloat, 8> qa = vec<bfloat, 8>(0);
      vec<bfloat, 8> qb = vec<bfloat, 8>(0);
      if (r0 < rows) {
        const device bfloat* qp0 = Q + qh_base + (ulong)r0 * 128ul + col0;
        if (q_aligned) {
          qa = *(const device vec<bfloat, 8>*)qp0;
        } else {
          #pragma clang loop unroll(full)
          for (short di = 0; di < 8; ++di) qa[di] = qp0[di];
        }
      }
      if (r1 < rows) {
        const device bfloat* qp1 = Q + qh_base + (ulong)r1 * 128ul + col0;
        if (q_aligned) {
          qb = *(const device vec<bfloat, 8>*)qp1;
        } else {
          #pragma clang loop unroll(full)
          for (short di = 0; di < 8; ++di) qb[di] = qp1[di];
        }
      }
      qa_reg[h][jj] = qa;
      qb_reg[h][jj] = qb;
    }
  }

  float acc[16];
  for (uint sl = gsh; sl < nslab; sl += NSH) {
    const uint n0 = sl * 32u;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma clang loop unroll(full)
    for (uint idx = tid; idx < 512u; idx += TGN) {
      const uint n_idx = idx >> 4;
      const uint k8 = (idx & 15u) << 3;
      vec<bfloat, 8> v8 = vec<bfloat, 8>(0);
      if (n0 + n_idx < nb) {
        const device bfloat* p_ptr = POOL + (ulong)(n0 + n_idx) * 128ul + k8;
        if (p_aligned) {
          v8 = *(const device vec<bfloat, 8>*)p_ptr;
        } else {
          #pragma clang loop unroll(full)
          for (short di = 0; di < 8; ++di) v8[di] = p_ptr[di];
        }
      }
      *(threadgroup vec<bfloat, 8>*)(tile + n_idx * TILE_LD + k8) = v8;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    #pragma clang loop unroll(full)
    for (short e = 0; e < 16; ++e) acc[e] = 0.0f;

    #pragma clang loop unroll(full)
    for (short h = 0; h < 4; ++h) {
      #pragma clang loop unroll(full)
      for (short e = 0; e < 16; ++e) s_ct[e] = 0.0f;
      #pragma clang loop unroll(full)
      for (short jj = 0; jj < 4; ++jj) {
        const uint col0 = (uint)(32 * jj + fcol);
        const vec<bfloat, 8> qa = qa_reg[h][jj];
        const vec<bfloat, 8> qb = qb_reg[h][jj];
        const vec<bfloat, 8> a0 = *(const threadgroup vec<bfloat, 8>*)(tile + (uint)fm * TILE_LD + col0);
        const vec<bfloat, 8> a1 = *(const threadgroup vec<bfloat, 8>*)(tile + (uint)(fm + 8) * TILE_LD + col0);
        const vec<bfloat, 8> a2 = *(const threadgroup vec<bfloat, 8>*)(tile + (uint)(16 + fm) * TILE_LD + col0);
        const vec<bfloat, 8> a3 = *(const threadgroup vec<bfloat, 8>*)(tile + (uint)(24 + fm) * TILE_LD + col0);
        #pragma clang loop unroll(full)
        for (short j = 0; j < 4; ++j) {
          q_ct[j] = qa[j];
          q_ct[4 + j] = qb[j];
          q_ct[8 + j] = qa[4 + j];
          q_ct[12 + j] = qb[4 + j];
          k_ct[j] = a0[j];
          k_ct[4 + j] = a1[j];
          k_ct[8 + j] = a2[j];
          k_ct[12 + j] = a3[j];
          k_ct[16 + j] = a0[4 + j];
          k_ct[20 + j] = a1[4 + j];
          k_ct[24 + j] = a2[4 + j];
          k_ct[28 + j] = a3[4 + j];
        }
        op32.run(q_ct, k_ct, s_ct);
      }
      #pragma clang loop unroll(full)
      for (short e = 0; e < 16; ++e) acc[e] += metal::max(s_ct[e], 0.0f);
    }

    const bool out_vec = (n0 + 32u <= nb) && ((nb & 3u) == 0u) && ((reinterpret_cast<ulong>(OUT) & 15ul) == 0ul);
    #pragma clang loop unroll(full)
    for (short i = 0; i < 2; ++i) {
      const uint qr = (i == 0) ? r0 : r1;
      if (qr < rows) {
        const uint c0 = n0 + (uint)fn;
        const uint c1 = c0 + 16u;
        if (out_vec) {
          *(device float4*)(OUT + (ulong)qr * (ulong)nb + c0) = float4(acc[i * 4], acc[i * 4 + 1], acc[i * 4 + 2], acc[i * 4 + 3]);
          *(device float4*)(OUT + (ulong)qr * (ulong)nb + c1) = float4(acc[8 + i * 4], acc[8 + i * 4 + 1], acc[8 + i * 4 + 2], acc[8 + i * 4 + 3]);
        } else {
          #pragma clang loop unroll(full)
          for (short j = 0; j < 4; ++j) {
            if (c0 + (uint)j < nb) OUT[(ulong)qr * (ulong)nb + c0 + (uint)j] = acc[i * 4 + j];
            if (c1 + (uint)j < nb) OUT[(ulong)qr * (ulong)nb + c1 + (uint)j] = acc[8 + i * 4 + j];
          }
        }
      }
    }
  }
} else {
  const uint arow0 = rg * (NSG * 16u) + sg * 16u;
  const uint qrow0 = arow0 / 4u;
  bfloat a_reg[8][8];
  #pragma clang loop unroll(full)
  for (short ks = 0; ks < 8; ks++) {
    #pragma clang loop unroll(full)
    for (short i = 0; i < 2; i++) {
      #pragma clang loop unroll(full)
      for (short j = 0; j < 4; j++) {
        const uint ar = arow0 + (uint)(fm + i * 8);
        const uint col = (uint)ks * 16u + (uint)(fn + j);
        const uint qr = ar >> 2;
        const uint hh = ar & 3u;
        a_reg[ks][i * 4 + j] = (qr < rows) ? Q[((ulong)hh * (ulong)rows + qr) * 128ul + col] : (bfloat)0;
      }
    }
  }
  for (uint sl = gsh; sl < nslab; sl += NSH) {
    const uint n0 = sl * 32u;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma clang loop unroll(full)
    for (uint i = 0; i < 4096u / TGN; i++) {
      const uint idx = tid + i * TGN;
      const uint n_idx = idx / 128u;
      const uint k_idx = idx % 128u;
      tile[k_idx * 32u + n_idx] = ((n0 + n_idx) < nb) ? POOL[(ulong)(n0 + n_idx) * 128ul + k_idx] : (bfloat)0;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma clang loop unroll(full)
    for (short i = 0; i < 16; i++) ct_c[i] = 0.0f;
    #pragma clang loop unroll(full)
    for (short ks = 0; ks < 8; ks++) {
      #pragma clang loop unroll(full)
      for (short i = 0; i < 8; i++) ct_a[i] = a_reg[ks][i];
      #pragma clang loop unroll(full)
      for (short i = 0; i < 2; i++) {
        #pragma clang loop unroll(full)
        for (short j = 0; j < 4; j++) {
          const uint kk = (uint)ks * 16u + (uint)(fm + i * 8);
          ct_b[i * 4 + j] = tile[kk * 32u + (uint)(fn + j)];
          ct_b[8 + i * 4 + j] = tile[kk * 32u + (uint)(fn + j + 16)];
        }
      }
      op.run(ct_a, ct_b, ct_c);
    }
    float sv[16];
    #pragma clang loop unroll(full)
    for (short e = 0; e < 16; e++) {
      float val = metal::max(ct_c[e], 0.0f);
      val += metal::max(simd_shuffle_xor(ct_c[e], 2u), 0.0f);
      val += metal::max(simd_shuffle_xor(ct_c[e], 4u), 0.0f);
      val += metal::max(simd_shuffle_xor(ct_c[e], 6u), 0.0f);
      sv[e] = val;
    }
    if ((fm & 3) == 0) {
      #pragma clang loop unroll(full)
      for (short i = 0; i < 2; i++) {
        #pragma clang loop unroll(full)
        for (short j = 0; j < 4; j++) {
          const uint qr = qrow0 + (uint)(fm + i * 8) / 4u;
          const uint c0 = n0 + (uint)(fn + j);
          const uint c1 = c0 + 16u;
          if (qr < rows) {
            if (c0 < nb) OUT[(ulong)qr * (ulong)nb + c0] = sv[i * 4 + j];
            if (c1 < nb) OUT[(ulong)qr * (ulong)nb + c1] = sv[8 + i * 4 + j];
          }
        }
      }
    }
  }
}

#elif (QSA_KERNEL == 2) || (QSA_KERNEL == 3) || (QSA_KERNEL == 4)

// MSD radix top-k block selection: single-pass (2), split-local (3), split-merge (4).
// Supports both float (32-bit, 3/4-pass) and half (16-bit, 2-pass 11+5 or 8+8) score inputs.
constexpr uint TGN = (uint)TGS;
constexpr uint SIMDW = 32u;
constexpr uint NSIMD = TGN / SIMDW;
constexpr bool IS_HALF = (sizeof(T) == 2);
constexpr uint BINS = (DIGITS == 8) ? 256u : 2048u;
constexpr uint NBANKS = (QSA_KERNEL == 2 && DIGITS == 8) ? 2u : 1u;
constexpr uint HIST_DB = (DIGITS == 8 && TGN >= 64u) ? 2u : 1u;
constexpr uint HIST_TOTAL = HIST_DB * NBANKS * BINS;
constexpr uint NLEV = IS_HALF ? 2u : ((DIGITS == 8) ? 4u : 3u);
constexpr uint MAX_BITS = IS_HALF ? 16u : 32u;
constexpr uint KTOP = (uint)K;
constexpr int SENTINEL = 2147483647;
#if QSA_KERNEL == 2
constexpr uint ITEMS_PER_THR = (uint)ITEMS_THR;
constexpr uint V4_PASSES = ITEMS_PER_THR / 4u;
static_assert(ITEMS_PER_THR <= 32u && (ITEMS_PER_THR % 4u) == 0u);
#else
constexpr uint ITEMS_PER_THR = (TGN == 128u) ? 32u : 16u;
constexpr uint V4_PASSES = ITEMS_PER_THR / 4u;
#endif
#if QSA_KERNEL == 2
constexpr bool USE_K2_FAST = (K2_FAST != 0);
constexpr bool USE_LOC_SCORE = false;
#elif QSA_KERNEL == 4
constexpr bool USE_K2_FAST = false;
#ifdef QSA_LOC_SCORE
constexpr bool USE_LOC_SCORE = true;
#else
constexpr bool USE_LOC_SCORE = false;
#endif
#else
constexpr bool USE_K2_FAST = false;
constexpr bool USE_LOC_SCORE = false;
#endif
#ifndef QSA_SELECT_PACKED
#define QSA_SELECT_PACKED 0
#endif
constexpr uint SGS_ROWS = USE_K2_FAST ? 2u : 8u;
constexpr uint SGS_COLS = (QSA_SELECT_PACKED != 0) ? NSIMD : (2u * NSIMD);
static_assert(NSIMD <= SIMDW);

threadgroup metal::atomic_uint hist[HIST_TOTAL];
threadgroup uint sgs[SGS_ROWS][SGS_COLS];
threadgroup uint sh[2][4];

#ifndef QSA_SELECT_BATCH
#define QSA_SELECT_BATCH 0
#endif

const uint row = threadgroup_position_in_grid.y;
const uint tid = thread_position_in_threadgroup.x;
const uint lane = thread_index_in_simdgroup;
const uint sg = simdgroup_index_in_threadgroup;

#if QSA_KERNEL == 2
#if QSA_SELECT_BATCH != 0
const uint lane_b = threadgroup_position_in_grid.z;
if (lane_b >= (uint)params[1]) return;
const uint mb = lane_b * 4u;
const int row_off_b = meta[mb + 0u];
const int w_b = meta[mb + 1u];
const int nb_b = meta[mb + 2u];
const int off_b = meta[mb + 3u];
if (row >= (uint)w_b) return;
const uint nb = (uint)nb_b;
const uint nb_stride = (uint)scores_shape[2];
const int q_pos = off_b + int(row);
const int ratio_v = params[0];
const int vbi = (q_pos + 1 > 0) ? metal::min((q_pos + 1) / ratio_v, nb_b) : 0;
const uint vb = (vbi > 0) ? (uint)vbi : 0u;
const auto sc = scores + ((ulong)lane_b * (ulong)scores_shape[1] + (ulong)row) * (ulong)nb_stride;
device int* outp = ids + (ulong)(row_off_b + int(row)) * (ulong)KTOP;
#else
const uint nb = (uint)scores_shape[2];
const int q_pos = params[0] + int(row);
const int ratio_v = params[1];
const int vbi = (q_pos + 1 > 0) ? metal::min((q_pos + 1) / ratio_v, int(nb)) : 0;
const uint vb = (vbi > 0) ? (uint)vbi : 0u;
const auto sc = scores + (ulong)row * (ulong)nb;
device int* outp = ids + (ulong)row * (ulong)KTOP;
#endif
if (vb <= KTOP) {
#if QSA_SELECT_BATCH != 0
  uint run_cnt = 0u;
  uint iter_vb = 0u;
  for (uint base = 0u; base < vb; base += TGN, ++iter_vb) {
    const uint buf = iter_vb & 1u;
    const uint i = base + tid;
    const uint ok_i = (i < vb && (float(sc[i]) > -INFINITY)) ? 1u : 0u;
    const uint pg = metal::simd_prefix_exclusive_sum(ok_i);
    const uint sg_g = metal::simd_sum(ok_i);
    if (lane == 0u) sgs[buf][sg] = sg_g;
    threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    uint off_g = 0u;
    uint tot_g = 0u;
    {
      const uint a = (lane < NSIMD) ? sgs[buf][lane] : 0u;
      const uint pa = metal::simd_prefix_exclusive_sum(a);
      off_g = metal::simd_shuffle(pa, sg);
      tot_g = metal::simd_sum(a);
    }
    const uint pos = run_cnt + off_g + pg;
    if (ok_i != 0u && pos < KTOP) outp[pos] = int(i);
    run_cnt += tot_g;
  }
  for (uint i = run_cnt + tid; i < KTOP; i += TGN) outp[i] = SENTINEL;
  return;
#else
  for (uint i = tid; i < KTOP; i += TGN) outp[i] = (i < vb) ? int(i) : SENTINEL;
  return;
#endif
}
#define SEL_LO 0u
#define SEL_HI vb
#elif QSA_KERNEL == 3
const uint g = threadgroup_position_in_grid.x;
const uint G = threadgroups_per_grid.x;
const uint nb = (uint)scores_shape[2];
const int q_pos = params[0] + int(row);
const int ratio_v = params[1];
const int vbi = (q_pos + 1 > 0) ? metal::min((q_pos + 1) / ratio_v, int(nb)) : 0;
const uint vb = (vbi > 0) ? (uint)vbi : 0u;
const uint lo = (uint)(((ulong)g * (ulong)vb) / (ulong)G);
const uint hi = (uint)(((ulong)(g + 1u) * (ulong)vb) / (ulong)G);
const uint nsl = hi - lo;
const auto sc = scores + (ulong)row * (ulong)nb;
device int* outp = ids + (((ulong)row * (ulong)G) + (ulong)g) * (ulong)KTOP;
if (nsl <= KTOP) {
  for (uint i = tid; i < KTOP; i += TGN) outp[i] = (i < nsl) ? int(lo + i) : SENTINEL;
  return;
}
#define SEL_LO lo
#define SEL_HI hi
#else
const uint nb = (uint)scores_shape[2];
const uint nc = (uint)local_ids_shape[2];
const auto sc = scores + (ulong)row * (ulong)nb;
const auto loc = local_ids + (ulong)row * (ulong)nc;
device int* outp = ids + (ulong)row * (ulong)KTOP;

uint nvalid = 0u;
for (uint base = 0u; base < nc; base += TGN) {
  const uint i = base + tid;
  uint v_flag = 0u;
  if (i < nc) v_flag = (loc[i] != SENTINEL) ? 1u : 0u;
  nvalid += metal::simd_sum(v_flag);
}
threadgroup_barrier(metal::mem_flags::mem_threadgroup);
if (lane == 0u) sgs[0][sg] = nvalid;
threadgroup_barrier(metal::mem_flags::mem_threadgroup);
{
  const uint a = (lane < NSIMD) ? sgs[0][lane] : 0u;
  nvalid = metal::simd_sum(a);
}

if (nvalid <= KTOP) {
  for (uint i = tid; i < KTOP; i += TGN) outp[i] = SENTINEL;
  threadgroup_barrier(metal::mem_flags::mem_device);
  uint run_cnt = 0u;
  uint iter_k4 = 0u;
  for (uint base = 0u; base < nc; base += TGN, ++iter_k4) {
    const uint buf = iter_k4 & 1u;
    const uint i = base + tid;
    uint gtf = 0u;
    int idx_val = SENTINEL;
    if (i < nc) {
      idx_val = loc[i];
      gtf = (idx_val != SENTINEL) ? 1u : 0u;
    }
    const uint pg = metal::simd_prefix_exclusive_sum(gtf);
    const uint sg_g = metal::simd_sum(gtf);
    if (lane == 0u) sgs[buf][sg] = sg_g;
    threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    uint off_g = 0u;
    uint tot_g = 0u;
    {
      const uint a = (lane < NSIMD) ? sgs[buf][lane] : 0u;
      const uint pa = metal::simd_prefix_exclusive_sum(a);
      off_g = metal::simd_shuffle(pa, sg);
      tot_g = metal::simd_sum(a);
    }
    const uint pos = run_cnt + off_g + pg;
    if (gtf != 0u && pos < KTOP) outp[pos] = idx_val;
    run_cnt += tot_g;
  }
  return;
}
#define SEL_LO 0u
#define SEL_HI nc
#endif

uint pref = 0u;
uint fixed = 0u;
uint need = KTOP;
uint T_thresh = 0u;
uint need_eq = 0u;

#if (QSA_KERNEL == 2) || (QSA_KERNEL == 3)
const bool vec4_ok = ((reinterpret_cast<ulong>(sc + SEL_LO) & (sizeof(vec<T, 4>) - 1ul)) == 0ul);
#endif

#if QSA_KERNEL == 2
if (vb <= TGN * ITEMS_PER_THR) {
  if constexpr (USE_K2_FAST) {
    using OrdT = metal::conditional_t<IS_HALF, ushort, uint>;
    OrdT u_fast[ITEMS_PER_THR];
    const uint base_t = tid * ITEMS_PER_THR;
    const bool thr_active = (base_t < vb);
    const uint n_valid = thr_active ? metal::min(ITEMS_PER_THR, vb - base_t) : 0u;
    const bool vec16_ok = ((reinterpret_cast<ulong>(sc) & 15ul) == 0ul);
    auto to_ord = [](T val) -> OrdT {
      const uint o32 = tnx_qsa_ord_val<T>(val);
      if constexpr (IS_HALF) return ushort(o32 >> 16);
      else return o32;
    };
    if (thr_active) {
      if constexpr (IS_HALF) {
        constexpr uint V8_PASSES = ITEMS_PER_THR / 8u;
        if (vec16_ok && base_t + ITEMS_PER_THR <= vb) {
          #pragma clang loop unroll(full)
          for (uint p = 0u; p < V8_PASSES; ++p) {
            const uint4 w = *(const device uint4*)(sc + base_t + p * 8u);
            const vec<T, 4> lo = as_type<vec<T, 4>>(w.xy);
            const vec<T, 4> hi = as_type<vec<T, 4>>(w.zw);
            #pragma clang loop unroll(full)
            for (uint k = 0u; k < 4u; ++k) {
              u_fast[p * 8u + k] = to_ord(lo[k]);
              u_fast[p * 8u + 4u + k] = to_ord(hi[k]);
            }
          }
        } else {
          #pragma clang loop unroll(full)
          for (uint k = 0u; k < ITEMS_PER_THR; ++k) {
            u_fast[k] = (k < n_valid) ? to_ord(sc[base_t + k]) : OrdT(0);
          }
        }
      } else {
        if (vec16_ok && base_t + ITEMS_PER_THR <= vb) {
          #pragma clang loop unroll(full)
          for (uint p = 0u; p < V4_PASSES; ++p) {
            const vec<T, 4> v4 = *(const device vec<T, 4>*)(sc + base_t + p * 4u);
            #pragma clang loop unroll(full)
            for (uint k = 0u; k < 4u; ++k) u_fast[p * 4u + k] = to_ord(v4[k]);
          }
        } else {
          #pragma clang loop unroll(full)
          for (uint k = 0u; k < ITEMS_PER_THR; ++k) {
            u_fast[k] = (k < n_valid) ? to_ord(sc[base_t + k]) : OrdT(0);
          }
        }
      }
    }

    const uint my_bank = (NBANKS > 1u) ? ((sg & (NBANKS - 1u)) * BINS) : 0u;
    if constexpr (HIST_DB == 2u) {
      const uint clr0_n = NBANKS * BINS;
      for (uint b = tid; b < clr0_n; b += TGN) metal::atomic_store_explicit(&hist[b], 0u, metal::memory_order_relaxed);
      if (tid == 0u) {
        sh[0][0] = 0u; sh[0][1] = 0u; sh[0][2] = 0u;
        sh[1][0] = 0u; sh[1][1] = 0u; sh[1][2] = 0u;
      }
      threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    }
    for (uint lv = 0u; lv < NLEV; ++lv) {
      const uint width = (DIGITS == 8) ? 8u : (IS_HALF ? ((lv == 0u) ? 11u : 5u) : ((lv == 2u) ? 10u : 11u));
      const uint nbins = 1u << width;
      const uint shift = MAX_BITS - fixed - width;
      const uint hi_b = (fixed == 0u) ? (MAX_BITS - 1u) : (MAX_BITS - fixed);
      const uint sh_b = lv & 1u;
      const uint h_base = (HIST_DB == 2u) ? (sh_b * NBANKS * BINS) : 0u;

      if constexpr (HIST_DB == 1u) {
        const uint clr_n = NBANKS * nbins;
        for (uint b = tid; b < clr_n; b += TGN) metal::atomic_store_explicit(&hist[b], 0u, metal::memory_order_relaxed);
        if (tid == 0u) { sh[sh_b][0] = 0u; sh[sh_b][1] = 0u; sh[sh_b][2] = 0u; }
        threadgroup_barrier(metal::mem_flags::mem_threadgroup);
      }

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
        } else if (HIST_DB == 2u && (lv + 1u) < NLEV) {
          const uint next_sh = (lv + 1u) & 1u;
          const uint next_base = next_sh * NBANKS * BINS;
          const uint clr_n = NBANKS * BINS;
          const uint clr_tid = tid - 32u;
          const uint clr_stride = TGN - 32u;
          for (uint b = clr_tid; b < clr_n; b += clr_stride) {
            metal::atomic_store_explicit(&hist[next_base + b], 0u, metal::memory_order_relaxed);
          }
          if (tid == 32u) {
            sh[next_sh][0] = 0u; sh[next_sh][1] = 0u; sh[next_sh][2] = 0u;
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
#if QSA_SELECT_BATCH != 0
    const OrdT neg_inf_ord = to_ord(static_cast<T>(-INFINITY));
    if (thresh_ord <= neg_inf_ord) {
      thresh_ord = neg_inf_ord;
      need_eq = 0u;
    }
#endif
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
#if QSA_SELECT_PACKED != 0
    const uint2 scan = tnx_qsa_scan_packed(tg, te, lane, sg, NSIMD, sgs[0]);
    uint gb = scan.x & 0xffffu;
    uint eb = scan.x >> 16;
    const uint tot_gt = scan.y & 0xffffu;
#else
    const uint pg = metal::simd_prefix_exclusive_sum(tg);
    const uint pe = metal::simd_prefix_exclusive_sum(te);
    const uint sg_g = metal::simd_sum(tg);
    const uint sg_e = metal::simd_sum(te);
    if (lane == 0u) { sgs[0][sg] = sg_g; sgs[0][NSIMD + sg] = sg_e; }
    threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    const uint a = (lane < NSIMD) ? sgs[0][lane] : 0u;
    const uint b = (lane < NSIMD) ? sgs[0][NSIMD + lane] : 0u;
    const uint pa = metal::simd_prefix_exclusive_sum(a);
    const uint pb = metal::simd_prefix_exclusive_sum(b);
    uint gb = metal::simd_shuffle(pa, sg) + pg;
    uint eb = metal::simd_shuffle(pb, sg) + pe;
    const uint tot_gt = metal::simd_sum(a);
#endif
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
#if QSA_SELECT_BATCH != 0
    if (need_eq == 0u) {
      for (uint i = tot_gt + tid; i < KTOP; i += TGN) outp[i] = SENTINEL;
    }
#else
    (void)tot_gt;
#endif
  } else {
  uint u_cache[ITEMS_PER_THR];
  #pragma clang loop unroll(full)
  for (uint j = 0u; j < V4_PASSES; ++j) {
    const uint i0 = tid * 4u + j * (TGN * 4u);
    if (vec4_ok && i0 + 4u <= vb) {
      const vec<T, 4> v4 = *(const device vec<T, 4>*)(sc + i0);
      #pragma clang loop unroll(full)
      for (uint k = 0u; k < 4u; ++k) u_cache[j * 4u + k] = tnx_qsa_ord_val<T>(v4[k]);
    } else {
      #pragma clang loop unroll(full)
      for (uint k = 0u; k < 4u; ++k) {
        const uint idx = i0 + k;
        u_cache[j * 4u + k] = (idx < vb) ? tnx_qsa_ord_val<T>(sc[idx]) : 0u;
      }
    }
  }

  const uint my_bank = (NBANKS > 1u) ? ((sg & (NBANKS - 1u)) * BINS) : 0u;
  if constexpr (HIST_DB == 2u) {
    const uint clr0_n = NBANKS * BINS;
    for (uint b = tid; b < clr0_n; b += TGN) metal::atomic_store_explicit(&hist[b], 0u, metal::memory_order_relaxed);
    if (tid == 0u) {
      sh[0][0] = 0u; sh[0][1] = 0u; sh[0][2] = 0u;
      sh[1][0] = 0u; sh[1][1] = 0u; sh[1][2] = 0u;
    }
    threadgroup_barrier(metal::mem_flags::mem_threadgroup);
  }
  for (uint lv = 0u; lv < NLEV; ++lv) {
    const uint width = (DIGITS == 8) ? 8u : (IS_HALF ? ((lv == 0u) ? 11u : 5u) : ((lv == 2u) ? 10u : 11u));
    const uint nbins = 1u << width;
    const uint shift = 32u - fixed - width;
    const uint hi_b = (fixed == 0u) ? 31u : (32u - fixed);
    const uint sh_b = lv & 1u;
    const uint h_base = (HIST_DB == 2u) ? (sh_b * NBANKS * BINS) : 0u;

    if constexpr (HIST_DB == 1u) {
      const uint clr_n = NBANKS * nbins;
      for (uint b = tid; b < clr_n; b += TGN) metal::atomic_store_explicit(&hist[b], 0u, metal::memory_order_relaxed);
      if (tid == 0u) { sh[sh_b][0] = 0u; sh[sh_b][1] = 0u; sh[sh_b][2] = 0u; }
      threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    }

    uint last_d = 0xFFFFFFFFu;
    uint run = 0u;
    #pragma clang loop unroll(full)
    for (uint j = 0u; j < V4_PASSES; ++j) {
      const uint i0 = tid * 4u + j * (TGN * 4u);
      #pragma clang loop unroll(full)
      for (uint k = 0u; k < 4u; ++k) {
        if (i0 + k < vb) {
          const uint u = u_cache[j * 4u + k];
          if (!(fixed != 0u && (u >> hi_b) != pref)) {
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
    } else if (HIST_DB == 2u && (lv + 1u) < NLEV) {
      const uint next_sh = (lv + 1u) & 1u;
      const uint next_base = next_sh * NBANKS * BINS;
      const uint clr_n = NBANKS * BINS;
      const uint clr_tid = tid - 32u;
      const uint clr_stride = TGN - 32u;
      for (uint b = clr_tid; b < clr_n; b += clr_stride) {
        metal::atomic_store_explicit(&hist[next_base + b], 0u, metal::memory_order_relaxed);
      }
      if (tid == 32u) {
        sh[next_sh][0] = 0u; sh[next_sh][1] = 0u; sh[next_sh][2] = 0u;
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
#if QSA_SELECT_BATCH != 0
  const uint neg_inf_ord = tnx_qsa_ord_val<T>(static_cast<T>(-INFINITY));
  if (T_thresh <= neg_inf_ord) {
    T_thresh = neg_inf_ord;
    need_eq = 0u;
  }
#endif

  uint gtf[V4_PASSES];
  uint eq_f[V4_PASSES];
#if QSA_SELECT_PACKED != 0
  uint p_arr[V4_PASSES];
#else
  uint pg_arr[V4_PASSES], pe_arr[V4_PASSES];
#endif
  #pragma clang loop unroll(full)
  for (uint j = 0u; j < V4_PASSES; ++j) {
    const uint i0 = tid * 4u + j * (TGN * 4u);
    uint tg = 0u;
    uint te = 0u;
    uint gm = 0u;
    uint em = 0u;
    #pragma clang loop unroll(full)
    for (uint k = 0u; k < 4u; ++k) {
      if (i0 + k < vb) {
        const uint u = u_cache[j * 4u + k];
        const uint g = (u > T_thresh) ? 1u : 0u;
        const uint e = (u == T_thresh) ? 1u : 0u;
        gm |= (g << k);
        em |= (e << k);
        tg += g;
        te += e;
      }
    }
    gtf[j] = gm;
    eq_f[j] = em;
#if QSA_SELECT_PACKED != 0
    const uint counts = tg | (te << 16);
    p_arr[j] = metal::simd_prefix_exclusive_sum(counts);
    const uint sg_c = metal::simd_sum(counts);
    if (lane == 0u) sgs[j][sg] = sg_c;
#else
    pg_arr[j] = metal::simd_prefix_exclusive_sum(tg);
    pe_arr[j] = metal::simd_prefix_exclusive_sum(te);
    const uint sg_g = metal::simd_sum(tg);
    const uint sg_e = metal::simd_sum(te);
    if (lane == 0u) { sgs[j][sg] = sg_g; sgs[j][NSIMD + sg] = sg_e; }
#endif
  }
  threadgroup_barrier(metal::mem_flags::mem_threadgroup);

  uint run_gt = 0u;
  uint run_eq = 0u;
  #pragma clang loop unroll(full)
  for (uint j = 0u; j < V4_PASSES; ++j) {
    const uint i0 = tid * 4u + j * (TGN * 4u);
#if QSA_SELECT_PACKED != 0
    const uint grp = (lane < NSIMD) ? sgs[j][lane] : 0u;
    const uint p_grp = metal::simd_prefix_exclusive_sum(grp);
    const uint off_c = metal::simd_shuffle(p_grp, sg);
    const uint tot_c = metal::simd_sum(grp);
    const uint scanned = p_arr[j] + off_c;
    uint gb = run_gt + (scanned & 0xffffu);
    uint eb = run_eq + (scanned >> 16);
    const uint tot_g = tot_c & 0xffffu;
    const uint tot_e = tot_c >> 16;
#else
    const uint a = (lane < NSIMD) ? sgs[j][lane] : 0u;
    const uint b = (lane < NSIMD) ? sgs[j][NSIMD + lane] : 0u;
    const uint pa = metal::simd_prefix_exclusive_sum(a);
    const uint pb = metal::simd_prefix_exclusive_sum(b);
    const uint off_g = metal::simd_shuffle(pa, sg);
    const uint off_e = metal::simd_shuffle(pb, sg);
    const uint tot_g = metal::simd_sum(a);
    const uint tot_e = metal::simd_sum(b);
    uint gb = run_gt + off_g + pg_arr[j];
    uint eb = run_eq + off_e + pe_arr[j];
#endif
    const uint gm = gtf[j];
    const uint em = eq_f[j];
    #pragma clang loop unroll(full)
    for (uint k = 0u; k < 4u; ++k) {
      if ((gm & (1u << k)) != 0u) {
        const uint pos = gb + metal::min(eb, need_eq);
        if (pos < KTOP) outp[pos] = int(i0 + k);
        gb += 1u;
      } else if ((em & (1u << k)) != 0u) {
        if (eb < need_eq) {
          const uint pos = gb + eb;
          if (pos < KTOP) outp[pos] = int(i0 + k);
        }
        eb += 1u;
      }
    }
    run_gt += tot_g;
    run_eq += tot_e;
    if (run_gt + metal::min(run_eq, need_eq) >= KTOP) break;
  }
#if QSA_SELECT_BATCH != 0
  if (need_eq == 0u) {
    for (uint i = run_gt + tid; i < KTOP; i += TGN) outp[i] = SENTINEL;
  }
#endif
  }
} else {
#endif

const uint my_bank_g = (NBANKS > 1u) ? ((sg & (NBANKS - 1u)) * BINS) : 0u;
if constexpr (USE_K2_FAST && HIST_DB == 2u) {
  const uint clr0_n = NBANKS * BINS;
  for (uint b = tid; b < clr0_n; b += TGN) metal::atomic_store_explicit(&hist[b], 0u, metal::memory_order_relaxed);
  if (tid == 0u) {
    sh[0][0] = 0u; sh[0][1] = 0u; sh[0][2] = 0u;
    sh[1][0] = 0u; sh[1][1] = 0u; sh[1][2] = 0u;
  }
  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
}
for (uint lv = 0u; lv < NLEV; ++lv) {
  const uint width = (DIGITS == 8) ? 8u : (IS_HALF ? ((lv == 0u) ? 11u : 5u) : ((lv == 2u) ? 10u : 11u));
  const uint nbins = 1u << width;
  const uint shift = 32u - fixed - width;
  const uint hi_b = (fixed == 0u) ? 31u : (32u - fixed);
  const uint sh_b = lv & 1u;
  const uint h_base_g = (USE_K2_FAST && HIST_DB == 2u) ? (sh_b * NBANKS * BINS) : 0u;

  if constexpr (!(USE_K2_FAST && HIST_DB == 2u)) {
    const uint clr_n = NBANKS * nbins;
    for (uint b = tid; b < clr_n; b += TGN) metal::atomic_store_explicit(&hist[b], 0u, metal::memory_order_relaxed);
    if (tid == 0u) { sh[sh_b][0] = 0u; sh[sh_b][1] = 0u; sh[sh_b][2] = 0u; }
    threadgroup_barrier(metal::mem_flags::mem_threadgroup);
  }

  uint last_d = 0xFFFFFFFFu;
  uint run = 0u;
  for (uint base = SEL_LO; base < SEL_HI; base += TGN * 4u) {
    const uint i0 = base + tid * 4u;
    uint u_arr[4] = {0u, 0u, 0u, 0u};
    uint ok_arr[4] = {0u, 0u, 0u, 0u};
#if (QSA_KERNEL == 2) || (QSA_KERNEL == 3)
    if (vec4_ok && i0 + 4u <= SEL_HI) {
      const vec<T, 4> v4 = *(const device vec<T, 4>*)(sc + i0);
      #pragma clang loop unroll(full)
      for (uint k = 0u; k < 4u; ++k) { u_arr[k] = tnx_qsa_ord_val<T>(v4[k]); ok_arr[k] = 1u; }
    } else {
      #pragma clang loop unroll(full)
      for (uint k = 0u; k < 4u; ++k) {
        if (i0 + k < SEL_HI) { u_arr[k] = tnx_qsa_ord_val<T>(sc[i0 + k]); ok_arr[k] = 1u; }
      }
    }
#elif (QSA_KERNEL == 4)
  if constexpr (USE_LOC_SCORE) {
    #pragma clang loop unroll(full)
    for (uint k = 0u; k < 4u; ++k) {
      if (i0 + k < SEL_HI) {
        const int lid = loc[i0 + k];
        if (lid != SENTINEL) { u_arr[k] = tnx_qsa_ord_val<T>(sc[i0 + k]); ok_arr[k] = 1u; }
      }
    }
  } else {
    #pragma clang loop unroll(full)
    for (uint k = 0u; k < 4u; ++k) {
      if (i0 + k < SEL_HI) {
        const int lid = loc[i0 + k];
        if (lid != SENTINEL) { u_arr[k] = tnx_qsa_ord_val<T>(sc[lid]); ok_arr[k] = 1u; }
      }
    }
  }
#endif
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
  } else if (USE_K2_FAST && HIST_DB == 2u && (lv + 1u) < NLEV) {
    const uint next_sh = (lv + 1u) & 1u;
    const uint next_base = next_sh * NBANKS * BINS;
    const uint clr_n = NBANKS * BINS;
    const uint clr_tid = tid - 32u;
    const uint clr_stride = TGN - 32u;
    for (uint b = clr_tid; b < clr_n; b += clr_stride) {
      metal::atomic_store_explicit(&hist[next_base + b], 0u, metal::memory_order_relaxed);
    }
    if (tid == 32u) {
      sh[next_sh][0] = 0u; sh[next_sh][1] = 0u; sh[next_sh][2] = 0u;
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
#if (QSA_KERNEL == 2) && (QSA_SELECT_BATCH != 0)
const uint neg_inf_ord = tnx_qsa_ord_val<T>(static_cast<T>(-INFINITY));
if (T_thresh <= neg_inf_ord) {
  T_thresh = neg_inf_ord;
  need_eq = 0u;
}
#endif

uint run_gt = 0u;
uint run_eq = 0u;
uint iter_s = 0u;
for (uint base = SEL_LO; base < SEL_HI; base += TGN * 4u, ++iter_s) {
  const uint buf = iter_s & 1u;
  const uint i0 = base + tid * 4u;
  uint gtf[4] = {0u, 0u, 0u, 0u};
  uint eq_f[4] = {0u, 0u, 0u, 0u};
  int out_idx_arr[4] = {SENTINEL, SENTINEL, SENTINEL, SENTINEL};
  uint tg = 0u;
  uint te = 0u;
#if (QSA_KERNEL == 2) || (QSA_KERNEL == 3)
  if (vec4_ok && i0 + 4u <= SEL_HI) {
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
      if (i0 + k < SEL_HI) {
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
#elif (QSA_KERNEL == 4)
  if constexpr (USE_LOC_SCORE) {
    #pragma clang loop unroll(full)
    for (uint k = 0u; k < 4u; ++k) {
      if (i0 + k < SEL_HI) {
        const int lid = loc[i0 + k];
        if (lid != SENTINEL) {
          const uint u = tnx_qsa_ord_val<T>(sc[i0 + k]);
          out_idx_arr[k] = lid;
          const uint g = (u > T_thresh) ? 1u : 0u;
          const uint e = (u == T_thresh) ? 1u : 0u;
          gtf[k] = g;
          eq_f[k] = e;
          tg += g;
          te += e;
        }
      }
    }
  } else {
    #pragma clang loop unroll(full)
    for (uint k = 0u; k < 4u; ++k) {
      if (i0 + k < SEL_HI) {
        const int lid = loc[i0 + k];
        if (lid != SENTINEL) {
          const uint u = tnx_qsa_ord_val<T>(sc[lid]);
          out_idx_arr[k] = lid;
          const uint g = (u > T_thresh) ? 1u : 0u;
          const uint e = (u == T_thresh) ? 1u : 0u;
          gtf[k] = g;
          eq_f[k] = e;
          tg += g;
          te += e;
        }
      }
    }
  }
#endif
#if QSA_SELECT_PACKED != 0
  const uint2 scan = tnx_qsa_scan_packed(tg, te, lane, sg, NSIMD, sgs[buf]);
  uint gb = run_gt + (scan.x & 0xffffu);
  uint eb = run_eq + (scan.x >> 16);
  const uint tot_g = scan.y & 0xffffu;
  const uint tot_e = scan.y >> 16;
#else
  const uint pg_base = metal::simd_prefix_exclusive_sum(tg);
  const uint pe_base = metal::simd_prefix_exclusive_sum(te);
  const uint sg_g = metal::simd_sum(tg);
  const uint sg_e = metal::simd_sum(te);
  if (lane == 0u) { sgs[buf][sg] = sg_g; sgs[buf][NSIMD + sg] = sg_e; }
  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
  uint off_g = 0u;
  uint off_e = 0u;
  uint tot_g = 0u;
  uint tot_e = 0u;
  {
    const uint a = (lane < NSIMD) ? sgs[buf][lane] : 0u;
    const uint b = (lane < NSIMD) ? sgs[buf][NSIMD + lane] : 0u;
    const uint pa = metal::simd_prefix_exclusive_sum(a);
    const uint pb = metal::simd_prefix_exclusive_sum(b);
    off_g = metal::simd_shuffle(pa, sg);
    off_e = metal::simd_shuffle(pb, sg);
    tot_g = metal::simd_sum(a);
    tot_e = metal::simd_sum(b);
  }
  uint gb = run_gt + off_g + pg_base;
  uint eb = run_eq + off_e + pe_base;
#endif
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
#if (QSA_KERNEL == 2) && (QSA_SELECT_BATCH != 0)
if (need_eq == 0u) {
  for (uint i = run_gt + tid; i < KTOP; i += TGN) outp[i] = SENTINEL;
}
#endif

#if QSA_KERNEL == 2
}
#endif

#undef SEL_LO
#undef SEL_HI

#elif QSA_KERNEL == 5

// NAX 16x32x32 sparse flash-attention prefill (hd=256, ratio=4, gqa<=16, bf16).
constexpr int D = 256;
constexpr int TDH = 8;
constexpr int SB = 8;
constexpr int PV_TERMS = 2;
using PT = half;
constexpr int PV_K = 32;
threadgroup float xchg[2][8 * 32];

const int tq = int(threadgroup_position_in_grid.x);
const int kvh = int(threadgroup_position_in_grid.y);
const ushort dh = simdgroup_index_in_threadgroup;
const ushort lane = thread_index_in_simdgroup;
const short qid = lane >> 2;
const short fm = (qid & 4) | ((lane >> 1) & 3);
const short fn = ((qid & 2) | (lane & 1)) * 4;

const int qL = q_shape[2];
const int offset = params[0];
const int kL = params[2];
const int KB = params[3];
const float scale2 = as_type<float>(params[4]) * 1.44269504088896340736f;

const int p = offset + tq;
const int complete = (p + 1 > 0) ? ((p + 1) >> 2) : 0;
const int tail_start = complete << 2;
const int tok_end = metal::min(p + 1, kL);
const int ntail = (tok_end > tail_start) ? (tok_end - tail_start) : 0;

const long bl_off = (long)tq * blocks_strides[1];
const long bl_s2 = blocks_strides[2];
int lo_b = 0;
int hi_b = KB;
while (lo_b < hi_b) {
  const int mid_b = (lo_b + hi_b) >> 1;
  if (blocks[bl_off + (long)mid_b * bl_s2] != 0x7fffffff) {
    lo_b = mid_b + 1;
  } else {
    hi_b = mid_b;
  }
}
const int nsel = lo_b;
const int U = (tok_end > 0) ? (nsel + (ntail > 0 ? 1 : 0)) : 0;
const int nsteps = (U + SB - 1) / SB;

const bool r0_ok = fm < GQA;
const bool r1_ok = (fm + 8) < GQA;
const int h0 = kvh * GQA + (r0_ok ? fm : 0);
const int h1 = kvh * GQA + (r1_ok ? fm + 8 : 0);

const long sq_d = q_strides[3];
const long sk_d = k_strides[3];
const long sv_d = v_strides[3];
const long sk_l = k_strides[2];
const long sv_l = v_strides[2];
const short fcol = 2 * fn;

const bool q_vec = (reinterpret_cast<ulong>(q) & 15ul) == 0 && sq_d == 1 &&
    (q_strides[1] & 7) == 0 && (q_strides[2] & 7) == 0;
const bool k_vec = (reinterpret_cast<ulong>(k) & 15ul) == 0 && sk_d == 1 &&
    (k_strides[1] & 7) == 0 && (sk_l & 7) == 0;
const bool v_vec = (reinterpret_cast<ulong>(v) & 15ul) == 0 && sv_d == 1 &&
    (v_strides[1] & 7) == 0 && (sv_l & 7) == 0;

const long k_base = (long)kvh * k_strides[1] + (long)(dh * 128 + fcol) * sk_d;
const long v_base = (long)kvh * v_strides[1] + (long)(dh * 128 + fcol) * sv_d;
const long q_base0 = (long)h0 * q_strides[1] + (long)tq * q_strides[2] + (long)(dh * 128 + fcol) * sq_d;
const long q_base1 = (long)h1 * q_strides[1] + (long)tq * q_strides[2] + (long)(dh * 128 + fcol) * sq_d;

constexpr auto qk_desc = mpp::tensor_ops::matmul2d_descriptor(
    16, 32, 32, false, true, true, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
mpp::tensor_ops::matmul2d<qk_desc, metal::execution_simdgroup> qk_op;
constexpr auto pv_desc = mpp::tensor_ops::matmul2d_descriptor(
    16, 32, PV_K, false, false, true, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
mpp::tensor_ops::matmul2d<pv_desc, metal::execution_simdgroup> pv_op;

auto qa_ct = qk_op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
auto kb_ct = qk_op.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
using qa_t = metal::remove_addrspace_t<decltype(qa_ct)>;
using kb_t = metal::remove_addrspace_t<decltype(kb_ct)>;
auto pa_ct = pv_op.template get_left_input_cooperative_tensor<PT, bfloat, float>();
auto vb_ct = pv_op.template get_right_input_cooperative_tensor<PT, bfloat, float>();
using pa_t = metal::remove_addrspace_t<decltype(pa_ct)>;
using vb_t = metal::remove_addrspace_t<decltype(vb_ct)>;

auto of0 = pv_op.template get_destination_cooperative_tensor<pa_t, vb_t, float>();
auto of1 = pv_op.template get_destination_cooperative_tensor<pa_t, vb_t, float>();
auto of2 = pv_op.template get_destination_cooperative_tensor<pa_t, vb_t, float>();
auto of3 = pv_op.template get_destination_cooperative_tensor<pa_t, vb_t, float>();
#pragma clang loop unroll(full)
for (short i = 0; i < 16; ++i) {
  of0[i] = 0.0f;
  of1[i] = 0.0f;
  of2[i] = 0.0f;
  of3[i] = 0.0f;
}
float max_s[2] = {-FLT_MAX, -FLT_MAX};
float sum_s[2] = {0.0f, 0.0f};

int nrow_b[4];
int ncol_n[2];
auto fetch_step = [&](int u0) {
  #pragma clang loop unroll(full)
  for (short r = 0; r < 4; ++r) {
    const int u = u0 + ((16 * (r >> 1) + fm + 8 * (r & 1)) >> 2);
    if (u < nsel) {
      nrow_b[r] = blocks[bl_off + (long)u * bl_s2];
    } else if (u < U) {
      nrow_b[r] = complete;
    } else {
      nrow_b[r] = 0;
    }
  }
  #pragma clang loop unroll(full)
  for (short f = 0; f < 2; ++f) {
    const int u = u0 + 4 * f + (fn >> 2);
    if (u < nsel) {
      const int b_id = blocks[bl_off + (long)u * bl_s2];
      const int rem = tok_end - b_id * 4;
      ncol_n[f] = metal::clamp(rem, 0, 4);
    } else if (u < U) {
      ncol_n[f] = ntail;
    } else {
      ncol_n[f] = 0;
    }
  }
};
if (nsteps > 0) fetch_step(0);

for (int step = 0; step < nsteps; ++step) {
  uint krow[4];
  #pragma clang loop unroll(full)
  for (short r = 0; r < 4; ++r) {
    krow[r] = (kL > 0) ? uint(metal::clamp(nrow_b[r] * 4 + (fm & 3), 0, kL - 1)) : 0u;
  }
  int nvis[2];
  #pragma clang loop unroll(full)
  for (short f = 0; f < 2; ++f) nvis[f] = ncol_n[f];
  if (step + 1 < nsteps) fetch_step((step + 1) * SB);

  auto s_ct = qk_op.template get_destination_cooperative_tensor<qa_t, kb_t, float>();
  #pragma clang loop unroll(full)
  for (short i = 0; i < 16; ++i) s_ct[i] = 0.0f;

  #pragma clang loop unroll(full)
  for (short jj = 0; jj < TDH / 2; ++jj) {
    vec<bfloat, 8> qa = vec<bfloat, 8>(0);
    vec<bfloat, 8> qb = vec<bfloat, 8>(0);
    if (r0_ok) {
      if (q_vec) {
        qa = *(const device vec<bfloat, 8>*)(q + q_base0 + 32 * jj);
      } else {
        #pragma clang loop unroll(full)
        for (short di = 0; di < 8; ++di) qa[di] = bfloat(q[q_base0 + (long)(32 * jj + di) * sq_d]);
      }
    }
    if (r1_ok) {
      if (q_vec) {
        qb = *(const device vec<bfloat, 8>*)(q + q_base1 + 32 * jj);
      } else {
        #pragma clang loop unroll(full)
        for (short di = 0; di < 8; ++di) qb[di] = bfloat(q[q_base1 + (long)(32 * jj + di) * sq_d]);
      }
    }
    vec<bfloat, 8> a0, a1, a2, a3;
    if (k_vec) {
      a0 = *(const device vec<bfloat, 8>*)(k + k_base + (long)krow[0] * sk_l + 32 * jj);
      a1 = *(const device vec<bfloat, 8>*)(k + k_base + (long)krow[1] * sk_l + 32 * jj);
      a2 = *(const device vec<bfloat, 8>*)(k + k_base + (long)krow[2] * sk_l + 32 * jj);
      a3 = *(const device vec<bfloat, 8>*)(k + k_base + (long)krow[3] * sk_l + 32 * jj);
    } else {
      #pragma clang loop unroll(full)
      for (short di = 0; di < 8; ++di) {
        const long kd = (long)(32 * jj + di) * sk_d;
        a0[di] = bfloat(k[k_base + (long)krow[0] * sk_l + kd]);
        a1[di] = bfloat(k[k_base + (long)krow[1] * sk_l + kd]);
        a2[di] = bfloat(k[k_base + (long)krow[2] * sk_l + kd]);
        a3[di] = bfloat(k[k_base + (long)krow[3] * sk_l + kd]);
      }
    }
    #pragma clang loop unroll(full)
    for (short j = 0; j < 4; ++j) {
      qa_ct[j] = qa[j];
      qa_ct[4 + j] = qb[j];
      qa_ct[8 + j] = qa[4 + j];
      qa_ct[12 + j] = qb[4 + j];
      kb_ct[j] = a0[j];
      kb_ct[4 + j] = a1[j];
      kb_ct[8 + j] = a2[j];
      kb_ct[12 + j] = a3[j];
      kb_ct[16 + j] = a0[4 + j];
      kb_ct[20 + j] = a1[4 + j];
      kb_ct[24 + j] = a2[4 + j];
      kb_ct[28 + j] = a3[4 + j];
    }
    qk_op.run(qa_ct, kb_ct, s_ct);
  }

  vec<float, 8> sc_v[2];
  #pragma clang loop unroll(full)
  for (short i = 0; i < 8; ++i) {
    sc_v[0][i] = s_ct[i];
    sc_v[1][i] = s_ct[8 + i];
  }

  #pragma clang loop unroll(full)
  for (short f = 0; f < 2; ++f) {
    threadgroup float* mine = xchg[dh];
    const threadgroup float* peer = xchg[1 - dh];
    #pragma clang loop unroll(full)
    for (short i = 0; i < 8; ++i) mine[lane * 8 + i] = sc_v[f][i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma clang loop unroll(full)
    for (short i = 0; i < 8; ++i) sc_v[f][i] += peer[lane * 8 + i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  #pragma clang loop unroll(full)
  for (short f = 0; f < 2; ++f) {
    #pragma clang loop unroll(full)
    for (short j = 0; j < 4; ++j) {
      const bool ok = j < nvis[f];
      sc_v[f][j] = ok ? sc_v[f][j] * scale2 : -INFINITY;
      sc_v[f][4 + j] = ok ? sc_v[f][4 + j] * scale2 : -INFINITY;
    }
  }

  float factor[2];
  #pragma clang loop unroll(full)
  for (short i = 0; i < 2; ++i) {
    float m_row = -INFINITY;
    #pragma clang loop unroll(full)
    for (short f = 0; f < 2; ++f) {
      m_row = max(m_row, max(max(sc_v[f][4 * i], sc_v[f][4 * i + 1]), max(sc_v[f][4 * i + 2], sc_v[f][4 * i + 3])));
    }
    m_row = max(m_row, simd_shuffle_xor(m_row, ushort(1)));
    m_row = max(m_row, simd_shuffle_xor(m_row, ushort(8)));
    const float new_max = max(max_s[i], m_row);
    float rs = 0.0f;
    #pragma clang loop unroll(full)
    for (short f = 0; f < 2; ++f) {
      #pragma clang loop unroll(full)
      for (short j = 0; j < 4; ++j) {
        sc_v[f][4 * i + j] = fast::exp2(sc_v[f][4 * i + j] - new_max);
        rs += sc_v[f][4 * i + j];
      }
    }
    rs += simd_shuffle_xor(rs, ushort(1));
    rs += simd_shuffle_xor(rs, ushort(8));
    factor[i] = (max_s[i] == -FLT_MAX) ? 0.0f : fast::exp2(max_s[i] - new_max);
    max_s[i] = new_max;
    sum_s[i] = sum_s[i] * factor[i] + rs;
  }

  if (simd_any(factor[0] != 1.0f || factor[1] != 1.0f)) {
    #pragma clang loop unroll(full)
    for (short h_p = 0; h_p < 2; ++h_p) {
      #pragma clang loop unroll(full)
      for (short j = 0; j < 4; ++j) {
        of0[8 * h_p + j] *= factor[0];
        of0[8 * h_p + 4 + j] *= factor[1];
        of1[8 * h_p + j] *= factor[0];
        of1[8 * h_p + 4 + j] *= factor[1];
        of2[8 * h_p + j] *= factor[0];
        of2[8 * h_p + 4 + j] *= factor[1];
        of3[8 * h_p + j] *= factor[0];
        of3[8 * h_p + 4 + j] *= factor[1];
      }
    }
  }

  #pragma clang loop unroll(full)
  for (short f = 0; f < 2; ++f) {
    vec<PT, 8> pc[PV_TERMS];
    {
      vec<float, 8> rest = sc_v[f];
      #pragma clang loop unroll(full)
      for (short tt = 0; tt < PV_TERMS; ++tt) {
        #pragma clang loop unroll(full)
        for (short i = 0; i < 8; ++i) {
          const PT piece = PT(rest[i]);
          pc[tt][i] = piece;
          rest[i] -= float(piece);
        }
      }
    }
    #pragma clang loop unroll(full)
    for (short id = 0; id < TDH; id += 2) {
      vec<bfloat, 8> ra, rb;
      if (v_vec) {
        ra = *(const device vec<bfloat, 8>*)(v + v_base + (long)krow[2 * f] * sv_l + 16 * id);
        rb = *(const device vec<bfloat, 8>*)(v + v_base + (long)krow[2 * f + 1] * sv_l + 16 * id);
      } else {
        #pragma clang loop unroll(full)
        for (short di = 0; di < 8; ++di) {
          const long vd = (long)(16 * id + di) * sv_d;
          ra[di] = bfloat(v[v_base + (long)krow[2 * f] * sv_l + vd]);
          rb[di] = bfloat(v[v_base + (long)krow[2 * f + 1] * sv_l + vd]);
        }
      }
      #pragma clang loop unroll(full)
      for (short j = 0; j < 4; ++j) {
        vb_ct[j] = ra[j];
        vb_ct[4 + j] = rb[j];
        vb_ct[8 + j] = ra[4 + j];
        vb_ct[12 + j] = rb[4 + j];
        vb_ct[16 + j] = ra[j];
        vb_ct[20 + j] = rb[j];
        vb_ct[24 + j] = ra[4 + j];
        vb_ct[28 + j] = rb[4 + j];
      }
      #pragma clang loop unroll(full)
      for (short i = 0; i < 8; ++i) {
        pa_ct[i] = pc[0][i];
        pa_ct[8 + i] = pc[1][i];
      }
      if (id == 0) {
        pv_op.run(pa_ct, vb_ct, of0);
      } else if (id == 2) {
        pv_op.run(pa_ct, vb_ct, of1);
      } else if (id == 4) {
        pv_op.run(pa_ct, vb_ct, of2);
      } else {
        pv_op.run(pa_ct, vb_ct, of3);
      }
    }
  }
}

#pragma clang loop unroll(full)
for (short i = 0; i < 2; ++i) {
  if (i == 0 && !r0_ok) continue;
  if (i == 1 && !r1_ok) continue;
  const float rr = (sum_s[i] > 0.0f) ? (1.0f / sum_s[i]) : 0.0f;
  const int h_out = (i == 0) ? h0 : h1;
  device T* o_ptr = (device T*)out + ((long)h_out * (long)qL + (long)tq) * D + dh * 128 + fcol;
  #pragma clang loop unroll(full)
  for (short jj = 0; jj < TDH / 2; ++jj) {
    vec<T, 8> w_out;
    #pragma clang loop unroll(full)
    for (short j = 0; j < 4; ++j) {
      float e0, e1;
      if (jj == 0) {
        e0 = of0[4 * i + j];
        e1 = of0[8 + 4 * i + j];
      } else if (jj == 1) {
        e0 = of1[4 * i + j];
        e1 = of1[8 + 4 * i + j];
      } else if (jj == 2) {
        e0 = of2[4 * i + j];
        e1 = of2[8 + 4 * i + j];
      } else {
        e0 = of3[4 * i + j];
        e1 = of3[8 + 4 * i + j];
      }
      w_out[j] = T(e0 * rr);
      w_out[4 + j] = T(e1 * rr);
    }
    *(device vec<T, 8>*)(o_ptr + 32 * jj) = w_out;
  }
}

#elif QSA_KERNEL == 6

// General simdgroup_float8x8 sparse flash-attention prefill (any ratio >= 1, any gqa, hd=256).
constexpr int BD = 256;
constexpr int LDK = BK + 8;
constexpr int LDV = BD + 8;
constexpr int NT = 32 * NSG;
constexpr int KT = BK / 8;

const int qL = q_shape[2];
const int Hq = q_shape[1];
const int Hk = k_shape[1];
const int gqa = Hq / Hk;
const int offset = params[0];
const int RATIO = params[1];
const int kL = params[2];
const int KB = params[3];
const float scale_log2e = as_type<float>(params[4]) * 1.44269504088896340736f;

const int s = int(threadgroup_position_in_grid.x);
const int hk = int(threadgroup_position_in_grid.y);
const ushort lane = ushort(thread_index_in_simdgroup);
const ushort warp = ushort(simdgroup_index_in_threadgroup);
const int tix = int(thread_index_in_threadgroup);

const int p = offset + s;
const int complete = (p + 1 > 0) ? ((p + 1) / RATIO) : 0;
const int tail_start = complete * RATIO;
const int tok_end = metal::min(p + 1, kL);
const int ntail = (tok_end > tail_start) ? (tok_end - tail_start) : 0;

const long bl_off = (long)s * blocks_strides[1];
const long bl_s2 = blocks_strides[2];
int lo_b = 0;
int hi_b = KB;
while (lo_b < hi_b) {
  const int mid_b = (lo_b + hi_b) >> 1;
  if (blocks[bl_off + (long)mid_b * bl_s2] != 0x7fffffff) {
    lo_b = mid_b + 1;
  } else {
    hi_b = mid_b;
  }
}
const int nsel = lo_b;
const int sel_len = nsel * RATIO;
const int L = (tok_end > 0) ? (sel_len + ntail) : 0;

const long k_base = (long)hk * k_strides[1];
const long v_base = (long)hk * v_strides[1];
const bool k_vec = (reinterpret_cast<ulong>(k) & 15ul) == 0 && k_strides[3] == 1 &&
    (k_strides[1] & 7) == 0 && (k_strides[2] & 7) == 0;
const bool v_vec = (reinterpret_cast<ulong>(v) & 15ul) == 0 && v_strides[3] == 1 &&
    (v_strides[1] & 7) == 0 && (v_strides[2] & 7) == 0;

threadgroup T KVs[LDK * BD];
threadgroup T* Ks = KVs;
threadgroup T* Vs = KVs;
threadgroup bool tok_valid[BK];

const short2 sc = tnx_sg_coord(lane);
const short sn = sc.x;
const short sm = sc.y;
const short tm = 8 * short(warp);
const int Ks_off = sm * LDK + sn;
const int Vs_off = sm * LDV + sn;
const int row = tm + sm;
const bool row_ok = row < gqa;

float2 Qfrag[BD / 8];
if (row_ok) {
  const long q_row = (long)(hk * gqa + row) * q_strides[1] + (long)s * q_strides[2];
  for (int dd = 0; dd < BD / 8; ++dd) {
    const int d0 = dd * 8 + sn;
    Qfrag[dd] = float2(float(q[q_row + (long)d0 * q_strides[3]]), float(q[q_row + (long)(d0 + 1) * q_strides[3]]));
  }
} else {
  for (int dd = 0; dd < BD / 8; ++dd) Qfrag[dd] = float2(0.0f);
}
float2 Ofrag[BD / 8];
for (int i = 0; i < BD / 8; ++i) Ofrag[i] = float2(0.0f);
float max_score = -3.0e38f;
float sum_score = 0.0f;

for (int t0 = 0; t0 < L; t0 += BK) {
  const int rows_k = metal::min(BK, L - t0);
  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
  for (int i = tix; i < BK * (BD / 8); i += NT) {
    const int r_k = i >> 5;
    const int c8 = i & 31;
    T e[8] = {};
    if (r_k < rows_k) {
      const int vi = t0 + r_k;
      int pos_raw = 0;
      if (vi < sel_len) {
        const int b_i = vi / RATIO;
        pos_raw = blocks[bl_off + (long)b_i * bl_s2] * RATIO + (vi - b_i * RATIO);
      } else {
        pos_raw = tail_start + (vi - sel_len);
      }
      const bool ok_t = (pos_raw >= 0 && pos_raw < tok_end);
      if (c8 == 0) tok_valid[r_k] = ok_t;
      const int pos = (kL > 0) ? metal::clamp(pos_raw, 0, kL - 1) : 0;
      const long rb = k_base + (long)pos * k_strides[2];
      if (k_vec) {
        tnx_unpack8_elem(*((const device uint4*)(k + rb) + c8), e);
      } else {
        for (int j = 0; j < 8; ++j) e[j] = T(k[rb + (long)(c8 * 8 + j) * k_strides[3]]);
      }
    } else if (c8 == 0) {
      tok_valid[r_k] = false;
    }
    const int cb = c8 * 8;
    for (int j = 0; j < 8; ++j) Ks[(cb + j) * LDK + r_k] = e[j];
  }
  threadgroup_barrier(metal::mem_flags::mem_threadgroup);

  float2 Sfrag[KT];
  for (int i = 0; i < KT; ++i) Sfrag[i] = float2(0.0f);
  for (int dd = 0; dd < BD / 8; ++dd) {
    const float2 qf = Qfrag[dd];
    const int kbase = Ks_off + dd * 8 * LDK;
    for (int kt = 0; kt < KT; ++kt) {
      const float2 kf = float2(float(Ks[kbase + kt * 8]), float(Ks[kbase + kt * 8 + 1]));
      tnx_sg_mma(Sfrag[kt], qf, kf);
    }
  }
  for (int kt = 0; kt < KT; ++kt) Sfrag[kt] *= scale_log2e;
  for (int kt = 0; kt < KT; ++kt) {
    if (kt * 8 + sn >= rows_k || !tok_valid[kt * 8 + sn]) Sfrag[kt].x = -INFINITY;
    if (kt * 8 + sn + 1 >= rows_k || !tok_valid[kt * 8 + sn + 1]) Sfrag[kt].y = -INFINITY;
  }

  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
  for (int i = tix; i < BK * (BD / 8); i += NT) {
    const int r_v = i >> 5;
    const int c8 = i & 31;
    uint4 w = uint4(0);
    if (r_v < rows_k) {
      const int vi = t0 + r_v;
      int pos_raw = 0;
      if (vi < sel_len) {
        const int b_i = vi / RATIO;
        pos_raw = blocks[bl_off + (long)b_i * bl_s2] * RATIO + (vi - b_i * RATIO);
      } else {
        pos_raw = tail_start + (vi - sel_len);
      }
      const int pos = (kL > 0) ? metal::clamp(pos_raw, 0, kL - 1) : 0;
      const long rb = v_base + (long)pos * v_strides[2];
      if (v_vec) {
        w = *((const device uint4*)(v + rb) + c8);
      } else {
        T e[8];
        for (int j = 0; j < 8; ++j) e[j] = T(v[rb + (long)(c8 * 8 + j) * v_strides[3]]);
        w = tnx_pack8_elem(e);
      }
    }
    *((threadgroup uint4*)(Vs + r_v * LDV) + c8) = w;
  }

  float new_max = max_score;
  for (int kt = 0; kt < KT; ++kt) new_max = metal::max(new_max, tnx_sg_row_max(Sfrag[kt]));
  float rowsum = 0.0f;
  for (int kt = 0; kt < KT; ++kt) {
    Sfrag[kt] = metal::exp2(Sfrag[kt] - new_max);
    rowsum += tnx_sg_row_sum(Sfrag[kt]);
  }
  const float factor = (max_score == -3.0e38f) ? 0.0f : metal::exp2(max_score - new_max);
  max_score = new_max;
  sum_score = sum_score * factor + rowsum;
  for (int i = 0; i < BD / 8; ++i) Ofrag[i] *= factor;

  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
  for (int id = 0; id < BD / 8; ++id) {
    const int vbase = Vs_off + id * 8;
    for (int kt = 0; kt < KT; ++kt) {
      const float2 vf = float2(float(Vs[vbase + kt * 8 * LDV]), float(Vs[vbase + kt * 8 * LDV + 1]));
      tnx_sg_mma(Ofrag[id], Sfrag[kt], vf);
    }
  }
}

if (row_ok) {
  const float inv = (sum_score > 0.0f) ? (1.0f / sum_score) : 0.0f;
  device T* Optr = (device T*)out + ((long)(hk * gqa + row) * (long)qL + (long)s) * BD + sn;
  for (int id = 0; id < BD / 8; ++id) {
    Optr[id * 8] = T(Ofrag[id].x * inv);
    Optr[id * 8 + 1] = T(Ofrag[id].y * inv);
  }
}

#elif QSA_KERNEL == 7

// S=1 split-KV decode attention partials (GQA <= 32, hd=256, coalesced uint4 K/V + 9-shuffle dot).
const int ratio_v = params[1];
const int kL = params[2];
const int KB = params[3];
const float scale_log2e = as_type<float>(params[4]) * 1.44269504088896340736f;
const int NS = params[5];

const int split = int(threadgroup_position_in_grid.x);
const int hk = int(threadgroup_position_in_grid.y);
const ushort lane = ushort(thread_index_in_simdgroup);
const int head = hk * GQA + int(simdgroup_index_in_threadgroup);

const long bl_s2 = blocks_strides[2];
int lo_b = 0;
int hi_b = KB;
while (lo_b < hi_b) {
  const int mid_b = (lo_b + hi_b) >> 1;
  if (blocks[(long)mid_b * bl_s2] != 0x7fffffff) {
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

const long q_base = (long)head * q_strides[1];
const long k_base = (long)hk * k_strides[1];
const long v_base = (long)hk * v_strides[1];
const bool q_vec = (reinterpret_cast<ulong>(q) & 15ul) == 0 && q_strides[3] == 1 && (q_strides[1] & 7) == 0;
const bool k_vec = (reinterpret_cast<ulong>(k) & 15ul) == 0 && k_strides[3] == 1 && (k_strides[1] & 7) == 0 && (k_strides[2] & 7) == 0;
const bool v_vec = (reinterpret_cast<ulong>(v) & 15ul) == 0 && v_strides[3] == 1 && (v_strides[1] & 7) == 0 && (v_strides[2] & 7) == 0;

float qf[8];
if (q_vec) {
  tnx_unpack8_f32(*((const device uint4*)(q + q_base) + lane), qf);
} else {
  for (int d = 0; d < 8; ++d) qf[d] = float(q[q_base + (long)(lane * 8 + d) * q_strides[3]]);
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
      bp[i] = (b * ratio_v < sel_len) ? blocks[(long)b * bl_s2] * ratio_v : 0;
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
            pos_raw = blocks[(long)b * bl_s2] * ratio_v + (j - b * ratio_v);
          }
        } else {
          pos_raw = tail_start + (j - sel_len);
        }
        tok_ok[i] = (pos_raw >= 0 && pos_raw < kL);
        const int pos = (kL > 0) ? metal::clamp(pos_raw, 0, kL - 1) : 0;
        if (k_vec) {
          kr[i] = *((const device uint4*)(k + k_base + (long)pos * k_strides[2]) + lane);
        } else {
          T ke[8];
          const long rb_k = k_base + (long)pos * k_strides[2];
          for (int d = 0; d < 8; ++d) ke[d] = T(k[rb_k + (long)(lane * 8 + d) * k_strides[3]]);
          kr[i] = tnx_pack8_elem(ke);
        }
        if (v_vec) {
          vr[i] = *((const device uint4*)(v + v_base + (long)pos * v_strides[2]) + lane);
        } else {
          T ve[8];
          const long rb_v = v_base + (long)pos * v_strides[2];
          for (int d = 0; d < 8; ++d) ve[d] = T(v[rb_v + (long)(lane * 8 + d) * v_strides[3]]);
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

const long row_out = (long)head * NS + split;
device float* pa = pacc + row_out * 256 + lane * 8;
*((device float4*)pa) = float4(acc[0], acc[1], acc[2], acc[3]);
*((device float4*)(pa + 4)) = float4(acc[4], acc[5], acc[6], acc[7]);
if (lane == 0) {
  pml[row_out * 2] = (l_acc > 0.0f) ? m_acc : -INFINITY;
  pml[row_out * 2 + 1] = l_acc;
}

#elif QSA_KERNEL == 8

// S=1 split-KV decode merge.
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
    const long r_i = (long)head * NS + j;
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
const device float* pa = pacc + (long)head * NS * 256 + d;
float a[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma clang loop unroll(full)
for (int j = 0; j < NS; ++j) a[j & 3] = fma(wts[j], pa[(long)j * 256], a[j & 3]);
const float denom = zsum[0];
out[(long)head * 256 + d] = (denom > 0.0f) ? T(((a[0] + a[1]) + (a[2] + a[3])) / denom) : T(0.0f);

#elif QSA_KERNEL == 9

// Small-S (2..8) split-K sparse attention partials (simdgroup_float8x8, arbitrary ratio, hd=256).
constexpr int BD = 256;
constexpr int LDK = BK + 8;
constexpr int LDV = BD + 8;
constexpr int NT = 32 * NSG;
constexpr int KT = BK / 8;

const int qL = q_shape[2];
const int Hq = q_shape[1];
const int Hk = k_shape[1];
const int gqa = Hq / Hk;
const int offset = params[0];
const int RATIO = params[1];
const int kL = params[2];
const int KB = params[3];
const float scale_log2e = as_type<float>(params[4]) * 1.44269504088896340736f;

const int s = int(threadgroup_position_in_grid.x);
const int hk = int(threadgroup_position_in_grid.y);
const int jsp = int(threadgroup_position_in_grid.z);
const ushort lane = ushort(thread_index_in_simdgroup);
const ushort warp = ushort(simdgroup_index_in_threadgroup);
const int tix = int(thread_index_in_threadgroup);

const int p = offset + s;
const int complete = (p + 1 > 0) ? ((p + 1) / RATIO) : 0;
const int tail_start = complete * RATIO;
const int tok_end = metal::min(p + 1, kL);
const int ntail = (tok_end > tail_start) ? (tok_end - tail_start) : 0;

const long bl_off = (long)s * blocks_strides[1];
const long bl_s2 = blocks_strides[2];
int lo_b = 0;
int hi_b = KB;
while (lo_b < hi_b) {
  const int mid_b = (lo_b + hi_b) >> 1;
  if (blocks[bl_off + (long)mid_b * bl_s2] != 0x7fffffff) {
    lo_b = mid_b + 1;
  } else {
    hi_b = mid_b;
  }
}
const int nsel = lo_b;
const int sel_len = nsel * RATIO;
const int L = (tok_end > 0) ? (sel_len + ntail) : 0;

const int tiles = (L + BK - 1) / BK;
const int tiles_per = (tiles + NSPLIT - 1) / NSPLIT;
const int t_lo = jsp * tiles_per * BK;
const int t_hi = metal::min(L, t_lo + tiles_per * BK);

const long k_base = (long)hk * k_strides[1];
const long v_base = (long)hk * v_strides[1];
const bool k_vec = (reinterpret_cast<ulong>(k) & 15ul) == 0 && k_strides[3] == 1 &&
    (k_strides[1] & 7) == 0 && (k_strides[2] & 7) == 0;
const bool v_vec = (reinterpret_cast<ulong>(v) & 15ul) == 0 && v_strides[3] == 1 &&
    (v_strides[1] & 7) == 0 && (v_strides[2] & 7) == 0;

threadgroup T KVs[LDK * BD];
threadgroup T* Ks = KVs;
threadgroup T* Vs = KVs;
threadgroup bool tok_valid[BK];

const short2 sc = tnx_sg_coord(lane);
const short sn = sc.x;
const short sm = sc.y;
const short tm = 8 * short(warp);
const int Ks_off = sm * LDK + sn;
const int Vs_off = sm * LDV + sn;
const int row = tm + sm;
const bool row_ok = row < gqa;

float2 Qfrag[BD / 8];
if (row_ok) {
  const long q_row = (long)(hk * gqa + row) * q_strides[1] + (long)s * q_strides[2];
  for (int dd = 0; dd < BD / 8; ++dd) {
    const int d0 = dd * 8 + sn;
    Qfrag[dd] = float2(float(q[q_row + (long)d0 * q_strides[3]]), float(q[q_row + (long)(d0 + 1) * q_strides[3]]));
  }
} else {
  for (int dd = 0; dd < BD / 8; ++dd) Qfrag[dd] = float2(0.0f);
}
float2 Ofrag[BD / 8];
for (int i = 0; i < BD / 8; ++i) Ofrag[i] = float2(0.0f);
float max_score = -3.0e38f;
float sum_score = 0.0f;

for (int t0 = t_lo; t0 < t_hi; t0 += BK) {
  const int rows_k = metal::min(BK, t_hi - t0);
  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
  for (int i = tix; i < BK * (BD / 8); i += NT) {
    const int r_k = i >> 5;
    const int c8 = i & 31;
    T e[8] = {};
    if (r_k < rows_k) {
      const int vi = t0 + r_k;
      int pos_raw = 0;
      if (vi < sel_len) {
        const int b_i = vi / RATIO;
        pos_raw = blocks[bl_off + (long)b_i * bl_s2] * RATIO + (vi - b_i * RATIO);
      } else {
        pos_raw = tail_start + (vi - sel_len);
      }
      const bool ok_t = (pos_raw >= 0 && pos_raw < tok_end);
      if (c8 == 0) tok_valid[r_k] = ok_t;
      const int pos = (kL > 0) ? metal::clamp(pos_raw, 0, kL - 1) : 0;
      const long rb = k_base + (long)pos * k_strides[2];
      if (k_vec) {
        tnx_unpack8_elem(*((const device uint4*)(k + rb) + c8), e);
      } else {
        for (int j = 0; j < 8; ++j) e[j] = T(k[rb + (long)(c8 * 8 + j) * k_strides[3]]);
      }
    } else if (c8 == 0) {
      tok_valid[r_k] = false;
    }
    const int cb = c8 * 8;
    for (int j = 0; j < 8; ++j) Ks[(cb + j) * LDK + r_k] = e[j];
  }
  threadgroup_barrier(metal::mem_flags::mem_threadgroup);

  float2 Sfrag[KT];
  for (int i = 0; i < KT; ++i) Sfrag[i] = float2(0.0f);
  for (int dd = 0; dd < BD / 8; ++dd) {
    const float2 qf = Qfrag[dd];
    const int kbase = Ks_off + dd * 8 * LDK;
    for (int kt = 0; kt < KT; ++kt) {
      const float2 kf = float2(float(Ks[kbase + kt * 8]), float(Ks[kbase + kt * 8 + 1]));
      tnx_sg_mma(Sfrag[kt], qf, kf);
    }
  }
  for (int kt = 0; kt < KT; ++kt) Sfrag[kt] *= scale_log2e;
  for (int kt = 0; kt < KT; ++kt) {
    if (kt * 8 + sn >= rows_k || !tok_valid[kt * 8 + sn]) Sfrag[kt].x = -INFINITY;
    if (kt * 8 + sn + 1 >= rows_k || !tok_valid[kt * 8 + sn + 1]) Sfrag[kt].y = -INFINITY;
  }

  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
  for (int i = tix; i < BK * (BD / 8); i += NT) {
    const int r_v = i >> 5;
    const int c8 = i & 31;
    uint4 w = uint4(0);
    if (r_v < rows_k) {
      const int vi = t0 + r_v;
      int pos_raw = 0;
      if (vi < sel_len) {
        const int b_i = vi / RATIO;
        pos_raw = blocks[bl_off + (long)b_i * bl_s2] * RATIO + (vi - b_i * RATIO);
      } else {
        pos_raw = tail_start + (vi - sel_len);
      }
      const int pos = (kL > 0) ? metal::clamp(pos_raw, 0, kL - 1) : 0;
      const long rb = v_base + (long)pos * v_strides[2];
      if (v_vec) {
        w = *((const device uint4*)(v + rb) + c8);
      } else {
        T e[8];
        for (int j = 0; j < 8; ++j) e[j] = T(v[rb + (long)(c8 * 8 + j) * v_strides[3]]);
        w = tnx_pack8_elem(e);
      }
    }
    *((threadgroup uint4*)(Vs + r_v * LDV) + c8) = w;
  }

  float new_max = max_score;
  for (int kt = 0; kt < KT; ++kt) new_max = metal::max(new_max, tnx_sg_row_max(Sfrag[kt]));
  float rowsum = 0.0f;
  for (int kt = 0; kt < KT; ++kt) {
    Sfrag[kt] = metal::exp2(Sfrag[kt] - new_max);
    rowsum += tnx_sg_row_sum(Sfrag[kt]);
  }
  const float factor = (max_score == -3.0e38f) ? 0.0f : metal::exp2(max_score - new_max);
  max_score = new_max;
  sum_score = sum_score * factor + rowsum;
  for (int i = 0; i < BD / 8; ++i) Ofrag[i] *= factor;

  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
  for (int id = 0; id < BD / 8; ++id) {
    const int vbase = Vs_off + id * 8;
    for (int kt = 0; kt < KT; ++kt) {
      const float2 vf = float2(float(Vs[vbase + kt * 8 * LDV]), float(Vs[vbase + kt * 8 * LDV + 1]));
      tnx_sg_mma(Ofrag[id], Sfrag[kt], vf);
    }
  }
}

if (row_ok) {
  const int hq = hk * gqa + row;
  const long pidx = ((long)hq * (long)qL + (long)s) * NSPLIT + jsp;
  device float* Aptr = pacc + pidx * BD + sn;
  for (int id = 0; id < BD / 8; ++id) {
    Aptr[id * 8] = Ofrag[id].x;
    Aptr[id * 8 + 1] = Ofrag[id].y;
  }
  if (sn == 0) {
    const bool empty = (t_lo >= t_hi) || (sum_score <= 0.0f);
    pml[pidx * 2] = empty ? -INFINITY : max_score;
    pml[pidx * 2 + 1] = empty ? 0.0f : sum_score;
  }
}

#elif QSA_KERNEL == 10

// Small-S (2..8) split-K merge.
constexpr int BD = 256;
const int d = int(thread_index_in_threadgroup);
const int s = int(threadgroup_position_in_grid.y);
const int hq = int(threadgroup_position_in_grid.z);
const int qL = pacc_shape[1];
const int NS = pacc_shape[2];
const long pbase = ((long)hq * (long)qL + (long)s) * NS;

if (NS <= 128) {
  threadgroup float wts[128];
  threadgroup float zsum[1];
  const ushort lane = ushort(thread_index_in_simdgroup);
  if (simdgroup_index_in_threadgroup == 0) {
    float ms[4], ls[4];
    float M = -INFINITY;
    #pragma clang loop unroll(full)
    for (int s_i = 0; s_i < 4; ++s_i) {
      const int j = int(lane) + s_i * 32;
      ms[s_i] = (j < NS) ? pml[(pbase + j) * 2] : -INFINITY;
      ls[s_i] = (j < NS) ? pml[(pbase + j) * 2 + 1] : 0.0f;
      if (ls[s_i] > 0.0f) M = metal::max(M, ms[s_i]);
    }
    M = simd_max(M);
    float Z = 0.0f;
    #pragma clang loop unroll(full)
    for (int s_i = 0; s_i < 4; ++s_i) {
      const int j = int(lane) + s_i * 32;
      const float w = (ls[s_i] > 0.0f) ? metal::exp2(ms[s_i] - M) : 0.0f;
      if (j < NS) wts[j] = w;
      Z += w * ls[s_i];
    }
    Z = simd_sum(Z);
    if (lane == 0u) zsum[0] = Z;
  }
  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
  const device float* pa = pacc + pbase * BD + d;
  float a[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  for (int j = 0; j < NS; ++j) a[j & 3] = fma(wts[j], pa[(long)j * BD], a[j & 3]);
  const float denom = zsum[0];
  out[((long)hq * (long)qL + (long)s) * BD + d] = (denom > 0.0f) ? T(((a[0] + a[1]) + (a[2] + a[3])) / denom) : T(0.0f);
  return;
}

float M = -INFINITY;
for (int j = 0; j < NS; ++j) {
  if (pml[(pbase + j) * 2 + 1] > 0.0f) M = metal::max(M, pml[(pbase + j) * 2]);
}
float Z = 0.0f;
float acc = 0.0f;
for (int j = 0; j < NS; ++j) {
  const float lj = pml[(pbase + j) * 2 + 1];
  if (lj <= 0.0f) continue;
  const float w = metal::exp2(pml[(pbase + j) * 2] - M);
  Z += w * lj;
  acc += w * pacc[(pbase + j) * BD + d];
}
out[((long)hq * (long)qL + (long)s) * BD + d] = (Z > 0.0f) ? T(acc / Z) : T(0.0f);

#elif QSA_KERNEL == 12

// NAX 16x32x128 INT8 QSA block score (K12v2):
//   Q_Q [1, 4, rows, 128] int8, Q_S [4 * rows] f32, POOL_Q [1, nb, 128] int8, POOL_S [nb] f32,
//   PARAMS [8] int32 ({offset, ratio, ...}) -> OUT [1, rows, nb] OUT_T (float or half).
constexpr uint NSG = (uint)NSGVAL;
constexpr uint TGN = NSG * 32u;
constexpr uint PREF_N = 256u / TGN;
static_assert(256u % TGN == 0u, "TGN");
constexpr bool K12_DB = (K12_MODE == 2);
constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
    16, 32, 128, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;
threadgroup int8_t tile[K12_DB ? 2 : 1][32 * 128];
threadgroup float ps_tile[K12_DB ? 1 : 1][32];

const uint q_tot_rows = (uint)Q_Q_shape[2];
const uint q_row_off = (uint)PARAMS[2];
const uint nb = (PARAMS[3] > 0) ? (uint)PARAMS[3] : (uint)POOL_Q_shape[1];
const uint rows = (PARAMS[4] > 0) ? (uint)PARAMS[4] : q_tot_rows;
const uint tid = thread_position_in_threadgroup.x;
const uint sg = tid / 32u;
const uint lane = tid % 32u;
const uint rg = threadgroup_position_in_grid.y;
const uint gsh = threadgroup_position_in_grid.x;
const uint NSH = (uint)threadgroups_per_grid.x;
const uint nslab = (nb + 31u) / 32u;
const uint tg_qrow0 = rg * (NSG * 16u);
const uint qrow0 = tg_qrow0 + sg * 16u;
const long causal_off = (long)PARAMS[0];
const long causal_ratio = (long)PARAMS[1];
const long tg_causal_lim = causal_off + (long)(tg_qrow0 + NSG * 16u);
const long sg_causal_lim = causal_off + (long)(qrow0 + 16u);

const short qid = lane >> 2;
const short fm = (qid & 4) | ((lane >> 1) & 3);
const short fn = ((qid & 2) | (lane & 1)) * 4;
const uint qr0 = qrow0 + uint(fm);
const uint qr1 = qrow0 + uint(fm + 8);

float qs[4][2];
#pragma clang loop unroll(full)
for (short h = 0; h < 4; ++h) {
  qs[h][0] = (qr0 < rows) ? Q_S[(size_t)h * q_tot_rows + (q_row_off + qr0)] : 0.0f;
  qs[h][1] = (qr1 < rows) ? Q_S[(size_t)h * q_tot_rows + (q_row_off + qr1)] : 0.0f;
}

tensor<threadgroup int8_t, extents<int, 128, 32>, tensor_inline> Pt0(
    tile[0], extents<int, 128, 32>(), array<int, 2>({1, 128}));
tensor<threadgroup int8_t, extents<int, 128, 32>, tensor_inline> Pt1(
    tile[K12_DB ? 1 : 0], extents<int, 128, 32>(), array<int, 2>({1, 128}));
auto p_sl0 = Pt0.template slice<128, 32>(0, 0);
auto p_sl1 = Pt1.template slice<128, 32>(0, 0);

auto qA = op.template get_left_input_cooperative_tensor<int8_t, int8_t, int32_t>();
auto ct_c = op.template get_destination_cooperative_tensor<
    metal::remove_addrspace_t<decltype(qA)>, decltype(p_sl0), int32_t>();
constexpr short SC = 16;
const int rem_r = (qrow0 < rows) ? int(rows - qrow0) : 0;

uint4 pool_pref[PREF_N];
float ps_pref = 0.0f;
if (gsh < nslab) {
  const uint n0_init = gsh * 32u;
  if (!(causal_ratio > 0L && (long)n0_init * causal_ratio >= tg_causal_lim)) {
    #pragma clang loop unroll(full)
    for (uint k = 0u; k < PREF_N; ++k) {
      const uint idx = tid + k * TGN;
      const uint n_idx = idx >> 3;
      const uint k_off = (idx & 7u) * 16u;
      pool_pref[k] = ((n0_init + n_idx) < nb)
          ? *(const device uint4*)(POOL_Q + (size_t)(n0_init + n_idx) * 128ul + k_off)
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
  if (causal_ratio > 0L && (long)n0 * causal_ratio >= tg_causal_lim) break;

  const uint sb = K12_DB ? (iter_sl & 1u) : 0u;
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
    if (!(causal_ratio > 0L && (long)next_n0 * causal_ratio >= tg_causal_lim)) {
      #pragma clang loop unroll(full)
      for (uint k = 0u; k < PREF_N; ++k) {
        const uint idx = tid + k * TGN;
        const uint n_idx = idx >> 3;
        const uint k_off = (idx & 7u) * 16u;
        pool_pref[k] = ((next_n0 + n_idx) < nb)
            ? *(const device uint4*)(POOL_Q + (size_t)(next_n0 + n_idx) * 128ul + k_off)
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
  if (causal_ratio > 0L && (long)n0 * causal_ratio >= sg_causal_lim) continue;

  float acc[SC];
  #pragma clang loop unroll(full)
  for (short e = 0; e < SC; ++e) acc[e] = 0.0f;

  const uint c0_loc = (uint)fn;
  const uint c1_loc = c0_loc + 16u;
  const uint c0 = n0 + c0_loc;
  const uint c1 = n0 + c1_loc;
  float ps0[4], ps1[4];
  #pragma clang loop unroll(full)
  for (short j = 0; j < 4; ++j) {
    if constexpr (K12_DB) {
      ps0[j] = (c0 + (uint)j < nb) ? POOL_S[c0 + (uint)j] : 0.0f;
      ps1[j] = (c1 + (uint)j < nb) ? POOL_S[c1 + (uint)j] : 0.0f;
    } else {
      ps0[j] = ps_tile[0][c0_loc + (uint)j];
      ps1[j] = ps_tile[0][c1_loc + (uint)j];
    }
  }

  #pragma clang loop unroll(full)
  for (short h = 0; h < 4; ++h) {
    tensor<device int8_t, dextents<int, 2>, tensor_inline> Qt(
        (device int8_t*)Q_Q + ((size_t)h * q_tot_rows + (q_row_off + qrow0)) * 128ul, dextents<int, 2>(128, rem_r));
    auto q_sl = Qt.template slice<128, 16>(0, 0);
    qA.load(q_sl);
    if constexpr (K12_DB) {
      if (sb == 0u) op.run(qA, p_sl0, ct_c);
      else op.run(qA, p_sl1, ct_c);
    } else {
      op.run(qA, p_sl0, ct_c);
    }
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
        *(device vec<OUT_T, 4>*)(OUT + (ulong)qr * (ulong)nb + c0) = vec<OUT_T, 4>(
            OUT_T(acc[i * 4]), OUT_T(acc[i * 4 + 1]), OUT_T(acc[i * 4 + 2]), OUT_T(acc[i * 4 + 3]));
        *(device vec<OUT_T, 4>*)(OUT + (ulong)qr * (ulong)nb + c1) = vec<OUT_T, 4>(
            OUT_T(acc[8 + i * 4]), OUT_T(acc[8 + i * 4 + 1]), OUT_T(acc[8 + i * 4 + 2]), OUT_T(acc[8 + i * 4 + 3]));
      } else {
        #pragma clang loop unroll(full)
        for (short j = 0; j < 4; ++j) {
          if (c0 + (uint)j < nb) OUT[(ulong)qr * (ulong)nb + c0 + (uint)j] = OUT_T(acc[i * 4 + j]);
          if (c1 + (uint)j < nb) OUT[(ulong)qr * (ulong)nb + c1 + (uint)j] = OUT_T(acc[8 + i * 4 + j]);
        }
      }
    }
  }
}

#elif QSA_KERNEL == 13

// Per-channel |max| V int8 quantization (D=256) for strided KV cache [1, KVH, kL, 256] -> contiguous int8 [1, KVH, kL, 256].
// Inputs: v [1, KVH, kL, 256] T (strided via v_strides), vm [1, KVH, 256] float32. Outputs: vi [1, KVH, kL, 256] int8.
const int KVH = v_shape[1];
const int L = v_shape[2];
const int r = int(thread_position_in_grid.x) / 32;
if (r >= KVH * L) return;
const int h = r / L;
const int l = r - h * L;
const uint lane = thread_index_in_simdgroup;
const int c0 = int(lane) * 8;
const device float* vm_ptr = vm + (size_t)h * vm_strides[1];
const float4 sc0 = float4(
    metal::max(vm_ptr[(size_t)(c0 + 0) * vm_strides[2]], 1e-20f),
    metal::max(vm_ptr[(size_t)(c0 + 1) * vm_strides[2]], 1e-20f),
    metal::max(vm_ptr[(size_t)(c0 + 2) * vm_strides[2]], 1e-20f),
    metal::max(vm_ptr[(size_t)(c0 + 3) * vm_strides[2]], 1e-20f)) / 127.0f;
const float4 sc1 = float4(
    metal::max(vm_ptr[(size_t)(c0 + 4) * vm_strides[2]], 1e-20f),
    metal::max(vm_ptr[(size_t)(c0 + 5) * vm_strides[2]], 1e-20f),
    metal::max(vm_ptr[(size_t)(c0 + 6) * vm_strides[2]], 1e-20f),
    metal::max(vm_ptr[(size_t)(c0 + 7) * vm_strides[2]], 1e-20f)) / 127.0f;

const size_t v_off = (size_t)h * v_strides[1] + (size_t)l * v_strides[2];
const long sv_d = v_strides[3];
float4 x0, x1;
if (sv_d == 1 && ((reinterpret_cast<ulong>(v + v_off + c0)) & 7ul) == 0) {
  x0 = float4(*(const device vec<T, 4>*)(v + v_off + c0));
  x1 = float4(*(const device vec<T, 4>*)(v + v_off + c0 + 4));
} else {
  for (int i = 0; i < 4; ++i) {
    x0[i] = float(v[v_off + (size_t)(c0 + i) * sv_d]);
    x1[i] = float(v[v_off + (size_t)(c0 + 4 + i) * sv_d]);
  }
}
const char4 c_lo = char4(metal::clamp(int4(metal::rint(x0 / sc0)), int4(-127), int4(127)));
const char4 c_hi = char4(metal::clamp(int4(metal::rint(x1 / sc1)), int4(-127), int4(127)));
*(device uint2*)(vi + (size_t)r * 256ul + (size_t)c0) = uint2(as_type<uint>(c_lo), as_type<uint>(c_hi));

#elif QSA_KERNEL == 14

// NAX INT8 QK + Hoisted Q + INT8 16x64x32 PV sparse flash-attention prefill (hd=256, ratio=4, gqa<=16).
// Inputs: q_q [1, hq, qL, 256] int8, q_s [hq * qL] f32, k_q [1, hkv, kL, 256] int8, k_s [hkv * kL] f32,
//         v_q [1, hkv, kL, 256] int8, vm [1, hkv, 256] f32, blocks [1, qL, KB] int32, params [8] int32.
constexpr int D = 256;
constexpr int CH_DIM = 64;
constexpr int PV_K = 32;
constexpr float LOG127 = 6.98868468677f;

struct K14Smem4 {
  union {
    int8_t kv[32 * 64];              // 2,048 B (32 tokens x 64 dims)
    half xchg_h[32 * 16];            // 1,024 B (overlaps ONLY this SG's kv)
    int8_t q_stage[16 * 128];        // 2,048 B (overlaps ONLY this SG's kv)
  } sg[2];                           // 4,096 B
  float ks_t[2][32];                 //   256 B
  int kpos_t[2][32];                 //   256 B
  uchar kvis[2][32];                 //    64 B
};                                   // Total: 4,672 B <= 8,192 B
struct K14Smem8 {
  int8_t kv[2][32 * 128];            // 8,192 B (2 SGs x 32x128 B)
  int32_t xchg[2][32 * 8];           // 2,048 B (2 SGs x 32 lanes x 8 ints)
  float ks_t[2][32];                 //   256 B
  uchar kvis[2][32];                 //    64 B
  int kpos_t[2][32];                 //   256 B
};                                   // Total: 10,816 B <= 16,384 B
struct K14Smem6 {
  int8_t q_smem[2][16 * 128];        // 4,096 B (q_lo[16*128], q_hi[16*128])
  int8_t kv_smem[32 * 128];          // 4,096 B (reused for K_lo, K_hi, V_lo, V_hi)
};                                   // Total: 8,192 B per SG
struct K14Smem16 {
  struct {
    int8_t kv[2][32 * CH_DIM];
  } stg[2];                          // 8,192 B
  int32_t xchg_i[1][2][32 * 16];     // 4,096 B
  float ks_t[2][32];                 //   256 B
  uchar kvis[2][32];                 //    64 B
  int kpos_t[2][32];                 //   256 B
};                                   // Total: 12,864 B <= 16,384 B
static_assert(sizeof(K14Smem4) == 4672u && (sizeof(K14Smem4) % 16u) == 0u, "SMEM4");
static_assert(sizeof(K14Smem6) == 8192u && (sizeof(K14Smem6) % 16u) == 0u, "SMEM6");
static_assert(K14_NSG == 1 || K14_NSG == 2, "K14_NSG must be 1 or 2");
static_assert((K14_MODE != 6) || (uint(K14_NSG) * sizeof(K14Smem6) <= 16384u), "SMEM6 <= 16KB");
static_assert(sizeof(K14Smem8) == 10816u && (sizeof(K14Smem8) % 16u) == 0u, "SMEM8");
static_assert(sizeof(K14Smem16) == 12864u && (sizeof(K14Smem16) % 16u) == 0u, "SMEM16");
constexpr uint K14_SMEM_BYTES = (GQA > 8) ? sizeof(K14Smem16)
    : ((K14_MODE == 6) ? (uint(K14_NSG) * sizeof(K14Smem6))
        : ((K14_MODE == 2) ? sizeof(K14Smem8)
            : ((K14_MODE == 4) ? sizeof(K14Smem4)
                : ((K14_MODE == 9) ? 6400u
                    : ((K14_MODE == 10) ? 4608u
                        : ((K14_MODE == 3 || K14_MODE == 5 || K14_MODE == 7 || K14_MODE == 8 || K14_MODE == 11 || K14_MODE == 12) ? 4352u : 4096u))))));
threadgroup uint4 sm_raw[K14_SMEM_BYTES / 16u];
threadgroup auto& sm4 = *(threadgroup K14Smem4*)sm_raw;
threadgroup auto& sm8 = *(threadgroup K14Smem8*)sm_raw;
threadgroup auto& sm16 = *(threadgroup K14Smem16*)sm_raw;

if constexpr (GQA <= 8) {
// 2-SG-per-query (D/2 = 128 per SG), BK = 32 (8 blocks/step), 16x32x128 QK + 2x(16x64x32) PV.
// Contiguous 128B KV loads, V_hi overlapped with tg_barrier + softmax, 10,816 B SMEM <= 16,384 B.
constexpr int SB = (K14_MODE == 10) ? 16 : 8;
const int qL = q_q_shape[2];
const ushort dh = simdgroup_index_in_threadgroup;
const int tg_x = (K14_GRID_MODE == 1)
    ? (int(threadgroup_position_in_grid.y) * 16 + int(threadgroup_position_in_grid.x))
    : int(threadgroup_position_in_grid.x);
const int tq = (K14_MODE == 6)
    ? (tg_x * K14_NSG + int(dh))
    : tg_x;
if ((K14_MODE == 6 || K14_GRID_MODE == 1) && tq >= qL) return;
const int kvh = (K14_GRID_MODE == 1)
    ? int(threadgroup_position_in_grid.z)
    : int(threadgroup_position_in_grid.y);
const ushort lane = thread_index_in_simdgroup;
const short qid = lane >> 2;
const short fm = (qid & 4) | ((lane >> 1) & 3);
const short fn = ((qid & 2) | (lane & 1)) * 4;

const int offset = params[0];
const int kL = params[2];
const int KB = params[3];
const float scale2 = as_type<float>(params[4]) * 1.44269504088896340736f;

const int p = offset + tq;
const int complete = (p + 1 > 0) ? ((p + 1) >> 2) : 0;
const int tok_end = metal::min(p + 1, kL);
const int ntail = (tok_end > (complete << 2)) ? (tok_end - (complete << 2)) : 0;

const long bl_off = (long)tq * blocks_strides[1];
const long bl_s2 = blocks_strides[2];
int lo_b = 0;
int hi_b = KB;
while (lo_b < hi_b) {
  const int mid_b = (lo_b + hi_b) >> 1;
  if (blocks[bl_off + (long)mid_b * bl_s2] != 0x7fffffff) {
    lo_b = mid_b + 1;
  } else {
    hi_b = mid_b;
  }
}
const int nsel = lo_b;
const int U = (tok_end > 0) ? (nsel + (ntail > 0 ? 1 : 0)) : 0;
const int nsteps = (U + SB - 1) / SB;

const bool r0_ok = fm < GQA;
const int h0 = kvh * GQA + (r0_ok ? fm : 0);
const float qs0_sc = r0_ok ? (q_s[(size_t)h0 * (size_t)qL + (size_t)tq] * scale2) : 0.0f;

if constexpr (K14_MODE == 6) {
  // Single-SG per query (execution_simdgroup), ZERO threadgroup_barriers in the entire kernel:
  // 2x 16x32x128 QK + 2x 16x128x32 PV directly from per-SG 8 KB SMEM (q_smem[4KB] + kv_smem[4KB]).
  threadgroup K14Smem6* sm6_arr = (threadgroup K14Smem6*)sm_raw;
  threadgroup K14Smem6& sm6 = sm6_arr[dh];

  constexpr auto qk_desc = mpp::tensor_ops::matmul2d_descriptor(
      16, 32, 128, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
  constexpr auto qk_acc_desc = mpp::tensor_ops::matmul2d_descriptor(
      16, 32, 128, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
  mpp::tensor_ops::matmul2d<qk_desc, metal::execution_simdgroup> qk_op;
  mpp::tensor_ops::matmul2d<qk_acc_desc, metal::execution_simdgroup> qk_op_acc;

  tensor<threadgroup int8_t, extents<int, 128, 16>, tensor_inline> Qt0(
      sm6.q_smem[0], extents<int, 128, 16>(), array<int, 2>({1, 128}));
  tensor<threadgroup int8_t, extents<int, 128, 16>, tensor_inline> Qt1(
      sm6.q_smem[1], extents<int, 128, 16>(), array<int, 2>({1, 128}));
  tensor<threadgroup int8_t, extents<int, 128, 32>, tensor_inline> Kt(
      sm6.kv_smem, extents<int, 128, 32>(), array<int, 2>({1, 128}));
  auto q_sl0 = Qt0.template slice<128, 16>(0, 0);
  auto q_sl1 = Qt1.template slice<128, 16>(0, 0);
  auto k_sl = Kt.template slice<128, 32>(0, 0);

  constexpr auto pv_desc = mpp::tensor_ops::matmul2d_descriptor(
      16, 128, 32, false, false, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
  mpp::tensor_ops::matmul2d<pv_desc, metal::execution_simdgroup> pv_op;
  tensor<threadgroup int8_t, extents<int, 128, 32>, tensor_inline> Vt(
      sm6.kv_smem, extents<int, 128, 32>(), array<int, 2>({1, 128}));
  auto v_sl = Vt.template slice<128, 32>(0, 0);
  auto pa_ct = pv_op.template get_left_input_cooperative_tensor<int8_t, int8_t, int32_t>();

  float of[64];
  #pragma clang loop unroll(full)
  for (short i = 0; i < 64; ++i) of[i] = 0.0f;
  float max_s = -FLT_MAX;
  float sum_s = 0.0f;

  // Load Q [GQA, 256] once into q_smem[0] (D[0..127]) and q_smem[1] (D[128..255]); zero rows GQA..15.
  {
    const int row_q = int(lane >> 3);
    const int col_q = int(lane & 7) * 16;
    #pragma clang loop unroll(full)
    for (int q_grp = 0; q_grp < 4; ++q_grp) {
      const int qr = q_grp * 4 + row_q;
      uint4 qv0 = uint4(0);
      uint4 qv1 = uint4(0);
      if (qr < GQA) {
        const int hq_r = kvh * GQA + qr;
        const size_t qoff = ((size_t)hq_r * (size_t)qL + (size_t)tq) * 256ul + (size_t)col_q;
        qv0 = *(const device uint4*)(q_q + qoff);
        qv1 = *(const device uint4*)(q_q + qoff + 128ul);
      }
      *(threadgroup uint4*)(sm6.q_smem[0] + qr * 128 + col_q) = qv0;
      *(threadgroup uint4*)(sm6.q_smem[1] + qr * 128 + col_q) = qv1;
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
  }

  if (nsteps > 0) {
    const size_t kq_head_base = (size_t)kvh * (size_t)kL * 256ul;
    const size_t ks_head_base = (size_t)kvh * (size_t)kL;
    const int row_l = int(lane >> 3);
    const int c_off = int(lane & 7) * 16;
    const device int8_t* kq_base = k_q + kq_head_base + (size_t)c_off;
    const device int8_t* vq_base = v_q + kq_head_base + (size_t)c_off;
    const device float* ks_base = k_s + ks_head_base;

    int kp_load[8];
    float4 ks_v0 = float4(0.0f);
    float4 ks_v1 = float4(0.0f);
    uchar vis_m0 = 0;
    uchar vis_m1 = 0;

    auto load_step_meta = [&](int step_idx) {
      int b_id_lane = 0;
      int nvis_lane = 0;
      if (lane < 8u) {
        const int u = step_idx * SB + int(lane);
        if (u < nsel) {
          b_id_lane = blocks[bl_off + (long)u * bl_s2];
          nvis_lane = metal::clamp(tok_end - b_id_lane * 4, 0, 4);
        } else if (u < U) {
          b_id_lane = complete;
          nvis_lane = ntail;
        }
      }
      const int u_tok = int(lane >> 2);
      const int j_tok = int(lane & 3);
      const int bid_tok = simd_shuffle(b_id_lane, ushort(u_tok));
      const int nvis_tok = simd_shuffle(nvis_lane, ushort(u_tok));
      const int raw_tok = bid_tok * 4 + j_tok;
      const int vis_tok = (j_tok < nvis_tok && raw_tok >= 0 && raw_tok < kL) ? 1 : 0;
      const int kp_tok = metal::clamp(raw_tok, 0, kL - 1);
      const float ks_tok = (vis_tok != 0) ? ks_base[kp_tok] : 0.0f;

      #pragma clang loop unroll(full)
      for (int p_i = 0; p_i < 8; ++p_i) {
        kp_load[p_i] = simd_shuffle(kp_tok, ushort(p_i * 4 + row_l));
      }
      vis_m0 = 0;
      vis_m1 = 0;
      #pragma clang loop unroll(full)
      for (short j = 0; j < 4; ++j) {
        const ushort l0 = ushort(int(fn) + int(j));
        const ushort l1 = ushort(16 + int(fn) + int(j));
        ks_v0[j] = simd_shuffle(ks_tok, l0);
        ks_v1[j] = simd_shuffle(ks_tok, l1);
        if (simd_shuffle(vis_tok, l0) != 0) vis_m0 |= uchar(1 << j);
        if (simd_shuffle(vis_tok, l1) != 0) vis_m1 |= uchar(1 << j);
      }
    };

    load_step_meta(0);
    uint4 pref[8];
    #pragma clang loop unroll(full)
    for (int p_i = 0; p_i < 8; ++p_i) {
      pref[p_i] = *(const device uint4*)(kq_base + (size_t)kp_load[p_i] * 256ul);
    }

    for (int step = 0; step < nsteps; ++step) {
      const bool has_next = (step + 1) < nsteps;

      float fac = 1.0f;
      float bs = 0.0f;
      {
        auto s_ct = qk_op.template get_destination_cooperative_tensor<
            decltype(q_sl0), decltype(k_sl), int32_t>();

        // 1) Store K_lo into kv_smem, prefetch K_hi, run 16x32x128 QK (multiply).
        #pragma clang loop unroll(full)
        for (int p_i = 0; p_i < 8; ++p_i) {
          *(threadgroup uint4*)(sm6.kv_smem + (p_i * 4 + row_l) * 128 + c_off) = pref[p_i];
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (int p_i = 0; p_i < 8; ++p_i) {
          pref[p_i] = *(const device uint4*)(kq_base + (size_t)kp_load[p_i] * 256ul + 128ul);
        }
        qk_op.run(q_sl0, k_sl, s_ct);
        simdgroup_barrier(mem_flags::mem_threadgroup);

        // 2) Store K_hi into kv_smem, prefetch V_lo, run 16x32x128 QK (multiply_accumulate).
        #pragma clang loop unroll(full)
        for (int p_i = 0; p_i < 8; ++p_i) {
          *(threadgroup uint4*)(sm6.kv_smem + (p_i * 4 + row_l) * 128 + c_off) = pref[p_i];
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (int p_i = 0; p_i < 8; ++p_i) {
          pref[p_i] = *(const device uint4*)(vq_base + (size_t)kp_load[p_i] * 256ul);
        }
        qk_op_acc.run(q_sl1, k_sl, s_ct);
        simdgroup_barrier(mem_flags::mem_threadgroup);

        // Store V_lo into kv_smem and prefetch V_hi before softmax so V_hi hides behind softmax.
        #pragma clang loop unroll(full)
        for (int p_i = 0; p_i < 8; ++p_i) {
          *(threadgroup uint4*)(sm6.kv_smem + (p_i * 4 + row_l) * 128 + c_off) = pref[p_i];
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (int p_i = 0; p_i < 8; ++p_i) {
          pref[p_i] = *(const device uint4*)(vq_base + (size_t)kp_load[p_i] * 256ul + 128ul);
        }

        // 3) Online softmax directly on s_ct registers (zero SMEM exchange).
        float4 sc0, sc1;
        {
          const float4 sc0_b = qs0_sc * ks_v0;
          const float4 sc1_b = qs0_sc * ks_v1;
          #pragma clang loop unroll(full)
          for (short j = 0; j < 4; ++j) {
            sc0[j] = (((vis_m0 >> j) & 1) != 0 && r0_ok) ? (float(s_ct[j]) * sc0_b[j]) : -INFINITY;
            sc1[j] = (((vis_m1 >> j) & 1) != 0 && r0_ok) ? (float(s_ct[8 + j]) * sc1_b[j]) : -INFINITY;
          }
        }
        const float4 m4 = max(sc0, sc1);
        float mb = max(max(m4[0], m4[1]), max(m4[2], m4[3]));
        mb = max(mb, simd_shuffle_xor(mb, ushort(1)));
        mb = max(mb, simd_shuffle_xor(mb, ushort(8)));
        const bool mb_ok = (mb > -1e30f && metal::isfinite(mb));
        const float mn = max(max_s, mb);
        fac = (max_s == -FLT_MAX || mn == -FLT_MAX) ? 0.0f : fast::exp2(max_s - mn);
        bs = (!mb_ok || mn == -FLT_MAX) ? 0.0f : fast::exp2(mb - mn);
        const float off = mb_ok ? (LOG127 - mb) : -100.0f;
        const float4 f0 = (mb_ok && r0_ok) ? float4(
            metal::isfinite(sc0[0]) ? fast::exp2(sc0[0] + off) : 0.0f,
            metal::isfinite(sc0[1]) ? fast::exp2(sc0[1] + off) : 0.0f,
            metal::isfinite(sc0[2]) ? fast::exp2(sc0[2] + off) : 0.0f,
            metal::isfinite(sc0[3]) ? fast::exp2(sc0[3] + off) : 0.0f) : float4(0.0f);
        const float4 f1 = (mb_ok && r0_ok) ? float4(
            metal::isfinite(sc1[0]) ? fast::exp2(sc1[0] + off) : 0.0f,
            metal::isfinite(sc1[1]) ? fast::exp2(sc1[1] + off) : 0.0f,
            metal::isfinite(sc1[2]) ? fast::exp2(sc1[2] + off) : 0.0f,
            metal::isfinite(sc1[3]) ? fast::exp2(sc1[3] + off) : 0.0f) : float4(0.0f);
        const int4 iq0 = metal::min(int4(metal::rint(f0)), int4(127));
        const int4 iq1 = metal::min(int4(metal::rint(f1)), int4(127));
        #pragma clang loop unroll(full)
        for (short j = 0; j < 4; ++j) {
          pa_ct[0 + j] = int8_t(iq0[j]);
          pa_ct[4 + j] = int8_t(0);
          pa_ct[8 + j] = int8_t(iq1[j]);
          pa_ct[12 + j] = int8_t(0);
        }
        const int4 r4 = iq0 + iq1;
        int rs_i = (r4[0] + r4[1]) + (r4[2] + r4[3]);
        rs_i += simd_shuffle_xor(rs_i, ushort(1));
        rs_i += simd_shuffle_xor(rs_i, ushort(8));
        max_s = mn;
        sum_s = fma(sum_s, fac, float(rs_i) * bs);
      }

      {
        auto o_ct = pv_op.template get_destination_cooperative_tensor<
            metal::remove_addrspace_t<decltype(pa_ct)>, decltype(v_sl), int32_t>();

        // 4) PV on V_lo -> accumulate into of[0..31].
        pv_op.run(pa_ct, v_sl, o_ct);
        #pragma clang loop unroll(full)
        for (short ch = 0; ch < 8; ++ch) {
          #pragma clang loop unroll(full)
          for (short j = 0; j < 4; ++j) {
            of[ch * 4 + j] = fma(of[ch * 4 + j], fac, float(o_ct[ch * 8 + j]) * bs);
          }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        // 5) Store V_hi into kv_smem, prefetch next step K_lo, PV on V_hi -> accumulate into of[32..63].
        #pragma clang loop unroll(full)
        for (int p_i = 0; p_i < 8; ++p_i) {
          *(threadgroup uint4*)(sm6.kv_smem + (p_i * 4 + row_l) * 128 + c_off) = pref[p_i];
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        if (has_next) {
          load_step_meta(step + 1);
          #pragma clang loop unroll(full)
          for (int p_i = 0; p_i < 8; ++p_i) {
            pref[p_i] = *(const device uint4*)(kq_base + (size_t)kp_load[p_i] * 256ul);
          }
        }
        pv_op.run(pa_ct, v_sl, o_ct);
        #pragma clang loop unroll(full)
        for (short ch = 0; ch < 8; ++ch) {
          #pragma clang loop unroll(full)
          for (short j = 0; j < 4; ++j) {
            of[32 + ch * 4 + j] = fma(of[32 + ch * 4 + j], fac, float(o_ct[ch * 8 + j]) * bs);
          }
        }
        if (has_next) {
          simdgroup_barrier(mem_flags::mem_threadgroup);
        }
      }
    }
  }

  if (r0_ok) {
    const float rr = (sum_s > 0.0f) ? (1.0f / (127.0f * sum_s)) : 0.0f;
    const device float* vm_ptr = vm + (size_t)kvh * vm_strides[1];
    device T* o_ptr = (device T*)out + ((long)h0 * (long)qL + (long)tq) * D;
    #pragma clang loop unroll(full)
    for (short ch = 0; ch < 16; ++ch) {
      const int col = ch * 16 + int(fn);
      vec<T, 4> w_out;
      #pragma clang loop unroll(full)
      for (short j = 0; j < 4; ++j) {
        const float vm_c = metal::max(vm_ptr[(size_t)(col + j) * vm_strides[2]], 1e-20f);
        w_out[j] = T(of[ch * 4 + j] * (vm_c * rr));
      }
      *(device vec<T, 4>*)(o_ptr + col) = w_out;
    }
  }
} else if constexpr (K14_MODE == 4) {
  // 2-SG SMEM-staged coalesced uint4 gather (4,672 B <= 8 KB total SMEM):
  // 2x 16x32x64 QK + 2x 16x64x32 PV directly from SMEM tensors (zero kb_ct/vb_ct VGPRs, zero merge-sort).
  constexpr int DH_DIM_4 = 128;
  constexpr int OC_4 = 32;
  constexpr float XCHG_SCALE = 1.0f / 64.0f;
  constexpr float XCHG_INV = 64.0f;

  constexpr auto qk_desc = mpp::tensor_ops::matmul2d_descriptor(
      16, 32, 64, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
  constexpr auto qk_acc_desc = mpp::tensor_ops::matmul2d_descriptor(
      16, 32, 64, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
  mpp::tensor_ops::matmul2d<qk_desc, metal::execution_simdgroup> qk_op;
  mpp::tensor_ops::matmul2d<qk_acc_desc, metal::execution_simdgroup> qk_op_acc;
  tensor<threadgroup int8_t, extents<int, 128, 16>, tensor_inline> Qt(
      sm4.sg[dh].q_stage, extents<int, 128, 16>(), array<int, 2>({1, 128}));
  tensor<threadgroup int8_t, extents<int, 64, 32>, tensor_inline> Kt(
      sm4.sg[dh].kv, extents<int, 64, 32>(), array<int, 2>({1, 64}));
  auto q_sl0 = Qt.template slice<64, 16>(0, 0);
  auto q_sl1 = Qt.template slice<64, 16>(64, 0);
  auto k_sl = Kt.template slice<64, 32>(0, 0);
  auto qa_ct0 = qk_op.template get_left_input_cooperative_tensor<int8_t, int8_t, int32_t>();
  auto qa_ct1 = qk_op.template get_left_input_cooperative_tensor<int8_t, int8_t, int32_t>();
  auto s_ct = qk_op.template get_destination_cooperative_tensor<
      metal::remove_addrspace_t<decltype(qa_ct0)>, decltype(k_sl), int32_t>();

  constexpr auto pv_desc = mpp::tensor_ops::matmul2d_descriptor(
      16, 64, 32, false, false, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
  mpp::tensor_ops::matmul2d<pv_desc, metal::execution_simdgroup> pv_op;
  tensor<threadgroup int8_t, extents<int, 64, 32>, tensor_inline> Vt(
      sm4.sg[dh].kv, extents<int, 64, 32>(), array<int, 2>({1, 64}));
  auto v_sl = Vt.template slice<64, 32>(0, 0);
  auto pa_ct = pv_op.template get_left_input_cooperative_tensor<int8_t, int8_t, int32_t>();
  auto o_ct = pv_op.template get_destination_cooperative_tensor<
      metal::remove_addrspace_t<decltype(pa_ct)>, decltype(v_sl), int32_t>();

  float of[OC_4];
  #pragma clang loop unroll(full)
  for (short i = 0; i < OC_4; ++i) of[i] = 0.0f;
  float max_s = -FLT_MAX;
  float sum_s = 0.0f;

  {
    const int row_q = int(lane >> 3);
    const int col_q = int(lane & 7) * 16;
    #pragma clang loop unroll(full)
    for (int q_grp = 0; q_grp < 4; ++q_grp) {
      const int qr = q_grp * 4 + row_q;
      uint4 qv = uint4(0);
      if (qr < GQA) {
        const int hq_r = kvh * GQA + qr;
        const size_t qoff = ((size_t)hq_r * (size_t)qL + (size_t)tq) * 256ul + (size_t)(dh * DH_DIM_4 + col_q);
        qv = *(const device uint4*)(q_q + qoff);
      }
      *(threadgroup uint4*)(sm4.sg[dh].q_stage + qr * DH_DIM_4 + col_q) = qv;
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    qa_ct0.load(q_sl0);
    qa_ct1.load(q_sl1);
    simdgroup_barrier(mem_flags::mem_threadgroup);
  }

  if (nsteps > 0) {
    const size_t kq_head_base = (size_t)kvh * (size_t)kL * 256ul + (size_t)(dh * DH_DIM_4);
    const size_t ks_head_base = (size_t)kvh * (size_t)kL;
    const int row_l = int(lane >> 2);
    const int c_off = int(lane & 3) * 16;
    const device int8_t* kq_base = k_q + kq_head_base + (size_t)c_off;
    const device int8_t* vq_base = v_q + kq_head_base + (size_t)c_off;
    const device float* ks_base = k_s + ks_head_base;

    auto load_meta_tok_4 = [&](int step_idx, int tok, thread int& kp_out, thread uchar& vis_out, thread float& ks_out) {
      const int u = step_idx * SB + (tok >> 2);
      const int j = tok & 3;
      int k_pos = 0;
      uchar vis_mask = 0;
      if (kL > 0 && u < U) {
        int b_id = 0;
        int nvis_u = 0;
        if (u < nsel) {
          b_id = blocks[bl_off + (long)u * bl_s2];
          nvis_u = metal::clamp(tok_end - b_id * 4, 0, 4);
        } else {
          b_id = complete;
          nvis_u = ntail;
        }
        const int raw = b_id * 4 + j;
        if (raw >= 0 && raw < kL && j < nvis_u) vis_mask = 1;
        k_pos = metal::clamp(raw, 0, kL - 1);
      }
      ks_out = (vis_mask != 0) ? ks_base[k_pos] : 0.0f;
      vis_out = vis_mask;
      kp_out = k_pos;
    };

    if (dh == 0u) {
      int kp0 = 0;
      uchar vis0 = 0;
      float ks0 = 0.0f;
      load_meta_tok_4(0, int(lane), kp0, vis0, ks0);
      sm4.ks_t[0][lane] = ks0;
      sm4.kvis[0][lane] = vis0;
      sm4.kpos_t[0][lane] = kp0;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int pos_cur[4];
    uint4 k_pref[4];
    #pragma clang loop unroll(full)
    for (int p_i = 0; p_i < 4; ++p_i) {
      pos_cur[p_i] = sm4.kpos_t[0][p_i * 8 + row_l];
      k_pref[p_i] = *(const device uint4*)(kq_base + (size_t)pos_cur[p_i] * 256ul);
    }

    for (int step = 0; step < nsteps; ++step) {
      const int cur_sb = step & 1;
      const int next_sb = cur_sb ^ 1;
      const bool has_next = (step + 1) < nsteps;

      #pragma clang loop unroll(full)
      for (int p_i = 0; p_i < 4; ++p_i) {
        const int tok = p_i * 8 + row_l;
        *(threadgroup uint4*)(sm4.sg[dh].kv + tok * 64 + c_off) = k_pref[p_i];
      }
      simdgroup_barrier(mem_flags::mem_threadgroup);

      #pragma clang loop unroll(full)
      for (int p_i = 0; p_i < 4; ++p_i) {
        k_pref[p_i] = *(const device uint4*)(kq_base + (size_t)pos_cur[p_i] * 256ul + 64ul);
      }
      qk_op.run(qa_ct0, k_sl, s_ct);
      simdgroup_barrier(mem_flags::mem_threadgroup);

      #pragma clang loop unroll(full)
      for (int p_i = 0; p_i < 4; ++p_i) {
        const int tok = p_i * 8 + row_l;
        *(threadgroup uint4*)(sm4.sg[dh].kv + tok * 64 + c_off) = k_pref[p_i];
      }
      simdgroup_barrier(mem_flags::mem_threadgroup);

      uint4 v_pref[4];
      #pragma clang loop unroll(full)
      for (int p_i = 0; p_i < 4; ++p_i) {
        v_pref[p_i] = *(const device uint4*)(vq_base + (size_t)pos_cur[p_i] * 256ul);
      }
      int kp_n = 0;
      uchar vis_n = 0;
      float ks_n = 0.0f;
      if (dh == 0u && has_next) {
        load_meta_tok_4(step + 1, int(lane), kp_n, vis_n, ks_n);
      }
      qk_op_acc.run(qa_ct1, k_sl, s_ct);
      simdgroup_barrier(mem_flags::mem_threadgroup);

      {
        threadgroup half* mine = sm4.sg[dh].xchg_h + lane * 16;
        *(threadgroup half4*)(mine + 0) = half4(float4(s_ct[0], s_ct[1], s_ct[2], s_ct[3]) * XCHG_SCALE);
        *(threadgroup half4*)(mine + 4) = half4(float4(s_ct[8], s_ct[9], s_ct[10], s_ct[11]) * XCHG_SCALE);
      }
      if (dh == 0u && has_next) {
        sm4.ks_t[next_sb][lane] = ks_n;
        sm4.kvis[next_sb][lane] = vis_n;
        sm4.kpos_t[next_sb][lane] = kp_n;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

      float4 sc0, sc1;
      {
        const threadgroup half* peer_h = sm4.sg[1 - dh].xchg_h + lane * 16;
        const float4 kv4_0 = *(const threadgroup float4*)(sm4.ks_t[cur_sb] + int(fn));
        const float4 kv4_1 = *(const threadgroup float4*)(sm4.ks_t[cur_sb] + 16 + int(fn));
        const float4 sum0_v = float4(s_ct[0], s_ct[1], s_ct[2], s_ct[3]) + float4(*(const threadgroup half4*)(peer_h + 0)) * XCHG_INV;
        const float4 sum1_v = float4(s_ct[8], s_ct[9], s_ct[10], s_ct[11]) + float4(*(const threadgroup half4*)(peer_h + 4)) * XCHG_INV;
        const float4 sc0_b = qs0_sc * kv4_0;
        const float4 sc1_b = qs0_sc * kv4_1;
        #pragma clang loop unroll(full)
        for (short j = 0; j < 4; ++j) {
          const uchar vm0 = sm4.kvis[cur_sb][int(fn) + j];
          const uchar vm1 = sm4.kvis[cur_sb][16 + int(fn) + j];
          sc0[j] = (vm0 != 0 && r0_ok) ? (sum0_v[j] * sc0_b[j]) : -INFINITY;
          sc1[j] = (vm1 != 0 && r0_ok) ? (sum1_v[j] * sc1_b[j]) : -INFINITY;
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

      const float4 m4 = max(sc0, sc1);
      float mb = max(max(m4[0], m4[1]), max(m4[2], m4[3]));
      mb = max(mb, simd_shuffle_xor(mb, ushort(1)));
      mb = max(mb, simd_shuffle_xor(mb, ushort(8)));
      const bool mb_ok = (mb > -1e30f);
      const float mn = max(max_s, mb);
      const float fac = (max_s == -FLT_MAX || mn == -FLT_MAX) ? 0.0f : fast::exp2(max_s - mn);
      const float bs = (!mb_ok || mn == -FLT_MAX) ? 0.0f : fast::exp2(mb - mn);
      const float off = mb_ok ? (LOG127 - mb) : -100.0f;
      const float4 f0 = (mb_ok && r0_ok) ? float4(
          metal::isfinite(sc0[0]) ? fast::exp2(sc0[0] + off) : 0.0f,
          metal::isfinite(sc0[1]) ? fast::exp2(sc0[1] + off) : 0.0f,
          metal::isfinite(sc0[2]) ? fast::exp2(sc0[2] + off) : 0.0f,
          metal::isfinite(sc0[3]) ? fast::exp2(sc0[3] + off) : 0.0f) : float4(0.0f);
      const float4 f1 = (mb_ok && r0_ok) ? float4(
          metal::isfinite(sc1[0]) ? fast::exp2(sc1[0] + off) : 0.0f,
          metal::isfinite(sc1[1]) ? fast::exp2(sc1[1] + off) : 0.0f,
          metal::isfinite(sc1[2]) ? fast::exp2(sc1[2] + off) : 0.0f,
          metal::isfinite(sc1[3]) ? fast::exp2(sc1[3] + off) : 0.0f) : float4(0.0f);
      const int4 iq0 = metal::min(int4(metal::rint(f0)), int4(127));
      const int4 iq1 = metal::min(int4(metal::rint(f1)), int4(127));
      #pragma clang loop unroll(full)
      for (short j = 0; j < 4; ++j) {
        pa_ct[0 + j] = int8_t(iq0[j]);
        pa_ct[4 + j] = int8_t(0);
        pa_ct[8 + j] = int8_t(iq1[j]);
        pa_ct[12 + j] = int8_t(0);
      }
      const int4 r4 = iq0 + iq1;
      int rs_i = (r4[0] + r4[1]) + (r4[2] + r4[3]);
      rs_i += simd_shuffle_xor(rs_i, ushort(1));
      rs_i += simd_shuffle_xor(rs_i, ushort(8));
      max_s = mn;
      sum_s = fma(sum_s, fac, float(rs_i) * bs);

      #pragma clang loop unroll(full)
      for (int p_i = 0; p_i < 4; ++p_i) {
        const int tok = p_i * 8 + row_l;
        *(threadgroup uint4*)(sm4.sg[dh].kv + tok * 64 + c_off) = v_pref[p_i];
      }
      simdgroup_barrier(mem_flags::mem_threadgroup);

      #pragma clang loop unroll(full)
      for (int p_i = 0; p_i < 4; ++p_i) {
        v_pref[p_i] = *(const device uint4*)(vq_base + (size_t)pos_cur[p_i] * 256ul + 64ul);
      }
      pv_op.run(pa_ct, v_sl, o_ct);
      #pragma clang loop unroll(full)
      for (short ch = 0; ch < 4; ++ch) {
        #pragma clang loop unroll(full)
        for (short j = 0; j < 4; ++j) {
          of[ch * 4 + j] = fma(of[ch * 4 + j], fac, float(o_ct[ch * 8 + j]) * bs);
        }
      }
      simdgroup_barrier(mem_flags::mem_threadgroup);

      #pragma clang loop unroll(full)
      for (int p_i = 0; p_i < 4; ++p_i) {
        const int tok = p_i * 8 + row_l;
        *(threadgroup uint4*)(sm4.sg[dh].kv + tok * 64 + c_off) = v_pref[p_i];
      }
      simdgroup_barrier(mem_flags::mem_threadgroup);

      if (has_next) {
        #pragma clang loop unroll(full)
        for (int p_i = 0; p_i < 4; ++p_i) {
          pos_cur[p_i] = sm4.kpos_t[next_sb][p_i * 8 + row_l];
          k_pref[p_i] = *(const device uint4*)(kq_base + (size_t)pos_cur[p_i] * 256ul);
        }
      }
      pv_op.run(pa_ct, v_sl, o_ct);
      #pragma clang loop unroll(full)
      for (short ch = 0; ch < 4; ++ch) {
        #pragma clang loop unroll(full)
        for (short j = 0; j < 4; ++j) {
          of[16 + ch * 4 + j] = fma(of[16 + ch * 4 + j], fac, float(o_ct[ch * 8 + j]) * bs);
        }
      }
      simdgroup_barrier(mem_flags::mem_threadgroup);
    }
  }

  if (r0_ok) {
    const float rr = (sum_s > 0.0f) ? (1.0f / (127.0f * sum_s)) : 0.0f;
    const device float* vm_ptr = vm + (size_t)kvh * vm_strides[1] + (size_t)(dh * DH_DIM_4) * vm_strides[2];
    device T* o_ptr = (device T*)out + ((long)h0 * (long)qL + (long)tq) * D + dh * DH_DIM_4;
    #pragma clang loop unroll(full)
    for (short ch = 0; ch < 8; ++ch) {
      const int col = ch * 16 + int(fn);
      vec<T, 4> w_out;
      #pragma clang loop unroll(full)
      for (short j = 0; j < 4; ++j) {
        const float vm_c = metal::max(vm_ptr[(size_t)(col + j) * vm_strides[2]], 1e-20f);
        w_out[j] = T(of[ch * 4 + j] * (vm_c * rr));
      }
      *(device vec<T, 4>*)(o_ptr + col) = w_out;
    }
  }
} else if constexpr (K14_MODE != 2) {
  // Register-direct K/V gather with 16x32x32 MPP ops (0 B KV SMEM, 0 B meta SMEM, 1 barrier/step).
  // K14_MODE==0 (default): char4 loads + 4,096 B double-buf xchg.
  // K14_MODE==1: uint4 + 4x4 xor-shuffle transpose + 4,096 B double-buf xchg.
  // K14_MODE==3: char4 loads + 4,352 B double-buf xchg & ks_t[2][32] SMEM + branchless fast::exp2(float4) softmax.
  // K14_MODE==5: uint4/4x4-shuffle + 4,352 B double-buf xchg & ks_t[2][32] SMEM + branchless fast::exp2(float4) softmax.
  // K14_MODE==7: 2-SG DH=128 software-pipelined char4 K/V + 4,352 B double-buf xchg & ks_t[2][32] SMEM + fast::exp2 softmax.
  // K14_MODE==8: 4-SG DH=64 low-VGPR (of[16], N_CH=2) software-pipelined char4 K/V + 4,352 B half4 xchg4_h & ks_t[2][32] SMEM.
  // K14_MODE==9: 2-SG DH=128 SMEM-Q (zero qa_ct VGPRs) direct char4 K/V + 6,400 B SMEM (q_perm[4KB] + xchg9_h[2KB] + ks[256B]).
  // K14_MODE==10: 2-SG DH=128 K_SUB=32 BN_K=64 PV_K=32 direct char4 K/V + 4,608 B half4 xchg64_h & ks_t[2][64] SMEM.
  // K14_MODE==11: 2-SG DH=128 OC_DIM=32, 4,352 B SMEM, BLK_KV=1 (128B cache-line-packed K/V).
  // K14_MODE==12: 4-SG DH=64 OC_DIM=16, 4,352 B SMEM, BLK_KV=1, lean non-pipelined char4 K/V.
  constexpr int K_SUB = 32;
  constexpr int K14_PV_K = 32;
  constexpr int Q_STAGE_STRIDE = 16 * K_SUB;
  constexpr bool USE_UINT4 = (K14_MODE == 1 || K14_MODE == 5);
  constexpr bool K14_FAST_SM = (K14_MODE == 3 || K14_MODE == 5 || K14_MODE == 7 || K14_MODE == 8 || K14_MODE == 9 || K14_MODE == 10 || K14_MODE == 11 || K14_MODE == 12);
  constexpr bool K14_SW_PIPE = (K14_MODE == 7 || K14_MODE == 8);
  constexpr bool K14_4SG = (K14_MODE == 8 || K14_MODE == 12);
  constexpr bool K14_BLK_KV = (K14_MODE == 11 || K14_MODE == 12);
  constexpr bool K14_SMEM_Q = (K14_MODE == 9);
  constexpr bool K14_BN64 = (K14_MODE == 10);
  constexpr int DH_DIM = K14_4SG ? 64 : 128;
  constexpr int N_CH = K14_4SG ? 2 : 4;
  constexpr int N_QK = DH_DIM / K_SUB;
  constexpr int K_SUB_D16 = K_SUB / 16;
  constexpr int OC_DIM = K14_4SG ? 16 : 32;
  threadgroup int32_t (*xchg_db)[2][32 * 8] = (threadgroup int32_t (*)[2][32 * 8])sm_raw;
  threadgroup half (*xchg4_h)[4][32 * 8] = (threadgroup half (*)[4][32 * 8])sm_raw;
  threadgroup half (*xchg9_h)[2][32 * 8] = (threadgroup half (*)[2][32 * 8])(sm_raw + 256u);
  threadgroup half (*xchg64_h)[2][2][32 * 8] = (threadgroup half (*)[2][2][32 * 8])sm_raw;
  threadgroup float (*k14_ks_s)[32] = (threadgroup float (*)[32])(sm_raw + 256u);
  threadgroup float (*k14_ks9_s)[32] = (threadgroup float (*)[32])(sm_raw + 384u);
  threadgroup float (*k14_ks64_s)[64] = (threadgroup float (*)[64])(sm_raw + 256u);
  threadgroup int8_t* q_stage = (threadgroup int8_t*)sm_raw;
  threadgroup int8_t (*q_perm)[16 * 128] = (threadgroup int8_t (*)[16 * 128])sm_raw;

  constexpr auto qk_desc = mpp::tensor_ops::matmul2d_descriptor(
      16, 32, K_SUB, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
  constexpr auto qk_acc_desc = mpp::tensor_ops::matmul2d_descriptor(
      16, 32, K_SUB, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
  mpp::tensor_ops::matmul2d<qk_desc, metal::execution_simdgroup> qk_op;
  mpp::tensor_ops::matmul2d<qk_acc_desc, metal::execution_simdgroup> qk_op_acc;
  tensor<threadgroup int8_t, extents<int, K_SUB, 16>, tensor_inline> Qt(
      q_stage + dh * Q_STAGE_STRIDE, extents<int, K_SUB, 16>(), array<int, 2>({1, K_SUB}));
  tensor<threadgroup int8_t, extents<int, 128, 16>, tensor_inline> Qt9(
      q_perm[dh], extents<int, 128, 16>(), array<int, 2>({1, 128}));
  auto q_sl = Qt.template slice<K_SUB, 16>(0, 0);
  auto qa_ct0 = qk_op.template get_left_input_cooperative_tensor<int8_t, int8_t, int32_t>();
  auto qa_ct1 = qk_op.template get_left_input_cooperative_tensor<int8_t, int8_t, int32_t>();
  auto qa_ct2 = qk_op.template get_left_input_cooperative_tensor<int8_t, int8_t, int32_t>();
  auto qa_ct3 = qk_op.template get_left_input_cooperative_tensor<int8_t, int8_t, int32_t>();
  auto kb_ct = qk_op.template get_right_input_cooperative_tensor<int8_t, int8_t, int32_t>();

  {
    if constexpr (K14_SMEM_Q) {
      const int row_q = int(lane >> 3);
      const int col_q = int(lane & 7) * 16;
      #pragma clang loop unroll(full)
      for (int q_grp = 0; q_grp < 4; ++q_grp) {
        const int qr = q_grp * 4 + row_q;
        uint4 qv = uint4(0);
        if (qr < GQA) {
          const int hq_r = kvh * GQA + qr;
          const size_t qoff = ((size_t)hq_r * (size_t)qL + (size_t)tq) * 256ul + (size_t)(dh * 128 + col_q);
          qv = *(const device uint4*)(q_q + qoff);
        }
        *(threadgroup uint4*)(q_perm[dh] + qr * 128 + col_q) = qv;
      }
      simdgroup_barrier(mem_flags::mem_threadgroup);
    } else {
      const int qr = int(lane >> 1);
      const int chunk = int(lane & 1) * 16;
      #pragma clang loop unroll(full)
      for (int ch_q = 0; ch_q < N_CH; ++ch_q) {
        uint4 qv = uint4(0);
        if (qr < GQA) {
          const int hq_r = kvh * GQA + qr;
          const size_t qoff = ((size_t)hq_r * (size_t)qL + (size_t)tq) * 256ul + (size_t)(dh * DH_DIM + ch_q * K_SUB + chunk);
          qv = *(const device uint4*)(q_q + qoff);
        }
        *(threadgroup uint4*)(q_stage + dh * Q_STAGE_STRIDE + qr * K_SUB + chunk) = qv;
        simdgroup_barrier(mem_flags::mem_threadgroup);
        if (ch_q == 0) qa_ct0.load(q_sl);
        else if (ch_q == 1) qa_ct1.load(q_sl);
        else if (ch_q == 2) qa_ct2.load(q_sl);
        else qa_ct3.load(q_sl);
        simdgroup_barrier(mem_flags::mem_threadgroup);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }

  constexpr auto pv_desc = mpp::tensor_ops::matmul2d_descriptor(
      16, 32, K14_PV_K, false, false, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
  constexpr auto pv_acc_desc = mpp::tensor_ops::matmul2d_descriptor(
      16, 32, K14_PV_K, false, false, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
  mpp::tensor_ops::matmul2d<pv_desc, metal::execution_simdgroup> pv_op;
  mpp::tensor_ops::matmul2d<pv_acc_desc, metal::execution_simdgroup> pv_op_acc;
  auto pa_ct = pv_op.template get_left_input_cooperative_tensor<int8_t, int8_t, int32_t>();
  auto pa_ct1 = pv_op.template get_left_input_cooperative_tensor<int8_t, int8_t, int32_t>();
  auto vb_ct = pv_op.template get_right_input_cooperative_tensor<int8_t, int8_t, int32_t>();

  float of[OC_DIM];
  #pragma clang loop unroll(full)
  for (short i = 0; i < OC_DIM; ++i) of[i] = 0.0f;
  float max_s = -FLT_MAX;
  float sum_s = 0.0f;

  const int n_blk_k = (kL + 3) >> 2;
  const int h_blk_stride = (params[6] > 0) ? params[6] : n_blk_k;
  const int L_pad_k = K14_BLK_KV ? (n_blk_k * 4) : kL;
  const size_t kq_head_base = (size_t)kvh * (size_t)kL * 256ul + (size_t)(dh * DH_DIM);
  const size_t kq_blk_base_off = (size_t)kvh * (size_t)h_blk_stride * 1024ul + (size_t)(dh * DH_DIM * 4) + (size_t)((fm & 3) * 32 + fn);
  const size_t ks_head_base = K14_BLK_KV ? ((size_t)kvh * (size_t)h_blk_stride * 4ul) : ((size_t)kvh * (size_t)kL);
  const device int8_t* kq_base = K14_BLK_KV ? (k_q + kq_blk_base_off) : (k_q + kq_head_base + (size_t)(USE_UINT4 ? (fn * 4) : fn));
  const device int8_t* vq_base = K14_BLK_KV ? (v_q + kq_blk_base_off) : (v_q + kq_head_base + (size_t)(USE_UINT4 ? (fn * 4) : fn));
  const device float* ks_base = k_s + ks_head_base;
  const uint s_b0 = lane & 1u;
  const uint s_b3 = (lane >> 3) & 1u;

  auto transpose_4x4 = [&](uint4 w, thread uint& o0, thread uint& o1, thread uint& o2, thread uint& o3) {
    uint x0 = s_b0 ? w[0] : w[1];
    uint x1 = s_b0 ? w[2] : w[3];
    x0 = simd_shuffle_xor(x0, ushort(1));
    x1 = simd_shuffle_xor(x1, ushort(1));
    const uint t0 = s_b0 ? x0 : w[0];
    const uint t1 = s_b0 ? w[1] : x0;
    const uint t2 = s_b0 ? x1 : w[2];
    const uint t3 = s_b0 ? w[3] : x1;
    uint y0 = s_b3 ? t0 : t2;
    uint y1 = s_b3 ? t1 : t3;
    y0 = simd_shuffle_xor(y0, ushort(8));
    y1 = simd_shuffle_xor(y1, ushort(8));
    o0 = s_b3 ? y0 : t0;
    o1 = s_b3 ? y1 : t1;
    o2 = s_b3 ? t2 : y0;
    o3 = s_b3 ? t3 : y1;
  };

  if constexpr (K14_BN64) {
    constexpr float XCHG_SCALE = 1.0f / 64.0f;
    constexpr float XCHG_INV = 64.0f;
    auto load_k32 = [&](short ch_k, const thread uint kr[4], decltype(kb_ct)& dst_ct) {
      #pragma clang loop unroll(full)
      for (short r = 0; r < 4; ++r) {
        const device int8_t* kp = kq_base + (size_t)kr[r] * 256ul + (size_t)(ch_k * 32);
        #pragma clang loop unroll(full)
        for (short ch_d = 0; ch_d < 2; ++ch_d) {
          const char4 v4 = *(const device char4*)(kp + ch_d * 16);
          dst_ct[ch_d * 16 + r * 4 + 0] = v4[0];
          dst_ct[ch_d * 16 + r * 4 + 1] = v4[1];
          dst_ct[ch_d * 16 + r * 4 + 2] = v4[2];
          dst_ct[ch_d * 16 + r * 4 + 3] = v4[3];
        }
      }
    };
    auto load_v32 = [&](short ch_v, const thread uint kr[4], decltype(vb_ct)& dst_ct) {
      #pragma clang loop unroll(full)
      for (short r = 0; r < 4; ++r) {
        const device int8_t* vp = vq_base + (size_t)kr[r] * 256ul + (size_t)(ch_v * 32);
        const int r_base = (r >> 1) * 16 + (r & 1) * 4;
        #pragma clang loop unroll(full)
        for (short ch_c = 0; ch_c < 2; ++ch_c) {
          const char4 v4 = *(const device char4*)(vp + ch_c * 16);
          dst_ct[r_base + ch_c * 8 + 0] = v4[0];
          dst_ct[r_base + ch_c * 8 + 1] = v4[1];
          dst_ct[r_base + ch_c * 8 + 2] = v4[2];
          dst_ct[r_base + ch_c * 8 + 3] = v4[3];
        }
      }
    };

    int b_id_lane = 0;
    int nvis_lane = 0;
    auto fetch_step16 = [&](int u0) {
      b_id_lane = 0;
      nvis_lane = 0;
      if (lane < 16u) {
        const int u = u0 + int(lane);
        if (u < nsel) {
          b_id_lane = blocks[bl_off + (long)u * bl_s2];
          nvis_lane = metal::clamp(tok_end - b_id_lane * 4, 0, 4);
        } else if (u < U) {
          b_id_lane = complete;
          nvis_lane = ntail;
        }
      }
    };
    if (nsteps > 0) fetch_step16(0);

    for (int step = 0; step < nsteps; ++step) {
      const int u0 = step * SB;
      const int cur_sb = step & 1;
      const bool has_h1 = (u0 + 8) < U;

      uint krow0[4], krow1[4];
      #pragma clang loop unroll(full)
      for (short r = 0; r < 4; ++r) {
        const int bid0 = simd_shuffle(b_id_lane, ushort((fm + 8 * r) >> 2));
        krow0[r] = (kL > 0) ? uint(metal::clamp(bid0 * 4 + (fm & 3), 0, kL - 1)) : 0u;
        if (has_h1) {
          const int bid1 = simd_shuffle(b_id_lane, ushort(8 + ((fm + 8 * r) >> 2)));
          krow1[r] = (kL > 0) ? uint(metal::clamp(bid1 * 4 + (fm & 3), 0, kL - 1)) : 0u;
        } else {
          krow1[r] = 0u;
        }
      }
      int nvis0[2], nvis1[2];
      #pragma clang loop unroll(full)
      for (short f = 0; f < 2; ++f) {
        const ushort src0 = ushort(4 * f + (fn >> 2));
        nvis0[f] = simd_shuffle(nvis_lane, src0);
        if (has_h1) {
          const ushort src1 = ushort(8 + 4 * f + (fn >> 2));
          nvis1[f] = simd_shuffle(nvis_lane, src1);
        } else {
          nvis1[f] = 0;
        }
      }
      const int cur_bid_lane = b_id_lane;
      const int cur_nvis_lane = nvis_lane;
      if (step + 1 < nsteps) fetch_step16((step + 1) * SB);

      float fac = 1.0f;
      float bs = 0.0f;
      {
        auto s_ct = qk_op.template get_destination_cooperative_tensor<
            metal::remove_addrspace_t<decltype(qa_ct0)>, metal::remove_addrspace_t<decltype(kb_ct)>, int32_t>();

        #pragma clang loop unroll(full)
        for (short ch_k = 0; ch_k < 4; ++ch_k) {
          load_k32(ch_k, krow0, kb_ct);
          if (ch_k == 0) qk_op.run(qa_ct0, kb_ct, s_ct);
          else if (ch_k == 1) qk_op_acc.run(qa_ct1, kb_ct, s_ct);
          else if (ch_k == 2) qk_op_acc.run(qa_ct2, kb_ct, s_ct);
          else qk_op_acc.run(qa_ct3, kb_ct, s_ct);
        }
        {
          threadgroup half* mine0 = xchg64_h[cur_sb][dh][0] + lane * 8;
          *(threadgroup half4*)(mine0 + 0) = half4(float4(s_ct[0], s_ct[1], s_ct[2], s_ct[3]) * XCHG_SCALE);
          *(threadgroup half4*)(mine0 + 4) = half4(float4(s_ct[8], s_ct[9], s_ct[10], s_ct[11]) * XCHG_SCALE);
        }

        if (has_h1) {
          #pragma clang loop unroll(full)
          for (short ch_k = 0; ch_k < 4; ++ch_k) {
            load_k32(ch_k, krow1, kb_ct);
            if (ch_k == 0) qk_op.run(qa_ct0, kb_ct, s_ct);
            else if (ch_k == 1) qk_op_acc.run(qa_ct1, kb_ct, s_ct);
            else if (ch_k == 2) qk_op_acc.run(qa_ct2, kb_ct, s_ct);
            else qk_op_acc.run(qa_ct3, kb_ct, s_ct);
          }
          threadgroup half* mine1 = xchg64_h[cur_sb][dh][1] + lane * 8;
          *(threadgroup half4*)(mine1 + 0) = half4(float4(s_ct[0], s_ct[1], s_ct[2], s_ct[3]) * XCHG_SCALE);
          *(threadgroup half4*)(mine1 + 4) = half4(float4(s_ct[8], s_ct[9], s_ct[10], s_ct[11]) * XCHG_SCALE);
        }
        if (dh == 0u && lane < 16u) {
          float4 kv4 = float4(0.0f);
          if (cur_nvis_lane > 0) {
            const int pos4 = cur_bid_lane * 4;
            if (pos4 >= 0 && pos4 + 3 < kL && ((reinterpret_cast<ulong>(ks_base + pos4) & 15ul) == 0ul)) {
              kv4 = *(const device float4*)(ks_base + pos4);
            } else if (pos4 >= 0) {
              for (int jj = 0; jj < 4; ++jj) {
                if (pos4 + jj < kL) kv4[jj] = ks_base[pos4 + jj];
              }
            }
          }
          *(threadgroup float4*)(k14_ks64_s[cur_sb] + int(lane) * 4) = kv4;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float4 sc0, sc1, sc2, sc3;
        const int nv0_0 = nvis0[0];
        const int nv1_0 = nvis0[1];
        const int nv0_1 = nvis1[0];
        const int nv1_1 = nvis1[1];
        {
          const threadgroup half* my0 = xchg64_h[cur_sb][dh][0] + lane * 8;
          const threadgroup half* peer0 = xchg64_h[cur_sb][1 - dh][0] + lane * 8;
          {
            const float4 kv4 = *(const threadgroup float4*)(k14_ks64_s[cur_sb] + int(fn));
            const float4 sc_b = qs0_sc * kv4;
            const float4 sum_v = (float4(*(const threadgroup half4*)(my0 + 0)) + float4(*(const threadgroup half4*)(peer0 + 0))) * XCHG_INV;
            #pragma clang loop unroll(full)
            for (short j = 0; j < 4; ++j) {
              sc0[j] = (j < nv0_0 && r0_ok) ? (sum_v[j] * sc_b[j]) : -INFINITY;
            }
          }
          {
            const float4 kv4 = *(const threadgroup float4*)(k14_ks64_s[cur_sb] + 16 + int(fn));
            const float4 sc_b = qs0_sc * kv4;
            const float4 sum_v = (float4(*(const threadgroup half4*)(my0 + 4)) + float4(*(const threadgroup half4*)(peer0 + 4))) * XCHG_INV;
            #pragma clang loop unroll(full)
            for (short j = 0; j < 4; ++j) {
              sc1[j] = (j < nv1_0 && r0_ok) ? (sum_v[j] * sc_b[j]) : -INFINITY;
            }
          }
        }
        if (has_h1) {
          const threadgroup half* peer1 = xchg64_h[cur_sb][1 - dh][1] + lane * 8;
          {
            const float4 kv4 = *(const threadgroup float4*)(k14_ks64_s[cur_sb] + 32 + int(fn));
            const float4 sc_b = qs0_sc * kv4;
            const float4 ph = float4(*(const threadgroup half4*)(peer1 + 0)) * XCHG_INV;
            const float4 sum_v = float4(s_ct[0], s_ct[1], s_ct[2], s_ct[3]) + ph;
            #pragma clang loop unroll(full)
            for (short j = 0; j < 4; ++j) {
              sc2[j] = (j < nv0_1 && r0_ok) ? (sum_v[j] * sc_b[j]) : -INFINITY;
            }
          }
          {
            const float4 kv4 = *(const threadgroup float4*)(k14_ks64_s[cur_sb] + 48 + int(fn));
            const float4 sc_b = qs0_sc * kv4;
            const float4 ph = float4(*(const threadgroup half4*)(peer1 + 4)) * XCHG_INV;
            const float4 sum_v = float4(s_ct[8], s_ct[9], s_ct[10], s_ct[11]) + ph;
            #pragma clang loop unroll(full)
            for (short j = 0; j < 4; ++j) {
              sc3[j] = (j < nv1_1 && r0_ok) ? (sum_v[j] * sc_b[j]) : -INFINITY;
            }
          }
        } else {
          sc2 = float4(-INFINITY);
          sc3 = float4(-INFINITY);
        }

        float4 m4 = max(sc0, sc1);
        if (has_h1) m4 = max(m4, max(sc2, sc3));
        float mb = max(max(m4[0], m4[1]), max(m4[2], m4[3]));
        mb = max(mb, simd_shuffle_xor(mb, ushort(1)));
        mb = max(mb, simd_shuffle_xor(mb, ushort(8)));
        const bool mb_ok = (mb > -1e30f && metal::isfinite(mb));
        const float mn = max(max_s, mb);
        fac = (max_s == -FLT_MAX || mn == -FLT_MAX) ? 0.0f : fast::exp2(max_s - mn);
        bs = (!mb_ok || mn == -FLT_MAX) ? 0.0f : fast::exp2(mb - mn);
        const float off = mb_ok ? (LOG127 - mb) : -100.0f;
        const float4 f0 = (mb_ok && r0_ok) ? float4(
            (0 < nv0_0 && metal::isfinite(sc0[0])) ? fast::exp2(sc0[0] + off) : 0.0f,
            (1 < nv0_0 && metal::isfinite(sc0[1])) ? fast::exp2(sc0[1] + off) : 0.0f,
            (2 < nv0_0 && metal::isfinite(sc0[2])) ? fast::exp2(sc0[2] + off) : 0.0f,
            (3 < nv0_0 && metal::isfinite(sc0[3])) ? fast::exp2(sc0[3] + off) : 0.0f) : float4(0.0f);
        const float4 f1 = (mb_ok && r0_ok) ? float4(
            (0 < nv1_0 && metal::isfinite(sc1[0])) ? fast::exp2(sc1[0] + off) : 0.0f,
            (1 < nv1_0 && metal::isfinite(sc1[1])) ? fast::exp2(sc1[1] + off) : 0.0f,
            (2 < nv1_0 && metal::isfinite(sc1[2])) ? fast::exp2(sc1[2] + off) : 0.0f,
            (3 < nv1_0 && metal::isfinite(sc1[3])) ? fast::exp2(sc1[3] + off) : 0.0f) : float4(0.0f);
        const float4 f2 = (has_h1 && mb_ok && r0_ok) ? float4(
            (0 < nv0_1 && metal::isfinite(sc2[0])) ? fast::exp2(sc2[0] + off) : 0.0f,
            (1 < nv0_1 && metal::isfinite(sc2[1])) ? fast::exp2(sc2[1] + off) : 0.0f,
            (2 < nv0_1 && metal::isfinite(sc2[2])) ? fast::exp2(sc2[2] + off) : 0.0f,
            (3 < nv0_1 && metal::isfinite(sc2[3])) ? fast::exp2(sc2[3] + off) : 0.0f) : float4(0.0f);
        const float4 f3 = (has_h1 && mb_ok && r0_ok) ? float4(
            (0 < nv1_1 && metal::isfinite(sc3[0])) ? fast::exp2(sc3[0] + off) : 0.0f,
            (1 < nv1_1 && metal::isfinite(sc3[1])) ? fast::exp2(sc3[1] + off) : 0.0f,
            (2 < nv1_1 && metal::isfinite(sc3[2])) ? fast::exp2(sc3[2] + off) : 0.0f,
            (3 < nv1_1 && metal::isfinite(sc3[3])) ? fast::exp2(sc3[3] + off) : 0.0f) : float4(0.0f);
        const int4 iq0 = metal::min(int4(metal::rint(f0)), int4(127));
        const int4 iq1 = metal::min(int4(metal::rint(f1)), int4(127));
        const int4 iq2 = metal::min(int4(metal::rint(f2)), int4(127));
        const int4 iq3 = metal::min(int4(metal::rint(f3)), int4(127));
        #pragma clang loop unroll(full)
        for (short j = 0; j < 4; ++j) {
          pa_ct[0 + j] = int8_t(iq0[j]);
          pa_ct[4 + j] = int8_t(0);
          pa_ct[8 + j] = int8_t(iq1[j]);
          pa_ct[12 + j] = int8_t(0);
          pa_ct1[0 + j] = int8_t(iq2[j]);
          pa_ct1[4 + j] = int8_t(0);
          pa_ct1[8 + j] = int8_t(iq3[j]);
          pa_ct1[12 + j] = int8_t(0);
        }
        const int4 r4 = (iq0 + iq1) + (iq2 + iq3);
        int rs_i = (r4[0] + r4[1]) + (r4[2] + r4[3]);
        rs_i += simd_shuffle_xor(rs_i, ushort(1));
        rs_i += simd_shuffle_xor(rs_i, ushort(8));
        max_s = mn;
        sum_s = fma(sum_s, fac, float(rs_i) * bs);
      }

      {
        auto o_ct = pv_op.template get_destination_cooperative_tensor<
            metal::remove_addrspace_t<decltype(pa_ct)>, metal::remove_addrspace_t<decltype(vb_ct)>, int32_t>();
        #pragma clang loop unroll(full)
        for (short ch_v = 0; ch_v < 4; ++ch_v) {
          load_v32(ch_v, krow0, vb_ct);
          pv_op.run(pa_ct, vb_ct, o_ct);
          if (has_h1) {
            load_v32(ch_v, krow1, vb_ct);
            pv_op_acc.run(pa_ct1, vb_ct, o_ct);
          }
          #pragma clang loop unroll(full)
          for (short j = 0; j < 4; ++j) {
            of[ch_v * 8 + j] = fma(of[ch_v * 8 + j], fac, float(o_ct[j]) * bs);
            of[ch_v * 8 + 4 + j] = fma(of[ch_v * 8 + 4 + j], fac, float(o_ct[8 + j]) * bs);
          }
        }
      }
    }
  } else {
  int b_id_lane = 0;
  int nvis_lane = 0;
  auto fetch_step = [&](int u0) {
    b_id_lane = 0;
    nvis_lane = 0;
    if (lane < 8u) {
      const int u = u0 + int(lane);
      if (u < nsel) {
        b_id_lane = blocks[bl_off + (long)u * bl_s2];
        nvis_lane = metal::clamp(tok_end - b_id_lane * 4, 0, 4);
      } else if (u < U) {
        b_id_lane = complete;
        nvis_lane = ntail;
      }
    }
  };
  uint krow[4];
  int col_b[2], nvis[2];
  auto compute_step_meta = [&]() {
    #pragma clang loop unroll(full)
    for (short r = 0; r < 4; ++r) {
      const int bid = simd_shuffle(b_id_lane, ushort((fm + 8 * r) >> 2));
      krow[r] = K14_BLK_KV
          ? ((n_blk_k > 0) ? uint(metal::clamp(bid, 0, n_blk_k - 1)) : 0u)
          : ((kL > 0) ? uint(metal::clamp(bid * 4 + (fm & 3), 0, kL - 1)) : 0u);
    }
    #pragma clang loop unroll(full)
    for (short f = 0; f < 2; ++f) {
      const ushort src_u = ushort(4 * f + (fn >> 2));
      col_b[f] = simd_shuffle(b_id_lane, src_u);
      nvis[f] = simd_shuffle(nvis_lane, src_u);
    }
  };
  auto load_k = [&](short ch_k, decltype(kb_ct)& dst_ct) {
    #pragma clang loop unroll(full)
    for (short r = 0; r < 4; ++r) {
      const device int8_t* kp = K14_BLK_KV
          ? (kq_base + (size_t)krow[r] * 1024ul + (size_t)(ch_k * 128))
          : (kq_base + (size_t)krow[r] * 256ul + (size_t)(ch_k * K_SUB));
      #pragma clang loop unroll(full)
      for (short ch_d = 0; ch_d < K_SUB_D16; ++ch_d) {
        const char4 v4 = *(const device char4*)(kp + ch_d * 16);
        dst_ct[ch_d * 16 + r * 4 + 0] = v4[0];
        dst_ct[ch_d * 16 + r * 4 + 1] = v4[1];
        dst_ct[ch_d * 16 + r * 4 + 2] = v4[2];
        dst_ct[ch_d * 16 + r * 4 + 3] = v4[3];
      }
    }
  };
  auto load_v = [&](short ch_v, decltype(vb_ct)& dst_ct) {
    #pragma clang loop unroll(full)
    for (short r = 0; r < 4; ++r) {
      const device int8_t* vp = K14_BLK_KV
          ? (vq_base + (size_t)krow[r] * 1024ul + (size_t)(ch_v * 128))
          : (vq_base + (size_t)krow[r] * 256ul + (size_t)(ch_v * 32));
      const int r_base = (r >> 1) * 16 + (r & 1) * 4;
      #pragma clang loop unroll(full)
      for (short ch_c = 0; ch_c < 2; ++ch_c) {
        const char4 v4 = *(const device char4*)(vp + ch_c * 16);
        dst_ct[r_base + ch_c * 8 + 0] = v4[0];
        dst_ct[r_base + ch_c * 8 + 1] = v4[1];
        dst_ct[r_base + ch_c * 8 + 2] = v4[2];
        dst_ct[r_base + ch_c * 8 + 3] = v4[3];
      }
    }
  };
  auto prefetch_k_c4 = [&](short ch_k, thread char4 dst[8]) {
    #pragma clang loop unroll(full)
    for (short r = 0; r < 4; ++r) {
      const device int8_t* kp = kq_base + (size_t)krow[r] * 256ul + (size_t)(ch_k * K_SUB);
      dst[r * 2 + 0] = *(const device char4*)(kp);
      dst[r * 2 + 1] = *(const device char4*)(kp + 16);
    }
  };
  auto pack_k_c4 = [&](const thread char4 src[8]) {
    #pragma clang loop unroll(full)
    for (short r = 0; r < 4; ++r) {
      const char4 v0 = src[r * 2 + 0];
      const char4 v1 = src[r * 2 + 1];
      kb_ct[0 + r * 4 + 0] = v0[0]; kb_ct[0 + r * 4 + 1] = v0[1];
      kb_ct[0 + r * 4 + 2] = v0[2]; kb_ct[0 + r * 4 + 3] = v0[3];
      kb_ct[16 + r * 4 + 0] = v1[0]; kb_ct[16 + r * 4 + 1] = v1[1];
      kb_ct[16 + r * 4 + 2] = v1[2]; kb_ct[16 + r * 4 + 3] = v1[3];
    }
  };
  auto prefetch_v_c4 = [&](short ch_v, thread char4 dst[8]) {
    #pragma clang loop unroll(full)
    for (short r = 0; r < 4; ++r) {
      const device int8_t* vp = vq_base + (size_t)krow[r] * 256ul + (size_t)(ch_v * 32);
      dst[r * 2 + 0] = *(const device char4*)(vp);
      dst[r * 2 + 1] = *(const device char4*)(vp + 16);
    }
  };
  auto pack_v_c4 = [&](const thread char4 src[8]) {
    #pragma clang loop unroll(full)
    for (short r = 0; r < 4; ++r) {
      const int r_base = (r >> 1) * 16 + (r & 1) * 4;
      const char4 v0 = src[r * 2 + 0];
      const char4 v1 = src[r * 2 + 1];
      vb_ct[r_base + 0] = v0[0]; vb_ct[r_base + 1] = v0[1];
      vb_ct[r_base + 2] = v0[2]; vb_ct[r_base + 3] = v0[3];
      vb_ct[r_base + 8] = v1[0]; vb_ct[r_base + 9] = v1[1];
      vb_ct[r_base + 10] = v1[2]; vb_ct[r_base + 11] = v1[3];
    }
  };
  if (nsteps > 0) fetch_step(0);

  for (int step = 0; step < nsteps; ++step) {
    const int cur_sb = step & 1;
    compute_step_meta();
    const int cur_bid_lane = b_id_lane;
    if (step + 1 < nsteps) fetch_step((step + 1) * SB);

    char4 vbuf_a[8];
    char4 vbuf_b[8];
    float fac = 1.0f;
    float bs = 0.0f;
    {
      auto s_ct = qk_op.template get_destination_cooperative_tensor<
          metal::remove_addrspace_t<decltype(qa_ct0)>, metal::remove_addrspace_t<decltype(kb_ct)>, int32_t>();

      if constexpr (USE_UINT4) {
        if constexpr (K_SUB == 64) {
          #pragma clang loop unroll(full)
          for (short ch_64 = 0; ch_64 < 2; ++ch_64) {
            uint4 kw[4];
            #pragma clang loop unroll(full)
            for (short r = 0; r < 4; ++r) {
              kw[r] = *(const device uint4*)(kq_base + (size_t)krow[r] * 256ul + (size_t)(ch_64 * 64));
            }
            #pragma clang loop unroll(full)
            for (short r = 0; r < 4; ++r) {
              uint t_o0, t_o1, t_o2, t_o3;
              transpose_4x4(kw[r], t_o0, t_o1, t_o2, t_o3);
              *(thread uint*)&kb_ct[0 * 16 + r * 4] = t_o0;
              *(thread uint*)&kb_ct[1 * 16 + r * 4] = t_o1;
              *(thread uint*)&kb_ct[2 * 16 + r * 4] = t_o2;
              *(thread uint*)&kb_ct[3 * 16 + r * 4] = t_o3;
            }
            if (ch_64 == 0) qk_op.run(qa_ct0, kb_ct, s_ct);
            else qk_op_acc.run(qa_ct1, kb_ct, s_ct);
          }
        } else {
          #pragma clang loop unroll(full)
          for (short ch_64 = 0; ch_64 < 2; ++ch_64) {
            uint4 kw[4];
            #pragma clang loop unroll(full)
            for (short r = 0; r < 4; ++r) {
              kw[r] = *(const device uint4*)(kq_base + (size_t)krow[r] * 256ul + (size_t)(ch_64 * 64));
            }
            uint o2[4], o3[4];
            #pragma clang loop unroll(full)
            for (short r = 0; r < 4; ++r) {
              uint t_o0, t_o1;
              transpose_4x4(kw[r], t_o0, t_o1, o2[r], o3[r]);
              *(thread uint*)&kb_ct[0 * 16 + r * 4] = t_o0;
              *(thread uint*)&kb_ct[1 * 16 + r * 4] = t_o1;
            }
            if (ch_64 == 0) qk_op.run(qa_ct0, kb_ct, s_ct);
            else qk_op_acc.run(qa_ct2, kb_ct, s_ct);
            #pragma clang loop unroll(full)
            for (short r = 0; r < 4; ++r) {
              *(thread uint*)&kb_ct[0 * 16 + r * 4] = o2[r];
              *(thread uint*)&kb_ct[1 * 16 + r * 4] = o3[r];
            }
            if (ch_64 == 0) qk_op_acc.run(qa_ct1, kb_ct, s_ct);
            else qk_op_acc.run(qa_ct3, kb_ct, s_ct);
          }
        }
      } else if constexpr (K14_SW_PIPE) {
        char4 k_stage[2][8];
        prefetch_k_c4(0, k_stage[0]);
        prefetch_k_c4(1, k_stage[1]);
        #pragma clang loop unroll(full)
        for (short ch_k = 0; ch_k < N_CH; ++ch_k) {
          pack_k_c4(k_stage[ch_k & 1]);
          if (ch_k + 2 < N_CH) prefetch_k_c4(ch_k + 2, k_stage[ch_k & 1]);
          if (ch_k == 0) qk_op.run(qa_ct0, kb_ct, s_ct);
          else if (ch_k == 1) qk_op_acc.run(qa_ct1, kb_ct, s_ct);
          else if (ch_k == 2) qk_op_acc.run(qa_ct2, kb_ct, s_ct);
          else qk_op_acc.run(qa_ct3, kb_ct, s_ct);
        }
      } else if constexpr (K14_SMEM_Q) {
        #pragma clang loop unroll(full)
        for (short ch_k = 0; ch_k < N_QK; ++ch_k) {
          load_k(ch_k, kb_ct);
          auto q_sl_k = Qt9.template slice<32, 16>(ch_k * 32, 0);
          if (ch_k == 0) qk_op.run(q_sl_k, kb_ct, s_ct);
          else qk_op_acc.run(q_sl_k, kb_ct, s_ct);
        }
      } else {
        #pragma clang loop unroll(full)
        for (short ch_k = 0; ch_k < N_QK; ++ch_k) {
          load_k(ch_k, kb_ct);
          if (ch_k == 0) qk_op.run(qa_ct0, kb_ct, s_ct);
          else if (ch_k == 1) qk_op_acc.run(qa_ct1, kb_ct, s_ct);
          else {
            if constexpr (N_QK > 2) {
              if (ch_k == 2) qk_op_acc.run(qa_ct2, kb_ct, s_ct);
              else qk_op_acc.run(qa_ct3, kb_ct, s_ct);
            }
          }
        }
      }

      // Exchange s_ct + prefetch k_s (and V ch_v=0 in K14_SW_PIPE) before barrier!
      if constexpr (K14_4SG) {
        constexpr float XCHG_SCALE = 1.0f / 64.0f;
        threadgroup half* mine = xchg4_h[cur_sb][dh] + lane * 8;
        *(threadgroup half4*)(mine + 0) = half4(float4(s_ct[0], s_ct[1], s_ct[2], s_ct[3]) * XCHG_SCALE);
        *(threadgroup half4*)(mine + 4) = half4(float4(s_ct[8], s_ct[9], s_ct[10], s_ct[11]) * XCHG_SCALE);
      } else if constexpr (K14_SMEM_Q) {
        constexpr float XCHG_SCALE = 1.0f / 64.0f;
        threadgroup half* mine = xchg9_h[cur_sb][dh] + lane * 8;
        *(threadgroup half4*)(mine + 0) = half4(float4(s_ct[0], s_ct[1], s_ct[2], s_ct[3]) * XCHG_SCALE);
        *(threadgroup half4*)(mine + 4) = half4(float4(s_ct[8], s_ct[9], s_ct[10], s_ct[11]) * XCHG_SCALE);
      } else {
        threadgroup int32_t* dst = xchg_db[cur_sb][dh] + lane * 8;
        #pragma clang loop unroll(full)
        for (short j = 0; j < 4; ++j) {
          dst[j] = s_ct[j];
          dst[4 + j] = s_ct[8 + j];
        }
      }
      if constexpr (K14_FAST_SM) {
        threadgroup float (*ks_s_ptr)[32] = K14_SMEM_Q ? k14_ks9_s : k14_ks_s;
        if (dh == 0u && lane < 8u) {
          const int pos4 = cur_bid_lane * 4;
          const int ks_lim = K14_BLK_KV ? L_pad_k : kL;
          float4 kv4 = float4(0.0f);
          if (pos4 >= 0 && pos4 + 3 < ks_lim && ((reinterpret_cast<ulong>(ks_base + pos4) & 15ul) == 0ul)) {
            kv4 = *(const device float4*)(ks_base + pos4);
          } else if (pos4 >= 0) {
            for (int jj = 0; jj < 4; ++jj) {
              if (pos4 + jj < ks_lim) kv4[jj] = ks_base[pos4 + jj];
            }
          }
          *(threadgroup float4*)(ks_s_ptr[cur_sb] + int(lane) * 4) = kv4;
        }
        if constexpr (K14_SW_PIPE) {
          prefetch_v_c4(0, vbuf_a);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float4 sc0, sc1;
        const int nv0 = nvis[0];
        const int nv1 = nvis[1];
        if constexpr (K14_4SG) {
          constexpr float XCHG_INV = 64.0f;
          const threadgroup half* p0 = xchg4_h[cur_sb][(dh + 1) & 3] + lane * 8;
          const threadgroup half* p1 = xchg4_h[cur_sb][(dh + 2) & 3] + lane * 8;
          const threadgroup half* p2 = xchg4_h[cur_sb][(dh + 3) & 3] + lane * 8;
          const float4 sum0_v = float4(s_ct[0], s_ct[1], s_ct[2], s_ct[3])
              + (float4(*(const threadgroup half4*)(p0 + 0)) + float4(*(const threadgroup half4*)(p1 + 0)) + float4(*(const threadgroup half4*)(p2 + 0))) * XCHG_INV;
          const float4 sum1_v = float4(s_ct[8], s_ct[9], s_ct[10], s_ct[11])
              + (float4(*(const threadgroup half4*)(p0 + 4)) + float4(*(const threadgroup half4*)(p1 + 4)) + float4(*(const threadgroup half4*)(p2 + 4))) * XCHG_INV;
          {
            const float4 kv4 = *(const threadgroup float4*)(ks_s_ptr[cur_sb] + int(fn));
            const float4 sc0_b = qs0_sc * kv4;
            #pragma clang loop unroll(full)
            for (short j = 0; j < 4; ++j) {
              sc0[j] = (j < nv0 && r0_ok) ? (sum0_v[j] * sc0_b[j]) : -INFINITY;
            }
          }
          {
            const float4 kv4 = *(const threadgroup float4*)(ks_s_ptr[cur_sb] + 16 + int(fn));
            const float4 sc1_b = qs0_sc * kv4;
            #pragma clang loop unroll(full)
            for (short j = 0; j < 4; ++j) {
              sc1[j] = (j < nv1 && r0_ok) ? (sum1_v[j] * sc1_b[j]) : -INFINITY;
            }
          }
        } else if constexpr (K14_SMEM_Q) {
          constexpr float XCHG_INV = 64.0f;
          const threadgroup half* peer_h = xchg9_h[cur_sb][1 - dh] + lane * 8;
          {
            const float4 kv4 = *(const threadgroup float4*)(ks_s_ptr[cur_sb] + int(fn));
            const float4 sc0_b = qs0_sc * kv4;
            const float4 sum0_v = float4(s_ct[0], s_ct[1], s_ct[2], s_ct[3]) + float4(*(const threadgroup half4*)(peer_h + 0)) * XCHG_INV;
            #pragma clang loop unroll(full)
            for (short j = 0; j < 4; ++j) {
              sc0[j] = (j < nv0 && r0_ok) ? (sum0_v[j] * sc0_b[j]) : -INFINITY;
            }
          }
          {
            const float4 kv4 = *(const threadgroup float4*)(ks_s_ptr[cur_sb] + 16 + int(fn));
            const float4 sc1_b = qs0_sc * kv4;
            const float4 sum1_v = float4(s_ct[8], s_ct[9], s_ct[10], s_ct[11]) + float4(*(const threadgroup half4*)(peer_h + 4)) * XCHG_INV;
            #pragma clang loop unroll(full)
            for (short j = 0; j < 4; ++j) {
              sc1[j] = (j < nv1 && r0_ok) ? (sum1_v[j] * sc1_b[j]) : -INFINITY;
            }
          }
        } else {
          const threadgroup int32_t* peer_i = xchg_db[cur_sb][1 - dh] + lane * 8;
          {
            const float4 kv4 = *(const threadgroup float4*)(ks_s_ptr[cur_sb] + int(fn));
            const float4 sc0_b = qs0_sc * kv4;
            #pragma clang loop unroll(full)
            for (short j = 0; j < 4; ++j) {
              sc0[j] = (j < nv0 && r0_ok) ? float(s_ct[j] + peer_i[j]) * sc0_b[j] : -INFINITY;
            }
          }
          {
            const float4 kv4 = *(const threadgroup float4*)(ks_s_ptr[cur_sb] + 16 + int(fn));
            const float4 sc1_b = qs0_sc * kv4;
            #pragma clang loop unroll(full)
            for (short j = 0; j < 4; ++j) {
              sc1[j] = (j < nv1 && r0_ok) ? float(s_ct[8 + j] + peer_i[4 + j]) * sc1_b[j] : -INFINITY;
            }
          }
        }
        const float4 m4 = max(sc0, sc1);
        float mb = max(max(m4[0], m4[1]), max(m4[2], m4[3]));
        mb = max(mb, simd_shuffle_xor(mb, ushort(1)));
        mb = max(mb, simd_shuffle_xor(mb, ushort(8)));
        const bool mb_ok = (mb > -1e30f && metal::isfinite(mb));
        const float mn = max(max_s, mb);
        fac = (max_s == -FLT_MAX || mn == -FLT_MAX) ? 0.0f : fast::exp2(max_s - mn);
        bs = (!mb_ok || mn == -FLT_MAX) ? 0.0f : fast::exp2(mb - mn);
        const float off = mb_ok ? (LOG127 - mb) : -100.0f;
        const float4 f0 = (mb_ok && r0_ok) ? float4(
            (0 < nv0 && metal::isfinite(sc0[0])) ? fast::exp2(sc0[0] + off) : 0.0f,
            (1 < nv0 && metal::isfinite(sc0[1])) ? fast::exp2(sc0[1] + off) : 0.0f,
            (2 < nv0 && metal::isfinite(sc0[2])) ? fast::exp2(sc0[2] + off) : 0.0f,
            (3 < nv0 && metal::isfinite(sc0[3])) ? fast::exp2(sc0[3] + off) : 0.0f) : float4(0.0f);
        const float4 f1 = (mb_ok && r0_ok) ? float4(
            (0 < nv1 && metal::isfinite(sc1[0])) ? fast::exp2(sc1[0] + off) : 0.0f,
            (1 < nv1 && metal::isfinite(sc1[1])) ? fast::exp2(sc1[1] + off) : 0.0f,
            (2 < nv1 && metal::isfinite(sc1[2])) ? fast::exp2(sc1[2] + off) : 0.0f,
            (3 < nv1 && metal::isfinite(sc1[3])) ? fast::exp2(sc1[3] + off) : 0.0f) : float4(0.0f);
        const int4 iq0 = metal::min(int4(metal::rint(f0)), int4(127));
        const int4 iq1 = metal::min(int4(metal::rint(f1)), int4(127));
        #pragma clang loop unroll(full)
        for (short j = 0; j < 4; ++j) {
          pa_ct[j] = int8_t(iq0[j]);
          pa_ct[4 + j] = int8_t(0);
          pa_ct[8 + j] = int8_t(iq1[j]);
          pa_ct[12 + j] = int8_t(0);
        }
        const int4 r4 = iq0 + iq1;
        int rs_i = (r4[0] + r4[1]) + (r4[2] + r4[3]);
        rs_i += simd_shuffle_xor(rs_i, ushort(1));
        rs_i += simd_shuffle_xor(rs_i, ushort(8));
        max_s = mn;
        sum_s = fma(sum_s, fac, float(rs_i) * bs);
      } else {
        float ks_v[2][4];
        #pragma clang loop unroll(full)
        for (short f = 0; f < 2; ++f) {
          const int nv = nvis[f];
          const int b0 = col_b[f] * 4;
          #pragma clang loop unroll(full)
          for (short j = 0; j < 4; ++j) {
            const bool ok = (j < nv);
            const int kp = (kL > 0) ? metal::clamp(b0 + j, 0, kL - 1) : 0;
            ks_v[f][j] = ok ? ks_base[kp] : 0.0f;
          }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const threadgroup int32_t* peer_i = xchg_db[cur_sb][1 - dh] + lane * 8;
        vec<float, 4> sc_v[2];
        #pragma clang loop unroll(full)
        for (short f = 0; f < 2; ++f) {
          const int nv = nvis[f];
          #pragma clang loop unroll(full)
          for (short j = 0; j < 4; ++j) {
            const int sum_qk = s_ct[8 * f + j] + peer_i[4 * f + j];
            sc_v[f][j] = (j < nv && r0_ok) ? float(sum_qk) * (qs0_sc * ks_v[f][j]) : -INFINITY;
          }
        }

        float mb = -INFINITY;
        #pragma clang loop unroll(full)
        for (short f = 0; f < 2; ++f) {
          mb = max(mb, max(max(sc_v[f][0], sc_v[f][1]), max(sc_v[f][2], sc_v[f][3])));
        }
        mb = max(mb, simd_shuffle_xor(mb, ushort(1)));
        mb = max(mb, simd_shuffle_xor(mb, ushort(8)));
        const float mn = max(max_s, mb);
        fac = (max_s == -FLT_MAX || mn == -FLT_MAX) ? 0.0f : fast::exp2(max_s - mn);
        bs = (mb == -INFINITY || mn == -FLT_MAX) ? 0.0f : fast::exp2(mb - mn);
        const float off = LOG127 - mb;
        int rs_i = 0;
        #pragma clang loop unroll(full)
        for (short f = 0; f < 2; ++f) {
          #pragma clang loop unroll(full)
          for (short j = 0; j < 4; ++j) {
            const float v_sc = sc_v[f][j];
            const int p_q = (mb == -INFINITY || !metal::isfinite(v_sc))
                ? 0
                : metal::clamp(int(metal::rint(fast::exp2(v_sc + off))), 0, 127);
            rs_i += p_q;
            pa_ct[8 * f + j] = int8_t(p_q);
            pa_ct[8 * f + 4 + j] = int8_t(0);
          }
        }
        rs_i += simd_shuffle_xor(rs_i, ushort(1));
        rs_i += simd_shuffle_xor(rs_i, ushort(8));
        max_s = mn;
        sum_s = fma(sum_s, fac, float(rs_i) * bs);
      }
    }

    {
      auto o_ct = pv_op.template get_destination_cooperative_tensor<
          metal::remove_addrspace_t<decltype(pa_ct)>, metal::remove_addrspace_t<decltype(vb_ct)>, int32_t>();
      if constexpr (USE_UINT4) {
        #pragma clang loop unroll(full)
        for (short ch_64 = 0; ch_64 < 2; ++ch_64) {
          uint4 vw[4];
          #pragma clang loop unroll(full)
          for (short r = 0; r < 4; ++r) {
            vw[r] = *(const device uint4*)(vq_base + (size_t)krow[r] * 256ul + (size_t)(ch_64 * 64));
          }
          uint o2[4], o3[4];
          #pragma clang loop unroll(full)
          for (short r = 0; r < 4; ++r) {
            uint t_o0, t_o1;
            transpose_4x4(vw[r], t_o0, t_o1, o2[r], o3[r]);
            const int r_base = (r >> 1) * 16 + (r & 1) * 4;
            *(thread uint*)&vb_ct[r_base + 0] = t_o0;
            *(thread uint*)&vb_ct[r_base + 8] = t_o1;
          }
          pv_op.run(pa_ct, vb_ct, o_ct);
          const short c0_base = ch_64 * 16;
          #pragma clang loop unroll(full)
          for (short j = 0; j < 4; ++j) {
            of[c0_base + j] = fma(of[c0_base + j], fac, float(o_ct[j]) * bs);
            of[c0_base + 4 + j] = fma(of[c0_base + 4 + j], fac, float(o_ct[8 + j]) * bs);
          }
          #pragma clang loop unroll(full)
          for (short r = 0; r < 4; ++r) {
            const int r_base = (r >> 1) * 16 + (r & 1) * 4;
            *(thread uint*)&vb_ct[r_base + 0] = o2[r];
            *(thread uint*)&vb_ct[r_base + 8] = o3[r];
          }
          pv_op.run(pa_ct, vb_ct, o_ct);
          const short c1_base = c0_base + 8;
          #pragma clang loop unroll(full)
          for (short j = 0; j < 4; ++j) {
            of[c1_base + j] = fma(of[c1_base + j], fac, float(o_ct[j]) * bs);
            of[c1_base + 4 + j] = fma(of[c1_base + 4 + j], fac, float(o_ct[8 + j]) * bs);
          }
        }
      } else if constexpr (K14_SW_PIPE) {
        #pragma clang loop unroll(full)
        for (short ch_v = 0; ch_v < N_CH; ++ch_v) {
          if ((ch_v & 1) == 0) {
            pack_v_c4(vbuf_a);
            if (ch_v + 1 < N_CH) prefetch_v_c4(ch_v + 1, vbuf_b);
          } else {
            pack_v_c4(vbuf_b);
            if (ch_v + 1 < N_CH) prefetch_v_c4(ch_v + 1, vbuf_a);
          }
          pv_op.run(pa_ct, vb_ct, o_ct);
          #pragma clang loop unroll(full)
          for (short j = 0; j < 4; ++j) {
            of[ch_v * 8 + j] = fma(of[ch_v * 8 + j], fac, float(o_ct[j]) * bs);
            of[ch_v * 8 + 4 + j] = fma(of[ch_v * 8 + 4 + j], fac, float(o_ct[8 + j]) * bs);
          }
        }
      } else {
        #pragma clang loop unroll(full)
        for (short ch_v = 0; ch_v < N_CH; ++ch_v) {
          load_v(ch_v, vb_ct);
          pv_op.run(pa_ct, vb_ct, o_ct);
          #pragma clang loop unroll(full)
          for (short j = 0; j < 4; ++j) {
            of[ch_v * 8 + j] = fma(of[ch_v * 8 + j], fac, float(o_ct[j]) * bs);
            of[ch_v * 8 + 4 + j] = fma(of[ch_v * 8 + 4 + j], fac, float(o_ct[8 + j]) * bs);
          }
        }
      }
    }
  }
  }

  if (r0_ok) {
    const float rr = (sum_s > 0.0f) ? (1.0f / (127.0f * sum_s)) : 0.0f;
    const device float* vm_ptr = vm + (size_t)kvh * vm_strides[1] + (size_t)(dh * DH_DIM) * vm_strides[2];
    device T* o_ptr = (device T*)out + ((long)h0 * (long)qL + (long)tq) * D + dh * DH_DIM;
    #pragma clang loop unroll(full)
    for (short ch = 0; ch < (OC_DIM / 4); ++ch) {
      const int col = ch * 16 + int(fn);
      vec<T, 4> w_out;
      #pragma clang loop unroll(full)
      for (short j = 0; j < 4; ++j) {
        const float vm_c = metal::max(vm_ptr[(size_t)(col + j) * vm_strides[2]], 1e-20f);
        w_out[j] = T(of[ch * 4 + j] * (vm_c * rr));
      }
      *(device vec<T, 4>*)(o_ptr + col) = w_out;
    }
  }
} else {

constexpr auto qk_desc = mpp::tensor_ops::matmul2d_descriptor(
    16, 32, 128, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
mpp::tensor_ops::matmul2d<qk_desc, metal::execution_simdgroup> qk_op;
tensor<threadgroup int8_t, extents<int, 128, 16>, tensor_inline> Qt(
    sm8.kv[dh], extents<int, 128, 16>(), array<int, 2>({1, 128}));
tensor<threadgroup int8_t, extents<int, 128, 32>, tensor_inline> Kt(
    sm8.kv[dh], extents<int, 128, 32>(), array<int, 2>({1, 128}));
auto q_sl = Qt.template slice<128, 16>(0, 0);
auto k_sl = Kt.template slice<128, 32>(0, 0);
auto qa_ct = qk_op.template get_left_input_cooperative_tensor<int8_t, int8_t, int32_t>();

const int row_t = int(lane >> 3);
const int col_c = int(lane & 7) * 16;

// Hoist Q_Q [16, 128] per SG dh into qa_ct via kv[dh].
{
  threadgroup int8_t* q_dst = sm8.kv[dh];
  #pragma clang loop unroll(full)
  for (int q_grp = 0; q_grp < 4; ++q_grp) {
    const int qr = q_grp * 4 + row_t;
    uint4 qv = uint4(0);
    if (qr < GQA) {
      const int hq_r = kvh * GQA + qr;
      const size_t qoff = ((size_t)hq_r * (size_t)qL + (size_t)tq) * 256ul + (size_t)(dh * 128 + col_c);
      qv = *(const device uint4*)(q_q + qoff);
    }
    *(threadgroup uint4*)(q_dst + qr * 128 + col_c) = qv;
  }
  simdgroup_barrier(mem_flags::mem_threadgroup);
  qa_ct.load(q_sl);
  simdgroup_barrier(mem_flags::mem_threadgroup);
}

auto s_ct = qk_op.template get_destination_cooperative_tensor<
    metal::remove_addrspace_t<decltype(qa_ct)>, decltype(k_sl), int32_t>();

constexpr auto pv_desc = mpp::tensor_ops::matmul2d_descriptor(
    16, CH_DIM, PV_K, false, false, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
mpp::tensor_ops::matmul2d<pv_desc, metal::execution_simdgroup> pv_op;
tensor<threadgroup int8_t, extents<int, 128, 32>, tensor_inline> Vt(
    sm8.kv[dh], extents<int, 128, 32>(), array<int, 2>({1, 128}));
auto v_sl0 = Vt.template slice<64, 32>(0, 0);
auto v_sl1 = Vt.template slice<64, 32>(64, 0);
auto pa_ct = pv_op.template get_left_input_cooperative_tensor<int8_t, int8_t, int32_t>();
auto o_ct = pv_op.template get_destination_cooperative_tensor<
    metal::remove_addrspace_t<decltype(pa_ct)>, decltype(v_sl0), int32_t>();

float of[32];
#pragma clang loop unroll(full)
for (short i = 0; i < 32; ++i) of[i] = 0.0f;
float max_s = -FLT_MAX;
float sum_s = 0.0f;

const size_t kq_head_base = (size_t)kvh * (size_t)kL * 256ul + (size_t)(dh * 128);
const size_t ks_head_base = (size_t)kvh * (size_t)kL;

const int row_lane = int(lane >> 2);
const device int8_t* kq_base = k_q + kq_head_base + (size_t)col_c;
const device int8_t* vq_base = v_q + kq_head_base + (size_t)col_c;
threadgroup int8_t* kv_ptr = sm8.kv[dh] + row_t * 128 + col_c;
threadgroup float (*k14_ks_t)[32] = sm8.ks_t;
threadgroup uchar (*k14_kvis)[32] = sm8.kvis;
threadgroup int (*k14_kpos_t)[32] = sm8.kpos_t;

auto load_meta_regs = [&](int step_idx, thread int& kp_out, thread bool& vis_out, thread float& ks_out) {
  const int u = step_idx * SB + row_lane;
  const int j = int(lane & 3);
  int b_id = 0;
  if (kL > 0 && u < nsel && j == 0) {
    b_id = blocks[bl_off + (long)u * bl_s2];
  }
  b_id = simd_shuffle(b_id, ushort(lane & ~3));
  int k_pos = 0;
  bool vis = false;
  if (kL > 0 && u < U) {
    if (u < nsel) {
      const int raw = b_id * 4 + j;
      vis = (raw >= 0) && (raw < tok_end);
      k_pos = metal::clamp(raw, 0, kL - 1);
    } else {
      const int raw = complete * 4 + j;
      vis = (j < ntail) && (raw < tok_end);
      k_pos = metal::clamp(raw, 0, kL - 1);
    }
  }
  ks_out = vis ? k_s[ks_head_base + (size_t)k_pos] : 0.0f;
  vis_out = vis;
  kp_out = k_pos;
};

if (nsteps > 0 && dh == 0u) {
  int kp0 = 0; bool vis0 = false; float ks0 = 0.0f;
  load_meta_regs(0, kp0, vis0, ks0);
  k14_ks_t[0][lane] = ks0;
  k14_kvis[0][lane] = vis0 ? 1 : 0;
  k14_kpos_t[0][lane] = kp0;
}
threadgroup_barrier(mem_flags::mem_threadgroup);

uint4 pref[4];
if (nsteps > 0) {
  #pragma clang loop unroll(full)
  for (int p_idx = 0; p_idx < 4; ++p_idx) {
    const int kp = k14_kpos_t[0][p_idx * 4 + row_t];
    pref[p_idx] = *(const device uint4*)(kq_base + (size_t)kp * 256ul);
  }
}

for (int step = 0; step < nsteps; ++step) {
  const int cur_sb = step & 1;
  const int next_sb = cur_sb ^ 1;
  const bool has_next = (step + 1) < nsteps;

  // 1. Store K_lo[step] (0..15), load+store K_hi[step] (16..31) into kv[dh][32*128].
  #pragma clang loop unroll(full)
  for (int p_idx = 0; p_idx < 4; ++p_idx) {
    *(threadgroup uint4*)(kv_ptr + p_idx * (4 * 128)) = pref[p_idx];
  }
  #pragma clang loop unroll(full)
  for (int p_idx = 0; p_idx < 4; ++p_idx) {
    const int kp = k14_kpos_t[cur_sb][16 + p_idx * 4 + row_t];
    *(threadgroup uint4*)(kv_ptr + (16 + p_idx * 4) * 128) = *(const device uint4*)(kq_base + (size_t)kp * 256ul);
  }
  simdgroup_barrier(mem_flags::mem_threadgroup);

  // 2. Prefetch V_lo[step] + meta[step+1], run single 16x32x128 QK.
  #pragma clang loop unroll(full)
  for (int p_idx = 0; p_idx < 4; ++p_idx) {
    const int vp = k14_kpos_t[cur_sb][p_idx * 4 + row_t];
    pref[p_idx] = *(const device uint4*)(vq_base + (size_t)vp * 256ul);
  }
  int kp_next = 0; bool vis_next = false; float ks_next = 0.0f;
  if (dh == 0u && has_next) {
    load_meta_regs(step + 1, kp_next, vis_next, ks_next);
  }
  qk_op.run(qa_ct, k_sl, s_ct);

  // 3. Exchange s_ct + publish meta[step+1].
  {
    threadgroup int32_t* dst = sm8.xchg[dh] + lane * 8;
    #pragma clang loop unroll(full)
    for (short j = 0; j < 4; ++j) {
      dst[j] = s_ct[j];
      dst[4 + j] = s_ct[8 + j];
    }
  }
  if (dh == 0u && has_next) {
    k14_ks_t[next_sb][lane] = ks_next;
    k14_kvis[next_sb][lane] = vis_next ? 1 : 0;
    k14_kpos_t[next_sb][lane] = kp_next;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Store V_lo[step] (0..15) and prefetch V_hi[step] (16..31) BEFORE softmax so V_hi latency hides behind softmax.
  #pragma clang loop unroll(full)
  for (int p_idx = 0; p_idx < 4; ++p_idx) {
    *(threadgroup uint4*)(kv_ptr + p_idx * (4 * 128)) = pref[p_idx];
  }
  #pragma clang loop unroll(full)
  for (int p_idx = 0; p_idx < 4; ++p_idx) {
    const int vp = k14_kpos_t[cur_sb][16 + p_idx * 4 + row_t];
    pref[p_idx] = *(const device uint4*)(vq_base + (size_t)vp * 256ul);
  }

  // 4. Softmax (overlaps V_hi[step] device loads)
  const threadgroup int32_t* peer_i = sm8.xchg[1 - dh] + lane * 8;
  vec<float, 4> sc_v[2];
  #pragma clang loop unroll(full)
  for (short f = 0; f < 2; ++f) {
    const int col_base = (f == 0) ? fn : (fn + 16);
    #pragma clang loop unroll(full)
    for (short j = 0; j < 4; ++j) {
      const int col = col_base + j;
      const bool ok = (k14_kvis[cur_sb][col] != 0);
      const float ks_v = k14_ks_t[cur_sb][col];
      const int sum_qk = s_ct[8 * f + j] + peer_i[4 * f + j];
      sc_v[f][j] = (ok && r0_ok) ? float(sum_qk) * (qs0_sc * ks_v) : -INFINITY;
    }
  }

  float mb = -INFINITY;
  #pragma clang loop unroll(full)
  for (short f = 0; f < 2; ++f) {
    mb = max(mb, max(max(sc_v[f][0], sc_v[f][1]), max(sc_v[f][2], sc_v[f][3])));
  }
  mb = max(mb, simd_shuffle_xor(mb, ushort(1)));
  mb = max(mb, simd_shuffle_xor(mb, ushort(8)));
  const float mn = max(max_s, mb);
  const float fac = (max_s == -FLT_MAX || mn == -FLT_MAX) ? 0.0f : fast::exp2(max_s - mn);
  const float bs = (mb == -INFINITY || mn == -FLT_MAX) ? 0.0f : fast::exp2(mb - mn);
  const float off = LOG127 - mb;
  int rs_i = 0;
  #pragma clang loop unroll(full)
  for (short f = 0; f < 2; ++f) {
    #pragma clang loop unroll(full)
    for (short j = 0; j < 4; ++j) {
      const float v_sc = sc_v[f][j];
      const int p_q = (mb == -INFINITY || !metal::isfinite(v_sc))
          ? 0
          : metal::clamp(int(metal::rint(fast::exp2(v_sc + off))), 0, 127);
      rs_i += p_q;
      pa_ct[8 * f + j] = int8_t(p_q);
      pa_ct[8 * f + 4 + j] = int8_t(0);
    }
  }
  rs_i += simd_shuffle_xor(rs_i, ushort(1));
  rs_i += simd_shuffle_xor(rs_i, ushort(8));
  max_s = mn;
  sum_s = fma(sum_s, fac, float(rs_i) * bs);

  // 5. Store V_hi[step] (16..31) into kv[dh] and sync SG.
  #pragma clang loop unroll(full)
  for (int p_idx = 0; p_idx < 4; ++p_idx) {
    *(threadgroup uint4*)(kv_ptr + (16 + p_idx * 4) * 128) = pref[p_idx];
  }
  simdgroup_barrier(mem_flags::mem_threadgroup);

  // 6. Prefetch K_lo[step+1] while running PV0 + PV1 back-to-back.
  if (has_next) {
    #pragma clang loop unroll(full)
    for (int p_idx = 0; p_idx < 4; ++p_idx) {
      const int kp = k14_kpos_t[next_sb][p_idx * 4 + row_t];
      pref[p_idx] = *(const device uint4*)(kq_base + (size_t)kp * 256ul);
    }
  }
  pv_op.run(pa_ct, v_sl0, o_ct);
  #pragma clang loop unroll(full)
  for (short ch = 0; ch < 4; ++ch) {
    #pragma clang loop unroll(full)
    for (short j = 0; j < 4; ++j) {
      of[ch * 4 + j] = fma(of[ch * 4 + j], fac, float(o_ct[ch * 8 + j]) * bs);
    }
  }
  pv_op.run(pa_ct, v_sl1, o_ct);
  #pragma clang loop unroll(full)
  for (short ch = 0; ch < 4; ++ch) {
    #pragma clang loop unroll(full)
    for (short j = 0; j < 4; ++j) {
      of[16 + ch * 4 + j] = fma(of[16 + ch * 4 + j], fac, float(o_ct[ch * 8 + j]) * bs);
    }
  }
  if (has_next) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

if (r0_ok) {
  const float rr = (sum_s > 0.0f) ? (1.0f / (127.0f * sum_s)) : 0.0f;
  const device float* vm_ptr = vm + (size_t)kvh * vm_strides[1] + (size_t)(dh * 128) * vm_strides[2];
  device T* o_ptr = (device T*)out + ((long)h0 * (long)qL + (long)tq) * D + dh * 128;
  #pragma clang loop unroll(full)
  for (short ch = 0; ch < 8; ++ch) {
    const int col = ch * 16 + int(fn);
    vec<T, 4> w_out;
    #pragma clang loop unroll(full)
    for (short j = 0; j < 4; ++j) {
      const float vm_c = metal::max(vm_ptr[(size_t)(col + j) * vm_strides[2]], 1e-20f);
      w_out[j] = T(of[ch * 4 + j] * (vm_c * rr));
    }
    *(device vec<T, 4>*)(o_ptr + col) = w_out;
  }
}
}

} else {
// GQA > 8: 2-SG cooperative NAX 16x32x64 (2x64B coalesced chunks, ping-pong KV double-buffered)
constexpr int OC = 64;
constexpr int XCHG_STRIDE = 16;
constexpr int XCHG_BUF = 1;
constexpr int SB = 8;
auto stg = sm16.stg;
auto xchg_i = sm16.xchg_i;
auto ks_t = sm16.ks_t;
auto kvis = sm16.kvis;
auto kpos_t = sm16.kpos_t;

const int tq = (K14_GRID_MODE == 1)
    ? (int(threadgroup_position_in_grid.y) * 16 + int(threadgroup_position_in_grid.x))
    : int(threadgroup_position_in_grid.x);
const int kvh = (K14_GRID_MODE == 1)
    ? int(threadgroup_position_in_grid.z)
    : int(threadgroup_position_in_grid.y);
const ushort dh = simdgroup_index_in_threadgroup;
const ushort lane = thread_index_in_simdgroup;
const short qid = lane >> 2;
const short fm = (qid & 4) | ((lane >> 1) & 3);
const short fn = ((qid & 2) | (lane & 1)) * 4;

const int qL = q_q_shape[2];
if (K14_GRID_MODE == 1 && tq >= qL) return;
const int offset = params[0];
const int kL = params[2];
const int KB = params[3];
const float scale2 = as_type<float>(params[4]) * 1.44269504088896340736f;

const int p = offset + tq;
const int complete = (p + 1 > 0) ? ((p + 1) >> 2) : 0;
const int tok_end = metal::min(p + 1, kL);
const int ntail = (tok_end > (complete << 2)) ? (tok_end - (complete << 2)) : 0;

const long bl_off = (long)tq * blocks_strides[1];
const long bl_s2 = blocks_strides[2];
int lo_b = 0;
int hi_b = KB;
while (lo_b < hi_b) {
  const int mid_b = (lo_b + hi_b) >> 1;
  if (blocks[bl_off + (long)mid_b * bl_s2] != 0x7fffffff) {
    lo_b = mid_b + 1;
  } else {
    hi_b = mid_b;
  }
}
const int nsel = lo_b;
const int U = (tok_end > 0) ? (nsel + (ntail > 0 ? 1 : 0)) : 0;
const int nsteps = (U + SB - 1) / SB;

const bool r0_ok = fm < GQA;
const bool r1_ok = (GQA > 8) && ((fm + 8) < GQA);
const int h0 = kvh * GQA + (r0_ok ? fm : 0);
const int h1 = kvh * GQA + (r1_ok ? (fm + 8) : 0);
const float qs0_sc = r0_ok ? (q_s[(size_t)h0 * (size_t)qL + (size_t)tq] * scale2) : 0.0f;
const float qs1_sc = r1_ok ? (q_s[(size_t)h1 * (size_t)qL + (size_t)tq] * scale2) : 0.0f;

// Hoist Q_Q [16, 128] as two [16, 64] chunks per simdgroup dh ONCE into cooperative tensor registers via stg[dh].kv.
{
  const int qr = int(lane >> 1);
  const int chunk = int(lane & 1) * 32;
  if (qr < GQA) {
    const int hq_r = kvh * GQA + qr;
    const size_t qoff = ((size_t)hq_r * (size_t)qL + (size_t)tq) * 256ul + (size_t)(dh * 128 + chunk);
    #pragma clang loop unroll(full)
    for (int c = 0; c < 2; ++c) {
      *(threadgroup uint4*)(stg[dh].kv[0] + qr * CH_DIM + chunk + c * 16) = *(const device uint4*)(q_q + qoff + size_t(c * 16));
      *(threadgroup uint4*)(stg[dh].kv[1] + qr * CH_DIM + chunk + c * 16) = *(const device uint4*)(q_q + qoff + 64ul + size_t(c * 16));
    }
  } else {
    #pragma clang loop unroll(full)
    for (int c = 0; c < 2; ++c) {
      *(threadgroup uint4*)(stg[dh].kv[0] + qr * CH_DIM + chunk + c * 16) = uint4(0);
      *(threadgroup uint4*)(stg[dh].kv[1] + qr * CH_DIM + chunk + c * 16) = uint4(0);
    }
  }
}
simdgroup_barrier(mem_flags::mem_threadgroup);

constexpr auto qk_desc = mpp::tensor_ops::matmul2d_descriptor(
    16, 32, CH_DIM, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
constexpr auto qk_acc_desc = mpp::tensor_ops::matmul2d_descriptor(
    16, 32, CH_DIM, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
mpp::tensor_ops::matmul2d<qk_desc, metal::execution_simdgroup> qk_op;
mpp::tensor_ops::matmul2d<qk_acc_desc, metal::execution_simdgroup> qk_op_acc;
tensor<threadgroup int8_t, extents<int, CH_DIM, 16>, tensor_inline> Qt0(
    stg[dh].kv[0], extents<int, CH_DIM, 16>(), array<int, 2>({1, CH_DIM}));
tensor<threadgroup int8_t, extents<int, CH_DIM, 16>, tensor_inline> Qt1(
    stg[dh].kv[1], extents<int, CH_DIM, 16>(), array<int, 2>({1, CH_DIM}));
tensor<threadgroup int8_t, extents<int, CH_DIM, 32>, tensor_inline> Kt0(
    stg[dh].kv[0], extents<int, CH_DIM, 32>(), array<int, 2>({1, CH_DIM}));
tensor<threadgroup int8_t, extents<int, CH_DIM, 32>, tensor_inline> Kt1(
    stg[dh].kv[1], extents<int, CH_DIM, 32>(), array<int, 2>({1, CH_DIM}));
auto q_sl0 = Qt0.template slice<CH_DIM, 16>(0, 0);
auto q_sl1 = Qt1.template slice<CH_DIM, 16>(0, 0);
auto k_sl0 = Kt0.template slice<CH_DIM, 32>(0, 0);
auto k_sl1 = Kt1.template slice<CH_DIM, 32>(0, 0);
auto qa_ct0 = qk_op.template get_left_input_cooperative_tensor<int8_t, int8_t, int32_t>();
auto qa_ct1 = qk_op.template get_left_input_cooperative_tensor<int8_t, int8_t, int32_t>();
qa_ct0.load(q_sl0);
qa_ct1.load(q_sl1);
simdgroup_barrier(mem_flags::mem_threadgroup);
auto s_ct = qk_op.template get_destination_cooperative_tensor<
    metal::remove_addrspace_t<decltype(qa_ct0)>, decltype(k_sl0), int32_t>();

constexpr auto pv_desc = mpp::tensor_ops::matmul2d_descriptor(
    16, CH_DIM, PV_K, false, false, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
mpp::tensor_ops::matmul2d<pv_desc, metal::execution_simdgroup> pv_op;
tensor<threadgroup int8_t, extents<int, CH_DIM, 32>, tensor_inline> Vt0(
    stg[dh].kv[0], extents<int, CH_DIM, 32>(), array<int, 2>({1, CH_DIM}));
tensor<threadgroup int8_t, extents<int, CH_DIM, 32>, tensor_inline> Vt1(
    stg[dh].kv[1], extents<int, CH_DIM, 32>(), array<int, 2>({1, CH_DIM}));
auto v_sl0 = Vt0.template slice<CH_DIM, 32>(0, 0);
auto v_sl1 = Vt1.template slice<CH_DIM, 32>(0, 0);
auto pa_ct = pv_op.template get_left_input_cooperative_tensor<int8_t, int8_t, int32_t>();
auto o_ct = pv_op.template get_destination_cooperative_tensor<
    metal::remove_addrspace_t<decltype(pa_ct)>, decltype(v_sl0), int32_t>();

float of[OC];
#pragma clang loop unroll(full)
for (short i = 0; i < OC; ++i) of[i] = 0.0f;
float max_s[2] = {-FLT_MAX, -FLT_MAX};
float sum_s[2] = {0.0f, 0.0f};

const size_t kq_head_base = (size_t)kvh * (size_t)kL * 256ul + (size_t)(dh * 128);
const size_t ks_head_base = (size_t)kvh * (size_t)kL;

const int row_lane = int(lane >> 2);
const int col_off = int(lane & 3) * 16;
const device int8_t* kq_base = k_q + kq_head_base + (size_t)col_off;
const device int8_t* vq_base = v_q + kq_head_base + (size_t)col_off;
threadgroup int8_t* kv0_ptr = stg[dh].kv[0] + row_lane * CH_DIM + col_off;
threadgroup int8_t* kv1_ptr = stg[dh].kv[1] + row_lane * CH_DIM + col_off;

auto load_meta_regs = [&](int step_idx, thread int& k_pos_out, thread bool& vis_out, thread float& ks_out) {
  const int u = step_idx * SB + row_lane;
  const int j = int(lane & 3);
  int b_id = 0;
  if (kL > 0 && u < nsel && j == 0) {
    b_id = blocks[bl_off + (long)u * bl_s2];
  }
  b_id = simd_shuffle(b_id, ushort(lane & ~3));
  int k_pos = 0;
  bool vis = false;
  if (kL > 0 && u < U) {
    if (u < nsel) {
      const int raw = b_id * 4 + j;
      vis = (raw >= 0) && (raw < tok_end);
      k_pos = metal::clamp(raw, 0, kL - 1);
    } else {
      const int raw = complete * 4 + j;
      vis = (j < ntail) && (raw < tok_end);
      k_pos = metal::clamp(raw, 0, kL - 1);
    }
  }
  ks_out = vis ? k_s[ks_head_base + (size_t)k_pos] : 0.0f;
  vis_out = vis;
  k_pos_out = k_pos;
};

if (nsteps > 0 && dh == 0u) {
  int kp0 = 0;
  bool vis0 = false;
  float ks0 = 0.0f;
  load_meta_regs(0, kp0, vis0, ks0);
  ks_t[0][lane] = ks0;
  kvis[0][lane] = vis0 ? 1 : 0;
  kpos_t[0][lane] = kp0;
}
threadgroup_barrier(mem_flags::mem_threadgroup);

uint4 pref[4];
if (nsteps > 0) {
  #pragma clang loop unroll(full)
  for (int p_idx = 0; p_idx < 4; ++p_idx) {
    const int kp = kpos_t[0][p_idx * 8 + row_lane];
    pref[p_idx] = *(const device uint4*)(kq_base + (size_t)kp * 256ul);
  }
}

for (int step = 0; step < nsteps; ++step) {
  const int cur_sb = step & 1;
  const int next_sb = cur_sb ^ 1;
  const bool has_next = (step + 1) < nsteps;

  // Store K_ch0[step] into kv[0], then overlap K_ch1[step] prefetch with qk_op(kv[0]).
  #pragma clang loop unroll(full)
  for (int p_idx = 0; p_idx < 4; ++p_idx) {
    *(threadgroup uint4*)(kv0_ptr + p_idx * (8 * CH_DIM)) = pref[p_idx];
  }
  simdgroup_barrier(mem_flags::mem_threadgroup);

  #pragma clang loop unroll(full)
  for (int p_idx = 0; p_idx < 4; ++p_idx) {
    const int kp = kpos_t[cur_sb][p_idx * 8 + row_lane];
    pref[p_idx] = *(const device uint4*)(kq_base + (size_t)kp * 256ul + 64ul);
  }
  qk_op.run(qa_ct0, k_sl0, s_ct);

  // Store K_ch1[step] into kv[1], then overlap V_ch0[step] + meta[step+1] prefetch with qk_op_acc(kv[1]).
  #pragma clang loop unroll(full)
  for (int p_idx = 0; p_idx < 4; ++p_idx) {
    *(threadgroup uint4*)(kv1_ptr + p_idx * (8 * CH_DIM)) = pref[p_idx];
  }
  simdgroup_barrier(mem_flags::mem_threadgroup);

  #pragma clang loop unroll(full)
  for (int p_idx = 0; p_idx < 4; ++p_idx) {
    const int vp = kpos_t[cur_sb][p_idx * 8 + row_lane];
    pref[p_idx] = *(const device uint4*)(vq_base + (size_t)vp * 256ul);
  }
  int kp_next_lane = 0;
  bool vis_next_lane = false;
  float ks_next_lane = 0.0f;
  if (dh == 0u && has_next) {
    load_meta_regs(step + 1, kp_next_lane, vis_next_lane, ks_next_lane);
  }
  qk_op_acc.run(qa_ct1, k_sl1, s_ct);

  const int xbuf = (GQA > 8) ? 0 : cur_sb;
  if constexpr (GQA > 8) {
    #pragma clang loop unroll(full)
    for (short i = 0; i < 16; ++i) xchg_i[xbuf][dh][lane * 16 + i] = s_ct[i];
  } else {
    #pragma clang loop unroll(full)
    for (short j = 0; j < 4; ++j) {
      xchg_i[xbuf][dh][lane * 8 + j] = s_ct[j];
      xchg_i[xbuf][dh][lane * 8 + 4 + j] = s_ct[8 + j];
    }
  }
  if (dh == 0u && has_next) {
    ks_t[next_sb][lane] = ks_next_lane;
    kvis[next_sb][lane] = vis_next_lane ? 1 : 0;
    kpos_t[next_sb][lane] = kp_next_lane;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  vec<float, 8> sc_v[2];
  const threadgroup int32_t* peer_i = xchg_i[xbuf][1 - dh] + lane * XCHG_STRIDE;
  #pragma clang loop unroll(full)
  for (short f = 0; f < 2; ++f) {
    const int col_base = (f == 0) ? fn : (fn + 16);
    #pragma clang loop unroll(full)
    for (short j = 0; j < 4; ++j) {
      const int col = col_base + j;
      const bool ok = (kvis[cur_sb][col] != 0);
      const float ks_v = ks_t[cur_sb][col];
      const int p_idx0 = (GQA > 8) ? (8 * f + j) : (4 * f + j);
      const int sum0 = s_ct[8 * f + j] + peer_i[p_idx0];
      sc_v[f][j] = (ok && r0_ok) ? float(sum0) * (qs0_sc * ks_v) : -INFINITY;
      if constexpr (GQA > 8) {
        const int sum1 = s_ct[8 * f + 4 + j] + peer_i[8 * f + 4 + j];
        sc_v[f][4 + j] = (ok && r1_ok) ? float(sum1) * (qs1_sc * ks_v) : -INFINITY;
      } else {
        sc_v[f][4 + j] = -INFINITY;
      }
    }
  }

  float fac[2] = {1.0f, 1.0f};
  float bs[2] = {0.0f, 0.0f};
  constexpr short NROW_I = (GQA > 8) ? 2 : 1;
  #pragma clang loop unroll(full)
  for (short i = 0; i < NROW_I; ++i) {
    float mb = -INFINITY;
    #pragma clang loop unroll(full)
    for (short f = 0; f < 2; ++f) {
      mb = max(mb, max(max(sc_v[f][4 * i], sc_v[f][4 * i + 1]), max(sc_v[f][4 * i + 2], sc_v[f][4 * i + 3])));
    }
    mb = max(mb, simd_shuffle_xor(mb, ushort(1)));
    mb = max(mb, simd_shuffle_xor(mb, ushort(8)));
    const float mn = max(max_s[i], mb);
    fac[i] = (max_s[i] == -FLT_MAX || mn == -FLT_MAX) ? 0.0f : fast::exp2(max_s[i] - mn);
    bs[i] = (mb == -INFINITY || mn == -FLT_MAX) ? 0.0f : fast::exp2(mb - mn);
    const float off = LOG127 - mb;
    int rs_i = 0;
    #pragma clang loop unroll(full)
    for (short f = 0; f < 2; ++f) {
      #pragma clang loop unroll(full)
      for (short j = 0; j < 4; ++j) {
        const float v_sc = sc_v[f][4 * i + j];
        const int p_q = (mb == -INFINITY || !metal::isfinite(v_sc))
            ? 0
            : metal::clamp(int(metal::rint(fast::exp2(v_sc + off))), 0, 127);
        rs_i += p_q;
        pa_ct[8 * f + 4 * i + j] = int8_t(p_q);
      }
    }
    rs_i += simd_shuffle_xor(rs_i, ushort(1));
    rs_i += simd_shuffle_xor(rs_i, ushort(8));
    max_s[i] = mn;
    sum_s[i] = fma(sum_s[i], fac[i], float(rs_i) * bs[i]);
  }
  if constexpr (GQA <= 8) {
    #pragma clang loop unroll(full)
    for (short f = 0; f < 2; ++f) {
      #pragma clang loop unroll(full)
      for (short j = 0; j < 4; ++j) {
        pa_ct[8 * f + 4 + j] = int8_t(0);
      }
    }
  }

  // Store V_ch0[step] into kv[0], then overlap V_ch1[step] prefetch with pv_op(kv[0]).
  #pragma clang loop unroll(full)
  for (int p_idx = 0; p_idx < 4; ++p_idx) {
    *(threadgroup uint4*)(kv0_ptr + p_idx * (8 * CH_DIM)) = pref[p_idx];
  }
  simdgroup_barrier(mem_flags::mem_threadgroup);

  #pragma clang loop unroll(full)
  for (int p_idx = 0; p_idx < 4; ++p_idx) {
    const int vp = kpos_t[cur_sb][p_idx * 8 + row_lane];
    pref[p_idx] = *(const device uint4*)(vq_base + (size_t)vp * 256ul + 64ul);
  }
  pv_op.run(pa_ct, v_sl0, o_ct);

  if constexpr (GQA > 8) {
    #pragma clang loop unroll(full)
    for (short g = 0; g < 32; ++g) {
      const short sl = (g >> 2) & 1;
      of[g] = fma(of[g], fac[sl], float(o_ct[g]) * bs[sl]);
    }
  } else {
    #pragma clang loop unroll(full)
    for (short ch = 0; ch < 4; ++ch) {
      #pragma clang loop unroll(full)
      for (short j = 0; j < 4; ++j) {
        of[ch * 4 + j] = fma(of[ch * 4 + j], fac[0], float(o_ct[ch * 8 + j]) * bs[0]);
      }
    }
  }

  // Store V_ch1[step] into kv[1], then overlap K_ch0[step+1] prefetch with pv_op(kv[1]).
  #pragma clang loop unroll(full)
  for (int p_idx = 0; p_idx < 4; ++p_idx) {
    *(threadgroup uint4*)(kv1_ptr + p_idx * (8 * CH_DIM)) = pref[p_idx];
  }
  simdgroup_barrier(mem_flags::mem_threadgroup);

  if (has_next) {
    #pragma clang loop unroll(full)
    for (int p_idx = 0; p_idx < 4; ++p_idx) {
      const int kp = kpos_t[next_sb][p_idx * 8 + row_lane];
      pref[p_idx] = *(const device uint4*)(kq_base + (size_t)kp * 256ul);
    }
  }
  pv_op.run(pa_ct, v_sl1, o_ct);

  if constexpr (GQA > 8) {
    #pragma clang loop unroll(full)
    for (short g = 0; g < 32; ++g) {
      const short sl = (g >> 2) & 1;
      of[32 + g] = fma(of[32 + g], fac[sl], float(o_ct[g]) * bs[sl]);
    }
  } else {
    #pragma clang loop unroll(full)
    for (short ch = 0; ch < 4; ++ch) {
      #pragma clang loop unroll(full)
      for (short j = 0; j < 4; ++j) {
        of[16 + ch * 4 + j] = fma(of[16 + ch * 4 + j], fac[0], float(o_ct[ch * 8 + j]) * bs[0]);
      }
    }
  }
  if constexpr (GQA > 8) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
  } else {
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

constexpr short OUT_NROW = (GQA > 8) ? 2 : 1;
const device float* vm_ptr = vm + (size_t)kvh * vm_strides[1] + (size_t)(dh * 128) * vm_strides[2];
#pragma clang loop unroll(full)
for (short i = 0; i < OUT_NROW; ++i) {
  if (i == 0 && !r0_ok) continue;
  if (i == 1 && !r1_ok) continue;
  const float rr = (sum_s[i] > 0.0f) ? (1.0f / (127.0f * sum_s[i])) : 0.0f;
  const int h_out = (i == 0) ? h0 : h1;
  device T* o_ptr = (device T*)out + ((long)h_out * (long)qL + (long)tq) * D + dh * 128;
  #pragma clang loop unroll(full)
  for (short ch = 0; ch < 8; ++ch) {
    const int col = ch * 16 + int(fn);
    vec<T, 4> w_out;
    #pragma clang loop unroll(full)
    for (short j = 0; j < 4; ++j) {
      const float vm_c = metal::max(vm_ptr[(size_t)(col + j) * vm_strides[2]], 1e-20f);
      const short of_idx = (GQA > 8) ? (ch * 8 + 4 * i + j) : (ch * 4 + j);
      w_out[j] = T(of[of_idx] * (vm_c * rr));
    }
    *(device vec<T, 4>*)(o_ptr + col) = w_out;
  }
}
}
#undef sh
#undef uni
#undef ks_t
#undef kvis
#undef kpos_t
#undef sg_tot

#elif QSA_KERNEL == 15

// Small-S / Tree split-K sparse verify attention partials over split (hist_k/v [1, Hk, >=p0, 256] + new_k/v [1, Hk, T, 256]).
// TREE_MODE == 0: causal chain [0..p0+s]; TREE_MODE == 1: historical blocks (<p0/RATIO) + [tail..p0-1] + anc_mask[s] in [p0..p0+T-1].
constexpr int BD = 256;
constexpr int LDK = BK + 8;
constexpr int LDV = BD + 8;
constexpr int NT = 32 * NSG;
constexpr int KT = BK / 8;

const int qL = q_shape[2];
const int Hq = q_shape[1];
const int Hk = nk_shape[1];
const int gqa = Hq / Hk;
const int p0 = params[0];
const int RATIO = params[1];
const int KB = params[3];
const float scale_log2e = as_type<float>(params[4]) * 1.44269504088896340736f;
const int nb_blk_limit = params[5];

const int s = int(threadgroup_position_in_grid.x);
const int hk_id = int(threadgroup_position_in_grid.y);
const int jsp = int(threadgroup_position_in_grid.z);
const ushort lane = ushort(thread_index_in_simdgroup);
const ushort warp = ushort(simdgroup_index_in_threadgroup);
const int tix = int(thread_index_in_threadgroup);

const long bl_off = (long)s * blocks_strides[1];
const long bl_s2 = blocks_strides[2];
int lo_b = 0;
int hi_b = KB;
while (lo_b < hi_b) {
  const int mid_b = (lo_b + hi_b) >> 1;
  if (blocks[bl_off + (long)mid_b * bl_s2] != 0x7fffffff) {
    lo_b = mid_b + 1;
  } else {
    hi_b = mid_b;
  }
}
const int nsel = lo_b;
const int sel_len = nsel * RATIO;

threadgroup int anc_pos[16];
threadgroup int n_anc_tg;
int n_anc = 0;
int hist_complete = 0;
int n_htail = 0;
int tail_start = 0;
int tok_end = 0;
int n_htail_eff = 0;
int n_anc_tail_off = 0;
int n_extra_node = 0;
int L = 0;

if constexpr (TREE_MODE != 0) {
  if (tix == 0) {
    const uint msk = anc_mask[s];
    int na = 0;
    const int lim = metal::min(nk_shape[2], 16);
    for (int u = 0; u < lim; ++u) {
      if ((msk >> u) & 1u) anc_pos[na++] = p0 + u;
    }
    n_anc_tg = na;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  n_anc = n_anc_tg;
  hist_complete = (p0 > 0) ? (p0 / RATIO) : 0;
  tail_start = hist_complete * RATIO;
  n_htail = (p0 > tail_start) ? (p0 - tail_start) : 0;
  n_extra_node = (nb_blk_limit > 0) ? ((n_htail + n_anc) / RATIO) : 0;
  if (n_extra_node > 0) {
    n_anc_tail_off = n_extra_node * RATIO - n_htail;
    n_htail_eff = 0;
  } else {
    n_anc_tail_off = 0;
    n_htail_eff = n_htail;
  }
  const int n_anc_tail = (n_anc > n_anc_tail_off) ? (n_anc - n_anc_tail_off) : 0;
  L = sel_len + n_htail_eff + n_anc_tail;
} else {
  const int p = p0 + s;
  const int complete = (p + 1 > 0) ? ((p + 1) / RATIO) : 0;
  tail_start = complete * RATIO;
  tok_end = metal::min(p + 1, p0 + qL);
  const int ntail = (tok_end > tail_start) ? (tok_end - tail_start) : 0;
  L = (tok_end > 0) ? (sel_len + ntail) : 0;
}

const int tiles = (L + BK - 1) / BK;
const int tiles_per = (tiles + NSPLIT - 1) / NSPLIT;
const int t_lo = jsp * tiles_per * BK;
const int t_hi = metal::min(L, t_lo + tiles_per * BK);

const long hk_base = (long)hk_id * hk_strides[1];
const long hv_base = (long)hk_id * hv_strides[1];
const long nk_base = (long)hk_id * nk_strides[1];
const long nv_base = (long)hk_id * nv_strides[1];
const bool hk_vec = (p0 > 0) && (reinterpret_cast<ulong>(hk) & 15ul) == 0 && hk_strides[3] == 1 &&
    (hk_strides[1] & 7) == 0 && (hk_strides[2] & 7) == 0;
const bool hv_vec = (p0 > 0) && (reinterpret_cast<ulong>(hv) & 15ul) == 0 && hv_strides[3] == 1 &&
    (hv_strides[1] & 7) == 0 && (hv_strides[2] & 7) == 0;
const bool nk_vec = (reinterpret_cast<ulong>(nk) & 15ul) == 0 && nk_strides[3] == 1 &&
    (nk_strides[1] & 7) == 0 && (nk_strides[2] & 7) == 0;
const bool nv_vec = (reinterpret_cast<ulong>(nv) & 15ul) == 0 && nv_strides[3] == 1 &&
    (nv_strides[1] & 7) == 0 && (nv_strides[2] & 7) == 0;

threadgroup T KVs[LDK * BD];
threadgroup T* Ks = KVs;
threadgroup T* Vs = KVs;
threadgroup bool tok_valid[BK];

const short2 sc = tnx_sg_coord(lane);
const short sn = sc.x;
const short sm = sc.y;
const short tm = 8 * short(warp);
const int Ks_off = sm * LDK + sn;
const int Vs_off = sm * LDV + sn;
const int row = tm + sm;
const bool row_ok = row < gqa;

float2 Qfrag[BD / 8];
if (row_ok) {
  const long q_row = (long)(hk_id * gqa + row) * q_strides[1] + (long)s * q_strides[2];
  for (int dd = 0; dd < BD / 8; ++dd) {
    const int d0 = dd * 8 + sn;
    Qfrag[dd] = float2(float(q[q_row + (long)d0 * q_strides[3]]), float(q[q_row + (long)(d0 + 1) * q_strides[3]]));
  }
} else {
  for (int dd = 0; dd < BD / 8; ++dd) Qfrag[dd] = float2(0.0f);
}
float2 Ofrag[BD / 8];
for (int i = 0; i < BD / 8; ++i) Ofrag[i] = float2(0.0f);
float max_score = -3.0e38f;
float sum_score = 0.0f;

const int kL_tot = p0 + nk_shape[2];

for (int t0 = t_lo; t0 < t_hi; t0 += BK) {
  const int rows_k = metal::min(BK, t_hi - t0);
  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
  for (int i = tix; i < BK * (BD / 8); i += NT) {
    const int r_k = i >> 5;
    const int c8 = i & 31;
    T e[8] = {};
    if (r_k < rows_k) {
      const int vi = t0 + r_k;
      int pos_raw = 0;
      bool ok_t = false;
      if constexpr (TREE_MODE != 0) {
        if (vi < sel_len) {
          const int b_i = vi / RATIO;
          const int r_in_b = vi - b_i * RATIO;
          const int b_id = blocks[bl_off + (long)b_i * bl_s2];
          if (nb_blk_limit > 0 && b_id >= hist_complete) {
            if (b_id < hist_complete + n_extra_node) {
              const int slot = (b_id - hist_complete) * RATIO + r_in_b;
              if (slot < n_htail) {
                pos_raw = tail_start + slot;
                ok_t = (pos_raw >= 0 && pos_raw < p0);
              } else {
                const int ai = slot - n_htail;
                pos_raw = (ai < n_anc) ? anc_pos[ai] : 0;
                ok_t = (ai < n_anc && pos_raw >= p0 && pos_raw < kL_tot);
              }
            } else {
              ok_t = false;
            }
          } else {
            pos_raw = b_id * RATIO + r_in_b;
            ok_t = (pos_raw >= 0 && pos_raw < p0);
          }
        } else if (vi < sel_len + n_htail_eff) {
          pos_raw = tail_start + (vi - sel_len);
          ok_t = (pos_raw >= 0 && pos_raw < p0);
        } else {
          const int ai = n_anc_tail_off + (vi - sel_len - n_htail_eff);
          pos_raw = (ai < n_anc) ? anc_pos[ai] : 0;
          ok_t = (ai < n_anc && pos_raw >= p0 && pos_raw < kL_tot);
        }
      } else {
        if (vi < sel_len) {
          const int b_i = vi / RATIO;
          pos_raw = blocks[bl_off + (long)b_i * bl_s2] * RATIO + (vi - b_i * RATIO);
        } else {
          pos_raw = tail_start + (vi - sel_len);
        }
        ok_t = (pos_raw >= 0 && pos_raw < tok_end);
      }
      if (c8 == 0) tok_valid[r_k] = ok_t;
      const int pos = (kL_tot > 0) ? metal::clamp(pos_raw, 0, kL_tot - 1) : 0;
      if (pos < p0) {
        const long rb = hk_base + (long)pos * hk_strides[2];
        if (hk_vec) {
          tnx_unpack8_elem(*((const device uint4*)(hk + rb) + c8), e);
        } else {
          for (int j = 0; j < 8; ++j) e[j] = T(hk[rb + (long)(c8 * 8 + j) * hk_strides[3]]);
        }
      } else {
        const long rb = nk_base + (long)(pos - p0) * nk_strides[2];
        if (nk_vec) {
          tnx_unpack8_elem(*((const device uint4*)(nk + rb) + c8), e);
        } else {
          for (int j = 0; j < 8; ++j) e[j] = T(nk[rb + (long)(c8 * 8 + j) * nk_strides[3]]);
        }
      }
    } else if (c8 == 0) {
      tok_valid[r_k] = false;
    }
    const int cb = c8 * 8;
    for (int j = 0; j < 8; ++j) Ks[(cb + j) * LDK + r_k] = e[j];
  }
  threadgroup_barrier(metal::mem_flags::mem_threadgroup);

  float2 Sfrag[KT];
  for (int i = 0; i < KT; ++i) Sfrag[i] = float2(0.0f);
  for (int dd = 0; dd < BD / 8; ++dd) {
    const float2 qf = Qfrag[dd];
    const int kbase = Ks_off + dd * 8 * LDK;
    for (int kt = 0; kt < KT; ++kt) {
      const float2 kf = float2(float(Ks[kbase + kt * 8]), float(Ks[kbase + kt * 8 + 1]));
      tnx_sg_mma(Sfrag[kt], qf, kf);
    }
  }
  for (int kt = 0; kt < KT; ++kt) Sfrag[kt] *= scale_log2e;
  for (int kt = 0; kt < KT; ++kt) {
    if (kt * 8 + sn >= rows_k || !tok_valid[kt * 8 + sn]) Sfrag[kt].x = -INFINITY;
    if (kt * 8 + sn + 1 >= rows_k || !tok_valid[kt * 8 + sn + 1]) Sfrag[kt].y = -INFINITY;
  }

  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
  for (int i = tix; i < BK * (BD / 8); i += NT) {
    const int r_v = i >> 5;
    const int c8 = i & 31;
    uint4 w = uint4(0);
    if (r_v < rows_k) {
      const int vi = t0 + r_v;
      int pos_raw = 0;
      if constexpr (TREE_MODE != 0) {
        if (vi < sel_len) {
          const int b_i = vi / RATIO;
          const int r_in_b = vi - b_i * RATIO;
          const int b_id = blocks[bl_off + (long)b_i * bl_s2];
          if (nb_blk_limit > 0 && b_id >= hist_complete) {
            if (b_id < hist_complete + n_extra_node) {
              const int slot = (b_id - hist_complete) * RATIO + r_in_b;
              if (slot < n_htail) {
                pos_raw = tail_start + slot;
              } else {
                const int ai = slot - n_htail;
                pos_raw = (ai < n_anc) ? anc_pos[ai] : 0;
              }
            }
          } else {
            pos_raw = b_id * RATIO + r_in_b;
          }
        } else if (vi < sel_len + n_htail_eff) {
          pos_raw = tail_start + (vi - sel_len);
        } else {
          const int ai = n_anc_tail_off + (vi - sel_len - n_htail_eff);
          pos_raw = (ai < n_anc) ? anc_pos[ai] : 0;
        }
      } else {
        if (vi < sel_len) {
          const int b_i = vi / RATIO;
          pos_raw = blocks[bl_off + (long)b_i * bl_s2] * RATIO + (vi - b_i * RATIO);
        } else {
          pos_raw = tail_start + (vi - sel_len);
        }
      }
      const int pos = (kL_tot > 0) ? metal::clamp(pos_raw, 0, kL_tot - 1) : 0;
      if (pos < p0) {
        const long rb = hv_base + (long)pos * hv_strides[2];
        if (hv_vec) {
          w = *((const device uint4*)(hv + rb) + c8);
        } else {
          T e[8];
          for (int j = 0; j < 8; ++j) e[j] = T(hv[rb + (long)(c8 * 8 + j) * hv_strides[3]]);
          w = tnx_pack8_elem(e);
        }
      } else {
        const long rb = nv_base + (long)(pos - p0) * nv_strides[2];
        if (nv_vec) {
          w = *((const device uint4*)(nv + rb) + c8);
        } else {
          T e[8];
          for (int j = 0; j < 8; ++j) e[j] = T(nv[rb + (long)(c8 * 8 + j) * nv_strides[3]]);
          w = tnx_pack8_elem(e);
        }
      }
    }
    *((threadgroup uint4*)(Vs + r_v * LDV) + c8) = w;
  }

  float new_max = max_score;
  for (int kt = 0; kt < KT; ++kt) new_max = metal::max(new_max, tnx_sg_row_max(Sfrag[kt]));
  float rowsum = 0.0f;
  for (int kt = 0; kt < KT; ++kt) {
    Sfrag[kt] = metal::exp2(Sfrag[kt] - new_max);
    rowsum += tnx_sg_row_sum(Sfrag[kt]);
  }
  const float factor = (max_score == -3.0e38f) ? 0.0f : metal::exp2(max_score - new_max);
  max_score = new_max;
  sum_score = sum_score * factor + rowsum;
  for (int i = 0; i < BD / 8; ++i) Ofrag[i] *= factor;

  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
  for (int id = 0; id < BD / 8; ++id) {
    const int vbase = Vs_off + id * 8;
    for (int kt = 0; kt < KT; ++kt) {
      const float2 vf = float2(float(Vs[vbase + kt * 8 * LDV]), float(Vs[vbase + kt * 8 * LDV + 1]));
      tnx_sg_mma(Ofrag[id], Sfrag[kt], vf);
    }
  }
}

if (row_ok) {
  const int hq_id = hk_id * gqa + row;
  const long pidx = ((long)hq_id * (long)qL + (long)s) * NSPLIT + jsp;
  device float* Aptr = pacc + pidx * BD + sn;
  for (int id = 0; id < BD / 8; ++id) {
    Aptr[id * 8] = Ofrag[id].x;
    Aptr[id * 8 + 1] = Ofrag[id].y;
  }
  if (sn == 0) {
    const bool empty = (t_lo >= t_hi) || (sum_score <= 0.0f);
    pml[pidx * 2] = empty ? -INFINITY : max_score;
    pml[pidx * 2 + 1] = empty ? 0.0f : sum_score;
  }
}

#elif QSA_KERNEL == 16

// TG-shared S<=16 / Tree split-KV sparse verify attention partials over (hist_k/v + new_k/v).
// Grid: (NS * GQA * 32, Hk, seq_len), TG: (GQA * 32, 1, 1) -> writes pacc/pml in tnx_qsa_small_s_merge layout.
const int qL = q_shape[2];
const int hk_id = int(threadgroup_position_in_grid.y);
const int s = int(threadgroup_position_in_grid.z);
const int split = int(threadgroup_position_in_grid.x);
const ushort lane = ushort(thread_index_in_simdgroup);
const int sgid = int(simdgroup_index_in_threadgroup);
const int tix = int(thread_index_in_threadgroup);
const int head = hk_id * GQA + sgid;

const int p0 = params[0];
const int RATIO = params[1];
const int KB = params[3];
const float scale_log2e = as_type<float>(params[4]) * 1.44269504088896340736f;
const int nb_blk_limit = params[5];

const long bl_off = (long)s * blocks_strides[1];
const long bl_s2 = blocks_strides[2];
threadgroup int nsel_tg;
threadgroup int anc_pos[32];
threadgroup int n_anc_tg;
threadgroup uint4 k_tg[8][32];
threadgroup uint4 v_tg[8][32];
threadgroup uchar tok_ok_tg[8];

if (tix == 0) {
  int lo_b = 0;
  int hi_b = KB;
  while (lo_b < hi_b) {
    const int mid_b = (lo_b + hi_b) >> 1;
    if (blocks[bl_off + (long)mid_b * bl_s2] != 0x7fffffff) {
      lo_b = mid_b + 1;
    } else {
      hi_b = mid_b;
    }
  }
  nsel_tg = lo_b;
  if constexpr (TREE_MODE != 0) {
    const uint msk = anc_mask[s];
    int na = 0;
    const int lim = metal::min(nk_shape[2], 32);
    for (int u = 0; u < lim; ++u) {
      if ((msk >> u) & 1u) anc_pos[na++] = p0 + u;
    }
    n_anc_tg = na;
  }
}
threadgroup_barrier(mem_flags::mem_threadgroup);

const int nsel = nsel_tg;
const int sel_len = nsel * RATIO;

int n_anc = 0;
int hist_complete = 0;
int n_htail = 0;
int tail_start = 0;
int tok_end = 0;
int n_htail_eff = 0;
int n_anc_tail_off = 0;
int n_extra_node = 0;
int L = 0;

if constexpr (TREE_MODE != 0) {
  n_anc = n_anc_tg;
  hist_complete = (p0 > 0) ? (p0 / RATIO) : 0;
  tail_start = hist_complete * RATIO;
  n_htail = (p0 > tail_start) ? (p0 - tail_start) : 0;
  n_extra_node = (nb_blk_limit > 0) ? ((n_htail + n_anc) / RATIO) : 0;
  if (n_extra_node > 0) {
    n_anc_tail_off = n_extra_node * RATIO - n_htail;
    n_htail_eff = 0;
  } else {
    n_anc_tail_off = 0;
    n_htail_eff = n_htail;
  }
  const int n_anc_tail = (n_anc > n_anc_tail_off) ? (n_anc - n_anc_tail_off) : 0;
  L = sel_len + n_htail_eff + n_anc_tail;
} else {
  const int p = p0 + s;
  const int complete = (p + 1 > 0) ? ((p + 1) / RATIO) : 0;
  tail_start = complete * RATIO;
  tok_end = metal::min(p + 1, p0 + qL);
  const int ntail = (tok_end > tail_start) ? (tok_end - tail_start) : 0;
  L = (tok_end > 0) ? (sel_len + ntail) : 0;
}

const int j_lo = split * CH;
const int j_hi = metal::min(j_lo + CH, L);

const long q_base = (long)head * q_strides[1] + (long)s * q_strides[2];
const long hk_base = (long)hk_id * hk_strides[1];
const long hv_base = (long)hk_id * hv_strides[1];
const long nk_base = (long)hk_id * nk_strides[1];
const long nv_base = (long)hk_id * nv_strides[1];
const bool q_vec = (reinterpret_cast<ulong>(q) & 15ul) == 0 && q_strides[3] == 1 && (q_strides[1] & 7) == 0 && (q_strides[2] & 7) == 0;
const bool hk_vec = (p0 > 0) && (reinterpret_cast<ulong>(hk) & 15ul) == 0 && hk_strides[3] == 1 && (hk_strides[1] & 7) == 0 && (hk_strides[2] & 7) == 0;
const bool hv_vec = (p0 > 0) && (reinterpret_cast<ulong>(hv) & 15ul) == 0 && hv_strides[3] == 1 && (hv_strides[1] & 7) == 0 && (hv_strides[2] & 7) == 0;
const bool nk_vec = (reinterpret_cast<ulong>(nk) & 15ul) == 0 && nk_strides[3] == 1 && (nk_strides[1] & 7) == 0 && (nk_strides[2] & 7) == 0;
const bool nv_vec = (reinterpret_cast<ulong>(nv) & 15ul) == 0 && nv_strides[3] == 1 && (nv_strides[1] & 7) == 0 && (nv_strides[2] & 7) == 0;

float qf[8];
if (q_vec) {
  tnx_unpack8_f32(*((const device uint4*)(q + q_base) + lane), qf);
} else {
  for (int d = 0; d < 8; ++d) qf[d] = float(q[q_base + (long)(lane * 8 + d) * q_strides[3]]);
}
#pragma clang loop unroll(full)
for (int d = 0; d < 8; ++d) qf[d] *= scale_log2e;

float m_acc = -3.0e38f;
float l_acc = 0.0f;
float acc[8];
#pragma clang loop unroll(full)
for (int d = 0; d < 8; ++d) acc[d] = 0.0f;

const int kL_tot = p0 + nk_shape[2];

if (j_lo < j_hi) {
  for (int bi = 0; bi < CH / 8; ++bi) {
    const int jb = j_lo + bi * 8;
    if (jb >= j_hi) break;
    if (bi > 0) threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int i = sgid; i < 8; i += GQA) {
      const int vi = jb + i;
      int pos_raw = 0;
      bool ok_t = false;
      if (vi < j_hi) {
        if constexpr (TREE_MODE != 0) {
          if (vi < sel_len) {
            const int b_i = vi / RATIO;
            const int r_in_b = vi - b_i * RATIO;
            const int b_id = blocks[bl_off + (long)b_i * bl_s2];
            if (nb_blk_limit > 0 && b_id >= hist_complete) {
              if (b_id < hist_complete + n_extra_node) {
                const int slot = (b_id - hist_complete) * RATIO + r_in_b;
                if (slot < n_htail) {
                  pos_raw = tail_start + slot;
                  ok_t = (pos_raw >= 0 && pos_raw < p0);
                } else {
                  const int ai = slot - n_htail;
                  pos_raw = (ai < n_anc) ? anc_pos[ai] : 0;
                  ok_t = (ai < n_anc && pos_raw >= p0 && pos_raw < kL_tot);
                }
              } else {
                ok_t = false;
              }
            } else {
              pos_raw = b_id * RATIO + r_in_b;
              ok_t = (pos_raw >= 0 && pos_raw < p0);
            }
          } else if (vi < sel_len + n_htail_eff) {
            pos_raw = tail_start + (vi - sel_len);
            ok_t = (pos_raw >= 0 && pos_raw < p0);
          } else {
            const int ai = n_anc_tail_off + (vi - sel_len - n_htail_eff);
            pos_raw = (ai < n_anc) ? anc_pos[ai] : 0;
            ok_t = (ai < n_anc && pos_raw >= p0 && pos_raw < kL_tot);
          }
        } else {
          if (vi < sel_len) {
            const int b_i = vi / RATIO;
            pos_raw = blocks[bl_off + (long)b_i * bl_s2] * RATIO + (vi - b_i * RATIO);
          } else {
            pos_raw = tail_start + (vi - sel_len);
          }
          ok_t = (pos_raw >= 0 && pos_raw < tok_end);
        }
      }
      if (lane == 0u) tok_ok_tg[i] = ok_t ? 1u : 0u;
      if (ok_t) {
        const int pos = (kL_tot > 0) ? metal::clamp(pos_raw, 0, kL_tot - 1) : 0;
        if (pos < p0) {
          const long rb_k = hk_base + (long)pos * hk_strides[2];
          if (hk_vec) {
            k_tg[i][lane] = *((const device uint4*)(hk + rb_k) + lane);
          } else {
            T ke[8];
            for (int d = 0; d < 8; ++d) ke[d] = T(hk[rb_k + (long)(lane * 8 + d) * hk_strides[3]]);
            k_tg[i][lane] = tnx_pack8_elem(ke);
          }
          const long rb_v = hv_base + (long)pos * hv_strides[2];
          if (hv_vec) {
            v_tg[i][lane] = *((const device uint4*)(hv + rb_v) + lane);
          } else {
            T ve[8];
            for (int d = 0; d < 8; ++d) ve[d] = T(hv[rb_v + (long)(lane * 8 + d) * hv_strides[3]]);
            v_tg[i][lane] = tnx_pack8_elem(ve);
          }
        } else {
          const long rb_k = nk_base + (long)(pos - p0) * nk_strides[2];
          if (nk_vec) {
            k_tg[i][lane] = *((const device uint4*)(nk + rb_k) + lane);
          } else {
            T ke[8];
            for (int d = 0; d < 8; ++d) ke[d] = T(nk[rb_k + (long)(lane * 8 + d) * nk_strides[3]]);
            k_tg[i][lane] = tnx_pack8_elem(ke);
          }
          const long rb_v = nv_base + (long)(pos - p0) * nv_strides[2];
          if (nv_vec) {
            v_tg[i][lane] = *((const device uint4*)(nv + rb_v) + lane);
          } else {
            T ve[8];
            for (int d = 0; d < 8; ++d) ve[d] = T(nv[rb_v + (long)(lane * 8 + d) * nv_strides[3]]);
            v_tg[i][lane] = tnx_pack8_elem(ve);
          }
        }
      } else {
        k_tg[i][lane] = uint4(0);
        v_tg[i][lane] = uint4(0);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float part[8];
    #pragma clang loop unroll(full)
    for (int i = 0; i < 8; ++i) {
      float kf[8];
      tnx_unpack8_f32(k_tg[i][lane], kf);
      float a0 = qf[0] * kf[0], a1 = qf[1] * kf[1];
      a0 = fma(qf[2], kf[2], a0); a1 = fma(qf[3], kf[3], a1);
      a0 = fma(qf[4], kf[4], a0); a1 = fma(qf[5], kf[5], a1);
      a0 = fma(qf[6], kf[6], a0); a1 = fma(qf[7], kf[7], a1);
      part[i] = a0 + a1;
    }
    const float total = tnx_reduce8(part, lane);
    const bool lane_valid = (tok_ok_tg[lane >> 2] != 0u) && (jb + int(lane >> 2) < j_hi);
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
      tnx_unpack8_f32(v_tg[i][lane], vf);
      const float pi = simd_shuffle(p_wt, ushort(4 * i));
      #pragma clang loop unroll(full)
      for (int d = 0; d < 8; ++d) acc[d] = fma(pi, vf[d], acc[d]);
    }
  }
}

const long pidx = ((long)head * (long)qL + (long)s) * (long)NS + (long)split;
device float* pa = pacc + pidx * 256 + (long)lane * 8;
*((device float4*)pa) = float4(acc[0], acc[1], acc[2], acc[3]);
*((device float4*)(pa + 4)) = float4(acc[4], acc[5], acc[6], acc[7]);
if (lane == 0) {
  const bool empty = (j_lo >= j_hi) || (l_acc <= 0.0f);
  pml[pidx * 2] = empty ? -INFINITY : m_acc;
  pml[pidx * 2 + 1] = empty ? 0.0f : l_acc;
}

#elif QSA_KERNEL == 17

const uint lane = thread_index_in_simdgroup;
const int r = int(threadgroup_position_in_grid.x);
const int b_idx = int(threadgroup_position_in_grid.y);

const int n_q = PARAMS[0];
const int n_extra = PARAMS[1];
const int ratio = PARAMS[2];
const int rope_dims = PARAMS[3];
const int abs_blk0 = PARAMS[4];
const float rope_theta = as_type<float>(PARAMS[5]);
const float eps = as_type<float>(PARAMS[6]);

if (r >= n_q || b_idx >= n_extra) return;

const int vis_idx = b_idx * n_q + r;
if (VFLAGS[vis_idx] == 0) {
  if (lane == 0u) OUT[r * n_extra + b_idx] = -INFINITY;
  return;
}

float acc0 = 0.0f;
float acc1 = 0.0f;
float acc2 = 0.0f;
float acc3 = 0.0f;
const int g_base = vis_idx * ratio;
for (int j = 0; j < ratio; ++j) {
  const size_t row_off = size_t(GIDS[g_base + j]) * 128u;
  acc0 += float(CAT[row_off + lane]);
  acc1 += float(CAT[row_off + lane + 32u]);
  acc2 += float(CAT[row_off + lane + 64u]);
  acc3 += float(CAT[row_off + lane + 96u]);
}

const float inv_r = 1.0f / float(ratio);
float v0 = float(bfloat(acc0 * inv_r));
float v1 = float(bfloat(acc1 * inv_r));
float v2 = float(bfloat(acc2 * inv_r));
float v3 = float(bfloat(acc3 * inv_r));

const float ss = simd_sum(v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3);
const float inv_rms = metal::rsqrt(ss * (1.0f / 128.0f) + eps);
v0 = float(bfloat((v0 * inv_rms) * float(KNORM[lane])));
v1 = float(bfloat((v1 * inv_rms) * float(KNORM[lane + 32u])));
v2 = float(bfloat((v2 * inv_rms) * float(KNORM[lane + 64u])));
v3 = float(bfloat((v3 * inv_rms) * float(KNORM[lane + 96u])));

if (rope_dims == 64) {
  const float pos = float(abs_blk0 + b_idx * ratio);
  const float inv_freq = metal::pow(rope_theta, -float(2u * lane) / 64.0f);
  const float ang = pos * inv_freq;
  const float cs = metal::cos(ang);
  const float sn = metal::sin(ang);
  const float r0 = v0 * cs - v1 * sn;
  const float r1 = v0 * sn + v1 * cs;
  v0 = r0;
  v1 = r1;
}

float total = 0.0f;
#pragma clang loop unroll(full)
for (int h = 0; h < 4; ++h) {
  const size_t q_off = size_t(h * n_q + r) * 128u;
  const float q0 = float(Q_ROPE[q_off + lane]);
  const float q1 = float(Q_ROPE[q_off + lane + 32u]);
  const float q2 = float(Q_ROPE[q_off + lane + 64u]);
  const float q3 = float(Q_ROPE[q_off + lane + 96u]);
  const float dh = simd_sum(metal::fma(q0, v0, metal::fma(q1, v1, metal::fma(q2, v2, q3 * v3))));
  total += metal::max(0.0f, dh);
}

if (lane == 0u) {
  OUT[r * n_extra + b_idx] = total;
}

#elif QSA_KERNEL == 18

#ifndef QSA_SCORE_DEC_EXTRA
#define QSA_SCORE_DEC_EXTRA 0
#endif
#ifndef QSA_SCORE_JOIN4_NAX
#define QSA_SCORE_JOIN4_NAX 0
#endif

// Decode (S=1..16; JOIN4_NAX S=1..8) fused QSA block score:
// Q [1, 4, ROWS, 128] bf16, POOL [1, nb, 128] bf16 -> OUT [1, ROWS, nb(+n_extra)] f32.
// Default (QSA_SCORE_JOIN4_NAX == 0): register-direct, Grid: (((nb + 15) / 16) * 256, 1, 1), TG: (256, 1, 1).
// Opt-in #1751 (QSA_SCORE_JOIN4_NAX == 1): 4-head joined 32x64 NAX matmul2d per 64-block slab,
// Grid: ((((nb + 63) / 64) + n_extra) * 128, 1, 1), TG: (128, 1, 1) (NSG = 4, ROWS <= 8).
#if QSA_SCORE_JOIN4_NAX != 0
static_assert(ROWS >= 1 && ROWS <= 8, "QSA_SCORE_JOIN4_NAX requires ROWS 1..8");
#else
static_assert(ROWS >= 1 && ROWS <= 16, "ROWS must be 1..16");
#endif
#if QSA_SCORE_DEC_EXTRA == 0
#if QSA_SCORE_JOIN4_NAX != 0
constexpr uint NSG = 4u;
constexpr uint SLAB = 64u;
constexpr uint R_TG = 32u;
constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
    (int)R_TG, (int)SLAB, 16, false, true, true,
    mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroups<NSG>> op;

const uint nb = (uint)POOL_shape[1];
const uint n0 = threadgroup_position_in_grid.x * SLAB;
auto tp = metal::tensor((device bfloat*)POOL, metal::dextents<int, 2>(128, (int)nb));
auto tq0 = metal::tensor((device bfloat*)Q, metal::dextents<int, 2>(128, ROWS * 4));
auto ct_c = op.template get_destination_cooperative_tensor<decltype(tq0), decltype(tp), float>();

threadgroup float partial[R_TG * SLAB];
auto tile = metal::tensor(partial, metal::dextents<int, 2>((int)SLAB, (int)R_TG));
#pragma unroll
for (ushort e = 0; e < ct_c.get_capacity(); ++e) if (ct_c.is_valid_element(e)) ct_c[e] = 0.0f;
#pragma unroll
for (int ks = 0; ks < 8; ++ks) {
  auto sa = tq0.slice(ks * 16, 0);
  auto sb = tp.slice(ks * 16, (int)n0);
  op.run(sa, sb, ct_c);
}
ct_c.store(tile);
threadgroup_barrier(mem_flags::mem_threadgroup);
for (uint i = thread_index_in_threadgroup; i < uint(ROWS) * SLAB; i += NSG * 32u) {
  const uint b = n0 + (i % SLAB);
  float sum = 0.0f;
  #pragma unroll
  for (uint h = 0u; h < 4u; ++h) sum += metal::max(partial[h * uint(ROWS) * SLAB + i], 0.0f);
  if (b < nb) OUT[(ulong)(i / SLAB) * (ulong)nb + (ulong)b] = sum;
}
#else
const uint nb = (uint)POOL_shape[1];
const uint sgid = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const uint half_sg = lane >> 4;
const uint lk = lane & 15u;
const uint blk = threadgroup_position_in_grid.x * 16u + sgid * 2u + half_sg;
if (blk >= nb) return;

float pk[8];
const device bfloat* p_ptr = POOL + (ulong)blk * 128ul + (ulong)lk * 8ul;
if ((reinterpret_cast<ulong>(POOL) & 15ul) == 0ul) {
  tnx_unpack8_f32(*(const device uint4*)p_ptr, pk);
} else {
  #pragma clang loop unroll(full)
  for (int d = 0; d < 8; ++d) pk[d] = float(p_ptr[d]);
}

const bool q_vec = (reinterpret_cast<ulong>(Q) & 15ul) == 0ul;
for (int r = 0; r < ROWS; ++r) {
  float sum_r = 0.0f;
  #pragma clang loop unroll(full)
  for (int h = 0; h < 4; ++h) {
    const device bfloat* q_ptr = Q + ((ulong)h * (ulong)ROWS + (ulong)r) * 128ul + (ulong)lk * 8ul;
    float qf[8];
    if (q_vec) {
      tnx_unpack8_f32(*(const device uint4*)q_ptr, qf);
    } else {
      #pragma clang loop unroll(full)
      for (int d = 0; d < 8; ++d) qf[d] = float(q_ptr[d]);
    }
    float d0 = qf[0] * pk[0], d1 = qf[1] * pk[1];
    d0 = metal::fma(qf[2], pk[2], d0); d1 = metal::fma(qf[3], pk[3], d1);
    d0 = metal::fma(qf[4], pk[4], d0); d1 = metal::fma(qf[5], pk[5], d1);
    d0 = metal::fma(qf[6], pk[6], d0); d1 = metal::fma(qf[7], pk[7], d1);
    float d = d0 + d1;
    d += simd_shuffle_xor(d, ushort(1));
    d += simd_shuffle_xor(d, ushort(2));
    d += simd_shuffle_xor(d, ushort(4));
    d += simd_shuffle_xor(d, ushort(8));
    sum_r += metal::max(d, 0.0f);
  }
  if (lk == 0u) OUT[(ulong)r * (ulong)nb + (ulong)blk] = sum_r;
}
#endif
#else
const int n_q = PARAMS[0];
const int nb_hist = PARAMS[1];
const int n_extra = PARAMS[2];
const int ratio = PARAMS[3];
const int n_htail = PARAMS[4];
const int rope_dims = PARAMS[5];
const int abs_blk0 = PARAMS[6];
const float rope_theta = as_type<float>(PARAMS[7]);
const float eps = as_type<float>(PARAMS[8]);
#if QSA_SCORE_JOIN4_NAX != 0
constexpr uint NSG = 4u;
constexpr uint SLAB = 64u;
constexpr uint R_TG = 32u;
const uint n_hist_tgs = (uint(nb_hist) + SLAB - 1u) / SLAB;
#else
constexpr uint NSG = 8u;
const uint n_hist_tgs = (uint(nb_hist) + 15u) / 16u;
#endif
const uint nb_tot = uint(nb_hist + n_extra);
const uint sgid = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const uint tg_x = threadgroup_position_in_grid.x;
#if QSA_SCORE_JOIN4_NAX != 0
threadgroup float partial[R_TG * SLAB];
#endif

if (tg_x < n_hist_tgs) {
#if QSA_SCORE_JOIN4_NAX != 0
  constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
      (int)R_TG, (int)SLAB, 16, false, true, true,
      mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
  mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroups<NSG>> op;

  const uint n0 = tg_x * SLAB;
  auto tp = metal::tensor((device bfloat*)POOL, metal::dextents<int, 2>(128, nb_hist));
  auto tq0 = metal::tensor((device bfloat*)Q, metal::dextents<int, 2>(128, ROWS * 4));
  auto ct_c = op.template get_destination_cooperative_tensor<decltype(tq0), decltype(tp), float>();

  auto tile = metal::tensor(partial, metal::dextents<int, 2>((int)SLAB, (int)R_TG));
  #pragma unroll
  for (ushort e = 0; e < ct_c.get_capacity(); ++e) if (ct_c.is_valid_element(e)) ct_c[e] = 0.0f;
  #pragma unroll
  for (int ks = 0; ks < 8; ++ks) {
    auto sa = tq0.slice(ks * 16, 0);
    auto sb = tp.slice(ks * 16, (int)n0);
    op.run(sa, sb, ct_c);
  }
  ct_c.store(tile);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint i = thread_index_in_threadgroup; i < uint(ROWS) * SLAB; i += NSG * 32u) {
    const uint b = n0 + (i % SLAB);
    float sum = 0.0f;
    #pragma unroll
    for (uint h = 0u; h < 4u; ++h) sum += metal::max(partial[h * uint(ROWS) * SLAB + i], 0.0f);
    if (b < uint(nb_hist)) OUT[(ulong)(i / SLAB) * (ulong)nb_tot + (ulong)b] = sum;
  }
#else
  const uint half_sg = lane >> 4;
  const uint lk = lane & 15u;
  const uint blk = tg_x * 16u + sgid * 2u + half_sg;
  if (blk >= uint(nb_hist)) return;

  float pk[8];
  const device bfloat* p_ptr = POOL + (ulong)blk * 128ul + (ulong)lk * 8ul;
  if ((reinterpret_cast<ulong>(POOL) & 15ul) == 0ul) {
    tnx_unpack8_f32(*(const device uint4*)p_ptr, pk);
  } else {
    #pragma clang loop unroll(full)
    for (int d = 0; d < 8; ++d) pk[d] = float(p_ptr[d]);
  }

  const bool q_vec = (reinterpret_cast<ulong>(Q) & 15ul) == 0ul;
  for (int r = 0; r < ROWS; ++r) {
    float sum_r = 0.0f;
    #pragma clang loop unroll(full)
    for (int h = 0; h < 4; ++h) {
      const device bfloat* q_ptr = Q + ((ulong)h * (ulong)ROWS + (ulong)r) * 128ul + (ulong)lk * 8ul;
      float qf[8];
      if (q_vec) {
        tnx_unpack8_f32(*(const device uint4*)q_ptr, qf);
      } else {
        #pragma clang loop unroll(full)
        for (int d = 0; d < 8; ++d) qf[d] = float(q_ptr[d]);
      }
      float d0 = qf[0] * pk[0], d1 = qf[1] * pk[1];
      d0 = metal::fma(qf[2], pk[2], d0); d1 = metal::fma(qf[3], pk[3], d1);
      d0 = metal::fma(qf[4], pk[4], d0); d1 = metal::fma(qf[5], pk[5], d1);
      d0 = metal::fma(qf[6], pk[6], d0); d1 = metal::fma(qf[7], pk[7], d1);
      float d = d0 + d1;
      d += simd_shuffle_xor(d, ushort(1));
      d += simd_shuffle_xor(d, ushort(2));
      d += simd_shuffle_xor(d, ushort(4));
      d += simd_shuffle_xor(d, ushort(8));
      sum_r += metal::max(d, 0.0f);
    }
    if (lk == 0u) OUT[(ulong)r * (ulong)nb_tot + (ulong)blk] = sum_r;
  }
#endif
} else {
  const int b_idx = int(tg_x - n_hist_tgs);
  if (b_idx >= n_extra) return;
  for (int r = int(sgid); r < n_q; r += int(NSG)) {

  const int vis_idx = b_idx * n_q + r;
  if (VFLAGS[vis_idx] == 0) {
    if (lane == 0u) OUT[(ulong)r * (ulong)nb_tot + (ulong)(nb_hist + b_idx)] = -INFINITY;
    continue;
  }

  float acc0 = 0.0f;
  float acc1 = 0.0f;
  float acc2 = 0.0f;
  float acc3 = 0.0f;
  const int g_base = vis_idx * ratio;
  for (int j = 0; j < ratio; ++j) {
    const int rid = GIDS[g_base + j];
    const device bfloat* src = (rid < n_htail)
        ? (TAIL + size_t(rid) * 128u)
        : (KRAW + size_t(rid - n_htail) * 128u);
    acc0 += float(src[lane]);
    acc1 += float(src[lane + 32u]);
    acc2 += float(src[lane + 64u]);
    acc3 += float(src[lane + 96u]);
  }

  const float inv_r = 1.0f / float(ratio);
  float v0 = float(bfloat(acc0 * inv_r));
  float v1 = float(bfloat(acc1 * inv_r));
  float v2 = float(bfloat(acc2 * inv_r));
  float v3 = float(bfloat(acc3 * inv_r));

  const float ss = simd_sum(v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3);
  const float inv_rms = metal::rsqrt(ss * (1.0f / 128.0f) + eps);
  v0 = float(bfloat((v0 * inv_rms) * float(KNORM[lane])));
  v1 = float(bfloat((v1 * inv_rms) * float(KNORM[lane + 32u])));
  v2 = float(bfloat((v2 * inv_rms) * float(KNORM[lane + 64u])));
  v3 = float(bfloat((v3 * inv_rms) * float(KNORM[lane + 96u])));

  if (rope_dims == 64) {
    const float pos = float(abs_blk0 + b_idx * ratio);
    const float inv_freq = metal::pow(rope_theta, -float(2u * lane) / 64.0f);
    const float ang = pos * inv_freq;
    const float cs = metal::cos(ang);
    const float sn = metal::sin(ang);
    const float r0 = v0 * cs - v1 * sn;
    const float r1 = v0 * sn + v1 * cs;
    v0 = r0;
    v1 = r1;
  }

  float total = 0.0f;
  #pragma clang loop unroll(full)
  for (int h = 0; h < 4; ++h) {
    const size_t q_off = size_t(h * n_q + r) * 128u;
    const float q0 = float(Q[q_off + lane]);
    const float q1 = float(Q[q_off + lane + 32u]);
    const float q2 = float(Q[q_off + lane + 64u]);
    const float q3 = float(Q[q_off + lane + 96u]);
    const float dh = simd_sum(metal::fma(q0, v0, metal::fma(q1, v1, metal::fma(q2, v2, q3 * v3))));
    total += metal::max(0.0f, dh);
  }

  if (lane == 0u) {
    OUT[(ulong)r * (ulong)nb_tot + (ulong)(nb_hist + b_idx)] = total;
  }
  }
}
#endif

#elif QSA_KERNEL == 19

// Fused idx_q prep: slice [0..512] of QK [1, n_q, C] bf16 + rmsNorm(QNORM) + transpose [1, 4, n_q, 128] + RoPE(POS[r] or offset+r).
// Grid: (n_q * 4 * 32, 1, 1), TG: (128, 1, 1) (4 simdgroups = 4 idx heads for row r).
const uint lane = thread_index_in_simdgroup;
const int n_q = PARAMS[0];
const int rope_dims = PARAMS[1];
const float rope_theta = as_type<float>(PARAMS[2]);
const float eps = as_type<float>(PARAMS[3]);
const int use_offset = PARAMS[4];
const int offset = PARAMS[5];
const int r = int(threadgroup_position_in_grid.x);
const int h = int(simdgroup_index_in_threadgroup);
if (r >= n_q) return;

const size_t q_base = (size_t)r * (size_t)QK_strides[1] + (size_t)h * 128u * (size_t)QK_strides[2];
const size_t s2 = (size_t)QK_strides[2];
float v0 = float(QK[q_base + (size_t)lane * s2]);
float v1 = float(QK[q_base + (size_t)(lane + 32u) * s2]);
float v2 = float(QK[q_base + (size_t)(lane + 64u) * s2]);
float v3 = float(QK[q_base + (size_t)(lane + 96u) * s2]);

const float ss = simd_sum(v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3);
const float inv_rms = metal::precise::rsqrt(ss * (1.0f / 128.0f) + eps);
v0 = float(bfloat((v0 * inv_rms) * float(QNORM[lane])));
v1 = float(bfloat((v1 * inv_rms) * float(QNORM[lane + 32u])));
v2 = float(bfloat((v2 * inv_rms) * float(QNORM[lane + 64u])));
v3 = float(bfloat((v3 * inv_rms) * float(QNORM[lane + 96u])));

if (rope_dims == 64) {
  const float pos = (use_offset != 0) ? float(offset + r) : float(POS[(size_t)r * (size_t)POS_strides[0]]);
  const float inv_freq = metal::precise::exp2((-float(2u * lane) / 64.0f) * metal::precise::log2(rope_theta));
  const float ang = pos * inv_freq;
  const float cs = metal::precise::cos(ang);
  const float sn = metal::precise::sin(ang);
  const float r0 = v0 * cs - v1 * sn;
  const float r1 = v0 * sn + v1 * cs;
  v0 = r0;
  v1 = r1;
}

const size_t out_base = ((size_t)h * (size_t)n_q + (size_t)r) * 128u;
OUT[out_base + lane] = bfloat(v0);
OUT[out_base + lane + 32u] = bfloat(v1);
OUT[out_base + lane + 64u] = bfloat(v2);
OUT[out_base + lane + 96u] = bfloat(v3);

#elif QSA_KERNEL == 20

// Paired 2-query NAX 16x32x32 sparse flash-attention prefill (hd=256, ratio=4, gqa=8, bf16/f16).
// Grid: (((qL + 1) / 2) * 64, hkv, 1), TG: (64, 1, 1) (2 simdgroups: sg = 128-dim half of D).
// Rows fm (0..7) hold query t0's 8 heads; rows fm + 8 hold query t1 = t0 + 1's 8 heads.
// The pair walks the ascending union of both rows' block lists, merged in threadgroup memory.
constexpr int D = 256;
constexpr int TDH = 8;
constexpr int SB = 8;
constexpr int PV_TERMS = 2;
using PT = half;
constexpr int PV_K = 32;
static_assert(GQA == 8, "paired NAX prefill requires GQA == 8");
static_assert(TOPK_CAP >= 1 && TOPK_CAP <= 2048, "TOPK_CAP out of range");

constexpr int SMX_UINTS = (TOPK_CAP <= 1022) ? 512 : ((TOPK_CAP + 3) / 2);
threadgroup uint smx_raw[SMX_UINTS];
threadgroup ushort* dpre = (threadgroup ushort*)smx_raw;
threadgroup float* xchg_flat = (threadgroup float*)smx_raw;
threadgroup uint uni[2 * TOPK_CAP + 2];
threadgroup int sg_tot[2];

const int tq = int(threadgroup_position_in_grid.x);
const int kvh = int(threadgroup_position_in_grid.y);
const ushort dh = simdgroup_index_in_threadgroup;
const ushort lane = thread_index_in_simdgroup;
const short qid = lane >> 2;
const short fm = (qid & 4) | ((lane >> 1) & 3);
const short fn = ((qid & 2) | (lane & 1)) * 4;

const int qL = q_shape[2];
const int offset = params[0];
const int kL = params[2];
const int KB = params[3];
const float scale2 = as_type<float>(params[4]) * 1.44269504088896340736f;

const int t0 = 2 * tq;
const bool has1 = (t0 + 1) < qL;
const int t1 = has1 ? (t0 + 1) : t0;

const int p0 = offset + t0;
const int c0 = (p0 + 1 > 0) ? ((p0 + 1) >> 2) : 0;
const int tok_end0 = metal::min(p0 + 1, kL);
const int ntail0 = (tok_end0 > (c0 << 2)) ? (tok_end0 - (c0 << 2)) : 0;

const int p1 = p0 + 1;
const int c1 = (p1 + 1 > 0) ? ((p1 + 1) >> 2) : 0;
const int tok_end1 = metal::min(p1 + 1, kL);
const int ntail1 = (has1 && tok_end1 > (c1 << 2)) ? (tok_end1 - (c1 << 2)) : 0;

const long bl_s2 = blocks_strides[2];
const long bl_off0 = (long)t0 * blocks_strides[1];
const long bl_off1 = (long)t1 * blocks_strides[1];

auto find_nsel = [&](long off) -> int {
  int lo_b = 0;
  int hi_b = KB;
  while (lo_b < hi_b) {
    const int mid_b = (lo_b + hi_b) >> 1;
    if (blocks[off + (long)mid_b * bl_s2] != 0x7fffffff) {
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

int U = LA;
{
  const int tid = int(dh) * 32 + int(lane);
  auto ea = [&](int i) -> int { return i < nsel0 ? blocks[bl_off0 + (long)i * bl_s2] : c0; };
  auto eb = [&](int j) -> int { return j < nsel1 ? blocks[bl_off1 + (long)j * bl_s2] : c1; };
  auto lowA = [&](int x) -> int {
    int lo = 0, hi = LA;
    while (lo < hi) {
      const int m = (lo + hi) >> 1;
      if (ea(m) < x) lo = m + 1; else hi = m;
    }
    return lo;
  };
  auto lowB = [&](int x) -> int {
    int lo = 0, hi = LB;
    while (lo < hi) {
      const int m = (lo + hi) >> 1;
      if (eb(m) < x) lo = m + 1; else hi = m;
    }
    return lo;
  };

  constexpr int RUN = (TOPK_CAP + 1 + 63) / 64;
  static_assert(RUN <= 64, "RUN exceeds 64-bit mask");
  const int j0 = tid * RUN;
  ulong dup = 0ul;
  int cnt = 0;
  for (int r = 0; r < RUN && j0 + r < LB; ++r) {
    const int x = eb(j0 + r);
    const int l = lowA(x);
    if (l < LA && ea(l) == x) {
      dup |= (1ul << r);
      ++cnt;
    }
  }
  int pre = simd_prefix_exclusive_sum(cnt);
  const int tot = simd_sum(cnt);
  if (lane == 0) sg_tot[dh] = tot;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (dh == 1) pre += sg_tot[0];
  const int dups = sg_tot[0] + sg_tot[1];
  for (int r = 0; r < RUN && j0 + r < LB; ++r) {
    dpre[j0 + r] = ushort(pre);
    pre += int((dup >> r) & 1ul);
  }
  if (tid == 0) dpre[LB] = ushort(dups);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (int i = tid; i < LA; i += 64) {
    const int x = ea(i);
    const int l = lowB(x);
    const bool both = l < LB && eb(l) == x;
    const uint n0 = uint(metal::clamp(tok_end0 - x * 4, 0, 4));
    const uint n1 = both ? uint(metal::clamp(tok_end1 - x * 4, 0, 4)) : 0u;
    uni[i + l - int(dpre[l])] = uint(x) | (n0 << 24) | (n1 << 27);
  }
  for (int j = tid; j < LB; j += 64) {
    const int x = eb(j);
    const int l = lowA(x);
    if (l < LA && ea(l) == x) continue;
    const uint n1 = uint(metal::clamp(tok_end1 - x * 4, 0, 4));
    uni[j - int(dpre[j]) + l] = uint(x) | (n1 << 27);
  }
  U = LA + LB - dups;
  threadgroup_barrier(mem_flags::mem_threadgroup);
}

const int nsteps = (U + SB - 1) / SB;
const int h0 = kvh * 8 + fm;

const long sq_d = q_strides[3];
const long sk_d = k_strides[3];
const long sv_d = v_strides[3];
const long sk_l = k_strides[2];
const long sv_l = v_strides[2];
const short fcol = 2 * fn;

const bool q_vec = (reinterpret_cast<ulong>(q) & 15ul) == 0 && sq_d == 1 &&
    (q_strides[1] & 7) == 0 && (q_strides[2] & 7) == 0;
const bool k_vec = (reinterpret_cast<ulong>(k) & 15ul) == 0 && sk_d == 1 &&
    (k_strides[1] & 7) == 0 && (sk_l & 7) == 0;
const bool v_vec = (reinterpret_cast<ulong>(v) & 15ul) == 0 && sv_d == 1 &&
    (v_strides[1] & 7) == 0 && (sv_l & 7) == 0;

const long k_base = (long)kvh * k_strides[1] + (long)(dh * 128 + fcol) * sk_d;
const long v_base = (long)kvh * v_strides[1] + (long)(dh * 128 + fcol) * sv_d;
const long q_base0 = (long)h0 * q_strides[1] + (long)t0 * q_strides[2] + (long)(dh * 128 + fcol) * sq_d;
const long q_base1 = (long)h0 * q_strides[1] + (long)t1 * q_strides[2] + (long)(dh * 128 + fcol) * sq_d;

constexpr auto qk_desc = mpp::tensor_ops::matmul2d_descriptor(
    16, 32, 32, false, true, true, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
mpp::tensor_ops::matmul2d<qk_desc, metal::execution_simdgroup> qk_op;
constexpr auto pv_desc = mpp::tensor_ops::matmul2d_descriptor(
    16, 32, PV_K, false, false, true, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
mpp::tensor_ops::matmul2d<pv_desc, metal::execution_simdgroup> pv_op;

auto qa_ct = qk_op.template get_left_input_cooperative_tensor<T, T, float>();
auto kb_ct = qk_op.template get_right_input_cooperative_tensor<T, T, float>();
using qa_t = metal::remove_addrspace_t<decltype(qa_ct)>;
using kb_t = metal::remove_addrspace_t<decltype(kb_ct)>;
auto pa_ct = pv_op.template get_left_input_cooperative_tensor<PT, T, float>();
auto vb_ct = pv_op.template get_right_input_cooperative_tensor<PT, T, float>();
using pa_t = metal::remove_addrspace_t<decltype(pa_ct)>;
using vb_t = metal::remove_addrspace_t<decltype(vb_ct)>;

auto of0 = pv_op.template get_destination_cooperative_tensor<pa_t, vb_t, float>();
auto of1 = pv_op.template get_destination_cooperative_tensor<pa_t, vb_t, float>();
auto of2 = pv_op.template get_destination_cooperative_tensor<pa_t, vb_t, float>();
auto of3 = pv_op.template get_destination_cooperative_tensor<pa_t, vb_t, float>();
#pragma clang loop unroll(full)
for (short i = 0; i < 16; ++i) {
  of0[i] = 0.0f;
  of1[i] = 0.0f;
  of2[i] = 0.0f;
  of3[i] = 0.0f;
}
float max_s[2] = {-FLT_MAX, -FLT_MAX};
float sum_s[2] = {0.0f, 0.0f};

int nrow_b[4];
int ncol_n[2][2];
auto fetch_step = [&](int u0) {
  #pragma clang loop unroll(full)
  for (short r = 0; r < 4; ++r) {
    const int u = u0 + ((16 * (r >> 1) + fm + 8 * (r & 1)) >> 2);
    nrow_b[r] = (u < U) ? int(uni[u] & 0xFFFFFFu) : 0;
  }
  #pragma clang loop unroll(full)
  for (short f = 0; f < 2; ++f) {
    const int u = u0 + 4 * f + (fn >> 2);
    const uint e = (u < U) ? uni[u] : 0u;
    ncol_n[f][0] = int((e >> 24) & 7u);
    ncol_n[f][1] = int((e >> 27) & 7u);
  }
};
if (nsteps > 0) fetch_step(0);

for (int step = 0; step < nsteps; ++step) {
  uint krow[4];
  #pragma clang loop unroll(full)
  for (short r = 0; r < 4; ++r) {
    krow[r] = (kL > 0) ? uint(metal::clamp(nrow_b[r] * 4 + (fm & 3), 0, kL - 1)) : 0u;
  }
  int nvis[2][2];
  #pragma clang loop unroll(full)
  for (short f = 0; f < 2; ++f) {
    nvis[f][0] = ncol_n[f][0];
    nvis[f][1] = ncol_n[f][1];
  }
  if (step + 1 < nsteps) fetch_step((step + 1) * SB);

  auto s_ct = qk_op.template get_destination_cooperative_tensor<qa_t, kb_t, float>();
  #pragma clang loop unroll(full)
  for (short i = 0; i < 16; ++i) s_ct[i] = 0.0f;

  #pragma clang loop unroll(full)
  for (short jj = 0; jj < TDH / 2; ++jj) {
    vec<T, 8> qa;
    vec<T, 8> qb = vec<T, 8>(0);
    if (q_vec) {
      qa = *(const device vec<T, 8>*)(q + q_base0 + 32 * jj);
    } else {
      #pragma clang loop unroll(full)
      for (short di = 0; di < 8; ++di) qa[di] = T(q[q_base0 + (long)(32 * jj + di) * sq_d]);
    }
    if (has1) {
      if (q_vec) {
        qb = *(const device vec<T, 8>*)(q + q_base1 + 32 * jj);
      } else {
        #pragma clang loop unroll(full)
        for (short di = 0; di < 8; ++di) qb[di] = T(q[q_base1 + (long)(32 * jj + di) * sq_d]);
      }
    }
    vec<T, 8> a0, a1, a2, a3;
    if (k_vec) {
      a0 = *(const device vec<T, 8>*)(k + k_base + (long)krow[0] * sk_l + 32 * jj);
      a1 = *(const device vec<T, 8>*)(k + k_base + (long)krow[1] * sk_l + 32 * jj);
      a2 = *(const device vec<T, 8>*)(k + k_base + (long)krow[2] * sk_l + 32 * jj);
      a3 = *(const device vec<T, 8>*)(k + k_base + (long)krow[3] * sk_l + 32 * jj);
    } else {
      #pragma clang loop unroll(full)
      for (short di = 0; di < 8; ++di) {
        const long kd = (long)(32 * jj + di) * sk_d;
        a0[di] = T(k[k_base + (long)krow[0] * sk_l + kd]);
        a1[di] = T(k[k_base + (long)krow[1] * sk_l + kd]);
        a2[di] = T(k[k_base + (long)krow[2] * sk_l + kd]);
        a3[di] = T(k[k_base + (long)krow[3] * sk_l + kd]);
      }
    }
    #pragma clang loop unroll(full)
    for (short j = 0; j < 4; ++j) {
      qa_ct[j] = qa[j];
      qa_ct[4 + j] = qb[j];
      qa_ct[8 + j] = qa[4 + j];
      qa_ct[12 + j] = qb[4 + j];
      kb_ct[j] = a0[j];
      kb_ct[4 + j] = a1[j];
      kb_ct[8 + j] = a2[j];
      kb_ct[12 + j] = a3[j];
      kb_ct[16 + j] = a0[4 + j];
      kb_ct[20 + j] = a1[4 + j];
      kb_ct[24 + j] = a2[4 + j];
      kb_ct[28 + j] = a3[4 + j];
    }
    qk_op.run(qa_ct, kb_ct, s_ct);
  }

  vec<float, 8> sc_v[2];
  #pragma clang loop unroll(full)
  for (short i = 0; i < 8; ++i) {
    sc_v[0][i] = s_ct[i];
    sc_v[1][i] = s_ct[8 + i];
  }

  #pragma clang loop unroll(full)
  for (short f = 0; f < 2; ++f) {
    threadgroup float* mine = xchg_flat + dh * 256;
    const threadgroup float* peer = xchg_flat + (1 - dh) * 256;
    #pragma clang loop unroll(full)
    for (short i = 0; i < 8; ++i) mine[lane * 8 + i] = sc_v[f][i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma clang loop unroll(full)
    for (short i = 0; i < 8; ++i) sc_v[f][i] += peer[lane * 8 + i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  #pragma clang loop unroll(full)
  for (short f = 0; f < 2; ++f) {
    #pragma clang loop unroll(full)
    for (short j = 0; j < 4; ++j) {
      sc_v[f][j] = (j < nvis[f][0]) ? (sc_v[f][j] * scale2) : -INFINITY;
      sc_v[f][4 + j] = (j < nvis[f][1]) ? (sc_v[f][4 + j] * scale2) : -INFINITY;
    }
  }

  float factor[2];
  #pragma clang loop unroll(full)
  for (short i = 0; i < 2; ++i) {
    float m_row = -INFINITY;
    #pragma clang loop unroll(full)
    for (short f = 0; f < 2; ++f) {
      m_row = max(m_row, max(max(sc_v[f][4 * i], sc_v[f][4 * i + 1]), max(sc_v[f][4 * i + 2], sc_v[f][4 * i + 3])));
    }
    m_row = max(m_row, simd_shuffle_xor(m_row, ushort(1)));
    m_row = max(m_row, simd_shuffle_xor(m_row, ushort(8)));
    const float new_max = max(max_s[i], m_row);
    float rs = 0.0f;
    #pragma clang loop unroll(full)
    for (short f = 0; f < 2; ++f) {
      #pragma clang loop unroll(full)
      for (short j = 0; j < 4; ++j) {
        sc_v[f][4 * i + j] = fast::exp2(sc_v[f][4 * i + j] - new_max);
        rs += sc_v[f][4 * i + j];
      }
    }
    rs += simd_shuffle_xor(rs, ushort(1));
    rs += simd_shuffle_xor(rs, ushort(8));
    factor[i] = (max_s[i] == -FLT_MAX) ? 0.0f : fast::exp2(max_s[i] - new_max);
    max_s[i] = new_max;
    sum_s[i] = sum_s[i] * factor[i] + rs;
  }

  if (simd_any(factor[0] != 1.0f || factor[1] != 1.0f)) {
    #pragma clang loop unroll(full)
    for (short h_p = 0; h_p < 2; ++h_p) {
      #pragma clang loop unroll(full)
      for (short j = 0; j < 4; ++j) {
        of0[8 * h_p + j] *= factor[0];
        of0[8 * h_p + 4 + j] *= factor[1];
        of1[8 * h_p + j] *= factor[0];
        of1[8 * h_p + 4 + j] *= factor[1];
        of2[8 * h_p + j] *= factor[0];
        of2[8 * h_p + 4 + j] *= factor[1];
        of3[8 * h_p + j] *= factor[0];
        of3[8 * h_p + 4 + j] *= factor[1];
      }
    }
  }

  #pragma clang loop unroll(full)
  for (short f = 0; f < 2; ++f) {
    vec<PT, 8> pc[PV_TERMS];
    {
      vec<float, 8> rest = sc_v[f];
      #pragma clang loop unroll(full)
      for (short tt = 0; tt < PV_TERMS; ++tt) {
        #pragma clang loop unroll(full)
        for (short i = 0; i < 8; ++i) {
          const PT piece = PT(rest[i]);
          pc[tt][i] = piece;
          rest[i] -= float(piece);
        }
      }
    }
    #pragma clang loop unroll(full)
    for (short id = 0; id < TDH; id += 2) {
      vec<T, 8> ra, rb;
      if (v_vec) {
        ra = *(const device vec<T, 8>*)(v + v_base + (long)krow[2 * f] * sv_l + 16 * id);
        rb = *(const device vec<T, 8>*)(v + v_base + (long)krow[2 * f + 1] * sv_l + 16 * id);
      } else {
        #pragma clang loop unroll(full)
        for (short di = 0; di < 8; ++di) {
          const long vd = (long)(16 * id + di) * sv_d;
          ra[di] = T(v[v_base + (long)krow[2 * f] * sv_l + vd]);
          rb[di] = T(v[v_base + (long)krow[2 * f + 1] * sv_l + vd]);
        }
      }
      #pragma clang loop unroll(full)
      for (short j = 0; j < 4; ++j) {
        vb_ct[j] = ra[j];
        vb_ct[4 + j] = rb[j];
        vb_ct[8 + j] = ra[4 + j];
        vb_ct[12 + j] = rb[4 + j];
        vb_ct[16 + j] = ra[j];
        vb_ct[20 + j] = rb[j];
        vb_ct[24 + j] = ra[4 + j];
        vb_ct[28 + j] = rb[4 + j];
      }
      #pragma clang loop unroll(full)
      for (short i = 0; i < 8; ++i) {
        pa_ct[i] = pc[0][i];
        pa_ct[8 + i] = pc[1][i];
      }
      if (id == 0) {
        pv_op.run(pa_ct, vb_ct, of0);
      } else if (id == 2) {
        pv_op.run(pa_ct, vb_ct, of1);
      } else if (id == 4) {
        pv_op.run(pa_ct, vb_ct, of2);
      } else {
        pv_op.run(pa_ct, vb_ct, of3);
      }
    }
  }
}

#pragma clang loop unroll(full)
for (short i = 0; i < 2; ++i) {
  if (i == 1 && !has1) continue;
  const float rr = (sum_s[i] > 0.0f) ? (1.0f / sum_s[i]) : 0.0f;
  const int t_out = (i == 0) ? t0 : t1;
  device T* o_ptr = (device T*)out + ((long)h0 * (long)qL + (long)t_out) * D + dh * 128 + fcol;
  #pragma clang loop unroll(full)
  for (short jj = 0; jj < TDH / 2; ++jj) {
    vec<T, 8> w_out;
    #pragma clang loop unroll(full)
    for (short j = 0; j < 4; ++j) {
      float e0, e1;
      if (jj == 0) {
        e0 = of0[4 * i + j];
        e1 = of0[8 + 4 * i + j];
      } else if (jj == 1) {
        e0 = of1[4 * i + j];
        e1 = of1[8 + 4 * i + j];
      } else if (jj == 2) {
        e0 = of2[4 * i + j];
        e1 = of2[8 + 4 * i + j];
      } else {
        e0 = of3[4 * i + j];
        e1 = of3[8 + 4 * i + j];
      }
      w_out[j] = T(e0 * rr);
      w_out[4 + j] = T(e1 * rr);
    }
    *(device vec<T, 8>*)(o_ptr + 32 * jj) = w_out;
  }
}

#elif QSA_KERNEL == 21

// Paired 2-query NAX 16x32x64 (4-SG D/4=64) INT8 QK + Hoisted Q + INT8 16x64x32 PV sparse flash-attention prefill (hd=256, ratio=4, gqa=8).
// Inputs: q_q [1, hq, qL, 256] int8, q_s [hq * qL] f32, k_q [1, hkv, kL, 256] int8, k_s [hkv * kL] f32,
//         v_q [1, hkv, kL, 256] int8, vm [1, hkv, 256] f32, blocks [1, qL, KB] int32, params [8] int32.
// Grid: (((qL + 1) / 2) * 128, hkv, 1), TG: (128, 1, 1) (4 simdgroups: dh = 0..3 each owning 64 dims of D=256).
// Rows fm (0..7) hold query t0's 8 heads; rows fm + 8 hold query t1 = t0 + 1's 8 heads.
constexpr int D = 256;
constexpr int DH_DIM = 64;
constexpr int SB = 8;
constexpr int PV_K = 32;
constexpr int OC = 32;
constexpr int CHUNK_CAP = 512;
constexpr float LOG127 = 6.98868468677f;
static_assert(GQA == 8, "paired INT8 NAX prefill requires GQA == 8");
static_assert(TOPK_CAP >= 1 && TOPK_CAP <= 2048, "TOPK_CAP out of range");

union K21SharedBuf0 {
  int8_t kv[32 * 256];      // 8,192 B
  int32_t xchg[4][512];     // 8,192 B
  int8_t q[4][16 * 64];     // 4,096 B
  struct {
    int blk_tmp[2][512];    // 4,096 B
    ushort dpre[513];       // 1,026 B
  } merge;                  // 5,122 B <= 8,192 B
};
struct K21Smem0 {
  K21SharedBuf0 sh;
  uint uni[2 * 512 + 2];    // 4,104 B
  float ks_t[2][32];        //   256 B
  int kpos_t[2][32];        //   256 B
  uchar kvis[2][32];        //    64 B
  int sg_tot[4];            //    16 B
};
struct K21Smem1 {
  union {
    int32_t xchg[2][32 * 16];      // 4,096 B
    int32_t xchg_s[2][2][32 * 8];  // 4,096 B (single-query double-buffered int32 xchg)
    bfloat xchg_bf[2][2][32 * 16]; // 4,096 B (double-buffered bfloat16 xchg)
    half xchg_h[2][2][32 * 16];    // 4,096 B (double-buffered scaled fp16 xchg)
    struct {
      int blk_tmp[2][256];         // 2,048 B
      ushort dpre[257];            //   514 B
    } merge;                       // 2,562 B
  };
  uint uni[2 * 256 + 2];           // 2,056 B
  float ks_t[2][32];               //   256 B
  int sg_tot[4];                   //    16 B
};                                 // Total: 6,424 B <= 8,192 B
struct K21Smem2 {
  union {
    int32_t xchg_db[2][2][32 * 16]; // 8,192 B
    struct {
      int blk_tmp[2][256];          // 2,048 B
      ushort dpre[257];             //   514 B
    } merge;                        // 2,562 B
  };
  uint uni[2 * 256 + 2];            // 2,056 B
  int sg_tot[2];                    //     8 B
};
struct K21Smem4 {
  union {
    half xchg_h[2][4][32 * 16];    // 8,192 B (4-SG double-buffered scaled fp16 xchg)
    int8_t q_stage[4 * 512];       // 2,048 B
    struct {
      int blk_tmp[2][256];         // 2,048 B
      ushort dpre[257];            //   514 B
    } merge;                       // 2,562 B
  };
  uint uni[2 * 256 + 2];           // 2,056 B
  float ks_t[2][32];               //   256 B
  int sg_tot[4];                   //    16 B
};                                 // Total: 10,520 B <= 16,384 B
struct K21Smem11 {
  union {
    half xchg_h[2][4][32 * 16];    // 8,192 B (4-SG double-buffered scaled fp16 xchg)
    int8_t q_stage[4 * 512];       // 2,048 B
    struct {
      int blk_tmp[2][514];         // 4,112 B
      ushort dpre[515];            // 1,030 B
    } merge;                       // 5,144 B
    struct {
      uint bmA_u[256];             // 1,024 B (supports n_blk_k <= 8,192 -> kL <= 32,768)
      uint bmB_u[256];             // 1,024 B
    } bmerge;                      // 2,048 B <= 8,192 B
  };
  uint uni[2 * 514 + 2];           // 4,120 B
  float ks_t[2][32];               //   256 B
  int sg_tot[4];                   //    16 B
};                                 // Total: 12,584 B <= 16,384 B
static_assert(sizeof(K21Smem11) <= 16384u, "K21Smem11 must stay <= 16 KB");
struct K21Smem13 {
  union {
    half xchg_h[4][32 * 16];      // 4,096 B (4-SG single-buffered scaled fp16 xchg)
    int8_t q_stage[4 * 512];      // 2,048 B
    struct {
      ushort blk_tmp[2][513];     // 2,052 B (n_blk_k <= 65535 -> kL <= 262,140)
      ushort dpre[514];           // 1,028 B
    } merge;                      // 3,080 B
  };
  float  ks_t[32];                //   128 B (16-B aligned right after 4,096 B union)
  ushort uni_bid[2 * 513 + 2];    // 2,056 B
  uchar  uni_n01[2 * 513 + 2];    // 1,028 B (low nibble = n0, high nibble = n1)
  int    sg_tot[4];               //    16 B
};                                // Total: 7,324 B <= 8,192 B (4 TGs/core!)
static_assert(sizeof(K21Smem13) <= 8192u, "K21Smem13 must stay <= 8 KB");
struct K21Smem16 {
  union {
    half xchg_h[2][4][32 * 16];    // 8,192 B (4-SG x 2 32-tok halves scaled fp16 xchg)
    int8_t q_stage[4 * 512];       // 2,048 B
    struct {
      int blk_tmp[2][514];         // 4,112 B
      ushort dpre[515];            // 1,030 B
    } merge;                       // 5,144 B
  };
  uint uni[2 * 514 + 4];           // 4,128 B (16-B aligned for ks_t float4 loads)
  float ks_t[2][32];               //   256 B (64 KV token scales: [0]=h0, [1]=h1)
  int sg_tot[4];                   //    16 B
};                                 // Total: 12,592 B <= 16,384 B (2 TGs/core)
static_assert(sizeof(K21Smem16) <= 16384u, "K21Smem16 must stay <= 16 KB");
struct K21Smem17 {
  union {
    half xchg_h[2][4][32 * 16];    // 8,192 B (4-SG single-buffered scaled fp16 xchg for q0..1 and q2..3)
    int8_t q_stage[4 * 512];       // 2,048 B
    struct {
      ushort blk_tmp[4][514];      // 4,112 B (n_blk_k <= 65535 -> kL <= 262,140)
      ushort pref[3][515];         // 3,090 B
    } merge;                       // 7,202 B <= 8,192 B
  };
  float  ks_t[32];                 //   128 B (16-B aligned right after 8,192 B union)
  ushort uni_bid[4 * 514 + 2];     // 4,116 B
  uchar  uni_mask[4 * 514 + 2];    // 2,058 B (bits 0..3: block present in q0..q3)
  int    sg_tot[4];                //    16 B
};                                 // Total: 14,512 B <= 16,384 B (2 TGs/core)
static_assert(sizeof(K21Smem17) <= 16384u, "K21Smem17 must stay <= 16 KB");
struct K21Smem7 {
  union {
    union {
      int8_t kv[32 * 64];          // 2,048 B (32 tokens x 64 dims)
      half xchg_h[32 * 16];        // 1,024 B (overlaps ONLY this SG's kv)
      int8_t q_stage[16 * 128];    // 2,048 B (overlaps ONLY this SG's kv)
    } sg[2];                       // 4,096 B
    struct {
      int blk_tmp[2][256];         // 2,048 B
      ushort dpre[257];            //   514 B
    } merge;                       // 2,562 B
  };
  uint uni[2 * 256 + 4];           // 2,064 B
  float ks_t[2][32];               //   256 B
  int kpos_t[2][32];               //   256 B
  uchar kvis[2][32];               //    64 B
  int sg_tot[4];                   //    16 B
};                                 // Total: 6,752 B <= 8,192 B
static_assert(sizeof(K21Smem7) <= 8192u, "K21Smem7 must stay <= 8 KB");
struct K21Smem10 {
  union {
    union {
      int8_t kv[64 * 64];          //  4,096 B (64 tokens x 64 dims)
      half xchg_h[32 * 32];        //  2,048 B (32 lanes x 32 halves; overlaps ONLY this SG's kv)
      int8_t q[16 * 64];           //  1,024 B (initial Q hoist stage; overlaps ONLY this SG's kv)
    } sg[4];                       // 16,384 B (4 SGs x 4,096 B)
    struct {
      int blk_tmp[2][256];         //  2,048 B
      ushort dpre[257];            //    514 B
    } merge;                       //  2,562 B
  } sh;                            // 16,384 B
  uint uni[2 * 256 + 4];           //  2,064 B (16-B aligned for ks_t float4 loads)
  float ks_t[2][64];               //    512 B
  int kpos_t[2][64];               //    512 B
  uchar kvis[2][64];               //    128 B
  int sg_tot[4];                   //     16 B
};                                 // Total: 19,616 B (19.16 KB) <= 24,576 B (24 KB)
static_assert(sizeof(K21Smem10) <= 24576u, "K21Smem10 must stay <= 24 KB");
struct K21Smem18 {
  struct {
    int8_t q_smem[16 * 128];       // 2,048 B
  } sg_q[2];                       // 4,096 B
  union {
    union {
      int8_t kv_smem[32 * 128];    // 4,096 B
      half xchg_h[32 * 16];        // 1,024 B (overlaps ONLY this SG's kv_smem)
    } sg[2];                       // 8,192 B
    struct {
      int blk_tmp[2][514];         // 4,112 B
      ushort dpre[515];            // 1,030 B
    } merge;                       // 5,144 B
  } sh;                            // 8,192 B
  float  ks_t[32];                 //   128 B (16-B aligned right after 12,288 B)
  ushort uni_bid[2 * 514 + 2];     // 2,060 B (n_blk_k <= 65535 -> kL <= 262,140)
  uchar  uni_n01[2 * 514 + 2];     // 1,030 B (low nibble = n0, high nibble = n1)
  int    sg_tot[4];                //    16 B
};                                 // Total: 15,524 B <= 16,384 B (2 TGs/core, 2 SGs)
static_assert(sizeof(K21Smem18) <= 16384u, "K21Smem18 must stay <= 16 KB");
struct K21Smem19 {
  union {
    half xchg_h[2][2][32 * 16];    // 4,096 B (2-SG double-buffered scaled fp16 xchg)
    int8_t q_stage[2 * 512];       // 1,024 B
    struct {
      ushort blk_tmp[2][514];      // 2,056 B (n_blk_k <= 65535 -> kL <= 262,140)
      ushort dpre[515];            // 1,030 B
    } merge;                       // 3,086 B
  };
  float  ks_t[2][32];              //   256 B (16-B aligned right after 4,096 B union)
  ushort uni_bid[2 * 514 + 2];     // 2,060 B
  uchar  uni_n01[2 * 514 + 2];     // 1,030 B (low nibble = n0, high nibble = n1)
  uchar  pad19_[2];                //     2 B (4-B align sg_tot)
  int    sg_tot[4];                //    16 B
};                                 // Total: 7,460 B <= 8,192 B (4 TGs/core!)
static_assert(sizeof(K21Smem19) <= 8192u, "K21Smem19 must stay <= 8 KB");
constexpr bool K21_USE_S11 = (K21_MODE == 11 || K21_MODE == 12 || K21_MODE == 15 || K21_MODE == 19);
constexpr bool K21_USE_S13 = (K21_MODE == 13 || K21_MODE == 14);
constexpr bool K21_USE_S16 = (K21_MODE == 16);
constexpr bool K21_USE_S17 = (K21_MODE == 17);
constexpr bool K21_USE_S18 = (K21_MODE == 18);
constexpr bool K21_USE_S19 = (K21_MODE == 20);
constexpr uint K21_SMEM_BYTES = (K21_MODE == 10) ? sizeof(K21Smem10)
    : (K21_USE_S19 ? sizeof(K21Smem19)
        : (K21_USE_S18 ? sizeof(K21Smem18)
            : (K21_USE_S17 ? sizeof(K21Smem17)
                : (K21_USE_S16 ? sizeof(K21Smem16)
                    : (K21_USE_S13 ? sizeof(K21Smem13)
                        : (K21_USE_S11 ? sizeof(K21Smem11)
                            : ((K21_MODE == 7) ? sizeof(K21Smem7)
                                : ((K21_MODE == 2) ? sizeof(K21Smem0)
                                    : ((K21_MODE == 1) ? sizeof(K21Smem2)
                                        : ((K21_MODE == 9) ? sizeof(K21Smem4) : sizeof(K21Smem1)))))))))));
threadgroup uint4 k21_sm_raw[(K21_SMEM_BYTES + 15u) / 16u];
threadgroup auto& k21_s0 = *(threadgroup K21Smem0*)k21_sm_raw;
threadgroup auto& k21_s1 = *(threadgroup K21Smem1*)k21_sm_raw;
threadgroup auto& k21_s2 = *(threadgroup K21Smem2*)k21_sm_raw;
threadgroup auto& k21_s4 = *(threadgroup K21Smem4*)k21_sm_raw;
threadgroup auto& k21_s7 = *(threadgroup K21Smem7*)k21_sm_raw;
threadgroup auto& k21_s10 = *(threadgroup K21Smem10*)k21_sm_raw;
threadgroup auto& k21_s11 = *(threadgroup K21Smem11*)k21_sm_raw;
threadgroup auto& k21_s13 = *(threadgroup K21Smem13*)k21_sm_raw;
threadgroup auto& k21_s16 = *(threadgroup K21Smem16*)k21_sm_raw;
threadgroup auto& k21_s17 = *(threadgroup K21Smem17*)k21_sm_raw;
threadgroup auto& k21_s18 = *(threadgroup K21Smem18*)k21_sm_raw;
threadgroup auto& k21_s19 = *(threadgroup K21Smem19*)k21_sm_raw;

const int tq = int(threadgroup_position_in_grid.x);
const int kvh = int(threadgroup_position_in_grid.y);
const ushort dh = simdgroup_index_in_threadgroup;
const ushort lane = thread_index_in_simdgroup;
const int tid = int(dh) * 32 + int(lane);
const short qid = lane >> 2;
const short fm = (qid & 4) | ((lane >> 1) & 3);
const short fn = ((qid & 2) | (lane & 1)) * 4;

const int qL = q_q_shape[2];
const int offset = params[0];
const int kL = params[2];
const int KB = params[3];
const float scale2 = as_type<float>(params[4]) * 1.44269504088896340736f;

const long bl_s2 = blocks_strides[2];
auto find_nsel = [&](long off) -> int {
  int lo_b = 0;
  int hi_b = KB;
  while (lo_b < hi_b) {
    const int mid_b = (lo_b + hi_b) >> 1;
    if (blocks[off + (long)mid_b * bl_s2] != 0x7fffffff) {
      lo_b = mid_b + 1;
    } else {
      hi_b = mid_b;
    }
  }
  return lo_b;
};
const int h0 = kvh * 8 + fm;

if constexpr (K21_MODE == 17) {
  // K21_MODE == 17: 4-query-row shared-gather sparse NAX (4-SG DH_DIM=64, 14,512 B <= 16 KB SMEM,
  // CAP_R=514 4-way merge, dual 16x32 QK/PV tiles per shared KV gather, BLK_KV + USE_BLK_KV_VEC + USE_PIPE).
  constexpr int CAP_R = 514;
  constexpr int K_SUB = 32;
  constexpr int K21_NSG = 4;
  constexpr int K21_NT = 128;
  constexpr int DH_DIM_P = 64;
  constexpr int N_CH = 2;
  constexpr bool USE_BLK_KV_VEC = (BLK_KV_VEC != 0);

  const int t0 = 4 * tq;
  if (t0 >= qL) return;

  int t_q[4];
  bool has_q[4];
  int c_q[4];
  int tok_end[4];
  int ntail[4];
  long bl_off[4];
  int nsel[4];
  int L_q[4];
  float qs_sc[4];

  #pragma clang loop unroll(full)
  for (int q = 0; q < 4; ++q) {
    const int t = t0 + q;
    has_q[q] = (t < qL);
    t_q[q] = has_q[q] ? t : t0;
    const int p = offset + t;
    c_q[q] = (p + 1 > 0) ? ((p + 1) >> 2) : 0;
    tok_end[q] = metal::min(p + 1, kL);
    ntail[q] = (has_q[q] && tok_end[q] > (c_q[q] << 2)) ? (tok_end[q] - (c_q[q] << 2)) : 0;
    bl_off[q] = (long)t_q[q] * blocks_strides[1];
    nsel[q] = (has_q[q] && tok_end[q] > 0) ? find_nsel(bl_off[q]) : 0;
    L_q[q] = (has_q[q] && tok_end[q] > 0) ? (nsel[q] + (ntail[q] > 0 ? 1 : 0)) : 0;
    qs_sc[q] = has_q[q] ? (q_s[(size_t)h0 * (size_t)qL + (size_t)t] * scale2) : 0.0f;
  }

  bool use_group4 = true;
  if constexpr (ADAPTIVE_PAIR != 0) {
    const int n_active = (has_q[0] ? 1 : 0) + (has_q[1] ? 1 : 0) + (has_q[2] ? 1 : 0) + (has_q[3] ? 1 : 0);
    const int sum_L = L_q[0] + L_q[1] + L_q[2] + L_q[3];
    if (n_active <= 1 || sum_L == 0) {
      use_group4 = false;
    } else if (L_q[0] + L_q[1] + L_q[2] <= 7000) {
      threadgroup ushort* sm_q0 = (threadgroup ushort*)k21_sm_raw;
      threadgroup ushort* sm_q1 = sm_q0 + L_q[0];
      threadgroup ushort* sm_q2 = sm_q1 + L_q[1];
      for (int i = tid; i < L_q[0]; i += K21_NT) {
        sm_q0[i] = ushort((i < nsel[0]) ? blocks[bl_off[0] + (long)i * bl_s2] : c_q[0]);
      }
      for (int i = tid; i < L_q[1]; i += K21_NT) {
        sm_q1[i] = ushort((i < nsel[1]) ? blocks[bl_off[1] + (long)i * bl_s2] : c_q[1]);
      }
      for (int i = tid; i < L_q[2]; i += K21_NT) {
        sm_q2[i] = ushort((i < nsel[2]) ? blocks[bl_off[2] + (long)i * bl_s2] : c_q[2]);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

      auto has_val = [&](const threadgroup ushort* arr, int len, int x) -> bool {
        if (len <= 0 || x < int(arr[0]) || x > int(arr[len - 1])) return false;
        int lo = 0, hi = len;
        while (lo < hi) {
          const int m = (lo + hi) >> 1;
          if (int(arr[m]) < x) lo = m + 1; else hi = m;
        }
        return lo < len && int(arr[lo]) == x;
      };
      int dups_local = 0;
      for (int j = tid; j < L_q[1]; j += K21_NT) {
        if (has_val(sm_q0, L_q[0], int(sm_q1[j]))) ++dups_local;
      }
      for (int j = tid; j < L_q[2]; j += K21_NT) {
        const int x = int(sm_q2[j]);
        if (has_val(sm_q0, L_q[0], x) || has_val(sm_q1, L_q[1], x)) ++dups_local;
      }
      for (int j = tid; j < L_q[3]; j += K21_NT) {
        const int x = (j < nsel[3]) ? blocks[bl_off[3] + (long)j * bl_s2] : c_q[3];
        if (has_val(sm_q0, L_q[0], x) || has_val(sm_q1, L_q[1], x) || has_val(sm_q2, L_q[2], x)) ++dups_local;
      }
      const int sg_dups = simd_sum(dups_local);
      if (lane == 0u) k21_s17.sg_tot[dh] = sg_dups;
      threadgroup_barrier(mem_flags::mem_threadgroup);
      const int dups = k21_s17.sg_tot[0] + k21_s17.sg_tot[1] + k21_s17.sg_tot[2] + k21_s17.sg_tot[3];
      const int U_union = sum_L - dups;
      if constexpr (PAIR_THRESH == 5) {
        use_group4 = (U_union * 8 <= sum_L * 5);
      } else if constexpr (PAIR_THRESH > 10) {
        use_group4 = (U_union * 1000 <= sum_L * PAIR_THRESH);
      } else {
        use_group4 = (U_union * 10 <= sum_L * PAIR_THRESH);
      }
    }
  }

  constexpr auto qk_desc = mpp::tensor_ops::matmul2d_descriptor(
      16, 32, K_SUB, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
  constexpr auto qk_acc_desc = mpp::tensor_ops::matmul2d_descriptor(
      16, 32, K_SUB, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
  mpp::tensor_ops::matmul2d<qk_desc, metal::execution_simdgroup> qk_op;
  mpp::tensor_ops::matmul2d<qk_acc_desc, metal::execution_simdgroup> qk_op_acc;
  tensor<threadgroup int8_t, extents<int, K_SUB, 16>, tensor_inline> Qt(
      k21_s17.q_stage + dh * 512, extents<int, K_SUB, 16>(), array<int, 2>({1, K_SUB}));
  auto q_sl = Qt.template slice<K_SUB, 16>(0, 0);
  auto qa_ct0 = qk_op.template get_left_input_cooperative_tensor<int8_t, int8_t, int32_t>();
  auto qa_ct1 = qk_op.template get_left_input_cooperative_tensor<int8_t, int8_t, int32_t>();
  auto qa_ct2 = qk_op.template get_left_input_cooperative_tensor<int8_t, int8_t, int32_t>();
  auto qa_ct3 = qk_op.template get_left_input_cooperative_tensor<int8_t, int8_t, int32_t>();
  auto kb_ct = qk_op.template get_right_input_cooperative_tensor<int8_t, int8_t, int32_t>();

  constexpr int PV_N = 32;
  constexpr auto pv_desc = mpp::tensor_ops::matmul2d_descriptor(
      16, PV_N, PV_K, false, false, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
  mpp::tensor_ops::matmul2d<pv_desc, metal::execution_simdgroup> pv_op;
  auto pa_ct0 = pv_op.template get_left_input_cooperative_tensor<int8_t, int8_t, int32_t>();
  auto pa_ct1 = pv_op.template get_left_input_cooperative_tensor<int8_t, int8_t, int32_t>();
  auto vb_ct = pv_op.template get_right_input_cooperative_tensor<int8_t, int8_t, int32_t>();

  const int n_blk_k = (kL + 3) >> 2;
  const int h_blk_stride = (params[6] > 0) ? params[6] : n_blk_k;
  const int L_pad_k = n_blk_k * 4;
  const size_t kq_blk_base_off = (size_t)kvh * (size_t)h_blk_stride * 1024ul
      + (size_t)(dh * DH_DIM_P * 4)
      + (size_t)((fm & 3) * 32 + (USE_BLK_KV_VEC ? (fn * 2) : fn));
  const size_t ks_head_base = (size_t)kvh * (size_t)h_blk_stride * 4ul;
  const device int8_t* kq_base = k_q + kq_blk_base_off;
  const device int8_t* vq_base = v_q + kq_blk_base_off;
  const device float* ks_base = k_s + ks_head_base;

  auto prefetch_kv_dir = [&](const device int8_t* base, const thread uint kr[4], short ch, thread char4 dst[8]) {
    #pragma clang loop unroll(full)
    for (short r = 0; r < 4; ++r) {
      const device int8_t* p = base + (size_t)kr[r] * 1024ul + (size_t)(ch * 128);
      if constexpr (USE_BLK_KV_VEC) {
        const uint2 u2 = *(const device uint2*)(p);
        dst[r * 2 + 0] = as_type<char4>(u2.x);
        dst[r * 2 + 1] = as_type<char4>(u2.y);
      } else {
        dst[r * 2 + 0] = *(const device char4*)(p);
        dst[r * 2 + 1] = *(const device char4*)(p + 16);
      }
    }
  };
  auto pack_k_dir = [&](const thread char4 src[8]) {
    #pragma clang loop unroll(full)
    for (short r = 0; r < 4; ++r) {
      const char4 v0 = src[r * 2 + 0];
      const char4 v1 = src[r * 2 + 1];
      kb_ct[0 + r * 4 + 0] = v0[0]; kb_ct[0 + r * 4 + 1] = v0[1];
      kb_ct[0 + r * 4 + 2] = v0[2]; kb_ct[0 + r * 4 + 3] = v0[3];
      kb_ct[16 + r * 4 + 0] = v1[0]; kb_ct[16 + r * 4 + 1] = v1[1];
      kb_ct[16 + r * 4 + 2] = v1[2]; kb_ct[16 + r * 4 + 3] = v1[3];
    }
  };
  auto pack_v_dir = [&](const thread char4 src[8]) {
    #pragma clang loop unroll(full)
    for (short r = 0; r < 4; ++r) {
      const int r_base = (r >> 1) * 16 + (r & 1) * 4;
      const char4 v0 = src[r * 2 + 0];
      const char4 v1 = src[r * 2 + 1];
      vb_ct[r_base + 0] = v0[0]; vb_ct[r_base + 1] = v0[1];
      vb_ct[r_base + 2] = v0[2]; vb_ct[r_base + 3] = v0[3];
      vb_ct[r_base + 8] = v1[0]; vb_ct[r_base + 9] = v1[1];
      vb_ct[r_base + 10] = v1[2]; vb_ct[r_base + 11] = v1[3];
    }
  };

  if (use_group4) {
    {
      const int qr = int(lane >> 1);
      const int chunk = int(lane & 1) * 16;
      const int hq_r = kvh * 8 + (qr & 7);
      const int q_tok0 = (qr < 8) ? t_q[0] : t_q[1];
      const bool ok0 = (qr < 8) ? has_q[0] : has_q[1];
      #pragma clang loop unroll(full)
      for (int ch_q = 0; ch_q < N_CH; ++ch_q) {
        uint4 qv = uint4(0);
        if (ok0) {
          const size_t qoff = ((size_t)hq_r * (size_t)qL + (size_t)q_tok0) * 256ul + (size_t)(dh * DH_DIM_P + ch_q * K_SUB + chunk);
          qv = *(const device uint4*)(q_q + qoff);
        }
        *(threadgroup uint4*)(k21_s17.q_stage + dh * 512 + qr * K_SUB + chunk) = qv;
        simdgroup_barrier(mem_flags::mem_threadgroup);
        if (ch_q == 0) qa_ct0.load(q_sl);
        else qa_ct1.load(q_sl);
        simdgroup_barrier(mem_flags::mem_threadgroup);
      }
      if (has_q[2]) {
        const int q_tok1 = (qr < 8) ? t_q[2] : t_q[3];
        const bool ok1 = (qr < 8) ? has_q[2] : has_q[3];
        #pragma clang loop unroll(full)
        for (int ch_q = 0; ch_q < N_CH; ++ch_q) {
          uint4 qv = uint4(0);
          if (ok1) {
            const size_t qoff = ((size_t)hq_r * (size_t)qL + (size_t)q_tok1) * 256ul + (size_t)(dh * DH_DIM_P + ch_q * K_SUB + chunk);
            qv = *(const device uint4*)(q_q + qoff);
          }
          *(threadgroup uint4*)(k21_s17.q_stage + dh * 512 + qr * K_SUB + chunk) = qv;
          simdgroup_barrier(mem_flags::mem_threadgroup);
          if (ch_q == 0) qa_ct2.load(q_sl);
          else qa_ct3.load(q_sl);
          simdgroup_barrier(mem_flags::mem_threadgroup);
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    float of0[32], of1[32];
    #pragma clang loop unroll(full)
    for (short i = 0; i < 32; ++i) {
      of0[i] = 0.0f;
      of1[i] = 0.0f;
    }
    float max_s[4] = {-FLT_MAX, -FLT_MAX, -FLT_MAX, -FLT_MAX};
    float sum_s[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    auto run_merged_steps_17 = [&](int U, bool has_more_chunks) {
      const int nsteps = (U + SB - 1) >> 3;
      if (nsteps == 0) return;

      int b_id_lane = 0;
      int n0_lane = 0, n1_lane = 0, n2_lane = 0, n3_lane = 0;
      auto fetch_step = [&](int u0) {
        b_id_lane = 0; n0_lane = 0; n1_lane = 0; n2_lane = 0; n3_lane = 0;
        if (lane < 8u) {
          const int u = u0 + int(lane);
          if (u < U) {
            const int bid = int(k21_s17.uni_bid[u]);
            const uchar mask = k21_s17.uni_mask[u];
            b_id_lane = bid;
            if ((mask & 1u) != 0u) n0_lane = metal::clamp(tok_end[0] - bid * 4, 0, 4);
            if ((mask & 2u) != 0u) n1_lane = metal::clamp(tok_end[1] - bid * 4, 0, 4);
            if ((mask & 4u) != 0u) n2_lane = metal::clamp(tok_end[2] - bid * 4, 0, 4);
            if ((mask & 8u) != 0u) n3_lane = metal::clamp(tok_end[3] - bid * 4, 0, 4);
          }
        }
      };
      auto compute_krow = [&](thread uint dst[4]) {
        #pragma clang loop unroll(full)
        for (short r = 0; r < 4; ++r) {
          const int bid = simd_shuffle(b_id_lane, ushort((fm + 8 * r) >> 2));
          dst[r] = (n_blk_k > 0) ? uint(metal::clamp(bid, 0, n_blk_k - 1)) : 0u;
        }
      };

      uint krow[4], krow_next[4];
      char4 kv_pref[8];
      fetch_step(0);
      compute_krow(krow_next);
      prefetch_kv_dir(kq_base, krow_next, 0, kv_pref);

      for (int step = 0; step < nsteps; ++step) {
        #pragma clang loop unroll(full)
        for (short r = 0; r < 4; ++r) krow[r] = krow_next[r];
        int nvis0[2], nvis1[2], nvis2[2], nvis3[2];
        #pragma clang loop unroll(full)
        for (short f = 0; f < 2; ++f) {
          const ushort src_u = ushort(4 * f + (fn >> 2));
          nvis0[f] = simd_shuffle(n0_lane, src_u);
          nvis1[f] = has_q[1] ? simd_shuffle(n1_lane, src_u) : 0;
          nvis2[f] = has_q[2] ? simd_shuffle(n2_lane, src_u) : 0;
          nvis3[f] = has_q[3] ? simd_shuffle(n3_lane, src_u) : 0;
        }
        const int cur_bid_lane = b_id_lane;
        const bool has_next = (step + 1) < nsteps;
        if (has_next) {
          fetch_step((step + 1) * SB);
          compute_krow(krow_next);
        }

        auto s_ct0 = qk_op.template get_destination_cooperative_tensor<
            metal::remove_addrspace_t<decltype(qa_ct0)>, metal::remove_addrspace_t<decltype(kb_ct)>, int32_t>();
        auto s_ct1 = qk_op.template get_destination_cooperative_tensor<
            metal::remove_addrspace_t<decltype(qa_ct0)>, metal::remove_addrspace_t<decltype(kb_ct)>, int32_t>();

        pack_k_dir(kv_pref);
        prefetch_kv_dir(kq_base, krow, 1, kv_pref);
        qk_op.run(qa_ct0, kb_ct, s_ct0);
        if (has_q[2]) qk_op.run(qa_ct2, kb_ct, s_ct1);

        pack_k_dir(kv_pref);
        prefetch_kv_dir(vq_base, krow, 0, kv_pref);
        qk_op_acc.run(qa_ct1, kb_ct, s_ct0);
        if (has_q[2]) qk_op_acc.run(qa_ct3, kb_ct, s_ct1);

        constexpr float XCHG_SCALE = 1.0f / 64.0f;
        constexpr float XCHG_INV = 64.0f;
        if (step > 0) threadgroup_barrier(mem_flags::mem_threadgroup);
        {
          threadgroup half* mine0 = k21_s17.xchg_h[0][dh] + lane * 16;
          #pragma clang loop unroll(full)
          for (short i = 0; i < 16; i += 4) {
            *(threadgroup half4*)(mine0 + i) = half4(float4(s_ct0[i], s_ct0[i + 1], s_ct0[i + 2], s_ct0[i + 3]) * XCHG_SCALE);
          }
          if (has_q[2]) {
            threadgroup half* mine1 = k21_s17.xchg_h[1][dh] + lane * 16;
            #pragma clang loop unroll(full)
            for (short i = 0; i < 16; i += 4) {
              *(threadgroup half4*)(mine1 + i) = half4(float4(s_ct1[i], s_ct1[i + 1], s_ct1[i + 2], s_ct1[i + 3]) * XCHG_SCALE);
            }
          }
        }
        if (dh == 0u && lane < 8u) {
          const int pos4 = cur_bid_lane * 4;
          float4 kv4 = float4(0.0f);
          if (pos4 + 3 < L_pad_k && ((reinterpret_cast<ulong>(ks_base + pos4) & 15ul) == 0ul)) {
            kv4 = *(const device float4*)(ks_base + pos4);
          } else {
            for (int jj = 0; jj < 4; ++jj) {
              if (pos4 + jj < kL) kv4[jj] = ks_base[pos4 + jj];
            }
          }
          *(threadgroup float4*)(k21_s17.ks_t + int(lane) * 4) = kv4;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float fac[4] = {1.0f, 1.0f, 1.0f, 1.0f};
        float bs[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        using SCtT = decltype(s_ct0);
        using PaCtT = decltype(pa_ct0);
        auto eval_softmax_pair = [&](short pair_idx, thread SCtT& s_ct, int nva0, int nva1, int nvb0, int nvb1, thread PaCtT& pa_out) {
          const short q_off = pair_idx * 2;
          const float qs_a = (pair_idx == 0) ? qs_sc[0] : qs_sc[2];
          const float qs_b = (pair_idx == 0) ? qs_sc[1] : qs_sc[3];
          const threadgroup half* p0 = k21_s17.xchg_h[pair_idx][(dh + 1) & 3] + lane * 16;
          const threadgroup half* p1 = k21_s17.xchg_h[pair_idx][(dh + 2) & 3] + lane * 16;
          const threadgroup half* p2 = k21_s17.xchg_h[pair_idx][(dh + 3) & 3] + lane * 16;
          vec<float, 8> sc_v[2];
          #pragma clang loop unroll(full)
          for (short f = 0; f < 2; ++f) {
            const int nva = (f == 0) ? nva0 : nva1;
            const int nvb = (f == 0) ? nvb0 : nvb1;
            const float4 kv_v4 = *(const threadgroup float4*)(k21_s17.ks_t + 16 * f + int(fn));
            const float4 ph0 = (float4(*(const threadgroup half4*)(p0 + 8 * f))
                + float4(*(const threadgroup half4*)(p1 + 8 * f))
                + float4(*(const threadgroup half4*)(p2 + 8 * f))) * XCHG_INV;
            const float4 ph1 = (float4(*(const threadgroup half4*)(p0 + 8 * f + 4))
                + float4(*(const threadgroup half4*)(p1 + 8 * f + 4))
                + float4(*(const threadgroup half4*)(p2 + 8 * f + 4))) * XCHG_INV;
            const float4 sc0_base = qs_a * kv_v4;
            const float4 sc1_base = qs_b * kv_v4;
            #pragma clang loop unroll(full)
            for (short j = 0; j < 4; ++j) {
              const float sum0 = float(s_ct[8 * f + j]) + ph0[j];
              const float sum1 = float(s_ct[8 * f + 4 + j]) + ph1[j];
              sc_v[f][j] = (j < nva) ? (sum0 * sc0_base[j]) : -INFINITY;
              sc_v[f][4 + j] = (j < nvb) ? (sum1 * sc1_base[j]) : -INFINITY;
            }
          }
          #pragma clang loop unroll(full)
          for (short i = 0; i < 2; ++i) {
            float mb = -INFINITY;
            #pragma clang loop unroll(full)
            for (short f = 0; f < 2; ++f) {
              mb = max(mb, max(max(sc_v[f][4 * i], sc_v[f][4 * i + 1]), max(sc_v[f][4 * i + 2], sc_v[f][4 * i + 3])));
            }
            mb = max(mb, simd_shuffle_xor(mb, ushort(1)));
            mb = max(mb, simd_shuffle_xor(mb, ushort(8)));
            const bool mb_ok = (mb > -1e30f);
            const float mn = max(max_s[q_off + i], mb);
            fac[q_off + i] = (max_s[q_off + i] == -FLT_MAX || mn == -FLT_MAX) ? 0.0f : fast::exp2(max_s[q_off + i] - mn);
            bs[q_off + i] = (!mb_ok || mn == -FLT_MAX) ? 0.0f : fast::exp2(mb - mn);
            const float off = mb_ok ? (LOG127 - mb) : -100.0f;
            const int nv_0 = (i == 0) ? nva0 : nvb0;
            const int nv_1 = (i == 0) ? nva1 : nvb1;
            const float4 f0 = mb_ok ? float4(
                (0 < nv_0) ? fast::exp2(sc_v[0][4 * i + 0] + off) : 0.0f,
                (1 < nv_0) ? fast::exp2(sc_v[0][4 * i + 1] + off) : 0.0f,
                (2 < nv_0) ? fast::exp2(sc_v[0][4 * i + 2] + off) : 0.0f,
                (3 < nv_0) ? fast::exp2(sc_v[0][4 * i + 3] + off) : 0.0f) : float4(0.0f);
            const float4 f1 = mb_ok ? float4(
                (0 < nv_1) ? fast::exp2(sc_v[1][4 * i + 0] + off) : 0.0f,
                (1 < nv_1) ? fast::exp2(sc_v[1][4 * i + 1] + off) : 0.0f,
                (2 < nv_1) ? fast::exp2(sc_v[1][4 * i + 2] + off) : 0.0f,
                (3 < nv_1) ? fast::exp2(sc_v[1][4 * i + 3] + off) : 0.0f) : float4(0.0f);
            const int4 iq0 = metal::min(int4(metal::rint(f0)), int4(127));
            const int4 iq1 = metal::min(int4(metal::rint(f1)), int4(127));
            #pragma clang loop unroll(full)
            for (short j = 0; j < 4; ++j) {
              pa_out[0 + 4 * i + j] = int8_t(iq0[j]);
              pa_out[8 + 4 * i + j] = int8_t(iq1[j]);
            }
            const int4 r4 = iq0 + iq1;
            int rs_i = (r4[0] + r4[1]) + (r4[2] + r4[3]);
            rs_i += simd_shuffle_xor(rs_i, ushort(1));
            rs_i += simd_shuffle_xor(rs_i, ushort(8));
            max_s[q_off + i] = mn;
            sum_s[q_off + i] = fma(sum_s[q_off + i], fac[q_off + i], float(rs_i) * bs[q_off + i]);
          }
        };
        eval_softmax_pair(0, s_ct0, nvis0[0], nvis0[1], nvis1[0], nvis1[1], pa_ct0);
        if (has_q[2]) eval_softmax_pair(1, s_ct1, nvis2[0], nvis2[1], nvis3[0], nvis3[1], pa_ct1);

        {
          auto o_ct = pv_op.template get_destination_cooperative_tensor<
              metal::remove_addrspace_t<decltype(pa_ct0)>, metal::remove_addrspace_t<decltype(vb_ct)>, int32_t>();
          #pragma clang loop unroll(full)
          for (short ch_v = 0; ch_v < N_CH; ++ch_v) {
            pack_v_dir(kv_pref);
            if (ch_v + 1 < N_CH) {
              prefetch_kv_dir(vq_base, krow, ch_v + 1, kv_pref);
            } else if (has_next) {
              prefetch_kv_dir(kq_base, krow_next, 0, kv_pref);
            }
            pv_op.run(pa_ct0, vb_ct, o_ct);
            #pragma clang loop unroll(full)
            for (short g = 0; g < 16; ++g) {
              const short sl = (g >> 2) & 1;
              of0[ch_v * 16 + g] = fma(of0[ch_v * 16 + g], fac[sl], float(o_ct[g]) * bs[sl]);
            }
            if (has_q[2]) {
              pv_op.run(pa_ct1, vb_ct, o_ct);
              #pragma clang loop unroll(full)
              for (short g = 0; g < 16; ++g) {
                const short sl = (g >> 2) & 1;
                of1[ch_v * 16 + g] = fma(of1[ch_v * 16 + g], fac[2 + sl], float(o_ct[g]) * bs[2 + sl]);
              }
            }
          }
        }
      }
      if (has_more_chunks) threadgroup_barrier(mem_flags::mem_threadgroup);
    };

    int idx_q[4] = {0, 0, 0, 0};
    while (idx_q[0] < L_q[0] || idx_q[1] < L_q[1] || idx_q[2] < L_q[2] || idx_q[3] < L_q[3]) {
      int nsel_load[4], n_max[4];
      #pragma clang loop unroll(full)
      for (int q = 0; q < 4; ++q) {
        const int rem = metal::max(0, nsel[q] - idx_q[q]);
        nsel_load[q] = metal::min(CAP_R, rem);
        n_max[q] = metal::min(CAP_R, L_q[q] - idx_q[q]);
        for (int i = tid; i < nsel_load[q]; i += K21_NT) {
          k21_s17.merge.blk_tmp[q][i] = ushort(blocks[bl_off[q] + (long)(idx_q[q] + i) * bl_s2]);
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

      auto elem_q = [&](int q, int i) -> int {
        return (i < nsel_load[q]) ? int(k21_s17.merge.blk_tmp[q][i]) : c_q[q];
      };

      int lc[4];
      if constexpr (TOPK_CAP > CAP_R) {
        int cutoff = 0x7fffffff;
        #pragma clang loop unroll(full)
        for (int q = 0; q < 4; ++q) {
          const int next_v = (idx_q[q] + CAP_R < L_q[q])
              ? ((idx_q[q] + CAP_R < nsel[q]) ? blocks[bl_off[q] + (long)(idx_q[q] + CAP_R) * bl_s2] : c_q[q])
              : 0x7fffffff;
          cutoff = metal::min(cutoff, next_v);
        }
        #pragma clang loop unroll(full)
        for (int q = 0; q < 4; ++q) {
          if (cutoff < 0x7fffffff) {
            int lo = 0, hi = n_max[q];
            while (lo < hi) {
              const int m = (lo + hi) >> 1;
              if (elem_q(q, m) < cutoff) lo = m + 1; else hi = m;
            }
            lc[q] = lo;
          } else {
            lc[q] = n_max[q];
          }
        }
      } else {
        #pragma clang loop unroll(full)
        for (int q = 0; q < 4; ++q) lc[q] = n_max[q];
      }

      auto low_q = [&](int q, int x) -> int {
        int lo = 0, hi = lc[q];
        while (lo < hi) {
          const int m = (lo + hi) >> 1;
          if (elem_q(q, m) < x) lo = m + 1; else hi = m;
        }
        return lo;
      };

      constexpr int RUN = (CAP_R + K21_NT - 1) / K21_NT; // 5
      const int j0 = tid * RUN;
      uint keep_mask[3] = {0u, 0u, 0u};
      uint cnt_packed = 0u;
      for (int r = 0; r < RUN; ++r) {
        const int j = j0 + r;
        #pragma clang loop unroll(full)
        for (int q = 1; q < 4; ++q) {
          if (j < lc[q]) {
            const int x = elem_q(q, j);
            bool dup_prev = false;
            #pragma clang loop unroll(full)
            for (int p = 0; p < 3; ++p) {
              if (p < q) {
                const int lp = low_q(p, x);
                if (lp < lc[p] && elem_q(p, lp) == x) dup_prev = true;
              }
            }
            if (!dup_prev) {
              keep_mask[q - 1] |= (1u << r);
              cnt_packed += (1u << ((q - 1) * 10));
            }
          }
        }
      }
      uint pre_packed = simd_prefix_exclusive_sum(cnt_packed);
      const uint tot_packed = simd_sum(cnt_packed);
      if (lane == 0u) k21_s17.sg_tot[dh] = int(tot_packed);
      threadgroup_barrier(mem_flags::mem_threadgroup);
      for (int s_i = 0; s_i < int(dh); ++s_i) pre_packed += uint(k21_s17.sg_tot[s_i]);
      uint all_tot = 0u;
      for (int s_i = 0; s_i < K21_NSG; ++s_i) all_tot += uint(k21_s17.sg_tot[s_i]);

      #pragma clang loop unroll(full)
      for (int q = 1; q < 4; ++q) {
        int p_val = int((pre_packed >> ((q - 1) * 10)) & 0x3FFu);
        for (int r = 0; r < RUN && j0 + r < lc[q]; ++r) {
          k21_s17.merge.pref[q - 1][j0 + r] = ushort(p_val);
          p_val += int((keep_mask[q - 1] >> r) & 1u);
        }
        if (tid == 0) k21_s17.merge.pref[q - 1][lc[q]] = ushort((all_tot >> ((q - 1) * 10)) & 0x3FFu);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

      const int u1 = int(k21_s17.merge.pref[0][lc[1]]);
      const int u2 = int(k21_s17.merge.pref[1][lc[2]]);
      const int u3 = int(k21_s17.merge.pref[2][lc[3]]);
      const int U = lc[0] + u1 + u2 + u3;

      #pragma clang loop unroll(full)
      for (int q = 0; q < 4; ++q) {
        for (int i = tid; i < lc[q]; i += K21_NT) {
          if (q > 0 && k21_s17.merge.pref[q - 1][i + 1] == k21_s17.merge.pref[q - 1][i]) continue;
          const int x = elem_q(q, i);
          int pos = 0;
          uchar mask = 0u;
          #pragma clang loop unroll(full)
          for (int p = 0; p < 4; ++p) {
            const int lp = (p == q) ? i : low_q(p, x);
            const bool in_p = (p == q) || (lp < lc[p] && elem_q(p, lp) == x);
            if (p == 0) pos += lp;
            else pos += int(k21_s17.merge.pref[p - 1][lp]);
            if (in_p) mask |= uchar(1u << p);
          }
          k21_s17.uni_bid[pos] = ushort(x);
          k21_s17.uni_mask[pos] = mask;
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

      #pragma clang loop unroll(full)
      for (int q = 0; q < 4; ++q) idx_q[q] += lc[q];

      if (U == 0) {
        if (lc[0] == 0 && lc[1] == 0 && lc[2] == 0 && lc[3] == 0) break;
        continue;
      }
      run_merged_steps_17(U, (idx_q[0] < L_q[0] || idx_q[1] < L_q[1] || idx_q[2] < L_q[2] || idx_q[3] < L_q[3]));
    }

    const device float* vm_ptr = vm + (size_t)kvh * vm_strides[1] + (size_t)(dh * DH_DIM_P) * vm_strides[2];
    #pragma clang loop unroll(full)
    for (short q = 0; q < 4; ++q) {
      if (!has_q[q]) continue;
      const float rr = (sum_s[q] > 0.0f) ? (1.0f / (127.0f * sum_s[q])) : 0.0f;
      const int t_out = t_q[q];
      const short i = q & 1;
      const thread float* of_q = (q < 2) ? of0 : of1;
      device T* o_ptr = (device T*)out + ((long)h0 * (long)qL + (long)t_out) * D + dh * DH_DIM_P;
      #pragma clang loop unroll(full)
      for (short ch = 0; ch < 2 * N_CH; ++ch) {
        const int col = ch * 16 + int(fn);
        vec<T, 4> w_out;
        #pragma clang loop unroll(full)
        for (short j = 0; j < 4; ++j) {
          const float vm_c = metal::max(vm_ptr[(size_t)(col + j) * vm_strides[2]], 1e-20f);
          w_out[j] = T(of_q[(ch >> 1) * 16 + (ch & 1) * 8 + 4 * i + j] * (vm_c * rr));
        }
        *(device vec<T, 4>*)(o_ptr + col) = w_out;
      }
    }
  } else if constexpr (ADAPTIVE_PAIR != 0) {
    auto run_single_query_17 = [&](int q_tok, int comp_tok, int tok_end_tok, int ntail_tok, int nsel_tok, long bl_off_tok, float qs_sc_tok) {
      const int U_tok = (tok_end_tok > 0) ? (nsel_tok + (ntail_tok > 0 ? 1 : 0)) : 0;
      const int nsteps_tok = (U_tok + SB - 1) >> 3;
      {
        const int qr = int(lane >> 1);
        const int chunk = int(lane & 1) * 16;
        #pragma clang loop unroll(full)
        for (int ch_q = 0; ch_q < N_CH; ++ch_q) {
          uint4 qv = uint4(0);
          if (qr < 8) {
            const int hq_r = kvh * 8 + qr;
            const size_t qoff = ((size_t)hq_r * (size_t)qL + (size_t)q_tok) * 256ul + (size_t)(dh * DH_DIM_P + ch_q * K_SUB + chunk);
            qv = *(const device uint4*)(q_q + qoff);
          }
          *(threadgroup uint4*)(k21_s17.q_stage + dh * 512 + qr * K_SUB + chunk) = qv;
          simdgroup_barrier(mem_flags::mem_threadgroup);
          if (ch_q == 0) qa_ct0.load(q_sl);
          else qa_ct1.load(q_sl);
          simdgroup_barrier(mem_flags::mem_threadgroup);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }

      float of_s[16];
      #pragma clang loop unroll(full)
      for (short i = 0; i < 16; ++i) of_s[i] = 0.0f;
      float max_s_tok = -FLT_MAX;
      float sum_s_tok = 0.0f;

      int b_id_lane = 0;
      int nvis_lane = 0;
      auto fetch_step_s = [&](int u0) {
        b_id_lane = 0;
        nvis_lane = 0;
        if (lane < 8u) {
          const int u = u0 + int(lane);
          if (u < nsel_tok) {
            b_id_lane = blocks[bl_off_tok + (long)u * bl_s2];
            nvis_lane = metal::clamp(tok_end_tok - b_id_lane * 4, 0, 4);
          } else if (u < U_tok) {
            b_id_lane = comp_tok;
            nvis_lane = ntail_tok;
          }
        }
      };
      uint krow[4], krow_next[4];
      char4 kv_pref[8];
      auto compute_krow_s = [&](thread uint dst[4]) {
        #pragma clang loop unroll(full)
        for (short r = 0; r < 4; ++r) {
          const int bid = simd_shuffle(b_id_lane, ushort((fm + 8 * r) >> 2));
          dst[r] = (n_blk_k > 0) ? uint(metal::clamp(bid, 0, n_blk_k - 1)) : 0u;
        }
      };
      if (nsteps_tok > 0) {
        fetch_step_s(0);
        compute_krow_s(krow_next);
        prefetch_kv_dir(kq_base, krow_next, 0, kv_pref);
      }

      for (int step = 0; step < nsteps_tok; ++step) {
        #pragma clang loop unroll(full)
        for (short r = 0; r < 4; ++r) krow[r] = krow_next[r];
        int nvis[2];
        #pragma clang loop unroll(full)
        for (short f = 0; f < 2; ++f) {
          const ushort src_u = ushort(4 * f + (fn >> 2));
          nvis[f] = simd_shuffle(nvis_lane, src_u);
        }
        const int cur_bid_lane = b_id_lane;
        const bool has_next = (step + 1) < nsteps_tok;
        if (has_next) {
          fetch_step_s((step + 1) * SB);
          compute_krow_s(krow_next);
        }

        float fac = 1.0f;
        float bs = 0.0f;
        {
          auto s_ct = qk_op.template get_destination_cooperative_tensor<
              metal::remove_addrspace_t<decltype(qa_ct0)>, metal::remove_addrspace_t<decltype(kb_ct)>, int32_t>();
          #pragma clang loop unroll(full)
          for (short ch_k = 0; ch_k < N_CH; ++ch_k) {
            pack_k_dir(kv_pref);
            if (ch_k + 1 < N_CH) {
              prefetch_kv_dir(kq_base, krow, ch_k + 1, kv_pref);
            } else {
              prefetch_kv_dir(vq_base, krow, 0, kv_pref);
            }
            if (ch_k == 0) qk_op.run(qa_ct0, kb_ct, s_ct);
            else qk_op_acc.run(qa_ct1, kb_ct, s_ct);
          }

          constexpr float XCHG_SCALE = 1.0f / 64.0f;
          constexpr float XCHG_INV = 64.0f;
          if (step > 0) threadgroup_barrier(mem_flags::mem_threadgroup);
          {
            threadgroup half* mine = k21_s17.xchg_h[0][dh] + lane * 16;
            *(threadgroup half4*)(mine + 0) = half4(float4(s_ct[0], s_ct[1], s_ct[2], s_ct[3]) * XCHG_SCALE);
            *(threadgroup half4*)(mine + 4) = half4(float4(s_ct[8], s_ct[9], s_ct[10], s_ct[11]) * XCHG_SCALE);
          }
          if (dh == 0u && lane < 8u) {
            const int pos4 = cur_bid_lane * 4;
            float4 kv4 = float4(0.0f);
            if (pos4 + 3 < L_pad_k && ((reinterpret_cast<ulong>(ks_base + pos4) & 15ul) == 0ul)) {
              kv4 = *(const device float4*)(ks_base + pos4);
            } else {
              for (int jj = 0; jj < 4; ++jj) {
                if (pos4 + jj < L_pad_k) kv4[jj] = ks_base[pos4 + jj];
              }
            }
            *(threadgroup float4*)(k21_s17.ks_t + int(lane) * 4) = kv4;
          }
          threadgroup_barrier(mem_flags::mem_threadgroup);

          float4 sc0, sc1;
          const int nv0 = nvis[0], nv1 = nvis[1];
          const float4 kv4_0 = *(const threadgroup float4*)(k21_s17.ks_t + int(fn));
          const float4 kv4_1 = *(const threadgroup float4*)(k21_s17.ks_t + 16 + int(fn));
          const threadgroup half* p0 = k21_s17.xchg_h[0][(dh + 1) & 3] + lane * 16;
          const threadgroup half* p1 = k21_s17.xchg_h[0][(dh + 2) & 3] + lane * 16;
          const threadgroup half* p2 = k21_s17.xchg_h[0][(dh + 3) & 3] + lane * 16;
          const float4 sum0_v = float4(s_ct[0], s_ct[1], s_ct[2], s_ct[3])
              + (float4(*(const threadgroup half4*)(p0 + 0)) + float4(*(const threadgroup half4*)(p1 + 0)) + float4(*(const threadgroup half4*)(p2 + 0))) * XCHG_INV;
          const float4 sum1_v = float4(s_ct[8], s_ct[9], s_ct[10], s_ct[11])
              + (float4(*(const threadgroup half4*)(p0 + 4)) + float4(*(const threadgroup half4*)(p1 + 4)) + float4(*(const threadgroup half4*)(p2 + 4))) * XCHG_INV;
          const float4 sc0_b = qs_sc_tok * kv4_0;
          const float4 sc1_b = qs_sc_tok * kv4_1;
          #pragma clang loop unroll(full)
          for (short j = 0; j < 4; ++j) {
            sc0[j] = (j < nv0) ? (sum0_v[j] * sc0_b[j]) : -INFINITY;
            sc1[j] = (j < nv1) ? (sum1_v[j] * sc1_b[j]) : -INFINITY;
          }
          const float4 m4 = max(sc0, sc1);
          float mb = max(max(m4[0], m4[1]), max(m4[2], m4[3]));
          mb = max(mb, simd_shuffle_xor(mb, ushort(1)));
          mb = max(mb, simd_shuffle_xor(mb, ushort(8)));
          const bool mb_ok = (mb > -1e30f);
          const float mn = max(max_s_tok, mb);
          fac = (max_s_tok == -FLT_MAX || mn == -FLT_MAX) ? 0.0f : fast::exp2(max_s_tok - mn);
          bs = (!mb_ok || mn == -FLT_MAX) ? 0.0f : fast::exp2(mb - mn);
          const float off = mb_ok ? (LOG127 - mb) : -100.0f;
          const float4 f0 = mb_ok ? float4(
              (0 < nv0) ? fast::exp2(sc0[0] + off) : 0.0f,
              (1 < nv0) ? fast::exp2(sc0[1] + off) : 0.0f,
              (2 < nv0) ? fast::exp2(sc0[2] + off) : 0.0f,
              (3 < nv0) ? fast::exp2(sc0[3] + off) : 0.0f) : float4(0.0f);
          const float4 f1 = mb_ok ? float4(
              (0 < nv1) ? fast::exp2(sc1[0] + off) : 0.0f,
              (1 < nv1) ? fast::exp2(sc1[1] + off) : 0.0f,
              (2 < nv1) ? fast::exp2(sc1[2] + off) : 0.0f,
              (3 < nv1) ? fast::exp2(sc1[3] + off) : 0.0f) : float4(0.0f);
          const int4 iq0 = metal::min(int4(metal::rint(f0)), int4(127));
          const int4 iq1 = metal::min(int4(metal::rint(f1)), int4(127));
          #pragma clang loop unroll(full)
          for (short j = 0; j < 4; ++j) {
            pa_ct0[0 + j] = int8_t(iq0[j]);
            pa_ct0[4 + j] = int8_t(0);
            pa_ct0[8 + j] = int8_t(iq1[j]);
            pa_ct0[12 + j] = int8_t(0);
          }
          const int4 r4 = iq0 + iq1;
          int rs_i = (r4[0] + r4[1]) + (r4[2] + r4[3]);
          rs_i += simd_shuffle_xor(rs_i, ushort(1));
          rs_i += simd_shuffle_xor(rs_i, ushort(8));
          max_s_tok = mn;
          sum_s_tok = fma(sum_s_tok, fac, float(rs_i) * bs);
        }

        {
          auto o_ct = pv_op.template get_destination_cooperative_tensor<
              metal::remove_addrspace_t<decltype(pa_ct0)>, metal::remove_addrspace_t<decltype(vb_ct)>, int32_t>();
          #pragma clang loop unroll(full)
          for (short ch_v = 0; ch_v < N_CH; ++ch_v) {
            pack_v_dir(kv_pref);
            if (ch_v + 1 < N_CH) {
              prefetch_kv_dir(vq_base, krow, ch_v + 1, kv_pref);
            } else if (has_next) {
              prefetch_kv_dir(kq_base, krow_next, 0, kv_pref);
            }
            pv_op.run(pa_ct0, vb_ct, o_ct);
            #pragma clang loop unroll(full)
            for (short j = 0; j < 4; ++j) {
              of_s[ch_v * 8 + j] = fma(of_s[ch_v * 8 + j], fac, float(o_ct[j]) * bs);
              of_s[ch_v * 8 + 4 + j] = fma(of_s[ch_v * 8 + 4 + j], fac, float(o_ct[8 + j]) * bs);
            }
          }
        }
      }

      const float rr = (sum_s_tok > 0.0f) ? (1.0f / (127.0f * sum_s_tok)) : 0.0f;
      const device float* vm_ptr = vm + (size_t)kvh * vm_strides[1] + (size_t)(dh * DH_DIM_P) * vm_strides[2];
      device T* o_ptr = (device T*)out + ((long)h0 * (long)qL + (long)q_tok) * D + dh * DH_DIM_P;
      #pragma clang loop unroll(full)
      for (short ch = 0; ch < 2 * N_CH; ++ch) {
        const int col = ch * 16 + int(fn);
        vec<T, 4> w_out;
        #pragma clang loop unroll(full)
        for (short j = 0; j < 4; ++j) {
          const float vm_c = metal::max(vm_ptr[(size_t)(col + j) * vm_strides[2]], 1e-20f);
          w_out[j] = T(of_s[ch * 4 + j] * (vm_c * rr));
        }
        *(device vec<T, 4>*)(o_ptr + col) = w_out;
      }
    };

    for (int q = 0; q < 4; ++q) {
      if (!has_q[q]) continue;
      if (q > 0) threadgroup_barrier(mem_flags::mem_threadgroup);
      run_single_query_17(t_q[q], c_q[q], tok_end[q], ntail[q], nsel[q], bl_off[q], qs_sc[q]);
    }
  }
} else {
const int n_tq = (qL + 1) >> 1;
constexpr bool K21_DO_MIRROR = (K21_MODE == 18 || ((K21_MODE == 11 || K21_MODE == 15 || K21_MODE == 19 || K21_MODE == 20) && K21_MIRROR != 0));
if (K21_DO_MIRROR && tq >= n_tq) return;
const int tq_use = K21_DO_MIRROR
    ? ((tq & 1) ? (n_tq - 1 - (tq >> 1)) : (tq >> 1))
    : tq;
const int t0 = 2 * tq_use;
const bool has1 = (t0 + 1) < qL;
const int t1 = has1 ? (t0 + 1) : t0;

const int p0 = offset + t0;
const int c0 = (p0 + 1 > 0) ? ((p0 + 1) >> 2) : 0;
const int tok_end0 = metal::min(p0 + 1, kL);
const int ntail0 = (tok_end0 > (c0 << 2)) ? (tok_end0 - (c0 << 2)) : 0;

const int p1 = p0 + 1;
const int c1 = (p1 + 1 > 0) ? ((p1 + 1) >> 2) : 0;
const int tok_end1 = metal::min(p1 + 1, kL);
const int ntail1 = (has1 && tok_end1 > (c1 << 2)) ? (tok_end1 - (c1 << 2)) : 0;

const long bl_off0 = (long)t0 * blocks_strides[1];
const long bl_off1 = (long)t1 * blocks_strides[1];

int nsel0, nsel1;
if constexpr (K21_MODE == 19 || K21_MODE == 20) {
  threadgroup int* nsel_sm = (K21_MODE == 19) ? k21_s11.sg_tot : k21_s19.sg_tot;
  if (dh == 0u && lane < 2u) {
    if (lane == 0u) nsel_sm[0] = (tok_end0 > 0) ? find_nsel(bl_off0) : 0;
    else nsel_sm[1] = (has1 && tok_end1 > 0) ? find_nsel(bl_off1) : 0;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  nsel0 = nsel_sm[0];
  nsel1 = nsel_sm[1];
} else {
  nsel0 = (tok_end0 > 0) ? find_nsel(bl_off0) : 0;
  nsel1 = (has1 && tok_end1 > 0) ? find_nsel(bl_off1) : 0;
}
const int LA = (tok_end0 > 0) ? (nsel0 + (ntail0 > 0 ? 1 : 0)) : 0;
const int LB = (has1 && tok_end1 > 0) ? (nsel1 + (ntail1 > 0 ? 1 : 0)) : 0;

const float qs0_sc = q_s[(size_t)h0 * (size_t)qL + (size_t)t0] * scale2;
const float qs1_sc = has1 ? (q_s[(size_t)h0 * (size_t)qL + (size_t)t1] * scale2) : 0.0f;

auto should_pair_k21 = [&](int nt, int nsg_tot, threadgroup int* sg_tot_buf) -> bool {
  if (!has1 || LA == 0 || LB == 0) return false;
  threadgroup int* sm_cnt = (threadgroup int*)k21_sm_raw;
  constexpr int CNT_CAP = 1024;
  int dups_local = 0;
  for (int ia_c = 0; ia_c < LA; ia_c += CNT_CAP) {
    const int len_a = metal::min(CNT_CAP, LA - ia_c);
    for (int i = tid; i < len_a; i += nt) {
      const int idx_a = ia_c + i;
      sm_cnt[i] = (idx_a < nsel0) ? blocks[bl_off0 + (long)idx_a * bl_s2] : c0;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const int a_min = sm_cnt[0];
    const int a_max = sm_cnt[len_a - 1];
    for (int j = tid; j < LB; j += nt) {
      const int x = (j < nsel1) ? blocks[bl_off1 + (long)j * bl_s2] : c1;
      if (x >= a_min && x <= a_max) {
        int lo = 0;
        int hi = len_a;
        while (lo < hi) {
          const int m = (lo + hi) >> 1;
          if (sm_cnt[m] < x) lo = m + 1; else hi = m;
        }
        if (lo < len_a && sm_cnt[lo] == x) ++dups_local;
      }
    }
    if (ia_c + CNT_CAP < LA) threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  const int sg_dups = simd_sum(dups_local);
  if (lane == 0) sg_tot_buf[dh] = sg_dups;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  int dups = 0;
  for (int s_i = 0; s_i < nsg_tot; ++s_i) dups += sg_tot_buf[s_i];
  const int U_union = LA + LB - dups;
  if constexpr (PAIR_THRESH == 5) {
    return U_union * 8 <= (LA + LB) * 5;
  } else if constexpr (PAIR_THRESH > 10) {
    return U_union * 1000 <= (LA + LB) * PAIR_THRESH;
  } else {
    return U_union * 10 <= (LA + LB) * PAIR_THRESH;
  }
};

if constexpr (K21_MODE == 10) {
  // 4-SG BN_KV=64 (16x64x64 QK + 16x64x64 PV) wide-KV execution_simdgroup NAX SDPA (19,616 B SMEM <= 24 KB).
  constexpr int CAP_R = 256;
  constexpr int SB_10 = 16;
  constexpr int K21_NT = 128;
  constexpr int DH_DIM_10 = 64;
  constexpr int OC_10 = 32;
  constexpr float XCHG_SCALE = 1.0f / 64.0f;
  constexpr float XCHG_INV = 64.0f;

  bool use_paired = true;
  if constexpr (ADAPTIVE_PAIR != 0) {
    use_paired = should_pair_k21(K21_NT, 4, k21_s10.sg_tot);
  }

  constexpr auto qk_desc = mpp::tensor_ops::matmul2d_descriptor(
      16, 64, 64, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
  mpp::tensor_ops::matmul2d<qk_desc, metal::execution_simdgroup> qk_op;
  tensor<threadgroup int8_t, extents<int, 64, 16>, tensor_inline> Qt(
      k21_s10.sh.sg[dh].q, extents<int, 64, 16>(), array<int, 2>({1, 64}));
  tensor<threadgroup int8_t, extents<int, 64, 64>, tensor_inline> Kt(
      k21_s10.sh.sg[dh].kv, extents<int, 64, 64>(), array<int, 2>({1, 64}));
  auto q_sl = Qt.template slice<64, 16>(0, 0);
  auto k_sl = Kt.template slice<64, 64>(0, 0);
  auto qa_ct = qk_op.template get_left_input_cooperative_tensor<int8_t, int8_t, int32_t>();
  auto s_ct = qk_op.template get_destination_cooperative_tensor<
      metal::remove_addrspace_t<decltype(qa_ct)>, decltype(k_sl), int32_t>();

  constexpr auto pv_desc = mpp::tensor_ops::matmul2d_descriptor(
      16, 64, 64, false, false, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
  mpp::tensor_ops::matmul2d<pv_desc, metal::execution_simdgroup> pv_op;
  tensor<threadgroup int8_t, extents<int, 64, 64>, tensor_inline> Vt(
      k21_s10.sh.sg[dh].kv, extents<int, 64, 64>(), array<int, 2>({1, 64}));
  auto v_sl = Vt.template slice<64, 64>(0, 0);
  auto pa_ct = pv_op.template get_left_input_cooperative_tensor<int8_t, int8_t, int32_t>();
  auto o_ct = pv_op.template get_destination_cooperative_tensor<
      metal::remove_addrspace_t<decltype(pa_ct)>, decltype(v_sl), int32_t>();

  float of[OC_10];
  const size_t kq_head_base = (size_t)kvh * (size_t)kL * 256ul + (size_t)(int(dh) * DH_DIM_10);
  const size_t ks_head_base = (size_t)kvh * (size_t)kL;
  const device int8_t* kq_base = k_q + kq_head_base;
  const device int8_t* vq_base = v_q + kq_head_base;
  const device float* ks_base = k_s + ks_head_base;
  const int row_l = int(lane >> 2);
  const int c_off = int(lane & 3) * 16;

  if (use_paired) {
    {
      const int qr = int(lane >> 1);
      const int chunk = int(lane & 1) * 32;
      if (qr < 8 || has1) {
        const int hq_r = kvh * 8 + (qr & 7);
        const int q_tok = (qr < 8) ? t0 : t1;
        const size_t qoff = ((size_t)hq_r * (size_t)qL + (size_t)q_tok) * 256ul + (size_t)(int(dh) * DH_DIM_10 + chunk);
        #pragma clang loop unroll(full)
        for (int c = 0; c < 2; ++c) {
          *(threadgroup uint4*)(k21_s10.sh.sg[dh].q + qr * DH_DIM_10 + chunk + c * 16) = *(const device uint4*)(q_q + qoff + size_t(c * 16));
        }
      } else {
        #pragma clang loop unroll(full)
        for (int c = 0; c < 2; ++c) {
          *(threadgroup uint4*)(k21_s10.sh.sg[dh].q + qr * DH_DIM_10 + chunk + c * 16) = uint4(0);
        }
      }
      simdgroup_barrier(mem_flags::mem_threadgroup);
      qa_ct.load(q_sl);
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma clang loop unroll(full)
    for (short i = 0; i < OC_10; ++i) of[i] = 0.0f;
    float max_s[2] = {-FLT_MAX, -FLT_MAX};
    float sum_s[2] = {0.0f, 0.0f};

    auto run_merged_steps_10 = [&](int U, bool has_more_chunks) {
      const int nsteps = (U + SB_10 - 1) / SB_10;
      if (nsteps == 0) return;

      auto load_meta_tok = [&](int step_idx, int tok, thread int& kp_out, thread uchar& vis_out, thread float& ks_out) {
        const int u = step_idx * SB_10 + (tok >> 2);
        const int j = tok & 3;
        int k_pos = 0;
        uchar vis_mask = 0;
        if (kL > 0 && u < U) {
          const uint e = k21_s10.uni[u];
          const int b_id = int(e & 0xFFFFFFu);
          const int n0 = int((e >> 24) & 7u);
          const int n1 = int((e >> 27) & 7u);
          const int raw = b_id * 4 + j;
          if (raw >= 0 && raw < kL) {
            if (j < n0) vis_mask |= 1;
            if (has1 && j < n1) vis_mask |= 2;
          }
          k_pos = metal::clamp(raw, 0, kL - 1);
        }
        ks_out = (vis_mask != 0) ? ks_base[k_pos] : 0.0f;
        vis_out = vis_mask;
        kp_out = k_pos;
      };

      if (dh < 2u) {
        const int tok = int(dh) * 32 + int(lane);
        int kp0 = 0;
        uchar vis0 = 0;
        float ks0 = 0.0f;
        load_meta_tok(0, tok, kp0, vis0, ks0);
        k21_s10.ks_t[0][tok] = ks0;
        k21_s10.kvis[0][tok] = vis0;
        k21_s10.kpos_t[0][tok] = kp0;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

      uint4 k_pref[8];
      #pragma clang loop unroll(full)
      for (int p = 0; p < 8; ++p) {
        const int kp = k21_s10.kpos_t[0][p * 8 + row_l];
        k_pref[p] = *(const device uint4*)(kq_base + (size_t)kp * 256ul + (size_t)c_off);
      }

      for (int step = 0; step < nsteps; ++step) {
        const int cur_sb = step & 1;
        const int next_sb = cur_sb ^ 1;
        const bool has_next = (step + 1) < nsteps;

        #pragma clang loop unroll(full)
        for (int p = 0; p < 8; ++p) {
          const int tok = p * 8 + row_l;
          *(threadgroup uint4*)(k21_s10.sh.sg[dh].kv + tok * DH_DIM_10 + c_off) = k_pref[p];
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        uint4 v_pref[8];
        #pragma clang loop unroll(full)
        for (int p = 0; p < 8; ++p) {
          const int vp = k21_s10.kpos_t[cur_sb][p * 8 + row_l];
          v_pref[p] = *(const device uint4*)(vq_base + (size_t)vp * 256ul + (size_t)c_off);
        }
        int kp_n = 0;
        uchar vis_n = 0;
        float ks_n = 0.0f;
        if (dh < 2u && has_next) {
          load_meta_tok(step + 1, int(dh) * 32 + int(lane), kp_n, vis_n, ks_n);
        }

        qk_op.run(qa_ct, k_sl, s_ct);
        simdgroup_barrier(mem_flags::mem_threadgroup);

        {
          threadgroup half* mine = k21_s10.sh.sg[dh].xchg_h + lane * 32;
          #pragma clang loop unroll(full)
          for (short idx = 0; idx < 32; idx += 4) {
            *(threadgroup half4*)(mine + idx) = half4(
                float4(s_ct[idx], s_ct[idx + 1], s_ct[idx + 2], s_ct[idx + 3]) * XCHG_SCALE);
          }
        }
        if (dh < 2u && has_next) {
          const int tok = int(dh) * 32 + int(lane);
          k21_s10.ks_t[next_sb][tok] = ks_n;
          k21_s10.kvis[next_sb][tok] = vis_n;
          k21_s10.kpos_t[next_sb][tok] = kp_n;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float4 sc0[4], sc1[4];
        {
          const threadgroup half* p0 = k21_s10.sh.sg[(dh + 1) & 3].xchg_h + lane * 32;
          const threadgroup half* p1 = k21_s10.sh.sg[(dh + 2) & 3].xchg_h + lane * 32;
          const threadgroup half* p2 = k21_s10.sh.sg[(dh + 3) & 3].xchg_h + lane * 32;
          #pragma clang loop unroll(full)
          for (short f = 0; f < 4; ++f) {
            const int col_base = 16 * f + int(fn);
            const float4 kv_v4 = *(const threadgroup float4*)(k21_s10.ks_t[cur_sb] + col_base);
            const float4 ph0 = (float4(*(const threadgroup half4*)(p0 + 8 * f))
                + float4(*(const threadgroup half4*)(p1 + 8 * f))
                + float4(*(const threadgroup half4*)(p2 + 8 * f))) * XCHG_INV;
            const float4 ph1 = (float4(*(const threadgroup half4*)(p0 + 8 * f + 4))
                + float4(*(const threadgroup half4*)(p1 + 8 * f + 4))
                + float4(*(const threadgroup half4*)(p2 + 8 * f + 4))) * XCHG_INV;
            const float4 sc0_base = qs0_sc * kv_v4;
            const float4 sc1_base = qs1_sc * kv_v4;
            #pragma clang loop unroll(full)
            for (short j = 0; j < 4; ++j) {
              const uchar vm_col = k21_s10.kvis[cur_sb][col_base + j];
              const float sum0 = float(s_ct[8 * f + j]) + ph0[j];
              const float sum1 = float(s_ct[8 * f + 4 + j]) + ph1[j];
              sc0[f][j] = ((vm_col & 1) != 0) ? (sum0 * sc0_base[j]) : -INFINITY;
              sc1[f][j] = ((vm_col & 2) != 0) ? (sum1 * sc1_base[j]) : -INFINITY;
            }
          }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float fac[2], bs[2];
        #pragma clang loop unroll(full)
        for (short i = 0; i < 2; ++i) {
          float mb = -INFINITY;
          #pragma clang loop unroll(full)
          for (short f = 0; f < 4; ++f) {
            const float4 sv = (i == 0) ? sc0[f] : sc1[f];
            mb = max(mb, max(max(sv[0], sv[1]), max(sv[2], sv[3])));
          }
          mb = max(mb, simd_shuffle_xor(mb, ushort(1)));
          mb = max(mb, simd_shuffle_xor(mb, ushort(8)));
          const bool mb_ok = (mb > -1e30f);
          const float mn = max(max_s[i], mb);
          fac[i] = (max_s[i] == -FLT_MAX || mn == -FLT_MAX) ? 0.0f : fast::exp2(max_s[i] - mn);
          bs[i] = (!mb_ok || mn == -FLT_MAX) ? 0.0f : fast::exp2(mb - mn);
          const float off = mb_ok ? (LOG127 - mb) : -100.0f;
          int rs_i = 0;
          #pragma clang loop unroll(full)
          for (short f = 0; f < 4; ++f) {
            const float4 sv = (i == 0) ? sc0[f] : sc1[f];
            const float4 fv = mb_ok ? float4(
                metal::isfinite(sv[0]) ? fast::exp2(sv[0] + off) : 0.0f,
                metal::isfinite(sv[1]) ? fast::exp2(sv[1] + off) : 0.0f,
                metal::isfinite(sv[2]) ? fast::exp2(sv[2] + off) : 0.0f,
                metal::isfinite(sv[3]) ? fast::exp2(sv[3] + off) : 0.0f) : float4(0.0f);
            const int4 iq = metal::min(int4(metal::rint(fv)), int4(127));
            #pragma clang loop unroll(full)
            for (short j = 0; j < 4; ++j) {
              pa_ct[8 * f + 4 * i + j] = int8_t(iq[j]);
            }
            rs_i += (iq[0] + iq[1]) + (iq[2] + iq[3]);
          }
          rs_i += simd_shuffle_xor(rs_i, ushort(1));
          rs_i += simd_shuffle_xor(rs_i, ushort(8));
          max_s[i] = mn;
          sum_s[i] = fma(sum_s[i], fac[i], float(rs_i) * bs[i]);
        }

        #pragma clang loop unroll(full)
        for (int p = 0; p < 8; ++p) {
          const int tok = p * 8 + row_l;
          *(threadgroup uint4*)(k21_s10.sh.sg[dh].kv + tok * DH_DIM_10 + c_off) = v_pref[p];
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        if (has_next) {
          #pragma clang loop unroll(full)
          for (int p = 0; p < 8; ++p) {
            const int kp = k21_s10.kpos_t[next_sb][p * 8 + row_l];
            k_pref[p] = *(const device uint4*)(kq_base + (size_t)kp * 256ul + (size_t)c_off);
          }
        }

        pv_op.run(pa_ct, v_sl, o_ct);
        #pragma clang loop unroll(full)
        for (short g = 0; g < OC_10; ++g) {
          const short sl = (g >> 2) & 1;
          of[g] = fma(of[g], fac[sl], float(o_ct[g]) * bs[sl]);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
      }
      if (has_more_chunks) threadgroup_barrier(mem_flags::mem_threadgroup);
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
        k21_s10.sh.merge.blk_tmp[0][i] = blocks[bl_off0 + (long)(ia + i) * bl_s2];
      }
      for (int j = tid; j < nsel_b_load; j += K21_NT) {
        k21_s10.sh.merge.blk_tmp[1][j] = blocks[bl_off1 + (long)(ib + j) * bl_s2];
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

      auto ea = [&](int i) -> int { return i < nsel_a_load ? k21_s10.sh.merge.blk_tmp[0][i] : c0; };
      auto eb = [&](int j) -> int { return j < nsel_b_load ? k21_s10.sh.merge.blk_tmp[1][j] : c1; };

      int la_c = na_max;
      int lb_c = nb_max;
      if constexpr (TOPK_CAP > CAP_R) {
        const int next_a = (ia + CAP_R < LA)
            ? ((ia + CAP_R < nsel0) ? blocks[bl_off0 + (long)(ia + CAP_R) * bl_s2] : c0)
            : 0x7fffffff;
        const int next_b = (ib + CAP_R < LB)
            ? ((ib + CAP_R < nsel1) ? blocks[bl_off1 + (long)(ib + CAP_R) * bl_s2] : c1)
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

      auto lowA = [&](int x) -> int {
        int lo = 0, hi = la_c;
        while (lo < hi) {
          const int m = (lo + hi) >> 1;
          if (ea(m) < x) lo = m + 1; else hi = m;
        }
        return lo;
      };
      auto lowB = [&](int x) -> int {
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
      for (int r = 0; r < RUN && j0 + r < lb_c; ++r) {
        const int x = eb(j0 + r);
        const int l = lowA(x);
        if (l < la_c && ea(l) == x) {
          dup |= (1u << r);
          ++cnt;
        }
      }
      int pre = simd_prefix_exclusive_sum(cnt);
      const int tot = simd_sum(cnt);
      if (lane == 0) k21_s10.sg_tot[dh] = tot;
      threadgroup_barrier(mem_flags::mem_threadgroup);
      for (int s_i = 0; s_i < int(dh); ++s_i) pre += k21_s10.sg_tot[s_i];
      const int dups = k21_s10.sg_tot[0] + k21_s10.sg_tot[1] + k21_s10.sg_tot[2] + k21_s10.sg_tot[3];
      for (int r = 0; r < RUN && j0 + r < lb_c; ++r) {
        k21_s10.sh.merge.dpre[j0 + r] = ushort(pre);
        pre += int((dup >> r) & 1u);
      }
      if (tid == 0) k21_s10.sh.merge.dpre[lb_c] = ushort(dups);
      threadgroup_barrier(mem_flags::mem_threadgroup);

      for (int i = tid; i < la_c; i += K21_NT) {
        const int x = ea(i);
        const int l = lowB(x);
        const bool both = l < lb_c && eb(l) == x;
        const uint n0 = uint(metal::clamp(tok_end0 - x * 4, 0, 4));
        const uint n1 = both ? uint(metal::clamp(tok_end1 - x * 4, 0, 4)) : 0u;
        k21_s10.uni[i + l - int(k21_s10.sh.merge.dpre[l])] = uint(x) | (n0 << 24) | (n1 << 27);
      }
      for (int j = tid; j < lb_c; j += K21_NT) {
        const int x = eb(j);
        const int l = lowA(x);
        if (l < la_c && ea(l) == x) continue;
        const uint n1 = uint(metal::clamp(tok_end1 - x * 4, 0, 4));
        k21_s10.uni[j - int(k21_s10.sh.merge.dpre[j]) + l] = uint(x) | (n1 << 27);
      }
      const int U = la_c + lb_c - dups;
      threadgroup_barrier(mem_flags::mem_threadgroup);

      ia += la_c;
      ib += lb_c;

      if (U == 0) {
        if (la_c == 0 && lb_c == 0) break;
        continue;
      }
      run_merged_steps_10(U, (ia < LA || ib < LB));
    }

    const device float* vm_ptr = vm + (size_t)kvh * vm_strides[1] + (size_t)(int(dh) * DH_DIM_10) * vm_strides[2];
    #pragma clang loop unroll(full)
    for (short i = 0; i < 2; ++i) {
      if (i == 1 && !has1) continue;
      const float rr = (sum_s[i] > 0.0f) ? (1.0f / (127.0f * sum_s[i])) : 0.0f;
      const int t_out = (i == 0) ? t0 : t1;
      device T* o_ptr = (device T*)out + ((long)h0 * (long)qL + (long)t_out) * D + int(dh) * DH_DIM_10;
      #pragma clang loop unroll(full)
      for (short ch = 0; ch < 4; ++ch) {
        const int col = ch * 16 + int(fn);
        vec<T, 4> w_out;
        #pragma clang loop unroll(full)
        for (short j = 0; j < 4; ++j) {
          const float vm_c = metal::max(vm_ptr[(size_t)(col + j) * vm_strides[2]], 1e-20f);
          w_out[j] = T(of[ch * 8 + 4 * i + j] * (vm_c * rr));
        }
        *(device vec<T, 4>*)(o_ptr + col) = w_out;
      }
    }
  } else if constexpr (ADAPTIVE_PAIR != 0) {
    auto run_single_query_10 = [&](int q_tok, int comp_tok, int tok_end_tok, int ntail_tok, int nsel_tok, long bl_off_tok, float qs_sc_tok) {
      const int U_tok = (tok_end_tok > 0) ? (nsel_tok + (ntail_tok > 0 ? 1 : 0)) : 0;
      const int nsteps_tok = (U_tok + SB_10 - 1) / SB_10;
      {
        const int qr = int(lane >> 1);
        const int chunk = int(lane & 1) * 32;
        if (qr < 8) {
          const int hq_r = kvh * 8 + qr;
          const size_t qoff = ((size_t)hq_r * (size_t)qL + (size_t)q_tok) * 256ul + (size_t)(int(dh) * DH_DIM_10 + chunk);
          #pragma clang loop unroll(full)
          for (int c = 0; c < 2; ++c) {
            *(threadgroup uint4*)(k21_s10.sh.sg[dh].q + qr * DH_DIM_10 + chunk + c * 16) = *(const device uint4*)(q_q + qoff + size_t(c * 16));
          }
        } else {
          #pragma clang loop unroll(full)
          for (int c = 0; c < 2; ++c) {
            *(threadgroup uint4*)(k21_s10.sh.sg[dh].q + qr * DH_DIM_10 + chunk + c * 16) = uint4(0);
          }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        qa_ct.load(q_sl);
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }

      #pragma clang loop unroll(full)
      for (short i = 0; i < 16; ++i) of[i] = 0.0f;
      float max_s_tok = -FLT_MAX;
      float sum_s_tok = 0.0f;

      if (nsteps_tok > 0) {
        auto load_meta_tok_s = [&](int step_idx, int tok, thread int& kp_out, thread uchar& vis_out, thread float& ks_out) {
          const int u = step_idx * SB_10 + (tok >> 2);
          const int j = tok & 3;
          int k_pos = 0;
          uchar vis_mask = 0;
          if (kL > 0 && u < U_tok) {
            int b_id = 0;
            int nvis = 0;
            if (u < nsel_tok) {
              b_id = blocks[bl_off_tok + (long)u * bl_s2];
              nvis = metal::clamp(tok_end_tok - b_id * 4, 0, 4);
            } else {
              b_id = comp_tok;
              nvis = ntail_tok;
            }
            const int raw = b_id * 4 + j;
            if (raw >= 0 && raw < kL && j < nvis) vis_mask = 1;
            k_pos = metal::clamp(raw, 0, kL - 1);
          }
          ks_out = (vis_mask != 0) ? ks_base[k_pos] : 0.0f;
          vis_out = vis_mask;
          kp_out = k_pos;
        };

        if (dh < 2u) {
          const int tok = int(dh) * 32 + int(lane);
          int kp0 = 0;
          uchar vis0 = 0;
          float ks0 = 0.0f;
          load_meta_tok_s(0, tok, kp0, vis0, ks0);
          k21_s10.ks_t[0][tok] = ks0;
          k21_s10.kvis[0][tok] = vis0;
          k21_s10.kpos_t[0][tok] = kp0;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint4 k_pref[8];
        #pragma clang loop unroll(full)
        for (int p = 0; p < 8; ++p) {
          const int kp = k21_s10.kpos_t[0][p * 8 + row_l];
          k_pref[p] = *(const device uint4*)(kq_base + (size_t)kp * 256ul + (size_t)c_off);
        }

        for (int step = 0; step < nsteps_tok; ++step) {
          const int cur_sb = step & 1;
          const int next_sb = cur_sb ^ 1;
          const bool has_next = (step + 1) < nsteps_tok;

          #pragma clang loop unroll(full)
          for (int p = 0; p < 8; ++p) {
            const int tok = p * 8 + row_l;
            *(threadgroup uint4*)(k21_s10.sh.sg[dh].kv + tok * DH_DIM_10 + c_off) = k_pref[p];
          }
          simdgroup_barrier(mem_flags::mem_threadgroup);

          uint4 v_pref[8];
          #pragma clang loop unroll(full)
          for (int p = 0; p < 8; ++p) {
            const int vp = k21_s10.kpos_t[cur_sb][p * 8 + row_l];
            v_pref[p] = *(const device uint4*)(vq_base + (size_t)vp * 256ul + (size_t)c_off);
          }
          int kp_n = 0;
          uchar vis_n = 0;
          float ks_n = 0.0f;
          if (dh < 2u && has_next) {
            load_meta_tok_s(step + 1, int(dh) * 32 + int(lane), kp_n, vis_n, ks_n);
          }

          qk_op.run(qa_ct, k_sl, s_ct);
          simdgroup_barrier(mem_flags::mem_threadgroup);

          {
            threadgroup half* mine = k21_s10.sh.sg[dh].xchg_h + lane * 32;
            #pragma clang loop unroll(full)
            for (short f = 0; f < 4; ++f) {
              *(threadgroup half4*)(mine + 4 * f) = half4(
                  float4(s_ct[8 * f + 0], s_ct[8 * f + 1], s_ct[8 * f + 2], s_ct[8 * f + 3]) * XCHG_SCALE);
            }
          }
          if (dh < 2u && has_next) {
            const int tok = int(dh) * 32 + int(lane);
            k21_s10.ks_t[next_sb][tok] = ks_n;
            k21_s10.kvis[next_sb][tok] = vis_n;
            k21_s10.kpos_t[next_sb][tok] = kp_n;
          }
          threadgroup_barrier(mem_flags::mem_threadgroup);

          float4 sc0[4];
          {
            const threadgroup half* p0 = k21_s10.sh.sg[(dh + 1) & 3].xchg_h + lane * 32;
            const threadgroup half* p1 = k21_s10.sh.sg[(dh + 2) & 3].xchg_h + lane * 32;
            const threadgroup half* p2 = k21_s10.sh.sg[(dh + 3) & 3].xchg_h + lane * 32;
            #pragma clang loop unroll(full)
            for (short f = 0; f < 4; ++f) {
              const int col_base = 16 * f + int(fn);
              const float4 kv_v4 = *(const threadgroup float4*)(k21_s10.ks_t[cur_sb] + col_base);
              const float4 ph0 = (float4(*(const threadgroup half4*)(p0 + 4 * f))
                  + float4(*(const threadgroup half4*)(p1 + 4 * f))
                  + float4(*(const threadgroup half4*)(p2 + 4 * f))) * XCHG_INV;
              const float4 sc0_base = qs_sc_tok * kv_v4;
              #pragma clang loop unroll(full)
              for (short j = 0; j < 4; ++j) {
                const uchar vm_col = k21_s10.kvis[cur_sb][col_base + j];
                const float sum0 = float(s_ct[8 * f + j]) + ph0[j];
                sc0[f][j] = (vm_col != 0) ? (sum0 * sc0_base[j]) : -INFINITY;
              }
            }
          }
          threadgroup_barrier(mem_flags::mem_threadgroup);

          float mb = -INFINITY;
          #pragma clang loop unroll(full)
          for (short f = 0; f < 4; ++f) {
            mb = max(mb, max(max(sc0[f][0], sc0[f][1]), max(sc0[f][2], sc0[f][3])));
          }
          mb = max(mb, simd_shuffle_xor(mb, ushort(1)));
          mb = max(mb, simd_shuffle_xor(mb, ushort(8)));
          const bool mb_ok = (mb > -1e30f);
          const float mn = max(max_s_tok, mb);
          const float fac = (max_s_tok == -FLT_MAX || mn == -FLT_MAX) ? 0.0f : fast::exp2(max_s_tok - mn);
          const float bs = (!mb_ok || mn == -FLT_MAX) ? 0.0f : fast::exp2(mb - mn);
          const float off = mb_ok ? (LOG127 - mb) : -100.0f;
          int rs_i = 0;
          #pragma clang loop unroll(full)
          for (short f = 0; f < 4; ++f) {
            const float4 fv = mb_ok ? float4(
                metal::isfinite(sc0[f][0]) ? fast::exp2(sc0[f][0] + off) : 0.0f,
                metal::isfinite(sc0[f][1]) ? fast::exp2(sc0[f][1] + off) : 0.0f,
                metal::isfinite(sc0[f][2]) ? fast::exp2(sc0[f][2] + off) : 0.0f,
                metal::isfinite(sc0[f][3]) ? fast::exp2(sc0[f][3] + off) : 0.0f) : float4(0.0f);
            const int4 iq = metal::min(int4(metal::rint(fv)), int4(127));
            #pragma clang loop unroll(full)
            for (short j = 0; j < 4; ++j) {
              pa_ct[8 * f + j] = int8_t(iq[j]);
              pa_ct[8 * f + 4 + j] = int8_t(0);
            }
            rs_i += (iq[0] + iq[1]) + (iq[2] + iq[3]);
          }
          rs_i += simd_shuffle_xor(rs_i, ushort(1));
          rs_i += simd_shuffle_xor(rs_i, ushort(8));
          max_s_tok = mn;
          sum_s_tok = fma(sum_s_tok, fac, float(rs_i) * bs);

          #pragma clang loop unroll(full)
          for (int p = 0; p < 8; ++p) {
            const int tok = p * 8 + row_l;
            *(threadgroup uint4*)(k21_s10.sh.sg[dh].kv + tok * DH_DIM_10 + c_off) = v_pref[p];
          }
          simdgroup_barrier(mem_flags::mem_threadgroup);

          if (has_next) {
            #pragma clang loop unroll(full)
            for (int p = 0; p < 8; ++p) {
              const int kp = k21_s10.kpos_t[next_sb][p * 8 + row_l];
              k_pref[p] = *(const device uint4*)(kq_base + (size_t)kp * 256ul + (size_t)c_off);
            }
          }

          pv_op.run(pa_ct, v_sl, o_ct);
          #pragma clang loop unroll(full)
          for (short ch = 0; ch < 4; ++ch) {
            #pragma clang loop unroll(full)
            for (short j = 0; j < 4; ++j) {
              of[ch * 4 + j] = fma(of[ch * 4 + j], fac, float(o_ct[ch * 8 + j]) * bs);
            }
          }
          simdgroup_barrier(mem_flags::mem_threadgroup);
        }
      }

      const float rr = (sum_s_tok > 0.0f) ? (1.0f / (127.0f * sum_s_tok)) : 0.0f;
      const device float* vm_ptr = vm + (size_t)kvh * vm_strides[1] + (size_t)(int(dh) * DH_DIM_10) * vm_strides[2];
      device T* o_ptr = (device T*)out + ((long)h0 * (long)qL + (long)q_tok) * D + int(dh) * DH_DIM_10;
      #pragma clang loop unroll(full)
      for (short ch = 0; ch < 4; ++ch) {
        const int col = ch * 16 + int(fn);
        vec<T, 4> w_out;
        #pragma clang loop unroll(full)
        for (short j = 0; j < 4; ++j) {
          const float vm_c = metal::max(vm_ptr[(size_t)(col + j) * vm_strides[2]], 1e-20f);
          w_out[j] = T(of[ch * 4 + j] * (vm_c * rr));
        }
        *(device vec<T, 4>*)(o_ptr + col) = w_out;
      }
    };

    run_single_query_10(t0, c0, tok_end0, ntail0, nsel0, bl_off0, qs0_sc);
    if (has1) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
      run_single_query_10(t1, c1, tok_end1, ntail1, nsel1, bl_off1, qs1_sc);
    }
  }
} else if constexpr (K21_MODE == 7) {
  // 2-SG SMEM-staged coalesced uint4 gather (4 KB kv[2][32*64], 6,752 B <= 8 KB total SMEM):
  // 2x 16x32x64 QK + 2x 16x64x32 PV directly from SMEM tensors (zero kb_ct/vb_ct VGPRs).
  constexpr int CAP_R = 256;
  constexpr int SB_7 = 8;
  constexpr int K21_NT = 64;
  constexpr int DH_DIM_7 = 128;
  constexpr int OC_7 = 64;
  constexpr float XCHG_SCALE = 1.0f / 64.0f;
  constexpr float XCHG_INV = 64.0f;

  bool use_paired = true;
  if constexpr (ADAPTIVE_PAIR != 0) {
    use_paired = should_pair_k21(K21_NT, 2, k21_s7.sg_tot);
  }

  constexpr auto qk_desc = mpp::tensor_ops::matmul2d_descriptor(
      16, 32, 64, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
  constexpr auto qk_acc_desc = mpp::tensor_ops::matmul2d_descriptor(
      16, 32, 64, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
  mpp::tensor_ops::matmul2d<qk_desc, metal::execution_simdgroup> qk_op;
  mpp::tensor_ops::matmul2d<qk_acc_desc, metal::execution_simdgroup> qk_op_acc;
  tensor<threadgroup int8_t, extents<int, 128, 16>, tensor_inline> Qt(
      k21_s7.sg[dh].q_stage, extents<int, 128, 16>(), array<int, 2>({1, 128}));
  tensor<threadgroup int8_t, extents<int, 64, 32>, tensor_inline> Kt(
      k21_s7.sg[dh].kv, extents<int, 64, 32>(), array<int, 2>({1, 64}));
  auto q_sl0 = Qt.template slice<64, 16>(0, 0);
  auto q_sl1 = Qt.template slice<64, 16>(64, 0);
  auto k_sl = Kt.template slice<64, 32>(0, 0);
  auto qa_ct0 = qk_op.template get_left_input_cooperative_tensor<int8_t, int8_t, int32_t>();
  auto qa_ct1 = qk_op.template get_left_input_cooperative_tensor<int8_t, int8_t, int32_t>();
  auto s_ct = qk_op.template get_destination_cooperative_tensor<
      metal::remove_addrspace_t<decltype(qa_ct0)>, decltype(k_sl), int32_t>();

  constexpr auto pv_desc = mpp::tensor_ops::matmul2d_descriptor(
      16, 64, 32, false, false, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
  mpp::tensor_ops::matmul2d<pv_desc, metal::execution_simdgroup> pv_op;
  tensor<threadgroup int8_t, extents<int, 64, 32>, tensor_inline> Vt(
      k21_s7.sg[dh].kv, extents<int, 64, 32>(), array<int, 2>({1, 64}));
  auto v_sl = Vt.template slice<64, 32>(0, 0);
  auto pa_ct = pv_op.template get_left_input_cooperative_tensor<int8_t, int8_t, int32_t>();
  auto o_ct = pv_op.template get_destination_cooperative_tensor<
      metal::remove_addrspace_t<decltype(pa_ct)>, decltype(v_sl), int32_t>();

  float of[OC_7];
  const size_t kq_head_base = (size_t)kvh * (size_t)kL * 256ul + (size_t)(dh * DH_DIM_7);
  const size_t ks_head_base = (size_t)kvh * (size_t)kL;
  const int row_l = int(lane >> 2);
  const int c_off = int(lane & 3) * 16;
  const device int8_t* kq_base = k_q + kq_head_base + (size_t)c_off;
  const device int8_t* vq_base = v_q + kq_head_base + (size_t)c_off;
  const device float* ks_base = k_s + ks_head_base;

  if (use_paired) {
    {
      const int row_q = int(lane >> 3);
      const int col_q = int(lane & 7) * 16;
      #pragma clang loop unroll(full)
      for (int q_grp = 0; q_grp < 4; ++q_grp) {
        const int qr = q_grp * 4 + row_q;
        uint4 qv = uint4(0);
        if (qr < 8 || has1) {
          const int hq_r = kvh * 8 + (qr & 7);
          const int q_tok = (qr < 8) ? t0 : t1;
          const size_t qoff = ((size_t)hq_r * (size_t)qL + (size_t)q_tok) * 256ul + (size_t)(dh * DH_DIM_7 + col_q);
          qv = *(const device uint4*)(q_q + qoff);
        }
        *(threadgroup uint4*)(k21_s7.sg[dh].q_stage + qr * DH_DIM_7 + col_q) = qv;
      }
      simdgroup_barrier(mem_flags::mem_threadgroup);
      qa_ct0.load(q_sl0);
      qa_ct1.load(q_sl1);
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma clang loop unroll(full)
    for (short i = 0; i < OC_7; ++i) of[i] = 0.0f;
    float max_s[2] = {-FLT_MAX, -FLT_MAX};
    float sum_s[2] = {0.0f, 0.0f};

    auto run_merged_steps_7 = [&](int U, bool has_more_chunks) {
      const int nsteps = (U + SB_7 - 1) / SB_7;
      if (nsteps == 0) return;

      auto load_meta_tok_7 = [&](int step_idx, int tok, thread int& kp_out, thread uchar& vis_out, thread float& ks_out) {
        const int u = step_idx * SB_7 + (tok >> 2);
        const int j = tok & 3;
        int k_pos = 0;
        uchar vis_mask = 0;
        if (kL > 0 && u < U) {
          const uint e = k21_s7.uni[u];
          const int b_id = int(e & 0xFFFFFFu);
          const int n0 = int((e >> 24) & 7u);
          const int n1 = int((e >> 27) & 7u);
          const int raw = b_id * 4 + j;
          if (raw >= 0 && raw < kL) {
            if (j < n0) vis_mask |= 1;
            if (has1 && j < n1) vis_mask |= 2;
          }
          k_pos = metal::clamp(raw, 0, kL - 1);
        }
        ks_out = (vis_mask != 0) ? ks_base[k_pos] : 0.0f;
        vis_out = vis_mask;
        kp_out = k_pos;
      };

      if (dh == 0u) {
        int kp0 = 0;
        uchar vis0 = 0;
        float ks0 = 0.0f;
        load_meta_tok_7(0, int(lane), kp0, vis0, ks0);
        k21_s7.ks_t[0][lane] = ks0;
        k21_s7.kvis[0][lane] = vis0;
        k21_s7.kpos_t[0][lane] = kp0;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

      int pos_cur[4];
      uint4 k_pref[4];
      #pragma clang loop unroll(full)
      for (int p = 0; p < 4; ++p) {
        pos_cur[p] = k21_s7.kpos_t[0][p * 8 + row_l];
        k_pref[p] = *(const device uint4*)(kq_base + (size_t)pos_cur[p] * 256ul);
      }

      for (int step = 0; step < nsteps; ++step) {
        const int cur_sb = step & 1;
        const int next_sb = cur_sb ^ 1;
        const bool has_next = (step + 1) < nsteps;

        #pragma clang loop unroll(full)
        for (int p = 0; p < 4; ++p) {
          const int tok = p * 8 + row_l;
          *(threadgroup uint4*)(k21_s7.sg[dh].kv + tok * 64 + c_off) = k_pref[p];
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (int p = 0; p < 4; ++p) {
          k_pref[p] = *(const device uint4*)(kq_base + (size_t)pos_cur[p] * 256ul + 64ul);
        }
        qk_op.run(qa_ct0, k_sl, s_ct);
        simdgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (int p = 0; p < 4; ++p) {
          const int tok = p * 8 + row_l;
          *(threadgroup uint4*)(k21_s7.sg[dh].kv + tok * 64 + c_off) = k_pref[p];
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        uint4 v_pref[4];
        #pragma clang loop unroll(full)
        for (int p = 0; p < 4; ++p) {
          v_pref[p] = *(const device uint4*)(vq_base + (size_t)pos_cur[p] * 256ul);
        }
        int kp_n = 0;
        uchar vis_n = 0;
        float ks_n = 0.0f;
        if (dh == 0u && has_next) {
          load_meta_tok_7(step + 1, int(lane), kp_n, vis_n, ks_n);
        }
        qk_op_acc.run(qa_ct1, k_sl, s_ct);
        simdgroup_barrier(mem_flags::mem_threadgroup);

        {
          threadgroup half* mine = k21_s7.sg[dh].xchg_h + lane * 16;
          #pragma clang loop unroll(full)
          for (short idx = 0; idx < 16; idx += 4) {
            *(threadgroup half4*)(mine + idx) = half4(
                float4(s_ct[idx], s_ct[idx + 1], s_ct[idx + 2], s_ct[idx + 3]) * XCHG_SCALE);
          }
        }
        if (dh == 0u && has_next) {
          k21_s7.ks_t[next_sb][lane] = ks_n;
          k21_s7.kvis[next_sb][lane] = vis_n;
          k21_s7.kpos_t[next_sb][lane] = kp_n;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        vec<float, 8> sc_v[2];
        {
          const threadgroup half* peer_h = k21_s7.sg[1 - dh].xchg_h + lane * 16;
          #pragma clang loop unroll(full)
          for (short f = 0; f < 2; ++f) {
            const int col_base = 16 * f + int(fn);
            const float4 kv_v4 = *(const threadgroup float4*)(k21_s7.ks_t[cur_sb] + col_base);
            const float4 ph0 = float4(*(const threadgroup half4*)(peer_h + 8 * f)) * XCHG_INV;
            const float4 ph1 = float4(*(const threadgroup half4*)(peer_h + 8 * f + 4)) * XCHG_INV;
            const float4 sc0_base = qs0_sc * kv_v4;
            const float4 sc1_base = qs1_sc * kv_v4;
            #pragma clang loop unroll(full)
            for (short j = 0; j < 4; ++j) {
              const uchar vm_col = k21_s7.kvis[cur_sb][col_base + j];
              const float sum0 = float(s_ct[8 * f + j]) + ph0[j];
              const float sum1 = float(s_ct[8 * f + 4 + j]) + ph1[j];
              sc_v[f][j] = ((vm_col & 1) != 0) ? (sum0 * sc0_base[j]) : -INFINITY;
              sc_v[f][4 + j] = ((vm_col & 2) != 0) ? (sum1 * sc1_base[j]) : -INFINITY;
            }
          }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float fac[2], bs[2];
        #pragma clang loop unroll(full)
        for (short i = 0; i < 2; ++i) {
          float mb = -INFINITY;
          #pragma clang loop unroll(full)
          for (short f = 0; f < 2; ++f) {
            mb = max(mb, max(max(sc_v[f][4 * i], sc_v[f][4 * i + 1]), max(sc_v[f][4 * i + 2], sc_v[f][4 * i + 3])));
          }
          mb = max(mb, simd_shuffle_xor(mb, ushort(1)));
          mb = max(mb, simd_shuffle_xor(mb, ushort(8)));
          const bool mb_ok = (mb > -1e30f);
          const float mn = max(max_s[i], mb);
          fac[i] = (max_s[i] == -FLT_MAX || mn == -FLT_MAX) ? 0.0f : fast::exp2(max_s[i] - mn);
          bs[i] = (!mb_ok || mn == -FLT_MAX) ? 0.0f : fast::exp2(mb - mn);
          const float off = mb_ok ? (LOG127 - mb) : -100.0f;
          const float4 f0 = mb_ok ? float4(
              metal::isfinite(sc_v[0][4 * i + 0]) ? fast::exp2(sc_v[0][4 * i + 0] + off) : 0.0f,
              metal::isfinite(sc_v[0][4 * i + 1]) ? fast::exp2(sc_v[0][4 * i + 1] + off) : 0.0f,
              metal::isfinite(sc_v[0][4 * i + 2]) ? fast::exp2(sc_v[0][4 * i + 2] + off) : 0.0f,
              metal::isfinite(sc_v[0][4 * i + 3]) ? fast::exp2(sc_v[0][4 * i + 3] + off) : 0.0f) : float4(0.0f);
          const float4 f1 = mb_ok ? float4(
              metal::isfinite(sc_v[1][4 * i + 0]) ? fast::exp2(sc_v[1][4 * i + 0] + off) : 0.0f,
              metal::isfinite(sc_v[1][4 * i + 1]) ? fast::exp2(sc_v[1][4 * i + 1] + off) : 0.0f,
              metal::isfinite(sc_v[1][4 * i + 2]) ? fast::exp2(sc_v[1][4 * i + 2] + off) : 0.0f,
              metal::isfinite(sc_v[1][4 * i + 3]) ? fast::exp2(sc_v[1][4 * i + 3] + off) : 0.0f) : float4(0.0f);
          const int4 iq0 = metal::min(int4(metal::rint(f0)), int4(127));
          const int4 iq1 = metal::min(int4(metal::rint(f1)), int4(127));
          #pragma clang loop unroll(full)
          for (short j = 0; j < 4; ++j) {
            pa_ct[0 + 4 * i + j] = int8_t(iq0[j]);
            pa_ct[8 + 4 * i + j] = int8_t(iq1[j]);
          }
          const int4 r4 = iq0 + iq1;
          int rs_i = (r4[0] + r4[1]) + (r4[2] + r4[3]);
          rs_i += simd_shuffle_xor(rs_i, ushort(1));
          rs_i += simd_shuffle_xor(rs_i, ushort(8));
          max_s[i] = mn;
          sum_s[i] = fma(sum_s[i], fac[i], float(rs_i) * bs[i]);
        }

        #pragma clang loop unroll(full)
        for (int p = 0; p < 4; ++p) {
          const int tok = p * 8 + row_l;
          *(threadgroup uint4*)(k21_s7.sg[dh].kv + tok * 64 + c_off) = v_pref[p];
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (int p = 0; p < 4; ++p) {
          v_pref[p] = *(const device uint4*)(vq_base + (size_t)pos_cur[p] * 256ul + 64ul);
        }
        pv_op.run(pa_ct, v_sl, o_ct);
        #pragma clang loop unroll(full)
        for (short g = 0; g < 32; ++g) {
          const short sl = (g >> 2) & 1;
          of[g] = fma(of[g], fac[sl], float(o_ct[g]) * bs[sl]);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (int p = 0; p < 4; ++p) {
          const int tok = p * 8 + row_l;
          *(threadgroup uint4*)(k21_s7.sg[dh].kv + tok * 64 + c_off) = v_pref[p];
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        if (has_next) {
          #pragma clang loop unroll(full)
          for (int p = 0; p < 4; ++p) {
            pos_cur[p] = k21_s7.kpos_t[next_sb][p * 8 + row_l];
            k_pref[p] = *(const device uint4*)(kq_base + (size_t)pos_cur[p] * 256ul);
          }
        }
        pv_op.run(pa_ct, v_sl, o_ct);
        #pragma clang loop unroll(full)
        for (short g = 0; g < 32; ++g) {
          const short sl = (g >> 2) & 1;
          of[32 + g] = fma(of[32 + g], fac[sl], float(o_ct[g]) * bs[sl]);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
      }
      if (has_more_chunks) threadgroup_barrier(mem_flags::mem_threadgroup);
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
        k21_s7.merge.blk_tmp[0][i] = blocks[bl_off0 + (long)(ia + i) * bl_s2];
      }
      for (int j = tid; j < nsel_b_load; j += K21_NT) {
        k21_s7.merge.blk_tmp[1][j] = blocks[bl_off1 + (long)(ib + j) * bl_s2];
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

      auto ea = [&](int i) -> int { return i < nsel_a_load ? k21_s7.merge.blk_tmp[0][i] : c0; };
      auto eb = [&](int j) -> int { return j < nsel_b_load ? k21_s7.merge.blk_tmp[1][j] : c1; };

      int la_c = na_max;
      int lb_c = nb_max;
      if constexpr (TOPK_CAP > CAP_R) {
        const int next_a = (ia + CAP_R < LA)
            ? ((ia + CAP_R < nsel0) ? blocks[bl_off0 + (long)(ia + CAP_R) * bl_s2] : c0)
            : 0x7fffffff;
        const int next_b = (ib + CAP_R < LB)
            ? ((ib + CAP_R < nsel1) ? blocks[bl_off1 + (long)(ib + CAP_R) * bl_s2] : c1)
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

      auto lowA = [&](int x) -> int {
        int lo = 0, hi = la_c;
        while (lo < hi) {
          const int m = (lo + hi) >> 1;
          if (ea(m) < x) lo = m + 1; else hi = m;
        }
        return lo;
      };
      auto lowB = [&](int x) -> int {
        int lo = 0, hi = lb_c;
        while (lo < hi) {
          const int m = (lo + hi) >> 1;
          if (eb(m) < x) lo = m + 1; else hi = m;
        }
        return lo;
      };

      constexpr int RUN = (CAP_R + 1 + K21_NT - 1) / K21_NT; // 5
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
      int pre = simd_prefix_exclusive_sum(cnt);
      const int tot = simd_sum(cnt);
      if (lane == 0) k21_s7.sg_tot[dh] = tot;
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (dh == 1u) pre += k21_s7.sg_tot[0];
      const int dups = k21_s7.sg_tot[0] + k21_s7.sg_tot[1];
      for (int r = 0; r < RUN && j0 + r < lb_c; ++r) {
        k21_s7.merge.dpre[j0 + r] = ushort(pre);
        pre += int((dup >> r) & 1u);
      }
      if (tid == 0) k21_s7.merge.dpre[lb_c] = ushort(dups);
      threadgroup_barrier(mem_flags::mem_threadgroup);

      for (int i = tid; i < la_c; i += K21_NT) {
        const int x = ea(i);
        const int l = lowB(x);
        const bool both = l < lb_c && eb(l) == x;
        const uint n0 = uint(metal::clamp(tok_end0 - x * 4, 0, 4));
        const uint n1 = both ? uint(metal::clamp(tok_end1 - x * 4, 0, 4)) : 0u;
        k21_s7.uni[i + l - int(k21_s7.merge.dpre[l])] = uint(x) | (n0 << 24) | (n1 << 27);
      }
      for (int r = 0; r < RUN && j0 + r < lb_c; ++r) {
        if ((dup & (1u << r)) != 0u) continue;
        const int j = j0 + r;
        const int x = eb(j);
        const int l = cached_lowA[r];
        const uint n1 = uint(metal::clamp(tok_end1 - x * 4, 0, 4));
        k21_s7.uni[j - int(k21_s7.merge.dpre[j]) + l] = uint(x) | (n1 << 27);
      }
      const int U = la_c + lb_c - dups;
      threadgroup_barrier(mem_flags::mem_threadgroup);

      ia += la_c;
      ib += lb_c;

      if (U == 0) {
        if (la_c == 0 && lb_c == 0) break;
        continue;
      }
      run_merged_steps_7(U, (ia < LA || ib < LB));
    }

    const device float* vm_ptr = vm + (size_t)kvh * vm_strides[1] + (size_t)(dh * DH_DIM_7) * vm_strides[2];
    #pragma clang loop unroll(full)
    for (short i = 0; i < 2; ++i) {
      if (i == 1 && !has1) continue;
      const float rr = (sum_s[i] > 0.0f) ? (1.0f / (127.0f * sum_s[i])) : 0.0f;
      const int t_out = (i == 0) ? t0 : t1;
      device T* o_ptr = (device T*)out + ((long)h0 * (long)qL + (long)t_out) * D + dh * DH_DIM_7;
      #pragma clang loop unroll(full)
      for (short ch = 0; ch < 8; ++ch) {
        const int col = ch * 16 + int(fn);
        vec<T, 4> w_out;
        #pragma clang loop unroll(full)
        for (short j = 0; j < 4; ++j) {
          const float vm_c = metal::max(vm_ptr[(size_t)(col + j) * vm_strides[2]], 1e-20f);
          w_out[j] = T(of[ch * 8 + 4 * i + j] * (vm_c * rr));
        }
        *(device vec<T, 4>*)(o_ptr + col) = w_out;
      }
    }
  } else if constexpr (ADAPTIVE_PAIR != 0) {
    auto run_single_query_7 = [&](int q_tok, int comp_tok, int tok_end_tok, int ntail_tok, int nsel_tok, long bl_off_tok, float qs_sc_tok) {
      const int U_tok = (tok_end_tok > 0) ? (nsel_tok + (ntail_tok > 0 ? 1 : 0)) : 0;
      const int nsteps_tok = (U_tok + SB_7 - 1) / SB_7;
      {
        const int row_q = int(lane >> 3);
        const int col_q = int(lane & 7) * 16;
        #pragma clang loop unroll(full)
        for (int q_grp = 0; q_grp < 4; ++q_grp) {
          const int qr = q_grp * 4 + row_q;
          uint4 qv = uint4(0);
          if (qr < 8) {
            const int hq_r = kvh * 8 + qr;
            const size_t qoff = ((size_t)hq_r * (size_t)qL + (size_t)q_tok) * 256ul + (size_t)(dh * DH_DIM_7 + col_q);
            qv = *(const device uint4*)(q_q + qoff);
          }
          *(threadgroup uint4*)(k21_s7.sg[dh].q_stage + qr * DH_DIM_7 + col_q) = qv;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        qa_ct0.load(q_sl0);
        qa_ct1.load(q_sl1);
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }

      #pragma clang loop unroll(full)
      for (short i = 0; i < 32; ++i) of[i] = 0.0f;
      float max_s_tok = -FLT_MAX;
      float sum_s_tok = 0.0f;

      if (nsteps_tok > 0) {
        auto load_meta_tok_7s = [&](int step_idx, int tok, thread int& kp_out, thread uchar& vis_out, thread float& ks_out) {
          const int u = step_idx * SB_7 + (tok >> 2);
          const int j = tok & 3;
          int k_pos = 0;
          uchar vis_mask = 0;
          if (kL > 0 && u < U_tok) {
            int b_id = 0;
            int nvis = 0;
            if (u < nsel_tok) {
              b_id = blocks[bl_off_tok + (long)u * bl_s2];
              nvis = metal::clamp(tok_end_tok - b_id * 4, 0, 4);
            } else {
              b_id = comp_tok;
              nvis = ntail_tok;
            }
            const int raw = b_id * 4 + j;
            if (raw >= 0 && raw < kL && j < nvis) vis_mask = 1;
            k_pos = metal::clamp(raw, 0, kL - 1);
          }
          ks_out = (vis_mask != 0) ? ks_base[k_pos] : 0.0f;
          vis_out = vis_mask;
          kp_out = k_pos;
        };

        if (dh == 0u) {
          int kp0 = 0;
          uchar vis0 = 0;
          float ks0 = 0.0f;
          load_meta_tok_7s(0, int(lane), kp0, vis0, ks0);
          k21_s7.ks_t[0][lane] = ks0;
          k21_s7.kvis[0][lane] = vis0;
          k21_s7.kpos_t[0][lane] = kp0;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        int pos_cur[4];
        uint4 k_pref[4];
        #pragma clang loop unroll(full)
        for (int p = 0; p < 4; ++p) {
          pos_cur[p] = k21_s7.kpos_t[0][p * 8 + row_l];
          k_pref[p] = *(const device uint4*)(kq_base + (size_t)pos_cur[p] * 256ul);
        }

        for (int step = 0; step < nsteps_tok; ++step) {
          const int cur_sb = step & 1;
          const int next_sb = cur_sb ^ 1;
          const bool has_next = (step + 1) < nsteps_tok;

          #pragma clang loop unroll(full)
          for (int p = 0; p < 4; ++p) {
            const int tok = p * 8 + row_l;
            *(threadgroup uint4*)(k21_s7.sg[dh].kv + tok * 64 + c_off) = k_pref[p];
          }
          simdgroup_barrier(mem_flags::mem_threadgroup);

          #pragma clang loop unroll(full)
          for (int p = 0; p < 4; ++p) {
            k_pref[p] = *(const device uint4*)(kq_base + (size_t)pos_cur[p] * 256ul + 64ul);
          }
          qk_op.run(qa_ct0, k_sl, s_ct);
          simdgroup_barrier(mem_flags::mem_threadgroup);

          #pragma clang loop unroll(full)
          for (int p = 0; p < 4; ++p) {
            const int tok = p * 8 + row_l;
            *(threadgroup uint4*)(k21_s7.sg[dh].kv + tok * 64 + c_off) = k_pref[p];
          }
          simdgroup_barrier(mem_flags::mem_threadgroup);

          uint4 v_pref[4];
          #pragma clang loop unroll(full)
          for (int p = 0; p < 4; ++p) {
            v_pref[p] = *(const device uint4*)(vq_base + (size_t)pos_cur[p] * 256ul);
          }
          int kp_n = 0;
          uchar vis_n = 0;
          float ks_n = 0.0f;
          if (dh == 0u && has_next) {
            load_meta_tok_7s(step + 1, int(lane), kp_n, vis_n, ks_n);
          }
          qk_op_acc.run(qa_ct1, k_sl, s_ct);
          simdgroup_barrier(mem_flags::mem_threadgroup);

          {
            threadgroup half* mine = k21_s7.sg[dh].xchg_h + lane * 16;
            *(threadgroup half4*)(mine + 0) = half4(float4(s_ct[0], s_ct[1], s_ct[2], s_ct[3]) * XCHG_SCALE);
            *(threadgroup half4*)(mine + 4) = half4(float4(s_ct[8], s_ct[9], s_ct[10], s_ct[11]) * XCHG_SCALE);
          }
          if (dh == 0u && has_next) {
            k21_s7.ks_t[next_sb][lane] = ks_n;
            k21_s7.kvis[next_sb][lane] = vis_n;
            k21_s7.kpos_t[next_sb][lane] = kp_n;
          }
          threadgroup_barrier(mem_flags::mem_threadgroup);

          float4 sc0, sc1;
          {
            const threadgroup half* peer_h = k21_s7.sg[1 - dh].xchg_h + lane * 16;
            const float4 kv4_0 = *(const threadgroup float4*)(k21_s7.ks_t[cur_sb] + int(fn));
            const float4 kv4_1 = *(const threadgroup float4*)(k21_s7.ks_t[cur_sb] + 16 + int(fn));
            const float4 sum0_v = float4(s_ct[0], s_ct[1], s_ct[2], s_ct[3]) + float4(*(const threadgroup half4*)(peer_h + 0)) * XCHG_INV;
            const float4 sum1_v = float4(s_ct[8], s_ct[9], s_ct[10], s_ct[11]) + float4(*(const threadgroup half4*)(peer_h + 4)) * XCHG_INV;
            const float4 sc0_b = qs_sc_tok * kv4_0;
            const float4 sc1_b = qs_sc_tok * kv4_1;
            #pragma clang loop unroll(full)
            for (short j = 0; j < 4; ++j) {
              const uchar vm0 = k21_s7.kvis[cur_sb][int(fn) + j];
              const uchar vm1 = k21_s7.kvis[cur_sb][16 + int(fn) + j];
              sc0[j] = (vm0 != 0) ? (sum0_v[j] * sc0_b[j]) : -INFINITY;
              sc1[j] = (vm1 != 0) ? (sum1_v[j] * sc1_b[j]) : -INFINITY;
            }
          }
          threadgroup_barrier(mem_flags::mem_threadgroup);

          const float4 m4 = max(sc0, sc1);
          float mb = max(max(m4[0], m4[1]), max(m4[2], m4[3]));
          mb = max(mb, simd_shuffle_xor(mb, ushort(1)));
          mb = max(mb, simd_shuffle_xor(mb, ushort(8)));
          const bool mb_ok = (mb > -1e30f);
          const float mn = max(max_s_tok, mb);
          const float fac = (max_s_tok == -FLT_MAX || mn == -FLT_MAX) ? 0.0f : fast::exp2(max_s_tok - mn);
          const float bs = (!mb_ok || mn == -FLT_MAX) ? 0.0f : fast::exp2(mb - mn);
          const float off = mb_ok ? (LOG127 - mb) : -100.0f;
          const float4 f0 = mb_ok ? float4(
              metal::isfinite(sc0[0]) ? fast::exp2(sc0[0] + off) : 0.0f,
              metal::isfinite(sc0[1]) ? fast::exp2(sc0[1] + off) : 0.0f,
              metal::isfinite(sc0[2]) ? fast::exp2(sc0[2] + off) : 0.0f,
              metal::isfinite(sc0[3]) ? fast::exp2(sc0[3] + off) : 0.0f) : float4(0.0f);
          const float4 f1 = mb_ok ? float4(
              metal::isfinite(sc1[0]) ? fast::exp2(sc1[0] + off) : 0.0f,
              metal::isfinite(sc1[1]) ? fast::exp2(sc1[1] + off) : 0.0f,
              metal::isfinite(sc1[2]) ? fast::exp2(sc1[2] + off) : 0.0f,
              metal::isfinite(sc1[3]) ? fast::exp2(sc1[3] + off) : 0.0f) : float4(0.0f);
          const int4 iq0 = metal::min(int4(metal::rint(f0)), int4(127));
          const int4 iq1 = metal::min(int4(metal::rint(f1)), int4(127));
          #pragma clang loop unroll(full)
          for (short j = 0; j < 4; ++j) {
            pa_ct[0 + j] = int8_t(iq0[j]);
            pa_ct[4 + j] = int8_t(0);
            pa_ct[8 + j] = int8_t(iq1[j]);
            pa_ct[12 + j] = int8_t(0);
          }
          const int4 r4 = iq0 + iq1;
          int rs_i = (r4[0] + r4[1]) + (r4[2] + r4[3]);
          rs_i += simd_shuffle_xor(rs_i, ushort(1));
          rs_i += simd_shuffle_xor(rs_i, ushort(8));
          max_s_tok = mn;
          sum_s_tok = fma(sum_s_tok, fac, float(rs_i) * bs);

          #pragma clang loop unroll(full)
          for (int p = 0; p < 4; ++p) {
            const int tok = p * 8 + row_l;
            *(threadgroup uint4*)(k21_s7.sg[dh].kv + tok * 64 + c_off) = v_pref[p];
          }
          simdgroup_barrier(mem_flags::mem_threadgroup);

          #pragma clang loop unroll(full)
          for (int p = 0; p < 4; ++p) {
            v_pref[p] = *(const device uint4*)(vq_base + (size_t)pos_cur[p] * 256ul + 64ul);
          }
          pv_op.run(pa_ct, v_sl, o_ct);
          #pragma clang loop unroll(full)
          for (short ch = 0; ch < 4; ++ch) {
            #pragma clang loop unroll(full)
            for (short j = 0; j < 4; ++j) {
              of[ch * 4 + j] = fma(of[ch * 4 + j], fac, float(o_ct[ch * 8 + j]) * bs);
            }
          }
          simdgroup_barrier(mem_flags::mem_threadgroup);

          #pragma clang loop unroll(full)
          for (int p = 0; p < 4; ++p) {
            const int tok = p * 8 + row_l;
            *(threadgroup uint4*)(k21_s7.sg[dh].kv + tok * 64 + c_off) = v_pref[p];
          }
          simdgroup_barrier(mem_flags::mem_threadgroup);

          if (has_next) {
            #pragma clang loop unroll(full)
            for (int p = 0; p < 4; ++p) {
              pos_cur[p] = k21_s7.kpos_t[next_sb][p * 8 + row_l];
              k_pref[p] = *(const device uint4*)(kq_base + (size_t)pos_cur[p] * 256ul);
            }
          }
          pv_op.run(pa_ct, v_sl, o_ct);
          #pragma clang loop unroll(full)
          for (short ch = 0; ch < 4; ++ch) {
            #pragma clang loop unroll(full)
            for (short j = 0; j < 4; ++j) {
              of[16 + ch * 4 + j] = fma(of[16 + ch * 4 + j], fac, float(o_ct[ch * 8 + j]) * bs);
            }
          }
          simdgroup_barrier(mem_flags::mem_threadgroup);
        }
      }

      const float rr = (sum_s_tok > 0.0f) ? (1.0f / (127.0f * sum_s_tok)) : 0.0f;
      const device float* vm_ptr = vm + (size_t)kvh * vm_strides[1] + (size_t)(dh * DH_DIM_7) * vm_strides[2];
      device T* o_ptr = (device T*)out + ((long)h0 * (long)qL + (long)q_tok) * D + dh * DH_DIM_7;
      #pragma clang loop unroll(full)
      for (short ch = 0; ch < 8; ++ch) {
        const int col = ch * 16 + int(fn);
        vec<T, 4> w_out;
        #pragma clang loop unroll(full)
        for (short j = 0; j < 4; ++j) {
          const float vm_c = metal::max(vm_ptr[(size_t)(col + j) * vm_strides[2]], 1e-20f);
          w_out[j] = T(of[ch * 4 + j] * (vm_c * rr));
        }
        *(device vec<T, 4>*)(o_ptr + col) = w_out;
      }
    };

    run_single_query_7(t0, c0, tok_end0, ntail0, nsel0, bl_off0, qs0_sc);
    if (has1) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
      run_single_query_7(t1, c1, tok_end1, ntail1, nsel1, bl_off1, qs1_sc);
    }
  }
} else if constexpr (K21_MODE == 18) {
  // 2-SG DH_DIM=128 cooperative SMEM-staged K27_MODE=3-style sparse NAX (15,524 B <= 16 KB SMEM, 2 TGs/core):
  // 16x32x128 QK + 16x128x32 PV directly from SMEM tensors (zero kb_ct/vb_ct/qa_ct VGPRs),
  // coalesced 512B/block uint4 gathers from BLK_KV (BLK_KV_VEC=0), causal-mirrored TG order,
  // CAP_R=514 single-pass merge (KB<=512), and M11-exact SB=8 online softmax + half4 xchg_h schedule.
  constexpr int CAP_R = 514;
  constexpr int SB_18 = 8;
  constexpr int K21_NT = 64;
  constexpr int DH_DIM_18 = 128;
  constexpr int OF_CAP_18 = 64;
  constexpr float XCHG_SCALE = 1.0f / 64.0f;
  constexpr float XCHG_INV = 64.0f;

  bool use_paired = true;
  if constexpr (ADAPTIVE_PAIR != 0) {
    use_paired = should_pair_k21(K21_NT, 2, k21_s18.sg_tot);
  }

  constexpr auto qk_desc = mpp::tensor_ops::matmul2d_descriptor(
      16, 32, DH_DIM_18, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
  mpp::tensor_ops::matmul2d<qk_desc, metal::execution_simdgroup> qk_op;
  tensor<threadgroup int8_t, extents<int, DH_DIM_18, 16>, tensor_inline> Qt(
      k21_s18.sg_q[dh].q_smem, extents<int, DH_DIM_18, 16>(), array<int, 2>({1, DH_DIM_18}));
  tensor<threadgroup int8_t, extents<int, DH_DIM_18, 32>, tensor_inline> Kt(
      k21_s18.sh.sg[dh].kv_smem, extents<int, DH_DIM_18, 32>(), array<int, 2>({1, DH_DIM_18}));
  auto q_sl = Qt.template slice<DH_DIM_18, 16>(0, 0);
  auto k_sl = Kt.template slice<DH_DIM_18, 32>(0, 0);

  constexpr auto pv_desc = mpp::tensor_ops::matmul2d_descriptor(
      16, DH_DIM_18, 32, false, false, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
  mpp::tensor_ops::matmul2d<pv_desc, metal::execution_simdgroup> pv_op;
  tensor<threadgroup int8_t, extents<int, DH_DIM_18, 32>, tensor_inline> Vt(
      k21_s18.sh.sg[dh].kv_smem, extents<int, DH_DIM_18, 32>(), array<int, 2>({1, DH_DIM_18}));
  auto v_sl = Vt.template slice<DH_DIM_18, 32>(0, 0);
  auto pa_ct = pv_op.template get_left_input_cooperative_tensor<int8_t, int8_t, int32_t>();

  const int n_blk_k = (kL + 3) >> 2;
  const int h_blk_stride = (params[6] > 0) ? params[6] : n_blk_k;
  const int L_pad_k = n_blk_k * 4;
  const size_t kq_blk_base = (size_t)kvh * (size_t)h_blk_stride * 1024ul
      + (size_t)dh * 512ul
      + (size_t)lane * 16ul;
  const device int8_t* kq_base = k_q + kq_blk_base;
  const device int8_t* vq_base = v_q + kq_blk_base;
  const device float* ks_base = k_s + (size_t)kvh * (size_t)h_blk_stride * 4ul;
  const int j_blk = int((lane >> 1) & 3u);
  const int c_blk = int(lane >> 3) * 32 + int(lane & 1u) * 16;

  auto load_q_18 = [&](int q0_tok, int q1_tok, bool has_second) {
    const int row_q = int(lane >> 3);
    const int col_q = int(lane & 7) * 16;
    #pragma clang loop unroll(full)
    for (int q_grp = 0; q_grp < 4; ++q_grp) {
      const int qr = q_grp * 4 + row_q;
      uint4 qv = uint4(0);
      if (qr < 8 || has_second) {
        const int hq_r = kvh * 8 + (qr & 7);
        const int q_tok = (qr < 8) ? q0_tok : q1_tok;
        const size_t qoff = ((size_t)hq_r * (size_t)qL + (size_t)q_tok) * 256ul + (size_t)(dh * DH_DIM_18 + col_q);
        qv = *(const device uint4*)(q_q + qoff);
      }
      *(threadgroup uint4*)(k21_s18.sg_q[dh].q_smem + qr * DH_DIM_18 + col_q) = qv;
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
  };

  auto prefetch_kv_32_18 = [&](const device int8_t* base, int bid_lane, thread uint4 dst[8]) {
    #pragma clang loop unroll(full)
    for (int p_i = 0; p_i < 8; ++p_i) {
      const int bid = simd_shuffle(bid_lane, ushort(p_i));
      const uint kb_idx = (n_blk_k > 0) ? uint(metal::clamp(bid, 0, n_blk_k - 1)) : 0u;
      dst[p_i] = *(const device uint4*)(base + (size_t)kb_idx * 1024ul);
    }
  };

  auto stage_kv_32_18 = [&](const thread uint4 src[8]) {
    #pragma clang loop unroll(full)
    for (int p_i = 0; p_i < 8; ++p_i) {
      *(threadgroup uint4*)(k21_s18.sh.sg[dh].kv_smem + (p_i * 4 + j_blk) * 128 + c_blk) = src[p_i];
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
  };

  auto load_ks_tile_18 = [&](int cur_bid_lane) {
    if (dh == 0u && lane < 8u) {
      const int pos4 = cur_bid_lane * 4;
      float4 kv4 = float4(0.0f);
      if (pos4 >= 0 && pos4 + 3 < L_pad_k && ((reinterpret_cast<ulong>(ks_base + pos4) & 15ul) == 0ul)) {
        kv4 = *(const device float4*)(ks_base + pos4);
      } else {
        for (int jj = 0; jj < 4; ++jj) {
          if (pos4 + jj >= 0 && pos4 + jj < L_pad_k) kv4[jj] = ks_base[pos4 + jj];
        }
      }
      *(threadgroup float4*)(k21_s18.ks_t + int(lane) * 4) = kv4;
    }
  };

  if (use_paired) {
    load_q_18(t0, t1, has1);

    float of[OF_CAP_18];
    #pragma clang loop unroll(full)
    for (short i = 0; i < OF_CAP_18; ++i) of[i] = 0.0f;
    float max_s[2] = {-FLT_MAX, -FLT_MAX};
    float sum_s[2] = {0.0f, 0.0f};

    auto run_merged_steps_18 = [&](int U, bool has_more_chunks) {
      const int nsteps = (U + SB_18 - 1) >> 3;
      if (nsteps == 0) return;

      int b_id_lane = 0, n0_lane = 0, n1_lane = 0;
      auto fetch_step_18 = [&](int u0) {
        b_id_lane = 0; n0_lane = 0; n1_lane = 0;
        if (lane < 8u) {
          const int u = u0 + int(lane);
          if (u < U) {
            b_id_lane = int(k21_s18.uni_bid[u]);
            const uchar n01 = k21_s18.uni_n01[u];
            n0_lane = int(n01 & 0xFu);
            n1_lane = int(n01 >> 4);
          }
        }
      };

      uint4 pref[8];
      fetch_step_18(0);
      prefetch_kv_32_18(kq_base, b_id_lane, pref);

      for (int step = 0; step < nsteps; ++step) {
        const bool has_next = (step + 1) < nsteps;
        int nvis0[2], nvis1[2];
        #pragma clang loop unroll(full)
        for (short f = 0; f < 2; ++f) {
          const ushort src_u = ushort(4 * f + (fn >> 2));
          nvis0[f] = simd_shuffle(n0_lane, src_u);
          nvis1[f] = has1 ? simd_shuffle(n1_lane, src_u) : 0;
        }
        const int cur_bid_lane = b_id_lane;
        if (has_next) fetch_step_18((step + 1) * SB_18);

        float fac[2] = {1.0f, 1.0f};
        float bs[2] = {0.0f, 0.0f};
        {
          auto s_ct = qk_op.template get_destination_cooperative_tensor<
              decltype(q_sl), decltype(k_sl), int32_t>();

          stage_kv_32_18(pref);
          prefetch_kv_32_18(vq_base, cur_bid_lane, pref);
          qk_op.run(q_sl, k_sl, s_ct);
          simdgroup_barrier(mem_flags::mem_threadgroup);

          {
            threadgroup half* mine = k21_s18.sh.sg[dh].xchg_h + lane * 16;
            #pragma clang loop unroll(full)
            for (short i = 0; i < 16; i += 4) {
              *(threadgroup half4*)(mine + i) = half4(float4(s_ct[i], s_ct[i + 1], s_ct[i + 2], s_ct[i + 3]) * XCHG_SCALE);
            }
          }
          load_ks_tile_18(cur_bid_lane);
          threadgroup_barrier(mem_flags::mem_threadgroup);

          const threadgroup half* peer_h = k21_s18.sh.sg[1 - dh].xchg_h + lane * 16;
          vec<float, 8> sc_v[2];
          #pragma clang loop unroll(full)
          for (short f = 0; f < 2; ++f) {
            const int nv0 = nvis0[f];
            const int nv1 = nvis1[f];
            const float4 kv_v4 = *(const threadgroup float4*)(k21_s18.ks_t + 16 * f + int(fn));
            const float4 ph0 = float4(*(const threadgroup half4*)(peer_h + 8 * f)) * XCHG_INV;
            const float4 ph1 = float4(*(const threadgroup half4*)(peer_h + 8 * f + 4)) * XCHG_INV;
            const float4 sc0_base = qs0_sc * kv_v4;
            const float4 sc1_base = qs1_sc * kv_v4;
            #pragma clang loop unroll(full)
            for (short j = 0; j < 4; ++j) {
              const float sum0 = float(s_ct[8 * f + j]) + ph0[j];
              const float sum1 = float(s_ct[8 * f + 4 + j]) + ph1[j];
              sc_v[f][j] = (j < nv0) ? (sum0 * sc0_base[j]) : -INFINITY;
              sc_v[f][4 + j] = (j < nv1) ? (sum1 * sc1_base[j]) : -INFINITY;
            }
          }
          threadgroup_barrier(mem_flags::mem_threadgroup);

          #pragma clang loop unroll(full)
          for (short i = 0; i < 2; ++i) {
            float mb = -INFINITY;
            #pragma clang loop unroll(full)
            for (short f = 0; f < 2; ++f) {
              mb = max(mb, max(max(sc_v[f][4 * i], sc_v[f][4 * i + 1]), max(sc_v[f][4 * i + 2], sc_v[f][4 * i + 3])));
            }
            mb = max(mb, simd_shuffle_xor(mb, ushort(1)));
            mb = max(mb, simd_shuffle_xor(mb, ushort(8)));
            const bool mb_ok = (mb > -1e30f);
            const float mn = max(max_s[i], mb);
            fac[i] = (max_s[i] == -FLT_MAX || mn == -FLT_MAX) ? 0.0f : fast::exp2(max_s[i] - mn);
            bs[i] = (!mb_ok || mn == -FLT_MAX) ? 0.0f : fast::exp2(mb - mn);
            const float off = mb_ok ? (LOG127 - mb) : -100.0f;
            const int nv_a = (i == 0) ? nvis0[0] : nvis1[0];
            const int nv_b = (i == 0) ? nvis0[1] : nvis1[1];
            const float4 f0 = mb_ok ? float4(
                (0 < nv_a) ? fast::exp2(sc_v[0][4 * i + 0] + off) : 0.0f,
                (1 < nv_a) ? fast::exp2(sc_v[0][4 * i + 1] + off) : 0.0f,
                (2 < nv_a) ? fast::exp2(sc_v[0][4 * i + 2] + off) : 0.0f,
                (3 < nv_a) ? fast::exp2(sc_v[0][4 * i + 3] + off) : 0.0f) : float4(0.0f);
            const float4 f1 = mb_ok ? float4(
                (0 < nv_b) ? fast::exp2(sc_v[1][4 * i + 0] + off) : 0.0f,
                (1 < nv_b) ? fast::exp2(sc_v[1][4 * i + 1] + off) : 0.0f,
                (2 < nv_b) ? fast::exp2(sc_v[1][4 * i + 2] + off) : 0.0f,
                (3 < nv_b) ? fast::exp2(sc_v[1][4 * i + 3] + off) : 0.0f) : float4(0.0f);
            const int4 iq0 = metal::min(int4(metal::rint(f0)), int4(127));
            const int4 iq1 = metal::min(int4(metal::rint(f1)), int4(127));
            #pragma clang loop unroll(full)
            for (short j = 0; j < 4; ++j) {
              pa_ct[0 + 4 * i + j] = int8_t(iq0[j]);
              pa_ct[8 + 4 * i + j] = int8_t(iq1[j]);
            }
            const int4 r4 = iq0 + iq1;
            int rs_i = (r4[0] + r4[1]) + (r4[2] + r4[3]);
            rs_i += simd_shuffle_xor(rs_i, ushort(1));
            rs_i += simd_shuffle_xor(rs_i, ushort(8));
            max_s[i] = mn;
            sum_s[i] = fma(sum_s[i], fac[i], float(rs_i) * bs[i]);
          }
        }

        {
          auto o_ct = pv_op.template get_destination_cooperative_tensor<
              metal::remove_addrspace_t<decltype(pa_ct)>, decltype(v_sl), int32_t>();

          stage_kv_32_18(pref);
          if (has_next) prefetch_kv_32_18(kq_base, b_id_lane, pref);
          pv_op.run(pa_ct, v_sl, o_ct);
          #pragma clang loop unroll(full)
          for (short g = 0; g < OF_CAP_18; ++g) {
            const short sl = (g >> 2) & 1;
            of[g] = fma(of[g], fac[sl], float(o_ct[g]) * bs[sl]);
          }
          if (has_next) simdgroup_barrier(mem_flags::mem_threadgroup);
        }
      }
      if (has_more_chunks) threadgroup_barrier(mem_flags::mem_threadgroup);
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
        k21_s18.sh.merge.blk_tmp[0][i] = blocks[bl_off0 + (long)(ia + i) * bl_s2];
      }
      for (int j = tid; j < nsel_b_load; j += K21_NT) {
        k21_s18.sh.merge.blk_tmp[1][j] = blocks[bl_off1 + (long)(ib + j) * bl_s2];
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

      auto ea = [&](int i) -> int { return i < nsel_a_load ? k21_s18.sh.merge.blk_tmp[0][i] : c0; };
      auto eb = [&](int j) -> int { return j < nsel_b_load ? k21_s18.sh.merge.blk_tmp[1][j] : c1; };

      int la_c = na_max;
      int lb_c = nb_max;
      if constexpr (TOPK_CAP > CAP_R) {
        const int next_a = (ia + CAP_R < LA)
            ? ((ia + CAP_R < nsel0) ? blocks[bl_off0 + (long)(ia + CAP_R) * bl_s2] : c0)
            : 0x7fffffff;
        const int next_b = (ib + CAP_R < LB)
            ? ((ib + CAP_R < nsel1) ? blocks[bl_off1 + (long)(ib + CAP_R) * bl_s2] : c1)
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

      auto lowA = [&](int x) -> int {
        int lo = 0, hi = la_c;
        while (lo < hi) {
          const int m = (lo + hi) >> 1;
          if (ea(m) < x) lo = m + 1; else hi = m;
        }
        return lo;
      };
      auto lowB = [&](int x) -> int {
        int lo = 0, hi = lb_c;
        while (lo < hi) {
          const int m = (lo + hi) >> 1;
          if (eb(m) < x) lo = m + 1; else hi = m;
        }
        return lo;
      };

      constexpr int RUN = (CAP_R + 1 + K21_NT - 1) / K21_NT; // 9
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
      int pre = simd_prefix_exclusive_sum(cnt);
      const int tot = simd_sum(cnt);
      if (lane == 0u) k21_s18.sg_tot[dh] = tot;
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (dh == 1u) pre += k21_s18.sg_tot[0];
      const int dups = k21_s18.sg_tot[0] + k21_s18.sg_tot[1];
      for (int r = 0; r < RUN && j0 + r < lb_c; ++r) {
        k21_s18.sh.merge.dpre[j0 + r] = ushort(pre);
        pre += int((dup >> r) & 1u);
      }
      if (tid == 0) k21_s18.sh.merge.dpre[lb_c] = ushort(dups);
      threadgroup_barrier(mem_flags::mem_threadgroup);

      for (int i = tid; i < la_c; i += K21_NT) {
        const int x = ea(i);
        const int l = lowB(x);
        const bool both = l < lb_c && eb(l) == x;
        const uint n0 = uint(metal::clamp(tok_end0 - x * 4, 0, 4));
        const uint n1 = both ? uint(metal::clamp(tok_end1 - x * 4, 0, 4)) : 0u;
        const int out_u = i + l - int(k21_s18.sh.merge.dpre[l]);
        k21_s18.uni_bid[out_u] = ushort(x);
        k21_s18.uni_n01[out_u] = uchar((n1 << 4) | n0);
      }
      for (int r = 0; r < RUN && j0 + r < lb_c; ++r) {
        if ((dup & (1u << r)) != 0u) continue;
        const int j = j0 + r;
        const int x = eb(j);
        const int l = cached_lowA[r];
        const uint n1 = uint(metal::clamp(tok_end1 - x * 4, 0, 4));
        const int out_u = j - int(k21_s18.sh.merge.dpre[j]) + l;
        k21_s18.uni_bid[out_u] = ushort(x);
        k21_s18.uni_n01[out_u] = uchar(n1 << 4);
      }
      const int U = la_c + lb_c - dups;
      threadgroup_barrier(mem_flags::mem_threadgroup);

      ia += la_c;
      ib += lb_c;

      if (U == 0) {
        if (la_c == 0 && lb_c == 0) break;
        continue;
      }
      run_merged_steps_18(U, (ia < LA || ib < LB));
    }

    const device float* vm_ptr = vm + (size_t)kvh * vm_strides[1] + (size_t)(dh * DH_DIM_18) * vm_strides[2];
    #pragma clang loop unroll(full)
    for (short i = 0; i < 2; ++i) {
      if (i == 1 && !has1) continue;
      const float rr = (sum_s[i] > 0.0f) ? (1.0f / (127.0f * sum_s[i])) : 0.0f;
      const int t_out = (i == 0) ? t0 : t1;
      device T* o_ptr = (device T*)out + ((long)h0 * (long)qL + (long)t_out) * D + dh * DH_DIM_18;
      #pragma clang loop unroll(full)
      for (short ch = 0; ch < 8; ++ch) {
        const int col = ch * 16 + int(fn);
        vec<T, 4> w_out;
        #pragma clang loop unroll(full)
        for (short j = 0; j < 4; ++j) {
          const float vm_c = metal::max(vm_ptr[(size_t)(col + j) * vm_strides[2]], 1e-20f);
          w_out[j] = T(of[ch * 8 + 4 * i + j] * (vm_c * rr));
        }
        *(device vec<T, 4>*)(o_ptr + col) = w_out;
      }
    }
  } else if constexpr (ADAPTIVE_PAIR != 0) {
    auto run_single_query_18 = [&](int q_tok, int comp_tok, int tok_end_tok, int ntail_tok, int nsel_tok, long bl_off_tok, float qs_sc_tok) {
      const int U_tok = (tok_end_tok > 0) ? (nsel_tok + (ntail_tok > 0 ? 1 : 0)) : 0;
      const int nsteps_tok = (U_tok + SB_18 - 1) >> 3;
      load_q_18(q_tok, q_tok, false);

      float of_s[32];
      #pragma clang loop unroll(full)
      for (short i = 0; i < 32; ++i) of_s[i] = 0.0f;
      float max_s_tok = -FLT_MAX;
      float sum_s_tok = 0.0f;

      if (nsteps_tok > 0) {
        int b_id_lane = 0;
        int nvis_lane = 0;
        auto fetch_step_18s = [&](int u0) {
          b_id_lane = 0;
          nvis_lane = 0;
          if (lane < 8u) {
            const int u = u0 + int(lane);
            if (u < nsel_tok) {
              b_id_lane = blocks[bl_off_tok + (long)u * bl_s2];
              nvis_lane = metal::clamp(tok_end_tok - b_id_lane * 4, 0, 4);
            } else if (u < U_tok) {
              b_id_lane = comp_tok;
              nvis_lane = ntail_tok;
            }
          }
        };

        uint4 pref[8];
        fetch_step_18s(0);
        prefetch_kv_32_18(kq_base, b_id_lane, pref);

        for (int step = 0; step < nsteps_tok; ++step) {
          const bool has_next = (step + 1) < nsteps_tok;
          int nvis[2];
          #pragma clang loop unroll(full)
          for (short f = 0; f < 2; ++f) {
            nvis[f] = simd_shuffle(nvis_lane, ushort(4 * f + (fn >> 2)));
          }
          const int cur_bid_lane = b_id_lane;
          if (has_next) fetch_step_18s((step + 1) * SB_18);

          float fac = 1.0f;
          float bs = 0.0f;
          {
            auto s_ct = qk_op.template get_destination_cooperative_tensor<
                decltype(q_sl), decltype(k_sl), int32_t>();

            stage_kv_32_18(pref);
            prefetch_kv_32_18(vq_base, cur_bid_lane, pref);
            qk_op.run(q_sl, k_sl, s_ct);
            simdgroup_barrier(mem_flags::mem_threadgroup);

            {
              threadgroup half* mine = k21_s18.sh.sg[dh].xchg_h + lane * 16;
              *(threadgroup half4*)(mine + 0) = half4(float4(s_ct[0], s_ct[1], s_ct[2], s_ct[3]) * XCHG_SCALE);
              *(threadgroup half4*)(mine + 4) = half4(float4(s_ct[8], s_ct[9], s_ct[10], s_ct[11]) * XCHG_SCALE);
            }
            load_ks_tile_18(cur_bid_lane);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const threadgroup half* peer_h = k21_s18.sh.sg[1 - dh].xchg_h + lane * 16;
            const float4 kv4_0 = *(const threadgroup float4*)(k21_s18.ks_t + int(fn));
            const float4 kv4_1 = *(const threadgroup float4*)(k21_s18.ks_t + 16 + int(fn));
            const float4 sum0_v = float4(s_ct[0], s_ct[1], s_ct[2], s_ct[3]) + float4(*(const threadgroup half4*)(peer_h + 0)) * XCHG_INV;
            const float4 sum1_v = float4(s_ct[8], s_ct[9], s_ct[10], s_ct[11]) + float4(*(const threadgroup half4*)(peer_h + 4)) * XCHG_INV;
            const float4 sc0_b = qs_sc_tok * kv4_0;
            const float4 sc1_b = qs_sc_tok * kv4_1;
            const int nv0 = nvis[0];
            const int nv1 = nvis[1];
            float4 sc0, sc1;
            #pragma clang loop unroll(full)
            for (short j = 0; j < 4; ++j) {
              sc0[j] = (j < nv0) ? (sum0_v[j] * sc0_b[j]) : -INFINITY;
              sc1[j] = (j < nv1) ? (sum1_v[j] * sc1_b[j]) : -INFINITY;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const float4 m4 = max(sc0, sc1);
            float mb = max(max(m4[0], m4[1]), max(m4[2], m4[3]));
            mb = max(mb, simd_shuffle_xor(mb, ushort(1)));
            mb = max(mb, simd_shuffle_xor(mb, ushort(8)));
            const bool mb_ok = (mb > -1e30f);
            const float mn = max(max_s_tok, mb);
            fac = (max_s_tok == -FLT_MAX || mn == -FLT_MAX) ? 0.0f : fast::exp2(max_s_tok - mn);
            bs = (!mb_ok || mn == -FLT_MAX) ? 0.0f : fast::exp2(mb - mn);
            const float off = mb_ok ? (LOG127 - mb) : -100.0f;
            const float4 f0 = mb_ok ? float4(
                (0 < nv0) ? fast::exp2(sc0[0] + off) : 0.0f,
                (1 < nv0) ? fast::exp2(sc0[1] + off) : 0.0f,
                (2 < nv0) ? fast::exp2(sc0[2] + off) : 0.0f,
                (3 < nv0) ? fast::exp2(sc0[3] + off) : 0.0f) : float4(0.0f);
            const float4 f1 = mb_ok ? float4(
                (0 < nv1) ? fast::exp2(sc1[0] + off) : 0.0f,
                (1 < nv1) ? fast::exp2(sc1[1] + off) : 0.0f,
                (2 < nv1) ? fast::exp2(sc1[2] + off) : 0.0f,
                (3 < nv1) ? fast::exp2(sc1[3] + off) : 0.0f) : float4(0.0f);
            const int4 iq0 = metal::min(int4(metal::rint(f0)), int4(127));
            const int4 iq1 = metal::min(int4(metal::rint(f1)), int4(127));
            #pragma clang loop unroll(full)
            for (short j = 0; j < 4; ++j) {
              pa_ct[0 + j] = int8_t(iq0[j]);
              pa_ct[4 + j] = int8_t(0);
              pa_ct[8 + j] = int8_t(iq1[j]);
              pa_ct[12 + j] = int8_t(0);
            }
            const int4 r4 = iq0 + iq1;
            int rs_i = (r4[0] + r4[1]) + (r4[2] + r4[3]);
            rs_i += simd_shuffle_xor(rs_i, ushort(1));
            rs_i += simd_shuffle_xor(rs_i, ushort(8));
            max_s_tok = mn;
            sum_s_tok = fma(sum_s_tok, fac, float(rs_i) * bs);
          }

          {
            auto o_ct = pv_op.template get_destination_cooperative_tensor<
                metal::remove_addrspace_t<decltype(pa_ct)>, decltype(v_sl), int32_t>();

            stage_kv_32_18(pref);
            if (has_next) prefetch_kv_32_18(kq_base, b_id_lane, pref);
            pv_op.run(pa_ct, v_sl, o_ct);
            #pragma clang loop unroll(full)
            for (short ch = 0; ch < 8; ++ch) {
              #pragma clang loop unroll(full)
              for (short j = 0; j < 4; ++j) {
                of_s[ch * 4 + j] = fma(of_s[ch * 4 + j], fac, float(o_ct[ch * 8 + j]) * bs);
              }
            }
            if (has_next) simdgroup_barrier(mem_flags::mem_threadgroup);
          }
        }
      }

      const float rr = (sum_s_tok > 0.0f) ? (1.0f / (127.0f * sum_s_tok)) : 0.0f;
      const device float* vm_ptr = vm + (size_t)kvh * vm_strides[1] + (size_t)(dh * DH_DIM_18) * vm_strides[2];
      device T* o_ptr = (device T*)out + ((long)h0 * (long)qL + (long)q_tok) * D + dh * DH_DIM_18;
      #pragma clang loop unroll(full)
      for (short ch = 0; ch < 8; ++ch) {
        const int col = ch * 16 + int(fn);
        vec<T, 4> w_out;
        #pragma clang loop unroll(full)
        for (short j = 0; j < 4; ++j) {
          const float vm_c = metal::max(vm_ptr[(size_t)(col + j) * vm_strides[2]], 1e-20f);
          w_out[j] = T(of_s[ch * 4 + j] * (vm_c * rr));
        }
        *(device vec<T, 4>*)(o_ptr + col) = w_out;
      }
    };

    run_single_query_18(t0, c0, tok_end0, ntail0, nsel0, bl_off0, qs0_sc);
    if (has1) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
      run_single_query_18(t1, c1, tok_end1, ntail1, nsel1, bl_off1, qs1_sc);
    }
  }
} else if constexpr (K21_MODE != 2) {
  // 2-SG register-direct 16x32x32 MPP adaptive/paired kernel (<= 8 KB SMEM, 0 B KV SMEM, 0 B meta SMEM).
  // K21_MODE == 0: 6,168 B SMEM <= 8 KB (1-bar scaled fp16 xchg, char4 loads).
  // K21_MODE == 4: 6,168 B SMEM <= 8 KB (1-bar scaled fp16 xchg, uint4 + 4x4 xor-shuffle loads).
  // K21_MODE == 5: 6,168 B SMEM <= 8 KB (1-bar bfloat16 xchg, char4 loads).
  // K21_MODE == 1: 10,256 B SMEM (double-buf int32 xchg, 1 barrier/step).
  // K21_MODE == 3: legacy 6,168 B SMEM (single-buf int32 xchg, 2 barriers/step).
  // K21_MODE == 6: 6,296 B SMEM <= 8 KB (ks_t[32] SMEM + half4 xchg_h + branchless fast::exp2(float4)).
  // K21_MODE == 7: 2-SG (DH_DIM=128, OF_CAP=64), 6,752 B SMEM <= 8 KB, 4 KB kv[2][32*64] coalesced uint4 SMEM stage (handled above).
  // K21_MODE == 8: 2-SG (DH_DIM=128, OF_CAP=64), 6,424 B SMEM, block-packed KV (BLK_KV) + half4 xchg_h + fast::exp2(float4).
  // K21_MODE == 9: 4-SG (DH_DIM=64, OF_CAP=32), 10,520 B SMEM, block-packed KV (BLK_KV) + half4 xchg_h + fast::exp2(float4).
  // K21_MODE == 11: 4-SG (DH_DIM=64, OF_CAP=32), 12,584 B SMEM, CAP_R=514 single-pass merge (KB<=512) + BLK_KV + half4 xchg_h + fast::exp2(float4).
  // K21_MODE == 12: 4-SG (DH_DIM=64, OF_CAP=32), 12,584 B SMEM, O(1) 2-bit SMEM bitmap union merge (TOPK_CAP<=512, n_blk_k<=8192) + BLK_KV + half4 xchg_h + fast::exp2(float4).
  // K21_MODE == 13: 4-SG (DH_DIM=64, OF_CAP=32), 7,324 B <= 8 KB SMEM (4 TGs/core), single-buffered xchg_h + ks_t, CAP_R=513 (n_blk_k<=65535) + BLK_KV + fast::exp2(float4).
  // K21_MODE == 14: M13 (<= 8 KB SMEM, 4 TGs/core, CAP_R=513) + BLK_KV + USE_PIPE (KV prefetch pipelining).
  // K21_MODE == 15: M11 (12,584 B SMEM, CAP_R=514 single-pass merge) + BLK_KV + USE_PIPE (KV prefetch pipelining).
  // K21_MODE == 16: 4-SG (DH_DIM=64, OF_CAP=32), 12,592 B <= 16 KB SMEM, SB=16 (64 KV tok/step) + BLK_KV + USE_PIPE + fast::exp2(float4).
  // K21_MODE == 19: 4-SG (DH_DIM=64, OF_CAP=32), 12,584 B <= 16 KB SMEM, 16x32x32 + direct uint BLK_KV_VEC pack + USE_PIPE + 2-lane find_nsel + K21_MIRROR (0-ULP vs M11).
  // K21_MODE == 20: 2-SG (DH_DIM=128, OF_CAP=64), 7,460 B <= 8 KB SMEM (4 TGs/core), 16x32x32 + BLK_KV_VEC + USE_PIPE + CAP_R=514 + sym xchg_h + K21_MIRROR.
  constexpr bool K21_USE_19A = false;
  constexpr bool USE_USHORT_MERGE = (K21_USE_S13 || K21_USE_S19);
  constexpr bool USE_SYM_XCHG = (K21_MODE == 20);
  constexpr int CAP_R = K21_USE_S13 ? 513 : ((K21_USE_S11 || K21_USE_S16 || K21_USE_S19) ? 514 : 256);
  constexpr int K_SUB = K21_USE_19A ? 64 : 32;
  constexpr int K21_NSG = (K21_MODE == 9 || K21_USE_S11 || K21_USE_S13 || K21_USE_S16) ? 4 : 2;
  constexpr int K21_NT = K21_NSG * 32;
  constexpr int DH_DIM_P = (K21_NSG == 4) ? 64 : 128;
  constexpr int N_CH = DH_DIM_P / 32;
  constexpr int OF_CAP = (K21_NSG == 4) ? 32 : 64;
  constexpr bool USE_DB = (K21_MODE == 1);
  constexpr bool USE_BF_DB = (K21_MODE == 5);
  constexpr bool USE_HALF_DB = (K21_MODE == 0 || K21_MODE == 4 || K21_MODE >= 6);
  constexpr bool USE_FAST_SM = (K21_MODE >= 6);
  constexpr bool USE_PIPE = (K21_MODE == 14 || K21_MODE == 15 || K21_USE_S16 || K21_MODE == 19 || K21_USE_S19);
  constexpr bool USE_BLK_KV = (K21_MODE == 8 || K21_MODE == 9 || K21_USE_S11 || K21_USE_S13 || K21_USE_S16 || K21_USE_S19);
  constexpr bool USE_BLK_KV_VEC = (USE_BLK_KV && (BLK_KV_VEC != 0));
  constexpr bool USE_UINT4_PAIRED = (K21_MODE == 4);
  constexpr bool USE_UINT4_SINGLE = (K21_MODE == 0 || K21_MODE == 4);
  threadgroup int* blk_tmp0 = USE_DB ? k21_s2.merge.blk_tmp[0]
      : (K21_USE_S16 ? k21_s16.merge.blk_tmp[0]
          : (K21_USE_S11 ? k21_s11.merge.blk_tmp[0] : ((K21_NSG == 4) ? k21_s4.merge.blk_tmp[0] : k21_s1.merge.blk_tmp[0])));
  threadgroup int* blk_tmp1 = USE_DB ? k21_s2.merge.blk_tmp[1]
      : (K21_USE_S16 ? k21_s16.merge.blk_tmp[1]
          : (K21_USE_S11 ? k21_s11.merge.blk_tmp[1] : ((K21_NSG == 4) ? k21_s4.merge.blk_tmp[1] : k21_s1.merge.blk_tmp[1])));
  threadgroup ushort* blk_tmp_u0 = K21_USE_S19 ? k21_s19.merge.blk_tmp[0] : k21_s13.merge.blk_tmp[0];
  threadgroup ushort* blk_tmp_u1 = K21_USE_S19 ? k21_s19.merge.blk_tmp[1] : k21_s13.merge.blk_tmp[1];
  threadgroup ushort* uni_bid_u = K21_USE_S19 ? k21_s19.uni_bid : k21_s13.uni_bid;
  threadgroup uchar* uni_n01_u = K21_USE_S19 ? k21_s19.uni_n01 : k21_s13.uni_n01;
  threadgroup ushort* dpre_r = USE_DB ? k21_s2.merge.dpre
      : (K21_USE_S19 ? k21_s19.merge.dpre
          : (K21_USE_S16 ? k21_s16.merge.dpre
              : (K21_USE_S13 ? k21_s13.merge.dpre
                  : (K21_USE_S11 ? k21_s11.merge.dpre : ((K21_NSG == 4) ? k21_s4.merge.dpre : k21_s1.merge.dpre)))));
  threadgroup uint* uni_r = USE_DB ? k21_s2.uni
      : (K21_USE_S16 ? k21_s16.uni
          : (K21_USE_S11 ? k21_s11.uni : ((K21_NSG == 4) ? k21_s4.uni : k21_s1.uni)));
  threadgroup int* sg_tot_r = USE_DB ? k21_s2.sg_tot
      : (K21_USE_S19 ? k21_s19.sg_tot
          : (K21_USE_S16 ? k21_s16.sg_tot
              : (K21_USE_S13 ? k21_s13.sg_tot
                  : (K21_USE_S11 ? k21_s11.sg_tot : ((K21_NSG == 4) ? k21_s4.sg_tot : k21_s1.sg_tot)))));
  threadgroup float (*ks_t_r)[32] = K21_USE_S19 ? k21_s19.ks_t
      : (K21_USE_S16 ? k21_s16.ks_t
          : (K21_USE_S13 ? &k21_s13.ks_t
              : (K21_USE_S11 ? k21_s11.ks_t : ((K21_NSG == 4) ? k21_s4.ks_t : k21_s1.ks_t))));
  threadgroup half (*xchg_h_r)[2][32 * 16] = K21_USE_S19 ? k21_s19.xchg_h : k21_s1.xchg_h;
  threadgroup half (*xchg4_h_r)[4][32 * 16] = K21_USE_S16 ? k21_s16.xchg_h
      : (K21_USE_S13 ? &k21_s13.xchg_h
          : (K21_USE_S11 ? k21_s11.xchg_h : k21_s4.xchg_h));
  threadgroup int8_t* q_stage = (threadgroup int8_t*)k21_sm_raw;
  threadgroup int32_t (*xchg_s_db)[2][32 * 8] = (threadgroup int32_t (*)[2][32 * 8])k21_sm_raw;

  bool use_paired = true;
  if constexpr (ADAPTIVE_PAIR != 0) {
    use_paired = should_pair_k21(K21_NT, K21_NSG, sg_tot_r);
  }

  constexpr auto qk_desc = mpp::tensor_ops::matmul2d_descriptor(
      16, 32, K_SUB, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
  constexpr auto qk_acc_desc = mpp::tensor_ops::matmul2d_descriptor(
      16, 32, K_SUB, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
  mpp::tensor_ops::matmul2d<qk_desc, metal::execution_simdgroup> qk_op;
  mpp::tensor_ops::matmul2d<qk_acc_desc, metal::execution_simdgroup> qk_op_acc;
  constexpr int Q_STAGE_SG_BYTES = 16 * K_SUB;
  tensor<threadgroup int8_t, extents<int, K_SUB, 16>, tensor_inline> Qt(
      q_stage + dh * Q_STAGE_SG_BYTES, extents<int, K_SUB, 16>(), array<int, 2>({1, K_SUB}));
  auto q_sl = Qt.template slice<K_SUB, 16>(0, 0);
  auto qa_ct0 = qk_op.template get_left_input_cooperative_tensor<int8_t, int8_t, int32_t>();
  auto qa_ct1 = qk_op.template get_left_input_cooperative_tensor<int8_t, int8_t, int32_t>();
  auto qa_ct2 = qk_op.template get_left_input_cooperative_tensor<int8_t, int8_t, int32_t>();
  auto qa_ct3 = qk_op.template get_left_input_cooperative_tensor<int8_t, int8_t, int32_t>();
  auto kb_ct = qk_op.template get_right_input_cooperative_tensor<int8_t, int8_t, int32_t>();

  constexpr int PV_N = K21_USE_19A ? 64 : 32;
  constexpr auto pv_desc = mpp::tensor_ops::matmul2d_descriptor(
      16, PV_N, PV_K, false, false, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
  constexpr auto pv_acc_desc = mpp::tensor_ops::matmul2d_descriptor(
      16, PV_N, PV_K, false, false, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
  mpp::tensor_ops::matmul2d<pv_desc, metal::execution_simdgroup> pv_op;
  mpp::tensor_ops::matmul2d<pv_acc_desc, metal::execution_simdgroup> pv_op_acc;
  auto pa_ct = pv_op.template get_left_input_cooperative_tensor<int8_t, int8_t, int32_t>();
  auto pa_ct1 = pv_op.template get_left_input_cooperative_tensor<int8_t, int8_t, int32_t>();
  auto vb_ct = pv_op.template get_right_input_cooperative_tensor<int8_t, int8_t, int32_t>();

  float of[OF_CAP];

  const int n_blk_k = (kL + 3) >> 2;
  const int h_blk_stride = (params[6] > 0) ? params[6] : n_blk_k;
  const int L_pad_k = USE_BLK_KV ? (n_blk_k * 4) : kL;
  const size_t kq_head_base = (size_t)kvh * (size_t)kL * 256ul + (size_t)(dh * DH_DIM_P);
  const size_t kq_blk_base_off = (size_t)kvh * (size_t)h_blk_stride * 1024ul
      + (size_t)(dh * DH_DIM_P * 4)
      + (size_t)((fm & 3) * 32 + (USE_BLK_KV_VEC ? (fn * 2) : fn));
  const size_t ks_head_base = USE_BLK_KV ? ((size_t)kvh * (size_t)h_blk_stride * 4ul) : ((size_t)kvh * (size_t)kL);
  const device int8_t* kq_base_p = USE_BLK_KV ? (k_q + kq_blk_base_off) : (k_q + kq_head_base + (size_t)(USE_UINT4_PAIRED ? (fn * 4) : fn));
  const device int8_t* vq_base_p = USE_BLK_KV ? (v_q + kq_blk_base_off) : (v_q + kq_head_base + (size_t)(USE_UINT4_PAIRED ? (fn * 4) : fn));
  const device int8_t* kq_base_s = USE_BLK_KV ? (k_q + kq_blk_base_off) : (k_q + kq_head_base + (size_t)(USE_UINT4_SINGLE ? (fn * 4) : fn));
  const device int8_t* vq_base_s = USE_BLK_KV ? (v_q + kq_blk_base_off) : (v_q + kq_head_base + (size_t)(USE_UINT4_SINGLE ? (fn * 4) : fn));
  const device float* ks_base = k_s + ks_head_base;
  const uint s_b0 = lane & 1u;
  const uint s_b3 = (lane >> 3) & 1u;

  auto transpose_4x4 = [&](uint4 w, thread uint& o0, thread uint& o1, thread uint& o2, thread uint& o3) {
    uint x0 = s_b0 ? w[0] : w[1];
    uint x1 = s_b0 ? w[2] : w[3];
    x0 = simd_shuffle_xor(x0, ushort(1));
    x1 = simd_shuffle_xor(x1, ushort(1));
    const uint t0 = s_b0 ? x0 : w[0];
    const uint t1 = s_b0 ? w[1] : x0;
    const uint t2 = s_b0 ? x1 : w[2];
    const uint t3 = s_b0 ? w[3] : x1;
    uint y0 = s_b3 ? t0 : t2;
    uint y1 = s_b3 ? t1 : t3;
    y0 = simd_shuffle_xor(y0, ushort(8));
    y1 = simd_shuffle_xor(y1, ushort(8));
    o0 = s_b3 ? y0 : t0;
    o1 = s_b3 ? y1 : t1;
    o2 = s_b3 ? t2 : y0;
    o3 = s_b3 ? t3 : y1;
  };

  auto prefetch_kv_dir = [&](const device int8_t* base, const thread uint kr[4], short ch, thread char4 dst[8]) {
    #pragma clang loop unroll(full)
    for (short r = 0; r < 4; ++r) {
      const device int8_t* p = USE_BLK_KV
          ? (base + (size_t)kr[r] * 1024ul + (size_t)(ch * 128))
          : (base + (size_t)kr[r] * 256ul + (size_t)(ch * 32));
      if constexpr (USE_BLK_KV_VEC) {
        const uint2 u2 = *(const device uint2*)(p);
        dst[r * 2 + 0] = as_type<char4>(u2.x);
        dst[r * 2 + 1] = as_type<char4>(u2.y);
      } else {
        dst[r * 2 + 0] = *(const device char4*)(p);
        dst[r * 2 + 1] = *(const device char4*)(p + 16);
      }
    }
  };
  auto pack_k_dir = [&](const thread char4 src[8]) {
    if constexpr (!K21_USE_19A) {
      if constexpr (USE_BLK_KV_VEC) {
        #pragma clang loop unroll(full)
        for (short r = 0; r < 4; ++r) {
          *(thread uint*)&kb_ct[0 + r * 4] = as_type<uint>(src[r * 2 + 0]);
          *(thread uint*)&kb_ct[16 + r * 4] = as_type<uint>(src[r * 2 + 1]);
        }
      } else {
        #pragma clang loop unroll(full)
        for (short r = 0; r < 4; ++r) {
          const char4 v0 = src[r * 2 + 0];
          const char4 v1 = src[r * 2 + 1];
          kb_ct[0 + r * 4 + 0] = v0[0]; kb_ct[0 + r * 4 + 1] = v0[1];
          kb_ct[0 + r * 4 + 2] = v0[2]; kb_ct[0 + r * 4 + 3] = v0[3];
          kb_ct[16 + r * 4 + 0] = v1[0]; kb_ct[16 + r * 4 + 1] = v1[1];
          kb_ct[16 + r * 4 + 2] = v1[2]; kb_ct[16 + r * 4 + 3] = v1[3];
        }
      }
    }
  };
  auto pack_v_dir = [&](const thread char4 src[8]) {
    if constexpr (!K21_USE_19A) {
      if constexpr (USE_BLK_KV_VEC) {
        #pragma clang loop unroll(full)
        for (short r = 0; r < 4; ++r) {
          const int r_base = (r >> 1) * 16 + (r & 1) * 4;
          *(thread uint*)&vb_ct[r_base + 0] = as_type<uint>(src[r * 2 + 0]);
          *(thread uint*)&vb_ct[r_base + 8] = as_type<uint>(src[r * 2 + 1]);
        }
      } else {
        #pragma clang loop unroll(full)
        for (short r = 0; r < 4; ++r) {
          const int r_base = (r >> 1) * 16 + (r & 1) * 4;
          const char4 v0 = src[r * 2 + 0];
          const char4 v1 = src[r * 2 + 1];
          vb_ct[r_base + 0] = v0[0]; vb_ct[r_base + 1] = v0[1];
          vb_ct[r_base + 2] = v0[2]; vb_ct[r_base + 3] = v0[3];
          vb_ct[r_base + 8] = v1[0]; vb_ct[r_base + 9] = v1[1];
          vb_ct[r_base + 10] = v1[2]; vb_ct[r_base + 11] = v1[3];
        }
      }
    }
  };
  auto pack_k_dir_64 = [&](const thread char4 src[8], short ch_k) {
    if constexpr (K21_USE_19A) {
      const short k_off = ch_k * 32;
      #pragma clang loop unroll(full)
      for (short r = 0; r < 4; ++r) {
        *(thread uint*)&kb_ct[k_off + 0 + r * 4] = as_type<uint>(src[r * 2 + 0]);
        *(thread uint*)&kb_ct[k_off + 16 + r * 4] = as_type<uint>(src[r * 2 + 1]);
      }
    }
  };
  auto pack_v_dir_64 = [&](const thread char4 src[8], short ch_v) {
    if constexpr (K21_USE_19A) {
      #pragma clang loop unroll(full)
      for (ushort g = 0; g < 16; ++g) {
        const auto ids = vb_ct.get_multidimensional_index(ushort(g * 4));
        const short nt = short(ids[0]) >> 4;
        if ((nt >> 1) == ch_v) {
          const short kr = short(ids[1]) >> 3;
          *(thread uint*)&vb_ct[g * 4] = as_type<uint>(src[kr * 2 + (nt & 1)]);
        }
      }
    }
  };
  auto load_k_dir = [&](const device int8_t* base, const thread uint kr[4], short ch_k) {
    char4 tmp[8];
    prefetch_kv_dir(base, kr, ch_k, tmp);
    pack_k_dir(tmp);
  };
  auto load_v_dir = [&](const device int8_t* base, const thread uint kr[4], short ch_v) {
    char4 tmp[8];
    prefetch_kv_dir(base, kr, ch_v, tmp);
    pack_v_dir(tmp);
  };

  if (use_paired) {
  if constexpr (K_SUB == 64) {
    const int qr = int(lane >> 2);
    const int chunk = int(lane & 3) * 16;
    #pragma clang loop unroll(full)
    for (int q_grp = 0; q_grp < 2; ++q_grp) {
      const int row = q_grp * 8 + qr;
      uint4 qv = uint4(0);
      if (row < 8 || has1) {
        const int hq_r = kvh * 8 + (row & 7);
        const int q_tok = (row < 8) ? t0 : t1;
        const size_t qoff = ((size_t)hq_r * (size_t)qL + (size_t)q_tok) * 256ul + (size_t)(dh * DH_DIM_P + chunk);
        qv = *(const device uint4*)(q_q + qoff);
      }
      *(threadgroup uint4*)(q_stage + dh * Q_STAGE_SG_BYTES + row * 64 + chunk) = qv;
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    qa_ct0.load(q_sl);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  } else {
    const int qr = int(lane >> 1);
    const int chunk = int(lane & 1) * 16;
    const int hq_r = kvh * 8 + (qr & 7);
    const int q_tok = (qr < 8) ? t0 : t1;
    #pragma clang loop unroll(full)
    for (int ch_q = 0; ch_q < N_CH; ++ch_q) {
      uint4 qv = uint4(0);
      if (qr < 8 || has1) {
        const size_t qoff = ((size_t)hq_r * (size_t)qL + (size_t)q_tok) * 256ul + (size_t)(dh * DH_DIM_P + ch_q * K_SUB + chunk);
        qv = *(const device uint4*)(q_q + qoff);
      }
      *(threadgroup uint4*)(q_stage + dh * 512 + qr * K_SUB + chunk) = qv;
      simdgroup_barrier(mem_flags::mem_threadgroup);
      if (ch_q == 0) qa_ct0.load(q_sl);
      else if (ch_q == 1) qa_ct1.load(q_sl);
      else if (ch_q == 2) qa_ct2.load(q_sl);
      else qa_ct3.load(q_sl);
      simdgroup_barrier(mem_flags::mem_threadgroup);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  #pragma clang loop unroll(full)
  for (short i = 0; i < OF_CAP; ++i) of[i] = 0.0f;
  float max_s[2] = {-FLT_MAX, -FLT_MAX};
  float sum_s[2] = {0.0f, 0.0f};

  auto run_merged_steps = [&](int U, bool has_more_chunks) {
    if constexpr (K21_MODE == 16) {
      constexpr int SB_16 = 16;
      constexpr float XCHG_SCALE = 1.0f / 64.0f;
      constexpr float XCHG_INV = 64.0f;
      const int nsteps = (U + SB_16 - 1) >> 4;
      if (nsteps == 0) return;

      int b_id_lane = 0, n0_lane = 0, n1_lane = 0;
      auto fetch_step_16 = [&](int u0) {
        b_id_lane = 0; n0_lane = 0; n1_lane = 0;
        if (lane < 16u) {
          const int u = u0 + int(lane);
          if (u < U) {
            const uint e = uni_r[u];
            b_id_lane = int(e & 0xFFFFFFu);
            n0_lane = int((e >> 24) & 7u);
            n1_lane = int((e >> 27) & 7u);
          }
        }
      };
      auto compute_krow_h = [&](thread uint dst[4], int lane_off) {
        #pragma clang loop unroll(full)
        for (short r = 0; r < 4; ++r) {
          const int bid = simd_shuffle(b_id_lane, ushort(lane_off + ((fm + 8 * r) >> 2)));
          dst[r] = (n_blk_k > 0) ? uint(metal::clamp(bid, 0, n_blk_k - 1)) : 0u;
        }
      };

      uint krow0[4], krow1[4], krow0_next[4], krow1_next[4];
      char4 kv_pref[8];
      fetch_step_16(0);
      compute_krow_h(krow0_next, 0);
      if (8 < U) compute_krow_h(krow1_next, 8);
      prefetch_kv_dir(kq_base_p, krow0_next, 0, kv_pref);

      for (int step = 0; step < nsteps; ++step) {
        const int u0 = step * SB_16;
        const bool has_h1 = (u0 + 8) < U;
        const bool has_next = (step + 1) < nsteps;
        #pragma clang loop unroll(full)
        for (short r = 0; r < 4; ++r) {
          krow0[r] = krow0_next[r];
          krow1[r] = krow1_next[r];
        }
        int nvis0_0[2], nvis1_0[2], nvis0_1[2], nvis1_1[2];
        #pragma clang loop unroll(full)
        for (short f = 0; f < 2; ++f) {
          const ushort src0 = ushort(4 * f + (fn >> 2));
          nvis0_0[f] = simd_shuffle(n0_lane, src0);
          nvis1_0[f] = has1 ? simd_shuffle(n1_lane, src0) : 0;
          if (has_h1) {
            const ushort src1 = ushort(8 + 4 * f + (fn >> 2));
            nvis0_1[f] = simd_shuffle(n0_lane, src1);
            nvis1_1[f] = has1 ? simd_shuffle(n1_lane, src1) : 0;
          } else {
            nvis0_1[f] = 0;
            nvis1_1[f] = 0;
          }
        }
        const int cur_bid_lane = b_id_lane;
        if (has_next) {
          fetch_step_16((step + 1) * SB_16);
          compute_krow_h(krow0_next, 0);
          if ((u0 + SB_16 + 8) < U) compute_krow_h(krow1_next, 8);
        }

        auto s_ct0 = qk_op.template get_destination_cooperative_tensor<
            metal::remove_addrspace_t<decltype(qa_ct0)>, metal::remove_addrspace_t<decltype(kb_ct)>, int32_t>();
        auto s_ct1 = qk_op.template get_destination_cooperative_tensor<
            metal::remove_addrspace_t<decltype(qa_ct0)>, metal::remove_addrspace_t<decltype(kb_ct)>, int32_t>();

        pack_k_dir(kv_pref);
        prefetch_kv_dir(kq_base_p, krow0, 1, kv_pref);
        qk_op.run(qa_ct0, kb_ct, s_ct0);

        pack_k_dir(kv_pref);
        if (has_h1) {
          prefetch_kv_dir(kq_base_p, krow1, 0, kv_pref);
        } else {
          prefetch_kv_dir(vq_base_p, krow0, 0, kv_pref);
        }
        qk_op_acc.run(qa_ct1, kb_ct, s_ct0);

        if (has_h1) {
          pack_k_dir(kv_pref);
          prefetch_kv_dir(kq_base_p, krow1, 1, kv_pref);
          qk_op.run(qa_ct0, kb_ct, s_ct1);

          pack_k_dir(kv_pref);
          prefetch_kv_dir(vq_base_p, krow0, 0, kv_pref);
          qk_op_acc.run(qa_ct1, kb_ct, s_ct1);
        }

        if (step > 0) threadgroup_barrier(mem_flags::mem_threadgroup);
        {
          threadgroup half* mine0 = xchg4_h_r[0][dh] + lane * 16;
          #pragma clang loop unroll(full)
          for (short i = 0; i < 16; i += 4) {
            *(threadgroup half4*)(mine0 + i) = half4(float4(s_ct0[i], s_ct0[i + 1], s_ct0[i + 2], s_ct0[i + 3]) * XCHG_SCALE);
          }
          if (has_h1) {
            threadgroup half* mine1 = xchg4_h_r[1][dh] + lane * 16;
            #pragma clang loop unroll(full)
            for (short i = 0; i < 16; i += 4) {
              *(threadgroup half4*)(mine1 + i) = half4(float4(s_ct1[i], s_ct1[i + 1], s_ct1[i + 2], s_ct1[i + 3]) * XCHG_SCALE);
            }
          }
        }
        if (dh == 0u && lane < 16u) {
          const int u = u0 + int(lane);
          float4 kv4 = float4(0.0f);
          if (u < U) {
            const int pos4 = cur_bid_lane * 4;
            if (pos4 + 3 < L_pad_k && ((reinterpret_cast<ulong>(ks_base + pos4) & 15ul) == 0ul)) {
              kv4 = *(const device float4*)(ks_base + pos4);
            } else {
              for (int jj = 0; jj < 4; ++jj) {
                if (pos4 + jj < kL) kv4[jj] = ks_base[pos4 + jj];
              }
            }
          }
          *(threadgroup float4*)(ks_t_r[int(lane >> 3)] + int(lane & 7u) * 4) = kv4;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        vec<float, 8> sc_v0[2], sc_v1[2];
        {
          const threadgroup half* p0_0 = xchg4_h_r[0][(dh + 1) & 3] + lane * 16;
          const threadgroup half* p1_0 = xchg4_h_r[0][(dh + 2) & 3] + lane * 16;
          const threadgroup half* p2_0 = xchg4_h_r[0][(dh + 3) & 3] + lane * 16;
          #pragma clang loop unroll(full)
          for (short f = 0; f < 2; ++f) {
            const int nv0 = nvis0_0[f];
            const int nv1 = nvis1_0[f];
            const float4 kv_v4 = *(const threadgroup float4*)(ks_t_r[0] + 16 * f + int(fn));
            const float4 ph0 = (float4(*(const threadgroup half4*)(p0_0 + 8 * f))
                + float4(*(const threadgroup half4*)(p1_0 + 8 * f))
                + float4(*(const threadgroup half4*)(p2_0 + 8 * f))) * XCHG_INV;
            const float4 ph1 = (float4(*(const threadgroup half4*)(p0_0 + 8 * f + 4))
                + float4(*(const threadgroup half4*)(p1_0 + 8 * f + 4))
                + float4(*(const threadgroup half4*)(p2_0 + 8 * f + 4))) * XCHG_INV;
            const float4 sc0_base = qs0_sc * kv_v4;
            const float4 sc1_base = qs1_sc * kv_v4;
            #pragma clang loop unroll(full)
            for (short j = 0; j < 4; ++j) {
              const float sum0 = float(s_ct0[8 * f + j]) + ph0[j];
              const float sum1 = float(s_ct0[8 * f + 4 + j]) + ph1[j];
              sc_v0[f][j] = (j < nv0) ? (sum0 * sc0_base[j]) : -INFINITY;
              sc_v0[f][4 + j] = (j < nv1) ? (sum1 * sc1_base[j]) : -INFINITY;
            }
          }
        }
        if (has_h1) {
          const threadgroup half* p0_1 = xchg4_h_r[1][(dh + 1) & 3] + lane * 16;
          const threadgroup half* p1_1 = xchg4_h_r[1][(dh + 2) & 3] + lane * 16;
          const threadgroup half* p2_1 = xchg4_h_r[1][(dh + 3) & 3] + lane * 16;
          #pragma clang loop unroll(full)
          for (short f = 0; f < 2; ++f) {
            const int nv0 = nvis0_1[f];
            const int nv1 = nvis1_1[f];
            const float4 kv_v4 = *(const threadgroup float4*)(ks_t_r[1] + 16 * f + int(fn));
            const float4 ph0 = (float4(*(const threadgroup half4*)(p0_1 + 8 * f))
                + float4(*(const threadgroup half4*)(p1_1 + 8 * f))
                + float4(*(const threadgroup half4*)(p2_1 + 8 * f))) * XCHG_INV;
            const float4 ph1 = (float4(*(const threadgroup half4*)(p0_1 + 8 * f + 4))
                + float4(*(const threadgroup half4*)(p1_1 + 8 * f + 4))
                + float4(*(const threadgroup half4*)(p2_1 + 8 * f + 4))) * XCHG_INV;
            const float4 sc0_base = qs0_sc * kv_v4;
            const float4 sc1_base = qs1_sc * kv_v4;
            #pragma clang loop unroll(full)
            for (short j = 0; j < 4; ++j) {
              const float sum0 = float(s_ct1[8 * f + j]) + ph0[j];
              const float sum1 = float(s_ct1[8 * f + 4 + j]) + ph1[j];
              sc_v1[f][j] = (j < nv0) ? (sum0 * sc0_base[j]) : -INFINITY;
              sc_v1[f][4 + j] = (j < nv1) ? (sum1 * sc1_base[j]) : -INFINITY;
            }
          }
        }

        float fac[2] = {1.0f, 1.0f};
        float bs[2] = {0.0f, 0.0f};
        #pragma clang loop unroll(full)
        for (short i = 0; i < 2; ++i) {
          float mb = -INFINITY;
          #pragma clang loop unroll(full)
          for (short f = 0; f < 2; ++f) {
            mb = max(mb, max(max(sc_v0[f][4 * i], sc_v0[f][4 * i + 1]), max(sc_v0[f][4 * i + 2], sc_v0[f][4 * i + 3])));
            if (has_h1) {
              mb = max(mb, max(max(sc_v1[f][4 * i], sc_v1[f][4 * i + 1]), max(sc_v1[f][4 * i + 2], sc_v1[f][4 * i + 3])));
            }
          }
          mb = max(mb, simd_shuffle_xor(mb, ushort(1)));
          mb = max(mb, simd_shuffle_xor(mb, ushort(8)));
          const bool mb_ok = (mb > -1e30f);
          const float mn = max(max_s[i], mb);
          fac[i] = (max_s[i] == -FLT_MAX || mn == -FLT_MAX) ? 0.0f : fast::exp2(max_s[i] - mn);
          bs[i] = (!mb_ok || mn == -FLT_MAX) ? 0.0f : fast::exp2(mb - mn);
          const float off = mb_ok ? (LOG127 - mb) : -100.0f;

          const int nv0_0 = nvis0_0[0], nv0_1 = nvis0_0[1];
          const int nv1_0 = nvis1_0[0], nv1_1 = nvis1_0[1];
          const int nv_0a = (i == 0) ? nv0_0 : nv1_0;
          const int nv_0b = (i == 0) ? nv0_1 : nv1_1;
          const float4 f0a = mb_ok ? float4(
              (0 < nv_0a) ? fast::exp2(sc_v0[0][4 * i + 0] + off) : 0.0f,
              (1 < nv_0a) ? fast::exp2(sc_v0[0][4 * i + 1] + off) : 0.0f,
              (2 < nv_0a) ? fast::exp2(sc_v0[0][4 * i + 2] + off) : 0.0f,
              (3 < nv_0a) ? fast::exp2(sc_v0[0][4 * i + 3] + off) : 0.0f) : float4(0.0f);
          const float4 f0b = mb_ok ? float4(
              (0 < nv_0b) ? fast::exp2(sc_v0[1][4 * i + 0] + off) : 0.0f,
              (1 < nv_0b) ? fast::exp2(sc_v0[1][4 * i + 1] + off) : 0.0f,
              (2 < nv_0b) ? fast::exp2(sc_v0[1][4 * i + 2] + off) : 0.0f,
              (3 < nv_0b) ? fast::exp2(sc_v0[1][4 * i + 3] + off) : 0.0f) : float4(0.0f);
          const int4 iq0a = metal::min(int4(metal::rint(f0a)), int4(127));
          const int4 iq0b = metal::min(int4(metal::rint(f0b)), int4(127));
          #pragma clang loop unroll(full)
          for (short j = 0; j < 4; ++j) {
            pa_ct[0 + 4 * i + j] = int8_t(iq0a[j]);
            pa_ct[8 + 4 * i + j] = int8_t(iq0b[j]);
          }
          int4 r4 = iq0a + iq0b;

          if (has_h1) {
            const int nv_1a = (i == 0) ? nvis0_1[0] : nvis1_1[0];
            const int nv_1b = (i == 0) ? nvis0_1[1] : nvis1_1[1];
            const float4 f1a = mb_ok ? float4(
                (0 < nv_1a) ? fast::exp2(sc_v1[0][4 * i + 0] + off) : 0.0f,
                (1 < nv_1a) ? fast::exp2(sc_v1[0][4 * i + 1] + off) : 0.0f,
                (2 < nv_1a) ? fast::exp2(sc_v1[0][4 * i + 2] + off) : 0.0f,
                (3 < nv_1a) ? fast::exp2(sc_v1[0][4 * i + 3] + off) : 0.0f) : float4(0.0f);
            const float4 f1b = mb_ok ? float4(
                (0 < nv_1b) ? fast::exp2(sc_v1[1][4 * i + 0] + off) : 0.0f,
                (1 < nv_1b) ? fast::exp2(sc_v1[1][4 * i + 1] + off) : 0.0f,
                (2 < nv_1b) ? fast::exp2(sc_v1[1][4 * i + 2] + off) : 0.0f,
                (3 < nv_1b) ? fast::exp2(sc_v1[1][4 * i + 3] + off) : 0.0f) : float4(0.0f);
            const int4 iq1a = metal::min(int4(metal::rint(f1a)), int4(127));
            const int4 iq1b = metal::min(int4(metal::rint(f1b)), int4(127));
            #pragma clang loop unroll(full)
            for (short j = 0; j < 4; ++j) {
              pa_ct1[0 + 4 * i + j] = int8_t(iq1a[j]);
              pa_ct1[8 + 4 * i + j] = int8_t(iq1b[j]);
            }
            r4 += iq1a + iq1b;
          }

          int rs_i = (r4[0] + r4[1]) + (r4[2] + r4[3]);
          rs_i += simd_shuffle_xor(rs_i, ushort(1));
          rs_i += simd_shuffle_xor(rs_i, ushort(8));
          max_s[i] = mn;
          sum_s[i] = fma(sum_s[i], fac[i], float(rs_i) * bs[i]);
        }

        {
          auto o_ct = pv_op.template get_destination_cooperative_tensor<
              metal::remove_addrspace_t<decltype(pa_ct)>, metal::remove_addrspace_t<decltype(vb_ct)>, int32_t>();

          pack_v_dir(kv_pref);
          if (has_h1) {
            prefetch_kv_dir(vq_base_p, krow1, 0, kv_pref);
          } else {
            prefetch_kv_dir(vq_base_p, krow0, 1, kv_pref);
          }
          pv_op.run(pa_ct, vb_ct, o_ct);
          if (has_h1) {
            pack_v_dir(kv_pref);
            prefetch_kv_dir(vq_base_p, krow0, 1, kv_pref);
            pv_op_acc.run(pa_ct1, vb_ct, o_ct);
          }
          #pragma clang loop unroll(full)
          for (short g = 0; g < 16; ++g) {
            const short sl = (g >> 2) & 1;
            of[g] = fma(of[g], fac[sl], float(o_ct[g]) * bs[sl]);
          }

          pack_v_dir(kv_pref);
          if (has_h1) {
            prefetch_kv_dir(vq_base_p, krow1, 1, kv_pref);
          } else if (has_next) {
            prefetch_kv_dir(kq_base_p, krow0_next, 0, kv_pref);
          }
          pv_op.run(pa_ct, vb_ct, o_ct);
          if (has_h1) {
            pack_v_dir(kv_pref);
            if (has_next) prefetch_kv_dir(kq_base_p, krow0_next, 0, kv_pref);
            pv_op_acc.run(pa_ct1, vb_ct, o_ct);
          }
          #pragma clang loop unroll(full)
          for (short g = 0; g < 16; ++g) {
            const short sl = (g >> 2) & 1;
            of[16 + g] = fma(of[16 + g], fac[sl], float(o_ct[g]) * bs[sl]);
          }
        }
      }
      if (has_more_chunks) threadgroup_barrier(mem_flags::mem_threadgroup);
      return;
    }

    const int nsteps = (U + SB - 1) / SB;
    if (nsteps == 0) return;

    int b_id_lane = 0, n0_lane = 0, n1_lane = 0;
    auto fetch_step = [&](int u0) {
      b_id_lane = 0; n0_lane = 0; n1_lane = 0;
      if (lane < 8u) {
        const int u = u0 + int(lane);
        if (u < U) {
          if constexpr (USE_USHORT_MERGE) {
            b_id_lane = int(uni_bid_u[u]);
            const uchar n01 = uni_n01_u[u];
            n0_lane = int(n01 & 0xFu);
            n1_lane = int(n01 >> 4);
          } else {
            const uint e = uni_r[u];
            b_id_lane = int(e & 0xFFFFFFu);
            n0_lane = int((e >> 24) & 7u);
            n1_lane = int((e >> 27) & 7u);
          }
        }
      }
    };
    fetch_step(0);

    uint krow[4], krow_next[4];
    char4 kv_pref[8];
    auto compute_krow = [&](thread uint dst[4]) {
      #pragma clang loop unroll(full)
      for (short r = 0; r < 4; ++r) {
        const int bid = simd_shuffle(b_id_lane, ushort((fm + 8 * r) >> 2));
        if constexpr (USE_BLK_KV) {
          dst[r] = (n_blk_k > 0) ? uint(metal::clamp(bid, 0, n_blk_k - 1)) : 0u;
        } else {
          dst[r] = (kL > 0) ? uint(metal::clamp(bid * 4 + (fm & 3), 0, kL - 1)) : 0u;
        }
      }
    };
    if constexpr (USE_PIPE) {
      compute_krow(krow_next);
      prefetch_kv_dir(kq_base_p, krow_next, 0, kv_pref);
    }

    for (int step = 0; step < nsteps; ++step) {
      const int cur_sb = step & 1;
      if constexpr (USE_PIPE) {
        #pragma clang loop unroll(full)
        for (short r = 0; r < 4; ++r) krow[r] = krow_next[r];
      } else {
        compute_krow(krow);
      }
      int col_b[2], nvis0[2], nvis1[2];
      #pragma clang loop unroll(full)
      for (short f = 0; f < 2; ++f) {
        const ushort src_u = ushort(4 * f + (fn >> 2));
        col_b[f] = simd_shuffle(b_id_lane, src_u);
        nvis0[f] = simd_shuffle(n0_lane, src_u);
        nvis1[f] = has1 ? simd_shuffle(n1_lane, src_u) : 0;
      }
      const int cur_bid_lane = b_id_lane;
      if (step + 1 < nsteps) {
        fetch_step((step + 1) * SB);
        if constexpr (USE_PIPE) compute_krow(krow_next);
      }

      float fac[2] = {1.0f, 1.0f};
      float bs[2] = {0.0f, 0.0f};

      {
        auto s_ct = qk_op.template get_destination_cooperative_tensor<
            metal::remove_addrspace_t<decltype(qa_ct0)>, metal::remove_addrspace_t<decltype(kb_ct)>, int32_t>();

        if constexpr (USE_UINT4_PAIRED) {
          #pragma clang loop unroll(full)
          for (short ch_64 = 0; ch_64 < 2; ++ch_64) {
            uint o2[4], o3[4];
            #pragma clang loop unroll(full)
            for (short r = 0; r < 4; ++r) {
              const uint4 kw = *(const device uint4*)(kq_base_p + (size_t)krow[r] * 256ul + (size_t)(ch_64 * 64));
              uint t_o0, t_o1;
              transpose_4x4(kw, t_o0, t_o1, o2[r], o3[r]);
              *(thread uint*)&kb_ct[0 * 16 + r * 4] = t_o0;
              *(thread uint*)&kb_ct[1 * 16 + r * 4] = t_o1;
            }
            if (ch_64 == 0) qk_op.run(qa_ct0, kb_ct, s_ct);
            else qk_op_acc.run(qa_ct2, kb_ct, s_ct);
            #pragma clang loop unroll(full)
            for (short r = 0; r < 4; ++r) {
              *(thread uint*)&kb_ct[0 * 16 + r * 4] = o2[r];
              *(thread uint*)&kb_ct[1 * 16 + r * 4] = o3[r];
            }
            if (ch_64 == 0) qk_op_acc.run(qa_ct1, kb_ct, s_ct);
            else qk_op_acc.run(qa_ct3, kb_ct, s_ct);
          }
        } else if constexpr (USE_PIPE) {
          if constexpr (K21_USE_19A) {
            pack_k_dir_64(kv_pref, 0);
            prefetch_kv_dir(kq_base_p, krow, 1, kv_pref);
            pack_k_dir_64(kv_pref, 1);
            prefetch_kv_dir(vq_base_p, krow, 0, kv_pref);
            qk_op.run(qa_ct0, kb_ct, s_ct);
          } else {
            #pragma clang loop unroll(full)
            for (short ch_k = 0; ch_k < N_CH; ++ch_k) {
              pack_k_dir(kv_pref);
              if (ch_k + 1 < N_CH) {
                prefetch_kv_dir(kq_base_p, krow, ch_k + 1, kv_pref);
              } else {
                prefetch_kv_dir(vq_base_p, krow, 0, kv_pref);
              }
              if (ch_k == 0) qk_op.run(qa_ct0, kb_ct, s_ct);
              else if (ch_k == 1) qk_op_acc.run(qa_ct1, kb_ct, s_ct);
              else if (ch_k == 2) qk_op_acc.run(qa_ct2, kb_ct, s_ct);
              else qk_op_acc.run(qa_ct3, kb_ct, s_ct);
            }
          }
        } else {
          #pragma clang loop unroll(full)
          for (short ch_k = 0; ch_k < N_CH; ++ch_k) {
            load_k_dir(kq_base_p, krow, ch_k);
            if (ch_k == 0) qk_op.run(qa_ct0, kb_ct, s_ct);
            else if (ch_k == 1) qk_op_acc.run(qa_ct1, kb_ct, s_ct);
            else if (ch_k == 2) qk_op_acc.run(qa_ct2, kb_ct, s_ct);
            else qk_op_acc.run(qa_ct3, kb_ct, s_ct);
          }
        }

        auto finish_softmax = [&](thread vec<float, 8> sc_v[2]) {
          #pragma clang loop unroll(full)
          for (short i = 0; i < 2; ++i) {
            float mb = -INFINITY;
            #pragma clang loop unroll(full)
            for (short f = 0; f < 2; ++f) {
              mb = max(mb, max(max(sc_v[f][4 * i], sc_v[f][4 * i + 1]), max(sc_v[f][4 * i + 2], sc_v[f][4 * i + 3])));
            }
            mb = max(mb, simd_shuffle_xor(mb, ushort(1)));
            mb = max(mb, simd_shuffle_xor(mb, ushort(8)));
            const float mn = max(max_s[i], mb);
            fac[i] = (max_s[i] == -FLT_MAX || mn == -FLT_MAX) ? 0.0f : fast::exp2(max_s[i] - mn);
            bs[i] = (mb == -INFINITY || mn == -FLT_MAX) ? 0.0f : fast::exp2(mb - mn);
            const float off = LOG127 - mb;
            int rs_i = 0;
            #pragma clang loop unroll(full)
            for (short f = 0; f < 2; ++f) {
              #pragma clang loop unroll(full)
              for (short j = 0; j < 4; ++j) {
                const float v_sc = sc_v[f][4 * i + j];
                const int p_q = (mb == -INFINITY || !metal::isfinite(v_sc))
                    ? 0
                    : metal::clamp(int(metal::rint(fast::exp2(v_sc + off))), 0, 127);
                rs_i += p_q;
                pa_ct[8 * f + 4 * i + j] = int8_t(p_q);
              }
            }
            rs_i += simd_shuffle_xor(rs_i, ushort(1));
            rs_i += simd_shuffle_xor(rs_i, ushort(8));
            max_s[i] = mn;
            sum_s[i] = fma(sum_s[i], fac[i], float(rs_i) * bs[i]);
          }
        };

        if constexpr (USE_FAST_SM) {
          constexpr bool USE_XCHG_I16 = (XCHG_I16 == 1) && (K21_NSG == 4);
          constexpr bool USE_XCHG_I32 = (XCHG_I16 == 2) && (K21_NSG == 4) && !K21_USE_S13;
          constexpr float XCHG_SCALE = 1.0f / 64.0f;
          constexpr float XCHG_INV = 64.0f;
          const int sb_idx = K21_USE_S13 ? 0 : cur_sb;
          if constexpr (K21_USE_S13 || USE_XCHG_I32) {
            if (step > 0) threadgroup_barrier(mem_flags::mem_threadgroup);
          }
          if constexpr (USE_XCHG_I32) {
            threadgroup int32_t* mine_i = ((threadgroup int32_t*)xchg4_h_r[0]) + int(dh) * (32 * 16) + int(lane) * 16;
            #pragma clang loop unroll(full)
            for (short i = 0; i < 16; i += 4) {
              *(threadgroup int4*)(mine_i + i) = int4(s_ct[i], s_ct[i + 1], s_ct[i + 2], s_ct[i + 3]);
            }
          } else if constexpr (USE_XCHG_I16) {
            threadgroup short* mine_s = (threadgroup short*)(xchg4_h_r[sb_idx][dh] + lane * 16);
            #pragma clang loop unroll(full)
            for (short i = 0; i < 16; i += 4) {
              *(threadgroup short4*)(mine_s + i) = short4((int4(s_ct[i], s_ct[i + 1], s_ct[i + 2], s_ct[i + 3]) + 16) >> 5);
            }
          } else {
            threadgroup half* mine = (K21_NSG == 4)
                ? (xchg4_h_r[sb_idx][dh] + lane * 16)
                : (xchg_h_r[cur_sb][dh] + lane * 16);
            #pragma clang loop unroll(full)
            for (short i = 0; i < 16; i += 4) {
              *(threadgroup half4*)(mine + i) = half4(float4(s_ct[i], s_ct[i + 1], s_ct[i + 2], s_ct[i + 3]) * XCHG_SCALE);
            }
          }
          if (dh == 0u && lane < 8u) {
            const int pos4 = cur_bid_lane * 4;
            float4 kv4 = float4(0.0f);
            if (pos4 + 3 < L_pad_k && ((reinterpret_cast<ulong>(ks_base + pos4) & 15ul) == 0ul)) {
              kv4 = *(const device float4*)(ks_base + pos4);
            } else {
              for (int jj = 0; jj < 4; ++jj) {
                if (pos4 + jj < kL) kv4[jj] = ks_base[pos4 + jj];
              }
            }
            *(threadgroup float4*)(ks_t_r[sb_idx] + int(lane) * 4) = kv4;
          }
          threadgroup_barrier(mem_flags::mem_threadgroup);
          vec<float, 8> sc_v[2];
          if constexpr (USE_XCHG_I32) {
            const threadgroup int32_t* base_i = (const threadgroup int32_t*)xchg4_h_r[0];
            const threadgroup int32_t* q0 = base_i + 0 * (32 * 16) + int(lane) * 16;
            const threadgroup int32_t* q1 = base_i + 1 * (32 * 16) + int(lane) * 16;
            const threadgroup int32_t* q2 = base_i + 2 * (32 * 16) + int(lane) * 16;
            const threadgroup int32_t* q3 = base_i + 3 * (32 * 16) + int(lane) * 16;
            #pragma clang loop unroll(full)
            for (short f = 0; f < 2; ++f) {
              const int nv0 = nvis0[f];
              const int nv1 = nvis1[f];
              const float4 kv_v4 = *(const threadgroup float4*)(ks_t_r[sb_idx] + 16 * f + int(fn));
              const int4 sum0_i = (*(const threadgroup int4*)(q0 + 8 * f)
                  + *(const threadgroup int4*)(q1 + 8 * f))
                  + (*(const threadgroup int4*)(q2 + 8 * f)
                  + *(const threadgroup int4*)(q3 + 8 * f));
              const int4 sum1_i = (*(const threadgroup int4*)(q0 + 8 * f + 4)
                  + *(const threadgroup int4*)(q1 + 8 * f + 4))
                  + (*(const threadgroup int4*)(q2 + 8 * f + 4)
                  + *(const threadgroup int4*)(q3 + 8 * f + 4));
              const float4 sum0_v = float4(sum0_i);
              const float4 sum1_v = float4(sum1_i);
              const float4 sc0_base = qs0_sc * kv_v4;
              const float4 sc1_base = qs1_sc * kv_v4;
              #pragma clang loop unroll(full)
              for (short j = 0; j < 4; ++j) {
                sc_v[f][j] = (j < nv0) ? (sum0_v[j] * sc0_base[j]) : -INFINITY;
                sc_v[f][4 + j] = (j < nv1) ? (sum1_v[j] * sc1_base[j]) : -INFINITY;
              }
            }
          } else if constexpr (USE_XCHG_I16) {
            const threadgroup short* q0 = (const threadgroup short*)(xchg4_h_r[sb_idx][0] + lane * 16);
            const threadgroup short* q1 = (const threadgroup short*)(xchg4_h_r[sb_idx][1] + lane * 16);
            const threadgroup short* q2 = (const threadgroup short*)(xchg4_h_r[sb_idx][2] + lane * 16);
            const threadgroup short* q3 = (const threadgroup short*)(xchg4_h_r[sb_idx][3] + lane * 16);
            const float qs0_eff = qs0_sc * 32.0f;
            const float qs1_eff = qs1_sc * 32.0f;
            #pragma clang loop unroll(full)
            for (short f = 0; f < 2; ++f) {
              const int nv0 = nvis0[f];
              const int nv1 = nvis1[f];
              const float4 kv_v4 = *(const threadgroup float4*)(ks_t_r[sb_idx] + 16 * f + int(fn));
              const int4 sum0_i = (int4(*(const threadgroup short4*)(q0 + 8 * f))
                  + int4(*(const threadgroup short4*)(q1 + 8 * f)))
                  + (int4(*(const threadgroup short4*)(q2 + 8 * f))
                  + int4(*(const threadgroup short4*)(q3 + 8 * f)));
              const int4 sum1_i = (int4(*(const threadgroup short4*)(q0 + 8 * f + 4))
                  + int4(*(const threadgroup short4*)(q1 + 8 * f + 4)))
                  + (int4(*(const threadgroup short4*)(q2 + 8 * f + 4))
                  + int4(*(const threadgroup short4*)(q3 + 8 * f + 4)));
              const float4 sum0_v = float4(sum0_i);
              const float4 sum1_v = float4(sum1_i);
              const float4 sc0_base = qs0_eff * kv_v4;
              const float4 sc1_base = qs1_eff * kv_v4;
              #pragma clang loop unroll(full)
              for (short j = 0; j < 4; ++j) {
                sc_v[f][j] = (j < nv0) ? (sum0_v[j] * sc0_base[j]) : -INFINITY;
                sc_v[f][4 + j] = (j < nv1) ? (sum1_v[j] * sc1_base[j]) : -INFINITY;
              }
            }
          } else if constexpr (K21_NSG == 4) {
            const threadgroup half* q0 = xchg4_h_r[sb_idx][0] + lane * 16;
            const threadgroup half* q1 = xchg4_h_r[sb_idx][1] + lane * 16;
            const threadgroup half* q2 = xchg4_h_r[sb_idx][2] + lane * 16;
            const threadgroup half* q3 = xchg4_h_r[sb_idx][3] + lane * 16;
            #pragma clang loop unroll(full)
            for (short f = 0; f < 2; ++f) {
              const int nv0 = nvis0[f];
              const int nv1 = nvis1[f];
              const float4 kv_v4 = *(const threadgroup float4*)(ks_t_r[sb_idx] + 16 * f + int(fn));
              const float4 sum0_v = ((float4(*(const threadgroup half4*)(q0 + 8 * f))
                  + float4(*(const threadgroup half4*)(q1 + 8 * f)))
                  + (float4(*(const threadgroup half4*)(q2 + 8 * f))
                  + float4(*(const threadgroup half4*)(q3 + 8 * f)))) * XCHG_INV;
              const float4 sum1_v = ((float4(*(const threadgroup half4*)(q0 + 8 * f + 4))
                  + float4(*(const threadgroup half4*)(q1 + 8 * f + 4)))
                  + (float4(*(const threadgroup half4*)(q2 + 8 * f + 4))
                  + float4(*(const threadgroup half4*)(q3 + 8 * f + 4)))) * XCHG_INV;
              const float4 sc0_base = qs0_sc * kv_v4;
              const float4 sc1_base = qs1_sc * kv_v4;
              #pragma clang loop unroll(full)
              for (short j = 0; j < 4; ++j) {
                sc_v[f][j] = (j < nv0) ? (sum0_v[j] * sc0_base[j]) : -INFINITY;
                sc_v[f][4 + j] = (j < nv1) ? (sum1_v[j] * sc1_base[j]) : -INFINITY;
              }
            }
          } else if constexpr (USE_SYM_XCHG) {
            const threadgroup half* sg0_h = xchg_h_r[cur_sb][0] + lane * 16;
            const threadgroup half* sg1_h = xchg_h_r[cur_sb][1] + lane * 16;
            #pragma clang loop unroll(full)
            for (short f = 0; f < 2; ++f) {
              const int nv0 = nvis0[f];
              const int nv1 = nvis1[f];
              const float4 kv_v4 = *(const threadgroup float4*)(ks_t_r[cur_sb] + 16 * f + int(fn));
              const float4 sum0_v = (float4(*(const threadgroup half4*)(sg0_h + 8 * f))
                  + float4(*(const threadgroup half4*)(sg1_h + 8 * f))) * XCHG_INV;
              const float4 sum1_v = (float4(*(const threadgroup half4*)(sg0_h + 8 * f + 4))
                  + float4(*(const threadgroup half4*)(sg1_h + 8 * f + 4))) * XCHG_INV;
              const float4 sc0_base = qs0_sc * kv_v4;
              const float4 sc1_base = qs1_sc * kv_v4;
              #pragma clang loop unroll(full)
              for (short j = 0; j < 4; ++j) {
                sc_v[f][j] = (j < nv0) ? (sum0_v[j] * sc0_base[j]) : -INFINITY;
                sc_v[f][4 + j] = (j < nv1) ? (sum1_v[j] * sc1_base[j]) : -INFINITY;
              }
            }
          } else {
            const threadgroup half* peer_h = xchg_h_r[cur_sb][1 - dh] + lane * 16;
            #pragma clang loop unroll(full)
            for (short f = 0; f < 2; ++f) {
              const int nv0 = nvis0[f];
              const int nv1 = nvis1[f];
              const float4 kv_v4 = *(const threadgroup float4*)(ks_t_r[cur_sb] + 16 * f + int(fn));
              const float4 ph0 = float4(*(const threadgroup half4*)(peer_h + 8 * f)) * XCHG_INV;
              const float4 ph1 = float4(*(const threadgroup half4*)(peer_h + 8 * f + 4)) * XCHG_INV;
              const float4 sc0_base = qs0_sc * kv_v4;
              const float4 sc1_base = qs1_sc * kv_v4;
              #pragma clang loop unroll(full)
              for (short j = 0; j < 4; ++j) {
                const float sum0 = float(s_ct[8 * f + j]) + ph0[j];
                const float sum1 = float(s_ct[8 * f + 4 + j]) + ph1[j];
                sc_v[f][j] = (j < nv0) ? (sum0 * sc0_base[j]) : -INFINITY;
                sc_v[f][4 + j] = (j < nv1) ? (sum1 * sc1_base[j]) : -INFINITY;
              }
            }
          }
          #pragma clang loop unroll(full)
          for (short i = 0; i < 2; ++i) {
            float mb = -INFINITY;
            #pragma clang loop unroll(full)
            for (short f = 0; f < 2; ++f) {
              mb = max(mb, max(max(sc_v[f][4 * i], sc_v[f][4 * i + 1]), max(sc_v[f][4 * i + 2], sc_v[f][4 * i + 3])));
            }
            mb = max(mb, simd_shuffle_xor(mb, ushort(1)));
            mb = max(mb, simd_shuffle_xor(mb, ushort(8)));
            const bool mb_ok = (mb > -1e30f);
            const float mn = max(max_s[i], mb);
            fac[i] = (max_s[i] == -FLT_MAX || mn == -FLT_MAX) ? 0.0f : fast::exp2(max_s[i] - mn);
            bs[i] = (!mb_ok || mn == -FLT_MAX) ? 0.0f : fast::exp2(mb - mn);
            const float off = mb_ok ? (LOG127 - mb) : -100.0f;
            const int nv0_0 = nvis0[0], nv0_1 = nvis0[1];
            const int nv1_0 = nvis1[0], nv1_1 = nvis1[1];
            const float4 f0 = mb_ok ? float4(
                (0 < ((i == 0) ? nv0_0 : nv1_0)) ? fast::exp2(sc_v[0][4 * i + 0] + off) : 0.0f,
                (1 < ((i == 0) ? nv0_0 : nv1_0)) ? fast::exp2(sc_v[0][4 * i + 1] + off) : 0.0f,
                (2 < ((i == 0) ? nv0_0 : nv1_0)) ? fast::exp2(sc_v[0][4 * i + 2] + off) : 0.0f,
                (3 < ((i == 0) ? nv0_0 : nv1_0)) ? fast::exp2(sc_v[0][4 * i + 3] + off) : 0.0f) : float4(0.0f);
            const float4 f1 = mb_ok ? float4(
                (0 < ((i == 0) ? nv0_1 : nv1_1)) ? fast::exp2(sc_v[1][4 * i + 0] + off) : 0.0f,
                (1 < ((i == 0) ? nv0_1 : nv1_1)) ? fast::exp2(sc_v[1][4 * i + 1] + off) : 0.0f,
                (2 < ((i == 0) ? nv0_1 : nv1_1)) ? fast::exp2(sc_v[1][4 * i + 2] + off) : 0.0f,
                (3 < ((i == 0) ? nv0_1 : nv1_1)) ? fast::exp2(sc_v[1][4 * i + 3] + off) : 0.0f) : float4(0.0f);
            const int4 iq0 = metal::min(int4(metal::rint(f0)), int4(127));
            const int4 iq1 = metal::min(int4(metal::rint(f1)), int4(127));
            #pragma clang loop unroll(full)
            for (short j = 0; j < 4; ++j) {
              pa_ct[0 + 4 * i + j] = int8_t(iq0[j]);
              pa_ct[8 + 4 * i + j] = int8_t(iq1[j]);
            }
            const int4 r4 = iq0 + iq1;
            int rs_i = (r4[0] + r4[1]) + (r4[2] + r4[3]);
            rs_i += simd_shuffle_xor(rs_i, ushort(1));
            rs_i += simd_shuffle_xor(rs_i, ushort(8));
            max_s[i] = mn;
            sum_s[i] = fma(sum_s[i], fac[i], float(rs_i) * bs[i]);
          }
        } else if constexpr (USE_HALF_DB) {
          constexpr float XCHG_SCALE = 1.0f / 64.0f;
          constexpr float XCHG_INV = 64.0f;
          {
            threadgroup half* mine = xchg_h_r[cur_sb][dh] + lane * 16;
            #pragma clang loop unroll(full)
            for (short i = 0; i < 16; ++i) mine[i] = half(float(s_ct[i]) * XCHG_SCALE);
          }
          threadgroup_barrier(mem_flags::mem_threadgroup);
          const threadgroup half* peer_h = xchg_h_r[cur_sb][1 - dh] + lane * 16;
          vec<float, 8> sc_v[2];
          #pragma clang loop unroll(full)
          for (short f = 0; f < 2; ++f) {
            const int nv0 = nvis0[f];
            const int nv1 = nvis1[f];
            const int b0 = col_b[f] * 4;
            const int nv = metal::max(nv0, nv1);
            #pragma clang loop unroll(full)
            for (short j = 0; j < 4; ++j) {
              const bool ok = (j < nv);
              const int kp = (kL > 0) ? metal::clamp(b0 + j, 0, kL - 1) : 0;
              const float kv_s = ok ? ks_base[kp] : 0.0f;
              const int idx0 = 8 * f + j;
              const int idx1 = 8 * f + 4 + j;
              const float sum0 = float(s_ct[idx0]) + float(peer_h[idx0]) * XCHG_INV;
              const float sum1 = float(s_ct[idx1]) + float(peer_h[idx1]) * XCHG_INV;
              sc_v[f][j] = (j < nv0) ? sum0 * (qs0_sc * kv_s) : -INFINITY;
              sc_v[f][4 + j] = (j < nv1) ? sum1 * (qs1_sc * kv_s) : -INFINITY;
            }
          }
          finish_softmax(sc_v);
        } else if constexpr (USE_BF_DB) {
          {
            threadgroup bfloat* mine = k21_s1.xchg_bf[cur_sb][dh] + lane * 16;
            #pragma clang loop unroll(full)
            for (short i = 0; i < 16; ++i) mine[i] = bfloat(float(s_ct[i]));
          }
          threadgroup_barrier(mem_flags::mem_threadgroup);
          const threadgroup bfloat* peer_b = k21_s1.xchg_bf[cur_sb][1 - dh] + lane * 16;
          vec<float, 8> sc_v[2];
          #pragma clang loop unroll(full)
          for (short f = 0; f < 2; ++f) {
            const int nv0 = nvis0[f];
            const int nv1 = nvis1[f];
            const int b0 = col_b[f] * 4;
            const int nv = metal::max(nv0, nv1);
            #pragma clang loop unroll(full)
            for (short j = 0; j < 4; ++j) {
              const bool ok = (j < nv);
              const int kp = (kL > 0) ? metal::clamp(b0 + j, 0, kL - 1) : 0;
              const float kv_s = ok ? ks_base[kp] : 0.0f;
              const int idx0 = 8 * f + j;
              const int idx1 = 8 * f + 4 + j;
              const float sum0 = float(s_ct[idx0]) + float(peer_b[idx0]);
              const float sum1 = float(s_ct[idx1]) + float(peer_b[idx1]);
              sc_v[f][j] = (j < nv0) ? sum0 * (qs0_sc * kv_s) : -INFINITY;
              sc_v[f][4 + j] = (j < nv1) ? sum1 * (qs1_sc * kv_s) : -INFINITY;
            }
          }
          finish_softmax(sc_v);
        } else {
          if constexpr (!USE_DB) {
            if (step > 0) threadgroup_barrier(mem_flags::mem_threadgroup);
          }
          {
            threadgroup int32_t* mine = (USE_DB ? k21_s2.xchg_db[cur_sb][dh] : k21_s1.xchg[dh]) + lane * 16;
            #pragma clang loop unroll(full)
            for (short i = 0; i < 16; ++i) mine[i] = s_ct[i];
          }
          float ks_v[2][4];
          #pragma clang loop unroll(full)
          for (short f = 0; f < 2; ++f) {
            const int nv = metal::max(nvis0[f], nvis1[f]);
            const int b0 = col_b[f] * 4;
            #pragma clang loop unroll(full)
            for (short j = 0; j < 4; ++j) {
              const bool ok = (j < nv);
              const int kp = (kL > 0) ? metal::clamp(b0 + j, 0, kL - 1) : 0;
              ks_v[f][j] = ok ? ks_base[kp] : 0.0f;
            }
          }
          threadgroup_barrier(mem_flags::mem_threadgroup);

          const threadgroup int32_t* peer_i = (USE_DB ? k21_s2.xchg_db[cur_sb][1 - dh] : k21_s1.xchg[1 - dh]) + lane * 16;
          vec<float, 8> sc_v[2];
          #pragma clang loop unroll(full)
          for (short f = 0; f < 2; ++f) {
            const int nv0 = nvis0[f];
            const int nv1 = nvis1[f];
            #pragma clang loop unroll(full)
            for (short j = 0; j < 4; ++j) {
              const float kv_s = ks_v[f][j];
              const int idx0 = 8 * f + j;
              const int idx1 = 8 * f + 4 + j;
              const int sum0 = s_ct[idx0] + peer_i[idx0];
              const int sum1 = s_ct[idx1] + peer_i[idx1];
              sc_v[f][j] = (j < nv0) ? float(sum0) * (qs0_sc * kv_s) : -INFINITY;
              sc_v[f][4 + j] = (j < nv1) ? float(sum1) * (qs1_sc * kv_s) : -INFINITY;
            }
          }
          finish_softmax(sc_v);
        }
      }

      {
        auto o_ct = pv_op.template get_destination_cooperative_tensor<
            metal::remove_addrspace_t<decltype(pa_ct)>, metal::remove_addrspace_t<decltype(vb_ct)>, int32_t>();
        if constexpr (USE_UINT4_PAIRED) {
          #pragma clang loop unroll(full)
          for (short ch_64 = 0; ch_64 < 2; ++ch_64) {
            uint o2[4], o3[4];
            #pragma clang loop unroll(full)
            for (short r = 0; r < 4; ++r) {
              const uint4 vw = *(const device uint4*)(vq_base_p + (size_t)krow[r] * 256ul + (size_t)(ch_64 * 64));
              uint t_o0, t_o1;
              transpose_4x4(vw, t_o0, t_o1, o2[r], o3[r]);
              const int r_base = (r >> 1) * 16 + (r & 1) * 4;
              *(thread uint*)&vb_ct[r_base + 0] = t_o0;
              *(thread uint*)&vb_ct[r_base + 8] = t_o1;
            }
            pv_op.run(pa_ct, vb_ct, o_ct);
            const short base0 = ch_64 * 32;
            #pragma clang loop unroll(full)
            for (short g = 0; g < 16; ++g) {
              const short sl = (g >> 2) & 1;
              of[base0 + g] = fma(of[base0 + g], fac[sl], float(o_ct[g]) * bs[sl]);
            }
            #pragma clang loop unroll(full)
            for (short r = 0; r < 4; ++r) {
              const int r_base = (r >> 1) * 16 + (r & 1) * 4;
              *(thread uint*)&vb_ct[r_base + 0] = o2[r];
              *(thread uint*)&vb_ct[r_base + 8] = o3[r];
            }
            pv_op.run(pa_ct, vb_ct, o_ct);
            const short base1 = base0 + 16;
            #pragma clang loop unroll(full)
            for (short g = 0; g < 16; ++g) {
              const short sl = (g >> 2) & 1;
              of[base1 + g] = fma(of[base1 + g], fac[sl], float(o_ct[g]) * bs[sl]);
            }
          }
        } else if constexpr (USE_PIPE) {
          if constexpr (K21_USE_19A) {
            pack_v_dir_64(kv_pref, 0);
            prefetch_kv_dir(vq_base_p, krow, 1, kv_pref);
            pack_v_dir_64(kv_pref, 1);
            if (step + 1 < nsteps) {
              prefetch_kv_dir(kq_base_p, krow_next, 0, kv_pref);
            }
            pv_op.run(pa_ct, vb_ct, o_ct);
            #pragma clang loop unroll(full)
            for (short g = 0; g < 32; ++g) {
              const short sl = (g >> 2) & 1;
              of[g] = fma(of[g], fac[sl], float(o_ct[g]) * bs[sl]);
            }
          } else {
            #pragma clang loop unroll(full)
            for (short ch_v = 0; ch_v < N_CH; ++ch_v) {
              pack_v_dir(kv_pref);
              if (ch_v + 1 < N_CH) {
                prefetch_kv_dir(vq_base_p, krow, ch_v + 1, kv_pref);
              } else if (step + 1 < nsteps) {
                prefetch_kv_dir(kq_base_p, krow_next, 0, kv_pref);
              }
              pv_op.run(pa_ct, vb_ct, o_ct);
              #pragma clang loop unroll(full)
              for (short g = 0; g < 16; ++g) {
                const short sl = (g >> 2) & 1;
                of[ch_v * 16 + g] = fma(of[ch_v * 16 + g], fac[sl], float(o_ct[g]) * bs[sl]);
              }
            }
          }
        } else {
          #pragma clang loop unroll(full)
          for (short ch_v = 0; ch_v < N_CH; ++ch_v) {
            load_v_dir(vq_base_p, krow, ch_v);
            pv_op.run(pa_ct, vb_ct, o_ct);
            #pragma clang loop unroll(full)
            for (short g = 0; g < 16; ++g) {
              const short sl = (g >> 2) & 1;
              of[ch_v * 16 + g] = fma(of[ch_v * 16 + g], fac[sl], float(o_ct[g]) * bs[sl]);
            }
          }
        }
      }
    }
    if (has_more_chunks) threadgroup_barrier(mem_flags::mem_threadgroup);
  };

  bool did_bmerge = false;
  if constexpr (K21_MODE == 12 && TOPK_CAP <= 512) {
    if (n_blk_k <= 8192) {
      did_bmerge = true;
      const int n_words = (n_blk_k + 31) >> 5;
      if (n_words > 0) {
        for (int w = tid; w < n_words; w += K21_NT) {
          k21_s11.bmerge.bmA_u[w] = 0u;
          k21_s11.bmerge.bmB_u[w] = 0u;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int i = tid; i < LA; i += K21_NT) {
          const int b = (i < nsel0) ? blocks[bl_off0 + (long)i * bl_s2] : c0;
          if (b >= 0 && b < n_blk_k) {
            metal::atomic_fetch_or_explicit(
                (threadgroup metal::atomic_uint*)&k21_s11.bmerge.bmA_u[b >> 5],
                1u << (b & 31),
                metal::memory_order_relaxed);
          }
        }
        for (int j = tid; j < LB; j += K21_NT) {
          const int b = (j < nsel1) ? blocks[bl_off1 + (long)j * bl_s2] : c1;
          if (b >= 0 && b < n_blk_k) {
            metal::atomic_fetch_or_explicit(
                (threadgroup metal::atomic_uint*)&k21_s11.bmerge.bmB_u[b >> 5],
                1u << (b & 31),
                metal::memory_order_relaxed);
          }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const int w0 = tid * 2;
        const int w1 = tid * 2 + 1;
        const uint a0 = (w0 < n_words) ? k21_s11.bmerge.bmA_u[w0] : 0u;
        const uint b0 = (w0 < n_words) ? k21_s11.bmerge.bmB_u[w0] : 0u;
        const uint m0 = a0 | b0;
        const uint a1 = (w1 < n_words) ? k21_s11.bmerge.bmA_u[w1] : 0u;
        const uint b1 = (w1 < n_words) ? k21_s11.bmerge.bmB_u[w1] : 0u;
        const uint m1 = a1 | b1;

        const int c = int(metal::popcount(m0) + metal::popcount(m1));
        int pre = simd_prefix_exclusive_sum(c);
        const int tot = simd_sum(c);
        if (lane == 0u) sg_tot_r[dh] = tot;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int s_i = 0; s_i < int(dh); ++s_i) pre += sg_tot_r[s_i];
        const int U = sg_tot_r[0] + sg_tot_r[1] + sg_tot_r[2] + sg_tot_r[3];

        int out_idx = pre;
        auto emit_word = [&](int w, uint a, uint b, uint m) {
          while (m != 0u) {
            const uint bit = metal::ctz(m);
            m &= (m - 1u);
            const int x = w * 32 + int(bit);
            const uint n0 = ((a >> bit) & 1u) ? uint(metal::clamp(tok_end0 - x * 4, 0, 4)) : 0u;
            const uint n1 = ((b >> bit) & 1u) ? uint(metal::clamp(tok_end1 - x * 4, 0, 4)) : 0u;
            uni_r[out_idx++] = uint(x) | (n0 << 24) | (n1 << 27);
          }
        };
        emit_word(w0, a0, b0, m0);
        emit_word(w1, a1, b1, m1);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (U > 0) run_merged_steps(U, false);
      }
    }
  }

  if (!did_bmerge) {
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
      const int v = blocks[bl_off0 + (long)(ia + i) * bl_s2];
      if constexpr (USE_USHORT_MERGE) blk_tmp_u0[i] = ushort(v);
      else blk_tmp0[i] = v;
    }
    for (int j = tid; j < nsel_b_load; j += K21_NT) {
      const int v = blocks[bl_off1 + (long)(ib + j) * bl_s2];
      if constexpr (USE_USHORT_MERGE) blk_tmp_u1[j] = ushort(v);
      else blk_tmp1[j] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    auto ea = [&](int i) -> int {
      return i < nsel_a_load ? (USE_USHORT_MERGE ? int(blk_tmp_u0[i]) : blk_tmp0[i]) : c0;
    };
    auto eb = [&](int j) -> int {
      return j < nsel_b_load ? (USE_USHORT_MERGE ? int(blk_tmp_u1[j]) : blk_tmp1[j]) : c1;
    };

    int la_c = na_max;
    int lb_c = nb_max;
    if constexpr (TOPK_CAP > CAP_R) {
      const int next_a = (ia + CAP_R < LA)
          ? ((ia + CAP_R < nsel0) ? blocks[bl_off0 + (long)(ia + CAP_R) * bl_s2] : c0)
          : 0x7fffffff;
      const int next_b = (ib + CAP_R < LB)
          ? ((ib + CAP_R < nsel1) ? blocks[bl_off1 + (long)(ib + CAP_R) * bl_s2] : c1)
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

    auto lowA = [&](int x) -> int {
      int lo = 0, hi = la_c;
      while (lo < hi) {
        const int m = (lo + hi) >> 1;
        if (ea(m) < x) lo = m + 1; else hi = m;
      }
      return lo;
    };
    auto lowB = [&](int x) -> int {
      int lo = 0, hi = lb_c;
      while (lo < hi) {
        const int m = (lo + hi) >> 1;
        if (eb(m) < x) lo = m + 1; else hi = m;
      }
      return lo;
    };

    constexpr int RUN = (CAP_R + 1 + K21_NT - 1) / K21_NT; // 5 for 64, 3 for 128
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
    int pre = simd_prefix_exclusive_sum(cnt);
    const int tot = simd_sum(cnt);
    if (lane == 0) sg_tot_r[dh] = tot;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int s_i = 0; s_i < int(dh); ++s_i) pre += sg_tot_r[s_i];
    const int dups = (K21_NSG == 4)
        ? (sg_tot_r[0] + sg_tot_r[1] + sg_tot_r[2] + sg_tot_r[3])
        : (sg_tot_r[0] + sg_tot_r[1]);
    for (int r = 0; r < RUN && j0 + r < lb_c; ++r) {
      dpre_r[j0 + r] = ushort(pre);
      pre += int((dup >> r) & 1u);
    }
    if (tid == 0) dpre_r[lb_c] = ushort(dups);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int i = tid; i < la_c; i += K21_NT) {
      const int x = ea(i);
      const int l = lowB(x);
      const bool both = l < lb_c && eb(l) == x;
      const uint n0 = uint(metal::clamp(tok_end0 - x * 4, 0, 4));
      const uint n1 = both ? uint(metal::clamp(tok_end1 - x * 4, 0, 4)) : 0u;
      const int out_u = i + l - int(dpre_r[l]);
      if constexpr (USE_USHORT_MERGE) {
        uni_bid_u[out_u] = ushort(x);
        uni_n01_u[out_u] = uchar((n1 << 4) | n0);
      } else {
        uni_r[out_u] = uint(x) | (n0 << 24) | (n1 << 27);
      }
    }
    for (int r = 0; r < RUN && j0 + r < lb_c; ++r) {
      if ((dup & (1u << r)) != 0u) continue;
      const int j = j0 + r;
      const int x = eb(j);
      const int l = cached_lowA[r];
      const uint n1 = uint(metal::clamp(tok_end1 - x * 4, 0, 4));
      const int out_u = j - int(dpre_r[j]) + l;
      if constexpr (USE_USHORT_MERGE) {
        uni_bid_u[out_u] = ushort(x);
        uni_n01_u[out_u] = uchar(n1 << 4);
      } else {
        uni_r[out_u] = uint(x) | (n1 << 27);
      }
    }
    const int U = la_c + lb_c - dups;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    ia += la_c;
    ib += lb_c;

    if (U == 0) {
      if (la_c == 0 && lb_c == 0) break;
      continue;
    }
    run_merged_steps(U, (ia < LA || ib < LB));
  }
  }

  const device float* vm_ptr = vm + (size_t)kvh * vm_strides[1] + (size_t)(dh * DH_DIM_P) * vm_strides[2];
  #pragma clang loop unroll(full)
  for (short i = 0; i < 2; ++i) {
    if (i == 1 && !has1) continue;
    const float rr = (sum_s[i] > 0.0f) ? (1.0f / (127.0f * sum_s[i])) : 0.0f;
    const int t_out = (i == 0) ? t0 : t1;
    device T* o_ptr = (device T*)out + ((long)h0 * (long)qL + (long)t_out) * D + dh * DH_DIM_P;
    #pragma clang loop unroll(full)
    for (short ch = 0; ch < 2 * N_CH; ++ch) {
      const int col = ch * 16 + int(fn);
      vec<T, 4> w_out;
      #pragma clang loop unroll(full)
      for (short j = 0; j < 4; ++j) {
        const float vm_c = metal::max(vm_ptr[(size_t)(col + j) * vm_strides[2]], 1e-20f);
        w_out[j] = T(of[(ch >> 1) * 16 + (ch & 1) * 8 + 4 * i + j] * (vm_c * rr));
      }
      *(device vec<T, 4>*)(o_ptr + col) = w_out;
    }
  }
  } else if constexpr (ADAPTIVE_PAIR != 0) {
    auto run_single_query = [&](int q_tok, int comp_tok, int tok_end_tok, int ntail_tok, int nsel_tok, long bl_off_tok, float qs_sc_tok) {
      const int U_tok = (tok_end_tok > 0) ? (nsel_tok + (ntail_tok > 0 ? 1 : 0)) : 0;
      const int nsteps_tok = (U_tok + SB - 1) / SB;
      if constexpr (K_SUB == 64) {
        const int qr = int(lane >> 2);
        const int chunk = int(lane & 3) * 16;
        #pragma clang loop unroll(full)
        for (int q_grp = 0; q_grp < 2; ++q_grp) {
          const int row = q_grp * 8 + qr;
          uint4 qv = uint4(0);
          if (row < 8) {
            const int hq_r = kvh * 8 + row;
            const size_t qoff = ((size_t)hq_r * (size_t)qL + (size_t)q_tok) * 256ul + (size_t)(dh * DH_DIM_P + chunk);
            qv = *(const device uint4*)(q_q + qoff);
          }
          *(threadgroup uint4*)(q_stage + dh * Q_STAGE_SG_BYTES + row * 64 + chunk) = qv;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        qa_ct0.load(q_sl);
        threadgroup_barrier(mem_flags::mem_threadgroup);
      } else {
        const int qr = int(lane >> 1);
        const int chunk = int(lane & 1) * 16;
        #pragma clang loop unroll(full)
        for (int ch_q = 0; ch_q < N_CH; ++ch_q) {
          uint4 qv = uint4(0);
          if (qr < 8) {
            const int hq_r = kvh * 8 + qr;
            const size_t qoff = ((size_t)hq_r * (size_t)qL + (size_t)q_tok) * 256ul + (size_t)(dh * DH_DIM_P + ch_q * K_SUB + chunk);
            qv = *(const device uint4*)(q_q + qoff);
          }
          *(threadgroup uint4*)(q_stage + dh * 512 + qr * K_SUB + chunk) = qv;
          simdgroup_barrier(mem_flags::mem_threadgroup);
          if (ch_q == 0) qa_ct0.load(q_sl);
          else if (ch_q == 1) qa_ct1.load(q_sl);
          else if (ch_q == 2) qa_ct2.load(q_sl);
          else qa_ct3.load(q_sl);
          simdgroup_barrier(mem_flags::mem_threadgroup);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }

      #pragma clang loop unroll(full)
      for (short i = 0; i < (OF_CAP / 2); ++i) of[i] = 0.0f;
      float max_s_tok = -FLT_MAX;
      float sum_s_tok = 0.0f;

      int b_id_lane = 0;
      int nvis_lane = 0;
      auto fetch_step_s = [&](int u0) {
        b_id_lane = 0;
        nvis_lane = 0;
        if (lane < 8u) {
          const int u = u0 + int(lane);
          if (u < nsel_tok) {
            b_id_lane = blocks[bl_off_tok + (long)u * bl_s2];
            nvis_lane = metal::clamp(tok_end_tok - b_id_lane * 4, 0, 4);
          } else if (u < U_tok) {
            b_id_lane = comp_tok;
            nvis_lane = ntail_tok;
          }
        }
      };
      uint krow[4], krow_next[4];
      char4 kv_pref[8];
      auto compute_krow_s = [&](thread uint dst[4]) {
        #pragma clang loop unroll(full)
        for (short r = 0; r < 4; ++r) {
          const int bid = simd_shuffle(b_id_lane, ushort((fm + 8 * r) >> 2));
          if constexpr (USE_BLK_KV) {
            dst[r] = (n_blk_k > 0) ? uint(metal::clamp(bid, 0, n_blk_k - 1)) : 0u;
          } else {
            dst[r] = (kL > 0) ? uint(metal::clamp(bid * 4 + (fm & 3), 0, kL - 1)) : 0u;
          }
        }
      };
      if (nsteps_tok > 0) {
        fetch_step_s(0);
        if constexpr (USE_PIPE) {
          compute_krow_s(krow_next);
          prefetch_kv_dir(kq_base_s, krow_next, 0, kv_pref);
        }
      }

      for (int step = 0; step < nsteps_tok; ++step) {
        const int cur_sb = step & 1;
        if constexpr (USE_PIPE) {
          #pragma clang loop unroll(full)
          for (short r = 0; r < 4; ++r) krow[r] = krow_next[r];
        } else {
          compute_krow_s(krow);
        }
        int col_b[2], nvis[2];
        #pragma clang loop unroll(full)
        for (short f = 0; f < 2; ++f) {
          const ushort src_u = ushort(4 * f + (fn >> 2));
          col_b[f] = simd_shuffle(b_id_lane, src_u);
          nvis[f] = simd_shuffle(nvis_lane, src_u);
        }
        const int cur_bid_lane = b_id_lane;
        if (step + 1 < nsteps_tok) {
          fetch_step_s((step + 1) * SB);
          if constexpr (USE_PIPE) compute_krow_s(krow_next);
        }

        float fac = 1.0f;
        float bs = 0.0f;
        {
          auto s_ct = qk_op.template get_destination_cooperative_tensor<
              metal::remove_addrspace_t<decltype(qa_ct0)>, metal::remove_addrspace_t<decltype(kb_ct)>, int32_t>();
          if constexpr (USE_UINT4_SINGLE) {
            #pragma clang loop unroll(full)
            for (short ch_64 = 0; ch_64 < 2; ++ch_64) {
              uint o2[4], o3[4];
              #pragma clang loop unroll(full)
              for (short r = 0; r < 4; ++r) {
                const uint4 kw = *(const device uint4*)(kq_base_s + (size_t)krow[r] * 256ul + (size_t)(ch_64 * 64));
                uint t_o0, t_o1;
                transpose_4x4(kw, t_o0, t_o1, o2[r], o3[r]);
                *(thread uint*)&kb_ct[0 * 16 + r * 4] = t_o0;
                *(thread uint*)&kb_ct[1 * 16 + r * 4] = t_o1;
              }
              if (ch_64 == 0) qk_op.run(qa_ct0, kb_ct, s_ct);
              else qk_op_acc.run(qa_ct2, kb_ct, s_ct);
              #pragma clang loop unroll(full)
              for (short r = 0; r < 4; ++r) {
                *(thread uint*)&kb_ct[0 * 16 + r * 4] = o2[r];
                *(thread uint*)&kb_ct[1 * 16 + r * 4] = o3[r];
              }
              if (ch_64 == 0) qk_op_acc.run(qa_ct1, kb_ct, s_ct);
              else qk_op_acc.run(qa_ct3, kb_ct, s_ct);
            }
          } else if constexpr (USE_PIPE) {
            if constexpr (K21_USE_19A) {
              pack_k_dir_64(kv_pref, 0);
              prefetch_kv_dir(kq_base_s, krow, 1, kv_pref);
              pack_k_dir_64(kv_pref, 1);
              prefetch_kv_dir(vq_base_s, krow, 0, kv_pref);
              qk_op.run(qa_ct0, kb_ct, s_ct);
            } else {
              #pragma clang loop unroll(full)
              for (short ch_k = 0; ch_k < N_CH; ++ch_k) {
                pack_k_dir(kv_pref);
                if (ch_k + 1 < N_CH) {
                  prefetch_kv_dir(kq_base_s, krow, ch_k + 1, kv_pref);
                } else {
                  prefetch_kv_dir(vq_base_s, krow, 0, kv_pref);
                }
                if (ch_k == 0) qk_op.run(qa_ct0, kb_ct, s_ct);
                else if (ch_k == 1) qk_op_acc.run(qa_ct1, kb_ct, s_ct);
                else if (ch_k == 2) qk_op_acc.run(qa_ct2, kb_ct, s_ct);
                else qk_op_acc.run(qa_ct3, kb_ct, s_ct);
              }
            }
          } else {
            #pragma clang loop unroll(full)
            for (short ch_k = 0; ch_k < N_CH; ++ch_k) {
              load_k_dir(kq_base_s, krow, ch_k);
              if (ch_k == 0) qk_op.run(qa_ct0, kb_ct, s_ct);
              else if (ch_k == 1) qk_op_acc.run(qa_ct1, kb_ct, s_ct);
              else if (ch_k == 2) qk_op_acc.run(qa_ct2, kb_ct, s_ct);
              else qk_op_acc.run(qa_ct3, kb_ct, s_ct);
            }
          }

          if constexpr (USE_FAST_SM) {
            constexpr bool USE_XCHG_I16 = (XCHG_I16 == 1) && (K21_NSG == 4);
            constexpr bool USE_XCHG_I32 = (XCHG_I16 == 2) && (K21_NSG == 4) && !K21_USE_S13;
            constexpr float XCHG_SCALE = 1.0f / 64.0f;
            constexpr float XCHG_INV = 64.0f;
            const int sb_idx = K21_USE_S13 ? 0 : cur_sb;
            if constexpr (K21_USE_S13 || USE_XCHG_I32) {
              if (step > 0) threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            if constexpr (USE_XCHG_I32) {
              threadgroup int32_t* mine_i = ((threadgroup int32_t*)xchg4_h_r[0]) + int(dh) * (32 * 16) + int(lane) * 16;
              *(threadgroup int4*)(mine_i + 0) = int4(s_ct[0], s_ct[1], s_ct[2], s_ct[3]);
              *(threadgroup int4*)(mine_i + 4) = int4(s_ct[8], s_ct[9], s_ct[10], s_ct[11]);
            } else if constexpr (USE_XCHG_I16) {
              threadgroup short* mine_s = (threadgroup short*)(xchg4_h_r[sb_idx][dh] + lane * 16);
              *(threadgroup short4*)(mine_s + 0) = short4((int4(s_ct[0], s_ct[1], s_ct[2], s_ct[3]) + 16) >> 5);
              *(threadgroup short4*)(mine_s + 4) = short4((int4(s_ct[8], s_ct[9], s_ct[10], s_ct[11]) + 16) >> 5);
            } else {
              threadgroup half* mine = (K21_NSG == 4)
                  ? (xchg4_h_r[sb_idx][dh] + lane * 16)
                  : (xchg_h_r[cur_sb][dh] + lane * 16);
              *(threadgroup half4*)(mine + 0) = half4(float4(s_ct[0], s_ct[1], s_ct[2], s_ct[3]) * XCHG_SCALE);
              *(threadgroup half4*)(mine + 4) = half4(float4(s_ct[8], s_ct[9], s_ct[10], s_ct[11]) * XCHG_SCALE);
            }
            if (dh == 0u && lane < 8u) {
              const int pos4 = cur_bid_lane * 4;
              float4 kv4 = float4(0.0f);
              if (pos4 + 3 < L_pad_k && ((reinterpret_cast<ulong>(ks_base + pos4) & 15ul) == 0ul)) {
                kv4 = *(const device float4*)(ks_base + pos4);
              } else {
                for (int jj = 0; jj < 4; ++jj) {
                  if (pos4 + jj < L_pad_k) kv4[jj] = ks_base[pos4 + jj];
                }
              }
              *(threadgroup float4*)(ks_t_r[sb_idx] + int(lane) * 4) = kv4;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float4 sc0, sc1;
            const int nv0 = nvis[0], nv1 = nvis[1];
            const float4 kv4_0 = *(const threadgroup float4*)(ks_t_r[sb_idx] + int(fn));
            const float4 kv4_1 = *(const threadgroup float4*)(ks_t_r[sb_idx] + 16 + int(fn));
            float4 sum0_v, sum1_v;
            float qs_eff = qs_sc_tok;
            if constexpr (USE_XCHG_I32) {
              const threadgroup int32_t* base_i = (const threadgroup int32_t*)xchg4_h_r[0];
              const threadgroup int32_t* p0 = base_i + ((int(dh) + 1) & 3) * (32 * 16) + int(lane) * 16;
              const threadgroup int32_t* p1 = base_i + ((int(dh) + 2) & 3) * (32 * 16) + int(lane) * 16;
              const threadgroup int32_t* p2 = base_i + ((int(dh) + 3) & 3) * (32 * 16) + int(lane) * 16;
              const int4 sum0_i = (int4(s_ct[0], s_ct[1], s_ct[2], s_ct[3]) + *(const threadgroup int4*)(p0 + 0))
                  + (*(const threadgroup int4*)(p1 + 0) + *(const threadgroup int4*)(p2 + 0));
              const int4 sum1_i = (int4(s_ct[8], s_ct[9], s_ct[10], s_ct[11]) + *(const threadgroup int4*)(p0 + 4))
                  + (*(const threadgroup int4*)(p1 + 4) + *(const threadgroup int4*)(p2 + 4));
              sum0_v = float4(sum0_i);
              sum1_v = float4(sum1_i);
            } else if constexpr (USE_XCHG_I16) {
              const threadgroup short* q0 = (const threadgroup short*)(xchg4_h_r[sb_idx][0] + lane * 16);
              const threadgroup short* q1 = (const threadgroup short*)(xchg4_h_r[sb_idx][1] + lane * 16);
              const threadgroup short* q2 = (const threadgroup short*)(xchg4_h_r[sb_idx][2] + lane * 16);
              const threadgroup short* q3 = (const threadgroup short*)(xchg4_h_r[sb_idx][3] + lane * 16);
              const int4 sum0_i = (int4(*(const threadgroup short4*)(q0 + 0)) + int4(*(const threadgroup short4*)(q1 + 0)))
                  + (int4(*(const threadgroup short4*)(q2 + 0)) + int4(*(const threadgroup short4*)(q3 + 0)));
              const int4 sum1_i = (int4(*(const threadgroup short4*)(q0 + 4)) + int4(*(const threadgroup short4*)(q1 + 4)))
                  + (int4(*(const threadgroup short4*)(q2 + 4)) + int4(*(const threadgroup short4*)(q3 + 4)));
              sum0_v = float4(sum0_i);
              sum1_v = float4(sum1_i);
              qs_eff = qs_sc_tok * 32.0f;
            } else if constexpr (K21_NSG == 4) {
              const threadgroup half* p0 = xchg4_h_r[sb_idx][(dh + 1) & 3] + lane * 16;
              const threadgroup half* p1 = xchg4_h_r[sb_idx][(dh + 2) & 3] + lane * 16;
              const threadgroup half* p2 = xchg4_h_r[sb_idx][(dh + 3) & 3] + lane * 16;
              sum0_v = float4(s_ct[0], s_ct[1], s_ct[2], s_ct[3])
                  + (float4(*(const threadgroup half4*)(p0 + 0)) + float4(*(const threadgroup half4*)(p1 + 0)) + float4(*(const threadgroup half4*)(p2 + 0))) * XCHG_INV;
              sum1_v = float4(s_ct[8], s_ct[9], s_ct[10], s_ct[11])
                  + (float4(*(const threadgroup half4*)(p0 + 4)) + float4(*(const threadgroup half4*)(p1 + 4)) + float4(*(const threadgroup half4*)(p2 + 4))) * XCHG_INV;
            } else if constexpr (USE_SYM_XCHG) {
              const threadgroup half* sg0_h = xchg_h_r[cur_sb][0] + lane * 16;
              const threadgroup half* sg1_h = xchg_h_r[cur_sb][1] + lane * 16;
              sum0_v = (float4(*(const threadgroup half4*)(sg0_h + 0)) + float4(*(const threadgroup half4*)(sg1_h + 0))) * XCHG_INV;
              sum1_v = (float4(*(const threadgroup half4*)(sg0_h + 4)) + float4(*(const threadgroup half4*)(sg1_h + 4))) * XCHG_INV;
            } else {
              const threadgroup half* peer_h = xchg_h_r[cur_sb][1 - dh] + lane * 16;
              sum0_v = float4(s_ct[0], s_ct[1], s_ct[2], s_ct[3]) + float4(*(const threadgroup half4*)(peer_h + 0)) * XCHG_INV;
              sum1_v = float4(s_ct[8], s_ct[9], s_ct[10], s_ct[11]) + float4(*(const threadgroup half4*)(peer_h + 4)) * XCHG_INV;
            }
            const float4 sc0_b = qs_eff * kv4_0;
            const float4 sc1_b = qs_eff * kv4_1;
            #pragma clang loop unroll(full)
            for (short j = 0; j < 4; ++j) {
              sc0[j] = (j < nv0) ? (sum0_v[j] * sc0_b[j]) : -INFINITY;
              sc1[j] = (j < nv1) ? (sum1_v[j] * sc1_b[j]) : -INFINITY;
            }
            const float4 m4 = max(sc0, sc1);
            float mb = max(max(m4[0], m4[1]), max(m4[2], m4[3]));
            mb = max(mb, simd_shuffle_xor(mb, ushort(1)));
            mb = max(mb, simd_shuffle_xor(mb, ushort(8)));
            const bool mb_ok = (mb > -1e30f);
            const float mn = max(max_s_tok, mb);
            fac = (max_s_tok == -FLT_MAX || mn == -FLT_MAX) ? 0.0f : fast::exp2(max_s_tok - mn);
            bs = (!mb_ok || mn == -FLT_MAX) ? 0.0f : fast::exp2(mb - mn);
            const float off = mb_ok ? (LOG127 - mb) : -100.0f;
            const float4 f0 = mb_ok ? float4(
                (0 < nv0) ? fast::exp2(sc0[0] + off) : 0.0f,
                (1 < nv0) ? fast::exp2(sc0[1] + off) : 0.0f,
                (2 < nv0) ? fast::exp2(sc0[2] + off) : 0.0f,
                (3 < nv0) ? fast::exp2(sc0[3] + off) : 0.0f) : float4(0.0f);
            const float4 f1 = mb_ok ? float4(
                (0 < nv1) ? fast::exp2(sc1[0] + off) : 0.0f,
                (1 < nv1) ? fast::exp2(sc1[1] + off) : 0.0f,
                (2 < nv1) ? fast::exp2(sc1[2] + off) : 0.0f,
                (3 < nv1) ? fast::exp2(sc1[3] + off) : 0.0f) : float4(0.0f);
            const int4 iq0 = metal::min(int4(metal::rint(f0)), int4(127));
            const int4 iq1 = metal::min(int4(metal::rint(f1)), int4(127));
            #pragma clang loop unroll(full)
            for (short j = 0; j < 4; ++j) {
              pa_ct[0 + j] = int8_t(iq0[j]);
              pa_ct[4 + j] = int8_t(0);
              pa_ct[8 + j] = int8_t(iq1[j]);
              pa_ct[12 + j] = int8_t(0);
            }
            const int4 r4 = iq0 + iq1;
            int rs_i = (r4[0] + r4[1]) + (r4[2] + r4[3]);
            rs_i += simd_shuffle_xor(rs_i, ushort(1));
            rs_i += simd_shuffle_xor(rs_i, ushort(8));
            max_s_tok = mn;
            sum_s_tok = fma(sum_s_tok, fac, float(rs_i) * bs);
          } else {
            {
              threadgroup int32_t* dst = xchg_s_db[cur_sb][dh] + lane * 8;
              #pragma clang loop unroll(full)
              for (short j = 0; j < 4; ++j) {
                dst[j] = s_ct[j];
                dst[4 + j] = s_ct[8 + j];
              }
            }
            float ks_v[2][4];
            #pragma clang loop unroll(full)
            for (short f = 0; f < 2; ++f) {
              const int nv = nvis[f];
              const int b0 = col_b[f] * 4;
              #pragma clang loop unroll(full)
              for (short j = 0; j < 4; ++j) {
                const bool ok = (j < nv);
                const int kp = (kL > 0) ? metal::clamp(b0 + j, 0, kL - 1) : 0;
                ks_v[f][j] = ok ? ks_base[kp] : 0.0f;
              }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const threadgroup int32_t* peer_i = xchg_s_db[cur_sb][1 - dh] + lane * 8;
            vec<float, 4> sc_v[2];
            #pragma clang loop unroll(full)
            for (short f = 0; f < 2; ++f) {
              const int nv = nvis[f];
              #pragma clang loop unroll(full)
              for (short j = 0; j < 4; ++j) {
                const int sum_qk = s_ct[8 * f + j] + peer_i[4 * f + j];
                sc_v[f][j] = (j < nv) ? float(sum_qk) * (qs_sc_tok * ks_v[f][j]) : -INFINITY;
              }
            }

            float mb = -INFINITY;
            #pragma clang loop unroll(full)
            for (short f = 0; f < 2; ++f) {
              mb = max(mb, max(max(sc_v[f][0], sc_v[f][1]), max(sc_v[f][2], sc_v[f][3])));
            }
            mb = max(mb, simd_shuffle_xor(mb, ushort(1)));
            mb = max(mb, simd_shuffle_xor(mb, ushort(8)));
            const float mn = max(max_s_tok, mb);
            fac = (max_s_tok == -FLT_MAX || mn == -FLT_MAX) ? 0.0f : fast::exp2(max_s_tok - mn);
            bs = (mb == -INFINITY || mn == -FLT_MAX) ? 0.0f : fast::exp2(mb - mn);
            const float off = LOG127 - mb;
            int rs_i = 0;
            #pragma clang loop unroll(full)
            for (short f = 0; f < 2; ++f) {
              #pragma clang loop unroll(full)
              for (short j = 0; j < 4; ++j) {
                const float v_sc = sc_v[f][j];
                const int p_q = (mb == -INFINITY || !metal::isfinite(v_sc))
                    ? 0
                    : metal::clamp(int(metal::rint(fast::exp2(v_sc + off))), 0, 127);
                rs_i += p_q;
                pa_ct[8 * f + j] = int8_t(p_q);
                pa_ct[8 * f + 4 + j] = int8_t(0);
              }
            }
            rs_i += simd_shuffle_xor(rs_i, ushort(1));
            rs_i += simd_shuffle_xor(rs_i, ushort(8));
            max_s_tok = mn;
            sum_s_tok = fma(sum_s_tok, fac, float(rs_i) * bs);
          }
        }

        {
          auto o_ct = pv_op.template get_destination_cooperative_tensor<
              metal::remove_addrspace_t<decltype(pa_ct)>, metal::remove_addrspace_t<decltype(vb_ct)>, int32_t>();
          if constexpr (USE_UINT4_SINGLE) {
            #pragma clang loop unroll(full)
            for (short ch_64 = 0; ch_64 < 2; ++ch_64) {
              uint o2[4], o3[4];
              #pragma clang loop unroll(full)
              for (short r = 0; r < 4; ++r) {
                const uint4 vw = *(const device uint4*)(vq_base_s + (size_t)krow[r] * 256ul + (size_t)(ch_64 * 64));
                uint t_o0, t_o1;
                transpose_4x4(vw, t_o0, t_o1, o2[r], o3[r]);
                const int r_base = (r >> 1) * 16 + (r & 1) * 4;
                *(thread uint*)&vb_ct[r_base + 0] = t_o0;
                *(thread uint*)&vb_ct[r_base + 8] = t_o1;
              }
              pv_op.run(pa_ct, vb_ct, o_ct);
              const short c0_base = ch_64 * 16;
              #pragma clang loop unroll(full)
              for (short j = 0; j < 4; ++j) {
                of[c0_base + j] = fma(of[c0_base + j], fac, float(o_ct[j]) * bs);
                of[c0_base + 4 + j] = fma(of[c0_base + 4 + j], fac, float(o_ct[8 + j]) * bs);
              }
              #pragma clang loop unroll(full)
              for (short r = 0; r < 4; ++r) {
                const int r_base = (r >> 1) * 16 + (r & 1) * 4;
                *(thread uint*)&vb_ct[r_base + 0] = o2[r];
                *(thread uint*)&vb_ct[r_base + 8] = o3[r];
              }
              pv_op.run(pa_ct, vb_ct, o_ct);
              const short c1_base = c0_base + 8;
              #pragma clang loop unroll(full)
              for (short j = 0; j < 4; ++j) {
                of[c1_base + j] = fma(of[c1_base + j], fac, float(o_ct[j]) * bs);
                of[c1_base + 4 + j] = fma(of[c1_base + 4 + j], fac, float(o_ct[8 + j]) * bs);
              }
            }
          } else if constexpr (USE_PIPE) {
            if constexpr (K21_USE_19A) {
              pack_v_dir_64(kv_pref, 0);
              prefetch_kv_dir(vq_base_s, krow, 1, kv_pref);
              pack_v_dir_64(kv_pref, 1);
              if (step + 1 < nsteps_tok) {
                prefetch_kv_dir(kq_base_s, krow_next, 0, kv_pref);
              }
              pv_op.run(pa_ct, vb_ct, o_ct);
              #pragma clang loop unroll(full)
              for (short ch = 0; ch < 4; ++ch) {
                #pragma clang loop unroll(full)
                for (short j = 0; j < 4; ++j) {
                  of[ch * 4 + j] = fma(of[ch * 4 + j], fac, float(o_ct[ch * 8 + j]) * bs);
                }
              }
            } else {
              #pragma clang loop unroll(full)
              for (short ch_v = 0; ch_v < N_CH; ++ch_v) {
                pack_v_dir(kv_pref);
                if (ch_v + 1 < N_CH) {
                  prefetch_kv_dir(vq_base_s, krow, ch_v + 1, kv_pref);
                } else if (step + 1 < nsteps_tok) {
                  prefetch_kv_dir(kq_base_s, krow_next, 0, kv_pref);
                }
                pv_op.run(pa_ct, vb_ct, o_ct);
                #pragma clang loop unroll(full)
                for (short j = 0; j < 4; ++j) {
                  of[ch_v * 8 + j] = fma(of[ch_v * 8 + j], fac, float(o_ct[j]) * bs);
                  of[ch_v * 8 + 4 + j] = fma(of[ch_v * 8 + 4 + j], fac, float(o_ct[8 + j]) * bs);
                }
              }
            }
          } else {
            #pragma clang loop unroll(full)
            for (short ch_v = 0; ch_v < N_CH; ++ch_v) {
              load_v_dir(vq_base_s, krow, ch_v);
              pv_op.run(pa_ct, vb_ct, o_ct);
              #pragma clang loop unroll(full)
              for (short j = 0; j < 4; ++j) {
                of[ch_v * 8 + j] = fma(of[ch_v * 8 + j], fac, float(o_ct[j]) * bs);
                of[ch_v * 8 + 4 + j] = fma(of[ch_v * 8 + 4 + j], fac, float(o_ct[8 + j]) * bs);
              }
            }
          }
        }
      }

      const float rr = (sum_s_tok > 0.0f) ? (1.0f / (127.0f * sum_s_tok)) : 0.0f;
      const device float* vm_ptr = vm + (size_t)kvh * vm_strides[1] + (size_t)(dh * DH_DIM_P) * vm_strides[2];
      device T* o_ptr = (device T*)out + ((long)h0 * (long)qL + (long)q_tok) * D + dh * DH_DIM_P;
      #pragma clang loop unroll(full)
      for (short ch = 0; ch < 2 * N_CH; ++ch) {
        const int col = ch * 16 + int(fn);
        vec<T, 4> w_out;
        #pragma clang loop unroll(full)
        for (short j = 0; j < 4; ++j) {
          const float vm_c = metal::max(vm_ptr[(size_t)(col + j) * vm_strides[2]], 1e-20f);
          w_out[j] = T(of[ch * 4 + j] * (vm_c * rr));
        }
        *(device vec<T, 4>*)(o_ptr + col) = w_out;
      }
    };

    run_single_query(t0, c0, tok_end0, ntail0, nsel0, bl_off0, qs0_sc);
    if (has1) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
      run_single_query(t1, c1, tok_end1, ntail1, nsel1, bl_off1, qs1_sc);
    }
  }
} else {
#define sh (k21_s0.sh)
#define uni (k21_s0.uni)
#define ks_t (k21_s0.ks_t)
#define kvis (k21_s0.kvis)
#define kpos_t (k21_s0.kpos_t)
#define sg_tot (k21_s0.sg_tot)

// Hoist Q_Q [16, 64] (rows 0..7 = t0, rows 8..15 = t1) per simdgroup dh ONCE into cooperative tensor registers.
{
  const int qr = int(lane >> 1);
  const int chunk = int(lane & 1) * 32;
  if (qr < 8 || has1) {
    const int hq_r = kvh * 8 + (qr & 7);
    const int q_tok = (qr < 8) ? t0 : t1;
    const size_t qoff = ((size_t)hq_r * (size_t)qL + (size_t)q_tok) * 256ul + (size_t)(dh * DH_DIM + chunk);
    #pragma clang loop unroll(full)
    for (int c = 0; c < 2; ++c) {
      *(threadgroup uint4*)(sh.q[dh] + qr * DH_DIM + chunk + c * 16) = *(const device uint4*)(q_q + qoff + size_t(c * 16));
    }
  } else {
    #pragma clang loop unroll(full)
    for (int c = 0; c < 2; ++c) {
      *(threadgroup uint4*)(sh.q[dh] + qr * DH_DIM + chunk + c * 16) = uint4(0);
    }
  }
}
simdgroup_barrier(mem_flags::mem_threadgroup);

constexpr auto qk_desc = mpp::tensor_ops::matmul2d_descriptor(
    16, 32, DH_DIM, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
mpp::tensor_ops::matmul2d<qk_desc, metal::execution_simdgroup> qk_op;
tensor<threadgroup int8_t, extents<int, DH_DIM, 16>, tensor_inline> Qt(
    sh.q[dh], extents<int, DH_DIM, 16>(), array<int, 2>({1, DH_DIM}));
tensor<threadgroup int8_t, extents<int, DH_DIM, 32>, tensor_inline> Kt(
    sh.kv + dh * 2048, extents<int, DH_DIM, 32>(), array<int, 2>({1, DH_DIM}));
auto q_sl = Qt.template slice<DH_DIM, 16>(0, 0);
auto k_sl = Kt.template slice<DH_DIM, 32>(0, 0);
auto qa_ct = qk_op.template get_left_input_cooperative_tensor<int8_t, int8_t, int32_t>();
qa_ct.load(q_sl);
threadgroup_barrier(mem_flags::mem_threadgroup);
auto s_ct = qk_op.template get_destination_cooperative_tensor<
    metal::remove_addrspace_t<decltype(qa_ct)>, decltype(k_sl), int32_t>();

constexpr auto pv_desc = mpp::tensor_ops::matmul2d_descriptor(
    16, DH_DIM, PV_K, false, false, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
mpp::tensor_ops::matmul2d<pv_desc, metal::execution_simdgroup> pv_op;
tensor<threadgroup int8_t, extents<int, DH_DIM, 32>, tensor_inline> Vt(
    sh.kv + dh * 2048, extents<int, DH_DIM, 32>(), array<int, 2>({1, DH_DIM}));
auto v_sl = Vt.template slice<DH_DIM, 32>(0, 0);
auto pa_ct = pv_op.template get_left_input_cooperative_tensor<int8_t, int8_t, int32_t>();
auto o_ct = pv_op.template get_destination_cooperative_tensor<
    metal::remove_addrspace_t<decltype(pa_ct)>, decltype(v_sl), int32_t>();

float of[OC];
#pragma clang loop unroll(full)
for (short i = 0; i < OC; ++i) of[i] = 0.0f;
float max_s[2] = {-FLT_MAX, -FLT_MAX};
float sum_s[2] = {0.0f, 0.0f};

const size_t kq_head_base = (size_t)kvh * (size_t)kL * 256ul + (size_t)(dh * DH_DIM);
const size_t ks_head_base = (size_t)kvh * (size_t)kL;

int ia = 0;
int ib = 0;
while (ia < LA || ib < LB) {
  const int nsel_a_rem = metal::max(0, nsel0 - ia);
  const int nsel_b_rem = metal::max(0, nsel1 - ib);
  const int nsel_a_load = metal::min(CHUNK_CAP, nsel_a_rem);
  const int nsel_b_load = metal::min(CHUNK_CAP, nsel_b_rem);
  const int na_max = metal::min(CHUNK_CAP, LA - ia);
  const int nb_max = metal::min(CHUNK_CAP, LB - ib);

  for (int i = tid; i < nsel_a_load; i += 128) {
    sh.merge.blk_tmp[0][i] = blocks[bl_off0 + (long)(ia + i) * bl_s2];
  }
  for (int j = tid; j < nsel_b_load; j += 128) {
    sh.merge.blk_tmp[1][j] = blocks[bl_off1 + (long)(ib + j) * bl_s2];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  auto ea = [&](int i) -> int { return i < nsel_a_load ? sh.merge.blk_tmp[0][i] : c0; };
  auto eb = [&](int j) -> int { return j < nsel_b_load ? sh.merge.blk_tmp[1][j] : c1; };

  int la_c = na_max;
  int lb_c = nb_max;
  if constexpr (TOPK_CAP > CHUNK_CAP) {
    const int next_a = (ia + CHUNK_CAP < LA)
        ? ((ia + CHUNK_CAP < nsel0) ? blocks[bl_off0 + (long)(ia + CHUNK_CAP) * bl_s2] : c0)
        : 0x7fffffff;
    const int next_b = (ib + CHUNK_CAP < LB)
        ? ((ib + CHUNK_CAP < nsel1) ? blocks[bl_off1 + (long)(ib + CHUNK_CAP) * bl_s2] : c1)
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

  auto lowA = [&](int x) -> int {
    int lo = 0, hi = la_c;
    while (lo < hi) {
      const int m = (lo + hi) >> 1;
      if (ea(m) < x) lo = m + 1; else hi = m;
    }
    return lo;
  };
  auto lowB = [&](int x) -> int {
    int lo = 0, hi = lb_c;
    while (lo < hi) {
      const int m = (lo + hi) >> 1;
      if (eb(m) < x) lo = m + 1; else hi = m;
    }
    return lo;
  };

  constexpr int RUN = 5; // 128 * 5 = 640 >= 513
  const int j0 = tid * RUN;
  uint dup = 0u;
  int cnt = 0;
  for (int r = 0; r < RUN && j0 + r < lb_c; ++r) {
    const int x = eb(j0 + r);
    const int l = lowA(x);
    if (l < la_c && ea(l) == x) {
      dup |= (1u << r);
      ++cnt;
    }
  }
  int pre = simd_prefix_exclusive_sum(cnt);
  const int tot = simd_sum(cnt);
  if (lane == 0) sg_tot[dh] = tot;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  int sg_off = 0;
  for (int s = 0; s < int(dh); ++s) sg_off += sg_tot[s];
  pre += sg_off;
  const int dups = sg_tot[0] + sg_tot[1] + sg_tot[2] + sg_tot[3];
  for (int r = 0; r < RUN && j0 + r < lb_c; ++r) {
    sh.merge.dpre[j0 + r] = ushort(pre);
    pre += int((dup >> r) & 1u);
  }
  if (tid == 0) sh.merge.dpre[lb_c] = ushort(dups);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (int i = tid; i < la_c; i += 128) {
    const int x = ea(i);
    const int l = lowB(x);
    const bool both = l < lb_c && eb(l) == x;
    const uint n0 = uint(metal::clamp(tok_end0 - x * 4, 0, 4));
    const uint n1 = both ? uint(metal::clamp(tok_end1 - x * 4, 0, 4)) : 0u;
    uni[i + l - int(sh.merge.dpre[l])] = uint(x) | (n0 << 24) | (n1 << 27);
  }
  for (int j = tid; j < lb_c; j += 128) {
    const int x = eb(j);
    const int l = lowA(x);
    if (l < la_c && ea(l) == x) continue;
    const uint n1 = uint(metal::clamp(tok_end1 - x * 4, 0, 4));
    uni[j - int(sh.merge.dpre[j]) + l] = uint(x) | (n1 << 27);
  }
  const int U = la_c + lb_c - dups;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  ia += la_c;
  ib += lb_c;

  const int nsteps = (U + SB - 1) / SB;
  if (nsteps == 0) {
    if (la_c == 0 && lb_c == 0) break;
    continue;
  }

  auto load_kpos_pass = [&](int step_idx, int p) -> int {
    const int tok = p * 8 + int(lane >> 2);
    const int u = step_idx * SB + (tok >> 2);
    const int j = tok & 3;
    int k_pos = 0;
    if (kL > 0 && u < U) {
      const int b_id = int(uni[u] & 0xFFFFFFu);
      k_pos = metal::clamp(b_id * 4 + j, 0, kL - 1);
    }
    return k_pos;
  };

  uint4 k_pref[4];
  {
    const int c_off = int(lane & 3) * 16;
    #pragma clang loop unroll(full)
    for (int p = 0; p < 4; ++p) {
      const int kp = load_kpos_pass(0, p);
      k_pref[p] = *(const device uint4*)(k_q + kq_head_base + (size_t)kp * 256ul + (size_t)c_off);
    }
  }
  if (dh == 0u) {
    const int u = int(lane >> 2);
    const int j = int(lane & 3);
    int k_pos = 0;
    uchar vis_mask = 0;
    if (kL > 0 && u < U) {
      const uint e = uni[u];
      const int b_id = int(e & 0xFFFFFFu);
      const int n0 = int((e >> 24) & 7u);
      const int n1 = int((e >> 27) & 7u);
      const int raw = b_id * 4 + j;
      if (raw >= 0 && raw < kL) {
        if (j < n0) vis_mask |= 1;
        if (has1 && j < n1) vis_mask |= 2;
      }
      k_pos = metal::clamp(raw, 0, kL - 1);
    }
    ks_t[0][lane] = (vis_mask != 0) ? k_s[ks_head_base + (size_t)k_pos] : 0.0f;
    kvis[0][lane] = vis_mask;
    kpos_t[0][lane] = k_pos;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (int step = 0; step < nsteps; ++step) {
    const int cur_sb = step & 1;
    const int next_sb = cur_sb ^ 1;
    const bool has_next = (step + 1) < nsteps;
    {
      const int c_off = int(lane & 3) * 16;
      #pragma clang loop unroll(full)
      for (int p = 0; p < 4; ++p) {
        const int tok = p * 8 + int(lane >> 2);
        *(threadgroup uint4*)(sh.kv + dh * 2048 + tok * DH_DIM + c_off) = k_pref[p];
      }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    uint4 v_pref[4];
    {
      const int c_off = int(lane & 3) * 16;
      #pragma clang loop unroll(full)
      for (int p = 0; p < 4; ++p) {
        const int vp = kpos_t[cur_sb][p * 8 + int(lane >> 2)];
        v_pref[p] = *(const device uint4*)(v_q + kq_head_base + (size_t)vp * 256ul + (size_t)c_off);
      }
    }
    int k_pos_n = 0;
    uchar vis_mask_n = 0;
    float ks_n = 0.0f;
    if (dh == 0u && has_next) {
      const int u = (step + 1) * SB + int(lane >> 2);
      const int j = int(lane & 3);
      if (kL > 0 && u < U) {
        const uint e = uni[u];
        const int b_id = int(e & 0xFFFFFFu);
        const int n0 = int((e >> 24) & 7u);
        const int n1 = int((e >> 27) & 7u);
        const int raw = b_id * 4 + j;
        if (raw >= 0 && raw < kL) {
          if (j < n0) vis_mask_n |= 1;
          if (has1 && j < n1) vis_mask_n |= 2;
        }
        k_pos_n = metal::clamp(raw, 0, kL - 1);
      }
      ks_n = (vis_mask_n != 0) ? k_s[ks_head_base + (size_t)k_pos_n] : 0.0f;
    }

    qk_op.run(qa_ct, k_sl, s_ct);

    simdgroup_barrier(mem_flags::mem_threadgroup);
    {
      threadgroup int32_t* mine = sh.xchg[dh] + lane * 16;
      #pragma clang loop unroll(full)
      for (short i = 0; i < 16; ++i) mine[i] = s_ct[i];
    }
    if (dh == 0u && has_next) {
      ks_t[next_sb][lane] = ks_n;
      kvis[next_sb][lane] = vis_mask_n;
      kpos_t[next_sb][lane] = k_pos_n;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    vec<float, 8> sc_v[2];
    const threadgroup int32_t* x0 = sh.xchg[0] + lane * 16;
    const threadgroup int32_t* x1 = sh.xchg[1] + lane * 16;
    const threadgroup int32_t* x2 = sh.xchg[2] + lane * 16;
    const threadgroup int32_t* x3 = sh.xchg[3] + lane * 16;
    #pragma clang loop unroll(full)
    for (short f = 0; f < 2; ++f) {
      const int col_base = (f == 0) ? fn : (fn + 16);
      #pragma clang loop unroll(full)
      for (short j = 0; j < 4; ++j) {
        const int col = col_base + j;
        const uchar vm_col = kvis[cur_sb][col];
        const float ks_v = ks_t[cur_sb][col];
        const int idx0 = 8 * f + j;
        const int idx1 = 8 * f + 4 + j;
        const int sum0 = x0[idx0] + x1[idx0] + x2[idx0] + x3[idx0];
        const int sum1 = x0[idx1] + x1[idx1] + x2[idx1] + x3[idx1];
        sc_v[f][j] = ((vm_col & 1) != 0) ? float(sum0) * (qs0_sc * ks_v) : -INFINITY;
        sc_v[f][4 + j] = ((vm_col & 2) != 0) ? float(sum1) * (qs1_sc * ks_v) : -INFINITY;
      }
    }

    float fac[2] = {1.0f, 1.0f};
    float bs[2] = {0.0f, 0.0f};
    #pragma clang loop unroll(full)
    for (short i = 0; i < 2; ++i) {
      float mb = -INFINITY;
      #pragma clang loop unroll(full)
      for (short f = 0; f < 2; ++f) {
        mb = max(mb, max(max(sc_v[f][4 * i], sc_v[f][4 * i + 1]), max(sc_v[f][4 * i + 2], sc_v[f][4 * i + 3])));
      }
      mb = max(mb, simd_shuffle_xor(mb, ushort(1)));
      mb = max(mb, simd_shuffle_xor(mb, ushort(8)));
      const float mn = max(max_s[i], mb);
      fac[i] = (max_s[i] == -FLT_MAX || mn == -FLT_MAX) ? 0.0f : fast::exp2(max_s[i] - mn);
      bs[i] = (mb == -INFINITY || mn == -FLT_MAX) ? 0.0f : fast::exp2(mb - mn);
      const float off = LOG127 - mb;
      int rs_i = 0;
      #pragma clang loop unroll(full)
      for (short f = 0; f < 2; ++f) {
        #pragma clang loop unroll(full)
        for (short j = 0; j < 4; ++j) {
          const float v_sc = sc_v[f][4 * i + j];
          const int p_q = (mb == -INFINITY || !metal::isfinite(v_sc))
              ? 0
              : metal::clamp(int(metal::rint(fast::exp2(v_sc + off))), 0, 127);
          rs_i += p_q;
          pa_ct[8 * f + 4 * i + j] = int8_t(p_q);
        }
      }
      rs_i += simd_shuffle_xor(rs_i, ushort(1));
      rs_i += simd_shuffle_xor(rs_i, ushort(8));
      max_s[i] = mn;
      sum_s[i] = fma(sum_s[i], fac[i], float(rs_i) * bs[i]);
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    {
      const int c_off = int(lane & 3) * 16;
      #pragma clang loop unroll(full)
      for (int p = 0; p < 4; ++p) {
        const int tok = p * 8 + int(lane >> 2);
        *(threadgroup uint4*)(sh.kv + dh * 2048 + tok * DH_DIM + c_off) = v_pref[p];
      }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    if (has_next) {
      const int c_off = int(lane & 3) * 16;
      #pragma clang loop unroll(full)
      for (int p = 0; p < 4; ++p) {
        const int kp = kpos_t[next_sb][p * 8 + int(lane >> 2)];
        k_pref[p] = *(const device uint4*)(k_q + kq_head_base + (size_t)kp * 256ul + (size_t)c_off);
      }
    }

    pv_op.run(pa_ct, v_sl, o_ct);

    #pragma clang loop unroll(full)
    for (short g = 0; g < OC; ++g) {
      const short sl = (g >> 2) & 1;
      of[g] = fma(of[g], fac[sl], float(o_ct[g]) * bs[sl]);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (ia < LA || ib < LB) threadgroup_barrier(mem_flags::mem_threadgroup);
}

const device float* vm_ptr = vm + (size_t)kvh * vm_strides[1] + (size_t)(dh * DH_DIM) * vm_strides[2];
#pragma clang loop unroll(full)
for (short i = 0; i < 2; ++i) {
  if (i == 1 && !has1) continue;
  const float rr = (sum_s[i] > 0.0f) ? (1.0f / (127.0f * sum_s[i])) : 0.0f;
  const int t_out = (i == 0) ? t0 : t1;
  device T* o_ptr = (device T*)out + ((long)h0 * (long)qL + (long)t_out) * D + dh * DH_DIM;
  #pragma clang loop unroll(full)
  for (short ch = 0; ch < 4; ++ch) {
    const int col = ch * 16 + int(fn);
    vec<T, 4> w_out;
    #pragma clang loop unroll(full)
    for (short j = 0; j < 4; ++j) {
      const float vm_c = metal::max(vm_ptr[(size_t)(col + j) * vm_strides[2]], 1e-20f);
      w_out[j] = T(of[ch * 8 + 4 * i + j] * (vm_c * rr));
    }
    *(device vec<T, 4>*)(o_ptr + col) = w_out;
  }
}
}
#undef sh
#undef uni
#undef ks_t
#undef kvis
#undef kpos_t
#undef sg_tot
}

#elif QSA_KERNEL == 22

// Fused K-mean partial sum + V-absmax partial reduction for [1, KVH, kL, 256] (possibly strided).
// Grid: (n_splits * 32, KVH * 2 * 8, 1), TG: (32, 8, 1). Output part: [2, KVH, n_splits, 256] f32.
const int KVH = k_shape[1];
const int kL = params[0];
const int n_splits = params[1];
const int sp = int(threadgroup_position_in_grid.x);
const int yk = int(threadgroup_position_in_grid.y);
const int lane = int(thread_position_in_threadgroup.x);
const int sg = int(thread_position_in_threadgroup.y);
if (sp >= n_splits || yk >= 2 * KVH) return;

const bool is_v = (yk >= KVH);
const int kvh = is_v ? (yk - KVH) : yk;
const int l_per_sp = (kL + n_splits - 1) / n_splits;
const int l_beg = sp * l_per_sp;
const int l_end = metal::min(l_beg + l_per_sp, kL);
const int d0 = lane * 8;

const device T* src = is_v ? v : k;
const size_t s1 = is_v ? (size_t)v_strides[1] : (size_t)k_strides[1];
const size_t s2 = is_v ? (size_t)v_strides[2] : (size_t)k_strides[2];
const size_t s3 = is_v ? (size_t)v_strides[3] : (size_t)k_strides[3];
const size_t base = (size_t)kvh * s1;
const bool vec_ok = (s3 == 1) && ((reinterpret_cast<ulong>(src) & 15ul) == 0) &&
    ((s1 & 7ul) == 0) && ((s2 & 7ul) == 0);

float acc[8];
#pragma clang loop unroll(full)
for (int i = 0; i < 8; ++i) acc[i] = 0.0f;

for (int l = l_beg + sg; l < l_end; l += 8) {
  const size_t row_off = base + (size_t)l * s2;
  if (vec_ok) {
    const vec<T, 8> xv = *(const device vec<T, 8>*)(src + row_off + d0);
    if (is_v) {
      #pragma clang loop unroll(full)
      for (int i = 0; i < 8; ++i) acc[i] = metal::max(acc[i], metal::fabs(float(xv[i])));
    } else {
      #pragma clang loop unroll(full)
      for (int i = 0; i < 8; ++i) acc[i] += float(xv[i]);
    }
  } else {
    if (is_v) {
      #pragma clang loop unroll(full)
      for (int i = 0; i < 8; ++i) acc[i] = metal::max(acc[i], metal::fabs(float(src[row_off + (size_t)(d0 + i) * s3])));
    } else {
      #pragma clang loop unroll(full)
      for (int i = 0; i < 8; ++i) acc[i] += float(src[row_off + (size_t)(d0 + i) * s3]);
    }
  }
}

threadgroup float sm[8][256];
#pragma clang loop unroll(full)
for (int i = 0; i < 8; ++i) sm[sg][d0 + i] = acc[i];
threadgroup_barrier(mem_flags::mem_threadgroup);

const int col = sg * 32 + lane;
float res = sm[0][col];
if (is_v) {
  #pragma clang loop unroll(full)
  for (int r = 1; r < 8; ++r) res = metal::max(res, sm[r][col]);
} else {
  #pragma clang loop unroll(full)
  for (int r = 1; r < 8; ++r) res += sm[r][col];
}
part[((size_t)yk * (size_t)n_splits + (size_t)sp) * 256ul + (size_t)col] = res;

#elif QSA_KERNEL == 23

// Merge K-mean partial sums and V-absmax partials into [1, KVH, 256] f32 each.
// Grid: (256, KVH, 1), TG: (256, 1, 1).
const int KVH = part_shape[1];
const int kL = params[0];
const int n_splits = params[1];
const int col = int(thread_position_in_threadgroup.x);
const int kvh = int(threadgroup_position_in_grid.y);
if (kvh >= KVH || col >= 256) return;

const size_t k_off = (size_t)kvh * (size_t)n_splits * 256ul + (size_t)col;
const size_t v_off = ((size_t)KVH + (size_t)kvh) * (size_t)n_splits * 256ul + (size_t)col;
float k_sum = 0.0f;
float v_mx = 0.0f;
for (int sp = 0; sp < n_splits; ++sp) {
  k_sum += part[k_off + (size_t)sp * 256ul];
  v_mx = metal::max(v_mx, part[v_off + (size_t)sp * 256ul]);
}
const size_t out_off = (size_t)kvh * 256ul + (size_t)col;
k_mu[out_off] = k_sum / float(metal::max(kL, 1));
vm[out_off] = v_mx;

#elif QSA_KERNEL == 24

// Fused K+V INT8 quantization (D=256) for possibly-strided KV caches [1, KVH, kL, 256].
// Grid: (256 * ceil(KVH * L_pad / 8), 1, 1), TG: (256, 1, 1) -> 8 SGs/TG, 1 SG per (h, l) row.
// Inputs: k [1, KVH, kL, 256] T, v [1, KVH, kL, 256] T, k_mu [1, KVH, 256] f32, vm [1, KVH, 256] f32.
// Outputs: kq, ks, vq (flat [1, KVH, kL, 256] when BLK_KV==0, or [KVH, n_blk, 8, 4, 32] when BLK_KV!=0).
const int KVH = k_shape[1];
const int L = k_shape[2];
const int n_blk = (L + 3) >> 2;
const int L_pad = (BLK_KV != 0) ? (n_blk * 4) : L;
const int r = int(thread_position_in_grid.x) / 32;
if (r >= KVH * L_pad) return;
const int h = r / L_pad;
const int l = r - h * L_pad;
const uint lane = thread_index_in_simdgroup;
const int c0 = int(lane) * 8;
const size_t blk_sub = (BLK_KV != 0 && BLK_KV_VEC != 0)
    ? (size_t)((((lane & 1u) << 1) | ((lane >> 1) & 1u)) * 8u)
    : (size_t)((lane & 3u) * 8u);
const size_t blk_off = (BLK_KV != 0)
    ? (((size_t)h * (size_t)n_blk + (size_t)(l >> 2)) * 1024ul + (size_t)(lane >> 2) * 128ul + (size_t)(l & 3) * 32ul + blk_sub)
    : ((size_t)r * 256ul + (size_t)c0);
if (l >= L) {
  *(device uint2*)(kq + blk_off) = uint2(0u, 0u);
  *(device uint2*)(vq + blk_off) = uint2(0u, 0u);
  if (lane == 0u) ks[r] = 0.0f;
  return;
}

auto pack_blk_kv_vec = [&](char4 q0, char4 q1) -> uint2 {
  const uint u0 = as_type<uint>(q0);
  const uint u1 = as_type<uint>(q1);
  if constexpr (BLK_KV != 0 && BLK_KV_VEC != 0) {
    const bool hi = (lane & 2u) != 0u;
    const uint peer = simd_shuffle_xor(hi ? u0 : u1, ushort(2));
    return hi ? uint2(peer, u1) : uint2(u0, peer);
  }
  return uint2(u0, u1);
};

const device float* mu_ptr = k_mu + (size_t)h * k_mu_strides[1];
const size_t mu_s2 = (size_t)k_mu_strides[2];
const float4 mu0 = (mu_s2 == 1ul && ((reinterpret_cast<ulong>(mu_ptr + c0)) & 15ul) == 0ul)
    ? *(const device float4*)(mu_ptr + c0)
    : float4(mu_ptr[(size_t)(c0 + 0) * mu_s2], mu_ptr[(size_t)(c0 + 1) * mu_s2],
             mu_ptr[(size_t)(c0 + 2) * mu_s2], mu_ptr[(size_t)(c0 + 3) * mu_s2]);
const float4 mu1 = (mu_s2 == 1ul && ((reinterpret_cast<ulong>(mu_ptr + c0 + 4)) & 15ul) == 0ul)
    ? *(const device float4*)(mu_ptr + c0 + 4)
    : float4(mu_ptr[(size_t)(c0 + 4) * mu_s2], mu_ptr[(size_t)(c0 + 5) * mu_s2],
             mu_ptr[(size_t)(c0 + 6) * mu_s2], mu_ptr[(size_t)(c0 + 7) * mu_s2]);

const size_t k_off = (size_t)h * k_strides[1] + (size_t)l * k_strides[2];
const long sk_d = k_strides[3];
float4 kx0, kx1;
if (sk_d == 1 && ((reinterpret_cast<ulong>(k + k_off + c0)) & 7ul) == 0ul) {
  kx0 = float4(*(const device vec<T, 4>*)(k + k_off + c0));
  kx1 = float4(*(const device vec<T, 4>*)(k + k_off + c0 + 4));
} else {
  for (int i = 0; i < 4; ++i) {
    kx0[i] = float(k[k_off + (size_t)(c0 + i) * sk_d]);
    kx1[i] = float(k[k_off + (size_t)(c0 + 4 + i) * sk_d]);
  }
}
const float4 ky0 = kx0 - mu0;
const float4 ky1 = kx1 - mu1;
const float4 ka0 = metal::fabs(ky0);
const float4 ka1 = metal::fabs(ky1);
float amax = metal::max(
    metal::max(metal::max(ka0.x, ka0.y), metal::max(ka0.z, ka0.w)),
    metal::max(metal::max(ka1.x, ka1.y), metal::max(ka1.z, ka1.w)));
amax = simd_max(amax);
const float ksc = metal::max(amax, 1e-20f) / 127.0f;
const char4 kq0 = char4(metal::clamp(int4(metal::rint(ky0 / ksc)), int4(-127), int4(127)));
const char4 kq1 = char4(metal::clamp(int4(metal::rint(ky1 / ksc)), int4(-127), int4(127)));
*(device uint2*)(kq + blk_off) = pack_blk_kv_vec(kq0, kq1);
if (lane == 0u) ks[r] = ksc;

const device float* vm_ptr = vm + (size_t)h * vm_strides[1];
const size_t vm_s2 = (size_t)vm_strides[2];
const float4 sc0 = float4(
    metal::max(vm_ptr[(size_t)(c0 + 0) * vm_s2], 1e-20f),
    metal::max(vm_ptr[(size_t)(c0 + 1) * vm_s2], 1e-20f),
    metal::max(vm_ptr[(size_t)(c0 + 2) * vm_s2], 1e-20f),
    metal::max(vm_ptr[(size_t)(c0 + 3) * vm_s2], 1e-20f)) / 127.0f;
const float4 sc1 = float4(
    metal::max(vm_ptr[(size_t)(c0 + 4) * vm_s2], 1e-20f),
    metal::max(vm_ptr[(size_t)(c0 + 5) * vm_s2], 1e-20f),
    metal::max(vm_ptr[(size_t)(c0 + 6) * vm_s2], 1e-20f),
    metal::max(vm_ptr[(size_t)(c0 + 7) * vm_s2], 1e-20f)) / 127.0f;

const size_t v_off = (size_t)h * v_strides[1] + (size_t)l * v_strides[2];
const long sv_d = v_strides[3];
float4 vx0, vx1;
if (sv_d == 1 && ((reinterpret_cast<ulong>(v + v_off + c0)) & 7ul) == 0ul) {
  vx0 = float4(*(const device vec<T, 4>*)(v + v_off + c0));
  vx1 = float4(*(const device vec<T, 4>*)(v + v_off + c0 + 4));
} else {
  for (int i = 0; i < 4; ++i) {
    vx0[i] = float(v[v_off + (size_t)(c0 + i) * sv_d]);
    vx1[i] = float(v[v_off + (size_t)(c0 + 4 + i) * sv_d]);
  }
}
const char4 vq0 = char4(metal::clamp(int4(metal::rint(vx0 / sc0)), int4(-127), int4(127)));
const char4 vq1 = char4(metal::clamp(int4(metal::rint(vx1 / sc1)), int4(-127), int4(127)));
*(device uint2*)(vq + blk_off) = pack_blk_kv_vec(vq0, vq1);

#elif QSA_KERNEL == 25

// 4-token grouped 32x32 NAX INT8 QK + Hoisted Q + INT8 PV sparse flash-attention prefill (hd=256, ratio=4, gqa=8).
// Inputs: q_q [1, hq, qL, 256] int8, q_s [hq * qL] f32, k_q [1, hkv, kL, 256] int8, k_s [hkv * kL] f32,
//         v_q [1, hkv, kL, 256] int8, vm [1, hkv, 256] f32, blocks [1, qL, KB] int32, params [8] int32.
// Grid: (((qL + 3) / 4) * K25_NSG * 32, hkv, 1), TG: (K25_NSG * 32, 1, 1) (K25_NSG in {2, 4}; default 4).
// Rows 0..7 = t0's 8 heads, 8..15 = t1's 8 heads, 16..23 = t2's 8 heads, 24..31 = t3's 8 heads.
static_assert(K25_NSG == 2 || K25_NSG == 4, "K25_NSG must be 2 or 4");
constexpr int D = 256;
constexpr int DH_DIM = D / K25_NSG;
constexpr int SB = 8;
constexpr int PV_K = 32;
constexpr int N_QK = DH_DIM / 64;
constexpr int N_PV = DH_DIM / 32;
constexpr int OF_CAP = N_PV * 32;
constexpr int CAP_R = 256;
constexpr int NT = K25_NSG * 32;
constexpr float LOG127 = 6.98868468677f;
constexpr float XCHG_SCALE = 1.0f / 64.0f;
constexpr float XCHG_INV = 64.0f;

struct K25Smem {
  union {
    half xchg[2][K25_NSG][32 * 32]; // 16,384 B (NSG=4) or 8,192 B (NSG=2)
    struct {
      int blk_tmp[4][CAP_R];        //  4,096 B
      ushort pref[3][CAP_R + 1];    //  1,542 B
    } merge;                        //  5,638 B <= 8,192 B
  };
  int8_t kv[K25_NSG][32 * DH_DIM];  //  8,192 B (also serves as initial Q hoist stage)
  uint uni[4 * CAP_R + 4];          //  4,112 B (16-B aligned for ks_t float4 loads)
  float ks_t[2][32];                //    256 B
  int kpos_t[2][32];                //    256 B
  uchar kvis[2][32];                //     64 B
  int sg_tot[4];                    //     16 B
};                                  // Total: 29,280 B (NSG=4) / 21,088 B (NSG=2) <= 32,768 B
static_assert(sizeof(K25Smem) <= 32768u, "K25Smem must fit in 32 KB");
threadgroup uint4 k25_sm_raw[(sizeof(K25Smem) + 15u) / 16u];
threadgroup auto& k25_sm = *(threadgroup K25Smem*)k25_sm_raw;

const int tq = int(threadgroup_position_in_grid.x);
const int kvh = int(threadgroup_position_in_grid.y);
const ushort dh = simdgroup_index_in_threadgroup;
const ushort lane = thread_index_in_simdgroup;
const int tid = int(dh) * 32 + int(lane);
const short qid = lane >> 2;
const short fm = (qid & 4) | ((lane >> 1) & 3);
const short fn = ((qid & 2) | (lane & 1)) * 4;

const int qL = q_q_shape[2];
const int t0 = 4 * tq;
if (t0 >= qL) return;

const int offset = params[0];
const int kL = params[2];
const int KB = params[3];
const float scale2 = as_type<float>(params[4]) * 1.44269504088896340736f;
const long bl_s2 = blocks_strides[2];

auto find_nsel = [&](long off) -> int {
  int lo_b = 0;
  int hi_b = KB;
  while (lo_b < hi_b) {
    const int mid_b = (lo_b + hi_b) >> 1;
    if (blocks[off + (long)mid_b * bl_s2] != 0x7fffffff) {
      lo_b = mid_b + 1;
    } else {
      hi_b = mid_b;
    }
  }
  return lo_b;
};

int t_q[4];
bool has_q[4];
int c_q[4];
int tok_end[4];
int ntail[4];
long bl_off[4];
int nsel[4];
int L_q[4];
float qs_sc[4];
const int h0 = kvh * 8 + int(fm);

#pragma clang loop unroll(full)
for (int q = 0; q < 4; ++q) {
  const int t = t0 + q;
  has_q[q] = (t < qL);
  t_q[q] = has_q[q] ? t : t0;
  const int p = offset + t;
  c_q[q] = (p + 1 > 0) ? ((p + 1) >> 2) : 0;
  tok_end[q] = metal::min(p + 1, kL);
  ntail[q] = (has_q[q] && tok_end[q] > (c_q[q] << 2)) ? (tok_end[q] - (c_q[q] << 2)) : 0;
  bl_off[q] = (long)t_q[q] * blocks_strides[1];
  nsel[q] = (has_q[q] && tok_end[q] > 0) ? find_nsel(bl_off[q]) : 0;
  L_q[q] = (has_q[q] && tok_end[q] > 0) ? (nsel[q] + (ntail[q] > 0 ? 1 : 0)) : 0;
  qs_sc[q] = has_q[q] ? (q_s[(size_t)h0 * (size_t)qL + (size_t)t] * scale2) : 0.0f;
}

constexpr auto qk_desc = mpp::tensor_ops::matmul2d_descriptor(
    32, 32, 64, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
constexpr auto qk_acc_desc = mpp::tensor_ops::matmul2d_descriptor(
    32, 32, 64, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
mpp::tensor_ops::matmul2d<qk_desc, metal::execution_simdgroup> qk_op;
mpp::tensor_ops::matmul2d<qk_acc_desc, metal::execution_simdgroup> qk_op_acc;

tensor<threadgroup int8_t, extents<int, DH_DIM, 32>, tensor_inline> Qt(
    k25_sm.kv[dh], extents<int, DH_DIM, 32>(), array<int, 2>({1, DH_DIM}));
tensor<threadgroup int8_t, extents<int, DH_DIM, 32>, tensor_inline> Kt(
    k25_sm.kv[dh], extents<int, DH_DIM, 32>(), array<int, 2>({1, DH_DIM}));
auto q_sl0 = Qt.template slice<64, 32>(0, 0);
auto k_sl0 = Kt.template slice<64, 32>(0, 0);
auto qa_ct0 = qk_op.template get_left_input_cooperative_tensor<int8_t, int8_t, int32_t>();
auto qa_ct1 = qk_op.template get_left_input_cooperative_tensor<int8_t, int8_t, int32_t>();

{
  const int row_l = int(lane >> 2);
  const int c_off = int(lane & 3) * 16;
  #pragma clang loop unroll(full)
  for (int p = 0; p < 4; ++p) {
    const int qr = p * 8 + row_l;
    const int tok = qr >> 3;
    const int head = qr & 7;
    const int hq_r = kvh * 8 + head;
    const size_t qoff = ((size_t)hq_r * (size_t)qL + (size_t)t_q[tok]) * 256ul + (size_t)(int(dh) * DH_DIM + c_off);
    #pragma clang loop unroll(full)
    for (int c64 = 0; c64 < N_QK; ++c64) {
      const uint4 qv = has_q[tok] ? *(const device uint4*)(q_q + qoff + (size_t)(c64 * 64)) : uint4(0u);
      *(threadgroup uint4*)(k25_sm.kv[dh] + qr * DH_DIM + c64 * 64 + c_off) = qv;
    }
  }
  simdgroup_barrier(mem_flags::mem_threadgroup);
  qa_ct0.load(q_sl0);
  if constexpr (N_QK == 2) {
    auto q_sl1 = Qt.template slice<64, 32>(64, 0);
    qa_ct1.load(q_sl1);
  }
  simdgroup_barrier(mem_flags::mem_threadgroup);
}

auto s_ct = qk_op.template get_destination_cooperative_tensor<
    metal::remove_addrspace_t<decltype(qa_ct0)>, decltype(k_sl0), int32_t>();

constexpr auto pv_desc = mpp::tensor_ops::matmul2d_descriptor(
    32, 32, PV_K, false, false, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
mpp::tensor_ops::matmul2d<pv_desc, metal::execution_simdgroup> pv_op;
tensor<threadgroup int8_t, extents<int, DH_DIM, 32>, tensor_inline> Vt(
    k25_sm.kv[dh], extents<int, DH_DIM, 32>(), array<int, 2>({1, DH_DIM}));
auto pa_ct = pv_op.template get_left_input_cooperative_tensor<int8_t, int8_t, int32_t>();
auto v_sl0 = Vt.template slice<32, 32>(0, 0);
auto o_ct = pv_op.template get_destination_cooperative_tensor<
    metal::remove_addrspace_t<decltype(pa_ct)>, decltype(v_sl0), int32_t>();

float of[OF_CAP];
#pragma clang loop unroll(full)
for (short i = 0; i < OF_CAP; ++i) of[i] = 0.0f;
float max_s[4] = {-FLT_MAX, -FLT_MAX, -FLT_MAX, -FLT_MAX};
float sum_s[4] = {0.0f, 0.0f, 0.0f, 0.0f};

const size_t kq_head_base = (size_t)kvh * (size_t)kL * 256ul + (size_t)(int(dh) * DH_DIM);
const size_t ks_head_base = (size_t)kvh * (size_t)kL;
const device int8_t* kq_base = k_q + kq_head_base;
const device int8_t* vq_base = v_q + kq_head_base;

auto run_merged_steps = [&](int U, bool has_more_chunks) {
  const int nsteps = (U + SB - 1) / SB;
  if (nsteps == 0) return;

  auto load_meta_regs = [&](int step_idx, thread int& kp_out, thread uchar& vis_out, thread float& ks_out) {
    const int u = step_idx * SB + int(lane >> 2);
    const int j = int(lane & 3);
    int k_pos = 0;
    uchar vis_mask = 0;
    if (kL > 0 && u < U) {
      const uint e = k25_sm.uni[u];
      const int b_id = int(e & 0xFFFFFu);
      const int n0 = int((e >> 20) & 7u);
      const int n1 = int((e >> 23) & 7u);
      const int n2 = int((e >> 26) & 7u);
      const int n3 = int((e >> 29) & 7u);
      const int raw = b_id * 4 + j;
      if (raw >= 0 && raw < kL) {
        if (j < n0) vis_mask |= 1;
        if (has_q[1] && j < n1) vis_mask |= 2;
        if (has_q[2] && j < n2) vis_mask |= 4;
        if (has_q[3] && j < n3) vis_mask |= 8;
      }
      k_pos = metal::clamp(raw, 0, kL - 1);
    }
    ks_out = (vis_mask != 0) ? k_s[ks_head_base + (size_t)k_pos] : 0.0f;
    vis_out = vis_mask;
    kp_out = k_pos;
  };

  if (dh == 0u) {
    int kp0 = 0;
    uchar vis0 = 0;
    float ks0 = 0.0f;
    load_meta_regs(0, kp0, vis0, ks0);
    k25_sm.ks_t[0][lane] = ks0;
    k25_sm.kvis[0][lane] = vis0;
    k25_sm.kpos_t[0][lane] = kp0;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  constexpr int NP_LOAD = (K25_NSG == 4) ? 4 : 8;
  constexpr int ROW_STEP = 32 / NP_LOAD;
  const int row_l = int(lane >> ((K25_NSG == 4) ? 2 : 3));
  const int c_off = int(lane & ((K25_NSG == 4) ? 3 : 7)) * 16;

  uint4 k_pref[NP_LOAD];
  #pragma clang loop unroll(full)
  for (int p = 0; p < NP_LOAD; ++p) {
    const int kp = k25_sm.kpos_t[0][p * ROW_STEP + row_l];
    k_pref[p] = *(const device uint4*)(kq_base + (size_t)kp * 256ul + (size_t)c_off);
  }

  for (int step = 0; step < nsteps; ++step) {
    const int cur_sb = step & 1;
    const int next_sb = cur_sb ^ 1;
    const bool has_next = (step + 1) < nsteps;

    if (step > 0) simdgroup_barrier(mem_flags::mem_threadgroup);
    #pragma clang loop unroll(full)
    for (int p = 0; p < NP_LOAD; ++p) {
      const int tok = p * ROW_STEP + row_l;
      *(threadgroup uint4*)(k25_sm.kv[dh] + tok * DH_DIM + c_off) = k_pref[p];
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    uint4 v_pref[NP_LOAD];
    #pragma clang loop unroll(full)
    for (int p = 0; p < NP_LOAD; ++p) {
      const int vp = k25_sm.kpos_t[cur_sb][p * ROW_STEP + row_l];
      v_pref[p] = *(const device uint4*)(vq_base + (size_t)vp * 256ul + (size_t)c_off);
    }
    int kp_n = 0;
    uchar vis_n = 0;
    float ks_n = 0.0f;
    if (dh == 0u && has_next) {
      load_meta_regs(step + 1, kp_n, vis_n, ks_n);
    }

    qk_op.run(qa_ct0, k_sl0, s_ct);
    if constexpr (N_QK == 2) {
      auto k_sl1 = Kt.template slice<64, 32>(64, 0);
      qk_op_acc.run(qa_ct1, k_sl1, s_ct);
    }

    {
      threadgroup half* mine = k25_sm.xchg[cur_sb][dh] + lane * 32;
      #pragma clang loop unroll(full)
      for (short i = 0; i < 32; i += 4) {
        *(threadgroup half4*)(mine + i) = half4(float4(s_ct[i], s_ct[i + 1], s_ct[i + 2], s_ct[i + 3]) * XCHG_SCALE);
      }
    }
    if (dh == 0u && has_next) {
      k25_sm.ks_t[next_sb][lane] = ks_n;
      k25_sm.kvis[next_sb][lane] = vis_n;
      k25_sm.kpos_t[next_sb][lane] = kp_n;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float4 sc_v[4][2];
    {
      const float4 kv_0 = *(const threadgroup float4*)(k25_sm.ks_t[cur_sb] + int(fn));
      const float4 kv_1 = *(const threadgroup float4*)(k25_sm.ks_t[cur_sb] + 16 + int(fn));
      float4 ph_sum[8];
      if constexpr (K25_NSG == 4) {
        const threadgroup half* p0 = k25_sm.xchg[cur_sb][(dh + 1) & 3] + lane * 32;
        const threadgroup half* p1 = k25_sm.xchg[cur_sb][(dh + 2) & 3] + lane * 32;
        const threadgroup half* p2 = k25_sm.xchg[cur_sb][(dh + 3) & 3] + lane * 32;
        #pragma clang loop unroll(full)
        for (short k4 = 0; k4 < 8; ++k4) {
          ph_sum[k4] = (float4(*(const threadgroup half4*)(p0 + k4 * 4))
              + float4(*(const threadgroup half4*)(p1 + k4 * 4))
              + float4(*(const threadgroup half4*)(p2 + k4 * 4))) * XCHG_INV;
        }
      } else {
        const threadgroup half* p0 = k25_sm.xchg[cur_sb][1 - dh] + lane * 32;
        #pragma clang loop unroll(full)
        for (short k4 = 0; k4 < 8; ++k4) {
          ph_sum[k4] = float4(*(const threadgroup half4*)(p0 + k4 * 4)) * XCHG_INV;
        }
      }

      #pragma clang loop unroll(full)
      for (short f = 0; f < 2; ++f) {
        const int col_base = (f == 0) ? int(fn) : (int(fn) + 16);
        const float4 kv_v4 = (f == 0) ? kv_0 : kv_1;
        #pragma clang loop unroll(full)
        for (short j = 0; j < 4; ++j) {
          const uchar vm_col = k25_sm.kvis[cur_sb][col_base + j];
          const float ks_val = kv_v4[j];
          #pragma clang loop unroll(full)
          for (short tok = 0; tok < 4; ++tok) {
            const short k4 = (tok >> 1) * 4 + f * 2 + (tok & 1);
            const short s_idx = k4 * 4 + j;
            const float sum_qk = float(s_ct[s_idx]) + ph_sum[k4][j];
            sc_v[tok][f][j] = (((vm_col >> tok) & 1) != 0) ? (sum_qk * (qs_sc[tok] * ks_val)) : -INFINITY;
          }
        }
      }
    }

    float fac[4], bs[4];
    int8_t p_arr[4][8];
    #pragma clang loop unroll(full)
    for (short tok = 0; tok < 4; ++tok) {
      const float4 m4 = max(sc_v[tok][0], sc_v[tok][1]);
      float mb = max(max(m4[0], m4[1]), max(m4[2], m4[3]));
      mb = max(mb, simd_shuffle_xor(mb, ushort(1)));
      mb = max(mb, simd_shuffle_xor(mb, ushort(8)));
      const bool mb_ok = (mb > -1e30f);
      const float mn = max(max_s[tok], mb);
      fac[tok] = (max_s[tok] == -FLT_MAX || mn == -FLT_MAX) ? 0.0f : fast::exp2(max_s[tok] - mn);
      bs[tok] = (!mb_ok || mn == -FLT_MAX) ? 0.0f : fast::exp2(mb - mn);
      const float off = mb_ok ? (LOG127 - mb) : -100.0f;
      const float4 f0 = mb_ok ? float4(
          metal::isfinite(sc_v[tok][0][0]) ? fast::exp2(sc_v[tok][0][0] + off) : 0.0f,
          metal::isfinite(sc_v[tok][0][1]) ? fast::exp2(sc_v[tok][0][1] + off) : 0.0f,
          metal::isfinite(sc_v[tok][0][2]) ? fast::exp2(sc_v[tok][0][2] + off) : 0.0f,
          metal::isfinite(sc_v[tok][0][3]) ? fast::exp2(sc_v[tok][0][3] + off) : 0.0f) : float4(0.0f);
      const float4 f1 = mb_ok ? float4(
          metal::isfinite(sc_v[tok][1][0]) ? fast::exp2(sc_v[tok][1][0] + off) : 0.0f,
          metal::isfinite(sc_v[tok][1][1]) ? fast::exp2(sc_v[tok][1][1] + off) : 0.0f,
          metal::isfinite(sc_v[tok][1][2]) ? fast::exp2(sc_v[tok][1][2] + off) : 0.0f,
          metal::isfinite(sc_v[tok][1][3]) ? fast::exp2(sc_v[tok][1][3] + off) : 0.0f) : float4(0.0f);
      const int4 iq0 = metal::min(int4(metal::rint(f0)), int4(127));
      const int4 iq1 = metal::min(int4(metal::rint(f1)), int4(127));
      #pragma clang loop unroll(full)
      for (short j = 0; j < 4; ++j) {
        p_arr[tok][j] = int8_t(iq0[j]);
        p_arr[tok][4 + j] = int8_t(iq1[j]);
      }
      const int4 r4 = iq0 + iq1;
      int rs_i = (r4[0] + r4[1]) + (r4[2] + r4[3]);
      rs_i += simd_shuffle_xor(rs_i, ushort(1));
      rs_i += simd_shuffle_xor(rs_i, ushort(8));
      max_s[tok] = mn;
      sum_s[tok] = fma(sum_s[tok], fac[tok], float(rs_i) * bs[tok]);
    }

    #pragma clang loop unroll(full)
    for (ushort i = 0; i < 32; ++i) {
      const auto ids = pa_ct.get_multidimensional_index(i);
      const short tok = short(ids[1]) >> 3;
      const short col_j = (short(ids[0]) & 3) | ((short(ids[0]) >> 4) << 2);
      pa_ct[i] = p_arr[tok][col_j];
    }

    #pragma clang loop unroll(full)
    for (int p = 0; p < NP_LOAD; ++p) {
      const int tok = p * ROW_STEP + row_l;
      *(threadgroup uint4*)(k25_sm.kv[dh] + tok * DH_DIM + c_off) = v_pref[p];
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    if (has_next) {
      #pragma clang loop unroll(full)
      for (int p = 0; p < NP_LOAD; ++p) {
        const int kp = k25_sm.kpos_t[next_sb][p * ROW_STEP + row_l];
        k_pref[p] = *(const device uint4*)(kq_base + (size_t)kp * 256ul + (size_t)c_off);
      }
    }

    #pragma clang loop unroll(full)
    for (short pv_idx = 0; pv_idx < N_PV; ++pv_idx) {
      auto v_sl = Vt.template slice<32, 32>(pv_idx * 32, 0);
      pv_op.run(pa_ct, v_sl, o_ct);
      #pragma clang loop unroll(full)
      for (short g = 0; g < 32; ++g) {
        const short tok = ((g >> 2) & 1) | (((g >> 4) & 1) << 1);
        of[pv_idx * 32 + g] = fma(of[pv_idx * 32 + g], fac[tok], float(o_ct[g]) * bs[tok]);
      }
    }
  }
  if (has_more_chunks) threadgroup_barrier(mem_flags::mem_threadgroup);
};

int idx_q[4] = {0, 0, 0, 0};
while (idx_q[0] < L_q[0] || idx_q[1] < L_q[1] || idx_q[2] < L_q[2] || idx_q[3] < L_q[3]) {
  int nsel_load[4], n_max[4];
  #pragma clang loop unroll(full)
  for (int q = 0; q < 4; ++q) {
    const int rem = metal::max(0, nsel[q] - idx_q[q]);
    nsel_load[q] = metal::min(CAP_R, rem);
    n_max[q] = metal::min(CAP_R, L_q[q] - idx_q[q]);
    for (int i = tid; i < nsel_load[q]; i += NT) {
      k25_sm.merge.blk_tmp[q][i] = blocks[bl_off[q] + (long)(idx_q[q] + i) * bl_s2];
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  auto elem_q = [&](int q, int i) -> int {
    return (i < nsel_load[q]) ? k25_sm.merge.blk_tmp[q][i] : c_q[q];
  };

  int lc[4];
  int cutoff = 0x7fffffff;
  #pragma clang loop unroll(full)
  for (int q = 0; q < 4; ++q) {
    const int next_v = (idx_q[q] + CAP_R < L_q[q])
        ? ((idx_q[q] + CAP_R < nsel[q]) ? blocks[bl_off[q] + (long)(idx_q[q] + CAP_R) * bl_s2] : c_q[q])
        : 0x7fffffff;
    cutoff = metal::min(cutoff, next_v);
  }
  #pragma clang loop unroll(full)
  for (int q = 0; q < 4; ++q) {
    if (cutoff < 0x7fffffff) {
      int lo = 0, hi = n_max[q];
      while (lo < hi) {
        const int m = (lo + hi) >> 1;
        if (elem_q(q, m) < cutoff) lo = m + 1; else hi = m;
      }
      lc[q] = lo;
    } else {
      lc[q] = n_max[q];
    }
  }

  auto low_q = [&](int q, int x) -> int {
    int lo = 0, hi = lc[q];
    while (lo < hi) {
      const int m = (lo + hi) >> 1;
      if (elem_q(q, m) < x) lo = m + 1; else hi = m;
    }
    return lo;
  };

  constexpr int RUN = (CAP_R + NT - 1) / NT;
  const int j0 = tid * RUN;
  uint keep_mask[3] = {0u, 0u, 0u};
  uint cnt_packed = 0u;
  for (int r = 0; r < RUN; ++r) {
    const int j = j0 + r;
    #pragma clang loop unroll(full)
    for (int q = 1; q < 4; ++q) {
      if (j < lc[q]) {
        const int x = elem_q(q, j);
        bool dup_prev = false;
        #pragma clang loop unroll(full)
        for (int p = 0; p < 3; ++p) {
          if (p < q) {
            const int lp = low_q(p, x);
            if (lp < lc[p] && elem_q(p, lp) == x) dup_prev = true;
          }
        }
        if (!dup_prev) {
          keep_mask[q - 1] |= (1u << r);
          cnt_packed += (1u << ((q - 1) * 10));
        }
      }
    }
  }
  uint pre_packed = simd_prefix_exclusive_sum(cnt_packed);
  const uint tot_packed = simd_sum(cnt_packed);
  if (lane == 0u) k25_sm.sg_tot[dh] = int(tot_packed);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (int s_i = 0; s_i < int(dh); ++s_i) pre_packed += uint(k25_sm.sg_tot[s_i]);
  uint all_tot = 0u;
  for (int s_i = 0; s_i < K25_NSG; ++s_i) all_tot += uint(k25_sm.sg_tot[s_i]);

  #pragma clang loop unroll(full)
  for (int q = 1; q < 4; ++q) {
    int p_val = int((pre_packed >> ((q - 1) * 10)) & 0x3FFu);
    for (int r = 0; r < RUN && j0 + r < lc[q]; ++r) {
      k25_sm.merge.pref[q - 1][j0 + r] = ushort(p_val);
      p_val += int((keep_mask[q - 1] >> r) & 1u);
    }
    if (tid == 0) k25_sm.merge.pref[q - 1][lc[q]] = ushort((all_tot >> ((q - 1) * 10)) & 0x3FFu);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const int u1 = int(k25_sm.merge.pref[0][lc[1]]);
  const int u2 = int(k25_sm.merge.pref[1][lc[2]]);
  const int u3 = int(k25_sm.merge.pref[2][lc[3]]);
  const int U = lc[0] + u1 + u2 + u3;

  #pragma clang loop unroll(full)
  for (int q = 0; q < 4; ++q) {
    for (int i = tid; i < lc[q]; i += NT) {
      if (q > 0 && k25_sm.merge.pref[q - 1][i + 1] == k25_sm.merge.pref[q - 1][i]) continue;
      const int x = elem_q(q, i);
      int pos = 0;
      uint vis_bits = 0u;
      #pragma clang loop unroll(full)
      for (int p = 0; p < 4; ++p) {
        const int lp = (p == q) ? i : low_q(p, x);
        const bool in_p = (p == q) || (lp < lc[p] && elem_q(p, lp) == x);
        if (p == 0) pos += lp;
        else pos += int(k25_sm.merge.pref[p - 1][lp]);
        if (in_p) {
          const uint np = uint(metal::clamp(tok_end[p] - x * 4, 0, 4));
          vis_bits |= (np << (20 + p * 3));
        }
      }
      k25_sm.uni[pos] = uint(x) | vis_bits;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  #pragma clang loop unroll(full)
  for (int q = 0; q < 4; ++q) idx_q[q] += lc[q];

  if (U == 0) {
    if (lc[0] == 0 && lc[1] == 0 && lc[2] == 0 && lc[3] == 0) break;
    continue;
  }
  run_merged_steps(U, (idx_q[0] < L_q[0] || idx_q[1] < L_q[1] || idx_q[2] < L_q[2] || idx_q[3] < L_q[3]));
}

const device float* vm_ptr = vm + (size_t)kvh * vm_strides[1] + (size_t)(int(dh) * DH_DIM) * vm_strides[2];
#pragma clang loop unroll(full)
for (short tok = 0; tok < 4; ++tok) {
  if (!has_q[tok]) continue;
  const float rr = (sum_s[tok] > 0.0f) ? (1.0f / (127.0f * sum_s[tok])) : 0.0f;
  device T* o_ptr = (device T*)out + ((long)h0 * (long)qL + (long)(t0 + tok)) * D + int(dh) * DH_DIM;
  #pragma clang loop unroll(full)
  for (short pv_idx = 0; pv_idx < N_PV; ++pv_idx) {
    #pragma clang loop unroll(full)
    for (short nh = 0; nh < 2; ++nh) {
      const short g_base = (tok & 1) * 4 + (tok >> 1) * 16 + nh * 8;
      const int col = pv_idx * 32 + nh * 16 + int(fn);
      vec<T, 4> w_out;
      #pragma clang loop unroll(full)
      for (short j = 0; j < 4; ++j) {
        const float vm_c = metal::max(vm_ptr[(size_t)(col + j) * vm_strides[2]], 1e-20f);
        w_out[j] = T(of[pv_idx * 32 + g_base + j] * (vm_c * rr));
      }
      *(device vec<T, 4>*)(o_ptr + col) = w_out;
    }
  }
}

#elif QSA_KERNEL == 26

// Fused prefill attention Q/K/V prep directly from possibly-strided q_proj [1, S, HQ*512], k_proj [1, S, HK*256], v_proj [1, S, HK*256]:
//   - Q (first 256 of each 512 pair): per-head RMSNorm(256) + partial RoPE (traditional=false, offset+t) -> oq [1, HQ, S, 256]
//   - K: per-head RMSNorm(256) + partial RoPE (traditional=false, offset+t) -> ok [1, HK, S, 256]
//   - V: transpose -> ov [1, HK, S, 256]
// Grid: ((HQ + 2 * HK) * S * 32, 1, 1), TG: (32, 1, 1).
constexpr uint HD = 256u;
const int S = params[0];
const int offset = params[1];
const int RD = params[2];
const float rope_theta = as_type<float>(params[3]);
const float eps = as_type<float>(params[4]);
const int HQ = params[5];
const int HK = params[6];

const uint row = threadgroup_position_in_grid.x;
const uint lane = thread_index_in_simdgroup;
const uint base = lane * 8u;
const uint q_rows = uint(HQ) * uint(S);
const uint k_rows = uint(HK) * uint(S);
const uint v_rows = uint(HK) * uint(S);
if (row >= q_rows + k_rows + v_rows) return;

if (row >= q_rows + k_rows) {
  const uint local_row = row - q_rows - k_rows;
  const uint head = local_row / uint(S);
  const uint t = local_row % uint(S);
  const size_t v_s1 = (size_t)v_proj_strides[1];
  const size_t v_s2 = (size_t)v_proj_strides[2];
  const device T* src = v_proj + (size_t)t * v_s1 + (size_t)head * 256ul * v_s2;
  device T* dst = ov + (size_t)local_row * 256ul;
  if (v_s2 == 1ul && ((reinterpret_cast<ulong>(src + base)) & 7ul) == 0ul) {
    *(device vec<T, 4>*)(dst + base) = *(const device vec<T, 4>*)(src + base);
    *(device vec<T, 4>*)(dst + base + 4u) = *(const device vec<T, 4>*)(src + base + 4u);
  } else {
    vec<T, 4> vv0, vv1;
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < 4u; ++i) {
      vv0[i] = src[(size_t)(base + i) * v_s2];
      vv1[i] = src[(size_t)(base + 4u + i) * v_s2];
    }
    *(device vec<T, 4>*)(dst + base) = vv0;
    *(device vec<T, 4>*)(dst + base + 4u) = vv1;
  }
  return;
}

const bool is_q = row < q_rows;
const uint local_row = is_q ? row : (row - q_rows);
const uint head = local_row / uint(S);
const uint t = local_row % uint(S);
const size_t s1 = is_q ? (size_t)q_proj_strides[1] : (size_t)k_proj_strides[1];
const size_t s2 = is_q ? (size_t)q_proj_strides[2] : (size_t)k_proj_strides[2];
const device T* src = is_q
    ? (q_proj + (size_t)t * s1 + (size_t)head * 512ul * s2)
    : (k_proj + (size_t)t * s1 + (size_t)head * 256ul * s2);
#if K26_QUANT_Q
device T* dst = ok + (size_t)local_row * 256ul;
#else
device T* dst = is_q ? (oq + (size_t)local_row * 256ul) : (ok + (size_t)local_row * 256ul);
#endif

float xf[8];
float acc = 0.0f;
if (s2 == 1ul && ((reinterpret_cast<ulong>(src + base)) & 7ul) == 0ul) {
  const vec<T, 4> xv0 = *(const device vec<T, 4>*)(src + base);
  const vec<T, 4> xv1 = *(const device vec<T, 4>*)(src + base + 4u);
  #pragma clang loop unroll(full)
  for (uint i = 0u; i < 4u; ++i) {
    const float v0 = float(xv0[i]);
    const float v1 = float(xv1[i]);
    xf[i] = v0;
    xf[4u + i] = v1;
    acc += v0 * v0 + v1 * v1;
  }
} else {
  #pragma clang loop unroll(full)
  for (uint i = 0u; i < 8u; ++i) {
    const float v = float(src[(size_t)(base + i) * s2]);
    xf[i] = v;
    acc += v * v;
  }
}
acc = simd_sum(acc);
const float inv = metal::precise::rsqrt(acc / float(HD) + eps);

threadgroup T nrm[HD];
if (is_q) {
  const size_t w_s0 = (size_t)qw_strides[0];
  if (w_s0 == 1ul && ((reinterpret_cast<ulong>(qw + base)) & 15ul) == 0ul) {
    const vec<QT, 4> wv0 = *(const device vec<QT, 4>*)(qw + base);
    const vec<QT, 4> wv1 = *(const device vec<QT, 4>*)(qw + base + 4u);
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < 4u; ++i) {
      nrm[base + i] = T((xf[i] * inv) * float(wv0[i]));
      nrm[base + 4u + i] = T((xf[4u + i] * inv) * float(wv1[i]));
    }
  } else {
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < 8u; ++i) {
      nrm[base + i] = T((xf[i] * inv) * float(qw[(size_t)(base + i) * w_s0]));
    }
  }
} else {
  const size_t w_s0 = (size_t)kw_strides[0];
  if (w_s0 == 1ul && ((reinterpret_cast<ulong>(kw + base)) & 15ul) == 0ul) {
    const vec<KT, 4> wv0 = *(const device vec<KT, 4>*)(kw + base);
    const vec<KT, 4> wv1 = *(const device vec<KT, 4>*)(kw + base + 4u);
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < 4u; ++i) {
      nrm[base + i] = T((xf[i] * inv) * float(wv0[i]));
      nrm[base + 4u + i] = T((xf[4u + i] * inv) * float(wv1[i]));
    }
  } else {
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < 8u; ++i) {
      nrm[base + i] = T((xf[i] * inv) * float(kw[(size_t)(base + i) * w_s0]));
    }
  }
}
simdgroup_barrier(mem_flags::mem_threadgroup);

const uint half_rd = uint(RD) >> 1;
const float inv_half_dim = (RD > 0) ? (1.0f / float(half_rd)) : 0.0f;
const float log2_theta = (RD > 0) ? metal::precise::log2(rope_theta) : 0.0f;
const float pos = float(offset + int(t));
#if K26_QUANT_Q
if (is_q) {
  float rf[8];
  float amax = 0.0f;
  #pragma clang loop unroll(full)
  for (uint i = 0u; i < 8u; ++i) {
    const uint j = base + i;
    T r;
    if (RD <= 0 || j >= uint(RD)) {
      r = nrm[j];
    } else {
      const uint d = (j < half_rd) ? j : (j - half_rd);
      const float inv_freq = metal::precise::exp2(-float(d) * inv_half_dim * log2_theta);
      const float ang = pos * inv_freq;
      const float cs = metal::precise::cos(ang);
      const float sn = metal::precise::sin(ang);
      if (j < half_rd) {
        r = T(float(nrm[j]) * cs - float(nrm[j + half_rd]) * sn);
      } else {
        r = T(float(nrm[j - half_rd]) * sn + float(nrm[j]) * cs);
      }
    }
    const float vf = float(r);
    rf[i] = vf;
    amax = metal::max(amax, metal::fabs(vf));
  }
  amax = simd_max(amax);
  const float qsc = metal::max(amax, 1e-20f) / 127.0f;
  const char4 cq0 = char4(metal::clamp(int4(metal::rint(float4(rf[0], rf[1], rf[2], rf[3]) / qsc)), int4(-127), int4(127)));
  const char4 cq1 = char4(metal::clamp(int4(metal::rint(float4(rf[4], rf[5], rf[6], rf[7]) / qsc)), int4(-127), int4(127)));
  device int8_t* q_dst = q_q + (size_t)local_row * 256ul + (size_t)base;
  *(device uint2*)q_dst = uint2(as_type<uint>(cq0), as_type<uint>(cq1));
  if (lane == 0u) q_s[local_row] = qsc;
} else
#endif
{
  vec<T, 4> out_v0, out_v1;
  #pragma clang loop unroll(full)
  for (uint i = 0u; i < 8u; ++i) {
    const uint j = base + i;
    T r;
    if (RD <= 0 || j >= uint(RD)) {
      r = nrm[j];
    } else {
      const uint d = (j < half_rd) ? j : (j - half_rd);
      const float inv_freq = metal::precise::exp2(-float(d) * inv_half_dim * log2_theta);
      const float ang = pos * inv_freq;
      const float cs = metal::precise::cos(ang);
      const float sn = metal::precise::sin(ang);
      if (j < half_rd) {
        r = T(float(nrm[j]) * cs - float(nrm[j + half_rd]) * sn);
      } else {
        r = T(float(nrm[j - half_rd]) * sn + float(nrm[j]) * cs);
      }
    }
    if (i < 4u) out_v0[i] = r;
    else out_v1[i - 4u] = r;
  }
  *(device vec<T, 4>*)(dst + base) = out_v0;
  *(device vec<T, 4>*)(dst + base + 4u) = out_v1;
}

#elif QSA_KERNEL == 27

// Paired 2-query dense causal NAX 16x32x32 INT8 QK + Hoisted Q + INT8 16x32x32 PV SDPA prefill (hd=256, gqa=8).
// Mirrors K21_MODE == 6 (2-SG, DH_DIM=128, BN=32, 4,352 B SMEM <= 8 KB) with zero sparse block/merge/gather indirection
// and mirrored/causal-balanced TG scheduling across GPU cores.
// Inputs: q_q [1, hq, qL, 256] int8, q_s [hq * qL] f32, k_q [1, hkv, kL, 256] int8, k_s [hkv * kL] f32,
//         v_q [1, hkv, kL, 256] int8, vm [1, hkv, 256] f32, params [8] int32.
// Output: out [1, hq, qL, 256] T.
// Grid: (((qL + 1) / 2) * 64, hkv, 1), TG: (64, 1, 1) (2 simdgroups: dh = 0..1 each owning 128 dims of D=256).
constexpr int D = 256;
constexpr int DH_DIM_P = 128;
constexpr int K_SUB = 32;
constexpr int N_CH = DH_DIM_P / K_SUB; // 4
constexpr int PV_K = 32;
constexpr int PV_N = 32;
constexpr int OF_CAP = 64;
constexpr float LOG127 = 6.98868468677f;
constexpr float XCHG_SCALE = 1.0f / 64.0f;
constexpr float XCHG_INV = 64.0f;
static_assert(GQA == 8, "dense causal paired INT8 NAX prefill requires GQA == 8");

struct K27Smem {
  union {
    half xchg_h[2][2][32 * 16]; // 4,096 B (double-buffered scaled fp16 xchg)
    int8_t q_stage[2 * 512];    // 1,024 B (initial Q hoist stage)
  };
  float ks_t[2][32];            //   256 B (double-buffered k_s tile)
};                              // Total: 4,352 B <= 8,192 B
struct K27SmemM3 {
  struct {
    int8_t q_smem[16 * 128];    // 2,048 B
    int8_t kv_smem[32 * 128];   // 4,096 B
  } sg[2];                      // 12,288 B
  half xchg_h[2][32 * 16];      //  2,048 B
  float ks_t[32];               //    128 B
};                              // Total: 14,464 B <= 16,384 B
static_assert(sizeof(K27Smem) <= 8192u, "K27Smem must stay <= 8 KB");
static_assert(sizeof(K27SmemM3) == 14464u && (sizeof(K27SmemM3) % 16u) == 0u, "K27SmemM3");
static_assert(sizeof(K27SmemM3) <= 16384u, "K27SmemM3 must stay <= 16 KB");
constexpr uint K27_SMEM_BYTES = (K27_MODE == 3) ? sizeof(K27SmemM3) : sizeof(K27Smem);
threadgroup uint4 k27_sm_raw[(K27_SMEM_BYTES + 15u) / 16u];
threadgroup auto& k27_sm = *(threadgroup K27Smem*)k27_sm_raw;
threadgroup auto& k27_sm3 = *(threadgroup K27SmemM3*)k27_sm_raw;

const int qL = q_q_shape[2];
const int n_tq = (qL + 1) >> 1;
const int tq_raw = int(threadgroup_position_in_grid.x);
if (tq_raw >= n_tq) return;
const int tq = (tq_raw & 1) ? (n_tq - 1 - (tq_raw >> 1)) : (tq_raw >> 1);
const int kvh = int(threadgroup_position_in_grid.y);
const ushort dh = simdgroup_index_in_threadgroup;
const ushort lane = thread_index_in_simdgroup;
const short qid = lane >> 2;
const short fm = (qid & 4) | ((lane >> 1) & 3);
const short fn = ((qid & 2) | (lane & 1)) * 4;

const int offset = params[0];
const int kL = params[1];
const float scale2 = as_type<float>(params[2]) * 1.44269504088896340736f;

const int t0 = 2 * tq;
const bool has1 = (t0 + 1) < qL;
const int t1 = has1 ? (t0 + 1) : t0;

const int p0 = offset + t0;
const int p1 = offset + t1;
const int tok_end0 = metal::max(0, metal::min(p0 + 1, kL));
const int tok_end1 = has1 ? metal::max(0, metal::min(p1 + 1, kL)) : tok_end0;

const int h0 = kvh * 8 + fm;
const float qs0_sc = q_s[(size_t)h0 * (size_t)qL + (size_t)t0] * scale2;
const float qs1_sc = has1 ? (q_s[(size_t)h0 * (size_t)qL + (size_t)t1] * scale2) : 0.0f;

float of[OF_CAP];
#pragma clang loop unroll(full)
for (short i = 0; i < OF_CAP; ++i) of[i] = 0.0f;
float max_s[2] = {-FLT_MAX, -FLT_MAX};
float sum_s[2] = {0.0f, 0.0f};

if constexpr (K27_MODE == 3) {
  constexpr auto qk_desc = mpp::tensor_ops::matmul2d_descriptor(
      16, 32, DH_DIM_P, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
  mpp::tensor_ops::matmul2d<qk_desc, metal::execution_simdgroup> qk_op;
  tensor<threadgroup int8_t, extents<int, DH_DIM_P, 16>, tensor_inline> Qt(
      k27_sm3.sg[dh].q_smem, extents<int, DH_DIM_P, 16>(), array<int, 2>({1, DH_DIM_P}));
  tensor<threadgroup int8_t, extents<int, DH_DIM_P, 32>, tensor_inline> Kt(
      k27_sm3.sg[dh].kv_smem, extents<int, DH_DIM_P, 32>(), array<int, 2>({1, DH_DIM_P}));
  auto q_sl = Qt.template slice<DH_DIM_P, 16>(0, 0);
  auto k_sl = Kt.template slice<DH_DIM_P, 32>(0, 0);

  constexpr auto pv_desc = mpp::tensor_ops::matmul2d_descriptor(
      16, DH_DIM_P, 32, false, false, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
  mpp::tensor_ops::matmul2d<pv_desc, metal::execution_simdgroup> pv_op;
  tensor<threadgroup int8_t, extents<int, DH_DIM_P, 32>, tensor_inline> Vt(
      k27_sm3.sg[dh].kv_smem, extents<int, DH_DIM_P, 32>(), array<int, 2>({1, DH_DIM_P}));
  auto v_sl = Vt.template slice<DH_DIM_P, 32>(0, 0);
  auto pa_ct = pv_op.template get_left_input_cooperative_tensor<int8_t, int8_t, int32_t>();

  {
    const int row_q = int(lane >> 3);
    const int col_q = int(lane & 7) * 16;
    #pragma clang loop unroll(full)
    for (int q_grp = 0; q_grp < 4; ++q_grp) {
      const int qr = q_grp * 4 + row_q;
      uint4 qv = uint4(0);
      if (qr < 8 || has1) {
        const int hq_r = kvh * 8 + (qr & 7);
        const int q_tok = (qr < 8) ? t0 : t1;
        const size_t qoff = ((size_t)hq_r * (size_t)qL + (size_t)q_tok) * 256ul + (size_t)(dh * DH_DIM_P + col_q);
        qv = *(const device uint4*)(q_q + qoff);
      }
      *(threadgroup uint4*)(k27_sm3.sg[dh].q_smem + qr * DH_DIM_P + col_q) = qv;
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
  }

  const int row_l = int(lane >> 3);
  const int c_off = int(lane & 7) * 16;
  const size_t kq_head_base = (size_t)kvh * (size_t)kL * 256ul + (size_t)(dh * DH_DIM_P);
  const device int8_t* kq_base = k_q + kq_head_base + (size_t)c_off;
  const device int8_t* vq_base = v_q + kq_head_base + (size_t)c_off;
  const device float* ks_base = k_s + (size_t)kvh * (size_t)kL;

  const int nsteps = (tok_end1 + 31) >> 5;
  const int n_full = tok_end0 >> 5;

  uint4 pref[8];
  if (nsteps > 0) {
    const bool tail0 = (0 >= n_full);
    #pragma clang loop unroll(full)
    for (int p_i = 0; p_i < 8; ++p_i) {
      const int raw_k = p_i * 4 + row_l;
      const int kp = tail0 ? metal::min(raw_k, kL - 1) : raw_k;
      pref[p_i] = *(const device uint4*)(kq_base + (size_t)kp * 256ul);
    }
  }

  auto run_step_m3 = [&](int step, bool is_tail) {
    const int k_start = step << 5;
    const bool has_next = (step + 1) < nsteps;

    float fac[2] = {1.0f, 1.0f};
    float bs[2] = {0.0f, 0.0f};

    {
      auto s_ct = qk_op.template get_destination_cooperative_tensor<
          decltype(q_sl), decltype(k_sl), int32_t>();

      #pragma clang loop unroll(full)
      for (int p_i = 0; p_i < 8; ++p_i) {
        *(threadgroup uint4*)(k27_sm3.sg[dh].kv_smem + (p_i * 4 + row_l) * 128 + c_off) = pref[p_i];
      }
      simdgroup_barrier(mem_flags::mem_threadgroup);

      #pragma clang loop unroll(full)
      for (int p_i = 0; p_i < 8; ++p_i) {
        const int raw_v = k_start + p_i * 4 + row_l;
        const int vp = is_tail ? metal::min(raw_v, kL - 1) : raw_v;
        pref[p_i] = *(const device uint4*)(vq_base + (size_t)vp * 256ul);
      }
      qk_op.run(q_sl, k_sl, s_ct);
      simdgroup_barrier(mem_flags::mem_threadgroup);

      if (step > 0) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }
      {
        threadgroup half* mine = k27_sm3.xchg_h[dh] + lane * 16;
        #pragma clang loop unroll(full)
        for (short i = 0; i < 16; i += 4) {
          *(threadgroup half4*)(mine + i) = half4(float4(s_ct[i], s_ct[i + 1], s_ct[i + 2], s_ct[i + 3]) * XCHG_SCALE);
        }
      }
      if (dh == 0u) {
        const int kp = k_start + int(lane);
        k27_sm3.ks_t[lane] = (!is_tail || kp < kL) ? ks_base[kp] : 0.0f;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

      const threadgroup half* sg0_h = k27_sm3.xchg_h[0] + lane * 16;
      const threadgroup half* sg1_h = k27_sm3.xchg_h[1] + lane * 16;
      vec<float, 8> sc_v[2];
      int nvis0[2], nvis1[2];
      #pragma clang loop unroll(full)
      for (short f = 0; f < 2; ++f) {
        const int col_base = k_start + 16 * int(f) + int(fn);
        const int nv0 = is_tail ? metal::clamp(tok_end0 - col_base, 0, 4) : 4;
        const int nv1 = is_tail ? (has1 ? metal::clamp(tok_end1 - col_base, 0, 4) : 0) : (has1 ? 4 : 0);
        nvis0[f] = nv0;
        nvis1[f] = nv1;
        const float4 kv_v4 = *(const threadgroup float4*)(k27_sm3.ks_t + 16 * f + int(fn));
        const float4 sum0_v = (float4(*(const threadgroup half4*)(sg0_h + 8 * f))
            + float4(*(const threadgroup half4*)(sg1_h + 8 * f))) * XCHG_INV;
        const float4 sum1_v = (float4(*(const threadgroup half4*)(sg0_h + 8 * f + 4))
            + float4(*(const threadgroup half4*)(sg1_h + 8 * f + 4))) * XCHG_INV;
        const float4 sc0_base = qs0_sc * kv_v4;
        const float4 sc1_base = qs1_sc * kv_v4;
        #pragma clang loop unroll(full)
        for (short j = 0; j < 4; ++j) {
          sc_v[f][j] = (j < nv0) ? (sum0_v[j] * sc0_base[j]) : -INFINITY;
          sc_v[f][4 + j] = (j < nv1) ? (sum1_v[j] * sc1_base[j]) : -INFINITY;
        }
      }

      #pragma clang loop unroll(full)
      for (short i = 0; i < 2; ++i) {
        float mb = -INFINITY;
        #pragma clang loop unroll(full)
        for (short f = 0; f < 2; ++f) {
          mb = max(mb, max(max(sc_v[f][4 * i], sc_v[f][4 * i + 1]), max(sc_v[f][4 * i + 2], sc_v[f][4 * i + 3])));
        }
        mb = max(mb, simd_shuffle_xor(mb, ushort(1)));
        mb = max(mb, simd_shuffle_xor(mb, ushort(8)));
        const bool mb_ok = (mb > -1e30f);
        const float mn = max(max_s[i], mb);
        fac[i] = (max_s[i] == -FLT_MAX || mn == -FLT_MAX) ? 0.0f : fast::exp2(max_s[i] - mn);
        bs[i] = (!mb_ok || mn == -FLT_MAX) ? 0.0f : fast::exp2(mb - mn);
        const float off = mb_ok ? (LOG127 - mb) : -100.0f;
        const int nv_a = (i == 0) ? nvis0[0] : nvis1[0];
        const int nv_b = (i == 0) ? nvis0[1] : nvis1[1];
        const float4 f0 = mb_ok ? float4(
            (0 < nv_a) ? fast::exp2(sc_v[0][4 * i + 0] + off) : 0.0f,
            (1 < nv_a) ? fast::exp2(sc_v[0][4 * i + 1] + off) : 0.0f,
            (2 < nv_a) ? fast::exp2(sc_v[0][4 * i + 2] + off) : 0.0f,
            (3 < nv_a) ? fast::exp2(sc_v[0][4 * i + 3] + off) : 0.0f) : float4(0.0f);
        const float4 f1 = mb_ok ? float4(
            (0 < nv_b) ? fast::exp2(sc_v[1][4 * i + 0] + off) : 0.0f,
            (1 < nv_b) ? fast::exp2(sc_v[1][4 * i + 1] + off) : 0.0f,
            (2 < nv_b) ? fast::exp2(sc_v[1][4 * i + 2] + off) : 0.0f,
            (3 < nv_b) ? fast::exp2(sc_v[1][4 * i + 3] + off) : 0.0f) : float4(0.0f);
        const int4 iq0 = metal::min(int4(metal::rint(f0)), int4(127));
        const int4 iq1 = metal::min(int4(metal::rint(f1)), int4(127));
        #pragma clang loop unroll(full)
        for (short j = 0; j < 4; ++j) {
          pa_ct[0 + 4 * i + j] = int8_t(iq0[j]);
          pa_ct[8 + 4 * i + j] = int8_t(iq1[j]);
        }
        const int4 r4 = iq0 + iq1;
        int rs_i = (r4[0] + r4[1]) + (r4[2] + r4[3]);
        rs_i += simd_shuffle_xor(rs_i, ushort(1));
        rs_i += simd_shuffle_xor(rs_i, ushort(8));
        max_s[i] = mn;
        sum_s[i] = fma(sum_s[i], fac[i], float(rs_i) * bs[i]);
      }
    }

    {
      auto o_ct = pv_op.template get_destination_cooperative_tensor<
          metal::remove_addrspace_t<decltype(pa_ct)>, decltype(v_sl), int32_t>();
      #pragma clang loop unroll(full)
      for (int p_i = 0; p_i < 8; ++p_i) {
        *(threadgroup uint4*)(k27_sm3.sg[dh].kv_smem + (p_i * 4 + row_l) * 128 + c_off) = pref[p_i];
      }
      simdgroup_barrier(mem_flags::mem_threadgroup);

      if (has_next) {
        const int next_start = (step + 1) << 5;
        const bool next_tail = (step + 1) >= n_full;
        #pragma clang loop unroll(full)
        for (int p_i = 0; p_i < 8; ++p_i) {
          const int raw_k = next_start + p_i * 4 + row_l;
          const int kp = next_tail ? metal::min(raw_k, kL - 1) : raw_k;
          pref[p_i] = *(const device uint4*)(kq_base + (size_t)kp * 256ul);
        }
      }
      pv_op.run(pa_ct, v_sl, o_ct);
      #pragma clang loop unroll(full)
      for (short g = 0; g < OF_CAP; ++g) {
        const short sl = (g >> 2) & 1;
        of[g] = fma(of[g], fac[sl], float(o_ct[g]) * bs[sl]);
      }
      if (has_next) {
        simdgroup_barrier(mem_flags::mem_threadgroup);
      }
    }
  };

  for (int step = 0; step < n_full; ++step) {
    run_step_m3(step, false);
  }
  for (int step = n_full; step < nsteps; ++step) {
    run_step_m3(step, true);
  }
} else {

constexpr auto qk_desc = mpp::tensor_ops::matmul2d_descriptor(
    16, 32, K_SUB, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
constexpr auto qk_acc_desc = mpp::tensor_ops::matmul2d_descriptor(
    16, 32, K_SUB, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
mpp::tensor_ops::matmul2d<qk_desc, metal::execution_simdgroup> qk_op;
mpp::tensor_ops::matmul2d<qk_acc_desc, metal::execution_simdgroup> qk_op_acc;
tensor<threadgroup int8_t, extents<int, K_SUB, 16>, tensor_inline> Qt(
    k27_sm.q_stage + dh * 512, extents<int, K_SUB, 16>(), array<int, 2>({1, K_SUB}));
auto q_sl = Qt.template slice<K_SUB, 16>(0, 0);
auto qa_ct0 = qk_op.template get_left_input_cooperative_tensor<int8_t, int8_t, int32_t>();
auto qa_ct1 = qk_op.template get_left_input_cooperative_tensor<int8_t, int8_t, int32_t>();
auto qa_ct2 = qk_op.template get_left_input_cooperative_tensor<int8_t, int8_t, int32_t>();
auto qa_ct3 = qk_op.template get_left_input_cooperative_tensor<int8_t, int8_t, int32_t>();
auto kb_ct = qk_op.template get_right_input_cooperative_tensor<int8_t, int8_t, int32_t>();

constexpr auto pv_desc = mpp::tensor_ops::matmul2d_descriptor(
    16, PV_N, PV_K, false, false, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
mpp::tensor_ops::matmul2d<pv_desc, metal::execution_simdgroup> pv_op;
auto pa_ct = pv_op.template get_left_input_cooperative_tensor<int8_t, int8_t, int32_t>();
auto vb_ct = pv_op.template get_right_input_cooperative_tensor<int8_t, int8_t, int32_t>();

{
  const int qr = int(lane >> 1);
  const int chunk = int(lane & 1) * 16;
  const int hq_r = kvh * 8 + (qr & 7);
  const int q_tok = (qr < 8) ? t0 : t1;
  #pragma clang loop unroll(full)
  for (int ch_q = 0; ch_q < N_CH; ++ch_q) {
    uint4 qv = uint4(0);
    if (qr < 8 || has1) {
      const size_t qoff = ((size_t)hq_r * (size_t)qL + (size_t)q_tok) * 256ul + (size_t)(dh * DH_DIM_P + ch_q * K_SUB + chunk);
      qv = *(const device uint4*)(q_q + qoff);
    }
    *(threadgroup uint4*)(k27_sm.q_stage + dh * 512 + qr * K_SUB + chunk) = qv;
    simdgroup_barrier(mem_flags::mem_threadgroup);
    if (ch_q == 0) qa_ct0.load(q_sl);
    else if (ch_q == 1) qa_ct1.load(q_sl);
    else if (ch_q == 2) qa_ct2.load(q_sl);
    else qa_ct3.load(q_sl);
    simdgroup_barrier(mem_flags::mem_threadgroup);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
}

const size_t kq_head_base = (size_t)kvh * (size_t)kL * 256ul + (size_t)(dh * DH_DIM_P);
const device int8_t* kq_base = k_q + kq_head_base + (size_t)fn;
const device int8_t* vq_base = v_q + kq_head_base + (size_t)fn;
const device float* ks_base = k_s + (size_t)kvh * (size_t)kL;

const int nsteps = (tok_end1 + 31) >> 5;
const int n_full = tok_end0 >> 5;

auto run_step = [&](int step, bool is_tail) {
  const int cur_sb = step & 1;
  const int k_start = step << 5;
  uint krow[4];
  #pragma clang loop unroll(full)
  for (short r = 0; r < 4; ++r) {
    const int raw_r = k_start + 8 * int(r) + int(fm);
    krow[r] = uint(is_tail ? metal::min(raw_r, kL - 1) : raw_r);
  }

  float fac[2] = {1.0f, 1.0f};
  float bs[2] = {0.0f, 0.0f};

  {
    auto s_ct = qk_op.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(qa_ct0)>, metal::remove_addrspace_t<decltype(kb_ct)>, int32_t>();
    #pragma clang loop unroll(full)
    for (short ch_k = 0; ch_k < N_CH; ++ch_k) {
      #pragma clang loop unroll(full)
      for (short r = 0; r < 4; ++r) {
        const device int8_t* kp = kq_base + (size_t)krow[r] * 256ul + (size_t)(ch_k * K_SUB);
        #pragma clang loop unroll(full)
        for (short ch_d = 0; ch_d < 2; ++ch_d) {
          const char4 v4 = *(const device char4*)(kp + ch_d * 16);
          kb_ct[ch_d * 16 + r * 4 + 0] = v4[0];
          kb_ct[ch_d * 16 + r * 4 + 1] = v4[1];
          kb_ct[ch_d * 16 + r * 4 + 2] = v4[2];
          kb_ct[ch_d * 16 + r * 4 + 3] = v4[3];
        }
      }
      if (ch_k == 0) qk_op.run(qa_ct0, kb_ct, s_ct);
      else if (ch_k == 1) qk_op_acc.run(qa_ct1, kb_ct, s_ct);
      else if (ch_k == 2) qk_op_acc.run(qa_ct2, kb_ct, s_ct);
      else qk_op_acc.run(qa_ct3, kb_ct, s_ct);
    }

    if constexpr (XCHG_I16 == 2) {
      if (step > 0) threadgroup_barrier(mem_flags::mem_threadgroup);
      threadgroup int32_t* mine_i = ((threadgroup int32_t*)k27_sm.xchg_h[0]) + int(dh) * (32 * 16) + int(lane) * 16;
      #pragma clang loop unroll(full)
      for (short i = 0; i < 16; i += 4) {
        *(threadgroup int4*)(mine_i + i) = int4(s_ct[i], s_ct[i + 1], s_ct[i + 2], s_ct[i + 3]);
      }
    } else if constexpr (XCHG_I16 == 1) {
      threadgroup short* mine_s = (threadgroup short*)(k27_sm.xchg_h[cur_sb][dh] + lane * 16);
      #pragma clang loop unroll(full)
      for (short i = 0; i < 16; i += 4) {
        *(threadgroup short4*)(mine_s + i) = short4((int4(s_ct[i], s_ct[i + 1], s_ct[i + 2], s_ct[i + 3]) + 32) >> 6);
      }
    } else {
      threadgroup half* mine = k27_sm.xchg_h[cur_sb][dh] + lane * 16;
      #pragma clang loop unroll(full)
      for (short i = 0; i < 16; i += 4) {
        *(threadgroup half4*)(mine + i) = half4(float4(s_ct[i], s_ct[i + 1], s_ct[i + 2], s_ct[i + 3]) * XCHG_SCALE);
      }
    }
    if (dh == 0u) {
      const int kp = k_start + int(lane);
      k27_sm.ks_t[cur_sb][lane] = (!is_tail || kp < kL) ? ks_base[kp] : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    vec<float, 8> sc_v[2];
    int nvis0[2], nvis1[2];
    if constexpr (XCHG_I16 == 2) {
      const threadgroup int32_t* sg0_i = (const threadgroup int32_t*)k27_sm.xchg_h[0] + int(lane) * 16;
      const threadgroup int32_t* sg1_i = ((const threadgroup int32_t*)k27_sm.xchg_h[0]) + (32 * 16) + int(lane) * 16;
      #pragma clang loop unroll(full)
      for (short f = 0; f < 2; ++f) {
        const int col_base = k_start + 16 * int(f) + int(fn);
        const int nv0 = is_tail ? metal::clamp(tok_end0 - col_base, 0, 4) : 4;
        const int nv1 = is_tail ? (has1 ? metal::clamp(tok_end1 - col_base, 0, 4) : 0) : (has1 ? 4 : 0);
        nvis0[f] = nv0;
        nvis1[f] = nv1;
        const float4 kv_v4 = *(const threadgroup float4*)(k27_sm.ks_t[cur_sb] + 16 * f + int(fn));
        const int4 sum0_i = *(const threadgroup int4*)(sg0_i + 8 * f) + *(const threadgroup int4*)(sg1_i + 8 * f);
        const int4 sum1_i = *(const threadgroup int4*)(sg0_i + 8 * f + 4) + *(const threadgroup int4*)(sg1_i + 8 * f + 4);
        const float4 sum0_v = float4(sum0_i);
        const float4 sum1_v = float4(sum1_i);
        const float4 sc0_base = qs0_sc * kv_v4;
        const float4 sc1_base = qs1_sc * kv_v4;
        #pragma clang loop unroll(full)
        for (short j = 0; j < 4; ++j) {
          sc_v[f][j] = (j < nv0) ? (sum0_v[j] * sc0_base[j]) : -INFINITY;
          sc_v[f][4 + j] = (j < nv1) ? (sum1_v[j] * sc1_base[j]) : -INFINITY;
        }
      }
    } else if constexpr (XCHG_I16 == 1) {
      const threadgroup short* sg0_s = (const threadgroup short*)(k27_sm.xchg_h[cur_sb][0] + lane * 16);
      const threadgroup short* sg1_s = (const threadgroup short*)(k27_sm.xchg_h[cur_sb][1] + lane * 16);
      const float qs0_eff = qs0_sc * 64.0f;
      const float qs1_eff = qs1_sc * 64.0f;
      #pragma clang loop unroll(full)
      for (short f = 0; f < 2; ++f) {
        const int col_base = k_start + 16 * int(f) + int(fn);
        const int nv0 = is_tail ? metal::clamp(tok_end0 - col_base, 0, 4) : 4;
        const int nv1 = is_tail ? (has1 ? metal::clamp(tok_end1 - col_base, 0, 4) : 0) : (has1 ? 4 : 0);
        nvis0[f] = nv0;
        nvis1[f] = nv1;
        const float4 kv_v4 = *(const threadgroup float4*)(k27_sm.ks_t[cur_sb] + 16 * f + int(fn));
        const int4 sum0_i = int4(*(const threadgroup short4*)(sg0_s + 8 * f)) + int4(*(const threadgroup short4*)(sg1_s + 8 * f));
        const int4 sum1_i = int4(*(const threadgroup short4*)(sg0_s + 8 * f + 4)) + int4(*(const threadgroup short4*)(sg1_s + 8 * f + 4));
        const float4 sum0_v = float4(sum0_i);
        const float4 sum1_v = float4(sum1_i);
        const float4 sc0_base = qs0_eff * kv_v4;
        const float4 sc1_base = qs1_eff * kv_v4;
        #pragma clang loop unroll(full)
        for (short j = 0; j < 4; ++j) {
          sc_v[f][j] = (j < nv0) ? (sum0_v[j] * sc0_base[j]) : -INFINITY;
          sc_v[f][4 + j] = (j < nv1) ? (sum1_v[j] * sc1_base[j]) : -INFINITY;
        }
      }
    } else {
      const threadgroup half* sg0_h = k27_sm.xchg_h[cur_sb][0] + lane * 16;
      const threadgroup half* sg1_h = k27_sm.xchg_h[cur_sb][1] + lane * 16;
      #pragma clang loop unroll(full)
      for (short f = 0; f < 2; ++f) {
        const int col_base = k_start + 16 * int(f) + int(fn);
        const int nv0 = is_tail ? metal::clamp(tok_end0 - col_base, 0, 4) : 4;
        const int nv1 = is_tail ? (has1 ? metal::clamp(tok_end1 - col_base, 0, 4) : 0) : (has1 ? 4 : 0);
        nvis0[f] = nv0;
        nvis1[f] = nv1;
        const float4 kv_v4 = *(const threadgroup float4*)(k27_sm.ks_t[cur_sb] + 16 * f + int(fn));
        const float4 sum0_v = (float4(*(const threadgroup half4*)(sg0_h + 8 * f))
            + float4(*(const threadgroup half4*)(sg1_h + 8 * f))) * XCHG_INV;
        const float4 sum1_v = (float4(*(const threadgroup half4*)(sg0_h + 8 * f + 4))
            + float4(*(const threadgroup half4*)(sg1_h + 8 * f + 4))) * XCHG_INV;
        const float4 sc0_base = qs0_sc * kv_v4;
        const float4 sc1_base = qs1_sc * kv_v4;
        #pragma clang loop unroll(full)
        for (short j = 0; j < 4; ++j) {
          sc_v[f][j] = (j < nv0) ? (sum0_v[j] * sc0_base[j]) : -INFINITY;
          sc_v[f][4 + j] = (j < nv1) ? (sum1_v[j] * sc1_base[j]) : -INFINITY;
        }
      }
    }

    #pragma clang loop unroll(full)
    for (short i = 0; i < 2; ++i) {
      float mb = -INFINITY;
      #pragma clang loop unroll(full)
      for (short f = 0; f < 2; ++f) {
        mb = max(mb, max(max(sc_v[f][4 * i], sc_v[f][4 * i + 1]), max(sc_v[f][4 * i + 2], sc_v[f][4 * i + 3])));
      }
      mb = max(mb, simd_shuffle_xor(mb, ushort(1)));
      mb = max(mb, simd_shuffle_xor(mb, ushort(8)));
      const bool mb_ok = (mb > -1e30f);
      const float mn = max(max_s[i], mb);
      fac[i] = (max_s[i] == -FLT_MAX || mn == -FLT_MAX) ? 0.0f : fast::exp2(max_s[i] - mn);
      bs[i] = (!mb_ok || mn == -FLT_MAX) ? 0.0f : fast::exp2(mb - mn);
      const float off = mb_ok ? (LOG127 - mb) : -100.0f;
      const int nv_a = (i == 0) ? nvis0[0] : nvis1[0];
      const int nv_b = (i == 0) ? nvis0[1] : nvis1[1];
      const float4 f0 = mb_ok ? float4(
          (0 < nv_a) ? fast::exp2(sc_v[0][4 * i + 0] + off) : 0.0f,
          (1 < nv_a) ? fast::exp2(sc_v[0][4 * i + 1] + off) : 0.0f,
          (2 < nv_a) ? fast::exp2(sc_v[0][4 * i + 2] + off) : 0.0f,
          (3 < nv_a) ? fast::exp2(sc_v[0][4 * i + 3] + off) : 0.0f) : float4(0.0f);
      const float4 f1 = mb_ok ? float4(
          (0 < nv_b) ? fast::exp2(sc_v[1][4 * i + 0] + off) : 0.0f,
          (1 < nv_b) ? fast::exp2(sc_v[1][4 * i + 1] + off) : 0.0f,
          (2 < nv_b) ? fast::exp2(sc_v[1][4 * i + 2] + off) : 0.0f,
          (3 < nv_b) ? fast::exp2(sc_v[1][4 * i + 3] + off) : 0.0f) : float4(0.0f);
      const int4 iq0 = metal::min(int4(metal::rint(f0)), int4(127));
      const int4 iq1 = metal::min(int4(metal::rint(f1)), int4(127));
      #pragma clang loop unroll(full)
      for (short j = 0; j < 4; ++j) {
        pa_ct[0 + 4 * i + j] = int8_t(iq0[j]);
        pa_ct[8 + 4 * i + j] = int8_t(iq1[j]);
      }
      const int4 r4 = iq0 + iq1;
      int rs_i = (r4[0] + r4[1]) + (r4[2] + r4[3]);
      rs_i += simd_shuffle_xor(rs_i, ushort(1));
      rs_i += simd_shuffle_xor(rs_i, ushort(8));
      max_s[i] = mn;
      sum_s[i] = fma(sum_s[i], fac[i], float(rs_i) * bs[i]);
    }
  }

  {
    auto o_ct = pv_op.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(pa_ct)>, metal::remove_addrspace_t<decltype(vb_ct)>, int32_t>();
    #pragma clang loop unroll(full)
    for (short ch_v = 0; ch_v < N_CH; ++ch_v) {
      #pragma clang loop unroll(full)
      for (short r = 0; r < 4; ++r) {
        const device int8_t* vp = vq_base + (size_t)krow[r] * 256ul + (size_t)(ch_v * 32);
        const int r_base = (r >> 1) * 16 + (r & 1) * 4;
        #pragma clang loop unroll(full)
        for (short ch_c = 0; ch_c < 2; ++ch_c) {
          const char4 v4 = *(const device char4*)(vp + ch_c * 16);
          vb_ct[r_base + ch_c * 8 + 0] = v4[0];
          vb_ct[r_base + ch_c * 8 + 1] = v4[1];
          vb_ct[r_base + ch_c * 8 + 2] = v4[2];
          vb_ct[r_base + ch_c * 8 + 3] = v4[3];
        }
      }
      pv_op.run(pa_ct, vb_ct, o_ct);
      #pragma clang loop unroll(full)
      for (short g = 0; g < 16; ++g) {
        const short sl = (g >> 2) & 1;
        of[ch_v * 16 + g] = fma(of[ch_v * 16 + g], fac[sl], float(o_ct[g]) * bs[sl]);
      }
    }
  }
};

for (int step = 0; step < n_full; ++step) {
  run_step(step, false);
}
for (int step = n_full; step < nsteps; ++step) {
  run_step(step, true);
}
}

const device float* vm_ptr = vm + (size_t)kvh * vm_strides[1] + (size_t)(dh * DH_DIM_P) * vm_strides[2];
#pragma clang loop unroll(full)
for (short i = 0; i < 2; ++i) {
  if (i == 1 && !has1) continue;
  const float rr = (sum_s[i] > 0.0f) ? (1.0f / (127.0f * sum_s[i])) : 0.0f;
  const int t_out = (i == 0) ? t0 : t1;
  device T* o_ptr = (device T*)out + ((long)h0 * (long)qL + (long)t_out) * D + dh * DH_DIM_P;
  #pragma clang loop unroll(full)
  for (short ch = 0; ch < 2 * N_CH; ++ch) {
    const int col = ch * 16 + int(fn);
    vec<T, 4> w_out;
    #pragma clang loop unroll(full)
    for (short j = 0; j < 4; ++j) {
      const float vm_c = metal::max(vm_ptr[(size_t)(col + j) * vm_strides[2]], 1e-20f);
      w_out[j] = T(of[(ch >> 1) * 16 + (ch & 1) * 8 + 4 * i + j] * (vm_c * rr));
    }
    *(device vec<T, 4>*)(o_ptr + col) = w_out;
  }
}

#elif QSA_KERNEL == 28

// Paired 2-query wide-KV (BN_K=64, 2x 16x32x32 QK + PV accumulate) NAX INT8 sparse flash-attention prefill (hd=256, ratio=4, gqa=8).
// Uses uint4 + 4x4 xor-shuffle KV loads, double-buffered half4 xchg_h + ks_t SMEM (K28_MODE=0: 9,760 B <= 10 KB, 1 barrier/64 tok;
// K28_MODE=1: 5,664 B <= 8 KB, 2 barriers/64 tok), ZERO K/V/P SMEM staging, and CAP_R=128 merge chunks.
// Inputs: q_q [1, hq, qL, 256] int8, q_s [hq * qL] f32, k_q [1, hkv, kL, 256] int8, k_s [hkv * kL] f32,
//         v_q [1, hkv, kL, 256] int8, vm [1, hkv, 256] f32, blocks [1, qL, KB] int32, params [8] int32.
// Output: out [1, hq, qL, 256] T.
// Grid: (((qL + 1) / 2) * 64, hkv, 1), TG: (64, 1, 1) (2 simdgroups: dh = 0..1 each owning 128 dims of D=256).
constexpr int D = 256;
constexpr int DH_DIM_W = 128;
constexpr int K_SUB = 32;
constexpr int N_CH = DH_DIM_W / K_SUB; // 4
constexpr int PV_K = 32;
constexpr int PV_N = 32;
constexpr int OF_CAP = 64;
constexpr int SB = 8;      // 8 blocks = 32 tokens per sub-tile
constexpr int SB_W = 16;   // 16 blocks = 64 tokens per softmax/barrier/PV-acc step
constexpr int CAP_R = 128;
constexpr int K28_NT = 64;
constexpr float LOG127 = 6.98868468677f;
constexpr float XCHG_SCALE = 1.0f / 64.0f;
constexpr float XCHG_INV = 64.0f;
constexpr bool USE_DB_XCHG = (K28_MODE == 0);
static_assert(GQA == 8, "K28 wide paired INT8 NAX prefill requires GQA == 8");

struct K28SmemDb {
  union {
    half xchg_h[2][2][2][32 * 16]; // 8,192 B ([db][half_idx][dh][32*16])
    int8_t q_stage[2 * 512];       // 1,024 B (initial Q hoist stage)
    struct {
      int blk_tmp[2][CAP_R];       // 1,024 B
      ushort dpre[CAP_R + 1];      //   258 B
    } merge;                       // 1,282 B <= 8,192 B
  };
  uint uni[2 * CAP_R + 4];         // 1,040 B (16-B aligned for ks_t float4 loads)
  float ks_t[2][64];               //   512 B
  int sg_tot[4];                   //    16 B
};                                 // Total: 9,760 B <= 10,240 B

struct K28SmemSb {
  union {
    half xchg_h[2][2][32 * 16];    // 4,096 B ([half_idx][dh][32*16])
    int8_t q_stage[2 * 512];       // 1,024 B
    struct {
      int blk_tmp[2][CAP_R];       // 1,024 B
      ushort dpre[CAP_R + 1];      //   258 B
    } merge;                       // 1,282 B <= 4,096 B
  };
  uint uni[2 * CAP_R + 4];         // 1,040 B
  float ks_t[2][64];               //   512 B
  int sg_tot[4];                   //    16 B
};                                 // Total: 5,664 B <= 8,192 B

static_assert(sizeof(K28SmemDb) <= 10240u, "K28SmemDb must stay <= 10 KB");
static_assert(sizeof(K28SmemSb) <= 8192u, "K28SmemSb must stay <= 8 KB");
constexpr uint K28_SMEM_BYTES = USE_DB_XCHG ? sizeof(K28SmemDb) : sizeof(K28SmemSb);
threadgroup uint4 k28_sm_raw[(K28_SMEM_BYTES + 15u) / 16u];
threadgroup auto& k28_s_db = *(threadgroup K28SmemDb*)k28_sm_raw;
threadgroup auto& k28_s_sb = *(threadgroup K28SmemSb*)k28_sm_raw;

threadgroup int* blk_tmp0 = USE_DB_XCHG ? k28_s_db.merge.blk_tmp[0] : k28_s_sb.merge.blk_tmp[0];
threadgroup int* blk_tmp1 = USE_DB_XCHG ? k28_s_db.merge.blk_tmp[1] : k28_s_sb.merge.blk_tmp[1];
threadgroup ushort* dpre_r = USE_DB_XCHG ? k28_s_db.merge.dpre : k28_s_sb.merge.dpre;
threadgroup uint* uni_r = USE_DB_XCHG ? k28_s_db.uni : k28_s_sb.uni;
threadgroup float (*ks_t_r)[64] = USE_DB_XCHG ? k28_s_db.ks_t : k28_s_sb.ks_t;
threadgroup int* sg_tot_r = USE_DB_XCHG ? k28_s_db.sg_tot : k28_s_sb.sg_tot;
threadgroup int8_t* q_stage = (threadgroup int8_t*)k28_sm_raw;

const int tq = int(threadgroup_position_in_grid.x);
const int kvh = int(threadgroup_position_in_grid.y);
const ushort dh = simdgroup_index_in_threadgroup;
const ushort lane = thread_index_in_simdgroup;
const int tid = int(dh) * 32 + int(lane);
const short qid = lane >> 2;
const short fm = (qid & 4) | ((lane >> 1) & 3);
const short fn = ((qid & 2) | (lane & 1)) * 4;

const int qL = q_q_shape[2];
const int offset = params[0];
const int kL = params[2];
const int KB = params[3];
const float scale2 = as_type<float>(params[4]) * 1.44269504088896340736f;

const int t0 = 2 * tq;
const bool has1 = (t0 + 1) < qL;
const int t1 = has1 ? (t0 + 1) : t0;

const int p0 = offset + t0;
const int c0 = (p0 + 1 > 0) ? ((p0 + 1) >> 2) : 0;
const int tok_end0 = metal::min(p0 + 1, kL);
const int ntail0 = (tok_end0 > (c0 << 2)) ? (tok_end0 - (c0 << 2)) : 0;

const int p1 = p0 + 1;
const int c1 = (p1 + 1 > 0) ? ((p1 + 1) >> 2) : 0;
const int tok_end1 = has1 ? metal::min(p1 + 1, kL) : 0;
const int ntail1 = (has1 && tok_end1 > (c1 << 2)) ? (tok_end1 - (c1 << 2)) : 0;

const long bl_s2 = blocks_strides[2];
const long bl_off0 = (long)t0 * blocks_strides[1];
const long bl_off1 = (long)t1 * blocks_strides[1];

auto find_nsel = [&](long off) -> int {
  if (KB <= 0) return 0;
  if (blocks[off + (long)(KB - 1) * bl_s2] != 0x7fffffff) return KB;
  int lo_b = 0;
  int hi_b = KB - 1;
  while (lo_b < hi_b) {
    const int mid_b = (lo_b + hi_b) >> 1;
    if (blocks[off + (long)mid_b * bl_s2] != 0x7fffffff) {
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

const int h0 = kvh * 8 + fm;
const float qs0_sc = q_s[(size_t)h0 * (size_t)qL + (size_t)t0] * scale2;
const float qs1_sc = has1 ? (q_s[(size_t)h0 * (size_t)qL + (size_t)t1] * scale2) : 0.0f;

constexpr auto qk_desc = mpp::tensor_ops::matmul2d_descriptor(
    16, 32, K_SUB, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
constexpr auto qk_acc_desc = mpp::tensor_ops::matmul2d_descriptor(
    16, 32, K_SUB, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
mpp::tensor_ops::matmul2d<qk_desc, metal::execution_simdgroup> qk_op;
mpp::tensor_ops::matmul2d<qk_acc_desc, metal::execution_simdgroup> qk_op_acc;
tensor<threadgroup int8_t, extents<int, K_SUB, 16>, tensor_inline> Qt(
    q_stage + dh * 512, extents<int, K_SUB, 16>(), array<int, 2>({1, K_SUB}));
auto q_sl = Qt.template slice<K_SUB, 16>(0, 0);
auto qa_ct0 = qk_op.template get_left_input_cooperative_tensor<int8_t, int8_t, int32_t>();
auto qa_ct1 = qk_op.template get_left_input_cooperative_tensor<int8_t, int8_t, int32_t>();
auto qa_ct2 = qk_op.template get_left_input_cooperative_tensor<int8_t, int8_t, int32_t>();
auto qa_ct3 = qk_op.template get_left_input_cooperative_tensor<int8_t, int8_t, int32_t>();
auto kb_ct = qk_op.template get_right_input_cooperative_tensor<int8_t, int8_t, int32_t>();

constexpr auto pv_desc = mpp::tensor_ops::matmul2d_descriptor(
    16, PV_N, PV_K, false, false, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
constexpr auto pv_acc_desc = mpp::tensor_ops::matmul2d_descriptor(
    16, PV_N, PV_K, false, false, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
mpp::tensor_ops::matmul2d<pv_desc, metal::execution_simdgroup> pv_op;
mpp::tensor_ops::matmul2d<pv_acc_desc, metal::execution_simdgroup> pv_op_acc;
auto pa_ct0 = pv_op.template get_left_input_cooperative_tensor<int8_t, int8_t, int32_t>();
auto pa_ct1 = pv_op.template get_left_input_cooperative_tensor<int8_t, int8_t, int32_t>();
auto vb_ct = pv_op.template get_right_input_cooperative_tensor<int8_t, int8_t, int32_t>();

{
  const int qr = int(lane >> 1);
  const int chunk = int(lane & 1) * 16;
  const int hq_r = kvh * 8 + (qr & 7);
  const int q_tok = (qr < 8) ? t0 : t1;
  #pragma clang loop unroll(full)
  for (int ch_q = 0; ch_q < N_CH; ++ch_q) {
    uint4 qv = uint4(0);
    if (qr < 8 || has1) {
      const size_t qoff = ((size_t)hq_r * (size_t)qL + (size_t)q_tok) * 256ul + (size_t)(dh * DH_DIM_W + ch_q * K_SUB + chunk);
      qv = *(const device uint4*)(q_q + qoff);
    }
    *(threadgroup uint4*)(q_stage + dh * 512 + qr * K_SUB + chunk) = qv;
    simdgroup_barrier(mem_flags::mem_threadgroup);
    if (ch_q == 0) qa_ct0.load(q_sl);
    else if (ch_q == 1) qa_ct1.load(q_sl);
    else if (ch_q == 2) qa_ct2.load(q_sl);
    else qa_ct3.load(q_sl);
    simdgroup_barrier(mem_flags::mem_threadgroup);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
}

float of[OF_CAP];
#pragma clang loop unroll(full)
for (short i = 0; i < OF_CAP; ++i) of[i] = 0.0f;
float max_s[2] = {-FLT_MAX, -FLT_MAX};
float sum_s[2] = {0.0f, 0.0f};

const size_t kq_head_base = (size_t)kvh * (size_t)kL * 256ul + (size_t)(dh * DH_DIM_W);
const device int8_t* kq_base_p = k_q + kq_head_base + (size_t)(fn * 4);
const device int8_t* vq_base_p = v_q + kq_head_base + (size_t)(fn * 4);
const device float* ks_base = k_s + (size_t)kvh * (size_t)kL;

const uint s_b0 = lane & 1u;
const uint s_b3 = (lane >> 3) & 1u;
auto transpose_4x4 = [&](uint4 w, thread uint& o0, thread uint& o1, thread uint& o2, thread uint& o3) {
  uint x0 = s_b0 ? w[0] : w[1];
  uint x1 = s_b0 ? w[2] : w[3];
  x0 = simd_shuffle_xor(x0, ushort(1));
  x1 = simd_shuffle_xor(x1, ushort(1));
  const uint t_0 = s_b0 ? x0 : w[0];
  const uint t_1 = s_b0 ? w[1] : x0;
  const uint t_2 = s_b0 ? x1 : w[2];
  const uint t_3 = s_b0 ? w[3] : x1;
  uint y0 = s_b3 ? t_0 : t_2;
  uint y1 = s_b3 ? t_1 : t_3;
  y0 = simd_shuffle_xor(y0, ushort(8));
  y1 = simd_shuffle_xor(y1, ushort(8));
  o0 = s_b3 ? y0 : t_0;
  o1 = s_b3 ? y1 : t_1;
  o2 = s_b3 ? t_2 : y0;
  o3 = s_b3 ? t_3 : y1;
};

auto run_merged_steps = [&](int U, bool has_more_chunks) {
  const int nsteps = (U + SB_W - 1) >> 4;
  if (nsteps == 0) return;

  int b_id_lane = 0, n0_lane = 0, n1_lane = 0;
  auto fetch_step = [&](int u0) {
    b_id_lane = 0; n0_lane = 0; n1_lane = 0;
    if (lane < 16u) {
      const int u = u0 + int(lane);
      if (u < U) {
        const uint e = uni_r[u];
        b_id_lane = int(e & 0xFFFFFFu);
        n0_lane = int((e >> 24) & 7u);
        n1_lane = int((e >> 27) & 7u);
      }
    }
  };
  fetch_step(0);

  for (int step = 0; step < nsteps; ++step) {
    const int u0 = step * SB_W;
    const int cur_sb = step & 1;
    const bool has_h1 = (u0 + SB) < U;

    uint krow0[4], krow1[4];
    #pragma clang loop unroll(full)
    for (short r = 0; r < 4; ++r) {
      const int bid0 = simd_shuffle(b_id_lane, ushort((fm + 8 * r) >> 2));
      krow0[r] = (kL > 0) ? uint(metal::clamp(bid0 * 4 + (fm & 3), 0, kL - 1)) : 0u;
      if (has_h1) {
        const int bid1 = simd_shuffle(b_id_lane, ushort(8 + ((fm + 8 * r) >> 2)));
        krow1[r] = (kL > 0) ? uint(metal::clamp(bid1 * 4 + (fm & 3), 0, kL - 1)) : 0u;
      }
    }

    int nvis0_0[2], nvis1_0[2], nvis0_1[2], nvis1_1[2];
    #pragma clang loop unroll(full)
    for (short f = 0; f < 2; ++f) {
      const ushort src0 = ushort(4 * f + (fn >> 2));
      nvis0_0[f] = simd_shuffle(n0_lane, src0);
      nvis1_0[f] = has1 ? simd_shuffle(n1_lane, src0) : 0;
      if (has_h1) {
        const ushort src1 = ushort(8 + 4 * f + (fn >> 2));
        nvis0_1[f] = simd_shuffle(n0_lane, src1);
        nvis1_1[f] = has1 ? simd_shuffle(n1_lane, src1) : 0;
      } else {
        nvis0_1[f] = 0;
        nvis1_1[f] = 0;
      }
    }
    const int cur_bid_lane = b_id_lane;
    if (step + 1 < nsteps) {
      fetch_step((step + 1) * SB_W);
    }

    auto s_ct0 = qk_op.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(qa_ct0)>, metal::remove_addrspace_t<decltype(kb_ct)>, int32_t>();
    auto s_ct1 = qk_op.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(qa_ct0)>, metal::remove_addrspace_t<decltype(kb_ct)>, int32_t>();

    #pragma clang loop unroll(full)
    for (short ch_64 = 0; ch_64 < 2; ++ch_64) {
      uint o2[4], o3[4];
      #pragma clang loop unroll(full)
      for (short r = 0; r < 4; ++r) {
        const uint4 kw = *(const device uint4*)(kq_base_p + (size_t)krow0[r] * 256ul + (size_t)(ch_64 * 64));
        uint t_o0, t_o1;
        transpose_4x4(kw, t_o0, t_o1, o2[r], o3[r]);
        *(thread uint*)&kb_ct[0 * 16 + r * 4] = t_o0;
        *(thread uint*)&kb_ct[1 * 16 + r * 4] = t_o1;
      }
      if (ch_64 == 0) qk_op.run(qa_ct0, kb_ct, s_ct0);
      else qk_op_acc.run(qa_ct2, kb_ct, s_ct0);
      #pragma clang loop unroll(full)
      for (short r = 0; r < 4; ++r) {
        *(thread uint*)&kb_ct[0 * 16 + r * 4] = o2[r];
        *(thread uint*)&kb_ct[1 * 16 + r * 4] = o3[r];
      }
      if (ch_64 == 0) qk_op_acc.run(qa_ct1, kb_ct, s_ct0);
      else qk_op_acc.run(qa_ct3, kb_ct, s_ct0);
    }

    if (has_h1) {
      #pragma clang loop unroll(full)
      for (short ch_64 = 0; ch_64 < 2; ++ch_64) {
        uint o2[4], o3[4];
        #pragma clang loop unroll(full)
        for (short r = 0; r < 4; ++r) {
          const uint4 kw = *(const device uint4*)(kq_base_p + (size_t)krow1[r] * 256ul + (size_t)(ch_64 * 64));
          uint t_o0, t_o1;
          transpose_4x4(kw, t_o0, t_o1, o2[r], o3[r]);
          *(thread uint*)&kb_ct[0 * 16 + r * 4] = t_o0;
          *(thread uint*)&kb_ct[1 * 16 + r * 4] = t_o1;
        }
        if (ch_64 == 0) qk_op.run(qa_ct0, kb_ct, s_ct1);
        else qk_op_acc.run(qa_ct2, kb_ct, s_ct1);
        #pragma clang loop unroll(full)
        for (short r = 0; r < 4; ++r) {
          *(thread uint*)&kb_ct[0 * 16 + r * 4] = o2[r];
          *(thread uint*)&kb_ct[1 * 16 + r * 4] = o3[r];
        }
        if (ch_64 == 0) qk_op_acc.run(qa_ct1, kb_ct, s_ct1);
        else qk_op_acc.run(qa_ct3, kb_ct, s_ct1);
      }
    }

    if constexpr (!USE_DB_XCHG) {
      if (step > 0) threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    {
      threadgroup half (*xchg_cur)[2][32 * 16] = USE_DB_XCHG ? k28_s_db.xchg_h[cur_sb] : k28_s_sb.xchg_h;
      threadgroup half* mine0 = xchg_cur[0][dh] + lane * 16;
      #pragma clang loop unroll(full)
      for (short i = 0; i < 16; i += 4) {
        *(threadgroup half4*)(mine0 + i) = half4(float4(s_ct0[i], s_ct0[i + 1], s_ct0[i + 2], s_ct0[i + 3]) * XCHG_SCALE);
      }
      if (has_h1) {
        threadgroup half* mine1 = xchg_cur[1][dh] + lane * 16;
        #pragma clang loop unroll(full)
        for (short i = 0; i < 16; i += 4) {
          *(threadgroup half4*)(mine1 + i) = half4(float4(s_ct1[i], s_ct1[i + 1], s_ct1[i + 2], s_ct1[i + 3]) * XCHG_SCALE);
        }
      }
    }

    if (dh == 0u && lane < 16u) {
      const int u = u0 + int(lane);
      float4 kv4 = float4(0.0f);
      if (u < U) {
        const int pos4 = cur_bid_lane * 4;
        if (pos4 + 3 < kL && ((reinterpret_cast<ulong>(ks_base + pos4) & 15ul) == 0ul)) {
          kv4 = *(const device float4*)(ks_base + pos4);
        } else {
          for (int jj = 0; jj < 4; ++jj) {
            if (pos4 + jj < kL) kv4[jj] = ks_base[pos4 + jj];
          }
        }
      }
      *(threadgroup float4*)(ks_t_r[cur_sb] + int(lane) * 4) = kv4;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    threadgroup half (*xchg_peer)[2][32 * 16] = USE_DB_XCHG ? k28_s_db.xchg_h[cur_sb] : k28_s_sb.xchg_h;
    vec<float, 8> sc_v0[2];
    {
      const threadgroup half* peer_h0 = xchg_peer[0][1 - dh] + lane * 16;
      #pragma clang loop unroll(full)
      for (short f = 0; f < 2; ++f) {
        const int nv0 = nvis0_0[f];
        const int nv1 = nvis1_0[f];
        const float4 kv_v4 = *(const threadgroup float4*)(ks_t_r[cur_sb] + 16 * f + int(fn));
        const float4 ph0 = float4(*(const threadgroup half4*)(peer_h0 + 8 * f)) * XCHG_INV;
        const float4 ph1 = float4(*(const threadgroup half4*)(peer_h0 + 8 * f + 4)) * XCHG_INV;
        const float4 sc0_base = qs0_sc * kv_v4;
        const float4 sc1_base = qs1_sc * kv_v4;
        #pragma clang loop unroll(full)
        for (short j = 0; j < 4; ++j) {
          const float sum0 = float(s_ct0[8 * f + j]) + ph0[j];
          const float sum1 = float(s_ct0[8 * f + 4 + j]) + ph1[j];
          sc_v0[f][j] = (j < nv0) ? (sum0 * sc0_base[j]) : -INFINITY;
          sc_v0[f][4 + j] = (j < nv1) ? (sum1 * sc1_base[j]) : -INFINITY;
        }
      }
    }

    vec<float, 8> sc_v1[2];
    if (has_h1) {
      const threadgroup half* peer_h1 = xchg_peer[1][1 - dh] + lane * 16;
      #pragma clang loop unroll(full)
      for (short f = 0; f < 2; ++f) {
        const int nv0 = nvis0_1[f];
        const int nv1 = nvis1_1[f];
        const float4 kv_v4 = *(const threadgroup float4*)(ks_t_r[cur_sb] + 32 + 16 * f + int(fn));
        const float4 ph0 = float4(*(const threadgroup half4*)(peer_h1 + 8 * f)) * XCHG_INV;
        const float4 ph1 = float4(*(const threadgroup half4*)(peer_h1 + 8 * f + 4)) * XCHG_INV;
        const float4 sc0_base = qs0_sc * kv_v4;
        const float4 sc1_base = qs1_sc * kv_v4;
        #pragma clang loop unroll(full)
        for (short j = 0; j < 4; ++j) {
          const float sum0 = float(s_ct1[8 * f + j]) + ph0[j];
          const float sum1 = float(s_ct1[8 * f + 4 + j]) + ph1[j];
          sc_v1[f][j] = (j < nv0) ? (sum0 * sc0_base[j]) : -INFINITY;
          sc_v1[f][4 + j] = (j < nv1) ? (sum1 * sc1_base[j]) : -INFINITY;
        }
      }
    }

    float fac[2] = {1.0f, 1.0f};
    float bs[2] = {0.0f, 0.0f};
    #pragma clang loop unroll(full)
    for (short i = 0; i < 2; ++i) {
      float mb = -INFINITY;
      #pragma clang loop unroll(full)
      for (short f = 0; f < 2; ++f) {
        mb = max(mb, max(max(sc_v0[f][4 * i], sc_v0[f][4 * i + 1]), max(sc_v0[f][4 * i + 2], sc_v0[f][4 * i + 3])));
        if (has_h1) {
          mb = max(mb, max(max(sc_v1[f][4 * i], sc_v1[f][4 * i + 1]), max(sc_v1[f][4 * i + 2], sc_v1[f][4 * i + 3])));
        }
      }
      mb = max(mb, simd_shuffle_xor(mb, ushort(1)));
      mb = max(mb, simd_shuffle_xor(mb, ushort(8)));
      const bool mb_ok = (mb > -1e30f);
      const float mn = max(max_s[i], mb);
      fac[i] = (max_s[i] == -FLT_MAX || mn == -FLT_MAX) ? 0.0f : fast::exp2(max_s[i] - mn);
      bs[i] = (!mb_ok || mn == -FLT_MAX) ? 0.0f : fast::exp2(mb - mn);
      const float off = mb_ok ? (LOG127 - mb) : -100.0f;

      const int nv_0a = (i == 0) ? nvis0_0[0] : nvis1_0[0];
      const int nv_0b = (i == 0) ? nvis0_0[1] : nvis1_0[1];
      const float4 f0a = mb_ok ? float4(
          (0 < nv_0a) ? fast::exp2(sc_v0[0][4 * i + 0] + off) : 0.0f,
          (1 < nv_0a) ? fast::exp2(sc_v0[0][4 * i + 1] + off) : 0.0f,
          (2 < nv_0a) ? fast::exp2(sc_v0[0][4 * i + 2] + off) : 0.0f,
          (3 < nv_0a) ? fast::exp2(sc_v0[0][4 * i + 3] + off) : 0.0f) : float4(0.0f);
      const float4 f0b = mb_ok ? float4(
          (0 < nv_0b) ? fast::exp2(sc_v0[1][4 * i + 0] + off) : 0.0f,
          (1 < nv_0b) ? fast::exp2(sc_v0[1][4 * i + 1] + off) : 0.0f,
          (2 < nv_0b) ? fast::exp2(sc_v0[1][4 * i + 2] + off) : 0.0f,
          (3 < nv_0b) ? fast::exp2(sc_v0[1][4 * i + 3] + off) : 0.0f) : float4(0.0f);
      const int4 iq0a = metal::min(int4(metal::rint(f0a)), int4(127));
      const int4 iq0b = metal::min(int4(metal::rint(f0b)), int4(127));
      #pragma clang loop unroll(full)
      for (short j = 0; j < 4; ++j) {
        pa_ct0[0 + 4 * i + j] = int8_t(iq0a[j]);
        pa_ct0[8 + 4 * i + j] = int8_t(iq0b[j]);
      }
      int4 r4 = iq0a + iq0b;

      if (has_h1) {
        const int nv_1a = (i == 0) ? nvis0_1[0] : nvis1_1[0];
        const int nv_1b = (i == 0) ? nvis0_1[1] : nvis1_1[1];
        const float4 f1a = mb_ok ? float4(
            (0 < nv_1a) ? fast::exp2(sc_v1[0][4 * i + 0] + off) : 0.0f,
            (1 < nv_1a) ? fast::exp2(sc_v1[0][4 * i + 1] + off) : 0.0f,
            (2 < nv_1a) ? fast::exp2(sc_v1[0][4 * i + 2] + off) : 0.0f,
            (3 < nv_1a) ? fast::exp2(sc_v1[0][4 * i + 3] + off) : 0.0f) : float4(0.0f);
        const float4 f1b = mb_ok ? float4(
            (0 < nv_1b) ? fast::exp2(sc_v1[1][4 * i + 0] + off) : 0.0f,
            (1 < nv_1b) ? fast::exp2(sc_v1[1][4 * i + 1] + off) : 0.0f,
            (2 < nv_1b) ? fast::exp2(sc_v1[1][4 * i + 2] + off) : 0.0f,
            (3 < nv_1b) ? fast::exp2(sc_v1[1][4 * i + 3] + off) : 0.0f) : float4(0.0f);
        const int4 iq1a = metal::min(int4(metal::rint(f1a)), int4(127));
        const int4 iq1b = metal::min(int4(metal::rint(f1b)), int4(127));
        #pragma clang loop unroll(full)
        for (short j = 0; j < 4; ++j) {
          pa_ct1[0 + 4 * i + j] = int8_t(iq1a[j]);
          pa_ct1[8 + 4 * i + j] = int8_t(iq1b[j]);
        }
        r4 += iq1a + iq1b;
      }

      int rs_i = (r4[0] + r4[1]) + (r4[2] + r4[3]);
      rs_i += simd_shuffle_xor(rs_i, ushort(1));
      rs_i += simd_shuffle_xor(rs_i, ushort(8));
      max_s[i] = mn;
      sum_s[i] = fma(sum_s[i], fac[i], float(rs_i) * bs[i]);
    }

    {
      auto o_ct = pv_op.template get_destination_cooperative_tensor<
          metal::remove_addrspace_t<decltype(pa_ct0)>, metal::remove_addrspace_t<decltype(vb_ct)>, int32_t>();
      #pragma clang loop unroll(full)
      for (short ch_64 = 0; ch_64 < 2; ++ch_64) {
        uint o2_0[4], o3_0[4], o2_1[4], o3_1[4];
        #pragma clang loop unroll(full)
        for (short r = 0; r < 4; ++r) {
          const uint4 vw = *(const device uint4*)(vq_base_p + (size_t)krow0[r] * 256ul + (size_t)(ch_64 * 64));
          uint t_o0, t_o1;
          transpose_4x4(vw, t_o0, t_o1, o2_0[r], o3_0[r]);
          const int r_base = (r >> 1) * 16 + (r & 1) * 4;
          *(thread uint*)&vb_ct[r_base + 0] = t_o0;
          *(thread uint*)&vb_ct[r_base + 8] = t_o1;
        }
        pv_op.run(pa_ct0, vb_ct, o_ct);
        if (has_h1) {
          #pragma clang loop unroll(full)
          for (short r = 0; r < 4; ++r) {
            const uint4 vw = *(const device uint4*)(vq_base_p + (size_t)krow1[r] * 256ul + (size_t)(ch_64 * 64));
            uint t_o0, t_o1;
            transpose_4x4(vw, t_o0, t_o1, o2_1[r], o3_1[r]);
            const int r_base = (r >> 1) * 16 + (r & 1) * 4;
            *(thread uint*)&vb_ct[r_base + 0] = t_o0;
            *(thread uint*)&vb_ct[r_base + 8] = t_o1;
          }
          pv_op_acc.run(pa_ct1, vb_ct, o_ct);
        }
        const short base0 = ch_64 * 32;
        #pragma clang loop unroll(full)
        for (short g = 0; g < 16; ++g) {
          const short sl = (g >> 2) & 1;
          of[base0 + g] = fma(of[base0 + g], fac[sl], float(o_ct[g]) * bs[sl]);
        }

        #pragma clang loop unroll(full)
        for (short r = 0; r < 4; ++r) {
          const int r_base = (r >> 1) * 16 + (r & 1) * 4;
          *(thread uint*)&vb_ct[r_base + 0] = o2_0[r];
          *(thread uint*)&vb_ct[r_base + 8] = o3_0[r];
        }
        pv_op.run(pa_ct0, vb_ct, o_ct);
        if (has_h1) {
          #pragma clang loop unroll(full)
          for (short r = 0; r < 4; ++r) {
            const int r_base = (r >> 1) * 16 + (r & 1) * 4;
            *(thread uint*)&vb_ct[r_base + 0] = o2_1[r];
            *(thread uint*)&vb_ct[r_base + 8] = o3_1[r];
          }
          pv_op_acc.run(pa_ct1, vb_ct, o_ct);
        }
        const short base1 = base0 + 16;
        #pragma clang loop unroll(full)
        for (short g = 0; g < 16; ++g) {
          const short sl = (g >> 2) & 1;
          of[base1 + g] = fma(of[base1 + g], fac[sl], float(o_ct[g]) * bs[sl]);
        }
      }
    }
  }
  if (has_more_chunks) threadgroup_barrier(mem_flags::mem_threadgroup);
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

  for (int i = tid; i < nsel_a_load; i += K28_NT) {
    blk_tmp0[i] = blocks[bl_off0 + (long)(ia + i) * bl_s2];
  }
  for (int j = tid; j < nsel_b_load; j += K28_NT) {
    blk_tmp1[j] = blocks[bl_off1 + (long)(ib + j) * bl_s2];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  auto ea = [&](int i) -> int { return i < nsel_a_load ? blk_tmp0[i] : c0; };
  auto eb = [&](int j) -> int { return j < nsel_b_load ? blk_tmp1[j] : c1; };

  int la_c = na_max;
  int lb_c = nb_max;
  if (ia + CAP_R < LA || ib + CAP_R < LB) {
    const int next_a = (ia + CAP_R < LA)
        ? ((ia + CAP_R < nsel0) ? blocks[bl_off0 + (long)(ia + CAP_R) * bl_s2] : c0)
        : 0x7fffffff;
    const int next_b = (ib + CAP_R < LB)
        ? ((ib + CAP_R < nsel1) ? blocks[bl_off1 + (long)(ib + CAP_R) * bl_s2] : c1)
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

  auto lowA = [&](int x) -> int {
    int lo = 0, hi = la_c;
    while (lo < hi) {
      const int m = (lo + hi) >> 1;
      if (ea(m) < x) lo = m + 1; else hi = m;
    }
    return lo;
  };
  auto lowB = [&](int x) -> int {
    int lo = 0, hi = lb_c;
    while (lo < hi) {
      const int m = (lo + hi) >> 1;
      if (eb(m) < x) lo = m + 1; else hi = m;
    }
    return lo;
  };

  constexpr int RUN = (CAP_R + 1 + K28_NT - 1) / K28_NT; // 3
  const int j0 = tid * RUN;
  uint dup = 0u;
  int cnt = 0;
  for (int r = 0; r < RUN && j0 + r < lb_c; ++r) {
    const int x = eb(j0 + r);
    const int l = lowA(x);
    if (l < la_c && ea(l) == x) {
      dup |= (1u << r);
      ++cnt;
    }
  }
  int pre = simd_prefix_exclusive_sum(cnt);
  const int tot = simd_sum(cnt);
  if (lane == 0) sg_tot_r[dh] = tot;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (dh == 1u) pre += sg_tot_r[0];
  const int dups = sg_tot_r[0] + sg_tot_r[1];
  for (int r = 0; r < RUN && j0 + r < lb_c; ++r) {
    dpre_r[j0 + r] = ushort(pre);
    pre += int((dup >> r) & 1u);
  }
  if (tid == 0) dpre_r[lb_c] = ushort(dups);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (int i = tid; i < la_c; i += K28_NT) {
    const int x = ea(i);
    const int l = lowB(x);
    const bool both = l < lb_c && eb(l) == x;
    const uint n0 = uint(metal::clamp(tok_end0 - x * 4, 0, 4));
    const uint n1 = both ? uint(metal::clamp(tok_end1 - x * 4, 0, 4)) : 0u;
    uni_r[i + l - int(dpre_r[l])] = uint(x) | (n0 << 24) | (n1 << 27);
  }
  for (int j = tid; j < lb_c; j += K28_NT) {
    const int x = eb(j);
    const int l = lowA(x);
    if (l < la_c && ea(l) == x) continue;
    const uint n1 = uint(metal::clamp(tok_end1 - x * 4, 0, 4));
    uni_r[j - int(dpre_r[j]) + l] = uint(x) | (n1 << 27);
  }
  const int U = la_c + lb_c - dups;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  ia += la_c;
  ib += lb_c;

  if (U == 0) {
    if (la_c == 0 && lb_c == 0) break;
    continue;
  }
  run_merged_steps(U, (ia < LA || ib < LB));
}

const device float* vm_ptr = vm + (size_t)kvh * vm_strides[1] + (size_t)(dh * DH_DIM_W) * vm_strides[2];
#pragma clang loop unroll(full)
for (short i = 0; i < 2; ++i) {
  if (i == 1 && !has1) continue;
  const float rr = (sum_s[i] > 0.0f) ? (1.0f / (127.0f * sum_s[i])) : 0.0f;
  const int t_out = (i == 0) ? t0 : t1;
  device T* o_ptr = (device T*)out + ((long)h0 * (long)qL + (long)t_out) * D + dh * DH_DIM_W;
  #pragma clang loop unroll(full)
  for (short ch = 0; ch < 2 * N_CH; ++ch) {
    const int col = ch * 16 + int(fn);
    vec<T, 4> w_out;
    #pragma clang loop unroll(full)
    for (short j = 0; j < 4; ++j) {
      const float vm_c = metal::max(vm_ptr[(size_t)(col + j) * vm_strides[2]], 1e-20f);
      w_out[j] = T(of[(ch >> 1) * 16 + (ch & 1) * 8 + 4 * i + j] * (vm_c * rr));
    }
    *(device vec<T, 4>*)(o_ptr + col) = w_out;
  }
}

#elif QSA_KERNEL == 29

// Dense causal native-tensor NAX 16x32x128 INT8 QK + 16x128x32 INT8 PV SDPA prefill (hd=256, gqa=8).
// Supports K27_NSG=4 (2 query pairs = 32 Q rows) and K27_NSG=8 (4 query pairs = 64 Q rows) sharing K/V 2x-4x
// across pairs, zero kb_ct/vb_ct VGPR staging (direct device int8 tensor_inline slices), and reverse causal
// TG scheduling (tq = n_tq - 1 - tq_raw).
// Inputs: q_q [1, hq, qL, 256] int8, q_s [hq * qL] f32, k_q [1, hkv, kL, 256] int8, k_s [hkv * kL] f32,
//         v_q [1, hkv, kL, 256] int8, vm [1, hkv, 256] f32, params [8] int32.
// Output: out [1, hq, qL, 256] T.
// Grid: (((qL + K27_NSG - 1) / K27_NSG) * K27_NSG * 32, hkv, 1), TG: (K27_NSG * 32, 1, 1).
constexpr int D = 256;
constexpr int DH_DIM_P = 128;
constexpr int BK = 32;
constexpr int OC = 64;
constexpr float LOG127 = 6.98868468677f;
constexpr float XCHG_SCALE = 1.0f / 64.0f;
constexpr float XCHG_INV = 64.0f;
static_assert(GQA == 8, "K27v2 dense causal INT8 NAX prefill requires GQA == 8");
static_assert(K27_NSG == 4 || K27_NSG == 8, "K27v2 requires K27_NSG == 4 or 8");
constexpr int XCHG_BUF = (K27_NSG <= 4) ? 2 : 1;

struct K27V2Smem {
  union {
    half xchg_h[XCHG_BUF][K27_NSG][32 * 16]; // 8,192 B
    int8_t q_stage[4 * 2048];                // 8,192 B (up to 4 SGs * 16x128 Q hoist)
  };
};
static_assert(sizeof(K27V2Smem) <= 8192u, "K27V2Smem must stay <= 8 KB");
threadgroup uint4 k27v2_sm_raw[(sizeof(K27V2Smem) + 15u) / 16u];
threadgroup auto& k27v2_sm = *(threadgroup K27V2Smem*)k27v2_sm_raw;

const int qL = q_q_shape[2];
const int n_tq = (qL + K27_NSG - 1) / K27_NSG;
const int tq_raw = int(threadgroup_position_in_grid.x);
if (tq_raw >= n_tq) return;
const int tq = n_tq - 1 - tq_raw;
const int kvh = int(threadgroup_position_in_grid.y);
const ushort sg = simdgroup_index_in_threadgroup;
const ushort pair = sg >> 1;
const ushort dh = sg & 1;
const ushort peer_sg = sg ^ 1;
const ushort lane = thread_index_in_simdgroup;
const short qid = lane >> 2;
const short fm = (qid & 4) | ((lane >> 1) & 3);
const short fn = ((qid & 2) | (lane & 1)) * 4;

const int offset = params[0];
const int kL = params[1];
const float scale2 = as_type<float>(params[2]) * 1.44269504088896340736f;

const int tg_q0 = tq * K27_NSG;
const int t0 = tg_q0 + int(pair) * 2;
const bool has0 = t0 < qL;
const bool has1 = (t0 + 1) < qL;
const int t1 = has1 ? (t0 + 1) : (has0 ? t0 : 0);

const int tok_end0 = has0 ? metal::max(0, metal::min(offset + t0 + 1, kL)) : 0;
const int tok_end1 = has1 ? metal::max(0, metal::min(offset + t0 + 2, kL)) : tok_end0;

const int tg_last_q = metal::min(tg_q0 + K27_NSG - 1, qL - 1);
const int tg_tok_end = (tg_q0 < qL) ? metal::max(0, metal::min(offset + tg_last_q + 1, kL)) : 0;
const int tg_first_tok_end = (tg_q0 < qL) ? metal::max(0, metal::min(offset + tg_q0 + 1, kL)) : 0;
const int tg_nsteps = (tg_tok_end + 31) >> 5;
const int n_full = ((tg_q0 + K27_NSG) <= qL) ? (tg_first_tok_end >> 5) : 0;

const int h0 = kvh * 8 + fm;
const float qs0_sc = has0 ? (q_s[(size_t)h0 * (size_t)qL + (size_t)t0] * scale2) : 0.0f;
const float qs1_sc = has1 ? (q_s[(size_t)h0 * (size_t)qL + (size_t)t1] * scale2) : 0.0f;

constexpr auto qk_desc = mpp::tensor_ops::matmul2d_descriptor(
    16, BK, DH_DIM_P, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
mpp::tensor_ops::matmul2d<qk_desc, metal::execution_simdgroup> qk_op;
constexpr auto pv_desc = mpp::tensor_ops::matmul2d_descriptor(
    16, DH_DIM_P, BK, false, false, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
mpp::tensor_ops::matmul2d<pv_desc, metal::execution_simdgroup> pv_op;

const size_t kq_head_base = (size_t)kvh * (size_t)k_q_strides[1] + (size_t)(dh * DH_DIM_P);
const size_t vq_head_base = (size_t)kvh * (size_t)v_q_strides[1] + (size_t)(dh * DH_DIM_P);
tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> Kt(
    (device int8_t*)k_q + kq_head_base, dextents<int32_t, 2>(DH_DIM_P, kL),
    array<int32_t, 2>({1, int32_t(k_q_strides[2])}));
tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> Vt(
    (device int8_t*)v_q + vq_head_base, dextents<int32_t, 2>(DH_DIM_P, kL),
    array<int32_t, 2>({1, int32_t(v_q_strides[2])}));

auto qa_ct = qk_op.template get_left_input_cooperative_tensor<int8_t, int8_t, int32_t>();
auto k_sl0 = Kt.template slice<DH_DIM_P, BK>(0, 0);
auto v_sl0 = Vt.template slice<DH_DIM_P, BK>(0, 0);
auto s_ct = qk_op.template get_destination_cooperative_tensor<
    metal::remove_addrspace_t<decltype(qa_ct)>, decltype(k_sl0), int32_t>();
auto pa_ct = pv_op.template get_left_input_cooperative_tensor<int8_t, int8_t, int32_t>();
auto o_ct = pv_op.template get_destination_cooperative_tensor<
    metal::remove_addrspace_t<decltype(pa_ct)>, decltype(v_sl0), int32_t>();

{
  const int qr = int(lane >> 1);
  const int c0 = int(lane & 1) * 64;
  const int hq_r = kvh * 8 + (qr & 7);
  const bool valid_row = (qr < 8) ? has0 : has1;
  const int q_tok = (qr < 8) ? t0 : t1;
  const size_t q_row_off = valid_row
      ? (((size_t)hq_r * (size_t)qL + (size_t)q_tok) * 256ul + (size_t)(dh * DH_DIM_P))
      : 0ul;
  const ushort wave_slot = sg & 3;
  tensor<threadgroup int8_t, extents<int, DH_DIM_P, 16>, tensor_inline> Qt(
      k27v2_sm.q_stage + int(wave_slot) * 2048, extents<int, DH_DIM_P, 16>(), array<int, 2>({1, DH_DIM_P}));
  auto q_sl = Qt.template slice<DH_DIM_P, 16>(0, 0);
  if (sg < 4u) {
    #pragma clang loop unroll(full)
    for (int i = 0; i < 4; ++i) {
      const int chunk = c0 + i * 16;
      const uint4 qv = valid_row ? *(const device uint4*)(q_q + q_row_off + (size_t)chunk) : uint4(0);
      *(threadgroup uint4*)(k27v2_sm.q_stage + int(wave_slot) * 2048 + qr * DH_DIM_P + chunk) = qv;
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    qa_ct.load(q_sl);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (K27_NSG > 4 && sg >= 4u) {
    #pragma clang loop unroll(full)
    for (int i = 0; i < 4; ++i) {
      const int chunk = c0 + i * 16;
      const uint4 qv = valid_row ? *(const device uint4*)(q_q + q_row_off + (size_t)chunk) : uint4(0);
      *(threadgroup uint4*)(k27v2_sm.q_stage + int(wave_slot) * 2048 + qr * DH_DIM_P + chunk) = qv;
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    qa_ct.load(q_sl);
  }
  if (K27_NSG > 4) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

float of[OC];
#pragma clang loop unroll(full)
for (short i = 0; i < OC; ++i) of[i] = 0.0f;
float max_s[2] = {-FLT_MAX, -FLT_MAX};
float sum_s[2] = {0.0f, 0.0f};

const device float* ks_base = k_s + (size_t)kvh * (size_t)kL;

auto run_step = [&](int step, bool is_tail) {
  if (XCHG_BUF == 1 && step > 0) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  const int cur_sb = (XCHG_BUF == 2) ? (step & 1) : 0;
  const int k_start = step << 5;
  const bool pair_active = has0 && (k_start < tok_end1);

  float fac[2] = {1.0f, 1.0f};
  float bs[2] = {0.0f, 0.0f};

  if (pair_active) {
    auto k_sl = Kt.template slice<DH_DIM_P, BK>(0, k_start);
    qk_op.run(qa_ct, k_sl, s_ct);

    threadgroup half* mine = k27v2_sm.xchg_h[cur_sb][sg] + lane * 16;
    #pragma clang loop unroll(full)
    for (short i = 0; i < 16; i += 4) {
      *(threadgroup half4*)(mine + i) = half4(float4(s_ct[i], s_ct[i + 1], s_ct[i + 2], s_ct[i + 3]) * XCHG_SCALE);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (pair_active) {
    const threadgroup half* peer_h = k27v2_sm.xchg_h[cur_sb][peer_sg] + lane * 16;
    vec<float, 8> sc_v[2];
    int nvis0[2], nvis1[2];
    #pragma clang loop unroll(full)
    for (short f = 0; f < 2; ++f) {
      const int col_base = k_start + 16 * int(f) + int(fn);
      const int nv0 = is_tail ? metal::clamp(tok_end0 - col_base, 0, 4) : 4;
      const int nv1 = is_tail ? (has1 ? metal::clamp(tok_end1 - col_base, 0, 4) : 0) : (has1 ? 4 : 0);
      nvis0[f] = nv0;
      nvis1[f] = nv1;
      float4 kv_v4 = float4(0.0f);
      if (!is_tail && ((reinterpret_cast<ulong>(ks_base + col_base) & 15ul) == 0ul)) {
        kv_v4 = *(const device float4*)(ks_base + col_base);
      } else {
        #pragma clang loop unroll(full)
        for (short j = 0; j < 4; ++j) {
          const int kc = col_base + int(j);
          kv_v4[j] = (kc < kL) ? ks_base[kc] : 0.0f;
        }
      }
      const float4 ph0 = float4(*(const threadgroup half4*)(peer_h + 8 * f)) * XCHG_INV;
      const float4 ph1 = float4(*(const threadgroup half4*)(peer_h + 8 * f + 4)) * XCHG_INV;
      const float4 sc0_base = qs0_sc * kv_v4;
      const float4 sc1_base = qs1_sc * kv_v4;
      #pragma clang loop unroll(full)
      for (short j = 0; j < 4; ++j) {
        const float sum0 = float(s_ct[8 * f + j]) + ph0[j];
        const float sum1 = float(s_ct[8 * f + 4 + j]) + ph1[j];
        sc_v[f][j] = (j < nv0) ? (sum0 * sc0_base[j]) : -INFINITY;
        sc_v[f][4 + j] = (j < nv1) ? (sum1 * sc1_base[j]) : -INFINITY;
      }
    }

    #pragma clang loop unroll(full)
    for (short i = 0; i < 2; ++i) {
      float mb = -INFINITY;
      #pragma clang loop unroll(full)
      for (short f = 0; f < 2; ++f) {
        mb = max(mb, max(max(sc_v[f][4 * i], sc_v[f][4 * i + 1]), max(sc_v[f][4 * i + 2], sc_v[f][4 * i + 3])));
      }
      mb = max(mb, simd_shuffle_xor(mb, ushort(1)));
      mb = max(mb, simd_shuffle_xor(mb, ushort(8)));
      const bool mb_ok = (mb > -1e30f);
      const float mn = max(max_s[i], mb);
      fac[i] = (max_s[i] == -FLT_MAX || mn == -FLT_MAX) ? 0.0f : fast::exp2(max_s[i] - mn);
      bs[i] = (!mb_ok || mn == -FLT_MAX) ? 0.0f : fast::exp2(mb - mn);
      const float off = mb_ok ? (LOG127 - mb) : -100.0f;
      const int nv_a = (i == 0) ? nvis0[0] : nvis1[0];
      const int nv_b = (i == 0) ? nvis0[1] : nvis1[1];
      const float4 f0 = mb_ok ? float4(
          (0 < nv_a) ? fast::exp2(sc_v[0][4 * i + 0] + off) : 0.0f,
          (1 < nv_a) ? fast::exp2(sc_v[0][4 * i + 1] + off) : 0.0f,
          (2 < nv_a) ? fast::exp2(sc_v[0][4 * i + 2] + off) : 0.0f,
          (3 < nv_a) ? fast::exp2(sc_v[0][4 * i + 3] + off) : 0.0f) : float4(0.0f);
      const float4 f1 = mb_ok ? float4(
          (0 < nv_b) ? fast::exp2(sc_v[1][4 * i + 0] + off) : 0.0f,
          (1 < nv_b) ? fast::exp2(sc_v[1][4 * i + 1] + off) : 0.0f,
          (2 < nv_b) ? fast::exp2(sc_v[1][4 * i + 2] + off) : 0.0f,
          (3 < nv_b) ? fast::exp2(sc_v[1][4 * i + 3] + off) : 0.0f) : float4(0.0f);
      const int4 iq0 = metal::min(int4(metal::rint(f0)), int4(127));
      const int4 iq1 = metal::min(int4(metal::rint(f1)), int4(127));
      #pragma clang loop unroll(full)
      for (short j = 0; j < 4; ++j) {
        pa_ct[0 + 4 * i + j] = int8_t(iq0[j]);
        pa_ct[8 + 4 * i + j] = int8_t(iq1[j]);
      }
      const int4 r4 = iq0 + iq1;
      int rs_i = (r4[0] + r4[1]) + (r4[2] + r4[3]);
      rs_i += simd_shuffle_xor(rs_i, ushort(1));
      rs_i += simd_shuffle_xor(rs_i, ushort(8));
      max_s[i] = mn;
      sum_s[i] = fma(sum_s[i], fac[i], float(rs_i) * bs[i]);
    }

    auto v_sl = Vt.template slice<DH_DIM_P, BK>(0, k_start);
    pv_op.run(pa_ct, v_sl, o_ct);
    #pragma clang loop unroll(full)
    for (short g = 0; g < OC; ++g) {
      const short sl = (g >> 2) & 1;
      of[g] = fma(of[g], fac[sl], float(o_ct[g]) * bs[sl]);
    }
  }
};

for (int step = 0; step < n_full; ++step) {
  run_step(step, false);
}
for (int step = n_full; step < tg_nsteps; ++step) {
  run_step(step, true);
}

const device float* vm_ptr = vm + (size_t)kvh * vm_strides[1] + (size_t)(dh * DH_DIM_P) * vm_strides[2];
#pragma clang loop unroll(full)
for (short i = 0; i < 2; ++i) {
  if (i == 0 ? !has0 : !has1) continue;
  const float rr = (sum_s[i] > 0.0f) ? (1.0f / (127.0f * sum_s[i])) : 0.0f;
  const int t_out = (i == 0) ? t0 : t1;
  device T* o_ptr = (device T*)out + ((long)h0 * (long)qL + (long)t_out) * D + dh * DH_DIM_P;
  #pragma clang loop unroll(full)
  for (short ch = 0; ch < 8; ++ch) {
    const int col = ch * 16 + int(fn);
    vec<T, 4> w_out;
    #pragma clang loop unroll(full)
    for (short j = 0; j < 4; ++j) {
      const float vm_c = metal::max(vm_ptr[(size_t)(col + j) * vm_strides[2]], 1e-20f);
      w_out[j] = T(of[ch * 8 + 4 * i + j] * (vm_c * rr));
    }
    *(device vec<T, 4>*)(o_ptr + col) = w_out;
  }
}

#elif QSA_KERNEL == 31

#ifndef K31_FAST
#define K31_FAST 0
#endif

// Fast fused prefill attention Q/K/V prep + Q INT8 quant (bf16, HK=2, RD=64, HQ%8==0, S>=64):
//   - Q TGs ((HQ/8)*S): 8 SGs = 8 Q heads of same token t, shared cs_s[32]/sn_s[32] SMEM, simd_shuffle_xor(4u) RoPE
//   - KV TGs (ceilDiv(S,2)): 2 tokens x (2 K SGs + 2 V SGs), shared cs_s[2][32]/sn_s[2][32] SMEM, simd_shuffle_xor(4u) RoPE
// Grid: (((HQ / 8) * S + (S + 1) / 2) * 256, 1, 1), TG: (256, 1, 1).
constexpr uint HD = 256u;
const int S = params[0];
const int offset = params[1];
const int RD = params[2];
const float rope_theta = as_type<float>(params[3]);
const float eps = as_type<float>(params[4]);
const int HQ = params[5];
const int HK = params[6];

const uint sg = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const uint tid = sg * 32u + lane;
const uint base = lane * 8u;
const uint tg_id = threadgroup_position_in_grid.x;
const uint n_hg = uint(HQ / 8);
const uint q_tg_count = n_hg * uint(S);
const uint kv_tg_count = uint(S + 1) >> 1;
if (tg_id >= q_tg_count + kv_tg_count) return;

threadgroup float cs_s[2][32];
threadgroup float sn_s[2][32];

const uint half_rd = uint(RD) >> 1;
const float inv_half_dim = (RD > 0) ? (1.0f / float(half_rd)) : 0.0f;
const float log2_theta = (RD > 0) ? metal::precise::log2(rope_theta) : 0.0f;

if (tg_id < q_tg_count) {
  const uint t = tg_id / n_hg;
  const uint head_group = tg_id % n_hg;
  const uint head = head_group * 8u + sg;
  const uint local_row = head * uint(S) + t;

  if (tid < 32u) {
    const float pos = float(offset + int(t));
    const float inv_freq = metal::precise::exp2(-float(tid) * inv_half_dim * log2_theta);
    const float ang = pos * inv_freq;
    cs_s[0][tid] = metal::precise::cos(ang);
    sn_s[0][tid] = metal::precise::sin(ang);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const size_t q_s1 = (size_t)q_proj_strides[1];
  const size_t q_s2 = (size_t)q_proj_strides[2];
  const device T* src = q_proj + (size_t)t * q_s1 + (size_t)head * 512ul * q_s2;

  float xf[8];
  float acc = 0.0f;
  if (q_s2 == 1ul && ((reinterpret_cast<ulong>(src + base)) & 15ul) == 0ul) {
    const uint4 xu = *(const device uint4*)(src + base);
    tnx_unpack8_f32(xu, xf);
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < 8u; ++i) acc = metal::fma(xf[i], xf[i], acc);
  } else if (q_s2 == 1ul && ((reinterpret_cast<ulong>(src + base)) & 7ul) == 0ul) {
    const vec<T, 4> xv0 = *(const device vec<T, 4>*)(src + base);
    const vec<T, 4> xv1 = *(const device vec<T, 4>*)(src + base + 4u);
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < 4u; ++i) {
      const float v0 = float(xv0[i]);
      const float v1 = float(xv1[i]);
      xf[i] = v0;
      xf[4u + i] = v1;
      acc = metal::fma(v0, v0, acc);
      acc = metal::fma(v1, v1, acc);
    }
  } else {
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < 8u; ++i) {
      const float v = float(src[(size_t)(base + i) * q_s2]);
      xf[i] = v;
      acc = metal::fma(v, v, acc);
    }
  }
  acc = simd_sum(acc);
  const float inv = metal::precise::rsqrt(acc / float(HD) + eps);

  const size_t qw_s0 = (size_t)qw_strides[0];
  float nf[8];
  vec<QT, 4> wv0, wv1;
  if constexpr (sizeof(QT) == 2) {
    if (qw_s0 == 1ul && ((reinterpret_cast<ulong>(qw + base)) & 15ul) == 0ul) {
      const uint4 wu = *(const device uint4*)(qw + base);
      wv0 = as_type<vec<QT, 4>>(wu.xy);
      wv1 = as_type<vec<QT, 4>>(wu.zw);
    } else if (qw_s0 == 1ul && ((reinterpret_cast<ulong>(qw + base)) & 7ul) == 0ul) {
      wv0 = *(const device vec<QT, 4>*)(qw + base);
      wv1 = *(const device vec<QT, 4>*)(qw + base + 4u);
    } else {
      #pragma clang loop unroll(full)
      for (uint i = 0u; i < 4u; ++i) {
        wv0[i] = qw[(size_t)(base + i) * qw_s0];
        wv1[i] = qw[(size_t)(base + 4u + i) * qw_s0];
      }
    }
  } else {
    if (qw_s0 == 1ul && ((reinterpret_cast<ulong>(qw + base)) & 15ul) == 0ul) {
      wv0 = *(const device vec<QT, 4>*)(qw + base);
      wv1 = *(const device vec<QT, 4>*)(qw + base + 4u);
    } else {
      #pragma clang loop unroll(full)
      for (uint i = 0u; i < 4u; ++i) {
        wv0[i] = qw[(size_t)(base + i) * qw_s0];
        wv1[i] = qw[(size_t)(base + 4u + i) * qw_s0];
      }
    }
  }
  #pragma clang loop unroll(full)
  for (uint i = 0u; i < 4u; ++i) {
    nf[i] = float(T((xf[i] * inv) * float(wv0[i])));
    nf[4u + i] = float(T((xf[4u + i] * inv) * float(wv1[i])));
  }

  float np[8];
  #pragma clang loop unroll(full)
  for (uint i = 0u; i < 8u; ++i) {
    np[i] = simd_shuffle_xor(nf[i], 4u);
  }

  float rf[8];
  float amax = 0.0f;
  if (lane < 4u) {
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < 8u; ++i) {
      const uint d = base + i;
      const T r = T(nf[i] * cs_s[0][d] - np[i] * sn_s[0][d]);
      const float vf = float(r);
      rf[i] = vf;
      amax = metal::max(amax, metal::fabs(vf));
    }
  } else if (lane < 8u) {
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < 8u; ++i) {
      const uint d = (base + i) - 32u;
      const T r = T(np[i] * sn_s[0][d] + nf[i] * cs_s[0][d]);
      const float vf = float(r);
      rf[i] = vf;
      amax = metal::max(amax, metal::fabs(vf));
    }
  } else {
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < 8u; ++i) {
      const float vf = nf[i];
      rf[i] = vf;
      amax = metal::max(amax, metal::fabs(vf));
    }
  }
  amax = simd_max(amax);
  const float qsc = metal::max(amax, 1e-20f) / 127.0f;
#if K31_FAST != 0
  const float inv_qsc = metal::precise::divide(1.0f, qsc);
  const char4 cq0 = char4(metal::clamp(int4(metal::rint(float4(rf[0], rf[1], rf[2], rf[3]) * inv_qsc)), int4(-127), int4(127)));
  const char4 cq1 = char4(metal::clamp(int4(metal::rint(float4(rf[4], rf[5], rf[6], rf[7]) * inv_qsc)), int4(-127), int4(127)));
#else
  const char4 cq0 = char4(metal::clamp(int4(metal::rint(float4(rf[0], rf[1], rf[2], rf[3]) / qsc)), int4(-127), int4(127)));
  const char4 cq1 = char4(metal::clamp(int4(metal::rint(float4(rf[4], rf[5], rf[6], rf[7]) / qsc)), int4(-127), int4(127)));
#endif
  device int8_t* q_dst = q_q + (size_t)local_row * 256ul + (size_t)base;
  *(device uint2*)q_dst = uint2(as_type<uint>(cq0), as_type<uint>(cq1));
  if (lane == 0u) q_s[local_row] = qsc;
} else {
  const uint kv_tg = tg_id - q_tg_count;
  const uint t0 = kv_tg * 2u;

  if (tid < 64u) {
    const uint tok_local = tid >> 5;
    const uint d = tid & 31u;
    const uint tok_abs = t0 + tok_local;
    if (tok_abs < uint(S)) {
      const float pos = float(offset + int(tok_abs));
      const float inv_freq = metal::precise::exp2(-float(d) * inv_half_dim * log2_theta);
      const float ang = pos * inv_freq;
      cs_s[tok_local][d] = metal::precise::cos(ang);
      sn_s[tok_local][d] = metal::precise::sin(ang);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (sg < 4u) {
    const uint tok_local = sg >> 1;
    const uint hk_idx = sg & 1u;
    const uint tok_abs = t0 + tok_local;
    if (tok_abs < uint(S) && hk_idx < uint(HK)) {
      const size_t k_s1 = (size_t)k_proj_strides[1];
      const size_t k_s2 = (size_t)k_proj_strides[2];
      const device T* src = k_proj + (size_t)tok_abs * k_s1 + (size_t)hk_idx * 256ul * k_s2;

      float xf[8];
      float acc = 0.0f;
      if (k_s2 == 1ul && ((reinterpret_cast<ulong>(src + base)) & 15ul) == 0ul) {
        const uint4 xu = *(const device uint4*)(src + base);
        tnx_unpack8_f32(xu, xf);
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < 8u; ++i) acc = metal::fma(xf[i], xf[i], acc);
      } else if (k_s2 == 1ul && ((reinterpret_cast<ulong>(src + base)) & 7ul) == 0ul) {
        const vec<T, 4> xv0 = *(const device vec<T, 4>*)(src + base);
        const vec<T, 4> xv1 = *(const device vec<T, 4>*)(src + base + 4u);
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < 4u; ++i) {
          const float v0 = float(xv0[i]);
          const float v1 = float(xv1[i]);
          xf[i] = v0;
          xf[4u + i] = v1;
          acc = metal::fma(v0, v0, acc);
          acc = metal::fma(v1, v1, acc);
        }
      } else {
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < 8u; ++i) {
          const float v = float(src[(size_t)(base + i) * k_s2]);
          xf[i] = v;
          acc = metal::fma(v, v, acc);
        }
      }
      acc = simd_sum(acc);
      const float inv = metal::precise::rsqrt(acc / float(HD) + eps);

      const size_t kw_s0 = (size_t)kw_strides[0];
      float nf[8];
      vec<KT, 4> wv0, wv1;
      if constexpr (sizeof(KT) == 2) {
        if (kw_s0 == 1ul && ((reinterpret_cast<ulong>(kw + base)) & 15ul) == 0ul) {
          const uint4 wu = *(const device uint4*)(kw + base);
          wv0 = as_type<vec<KT, 4>>(wu.xy);
          wv1 = as_type<vec<KT, 4>>(wu.zw);
        } else if (kw_s0 == 1ul && ((reinterpret_cast<ulong>(kw + base)) & 7ul) == 0ul) {
          wv0 = *(const device vec<KT, 4>*)(kw + base);
          wv1 = *(const device vec<KT, 4>*)(kw + base + 4u);
        } else {
          #pragma clang loop unroll(full)
          for (uint i = 0u; i < 4u; ++i) {
            wv0[i] = kw[(size_t)(base + i) * kw_s0];
            wv1[i] = kw[(size_t)(base + 4u + i) * kw_s0];
          }
        }
      } else {
        if (kw_s0 == 1ul && ((reinterpret_cast<ulong>(kw + base)) & 15ul) == 0ul) {
          wv0 = *(const device vec<KT, 4>*)(kw + base);
          wv1 = *(const device vec<KT, 4>*)(kw + base + 4u);
        } else {
          #pragma clang loop unroll(full)
          for (uint i = 0u; i < 4u; ++i) {
            wv0[i] = kw[(size_t)(base + i) * kw_s0];
            wv1[i] = kw[(size_t)(base + 4u + i) * kw_s0];
          }
        }
      }
      #pragma clang loop unroll(full)
      for (uint i = 0u; i < 4u; ++i) {
        nf[i] = float(T(T(wv0[i]) * T(xf[i] * inv)));
        nf[4u + i] = float(T(T(wv1[i]) * T(xf[4u + i] * inv)));
      }

      float np[8];
      #pragma clang loop unroll(full)
      for (uint i = 0u; i < 8u; ++i) {
        np[i] = simd_shuffle_xor(nf[i], 4u);
      }

      T out_e[8];
      if (lane < 4u) {
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < 8u; ++i) {
          const uint d = base + i;
          out_e[i] = T(nf[i] * cs_s[tok_local][d] - np[i] * sn_s[tok_local][d]);
        }
      } else if (lane < 8u) {
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < 8u; ++i) {
          const uint d = (base + i) - 32u;
          out_e[i] = T(np[i] * sn_s[tok_local][d] + nf[i] * cs_s[tok_local][d]);
        }
      } else {
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < 8u; ++i) {
          out_e[i] = T(nf[i]);
        }
      }
      const size_t local_row = (size_t)hk_idx * (size_t)S + (size_t)tok_abs;
      device T* dst = ok + local_row * 256ul;
      *(device uint4*)(dst + base) = tnx_pack8_elem(out_e);
    }
  } else {
    const uint v_sg = sg - 4u;
    const uint tok_local = v_sg >> 1;
    const uint hk_idx = v_sg & 1u;
    const uint tok_abs = t0 + tok_local;
    if (tok_abs < uint(S) && hk_idx < uint(HK)) {
      const size_t v_s1 = (size_t)v_proj_strides[1];
      const size_t v_s2 = (size_t)v_proj_strides[2];
      const device T* src = v_proj + (size_t)tok_abs * v_s1 + (size_t)hk_idx * 256ul * v_s2;
      const size_t local_row = (size_t)hk_idx * (size_t)S + (size_t)tok_abs;
      device T* dst = ov + local_row * 256ul;
      if (v_s2 == 1ul && ((reinterpret_cast<ulong>(src + base)) & 15ul) == 0ul) {
        *(device uint4*)(dst + base) = *(const device uint4*)(src + base);
      } else if (v_s2 == 1ul && ((reinterpret_cast<ulong>(src + base)) & 7ul) == 0ul) {
        *(device vec<T, 4>*)(dst + base) = *(const device vec<T, 4>*)(src + base);
        *(device vec<T, 4>*)(dst + base + 4u) = *(const device vec<T, 4>*)(src + base + 4u);
      } else {
        vec<T, 4> vv0, vv1;
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < 4u; ++i) {
          vv0[i] = src[(size_t)(base + i) * v_s2];
          vv1[i] = src[(size_t)(base + 4u + i) * v_s2];
        }
        *(device vec<T, 4>*)(dst + base) = vv0;
        *(device vec<T, 4>*)(dst + base + 4u) = vv1;
      }
    }
  }
}

#elif QSA_KERNEL == 32

// Fused NAX 16x32x128 INT8 QSA block score + exact 2-level 8-bit MSD radix top-K block selection.
// Eliminates [1, rows, nb] half score DRAM write (K12) + DRAM read (K2) while matching K12(half) -> K2(half) bit-for-bit.
// Inputs: Q_Q [1, 4, q_tot_rows, 128] int8, Q_S [4 * q_tot_rows] f32, POOL_Q [1, nb, 128] int8, POOL_S [nb] f32,
//         PARAMS [8] int32 ({offset, ratio, q_row_off, nb, rows, kb, 0, 0}) -> IDS [1, rows, KTOP] int32.
constexpr uint NSG = 16u;
constexpr uint TGN = NSG * 32u; // 512 threads = 1 TG per 16 query rows
constexpr uint KTOP = (uint)KTOP_ARG;
constexpr uint MAX_ST = (uint)MAX_STEPS;
constexpr int SENTINEL = 2147483647;
static_assert(MAX_ST >= 1u && MAX_ST <= 16u, "K32 MAX_STEPS out of range");

constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
    16, 32, 128, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;

union K32Smem {
  int8_t q_smem[4][16 * 128]; // 8,192 B
  struct {
    metal::atomic_uint hist[8][256]; // 8,192 B
  } h;
  struct {
    ushort cnt_g[8][128]; // 2,048 B
    ushort cnt_e[8][128]; // 2,048 B
    ushort tot_g[8];      //    16 B
    ushort tot_e[8];      //    16 B
  } e;
};
static_assert(sizeof(K32Smem) <= 8192u, "K32Smem fits in 8KB");
threadgroup K32Smem smem __attribute__((aligned(16)));
threadgroup uint sh[8][4];
threadgroup uint r_need[8];
threadgroup uint r_done[8];

const int offset_v = PARAMS[0];
const int ratio_v = PARAMS[1];
const uint q_tot_rows = (uint)Q_Q_shape[2];
const uint q_row_off = (uint)PARAMS[2];
const uint nb = (PARAMS[3] > 0) ? (uint)PARAMS[3] : (uint)POOL_Q_shape[1];
const uint rows = (PARAMS[4] > 0) ? (uint)PARAMS[4] : q_tot_rows;

const uint tid = thread_position_in_threadgroup.x;
const uint sg = tid / 32u;
const uint lane = tid % 32u;
const uint rg = threadgroup_position_in_grid.y;
const uint qrow0 = rg * 16u;
if (qrow0 >= rows) return;

const short qid = lane >> 2;
const short fm = (qid & 4) | ((lane >> 1) & 3);
const short fn = ((qid & 2) | (lane & 1)) * 4;
const uint fn_idx = uint(fn) >> 2;
const uint qr0 = qrow0 + uint(fm);
const uint qr1 = qrow0 + uint(fm + 8);

const uint last_qr = metal::min(rows - 1u, qrow0 + 15u);
const int last_qpos = offset_v + int(last_qr);
const uint vb_tg_max = (last_qpos + 1 > 0) ? uint(metal::min((last_qpos + 1) / ratio_v, int(nb))) : 0u;

if (vb_tg_max <= KTOP) {
  for (uint r_off = 0u; r_off < 2u; ++r_off) {
    const uint qr = (r_off == 0u) ? qr0 : qr1;
    if (qr < rows) {
      const int qp = offset_v + int(qr);
      const uint vb = (qp + 1 > 0) ? uint(metal::min((qp + 1) / ratio_v, int(nb))) : 0u;
      device int* outp = IDS + (ulong)qr * (ulong)KTOP;
      for (uint i = sg * 4u + fn_idx; i < KTOP; i += 64u) {
        outp[i] = (i < vb) ? int(i) : SENTINEL;
      }
    }
  }
  return;
}

// Phase 1: stage 4 x 16 x 128 int8 Q block in SMEM (exactly 1 uint4 per thread across 512 threads).
{
  const uint h_ld = tid >> 7;
  const uint r_ld = (tid >> 3) & 15u;
  const uint k_ld = (tid & 7u) * 16u;
  const uint qr_ld = qrow0 + r_ld;
  *(threadgroup uint4*)(smem.q_smem[h_ld] + r_ld * 128u + k_ld) = (qr_ld < rows)
      ? *(const device uint4*)(Q_Q + ((size_t)h_ld * q_tot_rows + (q_row_off + qr_ld)) * 128ul + k_ld)
      : uint4(0u);
}
threadgroup_barrier(metal::mem_flags::mem_threadgroup);

float qs[4][2];
#pragma clang loop unroll(full)
for (short h = 0; h < 4; ++h) {
  qs[h][0] = (qr0 < rows) ? Q_S[(size_t)h * q_tot_rows + (q_row_off + qr0)] : 0.0f;
  qs[h][1] = (qr1 < rows) ? Q_S[(size_t)h * q_tot_rows + (q_row_off + qr1)] : 0.0f;
}

tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> Pt(
    (device int8_t*)POOL_Q, dextents<int32_t, 2>(128, int32_t(nb)), array<int32_t, 2>({1, 128}));
auto p_sl0 = Pt.template slice<128, 32>(0, 0);
auto qA = op.template get_left_input_cooperative_tensor<int8_t, int8_t, int32_t>();
auto ct_c = op.template get_destination_cooperative_tensor<
    metal::remove_addrspace_t<decltype(qA)>, decltype(p_sl0), int32_t>();

uint u_r0[MAX_ST][4];
uint u_r1[MAX_ST][4];
const uint n_steps = (vb_tg_max + 511u) / 512u;

auto pack_ord2 = [](float v0, float v1) -> uint {
  const uint o0 = tnx_qsa_ord_val<half>(half(v0)) >> 16;
  const uint o1 = tnx_qsa_ord_val<half>(half(v1)) >> 16;
  return (o0 & 0xFFFFu) | ((o1 & 0xFFFFu) << 16);
};

for (uint st = 0u; st < n_steps; ++st) {
  const uint n0 = (st * 16u + sg) * 32u;
  if (n0 < vb_tg_max) {
    const uint c0 = n0 + uint(fn);
    const uint c1 = c0 + 16u;
    float ps0[4], ps1[4];
    #pragma clang loop unroll(full)
    for (short j = 0; j < 4; ++j) {
      ps0[j] = (c0 + (uint)j < nb) ? POOL_S[c0 + (uint)j] : 0.0f;
      ps1[j] = (c1 + (uint)j < nb) ? POOL_S[c1 + (uint)j] : 0.0f;
    }

    float acc[16];
    #pragma clang loop unroll(full)
    for (short e = 0; e < 16; ++e) acc[e] = 0.0f;

    if (n0 + 32u <= nb) {
      auto p_sl = Pt.template slice<128, 32>(0, int32_t(n0));
      #pragma clang loop unroll(full)
      for (short h = 0; h < 4; ++h) {
        tensor<threadgroup int8_t, extents<int, 128, 16>, tensor_inline> Qt(
            smem.q_smem[h], extents<int, 128, 16>(), array<int, 2>({1, 128}));
        auto q_sl = Qt.template slice<128, 16>(0, 0);
        qA.load(q_sl);
        op.run(qA, p_sl, ct_c);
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
    } else {
      // Exact fallback for at most 1 partial tail slab (< 32 columns).
      #pragma clang loop unroll(full)
      for (short h = 0; h < 4; ++h) {
        const float qsh0 = qs[h][0];
        const float qsh1 = qs[h][1];
        const threadgroup int8_t* qp0 = smem.q_smem[h] + size_t(fm) * 128u;
        const threadgroup int8_t* qp1 = smem.q_smem[h] + size_t(fm + 8) * 128u;
        #pragma clang loop unroll(full)
        for (short j = 0; j < 4; ++j) {
          const uint col0 = c0 + (uint)j;
          const uint col1 = c1 + (uint)j;
          int32_t d00 = 0, d10 = 0, d01 = 0, d11 = 0;
          if (col0 < nb) {
            const device int8_t* pp0 = POOL_Q + (size_t)col0 * 128ul;
            for (uint k4 = 0u; k4 < 128u; k4 += 4u) {
              const char4 q0v = *(const threadgroup char4*)(qp0 + k4);
              const char4 q1v = *(const threadgroup char4*)(qp1 + k4);
              const char4 pv0 = *(const device char4*)(pp0 + k4);
              d00 += int32_t(q0v.x) * int32_t(pv0.x) + int32_t(q0v.y) * int32_t(pv0.y) +
                     int32_t(q0v.z) * int32_t(pv0.z) + int32_t(q0v.w) * int32_t(pv0.w);
              d10 += int32_t(q1v.x) * int32_t(pv0.x) + int32_t(q1v.y) * int32_t(pv0.y) +
                     int32_t(q1v.z) * int32_t(pv0.z) + int32_t(q1v.w) * int32_t(pv0.w);
            }
          }
          if (col1 < nb) {
            const device int8_t* pp1 = POOL_Q + (size_t)col1 * 128ul;
            for (uint k4 = 0u; k4 < 128u; k4 += 4u) {
              const char4 q0v = *(const threadgroup char4*)(qp0 + k4);
              const char4 q1v = *(const threadgroup char4*)(qp1 + k4);
              const char4 pv1 = *(const device char4*)(pp1 + k4);
              d01 += int32_t(q0v.x) * int32_t(pv1.x) + int32_t(q0v.y) * int32_t(pv1.y) +
                     int32_t(q0v.z) * int32_t(pv1.z) + int32_t(q0v.w) * int32_t(pv1.w);
              d11 += int32_t(q1v.x) * int32_t(pv1.x) + int32_t(q1v.y) * int32_t(pv1.y) +
                     int32_t(q1v.z) * int32_t(pv1.z) + int32_t(q1v.w) * int32_t(pv1.w);
            }
          }
          acc[j] = metal::fma(float(metal::max(d00, 0)), qsh0 * ps0[j], acc[j]);
          acc[4 + j] = metal::fma(float(metal::max(d10, 0)), qsh1 * ps0[j], acc[4 + j]);
          acc[8 + j] = metal::fma(float(metal::max(d01, 0)), qsh0 * ps1[j], acc[8 + j]);
          acc[12 + j] = metal::fma(float(metal::max(d11, 0)), qsh1 * ps1[j], acc[12 + j]);
        }
      }
    }

    u_r0[st][0] = pack_ord2(acc[0], acc[1]);
    u_r0[st][1] = pack_ord2(acc[2], acc[3]);
    u_r0[st][2] = pack_ord2(acc[8], acc[9]);
    u_r0[st][3] = pack_ord2(acc[10], acc[11]);
    u_r1[st][0] = pack_ord2(acc[4], acc[5]);
    u_r1[st][1] = pack_ord2(acc[6], acc[7]);
    u_r1[st][2] = pack_ord2(acc[12], acc[13]);
    u_r1[st][3] = pack_ord2(acc[14], acc[15]);
  } else {
    #pragma clang loop unroll(full)
    for (short k = 0; k < 4; ++k) {
      u_r0[st][k] = 0u;
      u_r1[st][k] = 0u;
    }
  }
}
threadgroup_barrier(metal::mem_flags::mem_threadgroup);

// Phase 2: Two 8-row parallel MSD radix select + ascending emit passes.
for (uint half_r = 0u; half_r < 2u; ++half_r) {
  const uint qr = (half_r == 0u) ? qr0 : qr1;
  const bool row_valid = (qr < rows);
  const int qp = offset_v + int(qr);
  const uint vb = (row_valid && (qp + 1 > 0)) ? uint(metal::min((qp + 1) / ratio_v, int(nb))) : 0u;
  const bool do_radix = row_valid && (vb > KTOP);
  device int* outp = IDS + (ulong)qr * (ulong)KTOP;

  if (row_valid && !do_radix) {
    for (uint i = sg * 4u + fn_idx; i < KTOP; i += 64u) {
      outp[i] = (i < vb) ? int(i) : SENTINEL;
    }
  }

  uint pref = 0u;
  uint need = KTOP;
  uint T_thresh = 0u;
  uint need_eq = 0u;
  bool done_r = false;
  if (tid < 8u) {
    r_need[tid] = KTOP;
    r_done[tid] = 0u;
  }

  for (uint lv = 0u; lv < 2u; ++lv) {
    const uint shift = (lv == 0u) ? 8u : 0u;
    for (uint i = tid; i < 8u * 256u; i += TGN) {
      metal::atomic_store_explicit(&smem.h.hist[i >> 8][i & 255u], 0u, metal::memory_order_relaxed);
    }
    if (tid < 8u) {
      sh[tid][0] = 0u;
      sh[tid][1] = 0u;
      sh[tid][2] = 0u;
    }
    threadgroup_barrier(metal::mem_flags::mem_threadgroup);

    if (do_radix && !done_r) {
      uint last_d = 0xFFFFFFFFu;
      uint run = 0u;
      for (uint st = 0u; st < n_steps; ++st) {
        const uint p0 = (half_r == 0u) ? u_r0[st][0] : u_r1[st][0];
        const uint p1 = (half_r == 0u) ? u_r0[st][1] : u_r1[st][1];
        const uint p2 = (half_r == 0u) ? u_r0[st][2] : u_r1[st][2];
        const uint p3 = (half_r == 0u) ? u_r0[st][3] : u_r1[st][3];
        const ushort ords[8] = {
            ushort(p0 & 0xFFFFu), ushort(p0 >> 16),
            ushort(p1 & 0xFFFFu), ushort(p1 >> 16),
            ushort(p2 & 0xFFFFu), ushort(p2 >> 16),
            ushort(p3 & 0xFFFFu), ushort(p3 >> 16),
        };
        const uint c0_st = (st * 16u + sg) * 32u + uint(fn);
        const uint c1_st = c0_st + 16u;
        #pragma clang loop unroll(full)
        for (uint k = 0u; k < 8u; ++k) {
          const uint col = (k < 4u) ? (c0_st + k) : (c1_st + (k - 4u));
          if (col < vb) {
            const uint u = uint(ords[k]);
            if (lv == 0u || (u >> 8) == pref) {
              const uint d_bin = (u >> shift) & 255u;
              if (d_bin == last_d) {
                run += 1u;
              } else {
                if (run != 0u) metal::atomic_fetch_add_explicit(&smem.h.hist[fm][last_d], run, metal::memory_order_relaxed);
                last_d = d_bin;
                run = 1u;
              }
            }
          }
        }
      }
      if (run != 0u) {
        metal::atomic_fetch_add_explicit(&smem.h.hist[fm][last_d], run, metal::memory_order_relaxed);
      }
    }
    threadgroup_barrier(metal::mem_flags::mem_threadgroup);

    if (sg < 8u && r_done[sg] == 0u) {
      const uint r = sg;
      const uint need_cur = r_need[r];
      constexpr uint chunk = 8u; // 256 / 32
      const uint base_b = 256u - (lane + 1u) * chunk;
      uint tot = 0u;
      for (uint j = 0u; j < chunk; ++j) {
        tot += metal::atomic_load_explicit(&smem.h.hist[r][base_b + j], metal::memory_order_relaxed);
      }
      const uint pre = metal::simd_prefix_exclusive_sum(tot);
      if (pre < need_cur && need_cur <= pre + tot) {
        uint acc = pre;
        for (uint jj = chunk; jj > 0u; --jj) {
          const uint bidx = base_b + jj - 1u;
          const uint c_bin = metal::atomic_load_explicit(&smem.h.hist[r][bidx], metal::memory_order_relaxed);
          if (acc + c_bin >= need_cur) {
            sh[r][0] = bidx;
            sh[r][1] = acc;
            sh[r][2] = c_bin;
            break;
          }
          acc += c_bin;
        }
      }
    }
    threadgroup_barrier(metal::mem_flags::mem_threadgroup);

    if (do_radix && !done_r) {
      const uint d_sel = sh[fm][0];
      const uint above_w = sh[fm][1];
      const uint cnt_d = sh[fm][2];
      need -= above_w;
      pref = (pref << 8) | d_sel;
      if (cnt_d == need || lv == 1u) {
        T_thresh = (lv == 0u) ? (pref << 8) : pref;
        need_eq = need;
        done_r = true;
      }
    }
    if (sg == 0u && fn_idx == 0u) {
      r_need[fm] = need;
      r_done[fm] = done_r ? 1u : 0u;
    }
    threadgroup_barrier(metal::mem_flags::mem_threadgroup);
  }

  // Emit pass: exact ascending index order matching K2 tie-breaking.
  uint run_g = 0u;
  uint run_e = 0u;
  const uint idx0 = sg * 8u + fn_idx;
  const uint idx1 = sg * 8u + 4u + fn_idx;
  for (uint st = 0u; st < n_steps; ++st) {
    uint gt0 = 0u, eq0 = 0u, gt1 = 0u, eq1 = 0u;
    const uint c0_st = (st * 16u + sg) * 32u + uint(fn);
    const uint c1_st = c0_st + 16u;
    if (do_radix) {
      const uint p0 = (half_r == 0u) ? u_r0[st][0] : u_r1[st][0];
      const uint p1 = (half_r == 0u) ? u_r0[st][1] : u_r1[st][1];
      const uint p2 = (half_r == 0u) ? u_r0[st][2] : u_r1[st][2];
      const uint p3 = (half_r == 0u) ? u_r0[st][3] : u_r1[st][3];
      const uint v0[4] = { p0 & 0xFFFFu, p0 >> 16, p1 & 0xFFFFu, p1 >> 16 };
      const uint v1[4] = { p2 & 0xFFFFu, p2 >> 16, p3 & 0xFFFFu, p3 >> 16 };
      #pragma clang loop unroll(full)
      for (uint k = 0u; k < 4u; ++k) {
        if (c0_st + k < vb) {
          gt0 |= (v0[k] > T_thresh) ? (1u << k) : 0u;
          eq0 |= (v0[k] == T_thresh) ? (1u << k) : 0u;
        }
        if (c1_st + k < vb) {
          gt1 |= (v1[k] > T_thresh) ? (1u << k) : 0u;
          eq1 |= (v1[k] == T_thresh) ? (1u << k) : 0u;
        }
      }
    }
    smem.e.cnt_g[fm][idx0] = ushort(metal::popcount(gt0));
    smem.e.cnt_e[fm][idx0] = ushort(metal::popcount(eq0));
    smem.e.cnt_g[fm][idx1] = ushort(metal::popcount(gt1));
    smem.e.cnt_e[fm][idx1] = ushort(metal::popcount(eq1));
    threadgroup_barrier(metal::mem_flags::mem_threadgroup);

    if (sg < 8u) {
      const uint r = sg;
      const uint b4 = lane * 4u;
      uint g4[4], e4[4];
      uint lg_sum = 0u, le_sum = 0u;
      #pragma clang loop unroll(full)
      for (uint k = 0u; k < 4u; ++k) {
        g4[k] = uint(smem.e.cnt_g[r][b4 + k]);
        e4[k] = uint(smem.e.cnt_e[r][b4 + k]);
        lg_sum += g4[k];
        le_sum += e4[k];
      }
      const uint pg_l = metal::simd_prefix_exclusive_sum(lg_sum);
      const uint pe_l = metal::simd_prefix_exclusive_sum(le_sum);
      if (lane == 31u) {
        smem.e.tot_g[r] = ushort(pg_l + lg_sum);
        smem.e.tot_e[r] = ushort(pe_l + le_sum);
      }
      uint ag = pg_l;
      uint ae = pe_l;
      #pragma clang loop unroll(full)
      for (uint k = 0u; k < 4u; ++k) {
        smem.e.cnt_g[r][b4 + k] = ushort(ag);
        smem.e.cnt_e[r][b4 + k] = ushort(ae);
        ag += g4[k];
        ae += e4[k];
      }
    }
    threadgroup_barrier(metal::mem_flags::mem_threadgroup);

    if (do_radix) {
      {
        uint gb = run_g + uint(smem.e.cnt_g[fm][idx0]);
        uint eb = run_e + uint(smem.e.cnt_e[fm][idx0]);
        uint sel = gt0 | ((eb < need_eq) ? eq0 : 0u);
        while (sel != 0u) {
          const uint k = metal::ctz(sel);
          sel &= (sel - 1u);
          const uint bit = 1u << k;
          if ((gt0 & bit) != 0u) {
            const uint pos = gb + metal::min(eb, need_eq);
            if (pos < KTOP) outp[pos] = int(c0_st + k);
            gb += 1u;
          } else {
            if (eb < need_eq) {
              const uint pos = gb + eb;
              if (pos < KTOP) outp[pos] = int(c0_st + k);
            }
            eb += 1u;
          }
        }
      }
      {
        uint gb = run_g + uint(smem.e.cnt_g[fm][idx1]);
        uint eb = run_e + uint(smem.e.cnt_e[fm][idx1]);
        uint sel = gt1 | ((eb < need_eq) ? eq1 : 0u);
        while (sel != 0u) {
          const uint k = metal::ctz(sel);
          sel &= (sel - 1u);
          const uint bit = 1u << k;
          if ((gt1 & bit) != 0u) {
            const uint pos = gb + metal::min(eb, need_eq);
            if (pos < KTOP) outp[pos] = int(c1_st + k);
            gb += 1u;
          } else {
            if (eb < need_eq) {
              const uint pos = gb + eb;
              if (pos < KTOP) outp[pos] = int(c1_st + k);
            }
            eb += 1u;
          }
        }
      }
      run_g += uint(smem.e.tot_g[fm]);
      run_e += uint(smem.e.tot_e[fm]);
    }
    threadgroup_barrier(metal::mem_flags::mem_threadgroup);
  }
}

#elif QSA_KERNEL == 33

// Split-range fused NAX 16x32x128 INT8 QSA block score + exact 2-level 8-bit MSD radix top-K local select.
// Scores an 8192-block (SLICE_NB) window per grid.x slice and emits candidate (OUT_IDS, OUT_SCORES half)
// for a lightweight Stage-2 K4 merge, eliminating the [1, rows, nb] DRAM write/read at 16K-1M context.
// Inputs: Q_Q [1, 4, q_tot_rows, 128] int8, Q_S [4 * q_tot_rows] f32, POOL_Q [1, nb, 128] int8, POOL_S [nb] f32,
//         PARAMS [8] int32 ({offset, ratio, q_row_off, nb, rows, kb, n_slices, 0}) ->
//         OUT_IDS [1, rows, G * KTOP] int32, OUT_SCORES [1, rows, G * KTOP] half.
constexpr uint NSG = 16u;
constexpr uint TGN = NSG * 32u; // 512 threads = 1 TG per 16 query rows
constexpr uint KTOP = (uint)KTOP_ARG;
constexpr uint MAX_ST = (uint)MAX_STEPS;
constexpr uint SLICE_NB = MAX_ST * 512u;
constexpr int SENTINEL = 2147483647;
static_assert(MAX_ST >= 1u && MAX_ST <= 16u, "K33 MAX_STEPS out of range");

constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
    16, 32, 128, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;

union K33Smem {
  int8_t q_smem[4][16 * 128]; // 8,192 B
  struct {
    metal::atomic_uint hist[8][256]; // 8,192 B
  } h;
  struct {
    ushort cnt_g[8][128]; // 2,048 B
    ushort cnt_e[8][128]; // 2,048 B
    ushort tot_g[8];      //    16 B
    ushort tot_e[8];      //    16 B
  } e;
};
static_assert(sizeof(K33Smem) <= 8192u, "K33Smem fits in 8KB");
threadgroup K33Smem smem __attribute__((aligned(16)));
threadgroup uint sh[8][4];
threadgroup uint r_need[8];
threadgroup uint r_done[8];

const int offset_v = PARAMS[0];
const int ratio_v = PARAMS[1];
const uint q_tot_rows = (uint)Q_Q_shape[2];
const uint q_row_off = (uint)PARAMS[2];
const uint nb = (PARAMS[3] > 0) ? (uint)PARAMS[3] : (uint)POOL_Q_shape[1];
const uint rows = (PARAMS[4] > 0) ? (uint)PARAMS[4] : q_tot_rows;
const uint g_slices = (PARAMS[6] > 0) ? (uint)PARAMS[6] : threadgroups_per_grid.x;

const uint tid = thread_position_in_threadgroup.x;
const uint sg = tid / 32u;
const uint lane = tid % 32u;
const uint slice_g = threadgroup_position_in_grid.x;
const uint rg = threadgroup_position_in_grid.y;
const uint qrow0 = rg * 16u;
if (qrow0 >= rows || slice_g >= g_slices) return;

const short qid = lane >> 2;
const short fm = (qid & 4) | ((lane >> 1) & 3);
const short fn = ((qid & 2) | (lane & 1)) * 4;
const uint fn_idx = uint(fn) >> 2;
const uint qr0 = qrow0 + uint(fm);
const uint qr1 = qrow0 + uint(fm + 8);

const uint lo = slice_g * SLICE_NB;
const uint last_qr = metal::min(rows - 1u, qrow0 + 15u);
const int last_qpos = offset_v + int(last_qr);
const uint vb_tg_max = (last_qpos + 1 > 0) ? uint(metal::min((last_qpos + 1) / ratio_v, int(nb))) : 0u;
const uint vb_tg_slice = (vb_tg_max > lo) ? metal::min(SLICE_NB, vb_tg_max - lo) : 0u;

if (vb_tg_slice == 0u) {
  for (uint r_off = 0u; r_off < 2u; ++r_off) {
    const uint qr = (r_off == 0u) ? qr0 : qr1;
    if (qr < rows) {
      const ulong base_out = ((ulong)qr * (ulong)g_slices + (ulong)slice_g) * (ulong)KTOP;
      device int* outp = OUT_IDS + base_out;
      device half* out_sc = OUT_SCORES + base_out;
      for (uint i = sg * 4u + fn_idx; i < KTOP; i += 64u) {
        outp[i] = SENTINEL;
        out_sc[i] = half(-65504.0h);
      }
    }
  }
  return;
}

{
  const uint h_ld = tid >> 7;
  const uint r_ld = (tid >> 3) & 15u;
  const uint k_ld = (tid & 7u) * 16u;
  const uint qr_ld = qrow0 + r_ld;
  *(threadgroup uint4*)(smem.q_smem[h_ld] + r_ld * 128u + k_ld) = (qr_ld < rows)
      ? *(const device uint4*)(Q_Q + ((size_t)h_ld * q_tot_rows + (q_row_off + qr_ld)) * 128ul + k_ld)
      : uint4(0u);
}
threadgroup_barrier(metal::mem_flags::mem_threadgroup);

float qs[4][2];
#pragma clang loop unroll(full)
for (short h = 0; h < 4; ++h) {
  qs[h][0] = (qr0 < rows) ? Q_S[(size_t)h * q_tot_rows + (q_row_off + qr0)] : 0.0f;
  qs[h][1] = (qr1 < rows) ? Q_S[(size_t)h * q_tot_rows + (q_row_off + qr1)] : 0.0f;
}

tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> Pt(
    (device int8_t*)POOL_Q, dextents<int32_t, 2>(128, int32_t(nb)), array<int32_t, 2>({1, 128}));
auto p_sl0 = Pt.template slice<128, 32>(0, 0);
auto qA = op.template get_left_input_cooperative_tensor<int8_t, int8_t, int32_t>();
auto ct_c = op.template get_destination_cooperative_tensor<
    metal::remove_addrspace_t<decltype(qA)>, decltype(p_sl0), int32_t>();

uint u_r0[MAX_ST][4];
uint u_r1[MAX_ST][4];
const uint n_steps = (vb_tg_slice + 511u) / 512u;

auto pack_ord2 = [](float v0, float v1) -> uint {
  const uint o0 = tnx_qsa_ord_val<half>(half(v0)) >> 16;
  const uint o1 = tnx_qsa_ord_val<half>(half(v1)) >> 16;
  return (o0 & 0xFFFFu) | ((o1 & 0xFFFFu) << 16);
};
auto ord_to_half = [](ushort o) -> half {
  const ushort h = (o == 0x8000u) ? ushort(0u)
      : ((o & 0x8000u) ? ushort(o & 0x7FFFu) : ushort(~o));
  return as_type<half>(h);
};

for (uint st = 0u; st < n_steps; ++st) {
  const uint lc = (st * 16u + sg) * 32u;
  if (lc < vb_tg_slice) {
    const uint n0 = lo + lc;
    const uint c0 = n0 + uint(fn);
    const uint c1 = c0 + 16u;
    float ps0[4], ps1[4];
    #pragma clang loop unroll(full)
    for (short j = 0; j < 4; ++j) {
      ps0[j] = (c0 + (uint)j < nb) ? POOL_S[c0 + (uint)j] : 0.0f;
      ps1[j] = (c1 + (uint)j < nb) ? POOL_S[c1 + (uint)j] : 0.0f;
    }

    float acc[16];
    #pragma clang loop unroll(full)
    for (short e = 0; e < 16; ++e) acc[e] = 0.0f;

    if (n0 + 32u <= nb) {
      auto p_sl = Pt.template slice<128, 32>(0, int32_t(n0));
      #pragma clang loop unroll(full)
      for (short h = 0; h < 4; ++h) {
        tensor<threadgroup int8_t, extents<int, 128, 16>, tensor_inline> Qt(
            smem.q_smem[h], extents<int, 128, 16>(), array<int, 2>({1, 128}));
        auto q_sl = Qt.template slice<128, 16>(0, 0);
        qA.load(q_sl);
        op.run(qA, p_sl, ct_c);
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
    } else {
      #pragma clang loop unroll(full)
      for (short h = 0; h < 4; ++h) {
        const float qsh0 = qs[h][0];
        const float qsh1 = qs[h][1];
        const threadgroup int8_t* qp0 = smem.q_smem[h] + size_t(fm) * 128u;
        const threadgroup int8_t* qp1 = smem.q_smem[h] + size_t(fm + 8) * 128u;
        #pragma clang loop unroll(full)
        for (short j = 0; j < 4; ++j) {
          const uint col0 = c0 + (uint)j;
          const uint col1 = c1 + (uint)j;
          int32_t d00 = 0, d10 = 0, d01 = 0, d11 = 0;
          if (col0 < nb) {
            const device int8_t* pp0 = POOL_Q + (size_t)col0 * 128ul;
            for (uint k4 = 0u; k4 < 128u; k4 += 4u) {
              const char4 q0v = *(const threadgroup char4*)(qp0 + k4);
              const char4 q1v = *(const threadgroup char4*)(qp1 + k4);
              const char4 pv0 = *(const device char4*)(pp0 + k4);
              d00 += int32_t(q0v.x) * int32_t(pv0.x) + int32_t(q0v.y) * int32_t(pv0.y) +
                     int32_t(q0v.z) * int32_t(pv0.z) + int32_t(q0v.w) * int32_t(pv0.w);
              d10 += int32_t(q1v.x) * int32_t(pv0.x) + int32_t(q1v.y) * int32_t(pv0.y) +
                     int32_t(q1v.z) * int32_t(pv0.z) + int32_t(q1v.w) * int32_t(pv0.w);
            }
          }
          if (col1 < nb) {
            const device int8_t* pp1 = POOL_Q + (size_t)col1 * 128ul;
            for (uint k4 = 0u; k4 < 128u; k4 += 4u) {
              const char4 q0v = *(const threadgroup char4*)(qp0 + k4);
              const char4 q1v = *(const threadgroup char4*)(qp1 + k4);
              const char4 pv1 = *(const device char4*)(pp1 + k4);
              d01 += int32_t(q0v.x) * int32_t(pv1.x) + int32_t(q0v.y) * int32_t(pv1.y) +
                     int32_t(q0v.z) * int32_t(pv1.z) + int32_t(q0v.w) * int32_t(pv1.w);
              d11 += int32_t(q1v.x) * int32_t(pv1.x) + int32_t(q1v.y) * int32_t(pv1.y) +
                     int32_t(q1v.z) * int32_t(pv1.z) + int32_t(q1v.w) * int32_t(pv1.w);
            }
          }
          acc[j] = metal::fma(float(metal::max(d00, 0)), qsh0 * ps0[j], acc[j]);
          acc[4 + j] = metal::fma(float(metal::max(d10, 0)), qsh1 * ps0[j], acc[4 + j]);
          acc[8 + j] = metal::fma(float(metal::max(d01, 0)), qsh0 * ps1[j], acc[8 + j]);
          acc[12 + j] = metal::fma(float(metal::max(d11, 0)), qsh1 * ps1[j], acc[12 + j]);
        }
      }
    }

    u_r0[st][0] = pack_ord2(acc[0], acc[1]);
    u_r0[st][1] = pack_ord2(acc[2], acc[3]);
    u_r0[st][2] = pack_ord2(acc[8], acc[9]);
    u_r0[st][3] = pack_ord2(acc[10], acc[11]);
    u_r1[st][0] = pack_ord2(acc[4], acc[5]);
    u_r1[st][1] = pack_ord2(acc[6], acc[7]);
    u_r1[st][2] = pack_ord2(acc[12], acc[13]);
    u_r1[st][3] = pack_ord2(acc[14], acc[15]);
  } else {
    #pragma clang loop unroll(full)
    for (short k = 0; k < 4; ++k) {
      u_r0[st][k] = 0u;
      u_r1[st][k] = 0u;
    }
  }
}
threadgroup_barrier(metal::mem_flags::mem_threadgroup);

for (uint half_r = 0u; half_r < 2u; ++half_r) {
  const uint qr = (half_r == 0u) ? qr0 : qr1;
  const bool row_valid = (qr < rows);
  const int qp = offset_v + int(qr);
  const uint vb = (row_valid && (qp + 1 > 0)) ? uint(metal::min((qp + 1) / ratio_v, int(nb))) : 0u;
  const uint vb_slice = (vb > lo) ? metal::min(SLICE_NB, vb - lo) : 0u;
  const bool do_radix = row_valid && (vb_slice > KTOP);
  const ulong base_out = ((ulong)qr * (ulong)g_slices + (ulong)slice_g) * (ulong)KTOP;
  device int* outp = OUT_IDS + base_out;
  device half* out_sc = OUT_SCORES + base_out;

  if (row_valid && !do_radix) {
    const uint p0 = (half_r == 0u) ? u_r0[0][0] : u_r1[0][0];
    const uint p1 = (half_r == 0u) ? u_r0[0][1] : u_r1[0][1];
    const uint p2 = (half_r == 0u) ? u_r0[0][2] : u_r1[0][2];
    const uint p3 = (half_r == 0u) ? u_r0[0][3] : u_r1[0][3];
    const ushort o0[4] = { ushort(p0 & 0xFFFFu), ushort(p0 >> 16), ushort(p1 & 0xFFFFu), ushort(p1 >> 16) };
    const ushort o1[4] = { ushort(p2 & 0xFFFFu), ushort(p2 >> 16), ushort(p3 & 0xFFFFu), ushort(p3 >> 16) };
    const uint lc0 = sg * 32u + uint(fn);
    const uint lc1 = lc0 + 16u;
    #pragma clang loop unroll(full)
    for (uint k = 0u; k < 4u; ++k) {
      if (lc0 + k < KTOP) {
        const bool vis = (lc0 + k < vb_slice);
        outp[lc0 + k] = vis ? int(lo + lc0 + k) : SENTINEL;
        out_sc[lc0 + k] = vis ? ord_to_half(o0[k]) : half(-65504.0h);
      }
      if (lc1 + k < KTOP) {
        const bool vis = (lc1 + k < vb_slice);
        outp[lc1 + k] = vis ? int(lo + lc1 + k) : SENTINEL;
        out_sc[lc1 + k] = vis ? ord_to_half(o1[k]) : half(-65504.0h);
      }
    }
  }

  uint pref = 0u;
  uint need = KTOP;
  uint T_thresh = 0u;
  uint need_eq = 0u;
  bool done_r = false;
  if (tid < 8u) {
    r_need[tid] = KTOP;
    r_done[tid] = 0u;
  }

  for (uint lv = 0u; lv < 2u; ++lv) {
    const uint shift = (lv == 0u) ? 8u : 0u;
    for (uint i = tid; i < 8u * 256u; i += TGN) {
      metal::atomic_store_explicit(&smem.h.hist[i >> 8][i & 255u], 0u, metal::memory_order_relaxed);
    }
    if (tid < 8u) {
      sh[tid][0] = 0u;
      sh[tid][1] = 0u;
      sh[tid][2] = 0u;
    }
    threadgroup_barrier(metal::mem_flags::mem_threadgroup);

    if (do_radix && !done_r) {
      uint last_d = 0xFFFFFFFFu;
      uint run = 0u;
      for (uint st = 0u; st < n_steps; ++st) {
        const uint p0 = (half_r == 0u) ? u_r0[st][0] : u_r1[st][0];
        const uint p1 = (half_r == 0u) ? u_r0[st][1] : u_r1[st][1];
        const uint p2 = (half_r == 0u) ? u_r0[st][2] : u_r1[st][2];
        const uint p3 = (half_r == 0u) ? u_r0[st][3] : u_r1[st][3];
        const ushort ords[8] = {
            ushort(p0 & 0xFFFFu), ushort(p0 >> 16),
            ushort(p1 & 0xFFFFu), ushort(p1 >> 16),
            ushort(p2 & 0xFFFFu), ushort(p2 >> 16),
            ushort(p3 & 0xFFFFu), ushort(p3 >> 16),
        };
        const uint c0_st = (st * 16u + sg) * 32u + uint(fn);
        const uint c1_st = c0_st + 16u;
        #pragma clang loop unroll(full)
        for (uint k = 0u; k < 8u; ++k) {
          const uint col = (k < 4u) ? (c0_st + k) : (c1_st + (k - 4u));
          if (col < vb_slice) {
            const uint u = uint(ords[k]);
            if (lv == 0u || (u >> 8) == pref) {
              const uint d_bin = (u >> shift) & 255u;
              if (d_bin == last_d) {
                run += 1u;
              } else {
                if (run != 0u) metal::atomic_fetch_add_explicit(&smem.h.hist[fm][last_d], run, metal::memory_order_relaxed);
                last_d = d_bin;
                run = 1u;
              }
            }
          }
        }
      }
      if (run != 0u) {
        metal::atomic_fetch_add_explicit(&smem.h.hist[fm][last_d], run, metal::memory_order_relaxed);
      }
    }
    threadgroup_barrier(metal::mem_flags::mem_threadgroup);

    if (sg < 8u && r_done[sg] == 0u) {
      const uint r = sg;
      const uint need_cur = r_need[r];
      constexpr uint chunk = 8u;
      const uint base_b = 256u - (lane + 1u) * chunk;
      uint tot = 0u;
      for (uint j = 0u; j < chunk; ++j) {
        tot += metal::atomic_load_explicit(&smem.h.hist[r][base_b + j], metal::memory_order_relaxed);
      }
      const uint pre = metal::simd_prefix_exclusive_sum(tot);
      if (pre < need_cur && need_cur <= pre + tot) {
        uint acc = pre;
        for (uint jj = chunk; jj > 0u; --jj) {
          const uint bidx = base_b + jj - 1u;
          const uint c_bin = metal::atomic_load_explicit(&smem.h.hist[r][bidx], metal::memory_order_relaxed);
          if (acc + c_bin >= need_cur) {
            sh[r][0] = bidx;
            sh[r][1] = acc;
            sh[r][2] = c_bin;
            break;
          }
          acc += c_bin;
        }
      }
    }
    threadgroup_barrier(metal::mem_flags::mem_threadgroup);

    if (do_radix && !done_r) {
      const uint d_sel = sh[fm][0];
      const uint above_w = sh[fm][1];
      const uint cnt_d = sh[fm][2];
      need -= above_w;
      pref = (pref << 8) | d_sel;
      if (cnt_d == need || lv == 1u) {
        T_thresh = (lv == 0u) ? (pref << 8) : pref;
        need_eq = need;
        done_r = true;
      }
    }
    if (sg == 0u && fn_idx == 0u) {
      r_need[fm] = need;
      r_done[fm] = done_r ? 1u : 0u;
    }
    threadgroup_barrier(metal::mem_flags::mem_threadgroup);
  }

  uint run_g = 0u;
  uint run_e = 0u;
  const uint idx0 = sg * 8u + fn_idx;
  const uint idx1 = sg * 8u + 4u + fn_idx;
  for (uint st = 0u; st < n_steps; ++st) {
    uint gt0 = 0u, eq0 = 0u, gt1 = 0u, eq1 = 0u;
    const uint c0_st = (st * 16u + sg) * 32u + uint(fn);
    const uint c1_st = c0_st + 16u;
    uint v0[4] = {0u, 0u, 0u, 0u};
    uint v1[4] = {0u, 0u, 0u, 0u};
    if (do_radix) {
      const uint p0 = (half_r == 0u) ? u_r0[st][0] : u_r1[st][0];
      const uint p1 = (half_r == 0u) ? u_r0[st][1] : u_r1[st][1];
      const uint p2 = (half_r == 0u) ? u_r0[st][2] : u_r1[st][2];
      const uint p3 = (half_r == 0u) ? u_r0[st][3] : u_r1[st][3];
      v0[0] = p0 & 0xFFFFu; v0[1] = p0 >> 16; v0[2] = p1 & 0xFFFFu; v0[3] = p1 >> 16;
      v1[0] = p2 & 0xFFFFu; v1[1] = p2 >> 16; v1[2] = p3 & 0xFFFFu; v1[3] = p3 >> 16;
      #pragma clang loop unroll(full)
      for (uint k = 0u; k < 4u; ++k) {
        if (c0_st + k < vb_slice) {
          gt0 |= (v0[k] > T_thresh) ? (1u << k) : 0u;
          eq0 |= (v0[k] == T_thresh) ? (1u << k) : 0u;
        }
        if (c1_st + k < vb_slice) {
          gt1 |= (v1[k] > T_thresh) ? (1u << k) : 0u;
          eq1 |= (v1[k] == T_thresh) ? (1u << k) : 0u;
        }
      }
    }
    smem.e.cnt_g[fm][idx0] = ushort(metal::popcount(gt0));
    smem.e.cnt_e[fm][idx0] = ushort(metal::popcount(eq0));
    smem.e.cnt_g[fm][idx1] = ushort(metal::popcount(gt1));
    smem.e.cnt_e[fm][idx1] = ushort(metal::popcount(eq1));
    threadgroup_barrier(metal::mem_flags::mem_threadgroup);

    if (sg < 8u) {
      const uint r = sg;
      const uint b4 = lane * 4u;
      uint g4[4], e4[4];
      uint lg_sum = 0u, le_sum = 0u;
      #pragma clang loop unroll(full)
      for (uint k = 0u; k < 4u; ++k) {
        g4[k] = uint(smem.e.cnt_g[r][b4 + k]);
        e4[k] = uint(smem.e.cnt_e[r][b4 + k]);
        lg_sum += g4[k];
        le_sum += e4[k];
      }
      const uint pg_l = metal::simd_prefix_exclusive_sum(lg_sum);
      const uint pe_l = metal::simd_prefix_exclusive_sum(le_sum);
      if (lane == 31u) {
        smem.e.tot_g[r] = ushort(pg_l + lg_sum);
        smem.e.tot_e[r] = ushort(pe_l + le_sum);
      }
      uint ag = pg_l;
      uint ae = pe_l;
      #pragma clang loop unroll(full)
      for (uint k = 0u; k < 4u; ++k) {
        smem.e.cnt_g[r][b4 + k] = ushort(ag);
        smem.e.cnt_e[r][b4 + k] = ushort(ae);
        ag += g4[k];
        ae += e4[k];
      }
    }
    threadgroup_barrier(metal::mem_flags::mem_threadgroup);

    if (do_radix) {
      {
        uint gb = run_g + uint(smem.e.cnt_g[fm][idx0]);
        uint eb = run_e + uint(smem.e.cnt_e[fm][idx0]);
        uint sel = gt0 | ((eb < need_eq) ? eq0 : 0u);
        while (sel != 0u) {
          const uint k = metal::ctz(sel);
          sel &= (sel - 1u);
          const uint bit = 1u << k;
          if ((gt0 & bit) != 0u) {
            const uint pos = gb + metal::min(eb, need_eq);
            if (pos < KTOP) {
              outp[pos] = int(lo + c0_st + k);
              out_sc[pos] = ord_to_half(ushort(v0[k]));
            }
            gb += 1u;
          } else {
            if (eb < need_eq) {
              const uint pos = gb + eb;
              if (pos < KTOP) {
                outp[pos] = int(lo + c0_st + k);
                out_sc[pos] = ord_to_half(ushort(v0[k]));
              }
            }
            eb += 1u;
          }
        }
      }
      {
        uint gb = run_g + uint(smem.e.cnt_g[fm][idx1]);
        uint eb = run_e + uint(smem.e.cnt_e[fm][idx1]);
        uint sel = gt1 | ((eb < need_eq) ? eq1 : 0u);
        while (sel != 0u) {
          const uint k = metal::ctz(sel);
          sel &= (sel - 1u);
          const uint bit = 1u << k;
          if ((gt1 & bit) != 0u) {
            const uint pos = gb + metal::min(eb, need_eq);
            if (pos < KTOP) {
              outp[pos] = int(lo + c1_st + k);
              out_sc[pos] = ord_to_half(ushort(v1[k]));
            }
            gb += 1u;
          } else {
            if (eb < need_eq) {
              const uint pos = gb + eb;
              if (pos < KTOP) {
                outp[pos] = int(lo + c1_st + k);
                out_sc[pos] = ord_to_half(ushort(v1[k]));
              }
            }
            eb += 1u;
          }
        }
      }
      run_g += uint(smem.e.tot_g[fm]);
      run_e += uint(smem.e.tot_e[fm]);
    }
    threadgroup_barrier(metal::mem_flags::mem_threadgroup);
  }
}

#elif QSA_KERNEL == 34

// Batched TG-shared S<=8 / Tree split-KV sparse+dense (`KB==0`) verify attention partials across up to 12 lanes (`NO_STRIDES=1`, 31 Metal buffers, anc packed in metab)
// or up to 5 lanes (`NO_STRIDES=0` strided KV fallback, 28 Metal buffers; Metal limits compute encoders to 31 buffers).
// Inputs (NO_STRIDES=1): qb, nkb, nvb, blkb, metab, tk0..tk11, tv0..tv11 (29 inputs + 2 outputs = 31 buffers).
// Inputs (NO_STRIDES=0): qb, nkb, nvb, blkb, ancb, metab, hk0..hk4, hv0..hv4 (16 inputs + 2 outputs + 10 *_strides = 28 buffers).
// Grid: (NS * GQA * 32, Hk, M_chunk), TG: (GQA * 32, 1, 1) -> writes pacc/pml in tnx_qsa_small_s_merge layout.
#ifndef QSA_TREE_BATCH_NO_STRIDES
#define QSA_TREE_BATCH_NO_STRIDES 0
#endif
constexpr int B_CAP_TREE = (QSA_TREE_BATCH_NO_STRIDES != 0) ? 12 : 5;
constexpr int META_LANE_STRIDE = (QSA_TREE_BATCH_NO_STRIDES != 0) ? 20 : 12;
const int hk_id = int(threadgroup_position_in_grid.y);
const int s_glob = int(threadgroup_position_in_grid.z);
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
const long q_st1 = M_tot_l * 256l;
const long q_st2 = 256l;
const long q_st3 = 1l;
const long nk_st1 = M_tot_l * 256l;
const long nk_st2 = 256l;
const long nk_st3 = 1l;
const long nv_st1 = M_tot_l * 256l;
const long nv_st2 = 256l;
const long nv_st3 = 1l;

int b_id = -1;
int s_loc = 0;
for (int bi = 0; bi < B_CAP_TREE; ++bi) {
  if (bi >= n_act) break;
  const int mb = 8 + bi * META_LANE_STRIDE;
  const int r0_loc = metab[mb + 0] - chunk_row0;
  const int wl = metab[mb + 1];
  if (s_glob >= r0_loc && s_glob < r0_loc + wl) {
    b_id = bi;
    s_loc = s_glob - r0_loc;
    break;
  }
}
if (b_id < 0 || s_glob >= M_chunk) return;

const int m_off = 8 + b_id * META_LANE_STRIDE;
const int row_off = metab[m_off + 0];
const int qL = metab[m_off + 1];
const int p0 = metab[m_off + 2];
const int nb_blk_limit = metab[m_off + 3];
const int nk_len = metab[m_off + 8];
const int tree_mode = metab[m_off + 9];
const int KB = metab[m_off + 10];

#if QSA_TREE_BATCH_NO_STRIDES != 0
const device T* hk_ptr = tk0;
const device T* hv_ptr = tv0;
const long hk_st1 = (long)(((ulong)(uint)metab[m_off + 5] << 32) | (ulong)(uint)metab[m_off + 4]);
const long hk_st2 = 256l;
const long hk_st3 = 1l;
const long hv_st1 = (long)(((ulong)(uint)metab[m_off + 7] << 32) | (ulong)(uint)metab[m_off + 6]);
const long hv_st2 = 256l;
const long hv_st3 = 1l;
switch (b_id) {
  case 0: hk_ptr = tk0; hv_ptr = tv0; break;
  case 1: hk_ptr = tk1; hv_ptr = tv1; break;
  case 2: hk_ptr = tk2; hv_ptr = tv2; break;
  case 3: hk_ptr = tk3; hv_ptr = tv3; break;
  case 4: hk_ptr = tk4; hv_ptr = tv4; break;
  case 5: hk_ptr = tk5; hv_ptr = tv5; break;
  case 6: hk_ptr = tk6; hv_ptr = tv6; break;
  case 7: hk_ptr = tk7; hv_ptr = tv7; break;
  case 8: hk_ptr = tk8; hv_ptr = tv8; break;
  case 9: hk_ptr = tk9; hv_ptr = tv9; break;
  case 10: hk_ptr = tk10; hv_ptr = tv10; break;
  default: hk_ptr = tk11; hv_ptr = tv11; break;
}
#else
const device T* hk_ptr = hk0;
const device T* hv_ptr = hv0;
long hk_st1 = hk0_strides[1], hk_st2 = hk0_strides[2], hk_st3 = hk0_strides[3];
long hv_st1 = hv0_strides[1], hv_st2 = hv0_strides[2], hv_st3 = hv0_strides[3];
switch (b_id) {
  case 0:
    hk_ptr = hk0; hv_ptr = hv0;
    hk_st1 = hk0_strides[1]; hk_st2 = hk0_strides[2]; hk_st3 = hk0_strides[3];
    hv_st1 = hv0_strides[1]; hv_st2 = hv0_strides[2]; hv_st3 = hv0_strides[3];
    break;
  case 1:
    hk_ptr = hk1; hv_ptr = hv1;
    hk_st1 = hk1_strides[1]; hk_st2 = hk1_strides[2]; hk_st3 = hk1_strides[3];
    hv_st1 = hv1_strides[1]; hv_st2 = hv1_strides[2]; hv_st3 = hv1_strides[3];
    break;
  case 2:
    hk_ptr = hk2; hv_ptr = hv2;
    hk_st1 = hk2_strides[1]; hk_st2 = hk2_strides[2]; hk_st3 = hk2_strides[3];
    hv_st1 = hv2_strides[1]; hv_st2 = hv2_strides[2]; hv_st3 = hv2_strides[3];
    break;
  case 3:
    hk_ptr = hk3; hv_ptr = hv3;
    hk_st1 = hk3_strides[1]; hk_st2 = hk3_strides[2]; hk_st3 = hk3_strides[3];
    hv_st1 = hv3_strides[1]; hv_st2 = hv3_strides[2]; hv_st3 = hv3_strides[3];
    break;
  default:
    hk_ptr = hk4; hv_ptr = hv4;
    hk_st1 = hk4_strides[1]; hk_st2 = hk4_strides[2]; hk_st3 = hk4_strides[3];
    hv_st1 = hv4_strides[1]; hv_st2 = hv4_strides[2]; hv_st3 = hv4_strides[3];
    break;
}
#endif

const long bl_off = (long)(row_off + s_loc) * bl_s2;
threadgroup int nsel_tg;
threadgroup int anc_pos[16];
threadgroup int n_anc_tg;
threadgroup uint4 k_tg[8][32];
threadgroup uint4 v_tg[8][32];
threadgroup uchar tok_ok_tg[8];

if (tix == 0) {
  int lo_b = 0;
  int hi_b = KB;
  while (lo_b < hi_b) {
    const int mid_b = (lo_b + hi_b) >> 1;
    if (blkb[bl_off + (long)mid_b] != 0x7fffffff) {
      lo_b = mid_b + 1;
    } else {
      hi_b = mid_b;
    }
  }
  nsel_tg = lo_b;
  if (tree_mode != 0) {
#if QSA_TREE_BATCH_NO_STRIDES != 0
    const uint msk = uint(metab[m_off + 12 + s_loc]);
#else
    const uint msk = ancb[row_off + s_loc];
#endif
    int na = 0;
    const int lim = metal::min(nk_len, 16);
    for (int u = 0; u < lim; ++u) {
      if ((msk >> u) & 1u) anc_pos[na++] = p0 + u;
    }
    n_anc_tg = na;
  }
}
threadgroup_barrier(mem_flags::mem_threadgroup);

const int nsel = nsel_tg;
const int sel_len = nsel * RATIO;

int n_anc = 0;
int hist_complete = 0;
int n_htail = 0;
int tail_start = 0;
int tok_end = 0;
int n_htail_eff = 0;
int n_anc_tail_off = 0;
int n_extra_node = 0;
int L = 0;

if (tree_mode != 0) {
  n_anc = n_anc_tg;
  if (KB == 0) {
    // KB == 0 selects the dense causal prefix 0..p0-1 + tree ancestors without dereferencing blkb.
    hist_complete = 0;
    tail_start = 0;
    n_htail = p0;
    n_extra_node = 0;
    n_anc_tail_off = 0;
    n_htail_eff = p0;
    L = p0 + n_anc;
  } else {
    hist_complete = (p0 > 0) ? (p0 / RATIO) : 0;
    tail_start = hist_complete * RATIO;
    n_htail = (p0 > tail_start) ? (p0 - tail_start) : 0;
    n_extra_node = (nb_blk_limit > 0) ? ((n_htail + n_anc) / RATIO) : 0;
    if (n_extra_node > 0) {
      n_anc_tail_off = n_extra_node * RATIO - n_htail;
      n_htail_eff = 0;
    } else {
      n_anc_tail_off = 0;
      n_htail_eff = n_htail;
    }
    const int n_anc_tail = (n_anc > n_anc_tail_off) ? (n_anc - n_anc_tail_off) : 0;
    L = sel_len + n_htail_eff + n_anc_tail;
  }
} else {
  const int p = p0 + s_loc;
  const int complete = (p + 1 > 0) ? ((p + 1) / RATIO) : 0;
  // KB == 0 selects the dense causal prefix 0..p without dereferencing blkb.
  tail_start = (KB == 0) ? 0 : (complete * RATIO);
  tok_end = metal::min(p + 1, p0 + qL);
  const int ntail = (tok_end > tail_start) ? (tok_end - tail_start) : 0;
  L = (tok_end > 0) ? (sel_len + ntail) : 0;
}

const int j_lo = split * CH;
const int j_hi = metal::min(j_lo + CH, L);

const long q_base = (long)head * q_st1 + (long)(row_off + s_loc) * q_st2;
const long hk_base = (long)hk_id * hk_st1;
const long hv_base = (long)hk_id * hv_st1;
const long nk_base = (long)hk_id * nk_st1 + (long)row_off * nk_st2;
const long nv_base = (long)hk_id * nv_st1 + (long)row_off * nv_st2;
const bool q_vec = (reinterpret_cast<ulong>(qb + q_base) & 15ul) == 0 && q_st3 == 1;
const bool hk_vec = (p0 > 0) && (reinterpret_cast<ulong>(hk_ptr + hk_base) & 15ul) == 0 && hk_st3 == 1 && (hk_st2 & 7) == 0;
const bool hv_vec = (p0 > 0) && (reinterpret_cast<ulong>(hv_ptr + hv_base) & 15ul) == 0 && hv_st3 == 1 && (hv_st2 & 7) == 0;
const bool nk_vec = (reinterpret_cast<ulong>(nkb + nk_base) & 15ul) == 0 && nk_st3 == 1 && (nk_st2 & 7) == 0;
const bool nv_vec = (reinterpret_cast<ulong>(nvb + nv_base) & 15ul) == 0 && nv_st3 == 1 && (nv_st2 & 7) == 0;

float qf[8];
if (q_vec) {
  tnx_unpack8_f32(*((const device uint4*)(qb + q_base) + lane), qf);
} else {
  for (int d = 0; d < 8; ++d) qf[d] = float(qb[q_base + (long)(lane * 8 + d) * q_st3]);
}
#pragma clang loop unroll(full)
for (int d = 0; d < 8; ++d) qf[d] *= scale_log2e;

float m_acc = -3.0e38f;
float l_acc = 0.0f;
float acc[8];
#pragma clang loop unroll(full)
for (int d = 0; d < 8; ++d) acc[d] = 0.0f;

const int kL_tot = p0 + nk_len;

if (j_lo < j_hi) {
  for (int bi = 0; bi < CH / 8; ++bi) {
    const int jb = j_lo + bi * 8;
    if (jb >= j_hi) break;
    if (bi > 0) threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int i = sgid; i < 8; i += GQA) {
      const int vi = jb + i;
      int pos_raw = 0;
      bool ok_t = false;
      if (vi < j_hi) {
        if (tree_mode != 0) {
          if (vi < sel_len) {
            const int b_i = vi / RATIO;
            const int r_in_b = vi - b_i * RATIO;
            const int b_id_val = blkb[bl_off + (long)b_i];
            if (nb_blk_limit > 0 && b_id_val >= hist_complete) {
              if (b_id_val < hist_complete + n_extra_node) {
                const int slot = (b_id_val - hist_complete) * RATIO + r_in_b;
                if (slot < n_htail) {
                  pos_raw = tail_start + slot;
                  ok_t = (pos_raw >= 0 && pos_raw < p0);
                } else {
                  const int ai = slot - n_htail;
                  pos_raw = (ai < n_anc) ? anc_pos[ai] : 0;
                  ok_t = (ai < n_anc && pos_raw >= p0 && pos_raw < kL_tot);
                }
              } else {
                ok_t = false;
              }
            } else {
              pos_raw = b_id_val * RATIO + r_in_b;
              ok_t = (pos_raw >= 0 && pos_raw < p0);
            }
          } else if (vi < sel_len + n_htail_eff) {
            pos_raw = tail_start + (vi - sel_len);
            ok_t = (pos_raw >= 0 && pos_raw < p0);
          } else {
            const int ai = n_anc_tail_off + (vi - sel_len - n_htail_eff);
            pos_raw = (ai < n_anc) ? anc_pos[ai] : 0;
            ok_t = (ai < n_anc && pos_raw >= p0 && pos_raw < kL_tot);
          }
        } else {
          if (vi < sel_len) {
            const int b_i = vi / RATIO;
            pos_raw = blkb[bl_off + (long)b_i] * RATIO + (vi - b_i * RATIO);
          } else {
            pos_raw = tail_start + (vi - sel_len);
          }
          ok_t = (pos_raw >= 0 && pos_raw < tok_end);
        }
      }
      if (lane == 0u) tok_ok_tg[i] = ok_t ? 1u : 0u;
      if (ok_t) {
        const int pos = (kL_tot > 0) ? metal::clamp(pos_raw, 0, kL_tot - 1) : 0;
        if (pos < p0) {
          const long rb_k = hk_base + (long)pos * hk_st2;
          if (hk_vec) {
            k_tg[i][lane] = *((const device uint4*)(hk_ptr + rb_k) + lane);
          } else {
            T ke[8];
            for (int d = 0; d < 8; ++d) ke[d] = T(hk_ptr[rb_k + (long)(lane * 8 + d) * hk_st3]);
            k_tg[i][lane] = tnx_pack8_elem(ke);
          }
          const long rb_v = hv_base + (long)pos * hv_st2;
          if (hv_vec) {
            v_tg[i][lane] = *((const device uint4*)(hv_ptr + rb_v) + lane);
          } else {
            T ve[8];
            for (int d = 0; d < 8; ++d) ve[d] = T(hv_ptr[rb_v + (long)(lane * 8 + d) * hv_st3]);
            v_tg[i][lane] = tnx_pack8_elem(ve);
          }
        } else {
          const long rb_k = nk_base + (long)(pos - p0) * nk_st2;
          if (nk_vec) {
            k_tg[i][lane] = *((const device uint4*)(nkb + rb_k) + lane);
          } else {
            T ke[8];
            for (int d = 0; d < 8; ++d) ke[d] = T(nkb[rb_k + (long)(lane * 8 + d) * nk_st3]);
            k_tg[i][lane] = tnx_pack8_elem(ke);
          }
          const long rb_v = nv_base + (long)(pos - p0) * nv_st2;
          if (nv_vec) {
            v_tg[i][lane] = *((const device uint4*)(nvb + rb_v) + lane);
          } else {
            T ve[8];
            for (int d = 0; d < 8; ++d) ve[d] = T(nvb[rb_v + (long)(lane * 8 + d) * nv_st3]);
            v_tg[i][lane] = tnx_pack8_elem(ve);
          }
        }
      } else {
        k_tg[i][lane] = uint4(0);
        v_tg[i][lane] = uint4(0);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float part[8];
    #pragma clang loop unroll(full)
    for (int i = 0; i < 8; ++i) {
      float kf[8];
      tnx_unpack8_f32(k_tg[i][lane], kf);
      float a0 = qf[0] * kf[0], a1 = qf[1] * kf[1];
      a0 = fma(qf[2], kf[2], a0); a1 = fma(qf[3], kf[3], a1);
      a0 = fma(qf[4], kf[4], a0); a1 = fma(qf[5], kf[5], a1);
      a0 = fma(qf[6], kf[6], a0); a1 = fma(qf[7], kf[7], a1);
      part[i] = a0 + a1;
    }
    const float total = tnx_reduce8(part, lane);
    const bool lane_valid = (tok_ok_tg[lane >> 2] != 0u) && (jb + int(lane >> 2) < j_hi);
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
      tnx_unpack8_f32(v_tg[i][lane], vf);
      const float pi = simd_shuffle(p_wt, ushort(4 * i));
      #pragma clang loop unroll(full)
      for (int d = 0; d < 8; ++d) acc[d] = fma(pi, vf[d], acc[d]);
    }
  }
}

const long pidx = ((long)head * (long)M_chunk + (long)s_glob) * (long)NS + (long)split;
device float* pa = pacc + pidx * 256 + (long)lane * 8;
*((device float4*)pa) = float4(acc[0], acc[1], acc[2], acc[3]);
*((device float4*)(pa + 4)) = float4(acc[4], acc[5], acc[6], acc[7]);
if (lane == 0) {
  const bool empty = (j_lo >= j_hi) || (l_acc <= 0.0f);
  pml[pidx * 2] = empty ? -INFINITY : m_acc;
  pml[pidx * 2 + 1] = empty ? 0.0f : l_acc;
}

#elif QSA_KERNEL == 35

// Batched decode (S=1..16 per lane, B <= 16 lanes) fused QSA block score + on-the-fly extra-block pooling:
// q_bat [1, 4, M, 128] bf16, kraw_bat [1, M, 128] bf16, tail_bat [T_TOT, 128] bf16,
// knorm_b [128], gids_b, vflags_b, meta_b [B*10], scalars_b [16], pool0..pool15 -> out_bat [B, W_MAX, NB_MAX] f32 (25 buffers <= 31).
// Grid: ((n_hist_tgs_max + n_extra_max) * 256, 1, B), TG: (256, 1, 1).
static_assert(ROWS >= 1 && ROWS <= 16, "ROWS must be 1..16");
const uint b = threadgroup_position_in_grid.z;
const int n_lanes = scalars_b[1];
if (b >= uint(n_lanes)) return;
const int m_base = int(b) * 10;
const int row_off_b = meta_b[m_base + 0];
const int n_q_b = meta_b[m_base + 1];
const int nb_hist_b = meta_b[m_base + 2];
const int n_extra_b = meta_b[m_base + 3];
const int n_htail_b = meta_b[m_base + 4];
const int abs_blk0_b = meta_b[m_base + 5];
const int gids_off_b = meta_b[m_base + 6];
const int vflags_off_b = meta_b[m_base + 7];
const int tail_off_b = meta_b[m_base + 8];
if (n_q_b <= 0) return;

const int M_TOT = scalars_b[0];
const int W_MAX = scalars_b[2];
const int NB_MAX = scalars_b[3];
const int ratio = scalars_b[4];
const int rope_dims = scalars_b[5];
const uint n_hist_tgs_max = uint(scalars_b[6]);
const float rope_theta = as_type<float>(scalars_b[7]);
const float eps = as_type<float>(scalars_b[8]);
const uint n_hist_tgs_b = (uint(nb_hist_b) + 15u) / 16u;
const uint sgid = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const uint tg_x = threadgroup_position_in_grid.x;

if (tg_x < n_hist_tgs_max) {
  if (tg_x >= n_hist_tgs_b) return;
  const uint half_sg = lane >> 4;
  const uint lk = lane & 15u;
  const uint blk = tg_x * 16u + sgid * 2u + half_sg;
  if (blk >= uint(nb_hist_b)) return;

  const device bfloat* pool_b = pool0;
  switch (b) {
    case 0u: pool_b = pool0; break;
    case 1u: pool_b = pool1; break;
    case 2u: pool_b = pool2; break;
    case 3u: pool_b = pool3; break;
    case 4u: pool_b = pool4; break;
    case 5u: pool_b = pool5; break;
    case 6u: pool_b = pool6; break;
    case 7u: pool_b = pool7; break;
    case 8u: pool_b = pool8; break;
    case 9u: pool_b = pool9; break;
    case 10u: pool_b = pool10; break;
    case 11u: pool_b = pool11; break;
    case 12u: pool_b = pool12; break;
    case 13u: pool_b = pool13; break;
    case 14u: pool_b = pool14; break;
    default: pool_b = pool15; break;
  }

  float pk[8];
  const device bfloat* p_ptr = pool_b + (long)blk * 128l + (long)(lk * 8u);
  if ((reinterpret_cast<ulong>(p_ptr) & 15ul) == 0ul) {
    tnx_unpack8_f32(*(const device uint4*)p_ptr, pk);
  } else {
    #pragma clang loop unroll(full)
    for (int d = 0; d < 8; ++d) pk[d] = float(p_ptr[d]);
  }

  for (int r = 0; r < ROWS; ++r) {
    if (r >= n_q_b) break;
    float sum_r = 0.0f;
    #pragma clang loop unroll(full)
    for (int h = 0; h < 4; ++h) {
      const device bfloat* q_ptr = q_bat + ((ulong)h * (ulong)M_TOT + (ulong)(row_off_b + r)) * 128ul + (ulong)lk * 8ul;
      float qf[8];
      if ((reinterpret_cast<ulong>(q_ptr) & 15ul) == 0ul) {
        tnx_unpack8_f32(*(const device uint4*)q_ptr, qf);
      } else {
        #pragma clang loop unroll(full)
        for (int d = 0; d < 8; ++d) qf[d] = float(q_ptr[d]);
      }
      float d0 = qf[0] * pk[0], d1 = qf[1] * pk[1];
      d0 = metal::fma(qf[2], pk[2], d0); d1 = metal::fma(qf[3], pk[3], d1);
      d0 = metal::fma(qf[4], pk[4], d0); d1 = metal::fma(qf[5], pk[5], d1);
      d0 = metal::fma(qf[6], pk[6], d0); d1 = metal::fma(qf[7], pk[7], d1);
      float d = d0 + d1;
      d += simd_shuffle_xor(d, ushort(1));
      d += simd_shuffle_xor(d, ushort(2));
      d += simd_shuffle_xor(d, ushort(4));
      d += simd_shuffle_xor(d, ushort(8));
      sum_r += metal::max(d, 0.0f);
    }
    if (lk == 0u) out_bat[((ulong)b * (ulong)W_MAX + (ulong)r) * (ulong)NB_MAX + (ulong)blk] = sum_r;
  }
} else {
  const int b_idx = int(tg_x - n_hist_tgs_max);
  if (b_idx >= n_extra_b) return;
  for (int r = int(sgid); r < n_q_b; r += 8) {
    const int vis_idx = b_idx * n_q_b + r;
    const ulong out_idx = ((ulong)b * (ulong)W_MAX + (ulong)r) * (ulong)NB_MAX + (ulong)(nb_hist_b + b_idx);
    if (vflags_b[vflags_off_b + vis_idx] == 0) {
      if (lane == 0u) out_bat[out_idx] = -INFINITY;
      continue;
    }

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    float acc2 = 0.0f;
    float acc3 = 0.0f;
    const int g_base = gids_off_b + vis_idx * ratio;
    for (int j = 0; j < ratio; ++j) {
      const int rid = gids_b[g_base + j];
      const device bfloat* src = (rid < n_htail_b)
          ? (tail_bat + (size_t(tail_off_b) + size_t(rid)) * 128u)
          : (kraw_bat + (size_t(row_off_b) + size_t(rid - n_htail_b)) * 128u);
      acc0 += float(src[lane]);
      acc1 += float(src[lane + 32u]);
      acc2 += float(src[lane + 64u]);
      acc3 += float(src[lane + 96u]);
    }

    const float inv_r = 1.0f / float(ratio);
    float v0 = float(bfloat(acc0 * inv_r));
    float v1 = float(bfloat(acc1 * inv_r));
    float v2 = float(bfloat(acc2 * inv_r));
    float v3 = float(bfloat(acc3 * inv_r));

    const float ss = simd_sum(v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3);
    const float inv_rms = metal::rsqrt(ss * (1.0f / 128.0f) + eps);
    v0 = float(bfloat((v0 * inv_rms) * float(knorm_b[lane])));
    v1 = float(bfloat((v1 * inv_rms) * float(knorm_b[lane + 32u])));
    v2 = float(bfloat((v2 * inv_rms) * float(knorm_b[lane + 64u])));
    v3 = float(bfloat((v3 * inv_rms) * float(knorm_b[lane + 96u])));

    if (rope_dims == 64) {
      const float pos = float(abs_blk0_b + b_idx * ratio);
      const float inv_freq = metal::pow(rope_theta, -float(2u * lane) / 64.0f);
      const float ang = pos * inv_freq;
      const float cs = metal::cos(ang);
      const float sn = metal::sin(ang);
      const float r0 = v0 * cs - v1 * sn;
      const float r1 = v0 * sn + v1 * cs;
      v0 = r0;
      v1 = r1;
    }

    float total = 0.0f;
    #pragma clang loop unroll(full)
    for (int h = 0; h < 4; ++h) {
      const size_t q_off = (size_t(h) * size_t(M_TOT) + size_t(row_off_b + r)) * 128u;
      const float q0 = float(q_bat[q_off + lane]);
      const float q1 = float(q_bat[q_off + lane + 32u]);
      const float q2 = float(q_bat[q_off + lane + 64u]);
      const float q3 = float(q_bat[q_off + lane + 96u]);
      const float dh = simd_sum(metal::fma(q0, v0, metal::fma(q1, v1, metal::fma(q2, v2, q3 * v3))));
      total += metal::max(0.0f, dh);
    }

    if (lane == 0u) out_bat[out_idx] = total;
  }
}

#elif QSA_KERNEL == 36

// Fused QSA key pool (4-row f32 mean -> bf16) + rmsNorm(KNORM) + RoPE(rope_dims=64, scale=4.0, offset=nb_cached)
// + row-wise symmetric int8 quant (max(|v|)/127, floor 1e-20).
// FULL_K [1, n_new * 4, 128] bf16 (possibly strided), KNORM [128] KNORM_T, PARAMS [5] int32.
// OUT_POOL [1, n_new, 128] bf16, OUT_Q [1, n_new, 128] int8, OUT_S [1, 1, n_new] f32.
// Grid: (((n_new + 3) / 4) * 128, 1, 1), TG: (128, 1, 1) (4 simdgroups, 1 block per simdgroup).
const int n_new = PARAMS[0];
const int rope_dims = PARAMS[1];
const float rope_theta = as_type<float>(PARAMS[2]);
const float eps = as_type<float>(PARAMS[3]);
const int nb_cached = PARAMS[4];

const int b = int(threadgroup_position_in_grid.x) * 4 + int(simdgroup_index_in_threadgroup);
if (b >= n_new) return;
const uint lane = thread_index_in_simdgroup;

const size_t s1 = (size_t)FULL_K_strides[1];
const size_t s2 = (size_t)FULL_K_strides[2];
const size_t ks0 = (size_t)KNORM_strides[0];
const size_t row0 = (size_t)b * 4ul;

float acc0 = 0.0f;
float acc1 = 0.0f;
float acc2 = 0.0f;
float acc3 = 0.0f;
if (s2 == 1ul) {
  #pragma clang loop unroll(full)
  for (int j = 0; j < 4; ++j) {
    const device bfloat* rp = FULL_K + (row0 + (size_t)j) * s1;
    acc0 += float(rp[lane]);
    acc1 += float(rp[lane + 32u]);
    acc2 += float(rp[lane + 64u]);
    acc3 += float(rp[lane + 96u]);
  }
} else {
  #pragma clang loop unroll(full)
  for (int j = 0; j < 4; ++j) {
    const device bfloat* rp = FULL_K + (row0 + (size_t)j) * s1;
    acc0 += float(rp[(size_t)lane * s2]);
    acc1 += float(rp[(size_t)(lane + 32u) * s2]);
    acc2 += float(rp[(size_t)(lane + 64u) * s2]);
    acc3 += float(rp[(size_t)(lane + 96u) * s2]);
  }
}

float v0 = float(bfloat(acc0 * 0.25f));
float v1 = float(bfloat(acc1 * 0.25f));
float v2 = float(bfloat(acc2 * 0.25f));
float v3 = float(bfloat(acc3 * 0.25f));

const float ss = simd_sum(v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3);
const float inv_rms = metal::precise::rsqrt(ss * (1.0f / 128.0f) + eps);
v0 = float(bfloat((v0 * inv_rms) * float(KNORM[(size_t)lane * ks0])));
v1 = float(bfloat((v1 * inv_rms) * float(KNORM[(size_t)(lane + 32u) * ks0])));
v2 = float(bfloat((v2 * inv_rms) * float(KNORM[(size_t)(lane + 64u) * ks0])));
v3 = float(bfloat((v3 * inv_rms) * float(KNORM[(size_t)(lane + 96u) * ks0])));

if (rope_dims == 64) {
  const float pos = float(nb_cached + b) * 4.0f;
  const float inv_freq = metal::precise::exp2((-float(2u * lane) / 64.0f) * metal::precise::log2(rope_theta));
  const float ang = pos * inv_freq;
  const float cs = metal::precise::cos(ang);
  const float sn = metal::precise::sin(ang);
  const float r0 = v0 * cs - v1 * sn;
  const float r1 = v0 * sn + v1 * cs;
  v0 = r0;
  v1 = r1;
}

const bfloat bv0 = bfloat(v0);
const bfloat bv1 = bfloat(v1);
const bfloat bv2 = bfloat(v2);
const bfloat bv3 = bfloat(v3);

const size_t out_base = (size_t)b * 128ul;
OUT_POOL[out_base + lane] = bv0;
OUT_POOL[out_base + lane + 32u] = bv1;
OUT_POOL[out_base + lane + 64u] = bv2;
OUT_POOL[out_base + lane + 96u] = bv3;

const float fv0 = float(bv0);
const float fv1 = float(bv1);
const float fv2 = float(bv2);
const float fv3 = float(bv3);
float amax = metal::max(metal::max(metal::fabs(fv0), metal::fabs(fv1)),
                        metal::max(metal::fabs(fv2), metal::fabs(fv3)));
amax = simd_max(amax);
const float sc = metal::max(amax, 1e-20f) / 127.0f;
OUT_Q[out_base + lane] = int8_t(metal::clamp(int(metal::rint(fv0 / sc)), -127, 127));
OUT_Q[out_base + lane + 32u] = int8_t(metal::clamp(int(metal::rint(fv1 / sc)), -127, 127));
OUT_Q[out_base + lane + 64u] = int8_t(metal::clamp(int(metal::rint(fv2 / sc)), -127, 127));
OUT_Q[out_base + lane + 96u] = int8_t(metal::clamp(int(metal::rint(fv3 / sc)), -127, 127));
if (lane == 0u) OUT_S[b] = sc;

#elif QSA_KERNEL == 37

// Multi-Q KV-sharing batched S=2..5 / Tree split-KV sparse+dense (`KB==0`) verify attention partials across up to 12 lanes
// (`NO_STRIDES=1`, 31 Metal buffers, anc packed in metab) or up to 5 lanes (`NO_STRIDES=0`, 28 Metal buffers).
// 1 TG per (split, hk_id, lane_in_chunk): deduplicates/unions history blocks across all W queries of the lane
// and streams each KV token ONCE from DRAM into shared k_tg/v_tg for all 8 Q-heads x W queries.
// Grid: (NS * GQA * 32, Hk, n_act), TG: (GQA * 32, 1, 1) -> writes pacc/pml in tnx_qsa_small_s_merge layout.
#ifndef QSA_TREE_BATCH_NO_STRIDES
#define QSA_TREE_BATCH_NO_STRIDES 0
#endif
#ifndef QSA_TREE_BATCH_SOLO
#define QSA_TREE_BATCH_SOLO 0
#endif
#ifndef K37_FAST_MODE
#define K37_FAST_MODE 0
#endif
#ifndef K37_ALLOW_W8
#define K37_ALLOW_W8 0
#endif
static_assert(GQA == 8, "QSA_KERNEL 37 requires GQA == 8");
#if QSA_TREE_BATCH_SOLO != 0
constexpr int B_CAP_TREE = 1;
constexpr int META_LANE_STRIDE = 12;
#else
constexpr int B_CAP_TREE = (QSA_TREE_BATCH_NO_STRIDES != 0) ? 12 : 5;
constexpr int META_LANE_STRIDE = (QSA_TREE_BATCH_NO_STRIDES != 0) ? 20 : 12;
#endif
#if (K37_FAST_MODE != 0) || (K37_ALLOW_W8 != 0)
static_assert(MAX_W >= 2 && MAX_W <= 8, "QSA_KERNEL 37 MAX_W out of range");
constexpr int K37_MAX_W = MAX_W;
#else
constexpr int K37_MAX_W = 5;
#endif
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

#if QSA_TREE_BATCH_SOLO != 0
(void)M_tot_l;
const long q_st1 = qb_strides[1];
const long q_st2 = qb_strides[2];
const long q_st3 = qb_strides[3];
const long nk_st1 = nkb_strides[1];
const long nk_st2 = nkb_strides[2];
const long nk_st3 = nkb_strides[3];
const long nv_st1 = nvb_strides[1];
const long nv_st2 = nvb_strides[2];
const long nv_st3 = nvb_strides[3];
#else
const long q_st1 = M_tot_l * 256l;
const long q_st2 = 256l;
const long q_st3 = 1l;
const long nk_st1 = M_tot_l * 256l;
const long nk_st2 = 256l;
const long nk_st3 = 1l;
const long nv_st1 = M_tot_l * 256l;
const long nv_st2 = 256l;
const long nv_st3 = 1l;
#endif

#if QSA_TREE_BATCH_SOLO != 0
const device T* hk_ptr = hk0;
const device T* hv_ptr = hv0;
const long hk_st1 = hk0_strides[1], hk_st2 = hk0_strides[2], hk_st3 = hk0_strides[3];
const long hv_st1 = hv0_strides[1], hv_st2 = hv0_strides[2], hv_st3 = hv0_strides[3];
#elif QSA_TREE_BATCH_NO_STRIDES != 0
const device T* hk_ptr = tk0;
const device T* hv_ptr = tv0;
const long hk_st1 = (long)(((ulong)(uint)metab[m_off + 5] << 32) | (ulong)(uint)metab[m_off + 4]);
const long hk_st2 = 256l;
const long hk_st3 = 1l;
const long hv_st1 = (long)(((ulong)(uint)metab[m_off + 7] << 32) | (ulong)(uint)metab[m_off + 6]);
const long hv_st2 = 256l;
const long hv_st3 = 1l;
switch (b_id) {
  case 0: hk_ptr = tk0; hv_ptr = tv0; break;
  case 1: hk_ptr = tk1; hv_ptr = tv1; break;
  case 2: hk_ptr = tk2; hv_ptr = tv2; break;
  case 3: hk_ptr = tk3; hv_ptr = tv3; break;
  case 4: hk_ptr = tk4; hv_ptr = tv4; break;
  case 5: hk_ptr = tk5; hv_ptr = tv5; break;
  case 6: hk_ptr = tk6; hv_ptr = tv6; break;
  case 7: hk_ptr = tk7; hv_ptr = tv7; break;
  case 8: hk_ptr = tk8; hv_ptr = tv8; break;
  case 9: hk_ptr = tk9; hv_ptr = tv9; break;
  case 10: hk_ptr = tk10; hv_ptr = tv10; break;
  default: hk_ptr = tk11; hv_ptr = tv11; break;
}
#else
const device T* hk_ptr = hk0;
const device T* hv_ptr = hv0;
long hk_st1 = hk0_strides[1], hk_st2 = hk0_strides[2], hk_st3 = hk0_strides[3];
long hv_st1 = hv0_strides[1], hv_st2 = hv0_strides[2], hv_st3 = hv0_strides[3];
switch (b_id) {
  case 0:
    hk_ptr = hk0; hv_ptr = hv0;
    hk_st1 = hk0_strides[1]; hk_st2 = hk0_strides[2]; hk_st3 = hk0_strides[3];
    hv_st1 = hv0_strides[1]; hv_st2 = hv0_strides[2]; hv_st3 = hv0_strides[3];
    break;
  case 1:
    hk_ptr = hk1; hv_ptr = hv1;
    hk_st1 = hk1_strides[1]; hk_st2 = hk1_strides[2]; hk_st3 = hk1_strides[3];
    hv_st1 = hv1_strides[1]; hv_st2 = hv1_strides[2]; hv_st3 = hv1_strides[3];
    break;
  case 2:
    hk_ptr = hk2; hv_ptr = hv2;
    hk_st1 = hk2_strides[1]; hk_st2 = hk2_strides[2]; hk_st3 = hk2_strides[3];
    hv_st1 = hv2_strides[1]; hv_st2 = hv2_strides[2]; hv_st3 = hv2_strides[3];
    break;
  case 3:
    hk_ptr = hk3; hv_ptr = hv3;
    hk_st1 = hk3_strides[1]; hk_st2 = hk3_strides[2]; hk_st3 = hk3_strides[3];
    hv_st1 = hv3_strides[1]; hv_st2 = hv3_strides[2]; hv_st3 = hv3_strides[3];
    break;
  default:
    hk_ptr = hk4; hv_ptr = hv4;
    hk_st1 = hk4_strides[1]; hk_st2 = hk4_strides[2]; hk_st3 = hk4_strides[3];
    hv_st1 = hv4_strides[1]; hv_st2 = hv4_strides[2]; hv_st3 = hv4_strides[3];
    break;
}
#endif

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
static_assert(sizeof(K37Smem) <= ((K37_MAX_W <= 6) ? 16384u : 24576u), "K37Smem budget exceeded");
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
    const long bl_off_w = (long)(row_off + w) * bl_s2;
    int lo_b = 0;
    int hi_b = KB;
    while (lo_b < hi_b) {
      const int mid_b = (lo_b + hi_b) >> 1;
      if (blkb[bl_off_w + (long)mid_b] != 0x7fffffff) {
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
      if (blkb[bl_off_w + (long)mid_h] < hist_complete) {
        lo_h = mid_h + 1;
      } else {
        hi_h = mid_h;
      }
    }
    sm.nsel_h[w] = lo_h;
  }
  if (tree_mode != 0) {
#if QSA_TREE_BATCH_NO_STRIDES != 0
    const uint msk = uint(metab[m_off + 12 + w]);
#else
    const uint msk = ancb[row_off + w];
#endif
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
// On split == NS - 1, thread 0 also computes Part-2 (tail + extra + new) attendance masks.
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
  const long bl_off0 = (long)row_off * bl_s2;
  int v0_0 = 0;
  int v0_1 = 0;
  if (tix < n0 && tix < K37_MAX_KB) {
    v0_0 = blkb[bl_off0 + (long)tix];
    sm.b_sm[0][tix] = v0_0;
  }
  if (tix + 256 < n0 && tix + 256 < K37_MAX_KB) {
    v0_1 = blkb[bl_off0 + (long)(tix + 256)];
    sm.b_sm[0][tix + 256] = v0_1;
  }
  for (int w = 1; w < qL; ++w) {
    const int nw = sm.nsel_h[w];
    const long bl_off_w = (long)(row_off + w) * bl_s2;
    if (tix < nw && tix < K37_MAX_KB) {
      const int vw = blkb[bl_off_w + (long)tix];
      sm.b_sm[w][tix] = vw;
      if (lens_eq && vw != v0_0) any_diff = 1u;
    }
    if (tix + 256 < nw && tix + 256 < K37_MAX_KB) {
      const int vw = blkb[bl_off_w + (long)(tix + 256)];
      sm.b_sm[w][tix + 256] = vw;
      if (lens_eq && vw != v0_1) any_diff = 1u;
    }
  }
  const uint sg_diff = simd_any(any_diff != 0u) ? 1u : 0u;
  if (lane == 0u) sm.diff_sg[sgid] = sg_diff;

  if (split == NS - 1 && tix == 0) {
    for (int w = 0; w < qL; ++w) {
      const long bl_off_w = (long)(row_off + w) * bl_s2;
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
            const int b_id_val = blkb[bl_off_w + (long)b_i];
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
            pos_raw = blkb[bl_off_w + (long)b_i] * RATIO + (vi - b_i * RATIO);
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

// Step 3: construct this split's union slice sm.slice_uni[0..n_u-1] (entry = (blk_id << K37_WMASK_BITS) | w_mask).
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
  auto has_blk = [&](int w_tgt, int x) -> bool {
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
const long q_base0 = (long)head * q_st1 + (long)row_off * q_st2;
const long hk_base = (long)hk_id * hk_st1;
const long hv_base = (long)hk_id * hv_st1;
#if QSA_TREE_BATCH_SOLO != 0
const long nk_base = (long)hk_id * nk_st1;
const long nv_base = (long)hk_id * nv_st1;
#else
const long nk_base = (long)hk_id * nk_st1 + (long)row_off * nk_st2;
const long nv_base = (long)hk_id * nv_st1 + (long)row_off * nv_st2;
#endif
const bool q_vec = (reinterpret_cast<ulong>(qb + q_base0) & 15ul) == 0 && q_st3 == 1 && (q_st2 & 7) == 0;
const bool hk_vec = (p0 > 0) && (reinterpret_cast<ulong>(hk_ptr + hk_base) & 15ul) == 0 && hk_st3 == 1 && (hk_st2 & 7) == 0;
const bool hv_vec = (p0 > 0) && (reinterpret_cast<ulong>(hv_ptr + hv_base) & 15ul) == 0 && hv_st3 == 1 && (hv_st2 & 7) == 0;
const bool nk_vec = (reinterpret_cast<ulong>(nkb + nk_base) & 15ul) == 0 && nk_st3 == 1 && (nk_st2 & 7) == 0;
const bool nv_vec = (reinterpret_cast<ulong>(nvb + nv_base) & 15ul) == 0 && nv_st3 == 1 && (nv_st2 & 7) == 0;

#if K37_FAST_MODE == 1
// Pre-load & pre-scale this thread's 8 Q elements per query once before the KV tile loop (0-ULP bit-exact, 0 extra SMEM).
float q_reg[K37_MAX_W][8];
#pragma clang loop unroll(full)
for (int w = 0; w < K37_MAX_W; ++w) {
  if (w < qL) {
    const long q_base_w = q_base0 + (long)w * q_st2;
    if (q_vec) {
      tnx_unpack8_f32(*((const device uint4*)(qb + q_base_w) + lane), q_reg[w]);
    } else {
      for (int d = 0; d < 8; ++d) q_reg[w][d] = float(qb[q_base_w + (long)(lane * 8 + d) * q_st3]);
    }
    #pragma clang loop unroll(full)
    for (int d = 0; d < 8; ++d) q_reg[w][d] *= scale_log2e;
  } else {
    #pragma clang loop unroll(full)
    for (int d = 0; d < 8; ++d) q_reg[w][d] = 0.0f;
  }
}
#elif K37_FAST_MODE == 2
// Pre-load packed raw Q (16 regs at MAX_W=4) once before the KV tile loop (0-ULP bit-exact, 0 extra SMEM).
uint4 q_raw[K37_MAX_W];
#pragma clang loop unroll(full)
for (int w = 0; w < K37_MAX_W; ++w) {
  if (w < qL) {
    const long q_base_w = q_base0 + (long)w * q_st2;
    if (q_vec) {
      q_raw[w] = *((const device uint4*)(qb + q_base_w) + lane);
    } else {
      T qe[8];
      for (int d = 0; d < 8; ++d) qe[d] = T(qb[q_base_w + (long)(lane * 8 + d) * q_st3]);
      q_raw[w] = tnx_pack8_elem(qe);
    }
  } else {
    q_raw[w] = uint4(0);
  }
}
#endif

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
      const long rb_k = hk_base + (long)pos_load * hk_st2;
      if (hk_vec) {
        sm.kv.k_tg[i][lane] = *((const device uint4*)(hk_ptr + rb_k) + lane);
      } else {
        T ke[8];
        for (int d = 0; d < 8; ++d) ke[d] = T(hk_ptr[rb_k + (long)(lane * 8 + d) * hk_st3]);
        sm.kv.k_tg[i][lane] = tnx_pack8_elem(ke);
      }
      const long rb_v = hv_base + (long)pos_load * hv_st2;
      if (hv_vec) {
        sm.kv.v_tg[i][lane] = *((const device uint4*)(hv_ptr + rb_v) + lane);
      } else {
        T ve[8];
        for (int d = 0; d < 8; ++d) ve[d] = T(hv_ptr[rb_v + (long)(lane * 8 + d) * hv_st3]);
        sm.kv.v_tg[i][lane] = tnx_pack8_elem(ve);
      }
    } else {
      const long rb_k = nk_base + (long)(pos_load - p0) * nk_st2;
      if (nk_vec) {
        sm.kv.k_tg[i][lane] = *((const device uint4*)(nkb + rb_k) + lane);
      } else {
        T ke[8];
        for (int d = 0; d < 8; ++d) ke[d] = T(nkb[rb_k + (long)(lane * 8 + d) * nk_st3]);
        sm.kv.k_tg[i][lane] = tnx_pack8_elem(ke);
      }
      const long rb_v = nv_base + (long)(pos_load - p0) * nv_st2;
      if (nv_vec) {
        sm.kv.v_tg[i][lane] = *((const device uint4*)(nvb + rb_v) + lane);
      } else {
        T ve[8];
        for (int d = 0; d < 8; ++d) ve[d] = T(nvb[rb_v + (long)(lane * 8 + d) * nv_st3]);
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

#if K37_FAST_MODE == 1
    float part[8];
    #pragma clang loop unroll(full)
    for (int k_i = 0; k_i < 8; ++k_i) {
      float kf[8];
      tnx_unpack8_f32(sm.kv.k_tg[k_i][lane], kf);
      float a0 = q_reg[w][0] * kf[0], a1 = q_reg[w][1] * kf[1];
      a0 = fma(q_reg[w][2], kf[2], a0); a1 = fma(q_reg[w][3], kf[3], a1);
      a0 = fma(q_reg[w][4], kf[4], a0); a1 = fma(q_reg[w][5], kf[5], a1);
      a0 = fma(q_reg[w][6], kf[6], a0); a1 = fma(q_reg[w][7], kf[7], a1);
      part[k_i] = a0 + a1;
    }
#else
    float qf[8];
#if K37_FAST_MODE == 2
    tnx_unpack8_f32(q_raw[w], qf);
#else
    const long q_base_w = q_base0 + (long)w * q_st2;
    if (q_vec) {
      tnx_unpack8_f32(*((const device uint4*)(qb + q_base_w) + lane), qf);
    } else {
      for (int d = 0; d < 8; ++d) qf[d] = float(qb[q_base_w + (long)(lane * 8 + d) * q_st3]);
    }
#endif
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
#endif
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
  const long pidx = ((long)head * (long)M_chunk + (long)s_glob) * (long)NS + (long)split;
  device float* pa = pacc + pidx * 256 + (long)lane * 8;
  *((device float4*)pa) = float4(acc[w][0], acc[w][1], acc[w][2], acc[w][3]);
  *((device float4*)(pa + 4)) = float4(acc[w][4], acc[w][5], acc[w][6], acc[w][7]);
  if (lane == 0u) {
    const bool empty = (l_acc[w] <= 0.0f);
    pml[pidx * 2] = empty ? -INFINITY : m_acc[w];
    pml[pidx * 2 + 1] = empty ? 0.0f : l_acc[w];
  }
}

#elif QSA_KERNEL == 38

// Batched QSA tail + accepted raw-key block pack across up to 24 lanes (26 inputs + 2 outputs = 28 Metal buffers <= 31).
// Inputs: raw_k_all [1, M_tot, D], meta [4 + 24*6] int32, tail0..tail23 (each [1, old_tail_len, D] bf16).
// Outputs: full_k_out [1, max(1, total_blk_rows), D], new_tails_out [k_cnt, RATIO - 1, D].
// Grid: (D, max(max_cat_len, RATIO - 1), k_cnt), TG: (D, 1, 1).
const int d = int(thread_position_in_threadgroup.x);
const int r = int(threadgroup_position_in_grid.y);
const int bi = int(threadgroup_position_in_grid.z);
if (d >= D) return;
const int total_blk_rows = meta[0];
const int k_cnt = meta[1];
if (bi >= k_cnt) return;
if (total_blk_rows == 0 && bi == 0 && r == 0) {
  full_k_out[d] = T(0);
}
const int mb = 4 + bi * 6;
const int qb = meta[mb + 0];
const int l_c = meta[mb + 1];
const int old_tail_len = meta[mb + 2];
const int n_new_rows = meta[mb + 3];
const int blk_row_off = meta[mb + 4];
const int new_tail_len = meta[mb + 5];
const int cat_len = old_tail_len + l_c;
const int tail_cap = RATIO - 1;
if (r < tail_cap && r >= new_tail_len) {
  new_tails_out[((size_t)bi * (size_t)tail_cap + (size_t)r) * (size_t)D + (size_t)d] = T(0);
}
if (r >= cat_len) return;
T val;
if (r < old_tail_len) {
  const device T* t_ptr = tail0;
  switch (bi) {
    case 0: t_ptr = tail0; break;
    case 1: t_ptr = tail1; break;
    case 2: t_ptr = tail2; break;
    case 3: t_ptr = tail3; break;
    case 4: t_ptr = tail4; break;
    case 5: t_ptr = tail5; break;
    case 6: t_ptr = tail6; break;
    case 7: t_ptr = tail7; break;
    case 8: t_ptr = tail8; break;
    case 9: t_ptr = tail9; break;
    case 10: t_ptr = tail10; break;
    case 11: t_ptr = tail11; break;
    case 12: t_ptr = tail12; break;
    case 13: t_ptr = tail13; break;
    case 14: t_ptr = tail14; break;
    case 15: t_ptr = tail15; break;
    case 16: t_ptr = tail16; break;
    case 17: t_ptr = tail17; break;
    case 18: t_ptr = tail18; break;
    case 19: t_ptr = tail19; break;
    case 20: t_ptr = tail20; break;
    case 21: t_ptr = tail21; break;
    case 22: t_ptr = tail22; break;
    default: t_ptr = tail23; break;
  }
  val = t_ptr[(size_t)r * (size_t)D + (size_t)d];
} else {
  val = raw_k_all[(size_t)(qb + (r - old_tail_len)) * (size_t)D + (size_t)d];
}
if (r < n_new_rows) {
  full_k_out[(size_t)(blk_row_off + r) * (size_t)D + (size_t)d] = val;
} else {
  const int tr = r - n_new_rows;
  if (tr < new_tail_len) {
    new_tails_out[((size_t)bi * (size_t)tail_cap + (size_t)tr) * (size_t)D + (size_t)d] = val;
  }
}

#elif QSA_KERNEL == 39

// Batched QSA raw-key ring shift-and-append for up to 24 slots (S=1..8, RING_ROWS, D=128, bf16).
// 25 inputs (k_new, r0..r23) + 1 output (out) = 26 Metal buffers <= 31.
// Grid: (256, 1, k_cnt), TG: (256, 1, 1).
const int bb = int(threadgroup_position_in_grid.z);
const int tid = int(thread_position_in_threadgroup.x);
constexpr int D4 = D / 4;
constexpr int TOTAL4 = RING_ROWS * D4;
const device vec<T, 4>* K4 = (const device vec<T, 4>*)k_new + (size_t)bb * (size_t)(S * D4);
const device T* r_src = r0;
switch (bb) {
  case 0: r_src = r0; break;
  case 1: r_src = r1; break;
  case 2: r_src = r2; break;
  case 3: r_src = r3; break;
  case 4: r_src = r4; break;
  case 5: r_src = r5; break;
  case 6: r_src = r6; break;
  case 7: r_src = r7; break;
  case 8: r_src = r8; break;
  case 9: r_src = r9; break;
  case 10: r_src = r10; break;
  case 11: r_src = r11; break;
  case 12: r_src = r12; break;
  case 13: r_src = r13; break;
  case 14: r_src = r14; break;
  case 15: r_src = r15; break;
  case 16: r_src = r16; break;
  case 17: r_src = r17; break;
  case 18: r_src = r18; break;
  case 19: r_src = r19; break;
  case 20: r_src = r20; break;
  case 21: r_src = r21; break;
  case 22: r_src = r22; break;
  default: r_src = r23; break;
}
const device vec<T, 4>* R4 = (const device vec<T, 4>*)r_src;
device vec<T, 4>* O4 = (device vec<T, 4>*)out + (size_t)bb * (size_t)TOTAL4;
for (int i = tid; i < TOTAL4; i += 256) {
  const int row = i / D4;
  const int col = i - row * D4;
  O4[i] = (row < RING_ROWS - S) ? R4[(row + S) * D4 + col] : K4[(row - (RING_ROWS - S)) * D4 + col];
}

#elif QSA_KERNEL == 40

// Single-launch pooled GroupKvPool sparse+dense (`KB==0`) QSA verify attention partials for ALL B <= 256 lanes.
// Reads ONE pooled KV tensor `kv_pool [cap, 2, hkv, kv_cap, 256]` bf16 via `slot_rows [B]` and `hist_lens [B]`.
// Inputs (10 + 2 outputs = 12 Metal buffers):
//   qb, nkb, nvb, blkb, ancb, kv_pool, slot_rows, hist_lens, metab, dep_in -> pacc, pml (tnx_qsa_small_s_merge layout).
//   K40_MULTIQ == 0: per-query TG (K34-equivalent, Grid: (NS * GQA * 32, hkv, M_tot), TG: (GQA * 32, 1, 1)).
//   K40_MULTIQ == 1: Multi-Q KV-sharing TG (K37-equivalent, Grid: (NS * GQA * 32, hkv, B), TG: (GQA * 32, 1, 1)).
#ifndef K40_MULTIQ
#define K40_MULTIQ 0
#endif
#ifndef K40_FAST_MODE
#define K40_FAST_MODE 0
#endif
#ifndef K40_ALLOW_W8
#define K40_ALLOW_W8 0
#endif

const int hk_id = int(threadgroup_position_in_grid.y);
const int split = int(threadgroup_position_in_grid.x);
const ushort lane = ushort(thread_index_in_simdgroup);
const int sgid = int(simdgroup_index_in_threadgroup);
const int tix = int(thread_index_in_threadgroup);
const int head = hk_id * GQA + sgid;

const int RATIO = metab[0];
const float scale_log2e = as_type<float>(metab[1]) * 1.44269504088896340736f;
const int M_tot = metab[2];
const long bl_s2 = long(metab[3]);
const int n_act = metab[4];
const int pool_cap = metab[5];
const int hkv_p = metab[6];
const int kv_cap = metab[7];
const int q_is_3d = metab[8];
const int nkv_is_3d = metab[9];
const int hq_p = metab[10];
const int NS = metal::max(metab[11], 1);
const int dep_tok = dep_in[0];

const long M_tot_l = long(M_tot);
const long q_st1 = (q_is_3d != 0) ? 256l : (M_tot_l * 256l);
const long q_st2 = (q_is_3d != 0) ? (long(hq_p) * 256l) : 256l;
const long nk_st1 = (nkv_is_3d != 0) ? 256l : (M_tot_l * 256l);
const long nk_st2 = (nkv_is_3d != 0) ? (long(hkv_p) * 256l) : 256l;
const long pool_st1 = long(kv_cap) * 256l;
const long pool_st_kv = long(hkv_p) * pool_st1;
const long pool_st0 = 2l * pool_st_kv;

#if K40_MULTIQ == 0

const int s_glob = int(threadgroup_position_in_grid.z);
if (s_glob < 0 || s_glob >= M_tot || n_act <= 0) return;

int lo_lane = 0;
int hi_lane = n_act;
while (lo_lane < hi_lane) {
  const int mid_lane = (lo_lane + hi_lane) >> 1;
  const int mb = 16 + mid_lane * 8;
  if (s_glob >= metab[mb + 0] + metab[mb + 1]) {
    lo_lane = mid_lane + 1;
  } else {
    hi_lane = mid_lane;
  }
}
int b_id = -1;
int s_loc = 0;
if (lo_lane < n_act) {
  const int mb = 16 + lo_lane * 8;
  const int r0_l = metab[mb + 0];
  const int wl_l = metab[mb + 1];
  if (s_glob >= r0_l && s_glob < r0_l + wl_l) {
    b_id = lo_lane;
    s_loc = s_glob - r0_l;
  }
}
if (b_id < 0) return;

const int m_off = 16 + b_id * 8;
const int row_off = metab[m_off + 0];
const int qL = metab[m_off + 1];
const int KB = metab[m_off + 2];
const int nb_blk_limit = metab[m_off + 3];
const int tree_mode = metab[m_off + 4];
const int nk_len = qL;

const int slot_row = slot_rows[b_id];
const bool slot_ok = (slot_row >= 0 && slot_row < pool_cap);
const int p0 = slot_ok ? metal::clamp(hist_lens[b_id], 0, kv_cap) : 0;

const long bl_off = (long)(row_off + s_loc) * bl_s2;
threadgroup int nsel_tg;
threadgroup int anc_pos[16];
threadgroup int n_anc_tg;
threadgroup uint4 k_tg[8][32];
threadgroup uint4 v_tg[8][32];
threadgroup uchar tok_ok_tg[8];

if (tix == 0) {
  int lo_b = 0;
  int hi_b = KB;
  while (lo_b < hi_b) {
    const int mid_b = (lo_b + hi_b) >> 1;
    if (blkb[bl_off + (long)mid_b] != 0x7fffffff) {
      lo_b = mid_b + 1;
    } else {
      hi_b = mid_b;
    }
  }
  nsel_tg = lo_b;
  if (tree_mode != 0) {
    const uint msk = ancb[row_off + s_loc];
    int na = 0;
    const int lim = metal::min(nk_len, 16);
    for (int u = 0; u < lim; ++u) {
      if ((msk >> u) & 1u) anc_pos[na++] = p0 + u;
    }
    n_anc_tg = na;
  }
}
threadgroup_barrier(mem_flags::mem_threadgroup);

const int nsel = nsel_tg;
const int sel_len = nsel * RATIO;

int n_anc = 0;
int hist_complete = 0;
int n_htail = 0;
int tail_start = 0;
int tok_end = 0;
int n_htail_eff = 0;
int n_anc_tail_off = 0;
int n_extra_node = 0;
int L = 0;

if (tree_mode != 0) {
  n_anc = n_anc_tg;
  if (KB == 0) {
    hist_complete = 0;
    tail_start = 0;
    n_htail = p0;
    n_extra_node = 0;
    n_anc_tail_off = 0;
    n_htail_eff = p0;
    L = p0 + n_anc;
  } else {
    hist_complete = (p0 > 0) ? (p0 / RATIO) : 0;
    tail_start = hist_complete * RATIO;
    n_htail = (p0 > tail_start) ? (p0 - tail_start) : 0;
    n_extra_node = (nb_blk_limit > 0) ? ((n_htail + n_anc) / RATIO) : 0;
    if (n_extra_node > 0) {
      n_anc_tail_off = n_extra_node * RATIO - n_htail;
      n_htail_eff = 0;
    } else {
      n_anc_tail_off = 0;
      n_htail_eff = n_htail;
    }
    const int n_anc_tail = (n_anc > n_anc_tail_off) ? (n_anc - n_anc_tail_off) : 0;
    L = sel_len + n_htail_eff + n_anc_tail;
  }
} else {
  const int p = p0 + s_loc;
  const int complete = (p + 1 > 0) ? ((p + 1) / RATIO) : 0;
  tail_start = (KB == 0) ? 0 : (complete * RATIO);
  tok_end = metal::min(p + 1, p0 + qL);
  const int ntail = (tok_end > tail_start) ? (tok_end - tail_start) : 0;
  L = (tok_end > 0) ? (sel_len + ntail) : 0;
}

const int j_lo = split * CH;
const int j_hi = metal::min(j_lo + CH, L);

const long q_base = (long)head * q_st1 + (long)(row_off + s_loc) * q_st2;
const long hk_base = slot_ok ? ((long)slot_row * pool_st0 + (long)hk_id * pool_st1) : 0l;
const long hv_base = slot_ok ? ((long)slot_row * pool_st0 + pool_st_kv + (long)hk_id * pool_st1) : 0l;
const long nk_base = (long)hk_id * nk_st1 + (long)row_off * nk_st2;
const bool q_vec = (reinterpret_cast<ulong>(qb + q_base) & 15ul) == 0ul;
const bool pool_vec = slot_ok && (p0 > 0) && ((reinterpret_cast<ulong>(kv_pool) & 15ul) == 0ul);
const bool nk_vec = (reinterpret_cast<ulong>(nkb + nk_base) & 15ul) == 0ul;
const bool nv_vec = (reinterpret_cast<ulong>(nvb + nk_base) & 15ul) == 0ul;

float qf[8];
if (q_vec) {
  tnx_unpack8_f32(*((const device uint4*)(qb + q_base) + lane), qf);
} else {
  for (int d = 0; d < 8; ++d) qf[d] = float(qb[q_base + (long)(lane * 8 + d)]);
}
#pragma clang loop unroll(full)
for (int d = 0; d < 8; ++d) qf[d] *= scale_log2e;

float m_acc = -3.0e38f;
float l_acc = 0.0f;
float acc[8];
#pragma clang loop unroll(full)
for (int d = 0; d < 8; ++d) acc[d] = 0.0f;

const int kL_tot = p0 + nk_len;

if (j_lo < j_hi) {
  for (int bi = 0; bi < CH / 8; ++bi) {
    const int jb = j_lo + bi * 8;
    if (jb >= j_hi) break;
    if (bi > 0) threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int i = sgid; i < 8; i += GQA) {
      const int vi = jb + i;
      int pos_raw = 0;
      bool ok_t = false;
      if (vi < j_hi) {
        if (tree_mode != 0) {
          if (vi < sel_len) {
            const int b_i = vi / RATIO;
            const int r_in_b = vi - b_i * RATIO;
            const int b_id_val = blkb[bl_off + (long)b_i];
            if (nb_blk_limit > 0 && b_id_val >= hist_complete) {
              if (b_id_val < hist_complete + n_extra_node) {
                const int slot = (b_id_val - hist_complete) * RATIO + r_in_b;
                if (slot < n_htail) {
                  pos_raw = tail_start + slot;
                  ok_t = (pos_raw >= 0 && pos_raw < p0);
                } else {
                  const int ai = slot - n_htail;
                  pos_raw = (ai < n_anc) ? anc_pos[ai] : 0;
                  ok_t = (ai < n_anc && pos_raw >= p0 && pos_raw < kL_tot);
                }
              } else {
                ok_t = false;
              }
            } else {
              pos_raw = b_id_val * RATIO + r_in_b;
              ok_t = (pos_raw >= 0 && pos_raw < p0);
            }
          } else if (vi < sel_len + n_htail_eff) {
            pos_raw = tail_start + (vi - sel_len);
            ok_t = (pos_raw >= 0 && pos_raw < p0);
          } else {
            const int ai = n_anc_tail_off + (vi - sel_len - n_htail_eff);
            pos_raw = (ai < n_anc) ? anc_pos[ai] : 0;
            ok_t = (ai < n_anc && pos_raw >= p0 && pos_raw < kL_tot);
          }
        } else {
          if (vi < sel_len) {
            const int b_i = vi / RATIO;
            pos_raw = blkb[bl_off + (long)b_i] * RATIO + (vi - b_i * RATIO);
          } else {
            pos_raw = tail_start + (vi - sel_len);
          }
          ok_t = (pos_raw >= 0 && pos_raw < tok_end);
        }
      }
      if (lane == 0u) tok_ok_tg[i] = ok_t ? 1u : 0u;
      if (ok_t) {
        const int pos = (kL_tot > 0) ? metal::clamp(pos_raw, 0, kL_tot - 1) : 0;
        if (pos < p0) {
          if (slot_ok && pos >= 0 && pos < kv_cap) {
            const long rb_k = hk_base + (long)pos * 256l;
            const long rb_v = hv_base + (long)pos * 256l;
            if (pool_vec) {
              k_tg[i][lane] = *((const device uint4*)(kv_pool + rb_k) + lane);
              v_tg[i][lane] = *((const device uint4*)(kv_pool + rb_v) + lane);
            } else {
              T ke[8], ve[8];
              for (int d = 0; d < 8; ++d) {
                ke[d] = T(kv_pool[rb_k + (long)(lane * 8 + d)]);
                ve[d] = T(kv_pool[rb_v + (long)(lane * 8 + d)]);
              }
              k_tg[i][lane] = tnx_pack8_elem(ke);
              v_tg[i][lane] = tnx_pack8_elem(ve);
            }
          } else {
            k_tg[i][lane] = uint4(0);
            v_tg[i][lane] = uint4(0);
          }
        } else {
          const long rb_n = nk_base + (long)(pos - p0) * nk_st2;
          if (nk_vec) {
            k_tg[i][lane] = *((const device uint4*)(nkb + rb_n) + lane);
          } else {
            T ke[8];
            for (int d = 0; d < 8; ++d) ke[d] = T(nkb[rb_n + (long)(lane * 8 + d)]);
            k_tg[i][lane] = tnx_pack8_elem(ke);
          }
          if (nv_vec) {
            v_tg[i][lane] = *((const device uint4*)(nvb + rb_n) + lane);
          } else {
            T ve[8];
            for (int d = 0; d < 8; ++d) ve[d] = T(nvb[rb_n + (long)(lane * 8 + d)]);
            v_tg[i][lane] = tnx_pack8_elem(ve);
          }
        }
      } else {
        k_tg[i][lane] = uint4(0);
        v_tg[i][lane] = uint4(0);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float part[8];
    #pragma clang loop unroll(full)
    for (int i = 0; i < 8; ++i) {
      float kf[8];
      tnx_unpack8_f32(k_tg[i][lane], kf);
      float a0 = qf[0] * kf[0], a1 = qf[1] * kf[1];
      a0 = fma(qf[2], kf[2], a0); a1 = fma(qf[3], kf[3], a1);
      a0 = fma(qf[4], kf[4], a0); a1 = fma(qf[5], kf[5], a1);
      a0 = fma(qf[6], kf[6], a0); a1 = fma(qf[7], kf[7], a1);
      part[i] = a0 + a1;
    }
    const float total = tnx_reduce8(part, lane);
    const bool lane_valid = (tok_ok_tg[lane >> 2] != 0u) && (jb + int(lane >> 2) < j_hi);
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
      tnx_unpack8_f32(v_tg[i][lane], vf);
      const float pi = simd_shuffle(p_wt, ushort(4 * i));
      #pragma clang loop unroll(full)
      for (int d = 0; d < 8; ++d) acc[d] = fma(pi, vf[d], acc[d]);
    }
  }
}

const long pidx = ((long)head * M_tot_l + (long)s_glob) * (long)NS + (long)split;
device float* pa = pacc + pidx * 256 + (long)lane * 8;
*((device float4*)pa) = float4(acc[0], acc[1], acc[2], acc[3]);
*((device float4*)(pa + 4)) = float4(acc[4], acc[5], acc[6], acc[7]);
if (lane == 0u) {
  const bool empty = (j_lo >= j_hi) || (l_acc <= 0.0f);
  pml[pidx * 2] = empty ? -INFINITY : m_acc;
  pml[pidx * 2 + 1] = empty ? 0.0f : l_acc;
}
if (tix == 0x7fffffff && dep_tok != 0) pml[0] = float(dep_tok);

#else // K40_MULTIQ != 0

static_assert(GQA == 8, "QSA_KERNEL 40 Multi-Q requires GQA == 8");
#if (K40_FAST_MODE != 0) || (K40_ALLOW_W8 != 0)
static_assert(MAX_W >= 2 && MAX_W <= 8, "QSA_KERNEL 40 MAX_W out of range");
constexpr int K40_MAX_W = MAX_W;
#else
constexpr int K40_MAX_W = 5;
#endif
constexpr uint K40_WMASK_BITS = (K40_MAX_W <= 5) ? 5u : 8u;
constexpr uint K40_WMASK_MASK = (1u << K40_WMASK_BITS) - 1u;
constexpr int K40_MAX_KB = 512;
constexpr int K40_SLICE_CAP = 640;

const int b_id = int(threadgroup_position_in_grid.z);
if (b_id < 0 || b_id >= n_act) return;

const int m_off = 16 + b_id * 8;
const int row_off = metab[m_off + 0];
const int qL = metab[m_off + 1];
const int KB = metab[m_off + 2];
const int nb_blk_limit = metab[m_off + 3];
const int tree_mode = metab[m_off + 4];
const int nk_len = qL;
if (qL < 1 || qL > K40_MAX_W) return;

const int slot_row = slot_rows[b_id];
const bool slot_ok = (slot_row >= 0 && slot_row < pool_cap);
const int p0 = slot_ok ? metal::clamp(hist_lens[b_id], 0, kv_cap) : 0;

struct K40Smem {
  union {
    int b_sm[K40_MAX_W][K40_MAX_KB];
    struct {
      uint4 k_tg[8][32];
      uint4 v_tg[8][32];
    } kv;
  };
  uint slice_uni[K40_SLICE_CAP];
  int sg_tot[K40_MAX_W][8];
  uint diff_sg[8];
  int nsel_h[K40_MAX_W];
  int nsel_tot[K40_MAX_W];
  int anc_pos[K40_MAX_W][16];
  int n_anc[K40_MAX_W];
  uchar part2_mask[16];
  uchar tok_wmask[8];
};
static_assert(sizeof(K40Smem) <= ((K40_MAX_W <= 6) ? 16384u : 24576u), "K40Smem budget exceeded");
threadgroup uint4 k40_sm_raw[(sizeof(K40Smem) + 15u) / 16u];
threadgroup auto& sm = *(threadgroup K40Smem*)k40_sm_raw;

const int hist_complete = (p0 > 0) ? (p0 / RATIO) : 0;
const int tail_start_h = hist_complete * RATIO;
const int n_htail = (p0 > tail_start_h) ? (p0 - tail_start_h) : 0;
const int kL_tot = p0 + nk_len;

if (tix < qL) {
  const int w = tix;
  if (KB == 0) {
    sm.nsel_tot[w] = 0;
    sm.nsel_h[w] = hist_complete;
  } else {
    const long bl_off_w = (long)(row_off + w) * bl_s2;
    int lo_b = 0;
    int hi_b = KB;
    while (lo_b < hi_b) {
      const int mid_b = (lo_b + hi_b) >> 1;
      if (blkb[bl_off_w + (long)mid_b] != 0x7fffffff) {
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
      if (blkb[bl_off_w + (long)mid_h] < hist_complete) {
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
  const long bl_off0 = (long)row_off * bl_s2;
  int v0_0 = 0;
  int v0_1 = 0;
  if (tix < n0 && tix < K40_MAX_KB) {
    v0_0 = blkb[bl_off0 + (long)tix];
    sm.b_sm[0][tix] = v0_0;
  }
  if (tix + 256 < n0 && tix + 256 < K40_MAX_KB) {
    v0_1 = blkb[bl_off0 + (long)(tix + 256)];
    sm.b_sm[0][tix + 256] = v0_1;
  }
  for (int w = 1; w < qL; ++w) {
    const int nw = sm.nsel_h[w];
    const long bl_off_w = (long)(row_off + w) * bl_s2;
    if (tix < nw && tix < K40_MAX_KB) {
      const int vw = blkb[bl_off_w + (long)tix];
      sm.b_sm[w][tix] = vw;
      if (lens_eq && vw != v0_0) any_diff = 1u;
    }
    if (tix + 256 < nw && tix + 256 < K40_MAX_KB) {
      const int vw = blkb[bl_off_w + (long)(tix + 256)];
      sm.b_sm[w][tix + 256] = vw;
      if (lens_eq && vw != v0_1) any_diff = 1u;
    }
  }
  const uint sg_diff = simd_any(any_diff != 0u) ? 1u : 0u;
  if (lane == 0u) sm.diff_sg[sgid] = sg_diff;

  if (split == NS - 1 && tix == 0) {
    for (int w = 0; w < qL; ++w) {
      const long bl_off_w = (long)(row_off + w) * bl_s2;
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
            const int b_id_val = blkb[bl_off_w + (long)b_i];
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
            pos_raw = blkb[bl_off_w + (long)b_i] * RATIO + (vi - b_i * RATIO);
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

int n_u = 0;
if (KB == 0) {
  const int U = hist_complete;
  const int u_lo = (U * split) / NS;
  const int u_hi = (U * (split + 1)) / NS;
  n_u = metal::min(u_hi - u_lo, K40_SLICE_CAP);
  const uint full_mask = (1u << qL) - 1u;
  for (int u = tix; u < n_u; u += 256) {
    sm.slice_uni[u] = (uint(u_lo + u) << K40_WMASK_BITS) | full_mask;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
} else if (tot_diff == 0u) {
  const int U = metal::min(n0, K40_MAX_KB);
  const int u_lo = (U * split) / NS;
  const int u_hi = (U * (split + 1)) / NS;
  n_u = metal::min(u_hi - u_lo, K40_SLICE_CAP);
  const uint full_mask = (1u << qL) - 1u;
  for (int u = tix; u < n_u; u += 256) {
    const int bx = sm.b_sm[0][u_lo + u];
    sm.slice_uni[u] = (bx >= 0) ? ((uint(bx) << K40_WMASK_BITS) | full_mask) : 0u;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
} else {
  auto has_blk = [&](int w_tgt, int x) -> bool {
    int lo = 0;
    int hi = metal::min(sm.nsel_h[w_tgt], K40_MAX_KB);
    while (lo < hi) {
      const int mid = (lo + hi) >> 1;
      const int mv = sm.b_sm[w_tgt][mid];
      if (mv < x) lo = mid + 1;
      else hi = mid;
    }
    return (lo < metal::min(sm.nsel_h[w_tgt], K40_MAX_KB)) && (sm.b_sm[w_tgt][lo] == x);
  };

  uint my_pack[K40_MAX_W][2];
  int my_sg_off[K40_MAX_W];
  #pragma clang loop unroll(full)
  for (int w = 0; w < K40_MAX_W; ++w) {
    my_pack[w][0] = 0u;
    my_pack[w][1] = 0u;
    int cnt = 0;
    if (w < qL) {
      const int nw = metal::min(sm.nsel_h[w], K40_MAX_KB);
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
              my_pack[w][k] = (uint(x) << K40_WMASK_BITS) | msk;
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

  int sg_base[K40_MAX_W];
  int run_u = 0;
  #pragma clang loop unroll(full)
  for (int w = 0; w < K40_MAX_W; ++w) {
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
  n_u = metal::min(u_hi - u_lo, K40_SLICE_CAP);
  #pragma clang loop unroll(full)
  for (int w = 0; w < K40_MAX_W; ++w) {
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

const long q_base0 = (long)head * q_st1 + (long)row_off * q_st2;
const long hk_base = slot_ok ? ((long)slot_row * pool_st0 + (long)hk_id * pool_st1) : 0l;
const long hv_base = slot_ok ? ((long)slot_row * pool_st0 + pool_st_kv + (long)hk_id * pool_st1) : 0l;
const long nk_base = (long)hk_id * nk_st1 + (long)row_off * nk_st2;
const bool q_vec = (reinterpret_cast<ulong>(qb + q_base0) & 15ul) == 0ul;
const bool pool_vec = slot_ok && (p0 > 0) && ((reinterpret_cast<ulong>(kv_pool) & 15ul) == 0ul);
const bool nk_vec = (reinterpret_cast<ulong>(nkb + nk_base) & 15ul) == 0ul;
const bool nv_vec = (reinterpret_cast<ulong>(nvb + nk_base) & 15ul) == 0ul;

#if K40_FAST_MODE == 1
float q_reg[K40_MAX_W][8];
#pragma clang loop unroll(full)
for (int w = 0; w < K40_MAX_W; ++w) {
  if (w < qL) {
    const long q_base_w = q_base0 + (long)w * q_st2;
    if (q_vec) {
      tnx_unpack8_f32(*((const device uint4*)(qb + q_base_w) + lane), q_reg[w]);
    } else {
      for (int d = 0; d < 8; ++d) q_reg[w][d] = float(qb[q_base_w + (long)(lane * 8 + d)]);
    }
    #pragma clang loop unroll(full)
    for (int d = 0; d < 8; ++d) q_reg[w][d] *= scale_log2e;
  } else {
    #pragma clang loop unroll(full)
    for (int d = 0; d < 8; ++d) q_reg[w][d] = 0.0f;
  }
}
#elif K40_FAST_MODE == 2
uint4 q_raw[K40_MAX_W];
#pragma clang loop unroll(full)
for (int w = 0; w < K40_MAX_W; ++w) {
  if (w < qL) {
    const long q_base_w = q_base0 + (long)w * q_st2;
    if (q_vec) {
      q_raw[w] = *((const device uint4*)(qb + q_base_w) + lane);
    } else {
      T qe[8];
      for (int d = 0; d < 8; ++d) qe[d] = T(qb[q_base_w + (long)(lane * 8 + d)]);
      q_raw[w] = tnx_pack8_elem(qe);
    }
  } else {
    q_raw[w] = uint4(0);
  }
}
#endif

float m_acc[K40_MAX_W];
float l_acc[K40_MAX_W];
float acc[K40_MAX_W][8];
#pragma clang loop unroll(full)
for (int w = 0; w < K40_MAX_W; ++w) {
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
      wm = uchar(entry & K40_WMASK_MASK);
      if (wm != 0u) {
        pos_load = int(entry >> K40_WMASK_BITS) * RATIO + r_in_b;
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
      if (slot_ok && pos_load >= 0 && pos_load < kv_cap) {
        const long rb_k = hk_base + (long)pos_load * 256l;
        const long rb_v = hv_base + (long)pos_load * 256l;
        if (pool_vec) {
          sm.kv.k_tg[i][lane] = *((const device uint4*)(kv_pool + rb_k) + lane);
          sm.kv.v_tg[i][lane] = *((const device uint4*)(kv_pool + rb_v) + lane);
        } else {
          T ke[8], ve[8];
          for (int d = 0; d < 8; ++d) {
            ke[d] = T(kv_pool[rb_k + (long)(lane * 8 + d)]);
            ve[d] = T(kv_pool[rb_v + (long)(lane * 8 + d)]);
          }
          sm.kv.k_tg[i][lane] = tnx_pack8_elem(ke);
          sm.kv.v_tg[i][lane] = tnx_pack8_elem(ve);
        }
      } else {
        sm.kv.k_tg[i][lane] = uint4(0);
        sm.kv.v_tg[i][lane] = uint4(0);
      }
    } else {
      const long rb_n = nk_base + (long)(pos_load - p0) * nk_st2;
      if (nk_vec) {
        sm.kv.k_tg[i][lane] = *((const device uint4*)(nkb + rb_n) + lane);
      } else {
        T ke[8];
        for (int d = 0; d < 8; ++d) ke[d] = T(nkb[rb_n + (long)(lane * 8 + d)]);
        sm.kv.k_tg[i][lane] = tnx_pack8_elem(ke);
      }
      if (nv_vec) {
        sm.kv.v_tg[i][lane] = *((const device uint4*)(nvb + rb_n) + lane);
      } else {
        T ve[8];
        for (int d = 0; d < 8; ++d) ve[d] = T(nvb[rb_n + (long)(lane * 8 + d)]);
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
  for (int w = 0; w < K40_MAX_W; ++w) {
    if (w >= qL) break;
    if (((tile_any_w >> w) & 1u) == 0u) continue;

#if K40_FAST_MODE == 1
    float part[8];
    #pragma clang loop unroll(full)
    for (int k_i = 0; k_i < 8; ++k_i) {
      float kf[8];
      tnx_unpack8_f32(sm.kv.k_tg[k_i][lane], kf);
      float a0 = q_reg[w][0] * kf[0], a1 = q_reg[w][1] * kf[1];
      a0 = fma(q_reg[w][2], kf[2], a0); a1 = fma(q_reg[w][3], kf[3], a1);
      a0 = fma(q_reg[w][4], kf[4], a0); a1 = fma(q_reg[w][5], kf[5], a1);
      a0 = fma(q_reg[w][6], kf[6], a0); a1 = fma(q_reg[w][7], kf[7], a1);
      part[k_i] = a0 + a1;
    }
#else
    float qf[8];
#if K40_FAST_MODE == 2
    tnx_unpack8_f32(q_raw[w], qf);
#else
    const long q_base_w = q_base0 + (long)w * q_st2;
    if (q_vec) {
      tnx_unpack8_f32(*((const device uint4*)(qb + q_base_w) + lane), qf);
    } else {
      for (int d = 0; d < 8; ++d) qf[d] = float(qb[q_base_w + (long)(lane * 8 + d)]);
    }
#endif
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
#endif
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

#pragma clang loop unroll(full)
for (int w = 0; w < K40_MAX_W; ++w) {
  if (w >= qL) break;
  const int s_glob = row_off + w;
  if (s_glob >= M_tot) break;
  const long pidx = ((long)head * M_tot_l + (long)s_glob) * (long)NS + (long)split;
  device float* pa = pacc + pidx * 256 + (long)lane * 8;
  *((device float4*)pa) = float4(acc[w][0], acc[w][1], acc[w][2], acc[w][3]);
  *((device float4*)(pa + 4)) = float4(acc[w][4], acc[w][5], acc[w][6], acc[w][7]);
  if (lane == 0u) {
    const bool empty = (l_acc[w] <= 0.0f);
    pml[pidx * 2] = empty ? -INFINITY : m_acc[w];
    pml[pidx * 2 + 1] = empty ? 0.0f : l_acc[w];
  }
}
if (tix == 0x7fffffff && dep_tok != 0) pml[0] = float(dep_tok);

#endif // K40_MULTIQ

#elif QSA_KERNEL == 41

#ifndef PATH_PACK
#define PATH_PACK 0
#endif

// Single-launch batched in-place KV pool append for ALL B <= 256 lanes with DEP sync token output.
// Mutates `kv_pool [cap, 2, hkv, kv_cap, 256]` bf16 directly from `k_acc`/`v_acc` (`[1, hkv, M_src, 256]` or `[M_src, hkv, 256]`).
// Grid: (32 * max(max_acc_len, 1), 2 * hkv, B), TG: (32, 1, 1).
const int t = int(threadgroup_position_in_grid.x);
const int kv_h = int(threadgroup_position_in_grid.y);
const int b = int(threadgroup_position_in_grid.z);
const uint lane = thread_index_in_simdgroup;

const int B = params[0];
const int pool_cap = params[1];
const int hkv = params[2];
const int kv_cap = params[3];
const int M_src = params[4];
const int max_acc_len = params[5];
const int is_3d_kv = params[6];

if (t == 0 && kv_h == 0 && b == 0 && lane == 0u) {
  dep_out[0] = dep_in[0] + 1;
}
if (b >= B || t >= max_acc_len || kv_h >= 2 * hkv) return;

#if PATH_PACK
const int pack = acc_lens[b];
const int acc_len = metal::min(int(uint(pack) & 7u), 4);
if (t >= acc_len) return;

const int slot_row = slot_rows[b];
const int dst_pos = dst_offsets[b] + t;
const int node_t = int((uint(pack) >> (4u + 2u * uint(t))) & 3u);
const int src_row = acc_src_offsets[b] + node_t;
#else
const int acc_len = acc_lens[b];
if (t >= acc_len) return;

const int slot_row = slot_rows[b];
const int dst_pos = dst_offsets[b] + t;
const int src_row = acc_src_offsets[b] + t;
#endif
if (slot_row < 0 || slot_row >= pool_cap) return;
if (dst_pos < 0 || dst_pos >= kv_cap) return;
if (src_row < 0 || src_row >= M_src) return;

const int is_v = (kv_h >= hkv) ? 1 : 0;
const int hk = is_v ? (kv_h - hkv) : kv_h;
const device T* src_base = (is_v != 0) ? v_acc : k_acc;
const long src_off = (is_3d_kv != 0)
    ? ((long)src_row * (long)hkv + (long)hk) * 256l
    : ((long)hk * (long)M_src + (long)src_row) * 256l;
const long dst_off = ((((long)slot_row * 2l + (long)is_v) * (long)hkv + (long)hk) * (long)kv_cap + (long)dst_pos) * 256l;

const device T* src_ptr = src_base + src_off;
device T* dst_ptr = (device T*)kv_pool + dst_off;
if (((reinterpret_cast<ulong>(src_ptr) | reinterpret_cast<ulong>(dst_ptr)) & 15ul) == 0ul) {
  ((device uint4*)dst_ptr)[lane] = ((const device uint4*)src_ptr)[lane];
} else {
  #pragma clang loop unroll(full)
  for (int d = 0; d < 8; ++d) {
    dst_ptr[lane * 8u + uint(d)] = src_ptr[lane * 8u + uint(d)];
  }
}

#elif QSA_KERNEL == 42

#ifndef PATH_PACK
#define PATH_PACK 0
#endif

// Single-launch batched in-place QSA raw_tail [cap, 3, 128] + pooled_k [cap, max_nb, 128] commit (ratio=4, D=128)
// for ALL B <= 256 lanes with DEP sync token output. Exact 0-ULP match with QSA_KERNEL == 36.
// Grid: (32, B, 1), TG: (32, 1, 1) (1 simdgroup per lane; loads old_tail[0..2] into registers before overwriting).
const int b = int(threadgroup_position_in_grid.y);
const uint lane = thread_index_in_simdgroup;

const int B = params[0];
const int pool_cap = params[1];
const int max_nb = params[2];
const int M_tot = params[3];
const int rope_dims = params[4];
const float rope_theta = as_type<float>(params[5]);
const float eps = as_type<float>(params[6]);

if (b == 0 && lane == 0u) {
  dep_out[0] = dep_in[0] + 1;
}
if (b >= B) return;

const int slot_row = slot_rows[b];
#if PATH_PACK
const int pack = acc_lens[b];
const int acc_len = metal::min(int(uint(pack) & 7u), 4);
#else
const int acc_len = acc_lens[b];
#endif
const int src_off = acc_src_offsets[b];
const int old_tail_len = old_tail_lens[b];
const int dst_blk0 = dst_blk_offsets[b];
if (slot_row < 0 || slot_row >= pool_cap) return;
if (acc_len <= 0 || old_tail_len < 0 || old_tail_len >= 4) return;
#if PATH_PACK
if (src_off < 0) return;
for (int j_chk = 0; j_chk < acc_len; ++j_chk) {
  const int node_chk = int((uint(pack) >> (4u + 2u * uint(j_chk))) & 3u);
  if (src_off + node_chk >= M_tot) return;
}
#else
if (src_off < 0 || src_off + acc_len > M_tot) return;
#endif

device bfloat* tail_slot = (device bfloat*)raw_tail_pool + (size_t)slot_row * 3ul * 128ul;
device bfloat* pool_slot = (device bfloat*)pooled_k_pool + (size_t)slot_row * (size_t)max_nb * 128ul;

// Snapshot old_tail[0..old_tail_len-1] into registers before any in-place write to raw_tail_pool.
bfloat ot0[3], ot1[3], ot2[3], ot3[3];
#pragma clang loop unroll(full)
for (int tr = 0; tr < 3; ++tr) {
  if (tr < old_tail_len) {
    const device bfloat* tp = tail_slot + (size_t)tr * 128ul;
    ot0[tr] = tp[lane];
    ot1[tr] = tp[lane + 32u];
    ot2[tr] = tp[lane + 64u];
    ot3[tr] = tp[lane + 96u];
  } else {
    ot0[tr] = bfloat(0);
    ot1[tr] = bfloat(0);
    ot2[tr] = bfloat(0);
    ot3[tr] = bfloat(0);
  }
}

const int cat_len = old_tail_len + acc_len;
const int n_new_blks = cat_len >> 2;
const int new_tail_len = cat_len & 3;
const float kn0 = float(knorm[lane]);
const float kn1 = float(knorm[lane + 32u]);
const float kn2 = float(knorm[lane + 64u]);
const float kn3 = float(knorm[lane + 96u]);
const float inv_freq = (rope_dims == 64)
    ? metal::precise::exp2((-float(2u * lane) / 64.0f) * metal::precise::log2(rope_theta))
    : 0.0f;

for (int blk_i = 0; blk_i < n_new_blks; ++blk_i) {
  const int dst_blk = dst_blk0 + blk_i;
  if (dst_blk < 0 || dst_blk >= max_nb) continue;
  float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
  #pragma clang loop unroll(full)
  for (int j = 0; j < 4; ++j) {
    const int r = blk_i * 4 + j;
    if (r < old_tail_len) {
      acc0 += float(ot0[r]);
      acc1 += float(ot1[r]);
      acc2 += float(ot2[r]);
      acc3 += float(ot3[r]);
    } else {
#if PATH_PACK
      const int node_p = int((uint(pack) >> (4u + 2u * uint(r - old_tail_len))) & 3u);
      const device bfloat* rp = raw_k_all + (size_t)(src_off + node_p) * 128ul;
#else
      const device bfloat* rp = raw_k_all + (size_t)(src_off + (r - old_tail_len)) * 128ul;
#endif
      acc0 += float(rp[lane]);
      acc1 += float(rp[lane + 32u]);
      acc2 += float(rp[lane + 64u]);
      acc3 += float(rp[lane + 96u]);
    }
  }
  float v0 = float(bfloat(acc0 * 0.25f));
  float v1 = float(bfloat(acc1 * 0.25f));
  float v2 = float(bfloat(acc2 * 0.25f));
  float v3 = float(bfloat(acc3 * 0.25f));

  const float ss = simd_sum(v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3);
  const float inv_rms = metal::precise::rsqrt(ss * (1.0f / 128.0f) + eps);
  v0 = float(bfloat((v0 * inv_rms) * kn0));
  v1 = float(bfloat((v1 * inv_rms) * kn1));
  v2 = float(bfloat((v2 * inv_rms) * kn2));
  v3 = float(bfloat((v3 * inv_rms) * kn3));

  if (rope_dims == 64) {
    const float pos = float(dst_blk) * 4.0f;
    const float ang = pos * inv_freq;
    const float cs = metal::precise::cos(ang);
    const float sn = metal::precise::sin(ang);
    const float r0 = v0 * cs - v1 * sn;
    const float r1 = v0 * sn + v1 * cs;
    v0 = r0;
    v1 = r1;
  }

  device bfloat* out_p = pool_slot + (size_t)dst_blk * 128ul;
  out_p[lane] = bfloat(v0);
  out_p[lane + 32u] = bfloat(v1);
  out_p[lane + 64u] = bfloat(v2);
  out_p[lane + 96u] = bfloat(v3);
}

const int tail_src_base = n_new_blks * 4;
#pragma clang loop unroll(full)
for (int tr = 0; tr < 3; ++tr) {
  device bfloat* tp = tail_slot + (size_t)tr * 128ul;
  if (tr < new_tail_len) {
    const int r = tail_src_base + tr;
    if (r < old_tail_len) {
      tp[lane] = ot0[r];
      tp[lane + 32u] = ot1[r];
      tp[lane + 64u] = ot2[r];
      tp[lane + 96u] = ot3[r];
    } else {
#if PATH_PACK
      const int node_p = int((uint(pack) >> (4u + 2u * uint(r - old_tail_len))) & 3u);
      const device bfloat* rp = raw_k_all + (size_t)(src_off + node_p) * 128ul;
#else
      const device bfloat* rp = raw_k_all + (size_t)(src_off + (r - old_tail_len)) * 128ul;
#endif
      tp[lane] = rp[lane];
      tp[lane + 32u] = rp[lane + 32u];
      tp[lane + 64u] = rp[lane + 64u];
      tp[lane + 96u] = rp[lane + 96u];
    }
  } else {
    tp[lane] = bfloat(0);
    tp[lane + 32u] = bfloat(0);
    tp[lane + 64u] = bfloat(0);
    tp[lane + 96u] = bfloat(0);
  }
}

#elif QSA_KERNEL == 43

// Single-launch pooled GroupKvPool QSA decode block score + on-the-fly extra-block pooling for ALL B <= 256 lanes.
// Reads pooled_k_pool [pool_cap, nb_cap, 128] bf16 and raw_tail_pool [pool_cap, tail_cap, 128] bf16 via slot_rows [B],
// with dep_in [1] int32 sync token ordering reads strictly after in-place QSA_KERNEL == 42 commits.
// Exact 0-ULP match with QSA_KERNEL == 35 (`qsaScoreDecodeWithExtraBatch`).
// Inputs (10 + 1 output = 11 Metal buffers):
//   q_bat ([1, 4, M_TOT, 128] or [M_TOT, 4, 128] bf16), kraw_bat ([1, M_TOT, 128] or [M_TOT, 128] bf16),
//   pooled_k_pool, raw_tail_pool, knorm_b, gids_b, vflags_b, slot_rows, meta_b, dep_in -> out_bat [B, W_MAX, NB_MAX] f32.
// Grid: ((n_hist_tgs_max + n_extra_max) * 256, 1, B), TG: (256, 1, 1).
static_assert(ROWS >= 1 && ROWS <= 16, "ROWS must be 1..16");
const uint b = threadgroup_position_in_grid.z;
const int dep_tok = dep_in[0];
if (thread_position_in_threadgroup.x == 0x7fffffffu && dep_tok != 0) out_bat[0] = float(dep_tok);
const int M_TOT = meta_b[0];
const int n_lanes = meta_b[1];
if (b >= uint(n_lanes)) return;
const int W_MAX = meta_b[2];
const int NB_MAX = meta_b[3];
const int ratio = meta_b[4];
const int rope_dims = meta_b[5];
const uint n_hist_tgs_max = uint(meta_b[6]);
const float rope_theta = as_type<float>(meta_b[7]);
const float eps = as_type<float>(meta_b[8]);
const int pool_cap = meta_b[9];
const int nb_cap = meta_b[10];
const int tail_cap = meta_b[11];
const int q_is_3d = meta_b[12];

const int m_base = 16 + int(b) * 8;
const int row_off_b = meta_b[m_base + 0];
const int n_q_b = meta_b[m_base + 1];
const int nb_hist_b = meta_b[m_base + 2];
const int n_extra_b = meta_b[m_base + 3];
const int n_htail_b = meta_b[m_base + 4];
const int abs_blk0_b = meta_b[m_base + 5];
const int gids_off_b = meta_b[m_base + 6];
const int vflags_off_b = meta_b[m_base + 7];
if (n_q_b <= 0) return;

const int slot_row = slot_rows[b];
if (slot_row < 0 || slot_row >= pool_cap) return;

const uint n_hist_tgs_b = (nb_hist_b > 0) ? ((uint(nb_hist_b) + 15u) / 16u) : 0u;
const uint sgid = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const uint tg_x = threadgroup_position_in_grid.x;

if (tg_x < n_hist_tgs_max) {
  if (tg_x >= n_hist_tgs_b) return;
  const uint half_sg = lane >> 4;
  const uint lk = lane & 15u;
  const uint blk = tg_x * 16u + sgid * 2u + half_sg;
  if (blk >= uint(nb_hist_b)) return;

  const device bfloat* pool_b = pooled_k_pool + (ulong)slot_row * (ulong)nb_cap * 128ul;

  float pk[8];
  const device bfloat* p_ptr = pool_b + (ulong)blk * 128ul + (ulong)(lk * 8u);
  if ((reinterpret_cast<ulong>(p_ptr) & 15ul) == 0ul) {
    tnx_unpack8_f32(*(const device uint4*)p_ptr, pk);
  } else {
    #pragma clang loop unroll(full)
    for (int d = 0; d < 8; ++d) pk[d] = float(p_ptr[d]);
  }

  for (int r = 0; r < ROWS; ++r) {
    if (r >= n_q_b) break;
    float sum_r = 0.0f;
    #pragma clang loop unroll(full)
    for (int h = 0; h < 4; ++h) {
      const ulong q_row_off = (q_is_3d != 0)
          ? ((ulong)(row_off_b + r) * 4ul + (ulong)h) * 128ul
          : ((ulong)h * (ulong)M_TOT + (ulong)(row_off_b + r)) * 128ul;
      const device bfloat* q_ptr = q_bat + q_row_off + (ulong)lk * 8ul;
      float qf[8];
      if ((reinterpret_cast<ulong>(q_ptr) & 15ul) == 0ul) {
        tnx_unpack8_f32(*(const device uint4*)q_ptr, qf);
      } else {
        #pragma clang loop unroll(full)
        for (int d = 0; d < 8; ++d) qf[d] = float(q_ptr[d]);
      }
      float d0 = qf[0] * pk[0], d1 = qf[1] * pk[1];
      d0 = metal::fma(qf[2], pk[2], d0); d1 = metal::fma(qf[3], pk[3], d1);
      d0 = metal::fma(qf[4], pk[4], d0); d1 = metal::fma(qf[5], pk[5], d1);
      d0 = metal::fma(qf[6], pk[6], d0); d1 = metal::fma(qf[7], pk[7], d1);
      float d = d0 + d1;
      d += simd_shuffle_xor(d, ushort(1));
      d += simd_shuffle_xor(d, ushort(2));
      d += simd_shuffle_xor(d, ushort(4));
      d += simd_shuffle_xor(d, ushort(8));
      sum_r += metal::max(d, 0.0f);
    }
    if (lk == 0u) out_bat[((ulong)b * (ulong)W_MAX + (ulong)r) * (ulong)NB_MAX + (ulong)blk] = sum_r;
  }
} else {
  const int b_idx = int(tg_x - n_hist_tgs_max);
  if (b_idx >= n_extra_b) return;
  const device bfloat* tail_slot = raw_tail_pool + (size_t)slot_row * (size_t)tail_cap * 128ul;
  for (int r = int(sgid); r < n_q_b; r += 8) {
    const int vis_idx = b_idx * n_q_b + r;
    const ulong out_idx = ((ulong)b * (ulong)W_MAX + (ulong)r) * (ulong)NB_MAX + (ulong)(nb_hist_b + b_idx);
    if (vflags_b[vflags_off_b + vis_idx] == 0) {
      if (lane == 0u) out_bat[out_idx] = -INFINITY;
      continue;
    }

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    float acc2 = 0.0f;
    float acc3 = 0.0f;
    const int g_base = gids_off_b + vis_idx * ratio;
    for (int j = 0; j < ratio; ++j) {
      const int rid = gids_b[g_base + j];
      const device bfloat* src = (rid < n_htail_b)
          ? (tail_slot + size_t(rid) * 128u)
          : (kraw_bat + (size_t(row_off_b) + size_t(rid - n_htail_b)) * 128u);
      acc0 += float(src[lane]);
      acc1 += float(src[lane + 32u]);
      acc2 += float(src[lane + 64u]);
      acc3 += float(src[lane + 96u]);
    }

    const float inv_r = 1.0f / float(ratio);
    float v0 = float(bfloat(acc0 * inv_r));
    float v1 = float(bfloat(acc1 * inv_r));
    float v2 = float(bfloat(acc2 * inv_r));
    float v3 = float(bfloat(acc3 * inv_r));

    const float ss = simd_sum(v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3);
    const float inv_rms = metal::rsqrt(ss * (1.0f / 128.0f) + eps);
    v0 = float(bfloat((v0 * inv_rms) * float(knorm_b[lane])));
    v1 = float(bfloat((v1 * inv_rms) * float(knorm_b[lane + 32u])));
    v2 = float(bfloat((v2 * inv_rms) * float(knorm_b[lane + 64u])));
    v3 = float(bfloat((v3 * inv_rms) * float(knorm_b[lane + 96u])));

    if (rope_dims == 64) {
      const float pos = float(abs_blk0_b + b_idx * ratio);
      const float inv_freq = metal::pow(rope_theta, -float(2u * lane) / 64.0f);
      const float ang = pos * inv_freq;
      const float cs = metal::cos(ang);
      const float sn = metal::sin(ang);
      const float r0 = v0 * cs - v1 * sn;
      const float r1 = v0 * sn + v1 * cs;
      v0 = r0;
      v1 = r1;
    }

    float total = 0.0f;
    #pragma clang loop unroll(full)
    for (int h = 0; h < 4; ++h) {
      const size_t q_off = (q_is_3d != 0)
          ? (size_t(row_off_b + r) * 4u + size_t(h)) * 128u
          : (size_t(h) * size_t(M_TOT) + size_t(row_off_b + r)) * 128u;
      const float q0 = float(q_bat[q_off + lane]);
      const float q1 = float(q_bat[q_off + lane + 32u]);
      const float q2 = float(q_bat[q_off + lane + 64u]);
      const float q3 = float(q_bat[q_off + lane + 96u]);
      const float dh = simd_sum(metal::fma(q0, v0, metal::fma(q1, v1, metal::fma(q2, v2, q3 * v3))));
      total += metal::max(0.0f, dh);
    }

    if (lane == 0u) out_bat[out_idx] = total;
  }
}

#endif
