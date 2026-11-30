// turbonax_fold_* (layout S, gemmI8Block's config mode 3): y[M, N] = x . w^T over int8 x [M, K] and int8 w [N, K]
// with a fold every FB values of K (docs/int8-formats.md's folds, the same numerics as gemm.metal's MODE 2):
//   FOLD 1 (B): acc = fma(float(C_g), xs[g, m] * ws[g, n], acc) in f32, g in order, y = T(acc); WROW (B/R):
//               acc = fma(float(C_g), xs[g, m], acc), y = T(acc * ws[n]); SCE: the scales are e8m0 codes (uint8),
//               value 2^(c - 133), 0 for c < 7;
//   FOLD 2 (L): acc += C_g * 2^(ox[g, m] + ow[g, n]) in int32 (WROW: ox only), y = T((float(acc) * xs[m]) * ws[n]),
//               xs [M] and ws [N] the stored row scales.
// Per-block scales, codes and offsets are block-major ([K / FB, M], [K / FB, N]).
// The body is the dense form of mlx-serve's grouped int8 kernel w8a8_gqmm (Inkling 2, 90c2ba7ba). A threadgroup of 256
// threads is 8 SIMD groups: 4 x 16 rows by 2 x 64 columns of a 64 x 128 output tile. Each 64-deep K step stages the
// tile's int8 weights in threadgroup memory, double-buffered, with the weight scales (or offsets) of each block that
// ends in the step; a SIMD group reads its rows from device memory into the MMA's left operand. The MMA is 16 x 64 x 32,
// int8 in, int32 out, one per SIMD group (execution_simdgroup): while one SIMD group folds, the others issue MMAs. Lane
// (fm, fn) holds rows fm and fm + 8, columns 16 n + fn .. + 3 (n = 0 .. 3) of its SIMD group's 16 x 64.
// Template ints: N, K, FB. Defines: FOLD, WROW, SCE. Inputs: x, w, xs, ws (FOLD 2: ox, and ow unless WROW). Grid:
// (ceil(N / 128) x 256, ceil(M / 64)), threadgroup 256. N is a multiple of 64 (a last tile of 64 columns runs half its
// SIMD groups: Inkling 2's w6 8,640 and q4 6,592) and K of 64. The scale and offset inputs are
// only indexed, never cast or passed on, so they work in either address space MLX binds (an input under 8 elements is
// bound `constant`).
constexpr int BM = 64, BN = 128, BK = 64, BKP = BK + 16, KS = K / BK;
constexpr int GPS = FB < BK ? BK / FB : 1; // blocks that end in one 64-deep step (2 at FB 32)
static_assert(K % BK == 0 && K % FB == 0 && N % 64 == 0 && (FB % BK == 0 || BK % FB == 0) && FB >= 32, "the shapes");
#if SCE
#define TNX_SC(v) (uint(v) < 7u ? 0.0f : as_type<float>((uint(v) - 6u) << 23))
#else
#define TNX_SC(v) float(v)
#endif
const int M = x_shape[0];
const uint sgid = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const uint tid = sgid * 32 + lane;
const int n0 = int(threadgroup_position_in_grid.x) * BN;
const int m0 = int(threadgroup_position_in_grid.y) * BM;
const int tile_rows = min(BM, M - m0);
threadgroup int8_t Ws[2 * BN * BKP] __attribute__((aligned(16)));
#if !WROW
#if FOLD == 1
typedef float tss_t;
#else
typedef uchar tss_t;
#endif
threadgroup tss_t Ss[2 * GPS * BN] __attribute__((aligned(16)));
tss_t wsv[GPS];
#endif
const int rs = 16 * int(sgid / 2);
const int cs = 64 * int(sgid % 2);
const bool live = rs < tile_rows && n0 + cs < N;
const short qid = short(lane >> 2);
const short fm = short((qid & 4) | ((lane >> 1) & 3));
const short fn = short(((qid & 2) | (lane & 1)) * 4);
const int xa = m0 + min(rs + int(fm), tile_rows - 1);
const int xb = m0 + min(rs + int(fm) + 8, tile_rows - 1);
const device int8_t* pa = x + size_t(xa) * K + fn;
const device int8_t* pb = x + size_t(xb) * K + fn;
// Thread tid copies 32 bytes of the tile's weight row tid / 2 each step; threads below BN fetch that row's scales.
const device int8_t* wsrc = w + size_t(min(n0 + int(tid / 2), N - 1)) * K + (tid % 2) * 32;
threadgroup int8_t* wdst = Ws + (tid / 2) * BKP + (tid % 2) * 32;
const size_t wcol = size_t(min(n0 + int(min(tid, uint(BN - 1))), N - 1));
uint4 wr0 = uint4(0), wr1 = uint4(0);
// Step s's blocks: those ending in it (FB >= 64: one when (s + 1) * 64 is a multiple of FB; FB 32: two), the first g0.
#define TNX_ENDS(s) (FB <= BK || (((s) + 1) * BK) % FB == 0)
#define TNX_G0(s) (FB <= BK ? (s) * GPS : (((s) + 1) * BK) / FB - 1)
#if WROW
#define TNX_FETCH_S(s)
#define TNX_STASH_S(s)
#elif FOLD == 1
#define TNX_FETCH_S(s) if (tid < uint(BN) && TNX_ENDS(s)) for (int j_ = 0; j_ < GPS; ++j_) wsv[j_] = TNX_SC(ws[size_t(TNX_G0(s) + j_) * N + wcol]);
#define TNX_STASH_S(s) if (tid < uint(BN) && TNX_ENDS(s)) for (int j_ = 0; j_ < GPS; ++j_) Ss[((s) & 1) * GPS * BN + j_ * BN + tid] = wsv[j_];
#else
#define TNX_FETCH_S(s) if (tid < uint(BN) && TNX_ENDS(s)) for (int j_ = 0; j_ < GPS; ++j_) wsv[j_] = ow[size_t(TNX_G0(s) + j_) * N + wcol];
#define TNX_STASH_S(s) if (tid < uint(BN) && TNX_ENDS(s)) for (int j_ = 0; j_ < GPS; ++j_) Ss[((s) & 1) * GPS * BN + j_ * BN + tid] = wsv[j_];
#endif
#define TNX_FETCH(s) do { \
    const device uint4* src_ = (const device uint4*)(wsrc + (s) * BK); \
    wr0 = src_[0]; \
    wr1 = src_[1]; \
    TNX_FETCH_S(s) \
  } while (0)
#define TNX_STASH(s) do { \
    threadgroup uint4* dst_ = (threadgroup uint4*)(wdst + ((s) & 1) * (BN * BKP)); \
    dst_[0] = wr0; \
    dst_[1] = wr1; \
    TNX_STASH_S(s) \
  } while (0)

constexpr auto mm_desc = mpp::tensor_ops::matmul2d_descriptor(16, 64, 32, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
mpp::tensor_ops::matmul2d<mm_desc, metal::execution_simdgroup> mm;
using b_extents = extents<int, 32, 64>;
using b_tensor = tensor<threadgroup int8_t, b_extents, tensor_inline>;
auto ct_a = mm.template get_left_input_cooperative_tensor<int8_t, int8_t, int>();
auto ct_c = mm.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(ct_a)>, b_tensor, int>();
#pragma clang loop unroll(full)
for (short i = 0; i < 32; i++) ct_c[i] = 0;
#if FOLD == 1
float acc[32];
#pragma clang loop unroll(full)
for (short i = 0; i < 32; i++) acc[i] = 0.0f;
#else
int acc[32];
#pragma clang loop unroll(full)
for (short i = 0; i < 32; i++) acc[i] = 0;
#endif
// Rows fm, fm + 8 at the current 32-deep step: k + fn .. + 3 (lo) and k + 16 + fn .. + 3 (hi).
uint a_lo[2] = {0u, 0u}, a_hi[2] = {0u, 0u};

TNX_FETCH(0);
TNX_STASH(0);
if (live) {
  a_lo[0] = *(const device uint*)(pa);
  a_hi[0] = *(const device uint*)(pa + 16);
  a_lo[1] = *(const device uint*)(pb);
  a_hi[1] = *(const device uint*)(pb + 16);
}
threadgroup_barrier(mem_flags::mem_threadgroup);
for (int kb = 0; kb < KS; kb++) {
  const bool more = kb + 1 < KS;
  if (more) TNX_FETCH(kb + 1);
  if (live) {
    threadgroup int8_t* wt = Ws + (kb & 1) * (BN * BKP) + cs * BKP;
#pragma clang loop unroll(full)
    for (short st = 0; st < BK / 32; st++) {
      const int k = kb * BK + 32 * st;
      const int kn = k + 32 < K ? k + 32 : k;
      const uint n_lo[2] = {*(const device uint*)(pa + kn), *(const device uint*)(pb + kn)};
      const uint n_hi[2] = {*(const device uint*)(pa + kn + 16), *(const device uint*)(pb + kn + 16)};
#pragma clang loop unroll(full)
      for (short r = 0; r < 2; r++) {
        const char4 lo = as_type<char4>(a_lo[r]);
        const char4 hi = as_type<char4>(a_hi[r]);
#pragma clang loop unroll(full)
        for (short c = 0; c < 4; c++) {
          ct_a[4 * r + c] = lo[c];
          ct_a[8 + 4 * r + c] = hi[c];
        }
      }
      b_tensor tB(wt + 32 * st, b_extents(), array<int, 2>{1, BKP});
      mm.run(ct_a, tB, ct_c);
#pragma clang loop unroll(full)
      for (short r = 0; r < 2; r++) {
        a_lo[r] = n_lo[r];
        a_hi[r] = n_hi[r];
      }
      if ((k + 32) % FB == 0) {
        // Block gi ends: fold the lane's rows fm, fm + 8 and columns 16 n + fn .. + 3, then reset the sums.
        const int gi = (k + 32) / FB - 1;
        const size_t ga = size_t(gi) * size_t(M);
#if !WROW
        const threadgroup tss_t* sw = Ss + (kb & 1) * GPS * BN + (FB < BK ? int(st) : 0) * BN + cs;
#endif
#if FOLD == 1
        const float xg[2] = {TNX_SC(xs[ga + xa]), TNX_SC(xs[ga + xb])};
#pragma clang loop unroll(full)
        for (short n = 0; n < 4; n++) {
#if !WROW
          const float4 w4 = *(const threadgroup float4*)(sw + 16 * n + fn);
#endif
#pragma clang loop unroll(full)
          for (short e = 0; e < 8; e++) {
#if WROW
            acc[8 * n + e] = fma(float(ct_c[8 * n + e]), xg[e / 4], acc[8 * n + e]);
#else
            const float sp = xg[e / 4] * w4[e % 4]; // flushed below 2^-126 (the standard's rule)
            acc[8 * n + e] = fma(float(ct_c[8 * n + e]), abs(sp) < FLT_MIN ? 0.0f * sp : sp, acc[8 * n + e]);
#endif
            ct_c[8 * n + e] = 0;
          }
        }
#else
        const uint og[2] = {uint(ox[ga + xa]), uint(ox[ga + xb])};
#pragma clang loop unroll(full)
        for (short n = 0; n < 4; n++) {
#if !WROW
          const uchar4 o4 = *(const threadgroup uchar4*)(sw + 16 * n + fn);
#endif
#pragma clang loop unroll(full)
          for (short e = 0; e < 8; e++) {
#if WROW
            acc[8 * n + e] += ct_c[8 * n + e] * int(1u << og[e / 4]);
#else
            acc[8 * n + e] += ct_c[8 * n + e] * int(1u << (og[e / 4] + uint(o4[e % 4])));
#endif
            ct_c[8 * n + e] = 0;
          }
        }
#endif
      }
    }
  }
  if (more) TNX_STASH(kb + 1);
  threadgroup_barrier(mem_flags::mem_threadgroup);
}
// The store: rows below the tile's, columns n0 + cs + 16 n + fn .. + 3.
if (live) {
#pragma clang loop unroll(full)
  for (short n = 0; n < 4; n++) {
#pragma clang loop unroll(full)
    for (short r = 0; r < 2; r++) {
      const int lr = rs + int(fm) + 8 * r;
      if (lr < tile_rows) {
        const int col = n0 + cs + 16 * n + fn;
        vec<T, 4> v;
#pragma clang loop unroll(full)
        for (short c = 0; c < 4; c++) {
#if FOLD == 1 && !WROW
          v[c] = T(acc[8 * n + 4 * r + c]);
#elif FOLD == 1
          v[c] = T(acc[8 * n + 4 * r + c] * TNX_SC(ws[col + c]));
#else
          v[c] = T(float(acc[8 * n + 4 * r + c]) * xs[m0 + lr] * ws[col + c]);
#endif
        }
        *(device vec<T, 4>*)(y + size_t(m0 + lr) * N + col) = v;
      }
    }
  }
}
