// turbonax_hint8_nax_narrow: M=1..64 INT8xINT8 NAX GEMM (`NARROW_OP == 1`), Multi-3-input variant
// (`NARROW_OP == 3`), and fused single-pass H=256 activation quantizer (`NARROW_OP == 2`).
//
// NARROW_OP == 1 / 3 (`gemmI8Narrow` / `gemmI8NarrowMulti3`, compiled with src/mpp.metal header):
//   BM x BN (`BM = 16|32|64`, `BN = 32|64|128`) per threadgroup (`NSG = 2|4` simdgroups, default 4) using Apple NAX
//   `matmul2d(16, BN, 32)` (`execution_simdgroup`) for `BM = 16` or `matmul2d(BM, BN, ...)` (`execution_simdgroups<NSG>`)
//   for `BM = 32|64` (direct int8 x int8 -> int32, no bf16 dequantize, no threadgroup weight staging). Weight `B` is read
//   directly from `device` `b_tensor`; activation rows M = 1..64 are bounds-checked (`live0`/`live1` or `rows`).
//   Defines: NARROW_OP (1 or 3), IS_BLOCK (0: RF xs[M], ws[N]; 1: B256F xs[M, K/256], ws[N, K/256]), BM (16|32|64), BN (32|64|128), NSG (2 or 4).
//   The host wrapper builds NSG 2 and 4 only (`refusalGemmI8NarrowWithOpts` refuses other values; `gemmI8Narrow`
//   uses 4).
//   Template dtype: T (bfloat, half, float).
//   Grid: (ceil(M / BM) * ceil(N / BN) * NSG * 32, 1, 1), threadgroup: (NSG * 32, 1, 1).
//   TG SRAM (BM == 16): (NSG - 1) * 16 * BN * 4 bytes = 12,288 bytes at BN=64/NSG=4 (6,144 bytes at BN=32/NSG=4); 0 for BM > 16.
//
// NARROW_OP == 2 (`quantizeActSmallM`, no MPP header):
//   Fused single-pass H=256 activation rotation + quantization (`x [M, K]` -> `xq [M, K]` int8, `xs` f32)
//   for M <= 64, K % 256 == 0, computing splitmix64 signs on the fly in registers (0 sign-table read).
//   Defines: NARROW_OP 2, IS_BLOCK (0: RF xs[M], template int K, NSG_Q; 1: B256F xs[M, K/256]).
//   IS_BLOCK == 1 grid: ((K / 256) * 32, M, 1), threadgroup: (32, 1, 1), 0 TG SRAM, 0 barriers.
//   IS_BLOCK == 0 grid: (M * NSG_Q * 32, 1, 1), threadgroup: (NSG_Q * 32, 1, 1) (NSG_Q = min(K / 256, 16)), NSG_Q * 4 bytes TG SRAM, 1 barrier.

#if NARROW_OP == 2

// H=256 butterfly over v_[off .. off + 7] for lane `lane_` (8 values/lane across 32 lanes).
#define TNX_FWHT256(v_, off_, lane_)                                                        \
  do {                                                                                      \
    _Pragma("clang loop unroll(full)")                                                      \
    for (int bit_ = 1; bit_ < 256; bit_ <<= 1) {                                            \
      if (bit_ < 8) {                                                                       \
        _Pragma("clang loop unroll(full)")                                                  \
        for (int r_ = 0; r_ < 8; ++r_) {                                                    \
          if ((r_ & bit_) == 0) {                                                           \
            const float p_ = (v_)[(off_) + r_];                                             \
            const float q2_ = (v_)[(off_) + r_ + bit_];                                     \
            (v_)[(off_) + r_] = p_ + q2_;                                                   \
            (v_)[(off_) + r_ + bit_] = p_ - q2_;                                            \
          }                                                                                 \
        }                                                                                   \
      } else {                                                                              \
        const ushort lb_ = ushort(bit_ / 8);                                                \
        _Pragma("clang loop unroll(full)")                                                  \
        for (int r_ = 0; r_ < 8; ++r_) {                                                    \
          const float o_ = simd_shuffle_xor((v_)[(off_) + r_], lb_);                        \
          (v_)[(off_) + r_] = ((lane_) & lb_) != 0 ? o_ - (v_)[(off_) + r_] : (v_)[(off_) + r_] + o_; \
        }                                                                                   \
      }                                                                                     \
    }                                                                                       \
    const float inv_s256_ = as_type<float>(0x3D800000u);                                    \
    _Pragma("clang loop unroll(full)")                                                      \
    for (int r_ = 0; r_ < 8; ++r_) (v_)[(off_) + r_] *= inv_s256_;                          \
  } while (0)

#define TNX_SPLITMIX_SIGN(k_idx_, out_sgn_)              \
  do {                                                   \
    ulong z_ = ulong(k_idx_) + 0x9E3779B97F4A7C15ul;     \
    z_ = (z_ ^ (z_ >> 30)) * 0xBF58476D1CE4E5B9ul;       \
    z_ = (z_ ^ (z_ >> 27)) * 0x94D049BB133111EBul;       \
    z_ = z_ ^ (z_ >> 31);                                \
    (out_sgn_) = (z_ & 1ul) == 0ul ? 1.0f : -1.0f;       \
  } while (0)

constexpr float FLOOR_S = 1e-20f; // the f32 0x1E3CE508

#endif // NARROW_OP == 2

#if NARROW_OP == 1 || NARROW_OP == 3

#ifndef BM
#define BM 16
#endif
#ifndef BN
#define BN 64
#endif

using namespace mpp::tensor_ops;
static_assert(NSG == 2 || NSG == 4, "NSG");
static_assert(BM == 16 || BM == 32 || BM == 64, "BM");
static_assert(BN == 32 || BN == 64 || BN == 128, "BN");
static_assert(BM > 16 || BN != 128 || NSG <= 2, "BM=16 BN=128 requires NSG <= 2");
static_assert(BM == 16 || (BM * BN) <= (NSG * 32 * 64), "CAP <= 64");
#if BM == 16
constexpr int CAP = (16 * BN) / 32;
constexpr int TILE_ELEMS = 16 * BN;
#else
constexpr int CAP = (BM * BN) / (NSG * 32);
#endif

const int N = wq_shape[0];
#if NARROW_OP == 3
const int M = xq0_shape[0];
const int K = xq0_shape[1];
#else
const int M = xq_shape[0];
const int K = xq_shape[1];
#endif
const int TM = (M + BM - 1) / BM;
const int tg_id = int(threadgroup_position_in_grid.x);
const int tm = tg_id % TM;
const int tn = tg_id / TM;
const int m0 = tm * BM;
const int n0 = tn * BN;
if (m0 >= M || n0 >= N) return;
#if NARROW_OP == 3
const device int8_t* xq = (n0 < N0) ? xq0 : ((n0 < N01) ? xq1 : xq2);
const int xs_seg = (n0 < N0) ? 0 : ((n0 < N01) ? 1 : 2);
#define READ_XS(idx) ((xs_seg == 0) ? float(xs0[(idx)]) : ((xs_seg == 1) ? float(xs1[(idx)]) : float(xs2[(idx)])))
#else
#define READ_XS(idx) float(xs[(idx)])
#endif

#if BM > 16

const int rows = min(BM, M - m0);
const int cols = min(BN, N - n0);
tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tA(
    (device int8_t*)xq + size_t(m0) * size_t(K),
    dextents<int32_t, 2>(K, rows),
    array<int32_t, 2>({1, K}));
tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tB(
    (device int8_t*)wq + size_t(n0) * size_t(K),
    dextents<int32_t, 2>(K, cols),
    array<int32_t, 2>({1, K}));

#if IS_BLOCK

const int nb = K / 256;
constexpr auto mm_desc = matmul2d_descriptor(
    BM, BN, 256, false, true, false,
    matmul2d_descriptor::mode::multiply);
matmul2d<mm_desc, execution_simdgroups<NSG>> mm;
auto a0 = tA.template slice<256, BM>(0, 0);
auto b0 = tB.template slice<256, BN>(0, 0);
auto ct_c = mm.template get_destination_cooperative_tensor<decltype(a0), decltype(b0), int32_t>();

bool over = false;
const ulong hm = tnx_held_mask<CAP>(ct_c, over);
const bool all_held = (hm == TNX_FULL_MASK(CAP));

float acc[CAP];
#pragma clang loop unroll(full)
for (short idx_ = 0; idx_ < CAP; ++idx_) acc[idx_] = 0.0f;

for (int g = 0; g < nb; ++g) {
  auto a = tA.template slice<256, BM>(g * 256, 0);
  auto b = tB.template slice<256, BN>(g * 256, 0);
  mm.run(a, b, ct_c);
  if (all_held) {
#pragma clang loop unroll(full)
    TNX_FOR_ALL_IN(CAP, ct_c, idx_, row_, col_) {
      const float xsv = (m0 + row_ < M) ? READ_XS(size_t(m0 + row_) * size_t(nb) + size_t(g)) : 0.0f;
      const float wsv = (n0 + col_ < N) ? float(ws[size_t(n0 + col_) * size_t(nb) + size_t(g)]) : 0.0f;
      acc[idx_] = metal::fma(float(ct_c[idx_]), xsv * wsv, acc[idx_]);
    }
  } else {
#pragma clang loop unroll(full)
    TNX_FOR_HELD_IN(hm, CAP, ct_c, idx_, row_, col_) {
      const float xsv = (m0 + row_ < M) ? READ_XS(size_t(m0 + row_) * size_t(nb) + size_t(g)) : 0.0f;
      const float wsv = (n0 + col_ < N) ? float(ws[size_t(n0 + col_) * size_t(nb) + size_t(g)]) : 0.0f;
      acc[idx_] = metal::fma(float(ct_c[idx_]), xsv * wsv, acc[idx_]);
    }
  }
}

if (over) {
  TNX_FOR_HELD(ct_c, idx_, row_, col_) {
    if (m0 + row_ < M && n0 + col_ < N) {
      y[size_t(m0 + row_) * size_t(N) + size_t(n0 + col_)] = T(TNX_NAN);
    }
  }
} else if (all_held) {
#pragma clang loop unroll(full)
  TNX_FOR_ALL_IN(CAP, ct_c, idx_, row_, col_) {
    if (m0 + row_ < M && n0 + col_ < N) {
      y[size_t(m0 + row_) * size_t(N) + size_t(n0 + col_)] = T(acc[idx_]);
    }
  }
} else {
#pragma clang loop unroll(full)
  TNX_FOR_HELD_IN(hm, CAP, ct_c, idx_, row_, col_) {
    if (m0 + row_ < M && n0 + col_ < N) {
      y[size_t(m0 + row_) * size_t(N) + size_t(n0 + col_)] = T(acc[idx_]);
    }
  }
}

#else // !IS_BLOCK (RF)

constexpr auto mm_desc = matmul2d_descriptor(
    BM, BN, dynamic_extent, false, true, false,
    matmul2d_descriptor::mode::multiply);
matmul2d<mm_desc, execution_simdgroups<NSG>> mm;
auto ct_c = mm.template get_destination_cooperative_tensor<decltype(tA), decltype(tB), int32_t>();

bool over = false;
const ulong hm = tnx_held_mask<CAP>(ct_c, over);
const bool all_held = (hm == TNX_FULL_MASK(CAP));

mm.run(tA, tB, ct_c);

if (rows == BM && cols == BN) {
  auto dT = mm.template get_destination_cooperative_tensor<decltype(tA), decltype(tB), T>();
  if (all_held) {
#pragma clang loop unroll(full)
    TNX_FOR_ALL_IN(CAP, ct_c, idx_, row_, col_) {
      dT[idx_] = T((float(ct_c[idx_]) * READ_XS(m0 + row_)) * float(ws[n0 + col_]));
    }
  } else {
#pragma clang loop unroll(full)
    TNX_FOR_HELD_IN(hm, CAP, ct_c, idx_, row_, col_) {
      dT[idx_] = T((float(ct_c[idx_]) * READ_XS(m0 + row_)) * float(ws[n0 + col_]));
    }
  }
  if (over) TNX_FOR_HELD_V(dT, idx_) dT[idx_] = T(TNX_NAN);
  tensor<device T, dextents<int, 2>, tensor_inline> D(
      (device T*)y + size_t(m0) * size_t(N) + size_t(n0),
      dextents<int, 2>(N - n0, M - m0),
      array<int, 2>({1, N}));
  auto dS = D.template slice<BN, BM>(0, 0);
  dT.store(dS);
} else if (over) {
  TNX_FOR_HELD(ct_c, idx_, row_, col_) {
    if (m0 + row_ < M && n0 + col_ < N) {
      y[size_t(m0 + row_) * size_t(N) + size_t(n0 + col_)] = T(TNX_NAN);
    }
  }
} else if (all_held) {
#pragma clang loop unroll(full)
  TNX_FOR_ALL_IN(CAP, ct_c, idx_, row_, col_) {
    if (m0 + row_ < M && n0 + col_ < N) {
      const float val = (float(ct_c[idx_]) * READ_XS(m0 + row_)) * float(ws[n0 + col_]);
      y[size_t(m0 + row_) * size_t(N) + size_t(n0 + col_)] = T(val);
    }
  }
} else {
#pragma clang loop unroll(full)
  TNX_FOR_HELD_IN(hm, CAP, ct_c, idx_, row_, col_) {
    if (m0 + row_ < M && n0 + col_ < N) {
      const float val = (float(ct_c[idx_]) * READ_XS(m0 + row_)) * float(ws[n0 + col_]);
      y[size_t(m0 + row_) * size_t(N) + size_t(n0 + col_)] = T(val);
    }
  }
}

#endif // IS_BLOCK

#else // BM == 16

const uint sg = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const short qid = short(lane >> 2);
const short fm = short((qid & 4) | ((lane >> 1) & 3));
const short fn = short(((qid & 2) | (lane & 1)) * 4);

const int xr0 = m0 + int(fm);
const int xr1 = xr0 + 8;
const bool live0 = xr0 < M;
const bool live1 = xr1 < M;
const device int8_t* pa = xq + size_t(live0 ? xr0 : 0) * size_t(K) + fn;
const device int8_t* pb = xq + size_t(live1 ? xr1 : 0) * size_t(K) + fn;

constexpr auto mm_desc = matmul2d_descriptor(
    16, BN, 32, false, true, false,
    matmul2d_descriptor::mode::multiply_accumulate);
matmul2d<mm_desc, metal::execution_simdgroup> mm;
using b_extents = extents<int, 32, BN>;
using b_tensor = tensor<device int8_t, b_extents, tensor_inline>;
auto ct_a = mm.template get_left_input_cooperative_tensor<int8_t, int8_t, int>();
auto ct_c = mm.template get_destination_cooperative_tensor<
    metal::remove_addrspace_t<decltype(ct_a)>, b_tensor, int>();

bool over = false;
const ulong hm = tnx_held_mask<CAP>(ct_c, over);
const bool all_held = (hm == TNX_FULL_MASK(CAP));

#pragma clang loop unroll(full)
TNX_FOR_HELD_IN_V(hm, CAP, idx_) ct_c[idx_] = 0;

#if IS_BLOCK

const int nb = K / 256;
const int per = (nb + NSG - 1) / NSG;
const int g0 = int(sg) * per;
const int g1 = min(nb, g0 + per);

float acc[CAP];
#pragma clang loop unroll(full)
for (short idx_ = 0; idx_ < CAP; ++idx_) acc[idx_] = 0.0f;

for (int g = g0; g < g1; ++g) {
  for (int st = 0; st < 8; ++st) {
    const int k = g * 256 + st * 32;
    const uint a_lo0 = live0 ? *(const device uint*)(pa + k) : 0u;
    const uint a_hi0 = live0 ? *(const device uint*)(pa + k + 16) : 0u;
    const uint a_lo1 = live1 ? *(const device uint*)(pb + k) : 0u;
    const uint a_hi1 = live1 ? *(const device uint*)(pb + k + 16) : 0u;
    const char4 c_lo0 = as_type<char4>(a_lo0);
    const char4 c_hi0 = as_type<char4>(a_hi0);
    const char4 c_lo1 = as_type<char4>(a_lo1);
    const char4 c_hi1 = as_type<char4>(a_hi1);
#pragma clang loop unroll(full)
    for (short c = 0; c < 4; ++c) {
      ct_a[c] = c_lo0[c];
      ct_a[4 + c] = c_lo1[c];
      ct_a[8 + c] = c_hi0[c];
      ct_a[12 + c] = c_hi1[c];
    }
    b_tensor tB((device int8_t*)wq + size_t(n0) * size_t(K) + k, b_extents(), array<int, 2>{1, K});
    mm.run(ct_a, tB, ct_c);
  }
  if (all_held) {
#pragma clang loop unroll(full)
    TNX_FOR_ALL_IN(CAP, ct_c, idx_, row_, col_) {
      const float xsv = (m0 + row_ < M) ? READ_XS(size_t(m0 + row_) * size_t(nb) + size_t(g)) : 0.0f;
      const float wsv = float(ws[size_t(n0 + col_) * size_t(nb) + size_t(g)]);
      acc[idx_] = metal::fma(float(ct_c[idx_]), xsv * wsv, acc[idx_]);
      ct_c[idx_] = 0;
    }
  } else {
#pragma clang loop unroll(full)
    TNX_FOR_HELD_IN(hm, CAP, ct_c, idx_, row_, col_) {
      const float xsv = (m0 + row_ < M) ? READ_XS(size_t(m0 + row_) * size_t(nb) + size_t(g)) : 0.0f;
      const float wsv = float(ws[size_t(n0 + col_) * size_t(nb) + size_t(g)]);
      acc[idx_] = metal::fma(float(ct_c[idx_]), xsv * wsv, acc[idx_]);
      ct_c[idx_] = 0;
    }
  }
}

threadgroup float red[(NSG - 1) * TILE_ELEMS] __attribute__((aligned(16)));
if (sg > 0) {
#pragma clang loop unroll(full)
  TNX_FOR_HELD_IN_V(hm, CAP, idx_) {
    red[size_t(sg - 1) * TILE_ELEMS + size_t(idx_) * 32 + lane] = acc[idx_];
  }
}
threadgroup_barrier(mem_flags::mem_threadgroup);
if (sg != 0) return;
#pragma clang loop unroll(full)
for (int s = 1; s < NSG; ++s) {
#pragma clang loop unroll(full)
  TNX_FOR_HELD_IN_V(hm, CAP, idx_) {
    acc[idx_] += red[size_t(s - 1) * TILE_ELEMS + size_t(idx_) * 32 + lane];
  }
}

if (over) {
  TNX_FOR_HELD(ct_c, idx_, row_, col_) {
    if (m0 + row_ < M && n0 + col_ < N) {
      y[size_t(m0 + row_) * size_t(N) + size_t(n0 + col_)] = T(TNX_NAN);
    }
  }
} else if (all_held) {
#pragma clang loop unroll(full)
  TNX_FOR_ALL_IN(CAP, ct_c, idx_, row_, col_) {
    if (m0 + row_ < M && n0 + col_ < N) {
      y[size_t(m0 + row_) * size_t(N) + size_t(n0 + col_)] = T(acc[idx_]);
    }
  }
} else {
#pragma clang loop unroll(full)
  TNX_FOR_HELD_IN(hm, CAP, ct_c, idx_, row_, col_) {
    if (m0 + row_ < M && n0 + col_ < N) {
      y[size_t(m0 + row_) * size_t(N) + size_t(n0 + col_)] = T(acc[idx_]);
    }
  }
}

#else // !IS_BLOCK (RF)

const int nsteps = K / 32;
const int per = nsteps / NSG;
const int s0 = int(sg) * per;
const int s1 = s0 + per;

for (int st = s0; st < s1; ++st) {
  const int k = st * 32;
  const uint a_lo0 = live0 ? *(const device uint*)(pa + k) : 0u;
  const uint a_hi0 = live0 ? *(const device uint*)(pa + k + 16) : 0u;
  const uint a_lo1 = live1 ? *(const device uint*)(pb + k) : 0u;
  const uint a_hi1 = live1 ? *(const device uint*)(pb + k + 16) : 0u;
  const char4 c_lo0 = as_type<char4>(a_lo0);
  const char4 c_hi0 = as_type<char4>(a_hi0);
  const char4 c_lo1 = as_type<char4>(a_lo1);
  const char4 c_hi1 = as_type<char4>(a_hi1);
#pragma clang loop unroll(full)
  for (short c = 0; c < 4; ++c) {
    ct_a[c] = c_lo0[c];
    ct_a[4 + c] = c_lo1[c];
    ct_a[8 + c] = c_hi0[c];
    ct_a[12 + c] = c_hi1[c];
  }
  b_tensor tB((device int8_t*)wq + size_t(n0) * size_t(K) + k, b_extents(), array<int, 2>{1, K});
  mm.run(ct_a, tB, ct_c);
}

threadgroup int32_t red[(NSG - 1) * TILE_ELEMS] __attribute__((aligned(16)));
if (sg > 0) {
#pragma clang loop unroll(full)
  TNX_FOR_HELD_IN_V(hm, CAP, idx_) {
    red[size_t(sg - 1) * TILE_ELEMS + size_t(idx_) * 32 + lane] = ct_c[idx_];
  }
}
threadgroup_barrier(mem_flags::mem_threadgroup);
if (sg != 0) return;
#pragma clang loop unroll(full)
for (int s = 1; s < NSG; ++s) {
#pragma clang loop unroll(full)
  TNX_FOR_HELD_IN_V(hm, CAP, idx_) {
    ct_c[idx_] += red[size_t(s - 1) * TILE_ELEMS + size_t(idx_) * 32 + lane];
  }
}

if (over) {
  TNX_FOR_HELD(ct_c, idx_, row_, col_) {
    if (m0 + row_ < M && n0 + col_ < N) {
      y[size_t(m0 + row_) * size_t(N) + size_t(n0 + col_)] = T(TNX_NAN);
    }
  }
} else if (all_held) {
#pragma clang loop unroll(full)
  TNX_FOR_ALL_IN(CAP, ct_c, idx_, row_, col_) {
    if (m0 + row_ < M && n0 + col_ < N) {
      const float val = (float(ct_c[idx_]) * READ_XS(m0 + row_)) * float(ws[n0 + col_]);
      y[size_t(m0 + row_) * size_t(N) + size_t(n0 + col_)] = T(val);
    }
  }
} else {
#pragma clang loop unroll(full)
  TNX_FOR_HELD_IN(hm, CAP, ct_c, idx_, row_, col_) {
    if (m0 + row_ < M && n0 + col_ < N) {
      const float val = (float(ct_c[idx_]) * READ_XS(m0 + row_)) * float(ws[n0 + col_]);
      y[size_t(m0 + row_) * size_t(N) + size_t(n0 + col_)] = T(val);
    }
  }
}

#endif // IS_BLOCK

#endif // BM > 16

#undef READ_XS

#elif NARROW_OP == 2

#if IS_BLOCK

const int M = x_shape[0];
const int K = x_shape[1];
const int nb = K / 256;
const int g = int(threadgroup_position_in_grid.x);
const int m = int(threadgroup_position_in_grid.y);
if (g >= nb || m >= M) return;

const uint lane = thread_index_in_simdgroup;
const int k0 = g * 256 + int(lane) * 8;
const size_t base = size_t(m) * size_t(K) + size_t(k0);

float v[8];
#pragma clang loop unroll(full)
for (int r = 0; r < 8; ++r) {
  float sgn;
  TNX_SPLITMIX_SIGN(k0 + r, sgn);
  v[r] = float(x[base + size_t(r)]) * sgn;
}
TNX_FWHT256(v, 0, lane);

float t = 0.0f;
#pragma clang loop unroll(full)
for (int r = 0; r < 8; ++r) t = max(t, abs(v[r]));
const float a = simd_max(t);
const float sv = max(precise::divide(a, 127.0f), FLOOR_S);
const float inv = precise::divide(1.0f, sv);

char4 q0, q1;
#pragma clang loop unroll(full)
for (int r = 0; r < 4; ++r) {
  q0[r] = char(clamp(rint(v[r] * inv), -127.0f, 127.0f));
  q1[r] = char(clamp(rint(v[4 + r] * inv), -127.0f, 127.0f));
}
*(device uint2*)(xq + base) = uint2(as_type<uint>(q0), as_type<uint>(q1));
if (lane == 0) xs[size_t(m) * size_t(nb) + size_t(g)] = sv;

#else // !IS_BLOCK (RF, template int K, NSG_Q)

constexpr int NSEG = K / 256;
constexpr int SPG = (NSEG + NSG_Q - 1) / NSG_Q;
static_assert(K % 256 == 0, "K % 256");
static_assert(NSG_Q >= 1 && NSG_Q <= 32, "NSG_Q");

const int M = x_shape[0];
const int m = int(threadgroup_position_in_grid.x);
if (m >= M) return;

const uint sgi = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const size_t row = size_t(m) * size_t(K);

float v[SPG * 8];
#pragma clang loop unroll(full)
for (int j = 0; j < SPG; ++j) {
  const int seg = int(sgi) + j * NSG_Q;
  const bool live = seg < NSEG;
  if (live) {
    const int k0 = seg * 256 + int(lane) * 8;
#if !IN_F32
    const uint4 raw = *(const device uint4*)(x + row + size_t(k0));
    const vec<bfloat, 4> xlo = as_type<vec<bfloat, 4>>(raw.xy);
    const vec<bfloat, 4> xhi = as_type<vec<bfloat, 4>>(raw.zw);
#pragma clang loop unroll(full)
    for (int r = 0; r < 4; ++r) {
      float sgn0, sgn1;
      TNX_SPLITMIX_SIGN(k0 + r, sgn0);
      TNX_SPLITMIX_SIGN(k0 + 4 + r, sgn1);
      v[j * 8 + r] = float(xlo[r]) * sgn0;
      v[j * 8 + 4 + r] = float(xhi[r]) * sgn1;
    }
#else
    const float4 xlo = *(const device float4*)(x + row + size_t(k0));
    const float4 xhi = *(const device float4*)(x + row + size_t(k0 + 4));
#pragma clang loop unroll(full)
    for (int r = 0; r < 4; ++r) {
      float sgn0, sgn1;
      TNX_SPLITMIX_SIGN(k0 + r, sgn0);
      TNX_SPLITMIX_SIGN(k0 + 4 + r, sgn1);
      v[j * 8 + r] = xlo[r] * sgn0;
      v[j * 8 + 4 + r] = xhi[r] * sgn1;
    }
#endif
    TNX_FWHT256(v, j * 8, lane);
  } else {
#pragma clang loop unroll(full)
    for (int r = 0; r < 8; ++r) v[j * 8 + r] = 0.0f;
  }
}

threadgroup float red[NSG_Q];
float t = 0.0f;
#pragma clang loop unroll(full)
for (int i = 0; i < SPG * 8; ++i) t = max(t, abs(v[i]));
t = simd_max(t);
if (lane == 0) red[sgi] = t;
threadgroup_barrier(mem_flags::mem_threadgroup);

float a_row = 0.0f;
#pragma clang loop unroll(full)
for (int i = 0; i < NSG_Q; ++i) a_row = max(a_row, red[i]);
const float s_row = max(precise::divide(a_row, 127.0f), FLOOR_S);
const float inv_row = precise::divide(1.0f, s_row);

#pragma clang loop unroll(full)
for (int j = 0; j < SPG; ++j) {
  const int seg = int(sgi) + j * NSG_Q;
  if (seg >= NSEG) continue;
  const int k0 = seg * 256 + int(lane) * 8;
  char4 q0, q1;
#pragma clang loop unroll(full)
  for (int r = 0; r < 4; ++r) {
    q0[r] = char(clamp(rint(v[j * 8 + r] * inv_row), -127.0f, 127.0f));
    q1[r] = char(clamp(rint(v[j * 8 + 4 + r] * inv_row), -127.0f, 127.0f));
  }
  *(device uint2*)(xq + row + size_t(k0)) = uint2(as_type<uint>(q0), as_type<uint>(q1));
}
if (sgi == 0 && lane == 0) xs[m] = s_row;

#endif // IS_BLOCK


#endif // NARROW_OP

#if NARROW_OP == 2
#undef TNX_SPLITMIX_SIGN
#undef TNX_FWHT256
#endif
