// Uniform HINT8 3D MoE Metal kernels in TurboNAX:
//   KERNEL_MODE 3 (hint8_moe_coop_b256_gemm): BM=64 BN=128 cooperative NAX grouped GEMM (I8-H256-B256F, XS [K/256, rows], WS [E, N, K/256]).
//   KERNEL_MODE 4 (hint8_moe_gemv):           Coalesced uint4 gather-GEMV (M=1..16) over pre-rotated f32 X_ROT and WS [E, N, K/256].

#if KERNEL_MODE == 3

using namespace mpp::tensor_ops;
constexpr int BM = 64, BN = 128, NSG = 8, NT = 32 * NSG, KG = K / FG, CAP = BM * BN / NT, OTP = BN + 4;
constexpr int AK = (MAP != 0) ? 128 : FG, NSL = K / AK, SPA = FG / AK;
static_assert(K % FG == 0 && FG >= 128 && FG % AK == 0 && N % BN == 0, "invalid shapes");

constexpr int C_A = (MAP != 0) ? (2 * BM * AK) : 0;
constexpr int C_SC = (BM + BN) * KG * 4;
constexpr int OT_BYTES = 32 * OTP * 4;
constexpr int SMEM = (C_A + C_SC) > OT_BYTES ? (C_A + C_SC) : OT_BYTES;

threadgroup uchar smem[SMEM] __attribute__((aligned(16)));
const uint sgid = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const uint tid = sgid * 32 + lane;
const uint tile = threadgroup_position_in_grid.y;
if (tile >= TCOUNT[0]) return;

const uint4 td = ((const device uint4*)TILES)[tile];
const int row_start = int(td.x);
const uint ex = td.y;
const int tile_rows = int(td.z);
const int n0 = int(threadgroup_position_in_grid.x) * BN;

float acc[CAP];
#pragma clang loop unroll(full)
for (short i = 0; i < CAP; i++) acc[i] = 0.0f;
bool hover = false;

threadgroup float* xs_t = (threadgroup float*)(smem + C_A);
threadgroup float* ws_t = xs_t + BM * KG;
const size_t xs_rows = size_t(XS_shape[1]);
for (uint i = tid; i < uint(BM * KG); i += NT) {
  const int g = int(i) / BM;
  const int xr_raw = int(i) % BM;
  const int xr = min(xr_raw, tile_rows - 1);
  const size_t x_row = (MAP != 0) ? size_t(RMAP[row_start + xr]) : size_t(row_start + xr);
  xs_t[xr_raw * KG + g] = XS[size_t(g) * xs_rows + x_row];
}
for (uint i = tid; i < uint(BN * KG); i += NT) {
  ws_t[i] = WS[(size_t(ex) * N + n0) * KG + i];
}

tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tW(
    (device int8_t*)W + (size_t(ex) * N + n0) * K,
    dextents<int32_t, 2>(K, BN),
    array<int32_t, 2>({1, K}));

constexpr auto desc = matmul2d_descriptor(BM, BN, AK, false, true, false, matmul2d_descriptor::mode::multiply);
matmul2d<desc, execution_simdgroups<NSG>> op;

ulong hm = 0;
bool hfull = false;
ushort xo[CAP];
ushort wo[CAP];
#pragma clang loop unroll(full)
for (short i = 0; i < CAP; ++i) { xo[i] = 0; wo[i] = 0; }

if constexpr (MAP != 0) {
  using a_tensor = tensor<threadgroup int8_t, extents<int, AK, BM>, tensor_inline>;
  threadgroup int8_t* abuf = (threadgroup int8_t*)smem;
  const int ar = min(int(tid) / 4, tile_rows - 1);
  const size_t a_row = size_t(RMAP[row_start + ar]);
  const device uint4* asrc = (const device uint4*)(XQ + a_row * K + (tid % 4) * 32);
  threadgroup uint4* adst = (threadgroup uint4*)(abuf + (tid / 4) * AK + (tid % 4) * 32);
  uint4 r0 = asrc[0];
  uint4 r1 = asrc[1];
  adst[0] = r0;
  adst[1] = r1;

  auto cT = op.template get_destination_cooperative_tensor<a_tensor, decltype(tW.template slice<AK, BN>(0, 0)), int>();
  hm = tnx_held_mask<CAP>(cT, hover);
  hfull = (hm == TNX_FULL_MASK(CAP));
#pragma clang loop unroll(full)
  TNX_FOR_HELD_IN(hm, CAP, cT, i, r_c, n_c) { xo[i] = ushort(r_c * KG); wo[i] = ushort(n_c * KG); }
  int isum[SPA > 1 ? CAP : 1];
#pragma clang loop unroll(full)
  for (short i = 0; i < (SPA > 1 ? CAP : 1); i++) isum[i] = 0;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (int sl = 0; sl < NSL; sl++) {
    const bool more = sl + 1 < NSL;
    if (more) {
      r0 = asrc[((sl + 1) * AK) / 16];
      r1 = asrc[((sl + 1) * AK) / 16 + 1];
    }
    a_tensor sA(abuf + (sl & 1) * (BM * AK), extents<int, AK, BM>(), array<int, 2>({1, AK}));
    auto sW = tW.template slice<AK, BN>(sl * AK, 0);
    op.run(sA, sW, cT);
    if constexpr (SPA == 1) {
      if (hfull) {
#pragma clang loop unroll(full)
        for (short i = 0; i < CAP; ++i) acc[i] = fma(float(cT[i]), xs_t[xo[i] + sl] * ws_t[wo[i] + sl], acc[i]);
      } else {
#pragma clang loop unroll(full)
        TNX_FOR_HELD_IN_V(hm, CAP, i) acc[i] = fma(float(cT[i]), xs_t[xo[i] + sl] * ws_t[wo[i] + sl], acc[i]);
      }
    } else {
      if (hfull) {
#pragma clang loop unroll(full)
        for (short i = 0; i < CAP; ++i) isum[i] += cT[i];
      } else {
#pragma clang loop unroll(full)
        TNX_FOR_HELD_IN_V(hm, CAP, i) isum[i] += cT[i];
      }
      if (sl % SPA == SPA - 1) {
        const int g = sl / SPA;
        if (hfull) {
#pragma clang loop unroll(full)
          for (short i = 0; i < CAP; ++i) {
            acc[i] = fma(float(isum[i]), xs_t[xo[i] + g] * ws_t[wo[i] + g], acc[i]);
            isum[i] = 0;
          }
        } else {
#pragma clang loop unroll(full)
          TNX_FOR_HELD_IN_V(hm, CAP, i) {
            acc[i] = fma(float(isum[i]), xs_t[xo[i] + g] * ws_t[wo[i] + g], acc[i]);
            isum[i] = 0;
          }
        }
      }
    }
    if (more) {
      threadgroup uint4* nd = (threadgroup uint4*)((threadgroup int8_t*)adst + ((sl + 1) & 1) * (BM * AK));
      nd[0] = r0;
      nd[1] = r1;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
} else {
  tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tX(
      (device int8_t*)XQ + size_t(row_start) * K,
      dextents<int32_t, 2>(K, tile_rows),
      array<int32_t, 2>({1, K}));
  auto cT = op.template get_destination_cooperative_tensor<decltype(tX.template slice<AK, BN>(0, 0)), decltype(tW.template slice<AK, BN>(0, 0)), int>();
  hm = tnx_held_mask<CAP>(cT, hover);
  hfull = (hm == TNX_FULL_MASK(CAP));
#pragma clang loop unroll(full)
  TNX_FOR_HELD_IN(hm, CAP, cT, i, r_c, n_c) { xo[i] = ushort(r_c * KG); wo[i] = ushort(n_c * KG); }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (int g = 0; g < KG; g++) {
    auto sA = tX.template slice<AK, BM>(g * AK, 0);
    auto sW = tW.template slice<AK, BN>(g * AK, 0);
    op.run(sA, sW, cT);
    if (hfull) {
#pragma clang loop unroll(full)
      for (short i = 0; i < CAP; ++i) acc[i] = fma(float(cT[i]), xs_t[xo[i] + g] * ws_t[wo[i] + g], acc[i]);
    } else {
#pragma clang loop unroll(full)
      TNX_FOR_HELD_IN_V(hm, CAP, i) acc[i] = fma(float(cT[i]), xs_t[xo[i] + g] * ws_t[wo[i] + g], acc[i]);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
}

if (hover) {
#pragma clang loop unroll(full)
  for (short i = 0; i < CAP; i++) acc[i] = as_type<float>(0x7fc00000u);
}

threadgroup float* ot = (threadgroup float*)smem;
for (int h = 0; h < BM / 32; h++) {
  if (32 * h >= tile_rows) break;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (hfull) {
#pragma clang loop unroll(full)
    for (short i = 0; i < CAP; ++i) {
      const int r = int(xo[i] / KG) - 32 * h;
      if (r >= 0 && r < 32) ot[r * OTP + int(wo[i] / KG)] = acc[i];
    }
  } else {
#pragma clang loop unroll(full)
    TNX_FOR_HELD_IN_V(hm, CAP, i) {
      const int r = int(xo[i] / KG) - 32 * h;
      if (r >= 0 && r < 32) ot[r * OTP + int(wo[i] / KG)] = acc[i];
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const int lr = int(tid) / 8;
  const int c0 = 16 * (int(tid) % 8);
  const int row = 32 * h + lr;
  if (tid < 256u && row < tile_rows) {
    device T* dst = Y + size_t(row_start + row) * N + n0 + c0;
#pragma clang loop unroll(full)
    for (short q = 0; q < 4; q++) {
      vec<T, 4> out_v;
#pragma clang loop unroll(full)
      for (short c = 0; c < 4; c++) out_v[c] = T(ot[lr * OTP + c0 + 4 * q + c]);
      *(device vec<T, 4>*)(dst + 4 * q) = out_v;
    }
  }
}

#elif KERNEL_MODE == 4

static_assert(K >= 512 && (K % 512) == 0, "K must be a multiple of 512");
const uint sgid = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const int n = int(threadgroup_position_in_grid.x) * 8 + int(sgid);
if (n >= N) return;

const uint pair = threadgroup_position_in_grid.y;
const uint ex = INDS[pair];
const uint x_row = (IS_STAGE1 != 0) ? (pair / uint(K_TOP)) : pair;

const uint half_sg = lane >> 4;
const uint sub = lane & 15u;
const device int8_t* w_row = W + (size_t(ex) * size_t(N) + size_t(n)) * size_t(K);
const device float* ws_row = WS + (size_t(ex) * size_t(N) + size_t(n)) * size_t(K / 256);
const device float* x_ptr = X_ROT + size_t(x_row) * size_t(K);

float acc = 0.0f;
const int n_pairs = K / 512;
for (int step = 0; step < n_pairs; ++step) {
  const uint k0 = uint(step) * 512u + half_sg * 256u + sub * 16u;
  const uint g = uint(step) * 2u + half_sg;
  const uint4 wq = *(const device uint4*)(w_row + k0);
  const float4 x0 = *(const device float4*)(x_ptr + k0);
  const float4 x1 = *(const device float4*)(x_ptr + k0 + 4u);
  const float4 x2 = *(const device float4*)(x_ptr + k0 + 8u);
  const float4 x3 = *(const device float4*)(x_ptr + k0 + 12u);
  const char4 c0 = as_type<char4>(wq.x);
  const char4 c1 = as_type<char4>(wq.y);
  const char4 c2 = as_type<char4>(wq.z);
  const char4 c3 = as_type<char4>(wq.w);
  const float dot_val =
      float(c0.x) * x0.x + float(c0.y) * x0.y + float(c0.z) * x0.z + float(c0.w) * x0.w +
      float(c1.x) * x1.x + float(c1.y) * x1.y + float(c1.z) * x1.z + float(c1.w) * x1.w +
      float(c2.x) * x2.x + float(c2.y) * x2.y + float(c2.z) * x2.z + float(c2.w) * x2.w +
      float(c3.x) * x3.x + float(c3.y) * x3.y + float(c3.z) * x3.z + float(c3.w) * x3.w;
  acc = fma(dot_val, ws_row[g], acc);
}
const float total = simd_sum(acc);
if (lane == 0u) {
  Y[size_t(pair) * size_t(N) + size_t(n)] = T(total);
}

#endif
