// Native M=2..8 W8A16 GEMV via 8x8 simdgroup_matrix<half, 8, 8> -> FP32 accumulation (BN=32, BK=64, NSG=4).
// Reads coalesced uint4 int8 RF weights (wq [N, K] i8, ws [N] f32) and pre-rotated activations x_rot [M, K].
// Preprocessor defines: SGM8_MULTI3 (0 = single x_rot; 1 = multi3 x0, x1, x2 with N_SPLIT0, N_SPLIT1).
// Template args: dtype XT, dtype TY (+ int N_SPLIT0, int N_SPLIT1 when SGM8_MULTI3 == 1).

static_assert(SGM8_MULTI3 == 0 || SGM8_MULTI3 == 1, "SGM8_MULTI3");

#if SGM8_MULTI3
const int M = x0_shape[0];
const int K = x0_shape[1];
#else
const int M = x_rot_shape[0];
const int K = x_rot_shape[1];
#endif
const int N = wq_shape[0];

const int tg_col0 = int(threadgroup_position_in_grid.x) * 32;
if (tg_col0 >= N) return;

#if SGM8_MULTI3
const device XT* x_src = (tg_col0 < N_SPLIT0) ? x0 : ((tg_col0 < N_SPLIT1) ? x1 : x2);
#else
const device XT* x_src = x_rot;
#endif

const uint tid = thread_position_in_threadgroup.x;
const uint sgi = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;

const int xm = int(tid) >> 4;
const int xk = (int(tid) & 15) * 4;
const bool live_xm = xm < M;
const device XT* xp = x_src + size_t(live_xm ? xm : 0) * size_t(K) + xk;

const int wr_local = int(lane) >> 2;
const int wk = (int(lane) & 3) * 16;
const int wn = min(tg_col0 + int(sgi) * 8 + wr_local, N - 1);
const device int8_t* w_ptr = wq + size_t(wn) * size_t(K) + wk;

threadgroup half xs[8 * 72];
threadgroup half wt[4 * 8 * 72];
threadgroup float y_stg[4 * 64];

metal::simdgroup_matrix<float, 8, 8> acc = metal::make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

threadgroup half* wt_sg_base = wt + sgi * (8 * 72);
threadgroup half* wt_dst = wt + (int(sgi) * 8 + wr_local) * 72 + wk;
threadgroup half* xs_dst = xs + xm * 72 + xk;

for (int k0 = 0; k0 < K; k0 += 64) {
    const half4 ax = live_xm
        ? half4(float4(*(const device vec<XT, 4>*)(xp + k0)))
        : half4(0.0h);
    *(threadgroup half4*)xs_dst = ax;

    const uint4 w4 = *(const device uint4*)(w_ptr + k0);
    const char4 c0 = as_type<char4>(w4.x);
    const char4 c1 = as_type<char4>(w4.y);
    const char4 c2 = as_type<char4>(w4.z);
    const char4 c3 = as_type<char4>(w4.w);
    *(threadgroup half4*)(wt_dst + 0) = half4(half(c0.x), half(c0.y), half(c0.z), half(c0.w));
    *(threadgroup half4*)(wt_dst + 4) = half4(half(c1.x), half(c1.y), half(c1.z), half(c1.w));
    *(threadgroup half4*)(wt_dst + 8) = half4(half(c2.x), half(c2.y), half(c2.z), half(c2.w));
    *(threadgroup half4*)(wt_dst + 12) = half4(half(c3.x), half(c3.y), half(c3.z), half(c3.w));

    threadgroup_barrier(mem_flags::mem_threadgroup);

    #pragma clang loop unroll(full)
    for (int kk = 0; kk < 64; kk += 8) {
        metal::simdgroup_matrix<half, 8, 8> ma, mb;
        metal::simdgroup_load(ma, xs + kk, 72);
        metal::simdgroup_load(mb, wt_sg_base + kk, 72, ulong2(0, 0), true);
        metal::simdgroup_multiply_accumulate(acc, ma, mb, acc);
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
}

threadgroup float* ys = y_stg + sgi * 64;
metal::simdgroup_store(acc, ys, 8);
simdgroup_barrier(mem_flags::mem_threadgroup);

#pragma clang loop unroll(full)
for (int pass = 0; pass < 2; ++pass) {
    const int idx = int(lane) + pass * 32;
    const int ym = idx >> 3;
    const int yn_local = idx & 7;
    const int yn = tg_col0 + int(sgi) * 8 + yn_local;
    if (ym < M && yn < N) {
        y[size_t(ym) * size_t(N) + size_t(yn)] = TY(ys[idx] * float(ws[yn]));
    }
}
