
const int kbeg = split * kps;
const int kend = min(n + Q_LEN, kbeg + kps);
const float qscale = metal::rsqrt(float(D)) * LOG2E;
const short fm = ((lane / 4) & 4) + (lane / 2) % 4;
const short fn = ((lane / 4) & 2) * 2 + (lane % 2) * 2;
const bool row_ok = fm < Q_LEN;
threadgroup M Ks[D * LDK];
threadgroup M Vs[BK * LDV];
simdgroup_matrix<M, 8, 8> q_frag[D / 8];
for (int db = 0; db < D / 8; ++db) {
  M q0 = M(0), q1 = M(0);
  if (row_ok) {
    const device T* qr = q_head + fm * D + db * 8 + fn;
    q0 = M(float(qr[0]));
    q1 = M(float(qr[1]));
  }
  q_frag[db].thread_elements()[0] = q0;
  q_frag[db].thread_elements()[1] = q1;
}
simdgroup_float8x8 acc[D / 8];
for (int db = 0; db < D / 8; ++db) acc[db] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
float row_max = -1e30f, row_sum = 0.0f;
for (int k0i = kbeg; k0i < kend; k0i += BK) {
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (int c = int(tid); c < BK * D / 8; c += 32 * G) {
    const int r = c / (D / 8);
    const int col = (c % (D / 8)) * 8;
    const int key = k0i + r;
    vec<T, 4> kv[2] = {vec<T, 4>(0), vec<T, 4>(0)};
    vec<T, 4> vv[2] = {vec<T, 4>(0), vec<T, 4>(0)};
    if (key < kend) {
      const int rp = ctx_start + key;
      const int ri = rp >= cap ? (rp - cap) : rp;
      const size_t at = key < n ? size_t(ri) * D : size_t(key - n) * D;
      auto kq = (const device vec<T, 4>*)((key < n ? k_ring : k_own) + at + col);
      auto vq = (const device vec<T, 4>*)((key < n ? v_ring : v_own) + at + col);
      kv[0] = kq[0]; kv[1] = kq[1]; vv[0] = vq[0]; vv[1] = vq[1];
    }
    for (int j = 0; j < 8; ++j) {
      Ks[(col + j) * LDK + r] = M(float(kv[j / 4][j % 4]));
      Vs[r * LDV + col + j] = M(float(vv[j / 4][j % 4]));
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  simdgroup_float8x8 scores[BK / 8];
  for (int kb8 = 0; kb8 < BK / 8; ++kb8) {
    scores[kb8] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    for (int db = 0; db < D / 8; ++db) {
      simdgroup_matrix<M, 8, 8> k_frag;
      simdgroup_load(k_frag, Ks + db * 8 * LDK + kb8 * 8, LDK);
      simdgroup_multiply_accumulate(scores[kb8], q_frag[db], k_frag, scores[kb8]);
    }
  }
  float tile_max = -INFINITY;
  for (int kb8 = 0; kb8 < BK / 8; ++kb8) {
    for (int e = 0; e < 2; ++e) {
      const int key = k0i + kb8 * 8 + fn + e;
      bool visible = false;
      if (row_ok && key < kend) {
        const int diff = (n + int(fm)) - key;
        if (IS_CAUSAL == 1) {
          visible = (diff >= 0 && diff < window);
        } else if (IS_CAUSAL >= 2) {
          visible = (abs(diff) < window) && (int(fm) >= IS_CAUSAL || key < n + IS_CAUSAL);
        } else {
          visible = (abs(diff) < window);
        }
      }
      const float s = visible ? scores[kb8].thread_elements()[e] * qscale : -INFINITY;
      scores[kb8].thread_elements()[e] = s;
      tile_max = max(tile_max, s);
    }
  }
  tile_max = max(tile_max, simd_shuffle_xor(tile_max, 1));
  tile_max = max(tile_max, simd_shuffle_xor(tile_max, 8));
  const float new_max = max(row_max, tile_max);
  const float factor = fast::exp2(row_max - new_max);
  float tile_sum = 0.0f;
  simdgroup_matrix<M, 8, 8> probs[BK / 8];
  for (int kb8 = 0; kb8 < BK / 8; ++kb8) {
    for (int e = 0; e < 2; ++e) {
      const float p = fast::exp2(scores[kb8].thread_elements()[e] - new_max);
      probs[kb8].thread_elements()[e] = M(p);
      tile_sum += p;
    }
  }
  tile_sum += simd_shuffle_xor(tile_sum, 1);
  tile_sum += simd_shuffle_xor(tile_sum, 8);
  row_sum = row_sum * factor + tile_sum;
  row_max = new_max;
  for (int db = 0; db < D / 8; ++db) {
    acc[db].thread_elements()[0] *= factor;
    acc[db].thread_elements()[1] *= factor;
    for (int kb8 = 0; kb8 < BK / 8; ++kb8) {
      simdgroup_matrix<M, 8, 8> v_frag;
      simdgroup_load(v_frag, Vs + kb8 * 8 * LDV + db * 8, LDV);
      simdgroup_multiply_accumulate(acc[db], probs[kb8], v_frag, acc[db]);
    }
  }
}
