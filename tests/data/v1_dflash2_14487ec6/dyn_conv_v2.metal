const int B = x_shape[0];
const int LB = x_shape[1];
const int bi = int(thread_position_in_grid.y);
const uint j = thread_position_in_grid.x;
if (bi >= B || j >= uint(LB * H)) return;
const int pos = int(j) / H, c = int(j) % H;
const int t = bi * LB + pos;
const uint i = uint(t * H + c);
const int G = H / GS;
const int g = c / GS;
float acc = (STAGE == 1) ? float(res[i]) : 0.0f;
for (int tap = 0; tap < KS; ++tap) {
  const float v = (pos >= tap) ? float(x[(t - tap) * H + c]) : 0.0f;
  const float b = float(base[(STAGE * KS + tap) * H + c]);
  const float d = float(dyn_flat[((t * 2 + STAGE) * KS + tap) * G + g]);
  acc += b * v + d * v;
}
y[i] = T(acc);
