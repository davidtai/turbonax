if (thread_position_in_grid.x != 0) return;
const int max_accept = params[0];
const int vocab = params[1];
int cur = 0;
int len = 1;
int ok = 1;
int nxt = want[0];
if (nxt < 0 || nxt >= vocab) ok = 0;
path[0] = 0;
while (ok != 0 && len - 1 < max_accept) {
  int found = -1;
  for (int c = cur + 1; c < W; ++c) {
    if (tree[W + c] == cur && tree[c] == nxt) { found = c; break; }
  }
  if (found < 0) break;
  if (tree[2 * W + found] != 0) break;
  if (len < P) path[len] = found;
  len += 1;
  cur = found;
  nxt = want[cur];
  if (nxt < 0 || nxt >= vocab) ok = 0;
}
if (len > P) ok = 0;
for (int i = len; i < P; ++i) path[i] = cur;
const int lc = len < P ? len : P;
info[0] = len;
info[1] = cur;
info[2] = nxt;
info[3] = ok;
const int window = params[8];
const int cur_ctx_len = params[11];
const int total_len = cur_ctx_len + lc;
const int drop = total_len > window ? (total_len - window) : 0;
const int next_ctx_len = total_len < window ? total_len : window;
const int next_skip = next_ctx_len >= window ? 1 : 0;
const int next_eff = next_ctx_len - next_skip;
pos[0] = params[2] + len;
meta[0] = (params[3] + drop + next_skip) % params[4];
meta[1] = next_eff;
meta[2] = params[4];
meta[3] = params[7];
meta[4] = window;
const int safe_nxt = (ok != 0) ? nxt : 0;
ids[0] = safe_nxt;
for (int i = 1; i < Q; ++i) ids[i] = params[9];
aid[0] = safe_nxt;
vidx[0] = (lc < params[10] ? lc : params[10]) - 1;
