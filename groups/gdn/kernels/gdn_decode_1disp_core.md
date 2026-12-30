# gdn_decode_1disp_core

`GdnDecode1DispCore` runs the single-token (`TL == 1`) HINT linear GDN decode step + per-head `RMSNorm(128) * norm_w * sigmoid(z)` + SplitMix64 LUT + 256-point FWHT in one Metal 4.0 compute dispatch. Restored for `TL == 1` from `db72ef09^` (`turbonax#183` measured 2-dispatch `split4_tl1` `+11.3%` slower at `TL == 1` on M5 Ultra).

## Graph

Single graph `gdn_decode_1disp_tl1_fwht256_rot_bf16` in `groups/gdn/src/unified_graphs.zig` (`.mlx_safe`, static FC specialization on all 7 scalar parameters: `qs_stride`, `ab_stride`, `a_off`, `b_off`, `z_off`, `z_stride`, `eps_bits`).

## Dispatch

| Item | Value |
|---|---|
| Grid | `(1, 16, 1)` (`HV / 2 = 16` threadgroups, 2 heads/TG = 1 FWHT-256 block) |
| Threadgroup | `(32, 32, 1)` = 1024 threads (32 simdgroups, 8 `DV` rows/SG) |
| Threadgroup memory | `1,040 B` (`q[128]`, `k[128]`, `v[256]`, `g[2]`, `b[2]`), 2 barriers |
| Intermediate `y_out` | None (`y` hands off in `smem.v_smem[256]`) |
| In-place safety | `state_out == state_in` allowed (disjoint per-SG `(hv_idx, dv_row)`); `conv_out` and `x_rot` non-aliasing |
| Exactness | 0-ULP identical to `GdnStepSplit4Core(TL=1)` + `GdnNormGateUnifiedCore(.fwht256_rot)` under `.mlx_safe`, including non-finite inputs |
