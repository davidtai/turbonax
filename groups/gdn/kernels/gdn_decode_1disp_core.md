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

## M5 Ultra `PairedGate` Result (Not Taken)

Timed on `eigen-mac512-1` (`turbonax-hintopt-gdn-1disp-r1`, `head=185f2f08`, `gate=daeda9b7`, 64 cold layers `~140 MiB` >> 96 MiB SLC, serial per-layer barriers, FC-specialized served `qwen4` layout `served_64`, control `old vs copy` `+0.01%`):

| Arm | 64 layers (us) | Per layer (us) | Cost vs `old` | Verdict |
|---|---:|---:|---:|---|
| `old` (128-TG `GdnStepSplit4` + barrier + 16-TG `NormGateUnifiedRot`, FC) | `359.65` | `5.62` | baseline | **KEPT** |
| `d1d_verb` (16-TG verbatim `db72ef09^` 1-dispatch, `sgid < 2`, FC) | — | — | **`+6.18%`** | SLOWER (not taken) |
| `d1d_ovl` (16-TG 1-dispatch + cleanup `(b)` `sgid == 4, 5`, FC) | — | — | **`+2.38%`** | SLOWER (not taken) |

Conclusion: under cold DRAM (`128 MiB` state >> 96 MiB SLC) with FC specialization, saturating all 80 M5 Ultra cores (`128 TGs`) beats 16-TG single-dispatch fusion at `TL == 1`. Kept on branch `feat/gdn-decode-1disp-tl1` for record; no PR opened.
