# gdn_decode_1disp_core

`GdnDecode1DispCore` runs the single-token (`TL == 1`) HINT linear GDN decode step + per-head `RMSNorm(128) * norm_w * sigmoid(z)` + SplitMix64 LUT + 256-point FWHT in one Metal 4.0 compute dispatch. Restored for `TL == 1` from `db72ef09^` (which removed 95 legacy kernels in a bulk cleanup; `turbonax#183` measured 2-dispatch `split4_tl1` `+11.3%` slower at `TL == 1` on M5 Ultra) with Stage-2 A/B decay/beta overlapped on idle simdgroups `sgid == 4, 5`.

## Graph

Single graph `gdn_decode_1disp_tl1_fwht256_rot_bf16` in `groups/gdn/src/unified_graphs.zig` (`.mlx_safe`, static FC specialization on all 7 scalar parameters: `qs_stride`, `ab_stride`, `a_off`, `b_off`, `z_off`, `z_stride`, `eps_bits`). Registered in `gdn_unified.allServedBundles()` for AOT `.metallib` capture.

## Dispatch

| Item | Value |
|---|---|
| Grid | `(1, 16, 1)` (`HV / 2 = 16` threadgroups, 2 heads/TG = 1 FWHT-256 block) |
| Threadgroup | `(32, 32, 1)` = 1024 threads (32 simdgroups, 8 `DV` rows/SG; Stage 2 on `sgid == 4, 5`) |
| Threadgroup memory | `1,040 B` (`q[128]`, `k[128]`, `v[256]`, `g[2]`, `b[2]`), 2 barriers |
| Intermediate `y_out` | None (`y` hands off in `smem.v_smem[256]`) |
| Route policy | `gdn_unified.selectDecodeRoute(tl, epilogue)`: `TL == 1` + `.fwht256_rot` -> `.decode_1disp_tl1_fwht256_rot` (`needs_y_scratch = false`); `TL >= 2` or `.bf16` -> `.step_split4_2disp` |
| Fail-closed FC | `encodeDecode1DispTl1Fc` / `encodeDecodeRouteFc` look up via `cache.requireBundleFc` (`error.PipelineNotPrepared` on miss; zero JIT) and validate kernel ID + occupancy floor inside `fc_pipeline.bindChecked` before binding |
| Shared math | Calls `GdnStepSplit4Core::{conv_silu_qk_elem, conv_silu_elem, compute_gate<false>, step_row<false>}` and `GdnNormGateUnifiedCore::fwht256_block_norm_gate_sign<false>` directly (zero duplicated arithmetic) |
| In-place safety | `state_out == state_in` allowed (disjoint per-SG `(hv_idx, dv_row)`); `conv_out` and `x_rot` non-aliasing |
| Exactness | 0-ULP identical to `GdnStepSplit4Core(TL=1)` + `GdnNormGateUnifiedCore(.fwht256_rot)` under `.mlx_safe`, including non-finite inputs |

## M5 Ultra `PairedGate` Results

1. **Isolated 64-layer gate (`turbonax-hintopt-gdn-1disp-r1`, `eigen-mac512-1`, control `+0.01%`, 140 MiB cold DRAM):**
   - `d1d_verb` (verbatim `sgid < 2`): `+6.18%` vs 2-dispatch `GdnStepSplit4 + NormGateUnifiedRot`.
   - `d1d_ovl` (overlapped `sgid == 4, 5`): **`+2.38%`** (`-3.8` pts faster than verbatim).
2. **Whole served GDN+MoE layer (`chain-r3` & `chain-r4`, `eigen-mac512-2`, 8 chained cold layers `>450 MiB >> 96 MiB` SLC):**
   - `chain-r3` (4 procs): adding `d1d_ovl` on top of `#331` + `4b` improved the whole layer from `-6.4%..-7.4%` to **`-8.3%..-9.3%`** (`~-2.0%` whole-layer gain by eliminating 1 dispatch + 1 `memoryBarrierBuffers()` wait in the critical path).
   - `chain-r4` (**VALID**, control `+0.02%`): full stack (`#331` + `d1d_ovl` + `#334` + `4b`) reduced the whole layer from `134.50 us` to **`117.62 us` (`-12.55%`, `-0.506 ms/tok` over 30 layers)**, 0-ULP bit-identical across all 8 chained layers (`3,425,912` bytes checked, `0` differ).
