# gdn_step_unified_core

`GdnStepSplit4Core` is the unified 4-way DV-split (128-TG) Metal 4.0 KGDAG core for GatedDeltaNet (GDN) BF16-state decode and speculative verify (`TL = 1..8`). It unifies plain decode (`Mode 0`), linear verify with fused `x_in @ w_ab` (`Mode 1`), and DFlash2 branching-tree verify with zero-alloca SSA parent state snapshots (`TreeKeptBank`, `Mode 2`) under a single `QsReductionOrder::kGdn32LaneFloat4SimdSum` reduction order so `TL = 2..8` matches `TL = 1` bit-for-bit (0-ULP).

## Graphs

Fifteen graphs in `groups/gdn/src/unified_graphs.zig` (all binding `.store = GdnStepSplit4YStore`):

- **Mode 0 (`DecodeLinear`, precomputed `a_in`/`b_in`, 2 graphs):** `gdn_step_split4_dec_bf16_tl{1,8}` (`.in = GdnStepSplit4DecBf16Tl{1,8}Loader`, SMEM `592 / 4672 B`).
- **Mode 1 (`VerifyFusedAbLinear`, read-only live state, 7 graphs):** `gdn_step_split4_ver_lin_bf16_tl{2..8}` (`.in = GdnStepSplit4VerLinBf16Tl{2..8}Loader`, SMEM `1232..4736 B`).
- **Mode 2 (`VerifyFusedAbTree`, branching tree with `parents`, 6 graphs):** `gdn_step_split4_ver_tree_bf16_tl{3..8}` (`.in = GdnStepSplit4VerTreeBf16Tl{3..8}Loader`, SMEM `1824..4736 B`).

```mermaid
flowchart LR
  subgraph G["GdnStepSplit4Core (15 graphs: Dec / VerLin / VerTree)"]
    inb["qkv, conv_state, state_in, conv_w,<br/>a_log, dt_bias, q_scale, k_scale<br/>+ (a_in, b_in) or (x_in, w_ab [, parents])"]
    ld["in slot<br/>GdnStepSplit4{Dec,VerLin,VerTree}Bf16Tl*Loader"]
    core["GdnStepSplit4Core<br/>Grid (4, 32, B), TG (32, 8, 1)"]
    st["store slot<br/>GdnStepSplit4YStore"]
    outb["y_out BF16 [B, TL, 32, 128]<br/>+ Mode 0/1: conv_out, state_out<br/>+ Mode 1/2: pk, pv, pg, conv_in"]
    inb --> ld --> core --> st --> outb
  end
```

## Inputs and outputs

- **Mode 0 (`DecodeLinear`):** RO slots `0..9` (`qkv, a_in, b_in, conv_state, state_in, conv_w, a_log, dt_bias, q_scale, k_scale`, all BF16); WO slots `10..12` (`y_out [B, TL, 32, 128]`, `conv_out [B, 3, 8192]`, `state_out [B, 32, 128, 128]`, in-place safe with `state_in`). Params `StepSplit4DecParams { qs_stride, ab_stride, a_off, b_off }` specialized via `withFnConstParams` (`STEP_DEC_FN_CONSTS`).
- **Mode 1 (`VerifyFusedAbLinear`):** RO slots `0..9` (`qkv, x_in, w_ab, conv_state, state_in, conv_w, a_log, dt_bias, q_scale, k_scale`, all BF16); WO slots `10..16` (`y_out`, `pk`, `pv`, `pg` FP32, `conv_in`, `conv_out`, `state_out`). Runtime params `StepSplit4VerParams { qs_stride, k_dim }`.
- **Mode 2 (`VerifyFusedAbTree`):** RO slots `0..10` (Mode 1 inputs + `parents` I32); WO slots `11..15` (`y_out`, `pk`, `pv`, `pg`, `conv_in`; live state is untouched). Runtime params `StepSplit4VerParams { qs_stride, k_dim }`.

## Dispatch

| Item | Value |
|---|---|
| Dispatcher | `groups/gdn/src/gdn_unified.zig`: `encodeStepSplit4Decode{,Fc,WithPso,2Disp}`, `encodeStepSplit4{VerifyLinear,VerifyTree}{,WithPso,2Disp}`, `prewarmStepSplit4DecFc` |
| Contracts | `STEP_SPLIT4_DEC_CONTRACT`, `STEP_SPLIT4_VER_LIN_CONTRACT`, `STEP_SPLIT4_VER_TREE_CONTRACT` |
| Grid | `(4, 32, B)` (`DV_SPLIT = 4, HV = 32` -> 128 TGs for `B = 1`) |
| Threadgroup | `(32, 8, 1)` = 256 threads (8 simdgroups, 4 DV rows/SG) |
| Threadgroup memory | `roundUp16(tl * 584)` (Dec) / `roundUp16(tl * 584 + 64)` (Ver) |

The `*2Disp` helpers chain Stage 1 (`GdnStepSplit4Core`) -> `enc.memoryBarrierBuffers()` -> Stage 2 (`GdnNormGateUnifiedCore`).

## Exactness and limits

- Math mode: `mlx_safe`. Zero LLVM AIR stack allocas (`allocas = 0`, including `TreeKeptBank<SlotVec, N>` for `TL - 2` tree snapshots).
- Enforces Rule 1 (`QsReductionOrder::kGdn32LaneFloat4SimdSum`) and Rule 2 (`TL in 1..8`, `B == 1`).
- Fixed geometry: `HK = 16, HV = 32, DK = 128, DV = 128, CONV_DIM = 8192, CONV_TAPS = 4, CONV_STATE_ROWS = 3`; `qs_stride in {8192, 12288}`.
- `stepDecBundle` refuses `.float32` state fail-closed (`error.InvalidDType`; oQ4e uses 1-dispatch `GdnOq4eDecodeStepCore`).
- Metal 4.0 only.

## Tests

- Host: `groups/gdn/src/gdn_unified.zig` (`gdn/unified_step_split4: ...`) and `tools/turbonax_air_check.zig`.
- GPU: `tests/gpu_gdn_unified_parity_gate.zig` (`zig build gpu-gdn-unified-parity`).
- GPU against the frozen v1 text, verify modes only: `tests/gpu_hint_verify_v1_gate.zig` (`zig build gpu-hint-verify-v1-parity`).
