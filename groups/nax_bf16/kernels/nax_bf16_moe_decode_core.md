# nax_bf16_moe_decode_core

`MlxAffineMoeDecodeGateUpCore` (Launch 1) and `MlxAffineMoeDecodeDownCombineCore` (Launch 2) implement 2-launch oQ4e MoE decode and verify (`M = 1..16`, `TOPK = 8`, routed `Q4-G64` + optional folded `Q8-G128` shared expert and `Q8-G64`/BF16 shared gate) with 0-ULP bit-exact parity against Stock MLX 0.33.0.

## Graphs

Eleven graphs in `groups/nax_bf16/src/moe_decode_graphs.zig`:

- **Launch 1 (`MlxAffineMoeDecodeGateUpCore` / `MlxAffineMoeDecodeGateUpM4Core`, 0 B SMEM, `.in = QsChain(MlxAffineQ4G64WeightLoader -> Shared)`, `.store = QsChain(MlxMoeDecodeSwigluStore -> Gate)`):**
  - `nax_bf16_moe_dec_gu_q4g64_sh_q8g128_g_q8g64_bf16` (`M < MULTI_ROW_SHARED_MIN_M`, lean single-row PSO)
  - `nax_bf16_moe_dec_gu_q4g64_sh_q8g128_g_q8g64_m4_bf16` (`M >= MULTI_ROW_SHARED_MIN_M`, 4-row shared PSO)
  - `nax_bf16_moe_dec_gu_q4g64_sh_q8g128_g_bf16_bf16` (`M < MULTI_ROW_SHARED_MIN_M`, lean single-row PSO)
  - `nax_bf16_moe_dec_gu_q4g64_sh_q8g128_g_bf16_m4_bf16` (`M >= MULTI_ROW_SHARED_MIN_M`, 4-row shared PSO)
  - `nax_bf16_moe_dec_gu_q4g64_routed_bf16` (external shared & gate, all `M`)
- **Launch 2 (`MlxAffineMoeDecodeDownCombineCore`, `.in = QsChain(MlxAffineQ4G64WeightLoader -> Shared)`, `.store = QsChain(CombineStore -> Policy)`):**
  - `nax_bf16_moe_dec_dn_q4g64_fast_sh_q8g128_rps{2,4}_bf16` (SMEM `48 / 80 B`)
  - `nax_bf16_moe_dec_dn_q4g64_fast_ext_rps{2,4}_bf16` (SMEM `32 / 64 B`)
  - `nax_bf16_moe_dec_dn_q4g64_gen_sh_q8g128_rps{2,4}_bf16` (SMEM `48 / 80 B`)

```mermaid
flowchart LR
  subgraph L1["Launch 1: MlxAffineMoeDecodeGateUpCore / M4Core (5 graphs)"]
    x1["x_in BF16 [M, K], rhs U32 [M, 8]<br/>routed Q4-G64 + optional shared Q8-G128 & gate"]
    in1["in slot<br/>MlxAffineQ4G64WeightLoader -> SharedLoader"]
    c1["MlxAffineMoeDecodeGateUpCore / M4Core<br/>TG (32, 2, 1), 0 B SMEM"]
    st1["store slot<br/>MlxMoeDecodeSwigluStore -> GateLoader"]
    y1["y_out BF16 [M, stride]"]
    x1 --> in1 --> c1 --> st1 --> y1
  end
  subgraph L2["Launch 2: MlxAffineMoeDecodeDownCombineCore (6 graphs)"]
    x2["x_in BF16 [M, stride], rhs, scores<br/>routed Q4-G64 + shared down / external sh_in"]
    in2["in slot<br/>MlxAffineQ4G64WeightLoader -> SharedDownLoader"]
    c2["MlxAffineMoeDecodeDownCombineCore<br/>TG (32, 8 or 9, 1)"]
    st2["store slot<br/>CombineStore -> Policy (rps2/rps4)"]
    y2["y_out BF16 [M, N]"]
    x2 --> in2 --> c2 --> st2 --> y2
  end
```

## Inputs and outputs

- **Launch 1:** Core RO `x_in (bf16 [M, K])`, `rhs (u32 [M, 8])`; routed RO `w_q (u32)`, `w_scales (bf16)`, `w_biases (bf16)`; optional shared RO `sg_w_{q,scales,biases}`, `su_w_{q,scales,biases}`; optional gate RO `g_w_{q,scales,biases}` or `g_w (bf16 [1, K])`; store WO `y_out (bf16 [M, stride])` where `stride = topk * ni + ns + 1` (folded) or `topk * ni` (external). Params `MoeDecodeGateUpParams { m_dim, k_dim, ni_dim, ns_dim, topk, num_experts }` (slot 15 for folded Q8-G64).
- **Launch 2:** Core RO `x_in (bf16 [M, stride])`, `rhs (u32 [M, 8])`, `scores (bf16 [M, 8])`; routed RO `w_q`, `w_scales`, `w_biases`; optional folded shared RO `sd_w_{q,scales,biases}` OR external RO `sh_in (bf16 [M, N])`, `sg_logit (bf16 [M])`; store WO `y_out (bf16 [M, N])`. Params `MoeDecodeDownParams { m_dim, k_dim, ks_dim, n_dim, num_experts }` (slot 10 for folded). No Metal function constants.

## Dispatch

- Dispatcher (`groups/nax_bf16/src/moe_decode_dispatch.zig`): `useMultiRowSharedM4`, `encodeGateUp{,WithPso}` (`GATE_UP_CONTRACT`), `encodeDownCombine{,WithPso}` (`DOWN_CONTRACT`), `allServedBundles`, `scratchStride`, `downRowsPerSimdgroup`.
- Launch 1: single-owner border `useMultiRowSharedM4(m)` (`m >= MULTI_ROW_SHARED_MIN_M`, default `4`). Below the border (or routed-only): grid `(1, total_blocks * M, 1)` where `total_blocks = (topk * ni) / 4 + (folded ? 1 + ns / 4 : 0)` on `MlxAffineMoeDecodeGateUpCore`. At or above the border (folded): grid `(1, shared_blocks * ceil(M / 4) + routed_blocks * M, 1)` on `MlxAffineMoeDecodeGateUpM4Core`. TG `(32, 2, 1)` (64 threads, `NSG = 2, RPS = 2`), SMEM `0 B`.
- Launch 2: grid `(1, (N / rps) * M, 1)` (`rps = 2` for `M = 1`, `rps = 4` for `M = 2..16`), TG `(32, npart, 1)` (`npart = 9` folded / `8` external -> `288 / 256` threads), SMEM `roundUp16(npart * rps * 2)` (`32..80 B`), 1 barrier.

## Exactness and limits

- Math mode: `mlx_safe`. Zero LLVM AIR stack allocas (`allocas = 0`).
- 0-ULP bit-exact vs Stock MLX 0.33.0 (`qmv_fast`/`qmv` + `Sigmoid<bfloat>` + `col_reduce_small`).
- Constraints: `M in 1..16`, `TOPK == 8`, `NI % 8 == 0` (Launch 1) & `NI % 64 == 0` (Launch 2; `fast` requires `NI % 512 == 0`), `K >= 512 && K % 512 == 0` (`K % 1024 == 0` for `Bf16Split8GateLoader`), `N % 8 == 0`, folded `NS >= 256 && NS % 256 == 0`.
- Metal 4.0 only.

## Tests

- Host: `groups/nax_bf16/src/moe_decode_dispatch.zig` (`host: moe_decode_dispatch valid plans and fail-closed refusals (M=1..16)`) and `tools/turbonax_air_check.zig`.
- GPU: `tests/gpu_oq4e_moe_decode_gate.zig` (`zig build gpu-oq4e-moe-decode-parity`, `zig build gpu-oq4e-moe-decode-speed`).
