# qsa_attn_gate_mul_quant_core

`QsaAttnGateMulQuantPrefillCore` applies the attention output gate, a seeded sign flip, a 256-point Walsh-Hadamard transform (FWHT) and INT8 row quantization in one kernel. It reads the untransposed attention output `attn_out [1, 16, M, 256]` bf16 and the gate half of `q_proj`, and writes the `o_proj` input `xq [M, 4096]` int8 with one scale per head row `xs [16, M]` f32. It runs after prefill attention when the next matmul reads INT8 activations. The file also holds the loader (`AttnGateMulLoader`) and the store (`AttnQuantI8Store`).

## Graph

Example graph: `qsa_attn_gate_mul_quant_prefill_bf16` (`groups/qsa/src/graphs.zig:1246`), which serves the recorded dispatch rows L215 (`Q_STRIDE` 9856) and L729 (`Q_STRIDE` 8192). It is a `MapCore` with an `in` chain (loader, then the shared `Fwht256TransformHook` from `nax_int8/fwht256_row_core.qkh.hpp`) and a `store` node.

```mermaid
flowchart LR
  subgraph G["graph qsa_attn_gate_mul_quant_prefill_bf16"]
    in_s["in slot<br/>AttnGateMulLoader"]
    in_h["in epilogue<br/>Fwht256TransformHook"]
    core["QsaAttnGateMulQuantPrefillCore<br/>MapCore"]
    st["store slot<br/>AttnQuantI8Store"]
    in_s --> in_h
    in_h --> core
    core --> st
  end
  attn["attn_out bf16 [1, 16, M, 256]"] --> in_s
  qp["q_proj bf16 [M, q_stride]"] --> in_s
  st --> xq["xq int8 [M, 4096]"]
  st --> xs["xs f32 [16, M]"]
```

The core reads `attn_out` and `q_proj` through `Loader::load_and_gate8` and the hook's `apply_sign_mask8` / `fwht256_scaled` (template `kMaxK = 4096`), then writes through `Store::store_q8_and_scale`; the slot `apply()` functions are not used on the hot path.

## Inputs and outputs

| Buffer | Type | Shape | Layout |
|---|---|---|---|
| `attn_out` | bf16 | `[1, 16, M, 256]` | Row-contiguous, read-only, 8B aligned; element at `((h * M + m) * 256 + k_local)`. |
| `q_proj` | bf16 | `[M, q_stride]` | Row-contiguous, read-only, 8B aligned; `q_stride` is 8192 (unjoined `q_proj`) or 9856 (joined `qkvi`). Gate at `m * q_stride + h * 512 + 256 + k_local`. |
| `xq` | int8 | `[M, 4096]` | Row-contiguous, written, 4B aligned; element at `m * 4096 + h * 256 + k_local`. |
| `xs` | f32 | `[16, M]` | Row-contiguous, written, 4B aligned; `xs[h * M + m]`, written by lane 0. |

`AttnGateMulQuantPrefillParams` (`groups/qsa/src/graphs.zig:2315`) holds `m_rows` (M) and `q_stride` (u32).

## Parts that can be swapped

| Slot | What a part must provide | Owner of the list |
|---|---|---|
| `in` | Source loader over `attn_out`, `q_proj`, then one epilogue hook (`Fwht256TransformHook`, no extra operands). | `groups/qsa/src/graphs.zig` (`MAP_SLOTS_QSA`, `node_qsa_attn_gate_mul_loader`, `node_qsa_fwht256_hook`) |
| `store` | Store hook with outputs `xq` (i8) and `xs` (f32), with `store_q8_and_scale`. | Same file (`node_qsa_attn_quant_i8_store`) |

## Dispatch

- Grid: `(16, ceilDiv(M, 8), 1)` threadgroups; threadgroup id x picks head `h`; inside a threadgroup simdgroup `sgid` handles row `m = tgid.y * 8 + sgid`, so 8 simdgroups cover 8 rows. Threadgroup: `(256, 1, 1)`.
- Threadgroup memory: 0. No barriers and no threadgroup memory; the row maximum uses `simd_max`. The 256-point transform is done by the 32 lanes (8 values each) with 5 `simd_shuffle_xor` stages.
- Template constants: only the hook's call-time `apply_sign_mask8<4096>`. No function constants. Kernel params: `m_rows`, `q_stride`. The generator prepends the sign-mask header (`tnx_sign_mask8_lut`) because `fwht256_row_core.qkh.hpp` in the graph names `tnx_sign_mask8`.
- Chips: Metal 4.0 (`__METAL_VERSION__ >= 400`). The dispatch refuses non-Metal devices and a PSO with SIMD width != 32 or fewer than 256 threads per threadgroup.
- Zig dispatch: `encodeAttnGateMulQuantPrefill` in `groups/qsa/src/attn_prefill_epilogue.zig` (`ATTN_GATE_MUL_QUANT_CONTRACT`).

## Exactness

- Math mode: `mlx_safe` (served rows `tnx_attn_gate_mul_quant_prefill`).
- Gate: `float(a) * fast::divide(1, 1 + fast::exp(-float(g)))`.
- Sign flip: one bit of the 32-bit word `tnx_sign_mask8_lut(k_global)` negates each of the 8 values (`k_global = h * 256 + lane * 8`); `4096 <= 16384` takes the single-word path.
- Transform: `fwht256_scaled`: 3 local radix-2 stages over the 8 values, 5 `simd_shuffle_xor` stages over the 32 lanes, then multiply by `1 / sqrt(256)` (`0x3D800000`).
- Quant: `amax` is `simd_max` over the 256 values of the head row; `sv = max(precise::divide(amax, 127), 1e-20)`; `inv = precise::divide(1, sv)`; each value is `clamp(fast::rint(v * inv), -127, 127)` as char; `xs[h, m] = sv`.
- The file header states 0-ULP equivalence with the verbatim `src/qwen4/epilogue.metal` (`EPI_MODE == 4`, `EPIQ_FAST == 0`).

## Tests

- `qsa/attn_prefill_epilogue: contract accepts L215/L729 q_strides and refuses bad shapes` in `groups/qsa/src/attn_prefill_epilogue.zig`.
- Rows L215 and L729 of `gpu-prefill-shared-attn-parity: L129 dense_stage1 + L215/L729 attn_gate_mul_quant + L267 attn_prefill_qkv_prep_quant 0-ULP + mutant` and `gpu-prefill-shared-attn-abba: L129 + L215/L729 + L267 0-ULP + paired A/B/B/A` in `tests/gpu_prefill_shared_attn_gate.zig` (0-ULP against the verbatim kernel, mutant `L215_sigmoid_sign`, paired timing).
- Zero-overhead proof 36 in `tools/turbonax_air_check.zig` (`qsa_attn_gate_mul_quant_prefill_bf16`, with a mutant).

## Limits

- `M` must be 1..65536 (`MAX_M`); `attn_out` must be exactly `[1, 16, M, 256]`, `xq` `[M, 4096]`, `xs` `[16, M]`; `q_stride` must be 8192 or 9856.
- Refuses misaligned byte offsets (8B for `attn_out` and `q_proj`, 4B for `xq` and `xs`).
- Metal only; no fallback on other backends.
