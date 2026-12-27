# nax_int8_f5b_common

Shared Metal 4.0 header for Package E F5b DeepSeek Q2-G64 LM-head kernels (no standalone core or graph of its own). It includes `nax_int8/nax_int8_f5a_common.qkh.hpp` and is included by `nax_int8/nax_int8_f5b_q2_ext.qkh.hpp`, which supplies the `.in`-slot loaders for all 10 F5b graphs in `groups/nax_int8/src/f5b_graphs.zig` (stores and cores come from `q2_lm_head_core.qkh.hpp`).

## Graph relationship

```mermaid
flowchart LR
  f5a["nax_int8_f5a_common.qkh.hpp<br/>FCs 205..216"]
  f5b["nax_int8_f5b_common.qkh.hpp<br/>FCs 217..226 + q2/softcap helpers"]
  ext["nax_int8_f5b_q2_ext.qkh.hpp<br/>STEP 15 & STEP 17 ext loaders"]
  core["q2_lm_head_core.qkh.hpp<br/>Q2G64GemvTop32Core / Q2Top32RerankBlkCore"]
  f5a --> f5b --> ext --> core
```

## Function constants and helpers

Seven Metal function constants (indices `217..226`, disjoint from `quant 0..5`, `dense_int8 100..111`, `nax_int8_f5a_moe 200..204`, and `nax_int8_f5a_common 205..216`):

| FC index | Constant | Purpose |
|---|---|---|
| 217 | `tnx_fc_lmh_vocab` | Active vocabulary size. |
| 218 | `tnx_fc_lmh_num_tgs` | Pass-1 threadgroup count. |
| 220 | `tnx_fc_lmh_has_mask` | Enables optional token mask check. |
| 221 | `tnx_fc_lmh_out_dt` | Output rounding dtype (`0 = bf16, 1 = f16, 2 = f32`). |
| 223 | `tnx_fc_lmh_topk_p1` | Pass-1 candidates emitted per TG. |
| 224 | `tnx_fc_lmh_topk1` | Single-candidate (`top_k == 1`) fast path toggle. |
| 226 | `tnx_fc_lmh_has_softcap` | `0 = none` (dead-code-eliminates `tanh`), `1 = softcap`. |

Helpers in `namespace qs_hooks` (Metal 4.0):
- `tnx_lmh_imin(int a, int b)` — branchless integer minimum.
- `tnx_lmh_isfinite(float x)` — `#131`-compliant finite predicate (`(as_type<uint>(x) & 0x7f800000u) != 0x7f800000u`).
- `tnx_q2_decode16(uint uv, half4& h0..h3)` — single-owner 16-weight 2-bit unpack via `0x6400u` mask minus `1024.0h`.
- `tnx_lmh_round_cap(raw_acc, out_dt_code, has_softcap, cap_bits, inv_cap_bits)` — exact v1 LM-head dtype rounding (`bf16`/`f16`/`f32`) plus FC-gated `cap * metal::precise::tanh(v * inv_cap)`.

## Exactness, dispatch, and tests

- Bound by `groups/nax_int8/src/f5b_dispatch.zig` (`lmhS15FnConstants`, `lmhS17FnConstants`, `encodeLmhS15{,WithPso}`, `encodeLmhS17{,WithPso}`).
- Math mode: `mlx_safe`. Zero threadgroup memory in this header. Metal 4.0 only.
- Tests: `tests/f5b_lmhead_refusal_test.zig` (`turbonax-f5b-refusal-test`), `tests/gpu_f5b_lmhead_gate.zig` (`zig build gpu-f5b-lmhead-parity`, `zig build gpu-f5b-lmhead-gate`), and `tools/turbonax_air_check.zig`.
