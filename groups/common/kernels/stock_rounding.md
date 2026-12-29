# stock_rounding

`stock_rounding.qkh.hpp` holds `qs_hooks::QsStockRounding`, the one owner of the rounding points of Qwen4's stock model
(oMLX `qwen4_exp/language.py` on MLX 0.33.0). It has no graph of its own.

| Function | Value |
|---|---|
| `norm(x, inv, w, add)` | `bf16(x * inv * (add + w))`, one rounding, the scale in F32. `add` is 1 for a weight as stored, 0 for a weight that already holds `1 + w`. |
| `sigmoid_f32(x)` | MLX's sigmoid of an F32 value. The caller rounds after its own product. |
| `sigmoid_steps(x)` | MLX's `Sigmoid<bfloat>`, rounded to BF16 after each step. |

The caller computes `inv`. The order of the F32 sum behind it is the caller's own, so `inv` can differ from stock in
its last bits.

## Callers

- `groups/gdn/kernels/gdn_norm_gate_unified_core.qkh.hpp`
- `groups/hc/kernels/hc_affine_q8g64_prefill_norm_core.qkh.hpp`
- `groups/hc/kernels/ple_gate_norm_stock_core.qkh.hpp`
- `groups/qsa/kernels/qsa_prep_idx_q_core.qkh.hpp`
- `groups/qsa/kernels/qsa_pool_k_prep_with_tail_core.qkh.hpp`
- `groups/qsa/kernels/qsa_score_decode_core.qkh.hpp`
