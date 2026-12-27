# q4_decode_word8

`q4_decode_word8.qkh.hpp` holds one helper function, not a kernel. `qs_q4_decode_word8<OutVecT>(uv, q4_mask_h, q4_bias_h)` splits one packed `uint` of eight 4-bit values into two 4-element vectors, returned as `qs_q4_word8_pair<OutVecT>` (`lo` holds nibbles 0 to 3, `hi` holds nibbles 4 to 7). It ORs each nibble into the mantissa of the half value 1024.0 (bits `0x6400`), reinterprets the result as `half4`, subtracts `1024.0h`, and converts to `OutVecT`. Two cores share it. The same nibble decode is also written out inline in `nax_bf16_mlx_affine_loaders.qkh.hpp`.

## Cores and graphs that include it

| Core | Header | `OutVecT` | Graphs |
|---|---|---|---|
| `Q4G64RowInvariantGemvCore` (through `qs_q4ri_word8`) | `groups/nax_bf16/kernels/nax_bf16_q4_row_invariant_core.qkh.hpp` | `metal::float4` | `nax_bf16_q4_g64_row_inv_bf16`, `nax_bf16_q4_g64_row_inv_f16`, `nax_bf16_q4_g64_row_inv_f32` (`makeQ4RowInvGraph` in `groups/nax_bf16/src/oq4e_graphs.zig`) |
| `Hint8Q4G64AffineGemvCore` | `groups/nax_int8/kernels/nax_int8_f5a_decode_core.qkh.hpp` | `half4` | `nax_int8_f5a_s18_q4aff_stg_bf16_bf16_bf16` (`groups/nax_int8/src/f5a_graphs.zig`) |

Both headers include it with `#include "nax_bf16/q4_decode_word8.qkh.hpp"`. Both pass `q4_mask_h = ushort4(0x6400u)` and `q4_bias_h = half4(1024.0h)`.

```mermaid
flowchart LR
  subgraph G["graph nax_bf16_q4_g64_row_inv_bf16"]
    src["x_in, scales, biases"]
    wq["w_q"]
    in1["in slot<br/>Q4RowInvActBf16Loader"]
    c1["Q4G64RowInvariantGemvCore<br/>qs_q4ri_accum32 -> qs_q4ri_word8<br/>-> qs_q4_decode_word8&lt;float4&gt;"]
    st1["store slot<br/>Q4RowInvStoreBf16"]
    out1["y_out"]
    src --> in1 --> c1
    wq --> c1
    c1 --> st1 --> out1
  end
```

## Inputs and outputs

| Argument | Type | Notes |
|---|---|---|
| `uv` | `uint` | Eight nibbles, LSB first: nibble `j` is `(uv >> 4j) & 0xF` |
| `q4_mask_h` | `ushort4` | Callers pass `0x6400`, the bits of `1024.0h` |
| `q4_bias_h` | `half4` | Callers pass `1024.0h` |
| return | `qs_q4_word8_pair<OutVecT>` | `lo` = nibbles 0 to 3, `hi` = nibbles 4 to 7, each value 0 to 15 |

The helper returns the raw quantized value `q`. The caller applies the scale and bias. In `Q4G64RowInvariantGemvCore`, `qs_q4ri_word8` adds `x * q` to `dp` and `x` to `xs`, and `qs_q4ri_accum32` then computes `acc = fma(d, ws, fma(sx, wb, acc))` per 32 values.

## Parts that can be swapped

None. `OutVecT` is a template parameter; it must be constructible from `half4`.

## Used by

- The two cores above inline it. It has no launch, grid or SMEM of its own.
- Zig dispatchers of those cores: `encode`, `encodeFc` and `prewarmQ4RowInvFc` in `groups/nax_bf16/src/q4_row_inv_dispatch.zig`; `encodeQ4AffineS18` and `encodeQ4AffineS18WithPso` in `groups/nax_int8/src/f5a_dispatch.zig`.
- Compiled only under `__METAL_VERSION__`.

## Callers

- `Q4G64RowInvariantGemvCore` (dispatchers `encode` `groups/nax_bf16/src/q4_row_inv_dispatch.zig:247`, `encodeFc` `:258`, `prewarmQ4RowInvFc` `:169`):
  - turbonax production: none. `groups/nax_bf16/src/root.zig:23`, `:24` re-export `prewarmQ4RowInvFc` and `encodeQ4RowInvFc`.
  - qwen4 production: `src/shared/fc_dispatch.zig:123`, `:124`, `:130`, `:131` in `encodeQ4RowInv`, which `src/shared/linear_dispatch.zig:250` and `:283` call from `encodeLinear`; `src/metal_executor.zig:570` (`warmModelFixedFcPipelines`, prewarm).
  - qwen4 `src/routes/gpu_step.zig:617`, `:699` are in `executeOq4eSingleCmdBufStep`, which only `tests/gpu_qwen4_model_parity_test.zig:1009` calls.
  - turbonax tests: `tests/gpu_fn_const_parity.zig:596`, `:604`, `:609`, `:616`.
  - qwen4 tests: `tests/gpu_fc_prewarm_test.zig:596` (`encodeFc`) and `tests/gpu_qwen4_model_parity_test.zig:6216` (`encode`).
- `Hint8Q4G64AffineGemvCore` (dispatchers `encodeQ4AffineS18` `groups/nax_int8/src/f5a_dispatch.zig:1168`, `encodeQ4AffineS18WithPso` `:1134`): No caller outside tests in turbonax main 9bf0231f or qwen4 e7d3741f. turbonax tests: `tests/gpu_f5a_gemv_moe_gate.zig:752`, `:1019`, `:1035`, `:1368`.

## Exactness

- Exact for every nibble. `0x6400 | q` is the half value `1024 + q`, because the spacing of half values from 1024 to 2048 is 1.0. `(1024 + q) - 1024 = q` is exact in half, and converting 0 to 15 to `float` or `half` is exact.
- No rounding, so the result does not depend on the math mode.

## Tests

No test of its own. The cores that use it are tested by:

- `gpu-fn-const-parity: live Metal 0-ULP parity, fail-closed refusal, and zero request compile (Tier 1 + Tier 2)` in `tests/gpu_fn_const_parity.zig` (`Q4G64RowInvariantGemvCore` at `M = 1` and `M = 8`, per the file header).
- `gpu-f5a-parity: 3. hint8_decode STEP 3, 11, 18 (all 4 shipped graphs)` in `tests/gpu_f5a_gemv_moe_gate.zig` (STEP 18 is `Hint8Q4G64AffineGemvCore`).

## Limits

- Correct only with `q4_mask_h = 0x6400` and `q4_bias_h = 1024.0h`. The helper does not check its arguments.
- Unsigned 4-bit values only (0 to 15).
- Metal only (`#if defined(__METAL_VERSION__)`).
