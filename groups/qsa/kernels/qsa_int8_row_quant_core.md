# qsa_int8_row_quant_core

This file holds two symmetric per-row INT8 quantizers for BF16 rows and their two slot hooks. `Int8RowQuantCore` quantizes 128-wide rows (QSA index queries and pooled index keys). `Int8RowQuant256Core` quantizes 256-wide rows (attention queries). Each row gets one FP32 scale `max(amax, 1e-20) / 127` and INT8 values in `[-127, 127]`.

## Graph

Both graphs are built by `makeMapGraphConvert` in `groups/qsa/src/bf16_qsa_graphs.zig`: one `MapCore` with a loader in `in` and a store in `store`. Example, `int8_row_quant` (`graph_int8_row_quant`):

```mermaid
flowchart LR
  subgraph G1["graph int8_row_quant"]
    src["src bf16 [rows, 128]"]
    in1["in slot<br/>Int8RowQuantLoader"]
    c1["Int8RowQuantCore<br/>MapCore"]
    st1["store slot<br/>Int8RowQuantStore"]
    qo["q_out int8 [rows, 128]"]
    so["s_out f32 [rows]"]
    src --> in1 --> c1 --> st1 --> qo
    c1 --> so
  end
```

`int8_row_quant_d256` (`graph_int8_row_quant_d256`) uses `Int8RowQuant256Core` with the same two hooks and the same operands; rows are 256 wide.

The cores call `InHook::load_vec4` (4 `bfloat` values to `float4`) and `StoreHook::store_vec4` (one `char4`). They write `s_out` directly through the bindings. The `apply()` functions are not used on the Metal path.

## Inputs and outputs

| Buffer | Type | Shape | Notes |
|---|---|---|---|
| `src` | bf16 | rank 2 to 4, last dim 128 (`int8_row_quant`) or 256 (`int8_row_quant_d256`) | Row-contiguous, read-only. `rows` is the product of all dims but the last. |
| `q_out` | int8 | same shape as `src` | Row-contiguous, written. |
| `s_out` | f32 | rank 1 to 3, `rows` elements | Row-contiguous, written. One scale per row. |

Params: `Int8RowQuantParams { n_rows }`, 4 bytes (derived from `graph_int8_row_quant`; both dispatchers use it).

## Parts that can be swapped

| Slot | What a part must provide | Owner of the list |
|---|---|---|
| `in` | `load_vec4(b, off)` returning `float4` from `src` | `groups/qsa/src/bf16_qsa_graphs.zig` (`node_int8_row_quant_loader`) |
| `store` | `store_vec4(b, off, char4)` writing `q_out` | Same file (`node_int8_row_quant_store`) |

Both graphs share the same two nodes. The graph catalog is `INT8_GRAPHS` in the same file.

## Dispatch

- Both cores: grid `(ceil(n_rows / 8), 1, 1)`, threadgroup `(256, 1, 1)` (8 simdgroups, one row per simdgroup), 0 bytes SMEM. `Int8RowQuantCore` handles 4 values per lane; `Int8RowQuant256Core` handles 8 values per lane as two `float4` loads.
- Zig dispatchers: `encodeInt8RowQuant` and `encodeInt8RowQuantD256` in `groups/qsa/src/int8_row_quant.zig` (exported as `qsa.int8` by `groups/qsa/src/root.zig`). Each validates its `op_contract` (`INT8_ROW_QUANT_CONTRACT`, `INT8_ROW_QUANT_D256_CONTRACT`), compiles the bundle and checks the PSO with `validatePsoOccupancy` before it binds.
- Chips: Metal only. NAX is not required.

## Callers

Production, qwen4 e7d3741f, all in `encodeForwardStepIntoEncoder` (`src/routes/forward_dataflow.zig`), in the `use_tnx_qsa_fast` branch of sparse QSA. The three `encodeInt8RowQuant` calls run only in the `else` branch of `m_u32 == 1 and nb_after <= MAX_NB_HIST` (`:7814`, `:7837`):
- `encodeInt8RowQuant`: `src/routes/forward_dataflow.zig:7849` (index queries `qsa_q_rot`), `:7861` (only the newly pooled key blocks, when the persistent `qsa_k_pool_q`, `qsa_k_pool_s` and `qsa_k_pool_q_len` exist and `q_done < nb_after`, `:7842` to `:7856`), `:7869` (the whole active key pool otherwise).
- `encodeInt8RowQuantD256`: `src/routes/forward_dataflow.zig:7908` (attention queries `attn_q_rot` when `m_u32 > 1` and `did_prequant_q` is false).

No production caller in turbonax main 7ce97898.

Tests:
- turbonax: `tests/gpu_pkg_a_attn_gate.zig:1767` (`encodeInt8RowQuant`), `tests/qsa_1m_context_gate.zig:932` (`encodeInt8RowQuantD256`).
- qwen4: `tests/gpu_qwen4_model_parity_test.zig:3301`, `:3306`, `:11212`, `:11217` (`encodeInt8RowQuant`); `:3336` (`encodeInt8RowQuantD256`).

## Exactness

- Math mode: `mlx_safe` for both graphs (`math_mode` in `INT8_GRAPHS`).
- Per row: `amax` is the largest `|x|`, taken as an integer maximum over the bits, so a NaN or an Inf stays in the scale. `scale = max(amax, 1e-20f) / 127.0f`. Lane 0 writes `s_out[row] = scale`.
- Values: `char4(clamp(int4(rint(x / scale)), -127, 127))`. The core divides by `scale`; it does not multiply by a reciprocal. `rint` rounds half to even.
- The header states that `Int8RowQuantCore` matches served v1 `qsa.zig` (`quantRows(x, 1, null, 1e-20, divide=true, contig=true)`, `SG=8`) and `Int8RowQuant256Core` matches v1 `msv_int8_quant_rows_contig` (`SG=8, D=256, ROWS=1, DIVIDE=1, CONTIG=1`).
- `tests/gpu_pkg_a_attn_gate.zig` compares `encodeInt8RowQuant` with v1 `msv_int8_quant_rows_contig` on `(D=128, ROWS=1, bf16, contig)` with `verifyGuardedExact` on guarded tensors.

## Tests

- `qsa int8_row_quant: occupancy gate` in `groups/qsa/src/int8_row_quant.zig`.
- `gpu-pkg-a-attn-parity: 5. dit/int8_attn quant (12/12 + pinned + strided + B=2) + vprep + flash_int8 + Rule-7 + mutants` in `tests/gpu_pkg_a_attn_gate.zig` (the Rule-7 check above).
- `qsa-1m: encodeQsaScore BF16 at nb=262144 and KvStats+KvPrep256+Prefill >256K` in `tests/qsa_1m_context_gate.zig` runs `encodeInt8RowQuantD256` before the NAX INT8 prefill.
- qwen4: `qwen4 Step 3 live GPU: turbonax_qsa NAX INT8 prefill + split-KV decode (NS=64 & NS=65) parity vs BF16 QSA` and `qwen4-1m: tiled QSA score+select bit-exact vs untiled on NAX INT8 and BF16 fallback paths`.
- `tools/turbonax_air_check.zig`: neither graph (`int8_row_quant`, `int8_row_quant_d256`) is in `STACK_ALLOCA_BUDGETS`, so both are held to the default of 0 stack allocas. A comment inside that list names `qsa_int8_row_quant*`, which matches no graph id. `NONFINITE_ALLOWLIST` allows the 3 `clamp` calls of the codes.
- `gpu-quantizer-nonfinite:` in `tests/gpu_quantizer_nonfinite_test.zig`: a NaN or an Inf in one row stays in its scale and changes no other row.

## Limits

- `src` must be BF16, `q_out` INT8 and `s_out` FP32, all row-contiguous. `src` and `q_out` must have the same rank and shape.
- The last dim must be exactly 128 (`QSA_IDX_DIM`) or 256 (`QSA_HEAD_DIM`). `rows` must fit in u32.
- The codes of a row with a NaN or an Inf have no meaning; only its scale shows the error.
- `psoMetrics` sets `static_tg_memory_bytes` to 0, so the SRAM part of `validatePsoOccupancy` cannot fail on a real PSO.
- Metal only.
