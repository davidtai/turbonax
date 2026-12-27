# nax_int8_moe_det_i32_core

This file holds the second half of the deterministic MoE Stage-2 sum (see [docs/det-i32.md](../../../docs/det-i32.md)). `MoeDetI32FinalizeCore` converts the INT32 Q22 accumulator `y_acc` written by a DET_I32 scatter back to BF16, adds the overflow part, and can add the shared expert gated by `sigmoid(gate)`. `MoeDet5HashBuildCore` turns the DET_I32 mode-5 overflow log into a 524288-slot hash table and a 4096-word filter, which the mode-5 loader reads. The file holds seven hooks: the loaders `MoeDetI32AccLoader` (mode 2), `MoeDet5AccLoader` (mode 5) and `MoeDet5OvfLogLoader`, and the stores `MoeDetI32PlainBf16Store`, `MoeDetI32SharedGateBf16Store`, `MoeDet5HashMetaStore` and `MoeDet5HashValStore`.

## Graph

The finalize graphs come from `makeMoeDetFinalizeGraph` in `groups/nax_int8/src/generic_graphs.zig`. Example, `nax_int8_moe_det_i32_finalize_shared_bf16` (the finalizer of qwen4's generic MoE fallback for HINT8 experts):

```mermaid
flowchart LR
  subgraph G["graph nax_int8_moe_det_i32_finalize_shared_bf16"]
    src["y_acc, y_hi INT32 [M, K]<br/>y_ovf, y_row_ovf U32"]
    in1["in slot<br/>MoeDetI32AccLoader"]
    c1["MoeDetI32FinalizeCore<br/>params m_rows, k_out"]
    sh["shared BF16 [M, K]<br/>gate BF16 [M]"]
    st1["store slot<br/>MoeDetI32SharedGateBf16Store"]
    out1["y_out BF16 [M, K]"]
    src --> in1 --> c1 --> st1 --> out1
    sh --> st1
  end
```

| Graph | Core | `in` | `store` |
|---|---|---|---|
| `nax_int8_moe_det_i32_finalize_bf16` | `MoeDetI32FinalizeCore` | `MoeDetI32AccLoader` | `MoeDetI32PlainBf16Store` |
| `nax_int8_moe_det_i32_finalize_shared_bf16` | `MoeDetI32FinalizeCore` | `MoeDetI32AccLoader` | `MoeDetI32SharedGateBf16Store` |
| `nax_int8_moe_det5_finalize_bf16` | `MoeDetI32FinalizeCore` | `MoeDet5AccLoader` | `MoeDetI32PlainBf16Store` |
| `nax_int8_moe_det5_finalize_shared_bf16` | `MoeDetI32FinalizeCore` | `MoeDet5AccLoader` | `MoeDetI32SharedGateBf16Store` |
| `nax_int8_moe_det5_hash_build` | `MoeDet5HashBuildCore` | `MoeDet5OvfLogLoader` | `MoeDet5HashMetaStore` -> `MoeDet5HashValStore` (chain) |

`MoeDet5HashStoreUnwrap` splits the chain into the meta store and the value store.

## Inputs and outputs

| Graph | Buffer | Type | Shape | Notes |
|---|---|---|---|---|
| finalize (mode 2) | `y_acc`, `y_hi` | INT32 | `[M, K]` | `K` here is the output width `k_out`. |
| finalize (mode 2) | `y_ovf`, `y_row_ovf` | U32 | `[1]`, `[>= ceil(M / 32)]` | Written by `NaxInt8MoeDetI32ScatterStore` or the BF16 MoE det_i32 scatter. |
| finalize (mode 5) | `y_acc` | INT32 | `[M, K]` | |
| finalize (mode 5) | `ht_key`, `ht_val` | U32, INT32 | `[524288]` | Built by `MoeDet5HashBuildCore`. |
| finalize (mode 5) | `ovf_bloom`, `ht_stat` | U32 | `[4096]`, `[>= 1]` | |
| shared finalize | `shared`, `gate` | BF16 | `[M, K]`, `[M]` | Shared-expert output and its gate logit. |
| finalize | `y_out` | BF16 | `[M, K]` | |
| hash build | `ovf_idx`, `ovf_val`, `ovf_cnt` | U32, INT32, U32 | `[>= 262144]`, `[>= 262144]`, `[>= 1]` | The mode-5 overflow log. |
| hash build | `ht_key`, `ht_val`, `ovf_bloom`, `ht_stat` | U32, INT32, U32, U32 | `[524288]`, `[524288]`, `[4096]`, `[>= 1]` | Outputs; must be zero before the call. |

Params: `MoeDetI32FinalizeParams { m_rows, k_out }` (8 bytes) for the four finalize graphs; `MoeDet5HashBuildParams { max_log }` (4 bytes), set to `DET5_LOG_CAP = 262144`. The specs are `PlainFinalizeSpec`, `SharedFinalizeSpec`, `Det5HashBuildSpec`, `Det5PlainFinalizeSpec` and `Det5SharedFinalizeSpec` in `groups/nax_int8/src/moe_det_i32.zig`.

## Parts that can be swapped

| Slot | What it must provide | Owner of the list |
|---|---|---|
| `in` (finalize) | `load_vec8(b, row, off, f0, f1)`: eight FP32 values at element `off` | `makeMoeDetFinalizeGraph` calls in `groups/nax_int8/src/generic_graphs.zig` (`node_moe_det_i32_acc_loader`, `node_moe_det5_acc_loader`) |
| `store` (finalize) | `load_gate(b, row, lane)`, called by all 32 lanes, and `finish_and_store_vec8(b, off, sg, f0, f1)` | Same file (`node_moe_det_i32_plain_bf16_store`, `node_moe_det_i32_shared_gate_bf16_store`) |
| `in` (hash build) | `load_count(b)` and `load_entry(b, tid, idx, hi)` | `node_moe_det5_ovf_log_loader` |
| `store` (hash build) | A chain whose middle has `mark_stat(b, bit)` and `insert_key_and_bloom(b, idx, slot)`, and whose end has `add_val(b, slot, hi)` | `node_moe_det5_hash_meta_store` -> `node_moe_det5_hash_val_store` |

## Dispatch

- Finalize (all four graphs): grid `(ceil(k_out / 8 / 32), m_rows, 1)`, threadgroup `(32, 1, 1)`, 0 bytes threadgroup memory. Each lane handles 8 consecutive outputs. This matches the header comment.
- Hash build: grid `(1024, 1, 1)`, threadgroup `(256, 1, 1)` (262144 threads, one per log entry), 0 bytes threadgroup memory. This matches the header comment.
- Zig dispatchers in `groups/nax_int8/src/moe_det_i32.zig`: `encodeDetI32FinalizePlain` (`:99`), `encodeDetI32FinalizeShared` (`:199`), `encodeDet5HashBuild` (`:297`), `encodeDet5FinalizePlain` (`:392`), `encodeDet5FinalizeShared` (`:496`). Each checks shapes and dtypes with its `op_contract`, and refuses a pipeline with fewer than 32 (finalize) or 256 (hash build) threads per threadgroup.
- Chips: Metal (`#if defined(__METAL_VERSION__)`); no matrix units.

## Callers

qwen4 e7d3741f, production (`src/routes/forward_dataflow.zig`), on the generic MoE paths behind `guardSlowFallback(.moe_m1_generic, ...)` (`:4458`) and `guardSlowFallback(.moe_trunk_generic, ...)` (`:9167`), which strict mode refuses on the real 35B model:
- `encodeDetI32FinalizeShared` at `:4534` (in `encodeMoeM1Impl`) and `:9225` (in `encodeForwardStepIntoEncoder`), after the HINT8 / HINT4L `det_i32_scatter` of `NaxInt8MoeCore`.
- `encodeDetI32FinalizePlain` at `:4578` (in `encodeMoeM1Impl`) and `:9280` (in `encodeForwardStepIntoEncoder`), after the BF16 / Q4-G64 det_i32 scatter of `nax_bf16.moe_dispatch.encodeMoe`; the shared-expert gate is added by separate ops there.

qwen4, only reached from tests: `src/routes/gpu_step.zig:456` (`encodeDetI32FinalizeShared`), `:486` (`encodeDet5HashBuild`) and `:497` (`encodeDet5FinalizeShared`) in `executeHint8SingleCmdBufStep`, which only `tests/gpu_qwen4_model_parity_test.zig:864` and `:924` call.

qwen4 tests: `tests/gpu_qwen4_model_parity_test.zig:3738` (`encodeDet5HashBuild`), `:3748` (`encodeDet5FinalizeShared`), `:3768` and `:4398` (`encodeDetI32FinalizeShared`); `tests/gpu_issue51_coverage_test.zig:581` and `:585`.

Turbonax main 7ce97898 has no production caller. Tests: `tests/gpu_bf16_moe_det_gate.zig:407`, `:527`, `:630`, `tests/gpu_nax_bf16_moe_prefill_gate.zig:1092` and `tests/gpu_oq4e_moe_decode_gate.zig:574`, `:1289` (`encodeDetI32FinalizePlain`); `tests/gpu_qwen4_staging_ports_gate.zig:2541` (`encodeDet5HashBuild`), `:2551` (`encodeDet5FinalizePlain`), `:2559` (`encodeDet5FinalizeShared`).

`encodeDet5HashBuild`, `encodeDet5FinalizePlain` and `encodeDet5FinalizeShared` have no production caller in either repository. (qwen4's served mode-5 path uses `encodeMoeDet5BuildTable` and `encodeMoeDetI32FinDet5SharedBf16`, which are built from `moe_det5_finalize_core.qkh.hpp`.)

## Exactness

- Math mode: `mlx_safe` for all five graphs (`math_mode` in `GRAPHS` of `generic_graphs.zig`).
- `MoeDetI32AccLoader`: `f = float(y_acc) * 2^-22` (`INV_Q22 = 2.384185791015625e-7f`). If `y_ovf[0] != 0` and the row's bit in `y_row_ovf` is set, `f = fma(float(y_hi), 32.0f, f)`. `float(y_acc)` rounds to nearest when `|y_acc| >= 2^24`; the result depends only on the integer.
- `MoeDet5AccLoader`: if bit 1 of `ht_stat[0]` is set, all outputs are qNaN (`0x7fc00000`). Else if bit 0 is set, for each group of 4 outputs whose filter bit `((off >> 2) & 131071)` is set, each element probes up to 128 slots from `(key * 2654435761u) & 524287` with `key = off + 1`, and on a hit adds `fma(float(ht_val[slot]), 32.0f, f)`.
- `MoeDetI32SharedGateBf16Store`: lane 0 computes `1 / (1 + exp(-float(gate[row])))` in FP32 and `simd_broadcast` sends it to all lanes. The output is `fma(float(shared), sg, f)`, rounded to BF16 once.
- Both stores convert with `vec<bfloat, 4>(float4)`, round to nearest even.
- `MoeDet5HashBuildCore`: returns if `ovf_cnt[0] == 0`. If the count exceeds `max_log` (including when the scatter set bit 31 for a NaN or an overfull tile), thread 0 sets bit 1 of `ht_stat` (poison). Else thread 0 sets bit 0, and each live thread inserts `key = idx + 1` with a compare-and-swap linear probe of up to 128 slots, sets its filter bit, and adds `hi` to `ht_val[slot]` with an integer atomic. A failed insertion sets bit 1. The slot of each key comes from a compare-and-swap race, so it can differ between runs; the integer adds make the sum per key independent of thread order.
- The header states a 0-ULP match with TurboNAX v1 `FUSED_MOE_MODE == 45` (finalize). For the hash build (`== 46`) it makes no exactness claim.

## Tests

- `gpu-qwen4-staging-ports-parity: nax_int8 generic DET5 hash_build (cnt=0,64,200000,overflow) + finalize_{plain,shared} vs CPU oracle` in `tests/gpu_qwen4_staging_ports_gate.zig`.
- `gpu-bf16-moe-det-parity: overflow f64 oracle + 20x repeatability at M=2600 and M=17725` and `gpu-bf16-moe-det-gate: 20x repeatability + retired float-atomic positive control at M=2600 and M=17725` in `tests/gpu_bf16_moe_det_gate.zig` (plain mode-2 finalize).
- `gpu-nax-bf16-moe-prefill-parity: route pack, 0-ULP parity, determinism, and mutants` in `tests/gpu_nax_bf16_moe_prefill_gate.zig` and `oq4e moe decode parity: 0-ULP vs stock MLX 0.33.0, red-first, row invariance M=1..16, all modes, 6 mutants, rt_jit==0` in `tests/gpu_oq4e_moe_decode_gate.zig` (plain mode-2 finalize).
- `turbonax-nax-int8 moe_det_i32_dispatch: parameter size` in `groups/nax_int8/src/moe_det_i32.zig`.
- `encodeDetI32FinalizeShared` has no turbonax test; it runs in the qwen4 tests listed under Callers.
- AIR lint: `nax_int8_moe_det5_hash_build` has one `alloca i32` (the CAS `expected` value); the finalize shaders have none.

## Limits

- Finalize: `k_out % 8 == 0`, `y_ovf` exactly 1 element, mode-5 table sizes exactly 524288 and 4096 words.
- The dispatchers check no byte-offset alignment, although the finalize core reads `int4` and `uint4` vectors.
- Mode 5: the table key is `uint(off) + 1`, so `M * k_out` must stay below 2^32 - 1; the dispatchers do not check this.
- Hash build: the log holds at most 262144 entries; more poisons the whole output as NaN.
- The callers must zero `y_hi`, `y_ovf`, `y_row_ovf` (before the scatter) and the four hash-table buffers (before the build).
- BF16 output only. Metal only.
