# qsa_dense_causal_nax_i8_paired_core

`QsaDenseCausalNaxI8PairedCore` is the composable Apple Metal 4.0 paired 2-query dense causal NAX INT8 QK + INT8 PV SDPA prefill core in `groups/qsa/`. It covers legacy plugin row `L760` (`tnx_qsa_dense_causal_nax_i8_paired`, `QSA_KERNEL == 27`, `K27_MODE=0, XCHG_I16=0`).

## Graph

Built from the KGDAG as a `MapCore` root (`tree.MapCore.initMinimalMetal`) with `QsaDenseCausalNaxI8Loader` and `QsaDenseCausalVmScaleBf16Store` from `groups/qsa/kernels/qsa_dense_causal_nax_i8_paired_core.qkh.hpp`.

```mermaid
flowchart LR
  subgraph G["graph qsa_dense_causal_nax_i8_paired_m0_bf16"]
    in["in slot<br/>QsaDenseCausalNaxI8Loader"]
    core["MapCore kind<br/>QsaDenseCausalNaxI8PairedCore"]
    st["store slot<br/>QsaDenseCausalVmScaleBf16Store"]
    in --> core
    core --> st
  end
  qkv["q_q, k_q, v_q i8; q_s, k_s f32"] --> in
  vm["vm f32 [1, hkv, 256]"] --> st
  st --> out["out bf16 [1, hq, qL, 256]"]
```

## Dispatch

- Grid: `(ceil(qL / 2), hkv, 1)` threadgroups (mirrored causal scheduling), Threadgroup: `(64, 1, 1)` (2 SGs/TG).
- Threadgroup memory: `4,352 B` (double-buffered scaled fp16 exchange + `ks_t`).
- Zig dispatch: `encodeDenseCausalNaxI8Paired` in `groups/qsa/src/legacy_qsa.zig`.

## Exactness

- Math mode: `mlx_safe`.
- 0-ULP identical 2-SG `16x32x32` NAX INT8 QK/PV, scaled `half4` exchange, and online softmax to `src/attention/qsa.metal` (`QSA_KERNEL == 27`).
