# qsa_attn_prefill_qkv_prep_bf16_core

`QsaAttnPrefillQkvPrepBf16Core` is the composable Apple Metal 4.0 unquantized BF16 prefill attention Q/K/V prep core in `groups/qsa/`. It covers legacy plugin row `L222` (`tnx_attn_prefill_qkv_prep`, `QSA_KERNEL == 26`, `K26_QUANT_Q == 0`).

## Graph

Built from the KGDAG as a `MapCore` root (`tree.MapCore.initMinimalMetal`) with `QsaAttnPrefillQkvPrepBf16Loader` and `QsaAttnPrefillQkvPrepBf16Store` from `groups/qsa/kernels/qsa_attn_prefill_qkv_prep_bf16_core.qkh.hpp`.

```mermaid
flowchart LR
  subgraph G["graph qsa_attn_prefill_qkv_prep_bf16"]
    in["in slot<br/>QsaAttnPrefillQkvPrepBf16Loader"]
    core["MapCore kind<br/>QsaAttnPrefillQkvPrepBf16Core"]
    st["store slot<br/>QsaAttnPrefillQkvPrepBf16Store"]
    in --> core
    core --> st
  end
  qp["q_proj bf16 [1, S, HQ*512]"] --> in
  kp["k_proj bf16 [1, S, HK*256]"] --> in
  vp["v_proj bf16 [1, S, HK*256]"] --> in
  w["qw, kw bf16 [256]"] --> in
  st --> oq["oq bf16 [1, HQ, S, 256]"]
  st --> ok["ok bf16 [1, HK, S, 256]"]
  st --> ov["ov bf16 [1, HK, S, 256]"]
```

## Dispatch

- Grid: `((HQ + 2 * HK) * S, 1, 1)` threadgroups, Threadgroup: `(32, 1, 1)`.
- Threadgroup memory: `512 B` (`bfloat nrm[256]`).
- Zig dispatch: `encodeAttnPrefillQkvPrepBf16` in `groups/qsa/src/legacy_qsa.zig`.

## Exactness

- Math mode: `mlx_safe`.
- 0-ULP identical RMSNorm (`precise::rsqrt`) + partial RoPE (`precise::exp2`/`log2`/`cos`/`sin`) + V transpose to `src/attention/qsa.metal` (`QSA_KERNEL == 26`).
