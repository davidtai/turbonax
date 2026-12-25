# qsa_small_s_parts_core

`QsaSmallSPartsCore` is the composable Apple Metal 4.0 small-S split-K sparse attention partials core in `groups/qsa/`. It covers legacy plugin row `L353` (`tnx_qsa_small_s_parts`, `QSA_KERNEL == 9`, `NSG=1, BK=16, NSPLIT=16`) and pairs with `QsaSmallSMergeCore`.

## Graph

Built from the KGDAG as a `MapCore` root (`tree.MapCore.initMinimalMetal`) with `QsaSmallSPartsBf16Nsg1Bk16Ns16Loader` and `QsaSmallSPartsStore` from `groups/qsa/kernels/qsa_small_s_parts_core.qkh.hpp`.

```mermaid
flowchart LR
  subgraph G["graph qsa_small_s_parts_bf16_nsg1_bk16_ns16"]
    in["in slot<br/>QsaSmallSPartsBf16Nsg1Bk16Ns16Loader"]
    core["MapCore kind<br/>QsaSmallSPartsCore"]
    st["store slot<br/>QsaSmallSPartsStore"]
    in --> core
    core --> st
  end
  qkv["q, k, v bf16"] --> in
  blk["blocks i32 [1, qL, KB]"] --> in
  st --> pacc["pacc f32 [Hq, qL, 16, 256]"]
  st --> pml["pml f32 [Hq, qL, 16, 2]"]
```

## Dispatch

- Grid: `(qL, Hk, 16)` threadgroups, Threadgroup: `(32, 1, 1)`.
- Threadgroup memory: `12,304 B` (`Ks`/`Vs` aliased + `tok_valid`).
- Zig dispatch: `encodeSmallSParts` in `groups/qsa/src/legacy_qsa.zig`.

## Exactness

- Math mode: `mlx_safe`.
- 0-ULP identical `simdgroup_float8x8` MMA and split-K online softmax to `src/attention/qsa.metal` (`QSA_KERNEL == 9`).
