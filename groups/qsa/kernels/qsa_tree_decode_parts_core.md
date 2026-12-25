# qsa_tree_decode_parts_core

`QsaTreeDecodePartsCore` is the composable Apple Metal 4.0 tree/chain split-KV verify attention partials core in `groups/qsa/`. It covers legacy plugin row `L275` (`tnx_qsa_tree_decode_parts`, `QSA_KERNEL == 16`, `GQA=8, CH=32, NS=65, TREE_MODE=1`) plus linear verify (`TREE_MODE=0`).

## Graph

Built from the KGDAG as a `MapCore` root (`tree.MapCore.initMinimalMetal`) with swappable `QsaTreeDecodePartsTreeBf16Loader` / `QsaTreeDecodePartsLinearBf16Loader` and `QsaTreeDecodePartsStore` from `groups/qsa/kernels/qsa_tree_decode_parts_core.qkh.hpp`, reusing `qsa/qsa_decode_core.qkh.hpp`.

```mermaid
flowchart LR
  subgraph G["graph qsa_tree_decode_parts_{tree,linear}_bf16"]
    in["in slot<br/>QsaTreeDecodeParts*Bf16Loader"]
    core["MapCore kind<br/>QsaTreeDecodePartsCore"]
    st["store slot<br/>QsaTreeDecodePartsStore"]
    in --> core
    core --> st
  end
  qkv["q, hk, hv, nk, nv bf16"] --> in
  meta["blocks i32, anc_mask u32"] --> in
  st --> pacc["pacc f32 [Hq, qL, NS, 256]"]
  st --> pml["pml f32 [Hq, qL, NS, 2]"]
```

## Dispatch

- Grid: `(NS, Hk, qL)` threadgroups, Threadgroup: `(256, 1, 1)` (8 SGs/TG).
- Threadgroup memory: `8,352 B` (`k_tg[8][32]`, `v_tg[8][32]`, `anc_pos[32]`).
- Zig dispatch: `encodeTreeDecodeParts` in `groups/qsa/src/legacy_qsa.zig`.

## Exactness

- Math mode: `mlx_safe`.
- 0-ULP identical TG-shared K/V dot product, online softmax, and ancestor-mask handling to `src/attention/qsa.metal` (`QSA_KERNEL == 16`).
