# qsa_select_split_core

`QsaSelectSplitCore` is the composable Apple Metal 4.0 2-pass split MSD-radix top-K block selector core in `groups/qsa/`. ONE core covers BOTH split-select stages via swappable loaders:
- `L351` (`tnx_qsa_select_split_local`, `QSA_KERNEL == 3`, `T=float32, TGS=512, K=512, DIGITS=8`)
- `L352` (`tnx_qsa_select_split_merge`, `QSA_KERNEL == 4`, `T=float32, TGS=1024, K=512, DIGITS=8`)

## Graph

Built from the KGDAG as a `MapCore` root (`tree.MapCore.initMinimalMetal`) with `QsaSelectSplitLocalF32T512K512D8Loader` / `QsaSelectSplitMergeF32T1024K512D8Loader` and `QsaSelectSplitStore` from `groups/qsa/kernels/qsa_select_split_core.qkh.hpp`, reusing `qsa/qsa_select_packed_core.qkh.hpp`.

```mermaid
flowchart LR
  subgraph G["graph qsa_select_split_{local,merge}_f32_*"]
    in["in slot<br/>QsaSelectSplit*Loader"]
    core["MapCore kind<br/>QsaSelectSplitCore"]
    st["store slot<br/>QsaSelectSplitStore"]
    in --> core
    core --> st
  end
  sc["scores f32 [1, S, nb]"] --> in
  loc["local_ids i32 (merge only)"] --> in
  st --> ids["ids i32 [1, S, G*512 or 512]"]
```

## Dispatch

- Local: Grid `(G, S, 1)`, Threadgroup `(512, 1, 1)`, SMEM `3,104 B`.
- Merge: Grid `(1, S, 1)`, Threadgroup `(1024, 1, 1)`, SMEM `4,128 B`.
- Zig dispatch: `encodeSelectSplitLocal`, `encodeSelectSplitMerge` in `groups/qsa/src/legacy_qsa.zig`.

## Exactness

- Math mode: `mlx_safe`.
- 0-ULP identical 4-pass 8-bit radix histogram, ascending index order, and tie-breaking to `src/attention/qsa.metal` (`QSA_KERNEL == 3, 4`).
