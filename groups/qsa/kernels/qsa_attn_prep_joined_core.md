# qsa_attn_prep_joined_core

`QsaAttnPrepJoinedCore` prepares Q, K, V, raw indexer K and (optionally) indexer Q for a small number of tokens (1..32) from one joined projection `j_all [S, 9856]`. Q and K rows get RMSNorm (256) and partial RoPE (first 64 dims); V is copied to head-major order; raw indexer K (128 values) is copied; with the indexer-Q variant each of the 4 indexer Q rows gets RMSNorm (128) plus RoPE (64). The file holds four loaders and four stores, two per variant.

## Graph

Example graph: `qsa_attn_prep_joined_kraw_idxq_bf16` (`groups/qsa/src/graphs.zig:1775`, served base name `tnx_attn_prep_from_joined_kraw_idxq`). The other graph, `qsa_attn_prep_joined_kraw_bf16` (`tnx_attn_prep_from_joined_kraw`), is the same without `iqw` and `oq_idx`. Both are `MapCore` with one loader in `in` and one store in `store`.

```mermaid
flowchart LR
  subgraph G["graph qsa_attn_prep_joined_kraw_idxq_bf16"]
    in_s["in slot<br/>QsaAttnPrepJoinedKrawIdxQLoader"]
    core["QsaAttnPrepJoinedCore<br/>MapCore"]
    st["store slot<br/>QsaAttnPrepJoinedKrawIdxQStore"]
    in_s --> core
    core --> st
  end
  ja["j_all bf16 [S, 9856]"] --> in_s
  qw["qw bf16 [256]"] --> in_s
  kw["kw bf16 [256]"] --> in_s
  ang["angles f32 [S, 64]"] --> in_s
  iqw["iqw bf16 [128]"] --> in_s
  st --> oq["oq bf16 [1, 16, S, 256]"]
  st --> ok["ok bf16 [1, 2, S, 256]"]
  st --> ov["ov bf16 [1, 2, S, 256]"]
  st --> kr["ok_raw bf16 [1, S, 128]"]
  st --> oqi["oq_idx bf16 [1, 4, S, 128]"]
```

The loader's constant `kHasIdxQ` picks the variant; the loader and store also hand the core pointers (`iqwPtr`, `oqIdxPtr`). The slot `apply()` functions are not used on the Metal path.

## Inputs and outputs

| Buffer | Type | Shape | Layout |
|---|---|---|---|
| `j_all` | bf16 | `[S, 9856]` or `[1, S, 9856]` | Row-contiguous, read-only, 8B aligned. |
| `qw`, `kw` | bf16 | `[256]` | Q and K RMSNorm weights, read-only, 8B aligned. |
| `angles` | f32 | `[S, 64]` or `[1, S, 64]` | Precomputed `[cos(32), sin(32)]` RoPE angles, read-only, 4B aligned. |
| `iqw` | bf16 | `[128]` | Indexer-Q RMSNorm weight (idxq graph only), read-only, 8B aligned. |
| `oq` | bf16 | `[1, 16, S, 256]` | Row-contiguous, written, 8B aligned. |
| `ok`, `ov` | bf16 | `[1, 2, S, 256]` | Row-contiguous, written, 8B aligned. |
| `ok_raw` | bf16 | `[1, S, 128]` or `[S, 128]` | Row-contiguous, written, 2B aligned. |
| `oq_idx` | bf16 | `[1, 4, S, 128]` | Row-contiguous, written, 8B aligned (idxq graph only). |

Offsets in row `seq` of `j_all`: Q heads at `head * 512` (256 of each 512 used), K at `8192 + head * 256`, V at `8704 + head * 256`, indexer Q at `9216 + ih * 128`, raw indexer K at `9728`.

## Parts that can be swapped

| Slot | What a part must provide | Owner of the list |
|---|---|---|
| `in` | Loader with `j_all`, `qw`, `kw`, `angles` (plus `iqw`), `kHasIdxQ`, `iqwPtr(Bindings)`. | `groups/qsa/src/graphs.zig` (`MAP_SLOTS_QSA`, `node_qsa_attn_prep_joined_kraw_loader`, `node_qsa_attn_prep_joined_kraw_idxq_loader`) |
| `store` | Store hook with `oq`, `ok`, `ov`, `ok_raw` (plus `oq_idx`), `oqIdxPtr(Bindings)`. | Same file (`node_qsa_attn_prep_joined_kraw_store`, `node_qsa_attn_prep_joined_kraw_idxq_store`) |

## Dispatch

- Grid: `(21 * S, 1, 1)` for kraw, `(25 * S, 1, 1)` for idxq. Threadgroup: `(64, 1, 1)` (2 simdgroups). Row id `r` is Q for `r < 16S` (`head = r / S`), K for the next `2S`, V for `2S`, raw K for `S`, then `4S` indexer-Q rows.
- Threadgroup memory: 16 bytes (`local_sums[2]` f32, `ATTN_PREP_JOINED_SMEM_BYTES`); one `threadgroup_barrier`.
- Template constants: none; the loader's `kHasIdxQ` is a C++ `constexpr`. Kernel params: `seq_len`, `eps_bits` (f32 bits of `eps`).
- Chips: Metal 4.0 (`__METAL_VERSION__ >= 400`). The dispatch refuses non-Metal devices, a PSO with SIMD width != 32 or fewer than 64 threads per threadgroup, and (with a prebuilt PSO) a wrong kernel id (`UnvalidatedDispatch`).
- Zig dispatch: `encodeAttnPrepJoinedKraw`, `encodeAttnPrepJoinedKrawIdxQ` and their `...WithPso` forms in `groups/qsa/src/verify_attn_epi.zig`.

## Exactness

- Math mode: `mlx_safe` (served rows `tnx_attn_prep_from_joined_kraw`, `tnx_attn_prep_from_joined_kraw_idxq`).
- Q/K RMSNorm: 4 values per thread; `simd_sum` per simdgroup; `tot_sq = local_sums[0] + local_sums[1]`; `inv = precise::rsqrt(tot_sq / 256 + eps)`; normalized value `bfloat(w * bfloat(x * inv))`.
- RoPE for Q and K, element indices 0..63 only (simdgroup 0, threads 0..15), partner by `simd_shuffle_xor(..., 8)`: for base < 32, `bfloat(f * cos - p * sin)`; for base 32..63, `bfloat(p * sin + f * cos)` where `p` is the partner and `cos = angles[seq, 0..31]`, `sin = angles[seq, 32..63]`. Other elements pass through in bf16.
- V: bf16 copy from `V_OFF + head * 256` to `ov[head * S + seq]`. Raw K: bf16 copy of `9728..9855` to `ok_raw[seq]`.
- Indexer Q (threads 0..31): lane reads elements `lane`, `+32`, `+64`, `+96`; `inv_rms = rsqrt(ss * (1/128) + eps)` (fast `rsqrt`); `bfloat((v * inv_rms) * iqw)`; RoPE on the first 64 elements: `v0 * cs - v1 * sn`, `v0 * sn + v1 * cs` with `cs = angles[seq, lane]`, `sn = angles[seq, 32 + lane]`; bf16 result.
- The file header states 0-ULP equivalence with the verbatim `tnx_attn_prep_from_joined_kraw` and `tnx_attn_prep_from_joined_kraw_idxq` kernels.

## Tests

- `qsa/verify_attn_epi: L33/L60/L50 domain boundaries, alignment, and PSO guards` in `groups/qsa/src/verify_attn_epi.zig`.
- Rows L60 and L50 of `gpu-pr14-mtp-verify-parity: 8 MTP verify kernels 0-ULP + oracles + 8 GPU mutants` and `gpu-pr14-mtp-verify-abba: 8 MTP verify kernels 0-ULP + 1-process A/B/B/A speed gate` in `tests/gpu_pr14_mtp_verify_gate.zig` (0-ULP against the verbatim kernels, mutants `attn_prep_joined_rope_sign`, `attn_prep_joined_idxq_rope_sign`, timing rows L60 and L50).

## Limits

- `S` must be 1..32; `J_STRIDE = 9856`, `HQ = 16`, `HK = 2`, head dim 256, RoPE dims 64, indexer heads 4, indexer dim 128 are fixed.
- `eps` must be finite and not negative.
- Metal only; no fallback on other backends.
