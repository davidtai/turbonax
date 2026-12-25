# qsa_qk_norm_rope_256_core

`QsaQkNormRope256Core` runs per-head RMSNorm followed by partial RoPE on the Q and K projections of one layer, for 16 query heads and 2 KV heads of head dimension 256. It transposes the result from `[seq, head, 256]` to head-major `[head, seq, 256]`. The file also holds the loader and store hook structs of its two slots.

## Graph

Example graph: `qsa_qk_norm_rope_256_bf16` (`groups/qsa/src/graphs.zig:1479`). It is a `MapCore` with one `in` loader and one `store` hook; the two are not chained.

```mermaid
flowchart LR
  subgraph G["graph qsa_qk_norm_rope_256_bf16"]
    in_s["in slot<br/>QsaQkNormRope256Loader"]
    core["QsaQkNormRope256Core<br/>MapCore"]
    st["store slot<br/>QsaQkNormRope256Store"]
    in_s --> core
    core --> st
  end
  q["q bf16 [S, 16, 256]"] --> in_s
  k["k bf16 [S, 2, 256]"] --> in_s
  qw["qw bf16 [256]"] --> in_s
  kw["kw bf16 [256]"] --> in_s
  ang["angles f32 [S, 64]"] --> in_s
  st --> oq["oq bf16 [16, S, 256]"]
  st --> ok["ok bf16 [2, S, 256]"]
```

The core reads every buffer through `Bindings` directly (`q`, `k`, `qw`, `kw`, `angles`, `oq`, `ok`). The two hook structs declare the slot operands in the graph and carry `apply` methods for the slot contracts; the core does not call them.

## Inputs and outputs

| Buffer | Type | Shape | Layout |
|---|---|---|---|
| `q` | bfloat16 | `[1, S, 16, 256]` or `[S, 16, 256]` | Row-contiguous, 8-byte aligned. Read as `vec<bfloat, 4>` at `((seq * 16 + head) * 256 + tid * 4)`. |
| `k` | bfloat16 | `[1, S, 2, 256]` or `[S, 2, 256]` | Row-contiguous, 8-byte aligned. |
| `qw`, `kw` | bfloat16 | `[256]` | Row-contiguous, 8-byte aligned. Norm weights for Q and K. |
| `angles` | float32 | `[S, 64]` or `[S * 64]` | Row-contiguous, 16-byte aligned. Row `seq` holds 32 cos values then 32 sin values for RoPE dims 0..31 and 32..63. |
| `oq` | bfloat16 | `[1, 16, S, 256]` or `[16, S, 256]` | Row-contiguous, 8-byte aligned. Written at `(head * S + seq) * 256`. |
| `ok` | bfloat16 | `[1, 2, S, 256]` or `[2, S, 256]` | Row-contiguous, 8-byte aligned. Written at `(head * S + seq) * 256`. |

`QkNormRope256Params` (`groups/qsa/src/graphs.zig:2340`) holds `seq_len` (u32) and `eps_bits` (u32, the bit pattern of `eps`). `eps` defaults to 1e-6 in the dispatch.

## Parts that can be swapped

| Slot | What a part must provide | Owner of the list |
|---|---|---|
| `in` | A source loader declaring `q`, `k`, `qw`, `kw`, `angles` as rows and a BF16-to-F32 type pair. | `groups/qsa/src/graphs.zig` (`MAP_SLOTS_QSA`, `node_qsa_qk_norm_rope_256_loader`) |
| `store` | A store hook declaring `oq`, `ok` as writable rows and an F32-to-BF16 type pair. | Same file (`node_qsa_qk_norm_rope_256_store`) |

The core ignores which structs fill the two slots: it reads the bound buffers by name and uses no `Binding::in_t` or `Binding::store_t` typedef.

## Dispatch

- Grid: `(HQ + HK, seq_len, 1) = (18, S, 1)` threadgroups. Threadgroup: `(64, 1, 1)` threads (2 simdgroups; each thread handles 4 of the 256 elements).
- Threadgroup memory: 16 bytes (`float local_sums[2]`), one threadgroup barrier per launch.
- Compile-time constants: `TNX_QSA_QK256_HQ` (16), `TNX_QSA_QK256_HK` (2), `TNX_QSA_QK256_HD` (256), `TNX_QSA_QK256_RD` (64). The geometry constants live in `groups/qsa/src/graphs.zig` (`QK256_HQ`, `QK256_HK`, `QK256_HEAD_DIM`, `QK256_ROPE_DIMS`, `QK256_SMEM_BYTES`). No function constants.
- Chips: Metal 4.0. The dispatch checks the device is Metal, the SIMD width is 32 and the threadgroup limit is at least 64.
- Zig dispatch: `encodeQkNormRope256` and `encodeQkNormRope256WithPso` in `groups/qsa/src/qk_norm_rope_256.zig`.

## Exactness

- Math mode: `mlx_safe` (the served rows for `mlxserve_qk_norm_rope_256` / `qsa_qk_norm_rope_256_bf16` in the generated dispatch table).
- RMSNorm: each thread sums `v*v` over its 4 elements with `simd_sum`, the two simdgroup sums are added and divided by 256.0, `eps` is added, and `inv = metal::precise::rsqrt(...)`. Each output is `bfloat(wv[i] * bfloat(float(sv[i]) * inv))` (two bfloat16 roundings, weight multiply in bfloat16).
- RoPE: simdgroup 0 exchanges `nv[i]` between lanes `8` apart (`simd_shuffle_xor(x, 8)`), which pairs rotary dims below 32 with their partner above 32. Threads `tid < 8` compute `bfloat(n * cos - p * sin)` from `angles[seq*64 + base]` and `angles[seq*64 + base + 32]`. Threads `8..15` compute `bfloat(p * sin + n * cos)` from `angles[seq*64 + base]` (`sin`) and `angles[seq*64 + base - 32]` (`cos`). Only the first 64 of the 256 dims are rotated.
- The file header states 0-ULP equivalence with `mlxserve_qk_norm_rope_256`. The GPU gate requires bit equality with the pinned v1 kernel `src/kernels/rope/qk_norm_rope_256.metal` from the external kit (`build.zig:525, 535`); that file is not in this repository.

## Tests

- `qsa qk_norm_rope_256 host: accepts S in 1..32 and refuses out-of-domain, misalignment, aliasing, bad eps` in `groups/qsa/src/qk_norm_rope_256.zig`.
- `qsa qk_norm_rope_256 host: WithPso rejects mismatched kernel_id` in the same file.
- `gpu-pr13-attn-ple-parity: served-dispatch PR13 qk_norm_rope_256 (3 rows) + PLE Layer-2 (5 rows) bit-exact + f64 oracles + 4 GPU mutants` and `gpu-pr13-attn-ple-abba: ... paired A/B/B/A` in `tests/gpu_served_dispatch_gate.zig`. The QK part runs `runPr13AttnPleVerification` in `tests/gpu_pr13_attn_ple_gate.zig`: rows L123 (S=1), L243 (S=8) and L242 (S=32), an f64 oracle and one GPU mutant on `QsaQkNormRope256Core` (S=2, checks both `oq` and `ok`).
- Zero-overhead proof: none found.

## Limits

- `seq_len` must be in 1..32; 0 and 33 are refused.
- Head counts and dims are fixed at compile time: HQ 16, HK 2, head dim 256, rotary dims 64. There is no KV head (`HV = 0` in the served templates) and no norm toggle; norm always applies.
- Dtypes are fixed: BF16 inputs and weights, F32 angles, BF16 outputs.
- Alignment: `q`, `k`, `qw`, `kw`, `oq`, `ok` byte offsets 8-byte aligned; `angles` 16-byte aligned. `eps` must be finite and `>= 0`.
- `oq` and `ok` must not overlap any input or each other; the contract's alias check refuses any overlap (`buffer_wo` has no in-place exception).
- Metal only; no other backend.
