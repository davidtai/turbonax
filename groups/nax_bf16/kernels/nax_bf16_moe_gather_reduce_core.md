# nax_bf16_moe_gather_reduce_core

`NaxBf16MoeGatherReduceCore` combines the per-assignment outputs of the compact MoE down projection into one output row per token. For each token row and each group of 8 hidden columns (`uint4`, 16-byte loads/stores), it reads the `topk` sorted rows `down_out[inv_order[row * topk + e]]`, multiplies each by `scores[row * topk + e]`, and sums them in BF16 in the order `e = 0 .. topk - 1`. The shared-expert variant then adds `sigtab[gate_logit[row]] * shared_down[row, col]`. On the compact prefill path this one launch replaces the `DET_I32=2` atomic scatter, its finalize, and the separate shared-expert sigmoid, multiply and add.

## Graph

Both graphs come from `makeGatherReduceGraph` in `groups/nax_bf16/src/moe_prefill_graphs.zig`. Example, `nax_bf16_moe_gather_reduce_shared_bf16`:

```mermaid
flowchart LR
  subgraph G["graph nax_bf16_moe_gather_reduce_shared_bf16"]
    src["down_out, inv_order, scores, shared_down, gate_logit, sigtab"]
    in1["in slot<br/>NaxBf16MoeGatherReduceSharedLoader"]
    c1["NaxBf16MoeGatherReduceCore"]
    st1["store slot<br/>NaxBf16MoeGatherReduceStore"]
    out1["y_out [M, H]"]
    src --> in1 --> c1 --> st1 --> out1
  end
```

`nax_bf16_moe_gather_reduce_plain_bf16` uses `NaxBf16MoeGatherReducePlainLoader` with only `down_out`, `inv_order` and `scores`, and the same store.

The loaders hold `Impl = NaxBf16MoeGatherReduceLoader<WithShared, 128u>`, which supplies `loadInv`, `loadScore`, `downVec8Base`, `loadDown8`, `loadGateVal`, `loadShared8` and `applyShared8` (`applyShared8` packs `(lo, hi)` unchanged when `WithShared` is false). `NaxBf16MoeGatherReduceStore` supplies `storeOut8`. The per-element `apply` and `store` members are not called by the core.

## Inputs and outputs

| Buffer | Type | Shape | Notes |
|---|---|---|---|
| `down_out` | BF16 | `[TA, H]` | Sorted rows from the compact down GEMM, 16-byte aligned |
| `inv_order` | U32 | at least `[TA]` | From the route pack |
| `scores` | BF16 | at least `[TA]` | Router weight per assignment, token-major |
| `shared_down` (shared) | BF16 | `[M, H]` | Shared-expert output, 16-byte aligned |
| `gate_logit` (shared) | BF16 | `[M]` or `[M, 1]` | Shared-expert gate logit |
| `sigtab` (shared) | BF16 | `[65536]` | MLX `Sigmoid<bfloat>` table |
| `y_out` | BF16 | `[M, H]` | 16-byte aligned |

Params: `MoeGatherReduceParams { m_tokens, h_dim, topk }`. The tile is `m = 1, n = 8, k = 8` (`TILES_REDUCE`). Shared graph slots: `y_out = 6`, params 7.

## Parts that can be swapped

| Slot | What a part must provide | Owner of the list |
|---|---|---|
| `in` | Member alias `Impl` with `kTgThreads`, `loadInv`, `loadScore`, `downVec8Base`, `loadDown8`, `loadGateVal`, `loadShared8`, `applyShared8` | `makeGatherReduceGraph` (`loader_sym`) in `groups/nax_bf16/src/moe_prefill_graphs.zig` |
| `store` | Member alias `Impl` with `storeOut8(b, row, h_vec8, col_vec8, uint4)`; a `QsChain` is unwrapped to its last hook | Same function |

Slot contracts: `makeMapSlots(&TILES_REDUCE, VT_BF16, VT_F32, VT_BF16)`.

## Dispatch

- Grid `(ceil(H / 8 / 128), M, 1)`, threadgroup `(128, 1, 1)`, 0 bytes SMEM. One thread handles 8 adjacent columns (`uint4`, 16 B) of one row (`row = blockIdx.y`, uniform across the threadgroup; zero `udiv`/`urem`).
- Zig dispatcher: `encodeMoeGatherReduce` in `groups/nax_bf16/src/moe_prefill_dispatch.zig`. It selects the shared graph when `spec.shared` is not null. `reduceDims` validates shapes against the `MoePrefillRoutePlan`. `compileAndCheckPso` requires a NAX device, 128 threads, 4 simdgroups and static SMEM at most 16384 bytes.
- Ordering: the caller places a barrier after the compact down GEMM.
- Chips: Metal 4.0; the core's `run` exists only when `__METAL_VERSION__ >= 400`.

## Callers

Zig dispatcher: `encodeMoeGatherReduce` (`groups/nax_bf16/src/moe_prefill_dispatch.zig:964`).

- turbonax production: none. `groups/nax_bf16/src/root.zig:103`, `:104` add both bundles to `allServedBundles`.
- qwen4 production: `src/routes/forward_dataflow.zig:9111` in `encodeForwardStepIntoEncoder` (shared variant: `shared_down = sh_down`, `gate_logit = r_sg`, `sigtab`, `y_out = br_out`), on the oq4e compact MoE prefill branch. The plain graph has no caller outside tests in turbonax main 7ce97898 or qwen4 e7d3741f.
- turbonax tests: `tests/gpu_nax_bf16_moe_prefill_gate.zig:652` (plain), `:660` (shared), `:1154` (shared, A/B sweep).
- qwen4 tests: `src/shared/served_capture.zig:2975` checks that the bundle is captured (`:2997`).

## Exactness

- Math mode: `precise` (`.math_mode = "precise"` for both graphs in `GRAPHS` of `moe_prefill_graphs.zig`).
- Per column: `acc` starts at `bfloat(0.0f)`; for each `e`, `p = bfloat(d * score)` and `acc = bfloat(acc + p)`. The sum starts at +0, so a column whose products are all -0 gives +0.
- Shared tail: `g = sigtab[as_type<ushort>(gate_logit[row])]`; `acc = bfloat(acc + bfloat(g * shared_down))`.
- No atomics; the result does not depend on thread order.
- The GPU output equals `cpuGatherReduceExact` in `tests/gpu_nax_bf16_moe_prefill_gate.zig` bit for bit.
- The output of the compact pipeline is not bit-identical to the served `DET_I32=2` path, which sums in fixed point. The A/B sweep accepts at most 4 ULP for values with magnitude at least 0.1, an absolute difference of at most 0.005, at most 30% differing elements, and at most 10% elements that differ by more than 1 ULP (`tests/gpu_nax_bf16_moe_prefill_gate.zig:1254`).

## Tests

- `gpu-nax-bf16-moe-prefill-parity: route pack, 0-ULP parity, determinism, and mutants` in `tests/gpu_nax_bf16_moe_prefill_gate.zig`: plain and shared `y_out` against `cpuGatherReduceExact` for `M` in {1, 17, 64, 65, 130} with guard words at every `M`, 3 repeated runs at `M = 65` (shared `y_out` only), and a `gate_logit` input mutant. The A/B tolerance check above runs in this test and in `gpu-nax-bf16-moe-prefill-speed: Qwen4 M-sweep standard speed gate`.
- `moe_prefill_dispatch: negative contract tests fail closed` (refuses `H % 8 != 0`, a plan mismatch, misaligned 16B `down_out`/`shared_down`/`y_out`) in `groups/nax_bf16/src/moe_prefill_dispatch.zig`.
- `TURBONAX_AIR_PROOFS` entry `nax_bf16_moe_gather_reduce_shared_bf16` in `tools/turbonax_air_check.zig` (generated against direct kernel, plus a mutant in the shared add). Stack alloca budget 0.

## Limits

- `H % 8 == 0`; `down_out` rows equal `plan.total_assignments`; `y_out` is `[plan.num_tokens, H]`.
- Shared: `shared_down` is `[M, H]`, `gate_logit` has `M` entries, `sigtab` exactly 65536.
- Plain: `shared_down`, `gate_logit` and `sigtab` must be absent.
- `inv_order` values must be below `TA`; the kernel does not check them. An assignment whose expert id was at or above `E` has no `inv_order` entry written by the route pack (see `nax_bf16_moe_prefill_route_core.md`).
- NAX device only; Metal only.
