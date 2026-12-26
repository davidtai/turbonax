# hint4l_moe_decode_s1_core

`Hint4lMoeDecodeS1SharedFastCore` computes the HINT4L-G16 Expert stage-1 projection for a small decode batch: for each routed expert pair it multiplies the pre-rotated BF16 activation by the 4-bit gate/up weights, applies the block scales, and writes BF16 gate and up rows. In the same launch it also multiplies the activation by the shared expert's INT8 gate/up weights. It is the v2 form of v1 `hint4l_moe_gemv_s1_shared_fast_sgs2_r2` (`HINT4_MOE_MODE == 15`, `WITH_SHARED_S1 == 1`, `FAST_ROWS_SG == 2`, `SGS == 2`) for token counts M = 1, 2 and 3. It is a KGDAG map core; the same file holds its loader constants, its M-policy hooks, the shared-expert helper and the BF16 store.

## Graph

This is the graph `nax_int8_hint4l_moe_gemv_s1_shared_fast_sgs2_r2_m1_bf16` from `groups/nax_int8/src/graphs.zig` (`makeH4DecodeS1Graph`). The `m2` and `m3` graphs have the same shape; only their `in` epilogue hook and tile M differ.

```mermaid
flowchart LR
  subgraph G["graph nax_int8_hint4l_moe_gemv_s1_shared_fast_sgs2_r2_m1_bf16"]
    inb["x_rot [M, 2048] BF16, w [E, 1024, 1024] U8, ms [E, 1024, 8] U64,<br/>ws [E, 1024, 8] FP32, inds [M*8] U32"]
    shb["w_sgu [1024, 2048] INT8, ws_sgu [8, 1024] FP32"]
    in["in slot<br/>Hint4lDecodeS1Loader<br/>(constants only)"]
    epi["in epilogue<br/>Stage1DecodeSharedM1Hook<br/>(kMTok = 1)"]
    core["Hint4lMoeDecodeS1SharedFastCore<br/>map core, 2 simdgroups, zero SMEM"]
    st["store slot<br/>Hint4lDecodeS1Bf16Store<br/>(y_ptr)"]
    y["y<br/>BF16 [M*9, 1024]"]
    inb --> in --> core
    shb --> core
    in -.-> epi -.-> core
    core --> st --> y
  end
```

The core reads the buffers itself through the generated `Bindings`; the hooks are compile-time carriers:

- `Hint4lDecodeS1Loader` (node `nax_int8_h4_decode_s1_m1_loader`) fills `in`. Its probe (`refHint4lDecode`) only records the call. It is a `hook_prologue` node with epilogue pointer to the M hook.
- `Stage1DecodeSharedM1Hook`, `Stage1DecodeSharedM2Hook` and `Stage1DecodeSharedM3Hook` (nodes `nax_int8_h4_decode_s1_m1_hook`, `_m2_hook`, `_m3_hook`) are the `in` epilogue. Each carries one constant, `kMTok = 1`, `2` or `3`; they have no operands and no context.
- The core unwraps `Binding::in_t` with `qs_h4_s1_unwrap_in`: a bare loader gives `M1` policy, a `QsChain<Pro, Mid, Epi>` gives `Mid` as loader and `Epi` as policy.
- `Hint4lDecodeS1Bf16Store` (node `nax_int8_h4_decode_s1_bf16_store`) fills `store`. Its `y_ptr(b)` returns `b.qs__op_y` as a `device bfloat*`; the core calls `y_ptr` to write the outputs.
- `qs_hooks::Hint4lDecodeS1SharedHook` is not a node. The core calls its `maybe_run_shared` directly, and its `dot16_i8_lowreg_dev` and `dot16_i8_2row_lowreg_dev` helpers serve the shared expert path.

## Inputs and outputs

From `Hint4lDecodeS1Spec` and `HINT4L_DECODE_S1_CONTRACT` in `groups/nax_int8/src/hint4l_moe_decode.zig`. M is the token count; E is the expert count; total pairs = `8 * M`; total rows = `9 * M`.

| Buffer | Role | Type | Shape | Layout |
|---|---|---|---|---|
| `x_rot` | read only | BF16 | `[M, 2048]` | Row-contiguous, 16-byte aligned offset |
| `w` | read only | U8 | `[E, 1024, 1024]` | Row-contiguous packed 4-bit HINT4L-G16 (1024 nibbles per 512 bytes), 16-byte aligned |
| `ms` | read only | U64 | `[E, 1024, 8]` | Row-contiguous: eight 64-bit selector bitmaps per output row (16 selectors of 4 bits per 256-value block), 8-byte aligned |
| `ws` | read only | FP32 | `[E, 1024, 8]` | Row-contiguous block scales, 8 per output row |
| `inds` | read only | U32 | `[M * 8]` | Flat router top-K expert indices; pair `p` uses `inds[p]` |
| `w_sgu` | read only | INT8 | `[1024, 2048]` | Row-contiguous shared expert gate/up weights, 16-byte aligned offset |
| `ws_sgu` | read only | FP32 | `[8, 1024]` | Block-major `[NB, N]`: `ws_sgu[g * 1024 + n]` |
| `y` | write only | BF16 | `[M * 9, 1024]` | Row-contiguous. Rows `0..M*8` are routed pairs; rows `M*8..M*9` are the shared expert rows |

Neither the graph nor the contract has scalar parameters: the three graphs have no params binding (`assertZeroParams` in `src/hint4l_moe_decode.zig`). Buffer slots are taken from the graph ABI with `bufSlot`; the `m1`, `m2` and `m3` graphs must give each name the same slot (`comptime` block in `encodeHint4lMoeDecodeS1SharedFastWithPso`).

## Parts that can be swapped

| Slot | What it must provide | Owner of the list |
|---|---|---|
| `in` | A loader carrying `kK`, `kN`, `kTopk`, `kFastRowsSg`, `kSgs` as `QS_STATIC_CONSTEXPR int` | Node declarations in `groups/nax_int8/src/graphs.zig` (`makeH4DecodeS1Loader`) |
| `in` epilogue | A policy struct with `kMTok` in 1 to 3 | Same file (`makeH4DecodeS1SharedHook`) |
| `store` | A struct with `y_ptr(b)` returning a `device bfloat*` | Same file (`node_h4_decode_s1_store`) |

`MAP_SLOTS_H4_DECODE_S1` in `src/graphs.zig` gives the slot contracts: `in` and `store` are BF16 to BF16 at row-segment granularity, with the tile heights `m = 1, 2, 3` and `n = 4`, `k = 2048` (`TILES_H4_DECODE_S1`). Only the three M graphs exist; a new M needs a new hook, loader, graph and bundle. The source unit list is `v2_kernel_units` in `build.zig`.

## Dispatch

- Grid for the contract: `(1, 256, 9 * M)`. Threadgroup: `(32, 2, 1)` (`S1_SGS = 2`), 64 threads.
- Threadgroup memory: 0 bytes (`smem_bytes()` returns 0); no barrier.
- Mapping from threadgroup ids: `pair = tgid.z`, `n0 = (tgid.y * 2 + simdgroup) * 2`, `lane = thread_index_in_simdgroup`. A pair index below `8 * M` is a routed pair; `8 * M` to `9 * M - 1` is token `pair - 8 * M` of the shared expert.
- Routed pair: each lane owns 4 blocks (`blk4 = lane >> 3`) and a 32-value activation slice (`chunk32 = lane & 7`). It reads two `uint4` weight packs per 256-value block (row `n0` and row `n0 + 1`), and two 16-value BF16 slices of `x_rot`, decodes the 4-bit weights to FP32 with the private table `TNX_HINT4_LUT_G16_F32[256]`, and calls `metal::dot` on four-value vectors. The block result is `metal::fma(d0 + d1, ws, acc)`. The loop over the eight 256-value blocks prefetches block `g0 + 4`.
- Shared pair: lanes `0..15` and `16..31` of the simdgroup each take every other block and compute `metal::fma(dot16, ws_sgu, acc)` with INT8 weights `w_sgu`.
- Reduction: `metal::simd_sum` per row; lane 0 writes `bfloat(total)` to `y`.
- Defines from the build: `TNX_H4_DECODE_S1_K`, `TNX_H4_DECODE_S1_N`, `TNX_H4_DECODE_S1_TOPK`, `TNX_H4_DECODE_S1_FAST_ROWS_SG`, `TNX_H4_DECODE_S1_SGS`, emitted by `turbonax-fusion-gen` from `graphs.H4_DECODE_S1_*`.
- Chips: Metal 4.0 only (`__METAL_VERSION__ >= 400`).
- Zig dispatcher: `encodeHint4lMoeDecodeS1SharedFast` and `encodeHint4lMoeDecodeS1SharedFastWithPso` in `groups/nax_int8/src/hint4l_moe_decode.zig` (re-exported as `nax_int8.encodeHint4lMoeDecodeS1SharedFast`). It validates `HINT4L_DECODE_S1_CONTRACT`, picks the bundle for M with `stage1BundleForM`, refuses a non-Metal device, refuses fewer than 64 threads per threadgroup, and refuses a PSO whose `kernel_id` is not the M bundle's (`UnvalidatedDispatch`).

## Exactness

- Math mode: `mlx_safe` for the three served rows (`hint4l_moe_gemv_s1_shared_fast_sgs2_r2`), read from the served table by `resolveGraphMathMode`.
- The header states 0-ULP equivalence with v1 `src/hint4l/moe.metal` (`HINT4_MOE_MODE == 15`): `L79` (`M=1`), `L95` (`M=2`) and `L35` (`M=3`). The v1 paths are `hint4l_moe_gemv_s1_shared_fast_sgs2_r2` with `T=bfloat16, XT=bfloat16, K=2048, N=1024, K_TOP=8, IS_STAGE1=1, TG=(32,2,1), SMEM=0`.
- Accumulation order: per 256-value block, two 16-value dots per register pair are summed `d0 + d1` and folded with `metal::fma(d, ws, acc)`. Blocks are visited in ascending order. The shared expert folds `metal::fma(dot16, ws_s0, s_acc0)` the same way. The 16 lanes reduce with `metal::simd_sum`.
- Output rounding: `bfloat(total)` on write.
- The header lists zero static threadgroup memory and no stack allocas. The all-shader AIR lint in `tools/turbonax_air_check.zig` gives these shaders the default budget of 0 allocas.

## Tests

- `gpu-hint4l-decode-parity: served-dispatch PR11 HINT4L decode MoE S1(M=1..3)+S2(M=1..3) 6-row bit-exact + GPU mutants` and `gpu-hint4l-decode-abba: served-dispatch PR11 HINT4L decode MoE S1(M=1..3)+S2(M=1..3) 6-row bit-exact + paired A/B/B/A` in `tests/gpu_served_dispatch_gate.zig`. The per-row gate is in `tests/gpu_hint4l_moe_decode_gate.zig`: it compares each of the three S1 graphs bit for bit against the verbatim v1 Metal source with guarded outputs. Its mutant suite has one mutant per compiled M graph: `h4_s1_m1_routed_lut_shift` (XOR one LUT selector), `h4_s1_m2_shared_fma_scale` (negate the shared-expert scale) and `h4_s1_m3_routed_fma_scale` (negate the routed scale), plus three mutants for Stage-2.
- `gpu-pr12-l35-d1d-parity: served-dispatch PR12 L35 (M=3 S1) + GDN decode_1disp (L93 TL=1, L203 TL=8) bit-exact + oracles + 3 GPU mutants` and `gpu-pr12-l35-d1d-abba: ...` in `tests/gpu_served_dispatch_gate.zig` also run the M=3 S1 graph (`L35`).
- `host: HINT4L_DECODE_S1_CONTRACT accepts min/max Domain and refuses one-past & misalignments` and `host: WithPso refuses mismatched M-specialization PSO kernel_id before binding` in `groups/nax_int8/src/hint4l_moe_decode.zig`.
- `host: generated served-dispatch table invariants and coverage accounting` in `tests/gpu_served_dispatch_gate.zig` checks the served table rows against the dispatcher.
- The all-shader AIR lint in `tools/turbonax_air_check.zig` compiles and checks the three generated shaders.

## Shared expert alone: `Hint4lMoeDecodeS1SharedRowsCore`

A drafted check step of 4 to 8 rows must give every row the bits of plain decode. Its routed experts run in `Hint4lMoeGroupedS1Core`, which has the sums of this file's routed path. Its shared expert runs in `Hint4lMoeDecodeS1SharedRowsCore`, graph `nax_int8_hint4l_moe_gemv_s1_shared_rows_sgs2_r2_bf16`.

- The core calls the same `Hint4lDecodeS1SharedHook::maybe_run_shared` as the kernel above, for one row of `x_rot` per threadgroup `z`. It has no arithmetic of its own.
- Buffers: `x_rot [M, 2048]` BF16 (16-byte aligned), `w_sgu [1024, 2048]` INT8 (16-byte aligned), `ws_sgu [8, 1024]` FP32, `y [M, 1024]` BF16. No scalar parameters: M is the grid's `z`, 1 to 8.
- Grid `(1, 256, M)`, threadgroup `(32, 2, 1)`, no threadgroup memory, no barrier. Math mode: the default of the generator, `mlx_safe`.
- Zig dispatcher: `encodeHint4lMoeDecodeS1SharedRows` with `HINT4L_DECODE_S1_SHARED_ROWS_CONTRACT` in `groups/nax_int8/src/hint4l_moe_decode.zig`.
- Tests: `gpu-hint4l-check-rows: ...` in `tests/gpu_hint4l_check_rows_test.zig` compares the routed and the shared path with this file's M=1 kernel, bit for bit, on random values and on sums half way between two BF16 values. A GPU mutant that takes the exact variant of the shared hook must differ. Step: `gpu-hint4l-check-rows-parity`. `host: HINT4L_DECODE_S1_SHARED_ROWS_CONTRACT accepts 1 to 8 rows and refuses wrong shapes and offsets`.

## Limits

- `M` of `Hint4lMoeDecodeS1SharedFastCore` must be 1, 2 or 3. M = 0, M = 4 or more is refused. The M=3 graph is the last one compiled.
- `E` must be 1 to 256 (`SUPPORTED_EXPERTS`). Every other shape is fixed: K = 2048, N = 1024, top-K = 8.
- Byte offsets: `x_rot`, `w` and `w_sgu` 16-byte aligned; `ms` 8-byte aligned.
- The compile-time checks in the header require `FAST_ROWS_SG` in {1, 2} and `SGS == 2`; the served graphs use `FAST_ROWS_SG == 2`.
- The graph has no scalar parameters, so the token count is fixed by the bundle the caller selects. The dispatch code does not add a barrier; ordering against an earlier write of `x_rot` in the same encoder is the caller's job.
- The v1 `HINT4` table is duplicated here as `TNX_HINT4_LUT_G16_F32`; this file does not include `hint4l_lut_g16.qkh.hpp`.
- Metal only.
