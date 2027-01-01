# nax_bf16_moe_compact_q4g64_core

`NaxBf16MoeCompactQ4G64Core` is a Metal 4.0 matrix-unit (`matmul2d`) GEMM core for MoE prefill with MLX affine Q4 G64 expert weights. It runs only on the active tiles that the route pack wrote (`tiles`, `tile_count`). Four hook pairs parameterize one core by mode and block size (`Bm` = 64 or 128) at compile time:
- `M <= 1024` (`COMPACT_BM128_MAX_TOKENS`): `BM=128` double-buffered 1-barrier K-loop (`NaxBf16MoeCompactQ4Loader<true, true, 128>` for gate+up SwiGLU, `NaxBf16MoeCompactQ4Loader<false, false, 128>` for down).
- `M > 1024`: verbatim `main` (`9dbc4e5b`) `BM=64` single-buffered 2-barrier K-loop (`NaxBf16MoeCompactQ4Loader<true, true, 64>` for gate+up SwiGLU, `NaxBf16MoeCompactQ4Loader<false, false, 64>` for down), enforced by a 0-byte normalized Metal 4.0 LLVM AIR identity proof in `tools/turbonax_air_check.zig`.

In gate+up mode it reads token rows of `x [M, K]` through `row_map`, multiplies them by the gate and up rows of a fused `[E, 2*I, K]` weight bank, applies SwiGLU with the `sigtab` sigmoid table in registers, and writes `act [TA, I]`. In down mode it reads `act [TA, I]` in sorted row order, multiplies it by `[E, H, I]` weights, and writes `down_out [TA, H]` in sorted row order. There is no `[TA, 2*I]` intermediate buffer and no atomic scatter.

## Graph

All four graphs come from `makeCompactQ4Graph` in `groups/nax_bf16/src/moe_prefill_graphs.zig` (parameterized by `bm`): one map core with a loader in `in` and a store in `store`. Example, `nax_bf16_moe_compact_q4_g64_gateup_swiglu`:

```mermaid
flowchart LR
  subgraph G["graph nax_bf16_moe_compact_q4_g64_gateup_swiglu"]
    src["x, w_q, w_s, w_b, tiles, tile_count, row_map, sigtab"]
    in1["in slot<br/>NaxBf16MoeCompactQ4GateUpSwigluLoader"]
    c1["NaxBf16MoeCompactQ4G64Core"]
    st1["store slot<br/>NaxBf16MoeCompactQ4GateUpSwigluStore"]
    out1["y (act) [TA, I]"]
    src --> in1 --> c1 --> st1 --> out1
  end
```

`nax_bf16_moe_compact_q4_g64_gateup_swiglu` (`BM=64`) and `nax_bf16_moe_compact_q4_g64_gateup_swiglu_bm128` (`BM=128`) use `NaxBf16MoeCompactQ4GateUpSwigluLoader` / `NaxBf16MoeCompactQ4GateUpSwigluBm128Loader` and `NaxBf16MoeCompactQ4GateUpSwigluStore`. `nax_bf16_moe_compact_q4_g64_down` (`BM=64`) and `nax_bf16_moe_compact_q4_g64_down_bm128` (`BM=128`) use `NaxBf16MoeCompactQ4DownLoader` / `NaxBf16MoeCompactQ4DownBm128Loader` (operands `x`, `w_q`, `w_s`, `w_b`, `tiles`, `tile_count`) and `NaxBf16MoeCompactQ4DownStore`, and write `y` (`down_out [TA, H]`).

The loader structs hold a member alias `Impl`: `NaxBf16MoeCompactQ4Loader<Mapped, PairSwiglu, Bm>` for loaders and `NaxBf16MoeCompactQ4Store<PairSwiglu>` for stores. The loader supplies `kBm`, `fragCoord`, `loadTileCount`, `loadTileDesc`, `computeRowOffsets`, `fetchWeightQ4G64` / `storeWeightQ4G64` / `loadAFragPairPtr` (`BM=128`) or verbatim `loadWeightTileQ4G64` / `loadAFragPair` (`BM=64`), `loadBFrag`, `mma16x32x16` and `lookupSigmoid`. The store supplies `storeVec4`. The per-element `apply` and `store(float, ctx)` members are not called by the core.

## Inputs and outputs

| Graph | Buffer | Type | Shape | Notes |
|---|---|---|---|---|
| gate+up | `x` | BF16 | `[M, K]` | Token rows (`M = num_tokens`), 8-byte aligned |
| down | `x` | BF16 | `[TA, I]` | `act` from gate+up, sorted rows, 8-byte aligned |
| both | `w_q` | U32 | `[E, N, K/8]` or `[E*N, K/8]` | 8 nibbles per word, LSB first, 16-byte aligned. Gate+up: `N = 2*I`, gate rows `0..I-1`, up rows `I..2I-1`. Down: `N = H` |
| both | `w_s`, `w_b` | BF16 | `[E, N, K/64]` or `[E*N, K/64]` | Per-64 scale and bias |
| both | `tiles`, `tile_count` | U32 | from `encodeMoePrefillRoutePack` | `tiles` 16-byte aligned |
| gate+up | `row_map` | U32 | at least `[TA]` | Token id of each sorted row |
| gate+up | `sigtab` | BF16 | `[65536]` | MLX `Sigmoid<bfloat>` table (`buildSigtabHostBf16`) |
| gate+up | `y` | BF16 | `[TA, I]` | Sorted rows, 8-byte aligned |
| down | `y` | BF16 | `[TA, H]` | Sorted rows, 8-byte aligned |

Params: `MoeCompactQ4G64Params { n_dim, k_dim }` (`n_dim = 2*I` for gate+up, `H` for down). Buffer slots (checked at comptime and by host test): gate+up `x = 0` to `y = 8`, params 9; down (`BM=128` and `BM=64`) `x = 0` to `y = 6`, params 7. The tile is `m = 128` (`TILES_COMPACT_BM128`) or `m = 64` (`TILES_COMPACT_BM64`), `n = 64, k = 64`.

## Parts that can be swapped

| Slot | What a part must provide | Owner of the list |
|---|---|---|
| `in` | Member alias `Impl` to a type with `kMapped`, `kPairSwiglu`, `kBm` and the loader methods above | `makeCompactQ4Graph` (`loader_sym`) in `groups/nax_bf16/src/moe_prefill_graphs.zig` |
| `store` | Member alias `Impl` with `storeVec4(b, row, ld, col, vec<bfloat, 4>)`; a `QsChain` is unwrapped to its last hook (`qs_nax_bf16_compact_q4_unwrap_store`) | Same function (`store_sym`) |

Slot contracts: `makeMapSlots(tiles, VT_BF16, VT_F32, VT_BF16)`.

## Dispatch

- Single-owner policy (`selectCompactTilePolicy(num_tokens)` in `groups/nax_bf16/src/moe_prefill_dispatch.zig`):
  - `plan.num_tokens <= COMPACT_BM128_MAX_TOKENS` (`1024`): single `BM=128` tile list across route scan, gate+up, and down. Grid `(I / 32, maxActiveTilesBoundForBm(TA, E, 128), 1)` for gate+up and `(H / 64, maxActiveTilesBoundForBm(TA, E, 128), 1)` for down; threadgroup `(256, 1, 1)` (8 simdgroups `4x2`); double-buffered `ws` `2 * 64 * 72` BF16 = `18,432` bytes (`COMPACT_SMEM_BYTES`), 1 barrier per K=64 step (`uint2` weight prefetch overlapped with NAX MMA).
  - `plan.num_tokens > COMPACT_BM128_MAX_TOKENS`: single `BM=64` tile list across route scan, gate+up, and down (verbatim `main` `9dbc4e5b` AIR). Grid `(I / 32, maxActiveTilesBoundForBm(TA, E, 64), 1)` for gate+up and `(H / 64, maxActiveTilesBoundForBm(TA, E, 64), 1)` for down; threadgroup `(128, 1, 1)` (4 simdgroups `2x2`); single-buffered `ws` `64 * 72` BF16 = `9,216` bytes (`COMPACT_BM64_SMEM_BYTES`), 2 barriers per K=64 step (`uint4` 32-nibble load).
- A threadgroup with `gid.y >= tile_count[0]` returns at once.
- Gate+up: the 64 staged rows are 32 gate and 32 up rows, interleaved in blocks of 16. Each simdgroup holds 16 gate columns in `c0` and the matching 16 up columns in `c1`, and writes 16 `act` columns.
- Zig dispatchers in `groups/nax_bf16/src/moe_prefill_dispatch.zig`: `encodeMoeCompactQ4G64GateUpSwiglu` and `encodeMoeCompactQ4G64Down` select via `selectCompactTilePolicy` and delegate to `encodeMoeCompactQ4G64GateUpSwigluBundle` and `encodeMoeCompactQ4G64DownBundle` (which fail closed with `UnsupportedComposition` if a caller's bundle mismatches the policy). `allServedBundles()` is the single prewarm owner wired into `groups/nax_bf16/src/root.zig`. `compileAndCheckPso` requires a NAX device, `policy.tg_threads` threads, and static SMEM at most `32768` bytes. `compactDims` validates shapes against the `MoePrefillRoutePlan`.
- Ordering: the caller places `enc.memoryBarrierBuffers()` after the route pack, between gate+up and down, and before the gather-reduce.
- Chips: Metal 4.0; the core's `run` exists only when `__METAL_VERSION__ >= 400`.

## Callers

Zig dispatchers: `encodeMoeCompactQ4G64GateUpSwiglu` (`groups/nax_bf16/src/moe_prefill_dispatch.zig:675`), `encodeMoeCompactQ4G64GateUpSwigluBundle` (`:684`), `encodeMoeCompactQ4G64Down` (`:725`), `encodeMoeCompactQ4G64DownBundle` (`:734`).

- turbonax production: none. `groups/nax_bf16/src/root.zig:104` adds all four compact bundles via `moe_prefill_dispatch.allServedBundles()` to `allServedBundles`.
- qwen4 production: `src/routes/forward_dataflow.zig:9081` (gate+up, `x = mixed`, weights `e.gu_w`, `e.gu_s`, `e.gu_b`, `act_out = moe_mid`) and `:9098` (down, weights `e.dn_w`, `e.dn_s`, `e.dn_b`) in `encodeForwardStepIntoEncoder`, on the oq4e compact MoE prefill branch (see `nax_bf16_moe_prefill_route_core.md`).
- turbonax tests: `tests/gpu_nax_bf16_moe_prefill_gate.zig` gate+up `:485`, `:628`, `:1130`; `encodeMoeCompactQ4G64GateUpSwigluBundle` `:828`; down `:498`, `:641`, `:1143`; `encodeMoeCompactQ4G64DownBundle` `:886`.
- qwen4 tests: `src/shared/served_capture.zig:2975` checks that both bundles are captured (`:2995`, `:2996`).

## Exactness

- Math mode: `mlx_safe` (the `GraphEntry` default in `moe_prefill_graphs.zig`; no served row).
- Weight dequant: `bfloat(sc * float(q) + bi)`, with `sc` and `bi` read from BF16 as FP32. Each weight value is rounded once to BF16.
- `matmul2d` takes BF16 inputs and accumulates in FP32. K order per 64-step: `k..k+15`, `k+16..k+31`, then the second 32.
- Gate+up epilogue: `g = bfloat(gate_acc)`, `a = bfloat(g * sigtab[as_type<ushort>(g)])`, `out = bfloat(a * bfloat(up_acc))`: the same two BF16 roundings as `encodeSwigluJoined`.
- Down epilogue: `bfloat(acc)`.
- No atomics; one thread writes each output, so repeated runs give the same bits.
- The test shows `act` and `down_out` bit-identical to stock MLX `affine_qmm_t_nax` per expert (rows padded to at least 65) followed by `encodeSwigluJoined`.

## Tests

- `gpu-nax-bf16-moe-prefill-parity: route pack, 0-ULP parity, determinism, and mutants` in `tests/gpu_nax_bf16_moe_prefill_gate.zig`. Section 2: one expert, `M = 72`, `K = 256`, `I = 128`, `H = 256`. Section 3: `E = 16`, `K = 256`, `I = 128`, `H = 256`, `TOPK = 8`, `M` in {1, 17, 64, 65, 130}. Both compare with `expectEqualSlices` against stock `affine_qmm_t_nax` plus `encodeSwigluJoined` and check guard words. Section 3 also repeats the run 3 times at `M = 65` and compares the shared `y_out`. The mutants include truncating BF16 store shader mutants for both graphs (at most 1 ULP drift), which the exact compare catches.
- `gpu-nax-bf16-moe-prefill-speed: Qwen4 M-sweep standard speed gate`: `E = 256`, `K = 2048`, `I = 512`, `H = 2048`, `TOPK = 8`, `M` in {64, 256, 512, 1024, 2048, 4096} (file header), against the served `DET_I32=2` path.
- `moe_prefill_dispatch: negative contract tests fail closed` and `moe_prefill_dispatch: comptime ABI slots and maxActiveTilesBound` in `groups/nax_bf16/src/moe_prefill_dispatch.zig`.
- `TURBONAX_AIR_PROOFS` entries `nax_bf16_moe_compact_q4_g64_gateup_swiglu`, `nax_bf16_moe_compact_q4_g64_gateup_swiglu_bm128`, `nax_bf16_moe_compact_q4_g64_down`, and `nax_bf16_moe_compact_q4_g64_down_bm128` in `tools/turbonax_air_check.zig` (generated against direct kernel, plus a mutant each). Stack alloca budget 0.

## Limits

- Weights: MLX affine Q4 G64 with BF16 scales and biases only. The expert count of the bank must equal `plan.num_experts`.
- `K % 64 == 0`. Gate+up: `I % 32 == 0`, `x` rows equal `plan.num_tokens`, `row_map` and `sigtab` required (`sigtab` exactly 65536). Down: `H % 64 == 0`, `x` rows equal `plan.total_assignments`, `row_map` and `sigtab` must be absent.
- `y` rows equal `plan.total_assignments`. The plan must be consistent (`num_tokens * topk == total_assignments`, `max_active_tiles >= maxActiveTilesBound(TA, E)` in both `BM=128` and `BM=64` regimes).
- Alignment: `x` and `y` 8 bytes, `w_q` and `tiles` 16 bytes.
- The kernel trusts the contents of `tiles` and `row_map`; it does not check `row_map` values against the rows of `x`. Rows past `tile_rows` read the last valid row and are not stored.
- NAX device only; Metal only.
