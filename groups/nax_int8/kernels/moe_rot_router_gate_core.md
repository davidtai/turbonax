# moe_rot_router_gate_core

`MoeRotRouterGateCore` is the MoE prologue. In one launch it rotates the hidden rows `x_in` with the H256 signed Hadamard transform into `x_rot`, computes the shared-expert gate dot product `x_in · w_sg` into `sg_logit`, and computes the router logits `x_in @ w_r` into `r_logits`. It is a KGDAG `MapCore`. The same file holds the input loader, the logits store hook and the rotated-output store.

## Graph

This is the graph `nax_int8_moe_rot_router_gate_k2048_e256_bf16` from `groups/nax_int8/src/graphs.zig`. The `in` slot holds `RotRouterGateInputLoader` whose epilogue is `Fwht256TransformHook` from `fwht256_row_core.qkh.hpp`. The `store` slot holds `XRotBf16Vec8Store` whose prologue is `RouterGateLogitsStoreHook`.

```mermaid
flowchart LR
  subgraph G["graph nax_int8_moe_rot_router_gate_k2048_e256_bf16"]
    x["x_in<br/>BF16 [M, 2048]"]
    wr["w_r<br/>BF16 [2048, 256]"]
    wsg["w_sg<br/>BF16 [2048]"]
    in["in slot<br/>RotRouterGateInputLoader"]
    fwht["in epilogue<br/>Fwht256TransformHook<br/>from fwht256_row_core"]
    core["MoeRotRouterGateCore<br/>map core, 256 threads"]
    pro["store prologue<br/>RouterGateLogitsStoreHook"]
    st["store slot<br/>XRotBf16Vec8Store"]
    xr["x_rot<br/>BF16 [M, 2048]"]
    rl["r_logits<br/>BF16 [M, 256]"]
    sg["sg_logit<br/>BF16 [M]"]
    x --> in
    wr --> in
    wsg --> in
    in --> fwht --> core
    core --> pro --> st --> xr
    pro --> rl
    pro --> sg
  end
```

The core reads no buffer directly; all loads go through `RotRouterGateInputLoader` and all stores through the two store hooks.

- `RotRouterGateInputLoader` (node `nax_int8_rot_router_gate_input_loader`): fills `in`; reads `x_in`, `w_r`, `w_sg`.
- `Fwht256TransformHook` (node `nax_int8_fwht256_transform_hook`, defined in `fwht256_row_core.qkh.hpp`): fills the `in` epilogue; provides `apply_sign_mask8<K>` and `fwht256_scaled` so the butterfly is shared with the SwiGLU+rotation core.
- `RouterGateLogitsStoreHook` (node `nax_int8_router_gate_logits_store_hook`): prologue of the store chain; writes `r_logits` and `sg_logit`.
- `XRotBf16Vec8Store` (node `nax_int8_xrot_bf16_vec8_store`): leaf store; writes 8 BF16 elements to `x_rot` with one `uint4` store.

## Inputs and outputs

| Buffer | Type | Shape | Layout |
|---|---|---|---|
| `x_in` | BF16 | `[M, K]` (`K = 2048`) | Row-contiguous, read-only, 16-byte aligned base offset |
| `w_r` | BF16 | `[K, E]` (`[2048, 256]`), pre-transposed | Row-contiguous, read-only |
| `w_sg` | BF16 | `[K]` or `[K, 1]` | Row-contiguous, read-only, 16-byte aligned base offset |
| `x_rot` | BF16 | `[M, K]` | Row-contiguous, output, 16-byte aligned base offset |
| `r_logits` | BF16 | `[M, E]` | Row-contiguous, output |
| `sg_logit` | BF16 | `[M]` or `[M, 1]` | Row-contiguous, output |
| Params | `MoeRotRouterGateParams` | `.m_rows: u32` | Inline parameter buffer |

The core tile is `m = 1, n = 256, k = 2048` (`TILES_ROT_ROUTER_GATE`). Constants come from `graphs.zig`: `SUPPORTED_K_OUT = 2048`, `SUPPORTED_EXPERTS = 256`, `ROUTER_MAX_M = 16`, passed as `TNX_SUPPORTED_K_OUT` and `TNX_SUPPORTED_EXPERTS`. The buffer slot indices are derived at compile time (`bufSlot` in `src/moe_route_gate.zig`).

## Parts that can be swapped

| Slot | What it must provide | Owner of the list |
|---|---|---|
| `in` | `kK`, `kE`, `load_x_and_wsg_8`, `stage_x_row<K>`, `wr_col_ptr` | `groups/nax_int8/src/graphs.zig` |
| `in` epilogue | `apply_sign_mask8<K>` and `fwht256_scaled` over 8 values per lane | `fwht256_row_core.qkh.hpp`; node declared in `src/graphs.zig` |
| `store` | `store_sg(b, m, val)`, `store_rlogit(b, m, e_dim, col, val)`, `store_xrot_8(b, x_row, k_local, v0..v7)` | `groups/nax_int8/src/graphs.zig` |

`MAP_SLOTS_ROT_ROUTER_GATE` in `src/graphs.zig` gives the slot contracts. The sign table is included as `SIGN_LUT_HEADER` by the generated source. `build.zig` passes every `.qkh.hpp` file under `groups/` to the generator.

## Dispatch

- Grid: `(1 + E / 8, M, 1)` (33 by M for E = 256). Threadgroup: `(256, 1, 1)`.
- Threadgroup memory: `K * 2 + 1024` bytes = 5120 bytes at K = 2048 (`x_tg[K]` BF16 staged input plus `red_r[256]` FP32 partial sums), matching `smem_bytes<Binding>()`.
- Threadgroup `tg_x == 0` runs the rotation and the shared gate dot. Threadgroups `tg_x >= 1` each compute 8 router columns: 32 quarter-simdgroups divide K into chunks of `K / 32` (`K_CHUNK`), 4 FMAs unrolled, partial sums reduced in `red_r`.
- Chips: Metal 4.0. `encodeMoeRotRouterGate` in `groups/nax_int8/src/moe_route_gate.zig` refuses a non-Metal device and checks SIMD width 32 and at least 256 threads per threadgroup.
- Zig dispatcher: `encodeMoeRotRouterGate` (re-exported from `root.zig`). `ROT_ROUTER_GATE_CONTRACT` validates shapes, dtypes, layout and 16-byte alignment first. The caller must place `enc.memoryBarrierBuffers()` before the call when `x_in` was written earlier in the same encoder.

## Exactness

- Math mode: `mlx_safe` (`resolveGraphMathMode` in `tools/turbonax_fusion_gen.zig`). The header states `allocas = 0`, no outlined helpers, and 0-bit difference from `FUSED_MOE_MODE == 17` in `src/w8a8/hint8_moe_fused.metal` (`hint8_moe_rot_router_gate`).
- Shared gate dot: `metal::fma` over pairs `(x0[i], w0[i])` then `(x1[i], w1[i])` in the order shown in `run`, `simd_sum` per simdgroup, then one sum of `red_r[0..7]` in ascending order and a BF16 round on store.
- Rotation: `apply_sign_mask8<K>` applies the SplitMix64 sign mask, then `fwht256_scaled` runs the butterfly across the 32 lanes of the simdgroup.
- Router logits: `metal::fma` in four-step unrolled K order within each quarter-simdgroup chunk, then the 32 partial sums `red_r[g*8 + col]` added in ascending `g` and rounded to BF16.

## Tests

- `gpu-parity: served-dispatch PR1 per-row bit-exact (distinct sentinels + guard) + derived f64 oracle` and `gpu-abba: served-dispatch PR1 per-row bit-exact + count-weighted A/B/B/A` in `tests/gpu_served_dispatch_gate.zig` cover the `moe_rot_router_gate` rows.
- `host: GROUP_SMALL_M_CONTRACT and ROT_ROUTER_GATE_CONTRACT accept every covered row and refuse out-of-range shapes` in `tests/gpu_served_dispatch_gate.zig`.
- The all-shader AIR lint and fast-math check in `tools/turbonax_air_check.zig` compiles and checks the generated shader.

## Limits

- `K = 2048` and `E = 256` are fixed by the contract (`ROUTER_K_DIM`, `ROUTER_E_DIM`). The header's static asserts also require `K % 256 == 0` and `K <= 4096`, `E % 8 == 0`, and `(K / 32) % 4 == 0`.
- `M` is 1 to 16 (`ROUTER_MAX_M`); `M = 0` is refused.
- `x_in`, `w_sg` and `x_rot` base byte offsets must be 16-byte aligned.
- `w_r` is a `[K, E]` pre-transposed weight; a `[E, K]` layout is not accepted.
- Metal only.
