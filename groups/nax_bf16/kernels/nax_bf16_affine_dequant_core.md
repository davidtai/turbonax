# nax_bf16_affine_dequant_core

`MlxAffineDequantCore` dequantizes a full MLX affine Q8 weight matrix (`w_q`, `w_scales`, `w_biases`) into a BF16 matrix `out [N, K]`. Each thread reads one 16-byte `uint4` pack (16 weights), applies the group's scale and bias, and writes two 16-byte `uint4` stores. The only user is the `.qmm_dq_thin` route of `encodeAffineMatmul`: for long prefills of small-N Q8 projections it dequantizes the weight once into scratch and then runs stock MLX's thin NAX BF16 GEMM on it. The file also defines the store hook `MlxAffineDequantStoreBf16`.

## Graph

Both graphs come from `makeAffineDequantGraph(bits, gs)` in `groups/nax_bf16/src/graphs.zig`. Each is a `MapCore` graph with slots `in` and `store`. Example, `nax_bf16_affine_dequant_q8_g64_bf16`:

```mermaid
flowchart LR
  subgraph G["graph nax_bf16_affine_dequant_q8_g64_bf16"]
    in["in slot<br/>MlxAffineQ8G64WeightLoader<br/>(node dequant_w_q8_g64_loader)"]
    core["MapCore kind<br/>MlxAffineDequantCore"]
    st["store slot<br/>MlxAffineDequantStoreBf16"]
    in --> core --> st
  end
  wq["w_q u32 [N, K/4]"] --> in
  ws["w_scales bf16 [N, K/G]"] --> in
  wb["w_biases bf16 [N, K/G]"] --> in
  st --> out["out bf16 [N, K]"]
```

The other graph is `nax_bf16_affine_dequant_q8_g128_bf16`, with `MlxAffineQ8G128WeightLoader` in the `in` slot. The weight hooks live in `groups/nax_bf16/kernels/nax_bf16_mlx_affine_loaders.qkh.hpp`. The core reads the buffers directly through `b.qs__op_w_q`, `b.qs__op_w_scales`, `b.qs__op_w_biases` and `b.qs__op_out`; it calls the weight hook's `dequant_pack16` and does not call the store hook's `apply`.

## Inputs and outputs

| Buffer | Type | Shape | Notes |
|---|---|---|---|
| `w_q` | uint32 | `[N, K / 4]` | Q8, 4 values per word, LSB first. Byte offset must be a multiple of 16. Slot 0. |
| `w_scales` | bfloat16 | `[N, K / G]` | One scale per group, `G` = 64 or 128. 2-byte aligned. Slot 1. |
| `w_biases` | bfloat16 | `[N, K / G]` | One bias per group. 2-byte aligned. Slot 2. |
| `out` | bfloat16 | `[N, K]` | Row-major. Byte offset must be a multiple of 16. Must not overlap an input. Slot 3. |

`Params` is `AffineDequantParams` with one field, `total_packs16` (u32, `N * K / 16`), in slot 4. The comptime block in `groups/nax_bf16/src/affine_dequant.zig` checks the slot order and the params layout.

## Parts that can be swapped

| Slot | What a part must provide | Owner of the list |
|---|---|---|
| `in` | A weight hook with `bits == 8`, `group_size % 16 == 0` (both are `QS_STATIC_ASSERT`s in the core) and `dequant_pack16(w_u4, scale, bias, out_u4)` | `makeAffineDequantGraph` and `loaderCppSymbol` in `groups/nax_bf16/src/graphs.zig` |
| `store` | `apply(qs_bf16, ctx)` writing `ctx.qs__op_out[ctx.col_idx]`; not called by the core | `node_dequant_store_bf16` in the same file |

The slot contracts are `EMBED_MAP_SLOTS` in `groups/nax_bf16/src/graphs.zig`, shared with the embedding gather graphs. The graphs are listed in `EMBED_GRAPHS` in the same file.

## Dispatch

- Grid: `(ceil(total_packs16 / 256), 1, 1)`. Threadgroup: `(256, 1, 1)` (`DEQUANT_TG_THREADS`, 8 simdgroups). Threadgroup memory: 0 bytes. The header comment, the graph and the dispatcher agree.
- Thread `tid = warp * 32 + lane` handles pack `blockIdx.x * 256 + tid` and returns if the pack index is `>= total_packs16`. The group index is `pack / (G / 16)`.
- Chips: Metal 4.0 (`__METAL_VERSION__ >= 400`). The body is empty on other targets.
- Zig dispatchers in `groups/nax_bf16/src/affine_dequant.zig`: `encodeAffineDequant` (pipeline from the cache) and `encodeAffineDequantWithPso` (caller pipeline). Both call `validateOperands`, which selects the bundle with `bundleForFormat` (`dequant_q8_g64_bundle` or `dequant_q8_g128_bundle`). The encode step checks `pso.kernel_id`, SIMD width 32 and `max_tg_threads >= 256`, then validates `DEQUANT_CONTRACT`. `allServedBundles` lists both bundles for AOT capture.

## Callers

The one production caller in turbonax is `encodeAffineMatmul` at `groups/nax_bf16/src/affine_matmul.zig:974` (`encodeAffineDequantWithPso`). After it, the code places `enc.memoryBarrierBuffers()` and calls `qs_ops.mlx_nax_gemm.bf16GemmMlxNax` on the dequantized scratch. `planAffineMatmul` selects this route (`.qmm_dq_thin`, `groups/nax_bf16/src/affine_matmul.zig:637`) only when all of these hold: `bits == 8`, `group_size` 64 or 128, `M >= DQ_THIN_MIN_M` (4096), `N <= DQ_THIN_MAX_N` (32), `w_offset % 16 == 0`, the stock GEMM kind is `.thin`, and the scratch fits in `DQ_THIN_MAX_SCRATCH_BYTES` (32 MiB). `bundleForFormat` is also called at `groups/nax_bf16/src/affine_matmul.zig:645`. `groups/nax_bf16/src/root.zig:111` adds the bundles to `allServedBundles`.

Callers of `encodeAffineMatmul`:

- turbonax production: none outside the group.
- qwen4 production: `src/shared/linear_dispatch.zig:226` (`encodeLinear`, `.affine` arm). The route is picked at run time from `M`, `N` and the format. The thin shapes in the planner test and the qwen4 capture are 32 x 2048 (`in_proj_a`, `in_proj_b`), 4 x 8192 (`hc_block_inject`) and 1 x 2048 (`shared_expert_gate`). The `encodeLinear` call sites for these weights that can run with `M > 16` are `src/routes/forward_dataflow.zig:720` (`w_inj`), `:3801` (`shared_expert_gate`), and `:6937`, `:6938` (`in_proj_a`, `in_proj_b`). The joined `in_proj_ab` at `:6583` has `N = 64`, above `DQ_THIN_MAX_N`, so it does not take this route. The direct `encodeAffineMatmul` calls at `src/routes/forward_dataflow.zig:913` to `:916` run only at `M = 1` and never take this route.
- qwen4 AOT capture: `src/shared/served_capture.zig:2449` encodes the three thin shapes at `M = 4096` and `4097` with Q8-G64, which captures the G64 bundle. The G128 bundle is captured by the `allServedBundles()` loop at `:2194`.
- turbonax tests: `tests/gpu_nax_bf16_affine_gate.zig:780` (direct `encodeAffineDequantWithPso`) and `:857` (`encodeAffineMatmul` on `.qmm_dq_thin`).
- qwen4 tests: `src/shared/served_capture.zig:2989`, `:2990` read the bundle names.

## Exactness

- Math mode: `mlx_safe`. No served TSV row names these graphs, so the generator default applies (`resolveGraphMathMode` in `tools/turbonax_fusion_gen.zig`).
- `dequant_pack16` (in `nax_bf16_mlx_affine_loaders.qkh.hpp`) splits each of the four words into `uchar4` and computes `scale * d + bias` in `bfloat` for each of the 16 values. This is the arithmetic of MLX `affine_dequantize`. The header states 0-ULP bit-exactness with `affine_dequantize` under `.mlx_safe`.
- There is no reduction, so the result does not depend on the grid or the thread order.

## Tests

- `host: affine_dequant valid plans and fail-closed refusals` in `groups/nax_bf16/src/affine_dequant.zig` (G64 and G128 plans and grid sizes; unsupported format, dtype, shape, 16-byte alignment and alias refusals).
- The comptime ABI block in `groups/nax_bf16/src/affine_dequant.zig` (buffer order, params slot and size).
- `host: affine_matmul qmm_dq_thin switch rows, boundaries, and scratch refusals` in `groups/nax_bf16/src/affine_matmul.zig` (route thresholds and scratch dtype, size, alignment and alias refusals).
- `gpu-nax-bf16-affine-parity: 0-ULP vs MLX 0.33.0, f64 oracle, rt_jit==0, and embed GPU mutants` in `tests/gpu_nax_bf16_affine_gate.zig`. It runs `runDqThinParityCase` for `q8_g64_in_proj_ab_m4096`, `q8_g64_hc_block_inject_m4096`, `q8_g64_shared_exp_gate_m4096` and `q8_g128_tiny_n32_m4096` (0-ULP against stock `affine_dequantize` plus `bf16GemmMlxNax`, f64 oracle, no runtime compile). It also runs the GPU mutant `affine_dequant_q8_bias_sign` on `nax_bf16_affine_dequant_core_q8_g64` (N = 32, K = 2048) against stock `affine_dequantize`.
- qwen4: `served_capture: oq4e_compact_moe captures compact MoE prefill bundles and qmm_dq_thin dequant + thin BF16 NAX GEMM` in `src/shared/served_capture.zig:2975`.

## Limits

- 8-bit only (`QS_STATIC_ASSERT(WL::bits == 8u)`). Only G64 and G128 have graphs; `bundleForFormat` refuses other formats with `error.UnsupportedFormat`.
- `K % group_size == 0`; `w_q` and `out` 16-byte aligned; scales and biases 2-byte aligned; `0 < N * K / 16 <= 2^32 - 1`.
- `out` must not overlap `w_q`, `w_scales` or `w_biases` (`AliasedOutput`). Buffer sizes are checked (`BufferTooSmall`).
- `encodeAffineMatmulWithPlanAndPso` refuses a `.qmm_dq_thin` plan (`error.UnsupportedFormat`); this route runs only through `encodeAffineMatmul`.
- Metal only.
