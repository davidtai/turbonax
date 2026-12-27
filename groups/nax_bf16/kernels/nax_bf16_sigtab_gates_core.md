# nax_bf16_sigtab_gates_core

This file holds one generic elementwise map core, `ElemMap1DCore`, four BF16 loader hooks that read a 65,536-entry sigmoid lookup table (`sigtab`), and one store hook, `ElemStoreBf16Hw`. The table maps each BF16 bit pattern to the result of MLX Metal `Sigmoid<bfloat>`; the host builds it with `buildSigtabHostBf16` in `groups/nax_bf16/src/sigtab_gates_dispatch.zig`. The four graphs compute a sigmoid gate multiply `y = x * sigmoid(gate)` with an optional gate group size, the same gate multiply on 4D strided `[B, S, H, D]` views, SwiGLU on separate `gate` and `up` buffers, and SwiGLU on a joined `[rows, 2F]` buffer. Each thread computes one output element.

## Graph

All four graphs come from `makeSigtabElemGraph` in `groups/nax_bf16/src/oq4e_graphs.zig`: `ElemMap1DCore` with a loader in `in` and `ElemStoreBf16Hw` in `store`. Example, `nax_bf16_sigtab_swiglu_joined_bf16`:

```mermaid
flowchart LR
  subgraph G["graph nax_bf16_sigtab_swiglu_joined_bf16"]
    src["both [rows, 2F], sigtab [65536]"]
    in1["in slot<br/>SigtabSwigluJoinedBf16Loader"]
    c1["ElemMap1DCore"]
    st1["store slot<br/>ElemStoreBf16Hw"]
    out1["y_out [rows, F]"]
    src --> in1 --> c1 --> st1 --> out1
  end
```

`nax_bf16_sigtab_sigmoid_gate_mul_bf16` uses `SigtabSigmoidGateMulBf16Loader` (`x`, `gate`, `sigtab`, `group_size`). `nax_bf16_sigtab_strided_sigmoid_gate_mul_bf16` uses `SigtabStridedSigmoidGateMulBf16Loader` (`x`, `gate`, `sigtab`, `d_dim`, `h_dim`, `s_dim`, `xs0` to `xs3`, `gs0` to `gs3`). `nax_bf16_sigtab_swiglu_bf16` uses `SigtabSwigluBf16Loader` (`gate`, `up`, `sigtab`). The core sets `coord.col_idx = i` and calls `Binding::eval_in` then `Binding::eval_store`.

## Inputs and outputs

| Graph | Buffer | Type | Shape | Notes |
|---|---|---|---|---|
| gate_mul | `x` | BF16 | `n` elements, any rank | Row-contiguous |
| gate_mul | `gate` | BF16 | at least `ceil(n / group_size)` | Index `i` when `group_size == 1`, else `i / group_size` |
| strided | `x`, `gate` | BF16 | 4D `[B, S, H, D]` views | Element strides `x_strides`, `gate_strides`; the buffer must hold the strided span |
| swiglu | `gate`, `up` | BF16 | `n` elements | Row-contiguous |
| joined | `both` | BF16 | `[rows, 2F]` | `gate = [:, 0..F)`, `up = [:, F..2F)` |
| all | `sigtab` | BF16 | `[65536]` | Rank 1 |
| all | `y_out` | BF16 | `n` elements (joined: `[rows, F]`) | Row-contiguous |

Params: `SigtabGateMulParams { n_elems, group_size }`; `SigtabStridedGateMulParams { n_elems, d_dim, h_dim, s_dim, xs0, xs1, xs2, xs3, gs0, gs1, gs2, gs3 }`; `SigtabSwigluParams { n_elems }`; `SigtabSwigluJoinedParams { n_elems, f_dim }`. The tiles are `SIGTAB_TILES`: `{1, 64, 16}` and `{16, 16, 16}`.

## Parts that can be swapped

| Slot | What a part must provide | Owner of the list |
|---|---|---|
| `in` | `apply(ctx)` returning `float` for element `ctx.col_idx` | `makeSigtabLoaderNode` and the four `makeSigtabElemGraph` calls in `groups/nax_bf16/src/oq4e_graphs.zig` |
| `store` | `apply(float, ctx)` that writes `ctx.qs__op_y_out[ctx.col_idx]` | `node_elem_store_bf16_hw`, same file |

Slot contracts: element granularity, `in` BF16 to F32, `store` F32 to BF16.

## Dispatch

- Grid `(ceil(n_elems / 256), 1, 1)`, threadgroup `(256, 1, 1)` (8 simdgroups), 0 bytes SMEM. Threads with `i >= n_elems` return.
- Zig dispatchers in `groups/nax_bf16/src/sigtab_gates_dispatch.zig`: `encodeSigmoidGateMul`, `encodeStridedSigmoidGateMul`, `encodeSwiglu`, `encodeSwigluJoined`. Each validates with an `op_contract`, compiles or fetches the bundle, refuses a PSO with `max_tg_threads < 256` (`error.OccupancyFloorViolated`), and binds buffers at the ABI-derived slots.
- Host table: `bf16SigmoidBits` and `buildSigtabHostBf16`. The file also has `f16SigmoidBits` and `buildSigtabHostF16`; these graphs do not use them.
- No NAX requirement. Chips: Metal (`METAL_ONLY_BACKEND`); the core body runs only under `__METAL_VERSION__`.

## Callers

Zig dispatchers in `groups/nax_bf16/src/sigtab_gates_dispatch.zig`: `encodeSigmoidGateMul` (`:156`), `encodeStridedSigmoidGateMul` (`:262`), `encodeSwiglu` (`:354`), `encodeSwigluJoined` (`:432`), `buildSigtabHostBf16` (`:90`). No caller in turbonax `groups/` or `src/`.

- `encodeSigmoidGateMul`:
  - qwen4 production: `src/routes/forward_dataflow.zig:8179` (`encodeForwardStepIntoEncoder`, oq4e full-attention output gate, `group_size = 1`); `src/shared/drafter_mtp.zig:1978` (`encodeMtpDraftChain`, `group_size = 1`).
  - qwen4 `src/routes/gpu_step.zig:647` is in `executeOq4eSingleCmdBufStep`, which only `tests/gpu_qwen4_model_parity_test.zig:1009` calls.
  - turbonax tests: `tests/gpu_oq4e_gdn_attn_lm_gate.zig:1653`.
- `encodeSwigluJoined`:
  - qwen4 production: `src/routes/forward_dataflow.zig:4558` (`encodeMoeM1Impl`) and `:9252` (`encodeForwardStepIntoEncoder`), each after a grouped `encodeMoe` gate+up.
  - turbonax tests: `tests/gpu_nax_bf16_moe_prefill_gate.zig:511`, `:736`, `:1074`; `tests/gpu_oq4e_moe_decode_gate.zig:564`, `:1275`.
- `encodeSwiglu`: No caller outside tests in turbonax main 7ce97898 or qwen4 e7d3741f. Its only call is qwen4 `src/routes/gpu_step.zig:682` in the test-only `executeOq4eSingleCmdBufStep`.
- `encodeStridedSigmoidGateMul`: No caller outside tests in turbonax main 7ce97898 or qwen4 e7d3741f. No test calls it either.
- `buildSigtabHostBf16`: qwen4 production `src/shared/model_weights.zig:3909` (`loadModelWeightsWithSink`) builds `sigtab_bf16` at load time. Tests: turbonax `tests/gpu_nax_bf16_moe_prefill_gate.zig:359`, `tests/gpu_oq4e_gdn_attn_lm_gate.zig:1479`, `tests/gpu_oq4e_moe_decode_gate.zig:524`, `:1152`, `tests/gpu_pkg_c_gemm_gather_gate.zig:180`; qwen4 `tests/gpu_qwen4_model_parity_test.zig:944`.
- The same table is also an input of `NaxBf16MoeCompactQ4G64Core`, `NaxBf16MoeGatherReduceCore`, `HcAffineQ8G64PrefillNormCore` and `HcAffineQ8G64PrefillUpMixCore`, and of the SwiGLU paths in `groups/gemm_gather/kernels/gather_qmm_nax_core.qkh.hpp`.

## Exactness

- Math mode: `mlx_safe` (the four entries in `GRAPHS` of `oq4e_graphs.zig`).
- Table: `bf16SigmoidBits` follows MLX `Sigmoid<bfloat>` with a BF16 round to nearest even after each step: `e = bf16(exp(|x|))`, `den = bf16(1 + e)`, `y = bf16(1 / den)`, result `y` when `x < 0`, else `bf16(1 - y)`. Every NaN pattern maps to `0x7FC0`. The test shows that a plain FP32 `bf16(1 / (1 + exp(-x)))` differs on 1,089 non-NaN patterns.
- Conversions on Metal: BF16 to F32 by `as_type<bfloat>` (`qs_tnx_bf16_hw_to_f32`), F32 to BF16 by `bfloat(v)` (`qs_tnx_f32_to_bf16_hw`).
- Gate multiply (both forms): `float(x) * float(sig)` in FP32, then one BF16 rounding in `ElemStoreBf16Hw`.
- SwiGLU (both forms): `act = bf16(g * sig)`, then `y = bf16(act * up)`: two BF16 roundings.
- The header states 0-ULP results over all 65,536 BF16 patterns, including +/-0, subnormals, +/-inf and NaN.

## Tests

- `sigtab host builder exhaustive 65,536-pattern MLX Sigmoid<bfloat> & Sigmoid<half> (+ red-first f32 diff check)` in `groups/nax_bf16/src/sigtab_gates_dispatch.zig`: known values, +/-0, +/-inf, NaN, every pattern, and the 1,089 differences of the plain FP32 form.
- No turbonax GPU test checks these four kernels on their own against stock MLX. `encodeSwigluJoined` is part of the reference path in `gpu-nax-bf16-moe-prefill-parity: route pack, 0-ULP parity, determinism, and mutants` and of the old path in `oq4e moe decode parity: 0-ULP vs stock MLX 0.33.0, red-first, row invariance M=1..16, all modes, 6 mutants, rt_jit==0`. `encodeSigmoidGateMul` runs in the timed pipeline of `gpu-oq4e-gdn-attn-lm-gate: standard micro-speed gate across 1..16 rows`. `encodeStridedSigmoidGateMul` and `encodeSwiglu` have no GPU test in turbonax.
- `tools/turbonax_air_check.zig` gives the `nax_bf16_sigtab_*` shaders a stack alloca budget of 0.

## Limits

- BF16 only for every input and output. `sigtab` must be rank 1 with exactly 65,536 entries.
- `n_elems` from 1 to 2^32 - 1; `group_size >= 1`.
- Gate multiply and SwiGLU: inputs and output row-contiguous with exact extents; `up` and `y_out` have the same element count as `gate`.
- Strided: all four dimensions above 0; strides are `u32` element strides; `y_out` is contiguous with `B * S * H * D` elements. The offsets use 64-bit arithmetic. The header calls this "byte-safe", but the offsets count elements, not bytes.
- Joined: `both` rank 2 with an even second dimension; `y_out` `[rows, F]`.
- Metal only.
