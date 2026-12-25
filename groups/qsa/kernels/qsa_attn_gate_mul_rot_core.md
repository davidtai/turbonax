# qsa_attn_gate_mul_rot_core

`QsaAttnGateMulRotCore` applies the attention output gate and a 256-point Walsh-Hadamard rotation in one kernel. It reads the untransposed attention output `attn_out [1, 16, M, 256]` bf16 and the gate half of `q_proj`, and writes the rotated activation `x_rot [M, 4096]` bf16. It is used for a few decode/verify tokens (M 1..32) after attention when the next matmul reads BF16 activations. The file also holds its loader (`QsaAttnGateMulRotLoader`) and store (`QsaAttnGateMulRotStore`).

## Graph

Example graph: `qsa_attn_gate_mul_rot_bf16` (`groups/qsa/src/graphs.zig:1570`), served base name `tnx_attn_gate_mul_rot`, which serves the recorded dispatch row L33. It is a `MapCore` with the loader in `in` and the store in `store`.

```mermaid
flowchart LR
  subgraph G["graph qsa_attn_gate_mul_rot_bf16"]
    in_s["in slot<br/>QsaAttnGateMulRotLoader"]
    core["QsaAttnGateMulRotCore<br/>MapCore"]
    st["store slot<br/>QsaAttnGateMulRotStore"]
    in_s --> core
    core --> st
  end
  attn["attn_out bf16 [1, 16, M, 256]"] --> in_s
  qp["q_proj bf16 [M, q_stride]"] --> in_s
  st --> xr["x_rot bf16 [M, 4096]"]
```

The core reads `attn_out` and `q_proj` and writes `x_rot` through `Bindings` directly; the slot `apply()` functions are not used on the Metal path.

## Inputs and outputs

| Buffer | Type | Shape | Layout |
|---|---|---|---|
| `attn_out` | bf16 | `[1, 16, M, 256]` | Row-contiguous, read-only, 8B aligned; element at `((h * M + m) * 256 + k_local)`. |
| `q_proj` | bf16 | `[M, q_stride]` | Row-contiguous, read-only, 8B aligned; `q_stride` is 8192 (unjoined `q_proj`) or 9856 (joined `qkvi`). Gate at `m * q_stride + h * 512 + 256 + k_local`. |
| `x_rot` | bf16 | `[M, 4096]` | Row-contiguous, written, 8B aligned; element at `m * 4096 + h * 256 + lane * 8`. |

`AttnGateMulRotParams` (`groups/qsa/src/graphs.zig:2345`) holds `m_rows` (M) and `q_stride` (u32).

## Parts that can be swapped

| Slot | What a part must provide | Owner of the list |
|---|---|---|
| `in` | Source loader over `attn_out`, `q_proj`. | `groups/qsa/src/graphs.zig` (`MAP_SLOTS_QSA`, `node_qsa_attn_gate_mul_rot_loader`) |
| `store` | Store hook over `x_rot`. | Same file (`node_qsa_attn_gate_mul_rot_store`) |

## Dispatch

- Grid: `(16, M, 1)` threadgroups; threadgroup id x is head `h`, y is row `m`. Threadgroup: `(32, 1, 1)` (one simdgroup; lane owns 8 values of the head dim).
- Threadgroup memory: 0 (`smem_bytes()` returns 0). No barriers, no threadgroup memory. The transform is done across the 32 lanes with `simd_shuffle_xor`.
- Template constants: none. Kernel params: `m_rows`, `q_stride`. The file requires `qs_kernel.h` and the sign-mask header (`tnx_sign_mask8`) prepended at build time; the generator adds it because the unit names `tnx_sign_mask8`.
- Chips: Metal 4.0 (`__METAL_VERSION__ >= 400`). The dispatch refuses non-Metal devices, a PSO with SIMD width != 32 or fewer than 32 threads per threadgroup, and (with a prebuilt PSO) a wrong kernel id (`UnvalidatedDispatch`).
- Zig dispatch: `encodeAttnGateMulRot` and `encodeAttnGateMulRotWithPso` in `groups/qsa/src/verify_attn_epi.zig` (`ATTN_GATE_MUL_ROT_CONTRACT`).

## Exactness

- Math mode: `mlx_safe` (served row `tnx_attn_gate_mul_rot`).
- Gate: `float(a) * (1 / (1 + exp(-float(g)))) * sign`, implemented as `av * sig * sgn` (two multiplies), where `sgn` is -1 if bit `k_local` of the 32-bit word `tnx_sign_mask8(k_global)` is set, else +1, and `k_global = h * 256 + lane * 8`.
- Transform: 3 local radix-2 butterfly stages over the 8 values, then 5 `simd_shuffle_xor` stages (`lb = 1, 2, 4, 8, 16`) across the lanes, then multiply by `1 / sqrt(256)` (`0x3D800000`). The 8 results are rounded to bf16 and stored as two `vec<bfloat, 4>`.
- The file header states 0-ULP equivalence with `tnx_attn_gate_mul_rot` (`src/qwen4/epilogue.metal`, `EPI_MODE == 2`).

## Tests

- `qsa/verify_attn_epi: L33/L60/L50 domain boundaries, alignment, and PSO guards` in `groups/qsa/src/verify_attn_epi.zig`.
- Row L33 of `gpu-pr14-mtp-verify-parity: 8 MTP verify kernels 0-ULP + oracles + 8 GPU mutants` and `gpu-pr14-mtp-verify-abba: 8 MTP verify kernels 0-ULP + 1-process A/B/B/A speed gate` in `tests/gpu_pr14_mtp_verify_gate.zig` (0-ULP against the verbatim kernel on M 1..8, CPU oracle, mutant `attn_gate_mul_rot_sig_sign`, timing row L33).
- Zero-overhead proof: not found in `tools/turbonax_air_check.zig`.

## Limits

- `M` must be 1..32 (`MIN_M`, `MAX_M`); `attn_out` must be exactly `[1, 16, M, 256]`, `x_rot` `[M, 4096]`; `q_stride` must be 8192 or 9856.
- All three buffers must have 8B aligned byte offsets.
- Metal only; no fallback on other backends.
