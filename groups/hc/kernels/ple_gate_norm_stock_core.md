# ple_gate_norm_stock_core

`ple_gate_norm_stock_core.qkh.hpp` holds `PleGateNormStockCore` and its hooks: the PLE gate and its three norms with the
rounding of Qwen4's stock model, for any row count (`HC = 4`, `H = 2048`). `PleConv` reads its two outputs.

## Graph

`graph_ple_gate_norm_stock_split_bf16` in `groups/hc/src/graphs.zig` is one map core with a loader
(`PleGateNormStockSplitLoader`) and a store (`PleGateNormStockStore`).

## Inputs and outputs

All buffers are BF16, row-contiguous, with 8-byte aligned offsets.

| Buffer | Shape | Notes |
|---|---|---|
| `key`, `stream_in` | `[M, 8192]` or `[M, 4, 2048]` | |
| `value` | `[M, 2048]` | |
| `norm_key`, `norm_query`, `norm_conv` | `[8192]` or `[4, 2048]` | As stored (`norm_add` 1) or `1 + w` (`norm_add` 0). |
| `gv`, `gvn` | `[M, 8192]` or `[M, 4, 2048]` | Outputs: the gated value and its norm. |

Params: `PleGateNormStockParams { eps, norm_add }`.

## Dispatch

`encodePleGateNormStock` in `groups/hc/src/ple_stock.zig`. Grid `(4, M, 1)`, one threadgroup per stream and row.
Threadgroup `(512, 1, 1)`, 16 simdgroups, 4 values per thread. The dispatch refuses a pipeline with fewer threads or a
SIMD width other than 32.

## Exactness

The norms and the sigmoid come from `groups/common/kernels/stock_rounding.qkh.hpp`. The gate sum is a BF16 sum, so it
runs in stock's order: 4 values per thread, `simd_sum`, then `simd_sum` over the 16 simdgroups. Each addition in a
thread rounds to BF16; each `simd_sum` adds in F32 and rounds its result once, as MLX does for BF16. The divisor is
`bf16(sqrt(2048))`, which is 45.25.
