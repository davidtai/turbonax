# gdn_wy_state_out_v6_dv8_core

`GdnWyStateOutV6Dv8Core` is fusion stage 2 of the GDN prefill. It scans the sequence chunks in order, updates the SSM state `H` per head-slice (16 of 128 DV rows per threadgroup) with NAX `matmul2d` operations, writes the output `y` for every chunk, and emits the final state. It is the KGDAG replacement for `tnx_gdn_wy_state_out_fused_v6_dv8_smem` (`WY_KERNEL == 2, WY_FAST == 1, WY_V6 == 1, WY_DV8_SMEM == 1`). The same file holds four loader variants and four store variants.

## Graph

This is the graph `gdn_wy_state_out_v6_dv8_bf16_tail` in `GRAPHS` in `groups/gdn/src/graphs.zig` (`makeWyStateOutGraph`). The other seven graphs use the same core and differ in loader (BF16/FP32 state, with/without `state_in`) and store (aligned/tail, BF16/FP32 state).

```mermaid
flowchart LR
  subgraph G["graph gdn_wy_state_out_v6_dv8_bf16_tail"]
    wk["q, k [B, S_qk, 16, 128]<br/>w, u [B, 32, n_chunks, 64, 128]<br/>a [B, 32, n_chunks, 64, 64]<br/>g_cum [B, 32, n_chunks, 64]"]
    in["in slot<br/>GdnWyStateOutBf16NoInitLoader"]
    core["GdnWyStateOutV6Dv8Core<br/>MapCore, DV_ROWS=16, NSG=4"]
    st["store slot<br/>GdnWyStateOutBf16TailStore"]
    y["y<br/>BF16 [B, seq_len, 32, 128]"]
    so["state_out<br/>BF16 [B, 32, 128, 128]"]
    wk --> in
    in --> core --> st
    st --> y
    st --> so
  end
```

The `*_init` graphs also feed `state_in` `[B, 32, 128, 128]` (buffer slot 6, before `y`). The core reads buffers through the loader's pointer accessors (`qPtr`, `kPtr`, `wPtr`, `uPtr`, `aPtr`, `gCumPtr`) and `loadStateIn`, and writes through the store's `yPtr` and `storeStateOut`. The map core declares two scalars (`WyStateOutParams`): `n_chunks` and `seq_len`, both read by the core.

## Inputs and outputs

| Buffer | Slot (no-init / init) | Role | Type | Shape | Layout |
|---|---|---|---|---|---|
| `q` | 0 / 0 | read only | BF16 | `[B, n_chunks * 64, 16, 128]` | Row-contiguous. |
| `k` | 1 / 1 | read only | BF16 | `[B, n_chunks * 64, 16, 128]` | Row-contiguous. |
| `w` | 2 / 2 | read only | BF16 | `[B, 32, n_chunks, 64, 128]` | Row-contiguous. |
| `u` | 3 / 3 | read only | BF16 | `[B, 32, n_chunks, 64, 128]` | Row-contiguous. |
| `a` | 4 / 4 | read only | BF16 | `[B, 32, n_chunks, 64, 64]` | Row-contiguous. |
| `g_cum` | 5 / 5 | read only | FP32 | `[B, 32, n_chunks, 64]` | Row-contiguous. |
| `state_in` | - / 6 | read only | BF16 or FP32 | `[B, 32, 128, 128]` | Row-contiguous. Must match `state_out.dtype`. Only in the `*_init` graphs. |
| `y` | 6 / 7 | write only | BF16 | `[B, seq_len, 32, 128]` | Row-contiguous, non-aliasing. |
| `state_out` | 7 / 8 | write only | BF16 or FP32 | `[B, 32, 128, 128]` | Row-contiguous, non-aliasing. |
| Params | 8 / 9 | inline | `WyStateOutParams` | two `u32`: `n_chunks`, `seq_len` | Inline parameter buffer. |

## Parts that can be swapped

| Slot | What it must provide | Owner of the list |
|---|---|---|
| `in` | A source loader with an `Impl` typedef (state loader) and `kHk`, `kHv`, `kDvSplit`, `kSerialNsg`, `kHasSsmInit`, `qPtr`, `kPtr`, `wPtr`, `uPtr`, `aPtr`, `gCumPtr`, `loadStateIn` | `node_gdn_wy_so_*_loader` in `groups/gdn/src/graphs.zig`; `GdnWyStateOutLoader<StateIsF32, HasSsmInit>` in `gdn_wy_state_out_v6_dv8_core.qkh.hpp` |
| `store` | A store hook with an `Impl` typedef and `kSOutTail`, `yPtr`, `storeStateOut` | `node_gdn_wy_so_*_store` in `groups/gdn/src/graphs.zig`; `GdnWyStateOutStore<StateIsF32, SOutTail>` in `gdn_wy_state_out_v6_dv8_core.qkh.hpp` |

`makeMapSlots` accepts only `row_segment` granularity, tile `{m = 64, n = 16, k = 128}`, BF16 to FP32 and back to BF16, width ratio 1:1, and no transform. The eight graph variants are the 4 x 4 combinations of loader (BF16/FP32 state x no-init/init) and store (aligned/tail store x BF16/FP32 state) that the served rows need.

## Dispatch

| Item | Value |
|---|---|
| Grid | `(HV * DV_SPLIT, B, 1)` = `(256, B, 1)` threadgroups. |
| Threadgroup | `(128, 1, 1)` = 128 threads; 4 simdgroups (`SERIAL_NSG = 4`). |
| Threadgroup memory | `WY_STATE_OUT_SMEM_BYTES` = 8192 bytes (`StateOutSmem`: `tg_h[16 * 128]`, `tg_vn[64 * 16]`, union `tg_vn_dec`/`tg_u[64 * 16]`, all BF16). `static_assert(sizeof(StateOutSmem) <= ...)`. |
| Template arguments | None. Build-time defines `TNX_GDN_{HK,HV,DK,DV,CHUNK_BT,DV_SPLIT,SERIAL_NSG,WY_SO_SMEM_BYTES}`; needs `qs_kernel.h` and `mpp.metal`. |
| Chips | Metal 4.0 only; uses NAX `matmul2d` with `execution_simdgroups<4>`: `upd_desc` (16x128x64, multiply-accumulate), `wh_desc` (64x16x128), `av_desc` (64x16x64, multiply-accumulate). |
| Zig dispatcher | `encodeWyStateOutV6Dv8` in `groups/gdn/src/wy_state_out.zig` with `WY_STATE_OUT_CONTRACT`; the graph is picked by `state_out.dtype`, `seq_len % 64 != 0` (tail) and the presence of `state_in`. |

Block `x` is `hv * DV_SPLIT + dv_blk`; each threadgroup owns 16 DV rows of one head (`dv0 = dv_blk * 16`) over all `n_chunks` chunks. Block `y` is batch `b`. The loop over `c = 0 .. n_chunks - 1`: stores current `H` (from `c_H` registers) to `tg_h`, copies prefetched `u` chunk to `tg_u`, computes `exp2` decays from `g_cum` for lanes 0..31 and 32..63, then runs `op_wh` for `W @ H` and `Q @ H`, forms `vn = u - w @ h` and `vn_dec = vn * decay`, runs `op_av` to accumulate `A @ vn` into `c_av`, decays `c_H *= decay_last`, runs `op_upd` to add `vn_dec @ K` into `c_H`, and stores `y` for the chunk. `u_pref` is software-pipelined one chunk ahead. Tail store writes only `seq_len - c * 64` rows of the last chunk; aligned store uses one tensor store. The dispatcher checks SIMD width 32 and at least 128 threads per threadgroup.

## Exactness

- Decays: `gc0`, `gc1` are `g_cum[c * 64 + lane]` and `g_cum[c * 64 + 32 + lane]`; `gc_last` is lane 31's `gc1`. `eg = exp2(gc * 1.4426950408889634f)`, `ed = exp2(gc_last * log2(e) - gc * log2(e))` (with `gc_last` carried across chunks), computed with `metal::fast::exp2`. When the cooperative masks are not all held (`over_*` or mask differs from full), the fallback recomputes `metal::fast::exp2((gc_last - g_cum[row]) * 1.4426950408889634f)` per element.
- State: loaded as FP32 from BF16 or FP32 `state_in` (or zeroed when `has_ssm_init` is false); `c_H` is FP32 inside the loop; `c_H *= decay_last` multiplies every state element each chunk; the NAX `op_upd` accumulates `vn_dec @ K` in `multiply_accumulate` mode; at the end `storeStateOut` writes FP32 `val` as-is or `bfloat(val)`.
- `y`: `d_y[i] = bfloat(c_av[i])` stored via tensor store to `y[b, chunk * 64 + row, hv, dv0 + col]`.
- The header states exact 0-ULP equivalence with verbatim `src/qwen4/gdn_chunk.metal` (`WY_KERNEL==2, WY_FAST==1, WY_V6==1, WY_DV8_SMEM==1`).
- Math mode: `mlx_safe`. The served table maps all `tnx_gdn_wy_state_out_fused_v6_dv8_smem` rows to `mlx_safe`; the generator's default is `mlx_safe`.

## Tests

- `gdn/wy_state_out: comptime ABI slots and fail-closed contract` in `groups/gdn/src/wy_state_out.zig`: slot indices for the aligned/tail and init variants, `n_chunks = 20`, `seq_len = 1279` (tail), all four BF16 combinations, refusal of mismatched `state_in`/`state_out` dtype, `B = 2`, `seq_len = 63`, and the i32 overflow `n_chunks = 1 << 25`.
- `host: generated served-dispatch table invariants and coverage accounting` in `tests/gpu_served_dispatch_gate.zig` via `runGdnHostContractTests` in `tests/gpu_gdn_gate.zig`.
- `gpu-gdn-parity: ...` and `gpu-gdn-abba: ...` in `tests/gpu_served_dispatch_gate.zig`; body `runGdnPerRowVerification` in `tests/gpu_gdn_gate.zig` calls `verifyWyStateOutRow` for the five served rows and `verifyAllBf16WyStateOutAndPrepInit` for the remaining BF16 variants, against verbatim v1 and an f64 oracle with GPU mutants.
- Zero-overhead AIR proof 19, `gdn_wy_state_out_v6_dv8_bf16_tail`, in `tools/turbonax_air_check.zig`; the all-shader AIR lint also covers it.

## Limits

- `B == 1`, `seq_len >= 64`, and `seq_len` must be in the window `(s_qk - 64, s_qk]` where `s_qk = n_chunks * 64`; `n_chunks <= maxInt(i32) / 64`.
- `state_in` and `state_out` must have the same dtype; only BF16 or FP32 are accepted.
- Fixed geometry: `HK = 16`, `HV = 32`, `DK = DV = 128`, `CHUNK_BT = 64`, `DV_SPLIT = 8`, `SERIAL_NSG = 4` (`static_assert`s reject others).
- The core's output stores depend on the cooperative tensor capacity masks (`H_CAP`, `WH_CAP`); when a mask does not cover the full tile it falls back to `TNX_FOR_HELD`, which is still correct but is the slow path.
- Metal only; a non-Metal device returns `error.UnsupportedOperation`.
