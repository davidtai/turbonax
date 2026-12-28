# gdn_oq4e_decode_step_core

`GdnOq4eDecodeStepCore` fuses a complete oQ4e GatedDeltaNet (GDN) decode or verify step (`S = 1..16`) into a single Metal 4.0 launch: 4-tap depthwise conv1d + SiLU + L2 Q/K normalization, FP32 decay `g` and BF16 `sigmoid(b)`, packed-btree FP32 recurrent state update, and per-head gated RMSNorm output.

## Graphs

Three graphs in `groups/gdn/src/graphs.zig`, parameterized by `kMaxS` in `GdnOq4eStepLoader<kMaxSVal>`:

- `gdn_oq4e_decode_step_s1_f32` (`.in = GdnOq4eStepS1Loader`, `kMaxS = 1`, SMEM `1040 B`)
- `gdn_oq4e_decode_step_s4_f32` (`.in = GdnOq4eStepS4Loader`, `kMaxS = 4`, SMEM `4128 B`)
- `gdn_oq4e_decode_step_s16_f32` (`.in = GdnOq4eStepS16Loader`, `kMaxS = 16`, SMEM `16480 B`)

All three bind `.store = GdnOq4eStepF32StateStore`.

```mermaid
flowchart LR
  subgraph G["GdnOq4eDecodeStepCore (s1 / s4 / s16)"]
    qkv["qkv, z_in, b_in, a_in<br/>BF16 [S, ...]"]
    st["conv_state BF16 [3, 8192]<br/>state_in F32 [32, 128, 128]"]
    wt["conv_w, a_log, dt_bias, norm_w<br/>BF16"]
    in["in slot<br/>GdnOq4eStepS{1,4,16}Loader"]
    core["GdnOq4eDecodeStepCore<br/>Grid (1,1,32), TG (32,16,1)"]
    sto["store slot<br/>GdnOq4eStepF32StateStore"]
    out["out BF16 [S, 4096]<br/>conv_out BF16 [3, 8192]<br/>state_out F32 [32, 128, 128]"]
    qkv --> in
    st --> in
    wt --> in
    in --> core --> sto --> out
  end
```

## Inputs and outputs

| Buffer | Slot | Role | Type | Shape | Notes |
|---|---|---|---|---|---|
| `qkv` | 0 | read only | BF16 | `[S, 8192]` | Conv input stream. |
| `z_in` | 1 | read only | BF16 | `[S, 4096]` | Output gate tensor. |
| `b_in`, `a_in` | 2, 3 | read only | BF16 | `[S, 32]` each | Beta and decay logits. |
| `conv_state` | 4 | read only | BF16 | `[3, 8192]` or `[1, 3, 8192]` | Previous 3 conv taps. |
| `conv_w` | 5 | read only | BF16 | `[8192, 4]` or `[8192, 4, 1]` | Depthwise conv weights. |
| `a_log`, `dt_bias` | 6, 7 | read only | BF16 | `[32]` each | Decay parameters. |
| `state_in` | 8 | read only | FP32 | `[32, 128, 128]` or `[1, 32, 128, 128]` | Recurrent state input. |
| `norm_w` | 9 | read only | BF16 | `[128]` | Per-head RMSNorm weight. |
| `conv_out` | 10 | write only | BF16 | `[3, 8192]` | **Must be disjoint from `conv_state`** (paired TGs `2*hk` and `2*hk+1` share `hk` channels). |
| `state_out` | 11 | read/write | FP32 | `[32, 128, 128]` | May alias `state_in` in-place. |
| `out` | 12 | write only | BF16 | `[S, 4096]` | Gated RMSNorm output. |

`Oq4eDecodeStepParams` at slot 13: `{ s_steps: u32, q_scale: f32, eps: f32 }` (no Metal function constants).

## Dispatch

| Item | Value |
|---|---|
| Dispatcher | `encodeOq4eDecodeStep` (`groups/gdn/src/oq4e_decode_step.zig`, `CONTRACT`, `allServedBundles`) |
| Routing | `S = 1 -> s1`, `2..4 -> s4`, `5..16 -> s16` |
| Grid | `(1, 1, 32)` (`HV = 32` value heads) |
| Threadgroup | `(32, 16, 1)` = 512 threads (16 simdgroups = `DV / 8`) |
| Threadgroup memory | `roundUp16(kMaxS * 1030)` -> `1040 / 4128 / 16480 B`; 2 barriers |
| `s8_f32` (`M = 5..8`, `8240 B`) | Tried, 0-ULP equal, `+0.23%..+0.27%` slower on M5 Ultra (cold DRAM and SLC, 4 processes, controls `0.00%`); not taken, `s16` stays for `5..16`. |
| Per-step state capture (`cap_k = 1..3`, `60..180 MiB/slot`) | Tried, 0-ULP equal, write overhead `+0.043 / +0.107 / +0.170 ms/round` vs saved replay `0.045 / 0.089 / 0.133 ms/round` (net `+0.002 / -0.017 / -0.036 ms/round` on M5 Ultra, control `0.00%`); dropped. |

## Exactness and limits

- Math mode: `mlx_safe`. Zero LLVM AIR stack allocas (`allocas = 0`).
- Fixed geometry (`static_assert`): `HK = 16, HV = 32, DK = 128, DV = 128, CONV_DIM = 8192`; runtime contract checks `1 <= S <= 16`.
- Uses packed-btree FP32 recurrence (`lanes_per_row = 4`, 8x `float4` SSA state registers), BF16 butterfly L2 Q/K norm (`dk^-0.5`), FP32 decay `exp(-(exp(a_log) * softplus(a + dt_bias)))`, BF16 `sigmoid(b)`, and per-head RMSNorm(128) * `norm_w` * FP32 `sigmoid(z)` -> BF16.
- Metal 4.0 only.

## Tests

- GPU parity: `tests/gpu_oq4e_gdn_attn_lm_gate.zig` (`zig build gpu-oq4e-gdn-attn-lm-parity`): 0-ULP against oMLX's step with mlx-serve's decay gate, run from their unchanged kernels (`tests/ref/oq4e_gdn/ORIGIN.txt`).
- AIR lint: `tools/turbonax_air_check.zig`.
