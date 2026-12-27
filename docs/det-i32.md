# DET_I32: deterministic MoE Stage-2 sums in fixed point

[Documentation](README.md) · [Integer math](integer-math.md) · [HINT4 experts](kernels/hint4-moe.md) · [HINT8 experts](kernels/hint8-moe.md)

The arithmetic and dispatch tables follow [TurboNAX 6f4bd68](https://github.com/davidtai/turbonax/commit/6f4bd6857d694e8d254c5226c093a8c663e118f4).
Historical measurements refer to the revisions named alongside them. See the [mode reference](kernels/modes.md).

> **v1 paths:** paths that start with `src/`, and the tests in them, are v1. They are on tag `v1.0.0`, not on `main`. The [kernel catalog](kernels/README.md) lists the kernel groups on `main`.

## Summary

A mixture-of-experts (MoE) layer adds the outputs of several experts into each token's row. TurboNAX's prefill kernels
for the second expert projection ("Stage 2") do this with atomic adds from many threadgroups at once. With f32 atomics
the order of the adds changes from run to run, and f32 addition is not associative, so the output bits can change from
run to run. DET_I32 rounds each addend to a fixed-point int32 value before the atomic add. Integer addition is exact and
associative, so the sums are the same for every order of the adds. One finalizer kernel then turns each sum back into a
float. The modes are 1, 2, 4 and 5; the host refuses mode 3 and any other value. Mode 1 clips large values, and modes 2,
4 and 5 keep them in a second accumulator. The cost is a fixed absolute resolution for each addend (2^−18 or 2^−22) in
place of f32 rounding.

## Terms

In this page, M is the number of tokens and H is the hidden size, the width of each token's output row.

| Term | Meaning |
|---|---|
| Stage 2 | The down projection of the routed experts, followed by the weighted sum of each token's `topk` expert rows. |
| addend | One expert's weighted output value for one token and one column: `ot × w_row` in f32 (`hint8_moe_fused.metal`). |
| Q*a*.*b* | A fixed-point value in an int32, with a sign bit, *a* integer bits and *b* fraction bits. Mode 1 is Q13.18. Modes 2, 4 and 5 are Q9.22; the code calls the pair of this accumulator and the `hi` store "dual Q31.22" (`hint8_moe_fused.metal`). |
| finalizer | The kernel that converts the int32 sums to the output type and can add the shared expert (`FUSED_MOE_MODE 45`). |

## How the f32 path loses determinism

Without DET_I32, the Stage-2 scatter adds each addend into `Y` with `atomic_fetch_add_explicit` on an
`atomic_float` (`src/w8a8/hint8_moe_fused.metal`). Threadgroups finish in no fixed order, so the order of the
adds into one output differs between runs. A float sum depends on its order, so the last bits of the output can
differ between two runs with the same inputs.

## How DET_I32 works

Each addend v becomes an integer `rint(v × 2^b)` and goes into an int32 accumulator with an integer atomic add. The
accumulator is exact while it does not overflow, and the code bounds each mode so that it cannot. The finalizer
computes `float(sum) × 2^−b` once for each output. That value depends only on the integer sum, so it is the same for
every order of the adds.

Values that are too large for the main accumulator need a rule. Mode 1 clamps them. Modes 2, 4 and 5 split such a value
v into `32 × hi + lo`, with `hi = trunc(v / 32)` and `lo = rint((v − 32 × hi) × 2^22)`. `hi` and the remainder `v − 32 ×
hi` are exact, because `v / 32` and `32 × hi` are exact in f32; `lo` rounds that remainder to the 2^−22 grid. The `lo`
part goes into the main accumulator, and the `hi` part goes into a second store. The modes differ in that second store.

| Mode | Main accumulator | Values with \|v\| ≥ 32 | `topk` limit | Failure |
|---|---|---|---|---|
| 1 | Q13.18: `rint(v × 2^18)` after a clamp to ±1023.99 | kept in the main accumulator, on the 2^−18 grid, up to 1023.99 in size; clamped to ±1023.99 above that, with no flag | 8 | None; large values are clipped. |
| 2 | Q9.22: `rint(v × 2^22)` for \|v\| < 32 | `hi` into `Y_HI`, a full int32 array [M, H]; one flag in `Y_OVF`, one bit per row in `Y_ROW_OVF` | 15 | None; values above 2^31 in size are clamped (see "Cautions"). |
| 4 | as mode 2 | `hi` into a 524,288-slot hash table keyed by element index, probed up to 128 slots; one mask bit per 64 elements | 15 | No free slot: the whole output is NaN. |
| 5 | as mode 2 | Append up to 262,144 `(index, hi)` records. Mode 46 builds a 524,288-slot table and a 131,072-bit filter. | 15 | Too many records or a failed insertion signals failure to the finalizer. |

See the v2 implementation in `groups/nax_int8/` (the original v1 `hint8_moe_fused.metal` and `hint8_moe_fused.zig` live on tag `v1.0.0`).
In mode 5 the capacity counts overflow contributions, even when several records have the same destination.
The filter uses 4,096 32-bit words. Its capacity in bits differs from the number of hash slots.

### Why the accumulators cannot overflow

Mode 1 clamps each addend to ±1023.99, and the call allows at most 8 addends per output. The largest sum is
8 × 1023.99 × 2^18, which is less than 2^31. In modes 2, 4 and 5, each `lo` is at most 32 × 2^22 = 2^27 in size, and
at most 15 addends go into one output, so the sum is at most 15 × 2^27 < 2^31. The `hi` part is at most 2^26 in size,
because the code clamps v to ±2^31 before the split. The host refuses a call outside these limits
(`hint8_moe_fused.zig`). Modes 4 and 5 also need M × H ≤ 0x7FFFFFFE, because the hash key is the element index
plus one.

### The finalizer

The finalizer reads the main sum and computes `f = float(sum) × 2^−b`. In mode 2 it then adds the high part as
`fma(float(Y_HI), 32, f)`, but only for a row whose `Y_ROW_OVF` bit is set. The host zero-fills every output of the
Stage-2 kernel (`hint8_moe_fused.zig`), so a row without the bit has `Y_HI` zero, and the skip does not change
the result. Modes 4 and 5 look up the high part in the hash table for elements whose mask or filter bit is set. With
the shared expert, the finalizer then adds `shared × sigmoid(gate)` with one `fma` and stores the output type.

`float(sum)` is exact while the sum is below 2^24 in size. Above that, the conversion rounds to nearest. The rounding
depends only on the integer, so the output is still the same for every order.

### DET5_ROWCHECK

`TNX_MOE_S2_DET5_ROWCHECK=1` changes how modes 2 and 5 issue their adds in the common aligned case
(`hint8_moe_fused.metal`). A lane computes its four addends first. If no lane in the SIMD group has a
value with |v| ≥ 32, every lane adds its four values with no further test. Otherwise each value goes through the
normal mode-2 or mode-5 path. The integers added are the same in both branches, so the output is the same. Mode 5
also has this SIMD-group test inside its own add macro.

## The switches

| Variable | Read at | Values | Default |
|---|---|---|---|
| `TNX_MOE_S2_DET_I32` | `stage2DetMode` | 0 (off), 1, 2, 4, 5. Other parsed integers are refused. Parse errors select the default. | 2 |
| `TNX_MOE_S2_DET5_ROWCHECK` | `det5RowcheckEnabled` | `1` or `true` turns it on, for modes 2 and 5 | off |
| `TNX_HINT4L_MOE_S2_DET_I32` | `hint4lDetI32Mode` | 0 (off), 2 or 5. Other values select the default. | 2 |

The host refuses a DET_I32 call that the kernel cannot take, with an error and a message. It never falls back to the
f32 atomics (`hint8_moe_fused.zig`).

## Where it is used

| Kernel | Entry point | Modes |
|---|---|---|
| HINT8 Stage-2 scatter (`FUSED_MOE_MODE 2`) | `coopGemmStage2ScatterB256Bm`, `hint8_moe_fused.zig`, and its `WithShared` form | 1, 2, 4, 5 |
| HINT8 Stage-2 fast path (`FUSED_MOE_MODE 29`, `TNX_MOE_S2_FAST=1`) | the same entry points | 1, 2, 4, 5 |
| HINT8 Stage-2 with the finalizer deferred | `coopGemmStage2Det5DeferredB256Bm`, `hint8_moe_fused.zig`, finished by `hcNormWriteDownSiluQuantRfPrefillDet5Fused`, `src/qwen4/hc.zig` | 5 |
| HINT4 ordinary scatter (mode 5) | `coopGemmHint4lStage2ScatterB256` (`v1.0.0`: `src/hint4l/moe.zig`) | A nonzero selector enables the dual-bank path finalized by mode 14. |
| HINT4 paired scatter (mode 12) | `coopGemmHint4lStage2ScatterPairM` | 2 or 5 |
| HINT4 inline and grouped scatter (18, 19, 22) | `coopGemmHint4lStage2Det5InlineB256`, its quad variant and `groupedS2RegLutDet5` | 5 |
| Direct int8 HINT4 (30) | `moeInlineI8NaxStage2Det2` | 2 |

## What it guarantees, and what is tested

For one call with fixed inputs and a fixed kernel config, the output bits do not depend on the order in which
threadgroups add. This follows from integer addition, and it holds for every mode while no failure flag is set.

DET_I32 does not give the bits of the f32 atomic path. It rounds each addend to a grid of 2^−18 or 2^−22, which the
f32 path does not do.

One test checks the modes against each other: `checkDet5ParityAndDeterminism` (`hint8_moe_fused.zig`). At 33
rows, 8 experts, K 512, an intermediate width of 512 and `topk` 8, it checks that mode 5 gives the bits of mode 2, and
that two runs of mode 5 give the same bits. It covers both Stage-2 kernels, with and without the shared expert, and
with weights scaled by 200 so that values of 32 and more occur. The prewarm test builds the mode-2 kernels but does
not check their output (`hint8_moe_fused.zig`).

The v1 suite does not test the following. Mode 1 and mode 4 have no output test. No test compares outputs
across batch sizes or machines. The mode-5 test is a `test` block inside `hint8_moe_fused.zig`, and `src/tests.zig`
does not call it, so the suite binary (`zig build suite`) does not run it.

## Cautions

- Mode 1 clips every addend above 1023.99 in size and sets no flag.
- Modes 2, 4 and 5 clamp every addend to ±2^31 before they split it, and set no flag for the clamp
  (`hint8_moe_fused.metal`).
- In all modes, an element that the kernel cannot hold in its fixed-size arrays (`hover`, from `tnx_held_mask`) is
  not added. The f32 path adds a NaN there instead, as rule 2 of `groups/common/mpp.metal` asks. So a DET_I32 output can miss
  such an element with no NaN to show it (`hint8_moe_fused.metal`).
- Modes 4 and 5 turn the whole output into NaN when their overflow store is full. A NaN output is the sign of this
  failure.
- Check the top-k limit in the specific wrapper. The inline DET5 variants reject top-k greater than 15.
  Do not assume every HINT4 wrapper enforces the same limit.
- The modes serve different callers. Mode 5 is the only mode that the deferred finalizer in the Qwen4
  hyper-connection kernel takes, and commit d899bed shipped it for Qwen4. Mode 1
  clips, and modes 1 and 4 have no output test.

## Related deterministic paths

Stage 2 has two other ways to sum without float atomics. Both are deterministic for a fixed `topk` order.

- The sorted path writes each (token, expert) row to its own place in expert order, then `MODE 23` sums each token's
  `topk` rows in slot order with `fma(row, score, acc)` (`hint8_moe_fused.metal`). The host takes it when DET_I32
  is off and M is at least `TNX_MOE_S2_SORTED_MIN_M` (default 512), among other conditions
  (`hint8_moe_fused.zig`). `TNX_MOE_S2_SORTED=1` or `TNX_MOE_S2_NO_ATOMIC=1` asks for it.
- The slot path (`TNX_MOE_S2_SLOT_SCATTER=1`) writes each weighted row to its own slot, then `MODE 44` adds the slots
  in order 0 to `topk − 1` (`hint8_moe_fused.metal`).

[integer-math.md](integer-math.md) lists the other techniques of this kind: fixed fold orders, exact split-K, row-exact
GEMMs and exact integer bounds.
