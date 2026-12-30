# `tools/quantize`: the HINT Quantizer Suite

[Repository](../../README.md) · [Documentation](../../docs/README.md) · [HINT8](../../docs/formats/hint8.md) · [HINT4](../../docs/formats/hint4.md) · [HINT4 v2](../../docs/formats/hint4-v2.md) · [HINT v2 family](../../docs/formats/hint-v2.md) · [Research report](../../docs/paper/README.md)

This directory contains the Apple Silicon GPU quantizers, Hessian collector, PLE n-gram table builder, pack splicers,
CPU verification tools, and synthetic SQNR shootout for:

- **`HINT8`** (`I8-H256-B256F` / `RF`, 8.125 bpw) — Hadamard-rotated symmetric int8 with exact integer accumulation.
- **`HINT4` v1** (`HINT4M` 4.250 bpw, `HINT4L` 4.375 bpw, `HINT4XL` 4.625 bpw) — lookup-table 4-bit formats on top of `H256` + `B256F`.
- **Table-free `HINT2–HINT6 v2`** (2.750–6.625 bpw) — register-computed IEEE-half bit-formula levels with zero lookup table, single-tensor `b256-plane` packing, and one-pass mixed-width builds (`HINT4/2`, `HINT5+3`, `HINT6+4`, and `--down-bits` projection splits).

---

## 1. Prerequisites & Installation

**Python:** 3.10 or newer (tested on Python 3.12).

Dependencies split cleanly into two tiers:

| Environment | Required packages | What runs |
|---|---|---|
| **CPU-only** (any Linux / macOS / x86 / arm64 machine) | `numpy>=1.26` | `quantize_hint4l.py --dry-run`, `hint_v2.py expand` & `check`, `hint4_v2.py expand` & `check`, `splice_trunk.py check` / `donor` / `donor-check` / `layers` / `layers-check`, `quantize_ple_ngram.py table` & `assemble`, `collect_h1.py compare`, `hint_v2_shootout.py`, and all CPU unit tests. |
| **Apple Silicon GPU** (macOS arm64) | `numpy>=1.26`, `mlx>=0.33` (tested with MLX 0.33.0) | All GPU quantization and rounding (`quantize_hint4l.py`, `hint_v2.py build`/`probe`, `hint4_v2.py build`/`probe`, `splice_trunk.py build`, `quantize_ple_ngram.py convert`/`proxy`/`expand`/`selftest`, `collect_h1.py selftest`). |
| **Qwen4 Hessian collection** (optional separate venv, macOS arm64) | `omlx>=0.8.5`, `mlx-vlm` | `collect_h1.py collect --forward omlx` (uses oMLX's Qwen4 BF16 forward pass). |

### Install

```bash
git clone https://github.com/davidtai/turbonax.git
cd turbonax

python3 -m venv .venv-quantize
source .venv-quantize/bin/activate
pip install -r tools/quantize/requirements.txt
```

`tools/quantize/requirements.txt` installs `numpy` everywhere and automatically installs `mlx` on Apple Silicon macOS
(`sys_platform == "darwin" and platform_machine == "arm64"`). Every script can be invoked from any working directory;
it resolves its local `formats/` package automatically.

### macOS unified memory & wired limit (`iogpu.wired_limit_mb`)

All GPU pack builders use `formats/job_memory.py` to stay safe on unified-memory Macs:
- Source checkpoints and Hessians are read through `F_NOCACHE` page-aligned reads so multi-hundred-GB weights do not
  bloat the macOS page cache.
- MLX's buffer cache is capped at **2 GiB** and cleared after every tensor (`after_tensor()`).
- Before reading or writing weights, `admit()` checks `vm_stat` and MLX's `max_recommended_working_set_size` against
  the largest tensor's working set plus a **16 GiB** OS headroom margin.

On high-memory Macs (e.g., 128–512 GiB Apple Silicon) running large MoE Hessian collection (`collect_h1.py`, ~125 GiB
peak for Qwen4-35B-A3B) or large `lm_head` GPTQ, macOS's default GPU wired memory ceiling may be lower than physical
RAM. If macOS throttles or `admit()` reports less available memory than expected, raise the wired limit temporarily
(resets on reboot):

```bash
# Example on a 256 GiB Mac (set to ~80-85% of physical RAM in MiB, leaving headroom for macOS)
sudo sysctl iogpu.wired_limit_mb=215040
```

---

## 2. Format Selection Guide

Every HINT format applies the same orthonormal `splitmix64` + `H256` Walsh-Hadamard rotation along `K` and stores one
`F32` outer scale per 256-weight block (`B256F`, or one scale per row when `K == 256`). Every decoded code is a signed
`int8` in `[-127, 127]`, so every width decodes **losslessly** to `HINT8` for offline parity and KLD evaluation.

### Single-width formats

| Format | Flag / Tool | Group & Selector | Effective bpw | Bytes / 256w | Serving kernels on `main` | When to choose |
|---|---|---|---:|---:|---|---|
| **`HINT8`** | `--trunk-format hint8` (`quantize_hint4l.py`) | None (`I8-H256-B256F`) | 8.125 | 260 | Yes | Near-lossless dense trunk, shared experts, and sensitive layers. |
| **`HINT4M`** | `--expert-format hint4l-g32` (`quantize_hint4l.py`) | `G32`, 16-row LUT (`U32`) | 4.250 | 136 | Yes | Tightest v1 4-bit footprint with shipped LUT kernels. |
| **`HINT4L`** | `--expert-format hint4l-g16` (default, `quantize_hint4l.py`) | `G16`, 16-row LUT (`U64`) | 4.375 | 140 | Yes | Legacy v1 LUT 4-bit format (`HINT8` trunk + `HINT4L` experts); superseded by `HINT4 v2` (`hint_v2.py`). |
| **`HINT4XL`** | `--expert-format hint4l-g16-m8 --lut-npy tools/quantize/data/lut_g16_m8_v1.npy` | `G16`, 256-row 4 KB LUT (`U8`) | 4.625 | 148 | Yes | Highest-accuracy v1 LUT 4-bit format. |
| **`HINT2 v2`** | `hint_v2.py --bits 2` | `G8` `4s×8d`, 5-bit split-plane (`20 B`), subnormal-free | 2.750 | 88 | Candidate | Extreme compression for routed MoE experts (e.g. `HINT4/2` packs). |
| **`HINT3 v2`** | `hint_v2.py --bits 3` | `G16` `16s×16d`, table-free (`U8`) | 3.625 | 116 | Candidate | High compression; pairs well with `HINT5` trunk/down_proj. |
| **`HINT4 v2`** | `hint_v2.py --bits 4` / `hint4_v2.py` | `G16` `16s×16d`, table-free (`U8`) | 4.625 | 148 | Locked spec | Recommended 4-bit format: zero LUT, register FMA decode, matches `HINT4XL`. |
| **`HINT5 v2`** | `hint_v2.py --bits 5` | `G16` `16s×16d`, table-free (`U8`) | 5.625 | 180 | Candidate | Higher-precision trunk or `down_proj` in mixed-width packs. |
| **`HINT6 v2`** | `hint_v2.py --bits 6` | `G16` `16s×16d`, table-free (`U8`) | 6.625 | 212 | Candidate | Near-`HINT8` trunk quality at ~18% lower bandwidth. |

### One-pass mixed-width & projection-split presets (`hint_v2.py`)

MoE models concentrate sensitivity in the dense trunk and routed `down_proj` banks, while `gate_up_proj` banks tolerate
lower bit-widths. `hint_v2.py build` builds mixed-width packs in **one pass** using `--trunk-bits` and `--down-bits`:

| Preset | Flags (`hint_v2.py build ...`) | Layout summary | Use case |
|---|---|---|---|
| **`HINT4/2`** | `--bits 2 --trunk-bits 4 --scope all` | `HINT4 v2` trunk (4.625 bpw) + canonical `HINT2 v2` `G8 4s×8d` experts (2.750 bpw) | Fits large MoE models into tight RAM budgets while protecting trunk precision. |
| **`HINT5+3`** | `--bits 3 --trunk-bits 5 --scope all` | `HINT5 v2` trunk (5.625 bpw) + `HINT3 v2` experts (3.625 bpw) | Balanced sub-4-bit MoE operating point. |
| **`HINT6+4`** | `--bits 4 --trunk-bits 6 --scope all` | `HINT6 v2` trunk (6.625 bpw) + `HINT4 v2` experts (4.625 bpw) | High-accuracy all-v2 pack without an 8-bit trunk. |
| **Projection split** | `--bits 3 --down-bits 5 --scope experts` (or `--bits 2 --down-bits 4`) | Higher width on routed `*.down_proj`, lower width on `*.gate_up_proj` | Targets the ~1/3 of expert weights that dominate KLD sensitivity. |

### Why PLE n-gram tables stay at `HINT4 v2` (`76 B/row`)

Qwen4's per-layer embedding (PLE) n-gram tables ("engrams") are unrotated 128-value rows streamed from SSD on demand
rather than held in unified GPU memory. Because they do not compete for VRAM bandwidth, all `HINT2–HINT6 v2` packs keep
the PLE n-gram table at **`HINT4 v2`** (`L4G16M8-B128F-V2`, `76 B/row`, `4.75 bpw`) using the exact same table-free
`16s × 16d` formula as `HINT4 v2` experts.

### SSD-streaming alignment guarantees

Every `HINT2–HINT6 v2` routed expert tensor is designed for direct disk-to-memory streaming with zero load-time
transposing or repacking:
- Expert index `E` stays on axis 0 (`weight [E, N, K×B/8]`, `mscales [E, N, (K/256)×M_B]`, `scales [E, N, K/256]`,
  where `M_B = 20` for `HINT2 v2` and `M_B = 16` for `HINT3–HINT6 v2`).
- Each expert's codes live in a single contiguous `b256-plane` tensor (no separate bit-plane tensors).
- For standard MoE dimensions (e.g. Qwen4-35B-A3B `H = 2048`, `I_moe = 512`), every single routed expert's `weight`,
  `mscales`, and `scales` slice is an exact multiple of both **4 KiB NVMe sectors** and **16 KiB Apple Silicon pages**
  (see [docs/formats/hint-v2.md](../../docs/formats/hint-v2.md#tensors-and-ssd-streaming-compatibility)).

---

## 3. End-to-End Quickstart Workflows

### Workflow A: Base pack (`HINT8`) and legacy v1 `HINT4L` builds (`quantize_hint4l.py`)

Start from a 16-bit (`BF16`/`F16`/`F32`) HuggingFace safetensors checkpoint. The quantizer refuses already-quantized
sources by name. For new 4-bit or mixed-width packs, build a `HINT8` base pack here (step 2a) and quantize experts or
trunk with **`HINT4 v2`** / **`HINT2–HINT6 v2`** in [Workflow B](#workflow-b-hint4-v2-hint2hint6-v2-and-one-pass-mixed-width-builds);
`HINT4L` (`hint4l-g16`) is the legacy v1 LUT format kept for compatibility and historical reproduction.

```bash
# 1. Inspect the conversion plan and estimated size on CPU (no GPU or Hessians required)
python3 tools/quantize/quantize_hint4l.py --src /path/to/model-bf16 --dry-run

# 2a. Full-precision HINT8 base pack (recommended starting point for Workflow B HINT v2 builds or dense models)
python3 tools/quantize/quantize_hint4l.py \
    --src /path/to/model-bf16 --dst /path/to/pack-hint8 \
    --trunk-format hint8 --expert-format hint8 --no-hessians

# 2b. Fast calibration-free RTN build (legacy v1 HINT4L, Apple Silicon GPU, no Hessians)
python3 tools/quantize/quantize_hint4l.py \
    --src /path/to/model-bf16 --dst /path/to/pack-hint4l-rtn --no-hessians

# 2c. Legacy v1 HINT4L Hessian-guided GPTQ build (Apple Silicon GPU; prefer Workflow B / HINT4 v2 for new packs)
python3 tools/quantize/quantize_hint4l.py \
    --src /path/to/model-bf16 --dst /path/to/pack-hint4l-gptq \
    --hessians /path/to/h1-out/h1 --pack-name HINT4L
```

> **Note:** `quantize_hint4l.py` defaults to `--trunk-format hint8`, `--expert-format hint4l-g16`, `--rounding gptq`,
> `--hint8-rounding gptq`, `--cd-iters 2`, `--rtn-without-hessian mtp`, and `--verify` (bit-exact unpack verification
> on every tensor). For non-Qwen4 models where some tensors lack Hessians, pass `--rtn-without-hessian any` (or
> `--no-hessians` for pure RTN).

#### Historical Qwen4-35B-A3B legacy v1 `HINT4L` reproduction record

The three-step legacy v1 recipe below reproduces the historical Qwen4-35B-A3B `HINT4L` pack (R0, verified 2026-12-14
against the strict-f32 oMLX 0.8.5 reference); for new builds, use `HINT4 v2` in Workflow B:

```bash
# Step 1: Collect Hessians (inside oMLX >= 0.8.5 Python environment, Apple Silicon)
<omlx-venv>/bin/python -I tools/quantize/collect_h1.py collect \
    --model /path/to/Qwen4-35B-A3B --tokens /path/to/calib-B-ctx2048-n2048.npy \
    --out /path/to/h1-out --cache-limit-gib 16 --mem-limit-gib 240

# Step 2: Quantize trunk (HINT8 GPTQ) + experts (HINT4L GPTQ)
<quantizer-venv>/bin/python -I tools/quantize/quantize_hint4l.py \
    --src /path/to/Qwen4-35B-A3B --dst /path/to/pack --hessians /path/to/h1-out/h1 --pack-name HINT4L

# Step 3: Attach the published standalone PLE n-gram table beside the pack (CPU-only)
# Place OpensourceWTF/Qwen4-35B-A3B-NGRAM-HINT4XL in the same parent folder as --dst.
<quantizer-venv>/bin/python -I tools/quantize/quantize_ple_ngram.py assemble \
    --pack /path/to/pack --table /path/to/Qwen4-35B-A3B-NGRAM-HINT4XL --dst /path/to/pack-TL4XL \
    --expect-sha256 9b7ea42dedaa7b30a76674a8b96e6af682c6f7402ec679da470f0727c775e7df
```

<details>
<summary>Pinned Qwen4-35B-A3B reference inputs, runtime profile, and KLD equivalence evidence</summary>

**Pinned inputs:**

| Input | Value |
|---|---|
| Source checkpoint | `Qwen/Qwen4-35B-A3B` (revision `c06f0c19`, BF16; `config.json` sha256 `14f1a7430d1af641c545ad54bff3c0541994dc5a8061cd58245ff6f484a0b1ba`) |
| Calibration file | `calib-B-ctx2048-n2048.npy`, shape `[2048, 2048]` int32 (tokenizer `acfb8b5f`, eos `248044`), sha256 `03d4c10c66cc9ec02ee707aa2e465203917d04562612016394d4ea6e42af4df2` |
| Calibration text | RedPajama-Data-1T v1.0.0: 256 MiB head per source, books excluded, mixed by token counts, seed 0 |
| N-gram table | `OpensourceWTF/Qwen4-35B-A3B-NGRAM-HINT4XL`; `ple_ngram_table.json` sha256 `9b7ea42dedaa7b30a76674a8b96e6af682c6f7402ec679da470f0727c775e7df` |

**Measured runtime & peak memory (Apple Silicon, 2026-12-14):**

| Step | Process peak memory | Wall time |
|---|---:|---:|
| 1. `collect_h1.py collect` | 125 GiB | 1,826 s |
| 2. `quantize_hint4l.py` | 15.3 GiB | 2,216 s |

**KLD equivalence vs strict-f32 oMLX 0.8.5 reference (36 × 8,192-token windows each, paired block bootstrap 10,000 replicates, 95% CI):**

| Pack | `sel-rp` KLD | `sel-rp` top-1 | `sel-code` KLD | `sel-code` top-1 |
|---|---:|---:|---:|---:|
| Shipped `HINT4L` | 0.033528 | 92.695% | 0.047800 | 95.370% |
| Standard recipe (R0) | 0.033502 | 92.721% | 0.047794 | 95.370% |
| Difference (95% CI) | +0.000027 (−0.000291 to +0.000348) | — | +0.000006 (−0.000493 to +0.000531) | — |

Both confidence intervals contain zero. `tools/quantize/tests/standard_recipe_test.py` pins every default in
`convert_settings` and `build_parser()` against R0's recorded settings.

</details>

---

### Workflow B: `HINT4 v2`, `HINT2–HINT6 v2`, and one-pass mixed-width builds

`hint_v2.py` builds on top of a `--base` pack (any sharded `HINT8`, `HINT4L`, or `HINT v2` pack produced by
`quantize_hint4l.py` or `hint_v2.py`) and hard-links every untouched shard so disk overhead is minimal. `hint4_v2.py`
is a convenience wrapper locked to `--bits 4 --scope experts`. Every tool writes and checks `config.json` format
records through one owner (`format_records.py`), and `hint_v2.py restate` rewrites or checks (`--check`) those records
without touching weights.

```bash
# 1. Uniform HINT4 v2 routed experts (4.625 bpw, locked spec) on top of a base pack
python3 -I tools/quantize/hint_v2.py build \
    --src /path/to/model-bf16 --hessians /path/to/h1-out/h1 \
    --base /path/to/base-pack --dst /path/to/pack-h4v2 \
    --bits 4 --scope experts

# 2. One-pass HINT4/2: HINT4 v2 trunk (4.625 bpw) + canonical HINT2 v2 G8 4s×8d experts (2.750 bpw)
python3 -I tools/quantize/hint_v2.py build \
    --src /path/to/model-bf16 --hessians /path/to/h1-out/h1 \
    --base /path/to/base-pack --dst /path/to/pack-h4t-h2e \
    --bits 2 --trunk-bits 4 --scope all

# 3. One-pass HINT5+3 (HINT5 trunk + HINT3 experts) or HINT6+4 (HINT6 trunk + HINT4 experts)
python3 -I tools/quantize/hint_v2.py build \
    --src /path/to/model-bf16 --hessians /path/to/h1-out/h1 \
    --base /path/to/base-pack --dst /path/to/pack-h5t-h3e \
    --bits 3 --trunk-bits 5 --scope all

python3 -I tools/quantize/hint_v2.py build \
    --src /path/to/model-bf16 --hessians /path/to/h1-out/h1 \
    --base /path/to/base-pack --dst /path/to/pack-h6t-h4e \
    --bits 4 --trunk-bits 6 --scope all

# 4. One-pass projection split: HINT5 down_proj + HINT3 gate_up_proj (add --emit-as-hint8 for direct I8 proxy)
python3 -I tools/quantize/hint_v2.py build \
    --src /path/to/model-bf16 --hessians /path/to/h1-out/h1 \
    --base /path/to/base-pack --dst /path/to/pack-h5d-h3gu \
    --bits 3 --down-bits 5 --scope experts

# 5. Losslessly expand to HINT8 and verify byte-for-byte on CPU (no GPU or MLX required)
python3 -I tools/quantize/hint_v2.py expand \
    --pack /path/to/pack-h4t-h2e --dst /path/to/pack-h4t-h2e-i8

python3 -I tools/quantize/hint_v2.py check \
    --base /path/to/base-pack --pack /path/to/pack-h4t-h2e \
    --expanded /path/to/pack-h4t-h2e-i8 \
    --bits 2 --trunk-bits 4 --scope all
```

To test a candidate bit-width quickly on a small subset of layers before running a full build:

```bash
python3 -I tools/quantize/hint_v2.py probe \
    --src /path/to/model-bf16 --hessians /path/to/h1-out/h1 \
    --out /tmp/probe-h3.json --bits 3 --scope experts --layers 5,20,35 --experts 32
```

---

### Workflow C: Collecting Hessians (`collect_h1.py`) & Custom Hessian Contract

#### Calibration `.npy` input format

`collect_h1.py collect --tokens <path>` expects a 2-D NumPy integer array (`int32` or `int64`) of shape
`[num_sequences, seq_len]` containing token IDs from the target model's tokenizer.

You can generate a calibration `.npy` file from any tokenized text corpus:

```python
import numpy as np
# Example: 128 sequences of 2048 token IDs -> shape (128, 2048), dtype int32
tokens = np.asarray(token_id_lists, dtype=np.int32)
assert tokens.ndim == 2
np.save("calib.npy", tokens)
```

Optionally place a sidecar `<tokens>.npy.json` with `{"id": "...", "sha256": "<sha256 of calib.npy>"}` for provenance;
if present, `collect_h1.py` verifies the hash and refuses mismatched records.

#### Collecting & comparing Hessians (Qwen4-35B-A3B via oMLX)

```bash
# Collect H1 = mean(x^T x) in the H256-rotated basis (run inside oMLX >= 0.8.5 Python)
<omlx-venv>/bin/python -I tools/quantize/collect_h1.py collect \
    --model /path/to/Qwen4-35B-A3B --tokens /path/to/calib.npy \
    --out /path/to/h1-out --cache-limit-gib 16 --mem-limit-gib 240

# Compare two Hessian runs on CPU (no MLX required)
python3 tools/quantize/collect_h1.py compare /path/to/h1-new /path/to/h1-ref --json /tmp/h1-diff.json
```

#### Supplying custom Hessians for non-Qwen4 models

Because `quantize_hint4l.py` and `hint_v2.py` read plain `.npy` files, you can collect $H = \frac{1}{T}\sum x^T x$
using any forward pass (PyTorch, MLX, JAX), rotate it into the `H256` basis using `collect_h1.rotate_gram_full` (for
`[K, K]`) or `collect_h1.rotate_gram_blocks` (for `[..., K//256, 256, 256]`), and pass `--hessians <dir>/h1`:

```text
<h1-out>/
├── meta.json                       # Required collector record (JSON object; e.g. {"forward": "custom", "sequences": 128, ...})
└── h1/
    ├── layers.0.self_attn.q_proj.npy             # Trunk linear: float32 [K, K] or [K//256, 256, 256]
    ├── layers.0.mlp.experts.gate_up_proj.npy     # Per-expert bank: float32 [E, K//256, 256, 256] or [E, K, K]
    ├── layers.0.mlp.experts.gate_up_proj.bank.npy    # Whole-bank fallback H: float32 [K//256, 256, 256] or [K, K]
    └── layers.0.mlp.experts.gate_up_proj.tokens.npy  # Routed token counts per expert: int64 [E]
```

Key lookup rules (`_hessian_keys` and `resolve_bank_hessian`):
- Strip leading `model.language_model.`, `language_model.`, or `model.` prefixes and trailing `.weight` (both dotted
  and underscore forms are tried). `mtp.*` tensors never match trunk `layers.*` files.
- `<h1-out>/meta.json` (in `--hessians` or its parent directory) is required so every quantized pack records Hessian
  provenance.
- For 3-D expert banks, per-expert Hessians + `.tokens.npy` are the default; experts with fewer than
  `--min-expert-tokens` (default `K`) fall back to `.bank.npy`. To intentionally use one shared Hessian for all
  experts in a bank, pass `--shared-bank-hessian`.

---

### Workflow D: Quantizing, packaging & assembling PLE n-gram tables (Qwen4)

`quantize_ple_ngram.py` quantizes Qwen4's unrotated 128-value PLE n-gram rows on the projection Gram
$G_h = W_{k,h}^T W_{k,h} / \|W_k\|_F^2 + W_{v,h}^T W_{v,h} / \|W_v\|_F^2$ (`--gram balanced`):

```bash
# 1. Quantize the BF16 PLE n-gram table to table-free HINT4 v2 (76 B/row, GPU/MLX; resumable per shard)
python3 -I tools/quantize/quantize_ple_ngram.py convert \
    --src /path/to/Qwen4-35B-A3B --out /path/to/ngram-h4v2-artifact \
    --gram balanced --format hint4v2

# 2. Package the artifact into a standalone publishable directory + ple_ngram_table.json manifest (CPU)
python3 -I tools/quantize/quantize_ple_ngram.py table \
    --artifact /path/to/ngram-h4v2-artifact \
    --dst /path/to/Qwen4-35B-A3B-NGRAM-HINT4V2 \
    --repo your-org/Qwen4-35B-A3B-NGRAM-HINT4V2
# Prints: TABLE ...; ple_ngram_table.json sha256 <MANIFEST_SHA256>

# 3. Attach the standalone table beside any pack (CPU; hard-links non-PLE shards, verifies sha256 before writing)
python3 -I tools/quantize/quantize_ple_ngram.py assemble \
    --pack /path/to/pack-h4t-h2e \
    --table /path/to/Qwen4-35B-A3B-NGRAM-HINT4V2 \
    --dst /path/to/pack-h4t-h2e-with-engram \
    --expect-sha256 <MANIFEST_SHA256>

# Optional: Expand the quantized PLE artifact back to BF16 inside a pack for offline parity/KLD checks (GPU/MLX)
python3 -I tools/quantize/quantize_ple_ngram.py expand \
    --artifact /path/to/ngram-h4v2-artifact \
    --pack /path/to/pack-h4t-h2e-with-engram \
    --dst /path/to/pack-h4t-h2e-bf16-engram
```

---

### Workflow E: Reproducing the CPU-only `H256` SQNR shootout

Run the full post-`H256` synthetic Gaussian SQNR comparison across `HINT2–HINT6 v2`, `HINT8`, `G8` vs `G16` crossovers,
sub-3-bit lattice/trellis alternatives, `MXFP4`, `Affine-2/3/4`, `HINT4L`, and `HINT4XL` on **any CPU** (NumPy only):

```bash
python3 tools/quantize/hint_v2_shootout.py --blocks 512 --trellis-blocks 64 --json /tmp/hint_v2_shootout.json
```

---

## 4. Model Compatibility Matrix

| Capability / Tool | Generic HF Dense (`K % 256 == 0`) | Generic HF MoE (3D stacked `*.mlp.experts.{gate_up_proj,down_proj}`) | Generic HF MoE (2D per-expert `*.experts.<idx>.*`) | Qwen4-35B-A3B | Notes |
|---|---|---|---|---|---|
| `quantize_hint4l.py` (RTN `--no-hessians` or GPTQ `--hessians`) | **Yes** (single-file or sharded) | **Yes** (single-file or sharded) | **Yes** (single-file or sharded) | **Yes** | Skips norms, biases, embeddings, router gates, vision (unless `--include-vision`), and any tensor with `K % 256 != 0`. Use `--include <regex>` / `--exclude <regex>` for custom layer names. |
| `hint_v2.py --scope trunk` (`build`, `probe`, `expand`, `check`) | **Yes** (sharded) | **Yes** (sharded) | **Yes** (sharded) | **Yes** | Requires sharded safetensors (`model.safetensors.index.json`) and a `hint4l_quant` base pack. |
| `hint_v2.py --scope experts` / `all` (`build`, `probe`, `expand`, `check`) | N/A | **Yes** (sharded) | Not yet | **Yes** | Targets stacked 3D `*.mlp.experts.{gate_up_proj,down_proj}` banks. |
| `splice_trunk.py build` / `check` | **Yes** (sharded) | **Yes** (sharded) | **Yes** (sharded) | **Yes** | Re-rounds RTN `HINT8` 2D trunk linears with GPTQ. |
| `splice_trunk.py donor` / `layers` | N/A | **Yes** (sharded) | Not yet | **Yes** | Splices 3D `*.mlp.experts.{gate_up_proj,down_proj}` banks by layer. |
| `collect_h1.py collect --forward omlx` | No (use custom H1) | No (use custom H1) | No (use custom H1) | **Yes** | Hooks oMLX's Qwen4 forward pass directly. `collect_h1.py compare` works on any H1 dir. |
| `quantize_ple_ngram.py` | No | No | No | **Yes** | Specific to Qwen4's 128-wide PLE n-gram embedding shards. |
| `hint_v2_shootout.py` | **Yes** (synthetic) | **Yes** (synthetic) | **Yes** (synthetic) | **Yes** | Pure NumPy post-`H256` Gaussian benchmark. |

**Recognized 2-D trunk linear suffixes (`TRUNK_2D_SUFFIXES`):** `q_proj`, `k_proj`, `v_proj`, `o_proj`, `q_a_proj`,
`q_b_proj`, `kv_a_proj_with_mqa`, `kv_b_proj`, `qkv_proj`, `gate_proj`, `up_proj`, `down_proj`, `gate_up_proj`,
`shared_expert.*`, `shared_experts.*`, `lm_head.weight`, plus Qwen4 linear-attention, indexer, hyper-connection, and
PLE projection suffixes. Any other 2-D/3-D linear with `K % 256 == 0` can be opted in with repeatable `--include <regex>`.

---

## 5. Complete CLI, Architecture & Metadata Reference

### CLI Reference

#### `quantize_hint4l.py`

| Category | Flags (defaults) |
|---|---|
| Inputs / outputs | `--src`, `--dst`, `--pack-name`, `--dry-run`, `--oracle`, `--verify` / `--no-verify` (`True`), `--chunk-rows` (`1024`) |
| Formats & selection | `--expert-format {hint4l-g8,hint4l-g16b,hint4l-g16-m8,hint4l-g16,hint4l-g32,hint8,raw}` (`hint4l-g16`), `--trunk-format {hint8,hint4l-g8,hint4l-g16b,hint4l-g16,hint4l-g32,raw}` (`hint8`), `--emit-as-hint8`, `--bf16-scales`, `--lut-npy`, `--mixed-hint8-layers`, `--include-vision`, `--include` (repeatable regex), `--exclude` (repeatable regex) |
| Rounding & Hessians | `--rounding {gptq,yaqa}` (`gptq`), `--hessians`, `--no-hessians`, `--fast`, `--hint8-rounding {gptq,rtn}` (`gptq`), `--gptq-damp` (`0.01`), `--cd-iters` (default `None` → `2`), `--sweep-only`, `--shared-bank-hessian`, `--min-expert-tokens` (default `K`), `--expert-h-shrink`, `--rtn-without-hessian {none,mtp,any}` (`mtp`), `--sketch`, `--yaqa-row-block` (`64`), `--yaqa-damp-out`, `--sketch-truncated-ok` |

#### `hint_v2.py` (and `hint4_v2.py` locked to `--bits 4 --scope experts`)

| Subcommand | Options (defaults) | Runtime |
|---|---|---|
| `probe` | `--src`, `--hessians`, `--out`, `--bits {2,3,4,5,6}` (`4`), `--scope {experts,trunk,all}` (`experts`), `--layers` (`5,20,35`), `--experts` (`32`), `--tables` | GPU (MLX) |
| `build` | `--src`, `--hessians`, `--base`, `--dst`, `--bits {2,3,4,5,6}` (`4`), `--trunk-bits {2,3,4,5,6}` (`None`), `--down-bits {2,3,4,5,6}` (`None`), `--scope {experts,trunk,all}` (`experts`), `--emit-as-hint8` | GPU (MLX) |
| `expand` | `--pack`, `--dst`, `--bits` (`None`), `--trunk-bits` (`None`), `--down-bits` (`None`), `--scope {experts,trunk,all}` (`all`) | CPU (NumPy) |
| `check` | `--base`, `--pack`, `[--expanded]`, `--bits` (`None`), `--trunk-bits` (`None`), `--down-bits` (`None`), `--scope {experts,trunk,all}` (`all`) | CPU (NumPy) |
| `restate` | `--pack`, `[--check]`, `[--table]`, `[--mixed-layers FORMAT=LAYERS]` | CPU (NumPy) |

#### `collect_h1.py`

| Subcommand | Options (defaults) | Runtime |
|---|---|---|
| `collect` | `--model`, `--tokens`, `--out`, `--forward omlx` (`omlx`), `--batch` (`1`), `--seq-start` (`0`), `--max-seqs`, `--max-nll` (`6.0`), `--split-layers`, `--split-at` (`1536`), `--full-k-layers`, `--counts-only`, `--no-nax`, `--mem-limit-gib`, `--cache-limit-gib` | GPU (MLX + oMLX) |
| `compare` | `<new> <ref> [--json <path>]` | CPU (NumPy) |
| `selftest` | — | GPU (MLX) |

#### `quantize_ple_ngram.py`

| Subcommand | Options (defaults) | Runtime |
|---|---|---|
| `selftest` | — | GPU (MLX) |
| `proxy` | `--src`, `--calib`, `--seqs` (`2016:2048`), `--out`, `--gram {raw,balanced}` (`balanced`), `--formats` (`hint4l,hint4xl`) | GPU (MLX) |
| `convert` | `--src`, `--out`, `--source-name`, `--gram {raw,balanced}` (`balanced`), `--format {hint4l,hint4xl,hint4v2}` (`hint4xl`) | GPU (MLX) |
| `table` | `--artifact`, `--dst`, `--repo` | CPU (NumPy) |
| `assemble` | `--pack`, `--dst`, `--table` or `--artifact`, `--expect-sha256` | CPU (NumPy) |
| `verify` | `--table` or `--artifact`, `[--expect-sha256]` | CPU (NumPy) |
| `expand` | `--artifact`, `--pack`, `--dst` | GPU (MLX) |

#### `splice_trunk.py`

| Subcommand | Options (defaults) | Runtime |
|---|---|---|
| `build` | `--base`, `--src`, `--hessians`, `--dst`, `--gptq-damp` (`0.01`) | GPU (MLX) |
| `check` | `--base`, `--dst` | CPU (NumPy) |
| `donor` | `--base`, `--donor`, `--dst`, `--layers`, `--workers` (`4`) | CPU (NumPy) |
| `donor-check` | `--base`, `--donor`, `--dst` | CPU (NumPy) |
| `layers` | `--base`, `--plan`, `--pack` (repeatable `NAME=DIR`), `--dst`, `--pack-name`, `--workers` (`4`) | CPU (NumPy) |
| `layers-check` | `--base`, `--dst` | CPU (NumPy) |

#### `hint_v2_shootout.py`

| Options (defaults) | Runtime |
|---|---|
| `--blocks` (`512`), `--trellis-blocks` (`64`), `--json` (`None`) | CPU (NumPy) |

---

### Pack metadata contract & fail-closed rules

Every quantized pack records self-describing metadata in `config.json` (and detailed per-tensor metrics in
`hint4l_report.json` for `quantize_hint4l.py`):

- **`hint4l_quant`**: records `trunk_format`, `expert_format`, `trunk_layout`, `expert_layout`, `emit_as_hint8`,
  `hadamard` (`256`), `block_size` (`256`), `passes`, `alphas`, `post_sweep`, `hint8_scale`, `rounding`,
  `hint8_rounding`, and `tool_commit`.
- **`hint_v2.<scope>`** (written by `hint_v2.py`): records `bits`, `format` (`hint2v2-g8-m5` or `hint{B}v2-g16-m8`),
  `layout` (`L2G8M5-H256-B256F-V2` or `L{B}G16M8-H256-B256F-V2`), `packing: "b256-plane"`, `emit_as_hint8`, canonical
  `table` name, exact `k_scale_hex` / `k_shift_hex`, `levels`, `tensors`, `tool_commit`, `rounding`, `hessians`, and
  `relative_h_error`.
  - Uniform 4-bit expert packs also mirror the legacy `hint4_v2` block; rebuilding experts at any other width or with
    `--down-bits != 4` drops any inherited `hint4_v2` block.
  - When `--down-bits != --bits`, `hint_v2.experts.down_proj` records the `down_proj` table and tensor list, and packed
    packs record `expert_format = "hint{B}+down{D}v2-g16-m8"` (or `hint2+down{D}v2-g8-m5`) and
    `expert_layout = "L{B}+D{D}G16M8-H256-B256F-V2"` (or `L2+D{D}G8M5-H256-B256F-V2`) so uniform-only engines fail
    closed.
  - `--trunk-bits` is refused unless `--scope` includes `trunk`; `--down-bits` is refused unless `--scope` includes
    `experts` and the base pack has both `*.down_proj` and non-`down_proj` expert banks.
  - `expand` validates every target tensor header before creating `<dst>.partial`, so a refused pack leaves no partial
    output behind.

#### Pre-upload verification gate (CPU-only)

Before uploading a quantized pack or standalone PLE n-gram table (e.g. to HuggingFace), run the CPU verification gate
to confirm strict safetensors header bounds, exact byte lengths, `config.json` format records, and shard SHA-256s:

```bash
# Verify a quantized pack (strict header read of every shard + config.json record check)
python3 -I tools/quantize/hint_v2.py restate --pack /path/to/pack --check

# Verify a standalone PLE n-gram table (checks ple_ngram_table.json + every shard SHA-256 + headers)
python3 -I tools/quantize/quantize_ple_ngram.py verify --table /path/to/Qwen4-35B-A3B-NGRAM-HINT4
```

---

### Rounding architecture (`round_tensor` & `formats/mlx_f32.py`)

Every pack-writing quantization runs on Apple Silicon Metal through one dispatch table: `round_tensor` in
`formats/gpu_lut.py`.
- `formats/mlx_f32.py` sets `MLX_ENABLE_TF32=0` before importing `mlx.core` and runs `check_f32_matmul()` at runtime so
  all float32 Hessian factors, sweeps, and Gram updates stay full-precision f32 (never TF32).
- **GPTQ/LDLQ** (default with `--hessians`): group-level act-order (descending mean $H$ diagonal) for `HINT4`/`HINT v2`
  and per-column act-order for `HINT8`, start-scale search over `(0.90, 1.0, 1.10)` (or `M8_ALPHAS = (0.94, 1.0, 1.06)`
  for 256-row tables), damping `0.01`, followed by `--cd-iters 2` rounds of coordinate descent and closed-form
  $H$-weighted outer-scale refit (`--sweep-only` disables post-sweep CD/refit).
- **RTN** (`--no-hessians`, experimental): no calibration data; 3-alpha 2-pass least-squares scale refit (`--fast` runs
  1 pass at alpha `1.0`).
- **YAQA** (`--rounding yaqa --sketch <dir>`, experimental): clean-room two-sided Kronecker LDLQ (`formats/yaqa.py`,
  `formats/yaqa_gpu.py`) from an external sketch store; see [Appendix M.5](../../docs/paper/README.md#m5-yaqa-against-its-paper-and-its-official-code)
  for its comparison against GPTQ.
- Pure-NumPy float64 reference rounders live exclusively in `tests/reference/` for parity checks and are never imported
  by pack builders (`tests/round_tensor_test.py`). `require_round_tensor.sh <repo>` verifies that a checkout includes
  the `round_tensor` commit (`c8c18101`).

---

## 6. Troubleshooting

| Error / Symptom | Cause | Fix |
|---|---|---|
| `Missing required dependency (No module named 'numpy')` | Python venv does not have dependencies installed | Run `pip install -r tools/quantize/requirements.txt`. |
| `MLX Metal GPU is not available` / `MLX is not installed` | Running a GPU build/probe/convert command on Linux, Intel Mac, or a venv without MLX | Run GPU quantization on an Apple Silicon Mac with `mlx>=0.33`. Use CPU-only commands (`--dry-run`, `hint_v2.py expand`/`check`, `splice_trunk.py check`/`donor`, `hint_v2_shootout.py`) on CPU machines. |
| `collect --forward omlx requires oMLX (>= 0.8.5) and mlx-vlm` | Running `collect_h1.py collect` outside an oMLX environment | Run step 1 inside an oMLX Python venv (`omlx>=0.8.5` + `mlx-vlm`), or supply custom H1 `.npy` files per Workflow C. |
| `no Hessian source. Refused` | Ran `quantize_hint4l.py` without `--hessians`, `--sketch`, or `--no-hessians` | Pass `--hessians <h1-out>/h1` for GPTQ, or `--no-hessians` for calibration-free RTN. |
| `no collector meta.json beside or in it. Refused` | `--hessians` directory lacks `<dir>/meta.json` (or parent `meta.json`) | Point `--hessians` at `<collect_h1-out>/h1` (with `meta.json` next to it), or write a minimal `meta.json` for custom Hessians. |
| `no Hessian in <dir> ... Refused` | A quantized tensor has no matching `.npy` file in `--hessians` | Check filename lookup rules in Workflow C, or pass `--rtn-without-hessian any` to allow RTN fallback on tensors without Hessians. |
| `the source is already quantized` | `--src` points to an `I8`/`U8` quantized pack instead of a 16-bit checkpoint | Always pass the original `BF16`/`F16`/`F32` checkpoint to `--src`. |
| `<dst> or <dst>.partial exists: never overwritten` | Destination or a leftover `.partial` directory from an interrupted run already exists | Remove or rename the existing directory before re-running. |
| `MemoryError: ... needs X GiB ..., Y GiB available` | `formats/job_memory.py` `admit()` guard blocked a job exceeding available memory + 16 GiB headroom | Close memory-heavy apps, raise `sudo sysctl iogpu.wired_limit_mb=...` on high-RAM Macs, or narrow the quantized tensors (`--exclude` / `--include` in `quantize_hint4l.py`, or `--scope experts` / `--scope trunk` in `hint_v2.py`). |
| `GptqFactorError: ... no Cholesky factor of H^-1` | A Hessian block is not positive definite (e.g., corrupted, zero, or NaN calibration data) | Re-collect Hessians and verify with `collect_h1.py compare` / finite checks, or increase `--gptq-damp`. |
| `--trunk-bits requires --scope trunk or --scope all` (or `--down-bits` / `experts`) | Width override flag passed for a scope not being built/checked | Include the matching `--scope` (`experts`, `trunk`, or `all`). |
| `missing model.safetensors.index.json` | Passed a single-file checkpoint to `hint_v2.py` or `splice_trunk.py` | Use a sharded checkpoint/pack (`model.safetensors.index.json`), or use `quantize_hint4l.py` which supports single-file checkpoints. |
| Some tensors stayed `BF16` / `F16` after quantization | Tensor's inner dimension `K` is not divisible by 256, or its name did not match `TRUNK_2D_SUFFIXES` | `H256` requires `K % 256 == 0`. For `K % 256 == 0` tensors with custom names, pass `--include '<regex>'` (and check with `--dry-run`). |
| `ple_ngram_table.json sha256 ..., --expect-sha256 ...: refused` | Standalone PLE n-gram table manifest hash does not match `--expect-sha256` | Verify you downloaded/built the exact table matching the expected manifest SHA-256. |

---

## 7. Tests

### CPU-only tests (run on any machine with NumPy — no GPU or MLX required)

```bash
python3 -I tools/quantize/tests/cli_usability_test.py
python3 -I tools/quantize/tests/hint4_v2_test.py
python3 -I tools/quantize/tests/hint36_format_test.py
python3 -I tools/quantize/tests/standard_recipe_test.py collect quantize hessians ngram ngram-sha
python3 -I tools/quantize/tests/hessian_guards_test.py factor-cpu missing-h forward hint8-actorder sweep-only-cpu sweep-only-sketch records
```

### Apple Silicon GPU tests (require macOS arm64 + MLX)

| Command | What it verifies |
|---|---|
| `python3 -I tools/quantize/tests/standard_recipe_test.py` | Full standard recipe including end-to-end GPU `build` and `rtn-record` on a synthetic checkpoint. |
| `python3 -I tools/quantize/tests/round_tensor_test.py` | Every pack builder routes through `round_tensor`, loads no `tests.reference` rounder, refuses removed flags, matches `HINT8` scales bit-for-bit, and passes `require_round_tensor.sh`. |
| `python3 -I tools/quantize/tests/gpu_rounding_test.py` | GPU Hessian factor, act-order tie handling, padding, refusals, and planted GPTQ parity. |
| `python3 -I tools/quantize/tests/hint8_gptq_gpu_test.py` | GPU `HINT8` GPTQ against float64 reference. |
| `python3 -I tools/quantize/tests/hint36_v2_test.py` | `HINT2–HINT6 v2` GPU rounding, packing parity, and `hint_v2.py` end-to-end. |
| `python3 -I tools/quantize/tests/hessian_guards_test.py` | All Hessian guard cases including `factor-gpu`, `expert-dtype`, and `sweep-only-gpu`. |
| `python3 -I tools/quantize/tests/job_memory_test.py` | `F_NOCACHE` readers, `tensor_bill`, and `admit()` memory ceiling bounds. |
| `python3 -I tools/quantize/quantize_hint4l.py --oracle` | 13-case end-to-end safetensors, GPTQ, splice, and GPU parity oracle. |
| `python3 -I tools/quantize/quantize_ple_ngram.py selftest` | PLE n-gram row format round-trips (`hint4l`, `hint4xl`, `hint4v2`) and GPTQ vs RTN objective. |
| `python3 -I tools/quantize/tests/v1_check.py <pack>` | Validates a quantized pack against the `HINT8`/`HINT4L` specification. |
| `python3 -I tools/quantize/tests/gpu_rounding_parity.py` | Compares GPU rounders against float64 reference on real model tensors and Hessians (requires local checkpoint + H1). |

---

## 8. File Map

| File | Purpose |
|---|---|
| `requirements.txt` | Python dependencies (`numpy` everywhere; `mlx` on Apple Silicon macOS). |
| `quantize_hint4l.py` | Main streaming safetensors quantizer (`HINT8` trunk + `HINT4`/`HINT8` experts), settings owner (`convert_settings`), tensor classifier, Hessian policy, and `--oracle`. |
| `hint_v2.py`, `hint4_v2.py` | Width-parameterized `HINT2–HINT6 v2` quantizer (`probe`, `build`, `expand`, `check`), supporting one-pass mixed widths (`--trunk-bits`, `--down-bits`); `hint4_v2.py` locks to `--bits 4 --scope experts`. |
| `collect_h1.py` | Collects `H256`-rotated GPTQ Hessians (`H1`) from Qwen4 BF16 via oMLX (`collect`), compares H1 dirs (`compare`), and self-tests (`selftest`). |
| `quantize_ple_ngram.py` | Quantizes, packages, attaches, and expands Qwen4 PLE n-gram tables (`hint4l`, `hint4xl`, `hint4v2`). |
| `splice_trunk.py` | Re-rounds an RTN `HINT8` trunk with GPTQ (`build`/`check`) or splices routed expert banks from donor packs (`donor`, `layers`). |
| `hint_v2_shootout.py` | CPU-only post-`H256` synthetic Gaussian SQNR shootout across `HINT2–HINT6 v2`, `HINT8`, and baselines. |
| `hint_spec.py` | Shared HINT spec helpers: `splitmix64-fwht` rotation, block sizing, `HINT4XL` LUT SHA-256, and source guards. |
| `require_round_tensor.sh` | Preflight script verifying a git checkout includes the GPU-only `round_tensor` commit. |
| `data/lut_g16_m8_v1.npy` | Canonical 256-row `HINT4XL` int8 lookup table (`g16-m8-v1`). |
| `formats/formula_lut.py` | Canonical `HINT2–HINT6 v2` table-free IEEE-half bit-formula definitions and exact hex constants. |
| `formats/block_lut.py` | `HINT4` LUTs, `b256-plane` and `G8 4s×8d` 5-bit selector pack/unpack, and float64 Cholesky factor helpers. |
| `formats/gpu_lut.py`, `formats/mlx_f32.py` | `round_tensor` Metal GPU kernels and full-f32 MLX wrapper (`MLX_ENABLE_TF32=0`). |
| `formats/job_memory.py` | `F_NOCACHE` page-aligned file readers, MLX buffer cache cap, and peak-memory admission checks. |
| `formats/yaqa.py`, `formats/yaqa_gpu.py` | Clean-room YAQA two-sided Kronecker LDLQ math, sketch store reader, and GPU implementation. |
| `formats/common.py`, `formats/block_lm16.py`, `formats/trellis.py` | `H256` rotation, Lloyd-Max scale constant, baseline 4-bit quantizers, and trellis prototypes used in comparisons. |
| `tests/`, `tests/reference/` | CPU and GPU test suites plus pure-NumPy float64 reference rounders (used only for verification). |

---

## 9. Sources & Licenses

All files in `tools/quantize/` are licensed under the repository's **Apache License 2.0** (see [LICENSE](../../LICENSE)
and [NOTICE](../../NOTICE)). The GPTQ implementation is clean-room; `formats/yaqa.py` was implemented strictly from the
YAQA paper without consulting its GPL v3 code. `formats/trellis.py` follows the MUL1 codebook and fractional-rate
packing of ExLlamaV3 (MIT), attributed in [NOTICE](../../NOTICE).

- E. Frantar, S. Ashkboos, T. Hoefler, D. Alistarh. *GPTQ: Accurate Post-Training Quantization for Generative
  Pre-trained Transformers*. arXiv:2210.17323.
- A. Tseng, Z. Sun, C. De Sa. *Model-Preserving Adaptive Rounding*. arXiv:2505.22988.
- A. Tseng, J. Chee, Q. Sun, V. Kuleshov, C. De Sa. *QuIP#: Even Better LLM Quantization with Hadamard Incoherence and
  Lattice Codebooks*. arXiv:2402.04396.
- A. Tseng, Q. Sun, D. Hou, C. De Sa. *QTIP: Quantization with Trellises and Incoherence Processing*. arXiv:2406.11235.
- turboderp. *ExLlamaV3*. https://github.com/turboderp-org/exllamav3.
