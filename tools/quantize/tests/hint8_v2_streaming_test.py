#!/usr/bin/env python3
"""Comprehensive test suite for HINT v2 Packed Streaming Format (`hint-packed-streaming-v2`).

Covers the ENTIRE HINT family:
  - HINT8 (`I8-H<h>-B<b>F`), split gate/up/down and fused gate_up/down
  - HINT8-RF (`I8-H256-RF` and `I8-H64-RF` with `hadamard_by_suffix`)
  - HINT4M (`L4G32-H256-B256F` / `hint4l-g32`)
  - HINT4L (`L4G16-H256-B256F` / `hint4l-g16`, `hint4l-g8`, `hint4l-g16b` with `.mbiases`)
  - HINT4XL (`L4G16M8-H256-B256F` / `hint4l-g16-m8` and `quantization_config` `.codes` naming)
  - Mixed-layer packs (HINT8 + HINT4M + HINT4L + HINT4XL + `--trunk-per-layer` + MTP layer)
  - Rate-grouped layers (`.g0` + `.g1` mixed formats in one layer)
  - 2-D per-expert banks stacked into `packed_experts`
  - Alignment invariants (16 KiB header/tensor/expert offsets, zero gaps, `__pad__.` zero bytes & total_size exclusion)
  - Configurable `--record-align 4096` (Linux `O_DIRECT` minimum)
  - Byte-exact determinism (SHA-256 identical across two independent runs)
  - Every refusal (wrong version, unaligned offset, missing packed_record_schema, corrupted pad bytes,
    corrupted intra-record padding, mixed v1/v2 shards, pad in total_size, leaked routed tensor, bad record_align)
  - `quantize_hint4l.py` `--format-version {1,2}` + `hint_spec.quant_block(..., version=2)`

Runnable with either pytest or python3 directly (numpy only).
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import struct
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

HERE = Path(__file__).resolve().parent
QDIR = HERE.parent
if str(QDIR) not in sys.path:
    sys.path.insert(0, str(QDIR))
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import hint_spec as spec  # noqa: E402
import quantize_hint4l as qh  # noqa: E402
import repack_hint_v2 as repacker  # noqa: E402
from v2_check import SafetensorsPack, check_v2, parse_shard_schemas  # noqa: E402


# ── synthetic v1 pack builders ──


def _write_v1_safetensors(
    path: Path,
    entries: Sequence[Tuple[str, str, Sequence[int], bytes]],
    metadata: Optional[Dict[str, str]] = None,
) -> int:
    hdr: Dict[str, Any] = {}
    if metadata is not None:
        hdr["__metadata__"] = dict(metadata)
    cursor = 0
    for name, dtype, shape, buf in entries:
        hdr[name] = {"dtype": dtype, "shape": [int(d) for d in shape], "data_offsets": [cursor, cursor + len(buf)]}
        cursor += len(buf)
    raw = json.dumps(hdr, separators=(",", ":")).encode("utf-8")
    pad = (8 - (len(raw) % 8)) % 8
    raw += b" " * pad
    with path.open("wb") as f:
        f.write(struct.pack("<Q", len(raw)))
        f.write(raw)
        for _, _, _, buf in entries:
            f.write(buf)
    return cursor


def _make_hint8_bank(
    rng: np.random.Generator, E: int, N: int, K: int, rf: bool = False, b: int = 256
) -> Tuple[bytes, bytes, List[int]]:
    codes = rng.integers(-127, 128, size=(E, N, K), dtype=np.int8)
    sc_shape = [E, N] if rf else [E, N, K // b]
    scales = rng.uniform(0.01, 2.0, size=sc_shape).astype(np.float32)
    return codes.tobytes(), scales.tobytes(), sc_shape


def _make_hint4_bank(
    rng: np.random.Generator, fmt: str, E: int, N: int, K: int
) -> Dict[str, Tuple[str, List[int], bytes]]:
    codes = rng.integers(0, 256, size=(E, N, K // 2), dtype=np.uint8)
    scales = rng.uniform(0.01, 2.0, size=(E, N, K // 256)).astype(np.float32)
    out: Dict[str, Tuple[str, List[int], bytes]] = {
        "codes": ("U8", [E, N, K // 2], codes.tobytes()),
        "scales": ("F32", [E, N, K // 256], scales.tobytes()),
    }
    if fmt == "hint4l-g32":
        ms = rng.integers(0, 1 << 32, size=(E, N, K // 256), dtype=np.uint32)
        out["mscales"] = ("U32", [E, N, K // 256], ms.tobytes())
    elif fmt == "hint4l-g16":
        ms = rng.integers(0, 1 << 31, size=(E, N, K // 256), dtype=np.uint64)
        out["mscales"] = ("U64", [E, N, K // 256], ms.tobytes())
    elif fmt == "hint4l-g8":
        ms = rng.integers(0, 1 << 31, size=(E, N, K // 128), dtype=np.uint64)
        out["mscales"] = ("U64", [E, N, K // 128], ms.tobytes())
    elif fmt == "hint4l-g16b":
        ms = rng.integers(0, 1 << 31, size=(E, N, K // 256), dtype=np.uint64)
        mb = rng.integers(0, 1 << 32, size=(E, N, K // 256), dtype=np.uint32)
        out["mscales"] = ("U64", [E, N, K // 256], ms.tobytes())
        out["mbiases"] = ("U32", [E, N, K // 256], mb.tobytes())
    elif fmt in ("hint4l-g16-m8", "hint4l-m8"):
        ms = rng.integers(0, 256, size=(E, N, K // 16), dtype=np.uint8)
        out["mscales"] = ("U8", [E, N, K // 16], ms.tobytes())
    else:
        raise ValueError(f"unknown fmt {fmt}")
    return out


def _make_resident_tensors(rng: np.random.Generator, layers: Sequence[int]) -> List[Tuple[str, str, List[int], bytes]]:
    out: List[Tuple[str, str, List[int], bytes]] = [
        ("model.embed_tokens.weight", "BF16", [64, 256], rng.integers(0, 65536, size=(64, 256), dtype=np.uint16).tobytes()),
        ("model.norm.weight", "BF16", [256], rng.integers(0, 65536, size=(256,), dtype=np.uint16).tobytes()),
        ("lm_head.weight", "I8", [64, 256], rng.integers(-127, 128, size=(64, 256), dtype=np.int8).tobytes()),
        ("lm_head.scales", "F32", [64], rng.uniform(0.01, 1.0, size=(64,)).astype(np.float32).tobytes()),
    ]
    for L in layers:
        out.extend([
            (f"model.layers.{L}.input_layernorm.weight", "BF16", [256], rng.integers(0, 65536, size=(256,), dtype=np.uint16).tobytes()),
            (f"model.layers.{L}.self_attn.q_proj.weight", "I8", [32, 256], rng.integers(-127, 128, size=(32, 256), dtype=np.int8).tobytes()),
            (f"model.layers.{L}.self_attn.q_proj.scales", "F32", [32], rng.uniform(0.01, 1.0, size=(32,)).astype(np.float32).tobytes()),
            (f"model.layers.{L}.mlp.gate.weight", "BF16", [4, 256], rng.integers(0, 65536, size=(4, 256), dtype=np.uint16).tobytes()),
            (f"model.layers.{L}.mlp.shared_expert.gate_proj.weight", "I8", [32, 256], rng.integers(-127, 128, size=(32, 256), dtype=np.int8).tobytes()),
            (f"model.layers.{L}.mlp.shared_expert.gate_proj.scales", "F32", [32], rng.uniform(0.01, 1.0, size=(32,)).astype(np.float32).tobytes()),
        ])
    return out


def _finalize_v1_pack(
    dst: Path,
    shards: Dict[str, List[Tuple[str, str, List[int], bytes]]],
    cfg: Dict[str, Any],
) -> None:
    dst.mkdir(parents=True, exist_ok=True)
    wm: Dict[str, str] = {}
    total = 0
    for fname, entries in shards.items():
        total += _write_v1_safetensors(dst / fname, entries)
        for name, _, _, _ in entries:
            wm[name] = fname
    (dst / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": total}, "weight_map": wm}, indent=2) + "\n"
    )
    (dst / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")
    (dst / "tokenizer.json").write_text(json.dumps({"version": "1.0", "vocab": ["a", "b"]}) + "\n")


def _tree_sha256(root: Path) -> Dict[str, str]:
    out: Dict[str, str] = {}
    for p in sorted(root.rglob("*")):
        if p.is_file():
            out[str(p.relative_to(root))] = hashlib.sha256(p.read_bytes()).hexdigest()
    return out


# ── tests across the entire HINT family ──


def test_hint8_split_gate_up_down_roundtrip() -> None:
    """Pure HINT8 (`I8-H256-B256F`) split gate_proj/up_proj/down_proj (DeepSeek/Mixtral style)."""
    rng = np.random.default_rng(101)
    with tempfile.TemporaryDirectory(prefix="hint8_v2_split_") as td:
        root = Path(td)
        v1, v2 = root / "v1", root / "v2"
        E, H, I = 4, 512, 256
        entries = _make_resident_tensors(rng, [0, 1])
        for L in (0, 1):
            for proj, N, K in (("gate_proj", I, H), ("up_proj", I, H), ("down_proj", H, I)):
                c, s, s_sh = _make_hint8_bank(rng, E, N, K, rf=False, b=256)
                entries.append((f"model.layers.{L}.mlp.switch_mlp.{proj}.weight", "I8", [E, N, K], c))
                entries.append((f"model.layers.{L}.mlp.switch_mlp.{proj}.scales", "F32", s_sh, s))
        cfg = {"model_type": "deepseek_v4", "hint8_quant": {"format": "hint8", "hadamard": 256, "block_size": 256}}
        _finalize_v1_pack(v1, {"model-00001-of-00001.safetensors": entries}, cfg)

        rep = repacker.repack_v1_to_v2(v1, v2, verify=True, verbose=False)
        assert rep["routed_layers"] == 2
        assert (v2 / "model-globals.safetensors").exists()
        assert (v2 / "model-trunk.safetensors").exists()
        assert (v2 / "model-layer-00.safetensors").exists()
        assert (v2 / "model-layer-01.safetensors").exists()
        assert (v2 / "tokenizer.json").exists()

        fails = check_v2(v2, src_v1_dir=v1, verbose=False)
        assert not fails, fails

        # Check exact canonical projection order and 16 KiB expert alignment.
        pk = SafetensorsPack(v2)
        hdr0, ds0, _ = pk.shard_headers["model-layer-00.safetensors"]
        assert ds0 % 16384 == 0
        lay0 = parse_shard_schemas(hdr0["__metadata__"]["packed_record_schema"])[0]
        assert [s.projection for s in lay0.segments] == ["gate_proj", "up_proj", "down_proj"]
        assert [s.format for s in lay0.segments] == ["I8-H256-B256F", "I8-H256-B256F", "I8-H256-RF"]
        assert lay0.record_bytes % 16384 == 0
        _, off0, _ = pk.file_offset(lay0.tensor)
        for e in range(E):
            assert (off0 + e * lay0.record_bytes) % 16384 == 0


def test_hint8_rf_roundtrip() -> None:
    """Pure HINT8-RF (`I8-H256-RF` + `I8-H64-RF` via `hadamard_by_suffix`)."""
    rng = np.random.default_rng(102)
    with tempfile.TemporaryDirectory(prefix="hint8_rf_v2_") as td:
        root = Path(td)
        v1, v2 = root / "v1", root / "v2"
        E = 3
        entries = _make_resident_tensors(rng, [0])
        for proj, N, K in (("gate_up_proj", 64, 512), ("down_proj", 64, 192)):
            c, s, s_sh = _make_hint8_bank(rng, E, N, K, rf=True)
            entries.append((f"model.layers.0.mlp.experts.{proj}.weight", "I8", [E, N, K], c))
            entries.append((f"model.layers.0.mlp.experts.{proj}.scales", "F32", s_sh, s))
        cfg = {
            "model_type": "inkling2",
            "hint8_quant": {
                "format": "hint8-rf",
                "hadamard": 256,
                "hadamard_by_suffix": {"mlp.experts.down_proj": 64},
            },
        }
        _finalize_v1_pack(v1, {"model-00001-of-00001.safetensors": entries}, cfg)

        repacker.repack_v1_to_v2(v1, v2, verify=True, verbose=False)
        fails = check_v2(v2, src_v1_dir=v1, verbose=False)
        assert not fails, fails

        pk = SafetensorsPack(v2)
        hdr0, _, _ = pk.shard_headers["model-layer-00.safetensors"]
        lay0 = parse_shard_schemas(hdr0["__metadata__"]["packed_record_schema"])[0]
        assert [(s.projection, s.hint_format, s.format) for s in lay0.segments] == [
            ("gate_up_proj", "hint8-rf", "I8-H256-RF"),
            ("down_proj", "hint8-rf", "I8-H64-RF"),
        ]
        assert [list(sc.shape) for sc in lay0.scales] == [[E, 64], [E, 64]]


def test_all_hint4_variants_roundtrip() -> None:
    """HINT4M (`g32`), HINT4L (`g16`), HINT4-G8 (`g8`), HINT4-G16B (`g16b` w/ `.mbiases`), and HINT4XL (`g16-m8`)."""
    rng = np.random.default_rng(103)
    variants = [
        ("hint4l-g32", "L4G32-H256-B256F", ["codes", "mscales"]),
        ("hint4l-g16", "L4G16-H256-B256F", ["codes", "mscales"]),
        ("hint4l-g8", "L4G8-H256-B256F", ["codes", "mscales"]),
        ("hint4l-g16b", "L4G16B-H256-B256F", ["codes", "mscales", "mbiases"]),
        ("hint4l-g16-m8", "L4G16M8-H256-B256F", ["codes", "mscales"]),
    ]
    for fmt, want_canon, want_comps in variants:
        with tempfile.TemporaryDirectory(prefix=f"v2_{fmt}_") as td:
            root = Path(td)
            v1, v2 = root / "v1", root / "v2"
            E, N, K = 4, 32, 512
            entries = _make_resident_tensors(rng, [0])
            # Fused gate_up_proj + down_proj (Qwen4 style).
            for proj, n_rows, k_cols in (("gate_up_proj", 2 * N, K), ("down_proj", K // 2, 256)):
                parts = _make_hint4_bank(rng, fmt, E, n_rows, k_cols)
                base = f"model.layers.0.mlp.experts.{proj}"
                dt, sh, buf = parts["codes"]
                entries.append((f"{base}.weight", dt, sh, buf))
                dt, sh, buf = parts["mscales"]
                entries.append((f"{base}.mscales", dt, sh, buf))
                if "mbiases" in parts:
                    dt, sh, buf = parts["mbiases"]
                    entries.append((f"{base}.mbiases", dt, sh, buf))
                dt, sh, buf = parts["scales"]
                entries.append((f"{base}.scales", dt, sh, buf))
            cfg = {
                "model_type": "qwen4_moe",
                "hint4l_quant": {
                    "trunk_format": "hint8",
                    "expert_format": fmt,
                    "hadamard": 256,
                    "block_size": 256,
                },
            }
            _finalize_v1_pack(v1, {"model-00001-of-00001.safetensors": entries}, cfg)

            repacker.repack_v1_to_v2(v1, v2, verify=True, verbose=False)
            fails = check_v2(v2, src_v1_dir=v1, verbose=False)
            assert not fails, f"{fmt}: {fails}"

            pk = SafetensorsPack(v2)
            hdr0, _, _ = pk.shard_headers["model-layer-00.safetensors"]
            lay0 = parse_shard_schemas(hdr0["__metadata__"]["packed_record_schema"])[0]
            gate_up_segs = [s for s in lay0.segments if s.projection == "gate_up_proj"]
            assert [s.component for s in gate_up_segs] == want_comps
            assert all(s.format == want_canon for s in gate_up_segs)
            assert all(s.offset % 64 == 0 for s in lay0.segments)
            # Verify single-expert unpacking matches v1 expert by expert.
            src_pk = SafetensorsPack(v1)
            packed_raw = pk.raw(lay0.tensor)
            for e in range(E):
                rec_bytes = packed_raw[e * lay0.record_bytes : (e + 1) * lay0.record_bytes]
                unp_e = spec.unpack_expert_bank_v2(rec_bytes, lay0, expert_idx=e, check_zero_pad=True)
                ref_c = src_pk.array("model.layers.0.mlp.experts.gate_up_proj.weight")[e]
                assert np.array_equal(unp_e[("gate_up_proj", "codes")], ref_c)
                ref_m = src_pk.array("model.layers.0.mlp.experts.gate_up_proj.mscales")[e]
                assert np.array_equal(unp_e[("gate_up_proj", "mscales")], ref_m)


def test_mixed_layers_trunk_per_layer_mtp_and_quantization_config() -> None:
    """Mixed-layer pack (L0 HINT8, L1 HINT4M, L2 HINT4L, L3 HINT4XL) + MTP + `--trunk-per-layer` + `quantization_config`."""
    rng = np.random.default_rng(104)
    with tempfile.TemporaryDirectory(prefix="v2_mixed_") as td:
        root = Path(td)
        v1, v2 = root / "v1", root / "v2"
        E = 4
        entries = _make_resident_tensors(rng, [0, 1, 2, 3])
        # Layer 0: HINT8 (`.codes` bank naming from quantization_config).
        for proj, N, K in (("gate_proj", 32, 512), ("up_proj", 32, 512), ("down_proj", 64, 512)):
            c, s, s_sh = _make_hint8_bank(rng, E, N, K, rf=False, b=256)
            entries.append((f"model.layers.0.mlp.switch_mlp.{proj}.codes", "I8", [E, N, K], c))
            entries.append((f"model.layers.0.mlp.switch_mlp.{proj}.scales", "F32", s_sh, s))
        # Layers 1, 2, 3: HINT4M, HINT4L, HINT4XL.
        for L, fmt in ((1, "hint4l-g32"), (2, "hint4l-g16"), (3, "hint4l-g16-m8")):
            for proj, N, K in (("gate_proj", 32, 512), ("up_proj", 32, 512), ("down_proj", 64, 512)):
                parts = _make_hint4_bank(rng, fmt, E, N, K)
                base = f"model.layers.{L}.mlp.switch_mlp.{proj}"
                entries.append((f"{base}.codes", *parts["codes"]))
                entries.append((f"{base}.mscales", *parts["mscales"]))
                entries.append((f"{base}.scales", *parts["scales"]))
        # MTP layer 0 routed experts (must land in model-mtp-layer-00.safetensors, not collide with layer 0).
        c_mtp, s_mtp, s_mtp_sh = _make_hint8_bank(rng, E, 32, 512, rf=False, b=256)
        entries.append(("mtp.layers.0.mlp.experts.gate_up_proj.weight", "I8", [E, 32, 512], c_mtp))
        entries.append(("mtp.layers.0.mlp.experts.gate_up_proj.scales", "F32", s_mtp_sh, s_mtp))

        cfg = {
            "model_type": "qwen4_moe",
            "quantization_config": {
                "quant_method": "hint",
                "version": 1,
                "rotation": "splitmix64-fwht",
                "lut": spec.LUT_ID,
            },
        }
        _finalize_v1_pack(v1, {"model-00001-of-00001.safetensors": entries}, cfg)

        repacker.repack_v1_to_v2(v1, v2, trunk_per_layer=True, verify=True, verbose=False)
        fails = check_v2(v2, src_v1_dir=v1, verbose=False)
        assert not fails, fails

        for L in range(4):
            assert (v2 / f"model-trunk-0{L}.safetensors").exists()
            assert (v2 / f"model-layer-0{L}.safetensors").exists()
        assert (v2 / "model-mtp-layer-00.safetensors").exists()
        out_cfg = json.loads((v2 / "config.json").read_text())
        qc = out_cfg["quantization_config"]
        assert qc["version"] == 2
        assert qc["streaming"]["packed_record_schema"]["uniform"] is False
        assert len(qc["streaming"]["packed_record_schema"]["layouts"]) == 5  # 4 main layers + 1 MTP


def test_rate_grouped_mixed_layer_and_2d_per_expert() -> None:
    """Rate-grouped layer (`.g0` HINT8 + `.g1` HINT4XL) and 2-D per-expert banks stacked into `packed_experts`."""
    rng = np.random.default_rng(105)
    with tempfile.TemporaryDirectory(prefix="v2_rategroup_2d_") as td:
        root = Path(td)
        v1, v2 = root / "v1", root / "v2"
        entries = _make_resident_tensors(rng, [0, 1])

        # Layer 0: rate groups g0 (2 experts HINT8) + g1 (3 experts HINT4XL).
        c0, s0, s0_sh = _make_hint8_bank(rng, 2, 32, 512)
        entries.append(("model.layers.0.mlp.switch_mlp.gate_up_proj.g0.weight", "I8", [2, 32, 512], c0))
        entries.append(("model.layers.0.mlp.switch_mlp.gate_up_proj.g0.scales", "F32", s0_sh, s0))
        p1 = _make_hint4_bank(rng, "hint4l-g16-m8", 3, 32, 512)
        entries.append(("model.layers.0.mlp.switch_mlp.gate_up_proj.g1.weight", *p1["codes"]))
        entries.append(("model.layers.0.mlp.switch_mlp.gate_up_proj.g1.mscales", *p1["mscales"]))
        entries.append(("model.layers.0.mlp.switch_mlp.gate_up_proj.g1.scales", *p1["scales"]))

        # Layer 1: 2-D per-expert banks (Mixtral style `block_sparse_moe.experts.{e}.{w1,w2,w3}.weight`).
        for e in range(3):
            for proj, N, K in (("w1", 32, 512), ("w3", 32, 512), ("w2", 64, 512)):
                codes = rng.integers(-127, 128, size=(N, K), dtype=np.int8)
                # 2-D block-major scales [K/256, N].
                scales = rng.uniform(0.01, 2.0, size=(K // 256, N)).astype(np.float32)
                entries.append((f"model.layers.1.block_sparse_moe.experts.{e}.{proj}.weight", "I8", [N, K], codes.tobytes()))
                entries.append((f"model.layers.1.block_sparse_moe.experts.{e}.{proj}.scales", "F32", [K // 256, N], scales.tobytes()))

        cfg = {"model_type": "mixtral", "hint4l_quant": {"trunk_format": "hint8", "expert_format": "hint4l-g16-m8", "hadamard": 256, "block_size": 256}}
        _finalize_v1_pack(v1, {"model-00001-of-00001.safetensors": entries}, cfg)

        repacker.repack_v1_to_v2(v1, v2, verify=True, verbose=False)
        fails = check_v2(v2, src_v1_dir=v1, verbose=False)
        assert not fails, fails

        pk = SafetensorsPack(v2)
        hdr0, _, _ = pk.shard_headers["model-layer-00.safetensors"]
        lays0 = parse_shard_schemas(hdr0["__metadata__"]["packed_record_schema"])
        assert len(lays0) == 2
        assert [(l.group, l.num_experts) for l in lays0] == [(0, 2), (1, 3)]


def test_record_align_4096_and_determinism() -> None:
    """Configurable `--record-align 4096` (Linux O_DIRECT) and deterministic byte-identical SHA-256 across runs."""
    rng = np.random.default_rng(106)
    with tempfile.TemporaryDirectory(prefix="v2_det_") as td:
        root = Path(td)
        v1, v2_a, v2_b = root / "v1", root / "v2_a", root / "v2_b"
        entries = _make_resident_tensors(rng, [0])
        c, s, s_sh = _make_hint8_bank(rng, 4, 16, 512)  # 8192 B per expert -> fits in 2 x 4096 B!
        entries.append(("model.layers.0.mlp.switch_mlp.gate_proj.weight", "I8", [4, 16, 512], c))
        entries.append(("model.layers.0.mlp.switch_mlp.gate_proj.scales", "F32", s_sh, s))
        cfg = {"model_type": "toy", "hint8_quant": {"format": "hint8", "hadamard": 256, "block_size": 256}}
        _finalize_v1_pack(v1, {"model-00001-of-00001.safetensors": entries}, cfg)

        repacker.repack_v1_to_v2(v1, v2_a, record_align=4096, verify=True, verbose=False)
        repacker.repack_v1_to_v2(v1, v2_b, record_align=4096, verify=True, verbose=False)
        assert _tree_sha256(v2_a) == _tree_sha256(v2_b), "v2 repack is not deterministic!"

        pk = SafetensorsPack(v2_a)
        hdr0, ds0, _ = pk.shard_headers["model-layer-00.safetensors"]
        assert ds0 % 16384 == 0
        lay0 = parse_shard_schemas(hdr0["__metadata__"]["packed_record_schema"])[0]
        assert lay0.record_align == 4096
        assert lay0.record_bytes == 8192  # exact 2 x 4096 (smaller than 16384!)


def _build_valid_v2(root: Path, seed: int = 200) -> Tuple[Path, Path]:
    rng = np.random.default_rng(seed)
    v1, v2 = root / "v1", root / "v2"
    entries = _make_resident_tensors(rng, [0])
    # Use a size that forces non-empty tail padding and a __pad__. tensor before .scales!
    # E=3, N=20, K=512 -> 10,240 B logical -> padded to 16,384 B; 3 * 16,384 = 49,152 (16 KiB aligned);
    # scales: [3, 20, 2] * 4 = 480 B -> next scales tensor needs a __pad__.!
    for proj in ("gate_proj", "up_proj", "down_proj"):
        c, s, s_sh = _make_hint8_bank(rng, 3, 20, 512)
        entries.append((f"model.layers.0.mlp.switch_mlp.{proj}.weight", "I8", [3, 20, 512], c))
        entries.append((f"model.layers.0.mlp.switch_mlp.{proj}.scales", "F32", s_sh, s))
    cfg = {"model_type": "toy", "hint8_quant": {"format": "hint8", "hadamard": 256, "block_size": 256}}
    _finalize_v1_pack(v1, {"model-00001-of-00001.safetensors": entries}, cfg)
    repacker.repack_v1_to_v2(v1, v2, verify=True, verbose=False)
    return v1, v2


def _rewrite_shard_header(path: Path, mutate_fn, pad_to: int = 16384) -> None:
    raw = path.read_bytes()
    hdr_len = struct.unpack("<Q", raw[:8])[0]
    hdr = json.loads(raw[8 : 8 + hdr_len].decode("utf-8"))
    data = raw[8 + hdr_len :]
    mutate_fn(hdr)
    new_hdr = json.dumps(hdr, separators=(",", ":")).encode("utf-8")
    pad = (pad_to - ((8 + len(new_hdr)) % pad_to)) % pad_to
    new_hdr += b" " * pad
    path.write_bytes(struct.pack("<Q", len(new_hdr)) + new_hdr + data)


def test_v2_refusals() -> None:
    """Every required refusal catches its defect by name."""
    # 1. Wrong version (version=1 and version=3).
    for bad_ver in (1, 3, None):
        with tempfile.TemporaryDirectory(prefix="v2_ref_ver_") as td:
            _, v2 = _build_valid_v2(Path(td))
            cfg = json.loads((v2 / "config.json").read_text())
            if bad_ver is None:
                cfg["hint8_quant"].pop("version", None)
            else:
                cfg["hint8_quant"]["version"] = bad_ver
            (v2 / "config.json").write_text(json.dumps(cfg))
            fails = check_v2(v2, verbose=False)
            assert any("version" in f for f in fails), f"bad_ver={bad_ver}: {fails}"

    # 2. Unaligned shard data_start / expert offset.
    with tempfile.TemporaryDirectory(prefix="v2_ref_align_") as td:
        _, v2 = _build_valid_v2(Path(td))
        # Rewrite header aligned only to 8 bytes instead of 16384!
        _rewrite_shard_header(v2 / "model-layer-00.safetensors", lambda h: None, pad_to=8)
        fails = check_v2(v2, verbose=False)
        assert any("data_start" in f or "aligned" in f for f in fails), fails

    # 3. Missing packed_record_schema.
    with tempfile.TemporaryDirectory(prefix="v2_ref_schema_") as td:
        _, v2 = _build_valid_v2(Path(td))
        _rewrite_shard_header(v2 / "model-layer-00.safetensors", lambda h: h["__metadata__"].pop("packed_record_schema"))
        fails = check_v2(v2, verbose=False)
        assert any("packed_record_schema" in f for f in fails), fails

    # 4. Corrupted __pad__. bytes (flip 1 byte to 0x01).
    with tempfile.TemporaryDirectory(prefix="v2_ref_pad_") as td:
        _, v2 = _build_valid_v2(Path(td))
        pk = SafetensorsPack(v2)
        pad_keys = [k for k in pk.meta if spec.is_pad_key(k)]
        assert pad_keys, "expected at least one __pad__. tensor in routed shard"
        fname, off, nbytes = pk.file_offset(pad_keys[0])
        assert nbytes > 0
        raw = bytearray((v2 / fname).read_bytes())
        raw[off] = 0x01
        (v2 / fname).write_bytes(bytes(raw))
        fails = check_v2(v2, verbose=False)
        assert any("corrupted pad" in f for f in fails), fails

    # 5. Corrupted intra-record tail padding bytes (flip last byte of expert 0 to 0xFF).
    with tempfile.TemporaryDirectory(prefix="v2_ref_tail_") as td:
        _, v2 = _build_valid_v2(Path(td))
        pk = SafetensorsPack(v2)
        hdr0, _, _ = pk.shard_headers["model-layer-00.safetensors"]
        lay0 = parse_shard_schemas(hdr0["__metadata__"]["packed_record_schema"])[0]
        assert lay0.record_bytes > lay0.logical_bytes
        fname, off, _ = pk.file_offset(lay0.tensor)
        raw = bytearray((v2 / fname).read_bytes())
        raw[off + lay0.record_bytes - 1] = 0xFF
        (v2 / fname).write_bytes(bytes(raw))
        fails = check_v2(v2, verbose=False)
        assert any("tail padding" in f for f in fails), fails

    # 6. Mixed v1/v2 shards:
    #    (a) stamp resident shard as hint_version="1"
    #    (b) strip __metadata__ from routed shard model-layer-00.safetensors
    #    (c) place a v1 routed expert tensor inside an unstamped shard
    with tempfile.TemporaryDirectory(prefix="v2_ref_mixed_") as td:
        _, v2 = _build_valid_v2(Path(td))
        _rewrite_shard_header(v2 / "model-trunk.safetensors", lambda h: h["__metadata__"].__setitem__("hint_version", "1"))
        fails = check_v2(v2, verbose=False)
        assert any("mixed v1/v2" in f for f in fails), fails

    with tempfile.TemporaryDirectory(prefix="v2_ref_mixed_routed_") as td:
        _, v2 = _build_valid_v2(Path(td))
        _rewrite_shard_header(v2 / "model-layer-00.safetensors", lambda h: h.pop("__metadata__", None))
        fails = check_v2(v2, verbose=False)
        assert any("mixed v1/v2" in f for f in fails), fails

    with tempfile.TemporaryDirectory(prefix="v2_ref_mixed_unstamped_routed_") as td:
        _, v2 = _build_valid_v2(Path(td))
        rng = np.random.default_rng(777)
        c, s, s_sh = _make_hint8_bank(rng, 2, 16, 256, rf=True)
        bad_shard = "model-00099-of-00099.safetensors"
        added_bytes = _write_v1_safetensors(
            v2 / bad_shard,
            [
                ("model.layers.9.mlp.switch_mlp.gate_proj.weight", "I8", [2, 16, 256], c),
                ("model.layers.9.mlp.switch_mlp.gate_proj.scales", "F32", s_sh, s),
            ],
        )
        idx = json.loads((v2 / "model.safetensors.index.json").read_text())
        idx["weight_map"]["model.layers.9.mlp.switch_mlp.gate_proj.weight"] = bad_shard
        idx["weight_map"]["model.layers.9.mlp.switch_mlp.gate_proj.scales"] = bad_shard
        idx["metadata"]["total_size"] += added_bytes
        (v2 / "model.safetensors.index.json").write_text(json.dumps(idx))
        fails = check_v2(v2, verbose=False)
        assert any("mixed v1/v2" in f for f in fails), fails

    # 7. __pad__. erroneously counted in metadata.total_size.
    with tempfile.TemporaryDirectory(prefix="v2_ref_total_") as td:
        _, v2 = _build_valid_v2(Path(td))
        idx = json.loads((v2 / "model.safetensors.index.json").read_text())
        idx["metadata"]["total_size"] += 16
        (v2 / "model.safetensors.index.json").write_text(json.dumps(idx))
        fails = check_v2(v2, verbose=False)
        assert any("total_size" in f for f in fails), fails

    # 8. Invalid record_align refused everywhere.
    for bad_align in (0, 2048, 6000, -4096):
        try:
            spec.validate_record_align(bad_align)
            raise AssertionError(f"accepted bad record_align {bad_align}")
        except spec.SpecError:
            pass
        try:
            qh.convert_settings(
                qh.build_parser().parse_args(
                    ["--src", "/tmp/a", "--dst", "/tmp/b", "--no-hessians", "--format-version", "2", "--record-align", str(bad_align)]
                )
            )
            raise AssertionError(f"quantize_hint4l accepted bad record_align {bad_align}")
        except ValueError:
            pass

    # 9. Repack CLI `--check` returns 0 on valid pack, 1 on broken pack.
    with tempfile.TemporaryDirectory(prefix="v2_cli_") as td:
        v1, v2 = _build_valid_v2(Path(td))
        assert repacker.main(["--check", "--in", str(v1), "--out", str(v2), "--quiet"]) == 0
        assert repacker.main(["--check", "--in", str(v2), "--quiet"]) == 0
        cfg = json.loads((v2 / "config.json").read_text())
        cfg["hint8_quant"]["version"] = 1
        (v2 / "config.json").write_text(json.dumps(cfg))
        assert repacker.main(["--check", "--in", str(v2), "--quiet"]) == 1


def test_quantize_cli_and_quant_block_v2() -> None:
    """`quantize_hint4l.py` `--format-version {1,2}` and `hint_spec.quant_block(..., version=1|2)`."""
    ap = qh.build_parser()
    # Default format-version 1 must NOT add extra keys to convert_settings (preserves standard_recipe_test.py).
    st1 = qh.convert_settings(ap.parse_args(["--src", "/tmp/s", "--dst", "/tmp/d", "--no-hessians"]))
    assert "format_version" not in st1 and "record_align" not in st1

    st2 = qh.convert_settings(
        ap.parse_args(["--src", "/tmp/s", "--dst", "/tmp/d", "--no-hessians", "--format-version", "2", "--record-align", "4096", "--trunk-per-layer"])
    )
    assert st2["format_version"] == 2
    assert st2["record_align"] == 4096
    assert st2["trunk_per_layer"] is True

    recipe = spec.Recipe("test:arm", "org/model", "rev", "arm", spec.LUT_ID, [], [])
    qb1 = spec.quant_block(recipe, "abc", 2, [0.9, 1.0, 1.1], True)
    assert qb1["version"] == 1 and "streaming" not in qb1
    qb2 = spec.quant_block(recipe, "abc", 2, [0.9, 1.0, 1.1], True, version=2)
    assert qb2["version"] == 2
    assert qb2["streaming"]["format"] == spec.STREAMING_FORMAT_V2
    assert qb2["streaming"]["page_bytes"] == 16384
    assert qb2["streaming"]["record_align"] == 16384
    assert qb2["streaming"]["scales_separate"] is True
    assert qb2["streaming"]["pad_prefix"] == "__pad__."


def test_quantize_hint4l_direct_v2_emission() -> None:
    """End-to-end `quantize_hint4l.py --format-version 2 --no-hessians --verify` on oracle_checkpoint (when MLX Metal is present)."""
    if not qh.is_gpu_available():
        return
    rng = np.random.default_rng(2026)
    with tempfile.TemporaryDirectory(prefix="v2_direct_quant_") as td:
        root = Path(td)
        src = root / "src_bf16"
        dst_v1 = root / "pack_v1"
        dst_v2 = root / "pack_v2"
        src.mkdir()
        qh.oracle_checkpoint(src, rng)
        # Tiny 100 KB synthetic checkpoint: bypass box-sized 16 GiB admit margin on developer laptops.
        orig_admit = qh.admit
        qh.admit = lambda *_a, **_kw: None
        try:
            rc1 = qh.main([
                "--src", str(src), "--dst", str(dst_v1),
                "--trunk-format", "hint8", "--expert-format", "hint4l-g16",
                "--no-hessians", "--fast", "--verify", "--format-version", "1",
            ])
            rc2 = qh.main([
                "--src", str(src), "--dst", str(dst_v2),
                "--trunk-format", "hint8", "--expert-format", "hint4l-g16",
                "--no-hessians", "--fast", "--verify", "--format-version", "2",
            ])
        finally:
            qh.admit = orig_admit
        assert rc1 == 0 and rc2 == 0
        # Direct v2 output must be bit-identical to v1 output on every tensor & expert!
        fails = check_v2(dst_v2, src_v1_dir=dst_v1, verbose=False)
        assert not fails, fails
        cfg2 = json.loads((dst_v2 / "config.json").read_text())
        assert cfg2["hint4l_quant"]["version"] == 2
        assert cfg2["hint4l_quant"]["streaming"]["format"] == spec.STREAMING_FORMAT_V2


def test_experts_only_repack_preserves_non_expert_shards_hardlink() -> None:
    """Experts-only repack rule (#122): pure non-expert shards are hard-linked untouched (`st_ino` equal) & byte-identical."""
    rng = np.random.default_rng(107)
    with tempfile.TemporaryDirectory(prefix="v2_experts_only_") as td:
        root = Path(td)
        v1, v2 = root / "v1", root / "v2"
        E, N, K = 3, 16, 512

        # Shard 1: pure non-expert shard (embed + vision + layer 0 trunk, NO routed experts, NO __metadata__).
        pure_shard_1 = "model-00001-of-00003.safetensors"
        shard1_entries = [
            ("model.embed_tokens.weight", "BF16", [64, 256], rng.integers(0, 65536, size=(64, 256), dtype=np.uint16).tobytes()),
            ("model.visual.patch_embed.weight", "BF16", [16, 64], rng.integers(0, 65536, size=(16, 64), dtype=np.uint16).tobytes()),
            ("model.layers.0.input_layernorm.weight", "BF16", [256], rng.integers(0, 65536, size=(256,), dtype=np.uint16).tobytes()),
            ("model.layers.0.self_attn.q_proj.weight", "I8", [32, 256], rng.integers(-127, 128, size=(32, 256), dtype=np.int8).tobytes()),
            ("model.layers.0.self_attn.q_proj.scales", "F32", [32], rng.uniform(0.01, 1.0, size=(32,)).astype(np.float32).tobytes()),
        ]

        # Shard 2: dedicated pure non-expert shard named `model-globals.safetensors` (with v1 {"format":"pt"} metadata).
        pure_shard_2 = "model-globals.safetensors"
        shard2_entries = [
            ("model.engram.table.weight", "BF16", [32, 64], rng.integers(0, 65536, size=(32, 64), dtype=np.uint16).tobytes()),
            ("model.norm.weight", "BF16", [256], rng.integers(0, 65536, size=(256,), dtype=np.uint16).tobytes()),
        ]

        # Shard 3: mixed shard (lm_head global + layer 1 trunk + layer 0 routed experts).
        mixed_shard = "model-00002-of-00003.safetensors"
        c0, s0, s0_sh = _make_hint8_bank(rng, E, N, K)
        shard3_entries = [
            ("lm_head.weight", "I8", [64, 256], rng.integers(-127, 128, size=(64, 256), dtype=np.int8).tobytes()),
            ("lm_head.scales", "F32", [64], rng.uniform(0.01, 1.0, size=(64,)).astype(np.float32).tobytes()),
            ("model.layers.1.input_layernorm.weight", "BF16", [256], rng.integers(0, 65536, size=(256,), dtype=np.uint16).tobytes()),
            ("model.layers.0.mlp.switch_mlp.gate_up_proj.weight", "I8", [E, N, K], c0),
            ("model.layers.0.mlp.switch_mlp.gate_up_proj.scales", "F32", s0_sh, s0),
        ]

        # Shard 4: pure routed-expert shard (layer 1 HINT4L experts).
        routed_shard = "model-00003-of-00003.safetensors"
        p1 = _make_hint4_bank(rng, "hint4l-g16", E, N, K)
        shard4_entries = [
            ("model.layers.1.mlp.experts.gate_up_proj.weight", *p1["codes"]),
            ("model.layers.1.mlp.experts.gate_up_proj.mscales", *p1["mscales"]),
            ("model.layers.1.mlp.experts.gate_up_proj.scales", *p1["scales"]),
        ]

        v1.mkdir(parents=True, exist_ok=True)
        wm: Dict[str, str] = {}
        total = 0
        for fname, ents, meta in (
            (pure_shard_1, shard1_entries, None),
            (pure_shard_2, shard2_entries, {"format": "pt"}),
            (mixed_shard, shard3_entries, None),
            (routed_shard, shard4_entries, None),
        ):
            total += _write_v1_safetensors(v1 / fname, ents, metadata=meta)
            for name, _, _, _ in ents:
                wm[name] = fname
        (v1 / "model.safetensors.index.json").write_text(
            json.dumps({"metadata": {"total_size": total}, "weight_map": wm}, indent=2) + "\n"
        )
        cfg = {
            "model_type": "qwen4_moe",
            "hint4l_quant": {"trunk_format": "hint8", "expert_format": "hint4l-g16", "hadamard": 256, "block_size": 256},
        }
        (v1 / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")

        rep = repacker.repack_v1_to_v2(v1, v2, verify=True, verbose=False)
        assert sorted(rep["preserved_shards"]) == sorted([pure_shard_1, pure_shard_2])
        assert rep["routed_layers"] == 2

        # Both pure non-expert shards MUST be hard-linked (exact same inode!) and byte-identical!
        for fname in (pure_shard_1, pure_shard_2):
            src_p, dst_p = v1 / fname, v2 / fname
            assert dst_p.exists(), f"preserved shard {fname} missing"
            assert os.stat(src_p).st_ino == os.stat(dst_p).st_ino, f"{fname} was rewritten instead of hard-linked!"
            assert src_p.read_bytes() == dst_p.read_bytes(), f"{fname} bytes changed!"

        # Leftover globals from mixed shard avoided clobbering preserved `model-globals.safetensors`.
        assert (v2 / "model-globals-resident.safetensors").exists()
        assert (v2 / "model-trunk.safetensors").exists()
        assert (v2 / "model-layer-00.safetensors").exists()
        assert (v2 / "model-layer-01.safetensors").exists()
        assert not (v2 / mixed_shard).exists()
        assert not (v2 / routed_shard).exists()

        # Preserved shards have NO hint_version="2" stamp, and v2_check still passes bit-exact vs v1!
        pk = SafetensorsPack(v2)
        hdr1, _, _ = pk.shard_headers[pure_shard_1]
        assert "__metadata__" not in hdr1
        hdr2, _, _ = pk.shard_headers[pure_shard_2]
        assert hdr2.get("__metadata__") == {"format": "pt"}
        assert pk.weight_map["model.embed_tokens.weight"] == pure_shard_1
        assert pk.weight_map["model.engram.table.weight"] == pure_shard_2

        fails = check_v2(v2, src_v1_dir=v1, verbose=False)
        assert not fails, fails


def test_cross_language_python_to_zig_streaming_pack() -> None:
    """Cross-language conformance (#123): Python `repack_hint_v2.py` -> Zig `StreamingPack.open` + `expertSpan` SHA-256."""
    zig_bin = shutil.which("zig")
    repo_root = HERE.parent.parent.parent
    if zig_bin is None or not (repo_root / "src/pack/streaming_v2.zig").exists():
        return
    rng = np.random.default_rng(108)
    with tempfile.TemporaryDirectory(prefix="v2_py_to_zig_") as td:
        root = Path(td)
        v1, v2 = root / "v1", root / "v2"
        E, N, K = 3, 16, 512

        pure_shard = "model-00001-of-00002.safetensors"
        pure_entries = [
            ("model.embed_tokens.weight", "BF16", [32, 256], rng.integers(0, 65536, size=(32, 256), dtype=np.uint16).tobytes()),
            ("model.norm.weight", "BF16", [256], rng.integers(0, 65536, size=(256,), dtype=np.uint16).tobytes()),
        ]
        routed_shard = "model-00002-of-00002.safetensors"
        routed_entries: List[Tuple[str, str, List[int], bytes]] = [
            ("model.layers.0.input_layernorm.weight", "BF16", [256], rng.integers(0, 65536, size=(256,), dtype=np.uint16).tobytes()),
        ]
        # L0: HINT8, L1: HINT8-RF, L2: HINT4M, L3: HINT4L, L4: HINT4-G16B, L5: HINT4XL
        c0, s0, s0_sh = _make_hint8_bank(rng, E, N, K, rf=False)
        routed_entries.append(("model.layers.0.mlp.switch_mlp.gate_up_proj.weight", "I8", [E, N, K], c0))
        routed_entries.append(("model.layers.0.mlp.switch_mlp.gate_up_proj.scales", "F32", s0_sh, s0))

        c1, s1, s1_sh = _make_hint8_bank(rng, E, N, 256, rf=True)
        routed_entries.append(("model.layers.1.mlp.switch_mlp.gate_up_proj.weight", "I8", [E, N, 256], c1))
        routed_entries.append(("model.layers.1.mlp.switch_mlp.gate_up_proj.scales", "F32", s1_sh, s1))

        for L, fmt in ((2, "hint4l-g32"), (3, "hint4l-g16"), (4, "hint4l-g16b"), (5, "hint4l-g16-m8")):
            parts = _make_hint4_bank(rng, fmt, E, N, K)
            base = f"model.layers.{L}.mlp.experts.gate_up_proj"
            routed_entries.append((f"{base}.weight", *parts["codes"]))
            routed_entries.append((f"{base}.mscales", *parts["mscales"]))
            if "mbiases" in parts:
                routed_entries.append((f"{base}.mbiases", *parts["mbiases"]))
            routed_entries.append((f"{base}.scales", *parts["scales"]))

        # L6: rate-grouped g0 (HINT8) + g1 (HINT4XL)
        cg0, sg0, sg0_sh = _make_hint8_bank(rng, 2, N, K)
        routed_entries.append(("model.layers.6.mlp.switch_mlp.gate_up_proj.g0.weight", "I8", [2, N, K], cg0))
        routed_entries.append(("model.layers.6.mlp.switch_mlp.gate_up_proj.g0.scales", "F32", sg0_sh, sg0))
        pg1 = _make_hint4_bank(rng, "hint4l-g16-m8", 3, N, K)
        routed_entries.append(("model.layers.6.mlp.switch_mlp.gate_up_proj.g1.weight", *pg1["codes"]))
        routed_entries.append(("model.layers.6.mlp.switch_mlp.gate_up_proj.g1.mscales", *pg1["mscales"]))
        routed_entries.append(("model.layers.6.mlp.switch_mlp.gate_up_proj.g1.scales", *pg1["scales"]))

        # MTP L0: HINT8
        cmtp, smtp, smtp_sh = _make_hint8_bank(rng, 2, N, K)
        routed_entries.append(("mtp.layers.0.mlp.experts.gate_up_proj.weight", "I8", [2, N, K], cmtp))
        routed_entries.append(("mtp.layers.0.mlp.experts.gate_up_proj.scales", "F32", smtp_sh, smtp))

        cfg = {"model_type": "qwen4_moe", "hint4l_quant": {"trunk_format": "hint8", "expert_format": "hint4l-g16-m8", "hadamard": 256, "block_size": 256}}
        _finalize_v1_pack(v1, {pure_shard: pure_entries, routed_shard: routed_entries}, cfg)

        rep = repacker.repack_v1_to_v2(v1, v2, verify=True, verbose=False)
        assert rep["preserved_shards"] == [pure_shard]
        assert os.stat(v1 / pure_shard).st_ino == os.stat(v2 / pure_shard).st_ino

        # Build exact expectation manifest for Zig to cross-verify file_offset + record_bytes + SHA-256!
        pk = SafetensorsPack(v2)
        experts_expect: List[Dict[str, Any]] = []
        layer_records = 0
        for fname in sorted(pk.shard_headers):
            hdr, _ds, _raw = pk.shard_headers[fname]
            meta = hdr.get("__metadata__")
            if not isinstance(meta, dict) or meta.get("hint_layout") != "packed_streaming":
                continue
            is_mtp = fname.startswith("model-mtp-layer-")
            for lay in parse_shard_schemas(meta["packed_record_schema"]):
                layer_records += 1
                _fn, off0, _nb = pk.file_offset(lay.tensor)
                raw_pe = pk.raw(lay.tensor)
                for e in range(lay.num_experts):
                    rec = raw_pe[e * lay.record_bytes : (e + 1) * lay.record_bytes]
                    experts_expect.append({
                        "layer": lay.layer,
                        "group": lay.group,
                        "is_mtp": is_mtp,
                        "expert": e,
                        "file_offset": off0 + e * lay.record_bytes,
                        "record_bytes": lay.record_bytes,
                        "sha256": hashlib.sha256(rec).hexdigest(),
                    })
        expect_path = root / "expect.json"
        expect_path.write_text(json.dumps({
            "preserved_shards": 1,
            "layer_records": layer_records,
            "total_size": rep["total_size"],
            "experts": experts_expect,
        }))

        env = dict(os.environ)
        env["TURBONAX_V2_CONFORMANCE_PACK"] = str(v2)
        env["TURBONAX_V2_CONFORMANCE_EXPECT"] = str(expect_path)
        proc = subprocess.run(
            [
                zig_bin, "test",
                "--dep", "streaming_v2",
                "-Mroot=tests/pack_v2_test.zig",
                "-Mstreaming_v2=src/pack/streaming_v2.zig",
                "-lc",
                "--test-filter", "cross-language conformance hook",
            ],
            cwd=str(repo_root),
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"Zig cross-language conformance failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"


ALL_TESTS = [
    test_hint8_split_gate_up_down_roundtrip,
    test_hint8_rf_roundtrip,
    test_all_hint4_variants_roundtrip,
    test_mixed_layers_trunk_per_layer_mtp_and_quantization_config,
    test_rate_grouped_mixed_layer_and_2d_per_expert,
    test_record_align_4096_and_determinism,
    test_experts_only_repack_preserves_non_expert_shards_hardlink,
    test_v2_refusals,
    test_quantize_cli_and_quant_block_v2,
    test_quantize_hint4l_direct_v2_emission,
    test_cross_language_python_to_zig_streaming_pack,
]


def main() -> int:
    for fn in ALL_TESTS:
        fn()
        print(f"PASS {fn.__name__}")
    print(f"ALL {len(ALL_TESTS)} HINT v2 PACKED STREAMING TESTS PASSED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
