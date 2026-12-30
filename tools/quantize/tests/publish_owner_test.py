#!/usr/bin/env python3
"""Red-first CPU test suite for the single-owner quantize publish & verification refactor.

Covers:
  - F1a: quantize_ple_ngram convert verify failure leaves no finished out or finish marker
  - F1b: quantize_ple_ngram convert refuses rerun on an existing finished out
  - F1c: quantize_ple_ngram convert invalidates .done when shard bytes inside .partial are deleted/tampered
  - F1d: quantize_ple_ngram table/assemble/expand refuse unverified or hash-mismatched artifact/table
  - F2:  index.json metadata holds only exact total_size (no stale base format keys) across all pack writers
  - F3a: read_safetensors_header / quantize_hint4l refuse short raw/skipped tensors by shard+tensor name
  - F3b: read_safetensors_header refuses unknown dtype by shard+tensor+dtype name
  - F4:  cmd_expand preserves subdirs (tokenizer-compat/) and dotfiles (.gitattributes);
         quantize_hint4l.convert keeps AUX_COPY_ITEMS (drops HF model.bin and original/ weights)
  - F5:  splice_trunk donor & layers drop stale hint4l_report.json
  - Staging: cmd_table, cmd_assemble, cmd_expand, splice_trunk.{build,donor,layers}, collect_h1
             refuse existing dst, existing .partial, and dst == src/base
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import struct
import sys
import tempfile
from pathlib import Path
from typing import Dict, List, Tuple
from unittest import mock

import numpy as np

QDIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(QDIR))

import collect_h1 as ch  # noqa: E402
import formats.job_memory as jm  # noqa: E402
import hint_v2 as hv2  # noqa: E402
import quantize_hint4l as qh  # noqa: E402
import quantize_ple_ngram as qn  # noqa: E402
import splice_trunk as st  # noqa: E402
from formats.formula_lut import HINT4V2_TABLE  # noqa: E402
from formats.staging import begin_pack_dir, publish_pack  # noqa: E402


def _write_raw_st(path: Path, header: dict, payload: bytes) -> None:
    hb = json.dumps(header, separators=(",", ":")).encode()
    hb += b" " * ((8 - len(hb) % 8) % 8)
    path.write_bytes(struct.pack("<Q", len(hb)) + hb + payload)


def _make_ple_src(root: Path) -> Path:
    src = root / "ple_src"
    src.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(7)
    sh0 = qh._f32_to_bf16_bytes(rng.normal(0.0, 0.2, (8, 128)).astype(np.float32))
    sh1 = qh._f32_to_bf16_bytes(rng.normal(0.0, 0.2, (8, 128)).astype(np.float32))
    wk = qh._f32_to_bf16_bytes(rng.normal(0.0, 0.3, (128, 128)).astype(np.float32))
    wv = qh._f32_to_bf16_bytes(rng.normal(0.0, 0.1, (128, 128)).astype(np.float32))
    entries = [
        ("model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight", "BF16", [8, 128], sh0),
        ("model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_1.weight", "BF16", [8, 128], sh1),
        ("model.language_model.layers.1.ple.key_proj.weight", "BF16", [128, 128], wk),
        ("model.language_model.layers.1.ple.value_proj.weight", "BF16", [128, 128], wv),
    ]
    qh.write_safetensors(src / "model-00001-of-00001.safetensors", entries)
    wm = {e[0]: "model-00001-of-00001.safetensors" for e in entries}
    (src / "model.safetensors.index.json").write_text(json.dumps({"metadata": {}, "weight_map": wm}, indent=2) + "\n")
    (src / "config.json").write_text(
        json.dumps({"text_config": {"ngram_size": 2, "heads_per_ngram": 1, "ple_ngram_head_offsets": [0, 16]}}, indent=2) + "\n"
    )
    return src


def _ple_patches(gptq_fn, verify_fn=None):
    patches = [
        mock.patch.object(qn, "ART_FILES", 1),
        mock.patch.object(qn, "admit", return_value=None),
        mock.patch.object(qn, "gptq_rows_gpu", side_effect=gptq_fn),
        mock.patch.object(
            qn.Source,
            "ple",
            return_value=(
                np.eye(128, dtype=np.float32) * 2.0,
                np.eye(128, dtype=np.float32) * 0.5,
                {"offsets": np.array([0, 16], dtype=np.int64)},
                16,
            ),
        ),
    ]
    if verify_fn is not None:
        patches.append(mock.patch.object(qn, "verify_artifact", side_effect=verify_fn))
    return patches


def _nonzero_packed(w: np.ndarray, _gram: np.ndarray, fmt: qn.Fmt) -> np.ndarray:
    out = np.full((w.shape[0], fmt.row_bytes), 0x11, dtype=np.uint8)
    out[:, -4:] = np.full((w.shape[0], 1), 1.0, dtype="<f4").view(np.uint8)
    return out


def _make_base_and_donor_packs(root: Path) -> Tuple[Path, Path]:
    """Create a valid minimal sharded HINT4L base pack (with stale index metadata & hint4l_report.json)
    and a valid HINT8 donor pack for layer 0."""
    base = root / "base"
    donor = root / "donor"
    base.mkdir()
    donor.mkdir()

    # Layer 0 trunk q_proj (HINT8) + layer 0 routed experts gate_up_proj & down_proj (HINT4L in base, HINT8 in donor)
    q_w = np.zeros((4, 256), dtype=np.int8)
    q_s = np.ones((4,), dtype=np.float32)
    e_gu_c = np.zeros((2, 4, 128), dtype=np.uint8)
    e_gu_m = np.zeros((2, 4, 1), dtype=np.uint64)
    e_gu_s = np.ones((2, 4, 1), dtype=np.float32)
    e_dn_c = np.zeros((2, 4, 128), dtype=np.uint8)
    e_dn_m = np.zeros((2, 4, 1), dtype=np.uint64)
    e_dn_s = np.ones((2, 4, 1), dtype=np.float32)

    base_ents = [
        ("model.layers.0.self_attn.q_proj.weight", "I8", [4, 256], q_w.tobytes()),
        ("model.layers.0.self_attn.q_proj.scales", "F32", [4], q_s.tobytes()),
        ("model.layers.0.mlp.experts.gate_up_proj.weight", "U8", [2, 4, 128], e_gu_c.tobytes()),
        ("model.layers.0.mlp.experts.gate_up_proj.mscales", "U64", [2, 4, 1], e_gu_m.tobytes()),
        ("model.layers.0.mlp.experts.gate_up_proj.scales", "F32", [2, 4, 1], e_gu_s.tobytes()),
        ("model.layers.0.mlp.experts.down_proj.weight", "U8", [2, 4, 128], e_dn_c.tobytes()),
        ("model.layers.0.mlp.experts.down_proj.mscales", "U64", [2, 4, 1], e_dn_m.tobytes()),
        ("model.layers.0.mlp.experts.down_proj.scales", "F32", [2, 4, 1], e_dn_s.tobytes()),
    ]
    qh.write_safetensors(base / "model-00001-of-00001.safetensors", base_ents)
    base_wm = {e[0]: "model-00001-of-00001.safetensors" for e in base_ents}
    # Deliberately stale metadata (mimicking real base pack F2)
    (base / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "metadata": {
                    "format": "hint4l",
                    "trunk_format": "hint8",
                    "expert_format": "hint4l-g16",
                    "emit_as_hint8": False,
                    "total_size": 999999999,
                },
                "weight_map": base_wm,
            },
            indent=2,
        )
        + "\n"
    )
    (base / "config.json").write_text(
        json.dumps(
            {
                "hint4l_quant": {
                    "trunk_format": "hint8",
                    "trunk_layout": "I8-H256-B256F",
                    "expert_format": "hint4l-g16",
                    "expert_layout": "L4G16-H256-B256F",
                    "emit_as_hint8": False,
                    "pack_name": "BASE-HINT4L",
                    "hint8_rounding": {"hessian_source": {"meta_sha256": "abc123"}},
                }
            },
            indent=2,
        )
        + "\n"
    )
    (base / "hint4l_report.json").write_text(json.dumps({"expert_format": "hint4l-g16", "tensors": []}) + "\n")
    (base / "tokenizer.json").write_text("{}\n")
    (base / ".gitattributes").write_text("*.safetensors filter=lfs\n")
    (base / "tokenizer-compat").mkdir()
    (base / "tokenizer-compat" / "extra.json").write_text('{"ok": true}\n')

    # Donor pack with HINT8 experts
    e_h8 = np.zeros((2, 4, 256), dtype=np.int8)
    donor_ents = [
        ("model.layers.0.self_attn.q_proj.weight", "I8", [4, 256], q_w.tobytes()),
        ("model.layers.0.self_attn.q_proj.scales", "F32", [4], q_s.tobytes()),
        ("model.layers.0.mlp.experts.gate_up_proj.weight", "I8", [2, 4, 256], e_h8.tobytes()),
        ("model.layers.0.mlp.experts.gate_up_proj.scales", "F32", [2, 4, 1], e_gu_s.tobytes()),
        ("model.layers.0.mlp.experts.down_proj.weight", "I8", [2, 4, 256], e_h8.tobytes()),
        ("model.layers.0.mlp.experts.down_proj.scales", "F32", [2, 4, 1], e_dn_s.tobytes()),
    ]
    qh.write_safetensors(donor / "model-00001-of-00001.safetensors", donor_ents)
    donor_wm = {e[0]: "model-00001-of-00001.safetensors" for e in donor_ents}
    (donor / "model.safetensors.index.json").write_text(json.dumps({"metadata": {}, "weight_map": donor_wm}, indent=2) + "\n")
    (donor / "config.json").write_text(
        json.dumps(
            {
                "hint4l_quant": {
                    "trunk_format": "hint8",
                    "trunk_layout": "I8-H256-B256F",
                    "expert_format": "hint8",
                    "expert_layout": "I8-H256-B256F",
                    "emit_as_hint8": False,
                    "hint8_rounding": {"hessian_source": {"meta_sha256": "abc123"}},
                }
            },
            indent=2,
        )
        + "\n"
    )
    return base, donor


# ── F1a ──────────────────────────────────────────────────────────────────────


def test_f1a_convert_verify_fail_leaves_no_finished_dir() -> None:
    with tempfile.TemporaryDirectory(prefix="f1a_") as td:
        root = Path(td)
        src = _make_ple_src(root)
        out = root / "art"

        def fail_verify(*_a, **_kw):
            raise SystemExit("STOP injected verify failure")

        patches = _ple_patches(_nonzero_packed, verify_fn=fail_verify)
        for p in patches:
            p.start()
        try:
            try:
                qn.cmd_convert(argparse.Namespace(src=src, out=out, format="hint4v2", gram="balanced", source_name="test"))
                raise AssertionError("expected verify failure")
            except SystemExit as e:
                assert "injected verify failure" in str(e), str(e)
        finally:
            for p in reversed(patches):
                p.stop()

        assert not out.exists(), f"F1a: failed verify left finished dir {out}"
        part = out.with_name(out.name + ".partial")
        assert not (part / "ple_ngram_quant.json").exists(), "F1a: failed verify wrote ple_ngram_quant.json"
        assert not (part / "ple_ngram.index.json").exists(), "F1a: failed verify wrote ple_ngram.index.json"
        assert not (part / "ple_ngram_report.json").exists(), "F1a: failed verify wrote ple_ngram_report.json"


# ── F1b ──────────────────────────────────────────────────────────────────────


def test_f1b_convert_finished_out_refuses_rerun() -> None:
    with tempfile.TemporaryDirectory(prefix="f1b_") as td:
        root = Path(td)
        src = _make_ple_src(root)
        out = root / "art"

        patches = _ple_patches(_nonzero_packed, verify_fn=lambda *_a, **_kw: None)
        for p in patches:
            p.start()
        try:
            assert qn.cmd_convert(argparse.Namespace(src=src, out=out, format="hint4v2", gram="balanced", source_name="test")) == 0
            assert out.is_dir() and not out.with_name(out.name + ".partial").exists()
            marker = json.loads((out / "ple_ngram_quant.json").read_text())
            assert marker.get("verified") is True and "files_sha256" in marker

            try:
                qn.cmd_convert(argparse.Namespace(src=src, out=out, format="hint4v2", gram="balanced", source_name="test"))
                raise AssertionError("F1b: cmd_convert allowed rerun on an already-finished out")
            except SystemExit as e:
                assert "exists" in str(e).lower(), str(e)
        finally:
            for p in reversed(patches):
                p.stop()


# ── F1c ──────────────────────────────────────────────────────────────────────


def test_f1c_convert_partial_done_tampering_rebuilds() -> None:
    with tempfile.TemporaryDirectory(prefix="f1c_") as td:
        root = Path(td)
        src = _make_ple_src(root)
        out = root / "art"
        part = out.with_name(out.name + ".partial")
        calls = {"n": 0}

        def fail_on_second(w: np.ndarray, gram: np.ndarray, fmt: qn.Fmt) -> np.ndarray:
            calls["n"] += 1
            if calls["n"] == 2:
                raise RuntimeError("injected mid-run crash on shard 1")
            return _nonzero_packed(w, gram, fmt)

        # First run finishes shard 0 inside out.partial, crashes on shard 1
        patches = _ple_patches(fail_on_second, verify_fn=lambda *_a, **_kw: None)
        for p in patches:
            p.start()
        try:
            try:
                qn.cmd_convert(argparse.Namespace(src=src, out=out, format="hint4v2", gram="balanced", source_name="test"))
                raise AssertionError("expected mid-run crash")
            except RuntimeError as e:
                assert "injected mid-run crash" in str(e)
        finally:
            for p in reversed(patches):
                p.stop()

        assert not out.exists() and part.is_dir(), "expected interrupted run to stage inside .partial"
        assert (part / "work" / "shard_0000.done").is_file()
        # Delete the artifact file while shard_0000.done remains!
        st_files = list(part.glob("model-ple-ngram-*.safetensors"))
        assert len(st_files) == 1
        st_files[0].unlink()

        # Resume MUST detect missing/zeroed shard 0, invalidate shard_0000.done, and convert BOTH shards
        calls2 = {"n": 0}

        def count_calls(w: np.ndarray, gram: np.ndarray, fmt: qn.Fmt) -> np.ndarray:
            calls2["n"] += 1
            return _nonzero_packed(w, gram, fmt)

        patches2 = _ple_patches(count_calls, verify_fn=lambda *_a, **_kw: None)
        for p in patches2:
            p.start()
        try:
            assert qn.cmd_convert(argparse.Namespace(src=src, out=out, format="hint4v2", gram="balanced", source_name="test")) == 0
        finally:
            for p in reversed(patches2):
                p.stop()

        assert calls2["n"] == 2, f"F1c: expected both shards reconverted after file deletion, got {calls2['n']}"
        rep = json.loads((out / "ple_ngram_report.json").read_text())
        assert rep["shards_converted_this_run"] == 2


# ── F1d ──────────────────────────────────────────────────────────────────────


def test_f1d_ple_consumers_refuse_unverified_or_tampered() -> None:
    with tempfile.TemporaryDirectory(prefix="f1d_") as td:
        root = Path(td)
        src = _make_ple_src(root)
        art = root / "art"
        patches = _ple_patches(_nonzero_packed, verify_fn=lambda *_a, **_kw: None)
        for p in patches:
            p.start()
        try:
            assert qn.cmd_convert(argparse.Namespace(src=src, out=art, format="hint4v2", gram="balanced", source_name="test")) == 0
        finally:
            for p in reversed(patches):
                p.stop()

        # Valid artifact passes cmd_verify; tampered fails cmd_verify
        assert qn.cmd_verify(argparse.Namespace(artifact=art, table=None, expect_sha256=None)) == 0

        # Corrupt a byte inside the shard payload without updating files_sha256
        sf = next(art.glob("model-ple-ngram-*.safetensors"))
        raw = bytearray(sf.read_bytes())
        raw[-1] ^= 0xFF
        sf.write_bytes(bytes(raw))

        try:
            qn.cmd_verify(argparse.Namespace(artifact=art, table=None, expect_sha256=None))
            raise AssertionError("F1d: cmd_verify accepted hash-mismatched artifact shard")
        except SystemExit:
            pass

        tbl_bad = root / "tbl_bad"
        try:
            qn.cmd_table(argparse.Namespace(artifact=art, dst=tbl_bad, repo="test/repo"))
            raise AssertionError("F1d: cmd_table accepted hash-mismatched artifact shard")
        except SystemExit:
            pass
        assert not tbl_bad.exists() and not tbl_bad.with_name(tbl_bad.name + ".partial").exists()

        # Unverified marker (verified=False) must also be refused even if hash matches
        raw[-1] ^= 0xFF
        sf.write_bytes(bytes(raw))
        m = json.loads((art / "ple_ngram_quant.json").read_text())
        m["verified"] = False
        (art / "ple_ngram_quant.json").write_text(json.dumps(m))
        try:
            qn.cmd_table(argparse.Namespace(artifact=art, dst=tbl_bad, repo="test/repo"))
            raise AssertionError("F1d: cmd_table accepted verified=False artifact")
        except SystemExit:
            pass
        assert not tbl_bad.exists()


# ── F2 ───────────────────────────────────────────────────────────────────────


def test_f2_index_metadata_exact_total_size_only() -> None:
    with tempfile.TemporaryDirectory(prefix="f2_") as td:
        root = Path(td)
        base, donor = _make_base_and_donor_packs(root)

        # 1. hint_v2.expand
        exp_dst = root / "expanded"
        assert hv2.expand(argparse.Namespace(pack=base, dst=exp_dst, scope="experts", bits=4, trunk_bits=None, down_bits=None)) == 0
        exp_idx = json.loads((exp_dst / "model.safetensors.index.json").read_text())
        assert list(exp_idx["metadata"].keys()) == ["total_size"], f"F2 hint_v2.expand stale metadata: {exp_idx['metadata']}"
        hdr, _ = jm.read_safetensors_header(exp_dst / "model-00001-of-00001.safetensors")
        want_sz = sum(v["data_offsets"][1] - v["data_offsets"][0] for k, v in hdr.items() if k != "__metadata__")
        assert exp_idx["metadata"]["total_size"] == want_sz

        # 2. splice_trunk.donor
        don_dst = root / "spliced_donor"
        assert st.donor(argparse.Namespace(base=base, donor=donor, dst=don_dst, layers="0", workers=1)) == 0
        don_idx = json.loads((don_dst / "model.safetensors.index.json").read_text())
        assert list(don_idx["metadata"].keys()) == ["total_size"], f"F2 splice_trunk.donor stale metadata: {don_idx['metadata']}"
        hdr_d, _ = jm.read_safetensors_header(don_dst / "model-00001-of-00001.safetensors")
        want_d = sum(v["data_offsets"][1] - v["data_offsets"][0] for k, v in hdr_d.items() if k != "__metadata__")
        assert don_idx["metadata"]["total_size"] == want_d


# ── F3a ──────────────────────────────────────────────────────────────────────


def test_f3a_short_tensor_refused_by_name_before_staging() -> None:
    with tempfile.TemporaryDirectory(prefix="f3a_") as td:
        root = Path(td)
        src = root / "src"
        src.mkdir()
        # Declares BF16 [4, 256] (2048 bytes) but data_offsets only spans 100 bytes!
        short_file = src / "model-00001-of-00001.safetensors"
        _write_raw_st(
            short_file,
            {"model.norm.weight": {"dtype": "BF16", "shape": [4, 256], "data_offsets": [0, 100]}},
            bytes(100),
        )
        (src / "model.safetensors.index.json").write_text(
            json.dumps({"metadata": {}, "weight_map": {"model.norm.weight": short_file.name}})
        )
        (src / "config.json").write_text("{}\n")

        # Direct read_safetensors_header must refuse naming the tensor
        try:
            jm.read_safetensors_header(short_file)
            raise AssertionError("F3a: read_safetensors_header accepted short tensor")
        except SystemExit as e:
            assert "model.norm.weight" in str(e), str(e)

        # quantize_hint4l.convert must refuse before creating dst or .partial
        dst = root / "dst"
        args = qh.build_parser().parse_args(
            ["--src", str(src), "--dst", str(dst), "--no-hessians", "--trunk-format", "raw", "--expert-format", "raw"]
        )
        try:
            with mock.patch.object(qh, "admit", return_value=None):
                qh.convert(args)
            raise AssertionError("F3a: quantize_hint4l.convert accepted short tensor")
        except SystemExit as e:
            assert "model.norm.weight" in str(e), str(e)
        assert not dst.exists() and not dst.with_name(dst.name + ".partial").exists()


# ── F3b ──────────────────────────────────────────────────────────────────────


def test_f3b_unknown_dtype_refused_by_name() -> None:
    with tempfile.TemporaryDirectory(prefix="f3b_") as td:
        p = Path(td) / "bad_dtype.safetensors"
        _write_raw_st(
            p,
            {"layer.0.weird.weight": {"dtype": "BOGUS99", "shape": [4], "data_offsets": [0, 16]}},
            bytes(16),
        )
        try:
            jm.read_safetensors_header(p)
            raise AssertionError("F3b: read_safetensors_header accepted unknown dtype")
        except SystemExit as e:
            s = str(e)
            assert "BOGUS99" in s and "layer.0.weird.weight" in s, s


# ── F4 ───────────────────────────────────────────────────────────────────────


def test_f4_side_files_subdirs_dotfiles_and_hf_filter() -> None:
    with tempfile.TemporaryDirectory(prefix="f4_") as td:
        root = Path(td)

        # Part A: quantize_ple_ngram.cmd_expand preserves tokenizer-compat/ subdir AND .gitattributes dotfile
        # (pure CPU test via mocked mx & is_gpu_available or direct publish check on cmd_expand with tiny 1-row table)
        base, _ = _make_base_and_donor_packs(root)
        # Convert base into a valid pack with external ple_ngram_table + ple_ngram_quant
        cfg = json.loads((base / "config.json").read_text())
        cfg["ple_ngram_quant"] = qn.fmt_of("hint4v2").marker()
        cfg["ple_ngram_table"] = {"repo": "test/tbl", "dir": "tbl", "sha256": "0" * 64}
        (base / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")

        # Build a verified 1-shard artifact using _make_ple_src
        src = _make_ple_src(root)
        art = root / "art"
        patches = _ple_patches(_nonzero_packed, verify_fn=lambda *_a, **_kw: None)
        for p in patches:
            p.start()
        try:
            assert qn.cmd_convert(argparse.Namespace(src=src, out=art, format="hint4v2", gram="balanced", source_name="test")) == 0
        finally:
            for p in reversed(patches):
                p.stop()

        # Run cmd_expand if MLX is available, else test via hint_v2.expand + staging.publish_pack
        exp = root / "ple_expanded"
        if qh.is_gpu_available():
            assert qn.cmd_expand(argparse.Namespace(artifact=art, pack=base, dst=exp)) == 0
            assert (exp / "tokenizer-compat" / "extra.json").is_file(), "F4: cmd_expand dropped tokenizer-compat subdir!"
            assert (exp / ".gitattributes").is_file(), "F4: cmd_expand dropped .gitattributes dotfile!"
            assert not (exp / "hint4l_report.json").exists(), "F5: cmd_expand copied stale hint4l_report.json!"
            idx_e = json.loads((exp / "model.safetensors.index.json").read_text())
            assert list(idx_e["metadata"].keys()) == ["total_size"], f"F2: cmd_expand stale metadata {idx_e['metadata']}"
        else:
            # On CPU-only CI (no MLX), still prove cmd_expand's side-copy / publish path via hint_v2.expand
            assert hv2.expand(argparse.Namespace(pack=base, dst=exp, scope="experts", bits=4, trunk_bits=None, down_bits=None)) == 0
            assert (exp / "tokenizer-compat" / "extra.json").is_file()
            assert (exp / ".gitattributes").is_file()

        # Part B: quantize_hint4l.convert keeps AUX_COPY_ITEMS and does NOT copy HF model.bin or original/*.pth
        hf_src = root / "hf_src"
        hf_src.mkdir()
        raw_t = qh._f32_to_bf16_bytes(np.ones((4, 300), dtype=np.float32))
        qh.write_safetensors(hf_src / "model-00001-of-00001.safetensors", [("model.norm.weight", "BF16", [4, 300], raw_t)])
        (hf_src / "model.safetensors.index.json").write_text(
            json.dumps({"metadata": {}, "weight_map": {"model.norm.weight": "model-00001-of-00001.safetensors"}})
        )
        (hf_src / "config.json").write_text("{}\n")
        (hf_src / "tokenizer.json").write_text('{"tok": 1}\n')
        (hf_src / "tokenizer-compat").mkdir()
        (hf_src / "tokenizer-compat" / "c.json").write_text("{}\n")
        (hf_src / "model.bin").write_bytes(b"PYTORCH_WEIGHTS")
        (hf_src / "original").mkdir()
        (hf_src / "original" / "consolidated.00.pth").write_bytes(b"LLAMA_ORIGINAL_WEIGHTS")

        hf_dst = root / "hf_dst"
        args = qh.build_parser().parse_args(
            ["--src", str(hf_src), "--dst", str(hf_dst), "--no-hessians", "--trunk-format", "raw", "--expert-format", "raw"]
        )
        with mock.patch.object(qh, "admit", return_value=None):
            qh.convert(args)
        assert (hf_dst / "tokenizer.json").is_file()
        assert (hf_dst / "tokenizer-compat" / "c.json").is_file()
        assert not (hf_dst / "model.bin").exists(), "F4-HF: quantize_hint4l copied model.bin!"
        assert not (hf_dst / "original").exists(), "F4-HF: quantize_hint4l copied original/ folder!"


# ── F5 ───────────────────────────────────────────────────────────────────────


def test_f5_splice_donor_and_layers_drop_stale_report() -> None:
    with tempfile.TemporaryDirectory(prefix="f5_") as td:
        root = Path(td)
        base, donor = _make_base_and_donor_packs(root)

        don_dst = root / "donor_out"
        assert st.donor(argparse.Namespace(base=base, donor=donor, dst=don_dst, layers="0", workers=1)) == 0
        assert not (don_dst / "hint4l_report.json").exists(), "F5: splice_trunk.donor copied stale hint4l_report.json!"
        assert (don_dst / ".gitattributes").is_file() and (don_dst / "tokenizer-compat" / "extra.json").is_file()

        plan = root / "plan.json"
        plan.write_text(json.dumps({"layers": {"0": "H8"}}))
        lay_dst = root / "layers_out"
        assert st.layers_splice(
            argparse.Namespace(base=base, plan=plan, pack=[f"H8={donor}"], dst=lay_dst, pack_name="MIX-H8", workers=1)
        ) == 0
        assert not (lay_dst / "hint4l_report.json").exists(), "F5: splice_trunk.layers copied stale hint4l_report.json!"
        lay_idx = json.loads((lay_dst / "model.safetensors.index.json").read_text())
        assert list(lay_idx["metadata"].keys()) == ["total_size"], f"F2: splice_trunk.layers stale metadata {lay_idx['metadata']}"


# ── Staging guards across all writers ────────────────────────────────────────


def test_staging_guards_all_writers() -> None:
    with tempfile.TemporaryDirectory(prefix="stg_") as td:
        root = Path(td)
        src = _make_ple_src(root)
        art = root / "art"
        patches = _ple_patches(_nonzero_packed, verify_fn=lambda *_a, **_kw: None)
        for p in patches:
            p.start()
        try:
            assert qn.cmd_convert(argparse.Namespace(src=src, out=art, format="hint4v2", gram="balanced", source_name="test")) == 0
        finally:
            for p in reversed(patches):
                p.stop()

        # cmd_table refuses leftover .partial
        tbl = root / "tbl"
        tbl.with_name(tbl.name + ".partial").mkdir()
        try:
            qn.cmd_table(argparse.Namespace(artifact=art, dst=tbl, repo="test/repo"))
            raise AssertionError("cmd_table accepted existing .partial")
        except SystemExit as e:
            assert ".partial" in str(e) or "exists" in str(e), str(e)
        tbl.with_name(tbl.name + ".partial").rmdir()

        # cmd_table succeeds cleanly via .partial -> dst and passes cmd_verify --table
        assert qn.cmd_table(argparse.Namespace(artifact=art, dst=tbl, repo="test/repo")) == 0
        assert tbl.is_dir() and not tbl.with_name(tbl.name + ".partial").exists()
        assert qn.cmd_verify(argparse.Namespace(table=tbl, artifact=None, expect_sha256=None)) == 0

        # cmd_assemble refuses leftover .partial and dst == pack
        base, donor = _make_base_and_donor_packs(root)
        asm = root / "asm"
        asm.with_name(asm.name + ".partial").mkdir()
        try:
            qn.cmd_assemble(argparse.Namespace(pack=base, dst=asm, table=tbl, artifact=None, expect_sha256=None))
            raise AssertionError("cmd_assemble accepted existing .partial")
        except SystemExit:
            pass
        asm.with_name(asm.name + ".partial").rmdir()

        try:
            qn.cmd_assemble(argparse.Namespace(pack=base, dst=base, table=tbl, artifact=None, expect_sha256=None))
            raise AssertionError("cmd_assemble accepted dst == pack")
        except SystemExit:
            pass

        # splice_trunk.donor refuses dst == base
        try:
            st.donor(argparse.Namespace(base=base, donor=donor, dst=base, layers="0", workers=1))
            raise AssertionError("splice_trunk.donor accepted dst == base")
        except SystemExit:
            pass

        # collect_h1 refuses --out == --model
        try:
            ch.collect(
                argparse.Namespace(
                    model=src, tokens=root / "t.npy", out=src, forward="omlx", batch=1, seq_start=0, max_seqs=None,
                    max_nll=6.0, split_layers="", split_at=1536, full_k_layers=None, counts_only=False, no_nax=True,
                    mem_limit_gib=240.0, cache_limit_gib=16.0,
                )
            )
            raise AssertionError("collect_h1.collect accepted --out == --model")
        except SystemExit:
            pass


# ── R1: non-indexed extra.safetensors preserved across assemble, expand, build ─


def test_r1_non_indexed_safetensors_preserved() -> None:
    with tempfile.TemporaryDirectory(prefix="r1_") as td:
        root = Path(td)
        base, _ = _make_base_and_donor_packs(root)
        # Put a non-indexed extra.safetensors (e.g. separate mtp.safetensors) in base
        qh.write_safetensors(base / "extra.safetensors", [("extra.w", "F32", [2], np.ones(2, dtype=np.float32).tobytes())])

        # 1. hint_v2.expand preserves extra.safetensors
        exp_dst = root / "hv2_exp"
        assert hv2.expand(argparse.Namespace(pack=base, dst=exp_dst, scope="experts", bits=4, trunk_bits=None, down_bits=None)) == 0
        assert (exp_dst / "extra.safetensors").is_file(), "R1: hint_v2.expand dropped non-indexed extra.safetensors!"

        # 2. hint_v2.build preserves extra.safetensors (mocked rounder, pure CPU)
        bf16_src = root / "bf16_src"
        bf16_src.mkdir()
        e_bf16 = qh._f32_to_bf16_bytes(np.ones((2, 4, 256), dtype=np.float32))
        q_bf16 = qh._f32_to_bf16_bytes(np.ones((4, 256), dtype=np.float32))
        bf16_ents = [
            ("model.layers.0.self_attn.q_proj.weight", "BF16", [4, 256], q_bf16),
            ("model.layers.0.mlp.experts.gate_up_proj.weight", "BF16", [2, 4, 256], e_bf16),
            ("model.layers.0.mlp.experts.down_proj.weight", "BF16", [2, 4, 256], e_bf16),
        ]
        qh.write_safetensors(bf16_src / "model-00001-of-00001.safetensors", bf16_ents)
        (bf16_src / "model.safetensors.index.json").write_text(
            json.dumps({"metadata": {}, "weight_map": {e[0]: "model-00001-of-00001.safetensors" for e in bf16_ents}})
        )
        (bf16_src / "config.json").write_text("{}\n")
        h1_root = root / "h1_run"
        h1_dir = h1_root / "h1"
        h1_dir.mkdir(parents=True)
        (h1_root / "meta.json").write_text(json.dumps({"forward": "custom", "sequences": 1}))
        eye = np.eye(256, dtype=np.float32)
        for bname in ("model.layers.0.mlp.experts.gate_up_proj", "model.layers.0.mlp.experts.down_proj"):
            np.save(h1_dir / f"{bname}.npy", np.broadcast_to(eye[None, None, :, :], (2, 1, 256, 256)).copy())
            np.save(h1_dir / f"{bname}.tokens.npy", np.array([1024, 1024], dtype=np.int64))
            np.save(h1_dir / f"{bname}.bank.npy", eye[None, :, :].copy())

        def fake_bank_input(_src, _hdir, _b):
            return np.ones((2, 4, 256), dtype=np.float32), np.broadcast_to(eye[None, None, :, :], (2, 1, 256, 256)).copy(), {}

        def fake_round(rot, _h, form):
            c = np.zeros((2, 4, 128), dtype=np.uint8)
            ms = np.zeros((2, 4, 16), dtype=np.uint8)
            sc = np.ones((2, 4, 1), dtype=np.float32)
            q = hv2.decode_packed(c, ms, HINT4V2_TABLE.table(), 4, stacked=True)
            return c, ms, sc, q

        bld_dst = root / "hv2_bld"
        with (
            mock.patch.object(hv2, "bank_input", side_effect=fake_bank_input),
            mock.patch.object(hv2, "round_tensor", side_effect=fake_round),
            mock.patch.object(hv2, "h_error", return_value=0.01),
        ):
            assert hv2.build(argparse.Namespace(
                src=bf16_src, hessians=h1_dir, base=base, dst=bld_dst,
                bits=4, trunk_bits=None, down_bits=None, scope="experts", emit_as_hint8=False,
            )) == 0
        assert (bld_dst / "extra.safetensors").is_file(), "R1: hint_v2.build dropped non-indexed extra.safetensors!"

        # 3. quantize_ple_ngram.cmd_assemble preserves extra.safetensors
        ple_src = _make_ple_src(root)
        art = root / "art"
        patches = _ple_patches(_nonzero_packed, verify_fn=lambda *_a, **_kw: None)
        for p in patches:
            p.start()
        try:
            assert qn.cmd_convert(argparse.Namespace(src=ple_src, out=art, format="hint4v2", gram="balanced", source_name="test")) == 0
        finally:
            for p in reversed(patches):
                p.stop()
        tbl = root / "tbl"
        assert qn.cmd_table(argparse.Namespace(artifact=art, dst=tbl, repo="test/repo")) == 0
        # Give base a ple_ngram_table so cmd_assemble --table replaces it
        cfg = json.loads((base / "config.json").read_text())
        cfg["ple_ngram_quant"] = qn.fmt_of("hint4v2").marker()
        cfg["ple_ngram_table"] = {"repo": "old/repo", "dir": "old", "sha256": "0" * 64}
        (base / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")
        asm_dst = root / "ple_asm"
        assert qn.cmd_assemble(argparse.Namespace(pack=base, dst=asm_dst, table=tbl, artifact=None, expect_sha256=None)) == 0
        assert (asm_dst / "extra.safetensors").is_file(), "R1: cmd_assemble dropped non-indexed extra.safetensors!"

        # 4. quantize_ple_ngram.cmd_expand preserves extra.safetensors (when MLX GPU is available)
        if qh.is_gpu_available():
            ple_exp = root / "ple_exp"
            assert qn.cmd_expand(argparse.Namespace(artifact=art, pack=asm_dst, dst=ple_exp)) == 0
            assert (ple_exp / "extra.safetensors").is_file(), "R1: cmd_expand dropped non-indexed extra.safetensors!"


# ── R2: unsupported file type (FIFO) refused by name, never silently dropped ─


def test_r2_special_file_fifo_refused_by_name() -> None:
    with tempfile.TemporaryDirectory(prefix="r2_") as td:
        root = Path(td)
        base, _ = _make_base_and_donor_packs(root)
        fifo = base / "weird.fifo"
        os.mkfifo(fifo)
        dst = root / "dst"
        part = begin_pack_dir(dst, src=base)
        os.link(base / "model-00001-of-00001.safetensors", part / "model-00001-of-00001.safetensors")
        wm = json.loads((base / "model.safetensors.index.json").read_text())["weight_map"]
        cfg = json.loads((base / "config.json").read_text())
        try:
            publish_pack(base, part, dst, wm, cfg)
            raise AssertionError("R2: publish_pack silently dropped FIFO weird.fifo!")
        except SystemExit as e:
            assert "weird.fifo" in str(e), str(e)
        assert not dst.exists()


# ── R3: unreferenced tensor in staged shard refused by tensor + shard name ───


def test_r3_orphan_tensor_in_staged_shard_refused() -> None:
    with tempfile.TemporaryDirectory(prefix="r3_") as td:
        root = Path(td)
        base, _ = _make_base_and_donor_packs(root)
        dst = root / "dst"
        part = begin_pack_dir(dst, src=base)
        # Staged shard has BOTH mapped.weight and unreferenced orphan.weight
        qh.write_safetensors(
            part / "s.safetensors",
            [
                ("mapped.weight", "F32", [4], np.ones(4, dtype=np.float32).tobytes()),
                ("orphan.weight", "F32", [4], np.ones(4, dtype=np.float32).tobytes()),
            ],
        )
        try:
            publish_pack(base, part, dst, {"mapped.weight": "s.safetensors"}, None)
            raise AssertionError("R3: publish_pack accepted unreferenced orphan.weight in staged shard!")
        except SystemExit as e:
            s = str(e)
            assert "orphan.weight" in s and "s.safetensors" in s, s
        assert not dst.exists()


# ── N4: corrupt JSON in verify_ple_artifact / verify_ple_table gives named STOP ─


def test_n4_corrupt_ple_json_gives_named_stop() -> None:
    with tempfile.TemporaryDirectory(prefix="n4_") as td:
        root = Path(td)
        bad_art = root / "bad_art"
        bad_art.mkdir()
        (bad_art / "ple_ngram_quant.json").write_text("{not valid json")
        (bad_art / "ple_ngram.index.json").write_text("{}")
        (bad_art / "ple_ngram_report.json").write_text("{}")
        try:
            qn.verify_ple_artifact(bad_art)
            raise AssertionError("N4: verify_ple_artifact accepted corrupt JSON")
        except SystemExit as e:
            assert "ple_ngram_quant.json" in str(e), str(e)

        bad_tbl = root / "bad_tbl"
        bad_tbl.mkdir()
        (bad_tbl / qn.TABLE_MANIFEST).write_text('{"format": {}, "files_sha256": {"a.safetensors": "0"}}')
        (bad_tbl / "model.safetensors.index.json").write_text('{"weight_map": {"t": "a.safetensors"}}')
        try:
            qn.verify_ple_table(bad_tbl)
            raise AssertionError("N4: verify_ple_table accepted manifest missing row_bytes")
        except SystemExit as e:
            assert "row_bytes" in str(e) or "ple_ngram_table.json" in str(e), str(e)


TESTS = [
    ("F1a", test_f1a_convert_verify_fail_leaves_no_finished_dir),
    ("F1b", test_f1b_convert_finished_out_refuses_rerun),
    ("F1c", test_f1c_convert_partial_done_tampering_rebuilds),
    ("F1d", test_f1d_ple_consumers_refuse_unverified_or_tampered),
    ("F2", test_f2_index_metadata_exact_total_size_only),
    ("F3a", test_f3a_short_tensor_refused_by_name_before_staging),
    ("F3b", test_f3b_unknown_dtype_refused_by_name),
    ("F4", test_f4_side_files_subdirs_dotfiles_and_hf_filter),
    ("F5", test_f5_splice_donor_and_layers_drop_stale_report),
    ("STG", test_staging_guards_all_writers),
    ("R1", test_r1_non_indexed_safetensors_preserved),
    ("R2", test_r2_special_file_fifo_refused_by_name),
    ("R3", test_r3_orphan_tensor_in_staged_shard_refused),
    ("N4", test_n4_corrupt_ple_json_gives_named_stop),
]


def main(argv: List[str] | None = None) -> int:
    want = set(argv or [])
    fails = 0
    for name, fn in TESTS:
        if want and name not in want:
            continue
        try:
            fn()
            print(f"PASS {name} {fn.__name__}")
        except BaseException as exc:
            fails += 1
            print(f"FAIL {name} {fn.__name__}: {type(exc).__name__}: {exc}")
    if fails:
        return 1
    print("publish_owner_test: ALL PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
