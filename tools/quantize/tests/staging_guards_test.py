#!/usr/bin/env python3
"""Pure-CPU unit tests for quantizer staging, resume, and source-validation guards (hunt-1231ds F1-F4)."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import tempfile
from pathlib import Path
from unittest import mock

import numpy as np

QDIR = Path(__file__).resolve().parents[1]
if str(QDIR) not in sys.path:
    sys.path.insert(0, str(QDIR))

import hint_v2 as hv2  # noqa: E402
import quantize_hint4l as qh  # noqa: E402
import quantize_ple_ngram as qn  # noqa: E402


def _write_st(path: Path, tensors: dict[str, tuple[str, np.ndarray]], metadata: dict | None = None) -> None:
    hdr: dict = {}
    if metadata is not None:
        hdr["__metadata__"] = metadata
    body = bytearray()
    for name, (dt, arr) in tensors.items():
        b = arr.tobytes()
        hdr[name] = {"dtype": dt, "shape": list(arr.shape), "data_offsets": [len(body), len(body) + len(b)]}
        body.extend(b)
    hb = json.dumps(hdr, separators=(",", ":")).encode()
    with path.open("wb") as f:
        f.write(len(hb).to_bytes(8, "little"))
        f.write(hb)
        f.write(body)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _make_convert_src(root: Path) -> Path:
    src = root / "src"
    src.mkdir(parents=True, exist_ok=True)
    # Shard 1: pure-PLE shard; Shard 2: norm (skipped by convert under --trunk-format raw --expert-format raw)
    ple = np.zeros((4, 128), dtype=np.uint16)
    norm = np.ones((16,), dtype=np.uint16)
    _write_st(src / "model-00001-of-00002.safetensors", {"model.language_model.layers.1.ple.ngram_embedding.shard_0": ("BF16", ple)})
    _write_st(src / "model-00002-of-00002.safetensors", {"model.language_model.norm.weight": ("BF16", norm)})
    wm = {
        "model.language_model.layers.1.ple.ngram_embedding.shard_0": "model-00001-of-00002.safetensors",
        "model.language_model.norm.weight": "model-00002-of-00002.safetensors",
    }
    (src / "model.safetensors.index.json").write_text(json.dumps({"metadata": {}, "weight_map": wm}, indent=2) + "\n")
    (src / "config.json").write_text(json.dumps({"model_type": "qwen4"}, indent=2) + "\n")
    (src / "tokenizer.json").write_text('{"version":"1.0"}\n')
    return src


def _convert_ns(src: Path, dst: Path) -> argparse.Namespace:
    return argparse.Namespace(
        src=src,
        dst=dst,
        trunk_format="raw",
        expert_format="raw",
        fast=False,
        bf16_scales=False,
        hessians=None,
        no_hessians=True,
        include_vision=False,
        include=None,
        exclude=None,
        chunk_rows=16,
        dry_run=False,
        verify=False,
    )


def test_f1a_convert_refuses_dst_eq_src() -> None:
    with tempfile.TemporaryDirectory(prefix="f1a_") as td:
        root = Path(td)
        src = _make_convert_src(root)
        before = {p.name: _sha256(p) for p in src.iterdir() if p.is_file()}

        # Direct --dst == --src
        try:
            qh.convert(_convert_ns(src, src))
            raise AssertionError("convert accepted --dst == --src")
        except SystemExit as e:
            assert "same" in str(e).lower() or "exists" in str(e).lower(), f"unexpected refusal: {e}"

        # Symlink alias resolving to --src
        link = root / "src_link"
        os.symlink(src, link)
        try:
            qh.convert(_convert_ns(src, link))
            raise AssertionError("convert accepted symlink --dst resolving to --src")
        except SystemExit:
            pass

        after = {p.name: _sha256(p) for p in src.iterdir() if p.is_file()}
        assert before == after, f"source mutated: {before} vs {after}"
        assert not (root / "src.partial").exists()
        assert not (root / "src_link.partial").exists()
    print("PASS test_f1a_convert_refuses_dst_eq_src")


def test_f1b_convert_staging_and_atomic_commit() -> None:
    with tempfile.TemporaryDirectory(prefix="f1b_") as td:
        root = Path(td)
        src = _make_convert_src(root)

        # Existing dst dir refused without modifying it
        dst_exist = root / "dst_exist"
        dst_exist.mkdir()
        sentinel = dst_exist / "keep.txt"
        sentinel.write_text("untouched")
        try:
            qh.convert(_convert_ns(src, dst_exist))
            raise AssertionError("convert accepted existing --dst")
        except SystemExit as e:
            assert "exists" in str(e).lower() or "overwritten" in str(e).lower(), f"unexpected refusal: {e}"
        assert sentinel.read_text() == "untouched"
        assert not (root / "dst_exist.partial").exists()

        # Existing .partial refused
        dst_part = root / "dst_part"
        (root / "dst_part.partial").mkdir()
        try:
            qh.convert(_convert_ns(src, dst_part))
            raise AssertionError("convert accepted existing .partial")
        except SystemExit as e:
            assert "partial" in str(e).lower() or "exists" in str(e).lower(), f"unexpected refusal: {e}"
        assert not dst_part.exists()

        # Mid-run failure must never leave dst behind (only .partial)
        dst_fail = root / "dst_fail"
        real_one = qh._convert_one_shard
        calls = {"n": 0}

        def boom(*args, **kwargs):
            calls["n"] += 1
            if calls["n"] == 2:
                raise RuntimeError("injected shard 2 failure")
            return real_one(*args, **kwargs)

        with (
            mock.patch.object(qh, "admit", return_value=None),
            mock.patch.object(qh, "_convert_one_shard", side_effect=boom),
        ):
            try:
                qh.convert(_convert_ns(src, dst_fail))
                raise AssertionError("expected injected failure")
            except RuntimeError as e:
                assert "injected" in str(e)
        assert not dst_fail.exists(), "mid-run failure created finished dst!"
        assert (root / "dst_fail.partial").is_dir(), "expected .partial to hold interrupted work"

        # Clean run commits atomically from .partial -> dst
        dst_ok = root / "dst_ok"
        with mock.patch.object(qh, "admit", return_value=None):
            qh.convert(_convert_ns(src, dst_ok))
        assert dst_ok.is_dir()
        assert not (root / "dst_ok.partial").exists()
        for req in ("config.json", "model.safetensors.index.json", "hint4l_report.json", "tokenizer.json"):
            assert (dst_ok / req).is_file(), f"missing {req}"
    print("PASS test_f1b_convert_staging_and_atomic_commit")


from formats.staging import begin_pack_dir, publish_pack  # noqa: E402


def _make_ple_src(root: Path) -> Path:
    src = root / "ple_src"
    src.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42)
    # Minimal 1-head (ngram_size=2, heads_per_ngram=1), 2 shards x 8 rows x 128 cols
    sh0 = qh._f32_to_bf16_bytes(rng.normal(0.0, 0.2, (8, 128)).astype(np.float32))
    sh1 = qh._f32_to_bf16_bytes(rng.normal(0.0, 0.2, (8, 128)).astype(np.float32))
    wk = qh._f32_to_bf16_bytes(rng.normal(0.0, 0.3, (128, 128)).astype(np.float32))
    wv = qh._f32_to_bf16_bytes(rng.normal(0.0, 0.1, (128, 128)).astype(np.float32))
    _write_st(
        src / "model-00001-of-00001.safetensors",
        {
            "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight": ("BF16", np.frombuffer(sh0, dtype=np.uint16).reshape(8, 128)),
            "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_1.weight": ("BF16", np.frombuffer(sh1, dtype=np.uint16).reshape(8, 128)),
            "model.language_model.layers.1.ple.key_proj.weight": ("BF16", np.frombuffer(wk, dtype=np.uint16).reshape(128, 128)),
            "model.language_model.layers.1.ple.value_proj.weight": ("BF16", np.frombuffer(wv, dtype=np.uint16).reshape(128, 128)),
        },
    )
    wm = {
        "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight": "model-00001-of-00001.safetensors",
        "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_1.weight": "model-00001-of-00001.safetensors",
        "model.language_model.layers.1.ple.key_proj.weight": "model-00001-of-00001.safetensors",
        "model.language_model.layers.1.ple.value_proj.weight": "model-00001-of-00001.safetensors",
    }
    (src / "model.safetensors.index.json").write_text(json.dumps({"metadata": {}, "weight_map": wm}, indent=2) + "\n")
    (src / "config.json").write_text(json.dumps({"text_config": {"ngram_size": 2, "heads_per_ngram": 1, "ple_ngram_head_offsets": [0, 16]}}, indent=2) + "\n")
    return src


def test_f2_ple_ngram_resume_guard() -> None:
    with tempfile.TemporaryDirectory(prefix="f2_") as td:
        root = Path(td)
        src = _make_ple_src(root)
        out = root / "art"
        part = out.with_name(out.name + ".partial")

        def dummy_gptq_rows(w: np.ndarray, gram: np.ndarray, fmt: qn.Fmt) -> np.ndarray:
            out_arr = np.full((w.shape[0], fmt.row_bytes), 0x11, dtype=np.uint8)
            out_arr[:, -4:] = np.full((w.shape[0], 1), 1.0, dtype="<f4").view(np.uint8)
            return out_arr

        # Interrupt after shard 0 so .partial holds work/convert_spec.json + shard_0000.done
        seen = {"n": 0}

        def fail_shard1(w: np.ndarray, gram: np.ndarray, fmt: qn.Fmt) -> np.ndarray:
            seen["n"] += 1
            if seen["n"] == 2:
                raise RuntimeError("injected interruption on shard 1")
            return dummy_gptq_rows(w, gram, fmt)

        with (
            mock.patch.object(qn, "ART_FILES", 1),
            mock.patch.object(qn, "admit", return_value=None),
            mock.patch.object(qn, "gptq_rows_gpu", side_effect=fail_shard1),
            mock.patch.object(qn, "verify_artifact", return_value=None),
            mock.patch.object(qn.Source, "ple", return_value=(
                np.eye(128, dtype=np.float32) * 2.0,
                np.eye(128, dtype=np.float32) * 0.5,
                {"offsets": np.array([0, 16], dtype=np.int64)},
                16,
            )),
        ):
            try:
                qn.cmd_convert(argparse.Namespace(src=src, out=out, format="hint4v2", gram="balanced", source_name="test"))
                raise AssertionError("expected interruption")
            except RuntimeError:
                pass
            assert not out.exists() and (part / "work" / "convert_spec.json").is_file()
            assert (part / "work" / "shard_0000.done").is_file()
            assert not list((part / "work").glob("*.partial"))

        with (
            mock.patch.object(qn, "ART_FILES", 1),
            mock.patch.object(qn, "admit", return_value=None),
            mock.patch.object(qn, "gptq_rows_gpu", side_effect=dummy_gptq_rows),
            mock.patch.object(qn, "verify_artifact", return_value=None),
            mock.patch.object(qn.Source, "ple", return_value=(
                np.eye(128, dtype=np.float32) * 2.0,
                np.eye(128, dtype=np.float32) * 0.5,
                {"offsets": np.array([0, 16], dtype=np.int64)},
                16,
            )),
        ):
            # Resume into .partial with --gram raw MUST fail closed
            try:
                qn.cmd_convert(argparse.Namespace(src=src, out=out, format="hint4v2", gram="raw", source_name="test"))
                raise AssertionError("cmd_convert accepted balanced -> raw resume into .partial")
            except SystemExit as e:
                assert "gram" in str(e).lower() or "mismatch" in str(e).lower(), f"unexpected refusal: {e}"

            # Resume with different format (same 76 B row_bytes!) MUST fail closed
            try:
                qn.cmd_convert(argparse.Namespace(src=src, out=out, format="hint4xl", gram="balanced", source_name="test"))
                raise AssertionError("cmd_convert accepted hint4v2 -> hint4xl resume into .partial")
            except SystemExit as e:
                assert "format" in str(e).lower() or "mismatch" in str(e).lower(), f"unexpected refusal: {e}"

            # Same-settings resume completes shard 1 only and atomically commits .partial -> out
            rc2 = qn.cmd_convert(argparse.Namespace(src=src, out=out, format="hint4v2", gram="balanced", source_name="test"))
            assert rc2 == 0 and out.is_dir() and not part.exists()
            rep2 = json.loads((out / "ple_ngram_report.json").read_text())
            assert rep2["shards_converted_this_run"] == 1
            marker = json.loads((out / "ple_ngram_quant.json").read_text())
            assert marker["gram"] == "balanced" and marker["verified"] is True

            # Rerun on finished --out MUST refuse (never mutated in place)
            try:
                qn.cmd_convert(argparse.Namespace(src=src, out=out, format="hint4v2", gram="balanced", source_name="test"))
                raise AssertionError("cmd_convert allowed rerun on finished out")
            except SystemExit as e:
                assert "exists" in str(e).lower(), f"unexpected refusal: {e}"

            # Legacy unlabelled .partial (existing .done without convert_spec.json) MUST fail closed
            out_legacy = root / "art_legacy"
            part_legacy = out_legacy.with_name(out_legacy.name + ".partial")
            (part_legacy / "work").mkdir(parents=True)
            (part_legacy / "work" / "shard_0000.done").write_text('{"seconds":1,"obj_q":0,"obj_w":1}')
            try:
                qn.cmd_convert(argparse.Namespace(src=src, out=out_legacy, format="hint4v2", gram="balanced", source_name="test"))
                raise AssertionError("cmd_convert accepted unlabelled existing .partial work/ dir")
            except SystemExit as e:
                assert "spec" in str(e).lower() or "unlabelled" in str(e).lower() or "mismatch" in str(e).lower(), f"unexpected refusal: {e}"
    print("PASS test_f2_ple_ngram_resume_guard")


def test_f3_convert_refuses_empty_and_broken_sources() -> None:
    with tempfile.TemporaryDirectory(prefix="f3_") as td:
        root = Path(td)

        # 1. Sharded index with empty weight_map
        s_empty = root / "empty_idx"
        s_empty.mkdir()
        (s_empty / "model.safetensors.index.json").write_text(json.dumps({"metadata": {}, "weight_map": {}}) + "\n")
        (s_empty / "config.json").write_text('{"model_type":"qwen4"}\n')
        try:
            qh.convert(_convert_ns(s_empty, root / "dst_empty_idx"))
            raise AssertionError("convert accepted empty weight_map")
        except SystemExit as e:
            assert "no tensors" in str(e).lower() or "empty" in str(e).lower(), f"unexpected refusal: {e}"
        assert not (root / "dst_empty_idx").exists() and not (root / "dst_empty_idx.partial").exists()

        # 2. Single-file model.safetensors with only __metadata__
        s_meta = root / "meta_only"
        s_meta.mkdir()
        _write_st(s_meta / "model.safetensors", {}, metadata={"format": "pt"})
        (s_meta / "config.json").write_text('{"model_type":"qwen4"}\n')
        try:
            qh.convert(_convert_ns(s_meta, root / "dst_meta_only"))
            raise AssertionError("convert accepted metadata-only model.safetensors")
        except SystemExit as e:
            assert "no tensors" in str(e).lower() or "empty" in str(e).lower(), f"unexpected refusal: {e}"
        assert not (root / "dst_meta_only").exists() and not (root / "dst_meta_only.partial").exists()

        # 3. Missing shard file -> named SystemExit (not raw FileNotFoundError)
        s_miss_sh = root / "miss_shard"
        s_miss_sh.mkdir()
        (s_miss_sh / "model.safetensors.index.json").write_text(json.dumps({"metadata": {}, "weight_map": {"a.weight": "missing.safetensors"}}) + "\n")
        try:
            qh.convert(_convert_ns(s_miss_sh, root / "dst_miss_sh"))
            raise AssertionError("convert accepted missing shard")
        except SystemExit as e:
            assert "missing" in str(e).lower() and "missing.safetensors" in str(e), f"unexpected refusal: {e}"
        assert not (root / "dst_miss_sh").exists() and not (root / "dst_miss_sh.partial").exists()

        # 4. Missing tensor in shard header -> named SystemExit (not raw KeyError)
        s_miss_t = root / "miss_tensor"
        s_miss_t.mkdir()
        _write_st(s_miss_t / "s.safetensors", {"real.weight": ("BF16", np.zeros((4,), dtype=np.uint16))})
        (s_miss_t / "model.safetensors.index.json").write_text(json.dumps({"metadata": {}, "weight_map": {"ghost.weight": "s.safetensors"}}) + "\n")
        try:
            qh.convert(_convert_ns(s_miss_t, root / "dst_miss_t"))
            raise AssertionError("convert accepted missing tensor")
        except SystemExit as e:
            assert "ghost.weight" in str(e), f"unexpected refusal: {e}"
        assert not (root / "dst_miss_t").exists() and not (root / "dst_miss_t.partial").exists()

        # 5. Truncated shard -> named SystemExit BEFORE creating dst/.partial
        s_trunc = root / "trunc_shard"
        s_trunc.mkdir()
        _write_st(s_trunc / "s.safetensors", {"model.language_model.norm.weight": ("BF16", np.zeros((64,), dtype=np.uint16))})
        raw = (s_trunc / "s.safetensors").read_bytes()
        (s_trunc / "s.safetensors").write_bytes(raw[:-16])
        (s_trunc / "model.safetensors.index.json").write_text(json.dumps({"metadata": {}, "weight_map": {"model.language_model.norm.weight": "s.safetensors"}}) + "\n")
        try:
            qh.convert(_convert_ns(s_trunc, root / "dst_trunc"))
            raise AssertionError("convert accepted truncated shard")
        except SystemExit as e:
            assert "truncat" in str(e).lower() or "size" in str(e).lower(), f"unexpected refusal: {e}"
        assert not (root / "dst_trunc").exists() and not (root / "dst_trunc.partial").exists()
    print("PASS test_f3_convert_refuses_empty_and_broken_sources")


def test_f4_hint_v2_finish_drops_stale_hint4l_report() -> None:
    with tempfile.TemporaryDirectory(prefix="f4_") as td:
        root = Path(td)
        base = root / "base"
        base.mkdir()
        (base / "config.json").write_text(json.dumps({"hint4l_quant": {"trunk_format": "hint8", "expert_format": "hint4l-g16"}}) + "\n")
        (base / "model.safetensors.index.json").write_text(json.dumps({"metadata": {}, "weight_map": {}}) + "\n")
        (base / "hint4l_report.json").write_text('{"expert_format":"hint4l-g16","stale":true}\n')
        (base / "tokenizer.json").write_text('{"keep":true}\n')

        dst = root / "dst"
        part = begin_pack_dir(dst, src=base)
        publish_pack(base, part, dst, {}, json.loads((base / "config.json").read_text()), {})
        assert not (dst / "hint4l_report.json").exists(), "publish_pack copied stale hint4l_report.json!"
        assert (dst / "tokenizer.json").is_file()
    print("PASS test_f4_hint_v2_finish_drops_stale_hint4l_report")


def main() -> int:
    test_f1a_convert_refuses_dst_eq_src()
    test_f1b_convert_staging_and_atomic_commit()
    test_f2_ple_ngram_resume_guard()
    test_f3_convert_refuses_empty_and_broken_sources()
    test_f4_hint_v2_finish_drops_stale_hint4l_report()
    print("ALL STAGING GUARDS TESTS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
