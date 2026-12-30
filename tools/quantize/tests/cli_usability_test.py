#!/usr/bin/env python3
"""CPU-only CLI usability & fail-closed dependency guard tests (no GPU or MLX required).

Verifies:
  1. Every CLI script and subcommand renders `--help` cleanly with and without `mlx` installed.
  2. GPU-only commands fail closed with actionable MLX error messages (no raw ModuleNotFoundError
     tracebacks and no leftover `.partial` or output directories) when `mlx` is unavailable.
  3. CPU-only commands (`--dry-run`, bad-path guards, `hint_v2_shootout.py` arg checks) work without `mlx`.
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
QDIR = HERE.parent
PY = sys.executable

CLI_SCRIPTS = (
    "quantize_hint4l.py",
    "hint_v2.py",
    "hint4_v2.py",
    "collect_h1.py",
    "quantize_ple_ngram.py",
    "splice_trunk.py",
    "hint_v2_shootout.py",
)

SUBCOMMANDS = {
    "hint_v2.py": ("probe", "build", "expand", "check", "restate"),
    "hint4_v2.py": ("probe", "build", "expand", "check"),
    "collect_h1.py": ("selftest", "collect", "compare"),
    "quantize_ple_ngram.py": ("selftest", "proxy", "convert", "assemble", "expand", "table", "verify"),
    "splice_trunk.py": ("build", "check", "donor", "donor-check", "layers", "layers-check"),
}


def run_no_mlx(script: str, argv: list[str]) -> subprocess.CompletedProcess:
    code = (
        "import sys, runpy; "
        "sys.modules['mlx'] = None; "
        "sys.modules['mlx.core'] = None; "
        f"sys.argv = {([str(QDIR / script)] + argv)!r}; "
        f"runpy.run_path({str(QDIR / script)!r}, run_name='__main__')"
    )
    return subprocess.run([PY, "-I", "-c", code], capture_output=True, text=True)


def test_help_normal_and_no_mlx() -> None:
    for script in CLI_SCRIPTS:
        r_norm = subprocess.run([PY, "-I", str(QDIR / script), "--help"], capture_output=True, text=True)
        assert r_norm.returncode == 0 and "usage:" in r_norm.stdout.lower(), f"{script} --help failed: {r_norm.stderr}"
        r_nomlx = run_no_mlx(script, ["--help"])
        assert r_nomlx.returncode == 0 and "usage:" in r_nomlx.stdout.lower(), (
            f"{script} --help without mlx failed: {r_nomlx.stderr}"
        )
        for sub in SUBCOMMANDS.get(script, ()):
            rs = run_no_mlx(script, [sub, "--help"])
            assert rs.returncode == 0 and "usage:" in rs.stdout.lower(), (
                f"{script} {sub} --help without mlx failed: {rs.stderr}"
            )
    # hint_v2.py docstring must document HINT2-HINT6 (not stale HINT3-HINT6)
    hv2_help = run_no_mlx("hint_v2.py", ["--help"]).stdout
    assert "HINT2–HINT6" in hv2_help and "--bits 2|3|4|5|6" in hv2_help, hv2_help[:400]


def test_gpu_guards_no_mlx_and_no_leftovers() -> None:
    sys.path.insert(0, str(QDIR))
    import numpy as np
    import quantize_hint4l as qh

    with tempfile.TemporaryDirectory(prefix="cli_usability_") as td:
        root = Path(td)
        src = root / "src"
        src.mkdir()
        qh.oracle_checkpoint(src, np.random.default_rng(42))

        # 1. quantize_hint4l.py --dry-run succeeds without MLX.
        r_dry = run_no_mlx("quantize_hint4l.py", ["--src", str(src), "--dry-run"])
        assert r_dry.returncode == 0 and "[dry-run]" in r_dry.stdout, r_dry.stderr

        # 2. quantize_hint4l.py real build fails cleanly without MLX and creates no dst or .partial.
        dst_qh = root / "qh-out"
        r_qh = run_no_mlx("quantize_hint4l.py", ["--src", str(src), "--dst", str(dst_qh), "--no-hessians"])
        assert (
            r_qh.returncode != 0
            and "MLX" in r_qh.stderr
            and "--dry-run" in r_qh.stderr
            and "Traceback" not in r_qh.stderr
        ), r_qh.stderr
        assert not dst_qh.exists() and not dst_qh.with_name(dst_qh.name + ".partial").exists(), (
            "quantize_hint4l left dst or .partial on CPU-only failure"
        )

        # 3. hint_v2.py probe & build fail cleanly without MLX and leave no .partial/dst.
        r_hp = run_no_mlx("hint_v2.py", [
            "probe", "--src", str(src), "--hessians", str(root), "--out", str(root / "p.json"),
        ])
        assert r_hp.returncode != 0 and "MLX" in r_hp.stderr and "Traceback" not in r_hp.stderr, r_hp.stderr
        assert not (root / "p.json").exists()

        # Minimal sharded base pack for hint_v2 build / splice_trunk build guards.
        base = root / "base"
        base.mkdir()
        (base / "config.json").write_text(json.dumps({
            "hint4l_quant": {"expert_format": "hint4l-g16", "trunk_format": "hint8"},
        }))
        (base / "hint4l_report.json").write_text(json.dumps({"tensors": []}))
        qh.write_safetensors(
            base / "a.safetensors",
            [
                ("model.layers.0.self_attn.q_proj.weight", "I8", [4, 256], bytes(4 * 256)),
                ("model.layers.0.self_attn.q_proj.scales", "F32", [4], bytes(4 * 4)),
                ("model.layers.0.mlp.experts.down_proj.weight", "U8", [2, 4, 128], bytes(2 * 4 * 128)),
                ("model.layers.0.mlp.experts.down_proj.mscales", "U64", [2, 4, 1], bytes(2 * 4 * 8)),
                ("model.layers.0.mlp.experts.down_proj.scales", "F32", [2, 4, 1], bytes(2 * 4 * 4)),
            ],
        )
        (base / "model.safetensors.index.json").write_text(json.dumps({
            "weight_map": {
                "model.layers.0.self_attn.q_proj.weight": "a.safetensors",
                "model.layers.0.self_attn.q_proj.scales": "a.safetensors",
                "model.layers.0.mlp.experts.down_proj.weight": "a.safetensors",
                "model.layers.0.mlp.experts.down_proj.mscales": "a.safetensors",
                "model.layers.0.mlp.experts.down_proj.scales": "a.safetensors",
            }
        }))
        h1_root = root / "h1-run"
        (h1_root / "h1").mkdir(parents=True)
        (h1_root / "meta.json").write_text(json.dumps({"forward": "custom", "sequences": 1}))

        dst_hv2 = root / "hv2-out"
        r_hb = run_no_mlx("hint_v2.py", [
            "build", "--src", str(src), "--hessians", str(h1_root / "h1"),
            "--base", str(base), "--dst", str(dst_hv2), "--bits", "4", "--scope", "experts",
        ])
        assert r_hb.returncode != 0 and "MLX" in r_hb.stderr and "Traceback" not in r_hb.stderr, r_hb.stderr
        assert not dst_hv2.exists() and not dst_hv2.with_name(dst_hv2.name + ".partial").exists()

        dst_sp = root / "sp-out"
        r_sp = run_no_mlx("splice_trunk.py", [
            "build", "--base", str(base), "--src", str(src),
            "--hessians", str(h1_root / "h1"), "--dst", str(dst_sp),
        ])
        assert r_sp.returncode != 0 and "MLX" in r_sp.stderr and "Traceback" not in r_sp.stderr, r_sp.stderr
        assert not dst_sp.exists() and not dst_sp.with_name(dst_sp.name + ".partial").exists()

        # 4. quantize_ple_ngram.py GPU subcommands fail cleanly without MLX and leave no dst.
        for sub, extra in (
            ("selftest", []),
            ("convert", ["--src", str(src), "--out", str(root / "ng-conv")]),
            ("expand", ["--artifact", str(root), "--pack", str(base), "--dst", str(root / "ng-exp")]),
        ):
            r_ng = run_no_mlx("quantize_ple_ngram.py", [sub] + extra)
            assert r_ng.returncode != 0 and "MLX" in r_ng.stderr and "Traceback" not in r_ng.stderr, (
                f"quantize_ple_ngram {sub}: {r_ng.stderr}"
            )
        assert not (root / "ng-conv").exists() and not (root / "ng-exp").exists()

        # 5. collect_h1.py collect & selftest fail cleanly with actionable MLX error (no traceback).
        r_ch = run_no_mlx("collect_h1.py", [
            "collect", "--model", str(src), "--tokens", str(root / "t.npy"), "--out", str(root / "h1-out"),
        ])
        assert (
            r_ch.returncode != 0
            and "requirements.txt" in r_ch.stderr
            and "Traceback" not in r_ch.stderr
        ), r_ch.stderr
        r_cs = run_no_mlx("collect_h1.py", ["selftest"])
        assert (
            r_cs.returncode != 0
            and "requirements.txt" in r_cs.stderr
            and "Traceback" not in r_cs.stderr
        ), r_cs.stderr

        # 6. Missing files produce clean SystemExit (no raw FileNotFoundError traceback).
        missing = root / "does-not-exist"
        for script, argv in (
            ("hint_v2.py", ["expand", "--pack", str(missing), "--dst", str(root / "x")]),
            ("hint_v2.py", ["check", "--base", str(missing), "--pack", str(missing)]),
            ("collect_h1.py", ["compare", str(missing), str(missing)]),
            ("quantize_ple_ngram.py", ["assemble", "--pack", str(base), "--table", str(missing), "--dst", str(root / "y")]),
        ):
            rm = run_no_mlx(script, argv)
            assert rm.returncode != 0 and "Traceback" not in rm.stderr, f"{script} {argv}: {rm.stderr}"

        # 7. hint_v2_shootout.py argument bounds validation (<=0 refused; trellis_blocks > blocks clamps).
        r_sh1 = run_no_mlx("hint_v2_shootout.py", ["--blocks", "0"])
        r_sh2 = run_no_mlx("hint_v2_shootout.py", ["--trellis-blocks", "0"])
        assert r_sh1.returncode != 0 and "--blocks" in r_sh1.stderr, r_sh1.stderr
        assert r_sh2.returncode != 0 and "--trellis-blocks" in r_sh2.stderr, r_sh2.stderr
        r_sh3 = run_no_mlx("hint_v2_shootout.py", ["--blocks", "1"])
        assert r_sh3.returncode == 0 and "HINT4 G16 16s×16d" in r_sh3.stdout, r_sh3.stderr


if __name__ == "__main__":
    test_help_normal_and_no_mlx()
    test_gpu_guards_no_mlx_and_no_leftovers()
    print("cli_usability_test: ALL PASS")
