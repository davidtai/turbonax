#!/usr/bin/env python3
"""Host-only (CPU + numpy) runner for tools/quantize unit tests wired into `zig build test`.

Fails closed if numpy is unavailable (never skips). Runs only pure-CPU suites that do not
import MLX or require Apple Silicon GPU access; GPU end-to-end suites run via qs-run.sh --gpu.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

TESTS_DIR = Path(__file__).resolve().parent

# Pure CPU + numpy suites. Excluded from host CI because they require Apple Silicon MLX Metal GPU
# (`gpu_rounding_test.py`, `gpu_rounding_parity.py`, `hint8_gptq_gpu_test.py`, `hint36_v2_test.py`,
# `job_memory_test.py`, `round_tensor_test.py`, plus MLX subcases `build`/`rtn-record` in
# `standard_recipe_test.py` and `factor-gpu`/`expert-dtype`/`sweep-only-gpu` in `hessian_guards_test.py`)
# or a real quantized pack directory argument (`v1_check.py`).
SUITES = (
    ("hint4_v2_test.py", ()),
    ("hint36_format_test.py", ()),
    ("format_records_test.py", ()),
    ("staging_guards_test.py", ()),
    ("publish_owner_test.py", ()),
    ("cli_usability_test.py", ()),
    ("standard_recipe_test.py", ("collect", "quantize", "hessians", "ngram", "ngram-sha")),
    (
        "hessian_guards_test.py",
        ("factor-cpu", "missing-h", "forward", "hint8-actorder", "sweep-only-cpu", "sweep-only-sketch", "records"),
    ),
)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--stamp", type=Path, default=None, help="Optional stamp file written on pass")
    args = ap.parse_args()

    try:
        import numpy  # noqa: F401
    except ModuleNotFoundError:
        sys.stderr.write(
            f"quantize-cpu-tests: numpy is not installed for {sys.executable}; "
            "pass -Dquantize-python=/path/to/python (a venv with numpy) or install python3-numpy.\n"
        )
        return 1

    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    for script, extra in SUITES:
        cmd = [sys.executable, "-I", str(TESTS_DIR / script), *extra]
        proc = subprocess.run(cmd, env=env, capture_output=True, text=True)
        label = f"{script} {' '.join(extra)}".strip()
        if proc.returncode != 0:
            sys.stderr.write(f"quantize-cpu-tests: FAIL {label} (exit {proc.returncode})\n")
            if proc.stdout:
                sys.stderr.write(proc.stdout)
            if proc.stderr:
                sys.stderr.write(proc.stderr)
            return proc.returncode
        last_line = ""
        for ln in reversed(proc.stdout.splitlines()):
            if ln.strip():
                last_line = ln.strip()
                break
        print(f"quantize-cpu-tests: PASS {label} ({last_line or 'ok'})", flush=True)

    if args.stamp is not None:
        args.stamp.parent.mkdir(parents=True, exist_ok=True)
        args.stamp.write_text("ok\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
