"""Shared fail-closed staging helpers for quantizer pack writers.

Single owner for `.partial` directory creation, `--dst == --src` refusal, atomic commit rename,
and atomic marker writes across `quantize_hint4l.py`, `hint_v2.py`, and `quantize_ple_ngram.py`.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional


def check_pack_dir(dst: Path, *, src: Optional[Path] = None) -> Path:
    """Validate that `dst` does not alias `src` and neither `dst` nor `<dst>.partial` exists."""
    if src is not None:
        src_root = (src.parent if src.is_file() else src).resolve()
        if dst.resolve() == src_root:
            raise SystemExit(f"STOP: --dst ({dst}) must not be the same directory as --src ({src})")
    part = dst.with_name(dst.name + ".partial")
    if dst.exists() or dst.is_symlink() or part.exists() or part.is_symlink():
        raise SystemExit(f"{dst} or its .partial exists: never overwritten")
    return part


def begin_pack_dir(dst: Path, *, src: Optional[Path] = None) -> Path:
    """Create a fresh `<dst>.partial` staging directory, failing closed if `dst` or `.partial`
    already exists or if `dst` resolves to `src`."""
    part = check_pack_dir(dst, src=src)
    part.parent.mkdir(parents=True, exist_ok=True)
    try:
        part.mkdir(exist_ok=False)
    except FileExistsError:
        raise SystemExit(f"{dst} or its .partial exists: never overwritten") from None
    return part


def commit_pack_dir(part: Path, dst: Path) -> None:
    """Atomically publish a completed `.partial` pack directory to `dst`."""
    part.rename(dst)


def atomic_write_text(path: Path, text: str) -> None:
    """Write `text` to `path` via a sibling `.partial` file and atomic rename."""
    tmp = path.with_name(path.name + ".partial")
    with tmp.open("w", encoding="utf-8") as f:
        f.write(text)
        f.flush()
    tmp.rename(path)
