"""Shared fail-closed staging and publication owner for quantizer writers.

Single owner for:
  - `.partial` directory creation, `--dst == --src` refusal, atomic commit rename (`begin_pack_dir` / `commit_pack_dir`)
  - atomic text writes (`atomic_write_text`)
  - pack publication (`publish_pack`): validates every shard via strict `read_safetensors_header`,
    writes clean `model.safetensors.index.json` (`metadata: {"total_size": exact}` only),
    writes `config.json` via `format_records.write_format_records`, drops stale `hint4l_report.json`
    unless a fresh `report` is supplied, copies side files/symlinks/subdirectories without silently
    dropping dotfiles, and atomically commits `.partial` -> `dst`.
"""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path
from typing import Any, Dict, Iterable, Optional

from formats.job_memory import read_safetensors_header

_PACK_MANAGED_FILES = frozenset({"config.json", "model.safetensors.index.json", "hint4l_report.json"})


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
    os.replace(tmp, path)


def _copy_entry(src_entry: Path, dst_entry: Path, *, dir_symlinks: bool = True) -> None:
    if src_entry.is_symlink():
        os.symlink(os.readlink(src_entry), dst_entry)
    elif src_entry.is_dir():
        shutil.copytree(src_entry, dst_entry, symlinks=dir_symlinks)
    elif src_entry.is_file():
        shutil.copy2(src_entry, dst_entry, follow_symlinks=False)
    else:
        raise SystemExit(
            f"STOP {src_entry}: unsupported file type (expected regular file, directory, or symlink)"
        )


def publish_pack(
    base: Path,
    part: Path,
    dst: Path,
    wm: Dict[str, str],
    cfg: Optional[Dict[str, Any]],
    built: Optional[Dict[str, Any]] = None,
    *,
    is_sharded: bool = True,
    table: Optional[Path] = None,
    report: Optional[Dict[str, Any]] = None,
    side_entries: Optional[Iterable[str]] = None,
) -> Dict[str, Any]:
    """Verify staged shards, write index/config/optional report, copy side entries, and commit `part` -> `dst`.

    Parameters:
      - `is_sharded`: False only for single-file `.safetensors` output from `quantize_hint4l.convert`.
      - `table`: external standalone PLE table dir (passed by `quantize_ple_ngram.cmd_assemble --table`).
      - `report`: freshly generated `hint4l_report.json` dict (`quantize_hint4l.convert`, `splice_trunk.build`).
                  When None, any `hint4l_report.json` in `base` is dropped (never copied stale).
      - `side_entries`: explicit entry names to copy from `base` (`quantize_hint4l.convert` passes
                        `AUX_COPY_ITEMS` so upstream HF `*.bin`/`original/*.pth` weights are not copied).
                        When None (all pack-to-pack callers), copies every entry in `base` including
                        dotfiles, subdirectories, and any non-indexed `.safetensors`, skipping only
                        `config.json`, `model.safetensors.index.json`, `hint4l_report.json`, indexed
                        shard files (from `base` and `wm`), and `part.name`/`dst.name`.
    """
    from format_records import pack_headers, write_format_records

    sorted_wm = dict(sorted(wm.items()))
    shards = sorted(set(sorted_wm.values()))
    hdrs_by_shard: Dict[str, Dict[str, Any]] = {}
    for sname in shards:
        sfile = part / sname
        hdr, _base = read_safetensors_header(sfile)
        hdrs_by_shard[sname] = hdr
        for k in hdr:
            if k == "__metadata__":
                continue
            if sorted_wm.get(k) != sname:
                raise SystemExit(
                    f"STOP {part}: staged shard {sname!r} contains unreferenced tensor {k!r} "
                    f"(weight_map has {sorted_wm.get(k)!r})"
                )
    total_size = 0
    for tname, sname in sorted_wm.items():
        meta = hdrs_by_shard[sname].get(tname)
        if meta is None:
            raise SystemExit(f"STOP {part}: weight_map tensor {tname!r} missing from staged shard {sname!r}")
        total_size += int(meta["data_offsets"][1]) - int(meta["data_offsets"][0])

    if is_sharded:
        index_obj = {"metadata": {"total_size": total_size}, "weight_map": sorted_wm}
        atomic_write_text(part / "model.safetensors.index.json", json.dumps(index_obj, indent=2) + "\n")

    written_cfg: Dict[str, Any] = {}
    if cfg is not None:
        written_cfg, _notes = write_format_records(cfg, pack_headers(part, sorted_wm), built, table)
        atomic_write_text(part / "config.json", json.dumps(written_cfg, indent=2, allow_nan=False) + "\n")

    if report is not None:
        atomic_write_text(part / "hint4l_report.json", json.dumps(report, indent=2) + "\n")

    if side_entries is not None:
        # Upstream HF checkpoints may hold relative symlinks inside subdirs (e.g. HF cache snapshots);
        # dereference directory symlinks (dir_symlinks=False) so copied subdirs never dangle.
        for name in side_entries:
            sp = base / name
            if sp.is_symlink() or sp.exists():
                _copy_entry(sp, part / name, dir_symlinks=False)
    else:
        base_idx = base / "model.safetensors.index.json"
        if not base_idx.is_file():
            raise SystemExit(f"STOP {base}: missing model.safetensors.index.json")
        try:
            base_idx_obj = json.loads(base_idx.read_text())
        except (OSError, ValueError) as exc:
            raise SystemExit(f"STOP {base_idx}: unreadable or invalid JSON ({exc})") from None
        if not isinstance(base_idx_obj, dict) or not isinstance(base_idx_obj.get("weight_map"), dict):
            raise SystemExit(f"STOP {base_idx}: missing or invalid weight_map object")
        base_shards = {str(v) for v in base_idx_obj["weight_map"].values()}
        skip = _PACK_MANAGED_FILES | {part.name, dst.name} | set(shards) | base_shards
        for p in sorted(base.iterdir()):
            if p.name in skip:
                continue
            _copy_entry(p, part / p.name, dir_symlinks=True)

    commit_pack_dir(part, dst)
    return written_cfg
