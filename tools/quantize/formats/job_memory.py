"""The quantizer's memory owner, for every pack builder (convert, splice_trunk, quantize_ple_ngram) and round_tensor.

A GPU quantization job on a high-memory Mac hung it (a watchdog panic, 2026-12-20) after its rounding: MLX's buffer cache was left
at its default limit (about 486 GB on a 512 GB Mac), holding freed buffers of hundreds of tensor shapes, and plain
reads of the source safetensors filled the page cache. Three rules, one place:

- MLX's buffer cache is capped at MLX_CACHE_LIMIT (configure_mlx) and emptied after every tensor (after_tensor;
  round_tensor runs both, so every caller gets them).
- Every source tensor, Hessian and hashed file is read with no page cache (read_range, read_npy, sha256_file): an fd
  with F_NOCACHE and reads of whole pages into a page-aligned buffer. On Darwin only that form bypasses the cache: an
  F_NOCACHE read into an ordinary buffer still leaves the pages resident (measured on an M5 Max, 2026-12-20).
- A job declares its peak at start (the largest tensor's working set plus ADMIT_MARGIN) and admit refuses it by name
  when available system memory cannot hold it, before anything is read or written; an admitted job's MLX memory
  limit is set to its peak.
- No GPU loop allocates a buffer per step whose size changes step by step (the shrinking trailing update of the
  chunked sweeps, which left MLX a new size each time and filled ~488 GiB on a 512 GiB Apple Silicon host): the sweeps and CD rounds of gpu_lut
  are left-looking over fixed-size blocks.
"""
from __future__ import annotations

import fcntl
import hashlib
import io
import mmap
import os
import subprocess
import sys
from pathlib import Path
from typing import Optional, Sequence, Tuple

import numpy as np

from .mlx_f32 import mx

MLX_CACHE_LIMIT = 2 << 30  # bytes of freed MLX buffers kept for reuse between kernels of one tensor
ADMIT_MARGIN = 16 << 30  # the margin over a job's declared working set (the OS, the Python heap, the writer's buffers)
PAGE = mmap.PAGESIZE
F_NOCACHE = getattr(fcntl, "F_NOCACHE", 48)  # Darwin's fcntl command; Python exposes it on macOS
HASH_CHUNK = 64 << 20
READ_PIECE = 1 << 30  # bytes per read: whole pages, under Darwin's 2 GiB limit for one read

_CONFIGURED = [False]


# ── MLX's buffer cache ──


def configure_mlx() -> None:
    """Cap MLX's buffer cache at MLX_CACHE_LIMIT, once per process (the default keeps nearly all of memory)."""
    if not _CONFIGURED[0] and mx is not None:
        mx.set_cache_limit(MLX_CACHE_LIMIT)
        _CONFIGURED[0] = True


def after_tensor() -> None:
    """Return MLX's freed buffers after one tensor's rounding."""
    if mx is not None:
        mx.clear_cache()


# ── reads with no page cache ──


def _open_nocache(path) -> int:
    fd = os.open(str(path), os.O_RDONLY)
    if sys.platform == "darwin":
        fcntl.fcntl(fd, F_NOCACHE, 1)
    return fd


def read_range(path, offset: int, nbytes: int) -> memoryview:
    """nbytes of path from offset, read with no page cache: the covering whole pages into a page-aligned anonymous
    buffer through an F_NOCACHE fd, in reads of at most READ_PIECE bytes (Darwin refuses one read above 2 GiB with
    EINVAL), each continuing where the last one ended until the range is complete. Returns a memoryview of exactly
    the asked bytes (it keeps the buffer alive); raises EOFError naming the file when it ends before the range."""
    if nbytes <= 0:
        return memoryview(b"")
    a0 = (offset // PAGE) * PAGE
    a1 = -(-(offset + nbytes) // PAGE) * PAGE
    need = (offset + nbytes) - a0
    buf = mmap.mmap(-1, a1 - a0)
    fd = _open_nocache(path)
    try:
        got, view = 0, memoryview(buf)
        while got < need:
            n = os.preadv(fd, [view[got:got + min(READ_PIECE, (a1 - a0) - got)]], a0 + got)
            if n <= 0:
                break
            got += n
    finally:
        os.close(fd)
    if got < need:
        raise EOFError(f"{path}: {nbytes} bytes at {offset} run past the end of the file ({got - (offset - a0)} read)")
    return memoryview(buf)[offset - a0: offset - a0 + nbytes]


def read_file(path) -> memoryview:
    return read_range(path, 0, os.path.getsize(path))


def read_npy(path) -> np.ndarray:
    """A .npy (or .npz: its first array, or "H") read with no page cache; .npy without a copy."""
    raw = read_file(path)
    if str(path).endswith(".npz"):
        z = np.load(io.BytesIO(raw))
        return z["H"] if "H" in z.files else z[z.files[0]]
    f = io.BytesIO(raw[:4096].tobytes() if len(raw) > 4096 else raw.tobytes())
    major, _minor = np.lib.format.read_magic(f)
    shape, fortran, dtype = (np.lib.format.read_array_header_1_0 if major == 1 else np.lib.format.read_array_header_2_0)(f)
    count = int(np.prod(shape)) if shape else 1
    a = np.frombuffer(raw, dtype=dtype, count=count, offset=f.tell())
    return a.reshape(shape, order="F" if fortran else "C")


SAFETENSORS_DTYPE_BYTES = {
    "BOOL": 1,
    "U8": 1,
    "I8": 1,
    "F8_E4M3": 1,
    "F8_E5M2": 1,
    "U16": 2,
    "I16": 2,
    "F16": 2,
    "BF16": 2,
    "U32": 4,
    "I32": 4,
    "F32": 4,
    "U64": 8,
    "I64": 8,
    "F64": 8,
}


def read_safetensors_header(path) -> Tuple[dict, int]:
    """(header, data base offset) of a safetensors file, read with no page cache.

    Always strict: verifies file bounds, header JSON structure, known safetensors dtypes,
    non-negative integer shapes, offset bounds inside the file payload, and exact byte length
    `o1 - o0 == prod(shape) * dtype_size` for every tensor. Refuses any violation by file and
    tensor name.
    """
    import json
    import math
    import struct

    p = Path(path)
    try:
        file_size = os.path.getsize(p)
    except OSError as exc:
        raise SystemExit(f"STOP {p}: cannot stat safetensors file ({exc})") from None
    if file_size < 8:
        raise SystemExit(f"STOP {p}: truncated safetensors file ({file_size} bytes, need >= 8)")
    n = struct.unpack("<Q", read_range(p, 0, 8))[0]
    base = 8 + n
    if base > file_size:
        raise SystemExit(f"STOP {p}: truncated safetensors header (header ends at {base}, file size {file_size})")
    try:
        hdr = json.loads(bytes(read_range(p, 8, n)))
    except ValueError as exc:
        raise SystemExit(f"STOP {p}: invalid safetensors JSON header ({exc})") from None
    if not isinstance(hdr, dict):
        raise SystemExit(f"STOP {p}: safetensors header must be a JSON object")
    data_bytes = file_size - base
    for name, info in hdr.items():
        if name == "__metadata__":
            continue
        if not isinstance(info, dict):
            raise SystemExit(f"STOP {p}: tensor {name!r} header entry must be an object")
        dt = info.get("dtype")
        if dt not in SAFETENSORS_DTYPE_BYTES:
            raise SystemExit(f"STOP {p}: tensor {name!r} has unknown dtype {dt!r}")
        sh = info.get("shape")
        if not isinstance(sh, list) or any(not isinstance(d, int) or isinstance(d, bool) or d < 0 for d in sh):
            raise SystemExit(f"STOP {p}: tensor {name!r} has invalid shape {sh!r}")
        offs = info.get("data_offsets")
        if not isinstance(offs, list) or len(offs) != 2 or any(not isinstance(o, int) or isinstance(o, bool) for o in offs):
            raise SystemExit(f"STOP {p}: tensor {name!r} has invalid data_offsets {offs!r}")
        o0, o1 = offs
        if o0 < 0 or o1 < o0 or o1 > data_bytes:
            raise SystemExit(
                f"STOP {p}: truncated or out-of-bounds tensor {name!r} offsets [{o0}, {o1}) "
                f"for payload size {data_bytes} bytes"
            )
        want = math.prod(sh) * SAFETENSORS_DTYPE_BYTES[dt]
        if (o1 - o0) != want:
            raise SystemExit(
                f"STOP {p}: tensor {name!r} byte length {o1 - o0} does not match "
                f"{dt} shape {sh} (expected {want} bytes)"
            )
    return hdr, base


def sha256_file(path) -> str:
    h = hashlib.sha256()
    size = os.path.getsize(path)
    for o in range(0, size, HASH_CHUNK):
        h.update(read_range(path, o, min(HASH_CHUNK, size - o)))
    return h.hexdigest()


# ── admission ──


def available_bytes() -> int:
    """Memory a job may use now: Darwin's free + inactive + speculative + purgeable pages (vm_stat), and no more than
    MLX's recommended GPU working set."""
    if sys.platform == "darwin":
        out = subprocess.run(["/usr/bin/vm_stat"], capture_output=True, text=True, check=True).stdout
        page = int(out.split("page size of ")[1].split(" ")[0])
        pages = {}
        for line in out.splitlines()[1:]:
            if ":" in line:
                k, v = line.split(":", 1)
                pages[k.strip().strip('"')] = int(v.strip().rstrip(".") or 0)
        avail = page * sum(pages.get(k, 0) for k in ("Pages free", "Pages inactive", "Pages speculative",
                                                      "Pages purgeable"))
    else:
        avail = os.sysconf("SC_AVPHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
    if mx is not None and mx.metal.is_available():
        avail = min(avail, int(mx.device_info()["max_recommended_working_set_size"]))
    return int(avail)


def tensor_bill(shape: Sequence[int], hessian_k: Optional[int] = None, experts_at_once: int = 1) -> int:
    """One tensor's GPU working set, an upper estimate: its f32 weights eight times over (the scale pass's copy and its
    |w|, the GPU copy, the column gather, the processing-order copy, the errors, the codes with their reorderings) and,
    when it rounds with a Hessian, the K x K f32 Hessian 24 times over (its GPU copy, the symmetrized, damped and
    ordered copies, the flipped copy for the reversed factor, the recursive inverse's quadrants at each level, R) per
    expert rounded at once, and MLX's cache. tests/job_memory_test.py holds the head's HINT8 GPTQ to this bound."""
    n = int(np.prod(shape))
    bill = 32 * n + MLX_CACHE_LIMIT
    if hessian_k is not None:
        bill += 96 * int(hessian_k) ** 2 * max(1, int(experts_at_once))
    return bill


def admit(peak_bytes: int, what: str, available: Optional[int] = None) -> int:
    """Refuse a job whose declared peak (plus ADMIT_MARGIN) the machine cannot hold now, by name, before it reads or
    writes anything. Returns the available bytes it was checked against."""
    avail = available_bytes() if available is None else int(available)
    need = int(peak_bytes) + ADMIT_MARGIN
    if need > avail:
        raise MemoryError(f"{what}: needs {need / 2**30:.1f} GiB (its peak {peak_bytes / 2**30:.1f} GiB + "
                          f"{ADMIT_MARGIN / 2**30:.0f} GiB margin), {avail / 2**30:.1f} GiB available. Refused: "
                          "free memory on this machine or quantize a smaller tensor set")
    configure_mlx()
    if mx is not None:
        # MLX's memory guideline at the declared bill (default 1.5 x the recommended working set): MLX frees its cache
        # and waits rather than grow past it, so it never approaches the wired ceiling
        mx.set_memory_limit(max(int(peak_bytes), MLX_CACHE_LIMIT))
    print(f"[memory] {what}: peak {peak_bytes / 2**30:.1f} GiB + {ADMIT_MARGIN / 2**30:.0f} GiB margin admitted "
          f"({avail / 2**30:.1f} GiB available); MLX memory limit {max(int(peak_bytes), MLX_CACHE_LIMIT) / 2**30:.1f} GiB, "
          f"cache capped at {MLX_CACHE_LIMIT / 2**30:.0f} GiB", flush=True)
    return avail


def files_bytes(paths: Sequence[Path]) -> int:
    return max((os.path.getsize(p) for p in paths), default=0)
