#!/usr/bin/env python3
"""job_memory_test.py [--rows N] [case ...]: the quantizer's memory owner (formats/job_memory.py) and the fixed-size GPU
loops, as behaviour tests on the real code paths. Box only (MLX Metal), never on the laptop.

  head-sweep  HINT8 GPTQ of a head-sized tensor (rows x 5,632, default 262,144 rows: NemoChonk's output.weight, the
              tensor that held m2 at 488 GiB on 2026-12-20) through gptq_hint8_rows_gpu with MLX's cache left at its
              default: MLX's active + cached memory, sampled every 10 ms, stays within BOUND (below). The sweep's own
              structure keeps it there, with no cache cap.
  head        the same tensor through round_tensor (the owner's path: the cache capped, emptied after the tensor):
              within BOUND, and MLX's cache is empty when round_tensor returns.
  cache       five tensors of different shapes and forms through round_tensor: MLX's cache limit is MLX_CACHE_LIMIT,
              the sampled cache never passes it (plus one buffer of the largest tensor), and it is empty when each
              round_tensor returns (checked while the caller still holds the outputs: an output can share an MLX
              buffer, which goes to the cache, within the cap, when the caller drops it).
  nocache     read_range (aligned and unaligned ranges), read_npy and sha256_file return the file's bytes and add no
              page of the file to the page cache (mincore, before and after), on a file written through F_NOCACHE.
              Writing an F_NOCACHE file whose length is not a whole number of pages leaves at most its last page
              cached (the partial page goes through the cache), so the file may start with that one page and no other.
  large       read_range of a range above 2 GiB (Darwin refuses one read that large): a 2.5 GiB sparse file with marked
              pages at the start, on each side of the 1 GiB and 2 GiB boundaries and at the end, written through
              F_NOCACHE; the whole file and an unaligned range over it read back byte-exact (the holes as zeros), and
              no page of the file is cached afterwards.
  builders    convert (quantize_hint4l.py), splice_trunk.py build and quantize_ple_ngram.py convert on tiny fixtures
              whose sources (safetensors shards, Hessians, the base pack) are rewritten through F_NOCACHE: no build
              adds a page of any source to the page cache; and convert with 1 GiB available is refused by name before its --dst
              exists.
  admit       admit refuses by name a declared peak that does not fit (peak + ADMIT_MARGIN > available, one byte over
              the edge) and a peak no box holds; at the edge it admits and sets MLX's memory limit to the peak.

BOUND = 8 x the tensor's f32 bytes + 24 x the K x K f32 Hessian (32 rows K + 96 K^2 bytes; 46.8 GiB for the head,
5.6 GiB at 16,384 rows), the call's working set: the weights' GPU copy for the scales and its |w|, the GPU copy, the
column gather, the processing-order copy, the errors, and the codes with their reorderings (a quarter each); the
Hessian's GPU copy, its symmetrized, damped and ordered copies, the flipped copy for the reversed factor, the recursive
inverse's quadrants at each level (cached between siblings), and R. job_memory.tensor_bill states the same working
set. The sweep before the fix needed about 965 GiB of cached buffers for the head; the sampler stops a run at BOUND (MLX's memory limit is set to 1.5 x BOUND as a
backstop), so a failing run never runs away.

Each case runs in its own process. Exit 0: every case passed."""
from __future__ import annotations

import ctypes
import fcntl
import hashlib
import io
import mmap
import os
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
QDIR = HERE.parent
sys.path.insert(0, str(QDIR))
sys.dont_write_bytecode = True

import numpy as np  # noqa: E402

HEAD_ROWS, HEAD_K = 262144, 5632
GiB = float(1 << 30)
FAILS = []


def case(name, ok, detail):
    print(f"{'PASS' if ok else 'FAIL'} {name}: {detail}", flush=True)
    if not ok:
        FAILS.append(name)


class OverBound(Exception):
    pass


class Sampler:
    """MLX's active and cached bytes every 10 ms (SIGALRM, between Python steps); raises OverBound in the running code
    when active + cache passes `bound`."""

    def __init__(self, bound=None):
        from formats.mlx_f32 import mx

        self.mx, self.bound = mx, bound
        self.peak_total = self.peak_cache = 0
        self.t0 = time.time()

    def sample(self, *_):
        a, c = self.mx.get_active_memory(), self.mx.get_cache_memory()
        self.peak_total, self.peak_cache = max(self.peak_total, a + c), max(self.peak_cache, c)
        if self.bound is not None and a + c > self.bound:
            signal.setitimer(signal.ITIMER_REAL, 0)
            raise OverBound(f"MLX active {a / GiB:.1f} GiB + cache {c / GiB:.1f} GiB = {(a + c) / GiB:.1f} GiB passed "
                            f"the bound {self.bound / GiB:.1f} GiB after {time.time() - self.t0:.1f} s; stopped")

    def __enter__(self):
        signal.signal(signal.SIGALRM, self.sample)
        signal.setitimer(signal.ITIMER_REAL, 0.01, 0.01)
        return self

    def __exit__(self, *exc):
        signal.setitimer(signal.ITIMER_REAL, 0)
        self.sample()  # last sample (raises nothing past the bound check if under it)
        return False


def head_inputs(rows: int, K: int = HEAD_K):
    rng = np.random.default_rng(20261220)
    W = np.empty((rows, K), dtype=np.float32)
    for r0 in range(0, rows, 16384):
        W[r0:r0 + 16384] = rng.standard_normal((min(16384, rows - r0), K), dtype=np.float32) * 0.02
    A = rng.standard_normal((K, 2 * K), dtype=np.float32)
    H = (A @ A.T) / np.float32(2 * K) + np.eye(K, dtype=np.float32) * np.float32(1e-3)
    return W, H


def bound_bytes(rows: int, K: int = HEAD_K) -> int:
    return 32 * rows * K + 96 * K * K


def head_case(name: str, rows: int, via_round_tensor: bool):
    from formats.mlx_f32 import mx
    import formats.gpu_lut as gl

    W, H = head_inputs(rows)
    bound = bound_bytes(rows)
    mx.set_memory_limit(int(1.5 * bound))  # the backstop behind the sampler
    mx.clear_cache()
    mx.reset_peak_memory()
    t = time.time()
    with Sampler(bound) as s:
        if via_round_tensor:
            q, sc = gl.round_tensor(W, H, gl.RoundForm("hint8", damp=0.01))
        else:
            q, sc = gl.gptq_hint8_rows_gpu(W, H, damp=0.01, actorder=True)
    secs = time.time() - t
    peak = mx.get_peak_memory()
    cache_after = mx.get_cache_memory()
    codes_ok = q.shape == (rows, HEAD_K) and q.dtype == np.int8 and int(np.abs(q).max()) > 0 and \
        np.isfinite(sc).all()
    ok = s.peak_total <= bound and peak <= bound and codes_ok and (cache_after == 0 or not via_round_tensor)
    case(name, ok, f"[{rows}, {HEAD_K}] HINT8 GPTQ in {secs:.1f} s: MLX active + cache peak {s.peak_total / GiB:.2f} GiB "
                   f"(cache peak {s.peak_cache / GiB:.2f} GiB), MLX peak (active) {peak / GiB:.2f} GiB, bound "
                   f"{bound / GiB:.2f} GiB; cache after {cache_after / GiB:.2f} GiB; codes sane {codes_ok}")


def head_sweep(rows):
    head_case("head-sweep", rows, False)


def head(rows):
    head_case("head", rows, True)


def cache(_rows):
    from formats.job_memory import MLX_CACHE_LIMIT
    from formats.mlx_f32 import mx
    import formats.gpu_lut as gl

    rng = np.random.default_rng(7)

    def spd(K):
        A = rng.standard_normal((K, K + 64), dtype=np.float32)
        return (A @ A.T) / np.float32(K + 64)

    def blocks(K):
        return np.stack([spd(256) for _ in range(K // 256)])

    tensors = [
        ("hint8 RTN [512, 1024]", rng.standard_normal((512, 1024), dtype=np.float32), None, gl.RoundForm("hint8")),
        ("hint8 GPTQ full [768, 2048]", rng.standard_normal((768, 2048), dtype=np.float32), spd(2048),
         gl.RoundForm("hint8", damp=0.01)),
        ("hint4 GPTQ blocks [640, 1536]", rng.standard_normal((640, 1536), dtype=np.float32), blocks(1536),
         gl.RoundForm("hint4", group_size=16)),
        ("hint4 GPTQ full [256, 2560]", rng.standard_normal((256, 2560), dtype=np.float32), spd(2560),
         gl.RoundForm("hint4", group_size=16)),
        ("hint8 RTN bank [4, 256, 1024]", rng.standard_normal((4, 256, 1024), dtype=np.float32), None,
         gl.RoundForm("hint8", stacked=True)),
    ]
    largest = max(t[1].nbytes for t in tensors)
    rows_out, ok = [], True
    with Sampler() as s:
        for label, w, h, form in tensors:
            out = gl.round_tensor(w * np.float32(0.02), h, form)
            after = mx.get_cache_memory()  # the outputs still held
            del out
            dropped = mx.get_cache_memory()
            rows_out.append(f"{label}: cache at return {after} B, after the outputs are dropped {dropped} B")
            ok &= after == 0
    limit = mx.set_cache_limit(MLX_CACHE_LIMIT)  # returns the limit in force
    ok &= limit == MLX_CACHE_LIMIT and s.peak_cache <= MLX_CACHE_LIMIT + largest
    case("cache", ok, f"cache limit in force {limit / GiB:.2f} GiB (want {MLX_CACHE_LIMIT / GiB:.2f}); sampled cache peak "
                      f"{s.peak_cache / GiB:.3f} GiB (bound: the limit + {largest / GiB:.3f} GiB); " + "; ".join(rows_out))


_LIBC = ctypes.CDLL(None, use_errno=True)
_LIBC.mincore.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_char_p]


def resident_pages(path) -> frozenset:
    """The indices of path's pages in the page cache (mincore on a private mapping, which faults nothing in)."""
    n = os.path.getsize(path)
    fd = os.open(str(path), os.O_RDONLY)
    try:
        mm = mmap.mmap(fd, n, access=mmap.ACCESS_COPY)
        buf = (ctypes.c_char * n).from_buffer(mm)
        vec = ctypes.create_string_buffer((n + mmap.PAGESIZE - 1) // mmap.PAGESIZE)
        if _LIBC.mincore(ctypes.addressof(buf), n, vec) != 0:
            raise OSError(ctypes.get_errno(), "mincore")
        del buf
        mm.close()
    finally:
        os.close(fd)
    return frozenset(i for i, b in enumerate(vec.raw) if b & 1)


def write_nocache(path, data: bytes):
    """data to path through an F_NOCACHE fd from a page-aligned buffer, so the file starts with no cached pages."""
    pad = -len(data) % mmap.PAGESIZE
    buf = mmap.mmap(-1, len(data) + pad)
    buf[:len(data)] = data
    fd = os.open(str(path), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
    try:
        fcntl.fcntl(fd, 48, 1)  # F_NOCACHE
        os.write(fd, buf)
        os.ftruncate(fd, len(data))
        os.fsync(fd)
    finally:
        os.close(fd)


def nocache(_rows):
    from formats.job_memory import read_npy, read_range, sha256_file

    rng = np.random.default_rng(11)
    data = rng.integers(0, 256, (64 << 20) + 12345, dtype=np.uint8).tobytes()
    arr = rng.standard_normal((1000, 777), dtype=np.float32)
    npy = io.BytesIO()
    np.save(npy, arr)
    out = {}
    with tempfile.TemporaryDirectory(prefix="jm_nocache_") as td:
        p, q = Path(td) / "src.bin", Path(td) / "a.npy"
        write_nocache(p, data)
        write_nocache(q, npy.getvalue())
        # a file of whole pages, written the same way: none cached shows that mincore itself faults nothing in and
        # that only a partial last page stays
        wp = Path(td) / "whole-pages.bin"
        write_nocache(wp, data[:16 * mmap.PAGESIZE])
        whole = resident_pages(wp)
        before = (resident_pages(p), resident_pages(q))
        n = len(data)
        out["unaligned"] = bytes(read_range(p, 12345, 1 << 20)) == data[12345:12345 + (1 << 20)]
        out["tail"] = bytes(read_range(p, n - 777, 777)) == data[n - 777:]
        out["whole"] = bytes(read_range(p, 0, n)) == data
        out["npy"] = np.array_equal(read_npy(q), arr)
        out["sha256"] = sha256_file(p) == hashlib.sha256(data).hexdigest()
        last = tuple((f.stat().st_size - 1) // mmap.PAGESIZE for f in (p, q))
        after = (resident_pages(p), resident_pages(q))
    ok = not whole and all(b0 <= {l} for b0, l in zip(before, last)) and all(out.values()) and \
        all(a0 <= b0 for a0, b0 in zip(after, before))
    case("nocache", ok, f"whole-page file cached pages {sorted(whole)}; "
                        f"cached page indices before (file, npy) {[sorted(x) for x in before]} (last pages {last}), "
                        f"after the reads {[sorted(x) for x in after]}; bytes equal {out}")


def large(_rows):
    from formats.job_memory import read_range

    G = 1 << 30
    size = 5 * G // 2
    pg = mmap.PAGESIZE
    marks = [0, G - pg, G, 2 * G - pg, 2 * G, size - pg]
    rng = np.random.default_rng(13)
    pages = {o: rng.integers(1, 256, pg, dtype=np.uint8).tobytes() for o in marks}
    res = {}
    with tempfile.TemporaryDirectory(prefix="jm_large_") as td:
        f = Path(td) / "sparse.bin"
        fd = os.open(str(f), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
        try:
            fcntl.fcntl(fd, 48, 1)  # F_NOCACHE
            os.ftruncate(fd, size)  # sparse: the holes read as zeros
            buf = mmap.mmap(-1, pg)
            for o, data in pages.items():
                buf[:] = data
                os.pwrite(fd, buf, o)
            os.fsync(fd)
        finally:
            os.close(fd)
        before = resident_pages(f)
        hole = 3 * G // 2
        whole = read_range(f, 0, size)
        res["whole: marked pages"] = all(bytes(whole[o:o + pg]) == d for o, d in pages.items())
        res["whole: a hole is zeros"] = bytes(whole[hole:hole + pg]) == bytes(pg)
        res["whole: length"] = len(whole) == size
        del whole
        off = 12345
        part = read_range(f, off, size - off - 777)
        res["unaligned: marked pages"] = all(
            bytes(part[max(o - off, 0):o - off + pg]) == d[max(off - o, 0):] for o, d in pages.items() if o != size - pg)
        res["unaligned: last bytes"] = bytes(part[-(pg - 777):]) == pages[size - pg][:pg - 777]
        res["unaligned: length"] = len(part) == size - off - 777
        del part
        after = resident_pages(f)
    ok = not before and all(res.values()) and not after
    case("large", ok, f"{size / G:.1f} GiB file: cached pages before {len(before)}, after {len(after)}; {res}")


def builders(_rows):
    import formats.job_memory as jm
    import quantize_hint4l as qh
    import quantize_ple_ngram as qp
    import splice_trunk as sp
    from tests import standard_recipe_test as srt
    from tests.round_tensor_test import ngram_source

    def renew(paths):
        """Each file rewritten through F_NOCACHE (a new inode), so it starts with at most its last page cached."""
        for f in paths:
            tmp = f.with_name(f.name + ".nocache")
            write_nocache(tmp, f.read_bytes())
            os.replace(tmp, f)

    def cached(paths):
        return {f.name: resident_pages(f) for f in paths}

    def added(before, after):
        """Pages a build added to the cache, per source file."""
        return {k: sorted(after[k] - before.get(k, frozenset())) for k in after if after[k] - before.get(k, frozenset())}

    def tail_only(paths):
        """Files with a cached page other than their last (the F_NOCACHE write's partial page)."""
        return {f.name: sorted(resident_pages(f)) for f in paths
                if not resident_pages(f) <= {(f.stat().st_size - 1) // mmap.PAGESIZE}}

    res = {}
    with tempfile.TemporaryDirectory(prefix="jm_builders_") as td:
        root = Path(td)
        src, h1 = srt.recipe_inputs(root)
        srcs = sorted(src.glob("*.safetensors")) + sorted(h1.glob("*.np[yz]"))
        renew(srcs)
        before = cached(srcs)
        res["sources cached beyond the last page"] = tail_only(srcs)
        res["convert rc"] = qh.main(["--src", str(src), "--dst", str(root / "pack"), "--hessians", str(h1)])
        res["convert added"] = added(before, cached(srcs))
        res["base rc"] = qh.main(["--src", str(src), "--dst", str(root / "base"), "--no-hessians",
                                  "--expert-format", "raw"])
        base = sorted((root / "base").glob("*.safetensors"))
        renew(base + srcs)
        before = cached(base + srcs)
        res["splice rc"] = sp.main(["build", "--base", str(root / "base"), "--src", str(src), "--hessians", str(h1),
                                    "--dst", str(root / "spliced")])
        res["splice added"] = added(before, cached(base + srcs))
        (root / "ng").mkdir()
        nsrc, _ = ngram_source(root / "ng")
        nfiles = sorted(nsrc.glob("*.safetensors"))
        renew(nfiles)
        before = cached(nfiles)
        res["ngram rc"] = qp.main(["convert", "--src", str(nsrc), "--out", str(root / "art"), "--format", "hint4l"])
        res["ngram added"] = added(before, cached(nfiles))
        jm.available_bytes = lambda: 1 << 30
        try:
            qh.main(["--src", str(src), "--dst", str(root / "refused"), "--hessians", str(h1)])
            res["convert at 1 GiB refused"] = "not refused"
        except MemoryError as e:
            res["convert at 1 GiB refused"] = "Refused" in str(e) and str(e).startswith("convert")
        res["refused dst absent"] = not (root / "refused").exists()
    ok = res["sources cached beyond the last page"] == {} and all(
        res[k] == 0 for k in ("convert rc", "base rc", "splice rc", "ngram rc")) and all(
        res[k] == {} for k in ("convert added", "splice added", "ngram added")) and \
        res["convert at 1 GiB refused"] is True and res["refused dst absent"]
    case("builders", ok, str(res))


def admit(_rows):
    from formats.job_memory import ADMIT_MARGIN, admit as admit_job
    from formats.mlx_f32 import mx

    avail = 100 << 30
    edge = avail - ADMIT_MARGIN
    res = {}
    admit_job(edge, "edge job", available=avail)
    res["edge admitted, MLX memory limit = peak"] = mx.set_memory_limit(edge) == edge
    for what, peak, av in (("one-byte-over job", edge + 1, avail), ("box-sized job", 1 << 50, None)):
        try:
            admit_job(peak, what, available=av)
            res[f"{what} refused"] = False
        except MemoryError as e:
            res[f"{what} refused"] = str(e).startswith(what) and "Refused" in str(e)
    case("admit", all(res.values()), str(res))


CASES = {"head-sweep": head_sweep, "head": head, "cache": cache, "nocache": nocache, "large": large,
         "builders": builders, "admit": admit}


def main(argv):
    rows = HEAD_ROWS
    if argv[:1] == ["--rows"]:
        rows, argv = int(argv[1]), argv[2:]
    if argv[:1] == ["--in-process"]:
        name = argv[1]
        try:
            CASES[name](rows)
        except BaseException as e:  # noqa: BLE001 (a case that cannot run is a failed case)
            case(name, False, f"{type(e).__name__}: {str(e)[:400]}")
        return 1 if FAILS else 0
    names = argv or list(CASES)
    for name in names:
        if name not in CASES:
            raise SystemExit(f"unknown case {name}; cases: {', '.join(CASES)}")
        r = subprocess.run([sys.executable, "-I", "-B", str(Path(__file__).resolve()), "--rows", str(rows),
                            "--in-process", name])
        if r.returncode != 0:
            FAILS.append(name)
    print(f"job_memory_test: {'ALL PASS' if not FAILS else 'FAILED: ' + ', '.join(FAILS)}", flush=True)
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
