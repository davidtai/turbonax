"""The HINT pack spec on the quantizer side, numpy only.

The rules follow TurboNAX's host oracle (`src/w8a8/w8a8_block_f64.zig`) and the format pages docs/formats/hint8.md
and docs/formats/hint4.md:

- rotation `splitmix64-fwht` at block h: signs of the global column index, radix-2 FWHT inside each h block
  (butterflies on bits 0 .. log2 h - 1), one multiply by the f32 nearest 1/sqrt(h) (`w8a8_block_f64.rotateRow`);
- HINT8 block b = `Format.hint8(K)` (256 when 256 | K and K > 256, else the largest power of two up to 256 dividing
  K, at least 32; K == b is the row form) and the F quantizer (`quantGroupF`: s = max(amax / 127, 1e-20) in f32,
  q = clamp(rint(x * (1 / s)), -127, 127));
- HINT4XL block = 256 when 256 | K, else 128;
- names and layouts: linears keep `<base>.weight` with 1-D `.scales` (HINT8: block-major [K/b][N]; HINT4XL:
  row-major [N][K/b]) and 1-D row-major `.mscales` [N][K/16]; routed banks store `<bank>.codes` with `.scales`
  [E, N, K/b] and `.mscales` [E, N, K/16];
- the `quantization_config` block and the source guard: every arm is made from the 16-bit
  checkpoint, so already-quantized input is refused by name.
"""

from __future__ import annotations

import json
import re
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Collection, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

QUANT_METHOD = "hint"
BLOCK_VERSION = 1
BLOCK_VERSION_V2 = 2
PAGE_BYTES = 16384
MIN_RECORD_ALIGN = 4096
SEGMENT_ALIGN = 64
PAD_PREFIX = "__pad__."
STREAMING_FORMAT_V2 = "hint-packed-streaming-v2"
ROTATION = "splitmix64-fwht"
LUT_ID = "g16-m8-v1"
# sha256 of the 4,096 bytes of the HINT4XL table (docs/formats/hint4.md, "The lookup tables").
LUT_TABLE_SHA256 = "5cce5a5b38e18face23b78ce6d3c4cdc6789b6e736924a7b72293bfc9fdccafc"

HINT_DTYPE_BYTES: Dict[str, int] = {
    "I8": 1,
    "U8": 1,
    "BOOL": 1,
    "F8_E4M3": 1,
    "F8_E5M2": 1,
    "I16": 2,
    "U16": 2,
    "F16": 2,
    "BF16": 2,
    "I32": 4,
    "U32": 4,
    "F32": 4,
    "I64": 8,
    "U64": 8,
    "F64": 8,
}

HINT_DTYPE_NP: Dict[str, Any] = {
    "I8": np.int8,
    "U8": np.uint8,
    "U16": np.uint16,
    "I16": np.int16,
    "BF16": np.uint16,
    "F16": np.float16,
    "I32": np.int32,
    "U32": np.uint32,
    "F32": np.float32,
    "I64": np.int64,
    "U64": np.uint64,
    "F64": np.float64,
}

MAX_I8 = np.float32(127.0)
# TurboNAX `scale_floor` (0x1E3CE508, the f32 nearest 1e-20).
SCALE_FLOOR = np.frombuffer(np.uint32(0x1E3CE508).tobytes(), dtype=np.float32)[0]

# The f32 nearest 1/sqrt(h) (`w8a8_block_f64.invSqrt`), by bits.
_INV_SQRT_BITS = {32: 0x3E3504F3, 64: 0x3E000000, 128: 0x3DB504F3, 256: 0x3D800000}

FORMATS = ("hint8", "hint4l-m8")


class SpecError(ValueError):
    """A tensor, recipe or source the spec refuses, by name."""


def inv_sqrt_f32(h: int) -> np.float32:
    if h not in _INV_SQRT_BITS:
        raise SpecError(f"rotation block h={h} is not one of 32, 64, 128, 256")
    return np.frombuffer(np.uint32(_INV_SQRT_BITS[h]).tobytes(), dtype=np.float32)[0]


def max_had(k: int) -> Optional[int]:
    """Largest power of two in 32 .. 256 dividing k (`w8a8_block_f64.maxHad`)."""
    if k < 32:
        return None
    tz = min((k & -k).bit_length() - 1, 8)
    h = 1 << tz
    return h if h >= 32 else None


def hint8_block(k: int) -> Optional[int]:
    """HINT8's block at inner width k (K itself for the row form), or None."""
    return max_had(k)


def hint4l_block(k: int) -> Optional[int]:
    if k <= 0:
        return None
    if k % 256 == 0:
        return 256
    if k % 128 == 0:
        return 128
    return None


def block_of(fmt: str, k: int) -> int:
    b = hint8_block(k) if fmt == "hint8" else hint4l_block(k)
    if b is None:
        raise SpecError(f"{fmt} has no block for K={k}")
    return b


_SIGN_CACHE: Dict[int, np.ndarray] = {}


def splitmix64_signs(n: int) -> np.ndarray:
    """f32 +1 / -1 per global column index: +1 when splitmix64(k) is even."""
    if n not in _SIGN_CACHE:
        k = np.arange(n, dtype=np.uint64)
        z = k + np.uint64(0x9E3779B97F4A7C15)
        z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        z = z ^ (z >> np.uint64(31))
        _SIGN_CACHE[n] = np.where((z & np.uint64(1)) == 0, 1.0, -1.0).astype(np.float32)
    return _SIGN_CACHE[n]


def rotate_h_f32(w: np.ndarray, h: int) -> np.ndarray:
    """H<h> over the last axis of `w` (any leading shape), in f32, bit for bit as `w8a8_block_f64.rotateRow`."""
    k = w.shape[-1]
    if k % h != 0:
        raise SpecError(f"K={k} is not a multiple of the rotation block {h}")
    lead = w.shape[:-1]
    rows = int(np.prod(lead)) if lead else 1
    nb = k // h
    v = (np.asarray(w, dtype=np.float32).reshape(rows, k) * splitmix64_signs(k)).reshape(rows, nb, h)
    bit = 1
    while bit < h:
        pairs = h // (2 * bit)
        vr = v.reshape(rows, nb, pairs, 2, bit)
        p = vr[..., 0, :]
        r = vr[..., 1, :]
        v = np.stack((p + r, p - r), axis=-2).reshape(rows, nb, h)
        bit <<= 1
    return (v * inv_sqrt_f32(h)).reshape(*lead, k) if lead else (v * inv_sqrt_f32(h)).reshape(k)


def quantize_hint8_rows(rot: np.ndarray, b: int) -> Tuple[np.ndarray, np.ndarray]:
    """F on rotated rows [rows, K] at block b: codes [rows, K] int8, scales [rows, K/b] f32 (row-major)."""
    rows, k = rot.shape
    blk = np.asarray(rot, dtype=np.float32).reshape(rows, k // b, b)
    amax = np.max(np.abs(blk), axis=-1)
    s = np.maximum(amax / MAX_I8, SCALE_FLOOR).astype(np.float32)
    inv = (np.float32(1.0) / s).astype(np.float32)
    q = np.clip(np.rint(blk * inv[..., None]), -MAX_I8, MAX_I8).astype(np.int8).reshape(rows, k)
    return q, s


# ── layouts ──


def stored_weight_key(tensor_name: str) -> str:
    """The key a quantized tensor's codes are stored under: a linear `<x>.weight` keeps its name; a stacked expert bank,
    named `<bank>` in the source (no `.weight`), is stored as `<bank>.weight`. The one owner: quantize_hint4l.py names its
    output by it, and its hint8_rounding record names source tensors, so every reader maps a record name through it."""
    return tensor_name if tensor_name.endswith(".weight") else f"{tensor_name}.weight"


@dataclass
class Packed:
    """One quantized tensor's stored parts: (key, safetensors dtype, shape, bytes)."""

    entries: List[Tuple[str, str, List[int], bytes]]
    form: str
    k: int
    b: int


def pack_hint8(base: str, rot: np.ndarray, bank: bool) -> Tuple[Packed, np.ndarray]:
    """HINT8 of rotated `rot` ([N, K] linear or [E, N, K] bank); also returns the dequantized rotated values."""
    k = rot.shape[-1]
    b = block_of("hint8", k)
    rows = rot.reshape(-1, k)
    q, s = quantize_hint8_rows(rows, b)
    deq = (q.astype(np.float32).reshape(-1, k // b, b) * s[..., None]).reshape(rot.shape)
    nb = k // b
    if bank:
        e, n, _ = rot.shape
        entries = [
            (f"{base}.codes", "I8", [e, n, k], q.tobytes()),
            (f"{base}.scales", "F32", [e, n, nb], np.ascontiguousarray(s).tobytes()),
        ]
    else:
        n = rot.shape[0]
        # Block-major [K/b][N], stored 1-D (N values in the row form).
        s_bm = np.ascontiguousarray(s.T).reshape(-1)
        entries = [
            (f"{base}.weight", "I8", [n, k], q.tobytes()),
            (f"{base}.scales", "F32", [int(s_bm.size)], s_bm.tobytes()),
        ]
    return Packed(entries, "I8-H{0}-RF".format(b) if nb == 1 else f"I8-H{b}-B{b}F", k, b), deq


def lut_decode(codes: np.ndarray, mscales: np.ndarray, scales: np.ndarray, lut: np.ndarray, b: int) -> Tuple[np.ndarray, np.ndarray]:
    """HINT4XL decode of row-major parts: codes [rows, K/2] u8, mscales [rows, K/16] u8, scales [rows, K/b] f32 ->
    (q [rows, K] int8, w_rot [rows, K] f32)."""
    rows = codes.shape[0]
    k = codes.shape[1] * 2
    idx = np.empty((rows, k), dtype=np.uint8)
    idx[:, 0::2] = codes & 0xF
    idx[:, 1::2] = codes >> 4
    m_full = np.repeat(mscales, 16, axis=1)
    q = lut[m_full.astype(np.int64), idx.astype(np.int64)].astype(np.int8)
    w = (q.astype(np.float32).reshape(rows, k // b, b) * scales.reshape(rows, k // b, 1)).reshape(rows, k)
    return q, w


def layout_hint4l(base: str, codes: np.ndarray, mscales: np.ndarray, scales: np.ndarray, shape: List[int], bank: bool, b: int) -> Packed:
    """HINT4XL parts, row-major per row ([rows, K/2], [rows, K/16], [rows, K/b]) to their stored keys."""
    k = shape[-1]
    if bank:
        e, n, _ = shape
        entries = [
            (f"{base}.codes", "U8", [e, n, k // 2], np.ascontiguousarray(codes).tobytes()),
            (f"{base}.mscales", "U8", [e, n, k // 16], np.ascontiguousarray(mscales).tobytes()),
            (f"{base}.scales", "F32", [e, n, k // b], np.ascontiguousarray(scales, dtype=np.float32).tobytes()),
        ]
    else:
        n = shape[0]
        entries = [
            (f"{base}.weight", "U8", [n, k // 2], np.ascontiguousarray(codes).tobytes()),
            (f"{base}.mscales", "U8", [n * (k // 16)], np.ascontiguousarray(mscales).tobytes()),
            (f"{base}.scales", "F32", [n * (k // b)], np.ascontiguousarray(scales, dtype=np.float32).tobytes()),
        ]
    return Packed(entries, f"L4G16M8-H{b}-B{b}F", k, b)


# ── recipes ──


@dataclass
class Rule:
    pattern: re.Pattern
    fmt: str


@dataclass
class Recipe:
    recipe_id: str
    model: str
    revision: str
    arm: str
    lut: Optional[str]
    rules: List[Rule]
    renames: List[Tuple[re.Pattern, str]]

    def classify(self, name: str) -> Optional[str]:
        """The first matching rule's format, or None (the tensor is copied as stored)."""
        for r in self.rules:
            if r.pattern.search(name):
                return r.fmt
        return None

    def out_base(self, name: str) -> Tuple[str, bool]:
        """(stored base, is a routed bank): `<x>.weight` linears keep `<x>`; a 3-D tensor without `.weight` is a bank,
        renamed by the arm's rename rules (e.g. `mlp.experts.` -> `mlp.switch_mlp.`)."""
        if name.endswith(".weight"):
            return name[: -len(".weight")], False
        base = name
        for pat, rep in self.renames:
            base = pat.sub(rep, base)
        return base, True


def load_recipe(path: Path, arm: str) -> Recipe:
    doc = json.loads(Path(path).read_text())
    arms = doc.get("arms") or {}
    if arm not in arms:
        raise SpecError(f"recipe {path} has no arm {arm!r} (arms: {', '.join(sorted(arms))})")
    a = arms[arm]
    rules = []
    for r in a.get("rules", []):
        if r.get("format") not in FORMATS:
            raise SpecError(f"recipe {path} arm {arm}: format {r.get('format')!r} is not one of {FORMATS}")
        rules.append(Rule(re.compile(r["match"]), r["format"]))
    renames = [(re.compile(x["match"]), x["replace"]) for x in a.get("rename", doc.get("rename", []))]
    lut = a.get("lut")
    uses_l4 = any(r.fmt == "hint4l-m8" for r in rules)
    if uses_l4 and lut != LUT_ID:
        raise SpecError(f"recipe {path} arm {arm}: HINT4XL rules need \"lut\": \"{LUT_ID}\" (got {lut!r})")
    if not uses_l4 and lut is not None:
        raise SpecError(f"recipe {path} arm {arm}: names a LUT but has no HINT4XL rule")
    rid = f"{doc.get('id', Path(path).stem)}:{arm}"
    return Recipe(rid, doc.get("model", ""), doc.get("revision", ""), arm, lut, rules, renames)


# ── source guard ──

_QUANT_CONFIG_KEYS = ("quantization_config", "quantization", "expert_quant", "hint4l_quant", "hint8_quant")
_QUANT_PART_SUFFIXES = (".scales", ".mscales", ".biases", ".codes", ".mbiases")
_FLOAT_DTYPES = ("BF16", "F16", "F32")


def check_source_config(cfg: Dict[str, Any]) -> None:
    """Refuse a source whose config.json says it is already quantized."""
    for key in _QUANT_CONFIG_KEYS:
        if key in cfg:
            raise SpecError(f"the source config.json has {key!r}: it is already quantized; quantize from the 16-bit checkpoint")
    tc = cfg.get("text_config")
    if isinstance(tc, dict):
        for key in _QUANT_CONFIG_KEYS:
            if key in tc:
                raise SpecError(f"the source config.json text_config has {key!r}: it is already quantized")


def check_source_tensor(name: str, dtype: str, fmt: Optional[str]) -> None:
    """Refuse an already-quantized tensor: any I8 or U8 tensor, any quantization companion, and a rule-matched tensor
    that is not 16- or 32-bit float."""
    if dtype in ("I8", "U8"):
        raise SpecError(f"{name} is {dtype}: the source holds quantized weights; quantize from the 16-bit checkpoint")
    if name.endswith(_QUANT_PART_SUFFIXES):
        raise SpecError(f"{name} is a quantization part: the source is already quantized")
    if fmt is not None and dtype not in _FLOAT_DTYPES:
        raise SpecError(f"{name} matches a {fmt} rule but is {dtype}, not BF16, F16 or F32")


# ── the quantization_config block ──


def quant_block(
    recipe: Recipe,
    quantizer_commit: str,
    passes: int,
    alphas: List[float],
    uses_l4: bool,
    version: int = BLOCK_VERSION,
    streaming: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    if version not in (BLOCK_VERSION, BLOCK_VERSION_V2):
        raise SpecError(f"unsupported HINT block version {version!r} (expected 1 or 2)")
    if version == BLOCK_VERSION and streaming is not None:
        raise SpecError("streaming block requires version=2")
    if version == BLOCK_VERSION_V2 and streaming is None:
        streaming = streaming_config_block()
    block: Dict[str, Any] = {"quant_method": QUANT_METHOD, "version": version, "rotation": ROTATION}
    if uses_l4:
        block["lut"] = LUT_ID
    block["recipe"] = recipe.recipe_id
    block["source"] = {"repo": recipe.model, "revision": recipe.revision}
    block["quantizer"] = {"commit": quantizer_commit, "passes": passes, "alphas": list(alphas), "gptq": False}
    if streaming is not None:
        block["streaming"] = streaming
    return block


# ── HINT v2: unified packed streaming format (`hint-packed-streaming-v2`) ──

# Canonical projection ordering inside each packed expert record.
_PROJ_ORDER: Dict[str, int] = {
    "gate_proj": 0,
    "w1": 0,
    "gate_up_proj": 0,
    "w13": 0,
    "up_proj": 1,
    "w3": 1,
    "down_proj": 2,
    "w2": 2,
}

# Canonical component ordering inside each projection's streamed segments (scales stay separate).
_COMPONENT_ORDER: Dict[str, int] = {
    "codes": 0,
    "mscales": 1,
    "mbiases": 2,
}

HINT_V2_STREAMED_FORMATS = (
    "hint8",
    "hint8-rf",
    "hint4l-g32",
    "hint4l-g16",
    "hint4l-g8",
    "hint4l-g16b",
    "hint4l-g16-m8",
    "hint4l-m8",
)


def align_up(n: int, align: int) -> int:
    if align <= 0:
        raise SpecError(f"alignment must be positive, got {align}")
    rem = n % align
    return n if rem == 0 else n + (align - rem)


def validate_record_align(record_align: int) -> int:
    if not isinstance(record_align, int) or isinstance(record_align, bool):
        raise SpecError(f"record_align must be an integer, got {record_align!r}")
    if record_align < MIN_RECORD_ALIGN or record_align % MIN_RECORD_ALIGN != 0:
        raise SpecError(
            f"record_align={record_align} must be a multiple of {MIN_RECORD_ALIGN} (>= {MIN_RECORD_ALIGN})"
        )
    return record_align


def is_pad_key(name: str) -> bool:
    return name.startswith(PAD_PREFIX)


def canonical_proj_order_key(proj: str) -> Tuple[int, str]:
    return (_PROJ_ORDER.get(proj, 100), proj)


def tensor_nbytes(dtype: str, shape: Sequence[int]) -> int:
    if dtype not in HINT_DTYPE_BYTES:
        raise SpecError(f"unsupported safetensors dtype {dtype!r}")
    elems = 1
    for d in shape:
        if d < 0:
            raise SpecError(f"negative dimension in shape {list(shape)}")
        elems *= int(d)
    return elems * HINT_DTYPE_BYTES[dtype]


def infer_bank_format(
    codes_dtype: str,
    codes_shape: Sequence[int],
    scales_shape: Sequence[int],
    mscales_dtype: Optional[str] = None,
    mscales_shape: Optional[Sequence[int]] = None,
    mbiases_dtype: Optional[str] = None,
    mbiases_shape: Optional[Sequence[int]] = None,
    hadamard: Optional[int] = None,
) -> Tuple[str, str]:
    """Identify a routed expert bank across the entire HINT family.

    Returns ``(hint_format, canonical_layout)``, e.g.:
      - ``("hint8", "I8-H256-B256F")``
      - ``("hint8-rf", "I8-H256-RF")`` / ``("hint8-rf", "I8-H64-RF")``
      - ``("hint4l-g32", "L4G32-H256-B256F")``  (HINT4M)
      - ``("hint4l-g16", "L4G16-H256-B256F")``  (HINT4L)
      - ``("hint4l-g8", "L4G8-H256-B256F")``    (HINT4-G8)
      - ``("hint4l-g16b", "L4G16B-H256-B256F")`` (HINT4-G16B)
      - ``("hint4l-g16-m8", "L4G16M8-H256-B256F")`` (HINT4XL)
    """
    cs = [int(d) for d in codes_shape]
    ss = [int(d) for d in scales_shape]
    if len(cs) != 3:
        raise SpecError(f"expert bank codes must be 3-D [E, N, K_stored], got {cs}")
    E, N, K_stored = cs
    if E <= 0 or N <= 0 or K_stored <= 0:
        raise SpecError(f"expert bank codes must have positive dims, got {cs}")

    if codes_dtype == "I8":
        if mscales_dtype is not None or mbiases_dtype is not None:
            raise SpecError("HINT8 expert bank cannot carry .mscales or .mbiases")
        K = K_stored
        if len(ss) == 2 and ss == [E, N]:
            h = hadamard if hadamard is not None else max_had(K)
            if h is None or K % h != 0:
                raise SpecError(f"HINT8-RF bank K={K} is not divisible by rotation h={h}")
            return "hint8-rf", f"I8-H{h}-RF"
        if len(ss) == 3 and ss[0] == E and ss[1] == N and ss[2] > 0:
            nb = ss[2]
            if K % nb != 0:
                raise SpecError(f"HINT8 bank K={K} is not divisible by scale blocks nb={nb}")
            b = K // nb
            if b not in (32, 64, 128, 256):
                raise SpecError(f"HINT8 bank block size b={b} must be one of 32, 64, 128, 256")
            h = hadamard if hadamard is not None else b
            if K % h != 0:
                raise SpecError(f"HINT8 bank K={K} is not divisible by rotation h={h}")
            canon = f"I8-H{h}-RF" if (nb == 1 and b == K) else f"I8-H{h}-B{b}F"
            return "hint8", canon
        raise SpecError(f"HINT8 bank scales shape {ss} does not match codes shape {cs}")

    if codes_dtype == "U8":
        K = 2 * K_stored
        if mscales_dtype is None or mscales_shape is None:
            raise SpecError(f"HINT4 expert bank with U8 codes {cs} is missing .mscales")
        ms = [int(d) for d in mscales_shape]
        if len(ss) != 3 or ss[0] != E or ss[1] != N or ss[2] <= 0:
            raise SpecError(f"HINT4 bank scales shape {ss} does not match [E={E}, N={N}, nb]")
        nb = ss[2]
        if K % nb != 0:
            raise SpecError(f"HINT4 bank K={K} is not divisible by scale blocks nb={nb}")
        b = K // nb
        if b not in (128, 256):
            raise SpecError(f"HINT4 bank block size b={b} must be 128 or 256")
        if len(ms) != 3 or ms[0] != E or ms[1] != N:
            raise SpecError(f"HINT4 bank mscales shape {ms} does not match [E={E}, N={N}, U]")
        U = ms[2]

        has_b = mbiases_dtype is not None
        if has_b:
            if mbiases_shape is None:
                raise SpecError("HINT4 bank mbiases_dtype given without mbiases_shape")
            mb = [int(d) for d in mbiases_shape]
            if mscales_dtype == "U64" and U == K // 256 and mbiases_dtype == "U32" and mb == [E, N, K // 256]:
                return "hint4l-g16b", f"L4G16B-H{b}-B{b}F"
            raise SpecError(
                f"unsupported HINT4 bank with mbiases: mscales={mscales_dtype}{ms}, mbiases={mbiases_dtype}{mb}, K={K}"
            )

        if mscales_dtype == "U8" and K % 16 == 0 and U == K // 16:
            return "hint4l-g16-m8", f"L4G16M8-H{b}-B{b}F"
        if mscales_dtype == "U32" and K % 256 == 0 and U == K // 256:
            return "hint4l-g32", f"L4G32-H{b}-B{b}F"
        if mscales_dtype == "U64" and K % 256 == 0 and U == K // 256:
            return "hint4l-g16", f"L4G16-H{b}-B{b}F"
        if mscales_dtype == "U64" and K % 128 == 0 and U == K // 128:
            return "hint4l-g8", f"L4G8-H{b}-B{b}F"
        raise SpecError(f"HINT4 bank mscales={mscales_dtype}{ms} matches no HINT4 variant at K={K}")

    raise SpecError(f"unsupported HINT bank codes dtype {codes_dtype!r} (expected I8 or U8)")


@dataclass(frozen=True)
class SegmentSpec:
    """One streamed component slice inside a single expert's packed record."""

    projection: str
    component: str  # "codes", "mscales", or "mbiases"
    format: str  # canonical layout name, e.g. "I8-H256-B256F", "L4G16M8-H256-B256F"
    hint_format: str  # short format id, e.g. "hint8", "hint8-rf", "hint4l-g16", "hint4l-g16-m8"
    dtype: str  # "I8", "U8", "U32", "U64"
    shape: Tuple[int, ...]  # per-expert shape, e.g. (N, K) or (N, K/2) or (N, U)
    offset: int  # byte offset inside one expert record (64-byte aligned)
    length: int  # exact byte length of this component for one expert
    source_key: Optional[str] = None  # original v1 tensor key (for bit-exact verify)

    def to_dict(self, include_source: bool = True) -> Dict[str, Any]:
        d: Dict[str, Any] = {
            "projection": self.projection,
            "component": self.component,
            "format": self.format,
            "hint_format": self.hint_format,
            "dtype": self.dtype,
            "shape": list(self.shape),
            "offset": int(self.offset),
            "length": int(self.length),
        }
        if include_source and self.source_key is not None:
            d["source_key"] = self.source_key
        return d

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "SegmentSpec":
        try:
            return cls(
                projection=str(d["projection"]),
                component=str(d["component"]),
                format=str(d["format"]),
                hint_format=str(d["hint_format"]),
                dtype=str(d["dtype"]),
                shape=tuple(int(x) for x in d["shape"]),
                offset=int(d["offset"]),
                length=int(d["length"]),
                source_key=str(d["source_key"]) if d.get("source_key") is not None else None,
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise SpecError(f"invalid packed_record_schema segment {d!r}: {exc}") from exc


@dataclass(frozen=True)
class ScaleSpec:
    """One separate resident `.scales` tensor paired with a packed expert bank."""

    projection: str
    format: str
    hint_format: str
    tensor: str  # stored v2 tensor name inside model-layer-LL.safetensors
    dtype: str  # "F32"
    shape: Tuple[int, ...]  # [E, N, K/b] or [E, N]
    source_key: Optional[str] = None

    def to_dict(self, include_source: bool = True) -> Dict[str, Any]:
        d: Dict[str, Any] = {
            "projection": self.projection,
            "format": self.format,
            "hint_format": self.hint_format,
            "tensor": self.tensor,
            "dtype": self.dtype,
            "shape": list(self.shape),
        }
        if include_source and self.source_key is not None:
            d["source_key"] = self.source_key
        return d

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "ScaleSpec":
        try:
            return cls(
                projection=str(d["projection"]),
                format=str(d["format"]),
                hint_format=str(d["hint_format"]),
                tensor=str(d["tensor"]),
                dtype=str(d["dtype"]),
                shape=tuple(int(x) for x in d["shape"]),
                source_key=str(d["source_key"]) if d.get("source_key") is not None else None,
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise SpecError(f"invalid packed_record_schema scale {d!r}: {exc}") from exc


@dataclass(frozen=True)
class PackedRecordLayout:
    """Self-describing per-expert packed streaming record layout for one MoE layer (or rate group)."""

    num_experts: int
    logical_bytes: int
    record_bytes: int
    record_align: int
    segment_align: int
    segments: Tuple[SegmentSpec, ...]
    scales: Tuple[ScaleSpec, ...]
    tensor: str
    layer: Optional[int] = None
    group: Optional[int] = None
    scales_separate: bool = True

    def validate(self) -> None:
        validate_record_align(self.record_align)
        if self.segment_align <= 0 or (self.segment_align & (self.segment_align - 1)) != 0:
            raise SpecError(f"segment_align must be a power of two, got {self.segment_align}")
        if self.num_experts <= 0:
            raise SpecError(f"num_experts must be positive, got {self.num_experts}")
        if not self.segments:
            raise SpecError("packed_record_schema must contain at least one segment")
        if self.record_bytes <= 0 or self.record_bytes % self.record_align != 0:
            raise SpecError(
                f"record_bytes={self.record_bytes} must be a positive multiple of record_align={self.record_align}"
            )
        if self.logical_bytes <= 0 or self.logical_bytes > self.record_bytes:
            raise SpecError(f"logical_bytes={self.logical_bytes} out of range (0, {self.record_bytes}]")
        prev_end = 0
        seen: set[Tuple[str, str]] = set()
        for seg in self.segments:
            key = (seg.projection, seg.component)
            if key in seen:
                raise SpecError(f"duplicate segment {key} in packed_record_schema")
            seen.add(key)
            if seg.component not in _COMPONENT_ORDER:
                raise SpecError(f"invalid segment component {seg.component!r} (expected codes, mscales, or mbiases)")
            if seg.offset % self.segment_align != 0:
                raise SpecError(
                    f"segment {seg.projection}.{seg.component} offset {seg.offset} is not {self.segment_align}-byte aligned"
                )
            if seg.offset < prev_end:
                raise SpecError(f"overlapping segment {seg.projection}.{seg.component} at {seg.offset} < {prev_end}")
            want_len = tensor_nbytes(seg.dtype, seg.shape)
            if seg.length != want_len:
                raise SpecError(
                    f"segment {seg.projection}.{seg.component} length {seg.length} != dtype/shape size {want_len}"
                )
            prev_end = seg.offset + seg.length
        if prev_end != self.logical_bytes:
            raise SpecError(f"last segment end {prev_end} != logical_bytes {self.logical_bytes}")
        for sc in self.scales:
            if sc.dtype != "F32":
                raise SpecError(f"scale tensor {sc.tensor} must be F32, got {sc.dtype}")
            if not sc.shape or sc.shape[0] != self.num_experts:
                raise SpecError(f"scale tensor {sc.tensor} shape {list(sc.shape)} does not match E={self.num_experts}")

    def to_schema_dict(self, include_source: bool = True) -> Dict[str, Any]:
        d: Dict[str, Any] = {
            "version": BLOCK_VERSION_V2,
            "format": STREAMING_FORMAT_V2,
            "tensor": self.tensor,
            "num_experts": int(self.num_experts),
            "record_align": int(self.record_align),
            "segment_align": int(self.segment_align),
            "logical_bytes": int(self.logical_bytes),
            "record_bytes": int(self.record_bytes),
            "scales_separate": bool(self.scales_separate),
            "segments": [s.to_dict(include_source=include_source) for s in self.segments],
            "scales": [s.to_dict(include_source=include_source) for s in self.scales],
        }
        if self.layer is not None:
            d["layer"] = int(self.layer)
        if self.group is not None:
            d["group"] = int(self.group)
        return d

    def structural_key(self) -> Tuple[Any, ...]:
        """Layer-independent structural fingerprint for compact config.json streaming.packed_record_schema."""
        return (
            self.num_experts,
            self.record_align,
            self.segment_align,
            self.logical_bytes,
            self.record_bytes,
            tuple((s.projection, s.component, s.format, s.hint_format, s.dtype, s.shape, s.offset, s.length) for s in self.segments),
            tuple((sc.projection, sc.format, sc.hint_format, sc.dtype, sc.shape) for sc in self.scales),
        )

    def to_config_layout_dict(self, layers: Sequence[int]) -> Dict[str, Any]:
        return {
            "layers": [int(x) for x in layers],
            "num_experts": int(self.num_experts),
            "record_align": int(self.record_align),
            "segment_align": int(self.segment_align),
            "logical_bytes": int(self.logical_bytes),
            "record_bytes": int(self.record_bytes),
            "scales_separate": bool(self.scales_separate),
            "segments": [s.to_dict(include_source=False) for s in self.segments],
            "scales": [
                {
                    "projection": sc.projection,
                    "format": sc.format,
                    "hint_format": sc.hint_format,
                    "dtype": sc.dtype,
                    "shape": list(sc.shape),
                }
                for sc in self.scales
            ],
        }

    @classmethod
    def from_schema_dict(cls, d: Mapping[str, Any]) -> "PackedRecordLayout":
        try:
            ver = int(d.get("version", BLOCK_VERSION_V2))
            if ver != BLOCK_VERSION_V2:
                raise SpecError(f"packed_record_schema version={ver}, expected {BLOCK_VERSION_V2}")
            fmt = str(d.get("format", STREAMING_FORMAT_V2))
            if fmt != STREAMING_FORMAT_V2:
                raise SpecError(f"packed_record_schema format={fmt!r}, expected {STREAMING_FORMAT_V2!r}")
            layout = cls(
                num_experts=int(d["num_experts"]),
                logical_bytes=int(d["logical_bytes"]),
                record_bytes=int(d["record_bytes"]),
                record_align=int(d["record_align"]),
                segment_align=int(d.get("segment_align", SEGMENT_ALIGN)),
                segments=tuple(SegmentSpec.from_dict(x) for x in d["segments"]),
                scales=tuple(ScaleSpec.from_dict(x) for x in d.get("scales", [])),
                tensor=str(d["tensor"]),
                layer=int(d["layer"]) if d.get("layer") is not None else None,
                group=int(d["group"]) if d.get("group") is not None else None,
                scales_separate=bool(d.get("scales_separate", True)),
            )
        except SpecError:
            raise
        except (KeyError, TypeError, ValueError) as exc:
            raise SpecError(f"invalid packed_record_schema: {exc}") from exc
        layout.validate()
        return layout


@dataclass(frozen=True)
class ProjectionSpec:
    """Input description of one routed expert projection bank to pack into v2."""

    projection: str  # e.g. "gate_proj", "up_proj", "down_proj", "gate_up_proj"
    hint_format: str  # e.g. "hint8", "hint8-rf", "hint4l-g32", "hint4l-g16", "hint4l-g8", "hint4l-g16b", "hint4l-g16-m8"
    canonical_format: str  # e.g. "I8-H256-B256F", "L4G16M8-H256-B256F"
    codes_dtype: str
    codes_shape: Tuple[int, int, int]  # [E, N, K_stored]
    scales_tensor: str  # v2 stored name for separate resident .scales
    scales_shape: Tuple[int, ...]  # [E, N, K/b] or [E, N]
    codes_source_key: Optional[str] = None
    scales_source_key: Optional[str] = None
    mscales_dtype: Optional[str] = None
    mscales_shape: Optional[Tuple[int, int, int]] = None
    mscales_source_key: Optional[str] = None
    mbiases_dtype: Optional[str] = None
    mbiases_shape: Optional[Tuple[int, int, int]] = None
    mbiases_source_key: Optional[str] = None


def build_packed_record_layout(
    projections: Sequence[ProjectionSpec],
    num_experts: int,
    tensor_name: str,
    record_align: int = PAGE_BYTES,
    segment_align: int = SEGMENT_ALIGN,
    layer: Optional[int] = None,
    group: Optional[int] = None,
) -> PackedRecordLayout:
    """Compute the deterministic packed per-expert record layout for a set of routed projections.

    Projections are ordered canonically (`gate_proj`, `up_proj`, `down_proj` or `gate_up_proj`, `down_proj`, then
    sorted). Inside each projection, heavy streamed components (`codes`, then optional `mscales`, then optional
    `mbiases`) are packed contiguously with 64-byte alignment; the whole record is zero-padded to a multiple of
    `record_align` (default 16 KiB, minimum 4 KiB). Compact `F32` `.scales` stay separate.
    """
    validate_record_align(record_align)
    if num_experts <= 0:
        raise SpecError(f"num_experts must be positive, got {num_experts}")
    if not projections:
        raise SpecError("build_packed_record_layout requires at least one projection")

    ordered = sorted(projections, key=lambda p: canonical_proj_order_key(p.projection))
    segments: List[SegmentSpec] = []
    scales: List[ScaleSpec] = []
    cursor = 0

    for p in ordered:
        if p.codes_shape[0] != num_experts:
            raise SpecError(f"projection {p.projection} codes E={p.codes_shape[0]} != {num_experts}")
        if p.scales_shape[0] != num_experts:
            raise SpecError(f"projection {p.projection} scales E={p.scales_shape[0]} != {num_experts}")
        # Validate format consistency via the single owner.
        infer_bank_format(
            p.codes_dtype,
            p.codes_shape,
            p.scales_shape,
            mscales_dtype=p.mscales_dtype,
            mscales_shape=p.mscales_shape,
            mbiases_dtype=p.mbiases_dtype,
            mbiases_shape=p.mbiases_shape,
        )

        # 1. codes
        cursor = align_up(cursor, segment_align)
        c_shape = tuple(int(x) for x in p.codes_shape[1:])
        c_len = tensor_nbytes(p.codes_dtype, c_shape)
        segments.append(
            SegmentSpec(
                projection=p.projection,
                component="codes",
                format=p.canonical_format,
                hint_format=p.hint_format,
                dtype=p.codes_dtype,
                shape=c_shape,
                offset=cursor,
                length=c_len,
                source_key=p.codes_source_key,
            )
        )
        cursor += c_len

        # 2. optional mscales (HINT4M / HINT4L / HINT4-G8 / HINT4-G16B / HINT4XL)
        if p.mscales_dtype is not None and p.mscales_shape is not None:
            if p.mscales_shape[0] != num_experts:
                raise SpecError(f"projection {p.projection} mscales E={p.mscales_shape[0]} != {num_experts}")
            cursor = align_up(cursor, segment_align)
            m_shape = tuple(int(x) for x in p.mscales_shape[1:])
            m_len = tensor_nbytes(p.mscales_dtype, m_shape)
            segments.append(
                SegmentSpec(
                    projection=p.projection,
                    component="mscales",
                    format=p.canonical_format,
                    hint_format=p.hint_format,
                    dtype=p.mscales_dtype,
                    shape=m_shape,
                    offset=cursor,
                    length=m_len,
                    source_key=p.mscales_source_key,
                )
            )
            cursor += m_len

        # 3. optional mbiases (HINT4-G16B)
        if p.mbiases_dtype is not None and p.mbiases_shape is not None:
            if p.mbiases_shape[0] != num_experts:
                raise SpecError(f"projection {p.projection} mbiases E={p.mbiases_shape[0]} != {num_experts}")
            cursor = align_up(cursor, segment_align)
            b_shape = tuple(int(x) for x in p.mbiases_shape[1:])
            b_len = tensor_nbytes(p.mbiases_dtype, b_shape)
            segments.append(
                SegmentSpec(
                    projection=p.projection,
                    component="mbiases",
                    format=p.canonical_format,
                    hint_format=p.hint_format,
                    dtype=p.mbiases_dtype,
                    shape=b_shape,
                    offset=cursor,
                    length=b_len,
                    source_key=p.mbiases_source_key,
                )
            )
            cursor += b_len

        scales.append(
            ScaleSpec(
                projection=p.projection,
                format=p.canonical_format,
                hint_format=p.hint_format,
                tensor=p.scales_tensor,
                dtype="F32",
                shape=tuple(int(x) for x in p.scales_shape),
                source_key=p.scales_source_key,
            )
        )

    logical_bytes = cursor
    record_bytes = align_up(logical_bytes, record_align)
    layout = PackedRecordLayout(
        num_experts=num_experts,
        logical_bytes=logical_bytes,
        record_bytes=record_bytes,
        record_align=record_align,
        segment_align=segment_align,
        segments=tuple(segments),
        scales=tuple(scales),
        tensor=tensor_name,
        layer=layer,
        group=group,
        scales_separate=True,
    )
    layout.validate()
    return layout


def pack_expert_bank_v2(
    component_bytes: Mapping[Tuple[str, str], Union[bytes, memoryview, np.ndarray]],
    layout: PackedRecordLayout,
) -> bytes:
    """Pack per-projection `[E, ...]` component banks into one contiguous `[E, record_bytes]` U8 buffer.

    ``component_bytes`` maps ``(projection, component)`` (e.g. ``("gate_proj", "codes")``,
    ``("gate_proj", "mscales")``) to raw contiguous bytes/memoryview or numpy array of length ``E * seg.length``.
    Every intra-record alignment gap and tail pad ``[logical_bytes, record_bytes)`` is strictly zero.
    """
    layout.validate()
    E = layout.num_experts
    rec = layout.record_bytes
    out = np.zeros((E, rec), dtype=np.uint8)

    for seg in layout.segments:
        key = (seg.projection, seg.component)
        if key not in component_bytes:
            raise SpecError(f"missing component {key} for packed_experts {layout.tensor}")
        raw = component_bytes[key]
        if isinstance(raw, np.ndarray):
            arr = np.ascontiguousarray(raw).view(np.uint8).reshape(-1)
        else:
            arr = np.frombuffer(raw, dtype=np.uint8)
        want = E * seg.length
        if arr.size != want:
            raise SpecError(
                f"component {key} has {arr.size} bytes, expected E({E}) * {seg.length} = {want}"
            )
        out[:, seg.offset : seg.offset + seg.length] = arr.reshape(E, seg.length)

    return out.tobytes()


def unpack_expert_bank_v2(
    packed: Union[bytes, memoryview, np.ndarray],
    layout: PackedRecordLayout,
    expert_idx: Optional[int] = None,
    check_zero_pad: bool = True,
) -> Dict[Tuple[str, str], np.ndarray]:
    """Unpack a v2 `packed_experts` buffer (`[E, record_bytes]` or one expert's `[record_bytes]`) back to typed arrays.

    - When ``expert_idx is None``: ``packed`` is the full `[E, record_bytes]` tensor, and returned arrays have shape
      ``(E, *seg.shape)``.
    - When ``expert_idx`` is an int: if ``len(packed) == layout.record_bytes``, it is treated as that single expert's
      record directly; otherwise ``packed`` is the full `[E, record_bytes]` tensor and expert ``expert_idx`` is sliced
      out, returning arrays of shape ``seg.shape``.
    - When ``check_zero_pad`` is True, verifies that every intra-record alignment gap and tail padding byte is ``0x00``.
    """
    layout.validate()
    buf = (
        np.ascontiguousarray(packed).view(np.uint8).reshape(-1)
        if isinstance(packed, np.ndarray)
        else np.frombuffer(packed, dtype=np.uint8)
    )
    E = layout.num_experts
    rec = layout.record_bytes
    single = expert_idx is not None
    if single:
        if expert_idx < 0 or expert_idx >= E:
            raise SpecError(f"expert_idx={expert_idx} out of range [0, {E})")
        if buf.size == rec:
            recs = buf.reshape(1, rec)
        elif buf.size == E * rec:
            recs = buf.reshape(E, rec)[expert_idx : expert_idx + 1]
        else:
            raise SpecError(f"packed buffer has {buf.size} bytes, expected {rec} or {E * rec}")
    else:
        if buf.size != E * rec:
            raise SpecError(f"packed buffer has {buf.size} bytes, expected E({E}) * {rec} = {E * rec}")
        recs = buf.reshape(E, rec)

    if check_zero_pad:
        cursor = 0
        for seg in layout.segments:
            if seg.offset > cursor:
                gap = recs[:, cursor : seg.offset]
                if np.any(gap != 0):
                    raise SpecError(
                        f"non-zero intra-record alignment padding in [{cursor}, {seg.offset}) before "
                        f"{seg.projection}.{seg.component}"
                    )
            cursor = seg.offset + seg.length
        if rec > cursor:
            tail = recs[:, cursor:rec]
            if np.any(tail != 0):
                raise SpecError(f"non-zero record tail padding in [{cursor}, {rec}) of {layout.tensor}")

    result: Dict[Tuple[str, str], np.ndarray] = {}
    for seg in layout.segments:
        np_dt = HINT_DTYPE_NP[seg.dtype]
        sl = np.ascontiguousarray(recs[:, seg.offset : seg.offset + seg.length])
        shape = seg.shape if single else (E, *seg.shape)
        result[(seg.projection, seg.component)] = sl.view(np_dt).reshape(shape)
    return result


def write_aligned_safetensors(
    path: Path,
    entries: Sequence[Tuple[str, str, Sequence[int], Union[bytes, memoryview]]],
    metadata: Optional[Mapping[str, str]] = None,
    page_bytes: int = PAGE_BYTES,
    align_keys: Optional[Collection[str]] = None,
    shard_stem: Optional[str] = None,
) -> Tuple[int, List[str], int]:
    """Write a deterministic safetensors file whose data start and aligned tensors land on `page_bytes` boundaries.

    - Header is padded with ASCII spaces (`0x20`) so ``data_start = 8 + header_len`` is an exact multiple of
      ``page_bytes`` (default 16 KiB).
    - Before any tensor whose name is in ``align_keys`` (or every tensor when ``align_keys is None``), if the current
      data offset is not a multiple of ``page_bytes``, a zero-filled ``__pad__.<shard_stem>.<i>`` (`U8`, 1-D,
      ``< page_bytes``) tensor is inserted so the safetensors data section has zero gaps.
    - Returns ``(data_start, all_tensor_names_in_order, logical_total_bytes)`` where ``logical_total_bytes`` sums the
      real tensors only (strictly excluding ``__pad__.`` tensors).
    """
    if page_bytes <= 0 or page_bytes % 8 != 0:
        raise SpecError(f"page_bytes={page_bytes} must be a positive multiple of 8")
    stem = shard_stem if shard_stem is not None else Path(path).stem
    align_set = None if align_keys is None else set(align_keys)

    hdr: Dict[str, Any] = {}
    if metadata:
        hdr["__metadata__"] = {str(k): str(v) for k, v in metadata.items()}

    out_chunks: List[Union[bytes, memoryview]] = []
    all_names: List[str] = []
    cursor = 0
    pad_idx = 0
    logical_total = 0

    for name, dtype, shape, buf in entries:
        if is_pad_key(name):
            raise SpecError(f"caller passed pad key {name!r}; write_aligned_safetensors generates pads automatically")
        shape_list = [int(d) for d in shape]
        want_bytes = tensor_nbytes(dtype, shape_list)
        if len(buf) != want_bytes:
            raise SpecError(f"tensor {name} buffer length {len(buf)} != {dtype}{shape_list} ({want_bytes} bytes)")

        need_align = (align_set is None) or (name in align_set)
        if need_align and (cursor % page_bytes != 0):
            pad_len = page_bytes - (cursor % page_bytes)
            pad_name = f"{PAD_PREFIX}{stem}.{pad_idx}"
            pad_idx += 1
            hdr[pad_name] = {"dtype": "U8", "shape": [pad_len], "data_offsets": [cursor, cursor + pad_len]}
            out_chunks.append(bytes(pad_len))
            all_names.append(pad_name)
            cursor += pad_len

        hdr[name] = {"dtype": dtype, "shape": shape_list, "data_offsets": [cursor, cursor + want_bytes]}
        out_chunks.append(buf)
        all_names.append(name)
        cursor += want_bytes
        logical_total += want_bytes

    hdr_raw = json.dumps(hdr, separators=(",", ":")).encode("utf-8")
    pad_hdr = (page_bytes - ((8 + len(hdr_raw)) % page_bytes)) % page_bytes
    hdr_bytes = hdr_raw + (b" " * pad_hdr)
    data_start = 8 + len(hdr_bytes)
    assert data_start % page_bytes == 0

    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with Path(path).open("wb") as f:
        f.write(struct.pack("<Q", len(hdr_bytes)))
        f.write(hdr_bytes)
        for chunk in out_chunks:
            f.write(chunk)

    return data_start, all_names, logical_total


def streaming_config_block(
    page_bytes: int = PAGE_BYTES,
    record_align: int = PAGE_BYTES,
    shard_layout: str = "per_layer",
    scales_separate: bool = True,
    pad_prefix: str = PAD_PREFIX,
    layer_layouts: Optional[Sequence[Tuple[int, PackedRecordLayout]]] = None,
) -> Dict[str, Any]:
    """Build the `config.json` v2 `streaming` metadata block."""
    validate_record_align(record_align)
    if page_bytes != PAGE_BYTES:
        raise SpecError(f"page_bytes must be {PAGE_BYTES}, got {page_bytes}")
    block: Dict[str, Any] = {
        "format": STREAMING_FORMAT_V2,
        "page_bytes": int(page_bytes),
        "record_align": int(record_align),
        "segment_align": SEGMENT_ALIGN,
        "shard_layout": str(shard_layout),
        "scales_separate": bool(scales_separate),
        "pad_prefix": str(pad_prefix),
    }
    if layer_layouts:
        groups: Dict[Tuple[Any, ...], Tuple[PackedRecordLayout, List[int]]] = {}
        for layer_idx, layout in sorted(layer_layouts, key=lambda item: (item[0], item[1].group or -1)):
            fp = layout.structural_key()
            if fp not in groups:
                groups[fp] = (layout, [])
            groups[fp][1].append(int(layer_idx))
        layouts_list = [lay.to_config_layout_dict(layers) for lay, layers in groups.values()]
        block["packed_record_schema"] = {
            "uniform": len(layouts_list) == 1,
            "layouts": layouts_list,
        }
    return block
