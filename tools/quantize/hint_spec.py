"""The HINT pack spec on the quantizer side, numpy only.

The rules follow TurboNAX's served format spec (`groups/quant/src/hint8_format.zig`) and host oracle (`tests/ref/w8a8_block_f64.zig`) and the format pages docs/formats/hint8.md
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
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

QUANT_METHOD = "hint"
BLOCK_VERSION = 1
ROTATION = "splitmix64-fwht"
LUT_ID = "g16-m8-v1"
# sha256 of the 4,096 bytes of the HINT4XL table (docs/formats/hint4.md, "The lookup tables").
LUT_TABLE_SHA256 = "5cce5a5b38e18face23b78ce6d3c4cdc6789b6e736924a7b72293bfc9fdccafc"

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


def quant_block(recipe: Recipe, quantizer_commit: str, passes: int, alphas: List[float], uses_l4: bool) -> Dict[str, Any]:
    block: Dict[str, Any] = {"quant_method": QUANT_METHOD, "version": BLOCK_VERSION, "rotation": ROTATION}
    if uses_l4:
        block["lut"] = LUT_ID
    block["recipe"] = recipe.recipe_id
    block["source"] = {"repo": recipe.model, "revision": recipe.revision}
    block["quantizer"] = {"commit": quantizer_commit, "passes": passes, "alphas": list(alphas), "gptq": False}
    return block
