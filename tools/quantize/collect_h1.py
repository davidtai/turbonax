#!/usr/bin/env python3
"""GPTQ's Hessians H1 = mean x^T x for every linear that a Qwen4-35B-A3B pack quantizes, from the BF16 source, in MLX.

    collect_h1.py selftest
    collect_h1.py collect --model <bf16 dir> --tokens <calib.npy> --out <dir> [--split-at 1536 --split-layers 0,20,39]
                          [--forward omlx|e2e] [--batch 1]
    collect_h1.py compare <new H1 dir> <reference H1 dir> [--json <out.json>]

The defaults are the standard recipe's (README.md, "Standard recipe"): --forward omlx and --batch 1, run in the oMLX
0.8.5 venv.

--forward e2e (experimental, only when named) is e2e_kld_scale_ft.py's Qwen4 with BF16 routed experts (the model
yaqa_sketch.py ran when it summed the per-expert H1 of the HINT4L-GPTQ-RP pack, on the same calibration file), forward
only, one layer at a time. The model calls a tap with each quantized linear's input (Qwen4TrainableModel.tap).

--forward omlx (the default) is oMLX's own model (run it in oMLX's Python): oMLX's loader (its pre-load patches, which put oMLX's
vendored mlx_vlm.models.qwen4_exp in place of mlx-vlm's, then mlx_vlm.load's model half, lazy, trust_remote_code off), and
its language model's forward on the whole sequences, no cache. OmlxTaps takes each input at oMLX's own call sites, with
no oMLX or mlx-vlm file changed: nn.Linear and SwitchLinear calls (class-level wrappers that keep every type), and the
hyper-connections' stream norm (hc_fused's _kernel_norm / _kernel_write_norm, whose output is the input of
input_mix_weight_down in oMLX's BF16 path). Each forward is checked: every site tapped exactly once with every row,
every consumer of a site handed the same input, every expert bank's gate, up and down seen once.

Either forward, this tool sums x^T x per input:

  - trunk inputs, the full K x K: the attention input (q, k, v, the QSA indexer's index_qk_proj; GDN in_proj_qkv and
    in_proj_z), o_proj's and out_proj's inputs, the shared expert's two inputs, each hyper-connection's down and up
    inputs (the layers' and the final mixer's), the PLE key/value input, and lm_head's input;
  - each routed expert's inputs (gate_up and down), as the 256 x 256 diagonal blocks per expert (yaqa_sketch.py's
    "blocks256" form, the form the GPTQ-RP pack was rounded with), with each expert's routed-token count.

The sums are f32. A sum whose input is exactly bf16 runs on the matrix units with f32 accumulation (exact products;
formats/mlx_f32.py check_split_matmul measures it first); any other input runs as plain f32 matmul (check_f32_matmul).
At the end each sum is divided by its token count and rotated into the H256 basis in float64 (the basis the quantizer
rounds in), then written:

  <out>/sites/<site>.npy            f32 [K, K], one per input, every calibration sequence
  <out>/h1/<weight>.npy             a link to its input's file, one per quantized weight (quantize_hint4l.py --hessians)
  <out>/h1/<bank>.npy               f32 [E, K/256, 256, 256] per-expert, with <bank>.tokens.npy and <bank>.bank.npy
  <out>/split/<site>.fit.npy        float64, sequences [0, split-at) (the --split-layers' inputs only: the proxy's
  <out>/split/<site>.held.npy       fit and held-out halves; sites/ holds their token-weighted sum)
  <out>/meta.json                   the run's record: data, model, forward, sites, consumers, counts, the weights left
                                    without H1

The MTP head is not in this forward: its tensors get no H1 (the quantizer rounds them RTN and logs each one).

compare checks that two H1 dirs have the same sites (K, consumers) and banks (E, K), and prints each site's relative
Frobenius difference |A - B|_F / |B|_F, each bank's (its bank H, and per expert over the experts with at least K
routed tokens in both), and the routed-token counts' differences.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from formats.mlx_f32 import check_f32_matmul, check_split_matmul, mx, nax_f32_scope  # noqa: E402  (first: MLX_ENABLE_TF32=0)
from formats.common import H256_MAT, splitmix64_signs  # noqa: E402

PFX = "model.language_model"


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def tool_commit() -> str:
    try:
        sha = subprocess.run(["git", "-C", str(HERE), "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "-C", str(HERE), "status", "--porcelain", "--", "."], capture_output=True, text=True, check=True).stdout.strip()
        return sha + ("-dirty" if dirty else "")
    except Exception:
        p = HERE / "TOOL_COMMIT"
        return p.read_text().strip() if p.exists() else "unknown"


def file_sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_layers(spec: str) -> List[int]:
    out: List[int] = []
    for part in (spec or "").split(","):
        part = part.strip()
        if "-" in part:
            a, b = part.split("-")
            out += list(range(int(a), int(b) + 1))
        elif part:
            out.append(int(part))
    return out


# ── the H256 basis, float64 ──


def rotate_gram_full(H: np.ndarray) -> np.ndarray:
    """The Gram of rotated inputs from the Gram of raw inputs: if x_rot = rotate_h256(x) (per 256-block: x * signs, then
    x @ H256_MAT.T), sum x_rot^T x_rot = B (S H S) B^T with B = blockdiag(H256_MAT), S = diag(signs)."""
    K = H.shape[0]
    nb = K // 256
    s = splitmix64_signs(K)
    Hs = np.asarray(H, dtype=np.float64) * s[:, None] * s[None, :]
    R = (Hs.reshape(K, nb, 256) @ H256_MAT.T).reshape(K, K)  # right: Hs B^T
    R = (R.T.reshape(K, nb, 256) @ H256_MAT.T).reshape(K, K).T  # left: B (.)
    return 0.5 * (R + R.T)


def rotate_gram_blocks(Hb: np.ndarray, K: int) -> np.ndarray:
    """rotate_gram_full on the 256 x 256 diagonal blocks only: Hb [..., K/256, 256, 256] (block b takes signs[b*256:])."""
    nb = K // 256
    s = splitmix64_signs(K).reshape(nb, 256)
    Hs = np.asarray(Hb, dtype=np.float64) * s[:, :, None] * s[:, None, :]
    R = H256_MAT @ Hs @ H256_MAT.T
    return 0.5 * (R + np.swapaxes(R, -1, -2))


# ── the sums ──


def layer_of(lb: str) -> Optional[int]:
    """The trunk layer index of a layer base name (model.language_model.layers.<i>); None for any other name."""
    m = re.search(r"(?:^|\.)layers\.(\d+)$", lb)
    return int(m.group(1)) if m else None


def calib_record(tokens: Path) -> Tuple[dict, str]:
    """(the calibration's <tokens>.json record or {}, the tokens file's sha256); a record whose sha256 is not the
    file's is refused (the record describes another file)."""
    p = Path(str(tokens) + ".json")
    rec = json.loads(p.read_text()) if p.exists() else {}
    sha = file_sha256(tokens)
    if rec.get("sha256") not in (None, sha):
        raise SystemExit(f"{p}: records sha256 {rec['sha256']}, but {tokens} is {sha}: refused (the record is another file's)")
    return rec, sha


def h1_files_record(d: Path) -> Dict[str, Any]:
    """Every file under an H1 dir: a regular file's sha256, a link's target (h1/<weight>.npy -> ../sites/<site>.npy)."""
    out: Dict[str, Any] = {}
    for p in sorted(d.rglob("*")):
        rel = str(p.relative_to(d))
        if rel == "meta.json":
            continue
        if p.is_symlink():
            out[rel] = {"link": os.readlink(p)}
        elif p.is_file():
            out[rel] = {"sha256": file_sha256(p), "bytes": p.stat().st_size}
    return out


class Sums:
    """Every tapped input's sum x^T x (f32, lazy until the caller evaluates), keyed (site, part), part "all", or "fit" /
    "held" for a split layer's inputs; and the routed experts' per-expert diagonal blocks with their token counts."""

    def __init__(self, split_layers: List[int], nax: bool, counts_only: bool = False,
                 full_k_layers: Optional[List[int]] = None):
        self.split_layers = set(split_layers)
        self.nax = nax
        self.counts_only = counts_only  # the routed experts' token counts only: no sum is formed
        # --full-k-layers: only these layers' routed experts are summed, each expert's whole K x K (no trunk sums, no
        # other layer's sums); every bank's counts are kept
        self.full_k_layers = None if full_k_layers is None else set(full_k_layers)
        self.cur_split = "fit"
        self.sums: Dict[Tuple[str, str], "mx.array"] = {}
        self.tokens: Dict[Tuple[str, str], int] = {}
        self.K: Dict[str, int] = {}
        self.consumers: Dict[str, Tuple[str, ...]] = {}
        self.pend_nax: List[Tuple[str, str]] = []
        self.pend_f32: List[Tuple[str, str]] = []
        self.dtypes: Dict[str, str] = {}
        self.experts: Dict[str, Dict] = {}
        self.pend_experts: List[Tuple[str, "mx.array", "mx.array", "mx.array"]] = []

    def part_of(self, site: str) -> str:
        m = re.search(r"\.layers\.(\d+)\.", site)
        return self.cur_split if (m and int(m.group(1)) in self.split_layers and not site.startswith("mtp.")) else "all"

    def tap(self, site: str, x: "mx.array", consumers: Tuple[str, ...]) -> None:
        K = int(x.shape[-1])
        if site in self.K and (self.K[site] != K or self.consumers[site] != tuple(consumers)):
            raise RuntimeError(f"{site}: tapped with K {K} / {consumers}, earlier {self.K[site]} / {self.consumers[site]}")
        self.K[site], self.consumers[site] = K, tuple(consumers)
        x2 = x.reshape(-1, K)
        key = (site, self.part_of(site))
        if self.counts_only or self.full_k_layers is not None:
            self.tokens[key] = self.tokens.get(key, 0) + int(x2.shape[0])
            self.dtypes[site] = str(x.dtype)
            return
        xf = x2.astype(mx.float32)
        upd = mx.matmul(xf.T, xf)
        self.sums[key] = upd if key not in self.sums else self.sums[key] + upd
        self.tokens[key] = self.tokens.get(key, 0) + int(x2.shape[0])
        exact_bf16 = x.dtype == mx.bfloat16
        self.dtypes[site] = str(x.dtype)
        (self.pend_nax if (self.nax and exact_bf16) else self.pend_f32).append(key)

    def tap_experts(self, lb: str, xs: "mx.array", act: "mx.array", inds_sorted: "mx.array") -> None:
        self.pend_experts.append((lb, xs, act, inds_sorted))

    def flush(self) -> None:
        """Evaluate the pending sums: the plain f32 ones, then the exactly-bf16 ones on the matrix units (in scope)."""
        if self.pend_f32:
            mx.eval([self.sums[k] for k in self.pend_f32])
        ex_out, ex_f32 = [], []
        for lb, xs, act, inds in self.pend_experts:
            inds_np = np.array(inds).astype(np.int64)
            for proj, X in (("gate_up_proj", xs), ("down_proj", act)):
                bank = f"{lb}.mlp.experts.{proj}"
                K = int(X.shape[-1])
                rec = self.experts.get(bank)
                E = rec["E"] if rec else None
                if rec is None:
                    E = int(self.n_experts)
                    rec = self.experts[bank] = {"E": E, "K": K, "count": np.zeros(E, dtype=np.int64), "sum": None}
                cnt = np.bincount(inds_np, minlength=E)
                if self.counts_only or (self.full_k_layers is not None and layer_of(lb) not in self.full_k_layers):
                    rec["count"] += cnt
                    continue
                offs = np.concatenate([[0], np.cumsum(cnt)]).astype(np.int64)
                seg = mx.array(np.stack([offs[:-1], offs[1:]], axis=1).astype(np.int32))
                Xf = X.astype(mx.float32)
                if self.full_k_layers is not None:
                    blocks = mx.segmented_mm(Xf.T, Xf, seg)  # [E, K, K]
                else:
                    blocks = mx.stack([mx.segmented_mm(Xf[:, b * 256:(b + 1) * 256].T, Xf[:, b * 256:(b + 1) * 256], seg)
                                       for b in range(K // 256)], axis=1)  # [E, nb, 256, 256]
                rec["sum"] = blocks if rec["sum"] is None else rec["sum"] + blocks
                rec["count"] += cnt
                # the matrix units' products are exact only for exactly-bf16 operands: any other input dtype is
                # summed as plain f32, outside the scope (checked here, per bank and batch; the dtype is recorded)
                exact = self.nax and X.dtype == mx.bfloat16
                self.dtypes[bank] = str(X.dtype)
                (ex_out if exact else ex_f32).append(rec["sum"])
        self.pend_experts = []
        if ex_f32:
            mx.eval(ex_f32)
        if self.pend_nax or ex_out:
            # every operand here is exactly bf16 (the model's activations), so the matrix units' products are exact
            with nax_f32_scope():
                mx.eval([self.sums[k] for k in self.pend_nax] + ex_out)
        self.pend_nax, self.pend_f32 = [], []


# ── the model ──


def make_model_class(e2e):
    class Qwen4H1Model(e2e.Qwen4TrainableModel):
        """e2e's Qwen4 with BF16 routed experts (yaqa_sketch.py's Qwen4SketchModel forward), unwrapped layers, taps on."""

        checkpoint_layers = False
        sums: Optional[Sums] = None

        def _load_experts(self, st, lb: str) -> dict:
            out = {}
            for proj, key in (("gate_up_proj", "gu_w"), ("down_proj", "dn_w")):
                name = f"{lb}.mlp.experts.{proj}"
                if not st.has(name):
                    raise KeyError(f"{name}: not in the source; H1 needs the BF16 checkpoint's expert banks")
                if st.get_dtype(name) not in ("BF16", "F16", "F32"):
                    raise ValueError(f"{name} is {st.get_dtype(name)}: collect from the 16-bit source only")
                w = st.read_mx(name).astype(mx.bfloat16)
                mx.eval(w)
                out[key] = w  # [E, N, K]
            return out

        def _routed_experts(self, moe_w, x2d, inds_sorted, tok_idx_sorted, inv_order, scores, a_gu, a_dn):
            n_slots = inds_sorted.shape[0]
            xs = x2d[tok_idx_sorted]
            y1 = mx.gather_mm(xs[:, None, :], moe_w["gu_w"].swapaxes(-1, -2), rhs_indices=inds_sorted, sorted_indices=True)
            y1 = y1.reshape(n_slots, 2 * self.inter)
            g1, u1 = mx.split(y1, 2, axis=-1)
            act = (g1 * mx.sigmoid(g1)) * u1
            y2 = mx.gather_mm(act[:, None, :], moe_w["dn_w"].swapaxes(-1, -2), rhs_indices=inds_sorted, sorted_indices=True)
            y2 = y2.reshape(n_slots, self.hidden)[inv_order].reshape(x2d.shape[0], self.topk, self.hidden)
            if self.sums is not None:
                self.sums.tap_experts(moe_w["name"], xs, act, inds_sorted)
            return mx.sum(y2 * scores[..., None], axis=1), ()

    return Qwen4H1Model


# ── oMLX's forward ──

# the trunk sites by the consumer's name below its owner (a layer, or the model for lm_head), each site's consumers in
# Qwen4TrainableModel's order; the hyper-connections' two inputs are named by the hyper-connection
TRUNK_SITES = (
    ("self_attn.in", ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.indexer.index_qk_proj")),
    ("self_attn.o_in", ("self_attn.o_proj",)),
    ("linear_attn.in", ("linear_attn.in_proj_qkv", "linear_attn.in_proj_z")),
    ("linear_attn.out_in", ("linear_attn.out_proj",)),
    ("mlp.shared_expert.in", ("mlp.shared_expert.gate_proj", "mlp.shared_expert.up_proj")),
    ("mlp.shared_expert.down_in", ("mlp.shared_expert.down_proj",)),
    ("ple.in", ("ple.key_proj", "ple.value_proj")),
)
SITE_OF_CONSUMER = {c: (site_tail, i) for site_tail, cons in TRUNK_SITES for i, c in enumerate(cons)}
HC_INPUTS = (("down_in", "input_mix_weight_down"), ("up_in", "input_mix_weight_up"))
BANK_PROJ = {"gate_proj": "gate", "up_proj": "up", "down_proj": "down"}


def load_omlx(model_dir: Path):
    """The BF16 model as oMLX 0.8.5's VLM engine loads it (VLMEngine.start's _load_vlm_sync for qwen4_moe): the pre-load
    patches, then mlx_vlm.load's model half (load_model, lazy, trust_remote_code=False) inside the same load-time context
    managers, then materialize_lazy_state. The processor is not loaded (it needs the checkpoint's remote code).
    Returns (model, record)."""
    import importlib.metadata as im
    from omlx.engine import vlm as ovlm
    from omlx.model_settings import ModelSettings
    from omlx.utils.model_loading import materialize_lazy_state, maybe_apply_pre_load_patches
    from mlx_vlm.utils import get_model_path, load_model

    settings = ModelSettings()
    name = str(model_dir)
    maybe_apply_pre_load_patches(name, model_settings=settings, for_vlm=True)
    ovlm._patch_video_processor_bug()
    ovlm.apply_pixtral_torch_free_patch()
    ovlm.apply_gemma4_audio_patch()
    p = Path(name)
    with (ovlm._strip_audio_config_if_orphaned(p), ovlm._strip_vision_config_if_orphaned(p),
          ovlm._drop_gemma4_mlx_shared_kv_extras_on_load(p), ovlm._preserve_gemma4_unified_image_processor_on_load(p),
          ovlm._force_minimax_m3_moe_sanitize_on_load(p), ovlm._force_qwen4_exp_sanitize_on_load(p),
          ovlm._remap_nested_visual_on_load(p), ovlm._transpose_qwen35_mlx_vision_patch_embed_on_load(p)):
        # mlx_vlm.load's model half (load_model): the processor half runs the checkpoint's own code
        # (trust_remote_code), and the tokens here are already ids
        model = load_model(get_model_path(name), True, trust_remote_code=False)
    materialize_lazy_state(model)
    lm = model.language_model
    layer_mod = sys.modules[type(lm.model.layers[0]).__module__]
    rec = {"forward": f"omlx-{im.version('omlx')}",
           "versions": {k: im.version(k) for k in ("omlx", "mlx", "mlx-vlm", "mlx-lm")},
           "model_module": layer_mod.__file__, "language_model": f"{type(lm).__module__}.{type(lm).__name__}",
           "call": "model.language_model(tokens) on whole sequences, no cache; oMLX's default ModelSettings",
           "mlx_enable_tf32": os.environ.get("MLX_ENABLE_TF32")}
    import omlx
    if not Path(rec["model_module"]).resolve().is_relative_to(Path(omlx.__file__).resolve().parent):
        raise SystemExit(f"the qwen4_exp model is {rec['model_module']}, not oMLX's vendored one: the patch did not apply")
    return model, rec


class OmlxTaps:
    """The quantized linears' inputs at oMLX's call sites, into Sums, with a per-forward ledger (see the docstring)."""

    def __init__(self, model, sums: Sums):
        import mlx.nn as nn
        from mlx_vlm.models.switch_layers import SwitchLinear

        self.sums = sums
        lm = model.language_model
        self.site_of: Dict[int, Tuple[str, str]] = {}  # id(linear) -> (site, consumer)
        self.consumers: Dict[str, Tuple[str, ...]] = {}  # site -> its consumers
        self.hc_of: Dict[int, Tuple[str, str]] = {}  # id(hyper-connection) -> (down site, down consumer)
        self.bank_of: Dict[int, Tuple[str, str]] = {}  # id(SwitchLinear) -> (layer, gate | up | down)
        hc_type = type(lm.model.hyper_connection_mixer)
        lpfx = f"{PFX}.layers."
        for rel, m in lm.named_modules():
            if rel == "lm_head":
                name = "lm_head"
            elif rel.startswith("model."):
                name = f"{PFX}.{rel[len('model.'):]}"
            else:
                continue  # the MTP head, when attached: not in this forward
            if isinstance(m, hc_type):
                for site_tail, leaf in HC_INPUTS:
                    self._add(f"{name}.{site_tail}", f"{name}.{leaf}", getattr(m, leaf))
                self.hc_of[id(m)] = (f"{name}.down_in", f"{name}.input_mix_weight_down")
            elif isinstance(m, SwitchLinear):
                owner, _, proj = name.rpartition(".mlp.switch_mlp.")
                if not owner or proj not in BANK_PROJ:
                    raise SystemExit(f"{name}: a SwitchLinear outside mlp.switch_mlp.{{gate,up,down}}_proj")
                self.bank_of[id(m)] = (owner, BANK_PROJ[proj])
            elif name == "lm_head":
                self._add("lm_head.in", "lm_head", m)
            elif isinstance(m, nn.Linear) and name.startswith(lpfx):
                li, _, tail = name[len(lpfx):].partition(".")
                if tail in SITE_OF_CONSUMER:
                    self._add(f"{lpfx}{li}.{SITE_OF_CONSUMER[tail][0]}", name, m, SITE_OF_CONSUMER[tail][1])
        # each site's consumers in Qwen4TrainableModel's order
        self.consumers = {s: tuple(c for _, c in sorted(cs)) for s, cs in self.consumers.items()}
        self.n_banks = len({v[0] for v in self.bank_of.values()})
        self.stash: Dict[str, Optional["mx.array"]] = {}
        self.seen: Dict[str, Dict[str, str]] = {}
        self.bank_state: Dict[str, dict] = {}
        self.rows = 0
        self._install(nn.Linear, SwitchLinear, type(lm.model.layers[0]), sys.modules[hc_type.__module__].hc_fused)

    def _add(self, site: str, consumer: str, linear, order: int = 0) -> None:
        if id(linear) in self.site_of:
            raise SystemExit(f"{consumer}: one module under two names ({self.site_of[id(linear)]})")
        self.site_of[id(linear)] = (site, consumer)
        self.consumers[site] = self.consumers.get(site, ()) + ((order, consumer),)

    def _install(self, linear_cls, switch_cls, layer_cls, hc_fused) -> None:
        taps = self
        lin_call, sw_call, layer_call = linear_cls.__call__, switch_cls.__call__, layer_cls.__call__
        norm, write_norm = hc_fused._kernel_norm, hc_fused._kernel_write_norm

        def linear(self_, x):
            rec = taps.site_of.get(id(self_))
            if rec is not None:
                taps._arrive(rec[0], rec[1], x, "linear")
            return lin_call(self_, x)

        def switch(self_, x, indices, sorted_indices=False):
            rec = taps.bank_of.get(id(self_))
            if rec is not None:
                taps._bank(rec[0], rec[1], x, indices, sorted_indices)
            return sw_call(self_, x, indices, sorted_indices=sorted_indices)

        def kernel_norm(module, *a, **k):
            out = norm(module, *a, **k)
            rec = taps.hc_of.get(id(module))
            if rec is not None:
                taps._arrive(rec[0], rec[1], out, "norm")
            return out

        def kernel_write_norm(module, *a, **k):
            out = write_norm(module, *a, **k)
            rec = taps.hc_of.get(id(module))
            if rec is not None:
                taps._arrive(rec[0], rec[1], out[1], "norm")
            return out

        def layer(self_, *a, **k):
            out = layer_call(self_, *a, **k)
            mx.eval(out)
            taps.sums.flush()
            taps._close()
            return out

        linear_cls.__call__, switch_cls.__call__, layer_cls.__call__ = linear, switch, layer
        hc_fused._kernel_norm, hc_fused._kernel_write_norm = kernel_norm, kernel_write_norm

    @staticmethod
    def _same(x, ref) -> bool:
        if x is ref:
            return True
        K = int(ref.shape[-1])
        return int(x.shape[-1]) == K and x.size == ref.size and bool(mx.array_equal(x.reshape(-1, K), ref.reshape(-1, K)))

    def _arrive(self, site: str, consumer: str, x, source: str) -> None:
        seen = self.seen.setdefault(site, {})
        if site not in self.stash:
            K = int(x.shape[-1])
            if x.size != self.rows * K:
                raise RuntimeError(f"{site}: {consumer} got {x.size // K} rows, the forward has {self.rows}")
            self.sums.tap(site, x, self.consumers[site])
            self.stash[site] = x
            seen[consumer] = source
            return
        ref = self.stash[site]
        if ref is None:
            raise RuntimeError(f"{site}: {consumer} called after its layer ended (oMLX splits this site)")
        if consumer in seen and not (seen[consumer] == "norm" and source == "linear"):
            raise RuntimeError(f"{site}: {consumer} called twice in one forward")
        if not self._same(x, ref):
            raise RuntimeError(f"{site}: {consumer}'s input is not {next(iter(seen))}'s (oMLX splits this site)")
        seen[consumer] = seen.get(consumer, "") + ("+" if consumer in seen else "") + source

    def _bank(self, lb: str, role: str, x, indices, sorted_indices: bool) -> None:
        st = self.bank_state.setdefault(lb, {"gu": set(), "down": False, "x": None, "idx": None})
        if not sorted_indices:
            raise RuntimeError(f"{lb}.switch_mlp.{role}: unsorted indices (the per-expert sums need the sorted slots)")
        if role in ("gate", "up"):
            if role in st["gu"] or st["down"]:
                raise RuntimeError(f"{lb}.switch_mlp: {role} called twice or after down in one forward")
            if st["x"] is None:
                st["x"], st["idx"] = x, indices
            elif not (self._same(x, st["x"]) and self._same(indices, st["idx"])):
                raise RuntimeError(f"{lb}.switch_mlp: gate and up see different inputs")
            st["gu"].add(role)
            return
        if st["gu"] != {"gate", "up"} or st["down"]:
            raise RuntimeError(f"{lb}.switch_mlp.down: before gate and up, or twice in one forward")
        if not self._same(indices, st["idx"]):
            raise RuntimeError(f"{lb}.switch_mlp.down: other indices than gate / up")
        xs = st["x"].reshape(-1, int(st["x"].shape[-1]))
        if xs.shape[0] != self.rows * int(self.sums.topk):
            raise RuntimeError(f"{lb}: {xs.shape[0]} routed slots, want {self.rows} x {self.sums.topk}")
        self.sums.tap_experts(lb, xs, x.reshape(-1, int(x.shape[-1])), st["idx"].reshape(-1))
        st.update(down=True, x=None, idx=None)

    def _close(self) -> None:
        for s in self.stash:
            self.stash[s] = None

    def begin(self, rows: int) -> None:
        self.rows = rows
        self.stash, self.seen, self.bank_state = {}, {}, {}

    def end(self) -> None:
        bad = [f"{s}: tapped {sorted(self.seen.get(s, {}))}, want {list(c)}" for s, c in self.consumers.items()
               if set(self.seen.get(s, {})) != set(c)]
        bad += [f"{lb}: bank {st}" for lb, st in self.bank_state.items() if st["gu"] != {"gate", "up"} or not st["down"]]
        if len(self.bank_state) != self.n_banks:
            bad.append(f"{len(self.bank_state)} of {self.n_banks} expert layers ran")
        if bad:
            raise RuntimeError("oMLX forward ledger: " + "; ".join(bad[:8]))
        self._close()


def forward_batch_omlx(model, taps: OmlxTaps, toks: np.ndarray, sums: Sums, want_logits: bool):
    """One forward of b sequences through oMLX's language model; the layers are evaluated and summed one by one (the
    taps' layer wrapper); returns the logits [b * s, vocab] or None (unevaluated, never computed, when not wanted)."""
    tokens = mx.array(np.asarray(toks, dtype=np.int32))
    b, s = tokens.shape
    taps.begin(b * s)
    out = model.language_model(tokens)
    sums.flush()
    taps.end()
    if not want_logits:
        return None
    logits = out.logits.reshape(b * s, -1)
    mx.eval(logits)
    return logits


def forward_batch(model, toks: np.ndarray, ple_u16: np.ndarray, sums: Sums, want_logits: bool):
    """One forward of b sequences, evaluating and summing layer by layer; returns the logits [b * s, vocab] or None."""
    tokens = mx.array(np.asarray(toks, dtype=np.int32))
    b, s = tokens.shape
    ple = mx.array(ple_u16).view(mx.bfloat16).reshape(b, s, -1)
    h = mx.tile(model.embed_w[tokens].reshape(b, s, model.hidden), (1, 1, model.hc))
    for li, fn in enumerate(model.ckpt_fns):
        h = fn(h, ple if li == model.ple_idx else None, None, None)
        mx.eval(h)
        sums.flush()
    mixed, _ = model._hc_read(h, model.mixer)
    sums.tap("lm_head.in", mixed, ("lm_head",))
    logits = mx.matmul(mixed.reshape(b * s, model.hidden), model.lm_head_t) if want_logits else None
    mx.eval(mixed)
    sums.flush()
    if logits is not None:
        mx.eval(logits)
    return logits


def mem_guard(limit_gib: Optional[float], cache_gib: Optional[float]) -> None:
    """MLX's cache and memory limits and a 1 s thread that ends the process past limit_gib (yaqa_sketch.py's guard)."""
    if cache_gib is not None:
        mx.set_cache_limit(int(cache_gib * 2 ** 30))
    if limit_gib is None:
        return
    mx.set_memory_limit(int(limit_gib * 2 ** 30))
    import resource
    import threading

    def watch() -> None:
        while True:
            used = max((mx.get_active_memory() + mx.get_cache_memory()) / 2 ** 30,
                       resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 30)
            if used > limit_gib:
                log(f"MEMORY GUARD: MLX active + cache or peak RSS {used:.1f} GiB > {limit_gib:g} GiB: the process ends now")
                sys.stdout.flush()
                os._exit(3)
            time.sleep(1.0)

    threading.Thread(target=watch, name="mem-guard", daemon=True).start()
    log(f"memory guard: MLX cache limit {cache_gib} GiB, process ceiling {limit_gib:g} GiB")


def collect(args: argparse.Namespace) -> int:
    check_f32_matmul()
    split_info = check_split_matmul() if not args.no_nax else None
    if split_info is not None:
        log(f"matrix-unit f32 path measured: {split_info}")
    mem_guard(args.mem_limit_gib, args.cache_limit_gib)
    import quantize_hint4l as qh

    out = args.out
    part = out.with_name(out.name + ".partial")
    if out.exists() or part.exists():
        raise SystemExit(f"{out} or {part} exists: never overwritten (move leftovers to ~/hold/)")
    cfg = json.loads((args.model / "config.json").read_text())
    tc = cfg.get("text_config", cfg)
    tok_all = np.load(args.tokens, mmap_mode="r")
    if tok_all.ndim != 2:
        raise SystemExit(f"{args.tokens}: want int [sequences, ctx], got {tok_all.shape}")
    s0 = int(args.seq_start)
    if not 0 <= s0 < tok_all.shape[0]:
        raise SystemExit(f"--seq-start {s0} is outside the file's {tok_all.shape[0]} sequences")
    tok_all = tok_all[s0:]
    n_seq = tok_all.shape[0] if args.max_seqs is None else min(tok_all.shape[0], args.max_seqs)
    ctx = int(tok_all.shape[1])
    B = int(args.batch)
    split_layers = parse_layers(args.split_layers)
    split_at = int(args.split_at)
    if split_layers and (split_at % B or not 0 < split_at < n_seq):
        raise SystemExit(f"--split-at {split_at}: a multiple of --batch {B} inside (0, {n_seq})")
    calib_meta, tok_sha = calib_record(Path(args.tokens))
    log(f"calibration {args.tokens} sha256 {tok_sha} ({calib_meta.get('id', '?')}); {n_seq} x {ctx} tokens, batch {B}; "
        f"split layers {split_layers} at sequence {split_at}")

    if args.counts_only and split_layers:
        raise SystemExit("--counts-only forms no sums: drop --split-layers")
    fk = parse_layers(args.full_k_layers) if args.full_k_layers else None
    if fk is not None and (args.counts_only or split_layers):
        raise SystemExit("--full-k-layers sums those layers' experts only: drop --counts-only and --split-layers")
    sums = Sums(split_layers, nax=not args.no_nax, counts_only=args.counts_only, full_k_layers=fk)
    sums.n_experts = int(tc["num_experts"])
    sums.topk = int(tc["num_experts_per_tok"])
    log(f"loading the BF16 model {args.model} (forward {args.forward})")
    if args.forward == "omlx":
        model, fwd_rec = load_omlx(args.model)
        taps = OmlxTaps(model, sums)
        log(f"oMLX forward: {fwd_rec}; {len(taps.consumers)} trunk sites, {taps.n_banks} expert layers tapped")
    else:
        import e2e_kld_scale_ft as e2e
        model = make_model_class(e2e)(args.model, cfg)
        model.tap = sums.tap
        model.sums = sums
        fwd_rec = {"forward": "e2e", "model": "e2e_kld_scale_ft.Qwen4TrainableModel, BF16 routed experts"}
    t_start = time.perf_counter()
    nll0 = None
    for b0 in range(0, n_seq, B):
        b1 = min(n_seq, b0 + B)
        sums.cur_split = "fit" if b0 < split_at else "held"
        toks = np.asarray(tok_all[b0:b1])
        if args.forward == "omlx":
            logits = forward_batch_omlx(model, taps, toks, sums, want_logits=(b0 == 0))
        else:
            ple = e2e.precompute_ple_embeddings(args.model, tc, model.ple_idx, [np.ascontiguousarray(toks, dtype=np.int64)])[0]
            logits = forward_batch(model, toks, ple, sums, want_logits=(b0 == 0))
        if b0 == 0:
            lg = logits[: ctx - 1].astype(mx.float32)
            t0 = mx.array(np.asarray(toks[0, 1:], dtype=np.int32))
            nll = mx.mean(mx.logsumexp(lg, axis=-1) - mx.take_along_axis(lg, t0[:, None], axis=-1)[:, 0])
            nll0 = float(nll.item())
            log(f"sanity: next-token NLL on sequence 0 = {nll0:.3f} nats (ln vocab = {math.log(lg.shape[-1]):.2f})")
            if not math.isfinite(nll0) or nll0 > args.max_nll:
                raise SystemExit(f"STOP: sequence 0's NLL {nll0:.3f} > --max-nll {args.max_nll}: the BF16 model does not load right")
            del logits, lg
        if b1 == B or b1 % (16 * B) == 0 or b1 == n_seq:
            el = time.perf_counter() - t_start
            log(f"{b1}/{n_seq} sequences, {el:.0f} s ({el / b1:.2f} s a sequence; ETA {el / b1 * (n_seq - b1):.0f} s); "
                f"MLX active {mx.get_active_memory() / 2 ** 30:.1f} GiB")

    if args.counts_only:
        return write_counts(args, sums, part, out, fwd_rec, calib_meta, tok_sha, n_seq, ctx, B, nll0, t_start)
    if fk is not None:
        return write_full_k(args, sums, part, out, fwd_rec, calib_meta, tok_sha, s0, n_seq, ctx, B, nll0, t_start)

    # ── write ──
    part.mkdir(parents=True)
    (part / "sites").mkdir()
    (part / "h1").mkdir()
    if split_layers:
        (part / "split").mkdir()
    site_rec: Dict[str, dict] = {}
    for site in sorted(sums.K):
        K = sums.K[site]
        parts = {p: k for k in [(site, "all"), (site, "fit"), (site, "held")] for p in [k[1]] if k in sums.sums}
        total = np.zeros((K, K), dtype=np.float64)
        ntok = 0
        for p_, key in parts.items():
            raw = np.array(sums.sums[key]).astype(np.float64)
            total += raw
            ntok += sums.tokens[key]
            if p_ in ("fit", "held"):
                np.save(part / "split" / f"{site}.{p_}.npy", rotate_gram_full(raw / sums.tokens[key]))
            del sums.sums[key]
        Hr = rotate_gram_full(total / ntok)
        if not np.all(np.isfinite(Hr)):
            raise SystemExit(f"{site}: non-finite H1")
        np.save(part / "sites" / f"{site}.npy", Hr.astype(np.float32))
        for c in sums.consumers[site]:
            os.symlink(f"../sites/{site}.npy", part / "h1" / f"{c}.npy")
        site_rec[site] = {"K": K, "consumers": list(sums.consumers[site]), "tokens": ntok, "input_dtype": sums.dtypes[site],
                          "parts": {p_: sums.tokens[k] for p_, k in parts.items()}, "mean_diag": float(np.mean(np.diag(Hr)))}
        log(f"  {site}: K {K}, {ntok} tokens, mean diag {site_rec[site]['mean_diag']:.4e} -> {', '.join(sums.consumers[site])}")
    bank_rec: Dict[str, dict] = {}
    for bank in sorted(sums.experts):
        rec = sums.experts[bank]
        raw = np.array(rec["sum"]).astype(np.float64)  # [E, nb, 256, 256]
        cnt = rec["count"]
        per = rotate_gram_blocks(raw / np.maximum(cnt, 1)[:, None, None, None], rec["K"])
        bank_h = rotate_gram_blocks(raw.sum(axis=0) / max(int(cnt.sum()), 1), rec["K"])
        np.save(part / "h1" / f"{bank}.npy", per.astype(np.float32))
        np.save(part / "h1" / f"{bank}.tokens.npy", cnt.astype(np.int64))
        np.save(part / "h1" / f"{bank}.bank.npy", bank_h.astype(np.float32))
        bank_rec[bank] = {"E": rec["E"], "K": rec["K"], "tokens_total": int(cnt.sum()), "tokens_min": int(cnt.min()),
                          "tokens_median": float(np.median(cnt)), "tokens_max": int(cnt.max()),
                          "experts_below_K": int(np.sum(cnt < rec["K"]))}
        log(f"  {bank}: E {rec['E']}, K {rec['K']}, routed tokens min {cnt.min()} median {np.median(cnt):.0f} max {cnt.max()}")
        del sums.experts[bank]["sum"]

    # every tensor convert quantizes: has it an H1 of the right K?
    src_root, shards, wm, _ = qh.discover_shards(args.model)
    covered, missing = [], []
    for fname in shards:
        hdr, _ = qh.read_safetensors_header(src_root / fname)
        for k, meta in hdr.items():
            if k == "__metadata__":
                continue
            kind = qh.classify_tensor(k, meta["shape"])
            if kind is None:
                continue
            found = None
            for key in qh._hessian_keys(k):
                p = part / "h1" / f"{key}.npy"
                if p.exists():
                    found = np.load(p, mmap_mode="r").shape
                    break
            want_k = meta["shape"][-1]
            if found is None:
                missing.append(k)
            elif found[-1] != want_k and not (len(found) == 4 and found[-3] * 256 == want_k):
                raise SystemExit(f"{k}: H1 shape {found} does not match K {want_k}")
            else:
                covered.append(k)
    log(f"H1 covers {len(covered)} of {len(covered) + len(missing)} tensors convert quantizes; without H1: {missing}")
    meta = {
        "tool": "collect_h1.py", "tool_commit": tool_commit(), "model": str(args.model),
        "forward": fwd_rec["forward"], "forward_record": fwd_rec,
        "model_config_sha256": file_sha256(args.model / "config.json"),
        "calib": calib_meta.get("id"), "tokens_file": str(args.tokens), "tokens_sha256": tok_sha,
        "sequences": n_seq, "ctx": ctx, "batch": B, "nll_seq0": nll0,
        "seq_start": s0, "max_seqs": args.max_seqs, "sequence_range": [s0, s0 + n_seq],
        "split": {"layers": split_layers, "fit": [0, split_at], "held": [split_at, n_seq]} if split_layers else None,
        "basis": "H256-rotated (rotate_h256_f32's basis), mean over tokens, float64 rotation, stored f32",
        "trunk_form": "full K x K", "expert_form": "per-expert 256 x 256 diagonal blocks + tokens + token-weighted bank H",
        "sum_path": {"bf16 inputs": "matrix units, exact products, f32 accumulation" if not args.no_nax else "f32 matmul",
                     "other inputs": "f32 matmul (MLX_ENABLE_TF32=0)", "split_check": split_info},
        "sites": site_rec, "banks": bank_rec, "covered": len(covered), "without_h1": missing,
        "seconds": round(time.perf_counter() - t_start, 1),
    }
    meta["files"] = h1_files_record(part)
    (part / "meta.json").write_text(json.dumps(meta, indent=1) + "\n")
    part.rename(out)
    log(f"wrote {out} ({meta['seconds']} s)")
    return 0


def write_counts(args, sums: Sums, part: Path, out: Path, fwd_rec: dict, calib_meta: dict, tok_sha: str, n_seq: int,
                 ctx: int, B: int, nll0: Optional[float], t_start: float) -> int:
    """--counts-only's output: <out>/h1/<bank>.tokens.npy (each routed expert's routed-token count, the file
    splice_trunk.py mixfq --tokens and alloc_sens.py read) and meta.json; no H1."""
    (part / "h1").mkdir(parents=True)
    bank_rec: Dict[str, dict] = {}
    for bank in sorted(sums.experts):
        cnt = sums.experts[bank]["count"]
        np.save(part / "h1" / f"{bank}.tokens.npy", cnt.astype(np.int64))
        bank_rec[bank] = {"E": sums.experts[bank]["E"], "K": sums.experts[bank]["K"], "tokens_total": int(cnt.sum()),
                          "tokens_min": int(cnt.min()), "tokens_median": float(np.median(cnt)), "tokens_max": int(cnt.max())}
    want = {k: int(n_seq * ctx * sums.topk) for k in bank_rec}
    bad = [f"{k}: {r['tokens_total']} routed slots, want {want[k]}" for k, r in bank_rec.items() if r["tokens_total"] != want[k]]
    if bad or not bank_rec:
        raise SystemExit("STOP routed-slot counts: " + ("; ".join(bad[:4]) or "no expert bank tapped"))
    meta = {
        "tool": "collect_h1.py", "tool_commit": tool_commit(), "model": str(args.model), "counts_only": True,
        "forward": fwd_rec["forward"], "forward_record": fwd_rec,
        "model_config_sha256": file_sha256(args.model / "config.json"),
        "calib": calib_meta.get("id"), "tokens_file": str(args.tokens), "tokens_sha256": tok_sha,
        "sequences": n_seq, "ctx": ctx, "batch": B, "nll_seq0": nll0,
        "site_tokens": {f"{s}/{p}": n for (s, p), n in sorted(sums.tokens.items())}, "banks": bank_rec,
        "seconds": round(time.perf_counter() - t_start, 1),
    }
    (part / "meta.json").write_text(json.dumps(meta, indent=1) + "\n")
    part.rename(out)
    log(f"wrote {out}: routed-token counts of {len(bank_rec)} banks ({meta['seconds']} s)")
    return 0


def write_full_k(args, sums: Sums, part: Path, out: Path, fwd_rec: dict, calib_meta: dict, tok_sha: str, s0: int,
                 n_seq: int, ctx: int, B: int, nll0: Optional[float], t_start: float) -> int:
    """--full-k-layers' output: per summed bank, h1/<bank>.npy f32 [E, K, K] (each expert's mean x^T x over its routed
    tokens, rotated into the H256 basis like the blocks form, quantize_hint4l.py --hessians reads it as per-expert
    full-K), h1/<bank>.bank.npy [K, K] (the token-weighted bank H) and h1/<bank>.tokens.npy; meta.json."""
    (part / "h1").mkdir(parents=True)
    bank_rec: Dict[str, dict] = {}
    for bank in sorted(sums.experts):
        rec = sums.experts[bank]
        if rec["sum"] is None:
            continue
        raw = np.array(rec["sum"]).astype(np.float64)  # [E, K, K]
        cnt = rec["count"]
        K = rec["K"]
        per = np.lib.format.open_memmap(part / "h1" / f"{bank}.npy", mode="w+", dtype=np.float32, shape=raw.shape)
        for e in range(raw.shape[0]):
            per[e] = rotate_gram_full(raw[e] / max(int(cnt[e]), 1)).astype(np.float32)
        per.flush()
        del per
        bank_h = rotate_gram_full(raw.sum(axis=0) / max(int(cnt.sum()), 1))
        if not np.all(np.isfinite(bank_h)):
            raise SystemExit(f"{bank}: non-finite H1")
        np.save(part / "h1" / f"{bank}.bank.npy", bank_h.astype(np.float32))
        np.save(part / "h1" / f"{bank}.tokens.npy", cnt.astype(np.int64))
        bank_rec[bank] = {"E": rec["E"], "K": K, "form": "full", "tokens_total": int(cnt.sum()), "tokens_min": int(cnt.min()),
                          "tokens_median": float(np.median(cnt)), "tokens_max": int(cnt.max()),
                          "experts_below_K": int(np.sum(cnt < K))}
        log(f"  {bank}: E {rec['E']}, K {K} full, routed tokens min {cnt.min()} median {np.median(cnt):.0f} max {cnt.max()}")
        del raw
        rec["sum"] = None
    if not bank_rec:
        raise SystemExit("STOP --full-k-layers summed no bank (no such layer in this forward)")
    meta = {
        "tool": "collect_h1.py", "tool_commit": tool_commit(), "model": str(args.model), "expert_form": "full",
        "full_k_layers": sorted(sums.full_k_layers), "forward": fwd_rec["forward"], "forward_record": fwd_rec,
        "model_config_sha256": file_sha256(args.model / "config.json"),
        "calib": calib_meta.get("id"), "tokens_file": str(args.tokens), "tokens_sha256": tok_sha,
        "seq_start": s0, "sequences": n_seq, "ctx": ctx, "batch": B, "nll_seq0": nll0,
        "basis": "H256-rotated (rotate_h256_f32's basis), mean over each expert's routed tokens, float64 rotation, stored f32",
        "banks": bank_rec, "seconds": round(time.perf_counter() - t_start, 1),
    }
    (part / "meta.json").write_text(json.dumps(meta, indent=1) + "\n")
    part.rename(out)
    log(f"wrote {out}: full-K H1 of {len(bank_rec)} banks ({meta['seconds']} s)")
    return 0


def _rel_fro(a: np.ndarray, b: np.ndarray, axes=None) -> np.ndarray:
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    return np.sqrt(np.sum((a - b) ** 2, axis=axes)) / np.maximum(np.sqrt(np.sum(b ** 2, axis=axes)), 1e-300)


def compare(args: argparse.Namespace) -> int:
    """Two H1 dirs: the same sites and banks (else exit 1), and each one's relative Frobenius difference (new vs ref)."""
    new, ref = args.new, args.ref
    mn, mr = (json.loads((d / "meta.json").read_text()) for d in (new, ref))
    print(f"compare: new {new} ({mn.get('forward', 'e2e')}, {mn['sequences']} x {mn['ctx']}) "
          f"vs ref {ref} ({mr.get('forward', 'e2e')}, {mr['sequences']} x {mr['ctx']})")
    fails: List[str] = []
    sn, sr = mn["sites"], mr["sites"]
    for tag, only in (("new", set(sn) - set(sr)), ("ref", set(sr) - set(sn))):
        if only:
            fails.append(f"sites only in {tag}: {sorted(only)}")
    out = {"trunk": {}, "banks": {}}
    for site in sorted(set(sn) & set(sr)):
        a, b = sn[site], sr[site]
        if (a["K"], a["consumers"], a["tokens"]) != (b["K"], b["consumers"], b["tokens"]):
            fails.append(f"{site}: new K {a['K']} {a['consumers']} {a['tokens']} tokens, ref K {b['K']} {b['consumers']} {b['tokens']}")
            continue
        A, Bm = np.load(new / "sites" / f"{site}.npy"), np.load(ref / "sites" / f"{site}.npy")
        if A.shape != Bm.shape or not np.all(np.isfinite(A)):
            fails.append(f"{site}: new {A.shape} finite {bool(np.all(np.isfinite(A)))}, ref {Bm.shape}")
            continue
        out["trunk"][site] = float(_rel_fro(A, Bm))
        print(f"  trunk {site}: K {a['K']}, rel Frobenius {out['trunk'][site]:.3e}")
    bn, br = mn["banks"], mr["banks"]
    for tag, only in (("new", set(bn) - set(br)), ("ref", set(br) - set(bn))):
        if only:
            fails.append(f"banks only in {tag}: {sorted(only)}")
    for bank in sorted(set(bn) & set(br)):
        a, b = bn[bank], br[bank]
        if (a["E"], a["K"], a["tokens_total"]) != (b["E"], b["K"], b["tokens_total"]):
            fails.append(f"{bank}: new E {a['E']} K {a['K']} {a['tokens_total']} slots, ref E {b['E']} K {b['K']} {b['tokens_total']}")
            continue
        tn, tr = np.load(new / "h1" / f"{bank}.tokens.npy"), np.load(ref / "h1" / f"{bank}.tokens.npy")
        Pn, Pr = np.load(new / "h1" / f"{bank}.npy", mmap_mode="r"), np.load(ref / "h1" / f"{bank}.npy", mmap_mode="r")
        if Pn.shape != Pr.shape or tn.shape != tr.shape or Pn.shape[0] != a["E"]:
            fails.append(f"{bank}: new {Pn.shape} / {tn.shape} tokens, ref {Pr.shape} / {tr.shape}")
            continue
        per = _rel_fro(Pn, Pr, axes=(1, 2, 3))
        both = (tn >= a["K"]) & (tr >= a["K"])
        rec = {"bank_h": float(_rel_fro(np.load(new / "h1" / f"{bank}.bank.npy"), np.load(ref / "h1" / f"{bank}.bank.npy"))),
               "experts_compared": int(both.sum()),
               "expert_median": float(np.median(per[both])) if both.any() else None,
               "expert_worst": float(per[both].max()) if both.any() else None,
               "routing_moved": float(np.abs(tn - tr).sum() / 2 / max(int(tr.sum()), 1))}
        out["banks"][bank] = rec
        print(f"  bank {bank}: bank H {rec['bank_h']:.3e}; {rec['experts_compared']} experts >= K tokens in both: median "
              f"{rec['expert_median']}, worst {rec['expert_worst']}; routed slots moved {rec['routing_moved']:.3%}")
    tv = np.array(list(out["trunk"].values()))
    pooled = [v for r in out["banks"].values() for v in ([r["expert_median"]] if r["expert_median"] is not None else [])]
    worst = [r["expert_worst"] for r in out["banks"].values() if r["expert_worst"] is not None]
    bh = np.array([r["bank_h"] for r in out["banks"].values()])
    summ = {"trunk_sites": int(tv.size), "trunk_median": float(np.median(tv)) if tv.size else None,
            "trunk_worst": float(tv.max()) if tv.size else None,
            "trunk_worst_site": max(out["trunk"], key=out["trunk"].get) if tv.size else None,
            "banks": int(bh.size), "bank_h_median": float(np.median(bh)) if bh.size else None,
            "bank_h_worst": float(bh.max()) if bh.size else None,
            "expert_median_of_bank_medians": float(np.median(pooled)) if pooled else None,
            "expert_worst": float(max(worst)) if worst else None,
            "routing_moved_median": float(np.median([r["routing_moved"] for r in out["banks"].values()])) if bh.size else None}
    out["summary"], out["fails"] = summ, fails
    print(f"summary: {json.dumps(summ)}")
    if args.json:
        args.json.write_text(json.dumps(out, indent=1) + "\n")
    for f in fails[:20]:
        print(f"FAIL {f}")
    print("STRUCTURE PASS" if not fails else f"STRUCTURE FAIL: {len(fails)} mismatches")
    return 0 if not fails else 1


def selftest(args: argparse.Namespace) -> int:
    """The rotation of a Gram against the Gram of rotated inputs (float64), and Sums against NumPy, on random data."""
    from tests.reference.rounders import rotate_h256_f32  # the f32 CPU rotation, the reference

    rng = np.random.default_rng(7)
    for K in (256, 512, 2048):
        X = rng.standard_normal((700, K)).astype(np.float32)
        Xr = rotate_h256_f32(X).astype(np.float64)
        ref = Xr.T @ Xr
        got = rotate_gram_full(X.astype(np.float64).T @ X.astype(np.float64))
        err = float(np.max(np.abs(got - ref)) / np.max(np.abs(ref)))
        nb = K // 256
        gb = rotate_gram_blocks(np.stack([(X[:, b * 256:(b + 1) * 256].astype(np.float64).T @ X[:, b * 256:(b + 1) * 256].astype(np.float64))
                                          for b in range(nb)]), K)
        refb = np.stack([ref[b * 256:(b + 1) * 256, b * 256:(b + 1) * 256] for b in range(nb)])
        errb = float(np.max(np.abs(gb - refb)) / np.max(np.abs(refb)))
        assert err < 1e-6 and errb < 1e-6, (K, err, errb)
        print(f"[selftest] K {K}: rotated Gram vs Gram of rotated inputs: full {err:.1e}, blocks {errb:.1e}")
    check_f32_matmul()
    info = check_split_matmul()
    print(f"[selftest] f32 matmul full f32; matrix-unit path {info}")
    for nax in (False, True):
        sums = Sums([0], nax=nax)
        sums.n_experts = 4
        xs = [rng.standard_normal((2, 64, 512)).astype(np.float32) for _ in range(3)]
        for i, x in enumerate(xs):
            sums.cur_split = "fit" if i < 2 else "held"
            sums.tap("model.language_model.layers.0.self_attn.in", mx.array(x).astype(mx.bfloat16), ("a", "b"))
            sums.tap("model.language_model.layers.1.self_attn.in", mx.array(x).astype(mx.bfloat16), ("c",))
            sums.tap("lm_head.in", mx.array(x), ("lm_head",))
            inds = np.sort(rng.integers(0, 4, 128))
            xe = rng.standard_normal((128, 512)).astype(np.float32)
            sums.tap_experts("model.language_model.layers.0", mx.array(xe).astype(mx.bfloat16),
                             mx.array(xe[:, :256]).astype(mx.bfloat16), mx.array(inds.astype(np.uint32)))
            sums.flush()
            if i == 0:
                xe0, inds0 = xe, inds
        xb = [np.array(mx.array(x).astype(mx.bfloat16).astype(mx.float32)).astype(np.float64).reshape(-1, 512) for x in xs]
        want = {("model.language_model.layers.0.self_attn.in", "fit"): xb[0].T @ xb[0] + xb[1].T @ xb[1],
                ("model.language_model.layers.0.self_attn.in", "held"): xb[2].T @ xb[2],
                ("model.language_model.layers.1.self_attn.in", "all"): sum(x_.T @ x_ for x_ in xb),
                ("lm_head.in", "all"): sum(x.reshape(-1, 512).astype(np.float64).T @ x.reshape(-1, 512).astype(np.float64) for x in xs)}
        for key, w in want.items():
            e = float(np.max(np.abs(np.array(sums.sums[key]).astype(np.float64) - w)) / np.max(np.abs(w)))
            assert e < 2e-6, (nax, key, e)
        rec = sums.experts["model.language_model.layers.0.mlp.experts.gate_up_proj"]
        assert int(rec["count"].sum()) == 3 * 128
        print(f"[selftest] Sums (matrix units {nax}): trunk sums and parts match float64; expert counts OK")
    # one expert's blocks, one batch, against NumPy
    sums = Sums([], nax=True)
    sums.n_experts = 4
    sums.tap_experts("L", mx.array(xe0).astype(mx.bfloat16), mx.array(xe0[:, :256]).astype(mx.bfloat16), mx.array(inds0.astype(np.uint32)))
    sums.flush()
    xq = np.array(mx.array(xe0).astype(mx.bfloat16).astype(mx.float32)).astype(np.float64)
    got = np.array(sums.experts["L.mlp.experts.gate_up_proj"]["sum"]).astype(np.float64)
    for e in range(4):
        xe_ = xq[inds0 == e]
        for b in range(2):
            w = xe_[:, b * 256:(b + 1) * 256].T @ xe_[:, b * 256:(b + 1) * 256]
            assert np.max(np.abs(got[e, b] - w)) <= 2e-6 * max(1.0, np.max(np.abs(w))), (e, b)
    print("[selftest] per-expert diagonal blocks match float64")
    # --counts-only: the same routed-token counts as the full sums, every expert's count, and no sum formed
    full, cnt_only = Sums([], nax=True), Sums([], nax=True, counts_only=True)
    batches = ((xe0, inds0), (xe0[:64], np.sort(rng.integers(0, 4, 64))))  # the same two batches for both
    for s_ in (full, cnt_only):
        s_.n_experts = 4
        for x, inds in batches:
            s_.tap("lm_head.in", mx.array(x).astype(mx.bfloat16), ("lm_head",))
            s_.tap_experts("L", mx.array(x).astype(mx.bfloat16), mx.array(x[:, :256]).astype(mx.bfloat16), mx.array(inds.astype(np.uint32)))
            s_.flush()
    for proj in ("gate_up_proj", "down_proj"):
        a_, b_ = full.experts[f"L.mlp.experts.{proj}"], cnt_only.experts[f"L.mlp.experts.{proj}"]
        assert np.array_equal(a_["count"], b_["count"]) and int(b_["count"].sum()) == 128 + 64, (proj, b_["count"])
        assert b_["sum"] is None and a_["sum"] is not None, proj
    assert not cnt_only.sums and cnt_only.tokens == full.tokens, (cnt_only.sums.keys(), cnt_only.tokens, full.tokens)
    print("[selftest] --counts-only: the full run's routed-token counts, no sum formed")
    # --full-k-layers: a named layer's experts get their whole K x K (float64 by hand), its 256-blocks are the blocks
    # form's sums, another layer gets counts only, and no trunk sum is formed
    fk, blk = Sums([], nax=True, full_k_layers=[3]), Sums([], nax=True)
    for s_ in (fk, blk):
        s_.n_experts = 4
        for x, inds in batches:
            s_.tap("lm_head.in", mx.array(x).astype(mx.bfloat16), ("lm_head",))
            for lb in ("model.language_model.layers.3", "model.language_model.layers.13"):
                s_.tap_experts(lb, mx.array(x).astype(mx.bfloat16), mx.array(x[:, :256]).astype(mx.bfloat16), mx.array(inds.astype(np.uint32)))
            s_.flush()
    g3 = fk.experts["model.language_model.layers.3.mlp.experts.gate_up_proj"]
    g13 = fk.experts["model.language_model.layers.13.mlp.experts.gate_up_proj"]
    got = np.array(g3["sum"]).astype(np.float64)
    assert got.shape == (4, 512, 512) and g13["sum"] is None and not fk.sums, (got.shape, g13["sum"] is None, list(fk.sums))
    assert np.array_equal(g13["count"], blk.experts["model.language_model.layers.13.mlp.experts.gate_up_proj"]["count"])
    xq_all = [np.array(mx.array(x).astype(mx.bfloat16).astype(mx.float32)).astype(np.float64) for x, _ in batches]
    for e in range(4):
        want = sum(xq[inds == e].T @ xq[inds == e] for xq, (_, inds) in zip(xq_all, batches))
        assert np.max(np.abs(got[e] - want)) <= 2e-6 * max(1.0, np.max(np.abs(want))), e
    gb = np.array(blk.experts["model.language_model.layers.3.mlp.experts.gate_up_proj"]["sum"]).astype(np.float64)
    for b in range(2):
        assert np.allclose(got[:, b * 256:(b + 1) * 256, b * 256:(b + 1) * 256], gb[:, b], rtol=1e-6, atol=1e-6), b
    assert layer_of("model.language_model.layers.13") == 13 and layer_of("mtp.layers.0.x") is None
    print("[selftest] --full-k-layers: whole K x K per expert (float64 by hand), its 256-blocks the blocks form, other layers counted only")
    print("SELFTEST PASSED")
    return 0


def build_parser() -> argparse.ArgumentParser:
    """The command line: the one owner of collect's defaults (tests/standard_recipe_test.py parses through it). The
    defaults are the standard recipe's: --forward omlx, --batch 1."""
    ap = argparse.ArgumentParser(description="GPTQ H1 for every quantized linear of Qwen4-35B-A3B (MLX, a box)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("selftest")
    c = sub.add_parser("collect")
    c.add_argument("--model", type=Path, required=True, help="the BF16 source checkpoint")
    c.add_argument("--tokens", type=Path, required=True, help="int [sequences, ctx] .npy (yaqa_calib*.py)")
    c.add_argument("--out", type=Path, required=True, help="written as <out>.partial, renamed at the end")
    c.add_argument("--max-seqs", type=int, default=None)
    c.add_argument("--batch", type=int, default=1, help="sequences a forward (default 1, the standard recipe)")
    c.add_argument("--split-layers", type=str, default="", help="these layers' inputs also keep fit / held-out sums")
    c.add_argument("--split-at", type=int, default=1536, help="the first held-out sequence")
    c.add_argument("--max-nll", type=float, default=6.0)
    c.add_argument("--no-nax", action="store_true", help="every sum as plain f32 matmul (slower)")
    c.add_argument("--full-k-layers", default="", help="sum only these layers' routed experts, each expert's whole K x K")
    c.add_argument("--seq-start", type=int, default=0, help="the first calibration sequence read (with --max-seqs: a range)")
    c.add_argument("--counts-only", action="store_true",
                   help="write only each routed expert's routed-token counts (h1/<bank>.tokens.npy) and meta.json, no H1")
    c.add_argument("--mem-limit-gib", type=float, default=None)
    c.add_argument("--cache-limit-gib", type=float, default=None)
    c.add_argument("--forward", choices=("e2e", "omlx"), default="omlx",
                   help="omlx (the default, the standard recipe) = oMLX's own model (run in oMLX's Python), the forward "
                        "every shipped pack's H1 came from; e2e (experimental, named only) = e2e_kld_scale_ft.py's Qwen4")
    p = sub.add_parser("compare")
    p.add_argument("new", type=Path)
    p.add_argument("ref", type=Path)
    p.add_argument("--json", type=Path, default=None)
    return ap


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    if args.cmd == "selftest":
        return selftest(args)
    if args.cmd == "compare":
        return compare(args)
    return collect(args)


if __name__ == "__main__":
    raise SystemExit(main())
