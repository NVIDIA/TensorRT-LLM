# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""DRAFT_NORM_FOLD: the drafter's add + RMSNorm hand-offs folded into the GEMMs on both sides of them.

At 1..MAX_ROWS draft rows each drafter layer runs o_proj -> post-attention add + RMSNorm (DRAFT_NORM_MXFP8's
``add_rmsnorm_mxfp8``) -> gate_up (DRAFT_SWIGLU_EPI) and down -> the next layer's input add + RMSNorm -> qkv_proj. A
norm's row scale rsqrt(mean(s^2) + eps) needs the whole row, which no single CTA of the producer GEMM holds, so the
fold splits it:

* producer (the low-M kernel's NORM_FOLD epilogue on o_proj / down, ``kernels/lowm_mx_gemm.run_fold``): besides its
  output y, s = bf16(y + residual) (the norm's own add, rounded as it rounds the residual) into a buffer of this
  module (the residual itself is only read), the MXFP8 rows of u = bf16(s * gamma), and per row the sum of s^2 over
  each 128-column tile (48 partials);
* norm: launches nothing; returns (y, s) and publishes u's MXFP8 rows in ``drafter_mxfp8.NORM_SLOT`` with the partials;
* consumer: gate_up's SwiGLU epilogue (``m31_prewait_mx.run_swiglu(row_rstd=...)``) or qkv_proj's low-M ROW_RSTD
  epilogue (``run_rstd``) scales each accumulator row by rsqrt(sum of its partials / 6144 + eps).

9 of the 10 drafter norm sites a step (layer 0's input norm has no residual add; the final norm stays). Not bitwise:
the GEMM rounds u to MXFP8 instead of the normalized rows (rel-L2 vs the fp32 reference in the class of the served
path's own MXFP8 rounding). Every route the fold does not serve keeps the stock order: a producer only folds when the
norm before it armed it, a norm only skips its launch when its producer folded and its consumer takes the fold, and a
consumer that then cannot take it runs the stock add + RMSNorm on (y, residual) first (both are left intact).

Five-layer drafter chain microbenchmark (one GPU, cold weights, CUDA graph, PDL; o_proj -> norm -> gate_up SwiGLU ->
down -> norm -> qkv_proj against the fold, us a layer, 3 seeds): -4.1 / -4.3 / -4.4 / -4.1 at 7 / 14 / 21 / 28 rows
(removing both norm launches outright: -4.3 / -4.6 / -5.0 / -5.2); the two producer epilogues alone cost +0.6 / +0.5 /
+1.0 / +1.0. DEP4 accuracy pair (fold off vs on, GSM8K 1319 + natural acceptance length): GSM8K strict holds on every
fold-on read; GSM8K-phase acceptance length 3.437..3.447 on vs 3.473 / 3.583 on two fold-off reads (pooled -2.5 %,
inside the two fold-off reads' own 3.1 % spread); long-context acceptance length +0.1..+0.6 %.
"""

from __future__ import annotations

import weakref
from typing import Optional

import torch

from tensorrt_llm._torch.flashinfer_utils import get_env_enable_pdl
from tensorrt_llm.logger import logger

from .m31_switches import m31_disabled
from .merge_mxfp8 import scale_bytes

# TRTLLM_M31_DISABLE_DRAFT_NORM_FOLD
# Why: the folded drafter norms round u = s * gamma to MXFP8 instead of the normalized rows (not bitwise); the
#   GSM8K-phase acceptance length read 2.5 % lower pooled (inside the fold-off reads' own spread), GSM8K unchanged.
# Default: on.
# Turn off when: the drafter acceptance length matters more than the 4 us a drafter layer the fold saves.
DRAFT_NORM_FOLD = not m31_disabled("DRAFT_NORM_FOLD")
TAG = "[M3.1 DEP] DRAFT_NORM_FOLD"
#: Rows the fold takes (the SwiGLU epilogue's and the low-M kernel's shared band).
MAX_ROWS = 32
HIDDEN = 6144
#: One row count per low-M token tile (8 / 16 / 32) and per SwiGLU transform-warp count.
PREBUILD_ROWS = (1, 9, 17, 25)

# Per device: two buffer sets (0: written by o_proj, 1: by down), each {sum, q8, qsf, partials} of MAX_ROWS rows.
_BUFFERS: dict = {}
# producer module -> (set index, consumer norm module); norm -> (producer module it arms, gamma norm). Keyed weakly
# by the drafter's own modules, so the tables never keep a drafter alive after its model is gone.
_PRODUCERS: "weakref.WeakKeyDictionary[torch.nn.Module, tuple]" = weakref.WeakKeyDictionary()
_ARMS: "weakref.WeakKeyDictionary[torch.nn.Module, tuple]" = weakref.WeakKeyDictionary()
_LOGGED: set = set()
#: (producer id, rows, residual, gamma norm) armed by the norm before the producer.
_ARMED: list = [None]
#: (y data_ptr, rows, consumer norm, set index) after a producer folded.
_DONE: list = [None]
#: (x data_ptr, rows, partials, eps, y, residual, norm) published by a norm for its consumer.
_PENDING: list = [None]
_SITES: list = [0]


def _log_once(detail: str) -> None:
    if detail not in _LOGGED:
        _LOGGED.add(detail)
        logger.info(f"{TAG} {detail}")


def _kernel():
    from .kernels import lowm_mx_gemm

    return lowm_mx_gemm


def reserve(device: torch.device) -> None:
    if device in _BUFFERS:
        return
    _BUFFERS[device] = [
        dict(
            sum=torch.empty((MAX_ROWS, HIDDEN), dtype=torch.bfloat16, device=device),
            q8=torch.empty((MAX_ROWS, HIDDEN), dtype=torch.float8_e4m3fn, device=device),
            qsf=torch.zeros((scale_bytes(MAX_ROWS, HIDDEN),), dtype=torch.uint8, device=device),
            partials=torch.zeros((MAX_ROWS, HIDDEN // 128), dtype=torch.float32, device=device),
        )
        for _ in range(2)
    ]


def _views(device: torch.device, index: int, rows: int):
    full = _BUFFERS[device][index]
    return (
        full["sum"][:rows],
        full["q8"][:rows],
        full["qsf"][: scale_bytes(rows, HIDDEN)],
        full["partials"][:rows],
    )


def clear() -> None:
    _ARMED[0] = _DONE[0] = _PENDING[0] = None


def arm_after(norm, rows: int, residual: torch.Tensor) -> None:
    """After ``norm`` ran (any form): arm the producer after it (o_proj after an input norm, down after a
    post-attention norm) with the residual it adds, when that producer is a fold site at these rows."""
    _ARMED[0] = None
    site = _ARMS.get(norm)
    if site is None or not 1 <= rows <= MAX_ROWS or not isinstance(residual, torch.Tensor):
        return
    producer, gamma_norm = site
    if (
        residual.dtype != torch.bfloat16
        or residual.dim() != 2
        or tuple(residual.shape) != (rows, HIDDEN)
        or not residual.is_contiguous()
        or residual.data_ptr() % 16
    ):
        return
    _ARMED[0] = (id(producer), rows, residual, gamma_norm)


def armed_for(producer, rows: int) -> bool:
    """Whether the norm before ``producer`` armed its fold at ``rows`` rows."""
    armed = _ARMED[0]
    return armed is not None and armed[0] == id(producer) and armed[1] == rows


def run_producer(
    producer,
    act: torch.Tensor,
    act_sf: torch.Tensor,
    w8: torch.Tensor,
    w_sf: torch.Tensor,
    staged: bool,
) -> Optional[torch.Tensor]:
    """The producer GEMM with the NORM_FOLD epilogue when the norm before it armed ``producer`` at these rows, else
    None (the caller runs its own GEMM)."""
    armed, _ARMED[0] = _ARMED[0], None
    rows = int(act.shape[0])
    if armed is None or armed[0] != id(producer) or armed[1] != rows:
        return None
    site = _PRODUCERS.get(producer)
    if site is None:
        return None
    index, consumer = site
    _, _, residual, gamma_norm = armed
    kernel = _kernel()
    n, k = int(w8.shape[0]), int(w8.shape[1])
    if kernel.decline_reason(act, act_sf, w8, w_sf) is not None or n != HIDDEN:
        return None
    s, q8, qsf, partials = _views(act.device, index, rows)
    gamma = gamma_norm.weight
    if (
        kernel.fold_buffers_ok(rows, n, residual, gamma, s, q8, qsf, partials, act.device)
        is not None
    ):
        return None
    base = (kernel.staged_tactic if staged else kernel.default_tactic)(rows, n, k, 0)
    tactic = kernel.epi_tactic(base, n, k, kernel.EPI_NORM_FOLD)
    try:
        y = kernel.run_fold(
            act,
            act_sf.view(torch.uint8),
            w8,
            w_sf.view(torch.uint8),
            residual,
            gamma,
            s,
            q8,
            qsf,
            partials,
            tactic=tactic,
            use_pdl=get_env_enable_pdl(),
        )
    except Exception as err:  # noqa: BLE001 - eager: this call keeps the stock order
        if torch.cuda.is_current_stream_capturing():
            raise
        logger.warning(f"{TAG}: producer [{n}, {k}] declined: {type(err).__name__}: {err}")
        return None
    _DONE[0] = (y.data_ptr(), rows, consumer, index)
    _log_once(f"taken: producer [{n}, {k}] NORM_FOLD epilogue at {rows} rows ({tactic})")
    return y


def norm_take(norm, x: torch.Tensor, residual) -> Optional[tuple]:
    """At ``norm``: when its producer folded ``x`` and the consumer after it takes the fold, publish the fold to that
    consumer and return (x, the residual sum); else None (the norm runs as before)."""
    done, _DONE[0] = _DONE[0], None
    _PENDING[0] = None
    if done is None or not isinstance(residual, torch.Tensor) or x.dim() != 2:
        return None
    ptr, rows, consumer, index = done
    if consumer is not norm or x.data_ptr() != ptr or x.shape[0] != rows:
        return None
    from . import drafter_mxfp8

    s, q8, qsf, partials = _views(x.device, index, rows)
    drafter_mxfp8.NORM_SLOT.publish(x, q8, qsf)
    _PENDING[0] = (ptr, rows, partials, float(norm.variance_epsilon), x, residual, norm)
    _log_once(f"taken: norm launch folded at {rows} rows")
    return x, s


def pending(x: torch.Tensor) -> Optional[tuple]:
    """(partials, eps) when ``x`` is a folded norm's output whose MXFP8 rows NORM_SLOT holds (not cleared)."""
    rec = _PENDING[0]
    if rec is None or x.data_ptr() != rec[0] or x.shape[0] != rec[1]:
        return None
    return rec[2], rec[3]


def materialize(x: torch.Tensor) -> Optional[tuple]:
    """For a consumer that cannot take the fold of ``x``: the stock add + RMSNorm on (y, residual) into the norm's
    hand-off buffers (x becomes the normalized rows, as the stock norm leaves them); returns their (q8, sf) (also
    published in NORM_SLOT), or None when ``x`` is not a folded output."""
    rec, _PENDING[0] = _PENDING[0], None
    if rec is None or x.data_ptr() != rec[0] or x.shape[0] != rec[1]:
        return None
    from ..ops import add_rmsnorm as _native
    from . import draft_norm_mxfp8 as _dnm
    from . import drafter_mxfp8

    _, rows, _, eps, y, residual, norm = rec
    buffers = _dnm.handoff(norm, y, residual)
    if buffers is None:
        raise RuntimeError(f"{TAG}: no hand-off buffers to materialize the norm at {rows} rows")
    _native.add_rmsnorm_mxfp8(
        y, residual, norm.weight, eps, *buffers, enable_pdl=get_env_enable_pdl()
    )
    drafter_mxfp8.NORM_SLOT.publish(y, *buffers)
    _log_once(f"materialized: a consumer did not take the fold at {rows} rows (stock norm run)")
    return buffers


def clear_pending(kind: str, rows: int) -> None:
    """A consumer (``kind``) took the fold at ``rows`` rows."""
    _PENDING[0] = None
    _log_once(f"taken: {kind} row scale in the epilogue at {rows} rows")


def run_rstd(
    act: torch.Tensor,
    act_sf: torch.Tensor,
    w8: torch.Tensor,
    w_sf: torch.Tensor,
    rec: tuple,
    staged: bool = True,
) -> Optional[torch.Tensor]:
    """qkv_proj on the folded rows: the low-M kernel's ROW_RSTD epilogue, or None where it does not take them."""
    kernel = _kernel()
    rows, (n, k) = int(act.shape[0]), (int(w8.shape[0]), int(w8.shape[1]))
    partials, eps = rec
    if kernel.decline_reason(act, act_sf, w8, w_sf) is not None or k != HIDDEN:
        return None
    base = (kernel.staged_tactic if staged else kernel.default_tactic)(rows, n, k, 0)
    tactic = kernel.epi_tactic(base, n, k, kernel.EPI_ROW_RSTD, eps)
    try:
        out = kernel.run_rstd(
            act,
            act_sf.view(torch.uint8),
            w8,
            w_sf.view(torch.uint8),
            partials,
            tactic=tactic,
            use_pdl=get_env_enable_pdl(),
        )
    except Exception as err:  # noqa: BLE001
        if torch.cuda.is_current_stream_capturing():
            raise
        logger.warning(f"{TAG}: consumer [{n}, {k}] declined: {type(err).__name__}: {err}")
        return None
    return out


def decline_reason(draft_model) -> Optional[str]:
    """Why the drafter takes no fold, or None."""
    if not DRAFT_NORM_FOLD:
        return "off (TRTLLM_M31_DISABLE_DRAFT_NORM_FOLD=1)"
    if draft_model is None:
        return "no drafter"
    if not get_env_enable_pdl():
        return "PDL is off"
    if getattr(draft_model, "has_block_conv", False) or getattr(
        draft_model, "_dflash_fused_ar_norm", False
    ):
        return "the drafter has block convolutions or a fused all-reduce + norm"
    return None


def _site_reason(layer, nxt) -> tuple:
    """(o_proj site ok, down site ok) of drafter layer ``layer`` (``nxt`` the next layer or None)."""
    from . import draft_norm_mxfp8 as _dnm
    from . import drafter_mxfp8

    attn, mlp = getattr(layer, "self_attn", None), getattr(layer, "mlp", None)
    o_proj = getattr(attn, "o_proj", None)
    post = getattr(layer, "post_attention_layernorm", None)
    ok_o = (
        o_proj is not None
        and o_proj.__dict__.get(drafter_mxfp8.ATTR) is not None
        and getattr(attn, "g_proj", None) is None
        and post is not None
        and post.__dict__.get(_dnm.ATTR) is not None
        and mlp is not None
        and getattr(mlp, "gate_up_proj", None) is not None
        and mlp.gate_up_proj.__dict__.get(drafter_mxfp8.SWIGLU_EPI_ATTR) is not None
    )
    ok_d = False
    if nxt is not None and mlp is not None and mlp.__dict__.get(drafter_mxfp8.ATTR) is not None:
        inp = getattr(nxt, "input_layernorm", None)
        qkv = getattr(getattr(nxt, "self_attn", None), "qkv_proj", None)
        ok_d = (
            mlp.gate_up_proj.__dict__.get(drafter_mxfp8.SWIGLU_EPI_ATTR) is not None
            and inp is not None
            and inp.__dict__.get(_dnm.ATTR) is not None
            and qkv is not None
            and qkv.__dict__.get(drafter_mxfp8.ATTR) is not None
        )
    return ok_o, ok_d


def install(draft_model) -> int:
    """Register the fold sites (call after drafter_mxfp8.install and draft_norm_mxfp8.install) and build every kernel
    variant they take outside capture; returns the sites (0 when declined or a variant does not build)."""
    _PRODUCERS.clear()
    _ARMS.clear()
    clear()
    _SITES[0] = 0
    reason = decline_reason(draft_model)
    if reason is not None:
        _log_once(f"not installed: {reason}")
        return 0
    layers = list(getattr(getattr(draft_model, "model", None), "layers", []) or [])
    for i, layer in enumerate(layers):
        nxt = layers[i + 1] if i + 1 < len(layers) else None
        ok_o, ok_d = _site_reason(layer, nxt)
        if ok_o:
            post = layer.post_attention_layernorm
            _PRODUCERS[layer.self_attn.o_proj] = (0, post)
            _ARMS[layer.input_layernorm] = (layer.self_attn.o_proj, post)
        if ok_d:
            inp = nxt.input_layernorm
            _PRODUCERS[layer.mlp] = (1, inp)
            _ARMS[layer.post_attention_layernorm] = (layer.mlp, inp)
    if not _PRODUCERS:
        _log_once(
            "not installed: no fold site (needs MXDRAFT routes, the norm hand-offs and DRAFT_SWIGLU_EPI)"
        )
        return 0
    device = next(iter(layers[0].parameters())).device
    if device.type != "cuda":
        return 0
    reserve(device)
    if not _prebuild(layers):
        _PRODUCERS.clear()
        _ARMS.clear()
        _log_once("not installed: a kernel variant did not build")
        return 0
    _SITES[0] = len(_PRODUCERS)
    return _SITES[0]


def _prebuild(layers) -> bool:
    """One eager call of every producer / consumer variant (PREBUILD_ROWS) on zero rows, outside capture."""
    from . import drafter_mxfp8
    from .ops import m31_prewait_mx as _prewait

    if torch.cuda.is_current_stream_capturing():
        return False
    kernel = _kernel()
    done: set = set()
    for layer in layers:
        mlp = layer.mlp
        for module, w in ((layer.self_attn.o_proj, None), (mlp, None)):
            if module not in _PRODUCERS:
                continue
            w8, w_sf = (
                module.__dict__[drafter_mxfp8.ATTR]
                if module is not mlp
                else mlp.__dict__[drafter_mxfp8.ATTR]
            )
            n, k = int(w8.shape[0]), int(w8.shape[1])
            lowm = drafter_mxfp8.DRAFT_LOWM_SHAPES.get((n, k))
            if lowm is None:
                return False
            for rows in PREBUILD_ROWS:
                staged = lowm[1] is None or rows < lowm[1]
                key = ("fold", n, k, rows, staged)
                if key in done:
                    continue
                done.add(key)
                act = torch.zeros((rows, k), dtype=torch.float8_e4m3fn, device=w8.device)
                act_sf = torch.zeros(scale_bytes(rows, k), dtype=torch.uint8, device=w8.device)
                res = torch.zeros((rows, n), dtype=torch.bfloat16, device=w8.device)
                gamma = _PRODUCERS[module][1].weight
                s, q8, qsf, partials = _views(w8.device, 0, rows)
                base = (kernel.staged_tactic if staged else kernel.default_tactic)(rows, n, k, 0)
                try:
                    kernel.run_fold(
                        act, act_sf, w8, w_sf.view(torch.uint8), res, gamma, s, q8, qsf, partials,
                        tactic=kernel.epi_tactic(base, n, k, kernel.EPI_NORM_FOLD),
                        use_pdl=get_env_enable_pdl(),
                    )  # fmt: skip
                except Exception as err:  # noqa: BLE001
                    logger.warning(
                        f"{TAG}: producer [{n}, {k}] does not build: {type(err).__name__}: {err}"
                    )
                    return False
        # consumers: gate_up (SwiGLU epilogue with the row scale) after o_proj, qkv_proj ROW_RSTD after down
        if layer.self_attn.o_proj in _PRODUCERS:
            gu8, gu_sf = mlp.gate_up_proj.__dict__[drafter_mxfp8.ATTR]
            eps = float(layer.post_attention_layernorm.variance_epsilon)
            alpha, beta, limit = drafter_mxfp8.swiglu_constants(mlp)
            k, width = int(gu8.shape[1]), int(gu8.shape[0]) // 2
            for rows in PREBUILD_ROWS:
                key = ("swiglu", int(gu8.shape[0]), k, rows, eps)
                if key in done:
                    continue
                done.add(key)
                _, q8, qsf, partials = _views(gu8.device, 0, rows)
                h2 = torch.empty((rows, width), dtype=torch.bfloat16, device=gu8.device)
                q = torch.empty((rows, width), dtype=torch.float8_e4m3fn, device=gu8.device)
                sf = torch.empty(scale_bytes(rows, width), dtype=torch.uint8, device=gu8.device)
                if not _prewait.run_swiglu(
                    q8, qsf, gu8, gu_sf, h2, q, sf, alpha, beta, limit, TAG,
                    transform_warps=drafter_mxfp8._swiglu_warps(rows), row_rstd=(partials, eps),
                ):  # fmt: skip
                    return False
        if mlp in _PRODUCERS:
            inp = _PRODUCERS[mlp][1]
            nxt_attn = None
            for other in layers:
                if other.input_layernorm is inp:
                    nxt_attn = other.self_attn
            w8, w_sf = nxt_attn.qkv_proj.__dict__[drafter_mxfp8.ATTR]
            n, k = int(w8.shape[0]), int(w8.shape[1])
            for rows in PREBUILD_ROWS:
                key = ("rstd", n, k, rows, float(inp.variance_epsilon))
                if key in done:
                    continue
                done.add(key)
                _, q8, qsf, partials = _views(w8.device, 1, rows)
                if run_rstd(q8, qsf, w8, w_sf, (partials, float(inp.variance_epsilon))) is None:
                    return False
    torch.cuda.synchronize()
    return True


def engagement(sites: int) -> str:
    if not DRAFT_NORM_FOLD:
        return "off (TRTLLM_M31_DISABLE_DRAFT_NORM_FOLD=1); the drafter norms launch as before"
    if not sites:
        return "not installed (see the 'not installed' line)"
    return (
        f"on {sites} drafter norm sites at 1..{MAX_ROWS} rows (o_proj / down NORM_FOLD epilogue -> no norm launch -> "
        f"gate_up SwiGLU / qkv_proj ROW_RSTD epilogue)"
    )
