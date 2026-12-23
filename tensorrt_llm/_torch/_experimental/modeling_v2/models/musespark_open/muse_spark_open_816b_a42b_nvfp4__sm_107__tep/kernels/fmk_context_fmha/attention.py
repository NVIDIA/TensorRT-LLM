# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# ruff: noqa: E501, F841
"""``fmk_context_fmha``: the context rows of the full-attention layers' mixed steps on the
multi-instance paged context FMHA (``ops/attention/context_fmha_fmk``), sm_107.

A lever (``levers.LEVERS``): lossless-numeric, on under ``auto`` on aggregated sm107 TEP4
servers, where its accuracy gate holds; the plan installs it (``layers.adopt_model``). Its
pure context sibling ``fmk_pure_context_fmha`` (last section) is a lever of its own.

Where it acts. ``mixed_step_gen_rows`` puts a ``ThopContextPhaseFmha`` before the thop
fallback of every full-attention layer's FMHA manager; a mixed step with
``MIN_GENERATIONS``..``MAX_GENERATIONS`` generation requests runs its context rows through
it (the thop op with ``attention_input_type=context_only``). ``install`` replaces that
library with ``FmkContextPhaseFmha``, a subclass offering the same steps (so the manager's
selection and its cache key are unchanged), whose ``run_context`` runs:

1. ``thop.trtllm_gen_context_preprocess``: the decoder-info kernel (cumulative Q / KV
   lengths, the BMM scales) and the QKV preprocessing kernel (RoPE as configured, K / V
   appended to the paged cache, Q quantized to E4M3) with the parameters the thop op's
   context phase uses ahead of its FMHA; it returns the layer's flat KV pool view and its
   block table. Its post-process counterpart acts on sparse KV only, so none runs.
2. ``plan_context_fmha`` on the step's host lengths (``prompt_lens_cpu_runtime``,
   ``kv_lens_runtime``): planned by the first full-attention layer of a step and reused by
   the others (their lengths are the same); one pinned non-blocking copy to the device.
3. ``paged_context_fmha_fmk`` into the context rows of the layer's output, with the softmax
   scale (``bmm1[1]``) and the output scale (``bmm2[0]``) read on the device.

No host synchronisation: every device value is read in stream order. A call this path
cannot serve runs the thop op as before (``ThopContextPhaseFmha.run_context``), logged
once per reason: a stream capture in progress, a mask other than causal, attention sinks,
softmax statistics requested, cross attention, M-RoPE, chunked attention, a sliding window
shorter than the context, no paged context FMHA, a page size other than 32, a Q-only input,
an output that is not contiguous BF16, host lengths that disagree with the call, or a
workspace smaller than the preprocess needs. Mixed steps outside the band do not reach
it; pure context steps reach it through its ``PURE_CONTEXT`` param (below) or through
``fmk_pure_context_fmha`` (last section).

Numerics: the same precision as the thop op's cubin with another summation order and P
rounding point (the same E4M3 Q / K / V and P, fp32 accumulation, BF16 O, the same
scales), so not bitwise; accuracy-gated (``levers.LEVERS``). Q, the appended K / V and the
scales are those of the thop op's preprocessing.

Install after ``mixed_step_gen_rows`` and before any CUDA graph is captured: it reserves
the partial-result workspace (``max_slots`` slots, about 57 MB at 212 SMs) and compiles
the kernel and its merge on a small synthetic call.

Pure context steps (``PURE_CONTEXT``, off by default). With the lever's ``PURE_CONTEXT`` param at 1
the library is also offered on steps that hold context rows only (no generation request, beam
width 1, any input type but ``generation_only``): the FMHA manager then hands such a step's whole
batch to it (a context-phase library and no generation phase), so every full-attention layer of a
ctx-only / prefill step runs the multi-instance kernel instead of the thop op's trtllm-gen cubin. The
cache key separates these steps (generation batch size 0) from the mixed band. Same numerics as on
mixed steps; the accuracy gate covers mixed steps only, so the param stays 0 until a pure-context
gate (GSM8K-long + SPEED-Bench AL on prefill-heavy traffic) passes.

Pure context steps (``fmk_pure_context_fmha``, a separate lever). A disaggregated context
server runs only steps with context requests and no generation request. Those never reach
``ThopContextPhaseFmha``: the FMHA manager hands such a step's whole batch to the thop
fallback. ``install_pure_context`` puts an ``FmkPureContextFmha`` just before that fallback
on every full-attention layer. It offers the context phase of a step ``takes_pure_context``
accepts (context requests, no generation request, beam width 1), which the manager then
runs alone, and serves it with the three steps above. It first grows the attention
workspace to the preprocess's layout in place, as the thop op grows it for its own call. A
call it declines runs the fallback with the manager's own arguments: the call the thop op
served before. It does not need
``mixed_step_gen_rows``; with ``fmk_context_fmha`` installed too, both share one workspace
and one step plan.

Kernel build. Every call and the warm-up run the build ``kernel_kwargs`` names: under
``context_fmha_fmk.FAST`` (``MUSESPARK_OPEN_FMK_FAST=1``) none, so the op's fast-build defaults
decide (pair-shared S, lazy rescale, its opt level); else with ``context_fmha_fmk.KF``
(``MUSESPARK_OPEN_FMK_KF``; on unless unset with an early-QK or fp16 exponent knob) the pair-S
build ``KERNEL_ID`` (``KERNEL_KWARGS``: FP8 MMAs, pair-shared S), else the sm100 build with the
``context_fmha_fmk`` knobs (early QK, fp16 exponent). The pair-S and sm100 builds are order-only
against each other.
"""

from __future__ import annotations

import dataclasses
import time
from typing import Optional, Sequence, Tuple

import torch
from torch.utils._python_dispatch import _disable_current_modes

from tensorrt_llm._torch.attention.backends.fmha.fallback import FallbackFmha
from tensorrt_llm._torch.attention.backends.fmha.interface import FmhaPhase
from tensorrt_llm._torch.attention.backends.fmha.phased import FmhaParams, PhasedFmha
from tensorrt_llm._torch.attention.backends.fmha.utils import (
    get_attention_chunk_size,
    get_bmm1_scale,
)
from tensorrt_llm._torch.attention.backends.interface import AttentionInputType
from tensorrt_llm.bindings.internal import thop
from tensorrt_llm.functional import AttentionMaskType
from tensorrt_llm.logger import logger
from tensorrt_llm.quantization.mode import QuantMode

from ...dispatch import sm_of
from ...ops.attention import context_fmha_fmk as _fmk
from ..mixed_step_gen_rows import attention as _mixed

#: The SM version the kernel is written for.
SERVED_SM = 107
#: Query instances per CTA and key tile of the build this path runs.
NUM_INST = 4
TILE_N = 64
#: Kernel build of this path (FP8 MMAs,
#: pair-shared S buffers), launched with these keyword arguments by every call and by the warm-up when
#: ``context_fmha_fmk.KF`` (``kernel_kwargs``).
KERNEL_ID = "fp8-pair-s"
KERNEL_KWARGS = dict(kv_stage=12, s_stages=1, turn_groups=0, self_issue=False, pair_s=True)
#: Engagement log: one line per ENGAGEMENT_EVERY context phases (16 full-attention layers per step).
ENGAGEMENT_EVERY = 1600
_ENGAGEMENT = {"ran": 0, "declined": 0, "since": 0}

#: Context-prep fold on the PP stage libraries (``KERNEL_V53`` calls only); off in this build (``_pp_append_knobs``:
#: mode 0, unchanged). Mode ``1`` (C2): the eager fmk call writes E4M3 Q, the K / V
#: cache append and the scale words with ``ops/attention/ctx_append`` from the fused operand instead of
#: ``thop.trtllm_gen_context_preprocess`` (the decoder-info + ``applyBiasRopeUpdateKVCacheV2`` kernels); bitwise vs the
#: built-in preprocess by construction (``attention_v53``'s APPEND, ported to the stage libraries).
#: Shadow N > 0: the first N appended calls (all layers) also run the built-in
#: preprocess and log any byte difference of Q, the cache slots, cu_q or the scale words (``attention_v53._shadow_prep``),
#: keeping the built-in results. Layers ``all`` (default) / ``full`` (full-attention
#: layers only: the sliding-window libraries keep the built-in preprocess).
PP_APPEND_LABEL = "context-prep append"


def _pp_append_knobs():
    """(append on, layers, shadow calls, fold on): mode 0, all layers, no shadow."""
    mode, layers, shadow = "", "all", 0
    return mode in ("1", "2"), layers, max(0, shadow), mode == "2"


_PP_APPEND, _PP_APPEND_LAYERS, _PP_APPEND_SHADOW0, _PP_FOLD = _pp_append_knobs()
#: Shadow calls left and tallies of the PP append (separate from ``attention_v53._SHADOW``).
_PP_SHADOW = {"left": _PP_APPEND_SHADOW0, "calls": 0, "mismatch": 0, "appended": 0, "kept": 0}


def kernel_kwargs() -> dict:
    """The build arguments of every call and the warm-up: none under ``context_fmha_fmk.FAST``
    (the op's fast-build defaults), else ``KERNEL_KWARGS`` (the pair-S build, its early-QK and
    fp16-exponent options off) under ``context_fmha_fmk.KF``, else none (the sm100 build with the
    ``context_fmha_fmk`` knobs)."""
    if _fmk.FAST:
        return {}
    if _fmk.KF:
        return dict(KERNEL_KWARGS, p_smem=False, exp_f16x2=False, kf=True)
    return {}


def kernel_id() -> str:
    """The build ``kernel_kwargs`` selects, for log lines."""
    if _fmk.FAST:
        return "fast"
    return KERNEL_ID if _fmk.KF else "sm100"


def _log_engagement(ran: bool) -> None:
    e = _ENGAGEMENT
    e["ran" if ran else "declined"] += 1
    e["since"] += 1
    if e["since"] >= ENGAGEMENT_EVERY:
        e["since"] = 0
        logger.info(
            f"[musespark_open] fmk_context_fmha engagement ({kernel_id()}): ran {e['ran']} declined {e['declined']} "
            f"context phases so far ({e['ran'] / max(e['ran'] + e['declined'], 1) * 100:.2f} % on the multi-instance "
            f"kernel)"
        )


#: The per-rank (query, KV) head counts the planner sizes its work units for
#: (``plan_context_fmha``'s defaults, which ``StepPlans`` and the warm-up plan with).
PLANNED_HEADS = (32, 4)


def _workspace_bytes(
    dtype: torch.dtype, batch: int, num_tokens: int, num_heads: int, head_dim: int, rope_dim: int
) -> int:
    """Bytes of the preprocess's context workspace layout (no trtllm-gen FMHA workspace)."""
    layout = thop.get_trtllm_gen_context_workspace_layout(
        dtype, batch, num_tokens, num_heads, head_dim, rope_dim, True, True, True
    )
    return int(layout["total_size"])


class StepPlans:
    """The plan of the latest lengths, shared by the full-attention layers of a step.

    A step's full-attention layers run one after another with the same lengths, so the
    first plans and the rest reuse the plan's device buffer (read in stream order). A
    step with other lengths replaces it; the replaced buffer returns to the caching
    allocator on the same stream.
    """

    def __init__(self, num_ctas: int):
        self.num_ctas = num_ctas
        self._key: Optional[Tuple] = None
        self._plan: Optional[_fmk.FmkPlan] = None
        #: Plans built, and the host time they took (read by the served-path log).
        self.planned = 0
        self.plan_seconds = 0.0

    def get(self, q_lens: Tuple[int, ...], kv_lens: Tuple[int, ...], device) -> _fmk.FmkPlan:
        key = (q_lens, kv_lens, device)
        if key != self._key:
            start = time.perf_counter()
            self._plan = _fmk.plan_context_fmha(
                q_lens,
                kv_lens,
                num_ctas=self.num_ctas,
                num_inst=NUM_INST,
                tile_n=TILE_N,
                device=device,
            )
            self.plan_seconds += time.perf_counter() - start
            self.planned += 1
            self._key = key
        return self._plan


def _v53_modules():
    """(op, library) of the served v53 kernel, imported on first use."""
    global _V53_MODS
    if _V53_MODS is None:
        from ...ops.attention import context_fmha_fmk_v53 as op53
        from . import attention_v53 as lib53

        _V53_MODS = (op53, lib53)
    return _V53_MODS


_V53_MODS = None


def _ck2_raw_stash(lib, qkv):
    """mode 2: the TEP attention's fold stash when ``qkv`` is the raw projection, else None."""
    if not _PP_FOLD or qkv is None or qkv.dim() != 2:
        return None
    stash = getattr(lib.attn, "_ck2_fold", None)
    if stash is None:
        return None
    heads, kv_heads = stash[2], stash[3]
    return stash if qkv.shape[1] == 2 * (heads + kv_heads) * lib.attn.head_dim else None


def _ck2_fold_scales_ok(params) -> bool:
    fwd = params.fwd
    qkv = params.qkv_input
    return (
        fwd.kv_scale_orig_quant is not None
        and fwd.kv_scale_quant_orig is not None
        and fwd.out_scale is None
        and qkv.dtype == torch.bfloat16
        and qkv.stride(-1) == 1
    )


def _ck2_served_prep(params, stash, row_pos):
    """The served context prep (the op the TEP attention would have run) on the raw projection."""
    op, cos_sin, heads, kv_heads, eps, q_scale, permuted, row_vec = stash
    rows = params.num_tokens
    args = (
        params.qkv_input[:rows],
        cos_sin,
        row_pos if cos_sin is not None else None,
        heads,
        kv_heads,
        eps,
        q_scale,
        permuted,
        False,
    )
    qkv_out, _ = op(*args, row_vec=True) if row_vec else op(*args)
    return qkv_out


def _ck2_cpa():
    from ...ops.attention import ctx_prep_append as cpa

    return cpa


def _ck2_narrow(lib, q):
    """mode 2: what the fallback's support check sees for a raw projection (the prepped operand's width)."""
    if q is None or getattr(lib.attn, "_ck2_fold", None) is None or q.dim() != 2:
        return q
    stash = lib.attn._ck2_fold
    heads, kv_heads, d = stash[2], stash[3], lib.attn.head_dim
    if q.shape[1] != 2 * (heads + kv_heads) * d:
        return q
    return q[:, : (heads + 2 * kv_heads) * d]


def _pp_shadow_prep(
    layer, folded, before, q, kv_pool, block_tables, cu_q, bmm1, bmm2, rows, heads, head_dim
):
    """Context-prep fold: ``attention_v53._shadow_prep``'s byte comparison, tallied in ``_PP_SHADOW``."""
    after = _v53_modules()[1]._slot_bytes(folded)
    kv_bad = int((after != before).sum())
    q_bad = int(
        (
            q.reshape(-1).view(torch.uint8)
            != folded.q_fp8.reshape(-1)[: rows * heads * head_dim].view(torch.uint8)
        ).sum()
    )
    cu_bad = int((cu_q[: folded.cu_q.numel()].to(torch.int32) != folded.cu_q).sum())
    s_bad = int((bmm1[:2] != folded.bmm1[:2]).sum()) + int((bmm2[:1] != folded.bmm2[:1]).sum())
    same_pool = kv_pool.data_ptr() == folded.kv_pool.data_ptr()
    _PP_SHADOW["calls"] += 1
    if kv_bad or q_bad or cu_bad or s_bad or not same_pool:
        _PP_SHADOW["mismatch"] += 1
    logger.info(
        f"[musespark_open] {PP_APPEND_LABEL} SHADOW prep layer {layer}: rows {rows}, kv-slot bytes differing {kv_bad} / "
        f"{before.numel()}, Q bytes differing {q_bad}, cu_q {cu_bad}, scale words {s_bad}, same pool {same_pool} "
        f"(calls {_PP_SHADOW['calls']}, mismatching {_PP_SHADOW['mismatch']})"
    )


class _FmkContextPhase:
    """The context phase on the multi-instance context FMHA: the part ``FmkContextPhaseFmha``
    (mixed steps) and ``FmkPureContextFmha`` (pure context steps) share.

    A library mixes it in front of a ``PhasedFmha`` holding ``_fallback`` and
    ``context_calls``, calls ``_init_fmk`` and says in ``_run_declined`` what serves a call
    ``_decline`` refuses.
    """

    #: The lever the library serves and the steps it takes (its log lines).
    LEVER = ""
    STEP = ""
    #: Whether calls run the served v53 kernel (``context_fmha_fmk_v53``, ``attention_v53``'s build
    #: and triple route) on plans of its planner (the PP stage libraries under
    #: ``MUSESPARK_OPEN_PP_FMK_V53=1``).
    KERNEL_V53 = False

    def _init_fmk(self, plans: StepPlans, workspace: _fmk.FmkWorkspace) -> None:
        self._plans = plans
        self._workspace = workspace
        #: Context phases run on the multi-instance kernel, and declined (thop op).
        self.fmk_calls = 0
        self.declined_calls = 0
        #: Context-prep fold: the PP stage libraries' C2 append (``_PP_APPEND``); None = built-in preprocess.
        self._pp_rows = None
        if _PP_APPEND and self.KERNEL_V53:
            self._pp_rows = _v53_modules()[1].StepRows()
            if _PP_FOLD:
                # mode 2: the layer's TEP attention hands this call the raw projection (``_ck2_fold``)
                self.attn._ck2_pp_lib = True

    def _run_declined(self, params: FmhaParams) -> None:
        raise NotImplementedError

    def _step_kind(self, params: FmhaParams) -> Tuple[str, str]:
        """The step a call belongs to: its text in the log lines and its log key part."""
        return f"{self.STEP} context rows", "step"

    def run_context(self, params: FmhaParams) -> None:
        stash = _ck2_raw_stash(self, params.qkv_input)
        if stash is None:
            return self._run_context_prepped(params)
        # mode 2: the operand is the raw projection; fold it, or prep it here and run the usual path
        lengths = self._host_lengths(params)
        reason = self._decline(params, lengths)
        if reason is None and not _ck2_fold_scales_ok(params):
            reason = "operand scales the fold does not take"
        if reason is not None:
            params = self._ck2_prep_eager(params, stash, lengths)
            return self._run_context_prepped(params)
        self._ck2_run_fold(params, stash, *lengths)
        self.fmk_calls += 1
        _log_engagement(True)
        self.context_calls += 1

    def _ck2_prep_eager(self, params: FmhaParams, stash, lengths):
        """The served prep on the raw projection (its positions from the step's rows), for every path but the fold."""
        qkv_out = _ck2_served_prep(params, stash, self._ck2_rows(params, lengths)[1])
        call = getattr(self, "_call", None)
        if call is not None:
            self._call = (qkv_out,) + tuple(call[1:])
        return dataclasses.replace(params, qkv_input=qkv_out)

    def _ck2_rows(self, params: FmhaParams, lengths):
        q_lens, kv_lens = lengths
        return self._pp_rows.get(tuple(q_lens), tuple(kv_lens), params.qkv_input.device)

    def _ck2_run_fold(self, params: FmhaParams, stash, q_lens, kv_lens) -> None:
        attn, meta, fwd = params.attn, params.meta, params.fwd
        raw = params.qkv_input
        rows, batch = params.num_tokens, params.batch_size
        op, cos_sin, heads, kv_heads, eps, q_scale, permuted, row_vec = stash
        head_dim = attn.head_dim
        row_req, row_pos, cu_q = self._ck2_rows(params, (q_lens, kv_lens))
        kv_pool, block_tables, _ = thop.build_trtllm_gen_kv_cache_metadata(
            meta.host_kv_cache_pool_pointers,
            meta.host_kv_cache_pool_mapping,
            meta.kv_cache_block_offsets,
            attn.local_layer_idx,
            kv_heads,
            params.tokens_per_block,
            head_dim,
            params.kv_factor,
            params.total_num_blocks,
            attn.quant_mode,
            0,
            batch,
            torch.bfloat16,
        )
        q_fp8 = torch.empty(rows * heads * head_dim, dtype=torch.float8_e4m3fn, device=raw.device)
        scales = torch.empty(3, dtype=torch.float32, device=raw.device)
        _ck2_cpa().ctx_prep_append(
            raw[:rows],
            cos_sin,
            row_pos if cos_sin is not None else None,
            heads,
            kv_heads,
            eps,
            q_scale,
            permuted,
            kv_pool,
            block_tables,
            row_req,
            row_pos,
            fwd.kv_scale_orig_quant,
            fwd.kv_scale_quant_orig,
            q_fp8,
            scales[0:2],
            scales[2:3],
            get_bmm1_scale(attn),
            1.0,
            write_qkv=False,
            write_gate=False,
        )
        lib53 = _v53_modules()[1]
        folded = lib53.FoldedPrep(
            rows,
            tuple(q_lens),
            tuple(kv_lens),
            q_fp8,
            kv_pool,
            block_tables,
            cu_q,
            scales[0:2],
            scales[2:3],
            row_pos,
        )
        _PP_SHADOW["appended"] += 1
        if _PP_SHADOW["appended"] == 1:
            logger.info(
                f"[musespark_open] {PP_APPEND_LABEL} mode 2: stage fold engaged (layer {attn.layer_idx}, shadow {_PP_APPEND_SHADOW0})"
            )
        q, bmm1_scale, bmm2_scale = q_fp8.view(rows, heads, head_dim), folded.bmm1, folded.bmm2
        if _PP_SHADOW["left"] > 0:
            before = lib53._slot_bytes(folded)
            prepped = dataclasses.replace(
                params, qkv_input=_ck2_served_prep(params, stash, row_pos)
            )
            q, kv_pool, block_tables, cu_q, bmm1_scale, bmm2_scale = self._thop_preprocess(prepped)
            _pp_shadow_prep(
                attn.layer_idx,
                folded,
                before,
                q,
                kv_pool,
                block_tables,
                cu_q,
                bmm1_scale,
                bmm2_scale,
                rows,
                heads,
                head_dim,
            )
            _PP_SHADOW["left"] -= 1
        self._launch(
            params, q_lens, kv_lens, q, kv_pool, block_tables, cu_q, bmm1_scale, bmm2_scale
        )

    def _run_context_prepped(self, params: FmhaParams) -> None:
        text, kind = self._step_kind(params)
        lengths = self._host_lengths(params)
        reason = self._decline(params, lengths)
        if reason is not None:
            self.declined_calls += 1
            _log_engagement(False)
            logger.info_once(
                f"[musespark_open] {self.LEVER}: {text} ran the thop op "
                f"(layer {self.attn.layer_idx}): {reason}",
                key=f"musespark_open.{self.LEVER}.decline.{kind}.{reason}",
            )
            self._run_declined(params)
            return
        self._run_fmk(params, *lengths)
        self.fmk_calls += 1
        _log_engagement(True)
        self.context_calls += 1
        logger.info_once(
            f"[musespark_open] {self.LEVER}: {text} "
            f"({params.batch_size} requests, {params.num_tokens} rows, layer "
            f"{self.attn.layer_idx}) ran the multi-instance context FMHA",
            key=f"musespark_open.{self.LEVER}.ran.{kind}",
        )

    @staticmethod
    def _host_lengths(params: FmhaParams) -> Tuple[Tuple[int, ...], Tuple[int, ...]]:
        meta, batch = params.meta, params.batch_size
        q_lens = tuple(meta.prompt_lens_cpu_runtime[:batch].tolist())
        kv_lens = tuple(meta.kv_lens_runtime[:batch].tolist())
        return q_lens, kv_lens

    def _decline(
        self, params: FmhaParams, lengths: Tuple[Sequence[int], Sequence[int]]
    ) -> Optional[str]:
        if torch.cuda.is_current_stream_capturing():
            return "a stream capture is in progress"
        attn, fwd = params.attn, params.fwd
        if params.is_cross or fwd.cross_kv is not None:
            return "cross attention"
        if AttentionMaskType(fwd.mask_type) != AttentionMaskType.causal:
            return "a mask other than causal"
        if fwd.attention_sinks is not None:
            return "attention sinks"
        if fwd.softmax_stats_tensor is not None:
            return "softmax statistics requested"
        if fwd.mrope_rotary_cos_sin is not None:
            return "M-RoPE"
        if get_attention_chunk_size(attn) != 0:
            return "chunked attention"
        if 0 < params.cyclic_attention_window_size < params.max_past_kv_length:
            return "a sliding window shorter than the context"
        if not params.meta.use_paged_context_fmha:
            return "no paged context FMHA"
        if params.tokens_per_block != _fmk.PAGE:
            return f"a page size of {params.tokens_per_block}"
        qkv = params.qkv_input
        if qkv is None:
            return "a Q-only input"
        out = params.output
        if out is None or out.dtype != torch.bfloat16 or not out.is_contiguous():
            return "an output that is not contiguous BF16"
        q_lens, kv_lens = lengths
        if (
            len(q_lens) != params.batch_size
            or sum(q_lens) != params.num_tokens
            or any(q <= 0 or k < q for q, k in zip(q_lens, kv_lens))
        ):
            return "host lengths that disagree with the call"
        if params.total_num_blocks * attn.num_kv_heads >= 2**31:
            return "a KV pool of more than 2^31 pages"
        need = _workspace_bytes(
            qkv.dtype,
            params.batch_size,
            params.num_tokens,
            attn.num_heads,
            attn.head_dim,
            attn.rope_params.dim,
        )
        if params.workspace.numel() * params.workspace.element_size() < need:
            return "a workspace smaller than the preprocess needs"
        return None

    def _run_fmk(self, params: FmhaParams, q_lens, kv_lens) -> None:
        batch, num_tokens = params.batch_size, params.num_tokens
        heads, head_dim = params.attn.num_heads, params.attn.head_dim
        folded = None
        if self._pp_rows is not None and not (
            _PP_APPEND_LAYERS == "full" and int(getattr(self, "window", 0) or 0)
        ):
            folded = self._pp_append(params, q_lens, kv_lens)
        shadow = folded is not None and _PP_SHADOW["left"] > 0
        if folded is not None and not shadow:
            q = folded.q_fp8.view(num_tokens, heads, head_dim)
            kv_pool, block_tables, cu_q = folded.kv_pool, folded.block_tables, folded.cu_q
            bmm1_scale, bmm2_scale = folded.bmm1, folded.bmm2
        else:
            if shadow:
                lib53 = _v53_modules()[1]
                before = lib53._slot_bytes(folded)
            q, kv_pool, block_tables, cu_q, bmm1_scale, bmm2_scale = self._thop_preprocess(params)
            if shadow:
                _pp_shadow_prep(
                    self.attn.layer_idx,
                    folded,
                    before,
                    q,
                    kv_pool,
                    block_tables,
                    cu_q,
                    bmm1_scale,
                    bmm2_scale,
                    num_tokens,
                    heads,
                    head_dim,
                )
                _PP_SHADOW["left"] -= 1
        self._launch(
            params, q_lens, kv_lens, q, kv_pool, block_tables, cu_q, bmm1_scale, bmm2_scale
        )

    def _pp_append(self, params: FmhaParams, q_lens, kv_lens):
        """Context-prep fold (C2 on the stages): ``attention_v53``'s ``_append`` at the stage's heads; None
        (the built-in preprocess runs) for an operand or scales the kernel does not take."""
        attn, meta, fwd = params.attn, params.meta, params.fwd
        qkv = params.qkv_input
        rows, batch = params.num_tokens, params.batch_size
        heads, kv_heads, head_dim = attn.num_heads, attn.num_kv_heads, attn.head_dim
        if (
            qkv is None
            or qkv.dim() != 2
            or qkv.shape[0] < rows
            or qkv.stride(-1) != 1
            or qkv.shape[1] != (heads + 2 * kv_heads) * head_dim
            or qkv.dtype != torch.bfloat16
            or fwd.kv_scale_orig_quant is None
            or fwd.kv_scale_quant_orig is None
            or fwd.out_scale is not None
        ):
            _PP_SHADOW["kept"] += 1
            logger.info_once(
                f"[musespark_open] {PP_APPEND_LABEL}: a stage call kept the built-in preprocess (operand / scales)",
                key="musespark_open.pp_ctx_append.decline",
            )
            return None
        lib53 = _v53_modules()[1]
        row_req, row_pos, cu_q = self._pp_rows.get(tuple(q_lens), tuple(kv_lens), qkv.device)
        kv_pool, block_tables, _ = thop.build_trtllm_gen_kv_cache_metadata(
            meta.host_kv_cache_pool_pointers,
            meta.host_kv_cache_pool_mapping,
            meta.kv_cache_block_offsets,
            attn.local_layer_idx,
            kv_heads,
            params.tokens_per_block,
            head_dim,
            params.kv_factor,
            params.total_num_blocks,
            attn.quant_mode,
            0,
            batch,
            torch.bfloat16,
        )
        q_fp8 = torch.empty(rows * heads * head_dim, dtype=torch.float8_e4m3fn, device=qkv.device)
        scales = torch.empty(3, dtype=torch.float32, device=qkv.device)
        lib53._ctx_append(
            qkv[:rows],
            heads,
            kv_heads,
            kv_pool,
            block_tables,
            row_req,
            row_pos,
            fwd.kv_scale_orig_quant,
            fwd.kv_scale_quant_orig,
            q_fp8,
            scales[0:2],
            scales[2:3],
            get_bmm1_scale(attn),
            1.0,
        )
        _PP_SHADOW["appended"] += 1
        if _PP_SHADOW["appended"] == 1:
            logger.info(
                f"[musespark_open] {PP_APPEND_LABEL} mode 1: stage C2 append engaged (layer {attn.layer_idx}, "
                f"layers {_PP_APPEND_LAYERS}, shadow {_PP_APPEND_SHADOW0})"
            )
        return lib53.FoldedPrep(
            rows,
            tuple(q_lens),
            tuple(kv_lens),
            q_fp8,
            kv_pool,
            block_tables,
            cu_q,
            scales[0:2],
            scales[2:3],
            row_pos,
        )

    def _thop_preprocess(self, params: FmhaParams):
        attn, meta, fwd = params.attn, params.meta, params.fwd
        rope = attn.rope_params
        batch, num_tokens = params.batch_size, params.num_tokens
        heads, head_dim = attn.num_heads, attn.head_dim
        (q, kv_pool, block_tables, _, bmm1_scale, bmm2_scale, _, cu_q, *_) = (
            thop.trtllm_gen_context_preprocess(
                qkv_input=params.qkv_input,
                workspace=params.workspace,
                sequence_lengths=params.sequence_lengths,
                context_lengths=params.context_lengths,
                kv_cache_block_offsets=meta.kv_cache_block_offsets,
                host_kv_cache_pool_pointers=meta.host_kv_cache_pool_pointers,
                host_kv_cache_pool_mapping=meta.host_kv_cache_pool_mapping,
                kv_scale_orig_quant=fwd.kv_scale_orig_quant,
                kv_scale_quant_orig=fwd.kv_scale_quant_orig,
                attention_output_orig_quant=fwd.out_scale,
                rotary_inv_freq=attn.rotary_inv_freq,
                rotary_cos_sin=attn.rotary_cos_sin,
                mrope_rotary_cos_sin=None,
                layer_idx=attn.local_layer_idx,
                num_heads=heads,
                num_kv_heads=attn.num_kv_heads,
                head_size=head_dim,
                tokens_per_block=params.tokens_per_block,
                mask_type=fwd.mask_type,
                kv_cache_quant_mode=attn.quant_mode,
                max_attention_window_size=params.max_attention_window_size,
                cyclic_attention_window_size=params.cyclic_attention_window_size,
                num_tokens=num_tokens,
                batch_size=batch,
                input_seq_length=params.input_seq_length,
                max_past_kv_length=params.max_past_kv_length,
                rotary_embedding_dim=rope.dim,
                rotary_embedding_base=rope.theta,
                rotary_embedding_scale_type=int(rope.scale_type),
                rotary_embedding_scale=rope.scale,
                rotary_embedding_max_positions=rope.max_positions,
                position_embedding_type=attn.position_embedding_type,
                bmm1_scale=get_bmm1_scale(attn),
                bmm2_scale=1.0,
                attention_chunk_size=0,
                fp8_context_fmha=True,
                paged_context_fmha=True,
                is_mla_enable=False,
                multi_processor_count=self._plans.num_ctas,
                total_num_blocks=params.total_num_blocks,
                kv_factor=params.kv_factor,
                need_build_kv_cache_metadata=True,
                cross_kv=None,
                cross_attention=False,
                skip_fmha_workspace=True,
            )
        )
        q = (
            q.view(torch.uint8)
            .flatten()[: num_tokens * heads * head_dim]
            .view(torch.float8_e4m3fn)
            .view(num_tokens, heads, head_dim)
        )
        return q, kv_pool, block_tables, cu_q, bmm1_scale, bmm2_scale

    def _launch(
        self,
        params: FmhaParams,
        q_lens,
        kv_lens,
        q,
        kv_pool,
        block_tables,
        cu_q,
        bmm1_scale,
        bmm2_scale,
    ):
        attn = params.attn
        batch, num_tokens = params.batch_size, params.num_tokens
        heads, head_dim = attn.num_heads, attn.head_dim
        plan = self._plans.get(q_lens, kv_lens, q.device)
        if self.KERNEL_V53:
            v53 = _v53_modules()
            call_kwargs = (
                v53[1].TRIPLE_KWARGS
                if (not int(getattr(plan, "window", 0) or 0) and v53[1]._triple(q_lens, kv_lens))
                else v53[1].KERNEL_KWARGS
            )
            v53[0].paged_context_fmha_fmk(
                q,
                kv_pool,
                block_tables,
                cu_q,
                params.sequence_lengths[:batch],
                plan,
                bmm1_scale[1:2],
                bmm2_scale[0:1],
                params.output.view(num_tokens, heads, head_dim),
                workspace=self._workspace,
                **call_kwargs,
            )
        else:
            _fmk.paged_context_fmha_fmk(
                q,
                kv_pool,
                block_tables,
                cu_q,
                params.sequence_lengths[:batch],
                plan,
                bmm1_scale[1:2],
                bmm2_scale[0:1],
                params.output.view(num_tokens, heads, head_dim),
                workspace=self._workspace,
                **kernel_kwargs(),
            )


class FmkContextPhaseFmha(_FmkContextPhase, _mixed.ThopContextPhaseFmha):
    """``ThopContextPhaseFmha`` whose context phase runs the multi-instance context FMHA.

    Offered on the same steps as its base, and with ``pure_context`` (the lever's
    ``PURE_CONTEXT`` param) also on pure context steps; a call it cannot serve runs the
    base's thop context phase.
    """

    LEVER = "fmk_context_fmha"
    STEP = "a mixed step's"

    def __init__(
        self,
        attn,
        fallback,
        plans: StepPlans,
        workspace: _fmk.FmkWorkspace,
        pure_context: bool = False,
    ):
        _mixed.ThopContextPhaseFmha.__init__(self, attn, fallback)
        self._init_fmk(plans, workspace)
        #: Also offered on pure context steps (the lever's ``PURE_CONTEXT`` param).
        self.pure_context = bool(pure_context)

    def _is_supported(self, q, k, v, metadata, forward_args, *, phase=None) -> bool:
        if self.pure_context and phase == FmhaPhase.CONTEXT and takes_pure_context(metadata):
            if forward_args.attention_input_type == AttentionInputType.generation_only:
                return False
            if forward_args.output is None or forward_args.output_sf is not None:
                return False
            return self._fallback.is_supported(q, k, v, metadata, forward_args)
        return super()._is_supported(q, k, v, metadata, forward_args, phase=phase)

    def _step_kind(self, params: FmhaParams) -> Tuple[str, str]:
        if takes_pure_context(params.meta):
            return "a pure context step", "pure"
        return "a mixed step's context rows", "mixed"

    def _run_declined(self, params: FmhaParams) -> None:
        """The thop op's context phase, for a call ``_decline`` refused."""
        _mixed.ThopContextPhaseFmha.run_context(self, params)


def takes_pure_context(attn_metadata) -> bool:
    """Whether a step is a pure context step: context requests, no generation request, beam
    width 1. Host-side reads only; both counts are FMHA cache key fields (zero is a grid
    point of its own), so a cached selection never crosses this test."""
    return (
        getattr(attn_metadata, "num_contexts", 0) > 0
        and getattr(attn_metadata, "num_generations", 0) == 0
        and getattr(attn_metadata, "beam_width", 1) == 1
    )


class FmkPureContextFmha(_FmkContextPhase, PhasedFmha):
    """The multi-instance context FMHA for pure context steps (``takes_pure_context``).

    Sits just before the thop fallback. The manager selects its context phase with no
    generation phase and runs it alone; a call ``_decline`` refuses runs the fallback with
    the arguments the manager passed (the whole batch, as the thop op served it before).
    """

    LEVER = "fmk_pure_context_fmha"
    STEP = "a pure context step's"
    supports_workspace_reclamation = True

    def __init__(
        self, attn, fallback: FallbackFmha, plans: StepPlans, workspace: _fmk.FmkWorkspace
    ):
        PhasedFmha.__init__(self, attn)
        self._fallback = fallback
        #: Context phases served (multi-instance kernel or declined to the fallback).
        self.context_calls = 0
        self._init_fmk(plans, workspace)
        self._call: Optional[Tuple] = None

    def _is_supported(self, q, k, v, metadata, forward_args, *, phase=None) -> bool:
        if phase != FmhaPhase.CONTEXT or not takes_pure_context(metadata):
            return False
        if forward_args.attention_input_type not in (
            AttentionInputType.mixed,
            AttentionInputType.context_only,
        ):
            return False
        if forward_args.output is None or forward_args.output_sf is not None:
            return False
        return self._fallback.is_supported(_ck2_narrow(self, q), k, v, metadata, forward_args)

    def forward(self, q, k, v, metadata, forward_args) -> None:
        self._call = (q, k, v, metadata, forward_args)
        try:
            super().forward(q, k, v, metadata, forward_args)
        finally:
            self._call = None

    def run_context(self, params: FmhaParams) -> None:
        self._grow_workspace(params)
        super().run_context(params)

    @staticmethod
    def _grow_workspace(params: FmhaParams) -> None:
        """Grow the attention workspace to the preprocess's layout in place, as the thop op
        grows it for its own call. A step's first attention call can find it empty: the
        eager workspace reclaimer shrinks it to zero elements (storage kept) at the start of
        a forward, and the thop op grows it on demand."""
        qkv, workspace, attn = params.qkv_input, params.workspace, params.attn
        if qkv is None or workspace is None or torch.cuda.is_current_stream_capturing():
            return
        need = _workspace_bytes(
            qkv.dtype,
            params.batch_size,
            params.num_tokens,
            attn.num_heads,
            attn.head_dim,
            attn.rope_params.dim,
        )
        have = workspace.numel() * workspace.element_size()
        if have < need:
            workspace.resize_(-(-need // workspace.element_size()))

    def _run_declined(self, params: FmhaParams) -> None:
        """The fallback on the manager's arguments: the thop op's call before this path."""
        self._fallback.forward(*self._call)
        self.context_calls += 1

    def run_generation(self, params: FmhaParams) -> None:
        raise RuntimeError("FmkPureContextFmha serves pure context steps only")


def pure_context_library(attn) -> Optional[FmkPureContextFmha]:
    """The ``FmkPureContextFmha`` in ``attn``'s FMHA manager, or None."""
    for fmha in attn._fmha_manager.fmha_libs:
        if isinstance(fmha, FmkPureContextFmha):
            return fmha
    return None


def _refusal(attention, sm: Optional[int], pure: bool = False) -> Optional[str]:
    attn = attention.attn
    if sm != SERVED_SM:
        return f"the kernel is written for sm{SERVED_SM}, not sm{sm}"
    if pure:
        if not any(isinstance(fmha, FallbackFmha) for fmha in attn._fmha_manager.fmha_libs):
            return "no thop fallback among its FMHA libraries"
    elif _mixed.context_library(attn) is None:
        return "no ThopContextPhaseFmha in its FMHA libraries (mixed_step_gen_rows not installed)"
    if getattr(attn, "is_mla_enable", False):
        return "MLA"
    if attn.head_dim != _fmk.HEAD_DIM:
        return f"head dim {attn.head_dim}"
    if attn.num_heads % attn.num_kv_heads or (attn.num_heads // attn.num_kv_heads) % NUM_INST:
        return f"{attn.num_heads} query heads over {attn.num_kv_heads} KV heads"
    if (attn.num_heads, attn.num_kv_heads) != PLANNED_HEADS:
        return (
            f"{attn.num_heads} query heads over {attn.num_kv_heads} KV heads per rank (the "
            f"planner is sized for {PLANNED_HEADS[0]} over {PLANNED_HEADS[1]})"
        )
    if not QuantMode(attn.quant_mode).has_fp8_kv_cache():
        return "a KV cache that is not FP8"
    if not hasattr(thop, "trtllm_gen_context_preprocess"):
        return "the binding lacks trtllm_gen_context_preprocess"
    return None


def _warm_up(device: torch.device, num_heads: int, num_kv_heads: int, num_ctas: int, workspace):
    """Compile the kernel and its merge on a small synthetic call (one request of one row over
    12,800 zero keys, which the planner cuts) and check that it ran."""
    pages = 400
    q = torch.zeros(1, num_heads, _fmk.HEAD_DIM, dtype=torch.float8_e4m3fn, device=device)
    pool = torch.zeros(
        2 * pages, num_kv_heads, _fmk.PAGE, _fmk.HEAD_DIM, dtype=torch.float8_e4m3fn, device=device
    )
    ids = torch.arange(pages, dtype=torch.int32, device=device)
    table = torch.stack([2 * ids, 2 * ids + 1]).unsqueeze(0).contiguous()
    cu_q = torch.tensor([0, 1], dtype=torch.int32, device=device)
    kv_lens = torch.tensor([pages * _fmk.PAGE], dtype=torch.int32, device=device)
    scales = torch.tensor([1.0, 1.0], dtype=torch.float32, device=device)
    out = torch.full(
        (1, num_heads, _fmk.HEAD_DIM), float("nan"), dtype=torch.bfloat16, device=device
    )
    plan = _fmk.plan_context_fmha(
        (1,),
        (pages * _fmk.PAGE,),
        num_ctas=num_ctas,
        num_inst=NUM_INST,
        tile_n=TILE_N,
        device=device,
    )
    _fmk.paged_context_fmha_fmk(
        q,
        pool,
        table,
        cu_q,
        kv_lens,
        plan,
        scales[0:1],
        scales[1:2],
        out,
        workspace=workspace,
        **kernel_kwargs(),
    )
    logger.info(
        f"[musespark_open] fmk_context_fmha: kernel build {kernel_id()} {kernel_kwargs()} warm-up OK"
    )
    if plan.merge_meta is None or not bool(torch.isfinite(out).all()):
        raise ValueError(
            "[musespark_open] fmk_context_fmha: the warm-up call did not run as planned "
            f"(merges {0 if plan.merge_meta is None else plan.merge_meta.shape[0]})"
        )


def _prepare(
    device: torch.device, num_heads: int, num_kv_heads: int, num_ctas: int
) -> _fmk.FmkWorkspace:
    """The reserved partial-result workspace, after a warm-up call on it.

    The loader builds the model under ``MetaInitMode``, which turns ``torch.empty`` into
    meta tensors (no storage). The workspace and the warm-up are device-side setup, not
    model construction, so the active dispatch modes are popped while they run.
    """
    with _disable_current_modes():
        workspace = _fmk.FmkWorkspace()
        workspace.reserve(_fmk.max_slots(num_ctas), NUM_INST, device)
        if workspace.part_o.is_meta or workspace.part_ml.is_meta:
            raise ValueError("[musespark_open] fmk_context_fmha: the workspace has no storage")
        _warm_up(device, num_heads, num_kv_heads, num_ctas, workspace)
    return workspace


def install(model: torch.nn.Module, compute_capability, pure_context: bool = False) -> int:
    """Replace the ``ThopContextPhaseFmha`` of every full-attention layer's FMHA manager with
    an ``FmkContextPhaseFmha`` (also offered on pure context steps when ``pure_context``).
    Returns the number of layers changed.

    Run after ``mixed_step_gen_rows.install`` and before any CUDA graph is captured. Every
    layer is checked before any changes; idempotent.

    Raises:
        ValueError: if a full-attention layer has no ``ThopContextPhaseFmha``, or its
            attention or the device is not one the kernel serves.
    """
    sm = sm_of(compute_capability)
    chosen = [layer.self_attn for layer in model.layers if not layer.self_attn.is_sliding]
    refused = [
        f"layer {attention.layer_idx}: {reason}"
        for attention in chosen
        if (reason := _refusal(attention, sm)) is not None
    ]
    if refused:
        raise ValueError(
            "[musespark_open] fmk_context_fmha cannot take the mixed steps' context rows: "
            + "; ".join(refused)
        )
    device = torch.device("cuda", torch.cuda.current_device())
    num_ctas = torch.cuda.get_device_properties(device).multi_processor_count
    first = chosen[0].attn
    workspace = _prepare(device, first.num_heads, first.num_kv_heads, num_ctas)
    plans = StepPlans(num_ctas)
    for attention in chosen:
        attn = attention.attn
        libs = attn._fmha_manager.fmha_libs
        index = next(
            i for i, fmha in enumerate(libs) if isinstance(fmha, _mixed.ThopContextPhaseFmha)
        )
        if isinstance(libs[index], FmkContextPhaseFmha):
            libs[index].pure_context = bool(pure_context)
            attn._fmha_manager._cache.clear()
            continue
        libs[index] = FmkContextPhaseFmha(
            attn, libs[index]._fallback, plans, workspace, pure_context=pure_context
        )
        attn._fmha_manager._cache.clear()
    logger.info(
        f"[musespark_open] fmk_context_fmha: the context rows of mixed steps with "
        f"{_mixed.MIN_GENERATIONS}..{_mixed.MAX_GENERATIONS} generation requests"
        f"{' and every pure context step' if pure_context else ''} run the "
        f"multi-instance context FMHA on {len(chosen)} full-attention layers ({num_ctas} CTAs, "
        f"workspace {workspace.nbytes / 2**20:.1f} MiB; {_fmk.build_note()})"
    )
    return len(chosen)


def install_pure_context(model: torch.nn.Module, compute_capability) -> int:
    """Put an ``FmkPureContextFmha`` just before the thop fallback of every full-attention
    layer's FMHA manager. Returns the number of layers changed.

    Run after ``install`` when both are planned (the two then share its workspace and step
    plan), and before any CUDA graph is captured. Every layer is checked before any
    changes; idempotent.

    Raises:
        ValueError: if a full-attention layer has no thop fallback, or its attention or the
            device is not one the kernel serves.
    """
    sm = sm_of(compute_capability)
    chosen = [layer.self_attn for layer in model.layers if not layer.self_attn.is_sliding]
    refused = [
        f"layer {attention.layer_idx}: {reason}"
        for attention in chosen
        if (reason := _refusal(attention, sm, pure=True)) is not None
    ]
    if refused:
        raise ValueError(
            "[musespark_open] fmk_pure_context_fmha cannot take the pure context steps: "
            + "; ".join(refused)
        )
    device = torch.device("cuda", torch.cuda.current_device())
    num_ctas = torch.cuda.get_device_properties(device).multi_processor_count
    shared = next(
        (lib for attention in chosen if (lib := context_library(attention.attn)) is not None),
        None,
    )
    if shared is not None:
        plans, workspace = shared._plans, shared._workspace
    else:
        first = chosen[0].attn
        workspace = _prepare(device, first.num_heads, first.num_kv_heads, num_ctas)
        plans = StepPlans(num_ctas)
    for attention in chosen:
        attn = attention.attn
        if pure_context_library(attn) is not None:
            continue
        libs = attn._fmha_manager.fmha_libs
        index = next(i for i, fmha in enumerate(libs) if isinstance(fmha, FallbackFmha))
        libs.insert(index, FmkPureContextFmha(attn, libs[index], plans, workspace))
        attn._fmha_manager._cache.clear()
    logger.info(
        f"[musespark_open] fmk_pure_context_fmha: pure context steps run the multi-instance "
        f"context FMHA on {len(chosen)} full-attention layers ({num_ctas} CTAs, workspace "
        f"{workspace.nbytes / 2**20:.1f} MiB{', shared with fmk_context_fmha' if shared else ''}; "
        f"{_fmk.build_note()})"
    )
    return len(chosen)


def context_library(attn) -> Optional[FmkContextPhaseFmha]:
    """The ``FmkContextPhaseFmha`` in ``attn``'s FMHA manager, or None."""
    for fmha in attn._fmha_manager.fmha_libs:
        if isinstance(fmha, FmkContextPhaseFmha):
            return fmha
    return None


__all__ = [
    "KERNEL_ID",
    "KERNEL_KWARGS",
    "kernel_kwargs",
    "FmkContextPhaseFmha",
    "FmkPureContextFmha",
    "StepPlans",
    "context_library",
    "install",
    "install_pure_context",
    "pure_context_library",
    "takes_pure_context",
]
