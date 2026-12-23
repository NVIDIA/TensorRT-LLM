# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# v5.3 variant (renamed *_v53): selected by fmk_context_fmha's v5.3 params
# (SWA, PREP_APPEND, SHADOW, EX2_EMU, APPEND; layers.py); with all of them 0 the lever runs the module without the
# suffix.
"""``fmk_context_fmha``: the context rows of the full-attention layers' mixed steps on the
multi-instance paged context FMHA (``ops/attention/context_fmha_fmk``), sm_107.

A lever (``levers.RULES``): lossless-numeric, on under ``auto`` on aggregated sm107 TEP4
servers, where its accuracy gate holds; the plan installs it (``layers.adopt_model``).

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

Pure context steps (``PURE_CONTEXT``, off by default). With the lever's ``PURE_CONTEXT`` param at 1
the library is also offered on steps that hold context rows only (no generation request, beam
width 1, any input type but ``generation_only``): the FMHA manager then hands such a step's whole
batch to it (a context-phase library and no generation phase), so every full-attention layer of a
ctx-only / prefill step runs the multi-instance kernel instead of the thop op's trtllm-gen cubin. The
cache key separates these steps (generation batch size 0) from the mixed band. Same numerics as on
mixed steps; the accuracy gate covers mixed steps only, so the param stays 0 until a pure-context
gate (GSM8K-long + SPEED-Bench AL on prefill-heavy traffic) passes.

No host synchronisation: every device value is read in stream order. A call this path
cannot serve runs the thop op as before (``ThopContextPhaseFmha.run_context``), logged
once per reason: a stream capture in progress, a mask other than causal, attention sinks,
softmax statistics requested, cross attention, M-RoPE, chunked attention, a sliding window
shorter than the context, no paged context FMHA, a page size other than 32, a Q-only input,
an output that is not contiguous BF16, host lengths that disagree with the call, or a
workspace smaller than the preprocess needs. Pure context steps and mixed steps outside
the band do not reach it.

Numerics: the same precision as the thop op's cubin with another summation order and P
rounding point (the same E4M3 Q / K / V and P, fp32 accumulation, BF16 O, the same
scales), so not bitwise; accuracy-gated (``levers.RULES``). Q, the appended K / V and the
scales are those of the thop op's preprocessing.

Sliding-window layers (``SWA``, off by default). With the lever's
``SWA`` param at 1 the 46 sliding-window layers get the same library with the kernel's
sliding-window build (``window`` = the layer's cyclic window, 2048): pure context steps only, a
call whose cyclic window differs is declined. Order-only vs the thop op's trtllm-gen SWA cubin
(same E4M3 Q / K / V and P precision); accuracy-gated with the bundle below.

Folded prep (``PREP_APPEND``, off by default). With the lever's
``PREP_APPEND`` param at 1, every layer whose attention carries this library re-classes its
attention with ``CtxPrepAppendAttention``: on a pure context step the ``context_prep`` call
runs ``ops/attention/ctx_prep_append`` (``preattn_prep``'s outputs bit for bit, plus E4M3 Q,
the K / V cache append and the FMHA scale words) and this library's call then skips
``thop.trtllm_gen_context_preprocess`` (its decoder-info and QKV kernels); the step's
cumulative Q lengths and each row's request / cache position come from the host lengths once
per step (``StepRows``). Bitwise vs the built-in preprocess by construction; ``SHADOW`` = N > 0
runs the built-in preprocess too on the first N folded calls and logs any byte difference of
Q, the cache slots or the scale words (and, on sliding-window layers, compares the fmk output
with the thop op's), keeping the built-in results.

Install after ``mixed_step_gen_rows`` and before any CUDA graph is captured: it reserves
the partial-result workspace (``max_slots`` slots, about 57 MB at 212 SMs) and compiles
the kernel and its merge on a small synthetic call.
"""

from __future__ import annotations

import dataclasses
import os
import time
from typing import Optional, Sequence, Tuple

import numpy as np
import torch
from torch.utils._python_dispatch import _disable_current_modes

from tensorrt_llm._torch.attention.backends.fmha.interface import FmhaPhase
from tensorrt_llm._torch.attention.backends.fmha.phased import FmhaParams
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
from ...ops.attention import context_fmha_fmk_v53 as _fmk
from ...ops.attention.ctx_prep_append import ctx_append as _ctx_append
from ...ops.attention.ctx_prep_append import ctx_prep_append as _ctx_prep_append
from ..mixed_step_gen_rows import attention as _mixed

#: The SM version the kernel is written for.
SERVED_SM = 107
#: Query instances per CTA and key tile of the build this path runs.
NUM_INST = 4
TILE_N = 64
#: Kernel build of this path (pair-shared S, dual / triple MMA issue, l_mma row sums, prescale 2^8), launched with
#: these keyword arguments by every call and by the warm-up.
KERNEL_ID = "fp8-pair-s-dual-mma"
KERNEL_KWARGS = dict(
    kv_stage=12,
    s_stages=1,
    turn_groups=0,
    self_issue=False,
    pair_s=True,
    tri_s=False,
    p_smem=False,
    l_mma=True,
    dual_mma=True,
)
#: Route: steps of <= 4 requests, >= 4096 new rows, every request over 32k..400k keys run the triple-issuer build
#: (kv_stage 8, dual_mma -> triple_mma); host lengths only.
TRIPLE_KWARGS = dict(KERNEL_KWARGS, kv_stage=8)
#: Planner settings of sliding-window plans (512 short items over 212 CTAs; smaller pieces balance them,
#: -3..-7 % per call vs the defaults).
WINDOW_PLAN_KWARGS = dict(min_piece=8, piece_overhead=6.0)


#: ``MUSESPARK_OPEN_FMK_TRIPLE_ROUTE=wide`` (read by ``install``; unset = the KF route below): every
#: full-attention call whose requests all have at least ``TRIPLE_WIDE_MIN_KV`` keys runs the
#: triple-issuer build, whatever its request count, row count or depth. The dual and triple builds
#: give the same output bitwise.
TRIPLE_ROUTE_ENV = "MUSESPARK_OPEN_FMK_TRIPLE_ROUTE"
TRIPLE_WIDE_MIN_KV = 16384
_ROUTE = {"wide": False}


def _triple(q_lens, kv_lens) -> bool:
    if _ROUTE["wide"]:
        return min(kv_lens) >= TRIPLE_WIDE_MIN_KV
    return (
        len(kv_lens) <= 4
        and sum(q_lens) >= 4096
        and min(kv_lens) >= 32768
        and max(kv_lens) <= 400000
    )


#: Engagement log: one line per ENGAGEMENT_EVERY context phases (16 full-attention layers per step).
ENGAGEMENT_EVERY = 1600
_ENGAGEMENT = {"ran": 0, "declined": 0, "since": 0}


def _log_engagement(ran: bool) -> None:
    e = _ENGAGEMENT
    e["ran" if ran else "declined"] += 1
    e["since"] += 1
    if e["since"] >= ENGAGEMENT_EVERY:
        e["since"] = 0
        logger.info(
            f"[musespark_open] fmk_context_fmha engagement ({KERNEL_ID}): ran {e['ran']} declined {e['declined']} "
            f"context phases so far "
            f"({e['ran'] / max(e['ran'] + e['declined'], 1) * 100:.2f} % on the multi-instance kernel)"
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

    def __init__(self, num_ctas: int, window: int = 0):
        self.num_ctas = num_ctas
        self.window = int(window)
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
                **(dict(WINDOW_PLAN_KWARGS, window=self.window) if self.window else {}),
            )
            self.plan_seconds += time.perf_counter() - start
            self.planned += 1
            self._key = key
        return self._plan


class StepRows:
    """Per step (its host lengths): each row's request and cache position, and the cumulative
    query lengths, on the device (one pinned copy), for ``ctx_prep_append`` and the FMHA."""

    def __init__(self):
        self._key: Optional[Tuple] = None
        self.row_req = self.row_pos = self.cu_q = None

    def get(self, q_lens: Tuple[int, ...], kv_lens: Tuple[int, ...], device):
        key = (q_lens, kv_lens, device)
        if key != self._key:
            rows = sum(q_lens)
            host = np.empty(2 * rows + len(q_lens) + 1, dtype=np.int32)
            host[:rows] = np.repeat(np.arange(len(q_lens), dtype=np.int32), q_lens)
            host[rows : 2 * rows] = np.concatenate(
                [np.arange(k - q, k, dtype=np.int32) for q, k in zip(q_lens, kv_lens)]
            )
            host[2 * rows :] = np.concatenate([[0], np.cumsum(q_lens)]).astype(np.int32)
            buf = _fmk.maybe_pin_memory(torch.from_numpy(host)).to(device, non_blocking=True)
            self.row_req, self.row_pos, self.cu_q = (
                buf[:rows],
                buf[rows : 2 * rows],
                buf[2 * rows :],
            )
            self._key = key
        return self.row_req, self.row_pos, self.cu_q


@dataclasses.dataclass
class FoldedPrep:
    """What ``CtxPrepAppendAttention``'s prep wrote for one layer call, for its FMHA call."""

    rows: int
    q_lens: Tuple[int, ...]
    kv_lens: Tuple[int, ...]
    q_fp8: torch.Tensor
    kv_pool: torch.Tensor
    block_tables: torch.Tensor
    cu_q: torch.Tensor
    bmm1: torch.Tensor
    bmm2: torch.Tensor
    row_pos: torch.Tensor


#: Shadow comparisons left (``SHADOW``), shared by every layer; and their tallies.
_SHADOW = {"left": 0, "calls": 0, "prep_mismatch": 0, "swa_calls": 0, "swa_maxdiff": 0.0}


def takes_pure_context(attn_metadata) -> bool:
    """Whether a step holds context rows only (``PURE_CONTEXT``): at least one context request,
    no generation request, beam width 1. Host-side reads only."""
    return (
        getattr(attn_metadata, "num_contexts", 0) > 0
        and getattr(attn_metadata, "num_generations", 0) == 0
        and getattr(attn_metadata, "beam_width", 1) == 1
    )


class FmkContextPhaseFmha(_mixed.ThopContextPhaseFmha):
    """``ThopContextPhaseFmha`` whose context phase runs the multi-instance context FMHA.

    Offered on the same steps as its base (``_is_supported`` is inherited); a call it
    cannot serve runs the base's thop context phase.
    """

    def __init__(
        self,
        attn,
        fallback,
        plans: StepPlans,
        workspace: _fmk.FmkWorkspace,
        pure_context: bool = False,
        window: int = 0,
    ):
        super().__init__(attn, fallback)
        self._plans = plans
        self._workspace = workspace
        #: Sliding-window build (``SWA``): the layer's cyclic window; pure context steps only.
        self.window = int(window)
        #: Set by ``CtxPrepAppendAttention`` for the layer call in flight (``PREP_APPEND``).
        self.folded: Optional[FoldedPrep] = None
        self.folded_calls = 0
        self.fold_dropped = 0
        #: ``APPEND``: Q quant + K / V append in this eager call (``ctx_append``) instead of the
        #: built-in context preprocess; set by ``install``.
        self.append_rows: Optional[StepRows] = None
        self.append_calls = 0
        #: Also offered on pure context steps (the lever's ``PURE_CONTEXT`` param).
        self.pure_context = bool(pure_context)
        self._pure_step = False
        #: Context phases run on the multi-instance kernel, and declined (thop op).
        self.fmk_calls = 0
        self.declined_calls = 0

    def _is_supported(self, q, k, v, metadata, forward_args, *, phase=None) -> bool:
        if self.window and not (phase == FmhaPhase.CONTEXT and takes_pure_context(metadata)):
            return False
        if self.pure_context and phase == FmhaPhase.CONTEXT and takes_pure_context(metadata):
            if forward_args.attention_input_type == AttentionInputType.generation_only:
                return False
            if forward_args.output is None or forward_args.output_sf is not None:
                return False
            return self._fallback.is_supported(q, k, v, metadata, forward_args)
        return super()._is_supported(q, k, v, metadata, forward_args, phase=phase)

    def _step_kind(self) -> str:
        return "a pure context step" if self._pure_step else "a mixed step's context rows"

    def run_context(self, params: FmhaParams) -> None:
        self._pure_step = takes_pure_context(params.meta)
        kind = "pure" if self._pure_step else "mixed"
        lengths = self._host_lengths(params)
        reason = self._decline(params, lengths)
        folded, self.folded = self.folded, None
        if (
            reason is None
            and folded is not None
            and (folded.rows != params.num_tokens or (folded.q_lens, folded.kv_lens) != lengths)
        ):
            reason = "a folded prep of other lengths"
        if reason is not None:
            self.declined_calls += 1
            _log_engagement(False)
            logger.info_once(
                f"[musespark_open] fmk_context_fmha: {self._step_kind()} ran the thop op "
                f"(layer {self.attn.layer_idx}): {reason}",
                key=f"musespark_open.fmk_context_fmha.decline.{kind}.{reason}",
            )
            super().run_context(params)
            return
        self._run_fmk(params, *lengths, folded=folded)
        self.fmk_calls += 1
        _log_engagement(True)
        self.context_calls += 1
        logger.info_once(
            f"[musespark_open] fmk_context_fmha: {self._step_kind()} "
            f"({params.batch_size} requests, {params.num_tokens} rows, layer "
            f"{self.attn.layer_idx}) ran the multi-instance context FMHA",
            key=f"musespark_open.fmk_context_fmha.ran.{kind}",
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
        if self.window:
            if params.cyclic_attention_window_size != self.window:
                return f"a cyclic window of {params.cyclic_attention_window_size} (built for {self.window})"
        elif 0 < params.cyclic_attention_window_size < params.max_past_kv_length:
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

    def _run_fmk(
        self, params: FmhaParams, q_lens, kv_lens, folded: Optional[FoldedPrep] = None
    ) -> None:
        attn = params.attn
        batch, num_tokens = params.batch_size, params.num_tokens
        heads, head_dim = attn.num_heads, attn.head_dim
        if folded is None and self.append_rows is not None:
            folded = self._append(params, q_lens, kv_lens)
        shadow = folded is not None and _SHADOW["left"] > 0
        if folded is not None and not shadow:
            q = folded.q_fp8.view(num_tokens, heads, head_dim)
            kv_pool, block_tables, cu_q = folded.kv_pool, folded.block_tables, folded.cu_q
            bmm1_scale, bmm2_scale = folded.bmm1, folded.bmm2
            self.folded_calls += 1
        else:
            if shadow:
                before = _slot_bytes(folded)
            q, kv_pool, block_tables, cu_q, bmm1_scale, bmm2_scale = self._preprocess(params)
            if shadow:
                _shadow_prep(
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
        plan = self._plans.get(q_lens, kv_lens, q.device)
        out = params.output.view(num_tokens, heads, head_dim)
        # Output shadow on every layer kind (full layers calibrate the class: fmk vs the thop cubin there
        # is the accuracy-gated difference).
        swa_ref = _SHADOW["left"] > 0
        _fmk.paged_context_fmha_fmk(
            q,
            kv_pool,
            block_tables,
            cu_q,
            params.sequence_lengths[:batch],
            plan,
            bmm1_scale[1:2],
            bmm2_scale[0:1],
            out,
            workspace=self._workspace,
            **(TRIPLE_KWARGS if (not self.window and _triple(q_lens, kv_lens)) else KERNEL_KWARGS),
        )
        if swa_ref:
            # Output shadow: the thop op's trtllm-gen cubin on the same call (it re-appends the
            # same K / V bytes); compare, keep the thop output.
            mine = out.clone()
            super().run_context(params)
            _shadow_swa(self.attn.layer_idx, mine, out, "swa" if self.window else "full")
        if shadow or swa_ref:
            _SHADOW["left"] -= 1

    def _append(self, params: FmhaParams, q_lens, kv_lens) -> Optional[FoldedPrep]:
        """``APPEND``: the preprocess's Q / K / V writes and scale words from the fused operand, or None
        (the built-in preprocess runs) for an operand this kernel does not take."""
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
            or (fwd.out_scale is not None)
        ):
            logger.info_once(
                "[musespark_open] fmk_context_fmha APPEND: a call kept the built-in preprocess (operand / scales)",
                key="musespark_open.fmk_context_fmha.append.decline",
            )
            return None
        row_req, row_pos, cu_q = self.append_rows.get(tuple(q_lens), tuple(kv_lens), qkv.device)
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
        _ctx_append(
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
        self.append_calls += 1
        return FoldedPrep(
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

    def _preprocess(self, params: FmhaParams):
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


def _slot_bytes(folded: FoldedPrep) -> torch.Tensor:
    """The cache bytes of the step's K and V slots, as the folded prep wrote them."""
    req = torch.repeat_interleave(
        torch.arange(len(folded.q_lens), device=folded.cu_q.device),
        torch.tensor(folded.q_lens, device=folded.cu_q.device),
    )
    pos = folded.row_pos.long()
    page = folded.kv_pool.shape[2]
    k_pages = folded.block_tables[req, 0, pos // page].long()
    v_pages = folded.block_tables[req, 1, pos // page].long()
    raw = folded.kv_pool.view(torch.uint8)
    return torch.stack([raw[k_pages, :, pos % page], raw[v_pages, :, pos % page]]).clone()


def _shadow_prep(
    layer, folded, before, q, kv_pool, block_tables, cu_q, bmm1, bmm2, rows, heads, head_dim
):
    after = _slot_bytes(folded)
    kv_bad = int((after != before).sum())
    q_bad = int(
        (
            q.reshape(-1).view(torch.uint8)
            != folded.q_fp8.reshape(-1)[: rows * heads * head_dim].view(torch.uint8)
        ).sum()
    )
    cu_bad = int((cu_q[: cu_q.numel()].to(torch.int32)[: folded.cu_q.numel()] != folded.cu_q).sum())
    s_bad = int((bmm1[:2] != folded.bmm1[:2]).sum()) + int((bmm2[:1] != folded.bmm2[:1]).sum())
    same_pool = kv_pool.data_ptr() == folded.kv_pool.data_ptr()
    _SHADOW["calls"] += 1
    if kv_bad or q_bad or cu_bad or s_bad or not same_pool:
        _SHADOW["prep_mismatch"] += 1
    logger.info(
        f"[musespark_open] fmk_context_fmha SHADOW prep layer {layer}: rows {rows}, kv-slot bytes differing "
        f"{kv_bad} / {before.numel()}, Q bytes differing {q_bad}, cu_q {cu_bad}, scale words {s_bad}, same pool "
        f"{same_pool} (calls {_SHADOW['calls']}, mismatching {_SHADOW['prep_mismatch']})"
    )


def _shadow_swa(layer, mine: torch.Tensor, ref: torch.Tensor, kind: str = "swa") -> None:
    a, b = mine.float(), ref.float()
    diff = (a - b).abs()
    tol = b.abs().clamp_min(1e-3) * 2.0**-7
    _SHADOW["swa_calls"] += 1
    _SHADOW["swa_maxdiff"] = max(_SHADOW["swa_maxdiff"], float(diff.max()))
    logger.info(
        f"[musespark_open] fmk_context_fmha SHADOW {kind} layer {layer}: rows {a.shape[0]}, max|diff| "
        f"{float(diff.max()):.4g}, mean|diff| {float(diff.mean()):.3g}, within 1 bf16 ulp "
        f"{float((diff <= tol).float().mean()) * 100:.2f} %, finite {bool(torch.isfinite(a).all())} "
        f"(|ref| mean {float(b.abs().mean()):.3g})"
    )


def _refusal(attention, sm: Optional[int]) -> Optional[str]:
    attn = attention.attn
    if sm != SERVED_SM:
        return f"the kernel is written for sm{SERVED_SM}, not sm{sm}"
    if _mixed.context_library(attn) is None:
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


def _warm_up(
    device: torch.device,
    num_heads: int,
    num_kv_heads: int,
    num_ctas: int,
    workspace,
    window: int = 0,
):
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
        **({"window": window} if window else {}),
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
        **KERNEL_KWARGS,
    )
    if window:
        torch.cuda.synchronize(device)
        if not bool(torch.isfinite(out).all()):
            raise ValueError(
                "[musespark_open] fmk_context_fmha: the sliding-window warm-up call failed"
            )
        logger.info(
            f"[musespark_open] fmk_context_fmha: sliding-window build (window {window}) warm-up OK"
        )
        return
    logger.info(
        f"[musespark_open] fmk_context_fmha: kernel build {KERNEL_ID} {KERNEL_KWARGS} warm-up OK"
    )
    if plan.merge_meta is None or not bool(torch.isfinite(out).all()):
        raise ValueError(
            "[musespark_open] fmk_context_fmha: the warm-up call did not run as planned "
            f"(merges {0 if plan.merge_meta is None else plan.merge_meta.shape[0]})"
        )


def _prepare(
    device: torch.device, num_heads: int, num_kv_heads: int, num_ctas: int, window: int = 0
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
        if window:
            _warm_up(device, num_heads, num_kv_heads, num_ctas, workspace, window)
    return workspace


class CtxPrepAppendAttention:
    """Mixin re-classed in front of an attention class carrying ``context_prep`` (``PREP_APPEND``).

    A pure context step's ``context_prep`` call that fits runs ``ctx_prep_append`` in place of
    ``preattn_prep`` and hands what it wrote to the layer's ``FmkContextPhaseFmha``
    (``folded``), whose call then skips the built-in context preprocess. Any other call is
    exactly the class behind it. A fold the library does not consume (it declined, or another
    library ran) is dropped after the attention call: the built-in preprocess then ran on the
    same fused operand and rewrote the same cache bytes.
    """

    _ctx_fold_md = None
    _ctx_fold_rows: Optional[StepRows] = None
    _ctx_fold_lib: Optional["FmkContextPhaseFmha"] = None

    def forward(self, position_ids, hidden_states, attn_metadata, *args, **kwargs):
        self._ctx_fold_md = attn_metadata if kwargs.get("context_prep") is not None else None
        try:
            return super().forward(position_ids, hidden_states, attn_metadata, *args, **kwargs)
        finally:
            self._ctx_fold_md = None
            lib = self._ctx_fold_lib
            if lib is not None and lib.folded is not None:
                lib.folded = None
                lib.fold_dropped += 1

    def _ctx_fold_decline(self, qkv, md) -> Optional[str]:
        lib = self._ctx_fold_lib
        if lib is None or not takes_pure_context(md) or not (lib.pure_context or lib.window):
            return "not a pure context step of an fmk layer"
        if torch.cuda.is_current_stream_capturing():
            return "a stream capture is in progress"
        if getattr(self, "_context_prep", None) is None or not self._fits_context_prep(
            qkv, None if self.skip_rope else self._ctx_fold_pos
        ):
            return "the projection does not fit context_prep"
        if qkv.shape[0] != md.num_tokens:
            return "padded rows"
        attn = self.attn
        if (
            getattr(attn, "kv_scale_orig_quant", None) is None
            or getattr(attn, "kv_scale_quant_orig", None) is None
        ):
            return "no FP8 KV scales"
        return None

    def preprocess_qkv(self, qkv: torch.Tensor, position_ids: Optional[torch.Tensor]):
        md = self._ctx_fold_md
        if md is None:
            return super().preprocess_qkv(qkv, position_ids)
        self._ctx_fold_pos = position_ids
        reason = self._ctx_fold_decline(qkv, md)
        if reason is not None:
            logger.info_once(
                f"[musespark_open] fmk_context_fmha PREP_APPEND: layer call runs preattn_prep + the built-in "
                f"preprocess ({reason})",
                key=f"musespark_open.fmk_context_fmha.prep_append.decline.{reason}",
            )
            return super().preprocess_qkv(qkv, position_ids)
        attn, lib = self.attn, self._ctx_fold_lib
        batch = md.num_seqs
        q_lens = tuple(md.prompt_lens_cpu_runtime[:batch].tolist())
        kv_lens = tuple(md.kv_lens_runtime[:batch].tolist())
        row_req, row_pos, cu_q = self._ctx_fold_rows.get(q_lens, kv_lens, qkv.device)
        kv_pool, block_tables, _ = thop.build_trtllm_gen_kv_cache_metadata(
            md.host_kv_cache_pool_pointers,
            md.host_kv_cache_pool_mapping,
            md.kv_cache_block_offsets,
            attn.get_local_layer_idx(md),
            self.num_key_value_heads,
            md.tokens_per_block,
            self.head_dim,
            2,
            lib._get_total_num_blocks(md),
            attn.quant_mode,
            0,
            batch,
            torch.bfloat16,
        )
        rows = qkv.shape[0]
        q_fp8 = torch.empty(
            rows * self.num_heads * self.head_dim, dtype=torch.float8_e4m3fn, device=qkv.device
        )
        scales = torch.empty(3, dtype=torch.float32, device=qkv.device)
        rope = not self.skip_rope
        qkv_out, gate = _ctx_prep_append(
            qkv,
            self.rotary_emb.rotary_cos_sin if rope else None,
            position_ids if rope else None,
            self.num_heads,
            self.num_key_value_heads,
            self.q_norm.variance_epsilon,
            self.scale_query_by,
            self._qkv_layout_inverse is not None,
            kv_pool,
            block_tables,
            row_req,
            row_pos,
            attn.kv_scale_orig_quant,
            attn.kv_scale_quant_orig,
            q_fp8,
            scales[0:2],
            scales[2:3],
            get_bmm1_scale(attn),
            1.0,
        )
        lib.folded = FoldedPrep(
            rows,
            q_lens,
            kv_lens,
            q_fp8,
            kv_pool,
            block_tables,
            cu_q,
            scales[0:2],
            scales[2:3],
            row_pos,
        )
        return qkv_out, None, None, gate


def _fold_class(base: type) -> type:
    return type(f"{base.__name__}CtxPrepAppend", (CtxPrepAppendAttention, base), {})


def install(
    model: torch.nn.Module,
    compute_capability,
    pure_context: bool = False,
    swa: bool = False,
    prep_append: bool = False,
    shadow: int = 0,
    ex2_emu: int = 0,
    append: bool = False,
) -> int:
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
    if ex2_emu:
        KERNEL_KWARGS["ex2_emu"] = TRIPLE_KWARGS["ex2_emu"] = int(ex2_emu)
    route = os.environ.get(TRIPLE_ROUTE_ENV, "").strip()
    if route not in ("", "kf", "wide"):
        raise ValueError(f"{TRIPLE_ROUTE_ENV} must be kf or wide, got {route!r}")
    _ROUTE["wide"] = route == "wide"
    if _ROUTE["wide"]:
        logger.info(
            f"[musespark_open] fmk_context_fmha: triple route wide (full-attention calls with every "
            f"request >= {TRIPLE_WIDE_MIN_KV} keys)"
        )
    _SHADOW["left"] = int(shadow)
    chosen = [layer.self_attn for layer in model.layers if not layer.self_attn.is_sliding]
    sliding = (
        [layer.self_attn for layer in model.layers if layer.self_attn.is_sliding] if swa else []
    )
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
    windows = sorted({int(a.attention_window_size or 0) for a in sliding} - {0})
    if sliding and len(windows) != 1:
        raise ValueError(f"[musespark_open] fmk_context_fmha SWA: sliding windows {windows}")
    window = windows[0] if sliding else 0
    workspace = _prepare(device, first.num_heads, first.num_kv_heads, num_ctas, window)
    plans = StepPlans(num_ctas)
    swa_plans = StepPlans(num_ctas, window) if sliding else None
    rows = StepRows()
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
    for attention in sliding:
        attn = attention.attn
        libs = attn._fmha_manager.fmha_libs
        if context_library(attn) is None:
            # First in the list: the manager returns the first library that takes a whole batch,
            # and a sliding-window layer's trtllm-gen library takes pure context steps whole; this
            # library takes only pure context steps (context phase), so nothing else changes.
            fallback = next(fmha for fmha in libs if isinstance(fmha, _mixed.FallbackFmha))
            libs.insert(
                0,
                FmkContextPhaseFmha(
                    attn, fallback, swa_plans, workspace, pure_context=True, window=window
                ),
            )
            attn._fmha_manager._cache.clear()
    if append:
        for attention in chosen + sliding:
            lib = context_library(attention.attn)
            if lib is not None:
                lib.append_rows = rows
    if prep_append:
        for attention in chosen + sliding:
            if not isinstance(attention, CtxPrepAppendAttention):
                attention.__class__ = _fold_class(type(attention))
            attention._ctx_fold_lib = context_library(attention.attn)
            attention._ctx_fold_rows = rows
    logger.info(
        f"[musespark_open] fmk_context_fmha: the context rows of mixed steps with "
        f"{_mixed.MIN_GENERATIONS}..{_mixed.MAX_GENERATIONS} generation requests"
        f"{' and every pure context step' if pure_context else ''} run the "
        f"multi-instance context FMHA on {len(chosen)} full-attention layers ({num_ctas} CTAs, "
        f"workspace {workspace.nbytes / 2**20:.1f} MiB)"
        + (
            f"; SWA: {len(sliding)} sliding-window layers (window {window}, pure context steps)"
            if sliding
            else ""
        )
        + ("; PREP_APPEND: ctx_prep_append folds the context preprocess" if prep_append else "")
        + ("; APPEND: ctx_append replaces the context preprocess in the fmk call" if append else "")
        + (f"; SHADOW {shadow}" if shadow else "")
        + (f"; EX2_EMU {ex2_emu}/16" if ex2_emu else "")
    )
    return len(chosen) + len(sliding)


def context_library(attn) -> Optional[FmkContextPhaseFmha]:
    """The ``FmkContextPhaseFmha`` in ``attn``'s FMHA manager, or None."""
    for fmha in attn._fmha_manager.fmha_libs:
        if isinstance(fmha, FmkContextPhaseFmha):
            return fmha
    return None


__all__ = [
    "takes_pure_context",
    "FmkContextPhaseFmha",
    "StepPlans",
    "context_library",
    "install",
]
