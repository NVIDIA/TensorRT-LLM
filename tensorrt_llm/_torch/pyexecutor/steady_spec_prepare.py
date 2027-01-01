# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Steady-state one-model MTP decode input preparation.

A decode step whose batch is the previous step's (same requests and slots, each verifying the previous
step's device drafts, same CUDA graph metadata, no padding) needs only a few new integers per request. The
preparer records a full ``DecoderInputPreparer.prepare_inputs`` pass of such a step (``record_batch``); later
matching steps write those integers to a pinned host slab (3-slot ring, fenced by events) and one Triton
kernel stages every device input from it, including the CUDA graph's static inputs. The attention
metadata's ``prepare_steady_decode_step`` stands in for its ``prepare()`` where it supports it.

A model with ``steady_decode_prepare`` stages its steps with a kernel that issues its loads before its
stores and also takes CUDA graph padding rows, the previous step's output rows and, with attention TP on
the SM100 family, the graph's Engram pre-replay refresh (hook positions, history scatter, every layer's hashes;
the replay then skips its hooks). Its passes with no previous step on the device are recorded too, and a
step whose requests all join on the recorded metadata and padding rows (their first step on this worker:
the last token and the drafts from the host, no previous step to correct) is staged the same way
(``admits``): the slab also carries those tokens, and the record then describes the joined batch.

A dynamic batch must keep the graph metadata, bucket size and draft length. It requires zero-copy
slabs and does not support MRoPE. New requests precede the requests that verify device drafts.
The slab carries the new tokens and updated prompt lengths. Context rows, attention-DP dummies and
incompatible layouts take the full pass. A mixed batch leaves the Engram refresh to the replay hook.

With ``stage_rng`` (``RuntimeHooks.steady_stage_rng`` or ``pack_spec_rng_uploads``) and zero-copy slabs the same
kernel also writes the step's Philox state for sampling (``SpecMetadata.request_seeds`` / ``request_offsets`` /
``seeds`` / ``offsets``) from a second pinned ring, instead of four host-to-device copies on the critical stream. The
host computes the same values and advances the same offset windows (``SpecMetadata._populate_request_rng_state``);
only the delivery changes.

With ``slab_args`` (``RuntimeHooks.steady_stage_slab_args``) as well, a zero-copy slab carries the loads-first
kernel's arguments in front of the staged words and the launch passes the slab alone; the values are the same.
"""

import operator
import types
from dataclasses import dataclass, field
from functools import partial
from typing import TYPE_CHECKING, Any, NamedTuple

import numpy as np
import torch
import triton
import triton.language as tl

from tensorrt_llm._torch.kernels.blackwell.engram.steady_refresh import scatter_and_hash_decode_rows
from tensorrt_llm._utils import current_cuda_stream, is_sm_100f, prefer_pinned
from tensorrt_llm.logger import logger

from ..attention.backends.interface import AttentionMetadata
from ..attention.backends.trtllm import TrtllmAttentionMetadata
from ..host_completion import host_completion_event
from ..speculative.spec_sampler_base import SampleStateTensorsSpec, StepOutputRows
from . import device_copy
from .llm_request import get_draft_token_length
from .steady_graph import SteadyStage

if TYPE_CHECKING:
    from ..modules.engram.engram import DecodeRefreshPlan, EngramHashProvider
    from ..speculative.interface import SpecMetadata
    from .cuda_graph_runner import CUDAGraphRunner
    from .engine.runners.decoder.inputs import _SteadyStepInputs
    from .llm_request import LlmRequest
    from .sampler import SampleStateTensors

__all__ = [
    "DynamicBatch",
    "SteadyMtpPrepare",
    "SteadyMtpRecord",
    "stage_steady_inputs",
    "steady_glue_enabled",
]

# Depth of the host slab ring.
_RING = 3


def _staging_words(num_rows: int, num_tokens: int) -> int:
    """Worst-case slab words before seed cells: slots, KV and prompt lengths,
    history rows, positions, and tokens for an admission."""
    return 4 * num_rows + 2 * num_tokens


# Integer args unspecialized, pointers not specialized on alignment, one BLOCK for every batch size: one variant
# per engine, compiled during warmup instead of at each new batch size.
_STAGE_INT_ARGS = [
    "nnt_tok_stride",
    "nnt_slot_stride",
    "nd_slot_stride",
    "mrope_axis_stride",
    "static_pos_axis_stride",
    "rng_span",
    "B",
]
_STAGE_PTR_ARGS = [
    "slab",
    "next_new_tokens",
    "next_drafts",
    "new_lens",
    "input_ids",
    "draft_tokens",
    "prev_batch_idx",
    "prev_pos_idx",
    "prev_pos_offsets",
    "prev_kv_offsets",
    "positions",
    "mrope_positions",
    "gather_ids",
    "kv_lens_out",
    "static_ids",
    "static_pos",
    "rng_slab",
    "req_seeds_out",
    "req_offsets_out",
    "seeds_out",
    "offsets_out",
]
_DECODE_STAGE_INT_ARGS = [
    *_STAGE_INT_ARGS,
    "nd_col_stride",
    "B_ALL",
    "host_rows",
    "history_columns",
    "lookup_max",
    "pad_id",
    "dead",
    "hash_rows",
    "num_seeds",
]
_DECODE_STAGE_PTR_ARGS = [
    *_STAGE_PTR_ARGS,
    "prompt_lens_out",
    "hook_pos",
    "rows",
    "lookup",
    "history",
    "multipliers",
    "moduli",
    "hashes",
]


class _SteadyCopySite(device_copy.CopySiteEnum):
    ENGRAM_ROWS = ("steady.engram_rows", device_copy.Direction.D2D)


# The packed decode launch reads its arguments from int64 words in front of a zero-copy slab: those of
# _steady_decode_stage_kernel after the slab, in order, with a pointer's element type (None: an integer).
_DECODE_WORDS = (
    ("next_new_tokens", torch.int32),
    ("nnt_tok_stride", None),
    ("nnt_slot_stride", None),
    ("next_drafts", torch.int32),
    ("nd_slot_stride", None),
    ("nd_col_stride", None),
    ("new_lens", torch.int32),
    ("input_ids", torch.int32),
    ("draft_tokens", torch.int32),
    ("prev_batch_idx", torch.int32),
    ("prev_pos_idx", torch.int32),
    ("prev_pos_offsets", torch.int32),
    ("prev_kv_offsets", torch.int32),
    ("positions", torch.int32),
    ("mrope_positions", torch.int32),
    ("mrope_axis_stride", None),
    ("gather_ids", torch.int32),
    ("kv_lens_out", torch.int32),
    ("prompt_lens_out", torch.int32),
    ("static_ids", torch.int32),
    ("static_pos", torch.int32),
    ("static_pos_axis_stride", None),
    ("rng_slab", torch.int64),
    ("req_seeds_out", torch.int64),
    ("req_offsets_out", torch.int64),
    ("seeds_out", torch.int64),
    ("offsets_out", torch.int64),
    ("rng_span", None),
    ("B", None),
    ("B_ALL", None),
    ("host_rows", None),
    ("hook_pos", torch.int32),
    ("rows", torch.int64),
    ("lookup", torch.int64),
    ("history", torch.int32),
    ("history_columns", None),
    ("lookup_max", None),
    ("pad_id", None),
    ("dead", None),
    ("multipliers", torch.int64),
    ("moduli", torch.int64),
    ("hashes", torch.int64),
    ("hash_rows", None),
    ("num_seeds", None),
)
# Header words: even, so the int32 slab after them stays 16-byte aligned.
DECODE_HEADER_INT32 = 2 * (len(_DECODE_WORDS) + len(_DECODE_WORDS) % 2)
_DECODE_HEADER_INT32 = tl.constexpr(DECODE_HEADER_INT32)
# Tensors usually another object at every launch (the previous step's outputs, the prompt lens target, the hook
# positions view, the Philox ring slot); the stable pointers' addresses are re-read only when one of them changes.
_DECODE_VOLATILE = {
    "next_new_tokens",
    "next_drafts",
    "new_lens",
    "prompt_lens_out",
    "rng_slab",
    "hook_pos",
}
_DECODE_INTS = [k for k, (_, dtype) in enumerate(_DECODE_WORDS) if dtype is None]
_DECODE_VOLATILE_PTRS = [
    k
    for k, (name, dtype) in enumerate(_DECODE_WORDS)
    if dtype is not None and name in _DECODE_VOLATILE
]
_DECODE_STABLE_PTRS = [
    k
    for k, (name, dtype) in enumerate(_DECODE_WORDS)
    if dtype is not None and name not in _DECODE_VOLATILE
]
_decode_ints = operator.itemgetter(*_DECODE_INTS)
_decode_volatile = operator.itemgetter(*_DECODE_VOLATILE_PTRS)
_decode_stable = operator.itemgetter(*_DECODE_STABLE_PTRS)


class DecodeStageHeader:
    """Writes the packed decode launch's header words. The stable pointers' addresses are read again only
    when one of their tensors (by identity) changes; it holds the stable tensors whose addresses it wrote."""

    def __init__(self) -> None:
        # False once a pointer argument is not a tensor of its word's element type: launches take the
        # argument kernel from then on.
        self.ok = True
        self._stable: tuple | None = None
        self._stable_addresses: list[int] = []

    def _check(self, indices: list[int], tensors: tuple, stand_ins: tuple) -> bool:
        for k, tensor in zip(indices, tensors):
            if any(tensor is s for s in stand_ins):
                continue
            name, dtype = _DECODE_WORDS[k]
            if not isinstance(tensor, torch.Tensor) or tensor.dtype != dtype:
                logger.warning(
                    f"steady staging: {name} is not a {dtype} tensor; launching the argument kernel"
                )
                self.ok = False
                return False
        return True

    def write(self, words: np.ndarray, args: tuple, stand_ins: tuple) -> bool:
        """Write the launch's ``args`` (the argument kernel's after the slab) into ``words``; False when the
        launch must take the argument kernel. ``stand_ins`` are the tensors passed for unread pointers."""
        if not self.ok:
            return False
        stable = _decode_stable(args)
        if self._stable is None or not all(map(operator.is_, stable, self._stable)):
            if not self._check(_DECODE_STABLE_PTRS, stable, stand_ins):
                return False
            self._stable = stable
            self._stable_addresses = [tensor.data_ptr() for tensor in stable]
        volatile = _decode_volatile(args)
        if not self._check(_DECODE_VOLATILE_PTRS, volatile, stand_ins):
            return False
        words[_DECODE_STABLE_PTRS] = self._stable_addresses
        words[_DECODE_VOLATILE_PTRS] = [tensor.data_ptr() for tensor in volatile]
        words[_DECODE_INTS] = _decode_ints(args)
        return True


def steady_glue_enabled(enable_attention_dp: bool) -> bool:
    """The staging launch also does the Engram pre-replay refresh: attention TP on the SM100 family."""
    return not enable_attention_dp and is_sm_100f()


def _stage_jit(**kwargs):
    try:
        return triton.jit(**kwargs)
    except TypeError:  # a Triton without do_not_specialize_on_alignment
        kwargs.pop("do_not_specialize_on_alignment", None)
        return triton.jit(**kwargs)


@_stage_jit(do_not_specialize=_STAGE_INT_ARGS, do_not_specialize_on_alignment=_STAGE_PTR_ARGS)
def _steady_stage_kernel(
    slab,  # int32 [slots (B) | positions (B * T) | kv lens (B, HAS_KV)]
    next_new_tokens,  # [>= T, num_slots, 1] previous step's next-step input tokens
    nnt_tok_stride,
    nnt_slot_stride,
    next_drafts,  # [num_slots, >= D]
    nd_slot_stride,
    new_lens,  # [num_slots] previous step's accepted-token counts
    input_ids,
    draft_tokens,
    prev_batch_idx,
    prev_pos_idx,
    prev_pos_offsets,
    prev_kv_offsets,
    positions,
    mrope_positions,  # [3, 1, max_tokens] or a dummy when HAS_MROPE is False
    mrope_axis_stride,
    gather_ids,
    kv_lens_out,  # [B] kv_lens_cuda (HAS_KV): slab[2B + B*T + r]
    static_ids,  # graph static input ids (HAS_STATIC)
    static_pos,  # graph static positions, [3, 1, M] (mrope) or [1, M]
    static_pos_axis_stride,
    rng_slab,  # int64 [2 * B] (HAS_RNG): each request's Philox seed, then its offset-window base
    req_seeds_out,  # int64 [B] SpecMetadata.request_seeds (HAS_RNG)
    req_offsets_out,  # int64 [B] SpecMetadata.request_offsets (HAS_RNG)
    seeds_out,  # int64 [B * T] SpecMetadata.seeds, one per logits row (HAS_RNG)
    offsets_out,  # int64 [B * T] SpecMetadata.offsets (HAS_RNG)
    rng_span,  # Philox offsets between a request's consecutive rows (_RNG_SLOT_SPAN)
    B,
    T: tl.constexpr,
    D: tl.constexpr,
    HAS_MROPE: tl.constexpr,
    HAS_KV: tl.constexpr,
    HAS_STATIC: tl.constexpr,
    HAS_RNG: tl.constexpr,
    BLOCK: tl.constexpr,
):
    i = tl.arange(0, BLOCK)
    # token rows: request r = i // T, position j = i % T
    tok = i < B * T
    r = i // T
    j = i % T
    slot = tl.load(slab + r, mask=tok, other=0)
    pos = tl.load(slab + B + i, mask=tok, other=0)
    ids = tl.load(next_new_tokens + j * nnt_tok_stride + slot * nnt_slot_stride, mask=tok, other=0)
    tl.store(input_ids + i, ids, mask=tok)
    tl.store(positions + i, pos, mask=tok)
    if HAS_STATIC:
        tl.store(static_ids + i, ids, mask=tok)
        tl.store(static_pos + i, pos, mask=tok)
        if HAS_MROPE:
            tl.store(static_pos + static_pos_axis_stride + i, pos, mask=tok)
            tl.store(static_pos + 2 * static_pos_axis_stride + i, pos, mask=tok)
    if HAS_MROPE:
        tl.store(mrope_positions + i, pos, mask=tok)
        tl.store(mrope_positions + mrope_axis_stride + i, pos, mask=tok)
        tl.store(mrope_positions + 2 * mrope_axis_stride + i, pos, mask=tok)
    tl.store(gather_ids + i, i, mask=tok)
    tl.store(prev_pos_idx + i, slot, mask=tok)
    lens = tl.load(new_lens + slot, mask=tok, other=0)
    tl.store(prev_pos_offsets + i, lens, mask=tok)
    # request rows
    req = i < B
    slot_r = tl.load(slab + i, mask=req, other=0)
    tl.store(prev_batch_idx + i, slot_r, mask=req)
    lens_r = tl.load(new_lens + slot_r, mask=req, other=0)
    tl.store(prev_kv_offsets + i, lens_r - T, mask=req)
    if HAS_KV:
        tl.store(kv_lens_out + i, tl.load(slab + B + B * T + i, mask=req, other=0), mask=req)
    if HAS_RNG:
        # The layout SpecMetadata._populate_request_rng_state uploads: request_* per request, and per logits
        # row (request r = i // T, row j = i % T) the request's seed and offset_r + j * rng_span.
        tl.store(req_seeds_out + i, tl.load(rng_slab + i, mask=req, other=0), mask=req)
        tl.store(req_offsets_out + i, tl.load(rng_slab + B + i, mask=req, other=0), mask=req)
        row_seed = tl.load(rng_slab + r, mask=tok, other=0)
        row_off = tl.load(rng_slab + B + r, mask=tok, other=0)
        tl.store(seeds_out + i, row_seed, mask=tok)
        tl.store(offsets_out + i, row_off + j.to(tl.int64) * rng_span, mask=tok)
    # draft rows: request i // D, draft i % D
    drf = i < B * D
    slot_d = tl.load(slab + i // D, mask=drf, other=0)
    dval = tl.load(next_drafts + slot_d * nd_slot_stride + i % D, mask=drf, other=0)
    tl.store(draft_tokens + i, dval, mask=drf)


# The staging body of a model with steady_decode_prepare: also padding rows, first steps from the
# host, the previous step's output rows and the Engram refresh, with every load before the stores.
@triton.jit
def _steady_decode_stage_body(
    slab,  # int32 [slots (B) | positions (B_ALL*T) | kv lens (B_ALL, HAS_KV) | tokens (host_rows*T) | prompt
    # lengths (B_ALL, HAS_PROMPT) | history rows (B) and seeds (4 x num_seeds) (GLUE and FROM_HOST)]
    # The previous step's next-step input tokens [>= T, num_slots, 1], drafts [num_slots, >= D] and
    # accepted-token counts [num_slots]; with BY_ROW its forward outputs, one row per request instead.
    next_new_tokens,
    nnt_tok_stride,
    nnt_slot_stride,
    next_drafts,
    nd_slot_stride,
    nd_col_stride,
    new_lens,
    input_ids,
    draft_tokens,
    prev_batch_idx,
    prev_pos_idx,
    prev_pos_offsets,
    prev_kv_offsets,
    positions,
    mrope_positions,  # [3, 1, max_tokens] or a dummy when HAS_MROPE is False
    mrope_axis_stride,
    gather_ids,
    kv_lens_out,  # [B_ALL] kv_lens_cuda (HAS_KV): slab[B + B_ALL*T + r]
    prompt_lens_out,  # [B_ALL] prompt_lens_cuda (HAS_PROMPT)
    static_ids,  # graph static input ids (HAS_STATIC)
    static_pos,  # graph static positions, [3, 1, M] (mrope) or [1, M]
    static_pos_axis_stride,
    rng_slab,  # int64 [2 * B_ALL] (HAS_RNG): each request's Philox seed, then its offset-window base
    req_seeds_out,  # int64 [B_ALL] SpecMetadata.request_seeds (HAS_RNG)
    req_offsets_out,  # int64 [B_ALL] SpecMetadata.request_offsets (HAS_RNG)
    seeds_out,  # int64 [B_ALL * T] SpecMetadata.seeds, one per logits row (HAS_RNG)
    offsets_out,  # int64 [B_ALL * T] SpecMetadata.offsets (HAS_RNG)
    rng_span,  # Philox offsets between a request's consecutive rows (_RNG_SLOT_SPAN)
    B,  # real requests, including any leading host rows
    B_ALL,  # B plus the CUDA graph padding rows after them
    host_rows,  # Leading requests with host tokens, including all B requests for FROM_HOST.
    hook_pos,  # GLUE: the pre-replay hooks' positions [>= B_ALL * T]
    rows,  # GLUE: int64 Engram history row of each token
    lookup,  # GLUE: int64 compressed-token lookup table
    history,  # GLUE: int32 [history rows, history_columns]
    history_columns,
    lookup_max,
    pad_id,
    dead,
    multipliers,  # GLUE: int64 [NUM_LAYERS, MAX_NGRAM]
    moduli,  # GLUE: int64 [NUM_LAYERS, MAX_NGRAM - 1, N_HEAD]
    hashes,  # GLUE: int64 [NUM_LAYERS, hash_rows, (MAX_NGRAM - 1) * N_HEAD]
    hash_rows,
    num_seeds,  # GLUE and FROM_HOST: history seed cells
    T: tl.constexpr,
    D: tl.constexpr,
    HAS_MROPE: tl.constexpr,
    HAS_KV: tl.constexpr,
    HAS_PROMPT: tl.constexpr,
    HAS_STATIC: tl.constexpr,
    HAS_RNG: tl.constexpr,
    GLUE: tl.constexpr,
    FROM_HOST: tl.constexpr,
    MIXED: tl.constexpr,
    BY_ROW: tl.constexpr,
    N_HEAD: tl.constexpr,
    MAX_NGRAM: tl.constexpr,
    NUM_LAYERS: tl.constexpr,
    BLOCK_HEAD: tl.constexpr,
    BLOCK: tl.constexpr,
    # Powers of two covering MAX_NGRAM, NUM_LAYERS and NUM_LAYERS * (MAX_NGRAM - 1) (GLUE).
    BLOCK_NGRAM: tl.constexpr,
    BLOCK_LAYERS: tl.constexpr,
    BLOCK_ORDERS: tl.constexpr,
):
    i = tl.arange(0, BLOCK)
    # token rows: request r = i // T, position j = i % T; padding rows read token 0 and no offsets
    tok = i < B_ALL * T
    real = i < B * T
    r = i // T
    j = i % T
    # request rows; draft rows: request i // D, draft i % D
    req = i < B_ALL
    req_real = i < B
    drf = i < B * D
    # Loads precede the stores they might alias, except an admission's history reads after its seeds.
    slot = tl.load(slab + r, mask=real, other=0)
    pos = tl.load(slab + B + i, mask=tok, other=0)
    host_tokens = slab + B + B_ALL * T
    if HAS_KV:
        kv_lens = tl.load(slab + B + B_ALL * T + i, mask=req, other=0)
        host_tokens += B_ALL
    if HAS_PROMPT:
        prompt_lens = tl.load(host_tokens + host_rows * T + i, mask=req, other=0)
    if FROM_HOST:
        ids = tl.load(host_tokens + i, mask=real, other=0)
        # No previous step: zero offsets, and the previous-step indices stay unread.
        lens = tl.zeros([BLOCK], dtype=tl.int32)
        dval = tl.load(host_tokens + (i // D) * T + 1 + i % D, mask=drf, other=0)
    else:
        if MIXED:
            # The full pass packs previous indices densely, but offsets use batch order.
            real = real & (r >= host_rows)
            req_real = req_real & (i >= host_rows)
        slot_r = tl.load(slab + i, mask=req_real, other=0)
        # Where each row reads the previous step: its request's output row, or its slot.
        if BY_ROW:
            src = r
            src_r = i
            src_d = i // D
        else:
            src = slot
            src_r = slot_r
            src_d = tl.load(slab + i // D, mask=drf, other=0)
        ids = tl.load(
            next_new_tokens + j * nnt_tok_stride + src * nnt_slot_stride, mask=real, other=0
        )
        lens = tl.load(new_lens + src, mask=real, other=0)
        lens_r = tl.load(new_lens + src_r, mask=req_real, other=T)
        device_draft = drf
        if MIXED:
            device_draft = drf & (i >= host_rows * D)
        dval = tl.load(
            next_drafts + src_d * nd_slot_stride + (i % D) * nd_col_stride,
            mask=device_draft,
            other=0,
        )
        if MIXED:
            first = i < host_rows * T
            ids = tl.where(first, tl.load(host_tokens + i, mask=first, other=0), ids)
            first_draft = i < host_rows * D
            drafts = tl.load(host_tokens + (i // D) * T + 1 + i % D, mask=first_draft, other=0)
            dval = tl.where(first_draft, drafts, dval)
    if HAS_RNG:
        req_seed = tl.load(rng_slab + i, mask=req, other=0)
        req_offset = tl.load(rng_slab + B_ALL + i, mask=req, other=0)
        row_seed = tl.load(rng_slab + r, mask=tok, other=0)
        row_offset = tl.load(rng_slab + B_ALL + r, mask=tok, other=0)
    if GLUE:
        # The hook positions, then the Engram refresh as EngramDecodeRefreshKernel computes it
        # (static ids and hook positions as the token inputs; no padding rows, B == B_ALL).
        ks = tl.arange(0, BLOCK_NGRAM)
        hooked = pos + lens.to(tl.int32)
        position = hooked.to(tl.int64)
        if FROM_HOST:
            # Joining requests: each token's history row (kept as the batch's row map) and the
            # history seeds (row, position, raw id, text flag).
            joined = host_tokens + B * T
            if HAS_PROMPT:
                joined += B_ALL
            row = tl.load(joined + r, mask=real, other=0).to(tl.int64)
            seeds = joined + B
            seeded = i < num_seeds
            seed_row = tl.load(seeds + i, mask=seeded, other=0).to(tl.int64)
            seed_position = tl.load(seeds + num_seeds + i, mask=seeded, other=0).to(tl.int64)
            seed_raw = tl.load(seeds + 2 * num_seeds + i, mask=seeded, other=0).to(tl.int64)
            seed_text = tl.load(seeds + 3 * num_seeds + i, mask=seeded, other=0)
            seed_lookup = tl.load(lookup + seed_raw, mask=seeded, other=0)
        else:
            row = tl.load(rows + i, mask=real, other=0)
        cells = history + row * history_columns
        raw = tl.minimum(tl.maximum(ids.to(tl.int32).to(tl.int64), 0), lookup_max)
        compressed = tl.load(lookup + raw, mask=real, other=0)
        # Each token's n-gram cells: offset k is token j - k of this step (j >= k), else an earlier step's cell.
        back = j[:, None] - ks[None, :]
        in_window = real[:, None] & (ks[None, :] < MAX_NGRAM)
        here = in_window & (back >= 0)
        if FROM_HOST:
            window_ids = tl.load(host_tokens + i[:, None] - ks[None, :], mask=here, other=0)
        else:
            window_ids = tl.load(
                next_new_tokens + back * nnt_tok_stride + src[:, None] * nnt_slot_stride,
                mask=here,
                other=0,
            )
        window_raw = tl.minimum(tl.maximum(window_ids.to(tl.int32).to(tl.int64), 0), lookup_max)
        window_compressed = tl.load(lookup + window_raw, mask=here, other=0)
        cell = position[:, None] - ks[None, :]
        in_range = (cell >= 0) & (cell < history_columns)
        earlier = in_window & (back < 0) & in_range
        if not FROM_HOST:
            window_history = tl.load(
                cells[:, None] + tl.maximum(cell, 0), mask=earlier, other=dead
            ).to(tl.int64)
    tl.store(input_ids + i, ids, mask=tok)
    tl.store(positions + i, pos, mask=tok)
    if HAS_STATIC:
        tl.store(static_ids + i, ids, mask=tok)
        tl.store(static_pos + i, pos, mask=tok)
        if HAS_MROPE:
            tl.store(static_pos + static_pos_axis_stride + i, pos, mask=tok)
            tl.store(static_pos + 2 * static_pos_axis_stride + i, pos, mask=tok)
    if HAS_MROPE:
        tl.store(mrope_positions + i, pos, mask=tok)
        tl.store(mrope_positions + mrope_axis_stride + i, pos, mask=tok)
        tl.store(mrope_positions + 2 * mrope_axis_stride + i, pos, mask=tok)
    tl.store(gather_ids + i, i, mask=tok)
    if not FROM_HOST:
        tl.store(prev_pos_idx + (i - host_rows * T), slot, mask=real)
    tl.store(prev_pos_offsets + i, lens, mask=tok)
    if FROM_HOST:
        tl.store(prev_kv_offsets + i, lens, mask=req)
    else:
        tl.store(prev_batch_idx + (i - host_rows), slot_r, mask=req_real)
        tl.store(prev_kv_offsets + i, lens_r - T, mask=req)
    if HAS_KV:
        tl.store(kv_lens_out + i, kv_lens, mask=req)
    if HAS_PROMPT:
        tl.store(prompt_lens_out + i, prompt_lens, mask=req)
    if HAS_RNG:
        tl.store(req_seeds_out + i, req_seed, mask=req)
        tl.store(req_offsets_out + i, req_offset, mask=req)
        tl.store(seeds_out + i, row_seed, mask=tok)
        tl.store(offsets_out + i, row_offset + j.to(tl.int64) * rng_span, mask=tok)
    tl.store(draft_tokens + i, dval, mask=drf)
    if GLUE:
        tl.store(hook_pos + i, hooked, mask=tok)
        if FROM_HOST:
            tl.store(rows + i, row, mask=real)
            seed_value = tl.where(seed_text != 0, seed_lookup, dead)
            tl.store(
                history + seed_row * history_columns + seed_position,
                seed_value.to(tl.int32),
                mask=seeded,
            )
            # The earlier cells include the seeds stored above.
            tl.debug_barrier()
            window_history = tl.load(
                cells[:, None] + tl.maximum(cell, 0), mask=earlier, other=dead
            ).to(tl.int64)
        # This step's cells as the history holds them (int32); dead out of range.
        window = tl.where(
            here,
            tl.where(in_range, window_compressed.to(tl.int32).to(tl.int64), dead),
            window_history,
        )
        scatter_and_hash_decode_rows(
            cells,
            history_columns,
            position,
            compressed,
            window,
            multipliers,
            moduli,
            hashes,
            hash_rows,
            i,
            real,
            pad_id,
            dead,
            N_HEAD,
            MAX_NGRAM,
            NUM_LAYERS,
            BLOCK_HEAD,
            BLOCK_NGRAM,
            BLOCK_LAYERS,
            BLOCK_ORDERS,
        )


@_stage_jit(
    do_not_specialize=_DECODE_STAGE_INT_ARGS,
    do_not_specialize_on_alignment=_DECODE_STAGE_PTR_ARGS,
)
def _steady_decode_stage_kernel(
    slab,
    next_new_tokens,
    nnt_tok_stride,
    nnt_slot_stride,
    next_drafts,
    nd_slot_stride,
    nd_col_stride,
    new_lens,
    input_ids,
    draft_tokens,
    prev_batch_idx,
    prev_pos_idx,
    prev_pos_offsets,
    prev_kv_offsets,
    positions,
    mrope_positions,
    mrope_axis_stride,
    gather_ids,
    kv_lens_out,
    prompt_lens_out,
    static_ids,
    static_pos,
    static_pos_axis_stride,
    rng_slab,
    req_seeds_out,
    req_offsets_out,
    seeds_out,
    offsets_out,
    rng_span,
    B,
    B_ALL,
    host_rows,
    hook_pos,
    rows,
    lookup,
    history,
    history_columns,
    lookup_max,
    pad_id,
    dead,
    multipliers,
    moduli,
    hashes,
    hash_rows,
    num_seeds,
    T: tl.constexpr,
    D: tl.constexpr,
    HAS_MROPE: tl.constexpr,
    HAS_KV: tl.constexpr,
    HAS_PROMPT: tl.constexpr,
    HAS_STATIC: tl.constexpr,
    HAS_RNG: tl.constexpr,
    GLUE: tl.constexpr,
    FROM_HOST: tl.constexpr,
    MIXED: tl.constexpr,
    BY_ROW: tl.constexpr,
    N_HEAD: tl.constexpr,
    MAX_NGRAM: tl.constexpr,
    NUM_LAYERS: tl.constexpr,
    BLOCK_HEAD: tl.constexpr,
    BLOCK: tl.constexpr,
    BLOCK_NGRAM: tl.constexpr,
    BLOCK_LAYERS: tl.constexpr,
    BLOCK_ORDERS: tl.constexpr,
):
    """The staging body with its arguments passed to the launch."""
    _steady_decode_stage_body(
        slab,
        next_new_tokens,
        nnt_tok_stride,
        nnt_slot_stride,
        next_drafts,
        nd_slot_stride,
        nd_col_stride,
        new_lens,
        input_ids,
        draft_tokens,
        prev_batch_idx,
        prev_pos_idx,
        prev_pos_offsets,
        prev_kv_offsets,
        positions,
        mrope_positions,
        mrope_axis_stride,
        gather_ids,
        kv_lens_out,
        prompt_lens_out,
        static_ids,
        static_pos,
        static_pos_axis_stride,
        rng_slab,
        req_seeds_out,
        req_offsets_out,
        seeds_out,
        offsets_out,
        rng_span,
        B,
        B_ALL,
        host_rows,
        hook_pos,
        rows,
        lookup,
        history,
        history_columns,
        lookup_max,
        pad_id,
        dead,
        multipliers,
        moduli,
        hashes,
        hash_rows,
        num_seeds,
        T,
        D,
        HAS_MROPE,
        HAS_KV,
        HAS_PROMPT,
        HAS_STATIC,
        HAS_RNG,
        GLUE,
        FROM_HOST,
        MIXED,
        BY_ROW,
        N_HEAD,
        MAX_NGRAM,
        NUM_LAYERS,
        BLOCK_HEAD,
        BLOCK,
        BLOCK_NGRAM,
        BLOCK_LAYERS,
        BLOCK_ORDERS,
    )


@triton.jit
def _steady_decode_stage_packed_kernel(
    slab,  # int32: the int64 header words (_DECODE_WORDS), then the slab of _steady_decode_stage_kernel
    T: tl.constexpr,
    D: tl.constexpr,
    HAS_MROPE: tl.constexpr,
    HAS_KV: tl.constexpr,
    HAS_PROMPT: tl.constexpr,
    HAS_STATIC: tl.constexpr,
    HAS_RNG: tl.constexpr,
    GLUE: tl.constexpr,
    FROM_HOST: tl.constexpr,
    MIXED: tl.constexpr,
    BY_ROW: tl.constexpr,
    N_HEAD: tl.constexpr,
    MAX_NGRAM: tl.constexpr,
    NUM_LAYERS: tl.constexpr,
    BLOCK_HEAD: tl.constexpr,
    BLOCK: tl.constexpr,
    BLOCK_NGRAM: tl.constexpr,
    BLOCK_LAYERS: tl.constexpr,
    BLOCK_ORDERS: tl.constexpr,
):
    """The staging body with every argument after the slab read from the header words."""
    header = slab.to(tl.pointer_type(tl.int64))
    _steady_decode_stage_body(
        slab + _DECODE_HEADER_INT32,
        tl.load(header + 0).to(tl.pointer_type(tl.int32)),  # next_new_tokens
        tl.load(header + 1).to(tl.int32),  # nnt_tok_stride
        tl.load(header + 2).to(tl.int32),  # nnt_slot_stride
        tl.load(header + 3).to(tl.pointer_type(tl.int32)),  # next_drafts
        tl.load(header + 4).to(tl.int32),  # nd_slot_stride
        tl.load(header + 5).to(tl.int32),  # nd_col_stride
        tl.load(header + 6).to(tl.pointer_type(tl.int32)),  # new_lens
        tl.load(header + 7).to(tl.pointer_type(tl.int32)),  # input_ids
        tl.load(header + 8).to(tl.pointer_type(tl.int32)),  # draft_tokens
        tl.load(header + 9).to(tl.pointer_type(tl.int32)),  # prev_batch_idx
        tl.load(header + 10).to(tl.pointer_type(tl.int32)),  # prev_pos_idx
        tl.load(header + 11).to(tl.pointer_type(tl.int32)),  # prev_pos_offsets
        tl.load(header + 12).to(tl.pointer_type(tl.int32)),  # prev_kv_offsets
        tl.load(header + 13).to(tl.pointer_type(tl.int32)),  # positions
        tl.load(header + 14).to(tl.pointer_type(tl.int32)),  # mrope_positions
        tl.load(header + 15).to(tl.int32),  # mrope_axis_stride
        tl.load(header + 16).to(tl.pointer_type(tl.int32)),  # gather_ids
        tl.load(header + 17).to(tl.pointer_type(tl.int32)),  # kv_lens_out
        tl.load(header + 18).to(tl.pointer_type(tl.int32)),  # prompt_lens_out
        tl.load(header + 19).to(tl.pointer_type(tl.int32)),  # static_ids
        tl.load(header + 20).to(tl.pointer_type(tl.int32)),  # static_pos
        tl.load(header + 21).to(tl.int32),  # static_pos_axis_stride
        tl.load(header + 22).to(tl.pointer_type(tl.int64)),  # rng_slab
        tl.load(header + 23).to(tl.pointer_type(tl.int64)),  # req_seeds_out
        tl.load(header + 24).to(tl.pointer_type(tl.int64)),  # req_offsets_out
        tl.load(header + 25).to(tl.pointer_type(tl.int64)),  # seeds_out
        tl.load(header + 26).to(tl.pointer_type(tl.int64)),  # offsets_out
        tl.load(header + 27).to(tl.int32),  # rng_span
        tl.load(header + 28).to(tl.int32),  # B
        tl.load(header + 29).to(tl.int32),  # B_ALL
        tl.load(header + 30).to(tl.int32),  # host_rows
        tl.load(header + 31).to(tl.pointer_type(tl.int32)),  # hook_pos
        tl.load(header + 32).to(tl.pointer_type(tl.int64)),  # rows
        tl.load(header + 33).to(tl.pointer_type(tl.int64)),  # lookup
        tl.load(header + 34).to(tl.pointer_type(tl.int32)),  # history
        tl.load(header + 35).to(tl.int32),  # history_columns
        tl.load(header + 36).to(tl.int32),  # lookup_max
        tl.load(header + 37).to(tl.int32),  # pad_id
        tl.load(header + 38).to(tl.int32),  # dead
        tl.load(header + 39).to(tl.pointer_type(tl.int64)),  # multipliers
        tl.load(header + 40).to(tl.pointer_type(tl.int64)),  # moduli
        tl.load(header + 41).to(tl.pointer_type(tl.int64)),  # hashes
        tl.load(header + 42).to(tl.int32),  # hash_rows
        tl.load(header + 43).to(tl.int32),  # num_seeds
        T,
        D,
        HAS_MROPE,
        HAS_KV,
        HAS_PROMPT,
        HAS_STATIC,
        HAS_RNG,
        GLUE,
        FROM_HOST,
        MIXED,
        BY_ROW,
        N_HEAD,
        MAX_NGRAM,
        NUM_LAYERS,
        BLOCK_HEAD,
        BLOCK,
        BLOCK_NGRAM,
        BLOCK_LAYERS,
        BLOCK_ORDERS,
    )


def stage_steady_inputs(
    slab: torch.Tensor,
    b: int,
    t: int,
    new_tensors_device: Any,
    *,
    input_ids: torch.Tensor,
    draft_tokens: torch.Tensor,
    prev_batch_idx: torch.Tensor,
    prev_pos_idx: torch.Tensor,
    prev_pos_offsets: torch.Tensor,
    prev_kv_offsets: torch.Tensor,
    positions: torch.Tensor,
    mrope_positions: torch.Tensor | None,
    gather_ids: torch.Tensor,
    kv_lens_cuda: torch.Tensor | None = None,
    static_input_ids: torch.Tensor | None = None,
    static_position_ids: torch.Tensor | None = None,
    block: int | None = None,
    rng_slab: torch.Tensor | None = None,
    rng_buffers: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    rng_span: int = 0,
    loads_first: bool = False,
    num_rows: int | None = None,
    hook_positions: torch.Tensor | None = None,
    engram: "DecodeRefreshPlan | None" = None,
    graph_rows: torch.Tensor | None = None,
    from_host: bool = False,
    num_new: int | None = None,
    prompt_lens_cuda: torch.Tensor | None = None,
    num_seeds: int = 0,
    rows: "StepOutputRows | None" = None,
    packed: "tuple[DecodeStageHeader, np.ndarray, torch.Tensor] | None" = None,
) -> None:
    """One launch of the steady staging kernel.

    Args:
        slab: int32 [b + num_rows * t (+ num_rows with ``kv_lens_cuda``) (+ t per host request)
            (+ num_rows with ``prompt_lens_cuda``) (+ b + 4 * num_seeds with
            ``engram`` and ``from_host``)]: the sequence slots of the requests, the positions and
            the KV lengths of every row, each request's last token and drafts, the prompt lengths,
            and the joining requests' Engram history rows and seed cells; a device tensor or a
            pinned host tensor (read through its device mapping).
        b: Number of real requests, including the leading requests with host drafts.
        t: Tokens per request (draft length + 1).
        new_tensors_device: The previous step's device sampler tensors (``new_tokens``
            [>= t, num_slots, 1], ``next_draft_tokens`` [num_slots, >= t - 1],
            ``new_tokens_lens`` [num_slots]); not read with ``from_host``.
        input_ids, draft_tokens, prev_batch_idx, prev_pos_idx, prev_pos_offsets, prev_kv_offsets,
            positions, gather_ids: The decoder input buffers the full pass writes.
        mrope_positions: The [3, 1, N] mrope position buffer, or None without mrope.
        kv_lens_cuda: ``TrtllmAttentionMetadata.kv_lens_cuda`` when the slab carries the KV lengths.
        static_input_ids, static_position_ids: The CUDA graph's static inputs, when staged here.
        block: The BLOCK of the launch when it covers the batch (one variant for all batch sizes),
            else the batch's own power of two.
        rng_slab: int64 [2 * num_rows]: each request's Philox seed, then its offset-window base (a pinned
            host tensor read through its device mapping), or None to leave the Philox state alone.
        rng_buffers: ``SpecMetadata``'s (request_seeds, request_offsets, seeds, offsets), written
            when ``rng_slab`` is given.
        rng_span: Philox offsets between consecutive rows of a request (``_RNG_SLOT_SPAN``).
        loads_first: Launch the kernel of a model with ``steady_decode_prepare``, which issues every
            load before its stores. The arguments below need it.
        num_rows: ``b`` plus the CUDA graph padding rows after them (default ``b``), which take
            input token 0, their slab positions and KV lengths, and zero acceptance offsets.
        graph_rows: Stable one-dimensional Engram row map for this slab slot. Only the
            first ``b * t`` entries are valid and read by the captured launch.
        hook_positions, engram: The hooks' position buffer and a ``DecodeRefreshPlan``. With both
            (and the static inputs, ``num_rows == b``) the launch also writes the hooks' positions,
            static positions plus ``prev_pos_offsets``, and runs the plan on the static ids.
        from_host: The requests' first step: the tokens come from the slab, the previous-step
            offsets are zero and the previous-step indices are left as they are. With ``engram``
            the launch also writes the plan's row map and ``num_seeds`` history seed cells.
        num_new: Number of leading host requests on a dynamic step. None for other steps.
        prompt_lens_cuda: ``TrtllmAttentionMetadata.prompt_lens_cuda`` when
            the slab carries the prompt lengths.
        rows: The previous step's forward outputs for these requests in order, read instead of
            ``new_tensors_device`` (int32, at least ``t`` tokens and ``t - 1`` drafts per row).
        packed: With ``loads_first`` and a pinned ``slab``: the header writer, the int64 header words in
            front of ``slab`` and the pinned tensor holding both. The launch then passes only that tensor
            and the kernel reads every other argument from the header (same values, same body).
    """
    d = t - 1
    num_rows = b if num_rows is None else num_rows
    need = max(num_rows * t, b * d, num_rows, 1)
    if block is None or block < need:
        block = triton.next_power_of_2(need)
    has_mrope = mrope_positions is not None
    has_rng = rng_slab is not None
    if has_rng:
        req_seeds_out, req_offsets_out, seeds_out, offsets_out = rng_buffers
    else:
        # Untouched without HAS_RNG; one dtype for every launch keeps a single variant.
        rng_slab = req_seeds_out = req_offsets_out = seeds_out = offsets_out = gather_ids
    if not loads_first:
        assert num_rows == b and not from_host and engram is None and rows is None
        assert prompt_lens_cuda is None
        new_tokens = new_tensors_device.new_tokens
        next_drafts = new_tensors_device.next_draft_tokens
        _steady_stage_kernel[(1,)](
            slab,
            new_tokens,
            new_tokens.stride(0),
            new_tokens.stride(1),
            next_drafts,
            next_drafts.stride(0),
            new_tensors_device.new_tokens_lens,
            input_ids,
            draft_tokens,
            prev_batch_idx,
            prev_pos_idx,
            prev_pos_offsets,
            prev_kv_offsets,
            positions,
            mrope_positions if has_mrope else positions,
            mrope_positions.stride(0) if has_mrope else 0,
            gather_ids,
            kv_lens_cuda if kv_lens_cuda is not None else gather_ids,
            static_input_ids if static_input_ids is not None else gather_ids,
            static_position_ids if static_position_ids is not None else gather_ids,
            static_position_ids.stride(0) if (static_position_ids is not None and has_mrope) else 0,
            rng_slab,
            req_seeds_out,
            req_offsets_out,
            seeds_out,
            offsets_out,
            rng_span,
            b,
            T=t,
            D=d,
            HAS_MROPE=has_mrope,
            HAS_KV=kv_lens_cuda is not None,
            HAS_STATIC=static_input_ids is not None,
            HAS_RNG=has_rng,
            BLOCK=block,
        )
        return
    if from_host:
        # Stand-ins for the unread previous-step tensors: one kernel variant with or without them.
        previous = (slab, 0, 0, slab, 0, 0, slab)
    elif rows is not None:
        tokens, drafts = rows.next_new_tokens, rows.next_draft_tokens
        previous = (
            tokens,
            tokens.stride(1),
            tokens.stride(0),
            drafts,
            drafts.stride(0),
            drafts.stride(1),
            rows.new_tokens_lens,
        )
    else:
        new_tokens = new_tensors_device.new_tokens
        next_drafts = new_tensors_device.next_draft_tokens
        previous = (
            new_tokens,
            new_tokens.stride(0),
            new_tokens.stride(1),
            next_drafts,
            next_drafts.stride(0),
            next_drafts.stride(1),
            new_tensors_device.new_tokens_lens,
        )
    glue = engram is not None
    assert not num_seeds or from_host
    assert not num_new or (not from_host and not glue and rows is None and num_new < b)
    if glue:
        assert hook_positions is not None and num_rows == b and static_input_ids is not None
        history = engram.history
        glue_args = (
            hook_positions,
            engram.rows if graph_rows is None else graph_rows,
            engram.lookup,
            history,
            history.shape[1],
            engram.lookup.shape[0] - 1,
            engram.pad_id,
            engram.dead,
            engram.multipliers,
            engram.moduli,
            engram.hashes,
            engram.hashes.shape[1],
            num_seeds,
        )
        layers = engram.multipliers.shape[0]
        glue_constants = dict(
            N_HEAD=engram.n_head,
            MAX_NGRAM=engram.max_ngram,
            NUM_LAYERS=layers,
            BLOCK_HEAD=triton.next_power_of_2(engram.n_head),
            BLOCK_NGRAM=triton.next_power_of_2(engram.max_ngram),
            BLOCK_LAYERS=triton.next_power_of_2(layers),
            BLOCK_ORDERS=triton.next_power_of_2(layers * (engram.max_ngram - 1)),
        )
    else:
        glue_args = (gather_ids, gather_ids, gather_ids, gather_ids, 1, 0, 0, 0)
        glue_args += (gather_ids, gather_ids, gather_ids, 0, 0)
        glue_constants = dict(
            N_HEAD=1,
            MAX_NGRAM=2,
            NUM_LAYERS=1,
            BLOCK_HEAD=1,
            BLOCK_NGRAM=2,
            BLOCK_LAYERS=1,
            BLOCK_ORDERS=1,
        )
    args = (
        *previous,
        input_ids,
        draft_tokens,
        prev_batch_idx,
        prev_pos_idx,
        prev_pos_offsets,
        prev_kv_offsets,
        positions,
        mrope_positions if has_mrope else positions,
        mrope_positions.stride(0) if has_mrope else 0,
        gather_ids,
        kv_lens_cuda if kv_lens_cuda is not None else gather_ids,
        prompt_lens_cuda if prompt_lens_cuda is not None else gather_ids,
        static_input_ids if static_input_ids is not None else gather_ids,
        static_position_ids if static_position_ids is not None else gather_ids,
        static_position_ids.stride(0) if (static_position_ids is not None and has_mrope) else 0,
        rng_slab,
        req_seeds_out,
        req_offsets_out,
        seeds_out,
        offsets_out,
        rng_span,
        b,
        num_rows,
        b if from_host else (num_new or 0),
        *glue_args,
    )
    constants = dict(
        T=t,
        D=d,
        HAS_MROPE=has_mrope,
        HAS_KV=kv_lens_cuda is not None,
        HAS_PROMPT=prompt_lens_cuda is not None,
        HAS_STATIC=static_input_ids is not None,
        HAS_RNG=has_rng,
        GLUE=glue,
        FROM_HOST=from_host,
        MIXED=num_new is not None,
        BY_ROW=rows is not None,
        BLOCK=block,
        **glue_constants,
    )
    # Tiles of 32 rows or more run faster on eight warps.
    num_warps = 8 if block >= 32 else 4
    if packed is not None:
        writer, words, headed = packed
        if writer.write(words, args, (gather_ids, slab, positions)):
            _steady_decode_stage_packed_kernel[(1,)](headed, **constants, num_warps=num_warps)
            return
    _steady_decode_stage_kernel[(1,)](slab, *args, **constants, num_warps=num_warps)


@dataclass
class SteadyMtpRecord:
    """Prepared state keyed by the recorded or most recently admitted batch.

    Request IDs and lengths include padding rows. Slots describe real requests only.
    """

    request_ids: list[int]
    slots: list[int]
    prompt_lengths: list[int]
    sequence_lengths: list[int]
    tokens_per_step: int  # T = runtime draft length + 1
    runtime_draft_len: int
    num_extra_kv_tokens: int
    use_full_generation_page_table: bool
    attn_metadata: AttentionMetadata
    spec_metadata: "SpecMetadata"
    # Whether attn_metadata.prepare_steady_decode_step replaces its prepare() (and the slab carries the
    # KV lengths).
    attn_steady: bool
    # The CUDA graph's static input ids / positions the staging kernel writes, or None.
    static_ids: torch.Tensor | None
    static_pos: torch.Tensor | None
    # The CUDA graph padding rows after the requests (one dummy request, repeated), as recorded.
    padding_request: "LlmRequest | None" = None
    num_padding: int = 0
    padding_num_tokens: int = 0
    padding_positions: np.ndarray | None = None
    padding_num_cached: list[int] = field(default_factory=list)
    padding_kv_lens: np.ndarray | None = None
    # The requests' slots as a slab segment, and the KV length each adds to its cached tokens.
    slots_array: np.ndarray | None = None
    seq_lens_kv_array: np.ndarray | None = None
    # The preparer's _SteadyStepInputs of the recorded batch.
    step_inputs: "_SteadyStepInputs | None" = None
    # The first verification can use placeholders before the worker produces device drafts.
    has_placeholder_drafts: bool = False
    # The Engram refresh its steady steps do in the staging launch (None: unknown yet, False: none).
    glue_plan: "DecodeRefreshPlan | bool | None" = None


class DynamicBatch(NamedTuple):
    """Real rows exclude graph padding. The first num_new rows have no device drafts."""

    num_real: int
    num_new: int


class SteadyMtpPrepare:
    """Record, host slab ring and staging-kernel launch of the steady one-model MTP decode prepare.

    Owned by ``DecoderInputPreparer``, which decides when a full pass is recorded.

    Args:
        max_batch_size: The engine's maximum number of requests per step.
        max_num_tokens: The engine's maximum number of tokens per step.
        max_tokens_per_step: Tokens per request at the maximum draft length.
        use_mrope: Whether the model reads the [3, 1, N] mrope positions.
        has_static_inputs: Whether decode steps replay CUDA graphs (to compile the kernel variant
            that also writes their static inputs).
        stage_rng: Whether the staging kernel also writes the step's Philox state.
        graph_runner: The CUDA graph runner whose Engram hook the staging launch may take over
            (with ``steady_decode_prepare``).
        graph_tokens_per_step: Additional per-request token widths used by scheduled decode graphs.
        steady_decode_prepare: The model's ``steady_decode_prepare`` opt-in: the loads-first staging
            kernel, which can also read the previous step's output rows.
        slab_args: The model's ``steady_stage_slab_args`` opt-in: with ``steady_decode_prepare`` and a
            zero-copy slab, the loads-first kernel reads its arguments from words in front of the slab.
        numa_local_pinned_buffers: Prefer the GPU's NUMA node for the pinned input and RNG slabs.
        admit_onehot: The model's ``steady_onehot_admission`` opt-in: admit first steps whose drafts
            still need one-hot draft-probability rows.
    """

    # With stage_rng: Philox offsets between a request's consecutive rows, and the pinned ring of the step's Philox
    # state (fenced by the slab events); 0 / empty otherwise.
    rng_span: int = 0
    host_rng_slabs: tuple[torch.Tensor, ...] = ()
    host_rng_views: tuple[np.ndarray, ...] = ()

    def __init__(
        self,
        *,
        max_batch_size: int,
        max_num_tokens: int,
        max_tokens_per_step: int,
        use_mrope: bool,
        has_static_inputs: bool,
        stage_rng: bool = False,
        graph_runner: "CUDAGraphRunner | None" = None,
        steady_decode_prepare: bool = False,
        graph_tokens_per_step: tuple[int, ...] = (),
        slab_args: bool = False,
        numa_local_pinned_buffers: bool = False,
        admit_onehot: bool = False,
    ) -> None:
        self.record: SteadyMtpRecord | None = None
        self.use_mrope = use_mrope
        self.steady_decode_prepare = steady_decode_prepare
        self.admit_onehot = admit_onehot
        max_requests = max(1, int(max_batch_size))
        # One staging-kernel BLOCK for every batch size of this engine, and its variant compiled now.
        self.block: int | None = None
        self.glue_runner: "CUDAGraphRunner | None" = None
        self.glue_provider: "EngramHashProvider | None" = None
        if max_tokens_per_step >= 2:
            self.block = triton.next_power_of_2(max_requests * max_tokens_per_step)
            if (
                steady_decode_prepare
                and graph_runner is not None
                and has_static_inputs
                and not use_mrope
            ):
                hook = graph_runner.fusible_engram_hook
                if hook is not None:
                    from ..modules.engram.engram import DECODE_REFRESH_MAX_ROWS

                    # The block covers the engine's configured maximum batch and draft width.
                    if self.block <= DECODE_REFRESH_MAX_ROWS:
                        self.glue_runner, self.glue_provider = graph_runner, hook.provider
                    else:
                        logger.info(
                            "Engram refresh uses the replay hook: the engine's staging block %d "
                            "exceeds the fused refresh limit %d",
                            self.block,
                            DECODE_REFRESH_MAX_ROWS,
                        )
        # The joining requests' seed cells carry four words each.
        seed_words = 0
        if self.glue_provider is not None:
            seed_words = 4 * max_requests * (self.glue_provider.config.max_ngram_size - 1)
        self.slab_capacity = _staging_words(max_requests, int(max_num_tokens)) + seed_words
        # With pinned memory the kernel reads the host slab through its device mapping (no H2D copy); otherwise
        # the slab goes through a device copy.
        self.zero_copy = prefer_pinned()
        # Only retain raw graphs if this engine can run the fused Engram refresh.
        if self.glue_runner is not None and self.zero_copy and self.glue_runner.steady_program:
            self.glue_runner.keep_steady_graphs = torch.cuda.get_device_capability() == (10, 3)
        if numa_local_pinned_buffers:
            from .numa_pinned import numa_pinned_zeros

            host_zeros = partial(numa_pinned_zeros, enabled=True)
        else:
            host_zeros = torch.zeros
        # With slab_args a loads-first launch from a zero-copy slab reads its arguments from int64 words in front of
        # the slab.
        self.packed_args = steady_decode_prepare and slab_args and self.zero_copy
        header = DECODE_HEADER_INT32 if self.packed_args else 0
        self.host_headed_slabs = [
            host_zeros(header + self.slab_capacity, dtype=torch.int32, pin_memory=self.zero_copy)
            for _ in range(_RING)
        ]
        self.host_slabs = [slab[header:] for slab in self.host_headed_slabs]
        self.host_views = [slab.numpy() for slab in self.host_slabs]
        self.host_headers = [
            slab[:header].view(torch.int64).numpy() for slab in self.host_headed_slabs
        ]
        self.stage_header = DecodeStageHeader()
        self.slab_events: list[torch.cuda.Event | None] = [None] * _RING
        self.device_slab = (
            None
            if self.zero_copy
            else torch.zeros(self.slab_capacity, dtype=torch.int32, device="cuda")
        )
        self.ring_pos = 0
        self._graph_rows: list[torch.Tensor | None] = [None] * _RING
        self._row_sources: list[torch.Tensor | None] = [None] * _RING
        # With stage_rng the step's Philox state rides in a second pinned ring (int64, fenced by the same
        # events). Zero-copy only: the device-copy fallback has no mirror for this ring.
        if stage_rng and self.zero_copy and max_tokens_per_step >= 2:
            from ..speculative.interface import _RNG_SLOT_SPAN

            self.rng_span = int(_RNG_SLOT_SPAN)
            self.host_rng_slabs = tuple(
                host_zeros(2 * max_requests, dtype=torch.int64, pin_memory=self.zero_copy)
                for _ in range(_RING)
            )
            self.host_rng_views = tuple(slab.numpy() for slab in self.host_rng_slabs)
        if self.block is not None:
            self._warm_stage_kernel(max_tokens_per_step, has_static_inputs, graph_tokens_per_step)

    def _warm_stage_kernel(
        self, t: int, has_static_inputs: bool, graph_tokens_per_step: tuple[int, ...]
    ) -> None:
        """Compile the staging kernel variants the steady steps launch (same constexprs,
        unspecialized ints and alignments) with B = 0 launches, which read and write nothing."""
        if torch.cuda.is_current_stream_capturing():
            return
        dummy = torch.zeros(1, dtype=torch.int32, device="cuda")
        rng_variants = [{}]
        if self.rng_span:
            dummy64 = torch.zeros(1, dtype=torch.int64, device="cuda")
            rng_variants.append(
                dict(
                    rng_slab=dummy64,
                    rng_buffers=(dummy64, dummy64, dummy64, dummy64),
                    rng_span=self.rng_span,
                )
            )
        previous = types.SimpleNamespace(
            new_tokens=dummy.view(1, 1, 1),
            next_draft_tokens=dummy.view(1, 1),
            new_tokens_lens=dummy,
        )
        buffers = dict(
            input_ids=dummy,
            draft_tokens=dummy,
            prev_batch_idx=dummy,
            prev_pos_idx=dummy,
            prev_pos_offsets=dummy,
            prev_kv_offsets=dummy,
            positions=dummy,
            gather_ids=dummy,
            kv_lens_cuda=dummy,
            block=self.block,
        )
        static = dict(
            mrope_positions=dummy.view(1, 1, 1) if self.use_mrope else None,
            static_input_ids=dummy if has_static_inputs else None,
            static_position_ids=(
                (dummy.view(1, 1, 1) if self.use_mrope else dummy.view(1, 1))
                if has_static_inputs
                else None
            ),
        )
        if not self.steady_decode_prepare:
            for rng_kwargs in rng_variants:
                stage_steady_inputs(dummy, 0, t, previous, **buffers, **static, **rng_kwargs)
            return
        engram = None
        if self.glue_provider is not None:
            config = self.glue_provider.config
            dummy64 = torch.zeros((1, 1, 1), dtype=torch.long, device="cuda")
            layers = len(config.layer_ids)
            engram = types.SimpleNamespace(
                rows=dummy64.view(1),
                lookup=dummy64.view(1),
                history=dummy.view(1, 1),
                multipliers=torch.zeros(
                    (layers, config.max_ngram_size), dtype=torch.long, device="cuda"
                ),
                moduli=torch.ones(
                    (layers, config.max_ngram_size - 1, config.n_head_per_ngram),
                    dtype=torch.long,
                    device="cuda",
                ),
                hashes=dummy64,
                pad_id=0,
                dead=0,
                n_head=config.n_head_per_ngram,
                max_ngram=config.max_ngram_size,
            )
        rows = StepOutputRows(
            next_new_tokens=dummy.view(1, 1),
            new_tokens_lens=dummy,
            next_draft_tokens=dummy.view(1, 1),
            slots=(),
        )
        widths = sorted({t, *graph_tokens_per_step})
        if self.zero_copy and not self.use_mrope:
            # Mixed steps specialize on width and stage KV and prompt lengths together.
            # The host prefix length is a runtime argument, so zero rows suffice.
            for width in widths:
                for metadata in (dummy, None):
                    mixed = dict(buffers, kv_lens_cuda=metadata, prompt_lens_cuda=metadata)
                    for rng_kwargs in rng_variants:
                        for slab, packed in ((dummy, None), *self._warm_packed()):
                            stage_steady_inputs(
                                slab,
                                0,
                                width,
                                previous,
                                **mixed,
                                **static,
                                **rng_kwargs,
                                loads_first=True,
                                num_new=0,
                                packed=packed,
                            )
        for from_host, by_row in ((False, None), (False, rows), (True, None)):
            variant = dict(
                loads_first=True,
                from_host=from_host,
                prompt_lens_cuda=dummy if from_host else None,
                rows=by_row,
            )
            # The row-based Engram launch runs inside capture. Compile every
            # scheduled T/D specialization before the first replay at that width.
            capture_rows = (
                by_row is not None
                and self.glue_runner is not None
                and self.glue_runner.keep_steady_graphs
            )
            for rng_kwargs in rng_variants:
                # The argument kernel (any slab), then the packed one (the pinned slab) where steps take it.
                for slab, packed in ((dummy, None), *self._warm_packed()):
                    if engram is not None:
                        # A captured stage launches the argument kernel at every scheduled width.
                        for width in widths if capture_rows and packed is None else (t,):
                            stage_steady_inputs(
                                slab,
                                0,
                                width,
                                previous,
                                **buffers,
                                **variant,
                                mrope_positions=None,
                                static_input_ids=dummy,
                                static_position_ids=dummy.view(1, 1),
                                hook_positions=dummy,
                                engram=engram,
                                **rng_kwargs,
                                packed=packed,
                            )
                    stage_steady_inputs(
                        slab,
                        0,
                        t,
                        previous,
                        **buffers,
                        **static,
                        **variant,
                        **rng_kwargs,
                        packed=packed,
                    )

    def _warm_packed(self) -> tuple:
        """The packed launch's warm-up slab and header (ring slot 0, rewritten by its first step), if any."""
        if not self.packed_args:
            return ()
        return (
            (
                self.host_slabs[0],
                (DecodeStageHeader(), self.host_headers[0], self.host_headed_slabs[0]),
            ),
        )

    def rng_rows(self) -> int | None:
        """Logits rows per request when this stager writes the step's Philox state (``stage_rng``),
        else None. The caller hands it to ``SpecMetadata`` before populating the sampling parameters."""
        if not self.rng_span or self.record is None:
            return None
        return self.record.tokens_per_step

    def invalidate(self) -> None:
        """Discard the recorded layout before a full pass or a step without speculation."""
        self.record = None

    def record_batch(
        self,
        *,
        requests: list["LlmRequest"],
        prompt_lengths: list[int],
        sequence_lengths: list[int],
        tokens_per_step: int,
        runtime_draft_len: int,
        num_extra_kv_tokens: int,
        use_full_generation_page_table: bool,
        attn_metadata: AttentionMetadata,
        spec_metadata: "SpecMetadata",
        static_tensors: dict[str, torch.Tensor] | None,
        num_padding: int = 0,
        step_inputs: "_SteadyStepInputs | None" = None,
        has_placeholder_drafts: bool = False,
    ) -> None:
        """Record a full pass that prepared ``requests``, all verifying their previous device drafts
        (or all without a previous step on the device) but the last ``num_padding`` padding rows.

        The caller has checked the batch-level conditions (see ``DecoderInputPreparer._record_steady_mtp``).
        """
        b = len(requests)
        num_real = b - num_padding
        n_tokens = b * tokens_per_step
        if _staging_words(b, n_tokens) > self.slab_capacity:
            return
        attn_steady = (
            isinstance(attn_metadata, TrtllmAttentionMetadata)
            and attn_metadata.supports_steady_decode_step
            and attn_metadata.num_seqs == b
        )
        static_ids = static_pos = None
        static = static_tensors or {}
        if (
            "input_ids" in static
            and "position_ids" in static
            and static["input_ids"].shape[0] >= n_tokens
            and static["position_ids"].shape[-1] >= n_tokens
            and static["position_ids"].dim() == (3 if self.use_mrope else 2)
            and static["input_ids"].dtype == torch.int32
            and static["position_ids"].dtype == torch.int32
        ):
            static_ids, static_pos = static["input_ids"], static["position_ids"]
        if attn_steady:
            # The first steady step skips the block-offset copy this pass made when nothing changed.
            attn_metadata.key_prepared_block_offsets()
        seq_lens_kv = np.asarray(attn_metadata.seq_lens_kv[:b].tolist(), dtype=np.int64)
        slots = [request.py_seq_slot for request in requests[:num_real]]
        self.record = SteadyMtpRecord(
            request_ids=[request.py_request_id for request in requests],
            slots=slots,
            prompt_lengths=list(prompt_lengths),
            sequence_lengths=list(sequence_lengths),
            tokens_per_step=tokens_per_step,
            runtime_draft_len=runtime_draft_len,
            num_extra_kv_tokens=num_extra_kv_tokens,
            use_full_generation_page_table=use_full_generation_page_table,
            attn_metadata=attn_metadata,
            spec_metadata=spec_metadata,
            attn_steady=attn_steady,
            static_ids=static_ids,
            static_pos=static_pos,
            slots_array=np.asarray(slots, dtype=np.int32),
            seq_lens_kv_array=seq_lens_kv,
            step_inputs=step_inputs,
            has_placeholder_drafts=has_placeholder_drafts,
        )

        self._update_padding(requests, num_real)

    def _update_padding(self, requests: list["LlmRequest"], num_real: int) -> None:
        rec = self.record
        assert rec is not None and rec.seq_lens_kv_array is not None
        num_padding = len(requests) - num_real
        tokens_per_step = rec.tokens_per_step
        seq_lens_kv = rec.seq_lens_kv_array
        padding = requests[num_real] if num_padding else None
        padding_num_tokens = 0
        padding_positions = padding_kv_lens = None
        padding_num_cached = []
        if padding is not None:
            # A padding row has no previous step: positions from its last token, cache before it.
            padding_num_tokens = padding.max_beam_num_tokens
            past_seen = padding_num_tokens - 1
            padding_positions = np.tile(
                np.arange(past_seen, past_seen + tokens_per_step, dtype=np.int32), num_padding
            )
            cached = past_seen - padding.py_num_compressed_tokens
            padding_num_cached = [cached] * num_padding
            padding_kv_lens = cached + seq_lens_kv[num_real:]
        rec.padding_request = padding
        rec.num_padding = num_padding
        rec.padding_num_tokens = padding_num_tokens
        rec.padding_positions = padding_positions
        rec.padding_num_cached = padding_num_cached
        rec.padding_kv_lens = padding_kv_lens

    def _matching_record(
        self,
        requests: list["LlmRequest"],
        attn_metadata: AttentionMetadata,
        spec_metadata: "SpecMetadata | None",
        runtime_draft_len: int,
    ) -> SteadyMtpRecord | None:
        """Return the record only for the same unpadded token layout and graph metadata."""
        rec = self.record
        if (
            rec is None
            or attn_metadata is not rec.attn_metadata
            or spec_metadata is not rec.spec_metadata
            or not attn_metadata.is_cuda_graph
            or attn_metadata.padded_num_tokens is not None
            or runtime_draft_len != rec.runtime_draft_len
            or len(requests) != len(rec.request_ids)
        ):
            return None
        return rec

    @staticmethod
    def _first_step(request: "LlmRequest", draft_len: int) -> bool:
        """Check host tokens before admission or the leading rows of a mixed batch."""
        return (
            request.py_batch_idx is None
            and request.py_seq_slot is not None
            and not request.is_dummy
            and request.py_multimodal_data is None
            and get_draft_token_length(request) == draft_len
        )

    def matches(
        self,
        requests: list["LlmRequest"],
        attn_metadata: AttentionMetadata,
        spec_metadata: "SpecMetadata | None",
        new_tensors_device: "SampleStateTensors | None",
        runtime_draft_len: int,
    ) -> bool:
        """Whether the generation-only batch ``requests`` is the recorded one, one step later."""
        rec = self._matching_record(requests, attn_metadata, spec_metadata, runtime_draft_len)
        if (
            rec is None
            or not isinstance(new_tensors_device, SampleStateTensorsSpec)
            or new_tensors_device.next_draft_tokens is None
            or new_tensors_device.new_tokens_lens is None
            or requests[-1].py_request_id != rec.request_ids[-1]
            or not self._padding_matches(requests)
        ):
            return False
        # zip stops after the requests: rec.slots has no padding rows.
        return all(
            request.py_request_id == rid
            and request.py_seq_slot == slot
            and request.py_batch_idx == slot
            and self.request_qualifies(request)
            for request, rid, slot in zip(requests, rec.request_ids, rec.slots)
        )

    def admits(
        self,
        requests: list["LlmRequest"],
        attn_metadata: AttentionMetadata,
        spec_metadata: "SpecMetadata | None",
        runtime_draft_len: int,
    ) -> bool:
        """Whether the generation-only batch ``requests`` joins on the recorded metadata and padding rows:
        each request's first step on this worker (no batch index yet) with every draft slot filled."""
        rec = self._matching_record(requests, attn_metadata, spec_metadata, runtime_draft_len)
        if rec is None or not self._padding_matches(requests):
            return False
        num_drafts = rec.tokens_per_step - 1
        return all(
            self._first_step(request, num_drafts)
            and (self.admit_onehot or not request.py_needs_onehot_draft_probs)
            for request in requests[: len(rec.slots)]
        )

    def matches_dynamic(
        self,
        requests: list["LlmRequest"],
        attn_metadata: AttentionMetadata,
        spec_metadata: "SpecMetadata",
        new_tensors_device: "SampleStateTensors | None",
        runtime_draft_len: int,
    ) -> DynamicBatch | None:
        """Match a generation batch in the same graph bucket without changing request state."""
        rec = self._matching_record(requests, attn_metadata, spec_metadata, runtime_draft_len)
        if (
            rec is None
            or not self.steady_decode_prepare
            or not self.zero_copy
            or self.use_mrope
            or not isinstance(new_tensors_device, SampleStateTensorsSpec)
            or new_tensors_device.new_tokens is None
            or new_tensors_device.next_draft_tokens is None
            or new_tensors_device.new_tokens_lens is None
            or new_tensors_device.new_tokens.shape[0] < rec.tokens_per_step
            or new_tensors_device.next_draft_tokens.shape[1] < rec.tokens_per_step - 1
        ):
            return None
        num_real = len(requests)
        padding = requests[-1]
        if padding.is_cuda_graph_dummy:
            if (
                padding.is_attention_dp_dummy
                or get_draft_token_length(padding) != rec.tokens_per_step - 1
                or padding.py_needs_onehot_draft_probs
            ):
                return None
            while num_real and requests[num_real - 1] is padding:
                num_real -= 1
        num_new = self._num_leading_first_steps(requests, num_real, rec.tokens_per_step - 1)
        if num_new == num_real:
            return None
        num_slots = min(
            new_tensors_device.new_tokens.shape[1],
            new_tensors_device.next_draft_tokens.shape[0],
            new_tensors_device.new_tokens_lens.shape[0],
        )
        # The first-step slots also index one-hot probabilities and the next sampler stores.
        for request in requests[:num_new]:
            if not 0 <= request.py_seq_slot < num_slots:
                return None
        for request in requests[num_new:num_real]:
            slot = request.py_seq_slot
            if (
                slot is None
                or not 0 <= slot < num_slots
                or request.py_batch_idx != slot
                or not self.request_qualifies(request)
            ):
                return None
        return DynamicBatch(num_real, num_new)

    def _num_leading_first_steps(
        self, requests: list["LlmRequest"], num_real: int, draft_len: int
    ) -> int:
        """Count the leading first steps in PyExecutor order. The remaining rows must verify."""
        num_new = 0
        for request in requests:
            if num_new == num_real or not self._first_step(request, draft_len):
                break
            num_new += 1
        return num_new

    def update_dynamic(self, requests: list["LlmRequest"], batch: DynamicBatch) -> None:
        """Keep the graph layout and refresh its request-dependent fields."""
        rec = self.record
        assert rec is not None
        if batch.num_real != len(rec.slots) or not self._padding_matches(requests):
            self._update_padding(requests, batch.num_real)
        self.admit(requests, batch.num_real)

    def admit(self, requests: list["LlmRequest"], num_real: int | None = None) -> None:
        """Refresh IDs, slots and prompt lengths after a full admission or a dynamic batch change."""
        rec = self.record
        rec.request_ids = [request.py_request_id for request in requests]
        if num_real is None:
            num_real = len(rec.slots)
        rec.slots = [request.py_seq_slot for request in requests[:num_real]]
        if rec.slots_array is not None and len(rec.slots_array) == num_real:
            rec.slots_array[:] = rec.slots
        else:
            rec.slots_array = np.asarray(rec.slots, dtype=np.int32)
        rec.prompt_lengths = [request.py_prompt_len for request in requests]
        rec.glue_plan = None

    def _padding_matches(self, requests: list["LlmRequest"]) -> bool:
        """Whether the rows after the requests are the recorded CUDA graph padding rows."""
        rec = self.record
        if not rec.num_padding:
            return True
        padding = rec.padding_request
        return (
            padding.max_beam_num_tokens == rec.padding_num_tokens
            and rec.padding_num_tokens - 1 - padding.py_num_compressed_tokens
            == rec.padding_num_cached[0]
            and all(request is padding for request in requests[len(rec.slots) :])
        )

    @staticmethod
    def request_qualifies(request: "LlmRequest") -> bool:
        """Whether a request's step can be staged: a real, text-only request that needs no one-hot draft
        probabilities this step."""
        return (
            not request.is_dummy
            and request.py_multimodal_data is None
            and not request.py_needs_onehot_draft_probs
        )

    def _next_slab(self) -> int:
        k = self.ring_pos
        self.ring_pos = (k + 1) % _RING
        event = self.slab_events[k]
        if event is not None and not event.query():
            # The kernel launched from this slot _RING steps ago has not run yet; with the
            # overlap loop's per-step sync this does not happen, but never overwrite it early.
            event.synchronize()
        return k

    def _glue_plan(self, rec: SteadyMtpRecord, num_tokens: int) -> "DecodeRefreshPlan | None":
        """The Engram refresh the staging launch does in place of the replay's hook, or None."""
        provider = self.glue_provider
        plan = rec.glue_plan
        if plan is False or provider is None or not self._glue_applies(rec, num_tokens):
            return None
        if plan is not None and provider.decode_refresh_plan_current(plan):
            return plan
        plan = provider.decode_refresh_plan(
            rec.request_ids,
            rec.attn_metadata.seq_lens,
            num_tokens,
            getattr(rec.attn_metadata.kv_cache_manager, "max_seq_len", None),
        )
        # Looked up once per record: a batch the refresh did not record takes the hook every step.
        rec.glue_plan = plan if plan is not None else False
        return plan

    def _glue_applies(self, rec: SteadyMtpRecord, num_tokens: int) -> bool:
        """Whether the replay's only hook is the provider's refresh of the recorded batch."""
        assert self.glue_runner is not None
        hook = self.glue_runner.fusible_engram_hook
        return (
            rec.num_padding == 0
            and rec.static_ids is not None
            and hook is not None
            and hook.provider is self.glue_provider
            and rec.attn_metadata.num_tokens == num_tokens
        )

    def _admission_plan(
        self, rec: SteadyMtpRecord, num_tokens: int, free_words: int
    ) -> "tuple[DecodeRefreshPlan, list[int], tuple[list[int], list[int], list[int], list[bool]]] | None":
        """The Engram refresh of joining requests (with their history rows and seed cells) that the
        staging launch does in place of the replay's hook, or None."""
        if self.glue_provider is None or not self._glue_applies(rec, num_tokens):
            return None
        return self.glue_provider.admission_refresh_plan(
            rec.request_ids,
            rec.attn_metadata.seq_lens,
            num_tokens,
            getattr(rec.attn_metadata.kv_cache_manager, "max_seq_len", None),
            min(self.block, (free_words - len(rec.slots)) // 4),
        )

    @staticmethod
    def _pack_host_tokens(requests: list["LlmRequest"], tokens: np.ndarray) -> None:
        """Pack the last token and drafts of each joining request into the slab."""
        tokens[:, 0] = [request.get_last_tokens(0) for request in requests]
        tokens[:, 1:] = [request.py_draft_tokens for request in requests]

    def _bind_graph_rows(self, slot: int, rows: torch.Tensor) -> torch.Tensor | None:
        """Publish an immutable map only after its copy is ordered before replay."""
        site = _SteadyCopySite.ENGRAM_ROWS
        target = self._graph_rows[slot]
        if self._row_sources[slot] is rows:
            assert target is not None
            if device_copy.CHECK_MODE:
                device_copy.copy(site, target[: rows.numel()], rows, unchanged=True)
            return target
        # A packed copy can be discarded or still be pending at eager fallback.
        # Use the plan directly for this step and leave the old binding intact.
        if device_copy.merges_now(site):
            return None
        if target is None:
            assert self.block is not None
            target = self._graph_rows[slot] = rows.new_empty(self.block)
        self._row_sources[slot] = None
        device_copy.copy(site, target[: rows.numel()], rows)
        self._row_sources[slot] = rows
        return target

    def stage(
        self,
        requests: list["LlmRequest"],
        new_tensors_device: Any,
        buffers: Any,
        attn_metadata: AttentionMetadata,
        rng_state: tuple[list[int], list[int]] | None = None,
        rng_buffers: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
        from_host: bool = False,
        copy_host_positions: bool = False,
        dynamic: DynamicBatch | None = None,
    ) -> tuple[list[int], list[int], int, np.ndarray | None, bool | SteadyStage]:
        """Write this step's device inputs (one slab write, one kernel launch).

        Args:
            requests: The matched generation requests, padding rows included.
            new_tensors_device: The previous step's device sampler tensors.
            buffers: The preparer's DecoderInputBuffers.
            attn_metadata: The recorded attention metadata.
            rng_state: What ``SpecMetadata.populate_sampling_params_for_one_model`` returns (each request's Philox
                seed and offset-window base, in batch order), or None. Written only when this stager has the Philox
                ring.
            rng_buffers: ``SpecMetadata``'s (request_seeds, request_offsets, seeds, offsets).
            from_host: The requests joined this step (``admit``): their last token and drafts come
                from the host, and nothing past their last token is cached.
            dynamic: A changed batch with an optional prefix of new requests.
            copy_host_positions: Return a copy of the positions for host-side metadata.

        Returns:
            The per-row cached-token counts (``KVCacheParams.num_cached_tokens_per_seq``) and KV
            lengths (without the extra spec tokens), the number of tokens staged in the CUDA graph's
            static inputs (0: none), the host positions when requested, and whether the launch did
            the hooks' work. A SteadyStage queues that work with the decode graph.
        """
        stores_ready = getattr(new_tensors_device, "stores_ready", None)
        try:
            previous = None
            if self.steady_decode_prepare and not from_host and dynamic is None:
                previous = self._previous_rows(
                    new_tensors_device, self.record, self.record.tokens_per_step
                )
            if stores_ready is not None and previous is None and not from_host:
                # The staging kernel reads stores written on the sampler stream.
                current_cuda_stream().wait_event(stores_ready)
                stores_ready = None
            return self._stage_inputs(
                requests,
                new_tensors_device,
                buffers,
                attn_metadata,
                rng_state,
                rng_buffers,
                from_host,
                copy_host_positions,
                dynamic,
                previous,
            )
        finally:
            # Direct row and host reads may overlap scatter. Fence before returning
            # deferred work or letting recovery reuse the sampler outputs.
            if stores_ready is not None:
                current_cuda_stream().wait_event(stores_ready)

    def _stage_inputs(
        self,
        requests: list["LlmRequest"],
        new_tensors_device: Any,
        buffers: Any,
        attn_metadata: AttentionMetadata,
        rng_state: tuple[list[int], list[int]] | None,
        rng_buffers: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None,
        from_host: bool,
        copy_host_positions: bool,
        dynamic: DynamicBatch | None,
        previous: StepOutputRows | None,
    ) -> tuple[list[int], list[int], int, np.ndarray | None, bool | SteadyStage]:
        rec = self.record
        b = len(rec.slots)
        num_rows = len(requests)
        t = rec.tokens_per_step
        n = num_rows * t
        k = self._next_slab()
        view = self.host_views[k]
        past_seen = np.fromiter(
            (request.max_beam_num_tokens for request in requests[:b]), dtype=np.int64, count=b
        )
        past_seen -= 1
        compressed = np.fromiter(
            (request.py_num_compressed_tokens for request in requests[:b]), dtype=np.int64, count=b
        )
        view[:b] = rec.slots_array
        positions = view[b : b + n]
        np.add(
            past_seen[:, None],
            np.arange(t, dtype=np.int64),
            out=positions[: b * t].reshape(b, t),
            casting="unsafe",
        )
        # A verifying request's KV length assumes all its drafts accepted; the kernel corrects it.
        num_new = dynamic.num_new if dynamic is not None else 0
        host_rows = b if from_host else num_new
        num_cached_real = past_seen - compressed
        num_cached_real[host_rows:] += t
        kv_lens_real = num_cached_real + rec.seq_lens_kv_array[:b]
        if rec.num_padding:
            positions[b * t :] = rec.padding_positions
        used = b + n
        if rec.attn_steady:
            view[used : used + b] = kv_lens_real
            if rec.num_padding:
                view[used + b : used + num_rows] = rec.padding_kv_lens
            used += num_rows
        prompt_staged = (from_host or dynamic is not None) and rec.attn_steady
        plan, num_seeds = None, 0
        if host_rows:
            tokens = view[used : used + host_rows * t].reshape(host_rows, t)
            self._pack_host_tokens(requests[:host_rows], tokens)
            used += host_rows * t
        if prompt_staged:
            view[used : used + num_rows] = rec.prompt_lengths
            used += num_rows
        if from_host:
            admission = self._admission_plan(rec, n, self.slab_capacity - used)
            if admission is not None:
                plan, rows, cells = admission
                num_seeds = len(cells[0])
                view[used : used + b] = rows
                used += b
                for values in cells:
                    view[used : used + num_seeds] = values
                    used += num_seeds
        elif dynamic is None:
            plan = self._glue_plan(rec, n)
        assert used <= self.slab_capacity
        host_positions = positions.copy() if copy_host_positions else None
        if self.zero_copy:
            slab = self.host_slabs[k]
        else:
            self.device_slab[:used].copy_(self.host_slabs[k][:used], non_blocking=True)
            slab = self.device_slab
        rng_kwargs = {}
        if rng_state is not None and self.rng_span:
            seeds, offsets = rng_state
            assert len(seeds) == num_rows and len(offsets) == num_rows and rng_buffers is not None
            rng_view = self.host_rng_views[k]
            rng_view[:num_rows] = seeds
            rng_view[num_rows : 2 * num_rows] = offsets
            rng_kwargs = dict(
                rng_slab=self.host_rng_slabs[k], rng_buffers=rng_buffers, rng_span=self.rng_span
            )

        rows = previous
        event = self.slab_events[k]
        if event is None:
            event = self.slab_events[k] = host_completion_event("fence")
        stage = None
        kwargs = dict(
            input_ids=buffers.input_ids_cuda,
            draft_tokens=buffers.draft_tokens_cuda,
            prev_batch_idx=buffers.previous_batch_indices_cuda,
            prev_pos_idx=buffers.previous_pos_indices_cuda,
            prev_pos_offsets=buffers.previous_pos_id_offsets_cuda,
            prev_kv_offsets=buffers.previous_kv_lens_offsets_cuda,
            positions=buffers.position_ids_cuda,
            mrope_positions=buffers.mrope_position_ids_cuda if self.use_mrope else None,
            gather_ids=buffers.gather_ids_cuda,
            kv_lens_cuda=attn_metadata.kv_lens_cuda if rec.attn_steady else None,
            static_input_ids=rec.static_ids,
            static_position_ids=rec.static_pos,
            block=self.block,
            **rng_kwargs,
            loads_first=self.steady_decode_prepare,
            num_rows=num_rows,
            hook_positions=None if plan is None else self.glue_runner.pre_replay_hook_positions(n),
            engram=plan,
            from_host=from_host,
            prompt_lens_cuda=attn_metadata.prompt_lens_cuda if prompt_staged else None,
            num_new=num_new if dynamic is not None else None,
            num_seeds=num_seeds,
            rows=rows,
            packed=(
                (self.stage_header, self.host_headers[k], self.host_headed_slabs[k])
                if self.packed_args
                else None
            ),
        )
        graph_rows = None
        if (
            rows is not None
            and plan is not None
            and self.zero_copy
            and self.glue_runner is not None
            and rec.attn_steady
            and id(attn_metadata) in self.glue_runner.steady_graphs.captures
            and getattr(attn_metadata, "_csa2_defer_decode_outputs", False)
        ):
            graph_rows = self._bind_graph_rows(k, plan.rows)
        if graph_rows is not None:
            kwargs["graph_rows"] = graph_rows
            # A cached stage graph replays without rewriting a packed header: it takes the argument kernel.
            kwargs["packed"] = None
            launch = partial(stage_steady_inputs, slab, b, t, new_tensors_device, **kwargs)
            # Only the captured preprocessing may consume the staged KV lengths.
            # All outputs have fixed layouts. The previous sampler rows can be strided views.
            signature = (
                b,
                t,
                num_rows,
                self.block,
                slab.data_ptr(),
                rows.next_new_tokens.data_ptr(),
                rows.next_new_tokens.stride(),
                rows.next_draft_tokens.data_ptr(),
                rows.next_draft_tokens.stride(),
                rows.new_tokens_lens.data_ptr(),
                plan.lookup.data_ptr(),
                plan.lookup.shape[0],
                plan.hashes.data_ptr(),
                plan.hashes.shape[1],
                plan.moduli.data_ptr(),
                plan.multipliers.data_ptr(),
                plan.multipliers.shape[0],
                plan.pad_id,
                plan.dead,
                plan.n_head,
                plan.max_ngram,
                tuple(v.data_ptr() for v in kwargs.values() if isinstance(v, torch.Tensor)),
                tuple(x.data_ptr() for x in rng_buffers) if rng_kwargs else (),
                self.rng_span,
            )
            stage = SteadyStage(
                signature, launch, event, (plan.history.data_ptr(), plan.history.shape[1])
            )
        else:
            stage_steady_inputs(slab, b, t, new_tensors_device, **kwargs)
            event.record(current_cuda_stream())
        if plan is not None:
            self.glue_provider.adopt_decode_refresh(plan)
            rec.glue_plan = plan
        num_cached = num_cached_real.tolist()
        kv_lens = kv_lens_real.tolist()
        if rec.num_padding:
            num_cached += rec.padding_num_cached
            kv_lens += rec.padding_kv_lens.tolist()
        staged = n if rec.static_ids is not None else 0
        return num_cached, kv_lens, staged, host_positions, stage or plan is not None

    @staticmethod
    def _previous_rows(
        new_tensors_device: Any, rec: SteadyMtpRecord, t: int
    ) -> "StepOutputRows | None":
        """The previous step's output rows when they are this batch's requests in order and wide
        enough for the kernel (the stores hold the same values then), else None."""
        rows = getattr(new_tensors_device, "rows", None)
        b = len(rec.slots)
        if (
            rows is None
            or rows.slots[:b] != tuple(rec.slots)
            or rows.next_new_tokens.shape[1] < t
            or rows.next_draft_tokens.shape[1] < t - 1
        ):
            return None
        return rows

    def prepare_attention(
        self, attn_metadata: AttentionMetadata, kv_lens: list[int], batch_changed: bool = False
    ) -> None:
        """Refresh prompt lengths when the batch changes, including when requests leave."""
        if self.record.attn_steady:
            attn_metadata.prepare_steady_decode_step(
                kv_lens, self.record.prompt_lengths if batch_changed else None
            )
        else:
            attn_metadata.prepare()
