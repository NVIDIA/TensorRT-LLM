# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Rejection-sampling guard against degenerate target rows (a safety net; default ON).

Why: flashinfer's ``chain_speculative_sampling`` (0.6.18: ``ChainSpeculativeSampling`` in
``include/flashinfer/sampling.cuh``) draws the first rejected position from ``relu(target - draft)``. When that
residual has no mass, no index is selected and the kernel falls back to ``temp_storage.last_valid_id``, which that
kernel (unlike every other sampling kernel in the header, which sets it to -1) never initializes: it emits whatever
int32 the shared memory holds. A target row with a non-finite value always gets there (``u * p < NaN`` is false, so
the draft is rejected, and ``max(NaN - p, 0) = 0``), and so does an all-zero row. The emitted id is then:

* negative: the detokenizer raises (tokenizers' ``StreamInput must be either an integer or a list of integers``) and
  the request fails;
* positive and out of vocabulary: silently dropped by the detokenizer (counted as an output token);
* in vocabulary: a silent wrong token.

What the guard does around ``rejection_sampling_one_model``
(``SpecWorkerBase._sample_and_accept_draft_tokens_rejection``):

* ``sanitize_target_probs`` (before): one read of each (request, verified position) row of ``target_probs``. A row
  holding a non-finite value, or with no positive mass, is overwritten by a point mass on that position's draft token
  (the bonus row: on the last draft token), so the kernel never reaches its uninitialized fallback. Any other row is
  not written: for finite target rows the sampler's inputs, outputs and acceptance length are bitwise unchanged.
* ``guard_emitted_ids`` (after): an emitted id outside ``[0, vocab)`` is replaced by the draft token of its position.
  flashinfer emits such ids only from the uninitialized fallback, so this never changes a well-defined output.
* Counters on the device (no host sync, CUDA-graph safe), mirrored to pinned host memory on every call and logged
  every ``TRTLLM_RS_NAN_AUDIT`` seconds (default 60; 0 = no periodic line) when they change: sanitized target rows,
  request-steps and DISTINCT REQUESTS with any sanitized row (a per-slot latch, re-armed on the host when a new request
  takes the slot), out-of-range ids replaced, and the rows of padding / attention-DP dummy requests (not real
  requests). When a request that was hit leaves its slot, its request id is logged (rate-limited).

A sanitized row is the symptom of a corrupted target forward for that request (NaN attention or hidden states): the
guard keeps the server up and every id in range; it does not make that request's tokens right. The request counter
bounds that accuracy impact.

``TRTLLM_RS_NAN_GUARD=0`` turns all of it off (the built-in path, byte for byte).
"""

from __future__ import annotations

import os
import threading
import time
from typing import List, Optional, Sequence, Tuple

import torch
import triton
import triton.language as tl

from tensorrt_llm.logger import logger

from ..._utils import prefer_pinned

#: ``TRTLLM_RS_NAN_GUARD`` (default ``0``): ``1`` enables the sanitizer, the id guard and the counters. Off by default:
#: the FP8 V-tail zeroing (``TRTLLM_FP8_CTX_ZERO_V_TAIL`` / ``TRTLLM_FP8_GEN_ZERO_V_TAIL``, on by default) removes the
#: stale non-finite KV bytes this guard was a backstop for.
ENABLED = os.environ.get("TRTLLM_RS_NAN_GUARD", "0").strip() == "1"
#: ``TRTLLM_RS_NAN_AUDIT=<S>`` (default 60): log the counters every S seconds when they change; 0 = never.
AUDIT_S = float(os.environ.get("TRTLLM_RS_NAN_AUDIT", "60") or 0)
#: Hit request ids logged per process at most (each one line); the counters keep counting past it.
MAX_LOGGED_REQUESTS = 200

# Counter slots of ``_GuardState.counts``.
ROWS = 0  #: target rows sanitized (real requests)
REQUEST_STEPS = 1  #: (request, step) pairs with >= 1 sanitized row (real requests)
REQUESTS = 2  #: distinct requests with >= 1 sanitized row (per-slot latch)
OOR_IDS = 3  #: emitted ids outside [0, vocab) replaced (all requests)
PAD_ROWS = 4  #: target rows sanitized on padding / attention-DP dummy requests
CALLS = 5  #: guarded rejection-sampling calls (steps with generation requests)
NUM_COUNTERS = 8


class _GuardState:
    """Device counters + per-slot latches, and their pinned host mirrors."""

    def __init__(self, device: torch.device, num_slots: int) -> None:
        self.counts = torch.zeros(NUM_COUNTERS, dtype=torch.int64, device=device)
        self.latch = torch.zeros(max(int(num_slots), 1), dtype=torch.int32, device=device)
        #: 1 where the slot is held by a dummy request (attention-DP pad, CUDA-graph or warmup dummy) that runs with a
        #: real seq slot: its rows count as padding, never as a request.
        self.dummy = torch.zeros(self.latch.numel(), dtype=torch.int32, device=device)
        self.dummy_slots: set = set()
        pin = prefer_pinned()
        self.host_counts = torch.zeros(NUM_COUNTERS, dtype=torch.int64, pin_memory=pin)
        self.host_latch = torch.zeros(self.latch.numel(), dtype=torch.int32, pin_memory=pin)
        #: slot -> (request id, client id) of its current owner, host side.
        self.owner: dict = {}
        self.logged_requests = 0


_STATE: Optional[_GuardState] = None
_STATE_LOCK = threading.Lock()
_AUDIT_THREAD: List[threading.Thread] = []


def enabled() -> bool:
    return ENABLED


def state() -> Optional[_GuardState]:
    return _STATE


def ensure_state(device, num_slots: int) -> Optional[_GuardState]:
    """Allocate the counters (eagerly: never inside a CUDA-graph capture) and start the audit thread. Idempotent."""
    global _STATE
    if not ENABLED:
        return None
    if _STATE is not None:
        return _STATE
    if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
        return None  # a zeros() captured into a graph would re-zero the counters on every replay
    with _STATE_LOCK:
        if _STATE is None:
            _STATE = _GuardState(torch.device(device), num_slots)
            logger.info(
                f"RS NaN guard on (TRTLLM_RS_NAN_GUARD=1): degenerate target rows are sanitized before rejection "
                f"sampling and emitted ids kept in range; counters logged every {AUDIT_S:g} s when they change"
            )
            if AUDIT_S > 0 and not _AUDIT_THREAD:
                thread = threading.Thread(
                    target=_audit_loop, name="rs-nan-guard-audit", daemon=True
                )
                _AUDIT_THREAD.append(thread)
                thread.start()
    return _STATE


def format_counts(values: Sequence[int]) -> str:
    return (
        f"{values[REQUESTS]} requests with non-finite/empty target rows ({values[REQUEST_STEPS]} request-steps, "
        f"{values[ROWS]} rows sanitized), {values[OOR_IDS]} out-of-range ids replaced, {values[PAD_ROWS]} "
        f"padding/dummy rows sanitized, over {values[CALLS]} rejection-sampling steps"
    )


def _audit_loop() -> None:
    seen: Optional[tuple] = None
    while True:
        time.sleep(AUDIT_S)
        st = _STATE
        if st is None:
            continue
        values = tuple(
            st.host_counts.tolist()
        )  # pinned memory written by an async copy; no CUDA call
        hits = values[ROWS] + values[OOR_IDS] + values[PAD_ROWS]
        if hits and values[:CALLS] != (seen[:CALLS] if seen else None):
            seen = values
            logger.warning(f"RS NaN guard: {format_counts(values)}")


def note_slots(requests, slot_ids: Sequence[int], dummy_slot: int) -> None:
    """Host side, once per step before the forward: re-arm the latch of every slot a new request took, and log the
    request that left it if it had been hit (read from the pinned latch mirror: no CUDA call)."""
    st = _STATE
    if st is None or (torch.cuda.is_available() and torch.cuda.is_current_stream_capturing()):
        return
    rearm = []
    marks: dict = {}
    for request, slot in zip(requests, slot_ids):
        if slot is None or slot == dummy_slot or not (0 <= slot < st.latch.numel()):
            continue
        is_dummy = getattr(request, "is_dummy", False)
        is_dummy = bool(is_dummy() if callable(is_dummy) else is_dummy)
        if is_dummy != (slot in st.dummy_slots):
            marks[slot] = int(is_dummy)
        if is_dummy:
            continue
        rid = getattr(request, "py_request_id", None)
        prev = st.owner.get(slot)
        if prev is not None and prev[0] == rid:
            continue
        if (
            prev is not None
            and int(st.host_latch[slot]) != 0
            and st.logged_requests < MAX_LOGGED_REQUESTS
        ):
            st.logged_requests += 1
            logger.warning(
                f"RS NaN guard: request {prev[0]} (client {prev[1]}, slot {slot}) had non-finite or empty target rows "
                f"(its tokens there are the draft's, not the target's)"
            )
        st.owner[slot] = (rid, getattr(request, "py_client_id", None))
        rearm.append(slot)
    if rearm:
        index = torch.tensor(rearm, dtype=torch.long, pin_memory=prefer_pinned())
        st.latch.index_fill_(0, index.to(st.latch.device, non_blocking=True), 0)
        st.host_latch[rearm] = 0
    for value in (0, 1):
        slots = [slot for slot, flag in marks.items() if flag == value]
        if slots:
            index = torch.tensor(slots, dtype=torch.long, pin_memory=prefer_pinned())
            st.dummy.index_fill_(0, index.to(st.dummy.device, non_blocking=True), value)
            if value:
                st.dummy_slots.update(slots)
            else:
                st.dummy_slots.difference_update(slots)


# ---- kernels ---------------------------------------------------------------------------------------------------------


@triton.jit
def _rs_sanitize_kernel(
    probs_ptr,
    row_stride,
    vocab,
    draft_ptr,
    draft_stride,
    row_bad_ptr,
    K: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """One program per (request, position) row: flag it (non-finite value or no positive mass) and, only when
    flagged, overwrite it with a point mass on the position's draft token."""
    r = tl.program_id(0)
    base = probs_ptr + r.to(tl.int64) * row_stride
    total = tl.zeros([BLOCK], dtype=tl.float32)
    nonfinite = tl.zeros([BLOCK], dtype=tl.int32)
    for start in range(0, vocab, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        x = tl.load(base + offs, mask=offs < vocab, other=0.0).to(tl.float32)
        nonfinite = nonfinite | ((x != x) | (x == float("inf")) | (x == float("-inf"))).to(tl.int32)
        total += x
    bad = (tl.max(nonfinite, axis=0) > 0) | (tl.sum(total, axis=0) <= 0.0)
    tl.store(row_bad_ptr + r, bad.to(tl.int8))
    if bad:
        g = r // (K + 1)
        pos = r - g * (K + 1)
        tok = tl.load(draft_ptr + g.to(tl.int64) * draft_stride + tl.minimum(pos, K - 1)).to(
            tl.int64
        )
        tok = tl.where((tok >= 0) & (tok < vocab), tok, 0)
        for start in range(0, vocab, BLOCK):
            offs = start + tl.arange(0, BLOCK)
            one = tl.where(offs == tok, 1.0, 0.0)
            tl.store(base + offs, one.to(probs_ptr.dtype.element_ty), mask=offs < vocab)


@triton.jit
def _rs_guard_kernel(
    acc_ptr,
    acc_stride,
    nacc_ptr,
    draft_ptr,
    draft_stride,
    row_bad_ptr,
    slot_ptr,
    counts_ptr,
    latch_ptr,
    dummy_flag_ptr,
    dummy_slot,
    vocab,
    K: tl.constexpr,
    BLOCK: tl.constexpr,
    FORCED: tl.constexpr,
    COUNT: tl.constexpr,
):
    """One program per generation request: replace emitted ids outside [0, vocab) by the position's draft token;
    count the request's sanitized rows (and latch its slot)."""
    g = tl.program_id(0)
    j = tl.arange(0, BLOCK)
    inrow = j < K + 1
    n = tl.load(nacc_ptr + g).to(tl.int32)
    toks = tl.load(acc_ptr + g.to(tl.int64) * acc_stride + j, mask=inrow, other=0)
    emitted = inrow & (j < n)
    if FORCED:
        # forced acceptance copies the drafts into positions 1..K and may emit any of them
        emitted = emitted | (inrow & (j >= 1))
    oor = emitted & ((toks < 0) | (toks >= vocab))
    dtok = tl.load(
        draft_ptr + g.to(tl.int64) * draft_stride + tl.minimum(j, K - 1), mask=inrow, other=0
    )
    dtok = tl.where((dtok >= 0) & (dtok < vocab), dtok, 0)
    tl.store(acc_ptr + g.to(tl.int64) * acc_stride + j, dtok.to(toks.dtype), mask=oor)
    if COUNT:
        n_oor = tl.sum(oor.to(tl.int64), axis=0)
        bad = tl.sum(
            tl.load(row_bad_ptr + g * (K + 1) + j, mask=inrow, other=0).to(tl.int64), axis=0
        )
        slot = tl.load(slot_ptr + g).to(tl.int64)
        held_by_dummy = tl.load(dummy_flag_ptr + slot, mask=slot != dummy_slot, other=0) != 0
        pad = ((dummy_slot >= 0) & (slot == dummy_slot)) | held_by_dummy
        hit = bad > 0
        real_hit = hit & (slot != dummy_slot) & (held_by_dummy == 0)
        pad_hit = hit & pad
        old = tl.load(latch_ptr + slot, mask=real_hit, other=1)
        tl.store(latch_ptr + slot, old * 0 + 1, mask=real_hit)
        new_request = real_hit & (old == 0)
        tl.atomic_add(counts_ptr + 0, bad, mask=real_hit)
        tl.atomic_add(counts_ptr + 1, bad * 0 + 1, mask=real_hit)
        tl.atomic_add(counts_ptr + 2, bad * 0 + 1, mask=new_request)
        tl.atomic_add(counts_ptr + 3, n_oor, mask=n_oor > 0)
        tl.atomic_add(counts_ptr + 4, bad, mask=pad_hit)
        tl.atomic_add(counts_ptr + 5, bad * 0 + 1, mask=g == 0)


# ---- entry points ----------------------------------------------------------------------------------------------------


_WARNED: set = set()


def _warn_once(msg: str) -> None:
    if msg not in _WARNED:
        _WARNED.add(msg)
        logger.warning(msg)


def _use_kernels(t: torch.Tensor) -> bool:
    return t.is_cuda and t.dtype in (torch.float32, torch.bfloat16, torch.float16)


def sanitize_target_probs(
    target_probs: torch.Tensor, draft_tokens: torch.Tensor
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Sanitize ``target_probs [g, K + 1, V]`` in place (a contiguous copy first if it is not contiguous; use the
    returned tensor). ``draft_tokens [g, K]``. Returns ``(target_probs, row_bad [g * (K + 1)] int8)``, or the input
    and None while the guard is off."""
    if not ENABLED or target_probs.numel() == 0:
        return target_probs, None
    if (
        target_probs.dim() != 3
        or draft_tokens.dim() != 2
        or draft_tokens.shape[0] != target_probs.shape[0]
        or target_probs.shape[1] < 2
        or draft_tokens.shape[1] < target_probs.shape[1] - 1
    ):
        _warn_once(
            f"RS NaN guard skipped: target_probs {tuple(target_probs.shape)} / draft_tokens "
            f"{tuple(draft_tokens.shape)} are not [g, K + 1, V] / [g, K] with K >= 1"
        )
        return target_probs, None
    g, rows_per_req, vocab = target_probs.shape
    K = rows_per_req - 1
    if not target_probs.is_contiguous():
        target_probs = target_probs.contiguous()
    if draft_tokens.stride(-1) != 1:
        draft_tokens = draft_tokens.contiguous()
    row_bad = torch.empty(g * rows_per_req, dtype=torch.int8, device=target_probs.device)
    if _use_kernels(target_probs):
        _rs_sanitize_kernel[(g * rows_per_req,)](
            target_probs,
            vocab,
            vocab,
            draft_tokens,
            draft_tokens.stride(0),
            row_bad,
            K=K,
            BLOCK=4096,
            num_warps=8,
        )
    else:
        _sanitize_reference(target_probs, draft_tokens, row_bad)
    return target_probs, row_bad


def guard_emitted_ids(
    accepted: torch.Tensor,
    num_accepted: torch.Tensor,
    draft_tokens: torch.Tensor,
    row_bad: Optional[torch.Tensor],
    slot_ids: Optional[torch.Tensor],
    dummy_slot: int,
    vocab: int,
    forced: bool = False,
) -> None:
    """In place on ``accepted [g, K + 1]``: replace emitted ids outside ``[0, vocab)`` by the draft token of their
    position; count. ``num_accepted [g]`` is the sampler's count (accepted drafts + 1); with ``forced`` positions
    1..K hold the drafts and count as emitted. No-op while the guard is off (``row_bad`` None)."""
    if row_bad is None or accepted.numel() == 0:
        return
    g, rows_per_req = accepted.shape
    K = rows_per_req - 1
    st = _STATE
    count = st is not None and slot_ids is not None and slot_ids.numel() >= g
    dummy = int(dummy_slot) if dummy_slot is not None and int(dummy_slot) > 0 else -1
    if accepted.is_cuda:
        if (
            accepted.stride(-1) != 1
            or draft_tokens.stride(-1) != 1
            or row_bad.numel() < g * rows_per_req
        ):
            _warn_once(
                "RS NaN guard: emitted-id guard skipped (non-unit last stride or short row flags)"
            )
            return
        _rs_guard_kernel[(g,)](
            accepted,
            accepted.stride(0),
            num_accepted,
            draft_tokens,
            draft_tokens.stride(0),
            row_bad,
            slot_ids if count else num_accepted,
            st.counts if count else num_accepted,
            st.latch if count else num_accepted,
            st.dummy if count else num_accepted,
            dummy,
            vocab,
            K=K,
            BLOCK=triton.next_power_of_2(rows_per_req),
            FORCED=bool(forced),
            COUNT=bool(count),
            num_warps=1,
        )
    else:
        _guard_reference(
            accepted,
            num_accepted,
            draft_tokens,
            row_bad,
            slot_ids if count else None,
            st if count else None,
            dummy,
            vocab,
            forced,
        )
    if count:
        st.host_counts.copy_(st.counts, non_blocking=True)
        st.host_latch.copy_(st.latch, non_blocking=True)


# ---- torch twins (CPU, unit tests) -----------------------------------------------------------------------------------


def _sanitize_reference(probs: torch.Tensor, draft: torch.Tensor, row_bad: torch.Tensor) -> None:
    g, rows_per_req, vocab = probs.shape
    K = rows_per_req - 1
    flat = probs.view(-1, vocab)
    x = flat.float()
    finite = torch.isfinite(x)
    bad = (~finite).any(dim=-1) | ~(torch.where(finite, x, torch.zeros_like(x)).sum(dim=-1) > 0)
    row_bad.copy_(bad.to(torch.int8))
    if not bool(bad.any()):
        return
    pos = torch.arange(rows_per_req, device=probs.device).repeat(g)
    req = torch.arange(g, device=probs.device).repeat_interleave(rows_per_req)
    tok = draft[req, pos.clamp(max=K - 1)].long()
    tok = torch.where((tok >= 0) & (tok < vocab), tok, torch.zeros_like(tok))
    rows = torch.nonzero(bad).squeeze(1)
    flat[rows] = 0
    flat[rows, tok[rows]] = 1


def _guard_reference(
    accepted, num_accepted, draft, row_bad, slot_ids, st, dummy, vocab, forced
) -> None:
    g, rows_per_req = accepted.shape
    K = rows_per_req - 1
    j = torch.arange(rows_per_req, device=accepted.device)
    emitted = j[None, :] < num_accepted.to(torch.long)[:, None]
    if forced:
        emitted = emitted | (j[None, :] >= 1)
    oor = emitted & ((accepted < 0) | (accepted >= vocab))
    dtok = draft[:, j.clamp(max=K - 1)].to(accepted.dtype)
    dtok = torch.where((dtok >= 0) & (dtok < vocab), dtok, torch.zeros_like(dtok))
    accepted.copy_(torch.where(oor, dtok, accepted))
    if st is None:
        return
    bad = row_bad.view(g, rows_per_req).to(torch.int64).sum(dim=1)
    for b in range(g):
        slot = int(slot_ids[b])
        n_bad = int(bad[b])
        real = (dummy < 0 or slot != dummy) and not (
            getattr(st, "dummy", None) is not None and slot != dummy and int(st.dummy[slot]) != 0
        )
        if n_bad and real:
            st.counts[ROWS] += n_bad
            st.counts[REQUEST_STEPS] += 1
            if int(st.latch[slot]) == 0:
                st.latch[slot] = 1
                st.counts[REQUESTS] += 1
        elif n_bad:
            st.counts[PAD_ROWS] += n_bad
    st.counts[OOR_IDS] += int(oor.sum())
    st.counts[CALLS] += 1
