# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""
FlashInfer TRTLLM-Gen FMHA

This module implements attention computation using flashinfer's trtllm-gen kernels.
It provides a TRT-LLM attention FMHA library for trtllm-gen kernels
(Blackwell architecture: SM100/SM103). Enable or disable it through
``TLLM_FMHA_LIBS``.

Architecture:
    - QKV preprocessing & RoPE: C++ kernels via tensorrt_llm.bindings.internal.thop,
      same as thop.attention. Writes K/V to paged KV cache via pool pointers.
    - Attention: flashinfer trtllm-gen FMHA kernels, reading KV cache through
      the paged KV cache fields carried by FmhaParams.

Entry points:
    FlashInferTrtllmGenFmha.is_available() - Check if this FMHA library can be instantiated.
    FlashInferTrtllmGenFmha.is_supported() - Check if trtllm-gen can handle the given request.
    FlashInferTrtllmGenFmha.forward()      - Main attention method.

Example:
    fmha = FlashInferTrtllmGenFmha(attn=...)
    if fmha.is_supported(q, k, v, metadata, forward_args):
        fmha.forward(q, k, v, metadata, forward_args)
"""

import math
import os
from functools import lru_cache
from typing import TYPE_CHECKING, List, Optional, Tuple

import torch

from tensorrt_llm._torch.flashinfer_utils import IS_FLASHINFER_AVAILABLE, get_env_enable_pdl

if IS_FLASHINFER_AVAILABLE:
    import flashinfer

from tensorrt_llm._torch.attention.backends.interface import (
    AttentionForwardArgs,
    AttentionInputType,
)
from tensorrt_llm._torch.attention.backends.sparse.skip_softmax import SkipSoftmaxParams
from tensorrt_llm._utils import get_sm_version, prefer_pinned, torch_dtype_to_binding
from tensorrt_llm.bindings import DataType
from tensorrt_llm.bindings.internal import thop
from tensorrt_llm.functional import AttentionMaskType
from tensorrt_llm.logger import logger
from tensorrt_llm.quantization.mode import QuantMode

from . import multi_instance_context as _multi_instance_context
from .interface import FmhaPhase
from .phased import FmhaParams, PhasedFmha
from .utils import (
    get_attention_chunk_size,
    get_bmm1_scale,
    get_multi_processor_count_for_device,
    get_trtllm_gen_context_workspace_size,
)

if TYPE_CHECKING:
    from tensorrt_llm._torch.attention.backends.trtllm import (
        TrtllmAttention,
        TrtllmAttentionMetadata,
    )

#: ``TRTLLM_FP8_CTX_ZERO_V_TAIL`` (default on; ``0`` turns it off): before the trtllm-gen paged context kernel runs on
#: an 8-bit KV cache, zero the V rows past each context request's KV length in its last page. The kernel loads whole
#: pages and multiplies masked (zero) probabilities into those rows, so a stale non-finite byte there (e4m3 0x7F / 0xFF)
#: turns every query row of the request into NaN (measured on GB300). The context preprocess
#: already does this for FP16 / BF16 caches (zeroPagedVCacheTail, NVBug 6641268) but skips quantized caches. A context
#: request owns its last page exclusively (a partial block is never shared), so only its own unused rows are written;
#: rows at or below the KV length are untouched, so the output is bitwise unchanged whenever those rows were finite.
_FP8_CTX_ZERO_V_TAIL = os.environ.get("TRTLLM_FP8_CTX_ZERO_V_TAIL", "1") == "1"
#: ``TRTLLM_FP8_CTX_V_TAIL_AUDIT=<N>`` (diagnostic, default 0 = off; needs the zeroing above): count the e4m3 NaN bytes
#: (0x7F / 0xFF) the zeroing removes, on the device, and log the running totals every N zeroing calls (one host sync per
#: N calls). Tells whether stale non-finite bytes reach context pages in a real run, and how often.
_FP8_CTX_V_TAIL_AUDIT_EVERY = int(os.environ.get("TRTLLM_FP8_CTX_V_TAIL_AUDIT", "0") or 0)
_V_TAIL_AUDIT = {"calls": 0, "nan_bytes": None, "pages_hit": None}
#: ``TRTLLM_FP8_CTX_ZERO_V_TAIL_FUSED`` (default on, ``0`` off; needs ``TRTLLM_FP8_CTX_ZERO_V_TAIL``): the context
#: zeroing above as ONE Triton launch per call (one program per request, ``_zero_context_v_tails_fused``) instead of ~13
#: small torch launches (~24 with the audit). It writes 0 to exactly the bytes the torch path changes (the rows past
#: each request's KV length in its last V page, every KV head; the torch path also writes the page's other rows back
#: with their own values) and adds the same audit totals. Why: the eager Muse Spark context forward is held back by the
#: CUDA launch queue (about 1,024 pending launches), and each sliding-window layer spent 26 of its 51
#: launches here.
_FP8_CTX_ZERO_V_TAIL_FUSED = os.environ.get("TRTLLM_FP8_CTX_ZERO_V_TAIL_FUSED", "1") == "1"


def _zero_context_v_tails(
    kv_pool: torch.Tensor,
    block_tables: torch.Tensor,
    kv_lens: torch.Tensor,
    batch_size: int,
    tokens_per_block: int,
) -> None:
    """Zero the V rows past ``kv_lens[b]`` in request b's last page (``kv_pool`` is ``[blocks, kv_heads, page, dim]``,
    ``block_tables`` ``[batch, 2 (K, V), pages]``). No host sync: requests whose length fills the page write back
    their own unchanged page."""
    if batch_size <= 0:
        return
    lens = kv_lens[:batch_size].to(torch.int64)
    rem = torch.remainder(lens, tokens_per_block)
    last = torch.div(lens - 1, tokens_per_block, rounding_mode="floor").clamp_min(0)
    pages = block_tables[:batch_size, 1, :].gather(1, last.unsqueeze(1)).squeeze(1).to(torch.int64)
    slots = torch.arange(tokens_per_block, device=lens.device)
    stale = (slots.unsqueeze(0) >= rem.unsqueeze(1)) & (rem.unsqueeze(1) > 0)
    pool = kv_pool.view(torch.uint8)
    rows = pool.index_select(0, pages)
    if _FP8_CTX_V_TAIL_AUDIT_EVERY > 0:
        _audit_v_tails(rows, stale)
    rows.masked_fill_(stale[:, None, :, None], 0)
    pool.index_copy_(0, pages, rows)


def _ctx_v_tail_audit_counters(device: torch.device) -> dict:
    audit = _V_TAIL_AUDIT
    if audit["nan_bytes"] is None:
        audit["nan_bytes"] = torch.zeros((), dtype=torch.int64, device=device)
        audit["pages_hit"] = torch.zeros((), dtype=torch.int64, device=device)
    return audit


def _ctx_v_tail_audit_tick() -> None:
    """One zeroing call counted; every N calls the totals are logged (one host sync)."""
    audit = _V_TAIL_AUDIT
    audit["calls"] += 1
    if audit["calls"] % _FP8_CTX_V_TAIL_AUDIT_EVERY == 0:
        logger.warning(
            f"FP8 context V-tail audit: {audit['calls']} zeroing calls, {int(audit['pages_hit'].item())} last-page "
            f"V tails held e4m3 NaN bytes ({int(audit['nan_bytes'].item())} bytes zeroed)"
        )


def _audit_v_tails(rows: torch.Tensor, stale: torch.Tensor) -> None:
    """TRTLLM_FP8_CTX_V_TAIL_AUDIT: accumulate the e4m3 NaN bytes in the rows about to be zeroed (device side)."""
    nan_bytes = ((rows & 0x7F) == 0x7F) & stale[:, None, :, None]
    per_page = nan_bytes.flatten(1).sum(dim=1)
    audit = _ctx_v_tail_audit_counters(rows.device)
    audit["nan_bytes"] += per_page.sum()
    audit["pages_hit"] += (per_page > 0).sum()
    _ctx_v_tail_audit_tick()


@lru_cache(maxsize=None)
def _ctx_zero_v_tail_kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def kernel(
        pool,
        table,
        lens,
        nan_bytes,
        pages_hit,
        table_stride,
        page_stride,
        head_stride,
        HEADS: tl.constexpr,
        PAGE: tl.constexpr,
        ROW: tl.constexpr,
        BLOCK: tl.constexpr,
        AUDIT: tl.constexpr,
    ):
        # One request: the bytes of rows [n % PAGE, PAGE) of its last V page, every head (``_zero_context_v_tails``).
        b = tl.program_id(0)
        n = tl.load(lens + b).to(tl.int64)
        rem = n % PAGE
        valid = (n > 0) & (rem > 0)
        last = tl.maximum(n - 1, 0) // PAGE
        page = tl.load(table + b * table_stride + last, mask=valid, other=0).to(tl.int64)
        count = tl.where(valid, (PAGE - rem) * ROW, 0)
        hits = tl.zeros([BLOCK], dtype=tl.int32)
        for h in range(HEADS):
            base = pool + page * page_stride + h * head_stride + rem * ROW
            for start in range(0, PAGE * ROW, BLOCK):
                offs = start + tl.arange(0, BLOCK)
                m = offs < count
                if AUDIT:
                    x = tl.load(base + offs, mask=m, other=0)
                    hits += (((x & 0x7F) == 0x7F) & m).to(tl.int32)
                tl.store(base + offs, tl.zeros([BLOCK], dtype=tl.uint8), mask=m)
        if AUDIT:
            total = tl.sum(hits, axis=0).to(tl.int64)
            tl.atomic_add(nan_bytes, total, mask=total > 0)
            tl.atomic_add(pages_hit, (total > 0).to(tl.int64), mask=total > 0)

    return kernel


def _zero_context_v_tails_fused(
    kv_pool: torch.Tensor,
    block_tables: torch.Tensor,
    kv_lens: torch.Tensor,
    batch_size: int,
    tokens_per_block: int,
) -> None:
    """``_zero_context_v_tails`` in one launch (TRTLLM_FP8_CTX_ZERO_V_TAIL_FUSED). Falls back to it for a layout the
    kernel does not address (rows of a head not contiguous, a non-unit-stride page table, a CPU tensor)."""
    if batch_size <= 0:
        return
    heads, page, dim = kv_pool.shape[1:]
    v_table = block_tables[:, 1, :]
    if (
        not kv_pool.is_cuda
        or kv_pool.element_size() != 1
        or page != tokens_per_block
        or kv_pool.stride(-1) != 1
        or kv_pool.stride(-2) != dim
        or v_table.stride(-1) != 1
    ):
        logger.warning_once(
            f"TRTLLM_FP8_CTX_ZERO_V_TAIL_FUSED: pool {tuple(kv_pool.shape)} strides {kv_pool.stride()} / page table "
            f"strides {v_table.stride()} not addressable by the fused kernel; this call runs the torch path",
            key="fp8_ctx_zero_v_tail_fused_fallback",
        )
        _zero_context_v_tails(kv_pool, block_tables, kv_lens, batch_size, tokens_per_block)
        return
    logger.info_once(
        "TRTLLM_FP8_CTX_ZERO_V_TAIL_FUSED: context V-tail zeroing runs as one launch per call",
        key="fp8_ctx_zero_v_tail_fused_in_use",
    )
    pool = kv_pool.view(torch.uint8)
    audit = _FP8_CTX_V_TAIL_AUDIT_EVERY > 0
    counters = _ctx_v_tail_audit_counters(pool.device) if audit else None
    _ctx_zero_v_tail_kernel()[(batch_size,)](
        pool,
        v_table,
        kv_lens,
        counters["nan_bytes"] if audit else kv_lens,
        counters["pages_hit"] if audit else kv_lens,
        v_table.stride(0),
        pool.stride(0),
        pool.stride(1),
        HEADS=heads,
        PAGE=page,
        ROW=dim,
        BLOCK=min(triton_next_pow2(page * dim), 4096),
        AUDIT=audit,
    )
    if audit:
        _ctx_v_tail_audit_tick()


#: ``TRTLLM_FP8_GEN_ZERO_V_TAIL`` (default on; ``0`` turns it off): the generation-side twin of the context zeroing
#: above. After the generation preprocess has appended the step's K/V (or ``prep_append_fold`` did) and before the
#: decode FMHA (built-in trtllm-gen or the ``global_verify_split_kv`` stand-in) runs on an 8-bit KV cache, zero the V
#: rows past each sequence's KV length in its last page. Covers every way a gen rank can hold stale bytes there: the
#: tail of the last prompt page received from the context server, a page newly taken for decode (whatever its previous
#: owner left), and rows of rejected drafts after a rollback. The last page holds the row this step wrote, so the
#: sequence owns it; rows below the KV length are never written, so the output is bitwise unchanged whenever the stale
#: rows were finite. One Triton launch per layer (CUDA-graph safe, no host sync).
_FP8_GEN_ZERO_V_TAIL = os.environ.get("TRTLLM_FP8_GEN_ZERO_V_TAIL", "1") == "1"
#: ``TRTLLM_DFLASH_ZERO_V_TAIL=1`` (default off): the same zeroing on the DFlash drafter's paged (BF16) context cache
#: (``modeling_dflash``, TRTLLM drafter backend), before each drafter layer's block attention.
_DFLASH_ZERO_V_TAIL = os.environ.get("TRTLLM_DFLASH_ZERO_V_TAIL", "0") == "1"
#: ``TRTLLM_GEN_V_TAIL_AUDIT=<S>`` (diagnostic, default 0 = off; needs one of the two zeroings above): count, on the
#: device inside the zeroing kernel, the non-finite elements it removes (e4m3 0x7F / 0xFF; BF16 / FP16 Inf or NaN) and
#: the (sequence, KV head) tails that held any. One layer per site mirrors the totals into pinned host memory (an async
#: copy, captured with the graph); a daemon thread reads that memory (no CUDA call) every S seconds and logs a WARNING
#: line when the totals changed.
_GEN_V_TAIL_AUDIT_S = float(os.environ.get("TRTLLM_GEN_V_TAIL_AUDIT", "0") or 0)
#: ``TRTLLM_GEN_V_TAIL_AUDIT_SAMPLE=<K>`` (default 0: the audit above as it is; needs it): the cheap audit. Its counters
#: live in host-mapped pinned memory -- the kernels add into it (only a program that found something adds), so a step
#: makes no D2H copy and the thread reads the totals there as before. K >= 2 with ``TRTLLM_FP8_GEN_SCRUB_HOIST``: the
#: hoisted launch runs the audit's reads (each V tail before its zeroing, each window-start V page whole) only on the
#: layers with (layer + step) % K == 0, ``step`` the hoisted launches so far (a device counter that a one-thread kernel
#: advances after each launch); the other layers of the step run the unaudited code. Every layer is audited once every K
#: steps, the KV bytes written are the same, and over any K consecutive steps the totals of a corruption present
#: through them are those of one fully audited step. Per-layer calls (no hoist) audit every layer.
_GEN_V_TAIL_AUDIT_SAMPLE = max(int(os.environ.get("TRTLLM_GEN_V_TAIL_AUDIT_SAMPLE", "0") or 0), 0)
#: ``TRTLLM_FP8_GEN_SCRUB_WINDOW_START`` (default: on whenever ``TRTLLM_FP8_GEN_ZERO_V_TAIL=1``; ``0`` / ``1`` force
#: it): the sliding-window twin of the tail zeroing. The trtllm-gen FP8 decode kernel loads the whole page that holds
#: the step's first in-window key and multiplies its masked rows -- the rows BEFORE the window start -- into the output
#: (P = 0 x NaN = NaN; measured: one NaN byte in those rows makes the row non-finite, while pages
#: wholly before that page are never read). Before the decode FMHA of a sliding-window layer, replace every NON-FINITE V
#: byte in those leading rows by 0 and leave every finite byte as it is: the rows hold real, older tokens of the
#: sequence (which a reused / relayed copy of the page may still read in-window), so only values that are invalid anyway
#: are touched, and outputs are bitwise unchanged whenever those rows are finite. With the audit on it also counts the
#: non-finite bytes it leaves in the IN-WINDOW rows of that page (real attention over garbage: an accuracy alarm, not
#: something a scrub can repair).
_FP8_GEN_SCRUB_WS = (
    os.environ.get(
        "TRTLLM_FP8_GEN_SCRUB_WINDOW_START", "1" if _FP8_GEN_ZERO_V_TAIL else "0"
    ).strip()
    == "1"
)
#: ``TRTLLM_FP8_GEN_SCRUB_HOIST`` (default on, ``0`` off; ``gen_scrub_hoist``): every layer's V-tail zeroing and
#: window-start scrub of a decode step in ONE launch at the step's first layer (bitwise the per-layer launches: they
#: only depend on the step's tables and lengths and never touch the rows the step appends); the other layers skip their
#: calls.
_FP8_GEN_SCRUB_HOIST = os.environ.get("TRTLLM_FP8_GEN_SCRUB_HOIST", "1").strip() == "1"
_GEN_V_TAIL_AUDIT: dict = {}
_GEN_V_TAIL_AUDIT_THREAD: list = []
#: Bits that are all set exactly in a non-finite value, per element size (e4m3fn NaN: S.1111.111; BF16 Inf/NaN).
_NONFINITE_MASK = {1: 0x7F, 2: 0x7F80}


@lru_cache(maxsize=None)
def _zero_v_tail_kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def kernel(
        pool,
        table,
        lens,
        counts,
        table_stride,
        page_stride,
        head_stride,
        PAGE: tl.constexpr,
        ROW: tl.constexpr,
        BLOCK: tl.constexpr,
        AUDIT: tl.constexpr,
        MASK: tl.constexpr,
        MASKED_ADDS: tl.constexpr = False,
    ):
        b = tl.program_id(0)
        h = tl.program_id(1)
        n = tl.load(lens + b).to(tl.int64)
        rem = n % PAGE
        valid = (n > 0) & (rem > 0)
        last = tl.maximum(n - 1, 0) // PAGE
        page = tl.load(table + b * table_stride + last, mask=valid, other=0).to(tl.int64)
        base = pool + page * page_stride + h * head_stride + rem * ROW
        count = tl.where(valid, (PAGE - rem) * ROW, 0)
        hits = tl.zeros([BLOCK], dtype=tl.int32)
        for start in range(0, PAGE * ROW, BLOCK):
            offs = start + tl.arange(0, BLOCK)
            m = offs < count
            if AUDIT:
                x = tl.load(base + offs, mask=m, other=0)
                hits += (((x & MASK) == MASK) & m).to(tl.int32)
            tl.store(base + offs, tl.zeros([BLOCK], dtype=pool.dtype.element_ty), mask=m)
        if AUDIT:
            total = tl.sum(hits, axis=0).to(tl.int64)
            if MASKED_ADDS:
                # host-mapped counters (TRTLLM_GEN_V_TAIL_AUDIT_SAMPLE): only a program that found something adds
                tl.atomic_add(counts, total, mask=total > 0)
                tl.atomic_add(counts + 1, (total > 0).to(tl.int64), mask=total > 0)
            else:
                tl.atomic_add(counts, total)
                tl.atomic_add(counts + 1, (total > 0).to(tl.int64))

    return kernel


def _gen_v_tail_audit_slot(site: str, key, device: torch.device, size: int = 2):
    """The audit counters of ``site`` (``None`` while off) and whether ``key`` (a layer) mirrors them to the host."""
    if _GEN_V_TAIL_AUDIT_S <= 0:
        return None, False
    slot = _GEN_V_TAIL_AUDIT.get(site)
    if slot is None:
        if torch.cuda.is_current_stream_capturing():
            return None, False  # allocate on an eager call (the warm-up runs before any capture)
        if _GEN_V_TAIL_AUDIT_SAMPLE > 0:
            # host-mapped: the kernels add into the pinned memory the thread reads (no copy)
            host = torch.zeros(size, dtype=torch.int64, pin_memory=prefer_pinned())
            slot = {"counts": host, "host": host, "key": key, "mapped": True}
        else:
            slot = {
                "counts": torch.zeros(size, dtype=torch.int64, device=device),
                "host": torch.zeros(size, dtype=torch.int64, pin_memory=prefer_pinned()),
                "key": key,
                "mapped": False,
            }
        _GEN_V_TAIL_AUDIT[site] = slot
        if not _GEN_V_TAIL_AUDIT_THREAD:
            import threading

            thread = threading.Thread(
                target=_gen_v_tail_audit_loop, name="gen-v-tail-audit", daemon=True
            )
            _GEN_V_TAIL_AUDIT_THREAD.append(thread)
            thread.start()
    return slot, slot["key"] == key


def _gen_v_tail_audit_loop() -> None:
    import time

    from . import gen_scrub_hoist as gsh

    seen: dict = {}
    sampled = _GEN_V_TAIL_AUDIT_SAMPLE >= 2
    note = (
        f"; host-mapped counters, the hoisted launch audits each layer once every {_GEN_V_TAIL_AUDIT_SAMPLE} steps"
        if sampled
        else "; host-mapped counters"
        if _GEN_V_TAIL_AUDIT_SAMPLE
        else ""
    )
    logger.warning(
        f"Gen V-tail audit armed: totals logged every {_GEN_V_TAIL_AUDIT_S:g} s when they change{note}"
    )
    while True:
        time.sleep(_GEN_V_TAIL_AUDIT_S)
        steps = sum(int(m.item()) for _, m in list(gsh._ROTATION.values())) if sampled else None
        for site, slot in list(_GEN_V_TAIL_AUDIT.items()):
            # pinned host memory: written by a captured async copy, or by the kernels themselves (host-mapped)
            values = tuple(slot["host"].tolist())
            if values != seen.get(site, (0,) * len(values)):
                seen[site] = values
                tail = ""
                if steps is not None and site in ("target", "target_ws"):
                    tail = (
                        f" [sampled: {steps} hoisted steps so far, each layer audited once every "
                        f"{_GEN_V_TAIL_AUDIT_SAMPLE}]"
                    )
                if site == "target_ws":
                    logger.warning(
                        f"Gen window-start audit: {values[1]} (sequence, KV head) window-start pages held non-finite V "
                        f"bytes in their masked leading rows ({values[0]} bytes scrubbed to 0); {values[3]} held "
                        f"non-finite V bytes in their IN-WINDOW rows ({values[2]} bytes, left as they are){tail}"
                    )
                elif site == "page0":
                    logger.warning(
                        f"Gen page-0 audit: {values[1]} (sliding-window decode step, KV head) reads of KV page index 0 "
                        f"-- where evicted window entries are parked -- held non-finite bytes ({values[0]} bytes)"
                    )
                else:
                    logger.warning(
                        f"Gen V-tail audit [{site}]: {values[1]} (sequence, KV head) last-page V tails held non-finite "
                        f"values ({values[0]} elements zeroed){tail}"
                    )


def zero_v_tails(
    v_pages: torch.Tensor,
    v_table: torch.Tensor,
    kv_lens: torch.Tensor,
    batch_size: int,
    tokens_per_block: int,
    site: str = "gen",
    key=None,
) -> None:
    """Zero the V rows at and past ``kv_lens[b]`` in sequence b's last page, nothing else.

    ``v_pages`` is ``[pages, kv_heads, tokens_per_block, head_dim]`` (any page / head strides; rows of a head
    contiguous), ``v_table`` ``[batch, max_pages]`` holds sequence b's V page ids (last stride 1), ``kv_lens`` the KV
    lengths the attention will use (int32 / int64). Sequences whose length fills the page (or is 0) write nothing.
    """
    if batch_size <= 0:
        return
    heads, page, dim = v_pages.shape[1:]
    if page != tokens_per_block:
        raise ValueError(f"V-tail zeroing: page {page} != tokens_per_block {tokens_per_block}")
    if v_pages.stride(-1) != 1 or v_pages.stride(-2) != dim or v_table.stride(-1) != 1:
        raise ValueError("V-tail zeroing needs contiguous rows and a unit-stride page table")
    elt = v_pages.element_size()
    if not v_pages.is_cuda or elt not in _NONFINITE_MASK:
        _zero_v_tails_reference(v_pages, v_table, kv_lens, batch_size, tokens_per_block)
        return
    words = v_pages.view(torch.uint8 if elt == 1 else torch.int16)
    slot, report = _gen_v_tail_audit_slot(site, key, v_pages.device)
    block = min(triton_next_pow2(page * dim), 4096)
    _zero_v_tail_kernel()[(batch_size, heads)](
        words,
        v_table,
        kv_lens,
        slot["counts"] if slot is not None else kv_lens,
        v_table.stride(0),
        words.stride(0),
        words.stride(1),
        PAGE=page,
        ROW=dim,
        BLOCK=block,
        AUDIT=slot is not None,
        MASK=_NONFINITE_MASK[elt],
        MASKED_ADDS=slot is not None and slot["mapped"],
    )
    if report and not slot["mapped"]:
        slot["host"].copy_(slot["counts"], non_blocking=True)


def _scrub_hoist_call(
    params,
    attn,
    meta,
    kv_pool,
    window_left,
    q_len_per_req,
    is_multi_token_gen,
    has_fp4_kv,
    dtype,
    batch_beam,
    attention_chunk_size,
    cu_seqlens=None,
) -> bool:
    """``TRTLLM_FP8_GEN_SCRUB_HOIST``: whether this generation call's V-tail zeroing and window-start scrub are done
    by the step's hoisted launch (``gen_scrub_hoist.ScrubHoist.layer_call``; the first layer launches it)."""
    from . import gen_scrub_hoist as gsh

    elt1 = kv_pool.element_size() == 1
    zero = _FP8_GEN_ZERO_V_TAIL and elt1 and not has_fp4_kv
    scrub = _FP8_GEN_SCRUB_WS and elt1 and not has_fp4_kv
    layer = gsh.LayerFacts(
        layer_idx=int(attn.local_layer_idx),
        heads=int(attn.num_kv_heads),
        dim=int(attn.head_dim),
        page=int(params.tokens_per_block),
        kv_factor=int(params.kv_factor),
        total_num_blocks=int(params.total_num_blocks),
        quant_mode=int(attn.quant_mode),
        dtype=dtype,
        cyclic=int(params.cyclic_attention_window_size),
        chunk=int(attention_chunk_size or 0),
        zero=bool(zero),
        scrub=bool(scrub),
    )
    step = gsh.StepFacts(
        lens_ptr=int(params.sequence_lengths.data_ptr()),
        offsets_ptr=int(meta.kv_cache_block_offsets.data_ptr()),
        batch=int(batch_beam),
        seq_offset=int(params.seq_offset),
        q_len=None if is_multi_token_gen or q_len_per_req is None else int(q_len_per_req),
        max_past=int(params.max_past_kv_length),
        cu_ptr=int(cu_seqlens.data_ptr())
        if is_multi_token_gen and cu_seqlens is not None
        else None,
    )
    multi_cu = cu_seqlens if is_multi_token_gen else None
    slots = []
    if _GEN_V_TAIL_AUDIT_S > 0 and kv_pool.is_cuda:
        # the per-layer calls' slots (allocated on an eager call; a capture finds them or audits nothing)
        for site, size in (("target", 2), ("target_ws", 4)):
            slot, _ = _gen_v_tail_audit_slot(site, layer.layer_idx, kv_pool.device, size=size)
            slots.append(slot)
    else:
        slots = [None, None]
    audit = tuple(slot["counts"] if slot is not None else None for slot in slots)
    # TRTLLM_GEN_V_TAIL_AUDIT_SAMPLE >= 2: the rotating audit (its step counter, created on an eager call)
    rotation = None
    if _GEN_V_TAIL_AUDIT_SAMPLE >= 2 and any(slot is not None and slot["mapped"] for slot in slots):
        rotation = gsh.rotation(kv_pool.device)
    launches = gsh.HOIST.launches
    done = gsh.HOIST.layer_call(
        attn,
        layer,
        step,
        kv_pool,
        meta,
        params.sequence_lengths,
        window_left,
        audit,
        multi_cu,
        sample=_GEN_V_TAIL_AUDIT_SAMPLE if rotation is not None else 0,
        rot=rotation[0] if rotation is not None else None,
    )
    if gsh.HOIST.launches != launches:
        if rotation is not None:
            gsh.rotation_step(rotation)
        for slot in slots:
            if slot is not None and not slot["mapped"]:
                slot["host"].copy_(slot["counts"], non_blocking=True)
    return done


def triton_next_pow2(n: int) -> int:
    return 1 << max(int(n) - 1, 0).bit_length()


@lru_cache(maxsize=None)
def _page0_audit_kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def kernel(pool, counts, head_stride, n_bytes, BLOCK: tl.constexpr):
        # one program per KV head of page 0; a head's rows are contiguous
        base = pool + tl.program_id(0).to(tl.int64) * head_stride
        hits = tl.zeros([BLOCK], dtype=tl.int32)
        for start in range(0, n_bytes, BLOCK):
            offs = start + tl.arange(0, BLOCK)
            x = tl.load(base + offs, mask=offs < n_bytes, other=0)
            hits += ((x & 0x7F) == 0x7F).to(tl.int32)
        total = tl.sum(hits, axis=0).to(tl.int64)
        tl.atomic_add(counts, total, mask=total > 0)
        tl.atomic_add(counts + 1, (total > 0).to(tl.int64), mask=total > 0)

    return kernel


def audit_page0(kv_pool: torch.Tensor, key) -> None:
    """``TRTLLM_GEN_V_TAIL_AUDIT`` diagnostic (one layer per process: the first sliding-window layer that calls it):
    count the e4m3 NaN bytes of KV page index 0 -- where ``copyBatchBlockOffsetsToDevice`` parks every evicted
    (``BAD_PAGE_INDEX``) window entry, K and V alike -- right before the decode FMHA reads it. Non-zero means the
    masked rows of every sliding-window step whose first KV tile spans evicted blocks hold NaN (P = 0 times NaN)."""
    if (
        _GEN_V_TAIL_AUDIT_S <= 0
        or kv_pool is None
        or kv_pool.element_size() != 1
        or not kv_pool.is_cuda
    ):
        return
    slot, report = _gen_v_tail_audit_slot("page0", key, kv_pool.device)
    if slot is None or not report:
        return
    if kv_pool.dim() != 4 or kv_pool.stride(-1) != 1 or kv_pool.stride(-2) != kv_pool.shape[-1]:
        return
    words = kv_pool.view(torch.uint8)
    heads, rows, dim = kv_pool.shape[1:]
    _page0_audit_kernel()[(heads,)](words, slot["counts"], words.stride(1), rows * dim, BLOCK=2048)
    if not slot["mapped"]:
        slot["host"].copy_(slot["counts"], non_blocking=True)


def _zero_v_tails_reference(
    v_pages: torch.Tensor,
    v_table: torch.Tensor,
    kv_lens: torch.Tensor,
    batch_size: int,
    tokens_per_block: int,
) -> None:
    """Torch twin of :func:`zero_v_tails` (CPU, unit tests). Works on the raw bits (masked_fill has no e4m3 kernel)."""
    v_pages = v_pages.view({1: torch.uint8, 2: torch.int16, 4: torch.int32}[v_pages.element_size()])
    lens = kv_lens[:batch_size].to(torch.int64)
    rem = torch.remainder(lens, tokens_per_block)
    last = torch.div(lens - 1, tokens_per_block, rounding_mode="floor").clamp_min(0)
    pages = v_table[:batch_size].gather(1, last.unsqueeze(1)).squeeze(1).to(torch.int64)
    slots = torch.arange(tokens_per_block, device=lens.device)
    stale = (
        (slots.unsqueeze(0) >= rem.unsqueeze(1)) & (rem.unsqueeze(1) > 0) & (lens.unsqueeze(1) > 0)
    )
    rows = v_pages.index_select(0, pages)
    rows.masked_fill_(stale[:, None, :, None], 0)
    keep = stale.any(
        dim=1
    )  # a page two sequences point at (graph padding) is written by the stale ones only
    v_pages.index_copy_(0, pages[keep], rows[keep])


@lru_cache(maxsize=None)
def _scrub_ws_kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def kernel(
        pool,
        table,
        lens,
        cu,
        counts,
        table_stride,
        page_stride,
        head_stride,
        q_const,
        window,
        PAGE: tl.constexpr,
        ROW: tl.constexpr,
        BLOCK: tl.constexpr,
        USE_CU: tl.constexpr,
        AUDIT: tl.constexpr,
        MASK: tl.constexpr,
    ):
        b = tl.program_id(0)
        h = tl.program_id(1)
        n = tl.load(lens + b).to(tl.int64)
        if USE_CU:
            q = (tl.load(cu + b + 1) - tl.load(cu + b)).to(tl.int64)
        else:
            q = n * 0 + q_const
        # first in-window key of the step's first query (position n - q, window_left = window - 1)
        ws = n - q + 1 - window
        ok = (ws > 0) & (q > 0)
        wsb = tl.maximum(ws, 0) // PAGE
        lead = ws - wsb * PAGE
        page = tl.load(table + b * table_stride + wsb, mask=ok, other=-1).to(tl.int64)
        ok = ok & (page >= 0)
        base = pool + tl.maximum(page, 0) * page_stride + h * head_stride
        lead_n = tl.where(ok, lead * ROW, 0)
        all_n = tl.where(ok, PAGE * ROW, 0)
        if AUDIT:
            span = all_n
        else:
            span = lead_n
        fixed = tl.zeros([BLOCK], dtype=tl.int32)
        inwin = tl.zeros([BLOCK], dtype=tl.int32)
        for start in range(0, PAGE * ROW, BLOCK):
            offs = start + tl.arange(0, BLOCK)
            m = offs < span
            x = tl.load(base + offs, mask=m, other=0)
            nonfinite = ((x & MASK) == MASK) & m
            fix = nonfinite & (offs < lead_n)
            tl.store(base + offs, tl.zeros([BLOCK], dtype=pool.dtype.element_ty), mask=fix)
            fixed += fix.to(tl.int32)
            if AUDIT:
                inwin += (nonfinite & (offs >= lead_n)).to(tl.int32)
        if AUDIT:
            f = tl.sum(fixed, axis=0).to(tl.int64)
            w = tl.sum(inwin, axis=0).to(tl.int64)
            tl.atomic_add(counts, f, mask=f > 0)
            tl.atomic_add(counts + 1, (f > 0).to(tl.int64), mask=f > 0)
            tl.atomic_add(counts + 2, w, mask=w > 0)
            tl.atomic_add(counts + 3, (w > 0).to(tl.int64), mask=w > 0)

    return kernel


def scrub_window_start(
    v_pages: torch.Tensor,
    v_table: torch.Tensor,
    kv_lens: torch.Tensor,
    batch_size: int,
    tokens_per_block: int,
    window: int,
    q_len: Optional[int] = None,
    cu_seqlens: Optional[torch.Tensor] = None,
    site: Optional[str] = "target_ws",
    key=None,
) -> None:
    """(``site=None``: no audit; the K pages go through the same call with the K page table.)

    Replace the non-finite V bytes of the rows BEFORE the window start in the page holding each sequence's first
    in-window key (``kv_lens[b] - q_b + 1 - window``, ``q_b`` = ``q_len`` or ``cu_seqlens[b + 1] - cu_seqlens[b]``) by
    0. Finite bytes are never written. ``v_pages`` ``[pages, kv_heads, tokens_per_block, head_dim]`` (rows of a head
    contiguous), ``v_table`` ``[batch, max_pages]`` (V page ids, unit last stride). Sequences shorter than the window
    write nothing.
    """
    if batch_size <= 0 or window <= 0:
        return
    if q_len is None and cu_seqlens is None:
        raise ValueError("window-start scrub needs q_len or cu_seqlens")
    heads, page, dim = v_pages.shape[1:]
    if page != tokens_per_block:
        raise ValueError(f"window-start scrub: page {page} != tokens_per_block {tokens_per_block}")
    if v_pages.stride(-1) != 1 or v_pages.stride(-2) != dim or v_table.stride(-1) != 1:
        raise ValueError("window-start scrub needs contiguous rows and a unit-stride page table")
    elt = v_pages.element_size()
    if not v_pages.is_cuda or elt not in _NONFINITE_MASK:
        _scrub_window_start_reference(
            v_pages, v_table, kv_lens, batch_size, tokens_per_block, window, q_len, cu_seqlens
        )
        return
    words = v_pages.view(torch.uint8 if elt == 1 else torch.int16)
    slot, report = (
        (None, False) if site is None else _gen_v_tail_audit_slot(site, key, v_pages.device, size=4)
    )
    _scrub_ws_kernel()[(batch_size, heads)](
        words,
        v_table,
        kv_lens,
        cu_seqlens if cu_seqlens is not None else kv_lens,
        slot["counts"] if slot is not None else kv_lens,
        v_table.stride(0),
        words.stride(0),
        words.stride(1),
        int(q_len) if q_len is not None else 0,
        int(window),
        PAGE=page,
        ROW=dim,
        BLOCK=min(triton_next_pow2(page * dim), 4096),
        USE_CU=cu_seqlens is not None,
        AUDIT=slot is not None,
        MASK=_NONFINITE_MASK[elt],
    )
    if report and not slot["mapped"]:
        slot["host"].copy_(slot["counts"], non_blocking=True)


def _scrub_window_start_reference(
    v_pages, v_table, kv_lens, batch_size, tokens_per_block, window, q_len, cu_seqlens
) -> None:
    """Torch twin of :func:`scrub_window_start` (CPU, unit tests)."""
    if v_pages.element_size() == 1:
        bits, mask = v_pages.view(torch.uint8), 0x7F
    else:
        bits, mask = v_pages.view(torch.int16), 0x7F80
    for b in range(batch_size):
        n = int(kv_lens[b])
        q = int(q_len) if q_len is not None else int(cu_seqlens[b + 1]) - int(cu_seqlens[b])
        ws = n - q + 1 - window
        if ws <= 0 or q <= 0:
            continue
        wsb, lead = ws // tokens_per_block, ws % tokens_per_block
        page = int(v_table[b, wsb])
        if lead == 0 or page < 0:
            continue
        rows = bits[page, :, :lead, :]
        rows.masked_fill_((rows & mask) == mask, 0)


def _install_flashinfer_mla_decode_tuning_config_cache() -> None:
    """Work around an autotuner cache pathology on flashinfer 0.6.15's MLA decode path.

    ``flashinfer.mla._core._build_mla_decode_tuning_config`` builds a fresh
    ``TuningConfig`` — with fresh initializer closures — on every
    ``trtllm_batch_decode_with_kv_cache_mla`` call. ``DynamicTensorSpec``'s
    custom ``__hash__`` skips ``tensor_initializers``, but its
    dataclass-generated ``__eq__`` compares them by value, so each call's
    config is hash-equal but eq-unequal to all previous ones: the
    ``lru_cache`` on ``AutoTuner._find_nearest_profile`` accumulates
    colliding keys up to the cache cap, and every autotuner cache probe on
    the MLA decode path then walks the entire collision chain in Python
    ``__eq__`` (tens of milliseconds per attention call, per layer).

    The workaround memoizes the config builder on the scalars that fully
    determine its output (kv-cache paging geometry, workspace size, runner
    set, head/rank dims, max_seq_len, device), so repeated calls reuse the
    same ``TuningConfig`` object. Cache hits then resolve through
    flashinfer's own unmodified hash/eq — no equality semantics change
    anywhere, and the scope is exactly the MLA decode path that exhibits the
    problem.

    MLA decode is the only path that needs this: every other ``TuningConfig``
    construction site in flashinfer 0.6.15 already reuses its config across
    calls (module-level constants in ``gemm``, instance-level configs in the
    cute-dsl MoE tuner, ``functools.cache``-wrapped builders in
    ``mla/_sparse_mla_sm120.py``), so those specs hit the autotuner caches by
    object identity and never accumulate collision chains. Memoizing the one
    per-call builder therefore covers the whole pathology; extending it to
    other ops would add nothing.

    The bug is upstream in flashinfer; the patch is applied only when a
    behavioral probe shows the hash/eq inconsistency and the builder still
    has the expected signature, so a fixed or refactored flashinfer release
    degrades this to a no-op.
    """
    try:
        import inspect

        from flashinfer.autotuner.autotuner import DynamicTensorSpec
        from flashinfer.mla import _core as _flashinfer_mla_core

        def _probe_spec() -> DynamicTensorSpec:
            return DynamicTensorSpec(
                input_idx=(0,),
                dim_idx=(0,),
                gen_tuning_buckets=(1,),
                map_to_tuning_buckets=_probe_spec,  # any stable callable
                tensor_initializers=[lambda shapes, dtype, device: None],
            )

        a, b = _probe_spec(), _probe_spec()
        if not (hash(a) == hash(b) and a != b):
            return  # flashinfer without the inconsistency; nothing to do

        orig_build = _flashinfer_mla_core._build_mla_decode_tuning_config
        if getattr(orig_build, "_trtllm_mla_tuning_config_cache", False):
            return  # already installed

        expected_params = (
            "kv_cache",
            "block_tables",
            "workspace_buffer",
            "runner_names",
            "q_len",
            "num_heads",
            "kv_lora_rank",
            "max_seq_len",
            "device",
        )
        signature = inspect.signature(orig_build)
        if tuple(signature.parameters) != expected_params:
            return  # builder was refactored; memo key may no longer be complete
        try:
            signature.bind(**dict.fromkeys(expected_params))
        except TypeError:
            return  # parameters went positional-only; the keyword call below would fail

        cache: dict = {}

        def _cached_build(
            kv_cache,
            block_tables,
            workspace_buffer,
            runner_names,
            q_len,
            num_heads,
            kv_lora_rank,
            max_seq_len,
            device,
        ):
            # Everything the builder (and _compute_mla_decode_buckets) reads
            # from its tensor arguments reduces to these scalars.
            key = (
                kv_cache.shape[0],  # num_pages, captured by init_block_tables
                kv_cache.shape[-2],  # page_size, feeds profile_seq_len
                block_tables.shape[-1],  # pages per sequence, feeds profile_seq_len
                workspace_buffer.numel() * workspace_buffer.element_size(),  # cute-dsl bucket cap
                tuple(runner_names),
                q_len,
                num_heads,
                kv_lora_rank,
                max_seq_len,
                device,
            )
            config = cache.get(key)
            if config is None:
                if len(cache) >= 256:  # backstop; a serving process sees a handful of keys
                    cache.clear()
                config = orig_build(
                    kv_cache=kv_cache,
                    block_tables=block_tables,
                    workspace_buffer=workspace_buffer,
                    runner_names=runner_names,
                    q_len=q_len,
                    num_heads=num_heads,
                    kv_lora_rank=kv_lora_rank,
                    max_seq_len=max_seq_len,
                    device=device,
                )
                cache[key] = config
            return config

        _cached_build._trtllm_mla_tuning_config_cache = True
        _flashinfer_mla_core._build_mla_decode_tuning_config = _cached_build
        logger.debug(
            "Memoized flashinfer _build_mla_decode_tuning_config "
            "(autotuner cache collision-chain workaround)."
        )
    except (ImportError, AttributeError, TypeError, ValueError):
        # A future flashinfer refactor (moved module, changed fields) must not
        # break attention; it just loses the workaround.
        # tensorrt_llm's logger.debug(*msg) takes no exc_info/kwargs.
        logger.debug("Skipping flashinfer MLA decode tuning-config cache workaround.")


if IS_FLASHINFER_AVAILABLE:
    _install_flashinfer_mla_decode_tuning_config_cache()


_MULTI_CTAS_KV_COUNTER_ALIGNMENT = 8


def _get_multi_ctas_kv_counter_size(
    num_heads: int,
    max_num_sequences: int,
    multi_processor_count: int,
) -> int:
    num_counters = max(num_heads * max_num_sequences, multi_processor_count)
    aligned_num_counters = (
        (num_counters + _MULTI_CTAS_KV_COUNTER_ALIGNMENT - 1)
        // _MULTI_CTAS_KV_COUNTER_ALIGNMENT
        * _MULTI_CTAS_KV_COUNTER_ALIGNMENT
    )
    return aligned_num_counters * torch.int32.itemsize


@lru_cache(maxsize=1)
def _decode_seqs_per_launch() -> int:
    """``TRTLLM_GEN_DECODE_SEQS_PER_LAUNCH``: at most this many sequences per decode FMHA launch.

    Off (0) by default. The trtllm-gen generation kernel splits each sequence's KV over
    ``SMs / (CTAs of one split)`` CTAs, so at large batches every sequence gets one CTA and
    the launch lasts as long as one CTA streaming the longest sequence. Launching the batch
    in groups of at most N sequences gives each group's sequences proportionally more KV splits.
    """
    value = os.environ.get("TRTLLM_GEN_DECODE_SEQS_PER_LAUNCH", "0").strip()
    try:
        return max(0, int(value))
    except ValueError:
        raise ValueError(
            f"TRTLLM_GEN_DECODE_SEQS_PER_LAUNCH must be an integer, got {value!r}"
        ) from None


def _decode_launch_groups(
    batch_size: int,
    q_len_per_req: Optional[int],
    num_query_rows: int,
    num_output_rows: int,
    window_left: int,
) -> Optional[List[Tuple[int, int]]]:
    """Near-equal ``[first, last)`` sequence ranges for grouped decode launches, or None.

    Only unwindowed attention is grouped (a sliding window bounds every sequence's KV). Grouping
    needs a fixed number of query rows per sequence that covers the query and output tensors
    exactly; otherwise (or when off, or the batch fits in one group) it returns None.
    """
    limit = _decode_seqs_per_launch()
    if (
        limit < 2
        or window_left >= 0
        or batch_size <= limit
        or not q_len_per_req
        or num_query_rows != batch_size * q_len_per_req
        or num_output_rows != num_query_rows
    ):
        return None
    num_groups = -(-batch_size // limit)
    bounds = [batch_size * g // num_groups for g in range(num_groups + 1)]
    return list(zip(bounds[:-1], bounds[1:]))


# Full-attention decode KV splits. The trtllm-gen generation kernel splits each sequence's KV over
# smCount / (batch x kvHeads) CTAs, one per SM, which suits a batch of equal lengths; at long
# context the launch lasts as long as the CTA streaming the longest sequence. Reporting k x the SM
# count gives every sequence ~k x more splits in k waves. Each CTA has a fixed cost, so k follows
# the batch and the KV heads per rank: ~36 x sqrt(kvHeads) CTAs per sequence in whole waves
# (fitted on GB300 for Muse Spark Open decode at 1M context, head dim 64).
_DECODE_SM_SCALE_MAX = 8
_DECODE_CTAS_PER_SEQ = 36  # per sqrt(KV heads on the rank)
# The partial O (16-bit) and softmax stats of up to smCount' CTAs, at most 128 query rows each,
# are carved from the FMHA workspace: smCount' x 128 x (2 x headDimV + 8) bytes.
_DECODE_PARTIAL_ROWS_PER_CTA = 128
# The module whose ``get_device_sm_count`` a split launch swaps; captured before any caller can
# replace ``flashinfer`` for a call.
_FLASHINFER_DECODE = flashinfer.decode if IS_FLASHINFER_AVAILABLE else None


@lru_cache(maxsize=1)
def _decode_sm_scale_override() -> Optional[int]:
    """``TRTLLM_GEN_DECODE_SM_SCALE``: one k for every full-attention decode launch.

    Unset or ``auto`` (default) picks k per launch in :func:`_decode_sm_scale`; ``1`` keeps the
    kernel's own split.
    """
    value = os.environ.get("TRTLLM_GEN_DECODE_SM_SCALE", "auto").strip().lower()
    if value in ("", "auto"):
        return None
    try:
        return int(value)
    except ValueError:
        raise ValueError(
            f"TRTLLM_GEN_DECODE_SM_SCALE must be 'auto' or an integer, got {value!r}"
        ) from None


def _decode_sm_scale(
    batch_size: int,
    num_kv_heads: int,
    head_dim_v: int,
    sm_count: int,
    workspace_bytes: int,
    window_left: int,
) -> int:
    """k such that one decode launch reports k x ``sm_count`` SMs to the trtllm-gen kernel.

    Only unwindowed attention is split further (a sliding window bounds every sequence's KV), and
    k is capped so that the partial results of k x ``sm_count`` CTAs fit in ``workspace_bytes``.
    """
    if window_left >= 0:
        return 1
    k = _decode_sm_scale_override()
    if k is None:
        k = math.ceil(_DECODE_CTAS_PER_SEQ * batch_size * math.sqrt(num_kv_heads) / sm_count)
    cap = workspace_bytes // (sm_count * _DECODE_PARTIAL_ROWS_PER_CTA * (2 * head_dim_v + 8))
    return max(1, min(_DECODE_SM_SCALE_MAX, cap, k))


def _trtllm_gen_decode(sm_scale: int, **kwargs) -> None:
    """flashinfer's trtllm-gen decode FMHA with ``sm_scale`` x the SM count reported to it.

    flashinfer's decode takes no SM count: it reads ``get_device_sm_count`` from its module, which
    is swapped for the call. When another caller has replaced ``flashinfer`` for this call (the
    modeling_v2 decode stand-ins), that caller's SM count stands.
    """
    decode = flashinfer.decode
    if sm_scale <= 1 or decode is not _FLASHINFER_DECODE:
        decode.trtllm_batch_decode_with_kv_cache(**kwargs)
        return
    real = decode.get_device_sm_count
    decode.get_device_sm_count = lambda device: sm_scale * real(device)
    try:
        decode.trtllm_batch_decode_with_kv_cache(**kwargs)
    finally:
        decode.get_device_sm_count = real


def _get_bmm1_scale_log2(bmm1_scale: torch.Tensor) -> torch.Tensor:
    if bmm1_scale.numel() < 2:
        raise RuntimeError("trtllm-gen bmm1_scale workspace must contain raw and log2 scales.")
    return bmm1_scale.narrow(0, 1, 1)


@lru_cache(maxsize=128)
def _get_generation_workspace_layout(
    dtype: torch.dtype,
    batch_beam: int,
    num_tokens: int,
    num_heads: int,
    head_size: int,
    num_kv_heads: int,
    rotary_embedding_dim: int,
) -> dict[str, int]:
    return thop.get_trtllm_gen_generation_workspace_layout(
        dtype,
        batch_beam,
        num_tokens,
        num_heads,
        head_size,
        rotary_embedding_dim,
        num_kv_heads,
    )


@lru_cache(maxsize=128)
def _get_generation_workspace_size(
    dtype: torch.dtype,
    max_num_seq: int,
    max_num_tokens: int,
    num_heads: int,
    head_size: int,
    num_kv_heads: int,
    rotary_embedding_dim: int,
) -> int:
    if max_num_tokens == 0:
        return 0
    if num_kv_heads <= 0:
        num_kv_heads = num_heads
    layout = _get_generation_workspace_layout(
        dtype,
        max_num_seq,
        max_num_tokens,
        num_heads,
        head_size,
        num_kv_heads,
        rotary_embedding_dim,
    )
    return int(layout["total_size"])


@lru_cache(maxsize=128)
def _get_workspace_size(
    dtype: torch.dtype,
    num_tokens: int,
    num_gen_tokens: int,
    num_heads: int,
    num_kv_heads: int,
    head_size: int,
    max_num_requests: int,
    rotary_embedding_dim: int,
    fp8_context_fmha: bool,
) -> int:
    context_size = get_trtllm_gen_context_workspace_size(
        dtype,
        max_num_requests,
        num_tokens,
        num_heads,
        head_size,
        rotary_embedding_dim,
        fp8_context_fmha,
    )
    generation_size = _get_generation_workspace_size(
        dtype,
        max_num_requests,
        num_gen_tokens,
        num_heads,
        head_size,
        num_kv_heads,
        rotary_embedding_dim,
    )
    return max(context_size, generation_size)


class FlashInferTrtllmGenFmha(PhasedFmha):
    """
    An attention backend using pure trtllm-gen kernels from flashinfer.
    """

    # Default KV layout for flashinfer
    # HND = [max_num_pages, kv_factor, num_kv_heads, page_size, head_dim]
    DEFAULT_KV_LAYOUT = "HND"
    # Keep shared paged indices disabled to match the current TensorRT-LLM
    # block-table layout used by the fused preprocessing path.
    USE_SHARED_PAGED_KV_IDX = False

    # Supported data types
    SUPPORTED_INPUT_DTYPES = {torch.float16, torch.bfloat16, torch.float8_e4m3fn}
    SUPPORTED_KV_CACHE_DTYPES = {DataType.HALF, DataType.BF16, DataType.FP8, DataType.NVFP4}
    SUPPORTED_OUT_DTYPES = {torch.float16, torch.bfloat16, torch.float8_e4m3fn}

    # Supported Q:KV:O dtype combinations for trtllm-gen kernels
    # Format: (q_dtype: torch.dtype, kv_dtype: DataType, o_dtype: torch.dtype)
    SUPPORTED_DTYPE_COMBOS_CONTEXT = {
        (torch.float8_e4m3fn, DataType.FP8, torch.float8_e4m3fn),
        (torch.float16, DataType.HALF, torch.float16),
        (torch.bfloat16, DataType.BF16, torch.bfloat16),
        (torch.float8_e4m3fn, DataType.FP8, torch.float16),
        (torch.float8_e4m3fn, DataType.FP8, torch.bfloat16),
        # e4m3:nvfp4:*
        (torch.float8_e4m3fn, DataType.NVFP4, torch.float8_e4m3fn),
        (torch.float8_e4m3fn, DataType.NVFP4, torch.float16),
        (torch.float8_e4m3fn, DataType.NVFP4, torch.bfloat16),
    }
    SUPPORTED_DTYPE_COMBOS_GENERATION = {
        (torch.float8_e4m3fn, DataType.FP8, torch.float8_e4m3fn),
        (torch.float16, DataType.HALF, torch.float16),
        (torch.bfloat16, DataType.BF16, torch.bfloat16),
        (torch.float8_e4m3fn, DataType.FP8, torch.float16),
        (torch.float8_e4m3fn, DataType.FP8, torch.bfloat16),
        (torch.bfloat16, DataType.FP8, torch.bfloat16),
        (torch.float16, DataType.FP8, torch.float16),
        # e4m3:nvfp4:*
        (torch.float8_e4m3fn, DataType.NVFP4, torch.float8_e4m3fn),
        (torch.float8_e4m3fn, DataType.NVFP4, torch.float16),
        (torch.float8_e4m3fn, DataType.NVFP4, torch.bfloat16),
    }

    # 96 is excluded because trtllm-gen does not ship context kernels for it.
    UNSUPPORTED_HEAD_SIZES_CONTEXT = {72, 80, 96}
    MAX_HEADS_RATIO_GENERATION = 32
    MIN_TOKENS_PER_BLOCK = 8
    SUPPORTED_TOKENS_PER_BLOCK = {16, 32, 64}
    # FlashInfer narrows key_cache.size(0) to int before constructing its TMA descriptor.
    MAX_NUM_PAGES_IN_MEM_POOL = (1 << 31) - 1
    SUPPORTED_MLA_GENERATION_HEAD_DIMS = {
        (320, 256),
        (576, 512),
    }
    # (headDimQk, headDimV, tokens_per_block) whose trtllm-gen MLA decode kernel is
    # slower than the thop.attention fallback, so this backend declines them.
    SLOWER_MLA_GENERATION_KERNELS = {
        (576, 512, 32),
    }

    def __init__(self, attn: "TrtllmAttention") -> None:
        super().__init__(attn)
        self._layout = self.DEFAULT_KV_LAYOUT
        # Read once so the hot path is not sensitive to later environment changes.
        self._enable_pdl = get_env_enable_pdl()

        # Lazily set on the first forward() call from the query device.
        self._multi_processor_count: Optional[int] = None
        self._multi_ctas_kv_counter_buffer: Optional[torch.Tensor] = None

    @classmethod
    def _is_available(cls, attn: "TrtllmAttention") -> bool:
        if not IS_FLASHINFER_AVAILABLE:
            logger.debug("FlashInfer TRTLLM-Gen FMHA is unavailable: flashinfer is not installed.")
            return False

        missing_ops = cls._missing_fused_nanobind_ops()
        if missing_ops:
            logger.debug(
                "FlashInfer TRTLLM-Gen FMHA is unavailable: missing fused "
                f"nanobind ops: {', '.join(missing_ops)}."
            )
            return False

        sm = get_sm_version()
        if sm not in (100, 103):
            logger.debug(
                f"FlashInfer TRTLLM-Gen FMHA is unavailable: requires SM100 or SM103, got SM{sm}."
            )
            return False

        has_skip_softmax = isinstance(attn.sparse_params, SkipSoftmaxParams)
        if has_skip_softmax:
            logger.debug(
                "FlashInfer TRTLLM-Gen FMHA is unavailable: skip-softmax attention is enabled."
            )
            return False

        if attn.num_heads <= 0 or attn.num_kv_heads <= 0:
            logger.debug(
                "FlashInfer TRTLLM-Gen FMHA is unavailable: "
                f"num_heads={attn.num_heads}, num_kv_heads={attn.num_kv_heads}."
            )
            return False

        if attn.num_heads % attn.num_kv_heads != 0:
            logger.debug(
                "FlashInfer TRTLLM-Gen FMHA is unavailable: "
                f"num_heads ({attn.num_heads}) must be divisible by "
                f"num_kv_heads ({attn.num_kv_heads})."
            )
            return False

        return True

    @property
    def layout(self) -> str:
        """KV cache layout."""
        return self._layout

    def _get_kv_scale_params(
        self,
        forward_args: AttentionForwardArgs,
        quant_mode: int,
    ) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
        kv_cache_quant_mode = QuantMode(quant_mode)
        kv_scale_orig_quant = forward_args.kv_scale_orig_quant
        kv_scale_quant_orig = forward_args.kv_scale_quant_orig
        if (
            not kv_cache_quant_mode.has_kv_cache_quant()
            or kv_scale_orig_quant is None
            or kv_scale_quant_orig is None
        ):
            return None, None

        if kv_cache_quant_mode.has_fp4_kv_cache():
            assert kv_scale_orig_quant.size(0) == 3, (
                f"kv_scale_orig_quant must have size(0)==3 for FP4, got {kv_scale_orig_quant.size(0)}"
            )
            assert kv_scale_quant_orig.size(0) == 3, (
                f"kv_scale_quant_orig must have size(0)==3 for FP4, got {kv_scale_quant_orig.size(0)}"
            )

        return kv_scale_orig_quant, kv_scale_quant_orig

    @staticmethod
    def _get_kv_cache_dtype(
        meta: "TrtllmAttentionMetadata",
    ) -> Optional[DataType]:
        kv_cache_manager = meta.kv_cache_manager
        if kv_cache_manager is not None:
            return kv_cache_manager.dtype
        return None

    @classmethod
    def _check_mla_generation_support(
        cls,
        head_size: int,
        tokens_per_block: int,
        kv_lora_rank: Optional[int],
        qk_rope_head_dim: Optional[int],
    ) -> Tuple[bool, str]:
        missing_params = [
            name
            for name, value in (
                ("kv_lora_rank", kv_lora_rank),
                ("qk_rope_head_dim", qk_rope_head_dim),
            )
            if value is None or value <= 0
        ]
        if missing_params:
            return (
                False,
                "[Generation][MLA] missing required MLA parameter(s): "
                f"{', '.join(missing_params)}.",
            )

        kv_rank = int(kv_lora_rank)
        qk_rope_dim = int(qk_rope_head_dim)
        head_dim_qk = kv_rank + qk_rope_dim
        head_dim_v = kv_rank
        if head_size != head_dim_qk:
            return (
                False,
                f"[Generation][MLA] head_size ({head_size}) that does not match "
                f"kv_lora_rank + qk_rope_head_dim ({head_dim_qk}).",
            )

        if (head_dim_qk, head_dim_v) not in cls.SUPPORTED_MLA_GENERATION_HEAD_DIMS:
            supported = sorted(cls.SUPPORTED_MLA_GENERATION_HEAD_DIMS)
            return (
                False,
                f"[Generation][MLA] head dimensions "
                f"headDimQk={head_dim_qk}, headDimV={head_dim_v}. Supported: {supported}.",
            )

        if (head_dim_qk, head_dim_v, tokens_per_block) in cls.SLOWER_MLA_GENERATION_KERNELS:
            return (
                False,
                f"[Generation][MLA] slower TRTLLM-GEN decode kernel for "
                f"headDimQk={head_dim_qk}, headDimV={head_dim_v}, "
                f"tokens_per_block={tokens_per_block}.",
            )

        return True, ""

    def _is_supported(
        self,
        q: torch.Tensor,
        k: Optional[torch.Tensor],
        v: Optional[torch.Tensor],
        metadata: "TrtllmAttentionMetadata",
        forward_args: AttentionForwardArgs,
        *,
        phase: Optional[FmhaPhase] = None,
    ) -> bool:
        supported, reason = self._is_supported_with_reason(
            q,
            k,
            v,
            self.attn,
            metadata,
            forward_args,
            phase=phase,
        )
        if not supported:
            logger.debug(f"FlashInfer trtllm-gen fmha library does not support request: {reason}")
        return supported

    def _is_supported_with_reason(
        self,
        q: torch.Tensor,
        k: Optional[torch.Tensor],
        v: Optional[torch.Tensor],
        attn: "TrtllmAttention",
        meta: "TrtllmAttentionMetadata",
        fwd: AttentionForwardArgs,
        *,
        phase: Optional[FmhaPhase] = None,
    ) -> Tuple[bool, str]:
        is_mla_enable = attn.is_mla_enable
        if phase is None:
            has_context_phase = fwd.attention_input_type != AttentionInputType.generation_only
            has_generation_phase = fwd.attention_input_type != AttentionInputType.context_only
        elif phase == FmhaPhase.CONTEXT:
            has_context_phase = True
            has_generation_phase = False
        elif phase == FmhaPhase.GENERATION:
            has_context_phase = False
            has_generation_phase = True
        else:
            return False, f"invalid FMHA phase: {phase}."

        has_fused_qkv = False
        has_q_only = False
        if not is_mla_enable and not meta.is_cross:
            q_hidden_size = attn.num_heads * attn.head_dim
            qkv_hidden_size = q_hidden_size + 2 * attn.num_kv_heads * attn.head_dim
            has_fused_qkv = (
                fwd.is_fused_qkv and k is None and v is None and q.size(-1) == qkv_hidden_size
            )
            has_q_only = (
                not fwd.is_fused_qkv
                and not fwd.update_kv_cache
                and k is None
                and v is None
                and q.size(-1) == q_hidden_size
            )

        kv_cache_dtype = self._get_kv_cache_dtype(meta)
        # FP8/NVFP4 KV caches use a low-precision context kernel even when the
        # projection output is FP16/BF16, so the FP16/BF16 fallbacks do not apply.
        has_low_precision_kv_cache = kv_cache_dtype in (DataType.FP8, DataType.NVFP4)

        if (
            phase in (None, FmhaPhase.CONTEXT)
            and not has_low_precision_kv_cache
            and q.dtype == torch.bfloat16
            and 0 < meta.num_contexts <= 4
            and attn.head_dim != 512
            and not has_q_only
            and meta.num_generations == 0
        ):
            # NVBug 6579626: the per-layer host overhead of the FlashInfer
            # TRTLLM-Gen context path regresses TTFT for small BF16 batches.
            # Let the FMHA selector choose the fallback implementation. H512
            # and Q-only cached-KV requests cannot use that fallback.
            # Keep mixed batches on FlashInfer: the monolithic fallback also
            # switches decoding to C++ kernels that generation-only warmup
            # does not cover, causing first-use JIT stalls (NVBug 6716104).
            return False, (
                "small-batch BF16 context attention uses the fallback FMHA for "
                "performance because the FlashInfer TRTLLM-Gen context path "
                "regresses TTFT due to per-layer host overhead."
            )

        sparse_params = attn.sparse_params
        has_skip_softmax = sparse_params is not None and sparse_params.algorithm == "skip_softmax"
        has_sparse_attention = sparse_params is not None and not has_skip_softmax
        if fwd.enable_dsv4_epilogue_fusion:
            return False, "trtllm-gen does not support DSv4 epilogue fusion."
        if (
            fwd.sage_attn_num_elts_per_blk_q > 0
            or fwd.sage_attn_num_elts_per_blk_k > 0
            or fwd.sage_attn_num_elts_per_blk_v > 0
        ):
            return False, "sage attention."
        if meta.helix_position_offsets is not None:
            return False, "helix parallelism."
        sparse_kv_indices = fwd.sparse_runtime_params.sparse_kv_indices
        sparse_attn_indices = fwd.sparse_runtime_params.sparse_attn_indices
        if (
            (sparse_kv_indices is not None and sparse_kv_indices.numel() > 0)
            or (sparse_attn_indices is not None and sparse_attn_indices.numel() > 0)
            or meta.num_sparse_topk > 0
            or has_sparse_attention
        ):
            return False, "sparse attention."
        if has_skip_softmax:
            return False, "skip-softmax attention."
        if fwd.relative_attention_bias is not None:
            return False, "relative attention bias."
        if meta.use_spec_decoding and meta.is_spec_dec_tree:
            return False, "spec-dec tree/custom masks."
        if is_mla_enable and has_context_phase:
            return False, "MLA context attention."

        if meta.kv_cache_block_offsets is None:
            return False, "non-paged KV cache; paged KV cache is required."

        num_pages_in_mem_pool = self._get_total_num_blocks(meta)
        if num_pages_in_mem_pool > self.MAX_NUM_PAGES_IN_MEM_POOL:
            return False, (
                f"more than {self.MAX_NUM_PAGES_IN_MEM_POOL} flattened KV-cache "
                f"pages, but this pool requires {num_pages_in_mem_pool}."
            )

        output = fwd.output
        if output is None:
            return False, "a missing output tensor; output is required."

        tokens_per_block = meta.tokens_per_block
        if tokens_per_block is None:
            tokens_per_block = 0

        if not is_mla_enable and not meta.is_cross:
            if not has_fused_qkv and not has_q_only:
                return False, "self attention requires fused QKV or Q-only cached-KV input."
            if has_q_only and q.dtype == torch.float8_e4m3fn:
                return False, "Q-only cached-KV preprocessing supports FP16 or BF16 input."

        q_dtype = q.dtype
        o_dtype = output.dtype

        if q_dtype not in self.SUPPORTED_INPUT_DTYPES:
            return False, f"input dtype {q_dtype}. Supported: FP16, BF16, FP8 (E4M3)."

        if kv_cache_dtype is None:
            kv_cache_dtype = torch_dtype_to_binding(q_dtype)
        if meta.is_cross:
            if kv_cache_dtype == DataType.NVFP4:
                return False, "cross attention with NVFP4 KV cache."
            if is_mla_enable:
                return False, "cross attention with MLA."
            if meta.is_spec_decoding_enabled or meta.use_spec_decoding:
                return False, "cross attention with speculative decoding."
            if fwd.update_kv_cache and fwd.cross_kv is None:
                return False, "cross attention with a missing cross_kv when update_kv_cache=True."

        is_fp8_out = output.dtype == torch.float8_e4m3fn
        is_fp4_out = output.dtype == torch.uint8
        has_fp8_kv = kv_cache_dtype == DataType.FP8
        has_fp4_kv = kv_cache_dtype == DataType.NVFP4
        fp8_context_fmha = (
            is_fp8_out or is_fp4_out or has_fp4_kv or (has_fp8_kv and has_context_phase)
        )
        if has_fp4_kv or fp8_context_fmha:
            q_dtype = torch.float8_e4m3fn

        if kv_cache_dtype not in self.SUPPORTED_KV_CACHE_DTYPES:
            return False, f"KV cache dtype {kv_cache_dtype}. Supported: FP16, BF16, FP8, NVFP4."
        if o_dtype not in self.SUPPORTED_OUT_DTYPES:
            return False, f"output dtype {o_dtype}. Supported: FP16, BF16, FP8."

        has_alibi = attn.position_embedding_type in (4, 5)
        check_context_phase = has_context_phase and not is_mla_enable
        if check_context_phase:
            if attn.head_dim in self.UNSUPPORTED_HEAD_SIZES_CONTEXT:
                return False, f"[Context] head size {attn.head_dim}."
            try:
                if AttentionMaskType(fwd.mask_type) == AttentionMaskType.custom_mask:
                    return False, "[Context] custom mask."
            except ValueError:
                return False, f"[Context] invalid mask_type: {fwd.mask_type}."
            if has_alibi:
                return False, "[Context] ALiBi."
            if (q_dtype, kv_cache_dtype, o_dtype) not in self.SUPPORTED_DTYPE_COMBOS_CONTEXT:
                return False, (
                    f"[Context] dtype combination: Q={q_dtype}, KV={kv_cache_dtype}, O={o_dtype}."
                )

        if has_generation_phase:
            if meta.beam_width != 1 and not meta.is_cross:
                return False, (
                    f"[Generation] beam search (beam_width={meta.beam_width}); must be 1."
                )
            sink_token_length = 0
            if sink_token_length != 0:
                return False, (
                    f"[Generation] StreamingLLM (sink_token_length={sink_token_length})."
                )
            if tokens_per_block < self.MIN_TOKENS_PER_BLOCK:
                return False, (
                    f"[Generation] tokens_per_block ({tokens_per_block}); "
                    f"must be >= {self.MIN_TOKENS_PER_BLOCK}."
                )
            heads_ratio = attn.num_heads // attn.num_kv_heads
            if not is_mla_enable and heads_ratio > self.MAX_HEADS_RATIO_GENERATION:
                return False, (
                    f"[Generation] heads ratio ({heads_ratio}) exceeding maximum "
                    f"({self.MAX_HEADS_RATIO_GENERATION})."
                )
            if has_alibi:
                return False, "[Generation] ALiBi."
            if (q_dtype, kv_cache_dtype, o_dtype) not in self.SUPPORTED_DTYPE_COMBOS_GENERATION:
                return False, (
                    f"[Generation] dtype combination: "
                    f"Q={q_dtype}, KV={kv_cache_dtype}, O={o_dtype}."
                )
            if is_mla_enable:
                supported, reason = self._check_mla_generation_support(
                    head_size=attn.head_dim,
                    tokens_per_block=tokens_per_block,
                    kv_lora_rank=attn.kv_lora_rank,
                    qk_rope_head_dim=attn.qk_rope_head_dim,
                )
                if not supported:
                    return False, reason

        if tokens_per_block <= 0:
            return False, f"non-positive tokens_per_block ({tokens_per_block})."
        if tokens_per_block & (tokens_per_block - 1) != 0:
            return False, f"tokens_per_block ({tokens_per_block}) that is not a power of 2."
        # A KV cache manager may allow extra page sizes, e.g. MiniMax-M3 adds 128.
        supported_tokens_per_block = self.SUPPORTED_TOKENS_PER_BLOCK | set(
            getattr(meta.kv_cache_manager, "trtllm_gen_extra_tokens_per_block", ())
        )
        if tokens_per_block not in supported_tokens_per_block:
            supported = sorted(supported_tokens_per_block)
            return False, f"tokens_per_block ({tokens_per_block}). Supported: {supported}."

        return True, ""

    def _get_multi_processor_count(self, device: torch.device) -> int:
        device = torch.device(device)
        if device.type != "cuda":
            raise RuntimeError("trtllm-gen requires CUDA tensors.")
        device_index = device.index
        if device_index is None:
            device_index = torch.cuda.current_device()
        return get_multi_processor_count_for_device(device_index)

    def _use_fp8_context_fmha(
        self,
        output: torch.Tensor,
        attention_input_type: AttentionInputType,
    ) -> bool:
        kv_cache_quant_mode = QuantMode(self.attn.quant_mode)
        return (
            output.dtype == torch.float8_e4m3fn
            or output.dtype == torch.uint8
            or kv_cache_quant_mode.has_fp4_kv_cache()
            or (
                kv_cache_quant_mode.has_fp8_kv_cache()
                and attention_input_type != AttentionInputType.generation_only
            )
        )

    def prepare_workspace(
        self,
        q: torch.Tensor,
        k: Optional[torch.Tensor],
        v: Optional[torch.Tensor],
        metadata: "TrtllmAttentionMetadata",
        forward_args: AttentionForwardArgs,
        workspace: torch.Tensor,
    ) -> None:
        attn = self.attn
        # Lazily cache the SM count from the first query tensor's device.
        if self._multi_processor_count is None:
            self._multi_processor_count = self._get_multi_processor_count(q.device)

        # One counter per head per decoder sequence; beam search expands each
        # request into ``beam_width`` sequences. Full-attention decode launches may
        # report up to _DECODE_SM_SCALE_MAX x the SM count (see _decode_sm_scale).
        required_counter_size = _get_multi_ctas_kv_counter_size(
            attn.num_heads,
            metadata.max_num_sequences or metadata.max_num_requests,
            self._multi_processor_count * _DECODE_SM_SCALE_MAX,
        )
        counter_buffer = self._multi_ctas_kv_counter_buffer
        if (
            counter_buffer is None
            or counter_buffer.device != q.device
            or counter_buffer.numel() * counter_buffer.element_size() < required_counter_size
        ):
            if metadata.is_cuda_graph and torch.cuda.is_current_stream_capturing():
                raise RuntimeError(
                    "The trtllm-gen multi-CTA KV counter buffer must be allocated "
                    "before CUDA graph capture."
                )
            self._multi_ctas_kv_counter_buffer = torch.zeros(
                required_counter_size,
                dtype=torch.uint8,
                device=q.device,
            )

        num_tokens = q.size(0)
        attention_input_type = forward_args.attention_input_type
        is_gen_only = attention_input_type == AttentionInputType.generation_only
        num_gen_tokens = num_tokens if is_gen_only else num_tokens - metadata.num_ctx_tokens
        output = forward_args.output
        if output is None:
            raise RuntimeError(f"{type(self).__name__} requires output.")
        fp8_context_fmha = self._use_fp8_context_fmha(output, attention_input_type)

        workspace_max_tokens = max(num_tokens, metadata.max_context_length)
        workspace_max_gen_tokens = max(num_gen_tokens, metadata.max_num_requests)
        required_workspace_size = _get_workspace_size(
            dtype=q.dtype,
            num_tokens=workspace_max_tokens,
            num_gen_tokens=workspace_max_gen_tokens,
            num_heads=attn.num_heads,
            num_kv_heads=attn.num_kv_heads,
            head_size=attn.head_dim,
            max_num_requests=metadata.max_num_requests,
            rotary_embedding_dim=attn.rope_dim,
            fp8_context_fmha=fp8_context_fmha,
        )

        current_workspace_size = workspace.numel() * workspace.element_size()
        if current_workspace_size < required_workspace_size:
            if metadata.is_cuda_graph and torch.cuda.is_current_stream_capturing():
                raise RuntimeError(
                    "Attention CUDA graph workspace is smaller than the "
                    "required size for trtllm-gen."
                )
            required_workspace_numel = math.ceil(required_workspace_size / workspace.element_size())
            workspace.resize_((required_workspace_numel,))

    def _get_multi_ctas_kv_counter_buffer(self) -> torch.Tensor:
        counter_buffer = self._multi_ctas_kv_counter_buffer
        if counter_buffer is None:
            raise RuntimeError("The trtllm-gen multi-CTA KV counter buffer is not initialized.")
        return counter_buffer

    @staticmethod
    def _compute_window_left(
        cyclic_attention_window_size: int,
        max_kv_length: int,
        attention_chunk_size: int,
    ) -> int:
        """Compute flashinfer window_left with TRTLLM semantics alignment.

        TRTLLM's attention_window_size is exclusive, while flashinfer's
        window_left is inclusive. Keep the same user-visible behavior by
        subtracting 1 when sliding-window attention is enabled.
        """
        if attention_chunk_size != 0 and cyclic_attention_window_size < max_kv_length:
            raise ValueError(
                "Chunked-attention and sliding-window-attention should not "
                "be enabled at the same time."
            )
        if 0 < cyclic_attention_window_size < max_kv_length:
            return cyclic_attention_window_size - 1
        return -1

    @staticmethod
    def _missing_fused_nanobind_ops() -> List[str]:
        required_ops = (
            "get_trtllm_gen_context_workspace_layout",
            "get_trtllm_gen_generation_workspace_layout",
            "trtllm_gen_context_preprocess",
            "trtllm_gen_context_postprocess",
            "trtllm_gen_generation_preprocess",
            "build_trtllm_gen_kv_cache_metadata",
        )
        return [op for op in required_ops if not hasattr(thop, op)]

    def run_context(
        self,
        params: FmhaParams,
    ) -> None:
        attention_input = params.qkv_input if params.qkv_input is not None else params.query_input
        if attention_input is None:
            raise RuntimeError("trtllm-gen context requires QKV or query input.")
        attn = params.attn
        meta = params.meta
        fwd = params.fwd
        rope_params = attn.rope_params
        bmm1_scale_static = get_bmm1_scale(attn)
        attention_chunk_size = get_attention_chunk_size(attn)
        output = fwd.output
        fp8_context_fmha = self._use_fp8_context_fmha(output, fwd.attention_input_type)
        (
            q_processed,
            kv_pool,
            block_tables,
            kv_scale_pool,
            bmm1_scale,
            bmm2_scale,
            fmha_workspace,
            cu_q_seqlens,
            cu_kv_seqlens,
            max_q_len,
            max_kv_len,
            window_left,
        ) = thop.trtllm_gen_context_preprocess(
            attention_input,  # qkv_input (also accepts Q-only input for cached KV)
            params.workspace,  # workspace
            params.sequence_lengths,  # sequence_lengths
            params.context_lengths,  # context_lengths
            meta.kv_cache_block_offsets,  # kv_cache_block_offsets
            meta.host_kv_cache_pool_pointers,  # host_kv_cache_pool_pointers
            meta.host_kv_cache_pool_mapping,  # host_kv_cache_pool_mapping
            fwd.kv_scale_orig_quant,  # kv_scale_orig_quant
            fwd.kv_scale_quant_orig,  # kv_scale_quant_orig
            fwd.out_scale,  # attention_output_orig_quant
            attn.rotary_inv_freq,  # rotary_inv_freq
            attn.rotary_cos_sin,  # rotary_cos_sin
            fwd.mrope_rotary_cos_sin,  # mrope_rotary_cos_sin
            attn.local_layer_idx,  # layer_idx
            attn.num_heads,  # num_heads
            attn.num_kv_heads,  # num_kv_heads
            attn.head_dim,  # head_size
            params.tokens_per_block,  # tokens_per_block
            fwd.mask_type,  # mask_type
            attn.quant_mode,  # kv_cache_quant_mode
            params.max_attention_window_size,  # max_attention_window_size
            params.cyclic_attention_window_size,  # cyclic_attention_window_size
            params.num_tokens,  # num_tokens
            params.batch_size,  # batch_size
            params.input_seq_length,  # input_seq_length
            params.max_past_kv_length,  # max_past_kv_length
            rope_params.dim,  # rotary_embedding_dim
            rope_params.theta,  # rotary_embedding_base
            int(rope_params.scale_type),  # rotary_embedding_scale_type
            rope_params.scale,  # rotary_embedding_scale
            rope_params.max_positions,  # rotary_embedding_max_positions
            attn.position_embedding_type,  # position_embedding_type
            bmm1_scale_static,  # bmm1_scale
            1.0,  # bmm2_scale
            attention_chunk_size,  # attention_chunk_size
            fp8_context_fmha,  # fp8_context_fmha
            meta.use_paged_context_fmha,  # paged_context_fmha
            attn.is_mla_enable,  # is_mla_enable
            self._multi_processor_count,  # multi_processor_count
            params.total_num_blocks,  # total_num_blocks
            params.kv_factor,  # kv_factor
            True,  # need_build_kv_cache_metadata
            fwd.cross_kv,  # cross_kv
            params.is_cross,  # is_cross
        )

        has_fp4_kv = QuantMode(attn.quant_mode).has_fp4_kv_cache()
        if has_fp4_kv and kv_scale_pool is None:
            raise RuntimeError("trtllm-gen FP4 KV cache requires KV scale pool.")
        if has_fp4_kv or fp8_context_fmha:
            q_processed = (
                q_processed.view(torch.uint8)
                .flatten()[: params.num_tokens * attn.num_heads * attn.head_dim]
                .view(torch.float8_e4m3fn)
                .view(params.num_tokens, attn.num_heads, attn.head_dim)
            )
        ctx_bmm1_scale = bmm1_scale_static
        if fp8_context_fmha and bmm1_scale is not None:
            ctx_bmm1_scale = bmm1_scale.narrow(0, 0, 1)
        ctx_bmm2_scale = bmm2_scale if fp8_context_fmha and bmm2_scale is not None else 1.0
        causal = (
            False
            if params.is_cross
            else AttentionMaskType(fwd.mask_type) == AttentionMaskType.causal
        )
        if (
            _FP8_CTX_ZERO_V_TAIL
            and not params.is_cross
            and kv_pool is not None
            and kv_pool.element_size() == 1
            and not has_fp4_kv
        ):
            (_zero_context_v_tails_fused if _FP8_CTX_ZERO_V_TAIL_FUSED else _zero_context_v_tails)(
                kv_pool,
                block_tables,
                params.sequence_lengths,
                params.batch_size,
                params.tokens_per_block,
            )
        # TRTLLM_MULTI_INSTANCE_CONTEXT_FMHA=1 (off by default): a full-attention context call the
        # multi-instance context FMHA serves runs there; every other call runs flashinfer's below.
        ran_multi_instance = _multi_instance_context.requested() and (
            _multi_instance_context.maybe_run_context(
                params,
                q_processed,
                kv_pool,
                block_tables,
                bmm1_scale,
                bmm2_scale,
                cu_q_seqlens,
                window_left,
                fp8_context_fmha,
                attention_chunk_size,
                causal,
                self._multi_processor_count,
            )
        )
        if not ran_multi_instance:
            flashinfer.prefill.trtllm_batch_context_with_kv_cache(
                query=q_processed,
                kv_cache=(kv_pool, kv_pool),
                workspace_buffer=fmha_workspace,
                block_tables=block_tables,
                seq_lens=params.sequence_lengths,
                max_q_len=max_q_len,
                max_kv_len=max_kv_len,
                bmm1_scale=ctx_bmm1_scale,
                bmm2_scale=ctx_bmm2_scale,
                batch_size=params.batch_size,
                cum_seq_lens_q=cu_q_seqlens,
                cum_seq_lens_kv=cu_kv_seqlens,
                window_left=window_left,
                out=params.output,
                kv_layout=self._layout,
                enable_pdl=self._enable_pdl,
                sinks=fwd.attention_sinks,
                kv_cache_sf=(kv_scale_pool, kv_scale_pool) if kv_scale_pool is not None else None,
                uses_shared_paged_kv_idx=self.USE_SHARED_PAGED_KV_IDX,
                causal=causal,
                multi_ctas_kv_counter_buffer=self._get_multi_ctas_kv_counter_buffer(),
            )

        if params.is_cross:
            return

        thop.trtllm_gen_context_postprocess(
            attention_input,  # qkv_input
            params.workspace,  # workspace
            params.sequence_lengths,  # sequence_lengths
            params.context_lengths,  # context_lengths
            meta.kv_cache_block_offsets,  # kv_cache_block_offsets
            meta.host_kv_cache_pool_pointers,  # host_kv_cache_pool_pointers
            meta.host_kv_cache_pool_mapping,  # host_kv_cache_pool_mapping
            fwd.kv_scale_orig_quant,  # kv_scale_orig_quant
            fwd.kv_scale_quant_orig,  # kv_scale_quant_orig
            fwd.out_scale,  # attention_output_orig_quant
            attn.rotary_cos_sin,  # rotary_cos_sin
            fwd.mrope_rotary_cos_sin,  # mrope_rotary_cos_sin
            attn.local_layer_idx,  # layer_idx
            attn.num_heads,  # num_heads
            attn.num_kv_heads,  # num_kv_heads
            attn.head_dim,  # head_size
            params.tokens_per_block,  # tokens_per_block
            fwd.mask_type,  # mask_type
            attn.quant_mode,  # kv_cache_quant_mode
            params.max_attention_window_size,  # max_attention_window_size
            params.cyclic_attention_window_size,  # cyclic_attention_window_size
            params.num_tokens,  # num_tokens
            params.batch_size,  # batch_size
            params.input_seq_length,  # input_seq_length
            params.max_past_kv_length,  # max_past_kv_length
            rope_params.dim,  # rotary_embedding_dim
            rope_params.theta,  # rotary_embedding_base
            int(rope_params.scale_type),  # rotary_embedding_scale_type
            rope_params.scale,  # rotary_embedding_scale
            rope_params.max_positions,  # rotary_embedding_max_positions
            attn.position_embedding_type,  # position_embedding_type
            bmm1_scale_static,  # bmm1_scale
            fp8_context_fmha,  # fp8_context_fmha
            meta.use_paged_context_fmha,  # paged_context_fmha
            attn.is_mla_enable,  # is_mla_enable
            attention_chunk_size,  # attention_chunk_size
            self._multi_processor_count,  # multi_processor_count
        )

    def run_generation(
        self,
        params: FmhaParams,
    ) -> None:
        attention_input = params.qkv_input if params.qkv_input is not None else params.query_input
        if attention_input is None:
            raise RuntimeError("trtllm-gen generation requires QKV or query input.")
        attn = params.attn
        meta = params.meta
        fwd = params.fwd
        rope_params = attn.rope_params
        bmm1_scale_static = get_bmm1_scale(attn)
        attention_chunk_size = get_attention_chunk_size(attn)
        output = fwd.output
        fp8_context_fmha = self._use_fp8_context_fmha(output, fwd.attention_input_type)
        batch_beam = params.batch_size
        (
            q_processed,
            kv_pool,
            block_tables,
            kv_scale_pool,
            bmm1_scale,
            bmm2_scale,
            fmha_workspace,
            cu_seqlens,
            max_q_len,
            max_kv_len,
            window_left,
            is_multi_token_gen,
        ) = thop.trtllm_gen_generation_preprocess(
            attention_input,  # qkv_input (also accepts Q-only input for cached KV)
            params.workspace,  # workspace
            params.sequence_lengths,  # sequence_lengths
            params.spec_decoding_generation_lengths,  # spec_decoding_generation_lengths
            params.spec_decoding_position_offsets,  # spec_decoding_position_offsets
            meta.kv_cache_block_offsets,  # kv_cache_block_offsets
            meta.host_kv_cache_pool_pointers,  # host_kv_cache_pool_pointers
            meta.host_kv_cache_pool_mapping,  # host_kv_cache_pool_mapping
            fwd.kv_scale_orig_quant,  # kv_scale_orig_quant
            fwd.kv_scale_quant_orig,  # kv_scale_quant_orig
            fwd.out_scale,  # attention_output_orig_quant
            attn.rotary_inv_freq,  # rotary_inv_freq
            attn.rotary_cos_sin,  # rotary_cos_sin
            fwd.mrope_position_deltas,  # mrope_position_deltas
            attn.local_layer_idx,  # layer_idx
            params.seq_offset,  # seq_offset
            attn.num_heads,  # num_heads
            attn.num_kv_heads,  # num_kv_heads
            attn.head_dim,  # head_size
            params.tokens_per_block,  # tokens_per_block
            attn.quant_mode,  # kv_cache_quant_mode
            params.max_attention_window_size,  # max_attention_window_size
            params.cyclic_attention_window_size,  # cyclic_attention_window_size
            params.num_tokens,  # num_tokens
            batch_beam,  # batch_beam
            params.input_seq_length,  # input_seq_length
            params.max_past_kv_length,  # max_past_kv_length
            rope_params.dim,  # rotary_embedding_dim
            rope_params.theta,  # rotary_embedding_base
            int(rope_params.scale_type),  # rotary_embedding_scale_type
            rope_params.scale,  # rotary_embedding_scale
            rope_params.max_positions,  # rotary_embedding_max_positions
            attn.position_embedding_type,  # position_embedding_type
            bmm1_scale_static,  # bmm1_scale
            1.0,  # bmm2_scale
            fp8_context_fmha,  # fp8_context_fmha
            attn.predicted_tokens_per_seq,  # predicted_tokens_per_seq
            attention_chunk_size,  # attention_chunk_size
            self._multi_processor_count,  # multi_processor_count
            params.total_num_blocks,  # total_num_blocks
            params.kv_factor,  # kv_factor
            True,  # need_build_kv_cache_metadata
            params.is_cross,  # is_cross
        )

        q_len_per_req = None if is_multi_token_gen else params.input_seq_length
        decode_max_q_len = max_q_len if is_multi_token_gen else None
        decode_cu_seqlens = cu_seqlens if is_multi_token_gen else None

        has_fp4_kv = QuantMode(attn.quant_mode).has_fp4_kv_cache()
        if has_fp4_kv and kv_scale_pool is None:
            raise RuntimeError("trtllm-gen FP4 KV cache requires KV scale pool.")
        hoisted = False
        if _FP8_GEN_SCRUB_HOIST and not params.is_cross and kv_pool is not None:
            hoisted = _scrub_hoist_call(
                params,
                attn,
                meta,
                kv_pool,
                window_left,
                q_len_per_req,
                is_multi_token_gen,
                has_fp4_kv,
                attention_input.dtype,
                batch_beam,
                attention_chunk_size,
                cu_seqlens,
            )
        if (
            _FP8_GEN_ZERO_V_TAIL
            and not hoisted
            and not params.is_cross
            and kv_pool is not None
            and kv_pool.element_size() == 1
            and not has_fp4_kv
        ):
            zero_v_tails(
                kv_pool,
                block_tables[:batch_beam, 1, :],
                params.sequence_lengths,
                batch_beam,
                params.tokens_per_block,
                site="target",
                key=attn.local_layer_idx,
            )
        if window_left >= 0 and not params.is_cross and not has_fp4_kv:
            if (
                _FP8_GEN_SCRUB_WS
                and not hoisted
                and kv_pool is not None
                and kv_pool.element_size() == 1
            ):
                # V (audited) and K pages: masked rows' scores are selected away, but a NaN K byte there costs
                # nothing to clear and keeps the guarantee independent of how the kernel masks.
                for kv_idx, site in ((1, "target_ws"), (0, None)):
                    scrub_window_start(
                        kv_pool,
                        block_tables[:batch_beam, kv_idx, :],
                        params.sequence_lengths,
                        batch_beam,
                        params.tokens_per_block,
                        window_left + 1,
                        q_len=q_len_per_req,
                        cu_seqlens=cu_seqlens if is_multi_token_gen else None,
                        site=site,
                        key=attn.local_layer_idx,
                    )
            audit_page0(kv_pool, attn.local_layer_idx)
        if has_fp4_kv or fp8_context_fmha:
            q_processed = (
                q_processed.view(torch.uint8)
                .flatten()[: params.num_tokens * attn.num_heads * attn.head_dim]
                .view(torch.float8_e4m3fn)
                .view(params.num_tokens, attn.num_heads, attn.head_dim)
            )
        gen_bmm1_scale = (
            bmm1_scale if fp8_context_fmha and bmm1_scale is not None else bmm1_scale_static
        )
        gen_bmm2_scale = bmm2_scale if fp8_context_fmha and bmm2_scale is not None else 1.0

        decode_kwargs = dict(
            kv_cache=(kv_pool, kv_pool),
            workspace_buffer=fmha_workspace,
            max_seq_len=max_kv_len,
            bmm1_scale=gen_bmm1_scale,
            bmm2_scale=gen_bmm2_scale,
            window_left=window_left,
            sinks=fwd.attention_sinks,
            kv_layout=self._layout,
            enable_pdl=self._enable_pdl,
            backend="trtllm-gen",
            q_len_per_req=q_len_per_req,
            max_q_len=decode_max_q_len,
            cum_seq_lens_q=decode_cu_seqlens,
            kv_cache_sf=(kv_scale_pool, kv_scale_pool) if kv_scale_pool is not None else None,
            uses_shared_paged_kv_idx=self.USE_SHARED_PAGED_KV_IDX,
            bmm1_scale_log2=(
                _get_bmm1_scale_log2(gen_bmm1_scale)
                if isinstance(gen_bmm1_scale, torch.Tensor)
                else None
            ),
            multi_ctas_kv_counter_buffer=self._get_multi_ctas_kv_counter_buffer(),
        )

        workspace_bytes = fmha_workspace.numel() * fmha_workspace.element_size()

        def sm_scale(num_seqs: int) -> int:
            return _decode_sm_scale(
                num_seqs,
                attn.num_kv_heads,
                attn.head_dim,
                self._multi_processor_count,
                workspace_bytes,
                window_left,
            )

        groups = _decode_launch_groups(
            batch_beam, q_len_per_req, q_processed.size(0), params.output.size(0), window_left
        )
        if groups is None:
            _trtllm_gen_decode(
                sm_scale(batch_beam),
                query=q_processed,
                block_tables=block_tables,
                seq_lens=params.sequence_lengths,
                out=params.output,
                **decode_kwargs,
            )
            return
        # Sequences [first, last) of each group own token rows
        # [first * q_len_per_req, last * q_len_per_req) of the query and the output.
        for first, last in groups:
            rows = slice(first * q_len_per_req, last * q_len_per_req)
            _trtllm_gen_decode(
                sm_scale(last - first),
                query=q_processed[rows],
                block_tables=block_tables[first:last],
                seq_lens=params.sequence_lengths[first:last],
                out=params.output[rows],
                **decode_kwargs,
            )

    def run_mla_generation(
        self,
        params: FmhaParams,
    ) -> None:
        """MLA generation decode using flashinfer MLA kernel."""
        attn = params.attn
        meta = params.meta
        fwd = params.fwd
        if 0 < params.cyclic_attention_window_size < params.max_past_kv_length:
            raise NotImplementedError(
                "Sliding-window attention is not supported by MLA decode path."
            )
        if get_attention_chunk_size(attn) != 0:
            raise NotImplementedError("Chunked-attention is not supported by MLA decode path.")

        batch_beam = params.batch_size
        if params.query_input is None:
            raise RuntimeError("MLA generation requires query_input.")
        kv_cache, block_tables, _kv_scale_pool = thop.build_trtllm_gen_kv_cache_metadata(
            meta.host_kv_cache_pool_pointers,  # host_kv_cache_pool_pointers
            meta.host_kv_cache_pool_mapping,  # host_kv_cache_pool_mapping
            meta.kv_cache_block_offsets,  # kv_cache_block_offsets
            attn.local_layer_idx,  # layer_idx
            attn.num_kv_heads,  # num_kv_heads
            params.tokens_per_block,  # tokens_per_block
            attn.head_dim,  # head_dim
            params.kv_factor,  # kv_factor
            params.total_num_blocks,  # total_num_blocks
            attn.quant_mode,  # kv_cache_quant_mode
            params.seq_offset,  # batch_start
            batch_beam,  # batch_size
            params.query_input.dtype,  # dtype
        )

        kv_lora_rank = attn.kv_lora_rank or 0
        qk_nope_head_dim = attn.qk_nope_head_dim or 0
        qk_rope_head_dim = attn.qk_rope_head_dim or 0
        mla_head_dim_qk = kv_lora_rank + qk_rope_head_dim
        q_len_per_req = params.num_tokens // batch_beam if batch_beam > 0 else 1

        if QuantMode(attn.quant_mode).has_fp8_kv_cache():
            quant_q_buffer = fwd.quant_q_buffer
            bmm1_scale_buffer = fwd.mla_bmm1_scale
            bmm2_scale_buffer = fwd.mla_bmm2_scale
            if quant_q_buffer is None or bmm1_scale_buffer is None or bmm2_scale_buffer is None:
                raise RuntimeError(
                    "FP8 MLA generation requires quant_q_buffer, "
                    "mla_bmm1_scale, and mla_bmm2_scale."
                )

            expected_q_elements = params.num_tokens * attn.num_heads * mla_head_dim_qk
            if quant_q_buffer.numel() < expected_q_elements:
                raise RuntimeError(
                    f"FP8 MLA quant_q_buffer has {quant_q_buffer.numel()} elements; "
                    f"expected at least {expected_q_elements}."
                )
            if bmm1_scale_buffer.dtype != torch.float32 or bmm1_scale_buffer.numel() < 1:
                raise RuntimeError("FP8 MLA bmm1 scale must contain a float32 value.")
            if bmm2_scale_buffer.dtype != torch.float32 or bmm2_scale_buffer.numel() < 1:
                raise RuntimeError("FP8 MLA bmm2 scale must contain a float32 value.")

            query = (
                quant_q_buffer.view(torch.uint8)
                .flatten()[:expected_q_elements]
                .view(torch.float8_e4m3fn)
                .view(batch_beam, q_len_per_req, attn.num_heads, mla_head_dim_qk)
            )
            # FlashInfer converts tensor BMM1 scales to log2 internally. The
            # producer stores the regular scale at index 0 and log2 at index 1.
            bmm1_scale = bmm1_scale_buffer.flatten()[:1]
            bmm2_scale = bmm2_scale_buffer.flatten()[:1]
        else:
            query = params.query_input.view(
                batch_beam, q_len_per_req, attn.num_heads, mla_head_dim_qk
            )
            bmm1_scale = 1.0 / (attn.q_scaling * math.sqrt(qk_nope_head_dim + qk_rope_head_dim))
            bmm2_scale = 1.0
        workspace_buffer = params.workspace.view(-1, 4)

        flashinfer.mla.trtllm_batch_decode_with_kv_cache_mla(
            query,  # query
            kv_cache,  # kv_cache
            workspace_buffer,  # workspace_buffer
            qk_nope_head_dim,  # qk_nope_head_dim
            kv_lora_rank,  # kv_lora_rank
            qk_rope_head_dim,  # qk_rope_head_dim
            block_tables,  # block_tables
            params.sequence_lengths,  # seq_lens
            params.max_past_kv_length,  # max_seq_len
            0,  # sparse_mla_top_k
            params.output.view(batch_beam, q_len_per_req, attn.num_heads, kv_lora_rank),  # out
            bmm1_scale,  # bmm1_scale
            bmm2_scale,  # bmm2_scale
            fwd.attention_sinks,  # sinks
            None,  # skip_softmax_threshold_scale_factor
            self._enable_pdl,  # enable_pdl
            backend="trtllm-gen",
            is_var_seq=True,
            uses_shared_paged_kv_idx=self.USE_SHARED_PAGED_KV_IDX,
            multi_ctas_kv_counter_buffer=self._get_multi_ctas_kv_counter_buffer(),
        )
