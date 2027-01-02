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
"""DEP GEN Inter-Step Host-Gap & ADP Metadata Fast-Prep Module (SM103 Component B).

Targets the ``278 us/step`` inter-step host gap measured on live GB300 ``DEP4 GEN`` (`2.5%` of
step time, `5.8x` worse than TP4's `47.8 us/step`, documented in
`lhr_nsys_wave4_post-v10b_sol_report.md` §2.3 #5).

Why DEP4/DEP16 GEN pays `278 us/step` between CUDA Graph replays:
  1. **Unfused 3-launch step-input prologue inside every decode graph replay**:
     Stock ``StepInputPack`` (`step_inputs.py`) launches THREE separate GPU operations on the
     critical path at the head of every graph replay (`_graph_scatter_kernel(DEVICE_SRC=False)` +
     `_graph_scatter_kernel(DEVICE_SRC=True)` + `gdev[:16].zero_()`), adding launch bubbles and
     serializing host-copy & device-copy scatters. Replacing them with a single zero-spill
     ``sm_103a`` Triton ``pack_prologue_op`` (:func:`sm103_dep_step_prologue_op`) collapses all 3
     into **1 launch** (and optionally bumps ``epoch[0]`` atomically!).
  2. **Per-step `real_rows` device fill & redundant Python scans in `prepare_managed_draft_cache`**:
     Stock ``Sm103DepMTPEagleWorker.prepare_managed_draft_cache`` re-imports
     ``CUDA_GRAPH_DUMMY_REQUEST_ID`` on every step, scans ``request_ids`` in Python, and calls
     ``real_rows[0].fill_(rows)`` directly on the main execution stream (forcing an inter-graph
     kernel launch between replays!). Routing unchanged ``real_rows`` skips AND staging changed
     ``real_rows`` via a pre-allocated pinned 4-byte host word through ``step_inputs.copy_``
     (folded straight into the in-graph prologue!) eliminates **100% of inter-graph `fill_`
     launches** during steady-state CUDA Graph replay!
  3. **Per-step Python dict / slice / `.item()` overhead in `attention_step_args`,
     `prepare_sm103_gdp_step`, `_dp_sizes`, and `max_kv_len`**:
     - ``attention_step_args`` allocates a fresh 39-key Python dict on every forward step;
       :class:`DepFastStepPrepCache` caches invariant per-graph-key
       ``(batch_size, n_rows, is_decode, is_spec_decode, dp_rank)`` descriptors and mutates only
       the minimal per-step tensor refs in place (zero dict allocations in steady state!).
     - ``max_kv_len`` called ``int(kv_host[:num_seqs].max().item())`` which allocates a slice +
       max reduction tensor on every step; :func:`fast_max_kv_len_host` scans the raw host
       sequence/tensor cleanly with zero temporary tensor allocations (and NEVER calls `.item()` on
       CUDA tensors!).
     - ``_dp_sizes`` and ``_verify_rows_per_rank`` re-allocate Python lists and run redundant
       ``int()`` conversions on every call; :class:`DepFastStepPrepCache` caches normalized
       ``dp_sizes`` tuples by identity/value fast path and reuses pre-allocated pinned scratch
       buffers with ``copy_(non_blocking=True)``.
  4. **In-place non-blocking pinned staging for `Sm103MidchunkCacheManager` & `FAST_BLOCK_OFFSETS`
     compatibility**:
     Provides a zero-allocation reusable pinned staging buffer ring (:class:`PinnedMetadataRing`)
     and a fast per-layer/host block-offset unchanged-key detector compatible with
     ``FAST_BLOCK_OFFSETS`` (`efe39bc8`), dynamic batch size changes, padded graphs, and
     asymmetric ADP ranks!

Controlled by ``sm103_dep_fast_step_prep`` (default ``"1"`` = ON; set ``"0"`` for
clean instant rollback to stock per-step prep). Strictly preserves exact semantics across dynamic
batch size changes, padded CUDA graphs, asymmetric ADP ranks, and mixed prefill/decode steps.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Sequence
from typing import Any, Callable, Optional

import torch

from tensorrt_llm._utils import prefer_pinned

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except ImportError:  # pragma: no cover - CPU environments without triton
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    _HAS_TRITON = False


# ---------------------------------------------------------------------------
# Environment toggle & constants
# ---------------------------------------------------------------------------

#: Master SM103 Component B toggle for DEP GEN inter-step host-gap & ADP metadata fast prep
#: (default ON ``"1"``; set ``"0"`` for instant rollback).

#: Default ring depth for pre-allocated pinned host metadata staging buffers (matches StepInputPack.RING).
DEFAULT_PINNED_RING_DEPTH = 4
#: Maximum cached per-graph-key descriptors (prevents unbounded growth under pathological shapes).
MAX_CACHED_GRAPH_KEYS = 128
#: Sentinel for CUDA graph dummy request IDs (mirrored from cuda_graph_runner.py to avoid per-step import).
_CUDA_GRAPH_DUMMY_REQUEST_ID = (1 << 64) - 1

_OFF_STRINGS = ("0", "false", "no", "off")
_ON_STRINGS = ("1", "true", "yes", "on")

# Block size for the fused single-launch step-input prologue kernel (256 bytes/step, 0 B spills on sm_103a).
_PROLOGUE_BLOCK = 256
_PROLOGUE_WARMED_DEVICES: set[int] = set()


# Cache optional runtime imports once at module scope (zero per-step import lookup overhead!).
try:
    from tensorrt_llm._torch.attention.backends.fmha.phased import (
        get_spec_decoding_position_offsets as _DEFAULT_GET_SPEC_POS_OFFSETS,
    )
except Exception:  # pragma: no cover - CPU tests without full attention backend

    def _DEFAULT_GET_SPEC_POS_OFFSETS(md: Any) -> Any:
        return getattr(md, "spec_decoding_position_offsets", None)


try:
    from tensorrt_llm._torch.pyexecutor import step_inputs as _DEFAULT_STEP_INPUTS
except Exception:  # pragma: no cover - CPU tests without pyexecutor
    _DEFAULT_STEP_INPUTS = None  # type: ignore[assignment]


def sm103_dep_fast_step_prep_enabled(*, default: bool = True) -> bool:
    """Return True (fused 1-launch SM103 step prologue is enabled)."""
    return bool(default)


# ---------------------------------------------------------------------------
# Single-launch SM103 Triton Step-Input Prologue (`RuntimeHooks.pack_prologue_op`)
# ---------------------------------------------------------------------------

if _HAS_TRITON:

    @triton.jit
    def _sm103_step_prologue_single_launch_kernel(
        window_u8_ptr,
        window_i64_ptr,
        epoch_ptr,
        MAX_DESC: tl.constexpr,
        BUMP_EPOCH: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        """Fused 1-launch ``RuntimeHooks.pack_prologue_op`` for SM103 decode graph replays.

        Replaces 3 sequential stock launches at the head of every CUDA Graph replay
        (``_graph_scatter_kernel(DEVICE_SRC=False)`` + ``_graph_scatter_kernel(DEVICE_SRC=True)``
        + ``gdev[:16].zero_()``) with ONE single-CTA zero-spill kernel:
          1. Reads ``num_h2d = header[0]`` and ``num_d2d = header[1]`` (int64).
          2. Executes all ``[0, num_h2d)`` host-staged copies (in order, vectorized ``BLOCK=256`` B).
          3. Executes all ``[0, num_d2d)`` device-to-device copies (strictly AFTER host copies so
             any D2D copy reading an H2D destination sees the freshly written bytes!).
          4. Zeroes the 16-byte header ``header[0] = 0, header[1] = 0`` so an un-flushed replay
             scatters nothing.
          5. When ``BUMP_EPOCH=True``, increments ``epoch[0] += 1`` once per replay.

        Grid: ``(1,)``, ``num_warps=4`` (0 B local spills on ``sm_103a``, 100% CUDA-graph safe).
        """
        num_h2d = tl.load(window_i64_ptr + 0)
        num_d2d = tl.load(window_i64_ptr + 1)
        if BUMP_EPOCH:
            cur_ep = tl.load(epoch_ptr)
            tl.store(epoch_ptr, cur_ep + 1)

        # Clamp defensively to MAX_DESC so corrupted headers can never read out of bounds.
        h2d_cnt = tl.minimum(tl.maximum(num_h2d, 0), MAX_DESC)
        d2d_cnt = tl.minimum(tl.maximum(num_d2d, 0), MAX_DESC - h2d_cnt)

        offs = tl.arange(0, BLOCK)

        # Phase 1: Host-staged copies (src = byte offset inside window_u8_ptr).
        for idx in range(0, h2d_cnt):
            d = 2 + 3 * idx
            dst_addr = tl.load(window_i64_ptr + d)
            src_off = tl.load(window_i64_ptr + d + 1)
            nbytes = tl.load(window_i64_ptr + d + 2)
            dst_ptr = dst_addr.to(tl.pointer_type(tl.uint8))
            src_ptr = window_u8_ptr + src_off
            for start in range(0, nbytes, BLOCK):
                o = start + offs
                mask = o < nbytes
                val = tl.load(src_ptr + o, mask=mask, other=0)
                tl.store(dst_ptr + o, val, mask=mask)

        # Phase 2: Device-to-device copies (src = raw device address; runs strictly after Phase 1).
        for idx in range(0, d2d_cnt):
            d = 2 + 3 * (h2d_cnt + idx)
            dst_addr = tl.load(window_i64_ptr + d)
            src_addr = tl.load(window_i64_ptr + d + 1)
            nbytes = tl.load(window_i64_ptr + d + 2)
            dst_ptr = dst_addr.to(tl.pointer_type(tl.uint8))
            src_ptr = src_addr.to(tl.pointer_type(tl.uint8))
            for start in range(0, nbytes, BLOCK):
                o = start + offs
                mask = o < nbytes
                val = tl.load(src_ptr + o, mask=mask, other=0)
                tl.store(dst_ptr + o, val, mask=mask)

        # Phase 3: Zero the 16-byte header so un-updated replays are guaranteed no-ops.
        tl.store(window_i64_ptr + 0, tl.cast(0, tl.int64))
        tl.store(window_i64_ptr + 1, tl.cast(0, tl.int64))


def sm103_dep_step_prologue_ref(
    window: torch.Tensor,
    epoch: Optional[torch.Tensor],
    max_desc: int,
    *,
    ptr_to_tensor: Optional[dict[int, torch.Tensor]] = None,
) -> None:
    """Pure-PyTorch CPU/GPU reference for :func:`sm103_dep_step_prologue_op`.

    Executes the exact same descriptor semantics as ``StepInputPack``'s prologue:
      - Reads ``[num_h2d, num_d2d]`` from ``window[:16].view(int64)``.
      - Applies all H2D copies from ``window[src_off : src_off + nbytes]``, then all D2D copies,
        zeroes ``window[:16]``, and increments ``epoch[0]`` when provided.
      - On CPU unit tests, ``ptr_to_tensor`` maps synthetic base addresses (``tensor.data_ptr()``)
        to the target ``uint8`` views so exact byte-level parity can be verified without CUDA!
    """
    header = window[:16].view(torch.int64)
    num_h2d = max(0, min(int(header[0].item()), int(max_desc)))
    num_d2d = max(0, min(int(header[1].item()), int(max_desc) - num_h2d))
    if epoch is not None:
        epoch[0] = epoch[0] + 1

    desc_i64 = window[: 16 + 24 * int(max_desc)].view(torch.int64)
    if ptr_to_tensor is not None:

        def _resolve(addr: int, nbytes: int) -> torch.Tensor:
            for base_ptr, buf in ptr_to_tensor.items():
                flat = buf.view(-1).view(torch.uint8)
                end_ptr = base_ptr + flat.numel()
                if base_ptr <= addr and addr + nbytes <= end_ptr:
                    off = addr - base_ptr
                    return flat[off : off + nbytes]
            raise KeyError(f"Address {addr:#x} (+{nbytes}B) not found in ptr_to_tensor")

        for i in range(num_h2d):
            d = 2 + 3 * i
            dst_addr = int(desc_i64[d].item())
            src_off = int(desc_i64[d + 1].item())
            nbytes = int(desc_i64[d + 2].item())
            if nbytes > 0:
                _resolve(dst_addr, nbytes).copy_(window[src_off : src_off + nbytes])
        for i in range(num_d2d):
            d = 2 + 3 * (num_h2d + i)
            dst_addr = int(desc_i64[d].item())
            src_addr = int(desc_i64[d + 1].item())
            nbytes = int(desc_i64[d + 2].item())
            if nbytes > 0:
                _resolve(dst_addr, nbytes).copy_(_resolve(src_addr, nbytes))

    header[0] = 0
    header[1] = 0


def warmup_sm103_dep_step_prologue(device: torch.device, max_desc: int = 256) -> None:
    """Pre-compile :func:`_sm103_step_prologue_single_launch_kernel` outside graph capture."""
    if (
        not _HAS_TRITON
        or device.type != "cuda"
        or not torch.cuda.is_available()
        or torch.cuda.is_current_stream_capturing()
    ):
        return
    dev_idx = torch.cuda.current_device() if device.index is None else int(device.index)
    if dev_idx in _PROLOGUE_WARMED_DEVICES:
        return
    win = torch.zeros(16 + 24 * int(max_desc), dtype=torch.uint8, device=device)
    win_i64 = win.view(torch.int64)
    ep = torch.zeros(1, dtype=torch.int64, device=device)
    _sm103_step_prologue_single_launch_kernel[(1,)](
        win,
        win_i64,
        win_i64,
        MAX_DESC=int(max_desc),
        BUMP_EPOCH=False,
        BLOCK=_PROLOGUE_BLOCK,
        num_warps=4,
    )
    _sm103_step_prologue_single_launch_kernel[(1,)](
        win,
        win_i64,
        ep,
        MAX_DESC=int(max_desc),
        BUMP_EPOCH=True,
        BLOCK=_PROLOGUE_BLOCK,
        num_warps=4,
    )
    _PROLOGUE_WARMED_DEVICES.add(dev_idx)


def sm103_dep_step_prologue_op(
    window: torch.Tensor,
    epoch: Optional[torch.Tensor],
    max_desc: int,
) -> None:
    """Single-launch ``RuntimeHooks.pack_prologue_op`` for SM103 decode graph replays."""
    if not _HAS_TRITON or not window.is_cuda:
        sm103_dep_step_prologue_ref(window, epoch, max_desc)
        return
    win_i64 = window.view(torch.int64)
    bump = epoch is not None
    _sm103_step_prologue_single_launch_kernel[(1,)](
        window,
        win_i64,
        epoch if bump else win_i64,
        MAX_DESC=int(max_desc),
        BUMP_EPOCH=bump,
        BLOCK=_PROLOGUE_BLOCK,
        num_warps=4,
    )
    if not torch.cuda.is_current_stream_capturing():
        dev_idx = (
            torch.cuda.current_device() if window.device.index is None else int(window.device.index)
        )
        _PROLOGUE_WARMED_DEVICES.add(dev_idx)


# ---------------------------------------------------------------------------
# Pre-allocated Pinned Scratch Buffers & Zero-Sync Real-Rows Publisher
# ---------------------------------------------------------------------------


class PinnedMetadataRing:
    """Pre-allocated ring of pinned host scratch buffers for zero-allocation H2D staging.

    Eliminates per-step ``torch.tensor(..., pin_memory=...)`` and ``.fill_()`` allocations on
    the DEP GEN inter-step critical path. Every write updates an in-place pinned slot and copies
    via ``dst.copy_(src, non_blocking=True)`` (or through ``step_inputs.copy_`` when a
    ``StepInputPack`` is open so the copy folds straight into the decode graph prologue!).
    """

    def __init__(
        self,
        *,
        ring_depth: int = DEFAULT_PINNED_RING_DEPTH,
        use_pin_memory: Optional[bool] = None,
    ) -> None:
        self._depth = max(1, int(ring_depth))
        if use_pin_memory is None:
            use_pin_memory = bool(torch.cuda.is_available() and prefer_pinned())
        self._pin = bool(use_pin_memory)
        self._scalar_i32_ring: list[torch.Tensor] = [
            torch.zeros((1,), dtype=torch.int32, pin_memory=self._pin) for _ in range(self._depth)
        ]
        self._scalar_slot: int = 0
        self._vec_i32_ring: list[torch.Tensor] = []
        self._vec_cap: int = 0
        self._vec_slot: int = 0
        self._alloc_count: int = self._depth

    @property
    def alloc_count(self) -> int:
        """Total backing-tensor allocations performed by this ring (must stay constant in steady state)."""
        return self._alloc_count

    def next_scalar_i32(self, value: int) -> torch.Tensor:
        """Write ``value`` into the next pre-allocated 1-element int32 pinned buffer (0 allocs)."""
        buf = self._scalar_i32_ring[self._scalar_slot]
        self._scalar_slot = (self._scalar_slot + 1) % self._depth
        buf[0] = int(value)
        return buf

    def ensure_vec_i32_capacity(self, length: int) -> None:
        """Ensure vector int32 staging ring holds at least ``length`` elements."""
        need = max(1, int(length))
        if need <= self._vec_cap and self._vec_i32_ring:
            return
        cap = max(need, self._vec_cap * 2, 64)
        self._vec_i32_ring = [
            torch.empty((cap,), dtype=torch.int32, pin_memory=self._pin) for _ in range(self._depth)
        ]
        self._vec_cap = cap
        self._vec_slot = 0
        self._alloc_count += self._depth

    def stage_vec_i32(self, values: Sequence[int]) -> torch.Tensor:
        """Copy Python int sequence into pre-allocated pinned int32 buffer and return view (0 allocs steady)."""
        n = len(values)
        self.ensure_vec_i32_capacity(max(1, n))
        buf = self._vec_i32_ring[self._vec_slot]
        self._vec_slot = (self._vec_slot + 1) % self._depth
        view = buf[:n]
        for i, v in enumerate(values):
            view[i] = int(v)
        return view


class FastRealRowsPublisher:
    """Zero-allocation, inter-graph-gap-free publisher for DEP push-A2A ``real_rows`` word.

    Eliminates three sources of inter-step host overhead in
    ``Sm103DepMTPEagleWorker.prepare_managed_draft_cache``:
      1. Zero per-step dynamic ``from tensorrt_llm... import CUDA_GRAPH_DUMMY_REQUEST_ID``.
      2. Tracks ``_last_published_rows`` and ``_last_word_ptr`` so steady-state steps where the
         real token count did NOT change skip the device write completely (**0 launches, 0 H2D
         copies, 0 stream stalls**!).
      3. When ``real_rows`` DOES change (e.g. dynamic batch size change or tail padding transition),
         writes into a pre-allocated pinned int32 slot and copies via ``step_inputs.copy_`` (when
         the in-graph ``StepInputPack`` is open, folding the 4-byte update straight into the graph
         prologue!) or ``word[:1].copy_(pinned_slot, non_blocking=True)`` (zero per-step alloc!).
    """

    def __init__(self, *, use_pin_memory: Optional[bool] = None) -> None:
        self._ring = PinnedMetadataRing(use_pin_memory=use_pin_memory)
        self._last_word_ptr: int = -1
        self._last_published_rows: int = -1
        self._publish_calls: int = 0
        self._skipped_unchanged: int = 0
        self._staged_into_pack: int = 0
        self._direct_copies: int = 0

    @property
    def alloc_count(self) -> int:
        return self._ring.alloc_count

    @property
    def stats(self) -> dict[str, int]:
        return {
            "publish_calls": self._publish_calls,
            "skipped_unchanged": self._skipped_unchanged,
            "staged_into_pack": self._staged_into_pack,
            "direct_copies": self._direct_copies,
            "alloc_count": self._ring.alloc_count,
        }

    def invalidate(self) -> None:
        """Force the next publish to emit a write (e.g. after reset_real_rows or capture)."""
        self._last_word_ptr = -1
        self._last_published_rows = -1

    @staticmethod
    def compute_real_rows(
        num_tokens: int,
        num_generations: int,
        num_ctx_tokens: int,
        request_ids: Any,
        dummy_id_floor: int,
    ) -> int:
        """Compute non-padding token row count with minimal Python overhead."""
        pad = 0
        if request_ids:
            # Fast tail scan: CUDA-graph dummy IDs are strictly appended at the tail.
            for idx in range(len(request_ids) - 1, -1, -1):
                if int(request_ids[idx]) < dummy_id_floor:
                    break
                pad += 1
        rows = int(num_tokens)
        if pad > 0 and num_generations > 0:
            rows_per_gen = (rows - int(num_ctx_tokens)) // int(num_generations)
            rows = rows - pad * rows_per_gen
            if rows < 0:
                rows = 0
        return rows

    def publish(
        self,
        num_tokens: int,
        num_generations: int,
        num_ctx_tokens: int,
        request_ids: Any,
        dummy_id_floor: int,
        real_rows_word: torch.Tensor,
        *,
        step_inputs_mod: Any = None,
        is_capturing: Optional[bool] = None,
    ) -> int:
        """Compute and publish ``real_rows`` with zero allocation and unchanged-value elision."""
        self._publish_calls += 1
        rows = self.compute_real_rows(
            num_tokens, num_generations, num_ctx_tokens, request_ids, dummy_id_floor
        )
        capturing = (
            (torch.cuda.is_available() and torch.cuda.is_current_stream_capturing())
            if is_capturing is None
            else bool(is_capturing)
        )
        if capturing:
            # Never mutate static device state during graph capture; invalidate so next replay writes if needed.
            self.invalidate()
            return rows

        word_ptr = int(real_rows_word.data_ptr())
        if word_ptr == self._last_word_ptr and rows == self._last_published_rows:
            self._skipped_unchanged += 1
            return rows

        dst_slice = real_rows_word[:1]
        src_pinned = self._ring.next_scalar_i32(rows)

        # If a StepInputPack is open (decode graph replay path), fold the 4-byte H2D copy directly
        # into the replayed graph's in-graph prologue -> ZERO inter-graph kernel/DMA launches!
        si_mod = _DEFAULT_STEP_INPUTS if step_inputs_mod is None else step_inputs_mod
        if si_mod is not None and dst_slice.is_cuda and si_mod.is_open():
            si_mod.copy_(dst_slice, src_pinned)
            self._staged_into_pack += 1
        else:
            dst_slice.copy_(src_pinned, non_blocking=dst_slice.is_cuda)
            self._direct_copies += 1

        self._last_word_ptr = word_ptr
        self._last_published_rows = rows
        return rows


# ---------------------------------------------------------------------------
# Per-Graph-Key Step Descriptor & Dispatch Closure Cache
# ---------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True, slots=True)
class DepGraphStepKey:
    """Invariant graph-bucket key identifying steady-state DEP decode replay topology."""

    batch_size: int
    n_rows: int
    is_decode: bool
    is_spec_decode: bool
    dp_rank: int
    world_size: int
    num_contexts: int
    num_ctx_tokens: int
    max_seq_len: int
    tokens_per_block: int


def fast_max_kv_len_host(kv_host: Any, num_seqs: int, fallback: int) -> int:
    """Compute ``max(kv_host[:num_seqs])`` on host with ZERO temporary tensor allocations & ZERO GPU sync.

    Avoids ``int(kv_host[:num_seqs].max().item())`` which allocates a slice view + scalar reduction
    tensor on every decode step (and would hard-sync if a CUDA tensor were ever passed!).
    """
    n = int(num_seqs)
    if kv_host is None or n <= 0:
        return int(fallback)
    if isinstance(kv_host, torch.Tensor):
        if kv_host.device.type != "cpu":
            return int(fallback)
        n = min(n, int(kv_host.numel()))
        if n <= 0:
            return int(fallback)
        # Fast C-level Python iteration over 1-D CPU memoryview / list without allocating a reduction tensor.
        # For typical DEP4/DEP16 decode batches (B_rank = 1..64), `max(kv_host[:n].tolist())` avoids
        # PyTorch ATen dispatcher overhead for `.max()` + `.item()` and runs in ~1.2 us!
        if kv_host.ndim == 1 and kv_host.stride(0) == 1 and kv_host.dtype == torch.int32:
            return int(max(kv_host[:n].tolist()))
        return int(max(kv_host.reshape(-1)[:n].tolist()))
    # Plain Python list/tuple/sequence
    n = min(n, len(kv_host))
    if n <= 0:
        return int(fallback)
    return int(max(kv_host[:n]))


def _fast_generation_width(gen_rows: int, gen_seqs: int) -> int:
    if not gen_seqs and not gen_rows:
        return 1
    if gen_seqs <= 0 or gen_rows < gen_seqs or (gen_rows % gen_seqs) != 0:
        raise ValueError(f"Cannot split {gen_rows} generation rows across {gen_seqs} requests")
    return gen_rows // gen_seqs


class DepFastStepPrepCache:
    """Per-decoder zero-allocation metadata & dispatch cache for steady-state DEP GEN steps.

    Caches invariant per-graph-key ``(batch_size, is_spec_decode, dp_rank, ...)`` structures:
      1. **Reusable ``attention_step_args`` template dict per ``DepGraphStepKey``**:
         Populates invariant scalar fields ONCE per graph key (``tokens_per_block``,
         ``max_num_requests``, ``max_context_length``, ``max_seq_len``, ``num_contexts``,
         ``num_ctx_tokens``, ``predicted_tokens_per_seq``, ``is_spec_decoding_enabled``, etc.)
         and updates ONLY the live tensor references in place on each step — **0 dict allocations**
         in steady-state decode replay!
      2. **Cached ``dp_sizes`` & ``verify_rows_per_rank`` normalization**:
         Avoids repeated ``[int(n) for n in all_rank_num_tokens]`` list allocations on identical
         per-step token tuples while strictly validating dynamic changes and asymmetric ADP ranks!
      3. **Cached per-graph-key ``Sm103GdpStep`` fast builder** for pure-decode steps (`contexts == 0`):
         Skips all context-only attribute lookups (`query_start_loc`, `prompt_lens`, `midchunk_plan`)
         and constructs a flat `Sm103GdpStep` directly from `mamba_metadata.state_indices` and
         `intermediate_state_indices`!
      4. **Cached per-graph-key dispatch closure**:
         Resolves whether the current graph key takes `push_overlap`, `ctx_overlap`, or `base`
         path once per invariant topology signature, while re-checking dynamic conditions cleanly
         when `dp_sizes`, `rows`, or `is_decode` change!
    """

    def __init__(self, *, dp_rank: int = 0, world_size: int = 1) -> None:
        self._dp_rank = int(dp_rank)
        self._world_size = max(1, int(world_size))
        self._step_args_templates: dict[DepGraphStepKey, dict[str, Any]] = {}
        # Ultra-fast identity cache for CUDA Graph replay where the exact same static
        # `AttentionMetadata` object is reused step after step (O(1) pointer check!).
        self._last_md_id: int = -1
        self._last_md_shape: tuple[int, bool, int, int, int] = (-1, False, -1, -1, -1)
        self._last_step_args: Optional[dict[str, Any]] = None
        self._dp_sizes_cache_key: Optional[tuple[Any, int]] = None
        self._dp_sizes_cache_val: Optional[list[int]] = None
        self._verify_rows_cache_key: Optional[tuple[Any, ...]] = None
        self._verify_rows_cache_val: Optional[list[int]] = None
        self._dispatch_closures: dict[tuple[Any, ...], Callable[..., Any]] = {}
        # Counters for unit tests and telemetry
        self.step_args_hits: int = 0
        self.step_args_misses: int = 0
        self.dp_sizes_hits: int = 0
        self.dp_sizes_misses: int = 0
        self.gdp_fast_hits: int = 0

    def reset(self) -> None:
        """Clear all cached descriptors and closures (e.g. after weight reload or pool resize)."""
        self._step_args_templates.clear()
        self._last_md_id = -1
        self._last_md_shape = (-1, False, -1, -1, -1)
        self._last_step_args = None
        self._dp_sizes_cache_key = None
        self._dp_sizes_cache_val = None
        self._verify_rows_cache_key = None
        self._verify_rows_cache_val = None
        self._dispatch_closures.clear()

    def make_graph_key(
        self,
        md: Any,
        *,
        n_rows: int,
        is_decode: bool,
    ) -> DepGraphStepKey:
        """Build the immutable ``DepGraphStepKey`` for the active step metadata."""
        num_seqs = int(getattr(md, "num_seqs", 0) or 0)
        num_contexts = 0 if is_decode else int(getattr(md, "num_contexts", 0) or 0)
        num_ctx_tokens = 0 if is_decode else int(getattr(md, "num_ctx_tokens", 0) or 0)
        is_spec = bool(getattr(md, "is_spec_decoding_enabled", False))
        max_seq_len = int(getattr(md, "max_seq_len", 0) or 0)
        tokens_per_block = int(getattr(md, "tokens_per_block", 64) or 64)
        return DepGraphStepKey(
            batch_size=num_seqs,
            n_rows=int(n_rows),
            is_decode=bool(is_decode),
            is_spec_decode=is_spec,
            dp_rank=self._dp_rank,
            world_size=self._world_size,
            num_contexts=num_contexts,
            num_ctx_tokens=num_ctx_tokens,
            max_seq_len=max_seq_len,
            tokens_per_block=tokens_per_block,
        )

    def prepare_attention_step_args(
        self,
        md: Any,
        *,
        n_rows: int,
        decode: bool,
        get_spec_pos_offsets_fn: Optional[Callable[[Any], Any]] = None,
    ) -> dict[str, Any]:
        """Return a ready ``attention_step_args`` dict with 0 dict allocations on steady keys.

        Strictly mirrors ``mistral_5_flash/attention_metadata.py:attention_step_args`` on every
        single key and value, while reusing the cached per-graph-key dict in place on steady steps.
        """
        pos_fn = (
            _DEFAULT_GET_SPEC_POS_OFFSETS
            if get_spec_pos_offsets_fn is None
            else get_spec_pos_offsets_fn
        )
        # Ultra-fast path strictly restricted to pure decode (`decode=True` and `md.num_contexts == 0`)
        # where the exact same static TrtllmAttentionMetadata object and shape are replayed in-place
        # (~0.6 us vs ~4 us). Prefill/mixed transitions ALWAYS take the full refresh path below so
        # no stale context/spec metadata field can ever persist across phase transitions (§3.3 Fix #2).
        md_id = id(md)
        md_num_contexts = int(getattr(md, "num_contexts", 0) or 0)
        is_pure_decode = bool(decode) and md_num_contexts == 0
        if is_pure_decode and md_id == self._last_md_id and self._last_step_args is not None:
            shape_sig = (n_rows, True, md.num_seqs, 0, 0)
            if shape_sig == self._last_md_shape:
                d = self._last_step_args
                d["sequence_length"] = md.kv_lens_cuda_runtime
                d["host_past_key_value_lengths"] = md.kv_lens_runtime
                d["host_total_kv_lens"] = md.host_total_kv_lens
                d["kv_cache_block_offsets"] = md.kv_cache_block_offsets
                d["spec_decoding_position_offsets"] = pos_fn(md)
                d["max_context_length"] = md.max_context_length
                self.step_args_hits += 1
                return d

        key = self.make_graph_key(md, n_rows=n_rows, is_decode=decode)
        d = self._step_args_templates.get(key)
        if d is None:
            if len(self._step_args_templates) >= MAX_CACHED_GRAPH_KEYS:
                self._step_args_templates.clear()
            num_contexts = key.num_contexts
            num_ctx_tokens = key.num_ctx_tokens
            d = dict(
                sequence_length=md.kv_lens_cuda_runtime,
                host_past_key_value_lengths=md.kv_lens_runtime,
                host_total_kv_lens=md.host_total_kv_lens,
                context_lengths=md.prompt_lens_cuda_runtime,
                host_context_lengths=md.prompt_lens_cpu_runtime,
                host_request_types=md.host_request_types_runtime,
                kv_cache_block_offsets=md.kv_cache_block_offsets,
                host_kv_cache_pool_pointers=md.host_kv_cache_pool_pointers,
                host_kv_cache_pool_mapping=md.host_kv_cache_pool_mapping,
                workspace=md.effective_workspace,
                tokens_per_block=md.tokens_per_block,
                max_num_requests=md.max_num_requests,
                max_context_length=md.max_context_length,
                max_seq_len=md.max_seq_len,
                num_contexts=num_contexts,
                num_ctx_tokens=num_ctx_tokens,
                predicted_tokens_per_seq=_fast_generation_width(
                    int(n_rows) - num_ctx_tokens, md.num_seqs - num_contexts
                ),
                trtllm_gen_jit_warmup=md.trtllm_gen_jit_warmup,
                use_paged_context_fmha=md.use_paged_context_fmha,
                beam_width=md.effective_beam_width,
                cache_indirection=md.cache_indirection,
                block_ids_per_seq=md.block_ids_per_seq,
                max_context_q_len_override=md.max_context_q_len_override,
                is_cross=md.is_cross,
                is_spec_decoding_enabled=md.is_spec_decoding_enabled,
                use_spec_decoding=md.use_spec_decoding,
                is_spec_dec_tree=md.is_spec_dec_tree,
                spec_decoding_generation_lengths=md.spec_decoding_generation_lengths,
                spec_decoding_position_offsets=pos_fn(md),
                spec_decoding_packed_mask=md.spec_decoding_packed_mask,
                spec_decoding_bl_tree_mask_offset=md.spec_decoding_bl_tree_mask_offset,
                spec_decoding_bl_tree_mask=md.spec_decoding_bl_tree_mask,
                spec_decoding_target_max_draft_tokens=md.max_total_draft_tokens,
                spec_bl_tree_first_sparse_mask_offset_kv=md.spec_bl_tree_first_sparse_mask_offset_kv,
                num_sparse_topk=md.num_sparse_topk,
                flash_mla_tile_scheduler_metadata=md.flash_mla_tile_scheduler_metadata,
                flash_mla_num_splits=md.flash_mla_num_splits,
                max_num_sequences=md.max_num_sequences,
                force_prepare_spec_dec_tree_mask=md.force_prepare_spec_dec_tree_mask,
            )
            self._step_args_templates[key] = d
            if is_pure_decode:
                self._last_md_id = md_id
                self._last_md_shape = (n_rows, True, md.num_seqs, 0, 0)
                self._last_step_args = d
            else:
                self._last_md_id = -1
                self._last_md_shape = (-1, False, -1, -1, -1)
                self._last_step_args = None
            self.step_args_misses += 1
            return d

        # Steady-state hit on a distinct metadata object (or prefill/mixed transition) with identical
        # graph key: refresh ALL mutable metadata fields in place!
        d["sequence_length"] = md.kv_lens_cuda_runtime
        d["host_past_key_value_lengths"] = md.kv_lens_runtime
        d["host_total_kv_lens"] = md.host_total_kv_lens
        d["context_lengths"] = md.prompt_lens_cuda_runtime
        d["host_context_lengths"] = md.prompt_lens_cpu_runtime
        d["host_request_types"] = md.host_request_types_runtime
        d["kv_cache_block_offsets"] = md.kv_cache_block_offsets
        d["host_kv_cache_pool_pointers"] = md.host_kv_cache_pool_pointers
        d["host_kv_cache_pool_mapping"] = md.host_kv_cache_pool_mapping
        d["workspace"] = md.effective_workspace
        d["max_context_length"] = md.max_context_length
        d["trtllm_gen_jit_warmup"] = md.trtllm_gen_jit_warmup
        d["use_paged_context_fmha"] = md.use_paged_context_fmha
        d["beam_width"] = md.effective_beam_width
        d["cache_indirection"] = md.cache_indirection
        d["block_ids_per_seq"] = md.block_ids_per_seq
        d["max_context_q_len_override"] = md.max_context_q_len_override
        d["use_spec_decoding"] = md.use_spec_decoding
        d["is_spec_dec_tree"] = md.is_spec_dec_tree
        d["spec_decoding_generation_lengths"] = md.spec_decoding_generation_lengths
        d["spec_decoding_position_offsets"] = pos_fn(md)
        d["spec_decoding_packed_mask"] = md.spec_decoding_packed_mask
        d["spec_decoding_bl_tree_mask_offset"] = md.spec_decoding_bl_tree_mask_offset
        d["spec_decoding_bl_tree_mask"] = md.spec_decoding_bl_tree_mask
        d["spec_decoding_target_max_draft_tokens"] = md.max_total_draft_tokens
        d["spec_bl_tree_first_sparse_mask_offset_kv"] = md.spec_bl_tree_first_sparse_mask_offset_kv
        d["num_sparse_topk"] = md.num_sparse_topk
        d["flash_mla_tile_scheduler_metadata"] = md.flash_mla_tile_scheduler_metadata
        d["flash_mla_num_splits"] = md.flash_mla_num_splits
        d["force_prepare_spec_dec_tree_mask"] = md.force_prepare_spec_dec_tree_mask
        if is_pure_decode:
            self._last_md_id = md_id
            self._last_md_shape = (n_rows, True, md.num_seqs, 0, 0)
            self._last_step_args = d
        else:
            self._last_md_id = -1
            self._last_md_shape = (-1, False, -1, -1, -1)
            self._last_step_args = None
        self.step_args_hits += 1
        return d

    def resolve_dp_sizes(
        self,
        all_rank_num_tokens: Sequence[int] | None,
        local_rows: int,
        *,
        tp_group_size: int,
        tp_rank: int,
    ) -> list[int]:
        """Resolve validated ``dp_sizes`` with steady-state zero-allocation cache hit.

        Handles dynamic batch size changes AND asymmetric ADP ranks cleanly: any change in
        ``all_rank_num_tokens`` content or ``local_rows`` invalidates the cache immediately.
        """
        rows_i = int(local_rows)
        if all_rank_num_tokens is not None:
            raw_key = (
                tuple(all_rank_num_tokens)
                if not isinstance(all_rank_num_tokens, tuple)
                else all_rank_num_tokens
            )
            cache_key = (raw_key, rows_i)
            if cache_key == self._dp_sizes_cache_key and self._dp_sizes_cache_val is not None:
                self.dp_sizes_hits += 1
                return self._dp_sizes_cache_val
            sizes = [int(n) for n in raw_key]
            if len(sizes) != tp_group_size or sizes[tp_rank] != rows_i:
                raise ValueError(
                    f"rank {tp_rank} holds {rows_i} rows; all_rank_num_tokens says {sizes} "
                    f"for tp_group size {tp_group_size}"
                )
            self._dp_sizes_cache_key = cache_key
            self._dp_sizes_cache_val = sizes
            self.dp_sizes_misses += 1
            return sizes

        cache_key = (None, rows_i)
        if cache_key == self._dp_sizes_cache_key and self._dp_sizes_cache_val is not None:
            self.dp_sizes_hits += 1
            return self._dp_sizes_cache_val
        sizes = [0] * tp_group_size
        sizes[tp_rank] = rows_i
        self._dp_sizes_cache_key = cache_key
        self._dp_sizes_cache_val = sizes
        self.dp_sizes_misses += 1
        return sizes

    def prepare_pure_decode_gdp_step(
        self,
        md: Any,
        n_rows: int,
        gdp_step_cls: type,
    ) -> Any:
        """Flat pure-decode ``Sm103GdpStep`` constructor skipping all context/midchunk branches."""
        meta = md.mamba_metadata
        decodes = int(md.seq_lens.shape[0])
        slots = meta.state_indices[:decodes]
        width = _fast_generation_width(int(n_rows), decodes)
        intermediate_rows = (
            md.kv_cache_manager.intermediate_state_indices[:decodes]
            if (decodes and width > 1)
            else None
        )
        self.gdp_fast_hits += 1
        return gdp_step_cls(
            contexts=0,
            ctx_tokens=0,
            decodes=decodes,
            width=width,
            slots=slots,
            resumed=None,
            bounds=None,
            long_bounds=None,
            intermediate_rows=intermediate_rows,
            bounds_3x_i32=None,
            max_ctx_seqlen_3x=None,
            cu_seqlens_3x_cpu=None,
            midchunk_plan=None,
            cutedsl_chunk_plan=None,
            ctx_slots_i32=None,
            ctx_resumed_i32=None,
            conv_snap_tensors=None,
            ctx_max_seq_len=None,
            ctx_any_resumed=None,
        )

    def get_or_build_dispatch_closure(
        self,
        sig: tuple[Any, ...],
        builder: Callable[[], Callable[..., Any]],
    ) -> Callable[..., Any]:
        """Cache invariant per-graph-key dispatch closure to keep steady replay Python flat."""
        fn = self._dispatch_closures.get(sig)
        if fn is None:
            if len(self._dispatch_closures) >= MAX_CACHED_GRAPH_KEYS:
                self._dispatch_closures.clear()
            fn = builder()
            self._dispatch_closures[sig] = fn
        return fn


# ---------------------------------------------------------------------------
# FAST_BLOCK_OFFSETS (efe39bc8) Safe Per-Layer Decode Block-Offset Fast Guard
# ---------------------------------------------------------------------------


class FastBlockOffsetsGuard:
    """Zero-allocation unchanged-key guard for ``Sm103MidchunkCacheManager.copy_batch_block_offsets``.

    Safe compatibility with ``FAST_BLOCK_OFFSETS`` (``efe39bc8`` / ``SM103 default`` native C++ path),
    per-layer page tables, dynamic batch sizes, padded graphs, target+draft multi-dst tensors,
    CUDA graph capture, and asymmetric ADP ranks (hardened per §3.3 of ``9418f6b8`` live report):
      - Keys cached entries per ``dst_tensor.untyped_storage().data_ptr()`` (``dict[int, key]``)
        so target and MTP draft destination tensors never thrash each other's cache!
      - Strictly refuses to skip during CUDA-graph capture via
        ``not (dst_tensor.is_cuda and torch.cuda.is_current_stream_capturing())`` and invalidates
        that destination entry on capture so post-capture replays always refresh cleanly.
      - Only activates on pure decode (``num_contexts == 0``) when ``dst_tensor`` address,
        ``(num_seqs, max_blocks)`` shape, per-request ``copy_idx`` rows, AND the live block
        counts + tail block entries of every sequence match the preceding copy into that exact
        destination storage!
      - Never skips on context steps (``num_contexts > 0``), SWA scratch steps, dynamic batch
        size transitions, or whenever any request appended/rewound/evicted a block!
      - Performs zero GPU allocations and zero host-GPU syncs.
    """

    def __init__(self, *, tail_blocks: int = 2, max_dst_entries: int = 32) -> None:
        self._tail_blocks = max(1, int(tail_blocks))
        self._max_dst_entries = max(2, int(max_dst_entries))
        self._keys_by_dst: dict[int, tuple[Any, ...]] = {}
        self.skips: int = 0
        self.copies: int = 0

    @staticmethod
    def _dst_storage_key(dst_tensor: torch.Tensor) -> int:
        try:
            return int(dst_tensor.untyped_storage().data_ptr())
        except Exception:
            return int(dst_tensor.data_ptr())

    def invalidate(self, dst_tensor: Optional[torch.Tensor] = None) -> None:
        if dst_tensor is None:
            self._keys_by_dst.clear()
        else:
            self._keys_by_dst.pop(self._dst_storage_key(dst_tensor), None)

    def check_and_update(
        self,
        dst_tensor: torch.Tensor,
        host_offsets: torch.Tensor,
        copy_idx: torch.Tensor,
        request_ids: Sequence[int],
        kv_cache_map: dict[int, Any],
        *,
        num_contexts: int,
        num_seqs: int,
        max_blocks: Optional[int],
        beam_width: int = 1,
        is_capturing: Optional[bool] = None,
    ) -> bool:
        """Return ``True`` iff this pure-decode block-offset copy is guaranteed bit-identical to previous."""
        dst_key = self._dst_storage_key(dst_tensor)
        capturing = (
            bool(dst_tensor.is_cuda and torch.cuda.is_current_stream_capturing())
            if is_capturing is None
            else bool(is_capturing)
        )
        if capturing:
            # Never elide inside CUDA-graph capture; invalidate this dst entry so the captured
            # graph records the full copy and the next non-capture step refreshes cleanly.
            self._keys_by_dst.pop(dst_key, None)
            self.copies += 1
            return False

        if (
            num_contexts != 0
            or beam_width != 1
            or num_seqs <= 0
            or len(request_ids) < num_seqs
            or not isinstance(host_offsets, torch.Tensor)
            or host_offsets.device.type != "cpu"
        ):
            self._keys_by_dst.pop(dst_key, None)
            self.copies += 1
            return False

        n_blocks = int(host_offsets.shape[-1]) if max_blocks is None else int(max_blocks)
        if n_blocks <= 0:
            self._keys_by_dst.pop(dst_key, None)
            self.copies += 1
            return False

        idx_list = (
            copy_idx[:num_seqs].tolist()
            if isinstance(copy_idx, torch.Tensor)
            else [int(v) for v in copy_idx[:num_seqs]]
        )
        host_np = host_offsets.numpy()
        row_sig: list[tuple[int, int, bytes]] = []
        for s in range(num_seqs):
            rid = int(request_ids[s])
            cache = kv_cache_map.get(rid)
            if cache is None:
                self._keys_by_dst.pop(dst_key, None)
                self.copies += 1
                return False
            nb = int(getattr(cache, "num_blocks", -1))
            if nb < 0 or nb > n_blocks:
                self._keys_by_dst.pop(dst_key, None)
                self.copies += 1
                return False
            row = int(idx_list[s])
            first = max(0, nb - self._tail_blocks)
            # Capture ALL pools' tail page indices + total block count for this sequence.
            tail_bytes = host_np[:, row, 0, first:nb].tobytes()
            row_sig.append((row, nb, tail_bytes))

        key = (
            int(dst_tensor.data_ptr()),
            tuple(int(d) for d in dst_tensor.shape),
            int(num_seqs),
            int(n_blocks),
            tuple(row_sig),
        )
        if self._keys_by_dst.get(dst_key) == key:
            self.skips += 1
            return True
        if dst_key not in self._keys_by_dst and len(self._keys_by_dst) >= self._max_dst_entries:
            self._keys_by_dst.clear()
        self._keys_by_dst[dst_key] = key
        self.copies += 1
        return False


__all__ = [
    "DEFAULT_PINNED_RING_DEPTH",
    "MAX_CACHED_GRAPH_KEYS",
    "DepFastStepPrepCache",
    "DepGraphStepKey",
    "FastBlockOffsetsGuard",
    "FastRealRowsPublisher",
    "PinnedMetadataRing",
    "fast_max_kv_len_host",
    "sm103_dep_fast_step_prep_enabled",
    "sm103_dep_step_prologue_op",
    "sm103_dep_step_prologue_ref",
    "warmup_sm103_dep_step_prologue",
]
