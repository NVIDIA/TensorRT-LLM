# SPDX-FileCopyrightText: Copyright (c) 2022-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

"""DWDPWeightManager: Runtime P2P prefetch and weight binding orchestrator.

The WeightManager is the runtime scheduler for DWDP expert weight prefetch.
It runs INDEPENDENTLY per instance (no cross-instance sync at runtime) and
manages:
    - Async P2P copies from peer MNNVL handles into WeightBuffer's remote slices
    - Bidirectional event sync (prefetch_events, consume_events) with zero CPU blocking
    - param.data binding for MoE forward pass

Design invariants:
    - NEVER calls torch.cuda.synchronize() — all sync via stream.wait_event()
    - NEVER allocates/frees memory during inference — all buffers pre-allocated
    - Only copies remote experts — local experts are zero-copy MNNVL
    - Double buffer with bidirectional events prevents RAW and WAR hazards

Timeline visualization:
    compute_stream: [forward L3] --wait(prefetch[0])--> [forward L4] --wait(prefetch[1])--> [forward L5]
    copy_stream:    --wait(consume[0])--> [P2P L4] --wait(consume[1])--> [P2P L5]
"""

from __future__ import annotations

import collections
import ctypes
import logging
import os
import threading
import traceback
from typing import Dict, List, Optional, Tuple

import torch

# Try to use tensorrt_llm logger if available, otherwise use standard logging
try:
    from tensorrt_llm.logger import logger
except ImportError:
    logger = logging.getLogger(__name__)

from .specs import PeerRanges, lookup_owner
from .weight_buffer import WeightBuffer

# Slice granularity for the batched prefetch path: 2 MiB.  Each peer's
# contribution to a layer is split into chunks of this size and the chunks
# are interleaved across peers in a single ``cudaMemcpyBatchAsync`` call
# so that any moment in flight touches multiple NVLink links, limiting
# single-link contention.  Ported from the IPC-era DWDP contention
# optimization (PR #12974) to the VA-based pipeline.
MEMCPY_BATCH_SLICE_BYTES = 1 << 21


def pull_slice_bytes(dwdp_size: int) -> int:
    """Sub-slice size of the batched prefetch, sized so one round-robin round over the peers stays <= 8 MiB.

    With every rank pulling at once, a copy engine keeps only a few MiB in flight; when one round over the
    ``dwdp_size - 1`` peers is larger than that, each puller reads from a few peers at a time and the sources'
    NVLink ports load unevenly (DWDP8 / DWDP16 pulls ran at ~450-480 GB/s per GPU with 2 MiB slices vs ~725 GB/s
    with 1 MiB / 512 KiB). DWDP4 keeps 2 MiB. ``TRTLLM_DWDP_PULL_SLICE_BYTES`` overrides.
    """
    env = os.environ.get("TRTLLM_DWDP_PULL_SLICE_BYTES")
    if env:
        return int(env)
    if dwdp_size <= 4:
        return MEMCPY_BATCH_SLICE_BYTES
    per_peer = (8 << 20) // (dwdp_size - 1)
    return max(1 << 19, min(MEMCPY_BATCH_SLICE_BYTES, 1 << (per_peer.bit_length() - 1)))


def interleave_peers(
    per_peer: Dict[int, List[Tuple[int, int, int]]],
) -> Tuple[List[int], List[int], List[int]]:
    """Flatten per-peer ``(dst, src, size)`` sub-slices into one batch, round-robin across the peers in key order."""
    lists = list(per_peer.values())
    dst, src, sizes = [], [], []
    for j in range(max((len(x) for x in lists), default=0)):
        for x in lists:
            if j < len(x):
                dst.append(x[j][0])
                src.append(x[j][1])
                sizes.append(x[j][2])
    return dst, src, sizes


_CT_BATCH = None


def pull_ctypes_enabled() -> bool:
    """TRTLLM_DWDP_PULL_CTYPES=1 (or TRTLLM_DWDP_PULL_ISSUE_THREAD=1): issue the batched pulls through the driver
    entry point cuMemcpyBatchAsync via ctypes with cached uint64 arrays (no per-descriptor Python conversion)."""
    return (
        os.environ.get("TRTLLM_DWDP_PULL_CTYPES", "0") == "1"
        or os.environ.get("TRTLLM_DWDP_PULL_ISSUE_THREAD", "0") == "1"
    )


def ct_memcpy_batch(
    nd, ns, nz, stream_handle: int, first: int = 0, count: Optional[int] = None
) -> int:
    """cuMemcpyBatchAsync(dst[first:first+count], src[...], size[...]) on ``stream_handle`` (stream-ordered source
    access, as the runtime-binding path). Returns the CUresult as an int."""
    global _CT_BATCH
    if _CT_BATCH is None:
        import numpy as np
        from cuda.bindings import driver as cu

        err, ver = cu.cuDriverGetVersion()
        r = cu.cuGetProcAddress(
            b"cuMemcpyBatchAsync", ver, cu.CUdriverProcAddress_flags.CU_GET_PROC_ADDRESS_DEFAULT
        )
        fn = ctypes.CFUNCTYPE(
            ctypes.c_int,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.c_void_p,
        )(int(r[1]))
        attr = cu.CUmemcpyAttributes()
        attr.srcAccessOrder = cu.CUmemcpySrcAccessOrder.CU_MEMCPY_SRC_ACCESS_ORDER_STREAM
        _CT_BATCH = (fn, attr, np.zeros(1, dtype=np.uint64))
    fn, attr, idx = _CT_BATCH
    n = len(nd) - first if count is None else count
    return fn(
        nd.ctypes.data + 8 * first,
        ns.ctypes.data + 8 * first,
        nz.ctypes.data + 8 * first,
        n,
        int(attr.getPtr()),
        idx.ctypes.data,
        1,
        stream_handle,
    )


class PullStats:
    """TRTLLM_DWDP_PULL_STATS=<N> (off by default): per forward pass, the time the copy streams spent pulling peer
    weights (each layer's copies between two timing events on its copy stream, summed over the pass), how long the
    compute stream waited for them (from the moment it asked for a layer to that layer's copy end, when positive),
    and the bytes pulled; one log line every N passes. Events are read only once complete (``query``): no sync."""

    def __init__(self, every: int, first_layer: int):
        self.every, self.first_layer = int(every), first_layer
        self.pending = collections.deque()  # [layer, t0, t1, bytes, t_need or None]
        self.by_layer = {}
        self.acc = [0, 0.0, 0.0, 0]  # passes, pull ms, wait ms, bytes
        self.pass_acc = [0.0, 0.0, 0]
        self.passes_seen = 0

    @classmethod
    def from_env(cls, first_layer):
        every = int(os.environ.get("TRTLLM_DWDP_PULL_STATS", "0") or 0)
        return cls(every, first_layer) if every > 0 and first_layer is not None else None

    @staticmethod
    def mark(stream) -> torch.cuda.Event:
        ev = torch.cuda.Event(enable_timing=True)
        ev.record(stream)
        return ev

    def issued(self, layer, t0, t1, nbytes) -> None:
        rec = [layer, t0, t1, nbytes, None]
        self.pending.append(rec)
        self.by_layer.setdefault(layer, collections.deque()).append(rec)

    def needed(self, layer, t_need) -> None:
        q = self.by_layer.get(layer)
        if q:
            q.popleft()[4] = t_need
        if layer == self.first_layer:
            self._drain()

    def reset(self) -> None:
        self.pending.clear()
        self.by_layer.clear()
        self.pass_acc = [0.0, 0.0, 0]

    def _drain(self) -> None:
        while (
            self.pending
            and self.pending[0][4] is not None
            and self.pending[0][2].query()
            and self.pending[0][4].query()
        ):
            layer, t0, t1, nbytes, t_need = self.pending.popleft()
            if layer == self.first_layer and self.pass_acc[2]:
                self._close_pass()
            self.pass_acc[0] += t0.elapsed_time(t1)
            self.pass_acc[1] += max(0.0, t_need.elapsed_time(t1))
            self.pass_acc[2] += nbytes

    def _close_pass(self) -> None:
        a, p = self.acc, self.pass_acc
        a[0] += 1
        a[1] += p[0]
        a[2] += p[1]
        a[3] += p[2]
        self.pass_acc = [0.0, 0.0, 0]
        if a[0] >= self.every:
            n = a[0]
            logger.info(
                f"[DWDP pull] {n} passes: pull {a[1] / n:.1f} ms/pass on the copy streams, compute waited "
                f"{a[2] / n:.1f} ms/pass, {a[3] / n / 1e9:.2f} GB/pass, "
                f"{a[3] / max(a[1], 1e-9) / 1e6:.0f} GB/s while pulling"
            )
            self.acc = [0, 0.0, 0.0, 0]


class DWDPWeightManager:
    """Runtime P2P copy orchestrator for DWDP expert weight prefetch.

    Manages async P2P copies from peer MNNVL handles into WeightBuffer's
    remote slices using a double-buffered event protocol. All synchronization
    is done via CUDA events and stream.wait_event() — the CPU is never blocked.

    Attributes:
        weight_buffer: WeightBuffer with composite VA layout for all MoE layers.
        dwdp_rank: This instance's DWDP rank (0..dwdp_size-1).
        dwdp_size: Total number of DWDP ranks.
    """

    __slots__ = (
        "_weight_buffer",
        "_peer_views",
        "_peer_ranges",
        "_moe_layer_indices",
        "_moe_layer_set",
        "_weight_names",
        "_dwdp_rank",
        "_dwdp_size",
        "_experts_per_rank",
        "_copy_stream",
        "_copy_streams",
        "_last_issued_buf",
        "_issue_seq",
        "_prefetch_events",
        "_consume_events",
        "_transport",
        "_use_batched_prefetch",
        "_batched_copy_plans",
        "_slice_bytes",
        "_slice_ctl",
        "_slice_ctl_mtime",
        "_released",
        "_next_issue",
        "_next_bind",
        "_busy_slots",
        "_pull_stats",
        "_pull_bytes",
        "_ct_plans",
        "_ct_fn",
        "_ct_attr",
        "_ct_idx",
        "_issue_chunk",
        "_issue_thread",
        "_issue_cv",
        "_issue_jobs",
        "_issue_enq",
        "_issue_done",
        "_buf_issue_seq",
        "_issue_err",
        "_device_id",
        "_issue_ctl_mtime",
        "_units",
        "_unit_slots",
        "_first_unit",
        "_split_done",
    )

    def __init__(
        self,
        weight_buffer: WeightBuffer,
        peer_views: Dict[Tuple[int, int, str], torch.Tensor],
        peer_ranges: PeerRanges,
        moe_layer_indices: List[int],
        weight_names: List[str],
        dwdp_rank: int,
        dwdp_size: int,
        contention_opt: bool = False,
        num_copy_streams: int = 1,
    ) -> None:
        """Initialize the DWDPWeightManager.

        Creates the copy streams and pre-allocates all CUDA events for the
        slot protocol. All consume_events are recorded immediately so the
        first prefetch does not stall waiting for a never-recorded event.

        Args:
            weight_buffer: WeightBuffer with composite VA layout for all MoE layers.
            peer_views: Mapping of (peer_rank, layer_idx, weight_name) to tensor
                views into peer's MNNVL handle. These are IMMUTABLE — the source
                GPU never writes to them during inference.
            peer_ranges: Per-peer ``(local_start, local_end_capped)`` tuples
                indexed by DWDP rank.  ``prefetch_layer`` resolves the owner of
                a remote expert id with ``lookup_owner(expert_id, peer_ranges)``,
                which handles non-uniform partition (tail-rank padding) and
                redundancy (overlapping ranges) uniformly.
            moe_layer_indices: Sorted list of decoder layer indices that are MoE
                layers (e.g., layers 3..60 in a typical MoE model where the first
                few layers are dense).
            weight_names: Weight parameter names to prefetch
                (e.g., ["gate_up_proj", "down_proj"]).
            dwdp_rank: This instance's DWDP rank (0..dwdp_size-1).
            dwdp_size: Total number of DWDP ranks.
            contention_opt: If True, ``prefetch_layer`` issues a single
                ``cudaMemcpyBatchAsync`` per layer with sub-slices interleaved
                across peers in ``MEMCPY_BATCH_SLICE_BYTES`` (2 MiB) chunks
                to reduce single-NVLink-link contention.  Plans are cached
                per layer since peer ``data_ptr()`` and destination
                ``data_ptr()`` are stable after initialization.
            num_copy_streams: Copy streams that consecutive layer prefetches
                rotate over, so the host can enqueue further ahead.

        Raises:
            ValueError: If dwdp_rank is out of range or dwdp_size is invalid.
        """
        if dwdp_size <= 0:
            raise ValueError(f"dwdp_size must be positive, got {dwdp_size}")
        if dwdp_rank < 0 or dwdp_rank >= dwdp_size:
            raise ValueError(f"dwdp_rank must be in [0, {dwdp_size}), got {dwdp_rank}")

        self._weight_buffer = weight_buffer
        self._peer_views = peer_views
        self._peer_ranges = peer_ranges
        self._moe_layer_indices = sorted(moe_layer_indices)
        self._moe_layer_set = set(self._moe_layer_indices)
        self._weight_names = list(weight_names)
        self._dwdp_rank = dwdp_rank
        self._dwdp_size = dwdp_size

        # Storage chunk size of every peer's MNNVL handle.  Uniform across
        # ranks (Phase 1 made ``num_experts_per_worker`` the storage size for
        # every rank) — the variability lives in the *valid* sub-range
        # tracked by ``_peer_ranges``.
        self._experts_per_rank = weight_buffer.local_end - weight_buffer.local_start

        # Dedicated CUDA stream for P2P copy operations.
        # Using a separate stream allows copy/compute overlap.
        device = torch.device("cuda", weight_buffer.device_id)
        self._copy_stream = torch.cuda.Stream(device=device)
        self._copy_streams = [self._copy_stream] + [
            torch.cuda.Stream(device=device) for _ in range(num_copy_streams - 1)
        ]
        self._last_issued_buf: Optional[int] = None
        self._issue_seq = 0

        # Events: one pair per buffer slot.
        # prefetch_events[i]: recorded on copy_stream after P2P copy into slot i.
        #   Waited on by compute_stream (RAW — must finish copy before read).
        # consume_events[i]: recorded on compute_stream after forward using slot i.
        #   Waited on by copy_stream (WAR — must finish read before overwrite).
        slots = range(1 + max(map(weight_buffer.buffer_index_for_layer, self._moe_layer_indices)))
        self._prefetch_events: List[torch.cuda.Event] = [torch.cuda.Event() for _ in slots]
        self._consume_events: List[torch.cuda.Event] = [torch.cuda.Event() for _ in slots]
        self._transport = None

        # Initialize consume_events as "already signaled" so the first prefetch
        # does not stall. We record them on the current (default) stream, which
        # establishes them as completed from the copy_stream's perspective.
        current_stream = torch.cuda.current_stream(device)
        for event in self._consume_events:
            event.record(current_stream)

        # Batched contention-optimized prefetch.  Plans are stable after
        # initialization (peer data pointers + destination slice pointers
        # do not move during inference) so we cache one ``(dst_ptrs,
        # src_ptrs, sizes)`` tuple per layer to avoid host-side rebuild on
        # every prefetch.
        self._use_batched_prefetch = contention_opt
        self._batched_copy_plans: Dict[int, Tuple[List[int], List[int], List[int]]] = {}
        self._slice_bytes = pull_slice_bytes(dwdp_size)
        # Measurement only (A/B in one server lifetime): a file holding a slice size in bytes; when its
        # mtime changes the plans are rebuilt with that size. Unset in serving.
        self._slice_ctl = os.environ.get("TRTLLM_DWDP_PULL_SLICE_CTL") or None
        self._slice_ctl_mtime = None
        self._released = False
        # Positions in the MoE layer sequence of consecutive forward passes (p -> layer p % L);
        # a copy is issued in order once its slot is free, so the end of a pass pulls the next one.
        self._next_issue = 0
        self._next_bind = 0
        self._busy_slots = set()
        # Opt-in (TRTLLM_DWDP_PULL_STATS=<N>): time every layer's pull on its copy stream and how long the compute
        # stream waited for it; one log line every N forward passes (diagnostics, timing events; off: nothing).
        self._pull_stats = PullStats.from_env(
            self._moe_layer_indices[0] if self._moe_layer_indices else None
        )
        self._pull_bytes: Dict[int, int] = {}
        # Host cost of the batched pull: at DWDP16 (512 KiB slices) a layer is ~16K copy descriptors and the
        # runtime binding spends ~0.7-2 us each with the GIL held, so the executor thread spends ~0.6 s per pass
        # enqueueing pulls. TRTLLM_DWDP_PULL_CTYPES=1: call the driver entry point cuMemcpyBatchAsync through
        # ctypes with cached uint64 arrays (no per-element conversion; ctypes releases the GIL).
        # TRTLLM_DWDP_PULL_ISSUE_THREAD=1 (implies ctypes): a dedicated host thread issues the per-layer batches in
        # sequence order; the executor thread only queues them and, before binding a layer, waits until that
        # layer's batch and its prefetch event are enqueued (normally long done). Same copies, same order.
        # TRTLLM_DWDP_PULL_ISSUE_CHUNK=N: split a layer's batch into driver calls of <= N descriptors.
        self._device_id = weight_buffer.device_id
        self._issue_thread = None
        self._issue_err = None
        self._ct_plans: Dict[int, tuple] = {}
        self._ct_fn = None
        self._issue_chunk = int(os.environ.get("TRTLLM_DWDP_PULL_ISSUE_CHUNK", "0") or 0)
        use_thread = os.environ.get("TRTLLM_DWDP_PULL_ISSUE_THREAD", "0") == "1"
        if use_thread or os.environ.get("TRTLLM_DWDP_PULL_CTYPES", "0") == "1":
            self._init_ctypes()
        self._issue_cv = threading.Condition()
        self._issue_jobs = collections.deque()
        self._issue_enq = 0
        self._issue_done = 0
        self._buf_issue_seq: Dict[int, int] = {}
        self._issue_ctl_mtime = None
        if use_thread and self._use_batched_prefetch:
            self._start_issue_thread()
        # RING-SPLIT (TRTLLM_DWDP_SPLIT_LARGE=1, planned by the weight buffer): the pass is a sequence of units
        # (a layer, or one part of a split layer); unit u uses ring slot unit_slot(u). None: today's per-layer ring.
        self._units = weight_buffer.split_units() if hasattr(weight_buffer, "split_units") else None
        if self._units is not None:
            self._unit_slots = [weight_buffer.unit_slot(u) for u in range(len(self._units))]
            self._first_unit = {}
            for u, (layer, _) in enumerate(self._units):
                self._first_unit.setdefault(layer, u)
            self._split_done = set()
            if self._pull_stats is not None:
                self._pull_stats = PullStats(self._pull_stats.every, 0)  # keyed by unit index

        logger.info(
            f"[DWDPWeightManager] Initialized: rank={dwdp_rank}/{dwdp_size}, "
            f"moe_layers={len(self._moe_layer_indices)}, "
            f"weights={self._weight_names}, "
            f"experts_per_rank={self._experts_per_rank}, "
            f"contention_opt={contention_opt}, pull_slice_bytes={self._slice_bytes}, "
            "pull_issue="
            f"{'thread' if self._issue_thread is not None else ('ctypes' if self._ct_fn is not None else 'binding')}"
        )

    def _start_issue_thread(self) -> None:
        if self._ct_fn is None:
            self._init_ctypes()
        self._issue_thread = threading.Thread(
            target=self._issue_loop, name="dwdp-pull-issue", daemon=True
        )
        self._issue_thread.start()

    def _poll_issue_ctl(self) -> None:
        """Measurement only (A/B in one server lifetime): the third token of the slice ctl file selects the
        issue path: inline (runtime binding), ct (ctypes, executor thread) or thread (ctypes, issue thread)."""
        try:
            mt = os.stat(self._slice_ctl).st_mtime_ns
        except OSError:
            return
        if mt == self._issue_ctl_mtime:
            return
        self._issue_ctl_mtime = mt
        try:
            v = open(self._slice_ctl).read().split()
        except OSError:
            return
        mode = v[2] if len(v) > 2 else "inline"
        if self._issue_thread is not None and mode != "thread":
            self._wait_issued(None)
            with self._issue_cv:
                self._issue_jobs.append(None)
                self._issue_cv.notify_all()
            self._issue_thread.join(timeout=60)
            self._issue_thread = None
        if mode == "inline":
            self._ct_fn = None
        elif mode == "ct":
            if self._ct_fn is None:
                self._init_ctypes()
        elif mode == "thread" and self._issue_thread is None and self._use_batched_prefetch:
            self._start_issue_thread()
        logger.info(f"[DWDPWeightManager] pull issue mode -> {mode} (ctl file)")

    @property
    def weight_buffer(self) -> WeightBuffer:
        """The underlying WeightBuffer."""
        return self._weight_buffer

    @property
    def dwdp_rank(self) -> int:
        """This instance's DWDP rank."""
        return self._dwdp_rank

    @property
    def dwdp_size(self) -> int:
        """Total number of DWDP ranks."""
        return self._dwdp_size

    def is_moe_layer(self, layer_idx: int) -> bool:
        """Check if a given layer index is a MoE layer.

        Args:
            layer_idx: Decoder layer index to check.

        Returns:
            True if layer_idx is a MoE layer managed by this instance.
        """
        return layer_idx in self._moe_layer_set

    def prefetch_layer(self, layer_idx: int) -> None:
        """Kick off async P2P copies for all remote expert slices of a layer.

        Switches to the copy_stream, waits for the consume_event on the target
        buffer slot (WAR hazard — ensures compute has finished reading the slot),
        then issues P2P copies from peer MNNVL views into the WeightBuffer's
        remote slices. Finally, records a prefetch_event so the compute stream
        can wait for the copy to complete.

        Two implementations dispatch on ``self._use_batched_prefetch`` (set
        from ``DwdpConfig.contention_opt``): the default per-slice path
        issues one ``torch.Tensor.copy_`` per peer chunk, while the batched
        path collapses all chunks into a single ``cudaMemcpyBatchAsync``
        call whose sub-slices round-robin across peers in 2 MiB chunks to
        limit single-NVLink-link contention.

        This method returns immediately — all GPU work is enqueued on
        copy_stream and does not block the CPU.

        Args:
            layer_idx: MoE layer index to prefetch. Must be in moe_layer_indices.

        Raises:
            KeyError: If layer_idx is not a valid MoE layer.
        """
        if layer_idx not in self._moe_layer_set:
            raise KeyError(
                f"Layer {layer_idx} is not a MoE layer. Valid layers: {self._moe_layer_indices}"
            )

        if self._slice_ctl is not None:
            self._poll_issue_ctl()
        buf_idx = self._weight_buffer.buffer_index_for_layer(layer_idx)
        stream = self._copy_streams[self._issue_seq % len(self._copy_streams)]
        self._issue_seq += 1
        last_buf = self._last_issued_buf if len(self._copy_streams) > 1 else None
        self._last_issued_buf = buf_idx

        if getattr(self, "_issue_thread", None) is not None:
            with self._issue_cv:
                self._issue_enq += 1
                self._buf_issue_seq[buf_idx] = self._issue_enq
                self._issue_jobs.append((self._issue_enq, layer_idx, buf_idx, stream, last_buf))
                self._issue_cv.notify_all()
        else:
            self._issue_prefetch(layer_idx, buf_idx, stream, last_buf)

        logger.debug(
            f"[DWDPWeightManager] Prefetch enqueued: layer={layer_idx}, buf_slot={buf_idx}"
        )

    def _issue_prefetch(
        self, layer_idx: int, buf_idx: int, stream: torch.cuda.Stream, last_buf
    ) -> None:
        """Enqueue one layer's pull on ``stream`` (on the executor thread, or on the issue thread)."""
        if isinstance(layer_idx, tuple):  # RING-SPLIT unit ("unit", u)
            self._issue_unit(layer_idx[1], buf_idx, stream, last_buf)
            return
        with torch.cuda.stream(stream):
            # WAR hazard: wait until compute finishes reading this buffer slot
            # before overwriting it with new P2P data.
            for slot in self._ring_slots(buf_idx):
                stream.wait_event(self._consume_events[slot])
            # Several copy streams: keep the copies in issue order (start after the previous layer's copies).
            if last_buf is not None:
                stream.wait_event(self._prefetch_events[last_buf])

            stats = getattr(self, "_pull_stats", None)  # (managers built without __init__: tests)
            if stats is not None:
                t0 = stats.mark(stream)
            if self._use_batched_prefetch:
                self._prefetch_layer_batched(layer_idx, stream)
            else:
                self._prefetch_layer_per_slice(layer_idx)

            # RAW signal: record event so compute_stream knows copy is done.
            self._prefetch_events[buf_idx].record(stream)
            if stats is not None:
                stats.issued(layer_idx, t0, stats.mark(stream), self._layer_pull_bytes(layer_idx))

    def _issue_loop(self) -> None:
        """Issue thread: enqueue the queued layer pulls in order (TRTLLM_DWDP_PULL_ISSUE_THREAD=1)."""
        torch.cuda.set_device(self._device_id)
        while True:
            with self._issue_cv:
                while not self._issue_jobs:
                    self._issue_cv.wait()
                job = self._issue_jobs.popleft()
            if job is None:
                return
            seq, layer_idx, buf_idx, stream, last_buf = job
            try:
                self._issue_prefetch(layer_idx, buf_idx, stream, last_buf)
            except BaseException as exc:  # noqa: BLE001 - re-raised on the executor thread
                self._issue_err = exc
            with self._issue_cv:
                self._issue_done = seq
                self._issue_cv.notify_all()

    def _wait_issued(self, buf_idx: Optional[int] = None) -> None:
        """Executor thread: block until the pull last queued for ``buf_idx`` (None: every queued pull) is enqueued."""
        if getattr(self, "_issue_thread", None) is None:
            return
        with self._issue_cv:
            need = self._issue_enq if buf_idx is None else self._buf_issue_seq.get(buf_idx, 0)
            while self._issue_done < need and self._issue_err is None:
                self._issue_cv.wait()
        if self._issue_err is not None:
            raise RuntimeError(f"DWDP pull issue thread failed: {self._issue_err!r}")

    def _init_ctypes(self) -> None:
        from cuda.bindings import driver as cu

        err, ver = cu.cuDriverGetVersion()
        r = cu.cuGetProcAddress(
            b"cuMemcpyBatchAsync", ver, cu.CUdriverProcAddress_flags.CU_GET_PROC_ADDRESS_DEFAULT
        )
        self._ct_fn = ctypes.CFUNCTYPE(
            ctypes.c_int,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.c_void_p,
        )(int(r[1]))
        attr = cu.CUmemcpyAttributes()
        attr.srcAccessOrder = cu.CUmemcpySrcAccessOrder.CU_MEMCPY_SRC_ACCESS_ORDER_STREAM
        self._ct_attr = attr  # keep alive
        import numpy as np

        self._ct_idx = np.zeros(1, dtype=np.uint64)

    def _prefetch_layer_per_slice(self, layer_idx: int) -> None:
        """Default prefetch: one ``torch.Tensor.copy_`` per peer chunk."""
        for name in self._weight_buffer.weight_names(layer_idx):
            remote_slices = self._weight_buffer.get_remote_slices(layer_idx, name)
            for dst_slice, expert_start, expert_end in remote_slices:
                # A remote slice may span multiple peer ranks.  Walk
                # the destination range and dispatch each contiguous
                # sub-chunk to the peer that owns it.  ``lookup_owner``
                # picks the lowest-rank owner (matters under redundancy
                # where multiple peers cover the same expert id).
                cursor = expert_start
                dst_offset = 0
                while cursor < expert_end:
                    peer_rank = lookup_owner(cursor, self._peer_ranges)
                    peer_local_start, peer_local_end = self._peer_ranges[peer_rank]
                    local_offset = cursor - peer_local_start
                    # Stop at the first of: end of the destination
                    # remote slice, or end of this peer's valid range.
                    # Crossing the latter means the next expert is
                    # owned by a different peer (or by *us*, which
                    # would be a bug since this is the *remote* slice).
                    chunk_end = min(expert_end, peer_local_end)
                    n = chunk_end - cursor

                    peer_key = (peer_rank, layer_idx, name)
                    src_tensor = self._peer_views[peer_key]
                    dst_slice[dst_offset : dst_offset + n].copy_(
                        src_tensor[local_offset : local_offset + n]
                    )
                    dst_offset += n
                    cursor = chunk_end

    def _build_batched_prefetch_copy_plan(
        self, layer_idx: int
    ) -> Tuple[List[int], List[int], List[int]]:
        """Build a per-layer ``cudaMemcpyBatchAsync`` plan.

        Strategy: collect every ``(dst_ptr, src_ptr, size_bytes)`` triple
        from the same per-slice / per-peer walk used by
        ``_prefetch_layer_per_slice``, then split each peer's contiguous
        chunks into ``MEMCPY_BATCH_SLICE_BYTES`` (2 MiB) sub-slices and
        interleave them across peers in round-robin order.  Interleaving
        is what limits single-NVLink-link contention — at any moment the
        in-flight memcpys touch every peer link rather than saturating one.

        Returns:
            Three parallel lists ``(dst_ptrs, src_ptrs, sizes)`` of the
            same length, suitable for ``cudaMemcpyBatchAsync``.
        """
        # Step 1: collect per-peer ``(dst_ptr, src_ptr, total_size)`` triples.
        peer_triples: Dict[int, List[Tuple[int, int, int]]] = {}
        for name in self._weight_buffer.weight_names(layer_idx):
            remote_slices = self._weight_buffer.get_remote_slices(layer_idx, name)
            for dst_slice, expert_start, expert_end in remote_slices:
                cursor = expert_start
                dst_offset = 0
                while cursor < expert_end:
                    peer_rank = lookup_owner(cursor, self._peer_ranges)
                    peer_local_start, peer_local_end = self._peer_ranges[peer_rank]
                    local_offset = cursor - peer_local_start
                    chunk_end = min(expert_end, peer_local_end)
                    n = chunk_end - cursor

                    peer_key = (peer_rank, layer_idx, name)
                    src_tensor = self._peer_views[peer_key]
                    dst_sub = dst_slice[dst_offset : dst_offset + n]
                    src_sub = src_tensor[local_offset : local_offset + n]
                    size_bytes = dst_sub.numel() * dst_sub.element_size()

                    peer_triples.setdefault(peer_rank, []).append(
                        (dst_sub.data_ptr(), src_sub.data_ptr(), size_bytes)
                    )

                    dst_offset += n
                    cursor = chunk_end

        # Step 2: split each per-peer triple into 2 MiB sub-slices.
        peer_subslices: Dict[int, List[Tuple[int, int, int]]] = {}
        for peer, triples in peer_triples.items():
            sub_list: List[Tuple[int, int, int]] = []
            for dst_ptr, src_ptr, total in triples:
                offset = 0
                while offset < total:
                    sz = min(self._slice_bytes, total - offset)
                    sub_list.append((dst_ptr + offset, src_ptr + offset, sz))
                    offset += sz
            peer_subslices[peer] = sub_list

        # Step 3: round-robin across peers (or across the peers of each rotated group in turn).
        return interleave_peers(peer_subslices)

    def _prefetch_layer_batched(self, layer_idx: int, stream: torch.cuda.Stream) -> None:
        """Batched prefetch: one ``cudaMemcpyBatchAsync`` per layer."""
        if self._slice_ctl is not None:
            try:
                mt = os.stat(self._slice_ctl).st_mtime_ns
            except OSError:
                mt = None
            if mt is not None and mt != self._slice_ctl_mtime:
                self._slice_ctl_mtime = mt
                try:
                    sb = int(open(self._slice_ctl).read().split()[0])
                except (OSError, ValueError, IndexError):
                    sb = self._slice_bytes
                if sb != self._slice_bytes:
                    logger.info(
                        f"[DWDPWeightManager] pull slice {self._slice_bytes} -> {sb} bytes (ctl file)"
                    )
                    self._slice_bytes = sb
                    self._batched_copy_plans.clear()
        plan = self._batched_copy_plans.get(layer_idx)
        if plan is None:
            plan = self._build_batched_prefetch_copy_plan(layer_idx)
            self._batched_copy_plans[layer_idx] = plan

        dst_ptrs, src_ptrs, sizes = plan
        if not dst_ptrs:
            return

        if getattr(self, "_ct_fn", None) is not None:
            arrs = self._ct_plans.get(layer_idx)
            if arrs is None or arrs[3] is not plan:
                import numpy as np

                arrs = (
                    np.array(dst_ptrs, dtype=np.uint64),
                    np.array(src_ptrs, dtype=np.uint64),
                    np.array(sizes, dtype=np.uint64),
                    plan,
                )
                self._ct_plans[layer_idx] = arrs
            nd, ns, nz, _ = arrs
            n = len(nd)
            step = self._issue_chunk if self._issue_chunk > 0 else n
            attr_ptr = int(self._ct_attr.getPtr())
            for a in range(0, n, step):
                m = min(step, n - a)
                err = self._ct_fn(
                    nd.ctypes.data + 8 * a,
                    ns.ctypes.data + 8 * a,
                    nz.ctypes.data + 8 * a,
                    m,
                    attr_ptr,
                    self._ct_idx.ctypes.data,
                    1,
                    stream.cuda_stream,
                )
                if err != 0:
                    raise RuntimeError(
                        f"cuMemcpyBatchAsync failed for DWDP prefetch (layer={layer_idx}, copies={m}): {err}"
                    )
            return

        # Imported lazily because ``cuda.bindings.runtime`` is a heavy
        # binding and the default per-slice path does not need it.
        from cuda.bindings import runtime as cudart

        attr = cudart.cudaMemcpyAttributes()
        attr.srcAccessOrder = cudart.cudaMemcpySrcAccessOrder.cudaMemcpySrcAccessOrderStream
        (err,) = cudart.cudaMemcpyBatchAsync(
            dst_ptrs,
            src_ptrs,
            sizes,
            len(dst_ptrs),
            [attr],
            [0],
            1,
            stream.cuda_stream,
        )
        if err != cudart.cudaError_t.cudaSuccess:
            raise RuntimeError(
                f"cudaMemcpyBatchAsync failed for DWDP prefetch (layer="
                f"{layer_idx}, copies={len(dst_ptrs)}): {err}"
            )

    def wait_and_bind(self, backend_module: torch.nn.Module, layer_idx: int) -> None:
        """Wait for prefetch completion and bind weight tensors to the module.

        On the compute stream:
            1. Wait for prefetch_events[buf_idx] (RAW — copy must finish before read).
            2. Bind each weight's full tensor (local zero-copy + remote P2P data)
               as the param.data of the backend module's corresponding attribute.

        The matching WAR signal is deliberately recorded by ``record_compute``
        after the MoE kernel has been enqueued. Recording it here would place the
        event before the kernel on the compute stream and could let the copy
        stream overwrite a slot while that kernel is still reading it.

        Args:
            backend_module: The MoE backend module whose weight parameters will
                be rebound. Must have attributes matching self._weight_names
                (e.g., backend_module.gate_up_proj, backend_module.down_proj).
            layer_idx: MoE layer index whose weights to bind.

        Raises:
            KeyError: If layer_idx is not a valid MoE layer.
            AttributeError: If backend_module lacks a required weight attribute.
        """
        if layer_idx not in self._moe_layer_set:
            raise KeyError(
                f"Layer {layer_idx} is not a MoE layer. Valid layers: {self._moe_layer_indices}"
            )
        if getattr(self, "_units", None) is not None:
            self._wait_and_bind_units(backend_module, layer_idx)
            return

        buf_idx = self._weight_buffer.buffer_index_for_layer(layer_idx)
        compute_stream = torch.cuda.current_stream(
            torch.device("cuda", self._weight_buffer.device_id)
        )
        num_layers = len(self._moe_layer_indices)
        if layer_idx != self._moe_layer_indices[self._next_bind % num_layers]:
            # A pass stopped inside the sequence: drop its copies and restart at this layer.
            self._wait_issued(None)
            torch.cuda.synchronize(self._weight_buffer.device_id)
            self._next_bind = self._next_issue = self._moe_layer_indices.index(layer_idx)
            self._busy_slots.clear()
            if getattr(self, "_pull_stats", None) is not None:
                self._pull_stats.reset()  # (the dropped copies are never bound)
        self.start_forward()

        # RAW hazard: wait until P2P copy into this slot is complete
        # before the forward pass reads the data.
        stats = getattr(self, "_pull_stats", None)
        if stats is not None:
            stats.needed(layer_idx, stats.mark(compute_stream))
        self._wait_issued(buf_idx)
        compute_stream.wait_event(self._prefetch_events[buf_idx])

        # Bind full [num_experts, ...] tensors to the backend module's parameters.
        # The tensor is a composite view: local region is zero-copy MNNVL,
        # remote regions contain the freshly P2P-copied expert weights.
        for name in self._weight_buffer.weight_names(layer_idx):
            full_tensor = self._weight_buffer.get_full_tensor(layer_idx, name)
            param = getattr(backend_module, name)
            param.data = full_tensor

        logger.debug(f"[DWDPWeightManager] Bound weights: layer={layer_idx}, buf_slot={buf_idx}")

    def record_compute(self, layer_idx: int) -> None:
        """Record that the current layer has finished consuming its buffer slot.

        This method must be called after the layer's MoE kernel is enqueued on
        the current compute stream. CUDA stream ordering then guarantees that
        the consume event cannot complete until the kernel has stopped reading
        the slot. The copy stream waits on this event before reusing the slot,
        and the copies this frees are issued now.

        Args:
            layer_idx: MoE layer whose compute was just enqueued.
        """
        if layer_idx not in self._moe_layer_set:
            raise KeyError(
                f"Layer {layer_idx} is not a MoE layer. Valid layers: {self._moe_layer_indices}"
            )
        if getattr(self, "_units", None) is not None:
            self._record_compute_units(layer_idx)
            return

        buf_idx = self._weight_buffer.buffer_index_for_layer(layer_idx)
        compute_stream = torch.cuda.current_stream(
            torch.device("cuda", self._weight_buffer.device_id)
        )
        for slot in self._ring_slots(buf_idx):
            self._consume_events[slot].record(compute_stream)
        logger.debug(f"[DWDPWeightManager] Compute recorded: layer={layer_idx}, buf_slot={buf_idx}")
        self._busy_slots.difference_update(self._ring_slots(buf_idx))
        self._next_bind += 1
        self.start_forward()

    def start_forward(self) -> None:
        """Issue, in sequence order, every copy whose buffer slot is free."""
        if getattr(self, "_units", None) is not None:
            self._start_forward_units()
            return
        num_layers = len(self._moe_layer_indices)
        while True:
            layer_idx = self._moe_layer_indices[self._next_issue % num_layers]
            slots = self._ring_slots(self._weight_buffer.buffer_index_for_layer(layer_idx))
            if self._busy_slots.intersection(slots):
                return
            self._busy_slots.update(slots)
            self.prefetch_layer(layer_idx)
            self._next_issue += 1

    # --- RING-SPLIT (TRTLLM_DWDP_SPLIT_LARGE=1): units instead of layers ---

    def _compute_stream(self):
        return torch.cuda.current_stream(torch.device("cuda", self._weight_buffer.device_id))

    def _start_forward_units(self) -> None:
        """Issue, in unit order, every unit pull whose ring slot is free."""
        n = len(self._units)
        while True:
            u = self._next_issue % n
            slot = self._unit_slots[u]
            if slot in self._busy_slots:
                return
            self._busy_slots.add(slot)
            self._prefetch_unit(u)
            self._next_issue += 1

    def _prefetch_unit(self, u: int) -> None:
        if self._slice_ctl is not None:
            self._poll_issue_ctl()
        buf_idx = self._unit_slots[u]
        stream = self._copy_streams[self._issue_seq % len(self._copy_streams)]
        self._issue_seq += 1
        last_buf = self._last_issued_buf if len(self._copy_streams) > 1 else None
        self._last_issued_buf = buf_idx
        if self._issue_thread is not None:
            with self._issue_cv:
                self._issue_enq += 1
                self._buf_issue_seq[buf_idx] = self._issue_enq
                self._issue_jobs.append((self._issue_enq, ("unit", u), buf_idx, stream, last_buf))
                self._issue_cv.notify_all()
        else:
            self._issue_unit(u, buf_idx, stream, last_buf)

    def _issue_unit(self, u: int, buf_idx: int, stream: torch.cuda.Stream, last_buf) -> None:
        """Enqueue unit ``u``'s pull on ``stream``: a whole layer, or one part of a split layer."""
        layer_idx, part = self._units[u]
        with torch.cuda.stream(stream):
            stream.wait_event(self._consume_events[buf_idx])
            if last_buf is not None:
                stream.wait_event(self._prefetch_events[last_buf])
            stats = self._pull_stats
            if stats is not None:
                t0 = stats.mark(stream)
            if part is None:
                if self._use_batched_prefetch:
                    self._prefetch_layer_batched(layer_idx, stream)
                else:
                    self._prefetch_layer_per_slice(layer_idx)
                nbytes = self._layer_pull_bytes(layer_idx) if stats is not None else 0
            else:
                plan = self._part_plan(layer_idx, part)
                self._run_plan((layer_idx, part), plan, stream)
                nbytes = int(sum(plan[2]))
            self._prefetch_events[buf_idx].record(stream)
            if stats is not None:
                stats.issued(u, t0, stats.mark(stream), nbytes)

    def _part_plan(self, layer_idx: int, part: int):
        """``(dst, src, size)`` of one part: each piece's experts from its owner into the part view, sliced and
        interleaved across peers like a layer's plan."""
        key = (layer_idx, part)
        plan = self._batched_copy_plans.get(key)
        if plan is not None:
            return plan
        wb = self._weight_buffer
        per_peer: Dict[int, List[Tuple[int, int, int]]] = {}
        for name in wb.weight_names(layer_idx):
            view = wb.part_view(layer_idx, part, name)
            pos = 0
            for owner, a, b in wb.split_parts(layer_idx)[part]:
                peer_start = self._peer_ranges[owner][0]
                src = self._peer_views[(owner, layer_idx, name)][a - peer_start : b - peer_start]
                dst = view[pos : pos + b - a]
                total = dst.numel() * dst.element_size()
                lst = per_peer.setdefault(owner, [])
                off = 0
                while off < total:
                    sz = min(self._slice_bytes, total - off)
                    lst.append((dst.data_ptr() + off, src.data_ptr() + off, sz))
                    off += sz
                pos += b - a
        plan = interleave_peers(per_peer)
        self._batched_copy_plans[key] = plan
        return plan

    def _run_plan(self, key, plan, stream: torch.cuda.Stream) -> None:
        """Issue a cached ``(dst, src, size)`` plan as one batched copy (ctypes when enabled)."""
        dst_ptrs, src_ptrs, sizes = plan
        if not dst_ptrs:
            return
        if self._ct_fn is not None:
            arrs = self._ct_plans.get(key)
            if arrs is None or arrs[3] is not plan:
                import numpy as np

                arrs = (
                    np.array(dst_ptrs, dtype=np.uint64),
                    np.array(src_ptrs, dtype=np.uint64),
                    np.array(sizes, dtype=np.uint64),
                    plan,
                )
                self._ct_plans[key] = arrs
            nd, ns, nz, _ = arrs
            n = len(nd)
            step = self._issue_chunk if self._issue_chunk > 0 else n
            attr_ptr = int(self._ct_attr.getPtr())
            for a in range(0, n, step):
                m = min(step, n - a)
                err = self._ct_fn(
                    nd.ctypes.data + 8 * a,
                    ns.ctypes.data + 8 * a,
                    nz.ctypes.data + 8 * a,
                    m,
                    attr_ptr,
                    self._ct_idx.ctypes.data,
                    1,
                    stream.cuda_stream,
                )
                if err != 0:
                    raise RuntimeError(
                        f"cuMemcpyBatchAsync failed for DWDP prefetch ({key}, copies={m}): {err}"
                    )
            return
        from cuda.bindings import runtime as cudart

        attr = cudart.cudaMemcpyAttributes()
        attr.srcAccessOrder = cudart.cudaMemcpySrcAccessOrder.cudaMemcpySrcAccessOrderStream
        (err,) = cudart.cudaMemcpyBatchAsync(
            dst_ptrs, src_ptrs, sizes, len(dst_ptrs), [attr], [0], 1, stream.cuda_stream
        )
        if err != cudart.cudaError_t.cudaSuccess:
            raise RuntimeError(
                f"cudaMemcpyBatchAsync failed for DWDP prefetch ({key}, copies={len(dst_ptrs)}): {err}"
            )

    def _sync_units_to(self, layer_idx: int) -> None:
        """The pass must be at ``layer_idx``'s first unit; otherwise drop the queued copies and restart there."""
        u0 = self._first_unit[layer_idx]
        if self._next_bind % len(self._units) != u0:
            self._wait_issued(None)
            torch.cuda.synchronize(self._weight_buffer.device_id)
            self._next_bind = self._next_issue = u0
            self._busy_slots.clear()
            self._split_done.clear()
            if self._pull_stats is not None:
                self._pull_stats.reset()

    def _wait_and_bind_units(self, backend_module: torch.nn.Module, layer_idx: int) -> None:
        self._sync_units_to(layer_idx)
        self._start_forward_units()
        u0 = self._first_unit[layer_idx]
        if not self._weight_buffer.is_split_layer(layer_idx):
            slot = self._unit_slots[u0]
            compute_stream = self._compute_stream()
            if self._pull_stats is not None:
                self._pull_stats.needed(u0, self._pull_stats.mark(compute_stream))
            self._wait_issued(slot)
            compute_stream.wait_event(self._prefetch_events[slot])
        else:
            self._split_done.discard(layer_idx)
        # A split layer binds without waiting: its windowed call waits per part (wait_part).
        for name in self._weight_buffer.weight_names(layer_idx):
            getattr(backend_module, name).data = self._weight_buffer.get_full_tensor(
                layer_idx, name
            )

    def wait_part(self, layer_idx: int, part: int) -> None:
        """Compute stream waits for part ``part`` of split layer ``layer_idx`` (must be the next unit to bind)."""
        u = self._first_unit[layer_idx] + part
        if self._next_bind % len(self._units) != u:
            raise RuntimeError(
                f"DWDP RING-SPLIT: layer {layer_idx} part {part} is not the next unit "
                f"({self._next_bind % len(self._units)} != {u}); parts must run once, in order"
            )
        slot = self._unit_slots[u]
        compute_stream = self._compute_stream()
        if self._pull_stats is not None:
            self._pull_stats.needed(u, self._pull_stats.mark(compute_stream))
        self._wait_issued(slot)
        compute_stream.wait_event(self._prefetch_events[slot])

    def done_part(self, layer_idx: int, part: int) -> None:
        """After part ``part``'s kernel is enqueued: release its slot and issue the pulls this unblocks."""
        u = self._first_unit[layer_idx] + part
        slot = self._unit_slots[u]
        self._consume_events[slot].record(self._compute_stream())
        self._busy_slots.discard(slot)
        self._next_bind += 1
        if u + 1 == len(self._units) or self._units[u + 1][0] != layer_idx:
            self._split_done.add(layer_idx)
        self._start_forward_units()

    def num_parts(self, layer_idx: int) -> int:
        return len(self._weight_buffer.split_parts(layer_idx))

    def split_windows(
        self, layer_idx: int, gemm1_weights: torch.Tensor, gemm2_weights: torch.Tensor
    ):
        """The windows of split layer ``layer_idx``: the local experts (no wait), then each part."""
        from .split_moe import Window

        wb = self._weight_buffer
        ls, le = wb.local_start, wb.local_end
        wins = []
        g1, g2 = "w3_w1_weight", "w2_weight"
        for p in range(self.num_parts(layer_idx)):
            v1, v2 = wb.part_view(layer_idx, p, g1), wb.part_view(layer_idx, p, g2)
            wins.append(
                Window(
                    v1,
                    v2,
                    0,
                    v1.shape[0],
                    wb.part_lut(layer_idx, p),
                    wait=(lambda p=p: self.wait_part(layer_idx, p)),
                    done=(lambda p=p: self.done_part(layer_idx, p)),
                )
            )
        wins.insert(
            wb.local_window_position(layer_idx),
            Window(gemm1_weights[ls:le], gemm2_weights[ls:le], ls, le - ls),
        )
        return wins

    def _record_compute_units(self, layer_idx: int) -> None:
        compute_stream = self._compute_stream()
        u0 = self._first_unit[layer_idx]
        n = len(self._units)
        if self._weight_buffer.is_split_layer(layer_idx):
            # Parts the windowed call did not release (a call that ran unsplit, or no call): release them now.
            while (
                layer_idx not in self._split_done
                and self._next_bind % n >= u0
                and self._units[self._next_bind % n][0] == layer_idx
            ):
                p = self._next_bind % n - u0
                self.wait_part(layer_idx, p)
                self.done_part(layer_idx, p)
            self._split_done.discard(layer_idx)
            return
        slot = self._unit_slots[u0]
        self._consume_events[slot].record(compute_stream)
        self._busy_slots.discard(slot)
        self._next_bind += 1
        self._start_forward_units()

    def _layer_pull_bytes(self, layer_idx: int) -> int:
        """Bytes a layer's prefetch copies from its peers (cached per layer; for the pull statistics)."""
        cache = self._pull_bytes
        if layer_idx not in cache:
            plan = self._batched_copy_plans.get(
                layer_idx
            ) or self._build_batched_prefetch_copy_plan(layer_idx)
            cache[layer_idx] = int(sum(plan[2]))
        return cache[layer_idx]

    def _ring_slots(self, buf_idx: int):
        """Ring slots whose pages buffer slot ``buf_idx`` maps."""
        num_slots = self._weight_buffer.num_slots
        return range(num_slots) if buf_idx >= num_slots else (buf_idx,)

    def release(self) -> None:
        """Synchronize outstanding work and release all owned VMM resources."""
        if self._released:
            return
        if getattr(self, "_issue_thread", None) is not None:
            with self._issue_cv:
                self._issue_jobs.append(None)
                self._issue_cv.notify_all()
            self._issue_thread.join(timeout=60)
            self._issue_thread = None

        # Teardown is outside the inference hot path. A device synchronization
        # makes both compute and copy-stream users of the composite VA quiescent
        # before unmapping it.
        torch.cuda.synchronize(self._weight_buffer.device_id)
        self._peer_views.clear()
        try:
            self._weight_buffer.release()
        finally:
            # The transport owns MNNVL handles that outlive the process, so free
            # them even when the buffer release raises; the buffer error stays in
            # flight. Mark released either way so __del__ does not retry a call
            # that just failed.
            if self._transport is not None:
                try:
                    self._transport.release()
                except Exception:  # noqa: BLE001 - must not mask the buffer error
                    logger.error(
                        f"[DWDPWeightManager] Transport release failed\n{traceback.format_exc()}"
                    )
                self._transport = None
            self._batched_copy_plans.clear()
            self._released = True

    def __del__(self) -> None:
        """Best-effort fallback for callers that miss explicit teardown."""
        try:
            self.release()
        except Exception as exc:
            logger.debug(f"[DWDPWeightManager] __del__ release failed: {exc!r}")
