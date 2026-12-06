# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Family-level host/runtime hooks for Mistral Large 4 deployments.

Provides unified :class:`RuntimeHooks` builders shared across TP, TEP, and DEP
ModelCores without cross-ModelCore imports or model-specific boolean fields on
:class:`RuntimeHooks`:

- NUMA-local exclusive executor thread pinning (respecting
  ``TLLM_NUMA_AWARE_WORKER_AFFINITY``, avoiding CPU 0, evicting other process
  threads from the reserved core and its SMT siblings, and restoring masks on
  shutdown) and 200 us Python thread switch interval (:class:`Ml4ExecutorEvents`);
- :class:`MistralLarge4PerfCacheManager` (subclass of
  :class:`MistralLarge4CacheManager`) preserving the owner-only ``fp8_ds_mla``
  latent pool while skipping unchanged KV block-offset uploads and patching
  small page-boundary spans incrementally through ``step_inputs`` or a
  NUMA-local pinned ring;
- :class:`MistralLarge4SteadyDSABackend` / :class:`MistralLarge4SteadyDSAMetadata`
  implementing the standard ``supports_steady_decode_step`` and
  ``prepare_steady_decode_step`` hooks so steady pure-decode steps patch
  indexer block tables incrementally and defer derived metadata recomputed
  inside ``on_update_kv_lens``;
- Single-launch Triton :func:`fused_spec_offsets_op` plugged into
  ``RuntimeHooks.spec_offsets_op``.

Invocation lifecycle: each SM107 ModelCore assigns ``self.runtime_hooks`` in
``__init__``; ``PyExecutor`` / ``ModelEngine`` read it via ``runtime_hooks_of(model)``
at KV-cache & attention-backend creation (``pyexecutor/_util.py``, ``engine/model_setup.py``),
decoder runner init (``engine/runners/decoder/{runner,inputs,metadata}.py``), executor
lifecycle boundaries (``py_executor.py``: ``after_warmup``, ``before_overlap_loop``,
``at_shutdown``), and per-step decode input preparation (``inputs.py``: ``spec_offsets_op``).
"""

from __future__ import annotations

import ctypes
import os
import sys
import threading
import weakref
from dataclasses import dataclass
from typing import Callable, List, Optional, Sequence

import numpy as np
import torch

from tensorrt_llm._torch.attention.backends.interface import AttentionMetadata
from tensorrt_llm._torch.attention.backends.sparse.dsa.backend import DSATrtllmAttention
from tensorrt_llm._torch.attention.backends.sparse.dsa.metadata import DSAtrtllmAttentionMetadata
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.cache.cache_manager import (
    MistralLarge4CacheManager,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.dspark.ctx_ops import (
    fused_spec_offsets_op,
)
from tensorrt_llm._torch.pyexecutor import h2d_cache, step_inputs
from tensorrt_llm._torch.pyexecutor.runtime_hooks import RuntimeHooks
from tensorrt_llm._torch.utils import get_global_attrs, get_model_extra_attrs
from tensorrt_llm._utils import maybe_pin_memory, prefer_pinned
from tensorrt_llm.bindings.internal.batch_manager import CacheType as CacheTypeCpp
from tensorrt_llm.bindings.internal.batch_manager.kv_cache_manager_v2_utils import (
    copy_batch_block_offsets_to_device,
)
from tensorrt_llm.logger import logger
from tensorrt_llm.runtime.kv_cache_manager_v2 import BAD_PAGE_INDEX

try:
    from tensorrt_llm._torch.pyexecutor.numa_pinned import (
        gpu_numa_node,
        numa_node_cpus,
        numa_pinned_empty,
    )
except ImportError:

    def gpu_numa_node(*_args, **_kwargs) -> Optional[int]:
        return None

    def numa_node_cpus(*_args, **_kwargs) -> Optional[set[int]]:
        return None

    def numa_pinned_empty(
        *shape: int,
        dtype: torch.dtype,
        device: Optional[int | torch.device] = None,
        pin_memory: Optional[bool] = None,
    ) -> torch.Tensor:
        del device
        pin = prefer_pinned() if pin_memory is None else bool(pin_memory)
        if not pin:
            return torch.empty(*shape, dtype=dtype, device="cpu", pin_memory=False)
        return torch.empty(*shape, dtype=dtype, device="cpu", pin_memory=prefer_pinned())


__all__ = [
    "GIL_SWITCH_US",
    "PIN_REFRESH_ITERS",
    "ExecutorThreadPin",
    "MistralLarge4PerfCacheManager",
    "MistralLarge4SteadyDSABackend",
    "MistralLarge4SteadyDSAMetadata",
    "Ml4ExecutorEvents",
    "build_dep_runtime_hooks",
    "build_tep_runtime_hooks",
    "build_tp_runtime_hooks",
    "fused_spec_offsets_op",
    "gpu_numa_node",
    "numa_node_cpus",
    "physical_gpu_index",
    "pin_executor_cpu",
    "smt_siblings",
]

_LOG = "ML4 runtime"

# Python thread switch interval while serving (interpreter default is 5000 us).
GIL_SWITCH_US = 200.0
# Iterations between scans that move newly spawned threads off the executor CPU.
PIN_REFRESH_ITERS = 512

_LOCAL_RANK_ENV_VARS = (
    "OMPI_COMM_WORLD_LOCAL_RANK",
    "SLURM_LOCALID",
    "LOCAL_RANK",
    "PMI_LOCAL_RANK",
)


def _load_memcmp():
    try:
        libc = ctypes.CDLL(None)
        fn = libc.memcmp
        fn.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t]
        fn.restype = ctypes.c_int
        return fn
    except OSError:
        return None


_MEMCMP = _load_memcmp()


def _parse_cpu_list(text: str) -> set[int]:
    """Parse a Linux sysfs CPU list (e.g. ``"0-87,176-263"`` or ``"4,68"``) into a set."""
    cpus: set[int] = set()
    for part in text.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            start_s, end_s = part.split("-", 1)
            cpus.update(range(int(start_s), int(end_s) + 1))
        else:
            cpus.add(int(part))
    return cpus


def smt_siblings(cpu: int) -> set[int]:
    """Return ``cpu`` and its SMT siblings (just ``{cpu}`` when sysfs does not report them)."""
    path = f"/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list"
    try:
        with open(path) as f:
            text = f.read().strip()
        return _parse_cpu_list(text) | {cpu}
    except (OSError, ValueError):
        return {cpu}


def _resolve_physical_gpu_index(
    fallback_local_rank: Optional[int] = None,
) -> tuple[Optional[int], bool]:
    """Return ``(gpu_index, from_rank_fallback)`` for the current CUDA device."""
    try:
        if not torch.cuda.is_available():
            return None, False
        device = torch.cuda.current_device()
    except RuntimeError:
        return None, False
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible is None:
        return device, False
    devices = visible.split(",")
    if device < len(devices):
        identifier = devices[device].strip()
        if identifier.isdecimal():
            return int(identifier), False
    # UUID masks (common on Slurm nodes) hide the numeric ordinal; fall back to local rank.
    for env_var in _LOCAL_RANK_ENV_VARS:
        raw = os.environ.get(env_var)
        if raw is not None and raw.strip().isdecimal():
            return int(raw.strip()), True
    if fallback_local_rank is not None and fallback_local_rank >= 0:
        return int(fallback_local_rank), True
    return None, False


def physical_gpu_index(fallback_local_rank: Optional[int] = None) -> Optional[int]:
    """Return the node-local GPU index when it can be determined."""
    idx, _ = _resolve_physical_gpu_index(fallback_local_rank=fallback_local_rank)
    return idx


def _resolve_gpu_numa_cpus(
    numa_node: Optional[int] = None,
) -> tuple[Optional[int], Optional[set[int]]]:
    """Resolve ``(numa_node, numa_cpus)`` via ``numa_pinned`` or NVML ``get_numa_aware_cpu_affinity``."""
    resolved_numa = gpu_numa_node() if numa_node is None else numa_node
    node_cpus = numa_node_cpus(resolved_numa) if resolved_numa is not None else None
    if node_cpus is not None:
        return resolved_numa, node_cpus
    if numa_node is not None:
        return resolved_numa, None
    try:
        if not torch.cuda.is_available():
            return None, None
        from tensorrt_llm.llmapi.utils import get_numa_aware_cpu_affinity

        cpus = get_numa_aware_cpu_affinity(torch.cuda.current_device())
        return None, set(cpus) if cpus else None
    except Exception:  # noqa: BLE001 -- NVML or sysfs unavailable; fall back to no NUMA scoping
        return None, None


def pin_executor_cpu(
    available: set[int],
    gpu_index: Optional[int] = None,
    *,
    fallback_local_rank: Optional[int] = None,
    numa_cpus: Optional[set[int]] = None,
) -> Optional[int]:
    """Pick the ``gpu_index``-th non-CPU-0 physical core from ``available`` on the GPU's NUMA node.

    When ``numa_cpus`` is provided (or resolved dynamically from :func:`gpu_numa_node` /
    :func:`numa_node_cpus` / NVML), selection is restricted to ``available & numa_cpus`` so ranks
    stay socket-local to their GPU and host KV cache across TP, TEP, and DEP topologies.
    Falls back to ``available`` only when the intersection is empty. Returns ``None`` if
    ``gpu_index`` exceeds the number of available non-CPU-0 cores, if ``gpu_index`` came only
    from a local-rank fallback, or if reserving the chosen core's SMT group leaves no CPU for
    other threads.
    """
    if not available:
        return None
    if gpu_index is None:
        gpu_index, from_fallback = _resolve_physical_gpu_index(
            fallback_local_rank=fallback_local_rank
        )
        if gpu_index is None or from_fallback:
            return None
    if gpu_index < 0:
        return None
    if numa_cpus is None:
        _, numa_cpus = _resolve_gpu_numa_cpus()
    scoped = (available & numa_cpus) if numa_cpus else set()
    cpus = sorted(scoped if scoped else available)
    cores: list[int] = []
    seen: set[int] = set()
    for cpu in cpus:
        if cpu in seen:
            continue
        siblings = smt_siblings(cpu)
        seen |= siblings
        if 0 not in siblings:
            cores.append(cpu)
    if gpu_index >= len(cores):
        return None
    chosen = cores[gpu_index]
    if not (available - smt_siblings(chosen)):
        return None
    return chosen


class ExecutorThreadPin:
    """Reserves one NUMA-local physical CPU core exclusively for the executor loop thread.

    The calling thread's affinity is set to ``{cpu}``. Every other thread in the
    process has ``cpu`` and its SMT siblings removed from its affinity mask when
    that leaves at least one allowed CPU; threads spawned later that inherit the
    executor thread's single-CPU mask are moved onto ``base_affinity - reserved``.
    Calling :meth:`restore` restores every modified thread's affinity mask.
    """

    def __init__(
        self,
        cpu: int,
        refresh_iters: int = PIN_REFRESH_ITERS,
        *,
        numa_node: Optional[int] = None,
        base_affinity: Optional[set[int]] = None,
    ) -> None:
        self.cpu = cpu
        self.numa_node = numa_node
        self.tid = threading.get_native_id()
        self._reserved_cpus = smt_siblings(cpu)
        self._base_affinity: set[int] = (
            set(base_affinity) if base_affinity is not None else set(os.sched_getaffinity(0))
        )
        self.refresh_iters = max(1, int(refresh_iters))
        self._known: set[int] = set()
        self._orig_masks: dict[int, set[int]] = {}

    @classmethod
    def create(
        cls,
        *,
        gpu_index: Optional[int] = None,
        fallback_local_rank: Optional[int] = None,
        refresh_iters: int = PIN_REFRESH_ITERS,
        numa_node: Optional[int] = None,
        available: Optional[set[int]] = None,
    ) -> Optional["ExecutorThreadPin"]:
        """Pin the calling thread; return None when opted out, unsafe, or OS refuses."""
        if os.environ.get("TLLM_NUMA_AWARE_WORKER_AFFINITY") not in (None, "1"):
            return None
        try:
            base = set(os.sched_getaffinity(0)) if available is None else set(available)
            resolved_numa, node_cpus = _resolve_gpu_numa_cpus(numa_node=numa_node)
            if node_cpus is not None and not (base & node_cpus):
                logger.warning(
                    f"{_LOG}: available CPUs do not intersect GPU NUMA node {resolved_numa}; "
                    f"falling back to unrestricted affinity mask"
                )
            cpu = pin_executor_cpu(
                base,
                gpu_index=gpu_index,
                fallback_local_rank=fallback_local_rank,
                numa_cpus=node_cpus if node_cpus is not None else set(),
            )
            if cpu is None:
                return None
            pin = cls(
                cpu,
                refresh_iters=refresh_iters,
                numa_node=resolved_numa,
                base_affinity=base,
            )
            os.sched_setaffinity(0, {cpu})
            pin.refresh()
        except (OSError, ValueError) as error:
            logger.warning(f"{_LOG}: executor thread not pinned ({error})")
            return None
        numa_desc = f"NUMA node {resolved_numa}, " if resolved_numa is not None else ""
        logger.info(
            f"{_LOG}: executor thread {pin.tid} pinned to CPU {cpu} "
            f"({numa_desc}reserved SMT group {sorted(pin._reserved_cpus)})"
        )
        return pin

    def refresh(self) -> int:
        """Move newly observed process threads off the reserved core; return count moved."""
        moved = 0
        try:
            tids = [int(t) for t in os.listdir("/proc/self/task")]
        except OSError:
            return 0
        non_reserved_base = self._base_affinity - self._reserved_cpus
        for tid in tids:
            if tid == self.tid or tid in self._known:
                continue
            try:
                current = os.sched_getaffinity(tid)
                if current.issubset(self._reserved_cpus):
                    if non_reserved_base:
                        os.sched_setaffinity(tid, non_reserved_base)
                        self._orig_masks.setdefault(tid, set(self._base_affinity))
                        moved += 1
                else:
                    remaining = current - self._reserved_cpus
                    if remaining and remaining != current:
                        os.sched_setaffinity(tid, remaining)
                        self._orig_masks.setdefault(tid, set(current))
                        moved += 1
            except OSError:
                # Thread exited or its affinity is not ours to change.
                pass
            self._known.add(tid)
        self._known.intersection_update(tids)
        return moved

    def restore(self) -> None:
        """Restore the affinity mask on the executor thread and every thread refresh() narrowed."""
        try:
            os.sched_setaffinity(self.tid, self._base_affinity)
        except OSError:
            pass
        for tid, mask in list(self._orig_masks.items()):
            try:
                os.sched_setaffinity(tid, mask)
            except OSError:
                pass
        self._orig_masks.clear()
        self._known.clear()

    def maybe_refresh(self, iteration: int) -> None:
        if iteration % self.refresh_iters == 0:
            self.refresh()


class Ml4ExecutorEvents:
    """Executor lifecycle events for Mistral Large 4 serving (``ExecutorEvents``).

    Pins the executor loop thread to an exclusive NUMA-local physical core (when
    ``TLLM_NUMA_AWARE_WORKER_AFFINITY`` permits), lowers the Python GIL switch
    interval during the overlap serving loop, and restores thread affinity and
    interpreter state cleanly on shutdown.
    """

    def __init__(
        self,
        *,
        pin_refresh_iters: int = PIN_REFRESH_ITERS,
        gil_switch_us: float = GIL_SWITCH_US,
        local_rank: Optional[int] = None,
    ) -> None:
        self.pin_refresh_iters = max(1, int(pin_refresh_iters))
        self.gil_switch_us = float(gil_switch_us)
        self.local_rank = local_rank
        self.pin: Optional[ExecutorThreadPin] = None
        self._initial_affinity: Optional[set[int]] = None
        self._prev_switch_interval: Optional[float] = None

    def after_warmup(self) -> None:
        return

    def before_overlap_loop(self) -> None:
        if self._initial_affinity is None:
            try:
                self._initial_affinity = set(os.sched_getaffinity(0))
            except OSError:
                self._initial_affinity = None
        self.pin = ExecutorThreadPin.create(
            fallback_local_rank=self.local_rank,
            refresh_iters=self.pin_refresh_iters,
            available=self._initial_affinity,
        )
        self._prev_switch_interval = sys.getswitchinterval()
        sys.setswitchinterval(self.gil_switch_us / 1_000_000)
        logger.info(f"{_LOG}: thread switch interval {sys.getswitchinterval() * 1e6:.0f} us")

    def on_iteration(self, iteration: int) -> None:
        if self.pin is not None:
            self.pin.maybe_refresh(iteration)

    def at_shutdown(self) -> None:
        if self.pin is not None:
            self.pin.restore()
            self.pin = None
        if self._prev_switch_interval is not None:
            sys.setswitchinterval(self._prev_switch_interval)
            self._prev_switch_interval = None


class _IncrementalBlockOffsetPatcher:
    """Host-side shadow tracker for incremental KV block-offset updates.

    Skips unchanged ``copy_batch_block_offsets_to_device`` launches during steady decode
    and patches small page-boundary spans through ``step_inputs`` (when open on the same
    stream) or a 4-slot NUMA-local pinned staging ring.
    """

    BLOCK_OFFSET_MAX_SPAN = 64

    def __init__(self) -> None:
        self._shadows: dict[int, tuple[object, tuple, np.ndarray, list[list[int]]]] = {}
        self._stage_ring: list[torch.Tensor] = []
        self._stage_events: list[Optional[torch.cuda.Event]] = []
        self._stage_idx: int = 0
        self._stage_cap: int = 0
        self._k1 = torch.empty(1, dtype=torch.int32)
        self._v1 = torch.empty(1, dtype=torch.int32)

    def clear(self) -> None:
        self._shadows.clear()

    def _get_stage(self, n_ints: int, device: torch.device) -> tuple[int, torch.Tensor]:
        if n_ints > self._stage_cap or not self._stage_ring:
            for ev in self._stage_events:
                if ev is not None and not ev.query():
                    ev.synchronize()
            cap = max(n_ints, 256)
            self._stage_ring = [
                numa_pinned_empty(cap, dtype=torch.int32, device=device) for _ in range(4)
            ]
            self._stage_events = [None] * 4
            self._stage_cap = cap
            self._stage_idx = 0
        slot = self._stage_idx
        self._stage_idx = (slot + 1) & 3
        ev = self._stage_events[slot]
        if ev is not None and not ev.query():
            ev.synchronize()
        return slot, self._stage_ring[slot]

    @staticmethod
    def _build_snapshot(
        src_np: np.ndarray,
        slots_tuple: tuple[int, ...],
        num_pools: int,
        num_seqs: int,
        bad_page_index: int,
    ) -> tuple[np.ndarray, list[list[int]]]:
        snap = np.stack([src_np[:, slot, 0, :] for slot in slots_tuple], axis=1).copy()
        tails: list[list[int]] = []
        for p in range(num_pools):
            row_tails: list[int] = []
            for s in range(num_seqs):
                row = snap[p, s, :]
                bads = np.flatnonzero(row == bad_page_index)
                row_tails.append(int(bads[0]) if bads.size > 0 else int(row.size))
            tails.append(row_tails)
        return snap, tails

    def copy_block_offsets(
        self,
        dst_tensor: torch.Tensor,
        host_src: torch.Tensor,
        copy_idx_list: Sequence[int],
        index_scales: Sequence[int],
        kv_offsets: Sequence[int],
        bad_page_index: int,
        fallback_fn: Callable[[], None],
        *,
        cache_key: object,
        stream: Optional[torch.cuda.Stream] = None,
        max_span: Optional[int] = None,
    ) -> str:
        storage = dst_tensor.untyped_storage()
        addr = storage.data_ptr()
        num_seqs = len(copy_idx_list)
        if (
            num_seqs == 0
            or not dst_tensor.is_cuda
            or not dst_tensor.is_contiguous()
            or dst_tensor.dim() != 4
            or dst_tensor.shape[2] != 2
            or dst_tensor.dtype != torch.int32
            or host_src.is_cuda
            or host_src.dtype != torch.int32
            or torch.cuda.is_current_stream_capturing()
        ):
            self._shadows.pop(addr, None)
            fallback_fn()
            return "full"

        num_pools = host_src.shape[0]
        if dst_tensor.shape[0] != num_pools or dst_tensor.shape[3] != host_src.shape[3]:
            self._shadows.pop(addr, None)
            fallback_fn()
            return "full"

        slots_tuple = tuple(int(s) for s in copy_idx_list)
        scales_tuple = tuple(int(v) for v in index_scales[:num_pools])
        offsets_tuple = tuple(int(v) for v in kv_offsets[:num_pools])
        key = (
            cache_key,
            dst_tensor.storage_offset(),
            tuple(dst_tensor.shape),
            tuple(dst_tensor.stride()),
            num_seqs,
            slots_tuple,
            scales_tuple,
            offsets_tuple,
        )
        src_np = host_src.numpy()
        entry = self._shadows.get(addr)
        if entry is None or entry[1] != key:
            self._shadows.pop(addr, None)
            fallback_fn()
            snap, tails = self._build_snapshot(
                src_np, slots_tuple, num_pools, num_seqs, bad_page_index
            )
            self._shadows[addr] = (storage, key, snap, tails)
            return "full"

        snap = entry[2]
        tails = entry[3]
        limit = self.BLOCK_OFFSET_MAX_SPAN if max_span is None else int(max_span)
        patches: list[tuple[int, int, int, int, np.ndarray]] = []
        total_span = 0
        n_cols = snap.shape[2]
        row_bytes = n_cols * 4
        memcmp = _MEMCMP
        for p in range(num_pools):
            for s, slot in enumerate(slots_tuple):
                cur_row = src_np[p, slot, 0, :]
                prev_row = snap[p, s, :]
                if (
                    memcmp is not None
                    and cur_row.flags.c_contiguous
                    and prev_row.flags.c_contiguous
                ):
                    c_ptr = cur_row.ctypes.data
                    p_ptr = prev_row.ctypes.data
                    if memcmp(c_ptr, p_ptr, row_bytes) == 0:
                        continue
                    t_hint = tails[p][s]
                    w_lo = max(0, min(t_hint, n_cols) - 1)
                    w_hi = min(n_cols, max(0, t_hint) + 8)
                    lo = -1
                    hi = -1
                    pre_ok = (w_lo == 0) or (memcmp(c_ptr, p_ptr, w_lo * 4) == 0)
                    suf_b = (n_cols - w_hi) * 4
                    suf_ok = (suf_b == 0) or (
                        memcmp(c_ptr + w_hi * 4, p_ptr + w_hi * 4, suf_b) == 0
                    )
                    if pre_ok and suf_ok:
                        for idx in range(w_lo, w_hi):
                            if cur_row[idx] != prev_row[idx]:
                                if lo < 0:
                                    lo = idx
                                hi = idx + 1
                else:
                    if np.array_equal(cur_row, prev_row):
                        continue
                    lo = -1
                    hi = -1
                if lo < 0:
                    diff = np.flatnonzero(cur_row != prev_row)
                    lo = int(diff[0])
                    hi = int(diff[-1]) + 1
                total_span += hi - lo
                if total_span > limit:
                    self._shadows.pop(addr, None)
                    fallback_fn()
                    new_snap, new_tails = self._build_snapshot(
                        src_np, slots_tuple, num_pools, num_seqs, bad_page_index
                    )
                    self._shadows[addr] = (storage, key, new_snap, new_tails)
                    return "full"
                tails[p][s] = hi
                patches.append((p, s, lo, hi, cur_row))

        if not patches:
            return "skip"

        cur_stream = torch.cuda.current_stream(dst_tensor.device)
        can_pack = step_inputs.is_open() and (stream is None or stream == cur_stream)
        for p, s, lo, hi, cur_row in patches:
            span = hi - lo
            scale = scales_tuple[p]
            kv_off = offsets_tuple[p]
            if span == 1:
                val = int(cur_row[lo])
                kv0 = 0 if val == bad_page_index else val * scale
                kv1 = 0 if val == bad_page_index else kv0 + kv_off
                self._k1[0] = kv0
                self._v1[0] = kv1
                k_t = self._k1
                v_t = self._v1
            else:
                sub = cur_row[lo:hi]
                bad = sub == bad_page_index
                k_t = torch.from_numpy(np.where(bad, 0, sub * scale).astype(np.int32, copy=False))
                v_t = torch.from_numpy(
                    np.where(bad, 0, sub * scale + kv_off).astype(np.int32, copy=False)
                )
            if can_pack:
                step_inputs.copy_(dst_tensor[p, s, 0, lo:hi], k_t)
                step_inputs.copy_(dst_tensor[p, s, 1, lo:hi], v_t)
            else:
                slot, stage = self._get_stage(span * 2, dst_tensor.device)
                stage[:span].copy_(k_t)
                stage[span : 2 * span].copy_(v_t)
                copy_stream = (
                    stream if (stream is not None and stream != cur_stream) else cur_stream
                )
                if copy_stream != cur_stream:
                    with torch.cuda.stream(copy_stream):
                        dst_tensor[p, s, 0, lo:hi].copy_(stage[:span], non_blocking=True)
                        dst_tensor[p, s, 1, lo:hi].copy_(stage[span : 2 * span], non_blocking=True)
                else:
                    dst_tensor[p, s, 0, lo:hi].copy_(stage[:span], non_blocking=True)
                    dst_tensor[p, s, 1, lo:hi].copy_(stage[span : 2 * span], non_blocking=True)
                ev = self._stage_events[slot]
                if ev is None:
                    ev = torch.cuda.Event()
                    self._stage_events[slot] = ev
                ev.record(copy_stream)
            snap[p, s, lo:hi] = cur_row[lo:hi]
        return "incremental"


class MistralLarge4PerfCacheManager(MistralLarge4CacheManager):
    """``MistralLarge4CacheManager`` with incremental KV block-offset patching.

    Preserves the owner-only ``fp8_ds_mla`` latent pool and every layout accessor of
    :class:`MistralLarge4CacheManager`, while routing ``copy_batch_block_offsets``
    through :class:`_IncrementalBlockOffsetPatcher` whenever an ``H2DSkipCache``
    scope is active on the engine.
    """

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._kv_offset_ints: List[int] = self.kv_offset.tolist()
        self._uncached_block_offset_gen: int = 0
        self._block_offset_patcher = _IncrementalBlockOffsetPatcher()

    def copy_batch_block_offsets(
        self,
        dst_tensor: torch.Tensor,
        request_ids: List[int],
        beam_width: int,
        num_contexts: int,
        num_seqs: int,
        max_blocks: Optional[int] = None,
    ):
        assert beam_width <= self.max_copy_beam_width
        copy_idx = self.index_mapper.get_copy_index(
            request_ids,
            num_contexts,
            beam_width,
            self.kv_cache_type == CacheTypeCpp.CROSS,
        )
        assert copy_idx.shape[0] == num_seqs

        if self._use_per_layer_page_tables:
            self._uncached_block_offset_gen += 1
            self._copy_batch_block_offsets_per_layer(
                dst_tensor, request_ids, copy_idx, num_contexts, num_seqs, max_blocks
            )
            return

        if self._page_table_materializer.uses_device_expansion:
            self._uncached_block_offset_gen += 1
            self._page_table_materializer.copy_block_offsets_to(dst_tensor, copy_idx)
            return

        get_current = getattr(h2d_cache, "current", None)
        active_cache = get_current() if get_current is not None else None
        cache_gen = getattr(active_cache, "generation", None)
        if active_cache is not None and cache_gen is not None:
            self._block_offset_patcher.copy_block_offsets(
                dst_tensor,
                self.host_kv_cache_block_offsets,
                copy_idx.tolist(),
                self._index_scale_ints,
                self._kv_offset_ints,
                BAD_PAGE_INDEX,
                lambda: copy_batch_block_offsets_to_device(
                    self.host_kv_cache_block_offsets,
                    dst_tensor,
                    copy_idx,
                    self.index_scales,
                    self.kv_offset,
                    self._stream.cuda_stream,
                ),
                cache_key=(
                    id(active_cache),
                    cache_gen,
                    id(self),
                    self._uncached_block_offset_gen,
                ),
                stream=self._stream,
            )
            return

        self._uncached_block_offset_gen += 1
        copy_batch_block_offsets_to_device(
            self.host_kv_cache_block_offsets,
            dst_tensor,
            copy_idx,
            self.index_scales,
            self.kv_offset,
            self._stream.cuda_stream,
        )

    def shutdown(self) -> None:
        self._block_offset_patcher.clear()
        super().shutdown()


@dataclass
class _SteadyDsaSnapshot:
    """Host snapshot of the last full pure-decode DSA metadata prepare."""

    request_ids: tuple[int, ...]
    raw_blocks: np.ndarray
    num_blocks: list[int]
    max_blocks: int
    tokens_per_step: int


class MistralLarge4SteadyDSAMetadata(DSAtrtllmAttentionMetadata):
    """``DSAtrtllmAttentionMetadata`` opting into ``prepare_steady_decode_step``.

    On matching pure-decode CUDA-graph steps, skips unchanged indexer block tables
    and packs small page-boundary spans into ``step_inputs``, deferring derived
    buffers (``req_idx_per_token``, ``slot_mapping_*``, ``gen_*_indptr``, indexer
    schedule) that ``on_update_kv_lens()`` recomputes inside the captured graph.
    """

    DSA_BLOCK_PATCH_MAX_SPAN = 64

    def __post_init__(self) -> None:
        super().__post_init__()
        self._ml4_steady_dsa_snapshot: Optional[_SteadyDsaSnapshot] = None

    @property
    def supports_steady_decode_step(self) -> bool:
        """Whether ``prepare_steady_decode_step`` may stand in for this metadata's ``prepare()``."""
        return getattr(self, "_ml4_steady_dsa_snapshot", None) is not None

    def _can_snapshot_steady_dsa(self) -> bool:
        cache_mgr = self.kv_cache_manager
        if (
            cache_mgr is None
            or not self.is_cuda_graph
            or self.num_contexts != 0
            or self.num_generations <= 0
            or self.beam_width != 1
            or self.enable_helix
            or self.is_ragged_verify
            or self.device_windows_mode
            or self.sparse_offload_state is not None
            or self.skip_indexer_for_gen_reqs
            or self.fp4_mla_state is not None
            or self._has_mixed_precision_staging()
            or self.mixed_precision_high_block_table is not None
            or self.kv_cache_params.use_full_generation_page_table
            or self.request_ids is None
            or len(self.request_ids) != self.num_seqs
        ):
            return False
        materializer = getattr(cache_mgr, "_page_table_materializer", None)
        if materializer is not None and getattr(materializer, "uses_device_expansion", False):
            return False
        return (
            hasattr(self, "indexer_k_cache_block_offsets")
            and hasattr(self, "host_indexer_k_cache_block_offsets")
            and hasattr(self, "block_table")
            and hasattr(cache_mgr, "host_kv_cache_block_offsets")
            and hasattr(cache_mgr, "index_mapper")
            and hasattr(cache_mgr, "indexer_k_cache_page_scale")
            and hasattr(cache_mgr, "num_blocks")
            and bool(getattr(cache_mgr, "tokens_per_block", 0))
            and not getattr(cache_mgr, "_use_per_layer_page_tables", False)
        )

    def prepare(self) -> None:
        self._ml4_steady_dsa_snapshot = None
        super().prepare()
        if not self._can_snapshot_steady_dsa():
            return
        cache_mgr = self.kv_cache_manager
        num_seqs = self.num_seqs
        req_ids = list(self.request_ids)
        num_extra = self.kv_cache_params.num_extra_kv_tokens
        kv_lens = [int(v) - num_extra for v in self.kv_lens[:num_seqs].tolist()]
        if self.enable_indexer_skip and kv_lens:
            if max(kv_lens) <= self.num_sparse_topk - num_extra:
                return
        copy_idx = cache_mgr.index_mapper.get_copy_index(req_ids, 0, 1)
        slots = copy_idx.tolist()
        src_np = cache_mgr.host_kv_cache_block_offsets.numpy()
        raw_blocks = np.stack([src_np[0, slot, 0, :] for slot in slots], axis=0).copy()
        tpb = int(cache_mgr.tokens_per_block)
        num_blocks = [max(1, (kl + tpb - 1) // tpb) for kl in kv_lens]
        tokens_per_step = int(self.max_gen_seq_len) if self.max_gen_seq_len > 0 else 1
        self._ml4_steady_dsa_snapshot = _SteadyDsaSnapshot(
            request_ids=tuple(req_ids),
            raw_blocks=raw_blocks,
            num_blocks=num_blocks,
            max_blocks=max(num_blocks) if num_blocks else 1,
            tokens_per_step=tokens_per_step,
        )

    def prepare_steady_decode_step(
        self,
        kv_lens: List[int],
        prompt_lens: Optional[List[int]] = None,
    ) -> None:
        """Steady pure-decode prepare; falls back to full ``prepare()`` on drift."""
        if prompt_lens is not None or not self._try_prepare_steady_dsa(kv_lens):
            self._ml4_steady_dsa_snapshot = None
            self.prepare()

    def _try_prepare_steady_dsa(self, kv_lens: List[int]) -> bool:
        snap = self._ml4_steady_dsa_snapshot
        cache_mgr = self.kv_cache_manager
        if snap is None or cache_mgr is None or self.num_contexts != 0:
            return False
        b = len(kv_lens)
        if b != len(snap.request_ids) or b != self.num_seqs:
            return False
        if self.request_ids is None or tuple(self.request_ids) != snap.request_ids:
            return False
        num_extra = self.kv_cache_params.num_extra_kv_tokens
        max_kv_len = max(kv_lens) if b > 0 else 0
        if max_kv_len + num_extra > cache_mgr.max_seq_len:
            return False
        if self.enable_indexer_skip and max_kv_len <= self.num_sparse_topk - num_extra:
            return False

        # Compute incremental patches before mutating metadata so a span overflow falls
        # back cleanly to full prepare() without partial writes.
        req_ids = list(snap.request_ids)
        copy_idx = cache_mgr.index_mapper.get_copy_index(req_ids, 0, 1)
        slots = copy_idx.tolist()
        src_np = cache_mgr.host_kv_cache_block_offsets.numpy()
        tpb = int(cache_mgr.tokens_per_block)
        cur_nb = [max(1, (int(kl) + tpb - 1) // tpb) for kl in kv_lens]
        new_max_nb = max(cur_nb) if cur_nb else 1
        old_max_nb = snap.max_blocks

        ix_patches: list[tuple[int, int, int, np.ndarray]] = []
        bt_patches: list[tuple[int, int, int, np.ndarray]] = []
        total_span = 0
        for s in range(b):
            cur_row = src_np[0, slots[s], 0, :]
            prev_row = snap.raw_blocks[s, :]
            changed = not np.array_equal(cur_row, prev_row)
            old_nb_s = snap.num_blocks[s]
            new_nb_s = cur_nb[s]
            lo_chg = hi_chg = -1
            if changed:
                diff = np.flatnonzero(cur_row != prev_row)
                lo_chg = int(diff[0])
                hi_chg = int(diff[-1]) + 1
                total_span += hi_chg - lo_chg
                if total_span > self.DSA_BLOCK_PATCH_MAX_SPAN:
                    return False
                ix_patches.append((s, lo_chg, hi_chg, cur_row))
            bt_lo = new_max_nb
            bt_hi = 0
            if changed and lo_chg < new_nb_s:
                bt_lo = min(bt_lo, lo_chg)
                bt_hi = max(bt_hi, min(hi_chg, new_nb_s))
            if new_nb_s != old_nb_s:
                bt_lo = min(bt_lo, min(old_nb_s, new_nb_s))
                bt_hi = max(bt_hi, max(old_nb_s, new_nb_s))
            if new_max_nb > old_max_nb and new_nb_s < new_max_nb:
                bt_lo = min(bt_lo, old_max_nb)
                bt_hi = max(bt_hi, new_max_nb)
            if bt_hi > bt_lo:
                total_span += bt_hi - bt_lo
                if total_span > self.DSA_BLOCK_PATCH_MAX_SPAN:
                    return False
                bt_patches.append((s, bt_lo, bt_hi, cur_row))

        AttentionMetadata.prepare(self)
        self._invalidate_mla_scheduler_buffers()
        self._invalidate_pool_view_cache()
        if get_model_extra_attrs() is None:
            get_global_attrs().attention_metadata = weakref.ref(self)

        kv_lens_t = torch.tensor(kv_lens, dtype=torch.int32, device="cpu")
        self.kv_lens[:b].copy_(kv_lens_t + num_extra)
        self.host_total_kv_lens[0] = 0
        self.host_total_kv_lens[1] = int(sum(kv_lens))
        self.host_request_types[:b].fill_(1)
        if self.enable_context_mla_with_cached_kv:
            self.num_ctx_cached_tokens = 0
            self.max_ctx_cached_token_len = 0
            self.max_ctx_kv_len = 0
            self.max_ctx_seq_len = 0

        # Target block offsets route through MistralLarge4PerfCacheManager's incremental/skip path;
        # draft block offsets reuse the base steady block-table key when unchanged.
        cache_mgr.copy_batch_block_offsets(
            self.kv_cache_block_offsets,
            req_ids,
            1,
            0,
            b,
            max_blocks=None,
        )
        draft_mgr = self.draft_kv_cache_manager
        draft_key = None
        if draft_mgr is not None:
            prev_keys = self._steady_block_table_keys
            prev_draft_key = prev_keys[1] if len(prev_keys) >= 2 else None
            draft_key = draft_mgr.batch_block_table_key(req_ids)
            if draft_key is None or draft_key != prev_draft_key:
                draft_mgr.copy_batch_block_offsets(
                    self.draft_kv_cache_block_offsets,
                    req_ids,
                    1,
                    0,
                    b,
                    max_blocks=None,
                )
        self._steady_block_table_keys = (None, draft_key)

        self._bind_runtime_views(
            kv_lens_cuda=self.kv_lens_cuda[:b],
            kv_lens=kv_lens_t,
            prompt_lens_cuda=self.prompt_lens_cuda[:b],
            prompt_lens_cpu=self.prompt_lens_cpu[:b],
            host_request_types=self.host_request_types[:b],
        )

        self.num_ctx_cached_tokens = 0
        self.num_ctx_mla_kv_tokens = 0
        self.max_ctx_kv_len = 0
        self.max_ctx_seq_len = 0
        self.max_gen_seq_len = snap.tokens_per_step
        self.skip_indexer_for_ctx_reqs = False
        self.skip_indexer_for_gen_reqs = False
        self.num_ctx_kv_tokens = 0

        max_blk_id = int(cache_mgr.num_blocks) - 1
        page_scale = int(cache_mgr.indexer_k_cache_page_scale)
        for s, lo, hi, cur_row in ix_patches:
            clamped = np.clip(cur_row[lo:hi], 0, max_blk_id).astype(np.int32, copy=False)
            page_vals = (clamped * page_scale).astype(np.int32, copy=False)
            host_slice = self.host_indexer_k_cache_block_offsets[s, lo:hi]
            host_slice.copy_(torch.from_numpy(page_vals))
            step_inputs.copy_(self.indexer_k_cache_block_offsets[s, lo:hi], host_slice)
            snap.raw_blocks[s, lo:hi] = cur_row[lo:hi]

        for s, bt_lo, bt_hi, cur_row in bt_patches:
            cols = np.arange(bt_lo, bt_hi, dtype=np.int32)
            clamped = np.clip(cur_row[bt_lo:bt_hi], 0, max_blk_id).astype(np.int32, copy=False)
            bt_vals = np.where(cols < cur_nb[s], clamped, -1).astype(np.int32, copy=False)
            bt_src = torch.from_numpy(bt_vals)
            if not step_inputs.is_open():
                bt_src = maybe_pin_memory(bt_src)
            step_inputs.copy_(self.block_table[s, bt_lo:bt_hi], bt_src)

        snap.num_blocks = cur_nb
        snap.max_blocks = max(old_max_nb, new_max_nb)
        return True


class MistralLarge4SteadyDSABackend(DSATrtllmAttention):
    """DSA attention backend subclass declaring :class:`MistralLarge4SteadyDSAMetadata`."""

    Metadata = MistralLarge4SteadyDSAMetadata


def _build_runtime_hooks(
    mapping: object,
    *,
    use_cuda_graph: bool,
    enable_attention_dp: bool,
) -> RuntimeHooks:
    local_rank = getattr(mapping, "local_rank", None)
    graph_worker = bool(use_cuda_graph)
    steady_non_adp = graph_worker and (not enable_attention_dp)
    events = Ml4ExecutorEvents(
        local_rank=local_rank if isinstance(local_rank, int) else None,
    )
    return RuntimeHooks(
        kv_cache_manager_cls=(
            MistralLarge4PerfCacheManager if graph_worker else MistralLarge4CacheManager
        ),
        attention_backend_cls=MistralLarge4SteadyDSABackend if steady_non_adp else None,
        pack_step_inputs=graph_worker,
        pack_parallel_scatter=graph_worker,
        pack_in_graph=graph_worker,
        pack_early_copy=graph_worker,
        executor_events=events,
        skip_unchanged_h2d=graph_worker,
        h2d_changed_span=graph_worker,
        kv_lens_update_once=True,
        spec_offsets_op=fused_spec_offsets_op,
        loop_on_execution_stream=True,
        steady_decode_prepare=steady_non_adp,
        pack_spec_rng_uploads=steady_non_adp,
        iteration_timing_one_event=True,
        perf_metrics_timing_side_stream=True,
    )


def build_tp_runtime_hooks(
    mapping: object = None,
    *,
    use_cuda_graph: bool = True,
) -> RuntimeHooks:
    """Build Mistral Large 4 :class:`RuntimeHooks` for tensor-parallel (TP) deployments."""
    return _build_runtime_hooks(
        mapping,
        use_cuda_graph=use_cuda_graph,
        enable_attention_dp=False,
    )


def build_tep_runtime_hooks(
    mapping: object = None,
    *,
    use_cuda_graph: bool = True,
) -> RuntimeHooks:
    """Build Mistral Large 4 :class:`RuntimeHooks` for TP-attention + EP-MoE (TEP) deployments."""
    return _build_runtime_hooks(
        mapping,
        use_cuda_graph=use_cuda_graph,
        enable_attention_dp=False,
    )


def build_dep_runtime_hooks(
    mapping: object = None,
    *,
    use_cuda_graph: bool = True,
    enable_attention_dp: Optional[bool] = None,
) -> RuntimeHooks:
    """Build Mistral Large 4 :class:`RuntimeHooks` for attention-DP (DEP) deployments.

    Args:
        mapping: Parallelism mapping providing ``local_rank`` and ``enable_attention_dp``.
        use_cuda_graph: Whether the worker replays CUDA graphs. Eager disaggregated context
            workers set ``use_cuda_graph=False`` so graph-only packing/skip caches stay off while
            preserving :class:`MistralLarge4CacheManager`, NUMA thread pinning,
            ``spec_offsets_op``, single-stream loop ordering, and side-stream timing.
        enable_attention_dp: Explicit override for attention-DP mode; defaults to
            ``bool(getattr(mapping, "enable_attention_dp", True))``.
    """
    if enable_attention_dp is None:
        enable_attention_dp = bool(getattr(mapping, "enable_attention_dp", True))
    return _build_runtime_hooks(
        mapping,
        use_cuda_graph=use_cuda_graph,
        enable_attention_dp=enable_attention_dp,
    )
