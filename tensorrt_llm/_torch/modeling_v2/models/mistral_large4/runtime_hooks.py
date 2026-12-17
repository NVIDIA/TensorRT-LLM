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
- :class:`MistralLarge4CacheManager` preserving the owner-only ``fp8_ds_mla``
  latent pool;
- Single-launch Triton :func:`fused_spec_offsets_op` plugged into
  ``RuntimeHooks.spec_offsets_op``.

Invocation lifecycle: each SM107 ModelCore assigns ``self.runtime_hooks`` in
``__init__``; ``PyExecutor`` / ``ModelEngine`` read it via ``runtime_hooks_of(model)``
at KV-cache creation (``pyexecutor/_util.py``, ``engine/model_setup.py``),
decoder runner init (``engine/runners/decoder/{runner,inputs,metadata}.py``), executor
lifecycle boundaries (``py_executor.py``: ``after_warmup``, ``before_overlap_loop``,
``at_shutdown``), and per-step decode input preparation (``inputs.py``: ``spec_offsets_op``).
"""

from __future__ import annotations

import os
import sys
import threading
from typing import Optional

import torch

from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.cache.cache_manager import (
    MistralLarge4CacheManager,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.dspark.ctx_ops import (
    fused_spec_offsets_op,
)
from tensorrt_llm._torch.pyexecutor.runtime_hooks import RuntimeHooks
from tensorrt_llm.llmapi.utils import parse_cpu_list
from tensorrt_llm.logger import logger

try:
    from tensorrt_llm._torch.pyexecutor.numa_pinned import gpu_numa_node, numa_node_cpus
except ImportError:

    def gpu_numa_node(*_args, **_kwargs) -> Optional[int]:
        return None

    def numa_node_cpus(*_args, **_kwargs) -> Optional[set[int]]:
        return None


__all__ = [
    "GIL_SWITCH_US",
    "PIN_REFRESH_ITERS",
    "ExecutorThreadPin",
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


def smt_siblings(cpu: int) -> set[int]:
    """Return ``cpu`` and its SMT siblings (just ``{cpu}`` when sysfs does not report them)."""
    path = f"/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list"
    try:
        with open(path) as f:
            text = f.read().strip()
        return parse_cpu_list(text) | {cpu}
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


def _build_runtime_hooks(
    mapping: object,
    *,
    use_cuda_graph: bool,
    enable_attention_dp: bool,
) -> RuntimeHooks:
    del use_cuda_graph, enable_attention_dp
    local_rank = getattr(mapping, "local_rank", None)
    events = Ml4ExecutorEvents(
        local_rank=local_rank if isinstance(local_rank, int) else None,
    )
    return RuntimeHooks(
        kv_cache_manager_cls=MistralLarge4CacheManager,
        executor_events=events,
        kv_lens_update_once=True,
        spec_offsets_op=fused_spec_offsets_op,
        loop_on_execution_stream=True,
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
        use_cuda_graph: Accepted for caller symmetry with TP and TEP builders.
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
