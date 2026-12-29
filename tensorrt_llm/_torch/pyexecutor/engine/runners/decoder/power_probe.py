# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Estimation-time (pre-KV) NVML power probe for decode CUDA graph capture.

When ``cuda_graph_config.power_probe`` is enabled (explicitly or by setting
``power_probe_cutoff`` / ``power_probe_window_seconds``), this
module binary-searches the candidate decode CUDA graph batch sizes in eager mode
before KV-cache estimation capture and prunes batch sizes where the GPU is
already saturated: the least-busy rank keeps a kernel resident for nearly the
whole window AND the GPU is at its power wall (``power_probe_cutoff`` of the
enforced limit, clock-capped by power/thermal policy, or close to a measured
saturation ceiling). Dropping those graphs before estimation capture keeps their
graph pools out of peak profiling memory, returning that HBM directly to the
final KV cache.

If temporary KV capacity during estimation cannot fit the upper end of the
ladder and no cutoff is found up to the temporary-KV limit, the probe defers to
final warmup; otherwise final warmup skips re-probing.
"""

from __future__ import annotations

import contextlib
import importlib
import math
import threading
import time
from collections.abc import Callable, Iterator
from typing import TYPE_CHECKING, Any

import numpy as np
import torch

from tensorrt_llm._torch.distributed.communicator import ReduceOp
from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2
from tensorrt_llm._torch.pyexecutor.resource_manager import ResourceManagerType
from tensorrt_llm._torch.speculative import get_draft_kv_cache_manager
from tensorrt_llm.logger import logger
from tensorrt_llm.runtime.kv_cache_manager_v2 import GPU_LEVEL, AttentionLayerConfig, AttnLifeCycle

from . import power_search
from .admit_limit import (
    _all_ranks_ok,
    _allreduce_min,
    _apply_decode_top,
    _batch_sizes_set_by_user,
    _draft_shape,
    _skip_collectives,
)

if TYPE_CHECKING:
    from tensorrt_llm._torch.distributed import Distributed
    from tensorrt_llm._torch.pyexecutor.engine.runners.decoder.config import DecoderRunnerConfig
    from tensorrt_llm._torch.pyexecutor.engine.runners.decoder.dummy_requests import (
        DummyRequestFactory,
    )
    from tensorrt_llm._torch.pyexecutor.engine.runners.decoder.graphs import DecoderCudaGraphs
    from tensorrt_llm._torch.pyexecutor.resource_manager import ResourceManager
    from tensorrt_llm.mapping import Mapping

# Eager passes at the ceiling size before the search, so the first measured sizes do not run on
# a cold device; then eager passes before every window.
_PREWARM_S = 5.0
_HEATUP_S = 1.0
_INSTANT_POLL_S = 0.025
# Rubin (sm_107): cumulative energy counter steps slowly; polled instant power tracks the load.
_INSTANT_POWER_CAPABILITIES = frozenset({(10, 7)})
# nvmlValueType_t order of the nvmlValue_t union members.
_SAMPLE_VALUE_FIELDS = ("dVal", "uiVal", "ulVal", "ullVal", "sllVal", "siVal", "usVal")


def _allreduce_float(
    dist: Distributed | None,
    mapping: Mapping,
    value: float,
    *,
    op: ReduceOp,
) -> float:
    if _skip_collectives(dist, mapping):
        return float(value)
    return float(dist.allreduce(float(value), op=op))


def _allreduce_mean(dist: Distributed | None, mapping: Mapping, value: float) -> float:
    if _skip_collectives(dist, mapping):
        return float(value)
    return float(dist.allreduce(float(value), op=ReduceOp.SUM)) / float(dist.world_size)


class _InstantPowerSampler:
    """Polls NVML instant board power on a background thread during a window."""

    def __init__(self, read_w: Callable[[], float], period_s: float = _INSTANT_POLL_S) -> None:
        self._read_w = read_w
        self._period_s = period_s
        self._values: list[float] = []
        self._error = ""
        self._armed = threading.Event()
        self._cancelled = False
        self._stop = threading.Event()
        self._thread = threading.Thread(
            target=self._run, name="reactgraph-instant-power", daemon=True
        )

    def _run(self) -> None:
        self._armed.wait()
        if self._cancelled:
            return
        while True:
            try:
                self._values.append(float(self._read_w()))
            except Exception as exc:  # noqa: BLE001
                self._error = f"{type(exc).__name__}: {exc}"
                return
            if self._stop.wait(self._period_s):
                return

    def __enter__(self) -> _InstantPowerSampler:
        """Start the polling thread paused; ``arm`` starts sampling."""
        self._thread.start()
        return self

    def arm(self) -> None:
        self._armed.set()

    def __exit__(self, *exc_info: Any) -> None:
        if not self._armed.is_set():
            self._cancelled = True
            self._armed.set()
        self._stop.set()
        self._thread.join()

    def mean_w(self) -> float:
        if self._error:
            raise RuntimeError(f"instant power read failed: {self._error}")
        if not self._values:
            raise RuntimeError("no instant power samples in the window")
        return sum(self._values) / len(self._values)


class _NvmlProbeFailed(RuntimeError):
    """Raised synchronously on all ranks when any rank fails an NVML read mid-probe."""


class _PowerBoundaryUnresolved(RuntimeError):
    """Raised on all ranks when the largest candidate is neither measured hot nor cold."""


def _resolve_nvml_handle(pynvml: Any, props: Any, device_index: int) -> Any:
    """Resolve the NVML handle of a CUDA device by UUID, then PCI bus ID (never the logical index)."""
    uuid = getattr(props, "uuid", None)
    if uuid is not None:
        try:
            handle = pynvml.nvmlDeviceGetHandleByUUID(f"GPU-{uuid}")
        except pynvml.NVMLError:
            handle = None
        if handle is not None:
            return handle
    pci = (
        getattr(props, "pci_domain_id", None),
        getattr(props, "pci_bus_id", None),
        getattr(props, "pci_device_id", None),
    )
    if all(part is not None for part in pci):
        domain, bus, device = pci
        try:
            handle = pynvml.nvmlDeviceGetHandleByPciBusId(f"{domain:08x}:{bus:02x}:{device:02x}.0")
        except (pynvml.NVMLError, AttributeError):
            handle = None
        if handle is not None:
            return handle
    raise RuntimeError(
        f"unable to resolve NVML handle for CUDA device {device_index} by UUID or PCI bus ID"
    )


class _RankNvml:
    """Per-rank NVML handle resolved by physical GPU UUID or PCI bus ID (CUDA_VISIBLE_DEVICES safe)."""

    def __init__(self, device_index: int) -> None:
        pynvml = importlib.import_module("pynvml")
        self._pynvml = pynvml
        pynvml.nvmlInit()
        self._closed = False
        try:
            props = torch.cuda.get_device_properties(device_index)
            self.handle = _resolve_nvml_handle(pynvml, props, device_index)
            capability = tuple(torch.cuda.get_device_capability(device_index))
            self.use_instant = capability in _INSTANT_POWER_CAPABILITIES
            if self.power_limit_w() <= 0:
                raise RuntimeError("NVML power limit is unavailable")
            if self.use_instant:
                self.power_instant_w()
            else:
                self.energy_j()
        except BaseException:
            self.close()
            raise

    def _optional(self, call: Callable[[], Any]) -> Any:
        try:
            return call()
        except (self._pynvml.NVMLError, AttributeError):
            return None

    def power_limit_w(self) -> float:
        pynvml = self._pynvml
        enforced_mw = self._optional(lambda: pynvml.nvmlDeviceGetEnforcedPowerLimit(self.handle))
        if not enforced_mw:
            raise RuntimeError("NVML enforced power limit is unreadable")
        return float(enforced_mw) / 1000.0

    def energy_j(self) -> float:
        return float(self._pynvml.nvmlDeviceGetTotalEnergyConsumption(self.handle)) / 1000.0

    def power_instant_w(self) -> float:
        pynvml = self._pynvml
        values = pynvml.nvmlDeviceGetFieldValues(self.handle, [pynvml.NVML_FI_DEV_POWER_INSTANT])
        if not values or getattr(values[0], "nvmlReturn", 1) != 0:
            raise RuntimeError("NVML_FI_DEV_POWER_INSTANT is unreadable")
        val = values[0]
        mw = int(val.value.uiVal if val.valueType == 1 else val.value.ullVal)
        return float(mw) / 1000.0

    def violation_snapshot(self) -> dict[str, int | None]:
        pynvml = self._pynvml

        def _violation_ns(policy: str) -> int | None:
            return self._optional(
                lambda: int(
                    pynvml.nvmlDeviceGetViolationStatus(
                        self.handle, getattr(pynvml, policy)
                    ).violationTime
                )
            )

        utilization = self._optional(lambda: pynvml.nvmlDeviceGetUtilizationRates(self.handle))
        return {
            "power_violation_ns": _violation_ns("NVML_PERF_POLICY_POWER"),
            "thermal_violation_ns": _violation_ns("NVML_PERF_POLICY_THERMAL"),
            "low_util_violation_ns": _violation_ns("NVML_PERF_POLICY_LOW_UTILIZATION"),
            "clocks_event_reasons": self._optional(
                lambda: int(pynvml.nvmlDeviceGetCurrentClocksEventReasons(self.handle))
            ),
            "gpu_util_pct": None if utilization is None else int(utilization.gpu),
        }

    def util_samples(self, since_us: int) -> list[tuple[int, float]] | None:
        """Driver-buffered GPU utilization samples (percent) newer than ``since_us`` (CPU epoch us)."""
        pynvml = self._pynvml
        result = self._optional(
            lambda: pynvml.nvmlDeviceGetSamples(
                self.handle, pynvml.NVML_GPU_UTILIZATION_SAMPLES, int(since_us)
            )
        )
        if result is None:
            return None
        value_type, raw = result
        if not isinstance(value_type, int) or not 0 <= value_type < len(_SAMPLE_VALUE_FIELDS):
            return None
        field = _SAMPLE_VALUE_FIELDS[value_type]
        return [
            (int(sample.timeStamp), float(getattr(sample.sampleValue, field))) for sample in raw
        ]

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            try:
                self._pynvml.nvmlShutdown()
            except Exception:  # noqa: BLE001
                pass


def _util_fraction(snapshot: dict[str, int | None]) -> float | None:
    value = snapshot.get("gpu_util_pct")
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value) / 100.0


def _window_util(
    nvml: _RankNvml, post: dict[str, int | None], start_us: int, end_us: int
) -> float | None:
    """Utilization over the window: the driver's in-window samples, else the post-window snapshot.

    The snapshot sees only the last pass and misses the gaps between passes.
    """
    try:
        samples = nvml.util_samples(start_us) or []
    except Exception:  # noqa: BLE001
        samples = []
    in_window = [value for stamp, value in samples if start_us <= stamp <= end_us]
    if in_window:
        return sum(in_window) / len(in_window) / 100.0
    return _util_fraction(post)


def _alloc_extra_tokens(kv_cache_manager: Any) -> int:
    extra = getattr(kv_cache_manager, "_kv_alloc_extra_tokens", None)
    if extra is None:
        extra = getattr(kv_cache_manager, "num_extra_kv_tokens", 0)
    return int(extra or 0)


def _v2_context_capacity(
    kv_cache_manager: Any,
    batch_size: int,
    beam_width: int,
    tokens_per_block: int,
    extra_tokens: int,
    *,
    use_history_hint: bool = True,
) -> int:
    index_mapper = getattr(kv_cache_manager, "index_mapper", None)
    if index_mapper is not None and hasattr(index_mapper, "num_free_slots"):
        if int(index_mapper.num_free_slots()) < batch_size:
            return 0
    pool_indices = [
        int(pool_id)
        for pool_id in kv_cache_manager.impl.get_life_cycle_pool_group_indices(GPU_LEVEL)
    ]
    if not pool_indices:
        return 0
    stats = kv_cache_manager._get_storage_statistics(GPU_LEVEL)
    py_config = getattr(kv_cache_manager, "kv_cache_manager_py_config", None)
    reserves_disagg = bool(getattr(kv_cache_manager, "_reserves_disagg_completion", False))
    num_domains = max(1, int(getattr(kv_cache_manager, "num_locality_domains", 1) or 1))
    domain_seqs = math.ceil(batch_size / num_domains) * beam_width
    resume_f32 = np.float32(getattr(py_config, "max_util_for_resume", 1.0))
    pool_budget: dict[int, int] = {}
    for pool_id in set(pool_indices):
        total = int(stats[pool_id].total)
        avail = int(stats[pool_id].available)
        if total <= 0 or avail <= 0:
            pool_budget[pool_id] = 0
            continue
        domain_avail_cap = (avail // num_domains) // domain_seqs
        total_f32 = np.float32(total)
        max_unavail = min(total, int(math.floor(float(resume_f32) * total)))
        while max_unavail > 0 and np.float32(max_unavail) / total_f32 > resume_f32:
            max_unavail -= 1
        while max_unavail < total and np.float32(max_unavail + 1) / total_f32 <= resume_f32:
            max_unavail += 1
        usable = avail - (total - max_unavail)
        if usable < 0:
            pool_budget[pool_id] = 0
        elif reserves_disagg:
            pool_budget[pool_id] = min(domain_avail_cap, usable // (batch_size * beam_width))
        elif batch_size == 1:
            pool_budget[pool_id] = domain_avail_cap
        else:
            pool_budget[pool_id] = min(
                domain_avail_cap,
                usable // ((batch_size - 1) * beam_width),
            )

    layers = getattr(py_config, "layers", ())
    layer_groups = getattr(kv_cache_manager, "_layer_ids_by_group", ())
    life_cycles: list[tuple[int, AttnLifeCycle | None]] = []
    for lc_id, pool_id in enumerate(pool_indices):
        attn_lc: AttnLifeCycle | None = None
        if lc_id < len(layer_groups) and layer_groups[lc_id]:
            layer = layers[int(layer_groups[lc_id][0])]
            if isinstance(layer, AttentionLayerConfig):
                attn_lc = AttnLifeCycle.make(
                    layer.sliding_window_size, layer.num_sink_tokens, tokens_per_block
                )
        life_cycles.append((pool_id, attn_lc))

    def _fits_tokens(token_num: int) -> bool:
        history_len = max(0, token_num - 1) if use_history_hint else 0
        num_blocks = math.ceil((token_num + extra_tokens) / tokens_per_block)
        needed: dict[int, int] = {}
        for pool_id, attn_lc in life_cycles:
            if attn_lc is None:
                stale_blocks = history_len // tokens_per_block
            else:
                stale = attn_lc.get_stale_range(history_len, tokens_per_block)
                stale_blocks = int(stale.end) - int(stale.beg)
            total_needed = needed.get(pool_id, 0) + (num_blocks - stale_blocks)
            if total_needed > pool_budget[pool_id]:
                return False
            needed[pool_id] = total_needed
        return True

    if not _fits_tokens(1):
        return 0
    min_blocks = math.ceil((1 + extra_tokens) / tokens_per_block)
    max_seq_len = int(getattr(kv_cache_manager, "max_seq_len", 0) or 0)
    max_blocks = (
        max(min_blocks, math.ceil(max_seq_len / tokens_per_block))
        if max_seq_len > 0
        else max(min_blocks, max(pool_budget.values(), default=0))
    )
    lo = min_blocks
    if not _fits_tokens(lo * tokens_per_block - extra_tokens):
        best = 1
        for tok in range(2, lo * tokens_per_block - extra_tokens + 1):
            if _fits_tokens(tok):
                best = tok
        return best
    hi = max_blocks
    if _fits_tokens(hi * tokens_per_block - extra_tokens):
        return hi * tokens_per_block - extra_tokens
    while lo < hi - 1:
        mid = (lo + hi) // 2
        if _fits_tokens(mid * tokens_per_block - extra_tokens):
            lo = mid
        else:
            hi = mid
    return lo * tokens_per_block - extra_tokens


def _manager_context_capacity(
    kv_cache_manager: Any,
    batch_size: int,
    beam_width: int,
    extra_tokens: int,
    *,
    use_history_hint: bool = True,
) -> int:
    if not hasattr(kv_cache_manager, "tokens_per_block"):
        return 0
    tokens_per_block = int(kv_cache_manager.tokens_per_block)
    if tokens_per_block <= 0 or batch_size <= 0 or beam_width <= 0:
        return 0
    if (
        getattr(kv_cache_manager, "impl", None) is not None
        and hasattr(kv_cache_manager, "_get_storage_statistics")
        and hasattr(kv_cache_manager.impl, "get_life_cycle_pool_group_indices")
    ):
        return _v2_context_capacity(
            kv_cache_manager,
            batch_size,
            beam_width,
            tokens_per_block,
            extra_tokens,
            use_history_hint=use_history_hint,
        )
    if not hasattr(kv_cache_manager, "get_num_free_blocks"):
        return 0
    free_blocks = int(kv_cache_manager.get_num_free_blocks())
    if free_blocks <= 0:
        return 0
    blocks_per_req = free_blocks // (batch_size * beam_width)
    return max(0, blocks_per_req * tokens_per_block - extra_tokens)


def _context_capacity(
    kv_cache_manager: Any,
    batch_size: int,
    beam_width: int,
    kv_reserve: int,
    draft_kv_cache_manager: Any = None,
) -> int:
    """Max per-request context tokens that fit in current free KV blocks for ``batch_size`` requests."""
    extra_tokens = _alloc_extra_tokens(kv_cache_manager) + kv_reserve
    capacity = _manager_context_capacity(kv_cache_manager, batch_size, beam_width, extra_tokens)
    if draft_kv_cache_manager is not None and draft_kv_cache_manager is not kv_cache_manager:
        use_hint = bool(getattr(draft_kv_cache_manager, "_draft_pool_fixes", True)) or kv_reserve == 0
        capacity = min(
            capacity,
            _manager_context_capacity(
                draft_kv_cache_manager,
                batch_size,
                beam_width,
                extra_tokens,
                use_history_hint=use_hint,
            ),
        )
    return capacity


def _feasible_top(
    sizes_asc: list[int],
    kv_cache_manager: Any,
    beam_width: int,
    kv_reserve: int,
    dist: Distributed | None,
    mapping: Mapping,
    draft_kv_cache_manager: Any = None,
) -> int | None:
    """Largest candidate batch size that fits at least 1 context token in KV cache on every rank."""
    local_top = 0
    for size in sizes_asc:
        if (
            _context_capacity(
                kv_cache_manager, size, beam_width, kv_reserve, draft_kv_cache_manager
            )
            >= 1
        ):
            local_top = size
    agreed = _allreduce_min(dist, mapping, local_top)
    return agreed if agreed > 0 else None


_POWER_PROBE_EXPLICIT_FIELDS = frozenset(
    {"power_probe_cutoff", "power_probe_window_seconds"}
)


def _power_probe_enabled(cuda_graph_config: object) -> bool:
    if cuda_graph_config is None:
        return False
    if bool(getattr(cuda_graph_config, "power_probe", False)):
        return True
    fields_set = getattr(cuda_graph_config, "model_fields_set", ())
    if "power_probe" in fields_set:
        return False
    return bool(_POWER_PROBE_EXPLICIT_FIELDS.intersection(fields_set))


def _target_context_len(config: DecoderRunnerConfig) -> int:
    cuda_graph_config = config.cuda_graph_config
    limit = max(1, int(config.max_seq_len) - 1)
    expected_isl = getattr(cuda_graph_config, "expected_isl", None)
    expected_osl = getattr(cuda_graph_config, "expected_osl", None)
    if expected_isl is not None and expected_osl is not None:
        return min(int(expected_isl) + int(expected_osl) // 2, limit)
    return min(512, limit)


@contextlib.contextmanager
def _probe_batch(
    size: int,
    *,
    config: DecoderRunnerConfig,
    graphs: DecoderCudaGraphs,
    dummy_requests: DummyRequestFactory,
    resource_manager: ResourceManager,
    dist: Distributed | None,
    mapping: Mapping,
    target_ctx: int,
) -> Iterator[tuple[Callable[[], None], int] | None]:
    """Allocate a uniform dummy decode batch of ``size`` rows and yield ``(one_pass, context)``.

    Every row starts at ``min(target_ctx, KV capacity at size)`` and the context
    halves on KV OOM so all ranks agree. Yields ``None`` when no batch fits.
    """
    draft = _draft_shape(config)
    draft_len = 0 if draft is None else draft.tokens
    draft_len_schedule = getattr(graphs, "_dynamic_draft_len_mapping", None)
    if draft_len_schedule:
        draft_len = draft_len_schedule.get(size, draft_len)
    enable_spec_decode = draft_len > 0 or (
        config.spec_config is not None and config.spec_config.spec_dec_mode.use_one_engine()
    )

    kv_cache_manager = resource_manager.get_resource_manager(ResourceManagerType.KV_CACHE_MANAGER)
    draft_kv_cache_manager = get_draft_kv_cache_manager(config.spec_config, resource_manager)
    capacity = _context_capacity(
        kv_cache_manager,
        size,
        int(config.max_beam_width),
        0 if draft is None else draft.kv_reserve,
        draft_kv_cache_manager,
    )
    ctx = max(1, _allreduce_min(dist, mapping, max(1, min(target_ctx, capacity))))
    warmup_request = None
    while ctx >= 1:
        local_req = None
        alloc_exc: Exception | None = None
        try:
            local_req = dummy_requests.create_uniform_decode_warmup_request(
                resource_manager, size, draft_len, ctx
            )
        except Exception as exc:  # noqa: BLE001
            alloc_exc = exc
        if not _all_ranks_ok(dist, mapping, alloc_exc is None):
            if local_req is not None:
                with dummy_requests.release_batch_context(local_req, resource_manager):
                    pass
            if alloc_exc is not None:
                raise alloc_exc
            raise RuntimeError("ReactGraph power probe allocation failed on another rank.")
        if _all_ranks_ok(dist, mapping, local_req is not None):
            warmup_request = local_req
            break
        release_exc: Exception | None = None
        if local_req is not None:
            try:
                with dummy_requests.release_batch_context(local_req, resource_manager):
                    pass
            except Exception as exc:  # noqa: BLE001
                release_exc = exc
        if not _all_ranks_ok(dist, mapping, release_exc is None):
            if release_exc is not None:
                raise release_exc
            raise RuntimeError("ReactGraph power probe batch release failed on another rank.")
        if ctx == 1:
            break
        ctx = max(1, ctx // 2)

    if warmup_request is None:
        yield None
        return

    body_done = False
    release_exc: Exception | None = None
    try:
        with (
            graphs.no_cuda_graph(),
            dummy_requests.release_batch_context(warmup_request, resource_manager) as batch,
        ):
            ctx = _allreduce_min(
                dist, mapping, dummy_requests.uniform_decode_token_num(resource_manager, ctx)
            )
            graphs._prepare_capture_batch(
                batch,
                resource_manager,
                enable_spec_decode=enable_spec_decode,
                runtime_draft_len=draft_len,
            )

            def _one_pass() -> None:
                graphs.forward_discarded_warmup(
                    batch,
                    resource_manager,
                    enable_spec_decode=enable_spec_decode,
                    runtime_draft_len=draft_len,
                )

            yield _one_pass, ctx
            body_done = True
    except Exception as exc:  # noqa: BLE001
        # Peers of a rank whose setup or body raised are inside other collectives, so only a
        # release failure after a clean body is voted.
        if not body_done:
            raise
        release_exc = exc
    if not _all_ranks_ok(dist, mapping, release_exc is None):
        if release_exc is not None:
            raise release_exc
        raise RuntimeError("ReactGraph power probe batch release failed on another rank.")


def _timed_pass_s(
    one_pass: Callable[[], None], count: int, dist: Distributed | None, mapping: Mapping
) -> float:
    """Run ``count`` passes and return the slowest rank's mean pass time."""
    started = time.monotonic()
    for _ in range(count):
        one_pass()
    torch.cuda.synchronize()
    local_s = (time.monotonic() - started) / count
    return max(_allreduce_float(dist, mapping, local_s, op=ReduceOp.MAX), 1e-4)


def _prewarm(one_pass: Callable[[], None], dist: Distributed | None, mapping: Mapping) -> None:
    """Run eager passes for ``_PREWARM_S`` on every rank."""
    if _PREWARM_S <= 0:
        return
    pass_s = _timed_pass_s(one_pass, 1, dist, mapping)
    started = time.monotonic()
    passes = 0
    elapsed_s = 0.0
    while elapsed_s < _PREWARM_S:
        count = max(1, math.ceil((_PREWARM_S - elapsed_s) / pass_s))
        for _ in range(count):
            one_pass()
        torch.cuda.synchronize()
        passes += count
        elapsed_s = _allreduce_float(dist, mapping, time.monotonic() - started, op=ReduceOp.MAX)
        pass_s = max(elapsed_s / passes, 1e-4)


def _measure_window(
    one_pass: Callable[[], None],
    *,
    nvml: _RankNvml,
    dist: Distributed | None,
    mapping: Mapping,
    window_s: float,
) -> dict[str, Any]:
    """Heat up for ``_HEATUP_S``, then measure one power window with group-reduced signals.

    Returns the group TGP fraction (``pct``), clock-capped fraction
    (``capped``), least-busy rank's window utilization (``util``) and
    post-window snapshot utilization (``snapshot_util``), and the group
    boundedness signals (``group``). A missing signal is ``None``.
    """
    # Slowest rank sets the pass duration so every rank derives the same pass counts. The first
    # pass carries lazy-init cost, so the window is derived from the warm passes.
    pass_s = _timed_pass_s(one_pass, 1, dist, mapping)
    heat_passes = max(1, math.ceil(_HEATUP_S / pass_s))
    warm_pass_s = _timed_pass_s(one_pass, heat_passes, dist, mapping)
    window_passes = max(1, math.ceil(window_s / warm_pass_s))

    read_ok = True
    pre_snap: dict[str, int | None] = {}
    post_snap: dict[str, int | None] = {}
    t0 = e0 = power_w = limit_w = 0.0
    start_us = end_us = 0
    sampler: _InstantPowerSampler | None = None
    if nvml.use_instant:
        try:
            sampler = _InstantPowerSampler(nvml.power_instant_w)
            sampler.__enter__()
        except Exception:  # noqa: BLE001
            sampler = None
            read_ok = False
    if not _all_ranks_ok(dist, mapping, read_ok):
        if sampler is not None:
            sampler.__exit__(None, None, None)
        raise _NvmlProbeFailed("NVML read failed on at least one rank during power probe")
    # The window starts after the vote so its latency stays out of the window. A failed start read
    # still runs every pass so the forward collectives line up; the post-window vote then aborts.
    try:
        try:
            pre_snap = nvml.violation_snapshot()
            start_us = time.time_ns() // 1000
            if not nvml.use_instant:
                e0 = nvml.energy_j()
            t0 = time.monotonic()
            if sampler is not None:
                sampler.arm()
        except Exception:  # noqa: BLE001
            read_ok = False
        for _ in range(window_passes):
            one_pass()
        torch.cuda.synchronize()
    finally:
        if sampler is not None:
            sampler.__exit__(None, None, None)
    elapsed = max(time.monotonic() - t0, 1e-6)

    if read_ok:
        try:
            if sampler is not None:
                power_w = sampler.mean_w()
            else:
                e1 = nvml.energy_j()
                elapsed = max(time.monotonic() - t0, 1e-6)
                power_w = max(0.0, e1 - e0) / elapsed
            end_us = time.time_ns() // 1000
            post_snap = nvml.violation_snapshot()
            limit_w = nvml.power_limit_w()
        except Exception:  # noqa: BLE001
            read_ok = False

    if not _all_ranks_ok(dist, mapping, read_ok):
        raise _NvmlProbeFailed("NVML read failed on at least one rank during power probe")

    def _reduce(value: float | None, op: ReduceOp) -> float | None:
        reduced = _allreduce_float(dist, mapping, -1.0 if value is None else value, op=op)
        return None if reduced < 0 else reduced

    local_pct = power_w / limit_w if limit_w > 0 else 0.0
    ep = getattr(mapping, "moe_ep_size", 1) > 1
    local_util = _window_util(nvml, post_snap, start_us, end_us)
    window = {
        "pct": (
            _allreduce_float(dist, mapping, local_pct, op=ReduceOp.MAX)
            if ep
            else _allreduce_mean(dist, mapping, local_pct)
        ),
        # Any capped rank gates the step; the least-busy rank sets utilization.
        "capped": _reduce(power_search.capped_fraction(pre_snap, post_snap, elapsed), ReduceOp.MAX),
        "util": _reduce(local_util, ReduceOp.MIN),
        "snapshot_util": _reduce(_util_fraction(post_snap), ReduceOp.MIN),
    }
    window["group"] = power_search.reduce_signals(
        power_search.window_signals(
            pre_snap, post_snap, window_s=elapsed, p_wall=local_pct, u_res=local_util
        ),
        lambda value, op: _allreduce_float(
            dist, mapping, value, op=ReduceOp.MIN if op == "min" else ReduceOp.MAX
        ),
    )
    return window


def _measure_size(
    size: int,
    *,
    config: DecoderRunnerConfig,
    graphs: DecoderCudaGraphs,
    dummy_requests: DummyRequestFactory,
    resource_manager: ResourceManager,
    nvml: _RankNvml,
    dist: Distributed | None,
    mapping: Mapping,
    target_ctx: int,
    tgp_cutoff: float,
    window_s: float,
    relative_cutoff: float | None = None,
    ceiling_ctx: int | None = None,
) -> tuple[str, int]:
    """Classify eager decode at ``size`` with every row holding up to ``target_ctx`` tokens.

    Returns the state and the per-row context length measured. The state is
    ``hot`` or ``cold`` (see ``power_search.classify_physical`` and
    ``power_search.veto``); ``unmeasured`` when no dummy batch could be
    allocated (the context length is then ``target_ctx``), or ``ambiguous``
    when the samples never cleared the cutoffs.
    """
    with _probe_batch(
        size,
        config=config,
        graphs=graphs,
        dummy_requests=dummy_requests,
        resource_manager=resource_manager,
        dist=dist,
        mapping=mapping,
        target_ctx=target_ctx,
    ) as probe:
        if probe is None:
            return "unmeasured", target_ctx
        one_pass, ctx = probe
        pct_tgp_samples: list[float] = []
        capped_samples: list[float] = []
        util_samples: list[float] = []
        util_missing = False
        groups: list[dict[str, float | None]] = []
        classification: dict[str, str | None] = {"state": "ambiguous"}
        for _ in range(power_search.MAX_SAMPLES):
            window = _measure_window(
                one_pass, nvml=nvml, dist=dist, mapping=mapping, window_s=window_s
            )
            pct_tgp_samples.append(window["pct"])
            if window["capped"] is not None:
                capped_samples.append(window["capped"])
            if window["util"] is None:
                util_missing = True
            else:
                util_samples.append(window["util"])
            groups.append(window["group"])
            # Power alone decides only until the first window with cap telemetry.
            applicable_relative_cutoff = (
                relative_cutoff if ceiling_ctx is None or ctx == ceiling_ctx else None
            )
            classification = power_search.classify_physical(
                pct_tgp_samples,
                capped_samples or None,
                None if util_missing else util_samples,
                tgp_cutoff=tgp_cutoff,
                relative_cutoff=applicable_relative_cutoff,
            )
            if classification["state"] != "pending":
                break
        if util_missing or classification["state"] == "pending":
            return "ambiguous", ctx
        state = power_search.veto(
            classification, groups, power_search.Thresholds(wall_cutoff=tgp_cutoff)
        )
        return state, ctx


def _measure_ceiling(
    size: int,
    *,
    config: DecoderRunnerConfig,
    graphs: DecoderCudaGraphs,
    dummy_requests: DummyRequestFactory,
    resource_manager: ResourceManager,
    nvml: _RankNvml,
    dist: Distributed | None,
    mapping: Mapping,
    target_ctx: int,
    tgp_cutoff: float,
    window_s: float,
) -> tuple[float | None, int | None]:
    """Prewarm, then measure the eager saturation ceiling at ``size``.

    Returns ``(relative_cutoff, ceiling_ctx)``. The ceiling is a power
    reference only if every ceiling window reported utilization and their mean
    reached ``HOST_UTIL_CUTOFF``, since a host-gapped ceiling draws less than a
    saturated device. Returns ``(None, None)`` otherwise, or when no dummy
    batch could be allocated.
    """
    with _probe_batch(
        size,
        config=config,
        graphs=graphs,
        dummy_requests=dummy_requests,
        resource_manager=resource_manager,
        dist=dist,
        mapping=mapping,
        target_ctx=target_ctx,
    ) as probe:
        if probe is None:
            return None, None
        one_pass, ceiling_ctx = probe
        _prewarm(one_pass, dist, mapping)
        windows = [
            _measure_window(one_pass, nvml=nvml, dist=dist, mapping=mapping, window_s=window_s)
            for _ in range(power_search.MIN_SAMPLES)
        ]
    utils = [window["util"] for window in windows if window["util"] is not None]
    if len(utils) < len(windows) or sum(utils) / len(utils) < power_search.HOST_UTIL_CUTOFF:
        return None, None
    ceiling_pct = sum(window["pct"] for window in windows) / len(windows)
    return power_search.effective_cutoff(tgp_cutoff, ceiling_pct), ceiling_ctx


def apply_power_probe(
    config: DecoderRunnerConfig,
    graphs: DecoderCudaGraphs,
    dummy_requests: DummyRequestFactory,
    resource_manager: ResourceManager,
    dist: Distributed | None,
    mapping: Mapping,
    *,
    already_resolved: bool = False,
) -> bool:
    """Probe eager decode power before CUDA graph capture and prune power-saturated sizes.

    Returns ``True`` when the power boundary has been resolved (either a cutoff
    was applied or every candidate up to ``cuda_graph_batch_sizes[-1]`` was
    confirmed below saturation), so final warmup does not re-probe.
    """
    if already_resolved:
        return True
    cuda_graph_config = config.cuda_graph_config
    runner = graphs.cuda_graph_runner
    if not _power_probe_enabled(cuda_graph_config) or not runner.enabled:
        return False
    if _batch_sizes_set_by_user(cuda_graph_config):
        if mapping.rank == 0:
            logger.warning(
                "ReactGraph power probe skipped: cuda_graph_config.batch_sizes is set explicitly."
            )
        return False
    if (
        mapping.dwdp_enabled
        or mapping.has_cp_helix()
        or len(config.cuda_graph_batch_sizes) < 2
    ):
        return False

    kv_cache_manager = resource_manager.get_resource_manager(ResourceManagerType.KV_CACHE_MANAGER)
    if kv_cache_manager is None:
        return False
    is_v2 = isinstance(kv_cache_manager, KVCacheManagerV2)
    eligible = is_v2 and not getattr(kv_cache_manager, "keeps_recurrent_state", False)
    if not _all_ranks_ok(dist, mapping, eligible):
        if not is_v2 and mapping.rank == 0:
            logger.info(
                "ReactGraph power probe skipped: KV cache manager is not KVCacheManagerV2."
            )
        return False

    sizes_asc = sorted(int(s) for s in config.cuda_graph_batch_sizes)
    estimating = bool(getattr(kv_cache_manager, "is_estimating_kv_cache", False))
    draft = _draft_shape(config)
    if draft is None:
        return False

    draft_kv_cache_manager = get_draft_kv_cache_manager(config.spec_config, resource_manager)
    feasible_top = _feasible_top(
        sizes_asc,
        kv_cache_manager,
        int(config.max_beam_width),
        draft.kv_reserve,
        dist,
        mapping,
        draft_kv_cache_manager,
    )
    if feasible_top is None:
        if estimating:
            logger.info(
                "ReactGraph estimation power probe skipped: no candidate size fits temporary "
                "KV at context 1; deferring to final warmup."
            )
        return False

    draft_len_schedule = getattr(graphs, "_dynamic_draft_len_mapping", None)
    if draft_len_schedule and len({draft_len_schedule.get(s, draft.tokens) for s in sizes_asc}) > 1:
        if mapping.rank == 0:
            logger.info(
                "ReactGraph power probe skipped: scheduled draft lengths differ across "
                "candidate batch sizes."
            )
        return False

    nvml: _RankNvml | None = None
    try:
        nvml = _RankNvml(torch.cuda.current_device())
    except Exception as exc:  # noqa: BLE001
        logger.warning(f"ReactGraph power probe skipped: NVML unavailable ({exc}).")

    if not _all_ranks_ok(dist, mapping, nvml is not None):
        if nvml is not None:
            nvml.close()
        return False

    assert nvml is not None
    candidates = [s for s in sizes_asc if s <= feasible_top]
    target_ctx = _target_context_len(config)
    tgp_cutoff = float(cuda_graph_config.power_probe_cutoff)
    measure_kwargs: dict[str, Any] = dict(
        config=config,
        graphs=graphs,
        dummy_requests=dummy_requests,
        resource_manager=resource_manager,
        nvml=nvml,
        dist=dist,
        mapping=mapping,
        target_ctx=target_ctx,
        tgp_cutoff=tgp_cutoff,
        window_s=float(cuda_graph_config.power_probe_window_seconds),
    )
    contexts: dict[int, int] = {}
    started = time.monotonic()
    pending_note = "deferring to final warmup" if estimating else "keeping all decode CUDA graphs"

    try:
        relative_cutoff, ceiling_ctx = _measure_ceiling(candidates[-1], **measure_kwargs)

        def _measure(size: int) -> str:
            state, contexts[size] = _measure_size(
                size,
                relative_cutoff=relative_cutoff,
                ceiling_ctx=ceiling_ctx,
                **measure_kwargs,
            )
            if state == "unmeasured":
                raise _PowerBoundaryUnresolved(f"batch {size} was unmeasured")
            return state

        search = power_search.search_power_boundary(candidates, _measure)
    except _NvmlProbeFailed as exc:
        logger.warning(f"ReactGraph power probe aborted: {exc}.")
        return False
    except _PowerBoundaryUnresolved as exc:
        logger.info(f"ReactGraph power probe unresolved: {exc}; {pending_note}.")
        return False
    finally:
        nvml.close()
        torch.cuda.synchronize()

    elapsed = time.monotonic() - started
    decode_top = search["cutoff"]
    if search["top"] == "ambiguous" or decode_top == 0:
        reason = (
            f"batch {candidates[-1]} was ambiguous"
            if search["top"] == "ambiguous"
            else f"no candidate below batch {search['first_hot']} was confirmed cold"
        )
        logger.info(f"ReactGraph power probe unresolved: {reason}; {pending_note}.")
        return False

    if decode_top is None:
        probe_ctx = contexts[candidates[-1]]
        if feasible_top < sizes_asc[-1] or probe_ctx < target_ctx:
            logger.info(
                f"ReactGraph {'estimation ' if estimating else ''}power probe found no cutoff "
                f"up to batch {feasible_top} at context {probe_ctx} (candidates up to "
                f"{sizes_asc[-1]}, target context {target_ctx}); {pending_note} ({elapsed:.1f}s)."
            )
            return False
        logger.info(
            f"ReactGraph power probe kept all {len(sizes_asc)} decode CUDA graphs: "
            f"no power saturation up to batch {sizes_asc[-1]} ({elapsed:.1f}s)."
        )
        return True

    kept = _apply_decode_top(config, runner, decode_top, decode_limit=decode_top)
    logger.info(
        f"ReactGraph power probe ({'estimation' if estimating else 'final'}): "
        f"kept {len(kept)} of {len(sizes_asc)} decode CUDA graphs (up to batch {kept[-1]}); "
        f"larger batches are power-saturated and run eager ({elapsed:.1f}s)."
    )
    return True
