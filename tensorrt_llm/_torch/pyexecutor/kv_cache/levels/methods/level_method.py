# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Level methods of KV cache manager v2: main's ``KVCacheCompressionManager`` with the decision points of the cache
levels (``gpu.hi``, ``gpu.lo``, ``host.hi``, ``host.lo``, ...).

A method is built by main's factory, handed to ``KVCacheManagerV2`` as its codec provider (the cells it defines,
``method_cells``, join the manager's transition matrix), bound by main's ``bind_kv_cache_managers`` and driven by
the executor's resource cycle. It acts only through ``self.kv`` (``ManagerLevelApi``).
"""

from __future__ import annotations

import numbers
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any, Dict, Mapping, Optional, Sequence, Tuple

from tensorrt_llm._torch.pyexecutor.kv_cache.levels.transfer import (
    GPU_HI,
    GPU_LO,
    ManagerLevelApi,
    RequestRef,
    request_id_of,
)
from tensorrt_llm._torch.pyexecutor.resource_manager import KVCacheCompressionManager

if TYPE_CHECKING:
    from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2
    from tensorrt_llm._torch.pyexecutor.llm_request import LlmRequest
    from tensorrt_llm._torch.pyexecutor.scheduler import ScheduledRequests

__all__ = [
    "GPU_HI",
    "GPU_LO",
    "KvLevelPolicy",
    "LevelMethodExposure",
    "ManagerEvents",
    "NOTE_HOOKS",
    "StepInfo",
]

#: The hooks in which no page may move (``transfer`` answers NOT_ALLOWED there): main's three hooks that are no
#: decision point, and what the manager tells.
NOTE_HOOKS = (
    "on_request_init",
    "on_generation_step_begin",
    "on_request_finish",
    "on_request_resumed",
    "on_request_suspended",
    "forget_request",
)


@dataclass(frozen=True)
class StepInfo:
    """What ``on_step_end`` and ``on_request_last_step`` are told about the step."""

    index: int  # steps delivered so far, from 1
    scheduled_batch: Optional[object] = (
        None  # the executor's ``ScheduledRequests`` (None from the manager's step)
    )
    kind: str = ""  # "context", "generation" or "mixed"


def step_kind(scheduled_batch: object) -> str:
    context = bool(scheduled_batch.context_requests)
    generation = bool(scheduled_batch.generation_requests)
    return "mixed" if context and generation else "context" if context else "generation"


class KvLevelPolicy(KVCacheCompressionManager):
    """The base class of a level method; the default bodies do nothing beyond the engine's own behaviour.

    Blocks may move in the decision points ``on_step_end``, ``on_blocks_committed``, ``on_request_last_step``
    and main's ``on_context_step_end`` / ``on_generation_step_end``; every hook of ``NOTE_HOOKS`` is a note.
    """

    #: Handed to ``KVCacheManagerV2(cold_page_codec_provider=)`` before any pool exists.
    provides_cold_page_codec = True
    #: What the KV cache manager and the executor's builder recognise a level method by (on the class).
    is_level_method = True
    #: Levels that must be built for the method to bind.
    requires_levels: Tuple[str, ...] = ()
    #: Level pairs the method moves pages along with ``transfer``: algorithm cells of the matrix.
    requires_transfers: Tuple[Tuple[str, str], ...] = ()
    #: The method's own default shares: hardware ("gpu", "host", "disk") -> the low-precision share of its budget.
    default_lo_fraction: Mapping[str, Optional[float]] = {}

    def __init__(self, config, *, pretrained_config=None, model_engine=None) -> None:
        super().__init__(config, pretrained_config=pretrained_config)
        self.model_engine = model_engine
        self.kv: Optional[ManagerLevelApi] = (
            None  # None: not bound to a manager with levels; no hook is delivered
        )
        self.codec_provider: Optional[object] = (
            None  # the codec provider of the low levels (the model family's)
        )
        self.executor_driven = (
            False  # True from main's bind on; False for a policy the manager created itself
        )
        self.last_steps = 0  # finished requests that were given their last decision point
        self._passes = 0
        self._reported_blocks: Dict[int, int] = {}  # request id -> committed blocks reported so far
        self._reports_commits = (
            type(self).on_blocks_committed is not KvLevelPolicy.on_blocks_committed
        )

    # ---- binding ----

    def bind_kv_cache_managers(
        self,
        kv_cache_manager: "KVCacheManagerV2",
        draft_kv_cache_manager: Optional["KVCacheManagerV2"] = None,
    ) -> None:
        """Main's bind: the executor's cycle drives the method from now on, and the manager tells it its events.
        Without a level table (the KV cache estimation build, main's tiers) a method that needs a low-precision
        level stays inactive."""
        super().bind_kv_cache_managers(kv_cache_manager, draft_kv_cache_manager)
        self.executor_driven = True
        if getattr(kv_cache_manager, "_cache_levels", None) is None and (
            kv_cache_manager.is_estimating_kv_cache or method_low_levels(self)
        ):
            return
        self.bind_level_api(ManagerLevelApi(kv_cache_manager))
        from tensorrt_llm._torch.pyexecutor.kv_cache.levels.hooks import level_hooks

        level_hooks(kv_cache_manager).add_policy(ManagerEvents(self))

    def bind_level_api(self, api: ManagerLevelApi) -> None:
        """Start using ``api``; a policy the manager created itself is driven by the manager's own step.

        Raises:
            ValueError: A required level is not built, or a cell the method moves pages along is not one an
                algorithm may take.
        """
        name = getattr(self.config, "name", type(self).__name__)
        built = list(api.level_names)
        missing = [level for level in self.requires_levels if level not in built]
        if missing:
            raise ValueError(
                f"level policy {name!r} needs level(s) {missing}, but cache_levels built {built}."
            )
        for (src, dst), kind in method_cells(self).items():
            if kind in ("algorithm", "both") and not api.transfer_allowed(src, dst):
                found = (
                    api.transition(src, dst)[0] if src in built and dst in built else "not built"
                )
                raise ValueError(
                    f"level policy {name!r} moves blocks from {src} to {dst}, but cache_levels does not allow that "
                    f"transfer: the transition matrix has it as {found!r}."
                )
        self.kv = api
        if not self.executor_driven:
            from tensorrt_llm._torch.pyexecutor.kv_cache.levels.hooks import level_hooks

            level_hooks(api.manager).add_policy(self, api.mover)

    def shutdown(self) -> None:
        self.kv = None
        self.kv_cache_manager = self.draft_kv_cache_manager = None
        self._reported_blocks.clear()

    # ---- delivery: the executor's cycle (main's three calls) and the manager's own step ----

    def deliver_note(self, hook: str, *args) -> None:
        """Deliver a hook of ``NOTE_HOOKS``: for its length ``transfer`` moves nothing."""
        if self.kv is None:
            return
        with self.kv.in_note(hook):
            getattr(self, hook)(*args)

    def step_end(
        self, requests: Sequence["LlmRequest"], kind: str, scheduled_batch: Optional[object] = None
    ) -> None:
        """``on_step_end`` with the running requests of a step, after its commits."""
        self._passes += 1
        running = [
            request
            for request in requests
            if not getattr(request, "is_dummy_request", False) and self.kv.is_running(request)
        ]
        self.on_step_end(running, StepInfo(self._passes, scheduled_batch, kind))

    def prepare_resources(self, scheduled_batch: "ScheduledRequests") -> None:
        if self.kv is None:
            return
        for request in scheduled_batch.context_requests:
            if request.is_first_context_chunk:
                self.deliver_note("on_request_init", request)
        self.deliver_note("on_generation_step_begin", scheduled_batch)

    def update_resources(
        self,
        scheduled_batch: "ScheduledRequests",
        attn_metadata: Optional[object] = None,
        kv_cache_dtype_byte_size: Optional[float] = None,
    ) -> None:
        if self.kv is None:
            return
        mover = self.kv.mover
        before = getattr(mover, "pages_moved", 0)
        self.step_end(scheduled_batch.all_requests(), step_kind(scheduled_batch), scheduled_batch)
        super().update_resources(scheduled_batch, attn_metadata, kv_cache_dtype_byte_size)
        if mover is not None and mover.pages_moved != before:
            mover.record(
                mover.pages_moved - before, attn_metadata
            )  # the runtime's state and trace of the levels

    def free_resources(self, request: "LlmRequest") -> None:
        """The executor frees a request after the manager's update of its last pass and before that pass's step
        end: a request that finished (or was cancelled) gets its last decision point here, then main's hook."""
        if self.kv is None:
            return
        if self._finished(request):
            from tensorrt_llm._torch.pyexecutor.scheduler import ScheduledRequests

            generation = int(getattr(request, "py_decoding_iter", 0) or 0) > 1
            batch = ScheduledRequests()
            (batch.generation_requests if generation else batch.context_requests_last_chunk).append(
                request
            )
            self.last_steps += 1
            self.on_request_last_step(
                request,
                StepInfo(self._passes + 1, batch, "generation" if generation else "context"),
            )
        self.deliver_note("on_request_finish", request)

    def _finished(self, request: "LlmRequest") -> bool:
        """Finished (end, stop, length), cancelled, or handed over completely; and still running for the level API
        (not suspended, not in a hand-over). Not a request that failed, timed out or is paused."""
        if getattr(request, "is_dummy_request", False) or getattr(request, "is_dummy", False):
            return False
        ended = request.is_disagg_context_complete_state or (
            request.is_generation_complete_state
            and (request.is_finished_without_error or request.is_finished_due_to_cancellation)
        )
        return bool(ended) and self.kv.is_running(request)

    # ---- the hooks beyond main's five ----

    def on_step_end(
        self, requests: Sequence["LlmRequest"], step: Optional[StepInfo] = None, **kwargs
    ) -> None:
        """After the commits of a step, with its running requests. The default reports each request's new
        commits to ``on_blocks_committed`` (for a class that overrides it)."""
        if not self._reports_commits:
            return
        for request in requests:
            request_id = request_id_of(request)
            committed = self.kv.num_committed_blocks(request)
            reported = self._reported_blocks.get(request_id, 0)
            if committed > reported:
                self._reported_blocks[request_id] = committed
                self.on_blocks_committed(request, reported, committed - 1)

    def on_blocks_committed(
        self, request: "LlmRequest", first_block: int, last_block: int, **kwargs
    ) -> None:
        """Blocks ``first_block..last_block`` of a running request were committed."""

    def on_request_last_step(
        self, request: "LlmRequest", step: Optional[StepInfo] = None, **kwargs
    ) -> None:
        """The last decision point of a request that finished; the default is a step end for it alone."""
        self.on_step_end([request], step)

    def on_request_resumed(self, request: RequestRef, **kwargs) -> None:
        """The KV cache of ``request`` is active again."""

    def on_request_suspended(self, request: RequestRef, **kwargs) -> None:
        """The KV cache of ``request`` was suspended: memory pressure may take its pages."""

    def forget_request(self, request_id: int) -> None:
        """The manager closes the KV cache of ``request_id``: drop what the method keeps for it."""
        self._reported_blocks.pop(int(request_id), None)

    def stats(self) -> Dict[str, Any]:
        """The method's counters, for the manager's level state."""
        return {}

    # ---- helpers ----

    def committed_tokens(self, request: RequestRef) -> int:
        """The committed tokens whose block is committed too: a window at the end of a sequence counts back from it."""
        return min(
            self.kv.num_committed_blocks(request) * self.kv.tokens_per_block,
            self.kv.num_committed_tokens(request),
        )

    def default_shares(self, manager: "KVCacheManagerV2") -> Mapping[str, Optional[float]]:
        """``default_lo_fraction``; gpu.lo gets at most what the longest request leaves of the GPU KV budget."""
        declared = dict(self.default_lo_fraction or {})
        fixed = declared.get("gpu")
        if not fixed or manager.is_estimating_kv_cache:
            return declared
        rest, _longest = share_left_by_the_longest_request(manager)
        if rest is not None and rest < float(fixed):
            declared["gpu"] = max(MIN_DEFAULT_GPU_LO_SHARE, rest)
        return declared

    def level_shares(self, manager: "KVCacheManagerV2") -> Optional[Dict[str, float]]:
        """Main's hook of the level split: a level method answers it with ``default_shares(manager)``."""
        return {
            hardware: value
            for hardware, value in self.default_shares(manager).items()
            if value is not None
        }


#: The same class under the name the method framework had for main's side of it.
LevelMethodExposure = KvLevelPolicy


class ManagerEvents:
    """What the manager tells an executor-driven method (resume, suspend, close: notes), and what the manager's
    level state reports of it."""

    executor_driven = True

    def __init__(self, method: KvLevelPolicy) -> None:
        self.method = method

    @property
    def config(self) -> object:
        return self.method.config

    def deliver_note(self, hook: str, *args) -> None:
        self.method.deliver_note(hook, *args)

    def stats(self) -> Dict[str, Any]:
        return {
            **self.method.stats(),
            "policy_driver": "executor",
            "executor_last_steps": self.method.last_steps,
        }


# ---- the default shares ----

#: The least share of the GPU KV budget a default gives gpu.lo.
MIN_DEFAULT_GPU_LO_SHARE = 0.1
#: The slack the plan of the default shares adds to the longest request (a share of its tokens).
_LONGEST_REQUEST_MARGIN = 0.02


def share_left_by_the_longest_request(manager: "KVCacheManagerV2") -> tuple:
    """``(share of the GPU KV budget left when gpu.hi holds the longest request, its tokens)``; ``(None, 0)`` for
    a manager that does not know its GPU KV budget. The built pools are checked against it afterwards
    (``levels.manager.fit_default_shares``)."""
    quota = getattr(manager, "_cache_levels_gpu_quota", None)
    longest = int(getattr(manager, "max_seq_len", 0) or 0)
    quota_for = getattr(manager, "_gpu_quota_for_max_tokens", None)
    if not quota or longest <= 0 or quota_for is None:
        return None, 0
    per_block = max(1, int(manager.tokens_per_block))
    kv_cache_config = getattr(manager, "_cache_levels_kv_cache_config", None)
    utilisation = float(getattr(kv_cache_config, "max_util_for_resume", 1.0) or 1.0)
    extra = int(getattr(manager, "_kv_alloc_extra_tokens", 0) or 0) + 2 * per_block
    padded = -(-(longest + int(longest * _LONGEST_REQUEST_MARGIN)) // per_block) * per_block
    needed = int(quota_for(padded + extra, utilisation))
    return max(0.0, 1.0 - needed / float(quota)), longest


# ---- the cells of a method: the extension point ----


def method_cells(method: object) -> Dict[Tuple[str, str], str]:
    """The transition-matrix cells a method (object or class) defines: ``requires_transfers`` as algorithm cells,
    then ``level_transition_cells`` (main's ``KVCacheCompressionManager`` hook, ``{(src, dst): kind}``)."""
    cells = {
        (str(src), str(dst)): "algorithm" for src, dst in getattr(method, "requires_transfers", ())
    }
    defined = getattr(method, "level_transition_cells", None)
    if isinstance(defined, Mapping):
        cells.update(
            {
                (str(src), str(dst)): str(getattr(kind, "value", kind))
                for (src, dst), kind in defined.items()
            }
        )
    return cells


#: The hardware names ``level_shares`` takes, and whether a share may be 1 (no high-precision level there).
_SHARE_MAY_BE_ONE = {"gpu": False, "host": True, "disk": True}


def method_level_shares(method: object, manager: "KVCacheManagerV2") -> Dict[str, float]:
    """The shares a method gives its low-precision levels (main's ``KVCacheCompressionManager.level_shares`` hook),
    checked as ``kv_cache_config.cache_levels`` checks its own; a None value is left out (the built-in default).

    Raises:
        ValueError: A key is not "gpu", "host" or "disk", or a share is not a number of at least 0 and less than 1
            (gpu: gpu.hi cannot be empty) or at most 1 (host, disk).
    """
    name = getattr(getattr(method, "config", None), "algorithm", None) or type(method).__name__
    checked: Dict[str, float] = {}
    for hardware, value in dict(method.level_shares(manager) or {}).items():
        key = str(getattr(hardware, "value", hardware))
        if key not in _SHARE_MAY_BE_ONE:
            raise ValueError(
                f"level_shares() of the method {name!r} gives a share to {hardware!r}; the keys are 'gpu', 'host' "
                "and 'disk'."
            )
        if value is None:
            continue
        number = (
            float(value)
            if isinstance(value, numbers.Real) and not isinstance(value, bool)
            else None
        )
        if number is None or not (
            0.0 <= number < 1.0 or (number == 1.0 and _SHARE_MAY_BE_ONE[key])
        ):
            limit = (
                "at most 1" if _SHARE_MAY_BE_ONE[key] else "less than 1 (gpu.hi cannot be empty)"
            )
            raise ValueError(
                f"level_shares()[{key!r}]={value!r} of the method {name!r} is out of range; it must be a number of "
                f"at least 0 and {limit}."
            )
        checked[key] = number
    return checked


def method_low_levels(method: Optional[object]) -> Tuple[str, ...]:
    """The low-precision levels a method declares (``requires_levels`` and its cells), in the order gpu, host, disk."""
    names = {str(level) for level in getattr(method, "requires_levels", ()) or ()}
    names.update(str(level) for pair in method_cells(method) for level in pair)
    return tuple(level for level in ("gpu.lo", "host.lo", "disk.lo") if level in names)


def with_method_cells(settings: object, method: Optional[object]) -> object:
    """The cache-levels settings of a plan with the cells the manager's method defines; the user's
    ``rules.transitions`` win. Settings without the matrix fields are returned as they are."""
    cells = method_cells(method) if method is not None else {}
    if not cells or not hasattr(settings, "policy_cells"):
        return settings
    merged = {f"{src}->{dst}": kind for (src, dst), kind in cells.items()}
    for pair, kind in dict(getattr(settings, "policy_cells", {}) or {}).items():
        merged.setdefault(
            str(pair) if isinstance(pair, str) else f"{pair[0]}->{pair[1]}", str(kind)
        )
    return replace(settings, policy_cells=merged)
