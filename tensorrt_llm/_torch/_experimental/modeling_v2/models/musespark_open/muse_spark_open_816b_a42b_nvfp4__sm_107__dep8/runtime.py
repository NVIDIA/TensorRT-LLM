# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The executor hooks the shell declares (``tensorrt_llm/_torch/pyexecutor/runtime_hooks.py``).

The executor reads a model's hooks through ``runtime_hooks_of``; the shell's
``runtime_hooks`` property returns what ``make_runtime_hooks`` built, or None, which
the executor reads as the all-off default. ``make_runtime_hooks`` builds the hooks of
the plan's executor-hook fast paths (``EXECUTOR_INSTALLERS``, each contributing
``RuntimeHooks`` fields) and returns None when the plan has none.

Two executor fast paths exist. ``kv_slot_colocate`` (``kernels/kv_slot_colocate``) is the
engine's ``RuntimeHooks.kv_cache_manager_class``: the executor builds the KV cache manager V2
with the co-located K/V slot order of the declared engine edits E1/E2.

``adp_context_admission``: ``AdpContextAdmission`` is
the engine's ``RuntimeHooks.context_admission`` (``ContextAdmission``), which the
executor calls once per schedule on every attention-DP rank. Under attention data
parallelism the engine never waits to batch context work across ranks, so a burst of
context requests runs as several ragged steps, each as long as its largest rank's
context load. The admission holds every rank's context requests -- never a generation
request -- until every rank has a full context step (``AdmissionLimits.min_tokens``)
or cannot take more, or a limit is hit, so a burst runs as one full step per rank.
Every rank takes the same decision from one all-gather of nine integers per schedule.
Its limits are this target's constants (``DEP8_ADMISSION``).

Under disaggregated serving the admission is inactive, except on a context server that
opts in (``MUSESPARK_OPEN_DEP8_CTX_ADMISSION=1`` with ``MUSESPARK_OPEN_DEP8_SERVER_ROLE=ctx``):
a context server runs no generation work, so a hold never delays a decode, and at partial
load its steps otherwise run with one or two ranks carrying context while the others pad
(each step pays the full fixed cost of the attention-DP forward). It then uses
``DISAGG_CTX_ADMISSION``, or the fields ``MUSESPARK_OPEN_DEP8_CTX_ADMISSION_LIMITS`` names
(comma-separated ``field=value`` of ``AdmissionLimits``). Off (the default), nothing changes.
"""

from __future__ import annotations

import dataclasses
import os
import time
import weakref
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from tensorrt_llm.logger import logger

from . import dispatch as _dispatch

# --------------------------------------------------------------------------
# adp_context_admission: limits, decision, the per-executor hold
# --------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class AdmissionLimits:
    """When a context hold ends.

    ``min_tokens``: context compute tokens per rank that make a full step.
    ``max_wait_iters`` / ``max_wait_ms``: the longest hold, in held schedules and in
    milliseconds (0 ms: no wall-clock limit). ``stall_ms``: release once no request was
    admitted for this long (0: off). ``idle_sleep_ms``: sleep per held schedule while no
    rank has generation work, instead of spinning. ``max_wait_ms_mixed``: the longest
    hold while any rank has generation work (0: never hold then). ``empty_rank_ms``:
    None, a rank without context work counts as not full; a number, such a rank stops
    counting once no request was admitted for that long (0: at once).

    Raises:
        ValueError: for ``min_tokens`` or ``max_wait_iters`` below 1, or a negative time.
    """

    min_tokens: int
    max_wait_iters: int
    max_wait_ms: float
    stall_ms: float
    idle_sleep_ms: float
    max_wait_ms_mixed: float
    empty_rank_ms: Optional[float] = None

    def __post_init__(self) -> None:
        times = (self.max_wait_ms, self.stall_ms, self.idle_sleep_ms, self.max_wait_ms_mixed)
        if (
            self.min_tokens < 1
            or self.max_wait_iters < 1
            or min(times) < 0
            or (self.empty_rank_ms is not None and self.empty_rank_ms < 0)
        ):
            raise ValueError(
                f"{_dispatch.TAG} dep8 admission limits: min_tokens and max_wait_iters must be "
                f">= 1 and every time >= 0, got {self}"
            )

    def describe(self) -> str:
        """The limits, for the log line."""
        empty = "off" if self.empty_rank_ms is None else f"{self.empty_rank_ms:g}"
        return (
            f"min_tokens={self.min_tokens} max_wait_iters={self.max_wait_iters} "
            f"max_wait_ms={self.max_wait_ms:g} stall_ms={self.stall_ms:g} "
            f"idle_sleep_ms={self.idle_sleep_ms:g} max_wait_ms_mixed={self.max_wait_ms_mixed:g} "
            f"empty_rank_ms={empty}"
        )


#: The DEP8 hold. 7,800: five 1,600-token requests per rank make the 8,000-token step
#: (at most max_num_tokens 8,192), less the slack a partial prefix reuse takes (a rank at
#: 7,999 compute tokens). 1,500 ms covers the measured spread of executor arrivals of a
#: 40-request burst (median 0.84 s, max 1.29 s). 300 ms of no arrivals ends a hold that
#: cannot fill every rank. 0 for the mixed bound: never hold while any rank decodes. 2 ms
#: of sleep per idle held schedule. Empty ranks count as not full (a 40-request burst
#: reaches every rank).
DEP8_ADMISSION = AdmissionLimits(
    min_tokens=7800,
    max_wait_iters=2000,
    max_wait_ms=1500.0,
    stall_ms=300.0,
    idle_sleep_ms=2.0,
    max_wait_ms_mixed=0.0,
    empty_rank_ms=None,
)

#: The opt-in that arms the admission on a disaggregated context server (see the module docstring).
DISAGG_CTX_ENV = "MUSESPARK_OPEN_DEP8_CTX_ADMISSION"
#: ``field=value`` overrides of ``DISAGG_CTX_ADMISSION``, comma-separated.
DISAGG_CTX_LIMITS_ENV = "MUSESPARK_OPEN_DEP8_CTX_ADMISSION_LIMITS"
#: The server role variable the renders set (``weights.ROLE_ENV``).
_ROLE_ENV = "MUSESPARK_OPEN_DEP8_SERVER_ROLE"

#: The hold on a disaggregated context server. Requests arrive one by one there (a few a
#: second per server), so a hold ends mostly by its wall-clock or stall limit, not by full
#: ranks: 300 ms bounds what the first request of a hold waits (a few percent of a time to
#: first token whose p50 is seconds), 250 ms of no arrivals ends a hold that cannot grow.
#: 6,000 compute tokens make a rank full (a step of four full ranks costs about a quarter
#: per token of a one-rank step on this target). Never mixed (no generation work there).
DISAGG_CTX_ADMISSION = AdmissionLimits(
    min_tokens=6000,
    max_wait_iters=2000,
    max_wait_ms=300.0,
    stall_ms=250.0,
    idle_sleep_ms=2.0,
    max_wait_ms_mixed=0.0,
    empty_rank_ms=None,
)


def disagg_ctx_limits(environ: Any = os.environ) -> Optional[AdmissionLimits]:
    """The limits of the opt-in hold on a disaggregated context server, or None when it is off.

    On only with ``DISAGG_CTX_ENV=1`` and the server role ``ctx``. ``DISAGG_CTX_LIMITS_ENV``
    overrides fields of ``DISAGG_CTX_ADMISSION`` (``min_tokens`` and ``max_wait_iters`` as
    integers, the times in milliseconds, ``empty_rank_ms=off`` for None).

    Raises:
        ValueError: for an unknown field or a value the field does not take.
    """
    if (environ.get(DISAGG_CTX_ENV) or "0").strip() != "1":
        return None
    if (environ.get(_ROLE_ENV) or "").strip().lower() != "ctx":
        return None
    raw = (environ.get(DISAGG_CTX_LIMITS_ENV) or "").strip()
    if not raw:
        return DISAGG_CTX_ADMISSION
    fields = {f.name for f in dataclasses.fields(AdmissionLimits)}
    changes: Dict[str, Any] = {}
    for item in raw.split(","):
        name, _, value = item.partition("=")
        name, value = name.strip(), value.strip()
        if name not in fields or not value:
            raise ValueError(
                f"{_dispatch.TAG} dep8 {DISAGG_CTX_LIMITS_ENV}: bad item {item!r} "
                f"(fields {sorted(fields)})"
            )
        if name == "empty_rank_ms" and value.lower() == "off":
            changes[name] = None
        elif name in ("min_tokens", "max_wait_iters"):
            changes[name] = int(value)
        else:
            changes[name] = float(value)
    return dataclasses.replace(DISAGG_CTX_ADMISSION, **changes)


#: The nine integers every rank contributes per schedule, in order.
ROW_FIELDS: Tuple[str, ...] = (
    "n_ctx",  # real (non-dummy) scheduled context requests
    "ctx_tokens",  # their compute tokens this step
    "n_gen",  # real scheduled generation requests
    "saturated",  # 1: pending context left unscheduled, or a request is chunked
    "kv_pressure",  # 1: the scheduler paused requests for KV pages
    "waited_ms",  # how long this rank's hold has lasted
    "since_arrival_ms",  # how long since a request was last admitted to the executor
    "pad_blocked",  # 1: held context only, and the empty batch could not be padded
    "continuation",  # 1: a scheduled request is past its first chunk
)
(
    N_CTX,
    CTX_TOKENS,
    N_GEN,
    SATURATED,
    KV_PRESSURE,
    WAITED_MS,
    SINCE_ARRIVAL_MS,
    PAD_BLOCKED,
    CONTINUATION,
) = range(len(ROW_FIELDS))


def decide(
    rows: Sequence[Sequence[int]], limits: AdmissionLimits, wait_iters: int
) -> Tuple[bool, str]:
    """``(hold, reason)`` for one schedule. Pure: a function of the gathered rows only.

    ``rows[r]`` is rank r's row (``ROW_FIELDS``) and ``wait_iters`` the schedules held so
    far, the same on every rank, so every rank decides the same. Times are the maximum
    over ranks. In order: no context anywhere, KV pressure, or a continuation chunk
    anywhere: no hold. While any rank has generation work, a rank that cannot be padded
    or a hold of ``max_wait_ms_mixed`` releases. Every rank full or saturated releases;
    with ``empty_rank_ms`` set, so do ranks without context once no request was admitted
    for that long. Otherwise the iteration, wall-clock and stall limits release, and
    anything else holds.
    """
    if not any(r[N_CTX] > 0 for r in rows):
        return False, "no_ctx"
    if any(r[KV_PRESSURE] for r in rows):
        return False, "kv_pressure"
    if any(r[CONTINUATION] for r in rows):
        return False, "continuation"
    waited = max(r[WAITED_MS] for r in rows)
    since = max(r[SINCE_ARRIVAL_MS] for r in rows)
    if any(
        r[N_GEN] for r in rows
    ):  # generation runs this step: a hold delays context behind decode
        if any(r[PAD_BLOCKED] for r in rows):
            return False, "pad_blocked"  # an unpaddable empty rank would veto every rank's forward
        if waited >= limits.max_wait_ms_mixed:
            return False, "max_ms_mixed"
    if all(r[CTX_TOKENS] >= limits.min_tokens or r[SATURATED] for r in rows):
        return False, "full"
    if (
        limits.empty_rank_ms is not None
        and since >= limits.empty_rank_ms
        and all(r[CTX_TOKENS] >= limits.min_tokens or r[SATURATED] or r[N_CTX] == 0 for r in rows)
    ):
        return False, "full_skip_empty"
    if wait_iters >= limits.max_wait_iters:
        return False, "max_iters"
    if limits.max_wait_ms > 0 and waited >= limits.max_wait_ms:
        return False, "max_ms"
    if limits.stall_ms > 0 and since >= limits.stall_ms:
        return False, "stall"
    return True, "hold"


@dataclasses.dataclass
class _Hold:
    """One executor's hold state (the KV-estimation executor and the serving executor
    each have their own)."""

    active: Optional[bool] = None  # decided at the executor's first schedule
    idle: bool = False  # the last schedule held every rank with no step to run
    iters: int = 0  # schedules held so far
    t0: float = 0.0  # when the hold started
    t_arrival: float = 0.0  # when a request was last admitted to the executor
    fetched: int = -1  # the executor's admitted-request counter at that time
    holds: int = 0
    held_iters: int = 0
    held_ms: int = 0
    idle_iters: int = 0
    gaps: List[float] = dataclasses.field(default_factory=list)  # arrival gaps in this hold, s
    dummies_dropped: int = 0
    limits: Optional[AdmissionLimits] = (
        None  # this executor's limits (the disaggregated context server's, or None)
    )


def inactive_reason(executor: Any) -> Optional[str]:
    """Why the admission cannot apply to ``executor``, or None. The same on every rank."""
    if not executor.enable_attention_dp:
        return "attention DP is off"
    if executor.dist.pp_size != 1:
        return "pp_size > 1 (only the first pipeline rank schedules)"
    if executor.is_encoder_decoder:
        return "encoder-decoder model"
    if executor.kv_cache_transceiver is not None and disagg_ctx_limits() is None:
        return (
            f"disaggregated serving (a KV cache transceiver is present; a context server opts in with "
            f"{DISAGG_CTX_ENV}=1)"
        )
    return None


class AdpContextAdmission:
    """The DEP8 context admission: ``RuntimeHooks.context_admission`` (``ContextAdmission``).

    ``admit`` runs on every attention-DP rank once per schedule (one all-gather of
    ``ROW_FIELDS`` over the TP group, all eight ranks under DEP8) and returns the context
    requests this rank's step runs; every rank takes the same decision (``decide``).

    * A hold while any rank has generation work keeps only the pad dummies, so every
      rank still runs the step; a rank whose held batch could not be padded releases.
    * A hold while no rank has generation work schedules nothing on any rank: the pad
      dummies are unscheduled (their generation growth reverted), ``idle_hold`` tells the
      executor not to pad the empty batch, so no rank runs a forward, and the schedule
      sleeps ``idle_sleep_ms``.
    * A pad dummy that outlived skipped schedules is torn down when real work reaches
      its rank, so a step never carries real work and a pad dummy on one rank.
    * Under KV cache manager V2 a held first chunk latches ``cached_tokens`` to the
      reused prefix now, as its first forward would, so the KV-cache-aware ADP router
      counts the same load for it as for a request that ran at once.

    Inactive (the context requests pass through, no collective) without attention DP,
    with pipeline parallelism, for encoder-decoder models, under disaggregated serving,
    and during the executor's warm-up. ``clock``, ``sleep`` and ``log`` are injectable
    for tests.
    """

    def __init__(
        self,
        limits: AdmissionLimits = DEP8_ADMISSION,
        *,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
        log: Any = logger,
    ) -> None:
        self.limits = limits
        self._clock = clock
        self._sleep = sleep
        self._log = log
        self._holds: "weakref.WeakKeyDictionary[Any, _Hold]" = weakref.WeakKeyDictionary()

    def hold_state(self, executor: Any) -> _Hold:
        """``executor``'s hold state, created at its first schedule."""
        hold = self._holds.get(executor)
        if hold is None:
            hold = self._holds[executor] = _Hold()
        return hold

    def idle_hold(self, executor: Any) -> bool:
        """Whether the last ``admit`` on ``executor`` held every rank with no step to run."""
        hold = self._holds.get(executor)
        return hold is not None and hold.idle

    def admit(self, executor: Any, context_requests: list, scheduler_output: Any) -> list:
        """The context requests this rank's step runs (``ContextAdmission.admit``)."""
        hold = self.hold_state(executor)
        hold.idle = False
        if hold.active is None:
            why = inactive_reason(executor)
            hold.active = why is None
            if why is None:
                if executor.kv_cache_transceiver is not None:
                    hold.limits = disagg_ctx_limits()
                limits = hold.limits or self.limits
                self._log.info(
                    f"{_dispatch.TAG} dep8 adp_context_admission armed on this executor"
                    + (" (disaggregated context server)" if hold.limits is not None else "")
                    + f": {limits.describe()}"
                )
            else:
                self._log.warning(
                    f"{_dispatch.TAG} dep8 adp_context_admission inactive on this executor: {why}"
                )
        if not hold.active or executor.is_warmup:
            return context_requests
        return self._admit(executor, hold, context_requests, scheduler_output)

    def _admit(
        self, executor: Any, hold: _Hold, context_requests: list, scheduler_output: Any
    ) -> list:
        limits = hold.limits or self.limits
        now = self._clock()
        if executor.num_fetch_requests != hold.fetched:  # the same counter on every rank
            if hold.iters > 0:
                hold.gaps.append(now - hold.t_arrival)
            hold.fetched, hold.t_arrival = executor.num_fetch_requests, now
        real_ctx = [r for r in context_requests if not r.is_attention_dp_dummy]
        ctx_tokens = executor._compute_scheduled_tokens(real_ctx, []) if real_ctx else 0
        n_gen = sum(1 for r in scheduler_output.generation_requests if not r.is_attention_dp_dummy)
        if real_ctx or n_gen:
            context_requests = self._drop_redundant_pad_dummies(
                executor, hold, context_requests, scheduler_output
            )
        pending = sum(
            1
            for r in executor.active_requests
            if r.is_context_init_state
            and not r.is_attention_dp_dummy
            and executor.scheduler.is_request_in_schedulable_state(r)
        )
        saturated = int(
            pending > len(real_ctx)
            or any(r.context_chunk_size < r.context_remaining_length for r in real_ctx)
        )
        kv_pressure = int(
            bool(scheduler_output.paused_requests)
            or bool(getattr(scheduler_output, "recompute_paused_requests", None))
        )
        # Held with context only, the rank's batch is empty, and _pad_empty_attention_dp_batch
        # skips the pad at the active-request cap or without KV room for the dummy: no rank
        # could then run its generation work.
        pad_blocked = int(
            n_gen == 0
            and bool(real_ctx)
            and (
                len(executor.active_requests) >= executor.max_num_active_requests
                or not executor._has_adp_dummy_kv_capacity(None)
            )
        )
        held = hold.iters > 0
        row = [0] * len(ROW_FIELDS)
        row[N_CTX] = len(real_ctx)
        row[CTX_TOKENS] = ctx_tokens
        row[N_GEN] = n_gen
        row[SATURATED] = saturated
        row[KV_PRESSURE] = kv_pressure
        row[WAITED_MS] = int((now - hold.t0) * 1e3) if held else 0
        row[SINCE_ARRIVAL_MS] = int((now - hold.t_arrival) * 1e3)
        row[PAD_BLOCKED] = pad_blocked
        row[CONTINUATION] = int(any(not r.is_first_context_chunk for r in real_ctx))
        rows = executor.dist.tp_allgather_int64(row).tolist()
        hold_now, reason = decide(rows, limits, hold.iters)
        if hold_now:
            if not held:
                hold.t0 = now
            hold.iters += 1
            # The KV-cache-aware ADP router counts a request's load as py_orig_prompt_len -
            # cached_tokens, and cached_tokens is latched once, by the first context forward,
            # to context_current_position. A held request would count its whole reused prefix
            # as load and push later arrivals away from the ranks holding their prefixes.
            # Latch now what the forward will latch: under V2 the cursor already sits at the
            # reused prefix. V1 moves the cursor only in prepare_resources (it is 0 here).
            if executor._is_kv_manager_v2:
                for r in real_ctx:
                    if r.is_first_context_chunk:
                        r.cached_tokens = r.context_current_position
            if not any(r[N_GEN] for r in rows):
                return self._hold_idle(executor, hold, scheduler_output)
            # Generation work exists somewhere: the step runs; pad dummies keep every rank in it.
            return [r for r in context_requests if r.is_attention_dp_dummy]
        if held:
            self._release(executor, hold, rows, reason)
        return context_requests

    def _hold_idle(self, executor: Any, hold: _Hold, scheduler_output: Any) -> list:
        """No rank has generation work: schedule nothing on any rank, and sleep."""
        hold.idle = True
        hold.idle_iters += 1
        # A pad dummy kept by a rank without real work stays active but unscheduled (its
        # generation growth from this schedule reverted), so the rank's batch is empty too.
        pad = [r for r in scheduler_output.generation_requests if r.is_attention_dp_dummy]
        if pad:
            from tensorrt_llm._torch.pyexecutor.scheduler import ScheduledRequests

            scheduler_output.generation_requests[:] = [
                r for r in scheduler_output.generation_requests if not r.is_attention_dp_dummy
            ]
            unscheduled = ScheduledRequests()
            unscheduled.generation_requests = pad
            executor._revert_gen_alloc(unscheduled)
        limits = hold.limits or self.limits
        if limits.idle_sleep_ms > 0:
            self._sleep(limits.idle_sleep_ms * 1e-3)
        return []

    def _release(self, executor: Any, hold: _Hold, rows: list, reason: str) -> None:
        """End the hold; rank 0 logs it."""
        held_ms = max(r[WAITED_MS] for r in rows)
        hold.holds += 1
        hold.held_iters += hold.iters
        hold.held_ms += held_ms
        if executor.dist.rank == 0:
            gaps = sorted(int(g * 1e3) for g in hold.gaps) or [0]
            self._log.info(
                f"{_dispatch.TAG} dep8 adp_context_admission release reason={reason} "
                f"held_iters={hold.iters} held_ms={held_ms} idle_iters={hold.idle_iters} "
                f"max_arrival_gap_ms={gaps[-1]} ctx_reqs={[r[N_CTX] for r in rows]} "
                f"ctx_tokens={[r[CTX_TOKENS] for r in rows]} gen_reqs={[r[N_GEN] for r in rows]} "
                f"holds={hold.holds} pad_dummies_dropped={hold.dummies_dropped} "
                f"arrival_gaps_in_hold={len(hold.gaps)} arrival_gap_ms_p50={gaps[len(gaps) // 2]} "
                f"arrival_gap_ms_p90={gaps[int(len(gaps) * 0.9)]} "
                f"pad_blocked={[r[PAD_BLOCKED] for r in rows]}"
            )
        hold.iters = hold.idle_iters = 0
        hold.gaps = []

    @staticmethod
    def _drop_redundant_pad_dummies(
        executor: Any, hold: _Hold, context_requests: list, scheduler_output: Any
    ) -> list:
        """Tear down the pad dummies of a rank whose scheduled batch has real work.

        The engine adds a pad dummy only to a rank without schedulable work and tears it
        down after the next forward. Held (skipped) schedules let a dummy outlive the
        arrival of real work, and it would then ride in the release step as one extra
        token, a batch the engine never builds. Rank-local, no collective; the teardown is
        the engine's own for a dummy that did not run (``_finalize_adp_dummy_allocation``).
        """
        pending = getattr(executor, "_pending_adp_dummy_request", None)
        dummies = [
            r for r in executor.active_requests if r.is_attention_dp_dummy and r is not pending
        ]
        if not dummies:
            return context_requests
        from tensorrt_llm._torch.pyexecutor.llm_request import LlmRequestState
        from tensorrt_llm._torch.pyexecutor.resource_manager import ResourceManagerType

        for dummy in dummies:
            dummy.state = LlmRequestState.GENERATION_COMPLETE
            if getattr(dummy, "py_seq_slot", None) is not None:
                executor._terminate_request(dummy)
            else:
                spec = executor.resource_manager.get_resource_manager(
                    ResourceManagerType.SPEC_RESOURCE_MANAGER
                )
                if spec is not None:
                    spec.free_resources(dummy)
                executor.kv_cache_manager.free_resources(dummy)
            executor.active_requests.remove(dummy)
        gone = {id(d) for d in dummies}
        scheduler_output.generation_requests[:] = [
            r for r in scheduler_output.generation_requests if id(r) not in gone
        ]
        hold.dummies_dropped += len(dummies)
        return [r for r in context_requests if id(r) not in gone]


def _context_admission_hooks(shell: Any, plan: "_dispatch.Plan") -> Dict[str, Any]:
    """``adp_context_admission``: the DEP8 admission as ``RuntimeHooks.context_admission``."""
    return {"context_admission": AdpContextAdmission(DEP8_ADMISSION)}


def _kv_slot_colocate_hooks(shell: Any, plan: "_dispatch.Plan") -> Dict[str, Any]:
    """``kv_slot_colocate``: the co-located K/V slot order as ``RuntimeHooks.kv_cache_manager_class``."""
    from .kernels.kv_slot_colocate import KvSlotColocate

    return {"kv_cache_manager_class": KvSlotColocate()}


# --------------------------------------------------------------------------
# The executor-hook installers
# --------------------------------------------------------------------------

#: ``(fast path, build(shell, plan) -> {RuntimeHooks field: value})`` for every fast path the
#: ``executor`` hook installs, in the order their fields are merged.
EXECUTOR_INSTALLERS: Tuple[Tuple[str, Callable[[Any, "_dispatch.Plan"], Dict[str, Any]]], ...] = (
    ("adp_context_admission", _context_admission_hooks),
    ("kv_slot_colocate", _kv_slot_colocate_hooks),
)


def executor_paths(plan: "_dispatch.Plan"):
    """The plan's fast paths that the executor hooks install."""
    return _dispatch.hook_paths(plan.paths, "executor")


def make_runtime_hooks(shell: Any, plan: "_dispatch.Plan") -> Optional[Any]:
    """The ``RuntimeHooks`` of the plan's executor fast paths, or None when it has none.

    With an opt-in KV-cache-manager mixin enabled (``MUSESPARK_OPEN_DEP8_PREFIX_TRACE=1``, a diagnostic;
    ``MUSESPARK_OPEN_DEP8_CTX_ASYNC_ONBOARD=1``, the side-stream context resume;
    ``MUSESPARK_OPEN_DEP8_CTX_REFUSAL_BACKOFF=1``, no re-claim of a page-refused first chunk until a release) and no
    fast path setting ``kv_cache_manager_class``, their class hook is added (kernels/kv_slot_colocate/optin.py); off,
    nothing here changes.

    Raises:
        ValueError: if the plan carries an executor fast path without an installer, or
            two installers set the same ``RuntimeHooks`` field.
    """
    from .kernels.kv_slot_colocate import optin as _optin

    optin = _optin.any_enabled()
    if not executor_paths(plan) and not optin:
        return None
    missing = _dispatch.uninstallable(plan.paths, "executor", EXECUTOR_INSTALLERS)
    if missing:
        raise ValueError(f"{_dispatch.TAG} dep8: no executor installer for {missing}")
    from tensorrt_llm._torch.pyexecutor.runtime_hooks import RuntimeHooks

    fields: Dict[str, Any] = {}
    for name, build in EXECUTOR_INSTALLERS:
        if not plan.enabled(name):
            continue
        for field, value in build(shell, plan).items():
            if field in fields:
                raise ValueError(f"{_dispatch.TAG} dep8: {name} sets RuntimeHooks.{field} twice")
            fields[field] = value
    if optin and "kv_cache_manager_class" not in fields:
        if "kv_cache_manager_class" in {f.name for f in dataclasses.fields(RuntimeHooks)}:
            fields["kv_cache_manager_class"] = _optin.OptInClass()
        else:
            logger.warning(
                f"{_dispatch.TAG} dep8 opt-in manager mixins: RuntimeHooks has no "
                f"kv_cache_manager_class; none"
            )
    if optin and not fields:
        return None
    return RuntimeHooks(**fields)
