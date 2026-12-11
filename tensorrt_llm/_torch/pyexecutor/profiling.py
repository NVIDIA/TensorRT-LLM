# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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
"""Runtime profiling for the PyTorch executors.

The ``ProfileController`` owns the profile-state machine that backs the
``trtllm-serve`` ``/start_profile`` / ``/stop_profile`` HTTP endpoints
(and the equivalent programmatic ``LLM.start_profile`` /
``LLM.stop_profile`` calls) as well as the ``TLLM_PROFILE_START_STOP`` /
``TLLM_TORCH_PROFILE_TRACE`` environment variables:

* ``start_profile`` / ``stop_profile`` — caller-thread entry points
  that schedule a profile window via the executor's request queue.
  These run on the FastAPI thread-pool worker (or a user thread for
  the in-process / RPC paths).
* ``apply_start_config`` / ``apply_stop_config`` — replay the
  broadcasted config on every rank so all ranks fire the same start
  and stop iterations.
* ``iterations`` — context manager inside which the executor loop
  calls ``end_iteration`` / ``begin_iteration`` once per iteration to
  drive the ``torch.profiler`` / ``cudaProfilerStart`` / ``Stop``
  calls. Runs on the executor thread because torch.profiler / Kineto
  require the start and stop calls to happen on the same thread.
* ``cleanup`` — best-effort tear-down on executor shutdown.

``PyExecutorProfileManager`` adds ``PyExecutor``'s per-iteration
timing and iteration log around the controller's windows.
"""

import functools
import hashlib
import os
import tempfile
import threading
import time
import uuid
import weakref
from contextlib import AbstractContextManager, contextmanager, nullcontext
from typing import TYPE_CHECKING, Callable, Dict, Iterator, List, Mapping, Optional

import torch

from tensorrt_llm._utils import current_cuda_stream, wait_event
from tensorrt_llm.logger import logger
from tensorrt_llm.metrics.logging import LoggerExposure, format_kv_pool_fields
from tensorrt_llm.metrics.perf import PerfMetricsRecord
from tensorrt_llm.tools.layer_wise_benchmarks.calibrator import Calibrator, get_calibrator
from tensorrt_llm.tools.profiler.host_profile_tools.host_profiler import get_global_profiler

from .host_stall import arm_executor_thread
from .perf_metrics_manager import GpuTimestamp, timing_event
from .runtime_hooks import runtime_hooks_of

if TYPE_CHECKING:
    from .py_executor import PyExecutor

# Environment-variable names used by both the env-var-driven legacy
# path and the runtime HTTP-endpoint path. They are duplicated as
# module-level constants here so callers that only need the manager
# do not have to import from ``py_executor.py``.
PROFILE_START_STOP_ENV_VAR_NAME = "TLLM_PROFILE_START_STOP"
PROFILE_TRACE_ENV_VAR_NAME = "TLLM_TORCH_PROFILE_TRACE"
PROFILE_LOG_RANKS_ENV_VAR_NAME = "TLLM_PROFILE_LOG_RANKS"
KV_POOL_LOG_ENV_VAR_NAME = "TLLM_KV_POOL_LOG"


def load_kv_pool_log_enabled(env_var: str = KV_POOL_LOG_ENV_VAR_NAME) -> bool:
    """Parse the per-pool KV cache log switch, ignoring case and surrounding spaces.

    ``1``, ``true``, ``on`` and ``yes`` enable it; unset, empty, ``0``, ``false``, ``off`` and
    ``no`` do not. Any other value leaves it disabled with a warning.
    """
    raw = os.environ.get(env_var, "").strip().lower()
    if raw in ("1", "true", "on", "yes"):
        return True
    if raw not in ("", "0", "false", "off", "no"):
        logger.warning(
            f"Ignoring unrecognized {env_var}={raw!r}; per-pool KV cache logging stays "
            "disabled. Use 1/true/on/yes to enable it."
        )
    return False


# The iteration log refreshes kv_cache_util (a full KV cache stats build) once
# per this many iterations and reuses the last value in between.
ITER_LOG_KV_UTIL_REFRESH_ITERS = 16


def _profile_trace_path(path: str, start_iter: int, stop_iter: int, multiple_ranges: bool) -> str:
    """Add iteration boundaries within the filesystem's basename byte limit."""
    if not multiple_ranges:
        return path
    base, extension = os.path.splitext(path)
    directory, stem = os.path.split(base)
    suffix = f"-iterations-{start_iter}-{stop_iter}"
    try:
        name_max = os.pathconf(directory or ".", "PC_NAME_MAX")
    except (AttributeError, OSError, ValueError):
        name_max = 255
    if name_max <= 0:
        name_max = 255
    # Kineto writes an adjacent ".tmp" file; gzip export uses a separate temporary file.
    if extension != ".gz":
        name_max -= len(b".tmp")
    if len(os.fsencode(stem + suffix + extension)) > name_max:
        # Hash the complete rank-specific stem before shortening its visible prefix.
        digest = hashlib.sha256(os.fsencode(stem)).hexdigest()[:16]
        suffix = f"-{digest}{suffix}"
        stem_budget = name_max - len(os.fsencode(suffix + extension))
        if stem_budget < 0:
            raise ValueError("Trace filename extension and iteration boundaries exceed NAME_MAX")
        prefix = stem[:stem_budget]
        while len(os.fsencode(prefix)) > stem_budget:
            prefix = prefix[:-1]
        base = base[: -len(stem)] + prefix
    return f"{base}{suffix}{extension}"


@functools.cache
def load_iteration_indexes(env_var: str):
    """Parse an iteration-range environment variable.

    Format: ``"start1-stop1,start2-stop2,..."`` for ranges or
    ``"iter1,iter2,..."`` for single iterations.

    Returns:
        Two ``frozenset[int]`` -- (start_iters, stop_iters).
    """
    spans = os.environ.get(env_var, None)
    starts, stops = [], []

    if spans:
        spans = spans.split(",")

        for span in spans:
            try:
                if "-" in span:
                    start, stop = span.strip().split("-")
                    starts.append(int(start))
                    stops.append(int(stop))
                else:
                    it = int(span.strip())
                    starts.append(it)
                    stops.append(it)
            except ValueError as e:
                raise ValueError(
                    f"Cannot parse span in environment variable `{env_var}`: {e}"
                ) from None

    return frozenset(starts), frozenset(stops)


class ProfileController:
    """Profile windows scheduled by executor iteration, from the environment or at runtime.

    One controller serves one executor. Callers on any thread schedule a
    window with ``start_profile`` / ``stop_profile``; rank 0 broadcasts it
    through the executor's request queue, and every rank applies it with
    ``apply_start_config`` / ``apply_stop_config`` when the broadcast item
    arrives, so all ranks open and close the window on the same iteration.
    The executor thread drives the windows inside ``iterations()``.

    Args:
        rank: This rank; rank 0 broadcasts, and trace files are named after it.
        current_iteration: The executor's iteration counter, which advances
            once per loop iteration.
        is_warmup: Whether the executor is warming up; no window opens or
            closes during warmup.
        broadcast_start: Enqueue a profile-start item carrying a config.
        broadcast_stop: Enqueue a profile-stop item.
    """

    def __init__(
        self,
        *,
        rank: int,
        current_iteration: Callable[[], int],
        is_warmup: Callable[[], bool],
        broadcast_start: Callable[[dict], None],
        broadcast_stop: Callable[[], None],
        pause_hang_detector: Callable[[], AbstractContextManager] = nullcontext,
    ) -> None:
        self.rank = rank
        self._current_iteration = current_iteration
        self._is_warmup = is_warmup
        self._broadcast_start = broadcast_start
        self._broadcast_stop = broadcast_stop
        self._pause_hang_detector = pause_hang_detector

        # Runtime-configurable profiling state. Populated by start_profile()
        # when triggered via HTTP endpoints (e.g. trtllm-serve /start_profile)
        # or API calls. These settings belong to the scheduled runtime start.
        self._runtime_profile_trace_path: Optional[str] = None
        self._runtime_profile_activities: Optional[List[str]] = None
        self._runtime_profile_cuda_only: bool = False
        # ``_profile_state_lock`` guards every read and write of
        # ``_profile_enabled`` AND of the pending markers /
        # ``_runtime_profile_*`` window fields above. Both the
        # re-entrancy guard in ``start_profile()`` and the
        # cancel-vs-schedule decision in ``apply_stop_config()`` depend
        # on that combined state, and they race against the executor
        # thread flipping the same fields inside ``iterations()``.
        self._profile_state_lock = threading.Lock()
        self._profile_enabled: bool = False

        self.reset_iterations()

        # Window state owned by the executor thread inside ``iterations()``.
        self._window_open = False
        self._step = -1
        self._calibrator: Calibrator  # Assigned on entry to iterations().
        self._torch_profiler = None
        self._active_torch_trace_path: Optional[str] = None
        self._active_enable_torch_trace = False
        self._env_torch_trace_path: Optional[str] = None
        self._env_enable_torch_trace = False
        self._active_profile_start_iter = 0
        self._active_env_trace = False
        self._env_multiple_ranges = False

    @property
    def enabled(self) -> bool:
        """Whether a profile window is open; read without the lock, so it may lag one iteration."""
        return self._profile_enabled

    def has_active_or_scheduled_window(self) -> bool:
        """Return whether a current or pending profile window prevents resident capture."""
        with self._profile_state_lock:
            iteration = self._current_iteration()
            return (
                self._profile_enabled
                or self._runtime_profile_pending_start_iter is not None
                or any(index >= iteration for index in self.profile_start_iters)
            )

    def reset_iterations(self) -> None:
        """Schedule only the environment's windows, dropping runtime-scheduled iterations."""
        with self._profile_state_lock:
            self._env_start_iters, self._env_stop_iters = load_iteration_indexes(
                PROFILE_START_STOP_ENV_VAR_NAME
            )
            self.profile_start_iters = set(self._env_start_iters)
            self.profile_stop_iters = set(self._env_stop_iters)
            self._warmup_start_iter: int | None = None
            self._runtime_profile_pending_start_iter: int | None = None
            self._runtime_profile_pending_stop_iter: int | None = None
            self._last_runtime_request: str | int | None = None

    @staticmethod
    def _activities_from_names(
        names: Optional[List[str]],
    ) -> List["torch.profiler.ProfilerActivity"]:
        if not names:
            return [
                torch.profiler.ProfilerActivity.CPU,
                torch.profiler.ProfilerActivity.CUDA,
                torch.profiler.ProfilerActivity.XPU,
            ]
        mapping = {
            "CPU": torch.profiler.ProfilerActivity.CPU,
            "GPU": torch.profiler.ProfilerActivity.CUDA,
            "CUDA": torch.profiler.ProfilerActivity.CUDA,
            "XPU": torch.profiler.ProfilerActivity.XPU,
        }
        resolved: List[torch.profiler.ProfilerActivity] = []
        for name in names:
            key = name.upper()
            if key == "CUDA_PROFILER":
                # CUDA_PROFILER controls cudaProfilerStart/Stop only;
                # it is not a torch.profiler activity.
                continue
            if key in mapping and mapping[key] not in resolved:
                resolved.append(mapping[key])
        return resolved

    # ---- HTTP-callable entry points --------------------------------

    def start_profile(
        self,
        output_dir: Optional[str] = None,
        num_steps: Optional[int] = None,
        start_step: int = 0,
        activities: Optional[List[str]] = None,
    ) -> None:
        """Schedule a runtime profile window on every rank.

        Mirrors the env-var driven ``TLLM_PROFILE_START_STOP`` /
        ``TLLM_TORCH_PROFILE_TRACE`` path but is callable at runtime
        (e.g. from the ``trtllm-serve /start_profile`` HTTP handler).

        Runs on the caller thread (FastAPI worker thread / user
        thread). Atomically claims
        ``_runtime_profile_pending_start_iter`` under
        ``_profile_state_lock`` so a concurrent second call is
        rejected immediately, then broadcasts the config on rank 0 via
        the executor's request queue so every rank sees the same start.
        """
        # Reject overlapping profile windows. Check locally on the
        # caller thread so the HTTP handler gets a clean error instead
        # of the executor thread crashing on ``assert not enabled``
        # inside ``profile_step``.
        #
        # The check and the claim of the pending marker must happen in
        # one critical section. Two ``POST /start_profile`` requests
        # are dispatched through ``asyncio.to_thread`` onto different
        # worker threads, and the in-process / Ray paths call
        # ``PyExecutor.start_profile`` directly without the
        # single-owner-thread serialization that
        # ``GenerationExecutorProxy`` applies. A non-atomic
        # check-then-set would let both callers pass the guard and
        # broadcast a profile start, and the second
        # ``apply_start_config`` would overwrite the trace path and
        # activities of the first window.
        with self._profile_state_lock:
            already_active = self._profile_enabled
            pending_start = self._runtime_profile_pending_start_iter
            claimed = not already_active and pending_start is None
            if claimed:
                # Claim the window before releasing the lock. The
                # sentinel (-1) cannot match an executor iteration;
                # the real ``profile_start_iters`` / trace_path state
                # is only populated once the broadcast reaches
                # ``_handle_special_queue_items``. Every failure path
                # below rolls the claim back under the same lock.
                self._runtime_profile_pending_start_iter = -1

        if not claimed:
            # Use ``RequestError`` (a ``RuntimeError`` subclass) so the
            # ``GenerationExecutor`` error monitor treats this as a
            # per-call rejection rather than a fatal engine error.
            from tensorrt_llm.executor.utils import RequestError

            raise RequestError(
                "Profiling is already in progress (or a pending start has "
                "been scheduled); call stop_profile first before starting "
                "a new window. (state: _profile_enabled="
                f"{already_active}, _runtime_profile_pending_start_iter="
                f"{pending_start}, "
                f"profile_start_iters="
                f"{sorted(self.profile_start_iters)[:5]}, "
                f"profile_stop_iters="
                f"{sorted(self.profile_stop_iters)[:5]})"
            )

        started = False
        try:
            self._prepare_and_broadcast_start(output_dir, num_steps, start_step, activities)
            started = True
        finally:
            if not started:
                # Validation error, ``output_dir`` creation failure or
                # a failed broadcast: release the claim so a
                # subsequent ``start_profile()`` is not rejected as
                # "already pending", and so non-zero ranks (which
                # never received the broadcast) do not drift out of
                # sync with rank 0.
                self._release_pending_start()

    def _release_pending_start(self) -> None:
        """Roll back the pending-start claim taken by ``start_profile``.

        Mutates the shared markers under ``_profile_state_lock`` so the
        rollback is atomic with respect to a concurrent
        ``start_profile()`` / ``stop_profile()`` on another thread.
        """
        with self._profile_state_lock:
            self._runtime_profile_pending_start_iter = None
            self._runtime_profile_activities = None

    def _prepare_and_broadcast_start(
        self,
        output_dir: Optional[str],
        num_steps: Optional[int],
        start_step: int,
        activities: Optional[List[str]],
    ) -> None:
        """Validate and broadcast a profile window already claimed.

        Split out of ``start_profile`` so every failure path between
        the pending-start claim and the successful broadcast rolls the
        claim back through a single ``finally``. Must only be called
        once ``_runtime_profile_pending_start_iter`` has been claimed.
        """

        # Reject ``num_steps <= 0``. The HTTP layer already rejects
        # this via the ``StartProfileRequest`` Pydantic schema, but
        # programmatic callers (``LLM.start_profile``, env-var-driven
        # paths, unit tests) bypass that schema. With
        # ``num_steps == 0``, ``stop_iter`` would equal ``start_iter``
        # in ``apply_start_config`` below, ``profile_step`` would
        # discard the stop marker as stale, and the profile window
        # would run forever until an explicit ``stop_profile()``.
        if num_steps is not None and num_steps <= 0:
            raise ValueError(
                f"start_profile: num_steps must be >= 1 if provided "
                f"(got num_steps={num_steps!r}). Pass num_steps=None to "
                "run until an explicit stop_profile() call."
            )

        if activities is None:
            activities = ["CPU", "GPU"]

        if output_dir is None:
            output_dir = os.environ.get("TLLM_TORCH_PROFILER_DIR")

        # Fail fast if the directory cannot be created. Returning
        # success here would schedule a profile window that later
        # blows up in ``export_chrome_trace()`` on the executor
        # thread, after the HTTP caller has already been told the
        # request was accepted. ``RequestError`` (a ``RuntimeError``
        # subclass) routes through the same per-call rejection
        # plumbing as the "already in progress" guard above, so the
        # HTTP handler can map it to a 5xx with a meaningful body.
        try:
            if output_dir is None:
                with tempfile.TemporaryDirectory(prefix="trtllm-profile-"):
                    pass
            else:
                os.makedirs(output_dir, exist_ok=True)
        except OSError as e:
            from tensorrt_llm.executor.utils import RequestError

            target = output_dir if output_dir is not None else "the system temporary directory"
            raise RequestError(f"Failed to create profile output directory at {target}: {e}") from e

        # Include a unique profile id (monotonic timestamp + short
        # uuid fragment) so successive start/stop cycles under the
        # same output_dir don't silently overwrite each other's
        # traces.
        profile_id = f"{int(time.time())}-{uuid.uuid4().hex[:8]}"

        # Build the per-request config that every rank consumes. We
        # do NOT pre-compute start_iter here: each rank must derive
        # it from its own ``iter_counter`` at the moment the
        # broadcast is processed (inside
        # ``_handle_special_queue_items``), so that rank 0 doesn't
        # get a head start by pre-applying with its caller-thread
        # ``iter_counter`` while rank 1's executor loop has already
        # advanced past the start point. All ranks are in sync on
        # iter_counter at the broadcast point, so they all compute
        # the same start_iter/stop_iter.
        profile_config = {
            "output_dir": output_dir,
            "profile_id": profile_id,
            "activities": list(activities),
            "start_step": int(max(0, start_step)),
            "num_steps": num_steps,
        }

        # Broadcast to every rank via the request queue so non-zero
        # ranks update their own ``profile_start_iters`` in
        # lockstep. This is also what wakes the idle executor loop
        # (the PROFILE_START_REQUEST_ID item gets broadcasted via
        # ``RequestBroadcaster`` inside
        # ``_fetch_and_enqueue_requests``, then dropped inside
        # ``_handle_special_queue_items`` — no forward pass runs for
        # this iteration, so the chrome trace captures only real
        # user workload).
        if self.rank == 0:
            try:
                self._broadcast_start(profile_config)
            except (RuntimeError, OSError, ValueError, AttributeError) as e:
                # ``start_profile``'s ``finally`` rolls the pending
                # markers back, so a subsequent ``start_profile()`` is
                # not rejected as "already pending" and non-zero ranks
                # (which never received the broadcast) don't drift out
                # of sync with rank 0. Surface the failure to the HTTP
                # layer rather than silently logging and continuing.
                raise RuntimeError(
                    f"start_profile: failed to enqueue profile-start broadcast item: {e}"
                ) from e

    def stop_profile(self) -> None:
        """Schedule the in-progress runtime profile to stop.

        The actual ``torch.profiler.stop()`` +
        ``export_chrome_trace()`` call happens inside
        ``profile_step`` on the executor thread, so torch.profiler /
        Kineto's "stop must run on the same thread that called
        start" invariant is respected.

        Two extra cases are handled so no profile window is leaked:

        * If ``start_profile()`` was called but the engine has not
          yet reached the scheduled ``start_iter`` (e.g. the caller
          stopped before sending any requests), cancel the pending
          start so profiling does not begin later.
        * Otherwise schedule a stop iteration. When called via an
          HTTP handler the server layer is responsible for tickling
          the executor loop so the stop iteration actually runs even
          when the engine would otherwise be idle (see
          ``OpenAIServer.stop_profile``).
        """
        # Apply locally so diagnostic state (profile_stop_iters,
        # pending_stop_iter) is visible on the caller thread
        # immediately. ``apply_stop_config`` decides atomically
        # whether it cancelled a start that had not fired yet or
        # scheduled a stop for an active window.
        cancelled_pending_start = self.apply_stop_config()

        # Broadcast to every rank so non-zero ranks add the same
        # stop_iter to their own profile_stop_iters (or, in the
        # cancel case, clear their own pending starts — otherwise a
        # ``start_profile``-then-``stop_profile`` cycle on an idle
        # multi-rank deployment would leave stale pending starts on
        # the subordinates). Also wakes the idle executor loop on
        # rank 0; the broadcast then propagates the wake to all ranks
        # inside ``_fetch_and_enqueue_requests``.
        if self.rank == 0:
            try:
                self._broadcast_stop()
            except (RuntimeError, OSError, ValueError, AttributeError) as e:
                # Subordinate ranks won't see the stop. Bail out
                # with a real error rather than silently waiting on
                # a stop that will never fire.
                raise RuntimeError(
                    f"stop_profile: failed to enqueue profile-stop broadcast item: {e}"
                ) from e

        if cancelled_pending_start:
            # Nothing was ever started on this rank, so there is no
            # trace to flush and nothing to wait for.
            return

        # Wait (with timeout) for the stop to actually fire so that
        # by the time stop_profile() returns the chrome trace has
        # been exported to disk. Without this wait, callers that hit
        # the HTTP /stop_profile endpoint and then immediately try
        # to read the trace file would see an empty directory.
        deadline = time.monotonic() + 30.0
        while time.monotonic() < deadline:
            with self._profile_state_lock:
                if not self._profile_enabled:
                    return
            time.sleep(0.005)
        logger.warning(
            "stop_profile: executor loop did not fire the scheduled stop "
            "within 30s; the trace may not be fully flushed yet."
        )

    # ---- broadcast handlers (called on every rank) -----------------

    def apply_start_config(self, config: Dict) -> None:
        """Apply a broadcasted profile-start config to this rank.

        Each rank schedules the request against its local iteration counter.
        Repeated delivery of the same request keeps its original schedule.
        """
        activities = list(config.get("activities") or ["CPU", "GPU"])
        cuda_only = len(activities) == 1 and activities[0].upper() == "CUDA_PROFILER"
        # Prefer the legacy absolute ``start_iter`` form (older unit
        # tests and env-var driven paths set this directly). For the
        # broadcast path the caller sends ``start_step`` instead so
        # every rank computes its own ``start_iter`` from its
        # current ``iter_counter`` — this avoids a race where rank
        # 0's local apply sets a past start_iter that rank 1 never
        # reaches in time to fire.
        if "start_iter" in config:
            start_iter = int(config["start_iter"])
        else:
            start_step = int(config.get("start_step", 0))
            current_iter = self._current_iteration()
            start_iter = current_iter + 1 + start_step
        num_steps = config.get("num_steps")
        stop_iter = config.get("stop_iter")
        if stop_iter is not None:
            stop_iter = int(stop_iter)
        elif num_steps is not None:
            stop_iter = start_iter + int(num_steps)

        # Publish the whole window under ``_profile_state_lock`` so a
        # concurrent ``start_profile()`` / ``stop_profile()`` on a
        # caller thread never observes a half-applied window (this
        # method runs on the executor thread for the broadcast path).
        with self._profile_state_lock:
            # A runtime request can share an environment start. Broadcasts
            # carry a stable ID; legacy configs only identify the iteration.
            profile_id = config.get("profile_id")
            request_key = profile_id or start_iter
            if request_key == self._last_runtime_request:
                return
            output_dir = config.get("output_dir") or tempfile.mkdtemp(prefix="trtllm-profile-")
            profile_id = profile_id or f"{int(time.time())}-{uuid.uuid4().hex[:8]}"
            trace_path = os.path.join(
                output_dir, f"trtllm-trace-{profile_id}-rank-{self.rank}.json"
            )
            self._last_runtime_request = request_key
            self._runtime_profile_trace_path = trace_path
            self._runtime_profile_activities = activities
            self._runtime_profile_cuda_only = cuda_only
            self.profile_start_iters.add(start_iter)
            self._runtime_profile_pending_start_iter = start_iter
            # Only a stop added by this request can be removed if it never starts.
            self._runtime_profile_pending_stop_iter = None
            if stop_iter is not None and stop_iter not in self.profile_stop_iters:
                self.profile_stop_iters.add(stop_iter)
                self._runtime_profile_pending_stop_iter = stop_iter

        logger.info(
            f"_apply_profile_start_config[rank={self.rank}]: "
            f"start_iter={start_iter}, stop_iter={stop_iter}, "
            f"activities={activities}, trace_path={trace_path}"
        )

    def _discard_pending_window_locked(self, pending_start: int) -> None:
        """Drop a runtime window while preserving boundaries shared with the environment."""
        pending_stop = self._runtime_profile_pending_stop_iter
        if pending_start not in self._env_start_iters:
            self.profile_start_iters.discard(pending_start)
        if pending_stop is not None and pending_stop not in self._env_stop_iters:
            self.profile_stop_iters.discard(pending_stop)
        self._runtime_profile_pending_start_iter = None
        self._runtime_profile_pending_stop_iter = None

    def apply_stop_config(self) -> bool:
        """Apply a broadcasted profile-stop to this rank.

        Handles both the cancel-pending-start case and the
        schedule-a-stop case so the broadcast from rank 0 replays
        correctly on every rank. The whole decision runs under
        ``_profile_state_lock`` so a concurrent ``start_profile()`` on
        another thread cannot claim a pending start between the check
        and the marker updates.

        Returns:
            ``True`` when a pending start was cancelled before it
            fired (nothing was profiled, so there is no trace to
            flush), ``False`` when a stop iteration was scheduled for
            an active window.
        """
        # Fire condition inside profile_step(): stop iter matches
        # ``self.iter_counter`` at the top of the NEXT executor loop
        # iteration. ``iter_counter`` is incremented at the END of
        # the current body, so setting ``stop_iter = iter_counter +
        # 1`` fires the stop on the very next profile_step call
        # whether this function runs mid-body (pre-increment) or
        # between iterations (post-increment). One cancel-wake (or
        # the profile-stop broadcast item acting as a wake) is
        # enough to flush.
        current_iter = self._current_iteration()
        stop_iter = current_iter + 1

        with self._profile_state_lock:
            currently_enabled = self._profile_enabled
            pending_start = self._runtime_profile_pending_start_iter
            cancelled_pending_start = not currently_enabled and pending_start is not None
            if cancelled_pending_start:
                self._discard_pending_window_locked(pending_start)
            else:
                self.profile_stop_iters.add(stop_iter)
                if pending_start is None:
                    self._runtime_profile_pending_stop_iter = stop_iter
                elif self._runtime_profile_pending_stop_iter == stop_iter:
                    # An explicit stop of the active window now owns this boundary.
                    self._runtime_profile_pending_stop_iter = None

        if cancelled_pending_start:
            logger.info(
                f"_apply_profile_stop_config[rank={self.rank}]: "
                f"cancelled pending start at iteration {pending_start} "
                "before it fired"
            )
        else:
            logger.info(
                f"_apply_profile_stop_config[rank={self.rank}]: "
                f"scheduled stop at iteration {stop_iter}"
            )
        return cancelled_pending_start

    # ---- per-iteration driver (executor thread) --------------------

    @contextmanager
    def iterations(self) -> Iterator[None]:
        """Drive profile windows from the executor thread.

        Inside the context the executor loop calls ``end_iteration`` and
        then ``begin_iteration`` at the top of every iteration.
        ``torch.profiler.start`` / ``stop`` MUST happen on the same
        thread, so all of the per-iteration ``torch.profiler``
        activations live here rather than on the HTTP-caller path. A
        window still open when the context exits is stopped and its
        trace exported.
        """
        env_torch_trace_path = os.environ.get(PROFILE_TRACE_ENV_VAR_NAME, None)
        if env_torch_trace_path is not None:
            # Append the rank so each rank writes to its own file.
            # Without this, TP/PP/DP > 1 runs have every rank calling
            # ``torch_profiler.export_chrome_trace()`` on the same
            # path concurrently, producing interleaved output that
            # fails to parse in Chrome tracing / Perfetto.
            trace_base, trace_ext = os.path.splitext(env_torch_trace_path)
            env_torch_trace_path = f"{trace_base}-rank-{self.rank}{trace_ext}"
        profile_start_stop = os.environ.get(PROFILE_START_STOP_ENV_VAR_NAME, None)
        self._env_multiple_ranges = len(self._env_start_iters) > 1
        self._env_torch_trace_path = env_torch_trace_path
        self._env_enable_torch_trace = bool(env_torch_trace_path and profile_start_stop)
        if env_torch_trace_path and profile_start_stop is None:
            logger.warning(
                f"{PROFILE_START_STOP_ENV_VAR_NAME} environment variable "
                "needs to be set to enable the torch trace. Example to "
                f"profile iteration 10-20: export "
                f"{PROFILE_START_STOP_ENV_VAR_NAME}=10-20"
            )

        # ``torch_profiler`` is created lazily on the first start
        # iteration so it can pick up runtime-configured trace paths
        # / activity lists set via ``start_profile()``. The following
        # fields track the active configuration for the current
        # profiling window.
        self._torch_profiler = None
        self._active_torch_trace_path = None
        self._active_enable_torch_trace = False
        self._window_open = False
        self._step = -1
        self._calibrator = get_calibrator()
        # Make sure ``_profile_enabled`` starts cleared for a fresh
        # executor run (in case the instance is re-entered).
        with self._profile_state_lock:
            self._profile_enabled = False

        try:
            yield
        finally:
            if self._window_open:
                # Stop on early exit / exception
                self._stop_window()
                with self._profile_state_lock:
                    self._profile_enabled = False

    def end_iteration(self) -> None:
        """Close the open window if the current iteration is its stop iteration."""
        self._calibrator.post_step(self._step)
        iteration = self._current_iteration()
        # A warmup iteration can be revisited. Once it has passed, its runtime
        # stop must not close another window, even if that stop is due now.
        missed_start = self._warmup_start_iter
        if missed_start is not None and missed_start < iteration:
            with self._profile_state_lock:
                if self._runtime_profile_pending_start_iter == missed_start:
                    self._discard_pending_window_locked(missed_start)
            self._warmup_start_iter = None
        if iteration in self.profile_stop_iters and not self._is_warmup():
            if not self._window_open:
                # Happens when stop_profile() was called before
                # the scheduled start_iter was reached (e.g.
                # the user calls /start_profile then
                # /stop_profile quickly while the engine is
                # still warming up).  Silently drop the stale
                # stop marker so we do not crash the event
                # loop.
                logger.warning(
                    f"profile stop scheduled at iter "
                    f"{iteration} but no active "
                    "profiling window - skipping"
                )
                self.profile_stop_iters.discard(iteration)
            else:
                self._stop_window()
                self._window_open = False
                # Reset lazy state so a subsequent start/stop
                # window can pick up a fresh runtime
                # configuration.
                self._torch_profiler = None
                self._active_torch_trace_path = None
                with self._profile_state_lock:
                    self._profile_enabled = False
                    # Clear the pending-stop marker so
                    # ``start_profile()``'s guard no longer sees a
                    # stale window. Same critical section as
                    # ``_profile_enabled`` so a caller thread
                    # cannot observe "not enabled but still
                    # pending" and reject a legitimate restart.
                    if self._runtime_profile_pending_stop_iter == iteration:
                        self._runtime_profile_pending_stop_iter = None
            self._active_enable_torch_trace = False

    def _should_open_window(self, iteration: int) -> bool:
        """Remember scheduled starts skipped during warmup until the counter advances."""
        if self._is_warmup():
            self._warmup_start_iter = iteration
            return False
        return True

    def begin_iteration(self) -> None:
        """Open a window if the current iteration is a start iteration, then start the step."""
        self._step += 1
        iteration = self._current_iteration()
        if iteration in self.profile_start_iters and self._should_open_window(iteration):
            assert not self._window_open, "Inconsistent CUDA profiling state"
            self._active_profile_start_iter = iteration
            with self._profile_state_lock:
                self._active_env_trace = self._runtime_profile_pending_start_iter != iteration
                runtime_trace_path = self._runtime_profile_trace_path
                runtime_cuda_only = self._runtime_profile_cuda_only
                runtime_activities = self._runtime_profile_activities
            if not self._active_env_trace:
                self._active_torch_trace_path = runtime_trace_path
                # CUDA_PROFILER only: skip torch.profiler so we
                # do not pay its overhead and so nsys traces
                # stay clean.
                self._active_enable_torch_trace = not runtime_cuda_only
                torch_activities = self._activities_from_names(runtime_activities)
                if self._active_enable_torch_trace and not torch_activities:
                    # Runtime requested only CUDA_PROFILER even
                    # though cuda_only was False; treat as
                    # cuda-only.
                    self._active_enable_torch_trace = False
            else:
                self._active_torch_trace_path = self._env_torch_trace_path
                self._active_enable_torch_trace = self._env_enable_torch_trace
                torch_activities = [
                    torch.profiler.ProfilerActivity.CPU,
                    torch.profiler.ProfilerActivity.CUDA,
                    torch.profiler.ProfilerActivity.XPU,
                ]

            self._calibrator.start()
            torch.cuda.cudart().cudaProfilerStart()
            if self._active_enable_torch_trace:
                if self._torch_profiler is None:
                    self._torch_profiler = torch.profiler.profile(
                        activities=torch_activities, record_shapes=True, with_modules=True
                    )
                self._torch_profiler.start()
            logger.info(f"Profiling started at iteration {iteration}.")
            self._window_open = True
            with self._profile_state_lock:
                self._profile_enabled = True
                # The scheduled start has arrived; clear the
                # pending marker so the next ``start_profile()``
                # after this window ends is not rejected as
                # "already pending". Same critical section as
                # ``_profile_enabled`` so the two markers always
                # flip together from a caller thread's view.
                if self._runtime_profile_pending_start_iter == iteration:
                    self._runtime_profile_pending_start_iter = None

        # Notify host line profiler of iteration for
        # iteration-aware profiling.
        host_profiler = get_global_profiler()
        if host_profiler is not None:
            host_profiler.notify_iteration(iteration)

        self._calibrator.pre_step(self._step)

    def _stop_window(self) -> None:
        # The trace flush stalls every rank for longer than the hang timeout.
        with self._pause_hang_detector():
            failure: Exception | None = None
            try:
                try:
                    if self._active_enable_torch_trace and self._torch_profiler is not None:
                        self._torch_profiler.stop()
                        trace_path = _profile_trace_path(
                            self._active_torch_trace_path,
                            self._active_profile_start_iter,
                            self._current_iteration(),
                            self._active_env_trace and self._env_multiple_ranges,
                        )
                        self._torch_profiler.export_chrome_trace(trace_path)
                        logger.info(
                            f"Profiling stopped at iteration "
                            f"{self._current_iteration()}, "
                            f"trace saved to {trace_path}"
                        )
                except (AssertionError, OSError, RuntimeError, ValueError) as error:
                    failure = error
                finally:
                    for stop in (
                        lambda: torch.cuda.cudart().cudaProfilerStop(),
                        self._calibrator.stop,
                    ):
                        try:
                            stop()
                        except (AssertionError, OSError, RuntimeError, ValueError) as error:
                            if failure is None:
                                failure = error
                            else:
                                logger.debug(f"profile cleanup after {failure!r}: {error!r}")
            finally:
                # Prevent context exit from retrying an already stopped observer.
                self._window_open = False
                self._torch_profiler = None
                self._active_torch_trace_path = None
                self._active_enable_torch_trace = False
                with self._profile_state_lock:
                    self._profile_enabled = False
            if failure is not None:
                raise failure

    # ---- shutdown --------------------------------------------------

    def cleanup(self) -> None:
        """Best-effort shutdown of any active profile window.

        Called during executor shutdown when an HTTP caller forgot to
        issue a matching ``stop_profile()``. Idempotent and never
        raises -- shutdown must continue even if the underlying
        ``torch.profiler`` / ``cudaProfilerStop`` fails.
        """
        try:
            with self._profile_state_lock:
                still_active = self._profile_enabled
                self._profile_enabled = False
        except Exception:  # pragma: no cover - defensive
            still_active = False
        if not still_active:
            return
        try:
            torch.cuda.cudart().cudaProfilerStop()
        except Exception as e:  # pragma: no cover - defensive
            logger.debug(f"profile cleanup: cudaProfilerStop failed: {e!r}")


class PyExecutorProfileManager:
    """PyExecutor's per-iteration timing and iteration log, around its profile windows.

    The executor loop calls the step that ``profile_step`` yields once per
    iteration. The step closes and opens profile windows through the
    executor's ``ProfileController``, and in between records the
    iteration's host and device time for iteration stats and the
    ``print_iter_log`` line. The manager keeps a ``weakref`` back to the
    executor so it can read its counters on demand without creating a
    cycle that defeats garbage collection.
    """

    def __init__(self, executor: "PyExecutor") -> None:  # noqa: F821
        self._executor_ref = weakref.ref(executor)
        self.metrics = executor._perf_metrics
        self.metrics_logger = LoggerExposure(logger.info)
        self._metrics_log_rank_enabled = False
        self._kv_pool_log_enabled = load_kv_pool_log_enabled()
        # (rank snapshot, per-pool utilization read together with that snapshot's KV stats)
        self._kv_pool_sample = None
        self._kv_pool_gib_logged = False
        if self._kv_pool_log_enabled:
            self.metrics.rank_listener = self._sample_kv_pools

    @property
    def _executor(self) -> "PyExecutor":  # noqa: F821
        ex = self._executor_ref()
        if ex is None:
            raise RuntimeError(
                "PyExecutorProfileManager: owning PyExecutor has been "
                "garbage collected; profile control calls are no longer "
                "valid."
            )
        return ex

    def expose_metrics(self, record: PerfMetricsRecord) -> None:
        """Select executor-loop logging after collection and rank filtering."""
        if self._executor.print_log and self._metrics_log_rank_enabled:
            kv_pool_text = (
                self._kv_pool_log_text(record) if self._kv_pool_log_enabled else ""
            ) + self._executor.batch_wait_iter_log
            self.metrics_logger.emit(record, kv_pool_text=kv_pool_text)

    def _sample_kv_pools(self, snapshot: Mapping) -> None:
        """Read per-pool KV cache utilization right after ``snapshot`` read the KV cache stats.

        The collector makes a rank snapshot whenever ``kv_cache_util`` is read: every
        ``ITER_LOG_KV_UTIL_REFRESH_ITERS`` loops in logger-only mode, or each measured
        iteration with iteration stats. Reading the pools at that point, rather than when the
        line is printed, keeps both fields at the same moment even if pages are released in
        between. Warmup (a temporary KV cache manager), the V1 manager and ranks that do not
        print read nothing.
        """
        self._kv_pool_sample = None
        executor = self._executor
        manager = executor.kv_cache_manager
        if (
            "kvCacheStats" not in snapshot
            or manager is None
            or not executor._is_kv_manager_v2
            or executor.is_warmup
            or not executor.print_log
            or not self._metrics_log_rank_enabled
        ):
            return
        self._kv_pool_sample = (snapshot, manager.get_kv_cache_pool_utilization())

    def _kv_pool_log_text(self, record: PerfMetricsRecord) -> str:
        """Return the per-pool fields sampled with this line's KV snapshot, once per snapshot."""
        sample = self._kv_pool_sample
        if sample is None or sample[0] is not record.per_rank:
            return ""
        self._kv_pool_sample = None
        gpu_pool_gib = None
        if not self._kv_pool_gib_logged:
            self._kv_pool_gib_logged = True
            manager = self._executor.kv_cache_manager
            gpu_pool_gib = [size / 2**30 for size in manager.get_gpu_pool_bytes()]
        return format_kv_pool_fields(sample[1], gpu_pool_gib)

    @contextmanager
    def profile_step(self):
        """Context manager driving per-iteration profile bookkeeping.

        Yields a callable (``profile_step``) the executor loop invokes
        once per iteration, on the executor thread.
        """
        executor = self._executor
        controller = executor._profile_controller
        it = -1
        self.metrics_logger.reset()
        start_time = None

        # These events are used to record the time of the previous
        # batch. We need two sets of start-end events so that the
        # ping-pong pattern works with the overlap scheduler.
        start_event_1 = None
        end_event_1 = timing_event()
        # Every event of this loop is of end_event_1's type, even if another executor in the
        # process arms GPU timestamps meanwhile: elapsed_time needs both ends of one type.
        if isinstance(end_event_1, GpuTimestamp):
            make_event = GpuTimestamp
        else:

            def make_event():
                return torch.cuda.Event(enable_timing=True)

        start_event_2 = None
        end_event_2 = make_event()
        prev_device_step_time = None
        # With RuntimeHooks.iteration_timing_one_event, boundary_events[k % 3] marks the boundary before
        # iteration k, recorded on timing_stream, and replaces the start/end ping-pong above.
        one_timing_event = runtime_hooks_of(
            getattr(executor.model_engine, "model", None)
        ).iteration_timing_one_event
        boundary_events = [make_event() for _ in range(3)] if one_timing_event else None
        boundary_count = 0
        # A GpuTimestamp (arm_gpu_timestamps) has its own follower stream: it records at the current stream's position
        # without the side stream.
        stamp_boundaries = one_timing_event and isinstance(boundary_events[0], GpuTimestamp)
        timing_stream = torch.cuda.Stream() if one_timing_event and not stamp_boundaries else None
        if one_timing_event:
            logger.info("[M3 host] iteration timing: one side-stream event per iteration boundary")

        log_ranks_str = os.environ.get(PROFILE_LOG_RANKS_ENV_VAR_NAME, "0")
        if log_ranks_str.strip().lower() == "all":
            log_all_ranks = True
            log_ranks = set()
        else:
            log_all_ranks = False
            log_ranks = {int(r) for r in log_ranks_str.split(",")}
        self._metrics_log_rank_enabled = log_all_ranks or executor.dist.rank in log_ranks
        if (
            self._kv_pool_log_enabled
            and not executor.is_warmup
            and not (executor._is_kv_manager_v2 and executor.print_log)
        ):
            logger.warning(
                f"{KV_POOL_LOG_ENV_VAR_NAME} has no "
                "effect: per-pool KV cache logging requires KV Cache Manager V2 and "
                "print_iter_log=True."
            )

        arm_executor_thread(executor)

        def profile_step_fn():
            nonlocal it, start_time
            nonlocal start_event_1, end_event_1, start_event_2, end_event_2
            nonlocal prev_device_step_time
            nonlocal boundary_count
            controller.end_iteration()

            # Capture per-loop timing whenever stats or the iter log
            # are enabled. The reading of the OTHER parity's event
            # pair (the ping-pong) is what keeps synchronize() from
            # blocking the GPU — the events being read have already
            # passed by the time we read them. Stashing on
            # ``self`` lets the /metrics serializer pick up the
            # values without going through the log line.
            should_capture_timing = executor.print_log or executor.enable_iter_perf_stats
            if should_capture_timing and one_timing_event:
                # Iteration k - 2 spans the two previous boundaries: the step the ping-pong reports here.
                if stamp_boundaries:
                    boundary_events[boundary_count % 3].record()
                else:
                    timing_stream.wait_stream(torch.cuda.current_stream())
                    boundary_events[boundary_count % 3].record(timing_stream)
                if boundary_count >= 2:
                    boundary_events[(boundary_count - 1) % 3].synchronize()
                    prev_device_step_time = boundary_events[(boundary_count - 2) % 3].elapsed_time(
                        boundary_events[(boundary_count - 1) % 3]
                    )
                boundary_count += 1
            if should_capture_timing and start_time is not None:
                end_time = time.time()
                if one_timing_event:
                    pass
                elif it % 2 == 0:
                    end_event_1.record(current_cuda_stream())
                    if start_event_2 is not None:
                        wait_event(end_event_2)
                        prev_device_step_time = start_event_2.elapsed_time(end_event_2)
                else:
                    end_event_2.record(current_cuda_stream())
                    if start_event_1 is not None:
                        wait_event(end_event_1)
                        prev_device_step_time = start_event_1.elapsed_time(end_event_1)

                host_step_time = (end_time - start_time) * 1000  # ms
                executor._latest_host_step_time_ms = host_step_time
                executor._latest_prev_device_step_time_ms = prev_device_step_time

                # Logger-only mode reads the KV cache on the collector's cadence;
                # batch collection reuses its own rank snapshots instead.
                read_kv_cache = None
                if (
                    executor.print_log
                    and not executor.enable_iter_perf_stats
                    and self._metrics_log_rank_enabled
                    and executor.kv_cache_manager is not None
                ):
                    read_kv_cache = executor.kv_cache_manager.get_kv_cache_stats
                record = self.metrics.collect_loop(
                    {
                        "iter": executor.iter_counter,
                        "globalRank": executor.global_rank,
                        "rank": executor.dist.rank,
                        "numScheduledRequests": executor.num_scheduled_requests,
                        "adpDummyCtxTokens": executor._iter_adp_dummy_ctx_tokens,
                        "adpDummyGenTokens": executor._iter_adp_dummy_gen_tokens,
                        "numFetchedRequestsTotal": (
                            executor.num_fetch_requests_cur_rank
                            if executor.enable_attention_dp
                            else executor.num_fetch_requests
                        ),
                        "numFetchedRequestsAllRanks": executor.num_fetch_requests,
                        "hostStepTimeMS": host_step_time,
                        "prevDeviceStepTimeMS": prev_device_step_time,
                        "states": str(executor.model_engine.iter_states),
                        "numActiveRequests": len(executor.active_requests),
                        "numDummyRequests": executor.num_dummy_requests,
                        "numUnscheduledRequests": executor.num_unscheduled_requests,
                    },
                    read_kv_cache=read_kv_cache,
                    kv_refresh_interval=ITER_LOG_KV_UTIL_REFRESH_ITERS,
                )
                # Sampled iteration statistics thin the log to the same iterations.
                if (
                    not executor.enable_iter_perf_stats
                    or executor.iter_counter % executor.iter_perf_stats_interval == 0
                ):
                    self.expose_metrics(record)

            # profile_step runs at the start of each executor loop after
            # logging the preceding loop. Clear the counters before the next
            # batch records its ADP dummy work.
            executor._iter_adp_dummy_ctx_tokens = 0
            executor._iter_adp_dummy_gen_tokens = 0
            it += 1

            controller.begin_iteration()
            start_time = time.time()
            if should_capture_timing and not one_timing_event:
                if it % 2 == 0:
                    if start_event_1 is None:
                        start_event_1 = make_event()
                    start_event_1.record(current_cuda_stream())
                else:
                    if start_event_2 is None:
                        start_event_2 = make_event()
                    start_event_2.record(current_cuda_stream())

        with controller.iterations():
            yield profile_step_fn

    def cleanup(self) -> None:
        """Best-effort shutdown of any active profile window; see ``ProfileController.cleanup``."""
        executor = self._executor_ref()
        if executor is not None:
            executor._profile_controller.cleanup()
