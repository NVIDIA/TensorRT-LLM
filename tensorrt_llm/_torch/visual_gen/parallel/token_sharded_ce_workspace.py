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
"""Token-sharded workspace allocation and per-group lifecycle over the shared CE transport."""

from collections.abc import Callable, Iterable, Iterator
from contextlib import AbstractContextManager, contextmanager
from datetime import timedelta
from typing import Generic, Literal, NamedTuple, NoReturn, TypeVar, cast

import torch
import torch.distributed as dist
from typing_extensions import Self

from tensorrt_llm.logger import logger

from .ce_transport import CeTransport, CeTransportUnrecoverableError
from .symm_mem_pool import DEFAULT_TIMEOUT_MS, PoolLayout, SymmMemPool

_View = TypeVar("_View", torch.Tensor, tuple[torch.Tensor, torch.Tensor])


def _is_capturing() -> bool:
    return torch.cuda.is_available() and torch.cuda.is_current_stream_capturing()


class CeRestartRequiredError(CeTransportUnrecoverableError):
    """Token-sharded CE failure that requires a process-group restart."""


class _WorkspaceState(NamedTuple):
    phase: str
    in_flight: bool
    needs_recovery: bool
    interrupted_capture: bool
    last_capture: bool
    replays: int
    replay_pending: bool


class CeWorkspace:
    """Own layout views and graph-safe capacity for one shared transport.

    Slots select payload storage; stream handoffs serialize reuse across compute streams. The
    transport owns copy streams, ready flags, completion fencing and interrupted recovery.
    Normal boundaries and graph replays check local readiness. Request entry, pool
    allocation, and shutdown agree on workspace state over Gloo. All TP ranks must enter
    these collective points in the same order.
    """

    def __init__(
        self,
        ce: CeTransport,
        world_size: int,
        rank: int,
        device: torch.device,
        *,
        slots: int,
        control_group: dist.ProcessGroup | None = None,
    ) -> None:
        if slots < 1 or world_size < 2 or not 0 <= rank < world_size:
            raise ValueError("Invalid CE workspace slots or TP rank/size.")
        self.ce = ce
        self.pool = ce.pool
        self.world_size = world_size
        self.rank = rank
        self.device = device
        self.slots = slots
        self._in_flight = [False] * slots
        self._sources: list[list[torch.Tensor]] = [[] for _ in range(slots)]
        self._views: dict[tuple, torch.Tensor | tuple[torch.Tensor, torch.Tensor]] = {}
        self._captured = False
        self._capturing = False
        self._needs_recovery = False
        self._interrupted_capture = False
        self._closed = False
        self._restart_reason: str | None = None
        self._replays = 0
        self.ce_use_count = 0
        self._replay_pending = False
        self._boundary: AbstractContextManager[None] | None = None
        self._last_stream: torch.cuda.Stream | None = None
        self._owns_control_group = (
            control_group is None and dist.get_backend(self.pool.group) != "gloo"
        )
        self._control_group = self.pool.group if control_group is None else control_group
        if self._owns_control_group:
            with torch.inference_mode(False):
                self._control_group = dist.new_group(
                    ranks=dist.get_process_group_ranks(self.pool.group),
                    backend="gloo",
                    timeout=timedelta(milliseconds=self.pool.timeout_ms or DEFAULT_TIMEOUT_MS),
                    use_local_synchronization=True,
                )

    def _covers(self, slot_nbytes: int, slots: int) -> bool:
        """Whether the pool's current allocation holds ``slots`` slots of ``slot_nbytes`` bytes
        (``False`` before the first reservation)."""
        if not self.pool.reserved:
            return False
        want = PoolLayout.for_request(slot_nbytes, slots, self.world_size, self.pool.align)
        return self.pool.slots >= slots and self.pool.slot_nbytes >= want.slot_nbytes

    def _reserve(self, slot_nbytes: int, slots: int, min_channels: int) -> bool:
        """``pool.reserve`` under the shared rules; returns whether the pool (re)allocated.

        Raises with a boundary in flight and when the reservation would GROW an allocation
        after a captured boundary completed (growth frees the buffers the graph holds). A first
        reservation of a never-reserved pool frees nothing and is allowed after captures. The
        pool itself refuses any reservation under capture; that stays the only capture-time
        refusal. Cached views are dropped before the pool frees and after it reallocated.
        The collective-specific region checks wrap this call in the subclass.
        ``slot_nbytes`` and ``slots`` must be rank-symmetric. The growth guard raises
        locally before the collective reserve, so rank-local growth would leave peers
        waiting in the pool's all-gather.
        """
        self.drain()
        if self.pool.reserved and not self._covers(slot_nbytes, slots):
            if self._captured:
                need = PoolLayout.for_request(slot_nbytes, slots, self.world_size, self.pool.align)
                raise RuntimeError(
                    f"{type(self).__name__}: the symmetric pool would grow after a CUDA graph "
                    f"captured its buffers (the pool holds {self.pool.slots} x "
                    f"{self.pool.slot_nbytes} bytes, the request needs {slots} x "
                    f"{need.slot_nbytes}); warm up the largest shape first, or run the warm-up "
                    "with capture disabled before capturing."
                )
            # Drop the views into the current allocation first so the pool can free it before
            # allocating the larger one (otherwise both are mapped at once).
            self._drop_views()
        realloc = self.pool.reserve(slot_nbytes, slots, min_channels)  # collective, eager only
        if realloc:
            self._drop_views()
        return realloc

    def _drop_views(self, slot: int | None = None) -> None:
        """Forget the cached views of every slot, or of ``slot`` only (a slot whose layout
        changes while another slot is in flight keeps that slot's views)."""
        if slot is None:
            self._views.clear()
            return
        for key in [key for key in self._views if key[0] == slot]:
            del self._views[key]

    def view(self, key: tuple, make: Callable[[], _View]) -> _View:
        """The memoized view ``make()`` for ``key``, whose first element is the slot it belongs
        to; valid for one allocation (dropped by :meth:`_reserve` on reallocation) and one slot
        layout (the protocol drops a slot's views when it rebinds the layout)."""
        view = self._views.get(key)
        if view is None:
            view = self._views[key] = make()
        return cast(_View, view)

    def _check_slot(self, slot: int) -> None:
        if not 0 <= slot < self.slots:
            raise ValueError(f"slot {slot} out of range (transport has {self.slots} slots).")

    def _require_in_flight(self, slot: int, op: str) -> None:
        self._check_slot(slot)
        if not self._in_flight[slot]:
            raise RuntimeError(
                f"{type(self).__name__}.{op}(slot={slot}) needs an open({slot}) in flight."
            )

    def _check_peer(self, peer: int, who: str) -> None:
        if peer == self.rank or not 0 <= peer < self.world_size:
            raise ValueError(
                f"{type(self).__name__}.{who}: rank {peer} is not a peer of rank {self.rank}/"
                f"{self.world_size}."
            )

    @contextmanager
    def boundary(self, slot: int) -> Iterator[None]:
        """Complete the slot on success; reset and propagate any interrupted execution.

        The body must open the boundary so interrupted setup also unwinds through this scope.
        Reuse requires an explicit collective drain after an eager interruption.
        """
        try:
            yield
            self.done(slot)
        except BaseException:
            try:
                self.reset()
            except BaseException as exc:
                logger.error(f"Failed to reset an interrupted token-sharded CE boundary: {exc!r}")
            raise

    def open(self, slot: int, expected: Iterable[tuple[int, int]]) -> None:
        self._check_slot(slot)
        self.require_ready()
        self.ce_use_count += 1
        boundary = self.ce.boundary(expected)
        boundary.__enter__()
        self._boundary = boundary
        self._capturing = _is_capturing()
        self._in_flight[slot] = True

    def retain_sources(self, slot: int, *sources: torch.Tensor) -> None:
        """Retain copy operands until completion or successful collective recovery."""
        self._require_in_flight(slot, "retain_sources")
        self._sources[slot].extend(sources)

    def done(self, slot: int) -> None:
        self._require_in_flight(slot, "done")
        boundary, self._boundary = self._boundary, None
        assert boundary is not None
        try:
            boundary.__exit__(None, None, None)
            self._captured |= self._capturing
            self._sources[slot].clear()
        except BaseException:
            self._needs_recovery = True
            self._interrupted_capture = self._capturing
            raise
        finally:
            self._in_flight[slot] = False

    def reset(self) -> None:
        """Mark the active boundary interrupted until the ranks agree on recovery."""
        boundary, self._boundary = self._boundary, None
        try:
            if boundary is not None:
                self._needs_recovery = True
                self._interrupted_capture = self._capturing
                error = RuntimeError("Interrupted token-sharded CE boundary")
                boundary.__exit__(type(error), error, None)
        finally:
            self._in_flight = [False] * self.slots

    def _local_state(self, phase: str) -> _WorkspaceState:
        return _WorkspaceState(
            phase,
            any(self._in_flight),
            self._needs_recovery,
            self._interrupted_capture,
            self._capturing,
            self._replays,
            self._replay_pending,
        )

    def _agree_state(self, phase: str) -> list[_WorkspaceState]:
        self.require_usable()
        local = self._local_state(phase)
        states = [local] * self.world_size
        try:
            dist.all_gather_object(states, local, group=self._control_group)
        except Exception as exc:
            self._fail_group(f"CE workspace control agreement failed: {exc}")
        except BaseException:
            self._restart_reason = "CE workspace control agreement was interrupted"
            raise
        if any(state.phase != phase for state in states):
            self._fail_group("CE workspace ranks entered different lifecycle operations")
        if any(state.replay_pending for state in states) or len({s.replays for s in states}) != 1:
            self._fail_group("CE graph replay submissions differ across ranks")
        return states

    @contextmanager
    def graph_capture(self) -> Iterator[None]:
        """Contain failures from capture setup through the first graph submission.

        Warmup may enter eager host agreements, so this scope does not mark a replay
        pending. A peer may capture or submit CE work even if local setup fails.
        """
        self.require_usable()
        try:
            yield
        except BaseException as exc:
            self._fail_group(f"CE graph capture or first submission failed: {exc!r}")

    @contextmanager
    def graph_replay(self) -> Iterator[None]:
        """Track graph submission; any copy/submission failure requires worker exit.

        A peer may already be waiting in its graph even if local input copying fails.
        Successful submissions are counted for the next host agreement, not synchronized.
        """
        self.require_ready()
        self._replay_pending = True
        if self._captured:
            self.ce_use_count += 1
        try:
            yield
            self._replays += 1
        except BaseException as exc:
            self._fail_group(f"CE graph replay submission failed: {exc!r}")
        finally:
            self._replay_pending = False

    def _fail_group(self, reason: str) -> NoReturn:
        self._restart_reason = reason
        raise CeRestartRequiredError(f"{reason}; restart the process group.")

    def require_usable(self) -> None:
        """Refuse further work after an unrecoverable CE failure."""
        if self._restart_reason is not None:
            self._fail_group(self._restart_reason)
        if self._closed:
            raise RuntimeError("CE workspace is closed.")

    def require_ready(self) -> None:
        """Check readiness and order scratch reuse before a boundary or graph input copy."""
        self.require_usable()
        if any(self._in_flight):
            raise RuntimeError("CE workspace has a boundary in flight; call done() first.")
        if self._replay_pending:
            self._fail_group("CE graph replay submission is already pending")
        if self._needs_recovery:
            if _is_capturing():
                raise RuntimeError("Recover CE eagerly before capturing another boundary.")
            self._fail_group("CE workspace was reused before collective recovery")
        if self.device.type == "cuda" and not _is_capturing():
            self._handoff_stream()

    def _handoff_stream(self) -> None:
        """Order shared scratch reuse after the previous compute stream."""
        try:
            compute = torch.cuda.current_stream(self.device)
            if self._last_stream is not None and compute != self._last_stream:
                compute.wait_stream(self._last_stream)
        except RuntimeError as exc:
            self._fail_group(f"CE workspace stream handoff failed: {exc}")
        self._last_stream = compute

    @torch.inference_mode(False)
    def drain(self) -> None:
        """Agree at a collective checkpoint and recover interrupted eager work.

        Every rank participates even when its own previous boundary completed. Mixed
        completion and interrupted captures require the group to restart.
        """
        self.require_usable()
        if _is_capturing():
            self.require_ready()
            return
        states = self._agree_state("drain")
        if any(state.in_flight for state in states):
            raise RuntimeError("CE workspace has a boundary in flight; call done() first.")
        interrupted = [state for state in states if state.needs_recovery]
        if interrupted:
            if len(interrupted) != self.world_size or any(
                state.interrupted_capture for state in interrupted
            ):
                self._fail_group("CE workspace has inconsistent or captured interrupted boundaries")
            try:
                recovered = self.ce.recover(control_group=self._control_group)
            except Exception as exc:
                self._fail_group(f"Shared CE transport recovery failed: {exc}")
            except BaseException:
                self._restart_reason = "Shared CE transport recovery was interrupted"
                raise
            if not recovered:
                self._fail_group("Shared CE transport could not recover the boundary")
            self._needs_recovery = False
            self._interrupted_capture = False
        for sources in self._sources:
            sources.clear()

    @torch.inference_mode(False)
    def close(self) -> None:
        """Collectively close eagerly after all graphs using the workspace are retired.

        An interrupted capture must never have been replayed. Its recorded work needs no
        recovery for shutdown; eager interruptions still require successful recovery. Every
        rank agrees before entering either recovery or the pool-release fence.
        """
        if self._closed:
            return
        if _is_capturing():
            raise RuntimeError("Close CE eagerly after retiring all CUDA graphs.")
        states = self._agree_state("close")
        if any(state.in_flight for state in states):
            raise RuntimeError(
                "CE workspace has a boundary in flight; call done() or reset() first."
            )
        interrupted = [state for state in states if state.needs_recovery]
        if interrupted:
            capture_only = all(state.interrupted_capture for state in interrupted) and all(
                state.last_capture for state in states
            )
            if not capture_only:
                if len(interrupted) != self.world_size or any(
                    state.interrupted_capture for state in interrupted
                ):
                    self._fail_group(
                        "CE workspace shutdown has inconsistent interrupted boundaries"
                    )
                self.drain()
        self._drop_views()
        try:
            self.ce.close()
        except BaseException as exc:
            # The pool clears its allocation even if its collective release fence fails.
            # A retry cannot prove completion of that fence.
            self._fail_group(f"CE workspace release failed: {exc!r}")
        self._needs_recovery = False
        self._interrupted_capture = False
        self._closed = True
        for sources in self._sources:
            sources.clear()
        if self._owns_control_group:
            dist.destroy_process_group(self._control_group)


_Workspace = TypeVar("_Workspace", bound=CeWorkspace)


class CeState(Generic[_Workspace]):
    """Per-group lifecycle shared by every protocol: probe once (rank-agreed), ``effective`` /
    ``reason``, one warning naming the fallback, closed-state refusal, and a registry keyed by
    group name -- ONE registry per subclass, so two protocols over one group never collide.

    A subclass builds its pool(s) and transport in :meth:`_make_transport`; the op body looks the
    state up with :meth:`get`, checks ``effective`` rank-symmetrically and runs the protocol
    inside ``with state.transport.boundary(slot): ...``.

    Args:
        group: The process group.
        group_name: ``group.group_name`` (the registry key and the op's handle).
        timeout_ms: Device-side deadline of every signal wait in the shared pool.
    """

    _registry: dict[str, "CeState"] = {}

    def __init_subclass__(cls, **kwargs) -> None:
        super().__init_subclass__(**kwargs)
        cls._registry = {}  # one dict per subclass: protocols over one group never collide

    def __init__(
        self,
        group: dist.ProcessGroup,
        group_name: str,
        *,
        timeout_ms: int = DEFAULT_TIMEOUT_MS,
        control_group: dist.ProcessGroup | None = None,
    ) -> None:
        if group is None:
            raise ValueError(
                f"{type(self).__name__} needs a torch.distributed process group; got None."
            )
        if timeout_ms < 0:
            raise ValueError(f"{type(self).__name__} needs timeout_ms >= 0 (got {timeout_ms}).")
        self.group = group
        self.group_name = group_name
        self.control_group = control_group
        self.timeout_ms = timeout_ms
        self.world_size: int = dist.get_world_size(group)
        self.rank: int = dist.get_rank(group)
        self.effective: bool = False
        """bool: Whether the protocol is selected for the current shape. False before a
        successful probe, for shapes exceeding captured capacity, and after :meth:`close`.
        The caller keeps its NCCL path."""
        self.reason: str = "not probed yet"
        """str: Why the protocol is not effective, or "" while it is."""
        self.pool: SymmMemPool | None = None
        self.ce: CeTransport | None = None
        self.transport: _Workspace | None = None
        self._probe_status: Literal["pending", "failed", "complete"] = "pending"
        self._available = False
        self._closed = False
        self._warned = False  # the one fallback warning of this state
        self._counter = 0
        self._what = type(self).__name__
        self._device = (
            torch.device("cuda", torch.cuda.current_device())
            if torch.cuda.is_available()
            else torch.device("cpu")
        )

    def begin_forward(self) -> None:
        """Check readiness and reset the completed-boundary slot sequence."""
        if self.transport is not None:
            self.transport.require_ready()
        self._counter = 0

    def next_slot(self) -> int:
        """Select storage for the next boundary after the previous boundary completes."""
        slots = self.transport.slots if self.transport is not None else 1
        slot = self._counter % slots
        self._counter += 1
        return slot

    # --- registry -----------------------------------------------------------------------------

    @classmethod
    def get(cls, group_name: str) -> Self:
        """The registered state of ``group_name``; raises ``KeyError`` when there is none."""
        state = cls._registry.get(group_name)
        if state is None:
            raise KeyError(group_name)
        return cast(Self, state)

    @classmethod
    def register(cls, state: Self) -> Self:
        """Register ``state`` for its group name, or return the one already registered for it."""
        return cast(Self, cls._registry.setdefault(state.group_name, state))

    @classmethod
    def release(cls, group_name: str) -> None:
        """Close and unregister the state of ``group_name`` (no-op when there is none)."""
        state = cls._registry.get(group_name)
        if state is not None:
            state.close()

    # --- probe --------------------------------------------------------------------------------

    @property
    def may_have_live_transport(self) -> bool:
        """Return whether any rank could hold a CE transport.

        A local probe failure can leave a live transport on a peer.
        """
        return self.transport is not None or self._probe_status != "complete"

    def probe_once(
        self,
        *,
        min_channels: int,
        what: str,
        device_error: Callable[[torch.device], str | None] | None = None,
    ) -> bool:
        """Probe availability once; shape-specific fallback does not change this verdict.

        The shared transport factory collectively checks pool support and peer atomics,
        and prepares optional fused waits. Protocols can supply an additional device check.
        Every rank must call eagerly in matching order.
        """
        self.require_open()
        if self._probe_status != "pending":
            return self._available
        self._what = what
        if _is_capturing():
            raise RuntimeError(
                f"{what}: the first call of group {self.group_name!r} ran under CUDA-graph "
                "capture; run an eager warm-up call first."
            )
        self.ce = CeTransport.create(
            self.group, self._device, min_channels, timeout_ms=self.timeout_ms
        )
        self.reason = ""
        if self.ce is None:
            self.reason = "CE transport unavailable"
            self._warned = True  # The shared factory already logged its detailed verdict.
        else:
            try:
                if device_error is not None:
                    errors: list[str | None] = [None] * self.world_size
                    dist.all_gather_object(errors, device_error(self._device), group=self.group)
                    self.reason = next((error for error in errors if error), "")
                if self.reason:
                    self.ce.close()
                    self.ce = None
                    self._warn(f"{what} unavailable for group {self.group_name!r}: {self.reason}.")
                else:
                    self.pool = self.ce.pool
                    self._make_transport()
            except Exception as exc:
                self._probe_status = "failed"
                self.reason = f"{what} setup failed: {type(exc).__name__}: {exc}"
                if self.ce is not None:
                    self.ce.close()
                    self.ce = None
                self.pool = None
                raise
        ok = self.ce is not None
        self._available = self.effective = ok
        self._probe_status = "complete"
        return ok

    def _make_transport(self) -> None:
        """Build the layout workspace over the collectively created shared transport."""
        raise NotImplementedError(f"{type(self).__name__} must implement _make_transport().")

    def _release_pool(self) -> None:
        pool, self.pool = self.pool, None
        if pool is not None:
            pool.release()

    def _warn(self, message: str) -> None:
        if not self._warned:
            logger.warning(message)
            self._warned = True

    # --- state ------------------------------------------------------------------------------

    def require_open(self) -> None:
        """Raise when the state is closed (a sibling helper still holding it gets a clear error
        rather than a silent fallback)."""
        if self._closed:
            raise RuntimeError(
                f"{self._what}: the state of group {self.group_name!r} is closed; build a new one "
                "for further calls."
            )

    def close(self) -> None:
        """Close the transport (releasing the pool; collective by symmetry when one exists),
        forget it, mark the state closed and unregister it. Idempotent. Call on every rank before
        the process group is destroyed, after the CUDA-graph runners' ``clear()``. A pool held
        without a transport (a subclass's setup raised after reserving it) is released too."""
        if self.transport is not None:
            self.transport.close()
        self.transport = None
        self.ce = None
        self._release_pool()
        self._available = self.effective = False
        self.reason = "closed"
        self._closed = True
        registry = type(self)._registry
        if registry.get(self.group_name) is self:
            del registry[self.group_name]
