# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Revision-fenced control of a single live MPI worker group."""

import copy
import json
import os
import threading
import time
import uuid
from collections.abc import Callable
from concurrent.futures import Future
from contextvars import ContextVar
from typing import TYPE_CHECKING, Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter

if TYPE_CHECKING:
    from .._torch.pyexecutor.executor_request_queue import ExecutorRequestQueue
    from .base_worker import BaseWorker


STANDBY_COMMAND_RECEIVED_AT: ContextVar[float | None] = ContextVar(
    "standby_command_received_at", default=None
)


def standby_role(env_overrides: dict[str, str] | None) -> str | None:
    """Only an explicit engine override enables managed admission."""
    role = (env_overrides or {}).get("TRTLLM_STANDBY_ROLE")
    if role not in (None, "active", "standby"):
        raise ValueError("TRTLLM_STANDBY_ROLE must be active or standby")
    return role


class StandbyConflictError(RuntimeError):
    """Instance identity, revision, command, or phase did not match."""


class StandbyDisabledError(RuntimeError):
    """The process did not opt into topology switching."""


class StandbyAdmissionError(RuntimeError):
    """The managed worker is temporarily closed to public requests."""


ADMISSION_TIMEOUT = "Standby could not confirm admission in time."
ADMISSION_CLOSED = "Standby has closed public request admission."
ADMISSION_FAILED = "Standby instance failed."
_ALLOWED_PHASES = {
    "bind": {"SERVING", "RUNTIME_READY", "PARKED"},
    "drain": {"SERVING", "RUNTIME_READY", "DRAINING"},
    "cancel_drain": {"SERVING", "DRAINED", "DRAINING"},
    "sleep": {"DRAINED"},
    "wake": {"PARKED"},
    "activate": {"RUNTIME_READY"},
    "finish": {"SERVING", "PARKED", "RUNTIME_READY"},
}
STANDBY_ACTIONS = frozenset(_ALLOWED_PHASES)
ADMISSION_WAIT_SECONDS = 5.0
_MAX_COMMAND_HISTORY = 128


class _StandbyFence(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    schema_version: Literal[1] = 1
    expected_instance_id: Annotated[str, Field(min_length=1, max_length=128)]
    group_revision: Annotated[int, Field(gt=0, lt=2**64)]
    operation_id: Annotated[str, Field(min_length=1, max_length=128)]
    command_id: Annotated[str, Field(min_length=1, max_length=128)]


class _StandbyImmediate(_StandbyFence):
    action: Literal["bind", "cancel_drain", "activate", "finish"]


class _StandbyDrain(_StandbyFence):
    action: Literal["drain"]
    timeout_seconds: Annotated[float, Field(gt=0, le=3600)] = 60.0


class _StandbyMemory(_StandbyFence):
    action: Literal["sleep", "wake"]
    timeout_seconds: Annotated[float, Field(gt=0, le=3600)] = 60.0
    tags: Annotated[list[str], Field(min_length=1)] | None = None


StandbyCommand = Annotated[
    _StandbyImmediate | _StandbyDrain | _StandbyMemory, Field(discriminator="action")
]
_COMMAND_ADAPTER = TypeAdapter(StandbyCommand)


class StandbyStatus(BaseModel):
    schema_version: Literal[1] = 1
    instance_id: str
    group_revision: int
    launch_id: str | None
    operation_id: str
    bound: bool
    phase: Literal[
        "SERVING",
        "RUNTIME_READY",
        "DRAINING",
        "DRAINED",
        "PARKING",
        "PARKED",
        "WAKING",
        "FAILED",
    ]
    memory_state: str
    parked_tags: list[str]
    admission_open: bool
    transport_ready: bool
    remaining_count: int | None
    last_error: str | None
    mutation_started: bool
    can_cancel: bool
    active_command_id: str | None
    host_backup_bytes: int = 0
    disk_backup_bytes: int = 0


def parse_standby_command(action: str, payload: dict) -> StandbyCommand:
    """Validate the versioned command without changing existing signed bodies."""
    if "action" in payload:
        raise ValueError("Unexpected standby command fields.")
    return _COMMAND_ADAPTER.validate_python({**payload, "action": action})


def standby_command_deadline(action: str, payload: dict, received_at: float) -> float:
    command = None if action == "status" else parse_standby_command(action, payload)
    timeout = (
        command.timeout_seconds if isinstance(command, (_StandbyDrain, _StandbyMemory)) else 60.0
    )
    return received_at + timeout


def _prepare_command(
    action: str, payload: dict
) -> tuple[StandbyCommand, float, list[str] | None, str]:
    from ..llmapi.llm_args import ExecutorMemoryType

    command = parse_standby_command(action, payload)
    timeout = (
        command.timeout_seconds if isinstance(command, (_StandbyDrain, _StandbyMemory)) else 60.0
    )
    tags = command.tags if isinstance(command, _StandbyMemory) else None
    if tags is not None:
        tags = [ExecutorMemoryType(tag).value for tag in tags]
        if any(tag.startswith("_no_capture") for tag in tags):
            raise ValueError("Initialization-only memory tags cannot be selected.")
    if command.action == "sleep" and tags is None:
        tags = [t.value for t in ExecutorMemoryType if not t.value.startswith("_no_capture")]
    canonical = dict(payload)
    if "timeout_seconds" in canonical:
        canonical["timeout_seconds"] = float(timeout)
    key = json.dumps([action, canonical], sort_keys=True, allow_nan=False)
    return command, timeout, tags, key


class StandbyInstance:
    """The queue's enqueue lock publishes admission, memory state and operation progress atomically."""

    def __init__(self, queue: "ExecutorRequestQueue", role: str) -> None:
        if role not in {"standby", "active"}:
            raise ValueError("TRTLLM_STANDBY_ROLE must be active or standby")
        self.queue = queue
        self.instance_id = uuid.uuid4().hex
        self.launch_id = os.getenv("TRTLLM_STANDBY_LAUNCH_ID")
        self.revision = 0
        self.operation = ""
        self.bound = False
        queue.standby_gate = "RUNTIME_READY" if role == "standby" else "SERVING"
        self.active_command: str | None = None
        self.drain: Future | None = None
        self.remaining: int | None = None
        self.last_error: str | None = None
        self.mutated = False
        self.history: dict[str, tuple[str, dict]] = {}
        self.current_key = ""
        self.thread = threading.local()
        self.transport_probe: Callable[[float], bool] | None = None
        self.transport_ready = True
        self._transport_epoch = 0
        self.backup: dict[str, int] = {}

    def snapshot(self) -> dict:
        """Read while holding enqueue_lock."""
        memory = self.queue.admission_state.value
        phase = self.queue.standby_phase
        status = StandbyStatus.model_validate(
            {
                "schema_version": 1,
                "instance_id": self.instance_id,
                "group_revision": self.revision,
                "launch_id": self.launch_id,
                "operation_id": self.operation,
                "bound": self.bound,
                "phase": phase,
                "memory_state": memory,
                "parked_tags": sorted(self.queue._parked_tags),
                "admission_open": self.queue.public_admission_open(),
                "transport_ready": self.transport_ready and phase in {"SERVING", "RUNTIME_READY"},
                "remaining_count": self.remaining,
                "last_error": self.last_error,
                "mutation_started": self.mutated,
                "can_cancel": phase in {"DRAINING", "DRAINED"}
                and (self.active_command is None or self.drain is not None),
                "active_command_id": self.active_command,
                **self.backup,
            }
        )
        return status.model_dump(exclude_unset=True)

    def check_memory_owner(self) -> None:
        if (self.bound or self.queue.standby_gate != "SERVING") and not getattr(
            self.thread, "authorized", False
        ):
            raise StandbyConflictError("Standby owns the runtime memory control boundary.")

    def begin_mutation(self) -> None:
        """Publish the start of potentially irreversible work before local or MPI commit."""
        from .._torch.pyexecutor.hang_detector import propagate_hard_kill

        if self.thread.watchdog is None:
            remaining = self.thread.deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("Standby deadline expired before memory mutation.")
            # Native disk I/O, KV refill and MPI can block before the next deadline check.
            watchdog = threading.Timer(
                remaining,
                propagate_hard_kill,
                kwargs={"diagnostics": False, "communicator": self.thread.communicator},
            )
            watchdog.daemon = True
            watchdog.start()
            self.thread.watchdog = watchdog
        with self.queue.enqueue_lock:
            self.mutated = True

    def _finish_command(self) -> dict:
        command = self.active_command
        assert command is not None
        self._transport_epoch += 1
        self.active_command = None
        self.drain = None
        result = self.snapshot()
        self.history[command] = self.current_key, copy.deepcopy(result)
        return result

    def _restore_after_drain(self) -> None:
        self.queue.cancel_standby_drain()
        self.remaining = None

    def _record_executor_failure(self, worker: "BaseWorker") -> bool:
        error = getattr(worker.engine, "execution_error", None)
        if self.queue.active and error is None:
            return False
        self.queue.standby_gate = "FAILED"
        self.last_error = str(error) if error is not None else "Executor has shut down."
        return True

    def execute(
        self,
        worker: "BaseWorker",
        action: str,
        payload: dict,
        *,
        deadline: float | None = None,
    ) -> dict:
        received_at = time.monotonic()
        prepared = None if action == "status" else _prepare_command(action, payload)
        if deadline is None:
            deadline = received_at + (60.0 if prepared is None else prepared[1])
        # Scheduler votes run outside the admission lock. A newer probe or a
        # completed command invalidates any outstanding vote.
        ready = None
        probe_epoch = None
        if self.transport_probe is not None and action in ("status", "activate", "bind"):
            with self.queue.enqueue_lock:
                self._transport_epoch += 1
                probe_epoch = self._transport_epoch
                probe = self.queue.active and self.queue.standby_phase in (
                    "SERVING",
                    "RUNTIME_READY",
                )
            ready = probe and self.transport_probe(deadline)
        with self.queue.enqueue_lock:
            stale = probe_epoch is not None and probe_epoch != self._transport_epoch
            if ready is not None and not stale and self.active_command is None:
                self.transport_ready = ready
            failed = self._record_executor_failure(worker)
            if prepared is None:
                return self.snapshot()
            if failed:
                raise StandbyConflictError(self.last_error)
            if time.monotonic() >= deadline:
                raise StandbyConflictError("Standby command deadline expired before execution.")
            command, _, tags, key = prepared
            revision = command.group_revision
            op, cmd = command.operation_id, command.command_id
            if command.expected_instance_id != self.instance_id:
                raise StandbyConflictError("Stale worker instance identity.")
            phase = self.queue.standby_phase
            if revision == self.revision and op == self.operation:
                cached = self.history.get(cmd)
                if cached:
                    if cached[0] != key:
                        raise StandbyConflictError("Command ID has already been used.")
                    return copy.deepcopy(cached[1])
                if self.active_command == cmd:
                    if self.current_key != key:
                        raise StandbyConflictError("Command ID is in use with other parameters.")
                    return self.snapshot()
                if action == "cancel_drain" and self.drain is not None:
                    # A drain only reads the scheduler. Its outstanding vote may
                    # arrive after a new operation has bound this instance.
                    interrupted = self.drain
                    self._restore_after_drain()
                    self.last_error = "Drain was cancelled."
                    interrupted.set_result(self._finish_command())
                    self.active_command, self.current_key = cmd, key
                    self.last_error = None
                    return self._finish_command()
            if self.active_command is not None:
                raise StandbyConflictError("A standby command is in progress.")
            if action == "bind":
                if (
                    self.bound
                    or revision <= self.revision
                    or self.queue._checkpoint_session
                    or phase not in _ALLOWED_PHASES["bind"]
                ):
                    raise StandbyConflictError("Standby revision cannot acquire this instance.")
                if phase == "PARKED":
                    self.queue.standby_gate = "RUNTIME_READY"
                self.operation, self.revision, self.bound = op, revision, True
                self.history.clear()
                self.mutated = False
            elif not self.bound or revision != self.revision or op != self.operation:
                raise StandbyConflictError("Stale standby operation or revision.")
            if self.queue.admission_state.value == "failed":
                raise StandbyConflictError("Worker memory state is failed.")
            if phase not in _ALLOWED_PHASES[action]:
                raise StandbyConflictError(f"Cannot {action} during {phase}.")
            # Retain every accepted ID for exact replay. At the limit allow only
            # transitions that return the controller to an unbound instance.
            if (
                len(self.history) >= _MAX_COMMAND_HISTORY
                and action not in ("finish", "activate")
                and not (action == "cancel_drain" and phase in ("DRAINING", "DRAINED"))
            ):
                raise StandbyConflictError("Standby command limit reached. Finish and rebind.")
            if action == "activate":
                if self.queue._parked_tags:
                    raise StandbyConflictError("Activation requires resident resources.")
                if stale or not self.transport_ready:
                    raise StandbyConflictError("Activation requires ready transport on every rank.")
            if (
                action == "finish"
                and phase == "RUNTIME_READY"
                and (self.last_error or self.mutated)
            ):
                raise StandbyConflictError("Unactivated target cannot release its operation.")
            if action == "wake" and tags is not None and not set(tags) <= self.queue._parked_tags:
                raise StandbyConflictError("Wake requested tags that are not parked.")
            self.active_command, self.current_key = cmd, key
            self.last_error = None
            if action == "bind":
                return self._finish_command()
            if action == "finish":
                self.bound = False
                return self._finish_command()
            if action == "cancel_drain":
                if phase != "SERVING":
                    self._restore_after_drain()
                return self._finish_command()
            if action == "activate":
                self.queue.standby_gate = "SERVING"
                self.mutated = False
                return self._finish_command()
            previously_mutated = self.mutated
            parked_tags = self.queue._parked_tags
            drain = self.drain = Future() if action == "drain" else None
            if action == "drain":
                self.queue.begin_standby_drain()
            elif action == "wake" and tags is None:
                tags = sorted(parked_tags)

        try:
            self.thread.authorized = True
            self.thread.deadline = deadline
            self.thread.watchdog = None
            self.thread.communicator = getattr(worker.engine, "_sleep_wakeup_comm", None)
            if action in ("sleep", "wake") and time.monotonic() >= deadline:
                raise TimeoutError("Standby memory command deadline expired before execution.")
            if action == "drain":
                self.thread.drain = drain
                worker.engine.wait_standby_drain(self, max(0.0, deadline - time.monotonic()))
            elif action == "sleep":
                worker.sleep(tags)
            else:
                worker.wakeup(tags)
                if self.transport_probe is not None and not self.queue._parked_tags:
                    ready = self.transport_probe(deadline)
                    with self.queue.enqueue_lock:
                        self.transport_ready = ready
            if action in ("sleep", "wake") and time.monotonic() >= deadline:
                self.queue.fail_sleep_wakeup_transition()
                raise TimeoutError("Standby memory command deadline expired during execution.")
        except Exception as error:
            with self.queue.enqueue_lock:
                if drain is not None and drain.done():
                    return drain.result()
                recoverable = (
                    isinstance(error, TimeoutError)
                    if action == "drain"
                    else self.queue.standby_phase == phase
                    and self.queue._parked_tags == parked_tags
                )
                if not recoverable:
                    self.queue.standby_gate = "FAILED"
                self.last_error = str(error)
                self._record_executor_failure(worker)
                self.mutated = previously_mutated if recoverable or action == "drain" else True
                return self._finish_command()
        finally:
            watchdog = self.thread.watchdog
            if watchdog is not None:
                # An expired timer owns termination even if its callback has
                # not run yet. A cancelled timer must also exit before return.
                if time.monotonic() < deadline:
                    watchdog.cancel()
                watchdog.join()
                self.thread.watchdog = None
            self.thread.communicator = None
            self.thread.authorized = False
            self.thread.deadline = None
            self.thread.drain = None
        with self.queue.enqueue_lock:
            if drain is not None and drain.done():
                return drain.result()
            self.mutated |= action != "drain"
            if self._record_executor_failure(worker):
                return self._finish_command()
            if action == "drain":
                self.queue.standby_gate = "DRAINED"
            return self._finish_command()
