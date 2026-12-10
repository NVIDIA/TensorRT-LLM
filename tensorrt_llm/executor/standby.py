# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Revision-fenced control of a single live MPI worker group."""

import copy
import json
import os
import secrets
import threading
import time
import uuid
from concurrent.futures import Future
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .._torch.pyexecutor.executor_request_queue import ExecutorRequestQueue
    from .base_worker import BaseWorker


class StandbyConflictError(RuntimeError):
    """Instance identity, revision, command, or phase did not match."""


class StandbyDisabledError(RuntimeError):
    """The process did not opt into topology switching."""


class StandbyAdmissionError(RuntimeError):
    """The managed worker is temporarily closed to public requests."""


ADMISSION_CLOSED = "Standby has closed public request admission."
ADMISSION_FAILED = "Standby instance failed."
_ALLOWED_PHASES = {
    "bind": {"SERVING", "RUNTIME_READY", "PARKED"},
    "drain": {"SERVING", "RUNTIME_READY", "DRAINING"},
    "cancel_drain": {"SERVING", "DRAINED", "DRAINING"},
    "sleep": {"DRAINED"},
    "wake": {"PARKED"},
    "probe": {"RUNTIME_READY"},
    "activate": {"RUNTIME_READY"},
    "finish": {"SERVING", "PARKED", "RUNTIME_READY"},
}
STANDBY_ACTIONS = frozenset(_ALLOWED_PHASES)


def _command_parameters(action: str, payload: dict) -> tuple[float, list[str] | None]:
    from ..llmapi.llm_args import ExecutorMemoryType

    if action not in STANDBY_ACTIONS:
        raise ValueError("Unknown standby action.")
    ids = ("expected_instance_id", "group_revision", "operation_id", "command_id")
    allowed = set(ids)
    if action in {"sleep", "wake"}:
        allowed.add("tags")
    if action in {"drain", "probe", "sleep", "wake"}:
        allowed.add("timeout_seconds")
    if payload.keys() - allowed:
        raise ValueError("Unexpected standby command fields.")
    if any(
        not isinstance(payload.get(k), str) or not 0 < len(payload[k]) <= 128
        for k in ("expected_instance_id", "operation_id", "command_id")
    ):
        raise ValueError("Instance, operation and command IDs must be nonempty strings.")
    revision = payload.get("group_revision")
    if type(revision) is not int or not 0 < revision < 2**64:
        raise ValueError("group_revision must be a positive integer.")
    timeout = payload.get("timeout_seconds", 60.0)
    if type(timeout) not in (int, float) or not 0 < timeout <= 3600:
        raise ValueError("timeout_seconds must be between 0 (exclusive) and 3600.")
    tags = payload.get("tags")
    if tags is not None:
        if not isinstance(tags, list) or not tags:
            raise ValueError("tags must be a nonempty list.")
        tags = [ExecutorMemoryType(tag).value for tag in tags]
        if any(tag.startswith("_no_capture") for tag in tags):
            raise ValueError("Initialization-only memory tags cannot be selected.")
    if action == "sleep" and tags is None:
        tags = [t.value for t in ExecutorMemoryType if not t.value.startswith("_no_capture")]
    return timeout, tags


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
        self.closed = role == "standby"
        self.phase = "RUNTIME_READY" if self.closed else "SERVING"
        self.restore_phase = self.phase
        self.probed = False
        self.validation = None
        profile = os.getenv("TRTLLM_STANDBY_PROBE")
        if profile:
            from .checkpoint import GenerationValidation

            self.validation = GenerationValidation.model_validate_json(profile)
        self.permit: str | None = None
        self.probe_secret: str | None = None
        self.probe_deadline = 0.0
        self.active_command: str | None = None
        self.drain: Future | None = None
        self.remaining: int | None = None
        self.last_error: str | None = None
        self.mutated = False
        self.history: dict[str, tuple[str, dict]] = {}
        self.current_key = ""
        self.thread = threading.local()
        self.backup: dict[str, int] = {}

    def snapshot(self) -> dict:
        """Read while holding enqueue_lock."""
        memory = self.queue.admission_state.value
        phase = self.phase
        if self.phase != "FAILED" and not self.bound and memory != "running":
            phase = memory.upper()
        return {
            "instance_id": self.instance_id,
            "group_revision": self.revision,
            "launch_id": self.launch_id,
            "operation_id": self.operation,
            "bound": self.bound,
            "phase": "FAILED" if memory == "failed" else phase,
            "memory_state": memory,
            "parked_tags": sorted(self.queue._parked_tags),
            "admission_open": self.queue.active
            and memory == "running"
            and not self.closed
            and self.queue._checkpoint_session is None,
            "transport_ready": memory == "running" and self.phase in {"SERVING", "RUNTIME_READY"},
            "probe_required": self.validation is not None,
            "probe_passed": self.probed,
            "remaining_count": self.remaining,
            "last_error": self.last_error,
            "mutation_started": self.mutated,
            "can_cancel": self.phase in {"DRAINING", "DRAINED"} and not self.mutated,
            "active_command_id": self.active_command,
            **self.backup,
        }

    def admit(self, requests: list) -> None:
        """Consume a single private permit under the queue's enqueue lock."""
        if self.phase == "FAILED" or self.queue.admission_state.value == "failed":
            raise RuntimeError(ADMISSION_FAILED)
        if (
            len(requests) != 1
            or self.permit is None
            or time.monotonic() >= self.probe_deadline
            or getattr(requests[0], "py_checkpoint_validation_token", None) != self.permit
        ):
            raise StandbyAdmissionError(ADMISSION_CLOSED)
        self.permit = None

    def check_memory_owner(self) -> None:
        if (self.bound or self.closed) and not getattr(self.thread, "authorized", False):
            raise StandbyConflictError("Standby owns the runtime memory control boundary.")

    def begin_mutation(self) -> None:
        """Publish the start of potentially irreversible work before local or MPI commit."""
        with self.queue.enqueue_lock:
            self.mutated = True

    def _finish_command(self) -> dict:
        command = self.active_command
        assert command is not None
        self.active_command = None
        self.drain = None
        result = self.snapshot()
        self.history[command] = self.current_key, copy.deepcopy(result)
        return result

    def _restore_after_drain(self) -> None:
        self.phase = self.restore_phase
        self.closed = self.phase != "SERVING"
        self.remaining = None

    def _complete_probe(self, payload: dict) -> dict:
        if (
            payload.get("command_id") != self.active_command
            or self.probe_secret is None
            or payload.get("secret") != self.probe_secret
        ):
            raise StandbyConflictError("Stale standby probe completion.")
        self.probed = (
            self.permit is None
            and time.monotonic() < self.probe_deadline
            and self.validation is not None
            and payload.get("output_ids") == self.validation.expected_token_ids
        )
        self.permit = self.probe_secret = None
        self.last_error = None if self.probed else "Private inference probe failed."
        return self._finish_command()

    def _record_executor_failure(self, worker: "BaseWorker") -> bool:
        error = getattr(worker.engine, "execution_error", None)
        if self.queue.active and error is None:
            return False
        self.phase, self.closed = "FAILED", True
        self.last_error = str(error) if error is not None else "Executor has shut down."
        return True

    def execute(self, worker: "BaseWorker", action: str, payload: dict) -> dict:
        with self.queue.enqueue_lock:
            if self._record_executor_failure(worker):
                if action == "status":
                    return self.snapshot()
                raise StandbyConflictError(self.last_error)
            if action == "_complete_probe":
                return self._complete_probe(payload)
            if self.probe_secret is not None and time.monotonic() >= self.probe_deadline:
                self.permit = self.probe_secret = None
                self.last_error = "Private inference probe timed out."
                self._finish_command()
            if action == "status":
                return self.snapshot()
            timeout, tags = _command_parameters(action, payload)
            revision = payload["group_revision"]
            if payload["expected_instance_id"] != self.instance_id:
                raise StandbyConflictError("Stale worker instance identity.")
            op, cmd = payload["operation_id"], payload["command_id"]
            canonical = dict(payload)
            if "timeout_seconds" in canonical:
                canonical["timeout_seconds"] = float(timeout)
            key = json.dumps([action, canonical], sort_keys=True, allow_nan=False)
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
                if action == "cancel_drain" and self.drain is not None and not self.mutated:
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
                    or self.queue.admission_state.value not in {"running", "parked"}
                    or self.phase == "FAILED"
                ):
                    raise StandbyConflictError("Standby revision cannot acquire this instance.")
                if self.queue.admission_state.value == "parked":
                    self.phase, self.closed = "PARKED", True
                self.probed = False
                self.operation, self.revision, self.bound = op, revision, True
                self.history.clear()
                self.restore_phase = self.phase
                self.mutated = False
            elif not self.bound or revision != self.revision or op != self.operation:
                raise StandbyConflictError("Stale standby operation or revision.")
            if self.queue.admission_state.value == "failed":
                raise StandbyConflictError("Worker memory state is failed.")
            if self.phase not in _ALLOWED_PHASES[action]:
                raise StandbyConflictError(f"Cannot {action} during {self.phase}.")
            if action == "activate" and (
                self.queue.admission_state.value != "running"
                or self.queue._parked_tags
                or (self.validation is not None and not self.probed)
            ):
                raise StandbyConflictError("Activation requires resident, validated resources.")
            if action == "cancel_drain" and self.mutated:
                raise StandbyConflictError("Cannot undo a committed memory mutation.")
            if (
                action == "finish"
                and self.phase == "RUNTIME_READY"
                and (self.last_error or self.mutated)
            ):
                raise StandbyConflictError("Unactivated target cannot release its operation.")
            if action == "probe" and self.validation is None:
                raise StandbyConflictError("No private probe is configured.")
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
                self._restore_after_drain()
                return self._finish_command()
            if action == "activate":
                self.phase, self.closed = "SERVING", False
                return self._finish_command()
            if action == "probe":
                self.probed = False
                self.probe_secret = self.permit = secrets.token_urlsafe()
                self.probe_deadline = time.monotonic() + timeout
                return {
                    **self.snapshot(),
                    "_probe_token": self.permit,
                    "_validation": self.validation.model_dump(mode="json"),
                }
            previously_mutated = self.mutated
            drain = self.drain = Future() if action == "drain" else None
            self.closed = True
            self.probed = False
            if action == "wake" and tags is None:
                tags = sorted(self.queue._parked_tags)
            self.phase = {"drain": "DRAINING", "sleep": "PARKING", "wake": "WAKING"}[action]

        try:
            self.thread.authorized = True
            self.thread.deadline = time.monotonic() + timeout
            if action == "drain":
                self.thread.drain = drain
                worker.engine.wait_standby_drain(self, timeout)
            elif action == "sleep":
                worker.sleep(tags)
            else:
                worker.wakeup(tags)
        except Exception as error:
            with self.queue.enqueue_lock:
                if drain is not None and drain.done():
                    return drain.result()
                state = self.queue.admission_state.value
                recoverable = (
                    (action == "drain" and isinstance(error, TimeoutError))
                    or (action == "sleep" and state == "running")
                    or (action == "wake" and state == "parked")
                )
                self.phase = (
                    {"drain": "DRAINING", "sleep": "DRAINED", "wake": "PARKED"}[action]
                    if recoverable
                    else "FAILED"
                )
                self.last_error = str(error)
                self._record_executor_failure(worker)
                self.mutated = previously_mutated if recoverable else True
                return self._finish_command()
        finally:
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
                self.phase = "DRAINED"
            else:
                self.phase = "PARKED" if self.queue._parked_tags else "RUNTIME_READY"
            return self._finish_command()
