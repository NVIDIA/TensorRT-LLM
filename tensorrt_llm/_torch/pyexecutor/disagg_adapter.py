# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""PyExecutor implementations of the disagg orchestration interfaces."""

from typing import TYPE_CHECKING, Collection, List, Optional, Sequence

from ..disaggregation.orchestration.interfaces import ActiveRequestRegistry, ExecutorEffects
from .llm_request import LlmRequest, LlmResponse
from .request_delivery import mark_shutdown

if TYPE_CHECKING:
    from .py_executor import PyExecutor


class PyExecutorEffects(ExecutorEffects):
    def __init__(self, executor: "PyExecutor") -> None:
        self._executor = executor

    def terminate_request(self, request: LlmRequest) -> None:
        self._executor._terminate_request(request)

    def stage_transfer_response(
        self, request_id: int, response: LlmResponse, terminate_after_publish: Optional[LlmRequest]
    ) -> None:
        self._executor._pending_transfer_responses.append((request_id, response))
        if terminate_after_publish is not None:
            self._executor._pending_response_terminations.append(terminate_after_publish)

    def fail_requests(
        self, error_msg: str, requests: List[LlmRequest], *, charge_budget: bool
    ) -> None:
        self._executor._handle_errors(
            error_msg=error_msg, requests=requests, charge_budget=charge_budget
        )

    def fail_fatal(self, error_msg: str) -> None:
        executor = self._executor
        executor._fatal_error = RuntimeError(f"Fatal error: {error_msg}")
        # Wake the response waiters, after the error they will raise is set.
        mark_shutdown(executor, getattr(executor, "_response_channel", None))
        executor._handle_errors(
            error_msg, requests=None, charge_budget=False, fatal_is_collective_aligned=True
        )

    def prepare_gen_resources(self, requests: List[LlmRequest]) -> None:
        self._executor._prepare_disagg_gen_resources(requests)

    def revert_ctx_alloc(self, requests: List[LlmRequest]) -> None:
        self._executor._revert_ctx_alloc(requests)


class PyExecutorRequestRegistry(ActiveRequestRegistry):
    def __init__(self, executor: "PyExecutor") -> None:
        self._executor = executor

    def active_requests(self) -> Sequence[LlmRequest]:
        return self._executor.active_requests

    def contains(self, request: LlmRequest) -> bool:
        return request in self._executor.active_requests

    def remove(self, request: LlmRequest) -> None:
        self._executor.active_requests.remove(request)

    def canceled_request_ids(self) -> Collection[int]:
        return self._executor.canceled_req_ids

    def has_queued_requests(self) -> bool:
        # A resource governor request waits on its own queue until the next loop
        # head drains it, whatever the fetch takes. Its put ends a later wait, but
        # one that came before the wait shows only here.
        if self._executor._resource_governor_work_pending():
            return True
        # With a control request pending, the fetch takes no new request: under
        # attention DP it may take nothing, and otherwise only cancellations.
        if self._executor.control_requests:
            return False
        # Requests that came behind a control request wait in request_accumulated
        # once it fires; the next fetch takes them, and no put rings for them.
        if self._executor.request_accumulated:
            return True
        # Read on every idle pass, so without the queue's lock: a put that races
        # the read shows on the next pass.
        return self._executor.executor_request_queue.request_queue_size_snapshot() > 0

    def holds_drain_cancellations(self) -> bool:
        return self._executor._holds_drain_cancellations()

    def holds_encoder_steps(self) -> bool:
        return bool(getattr(self._executor, "pending_encoder_steps", None))
