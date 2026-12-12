# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Stateful fake of the executor side of the coordinator's interfaces.

Records what the coordinator asked the executor to do, in order, so tests can
assert on requested effects and their ordering. A recorded termination is a
teardown request; this fake does not model the executor's outstanding owners.
"""

from typing import Collection, List, Optional, Sequence, Tuple

from tensorrt_llm._torch.disaggregation.orchestration.interfaces import (
    ActiveRequestRegistry,
    ExecutorEffects,
)
from tensorrt_llm._torch.pyexecutor.llm_request import LlmRequest, LlmResponse


class FakeExecutorEffects(ExecutorEffects):
    def __init__(self) -> None:
        self.terminated: List[LlmRequest] = []
        # (request_id, response, request to terminate after publish or None)
        self.staged_responses: List[Tuple[int, LlmResponse, Optional[LlmRequest]]] = []
        # (error_msg, requests, charge_budget)
        self.failed: List[Tuple[str, List[LlmRequest], bool]] = []
        # Messages of collective-aligned fatal failures.
        self.fatal: List[str] = []
        # Batches of gen-init requests whose executor resources were prepared.
        self.prepared: List[List[LlmRequest]] = []
        # Batches of deferred gen-init requests whose V2 KV growth was reverted.
        self.reverted: List[List[LlmRequest]] = []
        # Interleaved history of every effect, for relative-order assertions.
        self.history: List[Tuple[str, object]] = []
        # Optional exception raised from fail_requests, to model a fatal error.
        self.fail_raises: Optional[BaseException] = None

    def terminate_request(self, request: LlmRequest) -> None:
        self.terminated.append(request)
        self.history.append(("terminate", request))

    def stage_transfer_response(
        self,
        request_id: int,
        response: LlmResponse,
        terminate_after_publish: Optional[LlmRequest],
    ) -> None:
        self.staged_responses.append((request_id, response, terminate_after_publish))
        self.history.append(("stage", request_id))

    def fail_requests(
        self, error_msg: str, requests: List[LlmRequest], *, charge_budget: bool
    ) -> None:
        self.failed.append((error_msg, list(requests), charge_budget))
        self.history.append(("fail", error_msg))
        if self.fail_raises is not None:
            raise self.fail_raises

    def fail_fatal(self, error_msg: str) -> None:
        self.fatal.append(error_msg)
        self.history.append(("fatal", error_msg))

    def prepare_gen_resources(self, requests: List[LlmRequest]) -> None:
        self.prepared.append(list(requests))
        self.history.append(("prepare", list(requests)))

    def revert_ctx_alloc(self, requests: List[LlmRequest]) -> None:
        self.reverted.append(list(requests))
        self.history.append(("revert", list(requests)))


class FakeRequestRegistry(ActiveRequestRegistry):
    """Registry over a caller-owned active list, read live on every call."""

    def __init__(
        self, active_requests: List[LlmRequest], canceled_request_ids=(), queued: bool = False
    ) -> None:
        self.active = active_requests
        self.canceled = list(canceled_request_ids)
        self.queued = queued
        self.held_drain_cancellations = False
        self.held_encoder_steps = False
        self.removed: List[LlmRequest] = []

    def active_requests(self) -> Sequence[LlmRequest]:
        return tuple(self.active)

    def contains(self, request: LlmRequest) -> bool:
        return request in self.active

    def remove(self, request: LlmRequest) -> None:
        self.active.remove(request)
        self.removed.append(request)

    def canceled_request_ids(self) -> Collection[int]:
        return self.canceled

    def has_queued_requests(self) -> bool:
        return self.queued

    def holds_drain_cancellations(self) -> bool:
        return self.held_drain_cancellations

    def holds_encoder_steps(self) -> bool:
        return self.held_encoder_steps
