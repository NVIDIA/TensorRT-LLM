# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Executor-side abstractions the disagg coordinator depends on.

The coordinator never holds the executor. It reaches executor-owned
behavior only through these Protocols; ``PyExecutor`` implements them with
thin adapters (see ``pyexecutor/disagg_adapter.py``).
"""

from typing import Collection, List, Optional, Protocol, Sequence

from tensorrt_llm._torch.pyexecutor.llm_request import LlmRequest, LlmResponse


class ExecutorEffects(Protocol):
    """Executor-owned side effects the coordinator may trigger.

    These seven are the complete set; adding one is a design decision, not
    a convenience (the seventh, ``restart_for_bad_verdict``: the unified KV
    pool's send gate).
    """

    def terminate_request(self, request: LlmRequest) -> None:
        """Release the request's resources and routing; the executor decides
        whether PP termination consensus applies."""
        ...

    def stage_transfer_response(
        self,
        request_id: int,
        response: LlmResponse,
        terminate_after_publish: Optional[LlmRequest],
    ) -> None:
        """Queue a response for the executor's rank-synchronized flush.

        ``terminate_after_publish`` names a request that must be terminated
        only after that flush has published the response.
        """
        ...

    def fail_requests(
        self,
        error_msg: str,
        requests: List[LlmRequest],
        *,
        charge_budget: bool,
    ) -> None:
        """Fail requests through the executor's error path."""
        ...

    def fail_fatal(self, error_msg: str) -> None:
        """Mark the executor fatal and fail every active request.

        Called only after a world-wide collective agreed on the failure, so
        the executor takes its collective-aligned fatal path on every rank.
        """
        ...

    def prepare_gen_resources(self, requests: List[LlmRequest]) -> None:
        """Prepare the executor's resource managers (KV, spec, draft KV) for
        gen-init requests that are about to start their KV receive."""
        ...

    def revert_ctx_alloc(self, requests: List[LlmRequest]) -> None:
        """Give back the KV that scheduler V2 grew for gen-init requests that
        were scheduled but not admitted this iteration."""
        ...

    def restart_for_bad_verdict(self, request: LlmRequest, reason: str) -> None:
        """The unified KV pool's landed-after-H2D mode: a finished context
        request the send gate held for its prefix load's read-back verdict,
        now bad, recomputes from its prompt instead of failing."""
        ...


class ActiveRequestRegistry(Protocol):
    """The executor's request bookkeeping, as the coordinator may touch it.

    ``remove`` is the only mutation. Callers must re-read on every use: the
    executor may rebind its list.
    """

    def active_requests(self) -> Sequence[LlmRequest]:
        """Live read-only view of the active requests, for scans."""
        ...

    def contains(self, request: LlmRequest) -> bool: ...

    def remove(self, request: LlmRequest) -> None:
        """Drop a request whose transfer released it; it is no longer active."""
        ...

    def canceled_request_ids(self) -> Collection[int]: ...
