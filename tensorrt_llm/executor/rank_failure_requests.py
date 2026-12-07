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
"""Requests that a rank failure ends under Wide-EP fault tolerance: their error and their resubmission."""

import copy
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from ..bindings import executor as tllm
from .utils import RequestError, is_llm_response

if TYPE_CHECKING:
    from .._torch.pyexecutor.llm_request import LlmResponse
    from .base_worker import BaseWorker
    from .request import GenerationRequest

# The error code that the serving frontends answer a RankFailureError with.
RANK_FAILURE_CODE = "rank_failure"


class RankFailureError(RequestError):
    """Error of a request that a Wide-EP rank failure ended, safe to retry.

    Args:
        message: The error message.
        resubmit: Whether running the request again can succeed before a replacement joins.
            False for a request that fails the same way until then.
    """

    def __init__(
        self,
        message: str = "A rank failure ended the request; sending it again can succeed",
        resubmit: bool = True,
    ):
        super().__init__(message)
        self.resubmit = resubmit


def can_continue(request: "GenerationRequest") -> bool:
    """Return whether a continuation can finish ``request`` after the client received output.

    A continuation is a new request whose prompt is the prompt plus the tokens the client
    received. That holds a streaming request with one sequence; it does not hold the state of
    beams, grammars or logits processors, the cumulative log probability that logprobs report
    (a continuation's restarts at 0 and replaces the client's), the perf metrics (a
    continuation's time only the continuation and replace the client's), prompt outputs, or
    multimodal and disaggregated inputs.
    """
    params = request.sampling_params
    return (
        request.streaming
        and params.n == 1
        and params.best_of == 1
        and not params.use_beam_search
        and not params._decoder_output_token_prefix
        and params.guided_decoding is None
        and params.logits_processor is None
        and params.logprobs is None
        and params.prompt_logprobs is None
        and not params.return_context_logits
        and not params.return_generation_logits
        and not params.return_routed_experts
        and not params.return_perf_metrics
        and not params.additional_model_outputs
        and request.disaggregated_params is None
        and request.multimodal_params is None
    )


@dataclass
class _TrackedRequest:
    request: "GenerationRequest"
    # The multimodal params with their multimodal input, which the first enqueue sets to None.
    multimodal: tuple | None
    # Whether a continuation can finish the request once the client received output.
    continues: bool
    # The results of the responses sent to the client, as the executor serialized them.
    streamed: list[Any] = field(default_factory=list)
    # Whether the request was resubmitted under its own request id, so it is not resubmitted again.
    kept_id: bool = False


class RankFailureRequests:
    """Resubmit the requests that a rank failure ended, from the output the client already has.

    The worker tracks a request from its submit until its final response, a cancel or a failed
    enqueue, and keeps the results it sent to the client. A request without a response runs again
    as it was submitted. A request that the client received output of runs as a continuation (see
    :func:`can_continue`): its prompt is the prompt plus the tokens sent, so the client receives
    only new tokens, appended to the ones it has. Any other request stops being tracked at its
    first response, and its RankFailureError reaches the client. A resubmitted request stays
    tracked under its new request id, so each later rank failure resubmits it again; one that keeps
    its request id is resubmitted once, and its next RankFailureError reaches the client and
    cancels the resubmit. The
    RankFailureError of a request that already has its final response, or of a request id that a
    resubmit replaced, does not reach the client either.
    """

    def __init__(self, worker: "BaseWorker"):
        self._worker = worker
        self._tracked: dict[int, _TrackedRequest] = {}

    def add(self, client_id: int, request: "GenerationRequest") -> None:
        """Start tracking a request. Call it before the first enqueue, which may answer at once."""
        params = request.multimodal_params
        multimodal = None if params is None else (params, params.multimodal_input)
        self._tracked[client_id] = _TrackedRequest(request, multimodal, can_continue(request))

    def stop_tracking(self, client_id: int) -> None:
        """Stop tracking a request that was cancelled or was never enqueued."""
        self._tracked.pop(client_id, None)

    def record_sent(self, response: Any) -> None:
        """Record a response that the worker sent to the client.

        The request stops being tracked at its final response, an error, or its first response if
        it cannot continue.
        """
        tracked = self._tracked.get(response.client_id)
        if tracked is None:
            return
        if (
            not tracked.continues
            or not is_llm_response(response)
            or response.has_error()
            or response.result.is_final
        ):
            # A client cancel on another thread may have stopped tracking it since the lookup.
            self._tracked.pop(response.client_id, None)
            return
        tracked.streamed.append(response.result._result)

    def withhold_error(self, response: "LlmResponse") -> bool:
        """Return whether the client must not receive ``response``, an error response.

        A RankFailureError is withheld if its request already has its final response, if a
        resubmit replaced its request id, or if the request is resubmitted here. Rank 0 fails the
        requests that were outstanding when it read them, so a request may get its final response
        before its error, and a later rank failure may fail a request id again that a resubmit
        replaced. The worker handles a request's responses in order, so that final response has
        removed the request's result by the time the error arrives.

        A request resubmitted under its own request id may be resubmitted between a later change's
        request gather and its commit, which then counts it as lost although it waits in rank 0's
        queue. So its next RankFailureError, which reaches the client, also cancels it, and the
        worker drops the responses the resubmit still sends.
        """
        if not isinstance(response.error_msg, RankFailureError):
            return False
        if self._withhold_rank_failure(response):
            return True
        tracked = self._tracked.pop(response.client_id, None)
        if tracked is not None and tracked.kept_id:
            self._worker._refused_client_ids.add(response.client_id)
            self._worker.abort_request(response.client_id)
        return False

    def _withhold_rank_failure(self, response: "LlmResponse") -> bool:
        """Withhold ``response``, a RankFailureError, and resubmit its request if it can run again."""
        client_id = response.client_id
        error = response.error_msg
        if client_id not in self._worker._results:
            return True
        request_id = self._worker._client_id_to_request_id.get(client_id)
        if request_id is not None and response.request_id != request_id:
            return True
        if not error.resubmit:
            return False
        tracked = self._tracked.get(client_id)
        if tracked is None or tracked.kept_id:
            return False
        if tracked.streamed:
            request = _continuation(tracked)
        else:
            request = tracked.request
            # Restore the multimodal input that the first enqueue cleared.
            if tracked.multimodal is not None:
                request.multimodal_params, multimodal_input = tracked.multimodal
                request.multimodal_params.multimodal_input = multimodal_input
        # A request that ends before the submit stored its request id fails, since the submit
        # would replace the resubmitted request's id.
        if not self._worker.resubmit(client_id, request):
            return False
        # A client cancel may run during the resubmit. abort_request stops tracking the request,
        # then reads its request id. If it read the id before the store above, it cancelled only the
        # old request and the request is no longer tracked, so cancel the new one here. If it reads
        # the id later, it cancels the new request itself.
        cancelled = client_id not in self._tracked
        if self._worker._client_id_to_request_id[client_id] == response.request_id:
            # A request that keeps its request id (a disaggregated one) cannot be told apart from
            # the request it replaced, so it is resubmitted once.
            tracked.kept_id = True
        else:
            # The resubmitted request's prompt holds the tokens sent so far.
            tracked.request = request
            tracked.streamed = []
        if cancelled:
            self._worker.abort_request(client_id)
        return True


def _continuation(tracked: _TrackedRequest) -> "GenerationRequest":
    """Return the request that generates what ``tracked``'s client has not received yet."""
    sent = []
    for result in tracked.streamed:
        if isinstance(result, bytes):
            result = tllm.deserialize_result(result)
        sent.extend(result.output_token_ids[0])
    request = tracked.request
    params = copy.copy(request.sampling_params)
    if params.max_tokens is not None:
        # A request that got all its tokens got its final response with them, so tokens remain.
        params.max_tokens -= len(sent)
    if params.min_tokens is not None:
        params.min_tokens = max(params.min_tokens - len(sent), 0)
    continuation = copy.copy(request)
    continuation.prompt_token_ids = [*request.prompt_token_ids, *sent]
    continuation.sampling_params = params
    return continuation
