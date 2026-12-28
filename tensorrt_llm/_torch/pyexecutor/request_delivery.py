# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import threading
import time
from collections.abc import Callable, Iterable
from typing import TYPE_CHECKING

from ...executor.packed_postproc import PackedPostprocBucket
from .llm_request import LlmResponse

if TYPE_CHECKING:
    from ray.actor import ActorHandle

__all__ = ["RankZeroIOGate", "ResponseChannel", "mark_shutdown"]

# Bound on the ended keys kept for groups whose sequences retire on another rank.
_MAX_ENDED_KEYS = 1 << 16


class RankZeroIOGate:
    """Defer worker I/O during a launch. A missed notification must only cost one deadline."""

    def __init__(self, timeout_ms: int) -> None:
        """Limit one launch window to ``timeout_ms`` milliseconds."""
        self._timeout_s = timeout_ms / 1000
        self._condition = threading.Condition()
        self._deadline = 0.0
        self._stopped = False

    def defer(self) -> None:
        """Start one bounded launch window unless shutdown has started."""
        with self._condition:
            if not self._stopped:
                self._deadline = time.monotonic() + self._timeout_s

    def resume(self, *, shutdown: bool = False) -> None:
        """Wake intake and delivery. Set ``shutdown`` to prevent future waits."""
        with self._condition:
            self._stopped |= shutdown
            self._deadline = 0.0
            self._condition.notify_all()

    def wait(self) -> None:
        """Let an early wakeup through. Never wait again for a subsequent launch."""
        with self._condition:
            remaining = self._deadline - time.monotonic()
            if remaining > 0:
                self._condition.wait(remaining)


class ResponseChannel:
    """Local responses waiting for pickup and the condition their waiters sleep on."""

    def __init__(self) -> None:
        self.response_lock = threading.Lock()
        self.response_cv = threading.Condition(self.response_lock)
        self.responses: dict[int, list[LlmResponse]] = {}
        self.result_wait_queues: dict[int, ActorHandle | None] = {}
        # Keys whose error ended their client result, with that result's client
        # id, oldest first.
        self._ended: dict[int, int | None] = {}
        self._closed = False
        # Only a worker with one await_any consumer can receive mixed packed batches.
        self.ordered_postproc = False
        self._notified = False

    def notify_any(self) -> None:
        """Wake the response publisher for work queued outside the generation engine."""
        with self.response_cv:
            self._notified = True
            self.response_cv.notify_all()

    def close(self) -> None:
        """Reject future publications while keeping responses already stored for readers."""
        with self.response_cv:
            self._closed = True

    def register(self, request_ids: Iterable[int], result_wait_queue: ActorHandle) -> None:
        """Forward the requests' future responses to a Ray result wait queue.

        Register each request before publishing it to the consumer.
        The request queue orders this write before the lookup in ``route``.

        Args:
            request_ids: The requests whose responses the queue receives.
            result_wait_queue: The Ray actor that ``publish`` hands each response to.
        """
        for request_id in request_ids:
            self.result_wait_queues[request_id] = result_wait_queue

    def release(self, request_id: int) -> None:
        """Stop forwarding a finished request's responses.

        Args:
            request_id: The request; an unregistered id is ignored.
        """
        self.result_wait_queues.pop(request_id, None)

    def retire(self, key: int) -> None:
        """Accept responses under ``key`` again once every sequence of its group retired.

        Args:
            key: The group's parent request id; a key without an error is ignored.
        """
        with self.response_cv:
            self._ended.pop(key, None)

    def clear(self) -> None:
        """Drop every stored response, every registered queue and every ended key."""
        with self.response_cv:
            self.responses.clear()
            self.result_wait_queues.clear()
            self._ended.clear()

    def publish(self, responses: Iterable[tuple[int, LlmResponse]]) -> None:
        """Store responses for pickup, forward them to registered queues and wake the waiters.

        Args:
            responses: ``(request_id, response)`` pairs, in delivery order.
        """
        self.deliver(self.route(responses))

    def route(
        self, responses: Iterable[tuple[int, LlmResponse]]
    ) -> list[tuple[int, LlmResponse, ActorHandle | None]]:
        """Pair each response with its request's current result wait queue.

        A response delivered later keeps this queue even after its request is released.

        Args:
            responses: ``(request_id, response)`` pairs, in delivery order.

        Returns:
            ``(request_id, response, queue)`` triples for ``deliver``.
        """
        routed = []
        for req_id, resp in responses:
            # Local pickup and Ray forwarding use the same parent ID for all sequences.
            key = resp.request_id if type(resp) is LlmResponse else req_id
            routed.append((key, resp, self.result_wait_queues.get(key)))
        return routed

    def _ordered_responses(
        self, routed: Iterable[tuple[int, LlmResponse, ActorHandle | None]]
    ) -> Iterable[tuple[int, LlmResponse, ActorHandle | None]]:
        for key, response, queue in routed:
            # A group can end earlier in this same drain. Check each member against
            # the closed keys before forwarding any more tokens from that group.
            if (
                self._ended
                and isinstance(response, PackedPostprocBucket)
                and response.touches_ended_group(self._ended)
            ):
                for item in response.delivery.responses():
                    yield item.request_id, item, None
            else:
                yield key, response, queue

    def deliver(self, routed: Iterable[tuple[int, LlmResponse, ActorHandle | None]]) -> None:
        """Store routed responses for pickup, forward them to their queues and wake the waiters.

        Args:
            routed: Triples from ``route``, in delivery order.
        """
        with self.response_cv:
            if self._closed:
                return
            if self.ordered_postproc:
                routed = self._ordered_responses(routed)
            for key, resp, result_wait_queue in routed:
                # A sequence group's responses all carry its parent's id; one
                # bucket keeps them in delivery order, ahead of its error. That
                # error ends the client's result, so no token of that client
                # follows it, even after a reader took the error, until
                # ``retire``. A later request reusing the key reopens it.
                if type(resp) is LlmResponse:
                    if resp.ends_sequence_group:
                        self._ended.pop(key, None)
                        self._ended[key] = resp.client_id
                        if len(self._ended) > _MAX_ENDED_KEYS:
                            del self._ended[next(iter(self._ended))]
                    elif key in self._ended and not resp.has_error():
                        if self._ended[key] == resp.client_id:
                            continue
                        del self._ended[key]
                # A packed update and an ordinary final must share one FIFO.
                self.responses.setdefault(-1 if self.ordered_postproc else key, []).append(resp)
                if type(resp) is LlmResponse and result_wait_queue is not None:
                    result_wait_queue.put_response.remote(resp.client_id, resp)
            self.response_cv.notify_all()

    def await_any(
        self, timeout: float | None, *, is_shutdown: Callable[[], bool]
    ) -> list[LlmResponse]:
        """Wait for any response, then take every stored response.

        Args:
            timeout: Seconds to wait; None waits until a response arrives or shutdown.
            is_shutdown: Whether the executor has shut down, which ends the wait early.

        Returns:
            Every stored response, or an empty list on timeout or shutdown.
        """

        def any_responses_ready() -> bool:
            return bool(self.responses) or self._notified or is_shutdown()

        responses = []
        with self.response_cv:
            self.response_cv.wait_for(any_responses_ready, timeout=timeout)
            self._notified = False
            for response in self.responses.values():
                responses += response
            self.responses = {}

        return responses

    def await_single(
        self,
        request_id: int,
        timeout: float | None,
        *,
        is_shutdown: Callable[[], bool],
        read_error: Callable[[], BaseException | None],
        mark_error_delivered: Callable[[BaseException], None],
    ) -> list[LlmResponse]:
        """Wait for one request's responses and take them.

        Args:
            request_id: The request.
            timeout: Seconds to wait; None waits until a response arrives or shutdown.
            is_shutdown: Whether the executor has shut down, which ends the wait early.
            read_error: The executor's terminal error, if any. It can be known
                before the loop ends.
            mark_error_delivered: Called with that error once it is raised to this caller.

        Returns:
            The request's stored responses, or an empty list on timeout.

        Raises:
            RuntimeError: The executor shut down before the request had a response.
        """
        if self.ordered_postproc:
            raise RuntimeError("Ordered postprocessing requires await_any()")
        with self.response_cv:

            def key_has_response() -> bool:
                # Wake on shutdown too so that an event-loop crash
                # cannot trap callers here forever (nvbug 6038228).
                return request_id in self.responses or is_shutdown()

            self.response_cv.wait_for(key_has_response, timeout=timeout)
            if request_id in self.responses:
                return self.responses.pop(request_id)
            if is_shutdown():
                # The event-loop thread terminated before producing a
                # response for this request. Re-raise the original
                # exception (if any) so callers see a meaningful error
                # instead of hanging here or hitting a KeyError below.
                error = read_error()
                if error is not None:
                    # The caller is about to see the original exception, so
                    # the crash is reportable without killing the world.
                    mark_error_delivered(error)
                    raise RuntimeError(f"Event loop terminated with error: {error}") from error
                raise RuntimeError(
                    f"Event loop shut down before a response was received for request {request_id}."
                )
            # Timed out without shutdown: return [] like the other timeouts.
            return []


def mark_shutdown(executor, channel: ResponseChannel | None) -> None:
    """Set ``executor.is_shutdown`` and wake every waiter of its response channel.

    The waiters (``ResponseChannel.await_any`` and ``await_single``) wait for a
    response or for shutdown, and an empty response batch is not delivered, so
    whatever shuts an executor down wakes them itself. The flag is set under the
    response condition, then every waiter is woken: one woken alone may be
    waiting for another request. Also wake the I/O gate immediately, before
    the executor drains outstanding work.

    Args:
        executor: The executor whose ``is_shutdown`` is set.
        channel: Its response channel, or None if initialization stopped before channel creation.
    """
    if (gate := getattr(executor, "_r0_io_gate", None)) is not None:
        gate.resume(shutdown=True)
    if channel is None:
        executor.is_shutdown = True
        return
    with channel.response_cv:
        executor.is_shutdown = True
        channel.response_cv.notify_all()
