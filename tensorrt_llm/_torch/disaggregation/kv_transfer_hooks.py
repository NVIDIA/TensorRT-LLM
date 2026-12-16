# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Select KV transfer hooks once, before the transceiver methods are bound."""

from __future__ import annotations

from collections.abc import Callable
from functools import wraps
from typing import TYPE_CHECKING, Any, Literal, TypeVar, cast

from tensorrt_llm._profiler import custom_region_enabled

if TYPE_CHECKING:
    from tensorrt_llm._torch.pyexecutor.llm_request import LlmRequest

    from .kv_cache_transceiver import CtxTransferStatus, GenTransferStatus, KvCacheTransceiver

    _Submit = Callable[[KvCacheTransceiver, LlmRequest], None]
    _ContextPoll = Callable[[KvCacheTransceiver, int | None, bool], CtxTransferStatus]
    _GenerationPoll = Callable[[KvCacheTransceiver, int | None], GenTransferStatus]
    _Cancel = Callable[[KvCacheTransceiver, LlmRequest], bool]
    _Reap = Callable[[KvCacheTransceiver], bool]
    _Shutdown = Callable[[KvCacheTransceiver], None]

_Method = TypeVar("_Method", bound=Callable[..., Any])


def _selected(hook: Callable[..., Any]) -> Callable[[_Method], _Method]:
    """Keep the exact signature and skip all dispatch when KV tracing is off."""

    def decorate(method: _Method) -> _Method:
        if not custom_region_enabled("kv"):
            return method
        return cast(_Method, wraps(method)(hook(method)))

    return decorate


def submit(
    direction: Literal["send", "recv"], *, synchronous: bool = False
) -> Callable[[_Method], _Method]:
    """Check the active window before binding a transport callback."""

    @_selected
    def decorate(method: _Submit) -> _Submit:
        def observe(self: KvCacheTransceiver, req: LlmRequest) -> None:
            profiler = self._kv_profiler
            if profiler is None or not profiler.observation_active():
                return method(self, req)
            return profiler.submit(req, direction, method.__get__(self), synchronous=synchronous)

        return observe

    return decorate


@_selected
def context_poll(method: _ContextPoll) -> _ContextPoll:
    """Publish the owner's result after a successful poll."""

    def observe(
        self: KvCacheTransceiver, at_least_request_num: int | None, mark_complete: bool = False
    ) -> CtxTransferStatus:
        result = method(self, at_least_request_num, mark_complete)
        if self._kv_profiler is not None:
            self._kv_profiler.context_polled(result)
        return result

    return observe


@_selected
def generation_poll(method: _GenerationPoll) -> _GenerationPoll:
    """Recover earlier retirements if a later receive raises."""

    def observe(self: KvCacheTransceiver, at_least_request_num: int | None) -> GenTransferStatus:
        try:
            result = method(self, at_least_request_num)
        except BaseException:
            if self._kv_profiler is not None:
                self._kv_profiler.generation_poll_failed()
            raise
        if self._kv_profiler is not None:
            self._kv_profiler.generation_polled(result)
        return result

    return observe


@_selected
def cancel(method: _Cancel) -> _Cancel:
    """Preserve the distinction between accepting cancellation and retiring a transfer."""

    def observe(self: KvCacheTransceiver, req: LlmRequest) -> bool:
        cancelled = method(self, req)
        if self._kv_profiler is not None:
            self._kv_profiler.cancellation_result(req, cancelled)
        return cancelled

    return observe


@_selected
def reap(method: _Reap) -> _Reap:
    """Check for a window change even if no receive retired."""

    def observe(self: KvCacheTransceiver) -> bool:
        retired = method(self)
        if self._kv_profiler is not None:
            self._kv_profiler.sync_receives_reaped(retired)
        return retired

    return observe


@_selected
def shutdown(method: _Shutdown) -> _Shutdown:
    """Close observations only after the owner finishes shutdown."""

    def observe(self: KvCacheTransceiver) -> None:
        method(self)
        if self._kv_profiler is not None:
            self._kv_profiler.shutdown_complete()

    return observe
