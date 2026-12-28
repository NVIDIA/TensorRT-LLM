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
"""Monitor providers.

A provider reads a component that already keeps its own accounting. The
contract is deliberately narrow:

``available()``
    ``False`` when the host object cannot be found. A provider that cannot
    look must not report ``0`` -- that would make "this component holds
    nothing" indistinguishable from "we failed to measure it".
``collect()``
    Entries, each declaring its :class:`~..schema.Basis`.

Collection never raises into the caller: a diagnostic that breaks the process
it is diagnosing is worse than a missing line.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from threading import Event, RLock, local
from typing import Protocol, TypeVar, runtime_checkable

from tensorrt_llm.logger import logger

from .. import pools
from ..schema import GROUP_OF, Basis, Category, Entry, Placement, Source
from .comm import (
    EncoderStagingProvider,
    IpcMemoryProvider,
    McastAllReduceProvider,
    NcclWindowProvider,
    NixlBounceProvider,
    SymmMemProvider,
)
from .components import ComponentProvider
from .misc import (
    DeepEpProvider,
    DwdpDenseWeightsProvider,
    DwdpExpertWeightsProvider,
    DwdpPagePoolProvider,
    DwdpUnreleasedPagesProvider,
    MemoryCountersProvider,
)
from .mnnvl import MnnvlProvider
from .native import NativeMemoryProvider

__all__ = [
    "ComponentProvider",
    "DeepEpProvider",
    "DwdpDenseWeightsProvider",
    "DwdpExpertWeightsProvider",
    "DwdpPagePoolProvider",
    "DwdpUnreleasedPagesProvider",
    "EncoderStagingProvider",
    "ExecutorToken",
    "IpcMemoryProvider",
    "McastAllReduceProvider",
    "MemoryCountersProvider",
    "MnnvlProvider",
    "MonitorProvider",
    "NOT_MONITORED",
    "NativeMemoryProvider",
    "NcclWindowProvider",
    "NixlBounceProvider",
    "SymmMemProvider",
    "begin_executor",
    "building_executor",
    "clear_registered_providers",
    "collect_all",
    "current_executor",
    "default_providers",
    "end_executor",
    "executor_monitored",
    "monitor_held",
    "register_component",
    "register_provider",
    "unmonitored_executor_current",
    "unregister_providers_of",
]


@runtime_checkable
class MonitorProvider(Protocol):
    name: str
    category: Category

    def available(self) -> bool: ...

    def collect(self) -> list[Entry]: ...


@runtime_checkable
class _OwnedProvider(Protocol):
    def describes(self, component: object) -> bool: ...


_ComponentT = TypeVar("_ComponentT")
_registry_lock = RLock()


def _prune_empty_component_groups() -> None:
    """Remove empty ``ComponentProvider`` groups so standalone calls do not accumulate."""
    _registered[:] = [
        (owner, provider)
        for owner, provider in _registered
        if not (isinstance(provider, ComponentProvider) and not provider.available())
    ]


def register_component(
    provider_type: type[ComponentProvider[_ComponentT]], component: _ComponentT, device_index: int
) -> None:
    """Register an instance with its executor's provider, without extending its lifetime.

    Args:
        provider_type: :class:`ComponentProvider` subclass grouping instances of
            this kind for the active executor and device.
        component: Component instance (or lightweight size record) to track. Must
            support weak references; the caller keeps it alive.
        device_index: CUDA device ordinal holding the memory. :func:`collect_all`
            skips component groups registered on other devices.
    """
    with _registry_lock:
        if unmonitored_executor_current():
            return
        current = current_executor()
        if current is not None and current in _ending_executors:
            return
        _prune_empty_component_groups()
        for owner, provider in _registered:
            if (
                owner is current
                and type(provider) is provider_type
                and provider.device_index == device_index
            ):
                try:
                    provider.add(component)
                except TypeError:
                    logger.warning(
                        f"memory monitor: {type(component).__name__} cannot be weakly "
                        f"referenced by {provider_type.__name__}; skipping registration"
                    )
                return
        group = provider_type(device_index)
        try:
            group.add(component)
        except TypeError:
            logger.warning(
                f"memory monitor: {type(component).__name__} cannot be weakly "
                f"referenced by {provider_type.__name__}; skipping registration"
            )
            return
        _registered.append((current, group))


@runtime_checkable
class _PoolRowsProvider(Protocol):
    def collect_with_pool_rows(self) -> tuple[list[Entry], list[dict] | None]: ...


#: Providers registered by the components that allocate and own the memory,
#: paired with the executor token under which they were registered.
_registered: list[tuple[object | None, MonitorProvider]] = []

#: Why an executor gets no monitoring: the monitor follows one executor per process.
NOT_MONITORED = (
    "not monitored: another executor in this process holds the GPU memory monitor, "
    "which follows one executor per process"
)


class ExecutorToken:
    """An executor's registration with the monitor, from :func:`begin_executor`.

    ``monitored`` says whether the monitor follows this executor. Only one
    executor per process is monitored: the monitor's startup records,
    warmup baseline, device and settings describe a single executor, and a
    second executor in the same process would otherwise mix its memory into
    the first one's reports.
    """

    __slots__ = ("monitored", "_ended", "_gen")

    def __init__(self, monitored: bool, *, _gen: int = 0) -> None:
        self.monitored = monitored
        self._ended = False
        self._gen = _gen

    def __repr__(self) -> str:
        return f"ExecutorToken(monitored={self.monitored})"


#: The executor the monitor follows, from its creation to its shutdown.
_monitored: ExecutorToken | None = None
#: Monotonic generation incremented by :func:`clear_registered_providers` so
#: stale thread-local unmonitored tokens from prior test runs are ignored.
_generation: int = 0
#: Thread-local unmonitored token for the thread that called :func:`begin_executor`
#: while another executor was already monitored; never clobbers ``_monitored``
#: for other threads.
_thread_state = local()
#: Monitored tokens currently inside :func:`end_executor` mapped to their
#: completion event (so concurrent ``end_executor(token)`` callers wait until
#: teardown completes, and new registrations for ending tokens are ignored
#: rather than falling through to ``owner=None``).
_ending_executors: dict[ExecutorToken, Event] = {}


_building: ContextVar[ExecutorToken | None] = ContextVar("monitor_building_executor", default=None)


@contextmanager
def building_executor(token: ExecutorToken) -> Iterator[None]:
    """Keep registrations with this construction when other executors start concurrently."""
    previous = _building.set(token)
    try:
        yield
    finally:
        _building.reset(previous)
        if getattr(_thread_state, "unmonitored", None) is token:
            _thread_state.unmonitored = None


def _reregister_process_cached_components() -> None:
    """Re-register live process-wide cached buffers for a newly monitored executor."""
    import sys

    megamoe_mod = sys.modules.get("tensorrt_llm._torch.moe.custom_ops.cute_dsl_megamoe_custom_op")
    if megamoe_mod is None:
        return
    reregister = getattr(megamoe_mod, "reregister_megamoe_symm_caches", None)
    if callable(reregister):
        reregister()


def begin_executor() -> ExecutorToken:
    """Start a new executor's registrations; returns its token.

    The executor is monitored unless another monitored executor is still
    alive in this process; one that is not is told so once, in the log.
    Providers registered while it is being built belong to it. Pass the
    token to :func:`end_executor` at shutdown.
    """
    global _monitored
    with _registry_lock:
        token = ExecutorToken(monitored=_monitored is None, _gen=_generation)
        if token.monitored:
            _monitored = token
            _reregister_process_cached_components()
        else:
            _thread_state.unmonitored = token
    if not token.monitored:
        logger.warning(
            "memory monitor: another executor in this process is monitored, so this "
            "executor is not: it gets no out-of-memory reports, startup record or "
            "memory report of its own"
        )
    return token


def current_executor() -> ExecutorToken | None:
    """The token of the executor being built on this thread, or the monitored executor."""
    with _registry_lock:
        building = _building.get()
        if building is not None and not building._ended and building._gen == _generation:
            return building
        local_unmonitored = getattr(_thread_state, "unmonitored", None)
        if (
            local_unmonitored is not None
            and not local_unmonitored._ended
            and local_unmonitored._gen == _generation
        ):
            return local_unmonitored
        return _monitored


def executor_monitored(token: ExecutorToken | None = None) -> bool:
    """Whether the monitor follows ``token``'s executor (default: the one being built)."""
    with _registry_lock:
        if token is None:
            token = current_executor()
        return token is not None and token is _monitored


def unmonitored_executor_current() -> bool:
    """Whether the executor being built, or last built, is one the monitor does not follow.

    Its startup is not recorded, its providers are not registered and its
    creation does not suspend reporting for the monitored executor. False
    when no executor was begun, so code run outside an executor is
    monitored as before.
    """
    with _registry_lock:
        current = current_executor()
        return current is not None and current is not _monitored


def monitor_held() -> bool:
    """Whether a monitored executor is alive in this process."""
    with _registry_lock:
        return _monitored is not None


def end_executor(token: ExecutorToken) -> None:
    """Release everything the monitor holds for ``token``'s executor, at its shutdown.

    For the monitored executor: its out-of-memory reporting, its startup
    records and stack recording, its registered providers and the
    sleep-mode release state its pools had; the next executor created in
    this process is then monitored. Safe to call more than once and for an
    executor that is not monitored.
    """
    global _monitored
    # Imported here: both modules build on this package.
    from .. import tagging, triggers

    done: Event | None = None
    with _registry_lock:
        if token is not _monitored:
            token._ended = True
            if getattr(_thread_state, "unmonitored", None) is token:
                _thread_state.unmonitored = None
            return
        in_flight = _ending_executors.get(token)
        if in_flight is None:
            done = Event()
            _ending_executors[token] = done
    if in_flight is not None:
        in_flight.wait()
        return
    assert done is not None
    try:
        # Disarm first: a report still being built reads this executor's providers.
        # Outside the lock: the report threads joined here take it in default_providers().
        triggers.release_oom_reporter(owner=token)
    finally:
        try:
            from .. import claims

            claims.forget_claims_of(token)
            tagging.forget_startup_of(token)
            pools.forget_released_tags()
        finally:
            with _registry_lock:
                token._ended = True
                _registered[:] = [(owner, p) for owner, p in _registered if owner is not token]
                if _monitored is token:
                    _monitored = None
                _ending_executors.pop(token, None)
            done.set()


def register_provider(provider: MonitorProvider) -> None:
    """Add a provider built by code that owns the component it reads.

    Registering the same ``name`` twice for one executor replaces the
    earlier one rather than reporting the component twice: a rebuilt KV
    cache manager supersedes the one it replaced. A provider registered
    while an executor that is not monitored is being built is dropped.
    """
    with _registry_lock:
        if unmonitored_executor_current():
            return
        owner = current_executor()
        if owner is not None and owner in _ending_executors:
            return
        _registered[:] = [
            (o, p) for o, p in _registered if not (o is owner and p.name == provider.name)
        ]
        _registered.append((owner, provider))


def unregister_providers_of(component: object) -> None:
    """Drop every provider that reads ``component``, at its release.

    For a component released while its executor lives on, such as the KV
    cache the sizing pass builds and tears down. Grouped providers forget
    that member. A single-owner provider is removed when it describes it.
    """
    with _registry_lock:
        for _, provider in _registered:
            if isinstance(provider, ComponentProvider):
                provider.discard(component)
        _registered[:] = [
            (o, p)
            for o, p in _registered
            if not (isinstance(p, _OwnedProvider) and p.describes(component))
            and not (isinstance(p, ComponentProvider) and not p.available())
        ]


def clear_registered_providers() -> None:
    """Drop every registration and executor token, of every executor."""
    global _generation, _monitored
    with _registry_lock:
        _registered.clear()
        _ending_executors.clear()
        _generation += 1
        _monitored = None
        _thread_state.unmonitored = None


def default_providers() -> list[MonitorProvider]:
    """Process-wide providers plus all executor-registered providers.

    Includes anything handed to :func:`register_provider` or
    :func:`register_component` by components at allocation time.
    """
    with _registry_lock:
        _prune_empty_component_groups()
        registered = [provider for _, provider in _registered]
    return [
        MnnvlProvider(),
        McastAllReduceProvider(),
        IpcMemoryProvider(),
        EncoderStagingProvider(),
        NcclWindowProvider(),
        NativeMemoryProvider(),
        DwdpUnreleasedPagesProvider(),
        MemoryCountersProvider(),
        *registered,
    ]


def _failed_entry(provider: MonitorProvider, exc: Exception) -> Entry:
    """A provider that raised, listed as unmeasured rather than left out."""
    category = provider.category
    if GROUP_OF.get(category) is None:
        category = Category.TAGGED_OTHER
    return Entry(
        category=category,
        size_bytes=None,
        source=Source.COMPONENT,
        placement=Placement.NON_TORCH,
        basis=Basis.PHYSICAL_BACKING,
        owner=provider.name,
        note=f"provider failed: {type(exc).__name__}: {exc}",
    )


def collect_all(
    providers: list[MonitorProvider] | None = None,
    pool_rows: dict[str, list[dict]] | None = None,
    *,
    device_index: int | None = None,
) -> list[Entry]:
    """Collect from every available provider, tolerating individual failures.

    A provider that raises is reported as unmeasured, so its memory shows up
    as a named gap in the overhead row instead of silently disappearing.

    ``pool_rows``, when given, receives the KV pool-group rows each KV cache
    provider read for its entries, keyed by provider name, so a check on
    them describes this collection and no other. When ``device_index`` is
    given, :class:`ComponentProvider` groups registered on other devices are
    skipped.
    """
    entries: list[Entry] = []
    for provider in default_providers() if providers is None else providers:
        try:
            if (
                isinstance(provider, ComponentProvider)
                and device_index is not None
                and provider.device_index != device_index
            ):
                continue
            if not provider.available():
                continue
            if pool_rows is not None and isinstance(provider, _PoolRowsProvider):
                collected, rows = provider.collect_with_pool_rows()
                if rows is not None:
                    pool_rows[provider.name] = rows
                entries.extend(collected)
                continue
            if isinstance(provider, EncoderStagingProvider):
                entries.extend(provider.collect(device_index=device_index))
                continue
            entries.extend(provider.collect())
        except Exception as exc:  # one provider must not break the report
            # TensorRT-LLM's logger is not the stdlib one and takes no
            # exc_info; formatting here keeps the handler itself from
            # raising, which would defeat the point of catching.
            logger.debug(
                f"memory monitor: provider {provider.name!r} failed ({type(exc).__name__}: {exc})"
            )
            entries.append(_failed_entry(provider, exc))
    return entries
