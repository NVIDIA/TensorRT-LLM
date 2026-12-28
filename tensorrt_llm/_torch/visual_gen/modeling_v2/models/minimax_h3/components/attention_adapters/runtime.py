# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Pipeline-owned runtime resource container for MiniMax-H3 attention adapters."""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Callable
from typing import TYPE_CHECKING, Any, Generic, Protocol, TypeVar

if TYPE_CHECKING:
    from tensorrt_llm._torch.visual_gen.pipeline import _PipelineUlyssesCEContext


_K = TypeVar("_K")
_V = TypeVar("_V")


class BoundedPlanDict(OrderedDict[_K, _V], Generic[_K, _V]):
    """OrderedDict with bounded LRU eviction when new keys are inserted."""

    def __init__(self, max_entries: int) -> None:
        if max_entries < 1:
            raise ValueError(f"max_entries must be >= 1, got {max_entries}.")
        super().__init__()
        self.max_entries = max_entries

    def __getitem__(self, key: _K) -> _V:
        value = super().__getitem__(key)
        self.move_to_end(key)
        return value

    def get(self, key: _K, default: Any = None) -> Any:
        if key in self:
            self.move_to_end(key)
            return super().__getitem__(key)
        return default

    def __setitem__(self, key: _K, value: _V) -> None:
        super().__setitem__(key, value)
        self.move_to_end(key)
        while len(self) > self.max_entries:
            self.popitem(last=False)


class H3SharedResource(Protocol):
    """Lifecycle contract for pipeline-scoped caches and streams shared across H3 layers."""

    def cleanup(self) -> None:
        """Release retained GPU buffers, compiled plans, graphs, or CUDA streams."""
        ...


_TResource = TypeVar("_TResource", bound=H3SharedResource)


class H3AttentionRuntime:
    """Pipeline-owned lifecycle container for shared H3 attention GPU resources.

    Each attention adapter or wrapper defines its own ``H3SharedResource`` class and
    retrieves its shared instance via ``get_resource()``. Use ``scoped(scope)`` to derive a
    view that isolates resource slots (such as BF16 fallback caches) while sharing the parent
    runtime's storage and ``cleanup()`` lifecycle. Calling ``cleanup()`` releases every
    registered resource in place so existing layers stay wired across sleep/wake cycles.
    """

    def __init__(
        self,
        *,
        _parent: H3AttentionRuntime | None = None,
        _scope: object = None,
    ) -> None:
        """Initialize an empty resource container with no active backend caches."""
        self._parent = _parent
        self._scope = _scope
        self._resources: dict[object, H3SharedResource] = (
            {} if _parent is None else _parent._resources
        )
        self._ulysses_ce_context: _PipelineUlyssesCEContext | None = None

    @property
    def ulysses_ce_context(self) -> _PipelineUlyssesCEContext | None:
        return (
            self._ulysses_ce_context if self._parent is None else self._parent._ulysses_ce_context
        )

    @ulysses_ce_context.setter
    def ulysses_ce_context(self, value: _PipelineUlyssesCEContext | None) -> None:
        if self._parent is None:
            self._ulysses_ce_context = value
        else:
            self._parent._ulysses_ce_context = value

    def _key(self, resource_cls: type[Any], scope: object) -> object:
        effective = (
            self._scope
            if scope is None
            else (scope if self._scope is None else (self._scope, scope))
        )
        return resource_cls if effective is None else (resource_cls, effective)

    def scoped(self, scope: object) -> H3AttentionRuntime:
        """Return a scoped view sharing this runtime's storage and ``cleanup()`` lifecycle."""
        effective = scope if self._scope is None else (self._scope, scope)
        return H3AttentionRuntime(
            _parent=self._parent if self._parent is not None else self,
            _scope=effective,
        )

    def get_resource(
        self,
        resource_cls: type[_TResource],
        *,
        scope: object = None,
        factory: Callable[[], _TResource] | None = None,
    ) -> _TResource:
        """Return the shared ``resource_cls`` instance for ``scope``, creating it once.

        Args:
            resource_cls: Concrete ``H3SharedResource`` class owned by the caller.
            scope: Optional hashable discriminator when multiple isolated instances of
                ``resource_cls`` coexist in one pipeline.
            factory: Optional zero-argument constructor used instead of ``resource_cls()``.
        """
        key = self._key(resource_cls, scope)
        existing = self._resources.get(key)
        if existing is not None:
            if not isinstance(existing, resource_cls):
                raise TypeError(
                    f"Resource registered for {key!r} has type {type(existing).__name__}, "
                    f"expected {resource_cls.__name__}."
                )
            return existing
        created = resource_cls() if factory is None else factory()
        if not isinstance(created, resource_cls):
            raise TypeError(
                f"Factory for {key!r} returned {type(created).__name__}, "
                f"expected {resource_cls.__name__}."
            )
        self._resources[key] = created
        return created

    def find_resource(
        self,
        resource_cls: type[_TResource],
        *,
        scope: object = None,
    ) -> _TResource | None:
        """Return the registered ``resource_cls`` instance for ``scope``, or ``None`` if absent.

        Args:
            resource_cls: Concrete ``H3SharedResource`` class to look up.
            scope: Optional hashable discriminator matching the ``get_resource()`` call.
        """
        key = self._key(resource_cls, scope)
        existing = self._resources.get(key)
        if existing is None:
            return None
        if not isinstance(existing, resource_cls):
            raise TypeError(
                f"Resource registered for {key!r} has type {type(existing).__name__}, "
                f"expected {resource_cls.__name__}."
            )
        return existing

    def cleanup(self) -> None:
        """Release all registered adapter caches and streams."""
        for resource in self._resources.values():
            resource.cleanup()
