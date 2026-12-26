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

"""Coordinate users of remappable memory while executor ranks are drained."""

from __future__ import annotations

import time
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal, Protocol, TypeVar, runtime_checkable

if TYPE_CHECKING:
    from torch import nn

    from tensorrt_llm._torch.moe.fused_moe.communication.base import CheckpointableCommunication

MemoryPhase = Literal["auxiliary", "pool", "collective"]


@dataclass(frozen=True)
class MemoryParticipant:
    """One resource's callbacks, invoked only at its registered synchronization point."""

    owner: Any
    key: object
    tag: str
    release: Callable[[], None]
    restore: Callable[[float | None], None]

    @classmethod
    def checkpoint(cls, tag: str, resource: CheckpointableCommunication) -> MemoryParticipant:
        return cls(
            resource,
            resource.checkpoint_resource_key(),
            tag,
            resource.checkpoint_prepare,
            lambda _: resource.checkpoint_restore(),
        )


_Record = TypeVar("_Record")


@runtime_checkable
class MemoryRegionParticipant(Protocol[_Record]):
    """A consumer fences access before release and publishes new bindings after wake."""

    @property
    def rebuild_timeout_s(self) -> float: ...
    def has_pending_sleep_work(self) -> bool: ...
    def validate_sleep_ownership(self) -> None: ...
    def prepare_sleep(self) -> None: ...
    def abort_sleep(self) -> None: ...
    def stop_before_kv_unmap(self) -> None: ...
    def finish_kv_unmap(self) -> None: ...
    def rebuild_after_kv_map(self, *, deadline: float | None = None) -> None: ...
    def wake_endpoints(self) -> _Record: ...
    def publish_wake_endpoints(self, records: list[_Record]) -> None: ...


class MemoryRegionLifecycle:
    """Register local, pool and collective resources without mixing their lock domains."""

    def __init__(self) -> None:
        self._providers: dict[MemoryPhase, dict[str, Callable[[], Iterator[MemoryParticipant]]]] = {
            "auxiliary": {},
            "pool": {},
            "collective": {},
        }
        self.parked = False
        self.unmapping = False

    def register_provider(
        self, phase: MemoryPhase, name: str, provider: Callable[[], Iterator[MemoryParticipant]]
    ) -> None:
        if name in self._providers[phase]:
            raise ValueError(f"Duplicate memory participant: {name}")
        self._providers[phase][name] = provider

    def register(self, name: str, participant: MemoryRegionParticipant[_Record]) -> None:
        """Adapt an existing KV consumer without changing its release protocol."""

        def pools() -> Iterator[MemoryParticipant]:
            yield MemoryParticipant(
                participant,
                name,
                "kv_cache",
                participant.finish_kv_unmap,
                lambda deadline: participant.rebuild_after_kv_map(deadline=deadline),
            )

        self.register_provider("pool", name, pools)

    def unregister(self, name: str) -> None:
        del self._providers["pool"][name]

    def __bool__(self) -> bool:
        return bool(self._providers["pool"])

    def register_model(self, tag: str, model: nn.Module, *, managed: bool) -> None:
        from tensorrt_llm._torch.moe.fused_moe.communication.base import CheckpointableCommunication

        # A graph can retain an older allocation while the module grows its live workspace.
        providers = []
        for module in model.modules():
            provider = getattr(module, "checkpoint_workspaces", None) if managed else None
            if provider is not None:
                providers.append(provider)
            elif isinstance(getattr(module, "comm", None), CheckpointableCommunication):
                providers.append(lambda module=module: iter(((None, module.comm),)))

        def workspaces() -> Iterator[MemoryParticipant]:
            for provider in providers:
                for allocation_tag, resource in provider():
                    yield MemoryParticipant.checkpoint(allocation_tag or tag, resource)

        self.register_provider("collective", tag, workspaces)

    def select(
        self, phase: MemoryPhase, tags: Sequence[str] | None = None
    ) -> list[MemoryParticipant]:
        resources = {}
        for provider in self._providers[phase].values():
            for participant in provider():
                if tags is None or participant.tag in tags:
                    resources.setdefault(participant.key, participant)
        return list(resources.values())

    def owns(self, participant: object) -> bool:
        return any(entry.owner is participant for entry in self.select("pool"))

    def has_pending_sleep_work(self) -> bool:
        return any(entry.owner.has_pending_sleep_work() for entry in self.select("pool"))

    @property
    def rebuild_timeout_s(self) -> float:
        """Local consumers rebuild serially under a single wake deadline."""
        return sum(entry.owner.rebuild_timeout_s for entry in self.select("pool"))

    def validate(self) -> None:
        for entry in self.select("pool"):
            entry.owner.validate_sleep_ownership()

    def prepare(self) -> None:
        for entry in self.select("pool"):
            entry.owner.prepare_sleep()

    def abort(self) -> None:
        if self.unmapping or self.parked:
            return
        for entry in reversed(self.select("pool")):
            entry.owner.abort_sleep()

    def before_unmap(self) -> None:
        for entry in self.select("pool"):
            entry.owner.stop_before_kv_unmap()
        self.unmapping = True

    def after_unmap(self) -> None:
        for entry in self.select("pool"):
            entry.release()
        self.unmapping = False
        self.parked = True

    @staticmethod
    def _check_deadline(deadline: float | None) -> None:
        if deadline is not None and time.monotonic() >= deadline:
            raise TimeoutError("Standby wake deadline expired during endpoint publication")

    def rebuild(self, deadline: float | None) -> dict[str, object]:
        records = {}
        for entry in self.select("pool"):
            self._check_deadline(deadline)
            entry.restore(deadline)
            records[str(entry.key)] = entry.owner.wake_endpoints()
        return records

    def publish(self, ranks: list[dict[str, object]], deadline: float | None) -> None:
        if not ranks or any(rank.keys() != self._providers["pool"].keys() for rank in ranks):
            raise RuntimeError("Ranks disagree on memory region participants")
        for entry in self.select("pool"):
            self._check_deadline(deadline)
            entry.owner.publish_wake_endpoints([rank[str(entry.key)] for rank in ranks])
        self._check_deadline(deadline)
        self.parked = False
