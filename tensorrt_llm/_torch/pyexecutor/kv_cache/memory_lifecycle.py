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

from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal, Protocol

if TYPE_CHECKING:
    from torch import nn

    from tensorrt_llm._torch.moe.fused_moe.communication.base import CheckpointableCommunication

MemoryPhase = Literal["auxiliary", "collective"]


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


class MemoryRegionParticipant(Protocol):
    """A user of remappable memory that must drain before release."""

    def has_pending_sleep_work(self) -> bool: ...


class MemoryRegionLifecycle:
    """Register local and collective resources without mixing their lock domains."""

    def __init__(self) -> None:
        self._consumers: dict[str, MemoryRegionParticipant] = {}
        self._providers: dict[MemoryPhase, dict[str, Callable[[], Iterator[MemoryParticipant]]]] = {
            "auxiliary": {},
            "collective": {},
        }

    def register_provider(
        self, phase: MemoryPhase, name: str, provider: Callable[[], Iterator[MemoryParticipant]]
    ) -> None:
        if name in self._providers[phase]:
            raise ValueError(f"Duplicate memory participant: {name}")
        self._providers[phase][name] = provider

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

    def register(self, name: str, participant: MemoryRegionParticipant) -> None:
        if name in self._consumers:
            raise ValueError(f"Duplicate memory consumer {name}")
        self._consumers[name] = participant

    def has_pending_sleep_work(self) -> bool:
        return any(owner.has_pending_sleep_work() for owner in self._consumers.values())
