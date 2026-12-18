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
from typing import Protocol, TypeVar, runtime_checkable

_Record = TypeVar("_Record")


@runtime_checkable
class MemoryRegionParticipant(Protocol[_Record]):
    """A consumer fences access before release and publishes new bindings after wake."""

    def validate_sleep_ownership(self) -> None: ...
    def prepare_sleep(self) -> None: ...
    def abort_sleep(self) -> None: ...
    def stop_before_kv_unmap(self) -> None: ...
    def finish_kv_unmap(self) -> None: ...
    def rebuild_after_kv_map(self, *, deadline: float | None = None) -> None: ...
    def wake_endpoints(self) -> _Record: ...
    def publish_wake_endpoints(self, records: list[_Record]) -> None: ...


class MemoryRegionLifecycle:
    """Fence the registered consumers of a KV pool across physical remapping."""

    def __init__(self) -> None:
        self._consumers: dict[str, MemoryRegionParticipant] = {}
        self.unmapping = False
        self.parked = False

    def __bool__(self) -> bool:
        return bool(self._consumers)

    def register(self, name: str, participant: MemoryRegionParticipant) -> None:
        if name in self._consumers:
            raise ValueError(f"Duplicate KV memory consumer {name}")
        self._consumers[name] = participant

    def unregister(self, name: str) -> None:
        del self._consumers[name]

    def owns(self, participant: object) -> bool:
        return any(owner is participant for owner in self._consumers.values())

    def validate(self) -> None:
        for owner in self._consumers.values():
            owner.validate_sleep_ownership()

    def prepare(self) -> None:
        for owner in self._consumers.values():
            owner.prepare_sleep()

    def abort(self) -> None:
        for owner in reversed(self._consumers.values()):
            owner.abort_sleep()

    def before_unmap(self) -> None:
        self.unmapping = True
        for owner in self._consumers.values():
            owner.stop_before_kv_unmap()

    def after_unmap(self) -> None:
        for owner in self._consumers.values():
            owner.finish_kv_unmap()
        self.unmapping = False
        self.parked = True

    @staticmethod
    def _check_deadline(deadline: float | None) -> None:
        if deadline is not None and time.monotonic() >= deadline:
            raise TimeoutError("KV wake deadline expired during endpoint publication")

    def rebuild(self, deadline: float | None) -> dict[str, object]:
        records = {}
        for name, owner in self._consumers.items():
            self._check_deadline(deadline)
            owner.rebuild_after_kv_map(deadline=deadline)
            records[name] = owner.wake_endpoints()
        return records

    def publish(self, ranks: list[dict[str, object]], deadline: float | None) -> None:
        if not ranks or any(rank.keys() != self._consumers.keys() for rank in ranks):
            raise RuntimeError("Ranks disagree on memory region participants")
        for name, owner in self._consumers.items():
            self._check_deadline(deadline)
            owner.publish_wake_endpoints([rank[name] for rank in ranks])
        self._check_deadline(deadline)
        self.parked = False
