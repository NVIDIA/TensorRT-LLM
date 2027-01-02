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

    @property
    def rebuild_timeout_s(self) -> float: ...
    def validate_sleep_ownership(self) -> None: ...
    def has_pending_sleep_work(self) -> bool: ...
    def prepare_sleep(self) -> None: ...
    def abort_sleep(self) -> None: ...
    def stop_before_kv_unmap(self) -> None: ...
    def finish_kv_unmap(self) -> None: ...
    def rebuild_after_kv_map(self, *, deadline: float | None = None) -> None: ...
    def wake_endpoints(self) -> _Record: ...
    def publish_wake_endpoints(self, records: list[_Record]) -> None: ...


class MemoryRegionLifecycle:
    """Coordinate KV consumers before pool release and after remapping."""

    def __init__(self) -> None:
        self._participants: dict[str, MemoryRegionParticipant] = {}
        self.parked = False
        self.unmapping = False

    def register(self, name: str, participant: MemoryRegionParticipant[_Record]) -> None:
        if name in self._participants:
            raise ValueError(f"Duplicate memory participant: {name}")
        self._participants[name] = participant

    def unregister(self, name: str) -> None:
        del self._participants[name]

    def __bool__(self) -> bool:
        return bool(self._participants)

    def owns(self, participant: object) -> bool:
        return any(entry is participant for entry in self._participants.values())

    @property
    def rebuild_timeout_s(self) -> float:
        """Local consumers rebuild serially under a single wake deadline."""
        return sum(entry.rebuild_timeout_s for entry in self._participants.values())

    def has_pending_sleep_work(self) -> bool:
        """Progress drain checks for registered consumers, including closed receives."""
        return any(entry.has_pending_sleep_work() for entry in self._participants.values())

    def validate(self) -> None:
        for entry in self._participants.values():
            entry.validate_sleep_ownership()

    def check_sleep_peers(self) -> None:
        for entry in self._participants.values():
            check = getattr(entry, "check_sleep_peers", None)
            if check is not None:
                check()

    def prepare(self) -> None:
        for entry in self._participants.values():
            entry.prepare_sleep()

    def abort(self) -> None:
        if self.unmapping or self.parked:
            return
        for entry in reversed(self._participants.values()):
            entry.abort_sleep()

    def before_unmap(self) -> None:
        for entry in self._participants.values():
            entry.stop_before_kv_unmap()
        self.unmapping = True

    def after_unmap(self) -> None:
        for entry in self._participants.values():
            entry.finish_kv_unmap()
        self.unmapping = False
        self.parked = True

    @staticmethod
    def _check_deadline(deadline: float | None) -> None:
        if deadline is not None and time.monotonic() >= deadline:
            raise TimeoutError("Standby wake deadline expired during endpoint publication")

    def rebuild(self, deadline: float | None) -> dict[str, object]:
        records = {}
        for name, entry in self._participants.items():
            self._check_deadline(deadline)
            entry.rebuild_after_kv_map(deadline=deadline)
            records[name] = entry.wake_endpoints()
        return records

    def publish(self, ranks: list[dict[str, object]], deadline: float | None) -> None:
        if not ranks or any(rank.keys() != self._participants.keys() for rank in ranks):
            raise RuntimeError("Ranks disagree on memory region participants")
        for name, entry in self._participants.items():
            self._check_deadline(deadline)
            entry.publish_wake_endpoints([rank[name] for rank in ranks])
        self._check_deadline(deadline)
        self.parked = False
