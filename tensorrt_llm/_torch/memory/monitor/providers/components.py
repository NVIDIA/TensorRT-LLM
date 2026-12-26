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
"""Executor-scoped, non-owning groups of component instances."""

from __future__ import annotations

from abc import ABC, abstractmethod
from threading import RLock
from typing import Generic, TypeVar
from weakref import WeakValueDictionary

from ..schema import Category, Entry

__all__ = ["ComponentProvider"]

_T = TypeVar("_T")


class ComponentProvider(Generic[_T], ABC):
    """Base provider for executor-scoped, weakly-referenced component instances.

    Subclasses group live components registered on a specific CUDA device via
    :func:`~tensorrt_llm._torch.memory.monitor.providers.register_component`
    and report their combined memory usage without extending their lifetime.

    Args:
        device_index: CUDA device ordinal whose memory these components hold.
    """

    name: str
    category: Category

    def __init__(self, device_index: int = 0) -> None:
        self.device_index = device_index
        self._members: WeakValueDictionary[int, _T] = WeakValueDictionary()
        self._lock = RLock()

    def add(self, component: _T) -> None:
        with self._lock:
            self._members[id(component)] = component

    def discard(self, component: object) -> None:
        with self._lock:
            self._members.pop(id(component), None)

    def members(self) -> list[_T]:
        with self._lock:
            return list(self._members.values())

    def available(self) -> bool:
        with self._lock:
            return bool(self._members)

    @abstractmethod
    def collect(self) -> list[Entry]: ...
