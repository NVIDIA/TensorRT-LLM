# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""1+N box fallback model for CBTS Native selection."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import ClassVar, Protocol

ENTRY_FALLBACK = "entries"
TEST_FALLBACK = "tests"


class Box(Protocol):
    """A self-contained region of code with a known, narrow entry boundary."""

    kind: ClassVar[str]
    form: ClassVar[str]

    def key(self) -> str: ...


@dataclass(frozen=True, order=True)
class ToolFile:
    """A test-side Python file not recorded at function granularity in TouchDB."""

    kind: ClassVar[str] = "tool_code"
    form: ClassVar[str] = TEST_FALLBACK
    path: str

    def key(self) -> str:
        return f"{self.kind}:{self.path}"


@dataclass(frozen=True, order=True)
class BoundClass:
    """A C++ class handed to a nanobind or TorchBind binding template."""

    kind: ClassVar[str] = "bound_class"
    form: ClassVar[str] = ENTRY_FALLBACK
    name: str

    def key(self) -> str:
        return f"{self.kind}:{self.name}"


@dataclass(frozen=True, order=True)
class BindingModule:
    """The nanobind binding functions of one C++ source file or module object."""

    kind: ClassVar[str] = "binding_module"
    form: ClassVar[str] = ENTRY_FALLBACK
    path: str

    def key(self) -> str:
        return f"{self.kind}:{self.path}"


@dataclass(frozen=True, order=True)
class CMakeDirectory:
    """Targets configured under a subdirectory's CMake file."""

    kind: ClassVar[str] = "cmake_directory"
    form: ClassVar[str] = ENTRY_FALLBACK
    directory: str

    def key(self) -> str:
        return f"{self.kind}:{self.directory}"


@dataclass(frozen=True, order=True)
class TemplateSite:
    """A site where the checkout passes a class to a template outside the checkout."""

    kind: ClassVar[str] = "template_site"
    form: ClassVar[str] = ENTRY_FALLBACK
    template: str
    path: str
    line: int

    def key(self) -> str:
        return f"{self.kind}:{self.template}@{self.path}:{self.line}"


@dataclass(frozen=True, order=True)
class Macro:
    """A preprocessor macro defined or undefined in the checkout."""

    kind: ClassVar[str] = "macro"
    form: ClassVar[str] = ENTRY_FALLBACK
    name: str

    def key(self) -> str:
        return f"{self.kind}:{self.name}"


@dataclass(frozen=True, order=True)
class Generated:
    """Code written at build time by a generator script, template, or CMake command."""

    kind: ClassVar[str] = "generated"
    form: ClassVar[str] = ENTRY_FALLBACK
    generator: str

    def key(self) -> str:
        return f"{self.kind}:{self.generator}"


class Fallbacks(dict[Box, list[str]]):
    """Deduplicated, deterministically ordered record of box fallbacks and their reasons."""

    def add(self, box: Box, reason: str) -> None:
        reasons = self.setdefault(box, [])
        if reason and reason not in reasons:
            reasons.append(reason)

    def merge(self, other: Mapping[Box, Iterable[str]] | Fallbacks) -> None:
        for box, reasons in other.items():
            for reason in reasons:
                self.add(box, reason)

    def ordered(self) -> list[Box]:
        return sorted(self, key=lambda b: (b.kind, b.key()))

    def lines(self) -> list[str]:
        return [f"{box.key()}: {'; '.join(self[box])}" for box in self.ordered()]
