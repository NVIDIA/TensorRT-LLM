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

"""Adapter contract for moduleperf.

Adapters isolate every module- and model-family-specific construction detail
from the shared runner.  The contract is callable-first: ``run()`` returns a
zero-argument callable and the framework never needs to know whether the object
under test is an ``nn.Module``, an ``OpWrapper``, or a recipe closure bundle.
"""

from __future__ import annotations

import functools
from dataclasses import dataclass
from typing import Any, Callable, Iterable, Mapping, Protocol, TypeVar, cast

from ..specs import CaseSpec, RunContext, RunSpec, case_spec_from_row


@dataclass
class ModuleHandle:
    module: Any  # nn.Module / OpWrapper / recipe object / closure bundle
    state: Mapping[str, Any]  # adapter-owned KV cache, mapping, env, scratch
    introspection: Mapping[str, Any]


@dataclass
class InputPack:
    tensors: Mapping[str, Any]
    metadata: Mapping[str, Any]
    seed: int


class ModuleAdapter(Protocol):
    """Exact Python-level adapter contract consumed by the shared runner."""

    name: str

    def validate_row(self, row: Mapping[str, str]) -> CaseSpec: ...

    def expand(self, case: CaseSpec) -> Iterable[RunSpec]: ...

    def build(self, run: RunSpec, ctx: RunContext) -> ModuleHandle: ...

    def make_inputs(self, run: RunSpec, handle: ModuleHandle, ctx: RunContext) -> InputPack: ...

    def run(self, handle: ModuleHandle, inputs: InputPack) -> Callable[[], Any]: ...

    def reset(self, handle: ModuleHandle) -> None: ...


class ModuleAdapterError(RuntimeError):
    """Base class for adapter errors that should become failed result rows."""


class ModuleAdapterSkip(RuntimeError):
    """Raise for a well-defined unsupported case; the runner records skipped."""


_AdapterMethod = TypeVar("_AdapterMethod", bound=Callable[..., Any])


def version_incompatible_errors_as_skip(func: _AdapterMethod) -> _AdapterMethod:
    """Convert wheel/API mismatch signatures at an adapter runtime boundary."""

    @functools.wraps(func)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        try:
            return func(*args, **kwargs)
        except (ImportError, AttributeError) as exc:
            raise ModuleAdapterSkip(
                f"version_incompatible:{type(exc).__name__}: {exc}"
            ) from exc

    return cast(_AdapterMethod, wrapper)


class ModuleAdapterBase:
    """Convenience implementation of the module-independent parts of the contract.

    Subclasses still own build/input/callable construction.  Row validation uses
    the closed schemas in ``specs.py``; subclasses may override ``validate_row``
    to add stricter recipe checks, but must not weaken the schema validation.
    """

    name = "module_adapter_base"
    module = ""

    def validate_row(self, row: Mapping[str, str]) -> CaseSpec:
        if not self.module:
            raise NotImplementedError(f"{type(self).__name__} does not declare module")
        return case_spec_from_row(self.module, row)

    def expand(self, case: CaseSpec) -> Iterable[RunSpec]:
        from ..runner.search import expand_case

        return expand_case(case, adapter=self)

    def build(self, run: RunSpec, ctx: RunContext) -> ModuleHandle:
        raise NotImplementedError(f"{type(self).__name__}.build is not implemented")

    def make_inputs(self, run: RunSpec, handle: ModuleHandle, ctx: RunContext) -> InputPack:
        raise NotImplementedError(f"{type(self).__name__}.make_inputs is not implemented")

    def run(self, handle: ModuleHandle, inputs: InputPack) -> Callable[[], Any]:
        raise NotImplementedError(f"{type(self).__name__}.run is not implemented")

    def reset(self, handle: ModuleHandle) -> None:
        # Stateless adapters and subprocess-isolated cases have nothing to do.
        return None


__all__ = [
    "InputPack",
    "ModuleAdapter",
    "ModuleAdapterBase",
    "ModuleAdapterError",
    "ModuleAdapterSkip",
    "ModuleHandle",
    "version_incompatible_errors_as_skip",
]
