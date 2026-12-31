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
import importlib
import importlib.util
import types
import warnings
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from ..llmapi.engine_client.executor import CppExecutorError  # noqa: F401
    from ..llmapi.engine_client.executor import GenerationExecutor  # noqa: F401
    from ..llmapi.engine_client.postproc_worker import PostprocWorker
    from ..llmapi.engine_client.result import (CompletionOutput,
                                               DetokenizedGenerationResultBase,
                                               GenerationResult,
                                               GenerationResultBase,
                                               IterationResult)
    from .request import DEFAULT_REQUEST_PRIORITY  # noqa: F401
    from .request import CancellingRequest  # noqa: F401
    from .request import PostprocArgs  # noqa: F401
    from .request import PostprocParams  # noqa: F401
    from .request import StartProfileRequest  # noqa: F401
    from .request import StopProfileRequest  # noqa: F401
    from .request import TruncateKVCacheRequest  # noqa: F401
    from .request import GenerationRequest, LoRARequest, PromptAdapterRequest
    from .utils import EngineDeadError, PostprocWorkerConfig, RequestError
    from .worker import GenerationExecutorWorker

# Lazily exported package-level attributes so importing a lightweight submodule
# such as ``tensorrt_llm.executor.logprobs`` does not eagerly import the whole
# executor/llmapi/_torch stack or trigger circular imports when
# ``TRT_LLM_NO_LIB_INIT=1`` is set.
_LAZY_EXPORTS = {
    "GenerationExecutor": "tensorrt_llm.llmapi.engine_client.executor",
    "CppExecutorError": "tensorrt_llm.llmapi.engine_client.executor",
    "PostprocWorker": "tensorrt_llm.llmapi.engine_client.postproc_worker",
    "DEFAULT_REQUEST_PRIORITY": ".request",
    "LoRARequest": ".request",
    "PromptAdapterRequest": ".request",
    "GenerationRequest": ".request",
    "TruncateKVCacheRequest": ".request",
    "CancellingRequest": ".request",
    "StartProfileRequest": ".request",
    "StopProfileRequest": ".request",
    "PostprocArgs": ".request",
    "PostprocParams": ".request",
    "CompletionOutput": "tensorrt_llm.llmapi.engine_client.result",
    "GenerationResultBase": "tensorrt_llm.llmapi.engine_client.result",
    "DetokenizedGenerationResultBase":
    "tensorrt_llm.llmapi.engine_client.result",
    "GenerationResult": "tensorrt_llm.llmapi.engine_client.result",
    "IterationResult": "tensorrt_llm.llmapi.engine_client.result",
    "EngineDeadError": ".utils",
    "PostprocWorkerConfig": ".utils",
    "RequestError": ".utils",
    "GenerationExecutorWorker": ".worker",
}

# Submodules that used to be eagerly imported into this package namespace;
# keep them reachable as package attributes (e.g. ``tensorrt_llm.executor.request``)
# without eagerly importing them at package load time.
_LAZY_SUBMODULES = frozenset({"request", "utils", "worker"})

_LAZY_NAMES = {
    "GenerationExecutorProxy": "tensorrt_llm.llmapi.engine_client.proxy",
    "GenerationExecutorFrontendProxy":
    "tensorrt_llm.llmapi.engine_client.proxy",
}
# Submodules that forward to moved modules, loaded on first attribute access so
# legacy submodule lookups (e.g. ``tensorrt_llm.executor.proxy`` or
# ``tensorrt_llm.executor.result``) keep working without importing them first.
_FORWARDING_SUBMODULES = frozenset({
    "executor",
    "postproc_worker",
    "postprocessor_hook",
    "proxy",
    "result",
})


def _import_lazy_module(module_name: str,
                        attr_name: str,
                        package: str | None = None) -> types.ModuleType:
    try:
        return importlib.import_module(module_name, package)
    except AttributeError as e:
        target = (importlib.util.resolve_name(module_name, package)
                  if module_name.startswith(".") else module_name)
        raise ImportError(
            f"cannot import {attr_name!r} from {__name__!r}: importing "
            f"{target} raised {e!r}",
            name=__name__,
        ) from e


def __getattr__(name: str) -> Any:
    module_name = _LAZY_EXPORTS.get(name)
    if module_name is not None:
        module = _import_lazy_module(module_name, name, __name__)
        try:
            value = getattr(module, name)
        except AttributeError as e:
            raise ImportError(
                f"cannot import {name!r} from {__name__!r}: "
                f"{module.__name__!r} has no attribute {name!r}",
                name=__name__,
            ) from e
        globals()[name] = value
        return value
    if name in _LAZY_SUBMODULES:
        return _import_lazy_module(f".{name}", name, __name__)
    if name in _FORWARDING_SUBMODULES:
        return _import_lazy_module(f"{__name__}.{name}", name)
    if name in _LAZY_NAMES:
        module = _import_lazy_module(_LAZY_NAMES[name], name)
        try:
            value = getattr(module, name)
        except AttributeError as e:
            raise ImportError(
                f"cannot import {name!r} from {__name__!r}: "
                f"{module.__name__!r} has no attribute {name!r}",
                name=__name__,
            ) from e
        warnings.warn(
            f"tensorrt_llm.executor.{name} has moved to {_LAZY_NAMES[name]} "
            "and will be removed in the future.",
            FutureWarning,
            stacklevel=2,
        )
        globals()[name] = value  # warn once: later reads skip __getattr__
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(
        set(__all__) | set(globals()) | set(_LAZY_EXPORTS)
        | set(_LAZY_SUBMODULES) | set(_LAZY_NAMES)
        | set(_FORWARDING_SUBMODULES))


__all__ = [
    "GenerationExecutor",
    "CppExecutorError",
    "PostprocWorker",
    "DEFAULT_REQUEST_PRIORITY",
    "LoRARequest",
    "PromptAdapterRequest",
    "GenerationRequest",
    "TruncateKVCacheRequest",
    "CancellingRequest",
    "StartProfileRequest",
    "StopProfileRequest",
    "PostprocArgs",
    "PostprocParams",
    "CompletionOutput",
    "GenerationResultBase",
    "DetokenizedGenerationResultBase",
    "GenerationResult",
    "IterationResult",
    "EngineDeadError",
    "PostprocWorkerConfig",
    "RequestError",
    "GenerationExecutorWorker",
    # Moved name: `from tensorrt_llm.executor import *` reads it through __getattr__.
    "GenerationExecutorProxy",
]
