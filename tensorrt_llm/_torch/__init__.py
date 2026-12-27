# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from importlib import import_module
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .llm import LLM

__all__ = ["LLM"]


def __getattr__(name: str) -> Any:
    if name == "async_llm":
        try:
            return import_module(f"{__name__}.{name}")
        except AttributeError as exc:
            raise ImportError(
                f"cannot import name {name!r} from {__name__!r}: {exc}",
                name=__name__,
            ) from exc
    if name == "llm":
        try:
            return import_module(".llm", __name__)
        except AttributeError as exc:
            raise ImportError(
                f"cannot import name {name!r} from {__name__!r}: {exc}",
                name=__name__,
            ) from exc
    if name == "LLM":
        # Loading the deprecated frontend alias while importing a backend
        # submodule can re-enter llmapi before its imports have finished.
        try:
            from .llm import LLM
        except AttributeError as exc:
            raise ImportError(
                f"cannot import name {name!r} from {__name__!r}: {exc}",
                name=__name__,
            ) from exc

        globals()[name] = LLM
        return LLM
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__) | {"async_llm", "llm"})
