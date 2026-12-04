# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Worker-owned registry for the names carried by Request.logits_processors."""

from __future__ import annotations

import json
import os
from collections.abc import Callable
from dataclasses import dataclass
from importlib import import_module

FACTORIES_ENV = "TLLM_SERVE_LOGITS_PROCESSOR_FACTORIES"


# v1.3 clients use this name for SamplingParams.apply_batched_logits_processor.
LEGACY_BATCHED_PROCESSOR = "default_batched"


@dataclass(frozen=True)
class RegisteredLogitsProcessor:
    processor: Callable
    model_owned: bool


class LogitsProcessorRegistry:
    """Build once at engine startup and resolve requests against the local names."""

    def __init__(self) -> None:
        self._entries: dict[str, RegisteredLogitsProcessor] = {}

    def register(self, name: str, processor: Callable, *, model_owned: bool = False) -> None:
        if (
            not name
            or name.strip() != name
            or name == LEGACY_BATCHED_PROCESSOR
            or name in self._entries
        ):
            raise ValueError(f"Invalid or duplicate logits processor name {name!r}")
        if not callable(processor):
            raise TypeError(f"Logits processor {name!r} must be callable")
        self._entries[name] = RegisteredLogitsProcessor(processor, model_owned)

    @property
    def names(self) -> list[str]:
        return sorted(self._entries)

    @property
    def model_owned_names(self) -> list[str]:
        return sorted(name for name, entry in self._entries.items() if entry.model_owned)

    def resolve(self, name: str) -> RegisteredLogitsProcessor:
        entry = self._entries.get(name)
        if entry is None:
            raise ValueError(f"Unknown logits processor name {name!r}")
        return entry

    @classmethod
    def from_startup(cls, model: object) -> LogitsProcessorRegistry:
        registry = cls()
        decoder = getattr(model, "language_model", model)
        epilogue = getattr(decoder, "logits_processor", None)
        name = getattr(epilogue, "wire_name", None)
        if name is not None:
            registry.register(name, epilogue, model_owned=True)

        # The server operator supplies trusted zero-argument factories as a
        # JSON name-to-"module:factory" mapping. Request names are lookup-only.
        factories = json.loads(os.environ.get(FACTORIES_ENV, "{}"))
        if not isinstance(factories, dict):
            raise ValueError(f"{FACTORIES_ENV} must be a JSON object")
        for name, path in factories.items():
            if not isinstance(path, str):
                raise ValueError(f"{FACTORIES_ENV} requires module:factory strings")
            module, _, attr = path.partition(":")
            if not module or not attr:
                raise ValueError(
                    f"Invalid logits processor factory {path!r}; expected module:factory"
                )
            registry.register(name, getattr(import_module(module), attr)())
        return registry
