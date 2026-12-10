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

"""Lazy adapter registry.

The registry must remain importable on a CPU-only control node.  Adapter modules
are therefore imported only when a name is resolved, and adapters themselves
must keep CUDA imports out of module scope.
"""

from __future__ import annotations

import importlib
from typing import Any, Mapping

_ADAPTER_PATHS: Mapping[str, str] = {
    "moe_v1": "moduleperf.adapters.moe_v1:MoeV1Adapter",
    "moe_op": "moduleperf.adapters.moe_op:MoeOpAdapter",
    "moe_subgraph": "moduleperf.adapters.moe_subgraph:MoeSubgraphAdapter",
    "moe_module": "moduleperf.adapters.moe_subgraph:MoeV2ModuleAdapter",
    "attention_v1": "moduleperf.adapters.attention_v1:AttentionV1Adapter",
    "attention_op": "moduleperf.adapters.attention_op:AttentionOpAdapter",
    "attention_subgraph": "moduleperf.adapters.attention_subgraph:AttentionSubgraphAdapter",
    "attention_module": "moduleperf.adapters.attention_subgraph:AttentionModuleAdapter",
}

_IMPL_TO_ADAPTER: Mapping[tuple[str, str], str] = {
    ("moe", "v1_configurable"): "moe_v1",
    ("moe", "v2_op"): "moe_op",
    ("moe", "v2_subgraph"): "moe_subgraph",
    ("moe", "v2_module"): "moe_module",
    ("attention", "v1_gqa"): "attention_v1",
    ("attention", "v1_mla"): "attention_v1",
    ("attention", "v1_dsa"): "attention_v1",
    ("attention", "v2_op"): "attention_op",
    ("attention", "v2_subgraph"): "attention_subgraph",
    ("attention", "v2_module"): "attention_module",
}


def adapter_names() -> tuple[str, ...]:
    """Return registered adapter names in deterministic order."""
    return tuple(sorted(_ADAPTER_PATHS))


def get_adapter_class(name: str) -> type[Any]:
    """Resolve an adapter name to its class, importing only that adapter."""
    path = _ADAPTER_PATHS.get(name)
    if path is None:
        raise KeyError(
            f"unknown moduleperf adapter {name!r}; registered: {', '.join(adapter_names())}"
        )
    module_name, class_name = path.split(":", 1)
    module = importlib.import_module(module_name)
    cls = getattr(module, class_name, None)
    if cls is None:
        raise ImportError(f"{module_name} does not define {class_name}")
    return cls


def create_adapter(name: str, **kwargs: Any) -> Any:
    """Instantiate a registered adapter by name."""
    return get_adapter_class(name)(**kwargs)


def adapter_name_for_impl(module: str, impl: str) -> str:
    """Map a CSV ``(module, impl)`` pair to its concrete adapter registry name."""
    name = _IMPL_TO_ADAPTER.get((module, impl))
    if name is None:
        raise KeyError(f"no adapter registered for module={module!r}, impl={impl!r}")
    return name


def create_adapter_for_impl(module: str, impl: str, **kwargs: Any) -> Any:
    """Instantiate the adapter responsible for one normalized case route."""
    return create_adapter(adapter_name_for_impl(module, impl), **kwargs)


__all__ = [
    "adapter_name_for_impl",
    "adapter_names",
    "create_adapter",
    "create_adapter_for_impl",
    "get_adapter_class",
]
