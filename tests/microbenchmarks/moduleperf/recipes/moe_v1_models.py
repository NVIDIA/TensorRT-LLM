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

"""Resolution helpers for V1 MoE model presets.

The runtime object of truth is bench_moe's ``BUILT_IN_MODELS`` registry.  This
module imports that registry lazily for construction.  For CPU-only CSV
validation it can also read the same registry literal out of
``bench_moe/specs.py`` without importing torch or TensorRT-LLM; no preset shape
is copied into moduleperf.
"""

from __future__ import annotations

import ast
import dataclasses
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Optional


@dataclass(frozen=True)
class V1ModelInfo:
    """CPU-safe subset of a bench_moe ``ModelSpec`` needed for validation."""

    name: str
    num_experts: int
    top_k: int
    hidden_size: int
    intermediate_size: int
    quant_algo: Optional[str]
    routing_method: str
    n_group: Optional[int] = None
    topk_group: Optional[int] = None
    n_shared_experts: int = 0
    shared_expert_mode: str = "fused"
    router_fp32: bool = False
    post_expert_norm_eps: Optional[float] = None


_MODEL_INFO_FIELDS = frozenset(V1ModelInfo.__dataclass_fields__)


def load_builtin_model_presets() -> Mapping[str, Any]:
    """Return bench_moe's built-in ``ModelSpec`` registry.

    Raises:
        RuntimeError: if the TensorRT-LLM runtime dependencies needed by
            bench_moe are unavailable in the current environment.
    """
    try:
        from bench_moe.specs import BUILT_IN_MODELS
    except Exception as exc:
        raise RuntimeError(
            "bench_moe model presets require the TensorRT-LLM runtime environment"
        ) from exc
    return BUILT_IN_MODELS


def get_v1_model_spec(
    model_key: str,
    *,
    quant_algo: Optional[str] = None,
    override_quant: bool = False,
) -> Any:
    """Resolve ``model_key`` to a bench_moe ``ModelSpec`` without fallback.

    ``quant_algo`` is the CSV row override.  Empty CSV quant inherits the preset
    value exactly as bench_moe's built-in-model path does
    (``tests/microbenchmarks/bench_moe/cli.py:595-610``).  ``override_quant``
    distinguishes an explicit CSV ``NO_QUANT`` (override to ``None``) from an
    empty CSV quant cell (inherit the preset unchanged).
    """
    presets = load_builtin_model_presets()
    try:
        spec = presets[model_key]
    except KeyError as exc:
        available = ", ".join(sorted(presets))
        raise KeyError(
            f"unknown V1 MoE model preset {model_key!r}; available presets: {available}"
        ) from exc
    if override_quant or quant_algo is not None:
        spec = dataclasses.replace(spec, quant_algo=quant_algo)
    return spec


def _bench_moe_specs_path() -> Path:
    return Path(__file__).resolve().parents[2] / "bench_moe" / "specs.py"


def _literal(node: ast.AST) -> Any:
    """Evaluate the small literal subset used by ``BUILT_IN_MODELS`` entries."""
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        return -_literal(node.operand)
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "float"
        and len(node.args) == 1
        and isinstance(node.args[0], ast.Constant)
    ):
        return float(node.args[0].value)
    raise ValueError(f"unsupported ModelSpec literal {ast.dump(node, include_attributes=False)}")


def _builtin_model_literals() -> Mapping[str, Mapping[str, Any]]:
    """Read ``BUILT_IN_MODELS`` keyword literals without importing bench_moe.

    The entries are declarative ``ModelSpec(...)`` calls in
    ``tests/microbenchmarks/bench_moe/specs.py:425-678``.  This parser accepts
    only constants and ``float(...)`` literals; it fails closed rather than
    guessing if that registry ever becomes non-literal.
    """
    path = _bench_moe_specs_path()
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    registry_node: Optional[ast.Dict] = None
    for node in tree.body:
        value = None
        targets = []
        if isinstance(node, ast.Assign):
            targets = node.targets
            value = node.value
        elif isinstance(node, ast.AnnAssign):
            targets = [node.target]
            value = node.value
        if any(
            isinstance(target, ast.Name) and target.id == "BUILT_IN_MODELS" for target in targets
        ):
            if not isinstance(value, ast.Dict):
                raise ValueError("BUILT_IN_MODELS is not a dictionary literal")
            registry_node = value
            break
    if registry_node is None:
        raise ValueError(f"BUILT_IN_MODELS not found in {path}")

    out: dict[str, Mapping[str, Any]] = {}
    for key_node, value_node in zip(registry_node.keys, registry_node.values):
        if not isinstance(key_node, ast.Constant) or not isinstance(key_node.value, str):
            raise ValueError("BUILT_IN_MODELS contains a non-literal model key")
        if not (
            isinstance(value_node, ast.Call)
            and isinstance(value_node.func, ast.Name)
            and value_node.func.id == "ModelSpec"
        ):
            raise ValueError(f"model preset {key_node.value!r} is not a ModelSpec literal")
        values: dict[str, Any] = {}
        for keyword in value_node.keywords:
            if keyword.arg is None:
                raise ValueError(f"model preset {key_node.value!r} uses **kwargs")
            values[keyword.arg] = _literal(keyword.value)
        out[key_node.value] = values
    return out


def _info_from_mapping(values: Mapping[str, Any]) -> V1ModelInfo:
    defaults = {
        "n_group": None,
        "topk_group": None,
        "n_shared_experts": 0,
        "shared_expert_mode": "fused",
        "router_fp32": False,
        "post_expert_norm_eps": None,
    }
    fields = {name: values.get(name, defaults.get(name)) for name in _MODEL_INFO_FIELDS}
    return V1ModelInfo(**fields)


def _info_from_runtime_spec(spec: Any) -> V1ModelInfo:
    return V1ModelInfo(
        name=str(spec.name),
        num_experts=int(spec.num_experts),
        top_k=int(spec.top_k),
        hidden_size=int(spec.hidden_size),
        intermediate_size=int(spec.intermediate_size),
        quant_algo=spec.quant_algo,
        routing_method=str(spec.routing_method),
        n_group=spec.n_group,
        topk_group=spec.topk_group,
        n_shared_experts=int(spec.n_shared_experts),
        shared_expert_mode=str(spec.shared_expert_mode),
        router_fp32=bool(spec.router_fp32),
        post_expert_norm_eps=spec.post_expert_norm_eps,
    )


def load_v1_model_infos() -> Mapping[str, V1ModelInfo]:
    """Return CPU-safe metadata for every built-in V1 preset.

    Validation must not import CUDA, so the declarative registry literal is the
    primary path.  If that literal ever becomes non-static, runtime environments
    fall back to the imported registry; both paths derive from the same
    ``BUILT_IN_MODELS`` source rather than a second hand-maintained table.
    """
    try:
        literals = _builtin_model_literals()
    except (OSError, ValueError) as literal_error:
        try:
            presets = load_builtin_model_presets()
        except RuntimeError:
            raise literal_error
        return {key: _info_from_runtime_spec(spec) for key, spec in presets.items()}
    return {key: _info_from_mapping(values) for key, values in literals.items()}


def get_v1_model_info(model_key: str) -> V1ModelInfo:
    """Resolve CPU-safe preset metadata, rejecting unknown keys explicitly."""
    infos = load_v1_model_infos()
    try:
        return infos[model_key]
    except KeyError as exc:
        available = ", ".join(sorted(infos))
        raise KeyError(
            f"unknown V1 MoE model preset {model_key!r}; available presets: {available}"
        ) from exc


__all__ = [
    "V1ModelInfo",
    "get_v1_model_info",
    "get_v1_model_spec",
    "load_builtin_model_presets",
    "load_v1_model_infos",
]
