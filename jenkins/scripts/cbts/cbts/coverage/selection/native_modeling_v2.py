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
"""Modeling V2 ownership boundaries and Torch custom-op namespaces."""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass
from typing import ClassVar

from cbts.coverage.selection.native_boxes import TEST_FALLBACK

MV2_ROOT = "tensorrt_llm/_torch/modeling_v2/"
MV2_MODELS = f"{MV2_ROOT}models/"
MV2_TEST_ROOTS: tuple[str, ...] = (
    "tests/unittest/_torch/modeling_v2/",
    "tests/integration/defs/accuracy/modeling_v2/",
)
_MIRRORS: tuple[str, ...] = (
    MV2_MODELS,
    "tests/unittest/_torch/modeling_v2/models/",
    "tests/integration/defs/accuracy/modeling_v2/",
)
MV2_TORCH_BLOCK_MACROS: frozenset[str] = frozenset(
    {"TRTLLM_MV2_LIBRARY_FRAGMENT", "TRTLLM_MV2_LIBRARY_IMPL"}
)
MV2_LOADERS: frozenset[str] = frozenset({"load_family_ops", "load_target_ops", "family_ops"})
_MODELS_PACKAGE = "tensorrt_llm._torch.modeling_v2.models"
_UNDERSCORES_RE = re.compile(r"_+")


def identifier(name: str) -> str:
    """Collapse consecutive underscores, matching CMake `_modeling_v2_ident`."""
    return _UNDERSCORES_RE.sub("_", re.sub(r"[^0-9A-Za-z_]", "_", name)).strip("_")


@dataclass(frozen=True, order=True)
class Mv2Owner:
    """A modeling_v2 family, target, or shared subtree."""

    kind: ClassVar[str] = "modeling_v2"
    form: ClassVar[str] = TEST_FALLBACK
    family: str
    target: str = ""

    @property
    def scope(self) -> str:
        if not self.family:
            return MV2_ROOT
        if not self.target:
            return f"{MV2_MODELS}{self.family}/"
        return f"{MV2_MODELS}{self.family}/{self.target}/"

    @property
    def torch_namespace(self) -> str:
        if not self.family:
            return ""
        fam = identifier(self.family)
        if not self.target:
            return f"mv2_{fam}"
        return f"mv2_{fam}_{identifier(self.target)}"

    @property
    def test_scopes(self) -> tuple[str, ...]:
        if not self.family:
            return MV2_TEST_ROOTS
        return tuple(f"{m}{self.family}/" for m in _MIRRORS[1:])

    def key(self) -> str:
        if not self.family:
            return f"{self.kind}:shared"
        if not self.target:
            return f"{self.kind}:{self.family}"
        return f"{self.kind}:{self.family}/{self.target}"


SHARED = Mv2Owner("")


def native_owner(path: str) -> Mv2Owner | None:
    """Owner of a C/C++ file under `tensorrt_llm/_torch/modeling_v2/models/`."""
    if not path.startswith(MV2_MODELS):
        return None
    parts = path[len(MV2_MODELS) :].split("/")
    if len(parts) >= 3 and parts[1] == "csrc":
        return Mv2Owner(parts[0])
    if len(parts) >= 4 and parts[2] == "csrc":
        return Mv2Owner(parts[0], parts[1])
    return None


def module_name(path: str) -> str:
    """Dotted Python module name for repository-relative `path`."""
    stem = path.removesuffix(".py")
    if stem.endswith("/__init__"):
        stem = stem[: -len("/__init__")]
    return stem.replace("/", ".")


def loader_namespace(loader: str, module: str) -> str | None:
    """Torch op namespace loaded by `load_family_ops` or `load_target_ops` for `module`."""
    prefix = f"{_MODELS_PACKAGE}."
    if not module.startswith(prefix):
        return None
    parts = module[len(prefix) :].split(".")
    if not parts or not parts[0]:
        return None
    if loader in ("load_family_ops", "family_ops"):
        return Mv2Owner(parts[0]).torch_namespace
    if loader == "load_target_ops" and len(parts) >= 2 and parts[1]:
        return Mv2Owner(parts[0], parts[1]).torch_namespace
    return None


def python_owner(path: str, routed: Callable[[str], set[str]]) -> Mv2Owner | None:
    """Owner of a Python or test file under modeling_v2 or its test roots."""
    for mirror in _MIRRORS:
        if path.startswith(mirror):
            rest = path[len(mirror) :].split("/")
            if len(rest) < 2:
                return SHARED
            family = rest[0]
            if len(rest) >= 3 and rest[1] in routed(family):
                return Mv2Owner(family, rest[1])
            return Mv2Owner(family)
    if path.startswith(MV2_ROOT) or any(path.startswith(root) for root in MV2_TEST_ROOTS):
        return SHARED
    return None
