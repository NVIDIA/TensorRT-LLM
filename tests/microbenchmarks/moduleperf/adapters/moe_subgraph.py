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

"""V2 MoE subgraph adapter.

TODO(adapter owner): implement the P0 Inkling2 router+experts chain route.
This minimal core-worktree stub only keeps the registry importable; it must be
replaced by the adapter owner's implementation before GPU execution.
"""

from __future__ import annotations

from typing import Any, Callable

from ..specs import RunContext, RunSpec
from .base import InputPack, ModuleAdapterBase, ModuleHandle


class MoeSubgraphAdapter(ModuleAdapterBase):
    """Stub for the V2 per-family MoE subgraph adapter owned by another lane."""

    name = "moe_subgraph"
    module = "moe"

    def build(self, run: RunSpec, ctx: RunContext) -> ModuleHandle:
        raise NotImplementedError("TODO(adapter owner): implement v2 MoE subgraph build")

    def make_inputs(self, run: RunSpec, handle: ModuleHandle, ctx: RunContext) -> InputPack:
        raise NotImplementedError("TODO(adapter owner): implement v2 MoE subgraph inputs")

    def run(self, handle: ModuleHandle, inputs: InputPack) -> Callable[[], Any]:
        raise NotImplementedError("TODO(adapter owner): implement v2 MoE subgraph callable")
