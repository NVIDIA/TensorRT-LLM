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

"""V2 attention subgraph adapter placeholder.

P2 scope in the implementation plan.  This file exists so the registry is
importable; a per-family recipe adapter must implement the runtime methods.
"""

from __future__ import annotations

from typing import Any, Callable

from ..specs import RunContext, RunSpec
from .base import InputPack, ModuleAdapterBase, ModuleHandle


class AttentionSubgraphAdapter(ModuleAdapterBase):
    """Placeholder for future per-family attention subgraph recipes."""

    name = "attention_subgraph"
    module = "attention"

    def build(self, run: RunSpec, ctx: RunContext) -> ModuleHandle:
        raise NotImplementedError("attention_subgraph construction is P2 scope")

    def make_inputs(self, run: RunSpec, handle: ModuleHandle, ctx: RunContext) -> InputPack:
        raise NotImplementedError("attention_subgraph input construction is P2 scope")

    def run(self, handle: ModuleHandle, inputs: InputPack) -> Callable[[], Any]:
        raise NotImplementedError("attention_subgraph timed callable construction is P2 scope")
