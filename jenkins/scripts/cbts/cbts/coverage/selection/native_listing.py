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
"""Step 4 helper: distinguish read-only op/member registration inspection from invocation."""

from __future__ import annotations

import ast

from cbts.coverage.selection.python_receivers import Module

OP_LISTING_APIS: frozenset[str] = frozenset(
    {"_jit_get_all_schemas", "_jit_get_schemas_for_operator"}
)


def reads_registrations_only(module: Module, node: ast.AST) -> bool:
    """Return True if the op/member listing at `node` only inspects schema/name metadata."""
    scope = module.lookup_scope(node)
    for child in ast.walk(scope):
        if isinstance(child, ast.Call) and isinstance(child.func, ast.Name):
            if child.func.id in {"eval", "exec", "lookup_op"}:
                return False
            if child.func.id == "getattr" and not module.only_tested(child):
                return False
    return True
