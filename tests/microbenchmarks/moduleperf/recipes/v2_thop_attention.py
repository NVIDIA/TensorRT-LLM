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

"""thop_attention explicit-state recipe.

TODO(recipe owner): implement KV pool/mapping/state construction and the
single-call ``thop_attention`` closure.  This stub keeps core imports
resolvable in the integration worktree.
"""

from __future__ import annotations

from typing import Any


def build_thop_attention_state(*args: Any, **kwargs: Any) -> Any:
    """Placeholder for the recipe owner's explicit-state builder."""
    raise NotImplementedError("TODO(recipe owner): implement thop_attention state/KV cache recipe")
