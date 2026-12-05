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

"""FP4 block-scale MoE operand/layout recipe.

TODO(recipe owner): implement deterministic NVFP4 operand generation and the
packed/shuffled/swizzled FC1/FC2 layout required by the catalog op.  This stub
keeps core imports resolvable in the integration worktree.
"""

from __future__ import annotations

from typing import Any


def build_fp4_block_scale_operands(*args: Any, **kwargs: Any) -> Any:
    """Placeholder for the recipe owner's operand builder."""
    raise NotImplementedError(
        "TODO(recipe owner): implement fp4_block_scale operand/layout generation"
    )
