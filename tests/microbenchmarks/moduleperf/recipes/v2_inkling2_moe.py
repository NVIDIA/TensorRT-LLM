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

"""Inkling2 router + experts chain recipe.

TODO(recipe owner): implement the P0 chain recipe that materializes router and
expert weights, calls ``inkling2_router``, and feeds its outputs to
``inkling2_nvfp4_experts``.  This stub keeps core imports resolvable.
"""

from __future__ import annotations

from typing import Any


def build_inkling2_router_experts_chain(*args: Any, **kwargs: Any) -> Any:
    """Placeholder for the recipe owner's chain builder."""
    raise NotImplementedError(
        "TODO(recipe owner): implement inkling2 router+experts chain construction"
    )
