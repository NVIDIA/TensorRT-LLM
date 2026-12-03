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

import math
from dataclasses import asdict, dataclass


# [numLayers, kv_factor, heads, tokens, dims_per_head]
@dataclass
class AttentionInfo:
    kv_heads_per_rank: int
    tokens_per_block: int
    # A list, one entry per layer, when the KV cache manager sizes heads per layer.
    dims_per_head: int | list[int]
    element_bytes: int | float
    enable_attention_dp: bool
    is_mla: bool

    @property
    def kv_factor(self) -> int:
        return 2 if not self.is_mla else 1

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "AttentionInfo":
        """Decode a peer's attention metadata, rejecting fields of the wrong type.

        The head geometry and transfer mappers compute with these fields on
        the executor thread, so a peer's value must have its producer's type.

        Raises:
            ValueError: A field has the wrong type or is out of range.
        """
        info = cls(**data)
        for name in ("kv_heads_per_rank", "tokens_per_block"):
            value = getattr(info, name)
            if type(value) is not int or value < 0:
                raise ValueError(f"AttentionInfo {name} must be a non-negative integer")
        dims = info.dims_per_head
        if not all(
            type(value) is int and value >= 0
            for value in (dims if isinstance(dims, (list, tuple)) else [dims])
        ):
            raise ValueError(
                "AttentionInfo dims_per_head must be a non-negative integer, or a list of them"
            )
        element_bytes = info.element_bytes
        if (
            type(element_bytes) not in (int, float)
            or not math.isfinite(element_bytes)
            or element_bytes < 0
        ):
            raise ValueError("AttentionInfo element_bytes must be a non-negative number")
        for name in ("enable_attention_dp", "is_mla"):
            if type(getattr(info, name)) is not bool:
                raise ValueError(f"AttentionInfo {name} must be a boolean")
        return info
