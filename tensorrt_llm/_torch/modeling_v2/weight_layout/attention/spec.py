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
"""Attention-specific layout data structures."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import torch

from .. import transform as wt

__all__ = [
    "MlaWeightLayout",
]

_KvBGroupOrder = Literal["k_then_v", "interleaved"]


@dataclass(frozen=True)
class MlaWeightLayout:
    """Reference recipes for MLA attention projections and absorption views."""

    kv_b_group_order: _KvBGroupOrder
    dtype: torch.dtype
    has_q_lora: bool
    q_a_proj: wt.WeightTransform | None
    q_a_layernorm: wt.WeightTransform | None
    q_b_proj: wt.WeightTransform
    kv_a_proj_with_mqa: wt.WeightTransform
    kv_a_layernorm: wt.WeightTransform
    kv_b_storage: wt.WeightTransform
    kv_b_proj: wt.WeightTransform
    k_b_proj_trans: wt.WeightTransform
    v_b_proj_trans: wt.WeightTransform
    o_proj: wt.WeightTransform

    def _transforms(self) -> dict[str, wt.WeightTransform | None]:
        return {
            "q_a_proj": self.q_a_proj,
            "q_a_layernorm": self.q_a_layernorm,
            "q_b_proj": self.q_b_proj,
            "kv_a_proj_with_mqa": self.kv_a_proj_with_mqa,
            "kv_a_layernorm": self.kv_a_layernorm,
            "kv_b_storage": self.kv_b_storage,
            "kv_b_proj": self.kv_b_proj,
            "k_b_proj_trans": self.k_b_proj_trans,
            "v_b_proj_trans": self.v_b_proj_trans,
            "o_proj": self.o_proj,
        }

    def to_dict(self) -> dict[str, object]:
        return {
            "kv_b_group_order": self.kv_b_group_order,
            "dtype": str(self.dtype).removeprefix("torch."),
            "has_q_lora": self.has_q_lora,
            **{
                name: None if tf is None else tf.to_dict()
                for name, tf in self._transforms().items()
            },
        }

    def fingerprint(self) -> str:
        return wt.layout_fingerprint(self)

    def diff_summary(self, other: MlaWeightLayout) -> str:
        return wt.layout_diff_summary(self, other)
