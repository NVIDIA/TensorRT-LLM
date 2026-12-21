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
"""The flat routed-expert parameter table for the MiniMax M3.1 DEP model."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import NamedTuple

import torch
from torch import nn

from tensorrt_llm._torch.mmap_utils import pageout_copied_weights
from tensorrt_llm._torch.modeling_v2.weight_layout.moe.mega_moe import (
    assert_megamoe_nvfp4_weights_match_layout,
    build_megamoe_cutedsl_nvfp4_launch_layout,
)
from tensorrt_llm._torch.moe.core.mega_moe.cutedsl import (
    MegaMoECuteDslWeightView,
    megamoe_nvfp4_storage_entries,
    pack_megamoe_nvfp4_weights,
)
from tensorrt_llm.logger import logger

EXPERT_PARAMS_MAP = {
    r"^model\.layers\.(\d+)\.block_sparse_moe\.experts\.(.*)$": r"moe_weights.\1.\2",
}


class W(NamedTuple):
    name: str
    shape: tuple[int, ...]
    dtype: torch.dtype


class MoEWeightsSpec(NamedTuple):
    """The seven kernel planes and one input multiplier shared by all source ranks."""

    hidden: int
    intermediate: int
    local_experts: int

    def entries(self) -> tuple[W, ...]:
        planes = megamoe_nvfp4_storage_entries(self.hidden, self.intermediate, self.local_experts)
        return (
            *(W(*entry) for entry in planes),
            W("fc31_input_scale", (), torch.float32),
        )

    def pack_slots(
        self, source: Mapping[str, torch.Tensor], experts: range, device: torch.device
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Pack one bounded slice of the local shard in [up, gate] source order."""
        h, i = self.hidden, self.intermediate

        def plane(proj: str, scale: bool) -> torch.Tensor:
            suffix = "weight_scale" if scale else "weight"
            dtype = torch.float8_e4m3fn if scale else torch.float4_e2m1fn_x2
            n, k = (h, i) if proj == "w2" else (i, h)
            shape = (n, k // (16 if scale else 2))
            dst = torch.empty((len(experts), *shape), device=device, dtype=torch.uint8)
            for slot, expert in enumerate(experts):
                key = f"{expert}.{proj}.{suffix}"
                value = source[key][...]
                if value.shape != shape or value.dtype not in (torch.uint8, torch.int8, dtype):
                    raise ValueError(
                        f"{key} requires {shape} packed bytes, got {value.shape} {value.dtype}"
                    )
                dst[slot].copy_(value.contiguous().view(torch.uint8), non_blocking=True)
            return dst

        return pack_megamoe_nvfp4_weights(
            torch.cat((plane("w3", False), plane("w1", False)), dim=1),
            torch.cat((plane("w3", True), plane("w1", True)), dim=1),
            plane("w2", False),
            plane("w2", True),
            num_slots=len(experts),
            hidden=h,
            intermediate=i,
            expand_intermediate=2 * i,
        )


class BoundExpertWeights(NamedTuple):
    weight_view: MegaMoECuteDslWeightView
    input_scale: torch.Tensor
    pre_scale: torch.Tensor | None


class ExpertWeights(nn.ParameterDict):
    """One parameter table for every routed layer in the MiniMax DEP target."""

    def __init__(
        self, spec: MoEWeightsSpec, ep_rank: int, ep_size: int, layer_ids: tuple[int, ...]
    ) -> None:
        super().__init__()
        self.spec = spec
        self.loaded = False
        self._layer_ids = layer_ids
        self._entries = spec.entries()
        self._layout = build_megamoe_cutedsl_nvfp4_launch_layout(
            spec.hidden, spec.intermediate, spec.local_experts
        )
        self._all = range(ep_size * spec.local_experts)
        first = ep_rank * spec.local_experts
        self._local = range(first, first + spec.local_experts)
        for idx in layer_ids:
            for name, shape, dtype in self._entries:
                factory = torch.ones if dtype == torch.float32 else torch.empty
                self[f"{idx}_{name}"] = nn.Parameter(
                    factory(shape, dtype=dtype), requires_grad=False
                )

    def _layer(self, layer_idx: int) -> dict[str, torch.Tensor]:
        """Read the current Parameters, which may have been replaced during materialization."""
        return {w.name: self[f"{layer_idx}_{w.name}"] for w in self._entries}

    def bind_layer(self, layer_idx: int) -> BoundExpertWeights:
        """Bind the current expert planes and input scales without registering them twice."""
        layer = self._layer(layer_idx)
        view = MegaMoECuteDslWeightView.from_planes(layer, layout=self._layout)
        assert_megamoe_nvfp4_weights_match_layout(view, self._layout)
        pre_scale = getattr(self, f"{layer_idx}_fc31_act_scale", None)
        return BoundExpertWeights(
            weight_view=view,
            input_scale=layer["fc31_input_scale"].detach(),
            pre_scale=None if pre_scale is None else pre_scale.detach(),
        )

    def load_weights(
        self, weights: Sequence[Mapping[str, torch.Tensor]], allow_partial_loading: bool = False
    ) -> None:
        if allow_partial_loading or len(weights) != 1:
            raise ValueError("MiniMax DEP requires complete expert weights at initial load")
        # The mapper strips moe_weights. Split the remaining layer.expert.proj.field
        # keys once, retaining only references to the checkpoint tensors.
        by_layer: dict[int, dict[str, torch.Tensor]] = {}
        pre_scaled = set()
        for key, value in weights[0].items():
            layer, _, suffix = key.partition(".")
            idx = int(layer)
            by_layer.setdefault(idx, {})[suffix] = value
            if suffix.endswith(".pre_quant_scale"):
                pre_scaled.add(idx)
        missing = set(self._layer_ids) - by_layer.keys()
        if missing:
            raise ValueError(f"Missing MiniMax DEP expert weights for layers {sorted(missing)}")
        for idx in self._layer_ids:
            self._load_layer(idx, by_layer.pop(idx), idx in pre_scaled)
        self.loaded = True

    @torch.no_grad()
    def _load_layer(self, idx: int, source: Mapping[str, torch.Tensor], pre_scaled: bool) -> None:
        layer = self._layer(idx)

        def column(experts: range, key: str) -> torch.Tensor:
            return torch.stack([source[f"{e}.{key}"][...].reshape(()) for e in experts]).float()

        # The source quantizes before dispatch. Every rank therefore needs the
        # same FC1 maximum, whereas FC2 uses each resident slot's own scale.
        gate = column(self._all, "w1.input_scale")
        if not torch.allclose(gate, column(self._all, "w3.input_scale")):
            raise ValueError("MiniMax DEP requires matching gate and up input scales")
        gate_scale = column(self._local, "w1.weight_scale_2")
        up_scale = column(self._local, "w3.weight_scale_2")
        if not torch.allclose(gate_scale, up_scale):
            logger.warning_once(
                "MiniMax DEP uses the larger mismatched gate/up weight scale.", key="m31_gate_scale"
            )
            gate_scale = torch.where(
                torch.isclose(gate_scale, up_scale), gate_scale, torch.maximum(gate_scale, up_scale)
            )
        multiplier = gate.max().reciprocal()
        norm = column(self._local, "w2.input_scale").reciprocal()
        layer["fc31_input_scale"].copy_(multiplier)
        layer["fc31_alpha"].copy_((multiplier * gate_scale.reciprocal()).reciprocal())
        layer["fc1_norm_const"].copy_(norm)
        layer["fc2_alpha"].copy_(
            (norm * column(self._local, "w2.weight_scale_2").reciprocal()).reciprocal()
        )
        if pre_scaled:

            def shared(proj: str) -> torch.Tensor:
                key = f"{proj}.pre_quant_scale"
                ref = source[f"0.{key}"][...]
                if ref.shape != (self.spec.hidden,) or not all(
                    torch.allclose(ref, source[f"{e}.{key}"][...]) for e in self._all
                ):
                    raise ValueError(f"MiniMax DEP requires a common {key} across all experts")
                return ref

            scale = torch.maximum(shared("w1"), shared("w3"))
            self[f"{idx}_fc31_act_scale"] = nn.Parameter(
                scale.to(device=layer["fc31_alpha"].device, dtype=torch.bfloat16).unsqueeze(0),
                requires_grad=False,
            )

        # Bound the temporary packed bank independently of the EP degree.
        for start in range(0, self.spec.local_experts, 4):
            slots = slice(start, start + 4)
            packed = self.spec.pack_slots(
                source, self._local[slots], layer["mega_fc1_weight"].device
            )
            for key, value in zip(
                ("mega_fc1_weight", "mega_fc1_weight_sf", "mega_fc2_weight", "mega_fc2_weight_sf"),
                packed,
                strict=True,
            ):
                layer[key][slots].copy_(value)
            del packed, value
        pageout_copied_weights(
            layer["mega_fc1_weight"].device,
            (source[f"{e}.{proj}.weight"] for e in self._local for proj in ("w3", "w1", "w2")),
        )

    def pre_reload_weights(self) -> None:
        raise NotImplementedError("MiniMax DEP does not support incremental expert refits")
