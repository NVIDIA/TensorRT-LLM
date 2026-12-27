# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GLM-5.2 checkpoint normalization and target-owned loading."""

from __future__ import annotations

import copy
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, NamedTuple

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
from tensorrt_llm.quantization.utils.fp4_utils import NVFP4_SF_VEC_SIZE

if TYPE_CHECKING:
    from transformers import PretrainedConfig

    from tensorrt_llm._torch.model_config import ModelConfig

    from ._experts import Glm52MegaMoENvfp4Experts
    from ._weight_loader import CheckpointWeights
    from .modeling import ModelingV2Glm52Nvfp4Sm107HighThroughput


ExpertWeights = Sequence[Mapping[str, torch.Tensor]]


def _local_expert_ids(num_experts: int, ep_size: int, ep_rank: int) -> range:
    if ep_size <= 0 or num_experts <= 0 or num_experts % ep_size:
        raise ValueError(f"Cannot split {num_experts} experts evenly across {ep_size} ranks")
    if not 0 <= ep_rank < ep_size:
        raise ValueError(f"ep_rank={ep_rank} is outside [0, {ep_size})")
    count = num_experts // ep_size
    return range(ep_rank * count, (ep_rank + 1) * count)


class GlmCutlassBf16WeightLoader:
    """The MTP layer's local, row-major CUTLASS operands. FC1 is [up | gate]."""

    def __init__(
        self, *, hidden: int, intermediate: int, num_experts: int, ep_size: int, ep_rank: int
    ) -> None:
        self._local_experts = _local_expert_ids(num_experts, ep_size, ep_rank)
        self._hidden = hidden
        self._intermediate = intermediate

    def register(self, module: nn.Module) -> None:
        count = len(self._local_experts)
        hidden, intermediate = self._hidden, self._intermediate
        module.w3_w1_weight = nn.Parameter(
            torch.empty(count, 2 * intermediate, hidden, dtype=torch.bfloat16), requires_grad=False
        )
        module.w2_weight = nn.Parameter(
            torch.empty(count, hidden, intermediate, dtype=torch.bfloat16), requires_grad=False
        )

    @torch.no_grad()
    def load(self, module: nn.Module, weights: ExpertWeights) -> None:
        """Validate the entire shard, then copy into the two halves without a staging tensor."""
        if len(weights) != 1:
            raise ValueError("GLM BF16 experts require one complete checkpoint layer")
        w3_w1 = module.get_parameter("w3_w1_weight")
        w2 = module.get_parameter("w2_weight")
        copies = []
        for slot, expert in enumerate(self._local_experts):
            up, gate = w3_w1[slot].chunk(2)
            for proj, dst in (("w3", up), ("w1", gate), ("w2", w2[slot])):
                key = f"{expert}.{proj}.weight"
                src = weights[0].get(key)
                if src is None or src.shape != dst.shape or src.dtype != dst.dtype:
                    got = None if src is None else (tuple(src.shape), src.dtype)
                    raise ValueError(
                        f"Expected {key} with {tuple(dst.shape)}, {dst.dtype}; got {got}"
                    )
                copies.append((dst, src))
        for dst, src in copies:
            dst.copy_(src, non_blocking=True)
        pageout_copied_weights(w3_w1.device, (src for _, src in copies))


def _scalar_column(
    weights: Mapping[str, torch.Tensor], experts: range, suffix: str
) -> torch.Tensor:
    """Read a complete column of checkpoint scalars, in global expert order."""
    values = []
    for expert in experts:
        key = f"{expert}.{suffix}"
        scale = weights.get(key)
        if scale is None or scale.numel() != 1:
            raise ValueError(f"GLM MegaMoE requires one NVFP4 scalar at {key}")
        values.append(scale.reshape(()))
    return torch.stack(values)


class W(NamedTuple):
    name: str
    shape: tuple[int, ...]
    dtype: torch.dtype


class MoEWeightsSpec(NamedTuple):
    """Declare, pack and bind one GLM layer's local NVFP4 experts."""

    hidden: int
    intermediate: int
    local_experts: int

    def entries(self) -> tuple[W, ...]:
        """Keep the seven kernel planes and both input scales flat on the expert module."""
        planes = megamoe_nvfp4_storage_entries(self.hidden, self.intermediate, self.local_experts)
        return (
            *(W(*entry) for entry in planes),
            W("fc31_input_scale", (), torch.float32),
            W("fc2_input_scale", (), torch.float32),
        )

    def bind_layer(self, module: Glm52MegaMoENvfp4Experts) -> MegaMoECuteDslWeightView:
        """Check the resident bank against the kernel's launch geometry without writing it."""
        moe_launch_layout = build_megamoe_cutedsl_nvfp4_launch_layout(
            self.hidden, self.intermediate, self.local_experts
        )
        planes = dict(module.named_parameters(recurse=False, remove_duplicate=False))
        view = MegaMoECuteDslWeightView.from_planes(planes, layout=moe_launch_layout)
        # GLM packs whole experts. The workspace must request that same layout.
        problem = module._problem
        expected = build_megamoe_cutedsl_nvfp4_launch_layout(
            problem.hidden,
            problem.intermediate,
            problem.local_experts,
            ugpu_weight_layout=problem.ugpu_weight_layout,
        )
        assert_megamoe_nvfp4_weights_match_layout(view, expected)
        return view

    def pack_slots(
        self,
        view: MegaMoECuteDslWeightView,
        weights: Mapping[str, torch.Tensor],
        experts: range,
        slots: slice,
    ) -> None:
        """Pack the checkpoint's global expert IDs into the corresponding local slots."""
        h, i = self.hidden, self.intermediate
        count = len(experts)
        # Fill [up | gate] directly on the destination device. The shared packer
        # interleaves gate/up in groups of 16 and swizzles the corresponding scales.
        fc1 = torch.empty_like(view.fc1_weight[slots])
        fc2 = torch.empty_like(view.fc2_weight[slots])
        fc1_sf = fc1.new_empty((count, 2 * i, h // NVFP4_SF_VEC_SIZE))
        fc2_sf = fc2.new_empty((count, h, i // NVFP4_SF_VEC_SIZE))
        for slot, expert in enumerate(experts):
            for proj, dst, dst_sf in (
                ("w3", fc1[slot, :i], fc1_sf[slot, :i]),
                ("w1", fc1[slot, i:], fc1_sf[slot, i:]),
                ("w2", fc2[slot], fc2_sf[slot]),
            ):
                weight = weights[f"{expert}.{proj}.weight"]
                scale = weights[f"{expert}.{proj}.weight_scale"]
                dst.copy_(weight.contiguous().view(torch.uint8), non_blocking=True)
                dst_sf.copy_(scale.contiguous().view(torch.uint8), non_blocking=True)

        packed = pack_megamoe_nvfp4_weights(
            fc1,
            fc1_sf,
            fc2,
            fc2_sf,
            num_slots=count,
            hidden=h,
            intermediate=i,
            expand_intermediate=2 * i,
        )
        view.fc1_weight[slots].copy_(packed[0])
        view.fc1_weight_sf[slots].copy_(packed[1])
        view.fc2_weight[slots].copy_(packed[2])
        view.fc2_weight_sf[slots].copy_(packed[3])


class GlmMegaMoENvfp4WeightLoader:
    """Prepare NVFP4 operands for one fixed-placement GLM expert-parallel layer.

    Each rank stores only its contiguous slice of experts. Inputs are quantized before
    dispatch, so the FC1 input scale must agree across all ranks.
    """

    # The packer makes several contiguous intermediates. Bound their size even at EP4.
    _SLOT_CHUNK = 16

    def __init__(
        self, *, hidden: int, intermediate: int, num_experts: int, ep_size: int, ep_rank: int
    ) -> None:
        self._experts = range(num_experts)
        self._local_experts = _local_expert_ids(num_experts, ep_size, ep_rank)
        self.spec = MoEWeightsSpec(hidden, intermediate, len(self._local_experts))

    @property
    def local_expert_count(self) -> int:
        return self.spec.local_experts

    def register(self, module: Glm52MegaMoENvfp4Experts) -> None:
        # MetaInitMode defers empty allocations but preserves the initial scale values.
        for name, shape, dtype in self.spec.entries():
            factory = torch.ones if dtype == torch.float32 else torch.empty
            tensor = factory(shape, dtype=dtype)
            module.register_parameter(name, nn.Parameter(tensor, requires_grad=False))
        module.register_parameter("fc31_act_scale", None)

    def _validate_planes(self, weights: Mapping[str, torch.Tensor]) -> None:
        h, i = self.spec.hidden, self.spec.intermediate
        packed_fp4 = getattr(torch, "float4_e2m1fn_x2", torch.uint8)
        for expert in self._local_experts:
            for proj, rows, cols in (("w1", i, h), ("w3", i, h), ("w2", h, i)):
                for suffix, width, dtype in (
                    ("weight", cols // 2, packed_fp4),
                    ("weight_scale", cols // NVFP4_SF_VEC_SIZE, torch.float8_e4m3fn),
                ):
                    key = f"{expert}.{proj}.{suffix}"
                    tensor = weights.get(key)
                    if tensor is None or tensor.shape != (rows, width):
                        raise ValueError(
                            f"GLM MegaMoE requires {key} with shape {(rows, width)} "
                            f"but got {None if tensor is None else tuple(tensor.shape)}"
                        )
                    if tensor.dtype not in (torch.uint8, torch.int8, dtype):
                        raise TypeError(
                            f"{key} must contain {dtype} or its packed bytes, got {tensor.dtype}"
                        )

    def _pre_quant_scale(
        self, weights: Mapping[str, torch.Tensor], device: torch.device
    ) -> torch.Tensor | None:
        if not any(key.endswith((".w1.pre_quant_scale", ".w3.pre_quant_scale")) for key in weights):
            return None

        def shared(proj: str) -> torch.Tensor:
            # Each rank scales its inputs before dispatch to any expert. Validate
            # the complete layer together to avoid synchronizing per expert.
            suffix = f"{proj}.pre_quant_scale"
            vectors = []
            for expert in self._experts:
                key = f"{expert}.{suffix}"
                scale = weights.get(key)
                if scale is None or scale.shape != (self.spec.hidden,):
                    raise ValueError(f"{key} must have shape ({self.spec.hidden},)")
                vectors.append(scale)
            scales = torch.stack(vectors)
            matches = torch.isclose(scales, scales[0]).all(dim=1)
            if not matches.all():
                mismatch = int((~matches).nonzero()[0, 0])
                raise ValueError(f"{mismatch}.{suffix} must match 0.{suffix} across all experts")
            return scales[0]

        scale = torch.maximum(shared("w1"), shared("w3"))
        return scale.to(device=device, dtype=torch.bfloat16).unsqueeze(0)

    def _load_scales(
        self, module: Glm52MegaMoENvfp4Experts, weights: Mapping[str, torch.Tensor]
    ) -> None:
        local = self._local_experts
        # Exports without an FC1 input-scale family use the unit multiplier. If any
        # projection supplies it, both halves must agree for every expert, including peers.
        if any(key.endswith((".w1.input_scale", ".w3.input_scale")) for key in weights):
            w1 = _scalar_column(weights, self._experts, "w1.input_scale")
            w3 = _scalar_column(weights, self._experts, "w3.input_scale")
            if not torch.allclose(w1, w3):
                expert = int((~torch.isclose(w1, w3)).nonzero()[0, 0])
                raise ValueError(f"Expert {expert}: w1_input_scale != w3_input_scale")
            fc31_input_scale = w1.max().reciprocal().float()
        else:
            fc31_input_scale = torch.ones_like(module.fc31_input_scale)

        w2 = _scalar_column(weights, self._experts, "w2.input_scale")
        w1_ws2 = _scalar_column(weights, local, "w1.weight_scale_2")
        w3_ws2 = _scalar_column(weights, local, "w3.weight_scale_2")
        w2_ws2 = _scalar_column(weights, local, "w2.weight_scale_2")
        if not torch.allclose(w1_ws2, w3_ws2):
            logger.warning(
                "GLM MegaMoE: w1_weight_scale_2 != w3_weight_scale_2; selecting the larger "
                "value for each mismatched expert. Accuracy may be affected."
            )
            w1_ws2 = torch.where(
                torch.isclose(w1_ws2, w3_ws2), w1_ws2, torch.maximum(w1_ws2, w3_ws2)
            )
        act_scale = self._pre_quant_scale(weights, module.fc31_input_scale.device)

        # Keep the reciprocal order of the checkpoint conversion. Unlike the input
        # quantizer, the fused FC1 epilogue requantizes with each slot's own w2 scale.
        local_w2 = w2[local.start : local.stop].float()
        module.fc31_input_scale.copy_(fc31_input_scale)
        module.fc2_input_scale.copy_(w2.max().reciprocal())
        module.fc1_norm_const.copy_(local_w2.to(module.fc1_norm_const.device).reciprocal())
        gate_inv = (1.0 / w1_ws2).to(module.fc31_input_scale.device)
        module.fc31_alpha.copy_(1.0 / (module.fc31_input_scale.view(1) * gate_inv))
        down_inv = (1.0 / w2_ws2).to(local_w2.device)
        module.fc2_alpha.copy_(1.0 / (local_w2.reciprocal() * down_inv))
        if act_scale is not None:
            if module.fc31_act_scale is None:
                module.fc31_act_scale = nn.Parameter(act_scale, requires_grad=False)
            else:
                module.fc31_act_scale.copy_(act_scale)

    @torch.no_grad()
    def load(self, module: Glm52MegaMoENvfp4Experts, weights: ExpertWeights) -> None:
        """Load one layer's normalized ``<global expert id>.w{1,2,3}.*`` checkpoint keys."""
        if len(weights) != 1:
            raise ValueError("GLM MegaMoE expects one complete layer of expert weights")
        checkpoint = weights[0]
        self._validate_planes(checkpoint)
        view = self.spec.bind_layer(module)
        self._load_scales(module, checkpoint)
        for start in range(0, self.local_expert_count, self._SLOT_CHUNK):
            slots = slice(start, start + self._SLOT_CHUNK)
            self.spec.pack_slots(view, checkpoint, self._local_experts[slots], slots)
        pageout_copied_weights(
            view.fc1_weight.device,
            (
                checkpoint[f"{e}.{proj}.weight"]
                for e in self._local_experts
                for proj in ("w3", "w1", "w2")
            ),
        )
        module.weight_view = view

    def bind(self, module: Glm52MegaMoENvfp4Experts) -> None:
        """Bind the current parameters, including read-only GMS mappings, without writing them."""
        module.weight_view = self.spec.bind_layer(module)


def normalize_model_config(
    model_config: ModelConfig[PretrainedConfig],
) -> ModelConfig[PretrainedConfig]:
    """Normalize checkpoint names and the engine-facing config alias for GLM.

    - Legacy checkpoints name the fused q_a / kv_a projection ``fused_a`` in their
      per-module quant config; the modules call it ``kv_a_proj_with_mqa``.
    - Preserve the engine-facing ``deepseek_v32`` config alias for GLM's
      MLA attention with the DSA indexer.
    """
    if model_config.quant_config_dict is not None:
        model_config = copy.deepcopy(model_config)
        quant_config_dict = {}
        for key, val in model_config.quant_config_dict.items():
            key_split = key.split(".")
            if key_split[-1] == "fused_a":
                key = ".".join(key_split[:-1] + ["kv_a_proj_with_mqa"])
            quant_config_dict[key] = val
        model_config._frozen = False
        model_config.quant_config_dict = quant_config_dict
        model_config._frozen = True
    if model_config.pretrained_config.model_type == "glm_moe_dsa":
        model_config._frozen = False
        model_config.pretrained_config.model_type = "deepseek_v32"
        model_config._frozen = True
    return model_config


def load_weights(
    model: ModelingV2Glm52Nvfp4Sm107HighThroughput, weights: CheckpointWeights
) -> None:
    from ._weight_loader import Glm52WeightLoader

    Glm52WeightLoader(model).load_weights(weights)
