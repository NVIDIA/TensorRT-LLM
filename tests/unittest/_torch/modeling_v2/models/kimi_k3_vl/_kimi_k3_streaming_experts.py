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
"""Indexed NVFP4 expert checkpoint fixtures and the byte-parity check used by Kimi targets."""

import json
from importlib import import_module
from pathlib import Path

import torch
from safetensors.torch import save_file
from torch import nn

from tensorrt_llm._torch.modeling_v2.models.kimi_k3_vl.common.weights import K3Nvfp4Experts
from tensorrt_llm._torch.modeling_v2.models.kimi_k3_vl.ops.moe.k3r_experts import (
    k3_expert_launch_layout,
)
from tensorrt_llm._torch.modeling_v2.weight_layout.moe.registry import build_moe_weight_layout
from tensorrt_llm._torch.models.checkpoints.hf.weight_loader import HfWeightLoader
from tensorrt_llm.models.modeling_utils import QuantConfig
from tensorrt_llm.quantization import QuantAlgo

_HIDDEN = 256
_K3 = "tensorrt_llm._torch.modeling_v2.models.kimi_k3_vl"


def _layer(
    target: str,
    tp: int,
    ep: int,
    num_experts: int = 8,
    *,
    hidden: int = _HIDDEN,
    tp_rank: int | None = None,
) -> K3Nvfp4Experts:
    weights = import_module(f"{_K3}.kimi_k3_nvfp4__sm_107__{target}.weights")
    # The last TP2 shard needs both FC1 halves and the FC2 block-scale bytes padded.
    kernels = "CUTEDSL" if target == "tp1" else "CUTEDSL_FC12"
    intermediate = 448 if tp == 2 else (128 if target == "tp1" else 256)
    spec = weights.moe_weights_spec(hidden, intermediate, tp_size=tp)
    layer = K3Nvfp4Experts(
        num_experts=num_experts,
        tp_size=tp,
        tp_rank=tp - 1 if tp_rank is None else tp_rank,
        ep_size=ep,
        ep_rank=ep - 1,
        weights_spec=spec,
        expected_layout=k3_expert_launch_layout(kernels, hidden, intermediate, tp, 107),
    )
    layer.create_weights()
    return layer


def _checkpoint(expert: int, intermediate: int, hidden: int = _HIDDEN) -> dict[str, torch.Tensor]:
    generator = torch.Generator().manual_seed(1107 + expert)
    result = {}
    for proj, n, k in (
        ("w1", intermediate, hidden),
        ("w3", intermediate, hidden),
        ("w2", hidden, intermediate),
    ):
        result[f"{proj}_weight"] = torch.randint(
            0, 256, (n, k // 2), dtype=torch.uint8, generator=generator
        )
        result[f"{proj}_weight_scale"] = torch.randint(
            1, 100, (n, k // 16), dtype=torch.uint8, generator=generator
        ).view(torch.float8_e4m3fn)
        result[f"{proj}_weight_scale_2"] = torch.tensor(
            float(2 ** (expert + (1 if proj == "w2" else 0)))
        )
        result[f"{proj}_input_scale"] = torch.tensor(
            (1 + expert % 2) * (1.0 if proj == "w2" else 0.25)
        )
    return result


def _stream(
    target: str,
    layer: K3Nvfp4Experts,
    directory: Path,
    *,
    checkpoint: list[dict[str, torch.Tensor]] | None = None,
) -> list[dict[str, torch.Tensor]]:
    """Use the target's indexed safetensors loader, finalizing on its last local expert."""
    package = f"{_K3}.kimi_k3_nvfp4__sm_107__{target}"
    weights_io = import_module(f"{package}.weights")
    modeling = import_module(f"{package}.modeling")
    # Only the routed experts are needed for _load_expert_slices. Keep the target's
    # prepare/finalize methods, without constructing attention or collective workspaces.
    moe = modeling.K3MoERuntime.__new__(modeling.K3MoERuntime)
    nn.Module.__init__(moe)
    moe.routed_experts = nn.Module()
    moe.routed_experts.backend = layer
    moe.local_expert_ids = tuple(layer.initial_local_expert_ids)
    moe.expert_ckpt_spec = modeling._k3_expert_ckpt_spec(
        QuantConfig(quant_algo=QuantAlgo.NVFP4, group_size=16)
    )
    base = "model.layers.0.block_sparse_moe.experts"
    per_slot = (
        checkpoint
        if checkpoint is not None
        else [
            _checkpoint(e, layer.intermediate_size_per_partition * layer.tp_size, layer.hidden_size)
            for e in moe.local_expert_ids
        ]
    )
    tensors = {
        f"{base}.{expert}.{name.replace('_', '.', 1)}": value
        for expert, parts in zip(moe.local_expert_ids, per_slot, strict=True)
        for name, value in parts.items()
    }
    directory.mkdir(exist_ok=True)
    filename = "model.safetensors"
    save_file(tensors, directory / filename)
    (directory / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": dict.fromkeys(tensors, filename)})
    )
    source = HfWeightLoader()._load_lazy_safetensors(str(directory))
    weights_io.KimiK3DefaultTextWeights._load_expert_slices(moe, source, [(0, moe, base)])
    return per_slot


def check_streaming_expert_bytes(
    target: str, tp: int, ep: int, impl: str, tmp_path: Path, *, tp_rank: int = 0
) -> None:
    layer = _layer(target, tp, ep, tp_rank=tp_rank)
    assert layer.weights_spec.impl_id == impl
    assert layer.weights_spec.sm == 107
    assert {n: (t.shape, t.dtype) for n, t in layer.named_parameters()} == {
        w.name: (w.shape, w.dtype) for w in layer.weights_spec.entries(8 // ep)
    }
    weights = _stream(target, layer, tmp_path)
    bound = layer.bound_weights
    assert (bound.slot_start, bound.expert_size_per_partition) == (8 - 8 // ep, 8 // ep)
    intermediate = layer.intermediate_size_per_partition
    padded = ((intermediate + 63) // 64) * 64
    reference = build_moe_weight_layout(impl, hidden_size=_HIDDEN, inter_part=padded, sm=107)
    first = tp_rank * intermediate
    end = first + intermediate

    def padded_half(tensor: torch.Tensor) -> torch.Tensor:
        shard = tensor[first:end]
        return torch.cat((shard, shard.new_zeros((padded - intermediate, shard.shape[1]))))

    for slot, parts in enumerate(weights):
        up, gate = padded_half(parts["w3_weight"]), padded_half(parts["w1_weight"])
        su, sg = padded_half(parts["w3_weight_scale"]), padded_half(parts["w1_weight_scale"])
        fc1, sf1, _ = reference.apply_fc1(torch.cat((up, gate)), torch.cat((su, sg)))
        fc2, sf2, _ = reference.apply_fc2(
            parts["w2_weight"][:, first // 2 : end // 2].contiguous(),
            parts["w2_weight_scale"][:, first // 16 : end // 16].contiguous(),
        )
        assert torch.equal(bound.w3_w1_weight[slot], fc1)
        assert torch.equal(bound.fc1_weight_scale[slot], sf1)
        assert torch.equal(bound.w2_weight[slot], fc2)
        assert torch.equal(bound.fc2_weight_scale[slot], sf2)
        assert bound.fc1_global_scale[slot] == parts["w1_weight_scale_2"] * 0.5
        assert bound.fc2_global_scale[slot] == parts["w2_weight_scale_2"] * 2
    assert layer.fc31_input_scale == 2 and layer.fc2_input_scale == 0.5
