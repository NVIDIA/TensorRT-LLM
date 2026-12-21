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
"""Exercise MiniMax DEP's checkpoint-to-launch contract with CPU tensors."""

import importlib.util
from collections.abc import Iterable
from pathlib import Path

import pytest
import torch
from torch import nn
from transformers import PretrainedConfig

from tensorrt_llm._torch.model_config import ModelConfig
from tensorrt_llm._torch.modeling_v2._router_index import NoTarget
from tensorrt_llm._torch.modeling_v2.models import minimax_m3
from tensorrt_llm._torch.modeling_v2.weight_layout.moe.mega_moe import (
    build_megamoe_cutedsl_nvfp4_launch_layout,
)
from tensorrt_llm._torch.models import modeling_utils
from tensorrt_llm._torch.models.checkpoints.base_weight_loader import ConsumableWeightsDict
from tensorrt_llm._torch.models.modeling_minimaxm3 import MiniMaxM3VLForConditionalGeneration
from tensorrt_llm.mapping import Mapping

pytestmark = pytest.mark.cpu_only

_package = Path(__file__).parent.name
try:
    _target = importlib.import_module(f"{minimax_m3.__name__}.{_package}.modeling")
    dep = importlib.import_module(f"{minimax_m3.__name__}.{_package}.weights")
except NoTarget:
    # The package initializer requires SM107 ops. The base VL mapper and DEP loader run on CPU.
    _target = None
    _source = Path(minimax_m3.__file__).parent / _package / "weights.py"
    _spec = importlib.util.spec_from_file_location("_m31_dep_weights", _source)
    assert _spec is not None and _spec.loader is not None
    dep = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(dep)

# Five local slots exercise a final partial pack. The down projection needs SF row padding.
HIDDEN, INTERMEDIATE = 192, 64
LOCAL, EP_RANK, EP_SIZE = 5, 2, 4
LOCAL_IDS = range(EP_RANK * LOCAL, (EP_RANK + 1) * LOCAL)


@pytest.fixture
def checkpoint() -> dict[str, torch.Tensor]:
    """Mapped weights for the local shard and FC1 input scales for all experts."""
    source = {}
    for expert in range(EP_SIZE * LOCAL):
        # Only a remote expert has the largest input scale.
        for projection in ("w1", "w3"):
            source[f"{expert}.{projection}.input_scale"] = torch.tensor(4.0 if expert == 0 else 0.5)

    rng = torch.Generator().manual_seed(17)
    for slot, expert in enumerate(LOCAL_IDS):
        for projection in ("w1", "w3", "w2"):
            n, k = (HIDDEN, INTERMEDIATE) if projection == "w2" else (INTERMEDIATE, HIDDEN)
            prefix = f"{expert}.{projection}"
            data = torch.randint(256, (n, k // 2), generator=rng, dtype=torch.uint8)
            scales = torch.randint(1, 127, (n, k // 16), generator=rng, dtype=torch.uint8)
            source[f"{prefix}.weight"] = data.view(torch.float4_e2m1fn_x2)
            source[f"{prefix}.weight_scale"] = scales.view(torch.float8_e4m3fn)
        source[f"{expert}.w1.weight_scale_2"] = torch.tensor(2.0**slot)
        source[f"{expert}.w3.weight_scale_2"] = torch.tensor(2.0 ** (4 - slot))
        source[f"{expert}.w2.weight_scale_2"] = torch.tensor(0.5 + slot)
        source[f"{expert}.w2.input_scale"] = torch.tensor(2.0 ** (-slot))
    return source


def _mapped(source: dict[str, torch.Tensor], idx: int = 3) -> dict[str, torch.Tensor]:
    return {f"{idx}.{name}": value for name, value in source.items()}


def test_dep_loads_local_experts_and_binds_resident_planes(
    checkpoint: dict[str, torch.Tensor], monkeypatch: pytest.MonkeyPatch
) -> None:
    spec = dep.MoEWeightsSpec(HIDDEN, INTERMEDIATE, LOCAL)
    weights = dep.ExpertWeights(spec, ep_rank=EP_RANK, ep_size=EP_SIZE, layer_ids=(3,))
    projections = set()

    def record_projections(device: torch.device, sources: Iterable[torch.Tensor]) -> None:
        assert device == weights["3_mega_fc1_weight"].device
        projections.update(src.data_ptr() for src in sources)

    monkeypatch.setattr(dep, "pageout_copied_weights", record_projections)
    weights.load_weights([_mapped(checkpoint)])
    assert projections == {v.data_ptr() for k, v in checkpoint.items() if k.endswith(".weight")}
    bound = weights.bind_layer(3)
    packed = bound.weight_view
    layout = build_megamoe_cutedsl_nvfp4_launch_layout(HIDDEN, INTERMEDIATE, LOCAL)
    assert packed.layout.fingerprint() == layout.fingerprint()
    assert bound.pre_scale is None
    assert not isinstance(bound.input_scale, nn.Parameter)
    assert bound.input_scale.data_ptr() == weights["3_fc31_input_scale"].data_ptr()

    def stack(key: str) -> torch.Tensor:
        return torch.stack([checkpoint[f"{idx}.{key}"].view(torch.uint8) for idx in LOCAL_IDS])

    up, gate = stack("w3.weight"), stack("w1.weight")
    fc1, sf1, _ = layout.apply_fc1(
        torch.cat((up, gate), dim=1),
        torch.cat((stack("w3.weight_scale"), stack("w1.weight_scale")), dim=1).view(
            torch.float8_e4m3fn
        ),
    )
    fc2, sf2, _ = layout.apply_fc2(
        stack("w2.weight"), stack("w2.weight_scale").view(torch.float8_e4m3fn)
    )
    assert torch.equal(packed.fc1_weight, fc1)
    assert torch.equal(packed.fc2_weight, fc2)
    assert sf1 is not None and torch.equal(packed.fc1_weight_sf, sf1)
    assert sf2 is not None and torch.equal(packed.fc2_weight_sf, sf2)
    # Same shape, different coordinates. The first two 16-row atoms are gate then up.
    assert not torch.equal(packed.fc1_weight, torch.cat((up, gate), dim=1))
    assert torch.equal(packed.fc1_weight[:, :16], gate[:, :16])
    assert torch.equal(packed.fc1_weight[:, 16:32], up[:, :16])
    torch.testing.assert_close(bound.input_scale, torch.tensor(0.25))
    torch.testing.assert_close(packed.fc31_alpha, torch.tensor([64.0, 32.0, 16.0, 32.0, 64.0]))
    torch.testing.assert_close(packed.fc1_norm_const, torch.tensor([1.0, 2.0, 4.0, 8.0, 16.0]))
    torch.testing.assert_close(packed.fc2_alpha, torch.tensor([0.5, 0.75, 0.625, 0.4375, 0.28125]))

    # A GMS reader binds mapped tensors without repacking or mutating any plane.
    resident = nn.Parameter(packed.fc2_weight.clone(), requires_grad=False)
    weights["3_mega_fc2_weight"] = resident
    weights["3_fc31_input_scale"] = nn.Parameter(torch.tensor(0.5), requires_grad=False)
    versions = {name: t._version for name, t in weights.items()}
    rebound = weights.bind_layer(3)
    assert rebound.weight_view.fc2_weight is resident
    assert rebound.weight_view.fc1_weight is weights["3_mega_fc1_weight"]
    assert rebound.input_scale.data_ptr() == weights["3_fc31_input_scale"].data_ptr()
    torch.testing.assert_close(rebound.input_scale, torch.tensor(0.5))
    assert versions == {name: t._version for name, t in weights.items()}

    wrong = resident[..., :1].expand_as(resident)
    weights["3_mega_fc2_weight"] = nn.Parameter(wrong, requires_grad=False)
    with pytest.raises(ValueError, match="fc2_weight.*strides"):
        weights.bind_layer(3)


def test_dep_rejects_inconsistent_expert_scales(checkpoint: dict[str, torch.Tensor]) -> None:
    spec = dep.MoEWeightsSpec(HIDDEN, INTERMEDIATE, LOCAL)
    weights = dep.ExpertWeights(spec, ep_rank=EP_RANK, ep_size=EP_SIZE, layer_ids=(3,))
    with pytest.raises(ValueError, match="gate and up input scales"):
        weights.load_weights([_mapped({**checkpoint, "0.w1.input_scale": torch.tensor(1.0)})])

    # A one-byte scale of the wrong format cannot be reinterpreted as E4M3.
    key = f"{LOCAL_IDS[-1]}.w2.weight_scale"
    with pytest.raises(ValueError, match=key):
        weights.load_weights(
            [_mapped({**checkpoint, key: checkpoint[key].view(torch.float8_e5m2)})]
        )


def test_dep_requires_common_channel_scales_before_dispatch(
    checkpoint: dict[str, torch.Tensor],
) -> None:
    spec = dep.MoEWeightsSpec(HIDDEN, INTERMEDIATE, LOCAL)
    weights = dep.ExpertWeights(spec, ep_rank=EP_RANK, ep_size=EP_SIZE, layer_ids=(3,))
    gate = torch.tensor([2.0, 0.5]).repeat(HIDDEN // 2)
    up = torch.tensor([0.25, 4.0]).repeat(HIDDEN // 2)
    for expert in range(EP_SIZE * LOCAL):
        checkpoint[f"{expert}.w1.pre_quant_scale"] = gate
        checkpoint[f"{expert}.w3.pre_quant_scale"] = up
    # The sender's input is shared even with experts on another rank.
    with pytest.raises(ValueError, match="common w3.pre_quant_scale"):
        weights.load_weights([_mapped({**checkpoint, "1.w3.pre_quant_scale": up * 2})])

    weights.load_weights([_mapped(checkpoint)])
    expected = torch.tensor([2.0, 4.0], dtype=torch.bfloat16).repeat(1, HIDDEN // 2)
    pre_scale = weights.bind_layer(3).pre_scale
    assert pre_scale is not None and not isinstance(pre_scale, nn.Parameter)
    assert pre_scale.data_ptr() == weights["3_fc31_act_scale"].data_ptr()
    torch.testing.assert_close(pre_scale, expected)


def _compressed(checkpoint: dict[str, torch.Tensor], idx: int) -> dict[str, torch.Tensor]:
    """Build the VL checkpoint before prefix removal and compressed-tensors scale conversion."""
    result = {}
    for name, tensor in checkpoint.items():
        if name.endswith(".weight"):
            name += "_packed"
            tensor = tensor.view(torch.uint8)
        elif name.endswith(".input_scale"):
            name = name.replace(".input_scale", ".input_global_scale")
            tensor = tensor.reciprocal()
        elif name.endswith(".weight_scale_2"):
            name = name.replace(".weight_scale_2", ".weight_global_scale")
            tensor = tensor.reciprocal()
        result[f"language_model.model.layers.{idx}.block_sparse_moe.experts.{name}"] = tensor
    return result


def test_dep_loads_compressed_vl_weights_into_one_table(
    checkpoint: dict[str, torch.Tensor], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(modeling_utils, "local_mpi_rank", lambda: 0)
    monkeypatch.setattr(torch.cuda, "set_device", lambda device: None)
    model_type = (
        _target.ModelingV2MiniMaxM31FlashNvfp4Sm107Dep
        if _target
        else MiniMaxM3VLForConditionalGeneration
    )
    model = model_type.__new__(model_type)
    nn.Module.__init__(model)
    model.model_config = ModelConfig(
        pretrained_config=PretrainedConfig(),
        mapping=Mapping(
            world_size=EP_SIZE,
            rank=EP_RANK,
            tp_size=EP_SIZE,
            moe_ep_size=EP_SIZE,
            moe_tp_size=1,
            enable_attention_dp=True,
        ),
        skip_create_weights_in_init=True,
    )
    model.vision_tower = None
    model.spec_config = None
    model.model = nn.Module()
    model.model.layers = nn.ModuleList()
    spec = dep.MoEWeightsSpec(HIDDEN, INTERMEDIATE, LOCAL)
    with modeling_utils.MetaInitMode():
        model.moe_weights = dep.ExpertWeights(
            spec, ep_rank=EP_RANK, ep_size=EP_SIZE, layer_ids=(3, 11)
        )
        model.__post_init__()
    weights = model.moe_weights
    assert weights["3_mega_fc1_weight"].is_meta
    weights.to_empty(device="cpu")
    params_map = None if _target else dep.EXPERT_PARAMS_MAP
    if _target:
        # The generic loader skips modules with no matching weights at all.
        with pytest.raises(ValueError, match="no routed expert weights"):
            model.load_weights({})
    first = _compressed(checkpoint, 3)
    with pytest.raises(ValueError, match="layers .*11"):
        model.load_weights(ConsumableWeightsDict(first.copy()), params_map=params_map)
    assert not weights.loaded
    later = _compressed(
        {
            **checkpoint,
            "0.w1.input_scale": torch.tensor(8.0),
            "0.w3.input_scale": torch.tensor(8.0),
        },
        11,
    )
    model.load_weights(ConsumableWeightsDict({**later, **first}), params_map=params_map)
    assert weights.loaded
    assert list(weights.children()) == []
    earlier = weights.bind_layer(3).weight_view
    last = weights.bind_layer(11).weight_view
    assert earlier.fc31_alpha is weights["3_fc31_alpha"]
    assert last.fc31_alpha is weights["11_fc31_alpha"]
    torch.testing.assert_close(last.fc31_alpha, 2 * earlier.fc31_alpha)
    torch.testing.assert_close(last.fc31_alpha, torch.tensor([128.0, 64.0, 32.0, 64.0, 128.0]))
    assert earlier.fc2_weight.data_ptr() != last.fc2_weight.data_ptr()
    assert torch.equal(earlier.fc2_weight, last.fc2_weight)
