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
"""CPU contract tests for CUTLASS unquantized MoE and gated-MLP weight layouts."""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace
from typing import cast

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.weight_layout.moe.cutlass import (
    assert_cutlass_unquantized_weights_match_layout,
    build_cutlass_unquantized_launch_layout,
)
from tensorrt_llm._torch.modeling_v2.weight_layout.moe.gated_mlp import (
    assert_nvfp4_gated_mlp_weights_match_layout,
    assert_unquantized_gated_mlp_weights_match_layout,
    build_nvfp4_gated_mlp_layout,
    build_unquantized_gated_mlp_layout,
)
from tensorrt_llm._torch.modeling_v2.weight_layout.moe.registry import build_moe_weight_layout
from tensorrt_llm._torch.modeling_v2.weight_layout.moe.spec import MoEWeightLayout
from tensorrt_llm._torch.moe.core.cutlass.unquantized import (
    CutlassUnquantizedMoEWeights,
    pack_cutlass_unquantized_fc1_weight,
    pack_cutlass_unquantized_fc2_weight,
)
from tensorrt_llm._torch.moe.core.gated_mlp import (
    Nvfp4GatedMlpWeights,
    UnquantizedGatedMlpWeights,
    bind_unquantized_gated_mlp_weights,
    pack_nvfp4_gated_mlp_fc1_scale,
    pack_nvfp4_gated_mlp_fc1_weight,
    pack_nvfp4_gated_mlp_fc2_scale,
    pack_nvfp4_gated_mlp_fc2_weight,
    pack_unquantized_gated_mlp_fc1_weight,
)

pytestmark = pytest.mark.cpu_only


def test_cutlass_unquantized_moe_layout_and_fingerprint_checks() -> None:
    num_experts, hidden, inter = 2, 256, 128
    layout = build_cutlass_unquantized_launch_layout()
    registry_layout = build_moe_weight_layout(
        "cutlass_unquantized", hidden_size=hidden, inter_part=inter
    )
    assert layout.fingerprint() == registry_layout.fingerprint()

    g = torch.Generator().manual_seed(101)
    up = torch.randn((num_experts, inter, hidden), generator=g).bfloat16()
    gate = torch.randn((num_experts, inter, hidden), generator=g).bfloat16()
    down = torch.randn((num_experts, hidden, inter), generator=g).bfloat16()
    bundle = CutlassUnquantizedMoEWeights(
        fc1_weight=pack_cutlass_unquantized_fc1_weight(up, gate),
        fc2_weight=pack_cutlass_unquantized_fc2_weight(down),
        hidden_size=hidden,
        intermediate_size_per_partition=inter,
        dtype=torch.bfloat16,
        layout=layout,
    )
    assert torch.equal(bundle.fc1_weight, torch.cat((up, gate), dim=1))
    assert_cutlass_unquantized_weights_match_layout(bundle, layout)

    # gate_up vs up_gate shares identical tensor shapes; only the attached layout fingerprint
    # catches swapped half order.
    gate_up_layout = replace(layout, fc1_half_order="gate_up")
    with pytest.raises(AssertionError, match="CUTLASS unquantized MoE weight layout mismatch"):
        assert_cutlass_unquantized_weights_match_layout(
            replace(bundle, layout=gate_up_layout), layout
        )
    with pytest.raises(AssertionError, match="layout must be MoEWeightLayout"):
        assert_cutlass_unquantized_weights_match_layout(
            bundle, cast(MoEWeightLayout, SimpleNamespace())
        )
    with pytest.raises(AssertionError, match="weights.layout must be MoEWeightLayout"):
        assert_cutlass_unquantized_weights_match_layout(replace(bundle, layout=object()), layout)
    with pytest.raises(AssertionError, match="CutlassUnquantizedMoEWeights"):
        assert_cutlass_unquantized_weights_match_layout(
            cast(CutlassUnquantizedMoEWeights, SimpleNamespace()), layout
        )
    with pytest.raises(AssertionError, match="fc1_weight must be contiguous"):
        assert_cutlass_unquantized_weights_match_layout(
            replace(
                bundle,
                fc1_weight=bundle.fc1_weight.transpose(0, 1).contiguous().transpose(0, 1),
            ),
            layout,
        )

    fc1_bias = torch.zeros((num_experts, 2 * inter), dtype=torch.bfloat16)
    fc2_bias = torch.zeros((num_experts, hidden), dtype=torch.bfloat16)
    bias_layout = build_cutlass_unquantized_launch_layout(with_bias=True)
    assert_cutlass_unquantized_weights_match_layout(
        replace(bundle, fc1_bias=fc1_bias, fc2_bias=fc2_bias, layout=bias_layout),
        bias_layout,
    )
    with pytest.raises(AssertionError, match="fc1_bias and fc2_bias must both"):
        assert_cutlass_unquantized_weights_match_layout(
            replace(bundle, fc1_bias=fc1_bias, layout=None), bias_layout
        )
    with pytest.raises(AssertionError, match="fc1_bias and fc2_bias must both"):
        assert_cutlass_unquantized_weights_match_layout(
            replace(bundle, fc2_bias=fc2_bias, layout=None), bias_layout
        )

    for bad_hidden, bad_inter in ((132, 72), (128, 66)):
        bad_bundle = CutlassUnquantizedMoEWeights(
            fc1_weight=torch.empty((num_experts, 2 * bad_inter, bad_hidden), dtype=torch.bfloat16),
            fc2_weight=torch.empty((num_experts, bad_hidden, bad_inter), dtype=torch.bfloat16),
            hidden_size=bad_hidden,
            intermediate_size_per_partition=bad_inter,
            dtype=torch.bfloat16,
            layout=layout,
        )
        with pytest.raises(AssertionError, match="divisible by 8"):
            assert_cutlass_unquantized_weights_match_layout(bad_bundle, layout)


def test_nvfp4_and_unquantized_gated_mlp_layouts_and_validation() -> None:
    hidden, inter = 256, 128
    nvfp4_layout = build_nvfp4_gated_mlp_layout()
    g = torch.Generator().manual_seed(202)
    gate_w = torch.randint(256, (inter, hidden // 2), dtype=torch.uint8, generator=g)
    up_w = torch.randint(256, (inter, hidden // 2), dtype=torch.uint8, generator=g)
    down_w = torch.randint(256, (hidden, inter // 2), dtype=torch.uint8, generator=g)
    gate_s = torch.randint(256, (inter, hidden // 16), dtype=torch.uint8, generator=g).view(
        torch.float8_e4m3fn
    )
    up_s = torch.randint(256, (inter, hidden // 16), dtype=torch.uint8, generator=g).view(
        torch.float8_e4m3fn
    )
    down_s = torch.randint(256, (hidden, inter // 16), dtype=torch.uint8, generator=g).view(
        torch.float8_e4m3fn
    )

    fc1_w = pack_nvfp4_gated_mlp_fc1_weight(gate_w, up_w)
    assert torch.equal(fc1_w, torch.cat((gate_w, up_w), dim=0))
    fc1_s = pack_nvfp4_gated_mlp_fc1_scale(gate_s, up_s)
    fc2_w = pack_nvfp4_gated_mlp_fc2_weight(down_w)
    assert torch.equal(fc2_w, down_w)
    fc2_s = pack_nvfp4_gated_mlp_fc2_scale(down_s)

    assert torch.equal(fc1_s, nvfp4_layout.fc1_scale.apply(torch.cat((gate_s, up_s), dim=0)))
    assert torch.equal(fc2_s, nvfp4_layout.fc2_scale.apply(down_s))

    ones = torch.ones((1,), dtype=torch.float32)
    nvfp4_bundle = Nvfp4GatedMlpWeights(
        fc1_weight=fc1_w,
        fc1_weight_scale=fc1_s,
        fc2_weight=fc2_w,
        fc2_weight_scale=fc2_s,
        fc1_input_quant_scale=ones,
        fc1_alpha=ones.clone(),
        fc2_input_quant_scale=ones.clone(),
        fc2_alpha=ones.clone(),
        hidden_size=hidden,
        intermediate_size_per_partition=inter,
        layout=nvfp4_layout,
    )
    assert_nvfp4_gated_mlp_weights_match_layout(nvfp4_bundle, nvfp4_layout)

    with pytest.raises(AssertionError, match="NVFP4 gated MLP weight layout mismatch"):
        assert_nvfp4_gated_mlp_weights_match_layout(
            replace(nvfp4_bundle, layout=replace(nvfp4_layout, fc1_half_order="up_gate")),
            nvfp4_layout,
        )
    with pytest.raises(AssertionError, match="fc1_weight_scale must be torch.uint8 with shape"):
        assert_nvfp4_gated_mlp_weights_match_layout(
            replace(nvfp4_bundle, fc1_weight_scale=fc1_s[:-4].contiguous()),
            nvfp4_layout,
        )

    bf16_layout = build_unquantized_gated_mlp_layout(act_dtype=torch.bfloat16)
    bf16_gate = torch.randn((inter, hidden), generator=g).bfloat16()
    bf16_up = torch.randn((inter, hidden), generator=g).bfloat16()
    bf16_down = torch.randn((hidden, inter), generator=g).bfloat16()
    bf16_bundle = bind_unquantized_gated_mlp_weights(
        fc1_gate_up=pack_unquantized_gated_mlp_fc1_weight(bf16_gate, bf16_up),
        fc2_down=bf16_down,
        hidden_size=hidden,
        intermediate_size_per_partition=inter,
        layout=bf16_layout,
    )
    assert torch.equal(bf16_bundle.fc1_weight, torch.cat((bf16_gate, bf16_up), dim=0).t())
    assert torch.equal(bf16_bundle.fc2_weight, bf16_down.t())
    assert_unquantized_gated_mlp_weights_match_layout(bf16_bundle, bf16_layout)
    with pytest.raises(AssertionError, match="dense column-major"):
        assert_unquantized_gated_mlp_weights_match_layout(
            replace(bf16_bundle, fc1_weight=bf16_bundle.fc1_weight.contiguous()),
            bf16_layout,
        )
    with pytest.raises(AssertionError, match="Unquantized gated MLP weight layout mismatch"):
        assert_unquantized_gated_mlp_weights_match_layout(
            replace(bf16_bundle, layout=replace(bf16_layout, fc1_half_order="up_gate")),
            bf16_layout,
        )
    with pytest.raises(AssertionError, match="UnquantizedGatedMlpWeights"):
        assert_unquantized_gated_mlp_weights_match_layout(
            cast(UnquantizedGatedMlpWeights, SimpleNamespace()), bf16_layout
        )
