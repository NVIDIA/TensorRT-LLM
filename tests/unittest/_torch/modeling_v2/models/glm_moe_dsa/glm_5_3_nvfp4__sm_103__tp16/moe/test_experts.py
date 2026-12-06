# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""TP16 intermediate shards, native expert permutations, and checkpoint activation scales."""

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models import glm_moe_dsa
from tensorrt_llm.quantization.utils.fp4_utils import (
    get_reorder_rows_for_gated_act_gemm_row_indices,
    get_shuffle_matrix_a_row_indices,
)

# Weight preparation runs on CPU or GPU without the target's CUDA-only family library.
_SOURCE = Path(glm_moe_dsa.__file__).parent / "glm_5_3/experts.py"
_SPEC = importlib.util.spec_from_file_location("glm53_tp16_experts", _SOURCE)
assert _SPEC is not None and _SPEC.loader is not None
experts = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(experts)
pytestmark = pytest.mark.cpu_only


@pytest.mark.parametrize("tp", [8, 16])
@pytest.mark.parametrize("layer", [3, 78], ids=["nvfp4", "bf16_mtp"])
def test_expert_shards(monkeypatch, layer, tp):
    # Keep native 128-row tiles and nonzero rank. Two experts exercise distinct calibration.
    monkeypatch.setattr(experts, "_EXPERTS", 2)
    monkeypatch.setattr(experts, "_HIDDEN", 128)
    rank, h, width = tp - 3, 128, 2048 // tp
    block = slice(rank * width, (rank + 1) * width)
    mapping = SimpleNamespace(moe_tp_size=tp, moe_ep_size=1, moe_tp_rank=rank, moe_ep_rank=0)
    model = experts.Glm53Experts(mapping, layer)
    source = {}
    gen = torch.Generator().manual_seed(146)
    nvfp4 = layer == 3
    divisor = 2 if nvfp4 else 1
    for e in range(2):
        for proj in ("gate_proj", "up_proj", "down_proj"):
            key = f"experts.{e}.{proj}"
            rows, cols = (h, tp * width) if proj == "down_proj" else (tp * width, h)
            shape = (rows, cols // divisor)
            codes = torch.randint(256, shape, dtype=torch.uint8, generator=gen)
            source[key + ".weight"] = codes if nvfp4 else codes.bfloat16()
            if nvfp4:
                source[key + ".weight_scale"] = torch.randint(
                    64, (rows, cols // 16), dtype=torch.uint8, generator=gen
                )
                source[key + ".input_scale"] = torch.tensor(
                    (1 + e) * (0.25 if proj == "down_proj" else 0.125)
                )
                source[key + ".weight_scale_2"] = torch.tensor(
                    (1 + e) * {"up_proj": 0.5, "gate_proj": 0.25, "down_proj": 0.125}[proj]
                )

    model.load_weights(source, "experts")
    for e in range(2):
        prefix = f"experts.{e}."
        fc1 = torch.cat([source[prefix + p + ".weight"][block] for p in ("up_proj", "gate_proj")])
        fc2 = source[prefix + "down_proj.weight"][:, block.start // divisor : block.stop // divisor]
        if nvfp4:
            fc1_rows = get_reorder_rows_for_gated_act_gemm_row_indices(fc1)[
                get_shuffle_matrix_a_row_indices(fc1, 128)
            ]
            fc2_rows = get_shuffle_matrix_a_row_indices(fc2, 128)
            fc1 = fc1[fc1_rows]
            fc2 = fc2[fc2_rows]
            sf1 = torch.cat(
                [source[prefix + p + ".weight_scale"][block] for p in ("up_proj", "gate_proj")]
            )[fc1_rows]
            sf2 = source[prefix + "down_proj.weight_scale"][
                :, block.start // 16 : block.stop // 16
            ][fc2_rows]
            for stored, expected in (
                (model.w3_w1_weight_scale[e], sf1),
                (model.w2_weight_scale[e], sf2),
            ):
                linear = torch.ops.trtllm.block_scale_interleave_reverse(stored.view(torch.uint8))
                torch.testing.assert_close(linear, expected)
        torch.testing.assert_close(model.w3_w1_weight[e], fc1)
        torch.testing.assert_close(model.w2_weight[e], fc2)
    if nvfp4:
        assert model.fc31_input_scale.item() == 4
        assert model.fc2_input_scale.item() == 2
        torch.testing.assert_close(model.fc31_alpha, torch.tensor([0.0625, 0.125]))
        torch.testing.assert_close(model.fc31_scale_c, torch.tensor([0.25, 0.5]))
        torch.testing.assert_close(model.fc2_alpha, torch.tensor([0.0625, 0.125]))


@pytest.mark.parametrize("layer", [3, 78])
def test_ep16_only_loads_resident_expert_operands(monkeypatch, layer):
    monkeypatch.setattr(experts, "_EXPERTS", 32)
    monkeypatch.setattr(experts, "_HIDDEN", 128)
    monkeypatch.setattr(experts, "_INTERMEDIATE", 128)
    mapping = SimpleNamespace(moe_tp_size=1, moe_ep_size=16, moe_ep_rank=7, moe_tp_rank=0)
    model = experts.Glm53Experts(mapping, layer)
    source = {}
    for expert in range(32):
        for proj in ("gate_proj", "up_proj", "down_proj"):
            key = f"experts.{expert}.{proj}"
            if layer == 3:
                source[key + ".input_scale"] = torch.tensor(float(expert + 1))
                source[key + ".weight_scale_2"] = torch.tensor(0.5)
            if expert not in (14, 15):
                continue
            if layer == 3:
                source[key + ".weight"] = torch.full((128, 64), expert, dtype=torch.uint8)
                source[key + ".weight_scale"] = torch.ones(128, 8, dtype=torch.uint8)
            else:
                source[key + ".weight"] = torch.full((128, 128), expert, dtype=torch.bfloat16)
    model.load_weights(source, "experts")
    assert model.expert_offset == 14
    assert model.w2_weight.shape[0] == 2
    assert torch.all(model.w2_weight[0] == 14) and torch.all(model.w2_weight[1] == 15)
    if layer == 3:
        assert float(model.fc31_input_scale) == 1 / 32
