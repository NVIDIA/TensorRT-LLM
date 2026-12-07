# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Exercise the checkpoint transform without loading the CUDA-only DEP16 target."""

import importlib.util
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

pytestmark = pytest.mark.cpu_only


@pytest.fixture(scope="module")
def projection():
    source = Path(__file__).resolve().parents[7] / (
        "tensorrt_llm/_torch/modeling_v2/models/glm_moe_dsa/"
        "glm_5_3_nvfp4__sm_103__dep16/projection.py"
    )
    spec = importlib.util.spec_from_file_location("dep16_projection", source)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_meta_init_and_checkpoint_contract(projection):
    with torch.device("meta"):
        op = projection.Glm53Dep16OutputProjection()
        source = torch.empty((6144, 16384), dtype=torch.bfloat16)
        op.load_weight(source)
        assert op.weight.shape == (16384, 6144)
        assert op.weight.is_meta and op.weight.is_contiguous() and not op.weight.requires_grad
        assert list(op.state_dict()) == ["weight"]
        with pytest.raises(ValueError, match="checkpoint tensor"):
            op.load_weight(source.t())
        with pytest.raises(ValueError, match="BF16"):
            op.load_weight(source.float())


def test_layout_and_outputs(projection, monkeypatch):
    monkeypatch.setattr(projection, "_VALUE_WIDTH", 96)
    monkeypatch.setattr(projection, "_HIDDEN_SIZE", 64)
    op = projection.Glm53Dep16OutputProjection(device="cpu")
    rng = torch.Generator().manual_seed(692)
    source = torch.randint(-3, 4, (64, 96), generator=rng).bfloat16()
    storage = op.weight.data_ptr()
    op.load_weight(source)
    assert op.weight.data_ptr() == storage
    assert torch.equal(op.weight, source.t())
    # Small integers keep all partial sums exact in FP32 for both GEMM layouts.
    for rows in (1, 7, 8, 42, 56, 72, 96, 8192):
        values = torch.randint(-3, 4, (rows, 96), generator=rng).bfloat16()
        assert torch.equal(op(values), F.linear(values, source))
