# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Compare the D1 latent projection with cuBLAS on checkpoint weights."""

import json
import os
from pathlib import Path

import pytest
import torch
from safetensors import safe_open

from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.gemm.low_m_linear import (
    k31_low_m_linear,
    low_m_choice,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.gemm.low_m_plans import (
    K31_LOW_M_PLAN_DEP_D1,
)

__extra_import_path__ = ["../../../.."]
from _validating import assert_within_ulp  # noqa: E402

_N, _K = 3584, 7168
_SPLIT_ROWS = range(65, 97)


@pytest.fixture(scope="module")
def model_dir():
    root = Path(os.environ.get("LLM_MODELS_ROOT", ""))
    if root.name in ("hf-6d0a020_orig", "Kimi-K3.1-Pro"):
        candidates = (root,)
    else:
        candidates = (
            root / "moonshotai_kimi-k3.1-pro/hf/hf-6d0a020_orig",
            root / "Kimi-K3.1-Pro",
        )
    for model_dir in candidates:
        if (model_dir / "model.safetensors.index.json").is_file():
            return model_dir
    pytest.skip("requires the official Kimi K3.1 Pro MXFP4 checkpoint")


@pytest.fixture(scope="module")
def latent_down_weight(model_dir):
    index = model_dir / "model.safetensors.index.json"
    key = "language_model.model.layers.1.block_sparse_moe.routed_expert_down_proj.weight"
    with safe_open(
        model_dir / json.loads(index.read_text())["weight_map"][key], framework="pt"
    ) as shard:
        return shard.get_tensor(key).cuda()


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 3),
    reason="the low-M plans are certified on SM 10.3",
)
@pytest.mark.parametrize("m", [48, 64, 65, 72, 96, 97])
def test_d1_latent_down_matches_cublas(m: int, latent_down_weight) -> None:
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.gemm.fused_a_gemm import (
        k31_fused_a_gemm,
    )

    g = torch.Generator(device="cuda").manual_seed(1000 + m)
    x = torch.randn(m, _K, generator=g, device="cuda").to(torch.bfloat16)
    w = latent_down_weight
    assert w.shape == (_N, _K) and w.dtype == torch.bfloat16
    planned = low_m_choice(K31_LOW_M_PLAN_DEP_D1, x, w) is not None
    assert planned == (m in _SPLIT_ROWS)

    # Split-K may change the FP32 reduction order before the final BF16 rounding.
    def check(out):
        assert_within_ulp(out, k31_fused_a_gemm(x, w.t()), element_ulp=2.0, rms_ulp=0.5)

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        eager = k31_low_m_linear(x, w, K31_LOW_M_PLAN_DEP_D1, True)
    torch.cuda.current_stream().wait_stream(stream)
    check(eager)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = k31_low_m_linear(x, w, K31_LOW_M_PLAN_DEP_D1, True)
    x.normal_(generator=g)
    graph.replay()
    check(captured)
