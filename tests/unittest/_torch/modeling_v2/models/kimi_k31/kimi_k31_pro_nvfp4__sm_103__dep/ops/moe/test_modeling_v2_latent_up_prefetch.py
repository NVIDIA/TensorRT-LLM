# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The DEP28 hint must not modify a refitted projection or compile during capture."""

import torch

from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kimi_k31_pro_nvfp4__sm_103__dep.kernels.moe import (
    latent_up_prefetch,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kimi_k31_pro_nvfp4__sm_103__dep.ops.common.jit_prewarm import (
    prewarm_dep28_latent_up,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kimi_k31_pro_nvfp4__sm_103__dep.ops.moe.latent_up_prefetch import (
    dep28_latent_up_prefetch as op,
)

__extra_import_path__ = ["../../..", "../../../../.."]
from _k31_utils import on_sm  # noqa: E402
from _validating import certifying  # noqa: E402,F401


@on_sm(103, cutedsl=True)
def test_latent_up_prefetch_weight_bytes(certifying):  # noqa: F811
    certifying(op)
    weight = torch.empty(op.CELLS[0].spec["shape"], dtype=torch.bfloat16, device="cuda")
    bits = weight.view(torch.int16)
    bits.random_(-32768, 32768)
    expected = bits.clone()
    prewarm_dep28_latent_up(weight.get_device())
    misses = latent_up_prefetch.compile_latent_up_prefetch.cache_info().misses
    assert op(weight) is op.reference(weight) is None
    assert torch.equal(bits, expected)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        op(weight)
    bits.bitwise_not_()
    graph.replay()
    assert torch.equal(bits, expected.bitwise_not())
    assert latent_up_prefetch.compile_latent_up_prefetch.cache_info().misses == misses
