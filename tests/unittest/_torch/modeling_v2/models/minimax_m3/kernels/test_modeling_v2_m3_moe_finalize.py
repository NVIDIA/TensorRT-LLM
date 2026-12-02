# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""kernels/m3_moe_finalize, the family's Triton finalize of the TRTLLM-Gen runner's unfinalized MoE output (+ the
shared expert): it declines operands that are not the runner's layout, which its callers rely on to fall back.

Its values are checked by the ops that call it, over their CELLS against their reference: ``M3MoeFinalize``
(test in minimax_m3_nvfp4__sm_107__tp2/ops/moe) and ``M31MoeFinalize`` (test in
minimax_m3_1_flash_nvfp4__sm_107__tp2/gemm)."""

import torch

from tensorrt_llm._torch.modeling_v2.models.minimax_m3.kernels.m3_moe_finalize import (  # noqa: E501
    m3_moe_finalize,
)

H, TOP_K = 6144, 4


def _parts(rows: int, seed: int, pad: int = 128):
    g = torch.Generator(device="cuda").manual_seed(seed)
    n = rows * TOP_K
    fc2 = torch.randn((n + pad, H), device="cuda", generator=g).to(torch.bfloat16)
    idx = torch.randperm(n, device="cuda", generator=g).to(torch.int32).reshape(rows, TOP_K)
    drop = torch.rand((rows, TOP_K), device="cuda", generator=g) < 0.02
    idx = torch.where(drop, torch.full_like(idx, -1), idx)
    w = torch.rand((rows, TOP_K), device="cuda", generator=g).to(torch.bfloat16)
    shared = torch.randn((rows, H), device="cuda", generator=g).to(torch.bfloat16)
    return fc2, w, idx.contiguous(), shared


def test_declines_other_layouts() -> None:
    fc2, w, idx, shared = _parts(64, 3)
    assert m3_moe_finalize(fc2.float(), w, idx) is None
    assert m3_moe_finalize(fc2, w, idx.long()) is None
    assert m3_moe_finalize(fc2, w, idx, shared[:, :128].contiguous()) is None
