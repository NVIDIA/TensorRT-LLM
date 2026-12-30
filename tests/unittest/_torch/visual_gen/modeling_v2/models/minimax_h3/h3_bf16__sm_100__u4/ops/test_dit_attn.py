# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.h3_bf16__sm_100__u4.kernels import (
    dit_attn_cute as u4_dit_attn_k,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.h3_bf16__sm_100__u4.runtime_state import (
    U4RuntimeState,
    u4_runtime_state_context,
)
from tensorrt_llm._utils import get_sm_version


def _is_sm100() -> bool:
    return torch.cuda.is_available() and get_sm_version() == 100


@pytest.mark.skipif(not _is_sm100(), reason="Requires SM100 CUDA")
def test_u4_dit_attn_cute_14_heads_cuda() -> None:
    torch.manual_seed(2)
    dev = torch.device("cuda")
    st_u4 = U4RuntimeState()
    with u4_runtime_state_context(st_u4):
        dq = torch.randn(1, 2048, 14, 128, device=dev, dtype=torch.bfloat16) * 0.2
        dk = torch.randn(1, 2048, 14, 128, device=dev, dtype=torch.bfloat16) * 0.2
        dv = torch.randn(1, 2048, 14, 128, device=dev, dtype=torch.bfloat16) * 0.2
        assert u4_dit_attn_k.can_use_dit_attn_cute(dq, dk, dv)
        u4_dit_attn_k._compiled.clear()
        do = u4_dit_attn_k.run_dit_attn_cute(dq, dk, dv)
        assert len(u4_dit_attn_k._compiled) > 0
        dr = (
            F.scaled_dot_product_attention(
                dq.transpose(1, 2).float(),
                dk.transpose(1, 2).float(),
                dv.transpose(1, 2).float(),
            )
            .transpose(1, 2)
            .to(torch.bfloat16)
        )
        torch.testing.assert_close(do, dr, atol=2.5e-2, rtol=2.5e-2)
    st_u4.cleanup()
