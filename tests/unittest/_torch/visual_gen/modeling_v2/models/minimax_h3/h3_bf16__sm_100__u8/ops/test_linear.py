# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.h3_bf16__sm_100__u8.kernels import (
    cublaslt_pinned_bf16 as pinned_mod,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.h3_bf16__sm_100__u8.ops.target_policy import (
    target_policy_context,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.h3_bf16__sm_100__u8.policy import (
    TARGET_POLICY,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.h3_bf16__sm_100__u8.runtime_state import (
    U8RuntimeState,
    u8_runtime_state_context,
)
from tensorrt_llm._utils import get_sm_version


def _is_sm100() -> bool:
    return torch.cuda.is_available() and get_sm_version() == 100


@pytest.mark.skipif(not _is_sm100(), reason="Requires SM100 CUDA")
def test_u8_cublaslt_pinned_bf16_linear_cuda() -> None:
    torch.manual_seed(3)
    dev = torch.device("cuda")
    st_u8 = U8RuntimeState()
    with target_policy_context(TARGET_POLICY), u8_runtime_state_context(st_u8):
        assert pinned_mod.cublaslt_pinned_bf16_available()
        assert pinned_mod.h3_cublaslt_pin_active(pinned_mod.H3_OUT_PROJ_K, pinned_mod.H3_OUT_PROJ_N)
        pinned_m = 4480
        lx = torch.randn(pinned_m, pinned_mod.H3_OUT_PROJ_K, device=dev, dtype=torch.bfloat16) * 0.1
        lw = (
            torch.randn(
                pinned_mod.H3_OUT_PROJ_N,
                pinned_mod.H3_OUT_PROJ_K,
                device=dev,
                dtype=torch.bfloat16,
            )
            * 0.02
        )
        lo = pinned_mod.cublaslt_pinned_bf16_linear(lx, lw)
        dev_idx = dev.index if dev.index is not None else torch.cuda.current_device()
        plan = st_u8.cublaslt_plan_cache.get(
            (dev_idx, pinned_m, pinned_mod.H3_OUT_PROJ_N, pinned_mod.H3_OUT_PROJ_K)
        )
        assert plan is not None and not plan.fallback_to_stock
        lr = F.linear(lx.float(), lw.float()).to(torch.bfloat16)
        torch.testing.assert_close(lo, lr, atol=3e-2, rtol=3e-2)
    st_u8.cleanup()
