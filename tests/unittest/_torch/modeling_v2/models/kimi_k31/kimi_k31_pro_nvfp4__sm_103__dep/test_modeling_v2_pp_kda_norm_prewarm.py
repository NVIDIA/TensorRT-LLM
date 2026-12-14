# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kimi_k31_pro_nvfp4__sm_103__dep.ops.common import (
    jit_prewarm,
)


@pytest.mark.cpu_only
def test_ep10_prefill_prewarm_uses_serving_layouts(monkeypatch: pytest.MonkeyPatch) -> None:
    from unittest.mock import Mock

    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.attention import gather_k_cache_paged
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.ssm import kda_prefill_conv

    conv, gather = Mock(), Mock()
    monkeypatch.setattr(kda_prefill_conv, "kda_retained_prefill_conv", conv)
    monkeypatch.setattr(gather_k_cache_paged, "k31_gather_k_cache_paged", gather)
    jit_prewarm.prewarm_pp_ep10_prefill(torch.device("meta"))

    conv.assert_called_once()
    packed, weight, state, starts, slots, init, rows = conv.call_args.args
    assert rows == 8192
    assert packed.shape == (rows, 49152) and packed.stride() == (49152, 1)
    assert weight.shape == (36864, 4) and state.shape == (1, 36864, 3)
    assert packed.dtype == weight.dtype == state.dtype == torch.bfloat16
    assert starts.dtype == slots.dtype == torch.int32 and init.dtype == torch.bool
    assert (starts.numel(), slots.numel(), init.numel()) == (2, 1, 1)
    gather.assert_called_once()
    page, key, scale, start, count, dim = gather.call_args.args
    assert page.shape == (1, 64, 1, 132) and page.dtype == torch.uint8
    assert key.dtype == scale.dtype == torch.int64
    assert (start, count, dim) == (0, 1, 128)
