# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU dispatch, SM-guard, and input-validation tests for `tanh_softcap`."""

from __future__ import annotations

import math

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.activation import tanh_softcap as mod

pytestmark = pytest.mark.cpu_only


class _FakeCudaTensor(torch.Tensor):
    @staticmethod
    def __new__(cls, data: torch.Tensor):
        return torch.Tensor._make_subclass(cls, data, require_grad=False)

    @property
    def is_cuda(self) -> bool:
        return True

    @property
    def device(self) -> torch.device:
        return torch.device("cuda", 0)


def test_tanh_softcap_dispatch_gates_triton_to_sm103_contiguous_fp32(monkeypatch) -> None:
    """SM103 contiguous fp32 takes the Triton kernel; SM107 and fallback cases use PyTorch."""
    calls: list[tuple[tuple[int, ...], float]] = []

    def _fake_triton(x: torch.Tensor, cap: float) -> torch.Tensor:
        calls.append((tuple(x.shape), cap))
        return torch.tanh(x / cap) * cap

    monkeypatch.setattr(mod, "tanh_softcap_fp32_triton", _fake_triton)
    monkeypatch.setattr(mod, "_SM103_DEVICES", {})

    base = torch.tensor([[-400.0, -1e-40, -0.0, 0.0, 1e-40, 400.0]], dtype=torch.float32)
    x_cuda = _FakeCudaTensor(base.clone())

    # SM107 must stay on the PyTorch fallback.
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda idx=0: (10, 7))
    out_sm107 = mod.tanh_softcap(x_cuda, 30.0)
    assert calls == []
    assert torch.equal(out_sm107, torch.tanh(base / 30.0) * 30.0)

    # Clear cache and switch to SM103: contiguous fp32 takes the single-launch Triton kernel.
    mod._SM103_DEVICES.clear()
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda idx=0: (10, 3))
    out_sm103 = mod.tanh_softcap(x_cuda, 30.0)
    assert calls == [((1, 6), 30.0)]
    assert torch.equal(out_sm103, torch.tanh(base / 30.0) * 30.0)

    # Non-contiguous, bf16, CPU, and degenerate caps stay on PyTorch even on SM103.
    calls.clear()
    mod.tanh_softcap(_FakeCudaTensor(base[:, ::2]), 30.0)
    mod.tanh_softcap(_FakeCudaTensor(base.to(torch.bfloat16)), 30.0)
    mod.tanh_softcap(base, 30.0)
    for bad_cap in (0.0, -0.0, math.inf, -math.inf, math.nan):
        mod.tanh_softcap(x_cuda, bad_cap)
    assert calls == []


@pytest.mark.parametrize("cap", [0.0, -0.0, math.inf, -math.inf, math.nan])
def test_tanh_softcap_is_valid_refuses_degenerate_cap_cpu(cap: float) -> None:
    x = torch.zeros((2, 8), dtype=torch.float32)
    with pytest.raises(ValueError, match="cap must be finite and non-zero"):
        mod.tanh_softcap.is_valid(x, cap)
