# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Verify SM100-family gating for FP8 1x128 fake op and UE8M0 quantization dispatch."""

import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode

import tensorrt_llm._utils as tllm_utils
import tensorrt_llm.quantization.utils.fp4_utils as fp4_utils
from tensorrt_llm._torch.custom_ops import torch_custom_ops

pytestmark = pytest.mark.cpu_only


@pytest.fixture(autouse=True)
def _clear_sm100f_cache():
    tllm_utils.is_sm_100f.cache_clear()
    yield
    tllm_utils.is_sm_100f.cache_clear()


@pytest.mark.parametrize("sm_version", [90, 100, 103, 107, 120, 121])
@pytest.mark.parametrize("m,n", [(13, 256), (16, 256)])
def test_fp8_quantize_1x128_fake_scale_shape_matches_sm100_family(
    monkeypatch: pytest.MonkeyPatch, sm_version: int, m: int, n: int
) -> None:
    """Return 2D scales only for SM100-family GPUs and 1D padded scales elsewhere."""
    monkeypatch.setattr(tllm_utils, "get_sm_version", lambda: sm_version)
    blocked_n = (n + 127) // 128
    pad_m = fp4_utils.pad_up(m, 4)

    with FakeTensorMode():
        x = torch.empty((m, n), dtype=torch.bfloat16)
        q, scale = torch.ops.trtllm.fp8_quantize_1x128(x, False)

    assert q.shape == (m, n)
    assert q.dtype == torch.float8_e4m3fn
    assert scale.dtype == torch.float32
    if 100 <= sm_version < 110:
        assert scale.shape == (blocked_n, m)
    else:
        expected_len = fp4_utils.pad_up(pad_m * blocked_n * 4, 128) // 4
        assert scale.shape == (expected_len,)


@pytest.mark.parametrize("sm_version", [90, 100, 103, 107, 120, 121])
@pytest.mark.parametrize("use_fused_pack", [True, False])
def test_fp8_quantize_1x128_ue8m0_dispatch_matches_sm100_family(
    monkeypatch: pytest.MonkeyPatch, sm_version: int, use_fused_pack: bool
) -> None:
    """Use the packed UE8M0 op only on SM100-family GPUs and unpack 1D scales elsewhere."""
    monkeypatch.setattr(tllm_utils, "get_sm_version", lambda: sm_version)
    monkeypatch.setattr(torch_custom_ops, "_USE_FUSED_FP8_QUANT_PACK", use_fused_pack)

    m, n = 13, 256
    blocked_n = (n + 127) // 128
    pad_m = fp4_utils.pad_up(m, 4)
    x = torch.empty((m, n), dtype=torch.bfloat16)
    calls: list[str] = []
    captured_sf: list[torch.Tensor] = []

    raw_2d = torch.arange(blocked_n * pad_m, dtype=torch.float32).reshape(blocked_n, pad_m)
    expected_sf = raw_2d[:, :m].contiguous().transpose(0, 1)

    def fake_packed(inp: torch.Tensor, use_r128c4: bool):
        calls.append("packed")
        assert use_r128c4 is False
        return torch.empty_like(inp, dtype=torch.float8_e4m3fn), torch.empty(
            (m, 1), dtype=torch.int32
        )

    def fake_unpacked(inp: torch.Tensor, use_ue8m0: bool = False):
        calls.append("unpacked")
        assert use_ue8m0 is True
        q = torch.empty_like(inp, dtype=torch.float8_e4m3fn)
        if 100 <= sm_version < 110:
            sf = raw_2d[:, :m].contiguous()
        else:
            total = fp4_utils.pad_up(pad_m * blocked_n * 4, 128) // 4
            sf = torch.zeros(total, dtype=torch.float32)
            sf[: blocked_n * pad_m] = raw_2d.reshape(-1)
        return q, sf

    def fake_pack_ue8m0(sf: torch.Tensor) -> torch.Tensor:
        captured_sf.append(sf.clone())
        return torch.empty((sf.shape[0], 1), dtype=torch.int32)

    monkeypatch.setattr(torch.ops.trtllm, "fp8_quantize_1x128_packed_ue8m0", fake_packed)
    monkeypatch.setattr(torch.ops.trtllm, "fp8_quantize_1x128", fake_unpacked)
    monkeypatch.setattr(
        torch_custom_ops.deep_gemm,
        "get_mn_major_tma_aligned_packed_ue8m0_tensor",
        fake_pack_ue8m0,
    )

    a, a_sf = torch_custom_ops._fp8_quantize_1x128_ue8m0(x, tactic=0)
    assert a.shape == (m, n)
    assert a_sf.shape == (m, 1)

    if use_fused_pack and 100 <= sm_version < 110:
        assert calls == ["packed"]
        assert captured_sf == []
    else:
        assert calls == ["unpacked"]
        assert len(captured_sf) == 1
        assert torch.equal(captured_sf[0], expected_sf)
