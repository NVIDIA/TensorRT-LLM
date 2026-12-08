# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import weakref
from types import SimpleNamespace

import pytest
import torch
from utils.util import skip_pre_ada

from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.kernels import fused_fp8_qk
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.ops.fp8_qkv import (
    Fp8QkvWorkspace,
    _norm_rope,
    fp8_qkv,
)


@skip_pre_ada
@pytest.mark.parametrize("cell", fp8_qkv.CELLS, ids=lambda cell: cell.why)
def test_fp8_qkv_wrapper_and_fake_shapes(cell):
    torch.manual_seed(11)
    rows, heads, dim, rot = 33, 8, 128, 96
    qkv = torch.randn(1, rows, 3 * heads * dim, device="cuda", dtype=torch.bfloat16)
    weight = (1 + 0.2 * torch.randn(dim, device="cuda")).bfloat16()
    theta = torch.randn(rows, rot // 2, device="cuda").repeat(1, 2)
    cos, sin = theta.cos(), theta.sin()
    mode, ulysses = cell.spec["mode"], cell.spec["ulysses"]
    workspace = Fp8QkvWorkspace(dim, qkv.device)
    static = None
    if mode == "static":
        static = torch.tensor([0.125, 0.25, 0.5], device="cuda")
    args = (qkv, weight, weight, cos, sin, static, 1e-5, heads, dim)
    kwargs = dict(ulysses=ulysses, scale_mode=mode, workspace=workspace)
    fp8_qkv.is_valid(*args, **kwargs)
    actual = fp8_qkv(*args, **kwargs)
    reference = fp8_qkv.reference(*args, **kwargs)
    # Near an FP8 tie, producer BF16 reduction rounding can move one code.
    for a, b in zip(actual[:-1], reference[:-1]):
        torch.testing.assert_close(a.float(), b.float(), rtol=0.15, atol=0.125)
    torch.testing.assert_close(actual[-1], reference[-1], rtol=0.01, atol=1e-5)
    compiled = torch.compile(lambda x: fp8_qkv(x, *args[1:], **kwargs), fullgraph=True)
    for result, expected in zip(compiled(qkv), actual):
        assert torch.equal(result.view(torch.uint8), expected.view(torch.uint8))
    del compiled
    workspace.cleanup()


@pytest.mark.cpu_only
def test_dynamic_mode_rejects_a_static_descale_table():
    qkv = torch.ones(1, 3, 3 * 128, dtype=torch.bfloat16)
    weight = torch.ones(128, dtype=torch.bfloat16)
    cos, sin = torch.ones(3, 96), torch.zeros(3, 96)
    with pytest.raises(ValueError, match="Dynamic FP8 does not accept static descales"):
        fp8_qkv(qkv, weight, weight, cos, sin, torch.ones(3), 1e-5, 1, 128, scale_mode="dynamic")


@pytest.mark.cpu_only
def test_reference_rounds_normalized_activation_before_weight():
    x = torch.tensor([[[[0.03125, 1.0]]]], dtype=torch.bfloat16)
    weight = torch.full((2,), 0.65625, dtype=torch.bfloat16)
    actual = _norm_rope(x, weight, torch.ones(1, 2), torch.zeros(1, 2), 1e-5)
    assert actual[0, 0, 0, 0].item() == 0.029052734375


@pytest.mark.cpu_only
def test_qkv_workspace_owns_scales_and_releases_transport(monkeypatch):
    group = SimpleNamespace(group_name="test_group")
    monkeypatch.setattr(torch.distributed, "get_rank", lambda group: 0)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda group: 2)
    monkeypatch.setattr(
        fused_fp8_qk,
        "symm_mem",
        SimpleNamespace(empty=torch.empty, rendezvous=lambda buf, group_name: None),
    )
    device = torch.device("cpu")
    first = Fp8QkvWorkspace(128, device, group)
    second = Fp8QkvWorkspace(128, device, group)
    assert first.static_descale is not second.static_descale
    first.static_descale.zero_()
    assert bool((second.static_descale[:2] > 0).all())
    buf0, rank = first.next_buffer(device, 128, group.group_name)
    buf1, _ = first.next_buffer(device, 128, group.group_name)
    assert rank == 0 and buf0 is not buf1
    assert first.next_buffer(device, 128, group.group_name)[0] is buf0
    assert second.next_buffer(device, 128, group.group_name)[0] is not buf0
    with pytest.raises(ValueError, match="differs"):
        first.next_buffer(device, 64, group.group_name)
    refs = [weakref.ref(buf) for buf in first.transport.bufs]
    del buf0, buf1
    first.cleanup()
    assert all(ref() is None for ref in refs)
    assert first.static_descale is None
    with pytest.raises(RuntimeError, match="released"):
        first.next_buffer(device, 128, group.group_name)
    first.cleanup()
    assert second.next_buffer(device, 128, group.group_name)[0] is not None
    second.cleanup()


@pytest.mark.cpu_only
def test_distributed_qkv_requires_explicit_workspace():
    qkv = torch.ones(1, 3, 3 * 128, dtype=torch.bfloat16)
    weight = torch.ones(128, dtype=torch.bfloat16)
    cos, sin = torch.ones(3, 96), torch.zeros(3, 96)
    with pytest.raises(ValueError, match="caller-owned workspace"):
        fp8_qkv(
            qkv,
            weight,
            weight,
            cos,
            sin,
            None,
            1e-5,
            1,
            128,
            group_name="not_initialized",
            scale_mode="dynamic",
        )
