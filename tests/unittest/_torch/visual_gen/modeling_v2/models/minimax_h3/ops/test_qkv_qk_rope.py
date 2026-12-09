# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.kernels import (
    qkv_qk_rope_cute as qkv_qk_rope_cute_module,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.kernels.qkv_qk_rope_cute import (
    EPS,
    HEAD_DIM,
    K_DIM,
    N_QKV,
    NUM_HEADS,
    ROT,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.ops.qkv_qk_rope import (
    h3_qkv_qk_norm_rope,
)
from tensorrt_llm._utils import get_sm_version


@pytest.mark.cpu_only
def test_h3_qkv_qk_norm_rope_guards_reject_ineligible_module_or_cpu(monkeypatch):
    monkeypatch.setattr(h3_qkv_qk_norm_rope, "available", lambda: True)
    proj = SimpleNamespace(
        has_any_quant=True,
        tp_size=1,
        has_bias=False,
        all_reduce=None,
        in_features=K_DIM,
        out_features=N_QKV,
    )
    norm = SimpleNamespace(
        weight=torch.ones(HEAD_DIM, dtype=torch.bfloat16),
        variance_epsilon=EPS,
    )
    assert not h3_qkv_qk_norm_rope.supports_module(
        qkv_proj=proj,
        norm_q=norm,
        norm_k=norm,
        local_num_heads=NUM_HEADS,
        local_num_kv_heads=NUM_HEADS,
        head_dim=HEAD_DIM,
    )
    x = torch.empty((1, 16, K_DIM), dtype=torch.bfloat16)
    w = torch.empty((N_QKV, K_DIM), dtype=torch.bfloat16)
    cos = torch.empty((16, ROT), dtype=torch.float32)
    assert not h3_qkv_qk_norm_rope.can_use(
        enabled=True,
        weight=w,
        norm_q_weight=norm.weight,
        norm_k_weight=norm.weight,
        hidden_states=x,
        rotary_emb=(cos, cos),
    )


@pytest.mark.skipif(
    not torch.cuda.is_available() or get_sm_version() != 100,
    reason="MiniMax-H3 CuTe-DSL QKV epilogue requires SM100",
)
@pytest.mark.parametrize("cell", h3_qkv_qk_norm_rope.CELLS, ids=lambda cell: cell.why)
def test_h3_qkv_qk_norm_rope_matches_reference(cell, monkeypatch):
    tokens = cell.spec["tokens"]
    gen = torch.Generator(device="cuda").manual_seed(7)
    x = torch.randn((tokens, K_DIM), dtype=torch.bfloat16, device="cuda", generator=gen)
    w = (
        torch.randn((N_QKV, K_DIM), dtype=torch.bfloat16, device="cuda", generator=gen)
        * K_DIM**-0.5
    )
    wq = (
        1.0 + 0.25 * torch.randn((HEAD_DIM,), dtype=torch.float32, device="cuda", generator=gen)
    ).to(torch.bfloat16)
    wk = (
        1.0 + 0.25 * torch.randn((HEAD_DIM,), dtype=torch.float32, device="cuda", generator=gen)
    ).to(torch.bfloat16)
    angles = torch.randn((tokens, ROT), dtype=torch.float32, device="cuda", generator=gen)
    cos, sin = torch.cos(angles), torch.sin(angles)

    cute_calls = 0
    orig_cute_run = qkv_qk_rope_cute_module.run

    def _spy_cute_run(*args, **kwargs):
        nonlocal cute_calls
        result = orig_cute_run(*args, **kwargs)
        cute_calls += 1
        return result

    monkeypatch.setattr(qkv_qk_rope_cute_module, "run", _spy_cute_run)
    assert h3_qkv_qk_norm_rope.available(x.device)
    h3_qkv_qk_norm_rope.is_valid(x, w, wq, wk, cos, sin)
    q, k, v = h3_qkv_qk_norm_rope(x, w, wq, wk, cos, sin)
    assert cute_calls == 1
    q_ref, k_ref, v_ref = h3_qkv_qk_norm_rope.reference(x, w, wq, wk, cos, sin)
    torch.testing.assert_close(q, q_ref, rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(k, k_ref, rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(v, v_ref, rtol=2e-2, atol=2e-2)
