# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The tep16 SM107 decode MoE forms of one TP16 layer give the same bits: the fold, the route launch + CuTe pair and
the runner, with and without the Lamport FC2 buffer."""

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "moe"))  # _fp4_moe_test_utils

TARGET = "tensorrt_llm._torch.modeling_v2.models.deepseek_v41.flash_nvfp4__sm_107__tep16_moe_tp4_ep4.modeling"


def _cfg():
    return SimpleNamespace(
        num_experts_per_tok=6,
        n_routed_experts=384,
        hidden_size=5120,
        moe_intermediate_size=2304,
        routed_scaling_factor=2.5,
    )


def _mapping(ep, tp=4, rank=0):
    return SimpleNamespace(
        moe_tp_size=tp, moe_tp_rank=rank % tp, moe_ep_size=ep, moe_ep_rank=rank // tp
    )


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 7),
    reason="sm_107 (VR200)",
)
def test_layer_moe_takes_the_forms_it_fixed():
    """One TP16 layer's `_Moe` on SM107: the fold, the route launch + pair and the runner give the same picks' bits."""
    import importlib

    from _fp4_moe_test_utils import _build

    modeling = importlib.import_module(TARGET)
    with torch.device("cuda"):
        moe = modeling._Moe(_cfg(), _mapping(4, rank=8), True)
    args, _ = _build(384, 5120, 576, seed=3)
    g = torch.Generator(device="cuda").manual_seed(1)
    with torch.no_grad():
        moe.fc1_w.copy_(args["gemm1_weights"])
        moe.fc1_s.copy_(args["gemm1_weights_scale"])
        moe.fc2_w.copy_(args["gemm2_weights"])
        moe.fc2_s.copy_(args["gemm2_weights_scale"])
        moe.gate_weight.copy_(
            (torch.randn(384, 5120, generator=g, device="cuda") * 0.03).bfloat16()
        )
        moe.gate_bias.copy_(torch.randn(384, generator=g, device="cuda") * 0.5)
        for p, v in ((moe.o1, 3e-4), (moe.o1_gate, 1e-2), (moe.o2, 1e-3), (moe.clamp, 3e4)):
            p.fill_(v)
        moe.g1.fill_(1.0)
    moe.post_load()
    assert modeling.LOWM_MIN_ROWS <= 6 <= moe.fold_rows, (
        "the six-row calls take the fold and the pair"
    )
    x = (torch.randn(6, 5120, generator=g, device="cuda") * 2).bfloat16()
    xq, xsf = torch.ops.trtllm.fp4_quantize(x, moe.g1, 16, False, False)
    rows_f, w_f, perm_f = moe.experts_unfinalized(x, (xq, xsf))  # the fold
    rows_p, w_p, perm_p = moe.experts_unfinalized(
        x
    )  # route launch + pair (it quantizes the rows itself)
    assert torch.equal(perm_f >= 0, perm_p >= 0)
    ok = perm_f >= 0
    assert torch.isfinite(rows_f[perm_f[ok].long()].float()).all()
    assert torch.equal(
        rows_f[perm_f[ok].long()].view(torch.int16), rows_p[perm_p[ok].long()].view(torch.int16)
    )
    rows_1, w_1, perm_1 = moe.experts_unfinalized(
        x[:1], (xq[:1], xsf.reshape(6, -1)[:1])
    )  # one row: the runner
    assert perm_1.shape == (1, 6)
    moe.lamport_fc2 = modeling.lowm_lamport_buffer(moe.topk, moe.held, 5120, x.device)
    _, w_l, perm_l = moe.experts_unfinalized(x, (xq, xsf), True)
    assert torch.equal(perm_l >= 0, perm_f >= 0) and torch.equal(
        w_l.view(torch.int16), w_f.view(torch.int16)
    )
    # the picks' rows land in the Lamport buffer with the fold's bits, and no other word is written
    assert torch.equal(
        moe.lamport_fc2[perm_l[ok].long()].view(torch.int16),
        rows_f[perm_f[ok].long()].view(torch.int16),
    )
    named = torch.zeros(moe.lamport_fc2.shape[0], dtype=torch.bool, device=x.device)
    named[perm_l[ok].long()] = True
    assert bool((moe.lamport_fc2.view(torch.int16)[~named] == -1).all()), (
        "a word no pick names was written"
    )
