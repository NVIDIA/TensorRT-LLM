# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""DEP_DENSE_MXFP8 on an SM107 GPU: the M3.1 dense layer's post-attention norm and MLP (SwiGLU-OAI, MXFP8, the
DEP_DENSE_PIN tactics engaged) with both hand-offs installed return the stock norm + MLP output bit for bit, eagerly
and under graph replay; the install declines what it does not serve."""

import types

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_1_flash_nvfp4__sm_107__dep import (  # noqa: E501
    dense_mxfp8,
    dense_pin,
)


def _sm107() -> bool:
    return torch.cuda.is_available() and torch.cuda.get_device_capability() == (10, 7)


pytestmark = pytest.mark.skipif(not _sm107(), reason="needs an SM107 GPU")

ROWS = (128, 88, 80, 64, 44, 8, 1)
HIDDEN = 6144
WIDTH = 12288


def _layer(monkeypatch, install=True):
    """The M3.1 dense layer (random E4M3 weights): post-attention norm + MXFP8 SwiGLU-OAI MLP, DEP_DENSE_PIN and both
    hand-offs installed."""
    from transformers.configuration_utils import PretrainedConfig

    import tensorrt_llm._torch.custom_ops  # noqa: F401
    from tensorrt_llm._torch.model_config import ModelConfig
    from tensorrt_llm._torch.modeling_v2.models.minimax_m3.kernels.megamoe.megamoe_topk_reduce_tail import (
        megamoe_topk_reduce_add_rmsnorm_matches_flashinfer,
    )
    from tensorrt_llm._torch.models.modeling_minimaxm3 import _build_swiglu_oai_dense_mlp
    from tensorrt_llm._torch.modules.rms_norm import RMSNorm
    from tensorrt_llm.mapping import Mapping
    from tensorrt_llm.models.modeling_utils import QuantAlgo, QuantConfig

    device = torch.device("cuda", torch.cuda.current_device())
    if not megamoe_topk_reduce_add_rmsnorm_matches_flashinfer(device, HIDDEN):
        pytest.skip("FlashInfer does not run FusedAddRMSNormKernel with one CTA per row here")
    # the hand-offs as they are (test_modeling_v2_m31_dep_dense_swiglu_epi_gpu.py covers DENSE_SWIGLU_EPI)
    monkeypatch.setattr(
        dense_mxfp8, "swiglu_epi_decline_reason", lambda mlp: "not taken in this test"
    )
    for name, value in {
        "_BUFFERS": {},
        "_WIDTHS": set(),
        "_SWIGLU_EPI_MLPS": set(),
    }.items():
        monkeypatch.setattr(dense_mxfp8, name, value)
    for slot in (dense_mxfp8.GATE_UP_SLOT, dense_mxfp8.DOWN_SLOT):
        slot.clear()
    config = PretrainedConfig()
    config.hidden_size, config.intermediate_size = HIDDEN, WIDTH
    config.swiglu_alpha, config.swiglu_limit = 1.702, 7.0
    config.torch_dtype = torch.bfloat16
    model_config = ModelConfig(
        pretrained_config=config,
        mapping=Mapping(world_size=1, tp_size=1),
        quant_config=QuantConfig(quant_algo=QuantAlgo.MXFP8),
    )
    mlp = _build_swiglu_oai_dense_mlp(
        model_config=model_config, intermediate_size=WIDTH, layer_idx=0, is_shared_expert=False
    ).cuda()
    gen = torch.Generator(device="cuda").manual_seed(29)
    with torch.no_grad():
        for linear in (mlp.gate_up_proj, mlp.down_proj):
            out_f, in_f = linear.weight.shape
            w = torch.randn((out_f, in_f), generator=gen, device="cuda") * in_f**-0.5 * 64.0
            linear.weight.copy_(w.to(torch.float8_e4m3fn))
            linear.weight_scale.fill_(121)
    norm = RMSNorm(hidden_size=HIDDEN, eps=1e-6, dtype=torch.bfloat16, device=device)
    with torch.no_grad():
        norm.weight.copy_(1 + 0.1 * torch.randn(HIDDEN, device="cuda", generator=gen))
    layer = types.SimpleNamespace(
        post_attention_layernorm=norm, mlp=mlp, block_sparse_moe=None, pre_feed_forward_fusion=False
    )
    model_config.extra_attrs = {}
    dense_pin.install([layer], model_config)
    if install:
        assert dense_mxfp8.install([layer]) == 1
        dense_mxfp8.reserve(device)
    return norm, mlp, gen


def _stock(norm, mlp, x, residual):
    from tensorrt_llm._torch.modules.gated_mlp import GatedMLP

    ref_x, ref_residual = x.clone(), residual.clone()
    torch.ops.trtllm.flashinfer_fused_add_rmsnorm(ref_x, ref_residual, norm.weight, 1e-6)
    return ref_x, ref_residual, GatedMLP.forward(mlp, ref_x)


def _rows(rows, gen):
    x = torch.randn((rows, HIDDEN), device="cuda", generator=gen).to(torch.bfloat16)
    residual = (torch.randn((rows, HIDDEN), device="cuda", generator=gen) * 4).to(torch.bfloat16)
    return x, residual


def test_the_dense_layer_with_both_hand_offs_is_the_stock_dense_layer(monkeypatch):
    """From the widest step down: the norm publishes the gate_up hand-off, the SwiGLU the down hand-off, both GEMMs take
    them, and the norm outputs and the MLP output are the stock ones bit for bit."""
    norm, mlp, gen = _layer(monkeypatch)
    for rows in ROWS:
        x, residual = _rows(rows, gen)
        ref_x, ref_residual, stock = _stock(norm, mlp, x, residual)
        out, res = norm(x, residual)
        assert dense_mxfp8.GATE_UP_SLOT.pending is not None, rows
        ours = mlp(out)
        assert dense_mxfp8.GATE_UP_SLOT.pending is None and dense_mxfp8.DOWN_SLOT.pending is None
        assert torch.equal(out.view(torch.int16), ref_x.view(torch.int16)), rows
        assert torch.equal(res.view(torch.int16), ref_residual.view(torch.int16)), rows
        assert torch.equal(ours.view(torch.int16), stock.view(torch.int16)), rows
    taken = {
        detail.split(" GEMM")[0] for outcome, detail in dense_mxfp8._LOGGED if outcome == "taken"
    }
    assert {"dense gate_up_proj", "dense down_proj"} <= taken


def test_the_dense_hand_offs_under_graph_replay_are_the_stock_dense_layer(monkeypatch):
    """The norm and the MLP captured together replay the stock output on new rows."""
    norm, mlp, gen = _layer(monkeypatch)
    rows = 80
    x, residual = _rows(rows, gen)
    x_in, residual_in = x.clone(), residual.clone()
    result = {}

    def run():
        x.copy_(x_in)
        residual.copy_(residual_in)
        out, _ = norm(x, residual)
        result["out"] = mlp(out)

    run()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run()
    for _ in range(2):
        new_x, new_residual = _rows(rows, gen)
        x_in.copy_(new_x)
        residual_in.copy_(new_residual)
        graph.replay()
        torch.cuda.synchronize()
        _, _, stock = _stock(norm, mlp, new_x, new_residual)
        assert torch.equal(result["out"].view(torch.int16), stock.view(torch.int16))
