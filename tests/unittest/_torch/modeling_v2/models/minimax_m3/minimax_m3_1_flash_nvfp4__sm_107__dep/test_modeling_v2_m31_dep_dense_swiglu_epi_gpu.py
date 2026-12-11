# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""DENSE_SWIGLU_EPI on an SM107 GPU: the dense gate_up GEMM with the SwiGLU + MXFP8 epilogue
(``m31_prewait_mx.run_swiglu`` on the row-interleaved weight) writes h, the E4M3 rows and every swizzled scale byte
(the pad rows' zeros included) bit for bit as the served pair (DEP_LOWM_PREWAIT16's GEMM, then ``swiglu_mxfp8``); the
M3.1 dense layer with the epilogue installed returns the stock norm + MLP output bit for bit at the rows it serves
and at the rows it leaves to the stock GEMM, eagerly and under graph replay; its switch keeps the weights as they
are."""

import types

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_1_flash_nvfp4__sm_107__dep import (  # noqa: E501
    dense_mxfp8,
    dense_pin,
)
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_1_flash_nvfp4__sm_107__dep.ops import (
    m31_prewait_mx,
)


def _sm107() -> bool:
    return torch.cuda.is_available() and torch.cuda.get_device_capability() == (10, 7)


pytestmark = pytest.mark.skipif(not _sm107(), reason="needs an SM107 GPU")

HIDDEN = 6144
WIDTH = 12288
# 1..32 rows take the epilogue; 40 / 64 keep the stock GEMM with the columns put back in place.
ROWS = (32, 24, 16, 13, 8, 1, 40, 64)


def _structured(m, k, gen, scale=1.0):
    x = torch.randn(m, k, generator=gen, device="cuda")
    x = x * torch.exp2(torch.randint(-6, 7, (m, 1), generator=gen, device="cuda").float())
    blocks = x.view(m, k // 32, 32)
    r = torch.rand(m, k // 32, 1, generator=gen, device="cuda")
    blocks.mul_(torch.where(r < 0.10, 0.0, torch.where(r < 0.15, 2.0**-12, 1.0)))
    return (x * scale).to(torch.bfloat16)


def _quant(x):
    import tensorrt_llm._torch.custom_ops  # noqa: F401

    return torch.ops.trtllm.mxfp8_quantize(x, True)


def _layer(monkeypatch, epi=True):
    """The M3.1 dense layer (random E4M3 weights, SwiGLU-OAI): post-attention norm + MXFP8 MLP, DEP_DENSE_PIN, not
    yet hand-off installed."""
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
    if not epi:
        monkeypatch.setattr(
            dense_mxfp8, "swiglu_epi_decline_reason", lambda mlp: "not taken in this test"
        )
    for name, value in {
        "_BUFFERS": {},
        "_WIDTHS": set(),
        "_SWIGLU_EPI_MLPS": set(),
        "_LOGGED": set(),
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
    gen = torch.Generator(device="cuda").manual_seed(31)
    with torch.no_grad():
        for linear in (mlp.gate_up_proj, mlp.down_proj):
            out_f, in_f = linear.weight.shape
            w = torch.randn((out_f, in_f), generator=gen, device="cuda") * in_f**-0.5 * 64.0
            linear.weight.copy_(w.to(torch.float8_e4m3fn))
            scale = torch.randint(
                118, 124, (linear.weight_scale.numel(),), generator=gen, device="cuda"
            )
            linear.weight_scale.copy_(scale.to(torch.uint8))
    norm = RMSNorm(hidden_size=HIDDEN, eps=1e-6, dtype=torch.bfloat16, device=device)
    with torch.no_grad():
        norm.weight.copy_(1 + 0.1 * torch.randn(HIDDEN, device="cuda", generator=gen))
    layer = types.SimpleNamespace(
        post_attention_layernorm=norm, mlp=mlp, block_sparse_moe=None, pre_feed_forward_fusion=False
    )
    model_config.extra_attrs = {}
    dense_pin.install([layer], model_config)
    return layer, gen


def _rows(rows, gen):
    x = torch.randn((rows, HIDDEN), device="cuda", generator=gen).to(torch.bfloat16)
    residual = (torch.randn((rows, HIDDEN), device="cuda", generator=gen) * 4).to(torch.bfloat16)
    return x, residual


def _stock(layer, x, residual):
    from tensorrt_llm._torch.modules.gated_mlp import GatedMLP

    ref_x, ref_residual = x.clone(), residual.clone()
    torch.ops.trtllm.flashinfer_fused_add_rmsnorm(
        ref_x, ref_residual, layer.post_attention_layernorm.weight, 1e-6
    )
    return GatedMLP.forward(layer.mlp, ref_x)


def test_the_dense_layer_with_the_epilogue_is_the_stock_dense_layer(monkeypatch):
    layer, gen = _layer(monkeypatch)
    cases = []
    for rows in ROWS:
        x, residual = _rows(rows, gen)
        cases.append((rows, x, residual, _stock(layer, x, residual)))
    weight = layer.mlp.gate_up_proj.weight.clone()
    assert dense_mxfp8.install([layer]) == 1
    dense_mxfp8.reserve(torch.device("cuda", torch.cuda.current_device()))
    assert not torch.equal(
        layer.mlp.gate_up_proj.weight.view(torch.uint8), weight.view(torch.uint8)
    )
    assert "DENSE_SWIGLU_EPI on 1" in dense_mxfp8.engagement(1)
    # a second install keeps the reordered weight as it is
    reordered = layer.mlp.gate_up_proj.weight.clone()
    assert dense_mxfp8.install([layer]) == 1
    assert torch.equal(layer.mlp.gate_up_proj.weight.view(torch.uint8), reordered.view(torch.uint8))
    for rows, x, residual, stock in cases:
        dense_mxfp8._LOGGED.discard(
            ("published", "dense MLP gate_up GEMM with the SwiGLU epilogue (DENSE_SWIGLU_EPI)")
        )
        out, _ = layer.post_attention_layernorm(x, residual)
        ours = layer.mlp(out)
        assert torch.equal(ours.view(torch.int16), stock.view(torch.int16)), rows
        epi = (
            "published",
            "dense MLP gate_up GEMM with the SwiGLU epilogue (DENSE_SWIGLU_EPI)",
        ) in dense_mxfp8._LOGGED
        assert epi == (rows <= m31_prewait_mx.MAX_ROWS), rows
        assert dense_mxfp8.GATE_UP_SLOT.pending is None and dense_mxfp8.DOWN_SLOT.pending is None


@pytest.mark.parametrize("rows", (8, 24, 32))
def test_the_epilogue_under_graph_replay_is_the_stock_dense_layer(monkeypatch, rows):
    layer, gen = _layer(monkeypatch)
    refs = []
    for _ in range(2):
        x, residual = _rows(rows, gen)
        refs.append((x, residual, _stock(layer, x, residual)))
    assert dense_mxfp8.install([layer]) == 1
    dense_mxfp8.reserve(torch.device("cuda", torch.cuda.current_device()))
    x, residual = _rows(rows, gen)
    x_in, residual_in = x.clone(), residual.clone()
    result = {}

    def run():
        x.copy_(x_in)
        residual.copy_(residual_in)
        out, _ = layer.post_attention_layernorm(x, residual)
        result["out"] = layer.mlp(out)

    run()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run()
    for new_x, new_residual, stock in refs:
        x_in.copy_(new_x)
        residual_in.copy_(new_residual)
        graph.replay()
        torch.cuda.synchronize()
        assert torch.equal(result["out"].view(torch.int16), stock.view(torch.int16))
