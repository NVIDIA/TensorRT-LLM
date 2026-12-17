# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""SE_SWIGLU_EPI on an SM107 GPU: the shared gate_up GEMM on the served side-stream shape (2-CTA 256 x 64 tile, 2x1
cluster, swap-AB) with the SwiGLU + MXFP8 epilogue writes h, the E4M3 rows and every scale byte bit for bit as the
gate_up GEMM then ``swiglu_mxfp8``; the M3.1 shared expert with it installed returns the stock norm + shared expert
output bit for bit on the side stream (epilogue rows) and elsewhere (SWIGLU_BAND_READ: swiglu_mxfp8 reads the
interleaved columns; off: columns gathered back), eagerly and under graph replay; its switch keeps the weights as
they are."""

import types

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_1_flash_nvfp4__sm_107__dep import (  # noqa: E501
    gemm_provider,
    router_operand,
    shared_mxfp8,
)


def _sm107() -> bool:
    return torch.cuda.is_available() and torch.cuda.get_device_capability() == (10, 7)


pytestmark = pytest.mark.skipif(not _sm107(), reason="needs an SM107 GPU")


HIDDEN = 6144
WIDTH = 3072


def _site(monkeypatch):
    """The M3.1 MXFP8 shared expert (random E4M3 weights) behind a post-attention norm at both sites, installed."""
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
    for module, values in (
        (router_operand, {"_BUFFERS": {}}),
        (
            shared_mxfp8,
            {
                "_SWIGLU_EPI_MLPS": set(),
                "_BUFFERS": {},
                "_WIDTHS": set(),
            },
        ),
    ):
        for name, value in values.items():
            monkeypatch.setattr(module, name, value)
    for slot in (router_operand.SLOT, shared_mxfp8.GATE_UP_SLOT, shared_mxfp8.DOWN_SLOT):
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
        model_config=model_config, intermediate_size=WIDTH, layer_idx=0, is_shared_expert=True
    ).cuda()
    gen = torch.Generator(device="cuda").manual_seed(23)
    with torch.no_grad():
        for linear in (mlp.gate_up_proj, mlp.down_proj):
            out_f, in_f = linear.weight.shape
            w = torch.randn((out_f, in_f), generator=gen, device="cuda") * in_f**-0.5 * 64.0
            linear.weight.copy_(w.to(torch.float8_e4m3fn))
            linear.weight_scale.fill_(121)
    norm = RMSNorm(hidden_size=HIDDEN, eps=1e-6, dtype=torch.bfloat16, device=device)
    with torch.no_grad():
        norm.weight.copy_(1 + 0.1 * torch.randn(HIDDEN, device="cuda", generator=gen))
    norm.forward = types.MethodType(router_operand._norm_forward, norm)
    layer = types.SimpleNamespace(
        post_attention_layernorm=norm,
        block_sparse_moe=types.SimpleNamespace(shared_experts=mlp),
        pre_feed_forward_fusion=False,
    )
    return layer, norm, mlp, gen


def _install(layer):
    device = torch.device("cuda", torch.cuda.current_device())
    assert shared_mxfp8.install([layer], lambda layer: True) == (1, 1)
    router_operand.reserve(device, HIDDEN)
    shared_mxfp8.reserve(device)


def _stock(norm, mlp, x, residual):
    from tensorrt_llm._torch.modules.gated_mlp import GatedMLP

    ref_x, ref_residual = x.clone(), residual.clone()
    torch.ops.trtllm.flashinfer_fused_add_rmsnorm(ref_x, ref_residual, norm.weight, 1e-6)
    return GatedMLP.forward(mlp, ref_x)


def _rows(rows, gen):
    x = torch.randn((rows, HIDDEN), device="cuda", generator=gen).to(torch.bfloat16)
    residual = (torch.randn((rows, HIDDEN), device="cuda", generator=gen) * 4).to(torch.bfloat16)
    return x, residual


def test_the_shared_expert_with_the_epilogue_is_the_stock_shared_expert(monkeypatch):
    monkeypatch.setattr(gemm_provider, "DEP_GEMM_PROVIDER", False)
    layer, norm, mlp, gen = _site(monkeypatch)
    cases = []
    for rows in (32, 24, 16, 8, 1, 44, 64):
        x, residual = _rows(rows, gen)
        cases.append((rows, x, residual, _stock(norm, mlp, x, residual)))
    _install(layer)
    assert shared_mxfp8.swiglu_epi_layers() == 1
    epi_line = ("published", "shared gate_up GEMM with the SwiGLU epilogue (SE_SWIGLU_EPI)")
    down_line = ("taken", "shared down_proj on the pre-wait kernel behind SE_SWIGLU_EPI")
    band_line = ("published", "shared expert SwiGLU (interleaved gate_up read)")
    for side in (True, False):
        for rows, x, residual, stock in cases:
            shared_mxfp8._LOGGED.discard(epi_line)
            shared_mxfp8._LOGGED.discard(down_line)
            shared_mxfp8._LOGGED.discard(band_line)
            out, _ = norm(x.clone(), residual.clone())
            router_operand.SLOT.clear()
            if side:
                with shared_mxfp8._se_side.side_calls():
                    ours = mlp(out)
            else:
                ours = mlp(out)
            assert torch.equal(ours.view(torch.int16), stock.view(torch.int16)), (side, rows)
            assert (epi_line in shared_mxfp8._LOGGED) == (side and rows <= 32), (side, rows)
            # outside the epilogue the pair reads the interleaved gate_up output without the gather
            assert (band_line in shared_mxfp8._LOGGED) == (not (side and rows <= 32)), (side, rows)
            assert (down_line in shared_mxfp8._LOGGED) == (side and rows <= 32), (side, rows)
            assert (
                shared_mxfp8.GATE_UP_SLOT.pending is None and shared_mxfp8.DOWN_SLOT.pending is None
            )


def test_the_epilogue_under_graph_replay_is_the_stock_shared_expert(monkeypatch):
    layer, norm, mlp, gen = _site(monkeypatch)
    rows = 24
    refs = []
    for _ in range(2):
        x, residual = _rows(rows, gen)
        refs.append((x, residual, _stock(norm, mlp, x, residual)))
    _install(layer)
    x, residual = _rows(rows, gen)
    x_in, residual_in = x.clone(), residual.clone()
    result = {}

    def run():
        x.copy_(x_in)
        residual.copy_(residual_in)
        out, _ = norm(x, residual)
        router_operand.SLOT.clear()
        with shared_mxfp8._se_side.side_calls():
            result["out"] = mlp(out)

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
