# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Both projections consume identical activation codes and padded scale bytes."""

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kimi_k31_pro_nvfp4__sm_103__dep.ops.gemm import (
    dep24_verify_quant as verify_quant,
)

__extra_import_path__ = ["../../.."]
from _k31_utils import on_sm  # noqa: E402

pytestmark = on_sm(103)
op = verify_quant.dep24_verify_quant


@pytest.mark.parametrize("cell", op.CELLS, ids=lambda cell: cell.why)
def test_dep24_verify_quant(cell):
    m = cell.spec["rows"]
    rng = torch.Generator(device="cuda").manual_seed(m)
    x = torch.randn(m, 7168, dtype=torch.bfloat16, device="cuda", generator=rng)
    x[0].zero_()
    x[1, ::32] = 448
    x[2, ::32] = 450
    op.is_valid(x)
    codes, scales = op(x)
    ref_codes, ref_scales = op.reference(x)
    assert torch.equal(codes.view(torch.uint8), ref_codes.view(torch.uint8))
    assert torch.equal(scales, ref_scales)


def test_dep24_verify_quant_kda_project_verify_inputs_bitwise_and_graph(monkeypatch):
    """Both local KDA GEMMs must consume the same quantized bytes, including after graph replay."""
    from types import SimpleNamespace

    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kimi_k31_pro_nvfp4__sm_103__dep import (
        modeling,
    )
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.gemm.rubin_mxfp8_gemm import (
        quantize_mxfp8_reference,
    )
    from tensorrt_llm.mapping import Mapping

    dev = torch.device("cuda")
    monkeypatch.setenv("TRTLLM_K31_MXFP8_LOWM", "1")
    gen = torch.Generator(device=dev).manual_seed(2409)
    cfg = SimpleNamespace(
        hidden_size=7168,
        rms_norm_eps=1e-6,
        linear_attn_config={
            "num_heads": 96,
            "head_dim": 128,
            "short_conv_kernel_size": 4,
            "use_full_rank_gate": True,
            "gate_lower_bound": -5.0,
        },
    )
    mapping = Mapping(world_size=1, rank=0, tp_size=1, enable_attention_dp=True)
    kda = modeling.K31Nvfp4DepKDALinearAttention(
        cfg, layer_idx=1, mapping=mapping, aux_stream=torch.cuda.Stream(device=dev)
    ).to(dev)
    for mod in (
        kda.q_proj,
        kda.k_proj,
        kda.v_proj,
        kda.g_proj,
        kda.f_a_proj,
        kda.b_proj,
        kda.o_proj,
    ):
        w_bf16 = (torch.randn(mod.weight.shape, generator=gen, device=dev) * 0.05).to(
            torch.bfloat16
        )
        wq, ws2d = quantize_mxfp8_reference(w_bf16)
        mod.weight.data.copy_(wq)
        mod.weight_scale.data.copy_(ws2d)
    kda.f_b_proj.weight.data.copy_(
        (torch.randn(kda.f_b_proj.weight.shape, generator=gen, device=dev) * 0.05).to(
            torch.bfloat16
        )
    )
    kda.finalize_decode_weights()

    def configure(degree, drafts=5):
        kda.configure_dep24_verify(
            SimpleNamespace(
                mapping=SimpleNamespace(tp_size=degree),
                spec_config=SimpleNamespace(max_draft_len=drafts),
                max_num_tokens=216,
            )
        )

    def check_outputs(actual, expected):
        assert len(actual) == len(expected) == 6
        for value, reference in zip(actual, expected, strict=True):
            assert torch.equal(value.view(torch.int16), reference.view(torch.int16))

    calls = []
    original_serves = op.serves

    def observe(rows, *operands):
        enabled = original_serves(rows, *operands)
        if enabled:
            calls.append(rows.shape[0])
        return enabled

    monkeypatch.setattr(op, "serves", observe)
    for m in (180, 192, 204):
        x_buf = (torch.randn((m // 6, 6, 7168), generator=gen, device=dev) * 0.3).to(torch.bfloat16)
        configure(24)
        kda._share_verify_quant = False
        baseline = kda._project_verify_inputs(x_buf, m)
        configure(24)
        check_outputs(kda._project_verify_inputs(x_buf, m), baseline)
        assert m in calls
        if m == 180:
            continue
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            outputs = kda._project_verify_inputs(x_buf, m)
        x_buf.copy_((torch.randn(x_buf.shape, generator=gen, device=dev) * 0.3).to(torch.bfloat16))
        if m == 204:
            x_buf[-3:].zero_()
            x_buf[0, 0, :3] = torch.tensor(
                [float("nan"), float("inf"), -float("inf")], dtype=x_buf.dtype, device=dev
            )
        graph.replay()
        kda._share_verify_quant = False
        check_outputs(outputs, kda._project_verify_inputs(x_buf, m))
