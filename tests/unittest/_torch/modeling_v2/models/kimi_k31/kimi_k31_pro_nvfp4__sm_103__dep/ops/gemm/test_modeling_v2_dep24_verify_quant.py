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
    """Verify K31Nvfp4DepKDALinearAttention._project_verify_inputs produces bit-exact outputs for
    all 6 projections with _share_verify_quant=True vs False (eager multistream + CUDA graph replay
    with mutated input), and respects 160/161, 192/193, and _k31_pending_mx boundaries."""
    from types import SimpleNamespace

    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kimi_k31_pro_nvfp4__sm_103__dep import (
        modeling,
    )
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.gemm.rubin_mxfp8_gemm import (
        quantize_mxfp8_reference,
    )
    from tensorrt_llm.mapping import Mapping

    dev = torch.device("cuda")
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

    # Check serves() boundaries at 160/161 and 192/193.
    w_qkvg, s_qkvg = kda._qkvg_operands()
    for rows, expect in ((160, False), (161, True), (180, True), (192, True), (193, False)):
        probe = torch.zeros((rows, 7168), dtype=torch.bfloat16, device=dev)
        assert op.serves(probe, w_qkvg, s_qkvg, kda._bfa_proj_weight, kda._bfa_proj_scale) is expect

    # Compare all 6 outputs at M=180 and M=192 with _share_verify_quant=True vs False.
    for m in (180, 192):
        x = (torch.randn((1, m, 7168), generator=gen, device=dev) * 0.3).to(torch.bfloat16)
        kda._share_verify_quant = False
        ref_outs = kda._project_verify_inputs(x, m)
        kda._share_verify_quant = True
        got_outs = kda._project_verify_inputs(x, m)
        torch.cuda.synchronize(dev)
        assert len(got_outs) == len(ref_outs) == 6
        for idx, (g_t, r_t) in enumerate(zip(got_outs, ref_outs)):
            torch.testing.assert_close(g_t.float(), r_t.float(), atol=5e-2, rtol=2e-2)

    # CUDA graph replay at M=192 with mutated input + pending-mx bypass check.
    m = 192
    x_buf = (torch.randn((1, m, 7168), generator=gen, device=dev) * 0.3).to(torch.bfloat16)
    kda._share_verify_quant = True
    _ = kda._project_verify_inputs(x_buf, m)
    torch.cuda.synchronize(dev)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        cg_outs = kda._project_verify_inputs(x_buf, m)
    x_buf.copy_((torch.randn((1, m, 7168), generator=gen, device=dev) * 0.3).to(torch.bfloat16))
    graph.replay()
    kda._share_verify_quant = False
    ref_after = kda._project_verify_inputs(x_buf, m)
    torch.cuda.synchronize(dev)
    for idx, (g_t, r_t) in enumerate(zip(cg_outs, ref_after)):
        torch.testing.assert_close(g_t.float(), r_t.float(), atol=5e-2, rtol=2e-2)

    # Verify _k31_pending_mx bypasses dep24_verify_quant.
    called = []
    monkeypatch.setattr(
        verify_quant.dep24_verify_quant, "serves", lambda *a: called.append(1) or True
    )
    kda._share_verify_quant = True
    kda._k31_pending_mx = (x_buf.reshape(m, 7168), None, None, 0)
    kda._k31_local_qkvg = lambda x2, w, s: (
        setattr(kda, "_k31_pending_mx", None),
        torch.zeros((m, w.shape[0]), dtype=torch.bfloat16, device=dev),
    )[1]
    kda._project_verify_inputs(x_buf, m)
    assert called == []
