# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Exercise DEP28 panel layout transitions on small CPU weights."""

from types import SimpleNamespace

import pytest
import torch
from torch import nn

from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kernels.gemm import mxfp8_lowm_gemm as mx
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kimi_k31_pro_nvfp4__sm_103__dep import modeling
from tensorrt_llm.mapping import Mapping

pytestmark = pytest.mark.cpu_only


def _codes(rows: int, offset: int) -> torch.Tensor:
    # Distinct rows and K tiles make a second transpose observable.
    values = torch.arange(rows * 256).reshape(rows, 256)
    return ((values + values // 256 + offset) % 251).to(torch.uint8).view(torch.float8_e4m3fn)


def test_kda_panel_aliases_survive_repeat_finalize_and_partial_refit(monkeypatch):
    monkeypatch.setattr(torch.cuda, "Event", lambda: None)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(mx, "is_full_sm103", lambda ordinal: True)
    monkeypatch.setattr(mx, "_RECORDED_PANELS", set())
    cfg = SimpleNamespace(
        hidden_size=256,
        rms_norm_eps=1e-6,
        linear_attn_config=dict(
            num_heads=2, head_dim=128, short_conv_kernel_size=4, gate_lower_bound=-5.0
        ),
    )
    kda = modeling.K31Nvfp4DepKDALinearAttention(cfg, layer_idx=0)
    kda._panel_qkvg = True
    kda._keep_wide_gate_weight = False
    monkeypatch.setattr(nn.Parameter, "is_cuda", property(lambda w: w is kda.q_proj.weight))
    projections = (kda.q_proj, kda.k_proj, kda.v_proj, kda.g_proj)
    raw = _codes(1024, 0)
    output_weight = _codes(256, 17)
    kda.o_proj.weight.data.copy_(output_weight)
    for proj, weight in zip(projections, raw.chunk(4), strict=True):
        proj.weight.data.copy_(weight)

    def check():
        kda.finalize_decode_weights()
        fused = kda._qkvg_proj_weight
        assert mx.is_weight_panels(fused)
        assert mx.is_weight_panels(kda.o_proj.weight)
        assert torch.equal(
            kda.o_proj.row_major_weight().view(torch.uint8), output_weight.view(torch.uint8)
        )
        for proj, section in zip(projections, fused.chunk(4), strict=True):
            assert mx.is_weight_panels(proj.weight)
            assert proj.weight.data_ptr() == section.data_ptr()
        kda.finalize_decode_weights()
        assert kda._qkvg_proj_weight is fused
        assert torch.equal(
            mx.unpack_mxfp8_weight_panels(fused).view(torch.uint8), raw.view(torch.uint8)
        )

    check()
    state = kda.state_dict()
    raw[:256].copy_(_codes(256, 19))
    state["q_proj.weight"] = raw[:256]
    kda.load_state_dict(state, assign=False)
    assert kda._qkvg_proj_weight is None and kda._qkvg_proj_scale is None
    assert not any(mx.is_weight_panels(proj.weight) for proj in projections)
    check()
    raw[-256:].copy_(_codes(256, 47))
    kda.load_state_dict({"g_proj.weight": raw[-256:]}, strict=False)
    assert mx.is_weight_panels(kda.q_proj.weight) and not mx.is_weight_panels(kda.g_proj.weight)
    check()
    scale = torch.full_like(kda.k_proj.weight_scale, 123)
    kda.load_state_dict({"k_proj.weight_scale": scale}, strict=False)
    assert all(mx.is_weight_panels(proj.weight) for proj in projections)
    check()
    expected = modeling.mxfp8_scales_to_r128c4(torch.cat([p.weight_scale for p in projections]))
    assert torch.equal(kda._qkvg_proj_scale, expected)
    output_weight = _codes(256, 39)
    kda.load_state_dict({"o_proj.weight": output_weight}, strict=False)
    assert not mx.is_weight_panels(kda.o_proj.weight)
    assert kda.o_proj.swizzled_scale is None
    check()
    scale = torch.full_like(kda.o_proj.weight_scale, 121)
    kda.o_proj.load_state_dict({"weight_scale": scale}, strict=False)
    check()
    assert torch.equal(kda.o_proj.swizzled_scale, modeling.mxfp8_scales_to_r128c4(scale))


def test_shared_verify_and_kda_oproj_panels_refit(monkeypatch):
    monkeypatch.setattr(torch.cuda, "Event", lambda: None)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(mx, "is_full_sm103", lambda ordinal: True)
    monkeypatch.setattr(mx, "_RECORDED_PANELS", set())

    moe = object.__new__(modeling.K31Nvfp4MoE)
    nn.Module.__init__(moe)
    moe._early_fp32_router = False
    moe.routed_experts = SimpleNamespace(ep_size=40, _max_num_tokens=72)
    shared = moe.shared_experts = modeling.K31Nvfp4Mxfp8SituMLP(
        256, 128, mapping=Mapping(), beta=4.0, linear_beta=25.0, reduce_output=False
    )
    shared._mxfp8_lowm = True
    shared._shared_verify = True
    raw_gu = _codes(256, 3)
    raw_dn = _codes(256, 11)[:, :128].contiguous()
    shared.gate_up_proj.weight.data.copy_(raw_gu)
    shared.down_proj.weight.data.copy_(raw_dn)
    shared.finalize_weights()
    with monkeypatch.context() as patch:
        patch.setattr(
            nn.Parameter,
            "is_cuda",
            property(lambda w: w is shared.gate_up_proj.weight or w is shared.down_proj.weight),
        )
        moe.post_load_weights()
        moe.post_load_weights()
    assert mx.is_weight_panels(shared.gate_up_proj.weight)
    assert mx.is_weight_panels(shared.down_proj.weight)
    assert torch.equal(
        shared.down_proj.state_dict()["weight"].view(torch.uint8), raw_dn.view(torch.uint8)
    )
    raw_dn2 = _codes(256, 29)[:, :128].contiguous()
    shared.down_proj.load_state_dict({"weight": raw_dn2}, strict=False)
    assert not mx.is_weight_panels(shared.down_proj.weight)
    assert shared.down_proj.swizzled_scale is None

    cfg = SimpleNamespace(
        hidden_size=256,
        rms_norm_eps=1e-6,
        linear_attn_config=dict(
            num_heads=1, head_dim=128, short_conv_kernel_size=4, gate_lower_bound=-5.0
        ),
    )
    kda = modeling.K31Nvfp4DepKDALinearAttention(cfg, layer_idx=0)
    kda._panel_oproj = True
    kda._keep_wide_gate_weight = False
    raw_o = _codes(256, 7)[:, :128].contiguous()
    kda.o_proj.weight.data.copy_(raw_o)
    with monkeypatch.context() as patch:
        patch.setattr(
            nn.Parameter,
            "is_cuda",
            property(lambda w: w is kda.q_proj.weight or w is kda.o_proj.weight),
        )
        kda.finalize_decode_weights()
        kda.finalize_decode_weights()
    assert mx.is_weight_panels(kda.o_proj.weight)
    assert torch.equal(kda.o_proj.state_dict()["weight"].view(torch.uint8), raw_o.view(torch.uint8))
    kda.o_proj.load_state_dict({"weight": _codes(256, 41)[:, :128].contiguous()}, strict=False)
    assert not mx.is_weight_panels(kda.o_proj.weight) and kda.o_proj.swizzled_scale is None

    # Partial o_proj refit when both _panel_qkvg and _panel_oproj are enabled must still repack o_proj.
    kda._panel_qkvg = True
    kda._qkvg_proj_weight = None
    with monkeypatch.context() as patch:
        patch.setattr(
            nn.Parameter,
            "is_cuda",
            property(lambda w: w is kda.q_proj.weight or w is kda.o_proj.weight),
        )
        kda.finalize_decode_weights()
        assert mx.is_weight_panels(kda._qkvg_proj_weight) and mx.is_weight_panels(kda.o_proj.weight)
        kda.o_proj.load_state_dict({"weight": _codes(256, 53)[:, :128].contiguous()}, strict=False)
        assert not mx.is_weight_panels(kda.o_proj.weight)
        kda.finalize_decode_weights()
        assert mx.is_weight_panels(kda.o_proj.weight) and kda.o_proj.swizzled_scale is not None
