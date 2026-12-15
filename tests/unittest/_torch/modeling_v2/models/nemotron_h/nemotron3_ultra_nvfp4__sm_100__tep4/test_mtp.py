# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""TEP4 MTP projection and routing through the BF16 expert boundary."""

from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.nemotron_h.nemotron3_ultra_nvfp4__sm_100__tep4 import (  # noqa: E501
    mtp,
)


@pytest.mark.cpu_only
@pytest.mark.parametrize("disable", [False, True])
def test_mtp_routes_and_finalize_across_chunks(monkeypatch, disable):
    config = SimpleNamespace(
        pretrained_config=SimpleNamespace(
            hidden_size=32,
            layer_norm_epsilon=1e-5,
            head_dim=16,
            num_attention_heads=8,
            num_key_value_heads=2,
            moe_shared_expert_intermediate_size=64,
            n_routed_experts=8,
            num_experts_per_tok=2,
            routed_scaling_factor=5.0,
            moe_latent_size=16,
            moe_intermediate_size=32,
        ),
        mapping=SimpleNamespace(tp_size=4, tp_rank=3, moe_ep_size=4, moe_ep_rank=3),
        moe_max_num_tokens=3,
        moe_disable_finalize_fusion=disable,
    )
    monkeypatch.setattr(mtp, "allreduce", lambda x, *args, **kw: x)
    monkeypatch.setattr(mtp, "attention_step_args", lambda md: {})
    monkeypatch.setattr(mtp, "thop_attention", lambda output, **kw: output.zero_())
    monkeypatch.setattr(mtp, "flashinfer_rmsnorm", lambda x, *args: x)
    monkeypatch.setattr(mtp, "flashinfer_fused_add_rmsnorm", lambda x, r, *args: (x + r, x + r))
    monkeypatch.setattr(
        mtp,
        "cublas_mm",
        lambda x, w, out_dtype=None: (x.float() @ w.float()).to(out_dtype or x.dtype),
    )

    ids = torch.arange(10, dtype=torch.int32).view(5, 2) % 8
    scales = torch.arange(10, dtype=torch.float32).view(5, 2) / 10
    monkeypatch.setattr(mtp, "noaux_tc_op", lambda *args: (scales, ids))
    calls = []

    def fused_moe(latent, indices, weights, *args, **kwargs):
        assert kwargs["use_fused_finalize"] is not disable
        assert kwargs["ep_rank"] == 3 and kwargs["ep_size"] == 4
        assert latent.shape[0] <= config.moe_max_num_tokens
        calls.append((latent.shape[0], indices, weights))
        return [latent * (indices[:, :1] + 1).to(latent.dtype)]

    monkeypatch.setattr(torch.ops.trtllm, "fused_moe", fused_moe, raising=False)
    md = SimpleNamespace(kv_cache_manager=SimpleNamespace(layer_offsets=[0]), max_seq_len=128)
    tokens = torch.arange(5, dtype=torch.long)
    hidden = torch.zeros(5, 32, dtype=torch.bfloat16)
    hidden[:, 0] = tokens + 1
    spec = SimpleNamespace(wants_advanced_draft_sampling=False)

    def run(cap):
        calls.clear()
        config.moe_max_num_tokens = cap
        layer = mtp.UltraMtpLayer(config, layer_idx=0)
        # Standalone layer with a local all-reduce stub, outside the shell's load walk.
        layer.ar_args = {}
        for weight in layer.parameters():
            weight.zero_()
        # A single pass-through channel exposes dropped or reordered rows.
        for name in ("eh_proj", "fc1_latent", "fc2_latent"):
            layer.w[name][0, 0] = 1
        layer.post_load_weights()
        return layer(tokens, tokens, hidden, lambda _: hidden, md, spec)

    expected = run(5)
    assert [rows for rows, _, _ in calls] == [5]
    actual = run(3)
    assert actual[:, 0].unique().numel() == 5
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    assert [rows for rows, _, _ in calls] == [3, 2]
    torch.testing.assert_close(torch.cat([indices for _, indices, _ in calls]), ids)
    torch.testing.assert_close(torch.cat([weights for _, _, weights in calls]), scales)
