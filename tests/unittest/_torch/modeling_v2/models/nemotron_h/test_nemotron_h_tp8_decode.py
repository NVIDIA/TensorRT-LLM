# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Drive a TP8 decode step on CPU and record the projection and recurrence it launches."""

from importlib import import_module
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

pytestmark = pytest.mark.cpu_only


@pytest.mark.parametrize("layout", ["tep8", "tp8ep2"])
@pytest.mark.parametrize("capability", [(10, 0), (10, 3), (10, 7)])
@pytest.mark.parametrize("rows", [0, 2, 32])
def test_decode_mamba_launches_the_kernels_for_its_device(monkeypatch, layout, capability, rows):
    M = import_module(
        f"tensorrt_llm._torch.modeling_v2.models.nemotron_h.nemotron3_ultra_bf16__sm_10x__{layout}.modeling"
    )
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda: capability)
    dims = SimpleNamespace(
        q_width_r=2,
        d_inner_r=2,
        conv_r=4,
        heads_r=1,
        head_dim_ssm=2,
        gn_r=1,
        groups_r=1,
        ssm_state=1,
        norm_group=2,
    )
    # One head, dimension 2: z, xBC, dt occupy 2 + 4 + 1 projection columns.
    weights = dict.fromkeys(M._Mamba._fields)
    weights.update(in_w=torch.ones(2, 7), out_w=torch.eye(2))
    layer = M._Mamba(**weights)
    core = SimpleNamespace(
        dims=dims,
        w={"l0_norm": None},
        pdl=False,
        mnnvl_args={},
        model_config=SimpleNamespace(pretrained_config=SimpleNamespace(layer_norm_epsilon=1e-5)),
        _bound=SimpleNamespace(conv=[None], ssm=[None]),
    )
    monkeypatch.setattr(M, "_layer_views", lambda _: [(layer, None)])
    decode = M.DecodeTarget(core)
    md = SimpleNamespace(
        max_seq_len=64,
        num_seqs=rows,
        mamba_metadata=SimpleNamespace(state_indices=torch.arange(rows)),
    )
    monkeypatch.setattr(decode, "_check_step_contract", lambda _: None)
    monkeypatch.setattr(decode, "step_args", lambda _: {})
    monkeypatch.setattr(M, "flashinfer_rmsnorm", lambda x, *_: x)
    monkeypatch.setattr(M, "causal_conv1d_update", lambda x, *_: x)
    monkeypatch.setattr(M, "rms_norm_gated_grouped", lambda x, *_: x)
    monkeypatch.setattr(M, "mnnvl_allreduce", lambda x, residual, *_: (x, residual))

    def record(name, action):
        op = Mock(side_effect=action)
        monkeypatch.setattr(M, name, op)
        return op

    direct = record("flashinfer_direct_bf16_gemm", lambda x, w, pdl: x @ w)
    cublas = record("cublas_mm", torch.matmul)
    flashinfer_ssu = record("flashinfer_selective_state_update", lambda *a, out, **kw: out.zero_())
    triton_ssu = record("selective_state_update", lambda *a, out, **kw: out.zero_())

    decode.forward(md, inputs_embeds=torch.ones(rows, 2))
    direct_expected = capability == (10, 0) and 0 < rows <= 2
    flashinfer_ssu_expected = capability == (10, 0) and rows >= 32
    assert direct.call_count == int(direct_expected)
    # The output projection always uses cuBLAS.
    assert cublas.call_count == (1 if direct_expected else 2)
    assert flashinfer_ssu.call_count == int(flashinfer_ssu_expected)
    assert triton_ssu.call_count == int(not flashinfer_ssu_expected)
