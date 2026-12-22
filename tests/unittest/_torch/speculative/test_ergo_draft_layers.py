# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Exercise the Ergo drafter's load-time selection and projection layout on CPU."""

from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch.models import modeling_dflash
from tensorrt_llm._torch.models.modeling_dspark import GQADSparkForCausalLM
from tensorrt_llm._torch.speculative import ergo_draft_projections
from tensorrt_llm.functional import AllReduceFusionOp

pytestmark = pytest.mark.cpu_only


def _drafter():
    draft = GQADSparkForCausalLM.__new__(GQADSparkForCausalLM)
    torch.nn.Module.__init__(draft)
    draft.model_config = SimpleNamespace(
        mapping=SimpleNamespace(tp_size=16, tp_rank=3, enable_attention_dp=False),
        torch_dtype=torch.bfloat16,
        allreduce_strategy="auto",
    )
    draft.config = SimpleNamespace(model_type="qwen3", hidden_size=8192)
    draft.model = SimpleNamespace(layers=[None] * 5)
    draft.block_size = 8
    draft.attention_convs = None
    draft.dflash_attention_backend = "TRTLLM"
    draft._is_dflash2 = False
    draft._fc_input_slice = None
    draft._tp_split = False
    return draft


def test_ergo_fc_projects_only_the_local_slice_before_the_fused_norm(monkeypatch):
    draft = _drafter()
    assert draft.enable_ergo_draft_projections()
    draft._dflash_attn_pdl = True
    draft.hidden_norm = torch.nn.RMSNorm(4, eps=1e-12, dtype=torch.bfloat16)
    weight = torch.arange(128, dtype=torch.bfloat16).reshape(4, 32)
    x = torch.arange(96, dtype=torch.bfloat16).reshape(3, 32)
    seen = []

    def reduce(partial, *, all_reduce_params):
        assert all_reduce_params.fusion_op == AllReduceFusionOp.RMS_NORM
        assert all_reduce_params.norm_weight is draft.hidden_norm.weight
        assert all_reduce_params.eps == draft.hidden_norm.eps
        seen.append(partial)
        return draft.hidden_norm(partial)

    def linear(n, m, *, bias, device, dtype):
        return torch.nn.Linear(n, m, bias=bias, device="cpu", dtype=dtype)

    def load(self, weights, **kwargs):
        self._load_target_projection(weights)

    def bind(model, *, enable_pdl):
        assert model is draft and enable_pdl
        assert model._fc_input_slice == slice(6, 8)
        assert torch.equal(model.fc.weight, weight[:, 6:8])
        return torch.nn.functional.linear

    monkeypatch.setattr(modeling_dflash, "nn", SimpleNamespace(Linear=linear))
    monkeypatch.setattr(modeling_dflash, "AllReduce", lambda *args, **kwargs: reduce)
    monkeypatch.setattr(modeling_dflash.DFlashForCausalLM, "load_weights", load)
    monkeypatch.setattr(draft, "_take_dspark_head_weights", lambda w: (w, None))
    monkeypatch.setattr(draft, "_trained_mask_row", lambda w: None)
    monkeypatch.setattr(ergo_draft_projections, "bind_projections", bind)
    draft.load_weights({"fc.weight": weight})
    assert draft._ergo_ctx_kv_linear is torch.nn.functional.linear
    expected = x[:, 6:8] @ weight[:, 6:8].t()
    actual = draft.project_target_hidden(x)
    assert len(seen) == 1 and torch.equal(seen[0], expected)
    assert torch.equal(actual, draft.hidden_norm(expected))


def test_ergo_projection_opt_in_does_not_change_other_drafters():
    first = _drafter()
    assert first.enable_ergo_draft_projections()
    other = _drafter()
    assert not other._tp_split and not other._ergo_projections
    mapping = other.model_config.mapping
    mapping.tp_size = 8
    assert not other.enable_ergo_draft_projections()
    mapping.tp_size = 16
    mapping.enable_attention_dp = True
    assert not other.enable_ergo_draft_projections()
    mapping.enable_attention_dp = False
    other.fc = torch.nn.Linear(2, 2, bias=False)
    assert not other.enable_ergo_draft_projections()
    assert not other._tp_split and not other._ergo_projections


def test_ergo_context_projection_preserves_packed_kv_order():
    draft = _drafter()
    draft._num_attn_layers = 2
    draft._num_kv_heads = 1
    draft._head_dim = 2
    draft._fused_kv_weight = torch.arange(32, dtype=torch.bfloat16).reshape(8, 4)
    draft._fused_kv_bias = None
    draft._k_norm_stacked = None
    draft._fused_rope_inplace = lambda *args: None
    x = torch.arange(12, dtype=torch.bfloat16).reshape(3, 4)
    positions = torch.arange(3)
    reference = draft.precompute_context_kv(x, positions)
    calls = []

    def project(rows, weight, bias):
        calls.append(weight)
        return torch.nn.functional.linear(rows, weight, bias)

    draft._ergo_ctx_kv_linear = project
    draft._dflash_lean_glue = True
    outputs = draft.precompute_context_kv(x, positions)
    assert len(calls) == 1 and calls[0] is draft._fused_kv_weight
    for actual, expected in zip(outputs, reference, strict=True):
        assert torch.equal(actual, expected)
