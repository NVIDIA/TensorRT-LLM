# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU contract tests for Nemotron Shortcut integration wiring (7A, 7B(i), 7C, 1A, 3B(i))."""

from __future__ import annotations

from functools import partial
from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.decoder import (
    DepDraftHead,
    ShortcutDecoder,
    ShortcutForCausalLM,
    bind_projection,
)
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.gdp import prepare_gdp_step
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.nvfp4__sm_10x__default import (
    modeling as nvfp4_modeling,
)
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.nvfp4__sm_10x__default import (
    ops as nvfp4_ops,
)
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.nvfp4__sm_10x__default.ops import (
    Fp8Projection,
    Nvfp4Projection,
    fused_nvfp4_experts,
    grouped_quantized_experts,
    make_merged_fp8_outputs,
    quant_plan,
)

pytestmark = pytest.mark.cpu_only


def test_quant_plan_produces_single_format_plan_without_tensor_mutation() -> None:
    scale_a = torch.tensor([0.25], dtype=torch.float32)
    scale_b = torch.tensor([0.25], dtype=torch.float32)
    scale_c = torch.tensor([0.5], dtype=torch.float32)
    p1 = bind_projection(
        Fp8Projection(torch.empty((16, 16), dtype=torch.float8_e4m3fn), scale_a, scale_a)
    )
    p2 = bind_projection(
        Fp8Projection(torch.empty((16, 16), dtype=torch.float8_e4m3fn), scale_b, scale_b)
    )
    p3 = bind_projection(
        Fp8Projection(torch.empty((16, 16), dtype=torch.float8_e4m3fn), scale_c, scale_c)
    )
    plan = quant_plan((p1, p2))
    assert plan is not None and plan.kind == "fp8"
    assert plan.wants(1)
    assert quant_plan((p1, p3)) is None

    m1, m2 = make_merged_fp8_outputs(
        [Fp8Projection(torch.empty((16, 16), dtype=torch.float8_e4m3fn), scale_a, scale_a)],
        [Fp8Projection(torch.empty((16, 16), dtype=torch.float8_e4m3fn), scale_b, scale_b)],
    )
    merged_plan = quant_plan((bind_projection(m1), bind_projection(m2)))
    assert merged_plan is not None and merged_plan.kind == "fp8"
    assert not merged_plan.wants(32)
    assert merged_plan.wants(33)

    nv = bind_projection(
        Nvfp4Projection(
            torch.empty((128, 32), dtype=torch.uint8),
            torch.empty((128 * 4,), dtype=torch.uint8),
            scale_a,
            scale_a,
            128,
            low_m=True,
        )
    )
    nv_plan = quant_plan((nv,))
    assert nv_plan is not None and nv_plan.kind == "nvfp4"
    assert not nv_plan.wants(8)
    assert nv_plan.wants(32)
    assert quant_plan((p1, nv)) is None


def test_dep_draft_head_requires_group_greedy_and_graph_capture(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    head = SimpleNamespace(
        weight=torch.empty((16, 16), dtype=torch.float8_e4m3fn),
        input_scale=torch.tensor([1.0]),
        weight_scale=torch.tensor([1.0]),
        dtype=torch.bfloat16,
    )
    lam = SimpleNamespace(fits_rows=lambda rows, elem_b: rows <= 64)
    lm_head = SimpleNamespace(_lam=lam, _head=head)
    draft_head = DepDraftHead(lm_head)

    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    assert draft_head.supports(8) is False

    draft_head.set_group_greedy_allowed(True)
    assert draft_head.supports(8) is True
    assert draft_head.supports(128) is False

    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    assert draft_head.supports(8) is False

    dummy_model = SimpleNamespace(_dep_draft_head=None)
    assert ShortcutForCausalLM.samples_from_vocab_shards.fget(dummy_model) is False
    dummy_model._dep_draft_head = draft_head
    assert ShortcutForCausalLM.samples_from_vocab_shards.fget(dummy_model) is True


def test_prepare_gdp_step_allows_none_intermediate_state_indices_under_replay() -> None:
    meta = SimpleNamespace(
        state_indices=torch.tensor([3, 7], dtype=torch.int32),
        has_initial_states=torch.tensor([False, False]),
        query_start_loc=torch.tensor([0, 3, 6], dtype=torch.int32),
        query_start_loc_long=torch.tensor([0, 3, 6], dtype=torch.int64),
    )
    md = SimpleNamespace(
        num_contexts=0,
        num_ctx_tokens=0,
        seq_lens=torch.tensor([3, 3], dtype=torch.int32),
        mamba_metadata=meta,
        kv_cache_manager=SimpleNamespace(intermediate_state_indices=None),
    )
    step = prepare_gdp_step(md, n_rows=6)
    assert step.decodes == 2
    assert step.width == 3
    assert step.intermediate_rows is None

    md.kv_cache_manager.intermediate_state_indices = torch.tensor([10, 11, 12], dtype=torch.int32)
    step_non_replay = prepare_gdp_step(md, n_rows=6)
    assert torch.equal(step_non_replay.intermediate_rows, torch.tensor([10, 11], dtype=torch.int32))


def test_call_experts_and_fused_nvfp4_small_m_dispatch(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[tuple[str, tuple[object, ...]]] = []
    out_sentinel = torch.zeros((4, 256), dtype=torch.float32)

    monkeypatch.setattr(nvfp4_ops, "small_m_supported", lambda *a: True)
    monkeypatch.setattr(
        nvfp4_ops,
        "small_m_nvfp4_preq_moe",
        lambda *a: (seen.append(("small_m_preq", a)), out_sentinel)[1],
    )
    monkeypatch.setattr(
        nvfp4_ops,
        "small_m_nvfp4_moe",
        lambda *a: (seen.append(("small_m", a)), out_sentinel)[1],
    )
    monkeypatch.setattr(
        nvfp4_ops,
        "nvfp4_fused_preq_moe",
        lambda *a: (seen.append(("fused_preq", a)), out_sentinel)[1],
    )

    up = Nvfp4Projection(
        torch.empty((4, 256, 128), dtype=torch.uint8),
        torch.empty((4, 256, 16), dtype=torch.uint8),
        torch.ones(4),
        torch.ones(4),
        256,
        uniform_input_scale=True,
    )
    down = Nvfp4Projection(
        torch.empty((4, 256, 128), dtype=torch.uint8),
        torch.empty((4, 256, 16), dtype=torch.uint8),
        torch.ones(4),
        torch.ones(4),
        256,
        uniform_input_scale=True,
    )
    dec = ShortcutDecoder.__new__(ShortcutDecoder)
    dec.moe_ep_rank = 0
    dec.clamp = 16.0
    p = {
        "placement": None,
        "is_nvfp4_experts": True,
        "experts_up": up,
        "experts_down": down,
        "expert_op": partial(fused_nvfp4_experts, num_slots=16, batch_invariant=False),
    }
    x = torch.zeros((4, 256), dtype=torch.bfloat16)
    ids = torch.zeros((4, 2), dtype=torch.int32)
    weights = torch.ones((4, 2), dtype=torch.float32)
    x_fp4 = (torch.zeros((4, 128), dtype=torch.uint8), torch.zeros((4, 16), dtype=torch.uint8))

    assert dec._call_experts(p, x, ids, weights, x_fp4=x_fp4) is out_sentinel
    assert seen[-1][0] == "small_m_preq"

    assert dec._call_experts(p, x, ids, weights) is out_sentinel
    assert seen[-1][0] == "small_m"

    p["expert_op"] = partial(fused_nvfp4_experts, num_slots=16, batch_invariant=True)
    assert dec._call_experts(p, x, ids, weights, x_fp4=x_fp4) is out_sentinel
    assert seen[-1][0] == "fused_preq"

    monkeypatch.setattr(nvfp4_modeling, "IS_CUTLASS_DSL_AVAILABLE", True)
    monkeypatch.setattr(nvfp4_modeling, "is_blackwell_datacenter", lambda: True)
    nv_dec = nvfp4_modeling.Nvfp4Decoder.__new__(nvfp4_modeling.Nvfp4Decoder)
    torch.nn.Module.__init__(nv_dec)
    nv_dec.moe_ep_size = 2
    nv_dec.batch_invariant = False
    nv_dec.model_config = SimpleNamespace(moe_disable_finalize_fusion=False)
    nv_dec.topk = 2
    nv_dec.clamp = 16.0
    online_views = {
        "experts_up": up,
        "experts_down": down,
        "expert_op": grouped_quantized_experts,
        "placement": SimpleNamespace(online=True),
        "use_nvfp4_ag": True,
    }
    monkeypatch.setattr(ShortcutDecoder, "_moe_views", lambda self, prefix: online_views.copy())
    resolved = nv_dec._moe_views("l0_")
    assert resolved["expert_op"] is grouped_quantized_experts
    assert resolved["use_nvfp4_ag"] is False
