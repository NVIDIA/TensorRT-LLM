# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU contract tests for Nemotron Shortcut integration wiring (7A, 7B(i), 7C, 1A, 3B(i))."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.decoder import (
    DepDraftHead,
    ShortcutForCausalLM,
    bind_projection,
)
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.nvfp4__sm_10x__default.ops import (
    Fp8Projection,
    Nvfp4Projection,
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
