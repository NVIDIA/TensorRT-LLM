# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The load-time choices of the MiniMax-M3.1 sm_103 DEP ModelCore's decode-step layer kernels, CPU only: which pinned
tactic a decode-graph MXFP8 GEMM takes at each row count, where its producer releases it early, the shared expert's
CTA cap beside MegaMoE and the SwiGLU epilogue's tile.
Also the host-side dispatch the decode step takes per call: which MXFP8 hand-off offers a projection takes, where the
pinned GEMMs give way to the stock dispatch, and when the staged router chain gives the step back to the stock gate."""

from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch.modeling_v2._router_index import NoTarget

try:
    from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_1_flash_nvfp4__sm_103__dep import (  # noqa: E501
        handoff,
    )
    from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_1_flash_nvfp4__sm_103__dep.layers import (  # noqa: E501
        plan,
        router_stage,
    )
    from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_1_flash_nvfp4__sm_103__dep.layers.kernels import (  # noqa: E501
        solopt_mxfp8_pins,
    )
except NoTarget as exc:
    pytest.skip(str(exc), allow_module_level=True)

pytestmark = pytest.mark.cpu_only

QKV = (9856, 6144)
O_PROJ = (6144, 8192)
SHARED_GATE_UP = (6144, 6144)
SHARED_DOWN = (6144, 3072)
DENSE_GATE_UP = (24576, 6144)


@pytest.mark.parametrize(
    "m, shape, expected",
    [
        # QKV: the row-range entries take 65..176 rows ahead of the 128 and 256 buckets.
        (64, QKV, ((256, 64), (2, 1), True, False, 1)),
        (65, QKV, ((128, 128), (1, 4), False, True, 1)),
        (176, QKV, ((128, 192), (4, 1), True, True, 1)),
        (177, QKV, ((256, 192), (2, 1), True, False, 1)),
        # O projection: the 64-row weight tile at 20..32 rows, the heuristic below 16.
        (20, O_PROJ, ((128, 64), (1, 4), False, True, 1)),
        (8, O_PROJ, plan.HEUR),
        # A shape without a table keeps the caller's GEMM.
        (64, (1024, 6144), None),
    ],
)
def test_entry_for_picks_the_most_specific_entry(m, shape, expected):
    assert plan.entry_for(m, *shape) == expected


def test_weight_first_kernel_rows():
    # Dense layers never take it; QKV takes it from the first row with a low-M entry.
    for m in (8, 256):
        assert not plan.weight_first_takes(m, *DENSE_GATE_UP)
        assert not plan.weight_first_takes(m, 6144, 12288)
    assert not plan.weight_first_takes(8, *QKV)
    assert plan.weight_first_takes(9, *QKV)


@pytest.mark.parametrize(
    "m, shape, blocks",
    [
        (8, QKV, None),
        (9, QKV, 4),
        (66, QKV, 4),
        (67, QKV, None),
        (40, O_PROJ, 8),
        (48, O_PROJ, None),
    ],
)
def test_early_producer_rows(m, shape, blocks):
    assert plan.early_producer_k_blocks(m, *shape) == blocks


@pytest.mark.parametrize(
    "m, shape, ctas",
    [
        (32, SHARED_GATE_UP, 24),
        (33, SHARED_GATE_UP, 0),
    ],
)
def test_shared_expert_ctas_beside_megamoe(m, shape, ctas):
    assert plan.shared_expert_max_ctas(m, *shape) == ctas


def test_swiglu_epilogue_takes_only_the_unswapped_128x64_tile():
    # Shared gate_up at 64..128 rows runs the 128 x 64 1x4-cluster tile without swap.
    assert plan.swiglu_epilogue_entry(96, *SHARED_GATE_UP) == ((128, 64), (1, 4), False, True, 1)
    # At 256 rows its entry is the swapped 256 x 64 tile.
    assert plan.swiglu_epilogue_entry(256, *SHARED_GATE_UP) is None
    # At 32 rows the heuristic's swapped low-M tile.
    assert plan.swiglu_epilogue_entry(32, *SHARED_GATE_UP) is None


# -- MXFP8 hand-offs ---------------------------------------------------------------------------------------------------

DEFAULT_BACKENDS = (
    "flashinfer_cutlass",
    "flashinfer_cute_dsl",
    "cutedsl_swap_ab",
    "cutedsl_dense",
    "trtllm_cutlass",
)


def _offer(required=False):
    linear = SimpleNamespace()
    source = torch.zeros(4, 64, dtype=torch.bfloat16)
    act = torch.zeros(4, 64, dtype=torch.uint8)
    scales = torch.zeros(512, dtype=torch.uint8)
    handoff.offer(linear, source, act, scales, required=required)
    return linear, source, act, scales


def _pending(linear) -> bool:
    return linear._mxfp8_offered_input is not None


def test_handoff_takes_the_offer_for_the_offered_tensor_only():
    linear, source, act, scales = _offer()
    taken = handoff._take(linear, source)
    assert taken is not None and taken[0].data_ptr() == act.data_ptr() and taken[1] is scales
    assert not _pending(linear)
    # A distinct tensor of the same shape: an optional offer gives way to the stock path.
    linear, source, _, _ = _offer()
    assert handoff._take(linear, source.clone()) is None
    assert not _pending(linear)


@pytest.mark.parametrize("same_tensor, usable", [(False, True), (True, False)])
def test_handoff_refuses_a_required_offer_it_cannot_take(same_tensor, usable):
    linear, source, _, _ = _offer(required=True)
    with pytest.raises(RuntimeError, match="unwritten"):
        handoff._take(linear, source if same_tensor else source.clone(), usable)
    assert not _pending(linear)
    # An optional offer the method cannot run falls back to the stock path on its written source.
    linear, source, _, _ = _offer()
    assert handoff._take(linear, source if same_tensor else source.clone(), usable) is None


def test_pinned_gemms_honor_the_mxfp8_backend_allowlist():
    assert solopt_mxfp8_pins.pins_allowed(DEFAULT_BACKENDS)
    assert not solopt_mxfp8_pins.pins_allowed(("trtllm_cutlass",))
    assert solopt_mxfp8_pins.pins_allowed(("flashinfer_cute_dsl",))
    assert not solopt_mxfp8_pins.pins_allowed(("flashinfer_cutlass", "trtllm_cutlass"))


# -- staged router chain -----------------------------------------------------------------------------------------------


def _router_call(all_rank_num_tokens, max_num_tokens=128):
    calls = []
    plan_ = router_stage.StagePlan(
        lambda *args: calls.append(args) or "logits",
        SimpleNamespace(
            e_score_correction_bias=torch.zeros(128),
            top_k=8,
            routing_impl=SimpleNamespace(routed_scaling_factor=2.5),
        ),
    )
    experts = SimpleNamespace(
        mapping=SimpleNamespace(moe_ep_rank=0), moe_max_num_tokens=max_num_tokens
    )
    x = torch.zeros(120, 8, dtype=torch.bfloat16)
    gate = SimpleNamespace(split_weight=torch.zeros(1))
    return router_stage.router_chain_stage(experts, plan_, x, gate, all_rank_num_tokens), calls


def test_router_chain_gives_ineligible_steps_to_the_stock_gate(monkeypatch):
    out, calls = _router_call([120, 100])
    assert out == "logits" and len(calls) == 1 and calls[0][5] == 120
    # A peer's 160 rows exceed the scheduler's 128-row chunk: the stock gate and route stage run.
    assert _router_call([120, 160], max_num_tokens=128) == (None, [])
    monkeypatch.setattr(router_stage, "get_active_route_capture", lambda: object())
    assert _router_call([120, 100]) == (None, [])
