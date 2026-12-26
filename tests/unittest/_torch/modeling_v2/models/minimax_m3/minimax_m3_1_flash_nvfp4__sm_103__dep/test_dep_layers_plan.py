# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The load-time choices of the MiniMax-M3.1 sm_103 DEP ModelCore's decode-step layer kernels, CPU only: which pinned
tactic a decode-graph MXFP8 GEMM takes at each row count, where its producer releases it early, the shared expert's
CTA cap beside MegaMoE and the SwiGLU epilogue's tile.
Also the host-side dispatch the decode step takes per call: which MXFP8 hand-off offers a projection takes, where the
pinned GEMMs give way to the stock dispatch, when the staged router chain gives the step back to the stock gate, and
how a MoE forward that failed after deferring its top-k reduce leaves the MegaMoE backend."""

from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch.modeling_v2._router_index import NoTarget

try:
    from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_1_flash_nvfp4__sm_103__dep import (  # noqa: E501
        handoff,
    )
    from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_1_flash_nvfp4__sm_103__dep.layers import (  # noqa: E501
        decoder,
        plan,
        router_stage,
    )
    from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_1_flash_nvfp4__sm_103__dep.layers.kernels import (  # noqa: E501
        m31_router_chain,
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


def test_handoff_apply_returns_the_projection_in_the_input_shape(monkeypatch):
    hidden, out_features = 64, 5
    linear = SimpleNamespace(
        weight=torch.zeros(out_features, hidden, dtype=torch.uint8),
        weight_scale=torch.zeros(8, dtype=torch.uint8),
        dtype=torch.bfloat16,
        mxfp8_allowed_backends=DEFAULT_BACKENDS,
    )
    source = torch.zeros(2, 3, hidden, dtype=torch.bfloat16)
    act = torch.zeros(2, 3, hidden, dtype=torch.uint8)
    scales = torch.zeros(512, dtype=torch.uint8)
    handoff.offer(linear, source, act, scales)
    gemm_out = torch.arange(6 * out_features, dtype=torch.bfloat16).reshape(6, out_features)
    seen = []

    def gemm(act_e4m3, act_sf, weight, weight_scale, dtype, backends):
        seen.append((tuple(act_e4m3.shape), act_sf is scales, backends))
        return gemm_out

    monkeypatch.setattr(handoff, "_GEMM_OVERRIDE", gemm)
    monkeypatch.setattr(handoff.HandoffMxfp8LinearMethod, "_autotune_dispatch", lambda self: True)
    method = handoff.HandoffMxfp8LinearMethod.__new__(handoff.HandoffMxfp8LinearMethod)
    method.use_cutlass = True
    bias = torch.full((out_features,), 0.5, dtype=torch.bfloat16)
    out = method.apply(linear, source, bias)
    # The GEMM runs on the offered rows flattened; the result comes back in the input's leading shape, with the bias.
    assert seen == [((6, hidden), True, DEFAULT_BACKENDS)]
    assert out.shape == (2, 3, out_features)
    assert torch.equal(out, (gemm_out + bias).reshape(2, 3, out_features))
    assert not _pending(linear)


def _misaligned(rows, cols, dtype=torch.bfloat16):
    """A contiguous [rows, cols] view that starts one element (2 bytes) past a 16-byte boundary."""
    return torch.zeros(1 + rows * cols, dtype=dtype)[1:].view(rows, cols)


def test_forced_cute_quantize_declines_a_misaligned_input(monkeypatch):
    # The CPU stages have no CUDA device: answer the capture check here and keep the seen set local to the test.
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(solopt_mxfp8_pins, "_QUANT_CUTE_SEEN", set())
    aligned = torch.zeros(20, O_PROJ[1], dtype=torch.bfloat16)
    assert solopt_mxfp8_pins.quant_takes_cute(aligned, O_PROJ[0])
    # The CuTe DSL quantizers load 16-byte vectors: a misaligned input keeps the tuned quantizer.
    assert not solopt_mxfp8_pins.quant_takes_cute(_misaligned(20, O_PROJ[1]), O_PROJ[0])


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


@pytest.mark.parametrize("form", [0, 32])
@pytest.mark.parametrize("operand", ["x", "split_w", "bias"])
def test_router_chain_declines_misaligned_operands(monkeypatch, operand, form):
    monkeypatch.setattr(m31_router_chain, "stage_kernel", lambda rows: (16, form))
    rows = 64
    operands = {
        "x": torch.zeros(rows, m31_router_chain.HIDDEN, dtype=torch.bfloat16),
        "split_w": torch.zeros(
            m31_router_chain.NUM_EXPERTS, m31_router_chain.KTOT, dtype=torch.bfloat16
        ),
        "bias": torch.zeros(m31_router_chain.NUM_EXPERTS, dtype=torch.float32),
    }
    flat = torch.zeros(1 + operands[operand].numel(), dtype=operands[operand].dtype)
    operands[operand] = flat[1:].view(operands[operand].shape)
    launched = []
    ops = SimpleNamespace(minimax_m31_dep_router_chain_stage=lambda *args: launched.append(args))
    monkeypatch.setattr(m31_router_chain, "_ops", lambda: ops)
    idx = torch.zeros(rows, 8, dtype=torch.int64)
    w = torch.zeros(rows, 8, dtype=torch.float32)
    out = m31_router_chain.stage(
        operands["x"], operands["split_w"], operands["bias"], 8, 2.5, idx, w
    )
    # x and the weight are TMA operands in both forms; the counter-gated form also reads the bias in 16-byte loads.
    declined = operand != "bias" or form != 0
    assert (out is None) == declined
    assert len(launched) == (0 if declined else 1)


def test_router_chain_gives_ineligible_steps_to_the_stock_gate(monkeypatch):
    out, calls = _router_call([120, 100])
    assert out == "logits" and len(calls) == 1 and calls[0][5] == 120
    # A peer's 160 rows exceed the scheduler's 128-row chunk: the stock gate and route stage run.
    assert _router_call([120, 160], max_num_tokens=128) == (None, [])
    monkeypatch.setattr(router_stage, "get_active_route_capture", lambda: object())
    assert _router_call([120, 100]) == (None, [])


class _DeferredPlane:
    shape = torch.Size((3, 16))
    plane = torch.zeros(3, 8, 16, dtype=torch.bfloat16)

    def __init__(self):
        self.reduced_into = None

    def add_into(self, shared, enable_pdl):
        self.reduced_into = shared
        return shared


class _DeferringBackend:
    def __init__(self, deferred):
        self.deferred = deferred
        self.calls = []

    def m31_take_deferred_topk_reduce(self):
        self.calls.append("take")
        return self.deferred

    def m31_clear_deferred_topk_reduce(self):
        self.calls.append("clear")


@pytest.mark.parametrize("launched", [True, False], ids=["plane-left", "no-plane"])
def test_a_failed_moe_forward_runs_the_reduce_it_deferred(monkeypatch, launched):
    # The reduce waits for every peer's epoch arrival, which the next launch's inputs must follow.
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    deferred = _DeferredPlane() if launched else None
    backend = _DeferringBackend(deferred)
    decoder._drain_deferred_topk_reduce(backend)
    assert backend.calls == ["take"]
    if launched:
        scratch = deferred.reduced_into
        assert tuple(scratch.shape) == (3, 16) and scratch.dtype == torch.bfloat16


def test_a_failed_moe_forward_under_capture_only_drops_the_request(monkeypatch):
    # A captured launch never ran, so there is no plane to reduce.
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    backend = _DeferringBackend(_DeferredPlane())
    decoder._drain_deferred_topk_reduce(backend)
    assert backend.calls == ["clear"]
