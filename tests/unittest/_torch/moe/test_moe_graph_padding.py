# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from tensorrt_llm._torch.moe.expert_statistic import ExpertStatistic
from tensorrt_llm._torch.moe.fused_moe import moe_scheduler as scheduler
from tensorrt_llm._torch.moe.fused_moe.impl_contract import MoEInputRequirement
from tensorrt_llm._torch.utils import model_extra_attrs


@pytest.mark.cpu_only
@pytest.mark.parametrize("backend_ok,comm_ok", [(True, True), (False, True), (True, False)])
def test_graph_padding_capability_gate(backend_ok, comm_ok):
    padding = torch.tensor([False, True])
    moe = SimpleNamespace(
        backend=SimpleNamespace(
            capabilities=SimpleNamespace(supports_graph_padding_trim=backend_ok)
        ),
        comm=SimpleNamespace(supports_graph_padding_trim=comm_ok),
    )
    with model_extra_attrs({"moe_graph_padding": padding}):
        assert scheduler._get_supported_graph_padding(moe) is (
            padding if backend_ok and comm_ok else None
        )


@pytest.mark.cpu_only
def test_graph_padding_rejects_invalid_chunk_bounds():
    slots = torch.tensor([[0], [1]], dtype=torch.int32)
    padding = torch.tensor([True])
    for offset in (0, -1):
        with pytest.raises(ValueError, match="exceeds"):
            scheduler._mask_prefill_padding_routes(slots, padding, offset)


@pytest.mark.cpu_only
@pytest.mark.parametrize("eplb", [False, True])
@pytest.mark.parametrize("replay", [False, True])
def test_graph_padding_scheduler_statistics_and_replay(monkeypatch, eplb, replay):
    original = torch.tensor([[0, 1], [2, 3], [0, 1], [2, 3]], dtype=torch.int32)
    replay_slots = torch.ones_like(original)
    padding = torch.tensor([False, False, True, True])
    statistic = ExpertStatistic(0, 0, 2)
    statistic._set_iter(0)
    monkeypatch.setattr(ExpertStatistic, "expert_statistic_obj", statistic)
    calibrator = SimpleNamespace(
        maybe_collect_or_replay_slots=lambda n, slots: replay_slots if replay else slots
    )
    monkeypatch.setattr(scheduler, "get_calibrator", lambda: calibrator)
    moe = Mock()
    moe.backend = SimpleNamespace(
        capabilities=SimpleNamespace(supports_graph_padding_trim=True),
        input_requirement=MoEInputRequirement(),
        _supports_load_balancer=lambda: True,
        quantize_input=lambda x: (x, None),
        run_moe=lambda ctx, **kwargs: ctx.x,
        fused_route_quant_enabled=False,
        try_route_with_sort=lambda *args: None,
    )
    moe._using_load_balancer.return_value = eplb
    moe._using_dynamic_load_balancer.return_value = False
    moe._maybe_get_perfect_router_expert_ids.side_effect = lambda ids: ids
    dispatched = []

    def dispatch(**kwargs):
        dispatched.append(kwargs["token_selected_slots"])
        return (
            kwargs["hidden_states"],
            kwargs["hidden_states_sf"],
            kwargs["token_selected_slots"],
            kwargs["token_final_scales"],
        )

    moe.comm = SimpleNamespace(
        supports_graph_padding_trim=True,
        supports_post_quant_dispatch=lambda: True,
        uses_internal_dispatch_quantization=lambda: False,
        carries_unrouted_rows=lambda: True,
        dispatch=dispatch,
        combine=lambda x, **kwargs: x,
    )
    moe.routing_method = SimpleNamespace(
        experts_per_token=2,
        apply=lambda *args: (original, torch.ones_like(original, dtype=torch.float32)),
    )
    moe.apply_router_weight_on_input = False
    moe.layer_load_balancer = eplb
    moe.num_slots = 4
    moe.use_dp = True
    moe.layer_idx = 0
    moe.enable_dummy_allreduce = False
    moe.quant_scales = None
    # Map negative slots to an in-range slot (0) to verify re-masking precedes ExpertStatistic.
    moe._load_balancer_route.side_effect = lambda slots, dp: torch.where(slots < 0, 0, slots)
    captured = []
    monkeypatch.setattr(
        scheduler,
        "get_active_route_capture",
        lambda: SimpleNamespace(
            capture=lambda layer, routes, offset: captured.append(routes.clone())
        ),
    )
    runner = scheduler.ExternalCommMoEScheduler(moe)
    monkeypatch.setattr(runner, "_build_run_context", lambda **kwargs: SimpleNamespace(**kwargs))
    with model_extra_attrs({"moe_graph_padding": padding}):
        runner._forward_chunk_impl(
            torch.ones(4, 8), torch.ones(4, 4), torch.float32, [4], True, True, True
        )
    expected = replay_slots.clone() if replay else original.clone()
    expected[2:] = -1
    torch.testing.assert_close(dispatched[0], expected)
    torch.testing.assert_close(statistic._records["0_0"], torch.ones(4, dtype=torch.int64))
    assert (original >= 0).all() and (replay_slots == 1).all()
    torch.testing.assert_close(captured[0], original)
    if eplb:
        warmup_counted = moe._load_balancer_count_warmup.call_args.args[0]
        assert (warmup_counted[2:] == -1).all()
        counted = moe._load_balancer_update_statistic.call_args.args[0]
        assert (counted[2:] == -1).all()


@pytest.mark.cpu_only
def test_graph_padding_input_preparation_and_opt_out(monkeypatch):
    from tensorrt_llm._torch.pyexecutor.engine.runners.decoder import inputs as decoder_inputs
    from tensorrt_llm.llmapi.llm_args import PrefillCudaGraphBackend

    inp = object.__new__(decoder_inputs.DecoderInputPreparer)
    inp._config = SimpleNamespace(prefill_cuda_graph_backend=PrefillCudaGraphBackend.BREAKABLE)
    inp._moe_row_is_padding_cuda = torch.ones(8, dtype=torch.bool)
    inp.moe_graph_padding = None
    state = SimpleNamespace(prefill=False)
    monkeypatch.setattr(
        decoder_inputs, "get_per_request_prefill_cuda_graph_flag", lambda: state.prefill
    )

    state.prefill = True
    inp._publish_moe_graph_padding(3, 8)
    assert inp.moe_graph_padding is not None
    assert inp.moe_graph_padding.tolist() == [False] * 3 + [True] * 5
    pointer = inp.moe_graph_padding.data_ptr()

    # Exact bucket hit retains the same device buffer address so capture records the trim.
    inp._publish_moe_graph_padding(8, 8)
    assert inp.moe_graph_padding is not None
    assert not inp.moe_graph_padding.any()
    assert inp.moe_graph_padding.data_ptr() == pointer

    # Empty DP rank participating in a BCG bucket marks all rows as padding.
    inp._publish_moe_graph_padding(0, 4)
    assert inp.moe_graph_padding is not None
    assert inp.moe_graph_padding.tolist() == [True] * 4
    assert inp.moe_graph_padding.data_ptr() == pointer

    # Out-of-bounds calls raise immediately rather than silently slicing short.
    with pytest.raises(ValueError, match="Invalid BCG padding bounds"):
        inp._publish_moe_graph_padding(3, 9)
    with pytest.raises(ValueError, match="Invalid BCG padding bounds"):
        inp._publish_moe_graph_padding(5, 4)

    # Non-BCG step clears the mask.
    state.prefill = False
    inp._publish_moe_graph_padding(3, 8)
    assert inp.moe_graph_padding is None

    # Opt-out (TLLM_MOE_TRIM_GRAPH_PADDING=0 -> mask buffer is None).
    state.prefill = True
    inp._moe_row_is_padding_cuda = None
    inp._publish_moe_graph_padding(3, 8)
    assert inp.moe_graph_padding is None


@pytest.mark.cpu_only
def test_piecewise_graph_never_publishes_trim_mask(monkeypatch):
    from tensorrt_llm._torch.pyexecutor.engine.runners.decoder import inputs as decoder_inputs
    from tensorrt_llm.llmapi.llm_args import PrefillCudaGraphBackend

    inp = object.__new__(decoder_inputs.DecoderInputPreparer)
    monkeypatch.setattr(decoder_inputs, "get_per_request_prefill_cuda_graph_flag", lambda: True)
    inp._config = SimpleNamespace(prefill_cuda_graph_backend=PrefillCudaGraphBackend.PIECEWISE)
    inp._moe_row_is_padding_cuda = torch.ones(8, dtype=torch.bool)
    inp.moe_graph_padding = inp._moe_row_is_padding_cuda
    inp._publish_moe_graph_padding(3, 8)
    assert inp.moe_graph_padding is None
    assert inp._moe_row_is_padding_cuda.all()


@pytest.mark.cpu_only
@pytest.mark.parametrize("offset", [0, 2, None])
def test_graph_padding_chunk_offsets(offset):
    routes = torch.tensor([[0, 1], [1, 0]], dtype=torch.int32)
    padding = torch.tensor([False, False, False, True])
    expected = routes.clone()
    if offset is None:
        expected.fill_(-1)
    elif offset == 2:
        expected[1] = -1
    torch.testing.assert_close(
        scheduler._mask_prefill_padding_routes(routes, padding, offset), expected
    )
