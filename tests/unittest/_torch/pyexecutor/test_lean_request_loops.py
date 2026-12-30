# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""PyExecutor lean request loops on CPU: over random batches the lean response pass responds, terminates and keeps
exactly the requests the general pass does."""

import random
import types
from unittest.mock import MagicMock

import pytest

from tensorrt_llm._torch.pyexecutor.llm_request import LlmRequestState
from tensorrt_llm._torch.pyexecutor.py_executor import PyExecutor

pytestmark = pytest.mark.cpu_only

NUM_SEEDS = 60
_STATES = (
    (LlmRequestState.GENERATION_IN_PROGRESS, 12),
    (LlmRequestState.GENERATION_TO_COMPLETE, 1),
    (LlmRequestState.GENERATION_COMPLETE, 2),
    (LlmRequestState.DISAGG_GENERATION_TRANS_IN_PROGRESS, 1),
    (LlmRequestState.DISAGG_CONTEXT_TRANS_IN_PROGRESS, 1),
    (LlmRequestState.DISAGG_CONTEXT_COMPLETE, 1),
    (LlmRequestState.DISAGG_TRANS_ERROR, 1),
)


class _Request:
    """The request surface _handle_responses reads, recording every attribute it writes."""

    def __init__(self, **fields):
        object.__setattr__(self, "writes", [])
        object.__setattr__(self, "num_responses", 0)
        for name, value in fields.items():
            object.__setattr__(self, name, value)

    def __setattr__(self, name, value):
        self.writes.append(name)
        object.__setattr__(self, name, value)

    def create_response(self):
        object.__setattr__(self, "num_responses", self.num_responses + 1)
        return types.SimpleNamespace(result=types.SimpleNamespace())

    def update_perf_metrics(self, iter_counter):
        self.writes.append("update_perf_metrics")


def _request(request_id, rng):
    state = rng.choices([s for s, _ in _STATES], [w for _, w in _STATES])[0]
    return _Request(
        py_request_id=request_id,
        state=state,
        state_value=state.value,
        is_finished=state
        in (
            LlmRequestState.GENERATION_COMPLETE,
            LlmRequestState.DISAGG_CONTEXT_TRANS_IN_PROGRESS,
            LlmRequestState.DISAGG_CONTEXT_COMPLETE,
        ),
        is_disagg_generation_transmission_in_progress=(
            state == LlmRequestState.DISAGG_GENERATION_TRANS_IN_PROGRESS
        ),
        is_disagg_context_transmission_state=(
            state == LlmRequestState.DISAGG_CONTEXT_TRANS_IN_PROGRESS
        ),
        is_disagg_context_complete_state=state == LlmRequestState.DISAGG_CONTEXT_COMPLETE,
        is_attention_dp_dummy=rng.random() < 0.05,
        py_kv_transfer_timed_out=rng.random() < 0.05,
        is_generation_only_request=rng.random() < 0.5,
        py_gen_first_emitted=rng.random() < 0.7,
        py_csa2_remote_tail_mode=rng.choice((None, None, None, "destination")),
        py_decoding_iter=rng.choice((0, 1, 2, 3, 4, 5, 6, rng.randint(7, 45))),
        return_perf_metrics=rng.random() < 0.05,
        streaming=rng.random() < 0.8,
        py_draft_tokens=[rng.randrange(9) for _ in range(rng.randint(0, 3))],
        cached_tokens=0,
        py_per_pos_drafted=[],
        py_per_pos_accepted=[],
        py_total_draft_tokens=0,
        py_disaggregated_params=None,
    )


def _executor(requests, rng_config):
    executor = object.__new__(PyExecutor)
    executor.kv_connector_manager = None
    executor.dense_dwdp_manager = None
    executor.active_requests = list(requests)
    executor.perf_manager = MagicMock(enabled=False)
    executor.iter_counter = 1
    executor.stream_interval = rng_config["stream_interval"]
    executor.first_content_emit_iters = rng_config["first_content_emit_iters"]
    executor.disable_overlap_scheduler = rng_config["disable_overlap_scheduler"]
    executor.dist = types.SimpleNamespace(rank=0, world_size=1)
    executor.kv_cache_transceiver = None
    executor.enable_attention_dp = False
    executor.should_exclude_last_generation_logits = False
    executor.force_terminate_ctx_for_partial_reuse = False
    executor._enqueue_responses = MagicMock()
    executor._terminate_request = MagicMock()
    executor._disagg_coordinator = MagicMock()
    executor._disagg_coordinator.inflight_cancel_active.return_value = rng_config["inflight_cancel"]
    executor._disagg_coordinator.request_cancellation.return_value = True
    return executor


def _pass(seed, lean):
    rng = random.Random(seed)
    config = dict(
        stream_interval=rng.choice((1, 2, 4, 20)),
        first_content_emit_iters=rng.choice((1, 1, 3)),
        disable_overlap_scheduler=rng.random() < 0.3,
        inflight_cancel=rng.random() < 0.5,
        emit_first_iter=rng.random() < 0.7,
    )
    requests = [_request(i, rng) for i in range(rng.randint(0, 40))]
    executor = _executor(requests, config)
    kwargs = dict(emit_first_iter=config["emit_first_iter"])
    if lean:
        kwargs["lean"] = True
    finished = PyExecutor._handle_responses(executor, **kwargs)
    outcome = dict(
        finished=[r.py_request_id for r in finished],
        active=[r.py_request_id for r in executor.active_requests],
        responded=[req_id for req_id, _ in executor._enqueue_responses.call_args.args[0]],
        terminated=[c.args[0].py_request_id for c in executor._terminate_request.call_args_list],
        timed_out=[r.py_request_id for r in executor.disagg.fail_timed_out.call_args.args[0]],
        per_request=[
            (
                r.py_request_id,
                r.num_responses,
                r.py_gen_first_emitted,
                [w for w in r.writes if w not in ("draft_tokens", "decoding_iter")],
            )
            for r in requests
        ],
    )
    published = {r.py_request_id for r in requests if "decoding_iter" in r.writes}
    return outcome, published, requests


@pytest.mark.parametrize("seed", range(NUM_SEEDS))
def test_lean_response_pass_matches_general_pass(seed):
    general, general_published, requests = _pass(seed, lean=False)
    lean, lean_published, _ = _pass(seed, lean=True)
    assert lean == general
    # The lean pass skips the publication only for requests that stay active without a response.
    skipped = general_published - lean_published
    assert lean_published <= general_published
    quiet = {
        r.py_request_id
        for r in requests
        if r.num_responses == 0 and r.py_request_id in general["active"]
    }
    assert skipped <= quiet


def _adp_executor(requests, transceiver, scheduler_aware):
    executor = object.__new__(PyExecutor)
    executor.active_requests = requests
    executor.kv_cache_transceiver = object() if transceiver else None
    executor._enable_scheduler_aware_adp_dummy = scheduler_aware
    executor.scheduler = types.SimpleNamespace(
        is_request_in_schedulable_state=lambda req: req.schedulable
    )
    return executor


@pytest.mark.parametrize("seed", range(20))
@pytest.mark.parametrize("transceiver", [False, True])
@pytest.mark.parametrize("scheduler_aware", [False, True])
def test_schedulable_count_at_most_one(seed, transceiver, scheduler_aware):
    rng = random.Random(seed)
    requests = [
        types.SimpleNamespace(
            schedulable=rng.random() < 0.3,
            is_disagg_generation_init_state=rng.random() < 0.3,
            is_disagg_generation_transmission_in_progress=rng.random() < 0.3,
        )
        for _ in range(rng.randint(0, 6))
    ]
    executor = _adp_executor(requests, transceiver, scheduler_aware)
    count = PyExecutor._count_schedulable_active_requests(executor)
    assert PyExecutor._count_schedulable_active_requests(executor, at_most_one=True) == min(
        count, 1
    )
