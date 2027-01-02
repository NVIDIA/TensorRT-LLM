# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU tests of the adaptive EPLB balancer and of the hooks the MoE modules call on it."""

import dataclasses
import json
import math
import multiprocessing
import os
import socket
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier, Event, local
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch
from _torch.moe.features.adaptive_eplb import adaptive_eplb_reference as reference
from _torch.moe.features.adaptive_eplb._calibration import EP_SIZE, NUM_SLOTS, _calibration

from tensorrt_llm._torch.moe.fused_moe import moe_load_balancer as base
from tensorrt_llm._torch.moe.fused_moe.adaptive_eplb import balancer as module
from tensorrt_llm._torch.moe.fused_moe.adaptive_eplb import calibrate
from tensorrt_llm._torch.moe.fused_moe.adaptive_eplb.balancer import AdaptiveMoeLoadBalancer
from tensorrt_llm._torch.moe.fused_moe.adaptive_eplb.policy import TimeModel, build_route_tables
from tensorrt_llm.llmapi.llm_args import MoeAdaptiveLoadBalancerConfig

pytestmark = pytest.mark.cpu_only

NUM_EXPERTS, TOP_K = 8, 2  # two spare slots per rank: the fewest
ASSIGNMENTS = [(2 * r + j) % 8 for r in range(4) for j in range(4)]  # rank r, slot j < 4


@pytest.fixture(autouse=True)
def cpu_ops(monkeypatch):
    """The route and statistics ops on CPU tensors: their Python versions."""
    monkeypatch.setattr(torch.ops.trtllm, "adaptive_eplb_route_into", reference.route_into, False)
    monkeypatch.setattr(torch.ops.trtllm, "adaptive_eplb_record", reference.record, False)


def _balancer(
    ep_rank: int = 1, server_role: str | None = None, **fields
) -> AdaptiveMoeLoadBalancer:
    config = MoeAdaptiveLoadBalancerConfig(num_slots=NUM_SLOTS, **fields)
    config.setup(ep_rank=ep_rank, ep_size=EP_SIZE)
    return AdaptiveMoeLoadBalancer(
        ep_rank=ep_rank, ep_size=EP_SIZE, config=config, mapping=None, server_role=server_role
    )


def _observe(balancer, generation: int, context: int = 0, warmup: bool = False) -> None:
    """The executor's call before ``generation`` generation and ``context`` context requests."""
    balancer.observe_scheduled_batch(generation, not context, warmup, lambda start, stop: (0, 0, 0))


def _counts(*values: float) -> torch.Tensor:
    return torch.tensor(values, dtype=torch.float32)


def test_a_batch_with_context_requests_counts_only_its_generation_rows():
    """On a disaggregated generation server the executor names the rows of the generation tokens
    of a batch that also runs context requests (they follow the context tokens); the statistics
    count those rows and the forward, also across a chunked forward, and the router path hands such
    a batch to the separate launches. Without the rows a mixed batch records nothing, as before."""
    balancer = _balancer(server_role="generation")
    layer = balancer.add_layer(NUM_EXPERTS, TOP_K, NUM_SLOTS // EP_SIZE)
    layer.prepare_device_state(torch.int64, "cpu")
    context = torch.tensor([[7, 6]] * 3, dtype=torch.int32)  # 3 context tokens, all on experts 7, 6
    generation = torch.tensor([[0, 1], [0, 2]], dtype=torch.int32)
    ids = torch.cat([context, generation])
    balancer.observe_scheduled_batch(2, False, False, lambda start, stop: (0, 0, 0), (3, 5))
    assert balancer.recording and balancer.counted_rows == (3, 5)
    assert layer.router_route(True) is None
    layer.update_statistic_with_local_ids(ids, True, True)
    assert layer.route(ids).shape == ids.shape  # the route still maps every row
    assert torch.equal(layer.statistics.rows, _counts(2, 1, 1, 0, 0, 0, 0, 0))
    assert layer.statistics.forwards.item() == 1
    # A chunked forward: chunk 1 holds 2 context tokens, chunk 2 the third and the generation ones.
    layer.update_statistic_with_local_ids(ids[:2], True, False)
    layer.route(ids[:2])
    layer.update_statistic_with_local_ids(ids[2:], False, True)
    layer.route(ids[2:])
    assert torch.equal(layer.statistics.rows, _counts(4, 2, 2, 0, 0, 0, 0, 0))
    assert layer.statistics.forwards.item() == 2
    # A generation-only batch counts every row again.
    _observe(balancer, 2)
    assert balancer.counted_rows is None and layer.router_route(True) is not None
    layer.update_statistic_with_local_ids(generation, True, True)
    layer.route(generation)
    assert torch.equal(layer.statistics.rows, _counts(6, 3, 3, 0, 0, 0, 0, 0))
    # A mixed batch without generation rows (or with none) records nothing.
    for rows in (None, (3, 3)):
        balancer.observe_scheduled_batch(2, False, False, lambda start, stop: (0, 0, 0), rows)
        assert not balancer.recording and balancer.counted_rows is None


def _replica_layer(server_role: str | None = None):
    """A balancer and its layer whose route table holds a replica of expert 0 in rank 0's spare
    slot 2, beside its home slot 0."""
    balancer = _balancer(server_role=server_role)
    layer = balancer.add_layer(NUM_EXPERTS, TOP_K, NUM_SLOTS // EP_SIZE)
    layer.prepare_device_state(torch.int64, "cpu")
    layout = layer.home_layout()
    layout[2] = 0
    table = build_route_tables(layout, None, NUM_EXPERTS, NUM_SLOTS).packed()
    balancer.route_tables("cpu")[0].copy_(torch.tensor(table, dtype=torch.int32))
    return balancer, layer


EXPERT_0 = torch.tensor([[0, 1]] * 8, dtype=torch.int32)  # 8 rows of experts 0 and 1


def _slots_of_expert_0(layer, ids: torch.Tensor = EXPERT_0) -> set[int]:
    """The slots a forward of ``ids`` routes expert 0 to, through the statistics and route hooks."""
    layer.update_statistic_with_local_ids(ids, True, True)
    return set(layer.route(ids)[:, 0].tolist())


def test_an_aggregated_server_counts_no_step_with_context_tokens_and_routes_it_as_installed():
    """On an aggregated server (no disaggregated role) a prefill or mixed step counts nothing and
    times nothing, and still routes by the installed table (the replica serves it too), through
    the route op and the router alike; the next generation-only step counts again."""
    balancer, layer = _replica_layer()
    seen = []
    balancer.runtime = SimpleNamespace(
        observe_step=seen.append, wants_request_progress=False, failure=None
    )
    assert balancer.generation_steps_only
    _observe(balancer, 2)
    assert _slots_of_expert_0(layer) == {0, 2}  # the replica serves the decode step
    counted = (layer.statistics.rows.clone(), layer.statistics.forwards.item())
    assert torch.equal(counted[0], _counts(8, 8, 0, 0, 0, 0, 0, 0)) and counted[1] == 1
    for generation, rows in ((0, None), (2, (3, 5))):  # a prefill step, then a mixed one
        balancer.observe_scheduled_batch(
            generation, False, False, lambda start, stop: (0, 0, 0), rows
        )
        assert not balancer.recording and balancer.counted_rows is None
        assert balancer.recording_flag("cpu").item() == 0
        assert _slots_of_expert_0(layer) == {0, 2}
        table, *_, enabled, first = layer.router_route(True)
        assert table is layer._table_row and enabled is layer._off and first
        assert torch.equal(layer.statistics.rows, counted[0])
        assert layer.statistics.forwards.item() == counted[1]
    _observe(balancer, 2)
    assert balancer.recording
    assert _slots_of_expert_0(layer) == {0, 2}
    assert torch.equal(layer.statistics.rows, _counts(16, 16, 0, 0, 0, 0, 0, 0))
    assert seen == [2, None, None, 2]


def test_every_rank_leaves_a_step_uncounted_when_any_rank_runs_context_tokens():
    """The decoder runner hands the balancer every rank's context requests from the forward's
    token count exchange: a rank whose own batch is generation-only counts nothing when a peer
    runs context tokens; a batch with context requests counts nothing even when the exchange
    reports none for it; without the exchange this rank's batch decides. The routes stay the
    installed ones throughout."""
    balancer, layer = _replica_layer()
    _observe(balancer, 2)
    balancer.observe_step_contexts([0, 3, 0, 0])
    assert not balancer.recording and balancer.recording_flag("cpu").item() == 0
    assert _slots_of_expert_0(layer) == {0, 2}
    assert torch.equal(layer.statistics.rows, _counts(0, 0, 0, 0, 0, 0, 0, 0))
    balancer.observe_scheduled_batch(2, False, False, lambda start, stop: (0, 0, 0), (1, 3))
    assert not balancer.recording
    balancer.observe_step_contexts([0, 0, 0, 0])
    assert not balancer.recording and balancer.counted_rows is None
    _observe(balancer, 2)
    balancer.observe_step_contexts([0, 0, 0, 0])
    assert balancer.recording and balancer.counted_rows is None
    _observe(balancer, 0, context=1)
    balancer.observe_step_contexts(None)
    assert not balancer.recording
    _observe(balancer, 2)
    balancer.observe_step_contexts(None)
    assert balancer.recording


def test_a_counted_forward_gives_the_runtime_its_launch_rows(monkeypatch):
    """The decoder runner hands the balancer every rank's tokens of the forward's MoE launch: a
    forward that counts gives the runtime its busiest rank's tokens times top-k, the rows that size
    its launch bucket; a forward that counts nothing, or comes without the tokens, gives none."""
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    balancer, _ = _replica_layer()
    launched = []
    balancer.runtime = SimpleNamespace(
        observe_step=lambda requests: None,
        observe_launch=launched.append,
        wants_request_progress=False,
        failure=None,
    )
    _observe(balancer, 2)
    balancer.observe_step_contexts([0, 0, 0, 0], tokens=[60, 4, 0, 4])
    _observe(balancer, 2)
    balancer.observe_step_contexts([0, 3, 0, 0], tokens=[60, 64, 0, 4])  # a peer's prefill
    _observe(balancer, 2)
    balancer.observe_step_contexts([0, 0, 0, 0])  # attention TP without ladder: none
    assert launched == [60 * TOP_K]

    balancer._full_launch_tokens = 128
    _observe(balancer, 2)
    balancer.observe_step_contexts(None, execution_tokens=128)
    _observe(balancer, 2, context=1)
    balancer.observe_step_contexts(None, execution_tokens=256)  # skipped prefill
    assert launched == [60 * TOP_K, 128 * TOP_K]
    _observe(balancer, 2)
    balancer.observe_step_contexts(None, execution_tokens=129)  # replay, no layer hooks
    assert launched == [60 * TOP_K, 128 * TOP_K, math.inf]


def _preparer(promoted: int):
    """The decoder input preparer of an aggregated server under attention TP (beam 1, CP 1), whose
    step runs ``promoted`` final one-token contexts as decode-graph rows."""
    from tensorrt_llm._torch.pyexecutor.engine.runners.decoder.inputs import DecoderInputPreparer

    preparer = object.__new__(DecoderInputPreparer)
    preparer._config = SimpleNamespace(enable_attention_dp=False)
    preparer.mapping = SimpleNamespace(has_cp_helix=lambda: False)
    preparer.dist = None
    preparer.gathers_step_contexts = True
    preparer.step_contexts = None
    preparer.promoted_contexts = promoted
    return preparer


@pytest.mark.parametrize("graph", ["hit", "miss"])
def test_a_final_context_promoted_into_a_decode_graph_counts_and_times_nothing(graph):
    """One final one-token context and one generation request on an aggregated server: a decode
    graph hit runs the context as a decode row (the forward's batch has no context request), a
    miss runs it eagerly. Either way the step counts no row and gives no timing sample (the device
    flag stays 0, so a graph replay counts nothing either); a generation-only step counts again."""
    balancer, layer = _replica_layer()
    seen = []
    balancer.runtime = SimpleNamespace(
        observe_step=seen.append, wants_request_progress=False, failure=None
    )
    hit = graph == "hit"
    preparer = _preparer(promoted=int(hit))
    balancer.observe_scheduled_batch(1, False, False, lambda start, stop: (0, 0, 0), (1, 2))
    preparer._exchange_token_counts(None, 0 if hit else 1)  # the forward's own context requests
    assert preparer.step_contexts == [1]
    balancer.observe_step_contexts(preparer.step_contexts)
    assert not balancer.recording and balancer.counted_rows is None
    assert balancer.recording_flag("cpu").item() == 0
    ids = torch.tensor([[7, 6], [0, 1]], dtype=torch.int32)  # the context row, the generation row
    layer.update_statistic_with_local_ids(ids, True, True)
    layer.route(ids)
    assert torch.equal(layer.statistics.rows, _counts(0, 0, 0, 0, 0, 0, 0, 0))
    assert seen == [None, None]
    # The positive control: a generation-only step counts its rows and times its batch.
    _observe(balancer, 2)
    preparer.promoted_contexts = 0
    preparer._exchange_token_counts(None, 0)
    balancer.observe_step_contexts(preparer.step_contexts)
    assert balancer.recording and balancer.recording_flag("cpu").item() == 1
    _slots_of_expert_0(layer)
    assert torch.equal(layer.statistics.rows, _counts(8, 8, 0, 0, 0, 0, 0, 0))
    assert seen[-1] == 2


def test_a_generation_server_counts_nothing_of_a_batch_whose_contexts_ride_a_decode_graph():
    """A generation server counts the generation rows of a batch with context requests; a decode
    graph replays every row it captured, so when the batch's contexts run as rows of a decode graph
    (``promoted``) this rank records nothing of it. An eager mixed batch and the next decode step
    count as before."""
    balancer, layer = _replica_layer("generation")
    balancer.observe_scheduled_batch(1, False, False, lambda start, stop: (0, 0, 0), (1, 2))
    balancer.observe_step_contexts(None, promoted=1)
    assert not balancer.recording and balancer.counted_rows is None
    assert balancer.recording_flag("cpu").item() == 0
    balancer.observe_scheduled_batch(1, False, False, lambda start, stop: (0, 0, 0), (1, 2))
    balancer.observe_step_contexts(None, promoted=0)
    assert balancer.recording and balancer.counted_rows == (1, 2)
    _observe(balancer, 2)
    balancer.observe_step_contexts(None, promoted=0)
    assert balancer.recording and balancer.counted_rows is None


def _request(beam: int = 1, drafts: int = 0):
    return SimpleNamespace(py_beam_width=beam, py_draft_tokens=[0] * drafts if drafts else None)


@pytest.mark.parametrize(
    "context_tokens, generation, rows",
    [
        (1, [_request(beam=2)], (1, 3)),  # the second beam's row counts too
        (8, [_request(beam=4), _request(beam=4)], (8, 16)),
        (3, [_request(drafts=3), _request()], (3, 8)),  # a token and its drafts per request
    ],
)
def test_the_executor_names_every_generation_row_of_a_batch_with_context_requests(
    context_tokens, generation, rows
):
    """The executor gives a generation server's balancer the rows the decoder lays out for the
    generation requests of a batch with context requests: one per beam, or a token and its drafts;
    the batch then counts exactly those rows."""
    from tensorrt_llm._torch.pyexecutor import py_executor

    balancer = _balancer(server_role="generation")
    batch = SimpleNamespace(context_requests=[_request()], generation_requests=generation)
    py_executor._observe_scheduled_batch(balancer, batch, context_tokens, False)
    assert balancer.recording and balancer.counted_rows == rows


def test_the_executor_sums_no_generation_row_a_balancer_does_not_count(monkeypatch):
    """Only a balancer that counts the generation rows of a batch with context requests (adaptive
    EPLB on a generation server) has them summed, and only for such a batch: a static or online
    balancer, an aggregated server and a generation-only batch cost no per-request pass."""
    from tensorrt_llm._torch.pyexecutor import py_executor

    def unexpected(request):
        raise AssertionError("the generation rows were summed")

    monkeypatch.setattr(py_executor, "get_draft_token_length", unexpected)
    mixed = SimpleNamespace(context_requests=[_request()], generation_requests=[_request()] * 4)
    decode = SimpleNamespace(context_requests=[], generation_requests=[_request()] * 4)
    static = SimpleNamespace(observe_scheduled_batch=Mock())
    py_executor._observe_scheduled_batch(static, mixed, 5, False)
    assert static.observe_scheduled_batch.call_args.kwargs["generation_rows"] is None
    aggregated, generation = _balancer(), _balancer(server_role="generation")
    assert not aggregated.counts_generation_rows and generation.counts_generation_rows
    for balancer, batch in ((aggregated, mixed), (generation, decode)):
        py_executor._observe_scheduled_batch(balancer, batch, 5, False)
        assert balancer._step[3] is None


def test_the_balancers_of_main_cost_the_executor_no_per_request_pass(monkeypatch):
    """Static and online EPLB (``MoeLoadBalancer``, also DeepSeek-R1's Modeling V2 online EPLB)
    and per-layer dynamic EPLB inherit the empty ``observe_scheduled_batch`` hook and count no
    generation rows, so the executor reads no request's draft length before it calls the hook, on
    a mixed or a generation-only batch. Adaptive EPLB on a generation server
    reads one per generation request of a mixed batch."""
    from tensorrt_llm._torch.moe.fused_moe.per_layer_dynamic_eplb import (
        PerLayerDynamicMoeLoadBalancer,
    )
    from tensorrt_llm._torch.pyexecutor import py_executor

    reads = []
    monkeypatch.setattr(
        py_executor, "get_draft_token_length", lambda request: reads.append(request) or 0
    )
    generation = [_request() for _ in range(32)]
    batches = (
        SimpleNamespace(context_requests=[_request()], generation_requests=generation),
        SimpleNamespace(context_requests=[], generation_requests=generation),
    )
    for cls in (base.MoeLoadBalancer, PerLayerDynamicMoeLoadBalancer):
        assert not getattr(cls, "counts_generation_rows", False)
        assert cls.observe_scheduled_batch is base.BaseMoeLoadBalancer.observe_scheduled_batch
        balancer = object.__new__(cls)  # the hook reads no state: no shared memory or MPI needed
        for batch in batches:
            py_executor._observe_scheduled_batch(balancer, batch, 5, False)
    assert reads == []

    off = _balancer(server_role="generation", balance="off")
    off.prepare_runtime(torch.nn.Module())
    py_executor._observe_scheduled_batch(off, batches[0], 5, False)
    assert reads == [] and not off.recording

    adaptive = _balancer(server_role="generation")
    py_executor._observe_scheduled_batch(adaptive, batches[0], 5, False)
    assert sorted(map(id, reads)) == sorted(map(id, generation))
    assert adaptive._step[3] == (5, 5 + len(generation))


@pytest.mark.parametrize("server_role", [None, "generation"])
def test_every_step_routes_by_the_installed_table_so_a_captured_graph_reads_it(server_role):
    """The routes do not depend on the step's kind: every hook, for every kind of step, reads the
    layer's row of the installed route tables, so a CUDA graph captured on any step (decode or
    breakable prefill, warmup or not) reads the table every later install writes."""
    balancer, layer = _replica_layer(server_role)
    live = balancer.route_tables("cpu")[0]
    assert layer._table_row.data_ptr() == live.data_ptr()
    assert all(
        t.untyped_storage().data_ptr() == live.untyped_storage().data_ptr() for t in layer._tables
    )
    steps = [
        (2, True, True, None, None),  # decode warmup (a decode graph's capture)
        (0, False, True, None, None),  # prefill warmup (a breakable prefill graph's capture)
        (0, False, False, None, None),  # prefill
        (2, False, False, (3, 5), None),  # mixed
        (2, True, False, None, [0, 1, 0, 0]),  # decode here, context on a peer
        (2, True, False, None, None),  # decode
    ]
    for generation, generation_only, warmup, rows, contexts in steps:
        balancer.observe_scheduled_batch(
            generation, generation_only, warmup, lambda start, stop: (0, 0, 0), rows
        )
        balancer.observe_step_contexts(contexts)
        route = layer.router_route(True)  # None: a generation server's mixed step, the route op
        assert route is None or route[0] is layer._table_row
        assert _slots_of_expert_0(layer) == {0, 2}


def test_a_generation_server_balances_every_step_as_before():
    """A disaggregated generation server routes a step with context requests by the installed
    table, counts its generation rows and ignores the ranks' context requests."""
    balancer, layer = _replica_layer("generation")
    assert not balancer.generation_steps_only
    ids = torch.cat([torch.tensor([[7, 6]] * 3, dtype=torch.int32), EXPERT_0])
    balancer.observe_scheduled_batch(8, False, False, lambda start, stop: (0, 0, 0), (3, 11))
    balancer.observe_step_contexts([1, 1, 1, 1])
    assert balancer.recording and balancer.counted_rows == (3, 11)
    layer.update_statistic_with_local_ids(ids, True, True)
    assert set(layer.route(ids)[3:, 0].tolist()) == {0, 2}
    assert torch.equal(layer.statistics.rows, _counts(8, 8, 0, 0, 0, 0, 0, 0))


@pytest.mark.parametrize(
    "role,generation_steps_only",
    [(None, True), ("generation", False), ("GEN0", False), ("context", None)],
)
def test_the_factory_takes_the_server_role_the_launcher_exports(
    monkeypatch, role, generation_steps_only
):
    """``TRTLLM_DISAGG_ROLE`` sets the role: a context server is refused with the reason, an
    aggregated server counts only the steps without context tokens, a generation server every
    step."""
    if role is None:
        monkeypatch.delenv("TRTLLM_DISAGG_ROLE", raising=False)
    else:
        monkeypatch.setenv("TRTLLM_DISAGG_ROLE", role)
    mapping = SimpleNamespace(moe_ep_rank=0, moe_ep_size=EP_SIZE, moe_cluster_size=1)
    model_config = SimpleNamespace(
        mapping=mapping,
        pretrained_config=SimpleNamespace(architectures=["DeepseekV3ForCausalLM"]),
        moe_load_balancer=MoeAdaptiveLoadBalancerConfig(num_slots=NUM_SLOTS),
    )
    if generation_steps_only is None:
        with pytest.raises(ValueError, match="applies to generation servers only"):
            base.maybe_create_moe_load_balancer(model_config, mapping)
        return
    balancer = base.maybe_create_moe_load_balancer(model_config, mapping)
    assert isinstance(balancer, AdaptiveMoeLoadBalancer)
    assert balancer.generation_steps_only is generation_steps_only


def test_a_layer_built_outside_the_balancer_registers_nothing():
    """``unbalanced_layer`` hides the balancer while a layer outside it is built, drops that layer's
    repeat count and restores the balancer, also on error. A layer that does not fit is refused."""
    balancer = _balancer()
    with balancer:
        balancer.set_repeated_for_next_layer(3)
        with balancer.unbalanced_layer():
            assert base.get_moe_load_balancer() is None
        assert base.get_moe_load_balancer() is balancer
        layer = balancer.add_layer(NUM_EXPERTS, TOP_K, NUM_SLOTS // EP_SIZE)
        assert layer.repeated_count == 1
        assert balancer.layers == [layer]
        with pytest.raises(KeyError), balancer.unbalanced_layer():
            raise KeyError("construction failed")
        assert base.get_moe_load_balancer() is balancer
    with pytest.raises(RuntimeError, match="only the current"):
        with balancer.unbalanced_layer():
            pass
    with pytest.raises(ValueError, match="multiple of `ep_size`"):
        balancer.add_layer(6, TOP_K, NUM_SLOTS // EP_SIZE)
    with pytest.raises(ValueError, match="local slots"):
        balancer.add_layer(NUM_EXPERTS, TOP_K, 2)


@pytest.mark.parametrize(
    "arch,ep_size,cluster_size,error",
    [
        ("LlamaForCausalLM", 4, 1, "does not support model architecture"),
        ("DeepseekV3ForCausalLM", 1, 1, "requires expert parallelism"),
        ("DeepseekV3ForCausalLM", 4, 2, "is incompatible with smart routing"),
    ],
)
def test_factory_refuses_what_adaptive_eplb_cannot_balance(arch, ep_size, cluster_size, error):
    mapping = SimpleNamespace(moe_ep_rank=0, moe_ep_size=ep_size, moe_cluster_size=cluster_size)
    model_config = SimpleNamespace(
        mapping=mapping,
        pretrained_config=SimpleNamespace(architectures=[arch]),
        moe_load_balancer=MoeAdaptiveLoadBalancerConfig(num_slots=NUM_SLOTS),
    )
    with pytest.raises(ValueError, match=f"adaptive EPLB {error}"):
        base.maybe_create_moe_load_balancer(model_config, mapping)


def test_layer_route_stages_into_the_backend_and_records_the_statistics():
    balancer = _balancer()
    layer = balancer.add_layer(NUM_EXPERTS, TOP_K, NUM_SLOTS // EP_SIZE)
    bucket = SimpleNamespace(
        topk_idx=torch.full((4, TOP_K), 9, dtype=torch.int64),
        topk_weights=torch.full((4, TOP_K + 1), 9.0),
        bucket=4,
        live_row_word=None,
    )
    asked = []

    def staging(num_tokens: int, top_k: int, device: torch.device):
        asked.append((num_tokens, top_k))
        return bucket if num_tokens < 4 else None

    layer.prepare_device_state(torch.int64, "cpu", staging)
    _observe(balancer, 2)
    experts = torch.tensor([[7, 0], [0, 5]], dtype=torch.int32)
    weights = torch.tensor([[0.5, 0.25], [1.0, 2.0]])
    layer.update_statistic_with_local_ids(experts, True, True, allreduce=object())
    slots = layer.route(experts, token_final_scales=weights)
    # The slots fill the bucket's first rows and -1 / 0 the other rows, the columns after top_k
    # stay untouched, and the same launch adds the ids to the statistics.
    assert slots.data_ptr() == bucket.topk_idx.data_ptr()
    assert slots.tolist() == [[13, 0], [0, 9]]
    assert bucket.topk_idx[2:].tolist() == [[-1, -1], [-1, -1]]
    assert torch.equal(bucket.topk_weights[:2, :TOP_K], weights)
    assert (bucket.topk_weights[2:, :TOP_K] == 0).all()
    assert (bucket.topk_weights[:, TOP_K] == 9).all()
    first = _counts(2, 0, 0, 0, 0, 1, 0, 1)
    assert torch.equal(layer.statistics.rows, first) and layer.statistics.forwards.item() == 1
    assert asked == [(2, TOP_K)]
    # When the backend declines (a forward it does not stage), the route returns its own tensor;
    # without the weights the backend is not asked.
    four = torch.tensor([[1, 2]] * 4, dtype=torch.int32)
    own = layer.route(four, token_final_scales=torch.ones(4, TOP_K))
    assert own.data_ptr() != bucket.topk_idx.data_ptr() and own.tolist() == [[1, 4]] * 4
    called = []
    plain = layer.route(experts, offset_by_ep_rank=True, overlap_fn=lambda: called.append(1))
    assert called == [1] and plain.dtype == torch.int64 and plain.tolist() == [[13, 0], [0, 9]]
    assert asked == [(2, TOP_K), (4, TOP_K)]
    # The statistics of ids other than the routed ones are added before the route.
    layer.update_local_statistic(four, True, True)
    layer.route(experts)
    second = first + _counts(0, 4, 4, 0, 0, 0, 0, 0)
    assert torch.equal(layer.statistics.rows, second)
    # Under the staging's live-row word (1 real of 2 requests) the padding row is staged as -1 / 0
    # and not counted, as the kernel drops it; a record outside a route counts every row.
    bucket.live_row_word = torch.tensor([(2 << 16) | 1], dtype=torch.int32)
    layer.update_statistic_with_local_ids(experts, False, True)
    assert layer.route(experts, token_final_scales=weights).tolist() == [[13, 0], [-1, -1]]
    padded = torch.tensor([[0.5, 0.25]] + [[0.0] * 2] * 3)
    assert torch.equal(bucket.topk_weights[:, :TOP_K], padded)
    layer.update_local_statistic(experts, False, True)
    layer.route(four)
    assert torch.equal(layer.statistics.rows, second + _counts(1, 0, 0, 0, 0, 0, 0, 1) + first)
    assert layer.statistics.forwards.item() == 2
    # Installed tables route the forwards enqueued after them: a replica of expert 1 on slot 6
    # takes all of its rows; an id outside the experts goes to slot num_slots.
    layout, shares = layer.home_layout(), [1.0] * NUM_SLOTS
    layout[6], shares[1] = 1, 0.0
    tables = build_route_tables(layout, shares, NUM_EXPERTS, NUM_SLOTS).packed()
    balancer.route_tables("cpu")[layer.layer_idx].copy_(torch.tensor(tables, dtype=torch.int32))
    ids = torch.tensor([[1, 1], [9, -1]], dtype=torch.int32)
    assert layer.route(ids).tolist() == [[6, 6], [NUM_SLOTS, NUM_SLOTS]]


def test_balance_off_runs_every_layer_as_without_a_balancer(monkeypatch):
    """``balance`` off: the MoE modules drop their handles and the backends serve their home slots;
    no weight moves, no route op, statistics or runtime runs."""
    balancer = _balancer(ep_rank=0, balance="off")
    layer = balancer.add_layer(NUM_EXPERTS, TOP_K, NUM_SLOTS // EP_SIZE)
    served = []
    backend = torch.nn.Module()
    backend.layer_load_balancer, backend.serve_home_slots = layer, lambda: served.append(1)
    model = torch.nn.Module()
    model.backend, model.layer_load_balancer = backend, layer

    def unused(*args, **kwargs):
        raise AssertionError("balance off touched the balancing path")

    monkeypatch.setattr(module, "find_backends", lambda model, layers: {layer.layer_idx: backend})
    for name in ("prepare_layers", "PeerSlotTransport", "migrate_model_weights", "time_layer_copy"):
        monkeypatch.setattr(module, name, unused)
    balancer.prepare_runtime(model, [8, 16])
    assert served == [1] and model.layer_load_balancer is None is backend.layer_load_balancer
    assert balancer.runtime is None and balancer.off_reason == "balance is off"
    _observe(balancer, 4)
    assert not balancer.recording and balancer.iteration_stats() is None


FIELDS = dict(zip(TimeModel.__dataclass_fields__, (1.0, 2.0, 3.0, 4.0, 0.9, 8)))


def _prepare(monkeypatch, tokens=(8, 16), domain=(None, 1), others=(), *, capture=False, **fake):
    monkeypatch.delenv("TRTLLM_CACHE_DIR", raising=False)
    monkeypatch.setattr(calibrate, "platform_versions", lambda: dict(driver="580"))  # no NVML here
    if "cached" in fake:
        monkeypatch.setattr(calibrate, "read_cache", lambda path: fake["cached"])
    config = dict(time_model=fake.get("mode", "auto"), **fake.get("config", {}))
    balancer = _balancer(ep_rank=fake.get("rank", 0), **config)
    balancer.mapping = SimpleNamespace(gpus_per_node=4)
    layers = fake.get("layers", 1)
    layer = balancer.add_layer(NUM_EXPERTS, TOP_K, NUM_SLOTS // EP_SIZE) if layers else None
    seen = {}

    def time_model(expert_bytes, rates, tile_rows):
        seen["priced"] = (expert_bytes, rates)
        tiles = {
            k: FIELDS[k] * tile_rows / 8 for k in ("per_extra_tile_us", "hot_slot_extra_tile_us")
        }
        return dict(FIELDS, per_active_slot_us=4e12 / rates[0], tile_rows=tile_rows, **tiles)

    weights = {"w": torch.arange(8.0)}
    backend = SimpleNamespace(
        decode_time_model=time_model,
        decode_calibration_identity=lambda t: dict(
            top_k=2,
            tactics={str(n): tactic(n) for n in t if n <= fake.get("top", 8192)},
            tile_rows={str(n): fake.get("tiles", {}).get(n, 8) for n in t},
            **fake.get("launches", {}),
        ),
        slot_id_dtype=torch.int32,
        slot_weight_planes=lambda: [("w", 16)],
        get_parameter=weights.__getitem__,
        record_decode_launches=lambda on: seen.setdefault("noted", []).append(on),
    )

    def tactic(tokens):
        if fake.get("error"):
            raise fake["error"]
        if tokens > fake.get("top", 8192):
            raise RuntimeError(f"{tokens} tokens exceed the largest launch")
        return "a"

    def prepare_layers(backends, layers, device):
        # CPU tensors here: the route op runs as its Python version.
        for handle in layers:
            handle.prepare_device_state(backends[handle.layer_idx].slot_id_dtype, "cpu")

    transport = SimpleNamespace(allgather=fake.get("allgather", lambda vote: [vote, *others]))
    monkeypatch.setattr(
        module, "find_backends", lambda model, handles: {h.layer_idx: backend for h in handles}
    )
    monkeypatch.setattr(module, "prepare_layers", prepare_layers)
    monkeypatch.setattr(module, "PeerSlotTransport", lambda mapping: transport)
    monkeypatch.setattr(module, "nvlink_domain_error", lambda comm: domain)
    monkeypatch.setattr(module, "peer_copy_gap", lambda mapping: fake.get("gap"))
    monkeypatch.setattr(module, "_plan_layer", lambda i, b: SimpleNamespace(expert_bytes=1000 + i))
    device = f"NVIDIA {fake.get('device', 'GB300')}"
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda: device)
    monkeypatch.setattr(module, "get_sm_version", lambda: 103)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    gpu = SimpleNamespace(multi_processor_count=152)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda index=None: gpu)
    monkeypatch.setattr(
        module, "migrate_model_weights", lambda *a: seen.update(moved=a) or "stream"
    )
    monkeypatch.setattr(module, "time_layer_copy", lambda *args: 2.0)
    monkeypatch.setattr(balancer, "start_runtime", lambda *args: seen.update(start=args))
    warnings = []
    monkeypatch.setattr(module.logger, "warning", warnings.append)
    balancer.prepare_runtime("model", list(tokens))
    if capture:
        balancer.before_capture()
    return balancer, layer, seen, warnings


def test_prepare_runtime_moves_the_weights_and_leaves_an_uncached_calibration_to_the_warmup(
    monkeypatch,
):
    balancer, _, seen, warnings = _prepare(monkeypatch)
    assert "start" not in seen and not warnings and "CUDA graph warmup" in balancer.off_reason
    assert (balancer.transport, balancer.copy_stream) == (seen["moved"][1], "stream")
    _observe(balancer, 4, warmup=True)
    assert not balancer.recording and not warnings and balancer._pending is not None
    _observe(balancer, 4)
    assert not balancer.recording and "no CUDA graph warmup" in warnings[0]
    balancer.before_capture()
    assert "start" not in seen


@pytest.mark.parametrize("serve_first", [False, True])
def test_the_launches_note_their_tactics_only_while_a_calibration_waits_for_them(
    monkeypatch, serve_first
):
    balancer, _, seen, _ = _prepare(monkeypatch)
    assert seen["noted"] == [True]
    if serve_first:
        _observe(balancer, 4)
    else:
        balancer.before_capture()
    assert seen["noted"] == [True, False]
    balancer.before_capture()
    assert seen["noted"] == [True, False]


def test_a_cached_calibration_prices_every_decode_bucket_at_its_own_scale(monkeypatch):
    cached = _calibration(device="NVIDIA B200")
    balancer, _, seen, warnings = _prepare(monkeypatch, device="B200", cached=cached, capture=True)
    model = seen["start"][0]
    assert seen["priced"] == (1000, (4e12, 1e16)) and not warnings
    assert model.scales == ((16, 0.8, 0.0, 1.5, True, 8, True), (32, 1.1, 1.0, 0.0, False, 8, True))
    assert model.route_us == 0.0 and not model.time_shares and model.launch_rows == ()


def test_a_time_model_knows_the_launches_that_run_each_buckets_kernel(monkeypatch):
    launches = dict(launch_ladder=[8, 32, 4096], launch_buckets={"8": 8, "16": 32})
    cached = _calibration(**launches)
    balancer, _, seen, warnings = _prepare(
        monkeypatch, cached=cached, capture=True, launches=launches
    )
    assert balancer._full_launch_tokens == 4096
    model = seen["start"][0]
    assert not warnings and model.launch_rows == ((0.0, 16.0), (16.0, 64.0))
    assert [model.launch_bucket(rows) for rows in (10, 16, 18, 30, 64, 70)] == [0, 0, 1, 1, 1, None]


@pytest.mark.parametrize(
    "domain, others, gap, why",
    [
        (("no NVLink", 2), (), None, "no NVLink"),
        ((None, 1), (), "2 nodes outside one MNNVL domain", "MNNVL domain"),
        ((None, 1), [("rank 1 failed", 1, None)], None, "(EP rank 1)"),
    ],
)
def test_adaptive_eplb_stays_off_on_every_rank_when_a_check_fails(
    monkeypatch, domain, others, gap, why
):
    """No weights move, no runtime starts; the layers route by home layouts, recording nothing."""
    balancer, layer, seen, warnings = _prepare(monkeypatch, (8, 16), domain, others, gap=gap)
    assert "moved" not in seen and "start" not in seen and why in warnings[0]
    assert balancer.runtime is None and why in balancer.off_reason
    _observe(balancer, 4)
    assert not balancer.recording
    experts = torch.tensor([[1, 2], [7, 4]], dtype=torch.int32)
    layer.update_statistic_with_local_ids(experts, True, True)
    # Expert e is home on slot e // 2 * 4 + e % 2 of the 4 slots per rank.
    assert layer.route(experts).tolist() == [[1, 4], [13, 8]]
    assert layer.statistics.forwards.item() == 0
    assert balancer.shutdown() is True


def test_a_decode_bucket_beyond_the_largest_launch_needs_no_calibration(monkeypatch):
    """The backend's identity leaves out a bucket no single launch takes; the others start."""
    balancer, _, seen, warnings = _prepare(
        monkeypatch, tokens=(8, 16, 10240), cached=_calibration()
    )
    balancer.before_capture()
    assert balancer.off_reason is None and "start" in seen and not warnings


def test_without_a_time_model_adaptive_eplb_stays_off(monkeypatch):
    sent = []
    balancer, _, seen, warnings = _prepare(
        monkeypatch, mode="off", allgather=lambda vote: sent.append(vote) or [vote]
    )

    def assert_disabled():
        assert "time_model is off" in balancer.off_reason
        assert any(balancer.off_reason in warning for warning in warnings)
        assert len(sent) == 1
        assert balancer.runtime is None
        assert not {"moved", "start", "noted"}.intersection(seen)

    assert_disabled()
    balancer.before_capture()
    assert_disabled()


@pytest.mark.parametrize(
    "broken",
    [
        lambda doc: [doc],
        lambda doc: dict(
            doc, identity={k: v for k, v in doc["identity"].items() if k != "nvml_device_lookup"}
        ),
        lambda doc: dict(doc, identity=dict(doc["identity"], tactics=["a"])),
        lambda doc: dict(doc, measurement="a version"),
        lambda doc: dict(doc, buckets=[]),
        lambda doc: dict(doc, rates=dict(doc["rates"], hbm_bytes_per_s=0)),
        lambda doc: dict(doc, buckets=[dict(tokens=float("inf"), scale=0.8)]),
        lambda doc: dict(doc, buckets=[dict(tokens=8, scale=0.8, route_us=-1.0)]),
        lambda doc: dict(doc, identity=dict(doc["identity"], ep_size=8)),  # another run's
        lambda doc: dict(doc, buckets=doc["buckets"][:1]),
        lambda doc: dict(doc, identity=dict(doc["identity"], tactics={"8": "a", "16": "b"})),
    ],
)
def test_a_calibration_of_another_layout_or_run_gives_no_time_model(broken):
    text = json.dumps(broken(json.loads(_calibration())))
    run = json.loads(_calibration())["identity"]
    model, why = module.load_time_model(None, "cached", 1000, run, [8, 16], text)
    assert model is None and "cached" in why


def test_every_rank_votes_whatever_one_rank_raises(monkeypatch):
    """Rank 1 of two ranks raises an error of any type: both vote, none waits."""
    assert multiprocessing.get_context("spawn") is not None
    monkeypatch.setattr(torch.ops.trtllm, "adaptive_eplb_route_into", reference.route_into, False)
    monkeypatch.setattr(torch.ops.trtllm, "adaptive_eplb_record", reference.record, False)
    error = ArithmeticError("an error of any type")
    for phase in ("identity", "cache", "probe"):
        timer = _timer(touch=pytest.fail)
        balancers, records = [], []
        for rank in range(2):
            err = error if rank == 1 else None
            b, _, seen, _ = _warmup(
                monkeypatch,
                timer=timer,
                capture=False,
                rank=rank,
                others=[(None, 1, None)],
                cached=_calibration() if phase == "cache" else None,
                error=err if phase == "identity" else None,
            )
            if err and phase != "identity":
                b._pending[0].decode_time_model = Mock(side_effect=err)
            balancers.append(b)
            records.append(seen)

        def run(rank, gather, balancers=balancers):
            balancers[rank].transport = SimpleNamespace(allgather=gather)
            balancers[rank].before_capture()
            return balancers[rank].off_reason

        reasons, _ = _two_ranks(run)
        assert all("start" not in s for s in records)
        assert len(timer.made) == 2 * int(phase == "probe")
        assert reasons[0] == reasons[1] and reasons[0].endswith(f"{error} (EP rank 1)")


def test_a_model_without_a_balanced_layer_is_refused(monkeypatch):
    with pytest.raises(ValueError, match=r"cannot start: .*NVFP4 experts .*MXFP8 and MXFP4"):
        _prepare(monkeypatch, layers=0)


def test_ranks_balancing_different_numbers_of_layers_keep_adaptive_eplb_off(monkeypatch):
    balancer, *_ = _prepare(monkeypatch, others=[(None, 2, None)])
    assert balancer.off_reason == "the EP ranks balance different MoE layers"


@pytest.mark.parametrize(
    "views, why",
    [
        ([(True, "a", None), (True, "a", None)], None),
        ([(True, "a", ("c", 1)), (True, "b", ("c", 1))], None),
        ([(True, "a", ("c", 1)), (True, "b", ("c", 2))], "NVLink fabric"),
        ([(True, "a", None), (True, "b", None)], "NVLink fabric"),
        ([(True, "a", None), (False, "a", None)], "all links up"),
    ],
)
def test_the_ep_group_must_be_one_nvlink_domain(views, why):
    got, hosts = module.nvlink_domain_error(SimpleNamespace(allgather=lambda own: views))
    assert hosts == len({host for _, host, _ in views})
    assert got is None if why is None else why in got


@pytest.mark.parametrize("uuid", ["aaaa", "GPU-aaaa"])
def test_the_nvml_fabric_query_fills_this_gpus_view(monkeypatch, uuid):
    sent, done = [], module.pynvml.NVML_GPU_FABRIC_STATE_COMPLETED

    def fabric_info(handle, info):  # the real pynvml structure, filled as NVML fills it
        assert handle == "GPU-aaaa"
        info._obj.clusterUuid[:2], info._obj.cliqueId, info._obj.state = (7, 9), 5, done

    monkeypatch.setattr(module.pynvml, "nvmlInit", lambda: None)
    monkeypatch.setattr(module.pynvml, "nvmlShutdown", lambda: None)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda i: SimpleNamespace(uuid=uuid))
    monkeypatch.setattr(module.pynvml, "nvmlDeviceGetHandleByUUID", lambda uuid: uuid)
    monkeypatch.setattr(module.pynvml, "nvmlDeviceGetGpuFabricInfoV", fabric_info)
    monkeypatch.setattr(module.MnnvlMemory, "supports_mnnvl", staticmethod(lambda: True))
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    module.nvlink_domain_error(SimpleNamespace(allgather=lambda own: sent.append(own) or [own]))
    assert sent[0][0] is True and sent[0][2] == ("0709" + "00" * 14, 5)


@pytest.mark.parametrize("read", [0.0, 2.0, 4.0])
def test_a_read_cost_is_fitted_where_the_held_out_designs_confirm_it(read):
    rng = np.random.default_rng(0)  # 96 designs of 8 GPUs: slots with rows, other terms, zeros
    terms = np.dstack([rng.integers(1, 17, (96, 8)), rng.uniform(20, 140, (96, 8))]) @ np.eye(2, 4)
    y = 50.0 + 0.9 * (read * terms[..., 0] + terms[..., 1]).max(1) + rng.normal(0, 0.5, 96)
    theta, fitted, own = calibrate.read_cost(terms, np.r_[4.0, 1, 0, 0], y)
    assert theta == pytest.approx(read, abs=0.1) and (fitted < own or theta == 4.0)


def test_a_slot_read_is_priced_where_the_designs_resolve_no_row_cost():
    # DEP4, 100 slots per GPU, top-6, tile 256: a slot read costs 5 us, a row 0.01 us, noise 1 us.
    tile, unit = 256, np.r_[0.0, 256, 1, 128]  # the default: no prior read cost
    for t in range(1, 17):
        g = SimpleNamespace(ep=4, M=100, T=t, K=6, tile=tile)
        xs = calibrate.make_designs(g, 128, np.random.default_rng([4, t]))
        noise = np.random.default_rng([9, t]).normal(0.0, 1.0, len(xs))
        y = 60.0 + (5.0 * (xs > 0).sum(2) + 0.01 * xs.sum(2)).max(1) + noise
        terms = calibrate.model_terms(xs, tile)
        theta = calibrate.read_cost(terms, unit, y)[0]
        p = (terms @ np.r_[theta, unit[1:]]).max(1)
        scale = calibrate.fit_bucket(p, y, np.random.default_rng([4, t, 1]), draws=20)[0]
        assert scale * theta == pytest.approx(5.0, abs=0.3), t


def test_a_bucket_is_refused_when_its_held_out_designs_disagree():
    measure = calibrate
    rng = np.random.default_rng(0)
    p = rng.uniform(40.0, 160.0, 128)
    y = 70.0 + 0.9 * p + rng.normal(0.0, 0.5, 128)
    scale, se, z = measure.fit_bucket(p, y, np.random.default_rng(1), draws=200)
    assert abs(scale - 0.9) < 3 * se and abs(z) <= 3.0
    y[3::4] += 0.2 * p[3::4]  # the held-out designs scale differently
    assert abs(measure.fit_bucket(p, y, np.random.default_rng(1), draws=200)[2]) > 3.0


def test_start_runtime_needs_torch_distributed(monkeypatch):
    balancer = _balancer(ep_rank=0)
    balancer.add_layer(NUM_EXPERTS, TOP_K, NUM_SLOTS // EP_SIZE)
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: False)
    with pytest.raises(RuntimeError, match="needs torch.distributed"):
        balancer.start_runtime(TimeModel(1.0, 1.0, 1.0, 1.0, 1.0, 8), 4)
    assert balancer.runtime is None


def test_forwards_count_on_the_device_without_iter_context():
    balancer = _balancer(ep_rank=0)
    layers = [balancer.add_layer(NUM_EXPERTS, TOP_K, NUM_SLOTS // EP_SIZE) for _ in range(2)]
    for layer in layers:
        layer.set_initial_weight_assignments(ASSIGNMENTS)
        layer.prepare_device_state(torch.int32, "cpu")
    balancer.finalize_model()
    experts = torch.tensor([[1, 2]], dtype=torch.int32)

    def forward():
        for layer in layers:
            layer.update_statistic_with_local_ids(experts, True, True)
            layer.route(experts)

    def forwards() -> list[int]:
        return [layer.statistics.forwards.item() for layer in layers]

    _observe(balancer, 4)
    with base.MoeLoadBalancerIterContext(balancer):
        forward()
    forward()  # the first replay after a graph capture runs without the context
    with base.MoeLoadBalancerIterContext(balancer):
        forward()
    assert forwards() == [3, 3]
    # Warmup, context and mixed batches are not recorded: the flag the op reads is cleared.
    for generation, context, warmup in ((4, 0, True), (0, 2, False), (4, 1, False)):
        _observe(balancer, generation, context, warmup)
        assert not balancer.recording
        forward()
    assert forwards() == [3, 3]
    _observe(balancer, 1)
    forward()
    assert forwards() == [4, 4]
    with pytest.raises(RuntimeError):
        balancer.end_iter()
    assert balancer.shutdown() is True


def test_a_moe_layer_runs_a_forward_through_the_load_balancer_hooks():
    from tensorrt_llm._torch.moe.fused_moe.impl_blocks import MoEEplbWeightLayoutMixin
    from tensorrt_llm._torch.moe.fused_moe.interface import MoE
    from tensorrt_llm._torch.moe.fused_moe.quantization import FusedMoEMethodBase

    balancer = _balancer(ep_rank=0)
    layer = balancer.add_layer(NUM_EXPERTS, TOP_K, NUM_SLOTS // EP_SIZE)
    # A MoE backend's load balancer hooks: the mixin's and the MoE layer's.
    hooks = {name: f for name, f in vars(MoE).items() if name.startswith("_load_balancer_")}
    state = dict(layer_load_balancer=layer, allreduce=None, _load_balancer_overlap_fn=None)
    module = type("Module", (MoEEplbWeightLayoutMixin,), {**hooks, **state})()
    assert isinstance(layer, base.MoeLayerLoadBalancer) and layer.get_load_expert_ids() == [0, 1]
    assert layer.home_layout() == [0, 1, -1, -1, 2, 3, -1, -1, 4, 5, -1, -1, 6, 7, -1, -1]
    assert not layer.is_dynamic_routing() and layer.records_statistics()
    assert layer.stages_routes and not layer.produces_replica_plan
    # Construction, then a backend's weight load, then its post-load.
    assert layer.get_repeat_count() == 1
    layer.set_initial_weight_assignments(ASSIGNMENTS)
    assert not FusedMoEMethodBase.need_load_shared_weights(module)
    module._add_raw_shared_weights_for_unmap([torch.zeros(4)])
    layer.set_initial_weight_assignments(ASSIGNMENTS)
    balancer.register_weight_slots_after_to_cuda()
    balancer.finalize_model()
    layer.prepare_device_state(torch.int32, "cpu")
    _observe(balancer, 1)
    # One forward of two chunks.
    experts = torch.tensor([[0, 5], [7, 7]], dtype=torch.int32)
    for first, last in ((True, False), (False, True)):
        module._load_balancer_start_wait_gpu_stage(first)
        module._load_balancer_done_wait_gpu_stage(first)
        module._load_balancer_update_statistic(experts, first, last)
        slots = module._load_balancer_route(experts, True)
        module._load_balancer_start_set_cpu_stage(last)
        module._load_balancer_done_set_cpu_stage(last)
    assert slots.tolist() == [[0, 9], [13, 13]]
    assert torch.equal(layer.statistics.rows, _counts(2, 0, 0, 0, 0, 2, 0, 4))
    assert layer.statistics.forwards.item() == 1


def _timer(read=6.0, held_out=1.0, touch=None, tiles=None, off=(8, 16)):
    """A ``calibrate.LiveTimer`` stand-in: the times of a model with read cost ``read`` at scale
    0.01 plus noise, every fourth design of the buckets ``off`` ``held_out`` times slower, a route
    cost of 2 us, a bucket's tile ``tiles[tokens]`` rows (8); it calls ``touch()`` while it times."""

    class Timer:
        made = []

        def __init__(self, backend, rank, num_experts, settings, gather):
            self.reps, self.rng, self.host_us = settings.reps, np.random.default_rng(0), 1.0
            Timer.made.append(self)

        def designs(self, tokens, top_k, xs):
            tile = (tiles or {}).get(tokens, 8)
            unit = np.r_[read, FIELDS["per_extra_tile_us"] * tile / 8, 3, 4 * tile / 8]
            truth = (calibrate.model_terms(xs, tile) @ unit).max(1)
            truth[3::4] *= held_out if tokens in off else 1.0
            (touch or (lambda: None))()
            return 5.0 + 0.01 * truth + self.rng.normal(0.0, 0.002, (self.reps, len(xs)))

        def fixed(self, tokens, top_k, xs):
            parts = np.zeros((self.reps, len(xs), 3)) + [0.0, 0.0, 2.0]
            return parts + self.rng.normal(0.0, 0.01, parts.shape)

    return Timer


SMALL = dict(designs=32, fixed_designs=4)  # fewer designs than calibrate.SETTINGS, for speed


def _warmup(monkeypatch, cache_dir=None, *, timer=None, capture=True, keep=None, **fake):
    config = {} if cache_dir is None else {"calibration_cache_dir": str(cache_dir)}
    monkeypatch.setattr(calibrate, "SETTINGS", dataclasses.replace(calibrate.SETTINGS, **SMALL))
    if keep is not None:
        monkeypatch.setattr(calibrate, "CACHE_MAX_ENTRIES", keep)
    monkeypatch.setattr(calibrate, "LiveTimer", timer or _timer())
    return _prepare(monkeypatch, config=config, capture=capture, **fake)


def _cache_files(folder) -> list:
    return sorted(p for p in folder.iterdir() if p.name != calibrate.CACHE_LOCK)


def test_a_miss_calibrates_in_the_warmup_and_caches_it_for_the_next_start(monkeypatch, tmp_path):
    timer = _timer()
    balancer, _, seen, warnings = _warmup(monkeypatch, tmp_path, timer=timer, capture=False)
    assert "start" not in seen and not timer.made and not _cache_files(tmp_path)
    balancer.before_capture()
    model, *_ = seen["start"]
    assert balancer.off_reason is None and len(timer.made) == 1 and not warnings
    assert [read for _, _, read, *_ in model.scales] == pytest.approx([6.0, 6.0], rel=0.05)
    assert [scale for _, scale, *_ in model.scales] == pytest.approx([0.01, 0.01], rel=0.05)
    assert model.route_us == pytest.approx(2.0, abs=0.05) and model.time_shares
    cached, times = sorted(_cache_files(tmp_path), key=lambda p: p.name.endswith(".times.json"))
    buckets = {str(b["tokens"]) for b in json.loads(cached.read_text())["buckets"]}
    assert set(json.loads(times.read_text())) == buckets
    balancer, _, seen, _ = _warmup(monkeypatch, tmp_path, timer=timer)
    assert seen["start"][0] == model and balancer.off_reason is None and len(timer.made) == 1
    balancer, _, seen, _ = _warmup(monkeypatch, tmp_path, timer=timer, tokens=(8,))
    assert (
        "start" in seen and len(timer.made) == 2 and len(list(tmp_path.glob("*[0-9a-f].json"))) == 2
    )


@pytest.mark.parametrize("stale", ["missing_bucket", "wrong_device", "malformed_tile_rows"])
def test_recalibration_repairs_the_cache_for_the_next_start(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, stale: str
) -> None:
    timer = _timer()
    _warmup(monkeypatch, tmp_path, timer=timer)
    (cached,) = tmp_path.glob("*[0-9a-f].json")
    doc = json.loads(cached.read_text())
    if stale == "missing_bucket":
        doc["buckets"].pop()
    elif stale == "wrong_device":
        doc["identity"]["device"] = "another GPU"
    else:
        doc["identity"]["tile_rows"] = list(doc["identity"]["tile_rows"])
    cached.write_text(json.dumps(doc))

    for _ in range(2):
        balancer, _, seen, _ = _warmup(monkeypatch, tmp_path, timer=timer)
        assert balancer.off_reason is None and "start" in seen
        assert len(timer.made) == 2  # Refit once, then reuse the repaired cache.


def test_a_new_calibration_evicts_the_oldest_beyond_the_cache_entries(monkeypatch, tmp_path):
    _warmup(monkeypatch, tmp_path, keep=1)
    (first,) = tmp_path.glob("*[0-9a-f].json")
    _warmup(monkeypatch, tmp_path, keep=1, tokens=(8,))  # another identity
    (second,) = tmp_path.glob("*[0-9a-f].json")
    left = [second, second.with_suffix(".times.json")]  # the first went with its times
    assert second != first and _cache_files(tmp_path) == left


def test_an_unreadable_driver_version_calibrates_without_the_cache(monkeypatch, tmp_path):
    timer = _timer()
    _warmup(monkeypatch, tmp_path, timer=timer)
    cached = _cache_files(tmp_path)

    def no_nvml():
        raise RuntimeError("NVML Shared Library Not Found")

    balancer, _, seen, warnings = _warmup(monkeypatch, tmp_path, timer=timer, capture=False)
    monkeypatch.setattr(calibrate, "platform_versions", no_nvml)
    balancer.before_capture()  # the cached calibration is not read: it may be another driver's
    assert "start" in seen and balancer.off_reason is None and len(timer.made) == 2
    assert _cache_files(tmp_path) == cached and len(warnings) == 1
    assert "in memory only: the GPU driver version is unreadable" in warnings[0]


def test_buckets_of_different_tiles_calibrate_and_price_each_at_its_own(monkeypatch, tmp_path):
    tiles = {8: 8, 16: 16}  # tokens per GPU: rows of the MMA tile of the bucket's tactic
    balancer, _, seen, _ = _warmup(monkeypatch, timer=_timer(tiles=tiles), tiles=tiles)
    model, *_ = seen["start"]
    assert [bucket[5] for bucket in model.scales] == [8, 16]
    assert [read for _, _, read, *_ in model.scales] == pytest.approx([6.0, 6.0], rel=0.05)
    small, large = model.at(16), model.at(32)  # rows per GPU: tokens times top_k
    assert (small.tile_rows, large.tile_rows) == (8, 16)
    assert large.per_extra_tile_us == pytest.approx(2 * small.per_extra_tile_us)


def test_a_bucket_failing_its_hold_out_check_has_no_model_and_the_others_serve(
    monkeypatch, tmp_path
):
    timer = _timer(held_out=1.5, off=(16,))
    balancer, _, seen, warnings = _warmup(monkeypatch, tmp_path, timer=timer)
    model, *_ = seen["start"]
    assert [trusted for *_, trusted in model.scales] == [True, False]
    assert (
        len(warnings) == 1
        and "adaptive EPLB bucket 16" in warnings[0]
        and "held False" in warnings[0]
    )
    (cached,) = tmp_path.glob("*[0-9a-f].json")
    assert [b["held"] for b in json.loads(cached.read_text())["buckets"]] == [True, False]
    assert not model.at(32).trusted and model.at(16).trusted


@pytest.mark.parametrize(
    "bad_bucket",
    [None, {"held": False}, {"scale": 0}, {"held": "false"}, {"tile_rows": -1}, {"tile_rows": 16}],
)
def test_no_trusted_bucket_keeps_adaptive_eplb_off(monkeypatch, tmp_path, bad_bucket):
    monkeypatch.setattr(calibrate, "fit_bucket", lambda p, y, rng: (0.01, 0.001, 9.0))  # z beyond 3
    cache = {"cached": _calibration(bad_bucket)} if bad_bucket else {}
    balancer, _, seen, warnings = _warmup(monkeypatch, tmp_path, **cache)
    assert "start" not in seen and "held-out designs" in balancer.off_reason and warnings
    assert [p.name.endswith(".times.json") for p in _cache_files(tmp_path)] == [True]  # no cache


def test_a_replay_written_alone_counts_against_the_cache_entries(monkeypatch, tmp_path):
    monkeypatch.setattr(calibrate, "fit_bucket", lambda p, y, rng: (0.01, 0.001, 9.0))  # z beyond 3
    _warmup(monkeypatch, tmp_path, keep=1)
    (first,) = _cache_files(tmp_path)
    _, _, seen, _ = _warmup(monkeypatch, tmp_path, keep=1, tokens=(8,))  # another identity
    (second,) = _cache_files(tmp_path)
    assert "start" not in seen and second != first and second.name.endswith(".times.json")


def test_an_unwritable_cache_keeps_the_calibration_in_memory(monkeypatch, tmp_path):
    (tmp_path / "taken").write_text("")  # a file where the cache directory would be
    balancer, _, seen, warnings = _warmup(monkeypatch, tmp_path / "taken")
    assert "start" in seen and "in memory only" in warnings[0]


@pytest.mark.parametrize("touched", ["route_tables", "statistics", "weights"])
def test_the_calibration_must_leave_the_weights_and_the_balancer_state_unchanged(
    monkeypatch, tmp_path, touched
):
    tensors = {}
    timer = _timer(touch=lambda: tensors[touched].add_(1))
    monkeypatch.setattr(calibrate, "DIGEST_WORDS", 2)  # the weights by their digest
    balancer, _, seen, _ = _warmup(monkeypatch, tmp_path, timer=timer, capture=False)
    tensors.update(
        route_tables=balancer.route_tables("cpu"), statistics=balancer._statistics["rows"]
    )
    tensors["weights"] = balancer._pending[0].get_parameter("w")
    with pytest.raises(RuntimeError, match="changed the weights or balancer state"):
        balancer.before_capture()
    # Neither the model nor its .times.json replay is published when the state check fails.
    assert "start" not in seen and not _cache_files(tmp_path)


def test_a_state_change_on_another_rank_raises_on_every_rank_after_the_vote(monkeypatch):
    def allgather(vote):  # EP rank 1 found its state changed; this rank's is not
        after = isinstance(vote, tuple) and len(vote) == 2 and type(vote[0]) is bool
        return [vote, (True, None) if after else vote]

    balancer, _, seen, _ = _warmup(monkeypatch, capture=False, allgather=allgather)
    with pytest.raises(RuntimeError, match=r"balancer state: \[1\]"):
        balancer.before_capture()
    assert "start" not in seen


@pytest.mark.parametrize("scale", [0.0, -0.5, float("nan"), float("inf")])
def test_a_bucket_of_a_degenerate_scale_has_no_model_and_the_others_serve(monkeypatch, scale):
    fits = iter([(0.01, 0.001, 0.0), (scale, 0.001, 0.0)])  # the buckets of 8 and 16 tokens
    monkeypatch.setattr(calibrate, "fit_bucket", lambda p, y, rng: next(fits))
    balancer, _, seen, _ = _warmup(monkeypatch)
    assert [trusted for *_, trusted in seen["start"][0].scales] == [True, False]


def test_a_cached_bucket_out_of_range_has_no_model_and_the_others_serve(monkeypatch):
    doc = json.loads(_calibration())
    doc["buckets"][0].update(scale=-1.0, route_us=float("inf"))
    balancer, _, seen, _ = _prepare(monkeypatch, cached=json.dumps(doc), capture=True)
    assert [trusted for *_, trusted in seen["start"][0].scales] == [False, True]


def test_the_calibration_settings_leave_every_fit_its_points():
    settings = calibrate.SETTINGS
    assert settings.designs >= 12 and settings.fixed_designs * settings.reps >= 2
    assert math.isfinite(settings.holdout_z) and settings.holdout_z > 0


def test_snapshot_squares_widened_chunks_in_place_without_touching_the_source(monkeypatch):
    monkeypatch.setattr(calibrate, "DIGEST_WORDS", 2)
    no_sq = lambda s: (_ for _ in ()).throw(AssertionError("allocated .square()"))  # noqa: E731
    monkeypatch.setattr(torch.Tensor, "square", no_sq)
    src = torch.arange(1, 11, dtype=torch.int32)
    orig = src.clone()
    (digest,) = calibrate.snapshot([src])
    assert torch.equal(src, orig)
    want = torch.stack([torch.stack((c.sum(), (c * c).sum())) for c in orig.long().split(2)])
    assert torch.equal(digest, want)


def test_startup_refuses_num_slots_above_one_round_smem_or_plain_router_grid(monkeypatch):
    from tensorrt_llm._torch.moe.fused_moe.mega_moe import mega_moe_cute_dsl as mm
    from tensorrt_llm._torch.moe.kernels.cutedsl_megamoe.api import ImplDesc, ProblemDesc
    from tensorrt_llm._torch.moe.kernels.cutedsl_megamoe.communication.nvlink_domain import (
        one_round_router as orr,
    )

    impl = mm.TrtllmCutedslMegaMoeNvfp4Impl
    monkeypatch.setattr(mm, "get_sm_version", lambda: 103)
    ep, experts = 16, 3072
    max_local = max(
        m for m in range(1, 1025) if impl._one_round_router_smem_bytes(ep, experts, m * ep) <= 49152
    )
    max_slots = max_local * ep
    prob = dict(
        world_size=ep,
        topk=6,
        max_tokens_per_rank=64,
        hidden_size=256,
        quant_kind="nvfp4",
        apply_topk_at_fc1=True,
    )
    idesc = ImplDesc(
        dict(token_padding_block=64, one_round_cta_count=2, adaptive_route_experts=experts)
    )
    router = orr._OneRoundRouter(ProblemDesc(dict(expert_count=max_slots, **prob)), idesc)
    assert router.router_smem_workspace.total_bytes == impl._one_round_router_smem_bytes(
        ep, experts, max_slots
    )
    with pytest.raises(ValueError, match="SMEM plan needs .* exceeding 49152 bytes"):
        orr._OneRoundRouter(ProblemDesc(dict(expert_count=max_slots + ep, **prob)), idesc)

    stub = SimpleNamespace(
        ep_size=ep,
        num_experts=experts,
        apply_topk_in_fc1=True,
        activation_type=None,
        _adaptive_router_buckets={256},
        _promised_launchable_sm_count=1024,
    )
    impl.validate_adaptive_num_slots(stub, max_slots)
    with pytest.raises(ValueError, match=f"one-round router upper bound of {max_slots}"):
        impl.validate_adaptive_num_slots(stub, max_slots + ep)
    stub.ep_size, stub.num_experts, stub._maxt_buckets = 32, 384, [256, 1024]
    impl.validate_adaptive_num_slots(stub, 1696)
    with pytest.raises(ValueError, match="plain router helper SMEM limit of 1696 slots"):
        impl.validate_adaptive_num_slots(stub, 1728)
    stub._promised_launchable_sm_count = 32  # 32 CTAs * 16 warps = 512 slots
    impl.validate_adaptive_num_slots(stub, 512)
    with pytest.raises(ValueError, match="plain router grid limit of 32 CTAs .* 512 slots"):
        impl.validate_adaptive_num_slots(stub, 544)
    monkeypatch.setattr(module, "PeerSlotTransport", lambda m: m)
    monkeypatch.setattr(module, "nvlink_domain_error", lambda c: (None, 1))
    monkeypatch.setattr(module, "prepare_layers", lambda *a: None)
    monkeypatch.setattr(module, "migrate_model_weights", Mock(side_effect=AssertionError))
    monkeypatch.setattr(module.torch.cuda, "current_device", lambda: 0)
    backend = SimpleNamespace(
        validate_adaptive_num_slots=lambda s: impl.validate_adaptive_num_slots(stub, s)
    )
    monkeypatch.setattr(module, "find_backends", lambda *a: {0: backend})

    def run(rank, gather):
        state = SimpleNamespace(
            mapping=SimpleNamespace(allgather=gather),
            ep_rank=rank,
            ep_size=32,
            num_slots=544,
            config=SimpleNamespace(balance="auto", time_model="auto"),
            layers=[SimpleNamespace(layer_idx=0, expert_count=384)],
            platform_gap=lambda b: None,
        )
        module.AdaptiveMoeLoadBalancer.prepare_runtime(state, None)

    results, _ = _two_ranks(run)
    assert all(r.startswith("ValueError:") and "plain router grid limit" in r for r in results)
    module.migrate_model_weights.assert_not_called()


def test_one_slow_pass_of_one_design_leaves_the_read_cost(monkeypatch):
    class Timer(_timer()):
        def designs(self, tokens, top_k, xs):
            y = super().designs(tokens, top_k, xs)
            y[0, 5] *= 15.0  # one stalled launch: one pass of one design 15 times slower
            return y

    balancer, _, seen, _ = _warmup(monkeypatch, timer=Timer)
    model, *_ = seen["start"]
    assert [read for _, _, read, *_ in model.scales] == pytest.approx([6.0, 6.0], rel=0.05)


def test_forced_routes_realize_a_design_with_distinct_slots_per_token():
    g = SimpleNamespace(ep=4, M=5, T=6, K=3, tile=4)
    for x in calibrate.make_designs(g, 20, np.random.default_rng(0)):
        per_rank = [calibrate.forced_routes(x, rank, g.K) for rank in range(g.ep)]
        assert all(r.flags.c_contiguous for r in per_rank)
        ids = np.stack(per_rank)
        assert ids.shape == (g.ep, g.T, g.K)
        assert (np.bincount(ids.ravel(), minlength=x.size).reshape(x.shape) == x).all()
        assert (np.diff(np.sort(ids, -1), axis=-1) > 0).all()


def test_single_pass_capture_is_refused_while_the_balancer_calibrates_between_the_passes(
    monkeypatch,
):
    from tensorrt_llm._torch.pyexecutor.engine.runners.decoder.graphs import DecoderCudaGraphs

    monkeypatch.delenv("TLLM_CUDA_GRAPH_GEMM_TUNING", raising=False)
    graphs = SimpleNamespace(
        cuda_graph_runner=SimpleNamespace(graphs={}),
        mapping=SimpleNamespace(has_pp=lambda: False, world_size=4),
        _lora=SimpleNamespace(cuda_graph_manager=None),
        _flashinfer_mxfp8_autotune_methods=lambda: [],
        supports_single_pass_capture=True,
        _moe_load_balancer=SimpleNamespace(calibrates_before_capture=True),
        _agreement=SimpleNamespace(is_distributed_forward=lambda: False),
    )
    assert "before_capture" in DecoderCudaGraphs._single_pass_blocker(graphs)
    for balancer in (SimpleNamespace(calibrates_before_capture=False), None):
        graphs._moe_load_balancer = balancer
        assert DecoderCudaGraphs._single_pass_blocker(graphs) is None
    balancer, *_ = _prepare(monkeypatch)
    graphs._moe_load_balancer = balancer
    assert "before_capture" in DecoderCudaGraphs._single_pass_blocker(graphs)
    balancer._pending = None
    assert DecoderCudaGraphs._single_pass_blocker(graphs) is None


@pytest.mark.parametrize("phase", ["designs", "fixed"])
@pytest.mark.parametrize("fault", ["local", "peer"])
def test_route_preparation_failure_precedes_timing(monkeypatch, phase, fault):
    backend = Mock(slot_id_dtype=torch.int32)
    peer_error = "route allocation failed" if fault == "peer" else None
    gather, kernels = Mock(side_effect=lambda why: [why, peer_error]), []
    time_steps = lambda steps, *, probes=(), agree=None, **kw: [  # noqa: E731
        (agree(None), kernels.append(s)) for s in probes
    ]
    backend.prepare_time_decode_steps.return_value = Mock(side_effect=time_steps)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    timer = calibrate.LiveTimer(backend, 0, 4, SimpleNamespace(reps=3, warmup=1, iters=1), gather)
    timer.device = torch.device("cpu")
    if fault == "local":
        monkeypatch.setattr(timer, "_ids", Mock(side_effect=MemoryError("route allocation failed")))
    with pytest.raises(RuntimeError, match="route allocation failed"):
        getattr(timer, phase)(1, 1, np.array([[[1, 0, 0], [1, 0, 0]]]))
    gather.assert_called_once()
    (vote,) = gather.call_args.args
    if fault == "local":
        assert vote.startswith("MemoryError: route allocation failed (EP rank 0")
        backend.prepare_time_decode_steps.return_value.assert_not_called()
    else:
        assert vote is None
    assert not kernels


def test_phase_preserves_order_and_slowest_rank(monkeypatch):
    backend, probed = Mock(max_sm_clock_mhz=Mock(return_value=1000)), []

    def time_steps(steps, *, warmup, iters, agree=None, probes=None):
        probed.append(None if probes is None else len(probes))
        for _ in probes or ():
            agree(None)
        return [s() for s in steps], 4

    backend.prepare_time_decode_steps.return_value = time_steps
    gather = lambda v: [None, None] if v is None else [v, ([t + 2 for t in v[0]], 7)]  # noqa: E731
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    settings = SimpleNamespace(reps=3, warmup=2, iters=10)
    timer = calibrate.LiveTimer(backend, 0, 4, settings, Mock(side_effect=gather))
    monkeypatch.setattr(timer, "_ids", lambda x, k: x)
    np.testing.assert_array_equal(timer.designs(8, 1, np.arange(4)), [[2, 3, 4, 5]] * 3)
    backend.prepare_time_decode_steps.assert_called_once_with(8, 1000)
    assert probed == [2, None, None] and timer.host_us == 7 and timer.gather.call_count == 2 + 3


def _two_ranks(run) -> tuple[list, list]:
    barrier, votes = Barrier(2, timeout=5), [[], []]

    def one(rank):
        def gather(value):
            mine = votes[rank]
            mine.append(value)
            barrier.wait()
            return [theirs[len(mine) - 1] for theirs in votes]

        try:
            return run(rank, gather)
        except Exception as error:  # noqa: BLE001
            return f"{type(error).__name__}: {error}"

    with ThreadPoolExecutor(2) as pool:
        return list(pool.map(one, range(2))), votes


@pytest.mark.parametrize(
    "phase, failure",
    [
        ("designs", "prepare"),
        ("designs", 1),
        ("designs", 2),
        ("fixed", 1),
        ("fixed", 2),
        ("fixed", 3),
    ],
)
def test_a_failed_launch_host_part_raises_on_every_rank_before_any_enters_the_exchange(
    monkeypatch, phase, failure
):
    exchange = Barrier(2, timeout=5)

    class Backend:
        slot_id_dtype = torch.int32
        max_sm_clock_mhz = staticmethod(lambda: 1000)
        route_staging = staticmethod(lambda *args: None)

        def __init__(self, rank):
            self.rank, self.hosts, self.kernels = rank, 0, 0

        def prepare_time_decode_steps(self, tokens, mhz):
            def launch(step, agree=None):
                error = None
                try:
                    step()
                    self.hosts += 1
                    if self.rank == 1 and self.hosts == failure:
                        raise MemoryError("quantize_input")
                except Exception as caught:  # noqa: BLE001
                    error = caught
                if agree is not None:
                    agree(error)
                if error is not None:
                    raise error
                exchange.wait()
                self.kernels += 1

            def time_steps(steps, *, warmup, iters, agree=None, probes=None):
                for step in probes or steps[:1]:
                    launch(step, agree)
                for step in steps:
                    launch(step)
                return [1.0 + self.rank] * len(steps), 2.0

            return time_steps

    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    settings = SimpleNamespace(reps=2, warmup=0, iters=1)
    backends = [Backend(0), Backend(1)]

    def run(rank, gather):
        timer = calibrate.LiveTimer(backends[rank], rank, 4, settings, gather)
        timer.device = torch.device("cpu")
        if rank == 1 and failure == "prepare":
            timer._ids = Mock(side_effect=MemoryError("route allocation failed"))
        return getattr(timer, phase)(1, 1, np.array([[[1, 0, 0], [1, 0, 0]]] * 2))

    results, votes = _two_ranks(run)
    assert not exchange.broken and [str(r).split(":")[0] for r in results] == ["AgreedFailure"] * 2
    assert results[0] == results[1] and "(EP rank 1, bucket 1)" in results[0]
    assert len(votes[0]) == len(votes[1]) == (1 if failure == "prepare" else failure)
    want_kernels = 0 if failure == "prepare" else failure - 1
    assert backends[0].kernels == backends[1].kernels == want_kernels


@pytest.mark.parametrize("phase", ["designs", "fixed"])
def test_pass_zero_probes_vote_and_timed_passes_run_without_votes_or_route_allocs(
    monkeypatch, phase
):
    from tensorrt_llm._torch.moe.fused_moe.adaptive_eplb.transport import AdaptiveEplbModule

    exchange = Barrier(2, timeout=5)
    event = SimpleNamespace(record=lambda: None, elapsed_time=lambda o: 1.0)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    out_ptrs: dict[int, set[int]] = {0: set(), 1: set()}

    def spy_route_into(experts, c, st, sl, sh, rank, out, *rest):
        out_ptrs[int(rank)].add(out.data_ptr())
        return reference.route_into(experts, c, st, sl, sh, rank, out, *rest)

    monkeypatch.setattr(torch.ops.trtllm, "adaptive_eplb_route_into", spy_route_into, False)
    no_new_empty = lambda *a, **kw: (_ for _ in ()).throw(AssertionError("new_empty"))  # noqa: E731
    monkeypatch.setattr(torch.Tensor, "new_empty", no_new_empty)
    fail_sync = False

    class Hook:
        def __init__(self, fn):
            self.fn = fn

        def __enter__(self):
            self.fn()

        def __exit__(self, *exc):
            pass

    class Backend:
        slot_id_dtype = torch.int32
        max_sm_clock_mhz = staticmethod(lambda: 1000)
        route_staging = staticmethod(lambda *a: None)

        def __init__(self, rank):
            self.rank, self.kernels = rank, 0

        def prepare_time_decode_steps(self, tokens, mhz):
            def sync():
                if fail_sync and self.rank == 1:
                    raise RuntimeError("probe sync failed")

            cuda_ = SimpleNamespace(
                current_device=lambda: 0,
                synchronize=sync,
                _sleep=lambda c: None,
                Event=lambda enable_timing: event,
            )
            torch_ = SimpleNamespace(
                device=lambda kind, idx: "cpu",
                Generator=lambda device: SimpleNamespace(manual_seed=lambda seed: None),
                randn=lambda shape, **kw: SimpleNamespace(shape=shape),
                full=lambda *a, **kw: "scales",
                float32="fp32",
                bfloat16="bf16",
                inference_mode=lambda: lambda fn: fn,
                cuda=cuda_,
            )

            def make_stage(n, x, s):
                def stage_step(step):
                    step()
                    return lambda: (exchange.wait(), setattr(self, "kernels", self.kernels + 1))

                return stage_step, None

            return AdaptiveEplbModule.make_decode_step_timer(
                tokens, mhz, 16, 1, self.rank, make_stage, before_enqueue=Hook, torch_mod=torch_
            )

    backends = [Backend(0), Backend(1)]
    xs = np.array([[[1, 0, 0], [1, 0, 0]]] * 2)

    def run(rank, gather):
        timer = calibrate.LiveTimer(
            backends[rank], rank, 2, SimpleNamespace(reps=3, warmup=1, iters=2), gather
        )
        timer.device = torch.device("cpu")
        return getattr(timer, phase)(1, 1, xs)

    probes = 2 if phase == "designs" else 3
    ok, votes = _two_ranks(run)
    assert not exchange.broken and all(isinstance(r, np.ndarray) for r in ok), ok
    assert len(votes[0]) == len(votes[1]) == probes + 1 + 3
    if phase == "fixed":
        assert len(out_ptrs[0]) == 1 and len(out_ptrs[1]) == 1
    before = [b.kernels for b in backends]
    fail_sync = True
    results, votes = _two_ranks(run)
    assert not exchange.broken and results[0] == results[1], results
    assert results[0].startswith("AgreedFailure")
    assert [b.kernels - prev for b, prev in zip(backends, before)] == [probes, probes]


def test_a_shutdown_whose_runtime_close_is_incomplete_keeps_it_and_retries_without_a_vote():
    """bo-nv's lifecycle: the shutdown stays incomplete (False, everything kept) while the runtime's
    worker lives, and a retry succeeds once it ended, without a second vote."""
    balancer, votes = _balancer(), []
    outcomes = [False, True]

    def close():
        runtime.leave.set()  # what an incomplete close leaves
        return outcomes.pop(0)

    runtime = SimpleNamespace(leave=Event(), close=close)
    balancer.runtime, balancer.transport = (
        runtime,
        SimpleNamespace(allgather=lambda v: votes.append(v) or [v]),
    )
    balancer.copy_stream = SimpleNamespace(synchronize=lambda: None)
    assert balancer.shutdown() is False and not balancer.is_shutdown and balancer.runtime is runtime
    assert balancer.shutdown() is True and balancer.is_shutdown and votes == [True]


def _fit_settings():
    return calibrate.Settings(designs=32, fixed_designs=4, reps=3, iters=1, warmup=0, holdout_z=3.0)


@pytest.mark.parametrize("failure", [None, "fit", "serialize"])
def test_a_rank_local_failure_after_the_timing_ends_the_calibration_on_every_rank(
    monkeypatch, failure
):
    worker, fit_bucket = local(), calibrate.fit_bucket

    def fit(*args, **kwargs):
        if failure == "fit" and worker.rank == 1:
            raise MemoryError("bootstrap draws")
        return fit_bucket(*args, **kwargs)

    monkeypatch.setattr(calibrate, "fit_bucket", fit)
    backend = SimpleNamespace(
        decode_time_model=lambda b, r, tile_rows: dict(FIELDS, per_active_slot_us=4.0)
    )
    identity = dict(ep_size=2, top_k=TOP_K, tile_rows={"8": 8, "16": 8})

    def run(rank, gather):
        worker.rank = rank
        timer = _timer()(backend, rank, NUM_EXPERTS, _fit_settings(), gather)
        if failure == "serialize" and rank == 1:
            timer.host_us = "unmeasured"
        return calibrate.calibrate(
            backend,
            [8, 16],
            identity=identity,
            expert_bytes=1000,
            num_experts=NUM_EXPERTS,
            num_slots=NUM_SLOTS,
            rank=rank,
            gather=gather,
            settings=_fit_settings(),
            timer=timer,
            rates=(4e12, 1e16),
        )

    results, votes = _two_ranks(run)
    assert all(isinstance(r, tuple) for r in results), results
    assert len(votes[0]) == len(votes[1]) == (2 if failure == "fit" else 3)
    if failure is None:
        assert results[0][0] == results[1][0] and results[0][0] is not None
        assert results[0][2] and results[0][2] == results[1][2]
    else:
        error = "MemoryError: bootstrap draws" if failure == "fit" else "ValueError"
        assert all(
            t is None and ts == {} and why.startswith(error) and why.endswith("(EP rank 1)")
            for t, why, ts in results
        )


# ------ Start-up copy vote (was test_adaptive_eplb_startup_copy.py) -------------------------------


@pytest.mark.parametrize("failure", [None, "event", "batch", "record_end", "wait", "time", "fence"])
def test_prepare_runtime_copy_vote(monkeypatch, failure):
    worker, batches, fences = local(), [0, 0], [0, 0]

    def check(stage):
        if worker.rank == 1 and stage == failure:
            raise RuntimeError(stage)

    class Event:
        def __init__(self, **kwargs):
            check("event")

        def record(self, stream):
            if batches[worker.rank]:
                check("record_end")

        synchronize = lambda self: check("wait")  # noqa: E731
        elapsed_time = lambda self, end: check("time") or 2 + worker.rank  # noqa: E731

    def batch(*args):
        batches[worker.rank] += 1
        check("batch")
        if failure == "fence" and worker.rank == 1:
            raise RuntimeError("partial copy")

    def fence():
        fences[worker.rank] += 1
        check("fence")

    transport = module.PeerSlotTransport
    monkeypatch.setattr(module, "PeerSlotTransport", lambda mapping: mapping)
    monkeypatch.setattr(module, "find_backends", lambda *args: {0: object()})
    monkeypatch.setattr(module, "prepare_layers", lambda *args: None)
    monkeypatch.setattr(module, "nvlink_domain_error", lambda comm: (None, 1))
    monkeypatch.setattr(module, "_plan_layer", lambda *args: SimpleNamespace(expert_bytes=8))
    monkeypatch.setattr(
        module, "migrate_model_weights", lambda *a: SimpleNamespace(synchronize=fence)
    )
    monkeypatch.setattr(module.torch.cuda, "Event", Event)
    monkeypatch.setattr(module.torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(module.torch.cuda, "synchronize", lambda: check("ready"))

    def run(rank, gather):
        worker.rank = rank
        peer = object.__new__(transport)
        peer.ep_rank, peer._comm = rank, SimpleNamespace(allgather=gather)
        peer._addresses, peer._copy_batch = {0: [((100, 200), 8)]}, batch
        state = SimpleNamespace(
            mapping=peer,
            ep_rank=rank,
            ep_size=2,
            num_slots=8,
            config=SimpleNamespace(balance="auto", time_model="auto"),
            layers=[SimpleNamespace(layer_idx=0, expert_count=4)],
            platform_gap=lambda b: None,
        )
        module.AdaptiveMoeLoadBalancer.prepare_runtime(state, None)
        return state._pending[-1]

    results, votes = _two_ranks(run)
    expected = (
        f"RuntimeError: adaptive EPLB startup copy failed on EP rank 1: RuntimeError: {failure}"
    )
    assert results == ([expected, expected] if failure else [3, 3])
    assert [len(v) for v in votes] == [2, 2]
    if failure == "event":
        assert batches[1] == 0
    assert batches[0] == 2
    assert fences == [0, int(failure in ("batch", "record_end", "wait", "fence"))]


# ------ A start-up failure on one rank -----------------------------------------------------------


@pytest.mark.parametrize("stage", ["find_backends", "prepare_layers"])
def test_a_rank_that_cannot_find_or_prepare_its_backends_stops_every_rank(monkeypatch, stage):
    """Backend discovery and device preparation fail on rank 1 only: both ranks raise the same error
    at the start-up vote, and neither migrates."""
    rank_of = local()

    def fails(name, value):
        def call(*args):
            if stage == name and rank_of.rank == 1:
                raise ValueError(f"{name} failed")
            return value

        return call

    monkeypatch.setattr(module, "find_backends", fails("find_backends", {0: object()}))
    monkeypatch.setattr(module, "prepare_layers", fails("prepare_layers", None))
    monkeypatch.setattr(module, "nvlink_domain_error", lambda comm: (None, 1))
    monkeypatch.setattr(module, "_plan_layer", lambda *args: SimpleNamespace(expert_bytes=8))
    monkeypatch.setattr(module, "migrate_model_weights", Mock(side_effect=AssertionError))
    monkeypatch.setattr(module.torch.cuda, "current_device", lambda: 0)

    monkeypatch.setattr(module, "PeerSlotTransport", lambda mapping: mapping)

    def run(rank, gather):
        rank_of.rank = rank
        state = SimpleNamespace(
            mapping=SimpleNamespace(allgather=gather),
            ep_rank=rank,
            config=SimpleNamespace(balance="auto", time_model="auto"),
            layers=[SimpleNamespace(layer_idx=0, expert_count=4)],
            platform_gap=lambda backend: None,
        )
        module.AdaptiveMoeLoadBalancer.prepare_runtime(state, None)
        return "started"

    results, votes = _two_ranks(run)
    expected = f"adaptive EPLB could not prepare its layers: ValueError: {stage} failed (EP rank 1)"
    assert results == [f"RuntimeError: {expected}"] * 2
    assert [len(v) for v in votes] == [1, 1]
    module.migrate_model_weights.assert_not_called()


def _run_two_rank_startup(
    monkeypatch,
    *,
    fault=None,
    cluster=None,
    rank_offset: int = 0,
    master_addr: str = "node-0",
):
    rank_of = local()
    closed, groups, destroyed, dialed, listened = [], [], [], [], []

    class Decision:
        def __init__(self, config):
            if fault == "decision" and rank_of.rank == 1:
                raise OSError("no decision process")
            self.rank = rank_of.rank

        def close(self):
            closed.append(("decision", self.rank))

    class Runtime:
        def __init__(self, layers, transport, stream, decision, gather, *args, **kwargs):
            if fault == "runtime" and rank_of.rank == 1:
                raise MemoryError("no pinned memory")
            self.decision, self.gather = decision, gather

        def close(self):
            closed.append(("runtime", self.decision.rank))
            self.decision.close()

    class FakeStore:
        def __init__(self, host, port, world, is_master=False, **kwargs):
            self.host = host
            if is_master:
                listened.append(host)
                self.port = 29577
            else:
                dialed.append((host, port))
                if fault == "store" and rank_of.rank == 1:
                    raise RuntimeError("store unreachable")
                self.port = port

    monkeypatch.setattr(module, "DecisionProcess", Decision)
    monkeypatch.setattr(module, "AdaptiveRuntime", Runtime)
    monkeypatch.setattr(module.dist, "TCPStore", FakeStore)
    monkeypatch.setattr(module.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(module.dist, "get_rank", lambda: rank_offset + rank_of.rank)
    monkeypatch.setattr(module.socket, "gethostname", lambda: f"node-{rank_of.rank}")
    monkeypatch.setattr(module.socket, "gethostbyname", lambda host: "127.0.1.1")
    monkeypatch.setenv("MASTER_ADDR", master_addr)
    monkeypatch.setattr(
        module.tensorrt_llm._utils,
        "_torch_comm",
        SimpleNamespace(cluster_info=cluster) if cluster is not None else None,
        False,
    )

    def new_group(ranks, **kwargs):
        if fault == "group" and rank_of.rank == 1:
            raise RuntimeError("no gloo group")
        groups.append(tuple(ranks))
        return "group"

    monkeypatch.setattr(module.dist, "new_group", new_group)
    monkeypatch.setattr(module.dist, "destroy_process_group", destroyed.append)
    monkeypatch.setattr(module.torch.cuda, "current_device", lambda: 0)
    balancers = []
    for rank in range(2):
        balancer = _balancer(ep_rank=rank)
        balancer.add_layer(NUM_EXPERTS, TOP_K, NUM_SLOTS // EP_SIZE).prepare_device_state(
            torch.int32, "cpu"
        )
        balancers.append(balancer)

    def run(rank, gather):
        rank_of.rank = rank
        balancers[rank].transport = SimpleNamespace(allgather=gather)
        balancers[rank].start_runtime(TimeModel(1.0, 1.0, 1.0, 1.0, 1.0, 8), 4)
        return "started"

    results, votes = _two_ranks(run)
    return SimpleNamespace(
        results=results,
        votes=votes,
        listened=listened,
        dialed=dialed,
        groups=groups,
        closed=closed,
        destroyed=destroyed,
        balancers=balancers,
    )


@pytest.mark.parametrize("fault", [None, "decision", "runtime", "store", "group"])
def test_a_runtime_that_cannot_start_on_one_rank_stops_every_rank(monkeypatch, fault):
    """The decision process and the runtime are built before the start-up vote: a failure of either
    on rank 1 raises on both ranks, which close what they started and make no group. Client
    TCPStore connections and Gloo group creation are voted separately so neither stalls peers, and
    multi-host Ray uses the owner rank's cached node IP when short hostnames map to loopback."""
    cluster = [("10.0.0.1", 0)] * 4 + [("10.0.0.2", 0), ("10.0.0.3", 0)]
    out = _run_two_rank_startup(
        monkeypatch, fault=fault, cluster=cluster, rank_offset=4, master_addr="10.0.0.1"
    )
    results, votes = out.results, out.votes
    listened, dialed, groups = out.listened, out.dialed, out.groups
    closed, destroyed, balancers = out.closed, out.destroyed, out.balancers
    want_votes = 1 if fault in ("decision", "runtime") else 2 if fault == "store" else 3
    assert [len(v) for v in votes] == [want_votes, want_votes]
    if fault is None:
        assert listened == ["10.0.0.2"] and dialed == [("10.0.0.2", 29577)]
        assert results == ["started"] * 2 and groups == [(4, 5)] * 2
        assert not closed and not destroyed
        assert all(callable(b.runtime.gather) for b in balancers)
        return
    if fault == "store":
        expected = (
            "RuntimeError: adaptive EPLB could not create its statistics group: "
            "RuntimeError: store unreachable (EP rank 1)"
        )
        assert results == [expected] * 2 and groups == [] and destroyed == []
        assert all(b.runtime is None for b in balancers)
        assert sorted(closed) == sorted(
            [("runtime", r) for r in (0, 1)] + [("decision", r) for r in (0, 1)]
        )
        return
    if fault == "group":
        expected = (
            "RuntimeError: adaptive EPLB could not create its statistics group: "
            "RuntimeError: no gloo group (EP rank 1)"
        )
        assert results == [expected] * 2 and groups == [(4, 5)] and destroyed == ["group"]
        assert all(b.runtime is None for b in balancers)
        assert sorted(closed) == sorted(
            [("runtime", r) for r in (0, 1)] + [("decision", r) for r in (0, 1)]
        )
        return
    error = {"decision": "OSError: no decision process", "runtime": "MemoryError: no pinned memory"}
    expected = (
        f"RuntimeError: adaptive EPLB could not start its runtime: {error[fault]} (EP rank 1)"
    )
    assert results == [expected] * 2 and not groups
    assert all(b.runtime is None for b in balancers)
    started = [("runtime", 0), ("decision", 0)]
    assert sorted(closed) == sorted(started + ([("decision", 1)] if fault == "runtime" else []))


@pytest.mark.parametrize(
    ("gloo_ifname", "nccl_ifname", "expect_ok"),
    [
        ("eth0", "", True),
        ("missing,eth0", "", True),
        (os.fsdecode(b"bad\xff,eth0"), "", True),
        ("eth0", "docker0", True),
        ("ifname15bytes00x", "", False),
        ("", "eth0", False),
        ("^lo,docker0", "", False),
        ("a", "", False),
    ],
    ids=[
        "gloo_ifname",
        "gloo_comma_list_fallback",
        "gloo_non_utf8_then_valid",
        "gloo_ignores_nccl_bridge",
        "gloo_overlong_ifname_no_truncation",
        "nccl_only_without_gloo_control",
        "exclusion_only_control",
        "one_byte_gloo_control",
    ],
)
def test_start_runtime_uses_socket_ifname_on_loopback_hosts(
    monkeypatch, gloo_ifname, nccl_ifname, expect_ok
):
    """Multi-host MPI startup resolves GLOO_SOCKET_IFNAME for the Gloo statistics store on loopback hosts."""
    from _torch.distributed._ioctl_stub import stub_interface_ioctl

    monkeypatch.delenv("GLOO_SOCKET_IFNAME", raising=False)
    monkeypatch.delenv("NCCL_SOCKET_IFNAME", raising=False)
    if gloo_ifname:
        monkeypatch.setenv("GLOO_SOCKET_IFNAME", gloo_ifname)
    if nccl_ifname:
        monkeypatch.setenv("NCCL_SOCKET_IFNAME", nccl_ifname)
    seen_ioctl = stub_interface_ioctl(
        monkeypatch,
        {
            b"eth0": "10.0.0.42",
            b"docker0": "172.17.0.1",
            b"a": "10.0.0.43",
            b"ifname15bytes00": "10.0.0.44",
        },
    )
    out = _run_two_rank_startup(monkeypatch)
    if expect_ok:
        assert out.results == ["started", "started"]
        assert out.listened == ["10.0.0.42"]
        assert out.dialed == [("10.0.0.42", 29577)]
        assert out.groups == [(0, 1), (0, 1)]
        if gloo_ifname == os.fsdecode(b"bad\xff,eth0"):
            assert b"bad\xff" in seen_ioctl and b"eth0" in seen_ioctl
    else:
        expected = (
            "RuntimeError: adaptive EPLB could not create its statistics group: "
            "loopback '127.0.1.1' across hosts ['node-0', 'node-1']"
        )
        assert out.results == [expected, expected]
        assert out.dialed == []


class _HomeBackend(torch.nn.Module):
    """A backend that can launch on its home slots alone, or not (``fails``)."""

    def __init__(self, handle, fails=False):
        super().__init__()
        self.layer_load_balancer, self.fails, self.served = handle, fails, False

    def serve_home_slots(self):
        if self.fails:
            raise RuntimeError("the providers hold less than the home kernel needs")
        self.served = True


@pytest.mark.parametrize("veto", ["time_model", "topology"])
@pytest.mark.parametrize("peer", ["same", "other"])
def test_a_shared_veto_serves_the_home_slots_of_every_layer_that_can(monkeypatch, veto, peer):
    balancer = _balancer(ep_rank=0, time_model="off" if veto == "time_model" else "auto")
    handles = [balancer.add_layer(NUM_EXPERTS, TOP_K, NUM_SLOTS // EP_SIZE) for _ in range(2)]
    for handle in handles:
        handle.prepare_device_state(torch.int32, "cpu")
    model = torch.nn.Module()
    model.moe0, model.moe1 = _HomeBackend(handles[0]), _HomeBackend(handles[1], fails=True)
    model.wrapper = torch.nn.Module()
    model.wrapper.layer_load_balancer = handles[0]
    sent = []
    allgather = lambda v: (  # noqa: E731
        sent.append(v),
        [v, [0, 1]] if len(sent) == 2 and peer == "other" else [v, v],
    )[1]
    domain = ("a GPU of the EP group has no NVLink with all links up", 1)
    monkeypatch.setattr(module, "find_backends", lambda *a: {0: model.moe0, 1: model.moe1})
    monkeypatch.setattr(module, "prepare_layers", lambda *args: None)
    monkeypatch.setattr(module, "PeerSlotTransport", lambda m: SimpleNamespace(allgather=allgather))
    monkeypatch.setattr(
        module, "nvlink_domain_error", lambda c: domain if veto == "topology" else (None, 1)
    )
    monkeypatch.setattr(module, "peer_copy_gap", lambda mapping: None)
    monkeypatch.setattr(module, "migrate_model_weights", Mock(side_effect=AssertionError))
    monkeypatch.setattr(module.torch.cuda, "current_device", lambda: 0)
    if peer == "other":
        with pytest.raises(RuntimeError, match="home slots of the same MoE layers"):
            balancer.prepare_runtime(model, [8])
        return
    balancer.prepare_runtime(model, [8])
    assert sent[1] == [0] and len(sent) == 2
    assert model.moe0.served and model.moe0.layer_load_balancer is None
    assert model.wrapper.layer_load_balancer is None
    assert not model.moe1.served and model.moe1.layer_load_balancer is handles[1]
    assert balancer.runtime is None and balancer.transport is None
    assert ("time_model is off" if veto == "time_model" else "NVLink") in balancer.off_reason
    _observe(balancer, 4)
    assert not balancer.recording


def test_the_layers_of_one_balancer_have_one_expert_count():
    balancer = _balancer()
    balancer.add_layer(NUM_EXPERTS, TOP_K, NUM_SLOTS // EP_SIZE)
    balancer.add_layer(NUM_EXPERTS, TOP_K, NUM_SLOTS // EP_SIZE)
    with pytest.raises(ValueError, match=r"one expert count: MoE layer 2 has 4 experts, .* 8"):
        balancer.add_layer(NUM_EXPERTS // 2, TOP_K, NUM_SLOTS // EP_SIZE)
    assert len(balancer.layers) == 2
    off = _balancer(balance="off")
    off.add_layer(NUM_EXPERTS, TOP_K, NUM_SLOTS // EP_SIZE)
    off.add_layer(NUM_EXPERTS // 2, TOP_K, NUM_SLOTS // EP_SIZE)
    assert [layer.expert_count for layer in off.layers] == [NUM_EXPERTS, NUM_EXPERTS // 2]


def test_adaptive_eplb_refuses_a_mapping_with_helix_context_parallelism():
    from tensorrt_llm._torch.distributed.mnnvl_memory import EpMnnvlMemory
    from tensorrt_llm.mapping import CpType, Mapping

    helix = lambda r: Mapping(  # noqa: E731
        world_size=8,
        rank=r,
        gpus_per_node=8,
        tp_size=1,
        cp_size=8,
        cp_config={"cp_type": CpType.HELIX},
        moe_ep_size=8,
        enable_attention_dp=True,
    )
    mappings = [helix(rank) for rank in range(8)]
    assert {m.moe_ep_rank for m in mappings} == {0}
    assert len({EpMnnvlMemory.comm_split_color_key(m)[0] for m in mappings}) == 8
    folded = [m.repurpose_helix_cp_to_tp() for m in mappings]
    assert [m.moe_ep_rank for m in folded] == list(range(8))
    config = MoeAdaptiveLoadBalancerConfig(num_slots=16)
    with pytest.raises(ValueError, match="does not support Helix context parallelism"):
        AdaptiveMoeLoadBalancer(ep_rank=0, ep_size=8, config=config, mapping=mappings[0])
    AdaptiveMoeLoadBalancer(ep_rank=0, ep_size=8, config=config, mapping=folded[0])


def test_weights_sleep_is_refused_once_adaptive_eplb_moved_the_expert_weights():
    """The migrated slot planes live in MNNVL memory outside the weights memory tag, which a
    weights sleep would not release: it is refused before any tag is parked; KV-only sleep and a
    model without migrated planes are unchanged."""
    from tensorrt_llm._torch.pyexecutor.py_executor import PyExecutor
    from tensorrt_llm.llmapi.llm_args import ExecutorMemoryType

    model = torch.nn.Module()
    model.moe = torch.nn.Module()
    model.moe.adaptive_eplb_block = None
    executor = object.__new__(PyExecutor)
    executor.model_engine = SimpleNamespace(model=model)
    executor.draft_model_engine = None
    executor.llm_args = SimpleNamespace(sleep_config=None)
    weights = ExecutorMemoryType.MODEL_WEIGHTS_MAIN
    executor.validate_sleep_config([weights])  # nothing moved
    model.moe.adaptive_eplb_block = object()
    with pytest.raises(ValueError, match=r"\['model_weights'\] cannot sleep with adaptive EPLB"):
        executor.validate_sleep_config([weights, ExecutorMemoryType.KV_CACHE])
    executor._kv_memory_resources = lambda: []
    executor.llm_args = SimpleNamespace(
        sleep_config=SimpleNamespace(restore_modes={ExecutorMemoryType.KV_CACHE: None})
    )
    executor.validate_sleep_config([ExecutorMemoryType.KV_CACHE])
    executor.validate_sleep_config([ExecutorMemoryType.MODEL_WEIGHTS_DRAFT])  # no draft engine


def test_a_runtime_that_fails_to_build_leaves_no_worker_thread_behind(monkeypatch):
    """The runtime starts its worker thread and registers its exit hook last, so a construction
    that fails (here: statistics without their storage) leaves neither behind."""
    import threading

    from tensorrt_llm._torch.moe.fused_moe.adaptive_eplb import runtime as rt

    def workers():
        return [
            t for t in threading.enumerate() if t.name == "adaptive-eplb-worker" and t.is_alive()
        ]

    hooks = []
    monkeypatch.setattr(rt.atexit, "register", hooks.append)
    before = workers()
    with pytest.raises(KeyError, match="storage"):
        rt.AdaptiveRuntime([], None, None, None, None, "cpu", torch.zeros(1, 4), {})
    assert workers() == before
    assert hooks == [], "a construction that failed registered an exit hook"


_IDLE_SCRIPT = """
import os, sys, threading, time
from datetime import timedelta
import torch
import torch.distributed as dist
from torch.distributed import distributed_c10d
from tensorrt_llm._torch.moe.fused_moe.adaptive_eplb import balancer

rank, store_path = int(sys.argv[1]), sys.argv[2]
# 5 s stands for gloo's default timeout of 30 minutes and for the creation's of 5 minutes.
distributed_c10d.default_pg_timeout = timedelta(seconds=5)
balancer.STATS_GROUP_TIMEOUT = timedelta(seconds=5)
file_store = dist.FileStore(store_path, 2)
dist.init_process_group("gloo", store=file_store, rank=rank, world_size=2,
                        timeout=timedelta(seconds=60))
dist.barrier()
group = balancer.statistics_group([0, 1])
if rank == 0:
    stats_store = dist.TCPStore("127.0.0.1", 0, 2, is_master=True,
                                timeout=balancer.STATS_GROUP_TIMEOUT, wait_for_workers=False)
    file_store.set("stats_port", str(stats_store.port))
else:
    stats_store = dist.TCPStore("127.0.0.1", int(file_store.get("stats_port")), 2,
                                is_master=False, timeout=balancer.STATS_GROUP_TIMEOUT)
gather = balancer.ep_gather(group, stats_store, 2)
rows = [torch.empty(4) for _ in range(2)]
if rank == 1:
    deadline = time.monotonic() + 20.0
    while not stats_store.check(["a/0"]):
        assert time.monotonic() < deadline, "rank 0 did not arrive at a/0"
        time.sleep(0.01)
    time.sleep(5.5)  # no request reaches rank 1 for longer than the 5 s timeouts above
try:
    gather(torch.full((4,), float(rank)), rows, threading.Event())
    print("gathered", [float(row[0]) for row in rows], flush=True)
    deleted_errs = []
    class _FailDeleteStore:
        def __init__(self, inner):
            self._inner = inner
        def __getattr__(self, name):
            return getattr(self._inner, name)
        def delete_key(self, key):
            deleted_errs.append(key)
            raise RuntimeError("delete_key boom")
    gather2 = balancer.ep_gather(group, _FailDeleteStore(stats_store), 2)
    for seq in range(4):
        gather2(torch.full((4,), float(rank + 10 * seq)), rows, threading.Event())
    print("delete_safe", [float(row[0]) for row in rows], len(deleted_errs), flush=True)
except Exception as exc:
    print("failed", type(exc).__name__, exc, flush=True)
os._exit(0)
"""


def test_store_timeout_preserves_blocking_descriptors_with_a_default_timeout(monkeypatch):
    left, right = socket.socketpair()
    with left, right, socket.create_server(("127.0.0.1", 0)) as listener:
        host, port = listener.getsockname()
        store = Mock(spec=module.dist.TCPStore, host=host, port=port)
        with socket.create_connection((host, port)) as client:
            fds = [left.fileno(), client.fileno()]
            monkeypatch.setattr(os, "listdir", lambda _: list(map(str, fds)))
            previous = socket.getdefaulttimeout()
            try:
                socket.setdefaulttimeout(1.0)
                module._bind_store_timeout(store, module.STATS_STORE_TIMEOUT)
            finally:
                socket.setdefaulttimeout(previous)
            assert all(os.get_blocking(fd) for fd in fds)
            assert any(client.getsockopt(socket.SOL_SOCKET, socket.SO_RCVTIMEO, 16))


def test_a_cleanup_timeout_keeps_the_committed_gather_but_retires_the_connection(monkeypatch):
    store = Mock(wraps=module.dist.HashStore())
    store.delete_key.side_effect = module.dist.DistNetworkError("late reply")
    gather = module.ep_gather(None, store, 1)
    collective = Mock()
    monkeypatch.setattr(module.dist, "all_gather", collective)
    send = torch.zeros(1)
    for _ in range(3):
        gather(send, [send], Event())
    store.set.assert_called_once_with("closed", "1")
    store.reset_mock()
    with pytest.raises(module.dist.DistNetworkError, match="late reply"):
        gather(send, [send], Event())
    assert not store.mock_calls and collective.call_count == 3


def test_the_statistics_group_waits_out_an_idle_server(tmp_path):
    """Ranks register arrival on ``TCPStore`` before posting ``dist.all_gather`` on ``group``, so
    an idle server waits out any pause without starting a gloo collective early or using a 365-day
    group timeout: here rank 1 posts 5.5 s after rank 0 arrives, past ``STATS_GROUP_TIMEOUT``, and
    a failing ``delete_key`` at ``s >= 2`` never aborts a committed gather."""
    import contextlib
    import signal

    script = tmp_path / "idle.py"
    script.write_text(_IDLE_SCRIPT)
    env = {k: v for k, v in os.environ.items() if not k.startswith(("PMIX", "PMI_", "OMPI_"))}
    env["TLLM_DISABLE_MPI"] = "1"
    ranks = []
    try:
        for rank in range(2):
            ranks.append(
                subprocess.Popen(
                    [sys.executable, str(script), str(rank), str(tmp_path / "store")],
                    env=env,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                    start_new_session=True,
                )
            )
        outputs = [rank.communicate(timeout=180) for rank in ranks]
    finally:  # kill and reap the process group of each rank
        for process in ranks:
            with contextlib.suppress(ProcessLookupError):
                os.killpg(process.pid, signal.SIGKILL)
            if process.poll() is None:
                process.communicate()
    deleted_total = 0
    for rank, (out, err) in enumerate(outputs):
        assert "gathered [0.0, 1.0]" in out, f"rank {rank}: {out[-2000:]} {err[-4000:]}"
        assert "delete_safe [30.0, 31.0]" in out, f"rank {rank}: {out[-2000:]} {err[-4000:]}"
        deleted_total += int(out.split("delete_safe [30.0, 31.0]", 1)[1].split()[0])
    assert deleted_total >= 2


def test_attention_tp_calibration_uses_unhinted_full_rung(monkeypatch):
    from tensorrt_llm._torch.moe.fused_moe.mega_moe import mega_moe_cute_dsl as mm

    impl = mm.TrtllmCutedslMegaMoeNvfp4Impl
    monkeypatch.setattr(mm, "get_sm_version", lambda: 100)
    hints = []

    def build_stub(adp: bool):
        stub = SimpleNamespace(
            ep_size=4,
            num_experts=32,
            compute_slot_count=8,
            hidden_size=128,
            intermediate_size_per_partition=256,
            expand_intermediate_size_per_partition=512,
            combine_format="bf16",
            tactic_autotune=False,
            apply_topk_in_fc1=True,
            _shared_expert=None,
            _maxt_buckets=[256, 1024],
            _bucket_tactics={},
            routing_method=SimpleNamespace(experts_per_token=6),
            mapping=SimpleNamespace(enable_attention_dp=adp),
            _use_in_kernel_fc2_reduce=lambda max_t: False,
            set_adaptive_launch_tokens=lambda h, output_dtype=None: hints.append(h),
            quantize_input=lambda x: ("fp4", "sf"),
            run_moe=lambda ctx: None,
            _drop_launch_preparation=lambda: None,
        )
        stub._decode_launch_hint = lambda t: impl._decode_launch_hint(stub, t)
        stub._select_launch_max_tokens = lambda c: impl._select_launch_max_tokens(stub, c)
        stub._decode_tactic = lambda t: impl._decode_tactic(stub, t)
        return stub

    tp_stub, adp_stub = build_stub(False), build_stub(True)
    tp_id = impl.decode_calibration_identity(tp_stub, [32, 64, 1025])
    adp_id = impl.decode_calibration_identity(adp_stub, [32, 64, 1025])
    assert tp_id["launch_buckets"] == {"32": 1024, "64": 1024}
    assert tp_id["launch_ladder"] == [1024]
    assert adp_id["launch_buckets"] == {"32": 256, "64": 256}
    assert adp_id["launch_ladder"] == [256, 1024]
    assert tp_id != adp_id
    for n in (32, 64):
        stage_tp, _ = impl._make_calibration_stage(tp_stub, n, "x", "s", torch.bfloat16)
        stage_tp(lambda: torch.zeros((n, 6), dtype=torch.int32))()
    assert hints == [None, None]
