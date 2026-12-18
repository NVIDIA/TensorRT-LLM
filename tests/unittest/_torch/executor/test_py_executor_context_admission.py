# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Where the executor calls a model's context admission (``RuntimeHooks.context_admission``).

``PyExecutor._schedule`` and ``_pad_empty_attention_dp_batch`` run as written, on a
partially built executor, with a stub ``ContextAdmission`` that records each call:

* under attention DP, ``admit`` is called exactly once per ``_schedule``, after the
  attention-DP balancing (with balancing off and on) and with its output, and the
  scheduled batch carries exactly the context requests ``admit`` returns, while the
  generation requests stay the scheduler's;
* without the hook, or without attention DP, ``_schedule`` is the image's;
* ``_pad_empty_attention_dp_batch`` returns before padding when ``idle_hold`` (asked
  about this executor) is True, and pads as before when it is False or absent;
* ``__init__`` reads the hook once, from the model engine's model, under attention DP;
  the call sits between the balancing block and the batch-waiting decision;
* no attention-DP forward runs with an empty rank -- the guarantee a model's MoE relies on to
  never see 0 rows on a rank: ``_can_queue`` (image code) vetoes the step on every rank when any
  rank's scheduled batch is empty, an idle-held rank's batch stays empty so the step is vetoed,
  and both non-pipeline executor loops call ``_forward_step`` only inside ``if can_queue:``.
"""

import ast
import inspect
import textwrap
import types

import pytest

from tensorrt_llm._torch.pyexecutor.py_executor import PyExecutor
from tensorrt_llm._torch.pyexecutor.runtime_hooks import (
    DEFAULT_RUNTIME_HOOKS,
    ContextAdmission,
    RuntimeHooks,
)
from tensorrt_llm._torch.pyexecutor.scheduler import ScheduledRequests

pytestmark = pytest.mark.cpu_only


class _Admission:
    """A ContextAdmission that records its calls and returns a fixed choice."""

    def __init__(self, keep=None, idle=False):
        self.keep = keep  # None: return what it was given
        self.idle = idle
        self.admit_calls = []
        self.idle_calls = []

    def admit(self, executor, context_requests, scheduler_output):
        self.admit_calls.append((executor, context_requests, scheduler_output))
        return list(context_requests) if self.keep is None else self.keep(context_requests)

    def idle_hold(self, executor):
        self.idle_calls.append(executor)
        return self.idle


def _request(name):
    return types.SimpleNamespace(name=name, is_last_context_chunk=True, is_attention_dp_dummy=False)


def _scheduler_output(ctx, gen):
    return types.SimpleNamespace(
        encoder_requests=[],
        context_requests=ctx,
        generation_requests=gen,
        num_fitting_requests=len(ctx) + len(gen),
        paused_requests=[],
        recompute_paused_requests=[],
        scheduled_mm_encoder_items=None,
        fitting_disagg_gen_init_requests=[],
    )


def _executor(admission, *, adp=True, balance=False, output=None, balanced=None):
    """A partially built executor whose _schedule runs as written."""
    ex = object.__new__(PyExecutor)
    ex.active_requests = []
    ex.inflight_req_ids = set()
    ex.kv_cache_manager = types.SimpleNamespace()
    ex.kv_cache_transceiver = None
    ex.is_encoder_decoder = False
    ex.enable_batch_waiting = False
    ex._is_warmup = False  # the is_warmup property reads it (its setter needs a model engine)
    ex._ctx_mla_kv_len_cap = None
    ex.enable_attention_dp = adp
    ex.attention_dp_enable_balance = balance
    ex._context_admission = admission
    ex.scheduler = types.SimpleNamespace(schedule_request=lambda active, inflight: output)
    ex.balance_calls = []

    def balance_adp(context_requests, generation_requests):
        ex.balance_calls.append((context_requests, generation_requests))
        return balanced

    ex._balance_adp_requests = balance_adp
    return ex


@pytest.mark.parametrize("balance", [False, True], ids=["balance-off", "balance-on"])
def test_admit_runs_once_per_schedule_after_balancing_and_decides_the_context(balance):
    a, b, c = _request("a"), _request("b"), _request("c")
    g = _request("g")
    output = _scheduler_output([a, b, c], [g])
    balanced = [b, c]  # what balancing hands on (a distinct list object)
    admission = _Admission(keep=lambda ctx: ctx[-1:])
    ex = _executor(admission, balance=balance, output=output, balanced=balanced)

    batch, _, _ = PyExecutor._schedule(ex)

    assert len(admission.admit_calls) == 1
    executor, given, scheduler_output = admission.admit_calls[0]
    assert executor is ex and scheduler_output is output
    if balance:
        assert ex.balance_calls == [([a, b, c], [g])]
        assert given is balanced  # admission sees balancing's output, not the scheduler's
    else:
        assert ex.balance_calls == []
        assert given is output.context_requests
    assert batch.context_requests == [c]
    assert batch.generation_requests == [g]  # never touched by admission

    PyExecutor._schedule(ex)
    assert len(admission.admit_calls) == 2  # once per schedule


@pytest.mark.parametrize("balance", [False, True], ids=["balance-off", "balance-on"])
def test_without_the_hook_schedule_is_unchanged(balance):
    a, b = _request("a"), _request("b")
    output = _scheduler_output([a, b], [])
    ex = _executor(None, balance=balance, output=output, balanced=[b])
    batch, _, _ = PyExecutor._schedule(ex)
    assert batch.context_requests == ([b] if balance else [a, b])


def test_without_attention_dp_admit_is_never_called():
    a = _request("a")
    admission = _Admission(keep=lambda ctx: [])
    ex = _executor(admission, adp=False, output=_scheduler_output([a], []))
    batch, _, _ = PyExecutor._schedule(ex)
    assert admission.admit_calls == []
    assert batch.context_requests == [a]


def test_an_executor_built_without_init_reads_as_no_hook():
    """The image's unit tests run _schedule on executors built without __init__."""
    a = _request("a")
    ex = _executor(None, output=_scheduler_output([a], []))
    del ex._context_admission
    batch, _, _ = PyExecutor._schedule(ex)
    assert batch.context_requests == [a]


# -- _pad_empty_attention_dp_batch -------------------------------------------------------------


class _KvManager:
    def __init__(self):
        self.add_calls = 0

    def add_dummy_requests(self, **kwargs):
        self.add_calls += 1
        return [types.SimpleNamespace(py_request_id=-1)]

    def free_resources(self, request):
        pass


def _empty_rank(admission):
    """A rank whose scheduled batch is empty while it holds one active request: the case
    _pad_empty_attention_dp_batch pads."""
    ex = object.__new__(PyExecutor)
    ex.enable_attention_dp = True
    ex._context_admission = admission
    ex.active_requests = [types.SimpleNamespace(py_request_id=7, is_attention_dp_dummy=False)]
    ex.expected_num_active_requests = 1
    ex.max_num_active_requests = 8
    ex.max_total_draft_tokens = 0
    ex.kv_cache_manager = _KvManager()
    ex.resource_manager = types.SimpleNamespace(get_resource_manager=lambda kind: None)
    ex._should_skip_dummy_for_benchmark_disagg = lambda count: False
    ex._count_schedulable_active_requests = lambda: 1
    ex._has_adp_dummy_kv_capacity = lambda token_nums: True
    return ex


def test_an_idle_hold_leaves_the_empty_batch_unpadded():
    admission = _Admission(idle=True)
    ex = _empty_rank(admission)
    batch = ScheduledRequests()
    PyExecutor._pad_empty_attention_dp_batch(ex, batch)
    assert admission.idle_calls == [ex]  # asked about this executor
    assert ex.kv_cache_manager.add_calls == 0
    assert batch.generation_requests == [] and len(ex.active_requests) == 1


@pytest.mark.parametrize("admission", [None, _Admission(idle=False)], ids=["no-hook", "not-idle"])
def test_otherwise_the_empty_batch_is_padded_as_before(admission):
    ex = _empty_rank(admission)
    batch = ScheduledRequests()
    PyExecutor._pad_empty_attention_dp_batch(ex, batch)
    assert ex.kv_cache_manager.add_calls == 1
    assert len(batch.generation_requests) == 1
    assert batch.generation_requests[0].is_attention_dp_dummy


# -- the hook itself, and where the executor reads it -------------------------------------------


def test_the_hook_defaults_to_off_and_states_its_two_methods():
    assert DEFAULT_RUNTIME_HOOKS.context_admission is None
    assert RuntimeHooks().context_admission is None
    methods = {
        name
        for name, value in vars(ContextAdmission).items()
        if inspect.isfunction(value) and not name.startswith("_")
    }
    assert methods == {"admit", "idle_hold"}
    stub = _Admission()
    assert RuntimeHooks(context_admission=stub).context_admission is stub


def _method_tree(name):
    source = textwrap.dedent(inspect.getsource(getattr(PyExecutor, name)))
    return ast.parse(source).body[0]


def _self_assign_line(func, attribute):
    for node in ast.walk(func):
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if (
                    isinstance(target, ast.Attribute)
                    and target.attr == attribute
                    and isinstance(target.value, ast.Name)
                    and target.value.id == "self"
                ):
                    return node
    return None


def test_init_reads_the_hook_once_from_the_model_under_attention_dp():
    init = _method_tree("__init__")
    read = _self_assign_line(init, "_context_admission")
    assert read is not None, "__init__ does not set self._context_admission"
    text = ast.unparse(read.value)
    assert "runtime_hooks_of" in text and ".context_admission" in text, text
    assert "model_engine" in text and "'model'" in text, text
    assert "self.enable_attention_dp" in text, text
    adp = _self_assign_line(init, "enable_attention_dp")
    assert adp is not None and adp.lineno < read.lineno
    assigns = [
        node
        for node in ast.walk(init)
        if isinstance(node, ast.Assign) and _self_assign_line(node, "_context_admission") is node
    ]
    assert len(assigns) == 1


def test_schedule_calls_admit_between_balancing_and_batch_waiting():
    schedule = _method_tree("_schedule")
    statements = schedule.body
    position = {}
    for index, node in enumerate(statements):
        text = ast.unparse(node)
        if isinstance(node, ast.If) and "attention_dp_enable_balance" in ast.unparse(node.test):
            position["balance"] = index
        if isinstance(node, ast.If) and ".admit(" in text:
            position["admit"] = index
        if isinstance(node, ast.Assign) and text.startswith("should_check_waiting"):
            position["waiting"] = index
    assert set(position) == {"balance", "admit", "waiting"}, position
    assert position["balance"] < position["admit"] < position["waiting"], position
    calls = [n for n in ast.walk(schedule) if isinstance(n, ast.Attribute) and n.attr == "admit"]
    assert len(calls) == 1


# -- the zero-row guarantee: no attention-DP forward with an empty rank ---------------------------


class _Dist:
    """The TP all-gather of the scheduled batch sizes, rank 0 first."""

    def __init__(self, sizes):
        self.sizes = sizes

    def tp_allgather_int64(self, values):
        import torch

        return torch.tensor([[size] for size in self.sizes], dtype=torch.int64)


@pytest.mark.parametrize(
    "sizes",
    [
        [1] * 8,
        [3, 1, 2, 1, 1, 4, 1, 2],
        [0] * 8,
        [3, 0, 2, 1, 1, 4, 1, 2],
        [2] * 7 + [0],
        [0] + [5] * 7,
    ],
    ids=["all-one", "ragged", "all-empty", "rank1-empty", "rank7-empty", "this-rank-empty"],
)
def test_an_empty_rank_vetoes_the_forward_on_every_rank(sizes):
    ex = object.__new__(PyExecutor)
    ex.enable_attention_dp = True
    ex.dist = _Dist(sizes)
    can_queue, this_rank = PyExecutor._can_queue(ex, types.SimpleNamespace(batch_size=sizes[0]))
    assert can_queue == (0 not in sizes)
    assert this_rank == (sizes[0] > 0)


def test_an_idle_held_rank_runs_no_forward():
    ex = _empty_rank(_Admission(idle=True))
    batch = ScheduledRequests()
    PyExecutor._pad_empty_attention_dp_batch(ex, batch)
    assert batch.batch_size == 0
    ex.dist = _Dist([batch.batch_size] + [1] * 7)  # the other ranks have work: still vetoed
    assert PyExecutor._can_queue(ex, batch) == (False, False)


@pytest.mark.parametrize("loop", ["_executor_loop", "_executor_loop_overlap"])
def test_the_executor_loops_forward_only_when_every_rank_can_queue(loop):
    tree = _method_tree(loop)
    parents = {child: node for node in ast.walk(tree) for child in ast.iter_child_nodes(node)}
    calls = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "_forward_step"
        and isinstance(node.func.value, ast.Name)
        and node.func.value.id == "self"
    ]
    assert calls, f"{loop} has no self._forward_step call"
    for call in calls:
        node, guarded = call, False
        while node in parents:
            parent = parents[node]
            if (
                isinstance(parent, ast.If)
                and isinstance(parent.test, ast.Name)
                and parent.test.id == "can_queue"
                and node in parent.body
            ):
                guarded = True
                break
            node = parent
        assert guarded, (
            f"{loop} line {call.lineno}: _forward_step outside the body of `if can_queue:`"
        )
