# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The host-side planning of the MiniMax-M3.1 sm_103 DEP ModelCore's LM heads and speculative decoding: the wide head
group's vocab-slice layout, the top-p renorm's launch plan, the DSpark worker's preconditions and failed-step cleanup,
the sampler's workspace reservation and the vocab-parallel Markov block's setup after a failure, and the drafter
merge hooks' operand checks. CPU only."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
import torch.distributed as dist
from torch._subclasses.fake_tensor import FakeTensorMode

from tensorrt_llm._torch.modeling_v2._router_index import NoTarget

try:
    from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_1_flash_nvfp4__sm_103__dep.spec import (  # noqa: E501
        decode_merge,
        later_key_merge,
        lmhead_tp,
        markov_vp,
        sampler,
        worker,
    )
except NoTarget as exc:
    pytest.skip(str(exc), allow_module_level=True)

pytestmark = pytest.mark.cpu_only


@pytest.mark.parametrize("scope", ["node", "wide"])
def test_head_groups_keep_nccl2_parent_policy(
    monkeypatch: pytest.MonkeyPatch, fresh_nccl_backend: None, scope: str
) -> None:
    options = dist.ProcessGroupNCCL.Options()
    if not hasattr(options, "lazy_init"):
        pytest.skip("requires NCCL2 lazy options")
    options.lazy_init = True
    parent = Mock(bound_device_id=torch.device("cuda", 1))
    parent._get_backend.return_value.options = options
    monkeypatch.setattr(dist, "group", SimpleNamespace(WORLD=parent))
    monkeypatch.setattr(dist, "is_available", lambda: True)
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dist, "get_backend", lambda group=None: "nccl")
    monkeypatch.setattr(dist, "get_rank", lambda group=None: 1)
    monkeypatch.setattr(dist, "get_world_size", lambda group=None: 32)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 1)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None: (10, 0))
    with FakeTensorMode():
        head = SimpleNamespace(weight=torch.empty((64, 128), dtype=torch.bfloat16, device="cuda:1"))

    # Only CUDA allocation and communication are replaced; both callers use the real group helper.
    tensor, empty = torch.tensor, torch.empty
    monkeypatch.setattr(torch, "tensor", lambda *a, **kw: tensor(*a, **{**kw, "device": "cpu"}))
    monkeypatch.setattr(torch, "empty", lambda *a, **kw: empty(*a, **{**kw, "device": "cpu"}))

    def gather_nodes(output: torch.Tensor, value: torch.Tensor) -> None:
        row = value.tolist()
        output.copy_(tensor([[row[0] + rank // lmhead_tp.TP, *row[1:]] for rank in range(32)]))

    monkeypatch.setattr(dist, "all_gather_into_tensor", gather_nodes)
    monkeypatch.setattr(dist, "all_reduce", lambda *a, **kw: None)
    create_group = Mock(return_value=SimpleNamespace(group_name="vocabulary"))
    monkeypatch.setattr(dist, "new_group", create_group)
    import torch.distributed._symmetric_memory as symm_mem
    from cuda.bindings import driver as cu

    monkeypatch.setattr(cu, "cuDeviceGetAttribute", lambda *a: (cu.CUresult.CUDA_SUCCESS, 1))

    class RegistrationBoundary(Exception):
        pass

    def register_group(name: str) -> None:
        raise RegistrationBoundary

    monkeypatch.setattr(symm_mem, "enable_symm_mem_for_group", register_group)
    monkeypatch.setattr(lmhead_tp, "_SETUP_DONE", False)
    nodes = [list(range(rank, rank + lmhead_tp.TP)) for rank in range(0, 32, lmhead_tp.TP)]
    with pytest.raises(RegistrationBoundary):
        if scope == "node":
            lmhead_tp.setup(head)
        else:
            lmhead_tp._setup_wide(head, 16, 1, nodes, None)
    size = lmhead_tp.TP if scope == "node" else 16
    assert [call.kwargs["ranks"] for call in create_group.call_args_list] == [
        list(range(rank, rank + size)) for rank in range(0, 32, size)
    ]
    assert all(call.kwargs["pg_options"].lazy_init for call in create_group.call_args_list)


def test_wide_group_holds_each_vocab_slice_once():
    node_groups = [list(range(n * lmhead_tp.TP, (n + 1) * lmhead_tp.TP)) for n in range(4)]
    group = list(range(16))
    lay = lmhead_tp._wide_layout(group, node_groups, 16)
    assert sorted(q for _, _, q in lay) == list(range(16))
    # Rank p of node n holds slice p * 4 + n, so the 4 ranks with index p hold node-local shard p.
    assert all(q == p * 4 + n for n, p, q in lay)
    assert lmhead_tp._wide_pull_order(lay, 16) == [
        0,
        4,
        8,
        12,
        1,
        5,
        9,
        13,
        2,
        6,
        10,
        14,
        3,
        7,
        11,
        15,
    ]


def test_dspark_worker_preconditions():
    class _Worker:
        pass

    drafter = SimpleNamespace(has_markov_head=True, logit_multiplier=1.0, logit_softcap=None)
    assert "not the in-tree DSparkWorker" in worker.declines(_Worker(), drafter)
    assert "logit transform" in worker.declines(
        worker.DSparkWorker.__new__(worker.DSparkWorker),
        SimpleNamespace(has_markov_head=True, logit_multiplier=2.0, logit_softcap=None),
    )
    assert "Markov head" in worker.declines(
        worker.DSparkWorker.__new__(worker.DSparkWorker),
        SimpleNamespace(has_markov_head=False),
    )
    assert worker.declines(worker.DSparkWorker.__new__(worker.DSparkWorker), drafter) == ""


@pytest.mark.parametrize("rows", [1, 80, 1100])
def test_renorm_launches_cover_every_row_once(rows):
    sms = 148
    launches = sampler.renorm_launches(rows, sms)
    # Consecutive, non-overlapping launches covering rows [0, rows), each within the workspace's rows and with a CTA
    # count that the device holds at once.
    assert launches[0][0] == 0 and launches[-1][1] == rows
    for (start, end, ctas), nxt in zip(launches, launches[1:] + [(rows, None, None)]):
        assert start < end == nxt[0]
        assert end - start <= sampler.TOPP_MAX_ROWS
        assert 1 <= ctas <= sampler.TOPP_MAX_CTAS_PER_ROW
        assert ctas == 1 or ctas * (end - start) <= sms


def _merge_operands(batch):
    query = torch.zeros(batch, 8, 64, 128, dtype=torch.bfloat16)
    key = torch.zeros(batch, 8, 4, 128, dtype=torch.bfloat16)
    value = torch.zeros(batch, 8, 4, 128, dtype=torch.bfloat16)
    cache = torch.zeros(2 * batch, 2, 4, 32, 128, dtype=torch.bfloat16)
    tables = torch.arange(2 * batch, dtype=torch.int32).view(batch, 2)
    seq_lens = torch.full((batch,), 40, dtype=torch.int32)
    out = torch.full((batch * 8, 64, 128), 7.0, dtype=torch.bfloat16)
    return query, key, value, cache, tables, seq_lens, out


@pytest.mark.parametrize("batch", [24, 25])
def test_merge_hooks_take_at_most_24_requests(batch):
    query, key, value, cache, tables, seq_lens, out = _merge_operands(batch)
    eligible = batch <= later_key_merge.MAX_BATCH
    assert later_key_merge.takes(out, query, key, value) is eligible
    assert (
        decode_merge.takes(query, key, value, cache, tables, seq_lens, (4095, 4095), out)
        is eligible
    )
    if eligible:
        return
    sentinel = out.clone()
    lse = torch.zeros(batch * 8 * 64, dtype=torch.float32)
    assert not decode_merge.decode_merge(
        query, key, value, cache, tables, seq_lens, 64, (4095, 4095), out,
        draft_model=None, pdl_max_requests=7,
    )  # fmt: skip
    assert not later_key_merge.merge_later_keys(
        out, lse, query, key, value, 128**-0.5, 4095, pdl_max_requests=7
    )
    assert torch.equal(out, sentinel)


def test_decode_merge_declines_strided_metadata():
    query, key, value, cache, tables, seq_lens, out = _merge_operands(2)
    window = (4095, 4095)
    assert decode_merge.takes(query, key, value, cache, tables, seq_lens, window, out)
    strided_lens = torch.full((4,), 40, dtype=torch.int32)[::2]
    assert not decode_merge.takes(query, key, value, cache, tables, strided_lens, window, out)
    strided_tables = torch.zeros(2, 4, dtype=torch.int32)[:, ::2]
    assert not decode_merge.takes(query, key, value, cache, strided_tables, seq_lens, window, out)


class _StepFailed(Exception):
    pass


@pytest.mark.parametrize("fails", [True, False], ids=["failed-step", "successful-step"])
def test_dspark_worker_drops_the_head_handoff_of_a_failed_step(monkeypatch, fails):
    def base_forward_impl(self, *args, **kwargs):
        if fails:
            raise _StepFailed
        return "step"

    monkeypatch.setattr(worker.DSparkWorker, "_forward_impl", base_forward_impl)
    monkeypatch.setattr(worker.markov_vp, "join_deferred_q", lambda: None)
    handoff_key = object()
    monkeypatch.setitem(lmhead_tp._SHARDS, handoff_key, ("state", 8, 7))
    dep_worker = worker.DepDSparkWorker.__new__(worker.DepDSparkWorker)
    if fails:
        with pytest.raises(_StepFailed):
            dep_worker._forward_impl()
        assert handoff_key not in lmhead_tp._SHARDS
    else:
        assert dep_worker._forward_impl() == "step"
        # A step that succeeds leaves the hand-off for its draw.
        assert handoff_key in lmhead_tp._SHARDS


def _stub_sampler_state(monkeypatch):
    for name, value in (("topp_ws_bytes", 8), ("workspace", None), ("partials", None), ("sms", 0)):
        monkeypatch.setattr(sampler._State, name, value)
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda device: SimpleNamespace(multi_processor_count=148),
    )


def _sampler_overrides_decline() -> bool:
    probs = torch.zeros(2, 8, dtype=torch.float32)
    top_p = torch.ones(2, dtype=torch.float32)
    return sampler.top_p_renorm(probs, top_p) is None and sampler.softmax(probs, None) is None


def test_a_failed_sampler_reservation_keeps_the_overrides_off_until_a_retry_completes(monkeypatch):
    _stub_sampler_state(monkeypatch)
    cpu = torch.device("cpu")
    with monkeypatch.context() as failing:

        def no_memory(*args, **kwargs):
            raise RuntimeError("out of memory")

        # The workspace is allocated; the softmax partials are not.
        failing.setattr(torch, "empty", no_memory)
        with pytest.raises(RuntimeError, match="out of memory"):
            sampler.reserve(cpu)
    assert sampler._State.workspace is not None and sampler._State.sms == 0
    assert _sampler_overrides_decline()
    reserved = sampler.reserve(cpu)
    assert sampler._State.sms == 148 and sampler._State.partials is not None
    assert reserved == (
        sampler._State.workspace.numel()
        + sampler._State.partials.numel() * sampler._State.partials.element_size()
    )


def _stub_markov_setup(monkeypatch, *, local_error, remote_failure_at_call):
    """Stub the Markov block's setup down to its preparation and agreement steps; returns the errors each
    agreement step was given."""
    monkeypatch.setattr(markov_vp, "_SETUP_DONE", False)
    monkeypatch.setattr(markov_vp, "_VP", None)
    monkeypatch.setattr(
        lmhead_tp,
        "node_state",
        lambda: SimpleNamespace(me=0, V=16, gname="group", st=torch.zeros(1), ps=[]),
    )
    monkeypatch.setattr(markov_vp, "_local_reason", lambda *args: "")
    monkeypatch.setattr(markov_vp, "_state", lambda *args: SimpleNamespace())
    monkeypatch.setattr(markov_vp, "_buffer_shapes", lambda vp: ())
    monkeypatch.setattr(markov_vp, "_attach", lambda *args: None)

    def precompile(vp):
        if local_error:
            raise RuntimeError("compile failed")

    monkeypatch.setattr(markov_vp, "_precompile_q", precompile)
    agreed = []

    def all_ranks_ok(err, dev):
        # Every rank's agreement: False when this rank or (at the given call) a peer reports an error.
        agreed.append(err)
        return not err and len(agreed) != remote_failure_at_call

    monkeypatch.setattr(markov_vp, "_all_ranks_ok", all_ranks_ok)
    return agreed


@pytest.mark.parametrize("local_error", [True, False], ids=["local-failure", "peer-failure"])
def test_markov_setup_publishes_nothing_after_a_failed_preparation(monkeypatch, local_error):
    # The allocation is agreed at the first call and the local preparation at the second.
    agreed = _stub_markov_setup(
        monkeypatch, local_error=local_error, remote_failure_at_call=None if local_error else 2
    )
    weight = torch.zeros(16, 4, dtype=torch.bfloat16)
    markov_vp.setup(weight, weight)
    assert markov_vp._VP is None
    assert len(agreed) == 2 and agreed[0] == ""
    if local_error:
        assert "local preparation failed" in agreed[1]
    else:
        assert agreed[1] == ""


def test_dspark_worker_keeps_the_base_forward():
    """`SpecWorkerBase.forward` owns the attention-metadata cleanup, so the worker overrides `_forward_impl` only."""
    assert "forward" not in vars(worker.DepDSparkWorker)
