# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Decode robustness without a GPU kernel: the multicast all-reduce epilogue options keep the cluster-barrier bit,
an engine build that fails on one TP rank fails the load on every rank (two ranks, and the tp8 target's eight,
simulated with threads), and the Eagle3 fc fork's output is recorded on the stream that reads it."""

import threading
from types import SimpleNamespace
from unittest import mock

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_nvfp4__sm_103__tp8 import (  # noqa: E501
    modeling,
)
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.ops import (  # noqa: E501
    m3_mc_allreduce as mc,
)


@pytest.fixture(autouse=True)
def _restore_modes():
    require = modeling.require_mode()
    yield
    modeling.set_require(require)
    modeling.reset_logged()


# MV2-EXCEPTION(unit-test): multi-rank behavior that is not a single op; every launch keeps the cluster barrier bit
# (the barrier orders the ranks' multicast writes)
@pytest.mark.parametrize("finalize", [False, True])
@pytest.mark.parametrize("bucket", [8, 16, 32, 48])
def test_ar_opts_keep_cluster_barrier_bit(monkeypatch, bucket, finalize):
    # Tables without bit 2 and with buckets missing: every lookup, fallback included, keeps the barrier.
    monkeypatch.setattr(mc, "AR_OPTS_BY_M", (0, 1, 4, 5, 8, 9, 12, 13))
    monkeypatch.setattr(mc, "AR_OPTS_BY_BUCKET", {})
    monkeypatch.setattr(mc, "AR_FIN_OPTS_BY_BUCKET", {})
    for m in range(1, min(bucket, 8) + 1):
        opts = mc._ar_opts(m, bucket, finalize=finalize)
        assert opts & mc._OPT_CLUSTER_BARRIER and 0 <= opts <= 15, (m, bucket, finalize, opts)


class _FakeComm:
    """An MPI-like TP communicator for ``world`` threads: allreduce sums the ranks' ints."""

    def __init__(self, world):
        self.world = world
        self.barrier = threading.Barrier(world)
        self.lock = threading.Lock()
        self.vals = []
        self.calls = 0

    def allreduce(self, v):
        with self.lock:
            self.vals.append(v)
            self.calls += 1
        self.barrier.wait()
        total = sum(self.vals)
        self.barrier.wait()
        with self.lock:
            self.vals.clear()
        self.barrier.wait()
        return total

    def Get_size(self):  # noqa: N802 (MPI name)
        return self.world


def _mapping(tp_size=2, adp=False):
    return SimpleNamespace(tp_size=tp_size, enable_attention_dp=adp, tp_group=list(range(tp_size)))


def _run_ranks(fns):
    out, errs = [None] * len(fns), []

    def run(i):
        try:
            out[i] = fns[i]()
        except BaseException as e:  # noqa: BLE001
            errs.append(e)

    threads = [threading.Thread(target=run, args=(i,)) for i in range(len(fns))]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=30)
    assert not errs, errs
    return out


def _patch_comm(monkeypatch, world: int) -> _FakeComm:
    from tensorrt_llm._torch.distributed import ops

    comm = _FakeComm(world)
    monkeypatch.setattr(mc, "_tp_comm", lambda mapping: comm)
    monkeypatch.setattr(ops, "mpi_disabled", lambda: False)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    return comm


def _core(fail: bool, world: int = 2) -> SimpleNamespace:
    """The engine-building half of the core (``MiniMaxM3Tp8ModelingV2``) on one of ``world`` simulated TP ranks,
    its engine builds stubbed (and failing where ``fail``)."""
    core = SimpleNamespace(mapping=_mapping(world), moe_engines={})
    cls = modeling.MiniMaxM3Tp8ModelingV2

    def build(i, num_tokens, shared=True):
        if fail:
            raise RuntimeError("compile failed on this rank")
        return ("engine", num_tokens)

    core._build_engine = build
    for name in ("_prebuild_engines", "_agreed_build"):
        setattr(core, name, getattr(cls, name).__get__(core))
    return core


def _prebuild(core) -> str:
    try:
        core._prebuild_engines(3)
    except RuntimeError as err:
        return str(err)
    return "built"


# MV2-EXCEPTION(unit-test): multi-rank behavior that is not a single op; a build that fails on one rank fails the
# load on every rank at the same engine (the decode layer takes the engines without a fallback, so no rank may serve
# with an engine another rank lacks)
@pytest.mark.parametrize(
    "world,failing",
    [(2, ()), (2, (1,)), (8, ()), (8, (5,)), (8, (0, 7))],
    ids=["w2_ok", "w2_rank1_fails", "w8_ok", "w8_rank5_fails", "w8_ranks0_7_fail"],
)
def test_engine_build_agreed_across_ranks(monkeypatch, world, failing):
    comm = _patch_comm(monkeypatch, world)
    cores = [_core(rank in failing, world) for rank in range(world)]
    out = _run_ranks([lambda c=c: _prebuild(c) for c in cores])
    if failing:
        assert all("is not built on every TP rank" in o for o in out), out
        # Every rank stopped at the same (first) engine: one agreement each.
        assert comm.calls == world
        return
    assert out == ["built"] * world
    keys = sorted(cores[0].moe_engines[3])
    assert keys == sorted(modeling.MOE_ENGINE.keys) and comm.calls == world * len(keys)
    for c in cores:
        assert sorted(c.moe_engines[3]) == keys
        assert all(v is not None for v in c.moe_engines[3].values())


@pytest.mark.parametrize("capturing", [False, True])
def test_fc_join_records_output_on_main(monkeypatch, capturing):
    M3Eagle3Worker = modeling.M3Eagle3Worker
    main, fork = mock.Mock(name="main"), mock.Mock(name="fork")
    hidden = mock.Mock(name="hidden", is_cuda=True)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda *a: main)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: capturing)
    step = modeling.M3SpecStep(fork=fork, fc_hidden=hidden)
    M3Eagle3Worker._m3_fc_join(None, step)
    main.wait_stream.assert_called_once_with(fork)
    if capturing:
        hidden.record_stream.assert_not_called()
    else:
        hidden.record_stream.assert_called_once_with(main)
