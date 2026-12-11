# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The connector manager answers a store probe without a collective when the scheduler has no probe (no deadlock)."""

from types import SimpleNamespace

import pytest

from tensorrt_llm._torch.pyexecutor.connectors import kv_cache_connector as kvc

pytestmark = pytest.mark.cpu_only


def _manager(scheduler, *, adp=True, capacity_only=False):
    manager = SimpleNamespace(
        scheduler=scheduler, enable_attention_dp=adp, capacity_only=capacity_only
    )
    manager._run_on_leader = lambda f: kvc.KvCacheConnectorManager._run_on_leader(manager, f)
    return manager


def _probe(manager, request, n=0):
    return kvc.KvCacheConnectorManager.probe_num_matched_tokens(manager, request, n)


def _request(dummy=False):
    return SimpleNamespace(request_id=1, is_dummy_request=dummy)


# ---- no collective for a scheduler without a probe (a context-server deadlock otherwise) ----


class _ProbeLess(kvc.KvCacheConnectorScheduler):
    """Keeps the base probe (answers None), like the Mooncake store scheduler of the v4 branch."""


class _Probing(_ProbeLess):
    def probe_num_matched_tokens(self, request, num_computed_tokens):
        return 64


for _cls in (_ProbeLess, _Probing):
    _cls.__abstractmethods__ = frozenset()


def _new(cls):
    """An instance without KvCacheConnectorScheduler.__init__ (it needs llm_args)."""
    return object.__new__(cls)


def test_manager_reads_whether_the_scheduler_has_a_store_probe():
    has_probe = kvc.KvCacheConnectorManager._scheduler_has_store_probe
    assert has_probe(SimpleNamespace(scheduler=_new(_ProbeLess))) is False
    assert has_probe(SimpleNamespace(scheduler=_new(_Probing))) is True


def test_manager_probe_without_a_store_probe_enters_no_broadcast(monkeypatch):
    def no_collective(obj, root=0):
        raise AssertionError("probe_num_matched_tokens entered a broadcast")

    monkeypatch.setattr(kvc, "mpi_broadcast", no_collective)
    for scheduler in (_new(_ProbeLess), None):  # the TP leader and a follower
        manager = _manager(scheduler, adp=False)
        manager._probe_capability = False
        assert _probe(manager, _request()) is None


def test_manager_probe_with_a_store_probe_still_broadcasts(monkeypatch):
    sent = []
    monkeypatch.setattr(kvc, "mpi_rank", lambda: 0)
    monkeypatch.setattr(kvc, "mpi_broadcast", lambda obj, root=0: sent.append(obj) or obj)
    manager = _manager(_new(_Probing), adp=False)
    manager._probe_capability = True
    assert _probe(manager, _request()) == 64
    assert sent == [64]
