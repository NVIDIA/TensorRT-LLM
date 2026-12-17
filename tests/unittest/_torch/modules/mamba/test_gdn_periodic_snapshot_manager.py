# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU state-publication checks; the fake cache moves the mutable slot on every operation."""

from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch
from test_common.interface_checks import verify_instance

from tensorrt_llm._torch.modules.fla.periodic_snapshot import GDNPeriodicSnapshots
from tensorrt_llm._torch.modules.fla.periodic_snapshot_plan import PeriodicSnapshotEntry

pytestmark = pytest.mark.cpu_only


class _MovingCache:
    """Small native-cache stand-in with observable publication and injected failures."""

    def __init__(self, pools: list[torch.Tensor]) -> None:
        self.pools = pools
        self.slot = 1
        self.is_active = True
        self.history_length = self.num_committed_tokens = 128
        self.capacity = 273
        self.published: list[tuple[int, int, list[torch.Tensor]]] = []
        self.fail_resize_at: int | None = None
        self.fail_commit_at: int | None = None
        self.committing_stopped = False

    def get_ssm_block_base_index(self, layer_group_id: int) -> int:
        assert layer_group_id == 0
        return self.slot

    def _move_live_slot(self) -> None:
        old_slot = self.slot
        self.slot += 1
        for pool in self.pools:
            pool[self.slot].copy_(pool[old_slot])

    def resize(self, capacity: int | None, history_length: int | None = None) -> bool:
        assert capacity is None or capacity == self.capacity
        assert history_length is not None
        self._move_live_slot()
        if history_length == self.fail_resize_at:
            return False
        self.history_length = history_length
        return True

    def commit(self, tokens: list[int]) -> None:
        end = self.num_committed_tokens + len(tokens)
        assert tokens == list(range(self.num_committed_tokens, end))
        assert self.history_length == end
        if end == self.fail_commit_at:
            self._move_live_slot()
            raise RuntimeError("injected native commit failure")
        self.published.append((end, self.slot, [pool[self.slot].clone() for pool in self.pools]))
        self.num_committed_tokens = end
        self._move_live_slot()

    def stop_committing(self) -> None:
        self.committing_stopped = True


def _fixture(monkeypatch: pytest.MonkeyPatch) -> tuple:
    monkeypatch.setattr(torch.cuda, "stream", lambda stream: nullcontext())
    snapshots = GDNPeriodicSnapshots()
    snapshots.rows = 3
    snapshots.entry = PeriodicSnapshotEntry(128, 273, (192, 256))
    snapshots.request_id = 7
    snapshots._stage_ssm = torch.zeros(2, 3, 1)
    snapshots._stage_conv = torch.zeros(2, 3, 2, 3)
    for layer in range(2):
        for row in range(2):
            snapshots._stage_ssm[layer, row].fill_(10 * (layer + 1) + row)
            snapshots._stage_conv[layer, row].fill_(100 * (layer + 1) + row)
    snapshots._staged_layers = {0, 1}

    ssm = [torch.full((16, 1), -1.0) for _ in range(2)]
    conv = [torch.full((16, 2, 3), -2.0) for _ in range(2)]
    pools = [*ssm, *conv]
    for i, pool in enumerate(pools):
        pool[1].fill_(900 + i)
    terminal = [pool[1].clone() for pool in pools]
    cache = _MovingCache(pools)
    request = SimpleNamespace(
        py_request_id=7,
        is_dummy_request=False,
        context_current_position=128,
        context_chunk_size=145,
        context_remaining_length=145,
        prompt_len=273,
        expect_snapshot_points=[64, 128, 192, 256],
        py_multimodal_data=None,
        py_mamba_periodic_snapshot_points=(192, 256),
        py_draft_tokens=[],
    )
    counts = []
    manager = SimpleNamespace(
        local_num_mamba_layers=2,
        all_ssm_states=ssm,
        all_conv_states=conv,
        kv_cache_map={7: cache},
        ssm_layer_group_id=0,
        conv_state_shape=[2, 3],
        kv_cache_config=SimpleNamespace(
            mamba_state_config=SimpleNamespace(periodic_snapshot_interval=64)
        ),
        _stream=SimpleNamespace(cuda_stream=123),
        _cache_stream=lambda request_id: 123,
        _reuse_token_source=lambda req: list(range(req.prompt_len)),
        _augment_tokens_for_block_reuse=lambda tokens, req, start=0, end=None: tokens[start:end],
        _count_snapshot_commit=lambda req, point: counts.append(point),
    )
    verify_instance(
        manager,
        "tensorrt_llm._torch.pyexecutor.kv_cache.mamba_cache_manager.mamba_cache_manager_v2:MambaHybridCacheManagerV2",
        members=(
            "local_num_mamba_layers",
            "all_ssm_states",
            "all_conv_states",
            "ssm_layer_group_id",
            "_cache_stream",
            "_reuse_token_source",
            "_augment_tokens_for_block_reuse",
            "_count_snapshot_commit",
        ),
    )
    verify_instance(
        manager,
        "tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2:KVCacheManagerV2",
        members=("kv_cache_map", "_stream"),
    )
    batch = SimpleNamespace(context_requests=[request], generation_requests=[], encoder_requests=[])
    return snapshots, manager, batch, cache, terminal, counts


def _assert_terminal_restored(
    manager: SimpleNamespace, cache: _MovingCache, terminal: list
) -> None:
    for pool, expected in zip([*manager.all_ssm_states, *manager.all_conv_states], terminal):
        torch.testing.assert_close(pool[cache.slot], expected, rtol=0, atol=0)


def test_publication_preserves_checkpoints_across_slot_relocation(monkeypatch) -> None:
    snapshots, manager, batch, cache, terminal, counts = _fixture(monkeypatch)
    snapshots.finish(manager, batch)

    assert [point for point, _, _ in cache.published] == [192, 256]
    assert counts == [192, 256]
    for row, (_, slot, saved) in enumerate(cache.published):
        expected = [
            *snapshots._stage_ssm[:, row].unbind(0),
            *snapshots._stage_conv[:, row].unbind(0),
        ]
        for pool, published, value in zip(cache.pools, saved, expected):
            torch.testing.assert_close(published, value, rtol=0, atol=0)
            torch.testing.assert_close(pool[slot], value, rtol=0, atol=0)
    _assert_terminal_restored(manager, cache, terminal)
    assert snapshots.entry is None
    assert not cache.committing_stopped


@pytest.mark.parametrize("failure", ["resize", "commit"])
def test_publication_failure_restores_terminal_and_prevents_further_commits(
    monkeypatch, failure: str
) -> None:
    snapshots, manager, batch, cache, terminal, _ = _fixture(monkeypatch)
    if failure == "resize":
        cache.fail_resize_at = 256
    else:
        cache.fail_commit_at = 256

    with pytest.raises((RuntimeError, ValueError)):
        snapshots.finish(manager, batch)

    _assert_terminal_restored(manager, cache, terminal)
    assert [point for point, _, _ in cache.published] == [192]
    assert cache.committing_stopped
    assert snapshots.entry is None
    snapshots.finish(manager, batch)
    assert len(cache.published) == 1


def test_missing_layer_never_publishes_an_incomplete_checkpoint(monkeypatch) -> None:
    snapshots, manager, batch, cache, terminal, _ = _fixture(monkeypatch)
    snapshots._staged_layers = {0}

    with pytest.raises(RuntimeError, match="Incomplete GDN"):
        snapshots.finish(manager, batch)

    assert cache.published == []
    _assert_terminal_restored(manager, cache, terminal)
    assert cache.committing_stopped
    assert snapshots.entry is None


def test_released_request_clears_the_plan_before_reporting_failure(monkeypatch) -> None:
    snapshots, manager, batch, cache, terminal, _ = _fixture(monkeypatch)
    del manager.kv_cache_map[7]

    with pytest.raises(RuntimeError, match="released before publication"):
        snapshots.finish(manager, batch)

    assert snapshots.entry is None
    assert snapshots.request_id is None
    assert snapshots._staged_layers == set()
    assert cache.published == []
    _assert_terminal_restored(manager, cache, terminal)
    snapshots.finish(manager, batch)


def test_disabled_component_does_not_touch_the_manager() -> None:
    snapshots = GDNPeriodicSnapshots()
    manager = SimpleNamespace()
    snapshots.setup(manager)
    snapshots.finish(manager, SimpleNamespace())
    assert snapshots.rows == 0
    assert snapshots._stage_ssm is None


def test_plan_consumes_the_scheduler_mark_and_requires_each_layer_once(monkeypatch) -> None:
    snapshots, manager, batch, _, _, _ = _fixture(monkeypatch)
    snapshots.clear()
    snapshots.plan_batch(manager, batch)

    assert snapshots.entry == PeriodicSnapshotEntry(128, 273, (192, 256))
    assert snapshots.request_id == 7
    assert batch.context_requests[0].py_mamba_periodic_snapshot_points is None
    snapshots.mark_staged(0)
    with pytest.raises(RuntimeError, match="duplicate"):
        snapshots.mark_staged(0)
    assert snapshots._staged_layers == {0}


@pytest.mark.parametrize(
    "change",
    ["mixed-decode", "two-contexts", "encoder", "draft-rows", "changed-marker", "advanced-history"],
)
def test_changed_scheduled_geometry_fails_before_any_publication(monkeypatch, change: str) -> None:
    snapshots, manager, batch, cache, _, _ = _fixture(monkeypatch)
    snapshots.clear()
    request = batch.context_requests[0]
    if change == "mixed-decode":
        batch.generation_requests = [request]
    elif change == "two-contexts":
        batch.context_requests = [request, request]
    elif change == "encoder":
        batch.encoder_requests = [request]
    elif change == "draft-rows":
        request.py_draft_tokens = [99]
    elif change == "changed-marker":
        request.py_mamba_periodic_snapshot_points = (192,)
    else:
        cache.history_length = 129

    with pytest.raises(RuntimeError):
        snapshots.plan_batch(manager, batch)

    assert snapshots.entry is None
    assert cache.published == []


def test_cancel_stops_publication_only_for_the_planned_request(monkeypatch) -> None:
    snapshots, manager, _, cache, _, _ = _fixture(monkeypatch)
    snapshots.cancel(manager, 8)
    assert snapshots.entry is not None
    assert not cache.committing_stopped

    snapshots.cancel(manager, 7)
    assert cache.committing_stopped
    assert snapshots.entry is None
    assert snapshots.request_id is None
